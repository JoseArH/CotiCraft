"""Pipeline CAD v4 ('Foja Cero'): Arquitectura Composable Universal de 3 etapas para PDF e Imágenes.

CERO plantillas por tipo de pieza:
1. Lectura geométrica composable (1 llamada VLM sobre vista completa + 4 cuadrantes zoom genéricos).
2. Compilación composable determinista en SolidCraft 0.64.0 ($0 tokens: polígono libre, aristas reales,
   auto-flip, chaflanes/fillets con tangent_chain=false, cortes 3D ortogonales por cara y `sheet.fold`).
3. Auditoría visual 2x2 (1 llamada VLM comparando renders vs plano original, con respaldo/rollback seguro).
"""
from __future__ import annotations

import inspect
import json
import logging
import shutil
from io import BytesIO
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from PIL import Image, ImageOps
from pydantic import BaseModel, Field

from ..ai import run_with_model_fallback
from ..compiler.semantic_cad_compiler import (
    SemanticCadSpec,
    SemanticCompileResult,
    compile_semantic_to_solidcraft,
)
from ..compiler.solidcraft_catalog import (
    get_command_signature,
    get_freeform_prompt_reference,
)
from ..compiler.solidcraft_mcp_client import SolidCraftCancelledError
from ..config import settings
from ..models.evidencia import EvidenciaResult
from ..models.model_spec import (
    EspecificacionMaterial,
    EstrategiaConstruccion,
    ModelSpec,
    OperacionParametrica,
    OrigenDato,
    ParametroNombrado,
    TipoOperacion,
)
from ..models.percepcion import (
    ContextoPieza,
    CuadroRotulacion,
    FamiliaPieza,
    PercepcionResult,
    TipoVista,
    VistaDetectada,
)
from .base_agent import BaseAgent

logger = logging.getLogger("gravity.cad_pipeline_v4")


class VisualAuditV4Response(BaseModel):
    approved: bool = True
    discrepancies: List[str] = Field(default_factory=list)
    updated_spec: Optional[SemanticCadSpec] = None


class FreeformRepairResponse(BaseModel):
    freeform_commands: List[Dict[str, Any]] = Field(default_factory=list)
    notes: List[str] = Field(default_factory=list)


_SEMANTIC_SYSTEM_PROMPT = """Eres ingeniero mecánico CAD sénior leyendo planos técnicos 2D sin suponer NINGUNA plantilla previa de pieza.
Construye cualquier pieza real describiendo su geometría mediante primitivas composables universales en `SemanticCadSpec`.

REGLAS CRÍTICAS DE LECTURA:
1. Revisa las NOTAS primero (unidades en mm vs cajetín, espesor `thickness_mm`, radio interno `bend_radius_mm`, aliviaderos `relief_shape` / `relief_width_mm` / `relief_depth_mm`).
2. Define un sistema de coordenadas 3D claro y coherente (`Z=0` cara inferior de la placa base; centra `X=0` cuando exista simetría).
3. Para piezas de chapa metálica (`mode: "sheet_metal_composable"`):
   - `base_polygon_xy`: describe el contorno exterior real exacto de la cara base en `XY` sin repetir el primer vértice al final.
     * Incluye lengüetas trapezoidales, geometrías en cruz, escalones o muescas/aliviaderos rectangulares (`W×D`) en los extremos de pliegues parciales.
   - `base_corner_fillets`: esquinas verticales redondeadas de la placa base (`R5`, etc.) dando su `[x, y]` aproximado.
   - `base_cutouts`: todos los cortes pasantes en la cara base (`circle` con `diameter_mm`, `slot` con `p0_xy`/`p1_xy`/`slot_width_mm`, `polygon` con `across_flats_mm`/`sides`, o `rect`).
   - `interior_folds` (opcional): solo para lengüetas troqueladas dentro de la lámina continua mediante corte en U y dobladas con `sheet.fold` (dejando margen `>= bend_radius + thickness` entre las esquinas del corte y `fold_line_points_xyz`). Si la lengüeta nace del borde de un vaciado rectangular abierto (`rect` en `base_cutouts`), puedes doblarla más limpiamente como un `flange` en `flanges` apuntando a esa arista interior con `position: "outside"` y `direction_goal: "up"`.
   - `flanges`: lista ordenada de TODOS los pliegues desde las aristas de la base (o pliegues encadenados sobre paredes previas y `is_hem: true` para dobladillos a 180°):
     * Revisa con lupa las vistas **ISOMÉTRICA, PLANTA y LATERALES** para no inventar ni omitir paredes de cierre (extremos abiertos vs cerrados).
     * `edge_hints_xyz`: punto `[x, y, z]` medio aproximado de cada arista donde nace el pliegue (`Z ≈ thickness_mm` en bordes de base, o `Z ≈ altura` en topes de pared).
     * `direction_goal`: `"up"` (+Z), `"down"` (-Z), `"outward"` (hacia afuera), `"inward"` (hacia adentro).
     * `position`: `"inside"` si la cota exterior de la pieza incluye el espesor de esa pared; `"outside"` si nace por fuera (también admite `"middle"`, `"material_outside"`, `"tangent"`).
     * `corner_chamfers`: chaflanes oblicuos en esquinas de pared (ej. `5×45°` -> `value_mm: 5.0` y `near_xyz` en la arista vertical/superior a biselar; para chaflanes asimétricos como `135°`, coloca el corte antes de doblar alas o mediante `wall_cutouts`).
     * `corner_fillets`: redondeos en esquinas de pared (`R8`, `R5`, etc. con `near_xyz` en la esquina).
     * `wall_cutouts`: agujeros (`circle`), colisos (`slot` con `slot_length_cc_mm` y `slot_width_mm`) o escotes abiertos (`rect` extendiendo su altura/centro más allá del borde libre para que corte limpio en U) usando sus coordenadas globales `center_xyz: [cx, cy, cz]` y `slot_dir_xyz`. Incluye TODAS las repeticiones/rejillas visibles (p. ej. todas las ranuras, ventilaciones o taladros en filas/columnas, sin omitir ni fusionar instancias).
     * `tabs`: si ese pliegue va segmentado en pestañas con escotes intermedios o es una lengüeta centrada más estrecha que su arista padre, a lo largo de `Y` o `X` (puedes combinar `tabs` con `corner_fillets` y `wall_cutouts` sobre esa pestaña).
4. Si la pieza NO es chapa metálica doblada (ej. sólidos mecanizados, piezas torneadas, tuberías, carpintería o perfiles estructurales), usa `mode: "solid_freeform"` y entrega `freeform_commands` en sintaxis nativa de la versión instalada de SolidCraft usando exclusivamente los comandos del catálogo vivo."""


def _build_semantic_system_prompt() -> str:
    """Combina el prompt base composable con el catálogo vivo de comandos SolidCraft para `solid_freeform`."""
    freeform_ref = get_freeform_prompt_reference()
    if freeform_ref:
        return f"{_SEMANTIC_SYSTEM_PROMPT}\n\n{freeform_ref}"
    return _SEMANTIC_SYSTEM_PROMPT


class CadPipelineV4Agent(BaseAgent):
    """Agente principal v4: Lectura Composable Universal -> SolidCraft 0.64.0 -> Auditoría Visual 2x2."""

    def __init__(self, job_dir: Path, prompt_file: Optional[Path] = None):
        prompt_path = prompt_file or (
            Path(__file__).resolve().parent.parent.parent / "agents" / "7_disenador_cad_visual.md"
        )
        super().__init__(prompt_path, job_dir)
        self.cad_dir = self.job_dir / "cad"
        self.cad_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _encode_png_bytes(im: Image.Image, max_side: int = 1400) -> bytes:
        im = im.convert("RGB")
        w, h = im.size
        if max(w, h) > max_side:
            s = max_side / float(max(w, h))
            im = im.resize((max(1, int(round(w * s))), max(1, int(round(h * s)))), Image.Resampling.LANCZOS)
        buf = BytesIO()
        im.save(buf, format="PNG", optimize=True)
        return buf.getvalue()

    def _prepare_raster_views(self, input_file: Path, evidencia: EvidenciaResult) -> List[Tuple[bytes, str]]:
        """Prepara vista completa + 4 cuadrantes zoom genéricos con solape (sin asumir posición fija de vistas)."""
        img_path: Optional[Path] = None
        if input_file.suffix.lower() == ".pdf":
            if evidencia.paginas_renderizadas:
                cand = Path(evidencia.paginas_renderizadas[0])
                if cand.exists():
                    img_path = cand
            if img_path is None:
                import pymupdf
                doc = pymupdf.open(str(input_file))
                pix = doc[0].get_pixmap(dpi=200)
                tmp_png = self.job_dir / "page_1_v4.png"
                pix.save(str(tmp_png))
                doc.close()
                img_path = tmp_png
        else:
            img_path = input_file

        with Image.open(img_path) as raw:
            im = ImageOps.exif_transpose(raw).convert("RGB")
            w, h = im.size
            mx, my = int(w * 0.56), int(h * 0.56)
            nx, ny = int(w * 0.44), int(h * 0.44)
            crops = [
                im,
                im.crop((0, 0, mx, my)),
                im.crop((nx, 0, w, my)),
                im.crop((0, ny, mx, h)),
                im.crop((nx, ny, w, h)),
            ]
            return [(self._encode_png_bytes(c, max_side=1400), "image/png") for c in crops]

    @staticmethod
    def _to_model_spec(
        job_id: str,
        spec: SemanticCadSpec,
        comp: SemanticCompileResult,
        used_model: str,
        approved: bool,
    ) -> ModelSpec:
        def _param(nombre: str, valor: float, unidad: str, descripcion: str) -> ParametroNombrado:
            return ParametroNombrado(
                nombre=nombre,
                valor=valor,
                unidad=unidad,
                origen=OrigenDato.COTAS_PLANO,
                confianza=0.95,
                descripcion=f"{descripcion} [{used_model}]",
            )

        params: Dict[str, ParametroNombrado] = {
            "ESPESOR": _param("ESPESOR", spec.thickness_mm, "mm", "Espesor nominal"),
            "RADIO_DOBLADO": _param("RADIO_DOBLADO", spec.bend_radius_mm, "mm", "Radio interno de pliegue"),
            "K_FACTOR": _param("K_FACTOR", spec.k_factor, "adim", "Factor K de desarrollo"),
            "NUM_PLIEGUES": _param("NUM_PLIEGUES", float(len(spec.flanges) + len(spec.interior_folds)), "u", "Pliegues declarados"),
            "NUM_RECORTES_BASE": _param("NUM_RECORTES_BASE", float(len(spec.base_cutouts)), "u", "Recortes en cara base"),
        }
        if comp.size_mm and len(comp.size_mm) == 3:
            params["ANCHO_X"] = _param("ANCHO_X", comp.size_mm[0], "mm", "Envolvente X real SolidCraft")
            params["LARGO_Y"] = _param("LARGO_Y", comp.size_mm[1], "mm", "Envolvente Y real SolidCraft")
            params["ALTURA_Z"] = _param("ALTURA_Z", comp.size_mm[2], "mm", "Envolvente Z real SolidCraft")

        ops: List[OperacionParametrica] = [
            OperacionParametrica(
                id=f"op_{idx+1:02d}",
                tipo=TipoOperacion.PLIEGUE_CHAPA if "sheet." in str(c.get("command", "")) else TipoOperacion.CORTE,
                comando_mcp=str(c.get("command", "")),
                descripcion=str(c.get("command", "")),
                parametros=c.get("params") or {},
            )
            for idx, c in enumerate(comp.commands[:24])
        ]

        size_txt = f" | BBox {comp.size_mm} mm" if comp.size_mm else ""
        return ModelSpec(
            job_id=job_id,
            nombre_pieza=spec.part_name or job_id,
            unidades="mm",
            estrategia=EstrategiaConstruccion(
                que_estoy_viendo=spec.que_estoy_viendo or f"{spec.part_name} ({spec.mode})",
                familia_pieza=spec.familia_pieza,
                subtipo_pieza=spec.mode,
                enfoque_modelado="composable_v4_determinista",
                comandos_solidcraft_clave=[str(c.get("command", "")) for c in comp.commands[:12]],
            ),
            material=EspecificacionMaterial(
                tipo=spec.familia_pieza,
                nombre=spec.material_name or "Acero",
                espesor=spec.thickness_mm,
            ),
            parametros=params,
            operaciones=ops,
            solidcraft_script=comp.commands,
            resumen_para_usuario=f"{spec.part_name} compilado por flujo composable v4 ({used_model}){size_txt}.",
            aprobado_por_usuario=approved,
            origen_interpretacion="ia_multimodal",
        )

    def _persist_outputs(
        self,
        job_id: str,
        input_file: Path,
        spec: SemanticCadSpec,
        comp: SemanticCompileResult,
        model_spec: ModelSpec,
        audit: Optional[VisualAuditV4Response],
        used_model: str,
        audit_reason: str = "",
    ) -> PercepcionResult:
        from .interprete_agent import Interprete3DAgent

        fam_str = spec.familia_pieza if spec.familia_pieza in {f.value for f in FamiliaPieza} else "chapa_metalica"
        percepcion = PercepcionResult(
            job_id=job_id,
            archivo_origen=input_file.name,
            contexto_pieza=ContextoPieza(
                que_estoy_viendo=spec.que_estoy_viendo or spec.part_name,
                familia_pieza=FamiliaPieza(fam_str),
                subtipo_funcional=spec.mode,
                es_chapa_o_pared_delgada=(fam_str in ("chapa_metalica", "tuberia_conducto", "plastico_moldeado")),
                tiene_desarrollo_plano=bool(comp.flat_pattern_info),
                estrategia_cad_recomendada="Lectura composable VLM -> Compilador composable SolidCraft -> Auditoría visual 2x2",
                confianza_clasificacion=0.95,
            ),
            cuadro_rotulacion=CuadroRotulacion(
                titulo=spec.part_name,
                material=spec.material_name,
                confianza=0.92,
            ),
            vistas=[VistaDetectada(id="vista_1", tipo=TipoVista.ISOMETRICA, confianza=0.9, descripcion="Vista completa + 4 cuadrantes zoom")],
            observaciones_generales=f"Modelo: {used_model}",
        )

        (self.job_dir / "percepcion.json").write_text(percepcion.model_dump_json(indent=2), encoding="utf-8")
        (self.job_dir / "model_spec.json").write_text(model_spec.model_dump_json(indent=2), encoding="utf-8")
        (self.job_dir / "resumen_interpretacion.md").write_text(
            Interprete3DAgent._generar_resumen_markdown(model_spec), encoding="utf-8"
        )
        (self.cad_dir / "plan_constructivo.json").write_text(spec.model_dump_json(indent=2), encoding="utf-8")

        ejecucion = {
            "job_id": job_id,
            "motor_cad": "solidcraft",
            "success": comp.success,
            "modo_ejecucion": "mcp_headless",
            "familia_pieza": fam_str,
            "enfoque_modelado": "composable_v4_determinista",
            "step_path": comp.step_path,
            "stl_path": comp.stl_path,
            "sc_path": comp.sc_path,
            "flat_dxf_path": comp.flat_dxf_path,
            "flat_pattern_info": comp.flat_pattern_info,
            "screenshots": comp.screenshots,
            "medidas": comp.medidas,
            "failed": comp.failed,
            "warnings": comp.warnings,
        }
        (self.cad_dir / "ejecucion_cad.json").write_text(json.dumps(ejecucion, indent=2, ensure_ascii=False), encoding="utf-8")

        critico = {
            "job_id": job_id,
            "iteracion": 1,
            "aprobado": bool(comp.success and (audit is None or audit.approved)),
            "solidcraft_disponible": True,
            "medidas_reales": comp.medidas,
            "screenshots": comp.screenshots,
            "render_collage_2x2": comp.collage_path,
            "auditoria_visual_vlm": audit.model_dump() if audit else None,
            "auditoria_visual_motivo": audit_reason,
            "discrepancias": [
                {"tipo": "visual_vlm", "descripcion": d, "severidad": "media"}
                for d in ((audit.discrepancies if audit else None) or [])
            ],
            "advertencias": comp.warnings,
        }
        (self.cad_dir / "critico_iter1.json").write_text(json.dumps(critico, indent=2, ensure_ascii=False), encoding="utf-8")
        return percepcion

    @staticmethod
    def _should_run_visual_audit(comp: SemanticCompileResult, audit_mode: str = "conditional") -> Tuple[bool, str]:
        """Decide si ejecutar la Etapa 3 (Auditoría Visual 2x2) para maximizar fidelidad y ahorrar tokens."""
        mode = (audit_mode or "conditional").strip().lower()
        if mode == "never":
            return False, "omitida_por_configuracion"
        if mode == "always":
            return True, "siempre_activa"
        if not comp.success or bool(comp.failed):
            return True, "error_compilacion"
        warn_tokens = ("falló", "fallo", "failed", "error", "no encontrado", "omitid")
        for w in (comp.warnings or []):
            low = str(w).lower()
            if any(tok in low for tok in warn_tokens):
                return True, "advertencias_geometria"
        return False, "compilacion_limpia_condicional"

    def run(
        self,
        input_file: Path,
        evidencia: EvidenciaResult,
        user_specs: str = "",
        job_id: str = "",
        progress_callback: Optional[Callable[[str, str], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> Tuple[Optional[PercepcionResult], ModelSpec, Optional[SemanticCadSpec]]:
        jid = job_id or evidencia.job_id

        def _ckpt(stage: str, detail: str = "") -> None:
            if cancel_check and cancel_check():
                from .orquestador_agent import ActionCancelledError
                raise ActionCancelledError("Acción cancelada por el usuario.")
            if progress_callback:
                progress_callback(stage, detail)

        try:
            images = self._prepare_raster_views(input_file, evidencia)
            try:
                from ..ai.provider_registry import provider_registry
                hybrid_cfg = provider_registry.get_hybrid_roles()
            except Exception:
                hybrid_cfg = {}

            def _resolve_thinking(raw_val: Any, default: str) -> str:
                clean = str(raw_val or "").strip().lower()
                if clean in ("minimal", "low", "medium", "high"):
                    return clean.upper()
                return default.upper()

            stage1_thinking = _resolve_thinking(hybrid_cfg.get("vision_thinking"), "MEDIUM")
            stage3_thinking = _resolve_thinking(hybrid_cfg.get("critic_thinking"), "LOW")
            audit_mode = str(hybrid_cfg.get("audit_mode") or "conditional").strip().lower()

            # Etapa 1: Lectura composable universal del plano (1 llamada VLM)
            _ckpt("Lectura semántica del plano", input_file.name)
            prompt_read = (
                f"Analiza este plano técnico ('{input_file.name}') y extrae la especificación composable JSON exacta (`SemanticCadSpec`) sin usar plantillas.\n"
                f"ESPECIFICACIONES DEL USUARIO: {user_specs or '(ninguna)'}\n"
                "Revisa las notas primero (unidades, espesor T, radio R). Describe el polígono 2D real `base_polygon_xy`, recortes `base_cutouts`, "
                "`base_corner_fillets`, pliegues individuales en `flanges` con `edge_hints_xyz`, `direction_goal`, `corner_chamfers`, `corner_fillets` y `wall_cutouts` en coordenadas 3D globales."
            )
            used_model = settings.active_model_choice
            system_prompt = _build_semantic_system_prompt()

            def _analyze_structured_with_thinking(
                provider: Any,
                imgs: List[Tuple[bytes, str]],
                prompt: str,
                response_model: Any,
                thinking_level: str = "MEDIUM",
                sys_prompt: Optional[str] = None,
            ) -> Any:
                trk = str(getattr(provider, "tracking_id", "") or "")
                eff_imgs = imgs[:3] if trk.startswith("sensenova:") else imgs
                kwargs: Dict[str, Any] = {
                    "images": eff_imgs,
                    "prompt": prompt,
                    "response_model": response_model,
                    "system_prompt": sys_prompt if sys_prompt is not None else system_prompt,
                }
                try:
                    sig_p = inspect.signature(provider.analyze_images_structured).parameters
                    if "thinking_level" in sig_p:
                        kwargs["thinking_level"] = thinking_level
                    elif "low_reasoning" in sig_p:
                        kwargs["low_reasoning"] = thinking_level in ("MINIMAL", "LOW")
                except Exception:
                    pass
                return provider.analyze_images_structured(**kwargs)

            def _call_read(provider: Any) -> SemanticCadSpec:
                nonlocal used_model
                used_model = getattr(provider, "tracking_id", "") or settings.active_model_choice
                return _analyze_structured_with_thinking(provider, images, prompt_read, SemanticCadSpec, thinking_level=stage1_thinking)

            spec = run_with_model_fallback("vision", _call_read, task_type="fast_read", estimated_tokens=16000)

            # Etapa 2: Compilación composable determinista en SolidCraft ($0 tokens)
            _ckpt("Compilación determinista en SolidCraft", spec.part_name)
            comp = compile_semantic_to_solidcraft(spec, self.cad_dir, jid, cancel_check=cancel_check)

            # Etapa 2b (solo solid_freeform): 1 intento de auto-reparación con error real y firmas vivas
            if spec.mode == "solid_freeform" and not comp.success:
                _ckpt("Reparación de comandos SolidCraft (freeform)", spec.part_name)
                used_sigs: List[str] = []
                seen_cids = set()
                for item in spec.freeform_commands or []:
                    cid = str(item.get("command") or "").strip() if isinstance(item, dict) else ""
                    if cid and cid not in seen_cids:
                        seen_cids.add(cid)
                        sig = get_command_signature(cid)
                        used_sigs.append(f"- {cid}: {sig or 'NO EXISTE en el catálogo instalado'}")
                repair_prompt = (
                    "La ejecución de `freeform_commands` falló en SolidCraft. Corrige la secuencia JSON manteniendo la geometría.\n"
                    f"COMANDOS ENVIADOS:\n{json.dumps(spec.freeform_commands, indent=2, ensure_ascii=False)}\n\n"
                    f"ERROR DE SOLIDCRAFT (`failed`):\n{json.dumps(comp.failed, ensure_ascii=False)}\n\n"
                    f"ADVERTENCIAS:\n{json.dumps(comp.warnings, ensure_ascii=False)}\n\n"
                    f"FIRMAS REALES DE LOS COMANDOS USADOS:\n" + ("\n".join(used_sigs) or "(ninguno)") + "\n\n"
                    "Devuelve `freeform_commands` corregidos listos para `engine.batch`."
                )

                def _call_repair(provider: Any) -> FreeformRepairResponse:
                    if hasattr(provider, "generate_structured"):
                        return provider.generate_structured(
                            prompt=repair_prompt,
                            response_model=FreeformRepairResponse,
                            system_prompt=system_prompt,
                        )
                    return _analyze_structured_with_thinking(
                        provider,
                        [images[0]],
                        repair_prompt,
                        FreeformRepairResponse,
                        thinking_level=stage3_thinking,
                        sys_prompt=system_prompt,
                    )

                try:
                    repair = run_with_model_fallback("vision", _call_repair, task_type="audit_visual", estimated_tokens=10000)
                except Exception as rexc:
                    logger.warning(f"[CadPipelineV4] Reparación freeform omitida por error: {rexc}")
                    repair = None

                if repair and repair.freeform_commands:
                    backup_dir = self.job_dir / ".cad_v4_freeform_backup"
                    if backup_dir.exists():
                        shutil.rmtree(backup_dir, ignore_errors=True)
                    shutil.copytree(self.cad_dir, backup_dir)
                    repaired_spec = spec.model_copy(update={"freeform_commands": repair.freeform_commands})
                    try:
                        comp_fix = compile_semantic_to_solidcraft(repaired_spec, self.cad_dir, jid, cancel_check=cancel_check)
                        if comp_fix.success:
                            spec = repaired_spec
                            comp = comp_fix
                        else:
                            shutil.rmtree(self.cad_dir, ignore_errors=True)
                            shutil.copytree(backup_dir, self.cad_dir)
                    except SolidCraftCancelledError:
                        shutil.rmtree(self.cad_dir, ignore_errors=True)
                        shutil.copytree(backup_dir, self.cad_dir)
                        shutil.rmtree(backup_dir, ignore_errors=True)
                        raise
                    except Exception:
                        shutil.rmtree(self.cad_dir, ignore_errors=True)
                        shutil.copytree(backup_dir, self.cad_dir)
                    shutil.rmtree(backup_dir, ignore_errors=True)

            # Etapa 3: Auditoría visual 2x2 (condicional o bajo demanda, usando 2 vistas para ahorrar tokens)
            audit: Optional[VisualAuditV4Response] = None
            run_audit, audit_reason = self._should_run_visual_audit(comp, audit_mode)
            if run_audit and comp.collage_path and Path(comp.collage_path).exists():
                _ckpt("Auditoría visual 2×2", spec.part_name)
                col_bytes = self._encode_png_bytes(Image.open(comp.collage_path), max_side=1200)
                audit_imgs = [images[0], (col_bytes, "image/png")]
                audit_prompt = (
                    "Compara el plano original (1ª imagen: plano completo) contra el collage 2×2 de renders 3D de SolidCraft (2ª imagen).\n"
                    f"ESPECIFICACIÓN ACTUAL:\n{spec.model_dump_json(indent=2)}\n\n"
                    f"MEDIDAS SOLIDCRAFT:\n{json.dumps({'batch_ok': comp.success, 'sheet_metal': comp.sheet_metal, 'size_mm': comp.size_mm, 'faces': comp.faces, 'warnings': comp.warnings, 'failed': comp.failed}, ensure_ascii=False)}\n\n"
                    "Verifica fidelidad geométrica real: extremos abiertos vs cerrados, sentidos de pliegue, cantidad/tipo/posición de taladros, colisos, hexágonos, trapecios, chaflanes y redondeos.\n"
                    "Devuelve `approved: false` SOLO si detectas una discrepancia geométrica clara y confirmada respecto al plano.\n"
                    "Si el modelo coincide correctamente, responde `approved: true` y `updated_spec: null`.\n"
                    "Si falta o sobra algún rasgo comprobado, responde `approved: false`, lista las discrepancias y entrega el `updated_spec` corregido completo."
                )

                def _call_audit(provider: Any) -> VisualAuditV4Response:
                    return _analyze_structured_with_thinking(provider, audit_imgs, audit_prompt, VisualAuditV4Response, thinking_level=stage3_thinking)

                try:
                    audit = run_with_model_fallback("vision", _call_audit, task_type="audit_visual", estimated_tokens=9500)
                except Exception as aexc:
                    logger.warning(f"[CadPipelineV4] Auditoría visual omitida por error: {aexc}")

                if audit and not audit.approved and audit.updated_spec is not None:
                    _ckpt("Recompilación tras auditoría visual", spec.part_name)
                    backup_dir = self.job_dir / ".cad_v4_backup"
                    if backup_dir.exists():
                        shutil.rmtree(backup_dir, ignore_errors=True)
                    shutil.copytree(self.cad_dir, backup_dir)
                    try:
                        comp2 = compile_semantic_to_solidcraft(audit.updated_spec, self.cad_dir, jid, cancel_check=cancel_check)
                        # Aceptar la recompilación solo si compila y no empeora advertencias ni el cuerpo
                        if comp2.success and (
                            not comp.success
                            or (
                                len(comp2.warnings) <= len(comp.warnings)
                                and comp2.faces >= max(6, int(comp.faces * 0.75))
                            )
                        ):
                            spec = audit.updated_spec
                            comp = comp2
                        else:
                            shutil.rmtree(self.cad_dir, ignore_errors=True)
                            shutil.copytree(backup_dir, self.cad_dir)
                    except SolidCraftCancelledError:
                        shutil.rmtree(self.cad_dir, ignore_errors=True)
                        shutil.copytree(backup_dir, self.cad_dir)
                        shutil.rmtree(backup_dir, ignore_errors=True)
                        raise
                    except Exception:
                        shutil.rmtree(self.cad_dir, ignore_errors=True)
                        shutil.copytree(backup_dir, self.cad_dir)
                    shutil.rmtree(backup_dir, ignore_errors=True)
            elif not run_audit:
                logger.info(f"[CadPipelineV4] Auditoría visual omitida ({audit_reason}) para ahorrar tokens.")

            _ckpt("Persistiendo modelo y reportes", spec.part_name)
            model_spec = self._to_model_spec(
                jid, spec, comp, used_model,
                approved=bool(comp.success and (audit is None or audit.approved)),
            )
            percepcion = self._persist_outputs(
                jid, input_file, spec, comp, model_spec, audit, used_model, audit_reason=audit_reason
            )
            return percepcion, model_spec, spec

        except Exception as exc:
            from .orquestador_agent import ActionCancelledError
            if isinstance(exc, (ActionCancelledError, SolidCraftCancelledError)):
                raise ActionCancelledError("Acción cancelada por el usuario.") from exc
            err_msg = f"No fue posible construir '{input_file.name}' con CadPipelineV4 ({exc})."
            logger.exception(err_msg)
            spec_err = ModelSpec(
                job_id=jid,
                nombre_pieza=input_file.stem,
                unidades="mm",
                estrategia=EstrategiaConstruccion(
                    que_estoy_viendo=err_msg,
                    familia_pieza="solido_mecanizado",
                    subtipo_pieza="error_pipeline_v4",
                    enfoque_modelado="error_sin_ia",
                ),
                material=EspecificacionMaterial(tipo="solido_mecanizado", nombre="Sin definir", espesor=2.0),
                parametros={},
                operaciones=[],
                resumen_para_usuario=err_msg,
                aprobado_por_usuario=False,
                origen_interpretacion="error_sin_ia",
                error_interpretacion=err_msg,
            )
            (self.job_dir / "model_spec.json").write_text(spec_err.model_dump_json(indent=2), encoding="utf-8")
            (self.job_dir / "resumen_interpretacion.md").write_text(
                f"# Error de Interpretación\n\n> [!WARNING]\n> {err_msg}\n",
                encoding="utf-8",
            )
            return None, spec_err, None

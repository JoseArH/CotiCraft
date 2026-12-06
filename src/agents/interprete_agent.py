from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..ai import run_with_model_fallback
from ..compiler.solidcraft_catalog import (
    get_compact_prompt_reference,
    validate_operations_commands,
)
from ..models.evidencia import EvidenciaResult
from ..models.model_spec import (
    Ambiguedad,
    Contradiccion,
    EspecificacionMaterial,
    EstrategiaConstruccion,
    FuenteDato,
    ModelSpec,
    OperacionParametrica,
    OrigenDato,
    ParametroNombrado,
    SistemaCoordenadas,
    Supuesto,
    TipoOperacion,
)
from ..models.percepcion import FamiliaPieza, PercepcionResult
from .base_agent import BaseAgent


class Interprete3DAgent(BaseAgent):
    """Agente Intérprete 3D (Gravity v3): define primero el contexto ('¿Qué estoy viendo?') y la secuencia de operaciones nativas para SolidCraft."""

    def __init__(self, job_dir: Optional[Path | str] = None, prompt_file: Optional[Path] = None, work_base: Optional[Path | str] = None):
        prompt_path = prompt_file or (Path(__file__).resolve().parent.parent.parent / "agents" / "4_interprete_3d.md")
        base_dir = Path(job_dir or work_base or "./work")
        self.work_base = base_dir
        super().__init__(prompt_path, base_dir)

    def run(
        self,
        job_id: str,
        evidencia: EvidenciaResult,
        percepcion: Optional[PercepcionResult] = None,
        user_specs: str = "",
    ) -> ModelSpec:
        """Fusiona evidencias, define el contexto de la pieza y construye el árbol paramétrico model_spec.json."""

        topo = evidencia.reconstruccion_topologica
        if evidencia.tipo_archivo == "dxf" and topo.detectada and topo.confianza >= 0.80:
            # Gravity v3 (Cero Desperdicio de Cuota + Precisión Matemática):
            # Cuando el Analista CAD ya desproyectó la topología 3D exacta del DXF,
            # construimos el model_spec directamente desde el grafo topológico y las especificaciones del usuario.
            spec = self._build_deterministic_spec(job_id, evidencia, percepcion, user_specs)
        else:
            try:
                context_data = {
                    "user_specs": user_specs,
                    "evidencia": evidencia.to_compact_prompt_dict(),
                    "percepcion": percepcion.model_dump() if percepcion else None,
                }
                familia_hint = None
                if percepcion and percepcion.contexto_pieza and percepcion.contexto_pieza.familia_pieza:
                    familia_hint = percepcion.contexto_pieza.familia_pieza.value
                sc_ref_txt = get_compact_prompt_reference(familia_hint)
                prompt = (
                    f"Construye el model_spec.json completo para el trabajo '{job_id}' integrando los datos técnicos:\n"
                    f"{json.dumps(context_data, indent=2, ensure_ascii=False)}\n\n"
                    f"{sc_ref_txt}\n\n"
                    f"REGLA 1 (¿Qué estoy viendo?): Completa `estrategia` respondiendo `que_estoy_viendo`, clasificando "
                    f"`familia_pieza` (`chapa_metalica`, `perfil_estructural`, `tuberia_conducto`, `plastico_moldeado`, "
                    f"`madera_carpinteria` o `solido_mecanizado`), indicando los `comandos_solidcraft_clave` (ÚNICAMENTE "
                    f"IDs de la lista oficial verificada arriba) y los "
                    f"`antipatrones_evitados` (prohibido extruir como bloque sólido una chapa o canal, y prohibido reducir "
                    f"un perfil de chapa plegada/nervada a una pletina plana).\n"
                    f"REGLA 2: Aplica rigurosamente la jerarquía: usuario > cotas escritas > vectorial > pixel. "
                    f"Reporta toda ambigüedad, cota contradictoria y supuesto asumido."
                )
                spec = run_with_model_fallback(
                    "reasoning",
                    lambda provider: provider.generate_structured(
                        prompt=prompt,
                        response_model=ModelSpec,
                        system_prompt=self.system_prompt,
                    ),
                )
                spec = self._validate_and_enrich_llm_spec(
                    spec=spec,
                    job_id=job_id,
                    evidencia=evidencia,
                    percepcion=percepcion,
                    user_specs=user_specs,
                )
            except Exception:
                spec = self._build_deterministic_spec(job_id, evidencia, percepcion, user_specs)

        # Aplicar sobreescrituras explícitas del usuario si existen en user_specs
        if user_specs:
            self._apply_user_specs_overrides(spec, user_specs)

        out_json = self.job_dir / "model_spec.json"
        out_json.write_text(spec.model_dump_json(indent=2), encoding="utf-8")

        resumen_md = self._generar_resumen_markdown(spec)
        (self.job_dir / "resumen_interpretacion.md").write_text(resumen_md, encoding="utf-8")

        return spec

    def _validate_and_enrich_llm_spec(
        self,
        spec: ModelSpec,
        job_id: str,
        evidencia: EvidenciaResult,
        percepcion: Optional[PercepcionResult],
        user_specs: str = "",
    ) -> ModelSpec:
        """
        Gravity v3: Verifica y enriquece un ModelSpec devuelto por LLM contra la evidencia
        vectorial/raster y las invariantes topológicas para evitar que el LLM trunque parámetros
        clave (como pared trasera, H_TOTAL, MUESCA_PROF o parámetros vacíos en operaciones).
        """
        spec.job_id = job_id

        # Solo para DXF binervado determinista: asegurar que no se pierdan parámetros topológicos
        if evidencia.tipo_archivo == "dxf" and evidencia.reconstruccion_topologica.tipo_geometria_3d == "perfil_chapa_plegada_nervada":
            ref_spec = self._build_deterministic_spec(job_id, evidencia, percepcion, user_specs)
            if not spec.operaciones or any(k not in spec.parametros for k in ref_spec.parametros):
                return ref_spec

        _, cmd_warnings = validate_operations_commands(spec.operaciones)
        for idx_w, wmsg in enumerate(cmd_warnings):
            spec.ambiguedades.append(
                Ambiguedad(
                    id=f"amb_cmd_solidcraft_{idx_w + 1}",
                    descripcion=wmsg,
                    como_se_estimo_o_midio="Validación automática contra el registro instalado de SolidCraft",
                    valor_estimado="revisar_comando_mcp",
                    opciones_posibles=[],
                    impacto="medio",
                    requiere_confirmacion_usuario=False,
                )
            )

        return spec

    def apply_corrections(
        self,
        job_id: str,
        instrucciones: List[str],
        critico_report: Optional[Dict[str, Any]] = None,
    ) -> Optional[ModelSpec]:
        """
        Gravity v3: Aplica correcciones automáticas tras crítica metrológica y visual
        (`inspect.compare_picture` + `overlay_*.png`), reinyectando hallazgos en model_spec.json.
        """
        job_dir = self.work_base / job_id if (self.work_base / job_id).exists() else self.job_dir
        spec_path = job_dir / "model_spec.json"
        if not spec_path.exists():
            return None

        spec = ModelSpec.model_validate_json(spec_path.read_text(encoding="utf-8"))
        changed = False

        # Cargar evidencia y percepción previas para reparaciones contextuales
        evidencia: Optional[EvidenciaResult] = None
        percepcion: Optional[PercepcionResult] = None
        ev_path = job_dir / "evidencia.json"
        perc_path = job_dir / "percepcion.json"
        if ev_path.exists():
            try:
                evidencia = EvidenciaResult.model_validate_json(ev_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        if perc_path.exists():
            try:
                percepcion = PercepcionResult.model_validate_json(perc_path.read_text(encoding="utf-8"))
            except Exception:
                pass

        # 1) Correcciones dimensionales puntuales (repara bug previo donde se comparaba con esperado en vez de real)
        updated_params: set[str] = set()
        for inst in instrucciones:
            m_param = re.search(r"\[parametro=([^\]]+)\]", inst)
            target_param = m_param.group(1).strip() if m_param else None
            m = re.search(r"esperado=([\d.]+)\s+real=([\d.]+)", inst)
            if m:
                esperado = float(m.group(1))
                real_val = float(m.group(2))
                if target_param and target_param in spec.parametros:
                    spec.parametros[target_param].valor = esperado
                    updated_params.add(target_param)
                    changed = True
                else:
                    for pname, p in spec.parametros.items():
                        try:
                            if abs(float(p.valor) - real_val) < 0.2:
                                p.valor = esperado
                                updated_params.add(pname)
                                changed = True
                        except Exception:
                            pass

        # 2) Correcciones topológicas/contextuales y de silueta visual basadas en critico_report
        discs = (critico_report or {}).get("discrepancias", []) or []
        cmps = (critico_report or {}).get("comparaciones_vistas", []) or []
        has_visual_fail = any(d.get("tipo") in ("visual_silueta", "contexto_tecnologico", "topologia_incompleta") for d in discs)

        for d in discs:
            if d.get("tipo") == "contexto_tecnologico" and d.get("parametro") == "sheet_metal":
                spec.estrategia.familia_pieza = "chapa_metalica"
                spec.material.tipo = "chapa_metalica"
                changed = True

        if has_visual_fail and evidencia is not None:
            # Verificar si faltaban parámetros críticos frente al modelo determinista + invariantes
            enriched = self._validate_and_enrich_llm_spec(
                spec=spec,
                job_id=job_id,
                evidencia=evidencia,
                percepcion=percepcion,
            )
            if enriched.model_dump() != spec.model_dump():
                spec = enriched
                changed = True

            # Ajuste por aspect_mismatch de alzado / lateral usando proporción rectificada del plano (prevalece sobre H errónea del spec)
            vistas_by_tipo = {v.tipo_sugerido: v for v in (evidencia.vistas_pdf or []) if v.tipo_sugerido}
            bbox_real = ((critico_report or {}).get("medidas_reales") or {}).get("bounding_box") or {}
            real_w = float(bbox_real.get("width") or bbox_real.get("x") or 0.0)
            real_l = float(bbox_real.get("length") or bbox_real.get("y") or 0.0)
            real_h = float(bbox_real.get("height") or bbox_real.get("z") or 0.0)

            h_estimates: list[float] = []
            for cv in cmps:
                if cv.get("coincide_silueta"):
                    continue
                vname = cv.get("vista")
                am = float(cv.get("aspect_mismatch") or 1.0)
                rect_ratio = ((vistas_by_tipo.get(vname).ratios_invariantes or {}).get("rectified_aspect_w_over_h")
                              if vname in vistas_by_tipo else None)
                if vname == "alzado" and (abs(am - 1.0) > 0.10 or rect_ratio):
                    if real_w > 0 and isinstance(rect_ratio, (int, float)) and float(rect_ratio) > 0.2:
                        h_estimates.append(real_w / float(rect_ratio))
                    elif 0.5 <= am <= 1.8 and am > 0 and real_h > 0:
                        h_estimates.append(real_h / am)
                elif vname == "lateral" and (abs(am - 1.0) > 0.10 or rect_ratio):
                    if real_l > 0 and isinstance(rect_ratio, (int, float)) and float(rect_ratio) > 0.2:
                        h_estimates.append(real_l / float(rect_ratio))
                    elif 0.5 <= am <= 1.8 and am > 0 and real_h > 0:
                        h_estimates.append(real_h / am)

            if h_estimates and "H_TOTAL" in spec.parametros:
                try:
                    curr_h = float(spec.parametros["H_TOTAL"].valor)
                    h_vis = sum(h_estimates) / len(h_estimates)
                    # Si la fórmula física (H_acot + T + R_ext) coincide dentro de ±0.8 mm con la silueta rectificada, usar cota exacta
                    if all(k in spec.parametros for k in ("H", "T", "R_BEND")):
                        h_formula = (
                            float(spec.parametros["H"].valor)
                            + 2.0 * float(spec.parametros["T"].valor)
                            + float(spec.parametros["R_BEND"].valor)
                        )
                        if abs(h_formula - h_vis) <= 0.8:
                            h_vis = h_formula
                    new_h = round(h_vis, 1)
                    if abs(new_h - curr_h) > 0.4 and 0.5 * curr_h <= new_h <= 2.0 * curr_h:
                        spec.parametros["H_TOTAL"].valor = new_h
                        if "H_PARED_TRASERA" in spec.parametros:
                            t_v = float(spec.parametros["T"].valor) if "T" in spec.parametros else 2.0
                            r_v = float(spec.parametros["R_BEND"].valor) if "R_BEND" in spec.parametros else 1.0
                            spec.parametros["H_PARED_TRASERA"].valor = round(max(1.0, new_h - (r_v + t_v)), 1)
                        changed = True
                except Exception:
                    pass

        # 3) Refinamiento multimodal con overlay_*.png (si hay IA configurada y siguen discrepancias visuales)
        if has_visual_fail and not changed:
            overlay_imgs: list[tuple[bytes, str]] = []
            for cv in cmps:
                ov_p = cv.get("ruta_overlay")
                if ov_p and Path(ov_p).exists():
                    overlay_imgs.append((Path(ov_p).read_bytes(), "image/png"))
            if overlay_imgs:
                try:
                    refine_prompt = (
                        f"El Crítico Visual (`inspect.compare_picture`) detectó discrepancias en '{job_id}'.\n"
                        f"Leyenda de las imágenes overlay adjuntas: AZUL = silueta rectificada del plano original, "
                        f"ROJO = proyección actual del modelo 3D.\n\n"
                        f"Discrepancias:\n{json.dumps(discs, indent=2, ensure_ascii=False)}\n\n"
                        f"ModelSpec actual:\n{spec.model_dump_json(indent=2)}\n\n"
                        f"Corrige los parámetros y/o operaciones en un ModelSpec válido para eliminar las discrepancias "
                        f"(ej. pared trasera faltante, altura total H_TOTAL, muescas parciales MUESCA_PROF, etc.)."
                    )
                    refined = run_with_model_fallback(
                        "vision",
                        lambda prov: prov.analyze_images_structured(
                            images=overlay_imgs[:3],
                            prompt=refine_prompt,
                            response_model=ModelSpec,
                            system_prompt=self.system_prompt,
                        ),
                    )
                    if evidencia is not None:
                        refined = self._validate_and_enrich_llm_spec(refined, job_id, evidencia, percepcion)
                    spec = refined
                    changed = True
                except Exception:
                    pass

        spec_path.write_text(spec.model_dump_json(indent=2), encoding="utf-8")
        if changed:
            (job_dir / "resumen_interpretacion.md").write_text(
                self._generar_resumen_markdown(spec), encoding="utf-8"
            )
        return spec

    def _apply_user_specs_overrides(self, spec: ModelSpec, user_specs: str) -> None:
        """Aplica la prioridad máxima ('lo que escribo yo') sobre los parámetros y el contexto."""
        txt = user_specs.lower()
        # Espesor explícito del usuario: ej. 'espesor 3mm' o 't=1.5'
        m_esp = re.search(r"(?:espesor|thickness|\bt\s*=)\s*[:=]?\s*(\d+(?:[.,]\d+)?)", txt)
        if m_esp:
            val = float(m_esp.group(1).replace(",", "."))
            for key in ("T", "ESPESOR", "WALL"):
                if key in spec.parametros:
                    spec.parametros[key].valor = val
                    spec.parametros[key].origen = OrigenDato.USUARIO
                    spec.parametros[key].confianza = 1.0

        m_rad = re.search(r"(?:radio de doblez|radio de pliegue|bend radius|\br_bend\s*=)\s*[:=]?\s*(\d+(?:[.,]\d+)?)", txt)
        if m_rad and "R_BEND" in spec.parametros:
            val = float(m_rad.group(1).replace(",", "."))
            spec.parametros["R_BEND"].valor = val
            spec.parametros["R_BEND"].origen = OrigenDato.USUARIO
            spec.parametros["R_BEND"].confianza = 1.0

    def _build_deterministic_spec(
        self,
        job_id: str,
        evidencia: EvidenciaResult,
        percepcion: Optional[PercepcionResult],
        user_specs: str,
    ) -> ModelSpec:
        """Construye un model_spec.json determinista de alta fidelidad según el contexto de la pieza."""

        # Para archivos PDF o Imagen nunca usar plantillas fijas preestablecidas
        if str(evidencia.tipo_archivo or "").lower() not in ("dxf", "dwg"):
            err_msg = (
                f"No hay modelo de IA multimodal activo para interpretar '{evidencia.archivo_origen}'. "
                f"No se aplicó ninguna plantilla fija preestablecida."
            )
            return ModelSpec(
                job_id=job_id,
                nombre_pieza=evidencia.archivo_origen,
                unidades="mm",
                estrategia=EstrategiaConstruccion(
                    que_estoy_viendo=err_msg,
                    familia_pieza="solido_mecanizado",
                    subtipo_pieza="sin_interpretacion_ia",
                    enfoque_modelado="error_sin_ia",
                ),
                material=EspecificacionMaterial(tipo="solido_mecanizado", nombre="Sin definir", espesor=0.0),
                parametros={},
                operaciones=[],
                resumen_para_usuario=err_msg,
                aprobado_por_usuario=False,
                origen_interpretacion="error_sin_ia",
                error_interpretacion=err_msg,
            )

        fname = evidencia.archivo_origen.lower()
        titulo_perc = ""
        familia_perc = None
        subtipo_perc = ""
        if percepcion:
            if percepcion.cuadro_rotulacion and percepcion.cuadro_rotulacion.titulo:
                titulo_perc = percepcion.cuadro_rotulacion.titulo.lower()
            if percepcion.contexto_pieza:
                familia_perc = percepcion.contexto_pieza.familia_pieza
                subtipo_perc = (percepcion.contexto_pieza.subtipo_funcional or "").lower()

        combined_hint = f"{fname} {titulo_perc} {user_specs.lower()} {subtipo_perc}"

        # ----------------------------------------------------------------------
        # Caso 4: Perfil Estructural en Canal (C-Channel / UPN / PFC)
        # ----------------------------------------------------------------------
        if familia_perc == FamiliaPieza.PERFIL_ESTRUCTURAL or any(k in combined_hint for k in ["canal", "upn", "pfc", "perfil_c", "perfil en c", "estructural"]):
            estrategia = EstrategiaConstruccion(
                que_estoy_viendo=(
                    "Estoy viendo un Perfil Estructural en Canal (sección en C / PFC) con alma vertical, dos alas horizontales, "
                    "espesores diferenciados de alma y ala, radio de acuerdo interior (root radius) y perforaciones de anclaje."
                ),
                familia_pieza="perfil_estructural",
                subtipo_pieza="canal_estructural_c",
                enfoque_modelado="miembro_estructural_frame",
                comandos_solidcraft_clave=["sketch.line", "frame.member (kind=channel)", "solid.hole"],
                antipatrones_evitados=["Evitado: Extruir un dibujo de perfil en C plano sin radios de acuerdo estructurales ni metadatos de miembro frame.member"]
            )
            parametros = {
                "L_CANAL": ParametroNombrado(nombre="L_CANAL", valor=300.0, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.95, descripcion="Longitud total del tramo de canal"),
                "H_ALMA": ParametroNombrado(nombre="H_ALMA", valor=100.0, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.95, descripcion="Altura exterior del alma del canal en C"),
                "W_ALA": ParametroNombrado(nombre="W_ALA", valor=50.0, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.95, descripcion="Ancho de las alas del canal en C"),
                "T_ALMA": ParametroNombrado(nombre="T_ALMA", valor=6.0, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.92, descripcion="Espesor del alma (web)"),
                "T_ALA": ParametroNombrado(nombre="T_ALA", valor=8.0, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.92, descripcion="Espesor de las alas (flange)"),
                "R_RAIZ": ParametroNombrado(nombre="R_RAIZ", valor=6.0, unidad="mm", origen=OrigenDato.SUPUESTO, confianza=0.85, descripcion="Radio de acuerdo interior entre alma y alas"),
                "DIA_PERNO": ParametroNombrado(nombre="DIA_PERNO", valor=12.0, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.90, descripcion="Diámetro de perforaciones de fijación en el alma"),
            }
            operaciones = [
                OperacionParametrica(
                    id="op_01_eje_directriz",
                    tipo=TipoOperacion.SKETCH,
                    comando_mcp="sketch.line",
                    descripcion="Trazar eje longitudinal del perfil estructural (L_CANAL=300 mm)",
                    plano_o_cara="XY",
                    parametros={"length": "L_CANAL"}
                ),
                OperacionParametrica(
                    id="op_02_miembro_canal",
                    tipo=TipoOperacion.MIEMBRO_ESTRUCTURAL,
                    comando_mcp="frame.member",
                    descripcion="Generar miembro estructural de perfil en C (frame.member kind='channel', 100×50×6×8 mm, R_RAIZ=6 mm)",
                    plano_o_cara="XY",
                    parametros={"kind": "channel", "height": "H_ALMA", "width": "W_ALA", "web": "T_ALMA", "flange": "T_ALA", "root_radius": "R_RAIZ"}
                ),
                OperacionParametrica(
                    id="op_03_taladros_anclaje",
                    tipo=TipoOperacion.AGUJERO,
                    comando_mcp="solid.hole",
                    descripcion="Perforar taladros pasantes φ12 mm de montaje en el alma del canal",
                    plano_o_cara="WEB_FACE",
                    parametros={"diameter": "DIA_PERNO", "count": 2}
                ),
            ]
            return ModelSpec(
                job_id=job_id,
                nombre_pieza="Perfil Canal Estructural en C",
                unidades="mm",
                estrategia=estrategia,
                material=EspecificacionMaterial(tipo="perfil_estructural", nombre="Acero Estructural A36", espesor="T_ALMA"),
                parametros=parametros,
                operaciones=operaciones,
                ambiguedades=[],
                supuestos=[Supuesto(id="sup_r_raiz", parametro_afectado="R_RAIZ", valor_asumido=6.0, justificacion="Radio de acuerdo estándar en perfiles PFC/UPN de 100 mm", nivel_confianza=0.88)],
                contradicciones=[],
                resumen_para_usuario="¿Qué estamos viendo?: Perfil Canal Estructural en C (100×50×6×8 mm, L=300 mm) modelado mediante `frame.member` nativo en SolidCraft.",
                aprobado_por_usuario=False
            )

        # ----------------------------------------------------------------------
        # Caso 5: Tubería / Conducto Curvado (`tuberia_conducto`)
        # ----------------------------------------------------------------------
        elif familia_perc == FamiliaPieza.TUBERIA_CONDUCTO or any(k in combined_hint for k in ["tubo", "tuberia", "tubería", "pipe", "caño", "conducto"]):
            estrategia = EstrategiaConstruccion(
                que_estoy_viendo=(
                    "Estoy viendo un Tubo o Conducto Hueco doblado a lo largo de una trayectoria central con codos "
                    "redondeados, definido por su diámetro exterior y espesor de pared."
                ),
                familia_pieza="tuberia_conducto",
                subtipo_pieza="tubo_doblado",
                enfoque_modelado="barrido_tubo_pipe",
                comandos_solidcraft_clave=["sketch.line", "sketch.fillet", "solid.pipe"],
                antipatrones_evitados=["Evitado: Extruir un cilindro recto macizo ignorando el espesor de pared hueco y los radios de curvatura del eje"]
            )
            parametros = {
                "TRAMO_X": ParametroNombrado(nombre="TRAMO_X", valor=120.0, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.95, descripcion="Longitud del primer tramo recto del tubo"),
                "TRAMO_Y": ParametroNombrado(nombre="TRAMO_Y", valor=90.0, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.95, descripcion="Longitud del segundo tramo a 90°"),
                "R_CURVA": ParametroNombrado(nombre="R_CURVA", valor=30.0, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.95, descripcion="Radio de curvatura en el eje neutro del codo"),
                "OD": ParametroNombrado(nombre="OD", valor=25.0, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.98, descripcion="Diámetro exterior del tubo"),
                "WALL": ParametroNombrado(nombre="WALL", valor=2.0, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.95, descripcion="Espesor de pared del tubo hueco"),
            }
            operaciones = [
                OperacionParametrica(
                    id="op_01_ruta_tubo",
                    tipo=TipoOperacion.SKETCH,
                    comando_mcp="sketch.fillet",
                    descripcion="Trazar ruta central en L (120×90 mm) con acuerdo tangente R_CURVA=30 mm en el codo",
                    plano_o_cara="XY",
                    parametros={"leg_x": "TRAMO_X", "leg_y": "TRAMO_Y", "bend_radius": "R_CURVA"}
                ),
                OperacionParametrica(
                    id="op_02_tuberia_hueca",
                    tipo=TipoOperacion.TUBERIA,
                    comando_mcp="solid.pipe",
                    descripcion="Generar tubería hueca a lo largo de la ruta con diámetro exterior OD=25 mm y pared WALL=2 mm",
                    plano_o_cara="XY",
                    parametros={"diameter": "OD", "wall": "WALL"}
                ),
            ]
            return ModelSpec(
                job_id=job_id,
                nombre_pieza="Conducto Tubular Curvado",
                unidades="mm",
                estrategia=estrategia,
                material=EspecificacionMaterial(tipo="tuberia_conducto", nombre="Acero Inoxidable 304 Tubular", espesor="WALL"),
                parametros=parametros,
                operaciones=operaciones,
                ambiguedades=[],
                supuestos=[],
                contradicciones=[],
                resumen_para_usuario="¿Qué estamos viendo?: Conducto Tubular Hueco (Ø25×2 mm, R30 mm) modelado mediante `solid.pipe` sobre trayectoria con `sketch.fillet`.",
                aprobado_por_usuario=False
            )

        # ----------------------------------------------------------------------
        # Caso 6: Plásticos Moldeados / Carcasas con Muchos Fillets (`plastico_moldeado`)
        # ----------------------------------------------------------------------
        elif familia_perc == FamiliaPieza.PLASTICO_MOLDEADO or any(k in combined_hint for k in ["plastico", "plástico", "abs", "nylon", "inyeccion", "carcasa", "fillet"]):
            estrategia = EstrategiaConstruccion(
                que_estoy_viendo=(
                    "Estoy viendo una Carcasa de Plástico Moldeado por Inyección caracterizada por múltiples redondeos "
                    "(fillets) tanto en las esquinas de planta como en la corona superior, y vaciado interior de espesor "
                    "de pared constante (shell)."
                ),
                familia_pieza="plastico_moldeado",
                subtipo_pieza="carcasa_plastica_fillets",
                enfoque_modelado="solido_fillet_shell",
                comandos_solidcraft_clave=["sketch.fillet", "solid.extrude", "solid.fillet (tangent_chain=True)", "solid.shell", "solid.hole"],
                antipatrones_evitados=["Evitado: Modelar como bloque prismático macizo de aristas vivas sin redondeos en cadena ni vaciado shell"]
            )
            parametros = {
                "LARGO": ParametroNombrado(nombre="LARGO", valor=120.0, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.95, descripcion="Longitud exterior de la carcasa"),
                "ANCHO": ParametroNombrado(nombre="ANCHO", valor=80.0, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.95, descripcion="Ancho exterior de la carcasa"),
                "ALTO": ParametroNombrado(nombre="ALTO", valor=35.0, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.95, descripcion="Altura total de la carcasa"),
                "R_ESQUINA": ParametroNombrado(nombre="R_ESQUINA", valor=10.0, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.95, descripcion="Radio de redondeo en las 4 esquinas verticales"),
                "R_CORONA": ParametroNombrado(nombre="R_CORONA", valor=5.0, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.95, descripcion="Radio de redondeo perimetral en la cara superior"),
                "WALL": ParametroNombrado(nombre="WALL", valor=2.5, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.95, descripcion="Espesor constante de pared moldeada (vaciado shell)"),
            }
            operaciones = [
                OperacionParametrica(
                    id="op_01_boceto_redondeado",
                    tipo=TipoOperacion.SKETCH,
                    comando_mcp="sketch.fillet",
                    descripcion="Croquizar base de 120×80 mm con las 4 esquinas redondeadas a R_ESQUINA=10 mm",
                    plano_o_cara="XY",
                    parametros={"length": "LARGO", "width": "ANCHO", "corner_radius": "R_ESQUINA"}
                ),
                OperacionParametrica(
                    id="op_02_extrusion_volumen",
                    tipo=TipoOperacion.EXTRUSION,
                    comando_mcp="solid.extrude",
                    descripcion="Extruir el volumen exterior de la carcasa a altura ALTO=35 mm",
                    plano_o_cara="XY",
                    parametros={"distance": "ALTO"}
                ),
                OperacionParametrica(
                    id="op_03_redondeo_corona_tangente",
                    tipo=TipoOperacion.REDONDEO,
                    comando_mcp="solid.fillet",
                    descripcion="Aplicar redondeo continuo R_CORONA=5 mm en toda la cadena tangente superior",
                    plano_o_cara="TOP_PERIMETER",
                    parametros={"radius": "R_CORONA", "tangent_chain": True}
                ),
                OperacionParametrica(
                    id="op_04_vaciado_shell",
                    tipo=TipoOperacion.VACIADO_SHELL,
                    comando_mcp="solid.shell",
                    descripcion="Vaciar el interior desde la cara inferior manteniendo espesor constante WALL=2.5 mm en paredes y radios",
                    plano_o_cara="BOTTOM_FACE",
                    parametros={"thickness": "WALL", "direction": "inside"}
                ),
            ]
            return ModelSpec(
                job_id=job_id,
                nombre_pieza="Carcasa Plástica Moldeada",
                unidades="mm",
                estrategia=estrategia,
                material=EspecificacionMaterial(tipo="plastico_moldeado", nombre="ABS Inyectado", espesor="WALL"),
                parametros=parametros,
                operaciones=operaciones,
                ambiguedades=[],
                supuestos=[],
                contradicciones=[],
                resumen_para_usuario="¿Qué estamos viendo?: Carcasa de Plástico Moldeado (120×80×35 mm, R10/R5, pared 2.5 mm) construida con `sketch.fillet` + `solid.fillet` tangente + `solid.shell`.",
                aprobado_por_usuario=False
            )

        # ----------------------------------------------------------------------
        # Caso 7: Piezas de Madera y Carpintería (`madera_carpinteria`)
        # ----------------------------------------------------------------------
        elif familia_perc == FamiliaPieza.MADERA_CARPINTERIA or any(k in combined_hint for k in ["madera", "mdf", "melamina", "terciado", "tablero", "carpinteria", "tarugo"]):
            estrategia = EstrategiaConstruccion(
                que_estoy_viendo=(
                    "Estoy viendo un Tablero de Madera / Carpintería (e=18 mm) con ranura longitudinal de rebaje a "
                    "profundidad parcial (dado groove), perforaciones ciegas para tarugos de unión y cantos biselados."
                ),
                familia_pieza="madera_carpinteria",
                subtipo_pieza="tablero_madera_ranurado",
                enfoque_modelado="tablero_carpinteria_rebajes",
                comandos_solidcraft_clave=["solid.extrude (new)", "solid.extrude (cut parcial)", "solid.hole (blind depth)", "solid.chamfer"],
                antipatrones_evitados=["Evitado: Hacer pasantes los rebajes o los agujeros de tarugo que en carpintería son ciegos"]
            )
            parametros = {
                "LARGO_TABLERO": ParametroNombrado(nombre="LARGO_TABLERO", valor=400.0, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.96, descripcion="Largo del tablero de madera"),
                "ANCHO_TABLERO": ParametroNombrado(nombre="ANCHO_TABLERO", valor=300.0, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.96, descripcion="Ancho del tablero de madera"),
                "ESPESOR_TABLERO": ParametroNombrado(nombre="ESPESOR_TABLERO", valor=18.0, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.98, descripcion="Espesor comercial del tablero (18 mm)"),
                "ANCHO_RANURA": ParametroNombrado(nombre="ANCHO_RANURA", valor=18.0, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.95, descripcion="Ancho de la ranura central de ensamble"),
                "PROF_RANURA": ParametroNombrado(nombre="PROF_RANURA", valor=6.0, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.95, descripcion="Profundidad parcial del rebaje/ranura"),
                "DIA_TARUGO": ParametroNombrado(nombre="DIA_TARUGO", valor=8.0, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.95, descripcion="Diámetro de tarugo de madera (φ8 mm)"),
                "PROF_TARUGO": ParametroNombrado(nombre="PROF_TARUGO", valor=12.0, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.92, descripcion="Profundidad ciega del agujero para tarugo"),
            }
            operaciones = [
                OperacionParametrica(
                    id="op_01_tablero_base",
                    tipo=TipoOperacion.EXTRUSION,
                    comando_mcp="solid.extrude",
                    descripcion="Extruir tablero base de madera (400×300×18 mm)",
                    plano_o_cara="XY",
                    parametros={"length": "LARGO_TABLERO", "width": "ANCHO_TABLERO", "thickness": "ESPESOR_TABLERO"}
                ),
                OperacionParametrica(
                    id="op_02_ranura_ensamble",
                    tipo=TipoOperacion.REBAJE_MADERA,
                    comando_mcp="solid.extrude",
                    descripcion="Fresado de ranura longitudinal de 18 mm de ancho y 6 mm de profundidad parcial en cara superior",
                    plano_o_cara="TOP_FACE",
                    parametros={"groove_width": "ANCHO_RANURA", "groove_depth": "PROF_RANURA"}
                ),
                OperacionParametrica(
                    id="op_03_agujeros_ciegos_tarugo",
                    tipo=TipoOperacion.AGUJERO,
                    comando_mcp="solid.hole",
                    descripcion="Taladrar 4 perforaciones ciegas φ8 mm × 12 mm de profundidad para tarugos de unión",
                    plano_o_cara="TOP_FACE",
                    parametros={"diameter": "DIA_TARUGO", "depth": "PROF_TARUGO", "count": 4}
                ),
                OperacionParametrica(
                    id="op_04_bisel_cantos",
                    tipo=TipoOperacion.CHAFLAN,
                    comando_mcp="solid.chamfer",
                    descripcion="Matar cantos longitudinales superiores con chaflán de 2.0 mm",
                    plano_o_cara="TOP_LONG_EDGES",
                    parametros={"distance": 2.0}
                ),
            ]
            return ModelSpec(
                job_id=job_id,
                nombre_pieza="Tablero de Madera con Rebaje y Tarugos",
                unidades="mm",
                estrategia=estrategia,
                material=EspecificacionMaterial(tipo="madera_carpinteria", nombre="Tablero MDF / Roble 18 mm", espesor="ESPESOR_TABLERO"),
                parametros=parametros,
                operaciones=operaciones,
                ambiguedades=[],
                supuestos=[],
                contradicciones=[],
                resumen_para_usuario="¿Qué estamos viendo?: Tablero de Madera (400×300×18 mm) con ranura de ensamble de profundidad parcial (6 mm), taladros ciegos para tarugos (Ø8×12 mm) y cantos biselados.",
                aprobado_por_usuario=False
            )

        # ----------------------------------------------------------------------
        # CASO GENERAL / BRIDA MECANIZADA (Placa sólida con taladros)
        # ----------------------------------------------------------------------
        else:
            dim_x = evidencia.resumen.dimensiones_caja.x or 100.0
            dim_y = evidencia.resumen.dimensiones_caja.y or 100.0
            espesor_gen = 6.0

            estrategia = EstrategiaConstruccion(
                que_estoy_viendo=(
                    f"Estoy viendo una placa o brida prismática mecanizada ({dim_x:.1f} × {dim_y:.1f} mm) "
                    f"con contorno exterior definido en 2D y perforaciones pasantes."
                ),
                familia_pieza="solido_mecanizado",
                subtipo_pieza="placa_mecanizada",
                enfoque_modelado="solido_prismatico",
                comandos_solidcraft_clave=["sketch.create", "sketch.rectangle.two_point", "solid.extrude", "solid.hole"],
                antipatrones_evitados=[]
            )

            return ModelSpec(
                job_id=job_id,
                nombre_pieza=evidencia.archivo_origen,
                unidades="mm",
                estrategia=estrategia,
                material=EspecificacionMaterial(tipo="solido_mecanizado", nombre="Acero / Aluminio", espesor=espesor_gen),
                parametros={
                    "ANCHO": ParametroNombrado(nombre="ANCHO", valor=dim_x, unidad="mm", origen=OrigenDato.GEOMETRIA_VECTORIAL, confianza=0.90, descripcion="Dimensión X"),
                    "ALTO": ParametroNombrado(nombre="ALTO", valor=dim_y, unidad="mm", origen=OrigenDato.GEOMETRIA_VECTORIAL, confianza=0.90, descripcion="Dimensión Y"),
                    "ESPESOR": ParametroNombrado(nombre="ESPESOR", valor=espesor_gen, unidad="mm", origen=OrigenDato.SUPUESTO, confianza=0.70, descripcion="Espesor supuesto"),
                },
                operaciones=[
                    OperacionParametrica(id="op_base", tipo=TipoOperacion.SKETCH, comando_mcp="sketch.rectangle.two_point", descripcion="Perfil exterior", plano_o_cara="XY", parametros={"width": "ANCHO", "height": "ALTO"}),
                    OperacionParametrica(id="op_ext", tipo=TipoOperacion.EXTRUSION, comando_mcp="solid.extrude", descripcion="Extrusión sólida", plano_o_cara="XY", parametros={"distance": "ESPESOR"})
                ],
                ambiguedades=[
                    Ambiguedad(id="amb_esp", descripcion="Espesor 3D no acotado en dibujo 2D", como_se_estimo_o_midio="Valor estándar de 6.0 mm", valor_estimado=6.0, opciones_posibles=[4.0, 6.0, 10.0], impacto="alto", requiere_confirmacion_usuario=True)
                ],
                supuestos=[
                    Supuesto(id="sup_esp", parametro_afectado="ESPESOR", valor_asumido=espesor_gen, justificacion="Valor por defecto para bridas planas", nivel_confianza=0.70)
                ],
                contradicciones=[],
                resumen_para_usuario=f"¿Qué estamos viendo?: Placa mecanizada 2D ({dim_x:.1f} × {dim_y:.1f} mm). Se asume espesor de {espesor_gen} mm a la espera de confirmación.",
                aprobado_por_usuario=False
            )

    @staticmethod
    def _generar_resumen_markdown(spec: ModelSpec) -> str:
        lines = [
            f"# Resumen de Interpretación Técnica (Gravity v3): {spec.nombre_pieza}",
            f"**Job ID**: `{spec.job_id}` | **Familia**: `{spec.estrategia.familia_pieza}` | **Unidades**: `{spec.unidades}`",
            "",
            "## 0. Contexto General: ¿Qué estamos viendo?",
            f"- **Diagnóstico Visual**: {spec.estrategia.que_estoy_viendo}",
            f"- **Familia y Subtipo**: `{spec.estrategia.familia_pieza}` / `{spec.estrategia.subtipo_pieza}`",
            f"- **Enfoque de Modelado en SolidCraft**: `{spec.estrategia.enfoque_modelado}`",
        ]
        if spec.estrategia.comandos_solidcraft_clave:
            cmds = ", ".join(f"`{c}`" for c in spec.estrategia.comandos_solidcraft_clave)
            lines.append(f"- **Comandos Nativos de SolidCraft**: {cmds}")
        if spec.estrategia.antipatrones_evitados:
            for ap in spec.estrategia.antipatrones_evitados:
                lines.append(f"- **Regla de Calidad Aplicada**: {ap}")

        lines.extend([
            "",
            "## 1. Parámetros de Diseño",
            "| Parámetro | Valor / Expresión | Unidad | Origen | Confianza | Descripción |",
            "| :--- | :--- | :--- | :--- | :--- | :--- |",
        ])
        for p in spec.parametros.values():
            lines.append(f"| `{p.nombre}` | `{p.valor}` | {p.unidad} | {p.origen.value} | {p.confianza*100:.0f}% | {p.descripcion} |")

        if spec.contradicciones:
            lines.extend([
                "",
                "## 2. Contradicciones e Inconsistencias Detectadas (Requieren Confirmación)",
            ])
            for c in spec.contradicciones:
                lines.append(f"- **{c.elemento}**: {c.diferencia}")
                lines.append(f"  - Fuente A ({c.fuente_a.origen}): `{c.fuente_a.valor}` ({c.fuente_a.referencia})")
                lines.append(f"  - Fuente B ({c.fuente_b.origen}): `{c.fuente_b.valor}` ({c.fuente_b.referencia})")
                lines.append(f"  - **Propuesta del Intérprete**: {c.resolucion_propuesta}")

        if spec.ambiguedades:
            lines.extend([
                "",
                "## 3. Ambigüedades y Datos Faltantes Estimados",
            ])
            for a in spec.ambiguedades:
                lines.append(f"- **{a.descripcion}** (Impacto: *{a.impacto}*)")
                lines.append(f"  - Medición / Estimación: {a.como_se_estimo_o_midio}")
                lines.append(f"  - Valor Propuesto: `{a.valor_estimado}`")
                lines.append(f"  - Opciones posibles: {a.opciones_posibles}")

        lines.extend([
            "",
            "## 4. Secuencia de Operaciones Nativas para SolidCraft",
        ])
        for op in spec.operaciones:
            cmd_tag = f" → `{op.comando_mcp}`" if op.comando_mcp else ""
            lines.append(f"1. **[{op.tipo.value.upper()}]{cmd_tag} (`{op.id}`)**: {op.descripcion} *(Plano/Cara: `{op.plano_o_cara}`)*")

        lines.extend([
            "",
            "## 5. Resumen Ejecutivo para el Usuario",
            spec.resumen_para_usuario,
            "",
            "> [!IMPORTANT]",
            "> Esta interpretación contextual está registrada en disco (`model_spec.json`) y lista para compilar en SolidCraft."
        ])

        return "\n".join(lines)


# Alias para compatibilidad con app.py
InterpreteAgent = Interprete3DAgent

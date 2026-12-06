"""
Agente Crítico Visual (Fase 5 — Gravity v3).
Captura o recupera renders del modelo, verifica que la naturaleza del cuerpo coincida
con el contexto de la pieza (ej. sheet_metal=True en chapa metálica), mide el modelo
y detecta discrepancias dimensionales y visuales.
"""
from __future__ import annotations

import base64
import json
import logging
import math
import re
import shutil
import subprocess
from collections import deque
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field

from ..compiler.model_compiler import SOLIDCRAFT_CLI_PATH
from ..compiler.solidcraft_client import SolidCraftClient
from ..config import hidden_subprocess_kwargs


class AssemblyViewMicroAudit(BaseModel):
    """Micro-auditoría visual cerrada por pares de vistas para IAs gratuitas de visión."""
    vista_auditada: str
    silueta_coincide: bool = True
    escalones_y_niveles_correctos: bool = True
    pendientes_correctas: bool = True
    discrepancia_principal: str = ""

logger = logging.getLogger(__name__)

MAX_ITER = 5
TOLERANCIA_MM = 0.1  # ±0.1 mm según el criterio de éxito
MIN_SILHOUETTE_OVERLAP = 0.85  # Solapamiento mínimo exigido en vistas vectoriales limpias (inspect.compare_picture)


class CriticoAgent:
    """
    Agente que verifica el modelo 3D construido contra el plano original y el contexto de la pieza.
    """

    def __init__(self, work_base: str = "work"):
        self.work_base = Path(work_base)
        self.client = SolidCraftClient()

    def run(
        self,
        job_id: str,
        iteration: int = 1,
        visual_audit_ia: bool = False,
        prefer_local_audit: bool = False,
    ) -> dict:
        """
        Ejecuta la crítica metrológica y de siluetas del modelo.
        La auditoría visual VLM extra (Capa 2) solo se ejecuta si `visual_audit_ia=True`
        (priorizando Ollama local si `prefer_local_audit=True`) para ahorrar cuota cloud.
        """
        job_dir = self.work_base / job_id
        cad_dir = job_dir / "cad"
        spec_path = job_dir / "model_spec.json"

        if not spec_path.exists():
            return self._error_report(job_id, iteration, "model_spec.json no encontrado")

        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        parametros = spec.get("parametros", {})

        sc_ok = self.client.is_available()
        discrepancias = []
        advertencias = []
        screenshots = {}
        medidas_reales = {}

        # Cargar resultados previos de ejecucion_cad.json (ej. generados por solidcraft-cli headless)
        ejecucion_path = cad_dir / "ejecucion_cad.json"
        if ejecucion_path.exists():
            try:
                ej_data = json.loads(ejecucion_path.read_text(encoding="utf-8"))
                medidas_reales = ej_data.get("medidas", {}) or {}
                screenshots = ej_data.get("screenshots", {}) or {}
                for err_cad in (ej_data.get("errores") or []):
                    discrepancias.append({
                        "tipo": "error_cad",
                        "parametro": "ejecucion_cad",
                        "descripcion": f"Error durante compilación SolidCraft: {err_cad}",
                        "severidad": "alta",
                    })
            except Exception:
                pass

        # Verificar llamadas_mcp.json por errores silenciosos en operaciones individuales de SolidCraft
        llamadas_path = cad_dir / "llamadas_mcp.json"
        if llamadas_path.exists() and not any(d.get("tipo") == "error_cad" for d in discrepancias):
            try:
                calls = json.loads(llamadas_path.read_text(encoding="utf-8"))
                if isinstance(calls, list):
                    for call_item in calls:
                        res_item = call_item.get("result")
                        cmd_name = str(call_item.get("command") or "")
                        if isinstance(res_item, dict) and res_item.get("error"):
                            if cmd_name in ("ui.screenshot", "ui.render", "view.apply"):
                                advertencias.append(f"Render '{cmd_name}' con aviso: {res_item['error']}")
                            else:
                                discrepancias.append({
                                    "tipo": "error_cad",
                                    "parametro": cmd_name or "cad",
                                    "descripcion": f"Fallo en comando '{cmd_name}': {res_item['error']}",
                                    "severidad": "alta",
                                })
            except Exception:
                pass

        # 1. Si el socket en vivo de SolidCraft está abierto, capturar vistas y medición en tiempo real
        if sc_ok:
            vistas = ["isometric", "front", "top", "left", "right"]
            for vista in vistas:
                img_path = str(cad_dir / f"critico_render_{vista}.png")
                try:
                    self.client.screenshot(img_path, view=vista)
                    screenshots[vista] = img_path
                except Exception as e:
                    advertencias.append(f"Screenshot {vista} falló: {e}")

            try:
                medidas_reales = self.client.measure()
            except Exception as e:
                advertencias.append(f"inspect.measure falló: {e}")

        # 2. Comparación dimensional y verificación de contexto tecnológico (ej. sheet_metal)
        discrepancias += self._compare_dimensions(spec, medidas_reales, parametros)
        verif_spec = spec.get("verificacion_esperada") if isinstance(spec.get("verificacion_esperada"), dict) else {}
        bodies_real = medidas_reales.get("bodies", []) or []
        if int(verif_spec.get("expected_holes_count") or 0) > 0 and bodies_real:
            if not any(isinstance(b.get("face_types"), dict) and len(b.get("face_types") or {}) > 0 for b in bodies_real):
                advertencias.append("Telemetría de caras (`face_types`) no reportada por el motor CAD; conteo cilíndrico omitido.")

        # 3. Comparación visual de silueta 3D vs plano original mediante inspect.compare_picture (SolidCraft .sc)
        comparaciones_vistas, disc_silueta, adv_silueta = self._compare_silhouettes(
            job_dir=job_dir,
            cad_dir=cad_dir,
            sc_ok=sc_ok,
        )
        discrepancias += disc_silueta
        advertencias += adv_silueta

        # 3b. Validación geométrica + micro-auditoría visual de ensamblaje multi-pieza (Gravity v3.6)
        sc_bom = {}
        if ejecucion_path.exists():
            try:
                sc_bom = json.loads(ejecucion_path.read_text(encoding="utf-8")).get("assembly_bom") or {}
            except Exception:
                sc_bom = {}
        validacion_ensamblaje, disc_asm, adv_asm = self._validate_assembly_3d(
            job_dir=job_dir,
            cad_dir=cad_dir,
            spec=spec,
            medidas_reales=medidas_reales,
            sc_bom=sc_bom,
        )
        discrepancias += disc_asm
        advertencias += adv_asm

        # 3c. Capa 2 (Universal PDF/Imagen): Collage 2x2 de renders + Auditoría Visual VLM
        auditoria_visual_vlm = None
        collage_path: Optional[Path] = None
        has_cad_program = bool((spec.get("cad_program") or {}).get("steps"))
        if has_cad_program and not any(d.get("tipo") == "error_cad" for d in discrepancias) and bool(medidas_reales.get("bodies")):
            try:
                from ..ai.local_ollama import local_ollama
                from ..config import settings
                from ..models.evidencia import EvidenciaResult
                from ..models.model_spec import ModelSpec
                from .visual_cad_designer import VisualCadDesignerAgent

                collage_path = VisualCadDesignerAgent.build_render_collage_2x2(cad_dir)
                inputs_dir = job_dir / "inputs"
                input_file = (
                    next((p for p in sorted(inputs_dir.iterdir()) if p.is_file()), None)
                    if inputs_dir.exists()
                    else None
                )
                allow_local_audit = bool(
                    visual_audit_ia
                    and prefer_local_audit
                    and settings.hybrid_local_enabled
                    and settings.local_3d_cad_enabled
                    and local_ollama.pick_vision_model()
                )
                if (
                    visual_audit_ia
                    and collage_path is not None
                    and collage_path.exists()
                    and input_file is not None
                    and (allow_local_audit or settings.active_model_choice != "deterministic:local")
                ):
                    ev_file = job_dir / "evidencia.json"
                    ev_obj = (
                        EvidenciaResult.model_validate_json(ev_file.read_text(encoding="utf-8"))
                        if ev_file.exists()
                        else None
                    )
                    spec_obj = ModelSpec.model_validate(spec)
                    designer = VisualCadDesignerAgent(job_dir=job_dir)
                    audit_res = designer.visual_audit(
                        input_file=input_file,
                        spec=spec_obj,
                        medidas_reales=medidas_reales,
                        collage_path=collage_path,
                        evidencia=ev_obj,
                        prefer_local=prefer_local_audit,
                    )
                    if audit_res is not None:
                        auditoria_visual_vlm = audit_res.model_dump()
                        if not audit_res.aprobado:
                            discrepancias.append({
                                "tipo": "visual_vlm",
                                "parametro": "auditoria_visual_3d",
                                "descripcion": (
                                    "; ".join(audit_res.discrepancias)
                                    or "Discrepancia visual detectada entre el plano original y los renders 3D"
                                ),
                                "accion_correctiva": audit_res.correccion_sugerida or "",
                                "severidad": "alta",
                            })
            except Exception as e:
                advertencias.append(f"Auditoría visual VLM omitida: {e}")

        # 4. Construir informe
        aprobado = len(discrepancias) == 0
        informe = {
            "job_id": job_id,
            "iteracion": iteration,
            "aprobado": aprobado,
            "solidcraft_disponible": sc_ok or bool(medidas_reales.get("bodies")) or bool(sc_bom.get("rows")),
            "medidas_reales": medidas_reales,
            "screenshots": screenshots,
            "render_collage_2x2": str(collage_path) if collage_path else None,
            "comparaciones_vistas": comparaciones_vistas,
            "validacion_ensamblaje": validacion_ensamblaje,
            "auditoria_visual_vlm": auditoria_visual_vlm,
            "discrepancias": discrepancias,
            "advertencias": advertencias,
            "tolerancia_mm": TOLERANCIA_MM,
            "instrucciones_para_interprete": self._gen_instrucciones(discrepancias) if not aprobado else [],
        }

        informe_path = cad_dir / f"critico_iter{iteration}.json"
        informe_path.parent.mkdir(parents=True, exist_ok=True)
        informe_path.write_text(json.dumps(informe, indent=2, ensure_ascii=False), encoding="utf-8")

        resumen = self._gen_resumen(informe)
        (cad_dir / f"critico_resumen_iter{iteration}.md").write_text(resumen, encoding="utf-8")

        logger.info(
            f"[Crítico] job={job_id} iter={iteration} aprobado={aprobado} "
            f"discrepancias={len(discrepancias)}"
        )

        return informe

    def _compare_dimensions(self, spec: dict, medidas: dict, parametros: dict) -> list[dict]:
        """Compara las dimensiones medidas y el tipo de cuerpo (ej. sheet_metal) con el model_spec."""
        discrepancias = []

        if not medidas or not isinstance(medidas, dict):
            return discrepancias

        # Verificar que una pieza de chapa metálica haya sido creada realmente como chapa (sheet_metal: True)
        familia = (
            spec.get("estrategia", {}).get("familia_pieza")
            or spec.get("material", {}).get("tipo", "")
        )
        bodies = medidas.get("bodies", []) or []
        if familia == "chapa_metalica" and bodies:
            is_sm = any(bool(b.get("sheet_metal", False)) for b in bodies)
            if not is_sm:
                discrepancias.append({
                    "tipo": "contexto_tecnologico",
                    "parametro": "sheet_metal",
                    "descripcion": "La pieza es de chapa metálica pero el cuerpo 3D fue construido como sólido común (sheet_metal=False)",
                    "esperado": True,
                    "real": False,
                    "diferencia": 1.0,
                    "severidad": "alta",
                })

        verif = spec.get("verificacion_esperada") if isinstance(spec.get("verificacion_esperada"), dict) else {}
        cad_prog = spec.get("cad_program") if isinstance(spec.get("cad_program"), dict) else {}
        has_universal_ir = bool(verif) or bool(cad_prog.get("steps")) or bool(spec.get("solidcraft_script"))

        if has_universal_ir and not bodies:
            discrepancias.append({
                "tipo": "geometria_invalida",
                "parametro": "bodies",
                "descripcion": "El programa CAD IR no generó ningún cuerpo 3D válido.",
                "severidad": "alta",
            })
            return discrepancias

        bbox = medidas.get("bounding_box", medidas.get("bbox", {}))
        if not bbox and bodies:
            xs, ys, zs = [], [], []
            for b in bodies:
                raw_b = b.get("bbox") or {}
                if "min" in raw_b and "max" in raw_b and len(raw_b["min"]) == 3 and len(raw_b["max"]) == 3:
                    xs.extend([float(raw_b["min"][0]), float(raw_b["max"][0])])
                    ys.extend([float(raw_b["min"][1]), float(raw_b["max"][1])])
                    zs.extend([float(raw_b["min"][2]), float(raw_b["max"][2])])
            if xs and ys and zs:
                bbox = {
                    "width": max(xs) - min(xs),
                    "length": max(ys) - min(ys),
                    "height": max(zs) - min(zs),
                }
        if not bbox:
            return discrepancias

        real_x = float(bbox.get("width", bbox.get("x", 0)))
        real_y = float(bbox.get("length", bbox.get("y", 0)))
        real_z = float(bbox.get("height", bbox.get("z", 0)))

        # Verificación metrológica universal declarada por CAD IR (`verificacion_esperada` / `cad_program`)
        if has_universal_ir:
            if bodies and not any(bool(b.get("closed", True)) for b in bodies):
                discrepancias.append({
                    "tipo": "geometria_invalida",
                    "parametro": "closed",
                    "descripcion": "El cuerpo 3D generado está abierto (closed=False).",
                    "severidad": "alta",
                })
            if verif.get("is_sheet_metal") is True and bodies and not any(bool(b.get("sheet_metal", False)) for b in bodies):
                if not any(d.get("parametro") == "sheet_metal" for d in discrepancias):
                    discrepancias.append({
                        "tipo": "contexto_tecnologico",
                        "parametro": "sheet_metal",
                        "descripcion": "La verificación esperaba una pieza de chapa metálica (sheet_metal=True) pero se obtuvo False.",
                        "esperado": True,
                        "real": False,
                        "diferencia": 1.0,
                        "severidad": "alta",
                    })
            exp_bbox = verif.get("bbox_mm")
            if (
                isinstance(exp_bbox, list)
                and len(exp_bbox) == 3
                and all(isinstance(v, (int, float)) and not isinstance(v, bool) and float(v) > 0 for v in exp_bbox)
            ):
                real_sorted = sorted([real_x, real_y, real_z])
                exp_sorted = sorted([float(v) for v in exp_bbox])
                for idx_axis, (exp_v, real_v) in enumerate(zip(exp_sorted, real_sorted), 1):
                    tol = max(0.5, 0.015 * exp_v)
                    diff = abs(real_v - exp_v)
                    if diff > tol:
                        discrepancias.append({
                            "tipo": "dimension",
                            "parametro": f"bbox_eje_{idx_axis}",
                            "descripcion": (
                                f"Dimensión envolvente ordenada #{idx_axis} "
                                f"(esperada {exp_v:.2f} mm vs real {real_v:.2f} mm)"
                            ),
                            "esperado": round(exp_v, 3),
                            "real": round(real_v, 3),
                            "diferencia": round(diff, 3),
                            "severidad": "alta" if diff > max(2.0, 0.05 * exp_v) else "media",
                        })
            exp_holes = int(verif.get("expected_holes_count") or 0)
            if exp_holes > 0 and bodies:
                has_face_types = any(isinstance(b.get("face_types"), dict) and len(b.get("face_types") or {}) > 0 for b in bodies)
                if has_face_types:
                    cyl_total = sum(int((b.get("face_types") or {}).get("cylinder", 0)) for b in bodies)
                    if cyl_total == 0:
                        discrepancias.append({
                            "tipo": "topologia_incompleta",
                            "parametro": "agujeros",
                            "descripcion": (
                                f"Se esperaban {exp_holes} agujeros/ranuras, pero el cuerpo 3D no tiene caras cilíndricas (cylinder=0)."
                            ),
                            "esperado": exp_holes,
                            "real": 0,
                            "diferencia": float(exp_holes),
                            "severidad": "alta",
                        })
            return discrepancias

        checks = []

        for param_name, esperado, real_val, descripcion in checks:
            if real_val > 0:
                diferencia = abs(real_val - esperado)
                if diferencia > TOLERANCIA_MM:
                    discrepancias.append({
                        "tipo": "dimension",
                        "parametro": param_name,
                        "descripcion": descripcion,
                        "esperado": esperado,
                        "real": round(real_val, 3),
                        "diferencia": round(diferencia, 3),
                        "severidad": "alta" if diferencia > 1.0 else "media",
                    })

        return discrepancias

    def _compare_silhouettes(
        self,
        job_dir: Path,
        cad_dir: Path,
        sc_ok: bool,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
        """
        Gravity v3: Compara las siluetas ortogonales del modelo 3D contra los recortes del plano original
        mediante `inspect.compare_picture` (en vivo o headless vía solidcraft-cli eval).
        """
        comparaciones: list[dict[str, Any]] = []
        discrepancias: list[dict[str, Any]] = []
        advertencias: list[str] = []

        evidencia_path = job_dir / "evidencia.json"
        if not evidencia_path.exists():
            return comparaciones, discrepancias, advertencias

        try:
            ev_data = json.loads(evidencia_path.read_text(encoding="utf-8"))
        except Exception:
            return comparaciones, discrepancias, advertencias

        vistas_pdf = ev_data.get("vistas_pdf", []) or []
        if not vistas_pdf:
            return comparaciones, discrepancias, advertencias

        # Mapa de vistas ortogonales: tipo_vista -> lista de vistas candidatas en SolidCraft
        sc_view_candidates = {
            "planta": ["top"],
            "alzado": ["front"],
            "lateral": ["right", "left"],
        }

        targets: list[tuple[str, str, list[str], dict[str, Any]]] = []
        for vp in vistas_pdf:
            tipo = vp.get("tipo_sugerido", "")
            if vp.get("apto_compare_picture") is False:
                advertencias.append(
                    f"Vista '{tipo}': comparación automática de silueta omitida porque la imagen es monocroma "
                    f"B/N con líneas de cota negras adheridas al contorno."
                )
                continue
            # Priorizar silueta rectificada cuando proviene de imagen raster sin escala
            sil_rect = vp.get("ruta_crop_silueta_rectificada")
            sil_raw = vp.get("ruta_crop_silueta")
            sil_path = sil_rect if (sil_rect and Path(sil_rect).exists()) else sil_raw
            if tipo in sc_view_candidates and sil_path and Path(sil_path).exists():
                targets.append((tipo, sil_path, sc_view_candidates[tipo], vp))

        if not targets:
            return comparaciones, discrepancias, advertencias

        sc_file = cad_dir / f"{job_dir.name}.sc"
        cli_available = SOLIDCRAFT_CLI_PATH.exists() and sc_file.exists()

        if not sc_ok and not cli_available:
            return comparaciones, discrepancias, advertencias

        # Ejecutar compare_picture por cada vista (eligiendo mejor orientación en lateral right/left)
        raw_calls: list[tuple[str, str, str, dict[str, Any], dict[str, Any], Optional[Path]]] = []
        if sc_ok:
            for tipo, ref_path, cand_views, vp_meta in targets:
                best_res: Optional[dict[str, Any]] = None
                best_view = cand_views[0]
                best_ov: Optional[Path] = None
                for v_sc in cand_views:
                    cand_ov = cad_dir / f"overlay_{tipo}_{v_sc}.png"
                    try:
                        r = self.client.compare_picture(
                            reference=ref_path,
                            view=v_sc,
                            part_fills_crop=False,
                            overlay=str(cand_ov.resolve()),
                        )
                        if best_res is None or float(r.get("overlap", 0.0)) > float(best_res.get("overlap", 0.0)):
                            best_res = r
                            best_view = v_sc
                            best_ov = cand_ov
                    except Exception as e:
                        advertencias.append(f"inspect.compare_picture({tipo}/{v_sc}) falló: {e}")
                if best_res is not None:
                    raw_calls.append((tipo, ref_path, best_view, best_res, vp_meta, best_ov))
        elif cli_available:
            script_items: list[dict[str, Any]] = []
            meta_index: list[tuple[str, str, str, dict[str, Any], Path]] = []
            for tipo, ref_path, cand_views, vp_meta in targets:
                for v_sc in cand_views:
                    cand_ov = cad_dir / f"overlay_{tipo}_{v_sc}.png"
                    script_items.append({
                        "command": "inspect.compare_picture",
                        "params": {
                            "reference": str(Path(ref_path).resolve()),
                            "view": v_sc,
                            "part_fills_crop": False,
                            "fit": "width",
                            "overlay": str(cand_ov.resolve()),
                        },
                    })
                    meta_index.append((tipo, ref_path, v_sc, vp_meta, cand_ov))

            cmp_script = cad_dir / "compare_picture_script.json"
            cmp_script.write_text(json.dumps(script_items, indent=2, ensure_ascii=False), encoding="utf-8")
            try:
                proc = subprocess.run(
                    [str(SOLIDCRAFT_CLI_PATH), "run", str(cmp_script), "--in", str(sc_file), "--results", "--allow-errors"],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    timeout=30,
                    **hidden_subprocess_kwargs(),
                )
                if proc.stdout.strip():
                    cli_out = json.loads(proc.stdout)
                    grouped: dict[str, tuple[str, str, dict[str, Any], dict[str, Any], Path]] = {}
                    for idx, res_obj in enumerate(cli_out):
                        if idx < len(meta_index) and isinstance(res_obj, dict) and "overlap" in res_obj:
                            tipo, ref_path, v_sc, vp_meta, cand_ov = meta_index[idx]
                            prev = grouped.get(tipo)
                            if prev is None or float(res_obj.get("overlap", 0.0)) > float(prev[2].get("overlap", 0.0)):
                                grouped[tipo] = (ref_path, v_sc, res_obj, vp_meta, cand_ov)
                    for tipo, (ref_path, v_sc, res_obj, vp_meta, cand_ov) in grouped.items():
                        raw_calls.append((tipo, ref_path, v_sc, res_obj, vp_meta, cand_ov))
            except Exception as e:
                advertencias.append(f"solidcraft-cli compare_picture falló: {e}")

        for tipo, ref_path, sc_view, res, vp_meta, cand_ov_path in raw_calls:
            overlap = round(float(res.get("overlap", 0.0)), 4)
            aspect_mismatch = round(float(res.get("aspect_mismatch", 1.0)), 4)
            model_box = (res.get("model") or {}).get("box_mm")
            edges = res.get("edges", {}) or {}
            edges_summary: dict[str, float] = {}
            max_edge_err = 0.0
            for side_k, vals in edges.items():
                if isinstance(vals, list):
                    nums = [abs(float(v)) for v in vals if isinstance(v, (int, float))]
                    if nums:
                        m_side = round(max(nums), 3)
                        edges_summary[side_k] = m_side
                        max_edge_err = max(max_edge_err, m_side)
            max_edge_err = round(max_edge_err, 3)

            overlay_path = cad_dir / f"overlay_{tipo}.png"
            ov_field = res.get("overlay")
            src_ov: Optional[Path] = None
            if isinstance(ov_field, str) and ov_field.strip() and Path(ov_field).exists():
                src_ov = Path(ov_field)
            elif cand_ov_path is not None and cand_ov_path.exists():
                src_ov = cand_ov_path
            if src_ov is not None:
                try:
                    if src_ov.resolve() != overlay_path.resolve():
                        shutil.copy2(src_ov, overlay_path)
                except Exception:
                    pass
            if not overlay_path.exists():
                ov_b64 = res.get("overlay_png")
                if isinstance(ov_b64, str) and ov_b64:
                    try:
                        overlay_path.write_bytes(base64.b64decode(ov_b64))
                    except Exception:
                        pass

            coincide = overlap >= MIN_SILHOUETTE_OVERLAP
            disc_list = []
            if not coincide:
                ratios_inv = vp_meta.get("ratios_invariantes", {}) or {}
                rect_ratio = ratios_inv.get("rectified_aspect_w_over_h")
                hint_parts = []
                if abs(aspect_mismatch - 1.0) > 0.12:
                    hint_parts.append(f"proporción modelo vs plano difiere (aspect_mismatch={aspect_mismatch:.2f}, ratio esperado={rect_ratio})")
                if edges_summary:
                    hint_parts.append(f"errores borde={edges_summary}")
                extra_diag = ("; " + " | ".join(hint_parts)) if hint_parts else ""
                msg = (
                    f"Silueta en vista '{tipo}' ({sc_view}) difiere del plano original: "
                    f"overlap={overlap:.2%} (< {MIN_SILHOUETTE_OVERLAP:.0%}), desviación máx borde={max_edge_err:.2f} mm{extra_diag}"
                )
                disc_list.append(msg)
                discrepancias.append({
                    "tipo": "visual_silueta",
                    "parametro": f"silueta_{tipo}",
                    "descripcion": msg,
                    "esperado": 1.0,
                    "real": overlap,
                    "diferencia": round(1.0 - overlap, 4),
                    "aspect_mismatch": aspect_mismatch,
                    "edges_summary": edges_summary,
                    "model_box_mm": model_box,
                    "ruta_overlay": str(overlay_path) if overlay_path.exists() else None,
                    "severidad": "alta",
                })

            comparaciones.append({
                "vista": tipo,
                "vista_solidcraft": sc_view,
                "ruta_render": str(cad_dir / f"render_{sc_view}.png"),
                "ruta_referencia_recorte": ref_path,
                "ruta_overlay": str(overlay_path) if overlay_path.exists() else None,
                "similitud_estimada": overlap,
                "aspect_mismatch": aspect_mismatch,
                "desviacion_max_borde_mm": max_edge_err,
                "edges_summary": edges_summary,
                "coincide_silueta": coincide,
                "coinciden_agujeros": True,
                "discrepancias_visuales": disc_list,
            })

        return comparaciones, discrepancias, advertencias

    # ------------------------------------------------------------------ #
    # SOLUCIÓN C: VALIDADOR DE ENSAMBLAJES 3D (DETERMINISTA + IA GRATUITA)
    # ------------------------------------------------------------------ #
    @staticmethod
    def _seg_to_seg_dist_3d(a0: list[float], a1: list[float], b0: list[float], b1: list[float]) -> float:
        """Distancia euclidiana mínima entre dos segmentos 3D [a0, a1] y [b0, b1]."""
        u = (a1[0] - a0[0], a1[1] - a0[1], a1[2] - a0[2])
        v = (b1[0] - b0[0], b1[1] - b0[1], b1[2] - b0[2])
        w = (a0[0] - b0[0], a0[1] - b0[1], a0[2] - b0[2])
        a = u[0] * u[0] + u[1] * u[1] + u[2] * u[2]
        b = u[0] * v[0] + u[1] * v[1] + u[2] * v[2]
        c = v[0] * v[0] + v[1] * v[1] + v[2] * v[2]
        d = u[0] * w[0] + u[1] * w[1] + u[2] * w[2]
        e = v[0] * w[0] + v[1] * w[1] + v[2] * w[2]
        D = a * c - b * b
        SMALL = 1e-8
        sc, sN, sD = 0.0, 0.0, D
        tc, tN, tD = 0.0, 0.0, D

        if D < SMALL:
            sN, sD = 0.0, 1.0
            tN, tD = e, c
        else:
            sN = b * e - c * d
            tN = a * e - b * d
            if sN < 0.0:
                sN = 0.0
                tN = e
                tD = c
            elif sN > sD:
                sN = sD
                tN = e + b
                tD = c

        if tN < 0.0:
            tN = 0.0
            if -d < 0.0:
                sN = 0.0
            elif -d > a:
                sN = sD
            else:
                sN = -d
                sD = a
        elif tN > tD:
            tN = tD
            if (-d + b) < 0.0:
                sN = 0.0
            elif (-d + b) > a:
                sN = sD
            else:
                sN = -d + b
                sD = a

        sc = 0.0 if abs(sN) < SMALL else sN / sD
        tc = 0.0 if abs(tN) < SMALL else tN / tD
        dx = w[0] + sc * u[0] - tc * v[0]
        dy = w[1] + sc * u[1] - tc * v[1]
        dz = w[2] + sc * u[2] - tc * v[2]
        return math.sqrt(dx * dx + dy * dy + dz * dz)

    @staticmethod
    def _instance_aabb(ins: dict, pieza_meta: dict) -> tuple[list[float], list[float]]:
        """Calcula la caja AABB aproximada de una instancia tipo placa/panel considerando rotación."""
        p = ins.get("posicion_mm") or [0.0, 0.0, 0.0]
        rot = ins.get("rotacion_deg") or [0.0, 0.0, 0.0]
        L = float(pieza_meta.get("largo_mm") or 250.0)
        W = float(pieza_meta.get("ancho_mm") or L)
        T = float(pieza_meta.get("alto_mm") or pieza_meta.get("espesor_mm") or 10.0)
        rx = abs(float(rot[0])) % 180.0
        ry = abs(float(rot[1])) % 180.0
        # Si está rotada ~90° en X o Y, intercambiar ejes para envolvente conservadora
        sx, sy, sz = L, W, T
        if 45.0 <= ry <= 135.0:
            sx, sz = T, L
        elif 45.0 <= rx <= 135.0:
            sy, sz = T, W
        hx, hy, hz = sx / 2.0, sy / 2.0, sz / 2.0
        return [p[0] - hx, p[1] - hy, p[2] - hz], [p[0] + hx, p[1] + hy, p[2] + hz]

    @staticmethod
    def _aabb_dist_3d(b1: tuple[list[float], list[float]], b2: tuple[list[float], list[float]]) -> float:
        d2 = 0.0
        for k in range(3):
            if b1[1][k] < b2[0][k]:
                d2 += (b2[0][k] - b1[1][k]) ** 2
            elif b2[1][k] < b1[0][k]:
                d2 += (b1[0][k] - b2[1][k]) ** 2
        return math.sqrt(d2)

    @classmethod
    def _seg_to_aabb_dist_3d(cls, s0: list[float], s1: list[float], box: tuple[list[float], list[float]]) -> float:
        best = 1e9
        for i in range(11):
            t = i / 10.0
            pt = [s0[k] + t * (s1[k] - s0[k]) for k in range(3)]
            d = cls._aabb_dist_3d((pt, pt), box)
            if d < best:
                best = d
        return best

    def _validate_assembly_3d(
        self,
        job_dir: Path,
        cad_dir: Path,
        spec: dict,
        medidas_reales: dict,
        sc_bom: dict,
    ) -> tuple[dict[str, Any], list[dict[str, Any]], list[str]]:
        """
        Validador en 2 capas para ensamblajes 3D multi-pieza:
          Capa 1 (Determinista, 0 tokens):
            - Prueba de pendientes contra cotas angulares del plano
            - Prueba de conectividad / miembros flotantes (BFS desde cota suelo)
            - Verificación de envolvente Z y conteo BOM nativo
          Capa 2 (Opcional con IA Gratuita de visión):
            - Micro-auditoría por pares de vistas recortadas limpias
        """
        layout_path = job_dir / "assembly_layout.json"
        if not layout_path.exists():
            return {}, [], []

        try:
            layout = json.loads(layout_path.read_text(encoding="utf-8"))
        except Exception:
            return {}, [], []

        instancias = layout.get("instancias") or []
        piezas = layout.get("piezas") or []
        if not instancias:
            return {}, [], []

        modo_ensamblaje = str(layout.get("modo_ensamblaje") or "kit_ordenado")
        pieza_by_code = {str(p.get("part_code") or ""): p for p in piezas}
        discrepancias: list[dict[str, Any]] = []
        advertencias: list[str] = []

        ev_data: dict[str, Any] = {}
        ev_path = job_dir / "evidencia.json"
        if ev_path.exists():
            try:
                ev_data = json.loads(ev_path.read_text(encoding="utf-8"))
            except Exception:
                ev_data = {}

        textos = ev_data.get("textos") or []

        # ------------------------------------------------------------------
        # CAPA 1A: Prueba de pendientes contra anotaciones angulares del plano
        # ------------------------------------------------------------------
        explicit_slopes: set[float] = set()
        for t in textos:
            txt = str(t.get("texto") or "")
            for m in re.finditer(r"(\d+(?:[.,]\d+)?)\s*°", txt):
                try:
                    ang_v = float(m.group(1).replace(",", "."))
                except Exception:
                    continue
                if ang_v in (90.0, 180.0, 360.0, 0.0):
                    continue
                # Incluir ángulo directo y complementario a 90° (ej. 84.5° <-> 5.5°)
                pitch_cand = 90.0 - ang_v if ang_v > 45.0 else ang_v
                if 1.0 <= pitch_cand <= 38.0:
                    explicit_slopes.add(round(pitch_cand, 2))

        slope_issues: list[dict[str, Any]] = []
        if explicit_slopes and modo_ensamblaje != "kit_ordenado":
            for ins in instancias:
                p1 = ins.get("posicion_mm")
                p2 = ins.get("punto_fin_mm")
                zona = str(ins.get("zona_o_eje") or "")
                if not (isinstance(p1, list) and isinstance(p2, list) and len(p1) == 3 and len(p2) == 3):
                    continue
                if "arriostramiento" in zona.lower():
                    continue
                horiz = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
                dz = abs(p2[2] - p1[2])
                if horiz < 300.0 or dz < 20.0:
                    continue
                pitch = round(math.degrees(math.atan2(dz, horiz)), 2)
                if 1.0 <= pitch <= 38.0:
                    best_exp = min(explicit_slopes, key=lambda s: abs(s - pitch))
                    if abs(pitch - best_exp) > 4.0:
                        slope_issues.append({
                            "instance_id": ins.get("instance_id"),
                            "nombre": ins.get("nombre_pieza"),
                            "zona": zona,
                            "pendiente_real_deg": pitch,
                            "pendiente_esperada_deg": best_exp,
                        })

        if slope_issues:
            s0 = slope_issues[0]
            discrepancias.append({
                "tipo": "pendiente_inconsistente",
                "parametro": "pendiente_cubierta",
                "descripcion": (
                    f"{len(slope_issues)} viga(s)/cabio(s) inclinados tienen pendiente {s0['pendiente_real_deg']}° "
                    f"incompatible con la cota angular del plano ({s0['pendiente_esperada_deg']}°), ej. '{s0['zona']}'"
                ),
                "esperado": s0["pendiente_esperada_deg"],
                "real": s0["pendiente_real_deg"],
                "diferencia": round(abs(s0["pendiente_real_deg"] - s0["pendiente_esperada_deg"]), 2),
                "severidad": "alta",
            })

        # ------------------------------------------------------------------
        # CAPA 1B: Prueba de conectividad 3D / Miembros flotantes (BFS)
        # ------------------------------------------------------------------
        floating_members: list[dict[str, Any]] = []
        if modo_ensamblaje != "kit_ordenado" and len(instancias) >= 2:
            reps: list[dict[str, Any]] = []
            for ins in instancias:
                segs: list[tuple[list[float], list[float]]] = []
                traj = ins.get("trayectoria_curva") or []
                if traj:
                    for seg in traj:
                        if seg.get("tipo") == "arc" and seg.get("punto_medio_mm"):
                            segs.append((seg["inicio_mm"], seg["punto_medio_mm"]))
                            segs.append((seg["punto_medio_mm"], seg["fin_mm"]))
                        else:
                            segs.append((seg["inicio_mm"], seg["fin_mm"]))
                elif isinstance(ins.get("punto_fin_mm"), list) and len(ins["punto_fin_mm"]) == 3:
                    segs.append((ins["posicion_mm"], ins["punto_fin_mm"]))

                if segs:
                    min_z = min(min(s[0][2], s[1][2]) for s in segs)
                    reps.append({"kind": "segs", "segs": segs, "min_z": min_z, "ins": ins})
                else:
                    p_meta = pieza_by_code.get(str(ins.get("part_code") or ""), {})
                    box = self._instance_aabb(ins, p_meta)
                    reps.append({"kind": "box", "box": box, "min_z": box[0][2], "ins": ins})

            n_rep = len(reps)
            adj: list[list[int]] = [[] for _ in range(n_rep)]
            conn_tol = 450.0
            for i in range(n_rep):
                ri = reps[i]
                for j in range(i + 1, n_rep):
                    rj = reps[j]
                    if ri["kind"] == "segs" and rj["kind"] == "segs":
                        d = min(
                            self._seg_to_seg_dist_3d(sa0, sa1, sb0, sb1)
                            for sa0, sa1 in ri["segs"]
                            for sb0, sb1 in rj["segs"]
                        )
                    elif ri["kind"] == "box" and rj["kind"] == "box":
                        d = self._aabb_dist_3d(ri["box"], rj["box"])
                    elif ri["kind"] == "segs":
                        d = min(self._seg_to_aabb_dist_3d(sa0, sa1, rj["box"]) for sa0, sa1 in ri["segs"])
                    else:
                        d = min(self._seg_to_aabb_dist_3d(sb0, sb1, ri["box"]) for sb0, sb1 in rj["segs"])
                    if d <= conn_tol:
                        adj[i].append(j)
                        adj[j].append(i)

            grounded = [i for i, r in enumerate(reps) if r["min_z"] <= 140.0]
            visited = set(grounded)
            q = deque(grounded)
            while q:
                cur = q.popleft()
                for nxt in adj[cur]:
                    if nxt not in visited:
                        visited.add(nxt)
                        q.append(nxt)

            for i in range(n_rep):
                if i not in visited:
                    ins = reps[i]["ins"]
                    floating_members.append({
                        "instance_id": ins.get("instance_id"),
                        "nombre": ins.get("nombre_pieza"),
                        "zona": ins.get("zona_o_eje"),
                        "min_z_mm": round(reps[i]["min_z"], 1),
                    })

            if floating_members:
                f0 = floating_members[0]
                discrepancias.append({
                    "tipo": "miembro_flotante",
                    "parametro": "conectividad_3d",
                    "descripcion": (
                        f"Se detectaron {len(floating_members)} miembro(s) desconectados o flotando en 3D "
                        f"(ej. '{f0['nombre']}' en '{f0['zona']}', Z_min={f0['min_z_mm']} mm)."
                    ),
                    "esperado": 0,
                    "real": len(floating_members),
                    "diferencia": float(len(floating_members)),
                    "severidad": "alta",
                })

        # ------------------------------------------------------------------
        # CAPA 1C: Consistencia de datum +Z y conteo BOM en SolidCraft
        # ------------------------------------------------------------------
        pos_datums: list[float] = []
        for t in textos:
            s = str(t.get("texto") or "").strip()
            if s.startswith("+") and re.fullmatch(r"^\+\d+(?:[.,]\d+)?$", s):
                try:
                    v = float(s.replace(",", "."))
                    if 1500.0 <= v <= 25000.0:
                        pos_datums.append(v)
                except Exception:
                    pass
        bbox_z = float((layout.get("bounding_box_mm") or {}).get("z") or 0.0)
        if pos_datums and bbox_z > 0.0 and modo_ensamblaje != "kit_ordenado":
            max_datum = max(pos_datums)
            if abs(bbox_z - max_datum) > 750.0:
                discrepancias.append({
                    "tipo": "dimension",
                    "parametro": "altura_global_ensamblaje",
                    "descripcion": "Altura total Z del ensamblaje difiere de la cota máxima +Z del plano",
                    "esperado": max_datum,
                    "real": bbox_z,
                    "diferencia": round(abs(bbox_z - max_datum), 1),
                    "severidad": "alta",
                })

        sc_occ = sc_bom.get("total_occurrences") if isinstance(sc_bom, dict) else None
        if isinstance(sc_occ, int) and sc_occ != len(instancias):
            discrepancias.append({
                "tipo": "bom_incompleto",
                "parametro": "total_occurrences",
                "descripcion": "Las instancias compiladas en SolidCraft no coinciden con assembly_layout.json",
                "esperado": float(len(instancias)),
                "real": float(sc_occ),
                "diferencia": float(abs(len(instancias) - sc_occ)),
                "severidad": "alta",
            })

        # ------------------------------------------------------------------
        # CAPA 2: Micro-auditoría visual por pares de vistas con IA Gratuita
        # ------------------------------------------------------------------
        auditoria_visual_ia: list[dict[str, Any]] = []
        try:
            from ..ai import run_with_model_fallback
            from ..config import settings

            ref_crops = layout.get("vistas_referencia_recortes") or {}
            if settings.active_model_choice != "deterministic:local" and ref_crops:
                view_pairs = [
                    ("lateral", ref_crops.get("lateral"), cad_dir / "render_right.png"),
                    ("frontal", ref_crops.get("frontal"), cad_dir / "render_front.png"),
                ]
                for v_name, ref_p_str, ren_p in view_pairs:
                    if not ref_p_str or not Path(ref_p_str).exists() or not ren_p.exists():
                        continue
                    ref_bytes = Path(ref_p_str).read_bytes()
                    ren_bytes = ren_p.read_bytes()
                    prompt = (
                        f"Compara estas 2 imágenes de la vista '{v_name}' de una estructura: "
                        "Imagen 1 = plano técnico 2D limpio del cliente; Imagen 2 = render de nuestro modelo 3D.\n"
                        "Evalúa únicamente:\n"
                        "1) ¿Coincide la silueta general (escalones de altura/marquesinas)?\n"
                        "2) ¿Están correctos los niveles principales y apoyos?\n"
                        "3) ¿Coinciden las pendientes de techos o faldones?\n"
                        "Responde JSON estricto."
                    )
                    audit: AssemblyViewMicroAudit = run_with_model_fallback(
                        "vision",
                        lambda prov, rb=ref_bytes, rnb=ren_bytes, pr=prompt: prov.analyze_images_structured(
                            images=[(rb, "image/png"), (rnb, "image/png")],
                            prompt=pr,
                            response_model=AssemblyViewMicroAudit,
                            system_prompt="Eres un inspector visual CAD conciso.",
                        ),
                    )
                    audit_dict = audit.model_dump()
                    auditoria_visual_ia.append(audit_dict)
                    if not audit.silueta_coincide and (
                        not audit.escalones_y_niveles_correctos or not audit.pendientes_correctas
                    ) and len(audit.discrepancia_principal.strip()) > 10:
                        advertencias.append(
                            f"Auditoría visual IA ({v_name}): {audit.discrepancia_principal.strip()}"
                        )
        except Exception as e:
            advertencias.append(f"Micro-auditoría visual IA omitida: {e}")

        report = {
            "capa_1_determinista": {
                "modo_ensamblaje": modo_ensamblaje,
                "total_instancias": len(instancias),
                "pendientes_explicitas_plano_deg": sorted(explicit_slopes),
                "errores_pendiente": slope_issues,
                "miembros_flotantes": floating_members,
                "bom_solidcraft_occurrences": sc_occ,
                "aprobado_determinista": len(discrepancias) == 0,
            },
            "auditoria_visual_ia": auditoria_visual_ia,
        }
        return report, discrepancias, advertencias

    def _gen_instrucciones(self, discrepancias: list[dict]) -> list[str]:
        instrucciones = []
        for d in discrepancias:
            if d.get("tipo") == "dimension":
                pname = d.get("parametro", "")
                tag = f" [parametro={pname}]" if pname else ""
                instrucciones.append(
                    f"Corregir {d['descripcion']}{tag}: esperado={d['esperado']} real={d['real']} "
                    f"(diferencia={d['diferencia']:.2f} mm)"
                )
            elif d.get("tipo") == "visual_vlm":
                accion = str(d.get("accion_correctiva") or "").strip()
                desc = str(d.get("descripcion") or "Discrepancia visual 3D")
                if accion:
                    instrucciones.append(f"Corregir geometría según auditoría visual 3D: {desc}. Sugerencia: {accion}")
                else:
                    instrucciones.append(f"Corregir geometría según auditoría visual 3D: {desc}")
            else:
                instrucciones.append(f"Revisar contexto/visual: {d['descripcion']}")
        return instrucciones

    def _gen_resumen(self, informe: dict) -> str:
        lines = [
            f"# Informe Crítico Visual (Gravity v3) — {informe['job_id']}",
            f"**Iteración:** {informe['iteracion']}",
            f"**Estado:** {'✅ APROBADO' if informe['aprobado'] else '❌ DISCREPANCIAS'}",
            f"**Motor SolidCraft verificado:** {'Sí' if informe['solidcraft_disponible'] else 'No'}",
            "",
        ]
        if informe.get("medidas_reales"):
            m = informe["medidas_reales"]
            lines += ["## Medidas Reales del Modelo", "```json",
                      json.dumps(m, indent=2, ensure_ascii=False), "```", ""]

        if informe.get("comparaciones_vistas"):
            lines.extend([
                "## Comparación Visual de Siluetas (`inspect.compare_picture`)",
                "| Vista Plano | Vista SolidCraft | Solapamiento | Desv. Máx Borde | Estado |",
                "| :--- | :--- | :---: | :---: | :---: |",
            ])
            for cv in informe["comparaciones_vistas"]:
                estado_cv = "✅ OK" if cv.get("coincide_silueta") else "❌ DIFIERE"
                lines.append(
                    f"| `{cv['vista']}` | `{cv.get('vista_solidcraft', '-')}` | "
                    f"**{cv['similitud_estimada']*100:.2f}%** | {cv.get('desviacion_max_borde_mm', 0.0):.2f} mm | {estado_cv} |"
                )
            lines.append("")

        if informe.get("validacion_ensamblaje"):
            va = informe["validacion_ensamblaje"]
            c1 = va.get("capa_1_determinista") or {}
            lines.extend([
                "## Validación de Ensamblaje 3D",
                f"- **Modo**: `{c1.get('modo_ensamblaje', '-')}` | **Instancias**: {c1.get('total_instancias', 0)} | **BOM SolidCraft**: {c1.get('bom_solidcraft_occurrences', '-')}",
                f"- **Pendientes explícitas en plano**: {c1.get('pendientes_explicitas_plano_deg', [])} | **Errores pendiente**: {len(c1.get('errores_pendiente', []))}",
                f"- **Miembros flotantes**: {len(c1.get('miembros_flotantes', []))}",
                "",
            ])

        if informe.get("auditoria_visual_vlm"):
            vlm = informe["auditoria_visual_vlm"]
            lines.extend([
                "## Auditoría Visual VLM",
                f"- **Aprobado**: {'Sí' if vlm.get('aprobado') else 'No'} (confianza={vlm.get('confianza', '-')})",
            ])
            for vd in (vlm.get("discrepancias") or []):
                lines.append(f"- {vd}")
            if vlm.get("correccion_sugerida"):
                lines.append(f"- **Corrección sugerida**: {vlm['correccion_sugerida']}")
            lines.append("")

        if informe["discrepancias"]:
            lines.append("## Discrepancias Detectadas")
            for d in informe["discrepancias"]:
                linea = f"- **{d.get('descripcion', d.get('tipo', '?'))}**"
                if "esperado" in d and "real" in d and isinstance(d.get("diferencia"), (int, float)):
                    linea += f" esperado={d['esperado']} real={d['real']} Δ={d['diferencia']:.2f} mm"
                linea += f" *(severidad: {d.get('severidad', 'desconocida')})*"
                lines.append(linea)
            lines.append("")

        if informe.get("advertencias"):
            lines.append("## Advertencias")
            for a in informe["advertencias"]:
                lines.append(f"- {a}")
            lines.append("")

        if informe.get("instrucciones_para_interprete"):
            lines.append("## Instrucciones para el Intérprete")
            for i in informe["instrucciones_para_interprete"]:
                lines.append(f"- {i}")

        return "\n".join(lines)

    def _error_report(self, job_id: str, iteration: int, msg: str) -> dict:
        return {
            "job_id": job_id,
            "iteracion": iteration,
            "aprobado": False,
            "solidcraft_disponible": False,
            "medidas_reales": {},
            "screenshots": {},
            "discrepancias": [{"tipo": "sistema", "descripcion": msg, "severidad": "alta"}],
            "advertencias": [],
            "tolerancia_mm": TOLERANCIA_MM,
            "instrucciones_para_interprete": [],
        }

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional
from PIL import Image

from ..ai import run_with_model_fallback
from ..config import settings
from ..models.percepcion import (
    BoundingBox,
    ContextoPieza,
    CotaDetectada,
    CuadroRotulacion,
    FamiliaPieza,
    InconsistenciaPercepcion,
    PercepcionResult,
    SimboloNota,
    TipoCota,
    TipoVista,
    VistaDetectada,
)
from .base_agent import BaseAgent


class PercepcionAgent(BaseAgent):
    """Agente de Percepción Visual Contextual (Gravity v3): primero responde '¿Qué estoy viendo?' y luego extrae vistas y cotas."""

    def __init__(self, job_dir: Path, prompt_file: Optional[Path] = None):
        prompt_path = prompt_file or (Path(__file__).resolve().parent.parent.parent / "agents" / "2_percepcion.md")
        super().__init__(prompt_path, job_dir)

    def run(self, image_path: Path, job_id: str) -> PercepcionResult:
        """Ejecuta el análisis de visión multimodal contextual multi-escala y persiste percepcion.json."""
        evidencia_path = self.job_dir / "evidencia.json"
        topo_high_conf = False
        vistas_pdf_raw: list[dict] = []
        if evidencia_path.exists():
            try:
                ev_raw = json.loads(evidencia_path.read_text(encoding="utf-8"))
                topo = ev_raw.get("reconstruccion_topologica", {}) or {}
                vistas_pdf_raw = ev_raw.get("vistas_pdf", []) or []
                if ev_raw.get("tipo_archivo") == "dxf" and topo.get("detectada") and float(topo.get("confianza", 0.0)) >= 0.80:
                    topo_high_conf = True
            except Exception:
                pass

        if topo_high_conf:
            # Gravity v3 (Ahorro Inteligente de Cuota): para DXF con topología 3D exacta ya reconstruida
            # matemáticamente, sintetizamos la percepción desde el grafo topológico sin gastar cuota de Vision API.
            percepcion = self._fallback_deterministic_perception(image_path, job_id, error_msg="")
            out_json = self.job_dir / "percepcion.json"
            out_json.write_text(percepcion.model_dump_json(indent=2), encoding="utf-8")
            return percepcion

        image_bytes = image_path.read_bytes()
        sfx = image_path.suffix.lower()
        main_mime = (
            "image/jpeg" if sfx in (".jpg", ".jpeg")
            else ("image/webp" if sfx == ".webp" else "image/png")
        )
        # Gravity v3 (Zoom por Vista): si PDFExtractor u OCRExtractor generaron recortes ampliados por vista, enviar lámina + zooms
        images_payload: list[tuple[bytes, str]] = [(image_bytes, main_mime)]
        vistas_summary_lines: list[str] = []
        k_stretch_detected: Optional[float] = None
        is_unscaled_raster = False
        for v in vistas_pdf_raw[:4]:
            if v.get("es_raster_sin_escala"):
                is_unscaled_raster = True
            fyx = v.get("factor_rectificacion_yx")
            if isinstance(fyx, (int, float)) and abs(float(fyx) - 1.0) > 0.12:
                k_stretch_detected = float(fyx)
            res_g = v.get("resumen_geometrico", "")
            txts = ", ".join(v.get("textos_cercanos", [])[:12])
            if res_g:
                line = f"- {v.get('id')}: {res_g}"
                if txts:
                    line += f" | cotas cercanas: [{txts}]"
                vistas_summary_lines.append(line)
            crop_p = v.get("ruta_crop_completo")
            if crop_p and Path(crop_p).exists():
                images_payload.append((Path(crop_p).read_bytes(), "image/png"))

        vistas_context_txt = ""
        if vistas_summary_lines:
            header = (
                "\n\nEVIDENCIA POR VISTA E INVARIANTES TOPOLÓGICAS (úsalas junto con los recortes con zoom adjuntos "
                "para NO pasar por alto paredes traseras, líneas ocultas, alturas exteriores totales ni muescas parciales):\n"
            )
            if is_unscaled_raster and k_stretch_detected is not None:
                header += (
                    f"⚠️ ALERTA DE IMAGEN RASTER NO ESCALADA (estiramiento detectado sy/sx ≈ {k_stretch_detected:.3f}): "
                    f"la imagen está deformada geométricamente, pero las razones topológicas 1D (muescas parciales que NO "
                    f"cortan el radio de doblez, pared trasera vertical y chaflán) y la proporción rectificada de cada vista "
                    f"fueron medidas invariantes al estiramiento. Prioriza cotas escritas + estas invariantes.\n"
                )
            vistas_context_txt = header + "\n".join(vistas_summary_lines)

        try:
            prompt = (
                f"Analiza detenidamente esta imagen del plano técnico correspondiente al trabajo '{job_id}' "
                f"(se adjunta la lámina completa y, cuando están disponibles, recortes ampliados vista por vista).\n"
                f"PASO 1 (OBLIGATORIO - ¿Qué es lo que estoy viendo?): Rellena `contexto_pieza` respondiendo qué objeto "
                f"físico e industrial estás viendo, clasificándolo en `chapa_metalica`, `perfil_estructural`, "
                f"`tuberia_conducto`, `plastico_moldeado`, `madera_carpinteria` o `solido_mecanizado`. "
                f"Explica los indicadores visuales (espesor uniforme, radios de plegado, paredes traseras o tapas de cierre, "
                f"muescas parciales que dejan tira continua en el pliegue vs cortes pasantes, nervios trapezoidales, "
                f"vista de desarrollo plano, sección en C/U, vaciado shell, múltiples fillets o rebajes de madera) "
                f"y la estrategia de comandos en SolidCraft para NO construir chapa o canales como simples bloques macizos extruidos.\n"
                f"PASO 2: Identifica todas las vistas ortogonales, vista isométrica, desarrollo plano, cuadro de rotulación, "
                f"cotas numéricas y su relación geométrica exacta con cada rasgo. Verifica si existe una pared trasera en lateral/planta "
                f"y mide exactamente la altura total exterior y profundidad real de muescas.{vistas_context_txt}"
            )
            percepcion = run_with_model_fallback(
                "vision",
                lambda provider: provider.analyze_images_structured(
                    images=images_payload,
                    prompt=prompt,
                    response_model=PercepcionResult,
                    system_prompt=self.system_prompt,
                ),
            )
        except Exception as e:
            percepcion = self._fallback_deterministic_perception(image_path, job_id, error_msg=str(e))

        out_json = self.job_dir / "percepcion.json"
        out_json.write_text(percepcion.model_dump_json(indent=2), encoding="utf-8")
        return percepcion

    def _fallback_deterministic_perception(self, image_path: Path, job_id: str, error_msg: str = "") -> PercepcionResult:
        """Respaldo determinista con análisis contextual profundo y lectura de reconstrucción topológica 3D (Gravity v3)."""
        with Image.open(image_path) as img:
            w, h = img.size

        evidencia_path = self.job_dir / "evidencia.json"
        textos_encontrados = []
        topo_data = {}
        tipo_archivo = ""
        if evidencia_path.exists():
            try:
                ev_data = json.loads(evidencia_path.read_text(encoding="utf-8"))
                textos_encontrados = [t.get("texto", "") for t in ev_data.get("textos", [])]
                topo_data = ev_data.get("reconstruccion_topologica", {}) or {}
                tipo_archivo = str(ev_data.get("tipo_archivo") or "").lower()
            except Exception:
                pass

        # Para PDF e Imágenes (sin IA disponible), nunca devolver plantillas previas ni inventar piezas
        if tipo_archivo not in ("dxf", "dwg"):
            msg = error_msg or "Se requiere modelo de visión IA activo para interpretar archivos de imagen o PDF."
            return PercepcionResult(
                job_id=job_id,
                archivo_origen=image_path.name,
                orientacion_detectada_grados=0.0,
                contexto_pieza=ContextoPieza(
                    que_estoy_viendo=f"Sin percepción visual automática ({msg})",
                    familia_pieza=FamiliaPieza.SOLIDO_MECANIZADO,
                    subtipo_funcional="requiere_vision_ia",
                    es_chapa_o_pared_delgada=False,
                    tiene_desarrollo_plano=False,
                    indicadores_visuales=[],
                    estrategia_cad_recomendada="",
                    confianza_clasificacion=0.0,
                ),
                cuadro_rotulacion=CuadroRotulacion(titulo=image_path.stem, confianza=0.0),
                vistas=[],
                cotas=[],
                simbolos_y_notas=[],
                inconsistencias_detectadas=[],
                observaciones_generales=msg,
            )

        # Respaldo genérico únicamente para DXF/DWG ortogonal sin caso específico
        ctx = ContextoPieza(
            que_estoy_viendo=topo_data.get("descripcion_topologica") or f"Pieza CAD 2D/3D ({image_path.name}).",
            familia_pieza=FamiliaPieza.SOLIDO_MECANIZADO,
            subtipo_funcional="placa_mecanizada",
            es_chapa_o_pared_delgada=False,
            tiene_desarrollo_plano=False,
            indicadores_visuales=[],
            proceso_fabricacion_inferido="Mecanizado / Corte CAD",
            estrategia_cad_recomendada="Croquizar contorno base y extruir según evidencia DXF/DWG.",
            confianza_clasificacion=0.80,
        )
        return PercepcionResult(
            job_id=job_id,
            archivo_origen=image_path.name,
            orientacion_detectada_grados=0.0,
            contexto_pieza=ctx,
            cuadro_rotulacion=CuadroRotulacion(titulo=f"Pieza {image_path.stem}", escala="1 : 1", confianza=0.80),
            observaciones_generales=topo_data.get("descripcion_topologica", "Pieza CAD DXF/DWG."),
        )

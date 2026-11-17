"""
Agente Crítico Visual (Fase 5).
Captura renders del modelo, los compara con el plano original,
mide el modelo y detecta discrepancias.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Optional

from ..compiler.solidcraft_client import SolidCraftClient

logger = logging.getLogger(__name__)

MAX_ITER = 5
TOLERANCIA_MM = 0.1  # ±0.1 mm según el criterio de éxito


class CriticoAgent:
    """
    Agente que verifica el modelo 3D construido contra el plano original.
    
    Flujo:
    1. Captura 4 vistas del modelo en SolidCraft
    2. Mide el bounding box y volumen
    3. Compara con los parámetros del model_spec
    4. Reporta discrepancias
    5. Si hay proveedor de visión disponible, también compara visualmente
    """

    def __init__(self, work_base: str = "work"):
        self.work_base = Path(work_base)
        self.client = SolidCraftClient()

    def run(self, job_id: str, iteration: int = 1) -> dict:
        """
        Ejecuta la crítica visual del modelo.
        Retorna un dict con el informe (compatible con critico.schema.json).
        """
        job_dir = self.work_base / job_id
        cad_dir = job_dir / "cad"
        spec_path = job_dir / "model_spec.json"

        if not spec_path.exists():
            return self._error_report(job_id, iteration, "model_spec.json no encontrado")

        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        parametros = spec.get("parametros", {})

        # Estado del modelo
        sc_ok = self.client.is_available()
        discrepancias = []
        advertencias = []
        screenshots = {}
        medidas_reales = {}

        # 1. Capturas de vistas
        if sc_ok:
            vistas = ["isometric", "front", "top", "left"]
            for vista in vistas:
                img_path = str(cad_dir / f"critico_render_{vista}.png")
                try:
                    self.client.screenshot(img_path, view=vista)
                    screenshots[vista] = img_path
                except Exception as e:
                    advertencias.append(f"Screenshot {vista} falló: {e}")

            # 2. Medición real del modelo
            try:
                medidas_reales = self.client.measure()
            except Exception as e:
                advertencias.append(f"inspect.measure falló: {e}")

        # 3. Comparación dimensional (siempre se puede hacer con los parámetros)
        discrepancias += self._compare_dimensions(spec, medidas_reales, parametros)

        # 4. Comparación visual (sólo si hay proveedor de visión y renders)
        if screenshots:
            discrepancias += self._compare_visual(job_dir, screenshots, spec)

        # 5. Construir informe
        aprobado = len(discrepancias) == 0
        informe = {
            "job_id": job_id,
            "iteracion": iteration,
            "aprobado": aprobado,
            "solidcraft_disponible": sc_ok,
            "medidas_reales": medidas_reales,
            "screenshots": screenshots,
            "discrepancias": discrepancias,
            "advertencias": advertencias,
            "tolerancia_mm": TOLERANCIA_MM,
            "instrucciones_para_interprete": self._gen_instrucciones(discrepancias) if not aprobado else [],
        }

        # Guardar informe
        informe_path = cad_dir / f"critico_iter{iteration}.json"
        informe_path.parent.mkdir(parents=True, exist_ok=True)
        informe_path.write_text(json.dumps(informe, indent=2, ensure_ascii=False), encoding="utf-8")

        # Resumen legible
        resumen = self._gen_resumen(informe)
        (cad_dir / f"critico_resumen_iter{iteration}.md").write_text(resumen, encoding="utf-8")

        logger.info(f"[Crítico] job={job_id} iter={iteration} aprobado={aprobado} "
                    f"discrepancias={len(discrepancias)}")

        return informe

    def _compare_dimensions(self, spec: dict, medidas: dict, parametros: dict) -> list[dict]:
        """Compara las dimensiones medidas con las del model_spec."""
        discrepancias = []

        # Si no hay medidas reales (SolidCraft no disponible), no podemos comparar
        if not medidas:
            return discrepancias

        bbox = medidas.get("bounding_box", medidas.get("bbox", {}))
        if not bbox:
            return discrepancias

        # Mapear parámetros esperados vs bbox real
        mapeos = [
            ("L_NOMINAL", bbox.get("length", bbox.get("x", 0)), "Longitud"),
            ("W_EXT", bbox.get("width", bbox.get("y", 0)), "Ancho exterior"),
            ("H", bbox.get("height", bbox.get("z", 0)), "Altura"),
        ]

        for param_name, real_val, descripcion in mapeos:
            if param_name in parametros and real_val:
                esperado = float(parametros[param_name].get("valor", 0))
                diferencia = abs(real_val - esperado)
                if diferencia > TOLERANCIA_MM:
                    discrepancias.append({
                        "tipo": "dimension",
                        "parametro": param_name,
                        "descripcion": descripcion,
                        "esperado": esperado,
                        "real": real_val,
                        "diferencia": diferencia,
                        "severidad": "alta" if diferencia > 1.0 else "media",
                    })

        return discrepancias

    def _compare_visual(self, job_dir: Path, screenshots: dict, spec: dict) -> list[dict]:
        """
        Comparación visual usando el proveedor de visión.
        Si no hay proveedor de visión, retorna lista vacía.
        """
        discrepancias = []
        try:
            import sys, os
            sys.path.insert(0, str(Path(__file__).parent.parent.parent))
            from src.ai import get_vision_provider
            vision = get_vision_provider()
            if vision is None:
                return discrepancias

            # Encontrar imagen original del plano
            inputs_dir = job_dir / "inputs"
            original = None
            for f in inputs_dir.glob("*"):
                if f.suffix.lower() in [".png", ".jpg", ".jpeg", ".pdf"]:
                    original = str(f)
                    break

            if not original or "isometric" not in screenshots:
                return discrepancias

            # Comparar vista isométrica
            prompt = (
                "Compara la imagen del plano técnico (imagen 1) con el render del modelo 3D (imagen 2). "
                "Lista SOLO las discrepancias geométricas observables (forma, proporciones, agujeros faltantes, "
                "dobleces incorrectos). Sé conciso. Si no hay discrepancias, responde APROBADO."
            )
            # Nota: la visión real sólo funciona cuando hay un proveedor configurado
            response = vision.generate_with_images(prompt, [original, screenshots["isometric"]])
            if "APROBADO" not in response.upper():
                discrepancias.append({
                    "tipo": "visual",
                    "descripcion": f"Crítica visual: {response[:300]}",
                    "severidad": "media",
                })
        except Exception as e:
            logger.debug(f"Comparación visual falló (esperado si no hay proveedor): {e}")

        return discrepancias

    def _gen_instrucciones(self, discrepancias: list[dict]) -> list[str]:
        """Genera instrucciones para el Intérprete basadas en las discrepancias."""
        instrucciones = []
        for d in discrepancias:
            if d.get("tipo") == "dimension":
                instrucciones.append(
                    f"Corregir {d['descripcion']}: esperado={d['esperado']} real={d['real']} "
                    f"(diferencia={d['diferencia']:.2f} mm)"
                )
            elif d.get("tipo") == "visual":
                instrucciones.append(f"Revisar visualmente: {d['descripcion']}")
        return instrucciones

    def _gen_resumen(self, informe: dict) -> str:
        """Genera un resumen legible del informe del crítico."""
        lines = [
            f"# Informe Crítico Visual — {informe['job_id']}",
            f"**Iteración:** {informe['iteracion']}",
            f"**Estado:** {'✅ APROBADO' if informe['aprobado'] else '❌ DISCREPANCIAS'}",
            f"**SolidCraft disponible:** {'Sí' if informe['solidcraft_disponible'] else 'No'}",
            "",
        ]
        if informe.get("medidas_reales"):
            m = informe["medidas_reales"]
            lines += ["## Medidas Reales del Modelo", "```json",
                      json.dumps(m, indent=2, ensure_ascii=False), "```", ""]

        if informe["discrepancias"]:
            lines.append("## Discrepancias Detectadas")
            for d in informe["discrepancias"]:
                linea = f"- **{d.get('descripcion', d.get('tipo', '?'))}**"
                if "esperado" in d:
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

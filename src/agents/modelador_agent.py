"""
Agente Modelador (Fase 4 — Gravity v3).
Recibe el model_spec.json de un job y lo compila usando SolidCraft como motor CAD por defecto
(socket en vivo 127.0.0.1:27878, `solidcraft-cli mcp --headless` o `solidcraft-cli run`).
Persiste los resultados en work/<job_id>/cad/.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

from ..compiler.model_compiler import CompilationResult, ModelCompiler
from ..compiler.solidcraft_client import SolidCraftClient

logger = logging.getLogger(__name__)


_KERNEL_LIMIT_FALLBACK_ERRORS = (
    "bend zone",
    "reaches a corner",
    "reaches into a bend",
    "ambiguous edge contact",
    "must lie on a flat face",
    "unfold",
    "refold",
    "flat_pattern",
    "not supported yet",
    "planar profile refused",
    "flange height must be at least",
    "can't be followed round",
    "crosses itself",
    "not one sheet",
)
# Alias de compatibilidad
_CRITICAL_SHEET_FALLBACK_ERRORS = _KERNEL_LIMIT_FALLBACK_ERRORS


def is_solidcraft_kernel_limit_error(sc_res: CompilationResult) -> tuple[bool, str]:
    """Detecta si SolidCraft reportó un error o advertencia de capacidad estructural del kernel."""
    msgs = list(sc_res.errores or []) + list(sc_res.advertencias or [])
    for msg in msgs:
        low_m = str(msg).lower()
        if any(tok in low_m for tok in _KERNEL_LIMIT_FALLBACK_ERRORS):
            return True, str(msg)
    return False, ""


class ModeladorAgent:
    """Agente que ejecuta el compilador CAD (SolidCraft por defecto) y registra el resultado."""

    def __init__(self, work_base: str = "work", engine: str = "solidcraft"):
        self.work_base = Path(work_base)
        self.client = SolidCraftClient()
        self.engine = "solidcraft"

    def run(
        self,
        job_id: str,
        engine: Optional[str] = None,
        defer_generic_fallback: bool = False,
    ) -> CompilationResult:
        """
        Lee model_spec.json del job y lo compila con SolidCraft.
        """
        job_dir = self.work_base / job_id
        spec_path = job_dir / "model_spec.json"

        if not spec_path.exists():
            raise FileNotFoundError(f"model_spec.json no encontrado en {job_dir}")

        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        compiler = ModelCompiler(client=self.client, work_dir=str(job_dir))
        logger.info(f"[Modelador] Compilando job_id={job_id} con SolidCraft")
        result = compiler.compile(spec)
        motor_cad = "solidcraft"

        if result.success:
            stale_mit = job_dir / "cad" / f"{job_id}.mitcad"
            if stale_mit.exists():
                try:
                    stale_mit.unlink()
                except OSError:
                    pass

        # Guardar resumen del resultado
        resumen = {
            "job_id": job_id,
            "motor_cad": motor_cad,
            "success": result.success,
            "modo_ejecucion": result.modo_ejecucion,
            "familia_pieza": result.familia_pieza,
            "enfoque_modelado": result.enfoque_modelado,
            "step_path": result.step_path,
            "stl_path": result.stl_path,
            "sc_path": result.sc_path,
            "flat_pattern_info": result.flat_pattern_info,
            "screenshots": result.screenshots,
            "medidas": result.medidas,
            "assembly_bom": result.assembly_bom,
            "assembly_mass": result.assembly_mass,
            "errores": result.errores,
            "advertencias": result.advertencias,
            "total_llamadas": len(result.llamadas_mcp),
        }
        out_path = job_dir / "cad" / "ejecucion_cad.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")

        if result.success:
            logger.info(f"[Modelador] Compilación exitosa ({motor_cad}/{result.modo_ejecucion}): {job_id}")
        else:
            logger.error(f"[Modelador] Compilación fallida ({motor_cad}): {result.errores}")

        return result

    def run_all(self, job_ids: Optional[list[str]] = None, engine: Optional[str] = None) -> dict[str, CompilationResult]:
        """Compila múltiples jobs."""
        if job_ids is None:
            job_ids = [d.name for d in self.work_base.iterdir()
                       if d.is_dir() and (d / "model_spec.json").exists()]

        results = {}
        for jid in job_ids:
            try:
                results[jid] = self.run(jid, engine=engine)
            except Exception as e:
                logger.error(f"[Modelador] Error en {jid}: {e}")
                results[jid] = CompilationResult(success=False, job_id=jid,
                                                  errores=[str(e)])
        return results

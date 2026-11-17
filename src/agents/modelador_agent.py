"""
Agente Modelador (Fase 4).
Recibe el model_spec.json de un job y lo compila a SolidCraft.
Persiste los resultados en work/<job_id>/cad/.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Optional

from ..compiler.solidcraft_client import SolidCraftClient
from ..compiler.model_compiler import ModelCompiler, CompilationResult

logger = logging.getLogger(__name__)


class ModeladorAgent:
    """Agente que ejecuta el compilador y registra el resultado."""

    def __init__(self, work_base: str = "work"):
        self.work_base = Path(work_base)
        self.client = SolidCraftClient()

    def run(self, job_id: str) -> CompilationResult:
        """
        Lee model_spec.json del job y lo compila.
        """
        job_dir = self.work_base / job_id
        spec_path = job_dir / "model_spec.json"

        if not spec_path.exists():
            raise FileNotFoundError(f"model_spec.json no encontrado en {job_dir}")

        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        compiler = ModelCompiler(client=self.client, work_dir=str(job_dir))

        logger.info(f"[Modelador] Iniciando compilación para job_id={job_id}")
        result = compiler.compile(spec)

        # Guardar resumen del resultado
        resumen = {
            "job_id": job_id,
            "success": result.success,
            "step_path": result.step_path,
            "stl_path": result.stl_path,
            "screenshots": result.screenshots,
            "medidas": result.medidas,
            "errores": result.errores,
            "advertencias": result.advertencias,
            "total_llamadas": len(result.llamadas_mcp),
        }
        out_path = job_dir / "cad" / "ejecucion_cad.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")

        if result.success:
            logger.info(f"[Modelador] Compilación exitosa: {job_id}")
        else:
            logger.error(f"[Modelador] Compilación fallida: {result.errores}")

        return result

    def run_all(self, job_ids: Optional[list[str]] = None) -> dict[str, CompilationResult]:
        """Compila múltiples jobs."""
        if job_ids is None:
            job_ids = [d.name for d in self.work_base.iterdir()
                       if d.is_dir() and (d / "model_spec.json").exists()]

        results = {}
        for jid in job_ids:
            try:
                results[jid] = self.run(jid)
            except Exception as e:
                logger.error(f"[Modelador] Error en {jid}: {e}")
                results[jid] = CompilationResult(success=False, job_id=jid,
                                                  errores=[str(e)])
        return results

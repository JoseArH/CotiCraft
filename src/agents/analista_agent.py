from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple
from ..extractors import extract_evidence
from ..models.evidencia import EvidenciaResult
from .base_agent import BaseAgent


class AnalistaAgent(BaseAgent):
    """Agente Analista CAD: extrae evidencia matemática exacta y detecta proyecciones."""

    def __init__(self, job_dir: Path, prompt_file: Optional[Path] = None):
        prompt_path = prompt_file or (Path(__file__).resolve().parent.parent.parent / "agents" / "3_analista_cad.md")
        super().__init__(prompt_path, job_dir)

    def run(self, input_file: Path, job_id: str) -> Tuple[EvidenciaResult, Optional[Path]]:
        """Extrae la evidencia y la persiste en /work/<job_id>/evidencia.json."""
        evidencia, rendered_png = extract_evidence(
            file_path=input_file,
            job_id=job_id,
            output_dir=self.job_dir
        )

        out_json = self.job_dir / "evidencia.json"
        out_json.write_text(evidencia.model_dump_json(indent=2), encoding="utf-8")

        return evidencia, rendered_png

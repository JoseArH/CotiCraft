from __future__ import annotations

import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

from ..config import settings
from ..models.evidencia import EvidenciaResult
from ..models.model_spec import ModelSpec
from ..models.percepcion import PercepcionResult
from .analista_agent import AnalistaAgent
from .base_agent import BaseAgent
from .interprete_agent import Interprete3DAgent
from .percepcion_agent import PercepcionAgent


@dataclass
class JobResult:
    job_id: str
    job_dir: Path
    input_file: Path
    evidencia: EvidenciaResult
    percepcion: Optional[PercepcionResult]
    model_spec: ModelSpec
    resumen_interpretacion_path: Path


class OrquestadorAgent(BaseAgent):
    """Agente Orquestador: coordina las pasadas aisladas de los agentes y mantiene el estado en disco."""

    def __init__(self, work_base_dir: Optional[Path | str] = None, prompt_file: Optional[Path] = None, work_base: Optional[Path | str] = None):
        prompt_path = prompt_file or (Path(__file__).resolve().parent.parent.parent / "agents" / "1_orquestador.md")
        chosen_base = work_base_dir or work_base or settings.work_dir
        self.work_base = Path(chosen_base)
        self.work_base.mkdir(parents=True, exist_ok=True)
        super().__init__(prompt_path, self.work_base)

    def process_file(
        self,
        file_path: str | Path,
        user_specs: str = "",
        job_id: Optional[str] = None,
    ) -> JobResult:
        """Procesa un archivo de plano de forma independiente a través de los agentes de la Capa B."""
        src_file = Path(file_path).resolve()
        if not src_file.exists():
            raise FileNotFoundError(f"El archivo especificado no existe: {src_file}")

        # Crear carpeta de trabajo aislada para este job
        if not job_id:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            job_id = f"{timestamp}_{src_file.stem}"

        job_dir = self.work_base / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        inputs_dir = job_dir / "inputs"
        inputs_dir.mkdir(parents=True, exist_ok=True)

        # Copiar archivo de entrada sólo si no está ya en el directorio destino
        dest_input = inputs_dir / src_file.name
        if src_file.resolve() != dest_input.resolve():
            shutil.copy2(src_file, dest_input)

        # ------------------------------------------------------------------
        # Paso 1: Agente Analista CAD (Extracción Numérica y Vectorial)
        # ------------------------------------------------------------------
        analista = AnalistaAgent(job_dir=job_dir)
        evidencia, rendered_png = analista.run(dest_input, job_id=job_id)

        # ------------------------------------------------------------------
        # Paso 2: Agente de Percepción Visual (si hay imagen o PDF renderizado)
        # ------------------------------------------------------------------
        percepcion: Optional[PercepcionResult] = None
        percepcion_agent = PercepcionAgent(job_dir=job_dir)

        if rendered_png and rendered_png.exists():
            percepcion = percepcion_agent.run(rendered_png, job_id=job_id)
        elif dest_input.suffix.lower() in [".png", ".jpg", ".jpeg", ".tiff", ".bmp", ".webp"]:
            percepcion = percepcion_agent.run(dest_input, job_id=job_id)

        # ------------------------------------------------------------------
        # Paso 3: Agente Intérprete 3D (Fusión, Resolución y model_spec.json)
        # ------------------------------------------------------------------
        interprete = Interprete3DAgent(job_dir=job_dir)
        model_spec = interprete.run(
            job_id=job_id,
            evidencia=evidencia,
            percepcion=percepcion,
            user_specs=user_specs
        )

        resumen_path = job_dir / "resumen_interpretacion.md"

        return JobResult(
            job_id=job_id,
            job_dir=job_dir,
            input_file=dest_input,
            evidencia=evidencia,
            percepcion=percepcion,
            model_spec=model_spec,
            resumen_interpretacion_path=resumen_path
        )

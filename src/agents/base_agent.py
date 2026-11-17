from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional
from pydantic import BaseModel


class BaseAgent:
    """Clase base para los agentes de la Capa B que operan en pasadas aisladas."""

    def __init__(self, prompt_file: str | Path, job_dir: Path):
        self.prompt_path = Path(prompt_file)
        self.job_dir = Path(job_dir)
        self.system_prompt = self._load_prompt()

    def _load_prompt(self) -> str:
        if self.prompt_path.exists():
            return self.prompt_path.read_text(encoding="utf-8")
        return ""

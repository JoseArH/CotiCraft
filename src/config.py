from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv
from pydantic import BaseModel, Field

# Cargar variables de entorno desde .env si existe
load_dotenv(override=False)


class Settings(BaseModel):
    # CADCraft / SolidCraft
    cadcraft_host: str = Field(default_factory=lambda: os.getenv("CADCRAFT_HOST", "127.0.0.1"))
    cadcraft_port: int = Field(default_factory=lambda: int(os.getenv("CADCRAFT_PORT", "27878")))
    cadcraft_token_path: str = Field(default_factory=lambda: os.getenv("CADCRAFT_TOKEN_PATH", ""))
    cadcraft_timeout_s: float = Field(default_factory=lambda: float(os.getenv("CADCRAFT_TIMEOUT_S", "30.0")))

    # Proveedor de Visión
    ai_vision_provider: str = Field(default_factory=lambda: os.getenv("AI_VISION_PROVIDER", "openai_compat"))
    ai_vision_base_url: str = Field(default_factory=lambda: os.getenv("AI_VISION_BASE_URL", "http://localhost:11434/v1"))
    ai_vision_api_key: str = Field(default_factory=lambda: os.getenv("AI_VISION_API_KEY", "ollama"))
    ai_vision_model: str = Field(default_factory=lambda: os.getenv("AI_VISION_MODEL", "qwen2.5-vl:7b"))

    # Proveedor de Razonamiento / Texto
    ai_reasoning_provider: str = Field(default_factory=lambda: os.getenv("AI_REASONING_PROVIDER", "openai_compat"))
    ai_reasoning_base_url: str = Field(default_factory=lambda: os.getenv("AI_REASONING_BASE_URL", "http://localhost:11434/v1"))
    ai_reasoning_api_key: str = Field(default_factory=lambda: os.getenv("AI_REASONING_API_KEY", "ollama"))
    ai_reasoning_model: str = Field(default_factory=lambda: os.getenv("AI_REASONING_MODEL", "qwen2.5:7b"))

    # Claves específicas opcionales
    anthropic_api_key: str = Field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY", ""))
    openai_api_key: str = Field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    gemini_api_key: str = Field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""))

    # Parámetros del sistema
    critico_max_iteraciones: int = Field(default_factory=lambda: int(os.getenv("CRITICO_MAX_ITERACIONES", "5")))
    tolerancia_dimensional_mm: float = Field(default_factory=lambda: float(os.getenv("TOLERANCIA_DIMENSIONAL_MM", "0.1")))
    work_dir: str = Field(default_factory=lambda: os.getenv("WORK_DIR", "./work"))

    def resolve_token(self) -> str:
        """Localiza el token de control de SolidCraft / CADCraft."""
        if self.cadcraft_token_path and Path(self.cadcraft_token_path).exists():
            return Path(self.cadcraft_token_path).read_text(encoding="utf-8").strip()

        local_app_data = os.environ.get("LOCALAPPDATA", "")
        if local_app_data:
            candidate = Path(local_app_data) / "SolidCraft" / "control" / f"{self.cadcraft_port}.token"
            if candidate.exists():
                return candidate.read_text(encoding="utf-8").strip()

            candidate_cadcraft = Path(local_app_data) / "CADCraft" / "control" / f"{self.cadcraft_port}.token"
            if candidate_cadcraft.exists():
                return candidate_cadcraft.read_text(encoding="utf-8").strip()

        return ""


settings = Settings()

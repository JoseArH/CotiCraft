from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv
from pydantic import BaseModel, Field

# Cargar variables de entorno desde .env si existe
load_dotenv(override=True)

DEFAULT_OPENROUTER_FREE_VISION = (
    "nvidia/nemotron-3.5-super-vl:free,"
    "google/gemma-4-31b-it:free,"
    "dots-studio/dots-3-note-preview:free,"
    "openrouter/free"
)

DEFAULT_OPENROUTER_FREE_REASONING = (
    "nvidia/nemotron-3.5-super-vl:free,"
    "google/gemma-4-31b-it:free,"
    "baidu/ernie-5.5-flash-preview:free,"
    "openrouter/free"
)

# Catálogo de opciones seleccionables en el Top Bar de la interfaz web
AVAILABLE_INTERPRETER_MODELS = [
    {
        "id": "gemini:gemini-3-flash-preview,gemini-3.1-flash-lite",
        "label": "✨ Google Gemini 3 Flash (Gratis · Recomendado)",
        "provider": "gemini",
        "model": "gemini-3-flash-preview,gemini-3.1-flash-lite",
        "free": True,
    },
    {
        "id": "gemini:gemini-3.1-flash-lite",
        "label": "⚡ Google Gemini 3.1 Flash Lite (Gratis · Ultra rápido)",
        "provider": "gemini",
        "model": "gemini-3.1-flash-lite",
        "free": True,
    },
    {
        "id": "openrouter:nvidia/nemotron-3.5-super-vl:free",
        "label": "🟢 OpenRouter: NVIDIA Nemotron 3.5 Super VL (:free)",
        "provider": "openrouter",
        "model": "nvidia/nemotron-3.5-super-vl:free,openrouter/free",
        "free": True,
    },
    {
        "id": "openrouter:google/gemma-4-31b-it:free",
        "label": "🟢 OpenRouter: Google Gemma 4 31B (:free)",
        "provider": "openrouter",
        "model": "google/gemma-4-31b-it:free,openrouter/free",
        "free": True,
    },
    {
        "id": "openrouter:dots-studio/dots-3-note-preview:free",
        "label": "🟢 OpenRouter: Dots 3 Note OCR (:free)",
        "provider": "openrouter",
        "model": "dots-studio/dots-3-note-preview:free,openrouter/free",
        "free": True,
    },
    {
        "id": "openrouter:openrouter/free",
        "label": "🔀 OpenRouter: Auto-Router Gratuito (openrouter/free)",
        "provider": "openrouter",
        "model": "openrouter/free",
        "free": True,
    },
    {
        "id": "ollama:qwen2.5-vl:7b",
        "label": "💻 Local (Ollama): Qwen 2.5 VL 7B",
        "provider": "ollama",
        "model": "qwen2.5-vl:7b",
        "free": True,
    },
    {
        "id": "deterministic:local",
        "label": "📐 Motor Determinista Local (Sin IA externa)",
        "provider": "deterministic",
        "model": "local",
        "free": True,
    },
]


class Settings(BaseModel):
    # CADCraft / SolidCraft
    cadcraft_host: str = Field(default_factory=lambda: os.getenv("CADCRAFT_HOST", "127.0.0.1"))
    cadcraft_port: int = Field(default_factory=lambda: int(os.getenv("CADCRAFT_PORT", "27878")))
    cadcraft_token_path: str = Field(default_factory=lambda: os.getenv("CADCRAFT_TOKEN_PATH", ""))
    cadcraft_timeout_s: float = Field(default_factory=lambda: float(os.getenv("CADCRAFT_TIMEOUT_S", "30.0")))

    # Claves en .env
    gemini_api_key: str = Field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""))
    openrouter_api_key: str = Field(default_factory=lambda: os.getenv("OPENROUTER_API_KEY", ""))
    anthropic_api_key: str = Field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY", ""))
    openai_api_key: str = Field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))

    # Proveedor de Visión
    ai_vision_provider: str = Field(default_factory=lambda: os.getenv("AI_VISION_PROVIDER", "gemini"))
    ai_vision_base_url: str = Field(default_factory=lambda: os.getenv("AI_VISION_BASE_URL", "https://openrouter.ai/api/v1"))
    ai_vision_api_key: str = Field(
        default_factory=lambda: os.getenv("AI_VISION_API_KEY") or os.getenv("OPENROUTER_API_KEY", "ollama")
    )
    ai_vision_model: str = Field(
        default_factory=lambda: os.getenv("AI_VISION_MODEL", "gemini-3-flash-preview,gemini-3.1-flash-lite")
    )

    # Proveedor de Razonamiento / Texto
    ai_reasoning_provider: str = Field(default_factory=lambda: os.getenv("AI_REASONING_PROVIDER", "gemini"))
    ai_reasoning_base_url: str = Field(default_factory=lambda: os.getenv("AI_REASONING_BASE_URL", "https://openrouter.ai/api/v1"))
    ai_reasoning_api_key: str = Field(
        default_factory=lambda: os.getenv("AI_REASONING_API_KEY") or os.getenv("OPENROUTER_API_KEY", "ollama")
    )
    ai_reasoning_model: str = Field(
        default_factory=lambda: os.getenv("AI_REASONING_MODEL", "gemini-3-flash-preview,gemini-3.1-flash-lite")
    )

    # Selección activa desde la interfaz web (Top Bar)
    active_model_choice: str = Field(
        default_factory=lambda: "gemini:gemini-3-flash-preview,gemini-3.1-flash-lite"
        if os.getenv("GEMINI_API_KEY")
        else "deterministic:local"
    )

    # Parámetros del sistema
    critico_max_iteraciones: int = Field(default_factory=lambda: int(os.getenv("CRITICO_MAX_ITERACIONES", "5")))
    tolerancia_dimensional_mm: float = Field(default_factory=lambda: float(os.getenv("TOLERANCIA_DIMENSIONAL_MM", "0.1")))
    work_dir: str = Field(default_factory=lambda: os.getenv("WORK_DIR", "./work"))

    def set_active_choice(self, choice_id: str) -> dict:
        """Cambia en caliente el proveedor y modelo usados para interpretar planos."""
        for item in AVAILABLE_INTERPRETER_MODELS:
            if item["id"] == choice_id:
                self.active_model_choice = choice_id
                prov = item["provider"]
                mod = item["model"]
                self.ai_vision_provider = prov
                self.ai_reasoning_provider = prov
                self.ai_vision_model = mod
                self.ai_reasoning_model = mod
                return item
        raise ValueError(f"Modelo no reconocido: {choice_id}")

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

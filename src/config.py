from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from .version import DEFAULT_GITHUB_REPO

# Cargar variables de entorno desde .env si existe
load_dotenv(override=True)

DEFAULT_OPENROUTER_FREE_VISION = (
    "google/gemma-4-31b-it:free,"
    "google/gemma-4-26b-a4b-it:free"
)

DEFAULT_OPENROUTER_FREE_REASONING = (
    "google/gemma-4-31b-it:free,"
    "google/gemma-4-26b-a4b-it:free"
)

DEFAULT_OPENROUTER_FREE_CAD_CODER = (
    "recursive/flint-v1.0:free",
    "google/gemma-4-31b-it:free",
    "google/gemma-4-26b-a4b-it:free",
)

DEFAULT_SENSENOVA_CAD_CODER = (
    "sensenova-6.8-flash",
    "sensenova-6.8-flash-lite",
)

DEFAULT_MISTRAL_CAD_CODER = (
    "codestral-latest",
)

DEFAULT_FREE_STEP_VALIDATOR_MODELS = (
    "sensenova:sensenova-6.8-flash-lite",
    "sensenova:sensenova-6.8-flash",
    "gemini:gemini-3.5-flash-lite",
    "openrouter:google/gemma-4-31b-it:free",
    "mistral:ministral-14b-latest",
)
# Catálogo estricto de máx. 10 modelos IA ordenados de MÁS capaz a MENOS capaz
# (+ el motor determinista local sin IA al final).
# Los modelos con `manual_only: True` (Ollama local) quedan solo para texto/notas o uso manual.
AVAILABLE_INTERPRETER_MODELS = [
    {
        "id": "gemini:gemini-3.8-flash",
        "label": "✨ Google Gemini 3.8 Flash (Gratis · 20/día)",
        "provider": "gemini",
        "model": "gemini-3.8-flash",
        "free": True,
        "intelligence_rank": 1,
        "daily_limit": 20,
        "rpm_limit": 5,
        "tpm_limit": 250000,
        "task_tier": "complex_3d",
    },
    {
        "id": "gemini:gemini-3.6-flash",
        "label": "✨ Google Gemini 3.6 Flash (Gratis · 20/día · Rescatado)",
        "provider": "gemini",
        "model": "gemini-3.6-flash",
        "free": True,
        "intelligence_rank": 2,
        "daily_limit": 20,
        "rpm_limit": 5,
        "tpm_limit": 250000,
        "task_tier": "complex_3d",
    },
    {
        "id": "gemini:gemini-3.5-flash",
        "label": "✨ Google Gemini 3.5 Flash (Gratis · 20/día · Rescatado)",
        "provider": "gemini",
        "model": "gemini-3.5-flash",
        "free": True,
        "intelligence_rank": 3,
        "daily_limit": 20,
        "rpm_limit": 5,
        "tpm_limit": 250000,
        "task_tier": "complex_3d",
    },
    {
        "id": "gemini:gemini-3.7-flash",
        "label": "✨ Google Gemini 3.7 Flash (Gratis · 20/día · Respaldo)",
        "provider": "gemini",
        "model": "gemini-3.7-flash",
        "free": True,
        "intelligence_rank": 4,
        "daily_limit": 20,
        "rpm_limit": 5,
        "tpm_limit": 250000,
        "task_tier": "complex_3d",
    },
    {
        "id": "sensenova:sensenova-6.8-flash-lite",
        "label": "⚡ SenseNova 6.8 Flash Lite (Gratis · 1500/5h · Visión/Plan/CAD)",
        "provider": "sensenova",
        "model": "sensenova-6.8-flash-lite",
        "free": True,
        "intelligence_rank": 5,
        "daily_limit": 1500,
        "rpm_limit": 20,
        "tpm_limit": 500000,
        "task_tier": "vision_fast",
    },
    {
        "id": "sensenova:sensenova-6.8-flash",
        "label": "⚡ SenseNova 6.8 Flash (Gratis · 1500/5h · Auditoría/Texto)",
        "provider": "sensenova",
        "model": "sensenova-6.8-flash",
        "free": True,
        "intelligence_rank": 6,
        "daily_limit": 1500,
        "rpm_limit": 15,
        "tpm_limit": 500000,
        "task_tier": "vision_fast",
    },
    {
        "id": "gemini:gemini-3.5-flash-lite",
        "label": "⚡ Google Gemini 3.5 Flash Lite (Gratis · 20/día)",
        "provider": "gemini",
        "model": "gemini-3.5-flash-lite",
        "free": True,
        "intelligence_rank": 7,
        "daily_limit": 20,
        "rpm_limit": 10,
        "tpm_limit": 250000,
        "task_tier": "light",
    },
    {
        "id": "openrouter:google/gemma-4-31b-it:free",
        "label": "🟢 OpenRouter: Google Gemma 4 31B (:free)",
        "provider": "openrouter",
        "model": "google/gemma-4-31b-it:free",
        "free": True,
        "intelligence_rank": 8,
        "daily_limit": 50,
        "rpm_limit": 10,
        "tpm_limit": 100000,
        "task_tier": "fallback",
    },
    {
        "id": "mistral:ministral-14b-latest",
        "label": "🟠 Mistral API: Ministral 14B Vision (Gratis · 2 RPM)",
        "provider": "mistral",
        "model": "ministral-14b-latest",
        "free": True,
        "intelligence_rank": 9,
        "daily_limit": 500,
        "rpm_limit": 2,
        "tpm_limit": 40000,
        "task_tier": "fallback",
    },
    {
        "id": "ollama:qwen3.5:9b",
        "label": "🧠 Local (Ollama): Qwen 3.5 9B (Visión/CAD · 6GB VRAM+RAM)",
        "provider": "ollama",
        "model": "qwen3.5:9b",
        "free": True,
        "manual_only": True,
        "intelligence_rank": 10,
        "daily_limit": None,
        "rpm_limit": None,
        "tpm_limit": None,
        "task_tier": "local_vision",
    },
    {
        "id": "ollama:gemma4:e4b",
        "label": "💎 Local (Ollama): Gemma 4 E4B (Visión/Texto rápido · 108 tok/s)",
        "provider": "ollama",
        "model": "gemma4:e4b",
        "free": True,
        "manual_only": True,
        "intelligence_rank": 11,
        "daily_limit": None,
        "rpm_limit": None,
        "tpm_limit": None,
        "task_tier": "local_vision",
    },
    {
        "id": "ollama:qwen3.5:4b",
        "label": "⚡ Local (Ollama): Qwen 3.5 4B (Triaje/Notas · 100% 6GB VRAM)",
        "provider": "ollama",
        "model": "qwen3.5:4b",
        "free": True,
        "manual_only": True,
        "intelligence_rank": 12,
        "daily_limit": None,
        "rpm_limit": None,
        "tpm_limit": None,
        "task_tier": "local_text",
    },
    {
        "id": "deterministic:local",
        "label": "📐 Motor Determinista Local (Sin IA externa)",
        "provider": "deterministic",
        "model": "local",
        "free": True,
        "intelligence_rank": 13,
        "daily_limit": None,
        "rpm_limit": None,
        "tpm_limit": None,
        "task_tier": "deterministic",
    },
]

LEGACY_MODEL_ALIASES = {
    "gemini:gemini-3-flash-preview": "gemini:gemini-3.6-flash",
    "gemini:gemini-3-flash-preview,gemini-3.1-flash-lite": "gemini:gemini-3.6-flash",
    "gemini:gemini-3.1-flash-lite": "gemini:gemini-3.5-flash-lite",
    "gemini:gemini-2.5-flash": "gemini:gemini-3.5-flash",
    "gemini:gemini-2.5-flash-lite": "gemini:gemini-3.5-flash-lite",
    "sensenova:sensenova-v6-8-flash-lite": "sensenova:sensenova-6.8-flash-lite",
    "openrouter:nvidia/nemotron-3.5-super-vl:free": "openrouter:google/gemma-4-31b-it:free",
    "openrouter:google/gemma-4-26b-a4b-it:free": "openrouter:google/gemma-4-31b-it:free",
    "openrouter:inclusionai/ling-3.2-flash:free": "openrouter:google/gemma-4-31b-it:free",
    "openrouter:nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free": "openrouter:google/gemma-4-31b-it:free",
    "openrouter:particle-ai/particle-1:free": "openrouter:google/gemma-4-31b-it:free",
    "openrouter:dots-studio/dots-3-note-preview:free": "openrouter:google/gemma-4-31b-it:free",
    "openrouter:openrouter/free": "openrouter:google/gemma-4-31b-it:free",
    "openrouter:deepseek/deepseek-v4.1-flash": "openrouter:google/gemma-4-31b-it:free",
    "ollama:inkling-local": "ollama:qwen3.5:9b",
    "ollama:inkling-local:latest": "ollama:qwen3.5:9b",
    "ollama:inkling": "ollama:qwen3.5:9b",
    "ollama:inlink": "ollama:qwen3.5:9b",
    "ollama:inkling-2-mini": "ollama:qwen3.5:9b",
    "ollama:inkling-2-mini:latest": "ollama:qwen3.5:9b",
    "ollama:qwen3-vl:8b-instruct": "ollama:qwen3.5:9b",
    "ollama:qwen3-vl:8b": "ollama:qwen3.5:9b",
    "ollama:qwen2.5-vl:7b": "ollama:qwen3.5:4b",
    "ollama:qwen2.5vl:7b": "ollama:qwen3.5:4b",
    "ollama:qwen3-vl:4b-instruct": "ollama:qwen3.5:4b",
    "ollama:qwen3-vl:4b": "ollama:qwen3.5:4b",
    "ollama:qwen2.5-coder:7b": "ollama:qwen3.5:9b",
    "ollama:glm-ocr": "ollama:qwen3.5:4b",
}


def _default_active_model_choice() -> str:
    if os.getenv("GEMINI_API_KEY", "").strip():
        return "gemini:gemini-3.8-flash"
    if os.getenv("SENSENOVA_API_KEY", "").strip():
        return "sensenova:sensenova-6.8-flash"
    if os.getenv("OPENROUTER_API_KEY", "").strip():
        return "openrouter:google/gemma-4-31b-it:free"
    if os.getenv("MISTRAL_API_KEY", "").strip():
        return "mistral:ministral-14b-latest"
    return "deterministic:local"


class Settings(BaseModel):
    # CotiCraft / GitHub
    coticraft_github_repo: str = Field(
        default_factory=lambda: os.getenv("COTICRAFT_GITHUB_REPO", DEFAULT_GITHUB_REPO).strip() or DEFAULT_GITHUB_REPO
    )

    # CADCraft / SolidCraft
    cadcraft_host: str = Field(default_factory=lambda: os.getenv("CADCRAFT_HOST", "127.0.0.1"))
    cadcraft_port: int = Field(default_factory=lambda: int(os.getenv("CADCRAFT_PORT", "27878")))
    cadcraft_token_path: str = Field(default_factory=lambda: os.getenv("CADCRAFT_TOKEN_PATH", ""))
    cadcraft_timeout_s: float = Field(default_factory=lambda: float(os.getenv("CADCRAFT_TIMEOUT_S", "30.0")))

    # Claves en .env
    gemini_api_key: str = Field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""))
    gemini_paid_api_key: str = Field(default_factory=lambda: os.getenv("GEMINI_PAID_API_KEY", ""))
    sensenova_api_key: str = Field(default_factory=lambda: os.getenv("SENSENOVA_API_KEY", ""))
    sensenova_base_url: str = Field(
        default_factory=lambda: os.getenv("SENSENOVA_BASE_URL", "https://token.sensenova.ai/v1").rstrip("/")
    )
    openrouter_api_key: str = Field(default_factory=lambda: os.getenv("OPENROUTER_API_KEY", ""))
    mistral_api_key: str = Field(default_factory=lambda: os.getenv("MISTRAL_API_KEY", ""))
    deepseek_api_key: str = Field(default_factory=lambda: os.getenv("DEEPSEEK_API_KEY", ""))
    xiaomi_mimo_api_key: str = Field(default_factory=lambda: os.getenv("XIAOMI_MIMO_API_KEY", ""))
    minimax_api_key: str = Field(default_factory=lambda: os.getenv("MINIMAX_API_KEY", ""))
    anthropic_api_key: str = Field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY", ""))
    openai_api_key: str = Field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))

    # Proveedor de Visión
    ai_vision_provider: str = Field(default_factory=lambda: os.getenv("AI_VISION_PROVIDER", "gemini"))
    ai_vision_base_url: str = Field(default_factory=lambda: os.getenv("AI_VISION_BASE_URL", "https://openrouter.ai/api/v1"))
    ai_vision_api_key: str = Field(
        default_factory=lambda: os.getenv("AI_VISION_API_KEY") or os.getenv("OPENROUTER_API_KEY", "ollama")
    )
    ai_vision_model: str = Field(
        default_factory=lambda: os.getenv("AI_VISION_MODEL", "gemini-3.6-flash")
    )

    # Proveedor de Razonamiento / Texto
    ai_reasoning_provider: str = Field(default_factory=lambda: os.getenv("AI_REASONING_PROVIDER", "gemini"))
    ai_reasoning_base_url: str = Field(default_factory=lambda: os.getenv("AI_REASONING_BASE_URL", "https://openrouter.ai/api/v1"))
    ai_reasoning_api_key: str = Field(
        default_factory=lambda: os.getenv("AI_REASONING_API_KEY") or os.getenv("OPENROUTER_API_KEY", "ollama")
    )
    ai_reasoning_model: str = Field(
        default_factory=lambda: os.getenv("AI_REASONING_MODEL", "gemini-3.6-flash")
    )

    # Selección activa desde la interfaz web (Top Bar)
    active_model_choice: str = Field(default_factory=_default_active_model_choice)

    # Roles de Ollama local: solo texto/OCR/actualizaciones por defecto; dibujo 3D/B-Rep desactivado
    local_text_assist_enabled: bool = Field(
        default_factory=lambda: os.getenv("LOCAL_TEXT_ASSIST_ENABLED", "true").strip().lower()
        in ("1", "true", "yes", "on")
    )
    local_3d_cad_enabled: bool = Field(
        default_factory=lambda: os.getenv("LOCAL_3D_CAD_ENABLED", "false").strip().lower()
        in ("1", "true", "yes", "on")
    )
    # Motor híbrido local heredado (desactivado por defecto; 3D/B-Rep requiere también local_3d_cad_enabled=true)
    hybrid_local_enabled: bool = Field(
        default_factory=lambda: os.getenv("HYBRID_LOCAL_ENABLED", "false").strip().lower()
        in ("1", "true", "yes", "on")
    )
    ollama_base_url: str = Field(
        default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
    )
    ollama_vision_model: str = Field(default_factory=lambda: os.getenv("OLLAMA_VISION_MODEL", ""))
    ollama_coder_model: str = Field(default_factory=lambda: os.getenv("OLLAMA_CODER_MODEL", ""))
    ollama_num_ctx: int = Field(default_factory=lambda: int(os.getenv("OLLAMA_NUM_CTX", "8192")))
    ollama_max_local_repairs: int = Field(
        default_factory=lambda: max(1, min(20, int(os.getenv("OLLAMA_MAX_LOCAL_REPAIRS", "5"))))
    )
    # Respaldo local (Ollama) de la Etapa 2 cuando TODAS las IAs cloud fallan (independiente de local_3d_cad_enabled)
    local_stage2_fallback_enabled: bool = Field(
        default_factory=lambda: os.getenv("LOCAL_STAGE2_FALLBACK_ENABLED", "true").strip().lower()
        in ("1", "true", "yes", "on")
    )

    # Tiempos de espera de IA cloud por tipo de tarea (segundos)
    # - complex_3d (Etapa 2: cad_program completo) genera JSON grandes y necesita más margen por petición
    ai_timeout_complex_s: float = Field(
        default_factory=lambda: float(os.getenv("AI_TIMEOUT_COMPLEX_S", "150"))
    )
    ai_total_budget_complex_s: float = Field(
        default_factory=lambda: float(os.getenv("AI_TOTAL_BUDGET_COMPLEX_S", "480"))
    )

    # Parámetros del sistema
    critico_max_iteraciones: int = Field(default_factory=lambda: int(os.getenv("CRITICO_MAX_ITERACIONES", "5")))
    tolerancia_dimensional_mm: float = Field(default_factory=lambda: float(os.getenv("TOLERANCIA_DIMENSIONAL_MM", "0.1")))
    work_dir: str = Field(default_factory=lambda: os.getenv("WORK_DIR", "./work"))

    def model_post_init(self, __context) -> None:
        item = self.get_catalog_item(self.active_model_choice)
        if item and item.get("provider") != "deterministic":
            prov = item["provider"]
            mod = item["model"]
            is_legacy_vis = (
                "," in (self.ai_vision_model or "")
                or "preview" in (self.ai_vision_model or "")
                or not os.getenv("AI_VISION_MODEL")
            )
            is_legacy_rea = (
                "," in (self.ai_reasoning_model or "")
                or "preview" in (self.ai_reasoning_model or "")
                or not os.getenv("AI_REASONING_MODEL")
            )
            if is_legacy_vis:
                self.ai_vision_provider = prov
                self.ai_vision_model = mod
            if is_legacy_rea:
                self.ai_reasoning_provider = prov
                self.ai_reasoning_model = mod

    @staticmethod
    def get_catalog_item(choice_id: str) -> dict | None:
        resolved = LEGACY_MODEL_ALIASES.get(choice_id, choice_id)
        try:
            from .ai.provider_registry import provider_registry

            for item in provider_registry.get_active_catalog():
                if item["id"] == resolved:
                    return item
            rcfg = provider_registry.resolve_model_config(resolved)
            if rcfg and isinstance(rcfg.get("catalog_item"), dict):
                return rcfg["catalog_item"]
        except Exception:
            pass
        for item in AVAILABLE_INTERPRETER_MODELS:
            if item["id"] == resolved:
                return item
        return None

    def set_active_choice(self, choice_id: str) -> dict:
        """Cambia en caliente el proveedor y modelo usados para interpretar planos."""
        resolved = LEGACY_MODEL_ALIASES.get(choice_id, choice_id)
        item = self.get_catalog_item(resolved)
        if item is not None:
            self.active_model_choice = resolved
            prov = str(item.get("driver") or item.get("provider") or "")
            mod = str(item.get("model") or "")
            self.ai_vision_provider = prov
            self.ai_reasoning_provider = prov
            self.ai_vision_model = mod
            self.ai_reasoning_model = mod
            try:
                from .ai.provider_registry import provider_registry

                rcfg = provider_registry.resolve_model_config(resolved)
                if rcfg:
                    if rcfg.get("base_url"):
                        self.ai_vision_base_url = rcfg["base_url"]
                        self.ai_reasoning_base_url = rcfg["base_url"]
                    if rcfg.get("api_key"):
                        self.ai_vision_api_key = rcfg["api_key"]
                        self.ai_reasoning_api_key = rcfg["api_key"]
            except Exception:
                pass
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


def hidden_subprocess_kwargs() -> dict[str, Any]:
    """Devuelve kwargs para subprocess.run/Popen en Windows sin abrir ventanas de consola."""
    if os.name != "nt":
        return {}
    kwargs: dict[str, Any] = {}
    create_no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    if create_no_window:
        kwargs["creationflags"] = create_no_window
    startupinfo_cls = getattr(subprocess, "STARTUPINFO", None)
    startf_use_show = getattr(subprocess, "STARTF_USESHOWWINDOW", 0)
    if startupinfo_cls and startf_use_show:
        si = startupinfo_cls()
        si.dwFlags |= startf_use_show
        si.wShowWindow = getattr(subprocess, "SW_HIDE", 0)
        kwargs["startupinfo"] = si
    return kwargs


def parse_dotenv_content(text: str) -> dict[str, str]:
    """Parsea el contenido de un archivo .env sin exponer ni ejecutar código."""
    import io
    from dotenv import dotenv_values

    parsed = dotenv_values(stream=io.StringIO(text or ""))
    return {
        str(k).strip(): str(v).strip()
        for k, v in parsed.items()
        if k and v is not None and str(v).strip() != ""
    }


def reload_settings_from_env(env_path: Path | None = None) -> dict[str, Any]:
    """Recarga variables desde `.env` al entorno y actualiza la instancia `settings` en caliente."""
    target = env_path or (Path(__file__).resolve().parent.parent / ".env")
    loaded = False
    if target.exists():
        loaded = bool(load_dotenv(dotenv_path=target, override=True))

    settings.coticraft_github_repo = os.getenv("COTICRAFT_GITHUB_REPO", DEFAULT_GITHUB_REPO).strip() or DEFAULT_GITHUB_REPO
    settings.cadcraft_host = os.getenv("CADCRAFT_HOST", settings.cadcraft_host)
    if os.getenv("CADCRAFT_PORT"):
        settings.cadcraft_port = int(os.getenv("CADCRAFT_PORT", str(settings.cadcraft_port)))
    if os.getenv("CADCRAFT_TOKEN_PATH"):
        settings.cadcraft_token_path = os.getenv("CADCRAFT_TOKEN_PATH", "")

    settings.gemini_api_key = os.getenv("GEMINI_API_KEY", "").strip()
    settings.gemini_paid_api_key = os.getenv("GEMINI_PAID_API_KEY", "").strip()
    settings.sensenova_api_key = os.getenv("SENSENOVA_API_KEY", "").strip()
    if os.getenv("SENSENOVA_BASE_URL"):
        settings.sensenova_base_url = os.getenv("SENSENOVA_BASE_URL", settings.sensenova_base_url).rstrip("/")
    settings.openrouter_api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    settings.mistral_api_key = os.getenv("MISTRAL_API_KEY", "").strip()
    settings.deepseek_api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    settings.xiaomi_mimo_api_key = os.getenv("XIAOMI_MIMO_API_KEY", "").strip()
    settings.minimax_api_key = os.getenv("MINIMAX_API_KEY", "").strip()
    settings.anthropic_api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    settings.openai_api_key = os.getenv("OPENAI_API_KEY", "").strip()
    return {"loaded": loaded, "path": str(target)}


settings = Settings()

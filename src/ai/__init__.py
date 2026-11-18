from __future__ import annotations

from ..config import settings
from .base import BaseAIProvider
from .openai_compat import OpenAICompatibleProvider
from .anthropic_provider import AnthropicProvider
from .gemini_provider import GeminiNativeProvider


def _build_provider(provider_name: str, model_name: str, base_url: str, api_key: str) -> BaseAIProvider:
    prov = provider_name.lower().strip()

    if prov == "deterministic":
        raise ConnectionRefusedError("Modo determinista seleccionado por el usuario (sin llamada a IA externa).")

    if prov in ["gemini", "google"]:
        gkey = settings.gemini_api_key or api_key
        return GeminiNativeProvider(api_key=gkey, model=model_name)

    if prov in ["anthropic", "claude"]:
        akey = settings.anthropic_api_key or api_key
        return AnthropicProvider(api_key=akey, model=model_name)

    if prov == "openrouter":
        okey = settings.openrouter_api_key or api_key
        return OpenAICompatibleProvider(
            base_url="https://openrouter.ai/api/v1",
            api_key=okey,
            model=model_name,
        )

    if prov == "ollama":
        return OpenAICompatibleProvider(
            base_url="http://localhost:11434/v1",
            api_key="ollama",
            model=model_name,
        )

    return OpenAICompatibleProvider(
        base_url=base_url,
        api_key=api_key,
        model=model_name,
    )


def get_vision_provider() -> BaseAIProvider:
    """Instancia el proveedor de IA para Visión según la selección activa o .env."""
    return _build_provider(
        provider_name=settings.ai_vision_provider,
        model_name=settings.ai_vision_model,
        base_url=settings.ai_vision_base_url,
        api_key=settings.ai_vision_api_key,
    )


def get_reasoning_provider() -> BaseAIProvider:
    """Instancia el proveedor de IA para Razonamiento según la selección activa o .env."""
    return _build_provider(
        provider_name=settings.ai_reasoning_provider,
        model_name=settings.ai_reasoning_model,
        base_url=settings.ai_reasoning_base_url,
        api_key=settings.ai_reasoning_api_key,
    )

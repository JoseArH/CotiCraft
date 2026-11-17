from __future__ import annotations

from ..config import settings
from .base import BaseAIProvider
from .openai_compat import OpenAICompatibleProvider
from .anthropic_provider import AnthropicProvider


def get_vision_provider() -> BaseAIProvider:
    """Instancia el proveedor de IA para Visión según la configuración de .env."""
    provider = settings.ai_vision_provider.lower().strip()
    
    if provider in ["anthropic", "claude"]:
        api_key = settings.anthropic_api_key or settings.ai_vision_api_key
        return AnthropicProvider(
            api_key=api_key,
            model=settings.ai_vision_model,
        )
    
    # Por defecto openai_compat (cubre Ollama, LM Studio, OpenAI, Gemini endpoint OpenAI, etc.)
    return OpenAICompatibleProvider(
        base_url=settings.ai_vision_base_url,
        api_key=settings.ai_vision_api_key,
        model=settings.ai_vision_model,
    )


def get_reasoning_provider() -> BaseAIProvider:
    """Instancia el proveedor de IA para Razonamiento según la configuración de .env."""
    provider = settings.ai_reasoning_provider.lower().strip()
    
    if provider in ["anthropic", "claude"]:
        api_key = settings.anthropic_api_key or settings.ai_reasoning_api_key
        return AnthropicProvider(
            api_key=api_key,
            model=settings.ai_reasoning_model,
        )

    return OpenAICompatibleProvider(
        base_url=settings.ai_reasoning_base_url,
        api_key=settings.ai_reasoning_api_key,
        model=settings.ai_reasoning_model,
    )

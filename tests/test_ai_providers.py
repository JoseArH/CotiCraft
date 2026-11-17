import pytest
from src.config import settings
from src.ai import get_vision_provider, get_reasoning_provider
from src.ai.openai_compat import OpenAICompatibleProvider
from src.ai.anthropic_provider import AnthropicProvider


def test_get_providers():
    vision = get_vision_provider()
    reasoning = get_reasoning_provider()
    assert vision is not None
    assert reasoning is not None
    # Con la configuración por defecto (.env.example) debe ser OpenAICompatibleProvider
    assert isinstance(vision, (OpenAICompatibleProvider, AnthropicProvider))
    assert isinstance(reasoning, (OpenAICompatibleProvider, AnthropicProvider))


def test_openai_compat_parsing():
    from pydantic import BaseModel

    class DemoModel(BaseModel):
        msg: str
        value: int

    parsed = OpenAICompatibleProvider._parse_json_to_model(
        '```json\n{"msg": "ok", "value": 42}\n```', DemoModel
    )
    assert parsed.msg == "ok"
    assert parsed.value == 42

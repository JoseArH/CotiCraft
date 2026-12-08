import pytest
from src.config import settings
from src.ai import get_vision_provider, get_reasoning_provider
from src.ai.openai_compat import OpenAICompatibleProvider
from src.ai.anthropic_provider import AnthropicProvider
from src.ai.gemini_provider import GeminiNativeProvider


def test_get_providers():
    vision = get_vision_provider()
    reasoning = get_reasoning_provider()
    assert vision is not None
    assert reasoning is not None
    assert isinstance(vision, (OpenAICompatibleProvider, AnthropicProvider, GeminiNativeProvider))
    assert isinstance(reasoning, (OpenAICompatibleProvider, AnthropicProvider, GeminiNativeProvider))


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


def _make_reasoning_retry_client(calls: list[dict]):
    from types import SimpleNamespace

    class _FakeCompletions:
        def create(self, **kwargs):
            calls.append(dict(kwargs))
            if len(calls) == 1:
                msg = SimpleNamespace(content="", reasoning_content="thinking without json...")
            else:
                msg = SimpleNamespace(content='{"ok": true}', reasoning_content="")
            usage = SimpleNamespace(prompt_tokens=10, completion_tokens=20, total_tokens=30)
            return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=usage)

    return SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))


def test_openai_compat_retry_resets_thinking_level_for_deepseek_xiaomi_and_openrouter():
    """Cuando `thinking_level='MEDIUM'` falla por solo razonamiento, el intento 2 debe reducir/desactivar reasoning."""
    # 1. DeepSeek
    ds_calls: list[dict] = []
    ds = OpenAICompatibleProvider(
        base_url="https://api.deepseek.com/v1",
        api_key="fake",
        model="deepseek-flash",
        tracking_id="deepseek_api_2:deepseek-flash",
    )
    ds.client = _make_reasoning_retry_client(ds_calls)
    assert ds._chat_completion_with_fallback(
        messages=[{"role": "user", "content": "hi"}],
        temperature=0.1,
        json_object=True,
        thinking_level="MEDIUM",
    ) == '{"ok": true}'
    assert ds_calls[0]["extra_body"] == {"reasoning_effort": "medium"}
    assert ds_calls[1]["extra_body"] == {"reasoning_effort": "low"}

    # 2. Xiaomi MiMo
    xm_calls: list[dict] = []
    xm = OpenAICompatibleProvider(
        base_url="https://token-plan-sgp.xiaomimimo.com/v1",
        api_key="fake",
        model="mimo-v2.6-pro",
        tracking_id="xiaomi_mimo:mimo-v2.6-pro",
    )
    xm.client = _make_reasoning_retry_client(xm_calls)
    assert xm._chat_completion_with_fallback(
        messages=[{"role": "user", "content": "hi"}],
        temperature=0.1,
        json_object=True,
        thinking_level="MEDIUM",
    ) == '{"ok": true}'
    assert "extra_body" not in xm_calls[0]
    assert xm_calls[1]["extra_body"] == {"thinking": {"type": "disabled"}}

    # 3. OpenRouter
    or_calls: list[dict] = []
    op = OpenAICompatibleProvider(
        base_url="https://openrouter.ai/api/v1",
        api_key="fake",
        model="qwen/qwen3-vl",
        tracking_id="openrouter:qwen/qwen3-vl",
    )
    op.client = _make_reasoning_retry_client(or_calls)
    assert op._chat_completion_with_fallback(
        messages=[{"role": "user", "content": "hi"}],
        temperature=0.1,
        json_object=True,
        thinking_level="MEDIUM",
    ) == '{"ok": true}'
    assert or_calls[0]["extra_body"] == {"reasoning": {"effort": "medium"}}
    assert or_calls[1]["extra_body"] == {"reasoning": {"effort": "low"}}


def test_openai_compat_skips_retry_when_attempt1_exceeds_elapsed_budget(monkeypatch):
    """Si el intento 1 ya tardó >= _MAX_RETRY_ELAPSED_S solo razonando, aborta sin reintento interno para dar paso a AutoFallback."""
    calls: list[dict] = []
    prov = OpenAICompatibleProvider(
        base_url="https://api.deepseek.com/v1",
        api_key="fake",
        model="deepseek-flash",
        tracking_id="deepseek_api_2:deepseek-flash",
    )
    prov.client = _make_reasoning_retry_client(calls)
    monkeypatch.setattr(prov, "_MAX_RETRY_ELAPSED_S", 0.0)

    with pytest.raises(ValueError, match="solo razonamiento"):
        prov._chat_completion_with_fallback(
            messages=[{"role": "user", "content": "hi"}],
            temperature=0.1,
            json_object=True,
            thinking_level="MEDIUM",
        )
    assert len(calls) == 1


def test_openai_compat_optimize_image_payload():
    """Comprime PNGs pesados a JPEG <=1152px y deja intactos bytes no válidos."""
    from io import BytesIO
    import random
    from PIL import Image, ImageDraw

    rng = random.Random(42)
    im = Image.new("RGBA", (1800, 1200), (245, 248, 252, 255))
    # Añadir textura/ruido suave realista para que el PNG sin pérdida sea pesado (como un plano escaneado)
    px = im.load()
    for y in range(0, 1200, 2):
        for x in range(0, 1800, 2):
            v = rng.randint(210, 250)
            px[x, y] = (v, v, v, 255)
    draw = ImageDraw.Draw(im)
    for i in range(0, 1800, 25):
        draw.line((i, 0, 1800 - i, 1200), fill=(20 + (i % 200), 40, 120, 255), width=2)
    buf = BytesIO()
    im.save(buf, format="PNG")
    raw_png = buf.getvalue()

    opt_bytes, opt_mime = OpenAICompatibleProvider._optimize_image_for_openai_compat(raw_png, "image/png")
    assert opt_mime == "image/jpeg"
    assert len(opt_bytes) < len(raw_png)
    with Image.open(BytesIO(opt_bytes)) as out_im:
        assert max(out_im.size) <= 1152

    fake = b"not-a-real-image"
    same_bytes, same_mime = OpenAICompatibleProvider._optimize_image_for_openai_compat(fake, "image/png")
    assert same_bytes == fake
    assert same_mime == "image/png"

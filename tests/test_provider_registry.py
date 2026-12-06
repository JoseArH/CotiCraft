from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from src.agents.visual_cad_designer import VisualCadDesignerAgent
from src.ai import _build_provider
from src.ai.provider_registry import (
    ProviderRegistry,
    _DiscoverRankResponse,
    _EnrichedModelUpdate,
    _RankingResponse,
)
from src.models.evidencia import EvidenciaResult


def test_registry_seed_and_toggle_free_and_paid(tmp_path: Path):
    reg_path = tmp_path / "ai_providers.json"
    reg = ProviderRegistry(registry_path=reg_path)

    state = reg.get_state_for_ui()
    provider_ids = {p["id"] for p in state["providers"]}
    assert {"gemini", "sensenova", "openrouter", "mistral", "ollama"}.issubset(provider_ids)

    # Deshabilitar uno gratuito y habilitar solo un modelo específico
    reg.update_model_selection(enabled_ids=["gemini:gemini-3.8-flash"])
    cat_ids = [m["id"] for m in reg.get_active_catalog()]
    assert cat_ids == ["gemini:gemini-3.8-flash", "deterministic:local"]


def test_add_paid_providers_fetch_models_and_build_provider(tmp_path: Path):
    reg = ProviderRegistry(registry_path=tmp_path / "ai_providers.json")

    ds = reg.upsert_provider(
        name="DeepSeek Paga",
        preset="deepseek",
        api_key="sk-ds-test-123456",
        is_paid=True,
    )
    mimo = reg.upsert_provider(
        name="Xiaomi MiMo Paga",
        preset="xiaomi_mimo",
        api_key="sk-mimo-test-123456",
        is_paid=True,
    )
    gpaid = reg.upsert_provider(
        name="Google Gemini Paga",
        preset="gemini",
        api_key="AIzaPaidKeyTest999",
        is_paid=True,
    )

    def _fake_get(url: str, headers=None, timeout=12.0):
        if "deepseek" in url:
            return {"data": [{"id": "deepseek-chat"}, {"id": "deepseek-reasoner"}]}
        if "xiaomimimo" in url:
            return {"data": [{"id": "mimo-v2-flash"}, {"id": "mimo-vl-7b"}]}
        if "generativelanguage" in url:
            return {
                "models": [
                    {
                        "name": "models/gemini-2.5-pro",
                        "supportedGenerationMethods": ["generateContent"],
                    }
                ]
            }
        return {}

    with patch("src.ai.provider_registry._http_get_json", side_effect=_fake_get):
        res_ds = reg.fetch_provider_models(ds["id"])
        res_mimo = reg.fetch_provider_models(mimo["id"])
        res_g = reg.fetch_provider_models(gpaid["id"])

    assert res_ds["ok"] and "deepseek-reasoner" in res_ds["models"]
    assert res_mimo["ok"] and "mimo-v2-flash" in res_mimo["models"]
    assert res_g["ok"] and "gemini-2.5-pro" in res_g["models"]

    # Habilitar modelos nuevos en el desplegable
    reg.update_model_selection(
        enabled_ids=[
            f"{ds['id']}:deepseek-reasoner",
            f"{mimo['id']}:mimo-v2-flash",
            f"{gpaid['id']}:gemini-2.5-pro",
        ]
    )
    cat = reg.get_active_catalog()
    cat_ids = [c["id"] for c in cat]
    assert f"{ds['id']}:deepseek-reasoner" in cat_ids
    assert f"{mimo['id']}:mimo-v2-flash" in cat_ids
    assert f"{gpaid['id']}:gemini-2.5-pro" in cat_ids

    with patch("src.ai.provider_registry.provider_registry", reg):
        prov_ds = _build_provider(
            provider_name="openai_compat",
            model_name="deepseek-reasoner",
            base_url="",
            api_key="",
            tracking_id=f"{ds['id']}:deepseek-reasoner",
        )
        assert prov_ds.api_key == "sk-ds-test-123456"
        assert "deepseek.com" in prov_ds.base_url

        prov_gp = _build_provider(
            provider_name="gemini",
            model_name="gemini-2.5-pro",
            base_url="",
            api_key="",
            tracking_id=f"{gpaid['id']}:gemini-2.5-pro",
        )
        assert prov_gp.api_key == "AIzaPaidKeyTest999"


def test_detect_local_models_and_rank_with_local_ai(tmp_path: Path):
    reg = ProviderRegistry(registry_path=tmp_path / "ai_providers.json")

    def _fake_local_get(url: str, headers=None, timeout=12.0):
        if "11434/api/tags" in url:
            return {"models": [{"name": "qwen3.5:9b"}, {"name": "gemma4:e4b"}]}
        if "1234/v1/models" in url:
            return {"data": [{"id": "qwen2.5-vl-7b-instruct"}]}
        raise ConnectionError("offline")

    with patch("src.ai.provider_registry._http_get_json", side_effect=_fake_local_get):
        det = reg.detect_local_models()

    assert det["ok"] is True
    assert det["ollama"]["models"] == ["qwen3.5:9b", "gemma4:e4b"]
    assert det["lmstudio"]["models"] == ["qwen2.5-vl-7b-instruct"]

    # Habilitar 3 modelos y ordenar con IA local mockeada
    reg.update_model_selection(
        enabled_ids=[
            "ollama:gemma4:e4b",
            "gemini:gemini-3.8-flash",
            "lmstudio:qwen2.5-vl-7b-instruct",
        ]
    )

    with patch("src.ai.local_ollama.local_ollama.pick_vision_model", return_value="qwen3.5:9b"), patch(
        "src.ai.local_ollama.local_ollama.chat_structured",
        return_value=_RankingResponse(
            ordered_ids=[
                "gemini:gemini-3.8-flash",
                "lmstudio:qwen2.5-vl-7b-instruct",
                "ollama:gemma4:e4b",
            ],
            reason="Mayor capacidad multimodal primero",
        ),
    ):
        rk = reg.rank_enabled_models_with_local_ai()

    assert rk["ok"] is True
    assert rk["ranked_by"] == "ollama:qwen3.5:9b"
    assert [m["id"] for m in reg.get_active_catalog()] == [
        "gemini:gemini-3.8-flash",
        "lmstudio:qwen2.5-vl-7b-instruct",
        "ollama:gemma4:e4b",
        "deterministic:local",
    ]

    # Fallback heurístico si Ollama local no responde
    with patch("src.ai.local_ollama.local_ollama.pick_vision_model", return_value=""), patch(
        "src.ai.local_ollama.local_ollama.pick_coder_model", return_value=""
    ), patch(
        "src.ai.local_ollama.local_ollama.pick_text_advisor_model", return_value=""
    ):
        rk_h = reg.rank_enabled_models_with_local_ai()
    assert rk_h["ok"] is True
    assert rk_h["ranked_by"] == "heuristica"


def test_ensure_view_crops_quadrants_for_image_and_pdf(tmp_path: Path):
    img_path = tmp_path / "plano.png"
    Image.new("RGB", (1200, 900), (240, 240, 240)).save(img_path)

    crops_img = VisualCadDesignerAgent._ensure_view_crops(img_path, evidencia=None, max_crops=4)
    assert len(crops_img) == 4
    with Image.open(BytesIO(crops_img[0])) as q0:
        assert q0.width > 500 and q0.height > 400

    pdf_path = tmp_path / "plano.pdf"
    pdf_path.write_bytes(b"%PDF-1.4 dummy")
    page_png = tmp_path / "page_1.png"
    Image.new("RGB", (1400, 1000), (255, 255, 255)).save(page_png)
    ev = EvidenciaResult(
        job_id="test_crop",
        archivo_origen=str(pdf_path),
        tipo_archivo="pdf",
        paginas_renderizadas=[str(page_png)],
    )
    crops_pdf = VisualCadDesignerAgent._ensure_view_crops(pdf_path, evidencia=ev, target_page=1, max_crops=4)
    assert len(crops_pdf) == 4


def test_context_window_extraction_from_gemini_openrouter_and_ollama(tmp_path: Path):
    reg = ProviderRegistry(registry_path=tmp_path / "ai_providers.json")
    gpaid = reg.upsert_provider(name="Gemini Ctx", preset="gemini", api_key="AIzaCtx123", is_paid=True)

    def _fake_get(url: str, headers=None, timeout=12.0):
        if "generativelanguage" in url:
            return {
                "models": [
                    {
                        "name": "models/gemini-2.5-pro",
                        "supportedGenerationMethods": ["generateContent"],
                        "inputTokenLimit": 2097152,
                    }
                ]
            }
        if "11434/api/tags" in url:
            return {"models": [{"name": "qwen3.5:9b"}]}
        if "openrouter.ai/api/v1/models" in url:
            return {"data": [{"id": "mistralai/mistral-large", "context_length": 131072}]}
        raise ConnectionError("offline")

    def _fake_post(url: str, payload: dict, headers=None, timeout=4.0):
        if "11434/api/show" in url:
            return {"model_info": {"qwen3.context_length": 65536}}
        return {}

    with patch("src.ai.provider_registry._http_get_json", side_effect=_fake_get), patch(
        "src.ai.provider_registry._http_post_json", side_effect=_fake_post
    ):
        reg.fetch_provider_models(gpaid["id"])
        reg.detect_local_models()

    reg.update_model_selection(enabled_ids=[f"{gpaid['id']}:gemini-2.5-pro", "ollama:qwen3.5:9b"])
    cat_by_id = {m["id"]: m for m in reg.get_active_catalog()}
    assert cat_by_id[f"{gpaid['id']}:gemini-2.5-pro"]["context_window"] == 2097152
    assert cat_by_id["ollama:qwen3.5:9b"]["context_window"] == 65536


def test_discover_and_rank_all_models_free_priority_and_internal_local(tmp_path: Path, monkeypatch):
    from src.config import settings

    reg = ProviderRegistry(registry_path=tmp_path / "ai_providers.json")
    monkeypatch.setattr(settings, "sensenova_api_key", "sn-fake-key")
    monkeypatch.setattr(settings, "openrouter_api_key", "or-fake-key")
    monkeypatch.setattr(settings, "gemini_api_key", "")
    monkeypatch.setattr(settings, "mistral_api_key", "")

    ds = reg.upsert_provider(name="DeepSeek Paga", preset="deepseek", api_key="sk-ds", is_paid=True)
    reg.update_model_selection(
        enabled_ids=[
            "sensenova:sensenova-6.8-flash",
            f"{ds['id']}:deepseek-reasoner",
            "ollama:qwen3.5:9b",
        ]
    )

    def _fake_get(url: str, headers=None, timeout=12.0):
        if "openrouter.ai/api/v1/models" in url:
            return {
                "data": [
                    {"id": "nvidia/nemotron-3.5-super-vl:free", "context_length": 1000000},
                    {"id": "deepseek/deepseek-reasoner", "context_length": 128000},
                ]
            }
        if "deepseek" in url:
            return {"data": [{"id": "deepseek-reasoner"}]}
        if "11434/api/tags" in url:
            return {"models": [{"name": "qwen3.5:9b"}]}
        raise ConnectionError("skip")

    def _fake_post(url: str, payload: dict, headers=None, timeout=4.0):
        if "11434/api/show" in url:
            return {"model_info": {"qwen3.context_length": 40960}}
        return {}

    called_models = []

    def _fake_gen(self, prompt, response_model, system_prompt="", temperature=0.1, json_schema=None):
        called_models.append(self.model)
        return _DiscoverRankResponse(
            ordered_ids=[
                f"{ds['id']}:deepseek-reasoner",
                "sensenova:sensenova-6.8-flash",
                "ollama:qwen3.5:9b",
            ],
            updates=[
                _EnrichedModelUpdate(id=f"{ds['id']}:deepseek-reasoner", context_window=128000, daily_limit=None),
            ],
            reason="DeepSeek Reasoner lidera en CAD 3D",
        )

    with patch("src.ai.provider_registry._http_get_json", side_effect=_fake_get), patch(
        "src.ai.provider_registry._http_post_json", side_effect=_fake_post
    ), patch("src.ai.quota_tracker.quota_tracker.sync_openrouter_account_quota", return_value={"ok": False}), patch(
        "src.ai.openai_compat.OpenAICompatibleProvider.generate_structured", _fake_gen
    ):
        res = reg.discover_and_rank_all_models()

    # No hubo deepseek:free en OpenRouter, así que pasó directo al #2: SenseNova
    assert called_models[0] == "sensenova-6.8-flash"
    assert res["ranking"]["ranked_by"] == "sensenova:sensenova-6.8-flash"
    cat = {m["id"]: m for m in reg.get_active_catalog()}
    assert cat[f"{ds['id']}:deepseek-reasoner"]["context_window"] == 128000
    assert cat["ollama:qwen3.5:9b"]["context_window"] == 40960

    # Verificar selector de IA local para revisiones internas
    assert reg.set_internal_local_model("ollama:qwen3.5:9b") == "qwen3.5:9b"
    assert reg.get_internal_local_model() == "qwen3.5:9b"
    ui = reg.get_state_for_ui()
    assert ui["internal_local_model"] == "qwen3.5:9b"


def test_inferred_context_cost_estimation_and_project_usage_tracking(tmp_path: Path, monkeypatch):
    from src.ai.quota_tracker import (
        ModelQuotaTracker,
        begin_project_usage_tracking,
        bind_and_flush_project_usage,
        end_project_usage_tracking,
    )
    from src.ai import provider_registry as pr_mod
    from src.web.projects import ProjectStore

    reg = ProviderRegistry(registry_path=tmp_path / "ai_providers.json")
    ds = reg.upsert_provider(name="DeepSeek Paga", preset="deepseek", api_key="sk-ds-paid", is_paid=True)
    reg.update_model_selection(enabled_ids=[f"{ds['id']}:deepseek-reasoner", "gemini:gemini-3.8-flash", "ollama:qwen3.5:9b"])

    # Todo modelo tiene context_window (inferido o real) para mostrarse en el desplegable
    cat_by_id = {m["id"]: m for m in reg.get_active_catalog()}
    assert cat_by_id[f"{ds['id']}:deepseek-reasoner"]["context_window"] == 128_000
    assert cat_by_id["gemini:gemini-3.8-flash"]["context_window"] == 1_000_000
    assert cat_by_id["ollama:qwen3.5:9b"]["context_window"] == 32_768

    # Costo USD: gratis/local = 0.0, paga > 0.0
    assert reg.estimate_call_cost_usd("gemini:gemini-3.8-flash", prompt_tokens=10000, completion_tokens=2000) == 0.0
    assert reg.estimate_call_cost_usd("ollama:qwen3.5:9b", prompt_tokens=10000, completion_tokens=2000) == 0.0
    paid_cost = reg.estimate_call_cost_usd(f"{ds['id']}:deepseek-reasoner", prompt_tokens=100_000, completion_tokens=10_000)
    assert paid_cost > 0.0

    # Tracking acumulado por proyecto (tokens + USD) incluyendo buffer pre-attach y flush
    work_dir = tmp_path / "work"
    store = ProjectStore(work_dir)
    tracker = ModelQuotaTracker(state_path=tmp_path / "usage.json")
    monkeypatch.setattr(pr_mod, "provider_registry", reg)

    tok, ctx = begin_project_usage_tracking(project_id=None, work_dir=work_dir)
    try:
        tracker.record_success(f"{ds['id']}:deepseek-reasoner", prompt_tokens=100_000, completion_tokens=10_000)
        tracker.record_success("ollama:qwen3.5:9b", prompt_tokens=2000, completion_tokens=500)
        (work_dir / "job_test").mkdir(parents=True, exist_ok=True)
        proj = store.attach_job("job_test")
        bind_and_flush_project_usage(ctx, proj["project_id"], work_dir)
    finally:
        end_project_usage_tracking(tok)

    projs = store.list_projects()
    assert len(projs) == 1
    assert projs[0]["ai_tokens_total"] == 112_500
    assert projs[0]["ai_cost_usd"] == paid_cost
    assert projs[0]["ai_calls"] == 2



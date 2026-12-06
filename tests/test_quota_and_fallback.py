from __future__ import annotations

import io
import json
import sys
import urllib.error
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import src.ai as ai_mod
from src.ai import run_with_model_fallback
from src.ai.base import QuotaExhaustedError
from src.ai.gemini_provider import GeminiNativeProvider
from src.ai.openai_compat import OpenAICompatibleProvider
from src.ai.quota_tracker import ModelQuotaTracker
from src.config import AVAILABLE_INTERPRETER_MODELS, settings


def test_models_ordered_by_intelligence():
    ranks = [m["intelligence_rank"] for m in AVAILABLE_INTERPRETER_MODELS]
    assert ranks == sorted(ranks)
    ai_models = [m for m in AVAILABLE_INTERPRETER_MODELS if m.get("provider") != "deterministic"]
    cloud_models = [m for m in ai_models if not m.get("manual_only")]
    assert len(cloud_models) <= 10
    assert AVAILABLE_INTERPRETER_MODELS[0]["id"] == "gemini:gemini-3.8-flash"
    assert any(m["id"] == "sensenova:sensenova-6.8-flash" for m in AVAILABLE_INTERPRETER_MODELS)
    assert any(m["id"] == "mistral:ministral-14b-latest" for m in AVAILABLE_INTERPRETER_MODELS)
    ids = [m["id"] for m in AVAILABLE_INTERPRETER_MODELS]
    assert ids.index("sensenova:sensenova-6.8-flash") < ids.index("mistral:ministral-14b-latest") < ids.index("ollama:qwen3.5:9b") < ids.index("ollama:qwen3.5:4b") < ids.index("deterministic:local")
    assert AVAILABLE_INTERPRETER_MODELS[-1]["id"] == "deterministic:local"


def test_legacy_alias_resolves():
    original = settings.active_model_choice
    try:
        selected = settings.set_active_choice("gemini:gemini-3-flash-preview,gemini-3.1-flash-lite")
        assert selected["id"] == "gemini:gemini-3.6-flash"
        assert settings.active_model_choice == "gemini:gemini-3.6-flash"
        sn_alias = settings.get_catalog_item("sensenova:sensenova-v6-8-flash-lite")
        assert sn_alias is not None and sn_alias["id"] == "sensenova:sensenova-6.8-flash-lite"
    finally:
        settings.set_active_choice(original)


def test_quota_tracker_counts_rollover_and_adaptive_limit(tmp_path: Path, monkeypatch):
    tracker = ModelQuotaTracker(state_path=tmp_path / "usage.json")
    item = settings.get_catalog_item("gemini:gemini-3-flash-preview")
    assert item is not None

    st0 = tracker.get_model_status(item)
    assert st0["used_today"] == 0
    assert st0["daily_limit"] == 20
    assert st0["remaining_today"] == 20

    tracker.record_success("gemini:gemini-3-flash-preview", prompt_tokens=100, completion_tokens=50, total_tokens=150)
    st1 = tracker.get_model_status(item)
    assert st1["used_today"] == 1
    assert st1["remaining_today"] == 19
    assert st1["tokens_today"] == 150
    assert st1["last_tokens"] == 150

    # Adaptive bump if API permits more than initial 20 estimate
    for _ in range(20):
        tracker.record_success("gemini:gemini-3-flash-preview", total_tokens=10)
    st21 = tracker.get_model_status(item)
    assert st21["used_today"] == 21
    assert st21["daily_limit"] == 50
    assert st21["remaining_today"] == 29

    # Explicit exhaustion pins limit to actual observed usage and remaining to 0
    tracker.mark_exhausted("gemini:gemini-3-flash-preview", reason="PerDay limit reached")
    st_ex = tracker.get_model_status(item)
    assert st_ex["exhausted"] is True
    assert st_ex["remaining_today"] == 0
    assert st_ex["daily_limit"] == 21

    # Next day resets everything cleanly
    monkeypatch.setattr(ModelQuotaTracker, "_today_str", staticmethod(lambda: "2099-01-01"))
    st_next = tracker.get_model_status(item)
    assert st_next["used_today"] == 0
    assert st_next["exhausted"] is False
    assert st_next["remaining_today"] == 20


def test_gemini_provider_detects_daily_quota_429(monkeypatch):
    def fake_urlopen(req, timeout=30.0):
        payload = json.dumps({
            "error": {
                "code": 429,
                "message": "Quota exceeded for GenerateRequestsPerDayPerProjectPerModel-FreeTier",
                "details": [{"violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}],
            }
        }).encode("utf-8")
        raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {}, io.BytesIO(payload))

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    prov = GeminiNativeProvider(api_key="test-key", model="gemini-3-flash-preview", tracking_id="gemini:gemini-3-flash-preview")
    with pytest.raises(QuotaExhaustedError) as exc_info:
        prov.generate_text("hola")
    assert exc_info.value.is_daily is True
    assert exc_info.value.status_code == 429


def test_openai_compat_detects_daily_quota():
    is_q, is_daily, code, _ = OpenAICompatibleProvider._classify_openai_error(
        SimpleNamespace(status_code=429, __str__=lambda self: "Rate limit exceeded: free-models-per-day")
    )
    assert is_q is True
    assert is_daily is True
    assert code == 429


def test_auto_fallback_switches_to_next_smartest_model(tmp_path: Path, monkeypatch):
    tracker = ModelQuotaTracker(state_path=tmp_path / "usage.json")
    monkeypatch.setattr(sys.modules["src.ai.quota_tracker"], "quota_tracker", tracker)
    monkeypatch.setattr(ai_mod, "quota_tracker", tracker)

    orig_choice = settings.active_model_choice
    orig_gkey = settings.gemini_api_key
    orig_skey = settings.sensenova_api_key
    orig_okey = settings.openrouter_api_key
    orig_mkey = settings.mistral_api_key
    try:
        settings.gemini_api_key = "fake-gemini-key"
        settings.sensenova_api_key = ""
        settings.openrouter_api_key = ""  # OpenRouter unconfigured -> should be skipped!
        settings.mistral_api_key = ""
        settings.set_active_choice("gemini:gemini-3.8-flash")

        called_models: list[str] = []

        class FakeProvider:
            def __init__(self, model_name: str):
                self.model_name = model_name

            def run_call(self) -> str:
                called_models.append(self.model_name)
                if self.model_name == "gemini-3.8-flash":
                    raise QuotaExhaustedError(
                        "gemini:gemini-3.8-flash",
                        reason="GenerateRequestsPerDayPerProjectPerModel-FreeTier",
                        status_code=429,
                        is_daily=True,
                    )
                return f"ok:{self.model_name}"

        monkeypatch.setattr(ai_mod, "get_vision_provider", lambda: FakeProvider(settings.ai_vision_model))

        result = run_with_model_fallback("vision", lambda p: p.run_call())
        assert result == "ok:gemini-3.6-flash"
        assert called_models == ["gemini-3.8-flash", "gemini-3.6-flash"]
        assert settings.active_model_choice == "gemini:gemini-3.6-flash"
        assert tracker.is_exhausted("gemini:gemini-3.8-flash") is True
        sw = tracker.get_last_auto_switch()
        assert sw is not None
        assert sw["from_id"] == "gemini:gemini-3.8-flash"
        assert sw["to_id"] == "gemini:gemini-3.6-flash"
    finally:
        settings.gemini_api_key = orig_gkey
        settings.sensenova_api_key = orig_skey
        settings.openrouter_api_key = orig_okey
        settings.mistral_api_key = orig_mkey
        settings.set_active_choice(orig_choice)


def test_auto_fallback_cascades_to_deterministic_when_all_exhausted(tmp_path: Path, monkeypatch):
    tracker = ModelQuotaTracker(state_path=tmp_path / "usage.json")
    monkeypatch.setattr(sys.modules["src.ai.quota_tracker"], "quota_tracker", tracker)
    monkeypatch.setattr(ai_mod, "quota_tracker", tracker)

    orig_choice = settings.active_model_choice
    orig_gkey = settings.gemini_api_key
    orig_skey = settings.sensenova_api_key
    orig_okey = settings.openrouter_api_key
    orig_mkey = settings.mistral_api_key
    try:
        settings.gemini_api_key = "fake-gemini-key"
        settings.sensenova_api_key = ""
        settings.openrouter_api_key = ""
        settings.mistral_api_key = ""
        settings.set_active_choice("gemini:gemini-3.6-flash")
        monkeypatch.setattr(tracker, "_is_ollama_running", lambda force=False: False)

        class AlwaysExhaustedProvider:
            def run_call(self) -> str:
                raise QuotaExhaustedError(
                    settings.active_model_choice,
                    reason="Daily quota exhausted",
                    status_code=429,
                    is_daily=True,
                )

        monkeypatch.setattr(ai_mod, "get_reasoning_provider", lambda: AlwaysExhaustedProvider())

        with pytest.raises(ConnectionRefusedError):
            run_with_model_fallback("reasoning", lambda p: p.run_call())

        assert settings.active_model_choice == "deterministic:local"
        assert tracker.is_exhausted("gemini:gemini-3.6-flash") is True
        assert tracker.is_exhausted("gemini:gemini-3.5-flash") is True
        assert tracker.is_exhausted("gemini:gemini-3.5-flash-lite") is True
    finally:
        settings.gemini_api_key = orig_gkey
        settings.sensenova_api_key = orig_skey
        settings.openrouter_api_key = orig_okey
        settings.mistral_api_key = orig_mkey
        settings.set_active_choice(orig_choice)


def test_web_api_exposes_quota_status():
    from src.web.app import app

    client = TestClient(app)
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    data = r_health.json()
    assert "models" in data
    assert "active_model_status" in data
    assert data["models"][0]["id"] == "gemini:gemini-3.8-flash"
    assert "quota" in data["models"][0]
    assert "remaining_today" in data["models"][0]["quota"]

    r_models = client.get("/api/models")
    assert r_models.status_code == 200
    assert len(r_models.json()["models"]) == len(AVAILABLE_INTERPRETER_MODELS)


def test_daily_reset_restores_smartest_model_and_repeats_cycle(tmp_path: Path, monkeypatch):
    current_day = ["2026-11-19"]
    monkeypatch.setattr(ModelQuotaTracker, "_today_str", staticmethod(lambda: current_day[0]))

    tracker = ModelQuotaTracker(state_path=tmp_path / "usage.json")
    monkeypatch.setattr(sys.modules["src.ai.quota_tracker"], "quota_tracker", tracker)
    monkeypatch.setattr(ai_mod, "quota_tracker", tracker)
    monkeypatch.setattr(tracker, "_is_ollama_running", lambda force=False: False)

    orig_choice = settings.active_model_choice
    orig_gkey = settings.gemini_api_key
    orig_skey = settings.sensenova_api_key
    orig_okey = settings.openrouter_api_key
    orig_mkey = settings.mistral_api_key
    try:
        settings.gemini_api_key = "fake-gemini-key"
        settings.sensenova_api_key = ""
        settings.openrouter_api_key = ""
        settings.mistral_api_key = ""
        settings.set_active_choice("gemini:gemini-3.8-flash")

        # Day 1: #1 is exhausted -> falls back to #2 (gemini-3.6-flash)
        calls_day1: list[str] = []

        class DayProvider:
            def run_call(self) -> str:
                calls_day1.append(settings.active_model_choice)
                if settings.active_model_choice == "gemini:gemini-3.8-flash":
                    raise QuotaExhaustedError(
                        "gemini:gemini-3.8-flash",
                        reason="Daily limit reached",
                        status_code=429,
                        is_daily=True,
                    )
                return f"ok:{settings.active_model_choice}"

        monkeypatch.setattr(ai_mod, "get_vision_provider", lambda: DayProvider())

        assert run_with_model_fallback("vision", lambda p: p.run_call()) == "ok:gemini:gemini-3.6-flash"
        assert settings.active_model_choice == "gemini:gemini-3.6-flash"

        # Now Day 1 also exhausts remaining Gemini models -> falls back to deterministic:local
        tracker.mark_exhausted("gemini:gemini-3.6-flash", reason="Daily limit reached")
        tracker.mark_exhausted("gemini:gemini-3.5-flash", reason="Daily limit reached")
        tracker.mark_exhausted("gemini:gemini-3.7-flash", reason="Daily limit reached")
        tracker.mark_exhausted("gemini:gemini-3.5-flash-lite", reason="Daily limit reached")
        with pytest.raises(ConnectionRefusedError):
            run_with_model_fallback("vision", lambda p: p.run_call())
        assert settings.active_model_choice == "deterministic:local"

        # Day 2 arrives (midnight rollover): counter resets -> returns automatically to #1 (gemini-3.8-flash)!
        current_day[0] = "2099-11-20"
        calls_day1.clear()
        res_day2 = run_with_model_fallback("vision", lambda p: p.run_call())
        assert calls_day1 == ["gemini:gemini-3.8-flash", "gemini:gemini-3.6-flash"]
        assert res_day2 == "ok:gemini:gemini-3.6-flash"
        assert settings.active_model_choice == "gemini:gemini-3.6-flash"
    finally:
        settings.gemini_api_key = orig_gkey
        settings.sensenova_api_key = orig_skey
        settings.openrouter_api_key = orig_okey
        settings.mistral_api_key = orig_mkey
        settings.set_active_choice(orig_choice)


def test_web_auto_and_cli_commands(tmp_path: Path, monkeypatch):
    tracker = ModelQuotaTracker(state_path=tmp_path / "usage.json")
    qt_mod = sys.modules["src.ai.quota_tracker"]
    monkeypatch.setattr(qt_mod, "quota_tracker", tracker)
    monkeypatch.setattr(ai_mod, "quota_tracker", tracker)
    monkeypatch.setattr(tracker, "_is_ollama_running", lambda force=False: False)

    orig_choice = settings.active_model_choice
    orig_gkey = settings.gemini_api_key
    orig_skey = settings.sensenova_api_key
    orig_okey = settings.openrouter_api_key
    orig_mkey = settings.mistral_api_key
    try:
        settings.gemini_api_key = "fake-gemini-key"
        settings.sensenova_api_key = ""
        settings.openrouter_api_key = ""
        settings.mistral_api_key = ""
        settings.set_active_choice("gemini:gemini-3.6-flash")

        from src.web.app import app
        client = TestClient(app)

        # Manual selection disables auto_priority temporarily
        r_sel = client.post("/api/models/select", json={"model_id": "deterministic:local"})
        assert r_sel.status_code == 200
        assert r_sel.json()["active_model"] == "deterministic:local"
        assert r_sel.json()["auto_priority"] is False

        # /api/models/auto restores auto_priority and jumps back to #1
        r_auto = client.post("/api/models/auto")
        assert r_auto.status_code == 200
        assert r_auto.json()["active_model"] == "gemini:gemini-3.8-flash"
        assert r_auto.json()["auto_priority"] is True

        # CLI `next` skips #1 -> #2, and CLI `reset` restores #1
        assert qt_mod.main(["next"]) == 0
        assert settings.active_model_choice == "gemini:gemini-3.6-flash"
        assert qt_mod.main(["reset"]) == 0
        assert settings.active_model_choice == "gemini:gemini-3.8-flash"
    finally:
        settings.gemini_api_key = orig_gkey
        settings.sensenova_api_key = orig_skey
        settings.openrouter_api_key = orig_okey
        settings.mistral_api_key = orig_mkey
        settings.set_active_choice(orig_choice)


def test_manual_only_deepseek_excluded_from_auto_and_selectable_manually(tmp_path: Path, monkeypatch):
    tracker = ModelQuotaTracker(state_path=tmp_path / "usage.json")
    qt_mod = sys.modules["src.ai.quota_tracker"]
    monkeypatch.setattr(qt_mod, "quota_tracker", tracker)
    monkeypatch.setattr(ai_mod, "quota_tracker", tracker)
    monkeypatch.setattr(tracker, "_is_ollama_running", lambda force=False: True)

    orig_choice = settings.active_model_choice
    orig_gkey = settings.gemini_api_key
    orig_skey = settings.sensenova_api_key
    orig_okey = settings.openrouter_api_key
    orig_mkey = settings.mistral_api_key
    try:
        settings.gemini_api_key = ""
        settings.sensenova_api_key = ""
        settings.openrouter_api_key = "fake-or-key"
        settings.mistral_api_key = ""

        # Exhaust all automatic OpenRouter models
        for item in AVAILABLE_INTERPRETER_MODELS:
            if item["provider"] == "openrouter" and not item.get("manual_only"):
                tracker.mark_exhausted(item["id"], reason="Daily limit")

        # Auto-best and next-available must skip manual_only (Ollama) and land on deterministic:local
        best = tracker.find_best_available_model(live_check=False)
        assert best is not None
        assert best["id"] == "deterministic:local"

        nxt = tracker.find_next_available_model(after_id="openrouter:google/gemma-4-31b-it:free", live_check=False)
        assert nxt is not None
        assert nxt["id"] == "deterministic:local"

        # Legacy DeepSeek ID resolves cleanly without error
        item_legacy = settings.get_catalog_item("openrouter:deepseek/deepseek-v4.1-flash")
        assert item_legacy is not None

        # Manual click via API allows selecting manual_only local model
        from src.web.app import app
        client = TestClient(app)
        r_sel = client.post("/api/models/select", json={"model_id": "ollama:qwen3.5:4b"})
        assert r_sel.status_code == 200
        assert r_sel.json()["active_model"] == "ollama:qwen3.5:4b"
        assert r_sel.json()["auto_priority"] is False
    finally:
        settings.gemini_api_key = orig_gkey
        settings.sensenova_api_key = orig_skey
        settings.openrouter_api_key = orig_okey
        settings.mistral_api_key = orig_mkey
        settings.set_active_choice(orig_choice)


def test_mistral_model_configured_and_rate_limit_classification(tmp_path: Path, monkeypatch):
    tracker = ModelQuotaTracker(state_path=tmp_path / "usage.json")
    mistral_item = settings.get_catalog_item("mistral:ministral-14b-latest")
    assert mistral_item is not None
    orig_mkey = settings.mistral_api_key
    try:
        settings.mistral_api_key = ""
        ok_no, note_no = tracker.is_model_configured(mistral_item)
        assert ok_no is False
        assert "MISTRAL_API_KEY" in note_no

        settings.mistral_api_key = "fake-mistral-key"
        ok_yes, note_yes = tracker.is_model_configured(mistral_item)
        assert ok_yes is True
        assert note_yes == ""
    finally:
        settings.mistral_api_key = orig_mkey

    # 2 RPM active -> temporary cooldown, not daily exhaustion
    err_rpm = SimpleNamespace(
        status_code=429,
        response=SimpleNamespace(headers={"x-ratelimit-limit-req-minute": "2", "x-ratelimit-remaining-req-minute": "0"}),
        __str__=lambda self: "Rate limit exceeded (rate_limited)",
    )
    is_q, is_daily, code, _ = OpenAICompatibleProvider._classify_openai_error(err_rpm)
    assert is_q is True
    assert is_daily is False
    assert code == 429

    # 0 req/min limit -> tier blocked / exhausted for this model
    err_zero = SimpleNamespace(
        status_code=429,
        response=SimpleNamespace(headers={"x-ratelimit-limit-req-minute": "0", "x-ratelimit-remaining-req-minute": "0"}),
        __str__=lambda self: "Rate limit exceeded (rate_limited)",
    )
    is_q0, is_daily0, code0, _ = OpenAICompatibleProvider._classify_openai_error(err_zero)
    assert is_q0 is True
    assert is_daily0 is True
    assert code0 == 429


def test_openai_compat_provider_error_429_is_temporary_cooldown():
    class Fake429Error(Exception):
        status_code = 429

    err = Fake429Error("Error code: 429 - {'error': {'message': 'Provider returned error', 'code': 429}}")
    is_q, is_daily, code, _ = OpenAICompatibleProvider._classify_openai_error(err)
    assert is_q is True
    assert is_daily is False
    assert code == 429

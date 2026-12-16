from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from src.ai import provider_registry as pr_mod
from src.ai.provider_registry import ProviderRegistry
from src.ai.quota_tracker import (
    ModelQuotaTracker,
    begin_project_usage_tracking,
    bind_and_flush_project_usage,
    end_project_usage_tracking,
)
from src.web.projects import ProjectStore


def test_estimate_call_cost_usd_official_rates_peak_and_cached(tmp_path: Path):
    reg = ProviderRegistry(registry_path=tmp_path / "ai_providers.json")
    ds = reg.upsert_provider(name="DeepSeek Paga", preset="deepseek", api_key="sk-ds", is_paid=True)
    gm = reg.upsert_provider(name="Gemini Paga", preset="gemini", api_key="AIza-paid", is_paid=True)
    mm = reg.upsert_provider(name="MiniMax Paga", preset="minimax", api_key="sk-mm", is_paid=True)
    xm = reg.upsert_provider(
        name="Xiaomi MiMo",
        preset="custom",
        base_url="https://token-plan-sgp.xiaomimimo.com/v1",
        api_key="sk-xm",
        is_paid=True,
    )
    orr = reg.upsert_provider(name="OpenRouter", preset="openrouter", api_key="sk-or", is_paid=False)

    with reg._lock:
        reg._set_model_meta_unlocked(f"{orr['id']}:openai/gpt-4o", pricing_usd_per_m=[2.5, 10.0])

    off_peak = datetime(2026, 12, 15, 18, 0, tzinfo=timezone.utc)
    peak = datetime(2026, 12, 15, 2, 0, tzinfo=timezone.utc)
    y2027 = datetime(2027, 1, 15, 18, 0, tzinfo=timezone.utc)

    # DeepSeek off-peak vs peak & cache-hit discount
    assert reg.estimate_call_cost_usd(
        f"{ds['id']}:deepseek-flash", prompt_tokens=1_000_000, completion_tokens=1_000_000, now_utc=off_peak
    ) == 0.75
    assert reg.estimate_call_cost_usd(
        f"{ds['id']}:deepseek-flash", prompt_tokens=1_000_000, completion_tokens=1_000_000, now_utc=peak
    ) == 1.50
    assert reg.estimate_call_cost_usd(
        f"{ds['id']}:deepseek-flash",
        prompt_tokens=1_000_000,
        completion_tokens=0,
        cached_tokens=1_000_000,
        now_utc=off_peak,
    ) == 0.003
    assert reg.estimate_call_cost_usd(
        f"{ds['id']}:deepseek-v4-pro", prompt_tokens=1_000_000, completion_tokens=1_000_000, now_utc=off_peak
    ) == 2.64
    assert reg.estimate_call_cost_usd(
        f"{ds['id']}:deepseek-v4-pro", prompt_tokens=1_000_000, completion_tokens=1_000_000, now_utc=peak
    ) == 5.28

    # Gemini 3.8 / 3.7 Flash 2026 intro vs 2027 standard & 90% cached discount
    assert reg.estimate_call_cost_usd(
        f"{gm['id']}:gemini-3.8-flash", prompt_tokens=1_000_000, completion_tokens=1_000_000, now_utc=off_peak
    ) == 4.50
    assert reg.estimate_call_cost_usd(
        f"{gm['id']}:gemini-3.7-flash",
        prompt_tokens=1_000_000,
        completion_tokens=0,
        cached_tokens=1_000_000,
        now_utc=off_peak,
    ) == 0.075
    assert reg.estimate_call_cost_usd(
        f"{gm['id']}:gemini-3.8-flash", prompt_tokens=1_000_000, completion_tokens=1_000_000, now_utc=y2027
    ) == 9.00

    # MiniMax & Xiaomi MiMo (mimo-v2.6-pro must not hit generic "pro" fallback)
    assert reg.estimate_call_cost_usd(
        f"{mm['id']}:MiniMax-M4", prompt_tokens=1_000_000, completion_tokens=1_000_000, now_utc=off_peak
    ) == 3.90
    assert reg.estimate_call_cost_usd(
        f"{mm['id']}:MiniMax-M3.1-Flash", prompt_tokens=1_000_000, completion_tokens=1_000_000, now_utc=off_peak
    ) == 0.75
    assert reg.estimate_call_cost_usd(
        f"{xm['id']}:mimo-v2.6-pro", prompt_tokens=1_000_000, completion_tokens=1_000_000, now_utc=off_peak
    ) == 1.305

    # OpenRouter paid vs :free
    assert reg.estimate_call_cost_usd(
        f"{orr['id']}:openai/gpt-4o", prompt_tokens=1_000_000, completion_tokens=1_000_000, now_utc=off_peak
    ) == 12.50
    assert reg.estimate_call_cost_usd(
        f"{orr['id']}:google/gemma-4-31b-it:free", prompt_tokens=1_000_000, completion_tokens=1_000_000, now_utc=off_peak
    ) == 0.0


def test_quota_tracker_records_cached_discount_into_project_store(tmp_path: Path, monkeypatch):
    reg = ProviderRegistry(registry_path=tmp_path / "ai_providers.json")
    gm = reg.upsert_provider(name="Gemini Paga", preset="gemini", api_key="AIza-paid", is_paid=True)

    work_dir = tmp_path / "work"
    store = ProjectStore(work_dir)
    tracker = ModelQuotaTracker(state_path=tmp_path / "usage.json")
    monkeypatch.setattr(pr_mod, "provider_registry", reg)

    tok, ctx = begin_project_usage_tracking(project_id=None, work_dir=work_dir)
    try:
        tracker.record_success(
            f"{gm['id']}:gemini-3.8-flash",
            prompt_tokens=100_000,
            completion_tokens=10_000,
            cached_tokens=80_000,
        )
        tracker.record_success("ollama:qwen3.5:9b", prompt_tokens=2000, completion_tokens=500)
        (work_dir / "job_test").mkdir(parents=True, exist_ok=True)
        proj = store.attach_job("job_test")
        bind_and_flush_project_usage(ctx, proj["project_id"], work_dir)
    finally:
        end_project_usage_tracking(tok)

    projs = store.list_projects()
    assert len(projs) == 1
    assert projs[0]["ai_tokens_total"] == 112_500
    assert projs[0]["ai_calls"] == 2
    expected_cost = reg.estimate_call_cost_usd(
        f"{gm['id']}:gemini-3.8-flash",
        prompt_tokens=100_000,
        completion_tokens=10_000,
        cached_tokens=80_000,
    )
    assert projs[0]["ai_cost_usd"] == expected_cost

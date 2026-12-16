from __future__ import annotations

from pathlib import Path

from src.ai.provider_registry import ProviderRegistry
from src.services.cad_update_advisor import (
    _build_compiler_context_excerpt,
    list_compiler_updater_models,
)


def test_sensenova_69_in_rank_evaluator_options_and_candidates(tmp_path: Path):
    reg = ProviderRegistry(registry_path=tmp_path / "ai_providers.json")
    reg.upsert_provider(name="SenseNova", preset="sensenova", api_key="sn-test-key", is_paid=False)

    with reg._lock:
        opts = reg._get_rank_evaluator_options_unlocked()
    values = [o["value"] for o in opts]
    assert "sensenova:sensenova-6.9-flash" in values

    cands = reg._pick_evaluator_candidates("sensenova:sensenova-6.9-flash", [], [])
    assert cands[0] == ("sensenova:sensenova-6.9-flash", "sensenova", "sensenova-6.9-flash")

    auto_cands = reg._pick_evaluator_candidates("", [], [])
    sn_cands = [c for c in auto_cands if c[1] == "sensenova"]
    assert sn_cands and sn_cands[0][2] == "sensenova-6.9-flash"


def test_list_compiler_updater_models_context_and_costs(tmp_path: Path):
    reg = ProviderRegistry(registry_path=tmp_path / "ai_providers.json")
    reg.upsert_provider(name="SenseNova", preset="sensenova", api_key="sn-key", is_paid=False)
    reg.upsert_provider(name="Google Gemini", preset="gemini", api_key="gm-free-key", is_paid=False)
    reg.upsert_provider(name="DeepSeek Paga", preset="deepseek", api_key="ds-paid-key", is_paid=True)
    reg.upsert_provider(
        name="Xiaomi MiMo",
        preset="custom",
        base_url="https://token-plan-sgp.xiaomimimo.com/v1",
        api_key="xm-paid-key",
        is_paid=True,
    )
    reg.upsert_provider(name="MiniMax Paga", preset="minimax", api_key="mm-paid-key", is_paid=True)

    models = list_compiler_updater_models(registry=reg)
    by_id = {m["id"]: m for m in models}

    assert "sensenova:sensenova-6.9-flash" in by_id
    sn = by_id["sensenova:sensenova-6.9-flash"]
    assert sn["is_free"] is True
    assert sn["estimated_cost_usd"] == 0.0
    assert sn["context_window"] >= 1_000_000
    assert "Gratis" in sn["option_label"]
    assert "1M ctx" in sn["option_label"]

    mimo_items = [m for m in models if m["id"].endswith(":mimo-v2.6-pro")]
    assert len(mimo_items) == 1
    assert mimo_items[0]["is_free"] is False
    assert 0.005 < mimo_items[0]["estimated_cost_usd"] < 0.05
    assert "USD" in mimo_items[0]["option_label"]

    ds_items = [m for m in models if m["id"].endswith(":deepseek-v4-pro")]
    assert len(ds_items) == 1
    assert ds_items[0]["estimated_cost_usd"] > 0.0


def test_build_compiler_context_excerpt_preserves_full_file_on_large_context():
    sample = "\n".join(f"line_{i} = {i}" for i in range(900))
    assert _build_compiler_context_excerpt(sample, context_window=1_000_000) == sample
    assert _build_compiler_context_excerpt(sample, context_window=128_000) == sample
    sliced = _build_compiler_context_excerpt(sample, context_window=32_000)
    assert len(sliced) < len(sample)
    assert "..." in sliced

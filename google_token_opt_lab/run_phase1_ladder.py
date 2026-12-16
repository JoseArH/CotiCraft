"""Phase 1: Google Model Ladder (3.5-flash-lite -> 4-neon) on Stage 1 + SolidCraft compilation."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from google_bench_runner import (  # noqa: E402
    BudgetExceededError,
    load_ledger,
    run_experiment,
)

ALL_THREE = ["amarikka", "rosa", "feismo"]
COMPLEX_TWO = ["amarikka", "feismo"]

LADDER: List[Dict[str, Any]] = [
    {"tag": "g35_lite", "model": "gemini-3.5-flash-lite", "thinking": None, "budget": 1024, "pieces": ALL_THREE},
    {"tag": "g35_med", "model": "gemini-3.5-flash", "thinking": "MEDIUM", "budget": None, "pieces": ALL_THREE},
    {"tag": "g36_med", "model": "gemini-3.6-flash", "thinking": "MEDIUM", "budget": None, "pieces": ALL_THREE},
    {"tag": "g37_med", "model": "gemini-3.7-flash", "thinking": "MEDIUM", "budget": None, "pieces": ALL_THREE},
    {"tag": "g38_low", "model": "gemini-3.8-flash", "thinking": "LOW", "budget": None, "pieces": ALL_THREE},
    {"tag": "g38_med", "model": "gemini-3.8-flash", "thinking": "MEDIUM", "budget": None, "pieces": ALL_THREE},
    {"tag": "g4h_low", "model": "gemini-4-hydrogen", "thinking": "LOW", "budget": None, "pieces": ALL_THREE},
    {"tag": "g4h_med", "model": "gemini-4-hydrogen", "thinking": "MEDIUM", "budget": None, "pieces": ALL_THREE},
    {"tag": "g4h_high", "model": "gemini-4-hydrogen", "thinking": "HIGH", "budget": None, "pieces": COMPLEX_TWO},
    {"tag": "g4n_low", "model": "gemini-4-neon", "thinking": "LOW", "budget": None, "pieces": COMPLEX_TWO},
    {"tag": "g4n_med", "model": "gemini-4-neon", "thinking": "MEDIUM", "budget": None, "pieces": COMPLEX_TWO},
]


def main() -> None:
    summaries: List[Dict[str, Any]] = []
    budget_stopped = False

    for entry in LADDER:
        for piece in entry["pieces"]:
            run_id = f"p1_{entry['tag']}_{piece}"
            try:
                res = run_experiment(
                    run_id=run_id,
                    piece_name=piece,
                    stage1_model=entry["model"],
                    stage1_thinking=entry["thinking"],
                    stage1_thinking_budget=entry["budget"],
                    view_mode="5views_1400",
                    audit_model=None,
                    resume=True,
                    budget_limit_usd=2.00,
                )
                summaries.append(res)
                t = res["totals"]
                s1 = res.get("stage1") or {}
                print(
                    f"{run_id:24s} | status={res['status']:9s} | ok={str(res['final_compile_success']):5s} | "
                    f"score={res['final_score']:5.1f} | bbox={res['final_bbox_mm']} | "
                    f"in={t['prompt_tokens']:5d} out={t['billed_out_tokens']:5d} (th={t['thoughts_tokens']:5d}) | "
                    f"{t['elapsed_s']:5.1f}s | ${t['cost_usd']:.5f} | eff={s1.get('effective_thinking_cfg')}"
                )
            except BudgetExceededError as be:
                print(f"BUDGET GUARDRAIL TRIGGERED at {run_id}: {be}")
                budget_stopped = True
                break
        if budget_stopped:
            break

    out_path = LAB_DIR / "phase1_summary.json"
    out_path.write_text(json.dumps({
        "budget_stopped": budget_stopped,
        "ledger_total_usd": load_ledger().get("total_cost_usd", 0.0),
        "runs": summaries,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {out_path} | Total ledger USD: ${load_ledger().get('total_cost_usd', 0.0):.6f}")


if __name__ == "__main__":
    main()

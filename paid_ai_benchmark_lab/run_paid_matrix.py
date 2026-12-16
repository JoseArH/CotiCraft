"""Step 3: Run 3 Companies x 3 Pieces benchmark matrix (DeepSeek, MiniMax, Xiaomi MiMo)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from paid_bench_runner import run_paid_v4  # noqa: E402

# (company_slug, s1_model, s1_thinking, s3_model, s3_thinking, fallback_s1_thinking)
CONFIGS: List[Tuple[str, str, str, str, str, str]] = [
    ("deepseek", "deepseek_api_2:deepseek-flash", "medium", "deepseek_api_2:deepseek-flash", "low", "low"),
    ("minimax", "minimax:MiniMax-M4", "split", "minimax:MiniMax-M4", "split", "default"),
    ("mimo", "xiaomi_mimo:mimo-v2.6-pro", "enabled", "xiaomi_mimo:mimo-v2.6-pro", "disabled", "disabled"),
]

PIECES = ["amarikka", "rosa", "feismo"]


def main() -> None:
    results: List[Dict[str, Any]] = []
    out_path = LAB_DIR / "paid_matrix_summary.json"

    for comp_slug, s1_mod, s1_th, s3_mod, s3_th, fb_th in CONFIGS:
        for piece in PIECES:
            run_id = f"{comp_slug}_{piece}"
            print(f"\n=== Running {run_id} ({s1_mod} [{s1_th}] -> audit {s3_mod} [{s3_th}]) ===", flush=True)
            res = run_paid_v4(
                run_id=run_id,
                piece_name=piece,
                stage1_model=s1_mod,
                stage1_thinking=s1_th,
                stage3_model=s3_mod,
                stage3_thinking=s3_th,
                timeout_s=180.0,
            )
            rub = res.get("rubric") or {}
            tot = res.get("totals") or {}
            print(
                f"  -> s1_ok={res.get('stage1_ok')} ({res.get('stage1_elapsed_s')}s), "
                f"compile={res.get('compile_ok_final')}, bbox={res.get('size_mm_final')}, "
                f"score={rub.get('total')}, tok={tot.get('total_tokens')}, cost=${tot.get('cost_usd')}, "
                f"fail={res.get('failure_mode')}",
                flush=True,
            )
            results.append(res)
            out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

            # Targeted retry with lower thinking level if Stage 1 hit timeout or reasoning_only_no_json
            fm = str(res.get("failure_mode") or "")
            if not res.get("stage1_ok") and ("timeout" in fm or "reasoning_only" in fm):
                retry_id = f"{comp_slug}_{piece}_retry_{fb_th}"
                print(f"  -> Retrying {retry_id} with stage1_thinking={fb_th}...", flush=True)
                res2 = run_paid_v4(
                    run_id=retry_id,
                    piece_name=piece,
                    stage1_model=s1_mod,
                    stage1_thinking=fb_th,
                    stage3_model=s3_mod,
                    stage3_thinking=s3_th,
                    timeout_s=180.0,
                )
                rub2 = res2.get("rubric") or {}
                tot2 = res2.get("totals") or {}
                print(
                    f"  -> RETRY s1_ok={res2.get('stage1_ok')} ({res2.get('stage1_elapsed_s')}s), "
                    f"compile={res2.get('compile_ok_final')}, bbox={res2.get('size_mm_final')}, "
                    f"score={rub2.get('total')}, tok={tot2.get('total_tokens')}, cost=${tot2.get('cost_usd')}, "
                    f"fail={res2.get('failure_mode')}",
                    flush=True,
                )
                results.append(res2)
                out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()

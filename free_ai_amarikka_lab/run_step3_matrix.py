"""Step 3: Run single-model v4_direct matrix on amarikka.jpg for all working free vision models (>200 RPD)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from bench_runner import run_v4_direct  # noqa: E402

# (run_id, model_id, stage1_thinking, stage3_thinking, max_images_s1, max_images_s3)
MATRIX: List[tuple[str, str, str, str, Optional[int], Optional[int]]] = [
    ("s3_sensenova_68_flash_med", "sensenova:sensenova-6.8-flash", "medium", "low", 3, 3),
    ("s3_sensenova_68_flash_low", "sensenova:sensenova-6.8-flash", "low", "low", 3, 3),
    ("s3_sensenova_68_lite_med", "sensenova:sensenova-6.8-flash-lite", "medium", "low", 3, 3),
    ("s3_sensenova_68_lite_low", "sensenova:sensenova-6.8-flash-lite", "low", "low", 3, 3),
    ("s3_gemma4_31b_gemini", "gemini:gemma-4-31b-it", "medium", "low", 5, 5),
    ("s3_gemma4_26b_gemini", "gemini:gemma-4-26b-a4b-it", "medium", "low", 5, 5),
    ("s3_or_nemotron_super_med", "openrouter:nvidia/nemotron-3.5-super-vl:free", "medium", "low", 5, 5),
    ("s3_or_nemotron_super_low", "openrouter:nvidia/nemotron-3.5-super-vl:free", "low", "low", 5, 5),
    ("s3_or_nemotron_nano_med", "openrouter:nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free", "medium", "low", 5, 5),
    ("s3_or_nemotron_nano_low", "openrouter:nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free", "low", "low", 5, 5),
    ("s3_mistral_ministral14b", "mistral:ministral-14b-latest", "low", "low", 3, 3),
]


def main() -> None:
    results: List[Dict[str, Any]] = []
    for idx, (run_id, model_id, t1, t3, mi1, mi3) in enumerate(MATRIX):
        print(f"\n[{idx+1}/{len(MATRIX)}] Running {run_id} ({model_id}, t1={t1}, t3={t3})...", flush=True)
        res = run_v4_direct(
            run_id=run_id,
            stage1_model=model_id,
            stage1_thinking=t1,
            stage3_model=model_id,
            stage3_thinking=t3,
            max_images_stage1=mi1,
            max_images_stage3=mi3,
            timeout_s=160.0,
        )
        # If Mistral hit 429 due to token limit with 3 images, retry once with 1 full image after 65s
        if (
            model_id.startswith("mistral:")
            and not res.get("stage1_ok")
            and "quota" in str(res.get("failure_mode") or "")
        ):
            print(f"  -> Retrying {run_id} with max_images=1 after 65s Mistral TPM cooldown...", flush=True)
            time.sleep(65.0)
            res = run_v4_direct(
                run_id=run_id,
                stage1_model=model_id,
                stage1_thinking=t1,
                stage3_model=model_id,
                stage3_thinking=t3,
                max_images_stage1=1,
                max_images_stage3=2,
                timeout_s=160.0,
            )

        rubric = res.get("rubric") or {}
        print(
            f"  -> s1_ok={res.get('stage1_ok')} ({res.get('stage1_elapsed_s')}s), "
            f"compile_ok={res.get('compile_ok_final')}, bbox={res.get('size_mm_final')}, "
            f"score={rubric.get('total')}, fail={res.get('failure_mode')}",
            flush=True,
        )
        results.append(res)
        (LAB_DIR / "step3_summary.json").write_text(
            json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    print(f"\nStep 3 complete. Saved {LAB_DIR / 'step3_summary.json'}", flush=True)


if __name__ == "__main__":
    main()

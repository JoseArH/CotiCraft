"""Step 4: Run decoupled & hybrid free-AI combinations on amarikka.jpg."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from bench_runner import run_hybrid_decoupled, run_v4_direct  # noqa: E402


def main() -> None:
    results: List[Dict[str, Any]] = []

    def _save() -> None:
        (LAB_DIR / "step4_summary.json").write_text(
            json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    def _log(res: Dict[str, Any]) -> None:
        rub = res.get("rubric") or {}
        print(
            f"  -> s1a={res.get('stage1a_ok', res.get('stage1_ok'))} ({res.get('stage1a_elapsed_s', res.get('stage1_elapsed_s'))}s), "
            f"s1b={res.get('stage1b_ok', '-')} ({res.get('stage1b_elapsed_s', '-')}s), "
            f"compile={res.get('compile_ok_final')}, bbox={res.get('size_mm_final')}, "
            f"score={rub.get('total')}, fail={res.get('failure_mode')}",
            flush=True,
        )

    # 1. Gemma 4 31B Vision -> Codestral JSON -> Gemma 4 26B Audit
    print("\n[1/7] s4_gemma4_31b_to_codestral...", flush=True)
    r1 = run_hybrid_decoupled(
        run_id="s4_gemma4_31b_to_codestral",
        vision_reader_model="gemini:gemma-4-31b-it",
        vision_thinking="medium",
        structurer_model="mistral:codestral-latest",
        structurer_thinking="low",
        critic_model="gemini:gemma-4-26b-a4b-it",
        critic_thinking="low",
        structurer_with_image=False,
        max_images_vision=1,
        max_images_stage3=2,
        lean_sheet_prompt=True,
        timeout_s=240.0,
    )
    _log(r1)
    results.append(r1)
    _save()

    time.sleep(36.0)

    # 2. Nemotron 3.5 Super VL Vision -> Codestral JSON -> Nemotron Super (none) Audit
    print("\n[2/7] s4_nemotron_super_to_codestral...", flush=True)
    r2 = run_hybrid_decoupled(
        run_id="s4_nemotron_super_to_codestral",
        vision_reader_model="openrouter:nvidia/nemotron-3.5-super-vl:free",
        vision_thinking="low",
        structurer_model="mistral:codestral-latest",
        structurer_thinking="low",
        critic_model="openrouter:nvidia/nemotron-3.5-super-vl:free",
        critic_thinking="none",
        structurer_with_image=False,
        max_images_vision=1,
        max_images_stage3=2,
        lean_sheet_prompt=True,
        timeout_s=240.0,
    )
    _log(r2)
    results.append(r2)
    _save()

    time.sleep(36.0)

    # 3. SenseNova 6.8 Flash Vision -> Codestral JSON -> SenseNova Flash Audit
    print("\n[3/7] s4_sensenova_flash_to_codestral...", flush=True)
    r3 = run_hybrid_decoupled(
        run_id="s4_sensenova_flash_to_codestral",
        vision_reader_model="sensenova:sensenova-6.8-flash",
        vision_thinking="low",
        structurer_model="mistral:codestral-latest",
        structurer_thinking="low",
        critic_model="sensenova:sensenova-6.8-flash",
        critic_thinking="low",
        structurer_with_image=False,
        max_images_vision=1,
        max_images_stage3=2,
        lean_sheet_prompt=True,
        timeout_s=240.0,
    )
    _log(r3)
    results.append(r3)
    _save()

    time.sleep(36.0)

    # 4. Ministral 14B Vision -> Codestral JSON -> Ministral 14B Audit
    print("\n[4/7] s4_ministral14b_to_codestral...", flush=True)
    r4 = run_hybrid_decoupled(
        run_id="s4_ministral14b_to_codestral",
        vision_reader_model="mistral:ministral-14b-latest",
        vision_thinking="low",
        structurer_model="mistral:codestral-latest",
        structurer_thinking="low",
        critic_model="mistral:ministral-14b-latest",
        critic_thinking="low",
        structurer_with_image=False,
        max_images_vision=1,
        max_images_stage3=2,
        lean_sheet_prompt=True,
        timeout_s=240.0,
    )
    _log(r4)
    results.append(r4)
    _save()

    # 5. Nemotron 3.5 Super VL direct 1-image with reasoning=none + lean prompt
    print("\n[5/7] s4_nemotron_super_direct_1img_none...", flush=True)
    r5 = run_v4_direct(
        run_id="s4_nemotron_super_direct_1img_none",
        stage1_model="openrouter:nvidia/nemotron-3.5-super-vl:free",
        stage1_thinking="none",
        stage3_model="openrouter:nvidia/nemotron-3.5-super-vl:free",
        stage3_thinking="none",
        max_images_stage1=1,
        max_images_stage3=2,
        timeout_s=180.0,
        lean_sheet_prompt=True,
    )
    _log(r5)
    results.append(r5)
    _save()

    # 6. Gemma 4 26B Vision -> Gemma 4 31B Structurer (0 images) -> Gemma 4 26B Audit
    print("\n[6/7] s4_gemma4_26b_to_gemma4_31b...", flush=True)
    r6 = run_hybrid_decoupled(
        run_id="s4_gemma4_26b_to_gemma4_31b",
        vision_reader_model="gemini:gemma-4-26b-a4b-it",
        vision_thinking="medium",
        structurer_model="gemini:gemma-4-31b-it",
        structurer_thinking="medium",
        critic_model="gemini:gemma-4-26b-a4b-it",
        critic_thinking="low",
        structurer_with_image=False,
        max_images_vision=1,
        max_images_stage3=2,
        lean_sheet_prompt=True,
        timeout_s=240.0,
    )
    _log(r6)
    results.append(r6)
    _save()

    # 7. Pick highest-scoring Vision reader from 1-4 & run 2-pass cross-audit with Gemma 4 31B
    compiled = [r for r in results if r.get("compile_ok_final")]
    best = max(compiled, key=lambda r: float((r.get("rubric") or {}).get("total") or 0.0), default=None)
    if best and best.get("mode") == "hybrid_decoupled":
        print(f"\n[7/7] s4_best_two_pass_audit (based on {best['run_id']})...", flush=True)
        if str(best.get("structurer_model", "")).startswith("mistral:"):
            time.sleep(36.0)
        r7 = run_hybrid_decoupled(
            run_id="s4_best_two_pass_audit",
            vision_reader_model=best["vision_reader_model"],
            vision_thinking=best["vision_thinking"],
            structurer_model=best["structurer_model"],
            structurer_thinking=best["structurer_thinking"],
            critic_model="gemini:gemma-4-31b-it",
            critic_thinking="medium",
            structurer_with_image=False,
            max_images_vision=1,
            max_images_stage3=2,
            extra_audit_passes=1,
            lean_sheet_prompt=True,
            timeout_s=180.0,
        )
    else:
        print("\n[7/7] s4_best_two_pass_audit (fallback: Gemma 4 31B -> Codestral -> Gemma 4 31B 2-pass)...", flush=True)
        time.sleep(36.0)
        r7 = run_hybrid_decoupled(
            run_id="s4_best_two_pass_audit",
            vision_reader_model="gemini:gemma-4-31b-it",
            vision_thinking="medium",
            structurer_model="mistral:codestral-latest",
            structurer_thinking="low",
            critic_model="gemini:gemma-4-31b-it",
            critic_thinking="medium",
            structurer_with_image=False,
            max_images_vision=2,
            max_images_stage3=2,
            extra_audit_passes=1,
            lean_sheet_prompt=True,
            timeout_s=180.0,
        )
    _log(r7)
    results.append(r7)
    _save()

    print(f"\nStep 4 complete. Saved {LAB_DIR / 'step4_summary.json'}", flush=True)


if __name__ == "__main__":
    main()

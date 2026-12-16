"""Prints exact verified summary tables for Phase 0, Phase 1, Phase 2, and Cost Ledger."""
from __future__ import annotations

import json
from pathlib import Path

LAB = Path(__file__).resolve().parent
p0 = json.loads((LAB / "probe_results.json").read_text(encoding="utf-8"))
p1 = json.loads((LAB / "phase1_summary.json").read_text(encoding="utf-8"))
p2 = json.loads((LAB / "phase2_summary.json").read_text(encoding="utf-8"))
ledger = json.loads((LAB / "cost_ledger.json").read_text(encoding="utf-8"))

print("=== LEDGER ===")
print(f"Entries: {len(ledger['entries'])} | Total USD: ${ledger['total_cost_usd']:.6f}")
by_phase = {"probe": 0.0, "p1": 0.0, "p2a": 0.0, "p2b": 0.0}
for e in ledger["entries"]:
    tag = e["tag"]
    if tag.startswith("probe:"):
        by_phase["probe"] += e["cost_usd"]
    elif tag.startswith("p1_"):
        by_phase["p1"] += e["cost_usd"]
    elif tag.startswith("p2b_"):
        by_phase["p2b"] += e["cost_usd"]
    else:
        by_phase["p2a"] += e["cost_usd"]
for k, v in by_phase.items():
    print(f"  {k}: ${v:.6f}")

print("\n=== PHASE 1 ALL RUNS ===")
for r in p1["runs"]:
    t = r["totals"]
    s2 = r.get("stage2_compile") or {}
    warns = s2.get("warnings") or []
    flange_warns = [w for w in warns if "flange" in w.lower() or "fall" in w.lower()]
    s1 = r.get("stage1") or {}
    print(
        f"{r['run_id']:24s} | {r['status']:9s} | ok={str(r['final_compile_success']):5s} | "
        f"sc={r['final_score']:5.1f} | faces={str(s2.get('faces')):3s} | bbox={r['final_bbox_mm']} | "
        f"flange_warns={len(flange_warns)} | in={t['prompt_tokens']:5d} cand={t['candidates_tokens']:4d} "
        f"th={t['thoughts_tokens']:5d} bill={t['billed_out_tokens']:5d} tot={t['total_tokens']:5d} | "
        f"t={t['elapsed_s']:5.1f}s | ${t['cost_usd']:.6f} | err={str(r.get('error'))[:60]}"
    )

print("\n=== PHASE 2A ALL RUNS ===")
for r in p2["block_2a_runs"]:
    t = r["totals"]
    s2 = r.get("stage2_compile") or {}
    warns = s2.get("warnings") or []
    flange_warns = [w for w in warns if "flange" in w.lower() or "fall" in w.lower()]
    print(
        f"{r['run_id']:30s} | {r['status']:9s} | ok={str(r['final_compile_success']):5s} | "
        f"sc={r['final_score']:5.1f} | faces={str(s2.get('faces')):3s} | bbox={r['final_bbox_mm']} | "
        f"flange_warns={len(flange_warns)} | in={t['prompt_tokens']:5d} cand={t['candidates_tokens']:4d} "
        f"th={t['thoughts_tokens']:5d} bill={t['billed_out_tokens']:5d} tot={t['total_tokens']:5d} | "
        f"t={t['elapsed_s']:5.1f}s | ${t['cost_usd']:.6f} | warns={flange_warns}"
    )

print("\n=== PHASE 2B ALL RUNS ===")
for r in p2["block_2b_runs"]:
    s3 = r["stage3"]
    print(
        f"{r['audit_run_id']:34s} | base={r['base_score']:5.1f} -> final={r['final_score']:5.1f} "
        f"(d={r['score_delta']:+4.1f}) | appr={str(r['approved']):5s} recomp={str(r['recompiled']):5s} rb={str(r['rollback']):5s} | "
        f"s3_in={s3['prompt_tokens']:5d} s3_cand={s3['candidates_tokens']:4d} s3_th={s3['thoughts_tokens']:3d} "
        f"s3_tot={s3['total_tokens']:5d} | s3_t={s3['elapsed_s']:4.1f}s | s3=${s3['cost_usd']:.6f} | "
        f"comb_tok={r['combined_total_tokens']:5d} comb=${r['combined_cost_usd']:.6f}"
    )

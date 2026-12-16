"""Phase 2 (Surgical): Input view reduction (2A) + Stage 3 Hybrid Audit (2B)."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from google_bench_runner import (  # noqa: E402
    PIECES,
    RUNS_DIR,
    BudgetExceededError,
    _encode_png,
    call_gemini_structured,
    load_ledger,
    prepare_inputs,
    run_experiment,
    score_piece,
)
from src.agents.cad_pipeline_v4 import (  # noqa: E402
    VisualAuditV4Response,
    _build_semantic_system_prompt,
)
from src.compiler.semantic_cad_compiler import (  # noqa: E402
    SemanticCadSpec,
    compile_semantic_to_solidcraft,
)

BUDGET_LIMIT_USD = 2.50

BLOCK_2A: List[Dict[str, Any]] = [
    # 3.7-flash MEDIUM: 1view_1400 on 3 pieces + native_pdf on feismo
    {"run_id": "p2_g37_med_1v1400_amarikka", "piece": "amarikka", "model": "gemini-3.7-flash", "thinking": "MEDIUM", "view_mode": "1view_1400"},
    {"run_id": "p2_g37_med_1v1400_rosa", "piece": "rosa", "model": "gemini-3.7-flash", "thinking": "MEDIUM", "view_mode": "1view_1400"},
    {"run_id": "p2_g37_med_1v1400_feismo", "piece": "feismo", "model": "gemini-3.7-flash", "thinking": "MEDIUM", "view_mode": "1view_1400"},
    {"run_id": "p2_g37_med_pdf_feismo", "piece": "feismo", "model": "gemini-3.7-flash", "thinking": "MEDIUM", "view_mode": "native_pdf"},
    # 4-hydrogen LOW: 1view_1400 on 3 pieces + native_pdf on feismo
    {"run_id": "p2_g4h_low_1v1400_amarikka", "piece": "amarikka", "model": "gemini-4-hydrogen", "thinking": "LOW", "view_mode": "1view_1400"},
    {"run_id": "p2_g4h_low_1v1400_rosa", "piece": "rosa", "model": "gemini-4-hydrogen", "thinking": "LOW", "view_mode": "1view_1400"},
    {"run_id": "p2_g4h_low_1v1400_feismo", "piece": "feismo", "model": "gemini-4-hydrogen", "thinking": "LOW", "view_mode": "1view_1400"},
    {"run_id": "p2_g4h_low_pdf_feismo", "piece": "feismo", "model": "gemini-4-hydrogen", "thinking": "LOW", "view_mode": "native_pdf"},
    # 3.8-flash LOW: 1view_1400 on 3 pieces
    {"run_id": "p2_g38_low_1v1400_amarikka", "piece": "amarikka", "model": "gemini-3.8-flash", "thinking": "LOW", "view_mode": "1view_1400"},
    {"run_id": "p2_g38_low_1v1400_rosa", "piece": "rosa", "model": "gemini-3.8-flash", "thinking": "LOW", "view_mode": "1view_1400"},
    {"run_id": "p2_g38_low_1v1400_feismo", "piece": "feismo", "model": "gemini-3.8-flash", "thinking": "LOW", "view_mode": "1view_1400"},
]

BLOCK_2B: List[Dict[str, Any]] = [
    {"base_run_id": "p1_g38_low_rosa", "audit_run_id": "p2b_g38_low_rosa_aud37low_2v", "audit_model": "gemini-3.7-flash", "audit_thinking": "LOW", "audit_views": "2views"},
    {"base_run_id": "p1_g38_low_rosa", "audit_run_id": "p2b_g38_low_rosa_aud37low_6v", "audit_model": "gemini-3.7-flash", "audit_thinking": "LOW", "audit_views": "6views"},
    {"base_run_id": "p1_g38_low_feismo", "audit_run_id": "p2b_g38_low_feismo_aud37low_2v", "audit_model": "gemini-3.7-flash", "audit_thinking": "LOW", "audit_views": "2views"},
    {"base_run_id": "p1_g37_med_feismo", "audit_run_id": "p2b_g37_med_feismo_aud37low_2v", "audit_model": "gemini-3.7-flash", "audit_thinking": "LOW", "audit_views": "2views"},
    {"base_run_id": "p1_g4h_low_feismo", "audit_run_id": "p2b_g4h_low_feismo_aud37low_2v", "audit_model": "gemini-3.7-flash", "audit_thinking": "LOW", "audit_views": "2views"},
]


def run_stage3_only(
    base_run_id: str,
    audit_run_id: str,
    audit_model: str,
    audit_thinking: str,
    audit_views: str,
    budget_limit_usd: float = BUDGET_LIMIT_USD,
) -> Dict[str, Any]:
    run_dir = RUNS_DIR / audit_run_id
    summary_path = run_dir / "summary.json"
    if summary_path.exists():
        try:
            existing = json.loads(summary_path.read_text(encoding="utf-8"))
            if existing.get("status") == "completed":
                return existing
        except Exception:
            pass

    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    base_dir = RUNS_DIR / base_run_id
    base_summary = json.loads((base_dir / "summary.json").read_text(encoding="utf-8"))
    spec = SemanticCadSpec.model_validate_json((base_dir / "stage1_spec.json").read_text(encoding="utf-8"))
    piece_name = base_summary["piece"]
    input_file = PIECES[piece_name]
    s1_comp = base_summary["stage2_compile"]
    base_collage = Path(s1_comp["collage_path"])
    base_score = float(base_summary["final_score"])
    base_cost = float(base_summary["totals"]["cost_usd"])
    base_tokens = int(base_summary["totals"]["total_tokens"])
    base_faces = int(s1_comp.get("faces") or 0)
    base_success = bool(s1_comp.get("success"))

    col_bytes = _encode_png(Image.open(base_collage), max_side=1200)
    if audit_views == "2views":
        full_view = prepare_inputs(input_file, run_dir, view_mode="1view_1400")[0]
        audit_imgs = [full_view, (col_bytes, "image/png")]
        view_desc = "Compara el plano original (1ª imagen: plano completo) contra el collage 2×2 de renders 3D de SolidCraft (2ª imagen)."
    else:
        views5 = prepare_inputs(input_file, run_dir, view_mode="5views_1400")
        audit_imgs = [views5[0], (col_bytes, "image/png"), *views5[1:]]
        view_desc = "Compara el plano original (1ª imagen: plano completo; 3ª+ imágenes: cuadrantes zoom del plano original) contra el collage 2×2 de renders 3D de SolidCraft (2ª imagen)."

    audit_prompt = (
        f"{view_desc}\n"
        f"ESPECIFICACIÓN ACTUAL:\n{spec.model_dump_json(indent=2)}\n\n"
        f"MEDIDAS SOLIDCRAFT:\n{json.dumps({'batch_ok': base_success, 'size_mm': s1_comp.get('size_mm'), 'faces': base_faces, 'warnings': s1_comp.get('warnings'), 'failed': s1_comp.get('failed')}, ensure_ascii=False)}\n\n"
        "Verifica fidelidad geométrica real: extremos abiertos vs cerrados, sentidos de pliegue, cantidad/tipo/posición de taladros, colisos, hexágonos, trapecios, chaflanes y redondeos.\n"
        "Devuelve `approved: false` SOLO si detectas una discrepancia geométrica clara y confirmada respecto al plano.\n"
        "Si el modelo coincide correctamente, responde `approved: true` y `updated_spec: null`.\n"
        "Si falta o sobra algún rasgo comprobado, responde `approved: false`, lista las discrepancias y entrega el `updated_spec` corregido completo."
    )

    system_prompt = _build_semantic_system_prompt()
    audit_resp, meta3 = call_gemini_structured(
        model=audit_model,
        prompt=audit_prompt,
        response_model=VisualAuditV4Response,
        system_prompt=system_prompt,
        media_parts=audit_imgs,
        thinking_level=audit_thinking,
        ledger_tag=f"{audit_run_id}:stage3",
        budget_limit_usd=budget_limit_usd,
    )
    (run_dir / "stage3_audit.json").write_text(audit_resp.model_dump_json(indent=2), encoding="utf-8")

    recompiled = False
    rollback = False
    final_score = base_score
    final_bbox = s1_comp.get("size_mm")
    final_collage = str(base_collage)
    final_success = base_success
    score_after = s1_comp["score"]

    if not audit_resp.approved and audit_resp.updated_spec is not None:
        stage3_cad = run_dir / "stage3_cad"
        stage3_cad.mkdir(parents=True, exist_ok=True)
        comp2 = compile_semantic_to_solidcraft(audit_resp.updated_spec, stage3_cad, f"{audit_run_id}_s3")
        if comp2.success and (not base_success or comp2.faces >= max(6, int(base_faces * 0.6))):
            recompiled = True
            score_after = score_piece(piece_name, audit_resp.updated_spec, comp2)
            final_score = float(score_after["total"])
            final_bbox = comp2.size_mm
            final_collage = comp2.collage_path or final_collage
            final_success = comp2.success
        else:
            rollback = True

    out = {
        "audit_run_id": audit_run_id,
        "base_run_id": base_run_id,
        "piece": piece_name,
        "base_model": base_summary["stage1_model"],
        "base_thinking": base_summary["stage1_thinking"],
        "audit_model": audit_model,
        "audit_thinking": audit_thinking,
        "audit_views": audit_views,
        "status": "completed",
        "base_score": base_score,
        "final_score": final_score,
        "score_delta": round(final_score - base_score, 1),
        "final_compile_success": final_success,
        "final_bbox_mm": final_bbox,
        "final_collage_path": final_collage,
        "approved": audit_resp.approved,
        "discrepancies": audit_resp.discrepancies,
        "recompiled": recompiled,
        "rollback": rollback,
        "score_after": score_after,
        "stage3": {k: v for k, v in meta3.items() if k != "raw_text"},
        "combined_total_tokens": base_tokens + int(meta3["total_tokens"]),
        "combined_cost_usd": round(base_cost + float(meta3["cost_usd"]), 6),
    }
    summary_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def main() -> None:
    runs_2a: List[Dict[str, Any]] = []
    runs_2b: List[Dict[str, Any]] = []
    budget_stopped = False

    print("=== BLOCK 2B: Hybrid Stage 3 Audit (reusing Phase 1 Stage 1) ===", flush=True)
    for item in BLOCK_2B:
        try:
            res = run_stage3_only(budget_limit_usd=BUDGET_LIMIT_USD, **item)
            runs_2b.append(res)
            s3 = res["stage3"]
            print(
                f"{res['audit_run_id']:34s} | base={res['base_score']:5.1f} -> final={res['final_score']:5.1f} "
                f"(delta={res['score_delta']:+4.1f}) | appr={str(res['approved']):5s} recomp={str(res['recompiled']):5s} | "
                f"s3_in={s3['prompt_tokens']:5d} s3_out={s3['billed_out_tokens']:4d} | "
                f"comb=${res['combined_cost_usd']:.5f} (s3=${s3['cost_usd']:.5f})",
                flush=True,
            )
        except BudgetExceededError as be:
            print(f"BUDGET GUARDRAIL TRIGGERED in 2B ({item['audit_run_id']}): {be}", flush=True)
            budget_stopped = True
            break

    if not budget_stopped:
        print("=== BLOCK 2A: Reduced Views & Native PDF (Stage 1) ===", flush=True)
        for item in BLOCK_2A:
            try:
                res = run_experiment(
                    run_id=item["run_id"],
                    piece_name=item["piece"],
                    stage1_model=item["model"],
                    stage1_thinking=item["thinking"],
                    view_mode=item["view_mode"],
                    audit_model=None,
                    resume=True,
                    budget_limit_usd=BUDGET_LIMIT_USD,
                )
                runs_2a.append(res)
                t = res["totals"]
                print(
                    f"{item['run_id']:30s} | ok={str(res['final_compile_success']):5s} | "
                    f"score={res['final_score']:5.1f} | bbox={res['final_bbox_mm']} | "
                    f"in={t['prompt_tokens']:5d} out={t['billed_out_tokens']:5d} (th={t['thoughts_tokens']:4d}) | "
                    f"{t['elapsed_s']:5.1f}s | ${t['cost_usd']:.5f}",
                    flush=True,
                )
            except BudgetExceededError as be:
                print(f"BUDGET GUARDRAIL TRIGGERED in 2A ({item['run_id']}): {be}", flush=True)
                budget_stopped = True
                break

    out_path = LAB_DIR / "phase2_summary.json"
    out_path.write_text(json.dumps({
        "budget_stopped": budget_stopped,
        "ledger_total_usd": load_ledger().get("total_cost_usd", 0.0),
        "block_2a_runs": runs_2a,
        "block_2b_runs": runs_2b,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {out_path} | Total ledger USD: ${load_ledger().get('total_cost_usd', 0.0):.6f}", flush=True)


if __name__ == "__main__":
    main()

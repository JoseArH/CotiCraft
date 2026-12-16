"""Isolated Google Paid-AI Token Optimization Benchmark Harness.

Replicates CadPipelineV4Agent's workflow in an isolated lab (`google_token_opt_lab/`)
without modifying any files in `src/`, `config/`, `work/`, or `logs/`.

Features:
- Calls Google Gemini REST API directly with `gemini_paid` key from `config/ai_providers.json`
- Records detailed usageMetadata (`prompt_tokens`, `candidates_tokens`, `thoughts_tokens`,
  `billed_out_tokens`, `total_tokens`, `cost_usd`, `effective_thinking_cfg`)
- Tracks cumulative USD spend in `cost_ledger.json` with a hard guardrail (default $2.50)
- Supports multiple input view modes (`5views_1400`, `1view_1400`, `1view_1024`, `5views_900`, `native_pdf`)
- Supports optional Stage 3 Visual Audit (`audit_views="6views"` or `"2views"`)
- Reuses exact 100-point geometric rubrics from `paid_ai_benchmark_lab`
"""
from __future__ import annotations

import base64
import json
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Type, TypeVar

from PIL import Image, ImageOps
from pydantic import BaseModel, ValidationError

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agents.cad_pipeline_v4 import (  # noqa: E402
    CadPipelineV4Agent,
    VisualAuditV4Response,
    _build_semantic_system_prompt,
)
from src.ai.gemini_provider import GeminiNativeProvider  # noqa: E402
from src.compiler.semantic_cad_compiler import (  # noqa: E402
    SemanticCadSpec,
    SemanticCompileResult,
    compile_semantic_to_solidcraft,
)

LAB_DIR = Path(__file__).resolve().parent
CONFIG_PATH = REPO_ROOT / "config" / "ai_providers.json"
SAMPLES_DIR = REPO_ROOT / "archivos de prueba (no son para generar plantillas constructivas)"
RUNS_DIR = LAB_DIR / "runs"
LEDGER_PATH = LAB_DIR / "cost_ledger.json"

DEFAULT_COST_LIMIT_USD = 2.50

PIECES: Dict[str, Path] = {
    "amarikka": SAMPLES_DIR / "amarikka.jpg",
    "rosa": SAMPLES_DIR / "rosa.jpg",
    "feismo": SAMPLES_DIR / "feismo.com-planp-chapa-metalica-pr_92e8d7208e8cb23649bd4c60eb483f1a.pdf",
}

# Reference rates from config/ai_providers.json: (input_usd_per_1M, output_usd_per_1M)
PRICING_USD_PER_M: Dict[str, Tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.5-flash": (1.50, 9.00),
    "gemini-3.6-flash": (0.75, 3.75),
    "gemini-3.7-flash": (0.75, 3.75),
    "gemini-3.8-flash": (0.825, 4.125),
    "gemini-4-hydrogen": (1.50, 7.50),
    "gemini-4-neon": (3.00, 15.00),
}

T = TypeVar("T", bound=BaseModel)


class BudgetExceededError(RuntimeError):
    """Raised when cumulative lab spend reaches the safety ceiling."""


def load_gemini_paid_config() -> Dict[str, Any]:
    data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    for p in data.get("providers", []):
        if p.get("id") == "gemini_paid":
            return p
    raise RuntimeError("Provider 'gemini_paid' not found in config/ai_providers.json")


def estimate_cost_usd(model: str, prompt_tokens: int, billed_out_tokens: int) -> float:
    clean = model.replace("models/", "")
    rates = PRICING_USD_PER_M.get(clean)
    if not rates:
        return 0.0
    in_r, out_r = rates
    return round((prompt_tokens * in_r + billed_out_tokens * out_r) / 1_000_000.0, 6)


def load_ledger() -> Dict[str, Any]:
    if LEDGER_PATH.exists():
        try:
            return json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"total_cost_usd": 0.0, "entries": []}


def record_ledger_cost(tag: str, model: str, cost_usd: float, usage: Dict[str, int]) -> float:
    ledger = load_ledger()
    ledger["entries"].append({
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "tag": tag,
        "model": model,
        "cost_usd": round(cost_usd, 6),
        "usage": usage,
    })
    total = round(sum(float(e.get("cost_usd", 0.0)) for e in ledger["entries"]), 6)
    ledger["total_cost_usd"] = total
    LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
    LEDGER_PATH.write_text(json.dumps(ledger, indent=2, ensure_ascii=False), encoding="utf-8")
    return total


def check_budget(limit_usd: float = DEFAULT_COST_LIMIT_USD) -> float:
    total = float(load_ledger().get("total_cost_usd", 0.0))
    if total >= limit_usd:
        raise BudgetExceededError(f"Cumulative spend ${total:.4f} reached limit ${limit_usd:.2f}")
    return total


def _encode_png(im: Image.Image, max_side: int) -> bytes:
    return CadPipelineV4Agent._encode_png_bytes(im, max_side=max_side)


def prepare_inputs(
    input_file: Path,
    work_dir: Path,
    view_mode: str = "5views_1400",
) -> List[Tuple[bytes, str]]:
    """Prepares visual/PDF parts according to view_mode."""
    work_dir.mkdir(parents=True, exist_ok=True)
    is_pdf = input_file.suffix.lower() == ".pdf"

    if view_mode == "native_pdf" and is_pdf:
        return [(input_file.read_bytes(), "application/pdf")]

    if is_pdf:
        import pymupdf
        doc = pymupdf.open(str(input_file))
        pix = doc[0].get_pixmap(dpi=200)
        tmp_png = work_dir / "page_1_v4.png"
        pix.save(str(tmp_png))
        doc.close()
        img_path = tmp_png
    else:
        img_path = input_file

    with Image.open(img_path) as raw:
        im = ImageOps.exif_transpose(raw).convert("RGB")
        if view_mode in ("1view_1400", "native_pdf"):
            return [(_encode_png(im, max_side=1400), "image/png")]
        if view_mode == "1view_1024":
            return [(_encode_png(im, max_side=1024), "image/png")]
        if view_mode in ("5views_1400", "5views_900"):
            max_side = 1400 if view_mode == "5views_1400" else 900
            w, h = im.size
            mx, my = int(w * 0.56), int(h * 0.56)
            nx, ny = int(w * 0.44), int(h * 0.44)
            crops = [
                im,
                im.crop((0, 0, mx, my)),
                im.crop((nx, 0, w, my)),
                im.crop((0, ny, mx, h)),
                im.crop((nx, ny, w, h)),
            ]
            return [(_encode_png(c, max_side=max_side), "image/png") for c in crops]
        raise ValueError(f"Unsupported view_mode: {view_mode}")


def extract_json_object(raw_text: str) -> str:
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("Empty response text")
    fences = re.findall(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
    for blk in reversed(fences):
        cand = blk.strip()
        if cand.startswith("{") and cand.endswith("}"):
            try:
                json.loads(cand)
                return cand
            except Exception:
                pass
    first_b = text.find("{")
    last_b = text.rfind("}")
    if first_b != -1 and last_b > first_b:
        return text[first_b : last_b + 1]
    raise ValueError(f"No JSON object found: {text[:240]}")


def call_gemini_structured(
    model: str,
    prompt: str,
    response_model: Type[T],
    system_prompt: str,
    media_parts: List[Tuple[bytes, str]],
    thinking_level: Optional[str] = "MEDIUM",
    thinking_budget: Optional[int] = None,
    max_output_tokens: Optional[int] = None,
    timeout_s: Optional[float] = None,
    temperature: float = 0.1,
    ledger_tag: str = "call",
    budget_limit_usd: float = DEFAULT_COST_LIMIT_USD,
) -> Tuple[T, Dict[str, Any]]:
    check_budget(budget_limit_usd)
    pcfg = load_gemini_paid_config()
    api_key = (pcfg.get("api_key") or "").strip()
    if not api_key:
        raise RuntimeError("gemini_paid api_key is empty")

    clean_model = model.replace("models/", "").replace("google/", "")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{clean_model}:generateContent?key={api_key}"

    lvl_up = str(thinking_level or "").strip().upper()
    if max_output_tokens is None:
        max_output_tokens = 16384 if lvl_up == "HIGH" else 12288
    if timeout_s is None:
        timeout_s = 220.0 if lvl_up == "HIGH" else (160.0 if lvl_up == "MEDIUM" else 110.0)

    resp_schema = GeminiNativeProvider._gemini_response_schema(response_model)
    compact_schema = GeminiNativeProvider._compact_json_schema(response_model)

    gen_cfg: Dict[str, Any] = {
        "temperature": temperature,
        "maxOutputTokens": max_output_tokens,
        "responseMimeType": "application/json",
    }
    if resp_schema:
        gen_cfg["responseSchema"] = resp_schema

    if thinking_budget is not None:
        gen_cfg["thinkingConfig"] = {"thinkingBudget": int(thinking_budget)}
    elif "flash-lite" in clean_model.lower():
        gen_cfg["thinkingConfig"] = {"thinkingBudget": 1024}
    elif lvl_up in ("MINIMAL", "LOW", "MEDIUM", "HIGH"):
        gen_cfg["thinkingConfig"] = {"thinkingLevel": lvl_up}

    parts: List[Dict[str, Any]] = []
    for data_bytes, mime in media_parts:
        parts.append({
            "inlineData": {
                "mimeType": mime,
                "data": base64.b64encode(data_bytes).decode("ascii"),
            }
        })
    prompt_with_schema = (
        f"{prompt}\n\n"
        f"ESQUEMA JSON ESTRICTO:\n{compact_schema}"
        if not resp_schema
        else prompt
    )
    parts.append({"text": prompt_with_schema})

    payload: Dict[str, Any] = {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": gen_cfg,
    }
    if system_prompt:
        payload["systemInstruction"] = {"parts": [{"text": system_prompt}]}

    t0 = time.perf_counter()
    used_schema = bool(resp_schema)
    last_err: Optional[Exception] = None
    raw_data: Optional[Dict[str, Any]] = None

    for attempt in range(4):
        body_bytes = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body_bytes,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw_data = json.loads(resp.read().decode("utf-8"))
                break
        except urllib.error.HTTPError as e:
            err_body = ""
            try:
                err_body = e.read().decode("utf-8", errors="replace")
            except Exception:
                pass
            low_eb = err_body.lower()
            if (
                e.code == 400
                and "thinkingConfig" in payload.get("generationConfig", {})
                and any(k in low_eb for k in ("thinking", "thinkingconfig", "thinkingbudget", "thinkinglevel"))
            ):
                cur_tc = payload["generationConfig"].get("thinkingConfig") or {}
                if "thinkingLevel" in cur_tc:
                    budget_map = {"MINIMAL": 0, "LOW": 1024, "MEDIUM": 4096, "HIGH": 8192}
                    payload["generationConfig"]["thinkingConfig"] = {
                        "thinkingBudget": budget_map.get(cur_tc["thinkingLevel"], 2048)
                    }
                else:
                    payload["generationConfig"].pop("thinkingConfig", None)
                continue
            if (
                e.code == 400
                and "responseSchema" in payload.get("generationConfig", {})
                and any(k in low_eb for k in ("schema", "responseschema"))
            ):
                payload["generationConfig"].pop("responseSchema", None)
                used_schema = False
                if compact_schema not in parts[-1]["text"]:
                    parts[-1]["text"] = f"{prompt}\n\nESQUEMA JSON ESTRICTO:\n{compact_schema}"
                continue
            if e.code in (429, 500, 502, 503, 504) and attempt < 2:
                time.sleep(2.0 * (attempt + 1))
                continue
            last_err = RuntimeError(f"HTTP {e.code}: {err_body[:320]}")
            break
        except Exception as e:
            if attempt < 1:
                time.sleep(1.5)
                continue
            last_err = e
            break

    elapsed = round(time.perf_counter() - t0, 2)
    if raw_data is None:
        raise last_err or RuntimeError("No response from Gemini")

    usage = raw_data.get("usageMetadata", {}) or {}
    p_tok = int(usage.get("promptTokenCount", 0) or 0)
    cand_tok = int(usage.get("candidatesTokenCount", 0) or 0)
    thoughts_tok = int(usage.get("thoughtsTokenCount", 0) or 0)
    tot_tok = int(usage.get("totalTokenCount", 0) or 0)
    billed_out = (
        max(cand_tok, tot_tok - p_tok)
        if tot_tok >= p_tok and tot_tok > 0
        else (cand_tok + thoughts_tok)
    )
    cost_usd = estimate_cost_usd(clean_model, p_tok, billed_out)
    usage_summary = {
        "prompt_tokens": p_tok,
        "candidates_tokens": cand_tok,
        "thoughts_tokens": thoughts_tok,
        "billed_out_tokens": billed_out,
        "total_tokens": tot_tok or (p_tok + billed_out),
    }
    record_ledger_cost(ledger_tag, clean_model, cost_usd, usage_summary)

    candidates = raw_data.get("candidates", [])
    if not candidates:
        raise RuntimeError(f"No candidates returned (finish={raw_data.get('promptFeedback')})")
    finish_reason = candidates[0].get("finishReason", "")
    content_parts = candidates[0].get("content", {}).get("parts", [])
    texts = [p.get("text", "") for p in content_parts if "text" in p and not p.get("thought")]
    out_text = "\n".join(texts).strip()
    if not out_text:
        raise ValueError(f"Empty output text (finishReason={finish_reason}, thoughts={thoughts_tok})")

    json_str = extract_json_object(out_text)
    parsed = response_model.model_validate_json(json_str)
    meta = {
        "model": clean_model,
        "elapsed_s": elapsed,
        "finish_reason": finish_reason,
        "effective_thinking_cfg": payload["generationConfig"].get("thinkingConfig"),
        "used_response_schema": used_schema,
        "cost_usd": cost_usd,
        "raw_text": out_text,
        **usage_summary,
    }
    return parsed, meta


# ---------------------------------------------------------------------------
# 100-point geometric rubrics per piece (identical to paid_ai_benchmark_lab)
# ---------------------------------------------------------------------------
def score_amarikka(spec: Optional[SemanticCadSpec], comp: Optional[SemanticCompileResult]) -> Dict[str, Any]:
    bd: Dict[str, float] = {
        "compile_success": 0.0,
        "exports_valid": 0.0,
        "thickness_radius": 0.0,
        "bbox_accuracy": 0.0,
        "four_primary_walls": 0.0,
        "tall_wall_chamfers": 0.0,
        "top_inward_tabs": 0.0,
        "wall_holes_phi15": 0.0,
    }
    if comp and comp.success:
        bd["compile_success"] = 20.0
        exp_ok = sum(1 for p in (comp.step_path, comp.stl_path, comp.flat_dxf_path) if p and Path(p).exists())
        bd["exports_valid"] = round(5.0 * (exp_ok / 3.0), 1)
    if not spec:
        return {"total": sum(bd.values()), "breakdown": bd}

    t_ok = abs(float(spec.thickness_mm or 0) - 5.0) <= 0.5
    r_ok = abs(float(spec.bend_radius_mm or 0) - 5.0) <= 0.5
    bd["thickness_radius"] = (5.0 if t_ok else 0.0) + (5.0 if r_ok else 0.0)

    if comp and comp.size_mm and len(comp.size_mm) == 3:
        sx, sy = sorted([float(comp.size_mm[0]), float(comp.size_mm[1])])
        sz_val = float(comp.size_mm[2])
        y_err = min(abs(sx - 600.0), abs(sx - 632.0))
        x_err = min(abs(sy - 780.0), abs(sy - 800.0))
        z_err = abs(sz_val - 350.0)
        pts = 0.0
        pts += 7.0 if x_err <= 25.0 else (3.5 if x_err <= 60.0 else 0.0)
        pts += 6.5 if y_err <= 25.0 else (3.0 if y_err <= 60.0 else 0.0)
        pts += 6.5 if z_err <= 20.0 else (3.0 if z_err <= 50.0 else 0.0)
        bd["bbox_accuracy"] = round(pts, 1)

    flanges = spec.flanges or []
    low_walls = [f for f in flanges if 140.0 <= float(f.height_mm or 0) <= 200.0 and not f.is_hem]
    tall_walls = [f for f in flanges if 310.0 <= float(f.height_mm or 0) <= 385.0 and not f.is_hem]
    bd["four_primary_walls"] = round(min(len(low_walls), 2) * 3.75 + min(len(tall_walls), 2) * 3.75, 1)

    chamf_cnt = sum(
        1 for f in tall_walls for ch in (f.corner_chamfers or []) if 80.0 <= float(ch.value_mm or 0) <= 160.0
    )
    bd["tall_wall_chamfers"] = round(10.0 * min(chamf_cnt, 4) / 4.0, 1)

    inward_tabs = [
        f for f in flanges
        if f.direction_goal == "inward" or (40.0 <= float(f.height_mm or 0) <= 85.0 and len(f.tabs or []) > 0)
    ]
    tab_pts = min(len(inward_tabs), 2) * 2.5
    has_d25 = sum(
        1 for f in inward_tabs for wc in (f.wall_cutouts or [])
        if wc.kind == "circle" and abs(float(wc.diameter_mm or 0) - 25.0) <= 4.0
    )
    has_r40 = sum(
        1 for f in inward_tabs for cf in (f.corner_fillets or [])
        if abs(float(cf.value_mm or 0) - 40.0) <= 10.0
    )
    tab_pts += min(has_d25, 2) * 1.5 + min(has_r40, 4) * 0.5
    bd["top_inward_tabs"] = round(min(10.0, tab_pts), 1)

    phi15_cnt = sum(
        1 for f in flanges for wc in (f.wall_cutouts or [])
        if wc.kind == "circle" and 12.0 <= float(wc.diameter_mm or 0) <= 18.0
    )
    bd["wall_holes_phi15"] = round(10.0 * min(phi15_cnt, 16) / 16.0, 1)
    return {"total": round(sum(bd.values()), 1), "breakdown": bd}


def score_rosa(spec: Optional[SemanticCadSpec], comp: Optional[SemanticCompileResult]) -> Dict[str, Any]:
    bd: Dict[str, float] = {
        "compile_success": 0.0,
        "exports_valid": 0.0,
        "thickness_radius": 0.0,
        "bbox_accuracy": 0.0,
        "trapezoidal_base": 0.0,
        "base_cutouts_hex_hole": 0.0,
        "three_walls_and_features": 0.0,
    }
    if comp and comp.success:
        bd["compile_success"] = 20.0
        exp_ok = sum(1 for p in (comp.step_path, comp.stl_path, comp.flat_dxf_path) if p and Path(p).exists())
        bd["exports_valid"] = round(5.0 * (exp_ok / 3.0), 1)
    if not spec:
        return {"total": sum(bd.values()), "breakdown": bd}

    t_ok = abs(float(spec.thickness_mm or 0) - 1.0) <= 0.3
    r_ok = abs(float(spec.bend_radius_mm or 0) - 2.0) <= 0.5
    bd["thickness_radius"] = (5.0 if t_ok else 0.0) + (5.0 if r_ok else 0.0)

    if comp and comp.size_mm and len(comp.size_mm) == 3:
        sx, sy = sorted([float(comp.size_mm[0]), float(comp.size_mm[1])])
        sz_val = float(comp.size_mm[2])
        pts = 0.0
        pts += 7.0 if abs(sx - 40.0) <= 3.0 else (3.5 if abs(sx - 40.0) <= 8.0 else 0.0)
        pts += 6.5 if abs(sy - 63.0) <= 4.0 else (3.0 if abs(sy - 63.0) <= 10.0 else 0.0)
        pts += 6.5 if abs(sz_val - 20.0) <= 3.0 else (3.0 if abs(sz_val - 20.0) <= 6.0 else 0.0)
        bd["bbox_accuracy"] = round(pts, 1)

    poly_len = len(spec.base_polygon_xy or [])
    r5_cnt = sum(1 for cf in (spec.base_corner_fillets or []) if abs(float(cf.radius_mm or 0) - 5.0) <= 1.5)
    bd["trapezoidal_base"] = round((7.0 if poly_len >= 5 else (3.0 if poly_len == 4 else 0.0)) + min(r5_cnt, 2) * 1.5, 1)

    has_hex = any(c.kind == "polygon" and 12.0 <= float(c.across_flats_mm or 0) <= 20.0 for c in (spec.base_cutouts or []))
    has_d8 = any(c.kind == "circle" and 6.5 <= float(c.diameter_mm or 0) <= 9.5 for c in (spec.base_cutouts or []))
    bd["base_cutouts_hex_hole"] = (7.5 if has_hex else 0.0) + (7.5 if has_d8 else 0.0)

    flanges = spec.flanges or []
    side_15 = [f for f in flanges if 12.0 <= float(f.height_mm or 0) <= 17.5]
    rear_20 = [f for f in flanges if 18.0 <= float(f.height_mm or 0) <= 23.0]
    w_pts = min(len(side_15), 2) * 4.0 + min(len(rear_20), 1) * 5.0
    chamf_5 = sum(1 for f in side_15 for ch in (f.corner_chamfers or []) if 3.5 <= float(ch.value_mm or 0) <= 7.0)
    phi5 = sum(1 for f in side_15 for wc in (f.wall_cutouts or []) if wc.kind == "circle" and 4.0 <= float(wc.diameter_mm or 0) <= 6.5)
    rear_slot = sum(1 for f in rear_20 for wc in (f.wall_cutouts or []) if wc.kind == "slot")
    rear_r8 = sum(1 for f in rear_20 for cf in (f.corner_fillets or []) if 6.0 <= float(cf.value_mm or 0) <= 10.0)
    w_pts += min(chamf_5, 2) * 1.5 + min(phi5, 4) * 1.0 + min(rear_slot, 1) * 3.0 + min(rear_r8, 2) * 1.0
    bd["three_walls_and_features"] = round(min(20.0, w_pts), 1)
    return {"total": round(sum(bd.values()), 1), "breakdown": bd}


def score_feismo(spec: Optional[SemanticCadSpec], comp: Optional[SemanticCompileResult]) -> Dict[str, Any]:
    bd: Dict[str, float] = {
        "compile_success": 0.0,
        "exports_valid": 0.0,
        "thickness_radius": 0.0,
        "bbox_accuracy": 0.0,
        "three_primary_walls": 0.0,
        "front_bevel_chamfer": 0.0,
        "outward_flange_tabs_holes": 0.0,
    }
    if comp and comp.success:
        bd["compile_success"] = 20.0
        exp_ok = sum(1 for p in (comp.step_path, comp.stl_path, comp.flat_dxf_path) if p and Path(p).exists())
        bd["exports_valid"] = round(5.0 * (exp_ok / 3.0), 1)
    if not spec:
        return {"total": sum(bd.values()), "breakdown": bd}

    t_ok = abs(float(spec.thickness_mm or 0) - 2.0) <= 0.5
    r_ok = abs(float(spec.bend_radius_mm or 0) - 2.0) <= 0.5
    bd["thickness_radius"] = (5.0 if t_ok else 0.0) + (5.0 if r_ok else 0.0)

    if comp and comp.size_mm and len(comp.size_mm) == 3:
        sx, sy = sorted([float(comp.size_mm[0]), float(comp.size_mm[1])])
        sz_val = float(comp.size_mm[2])
        pts = 0.0
        pts += 7.0 if abs(sx - 60.0) <= 4.0 else (3.5 if abs(sx - 60.0) <= 10.0 else 0.0)
        pts += 6.5 if abs(sy - 78.0) <= 5.0 else (3.0 if abs(sy - 78.0) <= 12.0 else 0.0)
        pts += 6.5 if abs(sz_val - 20.0) <= 3.0 else (3.0 if abs(sz_val - 20.0) <= 6.0 else 0.0)
        bd["bbox_accuracy"] = round(pts, 1)

    flanges = spec.flanges or []
    walls_20 = [f for f in flanges if 16.0 <= float(f.height_mm or 0) <= 24.0 and f.direction_goal == "up"]
    bd["three_primary_walls"] = round(15.0 * min(len(walls_20), 3) / 3.0, 1)

    has_bevel = sum(1 for f in walls_20 for _ in (f.corner_chamfers or []))
    bd["front_bevel_chamfer"] = round(10.0 * min(has_bevel, 2) / 2.0, 1)

    outward = [f for f in flanges if f.direction_goal == "outward" or len(f.tabs or []) > 0]
    tabs_cnt = sum(len(f.tabs or []) for f in outward)
    phi4_tab = sum(
        1 for f in outward for t in (f.tabs or [])
        if t.hole_diameter_mm and 3.0 <= float(t.hole_diameter_mm) <= 5.5
    )
    phi4_wc = sum(
        1 for f in outward for wc in (f.wall_cutouts or [])
        if wc.kind == "circle" and 3.0 <= float(wc.diameter_mm or 0) <= 5.5
    )
    o_pts = min(len(outward), 2) * 4.0 + min(tabs_cnt, 6) * 1.0 + min(phi4_tab + phi4_wc, 6) * 1.0
    bd["outward_flange_tabs_holes"] = round(min(20.0, o_pts), 1)
    return {"total": round(sum(bd.values()), 1), "breakdown": bd}


def score_piece(piece_name: str, spec: Optional[SemanticCadSpec], comp: Optional[SemanticCompileResult]) -> Dict[str, Any]:
    if piece_name == "amarikka":
        return score_amarikka(spec, comp)
    if piece_name == "rosa":
        return score_rosa(spec, comp)
    if piece_name == "feismo":
        return score_feismo(spec, comp)
    raise ValueError(f"Unknown piece: {piece_name}")


def run_experiment(
    run_id: str,
    piece_name: str,
    stage1_model: str,
    stage1_thinking: Optional[str] = "MEDIUM",
    stage1_thinking_budget: Optional[int] = None,
    view_mode: str = "5views_1400",
    audit_model: Optional[str] = None,
    audit_thinking: Optional[str] = "LOW",
    audit_thinking_budget: Optional[int] = None,
    audit_views: str = "6views",
    resume: bool = True,
    budget_limit_usd: float = DEFAULT_COST_LIMIT_USD,
) -> Dict[str, Any]:
    run_dir = RUNS_DIR / run_id
    summary_path = run_dir / "summary.json"
    if resume and summary_path.exists():
        try:
            existing = json.loads(summary_path.read_text(encoding="utf-8"))
            if existing.get("status") == "completed":
                return existing
        except Exception:
            pass

    if run_dir.exists():
        shutil.rmtree(run_dir)
    stage1_cad = run_dir / "stage1_cad"
    stage1_cad.mkdir(parents=True, exist_ok=True)

    input_file = PIECES[piece_name]
    system_prompt = _build_semantic_system_prompt()
    media_parts = prepare_inputs(input_file, run_dir, view_mode=view_mode)

    prompt_read = (
        f"Analiza este plano técnico ('{input_file.name}') y extrae la especificación composable JSON exacta (`SemanticCadSpec`) sin usar plantillas.\n"
        "ESPECIFICACIONES DEL USUARIO: (ninguna)\n"
        "Revisa las notas primero (unidades, espesor T, radio R). Describe el polígono 2D real `base_polygon_xy`, recortes `base_cutouts`, "
        "`base_corner_fillets`, pliegues individuales en `flanges` con `edge_hints_xyz`, `direction_goal`, `corner_chamfers`, `corner_fillets` y `wall_cutouts` en coordenadas 3D globales."
    )

    result: Dict[str, Any] = {
        "run_id": run_id,
        "piece": piece_name,
        "input_file": str(input_file),
        "view_mode": view_mode,
        "stage1_model": stage1_model,
        "stage1_thinking": stage1_thinking,
        "stage1_thinking_budget": stage1_thinking_budget,
        "audit_model": audit_model,
        "audit_thinking": audit_thinking if audit_model else None,
        "audit_views": audit_views if audit_model else None,
        "status": "running",
        "error": None,
        "stage1": None,
        "stage2_compile": None,
        "stage3_audit": None,
        "final_score": 0.0,
        "final_compile_success": False,
        "final_bbox_mm": None,
        "final_collage_path": None,
        "totals": {
            "elapsed_s": 0.0,
            "prompt_tokens": 0,
            "candidates_tokens": 0,
            "thoughts_tokens": 0,
            "billed_out_tokens": 0,
            "total_tokens": 0,
            "cost_usd": 0.0,
        },
    }

    spec: Optional[SemanticCadSpec] = None
    comp: Optional[SemanticCompileResult] = None

    try:
        spec, meta1 = call_gemini_structured(
            model=stage1_model,
            prompt=prompt_read,
            response_model=SemanticCadSpec,
            system_prompt=system_prompt,
            media_parts=media_parts,
            thinking_level=stage1_thinking,
            thinking_budget=stage1_thinking_budget,
            ledger_tag=f"{run_id}:stage1",
            budget_limit_usd=budget_limit_usd,
        )
        (run_dir / "stage1_spec.json").write_text(spec.model_dump_json(indent=2), encoding="utf-8")
        result["stage1"] = {k: v for k, v in meta1.items() if k != "raw_text"}

        comp = compile_semantic_to_solidcraft(spec, stage1_cad, f"{run_id}_s1")
        s1_score = score_piece(piece_name, spec, comp)
        result["stage2_compile"] = {
            "success": comp.success,
            "size_mm": comp.size_mm,
            "faces": comp.faces,
            "collage_path": comp.collage_path,
            "failed": comp.failed,
            "warnings": comp.warnings,
            "score": s1_score,
        }
        result["final_score"] = s1_score["total"]
        result["final_compile_success"] = comp.success
        result["final_bbox_mm"] = comp.size_mm
        result["final_collage_path"] = comp.collage_path

        if audit_model and comp.collage_path and Path(comp.collage_path).exists():
            col_bytes = _encode_png(Image.open(comp.collage_path), max_side=1200)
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
                f"MEDIDAS SOLIDCRAFT:\n{json.dumps({'batch_ok': comp.success, 'sheet_metal': comp.sheet_metal, 'size_mm': comp.size_mm, 'faces': comp.faces, 'warnings': comp.warnings, 'failed': comp.failed}, ensure_ascii=False)}\n\n"
                "Verifica fidelidad geométrica real: extremos abiertos vs cerrados, sentidos de pliegue, cantidad/tipo/posición de taladros, colisos, hexágonos, trapecios, chaflanes y redondeos.\n"
                "Devuelve `approved: false` SOLO si detectas una discrepancia geométrica clara y confirmada respecto al plano.\n"
                "Si el modelo coincide correctamente, responde `approved: true` y `updated_spec: null`.\n"
                "Si falta o sobra algún rasgo comprobado, responde `approved: false`, lista las discrepancias y entrega el `updated_spec` corregido completo."
            )
            audit_resp, meta3 = call_gemini_structured(
                model=audit_model,
                prompt=audit_prompt,
                response_model=VisualAuditV4Response,
                system_prompt=system_prompt,
                media_parts=audit_imgs,
                thinking_level=audit_thinking,
                thinking_budget=audit_thinking_budget,
                ledger_tag=f"{run_id}:stage3",
                budget_limit_usd=budget_limit_usd,
            )
            (run_dir / "stage3_audit.json").write_text(audit_resp.model_dump_json(indent=2), encoding="utf-8")

            recompiled = False
            rollback = False
            s3_score = s1_score
            if not audit_resp.approved and audit_resp.updated_spec is not None:
                stage3_cad = run_dir / "stage3_cad"
                stage3_cad.mkdir(parents=True, exist_ok=True)
                comp2 = compile_semantic_to_solidcraft(audit_resp.updated_spec, stage3_cad, f"{run_id}_s3")
                if comp2.success and (not comp.success or comp2.faces >= max(6, int(comp.faces * 0.6))):
                    recompiled = True
                    spec = audit_resp.updated_spec
                    comp = comp2
                    s3_score = score_piece(piece_name, spec, comp)
                    result["final_score"] = s3_score["total"]
                    result["final_compile_success"] = comp.success
                    result["final_bbox_mm"] = comp.size_mm
                    result["final_collage_path"] = comp.collage_path
                else:
                    rollback = True

            result["stage3_audit"] = {
                **{k: v for k, v in meta3.items() if k != "raw_text"},
                "approved": audit_resp.approved,
                "discrepancies": audit_resp.discrepancies,
                "recompiled": recompiled,
                "rollback": rollback,
                "score_after": s3_score,
            }

        result["status"] = "completed"
    except BudgetExceededError:
        result["status"] = "budget_stopped"
        summary_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        raise
    except Exception as exc:
        result["status"] = "failed"
        result["error"] = f"{type(exc).__name__}: {exc}"

    # Aggregate totals
    t = result["totals"]
    for st_key in ("stage1", "stage3_audit"):
        st = result.get(st_key)
        if isinstance(st, dict):
            t["elapsed_s"] = round(t["elapsed_s"] + float(st.get("elapsed_s", 0.0)), 2)
            t["prompt_tokens"] += int(st.get("prompt_tokens", 0))
            t["candidates_tokens"] += int(st.get("candidates_tokens", 0))
            t["thoughts_tokens"] += int(st.get("thoughts_tokens", 0))
            t["billed_out_tokens"] += int(st.get("billed_out_tokens", 0))
            t["total_tokens"] += int(st.get("total_tokens", 0))
            t["cost_usd"] = round(t["cost_usd"] + float(st.get("cost_usd", 0.0)), 6)

    summary_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result

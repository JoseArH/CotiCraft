"""Isolated Paid-AI Benchmark Harness (DeepSeek, MiniMax, Xiaomi MiMo).

Replicates CadPipelineV4Agent's exact 3-stage workflow:
  Stage 1: VLM reading (5 views: full + 4 overlapping quadrants) -> SemanticCadSpec
  Stage 2: Deterministic SolidCraft compilation
  Stage 3: Visual Audit 2x2 (full + collage + 4 quadrants) -> optional recompile w/ rollback

Does NOT modify any existing files in src/, config/, work/, or logs/.
"""
from __future__ import annotations

import base64
import json
import re
import shutil
import sys
import time
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Type, TypeVar

from openai import OpenAI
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
from src.compiler.semantic_cad_compiler import (  # noqa: E402
    SemanticCadSpec,
    SemanticCompileResult,
    compile_semantic_to_solidcraft,
)

LAB_DIR = Path(__file__).resolve().parent
CONFIG_PATH = REPO_ROOT / "config" / "ai_providers.json"
SAMPLES_DIR = REPO_ROOT / "archivos de prueba (no son para generar plantillas constructivas)"
RUNS_DIR = LAB_DIR / "runs"

PIECES: Dict[str, Path] = {
    "amarikka": SAMPLES_DIR / "amarikka.jpg",
    "rosa": SAMPLES_DIR / "rosa.jpg",
    "feismo": SAMPLES_DIR / "feismo.com-planp-chapa-metalica-pr_92e8d7208e8cb23649bd4c60eb483f1a.pdf",
}

# USD per 1M tokens: (input_usd, output_usd)
PRICING_USD_PER_M: Dict[str, Tuple[float, float]] = {
    "deepseek_api_2:deepseek-flash": (0.05, 0.48),  # reference from OpenRouter deepseek-v4.1-flash
    "deepseek_api_2:deepseek-v4-pro": (0.6964, 1.5428),
    "minimax:MiniMax-M4": (0.80, 3.10),
    "minimax:MiniMax-M3.1-Flash": (0.075, 0.30),
    "minimax:MiniMax-M3": (0.30, 1.20),
    "xiaomi_mimo:mimo-v2.6-pro": (0.435, 0.87),
    "xiaomi_mimo:mimo-v2.6-flash": (0.14, 0.28),
}

T = TypeVar("T", bound=BaseModel)


def load_providers() -> Dict[str, Dict[str, Any]]:
    data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    return {p["id"]: p for p in data.get("providers", [])}


def prepare_raster_views(input_file: Path, work_dir: Path, max_side: int = 1400) -> List[Tuple[bytes, str]]:
    """Identical to CadPipelineV4Agent._prepare_raster_views: PDF page 1 at 200 DPI + 5 crops."""
    if input_file.suffix.lower() == ".pdf":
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
        return [(CadPipelineV4Agent._encode_png_bytes(c, max_side=max_side), "image/png") for c in crops]


def compact_json_schema(model_cls: Type[BaseModel]) -> str:
    def _strip(node: Any) -> Any:
        if isinstance(node, dict):
            return {k: _strip(v) for k, v in node.items() if k != "title"}
        if isinstance(node, list):
            return [_strip(x) for x in node]
        return node

    return json.dumps(_strip(model_cls.model_json_schema()), separators=(",", ":"), ensure_ascii=False)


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

    candidates: List[str] = []
    i = 0
    n = len(text)
    while i < n:
        if text[i] == "{":
            depth = 0
            in_str = False
            escape = False
            start = i
            j = i
            while j < n:
                ch = text[j]
                if in_str:
                    if escape:
                        escape = False
                    elif ch == "\\":
                        escape = True
                    elif ch == '"':
                        in_str = False
                else:
                    if ch == '"':
                        in_str = True
                    elif ch == "{":
                        depth += 1
                    elif ch == "}":
                        depth -= 1
                        if depth == 0:
                            snippet = text[start : j + 1]
                            try:
                                parsed = json.loads(snippet)
                                if isinstance(parsed, dict):
                                    candidates.append(snippet)
                            except Exception:
                                pass
                            break
                j += 1
            i = j + 1
        else:
            i += 1

    if candidates:
        return max(candidates, key=len)

    first_b = text.find("{")
    last_b = text.rfind("}")
    if first_b != -1 and last_b > first_b:
        return text[first_b : last_b + 1]
    raise ValueError(f"No JSON object found in response: {text[:300]}")


def classify_error(exc: Exception) -> str:
    msg = str(exc).lower()
    if isinstance(exc, TimeoutError) or "timeout" in msg or "timed out" in msg:
        return "timeout"
    status = getattr(exc, "status_code", None)
    if status in (402, 429) or any(k in msg for k in ("quota", "rate limit", "rate_limited", "insufficient")):
        return "quota_or_balance"
    if any(k in msg for k in ("context", "too many tokens", "maximum context", "too large", "413")):
        return "context_limit"
    if "reasoning-only" in msg:
        return "reasoning_only_no_json"
    if isinstance(exc, ValidationError):
        return "pydantic_error"
    if isinstance(exc, json.JSONDecodeError) or "no json object" in msg:
        return "json_parse_error"
    return f"api_error_{type(exc).__name__}"


def _extract_openai_text(msg: Any) -> Tuple[str, str]:
    content = getattr(msg, "content", None)
    c_txt = ""
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("text"):
                parts.append(str(item["text"]))
            elif isinstance(item, str):
                parts.append(item)
        c_txt = "\n".join(parts)
    elif isinstance(content, str):
        c_txt = content

    r_txt = ""
    for attr in ("reasoning", "reasoning_content", "thinking"):
        val = getattr(msg, attr, None)
        if isinstance(val, str) and val.strip():
            r_txt = val
            break
    if not r_txt and hasattr(msg, "model_dump"):
        try:
            dump = msg.model_dump()
            for attr in ("reasoning", "reasoning_content", "thinking"):
                val = dump.get(attr)
                if isinstance(val, str) and val.strip():
                    r_txt = val
                    break
        except Exception:
            pass
    return c_txt.strip(), r_txt.strip()


def estimate_cost_usd(model_id: str, prompt_tokens: int, completion_tokens: int) -> float:
    rates = PRICING_USD_PER_M.get(model_id)
    if not rates:
        return 0.0
    in_r, out_r = rates
    return round((prompt_tokens * in_r + completion_tokens * out_r) / 1_000_000.0, 6)


def call_paid_structured(
    model_id: str,
    prompt: str,
    response_model: Type[T],
    system_prompt: str,
    images: List[Tuple[bytes, str]],
    thinking_level: str = "medium",
    timeout_s: float = 180.0,
    max_tokens: int = 16384,
    temperature: float = 0.1,
    debug_dir: Optional[Path] = None,
    debug_prefix: str = "stage",
) -> Tuple[T, Dict[str, Any]]:
    pid, model = model_id.split(":", 1)
    providers = load_providers()
    pcfg = providers[pid]
    client = OpenAI(base_url=pcfg["base_url"], api_key=pcfg["api_key"], timeout=timeout_s, max_retries=0)

    schema_str = compact_json_schema(response_model)
    full_prompt = (
        f"{prompt}\n\n"
        f"ESQUEMA JSON OBLIGATORIO (responde ÚNICAMENTE con un objeto JSON válido que cumpla este esquema):\n"
        f"{schema_str}"
    )

    messages: List[Dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    if images:
        user_content: List[Dict[str, Any]] = []
        for img_bytes, mime in images:
            b64 = base64.b64encode(img_bytes).decode("utf-8")
            user_content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
        user_content.append({"type": "text", "text": full_prompt})
        messages.append({"role": "user", "content": user_content})
    else:
        messages.append({"role": "user", "content": full_prompt})

    req_kwargs: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
    }

    t_lvl = thinking_level.strip().lower()
    if pid == "deepseek_api_2":
        if t_lvl in ("none", "minimal", "low"):
            req_kwargs["extra_body"] = {"reasoning_effort": "low"}
        elif t_lvl in ("medium", "high"):
            req_kwargs["extra_body"] = {"reasoning_effort": t_lvl}
    elif pid == "xiaomi_mimo":
        if t_lvl in ("none", "disabled", "minimal"):
            req_kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
        else:
            req_kwargs["extra_body"] = {"thinking": {"type": "enabled"}}
    elif pid == "minimax":
        if t_lvl in ("split", "low", "medium", "high"):
            req_kwargs["extra_body"] = {"reasoning_split": True}

    t0 = time.monotonic()
    resp = None
    for _ in range(3):
        try:
            resp = client.chat.completions.create(**req_kwargs)
            break
        except Exception as exc:
            code = getattr(exc, "status_code", None)
            low = str(exc).lower()
            if "response_format" in req_kwargs and code in (400, 422) and (
                "response_format" in low or "json_object" in low
            ):
                req_kwargs.pop("response_format", None)
                continue
            if "extra_body" in req_kwargs and (
                code == 400 or "reasoning" in low or "thinking" in low or "extra_body" in low or "unrecognized" in low
            ):
                req_kwargs.pop("extra_body", None)
                continue
            raise

    assert resp is not None
    elapsed = round(time.monotonic() - t0, 2)
    msg_obj = resp.choices[0].message
    c_txt, r_txt = _extract_openai_text(msg_obj)

    usage_obj = getattr(resp, "usage", None)
    p_tok = int(getattr(usage_obj, "prompt_tokens", 0) or 0) if usage_obj else 0
    c_tok = int(getattr(usage_obj, "completion_tokens", 0) or 0) if usage_obj else 0
    t_tok = int(getattr(usage_obj, "total_tokens", 0) or (p_tok + c_tok)) if usage_obj else 0
    r_tok = 0
    if usage_obj is not None:
        details = getattr(usage_obj, "completion_tokens_details", None)
        if details is not None:
            r_tok = int(getattr(details, "reasoning_tokens", 0) or 0)

    usage = {
        "prompt_tokens": p_tok,
        "completion_tokens": c_tok,
        "reasoning_tokens": r_tok,
        "total_tokens": t_tok,
        "cost_usd": estimate_cost_usd(model_id, p_tok, c_tok),
    }

    if debug_dir is not None:
        if c_txt:
            (debug_dir / f"{debug_prefix}_raw.txt").write_text(c_txt, encoding="utf-8")
        if r_txt:
            (debug_dir / f"{debug_prefix}_reasoning.txt").write_text(r_txt, encoding="utf-8")

    if not c_txt and r_txt:
        try:
            extract_json_object(r_txt)
            c_txt = r_txt
        except Exception:
            raise ValueError("Reasoning-only output with no JSON object")

    json_str = extract_json_object(c_txt)
    parsed = response_model.model_validate_json(json_str)
    return parsed, {"elapsed_s": elapsed, "usage": usage, "text": c_txt, "reasoning": r_txt}


# ---------------------------------------------------------------------------
# 100-point geometric rubrics per piece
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
        # Target: 40 x 63 x 20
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
        # Target outer: 60 x 78 x 20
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


def run_paid_v4(
    run_id: str,
    piece_name: str,
    stage1_model: str,
    stage1_thinking: str,
    stage3_model: str,
    stage3_thinking: str,
    timeout_s: float = 180.0,
) -> Dict[str, Any]:
    input_file = PIECES[piece_name]
    run_dir = RUNS_DIR / run_id
    if run_dir.exists():
        shutil.rmtree(run_dir)
    cad_dir = run_dir / "cad"
    cad_dir.mkdir(parents=True, exist_ok=True)

    images = prepare_raster_views(input_file, run_dir)
    sys_prompt = _build_semantic_system_prompt()
    prompt_read = (
        f"Analiza este plano técnico ('{input_file.name}') y extrae la especificación composable JSON exacta (`SemanticCadSpec`) sin usar plantillas.\n"
        "ESPECIFICACIONES DEL USUARIO: (ninguna)\n"
        "Revisa las notas primero (unidades, espesor T, radio R). Describe el polígono 2D real `base_polygon_xy`, recortes `base_cutouts`, "
        "`base_corner_fillets`, pliegues individuales en `flanges` con `edge_hints_xyz`, `direction_goal`, `corner_chamfers`, `corner_fillets` y `wall_cutouts` en coordenadas 3D globales."
    )

    summary: Dict[str, Any] = {
        "run_id": run_id,
        "piece": piece_name,
        "input_file": input_file.name,
        "stage1_model": stage1_model,
        "stage1_thinking": stage1_thinking,
        "stage3_model": stage3_model,
        "stage3_thinking": stage3_thinking,
        "stage1_ok": False,
        "compile_ok": False,
        "audit_ok": False,
        "failure_mode": None,
        "totals": {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "reasoning_tokens": 0,
            "total_tokens": 0,
            "cost_usd": 0.0,
            "elapsed_s": 0.0,
        },
    }

    def _add_usage(u: Dict[str, Any], el: float) -> None:
        summary["totals"]["prompt_tokens"] += int(u.get("prompt_tokens", 0))
        summary["totals"]["completion_tokens"] += int(u.get("completion_tokens", 0))
        summary["totals"]["reasoning_tokens"] += int(u.get("reasoning_tokens", 0))
        summary["totals"]["total_tokens"] += int(u.get("total_tokens", 0))
        summary["totals"]["cost_usd"] = round(summary["totals"]["cost_usd"] + float(u.get("cost_usd", 0.0)), 6)
        summary["totals"]["elapsed_s"] = round(summary["totals"]["elapsed_s"] + el, 2)

    # Stage 1
    try:
        spec, r1 = call_paid_structured(
            model_id=stage1_model,
            prompt=prompt_read,
            response_model=SemanticCadSpec,
            system_prompt=sys_prompt,
            images=images,
            thinking_level=stage1_thinking,
            timeout_s=timeout_s,
            debug_dir=run_dir,
            debug_prefix="stage1",
        )
        summary["stage1_ok"] = True
        summary["stage1_elapsed_s"] = r1["elapsed_s"]
        summary["stage1_usage"] = r1["usage"]
        _add_usage(r1["usage"], r1["elapsed_s"])
        (cad_dir / "plan_constructivo_s1.json").write_text(spec.model_dump_json(indent=2), encoding="utf-8")
    except Exception as exc:
        summary["failure_mode"] = f"stage1:{classify_error(exc)}"
        summary["stage1_error"] = f"{type(exc).__name__}: {str(exc)[:600]}"
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        return summary

    # Stage 2
    t_c0 = time.monotonic()
    try:
        comp = compile_semantic_to_solidcraft(spec, cad_dir, run_id)
        c_el = round(time.monotonic() - t_c0, 2)
        summary["compile_elapsed_s"] = c_el
        summary["totals"]["elapsed_s"] = round(summary["totals"]["elapsed_s"] + c_el, 2)
        summary["compile_ok"] = comp.success
        summary["faces_s1"] = comp.faces
        summary["size_mm_s1"] = comp.size_mm
        summary["warnings_s1"] = comp.warnings
    except Exception as exc:
        summary["failure_mode"] = f"stage2_compile:{type(exc).__name__}"
        summary["compile_error"] = str(exc)[:600]
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        return summary

    # Stage 3: Visual Audit 2x2
    if comp.collage_path and Path(comp.collage_path).exists():
        col_bytes = CadPipelineV4Agent._encode_png_bytes(Image.open(comp.collage_path), max_side=1200)
        audit_imgs = [images[0], (col_bytes, "image/png"), *images[1:]]
        audit_prompt = (
            "Compara el plano original (1ª imagen: plano completo; 3ª+ imágenes: cuadrantes zoom del plano original) contra el collage 2×2 de renders 3D de SolidCraft (2ª imagen).\n"
            f"ESPECIFICACIÓN ACTUAL:\n{spec.model_dump_json(indent=2)}\n\n"
            f"MEDIDAS SOLIDCRAFT:\n{json.dumps({'batch_ok': comp.success, 'sheet_metal': comp.sheet_metal, 'size_mm': comp.size_mm, 'faces': comp.faces, 'warnings': comp.warnings, 'failed': comp.failed}, ensure_ascii=False)}\n\n"
            "Verifica fidelidad geométrica real: extremos abiertos vs cerrados, sentidos de pliegue, cantidad/tipo/posición de taladros, colisos, hexágonos, trapecios, chaflanes y redondeos.\n"
            "Devuelve `approved: false` SOLO si detectas una discrepancia geométrica clara y confirmada respecto al plano.\n"
            "Si el modelo coincide correctamente, responde `approved: true` y `updated_spec: null`.\n"
            "Si falta o sobra algún rasgo comprobado, responde `approved: false`, lista las discrepancias y entrega el `updated_spec` corregido completo."
        )
        try:
            audit, r3 = call_paid_structured(
                model_id=stage3_model,
                prompt=audit_prompt,
                response_model=VisualAuditV4Response,
                system_prompt=sys_prompt,
                images=audit_imgs,
                thinking_level=stage3_thinking,
                timeout_s=timeout_s,
                debug_dir=run_dir,
                debug_prefix="stage3",
            )
            summary["audit_ok"] = True
            summary["stage3_elapsed_s"] = r3["elapsed_s"]
            summary["stage3_usage"] = r3["usage"]
            _add_usage(r3["usage"], r3["elapsed_s"])
            summary["audit_approved"] = audit.approved
            summary["audit_discrepancies"] = audit.discrepancies
            summary["audit_has_updated_spec"] = audit.updated_spec is not None
            (run_dir / "audit_pass1.json").write_text(audit.model_dump_json(indent=2), encoding="utf-8")

            if not audit.approved and audit.updated_spec is not None:
                backup_dir = run_dir / ".cad_backup"
                if backup_dir.exists():
                    shutil.rmtree(backup_dir, ignore_errors=True)
                shutil.copytree(cad_dir, backup_dir)
                try:
                    comp2 = compile_semantic_to_solidcraft(audit.updated_spec, cad_dir, run_id)
                    if comp2.success and (not comp.success or comp2.faces >= max(6, int(comp.faces * 0.6))):
                        spec = audit.updated_spec
                        comp = comp2
                        summary["audit_recompile_accepted"] = True
                    else:
                        shutil.rmtree(cad_dir, ignore_errors=True)
                        shutil.copytree(backup_dir, cad_dir)
                        summary["audit_recompile_accepted"] = False
                except Exception as r_exc:
                    shutil.rmtree(cad_dir, ignore_errors=True)
                    shutil.copytree(backup_dir, cad_dir)
                    summary["audit_recompile_accepted"] = False
                    summary["audit_recompile_error"] = str(r_exc)[:300]
                shutil.rmtree(backup_dir, ignore_errors=True)
        except Exception as exc:
            summary["audit_ok"] = False
            summary["audit_error"] = f"{classify_error(exc)}: {str(exc)[:400]}"

    (cad_dir / "plan_constructivo_final.json").write_text(spec.model_dump_json(indent=2), encoding="utf-8")
    summary["compile_ok_final"] = comp.success
    summary["faces_final"] = comp.faces
    summary["size_mm_final"] = comp.size_mm
    summary["collage_path"] = comp.collage_path
    summary["warnings_final"] = comp.warnings
    summary["rubric"] = score_piece(piece_name, spec, comp)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary

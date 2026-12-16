"""Isolated Free-AI Benchmark Harness for amarikka.jpg.

Does NOT modify any existing files in src/, config/, work/, or logs/.
Directly invokes provider endpoints (without touching quota_tracker) and
uses CadPipelineV4's prompts & compile_semantic_to_solidcraft deterministically.
"""
from __future__ import annotations

import base64
import json
import os
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple, Type, TypeVar

from openai import OpenAI
from PIL import Image, ImageOps
from pydantic import BaseModel, Field, ValidationError

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agents.cad_pipeline_v4 import (  # noqa: E402
    _SEMANTIC_SYSTEM_PROMPT,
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
AMARIKKA_IMG = REPO_ROOT / "archivos de prueba (no son para generar plantillas constructivas)" / "amarikka.jpg"
RUNS_DIR = LAB_DIR / "runs"

T = TypeVar("T", bound=BaseModel)


def load_providers() -> Dict[str, Dict[str, Any]]:
    data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    return {p["id"]: p for p in data.get("providers", [])}


def prepare_raster_views(img_path: Path = AMARIKKA_IMG, max_side: int = 1400) -> List[Tuple[bytes, str]]:
    """Same 5-view layout as CadPipelineV4Agent._prepare_raster_views: full + 4 overlapping quadrants."""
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
    """Extract the most likely valid JSON object from raw LLM output (handling markdown fences and thinking prose)."""
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("Empty response text")

    # Try fenced JSON blocks first (last block often has final answer if model thought aloud)
    fences = re.findall(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
    for blk in reversed(fences):
        cand = blk.strip()
        if cand.startswith("{") and cand.endswith("}"):
            try:
                json.loads(cand)
                return cand
            except Exception:
                pass

    # Balanced brace scan; collect all valid top-level JSON dicts and prefer the last valid one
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
        # Prefer the largest valid JSON dict (or last if equal)
        return max(candidates, key=lambda s: len(s))

    # Fallback: first { to last }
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
    if status in (402, 429) or any(k in msg for k in ("quota", "rate limit", "rate_limited", "free_quota_exhausted")):
        return "quota"
    if any(k in msg for k in ("context", "too many tokens", "maximum context", "too large", "payload too large", "413")):
        return "context_limit"
    if "reasoning" in msg and "no json" in msg:
        return "reasoning_only_no_json"
    if isinstance(exc, ValidationError):
        return "pydantic_error"
    if isinstance(exc, json.JSONDecodeError) or "no json object" in msg:
        return "json_parse_error"
    return f"api_error_{type(exc).__name__}"


def _extract_openai_text(msg: Any) -> Tuple[str, str]:
    """Returns (content_text, reasoning_text)."""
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


def call_provider(
    provider_id: str,
    model: str,
    prompt: str,
    system_prompt: str = "",
    images: Optional[List[Tuple[bytes, str]]] = None,
    thinking_level: str = "medium",
    json_schema_cls: Optional[Type[BaseModel]] = None,
    timeout_s: float = 160.0,
    max_tokens: int = 16384,
    temperature: float = 0.1,
) -> Dict[str, Any]:
    """Unified provider call returning raw text, reasoning, usage, and elapsed_s."""
    providers = load_providers()
    pcfg = providers[provider_id]
    base_url = pcfg.get("base_url", "")
    api_key = pcfg.get("api_key", "")
    imgs = images or []

    full_prompt = prompt
    if json_schema_cls is not None:
        schema_str = compact_json_schema(json_schema_cls)
        full_prompt = (
            f"{prompt}\n\n"
            f"ESQUEMA JSON OBLIGATORIO (responde ÚNICAMENTE con un objeto JSON válido, sin texto adicional ni markdown):\n"
            f"{schema_str}"
        )

    t0 = time.monotonic()

    if provider_id == "gemini":
        clean_model = model.replace("models/", "")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{clean_model}:generateContent?key={api_key}"
        parts: List[Dict[str, Any]] = []
        for img_bytes, mime in imgs:
            parts.append({"inlineData": {"mimeType": mime, "data": base64.b64encode(img_bytes).decode("utf-8")}})
        text_payload = f"{system_prompt}\n\n{full_prompt}" if system_prompt else full_prompt
        parts.append({"text": text_payload})
        payload: Dict[str, Any] = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
            },
        }
        if not clean_model.lower().startswith("gemma-") and json_schema_cls is not None:
            payload["generationConfig"]["responseMimeType"] = "application/json"

        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as he:
            body = he.read().decode("utf-8", errors="replace")
            err = RuntimeError(f"HTTP {he.code}: {body[:500]}")
            setattr(err, "status_code", he.code)
            raise err from he

        txt_parts: List[str] = []
        thought_parts: List[str] = []
        cands = raw.get("candidates") or []
        if cands:
            for p in (cands[0].get("content") or {}).get("parts") or []:
                if p.get("thought"):
                    thought_parts.append(str(p.get("text") or ""))
                elif p.get("text"):
                    txt_parts.append(str(p.get("text") or ""))
        usage_meta = raw.get("usageMetadata") or {}
        return {
            "text": "\n".join(txt_parts).strip(),
            "reasoning": "\n".join(thought_parts).strip(),
            "elapsed_s": round(time.monotonic() - t0, 2),
            "usage": {
                "prompt_tokens": usage_meta.get("promptTokenCount", 0),
                "completion_tokens": usage_meta.get("candidatesTokenCount", 0),
                "total_tokens": usage_meta.get("totalTokenCount", 0),
            },
        }

    # OpenAI-compatible (OpenRouter, SenseNova, Mistral)
    client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout_s, max_retries=0)
    messages: List[Dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    if imgs:
        user_content: List[Dict[str, Any]] = []
        for img_bytes, mime in imgs:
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
    }

    t_lvl = thinking_level.strip().lower()
    if provider_id == "openrouter":
        if t_lvl == "none":
            req_kwargs["extra_body"] = {"reasoning": {"enabled": False}}
        else:
            eff = "low" if t_lvl == "minimal" else t_lvl
            if eff in ("low", "medium", "high"):
                req_kwargs["extra_body"] = {"reasoning": {"effort": eff}}
    elif provider_id == "sensenova":
        if t_lvl in ("none", "minimal", "low"):
            req_kwargs["extra_body"] = {"reasoning_effort": "none"}
    elif provider_id == "mistral":
        # Magistral supports prompt_mode='reasoning' optionally, or default
        pass

    if json_schema_cls is not None and provider_id != "sensenova":
        req_kwargs["response_format"] = {"type": "json_object"}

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
                code == 400 or "reasoning" in low or "extra_body" in low or "unrecognized" in low
            ):
                req_kwargs.pop("extra_body", None)
                continue
            raise

    assert resp is not None
    msg_obj = resp.choices[0].message
    c_txt, r_txt = _extract_openai_text(msg_obj)
    usage_obj = getattr(resp, "usage", None)
    usage = {
        "prompt_tokens": int(getattr(usage_obj, "prompt_tokens", 0) or 0) if usage_obj else 0,
        "completion_tokens": int(getattr(usage_obj, "completion_tokens", 0) or 0) if usage_obj else 0,
        "total_tokens": int(getattr(usage_obj, "total_tokens", 0) or 0) if usage_obj else 0,
    }
    if not c_txt and r_txt and json_schema_cls is not None:
        # Check if reasoning itself contains JSON
        try:
            extract_json_object(r_txt)
            c_txt = r_txt
        except Exception:
            err = ValueError("Reasoning-only output with no JSON object")
            setattr(err, "_raw_reasoning", r_txt)
            setattr(err, "_raw_text", c_txt)
            raise err

    return {
        "text": c_txt,
        "reasoning": r_txt,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "usage": usage,
    }


def call_structured(
    model_id: str,
    prompt: str,
    response_model: Type[T],
    system_prompt: str = "",
    images: Optional[List[Tuple[bytes, str]]] = None,
    thinking_level: str = "medium",
    timeout_s: float = 160.0,
    max_images: Optional[int] = None,
    debug_dir: Optional[Path] = None,
    debug_prefix: str = "stage",
) -> Tuple[T, Dict[str, Any]]:
    pid, model = model_id.split(":", 1)
    use_imgs = images
    if images and max_images is not None:
        use_imgs = images[:max_images]
    elif images and pid == "sensenova":
        use_imgs = images[:3]

    try:
        raw_res = call_provider(
            provider_id=pid,
            model=model,
            prompt=prompt,
            system_prompt=system_prompt,
            images=use_imgs,
            thinking_level=thinking_level,
            json_schema_cls=response_model,
            timeout_s=timeout_s,
        )
    except Exception as exc:
        if debug_dir is not None:
            r_fail = getattr(exc, "_raw_reasoning", "")
            t_fail = getattr(exc, "_raw_text", "")
            if r_fail:
                (debug_dir / f"{debug_prefix}_failed_reasoning.txt").write_text(r_fail, encoding="utf-8")
            if t_fail:
                (debug_dir / f"{debug_prefix}_failed_raw.txt").write_text(t_fail, encoding="utf-8")
        raise

    if debug_dir is not None:
        if raw_res.get("text"):
            (debug_dir / f"{debug_prefix}_raw.txt").write_text(raw_res["text"], encoding="utf-8")
        if raw_res.get("reasoning"):
            (debug_dir / f"{debug_prefix}_reasoning.txt").write_text(raw_res["reasoning"], encoding="utf-8")

    json_str = extract_json_object(raw_res["text"])
    parsed = response_model.model_validate_json(json_str)
    return parsed, raw_res


def score_amarikka_result(spec: Optional[SemanticCadSpec], comp: Optional[SemanticCompileResult]) -> Dict[str, Any]:
    """Automated 100-point geometric rubric for amarikka.jpg (louvers NOT penalized)."""
    breakdown: Dict[str, float] = {
        "compile_success": 0.0,
        "exports_valid": 0.0,
        "thickness_radius": 0.0,
        "bbox_accuracy": 0.0,
        "four_primary_walls": 0.0,
        "tall_wall_chamfers": 0.0,
        "top_inward_tabs": 0.0,
        "wall_holes_phi15": 0.0,
    }
    notes: List[str] = []

    if comp and comp.success:
        breakdown["compile_success"] = 20.0
        exp_ok = sum(
            1 for p in (comp.step_path, comp.stl_path, comp.flat_dxf_path) if p and Path(p).exists()
        )
        breakdown["exports_valid"] = round(5.0 * (exp_ok / 3.0), 1)
    elif comp:
        notes.append(f"Compile failed; faces={comp.faces}, warnings={len(comp.warnings)}")

    if not spec:
        return {"total": sum(breakdown.values()), "breakdown": breakdown, "notes": notes}

    # Thickness 5.0mm, Bend radius 5.0mm
    t_ok = abs(float(spec.thickness_mm or 0) - 5.0) <= 0.5
    r_ok = abs(float(spec.bend_radius_mm or 0) - 5.0) <= 0.5
    breakdown["thickness_radius"] = (5.0 if t_ok else 0.0) + (5.0 if r_ok else 0.0)

    # BBox accuracy vs ~780-800 x 600-632 x 350 mm (allow orientation X/Y swap just in case)
    if comp and comp.size_mm and len(comp.size_mm) == 3:
        sx, sy = sorted([float(comp.size_mm[0]), float(comp.size_mm[1])])
        sz_val = float(comp.size_mm[2])
        # Target sorted XY: ~600-632 and ~780-800; Z: ~350
        y_err = min(abs(sx - 600.0), abs(sx - 632.0))
        x_err = min(abs(sy - 780.0), abs(sy - 800.0))
        z_err = abs(sz_val - 350.0)
        pts = 0.0
        pts += 7.0 if x_err <= 25.0 else (3.5 if x_err <= 60.0 else 0.0)
        pts += 6.5 if y_err <= 25.0 else (3.0 if y_err <= 60.0 else 0.0)
        pts += 6.5 if z_err <= 20.0 else (3.0 if z_err <= 50.0 else 0.0)
        breakdown["bbox_accuracy"] = round(pts, 1)
        notes.append(f"BBox={comp.size_mm}")

    # 4 primary walls: 2 around 170mm, 2 around 350mm
    flanges = spec.flanges or []
    low_walls = [f for f in flanges if 140.0 <= float(f.height_mm or 0) <= 200.0 and not f.is_hem]
    tall_walls = [f for f in flanges if 310.0 <= float(f.height_mm or 0) <= 385.0 and not f.is_hem]
    w_pts = min(len(low_walls), 2) * 3.75 + min(len(tall_walls), 2) * 3.75
    breakdown["four_primary_walls"] = round(w_pts, 1)

    # Tall wall top chamfers (~120mm, 4 total across the 2 tall walls)
    chamf_cnt = 0
    for f in tall_walls:
        for ch in (f.corner_chamfers or []):
            if 80.0 <= float(ch.value_mm or 0) <= 160.0:
                chamf_cnt += 1
    breakdown["tall_wall_chamfers"] = round(10.0 * min(chamf_cnt, 4) / 4.0, 1)

    # Top inward tabs (2 tabs around 50-75mm, inward, with Ø25 or R40)
    inward_tabs = [
        f for f in flanges
        if f.direction_goal == "inward" or (40.0 <= float(f.height_mm or 0) <= 85.0 and len(f.tabs or []) > 0)
    ]
    tab_pts = min(len(inward_tabs), 2) * 2.5
    has_d25 = sum(
        1 for f in inward_tabs
        for wc in (f.wall_cutouts or [])
        if wc.kind == "circle" and abs(float(wc.diameter_mm or 0) - 25.0) <= 4.0
    )
    has_r40 = sum(
        1 for f in inward_tabs
        for cf in (f.corner_fillets or [])
        if abs(float(cf.value_mm or 0) - 40.0) <= 10.0
    )
    tab_pts += min(has_d25, 2) * 1.5 + min(has_r40, 4) * 0.5
    breakdown["top_inward_tabs"] = round(min(10.0, tab_pts), 1)

    # Ø15 mounting holes across the 4 main walls (16 total in reference: 4 front + 4 rear + 4 left + 4 right)
    phi15_cnt = sum(
        1 for f in flanges
        for wc in (f.wall_cutouts or [])
        if wc.kind == "circle" and 12.0 <= float(wc.diameter_mm or 0) <= 18.0
    )
    breakdown["wall_holes_phi15"] = round(10.0 * min(phi15_cnt, 16) / 16.0, 1)

    total = round(sum(breakdown.values()), 1)
    return {"total": total, "breakdown": breakdown, "notes": notes}


def run_v4_direct(
    run_id: str,
    stage1_model: str,
    stage1_thinking: str = "medium",
    stage3_model: Optional[str] = None,
    stage3_thinking: str = "low",
    max_images_stage1: Optional[int] = None,
    max_images_stage3: Optional[int] = None,
    extra_audit_passes: int = 0,
    timeout_s: float = 160.0,
    lean_sheet_prompt: bool = False,
) -> Dict[str, Any]:
    run_dir = RUNS_DIR / run_id
    if run_dir.exists():
        shutil.rmtree(run_dir)
    cad_dir = run_dir / "cad"
    cad_dir.mkdir(parents=True, exist_ok=True)

    critic_model = stage3_model or stage1_model
    images = prepare_raster_views(AMARIKKA_IMG)
    sys_prompt = _SEMANTIC_SYSTEM_PROMPT if lean_sheet_prompt else _build_semantic_system_prompt()
    prompt_read = (
        f"Analiza este plano técnico ('{AMARIKKA_IMG.name}') y extrae la especificación composable JSON exacta (`SemanticCadSpec`) sin usar plantillas.\n"
        "ESPECIFICACIONES DEL USUARIO: (ninguna)\n"
        "Revisa las notas primero (unidades, espesor T, radio R). Describe el polígono 2D real `base_polygon_xy`, recortes `base_cutouts`, "
        "`base_corner_fillets`, pliegues individuales en `flanges` con `edge_hints_xyz`, `direction_goal`, `corner_chamfers`, `corner_fillets` y `wall_cutouts` en coordenadas 3D globales."
    )

    summary: Dict[str, Any] = {
        "run_id": run_id,
        "mode": "v4_direct",
        "stage1_model": stage1_model,
        "stage1_thinking": stage1_thinking,
        "stage3_model": critic_model,
        "stage3_thinking": stage3_thinking,
        "stage1_ok": False,
        "compile_ok": False,
        "audit_passes": [],
        "failure_mode": None,
    }

    # Stage 1
    try:
        spec, raw1 = call_structured(
            model_id=stage1_model,
            prompt=prompt_read,
            response_model=SemanticCadSpec,
            system_prompt=sys_prompt,
            images=images,
            thinking_level=stage1_thinking,
            timeout_s=timeout_s,
            max_images=max_images_stage1,
            debug_dir=run_dir,
            debug_prefix="stage1",
        )
        summary["stage1_ok"] = True
        summary["stage1_elapsed_s"] = raw1["elapsed_s"]
        summary["stage1_usage"] = raw1["usage"]
        (run_dir / "stage1_raw.txt").write_text(raw1["text"], encoding="utf-8")
        if raw1.get("reasoning"):
            (run_dir / "stage1_reasoning.txt").write_text(raw1["reasoning"], encoding="utf-8")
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
        summary["compile_elapsed_s"] = round(time.monotonic() - t_c0, 2)
        summary["compile_ok"] = comp.success
        summary["faces_s1"] = comp.faces
        summary["size_mm_s1"] = comp.size_mm
        summary["warnings_s1"] = comp.warnings
    except Exception as exc:
        summary["failure_mode"] = f"stage2_compile:{type(exc).__name__}"
        summary["compile_error"] = str(exc)[:600]
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        return summary

    # Stage 3 (+ optional extra audit passes)
    total_passes = 1 + max(0, int(extra_audit_passes))
    for p_idx in range(total_passes):
        if not (comp.collage_path and Path(comp.collage_path).exists()):
            break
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
        pass_info: Dict[str, Any] = {"pass": p_idx + 1, "model": critic_model, "thinking": stage3_thinking}
        try:
            # Respect Mistral 2 RPM & 40k TPM
            if critic_model.startswith("mistral:"):
                time.sleep(62.0)
            audit, raw_a = call_structured(
                model_id=critic_model,
                prompt=audit_prompt,
                response_model=VisualAuditV4Response,
                system_prompt=sys_prompt,
                images=audit_imgs,
                thinking_level=stage3_thinking,
                timeout_s=timeout_s,
                max_images=max_images_stage3,
            )
            pass_info["ok"] = True
            pass_info["elapsed_s"] = raw_a["elapsed_s"]
            pass_info["approved"] = audit.approved
            pass_info["discrepancies"] = audit.discrepancies
            pass_info["has_updated_spec"] = audit.updated_spec is not None
            (run_dir / f"audit_pass{p_idx+1}.json").write_text(audit.model_dump_json(indent=2), encoding="utf-8")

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
                        pass_info["recompile_accepted"] = True
                    else:
                        shutil.rmtree(cad_dir, ignore_errors=True)
                        shutil.copytree(backup_dir, cad_dir)
                        pass_info["recompile_accepted"] = False
                except Exception as r_exc:
                    shutil.rmtree(cad_dir, ignore_errors=True)
                    shutil.copytree(backup_dir, cad_dir)
                    pass_info["recompile_accepted"] = False
                    pass_info["recompile_error"] = str(r_exc)[:300]
                shutil.rmtree(backup_dir, ignore_errors=True)
        except Exception as exc:
            pass_info["ok"] = False
            pass_info["error"] = f"{classify_error(exc)}: {str(exc)[:300]}"
        summary["audit_passes"].append(pass_info)
        if pass_info.get("approved") is True:
            break

    (cad_dir / "plan_constructivo_final.json").write_text(spec.model_dump_json(indent=2), encoding="utf-8")
    summary["compile_ok_final"] = comp.success
    summary["faces_final"] = comp.faces
    summary["size_mm_final"] = comp.size_mm
    summary["collage_path"] = comp.collage_path
    summary["warnings_final"] = comp.warnings
    summary["rubric"] = score_amarikka_result(spec, comp)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def run_hybrid_decoupled(
    run_id: str,
    vision_reader_model: str,
    vision_thinking: str,
    structurer_model: str,
    structurer_thinking: str,
    critic_model: str,
    critic_thinking: str = "low",
    structurer_with_image: bool = True,
    max_images_vision: Optional[int] = None,
    max_images_stage3: Optional[int] = None,
    extra_audit_passes: int = 0,
    lean_sheet_prompt: bool = True,
    timeout_s: float = 180.0,
) -> Dict[str, Any]:
    """Stage 1a (Vision -> plain engineering text) -> Stage 1b (Reasoner -> SemanticCadSpec) -> SolidCraft -> Audit."""
    run_dir = RUNS_DIR / run_id
    if run_dir.exists():
        shutil.rmtree(run_dir)
    cad_dir = run_dir / "cad"
    cad_dir.mkdir(parents=True, exist_ok=True)

    images = prepare_raster_views(AMARIKKA_IMG)
    sys_prompt = _SEMANTIC_SYSTEM_PROMPT if lean_sheet_prompt else _build_semantic_system_prompt()

    summary: Dict[str, Any] = {
        "run_id": run_id,
        "mode": "hybrid_decoupled",
        "vision_reader_model": vision_reader_model,
        "vision_thinking": vision_thinking,
        "structurer_model": structurer_model,
        "structurer_thinking": structurer_thinking,
        "critic_model": critic_model,
        "critic_thinking": critic_thinking,
        "stage1a_ok": False,
        "stage1b_ok": False,
        "compile_ok": False,
        "audit_passes": [],
        "failure_mode": None,
    }

    # Stage 1a: Plain text engineering extraction
    v_pid, v_mod = vision_reader_model.split(":", 1)
    v_imgs = images[:max_images_vision] if max_images_vision else (images[:3] if v_pid == "sensenova" else images)
    prompt_1a = (
        "Eres un ingeniero mecánico CAD sénior. Analiza este plano de chapa metálica ('amarikka.jpg') con máxima precisión numérica.\n"
        "Escribe un REPORTE TÉCNICO ESTRUCTURADO EN TEXTO PLANO (NO devuelvas JSON todavía) con todos los datos geométricos exactos visibles en TODAS las vistas (TOP VIEW, FRONT VIEW, SIDE VIEW, FLAT PATTERN, BENDING TABLE, DETAIL H, DETAIL J, NOTES, ISOMÉTRICA):\n"
        "1. Notas y tabla de doblado: unidades, espesor de chapa T (mm), radio interno R (mm), ángulos y direcciones de pliegues, aliviaderos (DETAIL J).\n"
        "2. Cara base (Fixed Face) en XY centrada en (0,0): dimensiones exactas ancho X × largo Y (mm) y si las cotas exteriores incluyen el espesor.\n"
        "3. Las 4 paredes primarias que nacen de los 4 bordes de la base:\n"
        "   - Pared Frontal (G) y Trasera (J): altura (mm), sentido, posición (inside/outside), todos los taladros Ø (mm) y sus posiciones exactas respecto a bordes/centro.\n"
        "   - Paredes Laterales Izquierda (K) y Derecha (D): altura total (mm), chaflanes superiores inclinados (dimensiones en X/Y/Z), taladros superiores Ø (mm) y sus posiciones exactas, y ranuras/colisos horizontales (cantidad, filas/columnas, tamaño).\n"
        "4. Pestañas superiores secundarias (B y E) dobladas desde el tope de las paredes laterales: dirección (hacia adentro/afuera), ancho, longitud, radio de redondeo exterior R (mm) y taladro central Ø (mm).\n"
        "Sé 100% fiel a las cotas del plano, sin omitir ni inventar medidas."
    )
    try:
        raw1a = call_provider(
            provider_id=v_pid,
            model=v_mod,
            prompt=prompt_1a,
            system_prompt="Eres un ingeniero CAD experto en lectura exacta de planos 2D de chapa metálica.",
            images=v_imgs,
            thinking_level=vision_thinking,
            json_schema_cls=None,
            timeout_s=timeout_s,
            max_tokens=8192,
        )
        blueprint_text = raw1a["text"] or raw1a["reasoning"]
        if not blueprint_text.strip():
            raise ValueError("Empty blueprint extraction in stage 1a")
        summary["stage1a_ok"] = True
        summary["stage1a_elapsed_s"] = raw1a["elapsed_s"]
        summary["stage1a_usage"] = raw1a["usage"]
        (run_dir / "stage1a_blueprint.txt").write_text(blueprint_text, encoding="utf-8")
    except Exception as exc:
        summary["failure_mode"] = f"stage1a:{classify_error(exc)}"
        summary["stage1a_error"] = f"{type(exc).__name__}: {str(exc)[:600]}"
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        return summary

    # Stage 1b: Convert blueprint text (+ optional full image) into SemanticCadSpec JSON
    s_pid, s_mod = structurer_model.split(":", 1)
    if s_pid == "mistral" and v_pid == "mistral":
        time.sleep(62.0)
    s_imgs = [images[0]] if structurer_with_image else []
    prompt_1b = (
        f"Convierte el siguiente análisis de ingeniería de '{AMARIKKA_IMG.name}' en el objeto JSON exacto `SemanticCadSpec`.\n"
        "Asegúrate de usar un sistema de coordenadas 3D coherente (base centrada en X=0, Y=0, Z=0 abajo, caras dobladas hacia +Z), "
        "`edge_hints_xyz` precisos, `corner_chamfers`, `corner_fillets`, `tabs`, y `wall_cutouts` en coordenadas globales [x, y, z].\n\n"
        f"ANÁLISIS DEL PLANO:\n{blueprint_text}"
    )
    try:
        spec, raw1b = call_structured(
            model_id=structurer_model,
            prompt=prompt_1b,
            response_model=SemanticCadSpec,
            system_prompt=sys_prompt,
            images=s_imgs,
            thinking_level=structurer_thinking,
            timeout_s=timeout_s,
            debug_dir=run_dir,
            debug_prefix="stage1b",
        )
        summary["stage1b_ok"] = True
        summary["stage1b_elapsed_s"] = raw1b["elapsed_s"]
        summary["stage1b_usage"] = raw1b["usage"]
        (run_dir / "stage1b_raw.txt").write_text(raw1b["text"], encoding="utf-8")
        (cad_dir / "plan_constructivo_s1.json").write_text(spec.model_dump_json(indent=2), encoding="utf-8")
    except Exception as exc:
        summary["failure_mode"] = f"stage1b:{classify_error(exc)}"
        summary["stage1b_error"] = f"{type(exc).__name__}: {str(exc)[:600]}"
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        return summary

    # Stage 2: Compile
    t_c0 = time.monotonic()
    try:
        comp = compile_semantic_to_solidcraft(spec, cad_dir, run_id)
        summary["compile_elapsed_s"] = round(time.monotonic() - t_c0, 2)
        summary["compile_ok"] = comp.success
        summary["faces_s1"] = comp.faces
        summary["size_mm_s1"] = comp.size_mm
        summary["warnings_s1"] = comp.warnings
    except Exception as exc:
        summary["failure_mode"] = f"stage2_compile:{type(exc).__name__}"
        summary["compile_error"] = str(exc)[:600]
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        return summary

    # Stage 3: Audit (+ optional extra audit passes)
    total_passes = 1 + max(0, int(extra_audit_passes))
    for p_idx in range(total_passes):
        if not (comp.collage_path and Path(comp.collage_path).exists()):
            break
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
        pass_info: Dict[str, Any] = {"pass": p_idx + 1, "model": critic_model, "thinking": critic_thinking}
        try:
            if critic_model.startswith("mistral:"):
                time.sleep(36.0)
            audit, raw_a = call_structured(
                model_id=critic_model,
                prompt=audit_prompt,
                response_model=VisualAuditV4Response,
                system_prompt=sys_prompt,
                images=audit_imgs,
                thinking_level=critic_thinking,
                timeout_s=timeout_s,
                max_images=max_images_stage3,
                debug_dir=run_dir,
                debug_prefix=f"audit_p{p_idx+1}",
            )
            pass_info["ok"] = True
            pass_info["elapsed_s"] = raw_a["elapsed_s"]
            pass_info["approved"] = audit.approved
            pass_info["discrepancies"] = audit.discrepancies
            pass_info["has_updated_spec"] = audit.updated_spec is not None
            (run_dir / f"audit_pass{p_idx+1}.json").write_text(audit.model_dump_json(indent=2), encoding="utf-8")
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
                        pass_info["recompile_accepted"] = True
                    else:
                        shutil.rmtree(cad_dir, ignore_errors=True)
                        shutil.copytree(backup_dir, cad_dir)
                        pass_info["recompile_accepted"] = False
                except Exception as r_exc:
                    shutil.rmtree(cad_dir, ignore_errors=True)
                    shutil.copytree(backup_dir, cad_dir)
                    pass_info["recompile_accepted"] = False
                    pass_info["recompile_error"] = str(r_exc)[:300]
                shutil.rmtree(backup_dir, ignore_errors=True)
        except Exception as exc:
            pass_info["ok"] = False
            pass_info["error"] = f"{classify_error(exc)}: {str(exc)[:300]}"
        summary["audit_passes"].append(pass_info)
        if pass_info.get("approved") is True:
            break

    (cad_dir / "plan_constructivo_final.json").write_text(spec.model_dump_json(indent=2), encoding="utf-8")
    summary["compile_ok_final"] = comp.success
    summary["faces_final"] = comp.faces
    summary["size_mm_final"] = comp.size_mm
    summary["collage_path"] = comp.collage_path
    summary["warnings_final"] = comp.warnings
    summary["rubric"] = score_amarikka_result(spec, comp)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary

"""Step 1: Pre-flight Discovery Probe for paid AI models (DeepSeek, MiniMax, Xiaomi MiMo)."""
from __future__ import annotations

import base64
import json
import time
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional

from openai import OpenAI
from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "config" / "ai_providers.json"
ROSA_IMG = REPO_ROOT / "archivos de prueba (no son para generar plantillas constructivas)" / "rosa.jpg"
OUT_PATH = Path(__file__).resolve().parent / "probe_paid_results.json"


def load_providers() -> Dict[str, Dict[str, Any]]:
    data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    return {p["id"]: p for p in data.get("providers", [])}


def make_thumbnail_b64(max_width: int = 320) -> str:
    with Image.open(ROSA_IMG) as raw:
        im = ImageOps.exif_transpose(raw).convert("RGB")
        w, h = im.size
        if w > max_width:
            nh = max(1, int(round(h * (max_width / float(w)))))
            im = im.resize((max_width, nh), Image.Resampling.LANCZOS)
        buf = BytesIO()
        im.save(buf, format="PNG", optimize=True)
        return base64.b64encode(buf.getvalue()).decode("utf-8")


def probe_one(
    provider_id: str,
    base_url: str,
    api_key: str,
    model: str,
    label: str,
    img_b64: Optional[str],
    extra_body: Optional[Dict[str, Any]] = None,
    use_json_format: bool = True,
) -> Dict[str, Any]:
    client = OpenAI(base_url=base_url, api_key=api_key, timeout=45.0, max_retries=0)
    if img_b64:
        content: Any = [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
            {
                "type": "text",
                "text": 'Reply ONLY with 1-line JSON: {"ok": true, "thickness_mm": <number>, "title": "<drawing title>"}',
            },
        ]
    else:
        content = 'Reply ONLY with 1-line JSON: {"ok": true, "thickness_mm": 0, "title": "text_only"}'

    req_kwargs: Dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0.1,
        "max_tokens": 1024,
    }
    if extra_body:
        req_kwargs["extra_body"] = extra_body
    if use_json_format:
        req_kwargs["response_format"] = {"type": "json_object"}

    t0 = time.monotonic()
    try:
        resp = client.chat.completions.create(**req_kwargs)
        elapsed = round(time.monotonic() - t0, 2)
        msg = resp.choices[0].message
        c_txt = getattr(msg, "content", None) or ""
        r_txt = getattr(msg, "reasoning", None) or getattr(msg, "reasoning_content", None) or ""
        if not r_txt and hasattr(msg, "model_dump"):
            dump = msg.model_dump()
            r_txt = dump.get("reasoning") or dump.get("reasoning_content") or dump.get("thinking") or ""
        usage_obj = getattr(resp, "usage", None)
        usage = {}
        if usage_obj:
            usage = {
                "prompt_tokens": getattr(usage_obj, "prompt_tokens", 0),
                "completion_tokens": getattr(usage_obj, "completion_tokens", 0),
                "total_tokens": getattr(usage_obj, "total_tokens", 0),
            }
            details = getattr(usage_obj, "completion_tokens_details", None)
            if details is not None:
                usage["reasoning_tokens"] = getattr(details, "reasoning_tokens", None)
        return {
            "label": label,
            "provider": provider_id,
            "model": model,
            "vision": bool(img_b64),
            "extra_body": extra_body,
            "ok": True,
            "elapsed_s": elapsed,
            "content": str(c_txt).strip()[:350],
            "reasoning_len": len(str(r_txt).strip()),
            "usage": usage,
        }
    except Exception as exc:
        return {
            "label": label,
            "provider": provider_id,
            "model": model,
            "vision": bool(img_b64),
            "extra_body": extra_body,
            "ok": False,
            "elapsed_s": round(time.monotonic() - t0, 2),
            "status": getattr(exc, "status_code", None),
            "error": f"{type(exc).__name__}: {str(exc)[:400]}",
        }


def main() -> None:
    providers = load_providers()
    img_b64 = make_thumbnail_b64(320)

    probes = [
        # DeepSeek
        ("deepseek_api_2", "deepseek-flash", "ds_flash_low", True, {"reasoning_effort": "low"}, True),
        ("deepseek_api_2", "deepseek-flash", "ds_flash_med", True, {"reasoning_effort": "medium"}, True),
        ("deepseek_api_2", "deepseek-v4-pro", "ds_v4pro_vis", True, None, True),
        # MiniMax
        ("minimax", "MiniMax-M4", "mm_m4_default", True, None, True),
        ("minimax", "MiniMax-M4", "mm_m4_split", True, {"reasoning_split": True}, True),
        ("minimax", "MiniMax-M3.1-Flash", "mm_m31flash_default", True, None, True),
        ("minimax", "MiniMax-M3.1-Flash", "mm_m31flash_split", True, {"reasoning_split": True}, True),
        ("minimax", "MiniMax-M3", "mm_m3_default", True, None, True),
        # Xiaomi MiMo
        ("xiaomi_mimo", "mimo-v2.6-pro", "mimo_pro_enabled", True, {"thinking": {"type": "enabled"}}, True),
        ("xiaomi_mimo", "mimo-v2.6-pro", "mimo_pro_disabled", True, {"thinking": {"type": "disabled"}}, True),
        ("xiaomi_mimo", "mimo-v2.6-flash", "mimo_flash_enabled", True, {"thinking": {"type": "enabled"}}, True),
        ("xiaomi_mimo", "mimo-v2.6-flash", "mimo_flash_disabled", True, {"thinking": {"type": "disabled"}}, True),
    ]

    results: List[Dict[str, Any]] = []
    for pid, model, label, use_vis, extra, use_json in probes:
        pcfg = providers[pid]
        print(f"Probing {label} ({pid}:{model})...", flush=True)
        res = probe_one(
            pid,
            pcfg["base_url"],
            pcfg["api_key"],
            model,
            label,
            img_b64 if use_vis else None,
            extra_body=extra,
            use_json_format=use_json,
        )
        # Fallback retry without response_format if 400/422 mentions response_format
        if not res["ok"] and res.get("status") in (400, 422) and "response_format" in str(res.get("error", "")).lower():
            print(f"  -> Retrying {label} without response_format...", flush=True)
            res = probe_one(
                pid,
                pcfg["base_url"],
                pcfg["api_key"],
                model,
                label + "_no_rf",
                img_b64 if use_vis else None,
                extra_body=extra,
                use_json_format=False,
            )
        # If deepseek-v4-pro rejects image, confirm text-only
        if pid == "deepseek_api_2" and model == "deepseek-v4-pro" and not res["ok"]:
            print("  -> Vision failed for deepseek-v4-pro, confirming text-only...", flush=True)
            txt_res = probe_one(pid, pcfg["base_url"], pcfg["api_key"], model, "ds_v4pro_text", None, extra_body=None, use_json_format=True)
            res["text_probe"] = txt_res

        results.append(res)
        print(f"  -> ok={res['ok']} ({res['elapsed_s']}s) content={res.get('content', res.get('error'))}", flush=True)

    OUT_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()

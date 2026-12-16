"""Pre-flight connectivity & vision probe for free AI models (>200 RPD)."""
from __future__ import annotations

import base64
import json
import time
import urllib.error
import urllib.request
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from openai import OpenAI
from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "config" / "ai_providers.json"
IMAGE_PATH = REPO_ROOT / "archivos de prueba (no son para generar plantillas constructivas)" / "amarikka.jpg"
OUT_PATH = Path(__file__).resolve().parent / "probe_results.json"

CANDIDATES: List[Tuple[str, str, bool]] = [
    ("gemini", "gemma-4-31b-it", True),
    ("gemini", "gemma-4-26b-a4b-it", True),
    ("sensenova", "sensenova-6.8-flash", True),
    ("sensenova", "sensenova-6.8-flash-lite", True),
    ("sensenova", "sensenova-u1.6-lite", True),
    ("mistral", "mistral-medium-3-5", True),
    ("mistral", "mistral-small-2603", True),
    ("mistral", "ministral-14b-latest", True),
    ("mistral", "magistral-medium-latest", True),
    ("openrouter", "nvidia/nemotron-3.5-super-vl:free", True),
    ("openrouter", "particle-ai/particle-1:free", True),
]

OPENROUTER_FALLBACK = ("openrouter", "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free", True)


def load_providers() -> Dict[str, Dict[str, Any]]:
    data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    return {p["id"]: p for p in data.get("providers", [])}


def make_thumbnail_b64(max_width: int = 320) -> str:
    with Image.open(IMAGE_PATH) as raw:
        im = ImageOps.exif_transpose(raw).convert("RGB")
        w, h = im.size
        if w > max_width:
            nh = max(1, int(round(h * (max_width / float(w)))))
            im = im.resize((max_width, nh), Image.Resampling.LANCZOS)
        buf = BytesIO()
        im.save(buf, format="PNG", optimize=True)
        return base64.b64encode(buf.getvalue()).decode("utf-8")


def probe_gemini(api_key: str, model: str, img_b64: Optional[str]) -> Dict[str, Any]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    parts: List[Dict[str, Any]] = []
    if img_b64:
        parts.append({"inlineData": {"mimeType": "image/png", "data": img_b64}})
        prompt = 'Reply ONLY with 1-line JSON: {"ok": true, "title": "<drawing title from image>"}'
    else:
        prompt = 'Reply ONLY with 1-line JSON: {"ok": true, "title": "text_only"}'
    parts.append({"text": prompt})
    payload = {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {"temperature": 0.1, "maxOutputTokens": 256},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        cands = raw.get("candidates") or []
        txt = ""
        if cands:
            for p in (cands[0].get("content") or {}).get("parts") or []:
                if p.get("text"):
                    txt += p["text"]
        return {"ok": True, "elapsed_s": round(time.monotonic() - t0, 2), "response": txt.strip()[:300]}
    except urllib.error.HTTPError as he:
        body = he.read().decode("utf-8", errors="replace")[:350]
        return {"ok": False, "elapsed_s": round(time.monotonic() - t0, 2), "status": he.code, "error": body}
    except Exception as exc:
        return {"ok": False, "elapsed_s": round(time.monotonic() - t0, 2), "error": f"{type(exc).__name__}: {exc}"}


def probe_openai(base_url: str, api_key: str, model: str, img_b64: Optional[str]) -> Dict[str, Any]:
    client = OpenAI(base_url=base_url, api_key=api_key, timeout=30.0, max_retries=0)
    if img_b64:
        content: Any = [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
            {"type": "text", "text": 'Reply ONLY with 1-line JSON: {"ok": true, "title": "<drawing title from image>"}'},
        ]
    else:
        content = 'Reply ONLY with 1-line JSON: {"ok": true, "title": "text_only"}'
    t0 = time.monotonic()
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": content}],
            temperature=0.1,
            max_tokens=300,
        )
        msg = resp.choices[0].message
        txt = getattr(msg, "content", None) or getattr(msg, "reasoning", None) or getattr(msg, "reasoning_content", None) or ""
        return {"ok": True, "elapsed_s": round(time.monotonic() - t0, 2), "response": str(txt).strip()[:300]}
    except Exception as exc:
        return {
            "ok": False,
            "elapsed_s": round(time.monotonic() - t0, 2),
            "status": getattr(exc, "status_code", None),
            "error": f"{type(exc).__name__}: {str(exc)[:350]}",
        }


def main() -> None:
    providers = load_providers()
    img_b64 = make_thumbnail_b64(320)
    results: List[Dict[str, Any]] = []
    or_ok_count = 0

    for pid, model, test_vision in CANDIDATES:
        pcfg = providers.get(pid, {})
        base_url = pcfg.get("base_url", "")
        api_key = pcfg.get("api_key", "")
        print(f"Probing {pid}:{model} (vision={test_vision})...", flush=True)
        if pid == "gemini":
            res = probe_gemini(api_key, model, img_b64 if test_vision else None)
        else:
            res = probe_openai(base_url, api_key, model, img_b64 if test_vision else None)

        entry: Dict[str, Any] = {
            "model_id": f"{pid}:{model}",
            "provider": pid,
            "model": model,
            "vision_probe": res,
        }

        if not res.get("ok") and pid == "mistral" and "magistral" in model:
            print(f"  -> Vision failed for {model}, probing text-only fallback...", flush=True)
            time.sleep(1.5)
            txt_res = probe_openai(base_url, api_key, model, None)
            entry["text_probe"] = txt_res

        if pid == "openrouter" and res.get("ok"):
            or_ok_count += 1

        results.append(entry)
        print(f"  -> {entry['vision_probe']}", flush=True)
        if pid == "mistral":
            time.sleep(2.0)

    if or_ok_count < 2:
        pid, model, test_vision = OPENROUTER_FALLBACK
        pcfg = providers.get(pid, {})
        print(f"Probing OpenRouter replacement {pid}:{model}...", flush=True)
        res = probe_openai(pcfg.get("base_url", ""), pcfg.get("api_key", ""), model, img_b64)
        entry = {
            "model_id": f"{pid}:{model}",
            "provider": pid,
            "model": model,
            "vision_probe": res,
        }
        results.append(entry)
        print(f"  -> {res}", flush=True)

    OUT_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved probe results to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()

"""Phase 0: Lightweight probe of Google paid models (320px thumbnail of rosa.jpg)."""
from __future__ import annotations

import json
import sys
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image, ImageOps
from pydantic import BaseModel, Field

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from google_bench_runner import PIECES, call_gemini_structured, load_ledger  # noqa: E402


class ProbeReading(BaseModel):
    part_title: str = Field(default="")
    thickness_mm: float = Field(default=0.0)
    bend_radius_mm: float = Field(default=0.0)
    notes: str = Field(default="")


PROBE_CASES: List[Dict[str, Any]] = [
    {"model": "gemini-3.5-flash-lite", "thinking_level": None, "thinking_budget": 1024},
    {"model": "gemini-3.5-flash", "thinking_level": "LOW", "thinking_budget": None},
    {"model": "gemini-3.5-flash", "thinking_level": "MEDIUM", "thinking_budget": None},
    {"model": "gemini-3.6-flash", "thinking_level": "LOW", "thinking_budget": None},
    {"model": "gemini-3.6-flash", "thinking_level": "MEDIUM", "thinking_budget": None},
    {"model": "gemini-3.7-flash", "thinking_level": "LOW", "thinking_budget": None},
    {"model": "gemini-3.7-flash", "thinking_level": "MEDIUM", "thinking_budget": None},
    {"model": "gemini-3.8-flash", "thinking_level": "LOW", "thinking_budget": None},
    {"model": "gemini-3.8-flash", "thinking_level": "MEDIUM", "thinking_budget": None},
    {"model": "gemini-4-hydrogen", "thinking_level": "LOW", "thinking_budget": None},
    {"model": "gemini-4-hydrogen", "thinking_level": "MEDIUM", "thinking_budget": None},
    {"model": "gemini-4-hydrogen", "thinking_level": "HIGH", "thinking_budget": None},
    {"model": "gemini-4-neon", "thinking_level": "LOW", "thinking_budget": None},
    {"model": "gemini-4-neon", "thinking_level": "MEDIUM", "thinking_budget": None},
]


def make_thumb(img_path: Path, max_side: int = 320) -> bytes:
    with Image.open(img_path) as raw:
        im = ImageOps.exif_transpose(raw).convert("RGB")
        w, h = im.size
        s = max_side / float(max(w, h))
        im = im.resize((max(1, int(round(w * s))), max(1, int(round(h * s)))), Image.Resampling.LANCZOS)
        buf = BytesIO()
        im.save(buf, format="PNG", optimize=True)
        return buf.getvalue()


def main() -> None:
    thumb = make_thumb(PIECES["rosa"], 320)
    results: List[Dict[str, Any]] = []
    for case in PROBE_CASES:
        model = case["model"]
        tlvl = case["thinking_level"]
        tbud = case["thinking_budget"]
        tag = f"probe:{model}:{tlvl or tbud}"
        try:
            parsed, meta = call_gemini_structured(
                model=model,
                prompt="Lee la miniatura de este plano y devuelve titulo, thickness_mm (T) y bend_radius_mm (R) en JSON.",
                response_model=ProbeReading,
                system_prompt="Eres ingeniero CAD. Responde un JSON exacto.",
                media_parts=[(thumb, "image/png")],
                thinking_level=tlvl,
                thinking_budget=tbud,
                max_output_tokens=1024,
                timeout_s=60.0,
                ledger_tag=tag,
            )
            row = {
                "model": model,
                "requested_thinking": tlvl or f"budget:{tbud}",
                "effective_thinking_cfg": meta["effective_thinking_cfg"],
                "ok": True,
                "elapsed_s": meta["elapsed_s"],
                "prompt_tokens": meta["prompt_tokens"],
                "candidates_tokens": meta["candidates_tokens"],
                "thoughts_tokens": meta["thoughts_tokens"],
                "billed_out_tokens": meta["billed_out_tokens"],
                "total_tokens": meta["total_tokens"],
                "cost_usd": meta["cost_usd"],
                "parsed": parsed.model_dump(),
            }
        except Exception as exc:
            row = {
                "model": model,
                "requested_thinking": tlvl or f"budget:{tbud}",
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
        results.append(row)
        print(
            f"{model:24s} | req={str(tlvl or tbud):10s} | ok={str(row['ok']):5s} | "
            f"eff={row.get('effective_thinking_cfg')} | t={row.get('elapsed_s')}s | "
            f"tok={row.get('total_tokens')} (th={row.get('thoughts_tokens')}) | "
            f"${row.get('cost_usd', 0):.6f}"
        )

    out_path = LAB_DIR / "probe_results.json"
    out_path.write_text(json.dumps({
        "results": results,
        "ledger_total_usd": load_ledger().get("total_cost_usd", 0.0),
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {out_path} | Total ledger USD: ${load_ledger().get('total_cost_usd', 0.0):.6f}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import base64
import json
import logging
import re
import threading
import time
import urllib.error
import urllib.request
from io import BytesIO
from typing import Any, List, Optional, Tuple, Type, TypeVar

from PIL import Image, ImageOps
from pydantic import BaseModel, ValidationError

from ..config import settings
from .base import BaseAIProvider
from .quota_tracker import quota_tracker

logger = logging.getLogger("gravity.ai.local_ollama")

T = TypeVar("T", bound=BaseModel)

# Prioridad local optimizada y verificada en RTX 3060 6GB VRAM + 32GB RAM:
OCR_MODEL_PRIORITY: Tuple[str, ...] = (
    "glm-ocr",
    "qwen3.5:4b",
)

TEXT_ADVISOR_MODEL_PRIORITY: Tuple[str, ...] = (
    "qwen3.5:4b",
    "gemma4:e4b",
    "qwen2.5-coder:7b",
    "qwen3.5:9b",
)

VECTOR_CONTEXT_MODEL_PRIORITY: Tuple[str, ...] = (
    "qwen3.5:4b",
    "gemma4:e4b",
    "qwen2.5-coder:7b",
    "qwen3.5:9b",
)

VISION_MODEL_PRIORITY: Tuple[str, ...] = (
    "qwen3-vl:8b-instruct",
    "qwen3.5:9b",
    "gemma4:e4b",
    "qwen3.5:4b",
    "qwen3-vl:4b-instruct",
)

FAST_VISION_MODEL_PRIORITY: Tuple[str, ...] = (
    "qwen3.5:4b",
    "qwen3-vl:4b-instruct",
    "gemma4:e4b",
)

CODER_MODEL_PRIORITY: Tuple[str, ...] = (
    "qwen2.5-coder:7b",
    "qwen3.5:9b",
    "qwen3.5:4b",
)

RECOMMENDED_LOCAL_MODELS: List[str] = [
    "glm-ocr",
    "qwen3.5:4b",
    "gemma4:e4b",
    "qwen3.5:9b",
]


def _ollama_json_schema_dict(response_model: Type[BaseModel]) -> dict[str, Any]:
    """Genera el diccionario JSON Schema limpio para gramática GBNF nativa en Ollama (`format`)."""
    def _strip(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: _strip(v) for k, v in obj.items() if k not in ("title", "description")}
        if isinstance(obj, list):
            return [_strip(x) for x in obj]
        return obj

    cleaned = _strip(response_model.model_json_schema())
    return cleaned if isinstance(cleaned, dict) else {}


def _compact_json_schema(response_model: Type[BaseModel]) -> str:
    """Serializa el JSON Schema sin claves redundantes ('title', 'description') ni indentación."""
    return json.dumps(_ollama_json_schema_dict(response_model), separators=(",", ":"), ensure_ascii=False)


class LocalOllamaManager:
    """Cliente nativo y auto-descubrimiento para Ollama local (/api/tags y /api/chat)."""

    CACHE_TTL_SECONDS = 15.0

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cache_ts: float = 0.0
        self._cached_running: bool = False
        self._cached_tags: List[str] = []

    def invalidate_cache(self) -> None:
        with self._lock:
            self._cache_ts = 0.0
            self._cached_running = False
            self._cached_tags = []

    def _fetch_tags(self, force: bool = False) -> Tuple[bool, List[str]]:
        now = time.monotonic()
        with self._lock:
            if not force and self._cache_ts > 0.0 and (now - self._cache_ts) < self.CACHE_TTL_SECONDS:
                return self._cached_running, list(self._cached_tags)

        base_url = settings.ollama_base_url.rstrip("/")
        running = False
        tags: List[str] = []
        try:
            req = urllib.request.Request(f"{base_url}/api/tags", method="GET")
            with urllib.request.urlopen(req, timeout=0.4) as resp:
                if resp.status == 200:
                    payload = json.loads(resp.read().decode("utf-8"))
                    models_raw = payload.get("models") or []
                    tags = [
                        str(m.get("name") or m.get("model") or "").strip()
                        for m in models_raw
                        if isinstance(m, dict) and (m.get("name") or m.get("model"))
                    ]
                    running = True
        except Exception:
            running = False
            tags = []

        with self._lock:
            self._cache_ts = time.monotonic()
            self._cached_running = running
            self._cached_tags = list(tags)
        return running, tags

    def is_running(self, force: bool = False) -> bool:
        running, _ = self._fetch_tags(force=force)
        return running

    def list_installed_models(self, force: bool = False) -> List[str]:
        running, tags = self._fetch_tags(force=force)
        return tags if running else []

    @staticmethod
    def _match_tag(installed_tags: List[str], pattern: str) -> Optional[str]:
        pat = (pattern or "").strip().lower()
        if not pat:
            return None
        # Coincidencia exacta (incluyendo :latest)
        for t in installed_tags:
            tl = t.lower()
            if tl == pat or tl == f"{pat}:latest":
                return t
        # Coincidencia por prefijo (ej. qwen3-vl:8b-q4_K_M o qwen3-vl:*)
        matches = [
            t for t in installed_tags
            if t.lower().startswith(pat + ":") or t.lower().startswith(pat + "-") or t.lower().startswith(pat)
        ]
        if matches:
            matches.sort(key=len)
            return matches[0]
        return None

    def is_model_installed(self, name: str, force: bool = False) -> bool:
        tags = self.list_installed_models(force=force)
        return bool(self._match_tag(tags, name))

    def rank_installed_models(self, role: str, force: bool = False) -> List[str]:
        """Devuelve los modelos instalados ordenados de más capaz a menos capaz para un rol dado."""
        tags = self.list_installed_models(force=force)
        if not tags:
            return []
        role_map: dict[str, Tuple[str, ...]] = {
            "ocr": OCR_MODEL_PRIORITY,
            "text_advisor": TEXT_ADVISOR_MODEL_PRIORITY,
            "vector_context": VECTOR_CONTEXT_MODEL_PRIORITY,
            "fast_vision": FAST_VISION_MODEL_PRIORITY,
            "vision": VISION_MODEL_PRIORITY,
            "coder": CODER_MODEL_PRIORITY,
        }
        priorities = role_map.get((role or "").strip().lower(), VISION_MODEL_PRIORITY)
        ranked: List[str] = []
        if role == "vision" and settings.ollama_vision_model.strip():
            hit_ov = self._match_tag(tags, settings.ollama_vision_model)
            if hit_ov:
                ranked.append(hit_ov)
        if role == "coder" and settings.ollama_coder_model.strip():
            hit_oc = self._match_tag(tags, settings.ollama_coder_model)
            if hit_oc:
                ranked.append(hit_oc)
        for cand in priorities:
            hit = self._match_tag(tags, cand)
            if hit and hit not in ranked:
                ranked.append(hit)
        return ranked

    def pick_ocr_model(self, force: bool = False) -> Optional[str]:
        ranked = self.rank_installed_models("ocr", force=force)
        return ranked[0] if ranked else None

    def pick_text_advisor_model(self, force: bool = False) -> Optional[str]:
        ranked = self.rank_installed_models("text_advisor", force=force)
        return ranked[0] if ranked else self.pick_coder_model(force=False)

    def pick_vector_context_model(self, force: bool = False) -> Optional[str]:
        ranked = self.rank_installed_models("vector_context", force=force)
        return ranked[0] if ranked else self.pick_coder_model(force=False)

    def pick_vision_model(self, force: bool = False) -> Optional[str]:
        ranked = self.rank_installed_models("vision", force=force)
        return ranked[0] if ranked else None

    def pick_fast_vision_model(self, force: bool = False) -> Optional[str]:
        ranked = self.rank_installed_models("fast_vision", force=force)
        return ranked[0] if ranked else self.pick_vision_model(force=False)

    def pick_coder_model(self, force: bool = False) -> Optional[str]:
        ranked = self.rank_installed_models("coder", force=force)
        if ranked:
            return ranked[0]
        # Si solo hay un VLM multimodal instalado, también puede reparar JSON/IR en texto
        return self.pick_vision_model(force=force)

    def get_task_assignments(self, force: bool = False) -> dict[str, Any]:
        """Mapa explícito de asignación tarea → modelo más capaz disponible + lista ordenada."""
        return {
            "asesor_actualizaciones_cad": {
                "modelo": self.pick_text_advisor_model(force=force),
                "ranking": self.rank_installed_models("text_advisor", force=False),
            },
            "ocr_cajetin_y_tablas": {
                "modelo": self.pick_ocr_model(force=False),
                "ranking": self.rank_installed_models("ocr", force=False),
            },
            "contexto_vectorial_pdf_dxf": {
                "modelo": self.pick_vector_context_model(force=False),
                "ranking": self.rank_installed_models("vector_context", force=False),
            },
            "triaje_y_clasificacion_paginas": {
                "modelo": self.pick_fast_vision_model(force=False),
                "ranking": self.rank_installed_models("fast_vision", force=False),
            },
            "vision_piezas_simples_y_auditoria": {
                "modelo": self.pick_vision_model(force=False),
                "ranking": self.rank_installed_models("vision", force=False),
            },
            "reparacion_quirurgica_cad_ir": {
                "modelo": self.pick_coder_model(force=False),
                "ranking": self.rank_installed_models("coder", force=False),
            },
        }

    @staticmethod
    def _parse_json_to_model(raw_text: str, response_model: Type[T]) -> T:
        cleaned = (raw_text or "").strip()
        match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned)
        if match:
            cleaned = match.group(1).strip()
        cleaned_no_trailing = re.sub(r",\s*([}\]])", r"\1", cleaned)
        try:
            parsed = json.loads(cleaned_no_trailing)
            if isinstance(parsed, list) and len(parsed) == 1 and isinstance(parsed[0], dict):
                parsed = parsed[0]
            return response_model.model_validate(parsed)
        except (json.JSONDecodeError, ValidationError) as exc:
            cand_m = re.search(r"(\{[\s\S]*\}|\[[\s\S]*\])", cleaned_no_trailing)
            if cand_m:
                try:
                    cand = re.sub(r",\s*([}\]])", r"\1", cand_m.group(1))
                    parsed_c = json.loads(cand)
                    if isinstance(parsed_c, list) and len(parsed_c) == 1 and isinstance(parsed_c[0], dict):
                        parsed_c = parsed_c[0]
                    return response_model.model_validate(parsed_c)
                except Exception:
                    pass
            raise ValueError(f"Ollama JSON inválido para {response_model.__name__}: {exc}") from exc

    def _raw_chat(
        self,
        model: str,
        messages: List[dict[str, Any]],
        json_mode: bool = True,
        json_schema: Optional[dict[str, Any]] = None,
        temperature: float = 0.1,
        num_ctx: Optional[int] = None,
        num_predict: Optional[int] = None,
        repeat_penalty: float = 1.12,
        presence_penalty: float = 0.0,
        timeout: float = 240.0,
        tracking_id: str = "",
    ) -> str:
        options: dict[str, Any] = {
            "num_ctx": int(num_ctx or settings.ollama_num_ctx),
            "temperature": float(temperature),
            "repeat_penalty": float(repeat_penalty),
            "presence_penalty": float(presence_penalty),
        }
        if num_predict is not None:
            options["num_predict"] = int(num_predict)

        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "think": False,
            "options": options,
        }
        if json_schema is not None:
            body["format"] = json_schema
        elif json_mode:
            body["format"] = "json"

        url = f"{settings.ollama_base_url.rstrip('/')}/api/chat"

        def _post(payload: dict[str, Any]) -> dict[str, Any]:
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))

        data: dict[str, Any] = {}
        for _ in range(3):
            try:
                data = _post(body)
                break
            except urllib.error.HTTPError as err:
                err_body = ""
                try:
                    err_body = err.read().decode("utf-8", errors="replace")
                except Exception:
                    pass
                if err.code == 400 and "think" in err_body.lower() and "think" in body:
                    body.pop("think", None)
                    continue
                if err.code in (400, 500) and isinstance(body.get("format"), dict):
                    if json_mode:
                        body["format"] = "json"
                    else:
                        body.pop("format", None)
                    continue
                raise RuntimeError(f"Ollama HTTP {err.code}: {err_body[:300] or err.reason}") from err

        msg = data.get("message") or {}
        content = str(msg.get("content") or data.get("response") or "").strip()
        if not content:
            reasoning_fallback = str(
                msg.get("thinking") or msg.get("reasoning") or msg.get("reasoning_content") or ""
            ).strip()
            if reasoning_fallback:
                if (json_mode or json_schema is not None) and "{" not in reasoning_fallback:
                    raise ValueError("Ollama devolvió contenido vacío (solo razonamiento sin objeto JSON).")
                content = reasoning_fallback

        if content:
            p_tok = int(data.get("prompt_eval_count") or 0)
            c_tok = int(data.get("eval_count") or 0)
            t_tok = p_tok + c_tok
            tkey = tracking_id or f"ollama:{model}"
            quota_tracker.record_success(
                tkey,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                total_tokens=t_tok,
            )
        return content

    def chat_structured(
        self,
        model: str,
        prompt: str,
        response_model: Type[T],
        system_prompt: str = "",
        images: Optional[List[bytes]] = None,
        temperature: float = 0.1,
        num_ctx: Optional[int] = None,
        num_predict: Optional[int] = None,
        repeat_penalty: float = 1.12,
        timeout: float = 240.0,
        tracking_id: str = "",
        use_strict_schema: bool = True,
    ) -> T:
        schema_dict = _ollama_json_schema_dict(response_model) if use_strict_schema else None
        schema_json = _compact_json_schema(response_model)
        augmented_prompt = (
            f"{prompt}\n\n"
            f"IMPORTANTE: Responde ÚNICAMENTE con un objeto JSON válido que cumpla este JSON Schema:\n"
            f"```json\n{schema_json}\n```"
        )

        messages: List[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        user_msg: dict[str, Any] = {"role": "user", "content": augmented_prompt}
        if images:
            user_msg["images"] = [base64.b64encode(img).decode("utf-8") for img in images]
        messages.append(user_msg)

        content = self._raw_chat(
            model=model,
            messages=messages,
            json_mode=True,
            json_schema=schema_dict,
            temperature=temperature,
            num_ctx=num_ctx,
            num_predict=num_predict,
            repeat_penalty=repeat_penalty,
            timeout=timeout,
            tracking_id=tracking_id,
        )
        return self._parse_json_to_model(content, response_model)

    def extract_ocr_text(
        self,
        images: List[bytes],
        prompt: str = (
            "Text Recognition: Extrae literalmente todos los textos técnicos, cotas en mm/in, "
            "material, espesor, escala, radios de doblado y tabla de pliegues visibles en el recorte."
        ),
        model: Optional[str] = None,
        timeout: float = 60.0,
    ) -> str:
        """Ejecuta OCR técnico local rápido sobre recortes de cajetín/notas (ej. con `glm-ocr`)."""
        ocr_model = model or self.pick_ocr_model()
        if not ocr_model or not images:
            return ""
        msgs: List[dict[str, Any]] = [
            {
                "role": "user",
                "content": prompt,
                "images": [base64.b64encode(img).decode("utf-8") for img in images[:2]],
            }
        ]
        return self._raw_chat(
            model=ocr_model,
            messages=msgs,
            json_mode=False,
            json_schema=None,
            temperature=0.0,
            num_ctx=4096,
            num_predict=1024,
            timeout=timeout,
            tracking_id=f"ollama:{ocr_model}",
        )

    def get_status(self, force: bool = False) -> dict[str, Any]:
        running, tags = self._fetch_tags(force=force)
        ocr_m = self.pick_ocr_model(force=False) if running else None
        adv_m = self.pick_text_advisor_model(force=False) if running else None
        vec_m = self.pick_vector_context_model(force=False) if running else None
        vis = self.pick_vision_model(force=False) if running else None
        fast_vis = self.pick_fast_vision_model(force=False) if running else None
        cod = self.pick_coder_model(force=False) if running else None
        assignments = self.get_task_assignments(force=False) if running else {}
        return {
            "enabled": bool(settings.hybrid_local_enabled),
            "text_assist_enabled": bool(settings.local_text_assist_enabled),
            "local_3d_cad_enabled": bool(settings.local_3d_cad_enabled),
            "ollama_running": running,
            "base_url": settings.ollama_base_url,
            "text_advisor_model": adv_m,
            "ocr_model": ocr_m,
            "vector_context_model": vec_m,
            "vision_model": vis,
            "fast_vision_model": fast_vis,
            "coder_model": cod,
            "task_assignments": assignments,
            "installed_models": tags,
            "num_ctx": settings.ollama_num_ctx,
            "max_local_repairs": max(1, min(20, int(settings.ollama_max_local_repairs))),
            "recommended_install": list(RECOMMENDED_LOCAL_MODELS),
        }


local_ollama = LocalOllamaManager()


class OllamaNativeProvider(BaseAIProvider):
    """Proveedor nativo para Ollama local (/api/chat) con control de VRAM y sin thinking bloqueante."""

    supports_native_pdf: bool = False

    def __init__(
        self,
        model: str,
        timeout: float = 240.0,
        tracking_id: str = "",
        max_image_side: int = 1280,
    ) -> None:
        self.model = model
        self.timeout = timeout
        self.tracking_id = tracking_id or f"ollama:{model}"
        self.max_image_side = max(max_image_side, 1600) if "inkling" in (model or "").lower() else max_image_side

    def _ensure_running(self) -> None:
        if not local_ollama.is_running():
            raise ConnectionRefusedError(
                f"Ollama local no está activo en {settings.ollama_base_url}."
            )

    def _normalize_image_bytes(self, raw_bytes: bytes) -> bytes:
        try:
            with Image.open(BytesIO(raw_bytes)) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                w, h = im.size
                if max(w, h) > self.max_image_side:
                    sc = self.max_image_side / float(max(w, h))
                    im = im.resize(
                        (max(1, int(round(w * sc))), max(1, int(round(h * sc)))),
                        Image.Resampling.LANCZOS,
                    )
                buf = BytesIO()
                im.save(buf, format="PNG")
                return buf.getvalue()
        except Exception:
            return raw_bytes

    def generate_text(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.1,
    ) -> str:
        self._ensure_running()
        msgs: List[dict[str, Any]] = []
        if system_prompt:
            msgs.append({"role": "system", "content": system_prompt})
        msgs.append({"role": "user", "content": prompt})
        return local_ollama._raw_chat(
            model=self.model,
            messages=msgs,
            json_mode=False,
            temperature=temperature,
            timeout=self.timeout,
            tracking_id=self.tracking_id,
        )

    def analyze_image(
        self,
        image_bytes: bytes,
        prompt: str,
        system_prompt: str = "",
        mime_type: str = "image/png",
        temperature: float = 0.1,
    ) -> str:
        self._ensure_running()
        msgs: List[dict[str, Any]] = []
        if system_prompt:
            msgs.append({"role": "system", "content": system_prompt})
        png_b = self._normalize_image_bytes(image_bytes)
        msgs.append({
            "role": "user",
            "content": prompt,
            "images": [base64.b64encode(png_b).decode("utf-8")],
        })
        return local_ollama._raw_chat(
            model=self.model,
            messages=msgs,
            json_mode=False,
            temperature=temperature,
            timeout=self.timeout,
            tracking_id=self.tracking_id,
        )

    def analyze_image_structured(
        self,
        image_bytes: bytes,
        prompt: str,
        response_model: Type[T],
        system_prompt: str = "",
        mime_type: str = "image/png",
        temperature: float = 0.1,
    ) -> T:
        return self.analyze_images_structured(
            images=[(image_bytes, mime_type)],
            prompt=prompt,
            response_model=response_model,
            system_prompt=system_prompt,
            temperature=temperature,
        )

    def analyze_images_structured(
        self,
        images: List[Tuple[bytes, str]],
        prompt: str,
        response_model: Type[T],
        system_prompt: str = "",
        temperature: float = 0.1,
    ) -> T:
        self._ensure_running()
        norm_imgs = [self._normalize_image_bytes(b) for b, _ in images[:1]]
        return local_ollama.chat_structured(
            model=self.model,
            prompt=prompt,
            response_model=response_model,
            system_prompt=system_prompt,
            images=norm_imgs,
            temperature=temperature,
            num_predict=4096,
            timeout=self.timeout,
            tracking_id=self.tracking_id,
        )

    def generate_structured(
        self,
        prompt: str,
        response_model: Type[T],
        system_prompt: str = "",
        temperature: float = 0.1,
    ) -> T:
        self._ensure_running()
        return local_ollama.chat_structured(
            model=self.model,
            prompt=prompt,
            response_model=response_model,
            system_prompt=system_prompt,
            images=None,
            temperature=temperature,
            num_predict=4096,
            timeout=self.timeout,
            tracking_id=self.tracking_id,
        )

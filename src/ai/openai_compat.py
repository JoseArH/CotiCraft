from __future__ import annotations

import base64
import json
import logging
import re
import socket
import time
from urllib.parse import urlparse
from typing import Any, Dict, Optional, Type, TypeVar
from openai import OpenAI
from pydantic import BaseModel, ValidationError

from .base import BaseAIProvider, QuotaExhaustedError
from .quota_tracker import quota_tracker

logger = logging.getLogger("gravity.ai.openai_compat")
T = TypeVar("T", bound=BaseModel)


class OpenAICompatibleProvider(BaseAIProvider):
    """Proveedor genérico para cualquier endpoint compatible con la API de OpenAI.
    
    Cubre:
    - Modelos locales en Ollama (http://localhost:11434/v1)
    - Modelos locales en LM Studio (http://localhost:1234/v1)
    - OpenAI oficial (https://api.openai.com/v1)
    - Google Gemini (https://generativelanguage.googleapis.com/v1beta/openai/)
    - vLLM, LocalAI, TGI, etc.
    """

    supports_native_pdf: bool = False
    _MAX_RETRY_ELAPSED_S: float = 65.0

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float = 100.0,
        tracking_id: str = "",
    ):
        self.base_url = base_url
        self.api_key = api_key or ""
        effective_timeout = float(timeout)
        if "openrouter" in (base_url or "").lower() and ":free" in (model or "").lower():
            effective_timeout = min(effective_timeout, 45.0)
        self.client = OpenAI(
            base_url=base_url,
            api_key=self.api_key or "not-needed",
            timeout=effective_timeout,
            max_retries=0,
        )
        self.model = model
        self.models = [m.strip() for m in model.split(",") if m.strip()] or [model]
        self.tracking_id = tracking_id

    @staticmethod
    def _classify_openai_error(err: Exception) -> tuple[bool, bool, Optional[int], str]:
        """Retorna (es_error_cuota, es_diaria, status_code, motivo)."""
        status_code = getattr(err, "status_code", None)
        msg = str(err)
        low = msg.lower()

        headers = {}
        resp = getattr(err, "response", None)
        if resp is not None:
            headers = getattr(resp, "headers", {}) or {}
        lower_headers = {str(k).lower(): str(v).strip() for k, v in headers.items()}

        is_quota = (
            status_code in (402, 429)
            or "free-models-per-day" in low
            or "free_quota_exhausted" in low
            or "quota_exhausted" in low
            or "rate limit" in low
            or "rate limiting" in low
            or "rate_limited" in low
            or "quota" in low
            or "insufficient_quota" in low
            or "insufficient credits" in low
        )
        if not is_quota:
            return False, False, status_code, msg[:220]

        # SenseNova usa ventana deslizante de 5h (`FREE_QUOTA_EXHAUSTED`): enfriamiento largo en memoria, no agotamiento 24h
        if "free_quota_exhausted" in low:
            return True, False, status_code or 429, msg[:220]

        mistral_req_lim = lower_headers.get("x-ratelimit-limit-req-minute", "")
        if status_code == 429 and mistral_req_lim == "0":
            return True, True, status_code, msg[:220]

        is_rpm_only = (
            status_code == 429
            and (
                "temporarily rate-limited upstream" in low
                or "rate limiting" in low
                or (
                    "provider returned error" in low
                    and "free-models-per-day" not in low
                    and "daily" not in low
                    and "per-day" not in low
                    and "credits" not in low
                )
                or ("upstream" in low and "free-models-per-day" not in low and "daily" not in low)
                or (
                    (bool(mistral_req_lim and mistral_req_lim != "0") or "rate_limited" in low)
                    and "daily" not in low
                    and "per-day" not in low
                    and "free-models-per-day" not in low
                    and "credits" not in low
                    and "month" not in low
                )
                or (
                    ("per-minute" in low or "per minute" in low or "rpm" in low)
                    and "per-day" not in low
                    and "daily" not in low
                    and "free-models-per-day" not in low
                    and "credits" not in low
                    and lower_headers.get("x-ratelimit-remaining", "") != "0"
                )
            )
        )
        return True, (not is_rpm_only), status_code, msg[:220]

    @staticmethod
    def _extract_message_text(msg: Any) -> str:
        """Extrae texto desde `content` o desde campos `reasoning`/`reasoning_content` usados por modelos OpenRouter."""
        if msg is None:
            return ""
        content = getattr(msg, "content", None)
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict) and item.get("text"):
                    parts.append(str(item["text"]))
                elif isinstance(item, str):
                    parts.append(item)
            joined = "\n".join(parts)
            if joined.strip():
                return joined
        elif isinstance(content, str) and content.strip():
            return content

        for attr in ("reasoning", "reasoning_content", "thinking"):
            val = getattr(msg, attr, None)
            if isinstance(val, str) and val.strip():
                return val

        if hasattr(msg, "model_dump"):
            try:
                dump = msg.model_dump()
                for key in ("content", "reasoning", "reasoning_content", "thinking"):
                    val = dump.get(key)
                    if isinstance(val, str) and val.strip():
                        return val
            except Exception:
                pass
        return ""

    def _chat_completion_with_fallback(
        self,
        messages: list[dict[str, Any]],
        temperature: float,
        max_tokens: Optional[int] = None,
        low_reasoning: bool = False,
        json_object: bool = False,
        thinking_level: Optional[str] = None,
    ) -> str:
        """Intenta la llamada con cada modelo configurado en orden y registra usos/cuota."""
        last_err: Optional[Exception] = None
        is_openrouter = "openrouter.ai" in self.base_url
        is_sensenova = "sensenova" in self.base_url.lower()
        base_low = self.base_url.lower()
        for candidate_model in self.models:
            cand_low = candidate_model.lower()
            is_deepseek = "deepseek" in base_low or "deepseek" in cand_low
            is_xiaomi = "xiaomi" in base_low or "mimo" in cand_low
            is_minimax = "minimax" in base_low or "minimax" in cand_low
            if self.tracking_id:
                track_key = self.tracking_id
            elif is_openrouter:
                track_key = f"openrouter:{candidate_model}"
            elif is_sensenova:
                track_key = f"sensenova:{candidate_model}"
            elif "api.mistral.ai" in self.base_url:
                track_key = f"mistral:{candidate_model}"
            else:
                track_key = f"openai_compat:{candidate_model}"

            cur_messages = list(messages)
            cur_max_tokens = int(max_tokens) if max_tokens is not None else None
            t_lvl = str(thinking_level or "").strip().lower()
            if t_lvl in ("minimal", "low"):
                cur_low_reasoning = True
            elif t_lvl in ("medium", "high"):
                cur_low_reasoning = False
            else:
                cur_low_reasoning = bool(low_reasoning)

            for attempt in range(2):
                attempt_started = time.monotonic()
                try:
                    req_kwargs: dict[str, Any] = {
                        "model": candidate_model,
                        "messages": cur_messages,
                        "temperature": temperature,
                    }
                    if cur_max_tokens is not None:
                        req_kwargs["max_tokens"] = int(cur_max_tokens)
                    if is_openrouter:
                        if t_lvl in ("minimal", "low", "medium", "high"):
                            or_eff = "low" if t_lvl == "minimal" else t_lvl
                            req_kwargs["extra_body"] = {"reasoning": {"effort": or_eff}}
                        elif cur_low_reasoning:
                            req_kwargs["extra_body"] = {"reasoning": {"effort": "low"}}
                    elif cur_low_reasoning and is_sensenova:
                        req_kwargs["extra_body"] = {"reasoning_effort": "none"}
                    elif is_xiaomi:
                        if t_lvl == "minimal" or (t_lvl not in ("medium", "high") and (cur_low_reasoning or json_object)):
                            req_kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
                    elif is_deepseek:
                        if t_lvl in ("minimal", "low", "medium", "high"):
                            ds_eff = "low" if t_lvl in ("minimal", "low") else t_lvl
                            req_kwargs["extra_body"] = {"reasoning_effort": ds_eff}
                        elif cur_low_reasoning or json_object:
                            req_kwargs["extra_body"] = {"reasoning_effort": "low"}
                    elif is_minimax and (cur_low_reasoning or t_lvl in ("minimal", "low")):
                        req_kwargs["extra_body"] = {"reasoning_split": True}
                    if json_object and not is_sensenova:
                        req_kwargs["response_format"] = {"type": "json_object"}
                    response = None
                    for _ in range(3):
                        try:
                            response = self.client.chat.completions.create(**req_kwargs)
                            break
                        except Exception as first_exc:
                            code_first = getattr(first_exc, "status_code", None)
                            low_first = str(first_exc).lower()
                            if "response_format" in req_kwargs and (
                                code_first in (400, 422) and ("response_format" in low_first or "json_object" in low_first)
                            ):
                                req_kwargs.pop("response_format", None)
                                continue
                            if "extra_body" in req_kwargs and (
                                code_first == 400
                                or "reasoning" in low_first
                                or "thinking" in low_first
                                or "extra_body" in low_first
                                or "unrecognized" in low_first
                            ):
                                req_kwargs.pop("extra_body", None)
                                continue
                            raise
                    msg_obj = response.choices[0].message
                    raw_content = getattr(msg_obj, "content", None)
                    has_real_content = bool(
                        (isinstance(raw_content, str) and raw_content.strip())
                        or (
                            isinstance(raw_content, list)
                            and any(
                                (isinstance(it, dict) and str(it.get("text") or "").strip())
                                or (isinstance(it, str) and it.strip())
                                for it in raw_content
                            )
                        )
                    )
                    content = self._extract_message_text(msg_obj)
                    reasoning_only_no_json = False
                    if json_object and not has_real_content:
                        stripped = content.strip()
                        if not stripped.startswith("{"):
                            reasoning_only_no_json = True
                        else:
                            try:
                                parsed_probe = json.loads(stripped)
                                if not isinstance(parsed_probe, dict):
                                    reasoning_only_no_json = True
                            except Exception:
                                reasoning_only_no_json = True
                    if content.strip() and not reasoning_only_no_json:
                        usage = getattr(response, "usage", None)
                        p_tok = int(getattr(usage, "prompt_tokens", 0) or 0) if usage else 0
                        c_tok = int(getattr(usage, "completion_tokens", 0) or 0) if usage else 0
                        t_tok = int(getattr(usage, "total_tokens", 0) or 0) if usage else 0
                        cached_tok = 0
                        if usage:
                            pt_details = getattr(usage, "prompt_tokens_details", None)
                            if isinstance(pt_details, dict):
                                raw_cached = pt_details.get("cached_tokens", 0)
                            else:
                                raw_cached = getattr(pt_details, "cached_tokens", 0) if pt_details is not None else 0
                            cached_tok = int(
                                getattr(usage, "prompt_cache_hit_tokens", 0)
                                or (usage.get("prompt_cache_hit_tokens", 0) if isinstance(usage, dict) else 0)
                                or raw_cached
                                or 0
                            )
                        quota_tracker.record_success(
                            track_key,
                            prompt_tokens=p_tok,
                            completion_tokens=c_tok,
                            total_tokens=t_tok,
                            cached_tokens=cached_tok,
                        )
                        return content
                    if reasoning_only_no_json and attempt == 0:
                        attempt_elapsed = time.monotonic() - attempt_started
                        if attempt_elapsed >= self._MAX_RETRY_ELAPSED_S:
                            logger.warning(
                                f"[OpenAICompat] {track_key} tardó {attempt_elapsed:.1f}s en intento 1 solo razonando; "
                                f"omitido reintento interno para permitir AutoFallback."
                            )
                        else:
                            cur_max_tokens = 16384
                            cur_low_reasoning = True
                            t_lvl = "minimal"
                            cur_messages = list(messages) + [
                                {
                                    "role": "user",
                                    "content": "Responde DIRECTAMENTE con el objeto JSON válido sin razonamiento extenso.",
                                }
                            ]
                            logger.info(
                                f"[OpenAICompat] {track_key} devolvió solo razonamiento sin JSON en intento 1; "
                                f"reintentando con max_tokens={cur_max_tokens} y low_reasoning=True (t_lvl=minimal)."
                            )
                            continue
                    empty_detail = (
                        "Contenido vacío (solo razonamiento sin objeto JSON)"
                        if reasoning_only_no_json
                        else "Contenido vacío"
                    )
                    quota_tracker.record_failure(track_key, kind="empty", detail=empty_detail)
                    if reasoning_only_no_json:
                        last_err = ValueError(empty_detail)
                        setattr(last_err, "_gravity_failure_recorded", True)
                    break
                except Exception as e:
                    is_quota, is_daily, status_code, reason = self._classify_openai_error(e)
                    if is_quota:
                        if not is_daily and attempt == 0 and "free_quota_exhausted" not in reason.lower():
                            time.sleep(0.8 if is_openrouter else 1.5)
                            continue
                        quota_tracker.record_failure(track_key, kind="429", detail=reason)
                        last_err = QuotaExhaustedError(
                            model_id=track_key,
                            reason=reason,
                            status_code=status_code,
                            is_daily=is_daily,
                        )
                        setattr(last_err, "_gravity_failure_recorded", True)
                        break
                    low_e = str(e).lower()
                    kind = (
                        "timeout"
                        if ("timed out" in low_e or "timeout" in low_e or isinstance(e, TimeoutError))
                        else ("503" if getattr(e, "status_code", None) in (500, 502, 503, 504) else "error")
                    )
                    quota_tracker.record_failure(track_key, kind=kind, detail=str(e))
                    last_err = e
                    setattr(last_err, "_gravity_failure_recorded", True)
                    break
        if last_err:
            raise last_err
        return ""

    def _check_local_endpoint(self) -> None:
        """Comprueba de forma instantánea si el servidor local loopback está activo o si faltan claves cloud."""
        parsed = urlparse(self.base_url)
        host = parsed.hostname or "localhost"
        if host in ["localhost", "127.0.0.1", "0.0.0.0"]:
            port = parsed.port or (443 if parsed.scheme == "https" else 80)
            target_ip = "127.0.0.1" if host in ["localhost", "0.0.0.0"] else host
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.settimeout(0.2)
                err = s.connect_ex((target_ip, port))
                if err != 0:
                    raise ConnectionRefusedError(
                        f"No hay ningún servidor de IA escuchando en el endpoint local {target_ip}:{port}. "
                        f"Inicia Ollama/LM Studio o configura una clave de API externa en .env."
                    )
        elif "openrouter.ai" in host and (not self.api_key or self.api_key in ["ollama", "not-needed"]):
            raise ConnectionRefusedError("OPENROUTER_API_KEY no está definida en .env.")
        elif "api.mistral.ai" in host and (not self.api_key or self.api_key in ["ollama", "not-needed"]):
            raise ConnectionRefusedError("MISTRAL_API_KEY no está definida en .env.")
        elif "sensenova" in host and (not self.api_key or self.api_key in ["ollama", "not-needed"]):
            raise ConnectionRefusedError("SENSENOVA_API_KEY no está definida en .env.")

    def generate_text(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.1,
        max_tokens: Optional[int] = None,
        low_reasoning: bool = False,
        json_object: bool = False,
        thinking_level: Optional[str] = None,
    ) -> str:
        self._check_local_endpoint()
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        return self._chat_completion_with_fallback(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            low_reasoning=low_reasoning,
            json_object=json_object,
            thinking_level=thinking_level,
        )

    def analyze_image(
        self,
        image_bytes: bytes,
        prompt: str,
        system_prompt: str = "",
        mime_type: str = "image/png",
        temperature: float = 0.1,
        max_tokens: Optional[int] = None,
        low_reasoning: bool = False,
        json_object: bool = False,
    ) -> str:
        self._check_local_endpoint()
        b64 = base64.b64encode(image_bytes).decode("utf-8")
        data_uri = f"data:{mime_type};base64,{b64}"

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        user_content: list[dict[str, Any]] = [
            {"type": "text", "text": prompt},
            {
                "type": "image_url",
                "image_url": {"url": data_uri},
            },
        ]
        messages.append({"role": "user", "content": user_content})

        return self._chat_completion_with_fallback(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            low_reasoning=low_reasoning,
            json_object=json_object,
        )

    @staticmethod
    def _compact_json_schema(model_cls: Type[BaseModel]) -> str:
        """Elimina claves 'title' redundantes y espacios del JSON Schema para ahorrar tokens de entrada."""
        def _strip(node: Any) -> Any:
            if isinstance(node, dict):
                return {k: _strip(v) for k, v in node.items() if k != "title"}
            if isinstance(node, list):
                return [_strip(x) for x in node]
            return node

        cleaned = _strip(model_cls.model_json_schema())
        return json.dumps(cleaned, separators=(",", ":"), ensure_ascii=False)

    def analyze_image_structured(
        self,
        image_bytes: bytes,
        prompt: str,
        response_model: Type[T],
        system_prompt: str = "",
        mime_type: str = "image/png",
        temperature: float = 0.1,
        max_tokens: int = 12288,
        low_reasoning: bool = True,
    ) -> T:
        schema_json = self._compact_json_schema(response_model)
        eff_max_tokens = max(4096, int(max_tokens))
        augmented_prompt = (
            f"{prompt}\n\n"
            f"IMPORTANTE: Debes responder ÚNICAMENTE con un objeto JSON válido que cumpla estrictamente con este JSON Schema:\n"
            f"```json\n{schema_json}\n```\n"
            f"No agregues texto explicativo antes ni después del bloque JSON. Comienza DIRECTAMENTE con `{{` sin preámbulos."
        )
        raw_text = self.analyze_image(
            image_bytes=image_bytes,
            prompt=augmented_prompt,
            system_prompt=system_prompt,
            mime_type=mime_type,
            temperature=temperature,
            max_tokens=eff_max_tokens,
            low_reasoning=low_reasoning,
            json_object=True,
        )
        return self._parse_json_to_model(raw_text, response_model)

    @staticmethod
    def _optimize_image_for_openai_compat(
        img_bytes: bytes,
        mime_type: str,
        max_side: int = 1152,
        quality: int = 85,
    ) -> tuple[bytes, str]:
        """Comprime PNG pesados a JPEG compacto (<=1152px) solo para proveedores OpenAI-compatibles."""
        try:
            from io import BytesIO
            from PIL import Image

            with Image.open(BytesIO(img_bytes)) as raw:
                if raw.mode in ("RGBA", "LA") or (raw.mode == "P" and "transparency" in raw.info):
                    bg = Image.new("RGB", raw.size, (255, 255, 255))
                    rgba = raw.convert("RGBA")
                    bg.paste(rgba, mask=rgba.split()[-1])
                    im = bg
                else:
                    im = raw.convert("RGB")
                w, h = im.size
                if max(w, h) > max_side:
                    scale = max_side / float(max(w, h))
                    im = im.resize(
                        (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                        Image.Resampling.LANCZOS,
                    )
                buf = BytesIO()
                im.save(buf, format="JPEG", quality=quality, optimize=True)
                out_bytes = buf.getvalue()
            if out_bytes and len(out_bytes) < len(img_bytes):
                return out_bytes, "image/jpeg"
        except Exception:
            pass
        return img_bytes, mime_type

    def analyze_images_structured(
        self,
        images: list[tuple[bytes, str]],
        prompt: str,
        response_model: Type[T],
        system_prompt: str = "",
        temperature: float = 0.1,
        max_tokens: int = 12288,
        low_reasoning: bool = True,
        thinking_level: Optional[str] = None,
    ) -> T:
        self._check_local_endpoint()
        schema_json = self._compact_json_schema(response_model)
        eff_max_tokens = max(4096, int(max_tokens))
        augmented_prompt = (
            f"{prompt}\n\n"
            f"IMPORTANTE: Debes responder ÚNICAMENTE con un objeto JSON válido que cumpla estrictamente con este JSON Schema:\n"
            f"```json\n{schema_json}\n```\n"
            f"No agregues texto explicativo antes ni después del bloque JSON. Comienza DIRECTAMENTE con `{{` sin preámbulos."
        )
        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        user_content: list[dict[str, Any]] = [{"type": "text", "text": augmented_prompt}]
        for img_bytes, mt in images:
            opt_bytes, opt_mt = self._optimize_image_for_openai_compat(img_bytes, mt)
            b64 = base64.b64encode(opt_bytes).decode("utf-8")
            user_content.append({"type": "image_url", "image_url": {"url": f"data:{opt_mt};base64,{b64}"}})
        messages.append({"role": "user", "content": user_content})
        raw_text = self._chat_completion_with_fallback(
            messages=messages,
            temperature=temperature,
            max_tokens=eff_max_tokens,
            low_reasoning=low_reasoning,
            json_object=True,
            thinking_level=thinking_level,
        )
        return self._parse_json_to_model(raw_text, response_model)

    def generate_structured(
        self,
        prompt: str,
        response_model: Type[T],
        system_prompt: str = "",
        temperature: float = 0.1,
        max_tokens: int = 12288,
        low_reasoning: bool = True,
        thinking_level: Optional[str] = None,
    ) -> T:
        schema_json = self._compact_json_schema(response_model)
        eff_max_tokens = max(4096, int(max_tokens))
        augmented_prompt = (
            f"{prompt}\n\n"
            f"IMPORTANTE: Responde ÚNICAMENTE con un JSON válido que cumpla con este JSON Schema:\n"
            f"```json\n{schema_json}\n```\n"
            f"Sin comentarios adicionales. Comienza DIRECTAMENTE con `{{` sin preámbulos."
        )
        raw_text = self.generate_text(
            prompt=augmented_prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=eff_max_tokens,
            low_reasoning=low_reasoning,
            json_object=True,
            thinking_level=thinking_level,
        )
        return self._parse_json_to_model(raw_text, response_model)

    @staticmethod
    def _extract_balanced_json_objects(text: str) -> list[str]:
        """Extrae bloques `{...}` balanceados ignorando llaves dentro de cadenas."""
        objs: list[str] = []
        depth = 0
        start = -1
        in_str = False
        esc = False
        for idx, ch in enumerate(text):
            if esc:
                esc = False
                continue
            if ch == "\\" and in_str:
                esc = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if in_str:
                continue
            if ch == "{":
                if depth == 0:
                    start = idx
                depth += 1
            elif ch == "}" and depth > 0:
                depth -= 1
                if depth == 0 and start >= 0:
                    objs.append(text[start : idx + 1])
                    start = -1
        return objs

    @staticmethod
    def _parse_json_to_model(text: str, model_cls: Type[T]) -> T:
        """Extrae y valida JSON desde markdown fences, comas finales o tras bloques reasoning."""
        raw = text.strip()
        fenced_blocks = [m.strip() for m in re.findall(r"```(?:json)?\s*([\s\S]*?)\s*```", raw) if m.strip()]
        candidates: list[str] = list(reversed(fenced_blocks)) + [raw]

        last_err: Optional[Exception] = None
        for cand in candidates:
            no_trail = re.sub(r",\s*([}\]])", r"\1", cand)
            try:
                data = json.loads(no_trail)
                if isinstance(data, list) and len(data) == 1 and isinstance(data[0], dict):
                    data = data[0]
                return model_cls.model_validate(data)
            except (json.JSONDecodeError, ValidationError) as e:
                last_err = e

        for span in reversed(OpenAICompatibleProvider._extract_balanced_json_objects(raw)):
            no_trail = re.sub(r",\s*([}\]])", r"\1", span)
            try:
                data = json.loads(no_trail)
                return model_cls.model_validate(data)
            except (json.JSONDecodeError, ValidationError) as e:
                last_err = e

        logger.warning(f"Fallo al parsear respuesta a {model_cls.__name__}: {last_err}")
        raise ValueError(f"Fallo al parsear respuesta a {model_cls.__name__}: {last_err}\nTexto recibido:\n{text[:500]}")

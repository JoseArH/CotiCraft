from __future__ import annotations

import base64
import json
import logging
import re
import time
import urllib.request
import urllib.error
from typing import Any, Optional, Type, TypeVar
from pydantic import BaseModel, ValidationError

from .base import BaseAIProvider, QuotaExhaustedError
from .quota_tracker import quota_tracker

logger = logging.getLogger("gravity.ai.gemini")
T = TypeVar("T", bound=BaseModel)


class GeminiNativeProvider(BaseAIProvider):
    """Proveedor nativo para Google Gemini REST API (compatible con claves AQ... y AIza...)."""

    supports_native_pdf: bool = True

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.6-flash",
        timeout: float = 120.0,
        tracking_id: str = "",
    ):
        self.api_key = (api_key or "").strip()
        self.model = model
        self.models = [m.strip() for m in model.split(",") if m.strip()] or [model]
        self.timeout = timeout
        self.tracking_id = tracking_id

    @staticmethod
    def _compact_json_schema(model_cls: Type[BaseModel]) -> str:
        """Elimina claves 'title' redundantes e indentación del JSON Schema para ahorrar tokens."""
        def _strip(node: Any) -> Any:
            if isinstance(node, dict):
                return {k: _strip(v) for k, v in node.items() if k != "title"}
            if isinstance(node, list):
                return [_strip(x) for x in node]
            return node

        cleaned = _strip(model_cls.model_json_schema())
        return json.dumps(cleaned, separators=(",", ":"), ensure_ascii=False)

    @staticmethod
    def _gemini_response_schema(model_cls: Type[BaseModel]) -> Optional[dict[str, Any]]:
        """Convierte un Pydantic JSON Schema a un subconjunto compatible con Gemini `responseSchema`.

        Retorna `None` si el esquema contiene objetos dinámicos sin `properties` (p. ej. `Dict[str, Any]`)
        para evitar rechazo 400 de Gemini sobre objetos vacíos.
        """
        raw_schema = model_cls.model_json_schema()
        defs: dict[str, Any] = {}
        for k in ("$defs", "definitions"):
            block = raw_schema.get(k)
            if isinstance(block, dict):
                defs.update(block)

        _DROP_KEYS = {
            "$defs",
            "definitions",
            "$schema",
            "title",
            "default",
            "additionalProperties",
            "examples",
            "exclusiveMinimum",
            "exclusiveMaximum",
            "propertyNames",
            "const",
        }
        has_free_object = False

        def _convert(node: Any, seen_refs: frozenset[str]) -> Any:
            nonlocal has_free_object
            if not isinstance(node, dict):
                return node

            ref = node.get("$ref")
            if isinstance(ref, str):
                ref_name = ref.rsplit("/", 1)[-1]
                if ref_name in seen_refs or ref_name not in defs:
                    has_free_object = True
                    return {"type": "object"}
                return _convert(defs[ref_name], seen_refs | {ref_name})

            any_of = node.get("anyOf") or node.get("oneOf")
            if isinstance(any_of, list):
                non_null = [
                    opt for opt in any_of
                    if not (isinstance(opt, dict) and opt.get("type") == "null")
                ]
                nullable = len(non_null) < len(any_of)
                if len(non_null) == 1:
                    conv = _convert(non_null[0], seen_refs)
                    if isinstance(conv, dict) and nullable:
                        conv["nullable"] = True
                    return conv
                if len(non_null) > 1:
                    # Gemini no soporta uniones arbitrarias `anyOf` con tipos heterogéneos en todas las versiones
                    has_free_object = True
                    return {"type": "string", **({"nullable": True} if nullable else {})}

            out: dict[str, Any] = {}
            for k, v in node.items():
                if k in _DROP_KEYS or k in ("anyOf", "oneOf", "$ref"):
                    continue
                if k == "properties" and isinstance(v, dict):
                    out["properties"] = {
                        pk: _convert(pv, seen_refs) for pk, pv in v.items()
                    }
                elif k == "items":
                    if isinstance(v, dict):
                        out["items"] = _convert(v, seen_refs)
                    elif isinstance(v, list) and v:
                        out["items"] = _convert(v[0], seen_refs)
                else:
                    out[k] = v

            if out.get("type") == "object" and not out.get("properties"):
                has_free_object = True
            return out

        converted = _convert(raw_schema, frozenset())
        if has_free_object or not isinstance(converted, dict) or not converted.get("properties"):
            return None
        return converted

    @staticmethod
    def _thinking_config_for(clean_model: str, thinking_level: Optional[str] = None) -> Optional[dict[str, Any]]:
        """Configura thinkingLevel o thinkingBudget según familia Gemini para equilibrar inteligencia y costo."""
        low = clean_model.lower()
        if low.startswith("gemma-"):
            return None
        if "flash-lite" in low:
            return {"thinkingBudget": 1024}
        if low.startswith("gemini-3") or low.startswith("gemini-4"):
            lvl = (thinking_level or "LOW").strip().upper()
            if lvl in ("MINIMAL", "LOW", "MEDIUM", "HIGH"):
                return {"thinkingLevel": lvl}
            return {"thinkingLevel": "LOW"}
        if low.startswith("gemini-2.5"):
            return {"thinkingBudget": 1024}
        return None

    @staticmethod
    def _thinking_budget_for(clean_model: str, json_mode: bool = False) -> Optional[int]:
        """Compatibilidad: retorna thinkingBudget numérico cuando aplica."""
        low = clean_model.lower()
        if low.startswith("gemma-"):
            return None
        if "flash-lite" in low:
            return 1024
        if low.startswith("gemini-3") or low.startswith("gemini-2.5"):
            return 2048
        return None

    @staticmethod
    def _classify_http_error(status_code: int, body: str) -> tuple[bool, bool, str]:
        """Retorna (es_error_cuota, es_diaria, motivo_legible)."""
        low = body.lower()
        msg = body.strip()
        quota_ids: list[str] = []
        try:
            parsed = json.loads(body)
            err = parsed.get("error", {})
            msg = err.get("message", msg)
            for detail in err.get("details", []):
                for v in detail.get("violations", []):
                    qid = v.get("quotaId", "")
                    if qid:
                        quota_ids.append(qid)
                    qval = v.get("quotaValue")
                    if "perday" in qid.lower() and qval is not None:
                        try:
                            real_rpd = int(str(qval).strip())
                            if real_rpd > 0:
                                from .provider_registry import provider_registry
                                track_id = self.tracking_id or f"gemini:{self.models[0]}"
                                with provider_registry._lock:
                                    provider_registry._set_model_meta_unlocked(track_id, daily_limit=real_rpd)
                                    provider_registry._save_data()
                        except Exception:
                            pass
        except Exception:
            pass

        qids_low = " ".join(quota_ids).lower()
        if status_code == 429:
            is_rpm_only = (
                ("perminute" in qids_low or "perminute" in low or "rpm" in low)
                and "perday" not in qids_low
                and "perday" not in low
                and "rpd" not in low
                and "limit: 0" not in low
            )
            return True, (not is_rpm_only), msg[:220]
        if status_code == 403 and any(k in low for k in ("quota", "billing", "resource_exhausted")):
            return True, True, msg[:220]
        return False, False, msg[:220]

    @staticmethod
    def _max_output_tokens_for(thinking_level: Optional[str]) -> int:
        """Asigna maxOutputTokens dinámico según thinkingLevel porque thoughts y salida comparten límite."""
        lvl_up = str(thinking_level or "").strip().upper()
        if lvl_up == "HIGH":
            return 24576
        if lvl_up == "MEDIUM":
            return 20480
        return 12288

    def _call_generate_content(
        self,
        parts: list[dict[str, Any]],
        system_prompt: str = "",
        temperature: float = 0.1,
        json_mode: bool = False,
        response_schema: Optional[dict[str, Any]] = None,
        thinking_level: Optional[str] = None,
    ) -> str:
        if not self.api_key:
            raise ConnectionRefusedError("GEMINI_API_KEY no está configurada en .env.")

        last_err: Optional[Exception] = None
        for candidate in self.models:
            clean_model = candidate.replace("models/", "").replace("google/", "").replace(":free", "")
            track_key = self.tracking_id or f"gemini:{clean_model}"
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{clean_model}:generateContent?key={self.api_key}"
            is_gemma = clean_model.lower().startswith("gemma-")

            lvl_up = str(thinking_level or "").strip().upper()
            gen_cfg: dict[str, Any] = {
                "temperature": temperature,
                "maxOutputTokens": self._max_output_tokens_for(thinking_level),
            }
            if json_mode and not is_gemma:
                gen_cfg["responseMimeType"] = "application/json"
                if response_schema:
                    gen_cfg["responseSchema"] = response_schema
            t_cfg = self._thinking_config_for(clean_model, thinking_level=thinking_level)
            if t_cfg is not None:
                gen_cfg["thinkingConfig"] = t_cfg

            req_parts = list(parts)
            payload: dict[str, Any] = {
                "contents": [{"role": "user", "parts": req_parts}],
                "generationConfig": gen_cfg,
            }
            if system_prompt:
                if is_gemma and req_parts and "text" in req_parts[0]:
                    req_parts[0] = {**req_parts[0], "text": f"{system_prompt}\n\n{req_parts[0]['text']}"}
                elif not is_gemma:
                    payload["systemInstruction"] = {"parts": [{"text": system_prompt}]}

            if lvl_up == "HIGH":
                eff_timeout = max(float(self.timeout), 200.0)
            elif lvl_up == "MEDIUM":
                eff_timeout = max(float(self.timeout), 160.0)
            else:
                eff_timeout = max(float(self.timeout), 90.0)
            for attempt in range(3):
                raw_body = json.dumps(payload).encode("utf-8")
                req = urllib.request.Request(
                    url,
                    data=raw_body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req, timeout=eff_timeout) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                        candidates = data.get("candidates", [])
                        if candidates:
                            content_parts = candidates[0].get("content", {}).get("parts", [])
                            texts = [
                                p.get("text", "")
                                for p in content_parts
                                if "text" in p and not p.get("thought")
                            ]
                            out = "\n".join(texts).strip()
                            if out:
                                usage = data.get("usageMetadata", {}) or {}
                                p_tok = int(usage.get("promptTokenCount", 0) or 0)
                                cand_tok = int(usage.get("candidatesTokenCount", 0) or 0)
                                thoughts_tok = int(usage.get("thoughtsTokenCount", 0) or 0)
                                cached_tok = int(usage.get("cachedContentTokenCount", 0) or 0)
                                tot_tok = int(usage.get("totalTokenCount", 0) or 0)
                                billed_out = (
                                    max(cand_tok, tot_tok - p_tok)
                                    if tot_tok >= p_tok and tot_tok > 0
                                    else (cand_tok + thoughts_tok)
                                )
                                quota_tracker.record_success(
                                    track_key,
                                    prompt_tokens=p_tok,
                                    completion_tokens=billed_out,
                                    total_tokens=tot_tok or (p_tok + billed_out),
                                    cached_tokens=cached_tok,
                                )
                                return out
                    quota_tracker.record_failure(track_key, kind="empty", detail="Respuesta vacía de Gemini")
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
                        and ("thinking" in low_eb or "thinkingconfig" in low_eb or "thinkingbudget" in low_eb or "thinkinglevel" in low_eb)
                    ):
                        cur_tc = payload["generationConfig"].get("thinkingConfig") or {}
                        if "thinkingLevel" in cur_tc:
                            payload["generationConfig"]["thinkingConfig"] = {"thinkingBudget": 2048}
                        else:
                            payload["generationConfig"].pop("thinkingConfig", None)
                        continue
                    if (
                        e.code == 400
                        and "responseSchema" in payload.get("generationConfig", {})
                        and ("schema" in low_eb or "responseschema" in low_eb)
                    ):
                        payload["generationConfig"].pop("responseSchema", None)
                        continue
                    is_quota, is_daily, reason = self._classify_http_error(e.code, err_body)
                    if is_quota:
                        if not is_daily and attempt == 0:
                            time.sleep(1.2)
                            continue
                        quota_tracker.record_failure(track_key, kind="429", detail=reason or f"HTTP {e.code}")
                        last_err = QuotaExhaustedError(
                            model_id=track_key,
                            reason=reason or f"HTTP {e.code}",
                            status_code=e.code,
                            is_daily=is_daily,
                        )
                        setattr(last_err, "_gravity_failure_recorded", True)
                        break
                    if e.code in (500, 502, 503, 504):
                        if attempt == 0:
                            time.sleep(1.2)
                            continue
                        quota_tracker.record_failure(track_key, kind="503", detail=reason or f"HTTP {e.code}")
                        last_err = e
                        setattr(last_err, "_gravity_failure_recorded", True)
                        break
                    quota_tracker.record_failure(track_key, kind=f"http_{e.code}", detail=reason or f"HTTP {e.code}")
                    last_err = e
                    setattr(last_err, "_gravity_failure_recorded", True)
                    break
                except Exception as e:
                    low_exc = str(e).lower()
                    kind = "timeout" if ("timed out" in low_exc or "timeout" in low_exc or isinstance(e, TimeoutError)) else "error"
                    quota_tracker.record_failure(track_key, kind=kind, detail=str(e))
                    last_err = e
                    setattr(last_err, "_gravity_failure_recorded", True)
                    break

        if last_err:
            raise last_err
        return ""

    def generate_text(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.1,
    ) -> str:
        return self._call_generate_content(
            parts=[{"text": prompt}],
            system_prompt=system_prompt,
            temperature=temperature,
            json_mode=False,
        )

    def analyze_image(
        self,
        image_bytes: bytes,
        prompt: str,
        system_prompt: str = "",
        mime_type: str = "image/png",
        temperature: float = 0.1,
    ) -> str:
        b64 = base64.b64encode(image_bytes).decode("utf-8")
        parts = [
            {"text": prompt},
            {"inlineData": {"mimeType": mime_type, "data": b64}},
        ]
        return self._call_generate_content(
            parts=parts,
            system_prompt=system_prompt,
            temperature=temperature,
            json_mode=False,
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
        schema_json = self._compact_json_schema(response_model)
        augmented_prompt = (
            f"{prompt}\n\n"
            f"IMPORTANTE: Responde ÚNICAMENTE con un objeto JSON válido que cumpla con este JSON Schema:\n"
            f"```json\n{schema_json}\n```"
        )
        b64 = base64.b64encode(image_bytes).decode("utf-8")
        parts = [
            {"text": augmented_prompt},
            {"inlineData": {"mimeType": mime_type, "data": b64}},
        ]
        raw_text = self._call_generate_content(
            parts=parts,
            system_prompt=system_prompt,
            temperature=temperature,
            json_mode=True,
            response_schema=self._gemini_response_schema(response_model),
        )
        return self._parse_json_to_model(raw_text, response_model)

    def analyze_images_structured(
        self,
        images: list[tuple[bytes, str]],
        prompt: str,
        response_model: Type[T],
        system_prompt: str = "",
        temperature: float = 0.1,
        thinking_level: Optional[str] = None,
    ) -> T:
        schema_json = self._compact_json_schema(response_model)
        augmented_prompt = (
            f"{prompt}\n\n"
            f"IMPORTANTE: Responde ÚNICAMENTE con un objeto JSON válido que cumpla con este JSON Schema:\n"
            f"```json\n{schema_json}\n```"
        )
        parts: list[dict[str, Any]] = [{"text": augmented_prompt}]
        for img_bytes, mt in images:
            b64 = base64.b64encode(img_bytes).decode("utf-8")
            parts.append({"inlineData": {"mimeType": mt, "data": b64}})
        raw_text = self._call_generate_content(
            parts=parts,
            system_prompt=system_prompt,
            temperature=temperature,
            json_mode=True,
            response_schema=self._gemini_response_schema(response_model),
            thinking_level=thinking_level,
        )
        return self._parse_json_to_model(raw_text, response_model)

    def generate_structured(
        self,
        prompt: str,
        response_model: Type[T],
        system_prompt: str = "",
        temperature: float = 0.1,
        thinking_level: Optional[str] = None,
    ) -> T:
        schema_json = self._compact_json_schema(response_model)
        augmented_prompt = (
            f"{prompt}\n\n"
            f"IMPORTANTE: Responde ÚNICAMENTE con un objeto JSON válido que cumpla con este JSON Schema:\n"
            f"```json\n{schema_json}\n```"
        )
        raw_text = self._call_generate_content(
            parts=[{"text": augmented_prompt}],
            system_prompt=system_prompt,
            temperature=temperature,
            json_mode=True,
            response_schema=self._gemini_response_schema(response_model),
            thinking_level=thinking_level,
        )
        return self._parse_json_to_model(raw_text, response_model)

    @staticmethod
    def _parse_json_to_model(text: str, model_cls: Type[T]) -> T:
        cleaned = text.strip()
        match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned)
        if match:
            cleaned = match.group(1).strip()
        cleaned_no_trailing = re.sub(r",\s*([}\]])", r"\1", cleaned)
        try:
            parsed = json.loads(cleaned_no_trailing)
            if isinstance(parsed, list) and len(parsed) == 1 and isinstance(parsed[0], dict):
                parsed = parsed[0]
            return model_cls.model_validate(parsed)
        except (json.JSONDecodeError, ValidationError) as e:
            json_candidate = re.search(r"(\{[\s\S]*\}|\[[\s\S]*\])", cleaned_no_trailing)
            if json_candidate:
                try:
                    cand = re.sub(r",\s*([}\]])", r"\1", json_candidate.group(1))
                    parsed_cand = json.loads(cand)
                    if isinstance(parsed_cand, list) and len(parsed_cand) == 1 and isinstance(parsed_cand[0], dict):
                        parsed_cand = parsed_cand[0]
                    return model_cls.model_validate(parsed_cand)
                except Exception:
                    pass
            logger.warning(f"Fallo al parsear respuesta Gemini a {model_cls.__name__}: {e}")
            raise ValueError(f"Fallo al parsear respuesta Gemini a {model_cls.__name__}: {e}\nTexto: {text[:400]}")

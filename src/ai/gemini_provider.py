from __future__ import annotations

import base64
import json
import re
import urllib.request
import urllib.error
from typing import Any, Optional, Type, TypeVar
from pydantic import BaseModel, ValidationError

from .base import BaseAIProvider

T = TypeVar("T", bound=BaseModel)


class GeminiNativeProvider(BaseAIProvider):
    """Proveedor nativo para Google Gemini REST API (compatible con claves AQ... y AIza...)."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.5-flash",
        timeout: float = 30.0,
    ):
        self.api_key = (api_key or "").strip()
        self.model = model
        self.models = [m.strip() for m in model.split(",") if m.strip()] or [model]
        self.timeout = timeout

    def _call_generate_content(
        self,
        parts: list[dict[str, Any]],
        system_prompt: str = "",
        temperature: float = 0.1,
        json_mode: bool = False,
    ) -> str:
        if not self.api_key:
            raise ConnectionRefusedError("GEMINI_API_KEY no está configurada en .env.")

        last_err: Optional[Exception] = None
        for candidate in self.models:
            clean_model = candidate.replace("models/", "").replace("google/", "").replace(":free", "")
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{clean_model}:generateContent?key={self.api_key}"

            payload: dict[str, Any] = {
                "contents": [{"role": "user", "parts": parts}],
                "generationConfig": {
                    "temperature": temperature,
                },
            }
            if json_mode:
                payload["generationConfig"]["responseMimeType"] = "application/json"
            if system_prompt:
                payload["systemInstruction"] = {"parts": [{"text": system_prompt}]}

            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    candidates = data.get("candidates", [])
                    if candidates:
                        content_parts = candidates[0].get("content", {}).get("parts", [])
                        texts = [p.get("text", "") for p in content_parts if "text" in p]
                        out = "\n".join(texts).strip()
                        if out:
                            return out
            except Exception as e:
                last_err = e
                continue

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
        schema_json = json.dumps(response_model.model_json_schema(), indent=2, ensure_ascii=False)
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
        )
        return self._parse_json_to_model(raw_text, response_model)

    def generate_structured(
        self,
        prompt: str,
        response_model: Type[T],
        system_prompt: str = "",
        temperature: float = 0.1,
    ) -> T:
        schema_json = json.dumps(response_model.model_json_schema(), indent=2, ensure_ascii=False)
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
        )
        return self._parse_json_to_model(raw_text, response_model)

    @staticmethod
    def _parse_json_to_model(text: str, model_cls: Type[T]) -> T:
        cleaned = text.strip()
        match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned)
        if match:
            cleaned = match.group(1).strip()
        try:
            return model_cls.model_validate(json.loads(cleaned))
        except (json.JSONDecodeError, ValidationError) as e:
            json_candidate = re.search(r"(\{[\s\S]*\}|\[[\s\S]*\])", cleaned)
            if json_candidate:
                try:
                    return model_cls.model_validate(json.loads(json_candidate.group(1)))
                except Exception:
                    pass
            raise ValueError(f"Fallo al parsear respuesta Gemini a {model_cls.__name__}: {e}\nTexto: {text[:400]}")

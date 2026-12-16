from __future__ import annotations

import base64
import json
import re
from typing import Any, Dict, Optional, Type, TypeVar
import anthropic
from pydantic import BaseModel, ValidationError

from .base import BaseAIProvider, QuotaExhaustedError
from .quota_tracker import quota_tracker

T = TypeVar("T", bound=BaseModel)


class AnthropicProvider(BaseAIProvider):
    """Proveedor para modelos Claude de Anthropic (Claude 3.5 / 3.7 Sonnet)."""

    def __init__(
        self,
        api_key: str,
        model: str = "claude-3-7-sonnet-20250219",
        timeout: float = 120.0,
        tracking_id: str = "",
    ):
        self.client = anthropic.Anthropic(api_key=api_key, timeout=timeout)
        self.model = model
        self.tracking_id = tracking_id or f"anthropic:{model}"

    def _create_message(self, **kwargs) -> str:
        try:
            response = self.client.messages.create(**kwargs)
            usage = getattr(response, "usage", None)
            if usage:
                in_tok = int(getattr(usage, "input_tokens", 0) or 0)
                out_tok = int(getattr(usage, "output_tokens", 0) or 0)
                cached_tok = int(getattr(usage, "cache_read_input_tokens", 0) or 0)
                total_in_tok = in_tok + cached_tok
                quota_tracker.record_success(
                    self.tracking_id,
                    prompt_tokens=total_in_tok,
                    completion_tokens=out_tok,
                    total_tokens=total_in_tok + out_tok,
                    cached_tokens=cached_tok,
                )
            else:
                quota_tracker.record_success(self.tracking_id)
            return response.content[0].text if response.content else ""
        except Exception as e:
            status_code = getattr(e, "status_code", None)
            if status_code in (402, 429) or "rate_limit" in str(e).lower() or "quota" in str(e).lower():
                raise QuotaExhaustedError(
                    model_id=self.tracking_id,
                    reason=str(e)[:220],
                    status_code=status_code,
                    is_daily=True,
                ) from e
            raise

    def generate_text(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.1,
    ) -> str:
        return self._create_message(
            model=self.model,
            max_tokens=4096,
            temperature=temperature,
            system=system_prompt or "Eres un ingeniero mecánico experto en CAD y planos técnicos.",
            messages=[{"role": "user", "content": prompt}],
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
        media_type = mime_type if mime_type in ["image/png", "image/jpeg", "image/webp", "image/gif"] else "image/png"

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": media_type,
                            "data": b64,
                        },
                    },
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        return self._create_message(
            model=self.model,
            max_tokens=4096,
            temperature=temperature,
            system=system_prompt or "Eres un ingeniero mecánico experto en lectura e interpretación de planos.",
            messages=messages,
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
            f"IMPORTANTE: Devuelve EXCLUSIVAMENTE un objeto JSON válido acorde al siguiente esquema:\n"
            f"```json\n{schema_json}\n```\n"
            f"No añadas introducciones ni conclusiones."
        )
        raw_text = self.analyze_image(
            image_bytes=image_bytes,
            prompt=augmented_prompt,
            system_prompt=system_prompt,
            mime_type=mime_type,
            temperature=temperature,
        )
        return self._parse_json_to_model(raw_text, response_model)

    def analyze_images_structured(
        self,
        images: list[tuple[bytes, str]],
        prompt: str,
        response_model: Type[T],
        system_prompt: str = "",
        temperature: float = 0.1,
    ) -> T:
        schema_json = json.dumps(response_model.model_json_schema(), indent=2, ensure_ascii=False)
        augmented_prompt = (
            f"{prompt}\n\n"
            f"IMPORTANTE: Devuelve EXCLUSIVAMENTE un objeto JSON válido acorde al siguiente esquema:\n"
            f"```json\n{schema_json}\n```\n"
            f"No añadas introducciones ni conclusiones."
        )
        content_blocks: list[dict[str, Any]] = []
        for img_bytes, mt in images:
            media_type = mt if mt in ["image/png", "image/jpeg", "image/webp", "image/gif"] else "image/png"
            b64 = base64.b64encode(img_bytes).decode("utf-8")
            content_blocks.append({
                "type": "image",
                "source": {"type": "base64", "media_type": media_type, "data": b64},
            })
        content_blocks.append({"type": "text", "text": augmented_prompt})
        raw_text = self._create_message(
            model=self.model,
            max_tokens=4096,
            temperature=temperature,
            system=system_prompt or "Eres un ingeniero mecánico experto en lectura e interpretación de planos.",
            messages=[{"role": "user", "content": content_blocks}],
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
            f"IMPORTANTE: Devuelve EXCLUSIVAMENTE un objeto JSON válido conforme a este esquema:\n"
            f"```json\n{schema_json}\n```\n"
        )
        raw_text = self.generate_text(
            prompt=augmented_prompt,
            system_prompt=system_prompt,
            temperature=temperature,
        )
        return self._parse_json_to_model(raw_text, response_model)

    @staticmethod
    def _parse_json_to_model(text: str, model_cls: Type[T]) -> T:
        cleaned = text.strip()
        match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned)
        if match:
            cleaned = match.group(1).strip()
        try:
            data = json.loads(cleaned)
            return model_cls.model_validate(data)
        except (json.JSONDecodeError, ValidationError) as e:
            json_candidate = re.search(r"(\{[\s\S]*\}|\[[\s\S]*\])", cleaned)
            if json_candidate:
                try:
                    data = json.loads(json_candidate.group(1))
                    return model_cls.model_validate(data)
                except Exception:
                    pass
            raise ValueError(f"Fallo al parsear respuesta a {model_cls.__name__}: {e}\nTexto:\n{text[:500]}")

from __future__ import annotations

import base64
import json
import re
from typing import Any, Dict, Optional, Type, TypeVar
import anthropic
from pydantic import BaseModel, ValidationError

from .base import BaseAIProvider

T = TypeVar("T", bound=BaseModel)


class AnthropicProvider(BaseAIProvider):
    """Proveedor para modelos Claude de Anthropic (Claude 3.5 / 3.7 Sonnet)."""

    def __init__(
        self,
        api_key: str,
        model: str = "claude-3-7-sonnet-20250219",
        timeout: float = 120.0,
    ):
        self.client = anthropic.Anthropic(api_key=api_key, timeout=timeout)
        self.model = model

    def generate_text(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.1,
    ) -> str:
        response = self.client.messages.create(
            model=self.model,
            max_tokens=4096,
            temperature=temperature,
            system=system_prompt or "Eres un ingeniero mecánico experto en CAD y planos técnicos.",
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text if response.content else ""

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

        response = self.client.messages.create(
            model=self.model,
            max_tokens=4096,
            temperature=temperature,
            system=system_prompt or "Eres un ingeniero mecánico experto en lectura e interpretación de planos.",
            messages=messages,
        )
        return response.content[0].text if response.content else ""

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

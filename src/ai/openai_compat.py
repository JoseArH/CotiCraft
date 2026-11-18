from __future__ import annotations

import base64
import json
import re
import socket
from urllib.parse import urlparse
from typing import Any, Dict, Optional, Type, TypeVar
from openai import OpenAI
from pydantic import BaseModel, ValidationError

from .base import BaseAIProvider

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

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float = 25.0,
    ):
        self.base_url = base_url
        self.api_key = api_key or ""
        self.client = OpenAI(base_url=base_url, api_key=self.api_key or "not-needed", timeout=timeout)
        self.model = model
        self.models = [m.strip() for m in model.split(",") if m.strip()] or [model]

    def _chat_completion_with_fallback(self, messages: list[dict[str, Any]], temperature: float) -> str:
        """Intenta la llamada con cada modelo configurado en orden (ideal para rotación de modelos :free en OpenRouter)."""
        last_err: Optional[Exception] = None
        for candidate_model in self.models:
            try:
                response = self.client.chat.completions.create(
                    model=candidate_model,
                    messages=messages,
                    temperature=temperature,
                )
                content = response.choices[0].message.content or ""
                if content.strip():
                    return content
            except Exception as e:
                last_err = e
                continue
        if last_err:
            raise last_err
        return ""

    def _check_local_endpoint(self) -> None:
        """Comprueba de forma instantánea si el servidor local loopback está activo o si falta clave de OpenRouter."""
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

    def generate_text(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.1,
    ) -> str:
        self._check_local_endpoint()
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        return self._chat_completion_with_fallback(messages=messages, temperature=temperature)

    def analyze_image(
        self,
        image_bytes: bytes,
        prompt: str,
        system_prompt: str = "",
        mime_type: str = "image/png",
        temperature: float = 0.1,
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

        return self._chat_completion_with_fallback(messages=messages, temperature=temperature)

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
            f"IMPORTANTE: Debes responder ÚNICAMENTE con un objeto JSON válido que cumpla estrictamente con este JSON Schema:\n"
            f"```json\n{schema_json}\n```\n"
            f"No agregues texto explicativo antes ni después del bloque JSON."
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
            f"IMPORTANTE: Responde ÚNICAMENTE con un JSON válido que cumpla con este JSON Schema:\n"
            f"```json\n{schema_json}\n```\n"
            f"Sin comentarios adicionales."
        )
        raw_text = self.generate_text(
            prompt=augmented_prompt,
            system_prompt=system_prompt,
            temperature=temperature,
        )
        return self._parse_json_to_model(raw_text, response_model)

    @staticmethod
    def _parse_json_to_model(text: str, model_cls: Type[T]) -> T:
        """Extrae y valida JSON incluso si el modelo incluye markdown backticks."""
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
            raise ValueError(f"Fallo al parsear respuesta a {model_cls.__name__}: {e}\nTexto recibido:\n{text[:500]}")

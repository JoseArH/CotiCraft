from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple, Type, TypeVar
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class QuotaExhaustedError(RuntimeError):
    """Error lanzado cuando un modelo agota su cuota gratuita o límite diario."""

    def __init__(
        self,
        model_id: str,
        reason: str = "",
        status_code: Optional[int] = None,
        is_daily: bool = True,
    ):
        self.model_id = model_id
        self.reason = reason
        self.status_code = status_code
        self.is_daily = is_daily
        super().__init__(f"Cuota agotada para {model_id}: {reason or 'límite alcanzado'}")


class BaseAIProvider(ABC):
    """Interfaz abstracta unificada para los proveedores de IA en la Capa B."""

    supports_native_pdf: bool = False

    @abstractmethod
    def generate_text(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.1,
    ) -> str:
        """Genera una respuesta textual dada una instrucción."""
        pass

    @abstractmethod
    def analyze_image(
        self,
        image_bytes: bytes,
        prompt: str,
        system_prompt: str = "",
        mime_type: str = "image/png",
        temperature: float = 0.1,
    ) -> str:
        """Analiza una imagen o plano y genera texto descriptivo o JSON crudo."""
        pass

    @abstractmethod
    def analyze_image_structured(
        self,
        image_bytes: bytes,
        prompt: str,
        response_model: Type[T],
        system_prompt: str = "",
        mime_type: str = "image/png",
        temperature: float = 0.1,
    ) -> T:
        """Analiza una imagen o plano y devuelve un modelo Pydantic fuertemente tipado."""
        pass

    def analyze_images_structured(
        self,
        images: List[Tuple[bytes, str]],
        prompt: str,
        response_model: Type[T],
        system_prompt: str = "",
        temperature: float = 0.1,
    ) -> T:
        """Analiza múltiples imágenes (ej. lámina completa + recortes con zoom por vista) en una sola pasada."""
        if not images:
            raise ValueError("Se requiere al menos una imagen para analyze_images_structured.")
        return self.analyze_image_structured(
            image_bytes=images[0][0],
            prompt=prompt,
            response_model=response_model,
            system_prompt=system_prompt,
            mime_type=images[0][1],
            temperature=temperature,
        )

    @abstractmethod
    def generate_structured(
        self,
        prompt: str,
        response_model: Type[T],
        system_prompt: str = "",
        temperature: float = 0.1,
    ) -> T:
        """Genera razonamiento o especificación estructurada según un modelo Pydantic."""
        pass

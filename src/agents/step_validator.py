"""Validador ligero de manufacturabilidad y pasos CAD usando modelos gratuitos de baja cuota."""
from __future__ import annotations

import io
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image
from pydantic import BaseModel, Field

from ..ai import _build_provider
from ..ai.base import QuotaExhaustedError
from ..ai.openai_compat import OpenAICompatibleProvider
from ..ai.quota_tracker import quota_tracker
from ..config import DEFAULT_FREE_STEP_VALIDATOR_MODELS, settings

logger = logging.getLogger(__name__)


class StepValidationReport(BaseModel):
    """Reporte compacto de validación por checkpoint (<=512 tokens)."""

    aprobado: bool = Field(description="True solo si la geometría 3D y fabricabilidad coinciden con el plano.")
    defectos_fabricacion: List[str] = Field(
        default_factory=list,
        description="Lista concisa de defectos reales detectados (labios curvos de radio sin cortar, socavados por chaflán sobre pliegue, perforaciones faltantes, medidas erróneas, etc.).",
    )
    paso_sospechoso: Optional[str] = Field(
        default=None,
        description="ID del paso de cad_program donde se origina el defecto o se invalidó la chapa.",
    )
    sugerencia_breve: str = Field(
        default="",
        description="Acción técnica concreta y breve para corregir los pasos o su orden.",
    )
    motor_usado: str = Field(default="", description="Modelo que emitió la validación.")


def _load_resized_png(path: Path, max_side: int = 1200) -> Optional[bytes]:
    if not path or not path.exists():
        return None
    try:
        im = Image.open(path).convert("RGB")
        im.thumbnail((max_side, max_side))
        buf = io.BytesIO()
        im.save(buf, format="PNG", optimize=True)
        return buf.getvalue()
    except Exception:
        return None


def validate_solidcraft_checkpoint(
    blueprint_png: Path,
    render_png: Path,
    step_telemetry: Optional[List[Dict[str, Any]]] = None,
    sheet_invalidated_at_step: Optional[str] = None,
    expected_bbox_mm: Optional[List[float]] = None,
) -> Optional[StepValidationReport]:
    """
    Ejecuta un validador visual + telemétrico rápido sobre un checkpoint de SolidCraft
    usando modelos ligeros gratuitos (respuesta compacta max 512 tokens).
    """
    bp_bytes = _load_resized_png(blueprint_png, max_side=1200)
    rd_bytes = _load_resized_png(render_png, max_side=1200)
    imgs: List[Tuple[bytes, str]] = []
    if bp_bytes:
        imgs.append((bp_bytes, "image/png"))
    if rd_bytes:
        imgs.append((rd_bytes, "image/png"))
    if not imgs:
        return None

    tele_txt = json.dumps(step_telemetry or [], ensure_ascii=False)
    bbox_txt = json.dumps(expected_bbox_mm or [], ensure_ascii=False)
    inv_txt = sheet_invalidated_at_step or "ninguno (chapa desplegable válida)"

    prompt = (
        "Eres un inspector senior de manufactura CAD (chapa metálica y mecanizado).\n"
        "Imágenes adjuntas: (1) plano técnico original; (2) render 2x2 / isométrico real del 3D compilado en SolidCraft.\n"
        f"DIMENSIONES ESPERADAS (mm): {bbox_txt}\n"
        f"PASO QUE INVALIDÓ EL DESPLIEGUE DXF DE CHAPA: {inv_txt}\n"
        f"TELEMETRÍA POR PASO: {tele_txt}\n\n"
        "Revisa de forma estricta estos 5 puntos de fabricabilidad:\n"
        "1. Labios/rebabas curvas de radio sin cortar en el fondo de muescas entre pestañas.\n"
        "2. Socavados o cortes flotantes donde un chaflán diagonal atraviesa el radio de una pestaña.\n"
        "3. Perforaciones faltantes, desplazadas o sin atravesar la pestaña.\n"
        "4. Diferencia visible de forma, altura total exterior (ej. espesor duplicado) o proporciones respecto al plano.\n"
        "5. Pérdida innecesaria del desarrollo plano DXF (`sheet_invalidated_at_step` no nulo cuando la pieza es chapa).\n"
        "Devuelve JSON estricto cumpliendo StepValidationReport. Sé ultra conciso."
    )
    sys_p = "Inspector CAD compacto. Responde exclusivamente JSON válido que cumpla el esquema."

    candidate_models = (
        DEFAULT_FREE_STEP_VALIDATOR_MODELS
        if quota_tracker.is_auto_priority()
        else (settings.active_model_choice,)
    )
    for model_id in candidate_models:
        if model_id == "deterministic:local" or model_id.startswith("ollama:"):
            continue
        has_conflict, _ = quota_tracker.predict_conflict(model_id, estimated_tokens=4000)
        if has_conflict and quota_tracker.is_auto_priority():
            continue
        if ":" not in model_id:
            continue
        prov_name, mod_name = model_id.split(":", 1)
        if prov_name == "sensenova" and not settings.sensenova_api_key.strip():
            continue
        if prov_name == "openrouter" and not settings.openrouter_api_key.strip():
            continue
        if prov_name == "gemini" and not settings.gemini_api_key.strip():
            continue
        if prov_name == "mistral" and not settings.mistral_api_key.strip():
            continue

        try:
            if prov_name == "sensenova":
                base_u = settings.sensenova_base_url
                key_use = settings.sensenova_api_key
            elif prov_name == "openrouter":
                base_u = "https://openrouter.ai/api/v1"
                key_use = settings.openrouter_api_key
            elif prov_name == "mistral":
                base_u = "https://api.mistral.ai/v1"
                key_use = settings.mistral_api_key
            else:
                base_u = ""
                key_use = settings.gemini_api_key
            prov = _build_provider(
                provider_name=prov_name,
                model_name=mod_name,
                base_url=base_u,
                api_key=key_use,
                tracking_id=model_id,
            )
            if isinstance(prov, OpenAICompatibleProvider):
                report = prov.analyze_images_structured(
                    images=imgs,
                    prompt=prompt,
                    response_model=StepValidationReport,
                    system_prompt=sys_p,
                    temperature=0.05,
                    max_tokens=1024,
                )
            else:
                report = prov.analyze_images_structured(
                    images=imgs,
                    prompt=prompt,
                    response_model=StepValidationReport,
                    system_prompt=sys_p,
                    temperature=0.05,
                )
            report.motor_usado = model_id
            return report
        except QuotaExhaustedError as qe:
            if qe.is_daily:
                quota_tracker.mark_exhausted(model_id, reason=qe.reason)
            else:
                quota_tracker.mark_temp_cooldown(model_id, seconds=180.0)
            quota_tracker.record_failure(model_id, kind="429", detail=qe.reason)
            logger.warning(f"[step_validator] Cuota/rate limit en {model_id}: {qe.reason}")
        except Exception as exc:
            quota_tracker.record_failure(model_id, kind="error", detail=str(exc))
            quota_tracker.mark_temp_cooldown(model_id, seconds=90.0)
            logger.warning(f"[step_validator] Falló {model_id}: {exc}")

    return None

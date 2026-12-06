from __future__ import annotations

import contextvars
import logging
import time
from typing import Callable, Literal, Optional, TypeVar

from ..config import AVAILABLE_INTERPRETER_MODELS, settings
from .base import BaseAIProvider, QuotaExhaustedError
from .openai_compat import OpenAICompatibleProvider
from .anthropic_provider import AnthropicProvider
from .gemini_provider import GeminiNativeProvider
from .quota_tracker import quota_tracker

logger = logging.getLogger("gravity.ai")
T = TypeVar("T")

# Timeout por petición fijado por `run_with_model_fallback` según el tipo de tarea (None = default del proveedor)
_REQUEST_TIMEOUT_OVERRIDE: contextvars.ContextVar[Optional[float]] = contextvars.ContextVar(
    "gravity_request_timeout_override", default=None
)


# Callback opcional por petición web para reportar en vivo el modelo exacto elegido por HybridRouter/AutoFallback
_MODEL_SELECTED_HOOK: contextvars.ContextVar[Optional[Callable[[str], None]]] = contextvars.ContextVar(
    "gravity_model_selected_hook", default=None
)


def set_model_selected_hook(hook: Optional[Callable[[str], None]]):
    """Registra un hook en el contexto actual para notificar qué modelo está ejecutando la llamada."""
    return _MODEL_SELECTED_HOOK.set(hook)


def reset_model_selected_hook(token) -> None:
    _MODEL_SELECTED_HOOK.reset(token)


def _notify_model_selected(model_id: str) -> None:
    hook = _MODEL_SELECTED_HOOK.get()
    if hook is not None and model_id:
        try:
            hook(model_id)
        except Exception:
            pass


def _timeout_kwargs(default_timeout: Optional[float] = None) -> dict:
    """Devuelve {'timeout': X} si hay override activo (o default explícito); vacío para usar el del proveedor."""
    ov = _REQUEST_TIMEOUT_OVERRIDE.get()
    if ov is not None and ov > 0:
        return {"timeout": float(ov)}
    if default_timeout is not None:
        return {"timeout": float(default_timeout)}
    return {}


def _build_provider(
    provider_name: str,
    model_name: str,
    base_url: str,
    api_key: str,
    tracking_id: str = "",
) -> BaseAIProvider:
    prov = provider_name.lower().strip()

    if prov == "deterministic" or tracking_id == "deterministic:local":
        raise ConnectionRefusedError("Modo determinista seleccionado por el usuario (sin llamada a IA externa).")

    preset_hint = ""
    rcfg = None
    try:
        from .provider_registry import provider_registry

        lookup_id = tracking_id or f"{prov}:{model_name}"
        rcfg = provider_registry.resolve_model_config(lookup_id)
        if rcfg is not None:
            preset_hint = str(rcfg.get("preset") or "").lower().strip()
            prov = str(rcfg.get("driver") or prov).lower().strip()
            if preset_hint == "sensenova":
                prov = "sensenova"
            model_name = str(rcfg.get("model") or model_name)
            base_url = str(rcfg.get("base_url") or base_url)
            if rcfg.get("api_key") and (not api_key or rcfg.get("api_key_overridden") or rcfg.get("provider_id") != preset_hint):
                api_key = str(rcfg["api_key"])
            tracking_id = lookup_id
    except Exception:
        pass

    if prov in ["gemini", "google"]:
        gkey = settings.gemini_api_key or api_key if not preset_hint or (rcfg and rcfg.get("provider_id") == "gemini" and not rcfg.get("api_key_overridden")) else (api_key or settings.gemini_api_key)
        return GeminiNativeProvider(api_key=gkey, model=model_name, tracking_id=tracking_id, **_timeout_kwargs())

    if prov in ["anthropic", "claude"]:
        akey = api_key or settings.anthropic_api_key
        return AnthropicProvider(api_key=akey, model=model_name, tracking_id=tracking_id, **_timeout_kwargs())

    if prov == "openrouter":
        okey = settings.openrouter_api_key or api_key
        return OpenAICompatibleProvider(
            base_url="https://openrouter.ai/api/v1",
            api_key=okey,
            model=model_name,
            tracking_id=tracking_id,
            **_timeout_kwargs(),
        )

    if prov == "mistral":
        mkey = settings.mistral_api_key or api_key
        return OpenAICompatibleProvider(
            base_url="https://api.mistral.ai/v1",
            api_key=mkey,
            model=model_name,
            tracking_id=tracking_id or f"mistral:{model_name}",
            **_timeout_kwargs(),
        )

    if prov == "sensenova":
        skey = settings.sensenova_api_key or api_key
        surl = settings.sensenova_base_url or base_url or "https://token.sensenova.ai/v1"
        return OpenAICompatibleProvider(
            base_url=surl,
            api_key=skey,
            model=model_name,
            tracking_id=tracking_id or f"sensenova:{model_name}",
            **_timeout_kwargs(105.0),
        )

    if prov == "ollama":
        from .local_ollama import OllamaNativeProvider, local_ollama

        chosen_model = model_name
        if not local_ollama.is_model_installed(chosen_model):
            auto_vis = local_ollama.pick_vision_model()
            if auto_vis:
                chosen_model = auto_vis
        return OllamaNativeProvider(
            model=chosen_model,
            tracking_id=tracking_id or f"ollama:{chosen_model}",
        )

    return OpenAICompatibleProvider(
        base_url=base_url,
        api_key=api_key,
        model=model_name,
        tracking_id=tracking_id,
        **_timeout_kwargs(),
    )


def get_vision_provider() -> BaseAIProvider:
    """Instancia el proveedor de IA para Visión según la selección activa o .env."""
    return _build_provider(
        provider_name=settings.ai_vision_provider,
        model_name=settings.ai_vision_model,
        base_url=settings.ai_vision_base_url,
        api_key=settings.ai_vision_api_key,
        tracking_id=settings.active_model_choice,
    )


def get_reasoning_provider() -> BaseAIProvider:
    """Instancia el proveedor de IA para Razonamiento según la selección activa o .env."""
    return _build_provider(
        provider_name=settings.ai_reasoning_provider,
        model_name=settings.ai_reasoning_model,
        base_url=settings.ai_reasoning_base_url,
        api_key=settings.ai_reasoning_api_key,
        tracking_id=settings.active_model_choice,
    )


def sync_best_model(force_best: bool = True, live_check: bool = True) -> dict | None:
    """Comando para seleccionar la IA más inteligente disponible en el ciclo actual."""
    return quota_tracker.sync_active_model(force_best=force_best, live_check=live_check)


def _is_transient_provider_error(err: Exception) -> bool:
    """Detecta fallos transitorios de red, timeout, 5xx o JSON malformado donde conviene rotar al siguiente modelo."""
    if isinstance(err, (TimeoutError, ConnectionError, ValueError)):
        return True
    status_code = getattr(err, "status_code", None) or getattr(err, "code", None)
    if isinstance(status_code, int) and (status_code >= 500 or status_code in (400, 404, 408, 429)):
        return True
    low = str(err).lower()
    return any(tok in low for tok in ("timed out", "timeout", "bad gateway", "service unavailable", "temporarily", "json", "empty", "connection", "disconnect"))


def run_with_model_fallback(
    role: Literal["vision", "reasoning"],
    fn: Callable[[BaseAIProvider], T],
    max_total_seconds: Optional[float] = None,
    max_transient_rotations: int = 5,
    task_type: Literal[
        "default",
        "fast_read",
        "cad_build",
        "complex_3d",
        "light",
        "audit_visual",
        "constructive_plan",
        "text_repair",
    ] = "default",
    estimated_tokens: int = 8000,
    request_timeout: Optional[float] = None,
    exclude_ids: Optional[set[str]] = None,
) -> T:
    """Ejecuta una llamada de IA con Modo Híbrido opcional y resiliencia SIEMPRE ACTIVA.

    - Con `auto_priority=True` (Modo Híbrido ON): selecciona especialista por etapa
      (`fast_read`/`audit_visual`/`text_repair` -> Flash; `cad_build`/`complex_3d` -> Pro).
    - Con `auto_priority=False` (IA Única): usa la IA seleccionada en todas las etapas.
    - En AMBOS modos, ante error de cuota, timeout, 5xx, JSON vacío o estancamiento (`exclude_ids`),
      rota automáticamente al siguiente modelo disponible sano.
    """
    heavy_task = task_type in ("complex_3d", "cad_build")
    if max_total_seconds is None:
        max_total_seconds = float(settings.ai_total_budget_complex_s) if heavy_task else 120.0
    if request_timeout is None and heavy_task:
        request_timeout = float(settings.ai_timeout_complex_s)

    token = _REQUEST_TIMEOUT_OVERRIDE.set(request_timeout)
    try:
        return _run_with_model_fallback_impl(
            role=role,
            fn=fn,
            max_total_seconds=float(max_total_seconds),
            max_transient_rotations=max_transient_rotations,
            task_type=task_type,
            estimated_tokens=estimated_tokens,
            request_timeout=request_timeout,
            exclude_ids=exclude_ids,
        )
    finally:
        _REQUEST_TIMEOUT_OVERRIDE.reset(token)


def _run_with_model_fallback_impl(
    role: Literal["vision", "reasoning"],
    fn: Callable[[BaseAIProvider], T],
    max_total_seconds: float,
    max_transient_rotations: int,
    task_type: str,
    estimated_tokens: int,
    request_timeout: Optional[float],
    exclude_ids: Optional[set[str]] = None,
) -> T:
    sync_info = quota_tracker.sync_active_model(live_check=False)
    if sync_info:
        logger.info(
            f"[AutoCycle] Reinicio diario / sincronización: {sync_info['previous']} -> {sync_info['active']}"
        )

    started_at = time.monotonic()
    transient_rotations = 0
    tried_ids: set[str] = set(exclude_ids or ())
    heavy_task = task_type in ("complex_3d", "cad_build")
    # Reintento único (por llamada) del mismo modelo con +50% de tiempo tras el primer timeout en tarea pesada
    timeout_retry_used = False
    timeout_retry_target: Optional[str] = None
    initial_choice = settings.active_model_choice
    hybrid_mode_on = quota_tracker.is_auto_priority()
    preferred_provider = (
        initial_choice.split(":", 1)[0].strip().lower()
        if (":" in initial_choice and initial_choice != "deterministic:local" and not initial_choice.startswith("ollama:"))
        else None
    )

    if initial_choice == "deterministic:local" and not hybrid_mode_on:
        raise ConnectionRefusedError("Modo determinista local activo (sin llamada a IA externa).")

    use_task_router = (
        hybrid_mode_on
        and task_type != "default"
        and initial_choice != "deterministic:local"
        and not initial_choice.startswith("ollama:")
    )
    light_tier_task = task_type in (
        "fast_read",
        "light",
        "audit_visual",
        "constructive_plan",
        "text_repair",
        "cad_build",
        "complex_3d",
    )
    forced_permanent_switch = False
    vision_only_delegation = False
    require_vision = role == "vision"

    def _next_for_route(after_id: str, exclude: set[str]) -> Optional[dict]:
        if use_task_router:
            cands = quota_tracker.select_candidates_for_task(
                task_type=task_type,
                estimated_tokens=estimated_tokens,
                exclude_ids=exclude,
                live_check=False,
                preferred_provider=preferred_provider,
                require_vision=require_vision,
            )
            if cands:
                return cands[0]
        return quota_tracker.find_next_available_model(
            exclude_ids=exclude,
            after_id=after_id,
            live_check=False,
            require_vision=require_vision,
        )

    def _classify_err_kind(err: Exception) -> str:
        code = getattr(err, "status_code", None) or getattr(err, "code", None)
        low = str(err).lower()
        if isinstance(err, TimeoutError) or "timed out" in low or "timeout" in low:
            return "timeout"
        if code in (500, 502, 503, 504) or "service unavailable" in low or "high demand" in low:
            return "503"
        if code == 429 or "rate" in low or "quota" in low:
            return "429"
        if "json" in low or isinstance(err, ValueError):
            return "json_err"
        return "error"

    try:
        # Con Modo Híbrido ON, elige especialista para esta etapa (respetando proveedor elegido y capacidad visual)
        if use_task_router:
            first_cands = quota_tracker.select_candidates_for_task(
                task_type=task_type,
                estimated_tokens=estimated_tokens,
                exclude_ids=tried_ids,
                live_check=False,
                preferred_provider=preferred_provider,
                require_vision=require_vision,
            )
            if first_cands and first_cands[0]["id"] != "deterministic:local":
                if first_cands[0]["id"] != settings.active_model_choice:
                    logger.info(
                        f"[HybridRouter] task={task_type} (~{estimated_tokens} tok) -> {first_cands[0]['id']}"
                    )
                    settings.set_active_choice(first_cands[0]["id"])
        elif initial_choice in tried_ids:
            # Resiliencia ante bucle infinito: aunque Modo Híbrido esté OFF, salta si el modelo quedó estancado
            alt_first = _next_for_route(after_id=initial_choice, exclude=tried_ids)
            if alt_first and alt_first["id"] != "deterministic:local":
                logger.info(f"[LoopBreaker] {initial_choice} excluido por estancamiento -> {alt_first['id']}")
                settings.set_active_choice(alt_first["id"])

        for _ in range(len(AVAILABLE_INTERPRETER_MODELS) + 4):
            elapsed_s = time.monotonic() - started_at
            if elapsed_s >= max_total_seconds and tried_ids:
                raise ConnectionRefusedError(
                    f"Corte rápido tras {elapsed_s:.1f}s intentando múltiples modelos IA sin éxito."
                )

            current_id = settings.active_model_choice

            # Verificación de disponibilidad + prevención de conflictos (resiliencia siempre activa)
            conflict_hit = False
            conflict_reason = ""
            if current_id != "deterministic:local":
                cur_cat_item = settings.get_catalog_item(current_id)
                if cur_cat_item is None and not current_id.startswith("ollama:"):
                    conflict_hit = True
                    conflict_reason = "Modelo no habilitado en la selección activa"
                elif (
                    require_vision
                    and cur_cat_item is not None
                    and cur_cat_item.get("supports_vision") is False
                ):
                    alt_vis = _next_for_route(after_id=current_id, exclude=tried_ids | {current_id})
                    if (
                        alt_vis
                        and alt_vis.get("id") != "deterministic:local"
                        and alt_vis.get("supports_vision", True) is not False
                    ):
                        conflict_hit = True
                        vision_only_delegation = True
                        conflict_reason = "Modelo solo texto (sin visión de imágenes); delegando a modelo multimodal"
                if not conflict_hit:
                    if current_id in tried_ids:
                        conflict_hit = True
                        conflict_reason = "Modelo excluido por bucle o intento previo"
                    elif quota_tracker.is_exhausted(current_id) or quota_tracker.is_in_cooldown(current_id):
                        conflict_hit = True
                        conflict_reason = "Cuota diaria agotada o enfriamiento temporal"
                    elif hybrid_mode_on and not current_id.startswith("ollama:"):
                        has_conf, c_reason = quota_tracker.predict_conflict(current_id, estimated_tokens=estimated_tokens)
                        if has_conf:
                            alt = _next_for_route(after_id=current_id, exclude=tried_ids | {current_id})
                            if alt and alt["id"] != "deterministic:local":
                                conflict_hit = True
                                conflict_reason = f"Anti-conflicto predictivo ({c_reason})"

            if conflict_hit:
                tried_ids.add(current_id)
                next_item = _next_for_route(after_id=current_id, exclude=tried_ids)
                if not next_item:
                    raise QuotaExhaustedError(current_id, reason="Todos los modelos disponibles agotaron su cuota hoy.")
                if current_id == initial_choice and not use_task_router and not vision_only_delegation:
                    forced_permanent_switch = True
                settings.set_active_choice(next_item["id"])
                quota_tracker.record_auto_switch(
                    from_id=current_id,
                    to_id=next_item["id"],
                    reason=conflict_reason,
                )
                logger.info(f"[AutoFallback] {current_id} ({conflict_reason}) → cambiando a {next_item['id']}")
                current_id = next_item["id"]

            if current_id == "deterministic:local":
                raise ConnectionRefusedError("Modo determinista local activo (sin llamada a IA externa).")

            # Timeout efectivo de esta petición: base por tarea (+50% si es el reintento tras timeout),
            # acotado al presupuesto restante para no exceder `max_total_seconds`.
            if request_timeout:
                remaining_s = max_total_seconds - (time.monotonic() - started_at)
                min_useful_s = min(45.0, request_timeout * 0.35)
                if tried_ids and remaining_s < min_useful_s:
                    raise ConnectionRefusedError(
                        f"Corte rápido: presupuesto restante insuficiente ({remaining_s:.0f}s de {max_total_seconds:.0f}s) "
                        f"tras intentar {len(tried_ids)} modelo(s) IA."
                    )
                eff_timeout = request_timeout * (1.5 if timeout_retry_target == current_id else 1.0)
                eff_timeout = max(30.0, min(eff_timeout, remaining_s))
                _REQUEST_TIMEOUT_OVERRIDE.set(eff_timeout)

            _notify_model_selected(current_id)
            provider = get_vision_provider() if role == "vision" else get_reasoning_provider()
            try:
                return fn(provider)
            except QuotaExhaustedError as qe:
                low_q = (qe.reason or "").lower()
                if qe.is_daily:
                    quota_tracker.mark_exhausted(current_id, reason=qe.reason)
                elif "free_quota_exhausted" in low_q:
                    quota_tracker.mark_temp_cooldown(current_id, seconds=1800.0)
                else:
                    quota_tracker.mark_temp_cooldown(current_id, seconds=180.0)
                if not getattr(qe, "_gravity_failure_recorded", False):
                    quota_tracker.record_failure(current_id, kind="429", detail=qe.reason)
                tried_ids.add(current_id)
                if (time.monotonic() - started_at) >= max_total_seconds:
                    raise ConnectionRefusedError(
                        f"Corte rápido por límite de tiempo ({max_total_seconds:.0f}s) tras cuota en {current_id}: {qe.reason}"
                    ) from qe
                next_item = _next_for_route(after_id=current_id, exclude=tried_ids)
                if not next_item:
                    raise
                if current_id == initial_choice and not use_task_router:
                    forced_permanent_switch = True
                settings.set_active_choice(next_item["id"])
                quota_tracker.record_auto_switch(
                    from_id=current_id,
                    to_id=next_item["id"],
                    reason=qe.reason,
                )
                logger.warning(
                    f"[AutoFallback] Cuota agotada/limitada en {current_id} ({qe.reason}). "
                    f"Cambiando automáticamente a {next_item['id']}."
                )
                if next_item["id"] == "deterministic:local":
                    raise ConnectionRefusedError(
                        "Cuota agotada; se activó automáticamente el motor determinista local."
                    ) from qe
            except Exception as err:
                if not _is_transient_provider_error(err):
                    raise
                err_kind = _classify_err_kind(err)
                elapsed_now = time.monotonic() - started_at
                timeout_retry_target = None

                # Timeout en tarea pesada: suele deberse al tamaño de la respuesta, no a la salud del modelo.
                # Reintenta UNA vez el mismo modelo con +50% de tiempo si el presupuesto lo permite.
                if (
                    heavy_task
                    and err_kind == "timeout"
                    and request_timeout
                    and not timeout_retry_used
                    and (max_total_seconds - elapsed_now) >= request_timeout * 1.5 + 30.0
                ):
                    timeout_retry_used = True
                    timeout_retry_target = current_id
                    quota_tracker.record_failure(current_id, kind="timeout_heavy", detail=str(err))
                    logger.warning(
                        f"[AutoFallback] Timeout en {current_id} con tarea pesada ({task_type}, {elapsed_now:.0f}s). "
                        f"Reintentando el mismo modelo con {request_timeout * 1.5:.0f}s de margen."
                    )
                    continue

                transient_rotations += 1
                if heavy_task and err_kind == "timeout":
                    # Sin enfriamiento forzado: el modelo puede seguir sirviendo tareas livianas
                    if not getattr(err, "_gravity_failure_recorded", False):
                        quota_tracker.record_failure(current_id, kind="timeout_heavy", detail=str(err))
                else:
                    if not getattr(err, "_gravity_failure_recorded", False):
                        quota_tracker.record_failure(current_id, kind=err_kind, detail=str(err))
                    if not quota_tracker.is_in_cooldown(current_id):
                        quota_tracker.mark_temp_cooldown(current_id, seconds=120.0)
                tried_ids.add(current_id)
                if transient_rotations >= max_transient_rotations or elapsed_now >= max_total_seconds:
                    raise ConnectionRefusedError(
                        f"Corte rápido tras {transient_rotations} fallos transitorios ({elapsed_now:.1f}s); último en {current_id}: {str(err)[:120]}"
                    ) from err
                next_item = _next_for_route(after_id=current_id, exclude=tried_ids)
                if not next_item:
                    raise
                if current_id == initial_choice and not use_task_router:
                    forced_permanent_switch = True
                settings.set_active_choice(next_item["id"])
                quota_tracker.record_auto_switch(
                    from_id=current_id,
                    to_id=next_item["id"],
                    reason=f"Error transitorio: {str(err)[:180]}",
                )
                logger.warning(
                    f"[AutoFallback] Fallo transitorio en {current_id} ({str(err)[:140]}). "
                    f"Rotando a {next_item['id']}."
                )
                if next_item["id"] == "deterministic:local":
                    raise ConnectionRefusedError(
                        f"Todos los modelos de IA fallaron temporalmente ({str(err)[:120]})."
                    ) from err

        raise QuotaExhaustedError(settings.active_model_choice, reason="No hay más modelos disponibles para respaldo.")
    finally:
        # Si fue un salto inteligente entre etapas (Salto automático ON) o delegación puntual solo-visión y la IA elegida sigue sana, restaurarla
        if (
            ((light_tier_task and use_task_router) or vision_only_delegation)
            and not forced_permanent_switch
            and initial_choice != "deterministic:local"
            and settings.active_model_choice != initial_choice
            and not quota_tracker.is_exhausted(initial_choice)
        ):
            try:
                settings.set_active_choice(initial_choice)
            except ValueError:
                pass

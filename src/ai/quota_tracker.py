from __future__ import annotations

import argparse
import contextlib
import contextvars
import json
import socket
import sys
import threading
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from ..config import (
    AVAILABLE_INTERPRETER_MODELS,
    DEFAULT_OPENROUTER_FREE_CAD_CODER,
    LEGACY_MODEL_ALIASES,
    settings,
)

_DEFAULT_STATE_PATH = Path(__file__).resolve().parent.parent.parent / "logs" / "model_usage.json"
_ADAPTIVE_TIERS = [20, 50, 100, 250, 500, 1000, 1500]
_ACTIVE_PROJECT_USAGE: contextvars.ContextVar[Optional[dict[str, Any]]] = contextvars.ContextVar(
    "gravity_active_project_usage", default=None
)


def begin_project_usage_tracking(
    project_id: Optional[str] = None,
    work_dir: Optional[Path | str] = None,
) -> tuple[contextvars.Token, dict[str, Any]]:
    ctx: dict[str, Any] = {
        "project_id": project_id or "",
        "work_dir": str(work_dir) if work_dir else "",
        "events": [],
    }
    tok = _ACTIVE_PROJECT_USAGE.set(ctx)
    return tok, ctx


def bind_and_flush_project_usage(ctx: Optional[dict[str, Any]], project_id: str, work_dir: Path | str) -> None:
    if not ctx or not project_id:
        return
    ctx["project_id"] = project_id
    ctx["work_dir"] = str(work_dir)
    events = list(ctx.get("events") or [])
    if events:
        ctx["events"].clear()
        try:
            from ..web.projects import ProjectStore

            store = ProjectStore(Path(work_dir))
            for ev in events:
                store.record_ai_usage(
                    project_id=project_id,
                    model_id=ev["model_id"],
                    prompt_tokens=ev["prompt_tokens"],
                    completion_tokens=ev["completion_tokens"],
                    total_tokens=ev["total_tokens"],
                    cost_usd=ev["cost_usd"],
                )
        except Exception:
            pass


def end_project_usage_tracking(tok: contextvars.Token) -> None:
    _ACTIVE_PROJECT_USAGE.reset(tok)


@contextlib.contextmanager
def track_project_usage(project_id: Optional[str] = None, work_dir: Optional[Path | str] = None):
    tok, ctx = begin_project_usage_tracking(project_id=project_id, work_dir=work_dir)
    try:
        yield ctx
    finally:
        end_project_usage_tracking(tok)


class ModelQuotaTracker:
    """Registra usos diarios, consumo de tokens, rotación automática y reinicio por día."""

    def __init__(self, state_path: Optional[Path | str] = None):
        self.state_path = Path(state_path) if state_path else _DEFAULT_STATE_PATH
        self._lock = threading.Lock()
        self._ollama_cache: tuple[float, bool] = (0.0, False)
        self._temp_cooldowns: dict[str, tuple[str, float]] = {}
        self._recent_calls: dict[str, list[tuple[float, int]]] = {}
        self._health_events: dict[str, list[tuple[float, str]]] = {}
        self._needs_sync_best = True
        self._state: dict[str, Any] = self._load_or_init()

    @staticmethod
    def _active_catalog() -> list[dict[str, Any]]:
        try:
            from .provider_registry import provider_registry

            cat = provider_registry.get_active_catalog()
            if cat:
                return cat
        except Exception:
            pass
        return list(AVAILABLE_INTERPRETER_MODELS)

    @classmethod
    def _catalog_item_for(cls, model_id: str) -> Optional[dict[str, Any]]:
        resolved = LEGACY_MODEL_ALIASES.get(model_id, model_id)
        for item in cls._active_catalog():
            if item["id"] == resolved:
                return item
        for item in AVAILABLE_INTERPRETER_MODELS:
            if item["id"] == resolved:
                return item
        return None

    def _prune_windows_unlocked(self, now: float) -> None:
        cutoff_rate = now - 60.0
        for mid in list(self._recent_calls.keys()):
            kept = [(ts, toks) for ts, toks in self._recent_calls[mid] if ts >= cutoff_rate]
            if kept:
                self._recent_calls[mid] = kept
            else:
                self._recent_calls.pop(mid, None)

        cutoff_health = now - 900.0
        for mid in list(self._health_events.keys()):
            kept_h = [(ts, kind) for ts, kind in self._health_events[mid] if ts >= cutoff_health]
            if kept_h:
                self._health_events[mid] = kept_h
            else:
                self._health_events.pop(mid, None)

    def _compute_health_score_unlocked(self, resolved_id: str, now: float) -> float:
        self._prune_windows_unlocked(now)
        score = 1.0
        penalties = {
            "503": 0.35,
            "timeout": 0.35,
            "429": 0.30,
            "json_err": 0.25,
            "empty": 0.25,
            "error": 0.25,
        }
        for _, kind in self._health_events.get(resolved_id, []):
            if kind == "ok":
                score = min(1.0, score + 0.15)
            else:
                score = max(0.0, score - penalties.get(kind, 0.25))
        return round(score, 2)

    def _get_rate_window_unlocked(self, resolved_id: str, now: float) -> tuple[int, int]:
        self._prune_windows_unlocked(now)
        calls = self._recent_calls.get(resolved_id, [])
        return len(calls), sum(toks for _, toks in calls)

    def get_rate_window(self, model_id: str) -> tuple[int, int]:
        """Retorna (llamadas_en_60s, tokens_en_60s) para control preventivo RPM/TPM."""
        resolved = self._resolve_id(model_id)
        with self._lock:
            return self._get_rate_window_unlocked(resolved, time.monotonic())

    def get_health_score(self, model_id: str) -> float:
        """Retorna puntuación de salud en [0.0, 1.0] según ventana de últimos 15 minutos."""
        resolved = self._resolve_id(model_id)
        with self._lock:
            return self._compute_health_score_unlocked(resolved, time.monotonic())

    def record_failure(self, model_id: str, kind: str = "error", detail: str = "") -> float:
        """Registra un fallo reciente y aplica cooldown adaptativo si hay degradación."""
        if not model_id or model_id == "deterministic:local":
            return 1.0
        resolved = self._resolve_id(model_id)
        now = time.monotonic()
        with self._lock:
            self._ensure_today()
            self._prune_windows_unlocked(now)
            events = self._health_events.setdefault(resolved, [])
            events.append((now, (kind or "error").lower()))
            recent_bad = sum(1 for _, k in events if k != "ok")
            score = self._compute_health_score_unlocked(resolved, now)
            if kind in ("503", "timeout", "429") or recent_bad >= 2:
                cd_s = 60.0 if recent_bad <= 1 else (180.0 if recent_bad == 2 else 300.0)
                cur_item = self._temp_cooldowns.get(resolved)
                new_dl = now + cd_s
                if not cur_item or cur_item[1] < new_dl:
                    self._temp_cooldowns[resolved] = (self._today_str(), new_dl)
            return score

    @staticmethod
    def _today_str() -> str:
        return datetime.now().strftime("%Y-%m-%d")

    @staticmethod
    def _resolve_id(model_id: str) -> str:
        return LEGACY_MODEL_ALIASES.get(model_id, model_id)

    @staticmethod
    def _is_openrouter_free_id(model_id: str) -> bool:
        resolved = LEGACY_MODEL_ALIASES.get(model_id, model_id)
        for item in AVAILABLE_INTERPRETER_MODELS:
            if item["id"] == resolved:
                return bool(item.get("provider") == "openrouter" and item.get("free"))
        return resolved.startswith("openrouter:") and resolved.endswith(":free")

    @staticmethod
    def _all_openrouter_free_ids() -> list[str]:
        seen: list[str] = []
        for item in AVAILABLE_INTERPRETER_MODELS:
            if item.get("provider") == "openrouter" and item.get("free") and item["id"] not in seen:
                seen.append(item["id"])
        for coder_m in DEFAULT_OPENROUTER_FREE_CAD_CODER:
            cid = f"openrouter:{coder_m}"
            if cid not in seen:
                seen.append(cid)
        return seen

    def _default_limit_for(self, model_id: str) -> Optional[int]:
        resolved = self._resolve_id(model_id)
        if self._is_openrouter_free_id(resolved):
            st = getattr(self, "_state", None) or {}
            shared_lim = st.get("openrouter_shared_limit")
            if not (isinstance(shared_lim, int) and shared_lim > 0):
                acct = st.get("openrouter_account")
                if isinstance(acct, dict) and isinstance(acct.get("limit"), int) and acct["limit"] > 0:
                    shared_lim = acct["limit"]
            if isinstance(shared_lim, int) and shared_lim > 0:
                return shared_lim
            return 50
        for item in self._active_catalog():
            if item["id"] == resolved:
                return item.get("daily_limit")
        for item in AVAILABLE_INTERPRETER_MODELS:
            if item["id"] == resolved:
                return item.get("daily_limit")
        return None

    def _fresh_day_state(
        self,
        today: str,
        shared_or_limit: Optional[int] = None,
        prev_or_account: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        acct_reset = None
        if isinstance(prev_or_account, dict) and prev_or_account.get("ok"):
            acct_reset = {
                **prev_or_account,
                "used": 0,
                "remaining": shared_or_limit if shared_or_limit else prev_or_account.get("limit"),
            }
        return {
            "date": today,
            "auto_priority": True,
            "models": {},
            "last_auto_switch": None,
            "openrouter_shared_limit": shared_or_limit,
            "openrouter_account": acct_reset,
            "last_daily_reset": datetime.now().isoformat(timespec="seconds"),
        }

    def _load_or_init(self) -> dict[str, Any]:
        today = self._today_str()
        stale_day = False
        if self.state_path.exists():
            try:
                data = json.loads(self.state_path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("date") == today and isinstance(data.get("models"), dict):
                    data.setdefault("auto_priority", True)
                    data.setdefault("last_auto_switch", None)
                    data.setdefault("openrouter_shared_limit", None)
                    data.setdefault("openrouter_account", None)
                    data.setdefault("last_daily_reset", None)
                    cur_entry = (data.get("models") or {}).get(self._resolve_id(settings.active_model_choice)) or {}
                    self._needs_sync_best = bool(
                        settings.active_model_choice == "deterministic:local" or cur_entry.get("exhausted")
                    )
                    return data
                if isinstance(data, dict) and data.get("date") and data.get("date") != today:
                    stale_day = True
            except Exception:
                pass
        self._needs_sync_best = bool(stale_day or settings.active_model_choice == "deterministic:local")
        return self._fresh_day_state(today)

    def _ensure_today(self) -> bool:
        """Reinicia contadores si cambió el día. Retorna True si hubo reinicio."""
        today = self._today_str()
        if self._state.get("date") != today:
            acct = self._state.get("openrouter_account")
            shared_lim = self._state.get("openrouter_shared_limit")
            if shared_lim is None and isinstance(acct, dict) and isinstance(acct.get("limit"), int):
                shared_lim = acct.get("limit")
            self._state = self._fresh_day_state(today, shared_or_limit=shared_lim, prev_or_account=acct)
            self._needs_sync_best = True
            self._save()
            return True
        return False

    def _save(self) -> None:
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            self.state_path.write_text(
                json.dumps(self._state, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        except Exception:
            pass

    def _ensure_entry(self, model_id: str) -> dict[str, Any]:
        resolved = self._resolve_id(model_id)
        models = self._state.setdefault("models", {})
        if resolved not in models:
            models[resolved] = {
                "used": 0,
                "limit": self._default_limit_for(resolved),
                "exhausted": False,
                "exhausted_reason": "",
                "tokens_used": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "last_tokens": 0,
                "last_updated": "",
            }
        else:
            default_lim = self._default_limit_for(resolved)
            if default_lim is not None and models[resolved].get("limit") != default_lim:
                models[resolved]["limit"] = default_lim
        return models[resolved]

    def current_date(self) -> str:
        with self._lock:
            self._ensure_today()
            return str(self._state.get("date", self._today_str()))

    def is_auto_priority(self) -> bool:
        with self._lock:
            self._ensure_today()
            return bool(self._state.get("auto_priority", True))

    def set_auto_priority(self, enabled: bool, sync_to_best: bool = False) -> None:
        with self._lock:
            self._ensure_today()
            self._state["auto_priority"] = bool(enabled)
            self._needs_sync_best = bool(enabled and sync_to_best)
            self._save()

    def reset_daily_counters(self) -> dict[str, Any]:
        """Reinicia manualmente los contadores diarios y restaura la prioridad al modelo #1."""
        with self._lock:
            acct = self._state.get("openrouter_account")
            shared_lim = self._state.get("openrouter_shared_limit")
            if shared_lim is None and isinstance(acct, dict) and isinstance(acct.get("limit"), int):
                shared_lim = acct.get("limit")
            self._state = self._fresh_day_state(self._today_str(), shared_or_limit=shared_lim, prev_or_account=acct)
            self._temp_cooldowns.clear()
            self._recent_calls.clear()
            self._health_events.clear()
            self._needs_sync_best = True
            self._save()
        return self.sync_active_model(force_best=True) or {"active": settings.active_model_choice}

    def record_success(
        self,
        model_id: str,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: int = 0,
        cached_tokens: int = 0,
    ) -> None:
        """Registra un uso exitoso y los tokens consumidos por la llamada."""
        if not model_id:
            return
        now_iso = datetime.now().isoformat(timespec="seconds")
        now_mono = time.monotonic()
        with self._lock:
            self._ensure_today()
            resolved = self._resolve_id(model_id)
            entry = self._ensure_entry(resolved)
            entry["used"] = int(entry.get("used", 0)) + 1
            entry["exhausted"] = False
            entry["exhausted_reason"] = ""

            call_tokens = int(total_tokens or (prompt_tokens + completion_tokens))
            if call_tokens > 0:
                entry["tokens_used"] = int(entry.get("tokens_used", 0)) + call_tokens
                entry["prompt_tokens"] = int(entry.get("prompt_tokens", 0)) + int(prompt_tokens)
                entry["completion_tokens"] = int(entry.get("completion_tokens", 0)) + int(completion_tokens)
                entry["last_tokens"] = call_tokens

            self._prune_windows_unlocked(now_mono)
            self._recent_calls.setdefault(resolved, []).append((now_mono, max(1, call_tokens)))
            self._health_events.setdefault(resolved, []).append((now_mono, "ok"))

            cur_limit = entry.get("limit")
            if cur_limit is not None and entry["used"] > int(cur_limit):
                next_tier = next((t for t in _ADAPTIVE_TIERS if t >= entry["used"]), entry["used"] + 25)
                entry["limit"] = next_tier

            entry["last_updated"] = now_iso

            if self._is_openrouter_free_id(resolved):
                shared_used = int(entry["used"])
                shared_lim = entry.get("limit")
                for oid in self._all_openrouter_free_ids():
                    if oid == resolved:
                        continue
                    other = self._ensure_entry(oid)
                    other["used"] = max(shared_used, int(other.get("used", 0)))
                    if shared_lim is not None:
                        other["limit"] = shared_lim
                    elif other.get("limit") is not None and other["used"] > int(other["limit"]):
                        other["limit"] = next((t for t in _ADAPTIVE_TIERS if t >= other["used"]), other["used"] + 25)
                    other["last_updated"] = now_iso
                acct = self._state.get("openrouter_account")
                if isinstance(acct, dict) and acct.get("ok") and isinstance(acct.get("limit"), int):
                    acct["used"] = shared_used
                    acct["remaining"] = max(0, int(acct["limit"]) - shared_used)

            self._save()

        # Registrar tokens y costo en USD en el proyecto activo si existe contexto
        p_ctx = _ACTIVE_PROJECT_USAGE.get()
        if p_ctx is not None:
            try:
                from .provider_registry import provider_registry

                cost_usd = provider_registry.estimate_call_cost_usd(
                    resolved,
                    prompt_tokens=int(prompt_tokens or 0),
                    completion_tokens=int(completion_tokens or 0),
                    total_tokens=call_tokens,
                    cached_tokens=int(cached_tokens or 0),
                )
            except Exception:
                cost_usd = 0.0
            pid = str(p_ctx.get("project_id") or "")
            wdir = str(p_ctx.get("work_dir") or settings.work_dir)
            if pid:
                try:
                    from ..web.projects import ProjectStore

                    ProjectStore(Path(wdir)).record_ai_usage(
                        project_id=pid,
                        model_id=resolved,
                        prompt_tokens=int(prompt_tokens or 0),
                        completion_tokens=int(completion_tokens or 0),
                        total_tokens=call_tokens,
                        cost_usd=cost_usd,
                    )
                except Exception:
                    pass
            else:
                p_ctx.setdefault("events", []).append({
                    "model_id": resolved,
                    "prompt_tokens": int(prompt_tokens or 0),
                    "completion_tokens": int(completion_tokens or 0),
                    "total_tokens": call_tokens,
                    "cost_usd": cost_usd,
                })

    def mark_exhausted(self, model_id: str, reason: str = "") -> None:
        """Marca el modelo como agotado por hoy y ajusta su límite observado si aplica."""
        if not model_id:
            return
        now_iso = datetime.now().isoformat(timespec="seconds")
        clean_reason = reason[:240]
        low_reason = clean_reason.lower()
        is_shared_pool_exhausted = any(
            tok in low_reason
            for tok in ("free-models-per-day", "cupo diario compartido", "insufficient credits", "openrouter cupo")
        )
        with self._lock:
            self._ensure_today()
            resolved = self._resolve_id(model_id)
            entry = self._ensure_entry(resolved)
            entry["exhausted"] = True
            entry["exhausted_reason"] = clean_reason
            if int(entry.get("used", 0)) > 0:
                entry["limit"] = int(entry["used"])
            entry["last_updated"] = now_iso

            if is_shared_pool_exhausted and self._is_openrouter_free_id(resolved):
                for oid in self._all_openrouter_free_ids():
                    other = self._ensure_entry(oid)
                    other["exhausted"] = True
                    other["exhausted_reason"] = clean_reason
                    if int(entry.get("used", 0)) > 0:
                        other["limit"] = int(entry["used"])
                        other["used"] = int(entry["used"])
                    other["last_updated"] = now_iso
                acct = self._state.get("openrouter_account")
                if isinstance(acct, dict):
                    acct["remaining"] = 0

            self._save()

    def is_exhausted(self, model_id: str) -> bool:
        resolved = self._resolve_id(model_id)
        with self._lock:
            self._ensure_today()
            entry = self._state.get("models", {}).get(resolved)
            return bool(entry and entry.get("exhausted"))

    def mark_temp_cooldown(self, model_id: str, seconds: float = 180.0) -> None:
        """Pone un modelo en enfriamiento temporal en memoria (sin marcarlo agotado todo el día)."""
        if not model_id or model_id == "deterministic:local":
            return
        resolved = self._resolve_id(model_id)
        with self._lock:
            self._ensure_today()
            self._temp_cooldowns[resolved] = (self._today_str(), time.monotonic() + max(5.0, float(seconds)))

    def is_in_cooldown(self, model_id: str) -> bool:
        resolved = self._resolve_id(model_id)
        with self._lock:
            self._ensure_today()
            item = self._temp_cooldowns.get(resolved)
            if not item:
                return False
            day_str, deadline = item
            if day_str != self._today_str() or time.monotonic() >= deadline:
                self._temp_cooldowns.pop(resolved, None)
                return False
            return True

    def record_auto_switch(self, from_id: str, to_id: str, reason: str = "") -> dict[str, Any]:
        with self._lock:
            self._ensure_today()
            from_item = settings.get_catalog_item(from_id)
            to_item = settings.get_catalog_item(to_id)
            event = {
                "from_id": self._resolve_id(from_id),
                "from_label": from_item.get("label", from_id) if isinstance(from_item, dict) else from_id,
                "to_id": self._resolve_id(to_id),
                "to_label": to_item.get("label", to_id) if isinstance(to_item, dict) else to_id,
                "reason": reason[:240],
                "timestamp": datetime.now().isoformat(timespec="seconds"),
            }
            self._state["last_auto_switch"] = event
            self._save()
            return event

    def get_last_auto_switch(self) -> Optional[dict[str, Any]]:
        with self._lock:
            self._ensure_today()
            return self._state.get("last_auto_switch")

    def _is_ollama_running(self, force: bool = False) -> bool:
        now = time.monotonic()
        cached_at, cached_val = self._ollama_cache
        if not force and (now - cached_at) < 15.0:
            return cached_val
        ok = False
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.settimeout(0.12)
                ok = s.connect_ex(("127.0.0.1", 11434)) == 0
        except Exception:
            ok = False
        self._ollama_cache = (now, ok)
        return ok

    def is_model_configured(self, item: dict[str, Any], live_check: bool = False) -> tuple[bool, str]:
        prov = str(item.get("provider", "")).lower()
        if prov == "deterministic":
            return True, ""
        try:
            from .provider_registry import provider_registry

            rcfg = provider_registry.resolve_model_config(str(item.get("id") or ""))
            if rcfg is not None:
                drv = str(rcfg.get("driver") or prov).lower()
                if drv == "ollama" or rcfg.get("preset") == "ollama":
                    ok = self._is_ollama_running(force=live_check)
                    return ok, "" if ok else "Ollama local no activo"
                if rcfg.get("is_local"):
                    return True, ""
                pid = str(rcfg.get("provider_id") or "")
                env_note_map = {
                    "gemini": "Falta GEMINI_API_KEY",
                    "sensenova": "Falta SENSENOVA_API_KEY",
                    "openrouter": "Falta OPENROUTER_API_KEY",
                    "mistral": "Falta MISTRAL_API_KEY",
                    "anthropic": "Falta ANTHROPIC_API_KEY",
                    "openai": "Falta OPENAI_API_KEY",
                }
                ok = bool((rcfg.get("api_key") or "").strip())
                note = "" if ok else env_note_map.get(pid, f"Falta API key para {rcfg.get('provider_name', prov)}")
                return ok, note
        except Exception:
            pass
        if prov in ("gemini", "gemini_paid"):
            ok = bool(settings.gemini_api_key.strip())
            return ok, "" if ok else "Falta GEMINI_API_KEY"
        if prov == "sensenova":
            ok = bool(settings.sensenova_api_key.strip())
            return ok, "" if ok else "Falta SENSENOVA_API_KEY"
        if prov == "openrouter":
            ok = bool(settings.openrouter_api_key.strip())
            return ok, "" if ok else "Falta OPENROUTER_API_KEY"
        if prov == "mistral":
            ok = bool(settings.mistral_api_key.strip())
            return ok, "" if ok else "Falta MISTRAL_API_KEY"
        if prov == "anthropic":
            ok = bool(settings.anthropic_api_key.strip())
            return ok, "" if ok else "Falta ANTHROPIC_API_KEY"
        if prov == "ollama":
            ok = self._is_ollama_running(force=live_check)
            return ok, "" if ok else "Ollama local no activo"
        return True, ""

    def predict_conflict(
        self,
        item_or_id: dict[str, Any] | str,
        estimated_tokens: int = 8000,
    ) -> tuple[bool, str]:
        """Predice antes de invocar la API si habrá bloqueo RPM, TPM, cuota, cooldown o degradación."""
        if isinstance(item_or_id, str):
            resolved = self._resolve_id(item_or_id)
            item = self._catalog_item_for(resolved) or {"id": resolved}
        else:
            item = item_or_id
            resolved = self._resolve_id(str(item.get("id") or ""))

        if resolved == "deterministic:local" or item.get("provider") == "deterministic":
            return False, "ready"

        if self.is_exhausted(resolved):
            return True, "exhausted"
        if self.is_in_cooldown(resolved):
            return True, "cooldown"

        now = time.monotonic()
        with self._lock:
            rpm_used, tpm_used = self._get_rate_window_unlocked(resolved, now)
            health = self._compute_health_score_unlocked(resolved, now)

        rpm_lim = item.get("rpm_limit")
        if isinstance(rpm_lim, int) and rpm_lim > 0 and rpm_used >= rpm_lim:
            return True, "rpm_guard"

        tpm_lim = item.get("tpm_limit")
        if isinstance(tpm_lim, int) and tpm_lim > 0 and (tpm_used + max(0, int(estimated_tokens))) > tpm_lim:
            return True, "tpm_guard"

        if health < 0.45:
            return True, "degraded"

        return False, "ready"

    def get_model_status(self, item: dict[str, Any], live_check: bool = False) -> dict[str, Any]:
        model_id = item["id"]
        now = time.monotonic()
        with self._lock:
            self._ensure_today()
            entry = dict(self._state.get("models", {}).get(model_id, {}))
            rpm_used, tpm_used = self._get_rate_window_unlocked(model_id, now)
            health_score = self._compute_health_score_unlocked(model_id, now)

        used = int(entry.get("used", 0))
        cat_limit = item.get("daily_limit")
        if cat_limit is not None:
            limit = cat_limit
        else:
            limit = entry["limit"] if "limit" in entry else self._default_limit_for(model_id)
        exhausted = bool(entry.get("exhausted", False))
        unlimited = limit is None
        if unlimited:
            remaining: Optional[int] = None
        elif exhausted:
            remaining = 0
        else:
            remaining = max(0, int(limit) - used)

        configured, config_note = self.is_model_configured(item, live_check=live_check)
        cooldown_active = self.is_in_cooldown(model_id)
        if not configured:
            preflight_status = "unconfigured"
        else:
            _, preflight_status = self.predict_conflict(item, estimated_tokens=0)

        return {
            "id": model_id,
            "intelligence_rank": item.get("intelligence_rank", 99),
            "used_today": used,
            "daily_limit": limit,
            "remaining_today": remaining,
            "unlimited": unlimited,
            "context_window": item.get("context_window"),
            "manual_only": bool(item.get("manual_only", False)),
            "exhausted": exhausted,
            "cooldown": cooldown_active,
            "exhausted_reason": entry.get("exhausted_reason", ""),
            "tokens_today": int(entry.get("tokens_used", 0)),
            "last_tokens": int(entry.get("last_tokens", 0)),
            "rpm_used_60s": rpm_used,
            "rpm_limit": item.get("rpm_limit"),
            "tpm_used_60s": tpm_used,
            "tpm_limit": item.get("tpm_limit"),
            "health_score": health_score,
            "task_tier": item.get("task_tier", ""),
            "preflight_status": preflight_status,
            "configured": configured,
            "config_note": config_note,
            "available": configured and not exhausted and not cooldown_active,
        }

    @staticmethod
    def _is_fast_model(item: dict[str, Any]) -> bool:
        mod = str(item.get("model") or item.get("id") or "").lower()
        tier = str(item.get("task_tier") or "").lower()
        return (
            tier in ("vision_fast", "light")
            or "flash" in mod
            or "lite" in mod
            or "mini" in mod
        )

    @staticmethod
    def _is_pro_model(item: dict[str, Any]) -> bool:
        if ModelQuotaTracker._is_fast_model(item):
            return False
        mod = str(item.get("model") or item.get("id") or "").lower()
        tier = str(item.get("task_tier") or "").lower()
        return "pro" in mod or tier == "complex_3d"

    def select_candidates_for_task(
        self,
        task_type: str = "default",
        estimated_tokens: int = 8000,
        exclude_ids: Optional[set[str]] = None,
        live_check: bool = False,
        prefer_paid: Optional[bool] = None,
        preferred_provider: Optional[str] = None,
        require_vision: bool = False,
    ) -> list[dict[str, Any]]:
        """
        Ordena candidatos configurados según complejidad de tarea y prevención de conflictos:
        - Si hay APIs pagas (`free=False`, ej. DeepSeek/Xiaomi):
          * `fast_read` / `light` / `constructive_plan` / `text_repair`:
            prioriza Flash pagos -> Pro pagos -> Gemini -> SenseNova/gratuitos al final.
          * `cad_build` / `complex_3d` / `audit_visual`:
            prioriza Pro pagos -> Flash pagos -> Gemini `complex_3d` -> gratuitos.
          * Si `preferred_provider` está indicado, prioriza modelos de ese proveedor dentro del mismo grupo/salud.
        - Si NO hay APIs pagas disponibles (entorno gratuito):
          * Tareas livianas priorizan alta cuota gratuita (`vision_fast` -> `light` -> `fallback`).
          * `cad_build` / `complex_3d` / `audit_visual` priorizan `complex_3d` -> `vision_fast` -> `light`.
        """
        excluded = {self._resolve_id(x) for x in (exclude_ids or set())}
        ready: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        deferred: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

        t_norm = (task_type or "default").strip().lower()
        light_tasks = {"fast_read", "light", "constructive_plan", "text_repair"}
        heavy_tasks = {"cad_build", "complex_3d", "audit_visual"}
        # En entorno 100% gratuito, `audit_visual` preserva cuota escasa de Gemini usando `vision_fast` primero
        free_light_tasks = light_tasks | {"audit_visual"}
        free_heavy_tasks = {"cad_build", "complex_3d"}
        pref_prov = (preferred_provider or "").strip().lower()

        eligible: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for item in self._active_catalog():
            if item.get("manual_only"):
                continue
            if item["id"] in excluded:
                continue
            if item.get("provider") == "deterministic":
                continue
            if ":batch" in str(item.get("id") or "").lower() or ":batch" in str(item.get("model") or "").lower():
                continue

            status = self.get_model_status(item, live_check=live_check)
            if not status["configured"] or status["exhausted"]:
                continue
            eligible.append((item, status))

        has_paid_available = (
            bool(prefer_paid)
            if prefer_paid is not None
            else any(
                it.get("free") is False and (not require_vision or it.get("supports_vision", True) is not False)
                for it, _ in eligible
            )
        )

        for item, status in eligible:
            has_conflict, reason = self.predict_conflict(item, estimated_tokens=estimated_tokens)
            tier = str(item.get("task_tier") or "fallback")
            is_paid = item.get("free") is False
            prov = str(item.get("provider") or "").lower()
            same_prov = 0 if (pref_prov and prov == pref_prov) else 1
            lim = item.get("daily_limit")
            high_quota = 1 if (lim is None or int(lim) >= 500) else 0
            rank = int(item.get("intelligence_rank", 99))
            health = float(status.get("health_score", 1.0))
            vis_penalty = 1 if (require_vision and item.get("supports_vision", True) is False) else 0
            if t_norm == "audit_visual":
                task_score = int(item.get("vision_cad") or item.get("overall_score") or 0)
                stage_key = "critic_visual"
            elif t_norm == "fast_read":
                task_score = int(item.get("vision_cad") or item.get("overall_score") or 0)
                stage_key = "vision"
            elif t_norm in ("cad_build", "complex_3d"):
                task_score = int(item.get("spatial_3d") or item.get("overall_score") or 0)
                stage_key = "builder_3d"
            elif t_norm in ("constructive_plan", "text_repair", "light"):
                task_score = int(item.get("planner_json") or item.get("overall_score") or 0)
                stage_key = "planner"
            else:
                task_score = int(item.get("overall_score") or 0)
                stage_key = ""

            try:
                from .provider_registry import provider_registry
                pinned_for_stage = provider_registry.get_hybrid_roles().get(stage_key, "") if stage_key else ""
            except Exception:
                pinned_for_stage = ""
            is_pinned = 0 if (pinned_for_stage and item.get("id") == pinned_for_stage) else 1

            if has_paid_available:
                if t_norm in light_tasks:
                    if is_paid and self._is_fast_model(item):
                        grp = 0
                    elif is_paid:
                        grp = 1
                    elif prov in ("gemini", "gemini_paid"):
                        grp = 2
                    elif tier in ("vision_fast", "light"):
                        grp = 3
                    else:
                        grp = 4
                    sort_key = (vis_penalty, is_pinned, grp, -round(health, 1), same_prov, -task_score, rank)
                elif t_norm in heavy_tasks:
                    if is_paid and self._is_pro_model(item):
                        grp = 0
                    elif is_paid and self._is_fast_model(item):
                        grp = 1
                    elif tier == "complex_3d":
                        grp = 2
                    elif tier in ("vision_fast", "light"):
                        grp = 3
                    else:
                        grp = 4
                    sort_key = (vis_penalty, is_pinned, grp, -int(health >= 0.7), same_prov, -task_score, rank)
                else:
                    grp = 0 if is_paid else 1
                    sort_key = (vis_penalty, is_pinned, grp, same_prov, -task_score, rank, -health)
            else:
                if t_norm in free_light_tasks:
                    tier_pri = {
                        "vision_fast": 0,
                        "light": 1 if high_quota else 2,
                        "fallback": 3 if high_quota else 4,
                        "complex_3d": 5,
                    }.get(tier, 6)
                    sort_key = (vis_penalty, is_pinned, tier_pri, -round(health, 1), -task_score, rank)
                elif t_norm in free_heavy_tasks:
                    tier_pri = {
                        "complex_3d": 0,
                        "vision_fast": 1,
                        "light": 2,
                        "fallback": 3,
                    }.get(tier, 4)
                    sort_key = (vis_penalty, is_pinned, tier_pri, -int(health >= 0.7), -task_score, rank)
                else:
                    sort_key = (vis_penalty, is_pinned, 0, -task_score, rank, -health)

            if not has_conflict:
                ready.append((sort_key, item))
            elif reason in ("rpm_guard", "tpm_guard", "degraded"):
                deferred.append((sort_key, item))

        ready.sort(key=lambda pair: pair[0])
        deferred.sort(key=lambda pair: pair[0])
        return [it for _, it in ready] + [it for _, it in deferred]

    def get_catalog_with_status(self, live_check: bool = False) -> list[dict[str, Any]]:
        """Retorna el catálogo ordenado por inteligencia enriquecido con el estado de cuota."""
        result = []
        for item in self._active_catalog():
            enriched = dict(item)
            enriched["quota"] = self.get_model_status(item, live_check=live_check)
            result.append(enriched)
        return result

    def find_best_available_model(
        self,
        exclude_ids: Optional[set[str]] = None,
        live_check: bool = False,
    ) -> Optional[dict[str, Any]]:
        """Retorna el modelo más inteligente disponible hoy desde el #1 de la lista."""
        excluded = {self._resolve_id(x) for x in (exclude_ids or set())}
        for item in self._active_catalog():
            if item.get("manual_only"):
                continue
            if item["id"] in excluded:
                continue
            status = self.get_model_status(item, live_check=live_check)
            if status["available"]:
                return item
        return None

    def find_next_available_model(
        self,
        exclude_ids: Optional[set[str]] = None,
        after_id: Optional[str] = None,
        live_check: bool = True,
        require_vision: bool = False,
    ) -> Optional[dict[str, Any]]:
        """Busca el siguiente modelo más inteligente que esté configurado y no agotado."""
        excluded = {self._resolve_id(x) for x in (exclude_ids or set())}
        after_resolved = self._resolve_id(after_id) if after_id else None
        catalog = self._active_catalog()

        start_idx = 0
        if after_resolved:
            for i, item in enumerate(catalog):
                if item["id"] == after_resolved:
                    start_idx = i + 1
                    break

        ordered_candidates = (
            catalog[start_idx:] + catalog[:start_idx]
        )
        fallback_text_only: Optional[dict[str, Any]] = None
        for item in ordered_candidates:
            if item.get("manual_only"):
                continue
            if item["id"] in excluded:
                continue
            status = self.get_model_status(item, live_check=live_check)
            if status["available"]:
                if require_vision and item.get("supports_vision", True) is False:
                    if fallback_text_only is None:
                        fallback_text_only = item
                    continue
                return item
        return fallback_text_only

    def get_openrouter_account_info(self) -> Optional[dict[str, Any]]:
        with self._lock:
            self._ensure_today()
            acct = self._state.get("openrouter_account")
            return dict(acct) if isinstance(acct, dict) else None

    def sync_openrouter_account_quota(self, force: bool = True) -> dict[str, Any]:
        """Consulta /api/v1/key y /api/v1/credits en OpenRouter (sin costo de inferencia) y sincroniza cupo real."""
        api_key = settings.openrouter_api_key.strip()
        if not api_key:
            return {"ok": False, "reason": "Falta OPENROUTER_API_KEY"}

        headers = {"Authorization": f"Bearer {api_key}"}
        acct_used: Optional[int] = None
        acct_limit: Optional[int] = None
        acct_remaining: Optional[int] = None
        credits_rem: Optional[float] = None

        try:
            req_key = urllib.request.Request("https://openrouter.ai/api/v1/key", headers=headers, method="GET")
            with urllib.request.urlopen(req_key, timeout=8.0) as r_k:
                kd = (json.loads(r_k.read().decode("utf-8")) or {}).get("data") or {}
                fdr = kd.get("free_model_daily_requests") or {}
                if isinstance(fdr, dict) and fdr.get("limit") is not None:
                    acct_used = int(fdr.get("used") or 0)
                    acct_limit = int(fdr.get("limit") or 50)
                    acct_remaining = int(fdr.get("remaining") if fdr.get("remaining") is not None else max(0, acct_limit - acct_used))
        except Exception as exc:
            return {"ok": False, "reason": str(exc)[:200]}

        try:
            req_cr = urllib.request.Request("https://openrouter.ai/api/v1/credits", headers=headers, method="GET")
            with urllib.request.urlopen(req_cr, timeout=8.0) as r_c:
                cd = (json.loads(r_c.read().decode("utf-8")) or {}).get("data") or {}
                tot_c = float(cd.get("total_credits") or 0.0)
                tot_u = float(cd.get("total_usage") or 0.0)
                credits_rem = round(max(0.0, tot_c - tot_u), 4)
        except Exception:
            pass

        checked_at = datetime.now().isoformat(timespec="seconds")
        summary = {
            "ok": True,
            "used": acct_used,
            "limit": acct_limit,
            "remaining": acct_remaining,
            "credits_remaining_usd": credits_rem,
            "checked_at": checked_at,
        }

        with self._lock:
            self._ensure_today()
            self._state["openrouter_account"] = summary
            if acct_limit is not None and acct_limit > 0:
                self._state["openrouter_shared_limit"] = acct_limit
            if acct_limit is not None and acct_remaining is not None:
                used_shared = max(0, acct_limit - acct_remaining)
                for mid in self._all_openrouter_free_ids():
                    entry = self._ensure_entry(mid)
                    entry["limit"] = acct_limit
                    entry["used"] = used_shared
                    if acct_remaining <= 0:
                        entry["exhausted"] = True
                        entry["exhausted_reason"] = f"OpenRouter cupo diario compartido agotado ({used_shared}/{acct_limit})"
                    else:
                        entry["exhausted"] = False
                        entry["exhausted_reason"] = ""
                        self._temp_cooldowns.pop(mid, None)
                    entry["last_updated"] = checked_at
                cur_choice = settings.active_model_choice
                if cur_choice == "deterministic:local" or self._ensure_entry(cur_choice).get("exhausted"):
                    self._needs_sync_best = True
            self._save()

        return summary

    def sync_active_model(
        self,
        force_best: bool = False,
        live_check: bool = False,
    ) -> Optional[dict[str, Any]]:
        """Sincroniza el modelo activo con la mejor IA disponible tras reinicio diario o al activar Auto."""
        with self._lock:
            rolled_over = self._ensure_today()
            if force_best:
                self._state["auto_priority"] = True
                self._needs_sync_best = True
                self._save()
            should_sync = bool(self._state.get("auto_priority", True)) and (
                rolled_over or force_best or self._needs_sync_best
            )
            self._needs_sync_best = False

        if not should_sync:
            return None

        best = self.find_best_available_model(live_check=live_check)
        if not best:
            return None

        prev = settings.active_model_choice
        if best["id"] != prev:
            settings.set_active_choice(best["id"])
            return {
                "previous": prev,
                "active": best["id"],
                "rolled_over": rolled_over,
                "label": best["label"],
            }
        return None


quota_tracker = ModelQuotaTracker()


def main(argv: Optional[list[str]] = None) -> int:
    """Comando CLI para consultar, rotar o reiniciar la prioridad diaria de modelos IA."""
    parser = argparse.ArgumentParser(
        prog="python -m src.ai.quota_tracker",
        description="Gestiona el ciclo diario y la rotación inteligente de modelos IA en Gravity v2.",
    )
    parser.add_argument(
        "action",
        nargs="?",
        default="status",
        choices=["status", "auto", "next", "reset"],
        help="status: ver usos | auto: usar la IA más inteligente disponible | next: saltar a la siguiente | reset: reiniciar día",
    )
    args = parser.parse_args(argv)

    if args.action == "reset":
        res = quota_tracker.reset_daily_counters()
        print(f"Contadores diarios reiniciados. Modelo activo: {res.get('active')}")
    elif args.action == "auto":
        quota_tracker.sync_active_model(force_best=True, live_check=True)
        print(f"Modo automático activado. Modelo activo: {settings.active_model_choice}")
    elif args.action == "next":
        cur = settings.active_model_choice
        quota_tracker.mark_exhausted(cur, reason="Salto manual por comando CLI")
        nxt = quota_tracker.find_next_available_model(exclude_ids={cur}, after_id=cur, live_check=True)
        if nxt:
            settings.set_active_choice(nxt["id"])
            quota_tracker.record_auto_switch(cur, nxt["id"], reason="Salto manual por comando CLI")
            print(f"Saltado de {cur} -> {nxt['id']} ({nxt['label']})")
        else:
            print("No hay otro modelo disponible en la lista.")
            return 1
    else:
        quota_tracker.sync_active_model(live_check=False)

    print(f"\nFecha: {quota_tracker.current_date()} | Auto: {quota_tracker.is_auto_priority()} | Activo: {settings.active_model_choice}")
    for item in quota_tracker.get_catalog_with_status():
        q = item["quota"]
        mark = "*" if item["id"] == settings.active_model_choice else " "
        if not q["configured"]:
            quota_str = q["config_note"]
        elif q["unlimited"]:
            quota_str = "∞ local"
        elif q["exhausted"]:
            quota_str = f"0/{q['daily_limit']} AGOTADO"
        else:
            quota_str = f"{q['remaining_today']}/{q['daily_limit']}"
        print(f" {mark} #{q['intelligence_rank']} {item['id']:48s} | {quota_str}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

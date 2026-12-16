from __future__ import annotations

import json
import logging
import re
import threading
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

logger = logging.getLogger("gravity.provider_registry")

_DEFAULT_REGISTRY_PATH = Path(__file__).resolve().parent.parent.parent / "config" / "ai_providers.json"

PROVIDER_PRESETS: List[Dict[str, Any]] = [
    {
        "preset": "gemini",
        "label": "Google Gemini",
        "driver": "gemini",
        "base_url": "https://generativelanguage.googleapis.com/v1beta",
        "is_local": False,
        "supports_model_list": True,
        "default_models": [
            "gemini-3.8-flash",
            "gemini-3.6-flash",
            "gemini-3.5-flash",
            "gemini-3.7-flash",
            "gemini-3.5-flash-lite",
        ],
    },
    {
        "preset": "deepseek",
        "label": "DeepSeek API",
        "driver": "openai_compat",
        "base_url": "https://api.deepseek.com/v1",
        "is_local": False,
        "paid_only": True,
        "supports_model_list": True,
        "default_models": ["deepseek-chat", "deepseek-reasoner"],
    },
    {
        "preset": "xiaomi_mimo",
        "label": "Xiaomi MiMo",
        "driver": "openai_compat",
        "base_url": "https://api.xiaomimimo.com/v1",
        "is_local": False,
        "supports_model_list": True,
        "default_models": ["mimo-v2-flash", "mimo-vl-7b"],
    },
    {
        "preset": "openai",
        "label": "OpenAI",
        "driver": "openai_compat",
        "base_url": "https://api.openai.com/v1",
        "is_local": False,
        "paid_only": True,
        "supports_model_list": True,
        "default_models": ["gpt-4.1", "gpt-4o", "o4-mini"],
    },
    {
        "preset": "anthropic",
        "label": "Anthropic Claude",
        "driver": "anthropic",
        "base_url": "https://api.anthropic.com/v1",
        "is_local": False,
        "paid_only": True,
        "supports_model_list": True,
        "default_models": ["claude-sonnet-4-20250514", "claude-3-7-sonnet-latest"],
    },
    {
        "preset": "openrouter",
        "label": "OpenRouter",
        "driver": "openai_compat",
        "base_url": "https://openrouter.ai/api/v1",
        "is_local": False,
        "supports_model_list": True,
        "default_models": ["google/gemma-4-31b-it:free"],
    },
    {
        "preset": "mistral",
        "label": "Mistral AI",
        "driver": "openai_compat",
        "base_url": "https://api.mistral.ai/v1",
        "is_local": False,
        "supports_model_list": True,
        "default_models": ["ministral-14b-latest", "codestral-latest", "pixtral-large-latest"],
    },
    {
        "preset": "sensenova",
        "label": "SenseNova",
        "driver": "openai_compat",
        "base_url": "https://token.sensenova.ai/v1",
        "is_local": False,
        "supports_model_list": True,
        "default_models": ["sensenova-6.9-flash", "sensenova-6.8-flash-lite", "sensenova-6.8-flash"],
    },
    {
        "preset": "minimax",
        "label": "MiniMax API",
        "driver": "openai_compat",
        "base_url": "https://api.minimax.io/v1",
        "is_local": False,
        "paid_only": True,
        "supports_model_list": True,
        "default_models": ["MiniMax-M4", "MiniMax-M3.1-Flash", "MiniMax-M3"],
    },
    {
        "preset": "custom",
        "label": "API Personalizada (OpenAI-Compatible)",
        "driver": "openai_compat",
        "base_url": "",
        "is_local": False,
        "supports_model_list": True,
        "default_models": [],
    },
    {
        "preset": "ollama",
        "label": "Ollama (Local)",
        "driver": "ollama",
        "base_url": "http://127.0.0.1:11434",
        "is_local": True,
        "supports_model_list": True,
        "default_models": ["qwen3.5:9b", "gemma4:e4b", "qwen3.5:4b"],
    },
    {
        "preset": "lmstudio",
        "label": "LM Studio (Local OpenAI-Compat)",
        "driver": "openai_compat",
        "base_url": "http://127.0.0.1:1234/v1",
        "is_local": True,
        "supports_model_list": True,
        "default_models": [],
    },
]

_PRESET_MAP: Dict[str, Dict[str, Any]] = {p["preset"]: p for p in PROVIDER_PRESETS}

_DIRECT_PRICING_PRESETS = frozenset({"deepseek", "gemini", "minimax", "xiaomi_mimo"})


def _is_deepseek_peak_utc(now_utc: Optional[datetime] = None) -> bool:
    """DeepSeek Peak hours: 01:00-04:00 y 06:00-10:00 UTC, lunes a viernes."""
    dt = now_utc if now_utc is not None else datetime.now(timezone.utc)
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc)
    if dt.weekday() >= 5:
        return False
    return (1 <= dt.hour < 4) or (6 <= dt.hour < 10)


def _official_direct_pricing_usd_per_m(
    preset: str,
    model_name: str,
    now_utc: Optional[datetime] = None,
) -> Optional[tuple[float, float, float]]:
    """Retorna (in_usd_per_m, out_usd_per_m, cached_in_usd_per_m) oficial de API directa."""
    pr = str(preset or "").strip().lower()
    mod = str(model_name or "").strip().lower()
    dt = now_utc if now_utc is not None else datetime.now(timezone.utc)
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc)

    if pr == "deepseek" or "deepseek" in mod:
        mult = 2.0 if _is_deepseek_peak_utc(dt) else 1.0
        if "deepseek-flash" in mod:
            return (0.15 * mult, 0.60 * mult, 0.003 * mult)
        if "deepseek-v4-pro" in mod:
            return (0.66 * mult, 1.98 * mult, 0.022 * mult)
        if "deepseek-reasoner" in mod or "deepseek-r1" in mod or mod.endswith("-r1"):
            return (0.55, 2.19, 0.14)
        if "deepseek-chat" in mod or "deepseek" in mod:
            return (0.27, 1.10, 0.07)

    if pr == "gemini" or "gemini" in mod:
        if any(k in mod for k in ("gemini-3.8-flash", "gemini-3.7-flash", "gemini-3.6-flash")):
            if dt.year >= 2027:
                return (1.50, 7.50, 0.15)
            return (0.75, 3.75, 0.075)
        if "gemini-3.5-flash-lite" in mod:
            return (0.30, 2.50, 0.03)
        if "gemini-3.5-flash" in mod:
            return (1.50, 9.00, 0.15)
        if "gemini-3.1-flash-lite" in mod:
            return (0.25, 1.50, 0.025)
        if "gemini-3-flash" in mod or "gemini-3.1-flash" in mod:
            return (0.50, 3.00, 0.05)
        if "gemini-3.1-pro" in mod or "gemini-3-pro" in mod:
            return (2.00, 12.00, 0.20)
        if "gemini-2.5-pro" in mod:
            return (1.25, 10.00, 0.125)
        if "gemini-2.5-flash-lite" in mod:
            return (0.10, 0.40, 0.01)
        if "gemini-2.5-flash" in mod:
            return (0.15, 0.60, 0.015)
        if "gemini-4-argon" in mod or "gemini-4-carbon" in mod:
            return (4.00, 20.00, 0.40)
        if "gemini-4-neon" in mod:
            return (3.00, 15.00, 0.30)
        if "gemini-4-hydrogen" in mod:
            return (1.50, 7.50, 0.15)

    if pr == "minimax" or "minimax" in mod:
        if "minimax-m4-highspeed" in mod:
            return (1.60, 6.20, 0.10)
        if "minimax-m4" in mod:
            return (0.80, 3.10, 0.05)
        if "minimax-m3.1-flash" in mod:
            return (0.15, 0.60, 0.015)
        if "minimax-m3" in mod or "minimax-m2.5" in mod:
            return (0.30, 1.20, 0.03)
        if "minimax-m2.7" in mod:
            return (0.60, 1.80, 0.06)

    if pr == "xiaomi_mimo" or "mimo" in mod:
        if "mimo-v2.6-pro-ultraspeed" in mod:
            return (4.35, 8.70, 2.175)
        if "mimo-v2.6-pro" in mod:
            return (0.435, 0.87, 0.2175)
        if "mimo-v2.6-flash" in mod:
            return (0.14, 0.28, 0.07)

    if "claude-opus" in mod:
        return (15.0, 75.0, 1.50)
    if "claude" in mod:
        return (3.0, 15.0, 0.30)
    if "gpt-4.1" in mod:
        return (2.0, 8.0, 0.50)
    if "gpt-4o" in mod:
        return (2.5, 10.0, 1.25)

    return None


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9_]+", "_", (text or "").strip().lower()).strip("_")
    return slug or "custom_provider"


def _mask_secret(key: str) -> str:
    val = (key or "").strip()
    if not val:
        return ""
    if len(val) <= 8:
        return "*" * len(val)
    return f"{val[:4]}...{val[-4:]}"


_KNOWN_DEFAULT_CONTEXT: Dict[str, int] = {
    "gemini:gemini-3.8-flash": 1_000_000,
    "gemini:gemini-3.6-flash": 1_000_000,
    "gemini:gemini-3.5-flash": 1_000_000,
    "gemini:gemini-3.7-flash": 1_000_000,
    "gemini:gemini-3.5-flash-lite": 1_000_000,
    "sensenova:sensenova-6.9-flash": 1_048_576,
    "sensenova:sensenova-6.8-flash-lite": 1_000_000,
    "sensenova:sensenova-6.8-flash": 262_144,
    "openrouter:google/gemma-4-31b-it:free": 262_144,
    "mistral:ministral-14b-latest": 256_000,
    "ollama:qwen3.5:9b": 32_768,
    "ollama:gemma4:e4b": 32_768,
    "ollama:qwen3.5:4b": 32_768,
}


def _infer_default_context_window(choice_id: str, model_name: str = "", is_local: bool = False) -> Optional[int]:
    """Devuelve un contexto base estimado para modelos sin dato vivo aún (priorizado luego por /models)."""
    if choice_id in _KNOWN_DEFAULT_CONTEXT:
        return _KNOWN_DEFAULT_CONTEXT[choice_id]
    low = f"{choice_id} {model_name}".lower()
    if "nemotron-3.5" in low or "gemini" in low or "sensenova" in low:
        return 1_000_000
    if "gemma-4" in low or "gemma4" in low or "nemotron-3" in low or "ministral" in low or "pixtral" in low or "codestral" in low:
        return 262_144 if "gemma-4" in low else 256_000
    if "claude" in low:
        return 200_000
    if "deepseek" in low or "mimo" in low or "gpt-4" in low or "gpt-5" in low or "o3" in low or "o4" in low:
        return 128_000
    if is_local:
        return 32_768
    return 128_000


def _http_get_json(url: str, headers: Optional[Dict[str, str]] = None, timeout: float = 12.0) -> Any:
    req = urllib.request.Request(url, headers=headers or {}, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_post_json(url: str, payload: Dict[str, Any], headers: Optional[Dict[str, str]] = None, timeout: float = 4.0) -> Any:
    hdrs = {"Content-Type": "application/json", **(headers or {})}
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=hdrs, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _extract_ollama_context_from_show(show_data: Dict[str, Any]) -> Optional[int]:
    if not isinstance(show_data, dict):
        return None
    mi = show_data.get("model_info")
    if isinstance(mi, dict):
        for k, v in mi.items():
            if str(k).endswith("context_length") and isinstance(v, (int, float)) and int(v) > 0:
                return int(v)
    params_txt = str(show_data.get("parameters") or "")
    m = re.search(r"num_ctx\s+(\d+)", params_txt)
    if m:
        return int(m.group(1))
    return None


_SCORE_VERSION = 1

_KNOWN_AUDIT_WARNINGS: Dict[str, str] = {
    "gemini:gemini-3.7-flash": "Desactivada tras auditoría: HTTP 503 Service Unavailable y Timeout (55s) en texto y visión.",
    "gemini:gemini-3.8-flash": "Desactivada tras auditoría: HTTP 503, Timeout (62s) y Cuota agotada (429) en texto y visión.",
}

_NON_CAD_MODEL_TOKENS = (
    "embed",
    "embedding",
    "rerank",
    "tts",
    "whisper",
    "speech",
    "audio",
    "transcribe",
    "dall-e",
    "flux",
    "imagen",
    "stable-diffusion",
    "midjourney",
    "sora",
    "veo",
    "music",
    "moderation",
    "guard",
    "safeguard",
)


def _is_non_cad_model(choice_id: str, model_name: str = "") -> bool:
    """Detecta modelos no utilizables en chat CAD en tiempo real (embeddings, audio, TTS, imágenes o colas :batch)."""
    low = f"{choice_id} {model_name}".lower()
    return ":batch" in low or any(tok in low for tok in _NON_CAD_MODEL_TOKENS)


def _clamp_score(val: Any) -> int:
    try:
        return max(0, min(98, int(round(float(val)))))
    except (TypeError, ValueError):
        return 0


def _compute_overall_score(vision_cad: int, spatial_3d: int, planner_json: int) -> float:
    """Calcula el puntaje global CAD (0-98) priorizando modelos capaces de ver planos."""
    v = _clamp_score(vision_cad)
    s = _clamp_score(spatial_3d)
    p = _clamp_score(planner_json)
    if v > 0:
        return round(0.40 * v + 0.35 * s + 0.25 * p, 2)
    return round(0.30 * s + 0.30 * p, 2)


class _RankingResponse(BaseModel):
    ordered_ids: List[str] = Field(default_factory=list)
    reason: str = ""


class _ModelScoreItem(BaseModel):
    id: str
    vision_cad: int = 0
    spatial_3d: int = 0
    planner_json: int = 0


class _BatchScoreResponse(BaseModel):
    scores: List[_ModelScoreItem] = Field(default_factory=list)
    reason: str = ""


class ProviderRegistry:
    """Registro persistente de proveedores API (gratis/pagos/custom), detección local y orden por inteligencia."""

    def __init__(self, registry_path: Optional[Path | str] = None):
        self.path = Path(registry_path) if registry_path else _DEFAULT_REGISTRY_PATH
        self._lock = threading.RLock()
        self._data: Dict[str, Any] = self._load_or_seed()

    @staticmethod
    def _seed_initial_data() -> Dict[str, Any]:
        from ..config import AVAILABLE_INTERPRETER_MODELS, settings

        env_keys = {
            "gemini": settings.gemini_api_key or "",
            "sensenova": settings.sensenova_api_key or "",
            "openrouter": settings.openrouter_api_key or "",
            "mistral": settings.mistral_api_key or "",
            "anthropic": settings.anthropic_api_key or "",
            "openai": settings.openai_api_key or "",
        }

        providers_map: Dict[str, Dict[str, Any]] = {}
        model_ranks: Dict[str, int] = {}

        model_metadata: Dict[str, Dict[str, Any]] = {}
        for item in AVAILABLE_INTERPRETER_MODELS:
            prov = str(item.get("provider") or "")
            mod = str(item.get("model") or "")
            mid = str(item.get("id") or "")
            if not prov or not mod or prov == "deterministic":
                continue

            preset_info = _PRESET_MAP.get(prov, _PRESET_MAP["custom"])
            if prov not in providers_map:
                base_url = preset_info["base_url"]
                if prov == "sensenova" and settings.sensenova_base_url:
                    base_url = settings.sensenova_base_url
                elif prov == "ollama" and settings.ollama_base_url:
                    base_url = settings.ollama_base_url
                providers_map[prov] = {
                    "id": prov,
                    "name": preset_info["label"],
                    "preset": prov,
                    "driver": preset_info["driver"],
                    "base_url": base_url.rstrip("/"),
                    "api_key": env_keys.get(prov, ""),
                    "is_paid": False,
                    "is_local": bool(preset_info.get("is_local", False)),
                    "available_models": [],
                    "enabled_models": [],
                    "manual_only_models": [],
                }
            entry = providers_map[prov]
            if mod not in entry["available_models"]:
                entry["available_models"].append(mod)
            if mod not in entry["enabled_models"]:
                entry["enabled_models"].append(mod)
            if item.get("manual_only") and mod not in entry["manual_only_models"]:
                entry["manual_only_models"].append(mod)
            rank = int(item.get("intelligence_rank") or (len(model_ranks) + 1))
            model_ranks[mid] = rank
            if mid in _KNOWN_DEFAULT_CONTEXT:
                model_metadata[mid] = {
                    "context_window": _KNOWN_DEFAULT_CONTEXT[mid],
                    "daily_limit": item.get("daily_limit"),
                    "source": "seed",
                }

        return {
            "version": 1,
            "providers": list(providers_map.values()),
            "model_ranks": model_ranks,
            "model_metadata": model_metadata,
            "internal_local_model": "",
            "last_ranked_by": "",
            "last_rank_reason": "",
        }

    def _load_or_seed(self) -> Dict[str, Any]:
        if self.path.exists():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(raw, dict) and isinstance(raw.get("providers"), list):
                    raw.setdefault("model_ranks", {})
                    meta = raw.setdefault("model_metadata", {})
                    for k, v in _KNOWN_DEFAULT_CONTEXT.items():
                        meta.setdefault(k, {"context_window": v, "source": "seed"})
                        if meta[k].get("context_window") is None:
                            meta[k]["context_window"] = v
                    raw.setdefault("internal_local_model", "")
                    raw.setdefault("last_ranked_by", "")
                    raw.setdefault("last_rank_reason", "")
                    return raw
            except Exception as exc:
                logger.warning(f"[ProviderRegistry] Error leyendo {self.path}, re-sembrando: {exc}")
        data = self._seed_initial_data()
        self._save_data(data)
        return data

    def _save_data(self, data: Optional[Dict[str, Any]] = None) -> None:
        target = data if data is not None else self._data
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(target, indent=2, ensure_ascii=False), encoding="utf-8")
        except Exception as exc:
            logger.warning(f"[ProviderRegistry] No se pudo guardar {self.path}: {exc}")

    @staticmethod
    def _sync_settings_keys(providers: List[Dict[str, Any]]) -> None:
        from ..config import settings

        for p in providers:
            key = (p.get("api_key") or "").strip()
            pid = p.get("id")
            if pid == "gemini" and key:
                settings.gemini_api_key = key
            elif pid == "gemini_paid" and key:
                settings.gemini_paid_api_key = key
            elif pid == "sensenova":
                if key:
                    settings.sensenova_api_key = key
                if p.get("base_url"):
                    settings.sensenova_base_url = str(p["base_url"]).rstrip("/")
            elif pid == "openrouter" and key:
                settings.openrouter_api_key = key
            elif pid == "mistral" and key:
                settings.mistral_api_key = key
            elif pid == "deepseek_api_2" and key:
                settings.deepseek_api_key = key
            elif pid == "xiaomi_mimo" and key:
                settings.xiaomi_mimo_api_key = key
            elif pid == "minimax" and key:
                settings.minimax_api_key = key
            elif pid == "anthropic" and key:
                settings.anthropic_api_key = key
            elif pid == "openai" and key:
                settings.openai_api_key = key
            elif pid == "ollama" and p.get("base_url"):
                settings.ollama_base_url = str(p["base_url"]).rstrip("/")

    def sync_from_env(self, overwrite_existing: bool = False) -> Dict[str, Any]:
        """Sincroniza claves desde `settings` (.env) hacia `ai_providers.json` sin exponer secretos."""
        from ..config import settings

        key_specs = [
            ("gemini", "gemini", "Google Gemini", False, settings.gemini_api_key),
            ("gemini_paid", "gemini", "Google Gemini (Pago)", True, settings.gemini_paid_api_key),
            ("sensenova", "sensenova", "SenseNova", False, settings.sensenova_api_key),
            ("openrouter", "openrouter", "OpenRouter", False, settings.openrouter_api_key),
            ("mistral", "mistral", "Mistral AI", False, settings.mistral_api_key),
            ("deepseek_api_2", "deepseek", "DeepSeek API", True, settings.deepseek_api_key),
            ("xiaomi_mimo", "xiaomi_mimo", "Xiaomi MiMo", False, settings.xiaomi_mimo_api_key),
            ("minimax", "minimax", "MiniMax API", True, settings.minimax_api_key),
            ("anthropic", "anthropic", "Anthropic Claude", True, settings.anthropic_api_key),
            ("openai", "openai", "OpenAI", True, settings.openai_api_key),
        ]
        updated: List[str] = []
        created: List[str] = []
        with self._lock:
            providers = self._data.setdefault("providers", [])
            for pid, preset_id, display_name, is_paid, raw_val in key_specs:
                key = str(raw_val or "").strip()
                if not key:
                    continue
                existing = self._find_provider_unlocked(pid)
                if existing is not None:
                    cur = str(existing.get("api_key") or "").strip()
                    if overwrite_existing or not cur:
                        existing["api_key"] = key
                        existing["api_key_overridden"] = overwrite_existing and pid in {
                            "gemini", "sensenova", "openrouter", "mistral", "anthropic", "openai"
                        }
                        updated.append(pid)
                else:
                    pinfo = _PRESET_MAP.get(preset_id, _PRESET_MAP["custom"])
                    seed_models = list(pinfo.get("default_models") or [])
                    providers.append({
                        "id": pid,
                        "name": display_name,
                        "preset": preset_id,
                        "driver": pinfo["driver"],
                        "base_url": str(pinfo.get("base_url") or "").rstrip("/"),
                        "api_key": key,
                        "api_key_overridden": False,
                        "is_paid": is_paid,
                        "is_local": False,
                        "available_models": list(seed_models),
                        "enabled_models": list(seed_models),
                        "manual_only_models": [],
                    })
                    ranks = self._data.setdefault("model_ranks", {})
                    for mod in seed_models:
                        cid = f"{pid}:{mod}"
                        if cid not in ranks:
                            ranks[cid] = self._next_rank_unlocked()
                    created.append(pid)
            self._sync_settings_keys(providers)
            self._save_data()
        return {"updated": updated, "created": created}

    def get_env_status(self, base_dir: Path) -> Dict[str, Any]:
        """Devuelve estado seguro (sin claves) del archivo .env y proveedores con API key activa."""
        env_path = Path(base_dir) / ".env"
        has_env_file = env_path.is_file()
        configured: List[str] = []
        with self._lock:
            for prov in self._data.get("providers", []):
                if prov.get("is_local"):
                    continue
                if self._effective_api_key(prov).strip():
                    configured.append(str(prov.get("name") or prov.get("id") or ""))
        return {
            "has_env_file": has_env_file,
            "configured_providers": configured,
            "configured_count": len(configured),
            "missing_keys": len(configured) == 0,
        }

    def _find_provider_unlocked(self, provider_id: str) -> Optional[Dict[str, Any]]:
        for p in self._data.get("providers", []):
            if p.get("id") == provider_id:
                return p
        return None

    def _next_rank_unlocked(self) -> int:
        ranks = self._data.get("model_ranks") or {}
        if not ranks:
            return 1
        return max(int(v) for v in ranks.values()) + 1

    @staticmethod
    def _heuristic_rank_score(choice_id: str, prov: Dict[str, Any]) -> tuple:
        low = choice_id.lower()
        is_local = bool(prov.get("is_local"))
        is_paid = bool(prov.get("is_paid"))
        # Menor tupla = más inteligente primero
        tier = 50
        if "gemini-3.8" in low or "gemini-2.5-pro" in low or "claude-opus" in low or "gpt-5" in low or "o3" in low or "o4" in low:
            tier = 5
        elif "claude-sonnet-4" in low or "claude-3-7" in low or "gpt-4.1" in low or "gpt-4o" in low or "deepseek-reasoner" in low:
            tier = 8
        elif "gemini-3.6" in low or "gemini-3.5-flash" in low and "lite" not in low or "deepseek-chat" in low or "mimo-v2" in low:
            tier = 12
        elif "gemini-3.7" in low or "mimo-vl" in low or "pixtral-large" in low:
            tier = 16
        elif "flash-lite" in low or "gemma-4-31b" in low or "ministral-14b" in low:
            tier = 22
        elif "9b" in low or "14b" in low or "32b" in low:
            tier = 30
        elif "7b" in low or "e4b" in low:
            tier = 34
        elif "4b" in low:
            tier = 38
        paid_bonus = 0 if is_paid else (2 if not is_local else 4)
        return (1 if is_local else 0, tier + paid_bonus, low)

    @staticmethod
    def _is_model_paid(prov: Dict[str, Any], model_name: str, meta: Optional[Dict[str, Any]] = None) -> bool:
        """Determina si un modelo individual es de pago (incluye OpenRouter no-:free y Gemini Pro/Preview/Image sin capa gratis)."""
        if prov.get("is_local"):
            return False
        if prov.get("is_paid"):
            return True
        preset = str(prov.get("preset") or prov.get("id") or "").lower()
        mod_low = str(model_name or "").lower()
        if preset == "openrouter":
            return ":free" not in mod_low
        if preset == "gemini":
            # En Google Gemini capa gratuita solo Flash / Flash-Lite / Gemma tienen cuota diaria gratis; Pro/Preview/Image/Veo requieren pago
            if any(tok in mod_low for tok in ("-pro", "pro-", "image", "veo", "lyria", "ultra")):
                return True
        pricing = (meta or {}).get("pricing_usd_per_m")
        if isinstance(pricing, (list, tuple)) and len(pricing) == 2:
            try:
                if float(pricing[0]) > 0 or float(pricing[1]) > 0:
                    return True
            except (TypeError, ValueError):
                pass
        return False

    @staticmethod
    def _infer_provider_quota_info(
        prov: Dict[str, Any],
        model_name: str,
        meta: Optional[Dict[str, Any]] = None,
        base_item: Optional[Dict[str, Any]] = None,
    ) -> tuple[Optional[int], str]:
        """Retorna (daily_limit, quota_label) determinista según proveedor y modelo (sin 'Según cupo')."""
        if prov.get("is_local"):
            return None, "Local"
        if ProviderRegistry._is_model_paid(prov, model_name, meta):
            return None, "Paga"
        preset = str(prov.get("preset") or prov.get("id") or "").lower()
        mod_low = str(model_name or "").lower()
        if preset == "openrouter" and ":free" in mod_low:
            return None, "Cuenta OR"
        if preset == "gemini":
            if base_item and base_item.get("daily_limit"):
                dl = int(base_item["daily_limit"])
                return dl, f"{dl}/día"
            if "flash" in mod_low or "gemma" in mod_low:
                return 20, "20/día"
        if preset == "sensenova":
            return None, "Ventana 5h"
        if preset == "mistral":
            return None, "RPM libre"
        dl_meta = (meta or {}).get("daily_limit")
        if isinstance(dl_meta, (int, float)) and int(dl_meta) > 0:
            return int(dl_meta), f"{int(dl_meta)}/día"
        return None, "RPM libre"

    @staticmethod
    def _heuristic_cad_scores(choice_id: str, prov: Dict[str, Any], supports_vision: bool) -> tuple[int, int, int]:
        """Devuelve (vision_cad, spatial_3d, planner_json) realistas (0-98) como respaldo determinista."""
        if _is_non_cad_model(choice_id):
            return (0, 0, 0)
        low = choice_id.lower()
        is_local = bool(prov.get("is_local"))
        # Base por familia (escala realista, tope 98)
        if any(k in low for k in ("claude-opus", "claude-4", "gpt-5", "o3-pro", "gemini-2.5-pro", "gemini-3.8-pro")):
            v, s, p = 95, 95, 96
        elif any(k in low for k in ("claude-sonnet-4", "claude-3-7", "claude-3.7", "gpt-4.1", "gpt-4o", "o3", "o4-mini")):
            v, s, p = 91, 90, 92
        elif any(k in low for k in ("deepseek-r1", "deepseek-reasoner", "deepseek-v4-pro")):
            v, s, p = 88, 91, 94
        elif any(k in low for k in ("gemini-3.8-flash", "gemini-3.6-flash", "gemini-2.5-flash", "mimo-v2.6-pro")):
            v, s, p = 88, 86, 89
        elif any(k in low for k in ("gemini-3.5-flash", "gemini-3.7", "deepseek-chat", "deepseek-v3", "deepseek-flash", "mimo-v2", "pixtral-large")):
            v, s, p = 84, 82, 86
        elif any(k in low for k in ("flash-lite", "sensenova-6.8-flash", "ministral-14b", "gemma-4-31b", "qwen3-vl", "qwen2.5-vl")):
            v, s, p = 76, 73, 79
        elif any(k in low for k in ("70b", "72b", "120b", "32b", "27b")):
            v, s, p = 74, 72, 78
        elif any(k in low for k in ("14b", "9b", "8b")):
            v, s, p = 60, 56, 65
        elif any(k in low for k in ("7b", "e4b", "4b", "3b", "mini", "nano", "lite")):
            v, s, p = 48, 44, 55
        elif is_local:
            v, s, p = 52, 48, 58
        else:
            v, s, p = 68, 66, 72

        if not supports_vision:
            v = 0
        return (_clamp_score(v), _clamp_score(s), _clamp_score(p))

    def _build_catalog_item_unlocked(self, prov: Dict[str, Any], model_name: str, rank: int) -> Dict[str, Any]:
        from ..config import AVAILABLE_INTERPRETER_MODELS

        pid = str(prov["id"])
        choice_id = f"{pid}:{model_name}"
        base_item = next((m for m in AVAILABLE_INTERPRETER_MODELS if m["id"] == choice_id), None)
        is_local = bool(prov.get("is_local"))
        meta = (self._data.get("model_metadata") or {}).get(choice_id) or {}
        is_paid = self._is_model_paid(prov, model_name, meta)
        manual_only = model_name in (prov.get("manual_only_models") or [])
        ctx_win = meta.get("context_window") or _infer_default_context_window(choice_id, model_name, is_local)
        base_low = str(prov.get("base_url") or "").lower()
        preset_low = str(prov.get("preset") or "").lower()
        mod_low = model_name.lower()
        if "supports_vision" in meta:
            supports_vision = bool(meta["supports_vision"])
        elif (preset_low == "deepseek" or "api.deepseek.com" in base_low) and not any(
            tok in mod_low for tok in ("vl", "vision", "omni", "flash")
        ):
            supports_vision = False
        elif any(tok in mod_low for tok in ("codestral", "recursive/flint", "qwen3.5:4b")):
            supports_vision = False
        else:
            supports_vision = bool(base_item.get("supports_vision", True)) if base_item else True

        v_score = meta.get("vision_cad")
        s_score = meta.get("spatial_3d")
        p_score = meta.get("planner_json")
        o_score = meta.get("overall_score")

        eff_dl, quota_label = self._infer_provider_quota_info(prov, model_name, meta, base_item)
        pricing_pair = meta.get("pricing_usd_per_m")

        if base_item and not is_paid and pid == base_item.get("provider"):
            item = dict(base_item)
            item["intelligence_rank"] = rank
            item["provider_id"] = pid
            item["provider_name"] = prov.get("name", pid)
            item["is_paid"] = is_paid
            item["is_local"] = is_local
            item["driver"] = prov.get("driver", "openai_compat")
            item["context_window"] = ctx_win
            item["supports_vision"] = supports_vision
            item["quota_label"] = quota_label
            if pricing_pair:
                item["pricing_usd_per_m"] = pricing_pair
            if v_score is not None:
                item["vision_cad"] = v_score
            if s_score is not None:
                item["spatial_3d"] = s_score
            if p_score is not None:
                item["planner_json"] = p_score
            if o_score is not None:
                item["overall_score"] = o_score
            if eff_dl is not None:
                item["daily_limit"] = eff_dl
            return item

        badge = "Local" if is_local else ("Paga" if is_paid else "Gratis")
        icon = "🧠" if is_local else ("💳" if is_paid else "✨")
        pname = prov.get("name") or pid
        return {
            "id": choice_id,
            "label": f"{icon} {pname}: {model_name} ({badge})",
            "provider": pid,
            "provider_id": pid,
            "provider_name": pname,
            "driver": prov.get("driver", "openai_compat"),
            "model": model_name,
            "free": not is_paid,
            "is_paid": is_paid,
            "is_local": is_local,
            "supports_vision": supports_vision,
            "manual_only": manual_only,
            "intelligence_rank": rank,
            "context_window": ctx_win,
            "daily_limit": eff_dl,
            "quota_label": quota_label,
            "pricing_usd_per_m": pricing_pair,
            "vision_cad": v_score,
            "spatial_3d": s_score,
            "planner_json": p_score,
            "overall_score": o_score,
            "rpm_limit": None if is_local else (60 if is_paid else 15),
            "tpm_limit": None if is_local else (1000000 if is_paid else 250000),
            "task_tier": "local_vision" if is_local else ("complex_3d" if is_paid else "fallback"),
        }

    def get_active_catalog(self) -> List[Dict[str, Any]]:
        """Devuelve el catálogo unificado (solo modelos habilitados) ordenado de mayor a menor inteligencia."""
        from ..config import AVAILABLE_INTERPRETER_MODELS

        with self._lock:
            ranks = self._data.get("model_ranks") or {}
            items: List[Dict[str, Any]] = []
            for prov in self._data.get("providers", []):
                pid = str(prov.get("id") or "")
                for mod in prov.get("enabled_models") or []:
                    cid = f"{pid}:{mod}"
                    r = int(ranks.get(cid, 9999))
                    items.append(self._build_catalog_item_unlocked(prov, mod, r))

            items.sort(key=lambda it: (int(it.get("intelligence_rank") or 9999), str(it.get("id") or "")))
            for idx, it in enumerate(items, start=1):
                it["intelligence_rank"] = idx

            det = next((dict(m) for m in AVAILABLE_INTERPRETER_MODELS if m["id"] == "deterministic:local"), None)
            if det is None:
                det = {
                    "id": "deterministic:local",
                    "label": "📐 Motor Determinista Local (Sin IA externa)",
                    "provider": "deterministic",
                    "model": "local",
                    "free": True,
                    "intelligence_rank": len(items) + 1,
                    "daily_limit": None,
                    "rpm_limit": None,
                    "tpm_limit": None,
                    "task_tier": "deterministic",
                }
            else:
                det["intelligence_rank"] = len(items) + 1
            items.append(det)
            return items

    @staticmethod
    def _effective_api_key(prov: Dict[str, Any]) -> str:
        """Retorna la API key efectiva: si es un proveedor base no sobrescrito en UI, lee `settings` en vivo."""
        pid = str(prov.get("id") or "")
        if not prov.get("api_key_overridden") and pid in {
            "gemini",
            "sensenova",
            "openrouter",
            "mistral",
            "anthropic",
            "openai",
        }:
            from ..config import settings

            return str(getattr(settings, f"{pid}_api_key", "") or "")
        return str(prov.get("api_key") or "")

    def resolve_model_config(self, choice_id: str) -> Optional[Dict[str, Any]]:
        """Resuelve driver, base_url, api_key y modelo real para un ID `provider_id:model_name`."""
        if not choice_id or choice_id == "deterministic:local":
            return None
        with self._lock:
            for prov in self._data.get("providers", []):
                pid = str(prov.get("id") or "")
                prefix = f"{pid}:"
                if choice_id.startswith(prefix):
                    mod = choice_id[len(prefix):]
                    ranks = self._data.get("model_ranks") or {}
                    item = self._build_catalog_item_unlocked(prov, mod, int(ranks.get(choice_id, 999)))
                    eff_key = self._effective_api_key(prov)
                    return {
                        "provider_id": pid,
                        "provider_name": prov.get("name", pid),
                        "preset": prov.get("preset", "custom"),
                        "driver": prov.get("driver", "openai_compat"),
                        "base_url": str(prov.get("base_url") or "").rstrip("/"),
                        "api_key": eff_key,
                        "api_key_overridden": bool(prov.get("api_key_overridden")),
                        "is_paid": bool(prov.get("is_paid")),
                        "is_local": bool(prov.get("is_local")),
                        "model": mod,
                        "catalog_item": item,
                    }
        return None

    def get_state_for_ui(self) -> Dict[str, Any]:
        """Retorna presets, proveedores (sin secreto completo) y lista unificada cloud+local para el modal web."""
        with self._lock:
            providers_out: List[Dict[str, Any]] = []
            unified: List[Dict[str, Any]] = []
            ranks = self._data.get("model_ranks") or {}

            for prov in self._data.get("providers", []):
                pid = str(prov.get("id") or "")
                key = self._effective_api_key(prov)
                avail = list(prov.get("available_models") or [])
                enabled_set = set(prov.get("enabled_models") or [])
                for m in prov.get("enabled_models") or []:
                    if m not in avail:
                        avail.append(m)
                providers_out.append({
                    "id": pid,
                    "name": prov.get("name", pid),
                    "preset": prov.get("preset", "custom"),
                    "driver": prov.get("driver", "openai_compat"),
                    "base_url": prov.get("base_url", ""),
                    "has_key": bool(key.strip()),
                    "api_key_masked": _mask_secret(key),
                    "is_paid": bool(prov.get("is_paid")),
                    "is_local": bool(prov.get("is_local")),
                    "available_models": avail,
                    "enabled_models": list(prov.get("enabled_models") or []),
                })
                for mod in avail:
                    cid = f"{pid}:{mod}"
                    r = int(ranks.get(cid, 9999))
                    meta = (self._data.get("model_metadata") or {}).get(cid) or {}
                    ctx_win = meta.get("context_window") or _infer_default_context_window(cid, mod, bool(prov.get("is_local")))
                    from ..config import AVAILABLE_INTERPRETER_MODELS
                    base_item = next((bm for bm in AVAILABLE_INTERPRETER_MODELS if bm["id"] == cid), None)
                    eff_dl, quota_label = self._infer_provider_quota_info(prov, mod, meta, base_item)
                    unified.append({
                        "id": cid,
                        "provider_id": pid,
                        "provider_name": prov.get("name", pid),
                        "preset": prov.get("preset", "custom"),
                        "driver": prov.get("driver", "openai_compat"),
                        "model": mod,
                        "is_paid": self._is_model_paid(prov, mod, meta),
                        "is_local": bool(prov.get("is_local")),
                        "has_key": bool(key.strip()) or bool(prov.get("is_local")),
                        "enabled": mod in enabled_set,
                        "supports_vision": meta.get("supports_vision"),
                        "intelligence_rank": r if r < 9999 else None,
                        "vision_cad": meta.get("vision_cad"),
                        "spatial_3d": meta.get("spatial_3d"),
                        "planner_json": meta.get("planner_json"),
                        "overall_score": meta.get("overall_score"),
                        "context_window": ctx_win,
                        "daily_limit": eff_dl,
                        "quota_label": quota_label,
                        "pricing_usd_per_m": meta.get("pricing_usd_per_m"),
                        "audit_warning": meta.get("audit_warning") or _KNOWN_AUDIT_WARNINGS.get(cid),
                    })

            local_avail = [
                {
                    "id": u["id"],
                    "provider_id": u["provider_id"],
                    "provider_name": u["provider_name"],
                    "model": u["model"],
                    "context_window": u["context_window"],
                }
                for u in unified
                if u["is_local"]
            ]

            unified.sort(
                key=lambda x: (
                    int(x["intelligence_rank"] or 9999),
                    -(float(x["overall_score"]) if x.get("overall_score") is not None else -1.0),
                    0 if not x["is_local"] else 1,
                    x["id"],
                )
            )
            return {
                "presets": PROVIDER_PRESETS,
                "providers": providers_out,
                "unified_models": unified,
                "local_models_available": local_avail,
                "internal_local_model": self._data.get("internal_local_model", ""),
                "rank_evaluator": self._data.get("rank_evaluator", ""),
                "rank_evaluator_options": self._get_rank_evaluator_options_unlocked(),
                "hybrid_roles": self.get_hybrid_roles(),
                "last_ranked_by": self._data.get("last_ranked_by", ""),
                "last_rank_reason": self._data.get("last_rank_reason", ""),
            }

    def upsert_provider(
        self,
        *,
        provider_id: str = "",
        name: str = "",
        preset: str = "custom",
        driver: str = "",
        base_url: str = "",
        api_key: str = "",
        is_paid: bool = False,
        is_local: Optional[bool] = None,
        initial_models: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        preset_norm = (preset or "custom").strip().lower()
        pinfo = _PRESET_MAP.get(preset_norm, _PRESET_MAP["custom"])
        resolved_driver = (driver or pinfo["driver"]).strip().lower()
        resolved_base = (base_url or pinfo["base_url"]).strip().rstrip("/")
        resolved_local = bool(pinfo.get("is_local", False)) if is_local is None else bool(is_local)
        resolved_paid = True if pinfo.get("paid_only") else bool(is_paid)
        resolved_name = (name or pinfo["label"]).strip()

        with self._lock:
            existing = self._find_provider_unlocked(provider_id) if provider_id else None
            if existing is not None:
                existing["name"] = resolved_name
                existing["preset"] = preset_norm
                existing["driver"] = resolved_driver
                existing["base_url"] = resolved_base
                if (api_key or "").strip():
                    existing["api_key"] = api_key.strip()
                    existing["api_key_overridden"] = True
                existing["is_paid"] = resolved_paid
                existing["is_local"] = resolved_local
                if initial_models:
                    for m in initial_models:
                        ms = str(m).strip()
                        if ms and ms not in existing["available_models"]:
                            existing["available_models"].append(ms)
                saved = dict(existing)
            else:
                base_slug = _slugify(provider_id or name or preset_norm)
                slug = base_slug
                idx = 2
                while self._find_provider_unlocked(slug) is not None:
                    slug = f"{base_slug}_{idx}"
                    idx += 1
                seed_models = list(initial_models or pinfo.get("default_models") or [])
                entry = {
                    "id": slug,
                    "name": resolved_name,
                    "preset": preset_norm,
                    "driver": resolved_driver,
                    "base_url": resolved_base,
                    "api_key": (api_key or "").strip(),
                    "api_key_overridden": bool((api_key or "").strip()),
                    "is_paid": resolved_paid,
                    "is_local": resolved_local,
                    "available_models": seed_models,
                    "enabled_models": [],
                    "manual_only_models": [],
                }
                self._data["providers"].append(entry)
                saved = dict(entry)

            self._sync_settings_keys(self._data["providers"])
            self._save_data()
            return saved

    def delete_provider(self, provider_id: str) -> bool:
        with self._lock:
            before = len(self._data.get("providers", []))
            self._data["providers"] = [p for p in self._data.get("providers", []) if p.get("id") != provider_id]
            removed = len(self._data["providers"]) < before
            if removed:
                prefix = f"{provider_id}:"
                self._data["model_ranks"] = {
                    k: v for k, v in (self._data.get("model_ranks") or {}).items() if not k.startswith(prefix)
                }
                self._save_data()
            return removed

    def _set_model_meta_unlocked(
        self,
        choice_id: str,
        *,
        context_window: Optional[int] = None,
        daily_limit: Optional[int] = None,
        pricing_usd_per_m: Optional[List[float]] = None,
        supports_vision: Optional[bool] = None,
        vision_cad: Optional[int] = None,
        spatial_3d: Optional[int] = None,
        planner_json: Optional[int] = None,
        overall_score: Optional[float] = None,
        score_version: Optional[int] = None,
        source: str = "",
    ) -> None:
        meta_map = self._data.setdefault("model_metadata", {})
        cur = meta_map.setdefault(choice_id, {})
        if isinstance(context_window, (int, float)) and int(context_window) > 0:
            cur["context_window"] = int(context_window)
        if daily_limit is not None and isinstance(daily_limit, (int, float)) and int(daily_limit) > 0:
            cur["daily_limit"] = int(daily_limit)
        if isinstance(pricing_usd_per_m, (list, tuple)) and len(pricing_usd_per_m) == 2:
            cur["pricing_usd_per_m"] = [float(pricing_usd_per_m[0]), float(pricing_usd_per_m[1])]
        if supports_vision is not None:
            cur["supports_vision"] = bool(supports_vision)
        if vision_cad is not None:
            cur["vision_cad"] = _clamp_score(vision_cad)
        if spatial_3d is not None:
            cur["spatial_3d"] = _clamp_score(spatial_3d)
        if planner_json is not None:
            cur["planner_json"] = _clamp_score(planner_json)
        if overall_score is not None:
            cur["overall_score"] = round(float(overall_score), 2)
        if score_version is not None:
            cur["score_version"] = int(score_version)
        if source:
            cur["source"] = source

    def estimate_call_cost_usd(
        self,
        choice_id: str,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: int = 0,
        cached_tokens: int = 0,
        now_utc: Optional[datetime] = None,
    ) -> float:
        """Estima el costo en USD de una llamada según si la API es paga o gratuita/local."""
        cid = str(choice_id or "")
        if not cid or cid == "deterministic:local" or cid.startswith("ollama:") or cid.startswith("lmstudio:") or ":free" in cid.lower():
            return 0.0
        rcfg = self.resolve_model_config(cid)
        preset = ""
        mod_name = cid.split(":", 1)[1] if ":" in cid else cid
        if rcfg is not None:
            if rcfg.get("is_local"):
                return 0.0
            preset = str(rcfg.get("preset") or "").lower()
            mod_name = str(rcfg.get("model") or mod_name)
            is_paid_call = bool(rcfg.get("is_paid")) or (preset == "openrouter" and ":free" not in cid.lower())
            if not is_paid_call:
                return 0.0
        else:
            # Modelos gratuitos base sin entrada explícita `is_paid`
            if cid.startswith(("gemini:", "sensenova:", "openrouter:", "mistral:")):
                return 0.0

        p_tok = max(0, int(prompt_tokens or 0))
        c_tok = max(0, int(completion_tokens or 0))
        if p_tok == 0 and c_tok == 0 and total_tokens > 0:
            p_tok = int(total_tokens * 0.75)
            c_tok = max(0, int(total_tokens) - p_tok)
        if p_tok == 0 and c_tok == 0:
            return 0.0

        cached_tok = min(max(0, int(cached_tokens or 0)), p_tok)
        uncached_p_tok = p_tok - cached_tok

        with self._lock:
            meta = (self._data.get("model_metadata") or {}).get(cid) or {}
            pricing = meta.get("pricing_usd_per_m")

        direct_rates: Optional[tuple[float, float, float]] = None
        if preset in _DIRECT_PRICING_PRESETS or "mimo" in mod_name.lower():
            direct_rates = _official_direct_pricing_usd_per_m(preset, mod_name, now_utc=now_utc)

        if direct_rates is not None:
            in_m, out_m, cached_in_m = direct_rates
        elif isinstance(pricing, (list, tuple)) and len(pricing) == 2:
            in_m, out_m = float(pricing[0]), float(pricing[1])
            cached_in_m = in_m * 0.1
        else:
            fallback_rates = _official_direct_pricing_usd_per_m(preset, mod_name, now_utc=now_utc)
            if fallback_rates is not None:
                in_m, out_m, cached_in_m = fallback_rates
            else:
                in_m, out_m, cached_in_m = 0.50, 1.50, 0.25

        cost = (uncached_p_tok * in_m + cached_tok * cached_in_m + c_tok * out_m) / 1_000_000.0
        return round(cost, 6)

    def get_internal_local_model(self) -> str:
        """Retorna el modelo local elegido para revisiones internas (o '' si está en automático)."""
        with self._lock:
            val = str(self._data.get("internal_local_model") or "").strip()
        if val.startswith("ollama:"):
            val = val[len("ollama:"):]
        return val

    def set_internal_local_model(self, model_id: str) -> str:
        """Guarda qué IA local se usará en revisiones internas (notas de versión / respaldo interno)."""
        clean = str(model_id or "").strip()
        if clean.startswith("ollama:"):
            clean = clean[len("ollama:"):]
        with self._lock:
            self._data["internal_local_model"] = clean
            self._save_data()
            return clean

    def _get_rank_evaluator_options_unlocked(self) -> List[Dict[str, str]]:
        """Lista opciones de evaluador disponibles según los proveedores configurados."""
        opts: List[Dict[str, str]] = [
            {"value": "", "label": "Evaluador: SenseNova (Auto)"},
        ]
        for prov in self._data.get("providers", []):
            pid = str(prov.get("id") or "")
            pname = str(prov.get("name") or pid)
            if prov.get("is_local"):
                if prov.get("available_models"):
                    opts.append({"value": pid, "label": f"Evaluador: {pname} (Local)"})
                continue
            if self._effective_api_key(prov).strip():
                opts.append({"value": pid, "label": f"Evaluador: {pname}"})
                if pid == "sensenova" or str(prov.get("preset") or "").lower() == "sensenova":
                    sn_models = set(prov.get("available_models") or []) | set(prov.get("default_models") or []) | {"sensenova-6.9-flash"}
                    if "sensenova-6.9-flash" in sn_models:
                        opts.append({
                            "value": f"{pid}:sensenova-6.9-flash",
                            "label": "Evaluador: SenseNova 6.9 Flash (1M ctx · Gratis)",
                        })
        opts.append({"value": "heuristica", "label": "Evaluador: Solo heurística (0 tokens)"})
        return opts

    def get_rank_evaluator(self) -> str:
        with self._lock:
            return str(self._data.get("rank_evaluator") or "").strip()

    def set_rank_evaluator(self, evaluator: str) -> str:
        clean = str(evaluator or "").strip()
        with self._lock:
            self._data["rank_evaluator"] = clean
            self._save_data()
            return clean

    @staticmethod
    def _normalize_thinking_choice(val: Any, default: str) -> str:
        clean = str(val or "").strip().lower()
        if clean in ("auto", "minimal", "low", "medium", "high"):
            return clean
        return default

    @staticmethod
    def _normalize_audit_mode(val: Any, default: str = "conditional") -> str:
        clean = str(val or "").strip().lower()
        if clean in ("conditional", "always", "never"):
            return clean
        return default

    @staticmethod
    def _clean_interactive_role_id(val: Any) -> str:
        s = str(val or "").strip()
        if s.lower().endswith(":batch"):
            return s[:-6]
        return s

    def get_hybrid_roles(self) -> Dict[str, str]:
        """Retorna modelos y niveles de pensamiento fijados por etapa para Modo Híbrido ('' = automático)."""
        with self._lock:
            raw = self._data.get("hybrid_roles") or {}
            return {
                "vision": self._clean_interactive_role_id(raw.get("vision")),
                "vision_thinking": self._normalize_thinking_choice(raw.get("vision_thinking"), "medium"),
                "critic_visual": self._clean_interactive_role_id(raw.get("critic_visual")),
                "critic_thinking": self._normalize_thinking_choice(raw.get("critic_thinking"), "low"),
                "audit_mode": self._normalize_audit_mode(raw.get("audit_mode"), "conditional"),
                "planner": str(raw.get("planner") or "").strip(),
                "builder_3d": str(raw.get("builder_3d") or "").strip(),
            }

    def set_hybrid_roles(self, roles: Dict[str, Any]) -> Dict[str, str]:
        """Guarda qué modelo y nivel de pensamiento ejecutan cada etapa del flujo v4."""
        with self._lock:
            cur = self.get_hybrid_roles()
            for k in ("vision", "critic_visual", "planner", "builder_3d"):
                if k in roles:
                    cur[k] = self._clean_interactive_role_id(roles.get(k))
            if "vision_thinking" in roles:
                cur["vision_thinking"] = self._normalize_thinking_choice(roles.get("vision_thinking"), "medium")
            if "critic_thinking" in roles:
                cur["critic_thinking"] = self._normalize_thinking_choice(roles.get("critic_thinking"), "low")
            if "audit_mode" in roles:
                cur["audit_mode"] = self._normalize_audit_mode(roles.get("audit_mode"), "conditional")
            self._data["hybrid_roles"] = cur
            self._save_data()
            return cur

    def _lookup_official_specs_with_google_search(self, missing_items: List[Dict[str, Any]]) -> int:
        """Consulta la web oficial vía Google Search Grounding (Gemini REST) solo para modelos sin datos oficiales.
        Nunca inventa valores: solo guarda campos explícitamente verificados en los resultados de búsqueda.
        """
        if not missing_items:
            return 0
        with self._lock:
            g_prov = self._find_provider_unlocked("gemini")
            g_key = self._effective_api_key(g_prov).strip() if g_prov else ""
        if not g_key:
            return 0

        batch = missing_items[:25]
        prompt = (
            "Search official provider documentation for these exact AI models and extract ONLY verified numbers "
            "explicitly stated in official docs. NEVER guess or invent any number; use null if not explicitly found.\n"
            "Return ONLY a JSON array of objects with keys: "
            '{"id": str, "daily_limit": int|null, "context_window": int|null, "pricing_in_usd_per_1m": float|null, "pricing_out_usd_per_1m": float|null}.\n'
            f"Models:\n{json.dumps(batch, ensure_ascii=False)}"
        )
        url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
        headers = {"Content-Type": "application/json", "x-goog-api-key": g_key}
        payload = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "tools": [{"google_search": {}}],
            "generationConfig": {"temperature": 0.0, "maxOutputTokens": 4096},
        }
        try:
            raw = _http_post_json(url, payload, headers=headers, timeout=22.0)
            parts = (((raw.get("candidates") or [{}])[0]).get("content") or {}).get("parts") or []
            txt = "".join(str(p.get("text") or "") for p in parts).strip()
            m = re.search(r"\[[\s\S]*\]", txt)
            if not m:
                return 0
            arr = json.loads(m.group(0))
            if not isinstance(arr, list):
                return 0
            valid_ids = {it["id"] for it in batch}
            updated = 0
            with self._lock:
                for row in arr:
                    if not isinstance(row, dict):
                        continue
                    cid = str(row.get("id") or "")
                    if cid not in valid_ids:
                        continue
                    dl = row.get("daily_limit")
                    cw = row.get("context_window")
                    pin = row.get("pricing_in_usd_per_1m")
                    pout = row.get("pricing_out_usd_per_1m")
                    price_pair = (
                        [float(pin), float(pout)]
                        if isinstance(pin, (int, float)) and isinstance(pout, (int, float)) and (pin > 0 or pout > 0)
                        else None
                    )
                    if dl or cw or price_pair:
                        self._set_model_meta_unlocked(
                            cid,
                            context_window=int(cw) if isinstance(cw, (int, float)) and cw > 0 else None,
                            daily_limit=int(dl) if isinstance(dl, (int, float)) and dl > 0 else None,
                            pricing_usd_per_m=price_pair,
                            source="google_search_official",
                        )
                        updated += 1
                if updated:
                    self._save_data()
            return updated
        except Exception as exc:
            logger.debug(f"[ProviderRegistry._lookup_official_specs_with_google_search] Omitido: {exc}")
            return 0

    def fetch_provider_models(self, provider_id: str) -> Dict[str, Any]:
        with self._lock:
            prov = self._find_provider_unlocked(provider_id)
            if prov is None:
                return {"ok": False, "models": [], "error": f"Proveedor '{provider_id}' no encontrado."}
            driver = str(prov.get("driver") or "openai_compat")
            base_url = str(prov.get("base_url") or "").rstrip("/")
            api_key = self._effective_api_key(prov).strip()
            preset = str(prov.get("preset") or "custom")
            fallback_defaults = list(_PRESET_MAP.get(preset, {}).get("default_models") or prov.get("available_models") or [])

        models: List[str] = []
        ctx_updates: Dict[str, int] = {}
        error_msg = ""
        try:
            if driver == "gemini":
                if not api_key:
                    raise ValueError("Falta API Key para consultar modelos de Gemini.")
                url = f"{base_url}/models?key={urllib.parse.quote(api_key)}&pageSize=100"
                data = _http_get_json(url)
                for m in data.get("models") or []:
                    methods = m.get("supportedGenerationMethods") or []
                    if "generateContent" not in methods:
                        continue
                    name = str(m.get("name") or "")
                    if name.startswith("models/"):
                        name = name[len("models/"):]
                    if name and name not in models:
                        models.append(name)
                    inl = m.get("inputTokenLimit")
                    if name and isinstance(inl, (int, float)) and int(inl) > 0:
                        ctx_updates[name] = int(inl)
            elif driver == "ollama":
                url = f"{base_url}/api/tags"
                data = _http_get_json(url, timeout=5.0)
                for m in data.get("models") or []:
                    name = str(m.get("name") or "").strip()
                    if name and name not in models:
                        models.append(name)
                    try:
                        show = _http_post_json(f"{base_url}/api/show", {"name": name}, timeout=2.5)
                        c_val = _extract_ollama_context_from_show(show)
                        if c_val:
                            ctx_updates[name] = c_val
                    except Exception:
                        pass
            elif driver == "anthropic":
                if not api_key:
                    raise ValueError("Falta API Key de Anthropic.")
                headers = {"x-api-key": api_key, "anthropic-version": "2023-06-01"}
                data = _http_get_json(f"{base_url}/models", headers=headers)
                for m in data.get("data") or []:
                    mid = str(m.get("id") or "").strip()
                    if mid and mid not in models:
                        models.append(mid)
            else:
                if not base_url:
                    raise ValueError("Falta Base URL del proveedor.")
                headers = {}
                if api_key:
                    headers["Authorization"] = f"Bearer {api_key}"
                data = _http_get_json(f"{base_url}/models", headers=headers)
                raw_list = data.get("data") if isinstance(data, dict) else None
                if raw_list is None and isinstance(data, dict):
                    raw_list = data.get("models")
                for m in raw_list or []:
                    if isinstance(m, dict):
                        mid = str(m.get("id") or m.get("name") or "").strip()
                        raw_ctx = (
                            m.get("context_window")
                            or m.get("context_length")
                            or m.get("max_context_length")
                            or m.get("input_token_limit")
                        )
                        if mid and isinstance(raw_ctx, (int, float)) and int(raw_ctx) > 0:
                            ctx_updates[mid] = int(raw_ctx)
                    else:
                        mid = str(m).strip()
                    if mid and mid not in models:
                        models.append(mid)
        except Exception as exc:
            error_msg = str(exc)
            logger.warning(f"[ProviderRegistry.fetch_provider_models:{provider_id}] {exc}")

        with self._lock:
            prov = self._find_provider_unlocked(provider_id)
            if prov is None:
                return {"ok": False, "models": [], "error": "Proveedor eliminado."}
            merged = list(models)
            for old in prov.get("enabled_models") or []:
                if old not in merged:
                    merged.append(old)
            if not merged:
                merged = list(fallback_defaults)
            prov["available_models"] = merged
            for mod_name, ctx_val in ctx_updates.items():
                self._set_model_meta_unlocked(f"{provider_id}:{mod_name}", context_window=ctx_val, source="api_models")
            self._save_data()
            return {
                "ok": bool(models) and not error_msg,
                "models": merged,
                "fetched_count": len(models),
                "context_updates": len(ctx_updates),
                "error": error_msg,
            }

    def detect_local_models(self) -> Dict[str, Any]:
        """Detecta automáticamente modelos locales en Ollama (11434) y LM Studio (1234) junto con su contexto real."""
        from ..config import settings

        ollama_url = (settings.ollama_base_url or "http://127.0.0.1:11434").rstrip("/")
        lmstudio_url = "http://127.0.0.1:1234/v1"

        ollama_models: List[str] = []
        ollama_ctx: Dict[str, int] = {}
        ollama_ok = False
        try:
            data = _http_get_json(f"{ollama_url}/api/tags", timeout=3.5)
            ollama_ok = True
            for m in data.get("models") or []:
                name = str(m.get("name") or "").strip()
                if name and name not in ollama_models:
                    ollama_models.append(name)
                    try:
                        show = _http_post_json(f"{ollama_url}/api/show", {"name": name}, timeout=2.5)
                        c_val = _extract_ollama_context_from_show(show)
                        if c_val:
                            ollama_ctx[name] = c_val
                    except Exception:
                        pass
        except Exception:
            pass

        lmstudio_models: List[str] = []
        lmstudio_ctx: Dict[str, int] = {}
        lmstudio_ok = False
        try:
            data = _http_get_json(f"{lmstudio_url}/models", timeout=3.0)
            lmstudio_ok = True
            for m in data.get("data") or []:
                if isinstance(m, dict):
                    mid = str(m.get("id") or "").strip()
                    raw_ctx = m.get("max_context_length") or m.get("context_length")
                    if mid and isinstance(raw_ctx, (int, float)) and int(raw_ctx) > 0:
                        lmstudio_ctx[mid] = int(raw_ctx)
                else:
                    mid = str(m).strip()
                if mid and mid not in lmstudio_models:
                    lmstudio_models.append(mid)
        except Exception:
            pass

        with self._lock:
            if ollama_ok or ollama_models:
                p_ol = self._find_provider_unlocked("ollama")
                if p_ol is None:
                    p_ol = {
                        "id": "ollama",
                        "name": "Ollama (Local)",
                        "preset": "ollama",
                        "driver": "ollama",
                        "base_url": ollama_url,
                        "api_key": "",
                        "is_paid": False,
                        "is_local": True,
                        "available_models": [],
                        "enabled_models": [],
                        "manual_only_models": [],
                    }
                    self._data["providers"].append(p_ol)
                p_ol["base_url"] = ollama_url
                merged = list(ollama_models)
                for prev in p_ol.get("enabled_models") or []:
                    if prev not in merged:
                        merged.append(prev)
                p_ol["available_models"] = merged
                for mod_name, ctx_val in ollama_ctx.items():
                    self._set_model_meta_unlocked(f"ollama:{mod_name}", context_window=ctx_val, source="ollama_show")

            if lmstudio_ok or lmstudio_models:
                p_lm = self._find_provider_unlocked("lmstudio")
                if p_lm is None:
                    p_lm = {
                        "id": "lmstudio",
                        "name": "LM Studio (Local OpenAI-Compat)",
                        "preset": "lmstudio",
                        "driver": "openai_compat",
                        "base_url": lmstudio_url,
                        "api_key": "lm-studio",
                        "is_paid": False,
                        "is_local": True,
                        "available_models": [],
                        "enabled_models": [],
                        "manual_only_models": [],
                    }
                    self._data["providers"].append(p_lm)
                p_lm["available_models"] = list(lmstudio_models)
                for mod_name, ctx_val in lmstudio_ctx.items():
                    self._set_model_meta_unlocked(f"lmstudio:{mod_name}", context_window=ctx_val, source="lmstudio_models")

            self._save_data()

        return {
            "ok": ollama_ok or lmstudio_ok,
            "ollama": {"online": ollama_ok, "models": ollama_models, "contexts": ollama_ctx},
            "lmstudio": {"online": lmstudio_ok, "models": lmstudio_models, "contexts": lmstudio_ctx},
        }

    def update_model_selection(
        self,
        enabled_ids: Optional[List[str]] = None,
        manual_add: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Actualiza los modelos marcados para aparecer en el desplegable principal (y opcionalmente agrega uno manual)."""
        with self._lock:
            if manual_add:
                pid = str(manual_add.get("provider_id") or "").strip()
                mod = str(manual_add.get("model") or "").strip()
                prov = self._find_provider_unlocked(pid)
                if prov is None:
                    raise ValueError(f"Proveedor '{pid}' no encontrado.")
                if not mod:
                    raise ValueError("El nombre/ID del modelo no puede estar vacío.")
                if mod not in prov["available_models"]:
                    prov["available_models"].append(mod)
                if mod not in prov["enabled_models"]:
                    prov["enabled_models"].append(mod)
                cid = f"{pid}:{mod}"
                if cid not in (self._data.get("model_ranks") or {}):
                    self._data["model_ranks"][cid] = self._next_rank_unlocked()

            if enabled_ids is not None:
                wanted = {str(x).strip() for x in enabled_ids if str(x).strip()}
                ranks = self._data.setdefault("model_ranks", {})
                for prov in self._data.get("providers", []):
                    pid = str(prov.get("id") or "")
                    new_enabled: List[str] = []
                    for mod in prov.get("available_models") or []:
                        cid = f"{pid}:{mod}"
                        if cid in wanted:
                            new_enabled.append(mod)
                            if cid not in ranks:
                                ranks[cid] = self._next_rank_unlocked()
                    # Conservar cualquier modelo seleccionado que no estuviera en available_models
                    prefix = f"{pid}:"
                    for w in wanted:
                        if w.startswith(prefix):
                            m = w[len(prefix):]
                            if m and m not in new_enabled:
                                new_enabled.append(m)
                                if m not in prov["available_models"]:
                                    prov["available_models"].append(m)
                                if w not in ranks:
                                    ranks[w] = self._next_rank_unlocked()
                    prov["enabled_models"] = new_enabled

            self._save_data()
            return self.get_state_for_ui()

    def rank_enabled_models_with_local_ai(self) -> Dict[str, Any]:
        """Ordena de más inteligente a menos inteligente los modelos habilitados usando la IA local más capaz conectada."""
        from .local_ollama import local_ollama

        with self._lock:
            enabled_entries: List[tuple[str, Dict[str, Any], str]] = []
            for prov in self._data.get("providers", []):
                pid = str(prov.get("id") or "")
                for mod in prov.get("enabled_models") or []:
                    enabled_entries.append((f"{pid}:{mod}", prov, mod))

        if not enabled_entries:
            return {
                "ok": True,
                "ranked_by": "none",
                "reason": "No hay modelos habilitados para ordenar.",
                "ordered_ids": [],
            }

        enabled_ids = [cid for cid, _, _ in enabled_entries]
        prov_by_id = {cid: prov for cid, prov, _ in enabled_entries}

        # Seleccionar el modelo local elegido para revisiones internas (o el más inteligente disponible en Ollama)
        chosen_internal = self.get_internal_local_model()
        local_model = chosen_internal
        if not local_model:
            try:
                local_model = (
                    local_ollama.pick_vision_model()
                    or local_ollama.pick_coder_model()
                    or local_ollama.pick_text_advisor_model()
                    or ""
                )
            except Exception:
                local_model = ""

        ordered_ids: List[str] = []
        reason = ""
        ranked_by = "heuristica"

        if local_model:
            items_desc = [
                {
                    "id": cid,
                    "provider": prov.get("name", prov.get("id")),
                    "model": mod,
                    "is_paid": bool(prov.get("is_paid")),
                    "is_local": bool(prov.get("is_local")),
                }
                for cid, prov, mod in enabled_entries
            ]
            prompt = (
                "Ordena la siguiente lista de modelos de IA de MÁS INTELIGENTE a MENOS INTELIGENTE "
                "para leer planos técnicos mecánicos (PDF/imagen), razonar geometría 3D en SolidCraft "
                "y generar JSON estructurado sin errores.\n"
                "Reglas:\n"
                "- Incluye EXACTAMENTE todos los `id` proporcionados, sin inventar ni omitir ninguno.\n"
                "- Modelos frontier/pro/reasoning/visón grande de nube suelen superar a modelos lite y locales pequeños.\n\n"
                f"MODELOS:\n{json.dumps(items_desc, ensure_ascii=False, indent=2)}"
            )
            try:
                res = local_ollama.chat_structured(
                    model=local_model,
                    prompt=prompt,
                    response_model=_RankingResponse,
                    system_prompt="Eres un evaluador experto de capacidades de LLMs/VLMs para ingeniería CAD. Responde solo JSON.",
                    num_predict=600,
                    timeout=45.0,
                )
                valid_set = set(enabled_ids)
                seen: set[str] = set()
                for cid in res.ordered_ids:
                    if cid in valid_set and cid not in seen:
                        ordered_ids.append(cid)
                        seen.add(cid)
                # Anexar faltantes preservando heurística si la IA local omitió alguno
                missing = [cid for cid in enabled_ids if cid not in seen]
                missing.sort(key=lambda cid: self._heuristic_rank_score(cid, prov_by_id[cid]))
                ordered_ids.extend(missing)
                ranked_by = f"ollama:{local_model}"
                reason = res.reason or f"Ordenado por IA local ({local_model})"
            except Exception as exc:
                logger.warning(f"[ProviderRegistry.rank_local_ai] IA local ({local_model}) falló, usando heurística: {exc}")
                ordered_ids = []

        if not ordered_ids:
            ordered_ids = sorted(
                enabled_ids,
                key=lambda cid: self._heuristic_rank_score(cid, prov_by_id[cid]),
            )
            ranked_by = "heuristica"
            reason = "Ordenado por capacidad estimada de familia/parámetros (Ollama local no disponible)."

        with self._lock:
            ranks = self._data.setdefault("model_ranks", {})
            for idx, cid in enumerate(ordered_ids, start=1):
                ranks[cid] = idx
            self._data["last_ranked_by"] = ranked_by
            self._data["last_rank_reason"] = reason
            self._save_data()

        return {
            "ok": True,
            "ranked_by": ranked_by,
            "reason": reason,
            "ordered_ids": ordered_ids,
        }

    @staticmethod
    def _fetch_openrouter_public_catalog() -> Dict[str, Any]:
        """Consulta el catálogo público gratuito de OpenRouter (sin key) para completar contexto, precios y modalidad."""
        ctx_map: Dict[str, int] = {}
        pricing_map: Dict[str, List[float]] = {}
        vision_map: Dict[str, bool] = {}
        non_cad_set: set[str] = set()
        free_deepseek: List[str] = []
        free_nemotron: List[tuple[str, int]] = []
        try:
            raw = _http_get_json("https://openrouter.ai/api/v1/models", timeout=9.0)
            for m in raw.get("data") or []:
                if not isinstance(m, dict):
                    continue
                mid = str(m.get("id") or "").strip()
                if not mid:
                    continue
                low = mid.lower()
                short = low.split("/", 1)[-1].split(":", 1)[0]

                ctx = m.get("context_length")
                if isinstance(ctx, (int, float)) and int(ctx) > 0:
                    c_int = int(ctx)
                    ctx_map[low] = c_int
                    if short and short not in ctx_map:
                        ctx_map[short] = c_int
                else:
                    c_int = 0

                arch = m.get("architecture")
                if isinstance(arch, dict):
                    in_mods = [str(x).lower() for x in (arch.get("input_modalities") or [])]
                    out_mods = [str(x).lower() for x in (arch.get("output_modalities") or [])]
                    mod_str = str(arch.get("modality") or "").lower()
                    has_vis: Optional[bool] = None
                    if in_mods:
                        has_vis = "image" in in_mods or "video" in in_mods
                    elif mod_str:
                        in_part = mod_str.split("->", 1)[0]
                        has_vis = "image" in in_part or "video" in in_part
                    if has_vis is not None:
                        vision_map[low] = has_vis
                        if short and short not in vision_map:
                            vision_map[short] = has_vis
                    if out_mods and "text" not in out_mods:
                        non_cad_set.add(low)
                        if short:
                            non_cad_set.add(short)

                pr = m.get("pricing")
                if isinstance(pr, dict) and ":free" not in low:
                    try:
                        p_in = float(pr.get("prompt") or 0.0) * 1_000_000.0
                        p_out = float(pr.get("completion") or 0.0) * 1_000_000.0
                        if p_in > 0 or p_out > 0:
                            pair = [round(p_in, 4), round(p_out, 4)]
                            pricing_map[low] = pair
                            if short and short not in pricing_map:
                                pricing_map[short] = pair
                    except (TypeError, ValueError):
                        pass

                if ":free" in low:
                    if "deepseek" in low:
                        free_deepseek.append(mid)
                    elif "nemotron" in low and c_int >= 128_000:
                        free_nemotron.append((mid, c_int))
        except Exception as exc:
            logger.debug(f"[ProviderRegistry._fetch_openrouter_public_catalog] Omitido: {exc}")
        free_nemotron.sort(key=lambda pair: -pair[1])
        return {
            "ctx_map": ctx_map,
            "pricing_map": pricing_map,
            "vision_map": vision_map,
            "non_cad_set": non_cad_set,
            "free_deepseek": free_deepseek,
            "free_nemotron": [mid for mid, _ in free_nemotron],
        }

    def _pick_evaluator_candidates(
        self,
        evaluator: str,
        free_deepseek: List[str],
        free_nemotron: List[str],
    ) -> List[tuple[str, str, str]]:
        """Retorna lista ordenada de candidatos evaluadores: [(tracking_id, provider_id, model_name)]."""
        ev = (evaluator or "").strip()
        if ev == "heuristica":
            return []

        with self._lock:
            provs = {str(p.get("id") or ""): p for p in self._data.get("providers", [])}

        def _default_model_for_prov(pid: str, prov: Dict[str, Any]) -> List[str]:
            preset = str(prov.get("preset") or pid).lower()
            avail = list(prov.get("available_models") or [])
            if pid == "sensenova" or preset == "sensenova":
                preferred_sn = ["sensenova-6.9-flash", "sensenova-6.8-flash", "sensenova-6.8-flash-lite"]
                if avail:
                    avail_set = set(avail)
                    ordered_sn = [m for m in preferred_sn if m in avail_set or m == "sensenova-6.9-flash"]
                    return ordered_sn or avail[:2]
                return preferred_sn[:2]
            if pid == "openrouter" or preset == "openrouter":
                out: List[str] = []
                if free_deepseek:
                    out.append(free_deepseek[0])
                if free_nemotron:
                    out.append(free_nemotron[0])
                return out or avail[:2]
            if preset == "gemini":
                preferred = [m for m in avail if "flash" in m.lower() and "lite" not in m.lower()]
                return (preferred or avail)[:2]
            if preset == "deepseek":
                return ["deepseek-chat"] if "deepseek-chat" in avail else avail[:1]
            if preset == "ollama":
                chosen = self.get_internal_local_model()
                return [chosen] if chosen else avail[:1]
            return avail[:2]

        candidates: List[tuple[str, str, str]] = []
        seen: set[str] = set()

        def _add_prov(pid: str) -> None:
            prov = provs.get(pid)
            if not prov:
                return
            is_loc = bool(prov.get("is_local"))
            if not is_loc and not self._effective_api_key(prov).strip():
                return
            for mod in _default_model_for_prov(pid, prov):
                cid = f"{pid}:{mod}"
                if mod and cid not in seen:
                    seen.add(cid)
                    candidates.append((cid, pid, mod))

        if ev and ":" in ev:
            pid_part, mod_part = ev.split(":", 1)
            if pid_part in provs:
                candidates.append((ev, pid_part, mod_part))
                seen.add(ev)
        elif ev and ev in provs:
            _add_prov(ev)

        # Prioridad predeterminada: SenseNova primero, luego alternativas gratuitas/configuradas
        for fallback_pid in ("sensenova", "openrouter", "gemini", "deepseek_api_2", "deepseek", "xiaomi_mimo", "mistral", "ollama"):
            _add_prov(fallback_pid)

        return candidates

    def _score_models_in_batches(
        self,
        entries: List[tuple[str, Dict[str, Any], str, bool]],
        candidates: List[tuple[str, str, str]],
        active_evaluator: str = "",
    ) -> tuple[Dict[str, tuple[int, int, int]], str, str]:
        """Puntúa modelos en lotes de ~35 usando la IA evaluadora elegida (con respaldo y guardado incremental)."""
        from concurrent.futures import ThreadPoolExecutor, as_completed
        from . import _REQUEST_TIMEOUT_OVERRIDE, _build_provider

        results: Dict[str, tuple[int, int, int]] = {}
        if not entries:
            return results, "none", "Sin modelos para evaluar."

        if not candidates:
            for cid, prov, _, has_vis in entries:
                results[cid] = self._heuristic_cad_scores(cid, prov, has_vis)
            return results, "heuristica", "Puntuado por heurística calibrada (0 tokens)."

        batch_size = 35
        batches = [entries[i:i + batch_size] for i in range(0, len(entries), batch_size)]
        used_cids: List[str] = []
        last_reason = ""

        def _eval_batch(batch: List[tuple[str, Dict[str, Any], str, bool]]) -> tuple[Dict[str, tuple[int, int, int]], str, str]:
            items_desc = [
                {
                    "id": cid,
                    "model": mod,
                    "vision": has_vis,
                    "paid": bool(prov.get("is_paid")),
                    "local": bool(prov.get("is_local")),
                }
                for cid, prov, mod, has_vis in batch
            ]
            prompt = (
                "Evalúa cada modelo de IA para una app de ingeniería CAD que lee planos mecánicos 2D y genera piezas 3D en SolidCraft.\n"
                "Asigna 3 puntajes ENTEROS REALISTAS de 0 a 98 (porcentaje real de éxito esperado; NINGÚN modelo actual llega a 99-100):\n"
                "- `vision_cad`: leer cotas, líneas ocultas, cortes y comparar silueta 3D vs plano. Si `vision` es false, DEBE ser 0.\n"
                "- `spatial_3d`: razonar geometría 3D, extrusiones, revoluciones, booleanas y secuencias SolidCraft.\n"
                "- `planner_json`: descomponer piezas, planificar pasos y generar JSON estricto sin errores.\n"
                "Anclas de calibración:\n"
                "- Frontera top (Claude Opus 4 / GPT-5 / Gemini 2.5-3.x Pro): 94-97\n"
                "- Muy altos (Sonnet 4 / GPT-4.1 / GPT-4o / o3): 89-93\n"
                "- Rápidos fuertes (Gemini Flash / DeepSeek V3-R1 / MiMo Pro): 82-89 (DeepSeek texto tiene vision_cad=0)\n"
                "- Ligeros/medios (Flash-Lite / SenseNova 6.8 / Ministral 14B / Gemma 4 31B / 32B-70B): 68-80\n"
                "- Locales pequeños (7B-9B / 4B / mini / nano): 42-64\n"
                "Devuelve TODOS los `id` del lote en `scores`.\n\n"
                f"MODELOS:\n{json.dumps(items_desc, ensure_ascii=False)}"
            )
            for track_id, pid, mod_u in candidates:
                tok = _REQUEST_TIMEOUT_OVERRIDE.set(60.0)
                try:
                    cli = _build_provider(
                        provider_name=pid,
                        model_name=mod_u,
                        base_url="",
                        api_key="",
                        tracking_id=track_id,
                    )
                    res = cli.generate_structured(
                        prompt=prompt,
                        response_model=_BatchScoreResponse,
                        system_prompt="Eres evaluador técnico de LLMs/VLMs para CAD 3D. Responde solo JSON válido.",
                    )
                    if isinstance(res, _BatchScoreResponse) and res.scores:
                        batch_map: Dict[str, tuple[int, int, int]] = {}
                        vis_lookup = {cid: hv for cid, _, _, hv in batch}
                        for sc in res.scores:
                            if sc.id in vis_lookup:
                                v = _clamp_score(sc.vision_cad) if vis_lookup[sc.id] else 0
                                s = _clamp_score(sc.spatial_3d)
                                p = _clamp_score(sc.planner_json)
                                batch_map[sc.id] = (v, s, p)
                        if batch_map:
                            return batch_map, track_id, res.reason
                except Exception as exc:
                    logger.warning(f"[ProviderRegistry._score_models_in_batches] {track_id} falló en lote: {exc}")
                finally:
                    _REQUEST_TIMEOUT_OVERRIDE.reset(tok)

            # Fallback heurístico para este lote si fallaron los evaluadores
            fb = {cid: self._heuristic_cad_scores(cid, prov, hv) for cid, prov, _, hv in batch}
            return fb, "heuristica", "Respaldo heurístico por fallo en lote."

        with ThreadPoolExecutor(max_workers=min(4, len(batches))) as pool:
            futs = [pool.submit(_eval_batch, b) for b in batches]
            for fut in as_completed(futs):
                b_map, b_used, b_reason = fut.result()
                results.update(b_map)
                if b_used and b_used not in used_cids:
                    used_cids.append(b_used)
                if b_reason and not last_reason:
                    last_reason = b_reason
                # Guardar incrementalmente cada lote para no perder progreso si se interrumpe
                if b_map:
                    with self._lock:
                        for cid, (v, s, p) in b_map.items():
                            self._set_model_meta_unlocked(
                                cid,
                                vision_cad=v,
                                spatial_3d=s,
                                planner_json=p,
                                overall_score=_compute_overall_score(v, s, p),
                                score_version=_SCORE_VERSION,
                                source=b_used or "batch",
                            )
                        self._data["last_rank_evaluator"] = active_evaluator
                        self._save_data()

        # Completar cualquier ID que la IA haya omitido en algún lote
        for cid, prov, _, has_vis in entries:
            if cid not in results:
                results[cid] = self._heuristic_cad_scores(cid, prov, has_vis)

        primary_used = next((u for u in used_cids if u != "heuristica"), used_cids[0] if used_cids else "heuristica")
        return results, primary_used, last_reason

    def discover_and_rank_all_models(
        self,
        evaluator: Optional[str] = None,
        force_rescore: bool = False,
    ) -> Dict[str, Any]:
        """Flujo unificado: detecta locales, refresca modelos de todas las APIs, actualiza contextos/modalidad
        y puntúa los 555+ modelos en 3 ejes CAD (vision_cad, spatial_3d, planner_json) por lotes."""
        from .quota_tracker import quota_tracker

        if evaluator is not None:
            self.set_rank_evaluator(evaluator)
        active_evaluator = self.get_rank_evaluator()

        # 1) Locales + su context_length real
        local_det = self.detect_local_models()

        # 2) Proveedores cloud con clave configurada
        with self._lock:
            cloud_ids = [
                str(p["id"])
                for p in self._data.get("providers", [])
                if not p.get("is_local") and self._effective_api_key(p).strip()
            ]
        cloud_results: Dict[str, Any] = {}
        for pid in cloud_ids:
            cloud_results[pid] = self.fetch_provider_models(pid)

        if "openrouter" in cloud_ids:
            try:
                quota_tracker.sync_openrouter_account_quota(force=True)
            except Exception:
                pass

        # 3) Catálogo público OpenRouter para context_window, pricing y modalidad (visión/no-CAD)
        pub = self._fetch_openrouter_public_catalog()
        ctx_map: Dict[str, int] = pub.get("ctx_map") or {}
        pricing_map: Dict[str, List[float]] = pub.get("pricing_map") or {}
        vision_map: Dict[str, bool] = pub.get("vision_map") or {}
        non_cad_set: set[str] = pub.get("non_cad_set") or set()

        with self._lock:
            from ..config import AVAILABLE_INTERPRETER_MODELS

            seed_daily_limits = {
                str(it.get("id")): it.get("daily_limit")
                for it in AVAILABLE_INTERPRETER_MODELS
                if it.get("id") and it.get("daily_limit") is not None
            }
            all_entries: List[tuple[str, Dict[str, Any], str, bool]] = []
            for prov in self._data.get("providers", []):
                pid = str(prov.get("id") or "")
                for mod in prov.get("available_models") or []:
                    cid = f"{pid}:{mod}"
                    mod_low = mod.lower()
                    short = mod_low.split("/", 1)[-1].split(":", 1)[0]
                    meta = (self._data.get("model_metadata") or {}).get(cid) or {}

                    if cid in seed_daily_limits:
                        self._set_model_meta_unlocked(cid, daily_limit=int(seed_daily_limits[cid]))
                    elif pid == "gemini" and meta.get("daily_limit") == 250:
                        meta.pop("daily_limit", None)

                    if not meta.get("context_window"):
                        matched_ctx = ctx_map.get(mod_low) or ctx_map.get(short) or _KNOWN_DEFAULT_CONTEXT.get(cid)
                        if matched_ctx:
                            self._set_model_meta_unlocked(cid, context_window=matched_ctx, source="openrouter_public")

                    prov_preset = str(prov.get("preset") or "").lower()
                    if prov.get("is_paid") or prov_preset == "openrouter":
                        official = (
                            _official_direct_pricing_usd_per_m(prov_preset, mod)
                            if (prov_preset in _DIRECT_PRICING_PRESETS or "mimo" in mod_low)
                            else None
                        )
                        if official is not None:
                            self._set_model_meta_unlocked(cid, pricing_usd_per_m=[official[0], official[1]])
                        else:
                            matched_price = pricing_map.get(mod_low) or pricing_map.get(short)
                            if matched_price:
                                self._set_model_meta_unlocked(cid, pricing_usd_per_m=matched_price)

                    # Determinar soporte real de visión
                    matched_vis = vision_map.get(mod_low)
                    if matched_vis is None:
                        matched_vis = vision_map.get(short)
                    if matched_vis is not None:
                        has_vis = bool(matched_vis)
                        self._set_model_meta_unlocked(cid, supports_vision=has_vis)
                    elif "supports_vision" in meta:
                        has_vis = bool(meta["supports_vision"])
                    else:
                        has_vis = not (
                            _is_non_cad_model(cid, mod)
                            or (
                                (str(prov.get("preset") or "").lower() == "deepseek" or "deepseek" in mod_low)
                                and not any(t in mod_low for t in ("vl", "vision", "omni"))
                            )
                            or any(t in mod_low for t in ("codestral", "recursive/flint", "qwen3.5:4b"))
                        )

                    all_entries.append((cid, prov, mod, has_vis))
            self._save_data()

        # 3b) Búsqueda web oficial (Google Search Grounding) para modelos seleccionados que sigan sin datos oficiales
        with self._lock:
            meta_map_now = self._data.get("model_metadata") or {}
            enabled_missing: List[Dict[str, Any]] = []
            for prov in self._data.get("providers", []):
                pid = str(prov.get("id") or "")
                for mod in prov.get("enabled_models") or []:
                    cid = f"{pid}:{mod}"
                    m = meta_map_now.get(cid) or {}
                    if m.get("source") == "google_search_official":
                        continue
                    needs_price = self._is_model_paid(prov, mod, m) and not m.get("pricing_usd_per_m")
                    needs_ctx = not m.get("context_window")
                    if needs_price or needs_ctx:
                        enabled_missing.append({"id": cid, "provider": prov.get("name", pid), "model": mod})
        if enabled_missing:
            self._lookup_official_specs_with_google_search(enabled_missing)

        if not all_entries:
            return {
                "ok": True,
                "local": local_det,
                "cloud": cloud_results,
                "ranking": {"ranked_by": "none", "reason": "No hay modelos para ordenar.", "ordered_ids": []},
            }

        # 4) Filtrar modelos no-CAD y aprovechar caché incremental si ya tienen score_version actual
        to_score: List[tuple[str, Dict[str, Any], str, bool]] = []
        cached_count = 0
        non_cad_count = 0
        scores_by_id: Dict[str, tuple[int, int, int]] = {}

        with self._lock:
            meta_map = self._data.get("model_metadata") or {}
            prev_eval = str(self._data.get("last_rank_evaluator") or "")
            eval_changed = prev_eval != active_evaluator
            for cid, prov, mod, has_vis in all_entries:
                mod_low = mod.lower()
                short = mod_low.split("/", 1)[-1].split(":", 1)[0]
                if _is_non_cad_model(cid, mod) or mod_low in non_cad_set or short in non_cad_set:
                    scores_by_id[cid] = (0, 0, 0)
                    non_cad_count += 1
                    continue
                m = meta_map.get(cid) or {}
                if (
                    not force_rescore
                    and not eval_changed
                    and m.get("score_version") == _SCORE_VERSION
                    and m.get("vision_cad") is not None
                    and m.get("spatial_3d") is not None
                    and m.get("planner_json") is not None
                ):
                    v = _clamp_score(m["vision_cad"]) if has_vis else 0
                    s = _clamp_score(m["spatial_3d"])
                    p = _clamp_score(m["planner_json"])
                    scores_by_id[cid] = (v, s, p)
                    cached_count += 1
                else:
                    to_score.append((cid, prov, mod, has_vis))

        ranked_by = self._data.get("last_ranked_by") or "cache"
        reason = ""
        if to_score:
            candidates = self._pick_evaluator_candidates(
                active_evaluator,
                pub.get("free_deepseek") or [],
                pub.get("free_nemotron") or [],
            )
            batch_scores, ranked_by, batch_reason = self._score_models_in_batches(
                to_score,
                candidates,
                active_evaluator=active_evaluator,
            )
            scores_by_id.update(batch_scores)
            reason = batch_reason or (
                f"Evaluados {len(to_score)} modelos en 3 ejes CAD (0-98) por {ranked_by}; "
                f"{cached_count} en caché, {non_cad_count} no-CAD."
            )
        else:
            reason = f"Todos los {len(all_entries)} modelos actualizados desde caché ({non_cad_count} no-CAD)."

        # 5) Calcular puntaje global y ordenar los 555+ modelos
        scored_rows: List[tuple[float, int, str, int, int, int]] = []
        for cid, prov, _, _ in all_entries:
            v, s, p = scores_by_id.get(cid, (0, 0, 0))
            ov = _compute_overall_score(v, s, p)
            scored_rows.append((ov, 0 if not prov.get("is_local") else 1, cid, v, s, p))

        scored_rows.sort(key=lambda row: (-row[0], row[1], row[2]))
        ordered_ids = [row[2] for row in scored_rows]

        with self._lock:
            ranks = self._data.setdefault("model_ranks", {})
            for idx, (ov, _, cid, v, s, p) in enumerate(scored_rows, start=1):
                ranks[cid] = idx
                self._set_model_meta_unlocked(
                    cid,
                    vision_cad=v,
                    spatial_3d=s,
                    planner_json=p,
                    overall_score=ov,
                    score_version=_SCORE_VERSION,
                    source=ranked_by,
                )
            self._data["last_ranked_by"] = ranked_by
            self._data["last_rank_reason"] = reason
            self._data["last_rank_evaluator"] = active_evaluator
            self._save_data()

        return {
            "ok": True,
            "local": local_det,
            "cloud": cloud_results,
            "ranking": {
                "ranked_by": ranked_by,
                "reason": reason,
                "total_models": len(ordered_ids),
                "scored_now": len(to_score),
                "cached_count": cached_count,
                "non_cad_count": non_cad_count,
                "ordered_ids": ordered_ids,
            },
        }


provider_registry = ProviderRegistry()

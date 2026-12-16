"""
CotiCraft — Aplicación web FastAPI.
Interfaz local para cargar planos, reconstrucción topológica 3D, comprender el contexto ("¿Qué estoy viendo?"),
editar parámetros, aprobar y ejecutar el modelado 3D nativo en SolidCraft.
"""
from __future__ import annotations

import inspect
import json
import logging
import os
import re
import shutil
import stat
import subprocess
import sys
import threading
import time
import uuid
from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import Body, FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from src.compiler.solidcraft_catalog import SOLIDCRAFT_CLI_PATH
from src.compiler.solidcraft_client import SolidCraftClient
from src.config import hidden_subprocess_kwargs, parse_dotenv_content, reload_settings_from_env
from src.services.tray_icon import load_window_state, save_window_state
from src.version import APP_NAME, get_app_version, get_tested_solidcraft_version
from src.web.projects import ProjectStore

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("coticraft.web")

# Rutas base
BASE_DIR = Path(__file__).parent.parent.parent
WORK_DIR = BASE_DIR / "work"
STATIC_DIR = Path(__file__).parent / "static"
TEMPLATES_DIR = Path(__file__).parent / "templates"
WORK_DIR.mkdir(exist_ok=True)

_TRAY_ICON = None


def _stop_tray_if_running() -> None:
    global _TRAY_ICON
    tray = _TRAY_ICON
    _TRAY_ICON = None
    if tray is not None:
        try:
            tray.stop()
        except Exception:
            pass


def _schedule_server_restart(delay_s: float = 0.35) -> tuple[int, int]:
    """Programa el reinicio en segundo plano del proceso uvicorn."""
    from src.config import settings

    pid = os.getpid()
    exe = sys.executable
    workspace = str(BASE_DIR)
    port = int(getattr(settings, "web_port", 8000) or 8000)

    log_dir = Path(workspace) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_out = str(log_dir / "web_stdout.log")
    log_err = str(log_dir / "web_stderr.log")

    def _spawn_and_exit() -> None:
        if delay_s > 0:
            time.sleep(delay_s)
        _stop_tray_if_running()
        helper_code = (
            "import os, socket, subprocess, time\n"
            f"pid = {pid}\n"
            f"port = {port}\n"
            f"exe = {exe!r}\n"
            f"ws = {workspace!r}\n"
            f"out_p = {log_out!r}\n"
            f"err_p = {log_err!r}\n"
            "for _ in range(30):\n"
            "    s = socket.socket()\n"
            "    s.settimeout(0.2)\n"
            "    busy = (s.connect_ex(('127.0.0.1', port)) == 0)\n"
            "    s.close()\n"
            "    if not busy:\n"
            "        break\n"
            "    time.sleep(0.25)\n"
            "flags = getattr(subprocess, 'CREATE_NO_WINDOW', 0x08000000) | getattr(subprocess, 'CREATE_NEW_PROCESS_GROUP', 0x00000200) | getattr(subprocess, 'DETACHED_PROCESS', 0x00000008)\n"
            "with open(out_p, 'a', encoding='utf-8') as fo, open(err_p, 'a', encoding='utf-8') as fe:\n"
            "    subprocess.Popen([exe, '-m', 'uvicorn', 'src.web.app:app', '--host', '127.0.0.1', '--port', str(port)], cwd=ws, stdout=fo, stderr=fe, creationflags=flags, close_fds=True)\n"
        )
        subprocess.Popen(
            [exe, "-c", helper_code],
            cwd=workspace,
            close_fds=True,
            **hidden_subprocess_kwargs(),
        )
        time.sleep(0.2)
        os._exit(0)

    threading.Thread(target=_spawn_and_exit, daemon=True).start()
    return pid, port


def _schedule_server_stop(delay_s: float = 0.25) -> int:
    """Cierra ventanas --app de CotiCraft, retira icono de bandeja y detiene el servidor."""
    pid = os.getpid()

    def _stop_and_exit() -> None:
        if delay_s > 0:
            time.sleep(delay_s)
        _stop_tray_if_running()
        try:
            from src.services.tray_icon import close_coticraft_app_windows

            close_coticraft_app_windows(BASE_DIR)
        except Exception:
            pass
        time.sleep(0.1)
        os._exit(0)

    threading.Thread(target=_stop_and_exit, daemon=True).start()
    return pid


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _TRAY_ICON
    try:
        from src.config import settings
        from src.services.tray_icon import WindowsTrayIcon, should_enable_tray

        if should_enable_tray():
            port = int(getattr(settings, "web_port", 8000) or 8000)
            url = f"http://127.0.0.1:{port}"
            _TRAY_ICON = WindowsTrayIcon(
                url=url,
                icon_path=BASE_DIR / "assets" / "coticraft.ico",
                workspace=BASE_DIR,
                on_restart=lambda: _schedule_server_restart(delay_s=0.1),
                on_stop=lambda: _schedule_server_stop(delay_s=0.1),
            )
            _TRAY_ICON.start()
    except Exception as exc:
        logger.debug(f"No se pudo iniciar icono en bandeja: {exc}")
    try:
        yield
    finally:
        _stop_tray_if_running()


app = FastAPI(
    title=APP_NAME,
    description="Convierte planos técnicos (DXF, PDF, imágenes) en modelos 3D paramétricos contextuales en SolidCraft.",
    version=get_app_version(),
    lifespan=lifespan,
)

# Montar archivos estáticos
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _project_store() -> ProjectStore:
    """Devuelve un ProjectStore apuntando al WORK_DIR activo."""
    return ProjectStore(WORK_DIR)


_ACTION_LOCK = threading.Lock()
_ACTIONS: dict[str, dict] = {}


def _extract_action_id(raw_val: object) -> str:
    return raw_val.strip() if isinstance(raw_val, str) and raw_val.strip() else ""


def _prune_old_actions() -> None:
    if len(_ACTIONS) <= 80:
        return
    ordered = sorted(_ACTIONS.items(), key=lambda kv: kv[1].get("started_at", 0.0))
    for old_k, _ in ordered[: len(_ACTIONS) - 60]:
        _ACTIONS.pop(old_k, None)


def _short_actor_name(raw_id: str) -> str:
    """Convierte un model_id o identificador interno a etiqueta corta para la UI ('Python' o modelo IA)."""
    val = (raw_id or "").strip()
    if not val or val.lower() in ("python", "deterministic:local", "deterministic"):
        return "Python"
    low = val.lower()
    if low.startswith("gemini_paid:"):
        low = "gemini:" + low.split(":", 1)[1]
    mapping = {
        "ollama:glm-ocr:latest": "GLM-OCR",
        "ollama:glm-ocr": "GLM-OCR",
        "ollama:qwen3.5:9b": "Qwen 3.5 9B",
        "ollama:qwen3.5:4b": "Qwen 3.5 4B",
        "ollama:qwen2.5-coder:7b": "Qwen 2.5 Coder 7B",
        "ollama:qwen3-vl:8b-instruct": "Qwen 3 VL 8B",
        "mistral:ministral-14b-latest": "Ministral 14B",
        "mistral:codestral-latest": "Codestral",
        "gemini:gemini-3.8-flash": "Gemini 3.8 Flash",
        "gemini:gemini-3.7-flash": "Gemini 3.7 Flash",
        "gemini:gemini-3.6-flash": "Gemini 3.6 Flash",
        "gemini:gemini-3.5-flash": "Gemini 3.5 Flash",
        "gemini:gemini-3-flash-preview": "Gemini 3 Flash",
        "gemini:gemini-3.5-flash-lite": "Gemini 3.5 Lite",
        "gemini:gemini-3.1-flash-lite": "Gemini 3.1 Lite",
        "sensenova:sensenova-6.8-flash": "SenseNova 6.8 Flash",
        "sensenova:sensenova-6.8-flash-lite": "SenseNova 6.8 Lite",
        "openrouter:nvidia/nemotron-3.5-super-vl:free": "Nemotron 3.5 VL",
        "openrouter:google/gemma-4-31b-it:free": "Gemma 4 31B",
        "openrouter:google/gemma-4-26b-a4b-it:free": "Gemma 4 26B",
        "openrouter:recursive/flint-v1.0:free": "Flint v1.0",
        "openrouter:nvidia/nemotron-3-ultra-550b-a55b:free": "Nemotron 550B",
        "xiaomi_mimo:mimo-v2.6-pro": "MiMo v2.6 Pro",
        "xiaomi_mimo:mimo-v2.6-flash": "MiMo v2.6 Flash",
        "deepseek_api_2:deepseek-flash": "DeepSeek Flash",
    }
    if low in mapping:
        return mapping[low]
    clean = val.split(":", 1)[-1] if ":" in val else val
    clean = clean.split("/", 1)[-1]
    for suf in (":free", ":latest", "-preview", "-instruct"):
        if clean.lower().endswith(suf):
            clean = clean[: -len(suf)]
    return clean[:24]


def _action_start(action_id: str, title: str, actor: str = "Python") -> None:
    if not action_id:
        return
    now = time.monotonic()
    with _ACTION_LOCK:
        _prune_old_actions()
        _ACTIONS[action_id] = {
            "action_id": action_id,
            "title": title,
            "status": "running",
            "cancelled": False,
            "started_at": now,
            "ended_at": None,
            "current_step": title,
            "current_detail": "",
            "current_actor": actor,
            "steps_completed": [],
            "error_stage": "",
            "error_detail": "",
        }


def _action_set_actor(action_id: str, actor: str) -> None:
    if not action_id or not actor:
        return
    with _ACTION_LOCK:
        st = _ACTIONS.get(action_id)
        if st and not st.get("cancelled"):
            st["current_actor"] = actor


def _action_step(
    action_id: str,
    step_label: str,
    detail: str = "",
    mark_prev_done: bool = True,
    actor: str = "Python",
) -> None:
    if not action_id:
        return
    now = time.monotonic()
    with _ACTION_LOCK:
        st = _ACTIONS.get(action_id)
        if not st or st.get("cancelled"):
            return
        prev = str(st.get("current_step") or "").strip()
        if mark_prev_done and prev and prev != step_label and prev != st.get("title"):
            if not st["steps_completed"] or st["steps_completed"][-1]["name"] != prev:
                st["steps_completed"].append({
                    "name": prev,
                    "detail": st.get("current_detail", ""),
                    "actor": st.get("current_actor", "Python"),
                    "elapsed_s": round(now - st["started_at"], 2),
                })
        st["current_step"] = step_label
        st["current_detail"] = detail
        st["current_actor"] = actor


def _action_finish(action_id: str, ok: bool = True, error_stage: str = "", error_detail: str = "") -> None:
    if not action_id:
        return
    now = time.monotonic()
    with _ACTION_LOCK:
        st = _ACTIONS.get(action_id)
        if not st:
            return
        if st.get("cancelled"):
            st["ended_at"] = st.get("ended_at") or now
            return
        cur = str(st.get("current_step") or "").strip()
        if ok and cur and cur != st.get("title"):
            if not st["steps_completed"] or st["steps_completed"][-1]["name"] != cur:
                st["steps_completed"].append({
                    "name": cur,
                    "detail": st.get("current_detail", ""),
                    "actor": st.get("current_actor", "Python"),
                    "elapsed_s": round(now - st["started_at"], 2),
                })
        st["status"] = "completed" if ok else "failed"
        st["ended_at"] = now
        if not ok:
            st["error_stage"] = error_stage or cur or st.get("title", "")
            st["error_detail"] = error_detail


def _action_cancel(action_id: str) -> dict:
    if not action_id:
        return {"action_id": "", "status": "unknown", "cancelled": False}
    now = time.monotonic()
    with _ACTION_LOCK:
        st = _ACTIONS.get(action_id)
        if not st:
            _ACTIONS[action_id] = {
                "action_id": action_id,
                "title": "Acción",
                "status": "cancelled",
                "cancelled": True,
                "started_at": now,
                "ended_at": now,
                "current_step": "Cancelada",
                "current_detail": "",
                "steps_completed": [],
                "error_stage": "Cancelado por el usuario",
                "error_detail": "Acción cancelada por el usuario.",
            }
            st = _ACTIONS[action_id]
        else:
            st["cancelled"] = True
            if st["status"] == "running":
                st["status"] = "cancelled"
                st["ended_at"] = now
                st["error_stage"] = st.get("current_step") or st.get("title", "")
                st["error_detail"] = "Acción cancelada por el usuario."
        return {
            "action_id": action_id,
            "status": st["status"],
            "cancelled": True,
            "elapsed_s": round((st["ended_at"] or now) - st["started_at"], 2),
            "error_stage": st.get("error_stage", ""),
        }


def _is_action_cancelled(action_id: str) -> bool:
    if not action_id:
        return False
    with _ACTION_LOCK:
        st = _ACTIONS.get(action_id)
        return bool(st and st.get("cancelled"))


def _get_action_status(action_id: str) -> dict:
    with _ACTION_LOCK:
        st = _ACTIONS.get(action_id)
        if not st:
            return {"action_id": action_id, "status": "unknown", "steps_completed": [], "elapsed_s": 0.0}
        now = st["ended_at"] or time.monotonic()
        return {
            "action_id": action_id,
            "title": st.get("title", ""),
            "status": st["status"],
            "cancelled": bool(st.get("cancelled")),
            "current_step": st.get("current_step", ""),
            "current_detail": st.get("current_detail", ""),
            "current_actor": st.get("current_actor", ""),
            "steps_completed": list(st.get("steps_completed", [])),
            "elapsed_s": round(max(0.0, now - st["started_at"]), 2),
            "error_stage": st.get("error_stage", ""),
            "error_detail": st.get("error_detail", ""),
        }


def _extract_primary_ai_from_action(action_id: str, fallback_model: str = "") -> Optional[str]:
    """Determina el modelo de IA principal usado en una acción a partir de sus pasos registrados."""
    counts: Counter[str] = Counter()
    last_seen: Optional[str] = None
    if action_id:
        with _ACTION_LOCK:
            st = _ACTIONS.get(action_id)
            if st:
                for step in st.get("steps_completed") or []:
                    actor = _short_actor_name(str(step.get("actor") or ""))
                    if actor and actor != "Python":
                        counts[actor] += 1
                        last_seen = actor
                cur_actor = _short_actor_name(str(st.get("current_actor") or ""))
                if cur_actor and cur_actor != "Python":
                    counts[cur_actor] += 1
                    last_seen = cur_actor
    if counts:
        top_count = max(counts.values())
        for candidate in reversed(list(counts.keys())):
            if counts[candidate] == top_count:
                return candidate
        return last_seen
    fb = _short_actor_name(fallback_model)
    return fb if fb and fb != "Python" else None


def _infer_primary_ai_from_spec(spec: dict) -> Optional[str]:
    """Infiere el modelo IA principal desde las descripciones de parámetros cuando no hay job_meta.json."""
    if not isinstance(spec, dict):
        return None
    counts: Counter[str] = Counter()
    params = spec.get("parametros") or {}
    if isinstance(params, dict):
        for p in params.values():
            if not isinstance(p, dict):
                continue
            desc = str(p.get("descripcion") or "")
            for raw_id in re.findall(r"\[([a-zA-Z0-9_.-]+:[^\]]+)\]", desc):
                actor = _short_actor_name(raw_id)
                if actor and actor != "Python":
                    counts[actor] += 1
    if counts:
        return counts.most_common(1)[0][0]
    return None


def _save_job_delivery_meta(
    job_dir: Path,
    action_id: str = "",
    phase: str = "process",
    fallback_model: str = "",
) -> dict:
    """Persiste en `job_meta.json` el tiempo total y la IA principal del job."""
    meta_path = job_dir / "job_meta.json"
    meta: dict = {}
    if meta_path.exists():
        try:
            loaded = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                meta = loaded
        except Exception:
            meta = {}

    phase_elapsed: Optional[float] = None
    if action_id:
        st_info = _get_action_status(action_id)
        if st_info.get("status") != "unknown":
            phase_elapsed = round(max(0.0, float(st_info.get("elapsed_s") or 0.0)), 1)

    if phase_elapsed is not None:
        if phase == "process":
            meta["process_elapsed_s"] = phase_elapsed
        elif phase == "approve":
            meta["approve_elapsed_s"] = phase_elapsed

    total_parts = [
        float(meta[k])
        for k in ("process_elapsed_s", "approve_elapsed_s")
        if isinstance(meta.get(k), (int, float))
    ]
    if total_parts:
        meta["elapsed_s"] = round(sum(total_parts), 1)
    elif phase_elapsed is not None:
        meta["elapsed_s"] = phase_elapsed

    ai_actor = _extract_primary_ai_from_action(action_id, fallback_model=fallback_model)
    if ai_actor:
        if phase == "process" or not meta.get("primary_ai_model"):
            meta["primary_ai_model"] = ai_actor

    try:
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception as exc:
        logger.debug(f"No se pudo guardar job_meta.json en {job_dir}: {exc}")
    return meta


@app.get("/api/actions/{action_id}/status")
async def get_action_status(action_id: str):
    """Devuelve en tiempo real la etapa activa, pasos completados y tiempo transcurrido."""
    return JSONResponse(_get_action_status(action_id))


@app.post("/api/actions/{action_id}/cancel")
async def cancel_action(action_id: str):
    """Solicita la cancelación cooperativa de una acción en curso."""
    return JSONResponse(_action_cancel(action_id))

# ------------------------------------------------------------------ #
# ENDPOINTS PRINCIPALES
# ------------------------------------------------------------------ #

@app.get("/", response_class=HTMLResponse)
async def index():
    """Sirve la página principal."""
    html_path = TEMPLATES_DIR / "index.html"
    if html_path.exists():
        return HTMLResponse(html_path.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>CotiCraft</h1><p>index.html no encontrado.</p>")


def _build_models_payload() -> dict:
    from src.ai.local_ollama import local_ollama
    from src.ai.quota_tracker import quota_tracker
    from src.config import settings

    quota_tracker.sync_active_model(live_check=False)
    models = quota_tracker.get_catalog_with_status()
    active_status = next((m["quota"] for m in models if m["id"] == settings.active_model_choice), None)
    return {
        "active_model": settings.active_model_choice,
        "active_model_status": active_status,
        "auto_priority": quota_tracker.is_auto_priority(),
        "usage_date": quota_tracker.current_date(),
        "gemini_key_ok": bool(settings.gemini_api_key),
        "sensenova_key_ok": bool(settings.sensenova_api_key),
        "openrouter_key_ok": bool(settings.openrouter_api_key),
        "mistral_key_ok": bool(settings.mistral_api_key),
        "local_text_assist_enabled": bool(settings.local_text_assist_enabled),
        "local_3d_cad_enabled": bool(settings.local_3d_cad_enabled),
        "openrouter_account": quota_tracker.get_openrouter_account_info(),
        "last_auto_switch": quota_tracker.get_last_auto_switch(),
        "hybrid_local": local_ollama.get_status(),
        "models": models,
    }


@app.get("/api/health")
@app.get("/api/status")
async def health():
    """Estado del sistema, motor CAD (SolidCraft), versión y proveedor de IA seleccionado."""
    from src.ai.provider_registry import provider_registry
    from src.compiler import solidcraft_catalog as _sc_cat
    from src.compiler.solidcraft_client import SolidCraftClient
    from src.services.author_tools import is_author_workspace
    from src.services.cad_update_advisor import get_cached_updates_summary

    sc = SolidCraftClient()
    sc_cli_p = _sc_cat.SOLIDCRAFT_CLI_PATH
    sc_ver = _sc_cat.get_installed_solidcraft_version()
    return {
        "app": APP_NAME,
        "version": get_app_version(),
        "status": "ok",
        "is_author_mode": is_author_workspace(BASE_DIR),
        "solidcraft_disponible": sc.is_available() or sc_cli_p.exists(),
        "solidcraft_live_socket": sc.is_available(),
        "solidcraft_cli_instalado": sc_cli_p.exists(),
        "solidcraft_version": sc_ver,
        "solidcraft_tested_version": get_tested_solidcraft_version(),
        "cad_updates_summary": get_cached_updates_summary(WORK_DIR),
        "env_status": provider_registry.get_env_status(BASE_DIR),
        "trabajo_dir": str(WORK_DIR),
        "jobs_activos": sum(1 for d in WORK_DIR.iterdir() if d.is_dir()) if WORK_DIR.exists() else 0,
        **_build_models_payload(),
    }


@app.get("/api/app/update/status")
async def get_app_update_status(force: bool = Query(default=False)):
    """Comprueba en GitHub si hay una versión más reciente de CotiCraft."""
    from src.services.app_updater import check_app_update

    return await run_in_threadpool(check_app_update, BASE_DIR, WORK_DIR, bool(force))


@app.post("/api/app/update/apply")
async def apply_app_update_endpoint(payload: Optional[dict] = Body(default=None)):
    """Descarga y aplica la actualización de CotiCraft desde GitHub en 1 clic sin tocar .env ni work/."""
    from src.services.app_updater import apply_app_update

    body = payload or {}
    dl_url = str(body.get("download_url") or "").strip() or None
    target_ver = str(body.get("target_version") or "").strip() or None
    return await run_in_threadpool(apply_app_update, BASE_DIR, WORK_DIR, dl_url, target_ver)


@app.get("/api/config/env-status")
async def get_env_status_endpoint():
    """Devuelve el estado seguro del archivo .env y claves configuradas (sin exponer secretos)."""
    from src.ai.provider_registry import provider_registry

    return provider_registry.get_env_status(BASE_DIR)


@app.post("/api/config/import-env")
async def import_env_file(
    file: Optional[UploadFile] = File(default=None),
    content: Optional[str] = Form(default=None),
):
    """Importa el archivo .env privado entregado por el autor y sincroniza proveedores en caliente."""
    from src.ai.provider_registry import provider_registry

    raw_text = ""
    if file is not None:
        raw_bytes = await file.read()
        raw_text = raw_bytes.decode("utf-8-sig", errors="replace")
    elif content is not None:
        raw_text = content

    parsed = parse_dotenv_content(raw_text)
    if not parsed:
        raise HTTPException(
            status_code=400,
            detail="El archivo no contiene variables válidas en formato CLAVE=VALOR.",
        )

    env_path = BASE_DIR / ".env"
    if env_path.is_file():
        WORK_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(env_path, WORK_DIR / ".env.bak")

    env_path.write_text(raw_text.replace("\r\n", "\n"), encoding="utf-8")
    reload_settings_from_env(env_path)
    sync_res = provider_registry.sync_from_env(overwrite_existing=True)

    return {
        "ok": True,
        "keys_loaded": len(parsed),
        "sync": sync_res,
        "env_status": provider_registry.get_env_status(BASE_DIR),
        **provider_registry.get_state_for_ui(),
        **_build_models_payload(),
    }


@app.get("/api/cad/updates")
async def get_cad_updates(force: bool = Query(default=False)):
    """Consulta actualizaciones disponibles de SolidCraft y estado de auditoría IA."""
    from src.services.cad_update_advisor import (
        check_cad_updates,
        get_sandbox_patch_status,
        list_compiler_updater_models,
    )

    bundle = await run_in_threadpool(check_cad_updates, WORK_DIR, bool(force))
    if isinstance(bundle, dict):
        bundle["compiler_updater_models"] = await run_in_threadpool(list_compiler_updater_models)
        bundle["sandbox_status"] = await run_in_threadpool(get_sandbox_patch_status, WORK_DIR)
    return bundle


@app.post("/api/cad/updates/install")
async def install_cad_update(payload: dict = Body(...)):
    """Descarga y ejecuta el instalador oficial de Windows de SolidCraft."""
    from src.services.cad_update_advisor import CAD_APPS_META, trigger_cad_installer_update

    app_id = str(payload.get("app_id") or "").strip().lower()
    if app_id not in CAD_APPS_META:
        raise HTTPException(status_code=400, detail=f"app_id inválido '{app_id}'. Usa: {list(CAD_APPS_META)}")
    try:
        return await run_in_threadpool(trigger_cad_installer_update, app_id, WORK_DIR)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/cad/updates/golden-check")
async def cad_golden_check():
    """Ejecuta el test Golden determinista ($0 tokens IA) de SolidCraft sobre semantic_cad_compiler."""
    from src.services.cad_update_advisor import run_golden_compiler_check

    try:
        return await run_in_threadpool(run_golden_compiler_check, WORK_DIR)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/cad/updates/full-sync")
async def cad_full_sync(payload: dict = Body(default={})):
    """Ejecuta chequeo Golden determinista ($0) y resumen de novedades en solo lectura (sin parchear archivos)."""
    from src.services.cad_update_advisor import CAD_APPS_META, run_full_cad_update_sync

    body = payload if isinstance(payload, dict) else {}
    app_id = str(body.get("app_id") or "solidcraft").strip().lower()
    if app_id not in CAD_APPS_META:
        raise HTTPException(status_code=400, detail=f"app_id inválido '{app_id}'. Usa: {list(CAD_APPS_META)}")
    prefer_local = bool(body.get("prefer_local", False))
    preview_latest = bool(body.get("preview_latest", False))
    mark_updated = bool(body.get("mark_updated", False))
    target_version = str(body.get("target_version") or "").strip() or None
    auto_apply = bool(body.get("auto_apply", False))
    skip_ai = bool(body.get("skip_ai", False))
    try:
        return await run_in_threadpool(
            run_full_cad_update_sync,
            app_id,
            WORK_DIR,
            prefer_local,
            preview_latest,
            mark_updated,
            target_version,
            auto_apply,
            skip_ai,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/cad/updates/analyze")
async def analyze_cad_update(payload: dict = Body(...)):
    """Usa la IA configurada (cloud o Ollama local) para analizar release notes y diff CLI tras actualizar."""
    from src.services.cad_update_advisor import CAD_APPS_META, analyze_cad_update_with_ai

    app_id = str(payload.get("app_id") or "").strip().lower()
    if app_id not in CAD_APPS_META:
        raise HTTPException(status_code=400, detail=f"app_id inválido '{app_id}'. Usa: {list(CAD_APPS_META)}")
    prefer_local = bool(payload.get("prefer_local", True))
    preview_latest = bool(payload.get("preview_latest", False))
    mark_updated = bool(payload.get("mark_updated", False))
    target_version = str(payload.get("target_version") or "").strip() or None
    try:
        report = await run_in_threadpool(
            analyze_cad_update_with_ai,
            app_id,
            WORK_DIR,
            prefer_local,
            preview_latest,
            mark_updated,
            target_version,
        )
        return report.model_dump()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/cad/updates/compiler-patch")
async def cad_compiler_patch(payload: dict = Body(default={})):
    """Genera y valida en Sandbox (contexto completo + Golden + pytest) un parche del compilador SolidCraft."""
    from src.services.cad_update_advisor import prepare_compiler_patch_sandbox

    body = payload if isinstance(payload, dict) else {}
    app_id = str(body.get("app_id") or "solidcraft").strip().lower()
    model_id = str(body.get("model_id") or "").strip() or None
    thinking_level = str(body.get("thinking_level") or "").strip() or None
    instruction = str(body.get("instruction") or "").strip() or None
    try:
        return await run_in_threadpool(
            prepare_compiler_patch_sandbox,
            app_id,
            WORK_DIR,
            override_instruction=instruction,
            model_id=model_id,
            thinking_level=thinking_level,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/cad/updates/compiler-apply")
async def cad_compiler_apply():
    """Aplica el parche del compilador ya verificado en Sandbox guardando respaldo para rollback."""
    from src.services.cad_update_advisor import apply_verified_compiler_patch

    try:
        return await run_in_threadpool(apply_verified_compiler_patch, WORK_DIR)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/cad/updates/compiler-rollback")
async def cad_compiler_rollback():
    """Revierte `semantic_cad_compiler.py` al respaldo previo guardado antes del último parche."""
    from src.services.cad_update_advisor import rollback_compiler_patch

    try:
        return await run_in_threadpool(rollback_compiler_patch, WORK_DIR)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


def _require_author_mode() -> None:
    from src.services.author_tools import is_author_workspace

    if not is_author_workspace(BASE_DIR):
        raise HTTPException(
            status_code=403,
            detail="Función exclusiva del entorno de desarrollo del autor.",
        )


@app.get("/api/author/compiler/status")
async def author_compiler_status():
    _require_author_mode()
    from src.services.author_tools import get_author_compiler_overview

    return await run_in_threadpool(get_author_compiler_overview, BASE_DIR, WORK_DIR)


@app.post("/api/author/compiler/golden-check")
async def author_compiler_golden_check():
    _require_author_mode()
    from src.services.cad_update_advisor import run_golden_compiler_check

    try:
        return await run_in_threadpool(run_golden_compiler_check, WORK_DIR)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/author/compiler/patch")
async def author_compiler_patch(payload: dict = Body(default={})):
    _require_author_mode()
    from src.services.cad_update_advisor import prepare_compiler_patch_sandbox

    body = payload if isinstance(payload, dict) else {}
    model_id = str(body.get("model_id") or "").strip() or None
    thinking_level = str(body.get("thinking_level") or "").strip() or None
    instruction = str(body.get("instruction") or "").strip() or None
    try:
        return await run_in_threadpool(
            prepare_compiler_patch_sandbox,
            "solidcraft",
            WORK_DIR,
            override_instruction=instruction,
            model_id=model_id,
            thinking_level=thinking_level,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/author/compiler/apply")
async def author_compiler_apply(payload: dict = Body(default={})):
    _require_author_mode()
    from src.services.author_tools import certify_solidcraft_version
    from src.services.cad_update_advisor import apply_verified_compiler_patch

    body = payload if isinstance(payload, dict) else {}
    cert_ver = str(body.get("certify_version") or "").strip()
    try:
        res = await run_in_threadpool(apply_verified_compiler_patch, WORK_DIR)
        if cert_ver:
            cert = await run_in_threadpool(certify_solidcraft_version, BASE_DIR, cert_ver)
            res["certified_solidcraft_version"] = cert["certified_solidcraft_version"]
        return res
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/author/compiler/rollback")
async def author_compiler_rollback():
    _require_author_mode()
    from src.services.cad_update_advisor import rollback_compiler_patch

    try:
        return await run_in_threadpool(rollback_compiler_patch, WORK_DIR)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/author/compiler/certify")
async def author_compiler_certify(payload: dict = Body(default={})):
    _require_author_mode()
    from src.services.author_tools import certify_solidcraft_version

    body = payload if isinstance(payload, dict) else {}
    ver = str(body.get("version") or "").strip()
    try:
        return await run_in_threadpool(certify_solidcraft_version, BASE_DIR, ver)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/author/github/status")
async def author_github_status():
    _require_author_mode()
    from src.services.author_tools import get_author_git_status

    return await run_in_threadpool(get_author_git_status, BASE_DIR)


@app.post("/api/author/github/publish")
async def author_github_publish(payload: dict = Body(default={})):
    _require_author_mode()
    from src.services.author_tools import publish_release_to_github

    body = payload if isinstance(payload, dict) else {}
    ver = str(body.get("version") or "").strip()
    msg = str(body.get("commit_message") or "").strip()
    try:
        return await run_in_threadpool(publish_release_to_github, BASE_DIR, ver, msg)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/models")
async def list_models():
    """Retorna el catálogo de modelos disponibles para el selector del Top Bar."""
    return _build_models_payload()


@app.post("/api/models/select")
async def select_model(payload: dict = Body(...)):
    """Cambia en caliente el modelo intérprete activo."""
    from src.ai.quota_tracker import quota_tracker
    from src.config import settings
    choice_id = payload.get("model_id", "")
    try:
        if choice_id == "auto":
            quota_tracker.sync_active_model(force_best=True, live_check=True)
            selected = settings.get_catalog_item(settings.active_model_choice)
        else:
            selected = settings.set_active_choice(choice_id)
            if "auto_jump" in payload and choice_id != "deterministic:local":
                quota_tracker.set_auto_priority(bool(payload.get("auto_jump")))
            else:
                quota_tracker.set_auto_priority(False)
        logger.info(f"Modelo intérprete cambiado a: {settings.active_model_choice} (auto={quota_tracker.is_auto_priority()})")
        return {
            "status": "ok",
            "selected": selected,
            **_build_models_payload(),
        }
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/api/models/auto-jump")
async def set_auto_jump(payload: dict = Body(...)):
    """Activa o desactiva el Salto automático manteniendo la IA elegida en el selector."""
    from src.ai.quota_tracker import quota_tracker
    from src.config import settings

    enabled = bool(payload.get("enabled", True))
    active_ids = {m["id"] for m in quota_tracker._active_catalog() if m.get("provider") != "deterministic"}
    if settings.active_model_choice not in active_ids or (enabled and settings.active_model_choice == "deterministic:local"):
        best = quota_tracker.find_best_available_model()
        if best:
            settings.set_active_choice(best["id"])
    quota_tracker.set_auto_priority(enabled)
    logger.info(f"Salto automático cambiado a: {enabled} (modelo actual: {settings.active_model_choice})")
    return {
        "status": "ok",
        **_build_models_payload(),
    }


@app.post("/api/models/auto")
async def activate_auto_priority():
    """Activa la rotación automática por inteligencia y selecciona la mejor IA disponible hoy."""
    from src.ai.quota_tracker import quota_tracker
    from src.config import settings
    quota_tracker.sync_active_model(force_best=True, live_check=True)
    logger.info(f"Prioridad automática activada → modelo activo: {settings.active_model_choice}")
    return {
        "status": "ok",
        **_build_models_payload(),
    }


@app.post("/api/models/reset-daily")
async def reset_daily_models():
    """Reinicia los contadores diarios y vuelve al modelo más inteligente disponible."""
    from src.ai.quota_tracker import quota_tracker
    quota_tracker.reset_daily_counters()
    return {
        "status": "ok",
        **_build_models_payload(),
    }


@app.post("/api/models/refresh-quota")
async def refresh_models_quota():
    """Consulta en vivo los usos restantes reales en OpenRouter (/api/v1/key) y el estado de Ollama local."""
    from starlette.concurrency import run_in_threadpool
    from src.ai.local_ollama import local_ollama
    from src.ai.quota_tracker import quota_tracker

    sync_res = await run_in_threadpool(quota_tracker.sync_openrouter_account_quota, True)
    ollama_status = await run_in_threadpool(local_ollama.get_status, True)
    payload = _build_models_payload()
    payload["hybrid_local"] = ollama_status
    return {
        "status": "ok" if sync_res.get("ok") else "partial",
        "sync_result": sync_res,
        **payload,
    }


@app.get("/api/providers")
async def list_providers():
    """Devuelve proveedores configurados, presets y lista unificada cloud+local para el Gestor de APIs."""
    from src.ai.provider_registry import provider_registry

    return {
        "status": "ok",
        **provider_registry.get_state_for_ui(),
        **_build_models_payload(),
    }


@app.post("/api/providers")
async def upsert_provider(payload: dict = Body(...)):
    """Crea o actualiza un proveedor/API key (gratis, pago o personalizado) y opcionalmente consulta modelos."""
    from starlette.concurrency import run_in_threadpool
    from src.ai.provider_registry import provider_registry

    saved = provider_registry.upsert_provider(
        provider_id=str(payload.get("id") or ""),
        name=str(payload.get("name") or ""),
        preset=str(payload.get("preset") or "custom"),
        driver=str(payload.get("driver") or ""),
        base_url=str(payload.get("base_url") or ""),
        api_key=str(payload.get("api_key") or ""),
        is_paid=bool(payload.get("is_paid", False)),
        is_local=payload.get("is_local"),
        initial_models=payload.get("initial_models") if isinstance(payload.get("initial_models"), list) else None,
    )
    fetch_res = None
    if payload.get("fetch_models", True) and saved.get("id"):
        fetch_res = await run_in_threadpool(provider_registry.fetch_provider_models, saved["id"])

    return {
        "status": "ok",
        "saved_id": saved.get("id"),
        "fetch_result": fetch_res,
        **provider_registry.get_state_for_ui(),
        **_build_models_payload(),
    }


@app.delete("/api/providers/{provider_id}")
async def delete_provider(provider_id: str):
    """Elimina un proveedor configurado y sus modelos asociados."""
    from src.ai.provider_registry import provider_registry

    removed = provider_registry.delete_provider(provider_id)
    if not removed:
        raise HTTPException(404, f"Proveedor '{provider_id}' no encontrado.")
    return {
        "status": "ok",
        **provider_registry.get_state_for_ui(),
        **_build_models_payload(),
    }


@app.post("/api/providers/{provider_id}/models/fetch")
async def fetch_provider_models(provider_id: str):
    """Consulta en vivo la lista de modelos disponibles otorgados por la API del proveedor."""
    from starlette.concurrency import run_in_threadpool
    from src.ai.provider_registry import provider_registry

    res = await run_in_threadpool(provider_registry.fetch_provider_models, provider_id)
    return {
        "status": "ok" if res.get("ok") else "partial",
        "fetch_result": res,
        **provider_registry.get_state_for_ui(),
        **_build_models_payload(),
    }


@app.post("/api/providers/detect-local")
async def detect_local_models():
    """Detecta automáticamente modelos locales disponibles (Ollama y LM Studio)."""
    from starlette.concurrency import run_in_threadpool
    from src.ai.provider_registry import provider_registry

    det = await run_in_threadpool(provider_registry.detect_local_models)
    return {
        "status": "ok" if det.get("ok") else "partial",
        "detection": det,
        **provider_registry.get_state_for_ui(),
        **_build_models_payload(),
    }


@app.post("/api/providers/detect-all")
async def detect_all_my_models(payload: Optional[dict] = Body(default=None)):
    """Flujo unificado: detecta locales + modelos de APIs, actualiza límites/contexto y puntúa los 555+ modelos."""
    from starlette.concurrency import run_in_threadpool
    from src.ai.provider_registry import provider_registry

    body = payload if isinstance(payload, dict) else {}
    evaluator = body.get("evaluator") if "evaluator" in body else None
    force_rescore = bool(body.get("force_rescore", False))
    res = await run_in_threadpool(
        provider_registry.discover_and_rank_all_models,
        evaluator=evaluator,
        force_rescore=force_rescore,
    )
    return {
        "status": "ok",
        "discovery": res,
        **provider_registry.get_state_for_ui(),
        **_build_models_payload(),
    }


@app.post("/api/providers/rank-evaluator")
async def set_rank_evaluator_endpoint(payload: dict = Body(...)):
    """Guarda qué IA se usará para puntuar y ordenar los modelos al pulsar Detectar mis modelos."""
    from src.ai.provider_registry import provider_registry

    chosen = provider_registry.set_rank_evaluator(str(payload.get("evaluator") or ""))
    return {
        "status": "ok",
        "rank_evaluator": chosen,
        **provider_registry.get_state_for_ui(),
        **_build_models_payload(),
    }


@app.post("/api/providers/hybrid-roles")
async def set_hybrid_roles_endpoint(payload: dict = Body(...)):
    """Configura qué modelos ejecutan cada etapa cuando Salto automático (Híbrido) está activo."""
    from src.ai.provider_registry import provider_registry

    roles = provider_registry.set_hybrid_roles(payload if isinstance(payload, dict) else {})
    return {
        "status": "ok",
        "hybrid_roles": roles,
        **provider_registry.get_state_for_ui(),
        **_build_models_payload(),
    }


@app.post("/api/server/restart")
async def restart_web_server():
    """Reinicia el proceso uvicorn en segundo plano para recargar cambios en memoria."""
    pid, port = _schedule_server_restart(delay_s=0.35)
    return {"status": "restarting", "pid": pid, "port": port}


@app.post("/api/server/stop")
async def stop_web_server():
    """Detiene limpiamente el servidor CotiCraft y retira el icono de la bandeja."""
    _stop_tray_if_running()
    pid = _schedule_server_stop(delay_s=0.25)
    return {"status": "stopping", "pid": pid}


@app.get("/api/ui/window-state")
async def get_ui_window_state():
    """Devuelve el último tamaño/estado guardado de la ventana principal."""
    return load_window_state(WORK_DIR)


@app.post("/api/ui/window-state")
async def save_ui_window_state(request: Request):
    """Guarda el tamaño y estado maximizado de la ventana (compatible con fetch y sendBeacon)."""
    raw_body = await request.body()
    try:
        data = json.loads(raw_body.decode("utf-8")) if raw_body else {}
    except Exception:
        raise HTTPException(400, "JSON inválido para el estado de ventana")
    if not isinstance(data, dict):
        raise HTTPException(400, "El estado de ventana debe ser un objeto JSON")
    saved = save_window_state(WORK_DIR, data)
    return {"ok": True, "state": saved}


@app.post("/api/providers/internal-local")
async def set_internal_local_model(payload: dict = Body(...)):
    """Configura qué modelo local ejecutará revisiones internas (notas de versión de SolidCraft y respaldo)."""
    from src.ai.provider_registry import provider_registry

    chosen = provider_registry.set_internal_local_model(str(payload.get("model") or ""))
    return {
        "status": "ok",
        "internal_local_model": chosen,
        **provider_registry.get_state_for_ui(),
        **_build_models_payload(),
    }


@app.post("/api/providers/models/selection")
async def update_provider_model_selection(payload: dict = Body(...)):
    """Guarda qué modelos (cloud y locales) aparecen en el desplegable principal."""
    from src.ai.provider_registry import provider_registry
    from src.config import settings

    enabled_ids = payload.get("enabled_ids")
    manual_add = payload.get("manual_add")
    try:
        state = provider_registry.update_model_selection(
            enabled_ids=enabled_ids if isinstance(enabled_ids, list) else None,
            manual_add=manual_add if isinstance(manual_add, dict) else None,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc))

    # Si el modelo activo ya no está en el desplegable, seleccionar el primero habilitado
    active_cat = provider_registry.get_active_catalog()
    active_ids = {m["id"] for m in active_cat}
    if settings.active_model_choice not in active_ids and active_cat:
        settings.set_active_choice(active_cat[0]["id"])

    return {
        "status": "ok",
        **state,
        **_build_models_payload(),
    }


@app.post("/api/providers/models/rank-local-ai")
async def rank_models_with_local_ai():
    """Usa la IA local más inteligente conectada para ordenar los modelos habilitados de mayor a menor inteligencia."""
    from starlette.concurrency import run_in_threadpool
    from src.ai.provider_registry import provider_registry

    res = await run_in_threadpool(provider_registry.rank_enabled_models_with_local_ai)
    return {
        "status": "ok",
        "ranking": res,
        **provider_registry.get_state_for_ui(),
        **_build_models_payload(),
    }


@app.post("/api/hybrid-local/toggle")
async def toggle_hybrid_local(payload: dict = Body(...)):
    """Activa o desactiva asistencia local (texto/OCR o 3D legado) y permite ajustar reintentos (1..20)."""
    from src.config import settings

    if "enabled" in payload:
        settings.hybrid_local_enabled = bool(payload.get("enabled", True))
    if "local_text_assist_enabled" in payload:
        settings.local_text_assist_enabled = bool(payload.get("local_text_assist_enabled", True))
    if "local_3d_cad_enabled" in payload:
        settings.local_3d_cad_enabled = bool(payload.get("local_3d_cad_enabled", False))
    if "max_local_repairs" in payload and payload.get("max_local_repairs") is not None:
        settings.ollama_max_local_repairs = max(1, min(20, int(payload["max_local_repairs"])))
    return {
        "status": "ok",
        **_build_models_payload(),
    }


@app.post("/api/process")
async def process_file(
    file: UploadFile = File(...),
    especificaciones: str = Form(default=""),
    job_id: Optional[str] = Form(default=None),
    modelo_ia: Optional[str] = Form(default=None),
    project_id: Optional[str] = Form(default=None),
    x_action_id: Optional[str] = Header(default=None, alias="X-Gravity-Action-Id"),
    x_coticraft_action_id: Optional[str] = Header(default=None, alias="X-CotiCraft-Action-Id"),
):
    """
    Acepta un archivo (DXF, PDF, PNG, JPEG, JPG) y texto de especificaciones.
    Lanza el pipeline de agentes (extracción → percepción contextual → interpretación 3D).
    Asocia el resultado al `project_id` indicado (o crea un proyecto genérico propio).
    """
    action_id = _extract_action_id(x_coticraft_action_id or x_action_id)
    _action_start(action_id, f"Análisis de {file.filename or 'plano'}")
    stage_tracker = {"stage": "Recepción de archivo"}

    if not job_id:
        base = Path(file.filename).stem.replace(" ", "_").lower()
        job_id = f"{base}_{uuid.uuid4().hex[:6]}"

    job_dir = WORK_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    inputs_dir = job_dir / "inputs"
    inputs_dir.mkdir(exist_ok=True)

    input_path = inputs_dir / file.filename
    content = await file.read()
    await file.close()
    input_path.write_bytes(content)
    logger.info(f"Archivo recibido: {file.filename} → {input_path}")

    if especificaciones:
        (job_dir / "especificaciones.txt").write_text(
            especificaciones, encoding="utf-8"
        )

    try:
        import sys
        sys.path.insert(0, str(BASE_DIR))
        from src.ai.quota_tracker import (
            begin_project_usage_tracking,
            bind_and_flush_project_usage,
            end_project_usage_tracking,
            quota_tracker,
        )
        from src.config import settings
        if modelo_ia == "auto":
            quota_tracker.sync_active_model(force_best=True, live_check=True)
        elif modelo_ia and modelo_ia != settings.active_model_choice:
            try:
                settings.set_active_choice(modelo_ia)
            except ValueError:
                pass
        initial_model = settings.active_model_choice
        from src.ai import reset_model_selected_hook, set_model_selected_hook
        from src.ai.quota_tracker import quota_tracker
        from src.agents.orquestador_agent import ActionCancelledError, OrquestadorAgent

        usage_tok, usage_ctx = begin_project_usage_tracking(project_id=project_id or None, work_dir=WORK_DIR)
        actor_hook_tok = set_model_selected_hook(
            lambda mid: _action_set_actor(action_id, _short_actor_name(mid))
        )
        try:
            def _infer_stage_actor(stage_lbl: str) -> str:
                low_s = (stage_lbl or "").lower()
                if "compilación determinista" in low_s or "solidcraft" in low_s:
                    return "SolidCraft"
                if any(
                    k in low_s
                    for k in (
                        "lectura semántica",
                        "interpretación ia",
                        "análisis ia",
                        "multimodal",
                        "lectura de 4 vistas",
                        "diseño cad directo",
                        "modelado paso a paso",
                        "reparación",
                        "ajuste visual",
                        "auditoría visual",
                    )
                ):
                    if quota_tracker.is_auto_priority():
                        if "auditoría visual" in low_s:
                            t_type, req_v = "audit_visual", True
                        elif "reparación" in low_s:
                            t_type, req_v = "text_repair", False
                        elif "lectura semántica" in low_s or "lectura de 4 vistas del plano" in low_s:
                            t_type, req_v = "fast_read", True
                        else:
                            t_type, req_v = "cad_build", True
                        cands = quota_tracker.select_candidates_for_task(
                            task_type=t_type,
                            require_vision=req_v,
                            live_check=False,
                        )
                        if cands:
                            return _short_actor_name(cands[0]["id"])
                    return _short_actor_name(settings.active_model_choice)
                if "ocr" in low_s:
                    from src.ai.local_ollama import local_ollama
                    return _short_actor_name(local_ollama.pick_ocr_model() or "ollama:glm-ocr")
                if "triaje" in low_s:
                    from src.ai.local_ollama import local_ollama
                    return _short_actor_name(local_ollama.pick_fast_vision_model() or "ollama:qwen3.5:4b")
                return "Python"

            def _on_stage(stage_lbl: str, detail: str = "") -> None:
                stage_tracker["stage"] = stage_lbl
                _action_step(action_id, stage_lbl, detail, actor=_infer_stage_actor(stage_lbl))

            orq = OrquestadorAgent(work_base=str(WORK_DIR))
            proc_sig = inspect.signature(orq.process_file).parameters
            if action_id and "progress_callback" in proc_sig:
                await run_in_threadpool(
                    orq.process_file,
                    file_path=str(input_path),
                    user_specs=especificaciones,
                    job_id=job_id,
                    progress_callback=_on_stage,
                    cancel_check=lambda: _is_action_cancelled(action_id),
                )
            else:
                _on_stage("Extracción de datos, vectorización e interpretación", file.filename or "")
                await run_in_threadpool(
                    orq.process_file,
                    file_path=str(input_path),
                    user_specs=especificaciones,
                    job_id=job_id,
                )

            if _is_action_cancelled(action_id):
                raise ActionCancelledError("Acción cancelada por el usuario.")

            _on_stage("Registro de proyecto y parámetros", job_id)

            # Asociar el job al proyecto (lote compartido o proyecto individual nuevo)
            project_rec = _project_store().attach_job(
                job_id=job_id,
                project_id=project_id or None,
                especificaciones=especificaciones,
            )
            bind_and_flush_project_usage(usage_ctx, project_rec["project_id"], WORK_DIR)
        finally:
            reset_model_selected_hook(actor_hook_tok)
            end_project_usage_tracking(usage_tok)

        resumen_path = job_dir / "resumen_interpretacion.md"
        resumen = resumen_path.read_text(encoding="utf-8") if resumen_path.exists() else ""

        spec_path = job_dir / "model_spec.json"
        parametros = {}
        ambiguedades = []
        suposiciones = []
        contradicciones = []
        operaciones = []
        estrategia = {}
        nombre_pieza = job_id
        tipo_mat = "generico"
        origen_interpretacion = "ia_multimodal"
        error_interpretacion = None
        if spec_path.exists():
            spec = json.loads(spec_path.read_text(encoding="utf-8"))
            parametros = spec.get("parametros", {})
            ambiguedades = spec.get("ambiguedades", [])
            suposiciones = spec.get("supuestos", spec.get("suposiciones", []))
            contradicciones = spec.get("contradicciones", [])
            operaciones = spec.get("operaciones", [])
            estrategia = spec.get("estrategia", {})
            nombre_pieza = spec.get("nombre_pieza", job_id)
            tipo_mat = estrategia.get("familia_pieza") or spec.get("material", {}).get("tipo", "generico")
            origen_interpretacion = spec.get("origen_interpretacion", "ia_multimodal")
            error_interpretacion = spec.get("error_interpretacion")

        models_payload = _build_models_payload()
        auto_switched = None
        if settings.active_model_choice != initial_model:
            from_item = settings.get_catalog_item(initial_model)
            to_item = settings.get_catalog_item(settings.active_model_choice)
            auto_switched = {
                "from_id": initial_model,
                "from_label": from_item["label"] if from_item else initial_model,
                "to_id": settings.active_model_choice,
                "to_label": to_item["label"] if to_item else settings.active_model_choice,
            }

        comp_conj_path = job_dir / "componentes_conjunto.json"
        componentes_conjunto = (
            json.loads(comp_conj_path.read_text(encoding="utf-8"))
            if comp_conj_path.exists()
            else []
        )
        asm_layout_path = job_dir / "assembly_layout.json"
        assembly_layout = (
            json.loads(asm_layout_path.read_text(encoding="utf-8"))
            if asm_layout_path.exists()
            else None
        )

        estado_resp = "sin_ia_disponible" if origen_interpretacion == "error_sin_ia" else "interpretado"
        if origen_interpretacion == "error_sin_ia":
            _action_finish(
                action_id,
                ok=False,
                error_stage="Interpretación IA",
                error_detail=str(error_interpretacion or "No hay proveedor IA disponible"),
            )
        else:
            _action_finish(action_id, ok=True)
            _save_job_delivery_meta(
                job_dir,
                action_id=action_id,
                phase="process",
                fallback_model=settings.active_model_choice,
            )
        detail_extra = {}
        try:
            jd = _build_job_detail(job_id)
            for k_ex in (
                "cad",
                "renders",
                "overlays",
                "step_url",
                "stl_url",
                "dxf_url",
                "sc_path",
                "critico",
                "plan_constructivo",
                "delivery_meta",
                "source_preview_url",
                "source_file_url",
            ):
                if k_ex in jd:
                    detail_extra[k_ex] = jd[k_ex]
        except Exception:
            pass
        cad_construido = bool((detail_extra.get("cad") or {}).get("success"))
        return JSONResponse({
            "job_id": job_id,
            "project_id": project_rec["project_id"],
            "project_nombre": project_rec["nombre"],
            "nombre_pieza": nombre_pieza,
            "tipo": tipo_mat,
            "estrategia": estrategia,
            "operaciones": operaciones,
            "estado": estado_resp,
            "cad_construido": cad_construido,
            "failed_stage": "Interpretación IA" if estado_resp == "sin_ia_disponible" else None,
            "origen_interpretacion": origen_interpretacion,
            "error_interpretacion": error_interpretacion,
            "resumen": resumen,
            "parametros": parametros,
            "ambiguedades": ambiguedades,
            "suposiciones": suposiciones,
            "contradicciones": contradicciones,
            "componentes_conjunto": componentes_conjunto,
            "assembly_layout": assembly_layout,
            "excel_url": f"/api/jobs/{job_id}/excel",
            "archivo": file.filename,
            "auto_switched": auto_switched,
            **detail_extra,
            **models_payload,
        })

    except Exception as e:
        from src.agents.orquestador_agent import ActionCancelledError
        if isinstance(e, ActionCancelledError):
            _action_cancel(action_id)
            return JSONResponse(
                {
                    "job_id": job_id,
                    "estado": "cancelado",
                    "failed_stage": stage_tracker["stage"],
                    "error": str(e),
                },
                status_code=200,
            )
        logger.exception(f"Error procesando {file.filename}")
        _action_finish(action_id, ok=False, error_stage=stage_tracker["stage"], error_detail=str(e))
        return JSONResponse(
            {
                "job_id": job_id,
                "estado": "error",
                "failed_stage": stage_tracker["stage"],
                "error": str(e),
            },
            status_code=500,
        )


@app.post("/api/process-batch")
async def process_files_batch(
    files: list[UploadFile] = File(...),
    especificaciones: str = Form(default=""),
    modelo_ia: str = Form(default=""),
):
    """
    Acepta múltiples archivos a la vez (DXF, DWG, PDF, PNG, JPEG, JPG) y procesa toda
    la tanda dentro de un único proyecto genérico, devolviendo el proyecto y sus jobs.
    """
    if not files:
        raise HTTPException(400, "No se recibieron archivos para procesar.")

    proj = _project_store().init_project(especificaciones=especificaciones)
    project_id = proj["project_id"]

    results = []
    last_payload = None
    for f in files:
        resp = await process_file(
            file=f,
            especificaciones=especificaciones,
            job_id="",
            modelo_ia=modelo_ia,
            project_id=project_id,
        )
        try:
            body_data = json.loads(resp.body.decode("utf-8"))
        except Exception:
            body_data = {"archivo": f.filename, "estado": "error"}
        results.append(body_data)
        if resp.status_code == 200:
            last_payload = body_data

    models_payload = _build_models_payload()
    return JSONResponse({
        "batch": True,
        "project_id": project_id,
        "project_nombre": proj["nombre"],
        "total": len(results),
        "jobs": results,
        "last_job": last_payload,
        **models_payload,
    })


def _build_job_detail(job_id: str) -> dict:
    """Construye el payload completo de un job (pieza o conjunto)."""
    job_dir = _resolve_safe_job_dir(job_id)
    if not job_dir.exists():
        raise HTTPException(404, f"Job {job_id} no encontrado")

    result: dict = {"job_id": job_id}

    proj_rec, parent_job_id = _project_store().find_project_for_job(job_id)
    if proj_rec:
        result["project_id"] = proj_rec["project_id"]
        result["project_nombre"] = proj_rec["nombre"]
    if parent_job_id:
        result["parent_job_id"] = parent_job_id

    in_files: list[str] = []
    inputs_dir = job_dir / "inputs"
    if inputs_dir.exists():
        in_files = [f.name for f in sorted(inputs_dir.iterdir()) if f.is_file()]
        if in_files:
            result["archivo"] = in_files[0]
            result["source_file_url"] = f"/api/jobs/{job_id}/files/inputs/{in_files[0]}"

    source_preview_url: Optional[str] = None
    if (job_dir / "page_1_optimized.png").exists():
        source_preview_url = f"/api/jobs/{job_id}/files/page_1_optimized.png"
    else:
        img_exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
        for fname in in_files:
            if Path(fname).suffix.lower() in img_exts:
                source_preview_url = f"/api/jobs/{job_id}/files/inputs/{fname}"
                break
        if not source_preview_url:
            vistas_dir = job_dir / "vistas"
            if vistas_dir.exists():
                for cand in ("vista_isometrica.png", "vista_alzado.png"):
                    if (vistas_dir / cand).exists():
                        source_preview_url = f"/api/jobs/{job_id}/files/vistas/{cand}"
                        break
                if not source_preview_url:
                    first_vista = next(
                        (
                            p
                            for p in sorted(vistas_dir.iterdir())
                            if p.is_file() and p.suffix.lower() in img_exts and "_silueta" not in p.stem
                        ),
                        None,
                    )
                    if first_vista:
                        source_preview_url = f"/api/jobs/{job_id}/files/vistas/{first_vista.name}"
    result["source_preview_url"] = source_preview_url

    rp = job_dir / "resumen_interpretacion.md"
    result["resumen"] = rp.read_text(encoding="utf-8") if rp.exists() else ""

    spec: dict = {}
    sp = job_dir / "model_spec.json"
    if sp.exists():
        spec = json.loads(sp.read_text(encoding="utf-8"))
        estrategia = spec.get("estrategia", {})
        result["nombre_pieza"] = spec.get("nombre_pieza", job_id)
        result["estrategia"] = estrategia
        result["operaciones"] = spec.get("operaciones", [])
        result["parametros"] = spec.get("parametros", {})
        result["ambiguedades"] = spec.get("ambiguedades", [])
        result["suposiciones"] = spec.get("supuestos", spec.get("suposiciones", []))
        result["contradicciones"] = spec.get("contradicciones", [])
        result["tipo"] = estrategia.get("familia_pieza") or spec.get("material", {}).get("tipo", "generico")
        result["origen_interpretacion"] = spec.get("origen_interpretacion")
        result["error_interpretacion"] = spec.get("error_interpretacion")

    meta_raw: dict = {}
    meta_path = job_dir / "job_meta.json"
    if meta_path.exists():
        try:
            loaded_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(loaded_meta, dict):
                meta_raw = loaded_meta
        except Exception:
            meta_raw = {}
    primary_ai = meta_raw.get("primary_ai_model") or _infer_primary_ai_from_spec(spec)
    elapsed_meta = meta_raw.get("elapsed_s")
    result["delivery_meta"] = {
        "elapsed_s": elapsed_meta if isinstance(elapsed_meta, (int, float)) else None,
        "primary_ai_model": primary_ai,
    }

    comp_conj_path = job_dir / "componentes_conjunto.json"
    if comp_conj_path.exists():
        try:
            result["componentes_conjunto"] = json.loads(comp_conj_path.read_text(encoding="utf-8"))
        except Exception:
            result["componentes_conjunto"] = []
    else:
        result["componentes_conjunto"] = []

    asm_layout_path = job_dir / "assembly_layout.json"
    if asm_layout_path.exists():
        try:
            result["assembly_layout"] = json.loads(asm_layout_path.read_text(encoding="utf-8"))
        except Exception:
            result["assembly_layout"] = None
    else:
        result["assembly_layout"] = None
    result["excel_url"] = f"/api/jobs/{job_id}/excel"

    cad_dir = job_dir / "cad"
    result["cad"] = {}
    if cad_dir.exists():
        ejecucion = cad_dir / "ejecucion_cad.json"
        if ejecucion.exists():
            result["cad"] = json.loads(ejecucion.read_text(encoding="utf-8"))

        renders = {}
        for vista in ["isometric", "front", "top", "left", "right"]:
            rp2 = cad_dir / f"render_{vista}.png"
            if rp2.exists():
                renders[vista] = f"/api/jobs/{job_id}/files/cad/render_{vista}.png"
        result["renders"] = renders

        overlays = {}
        for ov_file in sorted(cad_dir.glob("overlay_*.png")):
            ov_key = ov_file.stem.replace("overlay_", "")
            overlays[ov_key] = f"/api/jobs/{job_id}/files/cad/{ov_file.name}"
        result["overlays"] = overlays

        step = list(cad_dir.glob("*.step"))
        stl = list(cad_dir.glob("*.stl"))
        if step:
            result["step_url"] = f"/api/jobs/{job_id}/files/cad/{step[0].name}"
        if stl:
            result["stl_url"] = f"/api/jobs/{job_id}/files/cad/{stl[0].name}"
        sc_candidate = cad_dir / f"{job_id}.sc"
        result["motor_cad"] = "solidcraft"
        result["sc_path"] = str(sc_candidate.resolve())
        result["dxf_url"] = f"/api/jobs/{job_id}/dxf"

    plan_path = cad_dir / "plan_constructivo.json"
    if plan_path.exists():
        try:
            result["plan_constructivo"] = json.loads(plan_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    critico_files = sorted(cad_dir.glob("critico_iter*.json")) if cad_dir.exists() else []
    if critico_files:
        last_critico = critico_files[-1]
        result["critico"] = json.loads(last_critico.read_text(encoding="utf-8"))

    return result


@app.get("/api/jobs/{job_id}")
async def get_job(job_id: str):
    """Retorna el estado y datos de un job."""
    return JSONResponse(_build_job_detail(job_id))


def _cad_program_signature(spec_dict: dict) -> str:
    """Firma geométrica del programa CAD actual (soporta `solidcraft_script` nativo y `cad_program`)."""
    native = spec_dict.get("solidcraft_script")
    if isinstance(native, list) and native:
        return json.dumps(native, sort_keys=True, ensure_ascii=False)
    cad_prog = spec_dict.get("cad_program") or {}
    norm_steps = []
    for st in (cad_prog.get("steps") or []):
        if isinstance(st, dict):
            norm_steps.append({k: v for k, v in st.items() if k != "description"})
        else:
            norm_steps.append(st)
    return json.dumps(norm_steps, sort_keys=True, ensure_ascii=False)


def _append_brep_snapshot(job_dir: Path, feedback_text: str, max_chars: int = 4000) -> str:
    brep_file = job_dir / "cad" / "brep_snapshot.json"
    if not brep_file.exists():
        return feedback_text
    try:
        brep_txt = brep_file.read_text(encoding="utf-8")[:max_chars]
        return f"{feedback_text}\n\nSNAPSHOT B-REP ACTUAL (cad/brep_snapshot.json):\n{brep_txt}"
    except Exception:
        return feedback_text


def _attempt_local_coder_repair(
    job_dir: Path,
    spec_dict: dict,
    feedback_text: str,
    attempt_history: Optional[list[str]] = None,
) -> bool:
    """Intenta reparar sintaxis/selectores CAD IR con el modelo coder/local de Ollama (solo si local_3d_cad_enabled=True)."""
    try:
        from src.config import settings
        if not (settings.hybrid_local_enabled and settings.local_3d_cad_enabled) or settings.active_model_choice == "deterministic:local":
            return False

        from src.agents.visual_cad_designer import VisualCadDesignerAgent
        from src.models.model_spec import ModelSpec

        full_feedback = _append_brep_snapshot(job_dir, feedback_text, max_chars=2500)
        designer = VisualCadDesignerAgent(job_dir=job_dir)
        repaired = designer.repair_program_local_coder(
            current_spec=ModelSpec.model_validate(spec_dict),
            feedback_text=full_feedback,
            attempt_history=attempt_history,
        )
        return repaired is not None
    except Exception as e:
        logger.warning(f"Auto-reparación local coder falló: {e}")
        return False


def _attempt_cloud_coder_repair(
    job_dir: Path,
    spec_dict: dict,
    feedback_text: str,
    attempt_history: Optional[list[str]] = None,
) -> bool:
    """Escala reparación B-Rep a SenseNova, OpenRouter :free o Codestral en Mistral API."""
    try:
        from src.config import settings
        if (
            not (
                settings.sensenova_api_key.strip()
                or settings.openrouter_api_key.strip()
                or settings.mistral_api_key.strip()
            )
            or settings.active_model_choice == "deterministic:local"
            or settings.active_model_choice.startswith("ollama:")
        ):
            return False

        from src.agents.visual_cad_designer import VisualCadDesignerAgent
        from src.models.model_spec import ModelSpec

        full_feedback = _append_brep_snapshot(job_dir, feedback_text, max_chars=4000)
        designer = VisualCadDesignerAgent(job_dir=job_dir)
        repaired = designer.repair_program_cloud_coder(
            current_spec=ModelSpec.model_validate(spec_dict),
            feedback_text=full_feedback,
            attempt_history=attempt_history,
        )
        return repaired is not None
    except Exception as e:
        logger.warning(f"Auto-reparación cloud coder 550B falló: {e}")
        return False


def _attempt_visual_ir_repair(
    job_dir: Path,
    spec_dict: dict,
    feedback_text: str,
    collage_path: Optional[Path] = None,
) -> bool:
    """Repara `solidcraft_script` nativo o `CadProgram` usando el agente correspondiente."""
    try:
        from src.config import settings

        if settings.active_model_choice == "deterministic:local":
            return False

        # Ruta nativa directa SolidCraft (si el job usa `solidcraft_script` sin `cad_program`)
        native_script = spec_dict.get("solidcraft_script")
        if isinstance(native_script, list) and native_script and not ((spec_dict.get("cad_program") or {}).get("steps")):
            from src.agents.solidcraft_agent import BlueprintSpec, FourViewAuditResponse, SolidCraftDirectAgent
            from src.models.evidencia import EvidenciaResult

            inputs_dir = job_dir / "inputs"
            input_file = (
                next((p for p in sorted(inputs_dir.iterdir()) if p.is_file()), None)
                if inputs_dir.exists()
                else None
            )
            ev_file = job_dir / "evidencia.json"
            ev_obj = (
                EvidenciaResult.model_validate_json(ev_file.read_text(encoding="utf-8"))
                if ev_file.exists()
                else None
            )
            agent = SolidCraftDirectAgent(job_dir=job_dir)
            bp = BlueprintSpec(
                nombre_pieza=str(spec_dict.get("nombre_pieza") or job_dir.name),
                familia_pieza=str((spec_dict.get("estrategia") or {}).get("familia_pieza") or "solido_mecanizado"),
                bbox_esperado_mm=list((spec_dict.get("verificacion_esperada") or {}).get("bbox_mm") or []),
                pliegues_esperados=int((spec_dict.get("verificacion_esperada") or {}).get("expected_bends_count") or 0),
                agujeros_esperados=int((spec_dict.get("verificacion_esperada") or {}).get("expected_holes_count") or 0),
            )
            if collage_path and collage_path.exists() and input_file is not None and ev_obj is not None:
                audit = FourViewAuditResponse(
                    aprobado=False,
                    discrepancias=[feedback_text[:600]],
                    correccion_quirurgica=feedback_text[:600],
                )
                rep, _ = agent._visual_repair_script(input_file, ev_obj, bp, native_script, audit, collage_path, None)
            else:
                rep, _ = agent._text_repair_script(bp, native_script, [feedback_text[:800]], {}, set())
            if rep and rep.commands:
                spec_dict["solidcraft_script"] = list(rep.commands)
                (job_dir / "model_spec.json").write_text(
                    json.dumps(spec_dict, indent=2, ensure_ascii=False), encoding="utf-8"
                )
                return True
            return False

        from src.agents.visual_cad_designer import VisualCadDesignerAgent
        from src.models.evidencia import EvidenciaResult
        from src.models.model_spec import ModelSpec

        inputs_dir = job_dir / "inputs"
        input_file = (
            next((p for p in sorted(inputs_dir.iterdir()) if p.is_file()), None)
            if inputs_dir.exists()
            else None
        )
        if input_file is None:
            return False

        ev_file = job_dir / "evidencia.json"
        ev_obj = (
            EvidenciaResult.model_validate_json(ev_file.read_text(encoding="utf-8"))
            if ev_file.exists()
            else None
        )
        full_feedback = _append_brep_snapshot(job_dir, feedback_text, max_chars=2500)

        if collage_path is None:
            cand_collage = job_dir / "cad" / "render_collage_2x2.png"
            collage_path = (
                cand_collage
                if cand_collage.exists()
                else VisualCadDesignerAgent.build_render_collage_2x2(job_dir / "cad")
            )

        designer = VisualCadDesignerAgent(job_dir=job_dir)
        repaired = designer.repair_program(
            input_file=input_file,
            current_spec=ModelSpec.model_validate(spec_dict),
            evidencia=ev_obj,
            feedback_text=full_feedback,
            collage_path=collage_path,
        )
        return repaired is not None
    except Exception as e:
        logger.warning(f"Auto-reparación CAD IR falló: {e}")
        return False


def _score_cad_attempt(
    comp_result,
    informe: Optional[dict],
    expected_sheet: bool = False,
) -> tuple[int, int, int, int, int, int, int]:
    """Puntúa un intento de compilación + informe del Crítico para arbitraje SolidCraft vs MitCAD."""
    aprobado = 1 if (informe and informe.get("aprobado")) else 0
    compiled = 1 if (comp_result and getattr(comp_result, "success", False)) else 0
    med = (getattr(comp_result, "medidas", None) or {}) if comp_result else {}
    bodies = med.get("bodies") or []
    has_body = 1 if bodies else 0
    is_closed = 1 if (bodies and bodies[0].get("closed", True)) else 0
    if not expected_sheet:
        sheet_ok = 1
    else:
        has_sm = bool(med.get("sheet_metal") or (bodies and bodies[0].get("sheet_metal")))
        sheet_ok = 1 if (has_sm and med.get("sheet_metal_valid") is not False) else 0
    discs = list((informe or {}).get("discrepancias") or [])
    high_discs = sum(1 for d in discs if str(d.get("severidad", "")).lower() == "alta")
    total_discs = len(discs)
    return (aprobado, compiled, has_body, is_closed, sheet_ok, -high_discs, -total_discs)


def _call_modelador_run(modelador_obj, job_id: str, engine: Optional[str] = None, defer_generic_fallback: Optional[bool] = None):
    """Invoca `modelador.run` manteniendo compatibilidad con mocks que no aceptan kwargs extra."""
    kwargs: dict = {}
    try:
        sig_params = inspect.signature(modelador_obj.run).parameters
        if engine is not None and "engine" in sig_params:
            kwargs["engine"] = engine
        if defer_generic_fallback is not None and "defer_generic_fallback" in sig_params:
            kwargs["defer_generic_fallback"] = defer_generic_fallback
    except Exception:
        pass
    return modelador_obj.run(job_id, **kwargs)


@app.post("/api/jobs/{job_id}/approve")
async def approve_job(
    job_id: str,
    parametros_editados: Optional[dict] = Body(default=None),
    revision_extra_ia: bool = Query(default=False),
    x_action_id: Optional[str] = Header(default=None, alias="X-Gravity-Action-Id"),
    x_coticraft_action_id: Optional[str] = Header(default=None, alias="X-CotiCraft-Action-Id"),
):
    """
    El usuario aprueba la interpretación (con posibles ediciones de parámetros).
    Lanza el Modelador (Fase 4) y el Crítico (Fase 5).
    """
    action_id = _extract_action_id(x_coticraft_action_id or x_action_id)
    _action_start(action_id, f"Modelado 3D ({job_id})")

    job_dir = WORK_DIR / job_id
    if not job_dir.exists():
        _action_finish(action_id, ok=False, error_stage="Validación inicial", error_detail=f"Job {job_id} no encontrado")
        raise HTTPException(404, f"Job {job_id} no encontrado")

    spec_path = job_dir / "model_spec.json"
    if not spec_path.exists():
        _action_finish(action_id, ok=False, error_stage="Validación inicial", error_detail="model_spec.json no existe aún")
        raise HTTPException(400, "model_spec.json no existe aún")

    raw_body = dict(parametros_editados or {})
    if isinstance(raw_body.get("revision_extra_ia"), bool):
        revision_extra_ia = bool(revision_extra_ia or raw_body.pop("revision_extra_ia"))
    if isinstance(raw_body.get("parametros_editados"), dict):
        parametros_editados = raw_body["parametros_editados"]
    else:
        parametros_editados = raw_body or None

    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    updated_any = False
    if parametros_editados:
        for nombre, datos in parametros_editados.items():
            if nombre in spec["parametros"] and isinstance(datos, dict) and datos.get("valor") is not None:
                spec["parametros"][nombre]["valor"] = datos.get("valor", spec["parametros"][nombre]["valor"])
                spec["parametros"][nombre]["origen"] = "usuario"
                spec["parametros"][nombre]["confianza"] = 1.0
                updated_any = True
        if updated_any and isinstance(spec.get("verificacion_esperada"), dict) and spec["verificacion_esperada"].get("bbox_mm"):
            spec["verificacion_esperada"]["bbox_mm"] = []
        spec_path.write_text(json.dumps(spec, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info(f"Parámetros editados por usuario: {list(parametros_editados.keys())}")

    # Flujo v4 composable/semántico: no pisar render_collage_2x2 ni critico_iter1.json con el agente heredado
    enfoque_mod = str((spec.get("estrategia") or {}).get("enfoque_modelado") or "")
    ej_path = job_dir / "cad" / "ejecucion_cad.json"
    plan_v4_path = job_dir / "cad" / "plan_constructivo.json"
    if enfoque_mod in ("composable_v4_determinista", "semantic_v4_determinista"):
        if updated_any and plan_v4_path.exists():
            try:
                from src.compiler.semantic_cad_compiler import SemanticCadSpec, compile_semantic_to_solidcraft

                raw_plan = json.loads(plan_v4_path.read_text(encoding="utf-8"))
                v4_spec = SemanticCadSpec.model_validate(raw_plan)
                p_map = spec.get("parametros") or {}
                if isinstance(p_map.get("ESPESOR"), dict) and p_map["ESPESOR"].get("valor") is not None:
                    v4_spec.thickness_mm = float(p_map["ESPESOR"]["valor"])
                if isinstance(p_map.get("RADIO_DOBLADO"), dict) and p_map["RADIO_DOBLADO"].get("valor") is not None:
                    v4_spec.bend_radius_mm = float(p_map["RADIO_DOBLADO"]["valor"])
                if isinstance(p_map.get("K_FACTOR"), dict) and p_map["K_FACTOR"].get("valor") is not None:
                    v4_spec.k_factor = float(p_map["K_FACTOR"]["valor"])
                comp_v4 = await run_in_threadpool(compile_semantic_to_solidcraft, v4_spec, job_dir / "cad", job_id)
                plan_v4_path.write_text(v4_spec.model_dump_json(indent=2), encoding="utf-8")
                ej_upd = {
                    "job_id": job_id,
                    "motor_cad": "solidcraft",
                    "success": comp_v4.success,
                    "modo_ejecucion": "mcp_headless",
                    "familia_pieza": v4_spec.familia_pieza,
                    "enfoque_modelado": enfoque_mod,
                    "step_path": comp_v4.step_path,
                    "stl_path": comp_v4.stl_path,
                    "sc_path": comp_v4.sc_path,
                    "flat_dxf_path": comp_v4.flat_dxf_path,
                    "flat_pattern_info": comp_v4.flat_pattern_info,
                    "screenshots": comp_v4.screenshots,
                    "medidas": comp_v4.medidas,
                    "failed": comp_v4.failed,
                    "warnings": comp_v4.warnings,
                }
                ej_path.write_text(json.dumps(ej_upd, indent=2, ensure_ascii=False), encoding="utf-8")
            except Exception as v4_recomp_exc:
                logger.warning(f"No se pudo recompilar v4 tras edición de parámetros en {job_id}: {v4_recomp_exc}")

        if ej_path.exists():
            try:
                ej_data = json.loads(ej_path.read_text(encoding="utf-8"))
            except Exception:
                ej_data = {}
            if ej_data.get("success"):
                spec["aprobado_por_usuario"] = True
                spec_path.write_text(json.dumps(spec, indent=2, ensure_ascii=False), encoding="utf-8")
                try:
                    from src.exporters.excel_bom import generate_job_excel_bom
                    await run_in_threadpool(generate_job_excel_bom, job_dir)
                except Exception:
                    pass
                _action_finish(action_id, ok=True)
                from src.config import settings as _v4_settings
                _save_job_delivery_meta(
                    job_dir,
                    action_id=action_id,
                    phase="approve",
                    fallback_model=_v4_settings.active_model_choice,
                )
                return JSONResponse({
                    "estado": "aprobado",
                    "job_id": job_id,
                    "iteracion": 1,
                    "motor_cad": "solidcraft",
                    "fallback_escalated": False,
                    "step_validator": None,
                    "local_repairs_used": 0,
                    "cloud_coder_repairs_used": 0,
                    "cloud_repairs_used": 0,
                    "visual_cloud_coder_used": 0,
                    "max_local_repairs": 0,
                    "modo_ejecucion": ej_data.get("modo_ejecucion", "mcp_headless"),
                    "step_url": f"/api/jobs/{job_id}/files/cad/{job_id}.step" if ej_data.get("step_path") else None,
                    "stl_url": f"/api/jobs/{job_id}/files/cad/{job_id}.stl" if ej_data.get("stl_path") else None,
                    "sc_path": ej_data.get("sc_path"),
                    "dxf_url": f"/api/jobs/{job_id}/dxf",
                    "excel_url": f"/api/jobs/{job_id}/excel",
                    "renders": ej_data.get("screenshots") or {},
                    "medidas": ej_data.get("medidas") or {},
                    "assembly_bom": None,
                    "sub_modelados": [],
                })

    import sys
    sys.path.insert(0, str(BASE_DIR))
    from src.agents.modelador_agent import ModeladorAgent
    from src.agents.critico_agent import CriticoAgent, MAX_ITER
    from src.ai.local_ollama import local_ollama
    from src.config import settings as _settings

    effective_engine = "solidcraft"

    modelador = ModeladorAgent(work_base=str(WORK_DIR), engine=effective_engine)
    critico = CriticoAgent(work_base=str(WORK_DIR))

    last_comp_result = None
    informe = {}
    first_spec = json.loads(spec_path.read_text(encoding="utf-8"))
    is_assembly = bool(
        (job_dir / "componentes_conjunto.json").exists()
        or first_spec.get("componentes_conjunto")
        or first_spec.get("assembly_layout")
    )
    expected_sheet = bool(
        str((first_spec.get("estrategia") or {}).get("familia_pieza") or "").strip().lower() == "chapa_metalica"
        or (first_spec.get("verificacion_esperada") or {}).get("is_sheet_metal")
    )
    primary_motor_cad = "solidcraft"
    best_sc_result = None
    best_sc_informe: dict = {}
    best_sc_score: Optional[tuple[int, int, int, int, int, int, int]] = None
    best_sc_backup_dir = job_dir / ".cad_best_backup"
    if best_sc_backup_dir.exists():
        shutil.rmtree(best_sc_backup_dir, ignore_errors=True)
    is_universal_ir = bool(
        (first_spec.get("cad_program") or {}).get("steps")
        or first_spec.get("solidcraft_script")
        or first_spec.get("origen_interpretacion") in ("ia_multimodal", "ia_local_ollama")
    )
    has_local_coder = bool(
        is_universal_ir
        and _settings.hybrid_local_enabled
        and _settings.local_3d_cad_enabled
        and _settings.active_model_choice != "deterministic:local"
        and local_ollama.pick_coder_model()
    )
    max_local = (
        max(1, min(20, int(getattr(_settings, "ollama_max_local_repairs", 5))))
        if has_local_coder
        else 0
    )
    has_cloud_coder = bool(
        is_universal_ir
        and (
            _settings.openrouter_api_key.strip()
            or _settings.mistral_api_key.strip()
        )
        and _settings.active_model_choice != "deterministic:local"
        and not _settings.active_model_choice.startswith("ollama:")
    )
    max_cloud_coder = 2 if has_cloud_coder else 0
    max_cloud = 0 if _settings.active_model_choice.startswith("ollama:") else 1
    max_visual_cloud_coder = 1 if (revision_extra_ia and has_cloud_coder) else 0
    # Compilación inicial + N locales gratis + hasta 3 coder 550B OpenRouter gratis + máx 1 multimodal visual + 1 coder 550B visual (si revision_extra_ia)
    loop_limit = (
        (1 + max_local + max_cloud_coder + max_cloud + max_visual_cloud_coder)
        if (has_local_coder or has_cloud_coder)
        else (2 if is_universal_ir else MAX_ITER)
    )
    repair_state = {
        "local_repairs_used": 0,
        "cloud_coder_repairs_used": 0,
        "cloud_repairs_used": 0,
        "visual_cloud_coder_used": 0,
        "local_stagnated": False,
        "cloud_coder_stagnated": False,
        "repair_history": [],
        "seen_signatures": {_cad_program_signature(first_spec)},
    }

    def _try_coder_tier(
        count_key: str,
        stag_key: str,
        label: str,
        repair_fn,
        spec_obj: dict,
        feedback_msg: str,
    ) -> bool:
        repair_state[count_key] += 1
        idx_try = repair_state[count_key]
        ok_patch = repair_fn(
            job_dir,
            spec_obj,
            feedback_msg,
            attempt_history=repair_state["repair_history"],
        )
        short_err = " | ".join(line.strip() for line in feedback_msg.splitlines()[:3] if line.strip())[:220]
        if ok_patch and spec_path.exists():
            updated_spec = json.loads(spec_path.read_text(encoding="utf-8"))
            new_sig = _cad_program_signature(updated_spec)
            if new_sig in repair_state["seen_signatures"]:
                repair_state[stag_key] = True
                repair_state["repair_history"].append(
                    f"Intento {label} {idx_try}: programa idéntico/estancado tras error ({short_err})"
                )
                return False
            repair_state["seen_signatures"].add(new_sig)
            repair_state["repair_history"].append(
                f"Intento {label} {idx_try}: ajustó cad_program ante ({short_err})"
            )
            return True
        repair_state[stag_key] = True
        repair_state["repair_history"].append(
            f"Intento {label} {idx_try}: {label} no devolvió parche válido"
        )
        return False

    def _run_hybrid_repair_step(
        spec_obj: dict,
        feedback_msg: str,
        collage_arg: Optional[Path] = None,
        is_compile_error: bool = False,
    ) -> bool:
        if has_local_coder and repair_state["local_repairs_used"] < max_local and not repair_state["local_stagnated"]:
            _action_set_actor(action_id, _short_actor_name(local_ollama.pick_coder_model() or "ollama:qwen3.5:9b"))
            if _try_coder_tier(
                "local_repairs_used",
                "local_stagnated",
                "local",
                _attempt_local_coder_repair,
                spec_obj,
                feedback_msg,
            ):
                return True

        if (
            is_compile_error
            and has_cloud_coder
            and repair_state["cloud_coder_repairs_used"] < max_cloud_coder
            and not repair_state["cloud_coder_stagnated"]
        ):
            cloud_coder_lbl = (
                "Codestral"
                if (not _settings.openrouter_api_key.strip() and _settings.mistral_api_key.strip())
                else "Cloud Coder"
            )
            _action_set_actor(action_id, cloud_coder_lbl)
            if _try_coder_tier(
                "cloud_coder_repairs_used",
                "cloud_coder_stagnated",
                "cloud-550B",
                _attempt_cloud_coder_repair,
                spec_obj,
                feedback_msg,
            ):
                return True

        if repair_state["cloud_repairs_used"] < max_cloud:
            repair_state["cloud_repairs_used"] += 1
            _action_set_actor(action_id, _short_actor_name(_settings.active_model_choice))
            return _attempt_visual_ir_repair(job_dir, spec_obj, feedback_msg, collage_path=collage_arg)

        if (
            not is_compile_error
            and has_cloud_coder
            and repair_state["visual_cloud_coder_used"] < max_visual_cloud_coder
            and not repair_state["cloud_coder_stagnated"]
        ):
            _action_set_actor(action_id, "Cloud Coder")
            if _try_coder_tier(
                "visual_cloud_coder_used",
                "cloud_coder_stagnated",
                "cloud-550B-visual",
                _attempt_cloud_coder_repair,
                spec_obj,
                feedback_msg,
            ):
                return True
        return False

    def _snapshot_best_solidcraft(comp_res_obj, inf_obj: dict) -> None:
        nonlocal best_sc_result, best_sc_informe, best_sc_score
        cur_sc = _score_cad_attempt(comp_res_obj, inf_obj, expected_sheet)
        if best_sc_score is None or cur_sc > best_sc_score:
            best_sc_score = cur_sc
            best_sc_result = comp_res_obj
            best_sc_informe = dict(inf_obj or {})
            cad_src = job_dir / "cad"
            if cad_src.exists():
                shutil.rmtree(best_sc_backup_dir, ignore_errors=True)
                try:
                    shutil.copytree(cad_src, best_sc_backup_dir)
                except Exception:
                    pass

    def _cleanup_best_sc_backup() -> None:
        if best_sc_backup_dir.exists():
            shutil.rmtree(best_sc_backup_dir, ignore_errors=True)

    def _restore_best_sc_backup() -> None:
        if best_sc_backup_dir.exists():
            cad_dst = job_dir / "cad"
            shutil.rmtree(cad_dst, ignore_errors=True)
            shutil.copytree(best_sc_backup_dir, cad_dst)
            shutil.rmtree(best_sc_backup_dir, ignore_errors=True)

    async def _finalize_approved_response(comp_res_obj, iter_num: int, step_val_dict: Optional[dict], fallback_escalated: bool = False) -> JSONResponse:
        _cleanup_best_sc_backup()
        _action_step(action_id, "Exportación final y tabla Excel BOM", job_id)
        comp_conj_file = job_dir / "componentes_conjunto.json"
        sub_modelados = []
        if comp_conj_file.exists():
            try:
                sub_items = json.loads(comp_conj_file.read_text(encoding="utf-8"))
                for s_item in sub_items:
                    if _is_action_cancelled(action_id):
                        _action_cancel(action_id)
                        return JSONResponse({"estado": "cancelado", "job_id": job_id, "failed_stage": "Sub-piezas de conjunto"})
                    sid = s_item.get("sub_job_id")
                    if sid and (WORK_DIR / sid / "model_spec.json").exists():
                        sub_sc = WORK_DIR / sid / "cad" / f"{sid}.sc"
                        if sub_sc.exists() and sub_sc.stat().st_size > 0:
                            sub_modelados.append({"sub_job_id": sid, "success": True})
                        else:
                            s_res = await run_in_threadpool(_call_modelador_run, modelador, sid)
                            await run_in_threadpool(lambda s_id=sid: critico.run(s_id, iteration=1))
                            sub_modelados.append({"sub_job_id": sid, "success": s_res.success})
            except Exception as e:
                logger.warning(f"Error compilando sub-piezas de {job_id}: {e}")

        try:
            from src.exporters.excel_bom import generate_job_excel_bom
            await run_in_threadpool(generate_job_excel_bom, job_dir)
        except Exception as e:
            logger.warning(f"No se pudo regenerar Excel BOM para {job_id}: {e}")

        _action_finish(action_id, ok=True)
        _save_job_delivery_meta(
            job_dir,
            action_id=action_id,
            phase="approve",
            fallback_model=_settings.active_model_choice,
        )
        return JSONResponse({
            "estado": "aprobado",
            "job_id": job_id,
            "iteracion": iter_num,
            "motor_cad": "mitcad" if getattr(comp_res_obj, "modo_ejecucion", "") == "mitcad_mcp" else "solidcraft",
            "fallback_escalated": fallback_escalated,
            "step_validator": step_val_dict,
            "local_repairs_used": repair_state["local_repairs_used"],
            "cloud_coder_repairs_used": repair_state["cloud_coder_repairs_used"],
            "cloud_repairs_used": repair_state["cloud_repairs_used"],
            "visual_cloud_coder_used": repair_state["visual_cloud_coder_used"],
            "max_local_repairs": max_local,
            "modo_ejecucion": comp_res_obj.modo_ejecucion,
            "step_url": f"/api/jobs/{job_id}/files/cad/{job_id}.step" if comp_res_obj.step_path else None,
            "stl_url": f"/api/jobs/{job_id}/files/cad/{job_id}.stl" if comp_res_obj.stl_path else None,
            "sc_path": comp_res_obj.sc_path,
            "dxf_url": f"/api/jobs/{job_id}/dxf",
            "excel_url": f"/api/jobs/{job_id}/excel",
            "renders": comp_res_obj.screenshots,
            "medidas": comp_res_obj.medidas,
            "assembly_bom": comp_res_obj.assembly_bom,
            "sub_modelados": sub_modelados,
        })

    async def _try_level2_secondary_escalation(spec_obj: dict, trigger_reason: str) -> tuple[bool, Optional[object], Optional[dict]]:
        return False, None, None

    from src.ai.quota_tracker import begin_project_usage_tracking, end_project_usage_tracking

    proj_rec_ap, _ = _project_store().find_project_for_job(job_id)
    ap_usage_tok, _ = begin_project_usage_tracking(
        project_id=proj_rec_ap["project_id"] if proj_rec_ap else None,
        work_dir=WORK_DIR,
    )
    last_iter = 0
    try:
        for iteracion in range(1, loop_limit + 1):
            last_iter = iteracion
            if _is_action_cancelled(action_id):
                _action_cancel(action_id)
                return JSONResponse({
                    "estado": "cancelado",
                    "job_id": job_id,
                    "failed_stage": f"Iteración {iteracion}: Inicio",
                    "mensaje": "Acción cancelada por el usuario.",
                })

            logger.info(f"[Approve] Iteración {iteracion}/{loop_limit} para {job_id}")
            spec = json.loads(spec_path.read_text(encoding="utf-8"))
            has_cad_program = bool((spec.get("cad_program") or {}).get("steps"))
            use_universal_repair = bool(
                has_cad_program or spec.get("origen_interpretacion") != "interprete_legacy"
            )

            comp_stage = f"Iteración {iteracion}: Compilación CAD ({effective_engine})"
            _action_step(action_id, comp_stage, job_id)
            try:
                comp_result = await run_in_threadpool(
                    _call_modelador_run,
                    modelador,
                    job_id,
                    defer_generic_fallback=False,
                )
                last_comp_result = comp_result
            except Exception as e:
                _action_finish(action_id, ok=False, error_stage=comp_stage, error_detail=str(e))
                return JSONResponse({"error": str(e), "fase": "modelado", "failed_stage": comp_stage}, status_code=500)

            if _is_action_cancelled(action_id):
                _action_cancel(action_id)
                return JSONResponse({
                    "estado": "cancelado",
                    "job_id": job_id,
                    "failed_stage": comp_stage,
                    "mensaje": "Acción cancelada por el usuario.",
                })

            if not comp_result.success:
                _snapshot_best_solidcraft(comp_result, {})
                if (
                    use_universal_repair
                    and spec.get("origen_interpretacion") != "error_sin_ia"
                    and iteracion < loop_limit
                ):
                    rep_stage = f"Iteración {iteracion}: Reparación de error de compilación"
                    _action_step(action_id, rep_stage, "; ".join((comp_result.errores or [])[:2]), actor=_short_actor_name(_settings.active_model_choice))
                    fb_err = (
                        "Errores de compilación (SolidCraft):\n"
                        + "\n".join(
                            comp_result.errores or ["Error desconocido durante compilación del programa CAD IR."]
                        )
                    )
                    if await run_in_threadpool(_run_hybrid_repair_step, spec, fb_err, None, True):
                        continue

                esc_ok, esc_res, esc_inf = await _try_level2_secondary_escalation(
                    spec, "; ".join((comp_result.errores or [])[:2]) or "error de compilación tras reparaciones"
                )
                if esc_ok and esc_res is not None and esc_inf is not None:
                    last_comp_result = esc_res
                    informe = esc_inf
                    if esc_inf.get("aprobado"):
                        return await _finalize_approved_response(esc_res, iteracion, None, fallback_escalated=True)
                    break

                _action_finish(
                    action_id,
                    ok=False,
                    error_stage=comp_stage,
                    error_detail="; ".join(comp_result.errores or ["Error de compilación"]),
                )
                return JSONResponse({
                    "estado": "error_compilacion",
                    "job_id": job_id,
                    "failed_stage": comp_stage,
                    "motor_cad": "solidcraft",
                    "local_repairs_used": repair_state["local_repairs_used"],
                    "cloud_coder_repairs_used": repair_state["cloud_coder_repairs_used"],
                    "cloud_repairs_used": repair_state["cloud_repairs_used"],
                    "visual_cloud_coder_used": repair_state["visual_cloud_coder_used"],
                    "max_local_repairs": max_local,
                    "errores": comp_result.errores,
                    "advertencias": comp_result.advertencias,
                })

            crit_stage = f"Iteración {iteracion}: Verificación metrológica del Crítico"
            _action_step(action_id, crit_stage, str(comp_result.modo_ejecucion))
            informe = await run_in_threadpool(
                lambda: critico.run(
                    job_id,
                    iteration=iteracion,
                    visual_audit_ia=bool(revision_extra_ia),
                )
            )

            if _is_action_cancelled(action_id):
                _action_cancel(action_id)
                return JSONResponse({
                    "estado": "cancelado",
                    "job_id": job_id,
                    "failed_stage": crit_stage,
                    "mensaje": "Acción cancelada por el usuario.",
                })

            step_val_dict = None
            if (
                informe.get("aprobado")
                and revision_extra_ia
            ):
                try:
                    from src.agents.step_validator import validate_solidcraft_checkpoint

                    flat_info = getattr(comp_result, "flat_pattern_info", None) or {}
                    collage_cand = flat_info.get("render_collage_2x2")
                    collage_p = Path(collage_cand) if collage_cand else (job_dir / "cad" / "render_collage_2x2.png")
                    bp_candidates = sorted(
                        p for p in job_dir.iterdir()
                        if p.is_file()
                        and p.suffix.lower() in (".png", ".jpg", ".jpeg")
                        and p.name.startswith(("pagina", "page", "plano", "input"))
                    )
                    if not bp_candidates:
                        bp_candidates = sorted(
                            p for p in job_dir.iterdir()
                            if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg")
                        )
                    if collage_p.exists() and bp_candidates:
                        _action_step(action_id, f"Iteración {iteracion}: Validación visual SolidCraft", collage_p.name, actor="IA Validador")
                        expected_bb = (spec.get("verificacion_esperada") or {}).get("bbox_mm") or []
                        val_rep = await run_in_threadpool(
                            lambda: validate_solidcraft_checkpoint(
                                blueprint_png=bp_candidates[0],
                                render_png=collage_p,
                                step_telemetry=flat_info.get("step_telemetry"),
                                sheet_invalidated_at_step=flat_info.get("sheet_invalidated_at_step"),
                                expected_bbox_mm=expected_bb,
                            )
                        )
                        if val_rep is not None:
                            step_val_dict = val_rep.model_dump()
                            if (not val_rep.aprobado) and iteracion < loop_limit and use_universal_repair:
                                informe["aprobado"] = False
                                ins = list(informe.get("instrucciones_para_interprete") or [])
                                if val_rep.sugerencia_breve:
                                    ins.append(val_rep.sugerencia_breve)
                                for df in (val_rep.defectos_fabricacion or []):
                                    ins.append(f"Defecto manufactura SolidCraft ({val_rep.paso_sospechoso or 'cad'}): {df}")
                                if not ins:
                                    ins.append("Corregir defecto geométrico o secuencia detectado por step_validator.")
                                informe["instrucciones_para_interprete"] = ins
                                informe["render_collage_2x2"] = str(collage_p)
                except Exception as exc:
                    logger.warning(f"validate_solidcraft_checkpoint omitido en {job_id}: {exc}")

            if informe["aprobado"]:
                return await _finalize_approved_response(
                    comp_result,
                    iteracion,
                    step_val_dict,
                    fallback_escalated=False,
                )

            _snapshot_best_solidcraft(comp_result, informe)

            if iteracion < loop_limit and informe.get("instrucciones_para_interprete"):
                if _is_action_cancelled(action_id):
                    _action_cancel(action_id)
                    return JSONResponse({"estado": "cancelado", "job_id": job_id, "failed_stage": crit_stage})
                logger.info("[Approve] Discrepancias detectadas. Intentando corrección...")
                _action_step(action_id, f"Iteración {iteracion}: Corrección de discrepancias", job_id)
                if use_universal_repair:
                    fb_crit = (
                        "INSTRUCCIONES DEL CRÍTICO:\n"
                        + "\n".join(f"- {ins}" for ins in informe["instrucciones_para_interprete"])
                        + "\n\nDISCREPANCIAS:\n"
                        + json.dumps(informe.get("discrepancias", []), indent=2, ensure_ascii=False)[:2000]
                        + "\n\nMEDIDAS REALES SOLIDCRAFT:\n"
                        + json.dumps(informe.get("medidas_reales", {}), indent=2, ensure_ascii=False)[:1200]
                    )
                    collage_arg = Path(informe["render_collage_2x2"]) if informe.get("render_collage_2x2") else None
                    if not await run_in_threadpool(_run_hybrid_repair_step, spec, fb_crit, collage_arg, False):
                        break
                else:
                    try:
                        from src.agents.interprete_agent import Interprete3DAgent
                        interprete = Interprete3DAgent(work_base=str(WORK_DIR))
                        await run_in_threadpool(
                            lambda: interprete.apply_corrections(
                                job_id,
                                informe["instrucciones_para_interprete"],
                                critico_report=informe,
                            )
                        )
                    except Exception as e:
                        logger.warning(f"Corrección automática falló: {e}")
                        break

        # Nivel 2 + Nivel 3: si el motor primario no logró aprobación tras agotar reparaciones, escalar al secundario
        latest_spec = json.loads(spec_path.read_text(encoding="utf-8"))
        discs_summary = "; ".join(
            str(d.get("descripcion") or d.get("tipo") or "")
            for d in (informe.get("discrepancias") or [])[:2]
        ) or "Motor primario no aprobó tras reparaciones"
        esc_ok, esc_res, esc_inf = await _try_level2_secondary_escalation(latest_spec, discs_summary)
        if esc_ok and esc_res is not None and esc_inf is not None:
            last_comp_result = esc_res
            informe = esc_inf
            if esc_inf.get("aprobado"):
                return await _finalize_approved_response(
                    esc_res,
                    loop_limit + 1,
                    None,
                    fallback_escalated=True,
                )
        elif best_sc_result is not None and (
            last_comp_result is None
            or best_sc_score is not None
            and best_sc_score > _score_cad_attempt(last_comp_result, informe, expected_sheet)
        ):
            _restore_best_sc_backup()
            last_comp_result = best_sc_result
            if best_sc_informe:
                informe = best_sc_informe

        max_fail_stage = f"Iteración {last_iter or 1}: Verificación / convergencia del Crítico"
        _action_finish(
            action_id,
            ok=False,
            error_stage=max_fail_stage,
            error_detail="Se alcanzó el máximo de iteraciones de corrección.",
        )
        final_motor = "solidcraft"
        fallback_payload: dict = {
            "estado": "max_iteraciones_alcanzadas",
            "job_id": job_id,
            "failed_stage": max_fail_stage,
            "motor_cad": final_motor,
            "fallback_escalated": bool(
                effective_engine == "auto" and final_motor != primary_motor_cad
            ),
            "local_repairs_used": repair_state["local_repairs_used"],
            "cloud_coder_repairs_used": repair_state["cloud_coder_repairs_used"],
            "cloud_repairs_used": repair_state["cloud_repairs_used"],
            "visual_cloud_coder_used": repair_state["visual_cloud_coder_used"],
            "max_local_repairs": max_local,
            "mensaje": "Se alcanzó el máximo de iteraciones de corrección. Revise manualmente.",
            "ultimo_informe": informe,
        }
        if last_comp_result is not None and last_comp_result.success:
            try:
                from src.exporters.excel_bom import generate_job_excel_bom
                generate_job_excel_bom(job_dir)
            except Exception:
                pass
            fallback_payload.update({
                "modo_ejecucion": last_comp_result.modo_ejecucion,
                "step_url": f"/api/jobs/{job_id}/files/cad/{job_id}.step" if last_comp_result.step_path else None,
                "stl_url": f"/api/jobs/{job_id}/files/cad/{job_id}.stl" if last_comp_result.stl_path else None,
                "sc_path": last_comp_result.sc_path,
                "dxf_url": f"/api/jobs/{job_id}/dxf",
                "excel_url": f"/api/jobs/{job_id}/excel",
                "renders": last_comp_result.screenshots,
                "medidas": last_comp_result.medidas,
                "assembly_bom": last_comp_result.assembly_bom,
            })
            _save_job_delivery_meta(
                job_dir,
                action_id=action_id,
                phase="approve",
                fallback_model=_settings.active_model_choice,
            )
        return JSONResponse(fallback_payload)
    finally:
        end_project_usage_tracking(ap_usage_tok)
        _cleanup_best_sc_backup()


@app.post("/api/jobs/{job_id}/audit-visual")
async def audit_job_visual(
    job_id: str,
    payload: Optional[dict] = Body(default=None),
    x_action_id: Optional[str] = Header(default=None, alias="X-Gravity-Action-Id"),
    x_coticraft_action_id: Optional[str] = Header(default=None, alias="X-CotiCraft-Action-Id"),
):
    """Ejecuta bajo demanda la auditoría visual VLM (Capa 2) comparando plano vs renders 2x2."""
    action_id = _extract_action_id(x_coticraft_action_id or x_action_id)
    _action_start(action_id, f"Auditoría visual ({job_id})")
    job_dir = WORK_DIR / job_id
    if not job_dir.exists():
        _action_finish(action_id, ok=False, error_stage="Búsqueda de proyecto", error_detail=f"Job {job_id} no encontrado")
        raise HTTPException(404, f"Job {job_id} no encontrado")
    from src.agents.critico_agent import CriticoAgent
    from src.ai.quota_tracker import track_project_usage

    prefer_local = True if payload is None else bool(payload.get("prefer_local", True))
    critico = CriticoAgent(work_base=str(WORK_DIR))
    proj_rec, _ = _project_store().find_project_for_job(job_id)
    proj_id_str = proj_rec["project_id"] if proj_rec else None
    _action_step(action_id, "Comparación visual VLM plano vs renders 3D", job_id)
    try:
        with track_project_usage(proj_id_str, WORK_DIR):
            informe = await run_in_threadpool(
                lambda: critico.run(job_id, iteration=1, visual_audit_ia=True, prefer_local_audit=prefer_local)
            )
    except Exception as exc:
        _action_finish(action_id, ok=False, error_stage="Auditoría visual VLM", error_detail=str(exc))
        raise
    _action_finish(action_id, ok=True)
    return JSONResponse({
        "job_id": job_id,
        "aprobado": informe.get("aprobado"),
        "auditoria_visual_vlm": informe.get("auditoria_visual_vlm"),
        "discrepancias": informe.get("discrepancias", []),
        "render_collage_2x2": informe.get("render_collage_2x2"),
    })


def _ensure_sc_base_file(job_dir: Path, job_id: str) -> Optional[Path]:
    """Garantiza que exista el archivo SolidCraft base (.sc) en cad/, reconstruyéndolo si proviene de una sesión live previa."""
    cad_dir = job_dir / "cad"
    if not cad_dir.exists():
        return None
    sc_path = cad_dir / f"{job_id}.sc"
    if sc_path.exists() and sc_path.stat().st_size > 0:
        return sc_path

    # Reconstruir desde solidcraft_script.json o llamadas_mcp.json si existe
    script_path = cad_dir / "solidcraft_script.json"
    if not script_path.exists():
        llamadas_path = cad_dir / "llamadas_mcp.json"
        if llamadas_path.exists():
            try:
                calls = json.loads(llamadas_path.read_text(encoding="utf-8"))
                skip_cmds = {"inspect.measure", "file.export_step", "file.export_stl", "file.save", "ui.screenshot", "ui.key"}
                kernel_cmds = [
                    {"command": c["command"], "params": c.get("params") or {}}
                    for c in calls
                    if isinstance(c, dict) and c.get("command") and c["command"] not in skip_cmds
                ]
                if kernel_cmds:
                    script_path.write_text(json.dumps(kernel_cmds, indent=2, ensure_ascii=False), encoding="utf-8")
            except Exception:
                pass

    if script_path.exists() and SOLIDCRAFT_CLI_PATH.exists():
        try:
            subprocess.run(
                [str(SOLIDCRAFT_CLI_PATH), "run", str(script_path), "--save", str(sc_path), "--allow-errors"],
                capture_output=True,
                text=True,
                timeout=30,
                **hidden_subprocess_kwargs(),
            )
        except Exception as e:
            logger.warning(f"No se pudo reconstruir {sc_path}: {e}")

    return sc_path if sc_path.exists() else None


def _sync_exports_from_sc_if_edited(job_dir: Path, job_id: str, force: bool = False) -> bool:
    """
    Si el archivo base .sc fue editado y guardado más recientemente que el .step/.stl (o si se solicita force=True),
    regenera automáticamente el .step y .stl desde el .sc para que la descarga entregue siempre la versión editada.
    """
    cad_dir = job_dir / "cad"
    if not cad_dir.exists():
        return False
    sc_path = _ensure_sc_base_file(job_dir, job_id)
    step_path = cad_dir / f"{job_id}.step"
    stl_path = cad_dir / f"{job_id}.stl"

    if force:
        try:
            client = SolidCraftClient()
            if client.is_available():
                if sc_path:
                    client.call("file.save", {"path": str(sc_path.resolve())})
                client.call("file.export_step", {"path": str(step_path.resolve())})
                client.call("file.export_stl", {"path": str(stl_path.resolve())})
                return True
        except Exception:
            pass

    if not sc_path or not sc_path.exists() or not SOLIDCRAFT_CLI_PATH.exists():
        return False

    sc_mtime = sc_path.stat().st_mtime
    step_mtime = step_path.stat().st_mtime if step_path.exists() else 0.0
    stl_mtime = stl_path.stat().st_mtime if stl_path.exists() else 0.0

    if force or sc_mtime > step_mtime + 0.5 or sc_mtime > stl_mtime + 0.5:
        try:
            proc = subprocess.run(
                [
                    str(SOLIDCRAFT_CLI_PATH),
                    "run",
                    "--in",
                    str(sc_path.resolve()),
                    "--out",
                    str(step_path.resolve()),
                    "--out",
                    str(stl_path.resolve()),
                    "--allow-errors",
                ],
                capture_output=True,
                text=True,
                timeout=30,
                **hidden_subprocess_kwargs(),
            )
            return proc.returncode == 0
        except Exception as e:
            logger.warning(f"Error sincronizando STEP/STL desde {sc_path}: {e}")
    return False


@app.get("/api/jobs/{job_id}/files/{filepath:path}")
async def get_job_file(job_id: str, filepath: str):
    """Sirve archivos generados por el job (renders, STEP, STL). Si se pide STEP/STL y el .sc base fue editado, actualiza antes de entregar."""
    job_dir = _resolve_safe_job_dir(job_id)
    if filepath.lower().endswith((".step", ".stl")):
        _sync_exports_from_sc_if_edited(job_dir, job_id, force=False)
    file_path = job_dir / filepath
    if not file_path.exists():
        raise HTTPException(404, f"Archivo {filepath} no encontrado en job {job_id}")
    download_name = file_path.name if filepath.lower().endswith((".step", ".stl", ".sc", ".dxf")) else None
    return FileResponse(str(file_path), filename=download_name)


@app.post("/api/jobs/{job_id}/open-sc-location")
async def open_sc_location(job_id: str, payload: Optional[dict] = Body(default=None)):
    """
    Abre directamente en el Explorador de Windows la ubicación del archivo SolidCraft base (.sc)
    seleccionándolo (o abriéndolo en SolidCraft si open_file=True) para que el usuario pueda editarlo.
    """
    job_dir = _resolve_safe_job_dir(job_id)
    if not job_dir.exists():
        raise HTTPException(404, f"Job {job_id} no encontrado")
    cad_dir = (job_dir / "cad").resolve()
    sc_path = _ensure_sc_base_file(job_dir, job_id)
    target_path = sc_path.resolve() if (sc_path and sc_path.exists()) else cad_dir

    open_file = bool((payload or {}).get("open_file", False))
    opened = False
    try:
        if os.name == "nt":
            if open_file and sc_path and sc_path.exists():
                os.startfile(str(target_path))  # type: ignore[attr-defined]
            elif sc_path and sc_path.exists():
                subprocess.Popen(["explorer.exe", f"/select,{target_path}"])
            else:
                subprocess.Popen(["explorer.exe", str(cad_dir)])
            opened = True
    except Exception as e:
        logger.warning(f"No se pudo abrir el explorador para {target_path}: {e}")

    return JSONResponse({
        "job_id": job_id,
        "sc_path": str(target_path),
        "folder_path": str(cad_dir),
        "opened": opened,
    })


@app.post("/api/jobs/{job_id}/sync-step")
async def sync_step_from_sc(job_id: str):
    """Fuerza la actualización del archivo STEP y STL a partir del archivo base .sc editado (o de la sesión activa de SolidCraft)."""
    job_dir = _resolve_safe_job_dir(job_id)
    if not job_dir.exists():
        raise HTTPException(404, f"Job {job_id} no encontrado")
    updated = _sync_exports_from_sc_if_edited(job_dir, job_id, force=True)
    step_path = job_dir / "cad" / f"{job_id}.step"
    return JSONResponse({
        "job_id": job_id,
        "updated": updated,
        "step_exists": step_path.exists(),
        "step_url": f"/api/jobs/{job_id}/files/cad/{job_id}.step",
    })


@app.get("/api/jobs/{job_id}/dxf")
async def generate_and_download_dxf(job_id: str, allow_top_projection: bool = False):
    """
    Genera bajo demanda (solo cuando el usuario hace clic en 'Descargar archivo DXF')
    el archivo DXF del modelo 3D (desarrollo plano con líneas de plegado si es chapa metálica,
    o proyección técnica 2D si es sólido) y lo entrega para descarga.
    En piezas de chapa metálica NO degrada silenciosamente a proyección superior: devuelve HTTP 422
    si no existe desarrollo plano válido, salvo que se pase `allow_top_projection=true`.
    """
    job_dir = _resolve_safe_job_dir(job_id)
    if not job_dir.exists():
        raise HTTPException(404, f"Job {job_id} no encontrado")
    cad_dir = job_dir / "cad"
    cad_dir.mkdir(parents=True, exist_ok=True)
    dxf_path = (cad_dir / f"{job_id}.dxf").resolve()
    flat_dxf_candidate = (cad_dir / f"{job_id}_flat.dxf").resolve()
    ejecucion_file = cad_dir / "ejecucion_cad.json"
    ej_data: dict = {}
    if ejecucion_file.exists():
        try:
            ej_data = json.loads(ejecucion_file.read_text(encoding="utf-8"))
        except Exception:
            ej_data = {}
    spec_data: dict = {}
    spec_file = job_dir / "model_spec.json"
    if spec_file.exists():
        try:
            spec_data = json.loads(spec_file.read_text(encoding="utf-8"))
        except Exception:
            spec_data = {}
    es_chapa = bool(
        str((spec_data.get("estrategia") or {}).get("familia_pieza") or "").strip().lower() == "chapa_metalica"
        or (spec_data.get("verificacion_esperada") or {}).get("is_sheet_metal")
        or str((spec_data.get("material") or {}).get("tipo") or "").strip().lower() == "chapa_metalica"
        or str(ej_data.get("familia_pieza") or "").strip().lower() == "chapa_metalica"
        or (ej_data.get("medidas") or {}).get("sheet_metal")
    )

    if flat_dxf_candidate.exists() and flat_dxf_candidate.stat().st_size > 0:
        if not dxf_path.exists() or dxf_path.stat().st_size == 0 or (
            flat_dxf_candidate.stat().st_mtime > dxf_path.stat().st_mtime + 0.5
        ):
            shutil.copyfile(flat_dxf_candidate, dxf_path)

    sc_path = _ensure_sc_base_file(job_dir, job_id)
    ref_file = sc_path

    need_generate = not dxf_path.exists() or dxf_path.stat().st_size == 0
    if not need_generate and ref_file and ref_file.exists():
        if ref_file.stat().st_mtime > dxf_path.stat().st_mtime + 0.5:
            need_generate = True

    if need_generate:
        if dxf_path.exists():
            try:
                dxf_path.unlink()
            except Exception:
                pass

        if sc_path and sc_path.exists() and SOLIDCRAFT_CLI_PATH.exists():
            # 1) Intentar exportación nativa de desarrollo plano de Chapa Metálica (sheet.export_dxf)
            tmp_dxf_script = cad_dir / "_on_demand_dxf_script.json"
            try:
                tmp_dxf_script.write_text(
                    json.dumps(
                        [{"command": "sheet.export_dxf", "params": {"path": str(dxf_path), "bend_notes": True}}],
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                subprocess.run(
                    [str(SOLIDCRAFT_CLI_PATH), "run", str(tmp_dxf_script), "--in", str(sc_path.resolve()), "--allow-errors"],
                    capture_output=True,
                    text=True,
                    timeout=30,
                    **hidden_subprocess_kwargs(),
                )
            except Exception as e:
                logger.warning(f"sheet.export_dxf no aplicable en {job_id}: {e}")

            # 2) Si la pieza no es chapa metálica (o el cliente pidió proyección superior explícita), exportar vista 2D DXF
            if (not dxf_path.exists() or dxf_path.stat().st_size == 0) and (not es_chapa or allow_top_projection):
                try:
                    tmp_dxf_script.write_text(
                        json.dumps(
                            [
                                {"command": "view.top", "params": {}},
                                {
                                    "command": "file.export_view_dxf",
                                    "params": {"path": str(dxf_path), "hidden": "dashed", "curves": "arcs"},
                                },
                            ],
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                    subprocess.run(
                        [str(SOLIDCRAFT_CLI_PATH), "run", str(tmp_dxf_script), "--in", str(sc_path.resolve()), "--allow-errors"],
                        capture_output=True,
                        text=True,
                        timeout=30,
                        **hidden_subprocess_kwargs(),
                    )
                except Exception as e:
                    logger.warning(f"file.export_view_dxf falló en {job_id}: {e}")
            try:
                if tmp_dxf_script.exists():
                    tmp_dxf_script.unlink()
            except Exception:
                pass

        # 3) Respaldo mediante socket live si SolidCraft está abierto
        if not dxf_path.exists() or dxf_path.stat().st_size == 0:
            try:
                client = SolidCraftClient()
                if client.is_available():
                    client.call("sheet.export_dxf", {"path": str(dxf_path), "bend_notes": True})
                    if (not dxf_path.exists() or dxf_path.stat().st_size == 0) and (not es_chapa or allow_top_projection):
                        client.call("file.export_view_dxf", {"path": str(dxf_path), "hidden": "dashed", "curves": "arcs"})
            except Exception:
                pass

        if es_chapa and not allow_top_projection and (not dxf_path.exists() or dxf_path.stat().st_size == 0):
            raise HTTPException(
                422,
                "No se pudo generar el desarrollo plano DXF de la chapa metálica. Agrega ?allow_top_projection=true para exportar una proyección superior 2D de referencia.",
            )

    if not dxf_path.exists() or dxf_path.stat().st_size == 0:
        raise HTTPException(500, "No se pudo generar el archivo DXF para este modelo.")

    return FileResponse(str(dxf_path), filename=f"{job_id}.dxf", media_type="application/dxf")


@app.get("/api/jobs/{job_id}/excel")
async def download_job_excel_bom(job_id: str):
    """Genera/actualiza y entrega la tabla Excel de ingeniería (BOM + clasificación + ubicaciones 3D)."""
    job_dir = _resolve_safe_job_dir(job_id)
    if not job_dir.exists():
        raise HTTPException(404, f"Job {job_id} no encontrado")
    try:
        from src.exporters.excel_bom import generate_job_excel_bom
        xlsx_path = generate_job_excel_bom(job_dir)
    except Exception as e:
        logger.exception(f"Error generando Excel BOM para {job_id}")
        raise HTTPException(500, f"No se pudo generar el archivo Excel BOM: {e}")

    return FileResponse(
        str(xlsx_path),
        filename=f"{job_id}_BOM.xlsx",
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


@app.get("/api/jobs/{job_id}/assembly-layout")
async def get_assembly_layout(job_id: str):
    """Devuelve el mapa de ensamblaje 3D y BOM estructurado (assembly_layout.json)."""
    job_dir = _resolve_safe_job_dir(job_id)
    layout_path = job_dir / "assembly_layout.json"
    if not layout_path.exists():
        raise HTTPException(404, f"assembly_layout.json no existe para {job_id}")
    return JSONResponse(json.loads(layout_path.read_text(encoding="utf-8")))


@app.put("/api/jobs/{job_id}/assembly-layout")
async def update_assembly_layout(job_id: str, payload: dict = Body(...)):
    """Permite ajustar manualmente nombres, cantidades o posiciones 3D del ensamblaje antes de recompilar."""
    from src.models.assembly_layout import AssemblyLayout
    from src.exporters.excel_bom import generate_job_excel_bom

    job_dir = _resolve_safe_job_dir(job_id)
    if not job_dir.exists():
        raise HTTPException(404, f"Job {job_id} no encontrado")
    try:
        validated = AssemblyLayout.model_validate(payload)
        (job_dir / "assembly_layout.json").write_text(
            validated.model_dump_json(indent=2),
            encoding="utf-8",
        )
        generate_job_excel_bom(job_dir)
        return JSONResponse({"status": "ok", "job_id": job_id, "total_instancias": validated.total_instancias})
    except Exception as e:
        raise HTTPException(400, f"Layout de ensamblaje inválido: {e}")


def _resolve_safe_job_dir(job_id: str) -> Path:
    """Resuelve una carpeta de job validando que permanezca dentro de WORK_DIR."""
    if not job_id or "/" in job_id or "\\" in job_id or ".." in job_id:
        raise HTTPException(400, f"ID de proyecto inválido: {job_id}")
    base = WORK_DIR.resolve()
    target = (WORK_DIR / job_id).resolve()
    if target.parent != base:
        raise HTTPException(400, f"Ruta de proyecto fuera de WORK_DIR: {job_id}")
    return target


def _handle_remove_readonly(func, path, exc_info):
    try:
        os.chmod(path, stat.S_IWRITE)
        func(path)
    except Exception:
        raise


def _rmtree_job_dir(job_dir: Path) -> None:
    """Elimina una carpeta de proyecto manejando archivos solo-lectura en Windows."""
    try:
        shutil.rmtree(job_dir, onexc=lambda f, p, _e: _handle_remove_readonly(f, p, None))
    except TypeError:
        shutil.rmtree(job_dir, onerror=_handle_remove_readonly)


def _delete_job_and_subjobs(job_id: str) -> list[str]:
    """Elimina una carpeta de job junto con todas sus sub-piezas (`__pNN_`) asociadas."""
    store = _project_store()
    sub_ids = store.get_subjobs_for_job(job_id)
    deleted: list[str] = []

    job_dir = _resolve_safe_job_dir(job_id)
    if job_dir.exists() and job_dir.is_dir():
        _rmtree_job_dir(job_dir)
        deleted.append(job_id)

    for sid in sub_ids:
        try:
            sub_dir = _resolve_safe_job_dir(sid)
            if sub_dir.exists() and sub_dir.is_dir():
                _rmtree_job_dir(sub_dir)
                deleted.append(sid)
        except Exception as e:
            logger.warning(f"No se pudo eliminar sub-job {sid} de {job_id}: {e}")

    store.remove_job_from_index(job_id)
    return deleted


# ------------------------------------------------------------------ #
# ENDPOINTS DE PROYECTOS (agrupación 1 pieza / lote N archivos / multi-pieza)
# ------------------------------------------------------------------ #

@app.get("/api/projects")
async def list_projects():
    """Lista todos los proyectos cargados, ordenados del más reciente al más antiguo."""
    projects = _project_store().list_projects()
    return JSONResponse({"projects": projects})


@app.post("/api/projects/init")
async def init_project(payload: Optional[dict] = Body(default=None)):
    """Crea un nuevo proyecto genérico (PRJ-XXX) antes de procesar 1 o N planos en tanda."""
    specs = (payload or {}).get("especificaciones", "") if isinstance(payload, dict) else ""
    proj = _project_store().init_project(especificaciones=specs)
    return JSONResponse({
        "project_id": proj["project_id"],
        "nombre": proj["nombre"],
        "created_at": proj["created_at"],
    })


@app.get("/api/projects/{project_id}")
async def get_project(project_id: str):
    """Retorna la información completa de un proyecto y (si es de 1 archivo) su job principal."""
    proj = _project_store().get_project(project_id)
    if not proj:
        raise HTTPException(404, f"Proyecto {project_id} no encontrado")

    if len(proj.get("job_ids", [])) == 1:
        try:
            proj["primary_job"] = _build_job_detail(proj["job_ids"][0])
        except HTTPException:
            proj["primary_job"] = None
    return JSONResponse(proj)


@app.delete("/api/projects/{project_id}")
async def delete_project(project_id: str):
    """Elimina un proyecto completo junto con todos sus jobs y sub-piezas en disco."""
    store = _project_store()
    proj = store.get_project(project_id)
    if not proj:
        raise HTTPException(404, f"Proyecto {project_id} no encontrado")

    deleted_jobs: list[str] = []
    for jid in list(proj.get("job_ids", [])):
        try:
            deleted_jobs.extend(_delete_job_and_subjobs(jid))
        except Exception as e:
            logger.warning(f"Error eliminando job {jid} del proyecto {project_id}: {e}")

    store.remove_project_record(project_id)
    logger.info(f"Proyecto eliminado: {project_id} ({len(deleted_jobs)} carpetas)")
    return JSONResponse({
        "eliminado": project_id,
        "jobs_eliminados": deleted_jobs,
    })


@app.post("/api/projects/bulk-delete")
async def bulk_delete_projects(payload: dict = Body(...)):
    """Elimina múltiples proyectos completos de una sola vez."""
    project_ids = payload.get("project_ids", [])
    if not isinstance(project_ids, list):
        raise HTTPException(400, "Se esperaba una lista 'project_ids'")

    store = _project_store()
    eliminados: list[str] = []
    errores: list[dict] = []
    for raw_pid in project_ids:
        pid = str(raw_pid)
        proj = store.get_project(pid)
        if not proj:
            errores.append({"project_id": pid, "error": "No encontrado"})
            continue
        try:
            for jid in list(proj.get("job_ids", [])):
                _delete_job_and_subjobs(jid)
            store.remove_project_record(pid)
            eliminados.append(pid)
        except Exception as e:
            errores.append({"project_id": pid, "error": str(e)})

    logger.info(f"Eliminación múltiple de proyectos: {len(eliminados)} eliminados")
    return JSONResponse({
        "eliminados": eliminados,
        "errores": errores,
        "total_eliminados": len(eliminados),
    })


@app.post("/api/projects/{project_id}/approve-all")
async def approve_all_project_jobs(project_id: str):
    """Aprueba y modela en 3D todos los planos pendientes de un proyecto."""
    proj = _project_store().get_project(project_id)
    if not proj:
        raise HTTPException(404, f"Proyecto {project_id} no encontrado")

    resultados = []
    for jid in proj.get("job_ids", []):
        resp = await approve_job(jid, parametros_editados=None)
        try:
            body = json.loads(resp.body.decode("utf-8"))
        except Exception:
            body = {"job_id": jid, "estado": "error"}
        resultados.append(body)

    aprobados = sum(1 for r in resultados if r.get("estado") == "aprobado")
    return JSONResponse({
        "project_id": project_id,
        "total": len(resultados),
        "aprobados": aprobados,
        "resultados": resultados,
    })


@app.get("/api/jobs")
async def list_jobs():
    """Lista todos los jobs principales disponibles ordenados del más reciente al más antiguo."""
    jobs = []
    if WORK_DIR.exists():
        sub_ids = set(_project_store().discover_subjob_map().keys())
        dirs = [
            d for d in WORK_DIR.iterdir()
            if d.is_dir()
            and d.name not in sub_ids
            and not d.name.startswith("_")
            and not (d / "cotizacion_masiva.json").exists()
        ]
        dirs.sort(key=lambda d: d.stat().st_mtime, reverse=True)
        for d in dirs:
            info = {"job_id": d.name, "updated_at": d.stat().st_mtime}
            sp = d / "model_spec.json"
            if sp.exists():
                try:
                    spec = json.loads(sp.read_text(encoding="utf-8"))
                    estr = spec.get("estrategia", {})
                    info["nombre"] = spec.get("nombre_pieza", d.name)
                    info["tipo"] = estr.get("familia_pieza") or spec.get("material", {}).get("tipo", "generico")
                except Exception:
                    info["nombre"] = d.name
            cad = d / "cad" / "ejecucion_cad.json"
            info["modelado"] = cad.exists()
            jobs.append(info)
    return JSONResponse({"jobs": jobs})


@app.delete("/api/jobs/{job_id}")
async def delete_job(job_id: str):
    """Elimina un job del disco (y sus sub-piezas si es conjunto) para que deje de aparecer."""
    job_dir = _resolve_safe_job_dir(job_id)
    if not job_dir.exists() or not job_dir.is_dir():
        raise HTTPException(404, f"Job {job_id} no encontrado")
    try:
        _delete_job_and_subjobs(job_id)
    except Exception as e:
        raise HTTPException(500, f"No se pudo eliminar {job_id}: {e}")
    logger.info(f"Job eliminado: {job_id}")
    return JSONResponse({"eliminado": job_id})


@app.post("/api/jobs/bulk-delete")
async def bulk_delete_jobs(payload: dict = Body(...)):
    """Elimina múltiples jobs previos de una sola vez."""
    job_ids = payload.get("job_ids", [])
    if not isinstance(job_ids, list):
        raise HTTPException(400, "Se esperaba una lista 'job_ids'")

    eliminados = []
    errores = []
    for raw_id in job_ids:
        jid = str(raw_id)
        try:
            job_dir = _resolve_safe_job_dir(jid)
            if not job_dir.exists() or not job_dir.is_dir():
                errores.append({"job_id": jid, "error": "No encontrado"})
                continue
            _delete_job_and_subjobs(jid)
            eliminados.append(jid)
        except HTTPException as he:
            errores.append({"job_id": jid, "error": he.detail})
        except Exception as e:
            errores.append({"job_id": jid, "error": str(e)})

    logger.info(f"Eliminación múltiple: {len(eliminados)} jobs eliminados")
    return JSONResponse({
        "eliminados": eliminados,
        "errores": errores,
        "total_eliminados": len(eliminados),
    })


@app.post("/api/process-new-files")
async def process_new_files():
    """
    Busca archivos nuevos en la raíz del workspace (DXF, PDF, JPEG, PNG)
    y los procesa.
    """
    extensiones = {".dxf", ".pdf", ".png", ".jpg", ".jpeg"}
    archivos_nuevos = [
        f for f in BASE_DIR.iterdir()
        if f.is_file() and f.suffix.lower() in extensiones
    ]

    if not archivos_nuevos:
        return JSONResponse({"mensaje": "No hay archivos nuevos en la raíz", "procesados": []})

    import sys
    sys.path.insert(0, str(BASE_DIR))
    from src.agents.orquestador_agent import OrquestadorAgent
    orq = OrquestadorAgent(work_base=str(WORK_DIR))

    procesados = []
    for f in archivos_nuevos:
        job_id = f.stem.replace(" ", "_").lower() + "_" + uuid.uuid4().hex[:4]
        job_dir = WORK_DIR / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        inputs_dir = job_dir / "inputs"
        inputs_dir.mkdir(exist_ok=True)
        dest = inputs_dir / f.name
        shutil.copy2(str(f), str(dest))

        try:
            orq.process_file(str(dest), job_id=job_id)
            procesados.append({"archivo": f.name, "job_id": job_id, "estado": "ok"})
        except Exception as e:
            procesados.append({"archivo": f.name, "job_id": job_id, "estado": "error", "error": str(e)})

    return JSONResponse({"procesados": procesados})

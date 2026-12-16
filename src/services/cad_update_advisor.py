"""
Detector de actualizaciones CAD (SolidCraft), descarga 1-clic y Asesor IA de Release Notes.
"""
from __future__ import annotations

import ast
import difflib
import hashlib
import json
import logging
import os
import py_compile
import re
import shutil
import ssl
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field

from ..ai import run_with_model_fallback
from ..ai.local_ollama import local_ollama
from ..compiler.solidcraft_catalog import (
    CORE_VALID_COMMANDS_FALLBACK,
    DOMAIN_COMMAND_REFERENCE,
    SEMANTIC_COMPILER_CORE_COMMANDS,
    SOLIDCRAFT_CLI_PATH,
    get_installed_solidcraft_version,
    get_raw_cli_commands_snapshot,
    refresh_solidcraft_catalog,
)
from ..config import hidden_subprocess_kwargs, settings
from ..version import get_tested_solidcraft_version

logger = logging.getLogger("coticraft.cad_updates")

STATE_FILENAME = ".cad_versions_state.json"
CACHE_TTL_SECONDS = 1800.0  # 30 minutos

CAD_APPS_META: Dict[str, Dict[str, Any]] = {
    "solidcraft": {
        "display_name": "SolidCraft",
        "repo": "tangency-labs/solidcraft",
        "asset_patterns": [
            r"^solidcraft-.*windows-x64\.msi$",
            r"^solidcraft-windows-x64\.msi$",
            r"^SolidCraft-.*windows-x64\.exe$",
        ],
    },
}

_GRAVITY_ACTIVE_COMMANDS: frozenset[str] = SEMANTIC_COMPILER_CORE_COMMANDS


class CadAppVersionStatus(BaseModel):
    app_id: str
    display_name: str
    installed: bool = False
    installed_version: Optional[str] = None
    latest_version: Optional[str] = None
    update_available: bool = False
    recently_updated: bool = False
    last_audited_version: Optional[str] = None
    release_url: Optional[str] = None
    release_published_at: Optional[str] = None
    release_notes: str = ""
    installer_asset_name: Optional[str] = None
    installer_download_url: Optional[str] = None
    installer_size: Optional[int] = None
    cli_path: str = ""
    check_error: Optional[str] = None
    is_portable: bool = False
    certified_solidcraft_version: str = ""


class CadCommandDiff(BaseModel):
    previous_version: Optional[str] = None
    current_version: Optional[str] = None
    added_commands: List[str] = Field(default_factory=list)
    removed_commands: List[str] = Field(default_factory=list)
    newly_enabled_commands: List[str] = Field(default_factory=list)
    newly_disabled_commands: List[str] = Field(default_factory=list)
    signature_changes: List[str] = Field(default_factory=list)
    gravity_used_impacted: List[str] = Field(default_factory=list)


class CadUpdateImpactReport(BaseModel):
    app_id: str = ""
    from_version: str = ""
    to_version: str = ""
    recomendacion: Literal[
        "NO_REQUIERE_CAMBIOS",
        "MEJORA_OPCIONAL",
        "ACTUALIZACION_RECOMENDADA",
        "CAMBIO_URGENTE_BREAKING",
    ] = "NO_REQUIERE_CAMBIOS"
    resumen_ejecutivo: str = ""
    cambios_ruptura: List[str] = Field(default_factory=list)
    nuevas_capacidades_aprovechables: List[str] = Field(default_factory=list)
    archivos_gravity_afectados: List[str] = Field(default_factory=list)
    acciones_sugeridas: List[str] = Field(default_factory=list)
    prompt_para_ia: str = ""
    motor_ia_usado: str = ""
    analizado_en: str = ""
    command_diff: Optional[CadCommandDiff] = None


_DEFAULT_APP_INTEGRATION_FILES: Dict[str, List[str]] = {
    "solidcraft": [
        "src/compiler/semantic_cad_compiler.py",
        "src/agents/cad_pipeline_v4.py",
        "src/agents/orquestador_agent.py",
        "src/compiler/solidcraft_mcp_client.py",
        "src/compiler/solidcraft_catalog.py",
        "src/compiler/solidcraft_client.py",
    ],
}


def _parse_semver(version: Optional[str]) -> Optional[tuple[int, ...]]:
    if not version:
        return None
    clean = str(version).strip().lstrip("vV")
    m = re.match(r"^(\d+)\.(\d+)\.(\d+)", clean)
    if not m:
        return None
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)))


def _effective_installed_version(
    app_id: str,
    cli_ver: Optional[str],
    app_st: Optional[Dict[str, Any]],
    cached_gh: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    """Usa siempre la versión real del CLI si el paquete oficial es instalador (.msi); solo usa marcador portable si el paquete activo es .exe."""
    gh = cached_gh if cached_gh is not None else ((app_st or {}).get("github_cache") or {})
    asset_name = str((gh or {}).get("installer_asset_name") or "").lower()
    if app_id == "solidcraft" and asset_name and not asset_name.endswith(".exe"):
        return cli_ver
    if app_id == "solidcraft" and not asset_name and cli_ver:
        return cli_ver
    portable_ver = str((app_st or {}).get("portable_updated_version") or "").strip() or None
    if not portable_ver:
        return cli_ver
    port_sem = _parse_semver(portable_ver)
    cli_sem = _parse_semver(cli_ver)
    if port_sem is not None and (cli_sem is None or port_sem > cli_sem):
        return portable_ver
    return cli_ver


def _is_portable_app(
    app_id: str,
    app_st: Optional[Dict[str, Any]],
    cached_gh: Optional[Dict[str, Any]] = None,
) -> bool:
    if app_id != "solidcraft":
        return False
    asset_name = str((cached_gh or {}).get("installer_asset_name") or "").lower()
    if asset_name:
        return asset_name.endswith(".exe")
    return bool((app_st or {}).get("portable_updated_version") and not SOLIDCRAFT_CLI_PATH.exists())


def _select_windows_installer(assets: List[Dict[str, Any]], app_id: str) -> tuple[Optional[str], Optional[str]]:
    patterns = CAD_APPS_META.get(app_id, {}).get("asset_patterns") or []
    for pat in patterns:
        rx = re.compile(pat, re.IGNORECASE)
        for asset in assets or []:
            if not isinstance(asset, dict):
                continue
            name = str(asset.get("name") or "")
            url = str(asset.get("browser_download_url") or "")
            if rx.match(name) and url:
                return name, url
    return None, None


def _build_ssl_context() -> ssl.SSLContext:
    try:
        import truststore

        return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    except Exception:
        return ssl.create_default_context()


def _http_get_json(url: str, timeout: float = 15.0) -> Any:
    headers = {
        "User-Agent": "CotiCraft",
        "Accept": "application/vnd.github+json",
    }
    gh_tok = os.getenv("GITHUB_TOKEN", "").strip()
    if gh_tok:
        headers["Authorization"] = f"Bearer {gh_tok}"

    try:
        req = urllib.request.Request(url, headers=headers, method="GET")
        ctx = _build_ssl_context()
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception as urllib_exc:
        # Fallback seguro vía curl.exe nativo de Windows si falla el truststore/urllib
        curl_cmd = ["curl.exe", "-fsSL", "--max-time", str(int(max(5, timeout)))]
        for k, v in headers.items():
            curl_cmd.extend(["-H", f"{k}: {v}"])
        curl_cmd.append(url)
        try:
            proc = subprocess.run(
                curl_cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=timeout + 3,
                **hidden_subprocess_kwargs(),
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return json.loads(proc.stdout)
        except Exception:
            pass
        raise RuntimeError(f"Error consultando {url}: {urllib_exc}") from urllib_exc


def _finalize_downloaded_installer(tmp_dest: Path, dest: Path) -> Path:
    """Mueve el archivo .part al destino final o usa un nombre alterno si dest está bloqueado."""
    try:
        os.replace(tmp_dest, dest)
        return dest
    except PermissionError:
        alt_dest = dest.with_name(f"{dest.stem}_{int(time.time())}{dest.suffix}")
        try:
            os.replace(tmp_dest, alt_dest)
            return alt_dest
        except Exception:
            tmp_dest.unlink(missing_ok=True)
            raise


def _http_download_file(url: str, dest: Path, timeout: float = 180.0) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "CotiCraft"}
    tmp_dest = dest.with_name(f"{dest.stem}.{os.getpid()}.{int(time.time() * 1000)}.part")
    try:
        req = urllib.request.Request(url, headers=headers, method="GET")
        ctx = _build_ssl_context()
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
            with tmp_dest.open("wb") as fh:
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    fh.write(chunk)
        if tmp_dest.exists() and tmp_dest.stat().st_size > 0:
            return _finalize_downloaded_installer(tmp_dest, dest)
    except Exception:
        tmp_dest.unlink(missing_ok=True)

    proc = subprocess.run(
        ["curl.exe", "-fsSL", "--max-time", str(int(max(20, timeout))), "-o", str(tmp_dest), url],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=timeout + 5,
        **hidden_subprocess_kwargs(),
    )
    if proc.returncode != 0 or not tmp_dest.exists() or tmp_dest.stat().st_size <= 0:
        tmp_dest.unlink(missing_ok=True)
        raise RuntimeError(f"No se pudo descargar el instalador desde {url}: {proc.stderr[:240]}")
    return _finalize_downloaded_installer(tmp_dest, dest)


def _state_path(work_dir: Path) -> Path:
    return Path(work_dir) / STATE_FILENAME


def _load_state(work_dir: Path) -> Dict[str, Any]:
    p = _state_path(work_dir)
    if p.exists():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data.setdefault("apps", {})
                return data
        except Exception:
            pass
    return {"apps": {}}


def _save_state(work_dir: Path, state: Dict[str, Any]) -> None:
    p = _state_path(work_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


def _local_cli_info(app_id: str, force: bool = False) -> tuple[bool, Optional[str], str]:
    if app_id == "solidcraft":
        cli_p = Path(os.environ.get("SOLIDCRAFT_CLI_PATH", str(SOLIDCRAFT_CLI_PATH)))
        return cli_p.exists(), get_installed_solidcraft_version(force=force), str(cli_p)
    raise ValueError(f"Aplicación CAD desconocida: {app_id}")

def compute_solidcraft_command_diff(
    prev_snapshot: Optional[Dict[str, Dict[str, Any]]],
    cur_snapshot: Optional[Dict[str, Dict[str, Any]]],
    prev_version: Optional[str] = None,
    cur_version: Optional[str] = None,
    active_commands: Optional[frozenset[str]] = None,
) -> CadCommandDiff:
    """Compara el catálogo CLI anterior vs actual y detecta impactos en comandos usados por CotiCraft."""
    prev = prev_snapshot or {}
    cur = cur_snapshot or {}
    if not prev and not cur:
        return CadCommandDiff(previous_version=prev_version, current_version=cur_version)

    prev_ids = set(prev.keys())
    cur_ids = set(cur.keys())

    added = sorted(cur_ids - prev_ids) if prev else []
    removed = sorted(prev_ids - cur_ids) if prev else []

    newly_enabled: List[str] = []
    newly_disabled: List[str] = []
    sig_changes: List[str] = []

    for cid in sorted(prev_ids & cur_ids):
        p_entry = prev.get(cid) or {}
        c_entry = cur.get(cid) or {}
        p_en = bool(p_entry.get("enabled", True))
        c_en = bool(c_entry.get("enabled", True))
        if not p_en and c_en:
            newly_enabled.append(cid)
        elif p_en and not c_en:
            newly_disabled.append(cid)

        p_par = str(p_entry.get("params") or "").strip()
        c_par = str(c_entry.get("params") or "").strip()
        if p_par != c_par and c_en:
            sig_changes.append(cid)

    ref_active = active_commands if active_commands is not None else _GRAVITY_ACTIVE_COMMANDS
    impacted_set = (set(removed) | set(newly_disabled) | set(sig_changes)) & ref_active
    return CadCommandDiff(
        previous_version=prev_version,
        current_version=cur_version,
        added_commands=added[:80],
        removed_commands=removed[:80],
        newly_enabled_commands=newly_enabled[:80],
        newly_disabled_commands=newly_disabled[:80],
        signature_changes=sig_changes[:80],
        gravity_used_impacted=sorted(impacted_set),
    )


def check_cad_updates(
    work_dir: Path,
    force: bool = False,
    cache_ttl_s: float = CACHE_TTL_SECONDS,
) -> Dict[str, Any]:
    """
    Comprueba versión local instalada vs último release oficial en GitHub para SolidCraft.
    Mantiene línea base en `work/.cad_versions_state.json` y detecta actualizaciones recientes.
    """
    work_dir = Path(work_dir)
    state = _load_state(work_dir)
    apps_state: Dict[str, Any] = state.setdefault("apps", {})
    now_epoch = time.time()
    now_iso = datetime.now(timezone.utc).isoformat()

    out_apps: Dict[str, Dict[str, Any]] = {}
    last_reports: Dict[str, Any] = {}
    any_update = False
    any_recent = False

    if force:
        try:
            get_installed_solidcraft_version(force=True)
        except Exception:
            pass

    for app_id, meta in CAD_APPS_META.items():
        installed, cli_ver, cli_path_str = _local_cli_info(app_id)
        app_st = dict(apps_state.get(app_id) or {})

        # Consulta GitHub Releases respetando TTL de caché (refresca si cambió preferencia .exe -> .msi en SolidCraft)
        cached_gh = app_st.get("github_cache") or {}
        cached_ts = float(app_st.get("github_checked_ts") or 0.0)
        stale_portable_cache = bool(
            app_id == "solidcraft"
            and str(cached_gh.get("installer_asset_name") or "").lower().endswith(".exe")
        )
        check_err: Optional[str] = None
        if force or not cached_gh or stale_portable_cache or (now_epoch - cached_ts) >= cache_ttl_s:
            url = f"https://api.github.com/repos/{meta['repo']}/releases/latest"
            try:
                rel = _http_get_json(url, timeout=15.0)
                if isinstance(rel, dict) and rel.get("tag_name"):
                    assets = rel.get("assets") or []
                    a_name, a_url = _select_windows_installer(assets, app_id)
                    a_size = next(
                        (int(a.get("size") or 0) for a in assets if isinstance(a, dict) and a.get("name") == a_name),
                        None,
                    )
                    cached_gh = {
                        "tag_name": str(rel.get("tag_name") or ""),
                        "latest_version": str(rel.get("tag_name") or "").lstrip("vV"),
                        "html_url": str(rel.get("html_url") or ""),
                        "published_at": str(rel.get("published_at") or ""),
                        "body": str(rel.get("body") or ""),
                        "installer_asset_name": a_name,
                        "installer_download_url": a_url,
                        "installer_size": a_size if (a_size and a_size > 0) else None,
                    }
                    app_st["github_cache"] = cached_gh
                    app_st["github_checked_ts"] = now_epoch
                else:
                    check_err = "Respuesta inesperada de GitHub Releases"
            except Exception as exc:
                check_err = str(exc)[:220]

        inst_ver = _effective_installed_version(app_id, cli_ver, app_st, cached_gh)
        is_port = _is_portable_app(app_id, app_st, cached_gh)
        if app_id == "solidcraft" and not is_port and app_st.get("portable_updated_version"):
            app_st.pop("portable_updated_version", None)
            app_st.pop("launched_portable_version", None)
            aud_prev_sem = _parse_semver(app_st.get("last_audited_version"))
            cli_cur_sem = _parse_semver(inst_ver)
            if aud_prev_sem and cli_cur_sem and aud_prev_sem > cli_cur_sem:
                app_st["last_audited_version"] = inst_ver

        # Bootstrap de línea base para que la primera actualización futura tenga punto de comparación real
        if installed and inst_ver and not app_st.get("last_audited_version"):
            app_st["last_audited_version"] = inst_ver
            if app_id == "solidcraft" and not app_st.get("command_catalog_snapshot"):
                snap = get_raw_cli_commands_snapshot()
                if snap:
                    app_st["command_catalog_snapshot"] = snap

        last_audited = app_st.get("last_audited_version")
        inst_sem = _parse_semver(inst_ver)
        aud_sem = _parse_semver(last_audited)
        recently_updated = bool(
            installed and inst_ver and last_audited and (
                (inst_sem and aud_sem and inst_sem != aud_sem) or (inst_ver != last_audited)
            )
        )

        latest_ver = cached_gh.get("latest_version")
        latest_sem = _parse_semver(latest_ver)
        update_available = bool(installed and inst_sem and latest_sem and latest_sem > inst_sem)

        if update_available:
            any_update = True
        if recently_updated:
            any_recent = True

        status_obj = CadAppVersionStatus(
            app_id=app_id,
            display_name=meta["display_name"],
            installed=installed,
            installed_version=inst_ver,
            latest_version=latest_ver,
            update_available=update_available,
            recently_updated=recently_updated,
            last_audited_version=last_audited,
            release_url=cached_gh.get("html_url"),
            release_published_at=cached_gh.get("published_at"),
            release_notes=str(cached_gh.get("body") or "")[:6000],
            installer_asset_name=cached_gh.get("installer_asset_name"),
            installer_download_url=cached_gh.get("installer_download_url"),
            installer_size=cached_gh.get("installer_size"),
            cli_path=cli_path_str,
            check_error=check_err,
            is_portable=_is_portable_app(app_id, app_st, cached_gh),
            certified_solidcraft_version=get_tested_solidcraft_version() if app_id == "solidcraft" else "",
        )
        out_apps[app_id] = status_obj.model_dump()
        if app_st.get("last_report"):
            last_reports[app_id] = app_st["last_report"]
        elif app_st.get("last_preview_report"):
            last_reports[app_id] = app_st["last_preview_report"]

        app_st["last_installed_version"] = inst_ver
        apps_state[app_id] = app_st

    state["checked_at"] = now_iso
    _save_state(work_dir, state)
    return {
        "checked_at": now_iso,
        "apps": out_apps,
        "any_update_available": any_update,
        "any_recently_updated": any_recent,
        "last_reports": last_reports,
    }


def get_cached_updates_summary(work_dir: Path) -> Dict[str, Any]:
    """Resumen rápido desde disco/versión local sin hacer llamadas HTTP (para `/api/health`)."""
    work_dir = Path(work_dir)
    state = _load_state(work_dir)
    apps_state = state.get("apps") or {}
    summary_apps: Dict[str, Any] = {}
    any_update = False
    any_recent = False

    for app_id, meta in CAD_APPS_META.items():
        installed, cli_ver, _ = _local_cli_info(app_id)
        app_st = apps_state.get(app_id) or {}
        cached_gh = app_st.get("github_cache") or {}
        inst_ver = _effective_installed_version(app_id, cli_ver, app_st, cached_gh)
        latest_ver = cached_gh.get("latest_version")
        last_audited = app_st.get("last_audited_version")

        inst_sem = _parse_semver(inst_ver)
        latest_sem = _parse_semver(latest_ver)
        aud_sem = _parse_semver(last_audited)

        update_available = bool(installed and inst_sem and latest_sem and latest_sem > inst_sem)
        recently_updated = bool(
            installed and inst_ver and last_audited and (
                (inst_sem and aud_sem and inst_sem != aud_sem) or (inst_ver != last_audited)
            )
        )
        any_update = any_update or update_available
        any_recent = any_recent or recently_updated
        summary_apps[app_id] = {
            "display_name": meta["display_name"],
            "installed": installed,
            "installed_version": inst_ver,
            "latest_version": latest_ver,
            "update_available": update_available,
            "recently_updated": recently_updated,
            "is_portable": _is_portable_app(app_id, app_st, cached_gh),
        }

    return {
        "checked_at": state.get("checked_at"),
        "apps": summary_apps,
        "any_update_available": any_update,
        "any_recently_updated": any_recent,
    }


def trigger_cad_installer_update(app_id: str, work_dir: Path) -> Dict[str, Any]:
    """Descarga el instalador oficial de Windows desde GitHub Releases y lo lanza en segundo plano."""
    if app_id not in CAD_APPS_META:
        raise ValueError(f"Aplicación CAD desconocida: {app_id}")

    status_bundle = check_cad_updates(work_dir, force=True)
    app_info = status_bundle["apps"][app_id]
    dl_url = str(app_info.get("installer_download_url") or "")
    asset_name = str(app_info.get("installer_asset_name") or f"{app_id}_update.exe")
    if not dl_url:
        raise RuntimeError(f"No se encontró instalador Windows en el último release de {app_id}.")
    if not (dl_url.startswith("https://github.com/") or dl_url.startswith("https://objects.githubusercontent.com/")):
        raise RuntimeError(f"URL de descarga no permitida: {dl_url}")

    dest = Path(work_dir) / ".cad_installers" / asset_name
    exp_size = int(app_info.get("installer_size") or 0)
    if not (exp_size > 0 and dest.exists() and dest.stat().st_size == exp_size):
        downloaded = _http_download_file(dl_url, dest)
        if isinstance(downloaded, Path):
            dest = downloaded

    install_mode = "standard"
    if (
        os.name == "nt"
        and dest.suffix.lower() == ".msi"
        and getattr(os.startfile, "__module__", "") in ("nt", "posix", "os")
    ):
        launched_passive = False
        try:
            import ctypes

            rc = ctypes.windll.shell32.ShellExecuteW(
                None,
                "runas",
                "msiexec.exe",
                f'/i "{dest}" /passive /norestart',
                None,
                1,
            )
            launched_passive = int(rc) > 32
        except Exception:
            launched_passive = False
        if launched_passive:
            install_mode = "msi_passive"
        else:
            os.startfile(str(dest))  # type: ignore[attr-defined]
    elif hasattr(os, "startfile"):
        os.startfile(str(dest))  # type: ignore[attr-defined]
    elif dest.suffix.lower() == ".msi":
        subprocess.Popen(["msiexec", "/i", str(dest), "/passive", "/norestart"])
    else:
        subprocess.Popen([str(dest)])

    is_portable = (app_id == "solidcraft" and dest.suffix.lower() == ".exe")
    if is_portable:
        st = _load_state(work_dir)
        app_st = dict((st.get("apps") or {}).get(app_id) or {})
        app_st["launched_portable_version"] = app_info.get("latest_version")
        app_st["portable_asset_path"] = str(dest)
        st.setdefault("apps", {})[app_id] = app_st
        _save_state(work_dir, st)

    return {
        "status": "installer_launched",
        "app_id": app_id,
        "target_version": app_info.get("latest_version"),
        "installer_path": str(dest),
        "release_url": app_info.get("release_url"),
        "is_portable": is_portable,
        "install_mode": install_mode,
    }


def _strip_download_boilerplate(body: str) -> str:
    """Elimina bloques extensos de enlaces de descarga (<details>...</details>) para conservar cambios técnicos."""
    cleaned = re.sub(r"<details>.*?</details>", "", body or "", flags=re.IGNORECASE | re.DOTALL)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned or (body or "").strip()


def _fetch_combined_release_notes(repo: str, from_ver: Optional[str], to_ver: Optional[str]) -> str:
    """Descarga y concatena cronológicamente todas las notas entre `from_ver` (exclusivo) y `to_ver` (inclusivo)."""
    url = f"https://api.github.com/repos/{repo}/releases?per_page=25"
    try:
        rels = _http_get_json(url, timeout=15.0)
        if not isinstance(rels, list):
            return ""
    except Exception:
        return ""

    from_sem = _parse_semver(from_ver)
    to_sem = _parse_semver(to_ver)
    matched: List[tuple[tuple[int, ...], str]] = []
    for rel in rels:
        if not isinstance(rel, dict):
            continue
        tag = str(rel.get("tag_name") or "").lstrip("vV")
        r_sem = _parse_semver(tag)
        body = _strip_download_boilerplate(str(rel.get("body") or ""))
        if not body:
            continue
        if from_sem and to_sem and r_sem and to_sem > from_sem:
            if from_sem < r_sem <= to_sem:
                matched.append((r_sem, f"## {rel.get('tag_name')} ({rel.get('published_at', '')})\n{body}"))
        elif to_sem and r_sem and r_sem == to_sem:
            matched.append((r_sem, f"## {rel.get('tag_name')} ({rel.get('published_at', '')})\n{body}"))
            break

    matched.sort(key=lambda it: it[0])
    chunks = [txt for _, txt in matched]

    if not chunks and rels:
        r0 = rels[0]
        body0 = _strip_download_boilerplate(str(r0.get("body") or ""))
        chunks.append(f"## {r0.get('tag_name', '')}\n{body0}")

    combined = "\n\n".join(chunks)
    return combined[:18000]


def _internal_drawing_audit_instructions(scope_label: str) -> List[str]:
    """Instrucciones comunes de inspección previa de comandos y parámetros de dibujo internos."""
    return [
        f"INSTRUCCIONES DE EJECUCIÓN ({scope_label} — REVISIÓN PREVIA OBLIGATORIA):",
        "1. ANÁLISIS INTERNO DEL ESTADO ACTUAL (ANTES DE EDITAR): inspecciona los comandos de dibujo, especificaciones semánticas, parámetros internos, unidades, auto-flip y reglas de compilación que usa CotiCraft actualmente (`src/compiler/semantic_cad_compiler.py`, `src/agents/cad_pipeline_v4.py`, `src/agents/orquestador_agent.py`, `src/compiler/solidcraft_catalog.py`, `src/compiler/solidcraft_mcp_client.py`).",
        "2. VERIFICACIÓN CONTRA EL BINARIO/CLI Y NOTAS DE VERSIÓN: consulta los esquemas, herramientas MCP, flags y firmas reales del binario CAD instalado; contrasta parámetro por parámetro contra las especificaciones de la nueva versión (nombres, parámetros obligatorios/opcionales, rangos, valores por defecto y capacidades recién habilitadas) ANTES de decidir qué modificar.",
        "3. ACTUALIZACIÓN DE PARÁMETROS DE DIBUJO E INTEGRACIÓN: aplica únicamente los cambios justificados para alinear los parámetros de dibujo internos, catálogos, calibraciones `sheet.*` / `solid.*` y el compilador determinista v4 con la nueva versión, preservando compatibilidad hacia atrás.",
        "4. VALIDACIÓN: añade o actualiza unit tests sobre los comandos/parámetros ajustados y ejecuta `pytest -q` confirmando 0 fallos antes de terminar.",
    ]


def _build_coding_ai_prompt(
    report: CadUpdateImpactReport,
    display_name: str,
    cmd_diff: Optional[CadCommandDiff],
    release_url: Optional[str],
    notes: str,
) -> str:
    """Construye un prompt listo para copiar hacia una IA experta para investigar y adaptar CotiCraft."""
    app_id = report.app_id or "solidcraft"
    default_files = _DEFAULT_APP_INTEGRATION_FILES.get(app_id, _DEFAULT_APP_INTEGRATION_FILES["solidcraft"])
    target_files = sorted(set((report.archivos_gravity_afectados or []) + default_files))
    lines = [
        "Eres un ingeniero experto en CAD paramétrico y arquitectura Python manteniendo el repositorio `CotiCraft`.",
        f"Se acaba de actualizar/auditar **{display_name}** (`{app_id}`) de la versión `{report.from_version or '?'}` a `{report.to_version or '?'}` (Nivel detectado: `{report.recomendacion}`).",
        "",
        "OBJETIVO:",
        f"Realiza primero un análisis interno completo del estado actual de los comandos y parámetros de dibujo en CotiCraft para **{display_name}**, compáralo con las notas de versión y el binario/CLI real v{report.to_version or '?'}, y luego actualiza en CotiCraft los parámetros de dibujo internos, compiladores o prompts que correspondan acorde a las nuevas especificaciones.",
        "",
        f"RESUMEN DEL AUDITOR INICIAL ({report.motor_ia_usado or 'auto'}):",
        report.resumen_ejecutivo or "Evaluar compatibilidad y mejoras de la nueva versión.",
    ]
    if report.cambios_ruptura:
        lines.append("")
        lines.append("RIESGOS DE RUPTURA / CAMBIOS CRÍTICOS DETECTADOS:")
        lines.extend(f"- {item}" for item in report.cambios_ruptura)
    if report.nuevas_capacidades_aprovechables:
        lines.append("")
        lines.append("NUEVAS CAPACIDADES APROVECHABLES:")
        lines.extend(f"- {item}" for item in report.nuevas_capacidades_aprovechables)
    if cmd_diff:
        lines.append("")
        lines.append(
            "DIFF DE COMANDOS CLI ENCONTRADO: "
            f"+{len(cmd_diff.added_commands)} añadidos ({', '.join(cmd_diff.added_commands[:6]) or 'ninguno'}), "
            f"{len(cmd_diff.newly_enabled_commands)} habilitados ({', '.join(cmd_diff.newly_enabled_commands[:6]) or 'ninguno'}), "
            f"-{len(cmd_diff.removed_commands)} removidos ({', '.join(cmd_diff.removed_commands[:6]) or 'ninguno'}), "
            f"impacto directo CotiCraft: {', '.join(cmd_diff.gravity_used_impacted[:6]) or 'ninguno'}."
        )
    if report.acciones_sugeridas:
        lines.append("")
        lines.append("PISTAS INICIALES DE ACCIÓN:")
        lines.extend(f"- {item}" for item in report.acciones_sugeridas)
    lines.extend(
        [
            "",
            "ARCHIVOS PRIORITARIOS A INSPECCIONAR EN COTICRAFT:",
            *[f"- `{f}`" for f in target_files],
        ]
    )
    if release_url:
        lines.append(f"\nFUENTE OFICIAL DE RELEASE NOTES: {release_url}")
    excerpt = (notes or "").strip()[:2200]
    if excerpt:
        lines.extend(["", "EXTRACTO DE NOTAS DE VERSIÓN:", excerpt])
    lines.extend(["", *_internal_drawing_audit_instructions(display_name)])
    return "\n".join(lines).strip()


def _deterministic_update_report(
    app_id: str,
    from_ver: str,
    to_ver: str,
    notes: str,
    cmd_diff: Optional[CadCommandDiff],
    release_url: Optional[str] = None,
) -> CadUpdateImpactReport:
    low = (notes or "").lower()
    breaking: List[str] = []
    opps: List[str] = []
    affected_files: List[str] = []
    actions: List[str] = []

    if cmd_diff and cmd_diff.gravity_used_impacted:
        breaking.append(
            f"Comandos usados por CotiCraft cambiaron o fueron removidos: {', '.join(cmd_diff.gravity_used_impacted)}"
        )
        affected_files.extend(["src/compiler/solidcraft_catalog.py", "src/compiler/ir_compiler.py"])
    if cmd_diff and (cmd_diff.added_commands or cmd_diff.newly_enabled_commands):
        cand = (cmd_diff.newly_enabled_commands + cmd_diff.added_commands)[:8]
        opps.append(f"Nuevos comandos habilitados en CLI: {', '.join(cand)}")
        affected_files.append("src/compiler/solidcraft_catalog.py")

    if any(tok in low for tok in ("breaking", "removed command", "renamed", "deprecated")):
        breaking.append("Las notas de versión mencionan cambios potencialmente incompatibles o comandos renombrados/eliminados.")
    if any(tok in low for tok in ("mcp", "headless", "batch", "control socket")):
        opps.append("Mejoras reportadas en MCP headless o socket de control.")
        affected_files.append("src/compiler/solidcraft_mcp_client.py")
    if any(tok in low for tok in ("sheet", "flange", "bend", "unfold", "drawing")):
        opps.append("Mejoras en chapa metálica o dibujo técnico que podrían ampliar cobertura de IR o reducir fallbacks.")
        affected_files.append("src/agents/modelador_agent.py")

    if breaking and cmd_diff and cmd_diff.gravity_used_impacted:
        rec: Literal["NO_REQUIERE_CAMBIOS", "MEJORA_OPCIONAL", "ACTUALIZACION_RECOMENDADA", "CAMBIO_URGENTE_BREAKING"] = "CAMBIO_URGENTE_BREAKING"
    elif breaking:
        rec = "ACTUALIZACION_RECOMENDADA"
    elif opps:
        rec = "MEJORA_OPCIONAL"
    else:
        rec = "NO_REQUIERE_CAMBIOS"

    if not actions:
        actions.append("Ejecutar la suite `pytest -q` para verificar compilación real contra el binario actualizado.")
    if rec == "CAMBIO_URGENTE_BREAKING":
        actions.append("Revisar los comandos impactados en `solidcraft_catalog.py` e `ir_compiler.py`.")

    resumen = (
        f"Análisis determinista {app_id} {from_ver or '?'} → {to_ver or '?'}: "
        f"{len(breaking)} riesgo(s) de ruptura, {len(opps)} oportunidad(es) detectada(s)."
    )
    rep = CadUpdateImpactReport(
        app_id=app_id,
        from_version=from_ver,
        to_version=to_ver,
        recomendacion=rec,
        resumen_ejecutivo=resumen,
        cambios_ruptura=breaking,
        nuevas_capacidades_aprovechables=opps,
        archivos_gravity_afectados=sorted(set(affected_files)),
        acciones_sugeridas=actions,
        motor_ia_usado="determinista:diff_cli",
        analizado_en=datetime.now(timezone.utc).isoformat(),
        command_diff=cmd_diff,
    )
    rep.prompt_para_ia = _build_coding_ai_prompt(
        rep,
        CAD_APPS_META.get(app_id, {}).get("display_name", app_id),
        cmd_diff,
        release_url,
        notes,
    )
    return rep


def _invoke_with_preferred_maintainers(
    callback: Any,
    task_type: str = "light",
    estimated_tokens: int = 4500,
    thinking_override: Optional[str] = None,
) -> tuple[Any, str]:
    """Ejecuta `callback(provider)` priorizando SenseNova 6.9 (gratis) -> MiMo Pro -> DeepSeek V4 Pro -> MiniMax M4."""
    if getattr(run_with_model_fallback, "__module__", "") == "src.ai":
        from ..ai import _build_provider
        from ..ai.provider_registry import provider_registry

        for candidate_id, def_think in (
            ("sensenova:sensenova-6.9-flash", None),
            ("xiaomi_mimo:mimo-v2.6-pro", thinking_override or "high"),
            ("deepseek_api_2:deepseek-v4-pro", thinking_override or "high"),
            ("minimax:MiniMax-M4", thinking_override or "high"),
        ):
            cfg = provider_registry.resolve_model_config(candidate_id)
            if not cfg or not (cfg.get("api_key") or "").strip():
                continue
            try:
                prov = _build_provider(
                    str(cfg.get("driver") or cfg.get("preset") or candidate_id.split(":", 1)[0]),
                    str(cfg.get("model") or candidate_id.split(":", 1)[1]),
                    str(cfg.get("base_url") or ""),
                    str(cfg.get("api_key") or ""),
                    tracking_id=candidate_id,
                )
                return callback(prov, def_think), candidate_id
            except Exception as exc:
                logger.warning(f"Mantenimiento IA {candidate_id} falló ({exc}); rotando al siguiente...")

    used_id = [""]

    def _wrapped(prov: Any) -> Any:
        used_id[0] = getattr(prov, "tracking_id", "") or settings.active_model_choice
        return callback(prov, None)

    out = run_with_model_fallback(
        "reasoning",
        _wrapped,
        max_total_seconds=60.0,
        task_type=task_type,
        estimated_tokens=estimated_tokens,
    )
    return out, (used_id[0] or settings.active_model_choice)


def analyze_cad_update_with_ai(
    app_id: str,
    work_dir: Path,
    prefer_local: bool = True,
    preview_latest: bool = False,
    mark_updated: bool = False,
    target_version: Optional[str] = None,
) -> CadUpdateImpactReport:
    """
    Lee las release notes oficiales + diff real del CLI (`solidcraft-cli commands`) y consulta
    a cualquier IA inteligente cloud disponible o a Ollama local para emitir un dictamen técnico
    y un prompt listo para una IA experta sobre si CotiCraft necesita actualizar su integración.
    """
    if app_id not in CAD_APPS_META:
        raise ValueError(f"Aplicación CAD desconocida: {app_id}")

    work_dir = Path(work_dir)
    if app_id == "solidcraft" and not preview_latest:
        refresh_solidcraft_catalog()

    status_bundle = check_cad_updates(work_dir, force=preview_latest)
    app_info = status_bundle["apps"][app_id]
    state = _load_state(work_dir)
    app_st = dict((state.get("apps") or {}).get(app_id) or {})

    installed_ver = str(app_info.get("installed_version") or "?")
    latest_ver = str(app_info.get("latest_version") or installed_ver)
    last_audited = str(app_st.get("last_audited_version") or installed_ver)
    effective_target = str(target_version or latest_ver)

    from_ver = installed_ver if preview_latest else last_audited
    to_ver = effective_target if (preview_latest or mark_updated) else installed_ver

    notes = _fetch_combined_release_notes(CAD_APPS_META[app_id]["repo"], from_ver, to_ver)
    if not notes:
        notes = str(app_info.get("release_notes") or "(Sin notas de versión detalladas)")

    cmd_diff: Optional[CadCommandDiff] = None
    cur_snapshot: Optional[Dict[str, Dict[str, Any]]] = None
    if app_id == "solidcraft" and not preview_latest and (not mark_updated or installed_ver == to_ver):
        cur_snapshot = get_raw_cli_commands_snapshot()
        prev_snapshot = app_st.get("command_catalog_snapshot") or {}
        cmd_diff = compute_solidcraft_command_diff(prev_snapshot, cur_snapshot, from_ver, to_ver)

    gravity_arch_desc = (
        "Arquitectura actual de CotiCraft (flujo semántico v4):\n"
        "- SolidCraft (motor CAD principal): `src/compiler/semantic_cad_compiler.py` (compilador determinista de chapa/sólidos: `sheet.manage_rules`, `sheet.flange`, `sheet.hem`, `sheet.unfold`, `sheet.refold`, `sheet.flat_pattern`, `solid.extrude`, `solid.fillet`, `body_topology`, `export_flat_dxf`), "
        "`src/agents/cad_pipeline_v4.py` (lectura semántica VLM y auditoría visual 2x2), "
        "`src/agents/orquestador_agent.py`, `src/compiler/solidcraft_mcp_client.py` (CLI MCP headless), "
        "`src/compiler/solidcraft_catalog.py`, `src/compiler/solidcraft_client.py`."
    )
    diff_json = json.dumps(cmd_diff.model_dump(), ensure_ascii=False)[:3500] if cmd_diff else "No aplica / previsualización sin binario nuevo."

    sys_prompt = (
        "Eres el arquitecto principal de CotiCraft (integración CAD paramétrica). "
        "Evalúa con rigor técnico las Release Notes acumuladas y el diff de comandos CLI de la actualización de "
        f"{CAD_APPS_META[app_id]['display_name']} y decide si CotiCraft debe modificar o actualizar "
        "su conexión o compilador determinista.\n"
        "Sé DIRECTO y CONCISO:\n"
        "- `resumen_ejecutivo`: máximo 2-3 oraciones directas explicando si afecta el dibujo CAD / chapa metálica o si introduce cambios estructurales internos.\n"
        "- `nuevas_capacidades_aprovechables`: máximo 5 puntos clave centrados solo en dibujo 3D, chapa metálica, inspección geométrica o rendimiento (omite funciones UI/ajenas al CAD).\n"
        "Criterios para `recomendacion`:\n"
        "- NO_REQUIERE_CAMBIOS: compatible 100%, solo correcciones o mejoras internas que ya funcionan igual.\n"
        "- MEJORA_OPCIONAL: agrega nuevas funciones útiles (p. ej. `inspect.holes`, `drawing.*`, nuevos features) aprovechables.\n"
        "- ACTUALIZACION_RECOMENDADA: conviene ajustar reglas, parámetros o capacidades en `semantic_cad_compiler.py` / MCP.\n"
        "- CAMBIO_URGENTE_BREAKING: eliminó, renombró o rompió comandos/esquemas usados activamente por CotiCraft.\n"
        "Nota: deja `prompt_para_ia` vacío (\"\")."
    )
    prompt = (
        f"Aplicación: {CAD_APPS_META[app_id]['display_name']} ({from_ver} -> {to_ver})\n"
        f"Modo: {'Previsualización previa a instalar' if preview_latest else 'Auditoría de compatibilidad post-actualización'}\n\n"
        f"{gravity_arch_desc}\n\n"
        f"DIFF DETERMINISTA DE COMANDOS CLI:\n{diff_json}\n\n"
        f"RELEASE NOTES:\n{notes}\n"
    )

    report: Optional[CadUpdateImpactReport] = None
    used_ai = ""

    def _try_local_advisor() -> tuple[Optional[CadUpdateImpactReport], str]:
        chosen_internal = ""
        try:
            from ..ai.provider_registry import provider_registry

            chosen_internal = provider_registry.get_internal_local_model()
        except Exception:
            chosen_internal = ""
        local_m = (
            chosen_internal
            or local_ollama.pick_text_advisor_model()
            or local_ollama.pick_coder_model()
            or local_ollama.pick_vision_model()
        )
        if not local_m:
            return None, ""
        try:
            rep = local_ollama.chat_structured(
                model=local_m,
                prompt=prompt,
                response_model=CadUpdateImpactReport,
                system_prompt=sys_prompt,
                temperature=0.1,
                num_ctx=4096,
                num_predict=800,
                timeout=60.0,
                tracking_id=f"ollama:{local_m}",
            )
            return rep, f"ollama:{local_m}"
        except Exception as exc:
            logger.warning(f"Asesor Ollama local ({local_m}) falló ({exc}).")
            return None, ""

    # 1. Priorizar Ollama local para lectura/interpretación de Release Notes (0 cuota nube)
    if prefer_local:
        report, used_ai = _try_local_advisor()

    # 2. IA cloud (enrutada a modelos ligeros/alta cuota) si no se prefirió local o si Ollama no estuvo activo
    if (
        report is None
        and settings.active_model_choice != "deterministic:local"
        and not settings.active_model_choice.startswith("ollama:")
    ):
        def _invoke_cloud_advisor(prov: Any, think_lvl: Optional[str] = None) -> CadUpdateImpactReport:
            return prov.generate_structured(
                prompt,
                CadUpdateImpactReport,
                system_prompt=sys_prompt,
                temperature=0.1,
            )

        try:
            report, used_ai = _invoke_with_preferred_maintainers(
                _invoke_cloud_advisor,
                task_type="light",
                estimated_tokens=4500,
            )
        except Exception as exc:
            logger.warning(f"Asesor IA cloud falló ({exc}); intentando respaldo local/determinista...")

    # 3. Fallback a Ollama local si prefer_local=False y la nube falló
    if report is None and not prefer_local:
        report, used_ai = _try_local_advisor()

    # 4. Respaldo determinista si ninguna IA estuvo disponible
    release_url = app_info.get("release_url")
    if report is None:
        report = _deterministic_update_report(app_id, from_ver, to_ver, notes, cmd_diff, release_url=release_url)
    else:
        report.app_id = app_id
        report.from_version = from_ver
        report.to_version = to_ver
        report.motor_ia_usado = used_ai
        report.analizado_en = datetime.now(timezone.utc).isoformat()
        if cmd_diff is not None:
            report.command_diff = cmd_diff
        report.prompt_para_ia = _build_coding_ai_prompt(
            report,
            CAD_APPS_META[app_id]["display_name"],
            cmd_diff,
            release_url,
            notes,
        )

    # Persistir estado actualizado
    is_port = _is_portable_app(app_id, app_st, app_st.get("github_cache"))
    if not preview_latest or (mark_updated and is_port):
        if mark_updated and is_port and to_ver and to_ver != "?":
            app_st["portable_updated_version"] = to_ver
        if from_ver and to_ver and from_ver != to_ver:
            app_st["last_pre_update_version"] = from_ver
        app_st["last_audited_version"] = to_ver
        if cur_snapshot:
            old_snap = app_st.get("command_catalog_snapshot")
            if isinstance(old_snap, dict) and old_snap and old_snap != cur_snapshot:
                app_st["prev_command_catalog_snapshot"] = old_snap
            app_st["command_catalog_snapshot"] = cur_snapshot
        app_st["last_report"] = report.model_dump()
    else:
        app_st["last_preview_report"] = report.model_dump()

    state.setdefault("apps", {})[app_id] = app_st
    _save_state(work_dir, state)
    return report


class CompilerEditItem(BaseModel):
    target: str = Field(..., description="Bloque verbatim exacto a reemplazar en src/compiler/semantic_cad_compiler.py")
    replacement: str = Field(..., description="Código Python de reemplazo manteniendo indentación exacta")


class CompilerPatchProposal(BaseModel):
    compatible_without_changes: bool = False
    resumen_tecnico: str = ""
    edits: List[CompilerEditItem] = Field(default_factory=list)


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent


def _target_compiler_path() -> Path:
    return _repo_root() / "src" / "compiler" / "semantic_cad_compiler.py"


def _sandbox_root(work_dir: Path) -> Path:
    return Path(work_dir) / ".cad_sandbox"


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


_REQUIRED_COMPILER_SYMBOLS = frozenset({
    "SemanticCadSpec",
    "WallCutout3D",
    "_select_target_planar_face",
    "compile_semantic_to_solidcraft",
})


def _check_compiler_ast_and_scope(
    original_text: str,
    patched_text: str,
    max_changed_lines: int = 260,
) -> tuple[bool, List[str]]:
    """Valida que el parche mantenga AST válido, símbolos públicos intactos y alcance acotado."""
    errors: List[str] = []
    try:
        orig_tree = ast.parse(original_text)
    except SyntaxError as exc:
        return False, [f"Error de sintaxis en compilador original: {exc}"]

    try:
        patch_tree = ast.parse(patched_text)
    except SyntaxError as exc:
        return False, [f"Error de sintaxis AST en parche: {exc}"]

    orig_defs = {
        node.name
        for node in orig_tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }
    patch_defs = {
        node.name
        for node in patch_tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }

    missing_required = sorted(_REQUIRED_COMPILER_SYMBOLS - patch_defs)
    if missing_required:
        errors.append(f"Símbolos críticos eliminados: {', '.join(missing_required)}")

    missing_orig = sorted(orig_defs - patch_defs)
    if missing_orig:
        errors.append(f"Funciones/clases de primer nivel eliminadas: {', '.join(missing_orig)}")

    diff_lines = list(
        difflib.unified_diff(
            original_text.splitlines(),
            patched_text.splitlines(),
            lineterm="",
            n=0,
        )
    )
    changed_count = sum(
        1
        for line in diff_lines
        if (line.startswith("+") or line.startswith("-"))
        and not line.startswith("+++")
        and not line.startswith("---")
    )
    if changed_count > max_changed_lines:
        errors.append(
            f"Alcance excesivo del parche ({changed_count} líneas modificadas > límite {max_changed_lines})"
        )

    return len(errors) == 0, errors


def _has_pytest(root: Path, env: Dict[str, str]) -> bool:
    if not (root / "tests" / "test_semantic_cad_compiler_unit.py").exists():
        return False
    try:
        chk = subprocess.run(
            [sys.executable, "-c", "import pytest"],
            cwd=str(root),
            env=env,
            capture_output=True,
            timeout=10,
            **hidden_subprocess_kwargs(),
        )
        if chk.returncode == 0:
            return True
    except Exception:
        pass
    return bool(shutil.which("pytest"))


def _build_pytest_command(test_paths: List[str], root: Path) -> tuple[List[str], Dict[str, str]]:
    """Resuelve el ejecutable de pytest y PYTHONPATH incluyendo `.venv` si existe."""
    env = dict(os.environ)
    venv_sp = root / ".venv" / "Lib" / "site-packages"
    py_parts = [str(root)]
    if venv_sp.is_dir():
        py_parts.insert(0, str(venv_sp))
    existing_pp = env.get("PYTHONPATH", "").strip()
    if existing_pp:
        py_parts.append(existing_pp)
    env["PYTHONPATH"] = os.pathsep.join(py_parts)

    has_pytest_mod = False
    try:
        chk = subprocess.run(
            [sys.executable, "-c", "import pytest"],
            cwd=str(root),
            env=env,
            capture_output=True,
            timeout=10,
            **hidden_subprocess_kwargs(),
        )
        has_pytest_mod = chk.returncode == 0
    except Exception:
        has_pytest_mod = False

    if has_pytest_mod:
        return [sys.executable, "-m", "pytest", *test_paths, "-q"], env

    pytest_exe = shutil.which("pytest")
    if pytest_exe:
        return [pytest_exe, *test_paths, "-q"], env

    return [sys.executable, "-m", "pytest", *test_paths, "-q"], env


_CAD_SCHEMA_PREFIXES = ("sheet.", "solid.", "sketch.", "inspect.", "file.", "model.", "construct.")


def _extract_cli_command_schemas(
    cur_snap: Dict[str, Dict[str, Any]],
    cmd_diff: CadCommandDiff,
    max_commands: int = 40,
    max_chars_per_schema: int = 1800,
) -> Dict[str, str]:
    """Extrae los esquemas reales `params` del CLI para comandos nuevos, removidos o impactados."""
    if not isinstance(cur_snap, dict) or not cur_snap:
        return {}

    ordered: List[str] = []
    for cid in (cmd_diff.gravity_used_impacted or []) + (cmd_diff.removed_commands or []):
        if cid not in ordered:
            ordered.append(cid)
    for cid in (cmd_diff.added_commands or []) + (cmd_diff.newly_enabled_commands or []):
        if cid not in ordered and cid.startswith(_CAD_SCHEMA_PREFIXES):
            ordered.append(cid)
    for cid in (cmd_diff.added_commands or []) + (cmd_diff.newly_enabled_commands or []):
        if cid not in ordered:
            ordered.append(cid)

    schemas: Dict[str, str] = {}
    for cid in ordered:
        if len(schemas) >= max_commands:
            break
        entry = cur_snap.get(cid)
        if not isinstance(entry, dict):
            continue
        params_str = str(entry.get("params") or "").strip()
        if params_str:
            schemas[cid] = params_str[:max_chars_per_schema]
    return schemas


def _build_compiler_context_excerpt(src_text: str, context_window: int = 1_000_000) -> str:
    """Entrega el compilador COMPLETO cuando el modelo soporta >=64K de contexto; solo recorta en ventanas pequeñas."""
    lines = src_text.splitlines()
    if context_window >= 64_000 or len(lines) < 700:
        return src_text
    schema_part = "\n".join(lines[27:145])
    features_part = "\n".join(lines[380:465])
    pipeline_part = "\n".join(lines[690:])
    return f"{schema_part}\n...\n{features_part}\n...\n{pipeline_part}"


def _format_context_window(ctx: Optional[int]) -> str:
    val = int(ctx or 0)
    if val <= 0:
        return "1M ctx"
    if val >= 1_000_000:
        m = val / 1_000_000.0
        return f"{int(m)}M ctx" if abs(m - round(m)) < 0.06 else f"{m:.1f}M ctx"
    if val >= 1000:
        return f"{round(val / 1000)}K ctx"
    return f"{val} ctx"


def _estimate_compiler_patch_tokens() -> tuple[int, int]:
    """Estima (prompt_tokens, output_tokens) reales enviando el compilador completo + catálogo + esquemas."""
    comp_path = _target_compiler_path()
    cat_path = _repo_root() / "src" / "compiler" / "solidcraft_catalog.py"
    comp_chars = len(comp_path.read_text(encoding="utf-8")) if comp_path.exists() else 52_000
    cat_chars = min(12_000, len(cat_path.read_text(encoding="utf-8"))) if cat_path.exists() else 12_000
    overhead_chars = 18_000  # esquemas CLI + release notes + instrucciones
    est_in = max(18_000, int((comp_chars + cat_chars + overhead_chars) / 3.6))
    return est_in, 3_000


_CURATED_COMPILER_UPDATER_MODELS: tuple[tuple[str, str, str, str], ...] = (
    ("sensenova:sensenova-6.9-flash", "sensenova", "SenseNova 6.9 Flash", "Recomendada gratis"),
    ("gemini:gemini-3.8-flash", "gemini", "Gemini 3.8 Flash (Gratis)", "Gratis · 1M ctx"),
    ("xiaomi_mimo:mimo-v2.6-pro", "xiaomi_mimo", "Xiaomi MiMo v2.6 Pro", "Paga ultra-barata"),
    ("deepseek_api_2:deepseek-v4-pro", "deepseek", "DeepSeek V4 Pro", "Razonamiento Pro"),
    ("minimax:MiniMax-M4", "minimax", "MiniMax M4", "Razonamiento 1M"),
    ("gemini_paid:gemini-3.8-flash", "gemini", "Gemini 3.8 Flash (Paga)", "Alta velocidad"),
    ("gemini_paid:gemini-3.7-flash", "gemini", "Gemini 3.7 Flash (Paga)", "Estable"),
    ("deepseek_api_2:deepseek-flash", "deepseek", "DeepSeek Flash", "Económica"),
    ("minimax:MiniMax-M3.1-Flash", "minimax", "MiniMax M3.1 Flash", "Económica"),
)


def list_compiler_updater_models(registry: Any = None) -> List[Dict[str, Any]]:
    """Lista las IAs recomendadas para actualizar el compilador con su contexto máximo y costo USD estimado."""
    if registry is None:
        from ..ai.provider_registry import provider_registry as registry

    est_in, est_out = _estimate_compiler_patch_tokens()
    out: List[Dict[str, Any]] = []
    seen_ids: set[str] = set()

    with registry._lock:
        providers = list(registry._data.get("providers", []))
        meta_map = dict(registry._data.get("model_metadata") or {})

    def _find_candidate(preferred_cid: str, preset_hint: str) -> Optional[tuple[str, Dict[str, Any]]]:
        cfg = registry.resolve_model_config(preferred_cid)
        if cfg and (cfg.get("is_local") or (cfg.get("api_key") or "").strip()):
            return preferred_cid, cfg
        _, mod_name = preferred_cid.split(":", 1)
        want_paid = preferred_cid.startswith("gemini_paid:")
        for prov in providers:
            pid = str(prov.get("id") or "")
            p_preset = str(prov.get("preset") or "").lower()
            p_url = str(prov.get("base_url") or "").lower()
            if preset_hint == "xiaomi_mimo":
                matches_preset = p_preset == "xiaomi_mimo" or "mimo" in pid.lower() or "mimo" in p_url
            else:
                matches_preset = p_preset == preset_hint or pid == preset_hint
            if not matches_preset:
                continue
            if preset_hint == "gemini" and bool(prov.get("is_paid")) != want_paid:
                continue
            if not prov.get("is_local") and not registry._effective_api_key(prov).strip():
                continue
            alt_cid = f"{pid}:{mod_name}"
            alt_cfg = registry.resolve_model_config(alt_cid)
            if alt_cfg:
                return alt_cid, alt_cfg
        return None

    for preferred_cid, preset_hint, display_name, tag in _CURATED_COMPILER_UPDATER_MODELS:
        found = _find_candidate(preferred_cid, preset_hint)
        if not found:
            continue
        cid, rcfg = found
        if cid in seen_ids:
            continue
        seen_ids.add(cid)

        meta = meta_map.get(cid) or {}
        cat_item = rcfg.get("catalog_item") or {}
        ctx_win = int(meta.get("context_window") or cat_item.get("context_window") or 1_000_000)
        est_cost = float(
            registry.estimate_call_cost_usd(cid, prompt_tokens=est_in, completion_tokens=est_out)
        )
        is_free = est_cost == 0.0
        if is_free:
            cost_label = "Gratis"
        elif est_cost < 0.01:
            cost_label = f"~${est_cost:.4f} USD"
        else:
            cost_label = f"~${est_cost:.3f} USD"
        ctx_label = _format_context_window(ctx_win)
        out.append({
            "id": cid,
            "name": display_name,
            "provider_id": rcfg.get("provider_id") or cid.split(":", 1)[0],
            "context_window": ctx_win,
            "context_label": ctx_label,
            "is_free": is_free,
            "estimated_cost_usd": round(est_cost, 6),
            "cost_label": cost_label,
            "option_label": f"{display_name} — {ctx_label} · {cost_label}",
            "tag": tag,
            "est_input_tokens": est_in,
            "est_output_tokens": est_out,
        })

    return out


def _verify_staged_compiler(
    staged_file: Path,
    work_dir: Path,
    original_file: Optional[Path] = None,
    override_cli_path: Optional[Path] = None,
) -> tuple[bool, Dict[str, Any]]:
    """Valida sintaxis, AST/alcance, compilación Golden en SolidCraft CLI real y unit tests sobre el archivo staged."""
    out: Dict[str, Any] = {
        "py_compile_ok": False,
        "ast_scope_ok": True,
        "golden_ok": False,
        "golden_skipped": False,
        "pytest_ok": False,
        "details": [],
    }
    try:
        py_compile.compile(str(staged_file), doraise=True)
        out["py_compile_ok"] = True
    except Exception as exc:
        out["details"].append(f"py_compile error: {exc}")
        return False, out

    is_patched_file = False
    if original_file is not None and Path(original_file).resolve() != Path(staged_file).resolve():
        orig_text = Path(original_file).read_text(encoding="utf-8")
        staged_text = Path(staged_file).read_text(encoding="utf-8")
        is_patched_file = staged_text != orig_text
        if is_patched_file:
            ast_ok, ast_errs = _check_compiler_ast_and_scope(orig_text, staged_text)
            out["ast_scope_ok"] = ast_ok
            if not ast_ok:
                out["details"].extend(ast_errs)
                return False, out

    root = _repo_root()
    golden_out = _sandbox_root(work_dir) / "golden_run"
    shutil.rmtree(golden_out, ignore_errors=True)
    golden_out.mkdir(parents=True, exist_ok=True)

    cli_override_str = repr(str(Path(override_cli_path).resolve())) if override_cli_path else "None"
    runner_code = (
        "import importlib.util, json, sys, types\n"
        "from pathlib import Path\n"
        f"root = Path({repr(str(root))})\n"
        "sys.path.insert(0, str(root))\n"
        "if 'pytest' not in sys.modules:\n"
        "    try:\n"
        "        import pytest\n"
        "    except ImportError:\n"
        "        fp = types.ModuleType('pytest')\n"
        "        fp.mark = types.SimpleNamespace(parametrize=lambda *a, **k: (lambda fn: fn))\n"
        "        fp.skip = lambda *a, **k: None\n"
        "        sys.modules['pytest'] = fp\n"
        "import src.compiler\n"
        "import src.compiler.solidcraft_catalog as sc_cat\n"
        f"cli_ov = {cli_override_str}\n"
        "if cli_ov:\n"
        "    sc_cat.SOLIDCRAFT_CLI_PATH = Path(cli_ov)\n"
        f"spec_m = importlib.util.spec_from_file_location('src.compiler.semantic_cad_compiler', {repr(str(staged_file))})\n"
        "mod = importlib.util.module_from_spec(spec_m)\n"
        "mod.__package__ = 'src.compiler'\n"
        "sys.modules['src.compiler.semantic_cad_compiler'] = mod\n"
        "spec_m.loader.exec_module(mod)\n"
        "if cli_ov:\n"
        "    mod.SOLIDCRAFT_CLI_PATH = Path(cli_ov)\n"
        "try:\n"
        "    from tests.test_semantic_cad_compiler_golden import GOLDEN_CASES\n"
        "except ImportError:\n"
        "    from src.compiler.golden_specs import build_golden_cases\n"
        "    GOLDEN_CASES = build_golden_cases(mod)\n"
        "res_map = {}\n"
        "if mod.SOLIDCRAFT_CLI_PATH.exists():\n"
        "    for nm, fn, exp, mf in GOLDEN_CASES:\n"
        f"        c = mod.compile_semantic_to_solidcraft(fn(), Path({repr(str(golden_out))}) / nm, f'sb_{{nm}}')\n"
        "        ok_sz = bool(c.size_mm and all(abs(c.size_mm[i]-exp[i])<=1.5 for i in range(3)))\n"
        "        res_map[nm] = {'ok': bool(c.success and c.sheet_metal and ok_sz and c.faces>=mf and c.flat_dxf_path and Path(c.flat_dxf_path).exists()), 'size': c.size_mm, 'faces': c.faces, 'warnings': c.warnings, 'failed': c.failed}\n"
        "else:\n"
        "    res_map['skipped'] = True\n"
        "print(json.dumps(res_map))\n"
    )
    try:
        g_proc = subprocess.run(
            [sys.executable, "-c", runner_code],
            cwd=str(root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=180,
            **hidden_subprocess_kwargs(),
        )
        if g_proc.returncode != 0 or not g_proc.stdout.strip():
            out["details"].append(f"Golden error: {g_proc.stderr[-500:]}")
            return False, out
        g_data = json.loads(g_proc.stdout.strip().splitlines()[-1])
        out["golden"] = g_data
        if g_data.get("skipped"):
            out["golden_skipped"] = True
            if is_patched_file:
                out["golden_ok"] = False
                out["details"].append(
                    "Golden check requerido para parchear el compilador pero solidcraft-cli.exe no está disponible."
                )
                return False, out
            out["golden_ok"] = True
        elif g_data and all(isinstance(v, dict) and v.get("ok") for v in g_data.values()):
            out["golden_ok"] = True
        else:
            out["details"].append(f"Golden check failed: {g_data}")
            return False, out
    except Exception as exc:
        out["details"].append(f"Golden exception: {exc}")
        return False, out

    try:
        pt_cmd, pt_env = _build_pytest_command(
            ["tests/test_semantic_cad_compiler_unit.py", "tests/test_cad_update_advisor.py"],
            root,
        )
        pt_env["COTICRAFT_STAGED_COMPILER_PATH"] = str(staged_file)
        if _has_pytest(root, pt_env):
            pt_proc = subprocess.run(
                pt_cmd,
                cwd=str(root),
                env=pt_env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=120,
                **hidden_subprocess_kwargs(),
            )
            out["pytest_ok"] = pt_proc.returncode == 0
            out["pytest_summary"] = (pt_proc.stdout or pt_proc.stderr or "").strip().splitlines()[-1:]
            if not out["pytest_ok"]:
                out["details"].append(f"pytest failed: {(pt_proc.stdout or pt_proc.stderr or '')[-250:]}")
                return False, out
        else:
            # Pure-Python unit check fallback when pytest is not installed in the runtime environment
            unit_code = (
                "import importlib.util, sys\n"
                "from pathlib import Path\n"
                f"root = Path({repr(str(root))})\n"
                "sys.path.insert(0, str(root))\n"
                "import src.compiler\n"
                f"spec_m = importlib.util.spec_from_file_location('src.compiler.semantic_cad_compiler', {repr(str(staged_file))})\n"
                "mod = importlib.util.module_from_spec(spec_m)\n"
                "mod.__package__ = 'src.compiler'\n"
                "sys.modules['src.compiler.semantic_cad_compiler'] = mod\n"
                "spec_m.loader.exec_module(mod)\n"
                "try:\n"
                "    from tests.test_semantic_cad_compiler_unit import (\n"
                "        test_select_target_planar_face_prefers_wall_over_closer_thickness_edge,\n"
                "        test_select_target_planar_face_respects_slot_dir_orthogonality,\n"
                "        test_select_target_planar_face_picks_nearest_coplanar_tab,\n"
                "    )\n"
                "    test_select_target_planar_face_prefers_wall_over_closer_thickness_edge()\n"
                "    test_select_target_planar_face_respects_slot_dir_orthogonality()\n"
                "    test_select_target_planar_face_picks_nearest_coplanar_tab()\n"
                "except ImportError:\n"
                "    from src.compiler.golden_specs import run_embedded_unit_checks\n"
                "    run_embedded_unit_checks(mod)\n"
                "print('UNIT_FALLBACK_OK')\n"
            )
            u_proc = subprocess.run(
                [sys.executable, "-c", unit_code],
                cwd=str(root),
                env=pt_env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=30,
                **hidden_subprocess_kwargs(),
            )
            if u_proc.returncode == 0 and "UNIT_FALLBACK_OK" in (u_proc.stdout or ""):
                out["pytest_ok"] = True
                out["pytest_skipped"] = True
                out["pytest_summary"] = ["pure-python unit fallback OK (pytest no instalado)"]
            else:
                out["pytest_ok"] = False
                out["details"].append(f"unit fallback failed: {(u_proc.stderr or u_proc.stdout or '')[-300:]}")
                return False, out
    except Exception as exc:
        out["details"].append(f"pytest exception: {exc}")
        return False, out

    return True, out


def run_golden_compiler_check(work_dir: Path) -> Dict[str, Any]:
    """Ejecuta la validación Golden determinista ($0 tokens IA) sobre `semantic_cad_compiler.py` actual."""
    target = _target_compiler_path()
    ok, details = _verify_staged_compiler(target, Path(work_dir), original_file=target)
    return {"ok": ok, **details}


def get_sandbox_patch_status(work_dir: Path) -> Dict[str, Any]:
    sb = _sandbox_root(Path(work_dir))
    meta_p = sb / "staged" / "meta.json"
    backup_p = sb / "last_backup" / "semantic_cad_compiler.py"
    staged: Optional[Dict[str, Any]] = None
    if meta_p.exists():
        try:
            staged = json.loads(meta_p.read_text(encoding="utf-8"))
        except Exception:
            staged = None
    return {
        "has_staged": bool(staged and (sb / "staged" / "semantic_cad_compiler.py").exists()),
        "staged": staged,
        "has_backup": backup_p.exists(),
    }


def _ensure_compiler_backup(work_dir: Path, force_overwrite: bool = False) -> bool:
    """Guarda copia de seguridad del último compilador funcional si aún no existe (o antes de aplicar parche)."""
    target = _target_compiler_path()
    backup_dir = _sandbox_root(Path(work_dir)) / "last_backup"
    backup_file = backup_dir / "semantic_cad_compiler.py"
    if backup_file.exists() and not force_overwrite:
        return True
    backup_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(target, backup_file)
    return True


def prepare_compiler_patch_sandbox(
    app_id: str,
    work_dir: Path,
    override_from_ver: Optional[str] = None,
    override_prev_snap: Optional[Dict[str, Dict[str, Any]]] = None,
    override_notes: Optional[str] = None,
    override_to_ver: Optional[str] = None,
    override_cur_snap: Optional[Dict[str, Dict[str, Any]]] = None,
    override_cli_path: Optional[Path] = None,
    override_instruction: Optional[str] = None,
    max_attempts: int = 2,
    model_id: Optional[str] = None,
    thinking_level: Optional[str] = None,
) -> Dict[str, Any]:
    """Genera y valida en Sandbox un parche acotado sobre `semantic_cad_compiler.py` con esquemas CLI reales y auto-reparación."""
    if app_id != "solidcraft":
        raise ValueError(f"Sandbox solo soporta solidcraft (recibido: {app_id})")

    work_dir = Path(work_dir)
    target = _target_compiler_path()
    src_text = target.read_text(encoding="utf-8")
    orig_sha = _file_sha256(target)

    from ..ai.provider_registry import provider_registry

    ctx_win = 1_000_000
    if model_id and str(model_id).strip():
        rcfg_ctx = provider_registry.resolve_model_config(str(model_id).strip())
        if rcfg_ctx:
            ctx_win = int(
                ((provider_registry._data.get("model_metadata") or {}).get(str(model_id).strip()) or {}).get("context_window")
                or (rcfg_ctx.get("catalog_item") or {}).get("context_window")
                or 1_000_000
            )

    status_bundle = check_cad_updates(work_dir, force=False)
    app_info = status_bundle["apps"]["solidcraft"]
    cur_ver = override_to_ver or str(app_info.get("installed_version") or "?")
    st_data = _load_state(work_dir)
    app_st = dict((st_data.get("apps") or {}).get("solidcraft") or {})
    from_ver = override_from_ver or get_tested_solidcraft_version() or str(app_st.get("last_pre_update_version") or app_st.get("last_audited_version") or cur_ver)
    prev_snap = (
        override_prev_snap
        if override_prev_snap is not None
        else (app_st.get("prev_command_catalog_snapshot") or app_st.get("command_catalog_snapshot") or {})
    )
    cur_snap = override_cur_snap if override_cur_snap is not None else get_raw_cli_commands_snapshot()
    cmd_diff = compute_solidcraft_command_diff(prev_snap, cur_snap, from_ver, cur_ver)
    cli_schemas = _extract_cli_command_schemas(cur_snap, cmd_diff, max_commands=40, max_chars_per_schema=1800)

    excerpt = _build_compiler_context_excerpt(src_text, context_window=ctx_win)
    catalog_ref = ""
    if ctx_win >= 128_000:
        cat_path = _repo_root() / "src" / "compiler" / "solidcraft_catalog.py"
        if cat_path.exists():
            catalog_ref = cat_path.read_text(encoding="utf-8")[:12000]

    notes = (
        override_notes
        if override_notes is not None
        else _fetch_combined_release_notes(CAD_APPS_META[app_id]["repo"], from_ver, cur_ver)
    )
    if not notes:
        notes = _strip_download_boilerplate(str(app_info.get("release_notes") or ""))
    notes = notes[: (20000 if ctx_win >= 128_000 else 9000)]

    task_instruction = override_instruction or (
        "Propón SOLO si es necesario edits `{target, replacement}` verbatim sobre `semantic_cad_compiler.py` "
        "para compatibilidad o mejoras reales de dibujo/chapa/inspección manteniendo 100% compatibilidad hacia atrás. "
        "Si el compilador actual ya aprovecha lo relevante y es compatible, devuelve `compatible_without_changes: true` y `edits: []`."
    )

    catalog_section = (
        f"REFERENCIA `src/compiler/solidcraft_catalog.py`:\n```python\n{catalog_ref}\n```\n\n"
        if catalog_ref
        else ""
    )
    comp_label = "ARCHIVO COMPLETO" if ctx_win >= 64_000 else "EXTRACTO"
    base_prompt = (
        f"SolidCraft transición: v{from_ver} -> v{cur_ver}.\n"
        f"Comandos nuevos: {json.dumps(cmd_diff.added_commands, ensure_ascii=False)}.\n"
        f"Comandos removidos: {json.dumps(cmd_diff.removed_commands, ensure_ascii=False)}.\n"
        f"Cambios de firma en comandos usados: {json.dumps(cmd_diff.gravity_used_impacted, ensure_ascii=False)}.\n\n"
        f"ESQUEMAS REALES `params` DEL CLI SOLIDCRAFT v{cur_ver} (NO INVENTES PARÁMETROS FUERA DE ESTOS):\n"
        f"{json.dumps(cli_schemas, indent=2, ensure_ascii=False)}\n\n"
        f"NOTAS DE VERSIÓN ACUMULADAS:\n{notes}\n\n"
        f"{catalog_section}"
        f"{comp_label} `src/compiler/semantic_cad_compiler.py`:\n```python\n{excerpt}\n```\n\n"
        f"{task_instruction}\n"
        "REGLAS ESTRICTAS:\n"
        "- Cada `edit.target` debe aparecer verbatim exactamente 1 vez en `semantic_cad_compiler.py`.\n"
        "- Si propones `edits` no vacío, marca `compatible_without_changes: false`.\n"
        "- Mantén `resumen_tecnico` breve (máximo 3 oraciones).\n"
        "- Nunca inventes parámetros de comandos SolidCraft que no figuren en los esquemas `params` entregados."
    )

    staged_dir = _sandbox_root(work_dir) / "staged"
    attempts_allowed = max(1, int(max_attempts or 1))
    feedback_block = ""
    attempt_history: List[Dict[str, Any]] = []

    proposal: Optional[CompilerPatchProposal] = None
    used_ai = ""
    patched_text = src_text
    applied = 0
    edit_errors: List[str] = []
    verified_ok = False
    ver_details: Dict[str, Any] = {}
    diff_text = ""

    for attempt_idx in range(1, attempts_allowed + 1):
        prompt_for_attempt = base_prompt if not feedback_block else f"{base_prompt}\n\n{feedback_block}"

        def _call_patcher(prov: Any, think_lvl: Optional[str], _p: str = prompt_for_attempt) -> CompilerPatchProposal:
            kw: Dict[str, Any] = {
                "prompt": _p,
                "response_model": CompilerPatchProposal,
                "system_prompt": (
                    "Ingeniero CAD Python conservador. Solo genera JSON estricto CompilerPatchProposal sin inventar "
                    "parámetros ni símbolos. Usa únicamente los parámetros reales documentados en ESQUEMAS REALES del CLI; "
                    "nunca elimines funciones ni reescribas bloques completos innecesariamente."
                ),
                "temperature": 0.1,
            }
            try:
                import inspect

                sig_params = inspect.signature(prov.generate_structured).parameters
                if "max_tokens" in sig_params:
                    kw["max_tokens"] = 16384
                if think_lvl and "thinking_level" in sig_params:
                    kw["thinking_level"] = think_lvl
            except Exception:
                pass
            return prov.generate_structured(**kw)

        if model_id and str(model_id).strip():
            from ..ai import _build_provider
            from ..ai.provider_registry import provider_registry

            chosen_id = str(model_id).strip()
            cfg = provider_registry.resolve_model_config(chosen_id)
            if not cfg:
                raise RuntimeError(f"Modelo '{chosen_id}' no encontrado en el registro de proveedores.")
            is_local_prov = bool(cfg.get("is_local")) or chosen_id.startswith("ollama:")
            api_k = str(cfg.get("api_key") or "").strip()
            if not is_local_prov and not api_k:
                raise RuntimeError(f"Modelo '{chosen_id}' no tiene API key configurada.")
            prov = _build_provider(
                str(cfg.get("driver") or cfg.get("preset") or chosen_id.split(":", 1)[0]),
                str(cfg.get("model") or chosen_id.split(":", 1)[-1]),
                str(cfg.get("base_url") or ""),
                api_k,
                tracking_id=chosen_id,
            )
            eff_think = str(thinking_level).strip().lower() if thinking_level else None
            proposal = _call_patcher(prov, eff_think)
            used_ai = chosen_id
        else:
            proposal, used_ai = _invoke_with_preferred_maintainers(
                _call_patcher,
                task_type="text_repair",
                estimated_tokens=7000,
                thinking_override=str(thinking_level).strip().lower() if thinking_level else None,
            )

        patched_text = src_text
        applied = 0
        edit_errors = []
        for idx, ed in enumerate(proposal.edits or []):
            cnt = patched_text.count(ed.target) if ed.target else 0
            if ed.target and cnt == 1:
                patched_text = patched_text.replace(ed.target, ed.replacement, 1)
                applied += 1
            else:
                edit_errors.append(f"edit[{idx}] no único o no encontrado (coincidencias={cnt})")

        shutil.rmtree(staged_dir, ignore_errors=True)
        staged_dir.mkdir(parents=True, exist_ok=True)
        staged_file = staged_dir / "semantic_cad_compiler.py"
        staged_file.write_text(patched_text, encoding="utf-8")

        diff_text = "".join(
            difflib.unified_diff(
                src_text.splitlines(keepends=True),
                patched_text.splitlines(keepends=True),
                fromfile="a/src/compiler/semantic_cad_compiler.py",
                tofile="b/src/compiler/semantic_cad_compiler.py",
            )
        )

        verified_ok, ver_details = _verify_staged_compiler(
            staged_file,
            work_dir,
            original_file=target,
            override_cli_path=override_cli_path,
        )
        if edit_errors:
            verified_ok = False
            ver_details.setdefault("details", []).extend(edit_errors)

        attempt_history.append({
            "attempt": attempt_idx,
            "motor_ia_usado": used_ai,
            "edits_total": len(proposal.edits or []),
            "edits_applied": applied,
            "edit_errors": list(edit_errors),
            "verified_ok": bool(verified_ok),
            "details": list(ver_details.get("details") or []),
        })

        if verified_ok:
            break

        err_summary = {
            "edit_errors": edit_errors,
            "verification_details": ver_details.get("details") or [],
            "golden": ver_details.get("golden"),
        }
        feedback_block = (
            f"ERROR EN INTENTO {attempt_idx} (CORRIGE Y REINTENTA):\n"
            f"{json.dumps(err_summary, indent=2, ensure_ascii=False)[:2500]}\n"
            "Corrige los `edits` para que coincidan verbatim una sola vez y superen `py_compile`, AST/alcance y todas las pruebas Golden."
        )

    assert proposal is not None
    est_in_tok, est_out_tok = _estimate_compiler_patch_tokens()
    est_cost_usd = float(
        provider_registry.estimate_call_cost_usd(
            used_ai,
            prompt_tokens=est_in_tok,
            completion_tokens=est_out_tok,
        )
    )
    meta = {
        "app_id": app_id,
        "installed_version": cur_ver,
        "motor_ia_usado": used_ai,
        "context_window_used": ctx_win,
        "estimated_cost_usd": est_cost_usd,
        "compatible_without_changes": bool(proposal.compatible_without_changes) and not bool(proposal.edits),
        "resumen_tecnico": proposal.resumen_tecnico,
        "edits_total": len(proposal.edits or []),
        "edits_applied": applied,
        "edit_errors": edit_errors,
        "has_changes": patched_text != src_text,
        "diff_text": diff_text[:12000],
        "orig_sha256": orig_sha,
        "verified_ok": bool(verified_ok),
        "verification": ver_details,
        "attempts": len(attempt_history),
        "attempt_history": attempt_history,
        "cli_schemas_injected": sorted(cli_schemas.keys()),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    (staged_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


def apply_verified_compiler_patch(work_dir: Path) -> Dict[str, Any]:
    """Aplica el parche ya verificado del Sandbox creando respaldo previo para rollback 1-clic."""
    work_dir = Path(work_dir)
    sb = _sandbox_root(work_dir)
    staged_file = sb / "staged" / "semantic_cad_compiler.py"
    meta_p = sb / "staged" / "meta.json"
    if not staged_file.exists() or not meta_p.exists():
        raise RuntimeError("No hay parche staged en Sandbox para aplicar.")

    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    if not meta.get("verified_ok"):
        raise RuntimeError("El parche staged no superó todas las pruebas; bloqueado por seguridad.")

    target = _target_compiler_path()
    if _file_sha256(target) != meta.get("orig_sha256"):
        raise RuntimeError("El archivo original cambió después de generar el parche; regenera el Sandbox.")

    backup_dir = sb / "last_backup"
    backup_dir.mkdir(parents=True, exist_ok=True)
    backup_file = backup_dir / "semantic_cad_compiler.py"
    shutil.copy2(target, backup_file)
    try:
        shutil.copy2(staged_file, target)
        py_compile.compile(str(target), doraise=True)
    except Exception as exc:
        shutil.copy2(backup_file, target)
        raise RuntimeError(f"Error al validar tras aplicar; rollback automático ejecutado: {exc}") from exc

    return {"status": "applied", "has_backup": True, "motor_ia_usado": meta.get("motor_ia_usado")}


def rollback_compiler_patch(work_dir: Path) -> Dict[str, Any]:
    """Revierte `semantic_cad_compiler.py` al respaldo previo guardado antes del último parche."""
    work_dir = Path(work_dir)
    backup_file = _sandbox_root(work_dir) / "last_backup" / "semantic_cad_compiler.py"
    if not backup_file.exists():
        raise RuntimeError("No existe respaldo previo para revertir.")
    target = _target_compiler_path()
    shutil.copy2(backup_file, target)
    py_compile.compile(str(target), doraise=True)
    return {"status": "rolled_back"}


def run_full_cad_update_sync(
    app_id: str,
    work_dir: Path,
    prefer_local: bool = False,
    preview_latest: bool = False,
    mark_updated: bool = False,
    target_version: Optional[str] = None,
    auto_apply: bool = False,
    skip_ai: bool = False,
) -> Dict[str, Any]:
    """Flujo seguro (solo lectura): chequeo determinista Golden ($0) + resumen de release notes y diff CLI (sin parchear archivos)."""
    t0 = time.time()
    work_dir = Path(work_dir)

    # Paso A: Pre-chequeo determinista ($0 tokens IA) sobre el compilador oficial intacto
    current_check = run_golden_compiler_check(work_dir)

    if skip_ai:
        if app_id not in CAD_APPS_META:
            raise ValueError(f"Aplicación CAD desconocida: {app_id}")
        if app_id == "solidcraft" and not preview_latest:
            refresh_solidcraft_catalog()
        status_bundle = check_cad_updates(work_dir, force=preview_latest)
        app_info = status_bundle["apps"][app_id]
        st_cur = _load_state(work_dir)
        app_st = dict((st_cur.get("apps") or {}).get(app_id) or {})

        installed_ver = str(app_info.get("installed_version") or "?")
        latest_ver = str(app_info.get("latest_version") or installed_ver)
        last_audited = str(app_st.get("last_audited_version") or installed_ver)
        effective_target = str(target_version or latest_ver)

        from_ver = installed_ver if preview_latest else last_audited
        to_ver = effective_target if (preview_latest or mark_updated) else installed_ver

        cmd_diff: Optional[CadCommandDiff] = None
        cur_snapshot: Optional[Dict[str, Dict[str, Any]]] = None
        if app_id == "solidcraft" and not preview_latest and (not mark_updated or installed_ver == to_ver):
            cur_snapshot = get_raw_cli_commands_snapshot()
            prev_snapshot = app_st.get("command_catalog_snapshot") or {}
            cmd_diff = compute_solidcraft_command_diff(prev_snapshot, cur_snapshot, from_ver, to_ver)

        report = _deterministic_update_report(
            app_id,
            from_ver,
            to_ver,
            notes="",
            cmd_diff=cmd_diff,
            release_url=app_info.get("release_url"),
        )
        report.motor_ia_usado = "determinista:golden_check"

        is_port = _is_portable_app(app_id, app_st, app_st.get("github_cache"))
        if not preview_latest or (mark_updated and is_port):
            if mark_updated and is_port and to_ver and to_ver != "?":
                app_st["portable_updated_version"] = to_ver
            if from_ver and to_ver and from_ver != to_ver:
                app_st["last_pre_update_version"] = from_ver
            app_st["last_audited_version"] = to_ver
            if cur_snapshot:
                old_snap = app_st.get("command_catalog_snapshot")
                if isinstance(old_snap, dict) and old_snap and old_snap != cur_snapshot:
                    app_st["prev_command_catalog_snapshot"] = old_snap
                app_st["command_catalog_snapshot"] = cur_snapshot
            st_cur.setdefault("apps", {})[app_id] = app_st
            _save_state(work_dir, st_cur)
    else:
        # Paso B: Resumen de release notes y diff CLI (solo lectura)
        report = analyze_cad_update_with_ai(
            app_id,
            work_dir,
            prefer_local=prefer_local,
            preview_latest=preview_latest,
            mark_updated=mark_updated,
            target_version=target_version,
        )

    current_compiler_ok = bool(current_check.get("ok"))
    has_breaking = (
        report.recomendacion == "CAMBIO_URGENTE_BREAKING"
        or bool(report.command_diff and report.command_diff.gravity_used_impacted)
    )
    needs_coticraft_update = bool((not preview_latest) and (not current_compiler_ok or has_breaking))

    if preview_latest:
        skipped_reason = "preview_only"
    elif current_compiler_ok and not has_breaking:
        skipped_reason = "current_compiler_already_compatible"
    else:
        skipped_reason = "github_update_required"

    sandbox_meta: Dict[str, Any] = {
        "disabled": True,
        "skipped_reason": skipped_reason,
        "compatible_without_changes": bool(current_compiler_ok and not has_breaking),
        "verified_ok": current_compiler_ok,
        "has_changes": False,
        "current_compiler_ok": current_compiler_ok,
        "verification": current_check,
    }
    elapsed_s = round(time.time() - t0, 2)

    out = report.model_dump()
    out["sandbox"] = sandbox_meta
    out["auto_applied"] = False
    out["current_compiler_ok"] = current_compiler_ok
    out["pending_user_approval"] = False
    out["has_backup"] = False
    out["needs_coticraft_update"] = needs_coticraft_update
    out["certified_solidcraft_version"] = get_tested_solidcraft_version()
    out["elapsed_s"] = elapsed_s

    st_after = _load_state(work_dir)
    app_after = dict((st_after.get("apps") or {}).get(app_id) or {})
    app_after["last_report"] = out
    st_after.setdefault("apps", {})[app_id] = app_after
    _save_state(work_dir, st_after)
    return out

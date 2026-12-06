"""Detector y actualizador en 1 clic de CotiCraft desde GitHub Releases / rama main."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import ssl
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from ..config import hidden_subprocess_kwargs
from ..version import APP_NAME, get_app_version, get_github_repo

logger = logging.getLogger("coticraft.updater")

APP_UPDATE_STATE_FILE = ".app_update_state.json"
APP_INSTALLED_META_FILE = ".app_installed_meta.json"
CACHE_TTL_SECONDS = 1800.0  # 30 minutos

PROTECTED_REL_PATHS = frozenset({
    ".env",
    ".env.local",
    "config/ai_providers.json",
    "work",
    "logs",
    ".venv",
    ".git",
    "pruebas_cad",
    "sandbox_mitcad",
    "archivos de prueba (no son para generar plantillas constructivas)",
})

UPDATABLE_DIRS = (
    "src",
    "agents",
    "schemas",
    "scripts",
    "assets",
    "installer",
)

UPDATABLE_FILES = (
    "pyproject.toml",
    "requirements.txt",
    "VERSION",
    "README.md",
    ".env.example",
    "Lanzar CotiCraft.bat",
    "Detener CotiCraft.bat",
    "Instalar CotiCraft.bat",
    "Desinstalar CotiCraft.bat",
    "Publicar en GitHub.bat",
)


def _ssl_context() -> ssl.SSLContext:
    try:
        import truststore

        return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    except Exception:
        return ssl.create_default_context()


def _parse_version(v: str) -> tuple[int, ...]:
    cleaned = str(v or "").strip().lstrip("vV")
    nums = re.findall(r"\d+", cleaned.split("-", 1)[0])
    if not nums:
        return (0, 0, 0)
    return tuple(int(n) for n in nums[:4])


def _is_newer_version(remote: str, local: str) -> bool:
    r_parts = _parse_version(remote)
    l_parts = _parse_version(local)
    max_len = max(len(r_parts), len(l_parts))
    r_pad = r_parts + (0,) * (max_len - len(r_parts))
    l_pad = l_parts + (0,) * (max_len - len(l_parts))
    return r_pad > l_pad


def _http_get_text(url: str, timeout: float = 10.0) -> tuple[int, str]:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": f"{APP_NAME}-Updater/1.0",
            "Accept": "application/vnd.github+json",
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=_ssl_context()) as resp:
            return int(getattr(resp, "status", 200)), resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        return int(exc.code), exc.read().decode("utf-8", errors="replace") if exc.fp else ""


def _http_get_json(url: str, timeout: float = 10.0) -> tuple[int, Any]:
    code, raw = _http_get_text(url, timeout=timeout)
    if code >= 400:
        return code, None
    return code, json.loads(raw)


def _download_file(url: str, dest: Path, timeout: float = 60.0) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(
        url,
        headers={"User-Agent": f"{APP_NAME}-Updater/1.0"},
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout, context=_ssl_context()) as resp, dest.open("wb") as fh:
        shutil.copyfileobj(resp, fh)


def _get_local_git_commit(base_dir: Path) -> str:
    if not (base_dir / ".git").exists() or not shutil.which("git"):
        return ""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(base_dir),
            capture_output=True,
            text=True,
            timeout=5,
            **hidden_subprocess_kwargs(),
        )
        if res.returncode == 0:
            return res.stdout.strip()
    except Exception:
        pass
    return ""


def _read_installed_meta(work_dir: Path) -> dict[str, Any]:
    meta_path = work_dir / APP_INSTALLED_META_FILE
    if meta_path.is_file():
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {}


def _detect_install_mode(base_dir: Path) -> str:
    if (base_dir / ".git").exists() and shutil.which("git"):
        return "git"
    return "zip"


def _read_version_from_dir(base_dir: Path) -> str:
    vf = base_dir / "VERSION"
    if vf.is_file():
        val = vf.read_text(encoding="utf-8").strip().lstrip("vV")
        if val:
            return val
    return get_app_version()


def _file_sha256(path: Path) -> str:
    if not path.is_file():
        return ""
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def check_app_update(base_dir: Path, work_dir: Path, force: bool = False) -> Dict[str, Any]:
    """Comprueba en GitHub si existe una nueva versión de CotiCraft."""
    base_dir = Path(base_dir)
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    cache_path = work_dir / APP_UPDATE_STATE_FILE

    current_version = _read_version_from_dir(base_dir)
    repo = get_github_repo()
    install_mode = _detect_install_mode(base_dir)
    meta = _read_installed_meta(work_dir)
    local_commit = _get_local_git_commit(base_dir) or str(meta.get("commit_sha") or "")

    if not force and cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            checked_ts = float(cached.get("checked_ts", 0.0))
            if (time.time() - checked_ts) < CACHE_TTL_SECONDS and cached.get("repo") == repo:
                cached["current_version"] = current_version
                cached["install_mode"] = install_mode
                cached["update_available"] = bool(
                    _is_newer_version(str(cached.get("latest_version") or ""), current_version)
                    or (
                        cached.get("source") == "main_branch"
                        and cached.get("latest_commit")
                        and local_commit
                        and cached.get("latest_commit") != local_commit
                        and cached.get("update_available")
                    )
                )
                return cached
        except Exception:
            pass

    result: Dict[str, Any] = {
        "app": APP_NAME,
        "repo": repo,
        "current_version": current_version,
        "latest_version": current_version,
        "update_available": False,
        "install_mode": install_mode,
        "source": "none",
        "release_title": "",
        "release_notes": "",
        "release_url": f"https://github.com/{repo}",
        "published_at": "",
        "download_url": "",
        "installer_url": "",
        "latest_commit": "",
        "local_commit": local_commit,
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "checked_ts": time.time(),
        "check_error": None,
    }

    try:
        rel_url = f"https://api.github.com/repos/{repo}/releases/latest"
        code, rel_data = _http_get_json(rel_url, timeout=10.0)
        if code == 200 and isinstance(rel_data, dict):
            tag = str(rel_data.get("tag_name") or "").strip().lstrip("vV")
            latest_ver = tag or current_version
            assets = rel_data.get("assets") or []
            installer_url = ""
            zip_asset_url = ""
            for asset in assets:
                name = str(asset.get("name") or "").lower()
                dl = str(asset.get("browser_download_url") or "")
                if name.endswith(".exe") and "coticraft" in name:
                    installer_url = dl
                elif name.endswith(".zip") and "coticraft" in name:
                    zip_asset_url = dl

            result.update({
                "source": "github_release",
                "latest_version": latest_ver,
                "update_available": _is_newer_version(latest_ver, current_version),
                "release_title": str(rel_data.get("name") or f"{APP_NAME} v{latest_ver}"),
                "release_notes": str(rel_data.get("body") or "").strip(),
                "release_url": str(rel_data.get("html_url") or f"https://github.com/{repo}/releases"),
                "published_at": str(rel_data.get("published_at") or ""),
                "download_url": zip_asset_url or str(
                    rel_data.get("zipball_url") or f"https://github.com/{repo}/archive/refs/tags/v{latest_ver}.zip"
                ),
                "installer_url": installer_url,
            })
        elif code in (404, 403):
            # Fallback a rama main si aún no hay Releases publicados
            raw_ver_url = f"https://raw.githubusercontent.com/{repo}/main/VERSION"
            v_code, v_text = _http_get_text(raw_ver_url, timeout=8.0)
            remote_ver = v_text.strip().lstrip("vV") if v_code == 200 and v_text.strip() else current_version

            c_url = f"https://api.github.com/repos/{repo}/commits/main"
            c_code, c_data = _http_get_json(c_url, timeout=8.0)
            remote_sha = ""
            commit_msg = ""
            commit_date = ""
            commit_html = f"https://github.com/{repo}/tree/main"
            if c_code == 200 and isinstance(c_data, dict):
                remote_sha = str(c_data.get("sha") or "")
                c_inner = c_data.get("commit") or {}
                commit_msg = str(c_inner.get("message") or "").strip()
                commit_date = str(((c_inner.get("committer") or {}).get("date")) or "")
                commit_html = str(c_data.get("html_url") or commit_html)

            if v_code >= 400 and c_code >= 400:
                result["check_error"] = (
                    f"No se pudo consultar el repositorio {repo} en GitHub (HTTP {v_code}/{c_code})."
                )
            else:
                ver_newer = _is_newer_version(remote_ver, current_version)
                sha_newer = bool(
                    remote_sha
                    and local_commit
                    and remote_sha != local_commit
                    and not _is_newer_version(current_version, remote_ver)
                )
                # En modo git, evitar marcar update si el commit remoto ya es ancestro del HEAD local
                if sha_newer and install_mode == "git":
                    try:
                        chk = subprocess.run(
                            ["git", "merge-base", "--is-ancestor", remote_sha, "HEAD"],
                            cwd=str(base_dir),
                            capture_output=True,
                            timeout=4,
                            **hidden_subprocess_kwargs(),
                        )
                        if chk.returncode == 0:
                            sha_newer = False
                    except Exception:
                        pass

                result.update({
                    "source": "main_branch",
                    "latest_version": remote_ver,
                    "latest_commit": remote_sha,
                    "update_available": ver_newer or sha_newer,
                    "release_title": f"{APP_NAME} v{remote_ver} (main)",
                    "release_notes": commit_msg or "Actualización disponible en la rama principal de GitHub.",
                    "release_url": commit_html,
                    "published_at": commit_date,
                    "download_url": f"https://github.com/{repo}/archive/refs/heads/main.zip",
                })
        else:
            result["check_error"] = f"GitHub API respondió HTTP {code}."
    except Exception as exc:
        result["check_error"] = f"No se pudo comprobar actualizaciones: {exc}"

    try:
        cache_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass
    return result


def _is_protected_rel(rel_posix: str) -> bool:
    norm = rel_posix.strip("/").lower()
    if not norm:
        return False
    first = norm.split("/", 1)[0]
    if norm in PROTECTED_REL_PATHS or first in PROTECTED_REL_PATHS:
        return True
    if first == ".env" or norm.startswith(".env.") and norm != ".env.example":
        return True
    return False


def _copy_update_tree(src_root: Path, dst_root: Path) -> list[str]:
    copied: list[str] = []
    for dname in UPDATABLE_DIRS:
        sdir = src_root / dname
        if not sdir.is_dir():
            continue
        for root_str, dirs, files in os.walk(sdir):
            root_p = Path(root_str)
            rel_dir = root_p.relative_to(src_root).as_posix()
            # Evitar __pycache__ y rutas protegidas
            dirs[:] = [
                d for d in dirs
                if d != "__pycache__" and not _is_protected_rel(f"{rel_dir}/{d}")
            ]
            for fname in files:
                if fname.endswith((".pyc", ".pyo")):
                    continue
                rel_file = f"{rel_dir}/{fname}"
                if _is_protected_rel(rel_file):
                    continue
                src_file = root_p / fname
                dst_file = dst_root / rel_file
                dst_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_file, dst_file)
                copied.append(rel_file)

    for fname in UPDATABLE_FILES:
        if _is_protected_rel(fname):
            continue
        sfile = src_root / fname
        if sfile.is_file():
            dfile = dst_root / fname
            dfile.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(sfile, dfile)
            copied.append(fname)
    return copied


def _update_windows_uninstall_version(new_version: str) -> None:
    if os.name != "nt":
        return
    try:
        import winreg

        reg_path = r"Software\Microsoft\Windows\CurrentVersion\Uninstall\CotiCraft"
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, reg_path, 0, winreg.KEY_SET_VALUE) as key:
            winreg.SetValueEx(key, "DisplayVersion", 0, winreg.REG_SZ, new_version)
    except Exception:
        pass


def apply_app_update(
    base_dir: Path,
    work_dir: Path,
    download_url: Optional[str] = None,
    target_version: Optional[str] = None,
) -> Dict[str, Any]:
    """Aplica la actualización de CotiCraft en 1 clic preservando .env, API keys y work/."""
    base_dir = Path(base_dir)
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    previous_version = _read_version_from_dir(base_dir)
    req_before = _file_sha256(base_dir / "requirements.txt")
    install_mode = _detect_install_mode(base_dir)

    latest_commit = ""
    source_url = (download_url or "").strip()
    resolved_target_ver = (target_version or "").strip().lstrip("vV")

    if install_mode == "git":
        st = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(base_dir),
            capture_output=True,
            text=True,
            timeout=10,
            **hidden_subprocess_kwargs(),
        )
        if st.returncode != 0:
            return {"ok": False, "error": f"No se pudo verificar el estado de Git: {st.stderr.strip()}"}
        if st.stdout.strip():
            return {
                "ok": False,
                "error": (
                    "Hay cambios locales sin guardar en Git. Haz commit o stash antes de "
                    "actualizar automáticamente para no perder tu trabajo."
                ),
            }
        fetch = subprocess.run(
            ["git", "fetch", "origin", "--tags"],
            cwd=str(base_dir),
            capture_output=True,
            text=True,
            timeout=60,
            **hidden_subprocess_kwargs(),
        )
        if fetch.returncode != 0:
            return {"ok": False, "error": f"Error al consultar GitHub: {fetch.stderr.strip()}"}

        pull = subprocess.run(
            ["git", "pull", "--ff-only", "origin", "main"],
            cwd=str(base_dir),
            capture_output=True,
            text=True,
            timeout=90,
            **hidden_subprocess_kwargs(),
        )
        if pull.returncode != 0:
            return {"ok": False, "error": f"No se pudo aplicar git pull: {pull.stderr.strip()}"}
        latest_commit = _get_local_git_commit(base_dir)
    else:
        if not source_url:
            info = check_app_update(base_dir, work_dir, force=True)
            if info.get("check_error"):
                return {"ok": False, "error": info["check_error"]}
            source_url = str(info.get("download_url") or "").strip()
            resolved_target_ver = resolved_target_ver or str(info.get("latest_version") or "")
            latest_commit = str(info.get("latest_commit") or "")

        if not source_url:
            return {"ok": False, "error": "No se encontró URL de descarga para la actualización."}

        tmp_root = work_dir / "_update_tmp"
        if tmp_root.exists():
            shutil.rmtree(tmp_root, ignore_errors=True)
        tmp_root.mkdir(parents=True, exist_ok=True)
        zip_path = tmp_root / "update.zip"
        extract_dir = tmp_root / "extracted"

        try:
            _download_file(source_url, zip_path, timeout=90.0)
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(extract_dir)

            # Los ZIP de GitHub suelen envolver todo en una carpeta raíz <repo>-<ref>/
            children = [p for p in extract_dir.iterdir()]
            if len(children) == 1 and children[0].is_dir() and not (extract_dir / "src").is_dir():
                src_root = children[0]
            else:
                src_root = extract_dir

            if not (src_root / "src").is_dir():
                return {"ok": False, "error": "El paquete descargado no contiene la estructura válida de CotiCraft (src/)."}

            _copy_update_tree(src_root, base_dir)
        except Exception as exc:
            return {"ok": False, "error": f"Error descargando o extrayendo actualización: {exc}"}
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)

    new_version = _read_version_from_dir(base_dir) or resolved_target_ver or previous_version
    req_after = _file_sha256(base_dir / "requirements.txt")
    requirements_updated = False
    if req_after and req_after != req_before and (base_dir / "requirements.txt").is_file():
        pip_res = subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-r",
                str(base_dir / "requirements.txt"),
                "--quiet",
                "--no-warn-script-location",
            ],
            cwd=str(base_dir),
            capture_output=True,
            text=True,
            timeout=180,
            **hidden_subprocess_kwargs(),
        )
        requirements_updated = pip_res.returncode == 0
        if pip_res.returncode != 0:
            logger.warning(f"[AppUpdater] pip install falló: {pip_res.stderr}")

    meta_payload = {
        "version": new_version,
        "commit_sha": latest_commit,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "source_url": source_url,
    }
    try:
        (work_dir / APP_INSTALLED_META_FILE).write_text(
            json.dumps(meta_payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    except Exception:
        pass

    _update_windows_uninstall_version(new_version)

    # Limpiar caché de actualización para reflejar el nuevo estado inmediatamente
    try:
        (work_dir / APP_UPDATE_STATE_FILE).unlink(missing_ok=True)
    except Exception:
        pass

    return {
        "ok": True,
        "install_mode": install_mode,
        "previous_version": previous_version,
        "new_version": new_version,
        "requirements_updated": requirements_updated,
        "restart_required": True,
        "message": f"CotiCraft actualizado correctamente a v{new_version}. Reiniciando servidor...",
    }

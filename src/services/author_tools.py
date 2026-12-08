"""Herramientas exclusivas del entorno de desarrollo del autor (protegidas por detección de repo Git)."""
from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List

from ..ai.provider_registry import provider_registry
from ..compiler.solidcraft_catalog import get_installed_solidcraft_version
from ..config import hidden_subprocess_kwargs
from ..version import (
    get_app_version,
    get_github_repo,
    get_tested_solidcraft_version,
)
from .cad_update_advisor import (
    CAD_APPS_META,
    _fetch_combined_release_notes,
    check_cad_updates,
    get_sandbox_patch_status,
)

_SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+(?:[-+][A-Za-z0-9._-]+)?$")


def is_author_workspace(base_dir: Path) -> bool:
    """Devuelve True únicamente si se ejecuta desde el repositorio Git local del autor (nunca en PCs instalados)."""
    root = Path(base_dir)
    if not (root / ".git").is_dir():
        return False
    if os.getenv("COTICRAFT_AUTHOR_MODE", "").strip().lower() in ("1", "true", "yes"):
        return True
    try:
        proc = subprocess.run(
            ["git", "remote", "get-url", "origin"],
            cwd=str(root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=3,
            **hidden_subprocess_kwargs(),
        )
        if proc.returncode == 0:
            url = (proc.stdout or "").strip().lower()
            if "josearh/coticraft" in url or bool(url):
                return True
    except Exception:
        return False
    return False


def _bump_patch_version(ver: str) -> str:
    clean = str(ver or "").strip().lstrip("vV")
    m = re.match(r"^(\d+)\.(\d+)\.(\d+)(.*)$", clean)
    if not m:
        return clean or "1.0.1"
    return f"{int(m.group(1))}.{int(m.group(2))}.{int(m.group(3)) + 1}"


def get_author_git_status(base_dir: Path) -> Dict[str, Any]:
    """Obtiene versión actual, sugerida, rama Git y cambios pendientes para publicación."""
    root = Path(base_dir)
    current_ver = get_app_version()
    repo = get_github_repo()
    branch = "main"
    pending_files: List[str] = []

    try:
        p_branch = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=str(root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=5,
            **hidden_subprocess_kwargs(),
        )
        if p_branch.returncode == 0 and p_branch.stdout.strip():
            branch = p_branch.stdout.strip()
    except Exception:
        pass

    try:
        p_st = subprocess.run(
            ["git", "status", "--short"],
            cwd=str(root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=5,
            **hidden_subprocess_kwargs(),
        )
        if p_st.returncode == 0:
            pending_files = [ln.rstrip() for ln in p_st.stdout.splitlines() if ln.strip()]
    except Exception:
        pass

    return {
        "current_version": current_ver,
        "suggested_next_version": _bump_patch_version(current_ver),
        "solidcraft_tested_version": get_tested_solidcraft_version(),
        "solidcraft_installed_version": get_installed_solidcraft_version(),
        "branch": branch,
        "pending_files": pending_files,
        "github_repo": repo,
        "releases_url": f"https://github.com/{repo}/releases",
        "actions_url": f"https://github.com/{repo}/actions",
    }


def certify_solidcraft_version(base_dir: Path, new_version: str) -> Dict[str, Any]:
    """Actualiza `SOLIDCRAFT_TESTED_VERSION` en `src/version.py` tras validar compatibilidad."""
    clean = str(new_version or "").strip().lstrip("vV")
    if not _SEMVER_RE.match(clean):
        raise ValueError(f"Versión SolidCraft inválida '{new_version}'. Usa formato X.Y.Z (ej. 0.58.0).")

    ver_file = Path(base_dir) / "src" / "version.py"
    if not ver_file.is_file():
        raise FileNotFoundError(f"No se encontró {ver_file}")

    txt = ver_file.read_text(encoding="utf-8")
    updated, n = re.subn(
        r'(?m)^SOLIDCRAFT_TESTED_VERSION\s*=\s*"[^"]*"',
        f'SOLIDCRAFT_TESTED_VERSION = "{clean}"',
        txt,
    )
    if n == 0:
        raise ValueError("No se encontró `SOLIDCRAFT_TESTED_VERSION` en src/version.py")
    ver_file.write_text(updated, encoding="utf-8")

    try:
        from .. import version as _ver_mod
        _ver_mod.SOLIDCRAFT_TESTED_VERSION = clean
    except Exception:
        pass

    return {"ok": True, "certified_solidcraft_version": clean}


def publish_release_to_github(
    base_dir: Path,
    version: str,
    commit_message: str = "",
) -> Dict[str, Any]:
    """Ejecuta `scripts/publish_release.ps1` de forma no interactiva para publicar en GitHub."""
    clean_ver = str(version or "").strip().lstrip("vV")
    if not _SEMVER_RE.match(clean_ver):
        raise ValueError(f"Versión inválida '{version}'. Usa formato X.Y.Z (ej. 1.0.3).")

    root = Path(base_dir)
    script = root / "scripts" / "publish_release.ps1"
    if not script.is_file():
        raise FileNotFoundError(f"No se encontró {script}")

    msg = str(commit_message or "").strip() or f"Release CotiCraft v{clean_ver}"
    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"

    proc = subprocess.run(
        [
            "powershell.exe",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(script),
            "-Version",
            clean_ver,
            "-CommitMessage",
            msg,
        ],
        cwd=str(root),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=180,
        **hidden_subprocess_kwargs(),
    )
    repo = get_github_repo()
    combined_out = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()[-6000:]
    return {
        "ok": proc.returncode == 0,
        "version": clean_ver,
        "returncode": proc.returncode,
        "output": combined_out,
        "releases_url": f"https://github.com/{repo}/releases",
        "actions_url": f"https://github.com/{repo}/actions",
    }


def get_author_compiler_overview(base_dir: Path, work_dir: Path) -> Dict[str, Any]:
    """Recopila versión certificada vs instalada, notas intermedias, estado sandbox y modelos conectados."""
    certified = get_tested_solidcraft_version()
    installed = get_installed_solidcraft_version()
    upd = check_cad_updates(Path(work_dir), force=False)
    sc = (upd.get("apps") or {}).get("solidcraft") or {}
    target_ver = installed or sc.get("latest_version") or certified
    sb_status = get_sandbox_patch_status(Path(work_dir))

    intermediate_notes = ""
    try:
        intermediate_notes = _fetch_combined_release_notes(
            CAD_APPS_META["solidcraft"]["repo"],
            certified,
            target_ver,
        )
    except Exception:
        intermediate_notes = ""
    if not intermediate_notes:
        intermediate_notes = str(sc.get("release_notes") or "")

    ui_state = provider_registry.get_state_for_ui()
    available_models: List[Dict[str, Any]] = []
    for item in ui_state.get("unified_models") or []:
        if not item.get("enabled"):
            continue
        if not item.get("has_key") and not item.get("is_local"):
            continue
        is_paid = bool(item.get("is_paid"))
        is_local = bool(item.get("is_local"))
        tag = "Paga" if is_paid else ("Local" if is_local else "Gratis")
        available_models.append({
            "id": item["id"],
            "label": f"{item.get('provider_name') or item.get('provider_id')}: {item.get('model')} ({tag})",
            "is_paid": is_paid,
            "is_local": is_local,
        })
    available_models.sort(key=lambda m: (0 if m["is_paid"] else (2 if m["is_local"] else 1), m["id"]))

    return {
        "certified_version": certified,
        "installed_version": installed,
        "latest_version": sc.get("latest_version"),
        "intermediate_notes": intermediate_notes[:12000],
        "sandbox_status": sb_status,
        "available_models": available_models,
    }

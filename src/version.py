"""Información centralizada de versión y marca de CotiCraft."""
from __future__ import annotations

import os
from pathlib import Path

APP_NAME = "CotiCraft"
DEFAULT_GITHUB_REPO = "JoseArH/CotiCraft"
SOLIDCRAFT_TESTED_VERSION = "0.58.0"
BASE_DIR = Path(__file__).resolve().parent.parent


def get_tested_solidcraft_version() -> str:
    """Devuelve la última versión de SolidCraft certificada oficialmente con este release."""
    return SOLIDCRAFT_TESTED_VERSION


def get_app_version() -> str:
    """Lee la versión actual desde el archivo VERSION en la raíz del proyecto."""
    version_file = BASE_DIR / "VERSION"
    try:
        if version_file.exists():
            raw = version_file.read_text(encoding="utf-8").strip()
            if raw:
                return raw.lstrip("vV")
    except Exception:
        pass
    return "1.0.0"


def get_github_repo() -> str:
    """Devuelve el repositorio GitHub (owner/repo) configurado para actualizaciones."""
    return os.getenv("COTICRAFT_GITHUB_REPO", DEFAULT_GITHUB_REPO).strip() or DEFAULT_GITHUB_REPO

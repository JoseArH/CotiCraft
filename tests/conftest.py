import importlib.util
import os
import sys
from pathlib import Path

_staged_compiler = os.getenv("COTICRAFT_STAGED_COMPILER_PATH", "").strip()
if _staged_compiler:
    _staged_path = Path(_staged_compiler)
    if _staged_path.is_file():
        import src.compiler  # noqa: F401
        _spec = importlib.util.spec_from_file_location("src.compiler.semantic_cad_compiler", _staged_path)
        if _spec and _spec.loader:
            _mod = importlib.util.module_from_spec(_spec)
            sys.modules["src.compiler.semantic_cad_compiler"] = _mod
            _spec.loader.exec_module(_mod)

import pytest

from src.config import settings


@pytest.fixture(autouse=True)
def _disable_local_stage2_fallback_by_default(monkeypatch):
    """Evita que los tests llamen al Ollama real como respaldo de Etapa 2 (los tests específicos lo reactivan)."""
    monkeypatch.setattr(settings, "local_stage2_fallback_enabled", False, raising=False)
    yield


@pytest.fixture(autouse=True)
def _isolate_provider_registry(tmp_path, monkeypatch):
    """Aísla `provider_registry` en tests para no leer ni modificar `config/ai_providers.json` real del usuario."""
    from src.ai import provider_registry as pr_mod

    isolated = pr_mod.ProviderRegistry(registry_path=tmp_path / "_isolated_ai_providers.json")
    monkeypatch.setattr(pr_mod, "provider_registry", isolated)
    yield

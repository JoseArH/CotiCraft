"""Pruebas para herramientas exclusivas del autor (compilador + GitHub publish) y notificación de actualización."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from src.services import author_tools as at
from src.services import cad_update_advisor as adv
import src.web.app as web_app


def test_is_author_workspace_detection(tmp_path: Path):
    # Carpeta instalada sin .git -> False
    assert at.is_author_workspace(tmp_path) is False
    # Repositorio local del proyecto con .git -> True
    assert at.is_author_workspace(Path(__file__).resolve().parent.parent) is True


def test_author_endpoints_return_403_for_end_users(monkeypatch):
    monkeypatch.setattr(at, "is_author_workspace", lambda base_dir: False)
    client = TestClient(web_app.app)

    r_h = client.get("/api/health")
    assert r_h.status_code == 200
    assert r_h.json().get("is_author_mode") is False

    for method, url in (
        ("GET", "/api/author/compiler/status"),
        ("POST", "/api/author/compiler/golden-check"),
        ("POST", "/api/author/compiler/patch"),
        ("POST", "/api/author/compiler/apply"),
        ("POST", "/api/author/compiler/rollback"),
        ("POST", "/api/author/compiler/certify"),
        ("GET", "/api/author/github/status"),
        ("POST", "/api/author/github/publish"),
    ):
        resp = client.get(url) if method == "GET" else client.post(url, json={})
        assert resp.status_code == 403, f"Esperado 403 en {method} {url}, recibido {resp.status_code}"


def test_certify_solidcraft_version_updates_version_file(tmp_path: Path, monkeypatch):
    from src import version as ver_mod

    monkeypatch.setattr(ver_mod, "SOLIDCRAFT_TESTED_VERSION", ver_mod.SOLIDCRAFT_TESTED_VERSION)
    ver_dir = tmp_path / "src"
    ver_dir.mkdir(parents=True)
    ver_file = ver_dir / "version.py"
    ver_file.write_text('APP_NAME = "CotiCraft"\nSOLIDCRAFT_TESTED_VERSION = "0.57.0"\n', encoding="utf-8")

    res = at.certify_solidcraft_version(tmp_path, "v0.58.1")
    assert res == {"ok": True, "certified_solidcraft_version": "0.58.1"}
    assert 'SOLIDCRAFT_TESTED_VERSION = "0.58.1"' in ver_file.read_text(encoding="utf-8")


def test_prepare_compiler_patch_sandbox_uses_explicit_model_and_thinking(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(adv, "check_cad_updates", lambda wd, force=False: {"apps": {"solidcraft": {"installed_version": "0.58.0", "release_notes": "notes"}}})
    monkeypatch.setattr(adv, "get_raw_cli_commands_snapshot", lambda: {"sheet.flange": {"enabled": True, "params": "{height}"}})
    monkeypatch.setattr(adv, "_fetch_combined_release_notes", lambda repo, f, t: "Release 0.58.0")
    monkeypatch.setattr(adv, "_verify_staged_compiler", lambda staged, wd, **kw: (True, {"details": ["ok"]}))
    monkeypatch.setattr(
        adv,
        "_invoke_with_preferred_maintainers",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("No debe usar SenseNova fallback cuando se elige model_id")),
    )

    from src import ai as ai_pkg
    from src.ai.provider_registry import provider_registry

    captured = {}

    class _FakeExplicitProv:
        def generate_structured(self, prompt, response_model, system_prompt="", temperature=0.1, thinking_level=None):
            captured["thinking_level"] = thinking_level
            return adv.CompilerPatchProposal(
                compatible_without_changes=True,
                resumen_tecnico="Compatible sin cambios.",
                edits=[],
            )

    monkeypatch.setattr(
        provider_registry,
        "resolve_model_config",
        lambda cid: {"driver": "gemini", "model": "gemini-3.7-flash", "base_url": "", "api_key": "fake-key", "is_local": False}
        if cid == "gemini_paid:gemini-3.7-flash"
        else None,
    )
    monkeypatch.setattr(
        ai_pkg,
        "_build_provider",
        lambda drv, mod, url, key, tracking_id="": SimpleNamespace(
            **{"generate_structured": _FakeExplicitProv().generate_structured}
        )
        if captured.setdefault("tracking_id", tracking_id) == "gemini_paid:gemini-3.7-flash"
        else None,
    )

    meta = adv.prepare_compiler_patch_sandbox(
        "solidcraft",
        tmp_path,
        max_attempts=1,
        model_id="gemini_paid:gemini-3.7-flash",
        thinking_level="high",
    )
    assert captured["tracking_id"] == "gemini_paid:gemini-3.7-flash"
    assert captured["thinking_level"] == "high"
    assert meta["motor_ia_usado"] == "gemini_paid:gemini-3.7-flash"
    assert meta["verified_ok"] is True


def test_ui_includes_hidden_author_controls_and_corner_update_toast():
    html = TestClient(web_app.app).get("/").text
    assert 'id="authorCompilerBtn"' in html
    assert 'id="authorPublishBtn"' in html
    assert 'id="authorCompilerModal"' in html
    assert 'id="authorPublishModal"' in html
    assert 'id="appUpdateCornerToast"' in html
    assert "Actualizar a la nueva versión" in html

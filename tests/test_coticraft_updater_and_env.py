from __future__ import annotations

import io
import json
import subprocess
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient

from src.services import app_updater
from src.version import get_app_version
from src.web import app as web_app


def test_get_app_version_reads_root_version_file():
    ver = get_app_version()
    root_ver = (Path(__file__).resolve().parent.parent / "VERSION").read_text(encoding="utf-8").strip()
    assert ver == root_ver


def test_check_app_update_detects_github_release(tmp_path, monkeypatch):
    base_dir = tmp_path / "app"
    work_dir = base_dir / "work"
    base_dir.mkdir(parents=True)
    (base_dir / "VERSION").write_text("1.0.0\n", encoding="utf-8")

    def fake_get_json(url: str, timeout: float = 10.0):
        assert "/releases/latest" in url
        return 200, {
            "tag_name": "v1.2.0",
            "name": "CotiCraft v1.2.0",
            "body": "- Nuevo soporte de chapa\n- Correcciones",
            "html_url": "https://github.com/JoseArH/CotiCraft/releases/tag/v1.2.0",
            "published_at": "2026-12-06T12:00:00Z",
            "zipball_url": "https://example.com/coticraft-v1.2.0.zip",
            "assets": [
                {
                    "name": "CotiCraft-Setup-v1.2.0.exe",
                    "browser_download_url": "https://example.com/CotiCraft-Setup-v1.2.0.exe",
                }
            ],
        }

    monkeypatch.setattr(app_updater, "_http_get_json", fake_get_json)

    info = app_updater.check_app_update(base_dir, work_dir, force=True)
    assert info["update_available"] is True
    assert info["current_version"] == "1.0.0"
    assert info["latest_version"] == "1.2.0"
    assert info["source"] == "github_release"
    assert info["installer_url"] == "https://example.com/CotiCraft-Setup-v1.2.0.exe"


def test_check_app_update_falls_back_to_main_branch_on_404(tmp_path, monkeypatch):
    base_dir = tmp_path / "app"
    work_dir = base_dir / "work"
    base_dir.mkdir(parents=True)
    (base_dir / "VERSION").write_text("1.0.0\n", encoding="utf-8")

    def fake_get_json(url: str, timeout: float = 10.0):
        if "/releases/latest" in url:
            return 404, None
        if "/commits/main" in url:
            return 200, {
                "sha": "abc123456789",
                "html_url": "https://github.com/JoseArH/CotiCraft/commit/abc123456789",
                "commit": {"message": "Mejora en CotiCraft", "committer": {"date": "2026-12-06T12:00:00Z"}},
            }
        return 404, None

    def fake_get_text(url: str, timeout: float = 10.0):
        if url.endswith("/VERSION"):
            return 200, "1.1.0\n"
        return 404, ""

    monkeypatch.setattr(app_updater, "_http_get_json", fake_get_json)
    monkeypatch.setattr(app_updater, "_http_get_text", fake_get_text)

    info = app_updater.check_app_update(base_dir, work_dir, force=True)
    assert info["update_available"] is True
    assert info["source"] == "main_branch"
    assert info["latest_version"] == "1.1.0"
    assert info["download_url"].endswith("/archive/refs/heads/main.zip")


def test_apply_app_update_zip_preserves_env_and_work(tmp_path, monkeypatch):
    base_dir = tmp_path / "CotiCraft"
    work_dir = base_dir / "work"
    (base_dir / "src").mkdir(parents=True)
    (base_dir / "config").mkdir(parents=True)
    (work_dir / "job_001").mkdir(parents=True)

    (base_dir / "VERSION").write_text("1.0.0\n", encoding="utf-8")
    (base_dir / "requirements.txt").write_text("fastapi>=0.110.0\n", encoding="utf-8")
    (base_dir / "src" / "hello.py").write_text("VAL = 1\n", encoding="utf-8")
    (base_dir / ".env").write_text("GEMINI_API_KEY=SECRET_DO_NOT_TOUCH\n", encoding="utf-8")
    (base_dir / "config" / "ai_providers.json").write_text('{"keep": true}', encoding="utf-8")
    (work_dir / "job_001" / "model.txt").write_text("user_project_data", encoding="utf-8")

    # Construir un ZIP sintético como el que entrega GitHub
    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w") as zf:
        zf.writestr("CotiCraft-main/VERSION", "1.3.0\n")
        zf.writestr("CotiCraft-main/requirements.txt", "fastapi>=0.110.0\n")
        zf.writestr("CotiCraft-main/src/hello.py", "VAL = 2\n")
        zf.writestr("CotiCraft-main/.env", "GEMINI_API_KEY=SHOULD_NOT_OVERWRITE\n")
        zf.writestr("CotiCraft-main/config/ai_providers.json", '{"overwrite": false}')

    def fake_download(url: str, dest: Path, timeout: float = 60.0):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(zip_buf.getvalue())

    monkeypatch.setattr(app_updater, "_download_file", fake_download)
    monkeypatch.setattr(app_updater, "_update_windows_uninstall_version", lambda v: None)

    res = app_updater.apply_app_update(
        base_dir,
        work_dir,
        download_url="https://example.com/update.zip",
        target_version="1.3.0",
    )
    assert res["ok"] is True
    assert res["previous_version"] == "1.0.0"
    assert res["new_version"] == "1.3.0"
    assert (base_dir / "VERSION").read_text(encoding="utf-8").strip() == "1.3.0"
    assert (base_dir / "src" / "hello.py").read_text(encoding="utf-8").strip() == "VAL = 2"
    # Archivos protegidos intactos
    assert "SECRET_DO_NOT_TOUCH" in (base_dir / ".env").read_text(encoding="utf-8")
    assert json.loads((base_dir / "config" / "ai_providers.json").read_text(encoding="utf-8")) == {"keep": True}
    assert (work_dir / "job_001" / "model.txt").read_text(encoding="utf-8") == "user_project_data"


def test_health_and_ui_rebranded_to_coticraft():
    client = TestClient(web_app.app)
    h = client.get("/api/health")
    assert h.status_code == 200
    data = h.json()
    assert data["app"] == "CotiCraft"
    assert data["version"] == get_app_version()
    assert "env_status" in data

    html = client.get("/").text
    assert "<title>CotiCraft" in html
    assert 'id="appUpdateBtn"' in html
    assert 'id="appUpdateModal"' in html
    assert 'id="envFileInput"' in html
    assert "data:image/svg+xml" in html


def test_import_env_endpoint_isolated(tmp_path, monkeypatch):
    fake_base = tmp_path / "repo"
    fake_work = fake_base / "work"
    fake_base.mkdir(parents=True)
    fake_work.mkdir(parents=True)
    monkeypatch.setattr(web_app, "BASE_DIR", fake_base)
    monkeypatch.setattr(web_app, "WORK_DIR", fake_work)

    # Aislar variables de entorno modificadas por reload_settings_from_env
    from src import config as cfg_mod

    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setattr(cfg_mod.settings, "gemini_api_key", "")

    client = TestClient(web_app.app)
    env_bytes = b"GEMINI_API_KEY=AIzaSyDUMMYTESTKEY1234567890123456789012\nCOTICRAFT_GITHUB_REPO=JoseArH/CotiCraft\n"
    r = client.post(
        "/api/config/import-env",
        files={"file": ("CotiCraft-claves.env", env_bytes, "text/plain")},
    )
    assert r.status_code == 200
    payload = r.json()
    assert payload["ok"] is True
    assert payload["keys_loaded"] == 2
    assert (fake_base / ".env").is_file()
    assert payload["env_status"]["has_env_file"] is True
    assert payload["env_status"]["missing_keys"] is False


def test_check_secrets_script_passes_on_repo_and_catches_leak(tmp_path):
    from scripts import check_secrets

    assert check_secrets.scan_repository() == []

    fake_repo = tmp_path / "fake_repo"
    fake_repo.mkdir()
    subprocess.run(["git", "init"], cwd=str(fake_repo), check=True, capture_output=True)
    (fake_repo / ".env").write_text("GEMINI_API_KEY=secret\n", encoding="utf-8")
    subprocess.run(["git", "add", "-f", ".env"], cwd=str(fake_repo), check=True, capture_output=True)
    findings = check_secrets.scan_repository(fake_repo)
    assert any(".env" in f for f in findings)

    # También debe detectar claves reales pegadas en archivos fuente
    fake_leak_repo = tmp_path / "fake_leak_repo"
    fake_leak_repo.mkdir()
    subprocess.run(["git", "init"], cwd=str(fake_leak_repo), check=True, capture_output=True)
    synthetic_key = "AIzaSy" + "A1B2C3D4E5F6G7H8I9J0K1L2M3N4O5P6Q7"
    (fake_leak_repo / "leak.py").write_text(f"API_KEY = '{synthetic_key}'\n", encoding="utf-8")
    subprocess.run(["git", "add", "leak.py"], cwd=str(fake_leak_repo), check=True, capture_output=True)
    leak_findings = check_secrets.scan_repository(fake_leak_repo)
    assert any("leak.py" in f for f in leak_findings)

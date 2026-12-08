from __future__ import annotations

from pathlib import Path
from fastapi.testclient import TestClient

from src.services import cad_update_advisor as adv
from src.services import tray_icon
from src.web import app as web_app


def test_should_enable_tray_is_disabled_under_pytest():
    assert tray_icon.should_enable_tray() is False


def test_full_sync_skip_ai_uses_golden_check_without_calling_ai(tmp_path, monkeypatch):
    work_dir = tmp_path / "work"
    work_dir.mkdir(parents=True)

    monkeypatch.setattr(web_app, "WORK_DIR", work_dir)
    monkeypatch.setattr(
        adv,
        "run_golden_compiler_check",
        lambda wd: {"ok": True, "details": ["golden ok"]},
    )
    monkeypatch.setattr(adv, "refresh_solidcraft_catalog", lambda: None)
    monkeypatch.setattr(adv, "get_raw_cli_commands_snapshot", lambda: {"sheet.flange": {"enabled": True}})
    monkeypatch.setattr(
        adv,
        "check_cad_updates",
        lambda wd, force=False: {
            "checked_at": "2026-12-08T00:00:00Z",
            "apps": {
                "solidcraft": {
                    "app_id": "solidcraft",
                    "display_name": "SolidCraft",
                    "installed": True,
                    "installed_version": "0.58.0",
                    "latest_version": "0.58.0",
                    "update_available": False,
                    "recently_updated": False,
                    "last_audited_version": "0.58.0",
                    "release_url": "https://github.com/tangency-labs/solidcraft/releases",
                }
            },
            "any_update_available": False,
            "any_recently_updated": False,
            "last_reports": {},
        },
    )

    def _forbid_ai(*args, **kwargs):
        raise AssertionError("No debe llamarse analyze_cad_update_with_ai cuando skip_ai=True")

    monkeypatch.setattr(adv, "analyze_cad_update_with_ai", _forbid_ai)

    client = TestClient(web_app.app)
    res = client.post(
        "/api/cad/updates/full-sync",
        json={"app_id": "solidcraft", "skip_ai": True},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["motor_ia_usado"] == "determinista:golden_check"
    assert isinstance(data["current_compiler_ok"], bool)
    assert data["current_compiler_ok"] is True


def test_ui_contains_simplified_solidcraft_and_fixed_corner_toast():
    client = TestClient(web_app.app)
    html = client.get("/").text
    assert "SolidCraft: al día" in html
    assert "has-corner-update-toast" in html
    assert "openAppUpdateModal(true)" in html
    assert 'id="appUpdateCornerToast"' in html
    assert "CAD actualizado · Auditar" not in html


def test_server_stop_endpoint_calls_tray_cleanup(monkeypatch):
    called = {"stop_tray": 0, "sched": 0}
    monkeypatch.setattr(web_app, "_stop_tray_if_running", lambda: called.__setitem__("stop_tray", called["stop_tray"] + 1))

    def _fake_sched(delay_s: float = 0.25) -> int:
        called["sched"] += 1
        return 9999

    monkeypatch.setattr(web_app, "_schedule_server_stop", _fake_sched)
    client = TestClient(web_app.app)
    res = client.post("/api/server/stop")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "stopping"
    assert data["pid"] == 9999
    assert called["stop_tray"] == 1
    assert called["sched"] == 1

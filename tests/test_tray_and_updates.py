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


def test_window_state_persistence_and_browser_args(tmp_path):
    work_dir = tmp_path / "work"
    profile_dir = work_dir / "app_profile"

    # Default sin archivo
    assert tray_icon.load_window_state(work_dir) == {}
    default_args = tray_icon.build_browser_window_args("http://127.0.0.1:8000", profile_dir, work_dir)
    assert "--window-size=1400,900" in default_args
    assert "--start-maximized" not in default_args

    # Guardar tamaño y posición normal (con clamping)
    saved = tray_icon.save_window_state(
        work_dir,
        {"maximized": False, "width": 1680, "height": 980, "x": 45, "y": 30},
    )
    assert saved == {"maximized": False, "width": 1680, "height": 980, "x": 45, "y": 30}
    assert tray_icon.load_window_state(work_dir) == saved

    sized_args = tray_icon.build_browser_window_args("http://127.0.0.1:8000", profile_dir, work_dir)
    assert "--window-size=1680,980" in sized_args
    assert "--window-position=45,30" in sized_args
    assert "--start-maximized" not in sized_args

    # Maximizada preserva el último tamaño no maximizado conocido
    saved_max = tray_icon.save_window_state(
        work_dir,
        {"maximized": True, "width": 1920, "height": 1040, "x": 0, "y": 0},
    )
    assert saved_max["maximized"] is True
    assert saved_max["width"] == 1680
    assert saved_max["height"] == 980

    max_args = tray_icon.build_browser_window_args(
        "http://127.0.0.1:8000", profile_dir, work_dir, quote_paths=True
    )
    assert "--start-maximized" in max_args
    assert not any(a.startswith("--window-size=") for a in max_args)
    assert '--app="http://127.0.0.1:8000"' in max_args

    # Dimensiones inválidas de ventana minimizada no sobrescriben
    after_min = tray_icon.save_window_state(
        work_dir,
        {"maximized": False, "width": 160, "height": 28},
    )
    assert after_min["width"] == 1680
    assert after_min["height"] == 980


def test_window_state_api_endpoints_and_ui_hook(tmp_path, monkeypatch):
    work_dir = tmp_path / "work"
    work_dir.mkdir(parents=True)
    monkeypatch.setattr(web_app, "WORK_DIR", work_dir)

    client = TestClient(web_app.app)
    assert client.get("/api/ui/window-state").json() == {}

    # JSON fetch
    r1 = client.post(
        "/api/ui/window-state",
        json={"maximized": False, "width": 1520, "height": 860, "x": 12, "y": 24},
    )
    assert r1.status_code == 200
    assert r1.json()["state"] == {"maximized": False, "width": 1520, "height": 860, "x": 12, "y": 24}

    # sendBeacon como text/plain
    r2 = client.post(
        "/api/ui/window-state",
        content='{"maximized": true, "width": 1920, "height": 1040}',
        headers={"Content-Type": "text/plain;charset=UTF-8"},
    )
    assert r2.status_code == 200
    assert r2.json()["state"]["maximized"] is True
    assert r2.json()["state"]["width"] == 1520

    r3 = client.get("/api/ui/window-state")
    assert r3.status_code == 200
    assert r3.json()["maximized"] is True

    html = client.get("/").text
    assert "/api/ui/window-state" in html
    assert "initWindowStatePersistence" in html

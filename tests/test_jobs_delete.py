from __future__ import annotations

import json
import os
import time
from pathlib import Path

from fastapi.testclient import TestClient

import src.web.app as web_app


def _make_job(base: Path, job_id: str, nombre: str, mtime_offset: float = 0.0) -> Path:
    job_dir = base / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    spec = {
        "nombre_pieza": nombre,
        "estrategia": {"familia_pieza": "chapa_metalica"},
    }
    (job_dir / "model_spec.json").write_text(json.dumps(spec), encoding="utf-8")
    ts = time.time() + mtime_offset
    os.utime(job_dir, (ts, ts))
    return job_dir


def test_list_and_single_delete_job(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(web_app, "WORK_DIR", tmp_path)
    _make_job(tmp_path, "job_old", "Pieza Vieja", mtime_offset=-100)
    _make_job(tmp_path, "job_new", "Pieza Nueva", mtime_offset=0)
    (tmp_path / "resumen_suelto.json").write_text("{}", encoding="utf-8")

    client = TestClient(web_app.app)

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["jobs_activos"] == 2

    r_list = client.get("/api/jobs")
    assert r_list.status_code == 200
    ids = [j["job_id"] for j in r_list.json()["jobs"]]
    assert ids == ["job_new", "job_old"]

    r_del = client.delete("/api/jobs/job_old")
    assert r_del.status_code == 200
    assert r_del.json()["eliminado"] == "job_old"
    assert not (tmp_path / "job_old").exists()

    r_list_after = client.get("/api/jobs")
    assert [j["job_id"] for j in r_list_after.json()["jobs"]] == ["job_new"]

    r_missing = client.delete("/api/jobs/job_old")
    assert r_missing.status_code == 404


def test_bulk_delete_and_path_traversal_guard(tmp_path: Path, monkeypatch):
    work = tmp_path / "work"
    work.mkdir()
    outside = tmp_path / "no_tocar"
    outside.mkdir()
    monkeypatch.setattr(web_app, "WORK_DIR", work)

    _make_job(work, "p1", "Pieza 1")
    _make_job(work, "p2", "Pieza 2")
    _make_job(work, "p3", "Pieza 3")

    client = TestClient(web_app.app)

    r_bad = client.delete("/api/jobs/..%2Fno_tocar")
    assert r_bad.status_code in (400, 404)
    assert outside.exists()

    r_bulk = client.post(
        "/api/jobs/bulk-delete",
        json={"job_ids": ["p1", "p3", "../no_tocar", "inexistente"]},
    )
    assert r_bulk.status_code == 200
    data = r_bulk.json()
    assert data["eliminados"] == ["p1", "p3"]
    assert data["total_eliminados"] == 2
    assert len(data["errores"]) == 2
    assert outside.exists()
    assert not (work / "p1").exists()
    assert (work / "p2").exists()
    assert not (work / "p3").exists()

    r_list = client.get("/api/jobs")
    assert [j["job_id"] for j in r_list.json()["jobs"]] == ["p2"]


def test_index_contains_delete_controls():
    client = TestClient(web_app.app)
    r = client.get("/")
    assert r.status_code == 200
    html = r.text
    assert "btnToggleBulk" in html
    assert "deleteJob(" in html
    assert "deleteSelectedJobs(" in html
    assert 'accept=".dxf,.dwg,.pdf,.png,.jpg,.jpeg" multiple' in html
    assert "addFilesToUploadQueue(" in html
    assert "downloadOnDemandDxf(" in html
    assert "openScLocation(" in html


def test_batch_upload_multiple_files(tmp_path: Path, monkeypatch):
    from src.config import settings
    from src.ai.quota_tracker import quota_tracker

    monkeypatch.setattr(web_app, "WORK_DIR", tmp_path)
    monkeypatch.setattr(settings, "active_model_choice", "deterministic:local")
    monkeypatch.setattr(quota_tracker, "sync_active_model", lambda **kw: None)

    root = Path(__file__).resolve().parent.parent
    dxf_bytes = (root / "samples" / "brida.dxf").read_bytes()

    client = TestClient(web_app.app)
    r_batch = client.post(
        "/api/process-batch",
        files=[
            ("files", ("pieza_a.dxf", dxf_bytes, "application/dxf")),
            ("files", ("pieza_b.dxf", dxf_bytes, "application/dxf")),
        ],
        data={"especificaciones": "", "modelo_ia": "deterministic:local"},
    )
    assert r_batch.status_code == 200
    bdata = r_batch.json()
    assert bdata["batch"] is True
    assert bdata["total"] == 2
    assert len(bdata["jobs"]) == 2
    assert all(j.get("estado") == "interpretado" for j in bdata["jobs"])

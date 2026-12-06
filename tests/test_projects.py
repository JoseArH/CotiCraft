from __future__ import annotations

import json
import os
import time
from pathlib import Path

from fastapi.testclient import TestClient

import src.web.app as web_app


def _make_job(
    base: Path,
    job_id: str,
    nombre: str,
    tipo: str = "chapa_metalica",
    archivo: str = "",
    mtime_offset: float = 0.0,
) -> Path:
    job_dir = base / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    if archivo:
        inp = job_dir / "inputs"
        inp.mkdir(exist_ok=True)
        (inp / archivo).write_text("dummy", encoding="utf-8")
    spec = {
        "nombre_pieza": nombre,
        "estrategia": {"familia_pieza": tipo},
    }
    (job_dir / "model_spec.json").write_text(json.dumps(spec), encoding="utf-8")
    ts = time.time() + mtime_offset
    os.utime(job_dir, (ts, ts))
    return job_dir


def test_single_piece_is_its_own_project(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(web_app, "WORK_DIR", tmp_path)
    _make_job(tmp_path, "brida_111111", "Brida Circular", archivo="brida.dxf")

    client = TestClient(web_app.app)
    r = client.get("/api/projects")
    assert r.status_code == 200
    projects = r.json()["projects"]
    assert len(projects) == 1
    p = projects[0]
    assert p["project_id"] == "PRJ-001"
    assert p["nombre"] == "Proyecto 001"
    assert p["origen"] == "pieza_individual"
    assert p["total_archivos"] == 1
    assert p["total_piezas"] == 1

    r_detail = client.get("/api/projects/PRJ-001")
    assert r_detail.status_code == 200
    detail = r_detail.json()
    assert detail["primary_job"]["job_id"] == "brida_111111"
    assert detail["primary_job"]["project_id"] == "PRJ-001"


def test_multipiece_file_collapses_subjobs_into_one_project_and_deletes_cleanly(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(web_app, "WORK_DIR", tmp_path)
    parent = _make_job(
        tmp_path,
        "nave_abc123",
        "Estructura Metálica",
        tipo="perfil_estructural",
        archivo="nave.dwg",
    )
    subs = [
        {"numero": 1, "sub_job_id": "nave_abc123__p01_viga", "nombre": "Viga IPN-140", "cantidad": 8},
        {"numero": 2, "sub_job_id": "nave_abc123__p02_pilar", "nombre": "Pilar HEB-200", "cantidad": 4},
        {"numero": 3, "sub_job_id": "nave_abc123__p03_placa", "nombre": "Placa Base", "cantidad": 12},
    ]
    (parent / "componentes_conjunto.json").write_text(json.dumps(subs), encoding="utf-8")
    for s in subs:
        _make_job(tmp_path, s["sub_job_id"], s["nombre"], tipo="perfil_estructural")

    client = TestClient(web_app.app)
    r = client.get("/api/projects")
    assert r.status_code == 200
    projects = r.json()["projects"]
    assert len(projects) == 1
    p = projects[0]
    assert p["project_id"] == "PRJ-001"
    assert p["origen"] == "archivo_multipieza"
    assert p["total_archivos"] == 1
    assert p["total_piezas"] == 3
    assert p["total_instancias"] == 24

    # Abrir una sub-pieza informa proyecto y padre para volver
    r_sub = client.get("/api/jobs/nave_abc123__p02_pilar")
    assert r_sub.status_code == 200
    sub_data = r_sub.json()
    assert sub_data["project_id"] == "PRJ-001"
    assert sub_data["parent_job_id"] == "nave_abc123"

    # Eliminar el proyecto limpia tanto el padre como todas las sub-piezas
    r_del = client.delete("/api/projects/PRJ-001")
    assert r_del.status_code == 200
    assert not (tmp_path / "nave_abc123").exists()
    for s in subs:
        assert not (tmp_path / s["sub_job_id"]).exists()

    assert client.get("/api/projects").json()["projects"] == []


def test_batch_of_many_files_creates_single_project(tmp_path: Path, monkeypatch):
    from src.config import settings
    from src.ai.quota_tracker import quota_tracker

    monkeypatch.setattr(web_app, "WORK_DIR", tmp_path)
    monkeypatch.setattr(settings, "active_model_choice", "deterministic:local")
    monkeypatch.setattr(quota_tracker, "sync_active_model", lambda **kw: None)

    root = Path(__file__).resolve().parent.parent
    dxf_bytes = (root / "samples" / "brida.dxf").read_bytes()

    client = TestClient(web_app.app)

    # Flujo 1: Carga por tanda de 3 archivos vía /api/process-batch -> 1 solo proyecto
    r_batch = client.post(
        "/api/process-batch",
        files=[
            ("files", ("pieza_01.dxf", dxf_bytes, "application/dxf")),
            ("files", ("pieza_02.dxf", dxf_bytes, "application/dxf")),
            ("files", ("pieza_03.dxf", dxf_bytes, "application/dxf")),
        ],
        data={"especificaciones": "Lote de prueba", "modelo_ia": "deterministic:local"},
    )
    assert r_batch.status_code == 200
    bdata = r_batch.json()
    assert bdata["project_id"] == "PRJ-001"
    assert bdata["project_nombre"] == "Proyecto 001"
    assert bdata["total"] == 3

    # Flujo 2: Carga individual posterior vía /api/projects/init + /api/process -> PRJ-002
    r_init = client.post("/api/projects/init", json={"especificaciones": "Pieza suelta"})
    assert r_init.status_code == 200
    pid2 = r_init.json()["project_id"]
    assert pid2 == "PRJ-002"

    r_single = client.post(
        "/api/process",
        files={"file": ("pieza_unica.dxf", dxf_bytes, "application/dxf")},
        data={"especificaciones": "Pieza suelta", "modelo_ia": "deterministic:local", "project_id": pid2},
    )
    assert r_single.status_code == 200
    assert r_single.json()["project_id"] == "PRJ-002"

    # El listado de proyectos tiene exactamente 2 proyectos: PRJ-002 (1 pieza) y PRJ-001 (3 piezas)
    r_list = client.get("/api/projects")
    assert r_list.status_code == 200
    projs = r_list.json()["projects"]
    assert len(projs) == 2
    by_id = {p["project_id"]: p for p in projs}
    assert by_id["PRJ-001"]["total_archivos"] == 3
    assert by_id["PRJ-001"]["total_piezas"] == 3
    assert by_id["PRJ-001"]["origen"] == "lote_archivos"
    assert by_id["PRJ-002"]["total_archivos"] == 1
    assert by_id["PRJ-002"]["total_piezas"] == 1
    assert by_id["PRJ-002"]["origen"] == "pieza_individual"

    # Bulk-delete de ambos proyectos
    r_bulk = client.post("/api/projects/bulk-delete", json={"project_ids": ["PRJ-001", "PRJ-002"]})
    assert r_bulk.status_code == 200
    assert r_bulk.json()["total_eliminados"] == 2
    assert client.get("/api/projects").json()["projects"] == []


def test_index_includes_four_industrial_themes_and_light_dark_toggle():
    client = TestClient(web_app.app)
    r = client.get("/")
    assert r.status_code == 200
    html = r.text
    for theme_id in ("precision", "swiss", "steel", "twin"):
        assert f'data-theme="{theme_id}"' in html
        assert f"applyTheme('{theme_id}')" in html
    assert 'data-mode="light"' in html
    assert 'data-mode="dark"' in html
    assert "toggleColorMode()" in html
    assert "localStorage.setItem('coticraft_theme'" in html
    assert "loadProjects(" in html
    assert "loadProject(" in html


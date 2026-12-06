"""Pruebas para Bloques A y B: transporte persistente SolidCraft MCP/TCP y detección de errores de kernel."""
from __future__ import annotations

import json
import socket
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.agents.modelador_agent import (
    ModeladorAgent,
    is_solidcraft_kernel_limit_error,
)
from src.compiler.ir_compiler import CompositionalIRCompiler
from src.compiler.model_compiler import CompilationResult, ModelCompiler
from src.compiler.solidcraft_catalog import SOLIDCRAFT_CLI_PATH
from src.compiler.solidcraft_client import SolidCraftClient
from src.compiler.solidcraft_mcp_client import SolidCraftMcpClient
from src.config import settings
from src.models.cad_ir import CadProgram, CadStep
from src.models.model_spec import (
    EspecificacionMaterial,
    EstrategiaConstruccion,
    ExpectedVerification,
    ModelSpec,
)
import src.web.app as web_app


def _write_sheet_spec(job_dir: Path, job_id: str, extra_steps: list[CadStep] | None = None) -> ModelSpec:
    job_dir.mkdir(parents=True, exist_ok=True)
    steps = [
        CadStep(id="s1", op="sheet_rules", params={"thickness": 2.0, "bend_radius": 2.0}),
        CadStep(id="s2", op="sheet_base", params={"plane": "XY", "rect": {"p0": [0.0, 0.0], "p1": [80.0, 50.0]}}),
        *(extra_steps or []),
        CadStep(id="s_fp", op="sheet_flat_pattern", params={}),
    ]
    spec = ModelSpec(
        job_id=job_id,
        nombre_pieza="Pieza Audit Escalado",
        unidades="mm",
        estrategia=EstrategiaConstruccion(familia_pieza="chapa_metalica"),
        material=EspecificacionMaterial(tipo="chapa_metalica", nombre="Acero", espesor=2.0),
        cad_program=CadProgram(steps=steps),
        verificacion_esperada=ExpectedVerification(is_sheet_metal=True, bbox_mm=[80.0, 50.0, 2.0]),
    )
    (job_dir / "model_spec.json").write_text(spec.model_dump_json(indent=2), encoding="utf-8")
    return spec


@pytest.mark.skipif(not SOLIDCRAFT_CLI_PATH.exists(), reason="solidcraft-cli.exe no instalado")
def test_solidcraft_mcp_client_live_headless(tmp_path: Path):
    step_p = tmp_path / "box.step"
    stl_p = tmp_path / "box.stl"
    sc_p = tmp_path / "box.sc"
    png_p = tmp_path / "iso.png"

    with SolidCraftMcpClient(allowed_paths=[tmp_path]) as mcp:
        v = mcp.version()
        assert v.get("version")
        b = mcp.batch(
            [
                {"command": "file.new", "params": {}},
                {"command": "solid.box", "params": {"length": 40.0, "width": 20.0, "height": 10.0}},
            ]
        )
        assert b.get("ok") is True
        edges = mcp.execute("model.edges", {"body": "Body1"})
        assert len(edges.get("edges") or []) == 12
        mcp.save(sc_p, overwrite=True)
        mcp.export(step_p, fmt="step")
        mcp.export(stl_p, fmt="stl")
        mcp.screenshot(png_p, view="iso")

    assert sc_p.exists() and sc_p.stat().st_size > 0
    assert step_p.exists() and step_p.stat().st_size > 0
    assert stl_p.exists() and stl_p.stat().st_size > 0
    assert png_p.exists() and png_p.stat().st_size > 0


@pytest.mark.skipif(not SOLIDCRAFT_CLI_PATH.exists(), reason="solidcraft-cli.exe no instalado")
def test_ir_compiler_incremental_mcp_session(tmp_path: Path):
    spec = _write_sheet_spec(
        tmp_path / "ir_inc",
        "ir_inc",
        extra_steps=[
            CadStep(
                id="s3",
                op="sheet_edge_flange",
                params={"edge_selector": {"axis": "X", "at_y": "min"}, "height": 20.0, "angle": 90.0},
            ),
            CadStep(
                id="s4",
                op="fillet",
                params={"edge_selector": {"axis": "Z", "at_x": "max", "at_y": "min"}, "radius": 2.0},
            ),
        ],
    )
    ir = CompositionalIRCompiler(work_dir=tmp_path / "ir_inc", cli_path=SOLIDCRAFT_CLI_PATH)
    cmds, warnings = ir.compile_program(spec.model_dump())
    assert ir._mcp is None  # Sesión persistente cerrada limpiamente al finalizar
    assert any(c["command"] == "solid.fillet" for c in cmds)
    assert len(ir.last_edges_snapshot) > 0


def test_solidcraft_client_persistent_socket_framing_and_reconnect(tmp_path: Path, monkeypatch):
    import src.compiler.solidcraft_client as sc_mod

    tok_file = tmp_path / "27878.token"
    tok_file.write_text("secret-tok", encoding="utf-8")
    monkeypatch.setattr(sc_mod, "TOKEN_PATH", tok_file)

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(4)
    port = srv.getsockname()[1]

    conn_count = 0
    stop_flag = False

    def _serve():
        nonlocal conn_count
        while not stop_flag:
            try:
                srv.settimeout(0.2)
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            conn_count += 1
            with conn:
                conn.settimeout(1.0)
                buf = b""
                while not stop_flag:
                    try:
                        chunk = conn.recv(4096)
                    except OSError:
                        break
                    if not chunk:
                        break
                    buf += chunk
                    while b"\n" in buf:
                        line, buf = buf.split(b"\n", 1)
                        req = json.loads(line.decode("utf-8"))
                        cmd = (req.get("params") or {}).get("command")
                        if cmd == "drop_once" and conn_count == 1:
                            # Simular cierre abrupto para verificar reconexión automática
                            break
                        resp = json.dumps({"id": req["id"], "result": {"echo": cmd, "conn": conn_count}}) + "\n"
                        if cmd == "fragment":
                            half = len(resp) // 2
                            conn.sendall(resp[:half].encode("utf-8"))
                            time.sleep(0.02)
                            conn.sendall(resp[half:].encode("utf-8"))
                        else:
                            conn.sendall(resp.encode("utf-8"))
                    else:
                        continue
                    if cmd == "drop_once" and conn_count == 1:
                        break

    th = threading.Thread(target=_serve, daemon=True)
    th.start()
    try:
        with SolidCraftClient(host="127.0.0.1", port=port, timeout=2.0, persistent=True) as cli:
            r1 = cli.execute("fragment")
            r2 = cli.execute("second_same_conn")
            assert r1["echo"] == "fragment"
            assert r2["echo"] == "second_same_conn"
            assert r1["conn"] == 1 and r2["conn"] == 1
            # Forzar desconexión en conn=1 y comprobar que reintenta abriendo conn=2
            r3 = cli.execute("drop_once")
            assert r3["echo"] == "drop_once"
            assert r3["conn"] == 2
    finally:
        stop_flag = True
        srv.close()
        th.join(timeout=2.0)


def test_solidcraft_kernel_limit_detection_and_default_routing(tmp_path: Path, monkeypatch):
    # 1. Detección de error de límite de kernel en SolidCraft
    sc_kernel_err = CompilationResult(
        success=False,
        job_id="j_k",
        modo_ejecucion="cli_headless",
        errores=["sheet.unfold: leaves a recess reaching into a bend"],
    )
    is_k, _ = is_solidcraft_kernel_limit_error(sc_kernel_err)
    assert is_k is True

    # 2. Error genérico no se clasifica como límite estructural de kernel
    sc_gen_err = CompilationResult(
        success=False,
        job_id="j_g",
        modo_ejecucion="cli_headless",
        errores=["sketch.rectangle: invalid numeric parameter"],
    )
    is_g, _ = is_solidcraft_kernel_limit_error(sc_gen_err)
    assert is_g is False

    # 3. ModeladorAgent compila por defecto con SolidCraft y aprueba vía /api/jobs/{id}/approve
    job_sc = tmp_path / "job_sc_default"
    _write_sheet_spec(job_sc, "job_sc_default")
    monkeypatch.setattr(web_app, "WORK_DIR", tmp_path)
    monkeypatch.setattr(settings, "active_model_choice", "deterministic:local")

    def fake_sc_ok(self, s):
        jid = s["job_id"]
        (Path(self.cad_dir) / f"{jid}.sc").write_text("SC_OK", encoding="utf-8")
        (Path(self.cad_dir) / f"{jid}.step").write_text("SC_STEP", encoding="utf-8")
        return CompilationResult(
            success=True,
            job_id=jid,
            modo_ejecucion="cli_headless",
            step_path=str(Path(self.cad_dir) / f"{jid}.step"),
            sc_path=str(Path(self.cad_dir) / f"{jid}.sc"),
            medidas={"bodies": [{"bbox_mm": [80.0, 50.0, 2.0], "sheet_metal": True, "closed": True}], "sheet_metal": True},
        )

    import src.agents.critico_agent as ca_mod
    monkeypatch.setattr(ModelCompiler, "compile", fake_sc_ok)
    monkeypatch.setattr(
        ca_mod.CriticoAgent,
        "run",
        lambda self, job_id, iteration=1, visual_audit_ia=False, prefer_local_audit=True: {
            "aprobado": True,
            "discrepancias": [],
            "instrucciones_para_interprete": [],
            "medidas_reales": {},
        },
    )

    client = TestClient(web_app.app)
    resp = client.post("/api/jobs/job_sc_default/approve", json={})
    assert resp.status_code == 200
    body = resp.json()
    assert body["estado"] == "aprobado"
    assert body["motor_cad"] == "solidcraft"
    assert (job_sc / "cad" / "job_sc_default.sc").exists()


def test_dxf_endpoint_refuses_silent_top_projection_on_sheet_metal(tmp_path: Path, monkeypatch):
    job_dir = tmp_path / "job_chapa_nodxf"
    _write_sheet_spec(job_dir, "job_chapa_nodxf")
    cad_dir = job_dir / "cad"
    cad_dir.mkdir(parents=True, exist_ok=True)
    # Simular SolidCraft .sc sin desarrollo plano válido y simular que sheet.export_dxf NO crea DXF
    (cad_dir / "job_chapa_nodxf.sc").write_text("FAKE_SC", encoding="utf-8")
    (cad_dir / "ejecucion_cad.json").write_text(json.dumps({"motor_cad": "solidcraft", "familia_pieza": "chapa_metalica"}), encoding="utf-8")

    monkeypatch.setattr(web_app, "WORK_DIR", tmp_path)
    monkeypatch.setattr(web_app, "SOLIDCRAFT_CLI_PATH", tmp_path / "sc-cli.exe")
    (tmp_path / "sc-cli.exe").write_text("stub", encoding="utf-8")

    cmds_invoked: list[str] = []

    def fake_run(cmd, **kwargs):
        script_p = Path(cmd[2])
        cmds_invoked.extend(item["command"] for item in json.loads(script_p.read_text(encoding="utf-8")))
        class _R:
            returncode = 1
            stdout = ""
            stderr = ""
        return _R()

    monkeypatch.setattr(web_app.subprocess, "run", fake_run)
    client = TestClient(web_app.app)
    r_fail = client.get("/api/jobs/job_chapa_nodxf/dxf")
    assert r_fail.status_code == 422
    assert "sheet.export_dxf" in cmds_invoked
    assert "file.export_view_dxf" not in cmds_invoked

    # Solo cuando se solicita explícitamente allow_top_projection=true intenta file.export_view_dxf
    r_allow = client.get("/api/jobs/job_chapa_nodxf/dxf?allow_top_projection=true")
    assert r_allow.status_code == 500
    assert "file.export_view_dxf" in cmds_invoked


@pytest.mark.skipif(not SOLIDCRAFT_CLI_PATH.exists(), reason="solidcraft-cli.exe no instalado")
def test_solidcraft_single_mcp_session_xz_hole_and_dxf_roundtrip(tmp_path: Path):
    import ezdxf

    dxf_in = tmp_path / "sc_plate.dxf"
    doc = ezdxf.new("R2010")
    doc.units = ezdxf.units.MM
    doc.modelspace().add_lwpolyline([(0, 0), (80, 0), (80, 40), (0, 40)], close=True)
    doc.saveas(str(dxf_in))

    # 1. Validación de IR + SolidCraft single-MCP session para insert_dxf + agujero XZ (-v) + sheet.export_dxf
    job_dir = tmp_path / "job_sc_e"
    job_dir.mkdir(parents=True, exist_ok=True)
    spec = ModelSpec(
        job_id="job_sc_e",
        nombre_pieza="Chapa DXF SC + XZ hole",
        unidades="mm",
        estrategia=EstrategiaConstruccion(familia_pieza="chapa_metalica"),
        material=EspecificacionMaterial(tipo="chapa_metalica", nombre="Acero", espesor=2.0),
        cad_program=CadProgram(
            steps=[
                CadStep(id="s1", op="sheet_rules", params={"thickness": 2.0, "bend_radius": 2.0}),
                CadStep(id="s2", op="insert_dxf", params={"path": str(dxf_in), "plane": "XY", "as_sheet_base": True}),
                CadStep(id="s3", op="sheet_edge_flange", params={"edge_selector": {"axis": "X", "at_y": "min", "at_z": "max"}, "height": 25.0, "angle": 90.0}),
                CadStep(id="s4", op="hole", params={"plane": "XZ", "offset": 2.0, "centers": [[40.0, -12.0]], "diameter": 6.0, "through_all": False, "depth": 5.0}),
                CadStep(id="s5", op="sheet_export_dxf", params={}),
            ]
        ),
        verificacion_esperada=ExpectedVerification(is_sheet_metal=True),
    )
    mc = ModelCompiler(client=SolidCraftClient(), work_dir=str(job_dir), force_headless=True)
    res = mc.compile(spec.model_dump())
    assert res.success is True, res.errores
    assert (job_dir / "cad" / "job_sc_e_flat.dxf").exists()

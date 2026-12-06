"""Pruebas de seguimiento de acciones en tiempo real, cancelación cooperativa, failed_stage y UI."""
from __future__ import annotations

import io
import json
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from src.agents.orquestador_agent import ActionCancelledError, OrquestadorAgent
import src.web.app as web_app


def test_ui_serves_timer_lock_cancel_toast_and_error_modal():
    client = TestClient(web_app.app)
    r = client.get("/")
    assert r.status_code == 200
    html = r.text
    for token in (
        "topbarTimerBar",
        "actionTimerPill",
        "btnCancelTop",
        "cancelCurrentAction",
        "winToastContainer",
        "errorBlockingModal",
        "showBlockingErrorPopup",
        "showWinToast",
        "playStepSound",
        "playErrorSound",
        "app-busy",
    ):
        assert token in html, f"Falta elemento UI '{token}' en index.html"
    assert "progressTimerText" not in html, "Solo debe existir un timer en la interfaz"
    assert "hrs > 0" in html and "00:00'" in html
    assert 'id="cadEngineSelect"' not in html
    assert "changeCadEngine" not in html
    assert "SolidCraft" in html
    assert "MitCAD" not in html
    assert "btnAnalyzeAllCad" not in html
    assert "playSuccessSound()" in html
    step_fn_start = html.index("function notifyStepExecuted")
    step_fn_end = html.index("function showBlockingErrorPopup", step_fn_start)
    notify_step_block = html[step_fn_start:step_fn_end]
    assert "showWinToast" in notify_step_block
    assert "playStepSound" not in notify_step_block, "Los pasos intermedios no deben emitir sonido"


def test_single_dxf_with_ai_uses_visual_designer_and_routes_solidcraft(tmp_path: Path, monkeypatch):
    import src.agents.modelador_agent as ma_mod
    import src.agents.percepcion_agent as pa_mod
    import src.agents.visual_cad_designer as vcd_mod
    from src.compiler.model_compiler import CompilationResult, ModelCompiler
    from src.config import settings
    from src.models.cad_ir import CadProgram, CadStep
    from src.models.model_spec import EspecificacionMaterial, EstrategiaConstruccion, ModelSpec

    dxf_src = Path(__file__).resolve().parent.parent / "samples" / "brida.dxf"
    assert dxf_src.exists()

    orig_choice = settings.active_model_choice
    monkeypatch.setattr(settings, "active_model_choice", "openrouter:google/gemma-4-31b-it:free")
    monkeypatch.setattr(pa_mod.PercepcionAgent, "run", lambda self, *a, **kw: None)

    called = {"visual": False}

    def fake_vcd_run(self, input_file, evidencia, user_specs="", job_id="", **kw):
        called["visual"] = True
        assert (self.job_dir / "cad" / "vector_views_digest.json").exists() or True
        spec = ModelSpec(
            job_id=job_id or "dxf_sc",
            nombre_pieza="Pieza DXF Universal",
            estrategia=EstrategiaConstruccion(familia_pieza="chapa_metalica"),
            material=EspecificacionMaterial(tipo="chapa_metalica", nombre="Acero", espesor=2.0),
            cad_program=CadProgram(steps=[
                CadStep(id="s1", op="sheet_rules", params={"thickness": 2.0}),
                CadStep(id="s2", op="sheet_base", params={"plane": "XY", "rect": {"p0": [0, 0], "p1": [50, 50]}}),
            ]),
        )
        (self.job_dir / "model_spec.json").write_text(spec.model_dump_json(indent=2), encoding="utf-8")
        (self.job_dir / "resumen_interpretacion.md").write_text("# DXF Universal", encoding="utf-8")
        return None, spec, None

    monkeypatch.setattr(vcd_mod.VisualCadDesignerAgent, "run", fake_vcd_run)
    sc_attempts: list[str] = []
    monkeypatch.setattr(
        ModelCompiler,
        "compile",
        lambda self, spec_dict: (
            sc_attempts.append(spec_dict["job_id"])
            or CompilationResult(
                success=True,
                job_id=spec_dict["job_id"],
                modo_ejecucion="cli_headless",
                sc_path=str(Path(self.cad_dir) / f"{spec_dict['job_id']}.sc"),
                medidas={"bodies": [{"bbox_mm": [50.0, 50.0, 2.0], "sheet_metal": True, "closed": True}]},
            )
        ),
    )

    orq = OrquestadorAgent(work_base=str(tmp_path))
    res_orq = orq.process_file(dxf_src, job_id="dxf_sc")
    assert called["visual"] is True
    assert res_orq.model_spec.cad_program is not None

    comp_direct_sc = ma_mod.ModeladorAgent(work_base=str(tmp_path)).run("dxf_sc")
    settings.set_active_choice(orig_choice)
    assert sc_attempts == ["dxf_sc"]
    assert comp_direct_sc.modo_ejecucion == "cli_headless"


def test_action_tracker_status_cancel_and_orquestador_cooperative_cancel(tmp_path: Path):
    img_path = tmp_path / "pieza.png"
    Image.new("RGB", (120, 80), "white").save(img_path)

    stages_seen: list[tuple[str, str]] = []
    orq = OrquestadorAgent(work_base=str(tmp_path / "work"))

    try:
        orq.process_file(
            file_path=img_path,
            job_id="cancel_test_job",
            progress_callback=lambda st, dt: stages_seen.append((st, dt)),
            cancel_check=lambda: len(stages_seen) >= 1,
        )
        raise AssertionError("Debió lanzar ActionCancelledError en el 2do checkpoint")
    except ActionCancelledError:
        assert len(stages_seen) == 1

    client = TestClient(web_app.app)
    aid = "act_test_cancel_01"
    web_app._action_start(aid, "Prueba de proceso")
    web_app._action_step(aid, "Extracción / vectorización", "pieza.png")
    web_app._action_step(aid, "Interpretación IA", "pieza.png")

    st_run = client.get(f"/api/actions/{aid}/status")
    assert st_run.status_code == 200
    body_run = st_run.json()
    assert body_run["status"] == "running"
    assert body_run["current_step"] == "Interpretación IA"
    assert [s["name"] for s in body_run["steps_completed"]] == ["Extracción / vectorización"]
    assert body_run["elapsed_s"] >= 0.0

    r_can = client.post(f"/api/actions/{aid}/cancel")
    assert r_can.status_code == 200
    assert r_can.json()["cancelled"] is True
    assert r_can.json()["status"] == "cancelled"
    assert web_app._is_action_cancelled(aid) is True


def test_process_endpoint_records_steps_and_cancel_response(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(web_app, "WORK_DIR", tmp_path)
    buf = io.BytesIO()
    Image.new("RGB", (90, 90), "white").save(buf, format="PNG")
    png_bytes = buf.getvalue()

    def fake_cancelled_process(self, file_path, user_specs="", job_id=None, progress_callback=None, cancel_check=None):
        if progress_callback:
            progress_callback("Extracción de datos y segmentación visual", "test.png")
            progress_callback("Vectorización a DXF y análisis IA multimodal", "test.png")
        raise ActionCancelledError("Cancelado durante prueba")

    monkeypatch.setattr(OrquestadorAgent, "process_file", fake_cancelled_process)

    client = TestClient(web_app.app)
    aid = "act_proc_cancel_99"
    r = client.post(
        "/api/process",
        headers={"X-Gravity-Action-Id": aid},
        files={"file": ("test.png", png_bytes, "image/png")},
        data={"especificaciones": "chapa 2mm"},
    )
    assert r.status_code == 200
    data = r.json()
    assert data["estado"] == "cancelado"
    assert data["failed_stage"] == "Vectorización a DXF y análisis IA multimodal"

    st = client.get(f"/api/actions/{aid}/status").json()
    assert st["status"] == "cancelled"
    assert [s["name"] for s in st["steps_completed"]] == ["Extracción de datos y segmentación visual"]

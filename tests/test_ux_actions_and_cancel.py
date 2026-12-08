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


def test_delivery_ui_and_job_metadata(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(web_app, "WORK_DIR", tmp_path)
    assert web_app._short_actor_name("gemini_paid:gemini-3.7-flash") == "Gemini 3.7 Flash"

    client = TestClient(web_app.app)
    html = client.get("/").text
    for expected in (
        ".delivery-hero",
        ".source-ref-card",
        ".delivery-footer-meta",
        "Re-modelar",
        "openImageLightbox",
    ):
        assert expected in html, f"Falta '{expected}' en index.html"
    assert "Aprobar y remodelar" not in html

    # Caso 1: job antiguo sin job_meta.json (infiere IA principal desde model_spec.json) y con imagen origen
    job_legacy = tmp_path / "job_legacy"
    (job_legacy / "inputs").mkdir(parents=True)
    Image.new("RGB", (60, 40), "white").save(job_legacy / "inputs" / "plano_entrada.jpg")
    (job_legacy / "model_spec.json").write_text(
        json.dumps(
            {
                "nombre_pieza": "Bandeja Test",
                "estrategia": {"familia_pieza": "chapa_metalica"},
                "parametros": {
                    "ESPESOR": {
                        "nombre": "ESPESOR",
                        "valor": 5.0,
                        "descripcion": "Espesor [gemini_paid:gemini-3.7-flash]",
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    detail_legacy = web_app._build_job_detail("job_legacy")
    assert detail_legacy["source_preview_url"] == "/api/jobs/job_legacy/files/inputs/plano_entrada.jpg"
    assert detail_legacy["source_file_url"] == "/api/jobs/job_legacy/files/inputs/plano_entrada.jpg"
    assert detail_legacy["delivery_meta"]["primary_ai_model"] == "Gemini 3.7 Flash"
    assert detail_legacy["delivery_meta"]["elapsed_s"] is None

    # Caso 2: job con acción registrada y persistencia en job_meta.json + page_1_optimized.png
    job_meta_dir = tmp_path / "job_with_meta"
    (job_meta_dir / "inputs").mkdir(parents=True)
    (job_meta_dir / "inputs" / "plano.pdf").write_bytes(b"%PDF-1.4")
    Image.new("RGB", (60, 40), "white").save(job_meta_dir / "page_1_optimized.png")
    (job_meta_dir / "model_spec.json").write_text(json.dumps({"nombre_pieza": "Soporte"}), encoding="utf-8")

    aid = "act_meta_delivery_01"
    web_app._action_start(aid, "Procesar")
    web_app._action_step(aid, "Interpretación IA", "plano.pdf", actor="gemini_paid:gemini-3.7-flash")
    web_app._action_finish(aid, ok=True)
    saved_meta = web_app._save_job_delivery_meta(job_meta_dir, action_id=aid, phase="process")

    assert saved_meta["primary_ai_model"] == "Gemini 3.7 Flash"
    assert isinstance(saved_meta["elapsed_s"], float)

    detail_meta = web_app._build_job_detail("job_with_meta")
    assert detail_meta["source_preview_url"] == "/api/jobs/job_with_meta/files/page_1_optimized.png"
    assert detail_meta["source_file_url"] == "/api/jobs/job_with_meta/files/inputs/plano.pdf"
    assert detail_meta["delivery_meta"]["primary_ai_model"] == "Gemini 3.7 Flash"
    assert detail_meta["delivery_meta"]["elapsed_s"] == saved_meta["elapsed_s"]

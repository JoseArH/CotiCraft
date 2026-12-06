from __future__ import annotations

import json
import urllib.error
from pathlib import Path
from typing import Any

import pymupdf as fitz
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

import src.ai as ai_mod
import src.agents.visual_cad_designer as vcd_mod
from src.agents.orquestador_agent import OrquestadorAgent
from src.agents.visual_cad_designer import (
    LocalPdfPageEntry,
    LocalPdfPageIndex,
    LocalTriageResult,
    LocalVectorContextResult,
    ParametroItemIA,
    VisualAuditResult,
    VisualCadDesignResponse,
    VisualRepairResponse,
)
from src.ai.local_ollama import LocalOllamaManager, local_ollama
from src.config import settings
from src.models.cad_ir import CadProgram, CadStep, EdgeSelector, ExpectedVerification
from src.models.model_spec import (
    EspecificacionMaterial,
    EstrategiaConstruccion,
    ModelSpec,
    OrigenDato,
    ParametroNombrado,
)


def _create_sample_png(path: Path) -> None:
    im = Image.new("RGB", (480, 320), (255, 255, 255))
    d = ImageDraw.Draw(im)
    d.rectangle([70, 60, 410, 260], outline=(0, 0, 0), width=4)
    d.text((150, 20), "PLACA 100x60x5", fill=(0, 0, 0))
    im.save(path, format="PNG")


def test_local_ollama_autodiscovery_and_offline_graceful(monkeypatch):
    mgr = LocalOllamaManager()

    class _FakeResp:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps({
                "models": [
                    {"name": "llama3:latest"},
                    {"name": "qwen2.5-coder:7b"},
                    {"name": "qwen3-vl:8b-instruct"},
                ]
            }).encode("utf-8")

    monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout=0.4: _FakeResp())
    assert mgr.is_running(force=True) is True
    assert mgr.pick_vision_model() == "qwen3-vl:8b-instruct"
    assert mgr.pick_coder_model() == "qwen2.5-coder:7b"
    st = mgr.get_status()
    assert st["ollama_running"] is True
    assert st["vision_model"] == "qwen3-vl:8b-instruct"
    assert st["coder_model"] == "qwen2.5-coder:7b"

    def _fail_url(req, timeout=0.4):
        raise urllib.error.URLError("Connection refused")

    monkeypatch.setattr("urllib.request.urlopen", _fail_url)
    mgr.invalidate_cache()
    assert mgr.is_running(force=True) is False
    assert mgr.pick_vision_model() is None
    assert mgr.pick_coder_model() is None


def test_hybrid_simple_part_solved_100_percent_locally(tmp_path: Path, monkeypatch):
    """2. Pieza simple resuelta 100% en Ollama local + precheck real solidcraft-cli -> 0 llamadas cloud."""
    png_path = tmp_path / "placa_simple.png"
    _create_sample_png(png_path)

    monkeypatch.setattr(settings, "active_model_choice", "gemini:gemini-3.5-flash-lite")
    monkeypatch.setattr(settings, "hybrid_local_enabled", True)
    monkeypatch.setattr(settings, "local_3d_cad_enabled", True)
    monkeypatch.setattr(local_ollama, "pick_vision_model", lambda force=False: "qwen3-vl:4b")
    monkeypatch.setattr(local_ollama, "pick_coder_model", lambda force=False: "qwen2.5-coder:7b")
    monkeypatch.setattr(local_ollama, "pick_ocr_model", lambda force=False: None)
    monkeypatch.setattr(local_ollama, "pick_vector_context_model", lambda force=False: None)

    cloud_calls = []
    monkeypatch.setattr(
        vcd_mod,
        "run_with_model_fallback",
        lambda *a, **kw: cloud_calls.append(1) or pytest.fail("No debe gastar cuota cloud en pieza simple local"),
    )

    local_calls = []

    def fake_chat(model, prompt, response_model, system_prompt="", images=None, **kw):
        local_calls.append((model, response_model.__name__, len(images or [])))
        if response_model is LocalTriageResult:
            return LocalTriageResult(
                complejidad="simple",
                familia_estimada="solido_mecanizado",
                conteo_pliegues_estimado=0,
                es_chapa_multiplegado=False,
                es_conjunto_o_estructura=False,
                confianza_local=0.93,
                material_detectado="Acero",
                espesor_mm_detectado=5.0,
                cotas_ocr=["100", "60", "5"],
            )
        assert response_model is VisualCadDesignResponse
        return VisualCadDesignResponse(
            nombre_pieza="Placa Simple 100x60x5 (Local)",
            que_estoy_viendo="Placa rectangular maciza de 100x60x5 mm",
            familia_pieza="solido_mecanizado",
            subtipo_pieza="placa_mecanizada",
            material_nombre="Acero",
            espesor_mm=5.0,
            parametros=[
                ParametroItemIA(nombre="L", valor=100.0),
                ParametroItemIA(nombre="W", valor=60.0),
                ParametroItemIA(nombre="T", valor=5.0),
            ],
            cad_program=CadProgram(steps=[
                CadStep(id="s1", op="extrude", params={"plane": "XY", "rectangles": [{"p0": ["-L/2", "-W/2"], "p1": ["L/2", "W/2"]}], "distance": "T"}),
            ]),
            verificacion_esperada=ExpectedVerification(bbox_mm=[100.0, 60.0, 5.0], is_sheet_metal=False),
        )

    monkeypatch.setattr(local_ollama, "chat_structured", fake_chat)

    res = OrquestadorAgent(work_base_dir=tmp_path).process_file(png_path, job_id="job_local_simple")
    assert len(cloud_calls) == 0
    assert len(local_calls) == 2
    assert res.model_spec.origen_interpretacion == "ia_local_ollama"
    assert res.model_spec.nombre_pieza == "Placa Simple 100x60x5 (Local)"
    assert (tmp_path / "job_local_simple" / "triage_local.json").exists()


def test_hybrid_local_precheck_failure_escalates_to_cloud_with_ocr_notes(tmp_path: Path, monkeypatch):
    """3. Si el diseño local falla el precheck en SolidCraft, escala 1 vez a la nube con pre-lectura OCR."""
    png_path = tmp_path / "escalar.png"
    _create_sample_png(png_path)

    monkeypatch.setattr(settings, "active_model_choice", "gemini:gemini-3.5-flash-lite")
    monkeypatch.setattr(settings, "hybrid_local_enabled", True)
    monkeypatch.setattr(settings, "local_3d_cad_enabled", True)
    monkeypatch.setattr(local_ollama, "pick_vision_model", lambda force=False: "qwen3-vl:4b")

    def fake_chat(model, prompt, response_model, system_prompt="", images=None, **kw):
        if response_model is LocalTriageResult:
            return LocalTriageResult(
                complejidad="simple",
                confianza_local=0.90,
                material_detectado="Aluminio 6061",
                espesor_mm_detectado=4.0,
                cotas_ocr=["100", "60", "2x Ø10"],
            )
        # Devolver CAD IR vacío para forzar fallo en _precheck_local_cad_program
        return VisualCadDesignResponse(
            nombre_pieza="Intento Local Fallido",
            familia_pieza="solido_mecanizado",
            cad_program=CadProgram(steps=[]),
        )

    monkeypatch.setattr(local_ollama, "chat_structured", fake_chat)

    cloud_prompts = []

    class FakeCloudProv:
        supports_native_pdf = False

        def analyze_images_structured(self, images, prompt, response_model, system_prompt=""):
            cloud_prompts.append(prompt)
            return VisualCadDesignResponse(
                nombre_pieza="Placa Rescatada Cloud",
                familia_pieza="solido_mecanizado",
                cad_program=CadProgram(steps=[
                    CadStep(id="s1", op="extrude", params={"plane": "XY", "rectangles": [{"p0": [-50.0, -30.0], "p1": [50.0, 30.0]}], "distance": 4.0}),
                ]),
                verificacion_esperada=ExpectedVerification(bbox_mm=[100.0, 60.0, 4.0]),
            )

    monkeypatch.setattr(
        vcd_mod,
        "run_with_model_fallback",
        lambda role, fn, **kw: fn(FakeCloudProv()),
    )

    res = OrquestadorAgent(work_base_dir=tmp_path).process_file(png_path, job_id="job_escalate")
    assert len(cloud_prompts) == 1
    assert "PRE-LECTURA OCR LOCAL" in cloud_prompts[0]
    assert "Aluminio 6061" in cloud_prompts[0]
    assert "2x Ø10" in cloud_prompts[0]
    assert res.model_spec.origen_interpretacion == "ia_multimodal"


def test_hybrid_complex_part_skips_local_solve_and_enriches_cloud(tmp_path: Path, monkeypatch):
    """4. Pieza compleja (multi-pliegue) omite resolución CAD local y manda 1 llamada nube con OCR local."""
    png_path = tmp_path / "bandeja_compleja.png"
    _create_sample_png(png_path)

    monkeypatch.setattr(settings, "active_model_choice", "gemini:gemini-3.5-flash-lite")
    monkeypatch.setattr(settings, "hybrid_local_enabled", True)
    monkeypatch.setattr(settings, "local_3d_cad_enabled", True)
    monkeypatch.setattr(local_ollama, "pick_vision_model", lambda force=False: "qwen3-vl:8b-instruct")
    monkeypatch.setattr(local_ollama, "pick_fast_vision_model", lambda force=False: "qwen3-vl:4b-instruct")
    monkeypatch.setattr(local_ollama, "pick_ocr_model", lambda force=False: None)
    monkeypatch.setattr(local_ollama, "pick_vector_context_model", lambda force=False: None)

    local_models_requested = []

    def fake_chat(model, prompt, response_model, **kw):
        local_models_requested.append(response_model.__name__)
        return LocalTriageResult(
            complejidad="compleja",
            familia_estimada="chapa_metalica",
            conteo_pliegues_estimado=6,
            es_chapa_multiplegado=True,
            confianza_local=0.45,
            cotas_ocr=["L=200", "W=90", "H=45"],
            notas_tecnicas=["6 pliegues 90° R2"],
        )

    monkeypatch.setattr(local_ollama, "chat_structured", fake_chat)

    cloud_prompts = []

    class FakeCloudProv:
        supports_native_pdf = False

        def analyze_images_structured(self, images, prompt, response_model, system_prompt=""):
            cloud_prompts.append(prompt)
            return VisualCadDesignResponse(
                nombre_pieza="Bandeja Compleja Cloud",
                familia_pieza="chapa_metalica",
                cad_program=CadProgram(steps=[
                    CadStep(id="s1", op="sheet_rules", params={"thickness": 2.0}),
                    CadStep(id="s2", op="sheet_base", params={"plane": "XY", "rect": {"p0": [-100.0, -45.0], "p1": [100.0, 45.0]}}),
                ]),
            )

    monkeypatch.setattr(vcd_mod, "run_with_model_fallback", lambda role, fn, **kw: fn(FakeCloudProv()))

    res = OrquestadorAgent(work_base_dir=tmp_path).process_file(png_path, job_id="job_complex")
    assert local_models_requested == ["LocalTriageResult"]
    assert len(cloud_prompts) == 1
    assert "L=200" in cloud_prompts[0]
    assert res.model_spec.nombre_pieza == "Bandeja Compleja Cloud"


def test_hybrid_local_coder_repairs_broken_cad_program_0_cloud_cost(tmp_path: Path, monkeypatch):
    """5. El coder local (Ollama texto puro) repara un cad_program roto en /approve sin gastar cuota cloud."""
    import src.web.app as web_app

    monkeypatch.setattr(settings, "active_model_choice", "gemini:gemini-3.5-flash-lite")
    monkeypatch.setattr(settings, "hybrid_local_enabled", True)
    monkeypatch.setattr(settings, "local_3d_cad_enabled", True)
    monkeypatch.setattr(local_ollama, "pick_coder_model", lambda force=False: "qwen2.5-coder:7b")
    monkeypatch.setattr(local_ollama, "pick_vision_model", lambda force=False: None)
    monkeypatch.setattr(local_ollama, "pick_fast_vision_model", lambda force=False: None)
    monkeypatch.setattr(
        vcd_mod,
        "run_with_model_fallback",
        lambda *a, **kw: pytest.fail("No debía invocar cloud si el coder local reparó el B-Rep"),
    )

    job_dir = tmp_path / "coder_repair_job"
    inputs_dir = job_dir / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    _create_sample_png(inputs_dir / "canal.png")

    # Arista equivocada (at_z=999 o coord fuera del cuerpo) -> falla en SolidCraft en el 1er intento
    broken_spec = ModelSpec(
        job_id="coder_repair_job",
        nombre_pieza="Canal L editable",
        unidades="mm",
        estrategia=EstrategiaConstruccion(
            que_estoy_viendo="Canal L de chapa 100x60x25",
            familia_pieza="chapa_metalica",
            subtipo_pieza="canal_l",
            enfoque_modelado="ir_composicional_universal",
        ),
        material=EspecificacionMaterial(tipo="chapa_metalica", nombre="Acero", espesor="T"),
        parametros={
            "L": ParametroNombrado(nombre="L", valor=100.0, unidad="mm", origen=OrigenDato.USUARIO, confianza=1.0),
            "W": ParametroNombrado(nombre="W", valor=60.0, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.95),
            "H": ParametroNombrado(nombre="H", valor=25.0, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.95),
            "T": ParametroNombrado(nombre="T", valor=2.0, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.95),
        },
        cad_program=CadProgram(steps=[
            CadStep(id="s1", op="sheet_rules", params={"thickness": "T", "k_factor": 0.44, "bend_radius": 1.5}),
            CadStep(id="s2", op="sheet_base", params={"plane": "XY", "rect": {"p0": ["-L/2", "-W/2"], "p1": ["L/2", "W/2"]}}),
            # Error intencional: `raw_solidcraft` o `sheet_edge_flange` con punto fuera del cuerpo
            CadStep(id="s3", op="sheet_edge_flange", params={"edge_selector": [[500.0, 500.0, 500.0]], "height": "H"}),
        ]),
        verificacion_esperada=ExpectedVerification(bbox_mm=[100.0, 60.0, 25.0], is_sheet_metal=True),
        origen_interpretacion="ia_multimodal",
    )
    (job_dir / "model_spec.json").write_text(broken_spec.model_dump_json(indent=2), encoding="utf-8")

    coder_calls = []

    def fake_coder(model, prompt, response_model, system_prompt="", images=None, **kw):
        coder_calls.append({"model": model, "images": images, "has_err": ("MitCAD" in prompt or "SolidCraft" in prompt)})
        return VisualRepairResponse(
            diagnostico="Reemplazar coordenada inválida por EdgeSelector en X min Y",
            parametros=[ParametroItemIA(nombre="L", valor=999.0)],  # OrigenDato.USUARIO debe preservarse en 100.0!
            cad_program=CadProgram(steps=[
                CadStep(id="s1", op="sheet_rules", params={"thickness": "T", "k_factor": 0.44, "bend_radius": 1.5}),
                CadStep(id="s2", op="sheet_base", params={"plane": "XY", "rect": {"p0": ["-L/2", "-W/2"], "p1": ["L/2", "W/2"]}}),
                CadStep(
                    id="s3",
                    op="sheet_edge_flange",
                    params={
                        "edge_selector": EdgeSelector(axis="X", at_y="min", at_z="max").model_dump(),
                        "height": "H",
                        "angle": 90.0,
                        "position": "inside",
                    },
                ),
            ]),
        )

    monkeypatch.setattr(local_ollama, "chat_structured", fake_coder)

    orig_work = web_app.WORK_DIR
    try:
        web_app.WORK_DIR = tmp_path
        client = TestClient(web_app.app)
        resp = client.post("/api/jobs/coder_repair_job/approve")
        assert resp.status_code == 200
        body = resp.json()
        assert body["estado"] == "aprobado", body
        assert len(coder_calls) == 1
        assert coder_calls[0]["images"] is None  # Reparación en modo texto puro
        assert coder_calls[0]["has_err"] is True
        saved = json.loads((job_dir / "model_spec.json").read_text(encoding="utf-8"))
        assert saved["parametros"]["L"]["valor"] == 100.0  # Preservar cota editada por el usuario
    finally:
        web_app.WORK_DIR = orig_work


def test_hybrid_multipage_pdf_local_indexer_skips_cover_and_solves_simple_local(tmp_path: Path, monkeypatch):
    """6. Indexador PDF local omite carátulas, resuelve página simple en local y sube solo la compleja a nube."""
    pdf_path = tmp_path / "manual_multipagina.pdf"
    doc = fitz.open()
    p1 = doc.new_page(width=595, height=420)
    p1.insert_text(fitz.Point(60, 120), "CARATULA DEL PROYECTO - INDICE GENERAL", fontsize=16)
    p2 = doc.new_page(width=595, height=420)
    sh2 = p2.new_shape()
    sh2.draw_rect(fitz.Rect(80, 80, 260, 180))
    sh2.finish(color=(0, 0, 0), width=1.5)
    sh2.commit()
    p2.insert_text(fitz.Point(80, 210), "PIEZA A: PLACA SIMPLE 80x50x5", fontsize=12)
    p3 = doc.new_page(width=595, height=420)
    sh3 = p3.new_shape()
    sh3.draw_rect(fitz.Rect(80, 80, 320, 220))
    sh3.finish(color=(0, 0, 0), width=1.5)
    sh3.commit()
    p3.insert_text(fitz.Point(80, 250), "PIEZA B: CHAPA 6 PLIEGUES", fontsize=12)
    doc.save(str(pdf_path))
    doc.close()

    monkeypatch.setattr(settings, "active_model_choice", "gemini:gemini-3.5-flash-lite")
    monkeypatch.setattr(settings, "hybrid_local_enabled", True)
    monkeypatch.setattr(settings, "local_3d_cad_enabled", True)
    monkeypatch.setattr(local_ollama, "pick_vision_model", lambda force=False: "qwen3-vl:8b-instruct")
    monkeypatch.setattr(local_ollama, "pick_fast_vision_model", lambda force=False: "qwen3-vl:4b-instruct")
    monkeypatch.setattr(local_ollama, "pick_ocr_model", lambda force=False: None)
    monkeypatch.setattr(local_ollama, "pick_vector_context_model", lambda force=False: None)

    def fake_chat(model, prompt, response_model, **kw):
        if response_model is LocalPdfPageIndex:
            return LocalPdfPageIndex(
                modo_documento="multi_pieza_por_pagina",
                paginas=[
                    LocalPdfPageEntry(pagina=1, categoria="caratula_o_bom", nombre_pieza="Indice"),
                    LocalPdfPageEntry(pagina=2, categoria="pieza_simple", nombre_pieza="Placa_Simple"),
                    LocalPdfPageEntry(pagina=3, categoria="pieza_compleja", nombre_pieza="Bandeja_Compleja"),
                ],
            )
        if response_model is LocalVectorContextResult:
            return LocalVectorContextResult(
                familia_estimada="chapa_metalica",
                complejidad="simple",
                resumen_tecnico="Contexto vectorial sintético",
            )
        if response_model is LocalTriageResult:
            return LocalTriageResult(complejidad="simple", confianza_local=0.95)
        assert response_model is VisualCadDesignResponse
        return VisualCadDesignResponse(
            nombre_pieza="Placa Simple P2",
            familia_pieza="solido_mecanizado",
            cad_program=CadProgram(steps=[
                CadStep(id="s1", op="extrude", params={"plane": "XY", "rectangles": [{"p0": [-40.0, -25.0], "p1": [40.0, 25.0]}], "distance": 5.0}),
            ]),
            verificacion_esperada=ExpectedVerification(bbox_mm=[80.0, 50.0, 5.0]),
        )

    monkeypatch.setattr(local_ollama, "chat_structured", fake_chat)

    cloud_pages = []

    class FakeCloudProv:
        supports_native_pdf = False

        def analyze_images_structured(self, images, prompt, response_model, system_prompt=""):
            cloud_pages.append(prompt)
            return VisualCadDesignResponse(
                nombre_pieza="Bandeja Compleja P3",
                familia_pieza="chapa_metalica",
                cad_program=CadProgram(steps=[
                    CadStep(id="s1", op="sheet_rules", params={"thickness": 2.0}),
                    CadStep(id="s2", op="sheet_base", params={"plane": "XY", "rect": {"p0": [-50.0, -40.0], "p1": [50.0, 40.0]}}),
                ]),
            )

    monkeypatch.setattr(vcd_mod, "run_with_model_fallback", lambda role, fn, **kw: fn(FakeCloudProv()))

    res = OrquestadorAgent(work_base_dir=tmp_path).process_file(pdf_path, job_id="multi_pdf_job")
    comp_file = tmp_path / "multi_pdf_job" / "componentes_conjunto.json"
    assert comp_file.exists()
    comps = json.loads(comp_file.read_text(encoding="utf-8"))
    assert len(comps) == 2  # Carátula p1 excluida!
    assert comps[0]["spec"]["origen_interpretacion"] == "ia_local_ollama"
    assert comps[1]["spec"]["origen_interpretacion"] == "ia_multimodal"
    assert len(cloud_pages) == 1
    assert "PÁGINA 3" in cloud_pages[0]
    assert "Conjunto Multi-Página (2 piezas)" == res.model_spec.nombre_pieza


def test_hybrid_local_visual_audit_on_demand_and_web_toggle(tmp_path: Path, monkeypatch):
    """7. Auditoría visual bajo demanda prioriza Ollama local (0 cloud) y /api/hybrid-local/toggle funciona."""
    import src.web.app as web_app

    monkeypatch.setattr(settings, "active_model_choice", "gemini:gemini-3.5-flash-lite")
    monkeypatch.setattr(settings, "hybrid_local_enabled", True)
    monkeypatch.setattr(settings, "local_3d_cad_enabled", True)
    monkeypatch.setattr(local_ollama, "is_running", lambda force=False: True)
    monkeypatch.setattr(local_ollama, "list_installed_models", lambda force=False: ["qwen3-vl:8b", "qwen2.5-coder:7b"])
    monkeypatch.setattr(local_ollama, "pick_vision_model", lambda force=False: "qwen3-vl:8b")
    monkeypatch.setattr(local_ollama, "pick_coder_model", lambda force=False: "qwen2.5-coder:7b")
    monkeypatch.setattr(
        local_ollama,
        "get_status",
        lambda force=False: {
            "enabled": bool(settings.hybrid_local_enabled),
            "ollama_running": True,
            "base_url": settings.ollama_base_url,
            "vision_model": "qwen3-vl:8b",
            "coder_model": "qwen2.5-coder:7b",
            "installed_models": ["qwen3-vl:8b", "qwen2.5-coder:7b"],
            "num_ctx": settings.ollama_num_ctx,
            "recommended_install": ["qwen3-vl:4b", "qwen3-vl:8b", "qwen2.5-coder:7b"],
        },
    )
    monkeypatch.setattr(
        vcd_mod,
        "run_with_model_fallback",
        lambda *a, **kw: pytest.fail("No debía usar cloud en audit-visual si Ollama local está activo"),
    )
    monkeypatch.setattr(
        local_ollama,
        "chat_structured",
        lambda **kw: VisualAuditResult(aprobado=True, confianza=0.91, discrepancias=[]),
    )

    job_dir = tmp_path / "audit_local_job"
    (job_dir / "inputs").mkdir(parents=True, exist_ok=True)
    _create_sample_png(job_dir / "inputs" / "plano.png")

    spec = ModelSpec(
        job_id="audit_local_job",
        nombre_pieza="Bloque Auditado Local",
        unidades="mm",
        estrategia=EstrategiaConstruccion(familia_pieza="solido_mecanizado"),
        material=EspecificacionMaterial(tipo="solido_mecanizado", nombre="Acero", espesor=20.0),
        cad_program=CadProgram(steps=[
            CadStep(id="s1", op="extrude", params={"plane": "XY", "rectangles": [{"p0": [-25.0, -20.0], "p1": [25.0, 20.0]}], "distance": 20.0}),
        ]),
        verificacion_esperada=ExpectedVerification(bbox_mm=[50.0, 40.0, 20.0]),
    )
    (job_dir / "model_spec.json").write_text(spec.model_dump_json(indent=2), encoding="utf-8")

    orig_work = web_app.WORK_DIR
    orig_hybrid = settings.hybrid_local_enabled
    try:
        web_app.WORK_DIR = tmp_path
        client = TestClient(web_app.app)

        assert client.post("/api/jobs/audit_local_job/approve").json()["estado"] == "aprobado"

        cad_dir = job_dir / "cad"
        for vk in ("isometric", "front", "top", "right"):
            Image.new("RGB", (100, 100), (255, 255, 255)).save(cad_dir / f"render_{vk}.png")

        r_aud = client.post("/api/jobs/audit_local_job/audit-visual")
        assert r_aud.status_code == 200
        vlm = r_aud.json()["auditoria_visual_vlm"]
        assert vlm["aprobado"] is True
        assert vlm["motor_usado"] == "ollama:qwen3-vl:8b"

        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        assert r_health.json()["hybrid_local"]["vision_model"] == "qwen3-vl:8b"

        r_off = client.post("/api/hybrid-local/toggle", json={"enabled": False})
        assert r_off.status_code == 200
        assert r_off.json()["hybrid_local"]["enabled"] is False
    finally:
        settings.hybrid_local_enabled = orig_hybrid
        web_app.WORK_DIR = orig_work


def test_fast_vision_priority_and_ollama_native_provider_api(tmp_path: Path, monkeypatch):
    """8. Dual-model Ollama: pick_fast_vision_model=4b-instruct, pick_vision_model=8b-instruct, OllamaNativeProvider y think=false."""
    import io
    from src.ai.local_ollama import OllamaNativeProvider
    from src.ai.quota_tracker import ModelQuotaTracker
    from src.config import AVAILABLE_INTERPRETER_MODELS, LEGACY_MODEL_ALIASES

    ids = [m["id"] for m in AVAILABLE_INTERPRETER_MODELS]
    ai_models = [m for m in AVAILABLE_INTERPRETER_MODELS if m.get("provider") != "deterministic"]
    assert len(ai_models) >= 10
    assert "ollama:qwen3.5:9b" in ids
    assert "ollama:gemma4:e4b" in ids
    assert "ollama:qwen3.5:4b" in ids
    assert ids.index("ollama:qwen3.5:9b") < ids.index("ollama:qwen3.5:4b") < ids.index("deterministic:local")
    assert LEGACY_MODEL_ALIASES.get("ollama:inlink") == "ollama:qwen3.5:9b"
    assert LEGACY_MODEL_ALIASES.get("ollama:inkling-2-mini") == "ollama:qwen3.5:9b"
    assert LEGACY_MODEL_ALIASES.get("ollama:qwen3-vl:8b-instruct") == "ollama:qwen3.5:9b"

    mgr = LocalOllamaManager()
    monkeypatch.setattr(
        mgr,
        "list_installed_models",
        lambda force=False: [
            "qwen2.5-coder:7b",
            "qwen3.5:4b",
            "qwen3.5:9b",
            "qwen3-vl:4b-instruct",
            "qwen3-vl:8b-instruct",
            "gemma4:e4b",
            "glm-ocr:latest",
        ],
    )
    assert mgr.pick_ocr_model() == "glm-ocr:latest"
    assert mgr.pick_text_advisor_model() == "qwen3.5:4b"
    assert mgr.pick_vector_context_model() == "qwen3.5:4b"
    assert mgr.pick_vision_model() == "qwen3-vl:8b-instruct"
    assert mgr.pick_fast_vision_model() == "qwen3.5:4b"
    assert mgr.pick_coder_model() == "qwen2.5-coder:7b"
    assert mgr.rank_installed_models("coder") == ["qwen2.5-coder:7b", "qwen3.5:9b", "qwen3.5:4b"]
    assert "gemma4:e4b" in mgr.rank_installed_models("vision")
    assert "qwen3.5:9b" in mgr.rank_installed_models("vision")
    assert "qwen3.5:9b" not in mgr.rank_installed_models("fast_vision")
    assignments = mgr.get_task_assignments()
    assert assignments["asesor_actualizaciones_cad"]["modelo"] == "qwen3.5:4b"
    assert assignments["ocr_cajetin_y_tablas"]["modelo"] == "glm-ocr:latest"
    assert assignments["contexto_vectorial_pdf_dxf"]["modelo"] == "qwen3.5:4b"
    assert len(assignments["vision_piezas_simples_y_auditoria"]["ranking"]) >= 4

    # Si solo existe Qwen 3.5, también lo auto-selecciona priorizando 9B/4B en visión y 4B en rápido
    monkeypatch.setattr(mgr, "list_installed_models", lambda force=False: ["qwen3.5:9b", "qwen3.5:4b"])
    assert mgr.pick_fast_vision_model() == "qwen3.5:4b"

    # Isolate quota tracker for native provider test
    tracker = ModelQuotaTracker(state_path=tmp_path / "ollama_usage.json")
    monkeypatch.setattr("src.ai.local_ollama.quota_tracker", tracker)
    monkeypatch.setattr(local_ollama, "is_running", lambda force=False: True)

    seen_payloads = []

    class _FakePostResp:
        def __init__(self, body: dict):
            self._body = json.dumps(body).encode("utf-8")

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return self._body

    def fake_urlopen(req, timeout=240.0):
        payload = json.loads(req.data.decode("utf-8"))
        seen_payloads.append(payload)
        if len(seen_payloads) == 1:
            # Simula Ollama antiguo que rechaza `think` con HTTP 400 -> debe reintentar sin `think`
            raise urllib.error.HTTPError(
                req.full_url,
                400,
                "Bad Request",
                {},
                io.BytesIO(b'{"error":"invalid option think"}'),
            )
        if len(seen_payloads) == 2:
            # Simula Ollama/modelo que rechaza schema dict en `format` -> debe degradar a format="json"
            raise urllib.error.HTTPError(
                req.full_url,
                400,
                "Bad Request",
                {},
                io.BytesIO(b'{"error":"invalid format schema"}'),
            )
        return _FakePostResp({
            "message": {"content": "", "thinking": '{"complejidad": "simple", "confianza_local": 0.91}'},
            "prompt_eval_count": 120,
            "eval_count": 30,
        })

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    buf = Path(tmp_path / "p.png")
    _create_sample_png(buf)
    prov = OllamaNativeProvider(model="qwen3-vl:4b-instruct", tracking_id="ollama:qwen3-vl:4b-instruct")
    res = prov.analyze_images_structured(
        images=[(buf.read_bytes(), "image/png")],
        prompt="Clasifica",
        response_model=LocalTriageResult,
    )
    assert res.complejidad == "simple"
    assert res.confianza_local == pytest.approx(0.91)
    assert seen_payloads[0]["think"] is False
    assert isinstance(seen_payloads[0]["format"], dict)
    assert seen_payloads[0]["options"]["presence_penalty"] == 0.0
    assert "think" not in seen_payloads[1]
    assert seen_payloads[2]["format"] == "json"
    assert seen_payloads[2]["options"]["num_predict"] >= 4096
    assert tracker.get_model_status(settings.get_catalog_item("ollama:qwen3-vl:4b-instruct"))["used_today"] == 1


def test_multi_attempt_local_coder_repair_and_stagnation_guard(tmp_path: Path, monkeypatch):
    """9. Bucle multi-intento local con historial, pistas B-Rep, tope 1..20 y corte por estancamiento (0 cuota cloud)."""
    import src.web.app as web_app

    hints = vcd_mod.VisualCadDesignerAgent._build_local_repair_hints(
        "the bend zone (4.524 mm wide) reaches a corner of the sheet's outline\n"
        "the fold line must lie on a flat face of the sheet"
    )
    assert "reaches a corner" in hints
    assert "flat face" in hints

    monkeypatch.setattr(settings, "active_model_choice", "gemini:gemini-3.5-flash-lite")
    monkeypatch.setattr(settings, "hybrid_local_enabled", True)
    monkeypatch.setattr(settings, "local_3d_cad_enabled", True)
    monkeypatch.setattr(settings, "sensenova_api_key", "")
    monkeypatch.setattr(settings, "ollama_max_local_repairs", 4)
    monkeypatch.setattr(local_ollama, "pick_coder_model", lambda force=False: "qwen2.5-coder:7b")
    monkeypatch.setattr(local_ollama, "pick_vision_model", lambda force=False: None)
    monkeypatch.setattr(local_ollama, "pick_fast_vision_model", lambda force=False: None)

    cloud_repairs = []
    monkeypatch.setattr(
        vcd_mod,
        "run_with_model_fallback",
        lambda role, fn: cloud_repairs.append(1) or pytest.fail("No debía usar cloud si local converge"),
    )

    job_dir = tmp_path / "multi_local_job"
    (job_dir / "inputs").mkdir(parents=True, exist_ok=True)
    _create_sample_png(job_dir / "inputs" / "canal.png")

    broken_spec = ModelSpec(
        job_id="multi_local_job",
        nombre_pieza="Canal multi-reparación",
        unidades="mm",
        estrategia=EstrategiaConstruccion(
            que_estoy_viendo="Canal L 100x60x25",
            familia_pieza="chapa_metalica",
            subtipo_pieza="canal_l",
            enfoque_modelado="ir_composicional_universal",
        ),
        material=EspecificacionMaterial(tipo="chapa_metalica", nombre="Acero", espesor="T"),
        parametros={
            "L": ParametroNombrado(nombre="L", valor=100.0, unidad="mm", origen=OrigenDato.USUARIO, confianza=1.0),
            "W": ParametroNombrado(nombre="W", valor=60.0, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.95),
            "H": ParametroNombrado(nombre="H", valor=25.0, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.95),
            "T": ParametroNombrado(nombre="T", valor=2.0, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.95),
        },
        cad_program=CadProgram(steps=[
            CadStep(id="s1", op="sheet_rules", params={"thickness": "T", "k_factor": 0.44, "bend_radius": 1.5}),
            CadStep(id="s2", op="sheet_base", params={"plane": "XY", "rect": {"p0": ["-L/2", "-W/2"], "p1": ["L/2", "W/2"]}}),
            CadStep(id="s3", op="sheet_edge_flange", params={"edge_selector": [[900.0, 900.0, 0.0]], "height": "H"}),
        ]),
        verificacion_esperada=ExpectedVerification(bbox_mm=[100.0, 60.0, 25.0], is_sheet_metal=True),
        origen_interpretacion="ia_multimodal",
    )
    (job_dir / "model_spec.json").write_text(broken_spec.model_dump_json(indent=2), encoding="utf-8")

    attempts = []

    def fake_coder(model, prompt, response_model, system_prompt="", images=None, **kw):
        attempts.append(prompt)
        if len(attempts) == 1:
            # 1ra reparación local cambia a otra coordenada aún errónea (pero distinta -> no estancada)
            return VisualRepairResponse(
                diagnostico="Intento 1 aún fuera de borde",
                cad_program=CadProgram(steps=[
                    CadStep(id="s1", op="sheet_rules", params={"thickness": "T", "k_factor": 0.44, "bend_radius": 1.5}),
                    CadStep(id="s2", op="sheet_base", params={"plane": "XY", "rect": {"p0": ["-L/2", "-W/2"], "p1": ["L/2", "W/2"]}}),
                    CadStep(id="s3", op="sheet_edge_flange", params={"edge_selector": [[400.0, 400.0, 0.0]], "height": "H"}),
                ]),
            )
        # 2da reparación local recibe historial previo y resuelve limpiamente
        assert "HISTORIAL DE INTENTOS PREVIOS FALLIDOS" in prompt
        return VisualRepairResponse(
            diagnostico="Intento 2 corrige con EdgeSelector X at_y=min",
            cad_program=CadProgram(steps=[
                CadStep(id="s1", op="sheet_rules", params={"thickness": "T", "k_factor": 0.44, "bend_radius": 1.5}),
                CadStep(id="s2", op="sheet_base", params={"plane": "XY", "rect": {"p0": ["-L/2", "-W/2"], "p1": ["L/2", "W/2"]}}),
                CadStep(
                    id="s3",
                    op="sheet_edge_flange",
                    params={
                        "edge_selector": EdgeSelector(axis="X", at_y="min", at_z="max").model_dump(),
                        "height": "H",
                        "angle": 90.0,
                        "position": "inside",
                    },
                ),
            ]),
        )

    monkeypatch.setattr(local_ollama, "chat_structured", fake_coder)

    orig_work = web_app.WORK_DIR
    orig_max = settings.ollama_max_local_repairs
    try:
        web_app.WORK_DIR = tmp_path
        client = TestClient(web_app.app)

        r_tog = client.post("/api/hybrid-local/toggle", json={"enabled": True, "max_local_repairs": 20})
        assert r_tog.status_code == 200
        assert settings.ollama_max_local_repairs == 20
        assert r_tog.json()["hybrid_local"]["max_local_repairs"] == 20

        resp = client.post("/api/jobs/multi_local_job/approve")
        assert resp.status_code == 200
        body = resp.json()
        assert body["estado"] == "aprobado", body
        assert body["local_repairs_used"] == 2
        assert body["cloud_repairs_used"] == 0
        assert len(attempts) == 2
        assert cloud_repairs == []

        # Caso estancamiento: si el coder repite el mismo cad_program, corta en intento 1 en vez de gastar los 20
        stag_dir = tmp_path / "stagnated_job"
        (stag_dir / "inputs").mkdir(parents=True, exist_ok=True)
        _create_sample_png(stag_dir / "inputs" / "canal.png")
        stag_spec = broken_spec.model_copy(update={"job_id": "stagnated_job"})
        (stag_dir / "model_spec.json").write_text(stag_spec.model_dump_json(indent=2), encoding="utf-8")

        stag_calls = []
        monkeypatch.setattr(
            local_ollama,
            "chat_structured",
            lambda **kw: stag_calls.append(1) or VisualRepairResponse(
                diagnostico="Repite igual",
                cad_program=stag_spec.cad_program,
            ),
        )
        monkeypatch.setattr(settings, "active_model_choice", "ollama:qwen3-vl:8b-instruct")
        r_stag = client.post("/api/jobs/stagnated_job/approve")
        assert r_stag.status_code == 200
        sbody = r_stag.json()
        assert sbody["estado"] == "error_compilacion"
        assert sbody["local_repairs_used"] == 1
        assert sbody["cloud_repairs_used"] == 0
        assert len(stag_calls) == 1
    finally:
        settings.ollama_max_local_repairs = orig_max
        web_app.WORK_DIR = orig_work


def test_enriched_vector_digest_correspondence_radii_and_diagonals(tmp_path: Path):
    """10. El digest vectorial determinista calcula correspondencia entre vistas, radios y segmentos diagonales."""
    from src.extractors import extract_evidence
    from src.exporters.vector_dxf_builder import extract_vector_views_digest

    pdf_src = Path(__file__).resolve().parent.parent / "samples" / "guarda_seguridad.pdf"
    assert pdf_src.exists()
    ev, _ = extract_evidence(pdf_src, job_id="digest_enriched_test", output_dir=tmp_path / "ev")
    digest = extract_vector_views_digest(pdf_src, ev, output_dir=tmp_path / "cad", job_id="digest_enriched_test")
    assert digest is not None
    corr = digest.get("correspondencia_vistas") or {}
    assert corr.get("coincidencia_ortogonal") is True
    bbox_est = corr.get("bbox_3d_estimado_mm") or []
    assert len(bbox_est) == 3
    assert any(abs(v - 80.0) <= 1.5 for v in bbox_est)
    assert any(abs(v - 60.0) <= 1.5 for v in bbox_est)
    assert any(abs(v - 25.0) <= 1.5 for v in bbox_est)
    assert corr.get("hay_cortes_diagonales") is True
    assert any(v.get("segmentos_principales_mm") for v in digest["vistas_mm"])


def test_run_with_model_fallback_fast_fail_on_transient_errors(tmp_path: Path, monkeypatch):
    """11. run_with_model_fallback corta rápido tras max_transient_rotations en lugar de ciclar minutos."""
    import sys
    from src.ai.quota_tracker import ModelQuotaTracker

    tracker = ModelQuotaTracker(state_path=tmp_path / "ff_usage.json")
    monkeypatch.setattr(sys.modules["src.ai.quota_tracker"], "quota_tracker", tracker)
    monkeypatch.setattr(ai_mod, "quota_tracker", tracker)

    orig_choice = settings.active_model_choice
    orig_gkey = settings.gemini_api_key
    orig_okey = settings.openrouter_api_key
    try:
        settings.gemini_api_key = "fake-gem-key"
        settings.openrouter_api_key = "fake-or-key"
        settings.set_active_choice("gemini:gemini-3.8-flash")
        calls: list[str] = []

        class FailingProv:
            def run_once(self):
                calls.append(settings.active_model_choice)
                raise ValueError("Expecting value: line 1 column 1 (char 0) Texto recibido: The user")

        monkeypatch.setattr(ai_mod, "get_vision_provider", lambda: FailingProv())
        with pytest.raises(ConnectionRefusedError, match="Corte rápido"):
            ai_mod.run_with_model_fallback("vision", lambda p: p.run_once(), max_transient_rotations=3)
        assert len(calls) == 3
    finally:
        settings.gemini_api_key = orig_gkey
        settings.openrouter_api_key = orig_okey
        settings.set_active_choice(orig_choice)

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import ezdxf
import pytest
from PIL import Image
from fastapi.testclient import TestClient

import src.ai as ai_mod
import src.agents.visual_cad_designer as vcd_mod
import src.web.app as web_app
from src.agents.visual_cad_designer import (
    ParametroItemIA,
    VisualCadDesignResponse,
    VisualCadDesignerAgent,
    VisualRepairResponse,
)
from src.ai.base import QuotaExhaustedError
from src.ai.openai_compat import OpenAICompatibleProvider
from src.ai.quota_tracker import ModelQuotaTracker
from src.config import DEFAULT_OPENROUTER_FREE_CAD_CODER, settings
from src.exporters.vector_dxf_builder import extract_vector_views_digest
from src.extractors import extract_evidence
from src.models.cad_ir import CadProgram, CadStep, EdgeSelector, ExpectedVerification
from src.models.model_spec import (
    EspecificacionMaterial,
    EstrategiaConstruccion,
    ModelSpec,
    OrigenDato,
    ParametroNombrado,
)


BASE_DIR = Path(__file__).resolve().parent.parent
PRUEBA_DIR = BASE_DIR / "archivos de prueba (no son para generar plantillas constructivas)"


def _isolate_quota(tmp_path: Path, monkeypatch) -> ModelQuotaTracker:
    tracker = ModelQuotaTracker(state_path=tmp_path / "usage.json")
    monkeypatch.setattr(sys.modules["src.ai.quota_tracker"], "quota_tracker", tracker)
    monkeypatch.setattr(ai_mod, "quota_tracker", tracker)
    monkeypatch.setattr(sys.modules["src.ai.openai_compat"], "quota_tracker", tracker)
    return tracker


def test_extract_vector_views_digest_on_real_pdfs(tmp_path: Path):
    feismo_pdf = PRUEBA_DIR / "feismo.com-planp-chapa-metalica-pr_92e8d7208e8cb23649bd4c60eb483f1a.pdf"
    if feismo_pdf.exists():
        ev_f, _ = extract_evidence(feismo_pdf, job_id="dig_feismo", output_dir=tmp_path / "ev_feismo")
        dig_f = extract_vector_views_digest(
            feismo_pdf,
            ev_f,
            output_dir=tmp_path / "cad_feismo",
            job_id="dig_feismo",
        )
        assert dig_f is not None
        assert len(json.dumps(dig_f, separators=(",", ":"), ensure_ascii=False).encode("utf-8")) < 12 * 1024
        assert dig_f["tiene_desarrollo_plano"] is False
        assert dig_f["dxf_corte_path"] is None
        assert dig_f["dxf_vistas_path"] and Path(dig_f["dxf_vistas_path"]).exists()
        assert len(list(ezdxf.readfile(dig_f["dxf_vistas_path"]).modelspace())) > 0
        # Non-isometric views prioritized before isometric views
        tipos = [v["tipo"] for v in dig_f["vistas_mm"]]
        if "isometrica" in tipos:
            first_iso = tipos.index("isometrica")
            assert all(t == "isometrica" for t in tipos[first_iso:])

    part_pdf = PRUEBA_DIR / "part-001-drawing.pdf"
    if part_pdf.exists():
        ev_p, _ = extract_evidence(part_pdf, job_id="dig_part", output_dir=tmp_path / "ev_part")
        dig_p = extract_vector_views_digest(
            part_pdf,
            ev_p,
            output_dir=tmp_path / "cad_part",
            job_id="dig_part",
        )
        assert dig_p is not None
        assert len(json.dumps(dig_p, separators=(",", ":"), ensure_ascii=False).encode("utf-8")) < 12 * 1024
        assert dig_p["tiene_desarrollo_plano"] is True
        assert dig_p["espesor_mm"] == 2.0
        assert dig_p["dxf_corte_path"] and Path(dig_p["dxf_corte_path"]).exists()
        assert dig_p["dxf_vistas_path"] and Path(dig_p["dxf_vistas_path"]).exists()
        assert len(list(ezdxf.readfile(dig_p["dxf_corte_path"]).modelspace())) > 0


def test_openai_compat_compact_schema_and_max_tokens(tmp_path: Path, monkeypatch):
    _isolate_quota(tmp_path, monkeypatch)

    compact_schema = OpenAICompatibleProvider._compact_json_schema(VisualCadDesignResponse)
    pretty_schema = json.dumps(VisualCadDesignResponse.model_json_schema(), indent=2, ensure_ascii=False)
    assert '"title":' not in compact_schema
    assert len(compact_schema) < len(pretty_schema) * 0.7

    prov = OpenAICompatibleProvider(
        base_url="https://openrouter.ai/api/v1",
        api_key="fake-or-key",
        model="nvidia/nemotron-3-ultra-550b-a55b:free",
        tracking_id="openrouter:nvidia/nemotron-3-ultra-550b-a55b:free",
    )
    captured: dict = {}

    def fake_create(**kwargs):
        captured.update(kwargs)
        payload = VisualRepairResponse(
            diagnostico="OK",
            cad_program=CadProgram(steps=[
                CadStep(id="s1", op="extrude", params={"plane": "XY", "rectangles": [{"p0": [0, 0], "p1": [10, 10]}], "distance": 5.0})
            ]),
        ).model_dump_json()
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=payload))],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=20, total_tokens=30),
        )

    monkeypatch.setattr(prov.client.chat.completions, "create", fake_create)
    res = prov.generate_structured("repara", VisualRepairResponse, system_prompt="sys")
    assert res.diagnostico == "OK"
    assert captured.get("max_tokens") == 12288
    assert captured.get("extra_body") == {"reasoning": {"effort": "low"}}


def test_cloud_coder_550b_repair_rotation_and_user_lock(tmp_path: Path, monkeypatch):
    tracker = _isolate_quota(tmp_path, monkeypatch)
    orig_choice = settings.active_model_choice
    orig_skey = settings.sensenova_api_key
    orig_okey = settings.openrouter_api_key
    orig_mkey = settings.mistral_api_key
    try:
        settings.sensenova_api_key = ""
        settings.openrouter_api_key = "fake-or-key"
        settings.mistral_api_key = ""
        settings.set_active_choice("openrouter:nvidia/nemotron-3.5-super-vl:free")
        assert tracker._default_limit_for(f"openrouter:{DEFAULT_OPENROUTER_FREE_CAD_CODER[0]}") in (50, 1000)

        job_dir = tmp_path / "cloud_coder_unit"
        (job_dir / "cad").mkdir(parents=True, exist_ok=True)
        (job_dir / "cad" / "vector_views_digest.json").write_text(
            json.dumps({"espesor_mm": 2.0, "vistas_mm": [{"id": "v1", "ancho_mm": 150.0, "alto_mm": 60.0}]}),
            encoding="utf-8",
        )

        spec = ModelSpec(
            job_id="cloud_coder_unit",
            nombre_pieza="Canal Cloud 550B",
            unidades="mm",
            estrategia=EstrategiaConstruccion(familia_pieza="chapa_metalica"),
            material=EspecificacionMaterial(tipo="chapa_metalica", nombre="Acero", espesor="T"),
            parametros={
                "L": ParametroNombrado(nombre="L", valor=150.0, unidad="mm", origen=OrigenDato.USUARIO, confianza=1.0),
                "T": ParametroNombrado(nombre="T", valor=2.0, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.95),
            },
            cad_program=CadProgram(steps=[
                CadStep(id="s1", op="sheet_rules", params={"thickness": "T", "k_factor": 0.44, "bend_radius": 1.5}),
                CadStep(id="s2", op="sheet_base", params={"plane": "XY", "rect": {"p0": ["-L/2", -30], "p1": ["L/2", 30]}}),
            ]),
        )

        # Caso A: 550B sufre RPM 429 temporal -> rota a nemotron-3.5-lightning y preserva L=150 de usuario
        tried_models: list[str] = []
        prompts_seen: list[str] = []

        def fake_gen_struct(self, prompt, response_model, system_prompt="", temperature=0.1, max_tokens=8192):
            tried_models.append(self.model)
            prompts_seen.append(prompt)
            if self.model == DEFAULT_OPENROUTER_FREE_CAD_CODER[0]:
                raise QuotaExhaustedError(self.tracking_id, reason="temporarily rate-limited upstream", status_code=429, is_daily=False)
            return VisualRepairResponse(
                diagnostico="Corregido con lightning",
                parametros=[ParametroItemIA(nombre="L", valor=999.0)],
                cad_program=spec.cad_program,
            )

        monkeypatch.setattr(OpenAICompatibleProvider, "generate_structured", fake_gen_struct)
        designer = VisualCadDesignerAgent(job_dir=job_dir)
        fixed = designer.repair_program_cloud_coder(spec, "error edge selector")

        assert fixed is not None
        assert tried_models == list(DEFAULT_OPENROUTER_FREE_CAD_CODER[:2])
        assert "GEOMETRIA VECTORIAL 1:1 MM" in prompts_seen[0]
        assert fixed.parametros["L"].valor == 150.0  # OrigenDato.USUARIO bloqueado
        assert tracker.is_in_cooldown(f"openrouter:{DEFAULT_OPENROUTER_FREE_CAD_CODER[0]}") is True

        # Caso B: Agotamiento diario compartido ("free-models-per-day") marca todos y corta inmediatamente
        calls_daily: list[str] = []

        def fake_daily_exhausted(self, prompt, response_model, system_prompt="", temperature=0.1, max_tokens=8192):
            calls_daily.append(self.model)
            raise QuotaExhaustedError(self.tracking_id, reason="Rate limit exceeded: free-models-per-day", status_code=429, is_daily=True)

        monkeypatch.setattr(OpenAICompatibleProvider, "generate_structured", fake_daily_exhausted)
        res_none = designer.repair_program_cloud_coder(spec, "error 2")
        assert res_none is None
        assert len(calls_daily) == 1  # Empezó en el segundo (el primero estaba en cooldown) y cortó sin probar el tercero
        for m in DEFAULT_OPENROUTER_FREE_CAD_CODER:
            assert tracker.is_exhausted(f"openrouter:{m}") is True
    finally:
        settings.sensenova_api_key = orig_skey
        settings.openrouter_api_key = orig_okey
        settings.mistral_api_key = orig_mkey
        settings.set_active_choice(orig_choice)


def test_approve_job_escalates_to_550b_cloud_coder_repair(tmp_path: Path, monkeypatch):
    tracker = _isolate_quota(tmp_path, monkeypatch)
    orig_work = web_app.WORK_DIR
    orig_choice = settings.active_model_choice
    orig_hybrid = settings.hybrid_local_enabled
    orig_skey = settings.sensenova_api_key
    orig_okey = settings.openrouter_api_key
    orig_mkey = settings.mistral_api_key
    try:
        web_app.WORK_DIR = tmp_path
        settings.hybrid_local_enabled = False
        settings.sensenova_api_key = ""
        settings.openrouter_api_key = "fake-or-key"
        settings.mistral_api_key = ""
        settings.set_active_choice("openrouter:nvidia/nemotron-3.5-super-vl:free")

        monkeypatch.setattr(
            vcd_mod,
            "run_with_model_fallback",
            lambda *a, **kw: pytest.fail("No debía escalar a reparación multimodal si el coder 550B lo resolvió antes"),
        )

        job_dir = tmp_path / "cloud550_job"
        (job_dir / "inputs").mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (120, 120), "white").save(job_dir / "inputs" / "pieza.png")

        broken_spec = ModelSpec(
            job_id="cloud550_job",
            nombre_pieza="Canal Cloud 550B Approve",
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

        coder_calls: list[str] = []

        def fake_550b_repair(self, prompt, response_model, system_prompt="", temperature=0.1, max_tokens=8192):
            coder_calls.append(self.model)
            return VisualRepairResponse(
                diagnostico="Reemplaza coordenada fuera de borde por EdgeSelector X at_y=min",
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

        monkeypatch.setattr(OpenAICompatibleProvider, "generate_structured", fake_550b_repair)

        client = TestClient(web_app.app)
        resp = client.post("/api/jobs/cloud550_job/approve")
        assert resp.status_code == 200
        body = resp.json()
        assert body["estado"] == "aprobado", body
        assert body["local_repairs_used"] == 0
        assert body["cloud_coder_repairs_used"] == 1
        assert body["cloud_repairs_used"] == 0
        assert coder_calls == [DEFAULT_OPENROUTER_FREE_CAD_CODER[0]]
        assert not tracker.is_exhausted(f"openrouter:{DEFAULT_OPENROUTER_FREE_CAD_CODER[0]}")
    finally:
        settings.hybrid_local_enabled = orig_hybrid
        settings.sensenova_api_key = orig_skey
        settings.openrouter_api_key = orig_okey
        settings.mistral_api_key = orig_mkey
        settings.set_active_choice(orig_choice)
        web_app.WORK_DIR = orig_work


def test_ollama_manual_only_and_default_hybrid_local_disabled(tmp_path: Path, monkeypatch):
    from src.config import AVAILABLE_INTERPRETER_MODELS, Settings

    monkeypatch.delenv("HYBRID_LOCAL_ENABLED", raising=False)
    monkeypatch.delenv("LOCAL_3D_CAD_ENABLED", raising=False)
    monkeypatch.delenv("LOCAL_TEXT_ASSIST_ENABLED", raising=False)
    fresh_settings = Settings()
    assert fresh_settings.hybrid_local_enabled is False
    assert fresh_settings.local_3d_cad_enabled is False
    assert fresh_settings.local_text_assist_enabled is True

    ollama_entries = [m for m in AVAILABLE_INTERPRETER_MODELS if str(m.get("id", "")).startswith("ollama:")]
    ollama_ids = [m["id"] for m in ollama_entries]
    assert "ollama:qwen3.5:9b" in ollama_ids
    assert "ollama:gemma4:e4b" in ollama_ids
    assert "ollama:qwen3.5:4b" in ollama_ids
    assert all(m.get("manual_only") is True for m in ollama_entries)

    tracker = _isolate_quota(tmp_path, monkeypatch)
    monkeypatch.setattr(fresh_settings, "sensenova_api_key", "")
    monkeypatch.setattr(fresh_settings, "openrouter_api_key", "fake-or-key")
    monkeypatch.setattr(sys.modules["src.ai.quota_tracker"], "settings", fresh_settings)
    monkeypatch.setattr(tracker, "_is_ollama_running", lambda force=False: True)

    next_item = tracker.find_next_available_model()
    assert next_item is not None
    assert not next_item["id"].startswith("ollama:")

    # Aunque todas las IAs cloud se agoten y Ollama esté corriendo, nunca salta automáticamente a ollama:*
    for item in AVAILABLE_INTERPRETER_MODELS:
        if not item.get("manual_only") and item["id"] != "deterministic:local":
            tracker.mark_exhausted(item["id"], reason="quota_test")
    fallback_item = tracker.find_next_available_model()
    assert fallback_item is not None
    assert not fallback_item["id"].startswith("ollama:")


def test_openai_compat_extracts_json_from_reasoning_when_content_empty():
    msg_reason = SimpleNamespace(content="", reasoning='Razonamiento previo...\n{"nombre_pieza":"Omega","familia_pieza":"chapa_metalica"}')
    extracted = OpenAICompatibleProvider._extract_message_text(msg_reason)
    assert '"Omega"' in extracted

    parsed = OpenAICompatibleProvider._parse_json_to_model(
        'Texto de análisis largo {"bad": 1} seguido del resultado real:\n{"nombre_pieza":"Omega","familia_pieza":"chapa_metalica"}',
        VisualCadDesignResponse,
    )
    assert parsed.nombre_pieza == "Omega"
    assert parsed.familia_pieza == "chapa_metalica"


def test_feismo_vector_digest_filters_revision_table_and_detects_polygon_holes(tmp_path: Path):
    feismo_pdf = PRUEBA_DIR / "feismo.com-planp-chapa-metalica-pr_92e8d7208e8cb23649bd4c60eb483f1a.pdf"
    if not feismo_pdf.exists():
        pytest.skip("Archivo de prueba feismo.pdf no disponible")

    ev_f, _ = extract_evidence(feismo_pdf, job_id="feismo_v2", output_dir=tmp_path / "ev_feismo_v2")
    dig = extract_vector_views_digest(
        feismo_pdf,
        ev_f,
        output_dir=tmp_path / "cad_feismo_v2",
        job_id="feismo_v2",
    )
    assert dig is not None
    assert dig["espesor_mm"] == pytest.approx(2.0, abs=0.15)
    assert not any("revision" in str(v.get("tipo", "")).lower() for v in dig["vistas_mm"])
    total_holes = sum(len(v.get("perforaciones") or []) for v in dig["vistas_mm"])
    assert total_holes >= 6
    all_diams = [
        h["d"]
        for v in dig["vistas_mm"]
        for h in (v.get("perforaciones") or [])
    ]
    assert all(3.7 <= d <= 4.3 for d in all_diams), all_diams


def test_image_vectorizer_to_dxf_and_mass_quote(tmp_path: Path):
    from PIL import ImageDraw
    from src.exporters.image_vectorizer import vectorize_image_to_dxf

    img_path = tmp_path / "chapa_imagen.png"
    img = Image.new("RGB", (600, 400), "white")
    draw = ImageDraw.Draw(img)
    # Contorno exterior negro 400x200 px y 2 perforaciones Ø 40 px -> a 0.5 mm/px => 200x100 mm + 2x Ø20 mm
    draw.rectangle([100, 100, 500, 300], outline="black", width=4)
    draw.ellipse([160, 180, 200, 220], outline="black", width=4)
    draw.ellipse([400, 180, 440, 220], outline="black", width=4)
    img.save(img_path)

    res_vec, dig = vectorize_image_to_dxf(
        image_path=img_path,
        output_dir=tmp_path / "vec_out",
        job_id="img_vec",
        scale_mm_per_px=0.5,
    )
    assert res_vec is not None
    assert dig is not None
    assert res_vec.dxf_vistas_path and Path(res_vec.dxf_vistas_path).exists()
    assert res_vec.largo_mm == pytest.approx(200.0, abs=3.0)
    assert res_vec.ancho_mm == pytest.approx(100.0, abs=3.0)
    assert res_vec.total_perforaciones >= 2

    dxf_doc = ezdxf.readfile(res_vec.dxf_vistas_path)
    circles = [e for e in dxf_doc.modelspace() if e.dxftype() == "CIRCLE"]
    assert len(circles) >= 2


def test_constructive_plan_two_stage_job_detail_and_extra_review(tmp_path: Path, monkeypatch):
    from PIL import ImageDraw
    from src.agents.visual_cad_designer import ConstructivePlanReport, PiezaConstructivaItem
    import src.agents.critico_agent as crit_mod
    import src.agents.modelador_agent as mod_mod

    _isolate_quota(tmp_path, monkeypatch)
    orig_work = web_app.WORK_DIR
    orig_hybrid = settings.hybrid_local_enabled
    orig_choice = settings.active_model_choice
    try:
        web_app.WORK_DIR = tmp_path
        settings.hybrid_local_enabled = False
        settings.set_active_choice("openrouter:nvidia/nemotron-3.5-super-vl:free")

        job_id = "two_stage_job"
        job_dir = tmp_path / job_id
        inputs_dir = job_dir / "inputs"
        inputs_dir.mkdir(parents=True, exist_ok=True)
        png_path = inputs_dir / "pieza_multi.png"
        img = Image.new("RGB", (320, 220), "white")
        draw = ImageDraw.Draw(img)
        draw.rectangle([40, 40, 280, 180], outline="black", width=3)
        img.save(png_path)

        ev, _ = extract_evidence(png_path, job_id=job_id, output_dir=job_dir)
        captured_prompts: list[str] = []

        class FakeVisionProv:
            supports_native_pdf = False

            def analyze_images_structured(self, images, prompt, response_model, system_prompt=""):
                captured_prompts.append(prompt)
                if response_model is ConstructivePlanReport:
                    return ConstructivePlanReport(
                        resumen_contextual="Placa con 2 piezas en el mismo archivo",
                        tipo_objeto="Soporte doble",
                        cantidad_piezas_en_archivo=2,
                        hay_multiples_piezas=True,
                        piezas=[
                            PiezaConstructivaItem(nombre="Placa Principal", familia_pieza="chapa_metalica", espesor_mm=2.0, cantidad_pliegues=2),
                            PiezaConstructivaItem(nombre="Escuadra Auxiliar", familia_pieza="chapa_metalica", espesor_mm=2.0, cantidad_pliegues=1),
                        ],
                        estrategia_cad_recomendada="sheet_contour en YZ + extrude(cut)",
                        pasos_parametricos=["1. Crear contorno base YZ", "2. Cortar muesca", "3. Perforar"],
                    )
                return VisualCadDesignResponse(
                    nombre_pieza="Soporte doble",
                    familia_pieza="chapa_metalica",
                    cad_program=CadProgram(steps=[
                        CadStep(id="s1", op="sheet_rules", params={"thickness": 2.0, "k_factor": 0.44}),
                        CadStep(id="s2", op="sheet_base", params={"plane": "XY", "rect": {"p0": [-50.0, -30.0], "p1": [50.0, 30.0]}}),
                    ]),
                    verificacion_esperada=ExpectedVerification(bbox_mm=[100.0, 60.0, 2.0], is_sheet_metal=True),
                )

        monkeypatch.setattr(vcd_mod, "run_with_model_fallback", lambda role, fn, **kw: fn(FakeVisionProv()))
        designer = VisualCadDesignerAgent(job_dir=job_dir)
        _, spec, _ = designer.run(input_file=png_path, evidencia=ev, job_id=job_id)

        assert len(captured_prompts) == 2
        assert "ETAPA 1" in captured_prompts[0]
        assert "PLAN CONSTRUCTIVO PARAMÉTRICO" in captured_prompts[1]
        assert (job_dir / "cad" / "plan_constructivo.json").exists()
        assert "Plan Constructivo Paramétrico" in (job_dir / "resumen_interpretacion.md").read_text(encoding="utf-8")
        assert spec.nombre_pieza == "Soporte doble"

        client = TestClient(web_app.app)
        detail = client.get(f"/api/jobs/{job_id}").json()
        assert detail["plan_constructivo"]["hay_multiples_piezas"] is True
        assert detail["plan_constructivo"]["cantidad_piezas_en_archivo"] == 2

        audit_flags: list[bool] = []
        monkeypatch.setattr(
            mod_mod.ModeladorAgent,
            "run",
            lambda self, jid: SimpleNamespace(
                success=True,
                modo_ejecucion="headless_test",
                step_path=None,
                stl_path=None,
                sc_path=str(job_dir / "cad" / f"{jid}.sc"),
                screenshots={},
                medidas={"bodies": [{"bbox_mm": [100.0, 60.0, 2.0]}]},
                assembly_bom=[],
                errores=[],
                advertencias=[],
            ),
        )

        def fake_crit_run(self, jid, iteration=1, visual_audit_ia=False, prefer_local_audit=True):
            audit_flags.append(bool(visual_audit_ia))
            return {"aprobado": True, "iteracion": iteration, "discrepancias": []}

        monkeypatch.setattr(crit_mod.CriticoAgent, "run", fake_crit_run)

        r_default = client.post(f"/api/jobs/{job_id}/approve")
        assert r_default.status_code == 200
        r_extra = client.post(f"/api/jobs/{job_id}/approve?revision_extra_ia=true")
        assert r_extra.status_code == 200
        assert audit_flags == [False, True]
    finally:
        settings.hybrid_local_enabled = orig_hybrid
        settings.set_active_choice(orig_choice)
        web_app.WORK_DIR = orig_work


def test_anti_mutilation_guard_blocks_l_simplification(tmp_path: Path, monkeypatch):
    _isolate_quota(tmp_path, monkeypatch)
    orig_skey = settings.sensenova_api_key
    orig_okey = settings.openrouter_api_key
    orig_mkey = settings.mistral_api_key
    orig_choice = settings.active_model_choice
    try:
        settings.sensenova_api_key = ""
        settings.openrouter_api_key = "fake-or-key"
        settings.mistral_api_key = ""
        settings.set_active_choice("openrouter:nvidia/nemotron-3.5-super-vl:free")

        omega_spec = ModelSpec(
            job_id="omega_guard",
            nombre_pieza="Omega 6 agujeros",
            unidades="mm",
            estrategia=EstrategiaConstruccion(familia_pieza="chapa_metalica"),
            material=EspecificacionMaterial(tipo="chapa_metalica", nombre="Acero", espesor=2.0),
            cad_program=CadProgram(steps=[
                CadStep(id="s1", op="sheet_rules", params={"thickness": 2.0}),
                CadStep(id="s2", op="sheet_base", params={"plane": "XY", "rect": {"p0": [-30.0, -40.0], "p1": [30.0, 40.0]}, "holes": [{"center": [float(i), 0.0], "diameter": 4.0} for i in range(6)]}),
                CadStep(id="s3", op="sheet_edge_flange", params={"edge_selector": {"axis": "X", "at_y": "min"}, "height": 20.0, "then": [{"angle": 90.0, "height": 15.0}]}),
                CadStep(id="s4", op="sheet_edge_flange", params={"edge_selector": {"axis": "X", "at_y": "max"}, "height": 20.0, "then": [{"angle": 90.0, "height": 15.0}]}),
            ]),
            verificacion_esperada=ExpectedVerification(bbox_mm=[60.0, 80.0, 20.0], is_sheet_metal=True, expected_holes_count=6),
        )

        # Parche mutilado a una "L" simple (solo 1 pliegue, 0 perforaciones)
        mutilated = VisualRepairResponse(
            diagnostico="Simplificado a L",
            cad_program=CadProgram(steps=[
                CadStep(id="s1", op="sheet_rules", params={"thickness": 2.0}),
                CadStep(id="s2", op="sheet_base", params={"plane": "XY", "rect": {"p0": [-30.0, -40.0], "p1": [30.0, 40.0]}}),
                CadStep(id="s3", op="sheet_edge_flange", params={"edge_selector": {"axis": "X", "at_y": "min"}, "height": 20.0}),
            ]),
        )
        is_mut, reason = VisualCadDesignerAgent._is_mutilated_repair(omega_spec, mutilated)
        assert is_mut is True
        assert "mutiló pliegues" in reason or "perforaciones" in reason

        calls = []

        def fake_coder(self, prompt, response_model, system_prompt="", temperature=0.1, max_tokens=8192):
            calls.append(self.model)
            return mutilated

        monkeypatch.setattr(OpenAICompatibleProvider, "generate_structured", fake_coder)
        designer = VisualCadDesignerAgent(job_dir=tmp_path / "omega_guard")
        repaired = designer.repair_program_cloud_coder(omega_spec, "bend zone error")
        assert repaired is None
        assert len(calls) == len(DEFAULT_OPENROUTER_FREE_CAD_CODER)
    finally:
        settings.sensenova_api_key = orig_skey
        settings.openrouter_api_key = orig_okey
        settings.mistral_api_key = orig_mkey
        settings.set_active_choice(orig_choice)


def test_feature_counter_counts_mirror_and_patterns():
    prog = CadProgram(steps=[
        CadStep(id="s1", op="sheet_rules", params={"thickness": 2.0}),
        CadStep(id="s2", op="sheet_base", params={"plane": "XY", "rect": {"p0": [-39.0, -18.0], "p1": [39.0, 18.0]}}),
        CadStep(id="s3", op="sheet_edge_flange", params={"edge_selector": {"axis": "X", "at_y": "min"}, "height": 20.0, "then": [{"angle": 90.0, "height": 10.0}]}),
        CadStep(id="s4", op="hole", params={"plane": "XY", "centers": [[-29.0, -24.0]], "diameter": 4.0}),
        CadStep(id="s5", op="pattern_rectangular", params={"dir1": [1, 0, 0], "count1": 3, "spacing1": 29.0}),
        CadStep(id="s6", op="mirror", params={"plane": "XZ"}),
    ])
    bends, holes = VisualCadDesignerAgent._count_cad_program_features(prog)
    assert bends == 4
    assert holes == 6


def test_validate_stage2_and_mutilation_against_constructive_plan():
    from src.agents.visual_cad_designer import ConstructivePlanReport, PiezaConstructivaItem

    plan = ConstructivePlanReport(
        tipo_objeto="Guarda omega",
        cantidad_piezas_en_archivo=1,
        hay_multiples_piezas=False,
        piezas=[PiezaConstructivaItem(nombre="Guarda", familia_pieza="chapa_metalica", cantidad_pliegues=4, cantidad_perforaciones=6)],
    )
    u_simple = VisualCadDesignResponse(
        nombre_pieza="U simple incompleta",
        familia_pieza="chapa_metalica",
        cad_program=CadProgram(steps=[
            CadStep(id="s1", op="sheet_rules", params={"thickness": 2.0}),
            CadStep(id="s2", op="sheet_base", params={"plane": "XY", "rect": {"p0": [-39.0, -18.0], "p1": [39.0, 18.0]}}),
            CadStep(id="s3", op="sheet_edge_flange", params={"edge_selector": [{"axis": "X", "at_y": "min"}, {"axis": "X", "at_y": "max"}], "height": 20.0}),
        ]),
    )
    ok_bad, reason_bad = VisualCadDesignerAgent._validate_stage2_response(u_simple, plan)
    assert ok_bad is False
    assert "pliegues" in reason_bad

    omega_ok = VisualCadDesignResponse(
        nombre_pieza="Omega completa",
        familia_pieza="chapa_metalica",
        cad_program=CadProgram(steps=[
            CadStep(id="s1", op="sheet_rules", params={"thickness": 2.0}),
            CadStep(id="s2", op="sheet_contour", params={"plane": "YZ", "points": [[-30, 20], [-20, 20], [-20, 0], [20, 0], [20, 20], [30, 20]], "distance": 78.0}),
            CadStep(id="s3", op="hole", params={"plane": "XY", "centers": [[-29, 25], [0, 25], [29, 25], [-29, -25], [0, -25], [29, -25]], "diameter": 4.0}),
        ]),
    )
    ok_good, _ = VisualCadDesignerAgent._validate_stage2_response(omega_ok, plan)
    assert ok_good is True

    spec_deg = ModelSpec(
        job_id="deg_spec",
        nombre_pieza="Base",
        unidades="mm",
        estrategia=EstrategiaConstruccion(familia_pieza="chapa_metalica"),
        material=EspecificacionMaterial(tipo="chapa_metalica", nombre="Acero", espesor=2.0),
        cad_program=u_simple.cad_program,
    )
    is_mut, mut_msg = VisualCadDesignerAgent._is_mutilated_repair(
        spec_deg,
        VisualRepairResponse(diagnostico="Parche U", cad_program=u_simple.cad_program),
        constructive_plan=plan,
    )
    assert is_mut is True
    assert "Plan Etapa 1" in mut_msg


def test_empty_stage2_cad_program_triggers_autofallback_rotation(tmp_path: Path, monkeypatch):
    from PIL import ImageDraw
    from src.agents.visual_cad_designer import ConstructivePlanReport, PiezaConstructivaItem

    tracker = _isolate_quota(tmp_path, monkeypatch)
    orig_hybrid = settings.hybrid_local_enabled
    orig_choice = settings.active_model_choice
    orig_gkey = settings.gemini_api_key
    orig_skey = settings.sensenova_api_key
    orig_okey = settings.openrouter_api_key
    orig_mkey = settings.mistral_api_key
    try:
        settings.hybrid_local_enabled = False
        settings.gemini_api_key = "fake-gkey"
        settings.sensenova_api_key = ""
        settings.openrouter_api_key = "fake-okey"
        settings.mistral_api_key = ""
        settings.set_active_choice("gemini:gemini-3.8-flash")
        monkeypatch.setattr(tracker, "_is_ollama_running", lambda force=False: False)

        job_id = "rot_stage2_job"
        job_dir = tmp_path / job_id
        inputs_dir = job_dir / "inputs"
        inputs_dir.mkdir(parents=True, exist_ok=True)
        png_path = inputs_dir / "placa.png"
        im = Image.new("RGB", (220, 140), "white")
        ImageDraw.Draw(im).rectangle([20, 20, 200, 120], outline="black", width=3)
        im.save(png_path)
        ev, _ = extract_evidence(png_path, job_id=job_id, output_dir=job_dir)

        calls: list[tuple[str, str]] = []

        class FakeRotateProv:
            supports_native_pdf = False

            def __init__(self, model_id: str):
                self.model_id = model_id

            def analyze_images_structured(self, images, prompt, response_model, system_prompt=""):
                calls.append((self.model_id, response_model.__name__))
                if response_model is ConstructivePlanReport:
                    return ConstructivePlanReport(
                        tipo_objeto="Placa",
                        cantidad_piezas_en_archivo=1,
                        piezas=[PiezaConstructivaItem(nombre="Placa", familia_pieza="chapa_metalica", cantidad_pliegues=0, cantidad_perforaciones=0)],
                    )
                if self.model_id == "gemini:gemini-3.8-flash":
                    # Simula respuesta degenerada con cad_program vacío
                    return VisualCadDesignResponse(nombre_pieza="Pieza interpretada", cad_program=CadProgram(steps=[]))
                return VisualCadDesignResponse(
                    nombre_pieza="Placa Rescatada",
                    familia_pieza="chapa_metalica",
                    cad_program=CadProgram(steps=[
                        CadStep(id="s1", op="sheet_rules", params={"thickness": 2.0}),
                        CadStep(id="s2", op="sheet_base", params={"plane": "XY", "rect": {"p0": [-50.0, -30.0], "p1": [50.0, 30.0]}}),
                    ]),
                    verificacion_esperada=ExpectedVerification(bbox_mm=[100.0, 60.0, 2.0], is_sheet_metal=True),
                )

        monkeypatch.setattr(ai_mod, "get_vision_provider", lambda: FakeRotateProv(settings.active_model_choice))
        _, spec, _ = VisualCadDesignerAgent(job_dir=job_dir).run(input_file=png_path, evidencia=ev, job_id=job_id)
        assert spec.nombre_pieza == "Placa Rescatada"
        assert ("gemini:gemini-3.8-flash", "VisualCadDesignResponse") in calls
        assert any(m != "gemini:gemini-3.8-flash" and r == "VisualCadDesignResponse" for m, r in calls)
    finally:
        settings.hybrid_local_enabled = orig_hybrid
        settings.gemini_api_key = orig_gkey
        settings.sensenova_api_key = orig_skey
        settings.openrouter_api_key = orig_okey
        settings.mistral_api_key = orig_mkey
        settings.set_active_choice(orig_choice)


def test_approve_job_extra_ai_escalates_to_550b_visual_repair(tmp_path: Path, monkeypatch):
    import src.agents.critico_agent as crit_mod
    import src.agents.modelador_agent as mod_mod

    _isolate_quota(tmp_path, monkeypatch)
    orig_work = web_app.WORK_DIR
    orig_hybrid = settings.hybrid_local_enabled
    orig_skey = settings.sensenova_api_key
    orig_okey = settings.openrouter_api_key
    orig_mkey = settings.mistral_api_key
    orig_choice = settings.active_model_choice
    try:
        web_app.WORK_DIR = tmp_path
        settings.hybrid_local_enabled = False
        settings.sensenova_api_key = ""
        settings.openrouter_api_key = "fake-or-key"
        settings.mistral_api_key = ""
        settings.set_active_choice("gemini:gemini-3.5-flash-lite")

        job_id = "vis550_job"
        job_dir = tmp_path / job_id
        (job_dir / "inputs").mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (120, 120), "white").save(job_dir / "inputs" / "pieza.png")

        spec = ModelSpec(
            job_id=job_id,
            nombre_pieza="Omega visual rescue",
            unidades="mm",
            estrategia=EstrategiaConstruccion(familia_pieza="chapa_metalica"),
            material=EspecificacionMaterial(tipo="chapa_metalica", nombre="Acero", espesor=2.0),
            cad_program=CadProgram(steps=[
                CadStep(id="s1", op="sheet_rules", params={"thickness": 2.0}),
                CadStep(id="s2", op="sheet_base", params={"plane": "XY", "rect": {"p0": [-39.0, -18.0], "p1": [39.0, 18.0]}}),
            ]),
            verificacion_esperada=ExpectedVerification(bbox_mm=[78.0, 60.0, 20.0], is_sheet_metal=True),
            origen_interpretacion="ia_multimodal",
        )
        (job_dir / "model_spec.json").write_text(spec.model_dump_json(indent=2), encoding="utf-8")

        monkeypatch.setattr(
            mod_mod.ModeladorAgent,
            "run",
            lambda self, jid: SimpleNamespace(
                success=True, modo_ejecucion="headless_test", step_path=None, stl_path=None,
                sc_path=str(job_dir / "cad" / f"{jid}.sc"), screenshots={},
                medidas={"bodies": [{"bbox_mm": [78.0, 36.0, 20.0]}]}, assembly_bom=[], errores=[], advertencias=[],
            ),
        )
        crit_calls = []

        def fake_crit(self, jid, iteration=1, visual_audit_ia=False, prefer_local_audit=True):
            crit_calls.append(iteration)
            if iteration <= 2:
                return {"aprobado": False, "iteracion": iteration, "instrucciones_para_interprete": ["Faltan alas exteriores"], "discrepancias": []}
            return {"aprobado": True, "iteracion": iteration, "discrepancias": []}

        monkeypatch.setattr(crit_mod.CriticoAgent, "run", fake_crit)
        monkeypatch.setattr(
            VisualCadDesignerAgent,
            "repair_program",
            lambda self, **kw: spec.model_copy(update={
                "cad_program": CadProgram(steps=[
                    CadStep(id="s1", op="sheet_rules", params={"thickness": 2.0}),
                    CadStep(id="s2", op="sheet_base", params={"plane": "XY", "rect": {"p0": [-39.0, -18.0], "p1": [39.0, 18.0]}}),
                    CadStep(id="s3", op="sheet_edge_flange", params={"edge_selector": {"axis": "X", "at_y": "min"}, "height": 20.0}),
                ])
            }),
        )

        coder_models = []

        def fake_550b(self, prompt, response_model, system_prompt="", temperature=0.1, max_tokens=6144):
            coder_models.append(self.model)
            return VisualRepairResponse(
                diagnostico="Canal omega completo con sheet_contour + agujeros",
                cad_program=CadProgram(steps=[
                    CadStep(id="s1", op="sheet_rules", params={"thickness": 2.0}),
                    CadStep(id="s2", op="sheet_contour", params={"plane": "YZ", "points": [[-30, 20], [-20, 20], [-20, 0], [20, 0], [20, 20], [30, 20]], "distance": 78.0}),
                    CadStep(id="s3", op="hole", params={"plane": "XY", "centers": [[-29, 25], [29, -25]], "diameter": 4.0}),
                ]),
            )

        monkeypatch.setattr(OpenAICompatibleProvider, "generate_structured", fake_550b)

        client = TestClient(web_app.app)
        resp = client.post(f"/api/jobs/{job_id}/approve?revision_extra_ia=true")
        assert resp.status_code == 200
        body = resp.json()
        assert body["estado"] == "aprobado", body
        assert body["cloud_repairs_used"] == 1
        assert body["visual_cloud_coder_used"] == 1
        assert coder_models == [DEFAULT_OPENROUTER_FREE_CAD_CODER[0]]
    finally:
        settings.hybrid_local_enabled = orig_hybrid
        settings.sensenova_api_key = orig_skey
        settings.openrouter_api_key = orig_okey
        settings.mistral_api_key = orig_mkey
        settings.set_active_choice(orig_choice)
        web_app.WORK_DIR = orig_work



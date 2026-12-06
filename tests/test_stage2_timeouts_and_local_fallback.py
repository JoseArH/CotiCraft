from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

import src.ai as ai_mod
import src.agents.visual_cad_designer as vcd_mod
from src.agents.visual_cad_designer import (
    ConstructivePlanReport,
    LocalVectorContextResult,
    PiezaConstructivaItem,
    VisualCadDesignerAgent,
    VisualCadDesignResponse,
)
from src.ai.quota_tracker import ModelQuotaTracker
from src.config import settings
from src.extractors import extract_evidence
from src.models.cad_ir import CadProgram, CadStep, ExpectedVerification


@pytest.fixture
def isolated_tracker(tmp_path: Path, monkeypatch):
    tracker = ModelQuotaTracker(state_path=tmp_path / "usage.json")
    monkeypatch.setattr(sys.modules["src.ai.quota_tracker"], "quota_tracker", tracker)
    monkeypatch.setattr(ai_mod, "quota_tracker", tracker)
    orig = (
        settings.active_model_choice,
        settings.gemini_api_key,
        settings.sensenova_api_key,
        settings.openrouter_api_key,
        settings.mistral_api_key,
    )
    settings.gemini_api_key = "fake-gemini-key"
    settings.sensenova_api_key = "fake-sn-key"
    settings.openrouter_api_key = ""
    settings.mistral_api_key = ""
    settings.set_active_choice("gemini:gemini-3.8-flash")
    yield tracker
    settings.gemini_api_key, settings.sensenova_api_key = orig[1], orig[2]
    settings.openrouter_api_key, settings.mistral_api_key = orig[3], orig[4]
    settings.set_active_choice(orig[0])


def test_build_provider_uses_timeout_override():
    gp = ai_mod._build_provider("gemini", "gemini-3.8-flash", "", "k")
    assert gp.timeout == 55.0  # default del proveedor sin override
    tok = ai_mod._REQUEST_TIMEOUT_OVERRIDE.set(150.0)
    try:
        gp2 = ai_mod._build_provider("gemini", "gemini-3.8-flash", "", "k")
        assert gp2.timeout == 150.0
        sp = ai_mod._build_provider("sensenova", "sensenova-6.8-flash", "", "k")
        assert sp.client.timeout == 150.0
    finally:
        ai_mod._REQUEST_TIMEOUT_OVERRIDE.reset(tok)
    sp_def = ai_mod._build_provider("sensenova", "sensenova-6.8-flash", "", "k")
    assert sp_def.client.timeout == 105.0


def test_complex_3d_sets_long_request_timeout(isolated_tracker, monkeypatch):
    monkeypatch.setattr(settings, "ai_timeout_complex_s", 150.0)
    monkeypatch.setattr(settings, "ai_total_budget_complex_s", 480.0)
    monkeypatch.setattr(ai_mod, "get_vision_provider", lambda: object())

    seen = ai_mod.run_with_model_fallback(
        "vision", lambda p: ai_mod._REQUEST_TIMEOUT_OVERRIDE.get(), task_type="complex_3d", estimated_tokens=11000
    )
    assert seen == pytest.approx(150.0, abs=1.0)
    # Tareas livianas mantienen el timeout por defecto del proveedor
    seen_default = ai_mod.run_with_model_fallback("vision", lambda p: ai_mod._REQUEST_TIMEOUT_OVERRIDE.get())
    assert seen_default is None
    assert ai_mod._REQUEST_TIMEOUT_OVERRIDE.get() is None


def test_heavy_timeout_retries_same_model_with_more_time(isolated_tracker, monkeypatch):
    monkeypatch.setattr(settings, "ai_timeout_complex_s", 100.0)
    monkeypatch.setattr(settings, "ai_total_budget_complex_s", 480.0)
    calls: list[tuple[str, float]] = []

    class FakeProv:
        def __init__(self, mid: str):
            self.mid = mid

        def run(self):
            calls.append((self.mid, ai_mod._REQUEST_TIMEOUT_OVERRIDE.get()))
            if len(calls) == 1:
                raise TimeoutError("The read operation timed out")
            return f"ok:{self.mid}"

    monkeypatch.setattr(ai_mod, "get_vision_provider", lambda: FakeProv(settings.active_model_choice))
    res = ai_mod.run_with_model_fallback("vision", lambda p: p.run(), task_type="complex_3d", estimated_tokens=11000)

    assert len(calls) == 2
    assert calls[0][0] == calls[1][0], "debe reintentar el mismo modelo"
    assert calls[0][1] == pytest.approx(100.0, abs=1.0)
    assert calls[1][1] == pytest.approx(150.0, abs=1.0)
    assert res == f"ok:{calls[0][0]}"
    assert not isolated_tracker.is_in_cooldown(calls[0][0])


def test_vec_ctx_prompt_sanitizes_units_and_bends():
    ctx = LocalVectorContextResult(
        familia_estimada="chapa_metalica",
        complejidad="simple",
        es_chapa_multiplegado=False,
        conteo_pliegues_estimado=0,
        bbox_3d_mm=[80.01, 59.98, 25.02],
        espesor_mm=2.0,
        parametros_clave=["Dimensiones externas 80x60x25 cm", "Sin desarrollo plano", "Espesor 2.0 mm"],
    )
    out = json.loads(VisualCadDesignerAgent._vec_ctx_prompt_json(ctx, ocr_text="135°\n14\n77"))
    assert "Dimensiones externas 80x60x25 mm" in out["parametros_clave"]
    assert not any("Sin desarrollo" in p for p in out["parametros_clave"])
    assert "conteo_pliegues_estimado" not in out
    assert out["confianza"].startswith("baja")
    assert any("135" in a for a in out["avisos_saneo"])


def _make_png_job(tmp_path: Path, job_id: str):
    job_dir = tmp_path / job_id
    inputs = job_dir / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    png = inputs / "guarda.png"
    img = Image.new("RGB", (320, 220), "white")
    ImageDraw.Draw(img).rectangle([40, 40, 280, 180], outline="black", width=3)
    img.save(png)
    ev, _ = extract_evidence(png, job_id=job_id, output_dir=job_dir)
    return job_dir, png, ev


def _fake_cloud(fail_stage2: bool):
    plan = ConstructivePlanReport(
        resumen_contextual="Guarda de chapa",
        tipo_objeto="pieza_chapa_metalica_plegada",
        piezas=[PiezaConstructivaItem(nombre="Guarda", familia_pieza="chapa_plegada", espesor_mm=2.0)],
    )

    class Prov:
        supports_native_pdf = False

        def analyze_images_structured(self, images, prompt, response_model, system_prompt=""):
            return plan

    def _fake_run(role, fn, **kw):
        if kw.get("task_type") == "complex_3d" and fail_stage2:
            raise ConnectionRefusedError("Corte rápido tras 3 fallos transitorios (simulado)")
        return fn(Prov())

    return _fake_run


def test_stage2_local_fallback_used_when_cloud_fails(tmp_path: Path, monkeypatch):
    job_dir, png, ev = _make_png_job(tmp_path, "fb_job")
    orig_choice, orig_hybrid = settings.active_model_choice, settings.hybrid_local_enabled
    try:
        settings.hybrid_local_enabled = False
        settings.set_active_choice("gemini:gemini-3.8-flash")
        monkeypatch.setattr(settings, "local_stage2_fallback_enabled", True)
        monkeypatch.setattr(vcd_mod, "run_with_model_fallback", _fake_cloud(fail_stage2=True))
        monkeypatch.setattr(vcd_mod.local_ollama, "is_running", lambda *a, **k: True)
        monkeypatch.setattr(vcd_mod.local_ollama, "pick_vision_model", lambda *a, **k: "qwen3.5:4b")
        monkeypatch.setattr(vcd_mod.local_ollama, "pick_ocr_model", lambda *a, **k: None)
        monkeypatch.setattr(
            vcd_mod.local_ollama,
            "chat_structured",
            lambda **kw: VisualCadDesignResponse(
                nombre_pieza="Guarda local",
                familia_pieza="chapa_metalica",
                cad_program=CadProgram(steps=[
                    CadStep(id="s1", op="sheet_rules", params={"thickness": 2.0}),
                    CadStep(id="s2", op="sheet_base", params={"plane": "XY", "rect": {"p0": [0, 0], "p1": [77, 40]}}),
                ]),
                verificacion_esperada=ExpectedVerification(bbox_mm=[77.0, 40.0, 2.0], is_sheet_metal=True),
            ),
        )
        monkeypatch.setattr(
            VisualCadDesignerAgent, "_precheck_local_cad_program", staticmethod(lambda *a, **k: (False, "sin cli"))
        )
        _, spec, resp = VisualCadDesignerAgent(job_dir=job_dir).run(input_file=png, evidencia=ev, job_id="fb_job")
        assert resp is not None
        assert spec.origen_interpretacion == "ia_local_ollama_respaldo"
        assert "respaldo" in spec.resumen_para_usuario
        assert spec.cad_program is not None and len(spec.cad_program.steps) == 2
    finally:
        settings.hybrid_local_enabled = orig_hybrid
        settings.set_active_choice(orig_choice)


def test_error_spec_keeps_family_from_plan(tmp_path: Path, monkeypatch):
    job_dir, png, ev = _make_png_job(tmp_path, "err_job")
    orig_choice, orig_hybrid = settings.active_model_choice, settings.hybrid_local_enabled
    try:
        settings.hybrid_local_enabled = False
        settings.set_active_choice("gemini:gemini-3.8-flash")
        monkeypatch.setattr(vcd_mod, "run_with_model_fallback", _fake_cloud(fail_stage2=True))
        monkeypatch.setattr(vcd_mod.local_ollama, "pick_ocr_model", lambda *a, **k: None)
        _, spec, resp = VisualCadDesignerAgent(job_dir=job_dir).run(input_file=png, evidencia=ev, job_id="err_job")
        assert resp is None
        assert spec.origen_interpretacion == "error_sin_ia"
        assert spec.estrategia.familia_pieza == "chapa_metalica"
        assert float(spec.material.espesor) == 2.0
    finally:
        settings.hybrid_local_enabled = orig_hybrid
        settings.set_active_choice(orig_choice)

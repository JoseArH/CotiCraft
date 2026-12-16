"""Tests for Google token optimizations: dynamic maxOutputTokens, audit_mode, and 2-view Stage 3."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from src.agents.cad_pipeline_v4 import CadPipelineV4Agent, VisualAuditV4Response
from src.ai.gemini_provider import GeminiNativeProvider
from src.ai.provider_registry import ProviderRegistry
from src.compiler.semantic_cad_compiler import SemanticCadSpec, SemanticCompileResult
from src.models.evidencia import EvidenciaResult


def _make_compile_result(
    tmp_path: Path,
    *,
    success: bool = True,
    faces: int = 24,
    warnings: list[str] | None = None,
    failed: object | None = None,
) -> SemanticCompileResult:
    collage = tmp_path / "render_collage_2x2.png"
    Image.new("RGB", (200, 200), (240, 240, 240)).save(collage)
    return SemanticCompileResult(
        success=success,
        commands=[{"command": "sheet.create", "params": {"thickness": 2.0}}],
        medidas={"bodies": [{"faces": faces}]},
        flat_pattern_info={"width": 50.0, "height": 30.0},
        size_mm=[50.0, 30.0, 20.0],
        faces=faces,
        sheet_metal=True,
        sc_path=str(tmp_path / "model.sc"),
        step_path=str(tmp_path / "model.step"),
        stl_path=str(tmp_path / "model.stl"),
        flat_dxf_path=str(tmp_path / "model_flat.dxf"),
        screenshots={"iso": str(collage)},
        collage_path=str(collage),
        failed=failed,
        warnings=warnings or [],
    )


def test_gemini_max_output_tokens_by_thinking_level():
    assert GeminiNativeProvider._max_output_tokens_for("LOW") == 12288
    assert GeminiNativeProvider._max_output_tokens_for("MINIMAL") == 12288
    assert GeminiNativeProvider._max_output_tokens_for(None) == 12288
    assert GeminiNativeProvider._max_output_tokens_for("MEDIUM") == 20480
    assert GeminiNativeProvider._max_output_tokens_for("medium") == 20480
    assert GeminiNativeProvider._max_output_tokens_for("HIGH") == 24576


def test_provider_registry_hybrid_roles_audit_mode(tmp_path: Path):
    cfg_path = tmp_path / "ai_providers.json"
    reg = ProviderRegistry(registry_path=cfg_path)

    roles_default = reg.get_hybrid_roles()
    assert roles_default["audit_mode"] == "conditional"

    for mode in ("always", "never", "conditional"):
        updated = reg.set_hybrid_roles({"audit_mode": mode.upper()})
        assert updated["audit_mode"] == mode
        assert reg.get_hybrid_roles()["audit_mode"] == mode

    invalid = reg.set_hybrid_roles({"audit_mode": "invalid_value"})
    assert invalid["audit_mode"] == "conditional"


def test_should_run_visual_audit_modes(tmp_path: Path):
    clean_comp = _make_compile_result(tmp_path, success=True, warnings=[])
    warn_comp = _make_compile_result(
        tmp_path,
        success=True,
        warnings=["flange left_flange near [[-20.0, 17.5, 1.0]] falló en ambas orientaciones"],
    )
    fail_comp = _make_compile_result(tmp_path, success=False, failed={"error": "bad"})

    assert CadPipelineV4Agent._should_run_visual_audit(clean_comp, "conditional") == (
        False,
        "compilacion_limpia_condicional",
    )
    assert CadPipelineV4Agent._should_run_visual_audit(warn_comp, "conditional") == (
        True,
        "advertencias_geometria",
    )
    assert CadPipelineV4Agent._should_run_visual_audit(fail_comp, "conditional") == (
        True,
        "error_compilacion",
    )

    assert CadPipelineV4Agent._should_run_visual_audit(clean_comp, "always") == (True, "siempre_activa")
    assert CadPipelineV4Agent._should_run_visual_audit(warn_comp, "never") == (
        False,
        "omitida_por_configuracion",
    )
    assert CadPipelineV4Agent._should_run_visual_audit(fail_comp, "never") == (
        False,
        "omitida_por_configuracion",
    )


def test_pipeline_v4_conditional_audit_skips_clean_and_uses_2views_on_warning(tmp_path: Path):
    img_path = tmp_path / "plano.png"
    Image.new("RGB", (300, 300), (255, 255, 255)).save(img_path)
    evidencia = EvidenciaResult(job_id="test_cond", archivo_origen="plano.png", tipo_archivo="raster_ocr")

    spec = SemanticCadSpec(
        part_name="Soporte",
        thickness_mm=1.0,
        bend_radius_mm=2.0,
        base_polygon_xy=[[-20.0, 0.0], [20.0, 0.0], [20.0, 40.0], [-20.0, 40.0]],
    )

    class _FakeProvider:
        tracking_id = "gemini_paid:gemini-3.7-flash"

        def __init__(self):
            self.calls = []

        def analyze_images_structured(self, images, prompt, response_model, system_prompt="", thinking_level="MEDIUM"):
            self.calls.append((len(images), response_model.__name__))
            if response_model is SemanticCadSpec:
                return spec
            return VisualAuditV4Response(approved=True, discrepancies=[], updated_spec=None)

    # Case 1: Clean compilation + conditional -> Stage 3 skipped (1 VLM call)
    prov1 = _FakeProvider()
    (tmp_path / "c1").mkdir(exist_ok=True)
    clean_comp = _make_compile_result(tmp_path / "c1", success=True, warnings=[])

    def _run_fallback_1(role, fn, task_type="", estimated_tokens=0):
        return fn(prov1)

    agent1 = CadPipelineV4Agent(job_dir=tmp_path / "job1")
    with patch("src.ai.provider_registry.provider_registry.get_hybrid_roles", return_value={
        "vision": "gemini_paid:gemini-3.7-flash",
        "vision_thinking": "medium",
        "critic_visual": "gemini_paid:gemini-3.7-flash",
        "critic_thinking": "medium",
        "audit_mode": "conditional",
    }), patch("src.agents.cad_pipeline_v4.run_with_model_fallback", side_effect=_run_fallback_1), patch(
        "src.agents.cad_pipeline_v4.compile_semantic_to_solidcraft", return_value=clean_comp
    ):
        _, model_spec1, _ = agent1.run(input_file=img_path, evidencia=evidencia, job_id="j1")

    assert prov1.calls == [(5, "SemanticCadSpec")]
    assert model_spec1.aprobado_por_usuario is True
    crit1 = json.loads((tmp_path / "job1" / "cad" / "critico_iter1.json").read_text(encoding="utf-8"))
    assert crit1["auditoria_visual_motivo"] == "compilacion_limpia_condicional"

    # Case 2: Flange warning + conditional -> Stage 3 triggered with exactly 2 views
    prov2 = _FakeProvider()
    (tmp_path / "c2").mkdir(exist_ok=True)
    warn_comp = _make_compile_result(
        tmp_path / "c2",
        success=True,
        warnings=["flange left_flange near [[-20.0, 17.5, 1.0]] falló en ambas orientaciones"],
    )

    def _run_fallback_2(role, fn, task_type="", estimated_tokens=0):
        return fn(prov2)

    agent2 = CadPipelineV4Agent(job_dir=tmp_path / "job2")
    with patch("src.ai.provider_registry.provider_registry.get_hybrid_roles", return_value={
        "vision": "gemini_paid:gemini-3.7-flash",
        "vision_thinking": "medium",
        "critic_visual": "gemini_paid:gemini-3.7-flash",
        "critic_thinking": "medium",
        "audit_mode": "conditional",
    }), patch("src.agents.cad_pipeline_v4.run_with_model_fallback", side_effect=_run_fallback_2), patch(
        "src.agents.cad_pipeline_v4.compile_semantic_to_solidcraft", return_value=warn_comp
    ):
        _, model_spec2, _ = agent2.run(input_file=img_path, evidencia=evidencia, job_id="j2")

    assert prov2.calls == [(5, "SemanticCadSpec"), (2, "VisualAuditV4Response")]
    assert model_spec2.aprobado_por_usuario is True
    crit2 = json.loads((tmp_path / "job2" / "cad" / "critico_iter1.json").read_text(encoding="utf-8"))
    assert crit2["auditoria_visual_motivo"] == "advertencias_geometria"

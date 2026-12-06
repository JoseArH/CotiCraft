import inspect
import json
from pydantic import BaseModel

import src.ai as ai_mod
from src.config import AVAILABLE_INTERPRETER_MODELS, LEGACY_MODEL_ALIASES, settings
from src.ai.gemini_provider import GeminiNativeProvider
from src.ai.openai_compat import OpenAICompatibleProvider
from src.ai.quota_tracker import ModelQuotaTracker
from src.ai.local_ollama import LocalOllamaManager
from src.agents.critico_agent import CriticoAgent
from src.agents.visual_cad_designer import VisualCadDesignerAgent
from src.compiler.solidcraft_mcp_client import SolidCraftMcpClient
from src.compiler.ir_compiler import CompositionalIRCompiler
from src.models.cad_ir import CadProgram, CadStep
from src.models.model_spec import EspecificacionMaterial, ExpectedVerification, ModelSpec


class _DummyNested(BaseModel):
    label: str
    value: float


class _DummySchema(BaseModel):
    name: str
    item: _DummyNested


def test_gemini_thinking_budget_and_compact_schema():
    prov = GeminiNativeProvider("fake-key", model="gemini-3.6-flash", tracking_id="gemini:gemini-3.6-flash")
    assert prov._thinking_budget_for("gemini-3.6-flash") == 1024
    assert prov._thinking_budget_for("gemini-3.5-flash-lite") == 512
    assert prov._thinking_budget_for("gemma-4-31b-it") is None

    compact_raw = prov._compact_json_schema(_DummySchema)
    compact = json.loads(compact_raw) if isinstance(compact_raw, str) else compact_raw
    assert isinstance(compact, dict)
    assert "title" not in compact
    props = compact.get("properties", {})
    assert "title" not in props.get("name", {})


def test_sensenova_catalog_alias_and_error_classification(monkeypatch):
    monkeypatch.setattr(settings, "sensenova_api_key", "fake-sn-key")
    monkeypatch.setattr(settings, "sensenova_base_url", "https://token.sensenova.ai/v1")

    assert LEGACY_MODEL_ALIASES.get("sensenova:sensenova-v6-8-flash-lite") == "sensenova:sensenova-6.8-flash-lite"

    ids = [m["id"] for m in AVAILABLE_INTERPRETER_MODELS]
    assert "sensenova:sensenova-6.8-flash" in ids
    assert "sensenova:sensenova-6.8-flash-lite" in ids

    prov = OpenAICompatibleProvider(
        base_url="https://token.sensenova.ai/v1",
        api_key="fake-sn-key",
        model="sensenova-6.8-flash",
        tracking_id="sensenova:sensenova-6.8-flash",
    )
    is_quota, is_daily, code, _ = prov._classify_openai_error(Exception("Error code: 429 - FREE_QUOTA_EXHAUSTED"))
    assert is_quota is True
    assert is_daily is False
    assert code == 429


def test_predictive_anti_conflict_router(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "gemini_api_key", "fake-gem")
    monkeypatch.setattr(settings, "mistral_api_key", "fake-mis")
    monkeypatch.setattr(settings, "sensenova_api_key", "fake-sn")
    monkeypatch.setattr(settings, "openrouter_api_key", "fake-or")
    monkeypatch.setattr(settings, "active_model_choice", "gemini:gemini-3.8-flash")

    tracker = ModelQuotaTracker(state_path=tmp_path / "quota.json")

    low_rpm_models = [m for m in AVAILABLE_INTERPRETER_MODELS if int(m.get("rpm_limit") or 99) <= 5]
    assert low_rpm_models, "Debe existir al menos un modelo con rpm_limit bajo en catálogo"
    rpm_id = low_rpm_models[0]["id"]
    rpm_limit = int(low_rpm_models[0]["rpm_limit"])

    for _ in range(rpm_limit):
        tracker.record_success(rpm_id, prompt_tokens=500, completion_tokens=200)

    blocked, reason = tracker.predict_conflict(rpm_id, estimated_tokens=1000)
    assert blocked is True
    assert reason in {"rpm_guard", "tpm_guard"}

    # Salud degradada tras fallos consecutivos
    health_id = "gemini:gemini-3.5-flash"
    tracker.record_failure(health_id, "503", "Service Unavailable")
    tracker.record_failure(health_id, "timeout", "Request timed out")
    tracker.record_failure(health_id, "503", "Service Unavailable")
    assert tracker.get_health_score(health_id) < 0.45
    blocked_h, reason_h = tracker.predict_conflict(health_id, estimated_tokens=2000)
    assert blocked_h is True
    assert reason_h in {"cooldown", "degraded"}
    with monkeypatch.context() as m_ctx:
        m_ctx.setattr(tracker, "is_in_cooldown", lambda _mid: False)
        blocked_deg, reason_deg = tracker.predict_conflict(health_id, estimated_tokens=2000)
        assert blocked_deg is True
        assert reason_deg == "degraded"

    # Enrutamiento por complejidad: audit_visual prefiere SenseNova, complex_3d prefiere Gemini Flash
    audit_cands = [c["id"] for c in tracker.select_candidates_for_task(task_type="audit_visual", estimated_tokens=3000)]
    assert "sensenova:sensenova-6.8-flash" in audit_cands[:3]

    complex_cands = [c["id"] for c in tracker.select_candidates_for_task(task_type="complex_3d", estimated_tokens=12000)]
    assert complex_cands[0].startswith("gemini:gemini-")

    # run_with_model_fallback con task_type="light" restaura active_model_choice
    monkeypatch.setattr(ai_mod, "quota_tracker", tracker)
    monkeypatch.setattr(
        ai_mod,
        "_build_provider",
        lambda **kw: type(
            "_P", (), {"tracking_id": kw.get("tracking_id", ""), "model": kw.get("model_name", "")}
        )(),
    )

    used_ids = []

    def _fn(prov):
        used_ids.append(prov.tracking_id)
        return "ok"

    res = ai_mod.run_with_model_fallback("test", _fn, task_type="light", estimated_tokens=1500)
    assert res == "ok"
    assert used_ids
    assert settings.active_model_choice == "gemini:gemini-3.8-flash"


def test_ollama_only_text_and_ocr_default(tmp_path, monkeypatch):
    assert settings.local_text_assist_enabled is True
    assert settings.local_3d_cad_enabled is False

    crit = CriticoAgent()
    sig = inspect.signature(crit.run)
    assert sig.parameters["prefer_local_audit"].default is False

    mgr = LocalOllamaManager()
    monkeypatch.setattr(mgr, "is_running", lambda force=False: True)
    monkeypatch.setattr(
        mgr,
        "list_installed_models",
        lambda force=False: ["qwen3.5:9b", "qwen3.5:4b", "glm-ocr:latest"],
    )
    assert mgr.pick_text_advisor_model() == "qwen3.5:4b"

    agent = VisualCadDesignerAgent(job_dir=tmp_path)
    monkeypatch.setattr(settings, "local_3d_cad_enabled", False)
    spec = ModelSpec(
        job_id="j1",
        nombre_pieza="Test",
        material=EspecificacionMaterial(espesor=2.0),
        cad_program=CadProgram(steps=[]),
        verificacion_esperada=ExpectedVerification(),
    )
    assert agent.repair_program_local_coder(spec, "err") is None


def test_compiler_batch_error_and_flange_normalization():
    client = SolidCraftMcpClient()
    client._rpc = lambda method, params=None, **kw: {
        "isError": True,
        "content": [
            {
                "type": "text",
                "text": '{"ok": false, "failed": [{"index": 0, "error": "ambiguous edge contact"}]}',
            }
        ],
    }
    res = client.call_tool("batch", {"commands": [{"tool": "sheet.flange"}]})
    assert isinstance(res, dict)
    assert res.get("ok") is False
    assert res.get("failed")

    comp = CompositionalIRCompiler.__new__(CompositionalIRCompiler)
    norm, warnings = comp._normalize_flange_segments(
        [
            {"from": 0.005, "to": 0.995, "height": 20.0},
            {"from": 0.0, "to": 1.0, "height": 0.0},
        ]
    )
    assert norm[0]["from"] == 0.0
    assert norm[0]["to"] == 1.0
    assert any("height" in w.lower() or "0" in w for w in warnings)


def test_solidcraft_face_types_critico_guard_and_health_cache(tmp_path, monkeypatch):
    import src.services.cad_update_advisor as adv
    import src.web.app as web_app

    # 1. _local_cli_info por defecto usa force=False (sin re-ejecutar subprocesos en cada /api/health)
    calls = []
    monkeypatch.setattr(adv, "get_installed_solidcraft_version", lambda force=False: calls.append(("sc", force)) or "0.48.1")
    adv.get_cached_updates_summary(tmp_path)
    assert all(f is False for _, f in calls)

    # 2. Critico no bloquea por cylinder=0 si face_types falta; sí aprueba con cylinder>0 y bloquea si face_types confirma 0
    crit = CriticoAgent(work_base=str(tmp_path))
    spec_dict = {
        "verificacion_esperada": {"expected_holes_count": 6, "is_sheet_metal": True},
        "cad_program": {"steps": [{"id": "s1", "op": "sheet_rules", "params": {}}]},
    }
    bb = {"min": [0.0, 0.0, 0.0], "max": [80.0, 60.0, 22.0]}
    discs_no_ft = crit._compare_dimensions(
        spec_dict,
        {"bodies": [{"sheet_metal": True, "closed": True, "bbox": bb, "bbox_mm": [80.0, 60.0, 22.0]}]},
        {},
    )
    assert not any(d.get("parametro") == "agujeros" for d in discs_no_ft)

    discs_zero_cyl = crit._compare_dimensions(
        spec_dict,
        {"bodies": [{"sheet_metal": True, "closed": True, "bbox": bb, "bbox_mm": [80.0, 60.0, 22.0], "face_types": {"plane": 40}}]},
        {},
    )
    assert any(d.get("parametro") == "agujeros" for d in discs_zero_cyl)

    discs_ok_cyl = crit._compare_dimensions(
        spec_dict,
        {"bodies": [{"sheet_metal": True, "closed": True, "bbox": bb, "bbox_mm": [80.0, 60.0, 22.0], "face_types": {"plane": 65, "cylinder": 6}}]},
        {},
    )
    assert not any(d.get("parametro") == "agujeros" for d in discs_ok_cyl)

    # 3. _cad_program_signature ignora `description`
    s_a = {"cad_program": {"steps": [{"id": "s1", "op": "hole", "description": "desc A", "params": {"d": 4}}]}}
    s_b = {"cad_program": {"steps": [{"id": "s1", "op": "hole", "description": "desc B", "params": {"d": 4}}]}}
    assert web_app._cad_program_signature(s_a) == web_app._cad_program_signature(s_b)

    # 4. repair_program_cloud_coder no incluye SenseNova (evita timeouts $defs)
    from src.ai.openai_compat import OpenAICompatibleProvider
    from src.ai.quota_tracker import quota_tracker
    monkeypatch.setattr(quota_tracker, "is_auto_priority", lambda: True)
    monkeypatch.setattr(settings, "sensenova_api_key", "fake-sn")
    monkeypatch.setattr(settings, "openrouter_api_key", "fake-or")
    monkeypatch.setattr(settings, "mistral_api_key", "")
    monkeypatch.setattr(settings, "active_model_choice", "gemini:gemini-3.8-flash")
    tried_urls = []

    def fake_gen(self, **kw):
        tried_urls.append(self.base_url)
        raise RuntimeError("stop")

    monkeypatch.setattr(OpenAICompatibleProvider, "generate_structured", fake_gen)
    designer = VisualCadDesignerAgent(job_dir=tmp_path)
    spec_obj = ModelSpec(
        job_id="j_no_sn",
        nombre_pieza="Test",
        material=EspecificacionMaterial(espesor=2.0),
        cad_program=CadProgram(steps=[CadStep(id="s1", op="sheet_rules", params={"thickness": 2.0})]),
        verificacion_esperada=ExpectedVerification(),
    )
    designer.repair_program_cloud_coder(spec_obj, "err")
    assert tried_urls and all("sensenova" not in u for u in tried_urls)


def test_salto_automatico_on_off_strict_behavior(tmp_path, monkeypatch):
    import pytest
    from fastapi.testclient import TestClient
    import src.web.app as web_app
    from src.agents import step_validator
    from src.ai.quota_tracker import quota_tracker

    monkeypatch.setattr(settings, "gemini_api_key", "fake-gem")
    monkeypatch.setattr(settings, "sensenova_api_key", "fake-sn")
    monkeypatch.setattr(settings, "sensenova_base_url", "https://token.sensenova.ai/v1")
    monkeypatch.setattr(settings, "openrouter_api_key", "fake-or")
    monkeypatch.setattr(settings, "mistral_api_key", "")

    orig_choice = settings.active_model_choice
    tracker = ModelQuotaTracker(state_path=tmp_path / "quota_jump.json")
    monkeypatch.setattr(ai_mod, "quota_tracker", tracker)
    monkeypatch.setattr(
        ai_mod,
        "_build_provider",
        lambda **kw: type("_P", (), {"tracking_id": kw.get("tracking_id", ""), "model": kw.get("model_name", "")})(),
    )
    try:
        settings.set_active_choice("sensenova:sensenova-6.8-flash-lite")

        # 1. Salto automático ON: Primer paso respeta SenseNova 6.8 Flash Lite; complex_3d salta y restaura
        tracker.set_auto_priority(True)
        seen_on = []

        def _fn_ok(prov):
            seen_on.append(prov.tracking_id)
            return "ok"

        assert ai_mod.run_with_model_fallback("plan", _fn_ok, task_type="constructive_plan", estimated_tokens=3000) == "ok"
        assert seen_on[-1] == "sensenova:sensenova-6.8-flash-lite"

        assert ai_mod.run_with_model_fallback("cad3d", _fn_ok, task_type="complex_3d", estimated_tokens=11000) == "ok"
        assert seen_on[-1].startswith("gemini:gemini-")
        assert settings.active_model_choice == "sensenova:sensenova-6.8-flash-lite"

        # 2. Salto automático OFF (Estricto): TODOS los pasos usan exclusivamente la IA elegida
        tracker.set_auto_priority(False)
        seen_off = []

        def _fn_track(prov):
            seen_off.append(prov.tracking_id)
            return "strict-ok"

        assert ai_mod.run_with_model_fallback("plan", _fn_track, task_type="constructive_plan", estimated_tokens=3000) == "strict-ok"
        assert ai_mod.run_with_model_fallback("cad3d", _fn_track, task_type="complex_3d", estimated_tokens=11000) == "strict-ok"
        assert ai_mod.run_with_model_fallback("audit", _fn_track, task_type="audit_visual", estimated_tokens=3000) == "strict-ok"
        assert seen_off == ["sensenova:sensenova-6.8-flash-lite"] * 3

        # Con resiliencia siempre activa, incluso con Modo Híbrido OFF un fallo 429 rota automáticamente al siguiente modelo sano
        from src.ai.base import QuotaExhaustedError
        fail_seen = []

        def _fn_429(prov):
            fail_seen.append(prov.tracking_id)
            raise QuotaExhaustedError(
                prov.tracking_id,
                reason="FREE_QUOTA_EXHAUSTED",
                status_code=429,
                is_daily=False,
            )

        with pytest.raises(ConnectionRefusedError):
            ai_mod.run_with_model_fallback("strict_fail", _fn_429, task_type="complex_3d", estimated_tokens=11000)
        assert fail_seen[0] == "sensenova:sensenova-6.8-flash-lite"
        assert len(fail_seen) >= 2
        settings.set_active_choice("sensenova:sensenova-6.8-flash-lite")

        # repair_program_cloud_coder y step_validator respetan Salto automático OFF
        import sys
        qt_mod = sys.modules["src.ai.quota_tracker"]
        monkeypatch.setattr(qt_mod, "quota_tracker", tracker)
        designer = VisualCadDesignerAgent(job_dir=tmp_path)
        spec_obj = ModelSpec(
            job_id="j_strict",
            nombre_pieza="StrictTest",
            material=EspecificacionMaterial(espesor=2.0),
            cad_program=CadProgram(steps=[CadStep(id="s1", op="sheet_rules", params={"thickness": 2.0})]),
            verificacion_esperada=ExpectedVerification(),
        )
        assert designer.repair_program_cloud_coder(spec_obj, "sew error") is None

        from PIL import Image
        dummy_bp = tmp_path / "bp.png"
        dummy_rd = tmp_path / "rd.png"
        Image.new("RGB", (64, 64), (255, 255, 255)).save(dummy_bp)
        Image.new("RGB", (64, 64), (200, 200, 200)).save(dummy_rd)

        monkeypatch.setattr(step_validator, "quota_tracker", tracker)
        sv_tried = []

        def _sv_build(**kw):
            sv_tried.append(kw.get("tracking_id"))
            raise RuntimeError("strict-stop")

        monkeypatch.setattr(step_validator, "_build_provider", _sv_build)
        val_res = step_validator.validate_solidcraft_checkpoint(dummy_bp, dummy_rd)
        assert val_res is None
        assert sv_tried == ["sensenova:sensenova-6.8-flash-lite"]

        # 3. Endpoints web /api/models/auto-jump, /api/models/select y UI index.html
        monkeypatch.setattr(web_app, "WORK_DIR", tmp_path)
        monkeypatch.setattr(qt_mod, "quota_tracker", quota_tracker)
        prev_auto = quota_tracker.is_auto_priority()
        try:
            client = TestClient(web_app.app)
            r_sel = client.post(
                "/api/models/select",
                json={"model_id": "sensenova:sensenova-6.8-flash-lite", "auto_jump": True},
            )
            assert r_sel.status_code == 200
            assert r_sel.json()["active_model"] == "sensenova:sensenova-6.8-flash-lite"
            assert r_sel.json()["auto_priority"] is True

            r_off = client.post("/api/models/auto-jump", json={"enabled": False})
            assert r_off.status_code == 200
            assert r_off.json()["active_model"] == "sensenova:sensenova-6.8-flash-lite"
            assert r_off.json()["auto_priority"] is False

            r_on = client.post("/api/models/auto-jump", json={"enabled": True})
            assert r_on.status_code == 200
            assert r_on.json()["active_model"] == "sensenova:sensenova-6.8-flash-lite"
            assert r_on.json()["auto_priority"] is True

            html = client.get("/").text
            assert 'id="autoJumpSwitch"' in html
            assert "Salto automático" in html
            assert 'id="autoPriorityBtn"' not in html
            assert 'id="hybridLocalBtn"' not in html
            assert "Actualizar y auditar" in html
            assert "Auditar conexión IA" in html
            assert "Copiar prompt" in html
        finally:
            quota_tracker.set_auto_priority(prev_auto)
    finally:
        settings.set_active_choice(orig_choice)



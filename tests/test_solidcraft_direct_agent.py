from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import src.ai as ai_mod
from src.ai import run_with_model_fallback
from src.ai.base import QuotaExhaustedError
from src.ai.openai_compat import OpenAICompatibleProvider
from src.ai.quota_tracker import ModelQuotaTracker
from src.agents.solidcraft_agent import (
    BlueprintParam,
    BlueprintSpec,
    FourViewAuditResponse,
    FourViewChecklist,
    McpStepAction,
    SolidCraftDirectAgent,
    SolidCraftScriptResponse,
)
from src.compiler.model_compiler import ModelCompiler, resolve_solidcraft_script
from src.compiler.solidcraft_catalog import SOLIDCRAFT_CLI_PATH
from src.compiler.solidcraft_client import SolidCraftClient
from src.config import settings
from src.models.evidencia import EvidenciaResult


def test_openai_compat_reasoning_only_retries_and_recovers(monkeypatch):
    """Cuando un modelo razonador (DeepSeek/Xiaomi) agota tokens pensando en intento 1, duplica max_tokens y recupera JSON."""
    calls: list[dict] = []

    class _FakeCompletions:
        def create(self, **kwargs):
            calls.append(dict(kwargs))
            if len(calls) == 1:
                msg = SimpleNamespace(content="", reasoning_content="Analizando vistas del plano...")
            else:
                msg = SimpleNamespace(content='{"ok": true}', reasoning_content="")
            usage = SimpleNamespace(prompt_tokens=100, completion_tokens=50, total_tokens=150)
            return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=usage)

    prov = OpenAICompatibleProvider(
        base_url="https://api.deepseek.com/v1",
        api_key="fake-ds-key",
        model="deepseek-flash",
        tracking_id="deepseek_api_2:deepseek-flash",
    )
    prov.client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))

    out = prov._chat_completion_with_fallback(
        messages=[{"role": "user", "content": "lee el plano"}],
        temperature=0.1,
        max_tokens=4096,
        low_reasoning=False,
        json_object=True,
    )
    assert out == '{"ok": true}'
    assert len(calls) == 2
    assert calls[1]["max_tokens"] >= 16384
    assert calls[1].get("extra_body") == {"reasoning_effort": "low"}


def test_paid_hybrid_router_prefers_flash_and_pro_before_sensenova(tmp_path, monkeypatch):
    """Con APIs pagas configuradas, Modo Híbrido usa Flash pago en fast_read/audit y Pro pago en cad_build (nunca salta a SenseNova)."""
    tracker = ModelQuotaTracker(state_path=tmp_path / "usage.json")
    catalog = [
        {"id": "gemini:gemini-3.8-flash", "provider": "gemini", "model": "gemini-3.8-flash", "free": True, "intelligence_rank": 1, "daily_limit": 20, "task_tier": "complex_3d"},
        {"id": "deepseek_api_2:deepseek-v4-pro", "provider": "deepseek_api_2", "model": "deepseek-v4-pro", "free": False, "intelligence_rank": 4, "daily_limit": None, "task_tier": "complex_3d"},
        {"id": "deepseek_api_2:deepseek-flash", "provider": "deepseek_api_2", "model": "deepseek-flash", "free": False, "intelligence_rank": 5, "daily_limit": None, "task_tier": "complex_3d"},
        {"id": "xiaomi_mimo:mimo-v2.6-pro", "provider": "xiaomi_mimo", "model": "mimo-v2.6-pro", "free": False, "intelligence_rank": 6, "daily_limit": None, "task_tier": "complex_3d"},
        {"id": "xiaomi_mimo:mimo-v2.6-flash", "provider": "xiaomi_mimo", "model": "mimo-v2.6-flash", "free": False, "intelligence_rank": 7, "daily_limit": None, "task_tier": "complex_3d"},
        {"id": "sensenova:sensenova-6.8-flash", "provider": "sensenova", "model": "sensenova-6.8-flash", "free": True, "intelligence_rank": 10, "daily_limit": 1500, "task_tier": "vision_fast"},
    ]
    monkeypatch.setattr(tracker, "_active_catalog", lambda: catalog)
    monkeypatch.setattr(tracker, "is_model_configured", lambda item, live_check=False: (True, ""))

    fast_ids = [c["id"] for c in tracker.select_candidates_for_task("fast_read")]
    assert fast_ids[0] == "deepseek_api_2:deepseek-flash"
    assert fast_ids.index("xiaomi_mimo:mimo-v2.6-flash") < fast_ids.index("sensenova:sensenova-6.8-flash")

    audit_ids = [c["id"] for c in tracker.select_candidates_for_task("audit_visual")]
    assert audit_ids[0] == "deepseek_api_2:deepseek-v4-pro"

    build_ids = [c["id"] for c in tracker.select_candidates_for_task("cad_build")]
    assert build_ids[0] == "deepseek_api_2:deepseek-v4-pro"
    assert build_ids.index("xiaomi_mimo:mimo-v2.6-pro") < build_ids.index("sensenova:sensenova-6.8-flash")

    # Afinidad de proveedor: si el usuario eligió MiMo Pro, Híbrido prioriza MiMo Flash/Pro antes que DeepSeek
    mimo_fast = [c["id"] for c in tracker.select_candidates_for_task("fast_read", preferred_provider="xiaomi_mimo")]
    assert mimo_fast[0] == "xiaomi_mimo:mimo-v2.6-flash"
    mimo_build = [c["id"] for c in tracker.select_candidates_for_task("cad_build", preferred_provider="xiaomi_mimo")]
    assert mimo_build[0] == "xiaomi_mimo:mimo-v2.6-pro"
    mimo_audit = [c["id"] for c in tracker.select_candidates_for_task("audit_visual", preferred_provider="xiaomi_mimo")]
    assert mimo_audit[0] == "xiaomi_mimo:mimo-v2.6-pro"

    # Entorno 100% gratuito mantiene el comportamiento previo (prefiere vision_fast para conservar Google)
    free_catalog = [m for m in catalog if m["free"]]
    monkeypatch.setattr(tracker, "_active_catalog", lambda: free_catalog)
    free_audit_ids = [c["id"] for c in tracker.select_candidates_for_task("audit_visual")]
    assert free_audit_ids[0] == "sensenova:sensenova-6.8-flash"


def test_resilience_always_active_even_with_hybrid_off_and_exclude_ids(tmp_path, monkeypatch):
    """Incluso con Modo Híbrido APAGADO (IA única), ante error o bucle (exclude_ids) rota automáticamente."""
    tracker = ModelQuotaTracker(state_path=tmp_path / "usage.json")
    tracker.set_auto_priority(False)
    monkeypatch.setattr(sys.modules["src.ai.quota_tracker"], "quota_tracker", tracker)
    monkeypatch.setattr(ai_mod, "quota_tracker", tracker)

    orig_choice = settings.active_model_choice
    catalog = [
        {"id": "deepseek_api_2:deepseek-v4-pro", "label": "DeepSeek Pro", "provider": "deepseek_api_2", "model": "deepseek-v4-pro", "free": False, "intelligence_rank": 1, "task_tier": "complex_3d"},
        {"id": "xiaomi_mimo:mimo-v2.6-pro", "label": "MiMo Pro", "provider": "xiaomi_mimo", "model": "mimo-v2.6-pro", "free": False, "intelligence_rank": 2, "task_tier": "complex_3d"},
        {"id": "deterministic:local", "label": "Local", "provider": "deterministic", "model": "local", "free": True, "intelligence_rank": 3, "task_tier": "deterministic"},
    ]
    from src.config import Settings

    monkeypatch.setattr(tracker, "_active_catalog", lambda: catalog)
    monkeypatch.setattr(tracker, "is_model_configured", lambda item, live_check=False: (True, ""))
    monkeypatch.setattr(Settings, "get_catalog_item", classmethod(lambda cls, cid: next((c for c in catalog if c["id"] == cid), None)))

    try:
        settings.active_model_choice = "deepseek_api_2:deepseek-v4-pro"
        tried: list[str] = []

        def _fake_provider():
            cid = settings.active_model_choice
            def _run():
                tried.append(cid)
                if cid == "deepseek_api_2:deepseek-v4-pro":
                    raise QuotaExhaustedError(cid, reason="429 temp", status_code=429, is_daily=False)
                return f"ok:{cid}"
            return SimpleNamespace(run=_run)

        monkeypatch.setattr(ai_mod, "get_vision_provider", _fake_provider)
        monkeypatch.setattr(ai_mod, "get_reasoning_provider", _fake_provider)
        res = run_with_model_fallback("vision", lambda p: p.run(), task_type="cad_build")
        assert res == "ok:xiaomi_mimo:mimo-v2.6-pro"
        assert tried == ["deepseek_api_2:deepseek-v4-pro", "xiaomi_mimo:mimo-v2.6-pro"]

        # exclude_ids debe saltar de inmediato un modelo estancado en bucle
        settings.active_model_choice = "deepseek_api_2:deepseek-v4-pro"
        tried.clear()
        res2 = run_with_model_fallback(
            "reasoning",
            lambda p: p.run(),
            task_type="text_repair",
            exclude_ids={"deepseek_api_2:deepseek-v4-pro"},
        )
        assert res2 == "ok:xiaomi_mimo:mimo-v2.6-pro"
        assert tried == ["xiaomi_mimo:mimo-v2.6-pro"]
    finally:
        settings.active_model_choice = orig_choice


def test_resolve_solidcraft_script_evaluates_expressions_only():
    params = {
        "W": {"valor": 40.0, "unidad": "mm"},
        "H": {"valor": 20.0, "unidad": "mm"},
        "L": {"valor": 80.0, "unidad": "mm"},
        "T": {"valor": 2.0, "unidad": "mm"},
    }
    script = [
        {"command": "sheet.manage_rules", "params": {"action": "create", "name": "CoolRolled_2mm", "thickness": "T"}},
        {"command": "sketch.create", "params": {"plane": "XZ", "name": "ProfileU"}},
        {"command": "sketch.line", "params": {"points": [["-W/2", "-H"], ["-W/2", 0], ["W/2", 0], ["W/2", "-H"]], "ids": ["c1", "c2", "c3"]}},
        {"command": "sheet.flange", "params": {"type": "contour", "sketch": "ProfileU", "curves": ["c1", "c2", "c3"], "distance": "L", "position": "outside"}},
    ]
    resolved, warnings = resolve_solidcraft_script(script, params)
    assert not warnings
    assert resolved[0]["params"]["thickness"] == 2.0
    assert resolved[0]["params"]["name"] == "CoolRolled_2mm"
    assert resolved[1]["params"]["plane"] == "XZ"
    assert resolved[2]["params"]["points"] == [[-20.0, -20.0], [-20.0, 0], [20.0, 0], [20.0, -20.0]]
    assert resolved[2]["params"]["ids"] == ["c1", "c2", "c3"]
    assert resolved[3]["params"]["distance"] == 80.0
    assert resolved[3]["params"]["position"] == "outside"


def test_solidcraft_direct_agent_end_to_end_and_real_compiler(tmp_path, monkeypatch):
    """Prueba flujo Fase 1 -> Fase 2 (reparación por texto) -> Fase 3 (auditoría 4 vistas) y compilación real."""
    from PIL import Image

    img_p = tmp_path / "plano.png"
    Image.new("RGB", (600, 450), (255, 255, 255)).save(img_p)
    ev = EvidenciaResult(job_id="j_test", archivo_origen="plano.png", tipo_archivo="imagen", paginas_renderizadas=[str(img_p)])

    bp = BlueprintSpec(
        nombre_pieza="Canal U Test",
        familia_pieza="chapa_metalica",
        material_nombre="Acero",
        espesor_mm=2.0,
        chequeo_4_vistas=FourViewChecklist(extremo_a_cerrado=False, detalle_extremos="Canal U abierto"),
        parametros=[
            BlueprintParam(nombre="W", valor=40.0),
            BlueprintParam(nombre="H", valor=20.0),
            BlueprintParam(nombre="L", valor=60.0),
            BlueprintParam(nombre="T", valor=2.0),
        ],
        bbox_esperado_mm=[40.0, 60.0, 20.0],
        pliegues_esperados=2,
        agujeros_esperados=0,
        pasos_solidcraft_clave=["sheet.manage_rules", "sheet.flange(contour)", "sheet.flat_pattern"],
    )

    good_commands = [
        {"command": "sheet.manage_rules", "params": {"name": "R2", "thickness": "T", "bend_radius": 1.0, "k_factor": 0.4, "active": True}},
        {"command": "sketch.create", "params": {"plane": "XZ", "name": "ProfileU"}},
        {"command": "sketch.line", "params": {"points": [["-W/2", "-H"], ["-W/2", 0], ["W/2", 0], ["W/2", "-H"]], "closed": False, "ids": ["c1", "c2", "c3"]}},
        {"command": "sketch.finish", "params": {}},
        {"command": "sheet.flange", "params": {"type": "contour", "sketch": "ProfileU", "curves": ["c1", "c2", "c3"], "distance": "L", "orientation": "side1", "flip": False, "rule": "R2"}},
        {"command": "sheet.flat_pattern", "params": {"body": "Body1"}},
    ]

    job_dir = tmp_path / "job1"
    agent = SolidCraftDirectAgent(job_dir=job_dir)
    monkeypatch.setattr(agent, "_inspect_blueprint", lambda *a, **kw: (bp, "deepseek_api_2:deepseek-flash"))
    monkeypatch.setattr(
        agent,
        "_generate_initial_script",
        lambda *a, **kw: (SolidCraftScriptResponse(commands=[{"command": "sketch.create", "params": {"plane": "INVALID"}}]), "deepseek_api_2:deepseek-v4-pro"),
    )
    monkeypatch.setattr(
        agent,
        "_text_repair_script",
        lambda *a, **kw: (SolidCraftScriptResponse(commands=good_commands), "deepseek_api_2:deepseek-flash"),
    )

    if SOLIDCRAFT_CLI_PATH.exists():
        # Con SolidCraft real: valida compilación paramétrica, renders, flat_pattern y re-compilación
        monkeypatch.setattr(
            agent,
            "_visual_audit_4views",
            lambda *a, **kw: FourViewAuditResponse(aprobado=True, frontal_ok=True, lateral_ok=True, planta_ok=True, isometrica_ok=True),
        )
        perc, spec, bp_out = agent.run(img_p, ev, job_id="job1")
        assert perc is not None
        assert spec.solidcraft_script == good_commands
        assert spec.aprobado_por_usuario is True
        ej = json.loads((job_dir / "cad" / "ejecucion_cad.json").read_text(encoding="utf-8"))
        assert ej["success"] is True
        assert ej["medidas"]["sheet_metal"] is True
        assert ej["flat_pattern_info"].get("flat_size_mm")

        # Editar parámetro L de 60 -> 90 y recompilar sin IA usando ModelCompiler
        spec_dict = json.loads((job_dir / "model_spec.json").read_text(encoding="utf-8"))
        spec_dict["parametros"]["L"]["valor"] = 90.0
        comp2 = ModelCompiler(client=SolidCraftClient(), work_dir=str(job_dir), force_headless=True).compile(spec_dict)
        assert comp2.success is True
        assert abs(comp2.medidas["bounding_box"]["y"] - 90.0) < 0.2
    else:
        pytest.skip("solidcraft-cli.exe no instalado para prueba real de compilación")


def test_compiler_blocks_dummy_block_when_native_script_empty(tmp_path):
    """Un `solidcraft_script=[]` en modo `solidcraft_nativo_directo` nunca debe compilar el bloque dummy 100x100x6."""
    spec_dict = {
        "job_id": "empty_native",
        "nombre_pieza": "Vacio",
        "estrategia": {"familia_pieza": "chapa_metalica", "enfoque_modelado": "solidcraft_nativo_directo"},
        "material": {"tipo": "chapa_metalica", "nombre": "Acero", "espesor": 2.0},
        "solidcraft_script": [],
    }
    comp = ModelCompiler(client=SolidCraftClient(), work_dir=str(tmp_path), force_headless=True).compile(spec_dict)
    assert comp.success is False
    assert any("vacío" in e.lower() for e in comp.errores)


def test_sanitize_script_inserts_missing_sketch_finish():
    raw = [
        {"command": "sketch.create", "params": {"plane": "XY"}},
        {"command": "sketch.rectangle.two_point", "params": {"p0": [0, 0], "p1": [10, 10]}},
        {"command": "solid.extrude", "params": {"distance": 2}},
        {"command": "sheet.flange", "params": {"type": "edge", "bend_relief_shape": "round"}},
    ]
    cleaned = SolidCraftDirectAgent._sanitize_solidcraft_script(raw)
    assert [c["command"] for c in cleaned] == [
        "sketch.create",
        "sketch.rectangle.two_point",
        "sketch.finish",
        "solid.extrude",
        "sheet.flange",
    ]
    assert cleaned[-1]["params"]["bend_relief_shape"] == "obround"


def test_sanitize_script_upgrades_legacy_0491_commands_for_0640():
    raw = [
        {"command": "sketch.create", "params": {"plane": "XY"}},
        {"command": "sketch.arc.center", "params": {"center": [0, 0], "start": [5, 0], "end": [0, 5]}},
        {"command": "solid.extrude", "params": {"extent": "distance", "distance": 10, "direction": "one_side"}},
        {"command": "solid.hole", "params": {"positions": [[0, 0, 10]], "diameter": 6, "through_all": True}},
    ]
    cleaned = SolidCraftDirectAgent._sanitize_solidcraft_script(raw)
    assert [c["command"] for c in cleaned] == [
        "sketch.create",
        "sketch.arc.center_point",
        "sketch.finish",
        "solid.extrude",
        "solid.hole",
    ]
    assert cleaned[3]["params"] == {"distance": 10, "direction": "positive"}
    assert cleaned[4]["params"] == {"diameter": 6, "position": [0, 0, 10]}


def test_strict_four_view_audit_forces_reject_on_any_failed_check():
    """FourViewAuditResponse no puede aprobar si cualquier sub-criterio es False o hay discrepancias."""
    r1 = FourViewAuditResponse(aprobado=True, pestanas_direccion_ok=False, discrepancias=[])
    assert r1.aprobado is False
    r2 = FourViewAuditResponse(aprobado=True, discrepancias=["Falta muesca entre pestañas"])
    assert r2.aprobado is False
    r3 = FourViewAuditResponse(aprobado=True)
    assert r3.aprobado is True


def test_deterministic_validators_catch_inward_flange_missing_notches_and_folded_bevel(tmp_path, monkeypatch):
    """_compile_and_evaluate detecta pestañas hacia adentro, muescas faltantes y sheet.flange(angle=135)."""
    from src.compiler.model_compiler import CompilationResult

    agent = SolidCraftDirectAgent(job_dir=tmp_path)
    bp = BlueprintSpec(
        nombre_pieza="Sombrero U",
        familia_pieza="chapa_metalica",
        espesor_mm=None,
        chequeo_4_vistas=FourViewChecklist(
            extremo_a_cerrado=True,
            extremo_b_cerrado=False,
            posicion_pestanas="outside",
            direccion_pestanas_superiores="hacia_afuera",
            pestanas_segmentadas_con_muescas=True,
            tiene_chaflan_o_corte_oblicuo=True,
        ),
        parametros=[
            BlueprintParam(nombre="ANCHO_EXTERIOR", valor=40.0),
            BlueprintParam(nombre="ANCHO_INTERIOR", valor=36.0),
            BlueprintParam(nombre="LARGO_TOTAL", valor=79.0),
        ],
        bbox_esperado_mm=[60.0, 79.0, 22.0],
        agujeros_esperados=0,
    )

    fake_res = CompilationResult(
        success=True,
        job_id="v_test",
        sc_path=str(tmp_path / "cad" / "v_test.sc"),
        medidas={
            "bodies": [{
                "closed": True,
                "sheet_metal": True,
                "bbox": {"min": [-19.75, 0.0, 0.0], "max": [19.75, 77.0, 20.0]},
            }]
        },
        flat_pattern_info={"flat_size_mm": [100.0, 90.0]},
    )

    class _FakeCompiler:
        def __init__(self, *a, **kw):
            pass

        def compile(self, spec_dict):
            return fake_res

    monkeypatch.setattr("src.agents.solidcraft_agent.ModelCompiler", _FakeCompiler)
    cmds = [
        {"command": "sheet.flange", "params": {"type": "edge", "edges": [[77, 18.5, 0]], "angle": 135, "height": 14}},
        {"command": "sheet.flat_pattern", "params": {"body": "Body1", "fixed": [0, 20, 0]}},
    ]
    spec, _, _, issues = agent._compile_and_evaluate("v_test", bp, cmds, None, "")
    assert spec.material.espesor == 2.0
    joined = "\n".join(issues).lower()
    assert "hacia adentro" in joined
    assert "muescas" in joined
    assert "sheet.flange(angle=135)" in joined


def test_real_compiler_captures_edges_sample_on_invalid_edge_failure(tmp_path):
    """Cuando falla `sheet.flange` en el kernel real, `comp_res.medidas` debe incluir `bodies` y `edges_sample`."""
    if not SOLIDCRAFT_CLI_PATH.exists():
        pytest.skip("solidcraft-cli.exe no instalado para prueba real de topología")

    spec_dict = {
        "job_id": "edge_fail_topo",
        "nombre_pieza": "Falla arista",
        "estrategia": {"familia_pieza": "chapa_metalica", "enfoque_modelado": "solidcraft_nativo_directo"},
        "material": {"tipo": "chapa_metalica", "nombre": "Acero", "espesor": 2.0},
        "solidcraft_script": [
            {"command": "sheet.manage_rules", "params": {"action": "create", "name": "R2", "thickness": 2.0, "bend_radius": 1.0, "k_factor": 0.4, "activate": True}},
            {"command": "sketch.create", "params": {"plane": "XY", "name": "Base"}},
            {"command": "sketch.rectangle.two_point", "params": {"p0": [-20, 0], "p1": [20, 50]}},
            {"command": "sketch.finish", "params": {}},
            {"command": "sheet.flange", "params": {"type": "base", "sketch": "Base", "rule": "R2"}},
            {"command": "sheet.flange", "params": {"type": "edge", "edges": [[999, 999, 999]], "angle": 90, "height": 15}},
        ],
    }
    comp = ModelCompiler(client=SolidCraftClient(), work_dir=str(tmp_path), force_headless=True).compile(spec_dict)
    assert comp.success is False
    assert comp.medidas.get("bodies")
    assert comp.medidas.get("edges_sample")
    assert len(comp.medidas["edges_sample"]) > 0
    assert (tmp_path / "cad" / "brep_snapshot.json").exists()


def test_openai_compat_reasoning_with_braces_in_prose_still_retries():
    """Si content llega vacío y reasoning_content menciona '{...}' en prosa, igual detecta reasoning_only_no_json y reintenta."""
    calls: list[dict] = []

    class _FakeCompletions:
        def create(self, **kwargs):
            calls.append(dict(kwargs))
            if len(calls) == 1:
                msg = SimpleNamespace(
                    content="",
                    reasoning_content='We need {"plane": "XZ"} to build the channel, let us think more...',
                )
            else:
                msg = SimpleNamespace(content='{"ok": true}', reasoning_content="")
            usage = SimpleNamespace(prompt_tokens=100, completion_tokens=50, total_tokens=150)
            return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=usage)

    prov = OpenAICompatibleProvider(
        base_url="https://token-plan-sgp.xiaomimimo.com/v1",
        api_key="fake-mimo-key",
        model="mimo-v2.6-pro",
        tracking_id="xiaomi_mimo:mimo-v2.6-pro",
    )
    prov.client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))

    out = prov._chat_completion_with_fallback(
        messages=[{"role": "user", "content": "construye la pieza"}],
        temperature=0.1,
        max_tokens=16384,
        low_reasoning=False,
        json_object=True,
    )
    assert out == '{"ok": true}'
    assert len(calls) == 2
    assert calls[0].get("extra_body") == {"thinking": {"type": "disabled"}}
    assert calls[1].get("extra_body") == {"thinking": {"type": "disabled"}}


def test_new_validators_unfold_band_yz_sign_closed_end_and_outward_bbox_tolerance(tmp_path, monkeypatch):
    """Detecta cortes unfold en paredes, corte YZ con Z negativo, pared extrema faltante y evita falso desvío de pestañas."""
    from src.compiler.model_compiler import CompilationResult

    agent = SolidCraftDirectAgent(job_dir=tmp_path)
    bp = BlueprintSpec(
        nombre_pieza="Canal Sombrero",
        familia_pieza="chapa_metalica",
        espesor_mm=2.0,
        chequeo_4_vistas=FourViewChecklist(
            extremo_a_cerrado=True,
            extremo_b_cerrado=False,
            posicion_pestanas="outside",
            direccion_pestanas_superiores="hacia_afuera",
            pestanas_segmentadas_con_muescas=True,
            tiene_chaflan_o_corte_oblicuo=True,
        ),
        parametros=[
            BlueprintParam(nombre="ANCHO_EXTERIOR", valor=40.0),
            BlueprintParam(nombre="LARGO_TOTAL", valor=78.0),
        ],
        # Simula Fase 1 olvidando sumar pestañas salientes en bbox_esperado_mm
        bbox_esperado_mm=[20.0, 40.0, 78.0],
        agujeros_esperados=2,
    )

    fake_res = CompilationResult(
        success=True,
        job_id="v2_test",
        sc_path=str(tmp_path / "cad" / "v2_test.sc"),
        medidas={
            "bodies": [{
                "closed": True,
                "sheet_metal": True,
                "face_types": {"cylinder": 2, "plane": 10},
                "bbox": {"min": [-28.0, 0.0, 0.0], "max": [28.0, 78.0, 22.0]},
            }]
        },
        flat_pattern_info={"flat_size_mm": [78.0, 96.0]},
    )

    class _FakeCompiler:
        def __init__(self, *a, **kw):
            pass

        def compile(self, spec_dict):
            return fake_res

    monkeypatch.setattr("src.agents.solidcraft_agent.ModelCompiler", _FakeCompiler)
    bad_cmds = [
        {"command": "sheet.flange", "params": {"type": "contour", "sketch": "S1", "curves": ["c1"], "distance": 78}},
        {"command": "sheet.flange", "params": {"type": "edge", "edges": [[-20, 39, 22], [20, 39, 22]], "height": 10}},
        {"command": "sheet.unfold", "params": {"fixed": [0, 39, 0]}},
        {"command": "sketch.create", "params": {"plane": "XY"}},
        {"command": "sketch.rectangle.two_point", "params": {"p0": [-26, 10], "p1": [-18, 30]}},
        {"command": "sketch.circle.center", "params": {"center": [-22, 5], "diameter": 4}},
        {"command": "sketch.finish", "params": {}},
        {"command": "solid.extrude", "params": {"operation": "cut", "extent": "through_all"}},
        {"command": "sheet.refold", "params": {}},
        {"command": "sketch.create", "params": {"plane": "YZ"}},
        {"command": "sketch.line", "params": {"points": [[77, -20], [77, -6], [73, -20]], "closed": True}},
        {"command": "sketch.finish", "params": {}},
        {"command": "solid.extrude", "params": {"operation": "cut", "extent": "distance", "distance": 44}},
        {"command": "sheet.flat_pattern", "params": {"body": "Body1", "fixed": [0, 39, 0]}},
    ]
    _, _, _, issues = agent._compile_and_evaluate("v2_test", bp, bad_cmds, None, "")
    joined = "\n".join(issues).lower()
    assert "desvío dimensional" not in joined
    assert "paredes verticales" in joined
    assert "plano yz" in joined
    assert "extremo cerrado" in joined


def test_estimate_unfold_zones_across_a_bend_and_connection_error(tmp_path, monkeypatch):
    """Calcula zonas XY desplegadas, detecta 'across a bend' + cortes en pared aunque falle batch, y rota en Connection error."""
    from src.ai import _is_transient_provider_error
    from src.compiler.model_compiler import CompilationResult

    assert _is_transient_provider_error(RuntimeError("Connection error.")) is True

    sample_cmds = [
        {"command": "sheet.manage_rules", "params": {"action": "create", "thickness": 2.0, "bend_radius": 1.0, "k_factor": 0.4}},
        {"command": "sketch.create", "params": {"plane": "XZ", "name": "ProfileU"}},
        {"command": "sketch.line", "params": {"points": [[-20, -22], [-20, 0], [20, 0], [20, -22]], "closed": False}},
        {"command": "sketch.finish", "params": {}},
        {"command": "sheet.flange", "params": {"type": "contour", "sketch": "ProfileU", "curves": ["c1"], "distance": 79}},
        {"command": "sheet.flange", "params": {"type": "edge", "edges": [[-20, 39.5, 22], [20, 39.5, 22]], "height": 11}},
        {"command": "sheet.unfold", "params": {"fixed": [0, 39.5, 0]}},
        {"command": "sketch.create", "params": {"plane": "XY"}},
        {"command": "sketch.circle.center", "params": {"center": [26.35, 15], "diameter": 4}},
        {"command": "sketch.finish", "params": {}},
        {"command": "sheet.refold", "params": {}},
    ]
    zones = SolidCraftDirectAgent._estimate_unfold_zones(sample_cmds)
    assert zones is not None
    assert abs(zones["recommended_notch_x"][0] - 37.65) < 0.05
    assert abs(zones["recommended_hole_x"] - 42.65) < 0.05

    agent = SolidCraftDirectAgent(job_dir=tmp_path)
    bp = BlueprintSpec(
        nombre_pieza="Canal Bisel",
        familia_pieza="chapa_metalica",
        chequeo_4_vistas=FourViewChecklist(direccion_pestanas_superiores="hacia_afuera"),
    )
    fail_res = CompilationResult(
        success=False,
        job_id="bend_fail",
        errores=["solidcraft-cli[26]: solid.extrude: `Body1`: what Extrude2 cut reaches the edge of bend 3: not supported yet at a slant, on a roll or across a bend"],
        medidas={},
    )

    class _FakeCompiler:
        def __init__(self, *a, **kw):
            pass

        def compile(self, spec_dict):
            return fail_res

    monkeypatch.setattr("src.agents.solidcraft_agent.ModelCompiler", _FakeCompiler)
    _, comp_out, _, issues = agent._compile_and_evaluate("bend_fail", bp, sample_cmds, None, "")
    assert comp_out.medidas.get("unfold_zones") is not None
    joined = "\n".join(issues).lower()
    assert "doblez vivo" in joined
    assert "paredes verticales" in joined


def test_build_spec_dict_ignores_non_scalar_parametros_actualizados(tmp_path):
    """Si una IA devuelve una lista en `parametros_actualizados.valor`, `_build_spec_dict` la ignora sin lanzar ValidationError."""
    agent = SolidCraftDirectAgent(job_dir=tmp_path)
    bp = BlueprintSpec(nombre_pieza="Test", familia_pieza="chapa_metalica")
    extra = [
        BlueprintParam(nombre="ANCHO", valor=40.0),
        BlueprintParam(nombre="RANGO_MUESCA", valor=[26.65, 36.65]),
    ]
    spec = agent._build_spec_dict("t_scalar", bp, [], extra_params=extra)
    assert "ANCHO" in spec.parametros
    assert spec.parametros["ANCHO"].valor == 40.0
    assert "RANGO_MUESCA" not in spec.parametros


def test_end_wall_orthographic_clue_and_interactive_mcp_session_real(tmp_path, monkeypatch):
    """Valida detección de pista ortográfica de pared trasera y sesión MCP interactiva paso a paso con checkpoint visual obligatorio."""
    from PIL import Image

    bp = BlueprintSpec(
        nombre_pieza="Canal U Interactivo",
        familia_pieza="chapa_metalica",
        espesor_mm=2.0,
        parametros=[
            BlueprintParam(nombre="LARGO_BASE", valor=77.0),
            BlueprintParam(nombre="LARGO_TOTAL", valor=78.0),
        ],
    )
    clue = SolidCraftDirectAgent._detect_end_wall_orthographic_clue(bp)
    assert "PARED TRASERA" in clue
    assert "77.0" in clue and "78.0" in clue

    if not SOLIDCRAFT_CLI_PATH.exists():
        pytest.skip("solidcraft-cli.exe no instalado para prueba real MCP interactiva")

    img_p = tmp_path / "plano.png"
    Image.new("RGB", (600, 450), (255, 255, 255)).save(img_p)
    ev = EvidenciaResult(job_id="mcp_it", archivo_origen="plano.png", tipo_archivo="imagen", paginas_renderizadas=[str(img_p)])

    turns = [
        McpStepAction(
            paso_actual="Perfil U base",
            accion="execute",
            commands=[
                {"command": "sheet.manage_rules", "params": {"action": "create", "name": "R2", "thickness": 2.0, "bend_radius": 1.0, "k_factor": 0.4, "activate": True}},
                {"command": "sketch.create", "params": {"plane": "XZ", "name": "S1"}},
                {"command": "sketch.line", "params": {"points": [[-20, -20], [-20, 0], [20, 0], [20, -20]], "closed": False, "ids": ["c1", "c2", "c3"]}},
                {"command": "sketch.finish", "params": {}},
                {"command": "sheet.flange", "params": {"type": "contour", "sketch": "S1", "curves": ["c1", "c2", "c3"], "distance": 60, "orientation": "side1", "flip": False, "rule": "R2"}},
            ],
        ),
        McpStepAction(
            paso_actual="Desplegar para medir XY real",
            accion="execute",
            commands=[{"command": "sheet.unfold", "params": {"fixed": [0, 30, 0]}}],
        ),
        McpStepAction(
            paso_actual="Replegar",
            accion="execute",
            commands=[{"command": "sheet.refold", "params": {}}],
        ),
        # Intento 1 de finish -> debe ser interceptado por el checkpoint visual obligatorio de pared trasera
        McpStepAction(paso_actual="Intentar cerrar sin auditar", accion="finish"),
        # Tras recibir collage 2x2, agrega pared trasera y cierra
        McpStepAction(
            paso_actual="Agregar pared trasera",
            accion="execute",
            commands=[
                {"command": "sheet.flange", "params": {"type": "edge", "edges": [[0, 0, 0]], "angle": 90, "height": 20, "height_from": "outer", "position": "outside", "flip": True}},
            ],
        ),
        McpStepAction(paso_actual="Cierre final auditado", accion="finish"),
    ]
    seen_prompts: list[str] = []

    def _fake_fallback(role, fn, **kw):
        idx = len(seen_prompts)
        class _FakeProv:
            tracking_id = "xiaomi_mimo:mimo-v2.6-pro"
            def analyze_images_structured(self, images, prompt, response_model, **k):
                seen_prompts.append(prompt)
                return turns[min(idx, len(turns) - 1)]
        return fn(_FakeProv())

    monkeypatch.setattr("src.agents.solidcraft_agent.run_with_model_fallback", _fake_fallback)

    agent = SolidCraftDirectAgent(job_dir=tmp_path / "job_mcp")
    cmds, _, model_used = agent._run_interactive_mcp_session(
        input_file=img_p,
        evidencia=ev,
        bp=bp,
        evidence_str="{}",
        user_specs="",
        target_page=None,
        progress_cb=None,
        cancel_check=None,
    )
    assert model_used == "xiaomi_mimo:mimo-v2.6-pro"
    assert len(seen_prompts) == 6
    # Turno 3 debe haber recibido el rango desplegado REAL medido por SolidCraft
    assert "ESTADO DESPLEGADO ACTIVO" in seen_prompts[2]
    # Turno 5 debe haber recibido el checkpoint visual obligatorio de pared trasera
    assert "CHECKPOINT VISUAL OBLIGATORIO DE PARED TRASERA" in seen_prompts[4]
    assert (tmp_path / "job_mcp" / "cad" / "render_collage_2x2.png").exists()
    assert any(c.get("command") == "sheet.flange" and (c.get("params") or {}).get("type") == "edge" for c in cmds)
    assert any(c.get("command") == "sheet.flat_pattern" for c in cmds)


def test_four_view_checklist_has_estrategia_base_and_hem_fields():
    chk = FourViewChecklist(estrategia_base="base_flange_xy", tiene_dobladillo_hem=True)
    assert chk.estrategia_base == "base_flange_xy"
    assert chk.tiene_dobladillo_hem is True
    assert McpStepAction(accion="reset").accion == "reset"


def test_interactive_mcp_alerts_inverted_xz_unfold_wall_and_supports_reset(tmp_path, monkeypatch):
    """Detecta ContourFlange XZ invertido (∩), unfold sobre pared vertical (Z > T+1) y soporta accion='reset'."""
    from PIL import Image

    if not SOLIDCRAFT_CLI_PATH.exists():
        pytest.skip("solidcraft-cli.exe no instalado para prueba real MCP")

    img_p = tmp_path / "plano.png"
    Image.new("RGB", (600, 450), (255, 255, 255)).save(img_p)
    ev = EvidenciaResult(job_id="mcp_alerts", archivo_origen="plano.png", tipo_archivo="imagen", paginas_renderizadas=[str(img_p)])
    bp = BlueprintSpec(
        nombre_pieza="Bracket Alerta",
        familia_pieza="chapa_metalica",
        espesor_mm=1.0,
        chequeo_4_vistas=FourViewChecklist(estrategia_base="base_flange_xy", tiene_dobladillo_hem=True),
    )

    turns = [
        # T1: Contour XZ invertido (v=0 en puntas y v=-20 en piso) -> debe disparar alerta de inversión
        McpStepAction(
            paso_actual="Perfil XZ invertido",
            accion="execute",
            commands=[
                {"command": "sheet.manage_rules", "params": {"action": "create", "name": "R1", "thickness": 1.0, "bend_radius": 2.0, "k_factor": 0.4, "activate": True}},
                {"command": "sketch.create", "params": {"plane": "XZ", "name": "S_INV"}},
                {"command": "sketch.line", "params": {"points": [[-17.5, 0], [-17.5, -20], [17.5, -20], [17.5, 0]], "closed": False, "ids": ["l1", "l2", "l3"]}},
                {"command": "sketch.finish", "params": {}},
                {"command": "sheet.flange", "params": {"type": "contour", "sketch": "S_INV", "curves": ["l1", "l2", "l3"], "distance": 30, "orientation": "side1", "flip": False, "rule": "R1"}},
            ],
        ),
        # T2: Reset tras alerta de inversión
        McpStepAction(paso_actual="Reiniciar tras perfil invertido", accion="reset"),
        # T3: Construye perfil derecho en XY + pared vertical e intenta unfold fijando una pared vertical (Z=9)
        McpStepAction(
            paso_actual="Base XY limpia",
            accion="execute",
            commands=[
                {"command": "sheet.manage_rules", "params": {"action": "create", "name": "R1", "thickness": 1.0, "bend_radius": 2.0, "k_factor": 0.4, "bend_relief_shape": "rectangular", "relief_width": 1.0, "relief_depth": 1.0, "activate": True}},
                {"command": "sketch.create", "params": {"plane": "XY", "name": "S_BASE"}},
                {"command": "sketch.rectangle.two_point", "params": {"p0": [-17.5, -30], "p1": [17.5, 30]}},
                {"command": "sketch.finish", "params": {}},
                {"command": "sheet.flange", "params": {"type": "base", "sketch": "S_BASE", "rule": "R1"}},
                {"command": "sheet.flange", "params": {"type": "edge", "edges": [[17.5, 0, 1]], "angle": 90, "height": 20, "height_from": "outer", "position": "inside", "flip": False}},
            ],
        ),
        McpStepAction(
            paso_actual="Intentar unfold sobre pared vertical",
            accion="execute",
            commands=[{"command": "sheet.unfold", "params": {"fixed": [17.5, 0, 9.0]}}],
        ),
        McpStepAction(paso_actual="Auditar", accion="screenshot"),
        McpStepAction(paso_actual="Finalizar", accion="finish"),
    ]
    seen_prompts: list[str] = []

    def _fake_fallback(role, fn, **kw):
        idx = len(seen_prompts)
        class _FakeProv:
            tracking_id = "xiaomi_mimo:mimo-v2.6-pro"
            def analyze_images_structured(self, images, prompt, response_model, **k):
                seen_prompts.append(prompt)
                return turns[min(idx, len(turns) - 1)]
        return fn(_FakeProv())

    monkeypatch.setattr("src.agents.solidcraft_agent.run_with_model_fallback", _fake_fallback)

    agent = SolidCraftDirectAgent(job_dir=tmp_path / "job_alerts")
    cmds, _, _ = agent._run_interactive_mcp_session(
        input_file=img_p,
        evidencia=ev,
        bp=bp,
        evidence_str="{}",
        user_specs="",
        target_page=None,
        progress_cb=None,
        cancel_check=None,
    )
    assert "INVERTIDO" in seen_prompts[1]
    assert "RESET COMPLETO" in seen_prompts[2]
    assert "PARED VERTICAL" in seen_prompts[4]
    assert not any((c.get("params") or {}).get("sketch") == "S_INV" for c in cmds)
    assert any((c.get("params") or {}).get("sketch") == "S_BASE" for c in cmds)
    assert any(c.get("command") == "sheet.flat_pattern" for c in cmds)


def test_interactive_mcp_alerts_base_width_inflation_and_inward_top_flange(tmp_path, monkeypatch):
    """Detecta ensanche X de paredes base ('outside') y pestaña superior doblada hacia adentro cuando debe ir hacia afuera."""
    from PIL import Image

    if not SOLIDCRAFT_CLI_PATH.exists():
        pytest.skip("solidcraft-cli.exe no instalado para prueba real MCP")

    img_p = tmp_path / "plano.png"
    Image.new("RGB", (600, 450), (255, 255, 255)).save(img_p)
    ev = EvidenciaResult(job_id="mcp_w_alerts", archivo_origen="plano.png", tipo_archivo="imagen", paginas_renderizadas=[str(img_p)])
    bp = BlueprintSpec(
        nombre_pieza="Bracket Ancho y Ala",
        familia_pieza="chapa_metalica",
        espesor_mm=1.0,
        chequeo_4_vistas=FourViewChecklist(
            estrategia_base="base_flange_xy",
            direccion_pestanas_superiores="hacia_afuera",
        ),
    )

    turns = [
        # T1: Base XY de 35x60
        McpStepAction(
            paso_actual="Base 35x60",
            accion="execute",
            commands=[
                {"command": "sheet.manage_rules", "params": {"action": "create", "name": "R1", "thickness": 1.0, "bend_radius": 2.0, "k_factor": 0.4, "activate": True}},
                {"command": "sketch.create", "params": {"plane": "XY", "name": "S1"}},
                {"command": "sketch.rectangle.two_point", "params": {"p0": [-17.5, -30], "p1": [17.5, 30]}},
                {"command": "sketch.finish", "params": {}},
                {"command": "sheet.flange", "params": {"type": "base", "sketch": "S1", "rule": "R1"}},
            ],
        ),
        # T2: Paredes con position='outside' -> ensancha de 35 a ~41 (debe disparar ALERTA DE ANCHO)
        McpStepAction(
            paso_actual="Paredes outside erróneas",
            accion="execute",
            commands=[
                {"command": "sheet.flange", "params": {"type": "edge", "edges": [[-17.5, 0, 1], [17.5, 0, 1]], "angle": 90, "height": 20, "height_from": "outer", "position": "outside", "flip": False}},
            ],
        ),
        # T3: Undo
        McpStepAction(paso_actual="Deshacer outside", accion="undo"),
        # T4: Paredes con position='inside' -> mantiene X=35
        McpStepAction(
            paso_actual="Paredes inside correctas",
            accion="execute",
            commands=[
                {"command": "sheet.flange", "params": {"type": "edge", "edges": [[-17.5, 0, 1], [17.5, 0, 1]], "angle": 90, "height": 20, "height_from": "outer", "position": "inside", "flip": False}},
            ],
        ),
        # T5: Pestañas superiores dobladas hacia ADENTRO (flip=True en [±17.5,0,20]) -> no expande X (debe disparar ALERTA CRÍTICA)
        McpStepAction(
            paso_actual="Ala superior hacia adentro",
            accion="execute",
            commands=[
                {"command": "sheet.flange", "params": {"type": "edge", "edges": [[-17.5, 0, 20], [17.5, 0, 20]], "angle": 90, "height": 10, "height_from": "outer", "position": "inside", "flip": True}},
            ],
        ),
        McpStepAction(paso_actual="Deshacer ala hacia adentro", accion="undo"),
        McpStepAction(paso_actual="Auditar", accion="screenshot"),
        McpStepAction(paso_actual="Finalizar", accion="finish"),
    ]
    seen_prompts: list[str] = []

    def _fake_fallback(role, fn, **kw):
        idx = len(seen_prompts)
        class _FakeProv:
            tracking_id = "xiaomi_mimo:mimo-v2.6-pro"
            def analyze_images_structured(self, images, prompt, response_model, **k):
                seen_prompts.append(prompt)
                return turns[min(idx, len(turns) - 1)]
        return fn(_FakeProv())

    monkeypatch.setattr("src.agents.solidcraft_agent.run_with_model_fallback", _fake_fallback)

    agent = SolidCraftDirectAgent(job_dir=tmp_path / "job_w_alerts")
    cmds, _, _ = agent._run_interactive_mcp_session(
        input_file=img_p,
        evidencia=ev,
        bp=bp,
        evidence_str="{}",
        user_specs="",
        target_page=None,
        progress_cb=None,
        cancel_check=None,
    )
    assert "ALERTA DE ANCHO" in seen_prompts[2]
    assert "HACIA ADENTRO" in seen_prompts[5]
    assert any(c.get("command") == "sheet.flat_pattern" for c in cmds)


def test_text_only_provider_delegates_vision_but_stays_for_reasoning(tmp_path, monkeypatch):
    """Un modelo solo texto (supports_vision=False) delega tareas `vision` a uno multimodal (con o sin Híbrido) y sigue activo en `reasoning`."""
    tracker = ModelQuotaTracker(state_path=tmp_path / "usage.json")
    tracker.set_auto_priority(False)
    monkeypatch.setattr(sys.modules["src.ai.quota_tracker"], "quota_tracker", tracker)
    monkeypatch.setattr(ai_mod, "quota_tracker", tracker)

    catalog = [
        {"id": "deepseek_api_2:deepseek-v4-pro", "label": "DeepSeek Pro", "provider": "deepseek_api_2", "model": "deepseek-v4-pro", "free": False, "supports_vision": False, "intelligence_rank": 1, "task_tier": "complex_3d"},
        {"id": "xiaomi_mimo:mimo-v2.6-pro", "label": "MiMo Pro", "provider": "xiaomi_mimo", "model": "mimo-v2.6-pro", "free": False, "supports_vision": True, "intelligence_rank": 2, "task_tier": "complex_3d"},
        {"id": "deterministic:local", "label": "Local", "provider": "deterministic", "model": "local", "free": True, "intelligence_rank": 3, "task_tier": "deterministic"},
    ]
    from src.config import Settings

    monkeypatch.setattr(tracker, "_active_catalog", lambda: catalog)
    monkeypatch.setattr(tracker, "is_model_configured", lambda item, live_check=False: (True, ""))
    monkeypatch.setattr(Settings, "get_catalog_item", classmethod(lambda cls, cid: next((c for c in catalog if c["id"] == cid), None)))

    orig_choice = settings.active_model_choice
    try:
        settings.active_model_choice = "deepseek_api_2:deepseek-v4-pro"
        used_vision = []
        run_with_model_fallback("vision", lambda p: used_vision.append(settings.active_model_choice) or "ok", task_type="fast_read")
        assert used_vision == ["xiaomi_mimo:mimo-v2.6-pro"]
        # Tras delegar una llamada visual, restaura la selección del usuario para tareas puras de texto/código
        assert settings.active_model_choice == "deepseek_api_2:deepseek-v4-pro"

        used_reasoning = []
        run_with_model_fallback("reasoning", lambda p: used_reasoning.append(settings.active_model_choice) or "ok", task_type="text_repair")
        assert used_reasoning == ["deepseek_api_2:deepseek-v4-pro"]
    finally:
        settings.active_model_choice = orig_choice


def test_build_compact_evidence_exposes_vector_segments_and_centered_holes():
    ev = EvidenciaResult(job_id="v_ev", archivo_origen="plano.pdf", tipo_archivo="pdf_vectorial", unidades="mm")
    digest = {
        "correspondencia_vistas": {"bbox_3d_estimado_mm": [80.0, 60.0, 25.0], "hay_cortes_diagonales": True},
        "vistas_mm": [
            {
                "id": "vista_planta",
                "tipo": "planta",
                "ancho_mm": 60.0,
                "alto_mm": 80.0,
                "segmentos_principales_mm": [{"p0": [0.0, 0.0], "p1": [60.0, 0.0], "len": 60.0, "orient": "H"}],
                "perforaciones": [{"x": 5.0, "y": 10.0, "d": 4.0}],
            }
        ],
    }
    raw = SolidCraftDirectAgent._build_compact_evidence(ev, vec_digest=digest)
    parsed = json.loads(raw)
    vr = parsed["vector_resumen"]
    assert vr["hay_cortes_diagonales"] is True
    assert vr["vistas_geom"][0]["w_mm"] == 60.0
    assert vr["vistas_geom"][0]["segs"][0]["len"] == 60.0
    assert vr["vistas_geom"][0]["perforaciones"][0]["dx_ctr"] == -25.0


def test_run_falls_back_to_initial_script_when_mcp_returns_empty(tmp_path, monkeypatch):
    """Si _run_interactive_mcp_session devuelve [], run() invoca _generate_initial_script en vez de compilar vacío."""
    from PIL import Image

    img_p = tmp_path / "plano.png"
    Image.new("RGB", (400, 300), (255, 255, 255)).save(img_p)
    ev = EvidenciaResult(job_id="empty_fb", archivo_origen="plano.png", tipo_archivo="imagen", paginas_renderizadas=[str(img_p)])
    bp = BlueprintSpec(nombre_pieza="Canal Fallback", familia_pieza="chapa_metalica", espesor_mm=2.0)

    agent = SolidCraftDirectAgent(job_dir=tmp_path / "job_fb")
    monkeypatch.setattr(agent, "_inspect_blueprint", lambda *a, **kw: (bp, "xiaomi_mimo:mimo-v2.6-flash"))
    monkeypatch.setattr(agent, "_run_interactive_mcp_session", lambda *a, **kw: ([], [], "xiaomi_mimo:mimo-v2.6-pro"))

    fallback_cmds = [{"command": "sheet.manage_rules", "params": {"action": "create", "name": "R", "thickness": 2.0, "bend_radius": 2.0, "k_factor": 0.4, "activate": True}}]
    called = {"fallback": False}

    def _fake_init(_self_arg, *a, **kw):
        called["fallback"] = True
        return SolidCraftScriptResponse(commands=fallback_cmds), "xiaomi_mimo:mimo-v2.6-pro"

    seen_build = {}

    def _fake_build(job_id, bp, init_commands, **kw):
        seen_build["cmds"] = list(init_commands)
        from src.compiler.model_compiler import CompilationResult
        spec = agent._build_spec_dict(job_id, bp, init_commands)
        return spec, CompilationResult(success=False, errores=["simulado"]), {}, ["err"]

    monkeypatch.setattr(agent, "_build_and_stabilize", _fake_build)
    monkeypatch.setattr("src.agents.solidcraft_agent.SOLIDCRAFT_CLI_PATH", img_p)  # exists() == True
    monkeypatch.setattr(SolidCraftDirectAgent, "_generate_initial_script", _fake_init)

    agent.run(img_p, ev, job_id="empty_fb")
    assert called["fallback"] is True
    assert seen_build["cmds"] == fallback_cmds




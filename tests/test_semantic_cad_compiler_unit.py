"""Pruebas unitarias rápidas para selección de caras en `_apply_wall_cutouts`, cancelación y auditoría v4."""
from __future__ import annotations

import time
from pathlib import Path
from unittest.mock import patch

from src.agents.cad_pipeline_v4 import CadPipelineV4Agent
from src.agents.orquestador_agent import ActionCancelledError
from src.compiler.semantic_cad_compiler import (
    SemanticCadSpec,
    WallCutout3D,
    _select_target_planar_face,
    compile_semantic_to_solidcraft,
)
from src.compiler.solidcraft_mcp_client import SolidCraftCancelledError
from src.models.evidencia import EvidenciaResult


def test_select_target_planar_face_prefers_wall_over_closer_thickness_edge():
    """Un taladro cerca de una esquina debe elegir la pared grande en su plano y no el canto delgado."""
    front_wall = {
        "name": "front_wall",
        "surface_type": "plane",
        "plane_normal": [0.0, -1.0, 0.0],
        "point": [0.0, -300.0, 85.0],
        "centroid": [0.0, -300.0, 85.0],
        "area": 124800.0,
    }
    thickness_edge = {
        "name": "thickness_edge",
        "surface_type": "plane",
        "plane_normal": [-1.0, 0.0, 0.0],
        "point": [-390.0, -297.5, 85.0],
        "centroid": [-390.0, -297.5, 85.0],
        "area": 850.0,
    }
    wc = WallCutout3D(kind="circle", center_xyz=[-360.0, -300.0, 25.0], diameter_mm=15.0)
    chosen = _select_target_planar_face([thickness_edge, front_wall], wc)
    assert chosen["name"] == "front_wall"


def test_select_target_planar_face_respects_slot_dir_orthogonality():
    """Un coliso con `slot_dir_xyz` debe rechazar caras cuya normal sea paralela al eje de la ranura."""
    side_wall = {
        "name": "side_wall",
        "surface_type": "plane",
        "plane_normal": [1.0, 0.0, 0.0],
        "point": [390.0, 0.0, 175.0],
        "centroid": [390.0, 0.0, 175.0],
        "area": 180000.0,
    }
    front_thickness = {
        "name": "front_thickness",
        "surface_type": "plane",
        "plane_normal": [0.0, -1.0, 0.0],
        "point": [387.5, -291.5, 120.0],
        "centroid": [387.5, -291.5, 120.0],
        "area": 1100.0,
    }
    wc = WallCutout3D(
        kind="slot",
        center_xyz=[390.0, -150.0, 120.0],
        slot_dir_xyz=[0.0, 1.0, 0.0],
        slot_length_cc_mm=80.0,
        slot_width_mm=20.0,
    )
    chosen = _select_target_planar_face([front_thickness, side_wall], wc)
    assert chosen["name"] == "side_wall"


def test_select_target_planar_face_picks_nearest_coplanar_tab():
    """Entre dos pestañas separadas coplanares, debe elegir la más cercana al centroide del corte."""
    tab_left = {
        "name": "tab_left",
        "surface_type": "plane",
        "plane_normal": [0.0, -1.0, 0.0],
        "point": [-35.0, -30.0, -15.0],
        "centroid": [-35.0, -30.0, -15.0],
        "area": 550.0,
    }
    tab_right = {
        "name": "tab_right",
        "surface_type": "plane",
        "plane_normal": [0.0, -1.0, 0.0],
        "point": [35.0, -30.0, -15.0],
        "centroid": [35.0, -30.0, -15.0],
        "area": 550.0,
    }
    wc = WallCutout3D(kind="circle", center_xyz=[-35.0, -30.0, -20.0], diameter_mm=8.0)
    chosen = _select_target_planar_face([tab_right, tab_left], wc)
    assert chosen["name"] == "tab_left"


def test_compile_semantic_honors_cancel_check_immediately(tmp_path: Path):
    """Si `cancel_check` retorna True antes de compilar, aborta sin lanzar SolidCraft."""
    spec = SemanticCadSpec(
        part_name="cancel_immediate",
        thickness_mm=2.0,
        bend_radius_mm=2.0,
        base_polygon_xy=[[-10.0, -10.0], [10.0, -10.0], [10.0, 10.0], [-10.0, 10.0]],
    )
    t0 = time.monotonic()
    try:
        compile_semantic_to_solidcraft(spec, tmp_path / "cad", "cancel_imm", cancel_check=lambda: True)
        raise AssertionError("Se esperaba SolidCraftCancelledError")
    except SolidCraftCancelledError:
        assert (time.monotonic() - t0) < 1.0


def test_pipeline_v4_translates_solidcraft_cancel_to_action_cancelled(tmp_path: Path):
    """CadPipelineV4Agent convierte SolidCraftCancelledError en ActionCancelledError."""
    from PIL import Image

    img_path = tmp_path / "plano.png"
    Image.new("RGB", (200, 200), (255, 255, 255)).save(img_path)

    evidencia = EvidenciaResult(
        job_id="test_cancel",
        archivo_origen="plano.png",
        tipo_archivo="raster_ocr",
    )
    agent = CadPipelineV4Agent(job_dir=tmp_path / "job")
    fake_spec = SemanticCadSpec(
        part_name="pieza",
        thickness_mm=2.0,
        bend_radius_mm=2.0,
        base_polygon_xy=[[-10.0, -10.0], [10.0, -10.0], [10.0, 10.0], [-10.0, 10.0]],
    )
    with patch("src.agents.cad_pipeline_v4.run_with_model_fallback", return_value=fake_spec), patch(
        "src.agents.cad_pipeline_v4.compile_semantic_to_solidcraft",
        side_effect=SolidCraftCancelledError("cancelado"),
    ):
        try:
            agent.run(input_file=img_path, evidencia=evidencia, job_id="test_cancel")
            raise AssertionError("Se esperaba ActionCancelledError")
        except ActionCancelledError:
            pass


def test_pipeline_v4_dynamic_prompt_and_freeform_one_shot_repair(tmp_path: Path):
    """`_build_semantic_system_prompt` incluye catálogo vivo y `solid_freeform` dispara 1 reparación si falla."""
    from PIL import Image
    from src.agents.cad_pipeline_v4 import FreeformRepairResponse, _build_semantic_system_prompt
    from src.compiler.semantic_cad_compiler import SemanticCompileResult

    sys_prompt = _build_semantic_system_prompt()
    assert "solid.extrude" in sys_prompt
    assert "sketch.create" in sys_prompt

    img_path = tmp_path / "bloque.png"
    Image.new("RGB", (200, 200), (255, 255, 255)).save(img_path)
    evidencia = EvidenciaResult(
        job_id="test_freeform_repair",
        archivo_origen="bloque.png",
        tipo_archivo="raster_ocr",
    )
    agent = CadPipelineV4Agent(job_dir=tmp_path / "job")

    bad_spec = SemanticCadSpec(
        part_name="Bloque mecanizado",
        familia_pieza="solido_mecanizado",
        mode="solid_freeform",
        freeform_commands=[{"command": "solid.extrude", "params": {"dist": 20}}],
    )
    fail_res = SemanticCompileResult(
        success=False,
        commands=bad_spec.freeform_commands,
        medidas={},
        flat_pattern_info=None,
        size_mm=None,
        faces=0,
        sheet_metal=False,
        sc_path=None,
        step_path=None,
        stl_path=None,
        flat_dxf_path=None,
        screenshots={},
        collage_path=None,
        failed={"error": "missing required parameter 'distance'"},
        warnings=[],
    )
    ok_cmds = [
        {"command": "sketch.create", "params": {"plane": "XY"}},
        {"command": "sketch.rectangle.two_point", "params": {"p0": [0, 0], "p1": [50, 50]}},
        {"command": "solid.extrude", "params": {"distance": 20}},
    ]
    ok_res = SemanticCompileResult(
        success=True,
        commands=ok_cmds,
        medidas={"bodies": [{"faces": 6}]},
        flat_pattern_info=None,
        size_mm=[50.0, 50.0, 20.0],
        faces=6,
        sheet_metal=False,
        sc_path=str(tmp_path / "ok.sc"),
        step_path=None,
        stl_path=None,
        flat_dxf_path=None,
        screenshots={},
        collage_path=None,
    )

    compile_calls = []

    def _fake_compile(spec, cad_dir, jid, cancel_check=None):
        compile_calls.append(spec.freeform_commands)
        return fail_res if len(compile_calls) == 1 else ok_res

    fallback_roles = []

    def _fake_fallback(role, fn, task_type="", estimated_tokens=0):
        fallback_roles.append(task_type)
        if len(fallback_roles) == 1:
            return bad_spec
        return FreeformRepairResponse(freeform_commands=ok_cmds, notes=["fixed param name"])

    with patch("src.agents.cad_pipeline_v4.run_with_model_fallback", side_effect=_fake_fallback), patch(
        "src.agents.cad_pipeline_v4.compile_semantic_to_solidcraft",
        side_effect=_fake_compile,
    ):
        _, model_spec, final_spec = agent.run(input_file=img_path, evidencia=evidencia, job_id="test_freeform_repair")

    assert len(compile_calls) == 2
    assert fallback_roles == ["fast_read", "audit_visual"]
    assert final_spec is not None
    assert final_spec.freeform_commands == ok_cmds
    assert model_spec.aprobado_por_usuario is True


def test_pipeline_v4_does_not_trigger_freeform_repair_for_sheet_metal(tmp_path: Path):
    """El flujo `sheet_metal_composable` no dispara reparación freeform aunque falle la compilación."""
    from PIL import Image
    from src.compiler.semantic_cad_compiler import SemanticCompileResult

    img_path = tmp_path / "chapa.png"
    Image.new("RGB", (200, 200), (255, 255, 255)).save(img_path)
    evidencia = EvidenciaResult(job_id="test_sheet_no_repair", archivo_origen="chapa.png", tipo_archivo="raster_ocr")
    agent = CadPipelineV4Agent(job_dir=tmp_path / "job")

    sheet_spec = SemanticCadSpec(
        part_name="Chapa",
        mode="sheet_metal_composable",
        base_polygon_xy=[[0, 0], [50, 0], [50, 30], [0, 30]],
    )
    fail_res = SemanticCompileResult(
        success=False, commands=[], medidas={}, flat_pattern_info=None, size_mm=None,
        faces=0, sheet_metal=False, sc_path=None, step_path=None, stl_path=None,
        flat_dxf_path=None, screenshots={}, collage_path=None, failed="err",
    )
    fallback_calls = []

    def _fake_fallback(role, fn, task_type="", estimated_tokens=0):
        fallback_calls.append(task_type)
        return sheet_spec

    with patch("src.agents.cad_pipeline_v4.run_with_model_fallback", side_effect=_fake_fallback), patch(
        "src.agents.cad_pipeline_v4.compile_semantic_to_solidcraft", return_value=fail_res
    ):
        agent.run(input_file=img_path, evidencia=evidencia, job_id="test_sheet_no_repair")

    assert fallback_calls == ["fast_read"]


def test_semantic_flange_0601_fields_and_stamped_step_verification(tmp_path: Path):
    """Valida campos `sheet.flange` 0.60.1 y verificación STEP con sello (`status == 'match'`)."""
    from src.compiler.semantic_cad_compiler import ComposableFlangeSpec
    from src.compiler.solidcraft_catalog import SOLIDCRAFT_CLI_PATH

    flg = ComposableFlangeSpec(
        name="flange_0601",
        edge_hints_xyz=[[0.0, 20.0, 2.0]],
        height_mm=15.0,
        height_from="tangent",
        position="middle",
        offset_mm=1.0,
        start_extension_mm=2.0,
        end_extension_mm=2.0,
    )
    assert flg.height_from == "tangent"
    assert flg.position == "middle"
    assert flg.offset_mm == 1.0

    if not SOLIDCRAFT_CLI_PATH.exists():
        return

    spec = SemanticCadSpec(
        part_name="Placa_0601_Verify",
        thickness_mm=2.0,
        bend_radius_mm=1.0,
        base_polygon_xy=[[-20.0, -15.0], [20.0, -15.0], [20.0, 15.0], [-20.0, 15.0]],
        flanges=[
            ComposableFlangeSpec(
                name="edge_mid",
                edge_hints_xyz=[[0.0, -15.0, 2.0]],
                direction_goal="up",
                height_mm=12.0,
                height_from="tangent",
                position="middle",
                start_extension_mm=1.5,
                end_extension_mm=1.5,
            )
        ],
    )
    res = compile_semantic_to_solidcraft(spec, tmp_path / "cad_0601", "verify_0601")
    assert res.success is True, f"falló compilación 0.60.1: {res.failed} {res.warnings}"
    assert res.medidas.get("export_verification", {}).get("status") == "match"

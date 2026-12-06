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

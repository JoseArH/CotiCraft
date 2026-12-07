"""Especificaciones Golden y chequeos unitarios deterministas embebidos en `src/` para entornos instalados sin `tests/`."""
from __future__ import annotations

from typing import Any, List, Tuple


def build_golden_cases(compiler_mod: Any) -> List[Tuple[str, Any, Tuple[float, float, float], int]]:
    """Construye las 3 piezas Golden usando las clases Pydantic del módulo compilador evaluado."""
    BaseCornerFillet = compiler_mod.BaseCornerFillet
    ComposableFlangeSpec = compiler_mod.ComposableFlangeSpec
    ComposableTabInterval = compiler_mod.ComposableTabInterval
    Cutout2D = compiler_mod.Cutout2D
    EdgeFeaturePoint = compiler_mod.EdgeFeaturePoint
    SemanticCadSpec = compiler_mod.SemanticCadSpec
    WallCutout3D = compiler_mod.WallCutout3D

    def _feismo():
        return SemanticCadSpec(
            part_name="Guarda de seguridad para micros",
            material_name="Cool Rolled",
            familia_pieza="chapa_metalica",
            que_estoy_viendo="Canal en U composable de chapa metálica con pared trasera cerrada, chaflán frontal y 3 pares de pestañas Ø4.",
            mode="sheet_metal_composable",
            thickness_mm=2.0,
            bend_radius_mm=2.0,
            k_factor=0.4,
            relief_shape="rectangular",
            relief_width_mm=2.0,
            relief_depth_mm=2.0,
            base_polygon_xy=[[-20.0, 0.0], [20.0, 0.0], [20.0, 76.0], [-20.0, 76.0]],
            flanges=[
                ComposableFlangeSpec(
                    name="side_walls",
                    edge_hints_xyz=[[-20.0, 38.0, 2.0], [20.0, 38.0, 2.0]],
                    direction_goal="up",
                    height_mm=26.0,
                    angle_deg=90.0,
                    height_from="outer",
                    position="inside",
                    corner_chamfers=[
                        EdgeFeaturePoint(near_xyz=[-19.0, 0.0, 25.0], value_mm=6.0),
                        EdgeFeaturePoint(near_xyz=[19.0, 0.0, 25.0], value_mm=6.0),
                    ],
                ),
                ComposableFlangeSpec(
                    name="back_wall",
                    edge_hints_xyz=[[0.0, 76.0, 2.0]],
                    direction_goal="up",
                    height_mm=26.0,
                    angle_deg=90.0,
                    height_from="outer",
                    position="outside",
                ),
                ComposableFlangeSpec(
                    name="top_flanges_tabs",
                    edge_hints_xyz=[[-20.0, 38.0, 26.0], [20.0, 38.0, 26.0]],
                    direction_goal="outward",
                    height_mm=12.0,
                    angle_deg=90.0,
                    height_from="outer",
                    position="inside",
                    tabs=[
                        ComposableTabInterval(start_mm=8.0, end_mm=18.0, along_axis="y", hole_diameter_mm=4.0, hole_pos_mm=13.0),
                        ComposableTabInterval(start_mm=34.0, end_mm=47.0, along_axis="y", hole_diameter_mm=4.0, hole_pos_mm=40.5),
                        ComposableTabInterval(start_mm=62.0, end_mm=72.0, along_axis="y", hole_diameter_mm=4.0, hole_pos_mm=67.0),
                    ],
                ),
            ],
        )

    def _2pes():
        return SemanticCadSpec(
            part_name="Exercise 216 Sheet Metal Steel Bracket",
            material_name="Mild Steel",
            familia_pieza="chapa_metalica",
            que_estoy_viendo="Placa base 35x60 con esquinas R5, agujero central Ø15, paredes laterales parciales 30 mm y alas con dobladillo 180°.",
            mode="sheet_metal_composable",
            thickness_mm=1.0,
            bend_radius_mm=2.0,
            k_factor=0.4,
            relief_shape="rectangular",
            relief_width_mm=1.0,
            relief_depth_mm=1.0,
            base_polygon_xy=[[-17.5, -30.0], [17.5, -30.0], [17.5, 30.0], [-17.5, 30.0]],
            base_corner_fillets=[
                BaseCornerFillet(near_xy=[-17.5, -30.0], radius_mm=5.0),
                BaseCornerFillet(near_xy=[17.5, -30.0], radius_mm=5.0),
                BaseCornerFillet(near_xy=[17.5, 30.0], radius_mm=5.0),
                BaseCornerFillet(near_xy=[-17.5, 30.0], radius_mm=5.0),
            ],
            base_cutouts=[Cutout2D(kind="circle", center_xy=[0.0, 0.0], diameter_mm=15.0)],
            flanges=[
                ComposableFlangeSpec(
                    name="side_walls_partial",
                    edge_hints_xyz=[[-17.5, 0.0, 1.0], [17.5, 0.0, 1.0]],
                    direction_goal="up",
                    height_mm=20.0,
                    angle_deg=90.0,
                    height_from="outer",
                    position="inside",
                    tabs=[ComposableTabInterval(start_mm=-15.0, end_mm=15.0, along_axis="y")],
                ),
                ComposableFlangeSpec(
                    name="top_outward_flanges",
                    edge_hints_xyz=[[-17.5, 0.0, 20.0], [17.5, 0.0, 20.0]],
                    direction_goal="outward",
                    height_mm=12.0,
                    angle_deg=90.0,
                    height_from="outer",
                    position="inside",
                    wall_cutouts=[
                        WallCutout3D(kind="circle", center_xyz=[-23.5, 0.0, 20.0], diameter_mm=4.0),
                        WallCutout3D(kind="circle", center_xyz=[23.5, 0.0, 20.0], diameter_mm=4.0),
                    ],
                ),
                ComposableFlangeSpec(
                    name="top_hems",
                    edge_hints_xyz=[[-28.5, 0.0, 19.5], [28.5, 0.0, 19.5]],
                    direction_goal="down",
                    is_hem=True,
                    hem_length_mm=3.0,
                    hem_gap_mm=1.0,
                ),
            ],
        )

    def _ex213():
        return SemanticCadSpec(
            part_name="Exercise 213 Sheet Metal Bracket",
            material_name="Mild Steel",
            familia_pieza="chapa_metalica",
            que_estoy_viendo="Placa trapezoidal con hexágono central y Ø8, pared trasera con R8 y coliso, y dos alas laterales con chaflán 5x45° y 4xØ5.",
            mode="sheet_metal_composable",
            thickness_mm=1.5,
            bend_radius_mm=1.5,
            k_factor=0.4,
            relief_shape="rectangular",
            relief_width_mm=1.5,
            relief_depth_mm=1.5,
            base_polygon_xy=[[-35.0, 0.0], [35.0, 0.0], [35.0, 60.0], [-35.0, 60.0]],
            base_cutouts=[
                Cutout2D(kind="polygon", center_xy=[0.0, 28.0], across_flats_mm=16.0, sides=6),
                Cutout2D(kind="circle", center_xy=[0.0, 48.0], diameter_mm=8.0),
            ],
            flanges=[
                ComposableFlangeSpec(
                    name="back_wall",
                    edge_hints_xyz=[[0.0, 0.0, 1.5]],
                    direction_goal="up",
                    height_mm=30.0,
                    angle_deg=90.0,
                    height_from="outer",
                    position="inside",
                    corner_fillets=[
                        EdgeFeaturePoint(near_xyz=[-35.0, 0.75, 30.0], value_mm=8.0),
                        EdgeFeaturePoint(near_xyz=[35.0, 0.75, 30.0], value_mm=8.0),
                    ],
                    wall_cutouts=[
                        WallCutout3D(
                            kind="slot",
                            center_xyz=[0.0, 0.75, 16.0],
                            slot_dir_xyz=[1.0, 0.0, 0.0],
                            slot_length_cc_mm=16.0,
                            slot_width_mm=6.0,
                        ),
                    ],
                ),
                ComposableFlangeSpec(
                    name="side_walls",
                    edge_hints_xyz=[[-35.0, 30.0, 1.5], [35.0, 30.0, 1.5]],
                    direction_goal="up",
                    height_mm=20.0,
                    angle_deg=90.0,
                    height_from="outer",
                    position="inside",
                    corner_chamfers=[
                        EdgeFeaturePoint(near_xyz=[-35.0, 60.0, 20.0], value_mm=5.0),
                        EdgeFeaturePoint(near_xyz=[35.0, 60.0, 20.0], value_mm=5.0),
                    ],
                    wall_cutouts=[
                        WallCutout3D(kind="circle", center_xyz=[-35.0, 30.0, 11.0], diameter_mm=5.0),
                        WallCutout3D(kind="circle", center_xyz=[35.0, 30.0, 11.0], diameter_mm=5.0),
                    ],
                ),
            ],
        )

    return [
        ("feismo", _feismo, (60.0, 80.0, 26.0), 50),
        ("2pes", _2pes, (60.0, 60.0, 20.0), 45),
        ("ex213", _ex213, (70.0, 60.0, 30.0), 35),
    ]


def run_embedded_unit_checks(compiler_mod: Any) -> None:
    """Ejecuta comprobaciones unitarias deterministas sin depender de la carpeta `tests/` ni de `pytest`."""
    WallCutout3D = compiler_mod.WallCutout3D
    select_face = compiler_mod._select_target_planar_face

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
    assert select_face([thickness_edge, front_wall], wc)["name"] == "front_wall"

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
    wc_slot = WallCutout3D(
        kind="slot",
        center_xyz=[390.0, -150.0, 120.0],
        slot_dir_xyz=[0.0, 1.0, 0.0],
        slot_length_cc_mm=80.0,
        slot_width_mm=20.0,
    )
    assert select_face([front_thickness, side_wall], wc_slot)["name"] == "side_wall"

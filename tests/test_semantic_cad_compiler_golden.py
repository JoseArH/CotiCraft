"""Pruebas Golden deterministas ($0 tokens IA) para validar el Compilador Composable Universal en SolidCraft 0.55.0+."""
from __future__ import annotations

from pathlib import Path
import pytest

from src.compiler.semantic_cad_compiler import (
    BaseCornerFillet,
    ComposableFlangeSpec,
    ComposableTabInterval,
    Cutout2D,
    EdgeFeaturePoint,
    SemanticCadSpec,
    SOLIDCRAFT_CLI_PATH,
    WallCutout3D,
    compile_semantic_to_solidcraft,
)


def _feismo_golden_spec() -> SemanticCadSpec:
    """Canal en U composable (60x80x26 mm, T=2, R=2) con pared trasera, chaflanes frontales y 3 pares de pestañas Ø4."""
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
        base_polygon_xy=[
            [-20.0, 0.0],
            [20.0, 0.0],
            [20.0, 76.0],
            [-20.0, 76.0],
        ],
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


def _2pes_golden_spec() -> SemanticCadSpec:
    """Bracket composable (60x60x20 mm, T=1, R=2) con esquinas R5, agujero central Ø15, alas con Ø4 y dobladillo 180°."""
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
        base_polygon_xy=[
            [-17.5, -30.0],
            [17.5, -30.0],
            [17.5, 30.0],
            [-17.5, 30.0],
        ],
        base_corner_fillets=[
            BaseCornerFillet(near_xy=[-17.5, -30.0], radius_mm=5.0),
            BaseCornerFillet(near_xy=[17.5, -30.0], radius_mm=5.0),
            BaseCornerFillet(near_xy=[17.5, 30.0], radius_mm=5.0),
            BaseCornerFillet(near_xy=[-17.5, 30.0], radius_mm=5.0),
        ],
        base_cutouts=[
            Cutout2D(kind="circle", center_xy=[0.0, 0.0], diameter_mm=15.0),
        ],
        flanges=[
            ComposableFlangeSpec(
                name="side_walls_partial",
                edge_hints_xyz=[[-17.5, 0.0, 1.0], [17.5, 0.0, 1.0]],
                direction_goal="up",
                height_mm=20.0,
                angle_deg=90.0,
                height_from="outer",
                position="inside",
                tabs=[
                    ComposableTabInterval(start_mm=-15.0, end_mm=15.0, along_axis="y"),
                ],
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


def _ex213_golden_spec() -> SemanticCadSpec:
    """Bracket trapezoidal composable (T=1.5, R=1.5) con recorte hexagonal, Ø8, pared trasera R8+coliso y paredes laterales con chaflán 5x45°."""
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
        base_polygon_xy=[
            [-35.0, 0.0],
            [35.0, 0.0],
            [35.0, 60.0],
            [-35.0, 60.0],
        ],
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


GOLDEN_CASES = [
    ("feismo", _feismo_golden_spec, (60.0, 80.0, 26.0), 50),
    ("2pes", _2pes_golden_spec, (60.0, 60.0, 20.0), 45),
    ("ex213", _ex213_golden_spec, (70.0, 60.0, 30.0), 35),
]


@pytest.mark.parametrize(("name", "spec_fn", "expected_bbox", "min_faces"), GOLDEN_CASES)
def test_semantic_cad_compiler_golden_parts(
    tmp_path: Path,
    name: str,
    spec_fn,
    expected_bbox: tuple[float, float, float],
    min_faces: int,
):
    if not SOLIDCRAFT_CLI_PATH.exists():
        pytest.skip("solidcraft-cli no instalado en este entorno")

    spec = spec_fn()
    res = compile_semantic_to_solidcraft(spec, tmp_path / name, f"golden_{name}")

    assert res.success is True, f"{name} falló: failed={res.failed} warnings={res.warnings}"
    assert res.sheet_metal is True
    assert res.faces >= min_faces
    assert res.size_mm is not None and len(res.size_mm) == 3
    for idx in range(3):
        assert abs(res.size_mm[idx] - expected_bbox[idx]) <= 1.5, (
            f"{name} bbox[{idx}]={res.size_mm[idx]} != {expected_bbox[idx]}"
        )
    assert res.sc_path and Path(res.sc_path).exists()
    assert res.step_path and Path(res.step_path).exists()
    assert res.stl_path and Path(res.stl_path).exists()
    assert res.flat_dxf_path and Path(res.flat_dxf_path).exists()
    assert res.collage_path and Path(res.collage_path).exists()


def test_golden_feismo_param_check_strict(tmp_path: Path, monkeypatch):
    if not SOLIDCRAFT_CLI_PATH.exists():
        pytest.skip("solidcraft-cli no instalado en este entorno")

    from src.compiler.solidcraft_mcp_client import SolidCraftMcpClient

    orig_init = SolidCraftMcpClient.__init__

    def _strict_init(self, *args, **kwargs):
        kwargs.setdefault("param_check", "strict")
        return orig_init(self, *args, **kwargs)

    monkeypatch.setattr(SolidCraftMcpClient, "__init__", _strict_init)

    res = compile_semantic_to_solidcraft(_feismo_golden_spec(), tmp_path, "golden_feismo_strict")
    assert res.success is True, f"strict feismo falló: failed={res.failed} warnings={res.warnings}"
    assert res.sheet_metal is True
    assert res.failed is None
    assert res.warnings == []
    assert res.size_mm is not None and len(res.size_mm) == 3
    for idx, exp in enumerate((60.0, 80.0, 26.0)):
        assert abs(res.size_mm[idx] - exp) <= 0.5, f"strict bbox[{idx}]={res.size_mm[idx]} != {exp}"

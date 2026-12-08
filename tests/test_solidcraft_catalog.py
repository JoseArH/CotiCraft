from __future__ import annotations

from src.compiler.model_compiler import ModelCompiler
from src.compiler.solidcraft_catalog import (
    SOLIDCRAFT_CLI_PATH,
    get_command_signature,
    get_compact_prompt_reference,
    get_valid_command_ids,
    is_planned_or_unavailable,
    is_valid_command,
    validate_operations_commands,
)
from src.compiler.solidcraft_client import SolidCraftClient


def test_solidcraft_catalog_verifies_real_commands_and_rejects_planned():
    valid_ids = get_valid_command_ids()
    assert len(valid_ids) >= 80
    if SOLIDCRAFT_CLI_PATH.exists():
        # Versión instalada SolidCraft 0.49.1 expone el catálogo completo real
        assert len(valid_ids) >= 600

    # Comandos reales verificados (incluyendo 0.49.1: sheet.bead, frame.rotate_member, inspect.classify_points, drawing.*)
    for real_cmd in (
        "sheet.manage_rules",
        "sheet.flange",
        "sheet.path_flange",
        "sheet.tab",
        "sheet.bead",
        "sheet.perforate",
        "sheet.unfold",
        "sheet.refold",
        "sheet.flat_pattern",
        "sheet.export_dxf",
        "frame.member",
        "frame.rotate_member",
        "frame.gusset",
        "solid.hole",
        "solid.pipe",
        "solid.shell",
        "construct.plane.offset",
        "construct.point.average",
        "body.remove_history",
        "inspect.classify_points",
        "inspect.compare_picture",
    ):
        assert is_valid_command(real_cmd) is True
        assert get_command_signature(real_cmd)

    if SOLIDCRAFT_CLI_PATH.exists():
        assert is_valid_command("drawing.center_line.add") is True
        assert is_planned_or_unavailable("drawing.center_line.add") is False

    # Comandos Planned / futuros en features.html que NO existen en la versión instalada deben quedar filtrados
    for planned_cmd in ("drawing.export.planned", "drawing.dimension.from_model.planned", "drawing.annotations.align"):
        assert is_valid_command(planned_cmd) is False
        assert is_planned_or_unavailable(planned_cmd) is True

    # Comando inventado por completo
    assert is_valid_command("solid.magic_box") is False
    assert is_planned_or_unavailable("solid.magic_box") is False

    ref = get_compact_prompt_reference("chapa_metalica")
    assert "sheet.flange" in ref
    assert "sheet.path_flange" in ref
    assert "sheet.tab" in ref
    assert "sheet.perforate" in ref
    assert "sheet.unfold" in ref
    assert "Planned' como sheet.unfold" not in ref
    assert "drawing.export.planned" not in ref
    assert len(ref) < 4000


def test_validate_operations_and_generic_compiler_filter(tmp_path):
    ops = [
        {"comando_mcp": "sheet.flange", "parametros": {"type": "base"}},
        {"comando_mcp": "drawing.export.planned", "parametros": {}},
        {"comando_mcp": "drawing.annotations.align", "parametros": {}},
    ]
    validos, warnings = validate_operations_commands(ops)
    assert validos == ["sheet.flange"]
    assert len(warnings) == 2

    # Verificar que _compile_generic advierte y no intenta ejecutar comandos Planned/inexistentes
    compiler = ModelCompiler(client=SolidCraftClient(), work_dir=str(tmp_path))
    spec = {
        "job_id": "test_planned_filter",
        "nombre_pieza": "Bloque con comando invalido",
        "material": {"tipo": "generico"},
        "estrategia": {"familia_pieza": "generico", "subtipo_pieza": "generico"},
        "parametros": {"ANCHO": {"valor": 50.0, "unidad": "mm"}, "ESPESOR": {"valor": 10.0, "unidad": "mm"}},
        "operaciones": [
            {"id": "op_bad", "comando_mcp": "drawing.export.planned", "parametros": {}},
        ],
    }
    res = compiler.compile(spec)
    assert any("drawing.export.planned" in w for w in res.advertencias)
    executed_cmds = [c["command"] for c in res.llamadas_mcp]
    assert "drawing.export.planned" not in executed_cmds


def test_compact_live_signature_and_freeform_reference(monkeypatch):
    from src.compiler import solidcraft_catalog as cat

    raw = (
        "plane: XY|XZ|YZ (sketch x, y along world +X, +Y); "
        "offset?: expr (distance along normal), flip?: bool (reverse direction)"
    )
    compacted = cat._compact_live_signature(raw, max_len=60)
    assert "(" not in compacted
    assert compacted.startswith("{")
    assert len(compacted) <= 63

    # Simular catálogo vivo para verificar que get_compact_prompt_reference y get_freeform_prompt_reference toman firmas vivas
    fake_live = {
        "sketch.create": {"id": "sketch.create", "params": "plane: XY|XZ|YZ (world plane); custom_live_param?: bool"},
        "solid.extrude": {"id": "solid.extrude", "params": "distance: expr; taper?: expr (draft angle)"},
        "frame.member": {"id": "frame.member", "params": "sketch, profile: {kind}"},
        "solid.pipe": {"id": "solid.pipe", "params": "path_sketch, path, diameter"},
        "solid.shell": {"id": "solid.shell", "params": "faces, thickness"},
        "sheet.flange": {"id": "sheet.flange", "params": "type, height, live_flange_param?: bool"},
    }
    monkeypatch.setattr(cat, "get_live_cli_catalog", lambda: fake_live)
    monkeypatch.setattr(cat, "get_valid_command_ids", lambda: frozenset(fake_live.keys()))

    ref_chapa = cat.get_compact_prompt_reference("chapa_metalica")
    assert "live_flange_param" in ref_chapa
    assert len(ref_chapa) < 4000

    ref_free = cat.get_freeform_prompt_reference()
    assert "custom_live_param" in ref_free
    assert "solid.extrude" in ref_free
    assert "frame.member" in ref_free
    assert "solid.pipe" in ref_free
    assert "solid.shell" in ref_free
    assert "sheet.flange" not in ref_free
    assert len(ref_free) <= 3200

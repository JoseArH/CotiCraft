"""
Catálogo vivo y verificado de comandos de SolidCraft (Gravity v4).

Combina el registro real instalado localmente (`solidcraft-cli.exe commands`, certificado en 0.64.0)
con una referencia curada compacta por dominio tecnológico. Evita alucinaciones de comandos
`Planned` o de versiones en desarrollo listados en docs.solidcraft.io/dev/features.html que aún
no existen en el binario instalado (p. ej. `*.planned`).
"""
from __future__ import annotations

import json
import logging
import os
import re
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

from ..config import hidden_subprocess_kwargs
from ..version import get_tested_solidcraft_version

logger = logging.getLogger(__name__)

SOLIDCRAFT_CLI_PATH = Path(
    os.environ.get("SOLIDCRAFT_CLI_PATH", r"C:\Program Files\SolidCraft\solidcraft-cli.exe")
)
_VERSION_CACHE: Optional[str] = None
_VERSION_MTIME_NS: Optional[int] = None

# Subconjunto curado con firmas verificadas en SolidCraft 0.64.0 por dominio (ahorra tokens al LLM)
DOMAIN_COMMAND_REFERENCE: Dict[str, Dict[str, str]] = {
    "chapa_metalica": {
        "sheet.manage_rules": "{name, thickness?, k_factor?, bend_radius?, bend_relief_shape?: rectangular|obround|tear, corner_relief_shape?: notch|round|rectangular|tear, relief_width?, relief_depth?, hem_gap?, gap?, material?, gauge?, bend_method?: air|bottoming|coining, angle_display?: bend|included, unfold_method?: k_factor|deduction|allowance, unfold_value?, active?: true}",
        "sheet.rule_library": "{material?} -> calibres y radio mínimo",
        "sheet.rules": "{} -> reglas activas",
        "sheet.flange": (
            "{type?: base|edge|contour, sketch?, curves?, distance?, orientation?: center|side1|side2, symmetric?: bool, "
            "edges?, height?, angle?, radius?, height_from?: outer|inner|tangent, segments?, then?, "
            "position?: inside|outside|middle|material_outside|tangent, offset?, start_setback?, end_setback?, "
            "start_extension?, end_extension?, flip?, corner_relief_shape?, corner_relief?, bend_relief_shape?, profile?}"
        ),
        "sheet.path_flange": "{edge: [x,y,z], sketch, curves: [ids], radius?}",
        "sheet.tab": "{sketch?, profiles?, exact_regions?, body?}",
        "sheet.fold": "{points: [[x,y,z],[x,y,z]] | line: {sketch, curve}, angle?, radius?, position?: centerline|start|end|mould, stays?: left|right, fixed?: [x,y,z], flip?}",
        "sheet.jog": "{points: [[x,y,z],[x,y,z]] | line: {sketch, curve}, offset, measure?: outside|inside|faces, angle?, radius?, position?: start|middle|end, stays?: left|right, fixed?, flip?}",
        "sheet.hem": "{edges: [[x,y,z]], length, gap?, flip?}",
        "sheet.bead": "{sketch?, curves: [line_ids], depth, width}",
        "sheet.unfold": "{body?, fixed?: [x,y,z]}",
        "sheet.refold": "{body?}",
        "sheet.convert": "{body, face: [x,y,z], bends?: [[x,y,z]], rule?, keep_body?: bool}",
        "sheet.recognize": "{body, face?, skip?, bends?, rule?|new_rule?}",
        "sheet.measure_body": "{body, face?} -> thickness_mm, bend_radii_mm",
        "sheet.perforate": "{diameter, pitch, margin?, pattern?: staggered|square, cut?: annotate|model, sketch?, body?}",
        "sheet.flat_pattern": "{body?, summary?: bool} -> flat_size_mm, blank_size_mm, blank_angle_deg, cutout_shapes, bends",
        "sheet.bend_notes.add": "{body?} -> body, notes",
        "sheet.export_dxf": "{body?, path, bend_lines?: bool, bend_notes?: bool}",
        "sheet.export_bend_table": "{body?, format?: csv|json, path?}",
    },
    "perfil_estructural": {
        "frame.profile.list": "{family?: RSC|PFC|RSA|SHS|RHS|CHS} -> lista perfiles estándar disponibles",
        "frame.profile.properties": "{profile: {kind, ...} | {size}}",
        "frame.member": (
            "{sketch?, lines?, pairs?, profile: {kind: bar|round_bar|rect_tube(width,height,wall)|round_tube(diameter,wall)|angle(width,height,thickness)|channel|i_beam} | {size}, "
            "anchor?: center|origin|..., locate?: [x,y], angle?: deg, up?: X|-X|Y|-Y|Z|-Z, turns?, corner?: auto|none|mitre|butt, coped?: bool, fit_ends?: bool, gap?: expr}"
        ),
        "frame.rotate_member": "{face: {face:[x,y,z], body, index}, angle: expr}",
        "frame.end_cap": "{faces: [{face: [x,y,z], body, index}], thickness, chamfer?, direction?: outward|inward}",
        "frame.gusset": "{supports: [{face:[x,y,z], body, index}, ...], leg1, leg2, thickness}",
        "frame.plate": "{face: [x,y,z], body?, index?, shape?: rectangle|round, width, height, diameter?, thickness}",
    },
    "tuberia_conducto": {
        "solid.pipe": "{path_sketch, path: [curve_ids], diameter, wall?, operation?: new|join|cut}",
        "solid.sweep": "{sketch, path_sketch, path: [curve_ids], orientation?: perpendicular|parallel, twist?, scale?, operation?}",
    },
    "plastico_moldeado": {
        "solid.extrude": "{distance | through_all: true | to_next: true, sketch?, profiles?, taper?, corner?: preserve_curvature|tangent|round, start_offset?, distance2?, operation?: new|join|cut|intersect, direction?: positive|negative|symmetric, keep_removed?: bool, targets?}",
        "solid.loft": "{sections: [{sketch, profiles?}, ...], rails?, centerline?, continuity?, operation?}",
        "solid.fillet": "{edges: [[x,y,z], ...], radius?, type?: constant|curvature|chord|two_distance|variable|spline, distance?, distance2?, flip?, corner?: rolling|g2, turn?: mitre|swept, tangent_chain?: true, fit?: exact|reduce|taper|keep_edge}",
        "solid.shell": "{faces: [[x,y,z], ...], thickness, direction?: inside|outside|both, tangent_chain?: bool}",
        "solid.draft": "{faces: [[x,y,z], ...], angle, neutral: XY|XZ|YZ}",
        "solid.rib": "{sketch, curves: [open_curve_ids], thickness, depth?, flip?, direction?: in_plane|normal, extend?: bool}",
        "solid.web": "{sketch, curves: [open_curve_ids], thickness, depth?, flip?, direction?: in_plane|normal, extend?: bool}",
    },
    "madera_carpinteria": {
        "solid.extrude": "{distance | to_next: true, sketch?, start_offset?, operation?: new|join|cut, direction?: positive|negative|symmetric}",
        "solid.hole": "{position: [x,y,z] | sketch, diameter, depth?, type?: simple|drilled|counterbore|countersink}",
        "solid.chamfer": "{edges: [[x,y,z], ...], distance, distance2?, angle?, flip?, tangent_chain?: true}",
        "solid.pattern.rectangular": "{features|bodies, dir1: [x,y,z], count1, spacing1, dir2?, count2?, spacing2?}",
    },
    "solido_mecanizado": {
        "solid.extrude": "{distance | through_all: true | to_next: true, sketch?, profiles?, start_offset?, distance2?, corner?, operation?: new|join|cut|intersect, direction?: positive|negative|symmetric, keep_removed?: bool, thin?: true, targets?}",
        "solid.revolve": "{sketch?, axis: X|Y|Z|{sketch,curve}, angle?: 360, angle2?, direction?, operation?}",
        "solid.hole": "{position: [x,y,z] | sketch, diameter | thread | clearance, fit?, head?: ISO 4762|ISO 7380-1|ISO 10642, modeled?: bool, depth?, to?, type?: simple|counterbore|countersink, cb_diameter?, cb_depth?}",
        "solid.thread": "{face: [x,y,z] | faces, designation?, modeled?: bool, extent?: full|length, ease_out?, tip?: none|start|both}",
        "solid.fillet": "{edges: [[x,y,z], ...], radius?, type?: constant|curvature|chord|two_distance|variable|spline, distance?, distance2?, flip?, corner?: rolling|g2, turn?: mitre|swept, tangent_chain?: true, fit?: exact|reduce|taper|keep_edge}",
        "solid.chamfer": "{edges: [[x,y,z], ...], distance, distance2?, angle?, flip?, tangent_chain?: true}",
        "solid.pattern.rectangular": "{features|bodies, dir1, count1, spacing1, dir2?, count2?, spacing2?}",
        "solid.pattern.circular": "{features|bodies, axis: X|Y|Z, count, angle?: 360}",
        "solid.mirror": "{features|bodies, plane: XY|XZ|YZ}",
        "solid.combine": "{target, tools, operation: join|cut|intersect}",
    },
    "croquizado_y_planos": {
        "sketch.create": "{plane: XY|XZ|YZ | {origin, x_dir, y_dir} | {face: [x,y,z], fixed?: bool}, offset?, flip?}",
        "sketch.line": "{points: [[x,y], ...], closed?: bool, construction?: bool}",
        "sketch.rectangle.two_point": "{p0: [x,y], p1: [x,y]}",
        "sketch.circle.center": "{center: [x,y], diameter | radius}",
        "sketch.arc.center_point": "{center, start, end | sweep}",
        "sketch.arc.three_point": "{start, through, end}",
        "sketch.slot.center_to_center": "{p0: [x,y], p1: [x,y], width}",
        "sketch.polygon.circumscribed": "{center, radius, sides}",
        "sketch.fillet": "{points: [...] | point, radius}",
        "sketch.chamfer.equal_distance": "{corners | edges, distance}",
        "sketch.insert_dxf": "{path | text, at?, scale?|width?|height?, angle?}",
        "sketch.finish": "{}",
        "construct.plane.offset": "{base: XY|XZ|YZ|plane, offset, name?}",
        "construct.plane.at_angle": "{base, axis, angle, name?}",
        "construct.plane.midplane": "{a, b, name?}",
        "parameters.add": "{name, expression, unit?: mm|deg}",
    },
    "verificacion_y_exportacion": {
        "inspect.measure": "{} -> bodies, bbox, volume_mm3, area_mm2, sheet_metal",
        "inspect.classify_points": "{body, points: [[x,y,z]], face?} -> inside|outside|on + cara B-rep",
        "inspect.silhouette": "{view?: front|back|left|right|top|bottom|iso, rows?}",
        "inspect.compare_picture": "{reference, view, part_fills_crop?: bool, fit?: width|height|both, overlay?}",
        "inspect.section": "{plane: XY|XZ|YZ, offset?}",
        "inspect.interference": "{}",
        "file.export_step": "{path, bodies?, stamp?, persistent_face_names?}",
        "file.verify_export": "{path, design?}",
        "inspect.thickness": "{min?, max?, clear?}",
        "file.export_stl": "{path}",
        "file.export_view_dxf": "{camera, hidden?: omit|dashed, curves?: lines|arcs, path?}",
        "file.export_face_dxf": "{body, point: [x,y,z], path?} -> {path|dxf, entities}",
    },
}

# Núcleo exacto de comandos invocados directamente por `semantic_cad_compiler.py` y `SolidCraftMcpClient`
SEMANTIC_COMPILER_CORE_COMMANDS: frozenset[str] = frozenset(
    {
        "file.new",
        "file.save",
        "file.export_step",
        "file.export_stl",
        "file.verify_export",
        "inspect.measure",
        "inspect.thickness",
        "sheet.manage_rules",
        "sheet.flange",
        "sheet.hem",
        "sheet.jog",
        "sheet.fold",
        "sheet.unfold",
        "sheet.refold",
        "sheet.flat_pattern",
        "sheet.export_dxf",
        "sketch.create",
        "sketch.line",
        "sketch.circle.center",
        "sketch.rectangle.two_point",
        "sketch.slot.center_to_center",
        "sketch.polygon.circumscribed",
        "sketch.finish",
        "solid.extrude",
        "solid.fillet",
        "solid.chamfer",
    }
)

# Comandos básicos garantizados en modo offline (cuando solidcraft-cli.exe no está presente en el host)
CORE_VALID_COMMANDS_FALLBACK: frozenset[str] = frozenset(
    {
        cmd_id
        for domain_map in DOMAIN_COMMAND_REFERENCE.values()
        for cmd_id in domain_map.keys()
    }
    | {
        "file.new",
        "file.save",
        "file.save_as",
        "file.export",
        "file.export_3mf",
        "file.export_obj",
        "file.export_face_dxf",
        "file.import",
        "file.insert_step",
        "file.insert_mesh",
        "sketch.arc.tangent",
        "sketch.arc3d",
        "sketch.line3d",
        "sketch.point3d",
        "sketch.spline3d",
        "sketch.circle.two_point",
        "sketch.circle.three_point",
        "sketch.slot.overall",
        "sketch.slot.center_point",
        "sketch.slot.arc_center",
        "sketch.slot.arc_three_point",
        "sketch.ellipse",
        "sketch.spline.fit_point",
        "sketch.offset",
        "sketch.trim",
        "sketch.mirror",
        "sketch.pattern.rectangular",
        "sketch.pattern.circular",
        "sketch.dimension",
        "sketch.constraint.coincident",
        "sketch.constraint.horizontal_vertical",
        "sketch.constraint.parallel",
        "sketch.constraint.perpendicular",
        "sketch.constraint.tangent",
        "sketch.constraint.equal",
        "sketch.constraint.on_plane",
        "solid.box",
        "solid.cylinder",
        "solid.sphere",
        "solid.cone",
        "solid.torus",
        "solid.boundary_fill",
        "solid.bounding_solid",
        "solid.cell_grid",
        "solid.coil",
        "solid.replace_face",
        "solid.web",
        "solid.emboss",
        "solid.press_pull",
        "solid.offset_face",
        "solid.split_body",
        "solid.split_face",
        "solid.move",
        "solid.scale",
        "solid.remove",
        "solid.align",
        "solid.pattern.path",
        "frame.trim",
        "frame.multi_trim",
        "frame.remove_member",
        "frame.profile.insert",
        "model.faces",
        "model.edges",
        "model.body_features",
        "model.mesh",
        "model.threads",
        "body.rename",
        "body.repair",
        "body.collision",
        "body.print_face",
        "body.print_faces",
        "body.remove_history",
        "construct.point.average",
        "inspect.center_of_mass",
        "inspect.clearance",
        "inspect.hole_stacks",
        "inspect.parameter_sweep",
        "inspect.parameter_variants",
        "sketch.insert_svg",
        "sketch.insert_dxf",
        "sketch.inspect",
        "sketch.drawing_bounds",
        "canvas.insert",
        "canvas.calibrate",
        "canvas.straighten",
        "canvas.to_sketch",
        "sheet.tab",
        "sheet.bead",
        "sheet.jog",
        "sheet.hem",
        "sheet.fold",
        "sheet.convert",
        "sheet.path_flange",
        "sheet.unfold",
        "sheet.refold",
        "sheet.recognize",
        "sheet.measure_body",
        "sheet.rule_library",
        "sheet.bend_notes.add",
        "sheet.export_dxf",
        "sheet.export_bend_table",
        "bend_note.list",
        "bend_note.place",
        "bend_note.delete",
        "annotation.check",
        "annotation.list",
        "assemble.begin",
        "assemble.finish",
        "assemble.cancel",
        "component.mirror",
        "file.verify_export",
        "inspect.thickness",
        "weld.execution_class",
        "weld.export",
        "weld.import_points",
        "route.accept",
        "route.body",
        "drawing.gdt.frame.add",
        "drawing.gdt.datum.add",
        "drawing.hardware_callout.add",
        "drawing.center_circle.add",
        "drawing.center_circle.edit",
        "drawing.center_circle.inspect",
        "drawing.center_circle.remove",
        "drawing.center_marks.from_holes",
        "drawing.centre_line",
        "route.check",
        "view.front",
        "view.top",
        "view.left",
        "view.right",
        "view.isometric",
    }
)


def get_installed_solidcraft_version(force: bool = False) -> Optional[str]:
    """Consulta la versión real de SolidCraft instalada localmente (`solidcraft-cli --version`)."""
    global _VERSION_CACHE, _VERSION_MTIME_NS
    if not SOLIDCRAFT_CLI_PATH.exists():
        return None
    try:
        cur_mtime = SOLIDCRAFT_CLI_PATH.stat().st_mtime_ns
    except OSError:
        cur_mtime = None
    if (
        not force
        and _VERSION_CACHE is not None
        and (cur_mtime is None or _VERSION_MTIME_NS == cur_mtime)
    ):
        return _VERSION_CACHE
    try:
        proc = subprocess.run(
            [str(SOLIDCRAFT_CLI_PATH), "--version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=10,
            **hidden_subprocess_kwargs(),
        )
        out = (proc.stdout or proc.stderr or "").strip()
        m = re.search(r"(\d+\.\d+\.\d+(?:[-+][A-Za-z0-9._-]+)?)", out)
        if m:
            _VERSION_CACHE = m.group(1)
            _VERSION_MTIME_NS = cur_mtime
            return _VERSION_CACHE
    except Exception as exc:
        logger.debug(f"No se pudo consultar solidcraft-cli --version: {exc}")
    return None


def get_raw_cli_commands_snapshot() -> Dict[str, Dict[str, Any]]:
    """
    Obtiene el snapshot completo del catálogo CLI (incluyendo comandos deshabilitados/planned)
    para detectar diferencias reales tras actualizar SolidCraft.
    """
    if not SOLIDCRAFT_CLI_PATH.exists():
        return {}
    try:
        proc = subprocess.run(
            [str(SOLIDCRAFT_CLI_PATH), "commands"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=15,
            **hidden_subprocess_kwargs(),
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return {}
        data = json.loads(proc.stdout)
        if not isinstance(data, list):
            return {}
        snap: Dict[str, Dict[str, Any]] = {}
        for item in data:
            if not isinstance(item, dict) or not item.get("id"):
                continue
            cid = str(item["id"])
            reason = str(item.get("disabled_reason") or "")
            planned = bool(item.get("planned")) or (
                not item.get("enabled", True)
                and (
                    "not supported yet" in reason.lower()
                    or "planned" in reason.lower()
                    or cid.endswith(".planned")
                )
            )
            snap[cid] = {
                "enabled": bool(item.get("enabled", True)) and not planned,
                "params": str(item.get("params") or ""),
                "disabled_reason": reason,
                "planned": planned,
            }
        return snap
    except Exception as e:
        logger.debug(f"No se pudo obtener snapshot completo de solidcraft-cli commands: {e}")
    return {}


@lru_cache(maxsize=1)
def get_live_cli_catalog() -> Dict[str, Dict[str, Any]]:
    """
    Consulta `solidcraft-cli.exe commands` una única vez por proceso para obtener el catálogo exacto
    de la versión instalada en este equipo (sin comandos Planned ni de versiones futuras).
    """
    if not SOLIDCRAFT_CLI_PATH.exists():
        return {}
    try:
        proc = subprocess.run(
            [str(SOLIDCRAFT_CLI_PATH), "commands"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=15,
            **hidden_subprocess_kwargs(),
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return {}
        data = json.loads(proc.stdout)
        if isinstance(data, list):
            catalog: Dict[str, Dict[str, Any]] = {}
            for item in data:
                if not isinstance(item, dict) or not item.get("id"):
                    continue
                cid = str(item["id"])
                reason = str(item.get("disabled_reason") or "").lower()
                if not item.get("enabled", True) and (
                    "not supported yet" in reason or "planned" in reason or cid.endswith(".planned")
                ):
                    continue
                catalog[cid] = item
            return catalog
    except Exception as e:
        logger.debug(f"No se pudo consultar solidcraft-cli commands: {e}")
    return {}


def refresh_solidcraft_catalog() -> Dict[str, Dict[str, Any]]:
    """Limpia las cachés en memoria de versión y catálogo CLI y recarga desde disco."""
    global _VERSION_CACHE
    _VERSION_CACHE = None
    get_live_cli_catalog.cache_clear()
    get_installed_solidcraft_version(force=True)
    return get_live_cli_catalog()


def get_valid_command_ids() -> frozenset[str]:
    """Retorna el conjunto exacto de IDs de comandos ejecutables disponibles."""
    live = get_live_cli_catalog()
    if live:
        return frozenset(live.keys())
    return CORE_VALID_COMMANDS_FALLBACK


def is_valid_command(cmd_id: Optional[str]) -> bool:
    """Verifica si un comando pertenece realmente al registro ejecutable de SolidCraft."""
    if not cmd_id or not isinstance(cmd_id, str):
        return False
    clean = cmd_id.strip()
    return clean in get_valid_command_ids()


def get_command_signature(cmd_id: str) -> Optional[str]:
    """Devuelve la firma de parámetros oficial del comando desde CLI vivo o referencia curada."""
    clean = (cmd_id or "").strip()
    live = get_live_cli_catalog()
    if clean in live:
        return str(live[clean].get("params") or "")
    for domain_map in DOMAIN_COMMAND_REFERENCE.values():
        if clean in domain_map:
            return domain_map[clean]
    return None


def is_planned_or_unavailable(cmd_id: Optional[str]) -> bool:
    """Detecta comandos en desarrollo (`*.planned`) o categorías no presentes en la versión instalada."""
    if not cmd_id:
        return False
    clean = cmd_id.strip()
    if clean in get_valid_command_ids():
        return False
    return clean.endswith(".planned") or clean.startswith(("drawing.", "assembly.bom."))


def _compact_live_signature(raw_params: str, max_len: int = 100) -> str:
    """Compacta una firma `params` devuelta por `solidcraft-cli commands` eliminando prosa entre paréntesis."""
    s = str(raw_params or "").strip()
    if not s:
        return ""
    for _ in range(4):
        stripped = re.sub(r"\([^()]*\)", "", s)
        if stripped == s:
            break
        s = stripped
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"\s+([,;:])", r"\1", s)
    s = s.strip(" ,;")
    if not s:
        return ""
    if len(s) > max_len:
        cut = s[: max(1, max_len - 1)]
        sep_idx = max(cut.rfind(","), cut.rfind(";"))
        if sep_idx >= int(max_len * 0.45):
            cut = cut[:sep_idx]
        s = cut.rstrip(" ,;:") + "…"
    if not s.startswith("{") and "->" not in s:
        s = f"{{{s}}}"
    return s


def _format_catalog_entry(
    cid: str,
    fallback_sig: str,
    live: Dict[str, Dict[str, Any]],
    prefer_live: bool = True,
    max_sig_len: int = 85,
) -> str:
    """Formatea una línea de comando usando la firma viva compactada si está disponible."""
    sig = fallback_sig
    if prefer_live and cid in live:
        compact = _compact_live_signature(str(live[cid].get("params") or ""), max_len=max_sig_len)
        if compact:
            sig = compact
    return f"- {cid}: {sig}"


def get_compact_prompt_reference(familia_pieza: Optional[str] = None, prefer_live: bool = True) -> str:
    """
    Genera una guía compacta de comandos reales de SolidCraft adaptada al dominio
    de la pieza (para evitar alucinaciones de comandos y ahorrar >90% de tokens frente al registro completo).
    """
    sections: list[str] = []
    if familia_pieza and familia_pieza in DOMAIN_COMMAND_REFERENCE:
        sections.append(familia_pieza)
    else:
        sections.extend([
            "chapa_metalica",
            "perfil_estructural",
            "tuberia_conducto",
            "plastico_moldeado",
            "madera_carpinteria",
            "solido_mecanizado",
        ])

    if "croquizado_y_planos" not in sections:
        sections.append("croquizado_y_planos")
    if "verificacion_y_exportacion" not in sections:
        sections.append("verificacion_y_exportacion")

    live = get_live_cli_catalog()
    valid_ids = frozenset(live.keys()) if live else get_valid_command_ids()
    sc_ver = get_installed_solidcraft_version() or get_tested_solidcraft_version()
    lines = [f"REFERENCIA OFICIAL VERIFICADA DE COMANDOS SOLIDCRAFT ({sc_ver} — usa solo IDs verificados; prohíbese inventar IDs o usar comandos '*.planned'):"]
    for sec in sections:
        cmds = DOMAIN_COMMAND_REFERENCE.get(sec, {})
        if not cmds:
            continue
        lines.append(f"[{sec}]")
        for cid, sig in cmds.items():
            if not live or cid in valid_ids:
                lines.append(_format_catalog_entry(cid, sig, live, prefer_live=prefer_live, max_sig_len=56))
        if sec == "chapa_metalica":
            lines.append(
                "  * PATRÓN HÍBRIDO CHAPA COMPLEJA (ventanas sobre pliegues o lengüetas UP 90°): "
                "paredes de espesor T con `solid.extrude` (new/join) + pliegues con `solid.fillet` "
                "(R_BEND int. y R_BEND+T ext.) + arcos concéntricos para lengüeta + `solid.fillet` en esquinas + `sheet.recognize` + `sheet.flat_pattern`."
            )
    return "\n".join(lines)


def get_freeform_prompt_reference(max_chars: int = 3200) -> str:
    """
    Genera una referencia compacta y viva de comandos SolidCraft para piezas `solid_freeform`
    (sólidos mecanizados, perfiles estructurales, tuberías y plásticos), sin inflar el prompt con `sheet.*`.
    """
    freeform_sections = (
        "croquizado_y_planos",
        "solido_mecanizado",
        "perfil_estructural",
        "tuberia_conducto",
        "plastico_moldeado",
    )
    live = get_live_cli_catalog()
    valid_ids = frozenset(live.keys()) if live else get_valid_command_ids()
    sc_ver = get_installed_solidcraft_version() or "instalada"
    header = (
        f"CATÁLOGO VIVO SOLIDCRAFT ({sc_ver}) PARA `mode: \"solid_freeform\"` "
        "(usa únicamente estos IDs verificados y sus parámetros):"
    )
    lines: list[str] = [header]
    total_len = len(header)
    seen_ids: set[str] = set()

    for sec in freeform_sections:
        cmds = DOMAIN_COMMAND_REFERENCE.get(sec, {})
        sec_lines: list[str] = []
        for cid, fallback_sig in cmds.items():
            if cid in seen_ids:
                continue
            if live and cid not in valid_ids:
                continue
            seen_ids.add(cid)
            sec_lines.append(_format_catalog_entry(cid, fallback_sig, live, prefer_live=True, max_sig_len=55))
        if not sec_lines:
            continue
        sec_header = f"[{sec}]"
        if total_len + 1 + len(sec_header) + 1 + len(sec_lines[0]) > max_chars:
            break
        lines.append(sec_header)
        total_len += 1 + len(sec_header)
        for entry in sec_lines:
            if total_len + 1 + len(entry) > max_chars:
                return "\n".join(lines)
            lines.append(entry)
            total_len += 1 + len(entry)
    return "\n".join(lines)


def validate_operations_commands(operaciones: Iterable[Any]) -> tuple[list[str], list[str]]:
    """
    Valida una lista de `OperacionParametrica` (o dicts) contra el catálogo real.
    Retorna `(validos, advertencias)`.
    """
    validos: list[str] = []
    warnings: list[str] = []
    sc_ver = get_installed_solidcraft_version() or get_tested_solidcraft_version()
    for op in operaciones:
        cmd = op.get("comando_mcp") if isinstance(op, dict) else getattr(op, "comando_mcp", None)
        if not cmd:
            continue
        if is_valid_command(cmd):
            validos.append(cmd)
        elif is_planned_or_unavailable(cmd):
            warnings.append(
                f"El comando '{cmd}' figura en documentación de desarrollo/Planned pero NO está disponible en SolidCraft {sc_ver}."
            )
        else:
            warnings.append(
                f"Comando '{cmd}' no reconocido en el registro oficial de SolidCraft {sc_ver}."
            )
    return validos, warnings

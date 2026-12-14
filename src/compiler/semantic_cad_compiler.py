"""Compilador Composable Universal hacia SolidCraft 0.64.0 (Gravity v4).

CERO plantillas rígidas por pieza (`u_channel_xz` / `base_plate_xy` eliminados).
Convierte cualquier especificación composable libre (`SemanticCadSpec`) o secuencia
nativa (`solid_freeform`) en comandos verificados de SolidCraft 0.64.0:
- Polígono base 2D arbitrario (`base_polygon_xy`) + redondeos de esquina + recortes (círculo, coliso, polígono/hexágono, rectángulo)
- Pliegues composables ordenados por arista B-rep real (`body_topology`), resolviendo `flip` deterministamente (`up | down | outward | inward`) y evitando recortes diagonales en aristas contiguas no ortogonales (`start_setback`/`end_setback`)
- Chaflanes simétricos/asimétricos (`solid.chamfer` con `distance2`/`angle`/`flip`), redondeos (`solid.fillet` con `tangent_chain: false`, `two_distance` y fallback `fit: reduce`), dobladillos (`sheet.hem`), escalones (`sheet.jog`) y pestañas segmentadas (`sheet.unfold` + `shift_x`)
- Cortes ortogonales sobre cualquier cara doblada (`plane: {origin, x_dir, y_dir}`)
- Pliegues troquelados interiores (`sheet.fold`)
- Inspección de espesores (`inspect.thickness`), verificación STEP (`file.verify_export`), exportación `.sc`, `.step`, `.stl`, `_flat.dxf`, renders ortogonales y collage 2x2
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

from PIL import Image, ImageDraw
from pydantic import BaseModel, Field

from .solidcraft_catalog import SOLIDCRAFT_CLI_PATH
from .solidcraft_mcp_client import SolidCraftCancelledError, SolidCraftMcpClient, SolidCraftMcpError


# ---------------------------------------------------------------------------
# Esquema Composable Universal (sin plantillas fijas)
# ---------------------------------------------------------------------------
class BaseCornerFillet(BaseModel):
    near_xy: List[float] = Field(..., description="Coordenada [x, y] aproximada de la esquina a redondear")
    radius_mm: float


class Cutout2D(BaseModel):
    kind: Literal["circle", "slot", "polygon", "rect"] = "circle"
    center_xy: List[float]
    diameter_mm: Optional[float] = None
    p0_xy: Optional[List[float]] = None
    p1_xy: Optional[List[float]] = None
    slot_width_mm: Optional[float] = None
    across_flats_mm: Optional[float] = None
    radius_mm: Optional[float] = None
    sides: int = 6
    width_mm: Optional[float] = None
    height_mm: Optional[float] = None


class EdgeFeaturePoint(BaseModel):
    near_xyz: List[float] = Field(..., description="Coordenada 3D [x, y, z] aproximada de la arista a biselar o redondear")
    value_mm: float = Field(..., description="Radio de redondeo o distancia principal de chaflán")
    distance2_mm: Optional[float] = Field(default=None, description="Segunda distancia para chaflán asimétrico o fillet two_distance (SolidCraft 0.55.0)")
    angle_deg: Optional[float] = Field(default=None, description="Ángulo opcional del chaflán desde la primera cara (grados)")
    flip: bool = Field(default=False, description="Invierte la cara primaria en chaflán/fillet asimétrico")


class WallCutout3D(BaseModel):
    kind: Literal["circle", "slot", "rect", "polygon"] = "circle"
    center_xyz: List[float] = Field(..., description="Centro 3D aproximado sobre la pared o cara")
    slot_dir_xyz: Optional[List[float]] = Field(default=None, description="Vector dirección del eje horizontal del coliso o rectángulo, ej. [1,0,0]")
    diameter_mm: Optional[float] = None
    slot_length_cc_mm: Optional[float] = Field(default=None, description="Distancia entre centros de los arcos extremos del coliso")
    slot_width_mm: Optional[float] = None
    width_mm: Optional[float] = None
    height_mm: Optional[float] = None
    across_flats_mm: Optional[float] = None
    sides: int = 6


class ComposableTabInterval(BaseModel):
    start_mm: float
    end_mm: float
    along_axis: Literal["x", "y"] = "y"
    hole_diameter_mm: Optional[float] = None
    hole_pos_mm: Optional[float] = None


class ComposableFlangeSpec(BaseModel):
    name: str
    edge_hints_xyz: List[List[float]] = Field(..., description="Uno o más puntos medios [x,y,z] aproximados de las aristas donde nace el pliegue")
    direction_goal: Literal["up", "down", "outward", "inward"] = "up"
    height_mm: float = 20.0
    angle_deg: float = 90.0
    height_from: Literal["outer", "inner", "tangent"] = "outer"
    position: Literal["inside", "outside", "middle", "material_outside", "tangent"] = "inside"
    offset_mm: Optional[float] = None
    is_hem: bool = False
    hem_length_mm: float = 3.0
    hem_gap_mm: float = 1.0
    start_setback_mm: Optional[float] = None
    end_setback_mm: Optional[float] = None
    start_extension_mm: Optional[float] = None
    end_extension_mm: Optional[float] = None
    corner_chamfers: List[EdgeFeaturePoint] = Field(default_factory=list)
    corner_fillets: List[EdgeFeaturePoint] = Field(default_factory=list)
    wall_cutouts: List[WallCutout3D] = Field(default_factory=list)
    tabs: List[ComposableTabInterval] = Field(default_factory=list)


class ComposableJogSpec(BaseModel):
    """Escalón / doblez en Z (`sheet.jog`, nuevo en SolidCraft 0.57.0)."""
    name: str = "jog"
    line_points_xyz: List[List[float]] = Field(..., description="Dos puntos 3D [[x0,y0,z],[x1,y1,z]] de la línea de jog sobre una cara plana")
    offset_mm: float = Field(..., description="Altura del escalón")
    measure: Literal["outside", "inside", "faces"] = "outside"
    angle_deg: float = 90.0
    position: Literal["start", "middle", "end"] = "start"
    fixed_point_xyz: Optional[List[float]] = Field(default=None, description="Punto [x,y,z] del lado fijo")
    direction_goal: Literal["up", "down"] = "up"


class InteriorFoldTabSpec(BaseModel):
    """Pestaña interna troquelada desde un corte en U en la placa base y doblada vía `sheet.fold`."""
    name: str = "interior_tab"
    slit_cutout_points_xy: List[List[float]] = Field(default_factory=list, description="Polígono cerrado del canal en U que libera los 3 lados de la lengüeta")
    fold_line_points_xyz: List[List[float]] = Field(..., description="Dos puntos 3D [[x0,y0,z],[x1,y1,z]] de la línea de doblez (debe respetar margen de pliegue >= R+T respecto a esquinas del corte)")
    fixed_point_xyz: List[float] = Field(..., description="Punto [x,y,z] en la zona de la placa que permanece fija")
    direction_goal: Literal["up", "down"] = "up"
    angle_deg: float = 90.0
    corner_fillets: List[EdgeFeaturePoint] = Field(default_factory=list)
    wall_cutouts: List[WallCutout3D] = Field(default_factory=list)


class SemanticCadSpec(BaseModel):
    part_name: str = "Pieza CAD"
    material_name: str = "Acero"
    familia_pieza: Literal[
        "chapa_metalica",
        "perfil_estructural",
        "tuberia_conducto",
        "plastico_moldeado",
        "madera_carpinteria",
        "solido_mecanizado",
    ] = "chapa_metalica"
    que_estoy_viendo: str = ""
    mode: Literal["sheet_metal_composable", "solid_freeform"] = "sheet_metal_composable"
    thickness_mm: float = 2.0
    bend_radius_mm: float = 1.0
    k_factor: float = 0.4
    relief_shape: Literal["rectangular", "round", "obround", "tear"] = "rectangular"
    relief_width_mm: Optional[float] = None
    relief_depth_mm: Optional[float] = None
    base_polygon_xy: List[List[float]] = Field(
        default_factory=list,
        description="Polígono 2D cerrado arbitrario en XY de la cara base (sin repetir el primer punto al final).",
    )
    base_corner_fillets: List[BaseCornerFillet] = Field(default_factory=list)
    base_cutouts: List[Cutout2D] = Field(default_factory=list)
    flanges: List[ComposableFlangeSpec] = Field(default_factory=list)
    interior_folds: List[InteriorFoldTabSpec] = Field(default_factory=list)
    jogs: List[ComposableJogSpec] = Field(default_factory=list)
    freeform_commands: List[Dict[str, Any]] = Field(default_factory=list)
    notes: List[str] = Field(default_factory=list)


@dataclass
class SemanticCompileResult:
    success: bool
    commands: List[Dict[str, Any]]
    medidas: Dict[str, Any]
    flat_pattern_info: Optional[Dict[str, Any]]
    size_mm: Optional[List[float]]
    faces: int
    sheet_metal: bool
    sc_path: Optional[str]
    step_path: Optional[str]
    stl_path: Optional[str]
    flat_dxf_path: Optional[str]
    screenshots: Dict[str, str]
    collage_path: Optional[str]
    failed: Optional[Any] = None
    warnings: List[str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.warnings is None:
            self.warnings = []


def make_render_collage(views: Dict[str, Path], out_path: Path) -> Path:
    """Genera un collage 2x2 con ISOMETRICA, ALZADO (FRONT), PLANTA (TOP) y LATERAL (RIGHT)."""
    labels = [("isometric", "ISOMETRICA"), ("front", "ALZADO (FRONT)"), ("top", "PLANTA (TOP)"), ("right", "LATERAL (RIGHT)")]
    cell_w, cell_h = 640, 480
    canvas = Image.new("RGB", (cell_w * 2, cell_h * 2), (240, 244, 248))
    draw = ImageDraw.Draw(canvas)
    for idx, (k, lbl) in enumerate(labels):
        p = views.get(k)
        if p and p.exists():
            with Image.open(p) as im:
                im = im.convert("RGB")
                im.thumbnail((cell_w - 8, cell_h - 28), Image.Resampling.LANCZOS)
                x0 = (idx % 2) * cell_w + (cell_w - im.width) // 2
                y0 = (idx // 2) * cell_h + 24 + (cell_h - 28 - im.height) // 2
                canvas.paste(im, (x0, y0))
        draw.text(((idx % 2) * cell_w + 10, (idx // 2) * cell_h + 4), lbl, fill=(20, 30, 50))
    canvas.save(out_path, format="PNG", optimize=True)
    return out_path


def _normalize_commands(cmds: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for c in cmds or []:
        if not isinstance(c, dict):
            continue
        item = dict(c)
        if "parameters" in item and "params" not in item:
            item["params"] = item.pop("parameters")
        if "params" not in item or item["params"] is None:
            item["params"] = {}
        out.append(item)
    return out


def _bbox_size(bbox: Optional[Dict[str, Any]]) -> Optional[List[float]]:
    if not bbox or "min" not in bbox or "max" not in bbox:
        return None
    return [round(float(bbox["max"][i]) - float(bbox["min"][i]), 3) for i in range(3)]


def _dist3(a: List[float], b: List[float]) -> float:
    return math.sqrt(sum((float(a[i]) - float(b[i])) ** 2 for i in range(3)))


def _dist2(a: List[float], b: List[float]) -> float:
    return math.sqrt((float(a[0]) - float(b[0])) ** 2 + (float(a[1]) - float(b[1])) ** 2)


def _norm3(v: List[float]) -> List[float]:
    L = math.sqrt(sum(float(x) ** 2 for x in v))
    if L < 1e-9:
        return [1.0, 0.0, 0.0]
    return [float(x) / L for x in v]


def _cross(a: List[float], b: List[float]) -> List[float]:
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]


def _clean_closed_poly(raw_pts: List[List[float]]) -> List[List[float]]:
    pts = [[float(p[0]), float(p[1])] for p in raw_pts if isinstance(p, (list, tuple)) and len(p) >= 2]
    if len(pts) > 2 and _dist2(pts[0], pts[-1]) < 1e-4:
        pts = pts[:-1]
    return pts


def _check_cancel(cancel_check: Optional[Callable[[], bool]]) -> None:
    if cancel_check is not None and cancel_check():
        raise SolidCraftCancelledError("Acción cancelada por el usuario.")


def _undo_or_rebuild(mcp: SolidCraftMcpClient, cmds: List[Dict[str, Any]]) -> None:
    """Revierte la última operación en el B-Rep activo o reconstruye `cmds` si `undo` falla."""
    try:
        u = mcp.undo()
        if isinstance(u, dict) and u.get("undone"):
            return
    except SolidCraftCancelledError:
        raise
    except Exception:
        pass
    mcp.new_design()
    if cmds:
        mcp.batch(cmds, rollback=False, verbose=False)


def _try_incremental_batch(
    mcp: SolidCraftMcpClient,
    cmds: List[Dict[str, Any]],
    cand_cmds: List[Dict[str, Any]],
) -> Tuple[bool, Dict[str, Any]]:
    """Ejecuta `cand_cmds` incrementalmente sobre el B-Rep vivo usando `rollback=True`."""
    try:
        res = mcp.batch(cand_cmds, rollback=True, verbose=False)
    except SolidCraftCancelledError:
        raise
    except SolidCraftMcpError as exc:
        mcp.new_design()
        if cmds:
            mcp.batch(cmds, rollback=False, verbose=False)
        return False, {"ok": False, "failed": str(exc)}
    if res.get("ok"):
        return True, res
    if not res.get("rolled_back"):
        mcp.new_design()
        if cmds:
            mcp.batch(cmds, rollback=False, verbose=False)
    return False, res


def _pick_best_incremental_single(
    mcp: SolidCraftMcpClient,
    cmds: List[Dict[str, Any]],
    candidates: List[Dict[str, Any]],
    score_fn: Callable[[Optional[Dict[str, Any]]], float],
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Optional[Dict[str, Any]]:
    """Evalúa candidatos de 1 comando incrementalmente con `undo` y deja aplicado el ganador."""
    best_cand: Optional[Dict[str, Any]] = None
    best_score = -1e12
    currently_applied: Optional[Dict[str, Any]] = None

    for cand in candidates:
        _check_cancel(cancel_check)
        if currently_applied is not None:
            _undo_or_rebuild(mcp, cmds)
            currently_applied = None
        ok, _ = _try_incremental_batch(mcp, cmds, [cand])
        if not ok:
            continue
        currently_applied = cand
        b_new = (mcp.measure().get("bodies") or [{}])[0].get("bbox")
        sc = score_fn(b_new) if b_new else -1e11
        if best_cand is None or sc > best_score:
            best_score = sc
            best_cand = cand

    if best_cand is None:
        if currently_applied is not None:
            _undo_or_rebuild(mcp, cmds)
        return None
    if currently_applied is not best_cand:
        _undo_or_rebuild(mcp, cmds)
        ok_best, _ = _try_incremental_batch(mcp, cmds, [best_cand])
        if not ok_best:
            return None
    return best_cand


def _base_edge_has_non_orthogonal_corner(
    pts: List[List[float]],
    edge_mid: List[float],
    T: float,
) -> bool:
    """Detecta si una arista de la placa base colinda con un quiebre no ortogonal (<83° o >97°)."""
    if len(pts) < 3 or len(edge_mid) < 3 or float(edge_mid[2]) > T + 0.6:
        return False
    n = len(pts)
    best_i = -1
    best_d = 1e9
    for i in range(n):
        p0, p1 = pts[i], pts[(i + 1) % n]
        mid_xy = [(p0[0] + p1[0]) / 2.0, (p0[1] + p1[1]) / 2.0]
        d = _dist2(mid_xy, edge_mid[:2])
        if d < best_d:
            best_d = d
            best_i = i
    if best_i < 0 or best_d > max(6.0, T * 5.0):
        return False

    def _u2(a: List[float], b: List[float]) -> Optional[Tuple[float, float]]:
        dx, dy = float(b[0]) - float(a[0]), float(b[1]) - float(a[1])
        ln = math.hypot(dx, dy)
        return (dx / ln, dy / ln) if ln > 1e-6 else None

    u_cur = _u2(pts[best_i], pts[(best_i + 1) % n])
    u_prev = _u2(pts[(best_i - 1) % n], pts[best_i])
    u_next = _u2(pts[(best_i + 1) % n], pts[(best_i + 2) % n])
    if not u_cur:
        return False
    for u_adj in (u_prev, u_next):
        if not u_adj:
            continue
        dot = abs(u_cur[0] * u_adj[0] + u_cur[1] * u_adj[1])
        # Ni ortogonal (dot ~ 0) ni colineal (dot ~ 1) -> transición oblicua
        if 0.12 < dot < 0.985:
            return True
    return False


def _nearest_edge_mid(
    mcp: SolidCraftMcpClient,
    hint_xyz: List[float],
    min_len: float = 1.5,
    topo: Optional[Dict[str, Any]] = None,
) -> List[float]:
    if topo is None:
        topo = mcp.body_topology("Body1")
    edges = topo.get("edges") or topo.get("edges_sample") or []
    cands = [e for e in edges if e.get("mid") and float(e.get("length") or 0.0) >= min_len]
    if not cands:
        cands = [e for e in edges if e.get("mid")]
    if not cands:
        return hint_xyz
    best = min(cands, key=lambda e: _dist3(e["mid"], hint_xyz))
    return [round(float(x), 4) for x in best["mid"]]


def _add_cutout_sketch_item(cmds: List[Dict[str, Any]], c: Cutout2D | WallCutout3D, is_2d_base: bool) -> None:
    if is_2d_base:
        cx, cy = float(c.center_xy[0]), float(c.center_xy[1])
    else:
        cx, cy = 0.0, 0.0  # El plano ya se centra en center_xyz
    if c.kind == "circle" and c.diameter_mm:
        cmds.append({"command": "sketch.circle.center", "params": {"center": [cx, cy], "diameter": float(c.diameter_mm)}})
    elif c.kind == "polygon":
        r = float(getattr(c, "radius_mm", None) or 0.0)
        if r <= 0 and c.across_flats_mm:
            r = (float(c.across_flats_mm) / 2.0) / math.cos(math.pi / max(3, int(c.sides or 6)))
        if r > 0:
            cmds.append({"command": "sketch.polygon.circumscribed", "params": {"center": [cx, cy], "radius": round(r, 4), "sides": int(c.sides or 6)}})
    elif c.kind == "slot":
        if is_2d_base and getattr(c, "p0_xy", None) and getattr(c, "p1_xy", None) and c.slot_width_mm:
            cmds.append({"command": "sketch.slot.center_to_center", "params": {"p0": c.p0_xy, "p1": c.p1_xy, "width": float(c.slot_width_mm)}})
        else:
            cc = float(getattr(c, "slot_length_cc_mm", None) or 8.0)
            sw = float(c.slot_width_mm or 4.0)
            cmds.append({"command": "sketch.slot.center_to_center", "params": {"p0": [-cc / 2.0, 0.0], "p1": [cc / 2.0, 0.0], "width": sw}})
    elif c.kind == "rect" and c.width_mm and c.height_mm:
        hw, hh = float(c.width_mm) / 2.0, float(c.height_mm) / 2.0
        cmds.append({"command": "sketch.rectangle.two_point", "params": {"p0": [cx - hw, cy - hh], "p1": [cx + hw, cy + hh]}})


def _apply_corner_features(
    mcp: SolidCraftMcpClient,
    cmds: List[Dict[str, Any]],
    chamfers: List[EdgeFeaturePoint],
    fillets: List[EdgeFeaturePoint],
    label: str,
    warnings: List[str],
    cancel_check: Optional[Callable[[], bool]] = None,
) -> None:
    if not chamfers and not fillets:
        return

    topo = mcp.body_topology("Body1")
    chamfer_applied = False
    for ch in chamfers:
        _check_cancel(cancel_check)
        e_pt = _nearest_edge_mid(mcp, ch.near_xyz, min_len=0.4, topo=topo)
        d_req = float(ch.value_mm)
        tried_dists = [d_req]
        if d_req > 1.5:
            tried_dists.extend([round(max(0.5, d_req - 1.2), 3), round(max(0.5, d_req * 0.7), 3)])
        chosen_cc = None
        last_fail = None
        for d_try in tried_dists:
            _check_cancel(cancel_check)
            ch_params: Dict[str, Any] = {"edges": [e_pt], "distance": d_try, "tangent_chain": False}
            if ch.distance2_mm is not None and float(ch.distance2_mm) > 0:
                scale = (d_try / d_req) if d_req > 0 else 1.0
                ch_params["distance2"] = round(max(0.2, float(ch.distance2_mm) * scale), 3)
            elif ch.angle_deg is not None and 1.0 < float(ch.angle_deg) < 89.0:
                ch_params["angle"] = float(ch.angle_deg)
            if ch.flip:
                ch_params["flip"] = True
            cc = {"command": "solid.chamfer", "params": ch_params}
            ok, rc = _try_incremental_batch(mcp, cmds, [cc])
            if ok:
                chosen_cc = cc
                chamfer_applied = True
                break
            last_fail = rc.get("failed")
        if chosen_cc:
            cmds.append(chosen_cc)
            topo = mcp.body_topology("Body1")
        else:
            warnings.append(f"chamfer on {label} near {ch.near_xyz} falló: {last_fail}")

    if fillets and chamfer_applied:
        topo = mcp.body_topology("Body1")
    for cf in fillets:
        _check_cancel(cancel_check)
        e_pt = _nearest_edge_mid(mcp, cf.near_xyz, min_len=0.4, topo=topo)
        if cf.distance2_mm is not None and float(cf.distance2_mm) > 0:
            fillet_cands = [
                {
                    "command": "solid.fillet",
                    "params": {
                        "edges": [e_pt],
                        "type": "two_distance",
                        "distance": float(cf.value_mm),
                        "distance2": float(cf.distance2_mm),
                        "flip": bool(cf.flip),
                        "tangent_chain": False,
                    },
                }
            ]
        else:
            fillet_cands = [
                {
                    "command": "solid.fillet",
                    "params": {"edges": [e_pt], "radius": float(cf.value_mm), "tangent_chain": False},
                },
                {
                    "command": "solid.fillet",
                    "params": {"edges": [e_pt], "radius": float(cf.value_mm), "fit": "reduce", "tangent_chain": False},
                },
            ]
        chosen_fc = None
        last_f_fail = None
        for fc in fillet_cands:
            _check_cancel(cancel_check)
            ok, rf = _try_incremental_batch(mcp, cmds, [fc])
            if ok:
                chosen_fc = fc
                break
            last_f_fail = rf.get("failed")
        if chosen_fc:
            cmds.append(chosen_fc)
            topo = mcp.body_topology("Body1")
        else:
            warnings.append(f"fillet on {label} near {cf.near_xyz} falló: {last_f_fail}")


def _select_target_planar_face(
    faces: List[Dict[str, Any]],
    wc: WallCutout3D,
) -> Dict[str, Any]:
    """Elige la cara plana real de chapa (por distancia punto-plano, orientación de ranura, área y centroide),
    evitando que cantos delgados de espesor `T` roben cortes cercanos a bordes."""
    sd = _norm3(wc.slot_dir_xyz) if wc.slot_dir_xyz else None

    def _score(f: Dict[str, Any]) -> float:
        n = _norm3(f["plane_normal"])
        p0 = f.get("point") or f["centroid"]
        d_plane = abs(sum((float(wc.center_xyz[i]) - float(p0[i])) * n[i] for i in range(3)))
        d_cent = _dist3(f["centroid"], wc.center_xyz)
        area = max(0.0, float(f.get("area") or 0.0))
        dir_align = abs(sum(sd[i] * n[i] for i in range(3))) if sd else 0.0
        return d_plane * 50.0 + dir_align * 200.0 + 0.3 * d_cent - 5.0 * math.log1p(area)

    return min(faces, key=_score)


def _apply_wall_cutouts(
    mcp: SolidCraftMcpClient,
    cmds: List[Dict[str, Any]],
    cutouts: List[WallCutout3D],
    tag: str,
    T: float,
    warnings: List[str],
    cancel_check: Optional[Callable[[], bool]] = None,
) -> None:
    if not cutouts:
        return
    topo_w = mcp.body_topology("Body1")
    faces = [
        f for f in (topo_w.get("faces") or topo_w.get("faces_sample") or [])
        if f.get("surface_type") == "plane" and f.get("centroid") and f.get("plane_normal")
    ]
    for widx, wc in enumerate(cutouts):
        _check_cancel(cancel_check)
        if not faces:
            warnings.append(f"wall_cutout {tag} sin caras planas")
            continue
        bf = _select_target_planar_face(faces, wc)
        n = _norm3(bf["plane_normal"])
        p0 = bf.get("point") or bf["centroid"]
        d_signed = sum((float(wc.center_xyz[i]) - float(p0[i])) * n[i] for i in range(3))
        origin = [round(float(wc.center_xyz[i]) - d_signed * n[i], 4) for i in range(3)]

        x_dir: Optional[List[float]] = None
        if wc.slot_dir_xyz:
            sd = _norm3(wc.slot_dir_xyz)
            dot_sn = sum(sd[i] * n[i] for i in range(3))
            proj = [sd[i] - dot_sn * n[i] for i in range(3)]
            if math.sqrt(sum(v * v for v in proj)) > 1e-3:
                x_dir = _norm3(proj)
        if x_dir is None:
            if abs(n[2]) < 0.85:
                x_dir = _norm3(_cross([0.0, 0.0, 1.0], n))
            else:
                x_dir = [1.0, 0.0, 0.0]
        y_dir = _norm3(_cross(n, x_dir))
        sk_name = f"WallCut_{tag}_{widx}"
        cut_ops = [
            {"command": "sketch.create", "params": {"plane": {"origin": origin, "x_dir": x_dir, "y_dir": y_dir}, "name": sk_name}},
        ]
        _add_cutout_sketch_item(cut_ops, wc, is_2d_base=False)
        cut_ops.extend([
            {"command": "sketch.finish", "params": {}},
            {"command": "solid.extrude", "params": {"sketch": sk_name, "profiles": "all", "distance": max(12.0, T * 8.0), "direction": "symmetric", "operation": "cut"}},
        ])
        ok, rk = _try_incremental_batch(mcp, cmds, cut_ops)
        if ok:
            cmds.extend(cut_ops)
            if widx + 1 < len(cutouts):
                topo_w = mcp.body_topology("Body1")
                faces = [
                    f for f in (topo_w.get("faces") or topo_w.get("faces_sample") or [])
                    if f.get("surface_type") == "plane" and f.get("centroid") and f.get("plane_normal")
                ]
        else:
            warnings.append(f"wall_cutout {sk_name} falló: {rk.get('failed')}")


def _apply_flange_tabs(
    mcp: SolidCraftMcpClient,
    cmds: List[Dict[str, Any]],
    flg: ComposableFlangeSpec,
    fidx: int,
    T: float,
    warnings: List[str],
    cancel_check: Optional[Callable[[], bool]] = None,
) -> None:
    if not flg.tabs:
        return
    _check_cancel(cancel_check)
    b_cur = (mcp.measure().get("bodies") or [{}])[0].get("bbox")
    topo_tab = mcp.body_topology("Body1")
    horiz_faces = [
        f for f in (topo_tab.get("faces") or topo_tab.get("faces_sample") or [])
        if f.get("surface_type") == "plane" and f.get("plane_normal") and abs(float(f["plane_normal"][2])) > 0.9 and f.get("point")
    ]
    if horiz_faces:
        best_f = max(horiz_faces, key=lambda f: float(f.get("area") or 0.0))
        fixed_pt = [round(float(x), 4) for x in best_f["point"]]
    elif b_cur:
        fixed_pt = [
            round((b_cur["min"][0] + b_cur["max"][0]) / 2.0, 3),
            round((b_cur["min"][1] + b_cur["max"][1]) / 2.0, 3),
            round(T / 2.0, 3),
        ]
    else:
        fixed_pt = [0.0, 0.0, round(T / 2.0, 3)]
    fp = mcp.execute("sheet.flat_pattern", {})
    mcp.execute("sheet.unfold", {"fixed": fixed_pt})
    ub = (mcp.measure().get("bodies") or [{}])[0].get("bbox")
    _undo_or_rebuild(mcp, cmds)
    if not (ub and isinstance(fp, dict) and fp.get("outline") and fp.get("bend_zones")):
        return

    along_x = any(t.along_axis == "x" for t in flg.tabs)
    tabs_s = sorted(flg.tabs, key=lambda t: float(t.start_mm))
    u_min_x, u_max_x = float(ub["min"][0]), float(ub["max"][0])
    u_min_y, u_max_y = float(ub["min"][1]), float(ub["max"][1])
    both_sides = len(flg.edge_hints_xyz) >= 2

    if along_x:
        fp_ys = [pt[1] for loop in fp["outline"] for pt in loop]
        shift_y = u_min_y - min(fp_ys)
        y_bends = [bz for bz in fp["bend_zones"] if len(bz) >= 4 and abs(bz[1] - bz[0]) > abs(bz[3] - bz[2])] or fp["bend_zones"]
        aligned_bends = sorted([[bz[2] + shift_y, bz[3] + shift_y] for bz in y_bends], key=lambda b: b[0])
        bot_b, top_b = aligned_bends[0], aligned_bends[-1]
        mid_y = (u_min_y + u_max_y) / 2.0
        side_bot = both_sides or (flg.edge_hints_xyz and flg.edge_hints_xyz[0][1] < mid_y)
        side_top = both_sides or (flg.edge_hints_xyz and flg.edge_hints_xyz[0][1] >= mid_y)

        gaps: List[Tuple[float, float]] = []
        if tabs_s[0].start_mm > u_min_x + 0.5:
            gaps.append((u_min_x - 1.0, float(tabs_s[0].start_mm)))
        for i in range(len(tabs_s) - 1):
            if tabs_s[i + 1].start_mm > tabs_s[i].end_mm + 0.5:
                gaps.append((float(tabs_s[i].end_mm), float(tabs_s[i + 1].start_mm)))
        if u_max_x > tabs_s[-1].end_mm + 0.5:
            gaps.append((float(tabs_s[-1].end_mm), u_max_x + 1.0))

        by = round((u_min_y + bot_b[0]) / 2.0, 3)
        ty = round((top_b[1] + u_max_y) / 2.0, 3)

        def _mk_unfold_ops(b_edge: float, t_edge: float) -> List[Dict[str, Any]]:
            ops_u: List[Dict[str, Any]] = [
                {"command": "sheet.unfold", "params": {"fixed": fixed_pt}},
                {"command": "sketch.create", "params": {"plane": "XY", "name": f"TabsCut_{fidx}"}},
            ]
            for g0, g1 in gaps:
                if side_bot:
                    ops_u.append({"command": "sketch.rectangle.two_point", "params": {"p0": [g0, round(u_min_y - 2.0, 3)], "p1": [g1, b_edge]}})
                if side_top:
                    ops_u.append({"command": "sketch.rectangle.two_point", "params": {"p0": [g0, t_edge], "p1": [g1, round(u_max_y + 2.0, 3)]}})
            for t_it in tabs_s:
                if t_it.hole_diameter_mm:
                    hp = float(t_it.hole_pos_mm if t_it.hole_pos_mm is not None else (t_it.start_mm + t_it.end_mm) / 2.0)
                    if side_bot:
                        ops_u.append({"command": "sketch.circle.center", "params": {"center": [hp, by], "diameter": float(t_it.hole_diameter_mm)}})
                    if side_top:
                        ops_u.append({"command": "sketch.circle.center", "params": {"center": [hp, ty], "diameter": float(t_it.hole_diameter_mm)}})
            ops_u.extend([
                {"command": "sketch.finish", "params": {}},
                {"command": "solid.extrude", "params": {"sketch": f"TabsCut_{fidx}", "profiles": "all", "through_all": True, "direction": "symmetric", "operation": "cut"}},
                {"command": "sheet.refold", "params": {}},
            ])
            return ops_u

        prim = _mk_unfold_ops(round(bot_b[1] - 0.05, 3), round(top_b[0] + 0.05, 3))
        ok_p, _ = _try_incremental_batch(mcp, cmds, prim)
        if ok_p:
            cmds.extend(prim)
            return
        fb = _mk_unfold_ops(round(bot_b[0] - 0.15, 3), round(top_b[1] + 0.15, 3))
        ok_fb, rfb = _try_incremental_batch(mcp, cmds, fb)
        if ok_fb:
            cmds.extend(fb)
        else:
            warnings.append(f"tabs unfold {flg.name} falló: {rfb.get('failed')}")
        return

    fp_xs = [pt[0] for loop in fp["outline"] for pt in loop]
    shift_x = u_min_x - min(fp_xs)
    x_bends = [bz for bz in fp["bend_zones"] if len(bz) < 4 or abs(bz[3] - bz[2]) >= abs(bz[1] - bz[0])] or fp["bend_zones"]
    aligned_bends = sorted([[bz[0] + shift_x, bz[1] + shift_x] for bz in x_bends], key=lambda b: b[0])
    left_b, right_b = aligned_bends[0], aligned_bends[-1]

    mid_x = (u_min_x + u_max_x) / 2.0
    side_left = both_sides or (flg.edge_hints_xyz and flg.edge_hints_xyz[0][0] < mid_x)
    side_right = both_sides or (flg.edge_hints_xyz and flg.edge_hints_xyz[0][0] >= mid_x)

    gaps = []
    if tabs_s[0].start_mm > u_min_y + 0.5:
        gaps.append((u_min_y - 1.0, float(tabs_s[0].start_mm)))
    for i in range(len(tabs_s) - 1):
        if tabs_s[i + 1].start_mm > tabs_s[i].end_mm + 0.5:
            gaps.append((float(tabs_s[i].end_mm), float(tabs_s[i + 1].start_mm)))
    if u_max_y > tabs_s[-1].end_mm + 0.5:
        gaps.append((float(tabs_s[-1].end_mm), u_max_y + 1.0))

    lx = round((u_min_x + left_b[0]) / 2.0, 3)
    rx = round((right_b[1] + u_max_x) / 2.0, 3)

    def _mk_unfold_ops_y(l_edge: float, r_edge: float) -> List[Dict[str, Any]]:
        ops_u: List[Dict[str, Any]] = [
            {"command": "sheet.unfold", "params": {"fixed": fixed_pt}},
            {"command": "sketch.create", "params": {"plane": "XY", "name": f"TabsCut_{fidx}"}},
        ]
        for g0, g1 in gaps:
            if side_left:
                ops_u.append({"command": "sketch.rectangle.two_point", "params": {"p0": [round(u_min_x - 2.0, 3), g0], "p1": [l_edge, g1]}})
            if side_right:
                ops_u.append({"command": "sketch.rectangle.two_point", "params": {"p0": [r_edge, g0], "p1": [round(u_max_x + 2.0, 3), g1]}})
        for t_it in tabs_s:
            if t_it.hole_diameter_mm:
                hp = float(t_it.hole_pos_mm if t_it.hole_pos_mm is not None else (t_it.start_mm + t_it.end_mm) / 2.0)
                if side_left:
                    ops_u.append({"command": "sketch.circle.center", "params": {"center": [lx, hp], "diameter": float(t_it.hole_diameter_mm)}})
                if side_right:
                    ops_u.append({"command": "sketch.circle.center", "params": {"center": [rx, hp], "diameter": float(t_it.hole_diameter_mm)}})
        ops_u.extend([
            {"command": "sketch.finish", "params": {}},
            {"command": "solid.extrude", "params": {"sketch": f"TabsCut_{fidx}", "profiles": "all", "through_all": True, "direction": "symmetric", "operation": "cut"}},
            {"command": "sheet.refold", "params": {}},
        ])
        return ops_u

    prim = _mk_unfold_ops_y(round(left_b[1] - 0.05, 3), round(right_b[0] + 0.05, 3))
    ok_p, _ = _try_incremental_batch(mcp, cmds, prim)
    if ok_p:
        cmds.extend(prim)
        return
    fb = _mk_unfold_ops_y(round(left_b[0] - 0.15, 3), round(right_b[1] + 0.15, 3))
    ok_fb, rfb = _try_incremental_batch(mcp, cmds, fb)
    if ok_fb:
        cmds.extend(fb)
    else:
        warnings.append(f"tabs unfold {flg.name} falló: {rfb.get('failed')}")


def _build_composable_sheet_commands(
    mcp: SolidCraftMcpClient,
    spec: SemanticCadSpec,
    rule_cmd: Dict[str, Any],
    warnings: List[str],
    cancel_check: Optional[Callable[[], bool]] = None,
) -> List[Dict[str, Any]]:
    _check_cancel(cancel_check)
    T = max(0.2, float(spec.thickness_mm or 1.0))
    R = max(0.2, float(spec.bend_radius_mm or T))
    pts = _clean_closed_poly(spec.base_polygon_xy)
    if len(pts) < 3:
        raise ValueError("SemanticCadSpec requiere >= 3 vértices en base_polygon_xy o mode='solid_freeform' con freeform_commands.")

    cmds: List[Dict[str, Any]] = [
        rule_cmd,
        {"command": "sketch.create", "params": {"plane": "XY", "name": "BasePoly"}},
        {"command": "sketch.line", "params": {"points": pts, "closed": True}},
    ]
    for bc in spec.base_cutouts:
        _add_cutout_sketch_item(cmds, bc, is_2d_base=True)
    for ifold in spec.interior_folds:
        slit_pts = _clean_closed_poly(ifold.slit_cutout_points_xy)
        if len(slit_pts) >= 3:
            cmds.append({"command": "sketch.line", "params": {"points": slit_pts, "closed": True}})

    cmds.extend([
        {"command": "sketch.finish", "params": {}},
        {"command": "sheet.flange", "params": {"type": "base", "sketch": "BasePoly", "rule": "Rule1"}},
    ])

    mcp.new_design()
    r_base = mcp.batch(cmds, rollback=False, verbose=False)
    if not r_base.get("ok"):
        warnings.append(f"base flange/cutouts warning: {r_base.get('failed')}")

    # Fillets verticales de base
    if spec.base_corner_fillets:
        topo0 = mcp.body_topology("Body1")
        v_edges = [
            e for e in (topo0.get("edges") or topo0.get("edges_sample") or [])
            if e.get("mid") and abs(float(e["mid"][2]) - T / 2.0) < max(0.3, T * 0.45) and float(e.get("length") or 0) <= T * 1.6
        ]
        for cf in spec.base_corner_fillets:
            _check_cancel(cancel_check)
            edge_pt = min(v_edges, key=lambda e: _dist2(e["mid"], cf.near_xy))["mid"] if v_edges else [float(cf.near_xy[0]), float(cf.near_xy[1]), T / 2.0]
            chosen_bf = None
            last_bf_fail = None
            for f_params in (
                {"edges": [edge_pt], "radius": float(cf.radius_mm), "tangent_chain": False},
                {"edges": [edge_pt], "radius": float(cf.radius_mm), "fit": "reduce", "tangent_chain": False},
            ):
                fc = {"command": "solid.fillet", "params": f_params}
                ok, rf = _try_incremental_batch(mcp, cmds, [fc])
                if ok:
                    chosen_bf = fc
                    break
                last_bf_fail = rf.get("failed")
            if chosen_bf:
                cmds.append(chosen_bf)
            else:
                warnings.append(f"base fillet near {cf.near_xy} falló: {last_bf_fail}")

    # Pliegues troquelados internos (sheet.fold)
    for ifidx, ifold in enumerate(spec.interior_folds):
        _check_cancel(cancel_check)
        b_prev = (mcp.measure().get("bodies") or [{}])[0].get("bbox")
        fold_cands = [
            {
                "command": "sheet.fold",
                "params": {
                    "points": ifold.fold_line_points_xyz,
                    "angle": float(ifold.angle_deg or 90.0),
                    "radius": float(R),
                    "fixed": ifold.fixed_point_xyz,
                    "flip": fl_bool,
                },
            }
            for fl_bool in (False, True)
        ]

        def _score_fold(b_new: Optional[Dict[str, Any]], _dir=ifold.direction_goal, _bprev=b_prev) -> float:
            if not b_new:
                return -1e11
            if _dir == "up":
                return float(b_new["max"][2]) + (100.0 if float(b_new["min"][2]) >= -0.2 else 0.0)
            pmax = float(_bprev["max"][2]) if _bprev else T
            return -float(b_new["min"][2]) + (100.0 if float(b_new["max"][2]) <= pmax + 0.5 else 0.0)

        chosen_if = _pick_best_incremental_single(mcp, cmds, fold_cands, _score_fold, cancel_check=cancel_check)
        if chosen_if:
            cmds.append(chosen_if)
            _apply_corner_features(mcp, cmds, [], ifold.corner_fillets, f"interior_{ifidx}", warnings, cancel_check=cancel_check)
            _apply_wall_cutouts(mcp, cmds, ifold.wall_cutouts, f"interior_{ifidx}", T, warnings, cancel_check=cancel_check)
        else:
            warnings.append(f"interior_fold {ifold.name} falló en ambas orientaciones")

    # Escalones en chapa (sheet.jog, SolidCraft 0.57.0+)
    for jidx, jog in enumerate(getattr(spec, "jogs", []) or []):
        _check_cancel(cancel_check)
        b_prev = (mcp.measure().get("bodies") or [{}])[0].get("bbox")
        jog_cands = []
        for fl_bool in (False, True):
            jp: Dict[str, Any] = {
                "points": jog.line_points_xyz,
                "offset": float(jog.offset_mm),
                "measure": jog.measure,
                "angle": float(jog.angle_deg or 90.0),
                "radius": float(R),
                "position": jog.position,
                "flip": fl_bool,
            }
            if jog.fixed_point_xyz:
                jp["fixed"] = jog.fixed_point_xyz
            jog_cands.append({"command": "sheet.jog", "params": jp})

        def _score_jog(b_new: Optional[Dict[str, Any]], _dir=jog.direction_goal, _bprev=b_prev) -> float:
            if not b_new:
                return -1e11
            if _dir == "up":
                return float(b_new["max"][2]) + (100.0 if float(b_new["min"][2]) >= -0.2 else 0.0)
            pmax = float(_bprev["max"][2]) if _bprev else T
            return -float(b_new["min"][2]) + (100.0 if float(b_new["max"][2]) <= pmax + 0.5 else 0.0)

        chosen_jog = _pick_best_incremental_single(mcp, cmds, jog_cands, _score_jog, cancel_check=cancel_check)
        if chosen_jog:
            cmds.append(chosen_jog)
        else:
            warnings.append(f"sheet.jog {jog.name} falló en ambas orientaciones")

    # Pliegues composables en aristas reales (base, interiores de recortes o encadenados)
    for fidx, flg in enumerate(spec.flanges):
        _check_cancel(cancel_check)
        b_prev = (mcp.measure().get("bodies") or [{}])[0].get("bbox")
        topo_fl = mcp.body_topology("Body1")
        real_edges = [_nearest_edge_mid(mcp, h, min_len=max(1.5, T * 1.1), topo=topo_fl) for h in flg.edge_hints_xyz]

        if flg.is_hem:
            chosen_fl = None
            gap_cands = [max(0.05, float(flg.hem_gap_mm if flg.hem_gap_mm is not None else T))]
            if gap_cands[0] < max(0.2, T * 0.25):
                gap_cands.append(round(max(0.2, T * 0.25), 3))

            def _score_hem(b_new: Optional[Dict[str, Any]], _dir=flg.direction_goal, _bprev=b_prev) -> float:
                if not b_new:
                    return -1e11
                prev_max_z = float(_bprev["max"][2]) if _bprev else T
                if _dir == "up":
                    return float(b_new["max"][2])
                if _dir == "down":
                    return -float(b_new["max"][2]) + (100.0 if float(b_new["max"][2]) <= prev_max_z + 0.2 else 0.0)
                span = (float(b_new["max"][0]) - float(b_new["min"][0])) + (float(b_new["max"][1]) - float(b_new["min"][1]))
                return span if _dir == "outward" else -span

            for gap_val in gap_cands:
                hem_cands = [
                    {
                        "command": "sheet.hem",
                        "params": {"edges": real_edges, "length": float(flg.hem_length_mm), "gap": gap_val, "flip": fl_bool},
                    }
                    for fl_bool in (False, True)
                ]
                chosen_fl = _pick_best_incremental_single(mcp, cmds, hem_cands, _score_hem, cancel_check=cancel_check)
                if chosen_fl:
                    break
            if chosen_fl:
                cmds.append(chosen_fl)
            else:
                warnings.append(f"hem {flg.name} falló")
            continue

        flange_base_params: Dict[str, Any] = {
            "type": "edge",
            "edges": real_edges,
            "angle": float(flg.angle_deg or 90.0),
            "height": float(flg.height_mm),
            "height_from": flg.height_from,
            "position": flg.position,
        }
        if flg.offset_mm is not None and float(flg.offset_mm) != 0.0:
            flange_base_params["offset"] = float(flg.offset_mm)
        if flg.start_setback_mm is not None and float(flg.start_setback_mm) > 0:
            flange_base_params["start_setback"] = float(flg.start_setback_mm)
        if flg.end_setback_mm is not None and float(flg.end_setback_mm) > 0:
            flange_base_params["end_setback"] = float(flg.end_setback_mm)
        if flg.start_extension_mm is not None and float(flg.start_extension_mm) > 0:
            flange_base_params["start_extension"] = float(flg.start_extension_mm)
        if flg.end_extension_mm is not None and float(flg.end_extension_mm) > 0:
            flange_base_params["end_extension"] = float(flg.end_extension_mm)

        flange_cands = [
            {
                "command": "sheet.flange",
                "params": {**flange_base_params, "flip": fl_bool},
            }
            for fl_bool in (False, True)
        ]

        def _score_flange(b_new: Optional[Dict[str, Any]], _dir=flg.direction_goal, _bprev=b_prev) -> float:
            if not b_new:
                return -1e11
            sx = float(b_new["max"][0]) - float(b_new["min"][0])
            sy = float(b_new["max"][1]) - float(b_new["min"][1])
            if _dir == "up":
                return float(b_new["max"][2]) + (100.0 if float(b_new["min"][2]) >= -0.2 else 0.0)
            if _dir == "down":
                prev_max_z = float(_bprev["max"][2]) if _bprev else T
                return -float(b_new["min"][2]) + (100.0 if float(b_new["max"][2]) <= prev_max_z + 0.5 else 0.0)
            if _dir == "outward":
                return sx + sy
            return -(sx + sy)

        chosen_fl = _pick_best_incremental_single(mcp, cmds, flange_cands, _score_flange, cancel_check=cancel_check)
        if chosen_fl:
            # Si una arista base linda con un quiebre oblicuo no ortogonal, SolidCraft puede biselar
            # agresivamente toda la pestaña; probar setback mínimo (0.2 mm) y conservar si preserva volumen.
            needs_oblique_guard = (
                not flg.tabs
                and flg.start_setback_mm is None
                and flg.end_setback_mm is None
                and any(_base_edge_has_non_orthogonal_corner(pts, em, T) for em in real_edges)
            )
            if needs_oblique_guard:
                m0 = (mcp.measure().get("bodies") or [{}])[0]
                vol0 = float(m0.get("volume_mm3") or 0.0)
                sc0 = _score_flange(m0.get("bbox"))
                best_fl = chosen_fl
                best_vol = vol0
                best_sb_applied = False
                for sb_key in ("start_setback", "end_setback"):
                    _undo_or_rebuild(mcp, cmds)
                    sb_cand = {
                        "command": "sheet.flange",
                        "params": {**chosen_fl["params"], sb_key: 0.2},
                    }
                    ok_sb, _ = _try_incremental_batch(mcp, cmds, [sb_cand])
                    if not ok_sb:
                        continue
                    m_sb = (mcp.measure().get("bodies") or [{}])[0]
                    vol_sb = float(m_sb.get("volume_mm3") or 0.0)
                    sc_sb = _score_flange(m_sb.get("bbox"))
                    if sc_sb >= sc0 - 0.5 and vol_sb > best_vol * 1.01:
                        best_fl = sb_cand
                        best_vol = vol_sb
                        best_sb_applied = True
                if best_fl is not chosen_fl or not best_sb_applied:
                    _undo_or_rebuild(mcp, cmds)
                    mcp.batch([best_fl], rollback=False, verbose=False)
                chosen_fl = best_fl
            cmds.append(chosen_fl)
        else:
            warnings.append(f"flange {flg.name} near {flg.edge_hints_xyz} falló en ambas orientaciones")
            continue

        _apply_flange_tabs(mcp, cmds, flg, fidx, T, warnings, cancel_check=cancel_check)
        _apply_corner_features(mcp, cmds, flg.corner_chamfers, flg.corner_fillets, flg.name, warnings, cancel_check=cancel_check)
        _apply_wall_cutouts(mcp, cmds, flg.wall_cutouts, str(fidx), T, warnings, cancel_check=cancel_check)

    cmds.append({"command": "sheet.flat_pattern", "params": {}})
    return cmds


def compile_semantic_to_solidcraft(
    spec: SemanticCadSpec,
    cad_dir: Path,
    job_id: str,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> SemanticCompileResult:
    """Compila `SemanticCadSpec` composable a SolidCraft 0.64.0 y persiste `.sc`, `.step`, `.stl`, `_flat.dxf` y renders."""
    _check_cancel(cancel_check)
    cad_dir.mkdir(parents=True, exist_ok=True)
    T = max(0.2, float(spec.thickness_mm or 1.0))
    R = max(0.2, float(spec.bend_radius_mm or T))
    K = float(spec.k_factor or 0.4)
    rw = float(spec.relief_width_mm or T)
    rd = float(spec.relief_depth_mm or T)
    raw_relief = (spec.relief_shape or "rectangular").lower()
    bend_relief = "obround" if raw_relief in ("round", "obround") else ("tear" if raw_relief == "tear" else "rectangular")
    if bend_relief == "obround" and rd < rw * 0.5:
        rd = round(rw * 0.55, 3)

    rule_params: Dict[str, Any] = {
        "name": "Rule1",
        "thickness": T,
        "bend_radius": R,
        "k_factor": K,
        "bend_relief_shape": bend_relief,
        "relief_width": rw,
        "relief_depth": rd,
        "active": True,
    }
    if raw_relief in ("round", "tear"):
        rule_params["corner_relief_shape"] = raw_relief

    rule_cmd = {
        "command": "sheet.manage_rules",
        "params": rule_params,
    }

    warnings: List[str] = []
    with SolidCraftMcpClient(
        cli_path=SOLIDCRAFT_CLI_PATH,
        allowed_paths=[cad_dir, cad_dir.parent],
        cancel_check=cancel_check,
    ) as mcp:
        if spec.mode == "solid_freeform":
            if not spec.freeform_commands:
                raise ValueError("SemanticCadSpec en mode='solid_freeform' no entregó `freeform_commands`.")
            cmds = _normalize_commands(spec.freeform_commands)
            mcp.new_design()
            res = mcp.batch(cmds, rollback=False, verbose=False)
            medidas = mcp.measure()
            bodies = medidas.get("bodies") or []
        else:
            cmds = _build_composable_sheet_commands(mcp, spec, rule_cmd, warnings, cancel_check=cancel_check)
            medidas = mcp.measure()
            bodies = medidas.get("bodies") or []
            if bodies:
                res = {"ok": True}
            else:
                mcp.new_design()
                res = mcp.batch(cmds, rollback=False, verbose=False)
                medidas = mcp.measure()
                bodies = medidas.get("bodies") or []

        _check_cancel(cancel_check)

        fp_info: Optional[Dict[str, Any]] = None
        is_sheet = any(bool(b.get("sheet_metal")) for b in bodies)
        if is_sheet:
            try:
                fp_raw = mcp.execute("sheet.flat_pattern", {})
                if isinstance(fp_raw, dict):
                    fp_info = fp_raw
            except Exception as exc:
                warnings.append(f"flat_pattern: {exc}")

        sc_path: Optional[str] = None
        step_path: Optional[str] = None
        stl_path: Optional[str] = None
        flat_dxf_path: Optional[str] = None
        screenshots: Dict[str, str] = {}
        collage_path: Optional[str] = None

        if bodies:
            sc_f = cad_dir / f"{job_id}.sc"
            step_f = cad_dir / f"{job_id}.step"
            stl_f = cad_dir / f"{job_id}.stl"
            mcp.save(sc_f, overwrite=True)
            sc_path = str(sc_f)
            try:
                mcp.execute("file.export_step", {"path": str(step_f), "stamp": True})
                step_path = str(step_f)
                try:
                    v_res = mcp.execute("file.verify_export", {"path": str(step_f), "design": str(sc_f)})
                    if isinstance(v_res, dict):
                        medidas["export_verification"] = v_res
                except Exception as exc:
                    warnings.append(f"file.verify_export: {exc}")
            except Exception as exc:
                warnings.append(f"export step: {exc}")
            try:
                mcp.export(stl_f, fmt="stl")
                stl_path = str(stl_f)
            except Exception as exc:
                warnings.append(f"export stl: {exc}")

            if is_sheet:
                dxf_f = cad_dir / f"{job_id}_flat.dxf"
                try:
                    mcp.export_flat_dxf(dxf_f, bend_notes=True)
                    if dxf_f.exists():
                        flat_dxf_path = str(dxf_f)
                except Exception as exc:
                    warnings.append(f"export_flat_dxf: {exc}")

            view_paths: Dict[str, Path] = {}
            for mcp_v, out_k in (("iso", "isometric"), ("front", "front"), ("top", "top"), ("left", "left"), ("right", "right")):
                vp = cad_dir / f"render_{out_k}.png"
                try:
                    mcp.screenshot(vp, view=mcp_v, width=640, height=480)
                    if vp.exists():
                        screenshots[out_k] = str(vp)
                        view_paths[out_k] = vp
                except Exception as exc:
                    warnings.append(f"screenshot {out_k}: {exc}")

            if view_paths:
                col_f = cad_dir / "render_collage_2x2.png"
                make_render_collage(view_paths, col_f)
                collage_path = str(col_f)

            try:
                th_res = mcp.execute("inspect.thickness", {"min": max(0.2, round(T * 0.6, 3))})
                if isinstance(th_res, dict):
                    medidas["thickness_check"] = th_res
                mcp.execute("inspect.thickness", {"clear": True})
            except Exception as exc:
                warnings.append(f"inspect.thickness: {exc}")

    (cad_dir / "solidcraft_script.json").write_text(json.dumps(cmds, indent=2, ensure_ascii=False), encoding="utf-8")

    b0 = bodies[0] if bodies else {}
    size_mm = _bbox_size(b0.get("bbox")) if b0 else None
    if size_mm:
        medidas.setdefault("bounding_box", {
            "x": size_mm[0], "y": size_mm[1], "z": size_mm[2],
            "width": size_mm[0], "length": size_mm[1], "height": size_mm[2],
            "min": b0["bbox"]["min"], "max": b0["bbox"]["max"],
        })
    medidas["sheet_metal"] = is_sheet
    if isinstance(fp_info, dict) and (fp_info.get("flat_size_mm") or fp_info.get("blank_size_mm")):
        medidas["flat_pattern"] = {
            "flat_size_mm": fp_info.get("flat_size_mm"),
            "blank_size_mm": fp_info.get("blank_size_mm"),
            "blank_angle_deg": fp_info.get("blank_angle_deg"),
            "bends_count": len(fp_info.get("bends") or []),
        }

    success = bool(res.get("ok") and bodies)
    return SemanticCompileResult(
        success=success,
        commands=cmds,
        medidas=medidas,
        flat_pattern_info=fp_info,
        size_mm=size_mm,
        faces=int(b0.get("faces") or 0),
        sheet_metal=is_sheet,
        sc_path=sc_path,
        step_path=step_path,
        stl_path=stl_path,
        flat_dxf_path=flat_dxf_path,
        screenshots=screenshots,
        collage_path=collage_path,
        failed=res.get("failed"),
        warnings=warnings,
    )

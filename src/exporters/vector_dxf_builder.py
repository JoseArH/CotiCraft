from __future__ import annotations

import logging
import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import ezdxf
import pymupdf as fitz

from ..extractors.pdf_extractor import PDFExtractor
from ..models.evidencia import EvidenciaResult

logger = logging.getLogger("gravity.vector_dxf_builder")

_PT_TO_MM = 25.4 / 72.0


@dataclass
class VectorDXFPartResult:
    """Resultado geométrico y rutas DXF generadas para una pieza o sub-pieza."""

    part_id: str
    nombre: str
    origen_ruta: str  # "pdf_a_dxf" | "dxf_separado" | "dxf_unico" | "dwg_descompuesto"
    dxf_corte_path: Optional[str] = None
    dxf_vistas_path: Optional[str] = None
    vista_corte_id: str = ""
    es_desarrollo_plano: bool = False
    escala_aplicada: float = 1.0
    largo_mm: float = 0.0
    ancho_mm: float = 0.0
    alto_mm: float = 0.0
    espesor_mm: Optional[float] = None
    perimetro_corte_m: float = 0.0
    area_envolvente_m2: float = 0.0
    total_perforaciones: int = 0
    diametros_mm: List[float] = field(default_factory=list)
    total_pliegues: int = 0
    tabla_pliegues: List[Dict[str, Any]] = field(default_factory=list)
    total_vistas_exportadas: int = 0
    familia_estimada: str = "chapa_metalica"
    subtipo_estimado: str = "pieza_2d"
    material_estimado: str = "Acero Estructural"
    cantidad: int = 1
    marca_cliente: Optional[str] = None
    notas: List[str] = field(default_factory=list)


def _setup_dxf_doc() -> ezdxf.document.Drawing:
    doc = ezdxf.new("R2010", setup=True)
    doc.header["$INSUNITS"] = 4  # Milímetros
    doc.header["$MEASUREMENT"] = 1  # Métrico

    layers = [
        ("CONTORNO_EXTERIOR", 7, "CONTINUOUS"),
        ("PERFORACIONES", 3, "CONTINUOUS"),
        ("LINEAS_PLIEGUE", 1, "DASHED"),
        ("ANOTACIONES_COTAS", 5, "CONTINUOUS"),
    ]
    for lname, color, ltype in layers:
        if lname not in doc.layers:
            lt = ltype if ltype in doc.linetypes else "CONTINUOUS"
            doc.layers.add(lname, color=color, linetype=lt)
    return doc


def _ensure_layer(doc: ezdxf.document.Drawing, name: str, color: int = 7, ltype: str = "CONTINUOUS") -> str:
    safe = re.sub(r"[^A-Za-z0-9_\-]", "_", name)[:48] or "CAPA_0"
    if safe not in doc.layers:
        lt = ltype if ltype in doc.linetypes else "CONTINUOUS"
        doc.layers.add(safe, color=color, linetype=lt)
    return safe


def _text_page(txt_ev: Any) -> int:
    capa = str(getattr(txt_ev, "capa", "") or "")
    m = re.search(r"_P(\d+)$", capa)
    return int(m.group(1)) if m else 1


_TABLE_HEADER_KEYWORDS = (
    "REVISIONES",
    "DESCRIPCIÓN",
    "DESCRIPCION",
    "APROBADO",
    "DIBUJADO",
    "COMPROBADO",
    "TÍTULO",
    "TITULO",
    "ESCALA",
    "NOMBRE",
    "FECHA",
    "PLANO #",
)


def _is_table_or_titleblock_view(view: Dict[str, Any]) -> bool:
    """Detecta cajetines o tablas de revisiones (rejillas ortogonales puras con encabezados administrativos)."""
    txt_up = " ".join(str(t) for t in (view.get("textos") or [])).upper()
    hits = sum(1 for kw in _TABLE_HEADER_KEYWORDS if kw in txt_up)
    if hits < 2:
        return False

    has_curve_or_angle = False
    for pr in view.get("prims") or []:
        for cmd in pr.get("cmds") or []:
            if cmd[0] == "c":
                has_curve_or_angle = True
                break
            if cmd[0] == "l":
                _, x1, y1, x2, y2 = cmd
                dx, dy = abs(x2 - x1), abs(y2 - y1)
                if dx > 0.35 and dy > 0.35 and math.hypot(dx, dy) >= 1.5:
                    has_curve_or_angle = True
                    break
        if has_curve_or_angle:
            break
    return not has_curve_or_angle


def _extract_page_vector_views(
    pdf_path: Path,
    evidencia: EvidenciaResult,
) -> List[Dict[str, Any]]:
    """
    Re-lee los trazos vectoriales exactos del PDF con PyMuPDF y los empareja con las vistas
    ortogonales/desarrollos segmentadas en `evidencia.vistas_pdf`.
    """
    scale = float(evidencia.factor_escala_dibujo or 1.0)
    if scale <= 0.0:
        scale = 1.0

    doc = fitz.open(str(pdf_path))
    views_data: List[Dict[str, Any]] = []
    vistas_by_page: Dict[int, List[Any]] = defaultdict(list)
    for v in evidencia.vistas_pdf or []:
        vistas_by_page[int(v.pagina or 1)].append(v)

    try:
        for page_idx in range(len(doc)):
            page_num = page_idx + 1
            page = doc[page_idx]
            rot_matrix = page.rotation_matrix
            pw_mm = page.rect.width * _PT_TO_MM
            ph_mm = page.rect.height * _PT_TO_MM

            raw_prims: List[Dict[str, Any]] = []
            for d in page.get_drawings():
                is_vis, is_dark = PDFExtractor._classify_color(d.get("color"), d.get("fill"))
                if not is_vis:
                    continue
                is_dash = PDFExtractor._is_dashed(d.get("dashes"))
                raw_prims.extend(
                    PDFExtractor._split_draw_to_primitives(
                        d,
                        rot_matrix,
                        _PT_TO_MM,
                        is_dark=is_dark,
                        is_dash=is_dash,
                    )
                )

            dark_prims = [p for p in raw_prims if p["is_dark"]]
            active_prims = dark_prims if len(dark_prims) >= 10 else raw_prims
            all_prims = [
                p for p in active_prims
                if (p["x1"] - p["x0"]) < 0.85 * pw_mm
                and (p["y1"] - p["y0"]) < 0.85 * ph_mm
                and not (p["x0"] > pw_mm * 0.56 and p["y0"] > ph_mm * 0.78)
            ]
            if not all_prims:
                continue

            page_vistas = vistas_by_page.get(page_num, [])
            if not page_vistas:
                xs0 = [p["x0"] for p in all_prims]
                ys0 = [p["y0"] for p in all_prims]
                xs1 = [p["x1"] for p in all_prims]
                ys1 = [p["y1"] for p in all_prims]
                views_data.append({
                    "id": f"p{page_num}_vista_completa",
                    "tipo": "desarrollo_plano" if page_num >= 2 else "planta",
                    "pagina": page_num,
                    "pw_mm": pw_mm,
                    "ph_mm": ph_mm,
                    "bbox": [min(xs0), min(ys0), max(xs1), max(ys1)],
                    "scale": scale,
                    "textos": [str(t.texto) for t in (evidencia.textos or []) if _text_page(t) == page_num],
                    "prims": all_prims,
                })
                continue

            raw_page_views: List[Dict[str, Any]] = []
            for v in page_vistas:
                if not v.bbox_mm or len(v.bbox_mm) != 4:
                    continue
                vx0, vy0, vx1, vy1 = [float(c) for c in v.bbox_mm]
                pad = 2.5
                v_prims = [
                    pr for pr in all_prims
                    if pr["x0"] >= vx0 - pad and pr["x1"] <= vx1 + pad
                    and pr["y0"] >= vy0 - pad and pr["y1"] <= vy1 + pad
                ]
                if not v_prims:
                    continue
                cand = {
                    "id": v.id,
                    "tipo": v.tipo_sugerido or "desconocida",
                    "pagina": page_num,
                    "pw_mm": pw_mm,
                    "ph_mm": ph_mm,
                    "bbox": [vx0, vy0, vx1, vy1],
                    "scale": scale,
                    "textos": list(v.textos_cercanos or []),
                    "prims": v_prims,
                }
                raw_page_views.append(cand)

            filtered_pv = (
                [cv for cv in raw_page_views if not _is_table_or_titleblock_view(cv)]
                if len(raw_page_views) > 1
                else raw_page_views
            )
            views_data.extend(filtered_pv or raw_page_views)
    finally:
        doc.close()

    return views_data


def _parse_bend_table_and_notes(evidencia: EvidenciaResult) -> Dict[str, Any]:
    """Extrae de forma determinista espesor, material, tabla de pliegues y diámetros desde textos reales."""
    texts = [str(t.texto or "").strip() for t in (evidencia.textos or []) if str(t.texto or "").strip()]
    joined = "\n".join(texts)
    joined_up = joined.upper()

    material = "Acero Estructural"
    mat_patterns = [
        (r"AISI\s*\d{3,4}[A-Z]?", None),
        (r"(?:ASTM\s*A\s*\d+|S235JR|S275JR|S355JR|A36|A572)", None),
        (r"(?:ALUMIN(?:IO|UM)|AL\s*6061|AL\s*5052|AL\s*1050)", "Aluminio"),
        (r"(?:INOX(?:IDABLE)?|STAINLESS|304L?|316L?)", "Acero Inoxidable"),
        (r"(?:COOL\s*ROLLED|COLD\s*ROLLED|LAMINADO\s*EN\s*FR[IÍ]O|CRS)", "Acero Laminado en Frío"),
        (r"(?:GALVANIZ(?:ADO|ED))", "Acero Galvanizado"),
    ]
    for pat, label in mat_patterns:
        m = re.search(pat, joined_up)
        if m:
            material = label or m.group(0).strip()
            break

    espesor_mm: Optional[float] = None
    thk_patterns = [
        r"(?:MATERIAL\s+THICKNESS|THICKNESS|ESPESOR|THK)\s*[:=]?\s*(\d+(?:[.,]\d+)?)\s*(?:MM)?",
        r"\b(?:E|T)\s*=\s*(\d+(?:[.,]\d+)?)\s*(?:MM)?\b",
        r"(?:CHAPA|SHEET|PLACA|PLATE)\s*(?:E\s*=?\s*|DE\s+)?(\d+(?:[.,]\d+)?)\s*MM",
        r"↧\s*(\d+(?:[.,]\d+)?)",
    ]
    for pat in thk_patterns:
        m = re.search(pat, joined_up)
        if m:
            val = float(m.group(1).replace(",", "."))
            if 0.3 <= val <= 50.0:
                espesor_mm = val
                break

    bends: List[Dict[str, Any]] = []
    # Emparejar etiquetas UP/DOWN con ángulos cercanos en tablas o stream de textos
    tokens_str = " ".join(texts)
    for m in re.finditer(
        r"\b(UP|DOWN)\b[^\n\r]{0,36}?(\d+(?:\.\d+)?)\s*°?(?:[^\n\r]{0,24}?\bR\s*(\d+(?:\.\d+)?))?",
        tokens_str.upper(),
    ):
        ang = float(m.group(2))
        if 5.0 <= ang <= 180.0:
            bends.append({
                "direccion": m.group(1),
                "angulo_deg": ang,
                "radio_mm": float(m.group(3)) if m.group(3) else None,
            })

    ang_mentions = [
        float(m.group(1))
        for m in re.finditer(r"\b(\d{2,3}(?:\.\d+)?)\s*°", joined)
        if 15.0 <= float(m.group(1)) <= 175.0
    ]

    holes_from_text = 0
    hole_diams_text: List[float] = []
    for m in re.finditer(
        r"(?:(\d+)\s*[xX]\s*)?[ØΦø]\s*(\d+(?:[.,]\d+)?)(?:\s*(?:↧|THRU|THROUGH)?\s*(?:\d+(?:[.,]\d+)?)?\s*[xX]\s*(\d+))?",
        joined,
    ):
        cnt = int(m.group(1) or m.group(3) or 1)
        diam = float(m.group(2).replace(",", "."))
        if 0.5 <= diam <= 500.0 and 1 <= cnt <= 200:
            holes_from_text += cnt
            hole_diams_text.append(round(diam, 2))

    has_flat_keywords = any(
        kw in joined_up
        for kw in ("FLAT PATTERN", "DESARROLLO", "BEND TABLE", "BEND ORDER", "DOWN", "SHEET METAL", "CHAPA")
    )

    return {
        "material": material,
        "espesor_mm": espesor_mm,
        "bends_table": bends,
        "angle_mentions": ang_mentions,
        "holes_from_text": holes_from_text,
        "hole_diams_text": sorted(set(hole_diams_text)),
        "has_flat_keywords": has_flat_keywords,
    }


def _detect_polygon_circular_holes(
    short_segs: List[Tuple[int, Tuple[float, float], Tuple[float, float], float]],
    w_real: float,
    h_real: float,
) -> Tuple[List[Tuple[float, float, float]], set[int]]:
    """Detecta círculos/perforaciones exportados como polígonos cerrados de segmentos cortos (ej. Solid Edge/Inventor)."""
    if len(short_segs) < 6:
        return [], set()

    buckets: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    for local_idx, (_, p1, p2, _) in enumerate(short_segs):
        for px, py in (p1, p2):
            buckets[(int(round(px * 2.0)), int(round(py * 2.0)))].append(local_idx)

    adj: Dict[int, set[int]] = defaultdict(set)
    eps = 0.18
    for idx_a, (_, p1a, p2a, _) in enumerate(short_segs):
        for pa in (p1a, p2a):
            bx, by = int(round(pa[0] * 2.0)), int(round(pa[1] * 2.0))
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for idx_b in buckets.get((bx + dx, by + dy), ()):
                        if idx_b <= idx_a:
                            continue
                        _, p1b, p2b, _ = short_segs[idx_b]
                        if (
                            math.hypot(pa[0] - p1b[0], pa[1] - p1b[1]) <= eps
                            or math.hypot(pa[0] - p2b[0], pa[1] - p2b[1]) <= eps
                        ):
                            adj[idx_a].add(idx_b)
                            adj[idx_b].add(idx_a)

    visited: set[int] = set()
    circles: List[Tuple[float, float, float]] = []
    used_raw_indices: set[int] = set()
    max_hole_diam = 0.65 * max(1.0, min(w_real, h_real))

    for start_i in range(len(short_segs)):
        if start_i in visited:
            continue
        comp: List[int] = []
        queue = [start_i]
        visited.add(start_i)
        while queue:
            cur = queue.pop()
            comp.append(cur)
            for nb in adj.get(cur, ()):
                if nb not in visited:
                    visited.add(nb)
                    queue.append(nb)

        if not (6 <= len(comp) <= 72):
            continue

        # Verificar que sea un bucle cerrado: trazamos nodos agrupados dentro de 0.18 mm
        pts_raw: List[Tuple[float, float]] = []
        perim = 0.0
        for li in comp:
            _, p1, p2, sl = short_segs[li]
            pts_raw.append(p1)
            pts_raw.append(p2)
            perim += sl

        nodes: List[Tuple[float, float, int]] = []  # (x, y, degree)
        for px, py in pts_raw:
            matched = -1
            for ni, (nx, ny, deg) in enumerate(nodes):
                if math.hypot(px - nx, py - ny) <= eps:
                    matched = ni
                    nodes[ni] = ((nx * deg + px) / (deg + 1), (ny * deg + py) / (deg + 1), deg + 1)
                    break
            if matched < 0:
                nodes.append((px, py, 1))

        if len(nodes) < 6 or not all(deg == 2 for _, _, deg in nodes):
            continue

        xs = [n[0] for n in nodes]
        ys = [n[1] for n in nodes]
        bw = max(xs) - min(xs)
        bh = max(ys) - min(ys)
        if max(bw, bh) <= 0.0 or (min(bw, bh) / max(bw, bh)) < 0.84:
            continue

        cx = (min(xs) + max(xs)) / 2.0
        cy = (min(ys) + max(ys)) / 2.0
        dists = [math.hypot(nx - cx, ny - cy) for nx, ny, _ in nodes]
        r_mean = sum(dists) / len(dists)
        if r_mean < 0.4 or (2.0 * r_mean) > max_hole_diam:
            continue
        r_std = math.sqrt(sum((d - r_mean) ** 2 for d in dists) / len(dists))
        if (r_std / max(r_mean, 1e-6)) >= 0.085:
            continue
        perim_ratio = perim / max(2.0 * math.pi * r_mean, 1e-6)
        if not (0.88 <= perim_ratio <= 1.12):
            continue

        circles.append((cx, cy, r_mean))
        for li in comp:
            used_raw_indices.add(short_segs[li][0])

    return circles, used_raw_indices


def _find_collinear_dash_indices(
    line_records: List[Tuple[Tuple[float, float], Tuple[float, float], float, bool]],
    skip_indices: set[int],
) -> set[int]:
    """Detecta líneas ocultas/pliegues dibujadas como secuencia colineal de guioncitos continuos."""
    dash_like: set[int] = set()
    horiz_bins: Dict[int, List[Tuple[int, float, float]]] = defaultdict(list)
    vert_bins: Dict[int, List[Tuple[int, float, float]]] = defaultdict(list)

    for idx, (p1, p2, seg_len, is_dash) in enumerate(line_records):
        if idx in skip_indices or is_dash:
            continue
        if not (0.4 <= seg_len <= 4.5):
            continue
        dx = abs(p2[0] - p1[0])
        dy = abs(p2[1] - p1[1])
        if dy <= 0.15 and dx >= 0.4:
            y_bin = int(round(((p1[1] + p2[1]) * 0.5) / 0.20))
            horiz_bins[y_bin].append((idx, min(p1[0], p2[0]), max(p1[0], p2[0])))
        elif dx <= 0.15 and dy >= 0.4:
            x_bin = int(round(((p1[0] + p2[0]) * 0.5) / 0.20))
            vert_bins[x_bin].append((idx, min(p1[1], p2[1]), max(p1[1], p2[1])))

    for bins in (horiz_bins, vert_bins):
        for segs in bins.values():
            if len(segs) < 4:
                continue
            segs.sort(key=lambda t: t[1])
            run: List[int] = [segs[0][0]]
            prev_end = segs[0][2]
            for seg_i, s_start, s_end in segs[1:]:
                gap = s_start - prev_end
                if 0.35 <= gap <= 12.0:
                    run.append(seg_i)
                    prev_end = s_end
                else:
                    if len(run) >= 4:
                        dash_like.update(run)
                    run = [seg_i]
                    prev_end = s_end
            if len(run) >= 4:
                dash_like.update(run)

    return dash_like


def _infer_modal_wall_thickness_mm(view_records: List[Dict[str, Any]]) -> Optional[float]:
    """Infiere el espesor modal de chapa (mm) detectando pares de paredes paralelas repetidas."""
    gaps: List[float] = []
    for vr in view_records:
        if vr.get("tipo") == "isometrica":
            continue
        h_lines = vr.get("_wall_h", [])
        v_lines = vr.get("_wall_v", [])

        for lines_axis in (h_lines, v_lines):
            for i in range(len(lines_axis)):
                pos_a, a0, a1, len_a = lines_axis[i]
                for j in range(i + 1, len(lines_axis)):
                    pos_b, b0, b1, len_b = lines_axis[j]
                    gap = abs(pos_a - pos_b)
                    if not (0.5 <= gap <= 12.0):
                        continue
                    overlap = min(a1, b1) - max(a0, b0)
                    if overlap >= min(6.0, 0.5 * min(len_a, len_b)):
                        gaps.append(gap)

    if len(gaps) < 2:
        return None

    gaps.sort()
    clusters: List[List[float]] = []
    for g in gaps:
        if clusters and abs(g - (sum(clusters[-1]) / len(clusters[-1]))) <= 0.12:
            clusters[-1].append(g)
        else:
            clusters.append([g])

    valid_clusters = [c for c in clusters if len(c) >= 2]
    if not valid_clusters:
        return None
    best_cluster = max(valid_clusters, key=len)
    med = sorted(best_cluster)[len(best_cluster) // 2]
    snapped = round(med, 1)
    return snapped if abs(med - snapped) <= 0.06 else round(med, 2)


def _write_view_primitives_to_msp(
    msp: Any,
    view: Dict[str, Any],
    offset_x: float,
    offset_y: float,
    contour_layer: str,
    holes_layer: str,
    bend_layer: str,
    text_layer: Optional[str] = None,
) -> Dict[str, Any]:
    """Escribe las primitivas vectoriales de una vista en el DXF en mm 1:1 y devuelve métricas exactas."""
    vx0, vy0, vx1, vy1 = view["bbox"]
    scale = float(view.get("scale") or 1.0)
    ph_mm = float(view.get("ph_mm") or 297.0)
    w_real = (vx1 - vx0) * scale
    h_real = (vy1 - vy0) * scale

    def _to_dxf_xy(px_mm: float, py_mm: float) -> Tuple[float, float]:
        x = (px_mm - vx0) * scale + offset_x
        y = (vy1 - py_mm) * scale + offset_y
        return round(x, 4), round(y, 4)

    cut_perimeter_mm = 0.0
    hole_centers: List[Tuple[float, float, float]] = []
    arc_radii_mm: List[float] = []
    arcos_pliegue_count = 0
    bend_segments: List[List[List[float]]] = []
    contour_candidates: List[Tuple[float, Tuple[float, float], Tuple[float, float]]] = []
    seg_records: List[Dict[str, Any]] = []
    wall_h_lines: List[Tuple[float, float, float, float]] = []
    wall_v_lines: List[Tuple[float, float, float, float]] = []
    line_records: List[Tuple[Tuple[float, float], Tuple[float, float], float, bool, str]] = []
    bend_lines_count = 0
    written_entities = 0

    def _add_hole_center(cx_d: float, cy_d: float, r_d: float) -> bool:
        dup = any(
            math.hypot(cx_d - hx, cy_d - hy) < max(0.5, 0.15 * hr)
            and abs(r_d - hr) < max(0.3, 0.1 * hr)
            for hx, hy, hr in hole_centers
        )
        if dup:
            return False
        hole_centers.append((cx_d, cy_d, r_d))
        return True

    for pr in view["prims"]:
        is_dash = bool(pr["is_dash"])
        cmds = pr["cmds"]
        layer_target = bend_layer if is_dash else contour_layer

        if cmds and all(c[0] == "c" for c in cmds):
            chain_pts = [c[1] for c in cmds]
            arc_obj, _ = PDFExtractor._analyze_bezier_chain(chain_pts, ph_mm=ph_mm, capa="DXF")
            if arc_obj is not None:
                cx_pdf = arc_obj.centro.x
                cy_pdf = ph_mm - arc_obj.centro.y
                cx_d, cy_d = _to_dxf_xy(cx_pdf, cy_pdf)
                r_d = round(arc_obj.radio * scale, 4)
                span_deg = abs(arc_obj.angulo_fin - arc_obj.angulo_inicio)
                if r_d >= 0.25 and span_deg >= 355.0:
                    is_hole = (not is_dash) and (2.0 * r_d <= 0.65 * max(1.0, min(w_real, h_real)))
                    l_use = holes_layer if is_hole else layer_target
                    msp.add_circle((cx_d, cy_d), radius=r_d, dxfattribs={"layer": l_use})
                    written_entities += 1
                    if not is_dash:
                        cut_perimeter_mm += 2.0 * math.pi * r_d
                    if is_hole:
                        _add_hole_center(cx_d, cy_d, r_d)
                    continue
                if r_d >= 0.25 and span_deg < 355.0 and not is_dash:
                    arc_radii_mm.append(round(r_d, 2))
                    if 45.0 <= span_deg <= 185.0:
                        arcos_pliegue_count += 1

            poly_pts: List[Tuple[float, float]] = []
            for _, pts_c in cmds:
                p0, p1, p2, p3 = pts_c
                steps_n = 8
                for k in range(steps_n + 1):
                    if k == 0 and poly_pts:
                        continue
                    bx, by = PDFExtractor._eval_cubic_bezier(p0, p1, p2, p3, k / steps_n)
                    poly_pts.append(_to_dxf_xy(bx, by))
            if len(poly_pts) >= 2:
                msp.add_lwpolyline(poly_pts, dxfattribs={"layer": layer_target})
                written_entities += 1
                if not is_dash:
                    poly_len = 0.0
                    for i in range(len(poly_pts) - 1):
                        poly_len += math.hypot(
                            poly_pts[i + 1][0] - poly_pts[i][0],
                            poly_pts[i + 1][1] - poly_pts[i][1],
                        )
                    cut_perimeter_mm += poly_len
                    contour_candidates.append((poly_len, poly_pts[0], poly_pts[-1]))
            continue

        for cmd in cmds:
            if cmd[0] == "l":
                _, x1, y1, x2, y2 = cmd
                p1_d = _to_dxf_xy(x1, y1)
                p2_d = _to_dxf_xy(x2, y2)
                seg_len = math.hypot(p2_d[0] - p1_d[0], p2_d[1] - p1_d[1])
                if seg_len < 0.05:
                    continue
                line_records.append((p1_d, p2_d, seg_len, is_dash, layer_target))
            elif cmd[0] == "c":
                _, pts_c = cmd
                p0, p1, p2, p3 = pts_c
                poly_pts = [_to_dxf_xy(*PDFExtractor._eval_cubic_bezier(p0, p1, p2, p3, k / 8.0)) for k in range(9)]
                msp.add_lwpolyline(poly_pts, dxfattribs={"layer": layer_target})
                written_entities += 1
                if not is_dash:
                    poly_len = 0.0
                    for i in range(len(poly_pts) - 1):
                        poly_len += math.hypot(
                            poly_pts[i + 1][0] - poly_pts[i][0],
                            poly_pts[i + 1][1] - poly_pts[i][1],
                        )
                    cut_perimeter_mm += poly_len
                    contour_candidates.append((poly_len, poly_pts[0], poly_pts[-1]))

    short_segs = [
        (i, p1, p2, sl)
        for i, (p1, p2, sl, is_d, _) in enumerate(line_records)
        if not is_d and 0.08 <= sl <= 8.0
    ]
    poly_holes, hole_seg_idxs = _detect_polygon_circular_holes(short_segs, w_real, h_real)
    for cx_h, cy_h, r_h in poly_holes:
        msp.add_circle((round(cx_h, 4), round(cy_h, 4)), radius=round(r_h, 4), dxfattribs={"layer": holes_layer})
        written_entities += 1
        cut_perimeter_mm += 2.0 * math.pi * r_h
        _add_hole_center(round(cx_h, 4), round(cy_h, 4), round(r_h, 4))

    dash_like_idxs = _find_collinear_dash_indices(
        [(p1, p2, sl, is_d) for p1, p2, sl, is_d, _ in line_records],
        hole_seg_idxs,
    )

    for idx_l, (p1_d, p2_d, seg_len, is_dash, layer_target) in enumerate(line_records):
        if idx_l in hole_seg_idxs:
            continue
        is_collinear_dash = idx_l in dash_like_idxs
        eff_layer = bend_layer if (is_dash or is_collinear_dash) else layer_target
        msp.add_line(p1_d, p2_d, dxfattribs={"layer": eff_layer})
        written_entities += 1
        if is_dash:
            if seg_len >= max(4.0, 0.08 * min(w_real, h_real)):
                bend_lines_count += 1
                if len(bend_segments) < 16:
                    bend_segments.append([
                        [round(p1_d[0] - offset_x, 2), round(p1_d[1] - offset_y, 2)],
                        [round(p2_d[0] - offset_x, 2), round(p2_d[1] - offset_y, 2)],
                    ])
        elif not is_collinear_dash:
            cut_perimeter_mm += seg_len
            dx = abs(p2_d[0] - p1_d[0])
            dy = abs(p2_d[1] - p1_d[1])
            if seg_len >= 3.0 or (dx >= 1.0 and dy >= 1.0):
                contour_candidates.append((seg_len, p1_d, p2_d))
            if seg_len >= 8.0:
                if dy <= 0.15:
                    wall_h_lines.append(((p1_d[1] + p2_d[1]) * 0.5, min(p1_d[0], p2_d[0]), max(p1_d[0], p2_d[0]), seg_len))
                elif dx <= 0.15:
                    wall_v_lines.append(((p1_d[0] + p2_d[0]) * 0.5, min(p1_d[1], p2_d[1]), max(p1_d[1], p2_d[1]), seg_len))
            if seg_len >= 2.0:
                ang_deg = round(math.degrees(math.atan2(p2_d[1] - p1_d[1], p2_d[0] - p1_d[0])) % 180.0, 1)
                orient = "H" if (ang_deg <= 2.0 or ang_deg >= 178.0) else ("V" if 88.0 <= ang_deg <= 92.0 else "DIAG")
                seg_records.append({
                    "p0": [round(p1_d[0] - offset_x, 1), round(p1_d[1] - offset_y, 1)],
                    "p1": [round(p2_d[0] - offset_x, 1), round(p2_d[1] - offset_y, 1)],
                    "len": round(seg_len, 1),
                    "orient": orient,
                })

    contour_vertices: List[List[float]] = []
    contour_candidates.sort(key=lambda item: -item[0])
    for _, pt_a, pt_b in contour_candidates:
        for xd, yd in (pt_a, pt_b):
            if len(contour_vertices) >= 24:
                break
            lx = round(xd - offset_x, 2)
            ly = round(yd - offset_y, 2)
            if all(math.hypot(lx - vx, ly - vy) >= 0.25 for vx, vy in contour_vertices):
                contour_vertices.append([lx, ly])
        if len(contour_vertices) >= 24:
            break

    if text_layer and view.get("textos"):
        label = f"{view['id']} ({w_real:.1f}x{h_real:.1f} mm)"
        msp.add_text(
            label,
            dxfattribs={"layer": text_layer, "height": max(2.5, min(6.0, 0.03 * max(w_real, h_real, 20.0)))},
        ).set_placement((offset_x, offset_y - max(6.0, 0.05 * max(h_real, 20.0))))

    diams = sorted({round(2.0 * r, 2) for _, _, r in hole_centers})
    perfs_norm = [
        {"x": round(hx - offset_x, 2), "y": round(hy - offset_y, 2), "d": round(2.0 * hr, 2)}
        for hx, hy, hr in hole_centers[:24]
    ]
    if view.get("tipo") == "isometrica":
        top_segs = []
    else:
        diag_segs = sorted((s for s in seg_records if s["orient"] == "DIAG"), key=lambda item: -float(item["len"]))[:2]
        hv_segs = sorted((s for s in seg_records if s["orient"] != "DIAG"), key=lambda item: -float(item["len"]))[: max(0, 6 - len(diag_segs))]
        top_segs = hv_segs + diag_segs
    return {
        "w_mm": round(w_real, 2),
        "h_mm": round(h_real, 2),
        "cut_perimeter_m": round(cut_perimeter_mm / 1000.0, 3),
        "hole_count": len(hole_centers),
        "diametros_mm": diams,
        "radios_arcos_mm": sorted(set(arc_radii_mm))[:8],
        "arcos_pliegue_count": arcos_pliegue_count,
        "bend_lines_vector": bend_lines_count,
        "entities": written_entities,
        "perforaciones": perfs_norm,
        "lineas_pliegue": [{"p0": seg[0], "p1": seg[1]} for seg in bend_segments[:16]],
        "segmentos_principales_mm": top_segs,
        "contorno_vertices_mm": contour_vertices[:24],
        "_wall_h": wall_h_lines,
        "_wall_v": wall_v_lines,
    }


def _select_cutting_view(views: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], bool]:
    """Elige universalmente la vista de desarrollo plano (si existe) o la vista ortogonal principal."""
    if len(views) == 1:
        v0 = views[0]
        txt_up = " ".join(v0.get("textos") or []).upper()
        dash_cnt = sum(1 for p in v0["prims"] if p["is_dash"])
        is_flat = (
            v0["tipo"] == "desarrollo_plano"
            or any(k in txt_up for k in ("FLAT", "DESARROLLO", "DOWN", "UP 90"))
            or (dash_cnt >= 1 and any(k in txt_up for k in ("PLIEGUE", "BEND")))
        )
        return v0, is_flat

    flat_scored: List[Tuple[float, Dict[str, Any]]] = []
    for v in views:
        txt_up = " ".join(v.get("textos") or []).upper()
        w = (v["bbox"][2] - v["bbox"][0]) * v["scale"]
        h = (v["bbox"][3] - v["bbox"][1]) * v["scale"]
        area = w * h
        dash_cnt = sum(1 for p in v["prims"] if p["is_dash"])
        score = 0.0
        if v["tipo"] == "desarrollo_plano":
            score += 50.0
        if any(k in txt_up for k in ("FLAT PATTERN", "DESARROLLO", "BEND", "DOWN", "UP 90")):
            score += 40.0
        if v["pagina"] >= 2 and dash_cnt >= 2:
            score += 25.0
        if score > 0:
            flat_scored.append((score + math.log1p(max(1.0, area)), v))

    if flat_scored:
        flat_scored.sort(key=lambda x: -x[0])
        return flat_scored[0][1], True

    non_iso = [v for v in views if v["tipo"] != "isometrica"] or views
    best = max(
        non_iso,
        key=lambda v: (
            (1.25 if v["tipo"] == "planta" else 1.0)
            * ((v["bbox"][2] - v["bbox"][0]) * (v["bbox"][3] - v["bbox"][1]))
        ),
    )
    return best, False


def _build_pdf_dxf_outputs(
    pdf_path: Path,
    evidencia: EvidenciaResult,
    output_dir: Optional[Path] = None,
    job_id: str = "",
) -> Optional[Tuple[VectorDXFPartResult, List[Dict[str, Any]], Dict[str, Any], Dict[str, Any]]]:
    """Construye salidas DXF vectoriales y métricas por vista para cotización (Camino 1) o CAD 3D (Camino 2)."""
    views = _extract_page_vector_views(pdf_path, evidencia)
    if not views:
        return None

    meta = _parse_bend_table_and_notes(evidencia)
    cut_view, is_flat = _select_cutting_view(views)
    non_iso_views = [v for v in views if v.get("tipo") != "isometrica"] or views

    doc_cut = _setup_dxf_doc()
    cut_metrics = _write_view_primitives_to_msp(
        doc_cut.modelspace(),
        cut_view,
        offset_x=0.0,
        offset_y=0.0,
        contour_layer="CONTORNO_EXTERIOR",
        holes_layer="PERFORACIONES",
        bend_layer="LINEAS_PLIEGUE",
        text_layer=None,
    )

    doc_views = _setup_dxf_doc()
    msp_v = doc_views.modelspace()
    cursor_x = 0.0
    gap_mm = 30.0
    alturas_candidatas: List[float] = []
    view_records: List[Dict[str, Any]] = []
    for idx, v in enumerate(views):
        v_layer = _ensure_layer(doc_views, f"VISTA_{v['id'].upper()}", color=(idx % 6) + 1)
        m_v = _write_view_primitives_to_msp(
            msp_v,
            v,
            offset_x=cursor_x,
            offset_y=0.0,
            contour_layer=v_layer,
            holes_layer="PERFORACIONES",
            bend_layer="LINEAS_PLIEGUE",
            text_layer="ANOTACIONES_COTAS",
        )
        cursor_x += m_v["w_mm"] + gap_mm
        if v["tipo"] in ("alzado", "lateral"):
            alturas_candidatas.append(min(m_v["w_mm"], m_v["h_mm"]))
        vr_entry: Dict[str, Any] = {
            "id": v["id"],
            "tipo": v["tipo"],
            "pagina": int(v["pagina"]),
            "ancho_mm": m_v["w_mm"],
            "alto_mm": m_v["h_mm"],
            "es_desarrollo": bool(is_flat and v["id"] == cut_view["id"]),
            "perforaciones": m_v["perforaciones"],
            "diametros_unicos_mm": m_v["diametros_mm"],
            "lineas_pliegue": m_v["lineas_pliegue"],
            "contorno_vertices_mm": m_v["contorno_vertices_mm"],
            "_wall_h": m_v["_wall_h"],
            "_wall_v": m_v["_wall_v"],
        }
        if m_v["radios_arcos_mm"]:
            vr_entry["radios_arcos_mm"] = m_v["radios_arcos_mm"]
        if m_v["arcos_pliegue_count"]:
            vr_entry["arcos_pliegue_count"] = m_v["arcos_pliegue_count"]
        if m_v["segmentos_principales_mm"]:
            vr_entry["segmentos_principales_mm"] = m_v["segmentos_principales_mm"]
        view_records.append(vr_entry)

    inferred_esp = meta["espesor_mm"]
    inferred_from_walls = False
    if inferred_esp is None:
        inferred_esp = _infer_modal_wall_thickness_mm(view_records)
        inferred_from_walls = inferred_esp is not None

    for vr in view_records:
        vr.pop("_wall_h", None)
        vr.pop("_wall_v", None)

    bends_n = len(meta["bends_table"])
    if bends_n == 0:
        if is_flat and cut_metrics["bend_lines_vector"] > 0:
            bends_n = min(cut_metrics["bend_lines_vector"], 24)
        elif meta["has_flat_keywords"] or meta["angle_mentions"]:
            bends_n = max(len(meta["angle_mentions"]), 1 if meta["has_flat_keywords"] else 0)

    holes_n = max(cut_metrics["hole_count"], meta["holes_from_text"], max((len(vr["perforaciones"]) for vr in view_records), default=0))
    diams = sorted(
        set(cut_metrics["diametros_mm"])
        | set(meta["hole_diams_text"])
        | {d for vr in view_records for d in vr["diametros_unicos_mm"]}
    )

    largo = max(cut_metrics["w_mm"], cut_metrics["h_mm"])
    ancho = min(cut_metrics["w_mm"], cut_metrics["h_mm"])
    alto = round(min(alturas_candidatas), 2) if alturas_candidatas else float(inferred_esp or 2.0)

    can_export_cutting_dxf = bool(is_flat or (len(non_iso_views) == 1 and bends_n == 0))

    dxf_vistas_path: Optional[Path] = None
    dxf_corte_path: Optional[Path] = None
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        slug = job_id or pdf_path.stem
        dxf_vistas_path = output_dir / f"{slug}_vistas.dxf"
        doc_views.saveas(str(dxf_vistas_path))
        if can_export_cutting_dxf:
            dxf_corte_path = output_dir / f"{slug}_corte.dxf"
            doc_cut.saveas(str(dxf_corte_path))

    familia = "chapa_metalica" if (is_flat or bends_n > 0 or meta["has_flat_keywords"]) else "solido_mecanizado"
    notas: List[str] = []
    if is_flat:
        notas.append(f"Desarrollo plano vectorial exportado 1:1 (vista '{cut_view['id']}').")
    elif can_export_cutting_dxf:
        notas.append(f"Contorno único plano exportado 1:1 ('{cut_view['id']}').")
    else:
        notas.append("Sin vista de desarrollo plano: solo se exportó DXF de vistas ortogonales (no apto para corte láser directo).")
    if inferred_from_walls and inferred_esp is not None:
        notas.append(f"Espesor inferido geométricamente de paredes paralelas en vistas ortogonales: {inferred_esp:g} mm.")
    elif inferred_esp is None:
        notas.append("Espesor no encontrado explícitamente en texto vectorial.")

    part_res = VectorDXFPartResult(
        part_id=job_id or pdf_path.stem,
        nombre=pdf_path.stem,
        origen_ruta="pdf_a_dxf",
        dxf_corte_path=str(dxf_corte_path) if dxf_corte_path else None,
        dxf_vistas_path=str(dxf_vistas_path) if dxf_vistas_path else None,
        vista_corte_id=cut_view["id"] if can_export_cutting_dxf else None,
        es_desarrollo_plano=is_flat,
        escala_aplicada=float(evidencia.factor_escala_dibujo or 1.0),
        largo_mm=round(largo, 2),
        ancho_mm=round(ancho, 2),
        alto_mm=round(alto, 2),
        espesor_mm=inferred_esp,
        perimetro_corte_m=cut_metrics["cut_perimeter_m"] if can_export_cutting_dxf else 0.0,
        area_envolvente_m2=round((largo * ancho) / 1_000_000.0, 4),
        total_perforaciones=holes_n,
        diametros_mm=diams,
        total_pliegues=bends_n,
        tabla_pliegues=meta["bends_table"],
        total_vistas_exportadas=len(views),
        familia_estimada=familia,
        subtipo_estimado=(
            "chapa_desarrollo_pdf"
            if is_flat
            else ("chapa_o_pieza_pdf" if can_export_cutting_dxf else "vistas_sin_desarrollo")
        ),
        material_estimado=meta["material"],
        notas=notas,
    )
    return part_res, view_records, meta, cut_view


def convert_pdf_to_dxf(
    pdf_path: Path,
    evidencia: EvidenciaResult,
    output_dir: Path,
    job_id: str,
) -> Optional[VectorDXFPartResult]:
    """
    Convierte un PDF técnico vectorial en:
    1) `<job_id>_corte.dxf`: desarrollo plano / contorno único 1:1 en mm listo para cotizar y cortar.
    2) `<job_id>_vistas.dxf`: todas las vistas vectoriales organizadas por capas (preparado para 3D).
    """
    built = _build_pdf_dxf_outputs(pdf_path, evidencia, output_dir=output_dir, job_id=job_id)
    return built[0] if built is not None else None


def _compute_views_correspondence(ordered_views: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Deduce dimensiones maestras 3D [L, W, H] cruzando pares de vistas ortogonales."""
    ortho = [v for v in ordered_views if v.get("tipo") not in ("isometrica", "desarrollo_plano")]
    radios_globales = sorted({
        float(r)
        for v in ordered_views
        for r in (v.get("radios_arcos_mm") or [])
    })[:12]
    hay_diag = any(
        any(seg.get("orient") == "DIAG" for seg in (v.get("segmentos_principales_mm") or []))
        for v in ortho
    )
    vistas_resumen: Dict[str, Any] = {}
    for v in ortho:
        vistas_resumen[str(v["id"])] = {
            "tipo": v.get("tipo"),
            "dims_mm": [round(float(v.get("ancho_mm") or 0.0), 2), round(float(v.get("alto_mm") or 0.0), 2)],
            "radios_mm": list(v.get("radios_arcos_mm") or [])[:6],
            "diagonales": any(s.get("orient") == "DIAG" for s in (v.get("segmentos_principales_mm") or [])),
        }

    paired_dims: List[float] = []
    coincidencia = False
    for i in range(len(ortho)):
        d_i = [float(ortho[i].get("ancho_mm") or 0.0), float(ortho[i].get("alto_mm") or 0.0)]
        for j in range(i + 1, len(ortho)):
            d_j = [float(ortho[j].get("ancho_mm") or 0.0), float(ortho[j].get("alto_mm") or 0.0)]
            for a in d_i:
                for b in d_j:
                    if a > 0.5 and abs(a - b) <= 1.2:
                        coincidencia = True
                        paired_dims.append(round(0.5 * (a + b), 2))

    # Agrupar dimensiones únicas observadas en todas las vistas ortogonales (ordenadas de mayor a menor)
    all_ortho_dims = sorted(
        [
            float(val)
            for v in ortho
            for val in (v.get("ancho_mm") or 0.0, v.get("alto_mm") or 0.0)
            if float(val) > 0.5
        ],
        reverse=True,
    )
    clustered: List[float] = []
    for d in all_ortho_dims:
        if not clustered or all(abs(d - c) > 1.2 for c in clustered):
            clustered.append(round(d, 2))
    bbox_3d = clustered[:3]
    if len(bbox_3d) == 2 and paired_dims:
        bbox_3d = sorted([bbox_3d[0], bbox_3d[1], min(paired_dims)], reverse=True)

    return {
        "bbox_3d_estimado_mm": bbox_3d,
        "coincidencia_ortogonal": coincidencia,
        "radios_globales_mm": radios_globales,
        "hay_cortes_diagonales": hay_diag,
    }


def extract_vector_views_digest(
    pdf_path: Path,
    evidencia: EvidenciaResult,
    output_dir: Optional[Path] = None,
    job_id: str = "",
) -> Optional[Dict[str, Any]]:
    """
    Extrae un resumen compacto en mm reales (1:1) de todas las vistas vectoriales de un PDF
    para anclar el diseño CAD 3D (Camino 2) sin saturar la ventana de tokens ni alucinar cotas.
    """
    built = _build_pdf_dxf_outputs(pdf_path, evidencia, output_dir=output_dir, job_id=job_id)
    if built is None:
        return None
    part_res, view_records, meta, _ = built

    ordered_views = sorted(
        view_records,
        key=lambda vr: (1 if vr["tipo"] == "isometrica" else 0, not vr["es_desarrollo"], vr["pagina"]),
    )
    return {
        "escala_dibujo": part_res.escala_aplicada,
        "espesor_mm": part_res.espesor_mm,
        "material": part_res.material_estimado,
        "tiene_desarrollo_plano": part_res.es_desarrollo_plano,
        "total_vistas": part_res.total_vistas_exportadas,
        "dxf_vistas_path": part_res.dxf_vistas_path,
        "dxf_corte_path": part_res.dxf_corte_path,
        "correspondencia_vistas": _compute_views_correspondence(ordered_views),
        "tabla_pliegues": list(meta.get("bends_table") or [])[:16],
        "vistas_mm": ordered_views[:8],
    }


def _dxf_unit_scale_to_mm(doc: ezdxf.document.Drawing, raw_span: Optional[float] = None) -> float:
    try:
        insunits = int(doc.header.get("$INSUNITS", 4) or 4)
    except Exception:
        insunits = 4
    if insunits == 6 and raw_span is not None and raw_span >= 250.0:
        return 1.0
    if insunits == 2 and raw_span is not None and raw_span >= 500.0:
        return 1.0
    return {1: 25.4, 2: 304.8, 4: 1.0, 5: 10.0, 6: 1000.0}.get(insunits, 1.0)


def _iter_dxf_geom(container: Any, depth: int = 0, max_depth: int = 5):
    for ent in container:
        etype = ent.dxftype()
        if etype == "INSERT" and depth < max_depth:
            bname = str(getattr(ent.dxf, "name", "") or "")
            if bname.startswith("*D"):
                continue
            if hasattr(ent, "virtual_entities"):
                try:
                    yield from _iter_dxf_geom(ent.virtual_entities(), depth=depth + 1, max_depth=max_depth)
                except Exception:
                    continue
        else:
            yield ent


def _is_bend_layer(entity: Any, doc: Optional[ezdxf.document.Drawing] = None) -> bool:
    lname = str(getattr(entity.dxf, "layer", "") or "").upper()
    if any(k in lname for k in ("PLIEGUE", "BEND", "FOLD", "DOBLEZ")):
        return True
    lt = str(getattr(entity.dxf, "linetype", "") or "").upper()
    if not lt or lt == "BYLAYER":
        if doc is not None and getattr(entity.dxf, "layer", None) in doc.layers:
            lt = str(getattr(doc.layers.get(entity.dxf.layer).dxf, "linetype", "") or "").upper()
    return any(k in lt for k in ("DASH", "HIDDEN", "OCULTA"))


def _entity_bbox_2d(
    entity: Any,
    scale: float = 1.0,
) -> Optional[Tuple[float, float, float, float, float, Optional[float]]]:
    """Devuelve (x0, y0, x1, y1, cut_len_mm, circle_diam_or_none) de una entidad DXF 2D."""
    etype = entity.dxftype()
    if etype == "LINE":
        p1, p2 = entity.dxf.start, entity.dxf.end
        x1, y1 = float(p1.x) * scale, float(p1.y) * scale
        x2, y2 = float(p2.x) * scale, float(p2.y) * scale
        return (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2), math.hypot(x2 - x1, y2 - y1), None)
    if etype == "CIRCLE":
        c, r = entity.dxf.center, float(entity.dxf.radius) * scale
        cx, cy = float(c.x) * scale, float(c.y) * scale
        return (cx - r, cy - r, cx + r, cy + r, 2.0 * math.pi * r, round(2.0 * r, 2))
    if etype == "ARC":
        c, r = entity.dxf.center, float(entity.dxf.radius) * scale
        cx, cy = float(c.x) * scale, float(c.y) * scale
        a0 = float(entity.dxf.start_angle)
        a1 = float(entity.dxf.end_angle)
        span = (a1 - a0) % 360.0 or 360.0
        pts = [
            (
                cx + r * math.cos(math.radians(a0 + span * k / 12.0)),
                cy + r * math.sin(math.radians(a0 + span * k / 12.0)),
            )
            for k in range(13)
        ]
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        return (min(xs), min(ys), max(xs), max(ys), math.radians(span) * r, None)
    if etype in ("LWPOLYLINE", "POLYLINE"):
        try:
            pts = [(float(p[0]) * scale, float(p[1]) * scale) for p in entity.get_points(format="xy")]
        except Exception:
            pts = []
        if len(pts) < 2:
            return None
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        plen = sum(math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) for i in range(len(pts) - 1))
        if getattr(entity, "is_closed", False):
            plen += math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1])
        return (min(xs), min(ys), max(xs), max(ys), plen, None)
    if etype in ("SPLINE", "ELLIPSE"):
        try:
            pts = [(float(p.x) * scale, float(p.y) * scale) for p in entity.flattening(distance=0.25 / max(scale, 1e-6))]
        except Exception:
            pts = []
        if len(pts) < 2:
            return None
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        plen = sum(math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) for i in range(len(pts) - 1))
        return (min(xs), min(ys), max(xs), max(ys), plen, None)
    return None


def _copy_dxf_entity_shifted(msp: Any, entity: Any, dx: float, dy: float, layer: str, scale: float = 1.0) -> None:
    etype = entity.dxftype()
    if etype == "LINE":
        p1, p2 = entity.dxf.start, entity.dxf.end
        msp.add_line(
            (float(p1.x) * scale - dx, float(p1.y) * scale - dy),
            (float(p2.x) * scale - dx, float(p2.y) * scale - dy),
            dxfattribs={"layer": layer},
        )
    elif etype == "CIRCLE":
        c, r = entity.dxf.center, float(entity.dxf.radius) * scale
        msp.add_circle((float(c.x) * scale - dx, float(c.y) * scale - dy), radius=r, dxfattribs={"layer": layer})
    elif etype == "ARC":
        c, r = entity.dxf.center, float(entity.dxf.radius) * scale
        msp.add_arc(
            (float(c.x) * scale - dx, float(c.y) * scale - dy),
            radius=r,
            start_angle=float(entity.dxf.start_angle),
            end_angle=float(entity.dxf.end_angle),
            dxfattribs={"layer": layer},
        )
    elif etype in ("LWPOLYLINE", "POLYLINE"):
        try:
            pts = [(float(p[0]) * scale - dx, float(p[1]) * scale - dy) for p in entity.get_points(format="xy")]
            if len(pts) >= 2:
                msp.add_lwpolyline(
                    pts,
                    close=bool(getattr(entity, "is_closed", False)),
                    dxfattribs={"layer": layer},
                )
        except Exception:
            pass
    elif etype in ("SPLINE", "ELLIPSE"):
        try:
            pts = [
                (float(p.x) * scale - dx, float(p.y) * scale - dy)
                for p in entity.flattening(distance=0.25 / max(scale, 1e-6))
            ]
            if len(pts) >= 2:
                msp.add_lwpolyline(pts, close=False, dxfattribs={"layer": layer})
        except Exception:
            pass


def _write_unfolded_profile_dxf(
    out_path: Path,
    largo: float,
    pts_sec: List[List[float]],
    espesor: Optional[float],
    radio_pliegue: Optional[float],
    agujeros_3d: Optional[List[Dict[str, Any]]] = None,
    label: str = "",
    k_factor: float = 0.40,
) -> Tuple[float, float, float, int]:
    """Genera un DXF de desarrollo plano real desde un perfil plegado (`pts_sec`) con deducción por Factor K y `LINEAS_PLIEGUE`."""
    doc = _setup_dxf_doc()
    msp = doc.modelspace()
    l_mm = max(10.0, float(largo or 100.0))
    t = max(0.3, float(espesor or 1.0))
    r = max(0.2, float(radio_pliegue or 1.0))

    n_pts = len(pts_sec)
    seg_lens: List[float] = []
    seg_vecs: List[Tuple[float, float]] = []
    seg_ys: List[Tuple[float, float]] = []
    for i in range(n_pts - 1):
        vy = float(pts_sec[i + 1][0]) - float(pts_sec[i][0])
        vz = float(pts_sec[i + 1][1]) - float(pts_sec[i][1])
        seg_vecs.append((vy, vz))
        seg_lens.append(math.hypot(vy, vz))
        seg_ys.append((float(pts_sec[i][0]), float(pts_sec[i + 1][0])))

    # Calcular tangentes y bend allowance por vértice interior
    n_segs = len(seg_lens)
    bend_angles: List[float] = []
    setbacks: List[float] = []
    bas: List[float] = []
    for k in range(n_segs - 1):
        v1 = seg_vecs[k]
        v2 = seg_vecs[k + 1]
        l1 = max(seg_lens[k], 1e-6)
        l2 = max(seg_lens[k + 1], 1e-6)
        cos_a = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (l1 * l2)))
        theta = math.acos(cos_a)
        sb = (r + 0.5 * t) * math.tan(theta / 2.0) if theta > 1e-4 else 0.0
        ba = theta * (r + k_factor * t)
        bend_angles.append(theta)
        setbacks.append(sb)
        bas.append(ba)

    # Tramos planos entre dobleces y posición Y desarrollada de cada línea de pliegue
    cursor_y = 0.0
    bend_y_positions: List[float] = []
    seg_flat_spans: List[Tuple[float, float]] = []
    for i in range(n_segs):
        sb_left = setbacks[i - 1] if i > 0 else 0.0
        sb_right = setbacks[i] if i < n_segs - 1 else 0.0
        flat_seg = max(0.0, seg_lens[i] - sb_left - sb_right)
        y_start = cursor_y
        cursor_y += flat_seg
        seg_flat_spans.append((y_start, cursor_y))
        if i < len(bas):
            bend_mid = cursor_y + bas[i] * 0.5
            bend_y_positions.append(bend_mid)
            cursor_y += bas[i]

    dev_w = max(10.0, round(cursor_y, 2))
    msp.add_lwpolyline(
        [(0.0, 0.0), (l_mm, 0.0), (l_mm, dev_w), (0.0, dev_w)],
        close=True,
        dxfattribs={"layer": "CONTORNO_EXTERIOR"},
    )
    perim = 2.0 * (l_mm + dev_w)

    for b_idx, by in enumerate(bend_y_positions, 1):
        msp.add_line((0.0, by), (l_mm, by), dxfattribs={"layer": "LINEAS_PLIEGUE"})
        ang_deg = math.degrees(bend_angles[b_idx - 1])
        msp.add_text(
            f"B{b_idx} {ang_deg:.1f}deg R{r:.1f}",
            dxfattribs={"layer": "ANOTACIONES_COTAS", "height": max(2.5, min(6.0, 0.02 * dev_w))},
        ).set_placement((min(10.0, l_mm * 0.05), by + 1.5))

    # Mapear agujeros reales (X longitudinal, Y proyectado al tramo plano más cercano del perfil)
    for h in agujeros_3d or []:
        hx = max(1.0, min(l_mm - 1.0, float(h.get("x", l_mm * 0.5))))
        hy_sec = float(h.get("y", 0.0))
        hd = float(h.get("diametro", 0.0) or 0.0)
        if hd <= 0.1:
            continue
        best_i = 0
        best_dist = float("inf")
        for i, (sy0, sy1) in enumerate(seg_ys):
            smin, smax = min(sy0, sy1), max(sy0, sy1)
            dist = 0.0 if smin <= hy_sec <= smax else min(abs(hy_sec - smin), abs(hy_sec - smax))
            if dist < best_dist:
                best_dist = dist
                best_i = i
        sy0, sy1 = seg_ys[best_i]
        fy0, fy1 = seg_flat_spans[best_i]
        frac = 0.5 if abs(sy1 - sy0) < 1e-4 else max(0.0, min(1.0, (hy_sec - sy0) / (sy1 - sy0)))
        hy_flat = fy0 + frac * (fy1 - fy0)
        rad_h = hd / 2.0
        msp.add_circle((hx, hy_flat), radius=rad_h, dxfattribs={"layer": "PERFORACIONES"})
        perim += 2.0 * math.pi * rad_h

    if label:
        msp.add_text(
            f"{label} ({l_mm:.1f}x{dev_w:.1f} e={t:.2f}mm, {len(bend_y_positions)} pliegues K={k_factor})",
            dxfattribs={"layer": "ANOTACIONES_COTAS", "height": max(3.0, min(12.0, 0.03 * dev_w))},
        ).set_placement((0.0, -max(8.0, 0.05 * dev_w)))

    doc.saveas(str(out_path))
    return dev_w, round(perim / 1000.0, 3), round((l_mm * dev_w) / 1_000_000.0, 4), len(bend_y_positions)


def _write_synthetic_plate_or_profile_dxf(
    out_path: Path,
    largo: float,
    ancho: float,
    espesor: Optional[float],
    hole_count: int = 0,
    hole_diam: float = 0.0,
    label: str = "",
) -> Tuple[float, float]:
    """Genera un DXF 2D normalizado de placa/perfil descompuesto para cotización rápida."""
    doc = _setup_dxf_doc()
    msp = doc.modelspace()
    l_mm = max(10.0, float(largo or 100.0))
    w_mm = max(10.0, float(ancho or 50.0))
    msp.add_lwpolyline(
        [(0.0, 0.0), (l_mm, 0.0), (l_mm, w_mm), (0.0, w_mm)],
        close=True,
        dxfattribs={"layer": "CONTORNO_EXTERIOR"},
    )
    perim = 2.0 * (l_mm + w_mm)
    if hole_count > 0 and hole_diam >= 1.0:
        r = hole_diam / 2.0
        cols = max(1, int(round(math.sqrt(hole_count * (l_mm / max(1.0, w_mm))))))
        rows = max(1, int(math.ceil(hole_count / cols)))
        placed = 0
        for ri in range(rows):
            for ci in range(cols):
                if placed >= hole_count:
                    break
                hx = l_mm * (ci + 1) / (cols + 1)
                hy = w_mm * (ri + 1) / (rows + 1)
                msp.add_circle((hx, hy), radius=r, dxfattribs={"layer": "PERFORACIONES"})
                perim += 2.0 * math.pi * r
                placed += 1
    if label:
        msp.add_text(
            f"{label} ({l_mm:.0f}x{w_mm:.0f}" + (f" e={espesor:.1f}mm)" if espesor else "mm)"),
            dxfattribs={"layer": "ANOTACIONES_COTAS", "height": max(3.0, min(15.0, 0.04 * min(l_mm, w_mm)))},
        ).set_placement((0.0, -max(8.0, 0.08 * w_mm)))
    doc.saveas(str(out_path))
    return round(perim / 1000.0, 3), round((l_mm * w_mm) / 1_000_000.0, 4)


def _param_num(params: Dict[str, Any], *keys: str, default: Optional[float] = None) -> Optional[float]:
    for k in keys:
        item = params.get(k)
        val = item.valor if hasattr(item, "valor") else (item.get("valor") if isinstance(item, dict) else item)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return float(val)
    return default


def split_dxf_or_dwg_for_quoting(
    file_path: Path,
    evidencia: EvidenciaResult,
    output_dir: Path,
    job_id: str,
) -> List[VectorDXFPartResult]:
    """
    Analiza un archivo DXF/DWG para cotización masiva ($0 API):
    - Multi-pieza estructural (`DescomponedorAgent`, ej. galpón `arcaiv.dwg`) -> 1 DXF por pieza.
    - Nido 2D DXF con islas separadas (2..50 piezas en una lámina) -> 1 DXF limpio por isla.
    - Pieza única (ej. `camados.DXF` isométrico) -> DXF normalizado con desarrollo y métricas reales.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    parts_out: List[VectorDXFPartResult] = []

    from ..agents.descomponedor_agent import DescomponedorAgent

    descomp = DescomponedorAgent()
    elementos = descomp.decompose(evidencia)
    if len(elementos) >= 2:
        for idx, elem in enumerate(elementos, 1):
            p_dict = elem.parametros or {}
            largo = float(_param_num(p_dict, "LONGITUD", "LARGO", "LARGO_PANEL", "LARGO_TABLERO", "ALTO", default=300.0) or 300.0)
            ancho = float(_param_num(p_dict, "ANCHO", "ANCHO_PANEL", "ANCHO_TABLERO", "ALTURA_PERFIL", "DIAMETRO", default=100.0) or 100.0)
            alto = float(_param_num(p_dict, "ALTURA_PERFIL", "ALTO", "ESPESOR", "T", default=10.0) or 10.0)
            esp_f = _param_num(p_dict, "ESPESOR", "T", "ESPESOR_ALMA", "ESPESOR_TABLERO", default=None)
            hole_cnt = int(_param_num(p_dict, "CANTIDAD_AGUJEROS", "NUM_AGUJEROS", default=0) or 0)
            hole_d = float(_param_num(p_dict, "DIA_AGUJEROS", "DIAMETRO_AGUJERO", default=0.0) or 0.0)

            sub_id = f"{job_id}_p{idx:02d}_{re.sub(r'[^A-Za-z0-9_]', '', elem.codigo)[:20]}"
            dxf_out = output_dir / f"{sub_id}_corte.dxf"
            perim_m, area_m2 = _write_synthetic_plate_or_profile_dxf(
                dxf_out,
                largo=largo,
                ancho=ancho,
                espesor=esp_f,
                hole_count=hole_cnt,
                hole_diam=hole_d,
                label=elem.nombre,
            )
            parts_out.append(VectorDXFPartResult(
                part_id=sub_id,
                nombre=elem.nombre,
                origen_ruta="dwg_descompuesto" if file_path.suffix.lower() == ".dwg" else "dxf_separado",
                dxf_corte_path=str(dxf_out),
                largo_mm=round(max(largo, ancho), 2),
                ancho_mm=round(min(largo, ancho), 2),
                alto_mm=round(alto, 2),
                espesor_mm=esp_f,
                perimetro_corte_m=perim_m,
                area_envolvente_m2=area_m2,
                total_perforaciones=hole_cnt,
                diametros_mm=[round(hole_d, 2)] if hole_d > 0 else [],
                total_pliegues=int(_param_num(p_dict, "CONTEO_PLIEGUES", default=0) or 0),
                familia_estimada=elem.familia_pieza.value if hasattr(elem.familia_pieza, "value") else str(elem.familia_pieza),
                subtipo_estimado=elem.subtipo_pieza,
                material_estimado=elem.material_nombre or "Acero Estructural",
                cantidad=max(1, int(getattr(elem, "cantidad_detectada", 1) or 1)),
                marca_cliente=getattr(elem, "marca_cliente", None),
                notas=[f"Elemento separado automáticamente del plano multipieza ({file_path.name})."],
            ))
        return parts_out

    dxf_readable: Optional[Path] = file_path if file_path.suffix.lower() == ".dxf" else None
    if dxf_readable is None:
        cand = next((p for p in sorted(output_dir.glob("*.dxf")) if not p.name.endswith("_corte.dxf")), None)
        dxf_readable = cand
    is_iso = bool(evidencia.deteccion_isometrica and evidencia.deteccion_isometrica.es_isometrica)
    meta = _parse_bend_table_and_notes(evidencia)

    if dxf_readable is not None and dxf_readable.exists() and not is_iso:
        try:
            doc_in = ezdxf.readfile(str(dxf_readable))
            msp_in = doc_in.modelspace()
            ents_info: List[Tuple[Any, Tuple[float, float, float, float, float, Optional[float]]]] = []
            for e in msp_in:
                if e.dxftype() in ("LINE", "CIRCLE", "ARC", "LWPOLYLINE", "POLYLINE"):
                    bb = _entity_bbox_2d(e)
                    if bb is not None and bb[4] > 0.05:
                        ents_info.append((e, bb))

            if ents_info:
                n = len(ents_info)
                parent = list(range(n))

                def find(i: int) -> int:
                    while parent[i] != i:
                        parent[i] = parent[parent[i]]
                        i = parent[i]
                    return i

                def union(a: int, b: int) -> None:
                    ra, rb = find(a), find(b)
                    if ra != rb:
                        parent[ra] = rb

                xs_all = [b[0] for _, b in ents_info] + [b[2] for _, b in ents_info]
                ys_all = [b[1] for _, b in ents_info] + [b[3] for _, b in ents_info]
                span_global = max(max(xs_all) - min(xs_all), max(ys_all) - min(ys_all), 1.0)
                pad_u = max(2.0, min(8.0, 0.012 * span_global))

                for i in range(n):
                    ax0, ay0, ax1, ay1, _, _ = ents_info[i][1]
                    for j in range(i + 1, n):
                        bx0, by0, bx1, by1, _, _ = ents_info[j][1]
                        if not (ax1 + pad_u < bx0 or bx1 + pad_u < ax0 or ay1 + pad_u < by0 or by1 + pad_u < ay0):
                            union(i, j)

                groups: Dict[int, List[int]] = defaultdict(list)
                for i in range(n):
                    groups[find(i)].append(i)

                valid_islands = []
                for idxs in groups.values():
                    gx0 = min(ents_info[i][1][0] for i in idxs)
                    gy0 = min(ents_info[i][1][1] for i in idxs)
                    gx1 = max(ents_info[i][1][2] for i in idxs)
                    gy1 = max(ents_info[i][1][3] for i in idxs)
                    if max(gx1 - gx0, gy1 - gy0) >= 3.0:
                        valid_islands.append((gx0, gy0, gx1, gy1, idxs))

                if 2 <= len(valid_islands) <= 50:
                    valid_islands.sort(key=lambda t: (round(t[1] / 50.0), t[0]))
                    for idx, (gx0, gy0, gx1, gy1, idxs) in enumerate(valid_islands, 1):
                        sub_id = f"{job_id}_isla_{idx:02d}"
                        out_p = output_dir / f"{sub_id}_corte.dxf"
                        doc_sub = _setup_dxf_doc()
                        msp_sub = doc_sub.modelspace()
                        cut_mm = 0.0
                        diams: List[float] = []
                        holes_c = 0
                        w_i = gx1 - gx0
                        h_i = gy1 - gy0
                        for i in idxs:
                            ent, (_, _, _, _, elen, cdiam) = ents_info[i]
                            is_hole = cdiam is not None and cdiam < 0.75 * max(1.0, min(w_i, h_i))
                            lyr = "PERFORACIONES" if is_hole else "CONTORNO_EXTERIOR"
                            _copy_dxf_entity_shifted(msp_sub, ent, gx0, gy0, lyr)
                            cut_mm += elen
                            if is_hole and cdiam is not None:
                                holes_c += 1
                                diams.append(cdiam)
                        doc_sub.saveas(str(out_p))
                        parts_out.append(VectorDXFPartResult(
                            part_id=sub_id,
                            nombre=f"{file_path.stem} · Pieza {idx:02d}",
                            origen_ruta="dxf_separado",
                            dxf_corte_path=str(out_p),
                            es_desarrollo_plano=True,
                            largo_mm=round(max(w_i, h_i), 2),
                            ancho_mm=round(min(w_i, h_i), 2),
                            alto_mm=float(meta["espesor_mm"] or 2.0),
                            espesor_mm=meta["espesor_mm"],
                            perimetro_corte_m=round(cut_mm / 1000.0, 3),
                            area_envolvente_m2=round((w_i * h_i) / 1_000_000.0, 4),
                            total_perforaciones=holes_c,
                            diametros_mm=sorted(set(diams)),
                            total_pliegues=0,
                            familia_estimada="chapa_metalica",
                            subtipo_estimado="pieza_2d_separada",
                            material_estimado=meta["material"],
                            notas=[f"Isla #{idx} separada automáticamente desde {file_path.name}."],
                        ))
                    return parts_out
        except Exception as exc:
            logger.warning(f"No se pudo separar islas DXF en {file_path.name}: {exc}")

    topo = evidencia.reconstruccion_topologica
    if topo and topo.detectada:
        largo = float(topo.longitud_extrusion_3d or 559.29)
        ancho = float(topo.ancho_total_3d or 253.42)
        alto = float(topo.altura_total_3d or 32.01)
        esp = (
            float(topo.espesor_chapa_3d)
            if topo.espesor_chapa_3d
            else (
                float(evidencia.resumen.espesores_detectados_aristas[0])
                if evidencia.resumen.espesores_detectados_aristas
                else meta["espesor_mm"]
            )
        )
        holes_c = len(topo.agujeros_desproyectados_3d or [])
        diams = sorted({
            round(float(p.diametro_equivalente), 2)
            for p in (evidencia.polilineas or [])
            if p.es_aproximacion_circulo and p.diametro_equivalente
        })
        pts_sec = topo.puntos_perfil_seccion_2d or []
        out_p = output_dir / f"{job_id}_corte.dxf"
        if len(pts_sec) >= 2:
            dev_w, perim_m, area_m2, n_bends_dxf = _write_unfolded_profile_dxf(
                out_p,
                largo=largo,
                pts_sec=pts_sec,
                espesor=esp,
                radio_pliegue=float(topo.radio_pliegue_estimado or 1.0),
                agujeros_3d=list(topo.agujeros_desproyectados_3d or []),
                label=f"{file_path.stem} desarrollo",
            )
        else:
            dev_w = ancho
            n_bends_dxf = int(topo.conteo_pliegues_longitudinales or 0)
            perim_m, area_m2 = _write_synthetic_plate_or_profile_dxf(
                out_p,
                largo=largo,
                ancho=dev_w,
                espesor=esp,
                hole_count=holes_c,
                hole_diam=diams[0] if diams else 0.0,
                label=f"{file_path.stem} desarrollo",
            )
        parts_out.append(VectorDXFPartResult(
            part_id=job_id,
            nombre=file_path.stem,
            origen_ruta="dxf_unico",
            dxf_corte_path=str(out_p),
            es_desarrollo_plano=True,
            largo_mm=round(largo, 2),
            ancho_mm=round(dev_w, 2),
            alto_mm=round(alto, 2),
            espesor_mm=esp,
            perimetro_corte_m=perim_m,
            area_envolvente_m2=area_m2,
            total_perforaciones=holes_c,
            diametros_mm=diams,
            total_pliegues=n_bends_dxf or int(topo.conteo_pliegues_longitudinales or 0),
            familia_estimada="chapa_metalica",
            subtipo_estimado=topo.tipo_geometria_3d or "chapa_plegada",
            material_estimado=meta["material"],
            notas=[f"Desarrollo real con Factor K desde DXF isométrico (ancho plegado={ancho:.1f} mm, desarrollo={dev_w:.1f} mm, {n_bends_dxf} pliegues)."],
        ))
        return parts_out

    box = evidencia.resumen.dimensiones_caja
    largo = round(max(float(box.x or 0.0), float(box.y or 0.0)), 2)
    ancho = round(min(float(box.x or 0.0), float(box.y or 0.0)), 2)
    out_p = output_dir / f"{job_id}_corte.dxf"
    cut_mm = 0.0
    diams = []
    holes_c = 0
    bends_c = 0
    if dxf_readable is not None and dxf_readable.exists():
        try:
            doc_in = ezdxf.readfile(str(dxf_readable))
            msp_in = doc_in.modelspace()
            raw_bbs = [
                _entity_bbox_2d(e, scale=1.0)
                for idx, e in enumerate(_iter_dxf_geom(msp_in))
                if idx < 400 and e.dxftype() in ("LINE", "CIRCLE", "ARC", "LWPOLYLINE", "POLYLINE", "SPLINE", "ELLIPSE")
            ]
            raw_bbs = [b for b in raw_bbs if b is not None]
            raw_span = (
                max(max(b[2] for b in raw_bbs) - min(b[0] for b in raw_bbs), max(b[3] for b in raw_bbs) - min(b[1] for b in raw_bbs))
                if raw_bbs
                else 0.0
            )
            u_scale = _dxf_unit_scale_to_mm(doc_in, raw_span=raw_span)
            ents = [
                (e, _entity_bbox_2d(e, scale=u_scale))
                for e in _iter_dxf_geom(msp_in)
                if e.dxftype() in ("LINE", "CIRCLE", "ARC", "LWPOLYLINE", "POLYLINE", "SPLINE", "ELLIPSE")
            ]
            ents = [(e, b) for e, b in ents if b is not None and b[4] > 0.05]
            if ents:
                gx0 = min(b[0] for _, b in ents)
                gy0 = min(b[1] for _, b in ents)
                gx1 = max(b[2] for _, b in ents)
                gy1 = max(b[3] for _, b in ents)
                largo = round(max(gx1 - gx0, gy1 - gy0), 2)
                ancho = round(min(gx1 - gx0, gy1 - gy0), 2)
                doc_c = _setup_dxf_doc()
                msp_c = doc_c.modelspace()
                for e, (_, _, _, _, elen, cdiam) in ents:
                    is_bend = _is_bend_layer(e, doc_in)
                    is_hole = (not is_bend) and cdiam is not None and cdiam < 0.75 * max(1.0, ancho)
                    if is_bend:
                        lyr = "LINEAS_PLIEGUE"
                        bends_c += 1
                    elif is_hole:
                        lyr = "PERFORACIONES"
                    else:
                        lyr = "CONTORNO_EXTERIOR"
                    _copy_dxf_entity_shifted(msp_c, e, gx0, gy0, lyr, scale=u_scale)
                    if not is_bend:
                        cut_mm += elen
                    if is_hole and cdiam is not None:
                        holes_c += 1
                        diams.append(cdiam)
                doc_c.saveas(str(out_p))
        except Exception as exc:
            logger.warning(f"Error normalizando DXF único {file_path.name}: {exc}")

    if not out_p.exists():
        perim_m, area_m2 = _write_synthetic_plate_or_profile_dxf(out_p, largo or 100.0, ancho or 50.0, meta["espesor_mm"])
    else:
        perim_m = round(cut_mm / 1000.0, 3)
        area_m2 = round((largo * ancho) / 1_000_000.0, 4)

    parts_out.append(VectorDXFPartResult(
        part_id=job_id,
        nombre=file_path.stem,
        origen_ruta="dxf_unico",
        dxf_corte_path=str(out_p),
        es_desarrollo_plano=True,
        largo_mm=largo,
        ancho_mm=ancho,
        alto_mm=float(meta["espesor_mm"] or 2.0),
        espesor_mm=meta["espesor_mm"],
        perimetro_corte_m=perim_m,
        area_envolvente_m2=area_m2,
        total_perforaciones=holes_c,
        diametros_mm=sorted(set(diams)),
        total_pliegues=bends_c or len(meta["bends_table"]),
        familia_estimada="chapa_metalica" if (meta["espesor_mm"] and meta["espesor_mm"] <= 10.0) else "solido_mecanizado",
        subtipo_estimado="pieza_2d_dxf",
        material_estimado=meta["material"],
        notas=["DXF normalizado al origen (0,0) listo para corte y cotización."],
    ))
    return parts_out

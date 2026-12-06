from __future__ import annotations

import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pymupdf as fitz
from PIL import Image, ImageDraw

from ..models.evidencia import (
    ArcoEvidencia,
    DeteccionIsometrica,
    EvidenciaResult,
    LineaEvidencia,
    PolilineaEvidencia,
    Punto3D,
    ReconstruccionTopologica3D,
    ResumenCuantitativo,
    TextoEvidencia,
    VistaVectorialPDF,
)
from .ocr_extractor import OCRExtractor


class PDFExtractor:
    """
    Extractor determinista multi-página y sin sesgos para planos en formato PDF:
    - Auto-clasifica en 'pdf_vectorial', 'pdf_hibrido' o 'pdf_escaneado'.
    - Si es 'pdf_escaneado', renderiza cada página en HD y delega a OCRExtractor.
    - Si tiene vectores, extrae líneas, rectángulos y curvas Bézier cúbicas (círculos/arcos) de cualquier color visible.
    - Detecta la escala escrita del plano (ej. 1:2 -> factor 2.0) sin hardcodear piezas.
    - Exporta crops PNG con zoom, siluetas limpias y archivos SVG limpios por vista listos para `sketch.insert_svg`.
    """

    MAX_PAGES = 8

    def __init__(self, file_path: str | Path, job_id: str = "pdf_job"):
        self.file_path = Path(file_path)
        self.job_id = job_id

    @staticmethod
    def _is_dashed(dashes_val: Any) -> bool:
        if not dashes_val:
            return False
        s = str(dashes_val).strip()
        return bool(re.search(r"\[\s*\d", s))

    @staticmethod
    def _classify_color(color: Any, fill: Any) -> Tuple[bool, bool]:
        """Retorna (es_visible, es_trazo_neutro_oscuro) para cualquier espacio de color PDF."""
        chosen = color if color is not None else fill
        if chosen is None:
            return False, False
        if isinstance(chosen, (int, float)):
            chosen = (float(chosen),)
        if not isinstance(chosen, (tuple, list)) or len(chosen) == 0:
            return False, False

        if len(chosen) == 1:
            lum = float(chosen[0])
            sat = 0.0
        elif len(chosen) == 3:
            r, g, b = float(chosen[0]), float(chosen[1]), float(chosen[2])
            lum = 0.299 * r + 0.587 * g + 0.114 * b
            sat = max(r, g, b) - min(r, g, b)
        elif len(chosen) == 4:
            c, m, y, k = [float(v) for v in chosen]
            r = (1.0 - c) * (1.0 - k)
            g = (1.0 - m) * (1.0 - k)
            b = (1.0 - y) * (1.0 - k)
            lum = 0.299 * r + 0.587 * g + 0.114 * b
            sat = max(r, g, b) - min(r, g, b)
        else:
            lum = float(sum(chosen) / len(chosen))
            sat = 0.0

        is_visible = lum <= 0.90
        # Trazos oscuros neutros (ej. contorno CAD negro/gris oscuro), excluyendo rellenos de flechas de cota
        is_dark = (color is not None) and (lum <= 0.28) and (sat <= 0.15)
        return is_visible, is_dark

    @staticmethod
    def _extract_words_from_page(
        page: fitz.Page,
        rot_matrix: fitz.Matrix,
        pt_to_mm: float,
    ) -> List[Tuple[float, float, float, float, str]]:
        """
        Extrae tokens de texto en coordenadas visuales (mm) normalizando glifos de fuentes CAD
        (ej. AIGDT/AMGDT 'P'->'Ø', 'Z'->'↧', 'ƒ'->'°') sin alterar texto normal.
        """
        gdt_map = {"P": "Ø", "Z": "↧", "n": "Ø"}
        words_mm: List[Tuple[float, float, float, float, str]] = []
        raw_dict = page.get_text("dict")
        for blk in raw_dict.get("blocks", []):
            for line in blk.get("lines", []):
                spans = line.get("spans") or []
                if not spans:
                    continue
                # Reconstruir spans contiguos (ej. AIGDT 'P' + Tahoma '24.00' -> 'Ø24.00')
                merged: List[Tuple[float, float, float, float, str]] = []
                for sp in spans:
                    txt = str(sp.get("text") or "")
                    if not txt.strip():
                        continue
                    font_low = str(sp.get("font") or "").lower()
                    if any(k in font_low for k in ("aigdt", "amgdt", "swgdt", "gdt")):
                        txt = "".join(gdt_map.get(ch, ch) for ch in txt)
                    txt = re.sub(r"(\d+(?:[.,]\d+)?)\s*\u0192", r"\1°", txt)
                    txt = txt.replace("\u0192", "°")
                    bbox = sp.get("bbox")
                    if not bbox or len(bbox) != 4:
                        continue
                    vr = fitz.Rect(bbox) * rot_matrix
                    vx0, vy0, vx1, vy1 = (
                        vr.x0 * pt_to_mm,
                        vr.y0 * pt_to_mm,
                        vr.x1 * pt_to_mm,
                        vr.y1 * pt_to_mm,
                    )
                    if (
                        merged
                        and len(merged[-1][4]) <= 2
                        and merged[-1][4] in ("Ø", "↧")
                        and abs(vx0 - merged[-1][2]) <= 4.0
                        and abs(vy0 - merged[-1][1]) <= 4.0
                    ):
                        px0, py0, px1, py1, ptxt = merged[-1]
                        glue = "" if ptxt == "Ø" else " "
                        merged[-1] = (
                            min(px0, vx0),
                            min(py0, vy0),
                            max(px1, vx1),
                            max(py1, vy1),
                            f"{ptxt}{glue}{txt.strip()}",
                        )
                    else:
                        merged.append((vx0, vy0, vx1, vy1, txt.strip()))

                for vx0, vy0, vx1, vy1, full_txt in merged:
                    tokens = full_txt.split()
                    if len(tokens) <= 1:
                        words_mm.append((vx0, vy0, vx1, vy1, full_txt))
                    else:
                        # Preservar frases tipo "1 : 1" o valores separados con ancho proporcional aproximado
                        span_w = max(0.5, vx1 - vx0)
                        total_chars = max(1, len(full_txt))
                        cursor = 0
                        for tok in tokens:
                            pos = full_txt.find(tok, cursor)
                            if pos < 0:
                                pos = cursor
                            tx0 = vx0 + span_w * (pos / total_chars)
                            tx1 = vx0 + span_w * ((pos + len(tok)) / total_chars)
                            words_mm.append((tx0, vy0, tx1, vy1, tok))
                            cursor = pos + len(tok)

        if words_mm:
            return words_mm

        for w in page.get_text("words"):
            x0, y0, x1, y1, text, *_ = w
            clean_text = re.sub(r"(\d+(?:[.,]\d+)?)\s*\u0192", r"\1°", text.strip())
            if clean_text:
                vr = fitz.Rect(x0, y0, x1, y1) * rot_matrix
                words_mm.append((vr.x0 * pt_to_mm, vr.y0 * pt_to_mm, vr.x1 * pt_to_mm, vr.y1 * pt_to_mm, clean_text))
        return words_mm

    @staticmethod
    def _detect_scale_from_words(palabras_vis_mm: List[Tuple[float, float, float, float, str]]) -> Tuple[Optional[str], Optional[float]]:
        """Detecta anotaciones de escala del plano (ej. 'ESCALA 1:2', 'SCALE 2:1' o celdas separadas 'SCALE' / '1 : 1')."""
        if not palabras_vis_mm:
            return None, None

        lines_map: Dict[int, List[Tuple[float, str]]] = defaultdict(list)
        for vx0, vy0, vx1, vy1, txt in palabras_vis_mm:
            ymid = 0.5 * (vy0 + vy1)
            bucket = int(round(ymid / 2.8))
            lines_map[bucket].append((vx0, txt))

        scale_re = re.compile(
            r"\b(?:ESCALA|SCALE|ESC\.?)\s*[:=]?\s*(\d+(?:[.,]\d+)?)\s*[:/]\s*(\d+(?:[.,]\d+)?)\b",
            re.IGNORECASE,
        )
        for bucket in sorted(lines_map.keys()):
            ordered = sorted(lines_map[bucket], key=lambda item: item[0])
            line_str = " ".join(t for _, t in ordered)
            # Normalizar espacios alrededor de ':' o '/' (ej. '1 : 2' -> '1:2')
            line_norm = re.sub(r"\s*([:/])\s*", r"\1", line_str)
            m = scale_re.search(line_norm)
            if m:
                n_val = float(m.group(1).replace(",", "."))
                m_val = float(m.group(2).replace(",", "."))
                if n_val > 0 and m_val > 0:
                    label = f"{n_val:g}:{m_val:g}"
                    factor = round(m_val / n_val, 6)
                    return label, factor

        # Segunda pasada: cajetines donde "SCALE"/"ESCALA" está en celda adyacente/superior a "1 : 1"
        header_re = re.compile(r"^(?:ESCALA|SCALE|ESC\.?)[:=]?$", re.IGNORECASE)
        ratio_re = re.compile(r"\b(\d+(?:[.,]\d+)?)\s*[:/]\s*(\d+(?:[.,]\d+)?)\b")
        headers = [w for w in palabras_vis_mm if header_re.match(w[4].strip())]
        if headers:
            bucket_lines: List[Tuple[float, float, float, str]] = []
            for bucket in sorted(lines_map.keys()):
                ordered = sorted(lines_map[bucket], key=lambda item: item[0])
                ys = [
                    0.5 * (w[1] + w[3])
                    for w in palabras_vis_mm
                    if int(round((0.5 * (w[1] + w[3])) / 2.8)) == bucket
                ]
                y_avg = sum(ys) / len(ys) if ys else bucket * 2.8
                x_min_b = min(x for x, _ in ordered)
                x_max_b = max(x for x, _ in ordered)
                line_norm = re.sub(r"\s*([:/])\s*", r"\1", " ".join(t for _, t in ordered))
                bucket_lines.append((x_min_b, x_max_b, y_avg, line_norm))

            for hx0, hy0, hx1, hy1, _ in headers:
                hxc = 0.5 * (hx0 + hx1)
                hyc = 0.5 * (hy0 + hy1)
                for bx0, bx1, by, btxt in bucket_lines:
                    dy = by - hyc
                    if -4.0 <= dy <= 14.0 and (hx0 - 15.0 <= bx1 and bx0 <= hx1 + 45.0):
                        rm = ratio_re.search(btxt)
                        if rm:
                            n_val = float(rm.group(1).replace(",", "."))
                            m_val = float(rm.group(2).replace(",", "."))
                            if 0.05 <= n_val <= 100.0 and 0.05 <= m_val <= 100.0:
                                return f"{n_val:g}:{m_val:g}", round(m_val / n_val, 6)
        return None, None

    @staticmethod
    def _eval_cubic_bezier(p0: Tuple[float, float], p1: Tuple[float, float], p2: Tuple[float, float], p3: Tuple[float, float], t: float) -> Tuple[float, float]:
        mt = 1.0 - t
        x = (mt**3) * p0[0] + 3 * (mt**2) * t * p1[0] + 3 * mt * (t**2) * p2[0] + (t**3) * p3[0]
        y = (mt**3) * p0[1] + 3 * (mt**2) * t * p1[1] + 3 * mt * (t**2) * p2[1] + (t**3) * p3[1]
        return x, y

    @classmethod
    def _analyze_bezier_chain(
        cls,
        chain: List[Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float], Tuple[float, float]]],
        ph_mm: float,
        capa: str,
    ) -> Tuple[Optional[ArcoEvidencia], Optional[PolilineaEvidencia]]:
        """Convierte una cadena de curvas Bézier cúbicas (en mm) en ArcoEvidencia/círculo o PolilineaEvidencia."""
        if not chain:
            return None, None

        pts_vis: List[Tuple[float, float]] = [chain[0][0]]
        for p0, p1, p2, p3 in chain:
            for step in range(1, 7):
                pts_vis.append(cls._eval_cubic_bezier(p0, p1, p2, p3, step / 6.0))

        if len(pts_vis) < 4:
            return None, None

        start_pt = pts_vis[0]
        end_pt = pts_vis[-1]
        is_closed = math.hypot(end_pt[0] - start_pt[0], end_pt[1] - start_pt[1]) <= 0.25

        xs = [p[0] for p in pts_vis]
        ys = [p[1] for p in pts_vis]
        w = max(xs) - min(xs)
        h = max(ys) - min(ys)

        # 1) Círculo completo cerrado
        if is_closed and max(w, h) > 0.2 and abs(w - h) <= 0.12 * max(w, h):
            cx = 0.5 * (min(xs) + max(xs))
            cy = 0.5 * (min(ys) + max(ys))
            r = 0.25 * (w + h)
            max_dev = max(abs(math.hypot(px - cx, py - cy) - r) for px, py in pts_vis)
            if max_dev <= max(0.15, 0.08 * r):
                arc = ArcoEvidencia(
                    centro=Punto3D(x=round(cx, 3), y=round(ph_mm - cy, 3), z=0.0),
                    radio=round(r, 3),
                    diametro=round(2.0 * r, 3),
                    angulo_inicio=0.0,
                    angulo_fin=360.0,
                    capa=capa,
                )
                return arc, None

        # 2) Arco circular abierto (ajuste por 3 puntos)
        if not is_closed and len(pts_vis) >= 5:
            p_a = pts_vis[0]
            p_b = pts_vis[len(pts_vis) // 2]
            p_c = pts_vis[-1]
            d = 2.0 * (p_a[0] * (p_b[1] - p_c[1]) + p_b[0] * (p_c[1] - p_a[1]) + p_c[0] * (p_a[1] - p_b[1]))
            if abs(d) > 1e-4:
                a2 = p_a[0] ** 2 + p_a[1] ** 2
                b2 = p_b[0] ** 2 + p_b[1] ** 2
                c2 = p_c[0] ** 2 + p_c[1] ** 2
                ux = (a2 * (p_b[1] - p_c[1]) + b2 * (p_c[1] - p_a[1]) + c2 * (p_a[1] - p_b[1])) / d
                uy = (a2 * (p_c[0] - p_b[0]) + b2 * (p_a[0] - p_c[0]) + c2 * (p_b[0] - p_a[0])) / d
                r = math.hypot(p_a[0] - ux, p_a[1] - uy)
                if 0.2 <= r <= 5000.0:
                    max_dev = max(abs(math.hypot(px - ux, py - uy) - r) for px, py in pts_vis)
                    if max_dev <= max(0.15, 0.06 * r):
                        ang0 = math.degrees(math.atan2((ph_mm - p_a[1]) - (ph_mm - uy), p_a[0] - ux)) % 360.0
                        ang1 = math.degrees(math.atan2((ph_mm - p_c[1]) - (ph_mm - uy), p_c[0] - ux)) % 360.0
                        arc = ArcoEvidencia(
                            centro=Punto3D(x=round(ux, 3), y=round(ph_mm - uy, 3), z=0.0),
                            radio=round(r, 3),
                            diametro=round(2.0 * r, 3),
                            angulo_inicio=round(ang0, 2),
                            angulo_fin=round(ang1, 2),
                            capa=capa,
                        )
                        return arc, None

        # 3) Polilínea discreta de respaldo (curvas libres / splines)
        total_len = sum(
            math.hypot(pts_vis[i + 1][0] - pts_vis[i][0], pts_vis[i + 1][1] - pts_vis[i][1])
            for i in range(len(pts_vis) - 1)
        )
        pts_3d = [Punto3D(x=round(px, 3), y=round(ph_mm - py, 3), z=0.0) for px, py in pts_vis]
        poly = PolilineaEvidencia(
            puntos=pts_3d,
            cerrada=is_closed,
            longitud_total=round(total_len, 3),
            es_aproximacion_circulo=False,
            capa=capa,
        )
        return None, poly

    @staticmethod
    def _split_draw_to_primitives(
        draw: dict,
        rot_matrix: fitz.Matrix,
        pt_to_mm: float,
        is_dark: bool,
        is_dash: bool,
    ) -> List[Dict[str, Any]]:
        """
        Descompone un `draw` de PyMuPDF en primitivas individuales ('l', 're', cadenas 'c')
        con bbox propio en mm visuales para evitar que vistas distintas dibujadas en un mismo path se fusionen.
        """
        out: List[Dict[str, Any]] = []
        items = draw.get("items", [])
        i = 0
        while i < len(items):
            it = items[i]
            kind = it[0]
            if kind == "l":
                p1 = it[1] * rot_matrix
                p2 = it[2] * rot_matrix
                x1, y1 = p1.x * pt_to_mm, p1.y * pt_to_mm
                x2, y2 = p2.x * pt_to_mm, p2.y * pt_to_mm
                if math.hypot(x2 - x1, y2 - y1) >= 0.1:
                    out.append({
                        "x0": min(x1, x2), "y0": min(y1, y2), "x1": max(x1, x2), "y1": max(y1, y2),
                        "is_dark": is_dark, "is_dash": is_dash,
                        "cmds": [("l", x1, y1, x2, y2)],
                    })
                i += 1
            elif kind == "re":
                r = it[1] * rot_matrix
                rx0, ry0, rx1, ry1 = r.x0 * pt_to_mm, r.y0 * pt_to_mm, r.x1 * pt_to_mm, r.y1 * pt_to_mm
                if max(rx1 - rx0, ry1 - ry0) >= 0.15:
                    out.append({
                        "x0": rx0, "y0": ry0, "x1": rx1, "y1": ry1,
                        "is_dark": is_dark, "is_dash": is_dash,
                        "cmds": [
                            ("l", rx0, ry0, rx1, ry0),
                            ("l", rx1, ry0, rx1, ry1),
                            ("l", rx1, ry1, rx0, ry1),
                            ("l", rx0, ry1, rx0, ry0),
                        ],
                    })
                i += 1
            elif kind == "qu":
                q = it[1] * rot_matrix
                pts_q = [(pt.x * pt_to_mm, pt.y * pt_to_mm) for pt in (q.ul, q.ur, q.lr, q.ll)]
                xs_q = [p[0] for p in pts_q]
                ys_q = [p[1] for p in pts_q]
                if max(max(xs_q) - min(xs_q), max(ys_q) - min(ys_q)) >= 0.15:
                    out.append({
                        "x0": min(xs_q), "y0": min(ys_q), "x1": max(xs_q), "y1": max(ys_q),
                        "is_dark": is_dark, "is_dash": is_dash,
                        "cmds": [
                            ("l", pts_q[0][0], pts_q[0][1], pts_q[1][0], pts_q[1][1]),
                            ("l", pts_q[1][0], pts_q[1][1], pts_q[2][0], pts_q[2][1]),
                            ("l", pts_q[2][0], pts_q[2][1], pts_q[3][0], pts_q[3][1]),
                            ("l", pts_q[3][0], pts_q[3][1], pts_q[0][0], pts_q[0][1]),
                        ],
                    })
                i += 1
            elif kind == "c":
                chain_cmds: List[Tuple[Any, ...]] = []
                xs_c: List[float] = []
                ys_c: List[float] = []
                prev_end: Optional[Tuple[float, float]] = None
                while i < len(items) and items[i][0] == "c":
                    cit = items[i]
                    pts = [cit[k] * rot_matrix for k in (1, 2, 3, 4)]
                    pts_mm = [(p.x * pt_to_mm, p.y * pt_to_mm) for p in pts]
                    if prev_end is not None and math.hypot(pts_mm[0][0] - prev_end[0], pts_mm[0][1] - prev_end[1]) > 0.35:
                        break
                    chain_cmds.append(("c", pts_mm))
                    for px, py in pts_mm:
                        xs_c.append(px)
                        ys_c.append(py)
                    prev_end = pts_mm[3]
                    i += 1
                if chain_cmds and xs_c and ys_c:
                    out.append({
                        "x0": min(xs_c), "y0": min(ys_c), "x1": max(xs_c), "y1": max(ys_c),
                        "is_dark": is_dark, "is_dash": is_dash,
                        "cmds": chain_cmds,
                    })
            else:
                i += 1
        return out

    def extract(self, render_dpi: int = 250, output_dir: Optional[Path] = None) -> Tuple[EvidenciaResult, Path]:
        """Extrae evidencia multi-página y clasifica automáticamente PDF vectorial vs híbrido vs escaneado."""
        doc = fitz.open(str(self.file_path))
        if len(doc) == 0:
            raise ValueError(f"El archivo PDF {self.file_path} está vacío.")

        total_pages = len(doc)
        pages_to_scan = min(total_pages, self.MAX_PAGES)
        out_folder = output_dir or self.file_path.parent
        out_folder.mkdir(parents=True, exist_ok=True)

        lineas: List[LineaEvidencia] = []
        arcos: List[ArcoEvidencia] = []
        polilineas: List[PolilineaEvidencia] = []
        textos: List[TextoEvidencia] = []
        vistas_pdf: List[VistaVectorialPDF] = []
        paginas_renderizadas: List[str] = []
        advertencias: List[str] = []

        escala_detectada: Optional[str] = None
        factor_escala_dibujo: Optional[float] = None
        first_rendered_png: Optional[Path] = None
        has_any_vector_page = False
        has_any_scanned_or_raster_page = False
        pw_mm_p1 = 210.0
        ph_mm_p1 = 297.0

        pt_to_mm = 25.4 / 72.0

        for p_idx in range(pages_to_scan):
            page = doc[p_idx]
            page_num = p_idx + 1
            rect = page.rect
            rot_matrix = page.rotation_matrix
            pw_mm = rect.width * pt_to_mm
            ph_mm = rect.height * pt_to_mm
            if page_num == 1:
                pw_mm_p1, ph_mm_p1 = pw_mm, ph_mm

            # 1) Textos vectoriales
            palabras_vis_mm = self._extract_words_from_page(page, rot_matrix, pt_to_mm)
            for vx0, vy0, vx1, vy1, clean_text in palabras_vis_mm:
                textos.append(TextoEvidencia(
                    texto=clean_text,
                    posicion=Punto3D(x=round(vx0, 2), y=round(ph_mm - vy1, 2), z=0.0),
                    altura=round(abs(vy1 - vy0), 2),
                    rotacion=0.0,
                    capa=f"PDF_TEXT_P{page_num}" if page_num > 1 else "PDF_TEXT",
                    origen_extraccion="pdf_text",
                ))

            if escala_detectada is None:
                esc_lbl, esc_fac = self._detect_scale_from_words(palabras_vis_mm)
                if esc_lbl and esc_fac:
                    escala_detectada = esc_lbl
                    factor_escala_dibujo = esc_fac

            # 2) Trazos vectoriales
            drawings = page.get_drawings()
            page_primitives: List[Dict[str, Any]] = []
            for draw in drawings:
                is_vis, is_dark = self._classify_color(draw.get("color"), draw.get("fill"))
                if not is_vis:
                    continue
                is_dash = self._is_dashed(draw.get("dashes"))
                prims = self._split_draw_to_primitives(draw, rot_matrix, pt_to_mm, is_dark=is_dark, is_dash=is_dash)
                page_primitives.extend(prims)

                # Extraer entidades matemáticas exactas (líneas, rectángulos, curvas Bézier -> arcos/círculos)
                items = draw.get("items", [])
                capa = "PDF_HIDDEN" if (is_dark and is_dash) else ("PDF_VECTOR" if is_dark else "PDF_ANNOT")
                idx_it = 0
                while idx_it < len(items):
                    it = items[idx_it]
                    tipo = it[0]
                    if tipo == "l":
                        p1_pt = it[1] * rot_matrix
                        p2_pt = it[2] * rot_matrix
                        p1 = Punto3D(x=round(p1_pt.x * pt_to_mm, 3), y=round(ph_mm - p1_pt.y * pt_to_mm, 3), z=0.0)
                        p2 = Punto3D(x=round(p2_pt.x * pt_to_mm, 3), y=round(ph_mm - p2_pt.y * pt_to_mm, 3), z=0.0)
                        dx, dy = p2.x - p1.x, p2.y - p1.y
                        length = math.hypot(dx, dy)
                        if length > 0.05:
                            angle = math.degrees(math.atan2(dy, dx)) % 180.0
                            lineas.append(LineaEvidencia(
                                inicio=p1, fin=p2, longitud=round(length, 3), angulo_grados=round(angle, 1), capa=capa
                            ))
                        idx_it += 1
                    elif tipo == "re":
                        r = it[1] * rot_matrix
                        pts = [(r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1), (r.x0, r.y1)]
                        pts_3d = [Punto3D(x=round(px * pt_to_mm, 3), y=round(ph_mm - py * pt_to_mm, 3), z=0.0) for px, py in pts]
                        polilineas.append(PolilineaEvidencia(
                            puntos=pts_3d,
                            cerrada=True,
                            longitud_total=round(2.0 * (r.width + r.height) * pt_to_mm, 3),
                            es_aproximacion_circulo=False,
                            capa="PDF_RECT",
                        ))
                        idx_it += 1
                    elif tipo == "qu":
                        q = it[1] * rot_matrix
                        pts_q = [(pt.x * pt_to_mm, pt.y * pt_to_mm) for pt in (q.ul, q.ur, q.lr, q.ll)]
                        pts_3d = [Punto3D(x=round(px, 3), y=round(ph_mm - py, 3), z=0.0) for px, py in pts_q]
                        perim = sum(
                            math.hypot(pts_q[(k + 1) % 4][0] - pts_q[k][0], pts_q[(k + 1) % 4][1] - pts_q[k][1])
                            for k in range(4)
                        )
                        polilineas.append(PolilineaEvidencia(
                            puntos=pts_3d,
                            cerrada=True,
                            longitud_total=round(perim, 3),
                            es_aproximacion_circulo=False,
                            capa="PDF_RECT",
                        ))
                        idx_it += 1
                    elif tipo == "c":
                        chain_bez: List[Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float], Tuple[float, float]]] = []
                        prev_end_b: Optional[Tuple[float, float]] = None
                        while idx_it < len(items) and items[idx_it][0] == "c":
                            cit = items[idx_it]
                            pts_b = [( (cit[k] * rot_matrix).x * pt_to_mm, (cit[k] * rot_matrix).y * pt_to_mm ) for k in (1, 2, 3, 4)]
                            if prev_end_b is not None and math.hypot(pts_b[0][0] - prev_end_b[0], pts_b[0][1] - prev_end_b[1]) > 0.35:
                                break
                            chain_bez.append((pts_b[0], pts_b[1], pts_b[2], pts_b[3]))
                            prev_end_b = pts_b[3]
                            idx_it += 1
                        arc_obj, poly_obj = self._analyze_bezier_chain(chain_bez, ph_mm=ph_mm, capa=capa)
                        if arc_obj is not None:
                            arcos.append(arc_obj)
                        elif poly_obj is not None:
                            polilineas.append(poly_obj)
                    else:
                        idx_it += 1

            # Detectar si la página contiene imágenes raster grandes embebidas
            page_area = max(1.0, rect.width * rect.height)
            large_raster_img = False
            for img_info in page.get_images(full=True):
                try:
                    xref = img_info[0]
                    for r_img in page.get_image_rects(xref):
                        if (r_img.width * r_img.height) / page_area >= 0.15:
                            large_raster_img = True
                            break
                except Exception:
                    pass
                if large_raster_img:
                    break

            non_frame_prims = [
                pr for pr in page_primitives
                if (pr["x1"] - pr["x0"]) < 0.70 * pw_mm and (pr["y1"] - pr["y0"]) < 0.70 * ph_mm
            ]
            non_frame_subcmds = sum(len(pr["cmds"]) for pr in non_frame_prims)
            is_vector_page = (non_frame_subcmds >= 8) or (non_frame_subcmds >= 4 and len(palabras_vis_mm) >= 3)

            # 3) Renderizado de página (cap a 2200px para no saturar payloads VLM)
            dpi_use = render_dpi if page_num == 1 else min(render_dpi, 180)
            pix = page.get_pixmap(dpi=dpi_use)
            if max(pix.width, pix.height) > 2200:
                scale_down = 2200.0 / float(max(pix.width, pix.height))
                pix = page.get_pixmap(matrix=fitz.Matrix(scale_down * (dpi_use / 72.0), scale_down * (dpi_use / 72.0)))

            rendered_path = out_folder / f"{self.file_path.stem}_render_p{page_num}.png"
            pix.save(str(rendered_path))
            paginas_renderizadas.append(str(rendered_path))
            if first_rendered_png is None:
                first_rendered_png = rendered_path

            if is_vector_page:
                has_any_vector_page = True
                if large_raster_img:
                    has_any_scanned_or_raster_page = True
                page_views = self._detectar_y_renderizar_vistas(
                    primitives=page_primitives,
                    palabras_vis_mm=palabras_vis_mm,
                    pw_mm=pw_mm,
                    ph_mm=ph_mm,
                    full_png_path=rendered_path,
                    output_dir=out_folder,
                    page_num=page_num,
                    factor_escala=factor_escala_dibujo,
                )
                vistas_pdf.extend(page_views)
            else:
                has_any_scanned_or_raster_page = True
                ocr_helper = OCRExtractor(self.file_path, job_id=self.job_id)
                with Image.open(rendered_path) as p_img:
                    p_rgb = p_img.convert("RGB")
                    scan_views, _, _, scan_adv = ocr_helper.analyze_pil_image(
                        p_rgb,
                        output_dir=out_folder,
                        page_num=page_num,
                        save_optimized_page=False,
                    )
                vistas_pdf.extend(scan_views)
                advertencias.extend(scan_adv)

        doc.close()

        if total_pages > self.MAX_PAGES:
            advertencias.append(
                f"El PDF tiene {total_pages} páginas; se analizaron las primeras {self.MAX_PAGES} páginas."
            )

        if not has_any_vector_page:
            tipo_archivo = "pdf_escaneado"
            subtipo_entrada = "pdf_escaneado"
            advertencias.append(
                "PDF clasificado como escaneado/rasterizado (sin geometría vectorial suficiente); "
                "enrutado al canal visual de imagen."
            )
        elif has_any_scanned_or_raster_page:
            tipo_archivo = "pdf_vectorial"
            subtipo_entrada = "pdf_hibrido"
        else:
            tipo_archivo = "pdf_vectorial"
            subtipo_entrada = "pdf_vectorial"

        resumen = self._calcular_resumen(lineas, arcos, polilineas, textos, pw_mm_p1, ph_mm_p1)
        assert first_rendered_png is not None

        evidencia = EvidenciaResult(
            job_id=self.job_id,
            archivo_origen=self.file_path.name,
            tipo_archivo=tipo_archivo,
            subtipo_entrada=subtipo_entrada,
            total_paginas=total_pages,
            escala_detectada=escala_detectada,
            factor_escala_dibujo=factor_escala_dibujo,
            paginas_renderizadas=paginas_renderizadas,
            unidades="mm",
            capas_encontradas=["PDF_TEXT", "PDF_VECTOR", "PDF_HIDDEN", "PDF_ANNOT", "PDF_RECT"],
            lineas=lineas,
            arcos=arcos,
            polilineas=polilineas,
            textos=textos,
            deteccion_isometrica=DeteccionIsometrica(es_isometrica=False, confianza=0.0),
            reconstruccion_topologica=ReconstruccionTopologica3D(detectada=False),
            vistas_pdf=vistas_pdf,
            resumen=resumen,
            advertencias_extraccion=advertencias,
        )
        return evidencia, first_rendered_png

    def _detectar_y_renderizar_vistas(
        self,
        primitives: List[Dict[str, Any]],
        palabras_vis_mm: List[Tuple[float, float, float, float, str]],
        pw_mm: float,
        ph_mm: float,
        full_png_path: Path,
        output_dir: Path,
        page_num: int = 1,
        factor_escala: Optional[float] = None,
    ) -> List[VistaVectorialPDF]:
        """Agrupa primitivas vectoriales en vistas, mide sus cajas 1:1 papel y exporta PNG + silueta + SVG limpio."""
        total_subcmds = sum(len(p.get("cmds") or []) for p in primitives)
        if total_subcmds < 4:
            return []

        # Si existen suficientes trazos oscuros estructurales (>= 10), priorizarlos para no unir vistas con líneas de cota claras
        dark_prims = [p for p in primitives if p["is_dark"]]
        active_prims = dark_prims if len(dark_prims) >= 10 else primitives

        # Excluir marco perimetral exterior del plano
        frame_xs = [p["x0"] for p in active_prims if (p["y1"] - p["y0"]) > 0.50 * ph_mm] + [
            p["x1"] for p in active_prims if (p["y1"] - p["y0"]) > 0.50 * ph_mm
        ]
        frame_ys = [p["y0"] for p in active_prims if (p["x1"] - p["x0"]) > 0.50 * pw_mm] + [
            p["y1"] for p in active_prims if (p["x1"] - p["x0"]) > 0.50 * pw_mm
        ]
        fx0, fx1 = (min(frame_xs), max(frame_xs)) if frame_xs else (3.0, pw_mm - 3.0)
        fy0, fy1 = (min(frame_ys), max(frame_ys)) if frame_ys else (3.0, ph_mm - 3.0)

        strokes = [
            p for p in active_prims
            if (p["x1"] - p["x0"]) < 0.55 * pw_mm
            and (p["y1"] - p["y0"]) < 0.55 * ph_mm
            and p["x0"] > fx0 + 1.5
            and p["x1"] < fx1 - 1.5
            and p["y0"] > fy0 + 1.5
            and p["y1"] < fy1 - 1.5
        ]
        if not strokes:
            return []

        # Clustering espacial por solapamiento de cajas con tolerancia adaptativa
        tol = max(2.5, min(3.5, min(pw_mm, ph_mm) * 0.015))
        n = len(strokes)
        parent = list(range(n))

        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        def union(i: int, j: int) -> None:
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[ri] = rj

        for i in range(n):
            ai = strokes[i]
            ax0, ay0, ax1, ay1 = ai["x0"], ai["y0"], ai["x1"], ai["y1"]
            for j in range(i + 1, n):
                aj = strokes[j]
                if (ax0 - tol <= aj["x1"] and aj["x0"] - tol <= ax1) and (ay0 - tol <= aj["y1"] and aj["y0"] - tol <= ay1):
                    union(i, j)

        clusters: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        for i in range(n):
            clusters[find(i)].append(strokes[i])

        raw_views: List[Dict[str, Any]] = []
        for items in clusters.values():
            cmd_count = sum(len(it["cmds"]) for it in items)
            if cmd_count < 4:
                continue
            xs = [it["x0"] for it in items] + [it["x1"] for it in items]
            ys = [it["y0"] for it in items] + [it["y1"] for it in items]
            x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
            w_mm, h_mm = x1 - x0, y1 - y0
            if w_mm < 5.0 or h_mm < 5.0:
                continue
            # Descartar posible cajetín o icono ISO pequeño en esquina inferior derecha
            if x0 > 0.55 * pw_mm and y0 > 0.72 * ph_mm and cmd_count < 20:
                continue
            raw_views.append({
                "x0": x0, "y0": y0, "x1": x1, "y1": y1,
                "w_mm": w_mm, "h_mm": h_mm, "items": items,
            })

        if not raw_views:
            return []

        # Limitar a 8 vistas más grandes en la página
        if len(raw_views) > 8:
            raw_views.sort(key=lambda v: -(v["w_mm"] * v["h_mm"]))
            raw_views = raw_views[:8]

        labels = ["desconocida"] * len(raw_views)
        alzado_idx: Optional[int] = None
        for i, vi in enumerate(raw_views):
            for j, vj in enumerate(raw_views):
                if i == j:
                    continue
                if abs(vi["x0"] - vj["x0"]) < 3.5 and abs(vi["x1"] - vj["x1"]) < 3.5:
                    if vi["y0"] < vj["y0"]:
                        labels[i], labels[j] = "planta", "alzado"
                        alzado_idx = j
                    else:
                        labels[j], labels[i] = "planta", "alzado"
                        alzado_idx = i

        if alzado_idx is not None:
            va = raw_views[alzado_idx]
            for k, vk in enumerate(raw_views):
                if labels[k] == "desconocida" and abs(vk["y0"] - va["y0"]) < 3.5 and abs(vk["y1"] - va["y1"]) < 3.5:
                    labels[k] = "lateral"

        for k, vk in enumerate(raw_views):
            if labels[k] == "desconocida":
                inclinadas = 0
                total_seg = 0
                for pr in vk["items"]:
                    for cmd in pr["cmds"]:
                        if cmd[0] == "l":
                            _, lx1, ly1, lx2, ly2 = cmd
                            dx, dy = lx2 - lx1, ly2 - ly1
                            if math.hypot(dx, dy) > 2.0:
                                total_seg += 1
                                ang = math.degrees(math.atan2(dy, dx)) % 180.0
                                if min(abs(ang - 0), abs(ang - 90), abs(ang - 180)) > 8.0:
                                    inclinadas += 1
                if total_seg > 0 and (inclinadas / total_seg) > 0.35:
                    labels[k] = "isometrica"

        vistas_dir = output_dir / "vistas"
        vistas_dir.mkdir(parents=True, exist_ok=True)
        full_img = Image.open(full_png_path)
        img_w, img_h = full_img.size

        vistas_out: List[VistaVectorialPDF] = []
        used_names: Dict[str, int] = defaultdict(int)
        page_prefix = f"p{page_num}_" if page_num > 1 else ""

        for idx, v in enumerate(raw_views):
            tipo = labels[idx]
            used_names[tipo] += 1
            vid_base = f"vista_{tipo}" if used_names[tipo] == 1 else f"vista_{tipo}_{used_names[tipo]}"
            vid = f"{page_prefix}{vid_base}"

            solidos = sum(1 for pr in v["items"] if not pr["is_dash"])
            ocultos = sum(1 for pr in v["items"] if pr["is_dash"])

            inclinada = False
            for pr in v["items"]:
                if pr["is_dash"]:
                    continue
                for cmd in pr["cmds"]:
                    if cmd[0] == "l":
                        _, lx1, ly1, lx2, ly2 = cmd
                        dx, dy = abs(lx2 - lx1), abs(ly2 - ly1)
                        if math.hypot(dx, dy) > 2.5 and dx > 1.0 and dy > 1.0:
                            inclinada = True
                            break
                if inclinada:
                    break

            margin_txt = 24.0
            txts_near = [
                txt for tx0, ty0, tx1, ty1, txt in palabras_vis_mm
                if tx0 >= v["x0"] - margin_txt and tx1 <= v["x1"] + margin_txt
                and ty0 >= v["y0"] - margin_txt and ty1 <= v["y1"] + margin_txt
            ]

            # 1) Crop PNG con cotas cercanas para VLM
            pad_mm = max(14.0, 0.22 * max(v["w_mm"], v["h_mm"]))
            pad_mm = min(pad_mm, 28.0)
            cx0 = max(0, int(((v["x0"] - pad_mm) / pw_mm) * img_w))
            cy0 = max(0, int(((v["y0"] - pad_mm) / ph_mm) * img_h))
            cx1 = min(img_w, int(((v["x1"] + pad_mm) / pw_mm) * img_w))
            cy1 = min(img_h, int(((v["y1"] + pad_mm) / ph_mm) * img_h))
            crop_full_path = vistas_dir / f"{vid}.png"
            if cx1 > cx0 + 10 and cy1 > cy0 + 10:
                full_img.crop((cx0, cy0, cx1, cy1)).save(crop_full_path)

            # 2) Silueta PNG limpia de trazos sólidos (para inspect.compare_picture)
            crop_sil_path = vistas_dir / f"{vid}_silueta.png"
            self._render_clean_silhouette(v["items"], crop_sil_path)

            # 3) SVG limpio de trazos sólidos trasladado al origen (0, 0) para sketch.insert_svg
            svg_path = vistas_dir / f"{vid}.svg"
            self._export_clean_svg(v["items"], v["x0"], v["y0"], v["w_mm"], v["h_mm"], svg_path)

            scale_note = ""
            if factor_escala and abs(factor_escala - 1.0) > 1e-3:
                real_w = round(v["w_mm"] * factor_escala, 2)
                real_h = round(v["h_mm"] * factor_escala, 2)
                scale_note = f" | escalado real ~{real_w}×{real_h} mm (factor {factor_escala})"

            resumen_v = (
                f"Vista {tipo} (pág. {page_num}, papel {round(v['w_mm'], 2)}×{round(v['h_mm'], 2)} mm{scale_note}): "
                f"{solidos} trazos sólidos, {ocultos} ocultos"
                + (", con trazos inclinados" if inclinada else "")
            )

            vistas_out.append(VistaVectorialPDF(
                id=vid,
                tipo_sugerido=tipo,
                pagina=page_num,
                bbox_mm=[round(v["x0"], 2), round(v["y0"], 2), round(v["x1"], 2), round(v["y1"], 2)],
                bbox_normalizado=[
                    round(v["y0"] / ph_mm, 4),
                    round(v["x0"] / pw_mm, 4),
                    round(v["y1"] / ph_mm, 4),
                    round(v["x1"] / pw_mm, 4),
                ],
                ancho_mm=round(v["w_mm"], 2),
                alto_mm=round(v["h_mm"], 2),
                total_trazos_solidos=solidos,
                total_trazos_ocultos=ocultos,
                tiene_lineas_inclinadas=inclinada,
                textos_cercanos=txts_near[:30],
                ruta_crop_completo=str(crop_full_path) if crop_full_path.exists() else None,
                ruta_crop_silueta=str(crop_sil_path) if crop_sil_path.exists() else None,
                ruta_svg_limpio=str(svg_path) if svg_path.exists() else None,
                resumen_geometrico=resumen_v,
            ))

        full_img.close()
        return vistas_out

    @classmethod
    def _export_clean_svg(
        cls,
        items: List[Dict[str, Any]],
        origin_x: float,
        origin_y: float,
        w_mm: float,
        h_mm: float,
        svg_path: Path,
    ) -> None:
        """Exporta únicamente trazos sólidos vectoriales en un SVG limpio normalizado a (0,0)."""
        paths: List[str] = []
        for pr in items:
            if pr["is_dash"]:
                continue
            cmds = pr["cmds"]
            if cmds and all(c[0] == "c" for c in cmds):
                chain_pts = [c[1] for c in cmds]
                arc_obj, _ = cls._analyze_bezier_chain(chain_pts, ph_mm=h_mm, capa="SVG")
                if arc_obj is not None and abs(arc_obj.angulo_fin - arc_obj.angulo_inicio) >= 359.0:
                    cx_svg = arc_obj.centro.x - origin_x
                    cy_svg = (h_mm - arc_obj.centro.y) - origin_y
                    paths.append(
                        f'<circle cx="{cx_svg:.4f}" cy="{cy_svg:.4f}" r="{arc_obj.radio:.4f}" '
                        f'stroke="black" stroke-width="0.25" fill="none"/>'
                    )
                    continue
                d_parts: List[str] = []
                prev_end: Optional[Tuple[float, float]] = None
                for _, pts_c in cmds:
                    (x1, y1), (x2, y2), (x3, y3), (x4, y4) = pts_c
                    if prev_end is None or math.hypot(x1 - prev_end[0], y1 - prev_end[1]) > 0.25:
                        d_parts.append(f"M {x1 - origin_x:.4f} {y1 - origin_y:.4f}")
                    d_parts.append(
                        f"C {x2 - origin_x:.4f} {y2 - origin_y:.4f}, "
                        f"{x3 - origin_x:.4f} {y3 - origin_y:.4f}, "
                        f"{x4 - origin_x:.4f} {y4 - origin_y:.4f}"
                    )
                    prev_end = (x4, y4)
                if d_parts:
                    paths.append(f'<path d="{" ".join(d_parts)}" stroke="black" stroke-width="0.25" fill="none"/>')
                continue

            for cmd in cmds:
                if cmd[0] == "l":
                    _, x1, y1, x2, y2 = cmd
                    paths.append(
                        f'<line x1="{x1 - origin_x:.4f}" y1="{y1 - origin_y:.4f}" '
                        f'x2="{x2 - origin_x:.4f}" y2="{y2 - origin_y:.4f}" '
                        f'stroke="black" stroke-width="0.25" fill="none"/>'
                    )
                elif cmd[0] == "c":
                    _, pts_c = cmd
                    (x1, y1), (x2, y2), (x3, y3), (x4, y4) = pts_c
                    d_str = (
                        f"M {x1 - origin_x:.4f} {y1 - origin_y:.4f} "
                        f"C {x2 - origin_x:.4f} {y2 - origin_y:.4f}, "
                        f"{x3 - origin_x:.4f} {y3 - origin_y:.4f}, "
                        f"{x4 - origin_x:.4f} {y4 - origin_y:.4f}"
                    )
                    paths.append(f'<path d="{d_str}" stroke="black" stroke-width="0.25" fill="none"/>')

        if not paths:
            return

        w_safe = max(w_mm, 1.0)
        h_safe = max(h_mm, 1.0)
        svg_content = (
            f'<svg xmlns="http://www.w3.org/2000/svg" '
            f'width="{w_safe:.4f}mm" height="{h_safe:.4f}mm" '
            f'viewBox="0 0 {w_safe:.4f} {h_safe:.4f}">\n  '
            + "\n  ".join(paths)
            + "\n</svg>\n"
        )
        svg_path.write_text(svg_content, encoding="utf-8")

    @staticmethod
    def _render_clean_silhouette(
        items: List[Dict[str, Any]],
        out_path: Path,
        scale: float = 6.0,
        pad: int = 24,
    ) -> None:
        """Renderiza únicamente trazos sólidos de una vista para comparación limpia en inspect.compare_picture."""
        cmds: List[Tuple[Any, ...]] = []
        xs: List[float] = []
        ys: List[float] = []

        for pr in items:
            if pr["is_dash"]:
                continue
            for cmd in pr["cmds"]:
                if cmd[0] == "l":
                    _, x1, y1, x2, y2 = cmd
                    cmds.append(cmd)
                    xs.extend([x1, x2])
                    ys.extend([y1, y2])
                elif cmd[0] == "c":
                    _, pts_c = cmd
                    cmds.append(cmd)
                    xs.extend([pts_c[0][0], pts_c[3][0]])
                    ys.extend([pts_c[0][1], pts_c[3][1]])

        if not cmds or not xs or not ys:
            return

        x0, y0 = min(xs), min(ys)
        w = max(32, int(math.ceil((max(xs) - x0) * scale)) + 2 * pad)
        h = max(32, int(math.ceil((max(ys) - y0) * scale)) + 2 * pad)

        img = Image.new("RGB", (w, h), (255, 255, 255))
        draw_pil = ImageDraw.Draw(img)
        for cmd in cmds:
            if cmd[0] == "l":
                _, lx1, ly1, lx2, ly2 = cmd
                draw_pil.line(
                    [((lx1 - x0) * scale + pad, (ly1 - y0) * scale + pad),
                     ((lx2 - x0) * scale + pad, (ly2 - y0) * scale + pad)],
                    fill=(0, 0, 0),
                    width=3,
                )
            elif cmd[0] == "c":
                _, pts_c = cmd
                (cx1, cy1), (cx2, cy2), (cx3, cy3), (cx4, cy4) = pts_c
                poly = []
                for step in range(13):
                    t = step / 12.0
                    mt = 1.0 - t
                    bx = mt**3 * cx1 + 3 * mt**2 * t * cx2 + 3 * mt * t**2 * cx3 + t**3 * cx4
                    by = mt**3 * cy1 + 3 * mt**2 * t * cy2 + 3 * mt * t**2 * cy3 + t**3 * cy4
                    poly.append(((bx - x0) * scale + pad, (by - y0) * scale + pad))
                draw_pil.line(poly, fill=(0, 0, 0), width=3)

        img.save(out_path, format="PNG")

    @staticmethod
    def _calcular_resumen(
        lineas: List[LineaEvidencia],
        arcos: List[ArcoEvidencia],
        polilineas: List[PolilineaEvidencia],
        textos: List[TextoEvidencia],
        ancho_pagina_mm: float,
        alto_pagina_mm: float,
    ) -> ResumenCuantitativo:
        circulos = sum(1 for a in arcos if abs(a.angulo_fin - a.angulo_inicio) >= 359.0)
        return ResumenCuantitativo(
            total_lineas=len(lineas),
            total_arcos=len(arcos),
            total_circulos=circulos,
            total_polilineas=len(polilineas),
            total_textos=len(textos),
            bounding_box_min=Punto3D(x=0.0, y=0.0, z=0.0),
            bounding_box_max=Punto3D(x=round(ancho_pagina_mm, 2), y=round(alto_pagina_mm, 2), z=0.0),
            dimensiones_caja=Punto3D(x=round(ancho_pagina_mm, 2), y=round(alto_pagina_mm, 2), z=0.0),
            agujeros_estimados_conteo=circulos,
            espesores_detectados_aristas=[],
        )

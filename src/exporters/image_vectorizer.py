"""
Vectorizador local de imágenes raster a DXF (OpenCV + OCR opcional).
Convierte fotos o capturas de planos técnicos en contornos poligonales, perforaciones
y líneas internas exportadas a `<job_id>_vectorizado.dxf` + digest JSON compacto.
"""
from __future__ import annotations

import logging
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .vector_dxf_builder import VectorDXFPartResult, _ensure_layer, _setup_dxf_doc

logger = logging.getLogger("gravity.image_vectorizer")


def _extract_ocr_dimensions_and_mask(
    gray: np.ndarray,
) -> Tuple[List[float], List[Tuple[int, int, int, int]]]:
    """Lee posibles cotas numéricas con Tesseract (si está disponible) y devuelve cajas de texto."""
    cotas: List[float] = []
    boxes: List[Tuple[int, int, int, int]] = []
    try:
        import pytesseract

        data = pytesseract.image_to_data(
            gray,
            output_type=pytesseract.Output.DICT,
            config="--psm 11",
        )
        n = len(data.get("text", []))
        for i in range(n):
            txt = str(data["text"][i] or "").strip()
            if not txt:
                continue
            conf = float(data["conf"][i]) if str(data["conf"][i]).lstrip("-").isdigit() else -1.0
            x = int(data["left"][i])
            y = int(data["top"][i])
            w = int(data["width"][i])
            h = int(data["height"][i])
            if w <= 0 or h <= 0:
                continue
            if conf >= 30 and re.search(r"[A-Za-z0-9Øø]", txt):
                boxes.append((max(0, x - 2), max(0, y - 2), x + w + 2, y + h + 2))
            for m in re.findall(r"\b\d+(?:[.,]\d+)?\b", txt):
                try:
                    val = float(m.replace(",", "."))
                    if 10.0 <= val <= 5000.0:
                        cotas.append(val)
                except ValueError:
                    pass
    except Exception:
        # Tesseract binario no instalado o imagen sin texto legible: continúa vectorización pura OpenCV
        pass
    return cotas, boxes


def vectorize_image_to_dxf(
    image_path: Path,
    output_dir: Path,
    job_id: str,
    ocr_cotas_mm: Optional[List[float]] = None,
    scale_mm_per_px: Optional[float] = None,
) -> Tuple[Optional[VectorDXFPartResult], Optional[Dict[str, Any]]]:
    """
    Convierte una imagen técnica (PNG/JPG/JPEG) a un DXF limpio por capas mediante OpenCV:
    - `CONTORNO_EXTERIOR`: contornos exteriores poligonales simplificados.
    - `PERFORACIONES`: círculos detectados (circularidad + HoughCircles).
    - `LINEAS_INTERNAS`: líneas rectas internas (pliegues / aristas / nervios).
    """
    if not image_path.exists():
        return None, None

    try:
        raw_bytes = np.fromfile(str(image_path), dtype=np.uint8)
        bgr = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
    except Exception as exc:
        logger.warning(f"No se pudo decodificar imagen {image_path.name}: {exc}")
        return None, None

    if bgr is None or bgr.size == 0:
        return None, None

    orig_h, orig_w = bgr.shape[:2]
    max_side = max(orig_h, orig_w)
    resize_factor = 1.0
    if max_side > 2000:
        resize_factor = 2000.0 / float(max_side)
        bgr = cv2.resize(
            bgr,
            (max(1, int(round(orig_w * resize_factor))), max(1, int(round(orig_h * resize_factor)))),
            interpolation=cv2.INTER_AREA,
        )

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    img_h, img_w = gray.shape[:2]
    min_dim = min(img_h, img_w)

    ocr_found, text_boxes = _extract_ocr_dimensions_and_mask(gray)
    all_cotas = sorted({round(float(c), 2) for c in (list(ocr_cotas_mm or []) + ocr_found) if 10.0 <= float(c) <= 5000.0})

    blur = cv2.bilateralFilter(gray, 7, 50, 50)
    bw = cv2.adaptiveThreshold(
        blur,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        25,
        11,
    )

    # Ocultar cajas de texto OCR para que letras/cotas no ensucien los contornos mecánicos
    for x0, y0, x1, y1 in text_boxes:
        if (x1 - x0) < 0.35 * img_w and (y1 - y0) < 0.25 * img_h:
            bw[y0:min(img_h, y1), x0:min(img_w, x1)] = 0

    kernel = np.ones((3, 3), np.uint8)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, kernel, iterations=1)

    contours, hierarchy = cv2.findContours(bw, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    hier = hierarchy[0] if hierarchy is not None and len(hierarchy) > 0 else None

    hole_px: List[Tuple[float, float, float]] = []
    contour_polys_px: List[Tuple[float, List[Tuple[float, float]]]] = []

    def _add_hole(hx: float, hy: float, hr: float) -> None:
        if hr < 3.5 or hr > 0.25 * min_dim:
            return
        if all(math.hypot(hx - ex, hy - ey) > max(6.0, 0.45 * er) for ex, ey, er in hole_px):
            hole_px.append((hx, hy, hr))

    min_contour_area = max(140.0, 0.0012 * img_w * img_h)
    for idx, cnt in enumerate(contours):
        area = float(cv2.contourArea(cnt))
        if area < 20.0:
            continue
        x, y, cw, ch = cv2.boundingRect(cnt)
        # Ignorar el marco exterior del papel si abarca casi toda la imagen
        if cw >= 0.92 * img_w and ch >= 0.92 * img_h:
            continue

        perim = float(cv2.arcLength(cnt, True))
        if perim <= 1.0:
            continue
        circularity = (4.0 * math.pi * area) / (perim * perim)
        has_parent = bool(hier is not None and idx < len(hier) and hier[idx][3] >= 0)

        if (
            circularity >= 0.72
            and area >= 28.0
            and max(cw, ch) <= 0.40 * min_dim
            and (has_parent or circularity >= 0.80)
        ):
            (cx, cy), r_enc = cv2.minEnclosingCircle(cnt)
            r_eq = math.sqrt(area / math.pi)
            if abs(r_enc - r_eq) <= max(3.5, 0.35 * r_eq):
                _add_hole(float(cx), float(cy), float(r_eq))
                continue

        if area >= min_contour_area:
            eps = max(1.5, 0.012 * perim)
            approx = cv2.approxPolyDP(cnt, eps, True)
            pts = [(float(pt[0][0]), float(pt[0][1])) for pt in approx]
            if len(pts) >= 3:
                contour_polys_px.append((area, pts))

    # Complemento HoughCircles sobre imagen suavizada
    try:
        hc = cv2.HoughCircles(
            blur,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=max(14.0, min_dim * 0.04),
            param1=100,
            param2=32,
            minRadius=4,
            maxRadius=max(8, min_dim // 7),
        )
        if hc is not None:
            for hx, hy, hr in np.asarray(hc).reshape(-1, 3)[:32]:
                _add_hole(float(hx), float(hy), float(hr))
    except Exception:
        pass

    contour_polys_px.sort(key=lambda t: -t[0])
    top_contours = [pts for _, pts in contour_polys_px[:12]]

    lines_px: List[Tuple[float, float, float, float]] = []
    raw_lines = cv2.HoughLinesP(
        bw,
        1.0,
        np.pi / 180.0,
        threshold=max(32, min_dim // 18),
        minLineLength=max(18, min_dim // 24),
        maxLineGap=8,
    )
    if raw_lines is not None:
        for seg in np.asarray(raw_lines).reshape(-1, 4)[:64]:
            lx1, ly1, lx2, ly2 = [float(v) for v in seg]
            lines_px.append((lx1, ly1, lx2, ly2))

    # Calcular bounding box unificado en píxeles para normalizar a (0, 0)
    all_pts: List[Tuple[float, float]] = [pt for poly in top_contours for pt in poly]
    if not all_pts and lines_px:
        for x1, y1, x2, y2 in lines_px:
            all_pts.extend([(x1, y1), (x2, y2)])
    if not all_pts:
        return None, None

    bx0 = min(p[0] for p in all_pts)
    by0 = min(p[1] for p in all_pts)
    bx1 = max(p[0] for p in all_pts)
    by1 = max(p[1] for p in all_pts)
    px_w = max(bx1 - bx0, 1.0)
    px_h = max(by1 - by0, 1.0)
    px_max = max(px_w, px_h)

    calibrated = False
    if scale_mm_per_px is not None and scale_mm_per_px > 0.0:
        mm_per_px = float(scale_mm_per_px) / resize_factor
        calibrated = True
    elif all_cotas:
        mm_per_px = max(all_cotas) / px_max
        calibrated = True
    else:
        mm_per_px = 0.25  # Referencia proporcional (~100 DPI) sin calibración absoluta confirmada

    def _to_mm(px_x: float, px_y: float) -> Tuple[float, float]:
        return round((px_x - bx0) * mm_per_px, 2), round((by1 - px_y) * mm_per_px, 2)

    output_dir.mkdir(parents=True, exist_ok=True)
    slug = job_id or image_path.stem
    dxf_path = output_dir / f"{slug}_vectorizado.dxf"
    doc = _setup_dxf_doc()
    msp = doc.modelspace()
    _ensure_layer(doc, "LINEAS_INTERNAS", color=4)

    cut_perim_mm = 0.0
    main_vertices_mm: List[List[float]] = []
    for idx_c, poly in enumerate(top_contours):
        pts_mm = [_to_mm(px, py) for px, py in poly]
        if len(pts_mm) >= 3:
            msp.add_lwpolyline(pts_mm, close=True, dxfattribs={"layer": "CONTORNO_EXTERIOR"})
            for k in range(len(pts_mm)):
                p_cur = pts_mm[k]
                p_nxt = pts_mm[(k + 1) % len(pts_mm)]
                cut_perim_mm += math.hypot(p_nxt[0] - p_cur[0], p_nxt[1] - p_cur[1])
            if idx_c == 0:
                main_vertices_mm = [[p[0], p[1]] for p in pts_mm[:24]]

    perfs_out: List[Dict[str, float]] = []
    for hx, hy, hr in hole_px[:32]:
        cx_mm, cy_mm = _to_mm(hx, hy)
        r_mm = round(hr * mm_per_px, 2)
        if r_mm >= 0.3:
            msp.add_circle((cx_mm, cy_mm), radius=r_mm, dxfattribs={"layer": "PERFORACIONES"})
            cut_perim_mm += 2.0 * math.pi * r_mm
            perfs_out.append({"x": cx_mm, "y": cy_mm, "d": round(2.0 * r_mm, 2)})

    for x1, y1, x2, y2 in lines_px[:48]:
        p1_m = _to_mm(x1, y1)
        p2_m = _to_mm(x2, y2)
        if math.hypot(p2_m[0] - p1_m[0], p2_m[1] - p1_m[1]) >= 1.0:
            msp.add_line(p1_m, p2_m, dxfattribs={"layer": "LINEAS_INTERNAS"})

    doc.saveas(str(dxf_path))

    w_mm = round(px_w * mm_per_px, 2)
    h_mm = round(px_h * mm_per_px, 2)
    largo = max(w_mm, h_mm)
    ancho = min(w_mm, h_mm)
    diams = sorted({p["d"] for p in perfs_out})

    notas = [
        (
            f"Vectorizado desde imagen con OpenCV (calibrado por cota máxima={max(all_cotas):g} mm)."
            if calibrated and all_cotas
            else (
                "Vectorizado desde imagen con OpenCV (escala explícita)."
                if calibrated
                else "Vectorizado desde imagen con OpenCV (escala proporcional sin cota absoluta)."
            )
        )
    ]

    part_res = VectorDXFPartResult(
        part_id=slug,
        nombre=image_path.stem,
        origen_ruta="imagen_vectorizada",
        dxf_corte_path=None,
        dxf_vistas_path=str(dxf_path),
        es_desarrollo_plano=False,
        escala_aplicada=round(mm_per_px, 4) if calibrated else 0.0,
        largo_mm=largo if calibrated else 0.0,
        ancho_mm=ancho if calibrated else 0.0,
        alto_mm=10.0,
        perimetro_corte_m=round(cut_perim_mm / 1000.0, 3) if calibrated else 0.0,
        area_envolvente_m2=round((largo * ancho) / 1_000_000.0, 4) if calibrated else 0.0,
        total_perforaciones=len(perfs_out),
        diametros_mm=diams,
        total_vistas_exportadas=len(top_contours),
        familia_estimada="chapa_metalica" if len(perfs_out) >= 2 else "solido_mecanizado",
        subtipo_estimado="imagen_vectorizada",
        notas=notas,
    )

    digest = {
        "origen": "imagen_vectorizada_opencv",
        "escala_calibrada": calibrated,
        "mm_por_pixel": round(mm_per_px, 5),
        "ancho_mm": w_mm if calibrated else None,
        "alto_mm": h_mm if calibrated else None,
        "cotas_ocr_detectadas": all_cotas[:20],
        "dxf_vectorizado_path": str(dxf_path),
        "total_contornos": len(top_contours),
        "perforaciones": perfs_out[:24],
        "diametros_unicos_mm": diams,
        "contorno_vertices_mm": main_vertices_mm[:24],
        "lineas_internas_count": len(lines_px),
    }
    return part_res, digest

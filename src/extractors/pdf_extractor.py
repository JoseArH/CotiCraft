from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional
import pymupdf as fitz
import pdfplumber

from ..models.evidencia import (
    ArcoEvidencia,
    DeteccionIsometrica,
    EvidenciaResult,
    LineaEvidencia,
    PolilineaEvidencia,
    Punto3D,
    ResumenCuantitativo,
    TextoEvidencia,
)


class PDFExtractor:
    """Extractor determinista para planos en formato PDF vectorial y con texto."""

    def __init__(self, file_path: str | Path, job_id: str = "pdf_job"):
        self.file_path = Path(file_path)
        self.job_id = job_id

    def extract(self, render_dpi: int = 300, output_dir: Optional[Path] = None) -> Tuple[EvidenciaResult, Path]:
        """Extrae evidencia vectorial y tipográfica, y renderiza la primera página a PNG de alta resolución."""
        doc = fitz.open(str(self.file_path))
        if len(doc) == 0:
            raise ValueError(f"El archivo PDF {self.file_path} está vacío.")

        page = doc[0]
        rect = page.rect
        pt_to_mm = 25.4 / 72.0  # factor estándar de conversión puntos PDF -> mm

        lineas: List[LineaEvidencia] = []
        arcos: List[ArcoEvidencia] = []
        polilineas: List[PolilineaEvidencia] = []
        textos: List[TextoEvidencia] = []

        # 1. Extracción de Texto Vectorial y Cajas Delimitadoras
        # get_text("words") devuelve (x0, y0, x1, y1, "palabra", block_no, line_no, word_no)
        palabras = page.get_text("words")
        for w in palabras:
            x0, y0, x1, y1, text, b_no, l_no, w_no = w
            clean_text = text.strip()
            if not clean_text:
                continue

            pos = Punto3D(x=round(x0 * pt_to_mm, 2), y=round((rect.height - y1) * pt_to_mm, 2), z=0.0)
            altura_mm = round((y1 - y0) * pt_to_mm, 2)

            textos.append(TextoEvidencia(
                texto=clean_text,
                posicion=pos,
                altura=altura_mm,
                rotacion=0.0,
                capa="PDF_TEXT",
                origen_extraccion="pdf_text"
            ))

        # 2. Extracción de Trazos Vectoriales (Líneas, Curvas y Rectángulos)
        drawings = page.get_drawings()
        for draw in drawings:
            items = draw.get("items", [])
            for item in items:
                tipo = item[0]
                if tipo == "l":  # Línea: ('l', Point(p1), Point(p2))
                    p1_pt, p2_pt = item[1], item[2]
                    p1 = Punto3D(x=round(p1_pt.x * pt_to_mm, 3), y=round((rect.height - p1_pt.y) * pt_to_mm, 3), z=0.0)
                    p2 = Punto3D(x=round(p2_pt.x * pt_to_mm, 3), y=round((rect.height - p2_pt.y) * pt_to_mm, 3), z=0.0)
                    dx = p2.x - p1.x
                    dy = p2.y - p1.y
                    length = math.hypot(dx, dy)
                    angle = (math.degrees(math.atan2(dy, dx)) % 180.0)
                    if length > 0.05:
                        lineas.append(LineaEvidencia(
                            inicio=p1,
                            fin=p2,
                            longitud=round(length, 3),
                            angulo_grados=round(angle, 1),
                            capa="PDF_VECTOR"
                        ))
                elif tipo == "re":  # Rectángulo: ('re', Rect)
                    r = item[1]
                    # Representar como 4 líneas
                    pts = [
                        (r.x0, r.y0), (r.x1, r.y0),
                        (r.x1, r.y1), (r.x0, r.y1)
                    ]
                    pts_3d = [Punto3D(x=round(px * pt_to_mm, 3), y=round((rect.height - py) * pt_to_mm, 3), z=0.0) for px, py in pts]
                    polilineas.append(PolilineaEvidencia(
                        puntos=pts_3d,
                        cerrada=True,
                        longitud_total=round(2.0 * (r.width + r.height) * pt_to_mm, 3),
                        es_aproximacion_circulo=False,
                        capa="PDF_RECT"
                    ))

        # 3. Renderizado de alta resolución a PNG
        out_folder = output_dir or self.file_path.parent
        out_folder.mkdir(parents=True, exist_ok=True)
        rendered_png_path = out_folder / f"{self.file_path.stem}_render_p1.png"
        pix = page.get_pixmap(dpi=render_dpi)
        pix.save(str(rendered_png_path))
        rect_w, rect_h = rect.width, rect.height
        doc.close()

        # 4. Cálculo de Resumen
        resumen = self._calcular_resumen(lineas, arcos, polilineas, textos, rect_w * pt_to_mm, rect_h * pt_to_mm)

        evidencia = EvidenciaResult(
            job_id=self.job_id,
            archivo_origen=self.file_path.name,
            tipo_archivo="pdf_vectorial",
            unidades="mm",
            capas_encontradas=["PDF_TEXT", "PDF_VECTOR", "PDF_RECT"],
            lineas=lineas,
            arcos=arcos,
            polilineas=polilineas,
            textos=textos,
            deteccion_isometrica=DeteccionIsometrica(es_isometrica=False, confianza=0.0),
            resumen=resumen,
            advertencias_extraccion=[]
        )

        return evidencia, rendered_png_path

    @staticmethod
    def _calcular_resumen(
        lineas: List[LineaEvidencia],
        arcos: List[ArcoEvidencia],
        polilineas: List[PolilineaEvidencia],
        textos: List[TextoEvidencia],
        ancho_pagina_mm: float,
        alto_pagina_mm: float,
    ) -> ResumenCuantitativo:
        return ResumenCuantitativo(
            total_lineas=len(lineas),
            total_arcos=len(arcos),
            total_circulos=len(arcos),
            total_polilineas=len(polilineas),
            total_textos=len(textos),
            bounding_box_min=Punto3D(x=0.0, y=0.0, z=0.0),
            bounding_box_max=Punto3D(x=round(ancho_pagina_mm, 2), y=round(alto_pagina_mm, 2), z=0.0),
            dimensiones_caja=Punto3D(x=round(ancho_pagina_mm, 2), y=round(alto_pagina_mm, 2), z=0.0),
            agujeros_estimados_conteo=0,
            espesores_detectados_aristas=[]
        )

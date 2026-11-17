from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional
from PIL import Image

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


class OCRExtractor:
    """Extractor para imágenes rasterizadas (PNG, JPG) utilizando análisis de imagen y OCR."""

    def __init__(self, file_path: str | Path, job_id: str = "ocr_job"):
        self.file_path = Path(file_path)
        self.job_id = job_id

    def extract(self) -> EvidenciaResult:
        with Image.open(self.file_path) as img:
            width, height = img.size
            format_name = img.format or "PNG"

        # Para imágenes puras sin OCR binario local (Tesseract no está instalado en este sistema),
        # extraemos metadatos básicos de dimensiones en píxeles
        # y dejamos el análisis fino de cotas al Agente de Percepción Visual multimodal.
        textos: List[TextoEvidencia] = []
        lineas: List[LineaEvidencia] = []

        resumen = ResumenCuantitativo(
            total_lineas=0,
            total_arcos=0,
            total_circulos=0,
            total_polilineas=0,
            total_textos=len(textos),
            bounding_box_min=Punto3D(x=0.0, y=0.0, z=0.0),
            bounding_box_max=Punto3D(x=float(width), y=float(height), z=0.0),
            dimensiones_caja=Punto3D(x=float(width), y=float(height), z=0.0),
            agujeros_estimados_conteo=0,
            espesores_detectados_aristas=[]
        )

        return EvidenciaResult(
            job_id=self.job_id,
            archivo_origen=self.file_path.name,
            tipo_archivo="raster_ocr",
            unidades="px",
            capas_encontradas=["IMAGE_RASTER"],
            lineas=lineas,
            arcos=[],
            polilineas=[],
            textos=textos,
            deteccion_isometrica=DeteccionIsometrica(es_isometrica=False, confianza=0.0),
            resumen=resumen,
            advertencias_extraccion=[
                f"Imagen rasterizada {format_name} de {width}x{height} píxeles. La extracción de cotas geométricas exactas es delegada al Agente de Percepción Visual."
            ]
        )

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple
from ..models.evidencia import EvidenciaResult
from .dxf_extractor import DXFExtractor
from .dwg_extractor import DWGExtractor
from .pdf_extractor import PDFExtractor
from .ocr_extractor import OCRExtractor


def extract_evidence(
    file_path: str | Path,
    job_id: str = "job",
    output_dir: Optional[Path] = None,
) -> Tuple[EvidenciaResult, Optional[Path]]:
    """Despacha la extracción determinista según la extensión del archivo de entrada.
    
    Retorna:
        Tuple[EvidenciaResult, Optional[Path]]: El resultado estructurado de evidencia y la ruta a
        una imagen renderizada (si el archivo de entrada era PDF o imagen).
    """
    path = Path(file_path)
    suffix = path.suffix.lower()

    if suffix == ".dxf":
        extractor = DXFExtractor(path, job_id=job_id)
        evidencia = extractor.extract()
        rendered_png = extractor.render_to_png(output_dir, evidencia=evidencia) if output_dir else None
        return evidencia, rendered_png

    elif suffix == ".dwg":
        extractor = DWGExtractor(path, job_id=job_id)
        return extractor.extract(output_dir=output_dir)

    elif suffix == ".pdf":
        extractor = PDFExtractor(path, job_id=job_id)
        evidencia, rendered_png = extractor.extract(output_dir=output_dir)
        return evidencia, rendered_png

    elif suffix in [".png", ".jpg", ".jpeg", ".tiff", ".bmp", ".webp"]:
        extractor = OCRExtractor(path, job_id=job_id)
        evidencia = extractor.extract(output_dir=output_dir)
        return evidencia, path

    else:
        raise ValueError(f"Extensión de archivo no soportada para extracción directa: {suffix}")


__all__ = [
    "extract_evidence",
    "DXFExtractor",
    "PDFExtractor",
    "OCRExtractor",
]

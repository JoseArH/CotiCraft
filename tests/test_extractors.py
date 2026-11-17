from pathlib import Path
import pytest
from src.extractors import extract_evidence, DXFExtractor, PDFExtractor, OCRExtractor
from src.models.evidencia import EvidenciaResult

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"


def test_dxf_extractor_camados():
    dxf_file = SAMPLES_DIR / "camados.dxf"
    assert dxf_file.exists()

    extractor = DXFExtractor(dxf_file, job_id="test_camados")
    evidencia = extractor.extract()

    assert isinstance(evidencia, EvidenciaResult)
    assert evidencia.tipo_archivo == "dxf"
    assert evidencia.resumen.total_lineas == 70
    assert evidencia.resumen.total_arcos == 35
    assert evidencia.resumen.total_polilineas == 12

    # Verificación de detección isométrica
    assert evidencia.deteccion_isometrica.es_isometrica is True
    assert evidencia.deteccion_isometrica.confianza >= 0.70
    assert 30.0 in evidencia.deteccion_isometrica.ejes_detectados
    assert 90.0 in evidencia.deteccion_isometrica.ejes_detectados
    assert 150.0 in evidencia.deteccion_isometrica.ejes_detectados

    # Verificación de espesor de aristas (líneas a 90° de 0.98 mm)
    assert 0.98 in evidencia.resumen.espesores_detectados_aristas

    # Verificación de agujeros circulares aproximados como elipses isométricas
    agujeros_poly = [p for p in evidencia.polilineas if p.es_aproximacion_circulo]
    assert len(agujeros_poly) == 6
    for h in agujeros_poly:
        assert h.diametro_equivalente == pytest.approx(5.0, abs=0.2)
        assert h.centro_estimado is not None


def test_pdf_extractor_guarda_seguridad(tmp_path):
    pdf_file = SAMPLES_DIR / "guarda_seguridad.pdf"
    assert pdf_file.exists()

    extractor = PDFExtractor(pdf_file, job_id="test_guarda")
    evidencia, rendered_png = extractor.extract(output_dir=tmp_path)

    assert isinstance(evidencia, EvidenciaResult)
    assert evidencia.tipo_archivo == "pdf_vectorial"
    assert len(evidencia.textos) > 0
    assert len(evidencia.lineas) > 0
    assert rendered_png is not None
    assert rendered_png.exists()

    # Verificar presencia de textos y números clave en el PDF
    textos_str = [t.texto for t in evidencia.textos]
    assert "36" in textos_str
    assert "40" in textos_str
    assert "78" in textos_str
    assert "77" in textos_str
    assert "14" in textos_str
    assert "135°" in textos_str or any("135" in t for t in textos_str)
    assert any("Guarda" in t for t in textos_str)
    assert any("Rolled" in t for t in textos_str)


def test_ocr_extractor_guarda_png():
    png_file = SAMPLES_DIR / "guarda_seguridad.png"
    assert png_file.exists()

    extractor = OCRExtractor(png_file, job_id="test_png")
    evidencia = extractor.extract()

    assert isinstance(evidencia, EvidenciaResult)
    assert evidencia.tipo_archivo == "raster_ocr"
    assert evidencia.resumen.dimensiones_caja.x > 0
    assert evidencia.resumen.dimensiones_caja.y > 0


def test_extract_evidence_dispatcher(tmp_path):
    dxf_ev, png_path = extract_evidence(SAMPLES_DIR / "camados.dxf", job_id="dispatch_dxf")
    assert dxf_ev.tipo_archivo == "dxf"
    assert png_path is None

    pdf_ev, rendered_png = extract_evidence(SAMPLES_DIR / "guarda_seguridad.pdf", job_id="dispatch_pdf", output_dir=tmp_path)
    assert pdf_ev.tipo_archivo == "pdf_vectorial"
    assert rendered_png.exists()

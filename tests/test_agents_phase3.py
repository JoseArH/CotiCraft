from pathlib import Path
import pytest
from src.agents import OrquestadorAgent
from src.config import settings

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"


def test_orquestador_process_cases(tmp_path, monkeypatch):
    from src.ai.quota_tracker import quota_tracker
    monkeypatch.setattr(settings, "active_model_choice", "deterministic:local")
    monkeypatch.setattr(quota_tracker, "sync_active_model", lambda **kw: None)
    orquestador = OrquestadorAgent(work_base_dir=tmp_path)

    # 1. Caso 1 - PDF sin IA activa: cero plantillas fijas -> error_sin_ia honesto
    pdf_res = orquestador.process_file(SAMPLES_DIR / "guarda_seguridad.pdf", job_id="test_pdf")
    assert pdf_res.model_spec.origen_interpretacion == "error_sin_ia"
    assert bool(pdf_res.model_spec.error_interpretacion)
    assert pdf_res.model_spec.nombre_pieza != "Guarda de seguridad para micros"
    assert pdf_res.model_spec.parametros == {}
    assert pdf_res.model_spec.cad_program is None

    # 2. Caso 1 - PNG sin IA activa: cero plantillas fijas -> error_sin_ia honesto
    png_res = orquestador.process_file(SAMPLES_DIR / "guarda_seguridad.png", job_id="test_png")
    assert png_res.model_spec.origen_interpretacion == "error_sin_ia"
    assert bool(png_res.model_spec.error_interpretacion)
    assert png_res.model_spec.nombre_pieza != "Guarda de seguridad para micros"
    assert png_res.model_spec.parametros == {}

    # 3. Caso 2 - DXF sin IA: cero plantillas fijas por nombre/pieza (solo respaldo genérico)
    dxf_res = orquestador.process_file(SAMPLES_DIR / "camados.dxf", job_id="test_dxf")
    assert dxf_res.model_spec.nombre_pieza != "Panel de chapa plegada binervada (camados)"
    assert dxf_res.model_spec.estrategia.subtipo_pieza != "chapa_plegada_nervada_contorno"
    assert "ANCHO" in dxf_res.model_spec.parametros
    assert "ALTO" in dxf_res.model_spec.parametros
    assert "ESPESOR" in dxf_res.model_spec.parametros

    # 4. Caso 3 - DXF Brida adicional
    brida_res = orquestador.process_file(SAMPLES_DIR / "brida.dxf", job_id="test_brida")
    assert brida_res.model_spec.material.tipo == "solido_mecanizado"
    assert len(brida_res.model_spec.operaciones) >= 1

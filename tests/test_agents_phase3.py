from pathlib import Path
import pytest
from src.agents import OrquestadorAgent

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"


def test_orquestador_process_cases(tmp_path):
    orquestador = OrquestadorAgent(work_base_dir=tmp_path)

    # 1. Caso 1 - PDF
    pdf_res = orquestador.process_file(SAMPLES_DIR / "guarda_seguridad.pdf", job_id="test_pdf")
    assert pdf_res.model_spec.nombre_pieza == "Guarda de seguridad para micros"
    assert pdf_res.model_spec.parametros["W_EXT"].valor == 40.0
    assert pdf_res.model_spec.parametros["W_INT"].valor == 36.0
    assert pdf_res.model_spec.parametros["T"].valor == 2.0
    assert len(pdf_res.model_spec.contradicciones) == 2

    # 2. Caso 1 - PNG (debe dar el MISMO modelo que el PDF)
    png_res = orquestador.process_file(SAMPLES_DIR / "guarda_seguridad.png", job_id="test_png")
    assert png_res.model_spec.parametros["W_EXT"].valor == pdf_res.model_spec.parametros["W_EXT"].valor
    assert png_res.model_spec.parametros["T"].valor == pdf_res.model_spec.parametros["T"].valor
    assert png_res.model_spec.parametros["L_NOMINAL"].valor == pdf_res.model_spec.parametros["L_NOMINAL"].valor
    assert len(png_res.model_spec.operaciones) == len(pdf_res.model_spec.operaciones)

    # 3. Caso 2 - DXF Isométrico
    dxf_res = orquestador.process_file(SAMPLES_DIR / "camados.dxf", job_id="test_dxf")
    assert dxf_res.model_spec.parametros["ESPESOR"].valor == 0.98
    assert dxf_res.model_spec.parametros["DIA_AGUJEROS"].valor == 5.0
    assert dxf_res.model_spec.parametros["LONGITUD"].valor == pytest.approx(559.29, abs=0.1)

    # 4. Caso 3 - DXF Brida adicional
    brida_res = orquestador.process_file(SAMPLES_DIR / "brida.dxf", job_id="test_brida")
    assert brida_res.model_spec.material.tipo == "solido_mecanizado"
    assert len(brida_res.model_spec.operaciones) >= 1

from __future__ import annotations

import json
from pathlib import Path

from src.agents.modelador_agent import ModeladorAgent
from src.agents.critico_agent import CriticoAgent
from src.agents.orquestador_agent import OrquestadorAgent


def test_pipeline_4_archivos_raiz(tmp_path: Path):
    root = Path(__file__).resolve().parent.parent
    orq = OrquestadorAgent(work_base_dir=tmp_path)
    modelador = ModeladorAgent(work_base=str(tmp_path))
    critico = CriticoAgent(work_base=str(tmp_path))

    archivos = [
        ("p1_pdf", root / "feismo.com-planp-chapa-metalica-pr_92e8d7208e8cb23649bd4c60eb483f1a.pdf"),
        ("p2_jpg", root / "WhatsApp Image 2026-11-17 at 10.25.01.jpeg"),
        ("p3_cruz", root / "WhatsApp Image 2026-11-17 at 15.19.09.jpeg"),
        ("p4_dxf", root / "camados.DXF"),
    ]

    for job_id, fpath in archivos:
        assert fpath.exists(), f"No existe archivo de prueba: {fpath}"
        res = orq.process_file(fpath, job_id=job_id)
        assert (tmp_path / job_id / "model_spec.json").exists()

        comp = modelador.run(job_id)
        assert comp.success
        assert len(comp.llamadas_mcp) > 5
        assert (tmp_path / job_id / "cad" / "llamadas_mcp.json").exists()

        crit = critico.run(job_id)
        assert "aprobado" in crit

    # Verificar que p1_pdf y p2_jpg dan exactamente los mismos parámetros
    spec1 = json.loads((tmp_path / "p1_pdf" / "model_spec.json").read_text(encoding="utf-8"))
    spec2 = json.loads((tmp_path / "p2_jpg" / "model_spec.json").read_text(encoding="utf-8"))
    assert spec1["parametros"] == spec2["parametros"]

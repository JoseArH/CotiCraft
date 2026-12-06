"""
Procesa por separado los 4 archivos de prueba dejados en la raíz del proyecto:
1. feismo.com-planp-chapa-metalica-pr_92e8d7208e8cb23649bd4c60eb483f1a.pdf
2. WhatsApp Image 2026-11-17 at 10.25.01.jpeg
3. WhatsApp Image 2026-11-17 at 15.19.09.jpeg
4. camados.DXF
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.agents.orquestador_agent import OrquestadorAgent
from src.agents.modelador_agent import ModeladorAgent
from src.agents.critico_agent import CriticoAgent

WORK_DIR = ROOT / "work"

CASOS = [
    ("prueba1_guarda_pdf", ROOT / "feismo.com-planp-chapa-metalica-pr_92e8d7208e8cb23649bd4c60eb483f1a.pdf"),
    ("prueba2_guarda_jpeg", ROOT / "WhatsApp Image 2026-11-17 at 10.25.01.jpeg"),
    ("prueba3_cubierta_cruz_jpeg", ROOT / "WhatsApp Image 2026-11-17 at 15.19.09.jpeg"),
    ("prueba4_camados_dxf", ROOT / "camados.DXF"),
]


def main():
    orq = OrquestadorAgent(work_base_dir=WORK_DIR)
    modelador = ModeladorAgent(work_base=str(WORK_DIR))
    critico = CriticoAgent(work_base=str(WORK_DIR))

    resumen_global = []

    for job_id, file_path in CASOS:
        print(f"\n{'=' * 68}")
        print(f"PROCESANDO CASO INDEPENDIENTE: {job_id}")
        print(f"Archivo: {file_path.name}")
        print(f"{'=' * 68}")

        # 1. Extracción + Percepción + Interpretación 3D
        job_res = orq.process_file(file_path=file_path, job_id=job_id)
        spec = job_res.model_spec

        # 2. Compilación y Modelado (Fase 4)
        comp_res = modelador.run(job_id=job_id)

        # 3. Crítico Visual (Fase 5)
        crit_res = critico.run(job_id=job_id, iteration=1)

        info = {
            "job_id": job_id,
            "archivo": file_path.name,
            "nombre_pieza": spec.nombre_pieza,
            "que_estoy_viendo": spec.estrategia.que_estoy_viendo,
            "familia_pieza": spec.estrategia.familia_pieza,
            "enfoque_modelado": spec.estrategia.enfoque_modelado,
            "tipo_material": spec.material.tipo,
            "num_parametros": len(spec.parametros),
            "parametros_clave": {k: v.valor for k, v in spec.parametros.items()},
            "num_operaciones": len(spec.operaciones),
            "contradicciones": [c.diferencia for c in spec.contradicciones],
            "ambiguedades": [a.descripcion for a in spec.ambiguedades],
            "modo_compilacion": comp_res.modo_ejecucion,
            "sheet_metal_verificado": comp_res.medidas.get("sheet_metal", False) if isinstance(comp_res.medidas, dict) else False,
            "total_llamadas_mcp": len(comp_res.llamadas_mcp),
            "critico_aprobado": crit_res["aprobado"],
        }
        resumen_global.append(info)

        print(f"  -> Pieza: {spec.nombre_pieza} ({spec.material.tipo})")
        print(f"  -> Parámetros ({len(spec.parametros)}): {info['parametros_clave']}")
        print(f"  -> Operaciones 3D: {len(spec.operaciones)} | Llamadas MCP generadas: {len(comp_res.llamadas_mcp)}")
        print(f"  -> Contradicciones detectadas: {len(spec.contradicciones)}")
        print(f"  -> Ambigüedades reportadas: {len(spec.ambiguedades)}")

    # Verificar equivalencia entre Prueba 1 (PDF) y Prueba 2 (JPEG del mismo plano)
    p1 = resumen_global[0]["parametros_clave"]
    p2 = resumen_global[1]["parametros_clave"]
    print(f"\nVerificación PDF == JPEG (Guarda de seguridad): {p1 == p2}")

    out_file = WORK_DIR / "resumen_4_archivos_raiz.json"
    out_file.write_text(json.dumps(resumen_global, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nResumen global guardado en: {out_file}")


if __name__ == "__main__":
    main()

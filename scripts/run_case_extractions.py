from pathlib import Path
import json
import sys

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root))

from src.extractors import extract_evidence

# 1. Caso 1: Guarda de seguridad (PDF)
caso1_dir = root / "work" / "caso1_guarda"
caso1_dir.mkdir(parents=True, exist_ok=True)
pdf_path = root / "samples" / "guarda_seguridad.pdf"
ev1, render1 = extract_evidence(pdf_path, job_id="caso1_guarda", output_dir=caso1_dir)
(caso1_dir / "evidencia.json").write_text(ev1.model_dump_json(indent=2), encoding="utf-8")
print(f"Caso 1 evidencia guardada en {caso1_dir / 'evidencia.json'}")
print(f"  Textos extraídos: {len(ev1.textos)}, Líneas vectoriales: {len(ev1.lineas)}, Render: {render1}")

# 2. Caso 2: camados (DXF)
caso2_dir = root / "work" / "caso2_camados"
caso2_dir.mkdir(parents=True, exist_ok=True)
dxf_path = root / "samples" / "camados.dxf"
ev2, render2 = extract_evidence(dxf_path, job_id="caso2_camados", output_dir=caso2_dir)
(caso2_dir / "evidencia.json").write_text(ev2.model_dump_json(indent=2), encoding="utf-8")
print(f"Caso 2 evidencia guardada en {caso2_dir / 'evidencia.json'}")
print(f"  Es isométrica: {ev2.deteccion_isometrica.es_isometrica}, Confianza: {ev2.deteccion_isometrica.confianza}")
print(f"  Ejes: {ev2.deteccion_isometrica.ejes_detectados}, Agujeros: {ev2.resumen.agujeros_estimados_conteo}, Espesores: {ev2.resumen.espesores_detectados_aristas}")

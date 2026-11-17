from pathlib import Path
import json
import sys

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root))

from src.agents import OrquestadorAgent

orquestador = OrquestadorAgent(work_base_dir=root / "work")

files = [
    ("samples/guarda_seguridad.pdf", "caso1_guarda_pdf", "Material Cool Rolled, chapa metálica"),
    ("samples/guarda_seguridad.png", "caso1_guarda_png", "Material Cool Rolled, chapa metálica"),
    ("samples/camados.dxf", "caso2_camados_dxf", "Dibujo isométrico de taller"),
    ("samples/brida.dxf", "caso3_brida_dxf", "Brida plana de montaje"),
]

print("=== INICIANDO EJECUCIÓN FASE 3 DE AGENTES ===")
results = []
for rel_path, job_id, specs in files:
    full_path = root / rel_path
    if not full_path.exists():
        print(f"Omitiendo {rel_path} (no existe)")
        continue
    print(f"\n--- Procesando {rel_path} (Job: {job_id}) ---")
    res = orquestador.process_file(full_path, user_specs=specs, job_id=job_id)
    print(f"  Evidencia: {res.evidencia.tipo_archivo} (textos: {len(res.evidencia.textos)}, líneas: {len(res.evidencia.lineas)})")
    if res.percepcion:
        print(f"  Percepción: {len(res.percepcion.vistas)} vistas, {len(res.percepcion.cotas)} cotas, {len(res.percepcion.inconsistencias_detectadas)} inconsistencias")
    print(f"  ModelSpec generado: {len(res.model_spec.parametros)} parámetros, {len(res.model_spec.operaciones)} operaciones")
    print(f"  Ambigüedades: {len(res.model_spec.ambiguedades)}, Supuestos: {len(res.model_spec.supuestos)}, Contradicciones: {len(res.model_spec.contradicciones)}")
    print(f"  Resumen guardado en: {res.resumen_interpretacion_path}")
    results.append(res)

# Comparar caso 1 PDF vs PNG: deben dar el MISMO modelo
print("\n=== VERIFICACIÓN DE EQUIVALENCIA CASO 1: PDF vs PNG ===")
pdf_res = next(r for r in results if r.job_id == "caso1_guarda_pdf")
png_res = next(r for r in results if r.job_id == "caso1_guarda_png")

pdf_params = {k: v.valor for k, v in pdf_res.model_spec.parametros.items()}
png_params = {k: v.valor for k, v in png_res.model_spec.parametros.items()}

print(f"Parámetros PDF: {pdf_params}")
print(f"Parámetros PNG: {png_params}")

coinciden = (pdf_params == png_params)
print(f"¿Los parámetros de PDF y PNG son exactamente iguales?: {coinciden}")
assert coinciden, "Los parámetros entre PDF y PNG del Caso 1 deben ser idénticos"
print("¡Verificación exitosa! Ambos archivos generan el MISMO modelo paramétrico.")

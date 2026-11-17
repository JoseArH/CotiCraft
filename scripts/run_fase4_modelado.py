"""
Fase 4 — Script de modelado.
Mueve los archivos nuevos a samples/, procesa cada uno por separado
y ejecuta el compilador en SolidCraft si está disponible.
"""
import sys
import os
import shutil
import json
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

WORK = ROOT / "work"
SAMPLES = ROOT / "samples"
SAMPLES.mkdir(exist_ok=True)

# Archivos nuevos en la raíz del workspace
EXTENSIONES = {".dxf", ".pdf", ".png", ".jpg", ".jpeg"}
nuevos = [f for f in ROOT.iterdir()
          if f.is_file() and f.suffix.lower() in EXTENSIONES]

print(f"\n{'='*60}")
print("  Anti-Lector v1 — Fase 4: Nuevos archivos + Modelado 3D")
print(f"{'='*60}\n")

if nuevos:
    print(f"Archivos nuevos detectados en la raíz ({len(nuevos)}):")
    for f in nuevos:
        print(f"  · {f.name} ({f.stat().st_size//1024} KB)")
    print()
else:
    print("No hay archivos nuevos en la raíz. Usando los existentes en samples/.\n")

# Copiar archivos nuevos a samples/
archivos_a_procesar = list(SAMPLES.glob("*"))
for nf in nuevos:
    dest = SAMPLES / nf.name
    if not dest.exists():
        shutil.copy2(str(nf), str(dest))
        print(f"  Copiado a samples/: {nf.name}")
    archivos_a_procesar.append(dest)

# Eliminar duplicados
archivos_a_procesar = list({f.name: f for f in archivos_a_procesar}.values())
print(f"\nTotal de archivos a procesar: {len(archivos_a_procesar)}")
for f in archivos_a_procesar:
    print(f"  · {f.name}")
print()

# Importar agentes
from src.agents.orquestador_agent import OrquestadorAgent
from src.agents.modelador_agent import ModeladorAgent
from src.compiler.solidcraft_client import SolidCraftClient

orq = OrquestadorAgent(work_base=str(WORK))
modelador = ModeladorAgent(work_base=str(WORK))
sc_client = SolidCraftClient()
sc_ok = sc_client.is_available()

print(f"SolidCraft disponible: {'✅ SI' if sc_ok else '❌ NO (modelado simulado)'}\n")

resultados = []

for archivo in archivos_a_procesar:
    if archivo.suffix.lower() not in EXTENSIONES:
        continue

    # Crear job_id único por archivo
    base = archivo.stem.replace(" ", "_").lower()
    # Reutilizar job existente si hay
    job_id = None
    for d in WORK.iterdir():
        if d.is_dir() and d.name.startswith(base):
            spec = d / "model_spec.json"
            if spec.exists():
                job_id = d.name
                print(f"[REUSANDO] Job existente: {job_id}")
                break

    if not job_id:
        import uuid
        job_id = f"{base}_{uuid.uuid4().hex[:5]}"

    print(f"\n{'─'*50}")
    print(f"  Archivo: {archivo.name}")
    print(f"  Job ID:  {job_id}")
    print(f"{'─'*50}")

    # Fase 2+3: Extracción + Interpretación
    job_dir = WORK / job_id
    spec_path = job_dir / "model_spec.json"

    if not spec_path.exists():
        print("  [Fases 2+3] Extrayendo e interpretando...")
        job_dir.mkdir(parents=True, exist_ok=True)
        inputs_dir = job_dir / "inputs"
        inputs_dir.mkdir(exist_ok=True)
        dest = inputs_dir / archivo.name
        if not dest.exists():
            shutil.copy2(str(archivo), str(dest))

        try:
            orq.process_file(str(dest), job_id=job_id)
            print(f"  ✅ Interpretación completada")
        except Exception as e:
            print(f"  ❌ Error en interpretación: {e}")
            resultados.append({"archivo": archivo.name, "job_id": job_id, "fase": "interpretacion", "error": str(e)})
            continue
    else:
        print("  [Fases 2+3] ✅ Ya interpretado (usando model_spec existente)")

    # Mostrar resumen
    resumen_path = job_dir / "resumen_interpretacion.md"
    if resumen_path.exists():
        lines = resumen_path.read_text(encoding="utf-8").splitlines()
        for ln in lines[:25]:
            print(f"    {ln}")
        if len(lines) > 25:
            print(f"    ... (+{len(lines)-25} líneas, ver {resumen_path})")

    # Fase 4: Modelado en SolidCraft
    print(f"\n  [Fase 4] Compilando modelo 3D...")
    try:
        comp = modelador.run(job_id)
        if comp.success:
            print(f"  ✅ Modelo generado")
            if comp.step_path:
                print(f"     STEP: {comp.step_path}")
            if comp.stl_path:
                print(f"     STL:  {comp.stl_path}")
            if comp.screenshots:
                print(f"     Renders: {list(comp.screenshots.keys())}")
            if comp.medidas:
                print(f"     Medidas: {comp.medidas}")
        else:
            print(f"  ⚠️  Compilación parcial:")
            for e in comp.errores:
                print(f"      · {e}")
            for a in comp.advertencias:
                print(f"      ⚠ {a}")
        resultados.append({
            "archivo": archivo.name,
            "job_id": job_id,
            "fase4_ok": comp.success,
            "errores": comp.errores,
            "advertencias": comp.advertencias,
            "step": comp.step_path,
            "stl": comp.stl_path,
        })
    except Exception as e:
        print(f"  ❌ Error en modelado: {e}")
        resultados.append({"archivo": archivo.name, "job_id": job_id, "fase": "modelado", "error": str(e)})

# Resumen final
print(f"\n\n{'='*60}")
print("  RESUMEN FASE 4")
print(f"{'='*60}")
for r in resultados:
    estado = "✅" if r.get("fase4_ok") else ("❌" if "error" in r else "⚠️")
    print(f"  {estado} {r['archivo']} → {r['job_id']}")
    if r.get("errores"):
        for e in r["errores"]:
            print(f"       ERROR: {e}")

# Guardar resumen
out = WORK / "fase4_resumen.json"
out.write_text(json.dumps(resultados, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"\nResumen guardado en: {out}")
print(f"\nPróximo paso: abrir http://127.0.0.1:8000 para ver los modelos")
print(f"  o ejecutar scripts\\launch.ps1 para lanzar la interfaz web\n")

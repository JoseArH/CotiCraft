"""
Anti-Lector v1 — Aplicación web FastAPI.
Interfaz local para cargar planos, ver interpretación, editar parámetros,
aprobar y ejecutar el modelado 3D en SolidCraft.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import time
import uuid
from pathlib import Path
from typing import Optional

from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("antilector.web")

# Rutas base
BASE_DIR = Path(__file__).parent.parent.parent
WORK_DIR = BASE_DIR / "work"
STATIC_DIR = Path(__file__).parent / "static"
TEMPLATES_DIR = Path(__file__).parent / "templates"
WORK_DIR.mkdir(exist_ok=True)

app = FastAPI(
    title="Anti-Lector v1",
    description="Convierte planos técnicos (DXF, PDF, imágenes) en modelos 3D paramétricos.",
    version="1.0.0",
)

# Montar archivos estáticos
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# ------------------------------------------------------------------ #
# ENDPOINTS PRINCIPALES
# ------------------------------------------------------------------ #

@app.get("/", response_class=HTMLResponse)
async def index():
    """Sirve la página principal."""
    html_path = TEMPLATES_DIR / "index.html"
    if html_path.exists():
        return HTMLResponse(html_path.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>Anti-Lector</h1><p>index.html no encontrado.</p>")


@app.get("/api/health")
async def health():
    """Estado del sistema y del proveedor de IA seleccionado."""
    from src.compiler.solidcraft_client import SolidCraftClient
    from src.config import settings, AVAILABLE_INTERPRETER_MODELS
    sc = SolidCraftClient()
    return {
        "status": "ok",
        "solidcraft_disponible": sc.is_available(),
        "trabajo_dir": str(WORK_DIR),
        "jobs_activos": len(list(WORK_DIR.iterdir())) if WORK_DIR.exists() else 0,
        "active_model": settings.active_model_choice,
        "gemini_key_ok": bool(settings.gemini_api_key),
        "openrouter_key_ok": bool(settings.openrouter_api_key),
        "models": AVAILABLE_INTERPRETER_MODELS,
    }


@app.get("/api/models")
async def list_models():
    """Retorna el catálogo de modelos disponibles para el selector del Top Bar."""
    from src.config import settings, AVAILABLE_INTERPRETER_MODELS
    return {
        "active_model": settings.active_model_choice,
        "gemini_key_ok": bool(settings.gemini_api_key),
        "openrouter_key_ok": bool(settings.openrouter_api_key),
        "models": AVAILABLE_INTERPRETER_MODELS,
    }


@app.post("/api/models/select")
async def select_model(payload: dict = Body(...)):
    """Cambia en caliente el modelo intérprete activo."""
    from src.config import settings
    choice_id = payload.get("model_id", "")
    try:
        selected = settings.set_active_choice(choice_id)
        logger.info(f"Modelo intérprete cambiado a: {choice_id}")
        return {"status": "ok", "active_model": choice_id, "selected": selected}
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/api/process")
async def process_file(
    file: UploadFile = File(...),
    especificaciones: str = Form(default=""),
    job_id: Optional[str] = Form(default=None),
    modelo_ia: Optional[str] = Form(default=None),
):
    """
    Acepta un archivo (DXF, PDF, PNG, JPEG, JPG) y texto de especificaciones.
    Lanza el pipeline de agentes (extracción → percepción → interpretación).
    Retorna el job_id y el resumen de interpretación.
    """
    # Crear job_id único
    if not job_id:
        base = Path(file.filename).stem.replace(" ", "_").lower()
        job_id = f"{base}_{uuid.uuid4().hex[:6]}"

    job_dir = WORK_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    inputs_dir = job_dir / "inputs"
    inputs_dir.mkdir(exist_ok=True)

    # Guardar archivo y cerrar el handle de subida inmediatamente
    ext = Path(file.filename).suffix.lower()
    input_path = inputs_dir / file.filename
    content = await file.read()
    await file.close()
    input_path.write_bytes(content)
    logger.info(f"Archivo recibido: {file.filename} → {input_path}")

    # Guardar especificaciones
    if especificaciones:
        (job_dir / "especificaciones.txt").write_text(
            especificaciones, encoding="utf-8"
        )

    # Ejecutar pipeline de agentes (Fases 2, 3)
    try:
        import sys
        sys.path.insert(0, str(BASE_DIR))
        from src.config import settings
        if modelo_ia:
            try:
                settings.set_active_choice(modelo_ia)
            except ValueError:
                pass
        from src.agents.orquestador_agent import OrquestadorAgent

        orq = OrquestadorAgent(work_base=str(WORK_DIR))
        result = orq.process_file(
            file_path=str(input_path),
            user_specs=especificaciones,
            job_id=job_id,
        )

        resumen_path = job_dir / "resumen_interpretacion.md"
        resumen = resumen_path.read_text(encoding="utf-8") if resumen_path.exists() else ""

        # Cargar model_spec para devolver parámetros editables
        spec_path = job_dir / "model_spec.json"
        parametros = {}
        ambiguedades = []
        suposiciones = []
        contradicciones = []
        nombre_pieza = job_id
        tipo_mat = "generico"
        if spec_path.exists():
            spec = json.loads(spec_path.read_text(encoding="utf-8"))
            parametros = spec.get("parametros", {})
            ambiguedades = spec.get("ambiguedades", [])
            suposiciones = spec.get("supuestos", spec.get("suposiciones", []))
            contradicciones = spec.get("contradicciones", [])
            nombre_pieza = spec.get("nombre_pieza", job_id)
            tipo_mat = spec.get("material", {}).get("tipo", "generico")

        return JSONResponse({
            "job_id": job_id,
            "nombre_pieza": nombre_pieza,
            "tipo": tipo_mat,
            "estado": "interpretado",
            "resumen": resumen,
            "parametros": parametros,
            "ambiguedades": ambiguedades,
            "suposiciones": suposiciones,
            "contradicciones": contradicciones,
            "archivo": file.filename,
        })

    except Exception as e:
        logger.exception(f"Error procesando {file.filename}")
        return JSONResponse(
            {"job_id": job_id, "estado": "error", "error": str(e)},
            status_code=500,
        )


@app.get("/api/jobs/{job_id}")
async def get_job(job_id: str):
    """Retorna el estado y datos de un job."""
    job_dir = WORK_DIR / job_id
    if not job_dir.exists():
        raise HTTPException(404, f"Job {job_id} no encontrado")

    result = {"job_id": job_id}

    # Resumen de interpretación
    rp = job_dir / "resumen_interpretacion.md"
    result["resumen"] = rp.read_text(encoding="utf-8") if rp.exists() else ""

    # model_spec
    sp = job_dir / "model_spec.json"
    if sp.exists():
        spec = json.loads(sp.read_text(encoding="utf-8"))
        result["nombre_pieza"] = spec.get("nombre_pieza", job_id)
        result["parametros"] = spec.get("parametros", {})
        result["ambiguedades"] = spec.get("ambiguedades", [])
        result["suposiciones"] = spec.get("supuestos", spec.get("suposiciones", []))
        result["contradicciones"] = spec.get("contradicciones", [])
        result["tipo"] = spec.get("material", {}).get("tipo", "generico")

    # CAD resultado
    cad_dir = job_dir / "cad"
    result["cad"] = {}
    if cad_dir.exists():
        ejecucion = cad_dir / "ejecucion_cad.json"
        if ejecucion.exists():
            result["cad"] = json.loads(ejecucion.read_text(encoding="utf-8"))

        # Renders disponibles
        renders = {}
        for vista in ["isometric", "front", "top", "left"]:
            rp2 = cad_dir / f"render_{vista}.png"
            if rp2.exists():
                renders[vista] = f"/api/jobs/{job_id}/files/cad/render_{vista}.png"
        result["renders"] = renders

        # STEP/STL
        step = list(cad_dir.glob("*.step"))
        stl = list(cad_dir.glob("*.stl"))
        if step:
            result["step_url"] = f"/api/jobs/{job_id}/files/cad/{step[0].name}"
        if stl:
            result["stl_url"] = f"/api/jobs/{job_id}/files/cad/{stl[0].name}"

    # Informe del crítico
    critico_files = sorted(cad_dir.glob("critico_iter*.json")) if cad_dir.exists() else []
    if critico_files:
        last_critico = critico_files[-1]
        result["critico"] = json.loads(last_critico.read_text(encoding="utf-8"))

    return JSONResponse(result)


@app.post("/api/jobs/{job_id}/approve")
async def approve_job(job_id: str, parametros_editados: dict = None):
    """
    El usuario aprueba la interpretación (con posibles ediciones de parámetros).
    Lanza el Modelador (Fase 4) y el Crítico (Fase 5).
    """
    job_dir = WORK_DIR / job_id
    if not job_dir.exists():
        raise HTTPException(404, f"Job {job_id} no encontrado")

    spec_path = job_dir / "model_spec.json"
    if not spec_path.exists():
        raise HTTPException(400, "model_spec.json no existe aún")

    # Aplicar ediciones del usuario
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    if parametros_editados:
        for nombre, datos in parametros_editados.items():
            if nombre in spec["parametros"]:
                spec["parametros"][nombre]["valor"] = datos.get("valor",
                    spec["parametros"][nombre]["valor"])
                spec["parametros"][nombre]["origen"] = "usuario"
                spec["parametros"][nombre]["confianza"] = 1.0
        spec_path.write_text(json.dumps(spec, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info(f"Parámetros editados por usuario: {list(parametros_editados.keys())}")

    # Ejecutar Modelador
    import sys
    sys.path.insert(0, str(BASE_DIR))
    from src.agents.modelador_agent import ModeladorAgent
    from src.agents.critico_agent import CriticoAgent, MAX_ITER

    modelador = ModeladorAgent(work_base=str(WORK_DIR))
    critico = CriticoAgent(work_base=str(WORK_DIR))

    # Bucle de modelado + crítica (hasta MAX_ITER iteraciones)
    for iteracion in range(1, MAX_ITER + 1):
        logger.info(f"[Approve] Iteración {iteracion}/{MAX_ITER} para {job_id}")

        # Compilar
        try:
            comp_result = modelador.run(job_id)
        except Exception as e:
            return JSONResponse({"error": str(e), "fase": "modelado"}, status_code=500)

        if not comp_result.success:
            return JSONResponse({
                "estado": "error_compilacion",
                "job_id": job_id,
                "errores": comp_result.errores,
                "advertencias": comp_result.advertencias,
            })

        # Crítica
        informe = critico.run(job_id, iteration=iteracion)

        if informe["aprobado"]:
            return JSONResponse({
                "estado": "aprobado",
                "job_id": job_id,
                "iteracion": iteracion,
                "step_url": f"/api/jobs/{job_id}/files/cad/{job_id}.step" if comp_result.step_path else None,
                "stl_url": f"/api/jobs/{job_id}/files/cad/{job_id}.stl" if comp_result.stl_path else None,
                "renders": comp_result.screenshots,
                "medidas": comp_result.medidas,
            })

        # Si hay discrepancias y no es la última iteración, el Intérprete corrige
        if iteracion < MAX_ITER and informe.get("instrucciones_para_interprete"):
            logger.info(f"[Approve] Discrepancias detectadas. Intentando corrección...")
            try:
                from src.agents.interprete_agent import InterpreteAgent
                interprete = InterpreteAgent(work_base=str(WORK_DIR))
                interprete.apply_corrections(job_id, informe["instrucciones_para_interprete"])
            except Exception as e:
                logger.warning(f"Corrección automática falló: {e}")
                break

    # Si llegamos aquí, se agotaron las iteraciones
    return JSONResponse({
        "estado": "max_iteraciones_alcanzadas",
        "job_id": job_id,
        "mensaje": "Se alcanzó el máximo de iteraciones de corrección. Revise manualmente.",
        "ultimo_informe": informe,
    })


@app.get("/api/jobs/{job_id}/files/{filepath:path}")
async def get_job_file(job_id: str, filepath: str):
    """Sirve archivos generados por el job (renders, STEP, STL, etc.)."""
    job_dir = WORK_DIR / job_id
    file_path = job_dir / filepath
    if not file_path.exists():
        raise HTTPException(404, f"Archivo {filepath} no encontrado en job {job_id}")
    return FileResponse(str(file_path))


@app.get("/api/jobs")
async def list_jobs():
    """Lista todos los jobs disponibles."""
    jobs = []
    if WORK_DIR.exists():
        for d in sorted(WORK_DIR.iterdir()):
            if d.is_dir():
                info = {"job_id": d.name}
                sp = d / "model_spec.json"
                if sp.exists():
                    spec = json.loads(sp.read_text(encoding="utf-8"))
                    info["nombre"] = spec.get("nombre_pieza", d.name)
                    info["tipo"] = spec.get("material", {}).get("tipo", "generico")
                cad = d / "cad" / "ejecucion_cad.json"
                info["modelado"] = cad.exists()
                jobs.append(info)
    return JSONResponse({"jobs": jobs})


@app.delete("/api/jobs/{job_id}")
async def delete_job(job_id: str):
    """Elimina un job (requiere confirmación explícita)."""
    job_dir = WORK_DIR / job_id
    if not job_dir.exists():
        raise HTTPException(404, f"Job {job_id} no encontrado")
    shutil.rmtree(job_dir)
    return JSONResponse({"eliminado": job_id})


# ------------------------------------------------------------------ #
# ENDPOINT PARA PROCESAR ARCHIVOS NUEVOS (raíz del workspace)
# ------------------------------------------------------------------ #

@app.post("/api/process-new-files")
async def process_new_files():
    """
    Busca archivos nuevos en la raíz del workspace (DXF, PDF, JPEG, PNG)
    que aún no tienen job, los copia a samples/ y los procesa.
    """
    extensiones = {".dxf", ".pdf", ".png", ".jpg", ".jpeg"}
    archivos_nuevos = []
    for f in BASE_DIR.iterdir():
        if f.is_file() and f.suffix.lower() in extensiones:
            archivos_nuevos.append(f)

    if not archivos_nuevos:
        return JSONResponse({"mensaje": "No hay archivos nuevos en la raíz", "procesados": []})

    import sys
    sys.path.insert(0, str(BASE_DIR))
    from src.agents.orquestador_agent import OrquestadorAgent
    orq = OrquestadorAgent(work_base=str(WORK_DIR))

    procesados = []
    for f in archivos_nuevos:
        job_id = f.stem.replace(" ", "_").lower() + "_" + uuid.uuid4().hex[:4]
        job_dir = WORK_DIR / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        inputs_dir = job_dir / "inputs"
        inputs_dir.mkdir(exist_ok=True)
        dest = inputs_dir / f.name
        shutil.copy2(str(f), str(dest))

        try:
            orq.process_file(str(dest), job_id=job_id)
            procesados.append({"archivo": f.name, "job_id": job_id, "estado": "ok"})
        except Exception as e:
            procesados.append({"archivo": f.name, "job_id": job_id, "estado": "error", "error": str(e)})

    return JSONResponse({"procesados": procesados})

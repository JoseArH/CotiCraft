# Módulo Web (`src/web`)

Interfaz local FastAPI en español para cargar planos (DXF, PDF, PNG, JPEG), añadir especificaciones escritas, inspeccionar y editar parámetros interpretados, confirmar ambigüedades y ejecutar la construcción 3D y verificación del Crítico Visual.

- `app.py`: Servidor FastAPI con endpoints `/api/health`, `/api/process`, `/api/jobs`, `/api/jobs/{job_id}/approve`.
- `templates/index.html`: Interfaz web interactiva con pestañas de Resumen, Parámetros editables, Ambigüedades y Modelo 3D (descarga STEP/STL y capturas).

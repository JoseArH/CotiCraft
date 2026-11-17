# Agentes del Sistema Anti-Lector (Capa B)

Este directorio contiene la definición formal de los roles y prompts de los 6 agentes de inteligencia artificial y metrología que operan en la **Capa B (Ejecución)** del sistema.

## Catálogo de Agentes

| N° | Agente | Archivo | Responsabilidad Principal | Entrada Principal | Salida Principal |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **1** | **Orquestador** | [`1_orquestador.md`](file:///c:/Users/josei/Desktop/anti%20lector%20v1/agents/1_orquestador.md) | Control de flujo, ciclo de vida de jobs, persistencia en disco e interacción con el usuario. | Archivos del plano y especificaciones | Control de job y respuestas al usuario |
| **2** | **Percepción** | [`2_percepcion.md`](file:///c:/Users/josei/Desktop/anti%20lector%20v1/agents/2_percepcion.md) | Análisis visual multimodal: vistas ortogonales/isométrica, cotas, rótulo y relaciones geométricas. | Imágenes rasterizadas o páginas PDF | `percepcion.json` |
| **3** | **Analista CAD** | [`3_analista_cad.md`](file:///c:/Users/josei/Desktop/anti%20lector%20v1/agents/3_analista_cad.md) | Extracción matemática exacta (`ezdxf`, `PyMuPDF`, OCR) e inversión de proyecciones isométricas. | Archivos DXF / PDF vectorial | `evidencia.json` |
| **4** | **Intérprete 3D** | [`4_interprete_3d.md`](file:///c:/Users/josei/Desktop/anti%20lector%20v1/agents/4_interprete_3d.md) | Fusión de fuentes con reglas de prioridad, resolución de inconsistencias y secuencia de fabricación. | `percepcion.json` + `evidencia.json` + usuario | `model_spec.json` |
| **5** | **Modelador** | [`5_modelador.md`](file:///c:/Users/josei/Desktop/anti%20lector%20v1/agents/5_modelador.md) | Compilación determinista de `model_spec.json` a llamadas socket/MCP en SolidCraft / CADCraft. | `model_spec.json` | Modelo 3D (`.sc`, `.step`, `.stl`) |
| **6** | **Crítico Visual** | [`6_critico_visual.md`](file:///c:/Users/josei/Desktop/anti%20lector%20v1/agents/6_critico_visual.md) | Metrología dimensional ($\pm 0.1\text{ mm}$), capturas de render y bucle de corrección (máx 5 iters). | Renders 3D + mediciones CAD vs plano original | `critico.json` |

## Principio de Aislamiento
Cada agente se ejecuta en pasadas independientes con **contexto limpio**. No comparten memoria de sesión volátil; toda la información se transfiere a través de los archivos estructurados en `/work/<job_id>/`.

# Módulo Compiler (`src/compiler`)

Traduce de forma determinista el árbol paramétrico `model_spec.json` a llamadas del servidor de control de SolidCraft (`127.0.0.1:27878`).

- `solidcraft_client.py`: Cliente TCP JSON-Lines con lectura automática del token en `%LOCALAPPDATA%\SolidCraft\control\27878.token`.
- `model_compiler.py`: Compilador paramétrico para chapa metálica (`sheet.manage_rules`, `sheet.flange`, `sheet.cut`, `solid.hole`) y sólidos mecanizados (`solid.extrude`, `solid.hole`, `solid.fillet`). Registra todas las llamadas en `work/<job_id>/cad/llamadas_mcp.json`.

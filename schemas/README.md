# Esquemas de Datos del Sistema Anti-Lector

Este directorio contiene las definiciones formales en formato JSON Schema de los contratos de comunicación entre los agentes del sistema.

## Contratos y Ciclo de Datos

```
[Plano DXF/PDF/Imagen] + [Especificaciones del Usuario]
       │                          │
       ▼                          ▼
┌──────────────────┐       ┌───────────────────────┐
│ Agente Visión    │       │ Agente Analista CAD   │
└────────┬─────────┘       └───────────┬───────────┘
         │                             │
         ▼                             ▼
  percepcion.json               evidencia.json
  (percepcion.schema.json)      (evidencia.schema.json)
         │                             │
         └──────────────┬──────────────┘
                        ▼
             ┌─────────────────────┐
             │ Agente Intérprete 3D│
             └──────────┬──────────┘
                        ▼
                 model_spec.json
             (model_spec.schema.json)
                        │
                        ▼  (Validación del Usuario Humano)
             ┌─────────────────────┐
             │ Agente Modelador MCP│
             └──────────┬──────────┘
                        ▼
               SolidCraft / CADCraft
                        │
                        ▼
             ┌─────────────────────┐
             │Agente Crítico Visual│
             └──────────┬──────────┘
                        ▼
                   critico.json
               (critico.schema.json)
                        │
             [¿Discrepancias > 0.1mm?]
               ├── SI ──> Corrige Intérprete (máx 5)
               └── NO ──> Modelo Aprobado (STEP / STL)
```

## Descripción de Esquemas

1. **`percepcion.schema.json`**:
   - Producido por el **Agente de Percepción**.
   - Contiene la descomposición visual de vistas ortogonales/isométricas con bounding boxes normalizados, rotación, cotas visuales asociadas a elementos geométricos, cuadro de rotulación (título, material, escala) y advertencias de inconsistencias visuales.

2. **`evidencia.schema.json`**:
   - Producido por el **Agente Analista de Datos CAD**.
   - Contiene evidencia geométrica y numérica verificable: líneas, arcos, polilíneas, textos exactos, conteos y detección axonométrica isométrica (ejes $90^\circ/\pm 30^\circ$, factores de escala y propuesta de matriz de inversión).

3. **`model_spec.schema.json`**:
   - Producido por el **Agente Intérprete 3D**.
   - Es el árbol paramétrico intermedio legible y editable por humanos. Define unidades, sistema de coordenadas, material/reglas de chapa, parámetros nombrados con origen y confianza, lista ordenada de operaciones (`sketch`, `extrusion`, `doblez`, `pestana`, `agujero`, `corte`, `patron`, `redondeo`), lista explícita de ambigüedades y supuestos, y contradicciones detectadas.

4. **`critico.schema.json`**:
   - Producido por el **Agente Crítico Visual y Dimensional**.
   - Evalúa el modelo 3D generado comparando capturas de render con los recortes del plano, bounding box exacto, posiciones de agujeros y desviaciones numéricas frente a una tolerancia estricta de $\pm 0.1\text{ mm}$.

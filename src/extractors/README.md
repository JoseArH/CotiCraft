# Módulo de Extractores Deterministas (`src/extractors`)

Este módulo proporciona los extractores numéricos y vectoriales deterministas que alimentan al **Agente Analista de Datos CAD** y proporcionan la base de evidencia verificable para el sistema.

## Extractores Disponibles

1. **`dxf_extractor.py` (`DXFExtractor`)**:
   - Lee archivos DXF utilizando `ezdxf`.
   - Extrae primitivas geométricas: `LINE`, `ARC`, `CIRCLE`, `LWPOLYLINE`, `POLYLINE`, `TEXT`, `MTEXT`, `DIMENSION`.
   - **Detección e inversión isométrica**:
     - Analiza la distribución de ángulos de los segmentos (módulo $180^\circ$).
     - Identifica dibujos axonométricos isométricos en $90^\circ$ y $\pm 30^\circ$ ($30^\circ$ y $150^\circ$).
     - Detecta aristas de espesor en líneas verticales uniformes (ej. $0.98\text{ mm}$ en `camados.dxf`).
     - Detecta polilíneas que aproximan círculos o elipses isométricas (e.g. 17 vértices espaciados con ancho de $5.00\text{ mm}$).
     - Propone la matriz y fórmula de inversión de coordenadas $(u, v)_{\text{iso}} \rightarrow (X, Y, Z)_{\text{3D}}$.

2. **`pdf_extractor.py` (`PDFExtractor`)**:
   - Analiza planos técnicos en formato PDF con `PyMuPDF` (`fitz`) y `pdfplumber`.
   - Extrae palabras y textos vectoriales con sus coordenadas y alturas en milímetros.
   - Extrae los trazos vectoriales (líneas, rectángulos y contornos de dibujo).
   - Genera automáticamente un render de alta resolución a 300 DPI (`*_render_p1.png`) para el Agente de Percepción Visual.

3. **`ocr_extractor.py` (`OCRExtractor`)**:
   - Maneja imágenes puras (PNG, JPG) inspeccionando formato, dimensiones de píxeles y canalizando hacia el análisis de visión multimodal.

4. **`extract_evidence(...)`**:
   - Despachador unificado que enruta automáticamente según la extensión del archivo.

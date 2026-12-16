# Benchmark Aislado de IAs Gratuitas (>200 usos/día) sobre `amarikka.jpg`

- **Objetivo**: Evaluar, sin modificar ni una sola línea del código productivo de CotiCraft (`src/`, `config/`, `work/`, `logs/`), qué modelo o combinación de modelos gratuitos (>200 usos diarios) se acerca más a la calidad de **Google Gemini 3.7 Flash** dibujando la pieza de chapa metálica `amarikka.jpg` en SolidCraft.
- **Referencia base (Gemini 3.7 Flash)**: [`work/amarikka_1a9f12/cad/render_collage_2x2.png`](file:///C:/Users/Lenovo/Desktop/CotiCraft/work/amarikka_1a9f12/cad/render_collage_2x2.png) y [`plan_constructivo.json`](file:///C:/Users/Lenovo/Desktop/CotiCraft/work/amarikka_1a9f12/cad/plan_constructivo.json).
- **Nota de criterio**: Las celosías/louvers embutidos aún no están soportados en SolidCraft y **no penalizan** la evaluación.
- **Integridad del repositorio**: Verificado con `git status --short` → únicamente existe la carpeta aislada `free_ai_amarikka_lab/`.

---

## 1. Disponibilidad Real en Pre-flight (Modelos Gratuitos >200 RPD)

Prueba inicial con [`probe_models.py`](file:///C:/Users/Lenovo/Desktop/CotiCraft/free_ai_amarikka_lab/probe_models.py) ([`probe_results.json`](file:///C:/Users/Lenovo/Desktop/CotiCraft/free_ai_amarikka_lab/probe_results.json)):

| Proveedor | Modelo | Estado real | Límite / Observación |
|---|---|---|---|
| **Google Gemini (Gratis)** | `gemini:gemma-4-31b-it` | OK (18.55 s) | Visión activa; incluye razonamiento extenso en `text` si no se limita. |
| **Google Gemini (Gratis)** | `gemini:gemma-4-26b-a4b-it` | OK (7.41 s) | Visión activa; más rápido que 31B. |
| **SenseNova** | `sensenova:sensenova-6.8-flash` | OK (9.09 s) | 1500/5h, visión activa; sensible a ráfagas (`429 tpm/rpm` en Etapa 1a posterior). |
| **SenseNova** | `sensenova:sensenova-6.8-flash-lite` | OK (7.58 s) | 1500/5h, visión activa; emite razonamiento largo antes del JSON. |
| **SenseNova** | `sensenova:sensenova-u1.6-lite` | `404` | Modelo no encontrado en el endpoint. |
| **Mistral** | `mistral:ministral-14b-latest` | OK (2.05 s) | Visión activa: **2 RPM / 40,000 TPM**. |
| **Mistral** | `mistral:codestral-latest` | OK | Solo texto/código/JSON: **2 RPM / 40,000 TPM**. |
| **Mistral** | `mistral:ministral-8b-latest` | OK | **2 RPM / 40,000 TPM**. |
| **Mistral** | `mistral-medium-3-5`, `mistral-small-2603`, `magistral-medium-latest`, `mistral-medium-latest`, `mistral-small-latest`, `magistral-small-latest` | `429` | Todos devolvieron `x-ratelimit-limit-req-minute: 0` en el plan gratuito actual. |
| **OpenRouter (`:free`, máx. 2)** | `openrouter:nvidia/nemotron-3.5-super-vl:free` | OK (5.16 s) | Modelo #1 de OpenRouter; visión activa + razonamiento largo por defecto. |
| **OpenRouter (`:free`, máx. 2)** | `openrouter:nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free` | OK (3.30 s) | Modelo #2 de OpenRouter (reemplazó a `particle-ai/particle-1:free`, que devolvió `404`). |

---

## 2. Fase A — Flujo Directo `v4_direct` (Mismo método de 1 pasada que CotiCraft)

Se replicó el flujo exacto de `CadPipelineV4Agent` (5 vistas recortadas + system prompt completo con catálogo `solid_freeform` + JSON Schema de `SemanticCadSpec`, `timeout=160 s`). **Resultado: 0 / 11 lograron superar la Etapa 1** ([`step3_summary.json`](file:///C:/Users/Lenovo/Desktop/CotiCraft/free_ai_amarikka_lab/step3_summary.json)):

| Run ID | Modelo | Thinking | Etapa 1 | Modo de fallo |
|---|---|---|---|---|
| `s3_sensenova_68_flash_med` | `sensenova:sensenova-6.8-flash` | `medium` | Falló | `stage1:timeout` (160 s) |
| `s3_sensenova_68_flash_low` | `sensenova:sensenova-6.8-flash` | `low` | Falló | `stage1:reasoning_only_no_json` |
| `s3_sensenova_68_lite_med` | `sensenova:sensenova-6.8-flash-lite` | `medium` | Falló | `stage1:timeout` (160 s) |
| `s3_sensenova_68_lite_low` | `sensenova:sensenova-6.8-flash-lite` | `low` | Falló | `stage1:timeout` (160 s) |
| `s3_gemma4_31b_gemini` | `gemini:gemma-4-31b-it` | `medium` | Falló | `stage1:timeout` (160 s) |
| `s3_gemma4_26b_gemini` | `gemini:gemma-4-26b-a4b-it` | `medium` | Falló | `stage1:timeout` (160 s) |
| `s3_or_nemotron_super_med` | `openrouter:nvidia/nemotron-3.5-super-vl:free` | `medium` | Falló | `stage1:reasoning_only_no_json` |
| `s3_or_nemotron_super_low` | `openrouter:nvidia/nemotron-3.5-super-vl:free` | `low` | Falló | `stage1:reasoning_only_no_json` |
| `s3_or_nemotron_nano_med` | `openrouter:nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free` | `medium` | Falló | `stage1:reasoning_only_no_json` |
| `s3_or_nemotron_nano_low` | `openrouter:nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free` | `low` | Falló | `stage1:reasoning_only_no_json` |
| `s3_mistral_ministral14b` | `mistral:ministral-14b-latest` | `low` | Falló | `stage1:pydantic_error` (14 errores de esquema en `base_cutouts`) |

**Diagnóstico de la Fase A**: Ningún modelo gratuito soporta en una sola llamada recibir 5 imágenes + 6.8 KB de prompt (incluyendo catálogo `solid_freeform` no usado en chapa) + 8.1 KB de JSON Schema y generar ~900 líneas de `SemanticCadSpec` válido antes de agotar el timeout o el presupuesto de razonamiento.

---

## 3. Fase B — Flujo Desacoplado e Híbrido (`hybrid_decoupled` y variantes)

Para aislar dónde aporta valor cada IA gratuita, se dividió el proceso en:
- **Etapa 1a (Lector Visual)**: 1 imagen completa → reporte técnico en texto plano (sin JSON Schema).
- **Etapa 1b (Estructurador JSON)**: 0 imágenes + reporte técnico + prompt liviano solo de chapa metálica (`_SEMANTIC_SYSTEM_PROMPT`) → `SemanticCadSpec`.
- **Etapa 2**: Compilación determinista en SolidCraft.
- **Etapa 3**: Auditoría visual 2×2 (plano completo + collage 2×2).

Con este desacople, **5 / 6 combinaciones compilables lograron generar `.sc`, `.step`, `.stl`, `_flat.dxf` y renders 2×2 en SolidCraft** ([`step4_summary.json`](file:///C:/Users/Lenovo/Desktop/CotiCraft/free_ai_amarikka_lab/step4_summary.json)):

| Run ID | Lector (1a) | Estructurador (1b) | Auditor (3) | Tiempos (1a / 1b / Audit) | Compila | BBox (mm) | Score /100 | Veredicto visual real |
|---|---|---|---|---|---|---|---|---|
| **Ref. Gemini 3.7** | `gemini_paid:gemini-3.7-flash` (v4 directo) | — | `gemini-3.7-flash` | — | **Sí** | ~`800×611×350` | **~100** | Bandeja completa fiel: 2 paredes 170 mm + 2 paredes 350 mm con chaflanes, 16×Ø15, 16 ranuras, 2 pestañas B/E inward R40 Ø25. |
| **`s4_gemma4_31b_to_codestral`** | `gemini:gemma-4-31b-it` (`medium`) | `mistral:codestral-latest` (`low`) | `gemma-4-26b` (timeout) | 199.9 s / 24.6 s / timeout | **Sí** | **`[800.0, 611.0, 350.0]`** | **80.0** | **#1 en lectura dimensional**. Leyó T=5, R=5, DETAIL J 5×5, 800×600, 170/350 mm, 4×Ø15, 8 ranuras y B/E 60 mm R40 Ø25, pero invirtió B/E hacia afuera y omitió Ø15 en G/J. En 3D, Codestral intercambió paredes largas/cortas y fallaron 2 pliegues + recortes. |
| **`s4_best_two_pass_audit`** | `gemini:gemma-4-31b-it` (`medium`) | `mistral:codestral-latest` (`low`) | `gemma-4-31b-it` (×2 timeout) | 127.6 s / 19.3 s / timeout | **Sí** | `[780.0, 611.0, 170.0]` | **78.5** | Solo compiló 2 paredes por errores de `edge_hints_xyz` en Codestral; ambas pasadas de auditoría de Gemma 4 31B superaron 240 s. |
| **`s4_ministral14b_to_codestral`** | `mistral:ministral-14b-latest` (`low`) | `mistral:codestral-latest` (`low`) | `ministral-14b` (`low`, 65.9 s) | **17.6 s / 18.4 s / 65.9 s** | **Sí** | `[800.0, 873.56, 723.56]` | **55.0** | **#1 en velocidad integral y silueta general** (2 paredes bajas + 2 altas con chaflán), pero confundió la cota del desarrollo plano `723.56` con la altura, puso una pestaña hacia afuera y fallaron todos los recortes. |
| **`s4_nemotron_super_to_codestral`** | `openrouter:nvidia/nemotron-3.5-super-vl:free` (`low`) | `mistral:codestral-latest` (`low`) | `nemotron-3.5-super-vl:free` (`none`, 66.8 s) | 99.5 s / 17.5 s / 66.8 s | **Sí** | `[820.0, 370.0, 180.0]` | **49.5** | Bandeja baja simple; perdió las paredes altas de 350 mm, chaflanes, pestañas B/E y taladros. Útil como auditor/JSON rápido cuando se apaga el razonamiento (`thinking="none"`). |
| **`s4_gemma4_26b_to_gemma4_31b`** | `gemini:gemma-4-26b-a4b-it` (`medium`) | `gemini:gemma-4-31b-it` (`medium`) | `gemma-4-26b` (timeout) | 177.4 s / 117.3 s / timeout | **Sí** | `[600.0, 632.0, 100.0]` | **46.5** | Bandeja baja casi cuadrada (`600×632×100`); `26B` perdió la cota de 800 mm y la altura de 350 mm. |
| **`s4_nemotron_super_direct_1img_none`** | `openrouter:nvidia/nemotron-3.5-super-vl:free` (`none`, 1 img, directo) | — | — | 27.6 s | **No** | — | — | Demostró que `reasoning: disabled` elimina `reasoning_only_no_json` (JSON válido en 27.6 s), pero devolvió `base_polygon_xy: []`. |
| **`s4_sensenova_flash_to_codestral`** | `sensenova:sensenova-6.8-flash` (`low`) | `mistral:codestral-latest` | — | — | **No** | — | — | `429 RateLimitError: inference exceeds tpm/rpm limit`. |

### Enlaces a los Collages 2×2 Compilados
- Referencia Gemini 3.7 Flash: [`work/amarikka_1a9f12/cad/render_collage_2x2.png`](file:///C:/Users/Lenovo/Desktop/CotiCraft/work/amarikka_1a9f12/cad/render_collage_2x2.png)
- #1 (`s4_gemma4_31b_to_codestral`): [`render_collage_2x2.png`](file:///C:/Users/Lenovo/Desktop/CotiCraft/free_ai_amarikka_lab/runs/s4_gemma4_31b_to_codestral/cad/render_collage_2x2.png)
- #2 (`s4_ministral14b_to_codestral`): [`render_collage_2x2.png`](file:///C:/Users/Lenovo/Desktop/CotiCraft/free_ai_amarikka_lab/runs/s4_ministral14b_to_codestral/cad/render_collage_2x2.png)
- #3 (`s4_nemotron_super_to_codestral`): [`render_collage_2x2.png`](file:///C:/Users/Lenovo/Desktop/CotiCraft/free_ai_amarikka_lab/runs/s4_nemotron_super_to_codestral/cad/render_collage_2x2.png)
- #4 (`s4_gemma4_26b_to_gemma4_31b`): [`render_collage_2x2.png`](file:///C:/Users/Lenovo/Desktop/CotiCraft/free_ai_amarikka_lab/runs/s4_gemma4_26b_to_gemma4_31b/cad/render_collage_2x2.png)
- #5 (`s4_best_two_pass_audit`): [`render_collage_2x2.png`](file:///C:/Users/Lenovo/Desktop/CotiCraft/free_ai_amarikka_lab/runs/s4_best_two_pass_audit/cad/render_collage_2x2.png)

---

## 4. Conclusiones y Siguiente Mejor Opción Gratuita

1. **Veredicto honesto frente a Gemini**: Ninguna IA gratuita (>200 usos/día) logra todavía reproducir `amarikka.jpg` con la fidelidad espacial completa de Gemini 3.7 Flash. En el flujo directo de 1 pasada (`v4_direct`), **todas** fallaron en Etapa 1 por timeout, exceso de razonamiento sin JSON o errores de esquema.
2. **Mejor alternativa gratuita encontrada (Combinación #1)**:
   - **`gemini:gemma-4-31b-it` (Lector visual de cotas en texto plano) + `mistral:codestral-latest` (Estructurador `SemanticCadSpec` JSON)**.
   - Logró **80.0 / 100** y el envolvente exacto **`[800.0, 611.0, 350.0]` mm**, leyendo casi todas las cotas clave del plano. Su punto débil actual es la latencia de `gemma-4-31b-it` (~128–200 s por llamada, lo que hace inviable usarlo además en auditoría multi-imagen bajo timeouts estándar) y errores de `codestral-latest` al traducir aristas (`edge_hints_xyz` con 2 puntos en lugar del punto medio) y recortes (`wall_cutouts`).
3. **Utilidad rescatable de las IAs gratuitas para pasos intermedios (para fases futuras)**:
   - **`mistral:codestral-latest`** (2 RPM): Excelente y muy rápido (**17–25 s**) para convertir texto técnico en `SemanticCadSpec` JSON válido sin imágenes; ideal como estructurador intermedio si se le da una guía más estricta de `edge_hints_xyz` y `wall_cutouts`.
   - **`mistral:ministral-14b-latest`** (2 RPM): Muy rápido (**~17.6 s** en lectura, **~66 s** en auditoría) y sorprendentemente bueno capturando la silueta global, aunque confunde cotas del desarrollo plano con alturas 3D; útil para triaje/OCR rápido.
   - **`gemini:gemma-4-31b-it`**: El mejor lector gratuito de cotas numéricas en planos complejos, útil como extractor previo offline/lento cuando el timeout supere los 200 s.
   - **`openrouter:nvidia/nemotron-3.5-super-vl:free` con `reasoning: disabled`**: Pasa de `reasoning_only_no_json` a responder JSON estructurado en **~27–67 s**, útil para auditorías ligeras o resúmenes rápidos, pero impreciso en geometría 3D compleja.

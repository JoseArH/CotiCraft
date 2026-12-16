# Benchmark de Optimización de Tokens y Modelos Google (`gemini_paid`)

- **Objetivo**: Evaluar la escalera completa de modelos pagos de Google (`gemini-3.5-flash-lite` → `gemini-3.5-flash` → `gemini-3.6-flash` → `gemini-3.7-flash` → `gemini-3.8-flash` → `gemini-4-hydrogen` → `gemini-4-neon`), sus niveles de razonamiento (`LOW`, `MEDIUM`, `HIGH`), la reducción de vistas (`5views_1400` vs `1view_1400` vs `native_pdf`) y el rol de la Etapa 3 (auditoría visual `2views` vs `6views`) para encontrar el **flujo más económico en tokens y USD que cumpla los objetivos geométricos**.
- **Aislamiento**: Verificado con `git status --short` — ningún archivo productivo (`src/`, `config/`, `work/`, `logs/`) fue modificado. Todo vive en `google_token_opt_lab/`.
- **Piezas evaluadas** (idénticas al benchmark anterior para comparación directa):
  1. `amarikka`: [`amarikka.jpg`](file:///C:/Users/Lenovo/Desktop/CotiCraft/archivos%20de%20prueba%20(no%20son%20para%20generar%20plantillas%20constructivas)/amarikka.jpg) (caja compleja con 4 paredes, 16 colisos + 8 taladros + 2 pestañas interiores con Ø25 y R40)
  2. `rosa`: [`rosa.jpg`](file:///C:/Users/Lenovo/Desktop/CotiCraft/archivos%20de%20prueba%20(no%20son%20para%20generar%20plantillas%20constructivas)/rosa.jpg) (soporte trapezoidal T=1, R=2, hexágono 16 AF, Ø8, pared trasera R8 + coliso, 2 paredes laterales con chaflán 5×45° y 2×Ø5)
  3. `feismo`: [`feismo.com-planp-chapa-metalica-pr_92e8d7208e8cb23649bd4c60eb483f1a.pdf`](file:///C:/Users/Lenovo/Desktop/CotiCraft/archivos%20de%20prueba%20(no%20son%20para%20generar%20plantillas%20constructivas)/feismo.com-planp-chapa-metalica-pr_92e8d7208e8cb23649bd4c60eb483f1a.pdf) (PDF vectorial con canal en U, pared trasera, chaflán frontal 135° y 4 pestañas exteriores con Ø4)
- **Gasto total medido del laboratorio** ([`cost_ledger.json`](file:///C:/Users/Lenovo/Desktop/CotiCraft/google_token_opt_lab/cost_ledger.json), 60 llamadas API): **`$2.448584 USD`** (bajo el techo de `$2.50 USD`):
  - Fase 0 (sondeo 320 px, 14 llamadas): `$0.069893`
  - Fase 1 (escalera 5 vistas, 30 corridas): `$1.992070` (incluye llamadas fallidas por `MAX_TOKENS`)
  - Fase 2A (1 vista / PDF nativo, 11 corridas): `$0.321666`
  - Fase 2B (auditoría híbrida Etapa 3, 5 corridas): `$0.064955`

---

## 1. Resumen Ejecutivo y Respuesta a la Hipótesis

### ¿Se cumplió la corazonada? (**Sí, con dos matices clave**)

1. **Sí se puede lograr la misma o mejor calidad geométrica con menos pasos (eliminando o haciendo condicional la Etapa 3)**, pero el punto dulce **no** es `gemini-4-hydrogen MEDIUM` ni `gemini-4-neon`, sino:
   - **Opción A — Máxima precisión en 1 sola pasada (`gemini-4-hydrogen` con `thinkingLevel="LOW"`, `5views_1400`, sin Etapa 3 automática)**:
     - **3/3 piezas compiladas y visualmente fieles**: `amarikka` **97.5** (con las 2 pestañas superiores Ø25), `rosa` **100.0** (ver nota visual abajo), `feismo` **95.0** (con pared trasera, bisel 135° y 4 pestañas Ø4). Promedio **97.5/100**.
     - **Costo medido**: **`$0.0507 USD` / pieza** (`$0.1521` las 3; ~**14,905 tokens totales** por pieza).
   - **Opción B — Mejor relación calidad/costo en 1 sola pasada (`gemini-3.7-flash` con `thinkingLevel="MEDIUM"`, `5views_1400`, sin Etapa 3 automática)**:
     - **3/3 piezas compiladas**: `amarikka` **97.5**, `rosa` **100.0** (collage más limpio de todo el benchmark), `feismo` **93.0** (con pared trasera, bisel 135° y 4 pestañas Ø4). Promedio **96.8/100**.
     - **Costo medido**: **`$0.0282 USD` / pieza** (`$0.0845` las 3; ~**15,726 tokens totales** por pieza). Cuesta **44 % menos** que `4-hydrogen LOW` y **56 % menos** que `3.5-flash MEDIUM`.
   - **Opción C — Ultra-económico (`gemini-3.8-flash` con `thinkingLevel="LOW"`, `5views_1400`)**:
     - Emite **0 `thoughts_tokens`** (`11.7k–14.8k` tokens totales) a **`$0.0189 USD` / pieza** (`$0.0566` las 3), excelente en `amarikka` (97.5) y `rosa` (89.0 visualmente completa), aunque omitió la pared trasera en `feismo` (86.5).

2. **Hallazgo crítico #1 — Por qué fallaron `3.8 MEDIUM`, `4-hydrogen MEDIUM/HIGH` y `4-neon MEDIUM`**:
   - En Gemini REST (`generationConfig`), `maxOutputTokens` (`12,288` en `MEDIUM` / `16,384` en `HIGH`) es **compartido entre `thoughtsTokenCount` y `candidatesTokenCount`**.
   - Al usar `MEDIUM` o `HIGH` con `5views_1400`, estos modelos gastaron entre **10,929 y 16,384 tokens pensando** antes de terminar el JSON (`finishReason=MAX_TOKENS`), produciendo 7 fallos caros (`$0.11–$0.21` por intento perdido) y un gasto inútil de **~$1.07 USD** solo en llamadas truncadas.
   - **Lección práctica**: En `SemanticCadSpec`, **nunca usar `HIGH` (ni `MEDIUM` en Gemini 4 / 3.8)** sin subir `maxOutputTokens` a ≥24k–32k, o mejor aún, usar `LOW` en `4-hydrogen` / `3.8-flash` y `MEDIUM` en `3.7-flash` (donde el pensamiento promedio fue de solo 1,882–4,463 tokens).

3. **Hallazgo crítico #2 — Reducir vistas (`1view_1400`) NO siempre ahorra dinero y sí degrada detalles**:
   - Al quitar los 4 cuadrantes zoom (`10,260` → `5,860` tokens de entrada, **-43 % entrada**), `gemini-3.7-flash MEDIUM` aumentó sus `thoughts_tokens` para compensar la falta de zoom y terminó **costando más** en `amarikka` (`$0.03687` vs `$0.03035`) y `feismo` (`$0.02669` vs `$0.02377`), además de perder la pared trasera de `feismo` y fallar pliegues laterales en `rosa` (`4-hydrogen LOW` también perdió las alas laterales de `rosa` y la pared trasera de `feismo` con `1view_1400` y `native_pdf`).
   - Por tanto, **las 5 vistas (`5views_1400`) siguen siendo rentables**: el zoom explícito reduce la incertidumbre del modelo y le ahorra tokens de razonamiento.

4. **Hallazgo crítico #3 — La Etapa 3 actual (auditoría automática siempre activa) es el mayor desperdicio de tokens**:
   - En el flujo actual (`CadPipelineV4`), cada pieza paga 1 llamada extra de `6views` (~14,077 tokens de entrada + salida).
   - En nuestras pruebas de Fase 2B:
     - Usando `2views` vs `6views` con `3.7-flash LOW`: reduce la entrada de auditoría de `14,077` a `9,656` tokens (**-31 %**), bajando una aprobación limpia a `$0.0073`.
     - Pero cuando la auditoría intervino con `3.7-flash LOW` en `feismo`, **no mejoró ningún caso** (`delta = 0.0`, `0.0` y `-5.0` — en `p1_g37_med_feismo` alucinó que no había pared trasera y la borró), sumando `+$0.0154–$0.0160` por pieza (+55 % a +105 % del costo de Etapa 1).
   - **Recomendación**: Cambiar Etapa 3 de *"siempre obligatoria con 6 vistas"* a **condicional** (solo dispararla si `comp.success == False` o si `comp.warnings` reporta `flange ... falló`) o bajo demanda (botón "Auditar"), usando `2views` si Etapa 1 ya tuvo 5 vistas. Esto ahorra **~45 %–55 % de tokens y costo por plano** cuando Etapa 1 compila limpio.

---

## 2. Tarifas de Referencia (`config/ai_providers.json`)

| Modelo (`gemini_paid`) | Entrada ($ / 1M tok) | Salida + Thoughts ($ / 1M tok) | Observación de tokenización |
|---|---:|---:|---|
| `gemini-3.5-flash-lite` | \$0.30 | \$2.50 | Usa `thinkingBudget: 1024` |
| `gemini-3.5-flash` | \$1.50 | \$9.00 | **Más caro en salida que `4-hydrogen`** |
| `gemini-3.6-flash` | \$0.75 | \$3.75 | Mitad de precio que `3.5-flash` |
| `gemini-3.7-flash` | \$0.75 | \$3.75 | Mismo precio que `3.6-flash`, mejor calidad |
| `gemini-3.8-flash` | \$0.825 | \$4.125 | En `LOW` emite `thoughts=0` |
| `gemini-4-hydrogen` | \$1.50 | \$7.50 | Tokeniza imágenes ~21 % más denso en miniatura; en `5views` ~10,180 tok |
| `gemini-4-neon` | \$3.00 | \$15.00 | El doble de caro que `4-hydrogen` |

---

## 3. Fase 0 — Sondeo Rápido (`rosa.jpg` 320 px, [`probe_results.json`](file:///C:/Users/Lenovo/Desktop/CotiCraft/google_token_opt_lab/probe_results.json))

| Modelo | Thinking pedido | Config efectiva API | OK | Tiempo | Tokens (In / Cand / Th / Tot) | Costo USD | Lectura T / R |
|---|---|---|---:|---:|---|---:|---|
| `gemini-3.5-flash-lite` | `budget:1024` | `thinkingBudget: 1024` | Sí | 3.17 s | 1,143 / 97 / 407 / 1,647 | \$0.001603 | `1.0 / 2.0` |
| `gemini-3.5-flash` | `LOW` | `thinkingLevel: LOW` | Sí | 2.67 s | 1,143 / 97 / 0 / 1,240 | \$0.002587 | `1.0 / 2.0` |
| `gemini-3.5-flash` | `MEDIUM` | `thinkingLevel: MEDIUM` | Sí | 4.20 s | 1,143 / 75 / 380 / 1,598 | \$0.005810 | `1.0 / 2.0` |
| `gemini-3.6-flash` | `LOW` | `thinkingLevel: LOW` | Sí | 3.50 s | 1,143 / 98 / 209 / 1,450 | \$0.002008 | `1.0 / 2.0` |
| `gemini-3.6-flash` | `MEDIUM` | `thinkingLevel: MEDIUM` | Sí | 4.82 s | 1,143 / 81 / 410 / 1,634 | \$0.002698 | `1.0 / 2.0` |
| `gemini-3.7-flash` | `LOW` | `thinkingLevel: LOW` | Sí | 22.09 s | 1,143 / 97 / 0 / 1,240 | \$0.001221 | `1.0 / 2.0` |
| `gemini-3.7-flash` | `MEDIUM` | `thinkingLevel: MEDIUM` | Sí | 3.58 s | 1,143 / 51 / 242 / 1,436 | \$0.001956 | `1.05e-16 / 0.0` |
| `gemini-3.8-flash` | `LOW` | `thinkingLevel: LOW` | Sí | 12.38 s | 1,143 / 98 / 205 / 1,446 | \$0.002193 | `1.0 / 2.0` |
| `gemini-3.8-flash` | `MEDIUM` | `thinkingLevel: MEDIUM` | Sí | 5.01 s | 1,143 / 74 / 367 / 1,584 | \$0.002762 | `1.0 / 2.0` |
| `gemini-4-hydrogen` | `LOW` | `thinkingLevel: LOW` | Sí | 4.16 s | 1,385 / 91 / 285 / 1,761 | \$0.004897 | `1.0 / 2.0` |
| `gemini-4-hydrogen` | `MEDIUM` | `thinkingLevel: MEDIUM` | Sí | 4.02 s | 1,385 / 103 / 315 / 1,803 | \$0.005213 | `1.0 / 2.0` |
| `gemini-4-hydrogen` | `HIGH` | `thinkingLevel: HIGH` | Sí | 3.25 s | 1,385 / 93 / 310 / 1,788 | \$0.005100 | `1.0 / 2.0` |
| `gemini-4-neon` | `LOW` | — | **No** | — | — | \$0.019515 | Bucle `1.000000...` truncado a 1,024 tok |
| `gemini-4-neon` | `MEDIUM` | `thinkingLevel: MEDIUM` | Sí | 7.02 s | 1,385 / 93 / 452 / 1,930 | \$0.012330 | `1.0 / 2.0` |

---

## 4. Fase 1 — Escalera de Modelos en Etapa 1 (`5views_1400`, [`phase1_summary.json`](file:///C:/Users/Lenovo/Desktop/CotiCraft/google_token_opt_lab/phase1_summary.json))

### 4.1 Resumen Agregado por Configuración

| Ranking | Modelo + Thinking | Piezas OK | Promedio Score /100 | Scores (`amarikka` / `rosa` / `feismo`) | Tokens Totales | Costo 3 piezas (USD) | Costo Prom./Pieza |
|---:|---|---:|---:|---|---:|---:|---:|
| **#1 (Calidad)** | **`gemini-4-hydrogen` (`LOW`)** | **3/3** | **97.5** | `97.5 / 100.0 / 95.0` | 44,714 | \$0.15210 | **\$0.05070** |
| **#2 (Óptimo $/Calidad)** | **`gemini-3.7-flash` (`MEDIUM`)** | **3/3** | **96.8** | `97.5 / 100.0 / 93.0` | 47,179 | \$0.08455 | **\$0.02818** |
| **#3 (Ultra-barato)** | **`gemini-3.8-flash` (`LOW`)** | **3/3** | **91.0** | `97.5 / 89.0 / 86.5` | 38,366 | \$0.05665 | **\$0.01888** |
| #4 | `gemini-3.5-flash` (`MEDIUM`) | 3/3 | 92.0 | `99.0 / 85.5 / 91.5` | 47,144 | \$0.19336 | \$0.06445 |
| #5 | `gemini-3.6-flash` (`MEDIUM`) | 3/3 | 87.7 | `97.5 / 85.5 / 80.0` | 46,284 | \$0.08119 | \$0.02706 |
| #6 | `gemini-3.5-flash-lite` (`1024`) | 3/3 | 68.2 | `62.5 / 89.0 / 53.0` | 39,205 | \$0.03027 | \$0.01009 |
| — | `gemini-4-neon` (`LOW`, 2 piezas) | 2/2 | 92.8 | `100.0 / — / 85.5` | 33,858 | \$0.26359 *(2 pzas)* | \$0.13179 |
| — | `gemini-3.8-flash` (`MEDIUM`) | 2/3 | — | `96.5 / 100.0 / FALLO` | 35,998 *(2 OK)* | \$0.08075 *(+$0.059 fallo)* | — |
| — | `gemini-4-hydrogen` (`MEDIUM`) | 1/3 | — | `FALLO / 100.0 / FALLO` | 17,435 *(1 OK)* | \$0.06965 *(+$0.215 fallos)* | — |
| — | `gemini-4-hydrogen` (`HIGH`, 2 pzas) | 0/2 | — | `FALLO / — / FALLO` | — | *(+$0.276 fallos)* | — |
| — | `gemini-4-neon` (`MEDIUM`, 2 pzas) | 0/2 | — | `FALLO / — / FALLO` | — | *(+$0.430 fallos)* | — |

### 4.2 Detalle por Corrida (Fase 1)

| Run ID | Compila | Score | Caras | BBox (mm) | Tokens (In / Cand / Th / Tot) | Tiempo | Costo USD | Collage 2×2 / Diagnóstico |
|---|---|---:|---:|---|---|---:|---:|---|
| `p1_g35_lite_amarikka` | Sí | 62.5 | 46 | `[800, 600, 350]` | 10,260 / 816 / 1,438 / 12,514 | 7.8 s | \$0.008713 | [collage](file:///C:/Users/Lenovo/Desktop/CotiCraft/google_token_opt_lab/runs/p1_g35_lite_amarikka/stage1_cad/render_collage_2x2.png) |
| `p1_g35_lite_rosa` | Sí | 89.0 | 54 | `[40, 63, 20]` | 10,269 / 1,258 / 2,226 / 13,753 | 10.8 s | \$0.011791 | [collage](file:///C:/Users/Lenovo/Desktop/CotiCraft/google_token_opt_lab/runs/p1_g35_lite_rosa/stage1_cad/render_collage_2x2.png) |
| `p1_g35_lite_feismo` | Sí | 53.0 | 14 | `[36, 77, 20]` | 10,263 / 570 / 2,105 / 12,938 | 9.9 s | \$0.009766 | [collage](file:///C:/Users/Lenovo/Desktop/CotiCraft/google_token_opt_lab/runs/p1_g35_lite_feismo/stage1_cad/render_collage_2x2.png) |
| `p1_g35_med_amarikka` | Sí | 99.0 | 155 | `[780, 600, 350]` | 10,260 / 4,647 / 3,316 / 18,223 | 36.8 s | \$0.087057 | [collage](file:///C:/Users/Lenovo/Desktop/CotiCraft/google_token_opt_lab/runs/p1_g35_med_amarikka/stage1_cad/render_collage_2x2.png) |
| `p1_g35_med_rosa` | Sí | 85.5 | 26 | `[40, 63, 15]` | 10,269 / 897 / 3,329 / 14,495 | 24.9 s | \$0.053437 | [collage](file:///C:/Users/Lenovo/Desktop/CotiCraft/google_token_opt_lab/runs/p1_g35_med_rosa/stage1_cad/render_collage_2x2.png) (3 avisos pliegue) |
| `p1_g35_med_feismo` | Sí | 91.5 | 54 | `[56, 78, 24]` | 10,263 / 1,307 / 2,856 / 14,426 | 20.9 s | \$0.052861 | [collage](file:///C:/Users/Lenovo/Desktop/CotiCraft/google_token_opt_lab/runs/p1_g35_med_feismo/stage1_cad/render_collage_2x2.png) |
| `p1_g36_med_amarikka` | Sí | 97.5 | 144 | `[800, 600, 350]` | 10,260 / 3,783 / 2,260 / 16,303 | 29.2 s | \$0.030356 | [collage](file:///C:/Users/Lenovo/Desktop/CotiCraft/google_token_opt_lab/runs/p1_g36_med_amarikka/stage1_cad/render_collage_2x2.png) |
| `p1_g36_med_rosa` | Sí | 85.5 | 26 | `[40, 63, 16]` | 10,269 / 1,360 / 2,930 / 14,559 | 23.4 s | \$0.023789 | [collage](file:///C:/Users/Lenovo/Desktop/CotiCraft/google_token_opt_lab/runs/p1_g36_med_rosa/stage1_cad/render_collage_2x2.png) |
| `p1_g36_med_feismo` | Sí | 80.0 | 56 | `[58, 78, 23]` | 10,263 / 1,417 / 3,742 / 15,422 | 28.3 s | \$0.027044 | [collage](file:///C:/Users/Lenovo/Desktop/CotiCraft/google_token_opt_lab/runs/p1_g36_med_feismo/stage1_cad/render_collage_2x2.png) |
| **`p1_g37_med_amarikka`** | Sí | **97.5** | 126 | `[810, 610, 350]` | 10,260 / 4,130 / 1,910 / 16,300 | 39.7 s | \$0.030345 | [collage](file:///C:/Users/Lenovo/Desktop/CotiCraft/google_token_opt_lab/runs/p1_g37_med_amarikka/stage1_cad/render_collage_2x2.png) *(faltan 2 pestañas sup.)* |
| **`p1_g37_med_rosa`** | Sí | **100.0** | 61 | `[40, 63, 20]` | 10,269 / 1,599 / 4,463 / 16,331 | 43.5 s | \$0.030434 | [collage](file:///C:/Users/Lenovo/Desktop/CotiCraft/google_token_opt_lab/runs/p1_g37_med_rosa/stage1_cad/render_collage_2x2.png) *(impecable visualmente)* |
| **`p1_g37_med_feismo`** | Sí | **93.0** | 68 | `[52, 77, 24]` | 10,263 / 1,568 / 2,717 / 14,548 | 31.1 s | \$0.023766 | [collage](file:///C:/Users/Lenovo/Desktop/CotiCraft/google_token_opt_lab/runs/p1_g37_med_feismo/stage1_cad/render_collage_2x2.png) *(completa 3 paredes + 4 pestañas)* |
| **`p1_g38_low_amarikka`** | Sí | **97.5** | 156 | `[780, 600, 350]` | 10,260 / 4,571 / 0 / 14,831 | 24.6 s | \$0.027320 | [collage](file:///C:/Users/Lenovo/Desktop/CotiCraft/google_token_opt_lab/runs/p1_g38_low_amarikka/stage1_cad/render_collage_2x2.png) *(con 2 pestañas sup. + 4 taladros bajos)* |
| **`p1_g38_low_rosa`** | Sí | **89.0** | 61 | `[40, 63, 20]` | 10,269 / 1,525 / 0 / 11,794 | 10.8 s | \$0.014763 | [collage](file:///C:/Users/Lenovo/Desktop/CotiCraft/google_token_opt_lab/runs/p1_g38_low_rosa/stage1_cad/render_collage_2x2.png) *(visualmente completa, altura trasera 15 en spec)* |
| `p1_g38_low_feismo` | Sí | 86.5 | 54 | `[52, 77, 23]` | 10,263 / 1,478 / 0 / 11,741 | 11.4 s | \$0.014564 | [collage](file:///C:/Users/Lenovo/Desktop/CotiCraft/google_token_opt_lab/runs/p1_g38_low_feismo/stage1_cad/render_collage_2x2.png) *(faltó pared trasera)* |
| `p1_g38_med_amarikka` | Sí | 96.5 | 152 | `[800, 600, 350]` | 10,260 / 4,054 / 2,705 / 17,019 | 48.3 s | \$0.036345 | [collage](file:///C:/Users/Lenovo/Desktop/CotiCraft/google_token_opt_lab/runs/p1_g38_med_amarikka/stage1_cad/render_collage_2x2.png) |
| `p1_g38_med_rosa` | Sí | 100.0 | 57 | `[40, 63, 20]` | 10,269 / 1,553 / 7,157 / 18,979 | 58.6 s | \$0.044401 | [collage](file:///C:/Users/Lenovo/Desktop/CotiCraft/google_token_opt_lab/runs/p1_g38_med_rosa/stage1_cad/render_collage_2x2.png) |
| `p1_g38_med_feismo` | No | 0.0 | — | — | *(ledger: 10,263 / 486 / 11,795)* | — | *(\$0.0591)* | `MAX_TOKENS` (12,281/12,288 out) |
| **`p1_g4h_low_amarikka`** | Sí | **97.5** | 152 | `[800, 632, 350]` | 10,177 / 4,030 / 2,882 / 17,089 | 26.7 s | \$0.067105 | [collage](file:///C:/Users/Lenovo/Desktop/CotiCraft/google_token_opt_lab/runs/p1_g4h_low_amarikka/stage1_cad/render_collage_2x2.png) *(2 pestañas sup. Ø25 + 16 colisos)* |
| **`p1_g4h_low_rosa`** | Sí | **100.0** | 58 | `[40, 63, 20]` | 10,186 / 1,578 / 2,435 / 14,199 | 15.8 s | \$0.045377 | [collage](file:///C:/Users/Lenovo/Desktop/CotiCraft/google_token_opt_lab/runs/p1_g4h_low_rosa/stage1_cad/render_collage_2x2.png) *(ver nota visual: 1 taladro lateral desplazado)* |
| **`p1_g4h_low_feismo`** | Sí | **95.0** | 68 | `[56, 77, 23]` | 10,180 / 1,364 / 1,882 / 13,426 | 14.1 s | \$0.039615 | [collage](file:///C:/Users/Lenovo/Desktop/CotiCraft/google_token_opt_lab/runs/p1_g4h_low_feismo/stage1_cad/render_collage_2x2.png) *(3 paredes + bisel 135° + 4 pestañas)* |
| `p1_g4h_med_amarikka` | No | 0.0 | — | — | *(ledger: 10,177 / 1,359 / 10,929)* | — | *(\$0.1074)* | `MAX_TOKENS` (12,288 out) |
| `p1_g4h_med_rosa` | Sí | 100.0 | 57 | `[40, 63, 20]` | 10,186 / 1,662 / 5,587 / 17,435 | 27.1 s | \$0.069647 | [collage](file:///C:/Users/Lenovo/Desktop/CotiCraft/google_token_opt_lab/runs/p1_g4h_med_rosa/stage1_cad/render_collage_2x2.png) |
| `p1_g4h_med_feismo` | No | 0.0 | — | — | *(ledger: 10,180 / 0 / 12,288)* | — | *(\$0.1074)* | `MAX_TOKENS` (12,288 thoughts) |
| `p1_g4h_high_amarikka` | No | 0.0 | — | — | *(ledger: 10,177 / 0 / 16,384)* | — | *(\$0.1381)* | `MAX_TOKENS` (16,384 thoughts) |
| `p1_g4h_high_feismo` | No | 0.0 | — | — | *(ledger: 10,180 / 0 / 16,384)* | — | *(\$0.1382)* | `MAX_TOKENS` (16,384 thoughts) |
| `p1_g4n_low_amarikka` | Sí | 100.0 | 152 | `[800, 632, 350]` | 10,177 / 4,693 / 3,553 / 18,423 | 52.6 s | \$0.154221 | [collage](file:///C:/Users/Lenovo/Desktop/CotiCraft/google_token_opt_lab/runs/p1_g4n_low_amarikka/stage1_cad/render_collage_2x2.png) |
| `p1_g4n_low_feismo` | Sí | 85.5 | 42 | `[56, 81, 25]` | 10,180 / 1,942 / 3,313 / 15,435 | 37.8 s | \$0.109365 | [collage](file:///C:/Users/Lenovo/Desktop/CotiCraft/google_token_opt_lab/runs/p1_g4n_low_feismo/stage1_cad/render_collage_2x2.png) *(alas continuas sin pestañas)* |
| `p1_g4n_med_amarikka` | No | 0.0 | — | — | *(ledger: 10,177 / 1,077 / 11,211)* | — | *(\$0.2149)* | `MAX_TOKENS` (12,288 out) |
| `p1_g4n_med_feismo` | No | 0.0 | — | — | *(ledger: 10,180 / 0 / 12,288)* | — | *(\$0.2149)* | `MAX_TOKENS` (12,288 thoughts) |

---

## 5. Fase 2 — Reducción de Vistas / PDF Nativo y Auditoría Híbrida ([`phase2_summary.json`](file:///C:/Users/Lenovo/Desktop/CotiCraft/google_token_opt_lab/phase2_summary.json))

### 5.1 Bloque 2A: `1view_1400` y `native_pdf` vs `5views_1400`

| Run ID | Vista | Score (`5v` ref) | Caras | Avisos pliegue | Tokens (In / Cand / Th / Tot) | Costo USD (`5v` ref) | Collage / Observación |
|---|---|---:|---:|---:|---|---:|---|
| `p2_g37_med_1v1400_amarikka` | `1view_1400` | 97.5 (`97.5`) | 146 | 0 | 5,860 / 4,083 / 4,577 / 14,520 | \$0.03687 (`$0.03035`) | +21 % **más caro** por `thoughts` altos |
| `p2_g37_med_1v1400_rosa` | `1view_1400` | 85.5 (`100.0`) | 35 | **2** | 5,861 / 1,480 / 4,472 / 11,813 | \$0.02672 (`$0.03043`) | Perdió 2 paredes laterales |
| `p2_g37_med_1v1400_feismo` | `1view_1400` | 89.5 (`93.0`) | 76 | 0 | 5,895 / 1,690 / 4,248 / 11,833 | \$0.02669 (`$0.02377`) | Más caro y menor score |
| `p2_g37_med_pdf_feismo` | `native_pdf` | 91.5 (`93.0`) | 52 | 0 | 5,335 / 1,322 / 6,107 / 12,764 | \$0.03186 (`$0.02377`) | `thoughts=6,107` anuló ahorro de entrada |
| `p2_g4h_low_1v1400_amarikka` | `1view_1400` | 97.5 (`97.5`) | 184 | 0 | 5,769 / 3,892 / 2,114 / 11,775 | \$0.05370 (`$0.06711`) | [collage](file:///C:/Users/Lenovo/Desktop/CotiCraft/google_token_opt_lab/runs/p2_g4h_low_1v1400_amarikka/stage1_cad/render_collage_2x2.png) (-20 % costo, 0 avisos) |
| `p2_g4h_low_1v1400_rosa` | `1view_1400` | *100.0\** (`100.0`) | 31 | **2** | 5,770 / 1,441 / 2,044 / 9,255 | \$0.03479 (`$0.04538`) | [collage](file:///C:/Users/Lenovo/Desktop/CotiCraft/google_token_opt_lab/runs/p2_g4h_low_1v1400_rosa/stage1_cad/render_collage_2x2.png) *(faltan 2 alas en 3D)* |
| `p2_g4h_low_1v1400_feismo` | `1view_1400` | 90.0 (`95.0`) | 46 | 0 | 5,804 / 1,418 / 1,546 / 8,768 | \$0.03094 (`$0.03962`) | [collage](file:///C:/Users/Lenovo/Desktop/CotiCraft/google_token_opt_lab/runs/p2_g4h_low_1v1400_feismo/stage1_cad/render_collage_2x2.png) *(faltó pared trasera)* |
| `p2_g4h_low_pdf_feismo` | `native_pdf` | 90.0 (`95.0`) | 52 | 0 | 5,424 / 1,414 / 2,190 / 9,028 | \$0.03517 (`$0.03962`) | También omitió pared trasera |
| `p2_g38_low_1v1400_amarikka` | `1view_1400` | 96.5 (`97.5`) | 146 | 0 | 5,860 / 4,159 / 0 / 10,019 | \$0.02199 (`$0.02732`) | -20 % costo, casi idéntico |
| `p2_g38_low_1v1400_rosa` | `1view_1400` | 83.5 (`89.0`) | 59 | 0 | 5,861 / 1,561 / 0 / 7,422 | \$0.01127 (`$0.01476`) | Perdió precisión en base |
| `p2_g38_low_1v1400_feismo` | `1view_1400` | 91.5 (`86.5`) | 52 | 0 | 5,895 / 1,651 / 0 / 7,546 | \$0.01167 (`$0.01456`) | Mejoró vs `5v` en `3.8 LOW` |

*\*Nota importante de verificación visual*: La rúbrica automática `score_rosa` calificó `spec.flanges` (la intención del JSON) sin descontar cuando SolidCraft emitió warnings de pliegue fallido (`left_flange`/`right_flange falló en ambas orientaciones`), por lo que en `p2_g4h_low_1v1400_rosa` el modelo 3D real solo tiene 1 pared trasera de 3 (confirmado abriendo el `render_collage_2x2.png`).

### 5.2 Bloque 2B: Auditoría Híbrida de Etapa 3 (`gemini-3.7-flash LOW`, `2views` vs `6views`)

| Audit Run ID | Base (Etapa 1) | Vistas Audit | Base → Final | Aprobó / Recompiló | Etapa 3 (In / Out / Tot) | Costo S3 | Costo Combinado |
|---|---|---|---:|---|---|---:|---:|
| `p2b_g38_low_rosa_aud37low_2v` | `3.8 LOW` `rosa` | `2views` | 89.0 → **89.0** (`+0.0`) | `True` / `False` | 9,656 / 17 / 9,673 | \$0.007306 | **\$0.022069** |
| `p2b_g38_low_rosa_aud37low_6v` | `3.8 LOW` `rosa` | `6views` | 89.0 → **89.0** (`+0.0`) | `True` / `False` | 14,077 / 27 / 14,104 | \$0.010659 | **\$0.025422** |
| `p2b_g38_low_feismo_aud37low_2v` | `3.8 LOW` `feismo` | `2views` | 86.5 → **86.5** (`+0.0`) | `False` / `True` | 9,156 / 2,275 / 11,431 | \$0.015398 | **\$0.029962** |
| `p2b_g37_med_feismo_aud37low_2v` | `3.7 MED` `feismo` | `2views` | 93.0 → **88.0** (`-5.0`) | `False` / `True` | 9,340 / 2,293 / 11,633 | \$0.015604 | **\$0.039370** |
| `p2b_g4h_low_feismo_aud37low_2v` | `4-H LOW` `feismo` | `2views` | 95.0 → **95.0** (`+0.0`) | `False` / `True` | 9,222 / 2,419 / 11,641 | \$0.015988 | **\$0.055603** |

- **Comparación directa**:
  - `3.7-flash MEDIUM` en **1 paso** (`$0.0238` en `feismo`, score **93.0**) supera tanto en precio como en calidad a `3.8-flash LOW + auditoría 3.7-flash LOW` (`$0.0300`, score **86.5**) y evita la regresión que causó la auditoría (`93.0 → 88.0` en [collage](file:///C:/Users/Lenovo/Desktop/CotiCraft/google_token_opt_lab/runs/p2b_g37_med_feismo_aud37low_2v/stage3_cad/render_collage_2x2.png)).
  - En auditorías limpias (`approved=True`), `2views` ahorró **4,421 tokens (-31.4 %)** respecto a `6views` (`$0.0073` vs `$0.0107`).

---

## 6. Propuesta Concreta de Integración en `src/` (Sin Aplicar Todavía)

Si decides trasladar estos hallazgos a la aplicación productiva (`src/agents/cad_pipeline_v4.py`, `src/ai/gemini_provider.py`, `config/ai_providers.json`), los cambios óptimos serían:

1. **Habilitar `gemini-3.7-flash` (`MEDIUM`) y `gemini-4-hydrogen` (`LOW`) como presets principales en `gemini_paid`**:
   - **Perfil Económico Óptimo (recomendado por defecto)**: Dibujante `gemini_paid:gemini-3.7-flash` con `vision_thinking="medium"` (`$0.0282/plano`, 96.8/100 promedio en 1 paso).
   - **Perfil Máxima Precisión**: Dibujante `gemini_paid:gemini-4-hydrogen` con `vision_thinking="low"` (`$0.0507/plano`, 97.5/100 promedio en 1 paso).
   - Evitar `gemini-4-hydrogen MEDIUM/HIGH`, `gemini-4-neon` y `gemini-3.5-flash` (este último cuesta **2× más** que `3.7-flash` y **27 % más** que `4-hydrogen LOW` con peor score).
2. **Etapa 3 (Auditoría Visual 2×2) Condicional con `2views` en lugar de Obligatoria con `6views`**:
   - En `CadPipelineV4Agent.run()`, **omitir la llamada VLM de Etapa 3** cuando `comp.success == True` y no existan advertencias críticas de geometría fallida (`flange ... falló`, `cut ... falló`), o dejar un toggle en la UI ("Auditoría visual automática").
   - Cuando sí se ejecute Etapa 3 (fallo o advertencias de SolidCraft), usar `2views` (`[images[0], collage]`) en lugar de `6views` (-31 % tokens) y usar como validador `gemini-3.7-flash` `MEDIUM` o `gemini-4-hydrogen` `LOW` (no `3.7-flash LOW`, que mostró falsos negativos en `feismo`), preservando el rollback si la recompilación reduce caras o empeora el compilado.
3. **Ajustar `maxOutputTokens` en `GeminiNativeProvider` (`src/ai/gemini_provider.py:229`)**:
   - Subir de `12288` a `20480` (o `24576` en `MEDIUM`/`HIGH`) cuando se use `thinkingLevel="MEDIUM"` o `"HIGH"`, para evitar el truncado `MAX_TOKENS` observado en `3.8-flash MEDIUM` y `gemini-4-* MEDIUM/HIGH`.
4. **Mantener `5views_1400` en Etapa 1**:
   - No reducir a `1view_1400` ni `native_pdf`: el ahorro de entrada (-43 %) se pierde en más `thoughts_tokens` y mayor tasa de rasgos omitidos.

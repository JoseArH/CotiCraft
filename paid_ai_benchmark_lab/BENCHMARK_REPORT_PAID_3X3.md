# Benchmark Aislado de APIs Pagas (DeepSeek, MiniMax v4, Xiaomi MiMo) en 3 Piezas

- **Objetivo**: Evaluar, sin modificar ningún archivo productivo de CotiCraft (`src/`, `config/`, `work/`, `logs/`), cuál de las 3 APIs pagas (**DeepSeek**, **MiniMax v4**, **Xiaomi MiMo**) logra mejores resultados por sí sola (misma empresa para lector y auditor) siguiendo el mismo flujo de 3 etapas de `CadPipelineV4Agent` (5 vistas: plano completo + 4 cuadrantes zoom → `SemanticCadSpec` → compilación determinista en SolidCraft → Auditoría visual 2×2).
- **Piezas evaluadas**:
  1. `amarikka`: [`amarikka.jpg`](file:///C:/Users/Lenovo/Desktop/CotiCraft/archivos%20de%20prueba%20(no%20son%20para%20generar%20plantillas%20constructivas)/amarikka.jpg) (referencia Gemini 3.7 Flash: [`work/amarikka_1a9f12/cad/render_collage_2x2.png`](file:///C:/Users/Lenovo/Desktop/CotiCraft/work/amarikka_1a9f12/cad/render_collage_2x2.png))
  2. `rosa`: [`rosa.jpg`](file:///C:/Users/Lenovo/Desktop/CotiCraft/archivos%20de%20prueba%20(no%20son%20para%20generar%20plantillas%20constructivas)/rosa.jpg)
  3. `feismo`: [`feismo.com-planp-chapa-metalica-pr_92e8d7208e8cb23649bd4c60eb483f1a.pdf`](file:///C:/Users/Lenovo/Desktop/CotiCraft/archivos%20de%20prueba%20(no%20son%20para%20generar%20plantillas%20constructivas)/feismo.com-planp-chapa-metalica-pr_92e8d7208e8cb23649bd4c60eb483f1a.pdf) (referencia: [`work/v4_verify_feismo/cad/render_collage_2x2.png`](file:///C:/Users/Lenovo/Desktop/CotiCraft/work/v4_verify_feismo/cad/render_collage_2x2.png))
- **Integridad del repositorio**: Verificado con `git status --short` → únicamente existen las carpetas aisladas `free_ai_amarikka_lab/` y `paid_ai_benchmark_lab/`.

---

## 1. Sondeo Previo de Capacidades ([`probe_paid_results.json`](file:///C:/Users/Lenovo/Desktop/CotiCraft/paid_ai_benchmark_lab/probe_paid_results.json))

Se probó una miniatura de 320 px de `rosa.jpg` (`timeout=45 s`, `max_tokens=1024`) para observar soporte de visión, tiempos y comportamiento de razonamiento:

| Empresa | Modelo | Modo / `extra_body` | Tiempo | Respuesta / Hallazgo | Selección para matriz 3×3 |
|---|---|---|---|---|---|
| **DeepSeek** | `deepseek-flash` | `reasoning_effort="low"` | **2.27 s** | JSON limpio (`thickness_mm: 1`, `"STEEL BRACKET"`), 436 tok (130 reasoning) | Auditor (`low`) y reintento lector (`low`) |
| **DeepSeek** | `deepseek-flash` | `reasoning_effort="medium"` | **3.22 s** | JSON limpio (`thickness_mm: 1`, `"SHEET METAL STEEL BRACKET"`), 719 tok (408 reasoning) | Lector inicial (`medium`) |
| **DeepSeek** | `deepseek-v4-pro` | defecto (visión) | 17.22 s | Aceptó imagen, pero consumió 1,024/1,024 tok razonando (`content=""`) | Descartado frente a `deepseek-flash` |
| **MiniMax** | `MiniMax-M4` | `reasoning_split=True` | **4.23 s** | Lectura más precisa del sondeo (`thickness_mm: 1`, `"STEEL BRACKET EXERCISE 213"`), 709 tok (276 reasoning) | Lector y Auditor (`split`) |
| **MiniMax** | `MiniMax-M4` | defecto | 5.59 s | JSON limpio (`thickness_mm: 1`, `"STEEL BRACKET"`), 620 tok | Reintento (`default`) |
| **MiniMax** | `MiniMax-M3.1-Flash` | `reasoning_split=True` / defecto | 4.2 s / 43.3 s | Con `split` alucinó `thickness_mm: 3` y `"WELD BRACKET"`; sin `split` agotó 1,024 tok | Descartado por imprecisión visual |
| **MiniMax** | `MiniMax-M3` | defecto | 7.7 s | Emitió `<think>...` mezclado en `content` sin JSON | Descartado |
| **Xiaomi MiMo** | `mimo-v2.6-pro` | `thinking={"type":"enabled"}` | 27.38 s | Consumió 1,024/1,024 tok razonando (`content=""`); en matriz se probó con `16384` | Lector inicial (`enabled`) |
| **Xiaomi MiMo** | `mimo-v2.6-pro` | `thinking={"type":"disabled"}` | **5.86 s** | JSON limpio en 192 tok (en miniatura 320 px estimó `thickness_mm: 2`) | Auditor (`disabled`) y reintento lector (`disabled`) |
| **Xiaomi MiMo** | `mimo-v2.6-flash` | `enabled` / `disabled` | 36.25 s / 5.91 s | Más lento que `pro` en `enabled` e idéntico error en `disabled` | Descartado frente a `mimo-v2.6-pro` |

---

## 2. Matriz Comparativa 3×3 ([`paid_matrix_summary.json`](file:///C:/Users/Lenovo/Desktop/CotiCraft/paid_ai_benchmark_lab/paid_matrix_summary.json))

> **Tarifas de referencia usadas para estimar USD (por 1M de tokens [entrada / salida])**:
> - `deepseek-flash`: `[$0.05 / $0.48]` (referencia en `config/ai_providers.json` para `deepseek-v4.1-flash`).
> - `MiniMax-M4`: `[$0.80 / $3.10]`.
> - `mimo-v2.6-pro`: `[$0.435 / $0.87]`.
> *Nota*: Cuando una llamada falló por `reasoning_only_no_json` o `timeout` antes de retornar la estructura de uso al cliente, la tabla muestra `0` registrados localmente, pero debe considerarse que los intentos `reasoning_only_no_json` consumieron hasta ~16,384 tokens de salida en el proveedor (especialmente relevante en DeepSeek `medium` y MiMo `enabled`).

| Run ID | Empresa / Modelo / Thinking | Pieza | Etapa 1 | Compila | BBox (mm) | Score /100 | Tiempo (s) | Tokens (In / Out / Reason / Total) | Costo Est. (USD) | Diagnóstico / Fallo |
|---|---|---|---|---|---|---|---|---|---|---|
| `deepseek_amarikka` | DeepSeek `deepseek-flash` (`med`→`low`) | `amarikka` | Falló | No | — | — | — | — *(ver nota)* | — | `stage1:reasoning_only_no_json` |
| `deepseek_amarikka_retry_low` | DeepSeek `deepseek-flash` (`low`→`low`) | `amarikka` | Parcial | No | — | — | 68.80 s | 7,485 / 16,384 / 16,384 / **23,869** | **\$0.008239** | Extrajo JSON vacío desde `reasoning` (`base_polygon_xy: []`) → `stage2_compile:ValueError` |
| `deepseek_rosa` | DeepSeek `deepseek-flash` (`med`→`low`) | `rosa` | Falló | No | — | — | — | — *(ver nota)* | — | `stage1:reasoning_only_no_json` |
| **`deepseek_rosa_retry_low`** | DeepSeek `deepseek-flash` (`low`→`low`) | **`rosa`** | **OK** | **Sí** | **`[40.0, 63.0, 15.0]`** | **85.5** | 45.88 s | 6,180 / 8,767 / 7,367 / **14,947** | **\$0.004517** | **Compiló**: base trapezoidal con R5, hexágono, Ø8 y pared trasera R8 fieles; faltaron 2 paredes laterales y slot. Auditoría falló (`reasoning_only_no_json`). |
| `deepseek_feismo` | DeepSeek `deepseek-flash` (`med`→`low`) | `feismo` | Falló | No | — | — | — | — *(ver nota)* | — | `stage1:reasoning_only_no_json` |
| **`deepseek_feismo_retry_low`** | DeepSeek `deepseek-flash` (`low`→`low`) | **`feismo`** | **OK** | **Sí** | `[51.0, 78.0, 23.5]` | **70.0** | 76.47 s | 8,869 / 16,384 / 16,384 / **25,253** | **\$0.008308** | **Compiló**: canal en U con alas exteriores; faltó pared trasera, chaflán 135° y segmentación/Ø4 de pestañas. Auditoría falló (`pydantic_error`). |
| `minimax_amarikka` (+ retry `default`) | MiniMax `MiniMax-M4` (`split` / `default`) | `amarikka` | Falló | No | — | — | >180 s | — | — | `stage1:timeout` (180 s) en ambos modos |
| `minimax_rosa` (+ retry `default`) | MiniMax `MiniMax-M4` (`split` / `default`) | `rosa` | Falló | No | — | — | >180 s | — | — | `stage1:timeout` (180 s) en ambos modos |
| `minimax_feismo` (+ retry `default`) | MiniMax `MiniMax-M4` (`split` / `default`) | `feismo` | Falló | No | — | — | >180 s | — | — | `stage1:timeout` (180 s) en ambos modos |
| `mimo_amarikka` | MiMo `mimo-v2.6-pro` (`enabled`→`disabled`) | `amarikka` | Falló | No | — | — | — | — *(ver nota)* | — | `stage1:reasoning_only_no_json` |
| `mimo_amarikka_retry_disabled` | MiMo `mimo-v2.6-pro` (`disabled`→`disabled`) | `amarikka` | Eco esquema | No | — | — | 28.30 s | 8,483 / 2,154 / 0 / **10,637** | **\$0.005564** | Devolvió el JSON Schema en lugar de la pieza → `stage2_compile:ValueError` |
| `mimo_rosa` | MiMo `mimo-v2.6-pro` (`enabled`→`disabled`) | `rosa` | Falló | No | — | — | — | — *(ver nota)* | — | `stage1:reasoning_only_no_json` |
| `mimo_rosa_retry_disabled` | MiMo `mimo-v2.6-pro` (`disabled`→`disabled`) | `rosa` | OK (JSON) | No | — | — | 26.17 s | 6,076 / 1,564 / 0 / **7,640** | **\$0.004004** | Leyó `T=1`, `R=2`, hexágono 16 AF, Ø8 y R5, pero el polígono base se auto-intersectó → `SolidCraftMcpError` |
| `mimo_feismo` | MiMo `mimo-v2.6-pro` (`enabled`→`disabled`) | `feismo` | Falló | No | — | — | — | — *(ver nota)* | — | `stage1:pydantic_error` (claves JSON sin comillas `{near_xyz: ...}`) |

### Enlaces a los Collages 2×2 Compilados
- **DeepSeek `rosa`** (**85.5/100**): [`render_collage_2x2.png`](file:///C:/Users/Lenovo/Desktop/CotiCraft/paid_ai_benchmark_lab/runs/deepseek_rosa_retry_low/cad/render_collage_2x2.png)
- **DeepSeek `feismo`** (**70.0/100**): [`render_collage_2x2.png`](file:///C:/Users/Lenovo/Desktop/CotiCraft/paid_ai_benchmark_lab/runs/deepseek_feismo_retry_low/cad/render_collage_2x2.png)

---

## 3. Resumen de Consumo, Costo y Ranking Final

### Consumo y Costo Medido (corridas con respuesta recibida)
- **DeepSeek (`deepseek-flash`, `low`)**:
  - Total medido en las 3 piezas (retry `low`): **64,069 tokens** (`22,534` entrada + `41,535` salida) → **\$0.021064 USD** (~**\$0.0070 / plano**).
  - *Nota*: Cada intento fallido en `medium` consumió además hasta ~16k tokens de razonamiento (~+\$0.008 por intento fallido).
- **Xiaomi MiMo (`mimo-v2.6-pro`, `disabled`)**:
  - Total medido en `amarikka` + `rosa`: **18,277 tokens** (`14,559` entrada + `3,718` salida) → **\$0.009568 USD** (~**\$0.0048 / plano** sin razonamiento; los intentos `enabled` que agotaron 16k tokens de razonamiento cuestan ~\$0.017 adicionales por intento).
- **MiniMax (`MiniMax-M4`)**:
  - 0 tokens registrados por cliente debido a **6/6 timeouts a los 180 s** con el payload de 5 imágenes de `CadPipelineV4`.

### Ranking (en el flujo actual de 3 etapas sin cambios al programa)

1. **#1 DeepSeek (`deepseek_api_2:deepseek-flash` con `reasoning_effort="low"`) — Mejor candidata paga detrás de Gemini**
   - **Por qué gana**: Fue la **única** de las 3 APIs pagas capaz de compilar modelos 3D reales en SolidCraft siguiendo exactamente el flujo de 5 vistas de la app (**2/3 piezas compiladas**: `rosa` con **85.5/100** y `feismo` con **70.0/100**), a un costo bajísimo (**~\$0.0045–\$0.0083 por plano**).
   - **Qué hay que ajustar en el futuro para acercarla a Gemini**:
     - Nunca usar `reasoning_effort="medium"` en llamadas JSON directas porque consume los 16,384 tokens pensando sin emitir `content`.
     - Incluso en `low`, en `amarikka` y en la Etapa 3 (auditoría), `deepseek-flash` tiende a gastar casi todo su presupuesto en `reasoning_tokens` (7k–16k tokens). Separar o acotar el razonamiento (o desacoplar la lectura de plano complejo como vimos con las gratuitas) resolvería `amarikka` y habilitaría la auditoría visual.

2. **#2 Xiaomi MiMo (`xiaomi_mimo:mimo-v2.6-pro`)**
   - **Por qué queda #2**: Con `thinking: enabled` agota los 16,384 tokens razonando sin cerrar JSON; con `thinking: disabled` es muy rápido (**26–28 s**) y barato (**~\$0.004–\$0.0056**), y leyó bien cotas individuales de `rosa` (`T=1`, `R=2`, hexágono 16 AF, Ø8, R5), pero sin razonamiento confunde el JSON Schema con la respuesta (`amarikka`) o genera polígonos auto-intersectados (`rosa`).

3. **#3 MiniMax (`minimax:MiniMax-M4`)**
   - **Por qué queda #3**: Aunque en el sondeo rápido de 1 miniatura de 320 px fue el más preciso (**4.23 s**), al recibir las **5 imágenes de 1400 px + esquema `CadPipelineV4`**, `MiniMax-M4` hizo **timeout (>180 s) en el 100 % de los intentos (6/6)** en las 3 piezas. Para evaluarlo más adelante haría falta reducir imágenes (1–2 vistas) o usar el flujo desacoplado en texto plano.

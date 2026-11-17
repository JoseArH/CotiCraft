# Anti-Lector v1

Sistema inteligente local para la conversión de planos técnicos (DXF, PDF, imágenes rasterizadas) y especificaciones escritas a modelos 3D paramétricos en SolidCraft / CADCraft a través de su canal de control / MCP (`127.0.0.1:27878`).

## Principio Rector
No es un conversor determinista rígido. El sistema reproduce el proceso cognitivo de un proyectista humano que lee el plano: interpreta vistas, extrae evidencias exactas, formula supuestos explícitos ante datos faltantes, pregunta al usuario ante ambigüedades o contradicciones, y verifica el resultado mediante metrología y visión artificial.

## Estructura del Proyecto

```
anti lector v1/
├── .env.example              # Plantilla de configuración de proveedores y endpoints
├── pyproject.toml            # Definición del paquete Python y dependencias
├── README.md                 # Documentación general del proyecto
├── agents/                   # Definición de roles y prompts de la Capa B
│   ├── README.md             # Tabla de responsabilidades y flujo de agentes
│   ├── 1_orquestador.md      # Flujo de trabajo, interacción con el usuario y estado
│   ├── 2_percepcion.md       # Visión artificial: vistas, cotas, rótulos, bounding boxes
│   ├── 3_analista_cad.md     # Extracción exacta: ezdxf, PyMuPDF, OCR e inversión isométrica
│   ├── 4_interprete_3d.md    # Fusión con prioridades, reglas de chapa y model_spec.json
│   ├── 5_modelador.md        # Compilador a llamadas MCP/socket reales de CADCraft
│   └── 6_critico_visual.md   # Metrología dimensional (±0.1 mm), renders y corrección
├── schemas/                  # Contratos JSON Schema formales
│   ├── README.md             # Documentación del flujo de datos entre esquemas
│   ├── percepcion.schema.json
│   ├── evidencia.schema.json
│   ├── model_spec.schema.json
│   └── critico.schema.json
├── src/                      # Código fuente de la aplicación
│   ├── __init__.py
│   ├── config.py             # Configuración dinámica desde .env
│   ├── ai/                   # Interfaz unificada de proveedores de IA
│   │   ├── base.py           # Clase abstracta BaseAIProvider
│   │   ├── openai_compat.py  # Soporte Ollama, LM Studio, OpenAI, Gemini (OpenAI endpoint)
│   │   └── anthropic_provider.py # Soporte Anthropic Claude (3.5 / 3.7 Sonnet)
│   ├── models/               # Modelos Pydantic correspondientes a los esquemas
│   │   ├── percepcion.py
│   │   ├── evidencia.py
│   │   ├── model_spec.py
│   │   └── critico.py
│   ├── extractors/           # (Fase 2) Extractores deterministas DXF, PDF y OCR
│   ├── compiler/             # (Fase 4) Compilador determinista model_spec -> MCP
│   ├── cadcraft/             # (Fase 4) Cliente TCP/JSON para SolidCraft 27878
│   └── web/                  # (Fase 6) Interfaz web local FastAPI
├── samples/                  # Casos de prueba obligatorios
│   ├── guarda_seguridad.pdf  # Caso 1: Plano PDF ("Guarda de seguridad para micros")
│   ├── guarda_seguridad.png  # Caso 1: Plano rasterizado idéntico
│   └── camados.dxf           # Caso 2: Dibujo isométrico 2D con elipses y aristas
├── tests/                    # Pruebas automatizadas con pytest
│   ├── test_schemas.py
│   └── test_ai_providers.py
└── work/                     # Espacio de trabajo persistente por trabajo (/work/<job_id>/)
```

## Prioridades de Consolidación
1. **Instrucciones directas del usuario**
2. **Cotas escritas en el plano**
3. **Geometría vectorial exacta (DXF / PDF)**
4. **Medidas por píxel (visión)**

## Configuración Rápida
1. Copiar `.env.example` a `.env` y configurar el proveedor de visión deseado:
   - Modelo local gratuito: `AI_VISION_PROVIDER=openai_compat`, `AI_VISION_BASE_URL=http://localhost:11434/v1`, `AI_VISION_MODEL=qwen2.5-vl:7b`.
   - API de alta precisión: `AI_VISION_PROVIDER=anthropic`, `ANTHROPIC_API_KEY=sk-ant-...`, `AI_VISION_MODEL=claude-3-7-sonnet-20250219`.
2. Ejecutar las pruebas:
   ```bash
   pytest tests/ -v
   ```

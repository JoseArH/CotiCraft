# CotiCraft

<p align="left">
  <a href="https://github.com/JoseArH/CotiCraft/releases/latest/download/CotiCraft-Setup.exe">
    <img src="https://img.shields.io/badge/Descargar%20CotiCraft-Instalador%20Windows%20(.exe)-1B66E1?style=for-the-badge&logo=windows&logoColor=white" alt="Descargar CotiCraft para Windows">
  </a>
</p>

Sistema inteligente local de reconstrucción topológica 3D y conversión de planos técnicos (DXF, DWG, PDF, imágenes rasterizadas) y especificaciones escritas a modelos 3D paramétricos nativos en SolidCraft (`127.0.0.1:27878` y `solidcraft-cli.exe`).

## Novedades Clave en CotiCraft
1. **Reconstrucción Topológica 3D + Renderizado Vectorial DXF**:
   - Renderiza automáticamente los planos DXF a imagen PNG de alto contraste para inspección visual y desproyecta en 3D no solo los ejes isométricos principales (`30°`, `90°`, `150°`), sino también **flancos inclinados fuera de eje** (como nervios trapezoidales, pliegues oblicuos y múltiples valles) reconstruyendo la polilínea de sección transversal y las coordenadas 3D exactas de las perforaciones.
   - Comprime la evidencia vectorial (`to_compact_prompt_dict`) reduciendo ~85% el consumo de tokens y evitando gasto innecesario de cuota de API en archivos DXF con topología exacta.
2. **Comprensión Contextual Primero ("¿Qué es lo que estoy viendo?")**:
   - Antes de extraer cotas aisladas o extruir croquis, el Agente de Percepción Visual (`ContextoPieza`) y el Agente Intérprete (`EstrategiaConstruccion`) responden explícitamente **qué objeto físico e industrial tienen delante** y lo clasifican en 6 familias tecnológicas:
     - `chapa_metalica`: Piezas de chapa plegada/punzonada/nervada (espesor uniforme, radios de pliegue $R$, líneas de doblado `UP`/`DOWN`, desarrollo plano *Flat Pattern*).
     - `perfil_estructural`: Canales en C/U (`PFC`/`UPN`), ángulos (`RSA`), vigas (`I`) y tubos estructurales (`SHS`/`RHS`).
     - `tuberia_conducto`: Tubos y conductos huecos rectos o curvados en trayectoria 2D/3D.
     - `plastico_moldeado`: Carcasas y piezas inyectadas con múltiples redondeos (`fillet`) en cadena tangente y vaciado de pared constante (`shell`).
     - `madera_carpinteria`: Tableros y piezas de carpintería con rebajes/ranuras de profundidad parcial, taladros ciegos para tarugos y cantos perfilados.
     - `solido_mecanizado`: Bloques fresados CNC y piezas de revolución torneadas.
3. **Secuencias de Pasos Nativas hacia SolidCraft y Verificación Topológica 3D**:
   - **Chapa Metálica Real (`sheet.*`)**: Usa `sheet.manage_rules`, `sheet.flange` (`base`, `contour`, `edge`), `sheet.unfold` + corte + `sheet.refold` y `sheet.flat_pattern`, con corte de perforaciones posterior (`solid.extrude` `operation="cut"`).
   - **Perfiles y Canales (`frame.*`)**, **Tuberías (`solid.pipe`)**, **Plásticos (`sketch.fillet` + `solid.fillet` + `solid.shell`)** y **Madera (`solid.extrude` parcial + `solid.hole` ciego)**.
   - **Crítico Visual y Topológico**: Verifica `sheet_metal=True`, bounding box 3D ($X, Y, Z$ dentro de $\pm 0.1\text{ mm}$) y conteo de caras planas/cilíndricas.
   - **Ejecución Dual (Socket en Vivo + Kernel CLI)**: Si SolidCraft está abierto en `127.0.0.1:27878`, construye en vivo; si está cerrado, ejecuta automáticamente el script en el kernel real mediante `solidcraft-cli.exe` generando `.step`, `.stl`, `.sc`, mediciones exactas y renders GPU.

## Instalación y Actualización en Windows

1. Haz clic en el botón **Descargar CotiCraft** arriba (o entra a [GitHub Releases](https://github.com/JoseArH/CotiCraft/releases/latest)) para descargar únicamente `CotiCraft-Setup.exe`.
2. Ejecuta `CotiCraft-Setup.exe`: instalará automáticamente toda la aplicación y sus carpetas en `%LOCALAPPDATA%\CotiCraft`, configurará el entorno Python y creará los accesos directos en el Escritorio y Menú Inicio.
3. Por seguridad, el repositorio público solo incluye la plantilla vacía `.env.example` (sin claves API). El instalador crea un `.env` local vacío listo para que configures tus APIs en `⚙ APIs y Modelos`, o importes en **1 clic** tu archivo `CotiCraft-claves.env` mediante `🔑 Importar archivo .env`.
4. Cuando exista una versión nueva en GitHub, CotiCraft mostrará un aviso en la barra superior para **actualizar en 1 clic** sin perder tus claves ni tus proyectos.

## Estructura del Proyecto

```
CotiCraft/
├── VERSION                   # Versión actual (ej. 1.0.0)
├── .env.example              # Plantilla pública (sin claves reales)
├── pyproject.toml            # Definición del paquete Python (coticraft)
├── README.md                 # Documentación general del proyecto
├── Lanzar CotiCraft.bat      # Lanzador directo en Windows
├── Detener CotiCraft.bat     # Detención del servidor local
├── Instalar CotiCraft.bat    # Instalador nativo de Windows (%LOCALAPPDATA%\CotiCraft)
├── Desinstalar CotiCraft.bat # Desinstalador limpio
├── assets/                   # Iconos oficiales (.png / .ico)
├── installer/                # Script Inno Setup (coticraft.iss)
├── agents/                   # Definición de roles y prompts de agentes
├── schemas/                  # Contratos JSON Schema formales
├── src/                      # Código fuente de CotiCraft
├── samples/                  # Casos de prueba
├── tests/                    # Pruebas automatizadas con pytest
└── work/                     # Espacio de trabajo persistente por trabajo (/work/<job_id>/)
```

## Prioridades de Consolidación
1. **Instrucciones directas del usuario**
2. **Cotas escritas en el plano**
3. **Geometría vectorial exacta (DXF / PDF)**
4. **Medidas por píxel (visión)**

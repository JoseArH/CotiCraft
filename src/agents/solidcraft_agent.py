"""
Agente Directo SolidCraft (Gravity v3.7):
Replica la ruta de ingeniería usada manualmente en SolidCraft:
1. Lectura rápida y estructurada sobre los 4 recortes ampliados del plano (Frontal, Planta, Lateral, Isométrica).
2. Generación directa de comandos nativos SolidCraft 0.64.0 con parámetros editables.
3. Bucle agéntico `Compilar → Eval/FlatPattern → Reparar por texto` (con detector anti-bucles).
4. Renderizado de las 4 vistas + Auditoría visual cruzada 4-a-4 con rollback anti-regresión.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import logging
import math
import shutil
import subprocess
from io import BytesIO
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Set, Tuple

from PIL import Image, ImageDraw, ImageFont, ImageOps
from pydantic import BaseModel, Field, field_validator, model_validator

from ..ai import run_with_model_fallback
from ..compiler.model_compiler import (
    CompilationResult,
    ModelCompiler,
    expand_solidcraft_command,
    resolve_solidcraft_script,
)
from ..compiler.solidcraft_catalog import SOLIDCRAFT_CLI_PATH
from ..compiler.solidcraft_client import SolidCraftClient
from ..compiler.solidcraft_mcp_client import SolidCraftMcpClient
from ..config import hidden_subprocess_kwargs, settings
from ..models.cad_ir import ExpectedVerification
from ..models.evidencia import EvidenciaResult
from ..models.model_spec import (
    Ambiguedad,
    EspecificacionMaterial,
    EstrategiaConstruccion,
    ModelSpec,
    OperacionParametrica,
    OrigenDato,
    ParametroNombrado,
    Supuesto,
    TipoOperacion,
)
from ..models.percepcion import (
    ContextoPieza,
    CotaDetectada,
    CuadroRotulacion,
    FamiliaPieza,
    PercepcionResult,
    TipoCota,
    TipoVista,
    VistaDetectada,
)
from .base_agent import BaseAgent

logger = logging.getLogger("gravity.solidcraft_agent")

_VALID_FAMILIES = {
    "chapa_metalica",
    "perfil_estructural",
    "tuberia_conducto",
    "plastico_moldeado",
    "madera_carpinteria",
    "solido_mecanizado",
}


class BlueprintParam(BaseModel):
    nombre: str
    valor: Any
    unidad: str = "mm"
    origen: str = "cotas_plano"
    confianza: float = 0.9
    descripcion: str = ""


class FourViewChecklist(BaseModel):
    extremo_a_cerrado: bool = False
    extremo_b_cerrado: bool = False
    detalle_extremos: str = ""
    datum_altura: Literal["desde_piso_interior", "desde_base_exterior", "centro", "otro"] = "desde_base_exterior"
    estrategia_base: Literal["base_flange_xy", "contour_flange_xz", "solido", "perfil"] = "contour_flange_xz"
    posicion_pestanas: Literal["outside", "inside", "ninguna"] = "ninguna"
    direccion_pestanas_superiores: Literal["hacia_afuera", "hacia_adentro", "ninguna"] = "ninguna"
    tiene_dobladillo_hem: bool = False
    pestanas_segmentadas_con_muescas: bool = False
    tiene_chaflan_o_corte_oblicuo: bool = False
    resumen_4_vistas: str = ""


class BlueprintSpec(BaseModel):
    """Ficha geométrica compacta de Fase 1 tras auditar las 4 vistas del plano."""

    modo_documento: Literal["pieza_unica", "multi_pieza_por_pagina"] = "pieza_unica"
    paginas_piezas: List[Dict[str, Any]] = Field(default_factory=list)
    nombre_pieza: str = "Pieza interpretada"
    que_estoy_viendo: str = ""
    familia_pieza: str = "solido_mecanizado"
    subtipo_pieza: str = "general"
    material_nombre: str = "Acero"
    espesor_mm: Optional[float] = None
    radio_doblado_mm: Optional[float] = 1.0
    k_factor: float = 0.4
    chequeo_4_vistas: FourViewChecklist = Field(default_factory=FourViewChecklist)
    parametros: List[BlueprintParam] = Field(default_factory=list)
    bbox_esperado_mm: List[float] = Field(default_factory=list)
    pliegues_esperados: int = 0
    agujeros_esperados: int = 0
    pasos_solidcraft_clave: List[str] = Field(default_factory=list)
    ambiguedades: List[str] = Field(default_factory=list)
    supuestos: List[str] = Field(default_factory=list)

    @field_validator("pasos_solidcraft_clave", "ambiguedades", "supuestos", mode="before")
    @classmethod
    def _coerce_str_list(cls, value: Any) -> List[str]:
        if not isinstance(value, list):
            return []
        out: List[str] = []
        for item in value:
            if isinstance(item, dict):
                txt = item.get("descripcion") or item.get("justificacion") or json.dumps(item, ensure_ascii=False)
                out.append(str(txt).strip())
            elif str(item).strip():
                out.append(str(item).strip())
        return out


class SolidCraftScriptResponse(BaseModel):
    """Lista directa de comandos nativos SolidCraft 0.64.0."""

    notas_coordenadas: str = ""
    parametros_actualizados: List[BlueprintParam] = Field(default_factory=list)
    commands: List[Dict[str, Any]] = Field(default_factory=list)


class McpStepAction(BaseModel):
    """Acción incremental en una sesión interactiva paso a paso sobre SolidCraft MCP."""

    paso_actual: str = ""
    accion: Literal["execute", "undo", "reset", "screenshot", "finish"] = "execute"
    commands: List[Dict[str, Any]] = Field(default_factory=list)
    parametros_actualizados: List[BlueprintParam] = Field(default_factory=list)
    chequeo_pared_trasera: str = ""
    razon: str = ""


class FourViewAuditResponse(BaseModel):
    """Auditoría visual cruzada 4-a-4 entre los recortes del plano y el collage 2x2 de renders."""

    aprobado: bool = True
    confianza: float = 0.85
    frontal_ok: bool = True
    lateral_ok: bool = True
    planta_ok: bool = True
    isometrica_ok: bool = True
    pestanas_direccion_ok: bool = True
    muescas_y_recortes_ok: bool = True
    extremos_abiertos_cerrados_ok: bool = True
    chaflanes_y_cortes_ok: bool = True
    agujeros_ok: bool = True
    discrepancias: List[str] = Field(default_factory=list)
    correccion_quirurgica: str = ""

    @field_validator("discrepancias", mode="before")
    @classmethod
    def _coerce_disc(cls, value: Any) -> List[str]:
        if not isinstance(value, list):
            return []
        return [str(v).strip() for v in value if str(v).strip()]

    @model_validator(mode="after")
    def _enforce_strict_approval(self) -> "FourViewAuditResponse":
        all_ok = (
            self.frontal_ok
            and self.lateral_ok
            and self.planta_ok
            and self.isometrica_ok
            and self.pestanas_direccion_ok
            and self.muescas_y_recortes_ok
            and self.extremos_abiertos_cerrados_ok
            and self.chaflanes_y_cortes_ok
            and self.agujeros_ok
        )
        if not all_ok or len(self.discrepancias) > 0:
            self.aprobado = False
        return self


_SOLIDCRAFT_NATIVE_MANUAL = """
MANUAL NATIVO DE COMANDOS SOLIDCRAFT 0.64.0 (lista `commands`: [{"command": str, "params": dict}]):
Puedes usar expresiones con los nombres de `parametros` en MAYÚSCULAS (ej. "-ANCHO_EXT/2", "LARGO_TOTAL") o números exactos.

CONVENCION EXACTA DE PLANOS:
- `XY`: sketch `[u, v]` = `[+X, +Y]`. Extrude `direction: "positive"` va hacia `+Z`.
- `XZ`: sketch `[u, v]` = `[+X, -Z]` (¡ATENCIÓN CRÍTICA!: en `XZ`, `+Z` se escribe `v` NEGATIVO! Piso en `Z=0` -> `v=0`; pared arriba en `Z=+H` -> `v=-H`).
- `YZ`: sketch `[u, v]` = `[+Y, +Z]`. Contour/Extrude va hacia `+X` (o `"symmetric"`).
- Plano custom horizontal en altura `Z` (útil para cortar agujeros sobre pestañas dobladas arriba): `{"origin": [0, 0, Z], "x_dir": [1, 0, 0], "y_dir": [0, 1, 0]}`.

COMANDOS CLAVE VERIFICADOS:
1. Sketch (SIEMPRE cierra cada `sketch.create` con `sketch.finish` antes de cualquier `sheet.*` o `solid.*`):
   - `sketch.create`: `{"plane": "XY"|"XZ"|"YZ"|{...}, "name": "S1"}`
   - `sketch.line`: `{"points": [[u,v], ...], "closed": bool, "ids"?: ["c1", ...]}`
   - `sketch.rectangle.two_point`: `{"p0": [u,v], "p1": [u,v]}`
   - `sketch.circle.center`: `{"center": [u,v], "diameter": expr}`
   - `sketch.arc.center_point`: `{"center": [u,v], "start": [u,v], "end": [u,v]}` (o `sketch.arc.three_point`)
   - `sketch.finish`: `{}`  <-- OBLIGATORIO al terminar cada sketch.
2. Chapa metálica nativa (`sheet.*`):
   - `sheet.manage_rules`: `{"name": "Regla", "thickness": expr, "bend_radius": expr, "k_factor": 0.4, "bend_relief_shape"?: "rectangular"|"obround"|"tear", "relief_width"?: expr, "relief_depth"?: expr, "active": true}` (ATENCIÓN: usa `"rectangular"` u `"obround"`, NUNCA `"round"`, y usa `"active"` sin `"action"`!)
   - `sheet.flange` (base): `{"type": "base", "sketch": "S1", "rule": "Regla"}` (crea placa plana `XY` de `Z=0` a `Z=T` con contorno arbitrario y agujeros internos incluidos en `S1`)
   - `sheet.flange` (contour): `{"type": "contour", "sketch": "S1", "curves": ["c1", ...], "distance": expr, "orientation": "side1"|"side2"|"center", "flip": false, "rule": "Regla"}`
   - `sheet.flange` (edge): `{"type": "edge", "edges": [[x,y,z], ...], "angle": 90, "height": expr, "height_from": "outer"|"inner"|"tangent", "position": "outside"|"inside"|"middle", "bend_relief_shape"?: "rectangular"|"obround"|"tear", "flip": false|true}`
   - `sheet.hem`: `{"edges": [[x,y,z], ...], "length": expr, "gap": expr, "flip": false|true}` (dobladillo 180° / gotero al borde de una pestaña)
   - `sheet.fold`: `{"points": [[x,y,z],[x,y,z]], "angle": 90, "radius"?: expr, "fixed"?: [x,y,z], "flip"?: false}`
   - `sheet.jog`: `{"points": [[x,y,z],[x,y,z]], "offset": expr, "measure"?: "outside"|"inside"|"faces", "angle"?: 90, "position"?: "start"|"middle"|"end", "fixed"?: [x,y,z], "flip"?: false}`
   - `sheet.unfold`: `{"fixed": [x,y,z]}` (SIEMPRE sobre una cara plana horizontal fija, ej. piso en `Z=0`, NUNCA sobre una pared vertical!)
   - `sheet.refold`: `{}`
   - `sheet.flat_pattern`: `{"body": "Body1"}`
3. Sólidos / cortes / perfiles / tuberías:
   - `solid.extrude`: `{"sketch": "S2", "profiles": "all", "distance": expr, "direction": "positive"|"negative"|"symmetric", "operation": "new"|"join"|"cut"|"intersect"}` (para pasante usa `"through_all": true` o `"to_next": true` en lugar de `distance`; NO existe `extent: "distance"` ni `direction: "one_side"`)
   - `solid.revolve`: `{"sketch": "S1", "axis": "X"|"Y"|"Z"|{"sketch": "S1", "curve": "l1"}|{"origin": [x,y,z], "dir": [dx,dy,dz]}, "angle": 360, "operation": "new"|"join"|"cut"}`
   - `solid.hole`: `{"position": [x,y,z], "diameter": expr, "depth"?: expr}` (1 agujero por llamada en `position` singular; omite `depth` para pasante; o usa `sketch.circle.center` + `solid.extrude(cut)`)
   - `solid.fillet` / `solid.chamfer`: `{"edges": [[x,y,z], ...], "radius"|"distance": expr}`
   - `solid.shell`: `{"faces": [[x,y,z], ...], "thickness": expr, "direction": "inside"}`
   - `frame.member`: `{"sketch": "S1", "lines": ["c1",...], "profile": {"kind": "channel"|"rect_tube"|"round_tube"|"angle"|"i_beam"|"bar", "width": expr, "height": expr, "wall"?: expr, "thickness"?: expr}}`
   - `solid.pipe`: `{"path_sketch": "S1", "path": ["c1",...], "diameter": expr, "wall"?: expr, "operation": "new"}`

REGLAS DE ORO DE SOLIDCRAFT PARA CHAPA METÁLICA (elige la estrategia correcta según la geometría real):
- NUNCA uses `solid.extrude(operation="join")` sobre un cuerpo de chapa metálica: invalida `flat_pattern` y DXF.
- **CRITERIO PARA ELEGIR BASE `XY` (`base_flange_xy`) vs PERFIL EXTRUIDO `XZ` (`contour_flange_xz`):**
  1. **USA `sheet.flange(type="base")` en plano `XY`** cuando la Vista Planta muestra una placa base con contorno propio (ej. base más larga que sus paredes laterales parciales, esquinas redondeadas `R`, muescas de alivio `relief` en el contorno para aislar paredes centrales, o agujeros en el piso):
     * **PROHIBIDO aproximar redondeos `R` con chaflanes diagonales a 45° en el sketch `XY`**: eso genera paredes trapezoidales y bloquea los pliegues vecinos (`"the edges beside it close the flange"`). Dibuja SIEMPRE esquinas ortogonales a 90° en `XY`, crea `sheet.flange(type="base")` y redondea las 4 aristas verticales exteriores (`[±hw, ±hl, T/2]`) con **`solid.fillet(radius=R)`** ANTES de levantar paredes verticales!
     * **Patrón simbólico general con alivios de pared parcial (`L_pared < L_base`):** sean `hw=W_base/2`, `hl=L_base/2`, `hp=L_pared/2`, `wr=relief_width`, `dr=relief_depth`, dibuja el contorno cerrado `sketch.line` en `XY` con los 4 pequeños entrantes rectangulares aislando los tramos centrales `[-hp..hp]` en `X=±hw`:
       `[[-hw,-hl],[hw,-hl],[hw,-hp-wr],[hw-dr,-hp-wr],[hw-dr,-hp],[hw,-hp],[hw,hp],[hw-dr,hp],[hw-dr,hp+wr],[hw,hp+wr],[hw,hl],[-hw,hl],[-hw,hp+wr],[-hw+dr,hp+wr],[-hw+dr,hp],[-hw,hp],[-hw,-hp],[-hw+dr,-hp],[-hw+dr,-hp-wr],[-hw,-hp-wr]]` (`closed: true`). Luego aplica `sheet.flange(type="base")` y `solid.fillet(radius=R)` en las 4 esquinas `[±hw, ±hl, T/2]` ANTES de doblar las paredes en `[±hw, 0, T]`!
     * Si la base tiene **agujero central**, inclúyelo con `sketch.circle.center` dentro del mismo sketch `S1` de `base` (SolidCraft lo perfora automáticamente).
  2. **USA `sheet.flange(type="contour")` en plano `XZ`** cuando la pieza es un canal/perfil de sección constante en toda su longitud `Y` (ej. canal U/L/Z continuo):
     * **REGLA ANTI-INVERSION EN `XZ`:** como `XZ` es `[+X, -Z]`, un canal `U` derecho (`∪`, piso abajo en `Z=0` y paredes subiendo hacia `+Z=H`) DEBE tener puntos `[[-W/2, -H], [-W/2, 0], [W/2, 0], [W/2, -H]]`, `closed: false`, `orientation: "side1"`. **NUNCA** pongas el piso en `v = -H` y puntas en `v = 0` (`[-W/2, 0], [-W/2, -H], ...`) porque eso crea una mesa invertida (`∩`)!
- **Dirección y altura de paredes/pestañas (`sheet.flange(type="edge")`):**
  * **Al levantar paredes verticales desde una `base_flange_xy`:** si la base ya se dibujó con el ancho exterior del canal `W_base` (`±hw`), las paredes en `[±hw, 0, T]` **DEBEN usar `position: "inside"`** (`height=H`, `height_from="outer"`) para que el ancho exterior del canal se mantenga en `W_base` (`outside` lo ensancharía en `2*(R+T)`!).
  * **Pestañas superiores hacia AFUERA a ras de altura `H`:** en la arista superior de cada pared (`Z ≈ H`), usa `position: "inside"` (para mantener altura `H`), `height = (W_total - W_base)/2 + T` (o verifica el ancho X real tras doblar) y ajusta `flip` (prueba `false`/`true` o la arista opuesta de `edges_sample`) comprobando SIEMPRE que el ancho X del BBox crezca hasta `W_total` (NUNCA hacia adentro!).
- **Dobladillos 180° (`sheet.hem`):**
  * Si la Vista Frontal o Lateral muestra un borde doblado 180° sobre sí mismo (gotero / hem con `length` y `gap`), usa `sheet.hem` pasando las **aristas exteriores reales leídas en `edges_sample` en `Z ≈ H`** (respetando `length` y `gap` del plano), en vez de encadenar dos `flange`.
- **Perforar agujeros en pestañas planas horizontales (ej. arriba en `Z ≈ H`):**
  * **NO hace falta `sheet.unfold`** si solo necesitas taladrar caras horizontales planas ya dobladas! Crea un plano custom `{"origin": [0, 0, H], "x_dir": [1, 0, 0], "y_dir": [0, 1, 0]}` + `sketch.circle.center` + `sketch.finish` + `solid.extrude(operation="cut", distance=4*T, direction="symmetric")`. Conserva `sheet_metal=true` y `flat_pattern` intacto!
- **Paredes de cierre en extremos del canal (ej. pared trasera vs frente abierto) — ¡ORDEN OBLIGATORIO!:**
  * Para cerrar UN extremo con pared vertical a 90°, usa `sheet.flange(type="edge")` sobre la arista del piso (ej. `[0, 0, 0]`) con `position: "outside"`, `flip: true`; verifica que `bbox.min.z >= 0`.
  * **ORDEN OBLIGATORIO EN SOLIDCRAFT 0.64.0:** si el canal U lleva **pared trasera cerrada (`[0, 0, 0]`) Y ADEMÁS pestañas superiores (`[±W/2, L/2, H]`)**, dobla **SIEMPRE PRIMERO la pared trasera (`[0, 0, 0]`)** y **DESPUÉS las pestañas superiores** (`flip: false` suele ir hacia afuera en `[±W/2, L/2, H]` — verifica BBox!). Si intentas agregar la pared trasera DESPUÉS de haber doblado las pestañas superiores, SolidCraft la rechaza con `"joint 2: an edge beside the bend's end doesn't run on to the bend line"`.
- **Muescas y pestañas segmentadas (múltiples pestañas separadas por escotes anchos):**
  * Construye las pestañas completas, ejecuta `sheet.unfold(fixed=[0, L/2, 0])` SIEMPRE fijando la **cara horizontal del piso (`Z=0`)**, NUNCA fijando una pared vertical lateral (`Z > T`)! Lee `unfolded_xy_bounds`, recorta muescas/agujeros y cierra con `sheet.refold({})`.
  * Si hay chaflán/corte oblicuo en extremo abierto (ej. 135°/45°), recorta en `unfold` el sobrante sobre esa zona si hubiera pestaña allí, haz `sheet.refold`, y corta en `YZ` con polígono convexo + `solid.extrude(cut, symmetric)`. **NUNCA** uses `sheet.flange(angle=135)` para simular un chaflán.
- Cierra siempre las piezas de chapa añadiendo `{"command": "sheet.flat_pattern", "params": {"body": "Body1"}}` al final (si no tiene operaciones `join` inválidas).
""".strip()


class SolidCraftDirectAgent(BaseAgent):
    """Agente agéntico directo sobre SolidCraft 0.64.0 con verificación `eval`, `flat_pattern` y auditoría de 4 vistas."""

    def __init__(self, job_dir: Path, prompt_file: Optional[Path] = None):
        prompt_path = prompt_file or (
            Path(__file__).resolve().parent.parent.parent / "agents" / "7_disenador_cad_visual.md"
        )
        super().__init__(prompt_path, job_dir)
        self.cad_dir = self.job_dir / "cad"
        self.cad_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _resize_png_bytes(img_bytes: bytes, max_side: int = 1280) -> bytes:
        try:
            with Image.open(BytesIO(img_bytes)) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                w, h = im.size
                if max(w, h) > max_side:
                    scale = max_side / float(max(w, h))
                    im = im.resize(
                        (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                        Image.Resampling.LANCZOS,
                    )
                buf = BytesIO()
                im.save(buf, format="PNG")
                return buf.getvalue()
        except Exception:
            return img_bytes

    @staticmethod
    def _call_structured(
        provider: Any,
        *,
        images: Optional[List[Tuple[bytes, str]]],
        prompt: str,
        response_model: type,
        system_prompt: str,
        max_tokens: int,
        low_reasoning: bool,
    ) -> Any:
        if images:
            fn = provider.analyze_images_structured
        else:
            fn = getattr(provider, "generate_structured", None) or provider.analyze_images_structured
        kwargs: Dict[str, Any] = {
            "prompt": prompt,
            "response_model": response_model,
            "system_prompt": system_prompt,
        }
        if images or fn == getattr(provider, "analyze_images_structured", None):
            kwargs["images"] = images or []
        try:
            sig_params = inspect.signature(fn).parameters
            if "max_tokens" in sig_params:
                kwargs["max_tokens"] = int(max_tokens)
            if "low_reasoning" in sig_params:
                kwargs["low_reasoning"] = bool(low_reasoning)
        except Exception:
            pass
        return fn(**kwargs)

    @classmethod
    def _build_cropped_views(
        cls,
        provider: Any,
        input_file: Path,
        evidencia: Optional[EvidenciaResult] = None,
        target_page: Optional[int] = None,
        extra_images: Optional[List[Tuple[bytes, str]]] = None,
        max_crops: int = 4,
    ) -> List[Tuple[bytes, str]]:
        """Construye la vista general + hasta 4 recortes ampliados (Frontal/Planta/Lateral/Isométrica)."""
        payload: List[Tuple[bytes, str]] = []
        supports_pdf = bool(getattr(provider, "supports_native_pdf", False))
        sfx = input_file.suffix.lower()
        is_pdf = sfx == ".pdf"

        source_png_bytes: Optional[bytes] = None
        if is_pdf or sfx in (".dxf", ".dwg"):
            pages = (evidencia.paginas_renderizadas if evidencia else []) or []
            p_sel: Optional[Path] = None
            if target_page is not None and 1 <= target_page <= len(pages):
                p_sel = Path(pages[target_page - 1])
            elif pages:
                p_sel = Path(pages[0])
            if p_sel and p_sel.exists():
                source_png_bytes = p_sel.read_bytes()

            pdf_size = input_file.stat().st_size if (is_pdf and input_file.exists()) else 0
            if is_pdf and supports_pdf and target_page is None and 0 < pdf_size <= 8 * 1024 * 1024:
                payload.append((input_file.read_bytes(), "application/pdf"))
            elif source_png_bytes:
                payload.append((cls._resize_png_bytes(source_png_bytes, 1280), "image/png"))
        elif input_file.exists():
            source_png_bytes = input_file.read_bytes()
            payload.append((cls._resize_png_bytes(source_png_bytes, 1280), "image/png"))

        crops: List[bytes] = []
        if evidencia:
            for v in evidencia.vistas_pdf or []:
                if target_page is not None and v.pagina != target_page:
                    continue
                cp = v.ruta_crop_completo
                if cp and Path(cp).exists():
                    try:
                        crops.append(cls._resize_png_bytes(Path(cp).read_bytes(), 1280))
                    except Exception:
                        pass
                if len(crops) >= max_crops:
                    break

        if len(crops) < 2 and source_png_bytes:
            try:
                with Image.open(BytesIO(source_png_bytes)) as im:
                    im = ImageOps.exif_transpose(im).convert("RGB")
                    w, h = im.size
                    if w >= 400 and h >= 400:
                        mx, my = int(w * 0.54), int(h * 0.54)
                        sx, sy = int(w * 0.46), int(h * 0.46)
                        for box in [(0, 0, mx, my), (sx, 0, w, my), (0, sy, mx, h), (sx, sy, w, h)]:
                            if len(crops) >= max_crops:
                                break
                            buf = BytesIO()
                            im.crop(box).save(buf, format="PNG")
                            crops.append(cls._resize_png_bytes(buf.getvalue(), 1280))
            except Exception:
                pass

        for cb in crops[:max_crops]:
            payload.append((cb, "image/png"))

        if extra_images:
            for b, mt in extra_images:
                payload.append((b, mt))
        return payload

    @staticmethod
    def _build_compact_evidence(
        evidencia: EvidenciaResult,
        vec_digest: Optional[Dict[str, Any]] = None,
    ) -> str:
        seen_txt: set[str] = set()
        textos: List[str] = []
        for t in evidencia.textos or []:
            val = (t.texto or "").strip()
            if val and val not in seen_txt:
                seen_txt.add(val)
                textos.append(val)
                if len(textos) >= 50:
                    break

        vistas_short = [
            {
                "id": v.id,
                "tipo": v.tipo_sugerido,
                "w_mm": v.ancho_mm,
                "h_mm": v.alto_mm,
                "trazos": v.total_trazos_solidos,
            }
            for v in (evidencia.vistas_pdf or [])[:6]
        ]

        data: Dict[str, Any] = {
            "subtipo": evidencia.subtipo_entrada,
            "paginas": evidencia.total_paginas,
            "escala": evidencia.escala_detectada or "1:1",
            "factor_escala": evidencia.factor_escala_dibujo or 1.0,
            "unidades": evidencia.unidades,
            "textos_plano": textos,
            "vistas": vistas_short,
        }
        if vec_digest:
            corr = vec_digest.get("correspondencia_vistas") or {}
            vistas_geom = []
            perfs = []
            for vi in (vec_digest.get("vistas_mm") or [])[:4]:
                vw = float(vi.get("ancho_mm") or 0.0)
                vh = float(vi.get("alto_mm") or 0.0)
                segs = [
                    {
                        "p0": s.get("p0"),
                        "p1": s.get("p1"),
                        "len": s.get("len"),
                        "o": s.get("orient"),
                    }
                    for s in (vi.get("segmentos_principales_mm") or [])[:8]
                ]
                v_entry: Dict[str, Any] = {
                    "tipo": vi.get("tipo"),
                    "w_mm": vw,
                    "h_mm": vh,
                    "segs": segs,
                }
                v_perfs = vi.get("perforaciones") or []
                if v_perfs:
                    centered = [
                        {
                            "x": p.get("x"),
                            "y": p.get("y"),
                            "dx_ctr": round(float(p.get("x", 0.0)) - vw * 0.5, 2) if vw else None,
                            "dy_ctr": round(float(p.get("y", 0.0)) - vh * 0.5, 2) if vh else None,
                            "d": p.get("d"),
                        }
                        for p in v_perfs[:8]
                    ]
                    v_entry["perforaciones"] = centered
                    perfs.append({"vista": vi.get("id"), "tipo": vi.get("tipo"), "agujeros": centered})
                vistas_geom.append(v_entry)
            data["vector_resumen"] = {
                "bbox_3d_estimado_mm": corr.get("bbox_3d_estimado_mm"),
                "hay_cortes_diagonales": corr.get("hay_cortes_diagonales"),
                "vistas_geom": vistas_geom,
                "perforaciones": perfs[:4],
            }
        return json.dumps(data, separators=(",", ":"), ensure_ascii=False)[:4200]

    @staticmethod
    def _extract_vector_digest(input_file: Path, evidencia: EvidenciaResult, cad_dir: Path, job_id: str) -> Optional[Dict[str, Any]]:
        sfx = input_file.suffix.lower()
        try:
            if sfx == ".pdf":
                n_vec = len(evidencia.lineas or []) + len(evidencia.polilineas or []) + len(evidencia.arcos or [])
                if n_vec >= 3 or any(len(p.puntos or []) >= 3 for p in (evidencia.polilineas or [])):
                    from ..exporters.vector_dxf_builder import extract_vector_views_digest

                    dig = extract_vector_views_digest(input_file, evidencia, cad_dir, job_id)
                    if dig:
                        (cad_dir / "vector_views_digest.json").write_text(
                            json.dumps(dig, separators=(",", ":"), ensure_ascii=False), encoding="utf-8"
                        )
                    return dig
            elif sfx in (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"):
                from ..exporters.image_vectorizer import vectorize_image_to_dxf

                _, dig = vectorize_image_to_dxf(input_file, cad_dir, job_id)
                if dig:
                    (cad_dir / "vector_views_digest.json").write_text(
                        json.dumps(dig, separators=(",", ":"), ensure_ascii=False), encoding="utf-8"
                    )
                return dig
        except Exception as exc:
            logger.debug(f"[SolidCraftDirectAgent] Digest vectorial omitido: {exc}")
        return None

    def _inspect_blueprint(
        self,
        input_file: Path,
        evidencia: EvidenciaResult,
        evidence_str: str,
        user_specs: str = "",
        target_page: Optional[int] = None,
    ) -> Tuple[BlueprintSpec, str]:
        """Fase 1: lectura concisa y auditoría cruzada de las 4 vistas."""
        page_note = f" (enfocado en página {target_page})" if target_page is not None else ""
        multi_hint = (
            f"\nDocumento con {evidencia.total_paginas} páginas: si muestra varias piezas distintas por página, "
            f"pon `modo_documento='multi_pieza_por_pagina'` y llena `paginas_piezas`.\n"
            if evidencia.total_paginas > 1 and target_page is None
            else ""
        )
        prompt = (
            f"FASE 1 — LECTURA RÁPIDA DE 4 VISTAS{page_note} para '{input_file.name}'.\n"
            f"ESPECIFICACIONES DEL USUARIO (máxima prioridad): {user_specs or '(ninguna)'}\n"
            f"EVIDENCIA COMPACTA: {evidence_str}\n{multi_hint}\n"
            "Inspecciona los recortes ampliados de TODAS las vistas (Frontal/Alzado, Planta, Lateral e Isométrica) y responde JSON conciso:\n"
            "1. Identifica `nombre_pieza`, `familia_pieza`, `material_nombre`, `espesor_mm`.\n"
            "   - Si no hay cota directa de espesor pero el plano acota ancho/alto EXTERIOR e INTERIOR de un canal/pared, CALCULA `espesor_mm = (exterior - interior) / 2` (ej. (40-36)/2 = 2.0 mm).\n"
            "2. En `chequeo_4_vistas` VERIFICA OBLIGATORIAMENTE:\n"
            "   - `extremo_a_cerrado` y `extremo_b_cerrado`: regla ortográfica ESTRICTA — mira la Vista Frontal (perfil en U) buscando si hay una LÍNEA HORIZONTAL continua conectando la cima de ambas paredes verticales del perfil U (señal inequívoca de pared de cierre en el extremo), y revisa Planta/Lateral buscando doble línea de espesor o diferencia entre largo de base y largo total (ej. base 1–2 mm más corta que el total) en el extremo opuesto a un corte/chaflán. ¡Un extremo que solo tiene corte oblicuo/chaflán (ej. 135°) en paredes laterales sin pared transversal sigue siendo ABIERTO (`false`), NO cerrado!\n"
            "   - `datum_altura`: si las cotas de altura parten del piso interior (`desde_piso_interior`) o exterior (`desde_base_exterior`).\n"
            "   - `estrategia_base`: elige `contour_flange_xz` cuando es un canal/perfil de sección constante (U/L/Z/sombrero) a lo largo del eje principal — **incluso si tiene agujeros en sus pestañas superiores, escotes entre pestañas, pared trasera cerrando un extremo o chaflán en el otro**; elige `base_flange_xy` SOLO cuando la placa base horizontal `XY` tiene geometría propia distinta de sus paredes (esquinas redondeadas `R`, muescas de alivio `relief` para paredes laterales más cortas que la base, contorno irregular o agujeros en el piso); o `solido`/`perfil` si no es chapa.\n"
            "   - REGLA PLACA BASE vs ALAS SALIENTES (CRÍTICO EN 4 VISTAS): si en Vista Frontal/Planta aparecen DOS anchos distintos (ej. un cuerpo U inferior más angosto `W_u` con redondeos en su base, y un ancho total mayor `W_total` de punta a punta de las pestañas superiores dobladas hacia afuera), el ancho de la **placa base (`ANCHO_BASE`) es `W_u` (el MENOR)**, NUNCA `W_total`! La diferencia `(W_total - W_u)/2` es lo que sobresale cada ala superior hacia afuera.\n"
            "   - `posicion_pestanas`: `outside` si las pestañas nacen por encima de la pared lateral, `inside` si van a ras.\n"
            "   - `direccion_pestanas_superiores`: `hacia_afuera` si doblan hacia el exterior del canal (perfil sombrero), `hacia_adentro` si doblan hacia adentro (perfil C), o `ninguna`.\n"
            "   - `tiene_dobladillo_hem`: `true` si alguna vista (Frontal/Lateral) muestra el borde de una pestaña doblado **180° sobre sí mismo** (dos líneas paralelas muy juntas con luz `gap` ~0.5–2 mm y retorno corto `length` ~2–5 mm). ¡Ese retorno 180° NO se suma a la altura total `ALTO_TOTAL` vertical de la pieza!\n"
            "   - `pestanas_segmentadas_con_muescas`: `true` SOLO si en Planta o Isométrica la pestaña superior está cortada en múltiples tramos separados por escotes anchos. ¡ATENCIÓN: una simple nota técnica general como `RELIEF SHAPE= RECTANGULAR W=1mm & D=1mm` es solo el alivio de raíz del doblez (en cuyo caso pon `false` si las paredes son continuas/únicas, NO pestañas segmentadas)!\n"
            "   - `tiene_chaflan_o_corte_oblicuo`: `true` si las paredes tienen un corte diagonal/chaflán (ej. 135° o 45°) en algún extremo.\n"
            "3. Lista `parametros` en MAYÚSCULAS con cotas reales en mm (incluye SIEMPRE `ANCHO_TOTAL_PESTANAS`, `ANCHO_EXTERIOR_CANAL`, `ANCHO_INTERIOR`, `ALTURA_TOTAL` y `LARGO_TOTAL` si aplican), `bbox_esperado_mm` [dx,dy,dz] (CONTRASTADO con `vector_resumen.bbox_3d_estimado_mm` y tomando el ANCHO EXTERIOR TOTAL con pestañas salientes, ej. 60 mm si la base es 40 pero las alas llegan a 60!), `pliegues_esperados`, `agujeros_esperados` y 3-6 `pasos_solidcraft_clave` breves.\n"
            "Sé conciso (no redactes ensayos largos)."
        )
        sys_p = "Eres ingeniero CAD sénior. Responde únicamente JSON válido y conciso siguiendo el esquema."
        used_model = settings.active_model_choice

        def _call(provider: Any) -> BlueprintSpec:
            nonlocal used_model
            used_model = getattr(provider, "tracking_id", "") or settings.active_model_choice
            return self._call_structured(
                provider,
                images=self._build_cropped_views(provider, input_file, evidencia, target_page=target_page),
                prompt=prompt,
                response_model=BlueprintSpec,
                system_prompt=sys_p,
                max_tokens=8192,
                low_reasoning=True,
            )

        bp = run_with_model_fallback(
            "vision",
            _call,
            task_type="fast_read",
            estimated_tokens=4000,
            request_timeout=90.0,
        )
        # Guardar compatible con UI (`plan_constructivo.json`)
        plan_compat = {
            "resumen_contextual": bp.que_estoy_viendo or bp.chequeo_4_vistas.resumen_4_vistas,
            "tipo_objeto": bp.subtipo_pieza or bp.familia_pieza,
            "cantidad_piezas_en_archivo": max(1, len(bp.paginas_piezas) if bp.modo_documento == "multi_pieza_por_pagina" else 1),
            "hay_multiples_piezas": bp.modo_documento == "multi_pieza_por_pagina",
            "piezas": [
                {
                    "nombre": bp.nombre_pieza,
                    "familia_pieza": bp.familia_pieza,
                    "espesor_mm": bp.espesor_mm,
                    "cotas_principales_mm": ", ".join(f"{p.nombre}={p.valor}{p.unidad}" for p in bp.parametros[:8]),
                    "cantidad_pliegues": bp.pliegues_esperados,
                    "cantidad_perforaciones": bp.agujeros_esperados,
                    "pasos_construccion": bp.pasos_solidcraft_clave,
                }
            ],
            "estrategia_cad_recomendada": "SolidCraft Nativo Directo",
            "pasos_parametricos": bp.pasos_solidcraft_clave,
            "advertencias_geometricas": [
                bp.chequeo_4_vistas.detalle_extremos,
                f"Datum altura: {bp.chequeo_4_vistas.datum_altura} | Pestañas: {bp.chequeo_4_vistas.posicion_pestanas}",
            ],
            "chequeo_4_vistas": bp.chequeo_4_vistas.model_dump(),
        }
        (self.cad_dir / "plan_constructivo.json").write_text(
            json.dumps(plan_compat, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return bp, used_model

    @staticmethod
    def _normalize_family(raw_family: str) -> str:
        clean = (raw_family or "").strip().lower()
        if clean in _VALID_FAMILIES:
            return clean
        if any(k in clean for k in ("chapa", "sheet", "pleg")):
            return "chapa_metalica"
        if any(k in clean for k in ("perfil", "frame", "viga", "estruct")):
            return "perfil_estructural"
        if any(k in clean for k in ("tub", "pipe", "conduct")):
            return "tuberia_conducto"
        if any(k in clean for k in ("plast", "molde", "shell")):
            return "plastico_moldeado"
        if any(k in clean for k in ("mader", "carpint", "mdf")):
            return "madera_carpinteria"
        return "solido_mecanizado"

    @staticmethod
    def _normalize_origen(raw: str) -> OrigenDato:
        low = (raw or "").strip().lower()
        for item in OrigenDato:
            if item.value == low:
                return item
        if "user" in low or "usu" in low:
            return OrigenDato.USUARIO
        if "vect" in low or "pdf" in low:
            return OrigenDato.GEOMETRIA_VECTORIAL
        if "vis" in low or "pix" in low:
            return OrigenDato.VISION
        if "sup" in low:
            return OrigenDato.SUPUESTO
        return OrigenDato.COTAS_PLANO

    @staticmethod
    def _cmd_to_tipo_op(cmd: str) -> TipoOperacion:
        low = (cmd or "").lower()
        if low == "sheet.manage_rules":
            return TipoOperacion.REGLA_CHAPA
        if low == "sheet.flange":
            return TipoOperacion.PESTANA_ARISTA
        if low == "sheet.fold":
            return TipoOperacion.PLIEGUE_CHAPA
        if low == "sheet.unfold":
            return TipoOperacion.DESPLEGAR_CHAPA
        if low == "sheet.refold":
            return TipoOperacion.REPLEGAR_CHAPA
        if low == "sheet.hem":
            return TipoOperacion.DOBLADILLO_CHAPA
        if low == "sheet.flat_pattern":
            return TipoOperacion.DESARROLLO_PLANO
        if low == "solid.hole":
            return TipoOperacion.AGUJERO
        if low == "solid.fillet":
            return TipoOperacion.REDONDEO
        if low == "solid.chamfer":
            return TipoOperacion.CHAFLAN
        if low == "solid.shell":
            return TipoOperacion.VACIADO_SHELL
        if low == "solid.pipe":
            return TipoOperacion.TUBERIA
        if low == "solid.revolve":
            return TipoOperacion.REVOLUCION
        if low.startswith("frame."):
            return TipoOperacion.MIEMBRO_ESTRUCTURAL
        if low.startswith("sketch."):
            return TipoOperacion.SKETCH
        return TipoOperacion.EXTRUSION

    @staticmethod
    def _infer_thickness_from_params(params_dict: Dict[str, ParametroNombrado]) -> Optional[float]:
        """Deduce el espesor real (exterior - interior)/2 si existen pares de cotas en un canal/pared."""
        ext_vals: Dict[str, float] = {}
        int_vals: Dict[str, float] = {}
        for pname, pobj in params_dict.items():
            if not isinstance(pobj.valor, (int, float)) or isinstance(pobj.valor, bool):
                continue
            up = pname.upper()
            if "EXT" in up:
                base = up.replace("_EXTERIOR", "").replace("_EXT", "").replace("EXTERIOR", "").replace("EXT", "")
                ext_vals[base] = float(pobj.valor)
            elif "INT" in up:
                base = up.replace("_INTERIOR", "").replace("_INT", "").replace("INTERIOR", "").replace("INT", "")
                int_vals[base] = float(pobj.valor)
        for base, v_ext in ext_vals.items():
            if base in int_vals:
                cand = round((v_ext - int_vals[base]) / 2.0, 4)
                if 0.5 <= cand <= 12.0:
                    return cand
        return None

    @staticmethod
    def _sanitize_solidcraft_script(commands: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Inserta `sketch.finish` faltantes tras bloques `sketch.create` y normaliza comandos a SolidCraft 0.64.0."""
        sanitized: List[Dict[str, Any]] = []
        in_sketch = False
        for item in commands or []:
            if not isinstance(item, dict):
                continue
            raw_name = str(item.get("command") or "").strip()
            if not raw_name:
                continue
            raw_params = dict(item.get("params") or {}) if isinstance(item.get("params"), dict) else {}
            for norm_item in expand_solidcraft_command(raw_name, raw_params):
                cname = norm_item["command"]
                cparams = norm_item["params"]
                if cname == "sketch.create":
                    if in_sketch:
                        sanitized.append({"command": "sketch.finish", "params": {}})
                    sanitized.append({"command": cname, "params": cparams})
                    in_sketch = True
                elif cname == "sketch.finish":
                    if in_sketch:
                        sanitized.append({"command": "sketch.finish", "params": {}})
                        in_sketch = False
                elif cname.startswith("sketch."):
                    sanitized.append({"command": cname, "params": cparams})
                else:
                    if in_sketch:
                        sanitized.append({"command": "sketch.finish", "params": {}})
                        in_sketch = False
                    sanitized.append({"command": cname, "params": cparams})
        if in_sketch:
            sanitized.append({"command": "sketch.finish", "params": {}})
        return sanitized

    def _build_spec_dict(
        self,
        job_id: str,
        bp: BlueprintSpec,
        commands: List[Dict[str, Any]],
        extra_params: Optional[List[BlueprintParam]] = None,
        user_specs: str = "",
        approved: bool = False,
    ) -> ModelSpec:
        familia = self._normalize_family(bp.familia_pieza)
        params_dict: Dict[str, ParametroNombrado] = {}
        for p_item in list(bp.parametros) + list(extra_params or []):
            pname = (p_item.nombre or "").strip()
            if not pname:
                continue
            val = p_item.valor
            if isinstance(val, (list, tuple, dict, bool)) or val is None:
                continue
            if isinstance(val, str):
                try:
                    val = float(val.replace(",", "."))
                except Exception:
                    pass
            params_dict[pname] = ParametroNombrado(
                nombre=pname,
                valor=val,
                unidad=p_item.unidad or "mm",
                origen=self._normalize_origen(p_item.origen),
                confianza=max(0.0, min(1.0, float(p_item.confianza))),
                descripcion=p_item.descripcion or "",
            )

        espesor_val: Any = bp.espesor_mm
        if espesor_val is None:
            for k in ("T", "ESPESOR", "WALL"):
                if k in params_dict and isinstance(params_dict[k].valor, (int, float)):
                    espesor_val = k
                    break
        if espesor_val is None and familia == "chapa_metalica":
            inferred_t = self._infer_thickness_from_params(params_dict)
            if inferred_t is not None:
                espesor_val = inferred_t
        if espesor_val is None:
            espesor_val = 2.0 if familia == "chapa_metalica" else 5.0

        ops: List[OperacionParametrica] = []
        cmds_key: List[str] = []
        for idx, c in enumerate(commands, 1):
            cname = str(c.get("command") or "")
            if not cname:
                continue
            cmds_key.append(cname)
            cparams = c.get("params") if isinstance(c.get("params"), dict) else {}
            ops.append(
                OperacionParametrica(
                    id=f"op_{idx:02d}_{cname.replace('.', '_')}",
                    tipo=self._cmd_to_tipo_op(cname),
                    comando_mcp=cname,
                    descripcion=f"{cname}",
                    plano_o_cara=str(cparams.get("plane") or "GLOBAL"),
                    parametros=cparams,
                )
            )

        verif = ExpectedVerification(
            bbox_mm=list(bp.bbox_esperado_mm[:3]) if len(bp.bbox_esperado_mm) >= 3 else [],
            is_sheet_metal=(familia == "chapa_metalica"),
            expected_holes_count=max(0, int(bp.agujeros_esperados or 0)),
            expected_bends_count=max(0, int(bp.pliegues_esperados or 0)),
            critical_checks=[c for c in [bp.chequeo_4_vistas.detalle_extremos] if c],
        )

        spec = ModelSpec(
            job_id=job_id,
            nombre_pieza=bp.nombre_pieza or job_id,
            unidades="mm",
            estrategia=EstrategiaConstruccion(
                que_estoy_viendo=bp.que_estoy_viendo or bp.nombre_pieza,
                familia_pieza=familia,
                subtipo_pieza=bp.subtipo_pieza or "general",
                enfoque_modelado="solidcraft_nativo_directo",
                comandos_solidcraft_clave=list(dict.fromkeys(cmds_key)),
                antipatrones_evitados=[],
            ),
            material=EspecificacionMaterial(
                tipo=familia,
                nombre=bp.material_nombre or "Acero",
                espesor=espesor_val,
                k_factor=float(bp.k_factor or 0.4),
                radio_doblado_interior=float(bp.radio_doblado_mm or 1.0),
            ),
            parametros=params_dict,
            operaciones=ops,
            ambiguedades=[
                Ambiguedad(
                    id=f"amb_{i}",
                    descripcion=a,
                    como_se_estimo_o_midio="Lectura 4 vistas",
                    valor_estimado="",
                    requiere_confirmacion_usuario=False,
                )
                for i, a in enumerate(bp.ambiguedades, 1)
            ],
            supuestos=[
                Supuesto(
                    id=f"sup_{i}",
                    parametro_afectado="general",
                    valor_asumido="",
                    justificacion=s,
                    nivel_confianza=0.85,
                )
                for i, s in enumerate(bp.supuestos, 1)
            ],
            resumen_para_usuario=bp.que_estoy_viendo or bp.chequeo_4_vistas.resumen_4_vistas,
            aprobado_por_usuario=approved,
            solidcraft_script=list(commands),
            verificacion_esperada=verif,
            origen_interpretacion="ia_multimodal",
            error_interpretacion=None,
        )
        if user_specs:
            from .interprete_agent import Interprete3DAgent

            Interprete3DAgent(job_dir=Path("."))._apply_user_specs_overrides(spec, user_specs)
        return spec

    def _run_eval_cli(self, sc_path: Optional[str]) -> Dict[str, Any]:
        """Ejecuta `solidcraft-cli eval` para obtener timeline, warnings y face_types reales."""
        if not sc_path or not Path(sc_path).exists() or not SOLIDCRAFT_CLI_PATH.exists():
            return {}
        try:
            proc = subprocess.run(
                [str(SOLIDCRAFT_CLI_PATH), "eval", str(sc_path)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=25,
                **hidden_subprocess_kwargs(),
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return json.loads(proc.stdout)
        except Exception as exc:
            logger.debug(f"[SolidCraftDirectAgent] eval omitido: {exc}")
        return {}

    @staticmethod
    def _estimate_unfold_zones(resolved_cmds: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """Calcula analíticamente las bandas reales |X| en `sheet.unfold` (XY) desde contour XZ + pestañas."""
        t_val, r_val, k_val = 2.0, 1.0, 0.4
        sketches_xz: Dict[str, List[Tuple[float, float]]] = {}
        cur_sketch: Optional[str] = None
        cur_plane = ""
        for cmd in resolved_cmds or []:
            cname = str(cmd.get("command") or "")
            cp = cmd.get("params") or {}
            if cname == "sheet.manage_rules":
                for key, target in (("thickness", "t"), ("bend_radius", "r"), ("k_factor", "k")):
                    v = cp.get(key)
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        if target == "t" and float(v) > 0:
                            t_val = float(v)
                        elif target == "r" and float(v) >= 0:
                            r_val = float(v)
                        elif target == "k" and 0 < float(v) <= 1.0:
                            k_val = float(v)
            elif cname == "sketch.create":
                cur_plane = str(cp.get("plane") or "").upper()
                cur_sketch = str(cp.get("name") or "__last__") if cur_plane == "XZ" else None
                if cur_sketch:
                    sketches_xz.setdefault(cur_sketch, [])
            elif cname == "sketch.line" and cur_sketch:
                for pt in cp.get("points") or []:
                    if isinstance(pt, (list, tuple)) and len(pt) >= 2 and isinstance(pt[0], (int, float)) and isinstance(pt[1], (int, float)):
                        sketches_xz[cur_sketch].append((float(pt[0]), float(pt[1])))
            elif not cname.startswith("sketch."):
                cur_sketch = None

        w_val: Optional[float] = None
        h_val: Optional[float] = None
        for cmd in resolved_cmds or []:
            if cmd.get("command") == "sheet.flange":
                cp = cmd.get("params") or {}
                if str(cp.get("type") or "").lower() == "contour":
                    sk_name = str(cp.get("sketch") or "")
                    pts = sketches_xz.get(sk_name) or (list(sketches_xz.values())[0] if sketches_xz else [])
                    if len(pts) >= 3:
                        us = [p[0] for p in pts]
                        vs = [abs(p[1]) for p in pts]
                        w_cand = max(us) - min(us)
                        h_cand = max(vs)
                        if w_cand > 2.0 and h_cand > 2.0:
                            w_val = w_cand
                            h_val = h_cand
                            break
        if w_val is None or h_val is None:
            return None

        flange_h = 10.0
        for cmd in resolved_cmds or []:
            if cmd.get("command") == "sheet.flange":
                cp = cmd.get("params") or {}
                if str(cp.get("type") or "").lower() == "edge":
                    edges_c = cp.get("edges") or []
                    if any(isinstance(ep, (list, tuple)) and len(ep) >= 3 and float(ep[2]) > 3.0 for ep in edges_c):
                        hc = cp.get("height")
                        if isinstance(hc, (int, float)) and not isinstance(hc, bool) and 2.0 <= float(hc) <= 40.0:
                            flange_h = float(hc)
                            break

        ba = (math.pi / 2.0) * (r_val + k_val * t_val)
        floor_half = max(0.0, w_val * 0.5 - (t_val + r_val))
        wall_start = floor_half + ba
        wall_end = wall_start + max(0.0, h_val - 2.0 * (t_val + r_val))
        flange_start = wall_end + ba
        flange_end = flange_start + max(2.0, flange_h - (t_val + r_val))
        return {
            "floor": [0.0, round(floor_half, 2)],
            "vertical_wall": [round(wall_start, 2), round(wall_end, 2)],
            "top_bend": [round(wall_end, 2), round(flange_start, 2)],
            "outer_flange": [round(flange_start, 2), round(flange_end, 2)],
            "recommended_notch_x": [round(flange_start - 1.0, 2), round(flange_end + 6.0, 2)],
            "recommended_hole_x": round((flange_start + flange_end) * 0.5, 2),
        }

    @staticmethod
    def _find_unfold_cut_on_wall(resolved_cmds: List[Dict[str, Any]], flange_in: float) -> Optional[float]:
        """Retorna la primera |X| de corte/agujero en `sheet.unfold` que cae por debajo de `flange_in - 1.5`."""
        unfold_idxs = [i for i, c in enumerate(resolved_cmds or []) if c.get("command") == "sheet.unfold"]
        if not unfold_idxs:
            return None
        u0 = unfold_idxs[0]
        ref_idxs = [i for i, c in enumerate(resolved_cmds) if i > u0 and c.get("command") == "sheet.refold"]
        end_i = ref_idxs[0] if ref_idxs else len(resolved_cmds)
        for sc_cmd in resolved_cmds[u0 + 1 : end_i]:
            cname = sc_cmd.get("command")
            cparams = sc_cmd.get("params") or {}
            if cname == "sketch.circle.center":
                ctr = cparams.get("center") or []
                if isinstance(ctr, (list, tuple)) and len(ctr) >= 2 and isinstance(ctr[0], (int, float)):
                    ax = abs(float(ctr[0]))
                    if ax < flange_in - 1.5:
                        return ax
            elif cname == "sketch.rectangle.two_point":
                p0r, p1r = cparams.get("p0") or [], cparams.get("p1") or []
                if (
                    isinstance(p0r, (list, tuple))
                    and isinstance(p1r, (list, tuple))
                    and len(p0r) >= 2
                    and len(p1r) >= 2
                    and isinstance(p0r[0], (int, float))
                    and isinstance(p1r[0], (int, float))
                ):
                    max_ax = max(abs(float(p0r[0])), abs(float(p1r[0])))
                    if max_ax < flange_in - 1.5:
                        return max_ax
        return None

    def _compile_and_evaluate(
        self,
        job_id: str,
        bp: BlueprintSpec,
        commands: List[Dict[str, Any]],
        extra_params: Optional[List[BlueprintParam]],
        user_specs: str,
    ) -> Tuple[ModelSpec, CompilationResult, Dict[str, Any], List[str]]:
        """Compila el script nativo en SolidCraft headless y verifica geometría, timeline y flat_pattern."""
        clean_cmds = self._sanitize_solidcraft_script(commands)
        spec = self._build_spec_dict(job_id, bp, clean_cmds, extra_params=extra_params, user_specs=user_specs)
        compiler = ModelCompiler(client=SolidCraftClient(), work_dir=str(self.job_dir), force_headless=True)
        comp_res = compiler.compile(spec.model_dump())
        eval_data = self._run_eval_cli(comp_res.sc_path) if comp_res.success else {}

        try:
            resolved_cmds, _ = resolve_solidcraft_script(clean_cmds, spec.model_dump().get("parametros") or {})
        except Exception:
            resolved_cmds = clean_cmds

        unfold_zones = self._estimate_unfold_zones(resolved_cmds)
        if unfold_zones is not None:
            if not isinstance(comp_res.medidas, dict):
                comp_res.medidas = {}
            comp_res.medidas["unfold_zones"] = unfold_zones

        issues: List[str] = []
        if not comp_res.success:
            issues.extend(comp_res.errores or ["Error de compilación SolidCraft."])
            err_blob = " ".join(issues).lower()
            if "across a bend" in err_blob or "at a slant" in err_blob:
                notch_hint = (
                    f" usando `recommended_notch_x={unfold_zones['recommended_notch_x']}`"
                    if unfold_zones
                    else ""
                )
                issues.append(
                    "SolidCraft prohíbe un corte oblicuo (`YZ`) atravesando un doblez vivo (`bend`). "
                    f"En `sheet.unfold`, recorta TAMBIÉN la tira de pestaña superior sobre la zona del chaflán (`[Y_fin_ultima_pestana .. L+2]`){notch_hint} "
                    "para que tras `sheet.refold` el corte diagonal solo corte las paredes verticales planas."
                )
            if unfold_zones and bp.chequeo_4_vistas.direccion_pestanas_superiores == "hacia_afuera":
                flange_in = max(0.0, float(unfold_zones["outer_flange"][0]) - 1.0)
                bad_x = self._find_unfold_cut_on_wall(resolved_cmds, flange_in)
                if bad_x is not None:
                    issues.append(
                        f"Además, tus cortes/agujeros en sheet.unfold caen en |X|={bad_x:.1f} mm (sobre las PAREDES VERTICALES!), "
                        f"pero la pestaña exterior está en |X|={unfold_zones['outer_flange']} mm. "
                        f"Mueve muescas a |X|={unfold_zones['recommended_notch_x']} y centros de agujeros a |X|≈{unfold_zones['recommended_hole_x']} mm!"
                    )
            return spec, comp_res, eval_data, issues

        # Timeline errors / warnings desde eval
        for feat in eval_data.get("timeline") or []:
            if not isinstance(feat, dict):
                continue
            if feat.get("error"):
                issues.append(f"Feature '{feat.get('name')}' error: {feat['error']}")
            warn = str(feat.get("warning") or "")
            if warn and ("refused" in warn.lower() or "flat pattern" in warn.lower() or "rebuilds" in warn.lower()):
                issues.append(f"Feature '{feat.get('name')}' rompió chapa/flat_pattern: {warn}")

        bodies = (eval_data.get("bodies") or comp_res.medidas.get("bodies") or [])
        if not bodies:
            issues.append("SolidCraft no generó ningún cuerpo sólido (`bodies` vacío).")
            return spec, comp_res, eval_data, issues

        b0 = bodies[0]
        if not b0.get("closed", True):
            issues.append("El cuerpo generado está abierto (`closed=False`).")

        is_sheet = self._normalize_family(bp.familia_pieza) == "chapa_metalica"
        if is_sheet and not b0.get("sheet_metal", False):
            issues.append("Se esperaba pieza de chapa metálica (`sheet_metal=True`), pero quedó como sólido común.")

        channel_w: Optional[float] = None
        length_val: Optional[float] = None
        for k, p in spec.parametros.items():
            if not isinstance(p.valor, (int, float)) or isinstance(p.valor, bool):
                continue
            up = k.upper()
            if any(tok in up for tok in ("ANCHO_EXT", "ANCHO_CANAL", "ANCHO_U", "WIDTH_EXT")):
                channel_w = float(p.valor)
            elif up.startswith("LARGO") and (length_val is None or "TOTAL" in up):
                length_val = float(p.valor)

        # Verificar extensión bbox inesperadamente negativa, dirección de pestañas o desvío dimensional
        raw_bb = b0.get("bbox") or {}
        bmin, bmax = raw_bb.get("min") or [], raw_bb.get("max") or []
        if len(bmin) == 3 and len(bmax) == 3:
            if float(bmin[2]) < -1.0 and bp.chequeo_4_vistas.datum_altura != "centro":
                issues.append(
                    f"bbox.min.z={bmin[2]:.2f} negativo: una pared/pestaña dobló hacia -Z en vez de +Z; invierte `flip` en `sheet.flange`."
                )
            dx = abs(float(bmax[0]) - float(bmin[0]))
            dy = abs(float(bmax[1]) - float(bmin[1]))
            dz = abs(float(bmax[2]) - float(bmin[2]))
            real_dims = sorted([dx, dy, dz])
            if len(bp.bbox_esperado_mm) == 3 and all(float(x) > 0 for x in bp.bbox_esperado_mm):
                exp_dims = sorted([float(x) for x in bp.bbox_esperado_mm])
                omit_outward_mid = (
                    bp.chequeo_4_vistas.direccion_pestanas_superiores == "hacia_afuera"
                    and channel_w is not None
                    and exp_dims[1] <= channel_w + 2.0
                    and real_dims[1] > channel_w + 2.0
                )
                for idx_dim, (ed, rd) in enumerate(zip(exp_dims, real_dims)):
                    if idx_dim == 1 and omit_outward_mid:
                        continue
                    if abs(rd - ed) > max(2.0, 0.14 * ed):
                        issues.append(
                            f"Desvío dimensional >14%: real ordenado {[round(x, 1) for x in real_dims]} mm vs esperado {[round(x, 1) for x in exp_dims]} mm."
                        )
                        break

            # Verificación 1: Pestañas superiores declaradas HACIA AFUERA doblaron hacia ADENTRO
            if bp.chequeo_4_vistas.direccion_pestanas_superiores == "hacia_afuera" and channel_w is not None and channel_w > 2.0:
                horiz = sorted([dx, dy])
                width_is_shorter = length_val is None or length_val > channel_w + 2.0
                inward_detected = (
                    all(h <= channel_w + 2.0 for h in horiz)
                    or (width_is_shorter and horiz[0] <= channel_w + 2.0 and horiz[1] > channel_w + 2.0)
                )
                if inward_detected:
                    issues.append(
                        f"Las pestañas superiores se doblaron hacia ADENTRO (ancho={horiz[0]:.1f} mm <= canal={channel_w:.1f} mm) "
                        f"en vez de hacia AFUERA; invierte `flip` en las `sheet.flange` de las pestañas superiores."
                    )

            # Verificación A: En sheet.unfold con pestañas exteriores, los cortes/agujeros no deben caer en las paredes verticales
            if is_sheet and bp.chequeo_4_vistas.direccion_pestanas_superiores == "hacia_afuera":
                fs = (comp_res.flat_pattern_info or {}).get("flat_size_mm") or []
                if isinstance(fs, (list, tuple)) and len(fs) >= 2:
                    s0, s1 = float(fs[0]), float(fs[1])
                    l_ref = length_val if length_val is not None else max(dx, dy)
                    flat_w = s1 if abs(s0 - l_ref) <= abs(s1 - l_ref) else s0
                    flat_half = flat_w * 0.5
                    flange_h = 10.0
                    for c in resolved_cmds:
                        if c.get("command") == "sheet.flange" and str((c.get("params") or {}).get("type") or "").lower() == "edge":
                            edges_c = (c.get("params") or {}).get("edges") or []
                            if any(isinstance(ep, (list, tuple)) and len(ep) >= 3 and float(ep[2]) > 3.0 for ep in edges_c):
                                h_cand = (c.get("params") or {}).get("height")
                                if isinstance(h_cand, (int, float)) and not isinstance(h_cand, bool) and 2.0 <= float(h_cand) <= 40.0:
                                    flange_h = float(h_cand)
                                    break
                    flange_in = max(0.0, flat_half - flange_h - 2.0)
                    hole_x = max(0.0, flat_half - flange_h * 0.5)
                    bad_x = self._find_unfold_cut_on_wall(resolved_cmds, flange_in)
                    if bad_x is not None:
                        issues.append(
                            f"Tus cortes/agujeros en sheet.unfold caen en |X|={bad_x:.1f} mm (sobre las PAREDES VERTICALES!), "
                            f"pero el desarrollo plano real mide {flat_w:.1f} mm de ancho (semiancho X=±{flat_half:.1f} mm). "
                            f"Mueve muescas a |X|=[{flange_in:.1f}, {flat_half + 6.0:.1f}] y centros de agujeros a |X|≈{hole_x:.1f} mm!"
                        )

            # Verificación B: Corte en plano YZ con coordenadas v (eje +Z) negativas bajo Z=0
            if float(bmin[2]) >= -0.5:
                in_yz_sketch = False
                yz_v_vals: List[float] = []
                for sc_cmd in resolved_cmds:
                    cname_b = sc_cmd.get("command")
                    cparams_b = sc_cmd.get("params") or {}
                    if cname_b == "sketch.create":
                        in_yz_sketch = str(cparams_b.get("plane") or "").upper() == "YZ"
                        yz_v_vals = []
                    elif in_yz_sketch and cname_b == "sketch.line":
                        for pt in cparams_b.get("points") or []:
                            if isinstance(pt, (list, tuple)) and len(pt) >= 2 and isinstance(pt[1], (int, float)):
                                yz_v_vals.append(float(pt[1]))
                    elif in_yz_sketch and cname_b == "sketch.rectangle.two_point":
                        for pk in ("p0", "p1"):
                            pt = cparams_b.get(pk) or []
                            if isinstance(pt, (list, tuple)) and len(pt) >= 2 and isinstance(pt[1], (int, float)):
                                yz_v_vals.append(float(pt[1]))
                    elif cname_b == "sketch.finish":
                        pass
                    elif cname_b == "solid.extrude" and in_yz_sketch:
                        is_cut = str(cparams_b.get("operation") or "").lower() == "cut"
                        if is_cut and yz_v_vals and all(v <= 0.0 for v in yz_v_vals) and any(v < -0.5 for v in yz_v_vals):
                            issues.append(
                                "Tu corte en plano YZ tiene coordenadas v (eje +Z) negativas (corta aire bajo Z=0). "
                                "En YZ, [u, v] = [+Y, +Z] POSITIVO (ej. Z entre 14 y 22, NO -20)!"
                            )
                            break
                        in_yz_sketch = False
                    elif not str(cname_b or "").startswith("sketch."):
                        in_yz_sketch = False

        # Verificación C: Extremo cerrado faltante cuando Fase 1 detectó pared de cierre
        if (
            is_sheet
            and (bp.chequeo_4_vistas.extremo_a_cerrado or bp.chequeo_4_vistas.extremo_b_cerrado)
            and any(
                c.get("command") == "sheet.flange" and str((c.get("params") or {}).get("type") or "").lower() == "contour"
                for c in resolved_cmds
            )
        ):
            has_bottom_edge_flange = False
            for c in resolved_cmds:
                if c.get("command") == "sheet.flange" and str((c.get("params") or {}).get("type") or "").lower() == "edge":
                    edges_c = (c.get("params") or {}).get("edges") or []
                    if any(isinstance(ep, (list, tuple)) and len(ep) >= 3 and float(ep[2]) <= 3.0 for ep in edges_c):
                        has_bottom_edge_flange = True
                        break
            if not has_bottom_edge_flange:
                issues.append(
                    "Fase 1 detectó un extremo cerrado por pared vertical, pero falta una `sheet.flange(type='edge')` "
                    "sobre la arista inferior del piso (ej. `edges=[[0, 0, 0]], height=H, position='outside', flip=true`) para cerrar ese extremo."
                )

        # Verificación 2: Muescas entre pestañas segmentadas
        if bp.chequeo_4_vistas.pestanas_segmentadas_con_muescas:
            unfold_idxs = [i for i, c in enumerate(clean_cmds) if c.get("command") == "sheet.unfold"]
            has_unfold_notch_cut = False
            if unfold_idxs:
                u0 = unfold_idxs[0]
                refold_idxs = [i for i, c in enumerate(clean_cmds) if i > u0 and c.get("command") == "sheet.refold"]
                end_i = refold_idxs[0] if refold_idxs else len(clean_cmds)
                sub = clean_cmds[u0 + 1 : end_i]
                has_rect_or_line = any(c.get("command") in ("sketch.rectangle.two_point", "sketch.line") for c in sub)
                has_cut = any(
                    c.get("command") == "solid.extrude"
                    and str((c.get("params") or {}).get("operation") or "").lower() == "cut"
                    for c in sub
                )
                has_unfold_notch_cut = has_rect_or_line and has_cut
            if not has_unfold_notch_cut:
                issues.append(
                    "El plano muestra pestañas segmentadas con muescas/escotes, pero falta `sheet.unfold` + "
                    "`sketch.rectangle.two_point`/`sketch.line` + `solid.extrude(operation='cut')` + `sheet.refold`."
                )

        # Verificación 3: Chaflán oblicuo en extremo abierto modelado erróneamente como pared doblada (angle != 90)
        if bp.chequeo_4_vistas.tiene_chaflan_o_corte_oblicuo and (
            not bp.chequeo_4_vistas.extremo_a_cerrado or not bp.chequeo_4_vistas.extremo_b_cerrado
        ):
            for c in clean_cmds:
                if c.get("command") == "sheet.flange" and str((c.get("params") or {}).get("type") or "").lower() == "edge":
                    ang = (c.get("params") or {}).get("angle")
                    if isinstance(ang, (int, float)) and not isinstance(ang, bool) and abs(float(ang) - 90.0) > 5.0:
                        issues.append(
                            f"Usaste `sheet.flange(angle={ang})` cerrando un extremo con pared inclinada en vez de un corte diagonal "
                            "`solid.extrude(operation='cut')` sobre plano `YZ`/`XZ` tras `sheet.refold`."
                        )
                        break

        if bp.agujeros_esperados > 0:
            ftypes = b0.get("face_types") or {}
            if ftypes and int(ftypes.get("cylinder", 0) or 0) == 0:
                issues.append(
                    f"Se esperaban {bp.agujeros_esperados} perforaciones, pero `face_types.cylinder` es 0."
                )

        if is_sheet:
            fp_info = comp_res.flat_pattern_info or {}
            fp_err = str(fp_info.get("error") or "")
            if fp_err:
                issues.append(f"sheet.flat_pattern falló: {fp_err}")
            elif not fp_info and not any(c.get("command") == "sheet.flat_pattern" for c in clean_cmds):
                # Verificar también via advertencias si se omitió flat_pattern
                for aw in comp_res.advertencias or []:
                    if "flat" in str(aw).lower() and ("refused" in str(aw).lower() or "error" in str(aw).lower()):
                        issues.append(f"Advertencia flat DXF: {aw}")

        return spec, comp_res, eval_data, issues

    @staticmethod
    def _score_build(
        comp_res: CompilationResult,
        eval_data: Dict[str, Any],
        issues: List[str],
        is_sheet: bool,
        expected_bbox: List[float],
    ) -> Tuple[int, int, int, int, int, int]:
        compiled = 1 if comp_res.success else 0
        bodies = (eval_data.get("bodies") or comp_res.medidas.get("bodies") or [])
        closed = 1 if (bodies and bodies[0].get("closed", False)) else 0
        sheet_ok = 1 if (not is_sheet or (bodies and bodies[0].get("sheet_metal", False))) else 0
        no_issues = 1 if not issues else 0
        has_fp = 1 if (not is_sheet or bool(comp_res.flat_pattern_info)) else 0
        bbox_err = 0
        if bodies and len(expected_bbox) == 3:
            bb = bodies[0].get("bbox") or {}
            bmin, bmax = bb.get("min") or [], bb.get("max") or []
            if len(bmin) == 3 and len(bmax) == 3:
                r = sorted([abs(bmax[0] - bmin[0]), abs(bmax[1] - bmin[1]), abs(bmax[2] - bmin[2])])
                e = sorted([float(x) for x in expected_bbox])
                bbox_err = int(round(sum(abs(rv - ev) for rv, ev in zip(r, e))))
        failed_step_idx = 0
        if not compiled:
            for err_s in comp_res.errores or []:
                import re as _re_sc
                m_idx = _re_sc.search(r"solidcraft-cli\[(\d+)\]", str(err_s))
                if m_idx:
                    failed_step_idx = max(failed_step_idx, int(m_idx.group(1)))
        return (compiled, closed, sheet_ok, no_issues, has_fp, -len(issues) * 10 - bbox_err + failed_step_idx)

    def _backup_cad_dir(self, backup_dir: Path) -> None:
        if backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)
        shutil.copytree(self.cad_dir, backup_dir)

    def _restore_cad_dir(self, backup_dir: Path) -> None:
        if not backup_dir.exists():
            return
        shutil.rmtree(self.cad_dir, ignore_errors=True)
        shutil.copytree(backup_dir, self.cad_dir)

    @staticmethod
    def _script_signature(commands: List[Dict[str, Any]], issues: List[str]) -> str:
        raw = json.dumps({"c": commands, "i": issues[:2]}, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    @staticmethod
    def _detect_end_wall_orthographic_clue(bp: BlueprintSpec) -> str:
        """Detecta señales ortográficas clásicas de pared extrema doblada (ej. LARGO_BASE < LARGO_TOTAL por 1-3.5 mm)."""
        base_l: Optional[float] = None
        total_l: Optional[float] = None
        for p in bp.parametros or []:
            if not isinstance(p.valor, (int, float)) or isinstance(p.valor, bool):
                continue
            up = (p.nombre or "").upper()
            if any(k in up for k in ("LARGO_BASE", "LARGO_PISO", "BASE_INFERIOR", "LONG_BASE")):
                base_l = float(p.valor)
            elif any(k in up for k in ("LARGO_TOTAL", "LARGO_CANAL", "LONGITUD_TOTAL")):
                total_l = float(p.valor)
        if base_l is not None and total_l is not None and 0.5 <= (total_l - base_l) <= 3.5:
            diff = round(total_l - base_l, 2)
            return (
                f"ALERTA ORTOGRÁFICA DE PARED TRASERA: el plano acota base={base_l} mm vs largo total={total_l} mm "
                f"(diferencia={diff} mm). En chapa plegada esto suele indicar una PARED TRASERA VERTICAL a 90° "
                f"doblando desde el extremo del piso (ej. `sheet.flange(type='edge', edges=[[0, 0, 0]], height=H, position='outside', flip=true)`). "
                "VERIFICA OBLIGATORIAMENTE en la Vista Frontal (perfil U) si existe línea horizontal superior cerrando la U!"
            )
        if bp.chequeo_4_vistas.extremo_a_cerrado or bp.chequeo_4_vistas.extremo_b_cerrado:
            return (
                "ALERTA DE EXTREMO CERRADO: Fase 1 marcó al menos un extremo cerrado por pared vertical "
                "(`sheet.flange(type='edge')` desde la arista inferior `[0, 0, 0]`)."
            )
        return ""

    @staticmethod
    def _observe_live_mcp(mcp: SolidCraftMcpClient, executed_cmds: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Consulta el estado real del kernel SolidCraft (BBox, chapa, face_types, aristas B-Rep y estado unfold)."""
        obs: Dict[str, Any] = {
            "total_commands": len(executed_cmds),
            "is_unfolded": (
                sum(1 for c in executed_cmds if c.get("command") == "sheet.unfold")
                > sum(1 for c in executed_cmds if c.get("command") == "sheet.refold")
            ),
            "bbox": None,
            "size_mm": None,
            "sheet_metal": None,
            "closed": None,
            "face_types": None,
            "edges_sample": [],
        }
        try:
            meas = mcp.execute("inspect.measure", {})
            bodies = (meas.get("bodies") or []) if isinstance(meas, dict) else []
            if bodies:
                b0 = bodies[0]
                bb = b0.get("bbox") or {}
                bmin, bmax = bb.get("min") or [], bb.get("max") or []
                if len(bmin) == 3 and len(bmax) == 3:
                    obs["bbox"] = {
                        "min": [round(float(x), 2) for x in bmin],
                        "max": [round(float(x), 2) for x in bmax],
                    }
                    obs["size_mm"] = [
                        round(abs(float(bmax[0]) - float(bmin[0])), 2),
                        round(abs(float(bmax[1]) - float(bmin[1])), 2),
                        round(abs(float(bmax[2]) - float(bmin[2])), 2),
                    ]
                    if obs["is_unfolded"]:
                        obs["unfolded_xy_bounds"] = {
                            "x": [obs["bbox"]["min"][0], obs["bbox"]["max"][0]],
                            "y": [obs["bbox"]["min"][1], obs["bbox"]["max"][1]],
                        }
                obs["sheet_metal"] = b0.get("sheet_metal")
                obs["closed"] = b0.get("closed")
                obs["face_types"] = b0.get("face_types")
        except Exception:
            pass
        try:
            topo = mcp.body_topology("Body1")
            obs["edges_sample"] = ModelCompiler._summarize_topology_edges(topo, limit=10)
        except Exception:
            pass
        return obs

    def _capture_live_collage(self, mcp: SolidCraftMcpClient) -> Optional[Path]:
        """Toma 4 capturas desde la sesión MCP activa y arma el collage 2x2."""
        from .visual_cad_designer import VisualCadDesignerAgent

        view_map = {"isometric": "iso", "front": "front", "top": "top", "right": "right"}
        for vname, cli_v in view_map.items():
            out_p = self.cad_dir / f"render_{vname}.png"
            try:
                mcp.screenshot(out_p, view=cli_v)
            except Exception:
                pass
        return VisualCadDesignerAgent.build_render_collage_2x2(self.cad_dir)

    def _run_interactive_mcp_session(
        self,
        input_file: Path,
        evidencia: EvidenciaResult,
        bp: BlueprintSpec,
        evidence_str: str,
        user_specs: str,
        target_page: Optional[int],
        progress_cb: Optional[Callable[[str, str], None]],
        cancel_check: Optional[Callable[[], bool]],
        max_turns: int = 8,
    ) -> Tuple[List[Dict[str, Any]], List[BlueprintParam], str]:
        """
        Construye la pieza paso a paso sobre una sesión viva de SolidCraft MCP (`execute`/`undo`/`reset`/`screenshot`/`finish`),
        midiendo BBox, aristas B-Rep reales y chapa desplegada en cada turno, e imponiendo una auditoría visual
        obligatoria de pared trasera y 4 vistas antes de finalizar.
        """
        end_wall_clue = self._detect_end_wall_orthographic_clue(bp)
        history_batches: List[List[Dict[str, Any]]] = []
        extra_params: List[BlueprintParam] = []
        turn_log: List[str] = []
        last_feedback = "Sesión MCP nueva (diseño vacío). Comienza por el Paso 1 (regla de chapa + perfil base)."
        live_collage_path: Optional[Path] = None
        back_wall_audited = False
        consecutive_failures = 0
        best_history_cmds: List[Dict[str, Any]] = []
        last_model = settings.active_model_choice
        is_sheet = self._normalize_family(bp.familia_pieza) == "chapa_metalica"

        def _flat_cmds() -> List[Dict[str, Any]]:
            return [c for batch in history_batches for c in batch]

        def _current_params_dict() -> Dict[str, Any]:
            spec_tmp = self._build_spec_dict("tmp_mcp", bp, [], extra_params=extra_params, user_specs=user_specs)
            return spec_tmp.model_dump().get("parametros") or {}

        mcp = SolidCraftMcpClient(
            cli_path=SOLIDCRAFT_CLI_PATH,
            allowed_paths=[self.job_dir, self.cad_dir],
        )
        try:
            mcp.start()
            mcp.new_design()
        except Exception as exc:
            logger.warning(f"[SolidCraftDirectAgent] Sesión MCP interactiva no pudo iniciar ({exc}); usando modo script directo.")
            try:
                mcp.close()
            except Exception:
                pass
            resp_fb, mod_fb = self._generate_initial_script(
                input_file, evidencia, bp, evidence_str, user_specs=user_specs, target_page=target_page
            )
            return list(resp_fb.commands or []), list(resp_fb.parametros_actualizados or []), mod_fb

        sys_p = (
            "Eres ingeniero CAD experto trabajando INTERACTIVAMENTE paso a paso en SolidCraft 0.64.0 MCP. "
            "Ejecuta bloques pequeños (1 a 6 comandos por turno), verifica el estado real devuelto por SolidCraft "
            "(BBox, aristas B-Rep, chapa desplegada y capturas 2x2) antes de continuar, y usa `undo` si algo dobla mal. "
            "Responde únicamente JSON válido siguiendo el esquema `McpStepAction`."
        )

        try:
            prev_cmd_count = -1
            stagnant_turns = 0
            for turn_idx in range(1, max_turns + 1):
                if cancel_check and cancel_check():
                    from .orquestador_agent import ActionCancelledError

                    raise ActionCancelledError("Acción cancelada por el usuario.")

                flat_now = _flat_cmds()
                if len(flat_now) > 0 and len(flat_now) == prev_cmd_count:
                    stagnant_turns += 1
                    if stagnant_turns >= 2 and turn_idx >= 4:
                        turn_log.append(f"T{turn_idx} corte temprano por estancamiento (cmds={len(flat_now)})")
                        break
                else:
                    stagnant_turns = 0
                prev_cmd_count = len(flat_now)
                obs = self._observe_live_mcp(mcp, flat_now)
                if progress_cb:
                    progress_cb(
                        f"Modelado paso a paso SolidCraft MCP (turno {turn_idx}/{max_turns})",
                        f"cmds={len(flat_now)} | size={obs.get('size_mm')} | unfold={obs.get('is_unfolded')}",
                    )

                unfold_banner = ""
                if obs.get("is_unfolded") and obs.get("unfolded_xy_bounds"):
                    ux = obs["unfolded_xy_bounds"]["x"]
                    uy = obs["unfolded_xy_bounds"]["y"]
                    unfold_banner = (
                        f"\n⚡ ESTADO DESPLEGADO ACTIVO (`sheet.unfold`): BBox REAL de la chapa plana en XY = "
                        f"X:[{ux[0]} .. {ux[1]}], Y:[{uy[0]} .. {uy[1]}]. "
                        "USA ESTAS COORDENADAS REALES (borde exterior en |X|={:.2f}) para cortar muescas y agujeros "
                        "en las pestañas exteriores sin dañar las paredes verticales, y recorta también la tira de "
                        "pestaña sobre cualquier zona de chaflán extremo antes de `sheet.refold`!\n"
                    ).format(max(abs(ux[0]), abs(ux[1])))

                protocol = (
                    "PROTOCOLO ADAPTATIVO PASO A PASO (NO envíes todos los comandos de golpe; verifica BBox y `edges_sample` en cada turno):\n"
                    "- Turno 1 (`execute`): `sheet.manage_rules` (incluye `bend_relief_shape='rectangular'|'obround'`, `relief_width`, `relief_depth` si el plano los indica) + geometría base según `estrategia_base`:\n"
                    "  * Si `base_flange_xy` (placa base con contorno propio, esquinas `R`, perforación en piso o paredes más cortas que la base): dibuja en `XY` el contorno CERRADO (incluyendo eventuales muescas de alivio `relief` para aislar paredes parciales + agujeros internos de piso) -> `sheet.flange(type='base')` -> redondea inmediatamente esquinas verticales (`[±W/2, ±L/2, T/2]`) con `solid.fillet` si el plano tiene `R`.\n"
                    "  * Si `contour_flange_xz` (canal continuo `U`/`L`/`Z`): dibuja en `XZ` con piso abajo en `v=0` y puntas arriba en `v=-H` (`[[-W/2,-H],[-W/2,0],[W/2,0],[W/2,-H]]`) -> `sheet.flange(type='contour', distance=L, orientation='side1')`.\n"
                    "  * Comprueba que `size_mm` base y `min.z >= 0` coincidan con el plano.\n"
                    "- Turno 2 (`execute`): levanta paredes faltantes (si partiste de `base_flange_xy`) y/o **PRIMERO la pared trasera cerrada** si `extremo_a_cerrado` o `extremo_b_cerrado` es `true` (`edges=[[0,0,0]], position='outside', flip=true`), consultando `edges_sample`. (¡En SolidCraft, la pared trasera SIEMPRE va ANTES que las pestañas superiores!). Verifica `size_mm` y `min.z >= 0`.\n"
                    "- Turno 3 (`execute`): agrega DESPUÉS pestañas superiores (`hacia_afuera` -> empieza probando `flip=false` en `[±W/2, L/2, H]`; confirma que el ancho X del BBox creció hasta `W_total`!) y, si `tiene_dobladillo_hem=true`, agrega `sheet.hem` sobre sus aristas exteriores.\n"
                    "- Turno 4 (`execute`): perforaciones y cortes:\n"
                    "  * Para agujeros en caras horizontales planas ya dobladas (ej. arriba en `Z=H`), NO uses `unfold`: usa plano custom `{\"origin\":[0,0,H],\"x_dir\":[1,0,0],\"y_dir\":[0,1,0]}` + `sketch.circle.center` + `solid.extrude(cut, symmetric)`!\n"
                    "  * SOLO si hay pestañas segmentadas con escotes anchos en el ala, haz `sheet.unfold(fixed=[0, Y_piso, 0])` SIEMPRE fijando el piso horizontal `Z=0` (NUNCA una pared vertical), corta en el siguiente turno leyendo `unfolded_xy_bounds`, y cierra con `sheet.refold({})`.\n"
                    "  * Si hay chaflán en extremo abierto (ej. 135°/45°), córtalo DESPUÉS de `refold` en `YZ` con polígono convexo + `solid.extrude(cut, symmetric)`.\n"
                    "- Último turno (`screenshot` o `finish`): compara tu collage 2x2 (`FRONT`, `TOP`, `RIGHT`, `ISO`) contra las 4 vistas del plano; si ves un error estructural desde la base usa `accion='reset'`, si solo falló el último bloque usa `accion='undo'`, o `accion='finish'` cuando todo coincida."
                )

                include_collage = live_collage_path is not None and live_collage_path.exists()
                send_images_this_turn = (turn_idx == 1) or include_collage
                manual_block = (
                    f"{_SOLIDCRAFT_NATIVE_MANUAL}\n\n"
                    if (turn_idx == 1 or consecutive_failures > 0 or include_collage)
                    else "(Sigue la sintaxis SolidCraft 0.64.0 y reglas de oro mostradas en el Turno 1.)\n\n"
                )
                bp_compact = (
                    bp.model_dump_json()
                    if turn_idx == 1
                    else json.dumps(
                        {
                            "nombre": bp.nombre_pieza,
                            "espesor_mm": bp.espesor_mm,
                            "bbox_esperado_mm": bp.bbox_esperado_mm,
                            "chequeo_4_vistas": bp.chequeo_4_vistas.model_dump(),
                            "parametros": [{"n": p.nombre, "v": p.valor} for p in bp.parametros],
                        },
                        separators=(",", ":"),
                        ensure_ascii=False,
                    )
                )
                prompt = (
                    f"SESIÓN INTERACTIVA SOLIDCRAFT MCP — TURNO {turn_idx}/{max_turns} para '{bp.nombre_pieza}'.\n"
                    f"ESPECIFICACIONES USUARIO: {user_specs or '(ninguna)'}\n"
                    f"FICHA FASE 1: {bp_compact}\n"
                    f"{end_wall_clue}\n"
                    f"HISTORIAL DE TURNOS:\n" + ("\n".join(turn_log[-6:]) or "(ninguno)") + "\n\n"
                    f"ÚLTIMO RESULTADO / FEEDBACK:\n{last_feedback}\n\n"
                    f"ESTADO REAL ACTUAL EN SOLIDCRAFT:\n{json.dumps(obs, ensure_ascii=False)}\n"
                    f"{unfold_banner}\n"
                    f"{protocol}\n\n"
                    f"{manual_block}"
                    "Elige `accion` (`execute`, `undo`, `reset`, `screenshot` o `finish`) y devuelve únicamente los comandos del siguiente paso incremental."
                )

                extra_imgs = (
                    [(self._resize_png_bytes(live_collage_path.read_bytes(), 1200), "image/png")]
                    if include_collage and live_collage_path is not None
                    else None
                )
                crops_limit = 4 if turn_idx == 1 else (2 if include_collage else 0)

                def _call_turn(provider: Any) -> McpStepAction:
                    nonlocal last_model
                    last_model = getattr(provider, "tracking_id", "") or settings.active_model_choice
                    imgs = (
                        self._build_cropped_views(
                            provider,
                            input_file,
                            evidencia,
                            target_page=target_page,
                            extra_images=extra_imgs,
                            max_crops=crops_limit,
                        )
                        if send_images_this_turn
                        else None
                    )
                    return self._call_structured(
                        provider,
                        images=imgs,
                        prompt=prompt,
                        response_model=McpStepAction,
                        system_prompt=sys_p,
                        max_tokens=12288,
                        low_reasoning=False,
                    )

                try:
                    action = run_with_model_fallback(
                        "vision",
                        _call_turn,
                        task_type="cad_build",
                        estimated_tokens=8000 if send_images_this_turn else 3500,
                        request_timeout=120.0,
                    )
                except Exception as exc:
                    logger.warning(f"[SolidCraftDirectAgent] Turno MCP {turn_idx} falló: {exc}")
                    turn_log.append(f"T{turn_idx}: ERROR IA ({str(exc)[:100]})")
                    break

                if action.parametros_actualizados:
                    extra_params.extend(action.parametros_actualizados)

                act = action.accion
                if act == "reset":
                    try:
                        mcp.new_design()
                    except Exception:
                        pass
                    history_batches.clear()
                    live_collage_path = None
                    back_wall_audited = False
                    consecutive_failures = 0
                    last_feedback = (
                        "RESET COMPLETO: diseño reiniciado a vacío. Comienza desde Turno 1 eligiendo la estrategia correcta "
                        "(`base_flange_xy` o `contour_flange_xz` con `v` negativo para `+Z`)."
                    )
                    turn_log.append(f"T{turn_idx} reset -> OK")
                    continue

                if act == "undo":
                    consecutive_failures = 0
                    if history_batches:
                        popped = history_batches.pop()
                        try:
                            mcp.new_design()
                            rem = _flat_cmds()
                            if rem:
                                res_rem, _ = resolve_solidcraft_script(rem, _current_params_dict())
                                mcp.batch(res_rem, rollback=False, verbose=False)
                            last_feedback = f"UNDO exitoso: se revirtió el último bloque ({len(popped)} comandos)."
                            turn_log.append(f"T{turn_idx} undo({len(popped)} cmds) -> OK")
                        except Exception as uexc:
                            last_feedback = f"Error al re-aplicar tras UNDO: {uexc}"
                            turn_log.append(f"T{turn_idx} undo -> ERR {str(uexc)[:80]}")
                    else:
                        last_feedback = "No hay pasos previos para deshacer."
                        turn_log.append(f"T{turn_idx} undo -> vacío")
                    live_collage_path = None
                    continue

                if act == "screenshot":
                    live_collage_path = self._capture_live_collage(mcp)
                    back_wall_audited = True
                    last_feedback = (
                        "COLLAGE 2x2 ACTUALIZADO ADJUNTO (`ISOMETRICA`, `ALZADO FRONT`, `PLANTA TOP`, `LATERAL RIGHT`). "
                        "Audita AHORA tu pieza contra el plano: (1) ¿Falta pared trasera cerrada en `ALZADO (FRONT)`? "
                        "(2) ¿Pestañas hacia AFUERA? (3) ¿Muescas y 6 agujeros correctos? (4) ¿Chaflán 135° sin cerrar extremo? "
                        "Si todo coincide, responde `accion='finish'`; si falta algo, usa `execute` o `undo`."
                    )
                    turn_log.append(f"T{turn_idx} screenshot -> OK")
                    continue

                if act == "finish":
                    if not history_batches:
                        last_feedback = "No puedes finalizar sin haber ejecutado comandos."
                        continue
                    if obs.get("is_unfolded"):
                        last_feedback = "La pieza sigue desplegada (`sheet.unfold`). Ejecuta `sheet.refold` antes de `finish`."
                        continue
                    if not back_wall_audited and turn_idx < max_turns:
                        live_collage_path = self._capture_live_collage(mcp)
                        back_wall_audited = True
                        last_feedback = (
                            "CHECKPOINT VISUAL OBLIGATORIO DE PARED TRASERA Y 4 VISTAS ANTES DE FINALIZAR:\n"
                            "Se adjuntó el collage 2x2 actual de TU pieza en SolidCraft. Compáralo contra los 4 recortes del plano:\n"
                            "1. PARED TRASERA / EXTREMOS: mira la Vista Frontal (perfil U) del plano. Si hay una línea horizontal "
                            "conectando las dos paredes internas del perfil U o si `LARGO_BASE < LARGO_TOTAL` (ej. 77 vs 78-79) "
                            "y en tu render `ALZADO (FRONT)` el canal se ve hueco/pasante de lado a lado, TE FALTA LA PARED TRASERA! "
                            "Agrégala ahora con `sheet.flange(type='edge', edges=[[0,0,0]], height=H, position='outside', flip=true)`.\n"
                            "2. PESTAÑAS, MUESCAS, AGUJEROS Y BISEL: confirma pestañas hacia AFUERA, cantidad exacta de muescas y agujeros, "
                            "largo total correcto (sin recortes accidentales) y corte oblicuo en extremo abierto.\n"
                            "Si falta CUALQUIER rasgo, ejecuta `accion='execute'` o `'undo'`; solo si todo coincide, responde `accion='finish'`."
                        )
                        turn_log.append(f"T{turn_idx} finish -> checkpoint visual obligatorio")
                        continue
                    # Añadir flat_pattern al final si es chapa y no se incluyó aún
                    if is_sheet and not any(c.get("command") == "sheet.flat_pattern" for c in flat_now):
                        fp_cmd = {"command": "sheet.flat_pattern", "params": {"body": "Body1"}}
                        history_batches.append([fp_cmd])
                    turn_log.append(f"T{turn_idx} finish -> COMPLETADO ({len(_flat_cmds())} cmds)")
                    break

                # act == "execute"
                raw_step = [
                    c for c in self._sanitize_solidcraft_script(action.commands)
                    if str(c.get("command") or "") not in ("file.new", "inspect.measure")
                ]
                if not raw_step:
                    last_feedback = "Enviaste `accion='execute'` sin comandos. Envía los comandos del siguiente paso o `accion='finish'`."
                    continue

                obs_size_prev = obs.get("size_mm") if isinstance(obs.get("size_mm"), list) and len(obs["size_mm"]) == 3 else None
                prev_dx = float(obs_size_prev[0]) if obs_size_prev is not None else None
                prev_dz = float(obs_size_prev[2]) if obs_size_prev is not None else None

                resolved_step, step_warns = resolve_solidcraft_script(raw_step, _current_params_dict())
                try:
                    b_resp = mcp.batch(resolved_step, rollback=True, verbose=False)
                except Exception as bexc:
                    last_feedback = f"Error ejecutando batch MCP: {bexc}. Corrige los parámetros y reintenta."
                    turn_log.append(f"T{turn_idx} execute -> ERR {str(bexc)[:80]}")
                    continue

                failed = b_resp.get("failed") if isinstance(b_resp, dict) else None
                if isinstance(failed, dict) or (isinstance(b_resp, dict) and b_resp.get("ok") is False):
                    f_cmd = (failed or {}).get("command", "?")
                    f_err = (failed or {}).get("error", "Error en comando SolidCraft")
                    hint = ""
                    if "across a bend" in str(f_err).lower() or "at a slant" in str(f_err).lower():
                        hint = (
                            " PISTA: SolidCraft prohíbe un corte oblicuo atravesando un doblez vivo (`bend`). "
                            "Si estás haciendo el chaflán `YZ`, haz `undo` del `refold` (o recorta primero en `sheet.unfold` "
                            "el tramo final de pestaña sobre la zona del chaflán) y vuelve a cortar solo las paredes verticales."
                        )
                    elif f_cmd == "sheet.unfold":
                        hint = (
                            " ⚠️ PISTA `sheet.unfold`: usa `fixed` sobre la CARA PLANA HORIZONTAL DEL PISO (`Z≈0`, ej. `[0, Y_centro, 0]`), "
                            "NUNCA sobre una PARED VERTICAL lateral (`Z > T`) o punto de arista! Además, para taladrar pestañas planas "
                            "horizontales arriba no hace falta `unfold` (usa un plano custom horizontal)."
                        )
                    elif (
                        "edges beside it close the flange" in str(f_err).lower()
                        or "no free edge" in str(f_err).lower()
                        or "doesn't run on to" in str(f_err).lower()
                        or "an edge beside the bend's end" in str(f_err).lower()
                    ):
                        hint = (
                            " ⚠️ PISTA `sheet.flange(edge)`: SolidCraft rechazó la arista porque (1) si estás agregando pared trasera `[0,0,0]` "
                            "DESPUÉS de haber doblado pestañas superiores, SolidCraft prohíbe ese orden (`joint 2`) -> haz `accion='undo'` de las pestañas, "
                            "agrega PRIMERO la pared trasera `[0,0,0]` (`flip=true`) y LUEGO las pestañas superiores! (2) tiene esquinas diagonales/chaflanes 45° "
                            "que bloquean `outside` (cambia a rectángulo 90° + `solid.fillet`), o (3) la coordenada no coincide con `edges_sample`."
                        )
                    consecutive_failures += 1
                    loop_alert = ""
                    if consecutive_failures >= 2:
                        loop_alert = (
                            f"\n🚨 BUCLE DETECTADO ({consecutive_failures} fallos consecutivos): NO repitas el mismo comando! "
                            "Lee las coordenadas EXACTAS en `edges_sample` arriba, prueba `position='inside'`, o usa `accion='undo'`/`'reset'` para corregir la geometría base."
                        )
                    last_feedback = (
                        f"ERROR en `{f_cmd}`: {f_err} (el paso fallido fue revertido automáticamente con rollback=True; "
                        f"corrige este paso y reintenta).{hint}{loop_alert}"
                    )
                    turn_log.append(f"T{turn_idx} execute({len(raw_step)}) -> FAIL {f_cmd}: {str(f_err)[:70]}")
                    if (turn_idx >= 3 and not history_batches and consecutive_failures >= 3) or consecutive_failures >= 4:
                        turn_log.append(f"T{turn_idx}: corte temprano por {consecutive_failures} fallos consecutivos")
                        break
                    continue

                consecutive_failures = 0
                history_batches.append(raw_step)
                best_history_cmds = _flat_cmds()
                live_collage_path = None
                obs_after = self._observe_live_mcp(mcp, _flat_cmds())
                extra_alerts: List[str] = []
                # 1. Alerta de orientación Z negativa
                if obs_after.get("bbox") and obs_after["bbox"]["min"][2] < -1.0 and bp.chequeo_4_vistas.datum_altura != "centro":
                    extra_alerts.append(
                        f"⚠️ ALERTA: `bbox.min.z={obs_after['bbox']['min'][2]}` negativo (dobló hacia -Z). "
                        "Ejecuta `accion='undo'` y repite invirtiendo `flip`!"
                    )
                # 2. Alerta automática de perfil ContourFlange XZ invertido (ej. mesa boca abajo ∩: puntas en v=0 y piso en v=-H)
                if any(c.get("command") == "sheet.flange" and (c.get("params") or {}).get("type") == "contour" for c in raw_step):
                    last_plane = None
                    for rc in resolved_step:
                        rcmd = rc.get("command")
                        rpar = rc.get("params") or {}
                        if rcmd == "sketch.create":
                            last_plane = str(rpar.get("plane") or "").upper()
                        elif rcmd == "sketch.line" and last_plane == "XZ" and not bool(rpar.get("closed", False)):
                            pts = rpar.get("points") or []
                            if len(pts) >= 4:
                                try:
                                    v0 = float(pts[0][1])
                                    v_last = float(pts[-1][1])
                                    v_mid = [float(p[1]) for p in pts[1:-1]]
                                    if (
                                        abs(v0) <= 1.0
                                        and abs(v_last) <= 1.0
                                        and v_mid
                                        and min(v_mid) < min(v0, v_last) - 2.0
                                    ):
                                        extra_alerts.append(
                                            "⚠️ ALERTA GEOMÉTRICA `ContourFlange XZ` INVERTIDO (`∩`): en `XZ` (`[+X, -Z]`) pusiste las puntas "
                                            "en `v=0` y el piso arriba en `v<0`, creando una mesa invertida con el techo en +Z y paredes colgando abajo! "
                                            "Si el canal debe estar derecho (`∪`: piso abajo en Z=0 y paredes subiendo a +Z=H), haz `accion='undo'` y pon "
                                            "piso en `v=0` y puntas en `v=-H` (o usa `base_flange_xy` si la base es distinta a las paredes)."
                                        )
                                except Exception:
                                    pass
                # 3. Alerta automática si sheet.unfold fijó una pared vertical lateral (Z > espesor + 1 mm) en vez del piso horizontal
                thick_guess = float(bp.espesor_mm or 1.5)
                for rc in resolved_step:
                    if rc.get("command") == "sheet.unfold":
                        fx = (rc.get("params") or {}).get("fixed")
                        if isinstance(fx, (list, tuple)) and len(fx) == 3:
                            try:
                                fz = float(fx[2])
                                if fz > thick_guess + 1.0:
                                    extra_alerts.append(
                                        f"⚠️ ALERTA `sheet.unfold`: fijaste `fixed={list(fx)}` con `Z={fz}` sobre una PARED VERTICAL lateral "
                                        f"en lugar del piso horizontal (`Z≈0`). Esto gira el desplegado fuera de `XY`! "
                                        "Haz `accion='undo'`; si solo quieres perforar pestañas horizontales arriba, NO uses `unfold` "
                                        "(usa plano custom `origin=[0,0,H]`), o fija una cara del piso `Z=0`."
                                    )
                            except Exception:
                                pass
                if obs_after.get("is_unfolded") and obs_after.get("unfolded_xy_bounds"):
                    ux = obs_after["unfolded_xy_bounds"]["x"]
                    uy = obs_after["unfolded_xy_bounds"]["y"]
                    extra_alerts.append(
                        f"✅ Chapa desplegada: rango REAL X=[{ux[0]}..{ux[1]}], Y=[{uy[0]}..{uy[1]}]. "
                        "Corta usando estas coordenadas reales y termina con `sheet.refold`."
                    )
                # 4 y 5. Alertas automáticas de ensanche de base (`position='outside'`) y de pestaña superior hacia adentro
                obs_size_after = obs_after.get("size_mm") if isinstance(obs_after.get("size_mm"), list) and len(obs_after["size_mm"]) == 3 else None
                if obs_size_after is not None and prev_dx is not None and prev_dz is not None:
                    dx_after = float(obs_size_after[0])
                    dz_after = float(obs_size_after[2])
                    has_base_edge_flange = False
                    has_top_edge_flange = False
                    for rc in resolved_step:
                        if rc.get("command") == "sheet.flange" and str((rc.get("params") or {}).get("type") or "").lower() == "edge":
                            for ed in ((rc.get("params") or {}).get("edges") or []):
                                if isinstance(ed, (list, tuple)) and len(ed) == 3:
                                    try:
                                        ez = float(ed[2])
                                        if ez <= thick_guess + 0.5:
                                            has_base_edge_flange = True
                                        elif ez > thick_guess + 2.0:
                                            has_top_edge_flange = True
                                    except Exception:
                                        pass
                    if (
                        bp.chequeo_4_vistas.estrategia_base == "base_flange_xy"
                        and has_base_edge_flange
                        and dz_after > prev_dz + 3.0
                        and dx_after > prev_dx + 2.5
                    ):
                        extra_alerts.append(
                            f"⚠️ ALERTA DE ANCHO: al levantar paredes desde la base con position='outside', el ancho X creció de {prev_dx} a {dx_after} mm. "
                            f"Si el ancho exterior del canal debe mantenerse en {prev_dx} mm, haz accion='undo' y usa position='inside'!"
                        )
                    if (
                        bp.chequeo_4_vistas.direccion_pestanas_superiores == "hacia_afuera"
                        and has_top_edge_flange
                        and dx_after <= prev_dx + 1.0
                    ):
                        extra_alerts.append(
                            f"⚠️ ALERTA CRÍTICA: la pestaña superior dobló HACIA ADENTRO (el ancho X sigue en {dx_after} mm en vez de expandirse hacia afuera)! "
                            "Haz accion='undo' y repite invirtiendo 'flip' (o usando la arista exterior/interior opuesta de edges_sample)."
                        )
                extra_note = (" " + " ".join(extra_alerts)) if extra_alerts else ""
                last_feedback = (
                    f"OK ({len(raw_step)} comandos aplicados). Nuevo BBox={obs_after.get('size_mm')} "
                    f"(min={obs_after.get('bbox', {}).get('min') if obs_after.get('bbox') else None}, "
                    f"max={obs_after.get('bbox', {}).get('max') if obs_after.get('bbox') else None}).{extra_note}"
                )
                if step_warns:
                    last_feedback += f" Advertencias: {'; '.join(step_warns[:2])}"
                turn_log.append(f"T{turn_idx} execute({len(raw_step)}) -> OK size={obs_after.get('size_mm')}")

            # Si agotó turnos dejando la pieza desplegada, cerrar refold automáticamente
            final_cmds = _flat_cmds()
            if not final_cmds and best_history_cmds:
                final_cmds = list(best_history_cmds)
            if (
                sum(1 for c in final_cmds if c.get("command") == "sheet.unfold")
                > sum(1 for c in final_cmds if c.get("command") == "sheet.refold")
            ):
                final_cmds.append({"command": "sheet.refold", "params": {}})
            if is_sheet and final_cmds and not any(c.get("command") == "sheet.flat_pattern" for c in final_cmds):
                final_cmds.append({"command": "sheet.flat_pattern", "params": {"body": "Body1"}})
            return final_cmds, extra_params, last_model
        finally:
            try:
                mcp.close()
            except Exception:
                pass

    def _generate_initial_script(
        self,
        input_file: Path,
        evidencia: EvidenciaResult,
        bp: BlueprintSpec,
        evidence_str: str,
        user_specs: str,
        target_page: Optional[int],
    ) -> Tuple[SolidCraftScriptResponse, str]:
        prompt = (
            f"FASE 2 — CONSTRUCCIÓN NATIVA EN SOLIDCRAFT 0.64.0 para '{bp.nombre_pieza}'.\n"
            f"ESPECIFICACIONES USUARIO: {user_specs or '(ninguna)'}\n"
            f"FICHA FASE 1 (respeta datums, cotas y perforaciones):\n"
            f"{bp.model_dump_json(indent=2)}\n\n"
            f"EVIDENCIA: {evidence_str}\n\n"
            f"{_SOLIDCRAFT_NATIVE_MANUAL}\n\n"
            "VERIFICACIÓN INDEPENDIENTE DE LAS 4 VISTAS ADJUNTAS ANTES DE EMITIR `commands`:\n"
            "- Revisa por ti mismo la Vista Frontal (perfil U), Planta y Lateral: si observas una línea horizontal continua cerrando las paredes de la U o doble espesor/base más corta en un extremo, ESE EXTREMO TIENE PARED DE CIERRE VERTICAL a 90° (`sheet.flange(type='edge')`) aunque Fase 1 haya dudado.\n"
            f"Genera `commands` completo (incluido `sheet.flat_pattern` al final si es chapa) que produzca la pieza exacta."
        )
        sys_p = "Eres diseñador CAD experto en SolidCraft 0.64.0. Responde únicamente JSON válido."
        used_model = settings.active_model_choice

        def _call(provider: Any) -> SolidCraftScriptResponse:
            nonlocal used_model
            used_model = getattr(provider, "tracking_id", "") or settings.active_model_choice
            return self._call_structured(
                provider,
                images=self._build_cropped_views(provider, input_file, evidencia, target_page=target_page),
                prompt=prompt,
                response_model=SolidCraftScriptResponse,
                system_prompt=sys_p,
                max_tokens=16384,
                low_reasoning=False,
            )

        resp = run_with_model_fallback(
            "vision",
            _call,
            task_type="cad_build",
            estimated_tokens=10000,
        )
        return resp, used_model

    def _text_repair_script(
        self,
        bp: BlueprintSpec,
        commands: List[Dict[str, Any]],
        issues: List[str],
        eval_data: Dict[str, Any],
        stuck_models: Set[str],
        comp_res: Optional[CompilationResult] = None,
        repair_round: int = 1,
    ) -> Tuple[SolidCraftScriptResponse, str]:
        medidas = (comp_res.medidas if comp_res and isinstance(comp_res.medidas, dict) else {}) or {}
        bodies = eval_data.get("bodies") or medidas.get("bodies") or []
        edges_sample = medidas.get("edges_sample") or []
        eval_summary = {
            "bbox": bodies[0].get("bbox") if bodies else medidas.get("bounding_box"),
            "sheet_metal": bodies[0].get("sheet_metal") if bodies else medidas.get("sheet_metal"),
            "flat_size_mm": ((comp_res.flat_pattern_info or {}).get("flat_size_mm") if comp_res else None),
            "face_types": bodies[0].get("face_types") if bodies else None,
            "closed": bodies[0].get("closed") if bodies else None,
        }
        edges_txt = (
            f"\nARISTAS REALES DETECTADAS (body_topology):\n{json.dumps(edges_sample[:20], separators=(',', ':'), ensure_ascii=False)}\n"
            if edges_sample
            else ""
        )
        unfold_zones = medidas.get("unfold_zones")
        zones_txt = (
            f"\nZONAS EXACTAS EN XY DESPLEGADO (sheet.unfold):\n{json.dumps(unfold_zones, ensure_ascii=False)}\n"
            if unfold_zones
            else ""
        )
        escalate_pro = repair_round >= 3
        prompt = (
            f"REPARACIÓN SOLIDCRAFT RONDA {repair_round}/4 (SIN IMÁGENES) para '{bp.nombre_pieza}'.\n"
            f"ERRORES / DIAGNÓSTICO:\n- " + "\n- ".join(issues[:8]) + "\n\n"
            f"EVAL / BBOX ACTUAL: {json.dumps(eval_summary, ensure_ascii=False)}\n"
            f"{zones_txt}"
            f"{edges_txt}"
            f"OBJETIVO FASE 1: bbox={bp.bbox_esperado_mm}, extremos='{bp.chequeo_4_vistas.detalle_extremos}', "
            f"pestañas='{bp.chequeo_4_vistas.direccion_pestanas_superiores}' (pos={bp.chequeo_4_vistas.posicion_pestanas}, muescas={bp.chequeo_4_vistas.pestanas_segmentadas_con_muescas}), "
            f"chaflan={bp.chequeo_4_vistas.tiene_chaflan_o_corte_oblicuo}, pliegues={bp.pliegues_esperados}, agujeros={bp.agujeros_esperados}\n\n"
            f"SCRIPT ACTUAL:\n{json.dumps(commands, separators=(',', ':'), ensure_ascii=False)[:9500]}\n\n"
            f"{_SOLIDCRAFT_NATIVE_MANUAL}\n\n"
            "Devuelve el `commands` corregido manteniendo todas las características del plano (sin mutilar paredes, pestañas ni agujeros)."
        )
        sys_p = "Eres experto en depuración de comandos SolidCraft 0.64.0. Responde únicamente JSON válido."
        used_model = settings.active_model_choice

        def _call(provider: Any) -> SolidCraftScriptResponse:
            nonlocal used_model
            used_model = getattr(provider, "tracking_id", "") or settings.active_model_choice
            return self._call_structured(
                provider,
                images=None,
                prompt=prompt,
                response_model=SolidCraftScriptResponse,
                system_prompt=sys_p,
                max_tokens=16384,
                low_reasoning=True,
            )

        resp = run_with_model_fallback(
            "reasoning",
            _call,
            task_type="cad_build" if escalate_pro else "text_repair",
            estimated_tokens=9000 if escalate_pro else 6000,
            request_timeout=85.0,
            max_total_seconds=120.0,
            exclude_ids=stuck_models,
        )
        return resp, used_model

    def _build_and_stabilize(
        self,
        job_id: str,
        bp: BlueprintSpec,
        init_commands: List[Dict[str, Any]],
        extra_params: List[BlueprintParam],
        user_specs: str,
        init_model: str,
        stuck_models: Set[str],
        seen_sigs: Set[str],
        progress_cb: Optional[Callable[[str, str], None]],
        cancel_check: Optional[Callable[[], bool]],
    ) -> Tuple[ModelSpec, CompilationResult, Dict[str, Any], List[str]]:
        """Ejecuta `Compile → Eval → Text-Repair` hasta máx 4 rondas (escalando a Pro en rondas 3-4), preservando el mejor snapshot."""
        backup_dir = self.job_dir / ".cad_direct_best_tmp"
        is_sheet = self._normalize_family(bp.familia_pieza) == "chapa_metalica"

        cur_cmds = self._sanitize_solidcraft_script(list(init_commands))
        cur_params = list(extra_params)
        cur_model = init_model

        spec, comp_res, eval_data, issues = self._compile_and_evaluate(job_id, bp, cur_cmds, cur_params, user_specs)
        best_score = self._score_build(comp_res, eval_data, issues, is_sheet, bp.bbox_esperado_mm)
        best_tuple = (spec, comp_res, eval_data, issues)
        self._backup_cad_dir(backup_dir)

        for repair_round in range(1, 5):
            if not issues:
                break
            if cancel_check and cancel_check():
                break

            sig = self._script_signature(cur_cmds, issues)
            if sig in seen_sigs and cur_model:
                stuck_models.add(cur_model)
            seen_sigs.add(sig)

            if progress_cb:
                progress_cb(f"Reparación SolidCraft (ronda {repair_round}/4)", issues[0][:90])
            try:
                rep_resp, rep_model = self._text_repair_script(
                    bp,
                    cur_cmds,
                    issues,
                    eval_data,
                    stuck_models,
                    comp_res=comp_res,
                    repair_round=repair_round,
                )
            except Exception as exc:
                logger.warning(f"[SolidCraftDirectAgent] Reparación texto ronda {repair_round} falló: {exc}")
                break

            clean_rep = self._sanitize_solidcraft_script(rep_resp.commands)
            if not clean_rep:
                stuck_models.add(rep_model)
                continue

            next_sig = self._script_signature(clean_rep, issues)
            if next_sig in seen_sigs:
                stuck_models.add(rep_model)
                continue

            cur_cmds = clean_rep
            if rep_resp.parametros_actualizados:
                cur_params = list(rep_resp.parametros_actualizados)
            cur_model = rep_model

            spec_n, comp_n, eval_n, issues_n = self._compile_and_evaluate(
                job_id, bp, cur_cmds, cur_params, user_specs
            )
            score_n = self._score_build(comp_n, eval_n, issues_n, is_sheet, bp.bbox_esperado_mm)
            if score_n > best_score:
                best_score = score_n
                best_tuple = (spec_n, comp_n, eval_n, issues_n)
                self._backup_cad_dir(backup_dir)
            spec, comp_res, eval_data, issues = spec_n, comp_n, eval_n, issues_n

        # Restaurar mejor compilación obtenida en Fase 2
        self._restore_cad_dir(backup_dir)
        shutil.rmtree(backup_dir, ignore_errors=True)
        return best_tuple

    def _ensure_4view_collage(self) -> Optional[Path]:
        from .visual_cad_designer import VisualCadDesignerAgent

        needed = ["isometric", "front", "top", "right"]
        sc_files = sorted(self.cad_dir.glob("*.sc"))
        if SOLIDCRAFT_CLI_PATH.exists() and sc_files:
            sc_p = sc_files[0]
            for v in needed:
                p = self.cad_dir / f"render_{v}.png"
                if not p.exists():
                    cli_v = "iso" if v == "isometric" else v
                    try:
                        subprocess.run(
                            [str(SOLIDCRAFT_CLI_PATH), "snapshot", str(sc_p), "--out", str(p), "--view", cli_v],
                            capture_output=True,
                            timeout=45,
                            **hidden_subprocess_kwargs(),
                        )
                    except Exception:
                        pass
        return VisualCadDesignerAgent.build_render_collage_2x2(self.cad_dir)

    @staticmethod
    def _check_bbox_against_blueprint(
        bp: BlueprintSpec,
        eval_data: Dict[str, Any],
        comp_res: Optional[CompilationResult] = None,
    ) -> Optional[str]:
        """Compara dimensiones ordenadas del BBox real contra `bp.bbox_esperado_mm` (tolerancia 1.5 mm)."""
        exp = [float(x) for x in (bp.bbox_esperado_mm or []) if isinstance(x, (int, float)) and float(x) > 0]
        if len(exp) != 3:
            return None
        medidas = (comp_res.medidas if comp_res and isinstance(comp_res.medidas, dict) else {}) or {}
        bodies = eval_data.get("bodies") or medidas.get("bodies") or []
        bbox_real = bodies[0].get("bbox") if bodies else medidas.get("bounding_box")
        if not isinstance(bbox_real, dict):
            return None
        bmin, bmax = bbox_real.get("min"), bbox_real.get("max")
        if not (isinstance(bmin, list) and isinstance(bmax, list) and len(bmin) == 3 and len(bmax) == 3):
            return None
        real_dims = sorted(round(float(bmax[i]) - float(bmin[i]), 2) for i in range(3))
        exp_dims = sorted(round(x, 2) for x in exp)
        max_diff = max(abs(real_dims[i] - exp_dims[i]) for i in range(3))
        if max_diff > 1.5:
            return (
                f"Discrepancia dimensional BBox: modelo real={real_dims} mm vs plano esperado={exp_dims} mm "
                f"(diferencia máx={max_diff:.2f} mm > 1.5 mm). Ajusta las cotas en el script."
            )
        return None

    def _visual_audit_4views(
        self,
        input_file: Path,
        evidencia: EvidenciaResult,
        bp: BlueprintSpec,
        collage_path: Path,
        eval_data: Dict[str, Any],
        target_page: Optional[int],
        comp_res: Optional[CompilationResult] = None,
    ) -> Optional[FourViewAuditResponse]:
        medidas = (comp_res.medidas if comp_res and isinstance(comp_res.medidas, dict) else {}) or {}
        bodies = eval_data.get("bodies") or medidas.get("bodies") or []
        bbox_real = bodies[0].get("bbox") if bodies else medidas.get("bounding_box", {})
        timeline_names = [
            f.get("name") for f in (eval_data.get("timeline") or []) if isinstance(f, dict) and f.get("name")
        ]
        fp_info = comp_res.flat_pattern_info if comp_res else {}
        prompt = (
            f"FASE 3 — AUDITORÍA VISUAL ESTRICTA 4-A-4 para '{bp.nombre_pieza}'.\n"
            f"Adjuntos: vista general + recortes del plano original + collage 2x2 de renders SolidCraft.\n"
            f"Chequeo Fase 1: {bp.chequeo_4_vistas.model_dump_json()}\n"
            f"BBox esperado Fase 1: {bp.bbox_esperado_mm} | Agujeros esperados: {bp.agujeros_esperados}\n"
            f"BBox real SolidCraft: {json.dumps(bbox_real, ensure_ascii=False)}\n"
            f"Operaciones timeline: {timeline_names} | Flat pattern: {json.dumps(fp_info, ensure_ascii=False)}\n\n"
            "Evalúa CADA criterio objetivamente (si UNO solo falla, ponlo `false` y detállalo en `discrepancias`):\n"
            "1. `frontal_ok`, `lateral_ok`, `planta_ok`, `isometrica_ok`: correspondencia de siluetas, alturas y proporciones.\n"
            "2. `pestanas_direccion_ok`: si el plano tiene pestañas hacia AFUERA (sombrero), ¿doblan realmente hacia AFUERA y aumentan el ancho total del BBox respecto al canal (no hacia adentro)?\n"
            "3. `muescas_y_recortes_ok`: si el plano muestra pestañas divididas en tramos con escotes/muescas (ej. 3 pestañas separadas), ¿existen realmente esos escotes en Vista Planta e Isométrica (no una tira continua)?\n"
            "4. `extremos_abiertos_cerrados_ok`: compara la Vista Frontal (perfil U), Planta y Lateral del plano vs el collage: si el plano tiene línea horizontal cerrando el fondo/cima del perfil U o doble línea de espesor/base más corta en un extremo y el render muestra el canal pasante/hueco de lado a lado (o viceversa), marca `extremos_abiertos_cerrados_ok=false` y exige agregar/quitar la pared extrema.\n"
            "5. `chaflanes_y_cortes_ok`: si hay un bisel/corte oblicuo (ej. 135°/45°) en un extremo abierto, ¿es un corte en las paredes laterales manteniendo el extremo abierto (NO una pared/rampa plegada cerrando la entrada)?\n"
            "6. `agujeros_ok`: ¿coincide el número, diámetro y posición de perforaciones (sin agujeros bloqueados ni ausentes)?\n"
            "Sé implacable: ante cualquier defecto visible en el collage 2x2, marca `aprobado=false` y redacta `correccion_quirurgica` precisa."
        )
        sys_p = "Eres auditor visual CAD estricto e implacable. Compara las 4 vistas objetivamente y responde JSON válido."

        def _call(provider: Any) -> FourViewAuditResponse:
            imgs = self._build_cropped_views(
                provider,
                input_file,
                evidencia,
                target_page=target_page,
                extra_images=[(self._resize_png_bytes(collage_path.read_bytes(), 1400), "image/png")],
            )
            return self._call_structured(
                provider,
                images=imgs,
                prompt=prompt,
                response_model=FourViewAuditResponse,
                system_prompt=sys_p,
                max_tokens=8192,
                low_reasoning=False,
            )

        try:
            return run_with_model_fallback(
                "vision",
                _call,
                task_type="audit_visual",
                estimated_tokens=8000,
                request_timeout=140.0,
            )
        except Exception as exc:
            logger.warning(f"[SolidCraftDirectAgent] Auditoría visual omitida: {exc}")
            return None

    def _visual_repair_script(
        self,
        input_file: Path,
        evidencia: EvidenciaResult,
        bp: BlueprintSpec,
        commands: List[Dict[str, Any]],
        audit: FourViewAuditResponse,
        collage_path: Path,
        target_page: Optional[int],
        comp_res: Optional[CompilationResult] = None,
    ) -> Tuple[SolidCraftScriptResponse, str]:
        medidas = (comp_res.medidas if comp_res and isinstance(comp_res.medidas, dict) else {}) or {}
        edges_sample = medidas.get("edges_sample") or []
        edges_txt = (
            f"\nARISTAS REALES DISPONIBLES (body_topology):\n{json.dumps(edges_sample[:16], separators=(',', ':'), ensure_ascii=False)}\n"
            if edges_sample
            else ""
        )
        prompt = (
            f"REPARACIÓN VISUAL QUIRÚRGICA EN SOLIDCRAFT para '{bp.nombre_pieza}'.\n"
            f"AUDITORÍA DETALLADA:\n{audit.model_dump_json(indent=2)}\n"
            f"BBox actual: {json.dumps(medidas.get('bounding_box') or {}, ensure_ascii=False)}{edges_txt}\n"
            f"SCRIPT ACTUAL:\n{json.dumps(commands, separators=(',', ':'), ensure_ascii=False)[:9500]}\n\n"
            f"{_SOLIDCRAFT_NATIVE_MANUAL}\n\n"
            "Corrige el script manteniendo los rasgos correctos y resolviendo TODAS las discrepancias marcadas en la auditoría."
        )
        sys_p = "Eres diseñador CAD experto en SolidCraft 0.64.0. Responde únicamente JSON válido."
        used_model = settings.active_model_choice

        def _call(provider: Any) -> SolidCraftScriptResponse:
            nonlocal used_model
            used_model = getattr(provider, "tracking_id", "") or settings.active_model_choice
            imgs = self._build_cropped_views(
                provider,
                input_file,
                evidencia,
                target_page=target_page,
                extra_images=[(self._resize_png_bytes(collage_path.read_bytes(), 1400), "image/png")],
                max_crops=3,
            )
            return self._call_structured(
                provider,
                images=imgs,
                prompt=prompt,
                response_model=SolidCraftScriptResponse,
                system_prompt=sys_p,
                max_tokens=16384,
                low_reasoning=False,
            )

        resp = run_with_model_fallback(
            "vision",
            _call,
            task_type="cad_build",
            estimated_tokens=11000,
        )
        return resp, used_model

    def _persist_all_outputs(
        self,
        job_id: str,
        input_file: Path,
        spec: ModelSpec,
        bp: BlueprintSpec,
        comp_res: CompilationResult,
        eval_data: Dict[str, Any],
        issues: List[str],
        audit: Optional[FourViewAuditResponse],
        collage_path: Optional[Path],
    ) -> PercepcionResult:
        from .interprete_agent import Interprete3DAgent

        fam_str = self._normalize_family(bp.familia_pieza)
        percepcion = PercepcionResult(
            job_id=job_id,
            archivo_origen=input_file.name,
            contexto_pieza=ContextoPieza(
                que_estoy_viendo=bp.que_estoy_viendo or bp.nombre_pieza,
                familia_pieza=FamiliaPieza(fam_str),
                subtipo_funcional=bp.subtipo_pieza or "general",
                es_chapa_o_pared_delgada=(fam_str in ("chapa_metalica", "tuberia_conducto", "plastico_moldeado")),
                tiene_desarrollo_plano=bool(comp_res.flat_pattern_info),
                indicadores_visuales=[bp.chequeo_4_vistas.detalle_extremos] if bp.chequeo_4_vistas.detalle_extremos else [],
                estrategia_cad_recomendada=" -> ".join(spec.estrategia.comandos_solidcraft_clave[:8]),
                confianza_clasificacion=0.95,
            ),
            cuadro_rotulacion=CuadroRotulacion(
                titulo=spec.nombre_pieza,
                material=spec.material.nombre,
                confianza=0.92,
            ),
            vistas=[VistaDetectada(id="vista_1", tipo=TipoVista.ISOMETRICA, confianza=0.9, descripcion=bp.chequeo_4_vistas.resumen_4_vistas)],
            cotas=[
                CotaDetectada(
                    id=f"cota_{k.lower()}",
                    texto_crudo=str(v.valor),
                    valor_numerico=float(v.valor) if isinstance(v.valor, (int, float)) else 0.0,
                    unidad=v.unidad,
                    tipo=TipoCota.ESPESOR if k in ("T", "ESPESOR") else TipoCota.LONGITUD,
                    geometria_medida=v.descripcion or k,
                    confianza=v.confianza,
                )
                for k, v in spec.parametros.items()
                if isinstance(v.valor, (int, float))
            ],
            observaciones_generales=bp.que_estoy_viendo or bp.nombre_pieza,
        )

        (self.job_dir / "percepcion.json").write_text(percepcion.model_dump_json(indent=2), encoding="utf-8")
        (self.job_dir / "model_spec.json").write_text(spec.model_dump_json(indent=2), encoding="utf-8")
        resumen_md = Interprete3DAgent._generar_resumen_markdown(spec)
        if bp.chequeo_4_vistas.detalle_extremos:
            resumen_md += f"\n\n### Auditoría de 4 vistas\n- {bp.chequeo_4_vistas.detalle_extremos}\n"
        (self.job_dir / "resumen_interpretacion.md").write_text(resumen_md, encoding="utf-8")

        ej_resumen = {
            "job_id": job_id,
            "motor_cad": "solidcraft",
            "success": comp_res.success,
            "modo_ejecucion": comp_res.modo_ejecucion,
            "familia_pieza": comp_res.familia_pieza,
            "enfoque_modelado": comp_res.enfoque_modelado,
            "step_path": comp_res.step_path,
            "stl_path": comp_res.stl_path,
            "sc_path": comp_res.sc_path,
            "flat_pattern_info": comp_res.flat_pattern_info,
            "screenshots": comp_res.screenshots,
            "medidas": comp_res.medidas,
            "eval": eval_data,
            "errores": comp_res.errores,
            "advertencias": comp_res.advertencias,
            "total_llamadas": len(comp_res.llamadas_mcp),
        }
        (self.cad_dir / "ejecucion_cad.json").write_text(
            json.dumps(ej_resumen, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        crit_discs = [
            {"tipo": "geom_eval", "descripcion": iss, "severidad": "alta"}
            for iss in issues
        ]
        if audit is not None and not audit.aprobado:
            crit_discs.append({
                "tipo": "visual_vlm",
                "descripcion": "; ".join(audit.discrepancias) or audit.correccion_quirurgica,
                "accion_correctiva": audit.correccion_quirurgica,
                "severidad": "alta",
            })
        crit_report = {
            "job_id": job_id,
            "iteracion": 1,
            "aprobado": bool(comp_res.success and not crit_discs),
            "solidcraft_disponible": bool(comp_res.success),
            "medidas_reales": comp_res.medidas,
            "screenshots": comp_res.screenshots,
            "render_collage_2x2": str(collage_path) if collage_path else None,
            "auditoria_visual_vlm": audit.model_dump() if audit else None,
            "discrepancias": crit_discs,
            "advertencias": comp_res.advertencias,
        }
        (self.cad_dir / "critico_iter1.json").write_text(
            json.dumps(crit_report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return percepcion

    def run(
        self,
        input_file: Path,
        evidencia: EvidenciaResult,
        user_specs: str = "",
        job_id: str = "",
        target_page: Optional[int] = None,
        progress_callback: Optional[Callable[[str, str], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> Tuple[Optional[PercepcionResult], ModelSpec, Optional[BlueprintSpec]]:
        jid = job_id or evidencia.job_id

        def _ckpt(stage: str, detail: str = "") -> None:
            if cancel_check and cancel_check():
                from .orquestador_agent import ActionCancelledError

                raise ActionCancelledError("Acción cancelada por el usuario.")
            if progress_callback:
                progress_callback(stage, detail)

        vec_digest = self._extract_vector_digest(input_file, evidencia, self.cad_dir, jid)
        evidence_str = self._build_compact_evidence(evidencia, vec_digest=vec_digest)

        try:
            # 1. Fase 1: Lectura rápida de 4 vistas
            _ckpt("Lectura de 4 vistas del plano", input_file.name)
            bp, _ = self._inspect_blueprint(input_file, evidencia, evidence_str, user_specs=user_specs, target_page=target_page)

            if (
                input_file.suffix.lower() == ".pdf"
                and bp.modo_documento == "multi_pieza_por_pagina"
                and len(bp.paginas_piezas) >= 2
                and evidencia.total_paginas >= 2
                and target_page is None
            ):
                empty_spec = self._build_spec_dict(jid, bp, [], user_specs=user_specs)
                return None, empty_spec, bp

            # 2. Fase 2: Script 1-shot + eval primero (ahorra hasta 7 llamadas); escalar a MCP solo si no compila
            use_interactive_mcp = (
                SOLIDCRAFT_CLI_PATH.exists()
                and getattr(self._generate_initial_script, "__func__", None)
                is SolidCraftDirectAgent._generate_initial_script
            )
            stuck_models: Set[str] = set()
            seen_sigs: Set[str] = set()

            _ckpt("Diseño CAD directo en SolidCraft", bp.nombre_pieza)
            script_resp, init_model = self._generate_initial_script(
                input_file, evidencia, bp, evidence_str, user_specs=user_specs, target_page=target_page
            )
            init_cmds = list(script_resp.commands or [])
            extra_params = list(script_resp.parametros_actualizados or [])

            _ckpt("Compilación y verificación SolidCraft (eval + flat_pattern)", bp.nombre_pieza)
            spec, comp_res, eval_data, issues = self._build_and_stabilize(
                job_id=jid,
                bp=bp,
                init_commands=init_cmds,
                extra_params=extra_params,
                user_specs=user_specs,
                init_model=init_model,
                stuck_models=stuck_models,
                seen_sigs=seen_sigs,
                progress_cb=_ckpt,
                cancel_check=cancel_check,
            )

            if use_interactive_mcp and (not comp_res.success or not spec.solidcraft_script):
                _ckpt("Construcción interactiva paso a paso en SolidCraft MCP (respaldo)", bp.nombre_pieza)
                mcp_cmds, mcp_params, mcp_model = self._run_interactive_mcp_session(
                    input_file=input_file,
                    evidencia=evidencia,
                    bp=bp,
                    evidence_str=evidence_str,
                    user_specs=user_specs,
                    target_page=target_page,
                    progress_cb=_ckpt,
                    cancel_check=cancel_check,
                )
                if mcp_cmds:
                    spec_m, comp_m, eval_m, issues_m = self._build_and_stabilize(
                        job_id=jid,
                        bp=bp,
                        init_commands=mcp_cmds,
                        extra_params=mcp_params,
                        user_specs=user_specs,
                        init_model=mcp_model,
                        stuck_models=stuck_models,
                        seen_sigs=seen_sigs,
                        progress_cb=_ckpt,
                        cancel_check=cancel_check,
                    )
                    is_sheet_tmp = self._normalize_family(bp.familia_pieza) == "chapa_metalica"
                    if self._score_build(comp_m, eval_m, issues_m, is_sheet_tmp, bp.bbox_esperado_mm) > self._score_build(
                        comp_res, eval_data, issues, is_sheet_tmp, bp.bbox_esperado_mm
                    ):
                        spec, comp_res, eval_data, issues = spec_m, comp_m, eval_m, issues_m

            # 3. Fase 3: Render 4 vistas + Auditoría visual cruzada (hasta 2 reparaciones visuales) con rollback anti-regresión
            collage_path = self._ensure_4view_collage() if comp_res.success else None
            audit: Optional[FourViewAuditResponse] = None
            is_sheet = self._normalize_family(bp.familia_pieza) == "chapa_metalica"
            best_overall = (spec, comp_res, eval_data, issues, collage_path)
            best_score = self._score_build(comp_res, eval_data, issues, is_sheet, bp.bbox_esperado_mm)
            vis_backup = self.job_dir / ".cad_direct_vis_best"
            if comp_res.success:
                self._backup_cad_dir(vis_backup)

            for vis_round in range(1, 4):
                if not (comp_res.success and collage_path and collage_path.exists()):
                    break
                _ckpt(f"Auditoría visual 4 vistas (ronda {vis_round}/3)", bp.nombre_pieza)
                audit = self._visual_audit_4views(
                    input_file,
                    evidencia,
                    bp,
                    collage_path,
                    eval_data,
                    target_page,
                    comp_res=comp_res,
                )
                bbox_err_msg = self._check_bbox_against_blueprint(bp, eval_data, comp_res=comp_res)
                if bbox_err_msg and audit is not None:
                    audit.aprobado = False
                    if bbox_err_msg not in audit.discrepancias:
                        audit.discrepancias.insert(0, bbox_err_msg)
                    if not audit.correccion_quirurgica:
                        audit.correccion_quirurgica = bbox_err_msg
                if audit is None or audit.aprobado:
                    break
                if vis_round == 3:
                    break

                _ckpt("Ajuste visual quirúrgico en SolidCraft", "; ".join(audit.discrepancias[:2])[:90])
                try:
                    v_resp, v_model = self._visual_repair_script(
                        input_file,
                        evidencia,
                        bp,
                        spec.solidcraft_script or [],
                        audit,
                        collage_path,
                        target_page,
                        comp_res=comp_res,
                    )
                except Exception as vexc:
                    logger.warning(f"[SolidCraftDirectAgent] Reparación visual falló: {vexc}")
                    break

                if not v_resp.commands:
                    break

                spec_v, comp_v, eval_v, issues_v = self._build_and_stabilize(
                    job_id=jid,
                    bp=bp,
                    init_commands=v_resp.commands,
                    extra_params=list(v_resp.parametros_actualizados or extra_params),
                    user_specs=user_specs,
                    init_model=v_model,
                    stuck_models=set(),
                    seen_sigs=seen_sigs,
                    progress_cb=_ckpt,
                    cancel_check=cancel_check,
                )
                score_v = self._score_build(comp_v, eval_v, issues_v, is_sheet, bp.bbox_esperado_mm)
                collage_v = self._ensure_4view_collage() if comp_v.success else None
                if score_v >= best_score:
                    best_score = score_v
                    spec, comp_res, eval_data, issues, collage_path = spec_v, comp_v, eval_v, issues_v, collage_v
                    best_overall = (spec, comp_res, eval_data, issues, collage_path)
                    self._backup_cad_dir(vis_backup)
                else:
                    logger.info("[SolidCraftDirectAgent] Rollback visual: la versión anterior compiló mejor.")
                    self._restore_cad_dir(vis_backup)
                    spec, comp_res, eval_data, issues, collage_path = best_overall
                    break

            shutil.rmtree(vis_backup, ignore_errors=True)

            is_ok = bool(comp_res.success and not issues and (audit is None or audit.aprobado))
            spec.aprobado_por_usuario = is_ok
            percepcion = self._persist_all_outputs(
                job_id=jid,
                input_file=input_file,
                spec=spec,
                bp=bp,
                comp_res=comp_res,
                eval_data=eval_data,
                issues=issues,
                audit=audit,
                collage_path=collage_path,
            )
            return percepcion, spec, bp

        except Exception as exc:
            from .orquestador_agent import ActionCancelledError

            if isinstance(exc, ActionCancelledError):
                raise
            err_msg = (
                f"No fue posible construir '{input_file.name}' con SolidCraft Direct Agent "
                f"(motivo: {exc})."
            )
            logger.warning(f"[SolidCraftDirectAgent] {err_msg}")
            spec = ModelSpec(
                job_id=jid,
                nombre_pieza=input_file.stem,
                unidades="mm",
                estrategia=EstrategiaConstruccion(
                    que_estoy_viendo=err_msg,
                    familia_pieza="solido_mecanizado",
                    subtipo_pieza="sin_interpretacion_ia",
                    enfoque_modelado="error_sin_ia",
                ),
                material=EspecificacionMaterial(tipo="solido_mecanizado", nombre="Sin definir", espesor=2.0),
                parametros={},
                operaciones=[],
                resumen_para_usuario=err_msg,
                aprobado_por_usuario=False,
                origen_interpretacion="error_sin_ia",
                error_interpretacion=err_msg,
            )
            (self.job_dir / "model_spec.json").write_text(spec.model_dump_json(indent=2), encoding="utf-8")
            (self.job_dir / "resumen_interpretacion.md").write_text(
                f"# Interpretación Pendiente\n\n> [!WARNING]\n> {err_msg}\n",
                encoding="utf-8",
            )
            return None, spec, None

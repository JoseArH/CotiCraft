from __future__ import annotations

import json
import logging
import subprocess
import tempfile
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont, ImageOps
from pydantic import BaseModel, Field, field_validator

from ..ai import run_with_model_fallback
from ..ai.local_ollama import local_ollama
from ..config import hidden_subprocess_kwargs, settings
from ..models.cad_ir import CadProgram, ExpectedVerification
from ..models.evidencia import EvidenciaResult
from ..models.model_spec import (
    Ambiguedad,
    Contradiccion,
    EspecificacionMaterial,
    EstrategiaConstruccion,
    FuenteDato,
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

logger = logging.getLogger("gravity.visual_cad_designer")

_VALID_FAMILIES = {
    "chapa_metalica",
    "perfil_estructural",
    "tuberia_conducto",
    "plastico_moldeado",
    "madera_carpinteria",
    "solido_mecanizado",
}


class ParametroItemIA(BaseModel):
    nombre: str
    valor: Any
    unidad: str = "mm"
    origen: str = "cotas_plano"
    confianza: float = 0.9
    descripcion: str = ""


class VisualCadDesignResponse(BaseModel):
    """Esquema compacto y tolerante para que VLMs gratuitos diseñen cualquier pieza en 1 pasada."""

    modo_documento: Literal["pieza_unica", "multi_pieza_por_pagina"] = "pieza_unica"
    paginas_piezas: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Si modo_documento=='multi_pieza_por_pagina', lista [{pagina: int, nombre_pieza: str}]",
    )
    nombre_pieza: str = "Pieza interpretada"
    que_estoy_viendo: str = ""
    familia_pieza: str = "solido_mecanizado"
    subtipo_pieza: str = "general"
    material_nombre: str = "Acero"
    espesor_mm: Optional[float] = None
    k_factor: Optional[float] = 0.44
    radio_doblado_mm: Optional[float] = None
    vistas_detectadas: List[Dict[str, Any]] = Field(default_factory=list)
    parametros: List[ParametroItemIA] = Field(default_factory=list)
    verificacion_esperada: ExpectedVerification = Field(default_factory=ExpectedVerification)
    cad_program: CadProgram = Field(default_factory=CadProgram)
    ambiguedades: List[Dict[str, Any]] = Field(default_factory=list)
    supuestos: List[Dict[str, Any]] = Field(default_factory=list)
    contradicciones: List[Dict[str, Any]] = Field(default_factory=list)
    resumen_para_usuario: str = ""

    @field_validator("ambiguedades", "supuestos", "contradicciones", mode="before")
    @classmethod
    def _coerce_note_items(cls, value: Any, info: Any) -> List[Dict[str, Any]]:
        if not isinstance(value, list):
            return []
        field_key = {
            "ambiguedades": "descripcion",
            "supuestos": "justificacion",
            "contradicciones": "diferencia",
        }.get(getattr(info, "field_name", ""), "descripcion")
        out: List[Dict[str, Any]] = []
        for item in value:
            if isinstance(item, dict):
                out.append(item)
            elif isinstance(item, str) and item.strip():
                out.append({field_key: item.strip()})
        return out


class VisualRepairResponse(BaseModel):
    """Parche devuelto por el VLM cuando el kernel o el Crítico detectan un error."""

    diagnostico: str = ""
    parametros: List[ParametroItemIA] = Field(default_factory=list)
    verificacion_esperada: Optional[ExpectedVerification] = None
    cad_program: CadProgram


class VisualAuditResult(BaseModel):
    """Resultado de auditoría visual comparando el plano original contra el collage 2x2 de renders 3D."""

    aprobado: bool = True
    confianza: float = 0.85
    discrepancias: List[str] = Field(default_factory=list)
    correccion_sugerida: str = ""
    motor_usado: str = ""


class PiezaConstructivaItem(BaseModel):
    """Descripción constructiva individual de una pieza identificada en un plano o imagen."""

    nombre: str = "Pieza 1"
    familia_pieza: str = "solido_mecanizado"
    espesor_mm: Optional[float] = None
    cotas_principales_mm: str = ""
    cantidad_pliegues: int = 0
    cantidad_perforaciones: int = 0
    pasos_construccion: List[str] = Field(default_factory=list)

    @field_validator("pasos_construccion", mode="before")
    @classmethod
    def _coerce_pasos(cls, value: Any) -> List[str]:
        if not isinstance(value, list):
            return []
        return [str(v).strip() for v in value if str(v).strip()]


class ConstructivePlanReport(BaseModel):
    """Etapa 1: Informe contextual y plan constructivo paramétrico previo al código CAD IR."""

    resumen_contextual: str = ""
    tipo_objeto: str = ""
    cantidad_piezas_en_archivo: int = 1
    hay_multiples_piezas: bool = False
    piezas: List[PiezaConstructivaItem] = Field(default_factory=list)
    estrategia_cad_recomendada: str = ""
    pasos_parametricos: List[str] = Field(default_factory=list)
    advertencias_geometricas: List[str] = Field(default_factory=list)

    @field_validator("pasos_parametricos", "advertencias_geometricas", mode="before")
    @classmethod
    def _coerce_str_list(cls, value: Any) -> List[str]:
        if not isinstance(value, list):
            return []
        return [str(v).strip() for v in value if str(v).strip()]


class LocalTriageResult(BaseModel):
    """Triaje rápido y pre-lectura OCR realizada por el VLM local en Ollama."""

    complejidad: Literal["simple", "compleja"] = "compleja"
    familia_estimada: str = "solido_mecanizado"
    conteo_pliegues_estimado: int = 0
    es_chapa_multiplegado: bool = False
    es_conjunto_o_estructura: bool = False
    confianza_local: float = 0.0
    material_detectado: str = ""
    espesor_mm_detectado: Optional[float] = None
    escala_detectada: str = ""
    cotas_ocr: List[str] = Field(default_factory=list)
    notas_tecnicas: List[str] = Field(default_factory=list)


class LocalVectorContextResult(BaseModel):
    """Contexto semántico corto extraído en local (solo texto/GBNF) desde el digest vectorial."""

    familia_estimada: Literal[
        "chapa_metalica",
        "perfil_estructural",
        "tuberia_conducto",
        "plastico_moldeado",
        "madera_carpinteria",
        "solido_mecanizado",
    ] = "solido_mecanizado"
    complejidad: Literal["simple", "compleja"] = "compleja"
    es_chapa_multiplegado: bool = False
    conteo_pliegues_estimado: int = 0
    bbox_3d_mm: List[float] = Field(default_factory=list)
    espesor_mm: Optional[float] = None
    material_detectado: str = ""
    correspondencia_ejes: str = ""
    resumen_tecnico: str = ""
    parametros_clave: List[str] = Field(default_factory=list)


class LocalPdfPageEntry(BaseModel):
    pagina: int
    categoria: Literal["caratula_o_bom", "pieza_simple", "pieza_compleja", "misma_pieza_otra_vista"] = "pieza_compleja"
    nombre_pieza: str = ""


class LocalPdfPageIndex(BaseModel):
    """Clasificación por página ejecutada localmente para filtrar PDFs multi-página antes de gastar cuota nube."""

    modo_documento: Literal["pieza_unica", "multi_pieza_por_pagina"] = "pieza_unica"
    paginas: List[LocalPdfPageEntry] = Field(default_factory=list)

    @field_validator("modo_documento", mode="before")
    @classmethod
    def _coerce_modo_documento(cls, value: Any) -> str:
        low = str(value or "").strip().lower()
        if "multi" in low:
            return "multi_pieza_por_pagina"
        if any(k in low for k in ("unica", "misma", "single", "same")):
            return "pieza_unica"
        return "pieza_unica"


_LOCAL_SYSTEM_PROMPT_COMPACT = (
    "Eres Diseñador CAD Universal para SolidCraft 0.49.1. Responde únicamente JSON válido sin plantillas fijas.\n"
    "Prioridad: user_specs > notas/cotas explícitas (si dicen ALL DIMENSIONS ARE IN MILLIMETERS o mm, ignora pulgadas de cajetín) > PDF vectorial*escala > píxeles.\n"
    "Ejes SolidCraft: XY=[+X,+Y] positive +Z; XZ=[+X,-Z] positive +Y; YZ=[+Y,+Z] positive +X.\n"
    "Chapa metálica (NUNCA bloque sólido): usa `sheet_rules` + (`sheet_contour` open YZ/XZ para canales L/U/Z/omega o `sheet_base` + `sheet_tab`/`sheet_edge_flange`/`then`/`sheet_hem`/`sheet_perforate`) + `sheet_flat_pattern`. "
    "No mutiles pliegues, pestañas ni perforaciones para evitar errores: usa `sheet_contour` + `sheet_tab` (lengüetas locales coplanares) + `extrude(cut)` / `sheet_unfold_cut_refold` o muescas previas en `sheet_base`.\n"
    "Declara siempre `parametros` editables en MAYÚSCULAS y `verificacion_esperada.bbox_mm` real."
)


_IR_MANUAL_COMPACT = """
CONTRATO EXACTO DE PRIMITIVAS CAD IR (`cad_program.steps`):
Cada paso es {"id": str, "op": str, "description": str, "params": dict}.
Puedes usar nombres de parámetros (ej. "T", "L", "W/2", "-L/2") en números y coordenadas!

1. `sheet_rules`: {"name"?: str, "thickness": expr, "k_factor"?: float (0.44), "bend_radius"?: expr, "gap"?: expr, "corner_relief_shape"?: "tear"|"round"|"notch"|"rectangular", "relief_width"?: expr, "relief_depth"?: expr}
2. `sheet_base`: {"plane"?: "XY"|"XZ"|"YZ", "offset"?: expr, "rect"?: {"p0": [u,v], "p1": [u,v]}, "points"?: [[u,v],...], "holes"?: [{"center":[u,v],"diameter":expr}]}
3. `sheet_contour`: {"plane"?: "YZ"|"XZ", "points": [[u,v],...], "distance": expr, "dimension_reference"?: "outer"|"inner", "flip"?: bool, "reverse"?: bool}
   - Nota: En YZ, [u,v]=[Y,Z] y distance va en +X, mientras que en XZ [u,v]=[X,-Z] y distance va en +Y. En polilínea abierta el espesor se suma hacia un lado (en perfiles U/sombrero con pestañas horizontales en ambos extremos, si la altura total exterior es H y el espesor es T, define las crestas a H - T o verifica la altura final para no exceder H). Patrón recomendado para canales L, U, Z u omega (cotas exteriores + "dimension_reference": "outer"): dibuja en YZ/XZ la sección abierta completa con sus alas superiores o usa canal U en `sheet_contour` + `sheet_edge_flange` (`position: "inside"`). IMPORTANTE en SolidCraft: `extrude(cut)` NO soporta cortar atravesando una zona de pliegue doblada (`not supported yet at a slant, on a roll or across a bend`); mantén los recortes de muescas fuera del radio de pliegue (`bend_radius`) o usa `sheet_unfold_cut_refold`, y aplica chaflanes diagonales de extremo solo sobre las paredes verticales (`|X| <= ancho_canal/2 + espesor`) sin invadir el pliegue de las pestañas. Perforaciones con `hole` o `extrude(cut)` en las caras planas.
4. `sheet_edge_flange`: {"edge_selector": EdgeSelector | [EdgeSelector,...], "height": expr, "angle"?: expr, "radius"?: expr, "position"?: "inside"|"outside"|"middle"|"material_outside"|"tangent", "height_from"?: "outer"|"inner"|"tangent", "flip"?: bool, "corner_relief_shape"?: str, "corner_relief"?: expr, "segments"?: [{"from":0..1,"to":0..1,"angle"?:expr,"height"?:expr,"flip"?:bool}] (deben cubrir TODA la arista 0..1; para pestañas parciales o lengüetas coplanares usa `sheet_tab` sobre la cara plana, o muesca `sheet_base` + `sheet_fold`), "then"?: [{"angle"?:expr,"height":expr,"flip"?:bool}]}
   - `EdgeSelector`: {"axis"?: "X"|"Y"|"Z", "at_x"?: "min"|"max"|"mid"|num, "at_y"?: "min"|"max"|"mid"|num, "at_z"?: "min"|"max"|"mid"|num, "near"?: [x,y,z], "min_length"?: num, "max_length"?: num, "select_all_matching"?: bool}
5. `sheet_tab`: {"plane"?: "XY"|"XZ"|"YZ"|FaceSelector, "offset"?: expr, "rect"?: {"p0":[u,v],"p1":[u,v]}, "points"?: [[u,v],...], "holes"?: [{"center":[u,v],"diameter":expr}], "body"?: str}
   - Nota `sheet_tab` (0.49.1): Une una lengüeta/pestaña coplanar al mismo cuerpo sobre una cara plana existente; se despliega con su panel y admite luego `sheet_edge_flange`/`sheet_fold`/`sheet_hem`.
6. `sheet_fold`: {"points": [[x1,y1,z1],[x2,y2,z2]], "angle"?: expr, "radius"?: expr, "position"?: "centerline"|"start"|"end"|"mould", "fixed"?: [x,y,z], "flip"?: bool}
7. `sheet_hem`: {"edge_selector": EdgeSelector | [EdgeSelector,...], "length": expr, "gap"?: expr, "flip"?: bool}
   - Nota `sheet_hem`: Crea dobleces cerrados o abiertos de 180° en bordes de pestaña (ej. dobladillo de refuerzo).
8. `sheet_perforate`: {"diameter": expr, "pitch": expr, "margin"?: expr, "pattern"?: "staggered"|"square", "plane"?: "XY"|"XZ"|"YZ"|FaceSelector, "offset"?: expr, "rect"?: {"p0":[u,v],"p1":[u,v]}, "points"?: [[u,v],...], "body"?: str}
   - Nota `sheet_perforate` (0.49.1): Genera un campo regular de perforaciones/rejilla en patrón plano y DXF (capa PERFORATION) sin recargar el B-Rep.
9. `sheet_unfold_cut_refold`: {"cut_plane"?: "XY"|"XZ"|"YZ", "offset"?: expr, "rectangles"?: [{"p0":[u,v],"p1":[u,v]}], "circles"?: [{"center":[u,v],"diameter":expr}], "slots"?: [{"p0":[u,v],"p1":[u,v],"width":expr}], "polygons"?: [[[u,v],...]]}
10. `sheet_recognize`: {"body"?: "Body1", "face_selector"?: FaceSelector}
11. `sheet_flat_pattern`: {"body"?: "Body1"}
12. `extrude`: {"plane"?: "XY"|"XZ"|"YZ"|FaceSelector, "offset"?: expr, "start_offset"?: expr, "operation"?: "new"|"join"|"cut"|"intersect", "direction"?: "positive"|"negative"|"symmetric", "distance"?: expr, "distance2"?: expr, "through_all"?: bool, "taper"?: expr, "corner"?: "preserve_curvature"|"tangent"|"round", "points"?: [[u,v],...], "rectangles"?: [{"p0":[u,v],"p1":[u,v]}], "circles"?: [{"center":[u,v],"diameter":expr}], "slots"?: [{"p0":[u,v],"p1":[u,v],"width":expr}]}
13. `revolve`: {"plane"?: "XZ"|"XY"|"YZ", "points": [[u,v],...], "axis": "X"|"Y"|"Z", "angle"?: expr, "operation"?: "new"|"join"|"cut"}
14. `hole`: {"plane"?: "XY"|"XZ"|"YZ"|FaceSelector, "offset"?: expr, "centers"?: [[u,v],...], "positions"?: [[x,y,z],...], "diameter"?: expr, "thread"?: str, "clearance"?: str, "head"?: "ISO 4762"|"ISO 7380-1"|"ISO 10642", "fit"?: "close"|"normal"|"loose", "modeled"?: bool, "depth"?: expr, "through_all"?: bool, "type"?: "simple"|"counterbore"|"countersink", "cb_diameter"?: expr, "cb_depth"?: expr}
15. `slot`: {"plane"?: "XY"|"XZ"|"YZ"|FaceSelector, "offset"?: expr, "p0": [u,v], "p1": [u,v], "width": expr, "operation"?: "cut"|"new"|"join", "distance"?: expr, "through_all"?: bool}
16. `fillet`: {"edge_selector": EdgeSelector | [EdgeSelector,...], "radius": expr, "type"?: "constant"|"curvature"|"variable", "corner"?: "rolling"|"g2", "turn"?: "mitre"|"swept", "tangent_chain"?: bool, "fit"?: "reduce"|"exact"|"taper"}
17. `chamfer`: {"edge_selector": EdgeSelector | [EdgeSelector,...], "distance": expr, "distance2"?: expr, "angle"?: expr, "tangent_chain"?: bool}
18. `shell`: {"face_selector": FaceSelector | [FaceSelector,...], "thickness": expr, "direction"?: "inside"|"outside"|"both"}
19. `pipe`: {"plane"?: "XY"|"XZ"|"YZ", "points": [[u,v],...], "bend_radius"?: expr, "diameter": expr, "wall"?: expr, "operation"?: "new"|"join"|"cut"}
20. `sweep`: {"profile_plane"?: "YZ"|"XZ"|"XY", "profile_points"?: [[u,v],...], "profile_circle_diameter"?: expr, "path_plane"?: "XY"|"XZ"|"YZ", "path_points": [[u,v],...], "path_bend_radius"?: expr, "orientation"?: "perpendicular"|"parallel", "operation"?: "new"|"join"|"cut"}
21. `loft`: {"sections": [{"plane": "XY", "offset": expr, "points"?: [[u,v],...], "circle_diameter"?: expr, "rect"?: {"p0":[u,v],"p1":[u,v]}}], "operation"?: "new"|"join"|"cut"}
22. `frame_member`: {"plane"?: "XY"|"XZ"|"YZ", "points": [[u,v],...], "profile": {"kind": "channel"|"i_beam"|"angle"|"rect_tube"|"round_tube"|"bar", "height": expr, "width": expr, "wall"?: expr (tubos), "thickness"?: expr (angle), "web"?: expr, "flange"?: expr, "root_radius"?: expr}, "anchor"?: "center", "locate"?: [x,y], "angle"?: expr, "corner"?: "auto"|"none"|"mitre"|"butt", "coped"?: bool, "fit_ends"?: bool, "gap"?: expr}
23. `pattern_rectangular`: {"dir1": [x,y,z], "count1": int, "spacing1": expr, "dir2"?: [x,y,z], "count2"?: int, "spacing2"?: expr}
24. `pattern_circular`: {"axis": "X"|"Y"|"Z", "count": int, "angle"?: expr}
25. `mirror`: {"plane": "XY"|"XZ"|"YZ"}
26. `insert_pdf_svg`: {"view_id": str, "plane"?: "XY"|"XZ"|"YZ", "offset"?: expr, "target_width_mm": expr, "as_sheet_metal"?: bool, "distance"?: expr, "operation"?: "new"|"join"|"cut"}
27. `trace_image_silhouette`: {"view_id"?: str, "plane"?: "XY"|"XZ"|"YZ", "target_width_mm": expr, "distance": expr, "as_sheet_metal"?: bool}
28. `raw_solidcraft`: {"commands": [{"command": str, "params": dict}]}
`FaceSelector`: {"near"?: [x,y,z], "normal"?: [nx,ny,nz], "at_x"?: "min"|"max"|num, "at_y"?: "min"|"max"|num, "at_z"?: "min"|"max"|num, "largest"?: bool}
""".strip()


class VisualCadDesignerAgent(BaseAgent):
    """
    Agente Multimodal Unificado (Gravity v3 Universal):
    Ve directamente la imagen o PDF, comprende la pieza y construye parámetros editables + programa CAD IR
    sin depender de ninguna plantilla preestablecida.
    """

    def __init__(self, job_dir: Path, prompt_file: Optional[Path] = None):
        prompt_path = prompt_file or (
            Path(__file__).resolve().parent.parent.parent / "agents" / "7_disenador_cad_visual.md"
        )
        super().__init__(prompt_path, job_dir)

    @staticmethod
    def _resize_png_bytes(img_bytes: bytes, max_side: int = 1800) -> bytes:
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
    def _mime_for_image(path: Path) -> str:
        sfx = path.suffix.lower()
        if sfx in (".jpg", ".jpeg"):
            return "image/jpeg"
        if sfx == ".webp":
            return "image/webp"
        return "image/png"

    @classmethod
    def _ensure_view_crops(
        cls,
        input_file: Path,
        evidencia: Optional[EvidenciaResult] = None,
        target_page: Optional[int] = None,
        max_crops: int = 4,
    ) -> List[bytes]:
        """Reúne recortes de alta resolución (vistas detectadas o cuadrantes con solapamiento 8%) para PDF e imagen."""
        if max_crops <= 0:
            return []

        crops: List[bytes] = []
        if evidencia:
            for v in evidencia.vistas_pdf or []:
                if target_page is not None and v.pagina != target_page:
                    continue
                cp = v.ruta_crop_completo
                if cp and Path(cp).exists():
                    try:
                        crops.append(cls._resize_png_bytes(Path(cp).read_bytes(), 1600))
                    except Exception:
                        pass
                if len(crops) >= max_crops:
                    return crops

        if len(crops) >= 2:
            return crops[:max_crops]

        # Si el plano (PDF renderizado o imagen) tuvo < 2 recortes automáticos, divide la lámina en 4 cuadrantes
        # con 8% de solapamiento para asegurar lectura nítida de cada vista ortogonal e isométrica.
        source_bytes: Optional[bytes] = None
        sfx = input_file.suffix.lower()
        if sfx in (".pdf", ".dxf", ".dwg"):
            pages = (evidencia.paginas_renderizadas if evidencia else []) or []
            page_path: Optional[Path] = None
            if target_page is not None and 1 <= target_page <= len(pages):
                page_path = Path(pages[target_page - 1])
            elif pages:
                page_path = Path(pages[0])
            if page_path and page_path.exists():
                source_bytes = page_path.read_bytes()
        elif input_file.exists():
            source_bytes = input_file.read_bytes()

        if not source_bytes:
            return crops[:max_crops]

        try:
            with Image.open(BytesIO(source_bytes)) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                w, h = im.size
                if w < 400 or h < 400:
                    return crops[:max_crops]
                mx = int(w * 0.54)
                my = int(h * 0.54)
                sx = int(w * 0.46)
                sy = int(h * 0.46)
                boxes = [
                    (0, 0, mx, my),
                    (sx, 0, w, my),
                    (0, sy, mx, h),
                    (sx, sy, w, h),
                ]
                for box in boxes:
                    if len(crops) >= max_crops:
                        break
                    q = im.crop(box)
                    buf = BytesIO()
                    q.save(buf, format="PNG")
                    crops.append(cls._resize_png_bytes(buf.getvalue(), 1600))
        except Exception:
            pass
        return crops[:max_crops]

    @classmethod
    def _build_media_payload(
        cls,
        provider: Any,
        input_file: Path,
        evidencia: Optional[EvidenciaResult] = None,
        target_page: Optional[int] = None,
        extra_images: Optional[List[Tuple[bytes, str]]] = None,
        max_crops: int = 4,
    ) -> List[Tuple[bytes, str]]:
        """Construye la lista óptima de adjuntos (PDF/imagen base + hasta 4 recortes de vistas ampliadas)."""
        payload: List[Tuple[bytes, str]] = []
        supports_pdf = bool(getattr(provider, "supports_native_pdf", False))
        sfx = input_file.suffix.lower()
        is_pdf = sfx == ".pdf"
        is_cad_vec = sfx in (".dxf", ".dwg")

        if is_pdf or is_cad_vec:
            pdf_size = input_file.stat().st_size if (is_pdf and input_file.exists()) else 0
            if is_pdf and supports_pdf and target_page is None and 0 < pdf_size <= 8 * 1024 * 1024:
                payload.append((input_file.read_bytes(), "application/pdf"))
            else:
                # OpenRouter / Ollama / otros proveedores o página específica de PDF multi-página
                pages = (evidencia.paginas_renderizadas if evidencia else []) or []
                if target_page is not None and 1 <= target_page <= len(pages):
                    p_sel = Path(pages[target_page - 1])
                    if p_sel.exists():
                        payload.append((cls._resize_png_bytes(p_sel.read_bytes(), 1800), "image/png"))
                else:
                    for p_str in pages[:3]:
                        pp = Path(p_str)
                        if pp.exists():
                            payload.append((cls._resize_png_bytes(pp.read_bytes(), 1800), "image/png"))
        else:
            if input_file.exists():
                raw = input_file.read_bytes()
                mt = cls._mime_for_image(input_file)
                # Reescalar solo si es muy grande (> 2048px) para no exceder límites de tokens/tamaño
                with Image.open(BytesIO(raw)) as im:
                    if max(im.size) > 2048:
                        raw = cls._resize_png_bytes(raw, 2048)
                        mt = "image/png"
                payload.append((raw, mt))

        for crop_bytes in cls._ensure_view_crops(
            input_file=input_file,
            evidencia=evidencia,
            target_page=target_page,
            max_crops=max_crops,
        ):
            payload.append((crop_bytes, "image/png"))

        if extra_images:
            for b, mt in extra_images:
                payload.append((b, mt))

        return payload

    @classmethod
    def _build_local_png_images(
        cls,
        input_file: Path,
        evidencia: Optional[EvidenciaResult] = None,
        target_page: Optional[int] = None,
        extra_images: Optional[List[Tuple[bytes, str]]] = None,
        max_side: int = 1280,
        max_crops: int = 2,
    ) -> List[bytes]:
        """Prepara imágenes PNG comprimidas para Ollama local (nunca envía PDF crudo ni excede 1280px)."""
        out_imgs: List[bytes] = []
        sfx = input_file.suffix.lower()
        is_pdf = sfx in (".pdf", ".dxf", ".dwg")

        if is_pdf:
            pages = (evidencia.paginas_renderizadas if evidencia else []) or []
            if target_page is not None and 1 <= target_page <= len(pages):
                p_sel = Path(pages[target_page - 1])
                if p_sel.exists():
                    out_imgs.append(cls._resize_png_bytes(p_sel.read_bytes(), max_side))
            else:
                for p_str in pages[:2]:
                    pp = Path(p_str)
                    if pp.exists():
                        out_imgs.append(cls._resize_png_bytes(pp.read_bytes(), max_side))
            if evidencia and max_crops > 0:
                added = 0
                for v in evidencia.vistas_pdf or []:
                    if target_page is not None and v.pagina != target_page:
                        continue
                    cp = v.ruta_crop_completo
                    if cp and Path(cp).exists():
                        out_imgs.append(cls._resize_png_bytes(Path(cp).read_bytes(), 1024))
                        added += 1
                        if added >= max_crops:
                            break
        else:
            if input_file.exists():
                out_imgs.append(cls._resize_png_bytes(input_file.read_bytes(), max_side))
            if evidencia and max_crops > 0 and evidencia.subtipo_entrada == "imagen_plano_2d":
                for v in (evidencia.vistas_pdf or [])[:max_crops]:
                    cp = v.ruta_crop_completo
                    if cp and Path(cp).exists():
                        out_imgs.append(cls._resize_png_bytes(Path(cp).read_bytes(), 1024))

        if extra_images:
            for b, _ in extra_images:
                out_imgs.append(cls._resize_png_bytes(b, max_side))

        return out_imgs

    @staticmethod
    def _precheck_local_cad_program(
        job_dir: Path,
        spec: ModelSpec,
        evidencia: EvidenciaResult,
    ) -> Tuple[bool, str]:
        """Compila en headless con solidcraft-cli antes de aceptar una solución local sin gasto cloud."""
        from ..compiler.ir_compiler import CompositionalIRCompiler
        from ..compiler.solidcraft_catalog import SOLIDCRAFT_CLI_PATH

        if not spec.cad_program or not spec.cad_program.steps:
            return False, "cad_program vacío"
        if not SOLIDCRAFT_CLI_PATH.exists():
            return False, "solidcraft-cli no disponible para validar construcción local"

        try:
            ir_compiler = CompositionalIRCompiler(work_dir=job_dir, evidencia=evidencia.model_dump())
            ir_cmds, _ = ir_compiler.compile_program(spec.model_dump())
            if not ir_cmds:
                return False, "programa IR sin comandos ejecutables"
            script = [{"command": "file.new", "params": {}}] + ir_cmds + [{"command": "inspect.measure", "params": {}}]
            with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
                json.dump(script, tf)
                tmp_script = Path(tf.name)
            try:
                proc = subprocess.run(
                    [str(SOLIDCRAFT_CLI_PATH), "run", str(tmp_script), "--results"],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    timeout=35,
                    **hidden_subprocess_kwargs(),
                )
            finally:
                try:
                    tmp_script.unlink(missing_ok=True)
                except Exception:
                    pass

            if proc.returncode != 0 or not proc.stdout.strip():
                return False, (proc.stderr or proc.stdout or "falló ejecución solidcraft-cli")[:260]
            res_list = json.loads(proc.stdout)
            if not isinstance(res_list, list) or not res_list:
                return False, "respuesta vacía de solidcraft-cli"
            for item in res_list:
                if isinstance(item, dict) and item.get("error"):
                    return False, str(item["error"])[:260]

            measure = res_list[-1] if isinstance(res_list[-1], dict) else {}
            bodies = measure.get("bodies") or []
            if not bodies:
                return False, "no generó ningún cuerpo sólido"
            if not any(bool(b.get("closed", True)) for b in bodies):
                return False, "cuerpo generado abierto (closed=False)"

            verif = spec.verificacion_esperada
            if verif is not None:
                if verif.is_sheet_metal and not any(bool(b.get("sheet_metal", False)) for b in bodies):
                    return False, "la pieza esperaba chapa metálica (sheet_metal=True)"
                if isinstance(verif.bbox_mm, list) and len(verif.bbox_mm) == 3 and all(float(x) > 0 for x in verif.bbox_mm):
                    raw_bb = bodies[0].get("bbox") or {}
                    bmin, bmax = raw_bb.get("min"), raw_bb.get("max")
                    if isinstance(bmin, list) and isinstance(bmax, list) and len(bmin) == 3:
                        real_sorted = sorted([abs(bmax[0] - bmin[0]), abs(bmax[1] - bmin[1]), abs(bmax[2] - bmin[2])])
                        exp_sorted = sorted([float(x) for x in verif.bbox_mm])
                        for ev_v, rv_v in zip(exp_sorted, real_sorted):
                            if abs(rv_v - ev_v) > max(1.0, 0.03 * ev_v):
                                return False, f"bbox inconsistente ({rv_v:.1f} vs {ev_v:.1f} mm)"
            return True, "ok"
        except Exception as exc:
            return False, f"excepción precheck: {exc}"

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
    def _op_to_tipo_operacion(op_name: str) -> TipoOperacion:
        mapping = {
            "sheet_rules": TipoOperacion.REGLA_CHAPA,
            "sheet_base": TipoOperacion.CARA_BASE_CHAPA,
            "sheet_contour": TipoOperacion.PESTANA_CONTORNO,
            "sheet_edge_flange": TipoOperacion.PESTANA_ARISTA,
            "sheet_fold": TipoOperacion.PLIEGUE_CHAPA,
            "sheet_hem": TipoOperacion.DOBLADILLO_CHAPA,
            "sheet_unfold_cut_refold": TipoOperacion.CORTE,
            "sheet_recognize": TipoOperacion.REGLA_CHAPA,
            "sheet_flat_pattern": TipoOperacion.DESARROLLO_PLANO,
            "extrude": TipoOperacion.EXTRUSION,
            "revolve": TipoOperacion.REVOLUCION,
            "hole": TipoOperacion.AGUJERO,
            "slot": TipoOperacion.CORTE,
            "fillet": TipoOperacion.REDONDEO,
            "chamfer": TipoOperacion.CHAFLAN,
            "shell": TipoOperacion.VACIADO_SHELL,
            "pipe": TipoOperacion.TUBERIA,
            "sweep": TipoOperacion.BARRIDO,
            "loft": TipoOperacion.EXTRUSION,
            "frame_member": TipoOperacion.MIEMBRO_ESTRUCTURAL,
            "pattern_rectangular": TipoOperacion.PATRON,
            "pattern_circular": TipoOperacion.PATRON,
            "mirror": TipoOperacion.PATRON,
            "insert_pdf_svg": TipoOperacion.SKETCH,
            "trace_image_silhouette": TipoOperacion.SKETCH,
        }
        return mapping.get((op_name or "").strip().lower(), TipoOperacion.EXTRUSION)

    @classmethod
    def _response_to_models(
        cls,
        resp: VisualCadDesignResponse,
        job_id: str,
        input_file: Path,
        evidencia: EvidenciaResult,
        user_specs: str = "",
    ) -> Tuple[PercepcionResult, ModelSpec]:
        familia_str = cls._normalize_family(resp.familia_pieza)
        familia_enum = FamiliaPieza(familia_str)

        # Convertir parámetros lista -> dict ParametroNombrado
        parametros: Dict[str, ParametroNombrado] = {}
        for p_item in resp.parametros:
            p_name = (p_item.nombre or "").strip()
            if not p_name:
                continue
            val = p_item.valor
            if isinstance(val, str):
                try:
                    val = float(val.replace(",", "."))
                except Exception:
                    pass
            parametros[p_name] = ParametroNombrado(
                nombre=p_name,
                valor=val,
                unidad=p_item.unidad or "mm",
                origen=cls._normalize_origen(p_item.origen),
                confianza=max(0.0, min(1.0, float(p_item.confianza))),
                descripcion=p_item.descripcion or "",
            )

        # Material y espesor
        espesor_val: Any = resp.espesor_mm
        if espesor_val is None:
            for cand_k in ("T", "ESPESOR", "WALL", "ESPESOR_TABLERO"):
                if cand_k in parametros and isinstance(parametros[cand_k].valor, (int, float)):
                    espesor_val = cand_k
                    break
        if espesor_val is None:
            espesor_val = 2.0 if familia_str == "chapa_metalica" else 6.0

        # Operaciones legibles para la UI web + resumen Markdown
        operaciones: List[OperacionParametrica] = []
        comandos_clave: List[str] = []
        for idx, step in enumerate(resp.cad_program.steps, 1):
            comandos_clave.append(step.op)
            operaciones.append(
                OperacionParametrica(
                    id=step.id or f"step_{idx:02d}_{step.op}",
                    tipo=cls._op_to_tipo_operacion(step.op),
                    comando_mcp=step.op,
                    descripcion=step.description or step.op,
                    plano_o_cara=str(step.params.get("plane") or step.params.get("cut_plane") or "GLOBAL"),
                    parametros=step.params,
                )
            )

        ambiguedades: List[Ambiguedad] = []
        for i, a in enumerate(resp.ambiguedades, 1):
            ambiguedades.append(
                Ambiguedad(
                    id=str(a.get("id") or f"amb_{i}"),
                    descripcion=str(a.get("descripcion") or a.get("description") or "Dato estimado"),
                    como_se_estimo_o_midio=str(a.get("como_se_estimo_o_midio") or "Lectura visual del plano"),
                    valor_estimado=a.get("valor_estimado", ""),
                    opciones_posibles=list(a.get("opciones_posibles") or []),
                    impacto=str(a.get("impacto") or "medio"),
                    requiere_confirmacion_usuario=bool(a.get("requiere_confirmacion_usuario", True)),
                )
            )

        supuestos: List[Supuesto] = []
        for i, s in enumerate(resp.supuestos, 1):
            supuestos.append(
                Supuesto(
                    id=str(s.get("id") or f"sup_{i}"),
                    parametro_afectado=str(s.get("parametro_afectado") or "general"),
                    valor_asumido=s.get("valor_asumido", ""),
                    justificacion=str(s.get("justificacion") or ""),
                    nivel_confianza=max(0.0, min(1.0, float(s.get("nivel_confianza", 0.8)))),
                )
            )

        contradicciones: List[Contradiccion] = []
        for i, c in enumerate(resp.contradicciones, 1):
            fa = c.get("fuente_a") if isinstance(c.get("fuente_a"), dict) else {"origen": "A", "valor": str(c.get("fuente_a", "")), "referencia": ""}
            fb = c.get("fuente_b") if isinstance(c.get("fuente_b"), dict) else {"origen": "B", "valor": str(c.get("fuente_b", "")), "referencia": ""}
            contradicciones.append(
                Contradiccion(
                    id=str(c.get("id") or f"contra_{i}"),
                    elemento=str(c.get("elemento") or "cota"),
                    fuente_a=FuenteDato(
                        origen=str(fa.get("origen", "Plano")),
                        valor=fa.get("valor", ""),
                        referencia=str(fa.get("referencia", "")),
                    ),
                    fuente_b=FuenteDato(
                        origen=str(fb.get("origen", "Plano")),
                        valor=fb.get("valor", ""),
                        referencia=str(fb.get("referencia", "")),
                    ),
                    diferencia=str(c.get("diferencia") or ""),
                    resolucion_propuesta=str(c.get("resolucion_propuesta") or ""),
                    estado=str(c.get("estado") or "pendiente_confirmacion"),
                )
            )

        verif = resp.verificacion_esperada
        if familia_str == "chapa_metalica":
            verif.is_sheet_metal = True

        que_veo = resp.que_estoy_viendo or resp.resumen_para_usuario or resp.nombre_pieza
        resumen_usuario = resp.resumen_para_usuario or que_veo

        spec = ModelSpec(
            job_id=job_id,
            nombre_pieza=resp.nombre_pieza or input_file.stem,
            unidades="mm",
            estrategia=EstrategiaConstruccion(
                que_estoy_viendo=que_veo,
                familia_pieza=familia_str,
                subtipo_pieza=resp.subtipo_pieza or "general",
                enfoque_modelado="ir_composicional_universal",
                comandos_solidcraft_clave=list(dict.fromkeys(comandos_clave)),
                antipatrones_evitados=[],
            ),
            material=EspecificacionMaterial(
                tipo=familia_str,
                nombre=resp.material_nombre or "Acero",
                espesor=espesor_val,
                k_factor=resp.k_factor if resp.k_factor is not None else 0.44,
                radio_doblado_interior=resp.radio_doblado_mm if resp.radio_doblado_mm is not None else 1.5,
            ),
            parametros=parametros,
            operaciones=operaciones,
            ambiguedades=ambiguedades,
            supuestos=supuestos,
            contradicciones=contradicciones,
            resumen_para_usuario=resumen_usuario,
            aprobado_por_usuario=False,
            cad_program=resp.cad_program,
            verificacion_esperada=verif,
            origen_interpretacion="ia_multimodal",
            error_interpretacion=None,
        )

        # Construir PercepcionResult coherente
        vistas_p: List[VistaDetectada] = []
        valid_tv = {tv.value for tv in TipoVista}
        for i, vd in enumerate(resp.vistas_detectadas, 1):
            t_raw = str(vd.get("tipo") or "desconocida").lower()
            t_enum = TipoVista(t_raw) if t_raw in valid_tv else TipoVista.DESCONOCIDA
            vistas_p.append(
                VistaDetectada(
                    id=str(vd.get("id") or f"vista_{i}"),
                    tipo=t_enum,
                    confianza=max(0.0, min(1.0, float(vd.get("confianza", 0.9)))),
                    descripcion=str(vd.get("descripcion") or ""),
                )
            )
        cotas_p: List[CotaDetectada] = []
        for pname, pobj in parametros.items():
            if isinstance(pobj.valor, (int, float)):
                cotas_p.append(
                    CotaDetectada(
                        id=f"cota_{pname.lower()}",
                        texto_crudo=str(pobj.valor),
                        valor_numerico=float(pobj.valor),
                        unidad=pobj.unidad,
                        tipo=TipoCota.ESPESOR if pname in ("T", "ESPESOR", "WALL") else TipoCota.LONGITUD,
                        geometria_medida=pobj.descripcion or pname,
                        confianza=pobj.confianza,
                    )
                )

        percepcion = PercepcionResult(
            job_id=job_id,
            archivo_origen=input_file.name,
            contexto_pieza=ContextoPieza(
                que_estoy_viendo=que_veo,
                familia_pieza=familia_enum,
                subtipo_funcional=resp.subtipo_pieza or "general",
                es_chapa_o_pared_delgada=(familia_str in ("chapa_metalica", "tuberia_conducto", "plastico_moldeado")),
                tiene_desarrollo_plano=any(s.op in ("sheet_flat_pattern", "sheet_fold") for s in resp.cad_program.steps),
                indicadores_visuales=list(verif.critical_checks or []),
                estrategia_cad_recomendada=" -> ".join(comandos_clave),
                confianza_clasificacion=0.92,
            ),
            cuadro_rotulacion=CuadroRotulacion(
                titulo=resp.nombre_pieza,
                material=resp.material_nombre,
                escala=evidencia.escala_detectada,
                confianza=0.90,
            ),
            vistas=vistas_p,
            cotas=cotas_p,
            observaciones_generales=que_veo,
        )

        # Aplicar sobreescrituras explícitas del usuario si existen
        if user_specs:
            from .interprete_agent import Interprete3DAgent
            Interprete3DAgent(job_dir=Path("."))._apply_user_specs_overrides(spec, user_specs)

        return percepcion, spec

    @staticmethod
    def _format_constructive_plan_md(plan: ConstructivePlanReport) -> str:
        lines = [
            "",
            "---",
            "",
            "## Plan Constructivo Paramétrico (IA Etapa 1)",
            "",
            f"- **Tipo de objeto:** {plan.tipo_objeto or 'Pieza industrial'}",
            f"- **Piezas identificadas en el archivo:** {max(1, int(plan.cantidad_piezas_en_archivo or len(plan.piezas) or 1))}",
        ]
        if plan.resumen_contextual:
            lines.append(f"- **Contexto visual:** {plan.resumen_contextual}")
        if plan.estrategia_cad_recomendada:
            lines.append(f"- **Estrategia CAD recomendada:** {plan.estrategia_cad_recomendada}")
        if plan.hay_multiples_piezas and len(plan.piezas) > 1:
            lines.append("")
            lines.append("### Múltiples piezas detectadas en el archivo")
            for idx, p in enumerate(plan.piezas, 1):
                det = [p.familia_pieza]
                if p.espesor_mm:
                    det.append(f"e={p.espesor_mm} mm")
                if p.cantidad_pliegues:
                    det.append(f"{p.cantidad_pliegues} pliegues")
                if p.cantidad_perforaciones:
                    det.append(f"{p.cantidad_perforaciones} perf.")
                if p.cotas_principales_mm:
                    det.append(p.cotas_principales_mm)
                lines.append(f"{idx}. **{p.nombre}** ({', '.join(det)})")
                for sp in p.pasos_construccion[:6]:
                    lines.append(f"   - {sp}")
        if plan.pasos_parametricos:
            lines.append("")
            lines.append("### Secuencia constructiva paramétrica")
            for idx, step in enumerate(plan.pasos_parametricos, 1):
                lines.append(f"{idx}. {step}")
        if plan.advertencias_geometricas:
            lines.append("")
            lines.append("### Puntos críticos de geometría")
            for adv in plan.advertencias_geometricas:
                lines.append(f"- {adv}")
        return "\n".join(lines) + "\n"

    def _save_job_outputs(
        self,
        spec: ModelSpec,
        percepcion: Optional[PercepcionResult] = None,
        constructive_plan: Optional[ConstructivePlanReport] = None,
    ) -> None:
        from .interprete_agent import Interprete3DAgent

        if percepcion is not None:
            (self.job_dir / "percepcion.json").write_text(percepcion.model_dump_json(indent=2), encoding="utf-8")
        (self.job_dir / "model_spec.json").write_text(spec.model_dump_json(indent=2), encoding="utf-8")

        plan_to_render = constructive_plan
        plan_path = self.job_dir / "cad" / "plan_constructivo.json"
        if constructive_plan is not None:
            plan_path.parent.mkdir(parents=True, exist_ok=True)
            plan_path.write_text(constructive_plan.model_dump_json(indent=2), encoding="utf-8")
        elif plan_path.exists():
            try:
                plan_to_render = ConstructivePlanReport.model_validate_json(plan_path.read_text(encoding="utf-8"))
            except Exception:
                plan_to_render = None

        resumen_md = Interprete3DAgent._generar_resumen_markdown(spec)
        if plan_to_render is not None:
            resumen_md += self._format_constructive_plan_md(plan_to_render)
        (self.job_dir / "resumen_interpretacion.md").write_text(resumen_md, encoding="utf-8")

    def _load_constructive_plan(self) -> Optional[ConstructivePlanReport]:
        plan_path = self.job_dir / "cad" / "plan_constructivo.json"
        if not plan_path.exists():
            return None
        try:
            return ConstructivePlanReport.model_validate_json(plan_path.read_text(encoding="utf-8"))
        except Exception:
            return None

    @staticmethod
    def _count_cad_program_features(cad_program: Optional[CadProgram]) -> Tuple[int, int]:
        """Cuenta (bends_est, holes_est) en un CadProgram incluyendo simetrías y patrones."""
        steps = list(getattr(cad_program, "steps", None) or [])
        bends = 0
        holes = 0
        last_hole_delta = 0
        for st in steps:
            op = (st.op or "").strip()
            p = st.params or {}
            hole_delta = 0
            if op == "sheet_edge_flange":
                sel = p.get("edge_selector")
                n_edges = len(sel) if isinstance(sel, list) else 1
                n_then = len(p.get("then") or []) if isinstance(p.get("then"), list) else 0
                bends += max(1, n_edges) * (1 + n_then)
            elif op in ("sheet_fold", "sheet_hem"):
                bends += 1
            elif op == "sheet_contour":
                pts = p.get("points") or []
                if isinstance(pts, list) and len(pts) >= 3:
                    bends += len(pts) - 2
            elif op == "mirror":
                if bends > 0 and bends <= 4:
                    bends *= 2
                if holes > 0:
                    holes *= 2
            elif op == "pattern_rectangular":
                try:
                    c1 = max(1, int(p.get("count1") or 1))
                except Exception:
                    c1 = 1
                try:
                    c2 = max(1, int(p.get("count2") or 1))
                except Exception:
                    c2 = 1
                factor = c1 * c2
                if factor > 1:
                    if last_hole_delta > 0:
                        holes += last_hole_delta * (factor - 1)
                    elif holes > 0:
                        holes *= factor
            elif op == "pattern_circular":
                try:
                    cnt = max(1, int(p.get("count") or 1))
                except Exception:
                    cnt = 1
                if cnt > 1:
                    if last_hole_delta > 0:
                        holes += last_hole_delta * (cnt - 1)
                    elif holes > 0:
                        holes *= cnt

            if op == "sheet_base" and isinstance(p.get("holes"), list):
                hole_delta = len(p["holes"])
            elif op == "hole":
                centers = p.get("centers") or p.get("positions")
                hole_delta = len(centers) if isinstance(centers, list) and centers else 1
            elif op in ("extrude", "sheet_unfold_cut_refold") and (
                p.get("operation") == "cut" or op == "sheet_unfold_cut_refold"
            ):
                hole_delta = len(p.get("circles") or []) + len(p.get("slots") or [])
            elif op == "slot" and p.get("operation", "cut") == "cut":
                hole_delta = 1

            if hole_delta > 0:
                holes += hole_delta
                last_hole_delta = hole_delta
        return bends, holes

    @staticmethod
    def _extract_plan_feature_targets(constructive_plan: Optional[ConstructivePlanReport]) -> Tuple[int, int]:
        """Extrae (pliegues_objetivo, perforaciones_objetivo) desde Etapa 1 evitando sobreconteos multi-pieza."""
        if constructive_plan is None or not constructive_plan.piezas:
            return 0, 0
        plan_bends = max(int(getattr(pz, "cantidad_pliegues", 0) or 0) for pz in constructive_plan.piezas)
        plan_holes = max(int(getattr(pz, "cantidad_perforaciones", 0) or 0) for pz in constructive_plan.piezas)
        return plan_bends, plan_holes

    @classmethod
    def _validate_stage2_response(
        cls,
        resp: VisualCadDesignResponse,
        constructive_plan: Optional[ConstructivePlanReport] = None,
    ) -> Tuple[bool, str]:
        """Rechaza respuestas degeneradas de Etapa 2 (steps vacíos o pérdida grave respecto al Plan Etapa 1)."""
        steps = list(getattr(resp.cad_program, "steps", None) or [])
        if not steps:
            return False, "cad_program.steps vacío en Etapa 2"

        if constructive_plan is not None and not constructive_plan.hay_multiples_piezas:
            bends, holes = cls._count_cad_program_features(resp.cad_program)
            plan_bends, plan_holes = cls._extract_plan_feature_targets(constructive_plan)
            min_bends = max(2, plan_bends - 1) if plan_bends >= 3 else 0
            if min_bends and bends < min_bends:
                return (
                    False,
                    f"Etapa 2 incompleta respecto al Plan Constructivo: pliegues={bends} < mínimo esperado {min_bends} (plan={plan_bends})",
                )
            if plan_holes >= 2 and holes < 1:
                return (
                    False,
                    f"Etapa 2 incompleta respecto al Plan Constructivo: 0 perforaciones detectadas frente a {plan_holes} del plan",
                )
        return True, ""

    @classmethod
    def _is_mutilated_repair(
        cls,
        current_spec: ModelSpec,
        repaired: VisualRepairResponse,
        constructive_plan: Optional[ConstructivePlanReport] = None,
    ) -> Tuple[bool, str]:
        """Rechaza parches vacíos o que mutilan una pieza multi-pliegue o perforada reduciéndola a una 'L'/'U' simple."""
        new_steps = list(getattr(repaired.cad_program, "steps", None) or [])
        if not new_steps:
            return True, "cad_program vacío tras reparación"

        bends_before, holes_before = cls._count_cad_program_features(current_spec.cad_program)
        bends_after, holes_after = cls._count_cad_program_features(repaired.cad_program)

        exp_holes = 0
        if current_spec.verificacion_esperada and current_spec.verificacion_esperada.expected_holes_count:
            exp_holes = int(current_spec.verificacion_esperada.expected_holes_count)
        plan_bends, plan_holes = cls._extract_plan_feature_targets(constructive_plan)
        if constructive_plan is not None and constructive_plan.hay_multiples_piezas:
            plan_bends, plan_holes = 0, 0

        ref_holes = max(holes_before, exp_holes, plan_holes)

        if bends_before >= 3 and bends_after <= max(1, bends_before // 2):
            return (
                True,
                f"Reparación descartada: mutiló pliegues de {bends_before} a {bends_after} (simplificación destructiva)",
            )
        if plan_bends >= 3 and bends_after < max(2, plan_bends - 1):
            return (
                True,
                f"Reparación descartada contra Plan Etapa 1: pliegues={bends_after} < mínimo {max(2, plan_bends - 1)} (plan={plan_bends})",
            )
        if ref_holes >= 2 and holes_after == 0:
            return (
                True,
                f"Reparación descartada: eliminó todas las perforaciones ({ref_holes} -> 0)",
            )
        return False, ""

    def generate_constructive_plan(
        self,
        input_file: Path,
        evidencia: EvidenciaResult,
        user_specs: str = "",
        target_page: Optional[int] = None,
        vec_digest: Optional[Dict[str, Any]] = None,
    ) -> Optional[ConstructivePlanReport]:
        """Etapa 1: genera informe contextual, conteo de piezas y pasos constructivos paramétricos antes del CAD IR."""
        if settings.active_model_choice == "deterministic:local":
            return None

        compact_ev = self._build_compact_visual_evidence(evidencia)
        vec_summary = ""
        if vec_digest:
            vec_summary = (
                "\nGEOMETRIA VECTORIAL / OCR DE APOYO:\n"
                + json.dumps(vec_digest, separators=(",", ":"), ensure_ascii=False)[:8000]
                + "\n"
            )
        page_note = f" (enfocado en página {target_page})" if target_page is not None else ""
        prompt = (
            f"ETAPA 1 — ANÁLISIS CONTEXTUAL Y PLAN CONSTRUCTIVO PARAMÉTRICO{page_note} para '{input_file.name}'.\n"
            f"ESPECIFICACIONES DEL USUARIO: {user_specs or '(ninguna)'}\n"
            f"EVIDENCIA: {json.dumps(compact_ev, separators=(',', ':'), ensure_ascii=False)}\n"
            f"{vec_summary}\n"
            "NO generes JSON de SolidCraft aún. Inspecciona los recortes ampliados de TODAS las vistas del plano y entrega:\n"
            "1. Qué tipo de pieza u objeto físico estás viendo (`tipo_objeto`, `resumen_contextual`).\n"
            "2. Cuántas piezas distintas aparecen en el archivo (`cantidad_piezas_en_archivo`, `hay_multiples_piezas`, y lista detallada en `piezas` si hay más de una).\n"
            "3. **Auditoría cruzada obligatoria de las 4 vistas (Frontal/Alzado, Planta, Lateral e Isométrica):**\n"
            "   - Verifica AMBOS extremos del canal/carcasa: comprueba en el Alzado frontal e Isométrica si cada extremo está abierto o cerrado por una pared trasera/frontal doblada (busca líneas sólidas horizontales cerrando el interior de la U y líneas ocultas de espesor en planta/lateral).\n"
            "   - Verifica el **datum exacto** de cada cota de altura y longitud: confirma si las alturas parten del piso interior o exterior, si las pestañas nacen por encima de la pared (`position: 'outside'`) o a ras (`position: 'inside'`), y reconcilia cualquier diferencia aparente de longitud total entre vistas (ej. longitud interior desde un doblez trasero vs longitud exterior).\n"
            "4. **Estrategia CAD nativa en SolidCraft (`estrategia_cad_recomendada` y `pasos_parametricos`):**\n"
            "   - Para chapa metálica usa únicamente operaciones nativas: `sheet_rules`, `sheet_contour` (perfil base), `sheet_edge_flange` (indicando explícitamente `position` `outside`|`inside`, `height_from`, `flip` y `bend_relief_shape` si cierra extremos/pared trasera), `sheet_unfold_cut_refold` para muescas y taladros en pestañas sin deformar dobleces, y cortes/chaflanes de extremo (`extrude` cut) DESPUÉS de `refold`. Nunca uses `extrude(join)` sólido sobre un cuerpo de chapa porque invalida `flat_pattern`.\n"
            "5. Advertencias sobre vistas auxiliares/desarrollo vs vistas alzadas para no confundir desarrollo plano con alzado."
        )
        sys_p = (
            "Eres ingeniero CAD sénior especializado en lectura de planos mecánicos y chapa metálica. "
            "Responde únicamente JSON válido siguiendo el esquema solicitado."
        )
        try:
            res = run_with_model_fallback(
                "vision",
                lambda provider: provider.analyze_images_structured(
                    images=self._build_media_payload(
                        provider=provider,
                        input_file=input_file,
                        evidencia=evidencia,
                        target_page=target_page,
                    ),
                    prompt=prompt,
                    response_model=ConstructivePlanReport,
                    system_prompt=sys_p,
                ),
                task_type="constructive_plan",
                estimated_tokens=5000,
            )
            if not isinstance(res, ConstructivePlanReport):
                return None
            if res.piezas and res.cantidad_piezas_en_archivo < len(res.piezas):
                res.cantidad_piezas_en_archivo = len(res.piezas)
            if res.cantidad_piezas_en_archivo > 1:
                res.hay_multiples_piezas = True
            cad_out = self.job_dir / "cad"
            cad_out.mkdir(parents=True, exist_ok=True)
            (cad_out / "plan_constructivo.json").write_text(
                res.model_dump_json(indent=2),
                encoding="utf-8",
            )
            return res
        except Exception as exc:
            logger.warning(f"[VisualCadDesigner.generate_constructive_plan] Omitido: {exc}")
            return None

    def _apply_repaired_response(
        self,
        current_spec: ModelSpec,
        repaired: VisualRepairResponse,
    ) -> ModelSpec:
        new_spec = current_spec.model_copy(deep=True)
        new_spec.cad_program = repaired.cad_program
        if repaired.verificacion_esperada is not None:
            new_spec.verificacion_esperada = repaired.verificacion_esperada

        if repaired.parametros:
            for p_item in repaired.parametros:
                pname = (p_item.nombre or "").strip()
                if not pname:
                    continue
                if pname in new_spec.parametros and new_spec.parametros[pname].origen == OrigenDato.USUARIO:
                    continue
                val = p_item.valor
                if isinstance(val, str):
                    try:
                        val = float(val.replace(",", "."))
                    except Exception:
                        pass
                new_spec.parametros[pname] = ParametroNombrado(
                    nombre=pname,
                    valor=val,
                    unidad=p_item.unidad or "mm",
                    origen=self._normalize_origen(p_item.origen),
                    confianza=max(0.0, min(1.0, float(p_item.confianza))),
                    descripcion=p_item.descripcion or "",
                )

        new_spec.operaciones = [
            OperacionParametrica(
                id=s.id or f"step_{idx:02d}_{s.op}",
                tipo=self._op_to_tipo_operacion(s.op),
                comando_mcp=s.op,
                descripcion=s.description or s.op,
                plano_o_cara=str(s.params.get("plane") or s.params.get("cut_plane") or "GLOBAL"),
                parametros=s.params,
            )
            for idx, s in enumerate(repaired.cad_program.steps, 1)
        ]
        self._save_job_outputs(new_spec)
        return new_spec

    @staticmethod
    def _build_compact_visual_evidence(evidencia: EvidenciaResult) -> Dict[str, Any]:
        """Evidencia mínima (~1 KB) sin coordenadas ni rutas de disco para optimizar contexto VLM."""
        vistas_compact = []
        for v in (evidencia.vistas_pdf or [])[:8]:
            vistas_compact.append({
                "id": v.id,
                "tipo": v.tipo_sugerido,
                "pagina": v.pagina,
                "ancho_mm": v.ancho_mm,
                "alto_mm": v.alto_mm,
                "ancho_px": v.ancho_px,
                "alto_px": v.alto_px,
                "trazos": v.total_trazos_solidos,
                "tiene_svg": bool(v.ruta_svg_limpio),
            })

        seen_txt: set[str] = set()
        textos_compact: List[str] = []
        for t in evidencia.textos or []:
            val = (t.texto or "").strip()
            if val and val not in seen_txt:
                seen_txt.add(val)
                textos_compact.append(val)
                if len(textos_compact) >= 60:
                    break

        dim = evidencia.resumen.dimensiones_caja
        return {
            "subtipo_entrada": evidencia.subtipo_entrada,
            "total_paginas": evidencia.total_paginas,
            "escala_detectada": evidencia.escala_detectada,
            "factor_escala_dibujo": evidencia.factor_escala_dibujo,
            "unidades": evidencia.unidades,
            "dimensiones_caja_mm_o_px": [dim.x, dim.y, dim.z],
            "agujeros_estimados_conteo": evidencia.resumen.agujeros_estimados_conteo,
            "vistas": vistas_compact,
            "textos_plano": textos_compact,
            "advertencias": (evidencia.advertencias_extraccion or [])[:4],
        }

    def extract_titleblock_ocr_local(
        self,
        input_file: Path,
        evidencia: EvidenciaResult,
        target_page: Optional[int] = None,
    ) -> str:
        """Extrae texto de cajetín y notas técnicas usando el modelo OCR local (`glm-ocr`) sobre recortes."""
        if not (settings.local_text_assist_enabled or settings.hybrid_local_enabled):
            return ""
        n_native_texts = len([t for t in (evidencia.textos or []) if str(getattr(t, "texto", "") or "").strip()])
        is_image_in = input_file.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff")
        if not is_image_in and n_native_texts >= 8:
            return ""
        ocr_model = local_ollama.pick_ocr_model()
        if not ocr_model:
            return ""

        imgs = self._build_local_png_images(input_file, evidencia, target_page=target_page, max_side=1280, max_crops=0)
        if not imgs:
            return ""
        crops_for_ocr: List[bytes] = []
        try:
            with Image.open(BytesIO(imgs[0])) as im:
                w, h = im.size
                # Zona inferior derecha: donde suelen ubicarse cajetín, material, escala y notas
                tb_crop = im.crop((int(w * 0.42), int(h * 0.55), w, h))
                buf = BytesIO()
                tb_crop.save(buf, format="PNG")
                crops_for_ocr.append(buf.getvalue())
        except Exception:
            pass
        crops_for_ocr.append(imgs[0])

        try:
            text_out = local_ollama.extract_ocr_text(
                images=crops_for_ocr[:2],
                model=ocr_model,
                timeout=60.0,
            )
            cleaned = (text_out or "").strip()
            if cleaned:
                try:
                    (self.job_dir / "ocr_cajetin_local.txt").write_text(cleaned[:4000], encoding="utf-8")
                except Exception:
                    pass
            return cleaned[:2500]
        except Exception as exc:
            logger.warning(f"[VisualCadDesigner.extract_titleblock_ocr_local] Omitido ({ocr_model}): {exc}")
            return ""

    def analyze_vector_context_local(
        self,
        input_file: Path,
        evidencia: EvidenciaResult,
        vec_digest: Optional[Dict[str, Any]],
        ocr_text: str = "",
        user_specs: str = "",
    ) -> Optional[LocalVectorContextResult]:
        """Interpreta en solo texto (GBNF) el contexto semántico del digest vectorial exacto."""
        if not settings.hybrid_local_enabled or not vec_digest:
            return None
        vec_pick = local_ollama.pick_vector_context_model()
        if not vec_pick:
            return None
        cands = [vec_pick]
        for m in local_ollama.rank_installed_models("vector_context"):
            if m not in cands:
                cands.append(m)
        cands = cands[:2]

        digest_str = json.dumps(vec_digest, separators=(",", ":"), ensure_ascii=False)[:7500]
        ocr_clause = f"\nTEXTO OCR CAJETIN/NOTAS:\n{ocr_text[:1200]}\n" if ocr_text else ""
        prompt = (
            f"CONTEXTO VECTORIAL 1:1 MM para '{input_file.name}' (escala={evidencia.escala_detectada or '1:1'}).\n"
            f"Specs usuario: {user_specs or '(ninguna)'}{ocr_clause}\n"
            f"DIGEST VECTORIAL:\n{digest_str}\n\n"
            f"Conecta las vistas ortogonales (`correspondencia_vistas`, `radios_arcos_mm`, `segmentos_principales_mm`, `perforaciones`) "
            f"y resume en JSON breve: familia tecnológica, si es chapa multi-pliegue (`conteo_pliegues_estimado`), "
            f"`bbox_3d_mm` [L, W, H], `espesor_mm`, `material_detectado`, `correspondencia_ejes`, `resumen_tecnico` y `parametros_clave` (máx 10)."
        )
        for cand_m in cands:
            try:
                res = local_ollama.chat_structured(
                    model=cand_m,
                    prompt=prompt,
                    response_model=LocalVectorContextResult,
                    system_prompt="Eres ingeniero CAD experto en lectura vectorial DXF/PDF. Responde únicamente JSON estricto y conciso.",
                    images=None,
                    num_ctx=4096,
                    num_predict=450,
                    timeout=60.0,
                )
                try:
                    (self.job_dir / "vector_context_local.json").write_text(res.model_dump_json(indent=2), encoding="utf-8")
                except Exception:
                    pass
                return res
            except Exception as exc:
                logger.warning(f"[VisualCadDesigner.analyze_vector_context_local] Omitido ({cand_m}): {exc}")
        return None

    def triage_local(
        self,
        input_file: Path,
        evidencia: EvidenciaResult,
        user_specs: str = "",
        target_page: Optional[int] = None,
        ocr_text: str = "",
    ) -> Optional[LocalTriageResult]:
        """Realiza triaje de complejidad y pre-lectura OCR usando Ollama local (0 cuota cloud)."""
        if not settings.hybrid_local_enabled:
            return None
        if not local_ollama.pick_vision_model():
            return None
        fast_pick = local_ollama.pick_fast_vision_model() or local_ollama.pick_vision_model()
        if not fast_pick:
            return None
        cands = [fast_pick]
        for m in local_ollama.rank_installed_models("fast_vision"):
            if m not in cands:
                cands.append(m)
        cands = cands[:2]

        imgs = self._build_local_png_images(input_file, evidencia, target_page=target_page, max_side=1024, max_crops=0)
        if not imgs:
            return None

        page_clause = f" Enfócate en la página {target_page}." if target_page is not None else ""
        ocr_clause = f"\nPre-lectura OCR local:\n{ocr_text[:900]}\n" if ocr_text else ""
        prompt = (
            f"TRIAJE RÁPIDO DE PLANO CAD para '{input_file.name}'.{page_clause}\n"
            f"Subtipo: {evidencia.subtipo_entrada} | Escala detectada: {evidencia.escala_detectada or 'ninguna'}\n"
            f"Specs usuario: {user_specs or '(ninguna)'}{ocr_clause}\n\n"
            f"Evalúa en JSON conciso (máx 15 elementos en cotas_ocr, sin repetir valores):\n"
            f"1. Si ves chapa doblada, radios de plegado, pestañas, dobladillos, desarrollo plano o espesor de lámina (0.5..6 mm), pon `familia_estimada='chapa_metalica'`, cuenta TODOS los pliegues en `conteo_pliegues_estimado` (canal U=2, con alas=4, con dobladillos=6), y si >=2 pliegues pon `es_chapa_multiplegado=true` y `complejidad='compleja'`.\n"
            f"2. `complejidad`: 'simple' SOLO si es bloque/placa/eje/perfil L o U simple (<=1 pliegue o chapa abierta uniforme sin pestañas parciales ni ranuras en pliegue).\n"
            f"3. `confianza_local` (0.0 a 1.0) sobre si un modelo local puede generar su 3D completo.\n"
            f"4. Extrae `material_detectado`, `espesor_mm_detectado`, `escala_detectada`, lista breve `cotas_ocr` y `notas_tecnicas`."
        )
        for local_vlm in cands:
            try:
                ctx_fast = 8192 if local_vlm.lower().startswith("qwen3.5") else 4096
                res = local_ollama.chat_structured(
                    model=local_vlm,
                    prompt=prompt,
                    response_model=LocalTriageResult,
                    system_prompt="Eres un asistente OCR y clasificador CAD técnico. Responde únicamente JSON válido y conciso.",
                    images=imgs,
                    num_ctx=ctx_fast,
                    num_predict=700,
                    timeout=90.0,
                )
                try:
                    (self.job_dir / "triage_local.json").write_text(res.model_dump_json(indent=2), encoding="utf-8")
                except Exception:
                    pass
                return res
            except Exception as exc:
                logger.warning(f"[VisualCadDesigner.triage_local] Omitido ({local_vlm}): {exc}")
        return None

    def index_pdf_pages_local(self, evidencia: EvidenciaResult) -> Optional[LocalPdfPageIndex]:
        """Clasifica las páginas de un PDF multi-página en Ollama local para evitar gastos innecesarios en la nube."""
        if not (settings.local_text_assist_enabled or settings.hybrid_local_enabled):
            return None
        local_vlm = local_ollama.pick_fast_vision_model() or local_ollama.pick_vision_model()
        pages = list(evidencia.paginas_renderizadas or [])
        if not local_vlm or len(pages) < 2:
            return None

        imgs: List[bytes] = []
        valid_pages: List[int] = []
        for idx, p_str in enumerate(pages[:6], 1):
            pp = Path(p_str)
            if pp.exists():
                imgs.append(self._resize_png_bytes(pp.read_bytes(), 896))
                valid_pages.append(idx)
        if len(imgs) < 2:
            return None

        prompt = (
            f"CLASIFICADOR DE PÁGINAS DE PDF ({len(valid_pages)} páginas adjuntas en orden: {valid_pages}).\n"
            f"Determina si todas muestran vistas de la MISMA pieza (`modo_documento='pieza_unica'`) "
            f"o si el documento contiene piezas distintas por página (`modo_documento='multi_pieza_por_pagina'`).\n"
            f"Para cada página clasifica `categoria` en: "
            f"'caratula_o_bom' (portada/texto/tabla sin plano acotado), "
            f"'pieza_simple' (placa/bloque/perfil L o U de <=1 pliegue), "
            f"'pieza_compleja' (2+ pliegues, corte/ensamble o plano denso), o "
            f"'misma_pieza_otra_vista'."
        )
        try:
            ctx_idx = 8192 if local_vlm.lower().startswith("qwen3.5") else 4096
            idx_res = local_ollama.chat_structured(
                model=local_vlm,
                prompt=prompt,
                response_model=LocalPdfPageIndex,
                system_prompt="Clasifica páginas de planos CAD en JSON estricto y breve.",
                images=imgs,
                num_ctx=ctx_idx,
                num_predict=350,
                timeout=90.0,
            )
            try:
                (self.job_dir / "local_pdf_index.json").write_text(idx_res.model_dump_json(indent=2), encoding="utf-8")
            except Exception:
                pass
            return idx_res
        except Exception as exc:
            logger.warning(f"[VisualCadDesigner.index_pdf_pages_local] Omitido ({local_vlm}): {exc}")
            return None

    def run(
        self,
        input_file: Path,
        evidencia: EvidenciaResult,
        user_specs: str = "",
        job_id: str = "",
        target_page: Optional[int] = None,
        pre_hint_complexity: Optional[str] = None,
    ) -> Tuple[Optional[PercepcionResult], ModelSpec, Optional[VisualCadDesignResponse]]:
        """
        Ejecuta interpretación y diseño CAD en modo híbrido:
        - Si Ollama local está activo (`hybrid_local_enabled`), realiza triaje/OCR local y resuelve
          piezas simples localmente (verificadas por SolidCraft CLI) con 0 gasto de cuota cloud.
        - Si la pieza es compleja o falla el precheck local, realiza 1 llamada multimodal en la nube
          enriquecida con el borrador OCR local.
        - Si no hay IA disponible, nunca cae a plantillas: devuelve origen_interpretacion='error_sin_ia'.
        """
        jid = job_id or evidencia.job_id
        compact_ev = self._build_compact_visual_evidence(evidencia)

        vec_digest: Optional[Dict[str, Any]] = None
        vec_digest_block = ""
        suffix_low = input_file.suffix.lower()
        n_vec_total = len(evidencia.lineas or []) + len(evidencia.polilineas or []) + len(evidencia.arcos or [])
        if suffix_low == ".pdf" and (
            n_vec_total >= 3 or any(len(p.puntos or []) >= 3 for p in (evidencia.polilineas or []))
        ):
            try:
                from ..exporters.vector_dxf_builder import extract_vector_views_digest

                vec_digest = extract_vector_views_digest(
                    pdf_path=input_file,
                    evidencia=evidencia,
                    output_dir=self.job_dir / "cad",
                    job_id=jid,
                )
                if vec_digest:
                    cad_out = self.job_dir / "cad"
                    cad_out.mkdir(parents=True, exist_ok=True)
                    (cad_out / "vector_views_digest.json").write_text(
                        json.dumps(vec_digest, separators=(",", ":"), ensure_ascii=False),
                        encoding="utf-8",
                    )
                    vec_digest_block = (
                        "\nGEOMETRIA_VECTORIAL_1_A_1_MM (coordenadas exactas en mm normalizadas por vista desde el PDF; "
                        "úsalas directamente para cotas, pliegues y perforaciones):\n"
                        + json.dumps(vec_digest, separators=(",", ":"), ensure_ascii=False)
                        + "\n"
                    )
            except Exception as vexc:
                logger.debug(f"[VisualCadDesigner] Digest vectorial omitido: {vexc}")
        elif suffix_low in (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"):
            try:
                from ..exporters.image_vectorizer import vectorize_image_to_dxf

                _, vec_digest = vectorize_image_to_dxf(
                    image_path=input_file,
                    output_dir=self.job_dir / "cad",
                    job_id=jid,
                )
                if vec_digest:
                    cad_out = self.job_dir / "cad"
                    cad_out.mkdir(parents=True, exist_ok=True)
                    (cad_out / "vector_views_digest.json").write_text(
                        json.dumps(vec_digest, separators=(",", ":"), ensure_ascii=False),
                        encoding="utf-8",
                    )
                    vec_digest_block = (
                        "\nGEOMETRIA_VECTORIZADA_DESDE_IMAGEN (contornos, segmentos y perforaciones detectadas por OpenCV "
                        "para apoyar la lectura geométrica y generar DXF):\n"
                        + json.dumps(vec_digest, separators=(",", ":"), ensure_ascii=False)[:8000]
                        + "\n"
                    )
            except Exception as vexc:
                logger.debug(f"[VisualCadDesigner] Vectorización de imagen omitida: {vexc}")
        elif suffix_low in (".dxf", ".dwg"):
            try:
                topo = evidencia.reconstruccion_topologica
                vec_digest = {
                    "tipo_archivo": evidencia.tipo_archivo,
                    "dimensiones_caja_mm": evidencia.resumen.dimensiones_caja.model_dump(),
                    "espesores_aristas_mm": list(evidencia.resumen.espesores_detectados_aristas or []),
                    "es_isometrica": bool(evidencia.deteccion_isometrica.es_isometrica),
                    "ejes_detectados_deg": list(evidencia.deteccion_isometrica.ejes_detectados or []),
                    "reconstruccion_topologica": topo.model_dump() if (topo and topo.detectada) else None,
                    "circulos_y_agujeros": [
                        {
                            "centro": p.centro_estimado.model_dump() if p.centro_estimado else None,
                            "diametro_mm": p.diametro_equivalente,
                        }
                        for p in (evidencia.polilineas or [])
                        if p.es_aproximacion_circulo
                    ][:30],
                    "cotas_dxf": [
                        {
                            "valor": c.valor,
                            "texto": c.texto,
                            "capa": c.capa,
                        }
                        for c in (evidencia.cotas_dxf or [])
                    ][:40],
                    "polilineas_contorno": [
                        {
                            "cerrada": bool(p.cerrada),
                            "longitud_total": p.longitud_total,
                            "capa": p.capa,
                            "puntos": [[round(pt.x, 3), round(pt.y, 3)] for pt in (p.puntos or [])[:24]],
                        }
                        for p in (evidencia.polilineas or [])
                        if not p.es_aproximacion_circulo and (p.puntos or [])
                    ][:20],
                    "lineas_muestra": [
                        {
                            "p0": [round(l.inicio.x, 3), round(l.inicio.y, 3)],
                            "p1": [round(l.fin.x, 3), round(l.fin.y, 3)],
                            "len": round(l.longitud, 3),
                            "ang": round(l.angulo_grados, 2),
                        }
                        for l in (evidencia.lineas or [])[:80]
                    ],
                }
                cad_out = self.job_dir / "cad"
                cad_out.mkdir(parents=True, exist_ok=True)
                (cad_out / "vector_views_digest.json").write_text(
                    json.dumps(vec_digest, separators=(",", ":"), ensure_ascii=False),
                    encoding="utf-8",
                )
                vec_digest_block = (
                    "\nGEOMETRIA_VECTORIAL_DXF_1_A_1 (geometría exacta medida del DXF/DWG en mm; "
                    "úsalas directamente para construir parámetros y cad_program completo):\n"
                    + json.dumps(vec_digest, separators=(",", ":"), ensure_ascii=False)[:9000]
                    + "\n"
                )
            except Exception as vexc:
                logger.debug(f"[VisualCadDesigner] Digest DXF omitido: {vexc}")

        page_clause = (
            f"\nENFOQUE DE PÁGINA: Diseña únicamente la pieza mostrada en la PÁGINA {target_page} del PDF.\n"
            if target_page is not None
            else ""
        )
        multi_page_hint = ""
        if evidencia.total_paginas > 1 and target_page is None:
            multi_page_hint = (
                f"\nDOCUMENTO MULTI-PÁGINA ({evidencia.total_paginas} páginas): "
                f"Evalúa si todas las páginas describen la MISMA pieza (`modo_documento='pieza_unica'`) "
                f"o si cada página muestra una pieza distinta (`modo_documento='multi_pieza_por_pagina'`, "
                f"llenando `paginas_piezas` con {{pagina, nombre_pieza}}).\n"
            )

        base_prompt = (
            f"Trabajo: '{jid}' | Archivo: '{input_file.name}' | Subtipo entrada: '{evidencia.subtipo_entrada}'\n"
            f"Escala detectada: {evidencia.escala_detectada or 'no detectada'} (factor={evidencia.factor_escala_dibujo or 1.0})\n"
            f"{page_clause}{multi_page_hint}\n"
            f"ESPECIFICACIONES DIRECTAS DEL USUARIO (máxima prioridad):\n{user_specs or '(ninguna)'}\n\n"
            f"EVIDENCIA RESUMIDA DEL ARCHIVO:\n{json.dumps(compact_ev, separators=(',', ':'), ensure_ascii=False)}\n"
            f"{vec_digest_block}\n"
            f"{_IR_MANUAL_COMPACT}\n\n"
            f"INSTRUCCIONES:\n"
            f"1. Inspecciona cuidadosamente los recortes ampliados de TODAS las vistas (Alzado/Frontal, Planta, Lateral e Isométrica), sin quedarte solo con la vista general.\n"
            f"2. Verifica ambos extremos de la pieza (paredes traseras/tapas dobladas cerrando canales en U, chaflanes de extremo, si las alturas parten del piso interior o exterior, y si las pestañas van por encima (`position: 'outside'`) o a ras (`position: 'inside'`) de la pared).\n"
            f"3. Define los `parametros` editables reales con las cotas exactas en mm (si hay escala 1:N, usa las cotas reales de la pieza).\n"
            f"4. Construye `cad_program.steps` completo en SolidCraft nativo (chapa: `sheet_rules` + `sheet_contour` + `sheet_edge_flange` para paredes traseras/pestañas + `sheet_unfold_cut_refold` para muescas/taladros + `extrude(cut)` final tras refold; nunca `extrude(join)` sobre chapa).\n"
            f"5. Rellena `verificacion_esperada` con `bbox_mm` [dx, dy, dz] exacto de la pieza terminada, `is_sheet_metal`, `expected_holes_count`, `expected_bends_count` y `critical_checks`."
        )

        # Capa Local (Ollama): OCR rápido de cajetín/notas (activo por defecto si `local_text_assist_enabled`);
        # la generación 3D local solo corre si `hybrid_local_enabled` Y `local_3d_cad_enabled` están activos explícitamente.
        local_ocr_text = ""
        local_vec_ctx: Optional[LocalVectorContextResult] = None
        local_triage: Optional[LocalTriageResult] = None
        if settings.active_model_choice != "deterministic:local" and (
            settings.local_text_assist_enabled or settings.hybrid_local_enabled
        ):
            local_ocr_text = self.extract_titleblock_ocr_local(
                input_file=input_file,
                evidencia=evidencia,
                target_page=target_page,
            )

        if settings.hybrid_local_enabled and settings.active_model_choice != "deterministic:local":
            if vec_digest and suffix_low in (".pdf", ".dxf", ".dwg"):
                local_vec_ctx = self.analyze_vector_context_local(
                    input_file=input_file,
                    evidencia=evidencia,
                    vec_digest=vec_digest,
                    ocr_text=local_ocr_text,
                    user_specs=user_specs,
                )
            if settings.local_3d_cad_enabled and not settings.active_model_choice.startswith("ollama:"):
                local_vlm = local_ollama.pick_vision_model()
                if local_vlm:
                    local_triage = self.triage_local(
                        input_file=input_file,
                        evidencia=evidencia,
                        user_specs=user_specs,
                        target_page=target_page,
                        ocr_text=local_ocr_text,
                    )
                    allow_local_solve = (
                        pre_hint_complexity != "pieza_compleja"
                        and (
                            pre_hint_complexity == "pieza_simple"
                            or (
                                local_triage is not None
                                and local_triage.complejidad == "simple"
                                and float(local_triage.confianza_local) >= 0.78
                                and not local_triage.es_chapa_multiplegado
                                and not local_triage.es_conjunto_o_estructura
                                and int(local_triage.conteo_pliegues_estimado) <= 1
                            )
                        )
                    )
                    if allow_local_solve:
                        try:
                            local_imgs = self._build_local_png_images(
                                input_file=input_file,
                                evidencia=evidencia,
                                target_page=target_page,
                                max_side=1280,
                                max_crops=0,
                            )
                            local_prompt = base_prompt
                            if local_ocr_text:
                                local_prompt += f"\n\nOCR CAJETIN LOCAL:\n{local_ocr_text[:1200]}"
                            if local_vec_ctx is not None:
                                local_prompt += f"\n\nCONTEXTO VECTORIAL LOCAL:\n{self._vec_ctx_prompt_json(local_vec_ctx, local_ocr_text, max_chars=4000)}"
                            if local_triage is not None:
                                local_prompt += (
                                    "\n\nPRE-LECTURA OCR:\n"
                                    + json.dumps(local_triage.model_dump(), ensure_ascii=False)
                                )
                            local_resp = local_ollama.chat_structured(
                                model=local_vlm,
                                prompt=local_prompt,
                                response_model=VisualCadDesignResponse,
                                system_prompt=_LOCAL_SYSTEM_PROMPT_COMPACT,
                                images=local_imgs,
                                num_ctx=max(12288, settings.ollama_num_ctx),
                                num_predict=4096,
                                timeout=240.0,
                            )
                            l_perc, l_spec = self._response_to_models(
                                resp=local_resp,
                                job_id=jid,
                                input_file=input_file,
                                evidencia=evidencia,
                                user_specs=user_specs,
                            )
                            l_spec.origen_interpretacion = "ia_local_ollama"
                            ok_pre, reason_pre = self._precheck_local_cad_program(self.job_dir, l_spec, evidencia)
                            if ok_pre:
                                logger.info(
                                    f"[VisualCadDesigner] Pieza simple resuelta 100% en Ollama local ({local_vlm}) "
                                    f"sin gastar cuota cloud (job={jid})."
                                )
                                self._save_job_outputs(l_spec, l_perc)
                                return l_perc, l_spec, local_resp
                            logger.info(
                                f"[VisualCadDesigner] Solución local no superó precheck ({reason_pre}); escalando a IA cloud."
                            )
                        except Exception as local_exc:
                            logger.warning(f"[VisualCadDesigner] Intento local ({local_vlm}) falló: {local_exc}")

        cloud_prompt = base_prompt
        if local_ocr_text:
            cloud_prompt += (
                "\n\nOCR TÉCNICO LOCAL (cajetín/notas extraídas con glm-ocr; verificar contra imagen):\n"
                + local_ocr_text[:1400]
            )
        if local_vec_ctx is not None:
            cloud_prompt += (
                "\n\nCONTEXTO SEMÁNTICO VECTORIAL LOCAL (modelo local pequeño, baja confianza; verificar contra la imagen):\n"
                + self._vec_ctx_prompt_json(local_vec_ctx, local_ocr_text, max_chars=2000)
            )
        if local_triage is not None:
            ocr_summary = {
                "complejidad": local_triage.complejidad,
                "familia_estimada": local_triage.familia_estimada,
                "pliegues_est": local_triage.conteo_pliegues_estimado,
                "material": local_triage.material_detectado,
                "espesor_mm": local_triage.espesor_mm_detectado,
                "escala": local_triage.escala_detectada,
                "cotas_ocr": local_triage.cotas_ocr[:35],
                "notas": local_triage.notas_tecnicas[:15],
            }
            cloud_prompt += (
                "\n\nPRE-LECTURA OCR LOCAL (útil como apoyo; verificar siempre contra la imagen/PDF original):\n"
                + json.dumps(ocr_summary, ensure_ascii=False)
            )

        constructive_plan: Optional[ConstructivePlanReport] = None
        if (
            local_triage is None
            and not settings.active_model_choice.startswith("ollama:")
            and settings.active_model_choice != "deterministic:local"
            and suffix_low in (".pdf", ".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff", ".dxf", ".dwg")
        ):
            constructive_plan = self.generate_constructive_plan(
                input_file=input_file,
                evidencia=evidencia,
                user_specs=user_specs,
                target_page=target_page,
                vec_digest=vec_digest,
            )
            if constructive_plan is not None:
                cloud_prompt += (
                    "\n\nPLAN CONSTRUCTIVO PARAMÉTRICO (Etapa 1 — respeta íntegramente estos pliegues, cotas y perforaciones al emitir cad_program):\n"
                    + constructive_plan.model_dump_json()[:6000]
                )

        try:
            sys_prompt_use = (
                _LOCAL_SYSTEM_PROMPT_COMPACT
                if settings.active_model_choice.startswith("ollama:")
                else self.system_prompt
            )

            def _call_and_validate_stage2(provider: Any) -> VisualCadDesignResponse:
                cand = provider.analyze_images_structured(
                    images=self._build_media_payload(
                        provider=provider,
                        input_file=input_file,
                        evidencia=evidencia,
                        target_page=target_page,
                    ),
                    prompt=cloud_prompt,
                    response_model=VisualCadDesignResponse,
                    system_prompt=sys_prompt_use,
                )
                ok_s2, err_s2 = self._validate_stage2_response(cand, constructive_plan)
                if not ok_s2:
                    raise ValueError(f"Respuesta Etapa 2 incompleta: {err_s2}")
                return cand

            raw_resp = run_with_model_fallback(
                "vision",
                _call_and_validate_stage2,
                task_type="complex_3d",
                estimated_tokens=11000,
            )
            percepcion, spec = self._response_to_models(
                resp=raw_resp,
                job_id=jid,
                input_file=input_file,
                evidencia=evidencia,
                user_specs=user_specs,
            )
            self._save_job_outputs(spec, percepcion, constructive_plan=constructive_plan)
            return percepcion, spec, raw_resp

        except Exception as exc:
            # Respaldo local: si TODAS las IAs cloud fallaron, intenta la Etapa 2 con el VLM de Ollama
            local_fb = self._try_local_stage2_fallback(
                input_file=input_file,
                evidencia=evidencia,
                target_page=target_page,
                prompt=cloud_prompt,
                constructive_plan=constructive_plan,
                job_id=jid,
                user_specs=user_specs,
                cloud_error=exc,
            )
            if local_fb is not None:
                return local_fb

            err_msg = (
                f"No fue posible interpretar visualmente '{input_file.name}' con las IAs conectadas "
                f"(motivo: {exc}). Se requiere al menos un modelo de visión activo; "
                f"no se aplicó ninguna plantilla fija preestablecida."
            )
            logger.warning(f"[VisualCadDesigner] {err_msg}")
            fam_err, espesor_err = self._best_known_family_and_thickness(constructive_plan, local_vec_ctx)
            spec = ModelSpec(
                job_id=jid,
                nombre_pieza=input_file.stem,
                unidades="mm",
                estrategia=EstrategiaConstruccion(
                    que_estoy_viendo=err_msg,
                    familia_pieza=fam_err,
                    subtipo_pieza="sin_interpretacion_ia",
                    enfoque_modelado="error_sin_ia",
                ),
                material=EspecificacionMaterial(tipo=fam_err, nombre="Sin definir", espesor=espesor_err),
                parametros={},
                operaciones=[],
                resumen_para_usuario=err_msg,
                aprobado_por_usuario=False,
                origen_interpretacion="error_sin_ia",
                error_interpretacion=err_msg,
            )
            (self.job_dir / "model_spec.json").write_text(spec.model_dump_json(indent=2), encoding="utf-8")
            (self.job_dir / "resumen_interpretacion.md").write_text(
                f"# Interpretación Pendiente de IA de Visión\n\n> [!WARNING]\n> {err_msg}\n",
                encoding="utf-8",
            )
            return None, spec, None

    def _best_known_family_and_thickness(
        self,
        constructive_plan: Optional[ConstructivePlanReport],
        local_vec_ctx: Optional[LocalVectorContextResult],
    ) -> Tuple[str, float]:
        """Familia/espesor más fiables disponibles (Plan Etapa 1 > contexto vectorial local) para el spec de error."""
        fam = ""
        esp: Optional[float] = None
        if constructive_plan is not None:
            if constructive_plan.piezas:
                fam = constructive_plan.piezas[0].familia_pieza or ""
                esp = constructive_plan.piezas[0].espesor_mm
            if not fam or fam == "solido_mecanizado":
                fam = constructive_plan.tipo_objeto or fam
        if (not fam or self._normalize_family(fam) == "solido_mecanizado") and local_vec_ctx is not None:
            fam = local_vec_ctx.familia_estimada
        if esp is None and local_vec_ctx is not None:
            esp = local_vec_ctx.espesor_mm
        try:
            esp_f = float(esp) if esp is not None else 0.0
        except (TypeError, ValueError):
            esp_f = 0.0
        return self._normalize_family(fam), max(0.0, esp_f)

    @staticmethod
    def _vec_ctx_prompt_json(
        ctx: Optional[LocalVectorContextResult],
        ocr_text: str = "",
        max_chars: int = 2000,
    ) -> str:
        """Serializa el contexto vectorial local saneando contradicciones típicas del modelo local pequeño.

        - Unidades: si una cota dice 'cm' pero coincide con `bbox_3d_mm`, se corrige a 'mm'.
        - Pliegues: si es chapa con `conteo_pliegues_estimado=0` pero el OCR/plano trae ángulos de plegado
          (p. ej. 90°/135°), se omiten los campos de pliegues y las frases 'sin desarrollo/sin pliegues'.
        """
        if ctx is None:
            return ""
        import re

        data = ctx.model_dump()
        avisos: List[str] = []
        bbox = [float(x) for x in (data.get("bbox_3d_mm") or []) if isinstance(x, (int, float)) and x > 0]

        fixed_params: List[str] = []
        for p in data.get("parametros_clave") or []:
            s = str(p)
            if re.search(r"\bcm\b", s, flags=re.IGNORECASE) and bbox:
                nums = [float(n.replace(",", ".")) for n in re.findall(r"\d+(?:[.,]\d+)?", s)]
                if nums and any(any(abs(n - b) <= max(1.0, 0.05 * b) for b in bbox) for n in nums):
                    s = re.sub(r"\bcm\b", "mm", s, flags=re.IGNORECASE)
                    avisos.append("Unidad 'cm' corregida a 'mm' (coincide con bbox_3d_mm).")
            fixed_params.append(s)
        data["parametros_clave"] = fixed_params

        texto_ref = " ".join([ocr_text or "", data.get("resumen_tecnico") or ""] + fixed_params)
        angulos = []
        for a in re.findall(r"(\d{2,3}(?:[.,]\d+)?)\s*(?:°|º|deg\b)", texto_ref):
            try:
                v = float(a.replace(",", "."))
            except ValueError:
                continue
            if 15.0 <= v <= 175.0:
                angulos.append(v)
        if (
            data.get("familia_estimada") == "chapa_metalica"
            and int(data.get("conteo_pliegues_estimado") or 0) == 0
            and angulos
        ):
            data.pop("conteo_pliegues_estimado", None)
            data.pop("es_chapa_multiplegado", None)
            data["parametros_clave"] = [
                s for s in data["parametros_clave"]
                if not re.search(r"sin\s+(desarrollo|pliegue)", s, flags=re.IGNORECASE)
            ]
            avisos.append(
                f"conteo_pliegues_estimado=0 contradice ángulos de plegado detectados "
                f"({', '.join(f'{x:g}°' for x in sorted(set(angulos)))}); se omitió. Determina los pliegues desde la imagen."
            )

        data["confianza"] = "baja_verificar_contra_imagen"
        if avisos:
            data["avisos_saneo"] = sorted(set(avisos), key=avisos.index)
        return json.dumps(data, ensure_ascii=False, separators=(",", ":"))[:max_chars]

    def _try_local_stage2_fallback(
        self,
        input_file: Path,
        evidencia: EvidenciaResult,
        target_page: Optional[int],
        prompt: str,
        constructive_plan: Optional[ConstructivePlanReport],
        job_id: str,
        user_specs: str,
        cloud_error: Exception,
    ) -> Optional[Tuple[Any, ModelSpec, VisualCadDesignResponse]]:
        """Etapa 2 con el VLM local de Ollama como último recurso cuando todas las IAs cloud fallaron."""
        if not settings.local_stage2_fallback_enabled or settings.active_model_choice == "deterministic:local":
            return None
        try:
            if not local_ollama.is_running():
                return None
            local_vlm = local_ollama.pick_vision_model()
            if not local_vlm:
                return None
            logger.info(
                f"[VisualCadDesigner] IAs cloud fallaron en Etapa 2; intentando respaldo local con Ollama ({local_vlm})."
            )
            local_imgs = self._build_local_png_images(
                input_file=input_file,
                evidencia=evidencia,
                target_page=target_page,
                max_side=1280,
                max_crops=0,
            )
            local_resp = local_ollama.chat_structured(
                model=local_vlm,
                prompt=prompt,
                response_model=VisualCadDesignResponse,
                system_prompt=_LOCAL_SYSTEM_PROMPT_COMPACT,
                images=local_imgs,
                num_ctx=max(12288, settings.ollama_num_ctx),
                num_predict=4096,
                timeout=240.0,
            )
            ok_s2, err_s2 = self._validate_stage2_response(local_resp, constructive_plan)
            if not ok_s2:
                logger.warning(f"[VisualCadDesigner] Respaldo local ({local_vlm}) descartado: {err_s2}")
                return None
            l_perc, l_spec = self._response_to_models(
                resp=local_resp,
                job_id=job_id,
                input_file=input_file,
                evidencia=evidencia,
                user_specs=user_specs,
            )
            l_spec.origen_interpretacion = "ia_local_ollama_respaldo"
            ok_pre, reason_pre = self._precheck_local_cad_program(self.job_dir, l_spec, evidencia)
            aviso = (
                f"⚠️ Interpretación generada por la IA local ({local_vlm}) como respaldo porque las IAs cloud "
                f"no respondieron ({str(cloud_error)[:160]}). Revísala con cuidado antes de aprobar."
            )
            if not ok_pre:
                aviso += f" Precheck SolidCraft no superado: {reason_pre}."
            l_spec.resumen_para_usuario = f"{aviso}\n\n{l_spec.resumen_para_usuario or ''}".strip()
            self._save_job_outputs(l_spec, l_perc, constructive_plan=constructive_plan)
            logger.info(
                f"[VisualCadDesigner] Etapa 2 resuelta con respaldo local ({local_vlm}); precheck={'ok' if ok_pre else reason_pre}."
            )
            return l_perc, l_spec, local_resp
        except Exception as local_exc:
            logger.warning(f"[VisualCadDesigner] Respaldo local de Etapa 2 falló: {local_exc}")
            return None

    @staticmethod
    def _build_local_repair_hints(feedback_text: str) -> str:
        low = (feedback_text or "").lower()
        hints: List[str] = []
        if "reaches a corner" in low or "bend zone" in low:
            hints.append(
                "- ERROR DE ZONA DE PLIEGUE EN ESQUINA (`bend zone reaches a corner`): la línea de `sheet_fold` corta una esquina del contorno plano sin holgura suficiente. "
                "SOLUCIÓN RECOMENDADA: reemplaza el esquema `desarrollo plano + sheet_fold múltiples` por una placa central `sheet_base` + pestañas perimetrales `sheet_edge_flange` (con `edge_selector`), "
                "o desplaza/muesca las esquinas del contorno dejando al menos `T + R_BEND` de holgura entre pliegues perpendiculares."
            )
        if "must lie on a flat face" in low:
            hints.append(
                "- ERROR DE CARA NO PLANA EN `sheet_fold` (`must lie on a flat face`): tras plegar una pared a 90°, la cara se rotó fuera de `Z=0` y un `sheet_fold` posterior en coordenadas planas ya no toca ninguna cara plana. "
                "SOLUCIÓN: usa `sheet_edge_flange` con `" + '"then"' + "` para dobleces encadenados sobre la misma pared, o aplica `sheet_fold` de pestañas exteriores ANTES de plegar la pared principal (sobre `Z=0`) si están coplanares."
            )
        if "no se encontraron aristas" in low or "selector de arista" in low:
            hints.append(
                "- ERROR EN SELECTOR DE ARISTA: una arista en X constante (ej. at_x='min'|'max') corre paralela a `axis: 'Y'`; "
                "una arista en Y constante (ej. at_y='min'|'max') corre paralela a `axis: 'X'`. "
                "Consulta `SNAPSHOT B-REP ACTUAL` y usa `EdgeSelector` semántico (`axis`, `at_x`, `at_y`, `at_z`) coherente."
            )
        if "ambiguous edge contact" in low or "sew" in low:
            hints.append(
                "- ERROR DE COSTURA EN ESQUINA (`sew: ambiguous edge contact`): dos `sheet_edge_flange` perpendiculares colisionan en esquina o la pestaña comparte vértice sin alivio. "
                "SOLUCIÓN: usa `position: 'outside'`, aplica `sheet_tab` (SolidCraft 0.49.1) para añadir lengüetas coplanares separadas antes de doblarlas o separa flancos opuestos con altura/segmentos o recorte previo."
            )
        if "segments" in low and "edge" in low:
            hints.append(
                "- ERROR EN `segments` DE `sheet_edge_flange`: `segments` debe cubrir toda la arista `0..1` con `height >= T + R_BEND`. Si hay tramos con altura 0, pestañas parciales o muescas, usa `sheet_tab` (0.49.1) en la cara plana + pliegue o recorta la base antes / con `extrude(cut)` tras el pliegue."
            )
        if "no bodies" in low or "nothing to export" in low or "desconocida 'then'" in low:
            hints.append(
                "- SIN CUERPO BASE / `op` INVÁLIDO: `cad_program.steps` DEBE conservar `sheet_rules` y `sheet_base` (o `sheet_contour`) al principio para crear el sólido antes de aplicar `sheet_edge_flange` o `hole`. "
                "`then` NO es un `op` independiente; es un campo opcional dentro de `params` de `sheet_edge_flange`."
            )
        return "\n".join(hints)

    def _build_brep_repair_prompt(
        self,
        current_spec: ModelSpec,
        feedback_text: str,
        attempt_history: Optional[List[str]] = None,
    ) -> str:
        """Construye un prompt compacto unificado de reparación B-Rep para Ollama local o Coder Cloud 550B."""
        user_locked = {
            k: p.valor
            for k, p in current_spec.parametros.items()
            if p.origen == OrigenDato.USUARIO
        }
        fam_val = getattr(current_spec.estrategia.familia_pieza, "value", current_spec.estrategia.familia_pieza)
        compact_spec = {
            "job_id": current_spec.job_id,
            "nombre_pieza": current_spec.nombre_pieza,
            "familia_pieza": str(fam_val),
            "parametros": {
                k: {"valor": p.valor, "unidad": p.unidad, "bloqueado": p.origen == OrigenDato.USUARIO}
                for k, p in current_spec.parametros.items()
            },
            "cad_program": current_spec.cad_program.model_dump() if current_spec.cad_program else {"steps": []},
            "verificacion_esperada": current_spec.verificacion_esperada.model_dump() if current_spec.verificacion_esperada else {},
        }
        repair_hints = self._build_local_repair_hints(feedback_text)
        hist_block = (
            "HISTORIAL DE INTENTOS PREVIOS FALLIDOS (NO REPETIR MISMOS ERRORES NI MISMAS LÍNEAS):\n"
            + "\n".join(attempt_history[-6:])
            + "\n\n"
            if attempt_history
            else ""
        )
        vec_block = ""
        vec_anchors_block = ""
        vec_path = self.job_dir / "cad" / "vector_views_digest.json"
        if vec_path.exists():
            try:
                raw_vec = vec_path.read_text(encoding="utf-8")
                vec_block = f"GEOMETRIA VECTORIAL 1:1 MM DE REFERENCIA:\n{raw_vec[:10000]}\n\n"
                vdata = json.loads(raw_vec)
                hole_anchors = []
                for vitem in (vdata.get("vistas_mm") or []):
                    if vitem.get("perforaciones"):
                        hole_anchors.append({
                            "vista": vitem.get("id"),
                            "tipo": vitem.get("tipo"),
                            "perforaciones": vitem.get("perforaciones"),
                        })
                corr = vdata.get("correspondencia_vistas") or {}
                if hole_anchors or corr.get("bbox_3d_estimado_mm"):
                    vec_anchors_block = (
                        "ANCLAJES EXACTOS DE VISTAS VECTORIALES (NO invertir orejas por muescas ni mover centros fuera del metal):\n"
                        + json.dumps(
                            {
                                "bbox_3d_estimado_mm": corr.get("bbox_3d_estimado_mm"),
                                "perforaciones_por_vista": hole_anchors,
                            },
                            ensure_ascii=False,
                        )
                        + "\n\n"
                    )
            except Exception:
                pass
        plan_block = ""
        c_plan = self._load_constructive_plan()
        if c_plan is not None:
            plan_block = f"PLAN CONSTRUCTIVO PARAMÉTRICO (ETAPA 1):\n{c_plan.model_dump_json()[:6000]}\n\n"
        return (
            f"REPARACIÓN SINTAXIS/B-REP CAD IR para '{current_spec.job_id}' ({current_spec.nombre_pieza}).\n\n"
            f"DIAGNÓSTICO DE ERRORES / SNAPSHOT B-REP:\n{feedback_text}\n\n"
            + (f"GUÍA QUIRÚRGICA SEGÚN ERROR SOLIDCRAFT:\n{repair_hints}\n\n" if repair_hints else "")
            + hist_block
            + plan_block
            + vec_anchors_block
            + vec_block
            + f"PROGRAMA ACTUAL COMPACTO:\n{json.dumps(compact_spec, separators=(',', ':'), ensure_ascii=False)}\n\n"
            + (
                f"PARÁMETROS FIJADOS POR EL USUARIO (NO MODIFICAR): {json.dumps(user_locked, ensure_ascii=False)}\n\n"
                if user_locked
                else ""
            )
            + f"{_IR_MANUAL_COMPACT}\n\n"
            + "Corrige los pasos de `cad_program` (para canales L/U/omega con pestañas espaciadas usa preferentemente `sheet_contour` YZ/XZ en U + `sheet_edge_flange` con `position: \"inside\"` y `segments` para evitar labios curvos sin cortar en el radio de pliegue y conservar el DXF plano, aplicando chaflanes diagonales de extremo solo en la pared vertical libre de pliegues; o si usas `sheet_contour` omega completo + `extrude(cut)`, atraviesa todo el espesor/radio con `through_all: true` y perfora con `hole` sobre caras reales) para que compile sin errores ni discrepancias.\n"
            + "REGLA CRÍTICA: PROHIBIDO simplificar, mutilar o eliminar pestañas, alas exteriores, chaflanes o perforaciones existentes, ni dejar rebabas/labios de radio sin cortar entre pestañas; conserva o completa el conteo total de pliegues y agujeros."
        )

    def repair_program_local_coder(
        self,
        current_spec: ModelSpec,
        feedback_text: str,
        attempt_history: Optional[List[str]] = None,
    ) -> Optional[ModelSpec]:
        """Repara sintaxis/selectores B-Rep en modo texto puro usando Ollama local (solo si local_3d_cad_enabled=True)."""
        if not (settings.hybrid_local_enabled and settings.local_3d_cad_enabled):
            return None
        coder_model = local_ollama.pick_coder_model()
        if not coder_model:
            return None
        cands = [coder_model]
        for m in local_ollama.rank_installed_models("coder"):
            if m not in cands:
                cands.append(m)
        cands = cands[:2]

        prompt = self._build_brep_repair_prompt(current_spec, feedback_text, attempt_history=attempt_history)
        c_plan = self._load_constructive_plan()
        for cand_coder in cands:
            try:
                repaired = local_ollama.chat_structured(
                    model=cand_coder,
                    prompt=prompt,
                    response_model=VisualRepairResponse,
                    system_prompt="Eres un experto en SolidCraft CAD IR y reparación B-Rep. Responde únicamente JSON válido.",
                    images=None,
                    num_ctx=max(8192, settings.ollama_num_ctx),
                    num_predict=4096,
                    timeout=120.0,
                )
                mutilated, mut_reason = self._is_mutilated_repair(current_spec, repaired, constructive_plan=c_plan)
                if mutilated:
                    logger.warning(f"[VisualCadDesigner.repair_program_local_coder] {cand_coder}: {mut_reason}")
                    continue
                logger.info(f"[VisualCadDesigner] Reparación B-Rep local aplicada con {cand_coder} (0 cuota cloud).")
                return self._apply_repaired_response(current_spec, repaired)
            except Exception as exc:
                logger.warning(f"[VisualCadDesigner.repair_program_local_coder] Falló ({cand_coder}): {exc}")
        return None

    def repair_program_cloud_coder(
        self,
        current_spec: ModelSpec,
        feedback_text: str,
        attempt_history: Optional[List[str]] = None,
    ) -> Optional[ModelSpec]:
        """Repara `cad_program` / B-Rep usando OpenRouter :free y Codestral en Mistral API (sin SenseNova por saturación $defs)."""
        from ..ai.quota_tracker import quota_tracker
        if not quota_tracker.is_auto_priority():
            return None
        or_key = settings.openrouter_api_key.strip()
        mistral_key = settings.mistral_api_key.strip()
        if not or_key and not mistral_key:
            return None
        if settings.active_model_choice == "deterministic:local" or settings.active_model_choice.startswith("ollama:"):
            return None

        from ..ai.base import QuotaExhaustedError
        from ..ai.openai_compat import OpenAICompatibleProvider
        from ..config import DEFAULT_MISTRAL_CAD_CODER, DEFAULT_OPENROUTER_FREE_CAD_CODER

        prompt = self._build_brep_repair_prompt(current_spec, feedback_text, attempt_history=attempt_history)
        sys_p = "Eres un experto senior en SolidCraft CAD IR y reparación geométrica B-Rep. Responde únicamente JSON válido."
        c_plan = self._load_constructive_plan()

        coder_candidates: List[tuple[str, str, str, str, float]] = []
        if or_key:
            for coder_model in DEFAULT_OPENROUTER_FREE_CAD_CODER:
                coder_candidates.append(
                    ("https://openrouter.ai/api/v1", or_key, coder_model, f"openrouter:{coder_model}", 35.0)
                )
        if mistral_key:
            for coder_model in DEFAULT_MISTRAL_CAD_CODER:
                coder_candidates.append(
                    ("https://api.mistral.ai/v1", mistral_key, coder_model, f"mistral:{coder_model}", 40.0)
                )

        for base_url, api_key, coder_model, track_id, req_timeout in coder_candidates:
            has_conflict, _ = quota_tracker.predict_conflict(track_id, estimated_tokens=7000)
            if has_conflict:
                continue
            prov = OpenAICompatibleProvider(
                base_url=base_url,
                api_key=api_key,
                model=coder_model,
                timeout=req_timeout,
                tracking_id=track_id,
            )
            try:
                repaired = prov.generate_structured(
                    prompt=prompt,
                    response_model=VisualRepairResponse,
                    system_prompt=sys_p,
                    max_tokens=4096,
                )
                mutilated, mut_reason = self._is_mutilated_repair(current_spec, repaired, constructive_plan=c_plan)
                if mutilated:
                    logger.warning(f"[VisualCadDesigner.repair_program_cloud_coder] {coder_model}: {mut_reason}")
                    continue
                logger.info(f"[VisualCadDesigner] Reparación B-Rep cloud gratuita aplicada con {track_id} (0 USD).")
                return self._apply_repaired_response(current_spec, repaired)
            except QuotaExhaustedError as qe:
                if qe.is_daily:
                    quota_tracker.mark_exhausted(track_id, reason=qe.reason)
                else:
                    quota_tracker.mark_temp_cooldown(track_id, seconds=180.0)
                quota_tracker.record_failure(track_id, kind="429", detail=qe.reason)
                logger.warning(f"[VisualCadDesigner.repair_program_cloud_coder] Cuota/rate limit en {track_id}: {qe.reason}")
            except Exception as exc:
                quota_tracker.record_failure(track_id, kind="error", detail=str(exc))
                quota_tracker.mark_temp_cooldown(track_id, seconds=120.0)
                logger.warning(f"[VisualCadDesigner.repair_program_cloud_coder] Falló ({track_id}): {exc}")
        return None

    def repair_program(
        self,
        input_file: Path,
        current_spec: ModelSpec,
        evidencia: Optional[EvidenciaResult],
        feedback_text: str,
        collage_path: Optional[Path] = None,
    ) -> Optional[ModelSpec]:
        """
        Corrige el `cad_program` (y parámetros no editados manualmente por el usuario) usando
        errores del kernel SolidCraft + snapshot B-Rep o el informe visual del Crítico + collage 2x2.
        """
        extra_imgs: List[Tuple[bytes, str]] = []
        if collage_path and collage_path.exists():
            extra_imgs.append((self._resize_png_bytes(collage_path.read_bytes(), 1400), "image/png"))

        user_locked = {
            k: p.model_dump()
            for k, p in current_spec.parametros.items()
            if p.origen == OrigenDato.USUARIO
        }

        c_plan = self._load_constructive_plan()
        plan_repair_block = (
            f"PLAN CONSTRUCTIVO PARAMÉTRICO (ETAPA 1 — debe cumplirse íntegramente):\n{c_plan.model_dump_json()[:6000]}\n\n"
            if c_plan is not None
            else ""
        )
        vec_repair_block = ""
        vec_path = self.job_dir / "cad" / "vector_views_digest.json"
        if vec_path.exists():
            try:
                vec_repair_block = f"GEOMETRIA VECTORIAL 1:1 MM DE REFERENCIA:\n{vec_path.read_text(encoding='utf-8')[:8000]}\n\n"
            except Exception:
                pass

        prompt = (
            f"REPARACIÓN DE PROGRAMA CAD IR para '{current_spec.job_id}' ({current_spec.nombre_pieza}).\n"
            f"Adjuntos: plano técnico original"
            + (" + collage 2x2 de renders 3D actuales de SolidCraft.\n\n" if extra_imgs else ".\n\n")
            + f"DIAGNÓSTICO DE ERRORES / DISCREPANCIAS:\n{feedback_text}\n\n"
            + plan_repair_block
            + vec_repair_block
            + f"MODEL_SPEC ACTUAL:\n{current_spec.model_dump_json(indent=2)}\n\n"
            + (f"PARÁMETROS FIJADOS POR EL USUARIO (NO MODIFICAR SUS VALORES): {json.dumps(user_locked, ensure_ascii=False)}\n\n" if user_locked else "")
            + f"{_IR_MANUAL_COMPACT}\n\n"
            + "Corrige los pasos de `cad_program` (y ajusta parámetros solo si no fueron fijados por el usuario) "
              "para resolver el fallo en SolidCraft y hacer coincidir la geometría 3D con el plano. "
              "En canales de chapa con varias alas paralelas usa `sheet_contour` (YZ/XZ abierto) + `extrude(cut)` + `hole` apoyado en las caras reales."
        )

        try:
            def _call_and_validate_repair(provider: Any) -> VisualRepairResponse:
                cand = provider.analyze_images_structured(
                    images=self._build_media_payload(
                        provider=provider,
                        input_file=input_file,
                        evidencia=evidencia,
                        extra_images=extra_imgs,
                        max_crops=2,
                    ),
                    prompt=prompt,
                    response_model=VisualRepairResponse,
                    system_prompt=self.system_prompt,
                )
                mutilated, mut_reason = self._is_mutilated_repair(current_spec, cand, constructive_plan=c_plan)
                if mutilated:
                    raise ValueError(mut_reason)
                return cand

            repaired = run_with_model_fallback(
                "vision",
                _call_and_validate_repair,
                task_type="complex_3d",
                estimated_tokens=12000,
            )
        except Exception as exc:
            logger.warning(f"[VisualCadDesigner.repair_program] Falló reparación: {exc}")
            return None

        return self._apply_repaired_response(current_spec, repaired)

    @staticmethod
    def build_render_collage_2x2(cad_dir: Path) -> Optional[Path]:
        """Combina isometric, front, top y right en un mosaico 2x2 etiquetado para auditoría visual VLM."""
        views = [
            ("isometric", "ISOMETRICA"),
            ("front", "ALZADO (FRONT)"),
            ("top", "PLANTA (TOP)"),
            ("right", "LATERAL (RIGHT)"),
        ]
        loaded: List[Tuple[str, Image.Image]] = []
        for vk, label in views:
            p = cad_dir / f"render_{vk}.png"
            if not p.exists():
                p = cad_dir / f"critico_render_{vk}.png"
            if p.exists():
                try:
                    loaded.append((label, Image.open(p).convert("RGB")))
                except Exception:
                    pass

        if len(loaded) < 2:
            return None

        cell_w, cell_h = 640, 480
        canvas = Image.new("RGB", (cell_w * 2, cell_h * 2), (248, 250, 252))
        draw = ImageDraw.Draw(canvas)
        font = ImageFont.load_default()

        for idx, (label, im) in enumerate(loaded[:4]):
            row, col = divmod(idx, 2)
            ox, oy = col * cell_w, row * cell_h
            im_copy = im.copy()
            im_copy.thumbnail((cell_w - 20, cell_h - 44), Image.Resampling.LANCZOS)
            px = ox + (cell_w - im_copy.width) // 2
            py = oy + 32 + (cell_h - 40 - im_copy.height) // 2
            canvas.paste(im_copy, (px, py))
            draw.rectangle([ox, oy, ox + cell_w - 1, oy + cell_h - 1], outline=(180, 190, 205), width=2)
            draw.text((ox + 12, oy + 10), label, fill=(20, 30, 48), font=font)
            im.close()

        out_path = cad_dir / "render_collage_2x2.png"
        canvas.save(out_path, format="PNG")
        return out_path

    def visual_audit(
        self,
        input_file: Path,
        spec: ModelSpec,
        medidas_reales: Dict[str, Any],
        collage_path: Path,
        evidencia: Optional[EvidenciaResult] = None,
        prefer_local: bool = False,
    ) -> Optional[VisualAuditResult]:
        """Compara el plano original con el mosaico 2x2 de renders 3D (usando visión cloud rápida o local si está habilitado)."""
        if not collage_path.exists():
            return None

        c_plan = self._load_constructive_plan()
        plan_ctx = ""
        if c_plan is not None:
            p0 = c_plan.piezas[0] if c_plan.piezas else None
            plan_ctx = (
                f"Plan constructivo validado (NO contradecir cotas): "
                f"{p0.cotas_principales_mm if p0 else c_plan.resumen_contextual[:320]}"
                + (f" | pliegues={p0.cantidad_pliegues}, perforaciones={p0.cantidad_perforaciones}" if p0 else "")
                + "\n"
            )
        param_ctx = {
            k: f"{p.valor} {p.unidad}".strip()
            for k, p in (spec.parametros or {}).items()
            if p.origen == OrigenDato.USUARIO or k.upper() in ("ESPESOR", "LARGO_TOTAL", "ANCHO_TOTAL", "ALTO_TOTAL", "ANCHO_INTERIOR", "DIAM_AGUJERO")
        }
        prompt = (
            f"AUDITORÍA VISUAL 3D para '{spec.nombre_pieza}' (job={spec.job_id}).\n"
            f"La última imagen adjunta es un COLLAGE 2x2 de los renders 3D generados "
            f"(ISOMETRICA, ALZADO, PLANTA, LATERAL). Las imágenes/PDF anteriores son el plano original.\n\n"
            f"Descripción esperada: {spec.estrategia.que_estoy_viendo}\n"
            + plan_ctx
            + (f"Parámetros confirmados del plano/usuario: {json.dumps(param_ctx, ensure_ascii=False)}\n" if param_ctx else "")
            + f"Medidas reales CAD: {json.dumps(medidas_reales, ensure_ascii=False)[:1400]}\n"
            + f"Checks críticos: {json.dumps((spec.verificacion_esperada.critical_checks if spec.verificacion_esperada else []), ensure_ascii=False)}\n\n"
            + "Compara VISTA POR VISTA cada cuadrante del collage 2x2 (ISOMETRICA, ALZADO, PLANTA, LATERAL) contra los recortes ampliados del plano original:\n"
            + "- ALZADO (FRONT): verifica si hay una pared trasera/cierre de extremo cerrando el interior del canal en U, la altura de las pestañas respecto a la pared y las líneas de chaflán.\n"
            + "- PLANTA (TOP) y LATERAL (RIGHT): verifica cantidad y posición de pestañas, muescas, chaflanes en ángulo (135°/45°), perforaciones y paredes extremas.\n"
            + "- ISOMETRICA: verifica topología general, dirección de pliegues y que no falte ninguna pared ni pestaña.\n"
            + "Si falta una pared trasera/cierre, una pestaña está faltante o al revés, faltan agujeros o están mordidos en un borde, o el cuerpo es macizo cuando debía ser chapa/hueco, "
            + "marca `aprobado=false` y descríbelo en `discrepancias` y `correccion_sugerida`."
        )
        collage_bytes = self._resize_png_bytes(collage_path.read_bytes(), 1400)

        if prefer_local and settings.hybrid_local_enabled and settings.local_3d_cad_enabled:
            local_vlm = local_ollama.pick_vision_model()
            if local_vlm:
                try:
                    local_imgs = self._build_local_png_images(
                        input_file=input_file,
                        evidencia=evidencia,
                        extra_images=[(collage_bytes, "image/png")],
                        max_side=1024,
                        max_crops=0,
                    )
                    res_local = local_ollama.chat_structured(
                        model=local_vlm,
                        prompt=prompt,
                        response_model=VisualAuditResult,
                        system_prompt="Eres un auditor de calidad CAD. Responde únicamente JSON válido.",
                        images=local_imgs,
                        num_predict=500,
                        timeout=120.0,
                    )
                    res_local.motor_usado = f"ollama:{local_vlm}"
                    return res_local
                except Exception as exc:
                    logger.warning(f"[VisualCadDesigner.visual_audit] Local ({local_vlm}) falló: {exc}")
                    if settings.active_model_choice == "deterministic:local":
                        return None

        if settings.active_model_choice == "deterministic:local":
            return None

        try:
            used_audit_id = [""]

            def _invoke_audit(provider: Any) -> VisualAuditResult:
                used_audit_id[0] = getattr(provider, "tracking_id", "") or settings.active_model_choice
                return provider.analyze_images_structured(
                    images=self._build_media_payload(
                        provider=provider,
                        input_file=input_file,
                        evidencia=evidencia,
                        extra_images=[(collage_bytes, "image/png")],
                        max_crops=4,
                    ),
                    prompt=prompt,
                    response_model=VisualAuditResult,
                    system_prompt="Eres un auditor de calidad CAD. Responde únicamente JSON válido.",
                )

            res_cloud = run_with_model_fallback(
                "vision",
                _invoke_audit,
                task_type="audit_visual",
                estimated_tokens=5500,
            )
            res_cloud.motor_usado = used_audit_id[0] or settings.active_model_choice
            return res_cloud
        except Exception as exc:
            logger.warning(f"[VisualCadDesigner.visual_audit] Omitida por error de IA: {exc}")
            return None

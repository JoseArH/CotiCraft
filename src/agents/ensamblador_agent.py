from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

from ..models.assembly_layout import (
    AssemblyLayout,
    ClasificacionProyecto,
    InstanciaEnsamblaje,
    PiezaCatalogo,
    SegmentoTrayectoria,
)
from ..models.evidencia import ArcoEvidencia, EvidenciaResult, LineaEvidencia, TextoEvidencia
from ..models.model_spec import (
    OperacionParametrica,
    OrigenDato,
    ParametroNombrado,
    TipoOperacion,
)
from ..models.percepcion import PercepcionResult


# Densidades estándar (kg/m³)
DENSITY_BY_MATERIAL: Dict[str, float] = {
    "acero": 7850.0,
    "inox": 7930.0,
    "aluminio": 2700.0,
    "cobre": 8960.0,
    "bronce": 8800.0,
    "madera": 720.0,
    "mdf": 750.0,
    "melamina": 740.0,
    "plastico": 1150.0,
    "abs": 1050.0,
    "pvc": 1380.0,
    "hormigon": 2400.0,
}

# Familias estándar de perfiles europeos
PROFILE_RE = re.compile(
    r"\b(?:(\d)\s*[xX×]?\s*)?(UPN|IPN|IPE|HEB|HEA|PFC)\s*[-\s]?\s*(\d{2,3})\b",
    re.IGNORECASE,
)
ANGLE_RE = re.compile(
    r"\bL[-\s]*(\d{2,3})\s*[xX×*]\s*(\d{1,2}(?:[.,]\d+)?)\b",
    re.IGNORECASE,
)
PLATE_STAR_RE = re.compile(
    r"\bPL\s*(\d{1,3}(?:[.,]\d+)?)\s*[*xX×]\s*(\d{2,4})(?:\s*[*xX×]\s*(\d{2,4}))?\b",
    re.IGNORECASE,
)
MARK_RE = re.compile(r"^(?:F\d{1,3}|P\d{1,2}|V\d{1,2}|M\d{1,2}|C\d{1,2}|CH-?\d{1,3}|POS\.?\s*\d{1,3})$", re.IGNORECASE)
LEVEL_RE = re.compile(r"^[+-]\d+(?:[.,]\d+)?$")
ELEV_TITLE_RE = re.compile(r"^(?:EJE|P[OÓ]RTICO|PORTICO|ALZADO|SECCI[OÓ]N|SECCION)\s+([A-Z0-9\-]+)$", re.IGNORECASE)


# ----------------------------------------------------------------------
# Modelos Pydantic compactos para micro-prompts con IAs gratuitas
# ----------------------------------------------------------------------
class SpatialInstanceAI(BaseModel):
    part_code: str
    posicion_mm: List[float]
    rotacion_deg: List[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    zona_o_eje: str = ""


class SpatialLayoutAIResponse(BaseModel):
    ensamblable: bool = False
    instancias: List[SpatialInstanceAI] = Field(default_factory=list)


class UnresolvedMemberZAI(BaseModel):
    member_id: str
    z_start_mm: float
    z_end_mm: float
    razon: str = ""


class UnresolvedZBatchAI(BaseModel):
    resueltos: List[UnresolvedMemberZAI] = Field(default_factory=list)


def _sanitize_code(name: str) -> str:
    clean = re.sub(r"[^\w\-]+", "_", name.strip(), flags=re.UNICODE)
    clean = re.sub(r"_+", "_", clean).strip("_")
    return clean or "pieza"


def _material_density(material_name: str, familia: str) -> float:
    low = (material_name or "").lower()
    for key, dens in DENSITY_BY_MATERIAL.items():
        if key in low:
            return dens
    if familia == "madera_carpinteria":
        return 750.0
    if familia == "plastico_moldeado":
        return 1150.0
    return 7850.0


def _standard_profile_dims(
    kind_code: str,
    h_nominal: float,
    w_override: Optional[float] = None,
    t_override: Optional[float] = None,
) -> Dict[str, float]:
    """Dimensiones transversales (H, B, TW, TF, R) en mm para perfiles estructurales europeos."""
    code = kind_code.upper()
    if code == "L":
        h = float(h_nominal)
        b = float(w_override or h_nominal)
        t = float(t_override or max(4.0, round(h * 0.09, 1)))
        r = round(max(2.0, t * 0.8), 1)
        return {"H": h, "B": b, "TW": t, "TF": t, "R": r}
    if code in ("UPN", "PFC"):
        h = float(h_nominal)
        b = round(0.25 * h + 25.0, 1)
        tw = round(max(5.0, 0.025 * h + 3.5), 1)
        tf = round(max(7.0, 0.04 * h + 4.0), 1)
        r = round(tf * 0.8, 1)
        return {"H": h, "B": b, "TW": tw, "TF": tf, "R": r}
    if code == "IPN":
        h = float(h_nominal)
        b = round(0.42 * h + 8.0, 1)
        tw = round(max(4.5, 0.032 * h + 1.2), 1)
        tf = round(max(6.5, 0.045 * h + 2.3), 1)
        r = round(max(4.0, tw * 0.9), 1)
        return {"H": h, "B": b, "TW": tw, "TF": tf, "R": r}
    # IPE / HEB / HEA
    h = float(h_nominal)
    b = round(0.55 * h, 1) if code == "IPE" else h
    tw = round(max(4.1, 0.022 * h + 1.9), 1)
    tf = round(max(5.7, 0.036 * h + 2.1), 1)
    r = round(max(5.0, tf * 0.9), 1)
    return {"H": h, "B": b, "TW": tw, "TF": tf, "R": r}


def _profile_section_area_mm2(subtipo: str, h: float, b: float, tw: float, tf: float, cajon: int = 1) -> float:
    if subtipo == "angulo_estructural_l":
        return max(1.0, (h + b - tw) * tw)
    if subtipo in ("viga_estructural_i", "canal_estructural_c", "doble_canal_estructural", "perfil_curvo_barrido"):
        single = max(1.0, 2.0 * b * tf + max(0.0, h - 2.0 * tf) * tw)
        return single * max(1, cajon)
    return max(1.0, h * b)


def format_part_name_with_quantity(
    nombre_base: str,
    cantidad: int,
    marca_cliente: Optional[str] = None,
    largo_mm: Optional[float] = None,
    tiene_largos_multiples: bool = False,
) -> str:
    """
    Regla de nomenclatura acordada con el usuario:
    1) Si existe marca/referencia del cliente (ej. F11, V1), se respeta como base.
    2) Si un mismo perfil/marca aparece con distintos largos, se incluye L<largo>.
    3) Si la pieza se repite en el conjunto (cantidad > 1), se especifica con sufijo '_<cantidad>'.
    """
    base_clean = re.sub(r"\s+", " ", (nombre_base or "pieza")).strip()
    if marca_cliente:
        mc = re.sub(r"\s+", "_", marca_cliente.strip())
        if mc.lower() in base_clean.lower():
            root = base_clean
        elif len(mc) <= 6 and base_clean:
            short_base = re.sub(r"^Perfil (?:Estructural|Angular)\s+", "", base_clean, flags=re.I)
            short_base = re.sub(r"\s*\(L=.*?\)", "", short_base).strip()
            root = f"{mc}_{short_base}" if short_base else mc
        else:
            root = mc
        if tiene_largos_multiples and largo_mm and largo_mm > 0:
            root = f"{root}_L{int(round(largo_mm))}"
    else:
        short_base = re.sub(r"^Perfil (?:Estructural|Angular)\s+", "", base_clean, flags=re.I)
        short_base = re.sub(r"\s*\(L=.*?\)", "", short_base).strip()
        if tiene_largos_multiples and largo_mm and largo_mm > 0:
            root = f"{short_base}_L{int(round(largo_mm))}"
        else:
            root = short_base

    root = re.sub(r"[\\/:*?\"<>|]+", "-", root).strip(" _-")
    if cantidad > 1:
        return f"{root}_{cantidad}"
    return root


def classify_project(
    evidencia: EvidenciaResult,
    elementos: List[Any],
    archivo_origen: str,
    summary_text: str = "",
) -> ClasificacionProyecto:
    """Clasifica el tipo de proyecto y el área de expertise (metalmecánica, chapa, carpintería, etc.)."""
    all_text = " ".join(t.texto for t in (evidencia.textos or [])[:400]).lower()
    all_layers = " ".join(evidencia.capas_encontradas or []).lower()
    fams = Counter(getattr(e, "familia_pieza", "generico") for e in elementos)
    materials = sorted({getattr(e, "material_nombre", "Acero Estructural") for e in elementos if getattr(e, "material_nombre", None)})

    if fams.get("madera_carpinteria", 0) > 0 or any(k in all_text for k in ("mdf", "melamina", "carpinter", "madera", "mueble", "armario", "tarugo")):
        tipo = "Mobiliario / Conjunto de Carpintería"
        area = "Carpintería y Ebanistería"
        subsector = "Mobiliario Técnico / Madera"
    elif (
        fams.get("chapa_metalica", 0) >= max(1, len(elementos) // 2)
        or any(k in all_text for k in ("gabinete", "armario electrico", "cerramiento", "carcasa", "bandeja", "chapa plegada"))
    ) and not any(k in all_text for k in ("planta de estructura", "pilar", "forjado", "zapatas")):
        tipo = "Gabinete / Cerramiento en Chapa Metálica"
        area = "Chapa Metálica / Calderería Fina"
        subsector = "Plegado y Corte Láser"
    elif any(k in all_text for k in ("peldaño", "peldano", "escalera", "zanca", "barandilla")):
        tipo = "Escalera Metálica Industrial"
        area = "Metalmecánica / Estructuras y Calderería"
        subsector = "Accesos Industriales"
    elif fams.get("perfil_estructural", 0) >= 2 or any(k in all_text + " " + all_layers for k in ("planta de estructura", "pilar", "portico", "pórtico", "estructura metalica", "viga carril")):
        tipo = "Estructura Metálica Industrial (Nave / Pórtico)"
        area = "Metalmecánica / Estructuras Metálicas"
        subsector = "Ingeniería Estructural en Acero"
    elif fams.get("tuberia_conducto", 0) >= max(1, len(elementos) // 2):
        tipo = "Sistema de Tuberías / Conducciones"
        area = "Mecánica Industrial / Piping"
        subsector = "Calderería y Conducción"
    elif fams.get("plastico_moldeado", 0) >= max(1, len(elementos) // 2):
        tipo = "Conjunto Plástico / Carcasa Moldeada"
        area = "Diseño Industrial / Polímeros"
        subsector = "Inyección y Termoformado"
    else:
        tipo = "Conjunto Mecánico / Industrial Multi-Pieza"
        area = "Metalmecánica / Mecánica Industrial"
        subsector = "Fabricación y Montaje"

    return ClasificacionProyecto(
        tipo_proyecto=tipo,
        area_expertise=area,
        subsector=subsector,
        resumen_ejecutivo=summary_text or f"{tipo} extraído de '{archivo_origen}' con {len(elementos)} tipos de piezas.",
        materiales_detectados=materials or ["Acero Estructural S275JR"],
    )


def estimate_part_engineering(
    familia: str,
    subtipo: str,
    material: str,
    params: Dict[str, Any],
    cantidad: int,
    largo_override: Optional[float] = None,
) -> Dict[str, Any]:
    """Calcula espesor, dimensiones, volumen, peso unitario/total, longitud total, área y procesos sugeridos."""
    def _p(key: str, default: float = 0.0) -> float:
        v = params.get(key)
        if isinstance(v, ParametroNombrado):
            return float(v.valor)
        if isinstance(v, dict):
            return float(v.get("valor", default))
        if isinstance(v, (int, float)):
            return float(v)
        return default

    dens = _material_density(material, familia)
    espesor: Optional[float] = None
    largo: Optional[float] = None
    ancho: Optional[float] = None
    alto: Optional[float] = None
    vol_mm3 = 0.0
    area_mm2 = 0.0
    long_m: Optional[float] = None
    procesos: List[str] = []

    if familia == "perfil_estructural" or subtipo in (
        "viga_estructural_i",
        "canal_estructural_c",
        "doble_canal_estructural",
        "angulo_estructural_l",
        "perfil_curvo_barrido",
    ):
        h = _p("ALTURA_PERFIL", 140.0)
        b = _p("ANCHO_ALA", h * 0.55)
        tw = _p("ESPESOR_ALMA", 6.0)
        tf = _p("ESPESOR_ALA", 8.0)
        cajon = int(_p("CANTIDAD_CAJON", 1.0))
        L = float(largo_override or _p("LARGO_MIEMBRO", 1200.0))
        espesor = round(tw, 2)
        largo, ancho, alto = round(L, 1), round(b * cajon, 1), round(h, 1)
        sec_area = _profile_section_area_mm2(subtipo, h, b, tw, tf, cajon)
        vol_mm3 = sec_area * L
        perim = (2.0 * (h + b) if subtipo == "angulo_estructural_l" else (4.0 * b + 2.0 * h)) * max(1, cajon)
        area_mm2 = perim * L
        long_m = round((L * cantidad) / 1000.0, 2)
        procesos = (
            ["Curvado en frío / Rolado", "Corte sierra a medida", "Granallado / Pintura"]
            if subtipo == "perfil_curvo_barrido"
            else ["Corte sierra/plasma a medida", "Granallado / Pintura", "Soldadura estructural"]
        )
    elif subtipo == "placa_perforada" or "LARGO_PLACA" in params:
        L = float(largo_override or _p("LARGO_PLACA", 200.0))
        W = _p("ANCHO_PLACA", L)
        T = _p("ESPESOR_PLACA", 10.0)
        n_h = int(_p("N_AGUJEROS", 0.0))
        d_h = _p("DIA_AGUJERO", 0.0)
        espesor = round(T, 2)
        largo, ancho, alto = round(L, 1), round(W, 1), round(T, 1)
        hole_area = n_h * math.pi * (d_h / 2.0) ** 2 if (n_h > 0 and d_h > 0) else 0.0
        vol_mm3 = max(1.0, (L * W - hole_area) * T)
        area_mm2 = 2.0 * L * W + 2.0 * (L + W) * T
        procesos = ["Corte láser / plasma", "Punzonado / Taladrado"] if n_h > 0 else ["Corte láser / plasma", "Biselado / Soldadura"]
    elif familia == "chapa_metalica" or subtipo in ("peldano_plegado", "panel_chapa_gabinete", "canal_chapa_plegada"):
        L = float(largo_override or _p("LARGO_PANEL", _p("ANCHO_PELDANO", _p("L_NOMINAL", 500.0))))
        W = _p("ANCHO_PANEL", _p("HUELLA", _p("W_EXT", 300.0)))
        T = _p("T", _p("ESPESOR", 2.0))
        H = _p("ALTO_FALDON", _p("H", T))
        espesor = round(T, 2)
        largo, ancho, alto = round(L, 1), round(W, 1), round(max(H, T), 1)
        vol_mm3 = max(1.0, (L * W + 2.0 * W * max(0.0, H - T)) * T)
        area_mm2 = 2.0 * (L * W + 2.0 * W * max(0.0, H - T))
        procesos = ["Corte láser CNC", "Plegado prensa CNC", "Recubrimiento pintura polvo"]
    elif familia == "madera_carpinteria" or subtipo == "tablero_madera_ranurado":
        L = float(largo_override or _p("LARGO_TABLERO", 600.0))
        W = _p("ANCHO_TABLERO", 400.0)
        T = _p("ESPESOR_TABLERO", 18.0)
        espesor = round(T, 2)
        largo, ancho, alto = round(L, 1), round(W, 1), round(T, 1)
        vol_mm3 = max(1.0, L * W * T)
        area_mm2 = 2.0 * L * W + 2.0 * (L + W) * T
        procesos = ["Corte escuadradora / CNC", "Enchapado de cantos", "Taladrado herrajes"]
    elif familia == "tuberia_conducto" or subtipo == "perno_anclaje":
        od = _p("OD", 20.0)
        wall = _p("WALL", od / 2.0)
        L = float(largo_override or (_p("TRAMO_Y", 300.0) + _p("TRAMO_X", 100.0)))
        espesor = round(wall, 2) if wall < od / 2.0 - 0.05 else None
        largo, ancho, alto = round(L, 1), round(od, 1), round(od, 1)
        inner_r = max(0.0, od / 2.0 - wall)
        sec_a = math.pi * ((od / 2.0) ** 2 - inner_r ** 2)
        vol_mm3 = max(1.0, sec_a * L)
        area_mm2 = math.pi * od * L
        long_m = round((L * cantidad) / 1000.0, 2)
        procesos = ["Corte a medida", "Doblado / Roscado"]
    else:
        L = float(largo_override or _p("LONGITUD", _p("LARGO", 200.0)))
        W = _p("ANCHO", 150.0)
        T = _p("ESPESOR", _p("ALTO", 10.0))
        espesor = round(T, 2)
        largo, ancho, alto = round(L, 1), round(W, 1), round(T, 1)
        vol_mm3 = max(1.0, L * W * T)
        area_mm2 = 2.0 * (L * W + L * T + W * T)
        procesos = ["Mecanizado / Corte", "Control dimensional"]

    peso_u = round((vol_mm3 * 1e-9) * dens, 3)
    peso_tot = round(peso_u * cantidad, 3)
    area_tot_m2 = round((area_mm2 * 1e-6) * cantidad, 3)

    return {
        "espesor_mm": espesor,
        "largo_mm": largo,
        "ancho_mm": ancho,
        "alto_mm": alto,
        "peso_unitario_kg": peso_u,
        "peso_total_kg": peso_tot,
        "longitud_total_m": long_m,
        "area_superficial_m2": area_tot_m2,
        "procesos_sugeridos": procesos,
    }


class EnsambladorAgent:
    """
    Agente Ensamblador 3D Híbrido (Gravity v3.6):
    Reconstruye el mapa espacial 3D de un conjunto multi-pieza de forma 100% general:
      1) Segmentación geométrica por islas de vistas (sin solape entre alzados vecinos),
      2) Reconstrucción vectorial directa 2D->3D desde alzados + planta + trazados curvos (ARC+LINE),
      3) Solver espacial para gabinetes / cerramientos de chapa metálica y carpintería,
      4) Micro-desambiguación opcional con IAs gratuitas (prompts estructurados <300 tokens),
      5) Fallback seguro a kit ordenado con cantidades y longitudes reales.
    """

    def build_layout(
        self,
        job_id: str,
        archivo_origen: str,
        evidencia: EvidenciaResult,
        elementos_base: List[Any],
        percepcion: Optional[PercepcionResult] = None,
        user_specs: str = "",
        project_summary: str = "",
        job_dir: Optional[Path] = None,
    ) -> Tuple[AssemblyLayout, List[Any]]:
        # ------------------------------------------------------------------
        # ESTRATEGIA 1: Reconstrucción Multi-Vista Estructural 2D -> 3D (Planta + Alzados)
        # ------------------------------------------------------------------
        structural_result = self._try_reconstruct_structural_multiview(
            job_id=job_id,
            archivo_origen=archivo_origen,
            evidencia=evidencia,
            project_summary=project_summary,
            job_dir=job_dir,
        )
        if structural_result is not None:
            return structural_result

        # ------------------------------------------------------------------
        # ESTRATEGIA 2: Reconstrucción 3D para Gabinetes / Cerramientos de Chapa o Carpintería
        # ------------------------------------------------------------------
        enclosure_result = self._try_reconstruct_enclosure_assembly(
            job_id=job_id,
            archivo_origen=archivo_origen,
            evidencia=evidencia,
            elementos_base=elementos_base,
            project_summary=project_summary,
        )
        if enclosure_result is not None:
            return enclosure_result

        # ------------------------------------------------------------------
        # ESTRATEGIA 3: Coordenadas 3D Directas en DXF (si existe variación real en Z)
        # ------------------------------------------------------------------
        direct_3d = self._try_reconstruct_direct_3d(
            job_id=job_id,
            archivo_origen=archivo_origen,
            evidencia=evidencia,
            elementos_base=elementos_base,
            project_summary=project_summary,
        )
        if direct_3d is not None:
            return direct_3d

        # ------------------------------------------------------------------
        # ESTRATEGIA 4: Refinamiento Espacial por IA (usando generate_structured)
        # ------------------------------------------------------------------
        ai_layout = self._try_ai_spatial_layout(
            job_id=job_id,
            archivo_origen=archivo_origen,
            evidencia=evidencia,
            elementos_base=elementos_base,
            user_specs=user_specs,
            project_summary=project_summary,
        )
        if ai_layout is not None:
            return ai_layout

        # ------------------------------------------------------------------
        # ESTRATEGIA 5 (Fallback seguro): Assembly nativo con cantidades reales ordenadas por familia
        # ------------------------------------------------------------------
        return self._build_ordered_kit_layout(
            job_id=job_id,
            archivo_origen=archivo_origen,
            evidencia=evidencia,
            elementos_base=elementos_base,
            project_summary=project_summary,
        )

    # ======================================================================
    # ESTRATEGIA 1: RECONSTRUCCIÓN VECTORIAL MULTI-VISTA 2D -> 3D
    # ======================================================================
    def _try_reconstruct_structural_multiview(
        self,
        job_id: str,
        archivo_origen: str,
        evidencia: EvidenciaResult,
        project_summary: str,
        job_dir: Optional[Path] = None,
    ) -> Optional[Tuple[AssemblyLayout, List[Any]]]:
        textos = evidencia.textos or []
        if len(textos) < 6:
            return None

        ys = [t.posicion.y for t in textos]
        if not ys or (max(ys) - min(ys)) < 50.0:
            return None

        # 1) Localizar título(s) de Planta Estructural (evitando duplicados si el plano tiene >1 lámina)
        plan_titles = [
            t for t in textos
            if re.search(r"\b(?:PLANTA\s+DE\s+ESTRUCTURA|PLANTA\s+ESTRUCTURAL|PLANTA\s+GENERAL|PLANTA\s+BAJA|PLANTA\s+CUBIERTA)\b", t.texto, re.I)
        ]
        if not plan_titles:
            return None

        plan_titles.sort(key=lambda t: (t.posicion.x, t.posicion.y))
        master_plan_title = plan_titles[0]

        px_t, py_t = master_plan_title.posicion.x, master_plan_title.posicion.y
        other_plan_x = min((t.posicion.x for t in plan_titles[1:] if t.posicion.x > px_t + 15000.0), default=px_t + 45000.0)
        above_elev_ys = [
            t.posicion.y - 400.0
            for t in textos
            if ELEV_TITLE_RE.match(t.texto.strip())
            and not re.match(r"^ALZADO\s+[A-D]$", t.texto.strip(), re.I)
            and abs(t.posicion.x - px_t) < 20000.0
            and t.posicion.y > py_t + 3000.0
        ]
        plan_x_min = px_t - 12000.0
        plan_x_max = min(px_t + 26000.0, (px_t + other_plan_x) / 2.0 - 2000.0)
        plan_y_min = py_t - 4000.0
        plan_y_max = min(py_t + 22000.0, min(above_elev_ys)) if above_elev_ys else (py_t + 22000.0)

        plan_texts = [
            t for t in textos
            if plan_x_min <= t.posicion.x <= plan_x_max and plan_y_min <= t.posicion.y <= plan_y_max
        ]

        # 2) Detectar ejes ortogonales en Planta (soporta P1/X1/A1/1 y PA/YA/EA/A en ambas orientaciones)
        alpha_excluded = {"N", "S", "E", "O", "W", "PL", "EN", "EL", "ES", "EX", "EJ", "PR", "PO", "PS"}
        num_axis_cands = [
            t for t in plan_texts
            if re.fullmatch(r"(?:[PEXAG]\d{1,2}|\d{1,2})", t.texto.strip(), re.I)
            and any(k in t.capa.upper() for k in ("EJE", "SIMBOLO", "TEXTO", "0"))
        ]
        alpha_axis_cands = [
            t for t in plan_texts
            if re.fullmatch(r"(?:[PEYGX][A-Z]|[A-Z])", t.texto.strip(), re.I)
            and t.texto.strip().upper() not in alpha_excluded
            and any(k in t.capa.upper() for k in ("EJE", "SIMBOLO", "TEXTO", "0"))
        ]

        x_axes = self._cluster_axis_band(num_axis_cands, along="x", ref_coord=py_t)
        y_axes = self._cluster_axis_band(alpha_axis_cands, along="y", ref_coord=px_t)
        if len(x_axes) < 2 or len(y_axes) < 2:
            x_alt = self._cluster_axis_band(alpha_axis_cands, along="x", ref_coord=py_t)
            y_alt = self._cluster_axis_band(num_axis_cands, along="y", ref_coord=px_t)
            if len(x_alt) >= 2 and len(y_alt) >= 2:
                x_axes, y_axes = x_alt, y_alt
        if len(x_axes) < 2 or len(y_axes) < 2:
            return None

        ax_xs = sorted(x_axes.values())
        ax_ys = sorted(y_axes.values())
        strict_x0, strict_x1 = ax_xs[0] - 2500.0, ax_xs[-1] + 2500.0
        strict_y0, strict_y1 = ax_ys[0] - 2500.0, ax_ys[-1] + 2500.0
        plan_texts_strict = [
            t for t in plan_texts
            if strict_x0 <= t.posicion.x <= strict_x1 and strict_y0 <= t.posicion.y <= strict_y1
        ]

        # Ventana ajustada de todas las plantas (computada con la malla real para no tragar alzados cercanos)
        master_plan_box = (
            min(strict_x0, px_t - 1500.0),
            min(strict_y0, py_t - 600.0),
            max(strict_x1, px_t + 1500.0),
            strict_y1,
        )
        all_plan_boxes: List[Tuple[float, float, float, float]] = [master_plan_box]
        dx_rel0 = master_plan_box[0] - px_t
        dy_rel0 = master_plan_box[1] - py_t
        dx_rel1 = master_plan_box[2] - px_t
        dy_rel1 = master_plan_box[3] - py_t
        for pt_title in plan_titles[1:]:
            px_i, py_i = pt_title.posicion.x, pt_title.posicion.y
            all_plan_boxes.append((px_i + dx_rel0, py_i + dy_rel0, px_i + dx_rel1, py_i + dy_rel1))

        # 3) Detectar pilares reales en Planta y refinar coordenadas de ejes con snap estricto por clusters
        raw_columns: List[Tuple[float, float]] = []
        for blk in (evidencia.bloques_insertados or []):
            bx, by = blk.posicion.x, blk.posicion.y
            if strict_x0 <= bx <= strict_x1 and strict_y0 <= by <= strict_y1:
                if any(k in (blk.nombre + " " + blk.capa).upper() for k in ("PILAR", "COLUM", "EJE")):
                    if not any(math.hypot(bx - cx, by - cy) < 120.0 for cx, cy in raw_columns):
                        raw_columns.append((bx, by))

        # Agrupar coordenadas de bloques en líneas de ejes reales (tolerancia 120 mm) para evitar mezclar ejes próximos (ej. PC/PD)
        col_x_clusters = self._cluster_scalar_positions([cx for cx, _ in raw_columns], tol=120.0)
        col_y_clusters = self._cluster_scalar_positions([cy for _, cy in raw_columns], tol=120.0)

        for aname, ax_val in list(x_axes.items()):
            if col_x_clusters:
                best_cx = min(col_x_clusters, key=lambda v: abs(v - ax_val))
                if abs(best_cx - ax_val) < 350.0:
                    x_axes[aname] = round(best_cx, 1)
        for aname, ay_val in list(y_axes.items()):
            if col_y_clusters:
                best_cy = min(col_y_clusters, key=lambda v: abs(v - ay_val))
                if abs(best_cy - ay_val) < 350.0:
                    y_axes[aname] = round(best_cy, 1)

        if not raw_columns:
            for xn, xv in x_axes.items():
                for yn, yv in y_axes.items():
                    if any(
                        math.hypot(t.posicion.x - xv, t.posicion.y - yv) < 850.0 and PROFILE_RE.search(t.texto)
                        for t in plan_texts_strict
                    ):
                        raw_columns.append((xv, yv))

        if len(raw_columns) < 2:
            return None

        origin_x = min(x_axes.values())
        origin_y = min(y_axes.values())

        def to_world_xy(dx_x: float, dx_y: float) -> Tuple[float, float]:
            return round(dx_x - origin_x, 1), round(dx_y - origin_y, 1)

        def nearest_axis(val: float, axis_map: Dict[str, float]) -> Tuple[str, float]:
            best_k = min(axis_map.keys(), key=lambda k: abs(axis_map[k] - val))
            return best_k, axis_map[best_k]

        # 4) Segmentación por islas de vistas (Solución A) + Extracción vectorial de Alzados (Solución B)
        elev_islands = self._segment_elevation_islands(evidencia, all_plan_boxes)
        elev_info = self._parse_structural_elevations(evidencia, x_axes, y_axes, elev_islands)

        z_main = elev_info["z_main"]
        z_eave_by_y_axis = elev_info["z_eave_by_y_axis"]
        base_plate_h = elev_info["base_plate_h"]
        col_mark_by_node = elev_info["col_mark_by_node"]
        col_top_by_node = elev_info["col_top_by_node"]
        beam_mark_by_profile = elev_info["beam_mark_by_profile"]
        bay_beam_elevations = elev_info["bay_beam_elevations"]  # (axis_group, a1, a2) -> dict
        sloped_bay_profiles = elev_info["sloped_bay_profiles"]  # (y1_ax, y2_ax) -> list of bay dicts
        secondary_trims = elev_info["secondary_trims"]          # list of sloped trim angles (ej. F8 L120x3)
        bracing_bays = elev_info["bracing_bays"]
        detected_plates = elev_info["detected_plates"]
        elev_girder_z = elev_info["elev_girder_z"]              # prof_key -> (z_bot, z_top)
        hanging_sections = elev_info["hanging_sections"]        # prof_key -> (z_bot, z_top)

        def z_top_for_node(x_ax: str, y_ax: str) -> float:
            if (x_ax, y_ax) in col_top_by_node:
                return float(col_top_by_node[(x_ax, y_ax)])
            return float(z_eave_by_y_axis.get(y_ax, z_main))

        def z_top_for_y_axis(y_ax: str) -> float:
            return float(z_eave_by_y_axis.get(y_ax, z_main))

        # Guardar recortes limpios de vistas de referencia (Planta + Alzado X + Alzado Y) para CriticoAgent
        ref_crops: Dict[str, str] = {}
        if job_dir is not None:
            ref_crops = self._render_clean_reference_views(
                job_dir=Path(job_dir),
                evidencia=evidencia,
                plan_box=(strict_x0 - 1500.0, strict_y0 - 1500.0, strict_x1 + 1500.0, strict_y1 + 1500.0),
                elev_islands=elev_islands,
                x_axes=x_axes,
                y_axes=y_axes,
            )

        # 5) Construir INSTANCIAS 3D REALES
        raw_instances: List[Dict[str, Any]] = []
        claimed_plan_text_ids: set[int] = set()

        # 5a) PILARES VERTICALES + PLACAS BASE
        column_nodes: List[Tuple[str, str, float, float, float]] = []
        for cx, cy in sorted(raw_columns):
            x_ax, sx = nearest_axis(cx, x_axes)
            y_ax, sy = nearest_axis(cy, y_axes)
            wx, wy = to_world_xy(sx, sy)
            z_top = z_top_for_node(x_ax, y_ax)
            column_nodes.append((x_ax, y_ax, wx, wy, z_top))

            node_mark, node_prof = col_mark_by_node.get((x_ax, y_ax), (None, None))

            # Fallback en Planta si algún pilar no apareció etiquetado en los alzados
            best_t_idx = None
            best_score = 1e9
            for idx_t, t in enumerate(plan_texts_strict):
                if idx_t in claimed_plan_text_ids:
                    continue
                mp = PROFILE_RE.search(t.texto)
                if not mp:
                    continue
                p_fam = mp.group(2).upper()
                if p_fam not in ("HEB", "HEA"):
                    continue
                d = math.hypot(t.posicion.x - sx, t.posicion.y - sy)
                if d < 780.0:
                    # Preferir etiquetas de capa de símbolos/pilar y penalizar etiquetas cerca de centros de viga
                    layer_bonus = 0.0 if any(k in t.capa.upper() for k in ("SIMBOLO", "PILAR")) else 220.0
                    score = d + layer_bonus
                    if score < best_score:
                        best_score = score
                        best_t_idx = idx_t

            if best_t_idx is not None:
                claimed_plan_text_ids.add(best_t_idx)
                if not node_prof:
                    mp = PROFILE_RE.search(plan_texts_strict[best_t_idx].texto)
                    if mp:
                        node_prof = f"{mp.group(2).upper()}-{int(mp.group(3))}"

            if not node_prof:
                node_prof = "HEB-200"

            p_fam, p_h = self._split_profile_key(node_prof)
            dims = _standard_profile_dims(p_fam, p_h)
            col_len = round(max(500.0, z_top - base_plate_h), 1)

            raw_instances.append({
                "kind": "profile",
                "profile_key": node_prof,
                "familia": "perfil_estructural",
                "subtipo": "viga_estructural_i" if p_fam not in ("UPN", "PFC", "L") else ("angulo_estructural_l" if p_fam == "L" else "canal_estructural_c"),
                "dims": dims,
                "mark": node_mark,
                "p1": [wx, wy, base_plate_h],
                "p2": [wx, wy, z_top],
                "longitud": col_len,
                "angulo_perfil": 0.0,
                "zone": f"Pilar {x_ax}-{y_ax} (Z={int(base_plate_h)}..{int(z_top)} mm)",
            })

            bp_t, bp_w, bp_l, bp_mark = self._pick_base_plate(detected_plates, dims["H"])
            raw_instances.append({
                "kind": "plate",
                "profile_key": f"PL{int(bp_t)}x{int(bp_w)}",
                "familia": "solido_mecanizado",
                "subtipo": "placa_perforada",
                "plate_dims": (bp_l, bp_w, bp_t, 4, 20.0),
                "mark": bp_mark,
                "p1": [wx, wy, 0.0],
                "p2": None,
                "rot": [0.0, 0.0, 0.0],
                "longitud": bp_l,
                "zone": f"Placa Base {x_ax}-{y_ax} (Z=0 mm)",
            })

        # 5b) VIGAS CURVAS / MONORRAÍLES DESDE TRAZADOS VECTORIALES (ARC + LINE) EN PLANTA
        curved_tracks, curved_claimed_ids = self._detect_curved_beam_paths_in_plan(
            evidencia=evidencia,
            plan_texts_strict=plan_texts_strict,
            plan_bbox=(strict_x0, strict_y0, strict_x1, strict_y1),
            origin_xy=(origin_x, origin_y),
            hanging_sections=hanging_sections,
            elev_girder_z=elev_girder_z,
            z_main=z_main,
            beam_mark_by_profile=beam_mark_by_profile,
        )
        claimed_plan_text_ids.update(curved_claimed_ids)
        raw_instances.extend(curved_tracks)

        # 5c) VIGAS PRINCIPALES, CABIOS INCLINADOS Y CORREAS DESDE PLANTA + BANDAS DE ALZADO
        sorted_x_items = sorted(x_axes.items(), key=lambda kv: kv[1])
        sorted_y_items = sorted(y_axes.items(), key=lambda kv: kv[1])
        x_vals_sorted = [v for _, v in sorted_x_items]
        y_vals_sorted = [v for _, v in sorted_y_items]

        cols_by_y: Dict[str, List[float]] = defaultdict(list)
        cols_by_x: Dict[str, List[float]] = defaultdict(list)
        for x_ax, y_ax, wx, wy, _ in column_nodes:
            cols_by_y[y_ax].append(wx)
            cols_by_x[x_ax].append(wy)
        for k in cols_by_y:
            cols_by_y[k] = sorted(set(cols_by_y[k]))
        for k in cols_by_x:
            cols_by_x[k] = sorted(set(cols_by_x[k]))

        used_beam_keys: set[Tuple[int, int, int, int, int, int]] = set()
        unresolved_for_ai: List[Dict[str, Any]] = []

        for idx_t, t in enumerate(plan_texts_strict):
            if idx_t in claimed_plan_text_ids:
                continue
            mp = PROFILE_RE.search(t.texto)
            if not mp:
                continue
            p_fam = mp.group(2).upper()
            p_h = float(mp.group(3))
            prof_key = f"{p_fam}-{int(p_h)}"
            dims = _standard_profile_dims(p_fam, p_h)
            tx, ty = t.posicion.x, t.posicion.y
            wtx, wty = to_world_xy(tx, ty)

            rot_mod = abs(t.rotacion) % 180.0
            near_x_ax, near_x_val = nearest_axis(tx, x_axes)
            near_y_ax, near_y_val = nearest_axis(ty, y_axes)
            dist_to_x_axis = abs(tx - near_x_val)
            dist_to_y_axis = abs(ty - near_y_val)

            is_along_y = (45.0 <= rot_mod <= 135.0) or (
                dist_to_x_axis < 450.0 and dist_to_y_axis > 600.0 and p_fam != "IPN"
            )

            if is_along_y:
                x_w = round(near_x_val - origin_x, 1)
                major_y_stops = sorted(
                    round(y_axes[ya] - origin_y, 1)
                    for ya, xs_on_ya in cols_by_y.items()
                    if len(xs_on_ya) >= 3
                )
                col_stops_y = cols_by_x.get(near_x_ax) or []
                if len(col_stops_y) >= 2:
                    y_span = self._find_bracketing_span(wty, col_stops_y, major_y_stops or [round(v - origin_y, 1) for v in y_vals_sorted])
                else:
                    y_span = self._find_bracketing_span(wty, major_y_stops, [round(v - origin_y, 1) for v in y_vals_sorted])
                if not y_span:
                    continue
                y1_w, y2_w = y_span
                y1_ax, _ = nearest_axis(y1_w + origin_y, y_axes)
                y2_ax, _ = nearest_axis(y2_w + origin_y, y_axes)

                # Consultar banda vectorial REAL de este vano en los alzados (evita conectar marquesina baja al tope +6280!)
                band_hit = self._lookup_bay_beam_elevation(
                    axis_name=near_x_ax,
                    ax_a=y1_ax,
                    ax_b=y2_ax,
                    bay_beam_elevations=bay_beam_elevations,
                    sloped_bay_profiles=sloped_bay_profiles,
                    prof_h=dims["H"],
                    z_default_a=z_top_for_y_axis(y1_ax),
                    z_default_b=z_top_for_y_axis(y2_ax),
                    elev_girder_z=elev_girder_z.get(prof_key),
                )
                z1, z2 = band_hit["z_a"], band_hit["z_b"]
                if band_hit.get("ambiguous"):
                    unresolved_for_ai.append({"idx": len(raw_instances), "zone": f"Viga {near_x_ax} ({y1_ax}-{y2_ax})", "prof": prof_key})
                p1 = [x_w, y1_w, z1]
                p2 = [x_w, y2_w, z2]
                zone = f"Viga {near_x_ax} ({y1_ax}-{y2_ax})"
            else:
                # Viga o correa corriendo a lo largo de X
                snap_tol = 180.0 if p_fam == "IPN" else 480.0
                if dist_to_y_axis < snap_tol:
                    y_w = round(near_y_val - origin_y, 1)
                    span_ref = cols_by_y.get(near_y_ax) or [round(v - origin_x, 1) for v in x_vals_sorted]
                    zone_y = near_y_ax
                    x_span = self._find_bracketing_span(wtx, span_ref, [round(v - origin_x, 1) for v in x_vals_sorted])
                    if not x_span:
                        continue
                    x1_w, x2_w = x_span
                    x1_ax, _ = nearest_axis(x1_w + origin_x, x_axes)
                    x2_ax, _ = nearest_axis(x2_w + origin_x, x_axes)
                    band_hit = self._lookup_bay_beam_elevation(
                        axis_name=near_y_ax,
                        ax_a=x1_ax,
                        ax_b=x2_ax,
                        bay_beam_elevations=bay_beam_elevations,
                        sloped_bay_profiles=sloped_bay_profiles,
                        prof_h=dims["H"],
                        z_default_a=z_top_for_y_axis(near_y_ax),
                        z_default_b=z_top_for_y_axis(near_y_ax),
                        elev_girder_z=elev_girder_z.get(prof_key),
                    )
                    z_a, z_b = band_hit["z_a"], band_hit["z_b"]
                    # Enrasar vigas sobre ejes horizontales sobre su cota real de apoyo
                    if band_hit["source"] == "default":
                        z_a = round(z_a + dims["H"] / 2.0, 1)
                        z_b = round(z_b + dims["H"] / 2.0, 1)
                    p1 = [x1_w, y_w, z_a]
                    p2 = [x2_w, y_w, z_b]
                    zone = f"Viga {zone_y} ({x1_ax}-{x2_ax})"
                else:
                    # Correa o viga intermedia entre dos ejes Y (ej. correas IPN-140 sobre el faldón inclinado PA-PB)
                    y_w = wty
                    z_beam = self._interpolate_z_from_sloped_roof_or_axes(
                        raw_y=ty,
                        y_axes=y_axes,
                        origin_y=origin_y,
                        sloped_bay_profiles=sloped_bay_profiles,
                        z_eave_by_y_axis=z_eave_by_y_axis,
                        z_main=z_main,
                        purlin_h=dims["H"],
                    )
                    span_ref = sorted({
                        wx for _, ya, wx, _, _ in column_nodes
                        if abs((y_axes[ya] - origin_y) - y_w) < 3000.0
                    }) or [round(v - origin_x, 1) for v in x_vals_sorted]
                    x_span = self._find_bracketing_span(wtx, span_ref, [round(v - origin_x, 1) for v in x_vals_sorted])
                    if not x_span:
                        continue
                    x1_w, x2_w = x_span
                    p1 = [x1_w, y_w, z_beam]
                    p2 = [x2_w, y_w, z_beam]
                    zone = f"Correa/Viga Y={int(round(y_w))} (X={int(x1_w)}..{int(x2_w)})"

            seg_len = round(math.dist(p1, p2), 1)
            if seg_len < 200.0:
                continue

            sig = (
                int(round(min(p1[0], p2[0]) / 50.0)),
                int(round(min(p1[1], p2[1]) / 50.0)),
                int(round(min(p1[2], p2[2]) / 50.0)),
                int(round(max(p1[0], p2[0]) / 50.0)),
                int(round(max(p1[1], p2[1]) / 50.0)),
                int(round(max(p1[2], p2[2]) / 50.0)),
            )
            if sig in used_beam_keys:
                continue
            used_beam_keys.add(sig)

            subtipo_b = "canal_estructural_c" if p_fam in ("UPN", "PFC") else "viga_estructural_i"
            raw_instances.append({
                "kind": "profile",
                "profile_key": prof_key,
                "familia": "perfil_estructural",
                "subtipo": subtipo_b,
                "dims": dims,
                "mark": beam_mark_by_profile.get(prof_key),
                "p1": p1,
                "p2": p2,
                "longitud": seg_len,
                "angulo_perfil": 0.0,
                "zone": zone,
            })

        # 5d) PERFILES SECUNDARIOS / REMATES EN BORDES DE CUBIERTA (ej. F8 L120x3 detectado sobre cabios en EJE P1/P6)
        for tr in secondary_trims:
            ax_x = tr["x_axis"]
            if ax_x not in x_axes:
                continue
            xw = round(x_axes[ax_x] - origin_x, 1)
            y1_ax, y2_ax = tr["y_span_axes"]
            if y1_ax not in y_axes or y2_ax not in y_axes:
                continue
            y1w = round(y_axes[y1_ax] - origin_y, 1)
            y2w = round(y_axes[y2_ax] - origin_y, 1)
            p_fam, p_h, p_t = tr["profile_tuple"]
            dims = _standard_profile_dims(p_fam, p_h, p_h, p_t)
            z1 = round(tr["z_top_a"] + dims["H"] * 0.5, 1)
            z2 = round(tr["z_top_b"] + dims["H"] * 0.5, 1)
            pa = [xw, y1w, z1]
            pb = [xw, y2w, z2]
            raw_instances.append({
                "kind": "profile",
                "profile_key": tr["profile_key"],
                "familia": "perfil_estructural",
                "subtipo": "angulo_estructural_l" if p_fam == "L" else "viga_estructural_i",
                "dims": dims,
                "mark": tr.get("mark"),
                "p1": pa,
                "p2": pb,
                "longitud": round(math.dist(pa, pb), 1),
                "angulo_perfil": 0.0,
                "zone": f"Remate {ax_x} ({y1_ax}-{y2_ax})",
            })

        # 5e) ARRIOSTRAMIENTOS EN CRUZ DE SAN ANDRÉS (estrictamente desde islas de alzado aisladas)
        for br in bracing_bays:
            axis_name = br["axis"]
            if axis_name in y_axes:
                yw = round(y_axes[axis_name] - origin_y, 1)
                x1_ax, x2_ax = br["span_axes"]
                if x1_ax in x_axes and x2_ax in x_axes:
                    x1w = round(x_axes[x1_ax] - origin_x, 1)
                    x2w = round(x_axes[x2_ax] - origin_x, 1)
                    zt = float(br.get("z_top") or z_top_for_y_axis(axis_name))
                    zb = float(br.get("z_bot") or base_plate_h)
                    p_fam, p_h, p_t = br["profile_tuple"]
                    dims = _standard_profile_dims(p_fam, p_h, p_h, p_t)
                    for diag_idx, (pa, pb) in enumerate([
                        ([x1w, yw, zb], [x2w, yw, zt]),
                        ([x2w, yw, zb], [x1w, yw, zt]),
                    ], 1):
                        dlen = round(math.dist(pa, pb), 1)
                        raw_instances.append({
                            "kind": "profile",
                            "profile_key": br["profile_key"],
                            "familia": "perfil_estructural",
                            "subtipo": "angulo_estructural_l" if p_fam == "L" else "viga_estructural_i",
                            "dims": dims,
                            "mark": br.get("mark"),
                            "p1": pa,
                            "p2": pb,
                            "longitud": dlen,
                            "angulo_perfil": 0.0,
                            "zone": f"Arriostramiento {axis_name} ({x1_ax}-{x2_ax}) Diag {diag_idx}",
                        })

        # 5f) RIGIDIZADORES / CARTELAS EN NUDOS
        stiff_plates = [p for p in detected_plates if p[4] == "rigidizador"]
        if stiff_plates:
            st_mark, st_t, st_w, st_l, _ = stiff_plates[0]
            for x_ax, y_ax, wx, wy, z_top in column_nodes:
                if abs(z_top - z_main) < 400.0:
                    raw_instances.append({
                        "kind": "plate",
                        "profile_key": f"PL{int(st_t)}x{int(st_w)}",
                        "familia": "solido_mecanizado",
                        "subtipo": "placa_perforada",
                        "plate_dims": (st_l, st_w, st_t, 0, 0.0),
                        "mark": st_mark,
                        "p1": [wx, wy, round(z_top - 140.0, 1)],
                        "p2": None,
                        "rot": [90.0, 0.0, 0.0],
                        "longitud": st_l,
                        "zone": f"Rigidizador Nudo {x_ax}-{y_ax} (Z={int(z_top - 140)} mm)",
                    })

        # 5g) Micro-desambiguación opcional con IA gratuita si quedó algún tramo sin Z resuelta
        if unresolved_for_ai:
            self._try_free_ai_disambiguate_z(raw_instances, unresolved_for_ai, z_main, z_eave_by_y_axis)

        if len(raw_instances) < 4:
            return None

        layout, elems_out = self._finalize_instances_to_layout(
            job_id=job_id,
            archivo_origen=archivo_origen,
            evidencia=evidencia,
            raw_instances=raw_instances,
            modo_ensamblaje="reconstruido_3d",
            notas=[
                f"Estructura 3D reconstruida por segmentación de islas y lectura vectorial directa de {len(elev_islands)} vistas.",
                f"Ejes detectados: {len(x_axes)} × {len(y_axes)} | Pilares: {len(column_nodes)} | Instancias 3D: {len(raw_instances)}.",
                "Sistema de coordenadas normalizado con origen (0, 0, 0) en el primer eje estructural a cota de cimentación Z=0.",
            ],
            project_summary=project_summary,
        )
        layout.vistas_referencia_recortes = ref_crops
        return layout, elems_out

    # ----------------------------------------------------------------------
    # SOLUCIÓN A: SEGMENTACIÓN GEOMÉTRICA DE ISLAS DE VISTAS (0 TOKENS)
    # ----------------------------------------------------------------------
    @staticmethod
    def _cluster_scalar_positions(vals: List[float], tol: float = 120.0) -> List[float]:
        if not vals:
            return []
        clusters: List[List[float]] = []
        for v in sorted(vals):
            if not clusters or abs(v - clusters[-1][-1]) > tol:
                clusters.append([v])
            else:
                clusters[-1].append(v)
        return [sum(c) / len(c) for c in clusters]

    @staticmethod
    def _inside_any_box(x: float, y: float, boxes: List[Tuple[float, float, float, float]]) -> bool:
        return any(bx0 <= x <= bx1 and by0 <= y <= by1 for bx0, by0, bx1, by1 in boxes)

    def _segment_elevation_islands(
        self,
        evidencia: EvidenciaResult,
        plan_boxes: List[Tuple[float, float, float, float]],
    ) -> List[Dict[str, Any]]:
        """
        Agrupa segmentos vectoriales en islas espaciales conexas (padding 350 mm),
        descartando marcos de lámina y las plantas, y asocia cada título de alzado/pórtico
        con su isla exacta garantizando cajas disjuntas (sin robo de etiquetas vecinas).
        """
        textos = evidencia.textos or []
        elev_titles = [
            t for t in textos
            if ELEV_TITLE_RE.match(t.texto.strip())
            and not self._inside_any_box(t.posicion.x, t.posicion.y, plan_boxes)
        ]
        if not elev_titles:
            return []

        segs: List[Tuple[float, float, float, float, float]] = []
        for l in (evidencia.lineas or []):
            if l.capa.upper() in ("FORMATO", "DEFPOINTS"):
                continue
            if l.longitud < 150.0 or l.longitud > 25000.0:
                continue
            x0, x1 = min(l.inicio.x, l.fin.x), max(l.inicio.x, l.fin.x)
            y0, y1 = min(l.inicio.y, l.fin.y), max(l.inicio.y, l.fin.y)
            if (x1 - x0) >= 22000.0 or (y1 - y0) >= 18000.0:
                continue
            mx, my = (x0 + x1) / 2.0, (y0 + y1) / 2.0
            if self._inside_any_box(mx, my, plan_boxes):
                continue
            segs.append((x0, y0, x1, y1, l.longitud))

        for p in (evidencia.polilineas or []):
            if p.capa.upper() in ("FORMATO", "DEFPOINTS"):
                continue
            pts = p.puntos
            for a, b in zip(pts[:-1], pts[1:]):
                L = math.hypot(b.x - a.x, b.y - a.y)
                if not (150.0 <= L <= 25000.0):
                    continue
                x0, x1 = min(a.x, b.x), max(a.x, b.x)
                y0, y1 = min(a.y, b.y), max(a.y, b.y)
                if (x1 - x0) >= 22000.0 or (y1 - y0) >= 18000.0:
                    continue
                mx, my = (x0 + x1) / 2.0, (y0 + y1) / 2.0
                if self._inside_any_box(mx, my, plan_boxes):
                    continue
                segs.append((x0, y0, x1, y1, L))

        # Construir componentes conexos si hay suficientes líneas vectoriales
        comp_boxes: List[Tuple[float, float, float, float, int]] = []
        if len(segs) >= 10:
            cell = 800.0
            pad = 350.0
            grid: Dict[Tuple[int, int], List[int]] = defaultdict(list)
            for idx, (x0, y0, x1, y1, _) in enumerate(segs):
                for gx in range(int((x0 - pad) // cell), int((x1 + pad) // cell) + 1):
                    for gy in range(int((y0 - pad) // cell), int((y1 + pad) // cell) + 1):
                        grid[(gx, gy)].append(idx)

            parent = list(range(len(segs)))

            def _find(i: int) -> int:
                while parent[i] != i:
                    parent[i] = parent[parent[i]]
                    i = parent[i]
                return i

            def _union(i: int, j: int) -> None:
                ri, rj = _find(i), _find(j)
                if ri != rj:
                    parent[ri] = rj

            for idx, (x0, y0, x1, y1, _) in enumerate(segs):
                for gx in range(int((x0 - pad) // cell), int((x1 + pad) // cell) + 1):
                    for gy in range(int((y0 - pad) // cell), int((y1 + pad) // cell) + 1):
                        for j in grid[(gx, gy)]:
                            if j <= idx:
                                continue
                            ox0, oy0, ox1, oy1, _ = segs[j]
                            if x0 - pad <= ox1 and x1 + pad >= ox0 and y0 - pad <= oy1 and y1 + pad >= oy0:
                                _union(idx, j)

            groups: Dict[int, List[Tuple[float, float, float, float, float]]] = defaultdict(list)
            for idx, s in enumerate(segs):
                groups[_find(idx)].append(s)

            for s_list in groups.values():
                if len(s_list) < 5:
                    continue
                bx0 = min(s[0] for s in s_list)
                by0 = min(s[1] for s in s_list)
                bx1 = max(s[2] for s in s_list)
                by1 = max(s[3] for s in s_list)
                if (bx1 - bx0) >= 2000.0 and (by1 - by0) >= 1800.0:
                    comp_boxes.append((bx0, by0, bx1, by1, len(s_list)))

        islands: List[Dict[str, Any]] = []
        used_boxes: set[int] = set()
        for et in elev_titles:
            m_et = ELEV_TITLE_RE.match(et.texto.strip())
            if not m_et:
                continue
            ax_name = m_et.group(1).upper()
            ex, ey = et.posicion.x, et.posicion.y

            best_idx = None
            best_score = 1e9
            for bi, (bx0, by0, bx1, by1, cnt) in enumerate(comp_boxes):
                if bi in used_boxes:
                    continue
                if bx0 - 1500.0 <= ex <= bx1 + 1500.0 and ey - 600.0 <= by0 <= ey + 2600.0:
                    v_gap = max(0.0, by0 - ey)
                    h_pen = 0.0 if bx0 <= ex <= bx1 else min(abs(ex - bx0), abs(ex - bx1))
                    score = v_gap + h_pen - min(cnt, 200) * 2.0
                    if score < best_score:
                        best_score = score
                        best_idx = bi

            if best_idx is not None:
                used_boxes.add(best_idx)
                bx0, by0, bx1, by1, _ = comp_boxes[best_idx]
                vx0 = bx0 - 300.0
                vx1 = bx1 + 300.0
                vy0 = min(by0 - 500.0, ey - 500.0)
                vy1 = by1 + 400.0
            else:
                # Fallback geométrico cuando el DXF/DWG no trajo geometría de líneas en alzados
                vx0, vx1 = ex - 8200.0, ex + 8200.0
                vy0, vy1 = ey - 500.0, ey + 9800.0

            islands.append({
                "ax_name": ax_name,
                "title_x": ex,
                "title_y": ey,
                "bbox": [vx0, vy0, vx1, vy1],
            })

        # Paso final de garantía: recortar cualquier solape residual contra islas vecinas usando sus bordes reales
        for i, isl in enumerate(islands):
            vx0, vy0, vx1, vy1 = isl["bbox"]
            for j, other in enumerate(islands):
                if i == j:
                    continue
                ox0, oy0, ox1, oy1 = other["bbox"]
                # Misma fila horizontal (solape vertical fuerte)
                if min(vy1, oy1) - max(vy0, oy0) > 1500.0:
                    if other["title_x"] > isl["title_x"] and vx1 > ox0:
                        mid = (vx1 + ox0) / 2.0
                        vx1 = min(vx1, max(ox0 - 50.0, mid))
                    elif other["title_x"] < isl["title_x"] and vx0 < ox1:
                        mid = (vx0 + ox1) / 2.0
                        vx0 = max(vx0, min(ox1 + 50.0, mid))
                # Misma columna (solape horizontal fuerte)
                elif min(vx1, ox1) - max(vx0, ox0) > 1500.0:
                    if other["title_y"] > isl["title_y"] and vy1 > oy0:
                        vy1 = min(vy1, oy0 - 100.0)
                    elif other["title_y"] < isl["title_y"] and vy0 < oy1:
                        vy0 = max(vy0, oy1 + 100.0)
            isl["bbox"] = [vx0, vy0, vx1, vy1]

        return islands

    # ----------------------------------------------------------------------
    # SOLUCIÓN B: LECTURA VECTORIAL DE ALZADOS, BANDAS DE VIGA Y CURVAS
    # ----------------------------------------------------------------------
    @staticmethod
    def _merge_collinear_segments(
        lines_list: List[LineaEvidencia],
        max_angle_from_horiz: float = 65.0,
        min_seg_len: float = 220.0,
    ) -> List[List[float]]:
        """Une tramos colineales fragmentados por cruces/detalles en una sola recta [x1, y1, x2, y2, L, ang_h]."""
        cands: List[List[float]] = []
        for l in lines_list:
            if l.longitud < min_seg_len:
                continue
            ang_h = l.angulo_grados if l.angulo_grados <= 90.0 else l.angulo_grados - 180.0
            if abs(ang_h) >= max_angle_from_horiz:
                continue
            x1, y1 = l.inicio.x, l.inicio.y
            x2, y2 = l.fin.x, l.fin.y
            if x1 > x2 or (abs(x1 - x2) < 1e-6 and y1 > y2):
                x1, y1, x2, y2 = x2, y2, x1, y1
            cands.append([x1, y1, x2, y2, l.longitud, ang_h])

        merged = True
        while merged:
            merged = False
            out: List[List[float]] = []
            used = [False] * len(cands)
            for i in range(len(cands)):
                if used[i]:
                    continue
                ax1, ay1, ax2, ay2, aL, aang = cands[i]
                ux = math.cos(math.radians(aang))
                uy = math.sin(math.radians(aang))
                for j in range(i + 1, len(cands)):
                    if used[j]:
                        continue
                    bx1, by1, bx2, by2, _bL, bang = cands[j]
                    if abs(aang - bang) > 2.2:
                        continue
                    mx = (bx1 + bx2) / 2.0 - ax1
                    my = (by1 + by2) / 2.0 - ay1
                    if abs(-uy * mx + ux * my) > 15.0:
                        continue
                    pa0, pa1 = 0.0, (ax2 - ax1) * ux + (ay2 - ay1) * uy
                    pb0 = (bx1 - ax1) * ux + (by1 - ay1) * uy
                    pb1 = (bx2 - ax1) * ux + (by2 - ay1) * uy
                    lo_a, hi_a = min(pa0, pa1), max(pa0, pa1)
                    lo_b, hi_b = min(pb0, pb1), max(pb0, pb1)
                    if max(lo_a, lo_b) - min(hi_a, hi_b) <= 260.0:
                        nlo, nhi = min(lo_a, lo_b), max(hi_a, hi_b)
                        ax2 = ax1 + nhi * ux
                        ay2 = ay1 + nhi * uy
                        ax1 = ax1 + nlo * ux
                        ay1 = ay1 + nlo * uy
                        aL = math.hypot(ax2 - ax1, ay2 - ay1)
                        used[j] = True
                        merged = True
                used[i] = True
                out.append([ax1, ay1, ax2, ay2, aL, aang])
            cands = out
        return cands

    def _detect_parallel_beam_bands(
        self,
        island_lines: List[LineaEvidencia],
        z0_y: float,
    ) -> List[Dict[str, Any]]:
        """Detecta bandas paralelas de alas (vigas horizontales y cabios inclinados) descartando recuadros de cota."""
        cands = self._merge_collinear_segments(island_lines)
        bands: List[Dict[str, Any]] = []
        for i in range(len(cands)):
            ax1, ay1, ax2, ay2, aL, aang = cands[i]
            if aL < 950.0:
                continue
            ux = math.cos(math.radians(aang))
            uy = math.sin(math.radians(aang))
            for j in range(i + 1, len(cands)):
                bx1, by1, bx2, by2, bL, bang = cands[j]
                if bL < 950.0 or abs(aang - bang) > 2.2:
                    continue
                dx_m = (bx1 + bx2) / 2.0 - ax1
                dy_m = (by1 + by2) / 2.0 - ay1
                perp = abs(-uy * dx_m + ux * dy_m)
                if not (65.0 <= perp <= 400.0):
                    continue
                ox0, ox1 = max(ax1, bx1), min(ax2, bx2)
                ov = ox1 - ox0
                if ov < 950.0 or ov / max(1.0, min(ax2 - ax1, bx2 - bx1)) < 0.45:
                    continue
                ya0 = ay1 + (ay2 - ay1) * ((ox0 - ax1) / max(1e-6, ax2 - ax1))
                ya1 = ay1 + (ay2 - ay1) * ((ox1 - ax1) / max(1e-6, ax2 - ax1))
                yb0 = by1 + (by2 - by1) * ((ox0 - bx1) / max(1e-6, bx2 - bx1))
                yb1 = by1 + (by2 - by1) * ((ox1 - bx1) / max(1e-6, bx2 - bx1))
                z_b0 = min(ya0, yb0) - z0_y
                z_t0 = max(ya0, yb0) - z0_y
                z_b1 = min(ya1, yb1) - z0_y
                z_t1 = max(ya1, yb1) - z0_y
                if max(z_t0, z_t1) < 1200.0:
                    continue
                bands.append({
                    "u0": ox0,
                    "u1": ox1,
                    "z_bot0": z_b0,
                    "z_top0": z_t0,
                    "z_bot1": z_b1,
                    "z_top1": z_t1,
                    "depth": round(perp, 1),
                    "ang": round(aang, 2),
                    "length": round(ov, 1),
                })
        return bands

    @staticmethod
    def _detect_vertical_columns_in_island(
        island_lines: List[LineaEvidencia],
        z0_y: float,
    ) -> List[Dict[str, float]]:
        """Detecta fustes de columnas (pares verticales paralelos >= 1500 mm) con sus cotas exactas Z_bot..Z_top."""
        verts = []
        for l in island_lines:
            if l.longitud >= 1500.0 and abs(l.angulo_grados - 90.0) <= 2.0:
                y_lo = min(l.inicio.y, l.fin.y)
                y_hi = max(l.inicio.y, l.fin.y)
                verts.append((l.inicio.x, y_lo, y_hi, l.longitud))
        cols: List[Dict[str, float]] = []
        for i in range(len(verts)):
            x1, y1a, y1b, _ = verts[i]
            for j in range(i + 1, len(verts)):
                x2, y2a, y2b, _ = verts[j]
                w = abs(x2 - x1)
                if not (80.0 <= w <= 420.0):
                    continue
                oy0, oy1 = max(y1a, y2a), min(y1b, y2b)
                if (oy1 - oy0) >= 1500.0:
                    cols.append({
                        "u_mid": (x1 + x2) / 2.0,
                        "width": w,
                        "z_bot": round(oy0 - z0_y, 1),
                        "z_top": round(oy1 - z0_y, 1),
                    })
        return cols

    def _parse_structural_elevations(
        self,
        evidencia: EvidenciaResult,
        x_axes: Dict[str, float],
        y_axes: Dict[str, float],
        islands: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Extrae cotas Z exactas, bandas de vigas, cabios inclinados, columnas, diagonales y placas."""
        textos = evidencia.textos or []
        lineas = evidencia.lineas or []

        z_levels: List[float] = []
        z_eave_by_y_axis: Dict[str, float] = {}
        base_plate_h = 50.0
        col_mark_by_node: Dict[Tuple[str, str], Tuple[Optional[str], Optional[str]]] = {}
        col_top_by_node: Dict[Tuple[str, str], float] = {}
        beam_mark_by_profile: Dict[str, str] = {}
        bay_beam_elevations: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = defaultdict(list)
        sloped_bay_profiles: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
        secondary_trims: List[Dict[str, Any]] = []
        bracing_bays: List[Dict[str, Any]] = []
        elev_girder_z: Dict[str, Tuple[float, float]] = {}
        hanging_sections: Dict[str, Tuple[float, float]] = {}

        # 1) Niveles positivos globales (+6280, etc.)
        for t in textos:
            s = t.texto.strip()
            if s.startswith("+") and LEVEL_RE.fullmatch(s):
                try:
                    val = float(s.replace(",", "."))
                    if 1500.0 <= val <= 25000.0:
                        z_levels.append(val)
                except Exception:
                    pass
        z_main = Counter(z_levels).most_common(1)[0][0] if z_levels else 6000.0

        # 2) Placas globales PL<t>*<w>
        plate_counts: Counter = Counter()
        plate_meta: Dict[Tuple[float, float, str], Optional[str]] = {}
        for t in textos:
            m_pl = PLATE_STAR_RE.search(t.texto)
            if not m_pl:
                continue
            t_val = float(m_pl.group(1).replace(",", "."))
            w_val = float(m_pl.group(2))
            near = [
                t2.texto.strip()
                for t2 in textos
                if t2 is not t and math.hypot(t2.posicion.x - t.posicion.x, t2.posicion.y - t.posicion.y) < 550.0
            ]
            joined = " ".join(near).lower()
            role = "rigidizador" if ("rigidizador" in joined or (t_val <= 14.0 and w_val <= 200.0)) else "placa_base"
            mark = next((s for s in near if MARK_RE.fullmatch(s) and s.upper().startswith("F")), None)
            key = (t_val, w_val, role)
            plate_counts[key] += 1
            if mark and key not in plate_meta:
                plate_meta[key] = mark

        detected_plates: List[Tuple[Optional[str], float, float, float, str]] = [
            (plate_meta.get((t_val, w_val, role)), t_val, w_val, w_val, role)
            for (t_val, w_val, role), _ in plate_counts.most_common()
        ]

        # 3) Analizar cada isla de alzado de forma totalmente aislada
        for isl in islands:
            ax_name = isl["ax_name"]
            vx0, vy0, vx1, vy1 = isl["bbox"]
            ey = isl["title_y"]

            local_ts = [
                t for t in textos
                if vx0 <= t.posicion.x <= vx1 and vy0 <= t.posicion.y <= vy1
            ]
            island_lines = [
                l for l in lineas
                if vx0 <= l.inicio.x <= vx1 and vx0 <= l.fin.x <= vx1
                and vy0 <= l.inicio.y <= vy1 and vy0 <= l.fin.y <= vy1
            ]

            # 3a) Calibrar cota cero Z=0 en esta isla (priorizar texto +0; si falta, inferir desde base de columnas verticales)
            v_cols_raw = self._detect_vertical_columns_in_island(island_lines, 0.0)
            z0_texts = [t for t in local_ts if t.texto.strip() in ("+0", "0", "0.00", "±0")]
            if z0_texts:
                z0_y_text = z0_texts[0].posicion.y
                base_lines = [
                    l for l in island_lines
                    if abs(l.angulo_grados) < 2.0 and l.longitud >= 1800.0
                    and abs(l.inicio.y - z0_y_text) <= 280.0
                ]
                z0_y = max(base_lines, key=lambda l: l.longitud).inicio.y if base_lines else z0_y_text
            elif v_cols_raw:
                col_y_bot = min(vc["z_bot"] for vc in v_cols_raw)
                base_lines = [
                    l for l in island_lines
                    if abs(l.angulo_grados) < 2.0 and l.longitud >= 1800.0
                    and (col_y_bot - 260.0) <= l.inicio.y <= (col_y_bot + 40.0)
                ]
                z0_y = max(base_lines, key=lambda l: l.longitud).inicio.y if base_lines else (col_y_bot - 50.0)
            else:
                z0_y_text = ey + 1800.0
                base_lines = [
                    l for l in island_lines
                    if abs(l.angulo_grados) < 2.0 and l.longitud >= 1800.0
                    and abs(l.inicio.y - z0_y_text) <= 280.0
                ]
                z0_y = max(base_lines, key=lambda l: l.longitud).inicio.y if base_lines else z0_y_text

            # 3b) Mapear ticks horizontales dentro de la isla a los ejes perpendiculares (x_axes o y_axes)
            is_x_elev = ax_name in x_axes
            is_y_elev = ax_name in y_axes
            perp_axes = y_axes if is_x_elev else (x_axes if is_y_elev else {})

            axis_ticks = [
                t for t in local_ts
                if t.texto.strip().upper() in perp_axes and t.posicion.y <= z0_y + 400.0
            ]
            # Deduplicar ticks (quedarse con el más cercano al suelo)
            tick_u_map: Dict[str, float] = {}
            for tk in sorted(axis_ticks, key=lambda t: abs(t.posicion.y - z0_y)):
                tk_k = tk.texto.strip().upper()
                if tk_k not in tick_u_map:
                    tick_u_map[tk_k] = tk.posicion.x

            # Alinear cada tick u con su columna vertical más cercana (< 450 mm) para máxima precisión
            v_cols = self._detect_vertical_columns_in_island(island_lines, z0_y)
            for tk_k, u_val in list(tick_u_map.items()):
                near_vc = [vc for vc in v_cols if abs(vc["u_mid"] - u_val) < 420.0]
                if near_vc:
                    best_vc = max(near_vc, key=lambda vc: vc["z_top"] - vc["z_bot"])
                    tick_u_map[tk_k] = best_vc["u_mid"]
                    if is_x_elev:
                        col_top_by_node[(ax_name, tk_k)] = round(best_vc["z_top"], 1)
                    elif is_y_elev:
                        col_top_by_node[(tk_k, ax_name)] = round(best_vc["z_top"], 1)

            # Detectar marcas y perfiles en esta isla
            marks_in_view = [t for t in local_ts if MARK_RE.fullmatch(t.texto.strip())]
            profs_in_view = [t for t in local_ts if PROFILE_RE.search(t.texto) or ANGLE_RE.search(t.texto)]

            def _nearest_mark(pt: TextoEvidencia) -> Optional[str]:
                best_m, best_d = None, 540.0
                for mt in marks_in_view:
                    d = math.hypot(mt.posicion.x - pt.posicion.x, mt.posicion.y - pt.posicion.y)
                    if d < best_d:
                        best_d = d
                        best_m = mt.texto.strip().upper()
                return best_m

            # Si es un alzado de eje Y (ej. EJE PA), detectar si todas sus columnas son más bajas que z_main (alero)
            if is_y_elev:
                has_z_main = any(
                    t.texto.strip().startswith("+")
                    and LEVEL_RE.fullmatch(t.texto.strip())
                    and abs(float(t.texto.strip().replace(",", ".")) - z_main) < 200.0
                    for t in local_ts
                )
                col_tops_y = [vc["z_top"] for vc in v_cols if vc["z_top"] >= 2500.0]
                if col_tops_y and not has_z_main:
                    z_eave_by_y_axis[ax_name] = round(max(col_tops_y), 1)

            # 3c) Bandas vectoriales de vigas y cabios en la isla
            bands = self._detect_parallel_beam_bands(island_lines, z0_y)
            sorted_ticks = sorted(tick_u_map.items(), key=lambda kv: kv[1])  # [(perp_ax, u), ...]

            for b in bands:
                u0, u1 = b["u0"], b["u1"]
                # Buscar qué ticks enmarcan o intersecan esta banda de viga
                if len(sorted_ticks) >= 2:
                    # Encontrar eje inicial y final de esta banda (puede abarcar 1 o varios vanos)
                    start_tk = min(sorted_ticks, key=lambda kv: abs(kv[1] - u0))
                    end_tk = min(sorted_ticks, key=lambda kv: abs(kv[1] - u1))
                    if start_tk[0] != end_tk[0] and abs(start_tk[1] - u0) < 900.0 and abs(end_tk[1] - u1) < 900.0:
                        # Interpolar linealmente z_bot/z_top a las coordenadas exactas de los ejes start_tk y end_tk
                        span_u = max(1.0, u1 - u0)
                        t_a = (start_tk[1] - u0) / span_u
                        t_b = (end_tk[1] - u0) / span_u
                        zb_a = b["z_bot0"] + (b["z_bot1"] - b["z_bot0"]) * t_a
                        zt_a = b["z_top0"] + (b["z_top1"] - b["z_top0"]) * t_a
                        zb_b = b["z_bot0"] + (b["z_bot1"] - b["z_bot0"]) * t_b
                        zt_b = b["z_top0"] + (b["z_top1"] - b["z_top0"]) * t_b

                        # Registrar tanto vanos adyacentes como tramos multi-tick cuando la banda cruza ticks sin pilar (ej. P2-P4 sobre P3)
                        i_s = sorted_ticks.index(start_tk)
                        i_e = sorted_ticks.index(end_tk)
                        lo_i, hi_i = min(i_s, i_e), max(i_s, i_e)
                        for i1 in range(lo_i, hi_i):
                            tk1_k, tk1_u = sorted_ticks[i1]
                            for i2 in range(i1 + 1, hi_i + 1):
                                tk2_k, tk2_u = sorted_ticks[i2]
                                span_bay = max(1.0, abs(tk2_u - tk1_u))
                                ov_bay = min(u1, max(tk1_u, tk2_u)) - max(u0, min(tk1_u, tk2_u))
                                if ov_bay < 0.65 * span_bay:
                                    continue
                                frac1 = (tk1_u - u0) / span_u
                                frac2 = (tk2_u - u0) / span_u
                                zb1 = round(b["z_bot0"] + (b["z_bot1"] - b["z_bot0"]) * frac1, 1)
                                zt1 = round(b["z_top0"] + (b["z_top1"] - b["z_top0"]) * frac1, 1)
                                zb2 = round(b["z_bot0"] + (b["z_bot1"] - b["z_bot0"]) * frac2, 1)
                                zt2 = round(b["z_top0"] + (b["z_top1"] - b["z_top0"]) * frac2, 1)
                                band_entry = {
                                    "ax_a": tk1_k,
                                    "ax_b": tk2_k,
                                    "z_bot_a": zb1,
                                    "z_top_a": zt1,
                                    "z_bot_b": zb2,
                                    "z_top_b": zt2,
                                    "depth": b["depth"],
                                    "ang": abs(b["ang"]),
                                    "length": b["length"],
                                }
                                bay_beam_elevations[(ax_name, tk1_k, tk2_k)].append(band_entry)
                                bay_beam_elevations[(ax_name, tk2_k, tk1_k)].append({
                                    **band_entry,
                                    "ax_a": tk2_k, "ax_b": tk1_k,
                                    "z_bot_a": zb2, "z_top_a": zt2,
                                    "z_bot_b": zb1, "z_top_b": zt1,
                                })
                                if is_x_elev and abs(b["ang"]) >= 2.0 and (i2 == i1 + 1 or (i1 == lo_i and i2 == hi_i)):
                                    sloped_bay_profiles[(tk1_k, tk2_k)].append(band_entry)
                                    sloped_bay_profiles[(tk2_k, tk1_k)].append({
                                        **band_entry,
                                        "ax_a": tk2_k, "ax_b": tk1_k,
                                        "z_bot_a": zb2, "z_top_a": zt2,
                                        "z_bot_b": zb1, "z_top_b": zt1,
                                    })

            # 3d) Emparejar perfiles de columnas, marcas cliente, secciones colgantes (monorraíl) y remates inclinados
            for pt in profs_in_view:
                mp = PROFILE_RE.search(pt.texto)
                ma = None if mp else ANGLE_RE.search(pt.texto)
                if mp:
                    pkey = f"{mp.group(2).upper()}-{int(mp.group(3))}"
                    p_tuple = (mp.group(2).upper(), float(mp.group(3)), 0.0)
                elif ma:
                    h_a = float(ma.group(1))
                    t_a = float(ma.group(2).replace(",", "."))
                    pkey = f"L-{int(h_a)}x{int(t_a)}"
                    p_tuple = ("L", h_a, t_a)
                else:
                    continue

                near_mark = _nearest_mark(pt)
                if near_mark and pkey not in beam_mark_by_profile:
                    beam_mark_by_profile[pkey] = near_mark

                z_pt = pt.posicion.y - z0_y

                # Columnas: etiqueta en franja inferior/media de altura cerca de un tick de eje
                if mp and mp.group(2).upper() in ("HEB", "HEA") and tick_u_map and z_pt < 0.65 * z_main:
                    near_tk = min(tick_u_map.items(), key=lambda kv: abs(kv[1] - pt.posicion.x))
                    if abs(near_tk[1] - pt.posicion.x) < 950.0:
                        tk_name = near_tk[0]
                        if is_x_elev and tk_name in y_axes:
                            col_mark_by_node.setdefault((ax_name, tk_name), (near_mark, pkey))
                        elif is_y_elev and tk_name in x_axes:
                            col_mark_by_node.setdefault((tk_name, ax_name), (near_mark, pkey))

                # Vigas / carriles colgantes (ej. IPE-220 cortada en sección transversal bajo una banda de viga en EJE P2/P3/P5)
                if mp and z_pt >= 0.72 * z_main:
                    p_dims = _standard_profile_dims(mp.group(2).upper(), float(mp.group(3)))
                    # Buscar banda horizontal superior cercana en X
                    for b in bands:
                        if abs(b["ang"]) < 2.0 and b["u0"] - 400 <= pt.posicion.x <= b["u1"] + 400:
                            if abs(b["depth"] - p_dims["H"]) <= 35.0:
                                elev_girder_z[pkey] = (round((b["z_bot0"] + b["z_bot1"]) / 2.0, 1), round((b["z_top0"] + b["z_top1"]) / 2.0, 1))
                    # Buscar rectángulo/sección transversal corta bajo la viga principal (ej. L ~ H ± 25mm)
                    near_short_verts = [
                        l for l in island_lines
                        if abs(l.angulo_grados - 90.0) <= 2.0
                        and (p_dims["H"] - 35.0) <= l.longitud <= (p_dims["H"] + 15.0)
                        and min(l.inicio.y, l.fin.y) - z0_y >= 0.72 * z_main
                    ]
                    if near_short_verts:
                        for b in bands:
                            if abs(b["ang"]) < 2.0 and b["depth"] > p_dims["H"] + 10.0:
                                # Verificar si hay líneas verticales justo debajo de b['z_bot0']
                                sub_v = [
                                    l for l in near_short_verts
                                    if abs((max(l.inicio.y, l.fin.y) - z0_y) - b["z_bot0"]) < 45.0
                                ]
                                if sub_v:
                                    z_sec_top = round(b["z_bot0"], 1)
                                    z_sec_bot = round(z_sec_top - p_dims["H"], 1)
                                    hanging_sections[pkey] = (z_sec_bot, z_sec_top)
                                    break

                # Angulares de remate asociados a una banda inclinada en un alzado X (ej. F8 L120X3 en EJE P1/P6)
                if ma and is_x_elev and len(sorted_ticks) >= 2:
                    sloped_here = [b for b in bands if abs(b["ang"]) >= 2.0 and b["u0"] - 400 <= pt.posicion.x <= b["u1"] + 400]
                    if sloped_here:
                        b_sl = max(sloped_here, key=lambda b: b["length"])
                        z_mid_b = (b_sl["z_top0"] + b_sl["z_top1"]) / 2.0
                        if 0.0 <= (z_pt - z_mid_b) <= 1300.0:
                            s_tk = min(sorted_ticks, key=lambda kv: abs(kv[1] - b_sl["u0"]))
                            e_tk = min(sorted_ticks, key=lambda kv: abs(kv[1] - b_sl["u1"]))
                            if s_tk[0] != e_tk[0]:
                                sig_tr = (ax_name, tuple(sorted([s_tk[0], e_tk[0]])), pkey)
                                if not any((tr["x_axis"], tuple(sorted(tr["y_span_axes"])), tr["profile_key"]) == sig_tr for tr in secondary_trims):
                                    secondary_trims.append({
                                        "x_axis": ax_name,
                                        "y_span_axes": (s_tk[0], e_tk[0]),
                                        "z_top_a": b_sl["z_top0"],
                                        "z_top_b": b_sl["z_top1"],
                                        "profile_key": pkey,
                                        "profile_tuple": p_tuple,
                                        "mark": near_mark,
                                    })

            # 3e) Detección Vectorial de Arriostramientos Diagonales estrictamente dentro de esta isla
            if is_y_elev and len(sorted_ticks) >= 2:
                diag_lines = [
                    l for l in island_lines
                    if l.longitud >= 1200.0 and 20.0 <= min(l.angulo_grados, 180.0 - l.angulo_grados) <= 75.0
                ]
                if diag_lines:
                    # Agrupar diagonales por vano entre dos ticks de x_axes
                    for k_i in range(len(sorted_ticks) - 1):
                        a1, u_a1 = sorted_ticks[k_i]
                        a2, u_a2 = sorted_ticks[k_i + 1]
                        u_lo, u_hi = min(u_a1, u_a2), max(u_a1, u_a2)
                        bay_diags = [
                            dl for dl in diag_lines
                            if (u_lo - 450.0) <= min(dl.inicio.x, dl.fin.x)
                            and max(dl.inicio.x, dl.fin.x) <= (u_hi + 450.0)
                        ]
                        if len(bay_diags) < 2:
                            continue
                        z_bot_d = max(base_plate_h, min(min(dl.inicio.y, dl.fin.y) for dl in bay_diags) - z0_y)
                        z_top_d = max(max(dl.inicio.y, dl.fin.y) for dl in bay_diags) - z0_y
                        # Etiqueta de perfil angular más cercana al centro de las diagonales en esta isla
                        cx_d = (u_lo + u_hi) / 2.0
                        ang_labels = [pt for pt in profs_in_view if ANGLE_RE.search(pt.texto)]
                        if ang_labels:
                            best_pt = min(ang_labels, key=lambda pt: abs(pt.posicion.x - cx_d))
                            ma = ANGLE_RE.search(best_pt.texto)
                            h_a = float(ma.group(1))
                            t_a = float(ma.group(2).replace(",", "."))
                            pkey = f"L-{int(h_a)}x{int(t_a)}"
                            p_tuple = ("L", h_a, t_a)
                            mark_d = _nearest_mark(best_pt)
                        else:
                            pkey = "L-45x5"
                            p_tuple = ("L", 45.0, 5.0)
                            mark_d = None

                        bay_sig = (ax_name, tuple(sorted([a1, a2])))
                        if not any((b["axis"], tuple(sorted(b["span_axes"]))) == bay_sig for b in bracing_bays):
                            bracing_bays.append({
                                "axis": ax_name,
                                "span_axes": (a1, a2),
                                "z_bot": round(z_bot_d, 1),
                                "z_top": round(z_top_d, 1),
                                "profile_key": pkey,
                                "profile_tuple": p_tuple,
                                "mark": mark_d,
                            })

        return {
            "z_main": z_main,
            "z_eave_by_y_axis": z_eave_by_y_axis,
            "base_plate_h": base_plate_h,
            "col_mark_by_node": col_mark_by_node,
            "col_top_by_node": col_top_by_node,
            "beam_mark_by_profile": beam_mark_by_profile,
            "bay_beam_elevations": bay_beam_elevations,
            "sloped_bay_profiles": sloped_bay_profiles,
            "secondary_trims": secondary_trims,
            "bracing_bays": bracing_bays,
            "detected_plates": detected_plates,
            "elev_girder_z": elev_girder_z,
            "hanging_sections": hanging_sections,
        }

    @staticmethod
    def _lookup_bay_beam_elevation(
        axis_name: str,
        ax_a: str,
        ax_b: str,
        bay_beam_elevations: Dict[Tuple[str, str, str], List[Dict[str, Any]]],
        sloped_bay_profiles: Dict[Tuple[str, str], List[Dict[str, Any]]],
        prof_h: float,
        z_default_a: float,
        z_default_b: float,
        elev_girder_z: Optional[Tuple[float, float]] = None,
    ) -> Dict[str, Any]:
        """Resuelve Z_centro de inicio y fin de una viga desde las bandas reales de alzado (sin asumir tope de pilar)."""
        cands = bay_beam_elevations.get((axis_name, ax_a, ax_b), [])
        # Si este eje concreto no tiene alzado propio (ej. P4/P5 parcial), buscar si el vano (ax_a, ax_b) tiene perfil inclinado en otro eje
        if not cands:
            cands = sloped_bay_profiles.get((ax_a, ax_b), [])

        if cands:
            # Elegir la banda cuya altura (depth) más se acerque a prof_h y priorizar vigas continuas largas en empate
            best = min(cands, key=lambda c: (round(abs(c["depth"] - prof_h), 1), -float(c.get("length", 0.0))))
            # Si hay una banda cuya depth está razonablemente cerca de prof_h (o es el único cabio inclinado)
            if abs(best["depth"] - prof_h) <= 130.0 or best["ang"] >= 2.0:
                za = round((best["z_bot_a"] + best["z_top_a"]) / 2.0, 1)
                zb = round((best["z_bot_b"] + best["z_top_b"]) / 2.0, 1)
                return {"z_a": za, "z_b": zb, "source": "elevation_band", "ambiguous": False}

        if elev_girder_z is not None and abs(z_default_a - z_default_b) < 200.0:
            zb_m, zt_m = elev_girder_z
            zc = round((zb_m + zt_m) / 2.0, 1)
            # Evitar que una viga de cubierta alta sobrescriba un alero bajo en distinto nivel
            if abs(zc - z_default_a) <= 600.0:
                return {"z_a": zc, "z_b": zc, "source": "elevation_girder", "ambiguous": False}

        return {
            "z_a": z_default_a,
            "z_b": z_default_b,
            "source": "default",
            "ambiguous": abs(z_default_a - z_default_b) > 400.0,
        }

    @staticmethod
    def _interpolate_z_from_sloped_roof_or_axes(
        raw_y: float,
        y_axes: Dict[str, float],
        origin_y: float,
        sloped_bay_profiles: Dict[Tuple[str, str], List[Dict[str, Any]]],
        z_eave_by_y_axis: Dict[str, float],
        z_main: float,
        purlin_h: float,
    ) -> float:
        """Interpola Z de correas sobre la cara superior real de la banda inclinada detectada en los alzados."""
        items = sorted(y_axes.items(), key=lambda kv: kv[1])
        for i in range(len(items) - 1):
            (ax1, y1), (ax2, y2) = items[i], items[i + 1]
            if y1 - 50.0 <= raw_y <= y2 + 50.0:
                ratio = 0.0 if abs(y2 - y1) < 1.0 else max(0.0, min(1.0, (raw_y - y1) / (y2 - y1)))
                sl_cands = sloped_bay_profiles.get((ax1, ax2), [])
                if sl_cands:
                    # Promediar z_top real de los cabios inclinados en este vano + semialtura de la correa
                    z_top1 = sum(c["z_top_a"] for c in sl_cands) / len(sl_cands)
                    z_top2 = sum(c["z_top_b"] for c in sl_cands) / len(sl_cands)
                    return round(z_top1 + ratio * (z_top2 - z_top1) + purlin_h / 2.0, 1)
                z1 = float(z_eave_by_y_axis.get(ax1, z_main))
                z2 = float(z_eave_by_y_axis.get(ax2, z_main))
                return round(z1 + ratio * (z2 - z1) + purlin_h / 2.0, 1)
        return round(z_main + purlin_h / 2.0, 1)

    def _detect_curved_beam_paths_in_plan(
        self,
        evidencia: EvidenciaResult,
        plan_texts_strict: List[TextoEvidencia],
        plan_bbox: Tuple[float, float, float, float],
        origin_xy: Tuple[float, float],
        hanging_sections: Dict[str, Tuple[float, float]],
        elev_girder_z: Dict[str, Tuple[float, float]],
        z_main: float,
        beam_mark_by_profile: Dict[str, str],
    ) -> Tuple[List[Dict[str, Any]], set[int]]:
        """
        Detector general de vigas/carriles curvos en planta (pares concéntricos ARC + tramos rectos tangentes).
        Retorna `(raw_instances, claimed_text_indices)`.
        """
        px0, py0, px1, py1 = plan_bbox
        ox, oy = origin_xy

        def _arc_point(arc: ArcoEvidencia, ang_deg: float) -> Tuple[float, float]:
            rad = math.radians(ang_deg)
            return (arc.centro.x + arc.radio * math.cos(rad), arc.centro.y + arc.radio * math.sin(rad))

        arcs_in_plan = [
            a for a in (evidencia.arcos or [])
            if px0 <= a.centro.x <= px1 and py0 <= a.centro.y <= py1
            and a.radio >= 200.0
            and 30.0 <= ((a.angulo_fin - a.angulo_inicio) % 360.0 or 360.0) <= 355.0
        ]
        if len(arcs_in_plan) < 2:
            return [], set()

        # Recolectar segmentos rectos de planta para emparejar las ramas tangentes de cada curva
        plan_segs: List[Tuple[Tuple[float, float], Tuple[float, float], str]] = []
        for l in (evidencia.lineas or []):
            if px0 <= l.inicio.x <= px1 and py0 <= l.inicio.y <= py1 and l.longitud >= 200.0:
                plan_segs.append(((l.inicio.x, l.inicio.y), (l.fin.x, l.fin.y), l.capa))
        for p in (evidencia.polilineas or []):
            pts = p.puntos
            if not pts or not (px0 <= pts[0].x <= px1 and py0 <= pts[0].y <= py1):
                continue
            for a, b in zip(pts[:-1], pts[1:]):
                if math.hypot(b.x - a.x, b.y - a.y) >= 200.0:
                    plan_segs.append(((a.x, a.y), (b.x, b.y), p.capa))

        used_arcs: set[int] = set()
        raw_instances: List[Dict[str, Any]] = []
        claimed_ids: set[int] = set()

        for i in range(len(arcs_in_plan)):
            if i in used_arcs:
                continue
            a1 = arcs_in_plan[i]
            for j in range(i + 1, len(arcs_in_plan)):
                if j in used_arcs:
                    continue
                a2 = arcs_in_plan[j]
                if a1.capa != a2.capa:
                    continue
                if math.hypot(a1.centro.x - a2.centro.x, a1.centro.y - a2.centro.y) > 25.0:
                    continue
                width = abs(a1.radio - a2.radio)
                if not (40.0 <= width <= 350.0):
                    continue
                if abs(a1.angulo_inicio - a2.angulo_inicio) > 15.0 or abs(a1.angulo_fin - a2.angulo_fin) > 15.0:
                    continue

                used_arcs.add(i)
                used_arcs.add(j)

                r_mid = (a1.radio + a2.radio) / 2.0
                ang0 = a1.angulo_inicio
                ang1 = a1.angulo_fin
                sweep = (ang1 - ang0) % 360.0
                ang_mid = ang0 + sweep / 2.0

                cx, cy = (a1.centro.x + a2.centro.x) / 2.0, (a1.centro.y + a2.centro.y) / 2.0
                arc_p0 = (cx + r_mid * math.cos(math.radians(ang0)), cy + r_mid * math.sin(math.radians(ang0)))
                arc_pm = (cx + r_mid * math.cos(math.radians(ang_mid)), cy + r_mid * math.sin(math.radians(ang_mid)))
                arc_p1 = (cx + r_mid * math.cos(math.radians(ang1)), cy + r_mid * math.sin(math.radians(ang1)))

                # Buscar pares de segmentos tangentes conectados a los extremos del arco
                def _find_tangent_branch(ang_deg: float) -> Optional[Tuple[Tuple[float, float], Tuple[float, float]]]:
                    p_in = _arc_point(a1, ang_deg)
                    p_out = _arc_point(a2, ang_deg)
                    hits_in = []
                    hits_out = []
                    for sa, sb, scapa in plan_segs:
                        if scapa != a1.capa:
                            continue
                        if math.hypot(sa[0] - p_in[0], sa[1] - p_in[1]) < 60.0:
                            hits_in.append((sa, sb))
                        elif math.hypot(sb[0] - p_in[0], sb[1] - p_in[1]) < 60.0:
                            hits_in.append((sb, sa))
                        if math.hypot(sa[0] - p_out[0], sa[1] - p_out[1]) < 60.0:
                            hits_out.append((sa, sb))
                        elif math.hypot(sb[0] - p_out[0], sb[1] - p_out[1]) < 60.0:
                            hits_out.append((sb, sa))
                    if hits_in and hits_out:
                        # Emparejar los dos tramos de ala más largos y paralelos
                        h_in = max(hits_in, key=lambda seg: math.hypot(seg[1][0] - seg[0][0], seg[1][1] - seg[0][1]))
                        h_out = max(hits_out, key=lambda seg: math.hypot(seg[1][0] - seg[0][0], seg[1][1] - seg[0][1]))
                        near_mid = ((h_in[0][0] + h_out[0][0]) / 2.0, (h_in[0][1] + h_out[0][1]) / 2.0)
                        far_mid = ((h_in[1][0] + h_out[1][0]) / 2.0, (h_in[1][1] + h_out[1][1]) / 2.0)
                        return near_mid, far_mid
                    return None

                branch0 = _find_tangent_branch(ang0)
                branch1 = _find_tangent_branch(ang1)

                # Etiqueta de perfil más cercana en Planta (dentro de la región de la trayectoria)
                matched_prof = "IPE-220"
                best_d_prof = 1e9
                sample_pts = [arc_pm, arc_p0, arc_p1]
                if branch0:
                    sample_pts.append(((branch0[0][0] + branch0[1][0]) / 2.0, (branch0[0][1] + branch0[1][1]) / 2.0))
                if branch1:
                    sample_pts.append(((branch1[0][0] + branch1[1][0]) / 2.0, (branch1[0][1] + branch1[1][1]) / 2.0))

                for idx_t, t in enumerate(plan_texts_strict):
                    mp = PROFILE_RE.search(t.texto)
                    if not mp:
                        continue
                    d_min = min(math.hypot(t.posicion.x - sp[0], t.posicion.y - sp[1]) for sp in sample_pts)
                    if d_min < 2500.0:
                        # Reclamar toda etiqueta de ese mismo perfil pegada a la trayectoria
                        if d_min < best_d_prof:
                            best_d_prof = d_min
                            matched_prof = f"{mp.group(2).upper()}-{int(mp.group(3))}"

                for idx_t, t in enumerate(plan_texts_strict):
                    mp = PROFILE_RE.search(t.texto)
                    if mp and f"{mp.group(2).upper()}-{int(mp.group(3))}" == matched_prof:
                        d_min = min(math.hypot(t.posicion.x - sp[0], t.posicion.y - sp[1]) for sp in sample_pts)
                        if d_min < 2500.0:
                            claimed_ids.add(idx_t)

                p_fam, p_h = self._split_profile_key(matched_prof)
                dims = _standard_profile_dims(p_fam, p_h)

                # Determinar Z real desde secciones colgantes en alzados (o inmediatamente bajo vigas portantes)
                if matched_prof in hanging_sections:
                    zb_h, zt_h = hanging_sections[matched_prof]
                    z_c = round((zb_h + zt_h) / 2.0, 1)
                elif elev_girder_z:
                    # Apoyado justo bajo la cota inferior mínima de las vigas transversales superiores
                    z_sup_bot = min(v[0] for v in elev_girder_z.values())
                    z_c = round(z_sup_bot - dims["H"] / 2.0, 1)
                else:
                    z_c = round(z_main - dims["H"] / 2.0, 1)

                def _w3(pt2: Tuple[float, float]) -> List[float]:
                    return [round(pt2[0] - ox, 1), round(pt2[1] - oy, 1), z_c]

                # Construir cadena continua de segmentos (branch0_far -> arc_p0 -> arc_pm -> arc_p1 -> branch1_far)
                segs_chain: List[SegmentoTrayectoria] = []
                total_len = 0.0
                if branch0:
                    p_far0 = _w3(branch0[1])
                    p_a0 = _w3(arc_p0)
                    segs_chain.append(SegmentoTrayectoria(tipo="line", inicio_mm=p_far0, fin_mm=p_a0))
                    total_len += math.dist(p_far0, p_a0)
                p_a0 = _w3(arc_p0)
                p_am = _w3(arc_pm)
                p_a1 = _w3(arc_p1)
                segs_chain.append(SegmentoTrayectoria(tipo="arc", inicio_mm=p_a0, fin_mm=p_a1, punto_medio_mm=p_am))
                total_len += r_mid * math.radians(sweep)
                if branch1:
                    p_far1 = _w3(branch1[1])
                    segs_chain.append(SegmentoTrayectoria(tipo="line", inicio_mm=p_a1, fin_mm=p_far1))
                    total_len += math.dist(p_a1, p_far1)

                raw_instances.append({
                    "kind": "profile",
                    "profile_key": matched_prof,
                    "familia": "perfil_estructural",
                    "subtipo": "perfil_curvo_barrido",
                    "dims": dims,
                    "mark": beam_mark_by_profile.get(matched_prof),
                    "p1": segs_chain[0].inicio_mm,
                    "p2": segs_chain[-1].fin_mm,
                    "trayectoria_curva": segs_chain,
                    "longitud": round(total_len, 1),
                    "angulo_perfil": 0.0,
                    "zone": f"Carril Curvo {matched_prof} (Z={int(z_c)} mm, L={int(round(total_len))} mm)",
                })

        return raw_instances, claimed_ids

    def _render_clean_reference_views(
        self,
        job_dir: Path,
        evidencia: EvidenciaResult,
        plan_box: Tuple[float, float, float, float],
        elev_islands: List[Dict[str, Any]],
        x_axes: Dict[str, float],
        y_axes: Dict[str, float],
    ) -> Dict[str, str]:
        """Renderiza vistas PNG limpias (solo geometría de planta + 1 alzado X + 1 alzado Y) para auditoría visual."""
        try:
            from PIL import Image, ImageDraw
        except ImportError:
            return {}

        ref_dir = job_dir / "ref_views"
        ref_dir.mkdir(parents=True, exist_ok=True)
        out: Dict[str, str] = {}

        def _render_box(box: Tuple[float, float, float, float], fname: str) -> Optional[str]:
            bx0, by0, bx1, by1 = box
            span_x = max(1.0, bx1 - bx0)
            span_y = max(1.0, by1 - by0)
            W, H, pad = 960, 640, 48
            sc = min((W - 2 * pad) / span_x, (H - 2 * pad) / span_y)
            cx, cy = (bx0 + bx1) / 2.0, (by0 + by1) / 2.0

            def px(x: float, y: float) -> Tuple[int, int]:
                return int(round(W / 2.0 + (x - cx) * sc)), int(round(H / 2.0 - (y - cy) * sc))

            im = Image.new("RGB", (W, H), (248, 250, 252))
            dr = ImageDraw.Draw(im)
            drawn = 0
            for l in (evidencia.lineas or []):
                if bx0 <= l.inicio.x <= bx1 and by0 <= l.inicio.y <= by1 and bx0 <= l.fin.x <= bx1 and by0 <= l.fin.y <= by1:
                    if l.capa.upper() in ("AZ_COTAS", "COTAS", "TEXTO-SIMBOLOS", "AZ_TEXTO-SIMBOLOS", "AZ_TEXTO SIMBOLOS"):
                        continue
                    dr.line([px(l.inicio.x, l.inicio.y), px(l.fin.x, l.fin.y)], fill=(15, 23, 42), width=2)
                    drawn += 1
            for p in (evidencia.polilineas or []):
                if len(p.puntos) >= 2 and bx0 <= p.puntos[0].x <= bx1 and by0 <= p.puntos[0].y <= by1:
                    pts_px = [px(pt.x, pt.y) for pt in p.puntos]
                    if p.cerrada:
                        pts_px.append(pts_px[0])
                    dr.line(pts_px, fill=(15, 23, 42), width=2)
                    drawn += 1
            if drawn < 4:
                return None
            out_p = ref_dir / fname
            im.save(out_p, format="PNG")
            return str(out_p.resolve())

        p_png = _render_box(plan_box, "ref_planta.png")
        if p_png:
            out["planta"] = p_png

        x_isls = [isl for isl in elev_islands if isl["ax_name"] in x_axes]
        y_isls = [isl for isl in elev_islands if isl["ax_name"] in y_axes]
        if x_isls:
            x_best = max(x_isls, key=lambda i: (i["bbox"][2] - i["bbox"][0]))
            x_png = _render_box(tuple(x_best["bbox"]), f"ref_lateral_{x_best['ax_name']}.png")
            if x_png:
                out["lateral"] = x_png
        if y_isls:
            y_best = max(y_isls, key=lambda i: (i["bbox"][2] - i["bbox"][0]))
            y_png = _render_box(tuple(y_best["bbox"]), f"ref_frontal_{y_best['ax_name']}.png")
            if y_png:
                out["frontal"] = y_png
        return out

    def _try_free_ai_disambiguate_z(
        self,
        raw_instances: List[Dict[str, Any]],
        unresolved: List[Dict[str, Any]],
        z_main: float,
        z_eave_by_y_axis: Dict[str, float],
    ) -> None:
        """Micro-prompt opcional (<300 tokens) para IAs gratuitas si algún tramo quedó sin banda Z directa."""
        from ..ai import run_with_model_fallback
        from ..config import settings

        if settings.active_model_choice == "deterministic:local" or not unresolved:
            return
        compact_items = unresolved[:8]
        prompt = (
            f"Cota cubierta principal: +{int(z_main)} mm. Aleros detectados: {z_eave_by_y_axis}.\n"
            f"Tramos sin Z resuelta en alzados:\n{json.dumps(compact_items, ensure_ascii=False)}\n"
            "Devuelve las cotas Z de inicio/fin más coherentes constructivamente."
        )
        try:
            res = run_with_model_fallback(
                "reasoning",
                lambda prov: prov.generate_structured(
                    prompt=prompt,
                    response_model=UnresolvedZBatchAI,
                    system_prompt="Eres un ingeniero calculista de estructuras metálicas.",
                ),
            )
            by_id = {r.member_id: r for r in (res.resueltos or [])}
            for item in compact_items:
                idx_r = int(item["idx"])
                hit = by_id.get(item["zone"]) or by_id.get(str(idx_r))
                if hit and 500.0 <= hit.z_start_mm <= z_main + 1000.0 and 500.0 <= hit.z_end_mm <= z_main + 1000.0:
                    raw_instances[idx_r]["p1"][2] = round(hit.z_start_mm, 1)
                    raw_instances[idx_r]["p2"][2] = round(hit.z_end_mm, 1)
                    raw_instances[idx_r]["longitud"] = round(math.dist(raw_instances[idx_r]["p1"], raw_instances[idx_r]["p2"]), 1)
        except Exception:
            pass

    @staticmethod
    def _cluster_axis_band(
        cands: List[TextoEvidencia],
        along: str,
        ref_coord: Optional[float] = None,
    ) -> Dict[str, float]:
        """Agrupa etiquetas de eje alineadas en una banda común (Y constante para ejes X, o X constante para ejes Y)."""
        if not cands:
            return {}
        buckets: List[List[TextoEvidencia]] = []
        for t in sorted(cands, key=lambda item: item.posicion.y if along == "x" else item.posicion.x):
            coord_orth = t.posicion.y if along == "x" else t.posicion.x
            placed = False
            for b in buckets:
                ref = b[0].posicion.y if along == "x" else b[0].posicion.x
                if abs(coord_orth - ref) < 350.0:
                    b.append(t)
                    placed = True
                    break
            if not placed:
                buckets.append([t])

        def _bucket_score(b: List[TextoEvidencia]) -> Tuple[int, int, float]:
            uniq = len({x.texto.strip().upper() for x in b})
            vals = [x.posicion.x if along == "x" else x.posicion.y for x in b]
            span_ok = 1 if (vals and (max(vals) - min(vals)) >= 500.0) else 0
            orth_avg = sum(x.posicion.y if along == "x" else x.posicion.x for x in b) / len(b)
            prox = -abs(orth_avg - ref_coord) if ref_coord is not None else 0.0
            return (uniq, span_ok, prox)

        best_bucket = max(buckets, key=_bucket_score)
        result: Dict[str, float] = {}
        for t in best_bucket:
            key = t.texto.strip().upper()
            val = t.posicion.x if along == "x" else t.posicion.y
            if key not in result:
                result[key] = round(val, 1)
        return result

    @staticmethod
    def _split_profile_key(prof_key: str) -> Tuple[str, float]:
        m = re.match(r"^(UPN|IPN|IPE|HEB|HEA|PFC|L)[-\s]*(\d+)", prof_key.strip(), re.I)
        if m:
            return m.group(1).upper(), float(m.group(2))
        return "HEB", 200.0

    @staticmethod
    def _find_bracketing_span(pos: float, primary_stops: List[float], fallback_stops: List[float]) -> Optional[Tuple[float, float]]:
        stops = sorted(set(primary_stops))
        if len(stops) < 2:
            stops = sorted(set(fallback_stops))
        if len(stops) < 2:
            return None
        for i in range(len(stops) - 1):
            if stops[i] - 150.0 <= pos <= stops[i + 1] + 150.0:
                return stops[i], stops[i + 1]
        if pos < stops[0]:
            return stops[0], stops[1]
        return stops[-2], stops[-1]

    @staticmethod
    def _pick_base_plate(
        detected_plates: List[Tuple[Optional[str], float, float, float, str]],
        col_h_mm: float,
    ) -> Tuple[float, float, float, Optional[str]]:
        base_cands = [p for p in detected_plates if p[4] == "placa_base"]
        if base_cands:
            best = min(base_cands, key=lambda p: abs(p[2] - (col_h_mm + 100.0)))
            return best[1], best[2], best[3], best[0]
        side = round(max(200.0, col_h_mm + 100.0), 0)
        return 20.0, side, side, None

    # ======================================================================
    # ESTRATEGIA 2: GABINETES / CERRAMIENTOS DE CHAPA METÁLICA Y CARPINTERÍA
    # ======================================================================
    def _try_reconstruct_enclosure_assembly(
        self,
        job_id: str,
        archivo_origen: str,
        evidencia: EvidenciaResult,
        elementos_base: List[Any],
        project_summary: str,
    ) -> Optional[Tuple[AssemblyLayout, List[Any]]]:
        if len(elementos_base) < 2:
            return None

        role_patterns = [
            ("base", r"\b(base|piso|fondo\s+inferior|suelo|zocalo|zócalo)\b"),
            ("techo", r"\b(techo|tapa|cubierta|superior|top)\b"),
            ("lateral", r"\b(lateral|costado|pared\s+lateral|side)\b"),
            ("fondo", r"\b(fondo|trasera|espalda|posterior|back|respaldo)\b"),
            ("puerta", r"\b(puerta|frontal|frente|portezuela|door|front)\b"),
            ("bandeja", r"\b(bandeja|estante|repisa|entrepaño|entrepano|shelf)\b"),
        ]

        role_map: Dict[int, str] = {}
        for idx, el in enumerate(elementos_base):
            primary_blob = (el.nombre or "").lower()
            secondary_blob = (el.que_estoy_viendo or "").lower()
            matched_role = None
            for rname, rx in role_patterns:
                if re.search(rx, primary_blob, re.I):
                    matched_role = rname
                    break
            if not matched_role:
                for rname, rx in role_patterns:
                    if re.search(rx, secondary_blob, re.I):
                        matched_role = rname
                        break
            if matched_role:
                role_map[idx] = matched_role

        if len(role_map) < 2:
            return None

        widths, depths, heights, thicks = [], [], [], []
        for idx, el in enumerate(elementos_base):
            p = el.parametros
            l_param = p.get("LARGO_PANEL") or p.get("LARGO_PLACA") or p.get("LARGO_TABLERO") or p.get("ANCHO_PELDANO")
            w_param = p.get("ANCHO_PANEL") or p.get("ANCHO_PLACA") or p.get("ANCHO_TABLERO") or p.get("HUELLA")
            t_param = p.get("T") or p.get("ESPESOR_PLACA") or p.get("ESPESOR_TABLERO")
            l_v = float(l_param.valor) if l_param is not None else 600.0
            w_v = float(w_param.valor) if w_param is not None else 400.0
            t_v = float(t_param.valor) if t_param is not None else 2.0
            thicks.append(t_v)
            role = role_map.get(idx, "")
            if role in ("base", "techo", "bandeja"):
                widths.append(max(l_v, w_v))
                depths.append(min(l_v, w_v))
            elif role == "lateral":
                heights.append(max(l_v, w_v))
                depths.append(min(l_v, w_v))
            elif role in ("fondo", "puerta"):
                heights.append(max(l_v, w_v))
                widths.append(min(l_v, w_v))

        W = max(widths) if widths else 600.0
        D = max(depths) if depths else 400.0
        H = max(heights) if heights else 800.0
        T = thicks[0] if thicks else 2.0

        instancias: List[InstanciaEnsamblaje] = []
        piezas_cat: List[PiezaCatalogo] = []
        elementos_out: List[Any] = []
        inst_counter = 0

        for idx, el in enumerate(elementos_base, 1):
            role = role_map.get(idx - 1, "accesorio")
            qty = max(1, int(getattr(el, "cantidad_detectada", 2 if role == "lateral" else 1)))
            marca = getattr(el, "marca_cliente", None)
            nombre_final = format_part_name_with_quantity(el.nombre, qty, marca_cliente=marca)
            sub_job_id = f"{job_id}__p{idx:02d}_{_sanitize_code(nombre_final)[:26]}"
            el.nombre = nombre_final
            el.codigo = _sanitize_code(nombre_final).lower()
            elementos_out.append(el)

            metrics = estimate_part_engineering(el.familia_pieza, el.subtipo_pieza, el.material_nombre, el.parametros, qty)
            piezas_cat.append(PiezaCatalogo(
                numero=idx,
                part_code=el.codigo,
                sub_job_id=sub_job_id,
                marca_cliente=marca,
                nombre_base=el.nombre,
                nombre_con_cantidad=nombre_final,
                cantidad=qty,
                familia_pieza=el.familia_pieza,
                subtipo_pieza=el.subtipo_pieza,
                material=el.material_nombre,
                que_estoy_viendo=el.que_estoy_viendo,
                observaciones=f"Rol de ensamblaje: {role}",
                **metrics,
            ))

            for k in range(qty):
                inst_counter += 1
                if role == "base":
                    pos, rot, zona = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], "Base Inferior (Z=0)"
                elif role == "techo":
                    pos, rot, zona = [0.0, 0.0, round(H - T, 1)], [0.0, 0.0, 0.0], f"Techo Superior (Z={int(H - T)})"
                elif role == "lateral":
                    side = -1.0 if k % 2 == 0 else 1.0
                    pos = [round(side * (W / 2.0 - T / 2.0), 1), 0.0, round(H / 2.0, 1)]
                    rot = [0.0, 90.0, 0.0]
                    zona = "Lateral Izquierdo" if side < 0 else "Lateral Derecho"
                elif role == "fondo":
                    pos, rot, zona = [0.0, round(-D / 2.0 + T / 2.0, 1), round(H / 2.0, 1)], [90.0, 0.0, 0.0], "Fondo / Trasera"
                elif role == "puerta":
                    pos, rot, zona = [0.0, round(D / 2.0 - T / 2.0, 1), round(H / 2.0, 1)], [90.0, 0.0, 0.0], "Puerta / Frontal"
                elif role == "bandeja":
                    z_sh = round(H * (k + 1) / (qty + 1), 1)
                    pos, rot, zona = [0.0, 0.0, z_sh], [0.0, 0.0, 0.0], f"Bandeja Interior #{k + 1} (Z={int(z_sh)})"
                else:
                    pos, rot, zona = [round((k + 1) * 150.0, 1), round(D / 2.0 + 150.0, 1), 0.0], [0.0, 0.0, 0.0], f"Accesorio #{k + 1}"

                instancias.append(InstanciaEnsamblaje(
                    instance_id=f"inst_{inst_counter:03d}",
                    part_code=el.codigo,
                    nombre_pieza=nombre_final,
                    marca_cliente=marca,
                    posicion_mm=pos,
                    rotacion_deg=rot,
                    zona_o_eje=zona,
                    modo_ubicacion="reconstruida_vistas",
                    confianza=0.90,
                ))

        clasif = classify_project(evidencia, elementos_out, archivo_origen, project_summary)
        peso_tot = round(sum((p.peso_total_kg or 0.0) for p in piezas_cat), 2)
        layout = AssemblyLayout(
            job_id=job_id,
            archivo_origen=archivo_origen,
            clasificacion=clasif,
            modo_ensamblaje="reconstruido_3d",
            total_piezas_unicas=len(piezas_cat),
            total_instancias=len(instancias),
            peso_total_estimado_kg=peso_tot,
            bounding_box_mm={"x": round(W, 1), "y": round(D, 1), "z": round(H, 1)},
            piezas=piezas_cat,
            instancias=instancias,
            notas_ensamblaje=[
                f"Cerramiento/Gabinete 3D ensamblado automáticamente (envolvente {int(W)}×{int(D)}×{int(H)} mm).",
                f"Se colocaron {len(instancias)} instancias vinculadas de {len(piezas_cat)} piezas únicas.",
            ],
        )
        return layout, elementos_out

    # ======================================================================
    # ESTRATEGIA 3: COORDENADAS 3D DIRECTAS EN DXF
    # ======================================================================
    def _try_reconstruct_direct_3d(
        self,
        job_id: str,
        archivo_origen: str,
        evidencia: EvidenciaResult,
        elementos_base: List[Any],
        project_summary: str,
    ) -> Optional[Tuple[AssemblyLayout, List[Any]]]:
        zs = [l.inicio.z for l in (evidencia.lineas or [])] + [l.fin.z for l in (evidencia.lineas or [])]
        if not zs or (max(zs) - min(zs)) < 5.0:
            return None
        blks_3d = [b for b in (evidencia.bloques_insertados or []) if abs(b.posicion.z) > 0.01]
        if len(blks_3d) < 2 or not elementos_base:
            return None

        instancias: List[InstanciaEnsamblaje] = []
        piezas_cat: List[PiezaCatalogo] = []
        elementos_out: List[Any] = []
        inst_c = 0

        min_x = min(b.posicion.x for b in blks_3d)
        min_y = min(b.posicion.y for b in blks_3d)
        min_z = min(b.posicion.z for b in blks_3d)

        for idx, el in enumerate(elementos_base, 1):
            matched_blks = [b for b in blks_3d if el.codigo[:6] in b.nombre.lower()] or [blks_3d[(idx - 1) % len(blks_3d)]]
            qty = len(matched_blks)
            marca = getattr(el, "marca_cliente", None)
            nombre_final = format_part_name_with_quantity(el.nombre, qty, marca_cliente=marca)
            sub_job_id = f"{job_id}__p{idx:02d}_{_sanitize_code(nombre_final)[:26]}"
            el.nombre = nombre_final
            el.codigo = _sanitize_code(nombre_final).lower()
            elementos_out.append(el)

            metrics = estimate_part_engineering(el.familia_pieza, el.subtipo_pieza, el.material_nombre, el.parametros, qty)
            piezas_cat.append(PiezaCatalogo(
                numero=idx,
                part_code=el.codigo,
                sub_job_id=sub_job_id,
                marca_cliente=marca,
                nombre_base=el.nombre,
                nombre_con_cantidad=nombre_final,
                cantidad=qty,
                familia_pieza=el.familia_pieza,
                subtipo_pieza=el.subtipo_pieza,
                material=el.material_nombre,
                que_estoy_viendo=el.que_estoy_viendo,
                observaciones="Ubicación 3D directa desde bloques del archivo CAD",
                **metrics,
            ))
            for k, blk in enumerate(matched_blks, 1):
                inst_c += 1
                instancias.append(InstanciaEnsamblaje(
                    instance_id=f"inst_{inst_c:03d}",
                    part_code=el.codigo,
                    nombre_pieza=nombre_final,
                    marca_cliente=marca,
                    posicion_mm=[
                        round(blk.posicion.x - min_x, 1),
                        round(blk.posicion.y - min_y, 1),
                        round(blk.posicion.z - min_z, 1),
                    ],
                    rotacion_deg=[0.0, 0.0, round(blk.rotacion, 1)],
                    zona_o_eje=f"Bloque 3D '{blk.nombre}' #{k}",
                    modo_ubicacion="exacta_3d",
                    confianza=0.96,
                ))

        clasif = classify_project(evidencia, elementos_out, archivo_origen, project_summary)
        peso_tot = round(sum((p.peso_total_kg or 0.0) for p in piezas_cat), 2)
        layout = AssemblyLayout(
            job_id=job_id,
            archivo_origen=archivo_origen,
            clasificacion=clasif,
            modo_ensamblaje="directo_3d",
            total_piezas_unicas=len(piezas_cat),
            total_instancias=len(instancias),
            peso_total_estimado_kg=peso_tot,
            piezas=piezas_cat,
            instancias=instancias,
            notas_ensamblaje=["Coordenadas 3D extraídas directamente desde las entidades/bloques 3D del archivo."],
        )
        return layout, elementos_out

    # ======================================================================
    # ESTRATEGIA 4: REFINAMIENTO ESPACIAL CON IA GRATUITA (STRUCTURED)
    # ======================================================================
    def _try_ai_spatial_layout(
        self,
        job_id: str,
        archivo_origen: str,
        evidencia: EvidenciaResult,
        elementos_base: List[Any],
        user_specs: str,
        project_summary: str,
    ) -> Optional[Tuple[AssemblyLayout, List[Any]]]:
        from ..ai import run_with_model_fallback
        from ..config import settings

        if settings.active_model_choice == "deterministic:local" or len(elementos_base) < 2:
            return None

        caps = [
            {
                "part_code": el.codigo,
                "nombre": el.nombre,
                "cantidad_estimada": max(1, int(getattr(el, "cantidad_detectada", 1))),
                "familia": el.familia_pieza,
                "subtipo": el.subtipo_pieza,
                "parametros": {k: v.valor for k, v in el.parametros.items()},
                "contexto": el.textos_contexto[:4],
            }
            for el in elementos_base[:12]
        ]
        prompt = (
            f"Archivo: '{archivo_origen}'. Especificaciones: '{user_specs or 'ninguna'}'.\n"
            f"Piezas:\n{json.dumps(caps, indent=2, ensure_ascii=False)}\n\n"
            "Si el conjunto forma una estructura o gabinete ensamblable con coordenadas claras, "
            "marca ensamblable=true y entrega las instancias [x,y,z] y rotacion [rx,ry,rz]. "
            "Si no hay información suficiente para ubicar las piezas en 3D con rigor, devuelve ensamblable=false."
        )
        try:
            resp: SpatialLayoutAIResponse = run_with_model_fallback(
                "reasoning",
                lambda prov: prov.generate_structured(
                    prompt=prompt,
                    response_model=SpatialLayoutAIResponse,
                    system_prompt="Eres un ingeniero mecánico CAD especialista en ensamblajes 3D.",
                ),
            )
            if not resp.ensamblable or not resp.instancias:
                return None

            valid_codes = {el.codigo: el for el in elementos_base}
            by_code: Dict[str, List[SpatialInstanceAI]] = defaultdict(list)
            for item in resp.instancias:
                if item.part_code in valid_codes and len(item.posicion_mm) == 3:
                    by_code[item.part_code].append(item)

            if sum(len(v) for v in by_code.values()) < 2:
                return None

            instancias: List[InstanciaEnsamblaje] = []
            piezas_cat: List[PiezaCatalogo] = []
            elementos_out: List[Any] = []
            inst_c = 0

            for idx, el in enumerate(elementos_base, 1):
                items_el = by_code.get(el.codigo) or [
                    SpatialInstanceAI(
                        part_code=el.codigo,
                        posicion_mm=[idx * 400.0, 0.0, 0.0],
                        rotacion_deg=[0.0, 0.0, 0.0],
                        zona_o_eje="Sin ubicación explícita",
                    )
                ]
                qty = len(items_el)
                marca = getattr(el, "marca_cliente", None)
                nombre_final = format_part_name_with_quantity(el.nombre, qty, marca_cliente=marca)
                sub_job_id = f"{job_id}__p{idx:02d}_{_sanitize_code(nombre_final)[:26]}"
                el.nombre = nombre_final
                el.codigo = _sanitize_code(nombre_final).lower()
                elementos_out.append(el)

                metrics = estimate_part_engineering(el.familia_pieza, el.subtipo_pieza, el.material_nombre, el.parametros, qty)
                piezas_cat.append(PiezaCatalogo(
                    numero=idx,
                    part_code=el.codigo,
                    sub_job_id=sub_job_id,
                    marca_cliente=marca,
                    nombre_base=el.nombre,
                    nombre_con_cantidad=nombre_final,
                    cantidad=qty,
                    familia_pieza=el.familia_pieza,
                    subtipo_pieza=el.subtipo_pieza,
                    material=el.material_nombre,
                    que_estoy_viendo=el.que_estoy_viendo,
                    observaciones="Ubicación 3D inferida por IA desde especificaciones y detalles",
                    confianza=0.78,
                    **metrics,
                ))
                for it in items_el:
                    inst_c += 1
                    p_mm = [round(float(v), 1) for v in it.posicion_mm[:3]]
                    r_deg = [round(float(v), 1) for v in (it.rotacion_deg or [0.0, 0.0, 0.0])[:3]]
                    instancias.append(InstanciaEnsamblaje(
                        instance_id=f"inst_{inst_c:03d}",
                        part_code=el.codigo,
                        nombre_pieza=nombre_final,
                        marca_cliente=marca,
                        posicion_mm=p_mm,
                        rotacion_deg=r_deg,
                        zona_o_eje=it.zona_o_eje or f"Instancia #{inst_c}",
                        modo_ubicacion="inferida_ia",
                        confianza=0.78,
                    ))

            clasif = classify_project(evidencia, elementos_out, archivo_origen, project_summary)
            peso_tot = round(sum((p.peso_total_kg or 0.0) for p in piezas_cat), 2)
            layout = AssemblyLayout(
                job_id=job_id,
                archivo_origen=archivo_origen,
                clasificacion=clasif,
                modo_ensamblaje="hibrido_parcial",
                total_piezas_unicas=len(piezas_cat),
                total_instancias=len(instancias),
                peso_total_estimado_kg=peso_tot,
                piezas=piezas_cat,
                instancias=instancias,
                notas_ensamblaje=[
                    "Posicionamiento 3D asistido por IA según las especificaciones del conjunto.",
                    "Puedes ajustar las coordenadas exactas desde assembly_layout.json o directamente en SolidCraft.",
                ],
            )
            return layout, elementos_out
        except Exception:
            return None

    # ======================================================================
    # ESTRATEGIA 5 (FALLBACK): KIT ORDENADO CON CANTIDADES REALES
    # ======================================================================
    def _build_ordered_kit_layout(
        self,
        job_id: str,
        archivo_origen: str,
        evidencia: EvidenciaResult,
        elementos_base: List[Any],
        project_summary: str,
    ) -> Tuple[AssemblyLayout, List[Any]]:
        instancias: List[InstanciaEnsamblaje] = []
        piezas_cat: List[PiezaCatalogo] = []
        elementos_out: List[Any] = []
        inst_c = 0

        cur_y = 0.0
        for idx, el in enumerate(elementos_base, 1):
            qty = max(1, int(getattr(el, "cantidad_detectada", 1)))
            marca = getattr(el, "marca_cliente", None)
            largo_est = estimate_part_engineering(el.familia_pieza, el.subtipo_pieza, el.material_nombre, el.parametros, qty)["largo_mm"]
            nombre_final = format_part_name_with_quantity(el.nombre, qty, marca_cliente=marca, largo_mm=largo_est)
            sub_job_id = f"{job_id}__p{idx:02d}_{_sanitize_code(nombre_final)[:26]}"
            el.nombre = nombre_final
            el.codigo = _sanitize_code(nombre_final).lower()
            elementos_out.append(el)

            metrics = estimate_part_engineering(el.familia_pieza, el.subtipo_pieza, el.material_nombre, el.parametros, qty)
            piezas_cat.append(PiezaCatalogo(
                numero=idx,
                part_code=el.codigo,
                sub_job_id=sub_job_id,
                marca_cliente=marca,
                nombre_base=el.nombre,
                nombre_con_cantidad=nombre_final,
                cantidad=qty,
                familia_pieza=el.familia_pieza,
                subtipo_pieza=el.subtipo_pieza,
                material=el.material_nombre,
                que_estoy_viendo=el.que_estoy_viendo,
                observaciones="Plano de despiece sin vista de montaje 3D; dispuesta en kit ordenado con cantidad real",
                **metrics,
            ))

            step_x = max(350.0, float(metrics.get("ancho_mm") or 250.0) + 180.0)
            row_step_y = max(450.0, min(1800.0, float(metrics.get("largo_mm") or 400.0) * 0.45 + 300.0))
            for k in range(qty):
                inst_c += 1
                instancias.append(InstanciaEnsamblaje(
                    instance_id=f"inst_{inst_c:03d}",
                    part_code=el.codigo,
                    nombre_pieza=nombre_final,
                    marca_cliente=marca,
                    posicion_mm=[round(k * step_x, 1), round(cur_y, 1), 0.0],
                    rotacion_deg=[0.0, 0.0, 0.0],
                    longitud_mm=metrics.get("largo_mm"),
                    zona_o_eje=f"Fila {idx} · Copia {k + 1}/{qty}",
                    modo_ubicacion="kit_ordenado",
                    confianza=0.85,
                ))
            cur_y += row_step_y

        clasif = classify_project(evidencia, elementos_out, archivo_origen, project_summary)
        peso_tot = round(sum((p.peso_total_kg or 0.0) for p in piezas_cat), 2)
        layout = AssemblyLayout(
            job_id=job_id,
            archivo_origen=archivo_origen,
            clasificacion=clasif,
            modo_ensamblaje="kit_ordenado",
            total_piezas_unicas=len(piezas_cat),
            total_instancias=len(instancias),
            peso_total_estimado_kg=peso_tot,
            piezas=piezas_cat,
            instancias=instancias,
            notas_ensamblaje=[
                "El archivo contiene detalles de piezas sin una vista de montaje 3D explotable.",
                "Se generó un Assembly nativo de SolidCraft con todas las instancias reales ordenadas por fila según su cantidad.",
            ],
        )
        return layout, elementos_out

    # ======================================================================
    # FINALIZACIÓN COMÚN DE INSTANCIAS 3D -> CATÁLOGO + ELEMENTOS + LAYOUT
    # ======================================================================
    def _finalize_instances_to_layout(
        self,
        job_id: str,
        archivo_origen: str,
        evidencia: EvidenciaResult,
        raw_instances: List[Dict[str, Any]],
        modo_ensamblaje: str,
        notas: List[str],
        project_summary: str,
    ) -> Tuple[AssemblyLayout, List[Any]]:
        from .descomponedor_agent import ElementoDetectado

        def _group_key(r: Dict[str, Any]) -> Tuple[str, str, int]:
            pk = r["profile_key"]
            mk = r.get("mark") or ""
            len_bucket = int(round(float(r.get("longitud") or 0.0) / 25.0) * 25)
            return (mk or pk, pk, len_bucket)

        groups: Dict[Tuple[str, str, int], List[Dict[str, Any]]] = defaultdict(list)
        for r in raw_instances:
            groups[_group_key(r)].append(r)

        lengths_per_profile: Dict[str, set[int]] = defaultdict(set)
        for (_mk_or_pk, pk, len_b) in groups.keys():
            lengths_per_profile[pk].add(len_b)

        piezas_cat: List[PiezaCatalogo] = []
        instancias: List[InstanciaEnsamblaje] = []
        elementos_out: List[ElementoDetectado] = []
        inst_c = 0

        sorted_groups = sorted(
            groups.items(),
            key=lambda kv: (0 if kv[1][0]["kind"] == "profile" else 1, -len(kv[1]), kv[0][1]),
        )

        for idx, ((mk_or_pk, pk, len_b), items) in enumerate(sorted_groups, 1):
            rep = items[0]
            qty = len(items)
            marca = rep.get("mark")
            avg_len = round(sum(float(it.get("longitud") or 0.0) for it in items) / qty, 1)
            multi_len = len(lengths_per_profile[pk]) > 1 and rep["kind"] == "profile"

            nombre_final = format_part_name_with_quantity(
                nombre_base=pk,
                cantidad=qty,
                marca_cliente=marca,
                largo_mm=avg_len if rep["kind"] == "profile" else None,
                tiene_largos_multiples=multi_len,
            )
            part_code = _sanitize_code(nombre_final).lower()
            existing_codes = {pc.part_code for pc in piezas_cat}
            if part_code in existing_codes:
                nombre_final = f"{nombre_final}_g{idx}"
                part_code = _sanitize_code(nombre_final).lower()
            sub_job_id = f"{job_id}__p{idx:02d}_{part_code[:26]}"

            if rep["kind"] == "profile":
                dims = rep["dims"]
                params = {
                    "ALTURA_PERFIL": ParametroNombrado(nombre="ALTURA_PERFIL", valor=dims["H"], unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.98, descripcion=f"Altura nominal {pk}"),
                    "ANCHO_ALA": ParametroNombrado(nombre="ANCHO_ALA", valor=dims["B"], unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.96, descripcion=f"Ancho de ala {pk}"),
                    "ESPESOR_ALMA": ParametroNombrado(nombre="ESPESOR_ALMA", valor=dims["TW"], unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.96, descripcion="Espesor de alma"),
                    "ESPESOR_ALA": ParametroNombrado(nombre="ESPESOR_ALA", valor=dims["TF"], unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.96, descripcion="Espesor de ala"),
                    "RADIO_ACUERDO": ParametroNombrado(nombre="RADIO_ACUERDO", valor=dims["R"], unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.94, descripcion="Radio de acuerdo"),
                    "LARGO_MIEMBRO": ParametroNombrado(nombre="LARGO_MIEMBRO", valor=avg_len, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.96, descripcion="Longitud real reconstruida en el conjunto"),
                    "CANTIDAD_CAJON": ParametroNombrado(nombre="CANTIDAD_CAJON", valor=1.0, unidad="ud", origen=OrigenDato.COTAS_PLANO, confianza=0.98, descripcion="Perfil simple"),
                }
                if rep.get("subtipo") == "perfil_curvo_barrido" and rep.get("trayectoria_curva"):
                    seg_dicts = [s.model_dump() for s in rep["trayectoria_curva"]]
                    ops = [
                        OperacionParametrica(
                            id="op_01_barrido_curvo",
                            tipo=TipoOperacion.BARRIDO,
                            comando_mcp="solid.sweep",
                            descripcion=f"Barrer perfil curvo {pk} (H={dims['H']}, B={dims['B']} mm) a lo largo de trayectoria L={int(avg_len)} mm",
                            plano_o_cara="XY",
                            parametros={"trayectoria_curva": seg_dicts, "subtipo_seccion": "viga_estructural_i"},
                        )
                    ]
                    enfoque = "perfil_curvo_barrido"
                    cmds = ["sketch.create", "sketch.line", "sketch.arc.three_point", "solid.sweep", "material.assign"]
                else:
                    ops = [
                        OperacionParametrica(
                            id="op_01_seccion_perfil",
                            tipo=TipoOperacion.MIEMBRO_ESTRUCTURAL,
                            comando_mcp="frame.member",
                            descripcion=f"Generar perfil {pk} (H={dims['H']}, B={dims['B']} mm) L={int(avg_len)} mm × {qty} ud",
                            plano_o_cara="XY",
                            parametros={"height": "ALTURA_PERFIL", "width": "ANCHO_ALA", "web": "ESPESOR_ALMA", "flange": "ESPESOR_ALA", "length": "LARGO_MIEMBRO"},
                        )
                    ]
                    enfoque = "perfil_estructural_normalizado"
                    cmds = ["sketch.create", "sketch.line", "solid.extrude", "material.assign"]
                que_viendo = f"Perfil estructural '{nombre_final}' ({pk}, H={dims['H']}×B={dims['B']} mm, L={int(avg_len)} mm, cantidad={qty} ud) posicionado en 3D."
                material = "Acero Estructural S275JR"
            else:
                pl_l, pl_w, pl_t, n_h, d_h = rep["plate_dims"]
                paso_x = round(max(40.0, pl_l * 0.68), 1)
                paso_y = round(max(40.0, pl_w * 0.68), 1)
                params = {
                    "LARGO_PLACA": ParametroNombrado(nombre="LARGO_PLACA", valor=pl_l, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.97, descripcion="Largo de placa"),
                    "ANCHO_PLACA": ParametroNombrado(nombre="ANCHO_PLACA", valor=pl_w, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.97, descripcion="Ancho de placa"),
                    "ESPESOR_PLACA": ParametroNombrado(nombre="ESPESOR_PLACA", valor=pl_t, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.98, descripcion="Espesor de placa"),
                    "N_AGUJEROS": ParametroNombrado(nombre="N_AGUJEROS", valor=float(n_h), unidad="ud", origen=OrigenDato.COTAS_PLANO, confianza=0.92, descripcion="Perforaciones de anclaje"),
                    "DIA_AGUJERO": ParametroNombrado(nombre="DIA_AGUJERO", valor=d_h, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.92, descripcion="Diámetro de taladro"),
                    "PASO_X": ParametroNombrado(nombre="PASO_X", valor=paso_x, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.90, descripcion="Paso X"),
                    "PASO_Y": ParametroNombrado(nombre="PASO_Y", valor=paso_y, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.90, descripcion="Paso Y"),
                }
                ops = [
                    OperacionParametrica(
                        id="op_01_placa",
                        tipo=TipoOperacion.EXTRUSION,
                        comando_mcp="solid.extrude",
                        descripcion=f"Extruir placa {int(pl_l)}×{int(pl_w)}×{int(pl_t)} mm × {qty} ud",
                        plano_o_cara="XY",
                        parametros={"length": "LARGO_PLACA", "width": "ANCHO_PLACA", "distance": "ESPESOR_PLACA"},
                    )
                ]
                que_viendo = f"Placa estructural '{nombre_final}' ({int(pl_l)}×{int(pl_w)}×{int(pl_t)} mm, cantidad={qty} ud) posicionada en 3D."
                material = "Acero Estructural S275JR"
                enfoque = "placa_perforada_anclaje"
                cmds = ["sketch.create", "sketch.rectangle.two_point", "sketch.circle.center", "solid.extrude", "material.assign"]

            el_obj = ElementoDetectado(
                codigo=part_code,
                nombre=nombre_final,
                familia_pieza=rep["familia"],
                subtipo_pieza=rep["subtipo"],
                enfoque_modelado=enfoque,
                que_estoy_viendo=que_viendo,
                material_nombre=material,
                parametros=params,
                operaciones=ops,
                comandos_clave=cmds,
                textos_contexto=[it["zone"] for it in items[:6]],
                cotas_locales=[avg_len],
                cantidad_detectada=qty,
                marca_cliente=marca,
            )
            elementos_out.append(el_obj)

            metrics = estimate_part_engineering(
                rep["familia"],
                rep["subtipo"],
                material,
                params,
                qty,
                largo_override=avg_len if rep["kind"] == "profile" else None,
            )
            piezas_cat.append(PiezaCatalogo(
                numero=idx,
                part_code=part_code,
                sub_job_id=sub_job_id,
                marca_cliente=marca,
                nombre_base=pk,
                nombre_con_cantidad=nombre_final,
                cantidad=qty,
                familia_pieza=rep["familia"],
                subtipo_pieza=rep["subtipo"],
                material=material,
                que_estoy_viendo=que_viendo,
                observaciones="; ".join(it["zone"] for it in items[:3]) + (f" (+{qty - 3} más)" if qty > 3 else ""),
                confianza=0.94,
                **metrics,
            ))

            for it in items:
                inst_c += 1
                instancias.append(InstanciaEnsamblaje(
                    instance_id=f"inst_{inst_c:03d}",
                    part_code=part_code,
                    nombre_pieza=nombre_final,
                    marca_cliente=marca,
                    posicion_mm=[round(float(v), 1) for v in it["p1"]],
                    punto_fin_mm=[round(float(v), 1) for v in it["p2"]] if it.get("p2") else None,
                    rotacion_deg=[round(float(v), 1) for v in (it.get("rot") or [0.0, 0.0, 0.0])],
                    angulo_perfil_deg=float(it.get("angulo_perfil") or 0.0),
                    longitud_mm=round(float(it.get("longitud") or 0.0), 1) if it.get("longitud") else None,
                    trayectoria_curva=it.get("trayectoria_curva") or [],
                    zona_o_eje=it["zone"],
                    modo_ubicacion="reconstruida_vistas",
                    confianza=0.94,
                ))

        all_pts = []
        for ins in instancias:
            all_pts.append(ins.posicion_mm)
            if ins.punto_fin_mm:
                all_pts.append(ins.punto_fin_mm)
            for seg in ins.trayectoria_curva:
                all_pts.append(seg.inicio_mm)
                all_pts.append(seg.fin_mm)
                if seg.punto_medio_mm:
                    all_pts.append(seg.punto_medio_mm)

        bbox = {}
        if all_pts:
            xs = [p[0] for p in all_pts]
            ys = [p[1] for p in all_pts]
            zs = [p[2] for p in all_pts]
            bbox = {
                "x": round(max(xs) - min(xs), 1),
                "y": round(max(ys) - min(ys), 1),
                "z": round(max(zs) - min(zs), 1),
            }

        clasif = classify_project(evidencia, elementos_out, archivo_origen, project_summary)
        peso_tot = round(sum((p.peso_total_kg or 0.0) for p in piezas_cat), 2)
        layout = AssemblyLayout(
            job_id=job_id,
            archivo_origen=archivo_origen,
            clasificacion=clasif,
            modo_ensamblaje=modo_ensamblaje,
            total_piezas_unicas=len(piezas_cat),
            total_instancias=len(instancias),
            peso_total_estimado_kg=peso_tot,
            bounding_box_mm=bbox,
            piezas=piezas_cat,
            instancias=instancias,
            notas_ensamblaje=notas,
        )
        return layout, elementos_out

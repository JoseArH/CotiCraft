from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
from ..models.percepcion import PercepcionResult


@dataclass
class ElementoDetectado:
    """Cápsula autocontenida de una pieza individual descubierta dentro de un plano multi-pieza."""
    codigo: str
    nombre: str
    familia_pieza: str
    subtipo_pieza: str
    enfoque_modelado: str
    que_estoy_viendo: str
    material_nombre: str
    parametros: Dict[str, ParametroNombrado] = field(default_factory=dict)
    operaciones: List[OperacionParametrica] = field(default_factory=list)
    comandos_clave: List[str] = field(default_factory=list)
    textos_contexto: List[str] = field(default_factory=list)
    cotas_locales: List[float] = field(default_factory=list)
    cantidad_detectada: int = 1
    marca_cliente: Optional[str] = None


class DescomponedorAgent:
    """
    Agente Descomponedor Multi-Pieza (Gravity v3):
    Analiza la evidencia extraída de un archivo (DWG, DXF, PDF o imagen) agrupando textos y cotas
    por vecindad de creación (handles CAD) o proximidad espacial, para descubrir si el archivo
    contiene un conjunto de múltiples piezas constructivas y generar una cápsula ModelSpec independiente
    para cada elemento (optimizado para IAs gratuitas mediante micro-contextos acotados).
    """

    @staticmethod
    def _ordered_stream(
        evidencia: EvidenciaResult,
        percepcion: Optional[PercepcionResult] = None,
    ) -> List[Tuple[int, str, str]]:
        """Retorna [(idx, texto, origen_capa)] preservando el orden de handles/creación del plano."""
        items: List[Tuple[int, str, str]] = []
        for idx, t in enumerate(evidencia.textos or []):
            txt = (t.texto or "").strip()
            if txt:
                items.append((idx, txt, t.capa or "0"))
        if percepcion:
            base = len(items)
            for j, c in enumerate(percepcion.cotas or []):
                raw = (c.texto_crudo or str(c.valor_numerico)).strip()
                if raw:
                    items.append((base + j, raw, "PERCEPCION_COTA"))
            for k, n in enumerate(percepcion.simbolos_y_notas or []):
                if n.texto:
                    items.append((base + 1000 + k, n.texto.strip(), "PERCEPCION_NOTA"))
        return items

    @staticmethod
    def _local_numbers(stream: List[Tuple[int, str, str]], center_idx: int, radius: int = 20) -> List[float]:
        nums: List[float] = []
        lo = max(0, center_idx - radius)
        hi = min(len(stream), center_idx + radius + 1)
        for _, txt, _ in stream[lo:hi]:
            clean = txt.replace(",", ".").strip()
            if re.fullmatch(r"\d+(?:\.\d+)?", clean):
                try:
                    v = float(clean)
                    if v > 0:
                        nums.append(v)
                except Exception:
                    pass
        return nums

    @staticmethod
    def _local_texts(stream: List[Tuple[int, str, str]], center_idx: int, radius: int = 18) -> List[str]:
        lo = max(0, center_idx - radius)
        hi = min(len(stream), center_idx + radius + 1)
        return [txt for _, txt, _ in stream[lo:hi] if not re.fullmatch(r"[\d.,+-]+", txt.strip())]

    @staticmethod
    def _solve_symmetric_hole_chain(span: float, local_nums: List[float]) -> Tuple[float, float]:
        """
        Resuelve de forma general la ecuación de cadena de cotas simétrica en una placa:
        2 * margen + paso = span.
        Si no se encuentra en las cotas locales, aplica proporción estándar de ingeniería (margen = 0.16 * span).
        """
        candidates = sorted(set(v for v in local_nums if 5.0 <= v < span))
        for m in candidates:
            for p in candidates:
                if abs(2.0 * m + p - span) <= 1.5 and p >= m:
                    return round(p, 2), round(m, 2)
        margin = round(max(15.0, min(50.0, span * 0.16)), 1)
        pitch = round(max(20.0, span - 2.0 * margin), 1)
        return pitch, margin

    @staticmethod
    def _standard_profile_dims(kind_code: str, h_nominal: float, w_override: Optional[float] = None, t_override: Optional[float] = None) -> Dict[str, float]:
        """Calcula las dimensiones normalizadas de sección transversal (H, B, tw, tf, R) para cualquier perfil europeo/métrico."""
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

    def decompose(
        self,
        evidencia: EvidenciaResult,
        percepcion: Optional[PercepcionResult] = None,
        user_specs: str = "",
    ) -> List[ElementoDetectado]:
        """
        Extrae todas las piezas constructivas distintas presentes en el plano.
        Retorna una lista vacía o de 1 elemento si es un plano mono-pieza convencional,
        o >= 2 elementos cuando detecta un plano de conjunto / multi-detalle.
        """
        # Si ya es una pieza única con perfil continuo de chapa plegada/nervada, no fragmentar
        topo = evidencia.reconstruccion_topologica
        if topo and topo.detectada and topo.tipo_geometria_3d == "perfil_chapa_plegada_nervada":
            return []

        stream = self._ordered_stream(evidencia, percepcion)
        if not stream:
            return []

        elementos: List[ElementoDetectado] = []
        seen_plates: Dict[Tuple[int, int, int], ElementoDetectado] = {}
        seen_profiles: Dict[str, ElementoDetectado] = {}
        has_tread = False
        has_anchor_bolt = False

        # ------------------------------------------------------------------
        # 1) Detección General de Placas, Placas Base y Chapas Cortadas (A x B x T, A x B, PL<T>*<W>)
        # ------------------------------------------------------------------
        plate_3d_re = re.compile(
            r"(?:(placa|chapa|cartela|pletina)[^\d]{0,25})?\b(\d{2,4})\s*[xX×*]\s*(\d{2,4})\s*[xX×*]\s*(\d{1,3})\b",
            re.IGNORECASE,
        )
        plate_2d_re = re.compile(
            r"\b(placa|chapa|cartela|pletina)\s*(?:de\s*)?(\d{2,4})\s*[xX×*]\s*(\d{2,4})(?!\s*[xX×*]\s*\d)",
            re.IGNORECASE,
        )
        plate_pl_re = re.compile(
            r"\bPL\s*(\d{1,3}(?:[.,]\d+)?)\s*[*xX×]\s*(\d{2,4})(?:\s*[*xX×]\s*(\d{2,4}))?\b",
            re.IGNORECASE,
        )
        non_plate_rebar_re = re.compile(
            r"\b(armadura|malla|mallazo|electrosold|forjado|recubrimiento|solape|hormig[oó]n)\b",
            re.IGNORECASE,
        )

        for idx, txt, _ in stream:
            if non_plate_rebar_re.search(txt):
                continue
            mpl = plate_pl_re.search(txt)
            m3 = None if mpl else plate_3d_re.search(txt)
            m2 = None if (mpl or m3) else plate_2d_re.search(txt)
            if not mpl and not m3 and not m2:
                continue

            local_nums = self._local_numbers(stream, idx, radius=22)
            local_txts = self._local_texts(stream, idx, radius=18)
            joined_local = " | ".join(local_txts)

            if mpl:
                d3 = float(mpl.group(1).replace(",", "."))
                d1 = float(mpl.group(2))
                d2 = float(mpl.group(3)) if mpl.group(3) else d1
            elif m3:
                d1, d2, d3 = float(m3.group(2)), float(m3.group(3)), float(m3.group(4))
            else:
                d1, d2 = float(m2.group(2)), float(m2.group(3))
                # Buscar espesor explícito en ventana local (ej. 'Espesor placa base: 10 mm' o 'e=15 mm')
                m_thk = re.search(r"(?:espesor|e\s*=)[^\d]{0,15}(\d{1,2}(?:[.,]\d+)?)", joined_local, re.IGNORECASE)
                if m_thk:
                    d3 = float(m_thk.group(1).replace(",", "."))
                else:
                    small_thks = [v for v in local_nums if 4.0 <= v <= 30.0]
                    d3 = small_thks[0] if small_thks else 10.0

            dims_sorted = sorted([d1, d2], reverse=True)
            largo, ancho, espesor = dims_sorted[0], dims_sorted[1], min(d3, dims_sorted[1])
            sig = (int(round(largo)), int(round(ancho)), int(round(espesor)))
            if largo < 40 or ancho < 40:
                continue
            if sig in seen_plates:
                seen_plates[sig].cantidad_detectada += 1
                continue
            if m2 and any(p[0] == sig[0] and p[1] == sig[1] for p in seen_plates):
                for pk_sig, pel in seen_plates.items():
                    if pk_sig[0] == sig[0] and pk_sig[1] == sig[1]:
                        pel.cantidad_detectada += 1
                        break
                continue

            # Detectar pernos/taladros en la ventana local
            n_holes = 0 if "rigidizador" in (txt + " " + joined_local).lower() else 4
            hole_dia = 18.0
            m_bolts = re.search(
                r"(?:pernos\s*=\s*(\d+))?\s*(?:Ø|ø|%%c|M[-\s]?)(\d{1,2})\b",
                joined_local,
                re.IGNORECASE,
            )
            if m_bolts and n_holes > 0:
                if m_bolts.group(1):
                    n_holes = int(m_bolts.group(1))
                bolt_d = float(m_bolts.group(2))
                hole_dia = bolt_d + 2.0 if bolt_d >= 10 else max(6.0, bolt_d)

            paso_x, margen_x = self._solve_symmetric_hole_chain(largo, local_nums)
            paso_y, margen_y = self._solve_symmetric_hole_chain(ancho, local_nums)

            mat_match = re.search(r"\(\s*(A[- ]?\d+|S\d{3}[A-Z]*)\s*\)", txt + " " + joined_local, re.IGNORECASE)
            mat_name = f"Acero Estructural {mat_match.group(1).upper()}" if mat_match else "Acero Estructural S275 / A42"

            is_base = any(k in (txt + " " + joined_local).lower() for k in ("placa base", "anclaje", "perno", "hilti"))
            is_stiff = "rigidizador" in (txt + " " + joined_local).lower()
            if mpl:
                nombre_p = f"PL{int(espesor)}x{int(largo)}" if int(largo) == int(ancho) else f"PL{int(espesor)}x{int(largo)}x{int(ancho)}"
            else:
                label_prefix = "Rigidizador" if is_stiff else ("Placa Base" if is_base else "Placa Estructural")
                nombre_p = f"{label_prefix} {int(largo)}x{int(ancho)}x{int(espesor)}"
            codigo_p = f"placa_{int(largo)}x{int(ancho)}x{int(espesor)}"

            # Cantidad explícita si viene escrita tipo "4x PL20*300" o "CANT: 6"
            qty_init = 1
            m_qty = re.search(r"(?:cant(?:idad)?\.?\s*[:=]?\s*(\d{1,3})\b|\b(\d{1,2})\s*(?:uds?|pzas?|unid)\b)", txt + " " + joined_local, re.I)
            if m_qty:
                q_cand = int(m_qty.group(1) or m_qty.group(2))
                if 1 <= q_cand <= 200:
                    qty_init = q_cand

            params = {
                "LARGO_PLACA": ParametroNombrado(nombre="LARGO_PLACA", valor=largo, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.98, descripcion="Longitud mayor de la placa"),
                "ANCHO_PLACA": ParametroNombrado(nombre="ANCHO_PLACA", valor=ancho, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.98, descripcion="Ancho de la placa"),
                "ESPESOR_PLACA": ParametroNombrado(nombre="ESPESOR_PLACA", valor=espesor, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.98, descripcion="Espesor de la placa"),
                "N_AGUJEROS": ParametroNombrado(nombre="N_AGUJEROS", valor=float(n_holes), unidad="ud", origen=OrigenDato.COTAS_PLANO, confianza=0.95, descripcion="Número de perforaciones para pernos de anclaje"),
                "DIA_AGUJERO": ParametroNombrado(nombre="DIA_AGUJERO", valor=hole_dia, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.95, descripcion="Diámetro de taladros de anclaje"),
                "PASO_X": ParametroNombrado(nombre="PASO_X", valor=paso_x, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.95, descripcion="Separación entre centros de agujeros en eje X"),
                "PASO_Y": ParametroNombrado(nombre="PASO_Y", valor=paso_y, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.95, descripcion="Separación entre centros de agujeros en eje Y"),
                "MARGEN_X": ParametroNombrado(nombre="MARGEN_X", valor=margen_x, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.95, descripcion="Distancia del centro de agujero al borde en X"),
                "MARGEN_Y": ParametroNombrado(nombre="MARGEN_Y", valor=margen_y, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.95, descripcion="Distancia del centro de agujero al borde en Y"),
            }
            ops = [
                OperacionParametrica(
                    id="op_01_croquis_placa_perforada",
                    tipo=TipoOperacion.EXTRUSION,
                    comando_mcp="sketch.rectangle.two_point",
                    descripcion=f"Croquizar placa de {int(largo)}×{int(ancho)} mm con {n_holes} perforaciones Ø{hole_dia} mm (paso {paso_x}×{paso_y} mm)",
                    plano_o_cara="XY",
                    parametros={"length": "LARGO_PLACA", "width": "ANCHO_PLACA", "holes": "N_AGUJEROS", "hole_d": "DIA_AGUJERO"},
                ),
                OperacionParametrica(
                    id="op_02_extruir_placa",
                    tipo=TipoOperacion.EXTRUSION,
                    comando_mcp="solid.extrude",
                    descripcion=f"Extruir placa de acero con espesor {espesor} mm",
                    plano_o_cara="XY",
                    parametros={"distance": "ESPESOR_PLACA", "operation": "new", "direction": "positive"},
                ),
            ]
            el_plate = ElementoDetectado(
                codigo=codigo_p,
                nombre=nombre_p,
                familia_pieza="solido_mecanizado",
                subtipo_pieza="placa_perforada",
                enfoque_modelado="placa_perforada_anclaje",
                que_estoy_viendo=(
                    f"Estoy viendo una '{nombre_p}' ({mat_name}) con {n_holes} perforaciones pasantes Ø{hole_dia} mm "
                    f"distribuidas con paso {paso_x}×{paso_y} mm (márgenes al borde {margen_x} y {margen_y} mm)."
                ),
                material_nombre=mat_name,
                parametros=params,
                operaciones=ops,
                comandos_clave=["sketch.create", "sketch.rectangle.two_point", "sketch.circle.center", "solid.extrude"],
                textos_contexto=local_txts[:10],
                cotas_locales=local_nums[:12],
                cantidad_detectada=qty_init,
            )
            seen_plates[sig] = el_plate
            elementos.append(el_plate)

        # ------------------------------------------------------------------
        # 2) Detección General de Perfiles Estructurales (UPN, 2UPN, IPE, IPN, HEB, HEA, L)
        # ------------------------------------------------------------------
        prof_re = re.compile(
            r"\b(?:(\d)\s*[xX×]?\s*)?(UPN|IPN|IPE|HEB|HEA|PFC)\s*[-\s]?\s*(\d{2,3})\b",
            re.IGNORECASE,
        )
        ang_re = re.compile(
            r"\bL[-\s]*(\d{2,3})\s*[xX×*]\s*(\d{1,2}(?:[.,]\d+)?)\b",
            re.IGNORECASE,
        )

        for idx, txt, _ in stream:
            mp = prof_re.search(txt)
            ma = None if mp else ang_re.search(txt)
            if not mp and not ma:
                continue

            local_nums = self._local_numbers(stream, idx, radius=20)
            local_txts = self._local_texts(stream, idx, radius=14)

            if mp:
                mult = int(mp.group(1)) if mp.group(1) else 1
                p_family = mp.group(2).upper()
                h_val = float(mp.group(3))
                norm_key = f"{mult if mult > 1 else ''}{p_family}-{int(h_val)}"
                if norm_key in seen_profiles:
                    seen_profiles[norm_key].cantidad_detectada += 1
                    continue
                dims = self._standard_profile_dims(p_family, h_val)
                long_candidates = [v for v in local_nums if 400.0 <= v <= 8000.0]
                largo_m = long_candidates[0] if long_candidates else 1200.0
                subtipo_p = "doble_canal_estructural" if mult == 2 else ("canal_estructural_c" if p_family in ("UPN", "PFC") else "viga_estructural_i")
                nombre_p = norm_key
            else:
                h_val = float(ma.group(1))
                t_val = float(ma.group(2).replace(",", "."))
                norm_key = f"L-{int(h_val)}x{int(t_val)}"
                if norm_key in seen_profiles:
                    seen_profiles[norm_key].cantidad_detectada += 1
                    continue
                mult = 1
                p_family = "L"
                dims = self._standard_profile_dims("L", h_val, h_val, t_val)
                long_candidates = [v for v in local_nums if 150.0 <= v <= 3000.0]
                largo_m = long_candidates[0] if long_candidates else 1000.0
                subtipo_p = "angulo_estructural_l"
                nombre_p = norm_key

            params = {
                "ALTURA_PERFIL": ParametroNombrado(nombre="ALTURA_PERFIL", valor=dims["H"], unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.98, descripcion=f"Altura nominal del perfil {norm_key}"),
                "ANCHO_ALA": ParametroNombrado(nombre="ANCHO_ALA", valor=dims["B"], unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.96, descripcion=f"Ancho de ala del perfil {norm_key}"),
                "ESPESOR_ALMA": ParametroNombrado(nombre="ESPESOR_ALMA", valor=dims["TW"], unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.96, descripcion="Espesor de alma"),
                "ESPESOR_ALA": ParametroNombrado(nombre="ESPESOR_ALA", valor=dims["TF"], unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.96, descripcion="Espesor de ala"),
                "RADIO_ACUERDO": ParametroNombrado(nombre="RADIO_ACUERDO", valor=dims["R"], unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.94, descripcion="Radio de acuerdo interior"),
                "LARGO_MIEMBRO": ParametroNombrado(nombre="LARGO_MIEMBRO", valor=largo_m, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.95, descripcion="Longitud del tramo estructural"),
                "CANTIDAD_CAJON": ParametroNombrado(nombre="CANTIDAD_CAJON", valor=float(mult), unidad="ud", origen=OrigenDato.COTAS_PLANO, confianza=0.98, descripcion="Número de perfiles acoplados (1=simple, 2=cajón doble)"),
            }
            ops = [
                OperacionParametrica(
                    id="op_01_seccion_perfil",
                    tipo=TipoOperacion.MIEMBRO_ESTRUCTURAL,
                    comando_mcp="frame.member",
                    descripcion=f"Generar miembro estructural {norm_key} (H={dims['H']}, B={dims['B']}, tw={dims['TW']}, tf={dims['TF']} mm) de longitud {largo_m} mm",
                    plano_o_cara="XY",
                    parametros={"height": "ALTURA_PERFIL", "width": "ANCHO_ALA", "web": "ESPESOR_ALMA", "flange": "ESPESOR_ALA", "length": "LARGO_MIEMBRO"},
                )
            ]
            el_prof = ElementoDetectado(
                codigo=f"perfil_{norm_key.lower().replace('-', '_')}",
                nombre=nombre_p,
                familia_pieza="perfil_estructural",
                subtipo_pieza=subtipo_p,
                enfoque_modelado="perfil_estructural_normalizado",
                que_estoy_viendo=(
                    f"Estoy viendo un miembro estructural normalizado '{norm_key}' (H={dims['H']} mm, B={dims['B']} mm, "
                    f"e_alma={dims['TW']} mm, e_ala={dims['TF']} mm, longitud representativa L={largo_m} mm)."
                ),
                material_nombre="Acero Estructural S275JR",
                parametros=params,
                operaciones=ops,
                comandos_clave=["sketch.create", "sketch.line", "frame.member", "solid.extrude"],
                textos_contexto=local_txts[:8],
                cotas_locales=local_nums[:10],
                cantidad_detectada=1,
            )
            seen_profiles[norm_key] = el_prof
            elementos.append(el_prof)

        # ------------------------------------------------------------------
        # 3) Detección General de Peldaño / Bandeja de Chapa con Faldones y Perforaciones
        # ------------------------------------------------------------------
        for idx, txt, _ in stream:
            if has_tread:
                break
            low = txt.lower()
            if any(k in low for k in ("chapa lisa e=", "peldaño", "peldano")):
                local_nums = self._local_numbers(stream, idx, radius=14)
                local_txts = self._local_texts(stream, idx, radius=14)
                joined_local = " | ".join(local_txts)

                m_thk = re.search(r"(?:chapa|espesor)[^|]{0,25}e\s*=\s*(\d+(?:[.,]\d+)?)\s*mm", joined_local, re.IGNORECASE)
                if not m_thk:
                    m_thk = re.search(r"(?<!soldadura\s)e\s*=\s*(\d+(?:[.,]\d+)?)\s*mm", txt, re.IGNORECASE)
                espesor_p = float(m_thk.group(1).replace(",", ".")) if m_thk else 6.0

                all_step_nums = self._local_numbers(stream, idx, radius=30)
                w_cands = [v for v in all_step_nums if 700.0 <= v <= 1250.0]
                ancho_tot = w_cands[0] if w_cands else 1000.0

                huella_cands = [v for v in local_nums if 240.0 <= v <= 310.0]
                huella = huella_cands[-1] if huella_cands else 270.0

                lat_cands = [v for v in local_nums if 90.0 <= v <= 185.0]
                alto_lat = lat_cands[0] if lat_cands else 115.0

                m_scr = re.search(r"M[-\s]?(\d{1,2})\b", joined_local, re.IGNORECASE)
                hole_d = (float(m_scr.group(1)) + 1.0) if m_scr else 13.0

                has_tread = True
                params = {
                    "ANCHO_PELDANO": ParametroNombrado(nombre="ANCHO_PELDANO", valor=ancho_tot, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.96, descripcion="Ancho libre longitudinal del peldaño"),
                    "HUELLA": ParametroNombrado(nombre="HUELLA", valor=huella, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.97, descripcion="Profundidad de huella de pisada"),
                    "ALTO_FALDON": ParametroNombrado(nombre="ALTO_FALDON", valor=alto_lat, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.95, descripcion="Altura de cartela/faldón lateral de fijación"),
                    "T": ParametroNombrado(nombre="T", valor=espesor_p, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.98, descripcion="Espesor de chapa del peldaño"),
                    "DIA_AGUJERO": ParametroNombrado(nombre="DIA_AGUJERO", valor=hole_d, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.95, descripcion="Diámetro de agujeros para tornillos laterales"),
                }
                ops = [
                    OperacionParametrica(
                        id="op_01_reglas_chapa_peldano",
                        tipo=TipoOperacion.REGLA_CHAPA,
                        comando_mcp="sheet.manage_rules",
                        descripcion=f"Configurar chapa e={espesor_p} mm para peldaño plegado",
                        plano_o_cara="GLOBAL",
                        parametros={"name": "ChapaPeldano", "thickness": "T", "bend_radius": "T", "k_factor": 0.44},
                    ),
                    OperacionParametrica(
                        id="op_02_cuerpo_peldano",
                        tipo=TipoOperacion.EXTRUSION,
                        comando_mcp="solid.extrude",
                        descripcion=f"Modelar huella superior ({ancho_tot}×{huella}×{espesor_p} mm) con faldones/angulares laterales de {alto_lat} mm y taladros Ø{hole_d} mm",
                        plano_o_cara="XY",
                        parametros={"width": "ANCHO_PELDANO", "tread": "HUELLA", "flange_h": "ALTO_FALDON", "thickness": "T"},
                    ),
                ]
                elementos.append(
                    ElementoDetectado(
                        codigo="peldano_chapa_estructural",
                        nombre=f"Peldaño Metálico {int(ancho_tot)}×{int(huella)} mm (e={espesor_p} mm)",
                        familia_pieza="chapa_metalica",
                        subtipo_pieza="peldano_plegado",
                        enfoque_modelado="peldano_chapa_con_cartelas",
                        que_estoy_viendo=(
                            f"Estoy viendo un Peldaño Metálico de chapa lisa e={espesor_p} mm (ancho {ancho_tot} mm, "
                            f"huella {huella} mm, faldones laterales de fijación de {alto_lat} mm con agujeros Ø{hole_d} mm)."
                        ),
                        material_nombre="Acero con revestimiento epoxi antideslizante",
                        parametros=params,
                        operaciones=ops,
                        comandos_clave=["sheet.manage_rules", "sketch.create", "solid.extrude", "solid.hole"],
                        textos_contexto=local_txts[:10],
                        cotas_locales=local_nums[:10],
                    )
                )

        # ------------------------------------------------------------------
        # 4) Detección General de Perno de Anclaje en Gancho / Corrugado
        # ------------------------------------------------------------------
        for idx, txt, _ in stream:
            if has_anchor_bolt:
                break
            m_perno = re.search(
                r"perno[s]?(?:\s+de\s+anclaje)?\s*[:=]?\s*(?:\d+\s*)?(?:Ø|ø|%%c|D\.?)\s*(\d{1,2})\s*(?:mm)?\b",
                txt,
                re.IGNORECASE,
            )
            is_title_perno = "perno de anclaje" in txt.lower()
            if m_perno or is_title_perno:
                fwd_slice = stream[max(0, idx - 2) : min(len(stream), idx + 28)]
                if m_perno:
                    dia_p = float(m_perno.group(1))
                else:
                    joined_fwd = " | ".join(t_i for _, t_i, _ in fwd_slice)
                    m_d = re.search(r"(?:Ø|ø|%%c|D\.?)\s*(\d{1,2})\b", joined_fwd, re.IGNORECASE)
                    if not m_d:
                        continue
                    dia_p = float(m_d.group(1))
                local_nums = []
                local_txts = []
                for _, t_item, _ in fwd_slice:
                    c_item = t_item.replace(",", ".").strip()
                    if re.fullmatch(r"\d+(?:\.\d+)?", c_item):
                        local_nums.append(float(c_item))
                    else:
                        local_txts.append(t_item)

                shank_cands = [v for v in local_nums if 180.0 <= v <= 600.0 and v not in (200.0, 250.0, 350.0)]
                largo_v = shank_cands[0] if shank_cands else 300.0
                hook_cands = [v for v in local_nums if 60.0 <= v <= 120.0]
                largo_h = hook_cands[0] if hook_cands else 100.0
                rad_cands = [v for v in local_nums if 24.0 <= v <= 38.0]
                rad_c = rad_cands[0] if rad_cands else 32.0

                has_anchor_bolt = True
                params = {
                    "OD": ParametroNombrado(nombre="OD", valor=dia_p, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.98, descripcion="Diámetro nominal de la barra/perno de anclaje"),
                    "TRAMO_Y": ParametroNombrado(nombre="TRAMO_Y", valor=largo_v, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.95, descripcion="Longitud del vástago recto vertical"),
                    "TRAMO_X": ParametroNombrado(nombre="TRAMO_X", valor=largo_h, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.95, descripcion="Longitud de la patilla/gancho de anclaje a 90°"),
                    "R_CURVA": ParametroNombrado(nombre="R_CURVA", valor=rad_c, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.94, descripcion="Radio de doblado del gancho del perno"),
                    "WALL": ParametroNombrado(nombre="WALL", valor=round(dia_p / 2.0, 2), unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.98, descripcion="Barra maciza"),
                }
                ops = [
                    OperacionParametrica(
                        id="op_01_trayectoria_perno",
                        tipo=TipoOperacion.TUBERIA,
                        comando_mcp="solid.pipe",
                        descripcion=f"Generar perno de anclaje en gancho Ø{int(dia_p)} mm (vástago {int(largo_v)} mm, patilla {int(largo_h)} mm, radio {int(rad_c)} mm)",
                        plano_o_cara="XY",
                        parametros={"diameter": "OD", "tramo_y": "TRAMO_Y", "tramo_x": "TRAMO_X", "radius": "R_CURVA"},
                    )
                ]
                elementos.append(
                    ElementoDetectado(
                        codigo=f"perno_anclaje_d{int(dia_p)}",
                        nombre=f"Perno de Anclaje Corrugado Ø{int(dia_p)} mm ({int(largo_v)}×{int(largo_h)} mm)",
                        familia_pieza="tuberia_conducto",
                        subtipo_pieza="perno_anclaje",
                        enfoque_modelado="barra_acodada_pipe",
                        que_estoy_viendo=(
                            f"Estoy viendo un Perno de Anclaje Corrugado Ø{int(dia_p)} mm con vástago recto de {int(largo_v)} mm, "
                            f"patilla inferior acodada a 90° de {int(largo_h)} mm y radio de curvatura R={int(rad_c)} mm."
                        ),
                        material_nombre="Acero Corrugado AEH-500",
                        parametros=params,
                        operaciones=ops,
                        comandos_clave=["sketch.create", "sketch.line", "sketch.fillet", "solid.pipe"],
                        textos_contexto=local_txts[:8],
                        cotas_locales=local_nums[:10],
                    )
                )

        # ------------------------------------------------------------------
        # 5) Detección General de Paneles de Chapa Metálica (Gabinetes/Cerramientos) y Tableros de Carpintería
        # ------------------------------------------------------------------
        panel_role_re = re.compile(
            r"\b(?:(\d{1,2})\s*[xX×]\s*)?(base|techo|tapa|lateral|costado|fondo|trasera|puerta|frontal|bandeja|estante|tablero|cubierta)\b",
            re.IGNORECASE,
        )
        seen_panels: Dict[str, ElementoDetectado] = {}
        for idx, txt, _ in stream:
            m_pan = panel_role_re.search(txt)
            if not m_pan:
                continue
            # Evitar falsos positivos si el texto es de norma de hormigón/cimentación o placa base estructural ya capturada
            low_txt = txt.lower()
            if any(k in low_txt for k in ("placa base", "hormig", "zapata", "recubrimiento", "solape", "armadura")):
                continue
            role_raw = m_pan.group(2).capitalize()
            m_dim = re.search(
                r"\b(\d{2,4})\s*[xX×*]\s*(\d{2,4})(?:\s*[xX×*]\s*(\d{1,2}(?:[.,]\d+)?))?\b",
                txt,
            )
            local_txts = self._local_texts(stream, idx, radius=10)
            joined_local = " | ".join(local_txts)
            if not m_dim:
                m_dim = re.search(
                    r"\b(\d{2,4})\s*[xX×*]\s*(\d{2,4})(?:\s*[xX×*]\s*(\d{1,2}(?:[.,]\d+)?))?\b",
                    joined_local,
                )
            if not m_dim:
                continue

            d1, d2 = float(m_dim.group(1)), float(m_dim.group(2))
            largo_p, ancho_p = max(d1, d2), min(d1, d2)
            if largo_p < 50.0 or ancho_p < 40.0:
                continue

            is_wood = any(k in (low_txt + " " + joined_local.lower()) for k in ("mdf", "melamina", "madera", "carpinter", "aglomerado", "tablero"))
            if m_dim.group(3):
                esp_p = float(m_dim.group(3).replace(",", "."))
            else:
                m_e = re.search(r"(?:e\s*=|espesor\s*[:=]?\s*)(\d{1,2}(?:[.,]\d+)?)", txt + " " + joined_local, re.I)
                esp_p = float(m_e.group(1).replace(",", ".")) if m_e else (18.0 if is_wood else 2.0)

            qty_p = int(m_pan.group(1)) if m_pan.group(1) else (2 if role_raw.lower() in ("lateral", "costado") else 1)
            m_q_prefix = re.search(r"(?:^|\s)(\d{1,2})\s*[xX×]\s+(?![\d])", txt)
            if m_q_prefix and not m_pan.group(1):
                qty_p = int(m_q_prefix.group(1))
            m_q2 = re.search(r"(?:cant(?:idad)?\.?\s*[:=]?\s*(\d{1,2})\b|\b(\d{1,2})\s*(?:uds?|pzas?|unid)\b)", txt, re.I)
            if m_q2:
                qty_p = int(m_q2.group(1) or m_q2.group(2))

            m_mark = re.search(r"\b([A-Z]{1,3}-\d{1,3}|P\d{1,2}|CH\d{1,2})\b", txt)
            marca_c = m_mark.group(1) if m_mark else None

            pkey = f"{role_raw.lower()}_{int(largo_p)}x{int(ancho_p)}x{esp_p:g}"
            if pkey in seen_panels:
                seen_panels[pkey].cantidad_detectada += 1
                continue

            fam_p = "madera_carpinteria" if is_wood else "chapa_metalica"
            sub_p = "tablero_madera_ranurado" if is_wood else "panel_chapa_gabinete"
            mat_p = "Tablero MDF / Melamina" if is_wood else ("Acero Inoxidable AISI 304" if "inox" in (low_txt + " " + joined_local.lower()) else "Chapa Acero Laminado en Frío")

            if is_wood:
                params_p = {
                    "LARGO_TABLERO": ParametroNombrado(nombre="LARGO_TABLERO", valor=largo_p, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.96, descripcion=f"Largo de {role_raw}"),
                    "ANCHO_TABLERO": ParametroNombrado(nombre="ANCHO_TABLERO", valor=ancho_p, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.96, descripcion=f"Ancho de {role_raw}"),
                    "ESPESOR_TABLERO": ParametroNombrado(nombre="ESPESOR_TABLERO", valor=esp_p, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.97, descripcion="Espesor del tablero"),
                }
            else:
                params_p = {
                    "LARGO_PANEL": ParametroNombrado(nombre="LARGO_PANEL", valor=largo_p, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.96, descripcion=f"Largo del panel {role_raw}"),
                    "ANCHO_PANEL": ParametroNombrado(nombre="ANCHO_PANEL", valor=ancho_p, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.96, descripcion=f"Ancho del panel {role_raw}"),
                    "T": ParametroNombrado(nombre="T", valor=esp_p, unidad="mm", origen=OrigenDato.COTAS_PLANO, confianza=0.98, descripcion="Espesor de chapa"),
                }

            ops_p = [
                OperacionParametrica(
                    id=f"op_01_panel_{role_raw.lower()}",
                    tipo=TipoOperacion.EXTRUSION,
                    comando_mcp="solid.extrude",
                    descripcion=f"Generar {role_raw} {int(largo_p)}×{int(ancho_p)}×{esp_p:g} mm ({mat_p})",
                    plano_o_cara="XY",
                    parametros={k: k for k in params_p},
                )
            ]
            el_pan = ElementoDetectado(
                codigo=f"panel_{pkey}",
                nombre=f"{role_raw} {int(largo_p)}x{int(ancho_p)} e={esp_p:g}mm",
                familia_pieza=fam_p,
                subtipo_pieza=sub_p,
                enfoque_modelado="tablero_madera" if is_wood else "chapa_nativa_panel",
                que_estoy_viendo=f"Estoy viendo un panel '{role_raw}' ({mat_p}) de {int(largo_p)}×{int(ancho_p)} mm y espesor {esp_p:g} mm (cantidad={qty_p} ud).",
                material_nombre=mat_p,
                parametros=params_p,
                operaciones=ops_p,
                comandos_clave=["sketch.create", "sketch.rectangle.two_point", "solid.extrude"],
                textos_contexto=local_txts[:8],
                cotas_locales=[largo_p, ancho_p, esp_p],
                cantidad_detectada=qty_p,
                marca_cliente=marca_c,
            )
            seen_panels[pkey] = el_pan
            elementos.append(el_pan)

        return elementos if len(elementos) >= 2 else []

    def build_component_model_spec(self, sub_job_id: str, elem: ElementoDetectado) -> ModelSpec:
        """Convierte una cápsula ElementoDetectado en un ModelSpec individual ejecutable por ModelCompiler."""
        estrategia = EstrategiaConstruccion(
            que_estoy_viendo=elem.que_estoy_viendo,
            familia_pieza=elem.familia_pieza,
            subtipo_pieza=elem.subtipo_pieza,
            enfoque_modelado=elem.enfoque_modelado,
            comandos_solidcraft_clave=elem.comandos_clave,
            antipatrones_evitados=[
                "Evitado: Mezclar todas las piezas de un plano de conjunto en un único bloque amorfo",
                "Evitado: Omitir las perforaciones y cotas locales del detalle constructivo",
            ],
        )
        esp_key = (
            "T"
            if "T" in elem.parametros
            else (
                "ESPESOR_PLACA"
                if "ESPESOR_PLACA" in elem.parametros
                else ("ESPESOR_ALMA" if "ESPESOR_ALMA" in elem.parametros else 6.0)
            )
        )
        return ModelSpec(
            job_id=sub_job_id,
            nombre_pieza=elem.nombre,
            unidades="mm",
            estrategia=estrategia,
            material=EspecificacionMaterial(
                tipo=elem.familia_pieza,
                nombre=elem.material_nombre,
                espesor=esp_key,
            ),
            parametros=elem.parametros,
            operaciones=elem.operaciones,
            ambiguedades=[],
            supuestos=[],
            contradicciones=[],
            resumen_para_usuario=(
                f"¿Qué estamos viendo?: {elem.que_estoy_viendo}\n"
                f"• Extraído automáticamente del detalle constructivo con cotas locales: {elem.cotas_locales[:8]}."
            ),
            aprobado_por_usuario=False,
        )

    def enrich_with_free_ai(self, elementos: List[ElementoDetectado], archivo_origen: str) -> str:
        """
        Micro-Prompt para IAs Gratuitas: en lugar de saturar a una IA ligera con miles de entidades crudas,
        le entrega las micro-cápsulas ya segmentadas para que sintetice una descripción ejecutiva del proyecto
        sin riesgo de truncar parámetros geométricos.
        """
        from ..ai import run_with_model_fallback
        from ..config import settings

        default_summary = (
            f"Conjunto constructivo multi-pieza extraído de '{archivo_origen}' con {len(elementos)} "
            f"componentes identificados: " + ", ".join(e.nombre for e in elementos) + "."
        )
        if settings.active_model_choice == "deterministic:local" or not elementos:
            return default_summary

        caps = [
            {
                "num": i + 1,
                "nombre": e.nombre,
                "familia": e.familia_pieza,
                "subtipo": e.subtipo_pieza,
                "parametros": {k: v.valor for k, v in e.parametros.items()},
                "notas_locales": e.textos_contexto[:5],
            }
            for i, e in enumerate(elementos)
        ]
        prompt = (
            f"El descomponedor CAD ha segmentado el archivo '{archivo_origen}' en {len(elementos)} "
            f"micro-cápsulas de piezas constructivas:\n"
            f"{json.dumps(caps, indent=2, ensure_ascii=False)}\n\n"
            f"Redacta en español (máximo 4 líneas concisas) qué proyecto/estructura industrial forman en conjunto "
            f"estas {len(elementos)} piezas y su función principal."
        )
        try:
            ai_txt = run_with_model_fallback(
                "reasoning",
                lambda prov: prov.generate_text(prompt=prompt, system_prompt="Eres un ingeniero estructural CAD."),
            )
            if ai_txt and len(ai_txt.strip()) > 20:
                return ai_txt.strip()
        except Exception:
            pass
        return default_summary

    def build_parent_project_spec(
        self,
        job_id: str,
        archivo_origen: str,
        elementos: List[ElementoDetectado],
        project_summary: str,
        assembly_layout: Optional[Any] = None,
    ) -> ModelSpec:
        """Construye el ModelSpec maestro del proyecto multi-pieza (compila el Assembly 3D nativo en SolidCraft)."""
        total_inst = (
            int(assembly_layout.total_instancias)
            if assembly_layout is not None
            else sum(max(1, int(getattr(el, "cantidad_detectada", 1))) for el in elementos)
        )
        peso_tot = float(assembly_layout.peso_total_estimado_kg) if assembly_layout is not None else 0.0
        modo_asm = str(assembly_layout.modo_ensamblaje) if assembly_layout is not None else "kit_ordenado"
        tipo_proj = (
            assembly_layout.clasificacion.tipo_proyecto
            if assembly_layout is not None
            else "Conjunto Multi-Pieza"
        )
        area_exp = (
            assembly_layout.clasificacion.area_expertise
            if assembly_layout is not None
            else "Metalmecánica"
        )

        params: Dict[str, ParametroNombrado] = {
            "TOTAL_PIEZAS_CONJUNTO": ParametroNombrado(
                nombre="TOTAL_PIEZAS_CONJUNTO",
                valor=float(len(elementos)),
                unidad="ud",
                origen=OrigenDato.COTAS_PLANO,
                confianza=0.99,
                descripcion="Cantidad de tipos de piezas distintas identificadas en el proyecto",
            ),
            "TOTAL_INSTANCIAS_CONJUNTO": ParametroNombrado(
                nombre="TOTAL_INSTANCIAS_CONJUNTO",
                valor=float(total_inst),
                unidad="ud",
                origen=OrigenDato.COTAS_PLANO,
                confianza=0.98,
                descripcion="Cantidad total de unidades/instancias colocadas en el Assembly 3D",
            ),
        }
        if peso_tot > 0:
            params["PESO_TOTAL_ESTIMADO"] = ParametroNombrado(
                nombre="PESO_TOTAL_ESTIMADO",
                valor=round(peso_tot, 2),
                unidad="kg",
                origen=OrigenDato.GEOMETRIA_VECTORIAL,
                confianza=0.92,
                descripcion="Peso total estimado del conjunto ensamblado",
            )

        ops: List[OperacionParametrica] = []
        cmds_set: List[str] = ["component.insert_design", "component.metadata.set", "assembly.bom", "assembly.mass_properties"]

        for i, el in enumerate(elementos, 1):
            for c in el.comandos_clave:
                if c not in cmds_set:
                    cmds_set.append(c)
            first_p = next(iter(el.parametros.values()), None)
            qty_i = max(1, int(getattr(el, "cantidad_detectada", 1)))
            if first_p:
                pkey = f"P{i:02d}_{first_p.nombre}"
                params[pkey] = ParametroNombrado(
                    nombre=pkey,
                    valor=first_p.valor,
                    unidad=first_p.unidad,
                    origen=OrigenDato.COTAS_PLANO,
                    confianza=first_p.confianza,
                    descripcion=f"[{el.nombre} × {qty_i} ud] {first_p.descripcion}",
                )
            ops.append(
                OperacionParametrica(
                    id=f"op_pieza_{i:02d}_{el.codigo[:20]}",
                    tipo=TipoOperacion.EXTRUSION,
                    comando_mcp="component.insert_design",
                    descripcion=f"Pieza {i}/{len(elementos)}: {el.nombre} (×{qty_i} ud) — {el.que_estoy_viendo}",
                    plano_o_cara="XY",
                    parametros={k: v.valor for k, v in el.parametros.items()},
                )
            )

        resumen_lines = [
            f"¿Qué estamos viendo?: {project_summary}",
            f"• **Tipo de proyecto**: {tipo_proj} | **Área de expertise**: {area_exp}",
            f"• **Modo de ensamblaje 3D**: `{modo_asm}` ({len(elementos)} piezas únicas · **{total_inst} instancias totales** · Peso estimado **{peso_tot:.1f} kg**)",
            f"• Detalle de componentes parametrizados:",
        ]
        for i, el in enumerate(elementos, 1):
            qty_i = max(1, int(getattr(el, "cantidad_detectada", 1)))
            p_txt = ", ".join(f"{k}={v.valor:g} {v.unidad}" for k, v in list(el.parametros.items())[:5])
            resumen_lines.append(f"  {i}. **{el.nombre}** (`×{qty_i} ud` · `{el.familia_pieza}` / `{el.subtipo_pieza}`): {p_txt}")

        fam_main = elementos[0].familia_pieza if elementos else "perfil_estructural"
        return ModelSpec(
            job_id=job_id,
            nombre_pieza=f"{tipo_proj} ({len(elementos)} piezas · {total_inst} uds) — {Path(archivo_origen).stem}",
            unidades="mm",
            estrategia=EstrategiaConstruccion(
                que_estoy_viendo=project_summary,
                familia_pieza=fam_main,
                subtipo_pieza="conjunto_multipieza",
                enfoque_modelado="assembly_3d_solidcraft" if modo_asm != "kit_ordenado" else "kit_multipieza_solidcraft",
                comandos_solidcraft_clave=cmds_set,
                antipatrones_evitados=[
                    "Evitado: Tratar un plano de conjunto multi-detalle como una única pieza simple",
                    "Evitado: Colocar una sola unidad plana sin respetar cantidades ni ubicación 3D del plano",
                ],
            ),
            material=EspecificacionMaterial(
                tipo=fam_main,
                nombre=", ".join(assembly_layout.clasificacion.materiales_detectados[:3]) if assembly_layout else "Acero Estructural S275JR",
                espesor=10.0,
            ),
            parametros=params,
            operaciones=ops,
            ambiguedades=[],
            supuestos=[],
            contradicciones=[],
            resumen_para_usuario="\n".join(resumen_lines),
            aprobado_por_usuario=False,
        )

from __future__ import annotations

import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import ezdxf
from ezdxf.document import Drawing

from ..models.evidencia import (
    ArcoEvidencia,
    BloqueInsertadoEvidencia,
    CotaDXFEvidencia,
    DeteccionIsometrica,
    EvidenciaResult,
    LineaEvidencia,
    PolilineaEvidencia,
    Punto3D,
    ReconstruccionTopologica3D,
    ResumenCuantitativo,
    TextoEvidencia,
)


class DXFExtractor:
    """Extractor determinista para archivos DXF utilizando ezdxf."""

    def __init__(self, file_path: str | Path, job_id: str = "dxf_job"):
        self.file_path = Path(file_path)
        self.job_id = job_id

    @staticmethod
    def _unit_scale_to_mm(doc: Drawing, raw_span: Optional[float] = None) -> Tuple[str, float]:
        """Retorna (nombre_unidad_origen, factor_escala_a_mm) según `$INSUNITS` con guarda para headers por defecto."""
        try:
            insunits = int(doc.header.get("$INSUNITS", 4) or 4)
        except Exception:
            insunits = 4
        # `ezdxf.new('R2010')` guarda $INSUNITS=6 (metros) por defecto incluso en planos dibujados en mm (>250 u.).
        if insunits == 6 and raw_span is not None and raw_span >= 250.0:
            return ("mm", 1.0)
        if insunits == 2 and raw_span is not None and raw_span >= 500.0:
            return ("mm", 1.0)
        mapeo = {
            1: ("in", 25.4),
            2: ("ft", 304.8),
            4: ("mm", 1.0),
            5: ("cm", 10.0),
            6: ("m", 1000.0),
        }
        return mapeo.get(insunits, ("mm", 1.0))

    @staticmethod
    def _quick_raw_span(msp: Any) -> float:
        xs: List[float] = []
        ys: List[float] = []
        for idx, e in enumerate(msp):
            if idx >= 400:
                break
            et = e.dxftype()
            try:
                if et == "LINE":
                    xs.extend([float(e.dxf.start.x), float(e.dxf.end.x)])
                    ys.extend([float(e.dxf.start.y), float(e.dxf.end.y)])
                elif et in ("CIRCLE", "ARC"):
                    c, r = e.dxf.center, float(e.dxf.radius)
                    xs.extend([float(c.x) - r, float(c.x) + r])
                    ys.extend([float(c.y) - r, float(c.y) + r])
                elif et in ("LWPOLYLINE", "POLYLINE") and hasattr(e, "get_points"):
                    for p in e.get_points(format="xy"):
                        xs.append(float(p[0]))
                        ys.append(float(p[1]))
            except Exception:
                continue
        if not xs or not ys:
            return 0.0
        return max(max(xs) - min(xs), max(ys) - min(ys))

    @classmethod
    def _iter_geometric_entities(cls, container: Any, depth: int = 0, max_depth: int = 5):
        """Recorre entidades geométricas explotando bloques INSERT recursivamente (omite cotas anónimas `*D`)."""
        for entity in container:
            etype = entity.dxftype()
            if etype == "INSERT" and depth < max_depth:
                bname = str(getattr(entity.dxf, "name", "") or "")
                if bname.startswith("*D"):
                    continue
                if hasattr(entity, "virtual_entities"):
                    try:
                        yield from cls._iter_geometric_entities(entity.virtual_entities(), depth=depth + 1, max_depth=max_depth)
                    except Exception:
                        continue
            else:
                yield entity

    def extract(self) -> EvidenciaResult:
        doc: Drawing = ezdxf.readfile(str(self.file_path))
        msp = doc.modelspace()

        capas = [l.dxf.name for l in doc.layers]
        raw_span = self._quick_raw_span(msp)
        src_unit, unit_scale = self._unit_scale_to_mm(doc, raw_span=raw_span)
        unidades = "mm"
        advertencias: List[str] = []
        if abs(unit_scale - 1.0) > 1e-6:
            advertencias.append(f"Unidades DXF convertidas de '{src_unit}' a 'mm' (factor ×{unit_scale}).")

        lineas: List[LineaEvidencia] = []
        arcos: List[ArcoEvidencia] = []
        polilineas: List[PolilineaEvidencia] = []
        textos: List[TextoEvidencia] = []
        bloques_insertados: List[BloqueInsertadoEvidencia] = []
        cotas_dxf: List[CotaDXFEvidencia] = []

        # Registro de INSERT de primer nivel (respetando posiciones escaladas a mm)
        for entity in msp.query("INSERT"):
            try:
                pos = entity.dxf.insert
                bloques_insertados.append(BloqueInsertadoEvidencia(
                    nombre=str(entity.dxf.name),
                    posicion=Punto3D(
                        x=float(pos[0]) * unit_scale,
                        y=float(pos[1]) * unit_scale,
                        z=(float(pos[2]) * unit_scale) if len(pos) > 2 else 0.0,
                    ),
                    rotacion=float(getattr(entity.dxf, "rotation", 0.0)),
                    escala_x=float(getattr(entity.dxf, "xscale", 1.0)),
                    escala_y=float(getattr(entity.dxf, "yscale", 1.0)),
                    capa=str(entity.dxf.layer),
                ))
            except Exception:
                continue

        from ezdxf.math import bulge_to_arc

        for entity in self._iter_geometric_entities(msp):
            etype = entity.dxftype()
            layer_name = str(getattr(entity.dxf, "layer", "0"))

            if etype == "LINE":
                p1 = Punto3D(
                    x=float(entity.dxf.start.x) * unit_scale,
                    y=float(entity.dxf.start.y) * unit_scale,
                    z=float(entity.dxf.start.z) * unit_scale,
                )
                p2 = Punto3D(
                    x=float(entity.dxf.end.x) * unit_scale,
                    y=float(entity.dxf.end.y) * unit_scale,
                    z=float(entity.dxf.end.z) * unit_scale,
                )
                dx = p2.x - p1.x
                dy = p2.y - p1.y
                length = math.hypot(dx, dy)
                angle = math.degrees(math.atan2(dy, dx)) % 180.0
                lineas.append(LineaEvidencia(
                    inicio=p1,
                    fin=p2,
                    longitud=round(length, 4),
                    angulo_grados=round(angle, 2),
                    capa=layer_name,
                ))

            elif etype == "CIRCLE":
                c = Punto3D(
                    x=float(entity.dxf.center.x) * unit_scale,
                    y=float(entity.dxf.center.y) * unit_scale,
                    z=float(entity.dxf.center.z) * unit_scale,
                )
                r = float(entity.dxf.radius) * unit_scale
                arcos.append(ArcoEvidencia(
                    centro=c,
                    radio=round(r, 4),
                    diametro=round(r * 2.0, 4),
                    angulo_inicio=0.0,
                    angulo_fin=360.0,
                    capa=layer_name,
                ))

            elif etype == "ARC":
                c = Punto3D(
                    x=float(entity.dxf.center.x) * unit_scale,
                    y=float(entity.dxf.center.y) * unit_scale,
                    z=float(entity.dxf.center.z) * unit_scale,
                )
                r = float(entity.dxf.radius) * unit_scale
                arcos.append(ArcoEvidencia(
                    centro=c,
                    radio=round(r, 4),
                    diametro=round(r * 2.0, 4),
                    angulo_inicio=round(float(entity.dxf.start_angle), 2),
                    angulo_fin=round(float(entity.dxf.end_angle), 2),
                    capa=layer_name,
                ))

            elif etype in ("LWPOLYLINE", "POLYLINE"):
                pts_raw = entity.get_points(format="xyb") if hasattr(entity, "get_points") else []
                pts = [
                    Punto3D(x=float(p[0]) * unit_scale, y=float(p[1]) * unit_scale, z=0.0)
                    for p in pts_raw
                ]
                bulges = [float(p[2]) if len(p) > 2 else 0.0 for p in pts_raw]
                is_closed = bool(entity.is_closed) if hasattr(entity, "is_closed") else False

                length = 0.0
                seg_pairs: List[Tuple[int, int]] = [(i, i + 1) for i in range(len(pts) - 1)]
                if is_closed and len(pts) > 2:
                    seg_pairs.append((len(pts) - 1, 0))
                for i0, i1 in seg_pairs:
                    bval = bulges[i0]
                    p0, p1 = pts[i0], pts[i1]
                    if abs(bval) > 1e-6 and (abs(p1.x - p0.x) > 1e-9 or abs(p1.y - p0.y) > 1e-9):
                        try:
                            center_xy, a0_rad, a1_rad, rad = bulge_to_arc((p0.x, p0.y), (p1.x, p1.y), bval)
                            a0_deg = math.degrees(a0_rad) % 360.0
                            a1_deg = math.degrees(a1_rad) % 360.0
                            span_deg = (a1_deg - a0_deg) % 360.0
                            if span_deg <= 1e-6:
                                span_deg = 360.0
                            length += rad * math.radians(span_deg)
                            arcos.append(ArcoEvidencia(
                                centro=Punto3D(x=round(float(center_xy[0]), 4), y=round(float(center_xy[1]), 4), z=0.0),
                                radio=round(float(rad), 4),
                                diametro=round(float(rad) * 2.0, 4),
                                angulo_inicio=round(a0_deg, 2),
                                angulo_fin=round(a1_deg, 2),
                                capa=layer_name,
                            ))
                            continue
                        except Exception:
                            pass
                    length += math.hypot(p1.x - p0.x, p1.y - p0.y)

                es_circulo, diam_eq, centro_eq = self._analizar_polilinea_circular(pts)
                polilineas.append(PolilineaEvidencia(
                    puntos=pts,
                    cerrada=is_closed,
                    longitud_total=round(length, 4),
                    es_aproximacion_circulo=es_circulo,
                    diametro_equivalente=round(diam_eq, 4) if diam_eq else None,
                    centro_estimado=centro_eq,
                    capa=layer_name,
                ))

            elif etype == "SPLINE":
                try:
                    flat_pts = list(entity.flattening(distance=0.25))
                    pts = [
                        Punto3D(
                            x=float(pt.x) * unit_scale,
                            y=float(pt.y) * unit_scale,
                            z=float(getattr(pt, "z", 0.0)) * unit_scale,
                        )
                        for pt in flat_pts
                    ]
                    if len(pts) >= 2:
                        is_cl = bool(getattr(entity, "closed", False)) or (
                            math.hypot(pts[0].x - pts[-1].x, pts[0].y - pts[-1].y) < 0.05
                        )
                        plen = sum(
                            math.hypot(pts[i + 1].x - pts[i].x, pts[i + 1].y - pts[i].y)
                            for i in range(len(pts) - 1)
                        )
                        es_circ, diam_eq, centro_eq = self._analizar_polilinea_circular(pts)
                        polilineas.append(PolilineaEvidencia(
                            puntos=pts,
                            cerrada=is_cl,
                            longitud_total=round(plen, 4),
                            es_aproximacion_circulo=es_circ,
                            diametro_equivalente=round(diam_eq, 4) if diam_eq else None,
                            centro_estimado=centro_eq,
                            capa=layer_name,
                        ))
                except Exception:
                    continue

            elif etype == "ELLIPSE":
                try:
                    ratio = float(getattr(entity.dxf, "ratio", 1.0))
                    major = entity.dxf.major_axis
                    r_maj = math.hypot(float(major.x), float(major.y), float(getattr(major, "z", 0.0))) * unit_scale
                    sp = float(getattr(entity.dxf, "start_param", 0.0))
                    ep = float(getattr(entity.dxf, "end_param", 2.0 * math.pi))
                    if abs(ratio - 1.0) <= 0.02 and abs((ep - sp) - 2.0 * math.pi) <= 0.05 and r_maj > 0:
                        c = Punto3D(
                            x=float(entity.dxf.center.x) * unit_scale,
                            y=float(entity.dxf.center.y) * unit_scale,
                            z=float(entity.dxf.center.z) * unit_scale,
                        )
                        arcos.append(ArcoEvidencia(
                            centro=c,
                            radio=round(r_maj, 4),
                            diametro=round(r_maj * 2.0, 4),
                            angulo_inicio=0.0,
                            angulo_fin=360.0,
                            capa=layer_name,
                        ))
                    else:
                        flat_pts = list(entity.flattening(distance=0.25))
                        pts = [
                            Punto3D(x=float(pt.x) * unit_scale, y=float(pt.y) * unit_scale, z=0.0)
                            for pt in flat_pts
                        ]
                        if len(pts) >= 3:
                            is_cl = abs((ep - sp) - 2.0 * math.pi) <= 0.05
                            plen = sum(
                                math.hypot(pts[i + 1].x - pts[i].x, pts[i + 1].y - pts[i].y)
                                for i in range(len(pts) - 1)
                            )
                            es_circ, diam_eq, centro_eq = self._analizar_polilinea_circular(pts)
                            polilineas.append(PolilineaEvidencia(
                                puntos=pts,
                                cerrada=is_cl,
                                longitud_total=round(plen, 4),
                                es_aproximacion_circulo=es_circ,
                                diametro_equivalente=round(diam_eq, 4) if diam_eq else None,
                                centro_estimado=centro_eq,
                                capa=layer_name,
                            ))
                except Exception:
                    continue

            elif etype in ("TEXT", "MTEXT"):
                if etype == "MTEXT" and hasattr(entity, "plain_text"):
                    try:
                        txt = entity.plain_text()
                    except Exception:
                        txt = getattr(entity, "text", "")
                else:
                    txt = getattr(entity.dxf, "text", "")
                    if not txt and hasattr(entity, "text"):
                        txt = entity.text
                pos = getattr(entity.dxf, "insert", (0, 0, 0))
                clean_txt = str(txt).replace("%%c", "Ø").replace("%%C", "Ø").replace("%%d", "°").strip()
                if clean_txt:
                    textos.append(TextoEvidencia(
                        texto=clean_txt,
                        posicion=Punto3D(
                            x=float(pos[0]) * unit_scale,
                            y=float(pos[1]) * unit_scale,
                            z=(float(pos[2]) * unit_scale) if len(pos) > 2 else 0.0,
                        ),
                        altura=float(getattr(entity.dxf, "height", getattr(entity.dxf, "char_height", 0.0))) * unit_scale,
                        rotacion=float(getattr(entity.dxf, "rotation", 0.0)),
                        capa=layer_name,
                        origen_extraccion="dxf_entity",
                    ))

            elif etype == "DIMENSION":
                try:
                    val = 0.0
                    if hasattr(entity, "get_measurement"):
                        m = entity.get_measurement()
                        if isinstance(m, (int, float)):
                            val = float(m) * unit_scale
                    raw_txt = str(getattr(entity.dxf, "text", "") or "").strip()
                    pos = getattr(entity.dxf, "text_midpoint", None) or getattr(entity.dxf, "defpoint", (0, 0, 0))
                    cotas_dxf.append(CotaDXFEvidencia(
                        valor=round(val, 3),
                        texto=raw_txt,
                        posicion=Punto3D(
                            x=float(pos[0]) * unit_scale,
                            y=float(pos[1]) * unit_scale,
                            z=(float(pos[2]) * unit_scale) if len(pos) > 2 else 0.0,
                        ),
                        capa=layer_name,
                    ))
                except Exception:
                    continue

        # 5. Análisis Isométrico
        iso_det = self._detectar_isometria(lineas)

        # 6. Resumen y Bounding Box
        resumen = self._calcular_resumen(lineas, arcos, polilineas, textos)

        # 7. Reconstrucción Topológica 3D (Gravity v3)
        topologia = self._reconstruir_topologia_3d(lineas, arcos, polilineas, iso_det, resumen)

        return EvidenciaResult(
            job_id=self.job_id,
            archivo_origen=self.file_path.name,
            tipo_archivo="dxf",
            unidades=unidades,
            capas_encontradas=capas,
            lineas=lineas,
            arcos=arcos,
            polilineas=polilineas,
            textos=textos,
            bloques_insertados=bloques_insertados,
            cotas_dxf=cotas_dxf,
            deteccion_isometrica=iso_det,
            reconstruccion_topologica=topologia,
            resumen=resumen,
            advertencias_extraccion=advertencias,
        )

    def render_to_png(self, output_dir: Path, evidencia: Optional[EvidenciaResult] = None) -> Optional[Path]:
        """
        Gravity v3: Renderiza las entidades vectoriales del DXF a una imagen PNG de alto contraste
        (estilo visor CAD oscuro) para que el Agente de Percepción Visual y la UI puedan observar la pieza.
        """
        try:
            from PIL import Image, ImageDraw
        except ImportError:
            return None

        ev = evidencia or self.extract()
        bmin = ev.resumen.bounding_box_min
        bmax = ev.resumen.bounding_box_max
        span_x = max(bmax.x - bmin.x, 1.0)
        span_y = max(bmax.y - bmin.y, 1.0)

        width, height = 1400, 900
        pad = 90
        scale = min((width - 2 * pad) / span_x, (height - 2 * pad) / span_y)

        cx_world = (bmin.x + bmax.x) / 2.0
        cy_world = (bmin.y + bmax.y) / 2.0

        def to_px(x: float, y: float) -> Tuple[int, int]:
            px = int(round(width / 2.0 + (x - cx_world) * scale))
            py = int(round(height / 2.0 - (y - cy_world) * scale))
            return px, py

        img = Image.new("RGB", (width, height), (24, 28, 32))
        draw = ImageDraw.Draw(img)

        # Cuadrícula técnica sutil de fondo
        grid_step = 50
        for gx in range(0, width, grid_step):
            draw.line([(gx, 0), (gx, height)], fill=(36, 42, 48), width=1)
        for gy in range(0, height, grid_step):
            draw.line([(0, gy), (width, gy)], fill=(36, 42, 48), width=1)

        # Dibujar líneas
        for l in ev.lineas:
            p0 = to_px(l.inicio.x, l.inicio.y)
            p1 = to_px(l.fin.x, l.fin.y)
            draw.line([p0, p1], fill=(242, 245, 248), width=2)

        # Dibujar polilíneas (incluyendo agujeros elípticos/circulares)
        for poly in ev.polilineas:
            if len(poly.puntos) >= 2:
                pts_px = [to_px(p.x, p.y) for p in poly.puntos]
                if poly.cerrada:
                    pts_px.append(pts_px[0])
                color = (120, 220, 255) if poly.es_aproximacion_circulo else (242, 245, 248)
                draw.line(pts_px, fill=color, width=2)

        # Dibujar arcos y círculos discretizados
        for arc in ev.arcos:
            a0 = arc.angulo_inicio
            a1 = arc.angulo_fin
            if a1 < a0:
                a1 += 360.0
            steps = max(12, int((a1 - a0) / 8.0))
            arc_pts = []
            for s in range(steps + 1):
                ang_rad = math.radians(a0 + (a1 - a0) * (s / steps))
                ax = arc.centro.x + arc.radio * math.cos(ang_rad)
                ay = arc.centro.y + arc.radio * math.sin(ang_rad)
                arc_pts.append(to_px(ax, ay))
            if len(arc_pts) >= 2:
                draw.line(arc_pts, fill=(242, 245, 248), width=2)

        # Dibujar TEXT/MTEXT y DIMENSION (cotas) para que el VLM vea anotaciones reales
        for t in (ev.textos or [])[:80]:
            try:
                tx, ty = to_px(t.posicion.x, t.posicion.y)
                draw.text((tx, ty), t.texto[:48], fill=(255, 225, 120))
            except Exception:
                pass
        for c in (ev.cotas_dxf or [])[:80]:
            try:
                cx, cy = to_px(c.posicion.x, c.posicion.y)
                lbl = c.texto if (c.texto and c.texto != "<>") else f"{c.valor:g}"
                draw.text((cx, cy), lbl[:32], fill=(100, 235, 210))
            except Exception:
                pass

        output_dir.mkdir(parents=True, exist_ok=True)
        out_png = output_dir / f"{self.file_path.stem}_render_p1.png"
        img.save(out_png, format="PNG")
        return out_png

    @staticmethod
    def _detectar_unidades(doc: Drawing) -> str:
        # $INSUNITS: 0=Sin unidad, 1=Pulgadas, 4=Milímetros, 5=Centímetros, 6=Metros
        insunits = doc.header.get("$INSUNITS", 4)
        mapeo = {1: "in", 4: "mm", 5: "cm", 6: "m"}
        return mapeo.get(insunits, "mm")

    @staticmethod
    def _analizar_polilinea_circular(pts: List[Punto3D]) -> Tuple[bool, Optional[float], Optional[Punto3D]]:
        """Determina si una polilínea es una discretización de un círculo o elipse isométrica."""
        if len(pts) < 8:
            return False, None, None

        xs = [p.x for p in pts]
        ys = [p.y for p in pts]
        dx = max(xs) - min(xs)
        dy = max(ys) - min(ys)
        cx = (min(xs) + max(xs)) / 2.0
        cy = (min(ys) + max(ys)) / 2.0
        centro = Punto3D(x=round(cx, 4), y=round(cy, 4), z=0.0)

        # Caso circular ortogonal (dx ~ dy)
        if dx > 0.1 and abs(dx - dy) / max(dx, dy) < 0.15:
            return True, dx, centro

        # Caso elipse isométrica proyectada a 30° (dy/dx ~ tan(30°) ~ 0.577 o sin(30°) ~ 0.5)
        if dx > 0.1 and dy > 0.1:
            ratio = min(dx, dy) / max(dx, dy)
            if 0.45 <= ratio <= 0.65:
                # El eje mayor (normalmente dx) corresponde al diámetro nominal del agujero
                diametro_nominal = max(dx, dy)
                return True, diametro_nominal, centro

        return False, None, None

    @staticmethod
    def _detectar_isometria(lineas: List[LineaEvidencia]) -> DeteccionIsometrica:
        """Analiza si la distribución de ángulos de las líneas corresponde a una proyección isométrica."""
        if not lineas:
            return DeteccionIsometrica()

        angulos = [round(l.angulo_grados, 0) for l in lineas if l.longitud > 0.05]
        if not angulos:
            return DeteccionIsometrica()

        conteo = Counter(angulos)
        total = len(angulos)

        # Comprobar presencia de 30°, 90°, 150°
        # Admitimos tolerancia de ±2 grados
        c_30 = sum(conteo[a] for a in conteo if abs(a - 30) <= 2)
        c_90 = sum(conteo[a] for a in conteo if abs(a - 90) <= 2)
        c_150 = sum(conteo[a] for a in conteo if abs(a - 150) <= 2)

        iso_count = c_30 + c_90 + c_150
        ratio = iso_count / total

        if ratio >= 0.50:  # Al menos la mitad de las líneas siguen ejes isométricos
            # Matriz de inversión de proyección isométrica 2D (u,v) a 3D (X, Y, Z)
            # Para el plano horizontal XY:
            # X = u / sqrt(3) + v
            # Y = v - u / sqrt(3)
            # factor de escala 1:1
            return DeteccionIsometrica(
                es_isometrica=True,
                confianza=round(ratio, 2),
                ejes_detectados=[30.0, 90.0, 150.0],
                convencion_escala="isometrica_normalizada_1:1",
                factor_escala_aplicado=1.0,
                matriz_inversion_sugerida=[
                    [1.0 / math.sqrt(3.0), 1.0],
                    [-1.0 / math.sqrt(3.0), 1.0]
                ]
            )

        return DeteccionIsometrica(es_isometrica=False, confianza=round(1.0 - ratio, 2))

    @staticmethod
    def _calcular_resumen(
        lineas: List[LineaEvidencia],
        arcos: List[ArcoEvidencia],
        polilineas: List[PolilineaEvidencia],
        textos: List[TextoEvidencia],
    ) -> ResumenCuantitativo:
        all_pts: List[Punto3D] = []
        for l in lineas:
            all_pts.extend([l.inicio, l.fin])
        for a in arcos:
            all_pts.append(a.centro)
        for p in polilineas:
            all_pts.extend(p.puntos)

        if not all_pts:
            return ResumenCuantitativo()

        xs = [p.x for p in all_pts]
        ys = [p.y for p in all_pts]
        zs = [p.z for p in all_pts]

        min_pt = Punto3D(x=round(min(xs), 4), y=round(min(ys), 4), z=round(min(zs), 4))
        max_pt = Punto3D(x=round(max(xs), 4), y=round(max(ys), 4), z=round(max(zs), 4))
        dim_pt = Punto3D(x=round(max_pt.x - min_pt.x, 4), y=round(max_pt.y - min_pt.y, 4), z=round(max_pt.z - min_pt.z, 4))

        # Detectar espesores en aristas verticales cortas (líneas a 90° con longitud idéntica)
        lineas_90 = [l.longitud for l in lineas if abs(l.angulo_grados - 90.0) <= 2.0 and l.longitud < 10.0]
        espesores_detectados: List[float] = []
        if lineas_90:
            comunes = Counter([round(l, 2) for l in lineas_90]).most_common(2)
            espesores_detectados = [c[0] for c in comunes if c[1] >= 2]

        agujeros_conteo = sum(1 for p in polilineas if p.es_aproximacion_circulo)
        agujeros_conteo += sum(1 for a in arcos if abs(a.angulo_fin - a.angulo_inicio) >= 359.0)

        return ResumenCuantitativo(
            total_lineas=len(lineas),
            total_arcos=len(arcos),
            total_circulos=sum(1 for a in arcos if abs(a.angulo_fin - a.angulo_inicio) >= 359.0),
            total_polilineas=len(polilineas),
            total_textos=len(textos),
            bounding_box_min=min_pt,
            bounding_box_max=max_pt,
            dimensiones_caja=dim_pt,
            agujeros_estimados_conteo=agujeros_conteo,
            espesores_detectados_aristas=espesores_detectados
        )

    @staticmethod
    def _reconstruir_topologia_3d(
        lineas: List[LineaEvidencia],
        arcos: List[ArcoEvidencia],
        polilineas: List[PolilineaEvidencia],
        iso_det: DeteccionIsometrica,
        resumen: ResumenCuantitativo,
    ) -> ReconstruccionTopologica3D:
        """
        Gravity v3: Reconstruye la topología 3D real a partir de un dibujo vectorial (isométrico u ortogonal).
        Desproyecta los segmentos longitudinales, los tramos horizontales del perfil transversal,
        los flancos inclinados fuera de eje (ej. nervios trapezoidales) y las coordenadas 3D de agujeros.
        """
        if not lineas:
            return ReconstruccionTopologica3D()

        espesor = resumen.espesores_detectados_aristas[0] if resumen.espesores_detectados_aristas else 1.0
        cos30 = math.cos(math.radians(30.0))
        sin30 = 0.5

        if iso_det.es_isometrica:
            # 1. Separar líneas longitudinales (30° ± 2°), transversales horizontales (150° ± 2°) y flancos inclinados
            lineas_30 = [l for l in lineas if abs(l.angulo_grados - 30.0) <= 2.5 and l.longitud > 10.0]
            lineas_150 = [l for l in lineas if abs(l.angulo_grados - 150.0) <= 2.5 and l.longitud > 5.0]
            lineas_inclinadas = [
                l for l in lineas
                if l.longitud > 8.0
                and abs(l.angulo_grados - 30.0) > 4.0
                and abs(l.angulo_grados - 90.0) > 4.0
                and abs(l.angulo_grados - 150.0) > 4.0
            ]

            if lineas_30:
                long_counter = Counter([round(l.longitud, 2) for l in lineas_30])
                longitud_ext = max(long_counter.keys())
            else:
                longitud_ext = round(resumen.dimensiones_caja.x, 2)

            # 2. Desproyectar agujeros elípticos/circulares a coordenadas 3D (X_3d, Y_3d)
            agujeros_polys = [p for p in polilineas if p.es_aproximacion_circulo and p.centro_estimado]
            raw_holes_xy: List[Tuple[float, float, float]] = []
            for p in agujeros_polys:
                u = p.centro_estimado.x
                v = p.centro_estimado.y
                # Inversión exacta de proyección isométrica en plano Z=0:
                # u = (X - Y)*cos30, v = (X + Y)*sin30
                x_iso = 0.5 * (u / cos30 + v / sin30)
                y_iso = 0.5 * (v / sin30 - u / cos30)
                raw_holes_xy.append((x_iso, y_iso, round(p.diametro_equivalente or 5.0, 2)))

            agujeros_3d: List[Dict[str, Any]] = []
            paso_valles = None
            dist_agujeros_x = None
            if raw_holes_xy:
                xs_h = [h[0] for h in raw_holes_xy]
                ys_h = [h[1] for h in raw_holes_xy]
                cx_h = (min(xs_h) + max(xs_h)) / 2.0
                cy_h = (min(ys_h) + max(ys_h)) / 2.0

                norm_holes = []
                for x_h, y_h, d_h in raw_holes_xy:
                    # X en [0, longitud_ext] centrado en longitud_ext / 2
                    x_local = round((x_h - cx_h) + longitud_ext / 2.0, 2)
                    y_local = round(y_h - cy_h, 3)
                    norm_holes.append({"x": x_local, "y": y_local, "z": 0.0, "diametro": d_h})

                norm_holes.sort(key=lambda item: (round(item["y"], 1), round(item["x"], 1)))
                agujeros_3d = norm_holes

                # Agrupar coordenadas Y y X con tolerancia de 1.5 mm para absorber discretización de polilíneas
                clusters_y: List[List[float]] = []
                for val_y in sorted(h["y"] for h in norm_holes):
                    if not clusters_y or abs(val_y - clusters_y[-1][-1]) > 1.5:
                        clusters_y.append([val_y])
                    else:
                        clusters_y[-1].append(val_y)
                unique_ys = [sum(c) / len(c) for c in clusters_y]

                clusters_x: List[List[float]] = []
                for val_x in sorted(h["x"] for h in norm_holes):
                    if not clusters_x or abs(val_x - clusters_x[-1][-1]) > 1.5:
                        clusters_x.append([val_x])
                    else:
                        clusters_x[-1].append(val_x)
                unique_xs = [sum(c) / len(c) for c in clusters_x]

                if len(unique_ys) >= 2:
                    paso_valles = round((unique_ys[-1] - unique_ys[0]) / max(len(unique_ys) - 1, 1), 3)
                if len(unique_xs) >= 2:
                    dist_agujeros_x = round(unique_xs[-1] - unique_xs[0], 2)

            # 3. Si existen flancos inclinados fuera de eje, reconstruir el perfil de chapa plegada/nervada
            if lineas_inclinadas and lineas_150:
                flancos_desproyectados = []
                for l in lineas_inclinadas:
                    du = l.fin.x - l.inicio.x
                    dv = l.fin.y - l.inicio.y
                    if du > 0:
                        du, dv = -du, -dv
                    # En el plano transversal YZ (Delta X = 0):
                    # du = -DeltaY * cos30  => DeltaY = |du| / cos30
                    # dv = +DeltaY * sin30 + DeltaZ => DeltaZ = dv - DeltaY * sin30
                    dy_3d = abs(du) / cos30
                    dz_3d = dv - dy_3d * sin30
                    flancos_desproyectados.append((round(dy_3d, 2), round(dz_3d, 2)))

                dys = [f[0] for f in flancos_desproyectados if f[0] > 2.0]
                dzs = [abs(f[1]) for f in flancos_desproyectados if abs(f[1]) > 5.0]
                tramos_150 = Counter([round(l.longitud, 2) for l in lineas_150 if l.longitud > 20.0])
                longs_ordenadas = sorted(tramos_150.keys())
                if dys and dzs and len(longs_ordenadas) >= 2:
                    dy_flanco_neto = round(sum(dys) / len(dys), 2)
                    dz_flanco_neto = round(sum(dzs) / len(dzs), 2)

                    altura_nervio = round(dz_flanco_neto + espesor, 2)
                    avance_flanco = round(dy_flanco_neto + 2.0 * espesor, 2)
                    angulo_flanco = round(math.degrees(math.atan2(altura_nervio, avance_flanco)), 2)

                    ancho_cresta = max(longs_ordenadas)
                    ancho_ala_plana = min(longs_ordenadas)
                    ancho_valle_plano = (
                        longs_ordenadas[1] if len(longs_ordenadas) >= 3 else ancho_ala_plana
                    )

                    # Compensar transición geométrica aproximada por espesor/radio de pliegue medidos
                    r_est = 1.0
                    trans_off = round(2.0 * r_est * math.tan(math.radians(angulo_flanco) / 2.0) + espesor * 0.65, 2)
                    ancho_ala_vert = round(ancho_ala_plana + trans_off, 2)
                    ancho_valle_vert = round(ancho_valle_plano + trans_off, 2)
                    conteo_nervios = 2 if len(lineas_inclinadas) >= 8 else 1
                    conteo_pliegues = conteo_nervios * 4

                    half_valle = round(ancho_valle_vert / 2.0, 2)
                    y_c1_in = round(half_valle + avance_flanco, 2)
                    y_c1_out = round(y_c1_in + ancho_cresta, 2)
                    y_ala_in = round(y_c1_out + avance_flanco, 2)
                    y_ala_out = round(y_ala_in + ancho_ala_vert, 2)
                    ancho_total_3d = round(2.0 * y_ala_out, 2)

                    puntos_perfil_2d = [
                        [-y_ala_out, 0.0],
                        [-y_ala_in, 0.0],
                        [-y_c1_out, altura_nervio],
                        [-y_c1_in, altura_nervio],
                        [-half_valle, 0.0],
                        [half_valle, 0.0],
                        [y_c1_in, altura_nervio],
                        [y_c1_out, altura_nervio],
                        [y_ala_in, 0.0],
                        [y_ala_out, 0.0],
                    ]

                    desc = (
                        f"Perfil de chapa metálica plegada/nervada con {conteo_nervios} nervios trapezoidales longitudinales "
                        f"({conteo_pliegues} pliegues a ±{angulo_flanco}°), valles de {ancho_ala_vert} / {ancho_valle_vert} mm, "
                        f"crestas de {ancho_cresta} mm a H={altura_nervio} mm, ancho={ancho_total_3d} mm, "
                        f"L={longitud_ext} mm, e={espesor} mm y {len(agujeros_3d)} perforaciones."
                    )

                    return ReconstruccionTopologica3D(
                        detectada=True,
                        tipo_geometria_3d="perfil_chapa_plegada_nervada",
                        confianza=0.98,
                        eje_extrusion_grados=30.0,
                        longitud_extrusion_3d=longitud_ext,
                        ancho_total_3d=ancho_total_3d,
                        altura_total_3d=altura_nervio,
                        espesor_chapa_3d=espesor,
                        radio_pliegue_estimado=r_est,
                        conteo_nervios_o_canales=conteo_nervios,
                        conteo_pliegues_longitudinales=conteo_pliegues,
                        ancho_ala_exterior_3d=ancho_ala_vert,
                        ancho_cresta_nervio_3d=ancho_cresta,
                        ancho_valle_central_3d=ancho_valle_vert,
                        avance_horizontal_flanco_3d=avance_flanco,
                        angulo_flanco_grados=angulo_flanco,
                        paso_entre_valles_3d=paso_valles,
                        distancia_agujeros_longitudinal_3d=dist_agujeros_x,
                        puntos_perfil_seccion_2d=puntos_perfil_2d,
                        agujeros_desproyectados_3d=agujeros_3d,
                        descripcion_topologica=desc,
                    )

        # Caso ortogonal 2D estándar
        return ReconstruccionTopologica3D(
            detectada=True,
            tipo_geometria_3d="solido_prismatico",
            confianza=0.85,
            longitud_extrusion_3d=round(resumen.dimensiones_caja.x, 2),
            ancho_total_3d=round(resumen.dimensiones_caja.y, 2),
            altura_total_3d=espesor,
            espesor_chapa_3d=espesor,
            descripcion_topologica=(
                f"Contorno prismático 2D ortogonal de {round(resumen.dimensiones_caja.x, 2)} × "
                f"{round(resumen.dimensiones_caja.y, 2)} mm con {resumen.agujeros_estimados_conteo} perforaciones."
            ),
        )

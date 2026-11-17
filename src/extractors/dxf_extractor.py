from __future__ import annotations

import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import ezdxf
from ezdxf.document import Drawing

from ..models.evidencia import (
    ArcoEvidencia,
    DeteccionIsometrica,
    EvidenciaResult,
    LineaEvidencia,
    PolilineaEvidencia,
    Punto3D,
    ResumenCuantitativo,
    TextoEvidencia,
)


class DXFExtractor:
    """Extractor determinista para archivos DXF utilizando ezdxf."""

    def __init__(self, file_path: str | Path, job_id: str = "dxf_job"):
        self.file_path = Path(file_path)
        self.job_id = job_id

    def extract(self) -> EvidenciaResult:
        doc: Drawing = ezdxf.readfile(str(self.file_path))
        msp = doc.modelspace()

        capas = [l.dxf.name for l in doc.layers]
        unidades = self._detectar_unidades(doc)

        lineas: List[LineaEvidencia] = []
        arcos: List[ArcoEvidencia] = []
        polilineas: List[PolilineaEvidencia] = []
        textos: List[TextoEvidencia] = []

        # 1. Extracción de LINE
        for entity in msp.query("LINE"):
            p1 = Punto3D(x=float(entity.dxf.start.x), y=float(entity.dxf.start.y), z=float(entity.dxf.start.z))
            p2 = Punto3D(x=float(entity.dxf.end.x), y=float(entity.dxf.end.y), z=float(entity.dxf.end.z))
            dx = p2.x - p1.x
            dy = p2.y - p1.y
            length = math.hypot(dx, dy)
            angle = (math.degrees(math.atan2(dy, dx)) % 180.0)
            lineas.append(LineaEvidencia(
                inicio=p1,
                fin=p2,
                longitud=round(length, 4),
                angulo_grados=round(angle, 2),
                capa=str(entity.dxf.layer)
            ))

        # 2. Extracción de CIRCLE y ARC
        for entity in msp.query("CIRCLE"):
            c = Punto3D(x=float(entity.dxf.center.x), y=float(entity.dxf.center.y), z=float(entity.dxf.center.z))
            r = float(entity.dxf.radius)
            arcos.append(ArcoEvidencia(
                centro=c,
                radio=round(r, 4),
                diametro=round(r * 2.0, 4),
                angulo_inicio=0.0,
                angulo_fin=360.0,
                capa=str(entity.dxf.layer)
            ))

        for entity in msp.query("ARC"):
            c = Punto3D(x=float(entity.dxf.center.x), y=float(entity.dxf.center.y), z=float(entity.dxf.center.z))
            r = float(entity.dxf.radius)
            arcos.append(ArcoEvidencia(
                centro=c,
                radio=round(r, 4),
                diametro=round(r * 2.0, 4),
                angulo_inicio=round(float(entity.dxf.start_angle), 2),
                angulo_fin=round(float(entity.dxf.end_angle), 2),
                capa=str(entity.dxf.layer)
            ))

        # 3. Extracción de LWPOLYLINE y POLYLINE
        for entity in msp.query("LWPOLYLINE POLYLINE"):
            pts_raw = entity.get_points(format="xy") if hasattr(entity, "get_points") else []
            pts = [Punto3D(x=float(p[0]), y=float(p[1]), z=0.0) for p in pts_raw]
            is_closed = bool(entity.is_closed) if hasattr(entity, "is_closed") else False
            
            # Longitud total
            length = 0.0
            for i in range(len(pts) - 1):
                length += math.hypot(pts[i+1].x - pts[i].x, pts[i+1].y - pts[i].y)
            if is_closed and len(pts) > 2:
                length += math.hypot(pts[0].x - pts[-1].x, pts[0].y - pts[-1].y)

            # Detección de aproximación de círculo o elipse
            es_circulo, diam_eq, centro_eq = self._analizar_polilinea_circular(pts)

            polilineas.append(PolilineaEvidencia(
                puntos=pts,
                cerrada=is_closed,
                longitud_total=round(length, 4),
                es_aproximacion_circulo=es_circulo,
                diametro_equivalente=round(diam_eq, 4) if diam_eq else None,
                centro_estimado=centro_eq,
                capa=str(entity.dxf.layer)
            ))

        # 4. Extracción de TEXT y MTEXT
        for entity in msp.query("TEXT MTEXT"):
            txt = getattr(entity.dxf, "text", "")
            if not txt and hasattr(entity, "text"):
                txt = entity.text
            pos = getattr(entity.dxf, "insert", (0, 0, 0))
            textos.append(TextoEvidencia(
                texto=str(txt).strip(),
                posicion=Punto3D(x=float(pos[0]), y=float(pos[1]), z=float(pos[2])),
                altura=float(getattr(entity.dxf, "height", 0.0)),
                rotacion=float(getattr(entity.dxf, "rotation", 0.0)),
                capa=str(entity.dxf.layer),
                origen_extraccion="dxf_entity"
            ))

        # 5. Análisis Isométrico
        iso_det = self._detectar_isometria(lineas)

        # 6. Resumen y Bounding Box
        resumen = self._calcular_resumen(lineas, arcos, polilineas, textos)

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
            deteccion_isometrica=iso_det,
            resumen=resumen,
            advertencias_extraccion=[]
        )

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

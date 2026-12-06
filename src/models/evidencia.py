from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class Punto3D(BaseModel):
    x: float
    y: float
    z: float = 0.0


class LineaEvidencia(BaseModel):
    inicio: Punto3D
    fin: Punto3D
    longitud: float
    angulo_grados: float
    capa: str = "0"


class ArcoEvidencia(BaseModel):
    centro: Punto3D
    radio: float
    diametro: float
    angulo_inicio: float
    angulo_fin: float
    capa: str = "0"


class PolilineaEvidencia(BaseModel):
    puntos: List[Punto3D]
    cerrada: bool
    longitud_total: float
    es_aproximacion_circulo: bool = False
    diametro_equivalente: Optional[float] = None
    centro_estimado: Optional[Punto3D] = None
    capa: str = "0"


class TextoEvidencia(BaseModel):
    texto: str
    posicion: Punto3D
    altura: float = 0.0
    rotacion: float = 0.0
    capa: str = "0"
    origen_extraccion: str = Field(..., description="dxf_entity, pdf_text, ocr")


class BloqueInsertadoEvidencia(BaseModel):
    nombre: str
    posicion: Punto3D
    rotacion: float = 0.0
    escala_x: float = 1.0
    escala_y: float = 1.0
    capa: str = "0"


class CotaDXFEvidencia(BaseModel):
    valor: float
    texto: str = ""
    posicion: Punto3D
    capa: str = "0"


class DeteccionIsometrica(BaseModel):
    es_isometrica: bool = False
    confianza: float = 0.0
    ejes_detectados: List[float] = Field(default_factory=list, description="Ángulos mod 180 (ej. [30.0, 90.0, 150.0])")
    convencion_escala: str = Field(default="1:1", description="'isometrica_normalizada_1:1' o 'isometrica_isometrica_sqrt(2/3)'")
    factor_escala_aplicado: float = 1.0
    matriz_inversion_sugerida: Optional[List[List[float]]] = None


class ResumenCuantitativo(BaseModel):
    total_lineas: int = 0
    total_arcos: int = 0
    total_circulos: int = 0
    total_polilineas: int = 0
    total_textos: int = 0
    bounding_box_min: Punto3D = Field(default_factory=lambda: Punto3D(x=0.0, y=0.0, z=0.0))
    bounding_box_max: Punto3D = Field(default_factory=lambda: Punto3D(x=0.0, y=0.0, z=0.0))
    dimensiones_caja: Punto3D = Field(default_factory=lambda: Punto3D(x=0.0, y=0.0, z=0.0))
    agujeros_estimados_conteo: int = 0
    espesores_detectados_aristas: List[float] = Field(default_factory=list)


class ReconstruccionTopologica3D(BaseModel):
    """Reconstrucción topológica y desproyección 3D determinista (Gravity v3)."""
    detectada: bool = False
    tipo_geometria_3d: str = Field(
        default="desconocido",
        description="perfil_chapa_plegada_nervada | placa_plana_punzonada | solido_prismatico | desconocido"
    )
    confianza: float = 0.0
    eje_extrusion_grados: Optional[float] = None
    longitud_extrusion_3d: Optional[float] = None
    ancho_total_3d: Optional[float] = None
    altura_total_3d: Optional[float] = None
    espesor_chapa_3d: Optional[float] = None
    radio_pliegue_estimado: Optional[float] = None
    conteo_nervios_o_canales: int = 0
    conteo_pliegues_longitudinales: int = 0
    ancho_ala_exterior_3d: Optional[float] = None
    ancho_cresta_nervio_3d: Optional[float] = None
    ancho_valle_central_3d: Optional[float] = None
    avance_horizontal_flanco_3d: Optional[float] = None
    angulo_flanco_grados: Optional[float] = None
    paso_entre_valles_3d: Optional[float] = None
    distancia_agujeros_longitudinal_3d: Optional[float] = None
    puntos_perfil_seccion_2d: List[List[float]] = Field(
        default_factory=list,
        description="Polilínea abierta [y, z] del perfil transversal desproyectado lista para sheet.flange(type=contour)"
    )
    agujeros_desproyectados_3d: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Posiciones 3D [x, y, z] y diámetro de cada perforación en coordenadas de pieza"
    )
    descripcion_topologica: str = ""


class VistaVectorialPDF(BaseModel):
    """Vista técnica detectada desde PDF vectorial 1:1 o imagen raster segmentada (Gravity v3)."""
    id: str
    tipo_sugerido: str = Field(
        default="desconocida",
        description="planta | alzado | lateral | isometrica | desarrollo_plano | desconocida"
    )
    bbox_mm: List[float] = Field(default_factory=list, description="[x0, y0, x1, y1] en mm visuales")
    bbox_normalizado: List[float] = Field(default_factory=list, description="[ymin, xmin, ymax, xmax] en [0,1]")
    ancho_mm: float = 0.0
    alto_mm: float = 0.0
    total_trazos_solidos: int = 0
    total_trazos_ocultos: int = 0
    tiene_lineas_inclinadas: bool = False
    profundidad_muesca_mm: Optional[float] = None
    espesor_pared_detectado_mm: Optional[float] = None
    textos_cercanos: List[str] = Field(default_factory=list)
    ruta_crop_completo: Optional[str] = None
    ruta_crop_silueta: Optional[str] = None
    ruta_crop_silueta_rectificada: Optional[str] = None
    pagina: int = 1
    ruta_svg_limpio: Optional[str] = None
    es_raster_sin_escala: bool = False
    bbox_px: List[int] = Field(default_factory=list, description="[x0, y0, x1, y1] en píxeles de imagen raster")
    ancho_px: Optional[int] = None
    alto_px: Optional[int] = None
    factor_rectificacion_yx: Optional[float] = Field(
        default=None,
        description="Factor global sy/sx detectado para rectificar deformación anisotrópica"
    )
    apto_compare_picture: bool = Field(
        default=True,
        description="True cuando la silueta está limpia de cotas (PDF vectorial o raster con separación cromática)"
    )
    ratios_invariantes: Dict[str, Any] = Field(
        default_factory=dict,
        description="Ratios adimensionales 1D intra-eje e indicadores topológicos inmunes al estiramiento"
    )
    resumen_geometrico: str = ""


class EvidenciaResult(BaseModel):
    """Salida estructurada del Agente Analista CAD (evidencia.json)."""
    job_id: str
    archivo_origen: str
    tipo_archivo: str = Field(..., description="dxf, pdf_vectorial, raster_ocr")
    unidades: str = Field(default="mm")
    capas_encontradas: List[str] = Field(default_factory=list)
    lineas: List[LineaEvidencia] = Field(default_factory=list)
    arcos: List[ArcoEvidencia] = Field(default_factory=list)
    polilineas: List[PolilineaEvidencia] = Field(default_factory=list)
    textos: List[TextoEvidencia] = Field(default_factory=list)
    bloques_insertados: List[BloqueInsertadoEvidencia] = Field(default_factory=list)
    cotas_dxf: List[CotaDXFEvidencia] = Field(default_factory=list)
    ruta_dxf_convertido: Optional[str] = None
    deteccion_isometrica: DeteccionIsometrica = Field(default_factory=DeteccionIsometrica)
    reconstruccion_topologica: ReconstruccionTopologica3D = Field(default_factory=ReconstruccionTopologica3D)
    vistas_pdf: List[VistaVectorialPDF] = Field(default_factory=list)
    resumen: ResumenCuantitativo = Field(default_factory=ResumenCuantitativo)
    advertencias_extraccion: List[str] = Field(default_factory=list)
    subtipo_entrada: Optional[str] = Field(
        default=None,
        description="pdf_vectorial | pdf_hibrido | pdf_escaneado | imagen_plano_2d | imagen_foto_o_render | dxf | dwg",
    )
    total_paginas: int = 1
    escala_detectada: Optional[str] = None
    factor_escala_dibujo: Optional[float] = None
    paginas_renderizadas: List[str] = Field(default_factory=list)

    def to_compact_prompt_dict(self) -> Dict[str, Any]:
        """
        Gravity v3: Serialización compacta para LLMs.
        Evita enviar miles de coordenadas crudas desconectadas (ahorrando ~85% de tokens)
        y prioriza la reconstrucción topológica 3D, vistas PDF medidas, textos, agujeros y resumen cuantitativo.
        """
        data = {
            "job_id": self.job_id,
            "archivo_origen": self.archivo_origen,
            "tipo_archivo": self.tipo_archivo,
            "subtipo_entrada": self.subtipo_entrada,
            "total_paginas": self.total_paginas,
            "escala_detectada": self.escala_detectada,
            "factor_escala_dibujo": self.factor_escala_dibujo,
            "paginas_renderizadas": self.paginas_renderizadas,
            "unidades": self.unidades,
            "capas_encontradas": self.capas_encontradas,
            "textos": [t.model_dump() for t in self.textos[:80]],
            "deteccion_isometrica": self.deteccion_isometrica.model_dump(),
            "reconstruccion_topologica": self.reconstruccion_topologica.model_dump(),
            "vistas_pdf": [v.model_dump() for v in self.vistas_pdf],
            "resumen": self.resumen.model_dump(),
            "advertencias_extraccion": self.advertencias_extraccion,
        }
        # Si hay pocas entidades vectoriales, incluirlas; si hay decenas, incluir sólo muestra + polilíneas circulares
        if len(self.lineas) <= 20:
            data["lineas"] = [l.model_dump() for l in self.lineas]
        else:
            data["lineas_muestra_resumen"] = f"{len(self.lineas)} líneas analizadas en reconstruccion_topologica"
        if len(self.arcos) <= 20:
            data["arcos"] = [a.model_dump() for a in self.arcos]
        else:
            data["arcos_muestra_resumen"] = f"{len(self.arcos)} arcos analizados en reconstruccion_topologica"
        circ_polys = [p.model_dump() for p in self.polilineas if p.es_aproximacion_circulo]
        data["polilineas_circulares_agujeros"] = circ_polys
        return data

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
    deteccion_isometrica: DeteccionIsometrica = Field(default_factory=DeteccionIsometrica)
    resumen: ResumenCuantitativo = Field(default_factory=ResumenCuantitativo)
    advertencias_extraccion: List[str] = Field(default_factory=list)

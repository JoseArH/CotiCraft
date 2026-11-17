from __future__ import annotations

from enum import Enum
from typing import Any, List, Optional
from pydantic import BaseModel, Field


class TipoVista(str, Enum):
    PLANTA = "planta"
    ALZADO = "alzado"
    LATERAL_IZQUIERDA = "lateral_izquierda"
    LATERAL_DERECHA = "lateral_derecha"
    ISOMETRICA = "isometrica"
    CORTE = "corte"
    DETALLE = "detalle"
    DESCONOCIDA = "desconocida"


class BoundingBox(BaseModel):
    """Coordenadas normalizadas [0, 1] respecto a la imagen (ymin, xmin, ymax, xmax)."""
    ymin: float = Field(..., ge=0.0, le=1.0)
    xmin: float = Field(..., ge=0.0, le=1.0)
    ymax: float = Field(..., ge=0.0, le=1.0)
    xmax: float = Field(..., ge=0.0, le=1.0)


class VistaDetectada(BaseModel):
    id: str = Field(..., description="Identificador único de la vista (ej. vista_planta, vista_alzado)")
    tipo: TipoVista
    bbox: Optional[BoundingBox] = None
    rotacion_grados: float = Field(default=0.0, description="Rotación de la vista respecto a la orientación estándar")
    confianza: float = Field(..., ge=0.0, le=1.0)
    descripcion: str = Field(default="", description="Descripción visual de la vista y componentes visibles")


class TipoCota(str, Enum):
    LONGITUD = "longitud"
    DIAMETRO = "diametro"
    RADIO = "radio"
    ANGULO = "angulo"
    ESPESOR = "espesor"
    DISTANCIA_ENTRE_CENTROS = "distancia_entre_centros"
    OTRO = "otro"


class CotaDetectada(BaseModel):
    id: str = Field(..., description="ID de la cota (ej. cota_1, cota_longitud_total)")
    texto_crudo: str = Field(..., description="Texto literal leído en el plano (ej. '78', 'φ4', '135°')")
    valor_numerico: float = Field(..., description="Valor numérico interpretado")
    unidad: str = Field(default="mm", description="Unidad de medida (mm, grados, etc.)")
    tipo: TipoCota
    vista_asociada: Optional[str] = Field(None, description="ID de la vista en la que aparece la cota")
    geometria_medida: str = Field(..., description="Descripción precisa del elemento que mide (ej. 'ancho interior perfil en U')")
    confianza: float = Field(..., ge=0.0, le=1.0)
    bbox: Optional[BoundingBox] = None


class CuadroRotulacion(BaseModel):
    titulo: Optional[str] = None
    material: Optional[str] = None
    tratamiento: Optional[str] = None
    escala: Optional[str] = None
    autor: Optional[str] = None
    fecha: Optional[str] = None
    numero_plano: Optional[str] = None
    institucion_o_empresa: Optional[str] = None
    confianza: float = Field(default=0.8, ge=0.0, le=1.0)


class SimboloNota(BaseModel):
    id: str
    tipo: str = Field(..., description="acabado, soldadura, doblado, tolerancia, nota_general")
    texto: str
    vista_asociada: Optional[str] = None
    confianza: float = Field(default=0.8, ge=0.0, le=1.0)


class InconsistenciaPercepcion(BaseModel):
    id: str
    descripcion: str
    severidad: str = Field(default="media", description="alta, media, baja")
    elementos_involucrados: List[str] = Field(default_factory=list)


class PercepcionResult(BaseModel):
    """Salida estructurada del Agente de Percepción Visual (percepcion.json)."""
    job_id: str
    archivo_origen: str
    orientacion_detectada_grados: float = Field(default=0.0, description="Rotación global del plano (0, 90, 180, 270)")
    cuadro_rotulacion: CuadroRotulacion = Field(default_factory=CuadroRotulacion)
    vistas: List[VistaDetectada] = Field(default_factory=list)
    cotas: List[CotaDetectada] = Field(default_factory=list)
    simbolos_y_notas: List[SimboloNota] = Field(default_factory=list)
    inconsistencias_detectadas: List[InconsistenciaPercepcion] = Field(default_factory=list)
    observaciones_generales: str = ""

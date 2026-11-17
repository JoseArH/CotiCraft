from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional, Union
from pydantic import BaseModel, Field


class OrigenDato(str, Enum):
    USUARIO = "usuario"
    COTAS_PLANO = "cotas_plano"
    GEOMETRIA_VECTORIAL = "geometria_vectorial"
    OCR = "ocr"
    VISION = "vision"
    SUPUESTO = "supuesto"


class ParametroNombrado(BaseModel):
    nombre: str = Field(..., description="Nombre del parámetro (ej. 'W', 'H', 'L', 'T', 'R_DOBLEZ', 'DIA_AGUJERO')")
    valor: Union[float, int, str] = Field(..., description="Valor numérico o expresión (ej. 40.0, 'W - 2*T')")
    unidad: str = Field(default="mm", description="mm, deg, etc.")
    origen: OrigenDato
    confianza: float = Field(..., ge=0.0, le=1.0)
    descripcion: str = Field(default="", description="Significado del parámetro")
    expresion: Optional[str] = None


class SistemaCoordenadas(BaseModel):
    origen: List[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    eje_x: List[float] = Field(default_factory=lambda: [1.0, 0.0, 0.0])
    eje_y: List[float] = Field(default_factory=lambda: [0.0, 1.0, 0.0])
    eje_z: List[float] = Field(default_factory=lambda: [0.0, 0.0, 1.0])


class EspecificacionMaterial(BaseModel):
    tipo: str = Field(default="chapa_metalica", description="chapa_metalica | solido_mecanizado | plastico")
    nombre: str = Field(default="Acero Cool Rolled", description="Nombre del material especificado")
    espesor: Union[float, str] = Field(..., description="Espesor nominal o parámetro 'T'")
    k_factor: Optional[float] = Field(default=0.44, description="Factor K de doblado")
    radio_doblado_interior: Optional[Union[float, str]] = Field(default=2.0, description="Radio interior de doblez")
    desahogo_esquinas: Optional[str] = Field(default="tear", description="notch | round | rectangular | tear")
    origen_espesor: OrigenDato = OrigenDato.SUPUESTO


class TipoOperacion(str, Enum):
    SKETCH = "sketch"
    EXTRUSION = "extrusion"
    DOBLEZ = "doblez"
    PESTANA = "pestana"
    AGUJERO = "agujero"
    CORTE = "corte"
    PATRON = "patron"
    REDONDEO = "redondeo"
    CHAFLAN = "chaflan"


class OperacionParametrica(BaseModel):
    id: str = Field(..., description="ID único secuencial de la operación (ej. op_01_sketch_base)")
    tipo: TipoOperacion
    descripcion: str
    plano_o_cara: str = Field(default="XY", description="Plano de referencia ('XY', 'XZ', 'YZ') o cara del modelo")
    parametros: Dict[str, Any] = Field(default_factory=dict, description="Parámetros específicos de la operación")
    expresiones_referenciadas: List[str] = Field(default_factory=list, description="Parámetros usados en fórmulas")


class Ambiguedad(BaseModel):
    id: str
    descripcion: str
    como_se_estimo_o_midio: str
    valor_estimado: Any
    opciones_posibles: List[Any] = Field(default_factory=list)
    impacto: str = Field(default="medio", description="critico, alto, medio, bajo")
    requiere_confirmacion_usuario: bool = True


class Supuesto(BaseModel):
    id: str
    parametro_afectado: str
    valor_asumido: Any
    justificacion: str
    nivel_confianza: float = Field(..., ge=0.0, le=1.0)


class FuenteDato(BaseModel):
    origen: str
    valor: Any
    referencia: str


class Contradiccion(BaseModel):
    id: str
    elemento: str
    fuente_a: FuenteDato
    fuente_b: FuenteDato
    diferencia: str
    resolucion_propuesta: str
    estado: str = Field(default="pendiente_confirmacion", description="pendiente_confirmacion | confirmada | resuelta")


class ModelSpec(BaseModel):
    """Representación Intermedia (model_spec.json)."""
    job_id: str
    nombre_pieza: str
    unidades: str = Field(default="mm")
    reglas_prioridad: str = "lo que escribo yo > cotas escritas en el plano > geometría vectorial exacta > medidas por píxel"
    sistema_coordenadas: SistemaCoordenadas = Field(default_factory=SistemaCoordenadas)
    material: EspecificacionMaterial
    parametros: Dict[str, ParametroNombrado] = Field(default_factory=dict)
    operaciones: List[OperacionParametrica] = Field(default_factory=list)
    ambiguedades: List[Ambiguedad] = Field(default_factory=list)
    supuestos: List[Supuesto] = Field(default_factory=list)
    contradicciones: List[Contradiccion] = Field(default_factory=list)
    resumen_para_usuario: str = Field(default="", description="Resumen en lenguaje claro para aprobación previa al 3D")
    aprobado_por_usuario: bool = False

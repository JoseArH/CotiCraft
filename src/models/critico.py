from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ComparacionVista(BaseModel):
    vista: str = Field(..., description="frente, planta, lateral, isometrica")
    ruta_render: str
    ruta_referencia_recorte: Optional[str] = None
    similitud_estimada: float = Field(..., ge=0.0, le=1.0)
    coincide_silueta: bool = True
    coinciden_agujeros: bool = True
    discrepancias_visuales: List[str] = Field(default_factory=list)


class DesviacionDimension(BaseModel):
    elemento: str
    valor_esperado: float
    valor_medido: float
    error_absoluto_mm: float
    tolerancia_max_mm: float = 0.1
    dentro_de_tolerancia: bool


class VerificacionAgujero(BaseModel):
    id: str
    posicion_esperada: List[float]
    posicion_medida: List[float]
    desviacion_posicion_mm: float
    diametro_esperado: float
    diametro_medido: float
    error_diametro_mm: float
    dentro_de_tolerancia: bool


class Discrepancia(BaseModel):
    id: str
    severidad: str = Field(..., description="critica, mayor, menor")
    categoria: str = Field(..., description="dimensional, visual, topologica, manufacturabilidad")
    descripcion: str
    elemento_afectado: str
    valor_actual: Any
    valor_deseado: Any
    accion_correctiva_sugerida: str


class CriticoResult(BaseModel):
    """Informe del Crítico Visual y Dimensional (critico.json)."""
    job_id: str
    iteracion: int = Field(..., ge=1, le=5)
    aprobado: bool
    tolerancia_aplicada_mm: float = 0.1
    bounding_box_modelo: Dict[str, float] = Field(default_factory=dict, description="dx, dy, dz medidos")
    bounding_box_esperado: Dict[str, float] = Field(default_factory=dict, description="dx, dy, dz esperados")
    desviaciones_dimensiones: List[DesviacionDimension] = Field(default_factory=list)
    verificacion_agujeros: List[VerificacionAgujero] = Field(default_factory=list)
    volumen_medido_cm3: Optional[float] = None
    comparaciones_vistas: List[ComparacionVista] = Field(default_factory=list)
    discrepancias: List[Discrepancia] = Field(default_factory=list)
    instrucciones_para_interprete: Optional[str] = None
    resumen_para_usuario: str = ""

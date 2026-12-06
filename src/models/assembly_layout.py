from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ClasificacionProyecto(BaseModel):
    """Clasificación ingenieril del proyecto para trazabilidad y reporte Excel."""
    tipo_proyecto: str = Field(
        default="Conjunto Constructivo Industrial",
        description="Ej: Estructura Metálica (Nave/Pórtico), Gabinete en Chapa Metálica, Escalera Industrial, Mobiliario, Conjunto Mecánico",
    )
    area_expertise: str = Field(
        default="Metalmecánica",
        description="Ej: Metalmecánica / Estructuras, Chapa Metálica / Calderería, Carpintería / Mobiliario, Mecánica Industrial",
    )
    subsector: str = Field(default="Fabricación Industrial")
    resumen_ejecutivo: str = Field(default="")
    materiales_detectados: List[str] = Field(default_factory=list)


class SegmentoTrayectoria(BaseModel):
    """Segmento 3D elemental (tramo recto o arco circular) de una viga/carril curvo."""
    tipo: str = Field(..., description="line | arc")
    inicio_mm: List[float] = Field(..., description="[x, y, z] inicio en mm")
    fin_mm: List[float] = Field(..., description="[x, y, z] fin en mm")
    punto_medio_mm: Optional[List[float]] = Field(
        default=None,
        description="[xm, ym, zm] punto intermedio exacto sobre el arco circular (para sketch.arc.three_point)",
    )


class InstanciaEnsamblaje(BaseModel):
    """Ubicación 3D exacta de una ocurrencia individual de pieza dentro del ensamblaje maestro."""
    instance_id: str
    part_code: str
    nombre_pieza: str
    marca_cliente: Optional[str] = None
    posicion_mm: List[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0], description="[x, y, z] inicio/origen en mm")
    punto_fin_mm: Optional[List[float]] = Field(
        default=None,
        description="[x2, y2, z2] punto final en mm para perfiles/miembros lineales 3D",
    )
    rotacion_deg: List[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0], description="[rx, ry, rz] en grados")
    angulo_perfil_deg: float = Field(default=0.0, description="Giro axial del perfil alrededor de su eje longitudinal")
    longitud_mm: Optional[float] = None
    trayectoria_curva: List[SegmentoTrayectoria] = Field(
        default_factory=list,
        description="Lista ordenada de segmentos [line/arc] para vigas o carriles curvos barridos con solid.sweep",
    )
    zona_o_eje: str = Field(default="")
    modo_ubicacion: str = Field(
        default="kit_ordenado",
        description="exacta_3d | reconstruida_vistas | inferida_ia | kit_ordenado",
    )
    confianza: float = Field(default=0.85, ge=0.0, le=1.0)


class PiezaCatalogo(BaseModel):
    """Definición única de pieza en el BOM del conjunto (con cantidad real y propiedades de ingeniería)."""
    numero: int
    part_code: str
    sub_job_id: str
    marca_cliente: Optional[str] = None
    nombre_base: str
    nombre_con_cantidad: str = Field(
        ...,
        description="Nombre final aplicando convención cliente/perfil + _<cantidad> cuando cantidad > 1",
    )
    cantidad: int = Field(default=1, ge=1)
    familia_pieza: str
    subtipo_pieza: str
    material: str = "Acero Estructural S275JR"
    espesor_mm: Optional[float] = None
    largo_mm: Optional[float] = None
    ancho_mm: Optional[float] = None
    alto_mm: Optional[float] = None
    peso_unitario_kg: Optional[float] = None
    peso_total_kg: Optional[float] = None
    longitud_total_m: Optional[float] = None
    area_superficial_m2: Optional[float] = None
    procesos_sugeridos: List[str] = Field(default_factory=list)
    que_estoy_viendo: str = ""
    observaciones: str = ""
    confianza: float = Field(default=0.9, ge=0.0, le=1.0)


class AssemblyLayout(BaseModel):
    """Mapa completo de ensamblaje 3D + BOM estructurado (assembly_layout.json)."""
    job_id: str
    archivo_origen: str
    clasificacion: ClasificacionProyecto = Field(default_factory=ClasificacionProyecto)
    modo_ensamblaje: str = Field(
        default="kit_ordenado",
        description="reconstruido_3d | directo_3d | hibrido_parcial | kit_ordenado",
    )
    total_piezas_unicas: int = 0
    total_instancias: int = 0
    peso_total_estimado_kg: float = 0.0
    bounding_box_mm: Dict[str, float] = Field(default_factory=dict)
    piezas: List[PiezaCatalogo] = Field(default_factory=list)
    instancias: List[InstanciaEnsamblaje] = Field(default_factory=list)
    notas_ensamblaje: List[str] = Field(default_factory=list)
    interferencias: List[Dict[str, Any]] = Field(default_factory=list)
    vistas_referencia_recortes: Dict[str, str] = Field(
        default_factory=dict,
        description="Rutas a recortes limpios PNG de las vistas principales del plano cliente para auditoría visual",
    )
    validacion_ensamblaje: Dict[str, Any] = Field(
        default_factory=dict,
        description="Resultado de validación geométrica y auditoría visual del ensamblaje 3D",
    )

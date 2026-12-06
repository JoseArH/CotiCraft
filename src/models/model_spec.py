from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional, Union
from pydantic import BaseModel, Field

from .cad_ir import CadProgram, ExpectedVerification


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
    tipo: str = Field(
        default="chapa_metalica",
        description="chapa_metalica | perfil_estructural | tuberia_conducto | plastico_moldeado | madera_carpinteria | solido_mecanizado"
    )
    nombre: str = Field(default="Acero Cool Rolled", description="Nombre del material especificado")
    espesor: Union[float, str] = Field(..., description="Espesor nominal o parámetro 'T'")
    k_factor: Optional[float] = Field(default=0.44, description="Factor K de doblado (para chapa metálica)")
    radio_doblado_interior: Optional[Union[float, str]] = Field(default=2.0, description="Radio interior de doblez o curvatura")
    desahogo_esquinas: Optional[str] = Field(default="tear", description="notch | round | rectangular | tear")
    origen_espesor: OrigenDato = OrigenDato.SUPUESTO


class EstrategiaConstruccion(BaseModel):
    """Define el contexto general de la pieza ('¿Qué estoy viendo?') y la estrategia de construcción en SolidCraft."""
    que_estoy_viendo: str = Field(
        default="",
        description="Explicación clara del objeto físico identificado y por qué no debe modelarse como un simple sólido extruido"
    )
    familia_pieza: str = Field(
        default="chapa_metalica",
        description="chapa_metalica | perfil_estructural | tuberia_conducto | plastico_moldeado | madera_carpinteria | solido_mecanizado"
    )
    subtipo_pieza: str = Field(
        default="general",
        description="Subtipo específico (ej. canal_chapa_plegada, cubierta_plegada_con_lengueta, canal_estructural_c, tubo_doblado, carcasa_plastica_fillets, tablero_madera)"
    )
    enfoque_modelado: str = Field(
        default="chapa_nativa",
        description="Estrategia CAD (ej. chapa_nativa_flange_unfold, miembro_estructural_frame, barrido_tubo_pipe, solido_fillet_shell, tablero_carpinteria_rebajes)"
    )
    comandos_solidcraft_clave: List[str] = Field(
        default_factory=list,
        description="Comandos reales del catálogo de SolidCraft que materializan la pieza (ej. sheet.manage_rules, sheet.flange, sheet.unfold, sheet.refold, sheet.flat_pattern)"
    )
    antipatrones_evitados: List[str] = Field(
        default_factory=list,
        description="Errores de interpretación evitados (ej. 'No extruir un perfil en C cerrado con solid.extrude sin radios de plegado', 'No unir faldones como bloques macizos')"
    )


class TipoOperacion(str, Enum):
    # Operaciones clásicas y de boceto
    SKETCH = "sketch"
    EXTRUSION = "extrusion"
    DOBLEZ = "doblez"
    PESTANA = "pestana"
    AGUJERO = "agujero"
    CORTE = "corte"
    PATRON = "patron"
    REDONDEO = "redondeo"
    CHAFLAN = "chaflan"
    # Operaciones avanzadas de Chapa Metálica (sheet.*)
    REGLA_CHAPA = "regla_chapa"
    CARA_BASE_CHAPA = "cara_base_chapa"
    PESTANA_CONTORNO = "pestana_contorno"
    PESTANA_ARISTA = "pestana_arista"
    PLIEGUE_CHAPA = "pliegue_chapa"
    DESPLEGAR_CHAPA = "desplegar_chapa"
    REPLEGAR_CHAPA = "replegar_chapa"
    DOBLADILLO_CHAPA = "dobladillo_chapa"
    DESARROLLO_PLANO = "desarrollo_plano"
    # Operaciones de Perfiles Estructurales / Canales (frame.*)
    MIEMBRO_ESTRUCTURAL = "miembro_estructural"
    TAPA_EXTREMO = "tapa_extremo"
    # Operaciones de Tuberías, Plásticos y Madera (solid.*)
    TUBERIA = "tuberia"
    BARRIDO = "barrido"
    REVOLUCION = "revolucion"
    VACIADO_SHELL = "vaciado_shell"
    REBAJE_MADERA = "rebaje_madera"


class OperacionParametrica(BaseModel):
    id: str = Field(..., description="ID único secuencial de la operación (ej. op_01_reglas_chapa)")
    tipo: TipoOperacion
    comando_mcp: Optional[str] = Field(
        default=None,
        description="Comando exacto del catálogo de SolidCraft (ej. 'sheet.manage_rules', 'sheet.flange', 'sheet.unfold', 'sheet.refold', 'frame.member', 'solid.pipe', 'solid.shell', 'solid.fillet')"
    )
    descripcion: str
    plano_o_cara: str = Field(default="XY", description="Plano de referencia ('XY', 'XZ', 'YZ') o cara/arista del modelo")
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
    """Representación Intermedia (model_spec.json) de Gravity v3."""
    job_id: str
    nombre_pieza: str
    unidades: str = Field(default="mm")
    reglas_prioridad: str = "lo que escribo yo > cotas escritas en el plano > geometría vectorial exacta > medidas por píxel"
    estrategia: EstrategiaConstruccion = Field(
        default_factory=EstrategiaConstruccion,
        description="Contexto general de la pieza ('¿Qué estoy viendo?') y estrategia de pasos para SolidCraft"
    )
    sistema_coordenadas: SistemaCoordenadas = Field(default_factory=SistemaCoordenadas)
    material: EspecificacionMaterial
    parametros: Dict[str, ParametroNombrado] = Field(default_factory=dict)
    operaciones: List[OperacionParametrica] = Field(default_factory=list)
    ambiguedades: List[Ambiguedad] = Field(default_factory=list)
    supuestos: List[Supuesto] = Field(default_factory=list)
    contradicciones: List[Contradiccion] = Field(default_factory=list)
    resumen_para_usuario: str = Field(default="", description="Resumen en lenguaje claro para aprobación previa al 3D")
    aprobado_por_usuario: bool = False
    cad_program: Optional[CadProgram] = Field(
        default=None,
        description="Programa constructivo IR composicional para compilación universal (flujo PDF/Imagen heredado)",
    )
    solidcraft_script: Optional[List[Dict[str, Any]]] = Field(
        default=None,
        description="Secuencia nativa de comandos SolidCraft 0.49.1 (con soporte de expresiones paramétricas)",
    )
    verificacion_esperada: Optional[ExpectedVerification] = Field(
        default=None,
        description="Expectativas metrológicas declaradas por el diseñador visual para el Crítico",
    )
    origen_interpretacion: str = Field(
        default="ia_multimodal",
        description="ia_multimodal | dxf_determinista | error_sin_ia",
    )
    error_interpretacion: Optional[str] = Field(
        default=None,
        description="Detalle de error cuando no fue posible interpretar por falta de IA o cuota agotada",
    )

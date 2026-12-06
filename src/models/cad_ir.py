from __future__ import annotations

import ast
import math
import operator
import re
from typing import Any, Dict, List, Literal, Optional, Union
from pydantic import BaseModel, Field


class EdgeSelector(BaseModel):
    """Selector semántico y geométrico de aristas sobre el B-Rep vivo de SolidCraft."""

    near: Optional[List[Union[float, int, str]]] = Field(
        default=None,
        description="Coordenada aproximada [x, y, z] de referencia para elegir la arista más cercana",
    )
    axis: Optional[Literal["X", "Y", "Z"]] = Field(
        default=None,
        description="Filtra aristas paralelas al eje X, Y o Z",
    )
    at_x: Optional[Union[Literal["min", "max", "mid"], float, int, str]] = Field(
        default=None,
        description="Filtro por posición X: 'min', 'max', 'mid' o coordenada/expresión",
    )
    at_y: Optional[Union[Literal["min", "max", "mid"], float, int, str]] = Field(
        default=None,
        description="Filtro por posición Y: 'min', 'max', 'mid' o coordenada/expresión",
    )
    at_z: Optional[Union[Literal["min", "max", "mid"], float, int, str]] = Field(
        default=None,
        description="Filtro por posición Z: 'min', 'max', 'mid' o coordenada/expresión",
    )
    min_length: Optional[Union[float, int, str]] = Field(
        default=None,
        description="Longitud mínima de arista en mm",
    )
    max_length: Optional[Union[float, int, str]] = Field(
        default=None,
        description="Longitud máxima de arista en mm",
    )
    select_all_matching: bool = Field(
        default=False,
        description="Si es True devuelve todas las aristas que cumplen el filtro (en vez de solo la mejor)",
    )
    index: Optional[int] = Field(
        default=None,
        description="Índice explícito de arista devuelto por model.edges",
    )


class FaceSelector(BaseModel):
    """Selector semántico y geométrico de caras sobre el B-Rep vivo de SolidCraft."""

    near: Optional[List[Union[float, int, str]]] = Field(
        default=None,
        description="Coordenada aproximada [x, y, z] de referencia sobre la cara",
    )
    normal: Optional[List[float]] = Field(
        default=None,
        description="Vector normal esperado [nx, ny, nz] para caras planas",
    )
    at_x: Optional[Union[Literal["min", "max"], float, int, str]] = None
    at_y: Optional[Union[Literal["min", "max"], float, int, str]] = None
    at_z: Optional[Union[Literal["min", "max"], float, int, str]] = None
    largest: bool = Field(
        default=False,
        description="Si es True selecciona la cara de mayor área que cumpla los filtros",
    )
    name: Optional[str] = Field(
        default=None,
        description="Nombre exacto de cara devuelto por model.faces",
    )


CAD_IR_OPS = frozenset({
    "sheet_rules",
    "sheet_base",
    "sheet_contour",
    "sheet_edge_flange",
    "sheet_tab",
    "sheet_fold",
    "sheet_hem",
    "sheet_perforate",
    "sheet_unfold_cut_refold",
    "sheet_recognize",
    "sheet_corner_chamfer",
    "sheet_flat_pattern",
    "sheet_export_dxf",
    "insert_dxf",
    "extrude",
    "revolve",
    "hole",
    "slot",
    "fillet",
    "chamfer",
    "shell",
    "pipe",
    "sweep",
    "loft",
    "frame_member",
    "pattern_rectangular",
    "pattern_circular",
    "mirror",
    "insert_pdf_svg",
    "trace_image_silhouette",
    "raw_solidcraft",
})


class CadStep(BaseModel):
    """Paso constructivo declarativo dentro del programa CAD IR."""

    id: str = Field(..., description="Identificador único del paso (ej. step_01_base)")
    op: str = Field(..., description="Primitiva CAD IR (ej. sheet_contour, extrude, hole, insert_pdf_svg)")
    description: str = Field(default="", description="Descripción técnica del paso")
    params: Dict[str, Any] = Field(default_factory=dict, description="Parámetros o selectores semánticos del paso")


class CadProgram(BaseModel):
    """Programa CAD composicional independiente de plantillas fijas."""

    coordinate_notes: str = Field(
        default="",
        description="Convención de ejes y origen de referencia usada por todos los pasos",
    )
    steps: List[CadStep] = Field(default_factory=list)


class ExpectedVerification(BaseModel):
    """Expectativas metrológicas declaradas por el diseñador visual para el Crítico."""

    bbox_mm: Optional[List[float]] = Field(
        default=None,
        description="Dimensiones exteriores esperadas [dx, dy, dz] en mm",
    )
    is_sheet_metal: bool = Field(
        default=False,
        description="True si el cuerpo resultante debe validarse como chapa metálica nativa",
    )
    expected_holes_count: Optional[int] = Field(
        default=None,
        description="Cantidad aproximada de perforaciones/agujeros cilíndricos esperados",
    )
    expected_bends_count: Optional[int] = Field(
        default=None,
        description="Cantidad aproximada de pliegues esperados en chapa metálica",
    )
    critical_checks: List[str] = Field(
        default_factory=list,
        description="Lista de rasgos críticos que el auditor visual debe verificar",
    )


_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}

_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_MATH_FUNCS = {
    "min": min,
    "max": max,
    "abs": abs,
    "round": round,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "atan2": math.atan2,
    "radians": math.radians,
    "degrees": math.degrees,
}

_MATH_CONSTS = {
    "pi": math.pi,
    "PI": math.pi,
    "e": math.e,
}

_COMMA_DECIMAL_RE = re.compile(r"^\s*[+-]?\d+,\d+\s*$")
_UNIT_LITERAL_RE = re.compile(r"^\s*([+-]?\d+(?:[.,]\d+)?)\s*(?:deg|°|mm)\s*$", re.IGNORECASE)


class _UnresolvedExpr(Exception):
    """Señal interna para retornar el texto original si no es expresión numérica evaluable."""


def _eval_ast_node(node: ast.AST, env: Dict[str, float]) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body, env)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise _UnresolvedExpr()
        return float(node.value)
    if isinstance(node, ast.Name):
        if node.id in env:
            return float(env[node.id])
        if node.id in _MATH_CONSTS:
            return float(_MATH_CONSTS[node.id])
        raise _UnresolvedExpr()
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return float(_UNARY_OPS[type(node.op)](_eval_ast_node(node.operand, env)))
    if isinstance(node, ast.BinOp):
        op_type = type(node.op)
        left = _eval_ast_node(node.left, env)
        right = _eval_ast_node(node.right, env)
        if op_type is ast.Pow:
            if abs(right) > 100:
                raise _UnresolvedExpr()
            return float(left ** right)
        if op_type in _BIN_OPS:
            if op_type in (ast.Div, ast.FloorDiv, ast.Mod) and right == 0:
                raise _UnresolvedExpr()
            return float(_BIN_OPS[op_type](left, right))
        raise _UnresolvedExpr()
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn_name = node.func.id
        if fn_name not in _MATH_FUNCS or node.keywords:
            raise _UnresolvedExpr()
        args = [_eval_ast_node(arg, env) for arg in node.args]
        return float(_MATH_FUNCS[fn_name](*args))
    raise _UnresolvedExpr()


def eval_expr(val: Any, param_values: Dict[str, float]) -> Any:
    """
    Evalúa de forma segura expresiones aritméticas paramétricas en strings, listas o dicts.
    Si un string no es una expresión matemática resoluble (ej. 'XY', 'cut', rutas), se devuelve intacto.
    """
    if isinstance(val, bool) or val is None:
        return val
    if isinstance(val, (int, float)):
        return val
    if isinstance(val, list):
        return [eval_expr(item, param_values) for item in val]
    if isinstance(val, tuple):
        return [eval_expr(item, param_values) for item in val]
    if isinstance(val, dict):
        return {k: eval_expr(v, param_values) for k, v in val.items()}
    if not isinstance(val, str):
        return val

    s = val.strip()
    if not s:
        return val
    if s in param_values:
        return float(param_values[s])
    if _COMMA_DECIMAL_RE.match(s):
        return float(s.replace(",", "."))
    unit_m = _UNIT_LITERAL_RE.match(s)
    if unit_m:
        return float(unit_m.group(1).replace(",", "."))

    try:
        tree = ast.parse(s, mode="eval")
        res = _eval_ast_node(tree, param_values)
        if math.isnan(res) or math.isinf(res):
            return val
        return round(res, 6)
    except (_UnresolvedExpr, SyntaxError, TypeError, ValueError, ZeroDivisionError, OverflowError):
        return val

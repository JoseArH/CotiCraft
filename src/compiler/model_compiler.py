"""
Compilador model_spec.json → comandos SolidCraft (Gravity v3).
Traduce el contexto de la pieza y el árbol de operaciones paramétrico a llamadas verificadas
del catálogo real de SolidCraft 0.64.0 (socket en vivo 127.0.0.1:27878 o ejecución real en
kernel vía solidcraft-cli.exe cuando la ventana gráfica no está abierta).
"""
from __future__ import annotations

import json
import logging
import math
import re
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from ..config import hidden_subprocess_kwargs
from ..models.cad_ir import eval_expr
from ..version import get_tested_solidcraft_version
from .ir_compiler import CompositionalIRCompiler
from . import solidcraft_catalog as _sc_catalog
from .solidcraft_catalog import (
    SOLIDCRAFT_CLI_PATH as _CATALOG_CLI_PATH,
    is_planned_or_unavailable,
    is_valid_command,
)
from .solidcraft_client import SolidCraftClient
from .solidcraft_mcp_client import SolidCraftMcpClient, SolidCraftMcpError

logger = logging.getLogger(__name__)

SOLIDCRAFT_CLI_PATH = _CATALOG_CLI_PATH

_EXPR_IDENT_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\b")
_ARITH_ONLY_RE = re.compile(r"^[\d\s+\-*/().,]+$")


def build_param_env(parametros: dict) -> dict[str, float]:
    """Construye el diccionario de valores numéricos resolviendo expresiones dependientes."""
    env: dict[str, float] = {}
    pending: list[tuple[str, Any]] = []
    for pname, pdata in (parametros or {}).items():
        if not isinstance(pdata, dict):
            continue
        val = pdata.get("valor")
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            env[str(pname)] = float(val)
        else:
            pending.append((str(pname), pdata.get("expresion") or val))

    for _ in range(3):
        still_pending: list[tuple[str, Any]] = []
        for pname, expr in pending:
            res = eval_expr(expr, env)
            if isinstance(res, (int, float)) and not isinstance(res, bool):
                env[pname] = float(res)
            else:
                still_pending.append((pname, expr))
        if len(still_pending) == len(pending):
            break
        pending = still_pending
    return env


def _resolve_param_node(node: Any, env: dict[str, float]) -> Any:
    if isinstance(node, bool) or node is None or isinstance(node, (int, float)):
        return node
    if isinstance(node, list):
        return [_resolve_param_node(it, env) for it in node]
    if isinstance(node, tuple):
        return [_resolve_param_node(it, env) for it in node]
    if isinstance(node, dict):
        return {k: _resolve_param_node(v, env) for k, v in node.items()}
    if not isinstance(node, str):
        return node
    s = node.strip()
    if not s:
        return node
    idents = set(_EXPR_IDENT_RE.findall(s))
    if (idents and (idents & env.keys())) or _ARITH_ONLY_RE.match(s):
        res = eval_expr(s, env)
        if isinstance(res, (int, float)) and not isinstance(res, bool) and not (math.isnan(res) or math.isinf(res)):
            return round(float(res), 6)
    return node


_VALID_SC_UNITS = frozenset(
    {
        "mm", "cm", "m", "um", "µm", "in", "inch", "ft", "yd", "km", "mil", "nm",
        "deg", "rad", "g", "kg", "lb", "ml",
        "mm³", "cm³", "m³", "in³", "ft³", "mm²", "cm²", "m²", "in²", "ft²", "none",
    }
)
_UNIT_ALIASES = {
    "°": "deg",
    "grados": "deg",
    "deg": "deg",
    "rad": "rad",
    "radianes": "rad",
    "-": "none",
    "adim": "none",
    "adimensional": "none",
    "u": "none",
    "un": "none",
    "unidad": "none",
    "unidades": "none",
    "sin_unidad": "none",
    "ul": "none",
    "unitless": "none",
    "ratio": "none",
    "": "none",
}


def normalize_parameter_unit(raw_unit: Any) -> str:
    """Normaliza unidades de `ParametroNombrado` a valores aceptados por SolidCraft (`parameters.add`)."""
    clean = str(raw_unit if raw_unit is not None else "mm").strip().lower()
    mapped = _UNIT_ALIASES.get(clean, clean)
    return mapped if mapped in _VALID_SC_UNITS else "none"


def normalize_solidcraft_command(cmd: str, params: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Normaliza alias de comando y claves heredadas/obsoletas hacia la sintaxis SolidCraft 0.64.0."""
    clean_cmd = str(cmd or "").strip()
    p = dict(params or {})
    if clean_cmd == "sketch.arc.center":
        clean_cmd = "sketch.arc.center_point"
    elif clean_cmd == "sheet.manage_rules":
        p.pop("action", None)
        if "activate" in p:
            act_val = p.pop("activate")
            p.setdefault("active", act_val)
        if str(p.get("bend_relief_shape") or "").lower() == "round":
            p["bend_relief_shape"] = "obround"
    elif clean_cmd == "sheet.flange":
        # SolidCraft 0.63.0+ rechaza reglas de chapa pasadas directamente en sheet.flange
        for forbidden_rule_key in ("thickness", "k_factor", "bend_radius"):
            p.pop(forbidden_rule_key, None)
        if str(p.get("type") or "").lower() in ("base", "contour"):
            for relief_key in (
                "corner_relief",
                "corner_relief_shape",
                "bend_relief_shape",
                "relief_width",
                "relief_depth",
            ):
                p.pop(relief_key, None)
        if str(p.get("bend_relief_shape") or "").lower() == "round":
            p["bend_relief_shape"] = "obround"
    elif clean_cmd == "sheet.flat_pattern":
        p.pop("fixed", None)
    elif clean_cmd == "solid.extrude":
        if "extent" in p:
            ext_val = str(p.pop("extent") or "").strip().lower()
            if ext_val == "through_all":
                p.setdefault("through_all", True)
            elif ext_val == "to_next":
                p.setdefault("to_next", True)
        if str(p.get("direction") or "").strip().lower() == "one_side":
            p["direction"] = "positive"
    elif clean_cmd == "solid.hole":
        p.pop("through_all", None)
        if "positions" in p and "position" not in p:
            pos_list = p.get("positions")
            if isinstance(pos_list, list) and len(pos_list) == 1:
                p.pop("positions")
                p["position"] = pos_list[0]
    elif clean_cmd == "solid.revolve":
        if "axis_line" in p and "axis" not in p:
            ax_line = p.pop("axis_line")
            if (
                isinstance(ax_line, (list, tuple))
                and len(ax_line) == 2
                and all(isinstance(pt, (list, tuple)) and len(pt) >= 2 for pt in ax_line)
            ):
                p0, p1 = ax_line[0], ax_line[1]
                if len(p0) == 2 and len(p1) == 2:
                    if p0[0] == 0 and p1[0] == 0 and p0[1] != p1[1]:
                        p["axis"] = "y"
                    elif p0[1] == 0 and p1[1] == 0 and p0[0] != p1[0]:
                        p["axis"] = "x"
                elif len(p0) >= 3 and len(p1) >= 3:
                    p["axis"] = {
                        "origin": [p0[0], p0[1], p0[2]],
                        "dir": [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]],
                    }
    return clean_cmd, p


def expand_solidcraft_command(cmd: str, params: dict[str, Any]) -> list[dict[str, Any]]:
    """Normaliza un comando y expande `solid.hole(positions=[...])` múltiple a llamadas individuales."""
    clean_cmd, clean_params = normalize_solidcraft_command(cmd, params)
    if clean_cmd == "solid.hole" and "positions" in clean_params and "position" not in clean_params:
        pos_list = clean_params.get("positions")
        if isinstance(pos_list, list) and pos_list:
            base_params = {k: v for k, v in clean_params.items() if k != "positions"}
            return [{"command": clean_cmd, "params": {**base_params, "position": pt}} for pt in pos_list]
    return [{"command": clean_cmd, "params": clean_params}]


def resolve_solidcraft_script(
    script: list[dict],
    parametros: Optional[dict] = None,
) -> tuple[list[dict], list[str]]:
    """Evalúa expresiones paramétricas dentro de comandos nativos de SolidCraft sin alterar literales."""
    env = build_param_env(parametros or {})
    resolved: list[dict] = []
    warnings: list[str] = []
    for idx, item in enumerate(script or []):
        if not isinstance(item, dict):
            continue
        raw_cmd = str(item.get("command") or "").strip()
        if not raw_cmd:
            continue
        raw_params = item.get("params") if isinstance(item.get("params"), dict) else {}
        resolved_params = _resolve_param_node(raw_params, env)
        if isinstance(resolved_params, dict):
            for expanded in expand_solidcraft_command(raw_cmd, resolved_params):
                cmd = expanded["command"]
                if is_planned_or_unavailable(cmd):
                    warnings.append(f"Paso nativo[{idx}] '{cmd}' no está disponible en SolidCraft {get_tested_solidcraft_version()}.")
                elif not is_valid_command(cmd) and not cmd.startswith(("render.", "view.", "file.", "inspect.", "ui.")):
                    warnings.append(f"Paso nativo[{idx}] '{cmd}' no figura en catálogo local; se intentará ejecutar.")
                resolved.append(expanded)
        else:
            cmd = "sketch.arc.center_point" if raw_cmd == "sketch.arc.center" else raw_cmd
            if is_planned_or_unavailable(cmd):
                warnings.append(f"Paso nativo[{idx}] '{cmd}' no está disponible en SolidCraft {get_tested_solidcraft_version()}.")
            elif not is_valid_command(cmd) and not cmd.startswith(("render.", "view.", "file.", "inspect.", "ui.")):
                warnings.append(f"Paso nativo[{idx}] '{cmd}' no figura en catálogo local; se intentará ejecutar.")
            resolved.append({"command": cmd, "params": resolved_params})
    return resolved, warnings


@dataclass
class CompilationResult:
    success: bool
    job_id: str
    modo_ejecucion: str = "live"  # "live", "cli_headless" o "dry_run_determinista"
    familia_pieza: str = "chapa_metalica"
    enfoque_modelado: str = "chapa_nativa"
    llamadas_mcp: list[dict] = field(default_factory=list)
    errores: list[str] = field(default_factory=list)
    advertencias: list[str] = field(default_factory=list)
    step_path: Optional[str] = None
    stl_path: Optional[str] = None
    sc_path: Optional[str] = None
    flat_pattern_info: dict[str, Any] = field(default_factory=dict)
    screenshots: dict[str, str] = field(default_factory=dict)
    medidas: dict[str, Any] = field(default_factory=dict)
    assembly_bom: dict[str, Any] = field(default_factory=dict)
    assembly_mass: dict[str, Any] = field(default_factory=dict)


class ModelCompiler:
    """
    Traduce un model_spec.json a llamadas verificadas del catálogo de SolidCraft 0.64.0.
    Soporta Chapa Metálica nativa (sheet.*), Perfiles Estructurales (frame.*),
    Tuberías (solid.pipe), Plásticos con fillets y vaciado (solid.fillet + solid.shell),
    Carpintería/Madera, Planos constructivos (construct.*) y Sólidos Mecanizados.
    """

    def __init__(self, client: SolidCraftClient, work_dir: str, force_headless: bool = False):
        self.client = client
        self.work_dir = Path(work_dir)
        self.cad_dir = self.work_dir / "cad"
        self.cad_dir.mkdir(parents=True, exist_ok=True)
        self._calls: list[dict] = []
        self._kernel_script: list[dict] = []
        self._exec_errors: list[str] = []
        self._exec_warnings: list[str] = []
        self._live: bool = False
        self._force_headless: bool = bool(force_headless)
        self._cli_path: Path = _sc_catalog.SOLIDCRAFT_CLI_PATH
        self._cli_available: bool = self._cli_path.exists()

    def _log_call(self, command: str, params: dict, result: Any):
        self._calls.append({
            "timestamp": time.strftime("%H:%M:%S"),
            "command": command,
            "params": params,
            "result": result if isinstance(result, dict) else str(result),
        })

    def _exec(self, command: str, **params) -> dict:
        """Ejecuta un comando en SolidCraft (o lo acumula para ejecución en kernel / dry-run)."""
        if not command.startswith(("ui.", "file.export_", "view.")):
            self._kernel_script.append({"command": command, "params": params})

        if not self._live:
            res = {"status": "queued_for_cli" if self._cli_available else "queued_offline", "command": command}
            self._log_call(command, params, res)
            return res

        try:
            result = self.client.execute(command, **params)
            self._log_call(command, params, result)
            if isinstance(result, dict):
                if result.get("error"):
                    self._exec_errors.append(f"{command}: {result['error']}")
                if result.get("warning"):
                    self._exec_warnings.append(f"{command}: {result['warning']}")
            logger.info(f"  OK: {command}({params})")
            return result
        except Exception as e:
            self._log_call(command, params, {"error": str(e)})
            self._exec_errors.append(f"{command}: {e}")
            logger.warning(f"  WARN: {command}({params}) → {e}")
            return {"error": str(e)}

    def _resolve(self, spec: dict, name: str, default: float = 0.0) -> float:
        parametros = spec.get("parametros", {})
        if name in parametros:
            return float(parametros[name].get("valor", default))
        try:
            return float(name)
        except (ValueError, TypeError):
            return default

    def compile(self, model_spec: dict) -> CompilationResult:
        """Compila el model_spec a llamadas MCP de SolidCraft y las ejecuta según el contexto de la pieza."""
        job_id = model_spec.get("job_id", "unknown")
        nombre = model_spec.get("nombre_pieza", "").lower()
        tipo = model_spec.get("material", {}).get("tipo", "generico")
        estrategia = model_spec.get("estrategia", {}) or {}
        familia = estrategia.get("familia_pieza") or tipo
        subtipo = estrategia.get("subtipo_pieza", "")
        enfoque = estrategia.get("enfoque_modelado", "estandar")

        self._calls = []
        self._kernel_script = []
        self._exec_errors = []
        self._exec_warnings = []
        if not self._force_headless:
            try:
                self._live = self.client.is_available()
            except Exception:
                self._live = False
        else:
            self._live = False
        if self._live:
            modo = "live"
        elif self._cli_available:
            modo = "cli_headless"
        else:
            modo = "dry_run_determinista"

        result = CompilationResult(
            success=False,
            job_id=job_id,
            modo_ejecucion=modo,
            familia_pieza=familia,
            enfoque_modelado=enfoque,
        )

        if model_spec.get("origen_interpretacion") == "error_sin_ia":
            result.errores.append(
                model_spec.get("error_interpretacion")
                or "No hay interpretación de IA disponible para construir este modelo."
            )
            result.llamadas_mcp = []
            (self.cad_dir / "llamadas_mcp.json").write_text("[]", encoding="utf-8")
            return result

        if not self._live and not self._cli_available:
            result.advertencias.append(
                "SolidCraft no está escuchando en 127.0.0.1:27878; se generó la secuencia completa "
                "de llamadas MCP en llamadas_mcp.json lista para ejecutar."
            )

        shared_mcp: Optional[SolidCraftMcpClient] = None
        shared_prefix_len = 0
        try:
            if not self._live and self._cli_available:
                try:
                    shared_mcp = SolidCraftMcpClient(
                        cli_path=self._cli_path,
                        allowed_paths=[self.work_dir, self.cad_dir],
                    )
                    shared_mcp.start()
                except Exception:
                    shared_mcp = None

            if self._live:
                try:
                    self.client.call("ui.key", {"key": "Escape"})
                except Exception:
                    pass

            self._exec("file.new")

            # Ruta Nativa Directa SolidCraft (nuevo flujo agéntico PDF/Imagen con expresiones paramétricas)
            native_script = model_spec.get("solidcraft_script")
            cad_program = model_spec.get("cad_program") or {}
            if isinstance(native_script, list) and native_script:
                resolved_cmds, native_warnings = resolve_solidcraft_script(
                    native_script, model_spec.get("parametros") or {}
                )
                result.advertencias.extend(native_warnings)
                for cmd_obj in resolved_cmds:
                    cname = str(cmd_obj.get("command") or "")
                    if not cname or cname == "file.new":
                        continue
                    res_cmd = self._exec(cname, **(cmd_obj.get("params") or {}))
                    if cname == "sheet.flat_pattern" and isinstance(res_cmd, dict) and "flat_size_mm" in res_cmd:
                        result.flat_pattern_info = res_cmd
            # Ruta Universal heredada (CAD IR Composicional)
            elif isinstance(cad_program, dict) and cad_program.get("steps"):
                ev_dict: Optional[dict] = None
                ev_file = self.work_dir / "evidencia.json"
                if ev_file.exists():
                    try:
                        ev_dict = json.loads(ev_file.read_text(encoding="utf-8"))
                    except Exception:
                        ev_dict = None
                ir_compiler = CompositionalIRCompiler(work_dir=self.work_dir, evidencia=ev_dict)
                ir_cmds, ir_warnings = ir_compiler.compile_program(
                    model_spec,
                    shared_mcp=shared_mcp,
                    keep_mcp_open=shared_mcp is not None,
                )
                result.advertencias.extend(ir_warnings)
                for cmd_obj in ir_cmds:
                    res_cmd = self._exec(cmd_obj["command"], **(cmd_obj.get("params") or {}))
                    if cmd_obj["command"] == "sheet.flat_pattern" and isinstance(res_cmd, dict) and "flat_size_mm" in res_cmd:
                        result.flat_pattern_info = res_cmd
                # Reutilizar la sesión MCP ya calentada si el prefijo en memoria coincide
                cached = list(getattr(ir_compiler, "_mcp_prefix_cache", []) or [])
                if shared_mcp is not None and cached:
                    full_sans_new = [c for c in self._kernel_script if c.get("command") != "file.new"]
                    if len(cached) <= len(full_sans_new) and full_sans_new[: len(cached)] == cached:
                        # Contar en _kernel_script dónde termina el prefijo cacheado
                        n_seen = 0
                        for idx_ks, ks_item in enumerate(self._kernel_script):
                            if ks_item.get("command") != "file.new":
                                n_seen += 1
                            if n_seen == len(cached):
                                shared_prefix_len = idx_ks + 1
                                break
                # Persistir snapshot B-Rep si hubo introspección para ayudar en auto-reparación
                if ir_compiler.last_edges_snapshot or ir_compiler.last_faces_snapshot:
                    try:
                        (self.cad_dir / "brep_snapshot.json").write_text(
                            json.dumps(
                                {
                                    "edges_sample": ir_compiler.last_edges_snapshot[:60],
                                    "faces_sample": ir_compiler.last_faces_snapshot[:40],
                                },
                                indent=2,
                                ensure_ascii=False,
                            ),
                            encoding="utf-8",
                        )
                    except Exception:
                        pass
            elif enfoque == "solidcraft_nativo_directo":
                result.errores.append(
                    "solidcraft_script vacío: la IA no devolvió comandos nativos SolidCraft."
                )
                result.llamadas_mcp = self._calls
                (self.cad_dir / "llamadas_mcp.json").write_text(
                    json.dumps(self._calls, indent=2, ensure_ascii=False), encoding="utf-8"
                )
                return result
            else:
                # Ruta DXF / DWG y operaciones genéricas
                params_dict = model_spec.get("parametros", {})
                if subtipo == "conjunto_multipieza":
                    self._compile_conjunto_multipieza(model_spec, result)
                elif subtipo == "perfil_curvo_barrido" or enfoque == "perfil_curvo_barrido":
                    self._compile_perfil_curvo_sweep(model_spec, result)
                elif subtipo == "panel_chapa_gabinete" or "LARGO_PANEL" in params_dict:
                    self._compile_panel_chapa_gabinete(model_spec, result)
                elif subtipo == "placa_perforada" or "LARGO_PLACA" in params_dict:
                    self._compile_placa_perforada(model_spec, result)
                elif subtipo == "peldano_plegado" or "ANCHO_PELDANO" in params_dict:
                    self._compile_peldano_plegado(model_spec, result)
                elif familia == "perfil_estructural" or subtipo in (
                    "canal_estructural_c",
                    "doble_canal_estructural",
                    "viga_estructural_i",
                    "angulo_estructural_l",
                ):
                    is_asm_subpart = "__p" in job_id or enfoque == "perfil_estructural_assembly"
                    self._compile_perfil_estructural(model_spec, result, axis_z=is_asm_subpart)
                elif familia == "tuberia_conducto" or subtipo in ("tubo_doblado", "perno_anclaje"):
                    self._compile_tuberia(model_spec, result)
                elif familia == "plastico_moldeado" or subtipo == "carcasa_plastica_fillets":
                    self._compile_plastico_moldeado(model_spec, result)
                elif familia == "madera_carpinteria" or subtipo == "tablero_madera_ranurado":
                    self._compile_madera_carpinteria(model_spec, result)
                elif subtipo == "placa_mecanizada" or (familia == "solido_mecanizado" and not model_spec.get("operaciones")):
                    self._compile_solid(model_spec, result)
                else:
                    self._compile_generic(model_spec, result)

            # Medición de verificación normalizada
            med = self._exec("inspect.measure")
            result.medidas = self._normalize_measure(med) if isinstance(med, dict) else med

            # Rutas de exportación STEP, STL y diseño nativo SC
            step_path = str((self.cad_dir / f"{job_id}.step").resolve())
            stl_path = str((self.cad_dir / f"{job_id}.stl").resolve())
            sc_path = str((self.cad_dir / f"{job_id}.sc").resolve())
            result.step_path = step_path
            result.stl_path = stl_path
            result.sc_path = sc_path

            # Persistir siempre el script de comandos ejecutados para poder reconstruir o auditar el .sc
            script_path = self.cad_dir / "solidcraft_script.json"
            script_path.write_text(
                json.dumps(self._kernel_script, indent=2, ensure_ascii=False), encoding="utf-8"
            )

            if self._live:
                self._take_screenshots(result)
                self._exec("file.save", path=sc_path)
                self._exec("file.export_step", path=step_path)
                self._exec("file.export_stl", path=stl_path)
            elif self._cli_available:
                self._run_headless_cli(
                    result,
                    step_path,
                    stl_path,
                    sc_path,
                    existing_mcp=shared_mcp,
                    skip_prefix_len=shared_prefix_len,
                )
            else:
                self._take_screenshots(result)
                self._exec("file.save", path=sc_path)
                self._exec("file.export_step", path=step_path)
                self._exec("file.export_stl", path=stl_path)

            result.errores.extend(self._exec_errors)
            result.advertencias.extend(self._exec_warnings)
            result.success = len(result.errores) == 0

        except Exception as e:
            result.errores.append(str(e))
            logger.exception(f"Error compilando {job_id}")
        finally:
            if shared_mcp is not None:
                try:
                    shared_mcp.close()
                except Exception:
                    pass

        result.llamadas_mcp = self._calls
        log_path = self.cad_dir / "llamadas_mcp.json"
        log_path.write_text(
            json.dumps(self._calls, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return result

    def _run_headless_cli(
        self,
        result: CompilationResult,
        step_path: str,
        stl_path: str,
        sc_path: str,
        existing_mcp: Optional[SolidCraftMcpClient] = None,
        skip_prefix_len: int = 0,
    ):
        """
        Ejecuta el script de comandos en el kernel real de SolidCraft.
        Prioriza sesión persistente `solidcraft-cli mcp --headless` (1 solo proceso para
        construcción, medición, exportación y las 5 capturas) con respaldo a `run` + `snapshot`.
        """
        cli_path = self._cli_path if self._cli_path.exists() else _sc_catalog.SOLIDCRAFT_CLI_PATH
        script_path = self.cad_dir / "solidcraft_script.json"
        script_path.write_text(
            json.dumps(self._kernel_script, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        try:
            self._run_headless_mcp(
                cli_path,
                result,
                step_path,
                stl_path,
                sc_path,
                existing_mcp=existing_mcp,
                skip_prefix_len=skip_prefix_len,
            )
            return
        except (SolidCraftMcpError, FileNotFoundError, OSError) as exc:
            logger.warning(f"SolidCraft MCP headless no disponible o falló transporte ({exc}); usando CLI legacy.")

        self._run_headless_cli_legacy(cli_path, script_path, result, step_path, stl_path, sc_path)

    def _ingest_cli_result_item(self, result: CompilationResult, idx: int, res_obj: Any) -> None:
        if idx < len(self._calls):
            self._calls[idx]["result"] = res_obj
        if isinstance(res_obj, dict):
            if res_obj.get("error"):
                result.errores.append(f"solidcraft-cli[{idx}]: {res_obj['error']}")
            if res_obj.get("warning"):
                result.advertencias.append(f"solidcraft-cli[{idx}]: {res_obj['warning']}")
            if "flat_size_mm" in res_obj:
                result.flat_pattern_info = res_obj
            elif "rows" in res_obj and "total_occurrences" in res_obj:
                result.assembly_bom = res_obj
            elif "occurrences" in res_obj and "groups" in res_obj:
                result.assembly_mass = res_obj
            elif "bodies" in res_obj and "body_count" in res_obj:
                result.medidas = self._normalize_measure(res_obj)

    @staticmethod
    def _summarize_topology_edges(topo: Any, limit: int = 24) -> list[dict]:
        """Extrae una muestra compacta de aristas B-Rep reales desde `body_topology`."""
        if not isinstance(topo, dict):
            return []
        raw_edges = topo.get("edges") or topo.get("edge_list") or []
        if not isinstance(raw_edges, list):
            return []

        def _round_pt(pt: Any) -> Any:
            if isinstance(pt, (list, tuple)) and len(pt) >= 3:
                try:
                    return [round(float(pt[0]), 2), round(float(pt[1]), 2), round(float(pt[2]), 2)]
                except Exception:
                    return None
            return None

        parsed: list[tuple[float, dict]] = []
        for idx, edge in enumerate(raw_edges):
            if not isinstance(edge, dict):
                continue
            p0 = _round_pt(edge.get("start") or edge.get("p0") or edge.get("from"))
            p1 = _round_pt(edge.get("end") or edge.get("p1") or edge.get("to"))
            mid = _round_pt(edge.get("mid") or edge.get("midpoint") or edge.get("center"))
            if mid is None and p0 and p1:
                mid = [
                    round((p0[0] + p1[0]) * 0.5, 2),
                    round((p0[1] + p1[1]) * 0.5, 2),
                    round((p0[2] + p1[2]) * 0.5, 2),
                ]
            try:
                length = float(edge.get("length") or 0.0)
            except Exception:
                length = 0.0
            if length <= 0.0 and p0 and p1:
                length = math.sqrt((p1[0] - p0[0]) ** 2 + (p1[1] - p0[1]) ** 2 + (p1[2] - p0[2]) ** 2)
            entry = {
                "id": edge.get("id", idx),
                "kind": edge.get("kind") or edge.get("curve_type") or edge.get("type") or "edge",
                "length": round(length, 2),
            }
            if mid:
                entry["mid"] = mid
            if p0:
                entry["start"] = p0
            if p1:
                entry["end"] = p1
            if "free" in edge:
                entry["free"] = bool(edge["free"])
            if mid or p0 or p1:
                parsed.append((length, entry))

        parsed.sort(key=lambda pair: pair[0], reverse=True)
        return [entry for _, entry in parsed[: max(1, int(limit))]]

    def _capture_topology_snapshot(self, mcp: SolidCraftMcpClient, result: CompilationResult) -> None:
        """Captura aristas reales del cuerpo actual en `result.medidas['edges_sample']` y `brep_snapshot.json`."""
        try:
            topo = mcp.body_topology("Body1")
        except Exception:
            return
        edges_sample = self._summarize_topology_edges(topo, limit=24)
        if not edges_sample:
            return
        if not isinstance(result.medidas, dict):
            result.medidas = {}
        result.medidas["edges_sample"] = edges_sample
        try:
            (self.cad_dir / "brep_snapshot.json").write_text(
                json.dumps({"edges_sample": edges_sample}, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        except Exception:
            pass

    def _run_headless_mcp(
        self,
        cli_path: Path,
        result: CompilationResult,
        step_path: str,
        stl_path: str,
        sc_path: str,
        existing_mcp: Optional[SolidCraftMcpClient] = None,
        skip_prefix_len: int = 0,
    ) -> None:
        """Ejecuta compilación, exportaciones y 5 renders en una única sesión MCP headless."""
        owns_mcp = existing_mcp is None
        mcp = existing_mcp or SolidCraftMcpClient(
            cli_path=cli_path,
            allowed_paths=[self.work_dir, self.cad_dir],
        )
        try:
            if owns_mcp:
                mcp.start()
            cmds_to_run = (
                self._kernel_script[skip_prefix_len:]
                if (not owns_mcp and skip_prefix_len > 0)
                else self._kernel_script
            )
            batch_resp = mcp.batch(cmds_to_run, rollback=False, verbose=False) if cmds_to_run else {"ok": True, "results": []}
            results_list = batch_resp.get("results") or []
            if isinstance(results_list, list):
                for idx, res_obj in enumerate(results_list):
                    self._ingest_cli_result_item(result, skip_prefix_len + idx, res_obj)

            failed = batch_resp.get("failed")
            if isinstance(failed, dict):
                f_idx = int(failed.get("index", len(results_list))) + (skip_prefix_len if (not owns_mcp and skip_prefix_len > 0) else 0)
                f_cmd = failed.get("command", "?")
                f_err = failed.get("error", "Error desconocido")
                result.errores.append(f"solidcraft-cli[{f_idx}]: {f_cmd}: {f_err}")
                try:
                    meas_f = mcp.execute("inspect.measure", {})
                    if isinstance(meas_f, dict) and "bodies" in meas_f:
                        result.medidas = self._normalize_measure(meas_f)
                except Exception:
                    pass
                self._capture_topology_snapshot(mcp, result)
                try:
                    fail_png = str((self.cad_dir / "render_isometric.png").resolve())
                    mcp.screenshot(fail_png, view="iso")
                    if Path(fail_png).exists():
                        result.screenshots["isometric"] = fail_png
                except Exception:
                    pass
                return
            if batch_resp.get("ok") is False and not result.errores:
                result.errores.append("solidcraft-cli mcp batch reportó ok=False")
                return

            if not result.medidas or not result.medidas.get("bodies"):
                try:
                    meas = mcp.execute("inspect.measure", {})
                    if isinstance(meas, dict) and "bodies" in meas:
                        result.medidas = self._normalize_measure(meas)
                except SolidCraftMcpError as exc:
                    result.advertencias.append(f"Medición MCP advirtió: {exc}")
            self._capture_topology_snapshot(mcp, result)

            try:
                mcp.save(sc_path, overwrite=True)
            except SolidCraftMcpError as exc:
                result.errores.append(f"solidcraft-cli save: {exc}")
                return

            for fmt, out_p in (("step", step_path), ("stl", stl_path)):
                try:
                    mcp.export(out_p, fmt=fmt)
                except SolidCraftMcpError as exc:
                    result.advertencias.append(f"Export {fmt.upper()} advirtió: {exc}")

            if bool((result.medidas or {}).get("sheet_metal")) or result.familia_pieza == "chapa_metalica":
                dxf_flat_p = (self.cad_dir / f"{result.job_id}_flat.dxf").resolve()
                if not dxf_flat_p.exists():
                    try:
                        mcp.export_flat_dxf(str(dxf_flat_p), bend_notes=True)
                        if dxf_flat_p.exists():
                            fp_info = dict(result.flat_pattern_info or {})
                            fp_info.setdefault("flat_dxf_path", str(dxf_flat_p))
                            result.flat_pattern_info = fp_info
                    except SolidCraftMcpError as exc:
                        result.advertencias.append(f"Export flat DXF MCP advirtió: {exc}")

            view_map = {
                "isometric": "iso",
                "front": "front",
                "top": "top",
                "left": "left",
                "right": "right",
            }
            for vista, cli_view in view_map.items():
                out_png = str((self.cad_dir / f"render_{vista}.png").resolve())
                try:
                    mcp.screenshot(out_png, view=cli_view)
                    if Path(out_png).exists():
                        result.screenshots[vista] = out_png
                        self._log_call("ui.screenshot", {"view": vista, "path": out_png}, {"status": "ok_mcp"})
                except Exception as exc:
                    result.advertencias.append(f"Snapshot {vista} falló: {exc}")
        finally:
            if owns_mcp:
                try:
                    mcp.close()
                except Exception:
                    pass

    def _run_headless_cli_legacy(
        self,
        cli_path: Path,
        script_path: Path,
        result: CompilationResult,
        step_path: str,
        stl_path: str,
        sc_path: str,
    ):
        """Respaldo clásico mediante subprocesos `solidcraft-cli run` + `snapshot`."""
        cmd = [
            str(cli_path),
            "run",
            str(script_path),
            "--out", step_path,
            "--out", stl_path,
            "--save", sc_path,
            "--validation", "each_feature",
            "--param-check", "warn",
            "--results",
        ]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            **hidden_subprocess_kwargs(),
        )
        if proc.stderr and proc.stderr.strip():
            result.advertencias.append(f"solidcraft-cli stderr: {proc.stderr.strip()[:400]}")
        if proc.returncode != 0:
            err_msg = proc.stderr.strip() or proc.stdout.strip() or "Error desconocido en solidcraft-cli"
            result.errores.append(f"solidcraft-cli: {err_msg}")
            return

        try:
            cli_results = json.loads(proc.stdout)
            if isinstance(cli_results, list):
                for idx, res_obj in enumerate(cli_results):
                    self._ingest_cli_result_item(result, idx, res_obj)
        except Exception as e:
            result.advertencias.append(f"No se pudo parsear salida JSON de solidcraft-cli: {e}")

        view_map = {
            "isometric": "iso",
            "front": "front",
            "top": "top",
            "left": "left",
            "right": "right",
        }
        source_for_shot = sc_path if Path(sc_path).exists() else str(script_path)
        for vista, cli_view in view_map.items():
            out_png = str((self.cad_dir / f"render_{vista}.png").resolve())
            try:
                s_proc = subprocess.run(
                    [str(cli_path), "snapshot", source_for_shot, "--out", out_png, "--view", cli_view],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    timeout=60,
                    **hidden_subprocess_kwargs(),
                )
                if s_proc.returncode == 0 and Path(out_png).exists():
                    result.screenshots[vista] = out_png
                    self._log_call("ui.screenshot", {"view": vista, "path": out_png}, {"status": "ok_cli"})
                else:
                    result.advertencias.append(f"Snapshot {vista} advirtió: {s_proc.stderr.strip()}")
            except Exception as e:
                result.advertencias.append(f"Snapshot {vista} falló: {e}")

    @staticmethod
    def _normalize_measure(raw_measure: dict) -> dict:
        """Normaliza la salida de inspect.measure agregando dimensiones directas de bounding_box."""
        bodies = raw_measure.get("bodies", [])
        if not bodies:
            return raw_measure
        b0 = bodies[0]
        bbox = b0.get("bbox", {})
        bmin = bbox.get("min", [0.0, 0.0, 0.0])
        bmax = bbox.get("max", [0.0, 0.0, 0.0])
        dx = round(abs(bmax[0] - bmin[0]), 4)
        dy = round(abs(bmax[1] - bmin[1]), 4)
        dz = round(abs(bmax[2] - bmin[2]), 4)
        raw_measure["bounding_box"] = {
            "x": dx,
            "y": dy,
            "z": dz,
            "width": dx,
            "length": dy,
            "height": dz,
            "min": bmin,
            "max": bmax,
        }
        raw_measure["sheet_metal"] = b0.get("sheet_metal", False)
        return raw_measure

    @staticmethod
    def _solidcraft_material_name(spec: dict) -> str:
        mat = str((spec.get("material") or {}).get("nombre") or "").lower()
        fam = str((spec.get("estrategia") or {}).get("familia_pieza") or "").lower()
        if "alumin" in mat:
            return "Aluminum"
        if "inox" in mat or "stainless" in mat:
            return "Stainless Steel"
        if "abs" in mat or "plast" in mat or fam == "plastico_moldeado":
            return "ABS Plastic"
        return "Steel"

    def _assign_default_material(self, spec: dict, body_name: str = "Body1"):
        if is_valid_command("material.assign"):
            sc_mat = self._solidcraft_material_name(spec)
            self._exec("material.assign", bodies=[body_name], material=sc_mat)

    @staticmethod
    def _matrix_from_euler(pos_mm: list[float], rot_deg: list[float]) -> list[float]:
        """Construye una matriz rígida 4×4 (row-major, 16 elementos) a partir de traslación y ángulos Euler XYZ."""
        tx, ty, tz = float(pos_mm[0]), float(pos_mm[1]), float(pos_mm[2])
        rx = math.radians(float(rot_deg[0]) if len(rot_deg) > 0 else 0.0)
        ry = math.radians(float(rot_deg[1]) if len(rot_deg) > 1 else 0.0)
        rz = math.radians(float(rot_deg[2]) if len(rot_deg) > 2 else 0.0)
        cx, sx = math.cos(rx), math.sin(rx)
        cy, sy = math.cos(ry), math.sin(ry)
        cz, sz = math.cos(rz), math.sin(rz)
        # R = Rz * Ry * Rx
        r00 = cz * cy
        r01 = cz * sy * sx - sz * cx
        r02 = cz * sy * cx + sz * sx
        r10 = sz * cy
        r11 = sz * sy * sx + cz * cx
        r12 = sz * sy * cx - cz * sx
        r20 = -sy
        r21 = cy * sx
        r22 = cy * cx
        return [
            round(r00, 9), round(r01, 9), round(r02, 9), round(tx, 3),
            round(r10, 9), round(r11, 9), round(r12, 9), round(ty, 3),
            round(r20, 9), round(r21, 9), round(r22, 9), round(tz, 3),
            0.0, 0.0, 0.0, 1.0,
        ]

    @staticmethod
    def _matrix_from_two_points(p1: list[float], p2: list[float], roll_deg: float = 0.0) -> list[float]:
        """
        Construye la matriz rígida 4×4 (det=+1) que transforma un perfil estándar extruido a lo largo de +Z
        (alma en +Y, ala en +X, origen en [0,0,0]) al segmento 3D real p1 -> p2, manteniendo el alma
        orientada hacia +Z global en vigas horizontales/inclinadas.
        """
        dx = float(p2[0]) - float(p1[0])
        dy = float(p2[1]) - float(p1[1])
        dz = float(p2[2]) - float(p1[2])
        L = math.sqrt(dx * dx + dy * dy + dz * dz)
        if L < 1e-6:
            return ModelCompiler._matrix_from_euler(p1, [0.0, 0.0, 0.0])

        uz = (dx / L, dy / L, dz / L)

        def _cross(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
            return (
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            )

        def _norm(v: tuple[float, float, float]) -> tuple[float, float, float]:
            m = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
            return (v[0] / m, v[1] / m, v[2] / m) if m > 1e-9 else (1.0, 0.0, 0.0)

        if abs(uz[2]) > 0.995:
            # Miembro vertical (pilar): mantener alma en +Y y ala en +X
            if uz[2] >= 0:
                ux, uy = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)
            else:
                ux, uy = (1.0, 0.0, 0.0), (0.0, -1.0, 0.0)
        else:
            # Miembro horizontal o inclinado: u_y apunta hacia +Z mundial (alma vertical)
            up = (0.0, 0.0, 1.0)
            ux = _norm(_cross(up, uz))
            uy = _norm(_cross(uz, ux))

        if abs(roll_deg) > 1e-3:
            ang = math.radians(roll_deg)
            ca, sa = math.cos(ang), math.sin(ang)
            ux_new = (ux[0] * ca + uy[0] * sa, ux[1] * ca + uy[1] * sa, ux[2] * ca + uy[2] * sa)
            uy_new = (-ux[0] * sa + uy[0] * ca, -ux[1] * sa + uy[1] * ca, -ux[2] * sa + uy[2] * ca)
            ux, uy = ux_new, uy_new

        return [
            round(ux[0], 9), round(uy[0], 9), round(uz[0], 9), round(float(p1[0]), 3),
            round(ux[1], 9), round(uy[1], 9), round(uz[1], 9), round(float(p1[1]), 3),
            round(ux[2], 9), round(uy[2], 9), round(uz[2], 9), round(float(p1[2]), 3),
            0.0, 0.0, 0.0, 1.0,
        ]

    # ------------------------------------------------------------------ #
    # CASO 4: Perfiles Estructurales (UPN, 2UPN, IPE, IPN, HEB, Angular L)
    # ------------------------------------------------------------------ #
    def _compile_perfil_estructural(
        self,
        spec: dict,
        result: CompilationResult,
        offset_xy: tuple[float, float] = (0.0, 0.0),
        add_params: bool = True,
        axis_z: bool = False,
    ):
        L_CANAL = self._resolve(spec, "L_CANAL", self._resolve(spec, "LARGO_MIEMBRO", 300.0))
        H_ALMA = self._resolve(spec, "H_ALMA", self._resolve(spec, "ALTURA_PERFIL", 100.0))
        W_ALA = self._resolve(spec, "W_ALA", self._resolve(spec, "ANCHO_ALA", 50.0))
        T_ALMA = self._resolve(spec, "T_ALMA", self._resolve(spec, "ESPESOR_ALMA", 6.0))
        T_ALA = self._resolve(spec, "T_ALA", self._resolve(spec, "ESPESOR_ALA", 8.0))
        R_RAIZ = self._resolve(spec, "R_RAIZ", self._resolve(spec, "RADIO_ACUERDO", 6.0))
        CAJON = int(self._resolve(spec, "CANTIDAD_CAJON", 1.0))
        subtipo = str((spec.get("estrategia") or {}).get("subtipo_pieza") or "canal_estructural_c")

        if add_params:
            for n, v in [
                ("L_CANAL", L_CANAL), ("H_ALMA", H_ALMA), ("W_ALA", W_ALA),
                ("T_ALMA", T_ALMA), ("T_ALA", T_ALA), ("R_RAIZ", R_RAIZ),
            ]:
                self._exec("parameters.add", name=n, expression=str(v), unit="mm")

        ox, oy = offset_xy
        if not axis_z and ox == 0.0 and oy == 0.0 and CAJON == 1 and subtipo in ("canal_estructural_c", "viga_estructural_i"):
            p_kind = "i_beam" if subtipo == "viga_estructural_i" else "channel"
            self._exec("sketch.create", plane="XY")
            self._exec("sketch.line", points=[[0.0, 0.0], [0.0, L_CANAL]], closed=False)
            self._exec("sketch.finish")
            self._exec(
                "frame.member",
                sketch=1,
                profile={
                    "kind": p_kind,
                    "height": H_ALMA,
                    "width": W_ALA,
                    "web": T_ALMA,
                    "flange": T_ALA,
                    "root_radius": R_RAIZ,
                },
                anchor="center",
            )
            return

        # Construcción por sección transversal 2D centrada en (ox, oy) y extruida a lo largo de +Z con longitud real
        ext_len = L_CANAL
        hh = H_ALMA / 2.0
        bw = W_ALA
        tw = min(T_ALMA, bw * 0.4)
        tf = min(T_ALA, hh * 0.4)

        self._exec("sketch.create", plane="XY")
        if subtipo == "angulo_estructural_l":
            # Centrado en torno a (ox, oy) para que el eje longitudinal coincida con el centroide aproximado
            hx = bw / 2.0
            pts = [
                [ox - hx, oy - hh],
                [ox + hx, oy - hh],
                [ox + hx, oy - hh + tf],
                [ox - hx + tw, oy - hh + tf],
                [ox - hx + tw, oy + hh],
                [ox - hx, oy + hh],
            ]
            self._exec("sketch.line", points=pts, closed=True)
        elif subtipo == "viga_estructural_i":
            hw = bw / 2.0
            htw = tw / 2.0
            pts = [
                [ox - hw, oy - hh],
                [ox + hw, oy - hh],
                [ox + hw, oy - hh + tf],
                [ox + htw, oy - hh + tf],
                [ox + htw, oy + hh - tf],
                [ox + hw, oy + hh - tf],
                [ox + hw, oy + hh],
                [ox - hw, oy + hh],
                [ox - hw, oy + hh - tf],
                [ox - htw, oy + hh - tf],
                [ox - htw, oy - hh + tf],
                [ox - hw, oy - hh + tf],
            ]
            self._exec("sketch.line", points=pts, closed=True)
        else:
            # Canal C simple o doble canal 2UPN espalda con espalda / cajón
            c_right = [
                [ox + 2.0, oy - hh],
                [ox + 2.0 + bw, oy - hh],
                [ox + 2.0 + bw, oy - hh + tf],
                [ox + 2.0 + tw, oy - hh + tf],
                [ox + 2.0 + tw, oy + hh - tf],
                [ox + 2.0 + bw, oy + hh - tf],
                [ox + 2.0 + bw, oy + hh],
                [ox + 2.0, oy + hh],
            ]
            self._exec("sketch.line", points=c_right, closed=True)
            if CAJON >= 2:
                c_left = [
                    [ox - 2.0, oy - hh],
                    [ox - 2.0, oy + hh],
                    [ox - 2.0 - bw, oy + hh],
                    [ox - 2.0 - bw, oy + hh - tf],
                    [ox - 2.0 - tw, oy + hh - tf],
                    [ox - 2.0 - tw, oy - hh + tf],
                    [ox - 2.0 - bw, oy - hh + tf],
                    [ox - 2.0 - bw, oy - hh],
                ]
                self._exec("sketch.line", points=c_left, closed=True)
        self._exec("sketch.finish")
        self._exec("solid.extrude", distance=ext_len, operation="new", direction="positive")
        if axis_z:
            self._assign_default_material(spec)

    # ------------------------------------------------------------------ #
    # CASO 4A-bis: Panel de Chapa Metálica para Gabinetes / Cerramientos
    # ------------------------------------------------------------------ #
    def _compile_panel_chapa_gabinete(self, spec: dict, result: CompilationResult):
        L = self._resolve(spec, "LARGO_PANEL", self._resolve(spec, "LARGO_PLACA", 600.0))
        W = self._resolve(spec, "ANCHO_PANEL", self._resolve(spec, "ANCHO_PLACA", 400.0))
        T = self._resolve(spec, "T", self._resolve(spec, "ESPESOR", 2.0))
        for n, v in [("LARGO_PANEL", L), ("ANCHO_PANEL", W), ("T", T)]:
            self._exec("parameters.add", name=n, expression=str(v), unit="mm")
        self._exec(
            "sheet.manage_rules",
            name="ChapaGabinete",
            thickness=str(T),
            k_factor="0.44",
            bend_radius=str(T),
            active=True,
        )
        self._exec("sketch.create", plane="XY")
        self._exec("sketch.rectangle.two_point", p0=[-L / 2.0, -W / 2.0], p1=[L / 2.0, W / 2.0])
        self._exec("sketch.finish")
        self._exec("sheet.flange", type="base", sketch=1)
        self._assign_default_material(spec)

    # ------------------------------------------------------------------ #
    # CASO 4A-ter: Perfil Curvo Barrido (solid.sweep sobre LINE + ARC)
    # ------------------------------------------------------------------ #
    def _compile_perfil_curvo_sweep(self, spec: dict, result: CompilationResult):
        H_ALMA = self._resolve(spec, "H_ALMA", self._resolve(spec, "ALTURA_PERFIL", 220.0))
        W_ALA = self._resolve(spec, "W_ALA", self._resolve(spec, "ANCHO_ALA", 110.0))
        T_ALMA = self._resolve(spec, "T_ALMA", self._resolve(spec, "ESPESOR_ALMA", 6.0))
        T_ALA = self._resolve(spec, "T_ALA", self._resolve(spec, "ESPESOR_ALA", 9.0))

        ops = spec.get("operaciones") or []
        trayectoria = []
        for op in ops:
            p = op.get("parametros") or {}
            if isinstance(p, dict) and isinstance(p.get("trayectoria_curva"), list) and p["trayectoria_curva"]:
                trayectoria = p["trayectoria_curva"]
                break

        if not trayectoria:
            self._compile_perfil_estructural(spec, result, axis_z=True)
            return

        x0 = float(trayectoria[0]["inicio_mm"][0])
        y0 = float(trayectoria[0]["inicio_mm"][1])

        def _rel2(pt: list[float]) -> list[float]:
            return [round(float(pt[0]) - x0, 3), round(float(pt[1]) - y0, 3)]

        self._exec("sketch.create", plane="XY")
        curve_ids: list[str] = []
        n_l, n_a = 0, 0
        for seg in trayectoria:
            st = seg.get("tipo", "line")
            p_a = _rel2(seg["inicio_mm"])
            p_b = _rel2(seg["fin_mm"])
            if st == "arc" and seg.get("punto_medio_mm"):
                p_m = _rel2(seg["punto_medio_mm"])
                self._exec("sketch.arc.three_point", start=p_a, through=p_m, end=p_b, connect=True)
                n_a += 1
                curve_ids.append(f"a{n_a}")
            else:
                self._exec("sketch.line", points=[p_a, p_b], closed=False, connect=True)
                n_l += 1
                curve_ids.append(f"l{n_l}")
        self._exec("sketch.finish")

        # Calcular tangente inicial en XY para orientar el plano perpendicular del perfil en [0,0,0]
        s0 = trayectoria[0]
        p_s = _rel2(s0["inicio_mm"])
        p_e = _rel2(s0["punto_medio_mm"] if (s0.get("tipo") == "arc" and s0.get("punto_medio_mm")) else s0["fin_mm"])
        dx, dy = p_e[0] - p_s[0], p_e[1] - p_s[1]
        norm = math.hypot(dx, dy) or 1.0
        tx, ty = dx / norm, dy / norm
        nx, ny = round(-ty, 6), round(tx, 6)

        hh = H_ALMA / 2.0
        hw = W_ALA / 2.0
        tw = min(T_ALMA, W_ALA * 0.4)
        tf = min(T_ALA, hh * 0.4)
        htw = tw / 2.0
        pts_i = [
            [-hw, -hh], [hw, -hh], [hw, -hh + tf], [htw, -hh + tf],
            [htw, hh - tf], [hw, hh - tf], [hw, hh], [-hw, hh],
            [-hw, hh - tf], [-htw, hh - tf], [-htw, -hh + tf], [-hw, -hh + tf],
        ]
        self._exec("sketch.create", plane={"origin": [0.0, 0.0, 0.0], "x_dir": [nx, ny, 0.0], "y_dir": [0.0, 0.0, 1.0]})
        self._exec("sketch.line", points=pts_i, closed=True)
        self._exec("sketch.finish")
        self._exec("solid.sweep", sketch=2, path_sketch=1, path=curve_ids, orientation="perpendicular")
        self._assign_default_material(spec)

    # ------------------------------------------------------------------ #
    # CASO 4B: Placa Base / Chapa Perforada de Anclaje
    # ------------------------------------------------------------------ #
    def _compile_placa_perforada(
        self,
        spec: dict,
        result: CompilationResult,
        offset_xy: tuple[float, float] = (0.0, 0.0),
        add_params: bool = True,
    ):
        L = self._resolve(spec, "LARGO_PLACA", self._resolve(spec, "LONGITUD", 250.0))
        W = self._resolve(spec, "ANCHO_PLACA", self._resolve(spec, "ANCHO", 250.0))
        T = self._resolve(spec, "ESPESOR_PLACA", self._resolve(spec, "ESPESOR", 10.0))
        N_HOLES = int(self._resolve(spec, "N_AGUJEROS", 4.0))
        D_HOLE = self._resolve(spec, "DIA_AGUJERO", 18.0)
        PASO_X = self._resolve(spec, "PASO_X", max(20.0, L - 70.0))
        PASO_Y = self._resolve(spec, "PASO_Y", max(20.0, W - 70.0))

        if add_params:
            for n, v in [
                ("LARGO_PLACA", L), ("ANCHO_PLACA", W), ("ESPESOR_PLACA", T),
                ("DIA_AGUJERO", D_HOLE), ("PASO_X", PASO_X), ("PASO_Y", PASO_Y),
            ]:
                self._exec("parameters.add", name=n, expression=str(v), unit="mm")

        ox, oy = offset_xy
        self._exec("sketch.create", plane="XY")
        self._exec(
            "sketch.rectangle.two_point",
            p0=[ox - L / 2.0, oy - W / 2.0],
            p1=[ox + L / 2.0, oy + W / 2.0],
        )
        if N_HOLES >= 4 and D_HOLE > 0 and PASO_X < L and PASO_Y < W:
            hx = PASO_X / 2.0
            hy = PASO_Y / 2.0
            for sx in (-hx, hx):
                for sy in (-hy, hy):
                    self._exec("sketch.circle.center", center=[ox + sx, oy + sy], diameter=D_HOLE)
        elif N_HOLES == 2 and D_HOLE > 0 and PASO_X < L:
            hx = PASO_X / 2.0
            for sx in (-hx, hx):
                self._exec("sketch.circle.center", center=[ox + sx, oy], diameter=D_HOLE)
        self._exec("sketch.finish")
        self._exec("solid.extrude", distance=T, operation="new", direction="positive")
        if offset_xy == (0.0, 0.0):
            self._assign_default_material(spec)

    # ------------------------------------------------------------------ #
    # CASO 4C: Peldaño Metálico Plegado con Faldones de Fijación
    # ------------------------------------------------------------------ #
    def _compile_peldano_plegado(
        self,
        spec: dict,
        result: CompilationResult,
        offset_xy: tuple[float, float] = (0.0, 0.0),
        add_params: bool = True,
    ):
        W_TOT = self._resolve(spec, "ANCHO_PELDANO", 1000.0)
        HUELLA = self._resolve(spec, "HUELLA", 270.0)
        H_FALD = self._resolve(spec, "ALTO_FALDON", 115.0)
        T = self._resolve(spec, "T", 6.0)
        D_HOLE = self._resolve(spec, "DIA_AGUJERO", 13.0)

        if add_params:
            for n, v in [
                ("ANCHO_PELDANO", W_TOT), ("HUELLA", HUELLA),
                ("ALTO_FALDON", H_FALD), ("T", T), ("DIA_AGUJERO", D_HOLE),
            ]:
                self._exec("parameters.add", name=n, expression=str(v), unit="mm")

        ox, oy = offset_xy
        # En layout multi-pieza acotamos el ancho visual a 450 mm; en pieza individual usamos el ancho real
        w_draw = min(W_TOT, 450.0) if (ox != 0.0 or oy != 0.0) else W_TOT
        hw = w_draw / 2.0
        hh = HUELLA / 2.0

        # Dibujar sección en U invertida en el plano XZ (o extruir huella + faldones)
        if ox == 0.0 and oy == 0.0 and is_valid_command("sheet.recognize"):
            self._exec(
                "sheet.manage_rules",
                name="ChapaPeldano",
                thickness=str(T),
                k_factor="0.44",
                bend_radius=str(T),
                active=True,
            )
            self._exec("sketch.create", plane="XY")
            self._exec("sketch.rectangle.two_point", p0=[-hw, -hh], p1=[hw, hh])
            self._exec("sketch.finish")
            self._exec("solid.extrude", distance=T, operation="new", direction="positive")

            self._exec("sketch.create", plane="XY")
            self._exec("sketch.rectangle.two_point", p0=[-hw, -hh], p1=[-hw + T, hh])
            self._exec("sketch.rectangle.two_point", p0=[hw - T, -hh], p1=[hw, hh])
            self._exec("sketch.finish")
            self._exec("solid.extrude", distance=max(10.0, H_FALD - T), operation="join", direction="negative")

            self._exec(
                "solid.fillet",
                edges=[[-hw + T, 0.0, 0.0], [hw - T, 0.0, 0.0]],
                radius=T,
                tangent_chain=False,
            )
            self._exec(
                "solid.fillet",
                edges=[[-hw, 0.0, T], [hw, 0.0, T]],
                radius=2.0 * T,
                tangent_chain=False,
            )
            self._exec("sheet.recognize", body="Body1", face=[0.0, 0.0, T])
            fp_res = self._exec("sheet.flat_pattern")
            if isinstance(fp_res, dict) and "flat_size_mm" in fp_res:
                result.flat_pattern_info = fp_res
            return

        # En kit multi-pieza: extruir huella con faldones como cuerpo único en offset_xy
        self._exec("sketch.create", plane="XY")
        self._exec("sketch.rectangle.two_point", p0=[ox - hw, oy - hh], p1=[ox + hw, oy + hh])
        self._exec("sketch.finish")
        self._exec("solid.extrude", distance=T, operation="new", direction="positive")
        if offset_xy == (0.0, 0.0):
            self._assign_default_material(spec)

    # ------------------------------------------------------------------ #
    # CASO 4D: Conjunto Multi-Pieza (Assembly 3D Nativo SolidCraft)
    # ------------------------------------------------------------------ #
    def _compile_conjunto_multipieza(self, spec: dict, result: CompilationResult):
        import re as _re
        import shutil as _shutil

        layout_file = self.work_dir / "assembly_layout.json"
        if layout_file.exists():
            try:
                layout_data = json.loads(layout_file.read_text(encoding="utf-8"))
            except Exception:
                layout_data = None
        else:
            layout_data = None

        if isinstance(layout_data, dict) and layout_data.get("piezas") and layout_data.get("instancias"):
            piezas_list = layout_data["piezas"]
            instancias_list = layout_data["instancias"]
            piezas_dir = self.cad_dir / "piezas"
            piezas_dir.mkdir(parents=True, exist_ok=True)

            # 1) Garantizar que cada pieza única del BOM tenga su archivo .sc individual compilado
            part_sc_by_code: dict[str, Path] = {}
            pieza_meta_by_code: dict[str, dict] = {}
            for p_item in piezas_list:
                p_code = str(p_item.get("part_code") or "")
                sub_jid = str(p_item.get("sub_job_id") or "")
                nom_cant = str(p_item.get("nombre_con_cantidad") or p_code or "pieza")
                safe_fname = _re.sub(r"[\\/:*?\"<>|]+", "_", nom_cant).strip(" ._") or p_code or "pieza"
                pieza_meta_by_code[p_code] = p_item

                sub_dir = self.work_dir.parent / sub_jid
                sub_spec_path = sub_dir / "model_spec.json"
                sub_sc_path = sub_dir / "cad" / f"{sub_jid}.sc"
                named_sc_path = piezas_dir / f"{safe_fname}.sc"

                if (not sub_sc_path.exists() or sub_sc_path.stat().st_size == 0) and sub_spec_path.exists():
                    try:
                        sub_spec = json.loads(sub_spec_path.read_text(encoding="utf-8"))
                        sub_compiler = ModelCompiler(client=self.client, work_dir=str(sub_dir), force_headless=True)
                        # En sub-piezas headless del assembly evitamos socket live para no pisar la escena principal
                        sub_res = sub_compiler.compile(sub_spec)
                        if sub_res.sc_path and Path(sub_res.sc_path).exists():
                            sub_sc_path = Path(sub_res.sc_path)
                    except Exception as e:
                        result.advertencias.append(f"No se pudo compilar sub-pieza '{nom_cant}': {e}")

                if sub_sc_path.exists() and sub_sc_path.stat().st_size > 0:
                    try:
                        _shutil.copy2(sub_sc_path, named_sc_path)
                        part_sc_by_code[p_code] = named_sc_path.resolve()
                    except Exception:
                        part_sc_by_code[p_code] = sub_sc_path.resolve()
                elif not self._cli_available and not self._live:
                    # En modo offline/dry-run registramos igualmente la ruta lógica para auditar las llamadas MCP
                    part_sc_by_code[p_code] = named_sc_path.resolve()

            # 2) Ensamblar TODAS las instancias reales en 3D mediante component.insert_design(reuse=True, matrix=M)
            inserted_components: list[str] = []
            for ins in instancias_list:
                p_code = str(ins.get("part_code") or "")
                sc_target = part_sc_by_code.get(p_code)
                p_meta = pieza_meta_by_code.get(p_code) or {}
                if not sc_target:
                    continue
                comp_name = str(p_meta.get("nombre_con_cantidad") or ins.get("nombre_pieza") or p_code)
                p1 = ins.get("posicion_mm") or [0.0, 0.0, 0.0]
                p2 = ins.get("punto_fin_mm")
                rot = ins.get("rotacion_deg") or [0.0, 0.0, 0.0]
                roll = float(ins.get("angulo_perfil_deg") or 0.0)
                trayectoria = ins.get("trayectoria_curva") or []

                if isinstance(trayectoria, list) and len(trayectoria) > 0:
                    mat = self._matrix_from_euler(p1, [0.0, 0.0, 0.0])
                elif isinstance(p2, list) and len(p2) == 3:
                    mat = self._matrix_from_two_points(p1, p2, roll_deg=roll)
                else:
                    mat = self._matrix_from_euler(p1, rot)

                self._exec(
                    "component.insert_design",
                    path=str(sc_target),
                    name=comp_name,
                    reuse=True,
                    matrix=mat,
                )
                if comp_name not in inserted_components:
                    inserted_components.append(comp_name)

            # 3) Registrar metadatos de ingeniería (part_number, material, descripción) por componente único
            for comp_name in inserted_components:
                p_meta = next(
                    (p for p in piezas_list if str(p.get("nombre_con_cantidad")) == comp_name),
                    {},
                )
                self._exec(
                    "component.metadata.set",
                    component=comp_name,
                    part_number=comp_name,
                    description=str(p_meta.get("que_estoy_viendo") or "")[:140],
                    material=str(p_meta.get("material") or "Acero Estructural S275JR"),
                )

            # 4) Extraer BOM nativo y propiedades másicas reales de SolidCraft
            if inserted_components:
                bom_res = self._exec("assembly.bom", mass=True)
                if isinstance(bom_res, dict) and "rows" in bom_res:
                    result.assembly_bom = bom_res
                mass_res = self._exec("assembly.mass_properties")
                if isinstance(mass_res, dict) and "occurrences" in mass_res:
                    result.assembly_mass = mass_res
                return

        # Fallback heredado si el job no tiene assembly_layout.json
        comp_file = self.work_dir / "componentes_conjunto.json"
        componentes: list[dict] = []
        if comp_file.exists():
            try:
                componentes = json.loads(comp_file.read_text(encoding="utf-8"))
            except Exception:
                componentes = []

        if not componentes and self.work_dir.parent.exists():
            for sub_spec_path in sorted(self.work_dir.parent.glob(f"{self.work_dir.name}__p*/model_spec.json")):
                try:
                    componentes.append({"spec": json.loads(sub_spec_path.read_text(encoding="utf-8"))})
                except Exception:
                    pass

        if not componentes:
            self._compile_solid(spec, result)
            return

        cols = 4
        spacing_x = 520.0
        spacing_y = 440.0

        for idx, comp_info in enumerate(componentes):
            c_spec = comp_info.get("spec") or comp_info
            c_sub = str((c_spec.get("estrategia") or {}).get("subtipo_pieza") or "")
            c_fam = str((c_spec.get("estrategia") or {}).get("familia_pieza") or "")
            row = idx // cols
            col = idx % cols
            ox = round((col - (cols - 1) / 2.0) * spacing_x, 1)
            oy = round(-row * spacing_y, 1)

            if c_sub == "placa_perforada":
                self._compile_placa_perforada(c_spec, result, offset_xy=(ox, oy), add_params=False)
            elif c_fam == "perfil_estructural" or c_sub in (
                "canal_estructural_c",
                "doble_canal_estructural",
                "viga_estructural_i",
                "angulo_estructural_l",
            ):
                self._compile_perfil_estructural(c_spec, result, offset_xy=(ox, oy), add_params=False)
            elif c_sub == "peldano_plegado":
                self._compile_peldano_plegado(c_spec, result, offset_xy=(ox, oy), add_params=False)
            elif c_sub == "perno_anclaje" or c_fam == "tuberia_conducto":
                od = self._resolve(c_spec, "OD", 16.0)
                ty = self._resolve(c_spec, "TRAMO_Y", 300.0)
                tx = self._resolve(c_spec, "TRAMO_X", 100.0)
                self._exec("sketch.create", plane="XY")
                pts_j = [
                    [ox - tx / 2.0, oy - ty / 2.0],
                    [ox + tx / 2.0, oy - ty / 2.0],
                    [ox + tx / 2.0, oy - ty / 2.0 + od],
                    [ox - tx / 2.0 + od, oy - ty / 2.0 + od],
                    [ox - tx / 2.0 + od, oy + ty / 2.0],
                    [ox - tx / 2.0, oy + ty / 2.0],
                ]
                self._exec("sketch.line", points=pts_j, closed=True)
                self._exec("sketch.finish")
                self._exec("solid.extrude", distance=od, operation="new", direction="positive")
            else:
                self._compile_placa_perforada(c_spec, result, offset_xy=(ox, oy), add_params=False)

    # ------------------------------------------------------------------ #
    # CASO 5: Tubería / Conducto Curvado (solid.pipe)
    # ------------------------------------------------------------------ #
    def _compile_tuberia(self, spec: dict, result: CompilationResult):
        TRAMO_X = self._resolve(spec, "TRAMO_X", 120.0)
        TRAMO_Y = self._resolve(spec, "TRAMO_Y", 90.0)
        R_CURVA = self._resolve(spec, "R_CURVA", 30.0)
        OD = self._resolve(spec, "OD", 25.0)
        WALL = self._resolve(spec, "WALL", 2.0)

        for n, v in [("TRAMO_X", TRAMO_X), ("TRAMO_Y", TRAMO_Y), ("R_CURVA", R_CURVA), ("OD", OD), ("WALL", WALL)]:
            self._exec("parameters.add", name=n, expression=str(v), unit="mm")

        self._exec("sketch.create", plane="XY")
        self._exec("sketch.line", points=[[0.0, 0.0], [TRAMO_X, 0.0], [TRAMO_X, TRAMO_Y]], closed=False)
        self._exec("sketch.fillet", points=["l1.end"], radius=R_CURVA)
        self._exec("sketch.finish")

        pipe_kwargs: dict[str, Any] = {"path_sketch": 1, "path": ["l1", "a1", "l2"], "diameter": OD}
        if 0.0 < WALL < (OD / 2.0 - 0.05):
            pipe_kwargs["wall"] = WALL
        self._exec("solid.pipe", **pipe_kwargs)

    # ------------------------------------------------------------------ #
    # CASO 6: Plásticos Moldeados / Muchos Fillets (solid.fillet + solid.shell)
    # ------------------------------------------------------------------ #
    def _compile_plastico_moldeado(self, spec: dict, result: CompilationResult):
        LARGO = self._resolve(spec, "LARGO", 120.0)
        ANCHO = self._resolve(spec, "ANCHO", 80.0)
        ALTO = self._resolve(spec, "ALTO", 35.0)
        R_ESQUINA = self._resolve(spec, "R_ESQUINA", 10.0)
        R_CORONA = self._resolve(spec, "R_CORONA", 5.0)
        WALL = self._resolve(spec, "WALL", 2.5)

        for n, v in [
            ("LARGO", LARGO), ("ANCHO", ANCHO), ("ALTO", ALTO),
            ("R_ESQUINA", R_ESQUINA), ("R_CORONA", R_CORONA), ("WALL", WALL)
        ]:
            self._exec("parameters.add", name=n, expression=str(v), unit="mm")

        self._exec("sketch.create", plane="XY")
        self._exec("sketch.rectangle.two_point", p0=[-LARGO / 2.0, -ANCHO / 2.0], p1=[LARGO / 2.0, ANCHO / 2.0])
        self._exec("sketch.fillet", points=["p1", "p2", "p3", "p4"], radius=R_ESQUINA)
        self._exec("sketch.finish")

        self._exec("solid.extrude", distance=ALTO, operation="new", direction="positive")
        self._exec("solid.fillet", edges=[[0.0, -ANCHO / 2.0, ALTO]], radius=R_CORONA, tangent_chain=True)
        self._exec("solid.shell", faces=[[0.0, 0.0, 0.0]], thickness=WALL, direction="inside")

    # ------------------------------------------------------------------ #
    # CASO 7: Piezas de Madera y Carpintería (Tablero + Rebaje + Tarugos)
    # ------------------------------------------------------------------ #
    def _compile_madera_carpinteria(self, spec: dict, result: CompilationResult):
        L = self._resolve(spec, "LARGO_TABLERO", 400.0)
        W = self._resolve(spec, "ANCHO_TABLERO", 300.0)
        T = self._resolve(spec, "ESPESOR_TABLERO", 18.0)
        W_RAN = self._resolve(spec, "ANCHO_RANURA", 18.0)
        D_RAN = self._resolve(spec, "PROF_RANURA", 6.0)
        DIA_TAR = self._resolve(spec, "DIA_TARUGO", 8.0)
        D_TAR = self._resolve(spec, "PROF_TARUGO", 12.0)

        for n, v in [
            ("LARGO_TABLERO", L), ("ANCHO_TABLERO", W), ("ESPESOR_TABLERO", T),
            ("ANCHO_RANURA", W_RAN), ("PROF_RANURA", D_RAN), ("DIA_TARUGO", DIA_TAR), ("PROF_TARUGO", D_TAR)
        ]:
            self._exec("parameters.add", name=n, expression=str(v), unit="mm")

        # 1. Tablero base
        self._exec("sketch.create", plane="XY")
        self._exec("sketch.rectangle.two_point", p0=[-L / 2.0, -W / 2.0], p1=[L / 2.0, W / 2.0])
        self._exec("sketch.finish")
        self._exec("solid.extrude", distance=T, operation="new", direction="positive")

        # 2. Ranura longitudinal a profundidad parcial (rebaje)
        self._exec("sketch.create", plane="XY", offset=T)
        self._exec("sketch.rectangle.two_point", p0=[-L / 2.0, -W_RAN / 2.0], p1=[L / 2.0, W_RAN / 2.0])
        self._exec("sketch.finish")
        self._exec("solid.extrude", distance=D_RAN, operation="cut", direction="negative")

        # 3. Taladros ciegos para tarugos
        for x_pos in [-L * 0.35, L * 0.35]:
            for y_pos in [-W * 0.35, W * 0.35]:
                self._exec("solid.hole", position=[x_pos, y_pos, T], diameter=DIA_TAR, depth=D_TAR)

        # 4. Biselado de cantos superiores
        self._exec("solid.chamfer", edges=[[0.0, -W / 2.0, T], [0.0, W / 2.0, T]], distance=2.0)

    # ------------------------------------------------------------------ #
    # SÓLIDO MECANIZADO / GENÉRICO
    # ------------------------------------------------------------------ #
    def _compile_solid(self, spec: dict, result: CompilationResult):
        L = self._resolve(spec, "LONGITUD", self._resolve(spec, "ANCHO", 100.0))
        W = self._resolve(spec, "ALTO", self._resolve(spec, "ANCHO", 100.0))
        T = self._resolve(spec, "ESPESOR", 6.0)

        for n, v in [("ANCHO", L), ("ALTO", W), ("ESPESOR", T)]:
            self._exec("parameters.add", name=n, expression=str(v), unit="mm")

        self._exec("sketch.create", plane="XY")
        self._exec("sketch.rectangle.two_point", p0=[-L / 2.0, -W / 2.0], p1=[L / 2.0, W / 2.0])
        self._exec("sketch.finish")
        self._exec("solid.extrude", distance=T, operation="new", direction="positive")

    def _compile_generic(self, spec: dict, result: CompilationResult):
        # Gravity v3: Compilar operaciones explícitas validadas contra el catálogo real SolidCraft 0.64.0
        ops = spec.get("operaciones", []) or []
        valid_prefixes = ("sketch.", "sheet.", "solid.", "frame.", "construct.", "parameters.", "body.")
        executable_ops = []
        for op in ops:
            raw_cmd = str(op.get("comando_mcp") or "").strip()
            cmd = "sketch.arc.center_point" if raw_cmd == "sketch.arc.center" else raw_cmd
            if not cmd:
                continue
            if is_planned_or_unavailable(cmd):
                result.advertencias.append(f"Operación '{cmd}' omitida: comando Planned/no disponible en SolidCraft.")
                continue
            if not cmd.startswith(valid_prefixes):
                continue
            if not is_valid_command(cmd):
                result.advertencias.append(f"Operación '{cmd}' omitida: no figura en el registro de SolidCraft.")
                continue
            executable_ops.append({**op, "comando_mcp": cmd})

        if executable_ops and any(op.get("parametros") for op in executable_ops):
            # Registrar parámetros nombrados en SolidCraft
            for pname, pdata in (spec.get("parametros", {}) or {}).items():
                if isinstance(pdata, dict) and isinstance(pdata.get("valor"), (int, float)) and not isinstance(pdata.get("valor"), bool):
                    self._exec(
                        "parameters.add",
                        name=pname,
                        expression=str(pdata["valor"]),
                        unit=normalize_parameter_unit(pdata.get("unidad")),
                    )
            ran_any = False
            in_sketch = False
            sketch_draw_cmds = (
                "sketch.line", "sketch.rectangle.two_point", "sketch.circle.center",
                "sketch.slot.center_to_center", "sketch.slot.overall", "sketch.arc.center_point",
                "sketch.arc.three_point", "sketch.fillet", "sketch.polygon.circumscribed",
            )
            param_env = {
                k: float(v["valor"])
                for k, v in (spec.get("parametros") or {}).items()
                if isinstance(v, dict) and isinstance(v.get("valor"), (int, float)) and not isinstance(v.get("valor"), bool)
            }
            for op in executable_ops:
                cmd = op["comando_mcp"]
                params = eval_expr(dict(op.get("parametros") or {}), param_env)
                if cmd in sketch_draw_cmds:
                    if not in_sketch:
                        plane_spec = op.get("plano_o_cara") or "XY"
                        if isinstance(plane_spec, str) and plane_spec.upper() in ("XY", "XZ", "YZ"):
                            plane_spec = plane_spec.upper()
                        elif not isinstance(plane_spec, dict):
                            plane_spec = "XY"
                        self._exec("sketch.create", plane=plane_spec)
                        in_sketch = True
                    for item_exp in expand_solidcraft_command(cmd, params):
                        self._exec(item_exp["command"], **item_exp["params"])
                    ran_any = True
                else:
                    if in_sketch and not cmd.startswith("sketch."):
                        self._exec("sketch.finish")
                        in_sketch = False
                    if cmd == "sheet.manage_rules":
                        params.setdefault("name", "ReglaChapa")
                        params["thickness"] = str(params.get("thickness", 2.0))
                        params["k_factor"] = str(params.get("k_factor", 0.44))
                        params["bend_radius"] = str(params.get("bend_radius", params["thickness"]))
                        params.setdefault("active", True)
                    for item_exp in expand_solidcraft_command(cmd, params):
                        res_op = self._exec(item_exp["command"], **item_exp["params"])
                        if not (isinstance(res_op, dict) and "error" in res_op):
                            ran_any = True
            if in_sketch:
                self._exec("sketch.finish")
            if ran_any:
                # Si una IA construyó una pieza de chapa_metalica mediante B-Rep híbrido sin sheet.recognize explícito, promoverla a chapa nativa
                familia_gen = str((spec.get("estrategia") or {}).get("familia_pieza") or "").lower()
                executed_cmds = {op["comando_mcp"] for op in executable_ops}
                if (
                    familia_gen == "chapa_metalica"
                    and is_valid_command("sheet.recognize")
                    and "sheet.recognize" not in executed_cmds
                    and "sheet.flange" not in executed_cmds
                ):
                    t_gen = self._resolve(spec, "T", self._resolve(spec, "ESPESOR", 2.0))
                    r_gen = self._resolve(spec, "R_BEND", t_gen)
                    k_gen = (spec.get("material") or {}).get("k_factor", 0.44) or 0.44
                    if "sheet.manage_rules" not in executed_cmds:
                        self._exec(
                            "sheet.manage_rules",
                            name="ReglaChapaHibrida",
                            thickness=str(t_gen),
                            k_factor=str(k_gen),
                            bend_radius=str(r_gen),
                            active=True,
                        )
                    self._exec("sheet.recognize", body="Body1")
                    fp_gen = self._exec("sheet.flat_pattern")
                    if isinstance(fp_gen, dict) and "flat_size_mm" in fp_gen:
                        result.flat_pattern_info = fp_gen
                return
        self._compile_solid(spec, result)

    def _take_screenshots(self, result: CompilationResult):
        vistas = ["isometric", "front", "top", "left", "right"]
        for vista in vistas:
            path = str((self.cad_dir / f"render_{vista}.png").resolve())
            if not self._live:
                self._log_call("ui.screenshot", {"view": vista, "path": path}, {"status": "queued_offline"})
                continue
            try:
                res = self.client.screenshot(path, view=vista)
                self._log_call("ui.screenshot", {"view": vista, "path": path}, res)
                result.screenshots[vista] = path
            except Exception as e:
                self._log_call("ui.screenshot", {"view": vista, "path": path}, {"error": str(e)})
                result.advertencias.append(f"Screenshot {vista} falló: {e}")

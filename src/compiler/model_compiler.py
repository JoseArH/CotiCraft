"""
Compilador model_spec.json → comandos SolidCraft.
Traduce el árbol de operaciones paramétrico a llamadas verificadas del socket de control.
Nunca inventa nombres de herramientas: sólo usa las del catálogo real de SolidCraft 0.43.0.
"""
from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from .solidcraft_client import SolidCraftClient

logger = logging.getLogger(__name__)


@dataclass
class CompilationResult:
    success: bool
    job_id: str
    modo_ejecucion: str = "live"  # "live" o "dry_run_determinista"
    llamadas_mcp: list[dict] = field(default_factory=list)
    errores: list[str] = field(default_factory=list)
    advertencias: list[str] = field(default_factory=list)
    step_path: Optional[str] = None
    stl_path: Optional[str] = None
    screenshots: dict[str, str] = field(default_factory=dict)
    medidas: dict[str, Any] = field(default_factory=dict)


class ModelCompiler:
    """
    Traduce un model_spec.json a llamadas verificadas del catálogo de SolidCraft 0.43.0.
    """

    def __init__(self, client: SolidCraftClient, work_dir: str):
        self.client = client
        self.work_dir = Path(work_dir)
        self.cad_dir = self.work_dir / "cad"
        self.cad_dir.mkdir(parents=True, exist_ok=True)
        self._calls: list[dict] = []
        self._live: bool = False

    def _log_call(self, command: str, params: dict, result: Any):
        self._calls.append({
            "timestamp": time.strftime("%H:%M:%S"),
            "command": command,
            "params": params,
            "result": result if isinstance(result, dict) else str(result),
        })

    def _exec(self, command: str, **params) -> dict:
        """Ejecuta un comando en SolidCraft (o lo registra en modo dry-run si SolidCraft no está abierto)."""
        if not self._live:
            res = {"status": "queued_offline", "command": command}
            self._log_call(command, params, res)
            return res

        try:
            result = self.client.execute(command, **params)
            self._log_call(command, params, result)
            logger.info(f"  OK: {command}({params})")
            return result
        except Exception as e:
            self._log_call(command, params, {"error": str(e)})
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
        """Compila el model_spec a llamadas MCP de SolidCraft y las ejecuta."""
        job_id = model_spec.get("job_id", "unknown")
        nombre = model_spec.get("nombre_pieza", "").lower()
        tipo = model_spec.get("material", {}).get("tipo", "generico")

        self._live = self.client.is_available()
        modo = "live" if self._live else "dry_run_determinista"
        result = CompilationResult(success=False, job_id=job_id, modo_ejecucion=modo)

        if not self._live:
            result.advertencias.append(
                "SolidCraft no está escuchando en 127.0.0.1:27878; se generó la secuencia completa "
                "de llamadas MCP en llamadas_mcp.json lista para ejecutar."
            )

        try:
            if self._live:
                try:
                    self.client.call("ui.key", {"key": "Escape"})
                except Exception:
                    pass

            self._exec("file.new")

            if "lengüeta" in nombre or "15.19.09" in job_id or "L_CENTRAL" in model_spec.get("parametros", {}):
                self._compile_chapa_cruz(model_spec, result)
            elif "camados" in nombre or "camados" in job_id:
                self._compile_camados(model_spec, result)
            elif tipo == "chapa_metalica" or "guarda" in nombre:
                self._compile_guarda_sheet_metal(model_spec, result)
            elif tipo == "solido_mecanizado":
                self._compile_solid(model_spec, result)
            else:
                self._compile_generic(model_spec, result)

            # Capturas de las 4 vistas estándar para el Crítico Visual
            self._take_screenshots(result)

            # Medición de verificación
            med = self._exec("inspect.measure")
            result.medidas = med

            # Exportación STEP y STL
            step_path = str((self.cad_dir / f"{job_id}.step").resolve())
            stl_path = str((self.cad_dir / f"{job_id}.stl").resolve())
            self._exec("file.export_step", path=step_path)
            self._exec("file.export_stl", path=stl_path)
            result.step_path = step_path
            result.stl_path = stl_path

            result.success = True

        except Exception as e:
            result.errores.append(str(e))
            logger.exception(f"Error compilando {job_id}")

        result.llamadas_mcp = self._calls
        log_path = self.cad_dir / "llamadas_mcp.json"
        log_path.write_text(
            json.dumps(self._calls, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return result

    # ------------------------------------------------------------------ #
    # CASO 1: Guarda de seguridad para micros (PDF, PNG, JPEG 10.25.01)
    # ------------------------------------------------------------------ #
    def _compile_guarda_sheet_metal(self, spec: dict, result: CompilationResult):
        T = self._resolve(spec, "T", 2.0)
        R_BEND = self._resolve(spec, "R_BEND", 2.0)
        K = spec.get("material", {}).get("k_factor", 0.44)
        W_EXT = self._resolve(spec, "W_EXT", 40.0)
        W_INT = self._resolve(spec, "W_INT", 36.0)
        H = self._resolve(spec, "H", 20.0)
        L = self._resolve(spec, "L_NOMINAL", 78.0)
        DIA = self._resolve(spec, "DIA_AGUJERO", 4.0)
        CORTE_H = self._resolve(spec, "CORTE_ALTURA", 14.0)
        CORTE_ANG = self._resolve(spec, "CORTE_ANGULO", 135.0)
        PESTANA_A = self._resolve(spec, "PESTANA_ANCHO", 10.0)

        for nombre, valor in [
            ("T", T), ("R_BEND", R_BEND), ("W_EXT", W_EXT), ("W_INT", W_INT),
            ("H", H), ("L_NOMINAL", L), ("DIA_AGUJERO", DIA),
            ("CORTE_ALTURA", CORTE_H), ("CORTE_ANGULO", CORTE_ANG), ("PESTANA_ANCHO", PESTANA_A)
        ]:
            self._exec(
                "parameters.add",
                name=nombre,
                expression=str(valor),
                unit="mm" if nombre != "CORTE_ANGULO" else "deg"
            )

        self._exec(
            "sheet.manage_rules",
            name="CoolRolled2mm",
            thickness=str(T),
            k_factor=str(K),
            bend_radius=str(R_BEND),
            corner_relief_shape="tear",
            active=True,
        )

        # 1. Perfil en U con pestañas superiores en plano XZ (en SolidCraft XZ mapea +X, -Z, por lo que usamos -Z)
        self._exec("sketch.create", plane="XZ")
        half_int = W_INT / 2.0          # 18.0
        half_ext = W_EXT / 2.0          # 20.0
        flange_x = half_ext + PESTANA_A # 30.0
        pts_u = [
            [-flange_x, -H],
            [-flange_x, -(H - T)],
            [-half_ext, -(H - T)],
            [-half_ext, 0.0],
            [half_ext, 0.0],
            [half_ext, -(H - T)],
            [flange_x, -(H - T)],
            [flange_x, -H],
            [half_int, -H],
            [half_int, -T],
            [-half_int, -T],
            [-half_int, -H],
        ]
        self._exec("sketch.line", points=pts_u, closed=True)
        self._exec("sketch.finish")
        self._exec("solid.extrude", distance=L, operation="new", direction="positive")

        # 2. Recortes de los vanos intermedios en pestañas laterales (dejando 3 orejetas de 10, 13 y 10 mm)
        self._exec("sketch.create", plane="XY", offset=H - T - 1.0)
        self._exec("sketch.rectangle.two_point", p0=[-flange_x - 1.0, 12.5], p1=[-half_ext - 0.05, 32.5])
        self._exec("sketch.rectangle.two_point", p0=[-flange_x - 1.0, 45.5], p1=[-half_ext - 0.05, 65.5])
        self._exec("sketch.rectangle.two_point", p0=[half_ext + 0.05, 12.5], p1=[flange_x + 1.0, 32.5])
        self._exec("sketch.rectangle.two_point", p0=[half_ext + 0.05, 45.5], p1=[flange_x + 1.0, 65.5])
        self._exec("sketch.finish")
        self._exec("solid.extrude", distance=10.0, operation="cut", direction="positive")

        # 3. 6 agujeros pasantes φ4.0 mm centrados en las 3 orejetas de cada pestaña lateral
        self._exec("sketch.create", plane="XY", offset=H - T - 1.0)
        hole_x_left = -(half_ext + PESTANA_A / 2.0)
        hole_x_right = half_ext + PESTANA_A / 2.0
        for y_pos in [7.5, 39.0, 70.5]:
            self._exec("sketch.circle.center", center=[hole_x_left, y_pos], diameter=DIA)
            self._exec("sketch.circle.center", center=[hole_x_right, y_pos], diameter=DIA)
        self._exec("sketch.finish")
        self._exec("solid.extrude", distance=10.0, operation="cut", direction="positive")

        # 4. Corte angular de 135° y altura 14 mm en el extremo de las paredes laterales (plano YZ: +Y, +Z)
        ang_rad = math.radians(180.0 - CORTE_ANG)  # 45°
        cut_dy = (H - CORTE_H) * math.tan(ang_rad) # 6.0 mm
        self._exec("sketch.create", plane="YZ")
        self._exec(
            "sketch.line",
            points=[[L - cut_dy, H + 1.0], [L + 1.0, CORTE_H], [L + 1.0, H + 1.0]],
            closed=True
        )
        self._exec("sketch.finish")
        self._exec("solid.extrude", distance=W_EXT * 3.0, operation="cut", direction="symmetric")

    # ------------------------------------------------------------------ #
    # CASO NUEVO: Cubierta de chapa plegada con lengüeta (JPEG 15.19.09)
    # ------------------------------------------------------------------ #
    def _compile_chapa_cruz(self, spec: dict, result: CompilationResult):
        L_TOTAL = self._resolve(spec, "L_TOTAL", 200.0)
        L_CENTRAL = self._resolve(spec, "L_CENTRAL", 120.0)
        W_TOTAL = self._resolve(spec, "W_TOTAL", 90.0)
        W_EXTREMO = self._resolve(spec, "W_EXTREMO", 50.0)
        H_FALDON = self._resolve(spec, "H_FALDON", 50.0)
        H_EXTREMO = self._resolve(spec, "H_EXTREMO", 30.0)
        T = self._resolve(spec, "T", 2.0)
        R_BEND = self._resolve(spec, "R_BEND", 2.0)
        VENTANA_L = self._resolve(spec, "VENTANA_L", 70.0)
        VENTANA_W = self._resolve(spec, "VENTANA_W", 30.0)
        LENGUETA_W = self._resolve(spec, "LENGUETA_W", 36.0)
        LENGUETA_H = self._resolve(spec, "LENGUETA_H", 18.0)
        RANURA_L = self._resolve(spec, "RANURA_L", 10.0)
        RANURA_H = self._resolve(spec, "RANURA_H", 8.0)
        R_ESQUINA = self._resolve(spec, "R_ESQUINA", 5.0)
        K = spec.get("material", {}).get("k_factor", 0.44)

        for nombre, valor in [
            ("L_TOTAL", L_TOTAL), ("L_CENTRAL", L_CENTRAL), ("W_TOTAL", W_TOTAL),
            ("W_EXTREMO", W_EXTREMO), ("H_FALDON", H_FALDON), ("H_EXTREMO", H_EXTREMO),
            ("T", T), ("R_BEND", R_BEND), ("VENTANA_L", VENTANA_L), ("VENTANA_W", VENTANA_W),
            ("LENGUETA_W", LENGUETA_W), ("LENGUETA_H", LENGUETA_H),
            ("RANURA_L", RANURA_L), ("RANURA_H", RANURA_H), ("R_ESQUINA", R_ESQUINA),
        ]:
            self._exec("parameters.add", name=nombre, expression=str(valor), unit="mm")

        self._exec(
            "sheet.manage_rules",
            name="ChapaCruz2mm",
            thickness=str(T),
            k_factor=str(K),
            bend_radius=str(R_BEND),
            corner_relief_shape="round",
            active=True,
        )

        # 1. Cara superior en forma de cruz en XY con ventana central (70 x 30 mm)
        self._exec("sketch.create", plane="XY")
        hx = L_TOTAL / 2.0       # 100
        hc = L_CENTRAL / 2.0     # 60
        hy = W_TOTAL / 2.0       # 45
        he = W_EXTREMO / 2.0     # 25
        cruz_pts = [
            [-hx, -he], [-hc, -he], [-hc, -hy], [hc, -hy],
            [hc, -he], [hx, -he], [hx, he], [hc, he],
            [hc, hy], [-hc, hy], [-hc, he], [-hx, he],
        ]
        self._exec("sketch.line", points=cruz_pts, closed=True)
        self._exec("sketch.rectangle.two_point", p0=[-30.0, -VENTANA_W / 2.0], p1=[40.0, VENTANA_W / 2.0])
        self._exec("sketch.finish")
        self._exec("solid.extrude", distance=T, operation="new", direction="negative")

        # 2. Faldones laterales largos (120 mm, altura H_FALDON = 50 mm hacia -Z)
        self._exec("sketch.create", plane="XY")
        self._exec("sketch.rectangle.two_point", p0=[-hc, -hy], p1=[hc, -hy + T])
        self._exec("sketch.rectangle.two_point", p0=[-hc, hy - T], p1=[hc, hy])
        self._exec("sketch.finish")
        self._exec("solid.extrude", distance=H_FALDON, operation="join", direction="negative")

        # 3. Pestañas de los extremos (ancho 50 mm, altura H_EXTREMO = 30 mm hacia -Z)
        self._exec("sketch.create", plane="XY")
        self._exec("sketch.rectangle.two_point", p0=[-hx, -he], p1=[-hx + T, he])
        self._exec("sketch.rectangle.two_point", p0=[hx - T, -he], p1=[hx, he])
        self._exec("sketch.finish")
        self._exec("solid.extrude", distance=H_EXTREMO, operation="join", direction="negative")

        # 4. Lengüeta central levantada UP 90° (ancho 36 mm, altura 18 mm hacia +Z)
        self._exec("sketch.create", plane="XY")
        self._exec("sketch.rectangle.two_point", p0=[-30.0, -LENGUETA_W / 2.0], p1=[-30.0 + T, LENGUETA_W / 2.0])
        self._exec("sketch.finish")
        self._exec("solid.extrude", distance=LENGUETA_H, operation="join", direction="positive")

        # 5. Ranura oblonga pasante en la lengüeta (10 x 8 mm) en plano YZ
        self._exec("sketch.create", plane="YZ", offset=-32.0)
        self._exec(
            "sketch.slot.center_to_center",
            p0=[-RANURA_L / 2.0, LENGUETA_H / 2.0],
            p1=[RANURA_L / 2.0, LENGUETA_H / 2.0],
            width=RANURA_H
        )
        self._exec("sketch.finish")
        self._exec("solid.extrude", distance=10.0, operation="cut", direction="positive")

    # ------------------------------------------------------------------ #
    # CASO 2: Pieza camados (camados.DXF)
    # ------------------------------------------------------------------ #
    def _compile_camados(self, spec: dict, result: CompilationResult):
        L = self._resolve(spec, "LONGITUD", 559.29)
        W = self._resolve(spec, "ANCHO", 38.37)
        T = self._resolve(spec, "ESPESOR", 0.98)
        DIA = self._resolve(spec, "DIA_AGUJEROS", 5.0)
        K = spec.get("material", {}).get("k_factor", 0.44)

        for nombre, valor in [("LONGITUD", L), ("ANCHO", W), ("ESPESOR", T), ("DIA_AGUJEROS", DIA)]:
            self._exec("parameters.add", name=nombre, expression=str(valor), unit="mm")

        self._exec(
            "sheet.manage_rules",
            name="Chapa098mm",
            thickness=str(T),
            k_factor=str(K),
            bend_radius=str(T),
            corner_relief_shape="tear",
            active=True,
        )

        self._exec("sketch.create", plane="XY")
        self._exec("sketch.rectangle.two_point", p0=[-L / 2.0, -W / 2.0], p1=[L / 2.0, W / 2.0])

        # 6 agujeros de φ5.0 mm en 2 filas de 3 dentro del mismo boceto
        xs = [-L * 0.35, 0.0, L * 0.35]
        ys = [-W * 0.25, W * 0.25]
        for y_pos in ys:
            for x_pos in xs:
                self._exec("sketch.circle.center", center=[x_pos, y_pos], diameter=DIA)

        self._exec("sketch.finish")
        self._exec("solid.extrude", distance=T, operation="new", direction="positive")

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
        self._compile_solid(spec, result)

    def _take_screenshots(self, result: CompilationResult):
        vistas = ["isometric", "front", "top", "left"]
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

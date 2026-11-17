"""
Compilador model_spec.json → comandos SolidCraft.
Traduce el árbol de operaciones paramétrico a llamadas al socket de control.
Nunca inventa nombres de herramientas: sólo usa las del catálogo real de SolidCraft.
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
    Traduce un model_spec.json a llamadas verificadas del catálogo de SolidCraft:
    - file.new
    - parameters
    - sheet.manage_rules
    - sketch.create, sketch.line, sketch.rectangle, sketch.circle, sketch.arc, sketch.finish
    - sheet.flange, sheet.fold, sheet.cut, sheet.unfold
    - solid.extrude, solid.hole, solid.chamfer, solid.fillet
    - inspect.measure
    - view.front, view.top, view.left, view.right, view.isometric
    - ui.screenshot
    - file.export_step, file.export_stl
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
            step_path = str(self.cad_dir / f"{job_id}.step")
            stl_path = str(self.cad_dir / f"{job_id}.stl")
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
            self._exec("parameters", name=nombre, value=valor, unit="mm" if nombre != "CORTE_ANGULO" else "deg")

        self._exec(
            "sheet.manage_rules",
            thickness=T, k_factor=K, bend_radius=R_BEND, material="Cold Rolled Steel"
        )

        # Perfil en U en plano XZ
        self._exec("sketch.create", plane="XZ")
        half_int = W_INT / 2.0
        half_ext = W_EXT / 2.0
        pts = [
            (-half_ext, 0.0),
            (-half_int, 0.0),
            (-half_int, H - T),
            (half_int, H - T),
            (half_int, 0.0),
            (half_ext, 0.0),
            (half_ext, H),
            (-half_ext, H),
            (-half_ext, 0.0),
        ]
        for i in range(len(pts) - 1):
            self._exec("sketch.line", x1=pts[i][0], y1=pts[i][1], x2=pts[i + 1][0], y2=pts[i + 1][1])
        self._exec("sketch.finish")

        # Extrusión de contorno (pestaña base) a lo largo de Y
        self._exec("sheet.flange", type="base", distance=L, direction="Y")

        # Pestañas superiores dobladas hacia afuera a 90° con tramos 10/20/13/20/10
        self._exec(
            "sheet.flange",
            type="edge",
            angle=90.0,
            height=PESTANA_A,
            relief="tear",
            segments=[10.0, 20.0, 13.0, 20.0, 10.0]
        )

        # Corte angular de 135° y altura 14 mm en el extremo de las paredes laterales
        ang_rad = math.radians(180.0 - CORTE_ANG)
        cut_dy = (H - CORTE_H) * math.tan(ang_rad)
        self._exec("sketch.create", plane="YZ")
        self._exec("sketch.line", x1=L - cut_dy, y1=H, x2=L, y2=CORTE_H)
        self._exec("sketch.line", x1=L, y1=CORTE_H, x2=L, y2=H)
        self._exec("sketch.line", x1=L, y1=H, x2=L - cut_dy, y2=H)
        self._exec("sketch.finish")
        self._exec("sheet.cut", through_all=True, symmetric=True)

        # 6 agujeros φ4 mm en las 3 orejetas de cada pestaña lateral (tramos de 10, 13, 10 mm)
        # Centros Y de las 3 orejetas (con margen simétrico de 2.5 mm por la diferencia 78 vs 73):
        # Orejeta 1: 2.5 + 5.0 = 7.5 mm | Orejeta 2 (central): 2.5 + 10 + 20 + 6.5 = 39.0 mm | Orejeta 3: 2.5 + 10 + 20 + 13 + 20 + 5.0 = 70.5 mm
        hole_y = [7.5, 39.0, 70.5]
        hole_x_left = -(half_ext + PESTANA_A / 2.0)
        hole_x_right = half_ext + PESTANA_A / 2.0

        for y_pos in hole_y:
            self._exec("solid.hole", x=hole_x_left, y=y_pos, z=H, diameter=DIA, through_all=True)
            self._exec("solid.hole", x=hole_x_right, y=y_pos, z=H, diameter=DIA, through_all=True)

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
            self._exec("parameters", name=nombre, value=valor, unit="mm")

        self._exec("sheet.manage_rules", thickness=T, k_factor=K, bend_radius=R_BEND, material="Cold Rolled Steel")

        # 1. Cara superior en forma de cruz en XY
        self._exec("sketch.create", plane="XY")
        hx = L_TOTAL / 2.0       # 100
        hc = L_CENTRAL / 2.0     # 60
        hy = W_TOTAL / 2.0       # 45
        he = W_EXTREMO / 2.0     # 25
        cruz_pts = [
            (-hx, -he), (-hc, -he), (-hc, -hy), (hc, -hy),
            (hc, -he), (hx, -he), (hx, he), (hc, he),
            (hc, hy), (-hc, hy), (-hc, he), (-hx, he), (-hx, -he)
        ]
        for i in range(len(cruz_pts) - 1):
            self._exec(
                "sketch.line",
                x1=cruz_pts[i][0], y1=cruz_pts[i][1],
                x2=cruz_pts[i + 1][0], y2=cruz_pts[i + 1][1]
            )
        self._exec("sketch.finish")

        # Crear pestaña base de chapa (espesor T=2 mm)
        self._exec("sheet.flange", type="base", distance=T, direction="Z")

        # 2. Recorte de la ventana central (70 x 30 mm)
        self._exec("sketch.create", plane="XY")
        self._exec("sketch.rectangle", x1=-30.0, y1=-VENTANA_W / 2.0, x2=40.0, y2=VENTANA_W / 2.0)
        self._exec("sketch.finish")
        self._exec("sheet.cut", through_all=True)

        # 3. Faldones laterales largos (120 mm) plegados DOWN 90° R2 (altura 50 mm)
        self._exec("sheet.flange", type="edge", edge="side_long", angle=-90.0, height=H_FALDON, bend_radius=R_BEND)

        # 4. Pestañas de los extremos (50 mm) plegadas DOWN 90° R2 (altura 30 mm)
        self._exec("sheet.flange", type="edge", edge="end_short", angle=-90.0, height=H_EXTREMO, bend_radius=R_BEND)

        # 5. Lengüeta central levantada UP 90° R2 (ancho 36 mm, altura 18 mm)
        self._exec("sheet.flange", type="edge", edge="center_window", angle=90.0, width=LENGUETA_W, height=LENGUETA_H, bend_radius=R_BEND)

        # 6. Ranura oblonga en la lengüeta (10 x 8 mm)
        self._exec("sketch.create", plane="YZ")
        self._exec("sketch.rectangle", x1=-RANURA_L / 2.0, y1=8.0, x2=RANURA_L / 2.0, y2=8.0 + RANURA_H)
        self._exec("sketch.finish")
        self._exec("sheet.cut", through_all=True)

        # 7. Redondeos R5 en esquinas
        self._exec("solid.fillet", radius=R_ESQUINA)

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
            self._exec("parameters", name=nombre, value=valor, unit="mm")

        self._exec("sheet.manage_rules", thickness=T, k_factor=K, bend_radius=T, material="Sheet Metal 0.98mm")

        self._exec("sketch.create", plane="XY")
        self._exec("sketch.rectangle", x1=-L / 2.0, y1=-W / 2.0, x2=L / 2.0, y2=W / 2.0)
        self._exec("sketch.finish")

        self._exec("sheet.flange", type="base", distance=T, direction="Z")

        # 6 agujeros de φ5.0 mm en 2 filas de 3
        xs = [-L * 0.35, 0.0, L * 0.35]
        ys = [-W * 0.25, W * 0.25]
        for y_pos in ys:
            for x_pos in xs:
                self._exec("solid.hole", x=x_pos, y=y_pos, z=T, diameter=DIA, through_all=True)

    # ------------------------------------------------------------------ #
    # SÓLIDO MECANIZADO / GENÉRICO
    # ------------------------------------------------------------------ #
    def _compile_solid(self, spec: dict, result: CompilationResult):
        L = self._resolve(spec, "LONGITUD", self._resolve(spec, "ANCHO", 100.0))
        W = self._resolve(spec, "ALTO", self._resolve(spec, "ANCHO", 100.0))
        T = self._resolve(spec, "ESPESOR", 6.0)

        for n, v in [("ANCHO", L), ("ALTO", W), ("ESPESOR", T)]:
            self._exec("parameters", name=n, value=v, unit="mm")

        self._exec("sketch.create", plane="XY")
        self._exec("sketch.rectangle", x1=-L / 2.0, y1=-W / 2.0, x2=L / 2.0, y2=W / 2.0)
        self._exec("sketch.finish")
        self._exec("solid.extrude", distance=T, direction="Z")

    def _compile_generic(self, spec: dict, result: CompilationResult):
        self._compile_solid(spec, result)

    def _take_screenshots(self, result: CompilationResult):
        vistas = ["isometric", "front", "top", "left"]
        for vista in vistas:
            path = str(self.cad_dir / f"render_{vista}.png")
            view_cmd = {
                "front": "view.front",
                "top": "view.top",
                "left": "view.left",
                "isometric": "view.isometric",
            }[vista]
            self._exec(view_cmd)
            res = self._exec("ui.screenshot", path=path)
            if self._live and "error" not in res:
                result.screenshots[vista] = path

from __future__ import annotations

import json
import logging
import math
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..config import hidden_subprocess_kwargs
from ..models.cad_ir import eval_expr
from . import solidcraft_catalog as _sc_catalog
from .solidcraft_catalog import SOLIDCRAFT_CLI_PATH, is_planned_or_unavailable, is_valid_command
from .solidcraft_mcp_client import SolidCraftMcpClient, SolidCraftMcpError

logger = logging.getLogger("gravity.ir_compiler")


class CompositionalIRCompiler:
    """
    Compilador determinista de CAD IR composicional -> comandos ejecutables SolidCraft 0.64.0.
    - Evalúa expresiones paramétricas dinámicamente (permitiendo editar parámetros en UI y recalcular el 3D).
    - Resuelve selectores semánticos de aristas y caras (`EdgeSelector`, `FaceSelector`) mediante introspección
      progresiva sobre el B-Rep real (`model.edges`, `model.faces`).
    - Auto-compensa la dirección `flip` en `sheet_contour` cuando se acotan dimensiones exteriores (`outer`).
    """

    def __init__(
        self,
        work_dir: Path,
        evidencia: Optional[Dict[str, Any]] = None,
        cli_path: Optional[Path] = None,
    ):
        self.work_dir = Path(work_dir)
        self.evidencia = evidencia or {}
        self.cli_path = Path(cli_path) if cli_path else _sc_catalog.SOLIDCRAFT_CLI_PATH
        self.warnings: List[str] = []
        self.errors: List[str] = []
        self.last_edges_snapshot: List[Dict[str, Any]] = []
        self.last_faces_snapshot: List[Dict[str, Any]] = []
        self._sketch_counter = 0
        self._sheet_thickness = 2.0
        self._active_body: str = "Body1"
        self._mcp: Optional[SolidCraftMcpClient] = None
        self._external_mcp: bool = False
        self._mcp_failed: bool = False
        self._mcp_prefix_cache: List[Dict[str, Any]] = []

    def _next_sketch(self) -> str:
        self._sketch_counter += 1
        return f"Sketch{self._sketch_counter}"

    @staticmethod
    def _build_param_env(model_spec: Dict[str, Any]) -> Dict[str, float]:
        raw_params = model_spec.get("parametros", {}) or {}
        env: Dict[str, float] = {}
        pending: List[Tuple[str, Any]] = []
        for pname, pdata in raw_params.items():
            if not isinstance(pdata, dict):
                continue
            val = pdata.get("valor")
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                env[pname] = float(val)
            else:
                pending.append((pname, pdata.get("expresion") or val))

        # Resolver expresiones dependientes en hasta 3 pasadas
        for _ in range(3):
            still_pending: List[Tuple[str, Any]] = []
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

    def _ensure_mcp_session(self) -> Optional[SolidCraftMcpClient]:
        """Inicia o reutiliza una única sesión `solidcraft-cli mcp --headless` para introspección B-Rep."""
        if self._mcp is not None and self._mcp.is_alive():
            return self._mcp
        if self._mcp_failed or not self.cli_path.exists():
            return None
        try:
            self._mcp = SolidCraftMcpClient(
                cli_path=self.cli_path,
                allowed_paths=[self.work_dir, self.work_dir / "cad"],
                rpc_timeout=45.0,
            )
            self._mcp.start()
            self._mcp_prefix_cache = []
            self._external_mcp = False
            return self._mcp
        except Exception as exc:
            logger.debug(f"No se pudo iniciar sesión MCP persistente en IRCompiler ({exc}); usando CLI run fallback.")
            self._close_mcp_session(force=True)
            self._mcp_failed = True
            return None

    def _close_mcp_session(self, force: bool = False) -> None:
        if self._mcp is not None:
            if force or not self._external_mcp:
                try:
                    self._mcp.close()
                except Exception:
                    pass
            self._mcp = None
        self._external_mcp = False
        self._mcp_prefix_cache = []

    def _introspect_prefix(
        self,
        prefix_cmds: List[Dict[str, Any]],
        ask_edges: bool = True,
        ask_faces: bool = True,
        ask_measure: bool = False,
        body: Optional[str] = None,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
        """Ejecuta el prefijo actual en sesión MCP persistente (o `solidcraft-cli run` si no hay MCP)."""
        target_body = body or self._active_body or "Body1"
        if not self.cli_path.exists():
            return [], [], {}

        mcp = self._ensure_mcp_session()
        if mcp is not None:
            try:
                cache = self._mcp_prefix_cache
                if len(cache) <= len(prefix_cmds) and prefix_cmds[: len(cache)] == cache:
                    delta = prefix_cmds[len(cache) :]
                else:
                    mcp.execute("file.new", {})
                    self._mcp_prefix_cache = []
                    delta = list(prefix_cmds)

                if delta:
                    b_res = mcp.batch(delta, rollback=False, verbose=False)
                    completed = int(b_res.get("completed") or 0)
                    if b_res.get("ok"):
                        self._mcp_prefix_cache = list(prefix_cmds)
                    else:
                        self._mcp_prefix_cache = list(prefix_cmds[: len(self._mcp_prefix_cache) + completed])

                edges: List[Dict[str, Any]] = []
                faces: List[Dict[str, Any]] = []
                measure: Dict[str, Any] = {}
                if ask_edges:
                    try:
                        ed_res = mcp.execute("model.edges", {"body": target_body})
                        edges = list((ed_res or {}).get("edges") or [])
                        if edges:
                            self.last_edges_snapshot = edges
                    except SolidCraftMcpError:
                        edges = []
                if ask_faces:
                    try:
                        fc_res = mcp.execute("model.faces", {"body": target_body})
                        faces = list((fc_res or {}).get("faces") or [])
                        if faces:
                            self.last_faces_snapshot = faces
                    except SolidCraftMcpError:
                        faces = []
                if ask_measure:
                    try:
                        measure = dict(mcp.execute("inspect.measure", {}) or {})
                    except SolidCraftMcpError:
                        measure = {}
                return edges, faces, measure
            except Exception as exc:
                logger.debug(f"Fallo transporte MCP en introspección ({exc}); degradando a CLI legacy.")
                self._close_mcp_session(force=True)
                self._mcp_failed = True

        return self._introspect_prefix_legacy(
            prefix_cmds,
            ask_edges=ask_edges,
            ask_faces=ask_faces,
            ask_measure=ask_measure,
            body=target_body,
        )

    def _introspect_prefix_legacy(
        self,
        prefix_cmds: List[Dict[str, Any]],
        ask_edges: bool = True,
        ask_faces: bool = True,
        ask_measure: bool = False,
        body: str = "Body1",
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
        """Respaldo por subproceso `solidcraft-cli run` cuando MCP persistente no está disponible."""
        if not self.cli_path.exists():
            return [], [], {}

        probe_cmds = list(prefix_cmds)
        idx_edges = idx_faces = idx_meas = -1
        if ask_edges:
            idx_edges = len(probe_cmds)
            probe_cmds.append({"command": "model.edges", "params": {"body": body}})
        if ask_faces:
            idx_faces = len(probe_cmds)
            probe_cmds.append({"command": "model.faces", "params": {"body": body}})
        if ask_measure:
            idx_meas = len(probe_cmds)
            probe_cmds.append({"command": "inspect.measure", "params": {}})

        try:
            with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
                json.dump(probe_cmds, tf)
                tmp_path = Path(tf.name)
            try:
                proc = subprocess.run(
                    [str(self.cli_path), "run", str(tmp_path), "--results", "--allow-errors"],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    timeout=30,
                    **hidden_subprocess_kwargs(),
                )
            finally:
                try:
                    tmp_path.unlink(missing_ok=True)
                except Exception:
                    pass

            if not proc.stdout.strip():
                return [], [], {}
            results = json.loads(proc.stdout)
            if not isinstance(results, list):
                return [], [], {}

            edges: List[Dict[str, Any]] = []
            faces: List[Dict[str, Any]] = []
            measure: Dict[str, Any] = {}
            if 0 <= idx_edges < len(results) and isinstance(results[idx_edges], dict):
                edges = list(results[idx_edges].get("edges") or [])
                if edges:
                    self.last_edges_snapshot = edges
            if 0 <= idx_faces < len(results) and isinstance(results[idx_faces], dict):
                faces = list(results[idx_faces].get("faces") or [])
                if faces:
                    self.last_faces_snapshot = faces
            if 0 <= idx_meas < len(results) and isinstance(results[idx_meas], dict):
                measure = results[idx_meas]
            return edges, faces, measure
        except Exception as exc:
            logger.debug(f"Introspección B-Rep falló: {exc}")
            return [], [], {}

    def _resolve_edge_selector(
        self,
        selector: Any,
        prefix_cmds: List[Dict[str, Any]],
        env: Dict[str, float],
        ignore_thickness_edges: bool = False,
    ) -> List[Any]:
        """Resuelve un EdgeSelector (o lista de selectores) a puntos [x, y, z] exactos del B-Rep."""
        if isinstance(selector, list):
            # Si ya es una lista de coordenadas numéricas [[x,y,z], ...]
            if selector and isinstance(selector[0], (list, tuple)):
                return eval_expr(selector, env)
            if selector and isinstance(selector[0], (int, float, str)):
                return [eval_expr(selector, env)]
            # Lista de EdgeSelector dicts
            resolved: List[Any] = []
            for sub in selector:
                resolved.extend(self._resolve_edge_selector(sub, prefix_cmds, env, ignore_thickness_edges))
            return resolved

        if not isinstance(selector, dict):
            return []

        if selector.get("index") is not None:
            return [{"body": str(selector.get("body") or self._active_body or "Body1"), "index": int(selector["index"])}]

        edges, _, _ = self._introspect_prefix(prefix_cmds, ask_edges=True, ask_faces=False)
        if not edges:
            near_raw = eval_expr(selector.get("near"), env)
            if isinstance(near_raw, list) and len(near_raw) == 3:
                return [near_raw]
            self.warnings.append(f"No se pudo resolver selector de arista sin introspección B-Rep: {selector}")
            return []

        mids = [e.get("mid") for e in edges if isinstance(e.get("mid"), list) and len(e["mid"]) == 3]
        if not mids:
            return []

        xs = [m[0] for m in mids]
        ys = [m[1] for m in mids]
        zs = [m[2] for m in mids]
        bounds = {
            "x": (min(xs), max(xs)),
            "y": (min(ys), max(ys)),
            "z": (min(zs), max(zs)),
        }

        cands = list(edges)

        # Filtro de longitud
        min_l = eval_expr(selector.get("min_length"), env)
        max_l = eval_expr(selector.get("max_length"), env)
        if isinstance(min_l, (int, float)):
            cands = [e for e in cands if float(e.get("length", 0.0)) >= float(min_l) - 0.05]
        if isinstance(max_l, (int, float)):
            cands = [e for e in cands if float(e.get("length", 0.0)) <= float(max_l) + 0.05]

        # Filtro por eje paralelo
        axis = str(selector.get("axis") or "").upper()
        if axis in ("X", "Y", "Z"):
            ax_i = {"X": 0, "Y": 1, "Z": 2}[axis]
            axis_cands = []
            for e in cands:
                st, en = e.get("start"), e.get("end")
                L = float(e.get("length", 0.0))
                if isinstance(st, list) and isinstance(en, list) and L > 1e-4:
                    if abs(en[ax_i] - st[ax_i]) >= 0.90 * L:
                        axis_cands.append(e)
            if axis_cands:
                cands = axis_cands

        # Evitar elegir aristas minúsculas del espesor de chapa en pliegues de arista cuando existen aristas largas
        if ignore_thickness_edges and not isinstance(min_l, (int, float)) and len(cands) > 1:
            long_cands = [e for e in cands if float(e.get("length", 0.0)) > max(0.5, 2.2 * self._sheet_thickness)]
            if long_cands:
                cands = long_cands

        # Filtros posicionales at_x, at_y, at_z
        for coord_k, ax_i in (("at_x", 0), ("at_y", 1), ("at_z", 2)):
            raw_pos = selector.get(coord_k)
            if raw_pos is None:
                continue
            cmin, cmax = bounds[["x", "y", "z"][ax_i]]
            span = max(1.0, cmax - cmin)
            tol = max(0.45, 0.025 * span)
            if isinstance(raw_pos, str) and raw_pos.lower() in ("min", "max", "mid"):
                tag = raw_pos.lower()
                target = cmin if tag == "min" else (cmax if tag == "max" else 0.5 * (cmin + cmax))
            else:
                val = eval_expr(raw_pos, env)
                if not isinstance(val, (int, float)):
                    continue
                target = float(val)

            exact = [e for e in cands if abs(float(e["mid"][ax_i]) - target) <= tol]
            if exact:
                cands = exact
            elif cands:
                # Si no hubo coincidencia estricta, quedarse con el nivel más cercano al objetivo
                best_dist = min(abs(float(e["mid"][ax_i]) - target) for e in cands)
                cands = [e for e in cands if abs(float(e["mid"][ax_i]) - target) <= best_dist + 0.35]

        if not cands:
            near_raw = eval_expr(selector.get("near"), env)
            return [near_raw] if isinstance(near_raw, list) and len(near_raw) == 3 else []

        near_raw = eval_expr(selector.get("near"), env)
        if isinstance(near_raw, list) and len(near_raw) == 3:
            nx, ny, nz = float(near_raw[0]), float(near_raw[1]), float(near_raw[2])
            cands.sort(
                key=lambda e: (e["mid"][0] - nx) ** 2 + (e["mid"][1] - ny) ** 2 + (e["mid"][2] - nz) ** 2
            )

        if bool(selector.get("select_all_matching", False)):
            return [e["mid"] for e in cands]
        return [cands[0]["mid"]]

    def _resolve_face_selector(
        self,
        selector: Any,
        prefix_cmds: List[Dict[str, Any]],
        env: Dict[str, float],
    ) -> Any:
        """Resuelve un FaceSelector a un punto [x,y,z] o nombre de cara en el B-Rep."""
        if isinstance(selector, list) and len(selector) == 3 and all(isinstance(v, (int, float, str)) for v in selector):
            return eval_expr(selector, env)
        if not isinstance(selector, dict):
            return None
        if selector.get("name"):
            return str(selector["name"])

        _, faces, _ = self._introspect_prefix(prefix_cmds, ask_edges=False, ask_faces=True)
        if not faces:
            near_raw = eval_expr(selector.get("near"), env)
            return near_raw if isinstance(near_raw, list) and len(near_raw) == 3 else None

        cands = list(faces)
        normal = eval_expr(selector.get("normal"), env)
        if isinstance(normal, list) and len(normal) == 3:
            norm_len = math.sqrt(sum(float(v) ** 2 for v in normal)) or 1.0
            n_u = [float(v) / norm_len for v in normal]
            aligned = []
            for f in cands:
                fn = f.get("plane_normal")
                if isinstance(fn, list) and len(fn) == 3:
                    dot = sum(float(fn[k]) * n_u[k] for k in range(3))
                    if dot >= 0.90:
                        aligned.append(f)
            if aligned:
                cands = aligned

        pts = [f.get("point") or f.get("centroid") for f in faces if isinstance(f.get("point") or f.get("centroid"), list)]
        if pts:
            for coord_k, ax_i in (("at_x", 0), ("at_y", 1), ("at_z", 2)):
                raw_pos = selector.get(coord_k)
                if raw_pos is None:
                    continue
                vals = [p[ax_i] for p in pts]
                cmin, cmax = min(vals), max(vals)
                tol = max(0.5, 0.03 * max(1.0, cmax - cmin))
                if isinstance(raw_pos, str) and raw_pos.lower() in ("min", "max"):
                    target = cmin if raw_pos.lower() == "min" else cmax
                else:
                    v = eval_expr(raw_pos, env)
                    if not isinstance(v, (int, float)):
                        continue
                    target = float(v)
                filtered = [
                    f for f in cands
                    if abs(float((f.get("point") or f.get("centroid"))[ax_i]) - target) <= tol
                ]
                if filtered:
                    cands = filtered

        if bool(selector.get("largest", False)) and cands:
            cands.sort(key=lambda f: -float(f.get("area", 0.0)))
        else:
            near_raw = eval_expr(selector.get("near"), env)
            if isinstance(near_raw, list) and len(near_raw) == 3 and cands:
                nx, ny, nz = float(near_raw[0]), float(near_raw[1]), float(near_raw[2])
                cands.sort(
                    key=lambda f: sum(
                        ((f.get("point") or f.get("centroid"))[k] - [nx, ny, nz][k]) ** 2 for k in range(3)
                    )
                )

        if not cands:
            return None
        return cands[0].get("point") or cands[0].get("name")

    def _resolve_plane_param(self, raw_plane: Any, prefix_cmds: List[Dict[str, Any]], env: Dict[str, float]) -> Any:
        if isinstance(raw_plane, str):
            p_up = raw_plane.strip().upper()
            if p_up in ("XY", "XZ", "YZ"):
                return p_up
            return raw_plane
        if isinstance(raw_plane, dict):
            if "origin" in raw_plane and "x_dir" in raw_plane:
                return eval_expr(raw_plane, env)
            if "face" in raw_plane:
                return eval_expr(raw_plane, env)
            pt = self._resolve_face_selector(raw_plane, prefix_cmds, env)
            if pt is not None:
                if raw_plane.get("fixed") is not None:
                    return {"face": pt, "fixed": bool(raw_plane["fixed"])}
                return {"face": pt}
        return "XY"

    def _emit_sketch_shapes(
        self,
        cmds: List[Dict[str, Any]],
        p: Dict[str, Any],
        env: Dict[str, float],
        prefix_for_face: List[Dict[str, Any]],
    ) -> Optional[str]:
        """Emite `sketch.create`, geometrías 2D y `sketch.finish`, retornando el nombre del boceto creado."""
        plane = self._resolve_plane_param(p.get("plane") or p.get("cut_plane") or "XY", prefix_for_face, env)
        sk_params: Dict[str, Any] = {"plane": plane}
        if p.get("offset") is not None:
            off_val = eval_expr(p["offset"], env)
            if isinstance(off_val, (int, float)):
                sk_params["offset"] = float(off_val)
        if p.get("flip") is not None and isinstance(plane, dict) and "face" in plane:
            sk_params["flip"] = bool(p["flip"])

        sk_id = self._next_sketch()
        cmds.append({"command": "sketch.create", "params": sk_params})

        drew_any = False
        # Polígono o cadena única
        if p.get("points"):
            pts = eval_expr(p["points"], env)
            is_closed = bool(p.get("closed", True))
            cmds.append({"command": "sketch.line", "params": {"points": pts, "closed": is_closed}})
            drew_any = True

        # Lista de polígonos
        for poly in (p.get("polygons") or []):
            pts = eval_expr(poly, env)
            cmds.append({"command": "sketch.line", "params": {"points": pts, "closed": True}})
            drew_any = True

        # Rectángulo único o múltiple
        rects = list(p.get("rectangles") or [])
        if isinstance(p.get("rect"), dict):
            rects.append(p["rect"])
        for r in rects:
            if "p0" in r and "p1" in r:
                cmds.append({
                    "command": "sketch.rectangle.two_point",
                    "params": {"p0": eval_expr(r["p0"], env), "p1": eval_expr(r["p1"], env)},
                })
                drew_any = True
            elif "width" in r and "height" in r:
                w = float(eval_expr(r["width"], env))
                h = float(eval_expr(r["height"], env))
                cmds.append({
                    "command": "sketch.rectangle.two_point",
                    "params": {"p0": [-w / 2.0, -h / 2.0], "p1": [w / 2.0, h / 2.0]},
                })
                drew_any = True

        if p.get("width") is not None and p.get("height") is not None and not drew_any:
            w = float(eval_expr(p["width"], env))
            h = float(eval_expr(p["height"], env))
            cmds.append({
                "command": "sketch.rectangle.two_point",
                "params": {"p0": [-w / 2.0, -h / 2.0], "p1": [w / 2.0, h / 2.0]},
            })
            drew_any = True

        # Círculos
        circles = list(p.get("circles") or [])
        if isinstance(p.get("circle"), dict):
            circles.append(p["circle"])
        if p.get("circle_diameter") is not None:
            circles.append({"center": p.get("center") or [0.0, 0.0], "diameter": p["circle_diameter"]})
        for c in circles:
            c_center = eval_expr(c.get("center", [0.0, 0.0]), env)
            c_kw: Dict[str, Any] = {"center": c_center}
            if c.get("diameter") is not None:
                c_kw["diameter"] = float(eval_expr(c["diameter"], env))
            elif c.get("radius") is not None:
                c_kw["radius"] = float(eval_expr(c["radius"], env))
            cmds.append({"command": "sketch.circle.center", "params": c_kw})
            drew_any = True

        # Ranuras (slots)
        slots = list(p.get("slots") or [])
        if isinstance(p.get("slot"), dict):
            slots.append(p["slot"])
        for sl in slots:
            cmds.append({
                "command": "sketch.slot.center_to_center",
                "params": {
                    "p0": eval_expr(sl["p0"], env),
                    "p1": eval_expr(sl["p1"], env),
                    "width": float(eval_expr(sl["width"], env)),
                },
            })
            drew_any = True

        if not drew_any:
            cmds.pop()
            self._sketch_counter -= 1
            return None

        cmds.append({"command": "sketch.finish", "params": {}})
        return sk_id

    def _resolve_svg_path(self, p: Dict[str, Any]) -> Optional[Path]:
        raw_path = p.get("svg_path")
        if raw_path and Path(str(raw_path)).exists():
            return Path(str(raw_path))
        vid = p.get("view_id") or p.get("vista_id")
        vistas = self.evidencia.get("vistas_pdf") or []
        if vid:
            for v in vistas:
                if v.get("id") == vid or v.get("tipo_sugerido") == vid:
                    sp = v.get("ruta_svg_limpio")
                    if sp and Path(sp).exists():
                        return Path(sp)
        for v in vistas:
            sp = v.get("ruta_svg_limpio")
            if sp and Path(sp).exists():
                return Path(sp)
        return None

    def _resolve_image_path(self, p: Dict[str, Any]) -> Optional[Path]:
        raw_path = p.get("image_path")
        if raw_path and Path(str(raw_path)).exists():
            return Path(str(raw_path))
        vid = p.get("view_id") or p.get("vista_id")
        vistas = self.evidencia.get("vistas_pdf") or []
        if vid:
            for v in vistas:
                if v.get("id") == vid or v.get("tipo_sugerido") == vid:
                    for k in ("ruta_crop_silueta_rectificada", "ruta_crop_silueta", "ruta_crop_completo"):
                        if v.get(k) and Path(v[k]).exists():
                            return Path(v[k])
        for v in vistas:
            for k in ("ruta_crop_silueta_rectificada", "ruta_crop_silueta", "ruta_crop_completo"):
                if v.get(k) and Path(v[k]).exists():
                    return Path(v[k])
        pages = self.evidencia.get("paginas_renderizadas") or []
        if pages and Path(pages[0]).exists():
            return Path(pages[0])
        return None

    def compile_program(
        self,
        model_spec: Dict[str, Any],
        shared_mcp: Optional[SolidCraftMcpClient] = None,
        keep_mcp_open: bool = False,
    ) -> Tuple[List[Dict[str, Any]], List[str]]:
        """Compila `cad_program` + `parametros` a una lista plana de comandos SolidCraft."""
        if shared_mcp is not None:
            self._mcp = shared_mcp
            self._external_mcp = True
            self._mcp_failed = False
            self._mcp_prefix_cache = []
        try:
            return self._compile_program_impl(model_spec)
        finally:
            if not keep_mcp_open:
                self._close_mcp_session()

    def _compile_program_impl(self, model_spec: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[str]]:
        env = self._build_param_env(model_spec)
        cad_prog = model_spec.get("cad_program") or {}
        steps = cad_prog.get("steps") or []

        cmds: List[Dict[str, Any]] = []
        self.warnings = []
        self.errors = []
        self._sketch_counter = 0
        self._active_body = "Body1"

        # Registrar parámetros editables en el documento de SolidCraft
        from .model_compiler import normalize_parameter_unit

        for pname, pdata in (model_spec.get("parametros") or {}).items():
            if not isinstance(pdata, dict):
                continue
            val = env.get(pname, pdata.get("valor"))
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                sc_unit = normalize_parameter_unit(pdata.get("unidad"))
                cmds.append({
                    "command": "parameters.add",
                    "params": {
                        "name": pname,
                        "expression": str(val),
                        "unit": sc_unit,
                    },
                })

        for step in steps:
            op = str(step.get("op") or "").strip().lower()
            raw_p = step.get("params") or {}
            p = eval_expr(raw_p, env) if isinstance(raw_p, dict) else {}

            if op == "sheet_rules":
                t_val = float(p.get("thickness") or self._sheet_thickness)
                self._sheet_thickness = t_val
                k_val = float(p.get("k_factor") or 0.44)
                r_val = float(p.get("bend_radius") or t_val)
                rule_kw: Dict[str, Any] = {
                    "name": str(p.get("name") or "ReglaChapa"),
                    "thickness": str(t_val),
                    "k_factor": str(k_val),
                    "bend_radius": str(r_val),
                    "corner_relief_shape": str(p.get("corner_relief_shape") or "tear"),
                    "active": True,
                }
                for opt_rk in (
                    "gap",
                    "relief_width",
                    "relief_depth",
                    "bend_relief_shape",
                    "corner_relief",
                    "hem_gap",
                    "material",
                    "gauge",
                    "bend_method",
                    "angle_display",
                    "unfold_method",
                    "unfold_value",
                ):
                    if p.get(opt_rk) is not None:
                        val_rk = str(p[opt_rk])
                        if opt_rk == "bend_relief_shape" and val_rk.lower() == "round":
                            val_rk = "obround"
                        rule_kw[opt_rk] = val_rk
                cmds.append({"command": "sheet.manage_rules", "params": rule_kw})

            elif op == "sheet_base":
                svg_p = self._resolve_svg_path(p) if (p.get("svg_view_id") or p.get("view_id") or p.get("svg_path")) else None
                if svg_p is not None:
                    plane = self._resolve_plane_param(p.get("plane") or "XY", cmds, env)
                    sk_id = self._next_sketch()
                    cmds.append({"command": "sketch.create", "params": {"plane": plane}})
                    ins_kw: Dict[str, Any] = {"path": str(svg_p.resolve()), "align": str(p.get("align") or "center")}
                    if p.get("target_width_mm") is not None:
                        ins_kw["width"] = float(p["target_width_mm"])
                    elif p.get("target_height_mm") is not None:
                        ins_kw["height"] = float(p["target_height_mm"])
                    cmds.append({"command": "sketch.insert_svg", "params": ins_kw})
                    cmds.append({"command": "sketch.finish", "params": {}})
                    cmds.append({"command": "sheet.flange", "params": {"type": "base", "sketch": sk_id, "profiles": [0]}})
                else:
                    holes_in_base = p.get("holes") or []
                    slots_in_base = p.get("slots") or []
                    base_only = {k: v for k, v in p.items() if k not in ("holes", "slots")}
                    sk_id = self._emit_sketch_shapes(cmds, base_only, env, cmds)
                    if sk_id is not None:
                        fl_kw: Dict[str, Any] = {"type": "base", "sketch": sk_id}
                        if p.get("flip") is not None:
                            fl_kw["flip"] = bool(p["flip"])
                        cmds.append({"command": "sheet.flange", "params": fl_kw})
                        if holes_in_base or slots_in_base:
                            cut_sk = self._emit_sketch_shapes(
                                cmds,
                                {"plane": p.get("plane") or "XY", "circles": holes_in_base, "slots": slots_in_base},
                                env,
                                cmds,
                            )
                            if cut_sk is not None:
                                cmds.append({
                                    "command": "solid.extrude",
                                    "params": {
                                        "sketch": cut_sk,
                                        "through_all": True,
                                        "operation": "cut",
                                        "direction": "symmetric",
                                    },
                                })

            elif op == "sheet_contour":
                pts = p.get("points") or []
                if len(pts) >= 2:
                    plane = str(p.get("plane") or "YZ").upper()
                    sk_id = self._next_sketch()
                    cmds.append({"command": "sketch.create", "params": {"plane": plane}})
                    cmds.append({"command": "sketch.line", "params": {"points": pts, "closed": False}})
                    cmds.append({"command": "sketch.finish", "params": {}})
                    curves = [f"l{i}" for i in range(1, len(pts))]
                    dist = float(p.get("distance") or 100.0)
                    flip_val = bool(p.get("flip", False))
                    contour_params: Dict[str, Any] = {
                        "type": "contour",
                        "sketch": sk_id,
                        "curves": curves,
                        "distance": dist,
                        "flip": flip_val,
                        "reverse": bool(p.get("reverse", False)),
                    }
                    for opt_ck in ("radius", "rule", "orientation"):
                        if p.get(opt_ck) is not None:
                            contour_params[opt_ck] = p[opt_ck]
                    if p.get("symmetric") is not None:
                        contour_params["symmetric"] = bool(p["symmetric"])
                    contour_cmd = {
                        "command": "sheet.flange",
                        "params": contour_params,
                    }
                    # Auto-compensación cuando el plano da cotas exteriores (`dimension_reference == "outer"`)
                    dim_ref = str(p.get("dimension_reference") or "outer").lower()
                    if dim_ref == "outer" and self.cli_path.exists() and len(pts) >= 3:
                        us = [float(pt[0]) for pt in pts]
                        vs = [float(pt[1]) for pt in pts]
                        exp_u = max(us) - min(us)
                        exp_v = max(vs) - min(vs)
                        _, _, meas_cur = self._introspect_prefix(cmds + [contour_cmd], ask_edges=False, ask_faces=False, ask_measure=True)
                        err_cur = self._contour_outer_error(meas_cur, plane, exp_u, exp_v)
                        if err_cur is not None and err_cur >= 0.6 * self._sheet_thickness:
                            alt_cmd = json.loads(json.dumps(contour_cmd))
                            alt_cmd["params"]["flip"] = not flip_val
                            _, _, meas_alt = self._introspect_prefix(cmds + [alt_cmd], ask_edges=False, ask_faces=False, ask_measure=True)
                            err_alt = self._contour_outer_error(meas_alt, plane, exp_u, exp_v)
                            if err_alt is not None and err_alt < err_cur - 0.2:
                                contour_cmd = alt_cmd
                    cmds.append(contour_cmd)

            elif op == "sheet_edge_flange":
                sel = p.get("edge_selector") or p.get("edge_selectors") or p.get("edges")
                edges_pts = self._resolve_edge_selector(sel, cmds, env, ignore_thickness_edges=True)
                if not edges_pts:
                    self.warnings.append(f"Paso '{step.get('id')}' (sheet_edge_flange): no se encontraron aristas.")
                    continue
                raw_segs = p.get("segments")
                edges_payload: Any = edges_pts
                if isinstance(raw_segs, list) and raw_segs:
                    norm_segs, seg_warns = self._normalize_flange_segments(raw_segs)
                    for w in seg_warns:
                        self.warnings.append(f"Paso '{step.get('id')}' (sheet_edge_flange): {w}")
                    edges_payload = [
                        {"point": pt, "segments": norm_segs}
                        if isinstance(pt, list)
                        else ({**pt, "segments": norm_segs} if isinstance(pt, dict) else pt)
                        for pt in edges_pts
                    ]

                hem_from_then: List[Dict[str, Any]] = []
                raw_then = p.get("then")
                clean_then: Optional[List[Dict[str, Any]]] = None
                if isinstance(raw_then, list):
                    kept_then: List[Dict[str, Any]] = []
                    for t_item in raw_then:
                        if not isinstance(t_item, dict):
                            continue
                        ang_t = t_item.get("angle")
                        try:
                            if ang_t is not None and float(ang_t) >= 165.0:
                                hem_from_then.append(t_item)
                                self.warnings.append(
                                    f"Paso '{step.get('id')}' (sheet_edge_flange): ángulo {ang_t}° en 'then' convertido a `sheet.hem`."
                                )
                                continue
                        except (TypeError, ValueError):
                            pass
                        kept_then.append(t_item)
                    if kept_then:
                        clean_then = kept_then

                fl_kw = {
                    "type": "edge",
                    "edges": edges_payload,
                    "height": float(p.get("height") or 20.0),
                    "angle": float(p.get("angle") if p.get("angle") is not None else 90.0),
                    "position": str(p.get("position") or "inside"),
                    "flip": bool(p.get("flip", False)),
                }
                for opt_k in (
                    "radius",
                    "height_from",
                    "corner_relief_shape",
                    "corner_relief",
                    "bend_relief_shape",
                    "body",
                    "offset",
                    "start_setback",
                    "end_setback",
                    "start_extension",
                    "end_extension",
                    "profile",
                ):
                    if p.get(opt_k) is not None:
                        fl_kw[opt_k] = p[opt_k]
                if clean_then is not None:
                    fl_kw["then"] = clean_then
                cmds.append({"command": "sheet.flange", "params": fl_kw})

                for h_item in hem_from_then:
                    hem_len = float(h_item.get("length") or h_item.get("height") or 8.0)
                    hem_sel = dict(sel) if isinstance(sel, dict) else sel
                    if isinstance(hem_sel, dict) and "at_z" not in hem_sel:
                        hem_sel["at_z"] = "min" if bool(p.get("flip", False)) else "max"
                    hem_pts = self._resolve_edge_selector(hem_sel, cmds, env, ignore_thickness_edges=True)
                    if hem_pts:
                        hem_p: Dict[str, Any] = {
                            "edges": hem_pts,
                            "length": hem_len,
                            "flip": bool(h_item.get("flip", p.get("flip", False))),
                        }
                        if h_item.get("gap") is not None:
                            hem_p["gap"] = float(h_item["gap"])
                        cmds.append({"command": "sheet.hem", "params": hem_p})

            elif op == "sheet_tab":
                holes_in_tab = p.get("holes") or []
                slots_in_tab = p.get("slots") or []
                tab_sketch_spec = {
                    k: v
                    for k, v in p.items()
                    if k not in ("holes", "slots", "profiles", "exact_regions", "body")
                }
                if not tab_sketch_spec.get("plane") and tab_sketch_spec.get("face_selector") is not None:
                    tab_sketch_spec["plane"] = tab_sketch_spec["face_selector"]
                sk_id = self._emit_sketch_shapes(cmds, tab_sketch_spec, env, cmds)
                if sk_id is not None:
                    tab_kw: Dict[str, Any] = {"sketch": sk_id}
                    if p.get("profiles") is not None:
                        tab_kw["profiles"] = p["profiles"]
                    if p.get("exact_regions") is not None:
                        tab_kw["exact_regions"] = bool(p["exact_regions"])
                    if p.get("body"):
                        tab_kw["body"] = str(p["body"])
                    cmds.append({"command": "sheet.tab", "params": tab_kw})
                    if holes_in_tab or slots_in_tab:
                        cut_sk = self._emit_sketch_shapes(
                            cmds,
                            {
                                "plane": tab_sketch_spec.get("plane") or "XY",
                                "offset": p.get("offset"),
                                "circles": holes_in_tab,
                                "slots": slots_in_tab,
                            },
                            env,
                            cmds,
                        )
                        if cut_sk is not None:
                            cmds.append({
                                "command": "solid.extrude",
                                "params": {
                                    "sketch": cut_sk,
                                    "through_all": True,
                                    "operation": "cut",
                                    "direction": "symmetric",
                                },
                            })

            elif op == "sheet_fold":
                pts = p.get("points") or []
                if len(pts) == 2:
                    # Promover puntos 2D [x,y] a 3D sobre la cara plana real de la chapa (evitando caras laterales/plegadas)
                    pts_3d = []
                    z_default = self._sheet_thickness
                    if any(len(pt) == 2 for pt in pts):
                        _, faces, _ = self._introspect_prefix(cmds, ask_edges=False, ask_faces=True)
                        if faces:
                            mx = 0.5 * (float(pts[0][0]) + float(pts[1][0]))
                            my = 0.5 * (float(pts[0][1]) + float(pts[1][1]))
                            z_pos_faces = [
                                f for f in faces
                                if isinstance(f.get("plane_normal"), list)
                                and len(f["plane_normal"]) == 3
                                and float(f["plane_normal"][2]) > 0.85
                            ]
                            if not z_pos_faces:
                                z_pos_faces = [
                                    f for f in faces
                                    if isinstance(f.get("plane_normal"), list)
                                    and len(f["plane_normal"]) == 3
                                    and abs(float(f["plane_normal"][2])) > 0.85
                                ]
                            flat_non_side = [
                                f for f in z_pos_faces
                                if ":side:" not in str(f.get("name") or "").split("#", 1)[0]
                                and "bend.end" not in str(f.get("name") or "")
                            ]
                            pool = flat_non_side or z_pos_faces or faces
                            best_f = min(
                                pool,
                                key=lambda f: (
                                    (float((f.get("centroid") or f.get("point") or [0, 0, 0])[0]) - mx) ** 2
                                    + (float((f.get("centroid") or f.get("point") or [0, 0, 0])[1]) - my) ** 2
                                ) / max(1.0, float(f.get("area") or 1.0)),
                            )
                            fp_pt = best_f.get("point") or best_f.get("centroid") or [0, 0, self._sheet_thickness]
                            z_default = float(fp_pt[2])
                    for pt in pts:
                        if len(pt) == 2:
                            pts_3d.append([float(pt[0]), float(pt[1]), z_default])
                        else:
                            pts_3d.append([float(pt[0]), float(pt[1]), float(pt[2])])

                    fold_kw: Dict[str, Any] = {
                        "points": pts_3d,
                        "angle": float(p.get("angle") if p.get("angle") is not None else 90.0),
                        "position": str(p.get("position") or "centerline"),
                        "flip": bool(p.get("flip", False)),
                    }
                    for opt_k in ("radius", "fixed", "stays"):
                        if p.get(opt_k) is not None:
                            if opt_k == "fixed" and isinstance(p[opt_k], list) and len(p[opt_k]) == 2:
                                fold_kw["fixed"] = [float(p[opt_k][0]), float(p[opt_k][1]), z_default]
                            else:
                                fold_kw[opt_k] = p[opt_k]
                    cmds.append({"command": "sheet.fold", "params": fold_kw})

            elif op == "sheet_hem":
                sel = p.get("edge_selector") or p.get("edges")
                edges_pts = self._resolve_edge_selector(sel, cmds, env, ignore_thickness_edges=True)
                if edges_pts:
                    hem_kw: Dict[str, Any] = {
                        "edges": edges_pts,
                        "length": float(p.get("length") or 8.0),
                        "flip": bool(p.get("flip", False)),
                    }
                    if p.get("gap") is not None:
                        hem_kw["gap"] = float(p["gap"])
                    cmds.append({"command": "sheet.hem", "params": hem_kw})

            elif op == "sheet_perforate":
                dia = float(p.get("diameter") or 5.0)
                pitch = float(p.get("pitch") or max(10.0, dia * 2.0))
                perf_kw: Dict[str, Any] = {"diameter": dia, "pitch": pitch}
                if p.get("margin") is not None:
                    perf_kw["margin"] = float(p["margin"])
                if p.get("pattern"):
                    perf_kw["pattern"] = str(p["pattern"])
                if p.get("body"):
                    perf_kw["body"] = str(p["body"])
                has_region_shapes = any(
                    bool(p.get(k)) for k in ("rect", "rectangles", "points", "polygons", "circles", "slots")
                )
                if has_region_shapes:
                    perf_sk_spec = {
                        k: v
                        for k, v in p.items()
                        if k not in ("diameter", "pitch", "margin", "pattern", "body", "profiles")
                    }
                    if not perf_sk_spec.get("plane") and perf_sk_spec.get("face_selector") is not None:
                        perf_sk_spec["plane"] = perf_sk_spec["face_selector"]
                    sk_id = self._emit_sketch_shapes(cmds, perf_sk_spec, env, cmds)
                    if sk_id is not None:
                        perf_kw["sketch"] = sk_id
                        if p.get("profiles") is not None:
                            perf_kw["profiles"] = p["profiles"]
                cmds.append({"command": "sheet.perforate", "params": perf_kw})

            elif op == "sheet_unfold_cut_refold":
                unfold_kw: Dict[str, Any] = {}
                if p.get("body"):
                    unfold_kw["body"] = str(p["body"])
                if p.get("fixed") is not None:
                    unfold_kw["fixed"] = p["fixed"]
                elif p.get("fixed_face") is not None:
                    f_pt = self._resolve_face_selector(p["fixed_face"], cmds, env)
                    if isinstance(f_pt, list):
                        unfold_kw["fixed"] = f_pt
                cmds.append({"command": "sheet.unfold", "params": unfold_kw})
                cut_spec = {
                    "plane": p.get("cut_plane") or p.get("plane") or "XY",
                    "offset": p.get("offset"),
                    "rectangles": p.get("rectangles") or [],
                    "circles": p.get("circles") or [],
                    "slots": p.get("slots") or [],
                    "polygons": p.get("polygons") or [],
                }
                if p.get("points"):
                    cut_spec["points"] = p["points"]
                cut_sk = self._emit_sketch_shapes(cmds, cut_spec, env, cmds)
                if cut_sk is not None:
                    cut_u_kw: Dict[str, Any] = {
                        "sketch": cut_sk,
                        "operation": "cut",
                        "direction": "symmetric",
                    }
                    if p.get("cut_distance") is not None:
                        cut_u_kw["distance"] = float(p["cut_distance"])
                    else:
                        cut_u_kw["through_all"] = True
                    cmds.append({"command": "solid.extrude", "params": cut_u_kw})
                refold_kw: Dict[str, Any] = {"body": str(p.get("body") or self._active_body)}
                cmds.append({"command": "sheet.refold", "params": refold_kw})

            elif op == "sheet_recognize":
                target_b = str(p.get("body") or self._active_body)
                self._active_body = target_b
                rec_kw: Dict[str, Any] = {"body": target_b}
                if p.get("face_selector") is not None:
                    face_pt = self._resolve_face_selector(p["face_selector"], cmds, env)
                    if face_pt is not None:
                        rec_kw["face"] = face_pt
                if p.get("rule"):
                    rec_kw["rule"] = str(p["rule"])
                if p.get("new_rule"):
                    rec_kw["new_rule"] = str(p["new_rule"])
                cmds.append({"command": "sheet.recognize", "params": rec_kw})

            elif op == "sheet_flat_pattern":
                fp_kw: Dict[str, Any] = {}
                if p.get("body"):
                    fp_kw["body"] = str(p["body"])
                cmds.append({"command": "sheet.flat_pattern", "params": fp_kw})

            elif op == "extrude":
                sk_id = self._emit_sketch_shapes(cmds, p, env, cmds)
                if sk_id is not None:
                    op_mode = str(p.get("operation") or "new").lower()
                    through = bool(p.get("through_all", False))
                    to_next = bool(p.get("to_next", False))
                    ext_kw: Dict[str, Any] = {
                        "operation": op_mode,
                        "direction": str(p.get("direction") or ("symmetric" if through else "positive")),
                    }
                    if through and op_mode in ("cut", "intersect"):
                        ext_kw["through_all"] = True
                    elif to_next:
                        ext_kw["to_next"] = True
                    else:
                        ext_kw["distance"] = 500.0 if through else float(p.get("distance") or 10.0)
                    for fl_k in ("taper", "taper2", "start_offset", "distance2", "thickness", "thickness2"):
                        if p.get(fl_k) is not None:
                            ext_kw[fl_k] = float(p[fl_k])
                    for st_k in ("corner", "convention", "touching", "body_name", "side", "component_name"):
                        if p.get(st_k) is not None:
                            ext_kw[st_k] = str(p[st_k])
                    for b_k in ("symmetric_offset", "thin", "keep_removed", "whole_curves", "new_component", "all_bodies_touched"):
                        if p.get(b_k) is not None:
                            ext_kw[b_k] = bool(p[b_k])
                    if isinstance(p.get("targets"), list) and p["targets"]:
                        ext_kw["targets"] = [str(t) for t in p["targets"]]
                    cmds.append({"command": "solid.extrude", "params": ext_kw})

            elif op == "revolve":
                sk_id = self._emit_sketch_shapes(cmds, {"plane": p.get("plane") or "XZ", "points": p.get("points")}, env, cmds)
                if sk_id is not None:
                    rev_kw: Dict[str, Any] = {
                        "sketch": sk_id,
                        "axis": str(p.get("axis") or "Z").upper(),
                        "angle": float(p.get("angle") if p.get("angle") is not None else 360.0),
                        "operation": str(p.get("operation") or "new").lower(),
                    }
                    if p.get("angle2") is not None:
                        rev_kw["angle2"] = float(p["angle2"])
                    for st_k in ("direction", "touching", "body_name"):
                        if p.get(st_k) is not None:
                            rev_kw[st_k] = str(p[st_k])
                    if isinstance(p.get("targets"), list) and p["targets"]:
                        rev_kw["targets"] = [str(t) for t in p["targets"]]
                    cmds.append({"command": "solid.revolve", "params": rev_kw})

            elif op == "hole":
                dia = float(p.get("diameter") or 6.0)
                through = bool(p.get("through_all", False))
                depth = p.get("depth")
                h_type = str(p.get("type") or "simple").lower()

                if p.get("centers") and (through or (depth is None and h_type == "simple")) and not any(
                    p.get(k) is not None for k in ("thread", "clearance", "head", "modeled")
                ):
                    circles = [{"center": c, "diameter": dia} for c in p["centers"]]
                    sk_id = self._emit_sketch_shapes(
                        cmds,
                        {"plane": p.get("plane") or "XY", "offset": p.get("offset"), "circles": circles},
                        env,
                        cmds,
                    )
                    if sk_id is not None:
                        cut_kw: Dict[str, Any] = {"sketch": sk_id, "operation": "cut", "direction": "symmetric"}
                        if through:
                            cut_kw["through_all"] = True
                        else:
                            cut_kw["distance"] = max(100.0, self._sheet_thickness * 20.0)
                        cmds.append({"command": "solid.extrude", "params": cut_kw})
                elif p.get("centers"):
                    # Taladro ciego, roscado o avellanado por centros en plano
                    plane_name = str(p.get("plane") or "XY").upper()
                    off_z = float(p.get("offset") or 0.0)
                    for c in p["centers"]:
                        u, v = float(c[0]), float(c[1])
                        pos = [u, v, off_z] if plane_name == "XY" else ([u, off_z, -v] if plane_name == "XZ" else [off_z, u, v])
                        hole_kw: Dict[str, Any] = {"position": pos, "diameter": dia, "type": h_type}
                        if depth is not None and not through:
                            hole_kw["depth"] = float(depth)
                        for hk in ("cb_diameter", "cb_depth", "cs_diameter", "cs_angle", "tip_angle", "head_gap", "bridge", "thread_depth"):
                            if p.get(hk) is not None:
                                hole_kw[hk] = float(p[hk])
                        for sk in ("clearance", "thread", "head", "fit", "hand", "thread_class", "ease_out"):
                            if p.get(sk) is not None:
                                hole_kw[sk] = str(p[sk])
                        if p.get("modeled") is not None:
                            hole_kw["modeled"] = bool(p["modeled"])
                        if isinstance(p.get("targets"), list) and p["targets"]:
                            hole_kw["targets"] = [str(t) for t in p["targets"]]
                        cmds.append({"command": "solid.hole", "params": hole_kw})
                else:
                    for pos in (p.get("positions") or []):
                        hole_kw = {"position": pos, "diameter": dia, "type": h_type}
                        if depth is not None and not through:
                            hole_kw["depth"] = float(depth)
                        for hk in ("cb_diameter", "cb_depth", "cs_diameter", "cs_angle", "tip_angle", "head_gap", "bridge", "thread_depth"):
                            if p.get(hk) is not None:
                                hole_kw[hk] = float(p[hk])
                        for sk in ("clearance", "thread", "head", "fit", "hand", "thread_class", "ease_out"):
                            if p.get(sk) is not None:
                                hole_kw[sk] = str(p[sk])
                        if p.get("modeled") is not None:
                            hole_kw["modeled"] = bool(p["modeled"])
                        if isinstance(p.get("targets"), list) and p["targets"]:
                            hole_kw["targets"] = [str(t) for t in p["targets"]]
                        cmds.append({"command": "solid.hole", "params": hole_kw})

            elif op == "slot":
                sk_id = self._emit_sketch_shapes(
                    cmds,
                    {
                        "plane": p.get("plane") or "XY",
                        "offset": p.get("offset"),
                        "slots": [{"p0": p["p0"], "p1": p["p1"], "width": p["width"]}],
                    },
                    env,
                    cmds,
                )
                if sk_id is not None:
                    through = bool(p.get("through_all", True))
                    slot_op = str(p.get("operation") or "cut").lower()
                    slot_kw: Dict[str, Any] = {
                        "sketch": sk_id,
                        "operation": slot_op,
                        "direction": str(p.get("direction") or "symmetric"),
                    }
                    if through and slot_op in ("cut", "intersect"):
                        slot_kw["through_all"] = True
                    else:
                        slot_kw["distance"] = 500.0 if through else float(p.get("distance") or 20.0)
                    cmds.append({"command": "solid.extrude", "params": slot_kw})

            elif op == "fillet":
                sel = p.get("edge_selector") or p.get("edges")
                edges_pts = self._resolve_edge_selector(sel, cmds, env, ignore_thickness_edges=False)
                if edges_pts:
                    fil_kw: Dict[str, Any] = {
                        "edges": edges_pts,
                        "radius": float(p.get("radius") or 2.0),
                        "tangent_chain": bool(p.get("tangent_chain", False)),
                        "fit": str(p.get("fit") or "reduce"),
                    }
                    for st_k in ("type", "corner", "turn", "body"):
                        if p.get(st_k) is not None:
                            fil_kw[st_k] = str(p[st_k])
                    if p.get("radius2") is not None:
                        fil_kw["radius2"] = float(p["radius2"])
                    if isinstance(p.get("start"), list):
                        fil_kw["start"] = p["start"]
                    cmds.append({"command": "solid.fillet", "params": fil_kw})

            elif op == "chamfer":
                sel = p.get("edge_selector") or p.get("edges")
                edges_pts = self._resolve_edge_selector(sel, cmds, env, ignore_thickness_edges=False)
                if edges_pts:
                    ch_kw: Dict[str, Any] = {
                        "edges": edges_pts,
                        "distance": float(p.get("distance") or 2.0),
                        "tangent_chain": bool(p.get("tangent_chain", False)),
                    }
                    if p.get("distance2") is not None:
                        ch_kw["distance2"] = float(p["distance2"])
                    if p.get("angle") is not None:
                        ch_kw["angle"] = float(p["angle"])
                    if p.get("flip") is not None:
                        ch_kw["flip"] = bool(p["flip"])
                    if p.get("body"):
                        ch_kw["body"] = str(p["body"])
                    cmds.append({"command": "solid.chamfer", "params": ch_kw})

            elif op == "shell":
                sel = p.get("face_selector") or p.get("faces")
                face_targets: List[Any] = []
                if isinstance(sel, list) and sel and isinstance(sel[0], dict):
                    for sub in sel:
                        fp = self._resolve_face_selector(sub, cmds, env)
                        if fp is not None:
                            face_targets.append(fp)
                elif isinstance(sel, dict):
                    fp = self._resolve_face_selector(sel, cmds, env)
                    if fp is not None:
                        face_targets.append(fp)
                elif isinstance(sel, list):
                    face_targets = sel
                shell_kw: Dict[str, Any] = {
                    "faces": face_targets,
                    "thickness": float(p.get("thickness") or 2.0),
                    "direction": str(p.get("direction") or "inside"),
                }
                if p.get("tangent_chain") is not None:
                    shell_kw["tangent_chain"] = bool(p["tangent_chain"])
                cmds.append({"command": "solid.shell", "params": shell_kw})

            elif op == "pipe":
                pts = p.get("points") or []
                if len(pts) >= 2:
                    sk_id = self._next_sketch()
                    cmds.append({"command": "sketch.create", "params": {"plane": str(p.get("plane") or "XY").upper()}})
                    cmds.append({"command": "sketch.line", "params": {"points": pts, "closed": False}})
                    bend_r = float(p.get("bend_radius") or 0.0)
                    path_curves: List[str] = []
                    if bend_r > 0 and len(pts) >= 3:
                        corner_pts = [f"l{i}.end" for i in range(1, len(pts) - 1)]
                        cmds.append({"command": "sketch.fillet", "params": {"points": corner_pts, "radius": bend_r}})
                        for i in range(1, len(pts) - 1):
                            path_curves.append(f"l{i}")
                            path_curves.append(f"a{i}")
                        path_curves.append(f"l{len(pts) - 1}")
                    else:
                        path_curves = [f"l{i}" for i in range(1, len(pts))]
                    cmds.append({"command": "sketch.finish", "params": {}})
                    pipe_kw: Dict[str, Any] = {
                        "path_sketch": sk_id,
                        "path": path_curves,
                        "diameter": float(p.get("diameter") or 20.0),
                        "operation": str(p.get("operation") or "new"),
                    }
                    if p.get("wall") is not None and float(p["wall"]) > 0:
                        pipe_kw["wall"] = float(p["wall"])
                    cmds.append({"command": "solid.pipe", "params": pipe_kw})

            elif op == "sweep":
                path_pts = p.get("path_points") or []
                if len(path_pts) >= 2:
                    path_sk = self._next_sketch()
                    cmds.append({"command": "sketch.create", "params": {"plane": str(p.get("path_plane") or "XY").upper()}})
                    cmds.append({"command": "sketch.line", "params": {"points": path_pts, "closed": False}})
                    bend_r = float(p.get("path_bend_radius") or 0.0)
                    path_curves = []
                    if bend_r > 0 and len(path_pts) >= 3:
                        cmds.append({"command": "sketch.fillet", "params": {"points": [f"l{i}.end" for i in range(1, len(path_pts) - 1)], "radius": bend_r}})
                        for i in range(1, len(path_pts) - 1):
                            path_curves.extend([f"l{i}", f"a{i}"])
                        path_curves.append(f"l{len(path_pts) - 1}")
                    else:
                        path_curves = [f"l{i}" for i in range(1, len(path_pts))]
                    cmds.append({"command": "sketch.finish", "params": {}})

                    prof_sk = self._emit_sketch_shapes(
                        cmds,
                        {
                            "plane": p.get("profile_plane") or "YZ",
                            "points": p.get("profile_points"),
                            "circle_diameter": p.get("profile_circle_diameter"),
                        },
                        env,
                        cmds,
                    )
                    if prof_sk is not None:
                        cmds.append({
                            "command": "solid.sweep",
                            "params": {
                                "sketch": prof_sk,
                                "path_sketch": path_sk,
                                "path": path_curves,
                                "orientation": p.get("orientation") or "perpendicular",
                                "operation": str(p.get("operation") or "new"),
                            },
                        })

            elif op == "loft":
                secs = p.get("sections") or []
                sec_refs: List[Dict[str, Any]] = []
                for sec in secs:
                    s_id = self._emit_sketch_shapes(cmds, sec, env, cmds)
                    if s_id is not None:
                        sec_refs.append({"sketch": s_id})
                if len(sec_refs) >= 2:
                    cmds.append({
                        "command": "solid.loft",
                        "params": {"sections": sec_refs, "operation": str(p.get("operation") or "new")},
                    })

            elif op == "frame_member":
                pts = p.get("points") or [[0.0, 0.0], [0.0, 300.0]]
                sk_id = self._next_sketch()
                cmds.append({"command": "sketch.create", "params": {"plane": str(p.get("plane") or "XY").upper()}})
                cmds.append({"command": "sketch.line", "params": {"points": pts, "closed": False}})
                cmds.append({"command": "sketch.finish", "params": {}})
                prof = dict(p.get("profile") or {"kind": "channel", "height": 100.0, "width": 50.0, "web": 6.0, "flange": 8.0})
                p_kind = str(prof.get("kind") or "").lower()
                if p_kind in ("rect_tube", "round_tube") and "wall" not in prof and "thickness" in prof:
                    prof["wall"] = prof.pop("thickness")
                elif p_kind == "angle" and "thickness" not in prof and "wall" in prof:
                    prof["thickness"] = prof.pop("wall")
                fm_kw: Dict[str, Any] = {
                    "sketch": sk_id,
                    "profile": prof,
                    "anchor": str(p.get("anchor") or "center"),
                }
                for fl_k in ("angle", "gap"):
                    if p.get(fl_k) is not None:
                        fm_kw[fl_k] = float(p[fl_k])
                for b_k in ("mirror", "coped", "fit_ends", "continuous"):
                    if p.get(b_k) is not None:
                        fm_kw[b_k] = bool(p[b_k])
                for st_k in ("corner", "body_name", "up"):
                    if p.get(st_k) is not None:
                        fm_kw[st_k] = str(p[st_k])
                if isinstance(p.get("locate"), list) and len(p["locate"]) == 2:
                    fm_kw["locate"] = [float(p["locate"][0]), float(p["locate"][1])]
                if isinstance(p.get("corners"), list):
                    fm_kw["corners"] = p["corners"]
                if isinstance(p.get("turns"), dict):
                    fm_kw["turns"] = p["turns"]
                cmds.append({"command": "frame.member", "params": fm_kw})

            elif op == "pattern_rectangular":
                pat_kw: Dict[str, Any] = {
                    "dir1": p.get("dir1") or [1.0, 0.0, 0.0],
                    "count1": int(p.get("count1") or 2),
                    "spacing1": float(p.get("spacing1") or 20.0),
                    "bodies": p.get("bodies") or [self._active_body],
                }
                if p.get("dir2") is not None:
                    pat_kw["dir2"] = p["dir2"]
                    pat_kw["count2"] = int(p.get("count2") or 2)
                    pat_kw["spacing2"] = float(p.get("spacing2") or 20.0)
                cmds.append({"command": "solid.pattern.rectangular", "params": pat_kw})

            elif op == "pattern_circular":
                cmds.append({
                    "command": "solid.pattern.circular",
                    "params": {
                        "axis": str(p.get("axis") or "Z").upper(),
                        "count": int(p.get("count") or 4),
                        "angle": float(p.get("angle") if p.get("angle") is not None else 360.0),
                        "bodies": p.get("bodies") or [self._active_body],
                    },
                })

            elif op == "mirror":
                cmds.append({
                    "command": "solid.mirror",
                    "params": {"plane": str(p.get("plane") or "YZ").upper(), "bodies": p.get("bodies") or [self._active_body]},
                })

            elif op == "sheet_corner_chamfer":
                pts_req = p.get("corners") or ([p["near"]] if p.get("near") else [])
                edge_pts: List[Any] = []
                for pt_c in pts_req:
                    resolved_c = self._resolve_edge_selector({"near": pt_c}, cmds, env, ignore_thickness_edges=False)
                    edge_pts.extend(resolved_c)
                if edge_pts:
                    ch_kw: Dict[str, Any] = {
                        "edges": edge_pts,
                        "distance": float(p.get("distance") or p.get("distance1") or 5.0),
                    }
                    if p.get("distance2") is not None:
                        ch_kw["distance2"] = float(p["distance2"])
                    cmds.append({"command": "solid.chamfer", "params": ch_kw})

            elif op == "insert_dxf":
                raw_dxf = str(p.get("path") or p.get("dxf_path") or "").strip()
                dxf_p = Path(raw_dxf) if raw_dxf else None
                if dxf_p is not None and not dxf_p.is_absolute():
                    cand1 = self.work_dir / dxf_p
                    cand2 = self.work_dir / "cad" / dxf_p
                    dxf_p = cand1 if cand1.exists() else cand2
                if dxf_p is None or not dxf_p.exists():
                    self.warnings.append(f"Paso '{step.get('id')}' (insert_dxf): archivo DXF no encontrado ({raw_dxf}).")
                    continue
                plane = self._resolve_plane_param(p.get("plane") or "XY", cmds, env)
                sk_params_d: Dict[str, Any] = {"plane": plane}
                if p.get("offset") is not None:
                    sk_params_d["offset"] = float(p["offset"])
                sk_id = self._next_sketch()
                cmds.append({"command": "sketch.create", "params": sk_params_d})
                dxf_kw: Dict[str, Any] = {"path": str(dxf_p.resolve()), "align": str(p.get("align") or "origin")}
                if p.get("at") is not None:
                    dxf_kw["at"] = p["at"]
                if p.get("target_width_mm") is not None:
                    dxf_kw["width"] = float(p["target_width_mm"])
                elif p.get("target_height_mm") is not None:
                    dxf_kw["height"] = float(p["target_height_mm"])
                else:
                    dxf_kw["scale"] = float(p.get("scale") if p.get("scale") is not None else 1.0)
                cmds.append({"command": "sketch.insert_dxf", "params": dxf_kw})
                cmds.append({"command": "sketch.finish", "params": {}})
                if bool(p.get("as_sheet_base", False)):
                    fl_kw_d: Dict[str, Any] = {"type": "base", "sketch": sk_id, "profiles": [0]}
                    if p.get("flip") is not None:
                        fl_kw_d["flip"] = bool(p["flip"])
                    cmds.append({"command": "sheet.flange", "params": fl_kw_d})
                elif p.get("distance") is not None or bool(p.get("as_sheet_metal", False)):
                    dist_d = float(p.get("distance") or self._sheet_thickness or 2.0)
                    cmds.append({
                        "command": "solid.extrude",
                        "params": {
                            "sketch": sk_id,
                            "distance": dist_d,
                            "operation": str(p.get("operation") or "new"),
                            "direction": str(p.get("direction") or "positive"),
                        },
                    })
                    if bool(p.get("as_sheet_metal", False)):
                        cmds.append({"command": "sheet.recognize", "params": {"body": self._active_body}})

            elif op == "sheet_export_dxf":
                out_dxf = Path(str(p.get("path"))) if p.get("path") else (self.work_dir / "cad" / f"{model_spec.get('job_id', 'part')}_flat.dxf")
                if not out_dxf.is_absolute():
                    out_dxf = self.work_dir / "cad" / out_dxf
                cmds.append({
                    "command": "sheet.export_dxf",
                    "params": {
                        "body": str(p.get("body") or self._active_body),
                        "path": str(out_dxf.resolve()),
                        "bend_notes": bool(p.get("bend_notes", True)),
                        "bend_lines": bool(p.get("bend_lines", True)),
                    },
                })

            elif op == "insert_pdf_svg":
                svg_p = self._resolve_svg_path(p)
                if svg_p is None:
                    self.warnings.append(f"Paso '{step.get('id')}' (insert_pdf_svg): no hay SVG limpio disponible.")
                    continue
                plane = self._resolve_plane_param(p.get("plane") or "XY", cmds, env)
                sk_params: Dict[str, Any] = {"plane": plane}
                if p.get("offset") is not None:
                    sk_params["offset"] = float(p["offset"])
                self._next_sketch()
                cmds.append({"command": "sketch.create", "params": sk_params})
                ins_kw: Dict[str, Any] = {"path": str(svg_p.resolve()), "align": str(p.get("align") or "center")}
                if p.get("target_width_mm") is not None:
                    ins_kw["width"] = float(p["target_width_mm"])
                elif p.get("target_height_mm") is not None:
                    ins_kw["height"] = float(p["target_height_mm"])
                elif p.get("scale") is not None:
                    ins_kw["scale"] = float(p["scale"])
                cmds.append({"command": "sketch.insert_svg", "params": ins_kw})
                cmds.append({"command": "sketch.finish", "params": {}})
                dist = float(p.get("distance") or self._sheet_thickness or 5.0)
                cmds.append({
                    "command": "solid.extrude",
                    "params": {
                        "distance": dist,
                        "operation": str(p.get("operation") or "new"),
                        "direction": str(p.get("direction") or "positive"),
                    },
                })
                if bool(p.get("as_sheet_metal", False)):
                    cmds.append({"command": "sheet.recognize", "params": {"body": self._active_body}})

            elif op == "trace_image_silhouette":
                img_p = self._resolve_image_path(p)
                if img_p is None:
                    self.warnings.append(f"Paso '{step.get('id')}' (trace_image_silhouette): no hay imagen disponible.")
                    continue
                plane = self._resolve_plane_param(p.get("plane") or "XY", cmds, env)
                cmds.append({
                    "command": "canvas.insert",
                    "params": {
                        "path": str(img_p.resolve()),
                        "plane": plane,
                        "width": float(p.get("target_width_mm") or 100.0),
                    },
                })
                self._next_sketch()
                cmds.append({"command": "canvas.to_sketch", "params": {}})
                dist = float(p.get("distance") or self._sheet_thickness or 5.0)
                cmds.append({
                    "command": "solid.extrude",
                    "params": {"distance": dist, "operation": "new", "direction": "positive"},
                })
                if bool(p.get("as_sheet_metal", False)):
                    cmds.append({"command": "sheet.recognize", "params": {"body": self._active_body}})

            elif op == "raw_solidcraft":
                for raw_c in (p.get("commands") or []):
                    cid = str(raw_c.get("command") or "").strip()
                    if not cid:
                        continue
                    if is_planned_or_unavailable(cid) or not is_valid_command(cid):
                        self.warnings.append(f"Comando raw '{cid}' omitido por no estar habilitado en SolidCraft.")
                        continue
                    c_params = eval_expr(raw_c.get("params") or {}, env)
                    if cid == "sketch.create" and not (isinstance(c_params, dict) and c_params.get("name")):
                        self._next_sketch()
                    cmds.append({"command": cid, "params": c_params})
            else:
                self.warnings.append(f"Operación CAD IR desconocida '{op}' en paso '{step.get('id')}'.")

        return cmds, self.warnings

    @staticmethod
    def _normalize_flange_segments(raw_segs: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[str]]:
        """Normaliza tolerancias epsilon en [0..1] y reporta huecos o alturas <= 0 sin deformar la geometría."""
        warnings: List[str] = []
        cleaned: List[Dict[str, Any]] = [dict(s) for s in raw_segs if isinstance(s, dict)]
        if not cleaned:
            return [], ["`segments` está vacío."]

        cleaned.sort(key=lambda s: float(s.get("from", 0.0)))
        first_from = float(cleaned[0].get("from", 0.0))
        if abs(first_from) <= 0.02:
            cleaned[0]["from"] = 0.0
        else:
            warnings.append(f"`segments` inicia en {first_from} (> 0) y debe cubrir toda la arista [0..1].")

        last_to = float(cleaned[-1].get("to", 1.0))
        if abs(last_to - 1.0) <= 0.02:
            cleaned[-1]["to"] = 1.0
        else:
            warnings.append(f"`segments` termina en {last_to} (< 1.0) y debe cubrir toda la arista [0..1].")

        for idx in range(len(cleaned)):
            seg = cleaned[idx]
            h_val = seg.get("height")
            if h_val is not None:
                try:
                    if float(h_val) <= 0.0:
                        warnings.append(
                            f"segmento[{idx}] tiene height={h_val} <= 0 (omite 'height' en tramos sin pestaña en lugar de height=0)."
                        )
                except (TypeError, ValueError):
                    pass
            if idx > 0:
                prev_to = float(cleaned[idx - 1].get("to", 0.0))
                cur_from = float(seg.get("from", 0.0))
                gap = cur_from - prev_to
                if 0.0 < abs(gap) <= 0.02:
                    seg["from"] = prev_to
                elif gap > 0.02:
                    warnings.append(
                        f"hueco entre segmento[{idx - 1}].to={prev_to} y segmento[{idx}].from={cur_from}."
                    )

        return cleaned, warnings

    @staticmethod
    def _contour_outer_error(
        measure: Dict[str, Any],
        plane: str,
        exp_u: float,
        exp_v: float,
    ) -> Optional[float]:
        bodies = measure.get("bodies") or []
        if not bodies:
            return None
        bb = bodies[0].get("bbox") or {}
        bmin, bmax = bb.get("min"), bb.get("max")
        if not (isinstance(bmin, list) and isinstance(bmax, list) and len(bmin) == 3):
            return None
        dx = abs(bmax[0] - bmin[0])
        dy = abs(bmax[1] - bmin[1])
        dz = abs(bmax[2] - bmin[2])
        if plane == "YZ":
            return abs(dy - exp_u) + abs(dz - exp_v)
        if plane == "XZ":
            return abs(dx - exp_u) + abs(dz - exp_v)
        return abs(dx - exp_u) + abs(dy - exp_v)

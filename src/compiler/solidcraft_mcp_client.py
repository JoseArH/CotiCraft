"""Cliente JSON-RPC stdio persistente para `solidcraft-cli mcp --headless`."""
from __future__ import annotations

import json
import logging
import os
import queue
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

from ..config import hidden_subprocess_kwargs
from .solidcraft_catalog import SOLIDCRAFT_CLI_PATH

logger = logging.getLogger("gravity.solidcraft_mcp")


class SolidCraftMcpError(RuntimeError):
    """Error devuelto por la sesión MCP de SolidCraft o timeout de transporte."""


class SolidCraftCancelledError(SolidCraftMcpError):
    """Error lanzado cuando se solicita cancelación cooperativa durante una operación SolidCraft."""


class SolidCraftMcpClient:
    """
    Sesión persistente JSON-RPC stdio sobre `solidcraft-cli mcp --headless`.
    Mantiene el documento B-Rep en memoria entre llamadas (`batch`, `execute`,
    `save`, `export`, `screenshot`), evitando relanzar subprocesos fríos.
    """

    def __init__(
        self,
        cli_path: Optional[Path] = None,
        allowed_paths: Optional[Iterable[Path | str]] = None,
        rpc_timeout: Optional[float] = None,
        compact: bool = True,
        cancel_check: Optional[Callable[[], bool]] = None,
        param_check: Optional[str] = None,
    ):
        self.cli_path = Path(cli_path) if cli_path else SOLIDCRAFT_CLI_PATH
        self.allowed_paths = [Path(p).resolve() for p in (allowed_paths or []) if p]
        self.rpc_timeout = (
            float(rpc_timeout)
            if rpc_timeout is not None
            else float(os.environ.get("SOLIDCRAFT_MCP_TIMEOUT_S", "120.0"))
        )
        self.compact = compact
        self.cancel_check = cancel_check
        self.param_check = param_check
        self._proc: Optional[subprocess.Popen[str]] = None
        self._line_queue: queue.Queue[Optional[str]] = queue.Queue()
        self._reader_thread: Optional[threading.Thread] = None
        self._req_id = 0

    def __enter__(self) -> "SolidCraftMcpClient":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def is_alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _reader_loop(self, pipe) -> None:
        try:
            while True:
                line = pipe.readline()
                if not line:
                    break
                self._line_queue.put(line)
        except Exception:
            pass
        finally:
            self._line_queue.put(None)

    def start(self) -> Dict[str, Any]:
        if not self.cli_path.exists():
            raise FileNotFoundError(f"solidcraft-cli.exe no encontrado en {self.cli_path}")
        if self.is_alive():
            return {}
        self.close()

        cmd = [str(self.cli_path), "mcp", "--headless", "--allow-any-path"]
        if self.compact:
            cmd.append("--compact")
        if self.param_check in ("off", "warn", "strict"):
            cmd.extend(["--param-check", self.param_check])
        for ap in self.allowed_paths:
            cmd.extend(["--allow-path", str(ap)])

        self._line_queue = queue.Queue()
        self._req_id = 0
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            **hidden_subprocess_kwargs(),
        )
        self._reader_thread = threading.Thread(
            target=self._reader_loop,
            args=(self._proc.stdout,),
            daemon=True,
        )
        self._reader_thread.start()

        init_res = self._rpc(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "gravity-solidcraft-mcp", "version": "1.0"},
            },
        )
        self._notify("notifications/initialized")
        return init_res

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.stdin:
                proc.stdin.close()
        except Exception:
            pass
        try:
            proc.wait(timeout=3)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=2)
            except Exception:
                pass

    def _notify(self, method: str, params: Optional[dict] = None) -> None:
        if not self._proc or not self._proc.stdin:
            raise SolidCraftMcpError("SolidCraft MCP no iniciado")
        msg: Dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        self._proc.stdin.write(json.dumps(msg, ensure_ascii=False) + "\n")
        self._proc.stdin.flush()

    def _rpc(self, method: str, params: dict) -> Dict[str, Any]:
        if not self._proc or not self._proc.stdin:
            raise SolidCraftMcpError("SolidCraft MCP no iniciado")
        self._req_id += 1
        rid = self._req_id
        payload = {"jsonrpc": "2.0", "id": rid, "method": method, "params": params}
        try:
            self._proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            self._proc.stdin.flush()
        except Exception as exc:
            self.close()
            raise SolidCraftMcpError(f"Error escribiendo en SolidCraft MCP: {exc}") from exc

        deadline = time.monotonic() + max(0.2, self.rpc_timeout)
        while True:
            if self.cancel_check is not None and self.cancel_check():
                self.close()
                raise SolidCraftCancelledError("Acción cancelada por el usuario.")
            rem = deadline - time.monotonic()
            if rem <= 0:
                self.close()
                raise SolidCraftMcpError(
                    f"SolidCraft MCP timeout tras {self.rpc_timeout:.1f}s esperando respuesta de '{method}'"
                )
            try:
                raw_line = self._line_queue.get(timeout=min(rem, 0.4))
            except queue.Empty:
                continue

            if raw_line is None:
                err_txt = ""
                try:
                    if self._proc and self._proc.stderr and self._proc.poll() is not None:
                        err_txt = self._proc.stderr.read()[:300]
                except Exception:
                    pass
                self.close()
                raise SolidCraftMcpError(f"SolidCraft MCP cerró stdout inesperadamente ({err_txt})")

            line = raw_line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
            if data.get("id") != rid:
                continue
            if "error" in data and data["error"]:
                raise SolidCraftMcpError(f"SolidCraft RPC error: {data['error']}")
            return data.get("result") or {}

    def call_tool(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        res = self._rpc("tools/call", {"name": name, "arguments": arguments})
        content = res.get("content") or []
        texts: List[str] = []
        has_image = False
        for item in content:
            if not isinstance(item, dict):
                continue
            itype = item.get("type")
            if itype == "text" and item.get("text") is not None:
                texts.append(str(item["text"]))
            elif itype == "image":
                has_image = True

        if res.get("isError"):
            if name == "batch":
                for txt in texts:
                    try:
                        parsed_err = json.loads(txt)
                        if isinstance(parsed_err, dict) and (
                            "failed" in parsed_err or parsed_err.get("ok") is False
                        ):
                            return parsed_err
                    except Exception:
                        continue
            msg = "\n".join(texts).strip() or json.dumps(res, ensure_ascii=False)[:400]
            raise SolidCraftMcpError(msg)

        for txt in texts:
            try:
                parsed = json.loads(txt)
                if isinstance(parsed, dict):
                    return parsed
                return {"data": parsed}
            except Exception:
                continue

        if texts:
            return {"text": "\n".join(texts)}
        if has_image:
            return {"status": "ok", "image_returned": True}
        sc = res.get("structuredContent")
        return sc if isinstance(sc, dict) else {"raw": res}

    def version(self) -> Dict[str, Any]:
        return self.call_tool("version", {})

    def new_design(self) -> Dict[str, Any]:
        return self.call_tool("new_design", {})

    def execute(
        self,
        command: str,
        params: Optional[Dict[str, Any]] = None,
        verbose: bool = False,
    ) -> Dict[str, Any]:
        return self.call_tool(
            "execute",
            {"command": command, "params": params or {}, "verbose": verbose},
        )

    def batch(
        self,
        commands: List[Dict[str, Any]],
        rollback: bool = False,
        verbose: bool = False,
    ) -> Dict[str, Any]:
        return self.call_tool(
            "batch",
            {"commands": commands, "rollback": rollback, "verbose": verbose},
        )

    def screenshot(
        self,
        path: str | Path,
        view: str = "iso",
        width: Optional[int] = None,
        height: Optional[int] = None,
    ) -> Dict[str, Any]:
        args: Dict[str, Any] = {
            "path": str(Path(path).resolve()),
            "view": view,
        }
        if width is not None:
            args["width"] = int(width)
        if height is not None:
            args["height"] = int(height)
        return self.call_tool("screenshot", args)

    def save(self, path: str | Path, overwrite: bool = True) -> Dict[str, Any]:
        return self.call_tool(
            "save",
            {"path": str(Path(path).resolve()), "overwrite": overwrite},
        )

    def export(self, path: str | Path, fmt: str = "step") -> Dict[str, Any]:
        return self.call_tool(
            "export",
            {"path": str(Path(path).resolve()), "format": fmt},
        )

    def undo(self) -> Dict[str, Any]:
        """Deshace el último paso en la sesión MCP de SolidCraft."""
        return self.call_tool("undo", {})

    def measure(self, body: str = "") -> Dict[str, Any]:
        """Consulta métricas B-Rep del diseño activo en SolidCraft."""
        args: Dict[str, Any] = {}
        if body:
            args["bodies"] = [body]
        return self.execute("inspect.measure", args)

    def body_topology(self, body: str = "Body1") -> Dict[str, Any]:
        """Consulta caras, aristas y vértices topológicos vía tool nativa MCP."""
        return self.call_tool("body_topology", {"body": body})

    def inspect_design(self) -> Dict[str, Any]:
        """Inspecciona el estado general del diseño activo."""
        return self.call_tool("inspect_design", {})

    def compare_picture(
        self,
        reference: str | Path,
        view: str = "front",
        fit: str = "width",
        part_fills_crop: bool = False,
        overlay: Optional[str | Path] = None,
    ) -> Dict[str, Any]:
        """Compara la silueta del modelo contra una imagen de referencia."""
        args: Dict[str, Any] = {
            "reference": str(Path(reference).resolve()),
            "view": view,
            "fit": fit,
            "part_fills_crop": part_fills_crop,
        }
        if overlay:
            args["overlay"] = str(Path(overlay).resolve())
        return self.call_tool("compare_picture", args)

    def export_flat_dxf(self, path: str | Path, bend_notes: bool = True, body: str = "") -> Dict[str, Any]:
        """Exporta el desarrollo plano DXF nativo de chapa metálica."""
        params: Dict[str, Any] = {"path": str(Path(path).resolve()), "bend_notes": bool(bend_notes)}
        if body:
            params["body"] = body
        return self.execute("sheet.export_dxf", params)

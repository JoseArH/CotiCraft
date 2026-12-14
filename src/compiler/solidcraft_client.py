"""
Cliente TCP para SolidCraft control socket (127.0.0.1:27878).
Protocolo: JSON-Lines (una línea JSON por mensaje, terminada en \n), con socket persistente opcional.
"""
import json
import logging
import os
import socket
import threading
from pathlib import Path
from typing import Any, Optional

from ..config import settings

logger = logging.getLogger(__name__)

SOLIDCRAFT_HOST = "127.0.0.1"
SOLIDCRAFT_PORT = 27878
TOKEN_PATH = Path(os.environ.get("LOCALAPPDATA", "")) / "SolidCraft" / "control" / "27878.token"


def _read_token() -> Optional[str]:
    """Lee el token de autenticación del archivo generado por SolidCraft."""
    try:
        if TOKEN_PATH.exists():
            return TOKEN_PATH.read_text(encoding="utf-8").strip()
    except Exception:
        pass
    try:
        resolved = settings.resolve_token()
        if resolved:
            return resolved
    except Exception:
        pass
    return None


class SolidCraftClient:
    """
    Cliente para el socket de control de SolidCraft con soporte de conexión TCP persistente
    y framing estricto por salto de línea (`\\n`).
    """

    def __init__(
        self,
        host: Optional[str] = None,
        port: Optional[int] = None,
        timeout: Optional[float] = None,
        persistent: bool = True,
    ):
        self.host = host if host is not None else (settings.cadcraft_host or SOLIDCRAFT_HOST)
        self.port = int(port) if port is not None else int(settings.cadcraft_port or SOLIDCRAFT_PORT)
        self.timeout = float(timeout) if timeout is not None else float(settings.cadcraft_timeout_s or 30.0)
        self.persistent = persistent
        self._id_counter = 1
        self._token: Optional[str] = None
        self._lock = threading.Lock()
        self._sock: Optional[socket.socket] = None
        self._rx_buf = bytearray()

    def __enter__(self) -> "SolidCraftClient":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def close(self) -> None:
        """Cierra el socket TCP persistente si está abierto."""
        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass
            finally:
                self._sock = None
        self._rx_buf.clear()

    def _connect(self) -> socket.socket:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(self.timeout)
        s.connect((self.host, self.port))
        return s

    def _ensure_connected(self) -> socket.socket:
        if self._sock is None:
            self._sock = self._connect()
            self._rx_buf.clear()
        return self._sock

    def _recv_line(self, sock: socket.socket) -> str:
        """Lee exactamente una línea JSON terminada en `\\n`, preservando bytes extra en `_rx_buf`."""
        while True:
            nl_idx = self._rx_buf.find(b"\n")
            if nl_idx >= 0:
                line_bytes = bytes(self._rx_buf[:nl_idx])
                del self._rx_buf[: nl_idx + 1]
                return line_bytes.decode("utf-8").strip()
            chunk = sock.recv(65536)
            if not chunk:
                if self._rx_buf:
                    rem = bytes(self._rx_buf).decode("utf-8").strip()
                    self._rx_buf.clear()
                    if rem:
                        return rem
                raise EOFError("SolidCraft cerró el socket de control inesperadamente.")
            self._rx_buf.extend(chunk)

    def _get_token(self) -> str:
        self._token = _read_token() or self._token
        if not self._token:
            raise RuntimeError(
                "SolidCraft no está corriendo o el token no existe. "
                f"Esperado en: {TOKEN_PATH}"
            )
        return self._token

    def _next_id(self) -> int:
        self._id_counter += 1
        return self._id_counter

    def is_available(self) -> bool:
        """Comprueba si SolidCraft está escuchando en el puerto y el token es accesible."""
        if not _read_token():
            return False
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(0.5)
        try:
            result = s.connect_ex((self.host, self.port))
            return result == 0
        except Exception:
            return False
        finally:
            s.close()

    def call(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        """Envía un mensaje JSON-Lines y retorna la respuesta (reutilizando socket si `persistent=True`)."""
        with self._lock:
            token = self._get_token()
            msg_id = self._next_id()
            payload = {
                "id": msg_id,
                "method": method,
                "params": params,
                "token": token,
            }
            raw_bytes = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")

            response: dict[str, Any] = {}
            max_tries = 2 if self.persistent else 1
            for attempt in range(max_tries):
                reused = self._sock is not None
                sock = self._ensure_connected() if self.persistent else self._connect()
                try:
                    sock.sendall(raw_bytes)
                    line = self._recv_line(sock)
                    response = json.loads(line) if line else {}
                    break
                except (
                    BrokenPipeError,
                    ConnectionResetError,
                    ConnectionAbortedError,
                    EOFError,
                    OSError,
                    json.JSONDecodeError,
                ) as exc:
                    if self.persistent:
                        self.close()
                        if reused and attempt == 0:
                            continue
                    else:
                        try:
                            sock.close()
                        except Exception:
                            pass
                        self._rx_buf.clear()
                    raise RuntimeError(f"SolidCraft comunicación fallida: {exc}") from exc
                finally:
                    if not self.persistent:
                        try:
                            sock.close()
                        except Exception:
                            pass
                        self._rx_buf.clear()

            if "error" in response and response["error"]:
                raise RuntimeError(f"SolidCraft error: {response['error']}")
            return response.get("result", response)

    def execute(self, command: str, **params) -> dict[str, Any]:
        """Atajo para engine.execute."""
        return self.call("engine.execute", {"command": command, "params": params})

    def batch(self, commands: list[dict]) -> list[dict]:
        """Atajo para engine.batch (lista de {command, params})."""
        return self.call("engine.batch", {"commands": commands})

    def new_document(self) -> dict:
        return self.execute("file.new")

    def screenshot(self, output_path: str, view: str = "isometric") -> dict:
        """Cambia la vista con view.apply y captura el viewport a PNG mediante ui.screenshot."""
        view_name = {
            "front": "front",
            "top": "top",
            "left": "left",
            "right": "right",
            "isometric": "iso",
        }.get(view, "iso")
        self.execute("view.apply", view=view_name)
        abs_path = str(Path(output_path).resolve())
        try:
            return self.call("ui.screenshot", {"path": abs_path})
        except Exception as exc:
            msg = str(exc).lower()
            if "ui.render" in msg or "no frame" in msg or "window hidden" in msg:
                return self.call("ui.render", {"path": abs_path})
            raise

    def measure(self, body_name: str = "") -> dict:
        """Mide el modelo: bbox, volumen, masa."""
        params = {}
        if body_name:
            params["bodies"] = [body_name]
        return self.execute("inspect.measure", **params)

    def compare_picture(
        self,
        reference: str,
        view: str = "front",
        crop_fraction: Optional[list[float]] = None,
        part_fills_crop: bool = False,
        fit: str = "width",
        overlay: Optional[Any] = None,
    ) -> dict[str, Any]:
        """Compara la silueta proyectada del modelo 3D contra una vista de referencia (inspect.compare_picture).

        Nota SolidCraft 0.46.2: ``overlay`` debe ser una ruta de archivo .png (str/Path) o None; nunca booleano.
        """
        params: dict[str, Any] = {
            "reference": str(Path(reference).resolve()),
            "view": view,
            "part_fills_crop": part_fills_crop,
            "fit": fit,
        }
        if isinstance(overlay, (str, Path)) and str(overlay).strip():
            params["overlay"] = str(Path(overlay).resolve())
        if crop_fraction is not None:
            params["crop_fraction"] = crop_fraction
        return self.execute("inspect.compare_picture", **params)

    def set_parameter(self, name: str, value: float, unit: str = "mm") -> dict:
        return self.execute("parameters.add", name=name, expression=str(value), unit=unit)

    def set_sheet_rules(self, thickness: float, k_factor: float, bend_radius: float,
                        name: str = "ReglaChapa") -> dict:
        return self.execute(
            "sheet.manage_rules",
            name=name,
            thickness=str(thickness),
            k_factor=str(k_factor),
            bend_radius=str(bend_radius),
            corner_relief_shape="tear",
            active=True,
        )

    def export_step(self, path: str, body: str = "", stamp: bool = False) -> dict:
        params: dict[str, Any] = {"path": str(Path(path).resolve())}
        if body:
            params["bodies"] = [body]
        if stamp:
            params["stamp"] = True
        return self.execute("file.export_step", **params)

    def export_stl(self, path: str, body: str = "") -> dict:
        params: dict[str, Any] = {"path": str(Path(path).resolve())}
        if body:
            params["bodies"] = [body]
        return self.execute("file.export_stl", **params)

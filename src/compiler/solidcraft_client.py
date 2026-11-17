"""
Cliente TCP para SolidCraft control socket (127.0.0.1:27878).
Protocolo: JSON-Lines (una línea JSON por mensaje, terminada en \n).
"""
import json
import socket
import os
import logging
from typing import Any, Optional
from pathlib import Path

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
    return None


class SolidCraftClient:
    """
    Cliente para el socket de control de SolidCraft.
    """

    def __init__(self, host: str = SOLIDCRAFT_HOST, port: int = SOLIDCRAFT_PORT,
                 timeout: float = 30.0):
        self.host = host
        self.port = port
        self.timeout = timeout
        self._id_counter = 1
        self._token: Optional[str] = None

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
        """Envía un mensaje JSON-Lines y retorna la respuesta."""
        token = self._get_token()
        msg_id = self._next_id()
        payload = {
            "id": msg_id,
            "method": method,
            "params": params,
            "token": token,
        }
        raw = json.dumps(payload, ensure_ascii=False) + "\n"

        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(self.timeout)
        response = {}
        try:
            s.connect((self.host, self.port))
            s.sendall(raw.encode("utf-8"))
            buf = b""
            while True:
                chunk = s.recv(65536)
                if not chunk:
                    break
                buf += chunk
                try:
                    response = json.loads(buf.decode("utf-8").strip())
                    break
                except json.JSONDecodeError:
                    continue
        finally:
            s.close()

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
        return self.call("ui.screenshot", {"path": abs_path})

    def measure(self, body_name: str = "") -> dict:
        """Mide el modelo: bbox, volumen, masa."""
        params = {}
        if body_name:
            params["bodies"] = [body_name]
        return self.execute("inspect.measure", **params)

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

    def export_step(self, path: str, body: str = "") -> dict:
        params: dict[str, Any] = {"path": str(Path(path).resolve())}
        if body:
            params["bodies"] = [body]
        return self.execute("file.export_step", **params)

    def export_stl(self, path: str, body: str = "") -> dict:
        params: dict[str, Any] = {"path": str(Path(path).resolve())}
        if body:
            params["bodies"] = [body]
        return self.execute("file.export_stl", **params)

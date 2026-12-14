"""Icono nativo en la bandeja del sistema de Windows (System Tray) para controlar el servidor CotiCraft."""
from __future__ import annotations

import ctypes
import json
import logging
import os
import subprocess
import sys
import threading
import time
from ctypes import wintypes
from pathlib import Path
from typing import Any, Callable, Optional

from ..config import hidden_subprocess_kwargs

logger = logging.getLogger("coticraft.tray")
WINDOW_STATE_FILENAME = "window_state.json"

_WM_NULL = 0x0000
_WM_DESTROY = 0x0002
_WM_COMMAND = 0x0111
_WM_USER = 0x0400
_WM_TRAYICON = _WM_USER + 20
_WM_LBUTTONDBLCLK = 0x0203
_WM_RBUTTONUP = 0x0205
_WM_CONTEXTMENU = 0x007B

_NIM_ADD = 0x00000000
_NIM_MODIFY = 0x00000001
_NIM_DELETE = 0x00000002

_NIF_MESSAGE = 0x00000001
_NIF_ICON = 0x00000002
_NIF_TIP = 0x00000004

_IMAGE_ICON = 1
_LR_LOADFROMFILE = 0x00000010
_LR_DEFAULTSIZE = 0x00000040
_IDI_APPLICATION = 32512

_MF_STRING = 0x00000000
_MF_SEPARATOR = 0x00000800

_TPM_RIGHTALIGN = 0x0008
_TPM_BOTTOMALIGN = 0x0020
_TPM_RETURNCMD = 0x0100
_TPM_RIGHTBUTTON = 0x0002

_ID_OPEN = 1001
_ID_RESTART = 1002
_ID_STOP = 1003

_CW_USEDEFAULT = -0x80000000


def should_enable_tray() -> bool:
    """Devuelve True solo en Windows fuera de suites de pruebas y si no está deshabilitado."""
    if sys.platform != "win32":
        return False
    if "pytest" in sys.modules or os.environ.get("PYTEST_CURRENT_TEST"):
        return False
    if os.environ.get("COTICRAFT_DISABLE_TRAY", "").strip().lower() in ("1", "true", "yes"):
        return False
    return True


def _clamp_int(value: Any, low: int, high: int) -> Optional[int]:
    if isinstance(value, bool) or value is None:
        return None
    try:
        num = int(round(float(value)))
    except (TypeError, ValueError):
        return None
    return max(low, min(high, num))


def load_window_state(work_dir: Path) -> dict[str, Any]:
    """Lee el último tamaño/estado de ventana guardado en `work_dir/window_state.json`."""
    state_file = Path(work_dir) / WINDOW_STATE_FILENAME
    if not state_file.is_file():
        return {}
    try:
        raw = json.loads(state_file.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(raw, dict):
        return {}
    out: dict[str, Any] = {}
    if isinstance(raw.get("maximized"), bool):
        out["maximized"] = raw["maximized"]
    w = _clamp_int(raw.get("width"), 480, 7680)
    h = _clamp_int(raw.get("height"), 360, 4320)
    if w is not None and h is not None:
        out["width"] = w
        out["height"] = h
    x = _clamp_int(raw.get("x"), -4000, 10000)
    y = _clamp_int(raw.get("y"), -4000, 10000)
    if x is not None and y is not None:
        out["x"] = x
        out["y"] = y
    return out


def save_window_state(work_dir: Path, payload: dict[str, Any]) -> dict[str, Any]:
    """Valida, normaliza y persiste atómicamente el estado de la ventana principal."""
    work_path = Path(work_dir)
    work_path.mkdir(parents=True, exist_ok=True)
    prev = load_window_state(work_path)
    data = payload if isinstance(payload, dict) else {}

    maximized = bool(data.get("maximized")) if "maximized" in data else bool(prev.get("maximized", False))
    state: dict[str, Any] = {"maximized": maximized}

    raw_w = data.get("width")
    raw_h = data.get("height")
    valid_dims = False
    cand_w: Optional[int] = None
    cand_h: Optional[int] = None
    if not isinstance(raw_w, bool) and not isinstance(raw_h, bool) and raw_w is not None and raw_h is not None:
        try:
            fw = int(round(float(raw_w)))
            fh = int(round(float(raw_h)))
            if fw >= 300 and fh >= 200:
                cand_w = max(480, min(7680, fw))
                cand_h = max(360, min(4320, fh))
                valid_dims = True
        except (TypeError, ValueError):
            pass

    if maximized and isinstance(prev.get("width"), int) and isinstance(prev.get("height"), int):
        state["width"] = prev["width"]
        state["height"] = prev["height"]
        if isinstance(prev.get("x"), int) and isinstance(prev.get("y"), int):
            state["x"] = prev["x"]
            state["y"] = prev["y"]
    elif valid_dims and cand_w is not None and cand_h is not None:
        state["width"] = cand_w
        state["height"] = cand_h
        x = _clamp_int(data.get("x"), -4000, 10000)
        y = _clamp_int(data.get("y"), -4000, 10000)
        if x is not None and y is not None:
            state["x"] = x
            state["y"] = y
    elif isinstance(prev.get("width"), int) and isinstance(prev.get("height"), int):
        state["width"] = prev["width"]
        state["height"] = prev["height"]
        if isinstance(prev.get("x"), int) and isinstance(prev.get("y"), int):
            state["x"] = prev["x"]
            state["y"] = prev["y"]

    target = work_path / WINDOW_STATE_FILENAME
    tmp = work_path / f".{WINDOW_STATE_FILENAME}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, target)
    return state


def build_browser_window_args(
    url: str,
    profile_dir: Path,
    work_dir: Path,
    quote_paths: bool = False,
) -> list[str]:
    """Construye los argumentos de lanzamiento para Edge/Chrome respetando el tamaño/maximizado guardado."""
    state = load_window_state(work_dir)
    args = [
        f'--app="{url}"' if quote_paths else f"--app={url}",
        f'--user-data-dir="{profile_dir}"' if quote_paths else f"--user-data-dir={profile_dir}",
    ]
    if state.get("maximized") is True:
        args.append("--start-maximized")
    elif (
        isinstance(state.get("width"), int)
        and isinstance(state.get("height"), int)
        and state["width"] >= 480
        and state["height"] >= 360
    ):
        args.append(f"--window-size={state['width']},{state['height']}")
        if isinstance(state.get("x"), int) and isinstance(state.get("y"), int):
            args.append(f"--window-position={state['x']},{state['y']}")
    else:
        args.append("--window-size=1400,900")
    args.extend(["--no-first-run", "--no-default-browser-check"])
    return args


def open_coticraft_ui(url: str, workspace: Path) -> None:
    """Abre la interfaz de CotiCraft en ventana propia (--app) o en el navegador predeterminado."""
    candidates = [
        Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Microsoft" / "Edge" / "Application" / "msedge.exe",
        Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Microsoft" / "Edge" / "Application" / "msedge.exe",
        Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Google" / "Chrome" / "Application" / "chrome.exe",
        Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Google" / "Chrome" / "Application" / "chrome.exe",
        Path(os.environ.get("LOCALAPPDATA", "")) / "Google" / "Chrome" / "Application" / "chrome.exe",
    ]
    browser = next((p for p in candidates if p.is_file()), None)
    if sys.platform == "win32" and browser:
        work_dir = Path(workspace) / "work"
        profile_dir = work_dir / "app_profile"
        profile_dir.mkdir(parents=True, exist_ok=True)
        args_str = " ".join(build_browser_window_args(url, profile_dir, work_dir, quote_paths=True))
        try:
            rc = _shell32.ShellExecuteW(None, "open", str(browser), args_str, str(workspace), 1)
            if int(rc or 0) > 32:
                return
        except Exception:
            pass
    try:
        os.startfile(url)  # type: ignore[attr-defined]
    except Exception as exc:
        logger.debug(f"No se pudo abrir {url}: {exc}")


def close_coticraft_app_windows(workspace: Path) -> None:
    """Cierra únicamente las ventanas --app de CotiCraft asociadas al perfil local del workspace."""
    if sys.platform != "win32":
        return
    try:
        profile_dir = str((Path(workspace) / "work" / "app_profile").resolve())
        escaped = profile_dir.replace("'", "''")
        ps_cmd = (
            f"$target = '{escaped}'; "
            "$procs = Get-CimInstance Win32_Process -Filter \"Name='msedge.exe' OR Name='chrome.exe'\" -ErrorAction SilentlyContinue | "
            "Where-Object { $_.CommandLine -and $_.CommandLine.IndexOf($target, [System.StringComparison]::OrdinalIgnoreCase) -ge 0 }; "
            "foreach ($p in $procs) { "
            "$gp = Get-Process -Id $p.ProcessId -ErrorAction SilentlyContinue; "
            "if ($gp) { "
            "try { [void]$gp.CloseMainWindow(); [void]$gp.WaitForExit(300) } catch {}; "
            "if (-not $gp.HasExited) { Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue } "
            "} "
            "}"
        )
        subprocess.run(
            ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_cmd],
            capture_output=True,
            timeout=5,
            **hidden_subprocess_kwargs(),
        )
    except Exception as exc:
        logger.debug(f"No se pudieron cerrar ventanas --app de CotiCraft: {exc}")


if sys.platform == "win32":
    _LRESULT = ctypes.c_ssize_t
    _WPARAM = ctypes.c_size_t
    _LPARAM = ctypes.c_ssize_t
    _WNDPROC = ctypes.WINFUNCTYPE(_LRESULT, wintypes.HWND, wintypes.UINT, _WPARAM, _LPARAM)

    class _WNDCLASSEXW(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.UINT),
            ("style", wintypes.UINT),
            ("lpfnWndProc", _WNDPROC),
            ("cbClsExtra", ctypes.c_int),
            ("cbWndExtra", ctypes.c_int),
            ("hInstance", wintypes.HINSTANCE),
            ("hIcon", wintypes.HICON),
            ("hCursor", wintypes.HANDLE),
            ("hbrBackground", wintypes.HBRUSH),
            ("lpszMenuName", wintypes.LPCWSTR),
            ("lpszClassName", wintypes.LPCWSTR),
            ("hIconSm", wintypes.HICON),
        ]

    class _NOTIFYICONDATAW(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.DWORD),
            ("hWnd", wintypes.HWND),
            ("uID", wintypes.UINT),
            ("uFlags", wintypes.UINT),
            ("uCallbackMessage", wintypes.UINT),
            ("hIcon", wintypes.HICON),
            ("szTip", ctypes.c_wchar * 128),
            ("dwState", wintypes.DWORD),
            ("dwStateMask", wintypes.DWORD),
            ("szInfo", ctypes.c_wchar * 256),
            ("uVersion", wintypes.UINT),
            ("szInfoTitle", ctypes.c_wchar * 64),
            ("dwInfoFlags", wintypes.DWORD),
            ("guidItem", ctypes.c_byte * 16),
            ("hBalloonIcon", wintypes.HICON),
        ]

    _kernel32 = ctypes.windll.kernel32
    _user32 = ctypes.windll.user32
    _shell32 = ctypes.windll.shell32

    _kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
    _kernel32.GetModuleHandleW.restype = wintypes.HMODULE

    _user32.RegisterClassExW.argtypes = [ctypes.POINTER(_WNDCLASSEXW)]
    _user32.RegisterClassExW.restype = wintypes.ATOM

    _user32.CreateWindowExW.argtypes = [
        wintypes.DWORD,
        wintypes.LPCWSTR,
        wintypes.LPCWSTR,
        wintypes.DWORD,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        wintypes.HWND,
        wintypes.HMENU,
        wintypes.HINSTANCE,
        wintypes.LPVOID,
    ]
    _user32.CreateWindowExW.restype = wintypes.HWND

    _user32.DestroyWindow.argtypes = [wintypes.HWND]
    _user32.DestroyWindow.restype = wintypes.BOOL

    _user32.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT, _WPARAM, _LPARAM]
    _user32.DefWindowProcW.restype = _LRESULT

    _user32.PostQuitMessage.argtypes = [ctypes.c_int]
    _user32.PostQuitMessage.restype = None

    _user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, _WPARAM, _LPARAM]
    _user32.PostMessageW.restype = wintypes.BOOL

    _user32.GetMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT]
    _user32.GetMessageW.restype = ctypes.c_int

    _user32.TranslateMessage.argtypes = [ctypes.POINTER(wintypes.MSG)]
    _user32.TranslateMessage.restype = wintypes.BOOL

    _user32.DispatchMessageW.argtypes = [ctypes.POINTER(wintypes.MSG)]
    _user32.DispatchMessageW.restype = _LRESULT

    _user32.RegisterWindowMessageW.argtypes = [wintypes.LPCWSTR]
    _user32.RegisterWindowMessageW.restype = wintypes.UINT

    _user32.LoadImageW.argtypes = [
        wintypes.HINSTANCE,
        wintypes.LPCWSTR,
        wintypes.UINT,
        ctypes.c_int,
        ctypes.c_int,
        wintypes.UINT,
    ]
    _user32.LoadImageW.restype = wintypes.HANDLE

    _user32.LoadIconW.argtypes = [wintypes.HINSTANCE, wintypes.LPCWSTR]
    _user32.LoadIconW.restype = wintypes.HICON

    _user32.DestroyIcon.argtypes = [wintypes.HICON]
    _user32.DestroyIcon.restype = wintypes.BOOL

    _user32.CreatePopupMenu.argtypes = []
    _user32.CreatePopupMenu.restype = wintypes.HMENU

    _user32.DestroyMenu.argtypes = [wintypes.HMENU]
    _user32.DestroyMenu.restype = wintypes.BOOL

    _user32.AppendMenuW.argtypes = [wintypes.HMENU, wintypes.UINT, ctypes.c_size_t, wintypes.LPCWSTR]
    _user32.AppendMenuW.restype = wintypes.BOOL

    _user32.SetMenuDefaultItem.argtypes = [wintypes.HMENU, wintypes.UINT, wintypes.UINT]
    _user32.SetMenuDefaultItem.restype = wintypes.BOOL

    _user32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
    _user32.GetCursorPos.restype = wintypes.BOOL

    _user32.SetForegroundWindow.argtypes = [wintypes.HWND]
    _user32.SetForegroundWindow.restype = wintypes.BOOL

    _user32.TrackPopupMenu.argtypes = [
        wintypes.HMENU,
        wintypes.UINT,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        wintypes.HWND,
        ctypes.c_void_p,
    ]
    _user32.TrackPopupMenu.restype = ctypes.c_int

    _shell32.Shell_NotifyIconW.argtypes = [wintypes.DWORD, ctypes.POINTER(_NOTIFYICONDATAW)]
    _shell32.Shell_NotifyIconW.restype = wintypes.BOOL

    _shell32.ShellExecuteW.argtypes = [
        wintypes.HWND,
        wintypes.LPCWSTR,
        wintypes.LPCWSTR,
        wintypes.LPCWSTR,
        wintypes.LPCWSTR,
        ctypes.c_int,
    ]
    _shell32.ShellExecuteW.restype = wintypes.HINSTANCE


class WindowsTrayIcon:
    """Icono persistente en el área de notificación de Windows para abrir, reiniciar o detener CotiCraft."""

    def __init__(
        self,
        url: str,
        icon_path: Path,
        workspace: Path,
        on_restart: Callable[[], None],
        on_stop: Callable[[], None],
        tooltip: str = "CotiCraft — Servidor activo",
    ) -> None:
        self.url = url
        self.icon_path = Path(icon_path)
        self.workspace = Path(workspace)
        self.on_restart = on_restart
        self.on_stop = on_stop
        self.tooltip = tooltip[:127]

        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._hwnd: Optional[int] = None
        self._hicon: Optional[int] = None
        self._owns_icon = False
        self._icon_added = False
        self._stopped = False
        self._taskbar_created_msg = 0
        self._wndproc_ref = None
        self._ready_evt = threading.Event()

    def start(self) -> None:
        if sys.platform != "win32":
            return
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stopped = False
            self._ready_evt.clear()
            self._thread = threading.Thread(target=self._run_loop, name="CotiCraftTray", daemon=True)
            self._thread.start()
        self._ready_evt.wait(timeout=2.0)

    def stop(self) -> None:
        if sys.platform != "win32":
            return
        with self._lock:
            if self._stopped:
                return
            self._stopped = True
            hwnd = self._hwnd
        self._remove_icon()
        if hwnd:
            try:
                _user32.PostMessageW(hwnd, _WM_DESTROY, 0, 0)
            except Exception:
                pass

    def _load_icon(self) -> Optional[int]:
        if self.icon_path.is_file():
            h = _user32.LoadImageW(
                None,
                str(self.icon_path),
                _IMAGE_ICON,
                0,
                0,
                _LR_LOADFROMFILE | _LR_DEFAULTSIZE,
            )
            if h:
                self._owns_icon = True
                return int(h)
        self._owns_icon = False
        h_def = _user32.LoadIconW(None, ctypes.cast(_IDI_APPLICATION, wintypes.LPCWSTR))
        return int(h_def) if h_def else None

    def _build_nid(self, hwnd: int) -> _NOTIFYICONDATAW:
        nid = _NOTIFYICONDATAW()
        nid.cbSize = ctypes.sizeof(_NOTIFYICONDATAW)
        nid.hWnd = hwnd
        nid.uID = 1
        nid.uFlags = _NIF_MESSAGE | _NIF_ICON | _NIF_TIP
        nid.uCallbackMessage = _WM_TRAYICON
        nid.hIcon = self._hicon
        nid.szTip = self.tooltip
        return nid

    def _add_icon(self, hwnd: int) -> None:
        nid = self._build_nid(hwnd)
        if _shell32.Shell_NotifyIconW(_NIM_ADD, ctypes.byref(nid)):
            self._icon_added = True

    def _remove_icon(self) -> None:
        hwnd = self._hwnd
        if not hwnd or not self._icon_added:
            return
        nid = _NOTIFYICONDATAW()
        nid.cbSize = ctypes.sizeof(_NOTIFYICONDATAW)
        nid.hWnd = hwnd
        nid.uID = 1
        try:
            _shell32.Shell_NotifyIconW(_NIM_DELETE, ctypes.byref(nid))
        except Exception:
            pass
        self._icon_added = False

    def _show_context_menu(self, hwnd: int) -> None:
        hmenu = _user32.CreatePopupMenu()
        if not hmenu:
            return
        try:
            _user32.AppendMenuW(hmenu, _MF_STRING, _ID_OPEN, "Abrir CotiCraft")
            _user32.AppendMenuW(hmenu, _MF_STRING, _ID_RESTART, "Reiniciar servidor")
            _user32.AppendMenuW(hmenu, _MF_SEPARATOR, 0, None)
            _user32.AppendMenuW(hmenu, _MF_STRING, _ID_STOP, "Cerrar CotiCraft (detener servidor)")
            _user32.SetMenuDefaultItem(hmenu, _ID_OPEN, 0)

            pt = wintypes.POINT()
            _user32.GetCursorPos(ctypes.byref(pt))
            _user32.SetForegroundWindow(hwnd)
            cmd = _user32.TrackPopupMenu(
                hmenu,
                _TPM_RIGHTALIGN | _TPM_BOTTOMALIGN | _TPM_RETURNCMD | _TPM_RIGHTBUTTON,
                pt.x,
                pt.y,
                0,
                hwnd,
                None,
            )
            _user32.PostMessageW(hwnd, _WM_NULL, 0, 0)
            if cmd:
                self._handle_command(int(cmd))
        finally:
            _user32.DestroyMenu(hmenu)

    def _handle_command(self, cmd_id: int) -> None:
        if cmd_id == _ID_OPEN:
            threading.Thread(
                target=open_coticraft_ui,
                args=(self.url, self.workspace),
                daemon=True,
            ).start()
        elif cmd_id == _ID_RESTART:
            self.stop()
            threading.Thread(target=self.on_restart, daemon=True).start()
        elif cmd_id == _ID_STOP:
            self.stop()
            threading.Thread(target=self.on_stop, daemon=True).start()

    def _run_loop(self) -> None:
        try:
            hinst = _kernel32.GetModuleHandleW(None)
            cls_name = f"CotiCraftTrayWindow_{os.getpid()}_{int(time.time() * 1000)}"
            self._taskbar_created_msg = _user32.RegisterWindowMessageW("TaskbarCreated")
            self._hicon = self._load_icon()

            def _wnd_proc(hwnd: int, msg: int, wparam: int, lparam: int) -> int:
                if self._taskbar_created_msg and msg == self._taskbar_created_msg:
                    self._add_icon(hwnd)
                    return 0
                if msg == _WM_TRAYICON:
                    mouse_msg = lparam & 0xFFFF
                    if mouse_msg == _WM_LBUTTONDBLCLK:
                        self._handle_command(_ID_OPEN)
                    elif mouse_msg in (_WM_RBUTTONUP, _WM_CONTEXTMENU):
                        self._show_context_menu(hwnd)
                    return 0
                if msg == _WM_COMMAND:
                    self._handle_command(wparam & 0xFFFF)
                    return 0
                if msg == _WM_DESTROY:
                    self._remove_icon()
                    _user32.PostQuitMessage(0)
                    return 0
                return _user32.DefWindowProcW(hwnd, msg, wparam, lparam)

            self._wndproc_ref = _WNDPROC(_wnd_proc)
            wc = _WNDCLASSEXW()
            wc.cbSize = ctypes.sizeof(_WNDCLASSEXW)
            wc.lpfnWndProc = self._wndproc_ref
            wc.hInstance = hinst
            wc.lpszClassName = cls_name

            if not _user32.RegisterClassExW(ctypes.byref(wc)):
                logger.warning("No se pudo registrar clase Win32 para icono en bandeja.")
                return

            hwnd = _user32.CreateWindowExW(
                0,
                cls_name,
                "CotiCraftTray",
                0,
                _CW_USEDEFAULT,
                _CW_USEDEFAULT,
                _CW_USEDEFAULT,
                _CW_USEDEFAULT,
                None,
                None,
                hinst,
                None,
            )
            if not hwnd:
                logger.warning("No se pudo crear ventana oculta para icono en bandeja.")
                return

            self._hwnd = int(hwnd)
            self._add_icon(self._hwnd)
            self._ready_evt.set()

            msg = wintypes.MSG()
            while _user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                _user32.TranslateMessage(ctypes.byref(msg))
                _user32.DispatchMessageW(ctypes.byref(msg))
        except Exception as exc:
            logger.warning(f"Error en bucle de bandeja de Windows: {exc}")
        finally:
            self._ready_evt.set()
            self._remove_icon()
            if self._owns_icon and self._hicon:
                try:
                    _user32.DestroyIcon(self._hicon)
                except Exception:
                    pass
                self._hicon = None
            self._hwnd = None

from __future__ import annotations

import ast
import os
import subprocess
from pathlib import Path

from src.config import hidden_subprocess_kwargs

# Llamadas intencionalmente interactivas/GUI que deben permanecer visibles para el usuario
_ALLOWED_VISIBLE_CALLS = {
    ("src/web/app.py", 1879),
    ("src/web/app.py", 1881),
    ("src/services/cad_update_advisor.py", 471),
    ("src/services/cad_update_advisor.py", 475),
}


def test_hidden_subprocess_kwargs_windows():
    kw = hidden_subprocess_kwargs()
    if os.name == "nt":
        assert kw.get("creationflags") == subprocess.CREATE_NO_WINDOW
        si = kw.get("startupinfo")
        assert si is not None
        assert si.dwFlags & subprocess.STARTF_USESHOWWINDOW
        assert si.wShowWindow == subprocess.SW_HIDE
    else:
        assert kw == {}


def test_all_cli_subprocesses_hide_console_window():
    root = Path(__file__).resolve().parent.parent
    src_dir = root / "src"
    missing: list[str] = []

    for py_file in sorted(src_dir.rglob("*.py")):
        rel = py_file.relative_to(root).as_posix()
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if not (
                isinstance(func, ast.Attribute)
                and isinstance(func.value, ast.Name)
                and func.value.id == "subprocess"
                and func.attr in ("run", "Popen")
            ):
                continue

            has_hidden_kw = any(
                kw.arg is None
                and isinstance(kw.value, ast.Call)
                and isinstance(kw.value.func, ast.Name)
                and kw.value.func.id == "hidden_subprocess_kwargs"
                for kw in node.keywords
            )
            if has_hidden_kw:
                continue

            # Permitir únicamente explorer.exe e instaladores interactivos
            cmd_src = ast.unparse(node.args[0]) if node.args else ""
            if any(gui in cmd_src for gui in ("explorer.exe", "msiexec", "str(dest)")):
                continue
            if (rel, node.lineno) in _ALLOWED_VISIBLE_CALLS:
                continue
            missing.append(f"{rel}:{node.lineno}: {ast.unparse(node)}")

    assert not missing, "Subprocesos sin hidden_subprocess_kwargs():\n" + "\n".join(missing)

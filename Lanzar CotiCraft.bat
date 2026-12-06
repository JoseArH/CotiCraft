@echo off
title CotiCraft - Lanzador
setlocal

set "ROOT=%~dp0"
set "VENV_PY=%ROOT%.venv\Scripts\python.exe"

if exist "%VENV_PY%" (
    "%VENV_PY%" -W ignore -c "import fastapi, uvicorn, pydantic, ezdxf, pymupdf, cv2, openpyxl" >nul 2>&1
    if not errorlevel 1 goto :launch
)

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%ROOT%scripts\setup_env.ps1"
if errorlevel 1 (
    echo.
    pause
    exit /b 1
)

:launch
powershell.exe -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File "%ROOT%scripts\launch.ps1"

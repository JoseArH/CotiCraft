@echo off
title Instalar CotiCraft
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\install_coticraft.ps1"
if errorlevel 1 (
    echo.
    pause
    exit /b 1
)

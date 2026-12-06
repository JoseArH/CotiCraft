@echo off
title Publicar CotiCraft en GitHub
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\publish_release.ps1"
echo.
pause

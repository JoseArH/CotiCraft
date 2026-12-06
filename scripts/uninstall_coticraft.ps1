# CotiCraft - Desinstalador limpio para Windows
param(
    [string]$InstallDir = "$env:LOCALAPPDATA\CotiCraft"
)

$ErrorActionPreference = "Continue"
Write-Host "=====================================================" -ForegroundColor Yellow
Write-Host "  CotiCraft - Desinstalador" -ForegroundColor Yellow
Write-Host "=====================================================" -ForegroundColor Yellow
Write-Host ""

# 1. Detener servidor en puerto 8000
$conns = Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue
if ($conns) {
    Write-Host "Deteniendo servidor CotiCraft..." -ForegroundColor Gray
    foreach ($c in $conns) {
        Stop-Process -Id $c.OwningProcess -Force -ErrorAction SilentlyContinue
    }
    Start-Sleep -Seconds 1
}

# 2. Respaldar proyectos/claves si el usuario lo desea
$hasWork = Test-Path (Join-Path $InstallDir "work")
$hasEnv = Test-Path (Join-Path $InstallDir ".env")
if ($hasWork -or $hasEnv) {
    $keep = Read-Host "Deseas guardar un respaldo de tus proyectos (work/) y archivo .env en Documentos? (S/N)"
    if ($keep -match "^[sSyY]") {
        $docs = [System.Environment]::GetFolderPath("MyDocuments")
        $backupDir = Join-Path $docs ("CotiCraft-Respaldo-" + (Get-Date -Format "yyyyMMdd-HHmmss"))
        New-Item -ItemType Directory -Path $backupDir -Force | Out-Null
        if ($hasEnv) { Copy-Item (Join-Path $InstallDir ".env") (Join-Path $backupDir ".env") -Force }
        $provFile = Join-Path $InstallDir "config\ai_providers.json"
        if (Test-Path $provFile) { Copy-Item $provFile (Join-Path $backupDir "ai_providers.json") -Force }
        if ($hasWork) {
            $null = & robocopy (Join-Path $InstallDir "work") (Join-Path $backupDir "work") /E /NFL /NDL /NJH /NJS /NC /NS
        }
        Write-Host "Respaldo guardado en: $backupDir" -ForegroundColor Green
    }
}

# 3. Eliminar accesos directos
$Desktop = [System.Environment]::GetFolderPath("Desktop")
Remove-Item (Join-Path $Desktop "CotiCraft.lnk") -Force -ErrorAction SilentlyContinue
Remove-Item (Join-Path $Desktop "Detener CotiCraft.lnk") -Force -ErrorAction SilentlyContinue

$StartMenuDir = Join-Path ([System.Environment]::GetFolderPath("Programs")) "CotiCraft"
if (Test-Path $StartMenuDir) {
    Remove-Item $StartMenuDir -Recurse -Force -ErrorAction SilentlyContinue
}

# 4. Eliminar entrada de registro de Windows
$regPath = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\CotiCraft"
if (Test-Path $regPath) {
    Remove-Item $regPath -Recurse -Force -ErrorAction SilentlyContinue
}

# 5. Eliminar carpeta de instalacion (autoejecucion diferida si este script esta dentro)
if (Test-Path $InstallDir) {
    $selfDir = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
    if ([System.IO.Path]::GetFullPath($selfDir).TrimEnd('\') -eq [System.IO.Path]::GetFullPath($InstallDir).TrimEnd('\')) {
        $cmd = "timeout /t 2 /nobreak >nul & rmdir /s /q `"$InstallDir`""
        Start-Process -FilePath "cmd.exe" -ArgumentList @("/c", $cmd) -WindowStyle Hidden
    } else {
        Remove-Item $InstallDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}

Write-Host ""
Write-Host "[OK] CotiCraft fue desinstalado." -ForegroundColor Green
Start-Sleep -Seconds 2

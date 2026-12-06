# CotiCraft - Instalador nativo para Windows (usuario actual, sin requerir permisos de administrador)
param(
    [string]$InstallDir = "$env:LOCALAPPDATA\CotiCraft",
    [switch]$Silent
)

$ErrorActionPreference = "Stop"
$SOURCE_DIR = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)

Write-Host "=====================================================" -ForegroundColor Cyan
Write-Host "  CotiCraft - Instalador de Aplicacion Windows" -ForegroundColor Cyan
Write-Host "=====================================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "Origen : $SOURCE_DIR" -ForegroundColor Gray
Write-Host "Destino: $InstallDir" -ForegroundColor Gray
Write-Host ""

# Detener servidor previo si estuviera ejecutandose
$conns = Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue
if ($conns) {
    Write-Host "[1/5] Deteniendo instancia previa de CotiCraft (puerto 8000)..." -ForegroundColor Yellow
    foreach ($c in $conns) {
        Stop-Process -Id $c.OwningProcess -Force -ErrorAction SilentlyContinue
    }
    Start-Sleep -Seconds 1
}

New-Item -ItemType Directory -Path $InstallDir -Force | Out-Null

# Copiar codigo y recursos preservando .env, config/ai_providers.json, work/ y .venv/
Write-Host "[2/5] Copiando archivos de programa a $InstallDir..." -ForegroundColor Yellow
$dirsToCopy = @("src", "agents", "schemas", "scripts", "assets", "installer", "samples")
foreach ($d in $dirsToCopy) {
    $srcD = Join-Path $SOURCE_DIR $d
    $dstD = Join-Path $InstallDir $d
    if (Test-Path $srcD) {
        $null = & robocopy $srcD $dstD /E /XD "__pycache__" ".pytest_cache" ".venv" ".git" /XF "*.pyc" "*.pyo" /NFL /NDL /NJH /NJS /NC /NS
        if ($LASTEXITCODE -ge 8) {
            throw "Error copiando carpeta $d (robocopy exit $LASTEXITCODE)"
        }
    }
}

$filesToCopy = @(
    "VERSION",
    "pyproject.toml",
    "requirements.txt",
    "README.md",
    ".env.example",
    "Lanzar CotiCraft.bat",
    "Detener CotiCraft.bat",
    "Instalar CotiCraft.bat",
    "Desinstalar CotiCraft.bat"
)
foreach ($f in $filesToCopy) {
    $srcF = Join-Path $SOURCE_DIR $f
    if (Test-Path $srcF) {
        Copy-Item -Path $srcF -Destination (Join-Path $InstallDir $f) -Force
    }
}

# Si el usuario o autor coloco un .env o CotiCraft-claves.env junto al paquete y destino aun no tiene .env, copiarlo
$dstEnv = Join-Path $InstallDir ".env"
if (!(Test-Path $dstEnv)) {
    $srcEnv = Join-Path $SOURCE_DIR ".env"
    $srcBundleEnv = Join-Path $SOURCE_DIR "CotiCraft-claves.env"
    if (Test-Path $srcEnv) {
        Copy-Item -Path $srcEnv -Destination $dstEnv -Force
        Write-Host "      Archivo .env detectado y copiado a la instalacion." -ForegroundColor Green
    } elseif (Test-Path $srcBundleEnv) {
        Copy-Item -Path $srcBundleEnv -Destination $dstEnv -Force
        Write-Host "      Archivo CotiCraft-claves.env detectado y copiado como .env." -ForegroundColor Green
    } elseif (Test-Path (Join-Path $InstallDir ".env.example")) {
        Copy-Item -Path (Join-Path $InstallDir ".env.example") -Destination $dstEnv -Force
    }
}

# Paso 3: Configurar entorno Python (.venv)
Write-Host "[3/5] Configurando entorno Python y dependencias en la instalacion..." -ForegroundColor Yellow
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $InstallDir "scripts\setup_env.ps1")
if ($LASTEXITCODE -ne 0) {
    throw "Fallo la configuracion de Python/dependencias en $InstallDir"
}

# Paso 4: Crear accesos directos en Escritorio y Menu Inicio
Write-Host "[4/5] Creando accesos directos en Escritorio y Menu Inicio..." -ForegroundColor Yellow
$WshShell = New-Object -ComObject WScript.Shell
$PS = "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe"
$icoLaunch = Join-Path $InstallDir "assets\coticraft.ico"
if (!(Test-Path $icoLaunch)) { $icoLaunch = "$env:SystemRoot\System32\imageres.dll,109" }
$icoStop = Join-Path $InstallDir "assets\coticraft_stop.ico"
if (!(Test-Path $icoStop)) { $icoStop = "$env:SystemRoot\System32\imageres.dll,99" }

$Desktop = [System.Environment]::GetFolderPath("Desktop")
$scDesktop = $WshShell.CreateShortcut((Join-Path $Desktop "CotiCraft.lnk"))
$scDesktop.TargetPath = $PS
$scDesktop.Arguments = "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$InstallDir\scripts\launch.ps1`""
$scDesktop.WorkingDirectory = $InstallDir
$scDesktop.WindowStyle = 7
$scDesktop.IconLocation = $icoLaunch
$scDesktop.Description = "Iniciar CotiCraft"
$scDesktop.Save()

$StartMenuDir = Join-Path ([System.Environment]::GetFolderPath("Programs")) "CotiCraft"
New-Item -ItemType Directory -Path $StartMenuDir -Force | Out-Null

$scStart = $WshShell.CreateShortcut((Join-Path $StartMenuDir "CotiCraft.lnk"))
$scStart.TargetPath = $PS
$scStart.Arguments = "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$InstallDir\scripts\launch.ps1`""
$scStart.WorkingDirectory = $InstallDir
$scStart.WindowStyle = 7
$scStart.IconLocation = $icoLaunch
$scStart.Description = "Iniciar CotiCraft"
$scStart.Save()

$scStop = $WshShell.CreateShortcut((Join-Path $StartMenuDir "Detener CotiCraft.lnk"))
$scStop.TargetPath = $PS
$scStop.Arguments = "-NoProfile -ExecutionPolicy Bypass -File `"$InstallDir\scripts\stop.ps1`""
$scStop.WorkingDirectory = $InstallDir
$scStop.WindowStyle = 1
$scStop.IconLocation = $icoStop
$scStop.Description = "Detener servidor CotiCraft"
$scStop.Save()

$scUninst = $WshShell.CreateShortcut((Join-Path $StartMenuDir "Desinstalar CotiCraft.lnk"))
$scUninst.TargetPath = $PS
$scUninst.Arguments = "-NoProfile -ExecutionPolicy Bypass -File `"$InstallDir\scripts\uninstall_coticraft.ps1`""
$scUninst.WorkingDirectory = $InstallDir
$scUninst.WindowStyle = 1
$scUninst.IconLocation = $icoStop
$scUninst.Description = "Desinstalar CotiCraft"
$scUninst.Save()

# Paso 5: Registrar en Aplicaciones instaladas de Windows (HKCU)
Write-Host "[5/5] Registrando CotiCraft en Windows (Programas y caracteristicas)..." -ForegroundColor Yellow
$appVersion = "1.0.0"
$verFile = Join-Path $InstallDir "VERSION"
if (Test-Path $verFile) {
    $rawVer = (Get-Content $verFile -Raw).Trim()
    if ($rawVer) { $appVersion = $rawVer.TrimStart("v", "V") }
}

$regPath = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\CotiCraft"
New-Item -Path $regPath -Force | Out-Null
Set-ItemProperty -Path $regPath -Name "DisplayName" -Value "CotiCraft"
Set-ItemProperty -Path $regPath -Name "DisplayVersion" -Value $appVersion
Set-ItemProperty -Path $regPath -Name "Publisher" -Value "JoseArH - CotiCraft"
Set-ItemProperty -Path $regPath -Name "DisplayIcon" -Value $icoLaunch
Set-ItemProperty -Path $regPath -Name "InstallLocation" -Value $InstallDir
Set-ItemProperty -Path $regPath -Name "UninstallString" -Value "powershell.exe -NoProfile -ExecutionPolicy Bypass -File `"$InstallDir\scripts\uninstall_coticraft.ps1`""
Set-ItemProperty -Path $regPath -Name "URLInfoAbout" -Value "https://github.com/JoseArH/CotiCraft"
Set-ItemProperty -Path $regPath -Name "NoModify" -Value 1 -Type DWord
Set-ItemProperty -Path $regPath -Name "NoRepair" -Value 1 -Type DWord

Write-Host ""
Write-Host "[OK] CotiCraft v$appVersion instalado correctamente en $InstallDir" -ForegroundColor Green
Write-Host "     Disponible en el Menu Inicio y en el acceso directo del Escritorio." -ForegroundColor Cyan

if (-not $Silent) {
    $ans = Read-Host "Deseas abrir CotiCraft ahora? (S/N)"
    if ($ans -match "^[sSyY]") {
        Start-Process -FilePath $PS -ArgumentList @("-NoProfile", "-ExecutionPolicy", "Bypass", "-WindowStyle", "Hidden", "-File", (Join-Path $InstallDir "scripts\launch.ps1"))
    }
}

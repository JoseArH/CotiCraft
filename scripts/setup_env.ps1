# CotiCraft - Preparacion automatica y portable del entorno Python (.venv)
$ErrorActionPreference = "Stop"
$WORKSPACE = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$VENV_DIR = Join-Path $WORKSPACE ".venv"
$VENV_PYTHON = Join-Path $VENV_DIR "Scripts\python.exe"
$REQ_FILE = Join-Path $WORKSPACE "requirements.txt"

Write-Host "=====================================================" -ForegroundColor Cyan
Write-Host "  CotiCraft - Configuracion automatica de entorno" -ForegroundColor Cyan
Write-Host "=====================================================" -ForegroundColor Cyan
Write-Host ""

function Test-Python311Plus($pyExe) {
    if (-not $pyExe) { return $false }
    if ($pyExe -like "*\WindowsApps\python*.exe") { return $false }
    try {
        $ver = & $pyExe -c "import sys; print(1 if sys.version_info >= (3, 11) else 0)" 2>$null
        return ($LASTEXITCODE -eq 0 -and "$ver".Trim() -eq "1")
    } catch {
        return $false
    }
}

function Find-SystemPython {
    # 1. Launcher py.exe
    $pyLauncher = Get-Command py -ErrorAction SilentlyContinue
    if ($pyLauncher) {
        foreach ($tag in @("-3.13", "-3.12", "-3.11", "-3")) {
            try {
                $exe = & py $tag -c "import sys; print(sys.executable)" 2>$null
                if ($LASTEXITCODE -eq 0 -and (Test-Python311Plus $exe)) {
                    return $exe.Trim()
                }
            } catch {}
        }
    }

    # 2. python en PATH (evitando el stub de Microsoft Store)
    $cmdPy = Get-Command python -ErrorAction SilentlyContinue
    if ($cmdPy -and (Test-Python311Plus $cmdPy.Source)) {
        return $cmdPy.Source
    }

    # 3. Rutas habituales en Windows
    $roots = @(
        "$env:LOCALAPPDATA\Programs\Python",
        "$env:ProgramFiles",
        "C:\"
    )
    foreach ($root in $roots) {
        foreach ($verDir in @("Python313", "Python312", "Python311")) {
            $candidate = Join-Path (Join-Path $root $verDir) "python.exe"
            if ((Test-Path $candidate) -and (Test-Python311Plus $candidate)) {
                return $candidate
            }
        }
    }
    return $null
}

function Test-VenvHealthy($venvPy) {
    if (!(Test-Path $venvPy)) { return $false }
    $prevPref = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & $venvPy -W ignore -c "import fastapi, uvicorn, pydantic, ezdxf, pymupdf, pdfplumber, PIL, numpy, cv2, openpyxl, openai, anthropic, dotenv, click, rich" 2>$null
        return ($LASTEXITCODE -eq 0)
    } catch {
        return $false
    } finally {
        $ErrorActionPreference = $prevPref
    }
}

# Si .venv ya existe y funciona en este PC, salir rapido
if (Test-VenvHealthy $VENV_PYTHON) {
    Write-Host "[OK] Entorno virtual (.venv) y librerias verificadas." -ForegroundColor Green
    exit 0
}

# Paso 1: localizar o instalar Python >= 3.11
$SYS_PYTHON = Find-SystemPython
if (-not $SYS_PYTHON) {
    Write-Host "[1/3] No se detecto Python 3.11+ en este PC. Intentando instalacion automatica..." -ForegroundColor Yellow

    $winget = Get-Command winget -ErrorAction SilentlyContinue
    if ($winget) {
        Write-Host "      Instalando Python 3.12 mediante winget..." -ForegroundColor Gray
        & winget install -e --id Python.Python.3.12 --silent --accept-package-agreements --accept-source-agreements
        $SYS_PYTHON = Find-SystemPython
    }

    if (-not $SYS_PYTHON) {
        $installerUrl = "https://www.python.org/ftp/python/3.12.9/python-3.12.9-amd64.exe"
        $installerPath = Join-Path $env:TEMP "python-3.12.9-amd64.exe"
        Write-Host "      Descargando instalador oficial de Python 3.12.9..." -ForegroundColor Gray
        try {
            [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
            Invoke-WebRequest -Uri $installerUrl -OutFile $installerPath -UseBasicParsing
            Write-Host "      Instalando Python 3.12.9 en modo silencioso..." -ForegroundColor Gray
            $proc = Start-Process -FilePath $installerPath -ArgumentList "/quiet", "InstallAllUsers=0", "PrependPath=1", "Include_test=0" -Wait -PassThru
            Remove-Item $installerPath -Force -ErrorAction SilentlyContinue
            if ($proc.ExitCode -eq 0) {
                $SYS_PYTHON = Find-SystemPython
            }
        } catch {
            Write-Host "      No se pudo descargar/instalar Python automaticamente: $($_.Exception.Message)" -ForegroundColor Red
        }
    }
}

if (-not $SYS_PYTHON) {
    Write-Host ""
    Write-Host "[ERROR] No se pudo encontrar ni instalar Python 3.11+ en este equipo." -ForegroundColor Red
    Write-Host "Instala Python 3.12 desde https://www.python.org/downloads/ (marca 'Add python.exe to PATH')" -ForegroundColor Yellow
    Write-Host "y vuelve a abrir 'Lanzar CotiCraft.bat'." -ForegroundColor Yellow
    exit 1
}

Write-Host "[1/3] Python detectado: $SYS_PYTHON" -ForegroundColor Green

# Paso 2: crear o reconstruir .venv local (si venia de otro PC tendra rutas invalidas)
Write-Host "[2/3] Creando entorno virtual local (.venv)..." -ForegroundColor Yellow
if (Test-Path $VENV_DIR) {
    & $SYS_PYTHON -m venv $VENV_DIR --clear
} else {
    & $SYS_PYTHON -m venv $VENV_DIR
}
if ($LASTEXITCODE -ne 0 -or !(Test-Path $VENV_PYTHON)) {
    Write-Host "[ERROR] Fallo al crear el entorno virtual en $VENV_DIR" -ForegroundColor Red
    exit 1
}

# Paso 3: instalar librerias requeridas
Write-Host "[3/3] Instalando librerias requeridas desde requirements.txt..." -ForegroundColor Yellow
& $VENV_PYTHON -m pip install --upgrade pip --no-warn-script-location
& $VENV_PYTHON -m pip install -r $REQ_FILE --no-warn-script-location
if ($LASTEXITCODE -ne 0) {
    Write-Host "[ERROR] Fallo la instalacion de librerias. Verifica tu conexion a internet." -ForegroundColor Red
    exit 1
}

if (!(Test-VenvHealthy $VENV_PYTHON)) {
    Write-Host "[ERROR] Las librerias se instalaron pero fallo la verificacion de modulos." -ForegroundColor Red
    exit 1
}

Write-Host ""
Write-Host "[OK] Entorno listo. Iniciando CotiCraft..." -ForegroundColor Green
exit 0

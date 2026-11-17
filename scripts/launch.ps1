# Anti-Lector v1 - Script de lanzamiento
# Inicia SolidCraft si no esta corriendo, luego levanta el servidor web y abre el navegador
# Autor: Anti-Lector (generado automaticamente)

$ErrorActionPreference = "Stop"
$WORKSPACE = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$PYTHON = "python"
$PORT = 8000
$TOKEN_DIR = "$env:LOCALAPPDATA\SolidCraft\control"
$TOKEN_FILE = "$TOKEN_DIR\27878.token"
$SC_EXE = "C:\Program Files\SolidCraft\solidcraft.exe"
$SC_PORT = 27878
$LOG_DIR = "$WORKSPACE\logs"

if (!(Test-Path $LOG_DIR)) { New-Item -ItemType Directory -Path $LOG_DIR | Out-Null }

function Write-Step($msg) {
    $ts = Get-Date -Format "HH:mm:ss"
    Write-Host "[$ts] $msg" -ForegroundColor Cyan
}

function Test-Port($port) {
    $tcp = New-Object System.Net.Sockets.TcpClient
    try {
        $tcp.Connect("127.0.0.1", $port)
        $tcp.Close()
        return $true
    } catch {
        return $false
    }
}

Write-Host ""
Write-Host "  ====================================" -ForegroundColor Green
Write-Host "    ANTI-LECTOR v1  - Iniciando..." -ForegroundColor Green
Write-Host "  ====================================" -ForegroundColor Green
Write-Host ""

# 1. Verificar Python
Write-Step "Verificando Python..."
try {
    $ver = & $PYTHON --version 2>&1
    Write-Host "    Python encontrado: $ver" -ForegroundColor Green
} catch {
    Write-Host "  ERROR: Python no encontrado. Instale Python 3.10+ y agregue al PATH." -ForegroundColor Red
    Read-Host "Presione Enter para salir"
    exit 1
}

# 2. Instalar dependencias si faltan
Write-Step "Verificando dependencias Python..."
$pkgs = @("fastapi", "uvicorn", "pdfplumber", "ezdxf", "Pillow", "python-dotenv", "pydantic", "openai", "aiofiles", "python-multipart")
$missing = @()
foreach ($pkg in $pkgs) {
    $result = & $PYTHON -c "import importlib; importlib.import_module('$pkg'.replace('-','_'))" 2>&1
    if ($LASTEXITCODE -ne 0) { $missing += $pkg }
}
if ($missing.Count -gt 0) {
    Write-Host "    Instalando: $($missing -join ', ')" -ForegroundColor Yellow
    & $PYTHON -m pip install @missing --quiet
}
Write-Host "    Dependencias OK" -ForegroundColor Green

# 3. Crear .env si no existe
$ENV_FILE = "$WORKSPACE\.env"
if (!(Test-Path $ENV_FILE)) {
    Write-Step "Creando .env con valores por defecto..."
    Copy-Item "$WORKSPACE\.env.example" "$ENV_FILE"
    Write-Host "    .env creado. Puede editar: $ENV_FILE" -ForegroundColor Yellow
}

# 4. Verificar/iniciar SolidCraft
Write-Step "Verificando SolidCraft en puerto $SC_PORT..."
if (Test-Port $SC_PORT) {
    Write-Host "    SolidCraft ya esta corriendo (puerto $SC_PORT activo)" -ForegroundColor Green
} elseif (Test-Path $SC_EXE) {
    Write-Host "    Iniciando SolidCraft..." -ForegroundColor Yellow
    Start-Process -FilePath $SC_EXE -ArgumentList "--control", $SC_PORT -WindowStyle Minimized
    # Esperar hasta 30 segundos que el token aparezca
    $waited = 0
    while (!(Test-Path $TOKEN_FILE) -and $waited -lt 30) {
        Start-Sleep 1
        $waited++
        Write-Host "    Esperando SolidCraft... ($waited s)" -ForegroundColor Gray
    }
    if (Test-Path $TOKEN_FILE) {
        Write-Host "    SolidCraft listo (token encontrado)" -ForegroundColor Green
    } else {
        Write-Host "    SolidCraft no respondio en 30s. Continuando sin el..." -ForegroundColor Yellow
    }
} else {
    Write-Host "    SolidCraft no instalado. Modelado 3D deshabilitado." -ForegroundColor Yellow
    Write-Host "    (Instale desde C:\Program Files\SolidCraft\)" -ForegroundColor Gray
}

# 5. Verificar si el puerto web ya esta ocupado
if (Test-Port $PORT) {
    Write-Host ""
    Write-Host "    Puerto $PORT ya en uso - el servidor podria ya estar corriendo." -ForegroundColor Yellow
    Write-Host "    Abriendo navegador en http://127.0.0.1:$PORT ..." -ForegroundColor Cyan
    Start-Process "http://127.0.0.1:$PORT"
    Write-Host ""
    Read-Host "Presione Enter para salir"
    exit 0
}

# 6. Iniciar servidor web Anti-Lector
Write-Step "Iniciando servidor Anti-Lector en http://127.0.0.1:$PORT ..."
$logFile = "$LOG_DIR\antilector_server.log"
$serverJob = Start-Process -FilePath $PYTHON -ArgumentList "-m", "uvicorn", "src.web.app:app", "--host", "127.0.0.1", "--port", $PORT -WorkingDirectory $WORKSPACE -PassThru -WindowStyle Hidden -RedirectStandardOutput $logFile -RedirectStandardError "$LOG_DIR\antilector_error.log"

# Esperar que el servidor responda
$waited = 0
$ready = $false
while ($waited -lt 15 -and !$ready) {
    Start-Sleep 1
    $waited++
    if (Test-Port $PORT) { $ready = $true }
}

if ($ready) {
    Write-Host "    Servidor listo en $waited s" -ForegroundColor Green
    Write-Host ""
    Write-Host "  ====================================" -ForegroundColor Green
    Write-Host "    Abriendo http://127.0.0.1:$PORT" -ForegroundColor Green
    Write-Host "  ====================================" -ForegroundColor Green
    Write-Host ""
    Start-Process "http://127.0.0.1:$PORT"
} else {
    Write-Host "  ERROR: El servidor no respondio. Revise $logFile" -ForegroundColor Red
}

Write-Host "  Presione Ctrl+C o cierre esta ventana para detener." -ForegroundColor Gray
Write-Host "  PID del servidor: $($serverJob.Id)" -ForegroundColor Gray
Write-Host ""

# Mantener la consola abierta y el servidor vivo
try {
    Wait-Process -Id $serverJob.Id
} catch {
    Write-Host "  Servidor detenido." -ForegroundColor Yellow
}

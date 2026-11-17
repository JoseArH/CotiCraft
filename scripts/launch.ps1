# Anti-Lector v1 - Script de lanzamiento
$ErrorActionPreference = "Continue"
$WORKSPACE = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$PYTHON = "C:\Users\josei\AppData\Local\Programs\Python\Python312\python.exe"
if (!(Test-Path $PYTHON)) { $PYTHON = "python" }

$PORT = 8000
$SC_EXE = "C:\Program Files\SolidCraft\solidcraft.exe"
$SC_PORT = 27878
$LOG_DIR = "$WORKSPACE\logs"

if (!(Test-Path $LOG_DIR)) { New-Item -ItemType Directory -Path $LOG_DIR -Force | Out-Null }

function Test-Port($port) {
    $conn = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue
    return ($null -ne $conn)
}

Write-Host ""
Write-Host "  ================================================" -ForegroundColor Green
Write-Host "    ANTI-LECTOR v1 - Iniciando Aplicacion..." -ForegroundColor Green
Write-Host "  ================================================" -ForegroundColor Green
Write-Host ""

# 1. Crear .env si no existe
$ENV_FILE = "$WORKSPACE\.env"
if (!(Test-Path $ENV_FILE) -and (Test-Path "$WORKSPACE\.env.example")) {
    Copy-Item "$WORKSPACE\.env.example" "$ENV_FILE"
}

# 2. Iniciar SolidCraft si no esta corriendo
Write-Host "[1/3] Verificando SolidCraft (puerto $SC_PORT)..." -ForegroundColor Cyan
if (Test-Port $SC_PORT) {
    Write-Host "      SolidCraft ya esta conectado en 127.0.0.1:$SC_PORT" -ForegroundColor Green
} elseif (Test-Path $SC_EXE) {
    Write-Host "      Abriendo SolidCraft..." -ForegroundColor Yellow
    Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
        CommandLine = "`"$SC_EXE`" --control $SC_PORT"
        CurrentDirectory = $WORKSPACE
    } | Out-Null
    $waited = 0
    while (!(Test-Port $SC_PORT) -and $waited -lt 25) {
        Start-Sleep -Seconds 1
        $waited++
    }
    if (Test-Port $SC_PORT) {
        Write-Host "      SolidCraft listo." -ForegroundColor Green
    } else {
        Write-Host "      Aviso: SolidCraft aun esta cargando." -ForegroundColor Yellow
    }
}

# 3. Iniciar servidor web FastAPI si no esta corriendo
Write-Host "[2/3] Verificando servidor web Anti-Lector (puerto $PORT)..." -ForegroundColor Cyan
if (!(Test-Port $PORT)) {
    Write-Host "      Iniciando servidor web en http://127.0.0.1:$PORT ..." -ForegroundColor Yellow
    Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
        CommandLine = "`"$PYTHON`" -m uvicorn src.web.app:app --host 127.0.0.1 --port $PORT"
        CurrentDirectory = $WORKSPACE
    } | Out-Null
    $w = 0
    while (!(Test-Port $PORT) -and $w -lt 15) {
        Start-Sleep -Seconds 1
        $w++
    }
}
Write-Host "      Servidor web activo en http://127.0.0.1:$PORT" -ForegroundColor Green

# 4. Abrir la interfaz web en el navegador predeterminado
Write-Host "[3/3] Abriendo interfaz web en el navegador..." -ForegroundColor Cyan
Start-Process "http://127.0.0.1:$PORT"

Write-Host ""
Write-Host "  Listo! La aplicacion esta abierta en: http://127.0.0.1:$PORT" -ForegroundColor Green
Start-Sleep -Seconds 2

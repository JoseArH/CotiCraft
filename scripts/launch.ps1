# CotiCraft - Script de lanzamiento silencioso (sin ventanas residuales)
$ErrorActionPreference = "Continue"
$WORKSPACE = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$VENV_PYTHON = Join-Path $WORKSPACE ".venv\Scripts\python.exe"
if (Test-Path $VENV_PYTHON) {
    $PYTHON = $VENV_PYTHON
} else {
    $cmdPy = Get-Command python -ErrorAction SilentlyContinue
    $PYTHON = if ($cmdPy -and $cmdPy.Source -notlike "*\WindowsApps\python*.exe") { $cmdPy.Source } else { "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" }
    if (!(Test-Path $PYTHON)) { $PYTHON = "python" }
}
$PYTHON_DIR = Split-Path -Parent $PYTHON
$PYTHONW = if ($PYTHON_DIR) { Join-Path $PYTHON_DIR "pythonw.exe" } else { "" }
$WEB_RUNNER = if ($PYTHONW -and (Test-Path $PYTHONW)) { $PYTHONW } else { $PYTHON }

$PORT = 8000
$SC_EXE = "C:\Program Files\SolidCraft\solidcraft.exe"
$SC_CLI = "C:\Program Files\SolidCraft\solidcraft-cli.exe"
$SC_PORT = 27878
$LOG_DIR = "$WORKSPACE\logs"

if (!(Test-Path $LOG_DIR)) { New-Item -ItemType Directory -Path $LOG_DIR -Force | Out-Null }

function Test-Port($port) {
    $conn = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue
    return ($null -ne $conn)
}

# 1. Crear .env si no existe
$ENV_FILE = "$WORKSPACE\.env"
if (!(Test-Path $ENV_FILE) -and (Test-Path "$WORKSPACE\.env.example")) {
    Copy-Item "$WORKSPACE\.env.example" "$ENV_FILE"
}

# 2. Motor CAD: usar solidcraft-cli headless sin abrir ventana GUI en el escritorio.
#    Solo abrir SolidCraft GUI minimizado si no existe el binario CLI headless instalado.
$HAS_HEADLESS_CLI = Test-Path $SC_CLI
if (-not $HAS_HEADLESS_CLI -and -not (Test-Port $SC_PORT) -and (Test-Path $SC_EXE)) {
    Start-Process -FilePath $SC_EXE -ArgumentList @("--control", "$SC_PORT") -WorkingDirectory $WORKSPACE -WindowStyle Minimized | Out-Null
    $waited = 0
    while (!(Test-Port $SC_PORT) -and $waited -lt 20) {
        Start-Sleep -Seconds 1
        $waited++
    }
}

# 3. Iniciar servidor Ollama local en segundo plano (sin ventana) si está instalado
$OLLAMA_EXE = "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe"
if (!(Test-Path $OLLAMA_EXE)) {
    $cmdOl = Get-Command ollama -ErrorAction SilentlyContinue
    if ($cmdOl) { $OLLAMA_EXE = $cmdOl.Source }
}
if ((Test-Path $OLLAMA_EXE) -and -not (Test-Port 11434)) {
    Start-Process -FilePath $OLLAMA_EXE `
        -ArgumentList @("serve") `
        -WindowStyle Hidden `
        -RedirectStandardOutput "$LOG_DIR\ollama_stdout.log" `
        -RedirectStandardError "$LOG_DIR\ollama_stderr.log" | Out-Null
    $wo = 0
    while (!(Test-Port 11434) -and $wo -lt 10) {
        Start-Sleep -Milliseconds 500
        $wo++
    }
}

# 4. Iniciar servidor web FastAPI en segundo plano sin ventana de consola
#    Si hay un servidor CotiCraft previo corriendo desde OTRO directorio (ej. AppData\Local\CotiCraft), reemplazarlo.
$normWs = ([System.IO.Path]::GetFullPath($WORKSPACE)).TrimEnd('\').ToLowerInvariant()
$existingConns = Get-NetTCPConnection -LocalPort $PORT -State Listen -ErrorAction SilentlyContinue
if ($existingConns) {
    foreach ($c in $existingConns) {
        $pInfo = Get-CimInstance Win32_Process -Filter "ProcessId=$($c.OwningProcess)" -ErrorAction SilentlyContinue
        if ($pInfo -and $pInfo.CommandLine -like "*src.web.app:app*") {
            $ownExe = [string]$pInfo.ExecutablePath
            $parInfo = if ($pInfo.ParentProcessId) { Get-CimInstance Win32_Process -Filter "ProcessId=$($pInfo.ParentProcessId)" -ErrorAction SilentlyContinue } else { $null }
            $parExe = if ($parInfo) { [string]$parInfo.ExecutablePath } else { "" }
            $fromThisWs = ($ownExe.ToLowerInvariant().StartsWith($normWs)) -or ($parExe.ToLowerInvariant().StartsWith($normWs))
            if (-not $fromThisWs) {
                Stop-Process -Id $c.OwningProcess -Force -ErrorAction SilentlyContinue
                if ($parInfo -and $parInfo.Name -like "python*") {
                    Stop-Process -Id $parInfo.ProcessId -Force -ErrorAction SilentlyContinue
                }
                Start-Sleep -Milliseconds 700
            }
        }
    }
}

if (!(Test-Port $PORT)) {
    Start-Process -FilePath $WEB_RUNNER `
        -ArgumentList @("-m", "uvicorn", "src.web.app:app", "--host", "127.0.0.1", "--port", "$PORT") `
        -WorkingDirectory $WORKSPACE `
        -WindowStyle Hidden `
        -RedirectStandardOutput "$LOG_DIR\web_stdout.log" `
        -RedirectStandardError "$LOG_DIR\web_stderr.log" | Out-Null

    $w = 0
    while (!(Test-Port $PORT) -and $w -lt 20) {
        Start-Sleep -Milliseconds 500
        $w++
    }
}

# 5. Abrir la interfaz en una ventana propia (modo aplicación, sin pestañas ni barra de direcciones)
$URL = "http://127.0.0.1:$PORT"
$candidates = @(
    "${env:ProgramFiles(x86)}\Microsoft\Edge\Application\msedge.exe",
    "$env:ProgramFiles\Microsoft\Edge\Application\msedge.exe",
    "$env:ProgramFiles\Google\Chrome\Application\chrome.exe",
    "${env:ProgramFiles(x86)}\Google\Chrome\Application\chrome.exe",
    "$env:LOCALAPPDATA\Google\Chrome\Application\chrome.exe"
)
$BROWSER = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if ($BROWSER) {
    # Perfil propio: la ventana es independiente del navegador normal y tiene su propio icono en la barra de tareas
    $PROFILE_DIR = "$WORKSPACE\work\app_profile"
    $WIN_STATE_FILE = "$WORKSPACE\work\window_state.json"
    $browserArgs = @("--app=$URL", "--user-data-dir=`"$PROFILE_DIR`"")
    $winSizeArg = "--window-size=1400,900"
    $winPosArg = $null
    if (Test-Path $WIN_STATE_FILE) {
        try {
            $winState = Get-Content -Path $WIN_STATE_FILE -Raw -Encoding UTF8 | ConvertFrom-Json
            if ($winState -and $winState.maximized -eq $true) {
                $winSizeArg = "--start-maximized"
            } elseif ($winState -and [int]$winState.width -ge 480 -and [int]$winState.height -ge 360) {
                $winSizeArg = "--window-size=$([int]$winState.width),$([int]$winState.height)"
                if ($null -ne $winState.x -and $null -ne $winState.y) {
                    $winPosArg = "--window-position=$([int]$winState.x),$([int]$winState.y)"
                }
            }
        } catch {}
    }
    $browserArgs += $winSizeArg
    if ($winPosArg) { $browserArgs += $winPosArg }
    $browserArgs += @("--no-first-run", "--no-default-browser-check")
    Start-Process -FilePath $BROWSER -ArgumentList $browserArgs
} else {
    Start-Process $URL
}

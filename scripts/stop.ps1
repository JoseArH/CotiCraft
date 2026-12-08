# CotiCraft - Script de detencion
$ErrorActionPreference = "Continue"
Write-Host "Deteniendo servidor CotiCraft (puerto 8000)..." -ForegroundColor Yellow

$conns = Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue
if ($conns) {
    try {
        Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/api/server/stop" -TimeoutSec 2 | Out-Null
        Start-Sleep -Milliseconds 800
    } catch {
        # Si el endpoint no responde, se forzará el cierre por PID abajo
    }
    $conns = Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue
}

if ($conns) {
    foreach ($c in $conns) {
        $procId = $c.OwningProcess
        Write-Host "  Deteniendo proceso PID $procId en puerto 8000..." -ForegroundColor Gray
        Stop-Process -Id $procId -Force -ErrorAction SilentlyContinue
    }
    Write-Host "CotiCraft detenido correctamente." -ForegroundColor Green
} else {
    Write-Host "CotiCraft detenido correctamente." -ForegroundColor Green
}
Start-Sleep -Seconds 2

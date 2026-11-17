# Anti-Lector v1 - Script de detencion
$ErrorActionPreference = "Continue"
Write-Host "Deteniendo servidor Anti-Lector (puerto 8000)..." -ForegroundColor Yellow

$conns = Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue
if ($conns) {
    foreach ($c in $conns) {
        $procId = $c.OwningProcess
        Write-Host "  Deteniendo proceso PID $procId en puerto 8000..." -ForegroundColor Gray
        Stop-Process -Id $procId -Force -ErrorAction SilentlyContinue
    }
    Write-Host "Anti-Lector detenido correctamente." -ForegroundColor Green
} else {
    Write-Host "No se encontro servidor Anti-Lector activo en el puerto 8000." -ForegroundColor Gray
}
Start-Sleep -Seconds 2

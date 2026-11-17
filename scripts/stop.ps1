# Anti-Lector v1 - Script de detencion
Write-Host "Deteniendo Anti-Lector..." -ForegroundColor Yellow
$procs = Get-Process -Name "python" -ErrorAction SilentlyContinue | Where-Object {
    $_.MainWindowTitle -eq "" -or $_.CommandLine -like "*uvicorn*"
}
if ($procs) {
    $procs | ForEach-Object {
        Write-Host "  Deteniendo PID $($_.Id)..." -ForegroundColor Gray
        Stop-Process -Id $_.Id -Force -ErrorAction SilentlyContinue
    }
    Write-Host "Anti-Lector detenido." -ForegroundColor Green
} else {
    # Buscar por puerto
    $conn = Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue
    if ($conn) {
        $pid = $conn.OwningProcess
        Write-Host "  Deteniendo proceso PID $pid en puerto 8000..." -ForegroundColor Gray
        Stop-Process -Id $pid -Force -ErrorAction SilentlyContinue
        Write-Host "Anti-Lector detenido." -ForegroundColor Green
    } else {
        Write-Host "No se encontro Anti-Lector corriendo." -ForegroundColor Gray
    }
}
Start-Sleep 1

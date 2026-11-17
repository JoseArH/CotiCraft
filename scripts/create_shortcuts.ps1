# Crea los accesos directos (.lnk) en el Escritorio para Anti-Lector
$WORKSPACE = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$Desktop = [System.Environment]::GetFolderPath("Desktop")
$WshShell = New-Object -ComObject WScript.Shell
$PS = "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe"
$ICON_LAUNCH = "$env:SystemRoot\System32\imageres.dll,109"
$ICON_STOP   = "$env:SystemRoot\System32\imageres.dll,99"

# --- Acceso directo: Lanzar Anti-Lector ---
$shortcutLaunch = $WshShell.CreateShortcut("$Desktop\Lanzar Anti-Lector.lnk")
$shortcutLaunch.TargetPath       = $PS
$shortcutLaunch.Arguments        = "-NoProfile -ExecutionPolicy Bypass -File `"$WORKSPACE\scripts\launch.ps1`""
$shortcutLaunch.WorkingDirectory = $WORKSPACE
$shortcutLaunch.WindowStyle      = 1
$shortcutLaunch.IconLocation     = $ICON_LAUNCH
$shortcutLaunch.Description      = "Iniciar Anti-Lector (convierte planos a 3D)"
$shortcutLaunch.Save()

# --- Acceso directo: Detener Anti-Lector ---
$shortcutStop = $WshShell.CreateShortcut("$Desktop\Detener Anti-Lector.lnk")
$shortcutStop.TargetPath       = $PS
$shortcutStop.Arguments        = "-NoProfile -ExecutionPolicy Bypass -File `"$WORKSPACE\scripts\stop.ps1`""
$shortcutStop.WorkingDirectory = $WORKSPACE
$shortcutStop.WindowStyle      = 1
$shortcutStop.IconLocation     = $ICON_STOP
$shortcutStop.Description      = "Detener servidor Anti-Lector"
$shortcutStop.Save()

Write-Host ""
Write-Host "Accesos directos creados en el Escritorio:" -ForegroundColor Green
Write-Host "  - Lanzar Anti-Lector.lnk" -ForegroundColor Cyan
Write-Host "  - Detener Anti-Lector.lnk" -ForegroundColor Cyan
Write-Host ""
Write-Host "Doble clic en 'Lanzar Anti-Lector' para iniciar la aplicacion." -ForegroundColor Green

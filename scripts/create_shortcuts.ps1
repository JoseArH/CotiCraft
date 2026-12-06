# Crea los accesos directos (.lnk) en el Escritorio para CotiCraft
$WORKSPACE = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$Desktop = [System.Environment]::GetFolderPath("Desktop")
$WshShell = New-Object -ComObject WScript.Shell
$PS = "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe"

$icoLaunch = Join-Path $WORKSPACE "assets\coticraft.ico"
if (!(Test-Path $icoLaunch)) { $icoLaunch = "$env:SystemRoot\System32\imageres.dll,109" }
$icoStop = Join-Path $WORKSPACE "assets\coticraft_stop.ico"
if (!(Test-Path $icoStop)) { $icoStop = "$env:SystemRoot\System32\imageres.dll,99" }

# --- Acceso directo: CotiCraft ---
$shortcutLaunch = $WshShell.CreateShortcut("$Desktop\CotiCraft.lnk")
$shortcutLaunch.TargetPath       = $PS
$shortcutLaunch.Arguments        = "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$WORKSPACE\scripts\launch.ps1`""
$shortcutLaunch.WorkingDirectory = $WORKSPACE
$shortcutLaunch.WindowStyle      = 7
$shortcutLaunch.IconLocation     = $icoLaunch
$shortcutLaunch.Description      = "Iniciar CotiCraft (planos tecnicos a modelos 3D en SolidCraft)"
$shortcutLaunch.Save()

# --- Acceso directo: Detener CotiCraft ---
$shortcutStop = $WshShell.CreateShortcut("$Desktop\Detener CotiCraft.lnk")
$shortcutStop.TargetPath       = $PS
$shortcutStop.Arguments        = "-NoProfile -ExecutionPolicy Bypass -File `"$WORKSPACE\scripts\stop.ps1`""
$shortcutStop.WorkingDirectory = $WORKSPACE
$shortcutStop.WindowStyle      = 1
$shortcutStop.IconLocation     = $icoStop
$shortcutStop.Description      = "Detener servidor CotiCraft"
$shortcutStop.Save()

Write-Host ""
Write-Host "Accesos directos creados en el Escritorio:" -ForegroundColor Green
Write-Host "  - CotiCraft.lnk" -ForegroundColor Cyan
Write-Host "  - Detener CotiCraft.lnk" -ForegroundColor Cyan

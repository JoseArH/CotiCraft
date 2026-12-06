# CotiCraft - Asistente para validar secretos y publicar nueva version en GitHub
param(
    [string]$Version = "",
    [string]$CommitMessage = ""
)

$ErrorActionPreference = "Stop"
$WORKSPACE = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $WORKSPACE

$VENV_PY = Join-Path $WORKSPACE ".venv\Scripts\python.exe"
if (!(Test-Path $VENV_PY)) { $VENV_PY = "python" }

Write-Host "=====================================================" -ForegroundColor Cyan
Write-Host "  CotiCraft - Publicacion Segura en GitHub" -ForegroundColor Cyan
Write-Host "=====================================================" -ForegroundColor Cyan
Write-Host ""

# 1. Auditoria obligatoria de secretos antes de tocar Git
Write-Host "[1/6] Verificando que no existan API keys ni archivos .env en Git..." -ForegroundColor Yellow
& $VENV_PY (Join-Path $WORKSPACE "scripts\check_secrets.py")
if ($LASTEXITCODE -ne 0) {
    Write-Host "[ABORTADO] Corrige las alertas de seguridad antes de subir a GitHub." -ForegroundColor Red
    exit 1
}

# 2. Verificar identidad Git local (evitar autor legacy de Anti-Lector)
$gitUser = (& git config user.name 2>$null)
$gitEmail = (& git config user.email 2>$null)
if ([string]::IsNullOrWhiteSpace($gitUser) -or $gitUser -eq "Anti-Lector Architect") {
    Write-Host "[2/6] Configurando autor de commits en Git..." -ForegroundColor Yellow
    $inpName = Read-Host "Nombre de autor Git [Enter para JoseArH]"
    $gitUser = if ([string]::IsNullOrWhiteSpace($inpName)) { "JoseArH" } else { $inpName.Trim() }
    & git config user.name $gitUser
}
if ([string]::IsNullOrWhiteSpace($gitEmail) -or $gitEmail -eq "architect@anti-lector.local") {
    $defaultMail = "JoseArH@users.noreply.github.com"
    $inpMail = Read-Host "Email de autor Git [Enter para $defaultMail]"
    $gitEmail = if ([string]::IsNullOrWhiteSpace($inpMail)) { $defaultMail } else { $inpMail.Trim() }
    & git config user.email $gitEmail
}

# 3. Determinar version
$curVer = "1.0.0"
$verPath = Join-Path $WORKSPACE "VERSION"
if (Test-Path $verPath) {
    $curVer = (Get-Content $verPath -Raw).Trim().TrimStart("v", "V")
}
if ([string]::IsNullOrWhiteSpace($Version)) {
    $inp = Read-Host "Version a publicar (actual: $curVer) [Enter para $curVer]"
    $Version = if ([string]::IsNullOrWhiteSpace($inp)) { $curVer } else { $inp.Trim().TrimStart("v", "V") }
}

Set-Content -Path $verPath -Value "$Version`n" -Encoding UTF8 -NoNewline
$pyproj = Join-Path $WORKSPACE "pyproject.toml"
if (Test-Path $pyproj) {
    $txt = Get-Content $pyproj -Raw -Encoding UTF8
    $txt = [regex]::Replace($txt, '(?m)^version\s*=\s*"[^"]*"', "version = `"$Version`"")
    Set-Content -Path $pyproj -Value $txt -Encoding UTF8 -NoNewline
}

# 4. Asegurar rama main y remoto origin hacia JoseArH/CotiCraft
$curBranch = (& git rev-parse --abbrev-ref HEAD).Trim()
if ($curBranch -ne "main") {
    Write-Host "[3/6] Cambiando rama actual ($curBranch) a main..." -ForegroundColor Yellow
    & git branch -M main
}

$targetRemote = "https://github.com/JoseArH/CotiCraft.git"
$originUrl = (& git remote get-url origin 2>$null)
if (-not $originUrl) {
    & git remote add origin $targetRemote
    Write-Host "      Remoto origin agregado: $targetRemote" -ForegroundColor Gray
} elseif ($originUrl.Trim() -ne $targetRemote) {
    & git remote set-url origin $targetRemote
    Write-Host "      Remoto origin actualizado a: $targetRemote" -ForegroundColor Gray
}

# 5. Commit y verificacion post-stage
if ([string]::IsNullOrWhiteSpace($CommitMessage)) {
    $CommitMessage = "Release CotiCraft v$Version"
}

Write-Host "[4/6] Preparando commit '$CommitMessage'..." -ForegroundColor Yellow
& git add -A
& $VENV_PY (Join-Path $WORKSPACE "scripts\check_secrets.py")
if ($LASTEXITCODE -ne 0) {
    & git reset
    Write-Host "[ABORTADO] Se detecto un secreto tras git add. Staging revertido." -ForegroundColor Red
    exit 1
}

$staged = (& git diff --cached --name-only)
if ($staged) {
    & git commit -m $CommitMessage
    if ($LASTEXITCODE -ne 0) { exit 1 }
} else {
    Write-Host "      Sin cambios pendientes para commit." -ForegroundColor Gray
}

# 6. Tag y push
$tagName = "v$Version"
$tagExists = (& git tag -l $tagName)
if (-not $tagExists) {
    & git tag -a $tagName -m "CotiCraft $tagName"
}

Write-Host "[5/6] Subiendo rama main y tag $tagName a GitHub..." -ForegroundColor Yellow
& git push -u origin main
if ($LASTEXITCODE -ne 0) { exit 1 }
& git push origin $tagName
if ($LASTEXITCODE -ne 0) { exit 1 }

Write-Host ""
Write-Host "[6/6] Publicacion completada!" -ForegroundColor Green
Write-Host "      GitHub Actions compilara automaticamente CotiCraft-Setup.exe en Releases." -ForegroundColor Cyan

# CotiCraft - Exportar archivo .env consolidado del autor (USO PRIVADO)
param(
    [string]$OutputPath = ""
)

$ErrorActionPreference = "Stop"
$WORKSPACE = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$VENV_PY = Join-Path $WORKSPACE ".venv\Scripts\python.exe"
if (!(Test-Path $VENV_PY)) { $VENV_PY = "python" }

if ([string]::IsNullOrWhiteSpace($OutputPath)) {
    $Desktop = [System.Environment]::GetFolderPath("Desktop")
    $OutputPath = Join-Path $Desktop "CotiCraft-claves.env"
}

$ResolvedOut = [System.IO.Path]::GetFullPath($OutputPath)
$ResolvedWs = [System.IO.Path]::GetFullPath($WORKSPACE)
if ($ResolvedOut.StartsWith($ResolvedWs, [System.StringComparison]::OrdinalIgnoreCase)) {
    Write-Host "[ADVERTENCIA] Se recomienda guardar el archivo fuera de la carpeta del repositorio." -ForegroundColor Yellow
}

$pyScript = @'
import json
import sys
from pathlib import Path
from dotenv import dotenv_values

ws = Path(sys.argv[1])
out_path = Path(sys.argv[2])

env_file = ws / ".env"
example_file = ws / ".env.example"
prov_file = ws / "config" / "ai_providers.json"

merged = {}
if example_file.exists():
    for k, v in dotenv_values(example_file).items():
        if k:
            merged[k] = "" if v is None else str(v)

if env_file.exists():
    for k, v in dotenv_values(env_file).items():
        if k and v is not None and str(v).strip() != "":
            merged[k] = str(v).strip()

prov_map = {
    "gemini": "GEMINI_API_KEY",
    "gemini_paid": "GEMINI_PAID_API_KEY",
    "sensenova": "SENSENOVA_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "mistral": "MISTRAL_API_KEY",
    "deepseek_api_2": "DEEPSEEK_API_KEY",
    "xiaomi_mimo": "XIAOMI_MIMO_API_KEY",
    "minimax": "MINIMAX_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
}

if prov_file.exists():
    try:
        pdata = json.loads(prov_file.read_text(encoding="utf-8"))
        for p in pdata.get("providers", []):
            pid = p.get("id")
            key = str(p.get("api_key") or "").strip()
            if pid in prov_map and key:
                merged[prov_map[pid]] = key
    except Exception:
        pass

lines = [
    "# ==============================================================================",
    "# COTICRAFT - ARCHIVO PRIVADO DE CLAVES DEL AUTOR (NO SUBIR A GITHUB)",
    "# Importar desde CotiCraft -> APIs y Modelos -> Importar archivo .env",
    "# ==============================================================================",
    "",
]
for k, v in merged.items():
    lines.append(f"{k}={v}")

out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
non_empty = sum(1 for k in prov_map.values() if merged.get(k, "").strip())
print(f"Exportado: {out_path} ({non_empty} API keys incluidas)")
'@

$tmpPy = Join-Path $env:TEMP "coticraft_export_env.py"
$pyScript | Set-Content -Path $tmpPy -Encoding UTF8
try {
    & $VENV_PY $tmpPy $WORKSPACE $ResolvedOut
    if ($LASTEXITCODE -ne 0) { exit 1 }
} finally {
    Remove-Item $tmpPy -Force -ErrorAction SilentlyContinue
}

Write-Host ""
Write-Host "[SEGURIDAD] Este archivo contiene tus API keys reales." -ForegroundColor Red
Write-Host "Compartelo SOLO de forma privada con personas autorizadas y NUNCA lo subas a GitHub." -ForegroundColor Red

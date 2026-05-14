# Run from repo root:  .\scripts\verify-deploy.ps1
# Or:  powershell -ExecutionPolicy Bypass -File scripts\verify-deploy.ps1
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot

Write-Host '== Frontend: npm ci + production build ==' -ForegroundColor Cyan
Push-Location (Join-Path $Root 'Frontendd')
try {
  npm ci
  npm run build
} finally {
  Pop-Location
}

Write-Host '== Backend: Python compile check (Backend\src) ==' -ForegroundColor Cyan
$PySrc = Join-Path $Root 'Backend\src'
if (-not (Test-Path $PySrc)) { throw "Missing $PySrc" }
Push-Location $PySrc
try {
  & python -m compileall -q .
  if ($LASTEXITCODE -ne 0) { throw "python compileall failed with exit code $LASTEXITCODE" }
} finally {
  Pop-Location
}

Write-Host ''
Write-Host 'Preflight OK. Next: cd deploy && docker compose build' -ForegroundColor Green

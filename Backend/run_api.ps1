# Start HTTP API for the Next.js frontend (from repo root: .\Backend\run_api.ps1)
# Match Frontendd DEFAULT_SDA_BACKEND_URL + SDA_BACKEND_URL — see Frontendd/src/config/sdaBackend.ts
$API_PORT = 8001
Set-Location $PSScriptRoot\src
Write-Host "API: http://127.0.0.1:${API_PORT}  (health: /health, query: POST /query)"
uvicorn api_server:app --reload --host 127.0.0.1 --port $API_PORT

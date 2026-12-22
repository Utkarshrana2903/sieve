$ErrorActionPreference = "Stop"

$Root = if ($PSScriptRoot) { $PSScriptRoot } else { (Get-Location).Path }
$Uvicorn = Join-Path $Root ".venv\Scripts\uvicorn.exe"
$FrontendDir = Join-Path $Root "frontend"

if (-not (Test-Path $Uvicorn)) {
    Write-Error "Could not find $Uvicorn. Make sure your .venv is set up in $Root."
    exit 1
}

if (-not (Test-Path $FrontendDir)) {
    Write-Error "Could not find frontend directory at $FrontendDir."
    exit 1
}

Write-Host "Starting Sieve stack from $Root..." -ForegroundColor Cyan

# 1. ML-32M Inference Engine (:8001)
$engineCmd = @"
`$Host.UI.RawUI.WindowTitle = 'Sieve Engine (:8001 - ML-32M)'
Set-Location '$Root'
`$env:SIEVE_CATALOG_MODE = 'ml32m'
& '$Uvicorn' engine.main:app --host 127.0.0.1 --port 8001
"@
Start-Process powershell -ArgumentList "-NoExit", "-Command", $engineCmd

# 2. Platform Backend (:8000)
$backendCmd = @"
`$Host.UI.RawUI.WindowTitle = 'Sieve Backend (:8000)'
Set-Location '$Root'
& '$Uvicorn' backend.main:app --host 127.0.0.1 --port 8000
"@
Start-Process powershell -ArgumentList "-NoExit", "-Command", $backendCmd

# 3. Frontend Dev Server (:5173)
$frontendCmd = @"
`$Host.UI.RawUI.WindowTitle = 'Sieve Frontend (:5173)'
Set-Location '$FrontendDir'
npm run dev
"@
Start-Process powershell -ArgumentList "-NoExit", "-Command", $frontendCmd

# Wait for the ML-32M engine to finish loading indexes (up to 45s) before opening the browser
Write-Host "Waiting for ML-32M engine (:8001) to finish loading indexes..." -ForegroundColor Yellow
$ready = $false
for ($i = 0; $i -lt 45; $i++) {
    try {
        $resp = Invoke-RestMethod -Uri "http://127.0.0.1:8001/v1/health" -TimeoutSec 2
        if ($resp.status -eq "ok") {
            $ready = $true
            break
        }
    } catch {
        Start-Sleep -Seconds 1
    }
}

if ($ready) {
    Write-Host "Engine ready! Opening http://localhost:5173" -ForegroundColor Green
} else {
    Write-Host "Engine is still warming up, opening http://localhost:5173 anyway..." -ForegroundColor DarkYellow
}

Start-Process "http://localhost:5173"

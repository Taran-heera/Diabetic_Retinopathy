$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (-not (Test-Path .\.venv\Scripts\python.exe)) {
    throw "Run .\setup.ps1 first."
}

# A previous backend still holding port 8000 is the most common start-up error
# ("address already in use"). Explain it instead of failing cryptically.
$busy = Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
if ($busy) {
    $owner = Get-CimInstance Win32_Process -Filter "ProcessId=$($busy.OwningProcess)" -ErrorAction SilentlyContinue
    Write-Host "Port 8000 is already in use by PID $($busy.OwningProcess): $($owner.CommandLine)" -ForegroundColor Yellow
    if ($owner.CommandLine -match "uvicorn") {
        Write-Host "That is an older backend. Stop it with:  Stop-Process -Id $($busy.OwningProcess) -Force" -ForegroundColor Yellow
        Write-Host "(also stop its parent .venv python if it restarts), then run .\start_backend.ps1 again."
    }
    exit 1
}

# Watches backend/ and dr_pipeline/ for code changes. A newly trained model in models/
# is picked up automatically by the API (gated hot-swap) - no restart needed.
& .\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload --reload-dir backend --reload-dir dr_pipeline --host 127.0.0.1 --port 8000

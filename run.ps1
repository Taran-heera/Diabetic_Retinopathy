# One-command local launcher for the DR screening app (FastAPI backend + Vite/React frontend).
#
#   .\run.ps1                 set up anything missing, start both servers, open the browser
#   .\run.ps1 -BackendOnly    only the API on http://127.0.0.1:8000
#   .\run.ps1 -NoBrowser      don't open the browser
#
# Each server runs in its own PowerShell window; close those windows (or press Ctrl+C in them) to stop.
param(
    [switch]$BackendOnly,
    [switch]$NoBrowser,
    [int]$BackendPort = 8000,
    [int]$FrontendPort = 5173
)

$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
Set-Location $Root
$VenvPython = Join-Path $Root ".venv\Scripts\python.exe"
$ToolsDir = Join-Path $Root ".tools"

function Write-Step($message) { Write-Host "==> $message" -ForegroundColor Cyan }

# ---------------------------------------------------------------- 1. Python environment
if (-not (Test-Path $VenvPython)) {
    Write-Step "Creating Python virtual environment (.venv)"
    $python = if (Get-Command py -ErrorAction SilentlyContinue) { "py" } elseif (Get-Command python -ErrorAction SilentlyContinue) { "python" } else { $null }
    if (-not $python) { throw "Python 3.10+ is required. Install it from https://www.python.org/downloads/ and rerun." }
    & $python -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw "Could not create the virtual environment." }
}

& $VenvPython -c "import fastapi, uvicorn, multipart, yaml, PIL, numpy, torch, torchvision, reportlab, cv2, sklearn, timm" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Step "Installing backend dependencies (first run can take several minutes)"
    & $VenvPython -m pip install --upgrade pip
    & $VenvPython -m pip install -r backend\requirements.txt
    if ($LASTEXITCODE -ne 0) { throw "pip install failed." }
}

# ---------------------------------------------------------------- 2. Node.js (system install, or a portable copy in .tools)
function Get-NpmPath {
    $cmd = Get-Command npm.cmd -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $portable = Get-ChildItem -Path $ToolsDir -Filter npm.cmd -Recurse -Depth 2 -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($portable) { return $portable.FullName }
    return $null
}

if (-not $BackendOnly) {
    $Npm = Get-NpmPath
    if (-not $Npm) {
        Write-Step "Node.js not found - downloading a portable Node.js LTS into .tools\"
        $ProgressPreference = "SilentlyContinue"
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        $lts = (Invoke-RestMethod "https://nodejs.org/dist/index.json") | Where-Object { $_.lts } | Select-Object -First 1
        $name = "node-$($lts.version)-win-x64"
        $zip = Join-Path $env:TEMP "$name.zip"
        Invoke-WebRequest "https://nodejs.org/dist/$($lts.version)/$name.zip" -OutFile $zip
        New-Item -ItemType Directory -Force $ToolsDir | Out-Null
        Expand-Archive $zip -DestinationPath $ToolsDir -Force
        Remove-Item $zip
        $Npm = Get-NpmPath
        if (-not $Npm) { throw "Node.js download failed. Install Node.js LTS from https://nodejs.org and rerun." }
    }
    $NodeDir = Split-Path $Npm
    $env:Path = "$NodeDir;$env:Path"

    if (-not (Test-Path "frontend\node_modules\.bin\vite.cmd")) {
        Write-Step "Installing frontend dependencies (npm install)"
        Push-Location frontend
        try { & $Npm install; if ($LASTEXITCODE -ne 0) { throw "npm install failed." } }
        finally { Pop-Location }
    }
}

# ---------------------------------------------------------------- 3. Start servers
function Test-PortInUse($port) {
    return [bool](Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue)
}

$ApiUrl = "http://127.0.0.1:$BackendPort"
if (Test-PortInUse $BackendPort) {
    Write-Host "Port $BackendPort is already in use - assuming the backend is already running." -ForegroundColor Yellow
} else {
    Write-Step "Starting backend on $ApiUrl"
    $backendCmd = "Set-Location '$Root'; `$Host.UI.RawUI.WindowTitle = 'DR backend :$BackendPort'; & '$VenvPython' -m uvicorn backend.app.main:app --reload --reload-dir backend --host 127.0.0.1 --port $BackendPort"
    Start-Process powershell -ArgumentList "-NoExit", "-ExecutionPolicy", "Bypass", "-Command", $backendCmd | Out-Null
}

Write-Step "Waiting for the backend to load the model"
$healthy = $false
for ($i = 0; $i -lt 90; $i++) {
    try { $health = Invoke-RestMethod "$ApiUrl/health" -TimeoutSec 2; $healthy = $true; break } catch { Start-Sleep -Seconds 2 }
}
if ($healthy) {
    Write-Host "    Backend OK - model: $($health.model) on $($health.device)" -ForegroundColor Green
} else {
    Write-Host "    Backend did not answer within 3 minutes - check the backend window for errors." -ForegroundColor Yellow
}

if ($BackendOnly) { Write-Host "API docs: $ApiUrl/docs"; return }

$AppUrl = "http://localhost:$FrontendPort"
if (Test-PortInUse $FrontendPort) {
    Write-Host "Port $FrontendPort is already in use - assuming the frontend is already running." -ForegroundColor Yellow
} else {
    Write-Step "Starting frontend on $AppUrl"
    $frontendCmd = "Set-Location '$Root\frontend'; `$Host.UI.RawUI.WindowTitle = 'DR frontend :$FrontendPort'; `$env:Path = '$NodeDir;' + `$env:Path; `$env:VITE_API_URL = '$ApiUrl'; & '$Npm' run dev -- --port $FrontendPort --strictPort"
    Start-Process powershell -ArgumentList "-NoExit", "-ExecutionPolicy", "Bypass", "-Command", $frontendCmd | Out-Null
    for ($i = 0; $i -lt 30 -and -not (Test-PortInUse $FrontendPort); $i++) { Start-Sleep -Seconds 1 }
}

Write-Host ""
Write-Host "App:      $AppUrl" -ForegroundColor Green
Write-Host "API:      $ApiUrl   (docs: $ApiUrl/docs)" -ForegroundColor Green
Write-Host "Stop:     close the 'DR backend' and 'DR frontend' windows."
if (-not $NoBrowser) { Start-Process $AppUrl }

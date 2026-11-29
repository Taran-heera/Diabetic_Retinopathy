$ErrorActionPreference = "Stop"
if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
    throw "Install Node.js LTS so npm is available, then rerun this script."
}
Push-Location frontend
try {
    if (-not (Test-Path node_modules)) { npm install }
    npm run dev
}
finally {
    Pop-Location
}

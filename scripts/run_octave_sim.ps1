# Runs the MATLAB simulation code in GNU Octave (no MATLAB licence needed):
#   1. unit checks + MATLAB-vs-Python cross-validation
#   2. staffing sweep -> simulation/results/staffing_sweep.csv and .png
# Usage:  .\scripts\run_octave_sim.ps1  [-OctaveRoot <folder containing mingw64>]
param([string]$OctaveRoot = "$env:LOCALAPPDATA\octave-portable\octave-11.3.0-w64")
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
$bin = Join-Path $OctaveRoot "mingw64\bin"
if (-not (Test-Path "$bin\octave-cli.exe")) {
    throw "Octave not found at $OctaveRoot. Download the portable zip from https://ftpmirror.gnu.org/octave/windows/ and extract it there."
}
$env:PATH = "$bin;$env:PATH"
$env:QT_PLUGIN_PATH = Join-Path $OctaveRoot "mingw64\qt6\plugins"
# Octave's Ghostscript/temp handling breaks on paths with spaces; use a plain temp folder.
$tmp = "C:\Users\Public\octtmp"
New-Item -ItemType Directory -Force $tmp | Out-Null
$env:TEMP = $tmp; $env:TMP = $tmp

Write-Host "== Unit checks and cross-validation ==" -ForegroundColor Cyan
& "$bin\octave-cli.exe" --norc --eval "run('simulation/tests/run_octave_checks.m')"
$checks = $LASTEXITCODE

Write-Host "`n== Staffing sweep (chart needs the Qt toolkit, so this uses octave-gui headless) ==" -ForegroundColor Cyan
$log = Join-Path $tmp "sweep.log"
$p = Start-Process -FilePath "$bin\octave-gui.exe" -WindowStyle Hidden -PassThru -WorkingDirectory $root `
    -RedirectStandardOutput $log -RedirectStandardError "$log.err" -ArgumentList @(
        '--no-gui', '--norc', '--eval',
        '"graphics_toolkit(''qt''); set(0,''defaultfigurevisible'',''off''); addpath(''simulation''); sweep_staffing(''UseModelRates'', true); exit(0)"')
$p.WaitForExit()
Get-Content $log
Get-Content "$log.err" | Where-Object { $_ -notmatch "discouraged|not actively maintained|limitations|qt toolkit is recommended|^\s*$" }

if ($checks -ne 0) { Write-Host "`nChecks FAILED" -ForegroundColor Red; exit 1 }
Write-Host "`nDone. Results in simulation\results\" -ForegroundColor Green

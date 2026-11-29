# Ask a running training job to checkpoint and stop. Resume with .\train_models.ps1
param([string]$Run = "retinagrade_b3")
$runDir = Join-Path (Split-Path $PSScriptRoot -Parent) "runs\$Run"
if (-not (Test-Path $runDir)) { throw "No run directory: $runDir" }
New-Item -ItemType File -Force (Join-Path $runDir "PAUSE") | Out-Null
Write-Host "Pause requested. The trainer will save a checkpoint after its current step (usually < 5 s)."
Write-Host "Resume any time with: .\train_models.ps1 -Background"

# Print training progress from runs\<run>\status.json
param([string]$Run = "retinagrade_b3")
$statusFile = Join-Path (Split-Path $PSScriptRoot -Parent) "runs\$Run\status.json"
if (-not (Test-Path $statusFile)) { Write-Host "No status yet for run '$Run'."; exit 0 }
$s = Get-Content $statusFile -Raw | ConvertFrom-Json
$age = [int]([DateTimeOffset]::UtcNow.ToUnixTimeSeconds() - $s.heartbeat)
$alive = if ($s.phase -eq "training" -and $age -gt 180) { "stalled/stopped (no heartbeat for $age s)" } else { $s.phase }
"{0,-14} {1}" -f "State:", $alive
"{0,-14} {1} / {2}" -f "Epoch:", $s.epoch, $s.epochs
"{0,-14} {1:P1}  (step {2}/{3})" -f "Progress:", $s.progress, $s.global_step, $s.total_steps
"{0,-14} {1} img/s" -f "Throughput:", $s.images_per_second
if ($s.eta_seconds) { "{0,-14} {1:N1} h" -f "ETA:", ($s.eta_seconds / 3600) }
"{0,-14} {1:N4}" -f "Best val QWK:", $s.best_qwk
foreach ($h in $s.history) { "  epoch {0,2}: QWK {1:N4}  acc {2:N4}  refAUC {3:N4}" -f $h.epoch, $h.qwk, $h.accuracy, $h.referable_auc }

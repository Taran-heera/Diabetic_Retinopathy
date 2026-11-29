# Start OR resume RetinaGrade-B3 training on the RTX 4050.
# Safe to run repeatedly: if runs\<run>\last.pt exists, training continues
# from the exact batch where it was paused.
#
#   .\train_models.ps1                  # start / resume in this console (Ctrl+C = pause)
#   .\train_models.ps1 -Background      # start / resume detached, logs to runs\<run>\train.log
#   .\scripts\pause_training.ps1        # pause a running job (checkpoint + exit)
#   .\scripts\training_status.ps1       # show progress
param(
    [string]$Run = "retinagrade_b3",
    [int]$Epochs = 16,
    [int]$BatchSize = 16,
    [int]$Workers = 3,
    [switch]$Background,
    [switch]$Fresh
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

# The CUDA build of PyTorch lives in the system Python 3.12 (py launcher).
$python = "py"
& $python -3.12 -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"
if ($LASTEXITCODE -ne 0) { throw "CUDA PyTorch not found for 'py -3.12'. Install: py -3.12 -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126" }

if (-not (Test-Path "data\cache\manifest_384.csv")) {
    Write-Host "Building preprocessed image cache (one-time, resumable)..."
    & $python -3.12 -m dr_pipeline.build_cache --workers 12
    if ($LASTEXITCODE -ne 0) { throw "Cache build failed." }
}

$runDir = "runs\$Run"
New-Item -ItemType Directory -Force $runDir | Out-Null
$trainArgs = @("-3.12", "-m", "dr_pipeline.train", "--run", $Run, "--epochs", $Epochs, "--batch-size", $BatchSize, "--workers", $Workers)
if ($Fresh) { $trainArgs += "--fresh" }
if (Test-Path "$runDir\last.pt") { Write-Host "Resuming from $runDir\last.pt" } else { Write-Host "Starting a new run: $Run" }

if ($Background) {
    # Supervisor restarts the trainer automatically after a crash (resumes from checkpoint).
    Remove-Item "$runDir\NO_RESTART" -ErrorAction SilentlyContinue
    $supervisor = Join-Path $PSScriptRoot "scripts\train_supervisor.ps1"
    $quoted = ($trainArgs | ForEach-Object { "'$_'" }) -join ","
    $process = Start-Process -FilePath "powershell" -WindowStyle Hidden -PassThru -WorkingDirectory $PSScriptRoot `
        -ArgumentList @("-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", "& '$supervisor' -Run '$Run' -TrainArgs @($quoted)")
    Write-Host "Training running in background with auto-restart (supervisor PID $($process.Id))."
    Write-Host "Live log: $runDir\train.out.<n>.log | history: $runDir\supervisor.log"
} else {
    & $python @trainArgs
}

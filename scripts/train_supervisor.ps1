# Keeps training alive: if the trainer crashes (e.g. Windows out-of-memory error 1455,
# driver reset), it waits briefly and resumes from the last checkpoint.
# A graceful pause or a completed run exits with code 0 and stops the loop.
param(
    [string]$Run = "retinagrade_b3",
    [string[]]$TrainArgs,
    [int]$MaxRestarts = 20
)
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
$runDir = Join-Path $root "runs\$Run"
$env:PYTHONUNBUFFERED = "1"
for ($attempt = 0; $attempt -le $MaxRestarts; $attempt++) {
    $stamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Add-Content "$runDir\supervisor.log" "$stamp start attempt $attempt"
    $p = Start-Process -FilePath "py" -ArgumentList $TrainArgs -WorkingDirectory $root -NoNewWindow -PassThru `
        -RedirectStandardOutput "$runDir\train.out.$attempt.log" -RedirectStandardError "$runDir\train.err.$attempt.log"
    $null = $p.Handle   # cache the handle so ExitCode is populated after exit
    $p.WaitForExit()
    Get-Content "$runDir\train.out.$attempt.log" | Add-Content "$runDir\train.log"
    $stamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Add-Content "$runDir\supervisor.log" "$stamp exit code $($p.ExitCode)"
    if ($p.ExitCode -eq 0) { break }            # paused or finished
    if (Test-Path "$runDir\NO_RESTART") { break }
    Start-Sleep -Seconds 45                     # let memory settle, then resume
}

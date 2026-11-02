# One leased gateway session: lease -> HIP core (default pipe) -> route check -> gateway -> runner -> teardown.
#
# This is how the Z-094 hybrid ratification runs are done (and how the 2026-10-29 rehearsal was done). Everything
# is released in the finally block; nothing here edits a repository file. Needs the ROCm interpreter (ZETHUS_PYTHON,
# default backend\.venv\Scripts\python.exe) and a built HIP core (native\tools\build.ps1 -Preset
# windows-msvc-hip-release); do not rebuild the HIP core while this runs (the exe is locked).
#
#   rehearsal (labelled, with the stand-in pre-stage):   session.ps1 -Tag z094_rehearsal -WithShim -CancelAt denoise:3
#   official (the product only, no shim):                session.ps1 -Tag z094_phase2_exit -CompleteTag z094_phase2_exit `
#                                                                    -CancelTag z094_phase2_exit_cancel -CancelAt denoise:3
# An official run is valid only if its gateway.log has NO "[rehearsal-shim]" line; the script prints that count.
param(
    [string]$Tag = "z094_rehearsal",
    [string]$CompleteTag = "",       # the completion runner's --tag (default: <Tag>_complete)
    [string]$CancelTag = "",         # the cancel runner's --tag (default: <Tag>_cancel)
    [string]$CancelAt = "",          # e.g. denoise:3 ; empty = skip the cancel leg
    [switch]$WithShim,               # inject the pre-stage rehearsal shim into the gateway and worker
    [switch]$NoCompletion,           # skip the completion run (cancel leg only)
    [string]$BinDir = "",            # the bin directory of the core build to serve (default: the shared HIP release tree); a build of its own keeps a measured binary out of the tree others rebuild in
    [int]$TimeoutSec = 720
)
$ErrorActionPreference = 'Continue'   # every step that matters is checked through its exit code
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path
Set-Location $root
if (-not $CompleteTag) { $CompleteTag = "${Tag}_complete" }
if (-not $CancelTag) { $CancelTag = "${Tag}_cancel" }
$log = Join-Path $root "Temp\gateway_session\$Tag"
New-Item -ItemType Directory -Force -Path $log | Out-Null
if ($env:ZETHUS_PYTHON) { $py = $env:ZETHUS_PYTHON } else { $py = Join-Path $root 'backend\.venv\Scripts\python.exe' }
# Z-264: the session names the interpreter it ran under, so a receipt names it without anyone reading a process list (msg-157 section 5).
[pscustomobject]@{ script = $MyInvocation.MyCommand.Name; tag = "$Tag"; python = $py; started = (Get-Date).ToString('o') } | ConvertTo-Json | Set-Content -Encoding UTF8 (Join-Path $log 'session_info.json')
if ($BinDir) { $bin = (Resolve-Path $BinDir).Path } else { $bin = Join-Path $root 'Temp\build\windows-msvc-hip-release\bin' }
if (-not (Test-Path (Join-Path $bin 'zethus-core.exe'))) { "no zethus-core.exe in $bin"; exit 2 }
if (-not (Test-Path (Join-Path $bin 'zethus_backend_hip.dll'))) { "no zethus_backend_hip.dll in $bin"; exit 2 }
$model = 'ltx-2.5-22b-distilled_diffusion_model_int8_convrot'
$prompt = 'a red bicycle rolling down a cobbled street at sunset, brass bell ringing twice, camera tracking alongside, warm rim light, fine dust in the air'

if (Get-Process zethus-core -ErrorAction SilentlyContinue) { "a zethus-core is already running; refusing to start a second one"; exit 4 }
. "$PSScriptRoot\gateway_guard.ps1"      # Test-NoZethusPython, Start-OwnGateway, Stop-OwnGateway: a session stops only a gateway it started (Z-195)
if (Get-NetTCPConnection -LocalPort 31100 -State Listen -ErrorAction SilentlyContinue) { "something already listens on 31100; refusing"; exit 4 }
if (-not (Test-NoZethusPython)) { exit 4 }

python tools/ops/gpu_lease.py status 2>&1 | Out-File "$log\lease_status_before.txt"
python tools/ops/gpu_lease.py acquire --agent cursor --task "Z-094 gateway session ($Tag)" --min-dedicated-mb 4700 --min-shared-mb 3200 --ttl 60
if ($LASTEXITCODE -ne 0) { "lease not acquired (exit $LASTEXITCODE): not starting anything"; exit 3 }

$core = $null; $sampler = $null; $failed = $false
try {
    Remove-Item Env:HIP_VISIBLE_DEVICES, Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue
    $env:ZETHUS_GPU_LEASE_HELD = '1'
    $env:TEMP = Join-Path $root 'Temp\native_core'; $env:TMP = $env:TEMP; $env:TMPDIR = $env:TEMP
    New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null
    $core = Start-Process -FilePath "$bin\zethus-core.exe" -ArgumentList @('serve', '--backend', 'hip', '--plugin-dir', $bin) `
        -RedirectStandardOutput "$log\core_stdout.log" -RedirectStandardError "$log\core_stderr.log" -PassThru -WindowStyle Hidden
    $env:TEMP = Join-Path $root 'Temp'; $env:TMP = $env:TEMP; $env:TMPDIR = $env:TEMP
    "core pid $($core.Id)"
    $ready = $false
    for ($i = 0; $i -lt 60; $i++) {
        Start-Sleep -Seconds 1
        if ($core.HasExited) { "core exited early: $($core.ExitCode)"; break }
        if ((Get-Content "$log\core_stdout.log" -ErrorAction SilentlyContinue | Select-String 'core_ready')) { $ready = $true; break }
    }
    if (-not $ready) { "core did not become ready"; Get-Content "$log\core_stderr.log" -Tail 10; $failed = $true; return }
    (Get-Content "$log\core_stdout.log" | Select-String 'core_ready' | Select-Object -First 1).Line
    & "$bin\zethus-core.exe" --version 2>&1 | Select-Object -First 1
    $sampler = Start-Process -FilePath $py -ArgumentList @("$PSScriptRoot\core_sampler.py", "$($core.Id)", "$log\core_samples.jsonl") -PassThru -WindowStyle Hidden

    "--- route check (CPU, the repo's own routing against the live core)"
    & $py "$PSScriptRoot\route_check.py" *> "$log\route_check.log"
    $routeExit = $LASTEXITCODE
    Get-Content "$log\route_check.log" | Select-Object -Last 6
    if ($routeExit -ne 0) { "route check failed: the gateway would not choose hybrid"; $failed = $true; return }

    "--- gateway"
    $env:ZETHUS_PYTHON = $py
    if ($WithShim) {
        $env:PYTHONPATH = Join-Path $PSScriptRoot 'rehearsal_shim'
        $env:ZETHUS_REHEARSAL_EVENT_TAP = "$log\events_tap.jsonl"     # every event the core sent, before the gateway touches it
        "rehearsal shim injected (pre-stage wrapper + core event tap)"
    }
    Start-OwnGateway "$log\gateway_start.log"
    $gwExit = $LASTEXITCODE
    Remove-Item Env:PYTHONPATH, Env:ZETHUS_REHEARSAL_EVENT_TAP -ErrorAction SilentlyContinue
    Get-Content "$log\gateway_start.log" | Select-Object -Last 4
    if ($gwExit -ne 0) { "gateway did not become healthy"; $failed = $true; return }

    $common = @('--model', $model, '--prompt', $prompt, '--resolution', '640x384', '--frames', '17', '--steps', '8', '--seed', '424242', '--timeout', "$TimeoutSec")
    if (-not $NoCompletion) {
        "--- completion run"
        & $py tools/ops/run_generation_test.py @common --expect-engine hybrid --tag $CompleteTag *> "$log\run_complete.log"
        "completion runner exit: $LASTEXITCODE"
        Get-Content "$log\run_complete.log" | Select-Object -Last 14
    }
    if ($CancelAt) {
        "--- cancel run ($CancelAt)"
        & $py tools/ops/run_generation_test.py @common --cancel-at $CancelAt --test-cancel-ms 250 --tag $CancelTag *> "$log\run_cancel.log"
        "cancel runner exit: $LASTEXITCODE"
        Get-Content "$log\run_cancel.log" | Select-Object -Last 10
    }
}
finally {
    "--- teardown"
    # Only our own gateway tree: the uvicorn process and everything it spawned (the worker). Never other agents' python.
    [void](Stop-OwnGateway)
    if ($sampler -and -not $sampler.HasExited) { Stop-Process -Id $sampler.Id -Force }
    if ($core -and -not $core.HasExited) { Stop-Process -Id $core.Id -Force }
    Start-Sleep -Seconds 2
    Copy-Item (Join-Path $root 'backend\logs\backend-31100.log') "$log\gateway.log" -ErrorAction SilentlyContinue
    $shimLines = @(Select-String -Path "$log\gateway.log" -Pattern '\[rehearsal-shim\]' -ErrorAction SilentlyContinue).Count
    "rehearsal-shim lines in the gateway log: $shimLines (an official run must show 0)"
    python tools/ops/gpu_lease.py release --agent cursor
    python tools/ops/gpu_lease.py status 2>&1 | Out-File "$log\lease_status_after.txt"
    "session done; failed=$failed; logs: $log"
}

# The official Z-147 exit pair: one leased gateway session that completes the frozen h3-short job on the hybrid route and then
# cancels a second one, with the product's own gateway, worker and HIP core and nothing injected.
#
#   lease -> HIP core (the claim in native/qualification/h3_fl2va.json) -> route check -> gateway -> completion run -> cancel run
#   -> teardown -> release -> (CPU only) the anchor measurement merged into the completion receipt, then the Phase 3 gate.
#
# What this script does NOT do: it edits no repository file, and it injects no shim (an official run is valid only if the
# gateway log carries no "[rehearsal-shim]" line; the script prints the count). The route table in the repository stays at
# build_verified until the gate owner promotes the family after the receipts pass, so the gateway is pointed at a provisional
# COPY of the table (provisional_routes.py, through ZETHUS_NATIVE_ROUTES) that differs in one entry's qualification and
# reason. -InTreeRoutes leaves ZETHUS_NATIVE_ROUTES alone for the run that follows the promotion.
#
# The frozen job is tools/baselines/h3_short.json: MiniMax-H3-FL2VA_int8_convrot, 832x480, 22 frames, 8 steps, seed 1234, the
# studio's attention setting (auto), the product's text pre-stage and the Python VAE post-stage. ZETHUS_KEEP_H3_STAGING keeps the two
# output latents so the anchor measurement can be made afterwards.
#
#   powershell -NoProfile -File native\tools\gateway_session\h3_official.ps1
#   powershell -NoProfile -File native\tools\gateway_session\h3_official.ps1 -InTreeRoutes     # after the route is promoted
#   powershell -NoProfile -File native\tools\gateway_session\h3_official.ps1 -Tag z147_h3_repeat -NoCancel -NoPost   # a repeat session
#
# The determinism reference (the gate's --native-reference arm) is built from two such sessions, on the CPU, afterwards:
#   python native\tools\h3_native_reference.py --job gateway_session_1=<receipt 1> --job gateway_session_2=<receipt 2>
#
# Needs the ROCm interpreter (ZETHUS_PYTHON, default backend\.venv\Scripts\python.exe) and a built HIP core
# (native\tools\build.ps1 -Preset windows-msvc-hip-release); do not rebuild the HIP core while this runs (the exe is locked).
param(
    [string]$Tag = "z147_h3_short_exit",
    [string]$CancelAt = "denoise:3",   # the cancel leg's trigger: STATUS:STEP of the runner's --cancel-at
    [switch]$NoCancel,                 # skip the cancel leg (a repeat session for the determinism reference)
    [switch]$NoCompletion,             # the cancel leg only
    [switch]$NoPost,                   # skip the CPU-only anchor measurement and the gate at the end
    [string]$NativeReference = "",     # a zethus.native-reference/1 receipt (h3_native_reference.py) for the gate's determinism arm
    [switch]$InTreeRoutes,             # use the repository's own route table (the promotion has been made)
    [int]$TimeoutSec = 1500,
    [int]$LeaseMinutes = 90
)
$ErrorActionPreference = 'Continue'    # every step that matters is checked through its exit code
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path
Set-Location $root
$CompleteTag = $Tag
$CancelTag = "${Tag}_cancel"
if ($NoCancel) { $CancelAt = "" }
$log = Join-Path $root "Temp\gateway_session\$Tag"
New-Item -ItemType Directory -Force -Path $log | Out-Null
if ($env:ZETHUS_PYTHON) { $py = $env:ZETHUS_PYTHON } else { $py = Join-Path $root 'backend\.venv\Scripts\python.exe' }
# Z-264: the session names the interpreter it ran under, so a receipt names it without anyone reading a process list (msg-157 section 5).
[pscustomobject]@{ script = $MyInvocation.MyCommand.Name; tag = "$Tag"; python = $py; started = (Get-Date).ToString('o') } | ConvertTo-Json | Set-Content -Encoding UTF8 (Join-Path $log 'session_info.json')
$bin = Join-Path $root 'Temp\build\windows-msvc-hip-release\bin'
$anchor = 'outputs/receipts/20261029-102630_z143_h3_legacy_anchor.json'
# the frozen workload (tools/baselines/h3_short.json "frozen")
$model = 'MiniMax-H3-FL2VA_int8_convrot'
$prompt = 'a red bicycle rolling down a cobbled street at sunset, brass bell ringing twice, camera tracking alongside, warm rim light, fine dust in the air'
$common = @('--model', $model, '--prompt', $prompt, '--resolution', '832x480', '--frames', '22', '--steps', '8', '--seed', '1234',
            '--timeout', "$TimeoutSec")

if (Get-Process zethus-core -ErrorAction SilentlyContinue) { "a zethus-core is already running; refusing to start a second one"; exit 4 }
. "$PSScriptRoot\gateway_guard.ps1"      # Test-NoZethusPython, Start-OwnGateway, Stop-OwnGateway: a session stops only a gateway it started (Z-195)
if (Get-NetTCPConnection -LocalPort 31100 -State Listen -ErrorAction SilentlyContinue) { "something already listens on 31100; refusing"; exit 4 }
if (-not (Test-NoZethusPython)) { exit 4 }

# provenance: what exactly was run
@("HEAD $(git rev-parse HEAD)", "--- git status --short", (git status --short | Out-String)) | Out-File "$log\repo_state.txt"
function Get-Sha256Hex([string]$path) {
    # .NET, not Get-FileHash: a Windows PowerShell started from PowerShell 7 (an agent harness, Start-Process) loads PowerShell 7's module path, whose Utility module has no
    # Get-FileHash (the Z-267 window lost its record to it). $null for a file that cannot be read.
    $sha = [System.Security.Cryptography.SHA256]::Create()
    try {
        $stream = [System.IO.File]::OpenRead($path)
        try { return ([BitConverter]::ToString($sha.ComputeHash($stream)) -replace '-', '').ToLower() } finally { $stream.Dispose() }
    } catch { return $null } finally { $sha.Dispose() }
}
foreach ($f in 'backend\app\engine\ipc\native_routes.json', 'native\qualification\h3_fl2va.json', 'native\manifests\h3_fl2va.json',
               'Temp\build\windows-msvc-hip-release\bin\zethus-core.exe', 'Temp\build\windows-msvc-hip-release\bin\zethus_backend_hip.dll') {
    $digest = Get-Sha256Hex (Join-Path $root $f)
    "{0}  {1}" -f $(if ($digest) { $digest } else { 'UNREADABLE' }), $f | Out-File -Append "$log\repo_state.txt"
}

python tools/ops/gpu_lease.py status 2>&1 | Out-File "$log\lease_status_before.txt"
python tools/ops/gpu_lease.py acquire --agent cursor --task "Z-147 official h3-short exit pair ($Tag)" --min-dedicated-mb 6500 --min-shared-mb 3500 --ttl $LeaseMinutes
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
    for ($i = 0; $i -lt 90; $i++) {
        Start-Sleep -Seconds 1
        if ($core.HasExited) { "core exited early: $($core.ExitCode)"; break }
        if ((Get-Content "$log\core_stdout.log" -ErrorAction SilentlyContinue | Select-String 'core_ready')) { $ready = $true; break }
    }
    if (-not $ready) { "core did not become ready"; Get-Content "$log\core_stderr.log" -Tail 10; $failed = $true; return }
    (Get-Content "$log\core_stdout.log" | Select-String 'core_ready' | Select-Object -First 1).Line
    & "$bin\zethus-core.exe" --version 2>&1 | Select-Object -First 1
    Get-Content "$log\core_stderr.log" -ErrorAction SilentlyContinue | Select-Object -First 6
    $sampler = Start-Process -FilePath $py -ArgumentList @("$PSScriptRoot\core_sampler.py", "$($core.Id)", "$log\core_samples.jsonl") -PassThru -WindowStyle Hidden

    $env:ZETHUS_PYTHON = $py
    if (-not $InTreeRoutes) {
        "--- route table: a provisional copy with h3_fl2va read as e2e_verified (the repository's table is untouched)"
        & $py "$PSScriptRoot\provisional_routes.py" --family h3_fl2va --out "$log\native_routes.provisional.json" *> "$log\provisional_routes.log"
        if ($LASTEXITCODE -ne 0) { "could not write the provisional route table"; Get-Content "$log\provisional_routes.log"; $failed = $true; return }
        $env:ZETHUS_NATIVE_ROUTES = "$log\native_routes.provisional.json"
    }

    "--- route check (CPU, the repo's own routing against the live core)"
    & $py "$PSScriptRoot\route_check.py" --model $model *> "$log\route_check.log"
    $routeExit = $LASTEXITCODE
    Get-Content "$log\route_check.log" | Select-Object -Last 6
    if ($routeExit -ne 0) { "route check failed: the gateway would not choose hybrid"; $failed = $true; return }

    "--- gateway"
    $env:ZETHUS_KEEP_H3_STAGING = '1'
    Start-OwnGateway "$log\gateway_start.log"
    $gwExit = $LASTEXITCODE
    Get-Content "$log\gateway_start.log" | Select-Object -Last 4
    if ($gwExit -ne 0) { "gateway did not become healthy"; $failed = $true; return }

    if (-not $NoCompletion) {
        "--- completion run"
        & $py tools/ops/run_generation_test.py @common --expect-engine hybrid --tag $CompleteTag *> "$log\run_complete.log"
        "completion runner exit: $LASTEXITCODE"
        Get-Content "$log\run_complete.log" | Select-Object -Last 22
    }
    if ($CancelAt) {
        "--- cancel run ($CancelAt)"
        & $py tools/ops/run_generation_test.py @common --cancel-at $CancelAt --test-cancel-ms 250 --tag $CancelTag *> "$log\run_cancel.log"
        "cancel runner exit: $LASTEXITCODE"
        Get-Content "$log\run_cancel.log" | Select-Object -Last 12
    }
}
finally {
    "--- teardown"
    # Only our own gateway tree: the uvicorn process and everything it spawned (the worker). Never other agents' python.
    [void](Stop-OwnGateway)
    if ($sampler -and -not $sampler.HasExited) { Stop-Process -Id $sampler.Id -Force }
    if ($core -and -not $core.HasExited) { Stop-Process -Id $core.Id -Force }
    Start-Sleep -Seconds 2
    Remove-Item Env:ZETHUS_NATIVE_ROUTES, Env:ZETHUS_KEEP_H3_STAGING, Env:ZETHUS_GPU_LEASE_HELD -ErrorAction SilentlyContinue
    Copy-Item (Join-Path $root 'backend\logs\backend-31100.log') "$log\gateway.log" -ErrorAction SilentlyContinue
    $shimLines = @(Select-String -Path "$log\gateway.log" -Pattern '\[rehearsal-shim\]' -ErrorAction SilentlyContinue).Count
    "rehearsal-shim lines in the gateway log: $shimLines (an official run must show 0)"
    python tools/ops/gpu_lease.py release --agent cursor
    python tools/ops/gpu_lease.py status 2>&1 | Out-File "$log\lease_status_after.txt"
    "session done; failed=$failed; logs: $log"
}

# --- CPU only from here: the lease is released, and the GPU is hidden from the interpreter besides ---
if ($NoPost -or $failed -or $NoCompletion) { exit $(if ($failed) { 1 } else { 0 }) }
$env:HIP_VISIBLE_DEVICES = '-1'; $env:CUDA_VISIBLE_DEVICES = '-1'
function Get-Receipt([string]$name) {
    Get-ChildItem (Join-Path $root 'outputs\receipts') -Filter "*_${name}_*.json" |
        Where-Object { $_.Name -match "^\d{8}-\d{6}_$([regex]::Escape($name))_(pass|fail)\.json$" } |
        Sort-Object LastWriteTime -Descending | Select-Object -First 1
}
$complete = Get-Receipt $CompleteTag
$cancel = if ($CancelAt) { Get-Receipt $CancelTag } else { $null }
if (-not $complete) { "no completion receipt found for $CompleteTag"; exit 1 }
"completion receipt: $($complete.FullName)"
if ($cancel) { "cancel receipt:     $($cancel.FullName)" }

$receipt = Get-Content $complete.FullName -Raw | ConvertFrom-Json
$dir = $null
if ($receipt.result -and $receipt.result.staging_retained) { $dir = $receipt.result.staging_retained.dir }
if (-not $dir -or -not (Test-Path "$dir\video_latent.safetensors")) {
    $newest = Get-ChildItem (Join-Path $root 'Temp\ipc_staging') -Directory -ErrorAction SilentlyContinue |
        Where-Object { Test-Path "$($_.FullName)\video_latent.safetensors" } | Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if ($newest) { $dir = $newest.FullName }
}
if (-not $dir) { "the output latents were not retained (no video_latent.safetensors under Temp\ipc_staging)"; exit 1 }
"retained latents: $dir"
$stamp = $complete.Name.Substring(0, 15)
$merged = Join-Path $root "outputs\receipts\${stamp}_${CompleteTag}_merged.json"
$mergeArgs = @('--video', "$dir\video_latent.safetensors", '--audio', "$dir\audio_latent.safetensors", '--merge-into', $complete.FullName, '--out', $merged)
if ($cancel) { $mergeArgs += @('--cancel-receipt', $cancel.FullName) }
& $py native\tools\h3_latent_compare.py @mergeArgs *> "$log\anchor_measurement.log"
"anchor measurement exit: $LASTEXITCODE"
Get-Content "$log\anchor_measurement.log" | Select-Object -Last 14

$gateArgs = @('tools\ops\probe_phase3_gate.py', '--receipt', $merged, '--anchor', $anchor)
if ($cancel) { $gateArgs += @('--cancel-receipt', $cancel.FullName) }
if ($NativeReference) { $gateArgs += @('--native-reference', $NativeReference) }
& $py @gateArgs *> "$log\phase3_gate.log"
$gateExit = $LASTEXITCODE
"phase 3 gate exit: $gateExit  (log: $log\phase3_gate.log)"
Get-Content "$log\phase3_gate.log" | Select-String -Pattern 'FAIL|PASS|speed|summary' | Select-Object -Last 14
exit $gateExit

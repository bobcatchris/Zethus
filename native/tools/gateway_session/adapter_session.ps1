# One leased Z-205 session: lease -> HIP core -> route check -> gateway -> three runner legs -> adapter_check.py -> teardown.
#
# Z-205 asks for a gateway job with `loras` end to end on ltx25_distilled. One session, three jobs of the Z-094 workload
# (640x384, 17 frames, 8 steps, seed 424242, the product's own text pre-stage, no stand-in), differing only in the adapter list:
#
#   baseline   no adapter                              the job as Z-094 ran it
#   control    the adapter at weight 0                 opened and checked, contributing nothing: latents byte-identical to the baseline's
#   adapter    the adapter at weight 1 (-Weight)       latents differ from the baseline's, finite; the engine names what rode
#
# adapter_check.py then holds the three receipts to the ticket's exit criteria (digests equal only at strength 0, finite latents,
# peak dedicated <= the cap, judged spill 0.0, CPU load recorded). Everything is released in the finally block; nothing here edits
# a repository file. Needs the ROCm interpreter (ZETHUS_PYTHON, default backend\.venv\Scripts\python.exe) and a built
# HIP core (native\tools\build.ps1 -Preset windows-msvc-hip-release); do not rebuild the HIP core while this runs (the exe is locked).
#
# The core must be the core main describes: core_freshness.py is run first, against the shared checkout's tree and its HIP set (the
# one binary lineage the swarm's device work runs on, rebuilt from main at each drain), and a stale or unreadable binary stops the
# session before the lease (-AllowStaleCore overrides it, and the session log says so). Host RAM is checked the same way.
#
# Run it from the main checkout, as the Z-094 sessions were (the receipts, the job folders and the gateway log then land where the
# qualification stamp cites them). From a git worktree it still takes the card's lease from the shared checkout's gpu_lease.py (a
# worktree's own Temp\gpu.lock would be a private file) and the checkpoint store from the shared checkout (a worktree has no
# weights), handed to the core and the gateway as ZETHUS_CKPTS_DIR; the receipts then land under that worktree's outputs\.
#
#   official:   adapter_session.ps1 -Tag z205_adapter
#   another adapter or weight:  adapter_session.ps1 -Tag z205_x -Adapter LTX2.3_Crisp_Enhance.safetensors -Weight 0.8
param(
    [string]$Tag = "z205_adapter",
    [string]$Adapter = "ltx-2.3-22b-distilled-lora-384-1.1.safetensors",   # a plain file name under ckpts/loras (the gateway's resolver finds it)
    [double]$Weight = 1.0,
    [string]$BinDir = "",             # the bin directory of the core build to serve (default: the shared checkout's HIP release set)
    [string]$CkptsDir = "",           # the checkpoint store (default: this tree's ckpts when it holds weights, else the shared checkout's)
    [switch]$AllowStaleCore,
    [double]$MinFreeRamGb = 30,       # free host RAM the session needs before it takes the card
    [int]$TimeoutSec = 900,
    [int]$LeaseTtlMin = 90
)
$ErrorActionPreference = 'Continue'   # every step that matters is checked through its exit code
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path
Set-Location $root
$log = Join-Path $root "Temp\gateway_session\$Tag"
New-Item -ItemType Directory -Force -Path $log | Out-Null
if ($env:ZETHUS_PYTHON) { $py = $env:ZETHUS_PYTHON } else { $py = Join-Path $mainRoot 'backend\.venv\Scripts\python.exe' }
# Z-264: the session names the interpreter it ran under, so a receipt names it without anyone reading a process list (msg-157 section 5).
[pscustomobject]@{ script = $MyInvocation.MyCommand.Name; tag = "$Tag"; python = $py; started = (Get-Date).ToString('o') } | ConvertTo-Json | Set-Content -Encoding UTF8 (Join-Path $log 'session_info.json')
# The shared checkout: the one place the card's lease lives (tools\ops\gpu_lease.py keeps Temp\gpu.lock under ITS OWN tree, so a
# lease taken with a worktree's copy would be a private file nobody else sees) and the one HIP set the swarm's device work runs
# on (one binary lineage, rebuilt from main at each drain). Run from the main checkout it is $root.
$mainRoot = $root
$gitCommon = (git -C $root rev-parse --git-common-dir 2>$null)
if ($gitCommon) {
    if (-not [IO.Path]::IsPathRooted($gitCommon)) { $gitCommon = Join-Path $root $gitCommon }
    $mainRoot = Split-Path (Resolve-Path $gitCommon).Path -Parent
}
$lease = Join-Path $mainRoot 'tools\ops\gpu_lease.py'
if (-not (Test-Path $lease)) { "no gpu_lease.py in the shared checkout ($mainRoot)"; exit 2 }
if ($BinDir) { $bin = (Resolve-Path $BinDir).Path } else { $bin = Join-Path $mainRoot 'Temp\build\windows-msvc-hip-release\bin' }
if (-not (Test-Path (Join-Path $bin 'zethus-core.exe'))) { "no zethus-core.exe in $bin"; exit 2 }
if (-not (Test-Path (Join-Path $bin 'zethus_backend_hip.dll'))) { "no zethus_backend_hip.dll in $bin"; exit 2 }
if (-not $CkptsDir) {
    if (Test-Path (Join-Path $root 'ckpts\ltx_video')) { $CkptsDir = Join-Path $root 'ckpts' } else { $CkptsDir = Join-Path $mainRoot 'ckpts' }
}
if (-not $CkptsDir -or -not (Test-Path (Join-Path $CkptsDir 'loras'))) { "no checkpoint store with a loras folder (looked at '$CkptsDir'); pass -CkptsDir"; exit 2 }
$adapterFile = Get-ChildItem -Path (Join-Path $CkptsDir 'loras') -Recurse -File -Filter $Adapter -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $adapterFile) { "the adapter '$Adapter' is not in $CkptsDir\loras"; exit 2 }

$model = 'ltx-2.5-22b-distilled_diffusion_model_int8_convrot'
$prompt = 'a red bicycle rolling down a cobbled street at sunset, brass bell ringing twice, camera tracking alongside, warm rim light, fine dust in the air'
$weightText = $Weight.ToString('0.###', [Globalization.CultureInfo]::InvariantCulture)

if (Get-Process zethus-core -ErrorAction SilentlyContinue) { "a zethus-core is already running; refusing to start a second one"; exit 4 }
. "$PSScriptRoot\gateway_guard.ps1"      # Test-NoZethusPython, Start-OwnGateway, Stop-OwnGateway: a session stops only a gateway it started (Z-195)
if (Get-NetTCPConnection -LocalPort 31100 -State Listen -ErrorAction SilentlyContinue) { "something already listens on 31100; refusing"; exit 4 }
if (-not (Test-NoZethusPython)) { exit 4 }

# the core this tree describes (lineage, not a clock): a binary built before the last native change still answers with the old door
$fresh = & python (Join-Path $mainRoot 'tools\ops\core_freshness.py') (Join-Path $bin 'zethus-core.exe') --repo $mainRoot 2>&1
$freshExit = $LASTEXITCODE
$fresh | Out-File "$log\core_freshness.txt"
"core freshness against main's tree (exit $freshExit): $($fresh | Select-Object -First 1)"
if ($freshExit -ne 0 -and -not $AllowStaleCore) {
    # core_freshness.py counts every commit under native/ - this folder's tooling and the qualification stamps included - and none of those is
    # compiled into the core. A binary that is stale by lineage alone is still the core main describes when no file it is built from differs:
    # judge that here, by the files, and say so. A modified source tree, an unreadable binary or any compiled file that differs stops the session.
    $json = & python (Join-Path $mainRoot 'tools\ops\core_freshness.py') (Join-Path $bin 'zethus-core.exe') --repo $mainRoot --json 2>$null
    $builtFrom = ''; $sourcesState = ''
    try { $verdict = ($json | Out-String | ConvertFrom-Json); $builtFrom = [string]$verdict.built_from; $sourcesState = [string]$verdict.sources } catch { }
    $compiled = @()
    if ($builtFrom -and $sourcesState -eq 'clean') {
        $changed = @(git -C $mainRoot diff --name-only $builtFrom HEAD -- native backend/app/kernels/src CMakeLists.txt CMakePresets.json 2>$null)
        $compiled = @($changed | Where-Object { $_ -match '\.(cpp|hpp|hip|h|c|cu|cmake|in)$' -or $_ -match '(^|/)CMakeLists\.txt$' -or $_ -match '^CMakePresets\.json$' -or $_ -like 'backend/app/kernels/src/*' })
        if ($LASTEXITCODE -eq 0 -and $compiled.Count -eq 0 -and $changed.Count -gt 0) {
            "the core is stale by lineage only: $($changed.Count) file(s) under native/ changed since $builtFrom and none is compiled into it (e.g. $($changed | Select-Object -First 3 | ForEach-Object { $_ }))"
            "core_freshness: stale by lineage only; no compiled file differs since $builtFrom" | Out-File "$log\core_freshness.txt" -Append
            $freshExit = 0
        }
    }
    if ($freshExit -ne 0) {
        if ($compiled.Count -gt 0) { "compiled files differ since ${builtFrom}: $(($compiled | Select-Object -First 8) -join ', ')" }
        "the core is not fresh against main's tree; the shared HIP set is rebuilt from main at the drain (or pass -AllowStaleCore, knowingly)"; exit 5
    }
}
# host RAM: the int8 model, the adapter's factors and the text pre-stage live in it, and a machine out of RAM pages to the system
# drive, which is small and shared. A session that cannot have its memory does not start.
$freeRamGb = [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB, 1)
"free host RAM: $freeRamGb GB (the session wants at least $MinFreeRamGb)"
if ($freeRamGb -lt $MinFreeRamGb) { "not enough free host RAM; whoever holds it has to let go first (or lower -MinFreeRamGb, knowingly)"; exit 6 }
@{ tag = $Tag; adapter = $Adapter; adapter_path = $adapterFile.FullName; weight = $Weight; head = (git -C $root rev-parse HEAD); ckpts = $CkptsDir
   core_freshness_exit = $freshExit; bin = $bin; free_ram_gb = $freeRamGb; started = (Get-Date -Format 'o') } | ConvertTo-Json | Out-File "$log\session_info.json"

python $lease status 2>&1 | Out-File "$log\lease_status_before.txt"
python $lease acquire --agent cursor --task "Z-205 adapter session ($Tag)" --min-dedicated-mb 8000 --min-shared-mb 3200 --ttl $LeaseTtlMin
if ($LASTEXITCODE -ne 0) { "lease not acquired (exit $LASTEXITCODE): not starting anything"; exit 3 }

$core = $null; $sampler = $null; $failed = $false
$receipts = @{}
try {
    Remove-Item Env:HIP_VISIBLE_DEVICES, Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue
    $env:ZETHUS_GPU_LEASE_HELD = '1'
    $env:ZETHUS_CKPTS_DIR = $CkptsDir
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
    Start-OwnGateway "$log\gateway_start.log"
    $gwExit = $LASTEXITCODE
    Get-Content "$log\gateway_start.log" | Select-Object -Last 4
    if ($gwExit -ne 0) { "gateway did not become healthy"; $failed = $true; return }

    $common = @('--model', $model, '--prompt', $prompt, '--resolution', '640x384', '--frames', '17', '--steps', '8', '--seed', '424242',
                '--timeout', "$TimeoutSec", '--expect-engine', 'hybrid')
    $legs = @(
        @{ name = 'baseline'; tag = "${Tag}_baseline"; lora = @() },
        @{ name = 'control';  tag = "${Tag}_control";  lora = @("${Adapter}:0") },
        @{ name = 'adapter';  tag = "${Tag}_adapter";  lora = @("${Adapter}:${weightText}") }
    )
    foreach ($leg in $legs) {
        "--- leg $($leg.name) ($($leg.tag)): adapter list $($leg.lora -join ', ')"
        $runArgs = @($common) + @('--tag', $leg.tag)
        foreach ($l in $leg.lora) { $runArgs += @('--lora', $l) }
        & $py tools/ops/run_generation_test.py @runArgs *> "$log\run_$($leg.name).log"
        $legExit = $LASTEXITCODE
        "runner exit: $legExit"
        Get-Content "$log\run_$($leg.name).log" | Select-Object -Last 22
        $line = Select-String -Path "$log\run_$($leg.name).log" -Pattern '^\s*receipt:\s*(.+)$' | Select-Object -Last 1
        if ($line) { $receipts[$leg.name] = $line.Matches[0].Groups[1].Value.Trim() } else { $failed = $true }
        if ($legExit -ne 0) { $failed = $true }
    }

    if ($receipts.Count -eq 3) {
        "--- adapter_check (CPU)"
        & $py "$PSScriptRoot\adapter_check.py" --baseline $receipts['baseline'] --control $receipts['control'] --adapter $receipts['adapter'] *> "$log\adapter_check.log"
        $checkExit = $LASTEXITCODE
        Get-Content "$log\adapter_check.log" | Select-Object -Last 45
        "adapter_check exit: $checkExit"
        if ($checkExit -ne 0) { $failed = $true }
    } else { "fewer than three receipts: adapter_check not run"; $failed = $true }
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
    $receipts.GetEnumerator() | ForEach-Object { "receipt $($_.Key): $($_.Value)" }
    python $lease release --agent cursor
    python $lease status 2>&1 | Out-File "$log\lease_status_after.txt"
    Remove-Item Env:ZETHUS_GPU_LEASE_HELD, Env:ZETHUS_CKPTS_DIR -ErrorAction SilentlyContinue
    "session done; failed=$failed; logs: $log"
}

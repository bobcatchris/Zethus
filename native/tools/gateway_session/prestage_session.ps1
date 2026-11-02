# One leased Z-185 session: where the hybrid pre-stage's wall goes on whole gateway jobs (P0-1 of docs/VIDEO_OPTIMIZATION_PLAN.md), at the production default.
#
# lease -> HIP core -> route checks -> gateway A with the text cache OFF -> a1 a2 a3 a4 -> stop it -> gateway B on the product default -> b1 b2
# -> prestage_check.py -> teardown.
#
# Z-185's three commits (the demote policy, the prompt-hash text cache, no negative at guidance 1.0) closed with the claim that a warm hybrid
# job saves 15 to 25 s of Python pre-stage stall. The plan bounds it by a measurement that has never been taken: the pre-stage's own clock
# (_PrestageClock: encode, stage_write, flush, the encoder's load share, core_connect_ms) on jobs through the gateway, on the card. Every job here
# runs the hybrid route with the resident bank on at the flat default (config.NATIVE_RESIDENT_BUDGET_MB, read here and not assumed, and PINNED to the gateway: since Z-330 the unset default is the geometry rule's figure per job) with the
# Studio's default negative prompt:
#
#   gateway A   ZETHUS_TEXT_CACHE=off     a1 LTX 640x384x17, seed 424242, cold worker
#                                         a2 the same, warm worker                        (the C2 gate: GO iff its encoder_load_ms is at least 8,000)
#                                         a3 the same prompt, another seed, warm worker
#                                         a4 H3-FL2VA 832x480x22, warm worker             (skipped, with its reason in legs.json, if there is no
#                                                                                           checkpoint or the route is not hybrid)
#   gateway B   (the text cache on)
#                                         b1 LTX, seed 424242, cold worker                (a hit if the prompt is already on disk, else it fills the cache)
#                                         b2 the same, warm worker                        (the hit control: its whole pre-stage should stay under 200 ms)
#
# The cache is off in A because a repeated prompt skips the encoder since Z-185 commit 2 and would make jobs 2 to 4 hits that never reach the code
# under test. The gateway reads the cache switch (and the budget) when it starts, so each configuration has its own gateway; the core is started
# once and serves both. prestage_check.py then holds the six receipts to what makes them a measurement (hybrid, one core, one workload, the cache
# doing what its gateway was set to, latents byte-identical to the reference, the memory bar, the commit and the dirty flag of engine_bridge.py,
# no code moved on the tree while it ran) and prints the readings the plan asks for.
#
# -DryRun prints the plan (the gateways' environments, the six runner command lines, the H3 decision that does not need the card) and exits 0
# without a lease, a process, a file or a look at the machine's state: it is what the check's self-test runs, so the command lines cannot drift.
#
# Everything is released in the finally block; nothing here edits a repository file. Needs the ROCm interpreter (ZETHUS_PYTHON, default
# backend\.venv\Scripts\python.exe) and a built HIP core (native\tools\build.ps1 -Preset windows-msvc-hip-release); do not rebuild the HIP
# core while this runs (the exe is locked). The core must be the one main describes (core_freshness.py runs first; -AllowStaleCore overrides it
# knowingly). A filed daemon job in Temp\gpu_jobs\pending stops the session before the lease: the queue decides who has the card (-IgnorePending
# overrides it). Roughly 10 minutes of card, the H3 job and the first LTX job's cold load most of it.
#
# A quiet CPU. The plan's precondition for every timing run: the native streamed forward and this pre-stage are host-bound, so the machine's load is
# part of what a time measures. A build or a test running (cl, link, ninja, cmake, ctest, pytest, a probe, land.py) stops the session before the lease
# (-IgnoreBusy overrides it, knowingly); the busiest other processes by CPU over three seconds are printed and kept in session_info.json, and every
# receipt carries the machine's load before and during its job.
#
# Where it runs. -RunRoot names the tree whose gateway, caches, outputs and logs the session uses. The default here is the MAIN checkout (not the
# tree this script is in), because the gateway's worker imports transformers, which imports flash_attn, which makes triton compile its hip_utils.c
# with MSVC at the first import, and that compile fails on this machine's headers: only the main checkout's Temp\triton-cache holds a build that
# works, and a fresh worktree's first job dies in `cl` (found 2026-10-31 09:00 by the Z-188 session's first attempt). The lease comes from the shared
# checkout's gpu_lease.py either way; the script, the check and their receipts' destination follow from the run root.
#
# -PreflightOnly runs every check that comes before the lease (the filed queue, a running core, the port, a quiet CPU, the core's freshness, free RAM,
# the commit and the dirty flag), writes session_info.json and exits 0: the facts an ACQUIRE INTENT quotes, read by the script that will rely on them.
#
#   prestage_session.ps1                      # Tag z185_prestage, run from the main checkout
#   prestage_session.ps1 -DryRun              # the plan, nothing started
#   prestage_session.ps1 -PreflightOnly       # the pre-lease facts, nothing started, no lease
param(
    [string]$Tag = "z185_prestage",
    [string]$RunRoot = "",            # the tree whose gateway, caches, outputs and logs the session uses (default: the main checkout, see above)
    [int]$NewSeed = 7,                # a3's seed (every other LTX job runs the frozen 424242; the check wants a3 to differ in the seed only)
    [int]$GapSec = 5,                 # between jobs
    [string]$BinDir = "",             # the bin directory of the core build to serve (default: the shared checkout's HIP release set)
    [string]$CkptsDir = "",           # the checkpoint store (default: this tree's ckpts when it holds weights, else the shared checkout's)
    [string]$Reference = "",          # a receipt of an earlier job of the LTX workload whose latent bytes the seed-424242 jobs must reproduce
                                      # (default: the Z-205 baseline's, whose digests are the Z-094 pass's and the Z-188 session's too)
    [switch]$SkipH3,                  # leave a4 out (it is then named skipped, with this reason)
    [switch]$DryRun,                  # print the plan and exit 0: no lease, no process, no file
    [switch]$PreflightOnly,           # run every check before the lease, then exit 0: no lease, no process
    [switch]$AllowStaleCore,
    [switch]$IgnorePending,
    [switch]$IgnoreBusy,
    [double]$MinFreeRamGb = 30,       # free host RAM the session needs before it takes the card
    [int]$TimeoutSec = 900,
    [int]$LeaseTtlMin = 40
)
$ErrorActionPreference = 'Continue'   # every step that matters is checked through its exit code

# the shared checkout: the one place the card's lease lives (tools\ops\gpu_lease.py keeps Temp\gpu.lock under ITS OWN tree) and the one HIP set the
# swarm's device work runs on
$scriptTree = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path
$mainRoot = $scriptTree
$gitCommon = (git -C $scriptTree rev-parse --git-common-dir 2>$null)
if ($gitCommon) {
    if (-not [IO.Path]::IsPathRooted($gitCommon)) { $gitCommon = Join-Path $scriptTree $gitCommon }
    $mainRoot = Split-Path (Resolve-Path $gitCommon).Path -Parent
}
if ($RunRoot) { $root = (Resolve-Path $RunRoot).Path } else { $root = $mainRoot }
if (-not (Test-Path (Join-Path $root 'tools\ops\start_backend.ps1')) -or -not (Test-Path (Join-Path $root 'tools\ops\run_generation_test.py'))) {
    "no gateway launcher or generation runner under $root (-RunRoot)"; exit 2
}
if (-not $CkptsDir) {
    if (Test-Path (Join-Path $root 'ckpts\ltx_video')) { $CkptsDir = Join-Path $root 'ckpts' } else { $CkptsDir = Join-Path $mainRoot 'ckpts' }
}
$h3File = Join-Path $CkptsDir 'minimax_h3\MiniMax-H3-FL2VA_int8_convrot.safetensors'

$ltxModel = 'ltx-2.5-22b-distilled_diffusion_model_int8_convrot'
$h3Model = 'MiniMax-H3-FL2VA_int8_convrot'
$prompt = 'a red bicycle rolling down a cobbled street at sunset, brass bell ringing twice, camera tracking alongside, warm rim light, fine dust in the air'
# the Studio's own default (frontend/src/store/useSettingsStore.ts DEFAULT_NEGATIVE_PROMPT): the plan's workload; prestage_check.py holds every job to it
$negative = 'blurry, low quality, artifacts, watermark'

function Get-RunnerArgs([string]$kind, [int]$seed, [string]$jobTag) {
    # the one place a job's command line is made: the live legs and the dry run both read it
    if ($kind -eq 'h3') { $model = $h3Model; $size = '832x480'; $frames = '22' } else { $model = $ltxModel; $size = '640x384'; $frames = '17' }
    return @('tools/ops/run_generation_test.py', '--model', $model, '--prompt', $prompt, '--negative', $negative, '--resolution', $size, '--frames', $frames,
             '--steps', '8', '--seed', "$seed", '--timeout', "$TimeoutSec", '--expect-engine', 'hybrid', '--tag', $jobTag)
}
$plan = @(
    @{ id = 'a1'; gw = 'cacheoff'; kind = 'ltx'; seed = 424242 },
    @{ id = 'a2'; gw = 'cacheoff'; kind = 'ltx'; seed = 424242 },
    @{ id = 'a3'; gw = 'cacheoff'; kind = 'ltx'; seed = $NewSeed },
    @{ id = 'a4'; gw = 'cacheoff'; kind = 'h3';  seed = 1234 },
    @{ id = 'b1'; gw = 'cacheon';  kind = 'ltx'; seed = 424242 },
    @{ id = 'b2'; gw = 'cacheon';  kind = 'ltx'; seed = 424242 }
)
$gateways = @('cacheoff', 'cacheon')
$h3Why = ''       # why a4 is left out, when it is; the live route check adds its own reason
if ($SkipH3) { $h3Why = "-SkipH3 was passed" }
elseif (-not (Test-Path $h3File)) { $h3Why = "no H3 checkpoint at $h3File" }

# The production defaults. The gateway reads the budget and the cache switch from its environment when it starts, so the environment is cleared here
# (a stale export would make both gateways the same one) and only gateway A gets the cache switch.
Remove-Item Env:ZETHUS_NATIVE_RESIDENT_BUDGET_MB, Env:ZETHUS_TEXT_CACHE -ErrorAction SilentlyContinue
$env:PYTHONPATH = Join-Path $root 'backend'
$defaultBudget = [int](& python -c "from app import config; print(config.NATIVE_RESIDENT_BUDGET_MB)" 2>$null)
Remove-Item Env:PYTHONPATH -ErrorAction SilentlyContinue
if ($defaultBudget -le 0) { "the production default budget read from backend\app\config.py is ${defaultBudget} (a bank of 0 MB is not the production default): refusing"; exit 2 }
"production default budget: $defaultBudget MB"

function Set-GatewayEnv([string]$gw) {
    # The environment a gateway starts with (it reads both switches when it starts): made in this one place, by the live legs and the dry run alike.
    # The bank budget is always set to the flat default (Z-330: unset is the rule's figure per job, which this plan does not measure); only gateway A turns the text cache off.
    $env:ZETHUS_NATIVE_RESIDENT_BUDGET_MB = "$defaultBudget"
    if ($gw -eq 'cacheoff') { $env:ZETHUS_TEXT_CACHE = 'off' } else { Remove-Item Env:ZETHUS_TEXT_CACHE -ErrorAction SilentlyContinue }
}
function Show-GatewayEnv {
    if ($env:ZETHUS_TEXT_CACHE) { $cache = "ZETHUS_TEXT_CACHE=$($env:ZETHUS_TEXT_CACHE)" } else { $cache = 'ZETHUS_TEXT_CACHE unset (cache on)' }
    if ($env:ZETHUS_NATIVE_RESIDENT_BUDGET_MB) { $budget = "ZETHUS_NATIVE_RESIDENT_BUDGET_MB=$($env:ZETHUS_NATIVE_RESIDENT_BUDGET_MB)" }
    else { $budget = "ZETHUS_NATIVE_RESIDENT_BUDGET_MB unset (the rule's own figure per job; the flat default is $defaultBudget MB)" }
    return "$cache, $budget"
}

if ($DryRun) {
    "--- dry run: nothing is started, no lease is taken, no file is written"
    foreach ($gw in $gateways) {
        Set-GatewayEnv $gw
        "gateway $(if ($gw -eq 'cacheoff') { 'A' } else { 'B' }) ($gw): $(Show-GatewayEnv)"
        foreach ($job in @($plan | Where-Object { $_.gw -eq $gw })) {
            if ($job.kind -eq 'h3' -and $h3Why) { "job $($job.id) [h3]: skipped - $h3Why"; continue }
            "job $($job.id) [$($job.kind), seed $($job.seed)]: python $((Get-RunnerArgs $job.kind $job.seed "${Tag}_$($job.id)") -join ' ')"
        }
    }
    if (-not $h3Why) { "job a4 stays in the plan unless its route check, which needs the live core, says the route is not hybrid" }
    exit 0
}

Set-Location $root
$env:TEMP = Join-Path $root 'Temp'; $env:TMP = $env:TEMP; $env:TMPDIR = $env:TEMP     # scratch never goes to the system drive (AGENTS.md rule 2)
$log = Join-Path $root "Temp\gateway_session\$Tag"
New-Item -ItemType Directory -Force -Path $log | Out-Null
if ($env:ZETHUS_PYTHON) { $py = $env:ZETHUS_PYTHON } else { $py = Join-Path $mainRoot 'backend\.venv\Scripts\python.exe' }
if (-not (Test-Path $py)) { "no ROCm interpreter at $py (set ZETHUS_PYTHON)"; exit 2 }
# Z-264: the session names the interpreter it ran under, so a receipt names it without anyone reading a process list (msg-157 section 5).
[pscustomobject]@{ script = $MyInvocation.MyCommand.Name; tag = "$Tag"; python = $py; started = (Get-Date).ToString('o') } | ConvertTo-Json | Set-Content -Encoding UTF8 (Join-Path $log 'session_info.json')
$lease = Join-Path $mainRoot 'tools\ops\gpu_lease.py'
if (-not (Test-Path $lease)) { "no gpu_lease.py in the shared checkout ($mainRoot)"; exit 2 }
if ($BinDir) { $bin = (Resolve-Path $BinDir).Path } else { $bin = Join-Path $mainRoot 'Temp\build\windows-msvc-hip-release\bin' }
if (-not (Test-Path (Join-Path $bin 'zethus-core.exe'))) { "no zethus-core.exe in $bin"; exit 2 }
if (-not (Test-Path (Join-Path $bin 'zethus_backend_hip.dll'))) { "no zethus_backend_hip.dll in $bin"; exit 2 }
$ltxFile = Join-Path $CkptsDir 'ltx_video\ltx_2_5\ltx-2.5-22b-distilled_diffusion_model_int8_convrot.safetensors'
if (-not (Test-Path $ltxFile)) { "the int8 LTX model is not in the checkpoint store ($ltxFile); pass -CkptsDir"; exit 2 }

if (-not $Reference) { $Reference = Join-Path $root 'outputs\receipts\20261031-081531_z205_adapter_baseline_pass.json' }
if (Test-Path $Reference) { "reference receipt: $Reference" } else { "no reference receipt at ${Reference} - the seed-424242 jobs will be compared with each other only (pass -Reference)"; $Reference = '' }

$pending = @(Get-ChildItem (Join-Path $mainRoot 'Temp\gpu_jobs\pending') -File -ErrorAction SilentlyContinue)
if ($pending.Count -gt 0 -and -not $IgnorePending) { "$($pending.Count) job(s) are filed for the card (first: $($pending[0].Name)); the queue decides who has it (or pass -IgnorePending, knowingly)"; exit 7 }
if (Get-Process zethus-core -ErrorAction SilentlyContinue) { "a zethus-core is already running; refusing to start a second one"; exit 4 }
. "$PSScriptRoot\gateway_guard.ps1"      # Test-NoZethusPython, Start-OwnGateway, Stop-OwnGateway: a session stops only a gateway it started (Z-195)
if (Get-NetTCPConnection -LocalPort 31100 -State Listen -ErrorAction SilentlyContinue) { "something already listens on 31100; refusing"; exit 4 }
if (-not (Test-NoZethusPython)) { exit 4 }

# a quiet CPU, recorded: a build or a test in flight is a loaded machine, and a timing taken against one is not a baseline
$buildNames = '^(cl|link|lld-link|ninja|cmake|ctest|msbuild|clang|clang\+\+|hipcc|nvcc|devenv)$'
$buildCommands = 'ctest|pytest|probe_[a-z_0-9]+\.py|ci_check\.py|land\.py|build\.ps1|cmake --build|ninja '
$busy = @(Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -match $buildNames } | ForEach-Object { "$($_.ProcessName) (pid $($_.Id))" })
# a build or a test command line counts only on an interpreter that runs it: an app host (an editor's or an agent harness's own process) keeps the
# text of a command it spawned in its own command line long after it is over, and that is not a load (Z-241's session met one)
$interpreters = '^(python|pythonw|powershell|pwsh|cmd)\.exe$'
$busy += @(Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessId -ne $PID -and $_.Name -match $interpreters -and $_.CommandLine -match $buildCommands -and $_.CommandLine -notmatch 'prestage_session' } |
    ForEach-Object { "$($_.Name) (pid $($_.ProcessId)): $($_.CommandLine.Substring(0, [Math]::Min(110, $_.CommandLine.Length)))" })
$cpuBefore = @{}; Get-Process -ErrorAction SilentlyContinue | ForEach-Object { $cpuBefore[$_.Id] = [double]$_.CPU }
Start-Sleep -Seconds 3
$busiest = @(Get-Process -ErrorAction SilentlyContinue | ForEach-Object {
        $was = if ($cpuBefore.ContainsKey($_.Id)) { $cpuBefore[$_.Id] } else { [double]$_.CPU }
        [pscustomobject]@{ name = $_.ProcessName; pid = $_.Id; pct = [math]::Round(([double]$_.CPU - $was) / (3 * [Environment]::ProcessorCount) * 100, 1) }
    } | Sort-Object pct -Descending | Select-Object -First 4)
"busiest processes by CPU over 3 s (% of the machine): $(($busiest | ForEach-Object { "$($_.name) $($_.pct)%" }) -join ', ')"
if ($busy.Count -gt 0) {
    "a build or a test is running: $($busy -join ' | ')"
    if (-not $IgnoreBusy) { "a timing taken against a loaded machine is not a baseline: wait for it (or pass -IgnoreBusy, knowingly)"; exit 8 }
}

# the core this tree describes (lineage of the last compiled-input commit, not a clock)
$fresh = & python (Join-Path $mainRoot 'tools\ops\core_freshness.py') (Join-Path $bin 'zethus-core.exe') --repo $mainRoot 2>&1
$freshExit = $LASTEXITCODE
$fresh | Out-File "$log\core_freshness.txt"
"core freshness against main's tree (exit $freshExit): $($fresh | Select-Object -First 1)"
if ($freshExit -ne 0 -and -not $AllowStaleCore) {
    "the core is not fresh against main's tree; the shared HIP set is rebuilt from main (native\tools\build.ps1 -Preset windows-msvc-hip-release) or pass -AllowStaleCore, knowingly"; exit 5
}
# host RAM: the int8 model, the Gemma encoder and the text pre-stage live in it, and a machine out of RAM pages to the system drive, which is small and shared
$freeRamGb = [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB, 1)
"free host RAM: $freeRamGb GB (the session wants at least $MinFreeRamGb)"
if ($freeRamGb -lt $MinFreeRamGb) { "not enough free host RAM; whoever holds it has to let go first (or lower -MinFreeRamGb, knowingly)"; exit 6 }

# what the numbers will belong to: the commit, and whether the file the plan names was modified (a modified engine_bridge.py is not a commit)
$head = (git -C $root rev-parse HEAD 2>$null)
$bridgeDirty = (@(git -C $root status --porcelain -- backend/app/engine/engine_bridge.py 2>$null)).Count -gt 0
$dirtyBackend = @(git -C $root status --porcelain -- backend native CMakeLists.txt 2>$null)
"tree: $root at $head; engine_bridge.py modified: $bridgeDirty; other modified files under backend/ and native/: $($dirtyBackend.Count)"

function Write-Utf8([string]$path, [string]$text) { [IO.File]::WriteAllText($path, $text, (New-Object System.Text.UTF8Encoding($false))) }
Write-Utf8 "$log\session_info.json" ((@{ tag = $Tag; run_root = $root; head = $head; engine_bridge_dirty = $bridgeDirty; dirty_files_under_backend_native = @($dirtyBackend)
        default_budget_mb = $defaultBudget; new_seed = $NewSeed; reference = $Reference; ckpts = $CkptsDir; bin = $bin; core_freshness_exit = $freshExit
        free_ram_gb = $freeRamGb; busiest_processes = @($busiest); build_or_test_running = @($busy); started = (Get-Date -Format 'o') }) | ConvertTo-Json -Depth 4)

python $lease status 2>&1 | Out-File "$log\lease_status_before.txt"
if ($PreflightOnly) {
    (Get-Content "$log\lease_status_before.txt" | Select-Object -First 1)
    "--- preflight only: every check before the lease passed; nothing was started and the lease was not taken"
    exit 0
}
python $lease acquire --agent cursor --task "Z-185 pre-stage attribution P0-1 ($Tag)" --min-dedicated-mb 8000 --min-shared-mb 3200 --ttl $LeaseTtlMin
if ($LASTEXITCODE -ne 0) { "lease not acquired (exit $LASTEXITCODE): not starting anything"; exit 3 }

# ---- the pieces the legs share. Output inside a function goes to the host: a function's value is what it returns, nothing else.
function Stop-Gateway {
    # Only the gateway this session started (the processes Start-OwnGateway recorded, each checked by pid and creation time), never other agents' python.
    # The core is not a child of it and stays.
    return (Stop-OwnGateway)
}

function Start-Gateway([string]$name) {
    $env:ZETHUS_PYTHON = $py
    Start-OwnGateway "$log\gateway_start_$name.log"
    $code = $LASTEXITCODE
    Get-Content "$log\gateway_start_$name.log" | Select-Object -Last 4 | Out-Host
    return ($code -eq 0)
}

function Get-HostMemory {
    # The host's memory at this moment, GB: available (free plus the standby file cache), free, standby, modified; $null where the counters are missing. A cold bank fill
    # reads the transformer's weights from the file cache or from the disk, so what the cache held when a job began belongs next to that job's timings (Z-195, 2026-10-31).
    $m = Get-CimInstance Win32_PerfRawData_PerfOS_Memory -ErrorAction SilentlyContinue
    if (-not $m) { return $null }
    return [ordered]@{
        available_gb = [math]::Round($m.AvailableBytes / 1GB, 1)
        free_gb      = [math]::Round($m.FreeAndZeroPageListBytes / 1GB, 1)
        standby_gb   = [math]::Round(($m.StandbyCacheCoreBytes + $m.StandbyCacheNormalPriorityBytes + $m.StandbyCacheReserveBytes) / 1GB, 1)
        modified_gb  = [math]::Round($m.ModifiedPageListBytes / 1GB, 1)
    }
}

function Invoke-Runner([string]$kind, [int]$seed, [string]$jobTag, [string]$runLog) {
    # The runner's console, one epoch-millisecond stamp in front of every line the moment it arrives. PYTHONUNBUFFERED, or the lines arrive in one burst at exit.
    $runnerArgs = Get-RunnerArgs $kind $seed $jobTag
    $env:PYTHONUNBUFFERED = '1'
    $writer = New-Object System.IO.StreamWriter($runLog, $false, (New-Object System.Text.UTF8Encoding($false)))
    $writer.AutoFlush = $true
    $exit = 1
    try {
        & $py @runnerArgs 2>&1 | ForEach-Object {
            $text = "$_"
            $writer.WriteLine(('{0} {1}' -f [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds(), $text))
            if ($text -match '^\s*(\[dispatch\]|--\s|receipt:|\[VERDICT|\[FAIL|\[vram_violation|\[cancel)') { Write-Host $text }
        }
        $exit = $LASTEXITCODE
    } finally { $writer.Dispose() }
    return $exit
}

$core = $null; $failed = $false
$legs = New-Object System.Collections.ArrayList
$skipped = New-Object System.Collections.ArrayList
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
    if (-not $ready) { "core did not become ready"; Get-Content "$log\core_stderr.log" -Tail 10; $failed = $true; exit 1 }
    (Get-Content "$log\core_stdout.log" | Select-String 'core_ready' | Select-Object -First 1).Line
    & "$bin\zethus-core.exe" --version 2>&1 | Select-Object -First 1

    "--- route checks (CPU, the repo's own routing against the live core)"
    & $py "$PSScriptRoot\route_check.py" *> "$log\route_check_ltx.log"
    $routeExit = $LASTEXITCODE
    Get-Content "$log\route_check_ltx.log" | Select-Object -Last 3
    if ($routeExit -ne 0) { "route check failed: the gateway would not choose hybrid for the LTX model"; $failed = $true; exit 1 }
    if (-not $h3Why) {
        & $py "$PSScriptRoot\route_check.py" --model $h3Model *> "$log\route_check_h3.log"
        if ($LASTEXITCODE -ne 0) { $h3Why = "the route check for $h3Model is not hybrid on this core: $((Get-Content "$log\route_check_h3.log" | Select-Object -Last 1))" }
        Get-Content "$log\route_check_h3.log" | Select-Object -Last 3
    }
    if ($h3Why) { "a4 (H3) is skipped: $h3Why"; [void]$skipped.Add([ordered]@{ id = 'a4'; reason = $h3Why }) }

    $abort = $false      # $failed marks the session red; $abort stops the legs (a lost H3 job turns the session red and still lets the LTX jobs run)
    foreach ($gw in $gateways) {
        if ($abort) { break }
        if ($core.HasExited) { "the core is gone ($($core.ExitCode)): stopping"; $failed = $true; break }
        Set-GatewayEnv $gw
        "=== gateway $(if ($gw -eq 'cacheoff') { 'A' } else { 'B' }) ($gw): $(Show-GatewayEnv)"
        if (-not (Start-Gateway $gw)) { "gateway did not become healthy"; $failed = $true; $abort = $true; break }
        foreach ($job in @($plan | Where-Object { $_.gw -eq $gw })) {
            if ($job.kind -eq 'h3' -and $h3Why) { continue }
            $jobTag = "${Tag}_$($job.id)"
            $runLog = "$log\run_$($job.id).log"
            "--- $($job.id) ($($job.kind), seed $($job.seed), $gw): $jobTag"
            $memBefore = Get-HostMemory
            if ($memBefore) { "host memory before $($job.id): available $($memBefore.available_gb) GB, free $($memBefore.free_gb) GB, standby $($memBefore.standby_gb) GB, modified $($memBefore.modified_gb) GB" }
            $legExit = Invoke-Runner $job.kind $job.seed $jobTag $runLog
            "runner exit: $legExit"
            $receipt = ''
            $line = Select-String -Path $runLog -Pattern '^\d+\s+\s*receipt:\s*(.+)$' -ErrorAction SilentlyContinue | Select-Object -Last 1
            if ($line) { $receipt = $line.Matches[0].Groups[1].Value.Trim() }
            [void]$legs.Add([ordered]@{ id = $job.id; gw = $job.gw; kind = $job.kind; seed = $job.seed; tag = $jobTag; receipt = $receipt; runlog = $runLog; exit = $legExit
                                       host_memory_before = $memBefore })
            if ($legExit -ne 0 -or -not $receipt) {
                $failed = $true
                # the H3 job is the one the session can lose and still hold the LTX measurement: go on to gateway B, the check will name the failure
                if ($job.kind -eq 'h3' -and $receipt -and -not $core.HasExited) { "the H3 job did not end well: the LTX jobs go on, the check will say so" }
                else { "the runner did not end well: stopping here, the card is released"; $abort = $true; break }
            }
            Start-Sleep -Seconds $GapSec
        }
        [void](Stop-Gateway)
        Copy-Item (Join-Path $root 'backend\logs\backend-31100.log') "$log\gateway_$gw.log" -ErrorAction SilentlyContinue
    }
    Remove-Item Env:ZETHUS_TEXT_CACHE -ErrorAction SilentlyContinue

    # did code the session runs move on the tree while it ran (a landing)? a docs-only commit does not count
    $changedDuring = @(git -C $root diff --name-only $head HEAD -- backend native CMakeLists.txt tools/ops/run_generation_test.py 2>$null)
    if ($changedDuring.Count -gt 0) { "files changed on the tree while the session ran: $($changedDuring -join ', ')" }
    Write-Utf8 "$log\legs.json" (([ordered]@{ tag = $Tag; core_pid = $core.Id; budget_mb = $defaultBudget; head = $head; engine_bridge_dirty = $bridgeDirty; new_seed = $NewSeed
            code_changed_during = @($changedDuring); skipped = @($skipped); legs = @($legs) }) | ConvertTo-Json -Depth 6)
    if ($legs.Count -gt 0) {
        "--- prestage_check (CPU)"
        $checkArgs = @("$PSScriptRoot\prestage_check.py", '--legs', "$log\legs.json", '--budget-mb', "$defaultBudget", '--receipts-dir', (Join-Path $root 'outputs\receipts'))
        if ($Reference) { $checkArgs += @('--reference', $Reference) }
        & $py @checkArgs *> "$log\prestage_check.log"
        $checkExit = $LASTEXITCODE
        Get-Content "$log\prestage_check.log" | Select-Object -Last 70
        "prestage_check exit: $checkExit"
        if ($checkExit -ne 0) { $failed = $true }
    } else { "no job ran: prestage_check not run"; $failed = $true }
}
finally {
    "--- teardown"
    [void](Stop-Gateway)
    if ($core -and -not $core.HasExited) { Stop-Process -Id $core.Id -Force }
    Start-Sleep -Seconds 2
    Copy-Item (Join-Path $root 'backend\logs\backend-31100.log') "$log\gateway_last.log" -ErrorAction SilentlyContinue
    $shimLines = @(Select-String -Path "$log\gateway_*.log" -Pattern '\[rehearsal-shim\]' -ErrorAction SilentlyContinue).Count
    "rehearsal-shim lines in the gateway logs: $shimLines (an official run must show 0)"
    foreach ($leg in $legs) { "receipt $($leg.id): $($leg.receipt)" }
    python $lease release --agent cursor
    python $lease status 2>&1 | Out-File "$log\lease_status_after.txt"
    Remove-Item Env:ZETHUS_GPU_LEASE_HELD, Env:ZETHUS_CKPTS_DIR, Env:ZETHUS_NATIVE_RESIDENT_BUDGET_MB, Env:ZETHUS_TEXT_CACHE -ErrorAction SilentlyContinue
    "session done; failed=$failed; logs: $log"
}
if ($failed) { exit 1 }

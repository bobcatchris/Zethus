# One leased Z-241 session: a job's staging directory is gone after the job (the post-fix receipt Z-241 closes on), through the real gateway.
#
# lease -> HIP core -> route check -> plant the janitor's probe -> gateway A with the text cache OFF -> r1 -> stop it -> gateway B on the product
# default -> r2 r3 -> clean up -> release_check.py -> teardown.
#
# Z-241 (QA, 10:27): the LTX route made Temp\ipc_staging\<job>\ for the text states it hands the core and never removed it; every cache-off or
# uncommitted LTX job left 735 MiB behind for good. The fix (dispatch_generate's wrapper in engine_bridge.py, the janitor in ipc\staging.py)
# removes a job's own directory when the job ends and ages out the gateway's orphans a day old. The row closes on a receipt that shows a
# job's directory gone after it. This session runs the three jobs that show it, on the hybrid route at the production default:
#
#   gateway A   ZETHUS_TEXT_CACHE=off     r1 LTX 640x384x17, seed 424242, the frozen workload    (nothing links its staged text: before the fix 735 MiB stayed)
#   gateway B   (unset: the product default)
#                                         r2 the same job with a prompt the cache has never seen (a miss: its staged text is linked into the cache)
#                                         r3 the same job again                                  (a hit: the entry r2's release must have left whole)
#
# and before gateway A starts, three directories planted in Temp\ipc_staging (the janitor runs before every job, through the live gateway):
# zethus_job_z241_orphan and z241-hand-named, both given a last-write time three days back (the orphan must be gone after r1, the hand-named
# one must stay: the janitor touches only the gateway's own names), and zethus_job_z241_young, made now (too young to touch). The script
# removes whatever is left of the three when the legs are done. release_check.py then holds the receipts AND the disk to the row's sentence.
#
# r2's prompt carries this session's -Tag, so a cache that has never seen it is a property of the tag: rerun with a new -Tag, or r2 is a
# hit (the check says so and fails).
#
# What the session leaves on the volume is its own text-cache entry: r2's miss wrote 735 MiB under a prompt that carries the session's -Tag, so nothing
# will hit it again, and the cache has no cap (Z-197). release_check.py gives it back once the verdict is PASS (--remove-cache-entry: r2's own entry
# only, never r1's, whose prompt is the frozen one other sessions hit); a FAIL keeps it for whoever reads the failure. -KeepCacheEntry keeps it anyway.
#
# -DryRun prints the plan (the gateways' environments, the three runner command lines, the planted directories) and exits 0 without a
# lease, a process, a file or a look at the machine's state: it is what the check's self-test runs, so the command lines cannot drift.
#
# Everything is released in the finally block; nothing here edits a repository file. Needs the ROCm interpreter (ZETHUS_PYTHON, default
# G:\1ai\Wan2GP\wan2gp-env\Scripts\python.exe) and a built HIP core (native\tools\build.ps1 -Preset windows-msvc-hip-release, from a clean
# tree: -BinDir names another build); do not rebuild the HIP core while this runs (the exe is locked). The core must be the one main
# describes (core_freshness.py runs first; -AllowStaleCore overrides it knowingly). A filed daemon job in Temp\gpu_jobs\pending stops the
# session before the lease: the queue decides who has the card (-IgnorePending overrides it). The tree the gateway runs must hold the fix
# (the script refuses a HEAD without it). Roughly ten minutes of card, the two cold loads most of it.
#
# A quiet CPU. A build or a test running (cl, link, ninja, cmake, ctest, pytest, a probe, land.py) stops the session before the lease
# (-IgnoreBusy overrides it, knowingly): the machine's load is part of what a job's wall time is, and this session keeps its receipts to
# the same standard as the timing ones.
#
# Where it runs. -RunRoot names the tree whose gateway, caches, outputs and logs the session uses. The default is the MAIN checkout (not the
# tree this script is in): the gateway's worker imports transformers, which imports flash_attn, which makes triton compile its hip_utils.c at
# the first import, and only the main checkout's Temp\triton-cache holds a build that works here. The lease comes from the shared checkout's
# gpu_lease.py either way; the script, the check and their receipts' destination follow from the run root.
#
# -PreflightOnly runs every check that comes before the lease (the filed queue, a running core, the port, a quiet CPU, the core's freshness,
# free RAM, the commit, the fix, the staging directory's gateway job directories), writes session_info.json and exits 0: the facts an ACQUIRE
# INTENT quotes, read by the script that will rely on them.
#
#   release_session.ps1                       # Tag z241_release, run from the main checkout
#   release_session.ps1 -DryRun               # the plan, nothing started
#   release_session.ps1 -PreflightOnly        # the pre-lease facts, nothing started, no lease
param(
    [string]$Tag = "z241_release",
    [string]$RunRoot = "",            # the tree whose gateway, caches, outputs and logs the session uses (default: the main checkout, see above)
    [int]$GapSec = 5,                 # between jobs
    [string]$BinDir = "",             # the bin directory of the core build to serve (default: the shared checkout's HIP release set)
    [string]$CkptsDir = "",           # the checkpoint store (default: this tree's ckpts when it holds weights, else the shared checkout's)
    [string]$Reference = "",          # a receipt of an earlier job of the frozen LTX workload whose latent bytes r1 must reproduce
                                      # (default: the Z-205 baseline's, whose digests are the Z-094 pass's and the Z-188 session's too)
    [switch]$KeepCacheEntry,          # leave r2's text-cache entry on the volume after the check (default: removed once the verdict is PASS)
    [switch]$DryRun,                  # print the plan and exit 0: no lease, no process, no file
    [switch]$PreflightOnly,           # run every check before the lease, then exit 0: no lease, no process
    [switch]$AllowStaleCore,
    [switch]$IgnorePending,
    [switch]$IgnoreBusy,
    [double]$MinFreeRamGb = 30,       # free host RAM the session needs before it takes the card
    [int]$TimeoutSec = 900,
    [int]$LeaseTtlMin = 30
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

$ltxModel = 'ltx-2.5-22b-distilled_diffusion_model_int8_convrot'
$promptFrozen = 'a red bicycle rolling down a cobbled street at sunset, brass bell ringing twice, camera tracking alongside, warm rim light, fine dust in the air'
$promptNew = "a green kayak drifting through morning fog on a still lake, a heron lifting off the water, soft diffused light, slow dolly forward (session $Tag)"
# the Studio's own default (frontend/src/store/useSettingsStore.ts DEFAULT_NEGATIVE_PROMPT): release_check.py holds every job to it
$negative = 'blurry, low quality, artifacts, watermark'

function Get-RunnerArgs([string]$prompt, [string]$jobTag) {
    # the one place a job's command line is made: the live legs and the dry run both read it
    return @('tools/ops/run_generation_test.py', '--model', $ltxModel, '--prompt', $prompt, '--negative', $negative, '--resolution', '640x384', '--frames', '17',
             '--steps', '8', '--seed', '424242', '--timeout', "$TimeoutSec", '--expect-engine', 'hybrid', '--tag', $jobTag)
}
$plan = @(
    @{ id = 'r1'; gw = 'cacheoff'; prompt = $promptFrozen },
    @{ id = 'r2'; gw = 'cacheon';  prompt = $promptNew },
    @{ id = 'r3'; gw = 'cacheon';  prompt = $promptNew }
)
$gateways = @('cacheoff', 'cacheon')

# the janitor's probe (release_check.py's constants are these): two directories given a last-write time three days back, one made now
$stagingRoot = Join-Path $root 'Temp\ipc_staging'
$orphanName = 'zethus_job_z241_orphan'
$handNamedName = 'z241-hand-named'
$youngName = 'zethus_job_z241_young'
$plants = @(
    @{ name = $orphanName; hours = 72 },
    @{ name = $handNamedName; hours = 72 },
    @{ name = $youngName; hours = 0 }
)

# The gateway reads these switches when it starts, so the environment is cleared here (a stale export would make both gateways the same one, or
# keep every job's staging directory, which is the thing under test) and only gateway A gets the cache switch.
Remove-Item Env:ZETHUS_NATIVE_RESIDENT_BUDGET_MB, Env:ZETHUS_TEXT_CACHE, Env:ZETHUS_KEEP_H3_STAGING -ErrorAction SilentlyContinue

function Set-GatewayEnv([string]$gw) {
    # The environment a gateway starts with: made in this one place, by the live legs and the dry run alike. The bank budget is never set (the product
    # default), no job's staging is kept (ZETHUS_KEEP_H3_STAGING), and only gateway A turns the text cache off.
    Remove-Item Env:ZETHUS_NATIVE_RESIDENT_BUDGET_MB, Env:ZETHUS_KEEP_H3_STAGING -ErrorAction SilentlyContinue
    if ($gw -eq 'cacheoff') { $env:ZETHUS_TEXT_CACHE = 'off' } else { Remove-Item Env:ZETHUS_TEXT_CACHE -ErrorAction SilentlyContinue }
}
function Show-GatewayEnv {
    if ($env:ZETHUS_TEXT_CACHE) { $cache = "ZETHUS_TEXT_CACHE=$($env:ZETHUS_TEXT_CACHE)" } else { $cache = 'ZETHUS_TEXT_CACHE unset (cache on)' }
    if ($env:ZETHUS_NATIVE_RESIDENT_BUDGET_MB) { $budget = "ZETHUS_NATIVE_RESIDENT_BUDGET_MB=$($env:ZETHUS_NATIVE_RESIDENT_BUDGET_MB)" }
    else { $budget = 'ZETHUS_NATIVE_RESIDENT_BUDGET_MB unset (the product default)' }
    if ($env:ZETHUS_KEEP_H3_STAGING) { $keep = "ZETHUS_KEEP_H3_STAGING=$($env:ZETHUS_KEEP_H3_STAGING)" } else { $keep = 'ZETHUS_KEEP_H3_STAGING unset' }
    return "$cache, $budget, $keep"
}

if ($DryRun) {
    "--- dry run: nothing is started, no lease is taken, no file is written"
    foreach ($gw in $gateways) {
        Set-GatewayEnv $gw
        "gateway $(if ($gw -eq 'cacheoff') { 'A' } else { 'B' }) ($gw): $(Show-GatewayEnv)"
        foreach ($job in @($plan | Where-Object { $_.gw -eq $gw })) {
            "job $($job.id) [seed 424242]: python $((Get-RunnerArgs $job.prompt "${Tag}_$($job.id)") -join ' ')"
        }
    }
    foreach ($plant in $plants) { "plant: $($plant.name) aged $($plant.hours) h" }
    "in: $stagingRoot"
    if ($KeepCacheEntry) { "cache entry: r2's is kept (-KeepCacheEntry)" } else { "cache entry: r2's is removed once the check passes (its prompt carries the session's tag: nothing will hit it again)" }
    exit 0
}

Set-Location $root
$env:TEMP = Join-Path $root 'Temp'; $env:TMP = $env:TEMP; $env:TMPDIR = $env:TEMP     # scratch never goes to the system drive (AGENTS.md rule 2)
$log = Join-Path $root "Temp\gateway_session\$Tag"
New-Item -ItemType Directory -Force -Path $log | Out-Null
if ($env:ZETHUS_PYTHON) { $py = $env:ZETHUS_PYTHON } else { $py = 'G:\1ai\Wan2GP\wan2gp-env\Scripts\python.exe' }
if (-not (Test-Path $py)) { "no ROCm interpreter at $py (set ZETHUS_PYTHON)"; exit 2 }
$lease = Join-Path $mainRoot 'tools\ops\gpu_lease.py'
if (-not (Test-Path $lease)) { "no gpu_lease.py in the shared checkout ($mainRoot)"; exit 2 }
if ($BinDir) { $bin = (Resolve-Path $BinDir).Path } else { $bin = Join-Path $mainRoot 'Temp\build\windows-msvc-hip-release\bin' }
if (-not (Test-Path (Join-Path $bin 'zethus-core.exe'))) { "no zethus-core.exe in $bin"; exit 2 }
if (-not (Test-Path (Join-Path $bin 'zethus_backend_hip.dll'))) { "no zethus_backend_hip.dll in $bin"; exit 2 }
$ltxFile = Join-Path $CkptsDir 'ltx_video\ltx_2_5\ltx-2.5-22b-distilled_diffusion_model_int8_convrot.safetensors'
if (-not (Test-Path $ltxFile)) { "the int8 LTX model is not in the checkpoint store ($ltxFile); pass -CkptsDir"; exit 2 }

if (-not $Reference) { $Reference = Join-Path $root 'outputs\receipts\20261031-081531_z205_adapter_baseline_pass.json' }
if (Test-Path $Reference) { "reference receipt: $Reference" } else { "no reference receipt at ${Reference} - r1's latents will not be compared with an earlier session's (pass -Reference)"; $Reference = '' }

$pending = @(Get-ChildItem (Join-Path $mainRoot 'Temp\gpu_jobs\pending') -File -ErrorAction SilentlyContinue)
if ($pending.Count -gt 0 -and -not $IgnorePending) { "$($pending.Count) job(s) are filed for the card (first: $($pending[0].Name)); the queue decides who has it (or pass -IgnorePending, knowingly)"; exit 7 }
if (Get-Process zethus-core -ErrorAction SilentlyContinue) { "a zethus-core is already running; refusing to start a second one"; exit 4 }
if (Get-NetTCPConnection -LocalPort 31100 -State Listen -ErrorAction SilentlyContinue) { "something already listens on 31100; refusing"; exit 4 }

# a quiet CPU, recorded: a build or a test in flight is a loaded machine
$buildNames = '^(cl|link|lld-link|ninja|cmake|ctest|msbuild|clang|clang\+\+|hipcc|nvcc|devenv)$'
$buildCommands = 'ctest|pytest|probe_[a-z_0-9]+\.py|ci_check\.py|land\.py|build\.ps1|cmake --build|ninja '
$busy = @(Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -match $buildNames } | ForEach-Object { "$($_.ProcessName) (pid $($_.Id))" })
# a build or a test command line counts only on an interpreter that runs it: an app host (an editor's or an agent harness's own process) keeps the
# text of a command it spawned in its own command line long after it is over, and that is not a load
$interpreters = '^(python|pythonw|powershell|pwsh|cmd)\.exe$'
$busy += @(Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessId -ne $PID -and $_.Name -match $interpreters -and $_.CommandLine -match $buildCommands -and $_.CommandLine -notmatch 'release_session' } |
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
    if (-not $IgnoreBusy) { "wait for it (or pass -IgnoreBusy, knowingly)"; exit 8 }
}

# the core this tree describes (lineage of the last compiled-input commit, not a clock)
$fresh = & python (Join-Path $mainRoot 'tools\ops\core_freshness.py') (Join-Path $bin 'zethus-core.exe') --repo $mainRoot 2>&1
$freshExit = $LASTEXITCODE
$fresh | Out-File "$log\core_freshness.txt"
"core freshness against main's tree (exit $freshExit): $($fresh | Select-Object -First 1)"
if ($freshExit -ne 0 -and -not $AllowStaleCore) {
    "the core is not fresh against main's tree; rebuild the HIP set from a clean tree (native\tools\build.ps1 -Preset windows-msvc-hip-release, -BinDir for another build) or pass -AllowStaleCore, knowingly"; exit 5
}
# host RAM: the int8 model and the Gemma encoder live in it, and a machine out of RAM pages to the system drive, which is small and shared
$freeRamGb = [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB, 1)
"free host RAM: $freeRamGb GB (the session wants at least $MinFreeRamGb)"
if ($freeRamGb -lt $MinFreeRamGb) { "not enough free host RAM; whoever holds it has to let go first (or lower -MinFreeRamGb, knowingly)"; exit 6 }

# what the receipts will belong to: the commit, whether it holds the fix, and whether the files the fix lives in were modified
$head = (git -C $root rev-parse HEAD 2>$null)
$fixFiles = @('backend/app/engine/engine_bridge.py', 'backend/app/engine/h3_hybrid.py', 'backend/app/engine/ipc/staging.py')
$fixDirty = (@(git -C $root status --porcelain -- $fixFiles 2>$null)).Count -gt 0
$stagingSource = (git -C $root show 'HEAD:backend/app/engine/ipc/staging.py' 2>$null) -join "`n"
$fixPresent = ($stagingSource -match 'def remove_stage_dir') -and ($stagingSource -match 'def sweep_stale')
$dirtyBackend = @(git -C $root status --porcelain -- backend native CMakeLists.txt 2>$null)
"tree: $root at $head; the Z-241 fix is in HEAD: $fixPresent; the files it lives in are modified: $fixDirty; other modified files under backend/ and native/: $($dirtyBackend.Count)"
if (-not $fixPresent) { "this tree's HEAD does not hold the Z-241 fix (backend\app\engine\ipc\staging.py has no remove_stage_dir and sweep_stale): land it first"; exit 9 }
if ($fixDirty) { "a file the fix lives in is modified in this tree: the receipts would belong to no commit"; exit 9 }

# the gateway's own job directories already in the staging root: the janitor removes the ones a day old at the first job
$existing = @(Get-ChildItem $stagingRoot -Directory -ErrorAction SilentlyContinue | Where-Object { $_.Name -like 'zethus_job_*' })
$stale = @($existing | Where-Object { ((Get-Date) - $_.LastWriteTime).TotalHours -gt 24 })
"gateway job directories in ${stagingRoot} now: $($existing.Count); a day old or more (the janitor removes them at the first job): $($stale.Count)"

function Write-Utf8([string]$path, [string]$text) { [IO.File]::WriteAllText($path, $text, (New-Object System.Text.UTF8Encoding($false))) }
Write-Utf8 "$log\session_info.json" ((@{ tag = $Tag; run_root = $root; head = $head; fix_present = $fixPresent; fix_files_dirty = $fixDirty
        dirty_files_under_backend_native = @($dirtyBackend); reference = $Reference; ckpts = $CkptsDir; bin = $bin; core_freshness_exit = $freshExit
        free_ram_gb = $freeRamGb; busiest_processes = @($busiest); build_or_test_running = @($busy)
        staging_job_directories = @($existing | ForEach-Object { $_.Name }); staging_job_directories_a_day_old = @($stale | ForEach-Object { $_.Name })
        started = (Get-Date -Format 'o') }) | ConvertTo-Json -Depth 4)

python $lease status 2>&1 | Out-File "$log\lease_status_before.txt"
if ($PreflightOnly) {
    (Get-Content "$log\lease_status_before.txt" | Select-Object -First 1)
    "--- preflight only: every check before the lease passed; nothing was started and the lease was not taken"
    exit 0
}
python $lease acquire --agent cursor --task "Z-241 staging release receipt ($Tag)" --min-dedicated-mb 8000 --min-shared-mb 3200 --ttl $LeaseTtlMin
if ($LASTEXITCODE -ne 0) { "lease not acquired (exit $LASTEXITCODE): not starting anything"; exit 3 }

# ---- the pieces the legs share. Output inside a function goes to the host: a function's value is what it returns, nothing else.
function Stop-Gateway {
    # Only our own gateway tree: the uvicorn process and everything it spawned (the worker). Never other agents' python. The core is not a child of it and stays.
    Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -match 'uvicorn app\.main' } |
        ForEach-Object { taskkill /PID $_.ProcessId /T /F *> $null }
    for ($n = 0; $n -lt 30; $n++) {
        $left = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue |
            Where-Object { $_.CommandLine -match 'uvicorn app\.main|multiprocessing\.spawn|app\.engine' })
        $listening = Get-NetTCPConnection -LocalPort 31100 -State Listen -ErrorAction SilentlyContinue
        if ($left.Count -eq 0 -and -not $listening) { return $true }
        Start-Sleep -Seconds 1
    }
    return $false
}

function Start-Gateway([string]$name) {
    $env:ZETHUS_PYTHON = $py
    powershell -NoProfile -File tools\ops\start_backend.ps1 *> "$log\gateway_start_$name.log"
    $code = $LASTEXITCODE
    Get-Content "$log\gateway_start_$name.log" | Select-Object -Last 4 | Out-Host
    return ($code -eq 0)
}

function Invoke-Runner([string]$prompt, [string]$jobTag, [string]$runLog) {
    # The runner's console, one epoch-millisecond stamp in front of every line the moment it arrives. PYTHONUNBUFFERED, or the lines arrive in one burst at exit.
    $runnerArgs = Get-RunnerArgs $prompt $jobTag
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

function Get-JobDirNames([string]$directory, [string[]]$except) {
    # the gateway's own job directories in the staging root, by name (the planted ones are named in $except)
    if (-not (Test-Path $directory)) { return @() }
    return @(Get-ChildItem $directory -Directory -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -like 'zethus_job_*' -and $except -notcontains $_.Name } | ForEach-Object { $_.Name } | Sort-Object)
}

function New-PlantedDir([string]$name, [double]$hours) {
    # a directory with one small file in it, its last-write time (file and directory both: the janitor takes the newest) set back by $hours
    $dir = Join-Path $stagingRoot $name
    if (Test-Path $dir) { Remove-Item -Recurse -Force $dir -ErrorAction SilentlyContinue }
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    $file = Join-Path $dir 'plant.bin'
    [IO.File]::WriteAllBytes($file, (New-Object byte[] 4096))
    $when = (Get-Date).AddHours(-$hours)
    (Get-Item $file).LastWriteTime = $when
    (Get-Item $file).CreationTime = $when
    (Get-Item $dir).LastWriteTime = $when
    (Get-Item $dir).CreationTime = $when
}

$core = $null; $failed = $false
$legs = New-Object System.Collections.ArrayList
$plantNames = @($plants | ForEach-Object { $_.name })
$stagingBefore = @(Get-JobDirNames $stagingRoot $plantNames)
$stagingAfter = @()
$janitor = [ordered]@{ orphan = $orphanName; orphan_aged_hours = 72; orphan_before = $false; orphan_after_r1 = $null
                       hand_named = $handNamedName; hand_named_before = $false; hand_named_after_r1 = $null
                       young = $youngName; young_before = $false; young_after_r1 = $null }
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

    "--- route check (CPU, the repo's own routing against the live core)"
    & $py "$PSScriptRoot\route_check.py" *> "$log\route_check_ltx.log"
    $routeExit = $LASTEXITCODE
    Get-Content "$log\route_check_ltx.log" | Select-Object -Last 3
    if ($routeExit -ne 0) { "route check failed: the gateway would not choose hybrid for the LTX model"; $failed = $true; exit 1 }

    # the janitor's probe goes in before the first gateway starts: the janitor runs before every job's staging, so r1's dispatch is the one that meets it
    "--- planting the janitor's probe in $stagingRoot (the gateway job directories there before: $($stagingBefore.Count))"
    New-Item -ItemType Directory -Force -Path $stagingRoot | Out-Null
    foreach ($plant in $plants) { New-PlantedDir $plant.name $plant.hours }
    $janitor.orphan_before = Test-Path (Join-Path $stagingRoot $orphanName)
    $janitor.hand_named_before = Test-Path (Join-Path $stagingRoot $handNamedName)
    $janitor.young_before = Test-Path (Join-Path $stagingRoot $youngName)
    "planted: orphan $($janitor.orphan_before), hand-named $($janitor.hand_named_before), young $($janitor.young_before)"

    $abort = $false
    foreach ($gw in $gateways) {
        if ($abort) { break }
        if ($core.HasExited) { "the core is gone ($($core.ExitCode)): stopping"; $failed = $true; break }
        Set-GatewayEnv $gw
        "=== gateway $(if ($gw -eq 'cacheoff') { 'A' } else { 'B' }) ($gw): $(Show-GatewayEnv)"
        if (-not (Start-Gateway $gw)) { "gateway did not become healthy"; $failed = $true; $abort = $true; break }
        foreach ($job in @($plan | Where-Object { $_.gw -eq $gw })) {
            $jobTag = "${Tag}_$($job.id)"
            $runLog = "$log\run_$($job.id).log"
            "--- $($job.id) ($gw): $jobTag"
            $legExit = Invoke-Runner $job.prompt $jobTag $runLog
            "runner exit: $legExit"
            $receipt = ''
            $line = Select-String -Path $runLog -Pattern '^\d+\s+\s*receipt:\s*(.+)$' -ErrorAction SilentlyContinue | Select-Object -Last 1
            if ($line) { $receipt = $line.Matches[0].Groups[1].Value.Trim() }
            [void]$legs.Add([ordered]@{ id = $job.id; gw = $job.gw; kind = 'ltx'; seed = 424242; tag = $jobTag; receipt = $receipt; runlog = $runLog; exit = $legExit })
            if ($job.id -eq 'r1') {
                # what the janitor did, read off the disk the moment the first job is over
                $janitor.orphan_after_r1 = Test-Path (Join-Path $stagingRoot $orphanName)
                $janitor.hand_named_after_r1 = Test-Path (Join-Path $stagingRoot $handNamedName)
                $janitor.young_after_r1 = Test-Path (Join-Path $stagingRoot $youngName)
                "after r1: orphan still there $($janitor.orphan_after_r1), hand-named $($janitor.hand_named_after_r1), young $($janitor.young_after_r1)"
            }
            if ($legExit -ne 0 -or -not $receipt) {
                $failed = $true
                "the runner did not end well: stopping here, the card is released"; $abort = $true; break
            }
            Start-Sleep -Seconds $GapSec
        }
        [void](Stop-Gateway)
        Copy-Item (Join-Path $root 'backend\logs\backend-31100.log') "$log\gateway_$gw.log" -ErrorAction SilentlyContinue
    }
    Remove-Item Env:ZETHUS_TEXT_CACHE -ErrorAction SilentlyContinue

    # no gateway runs now: the planted directories that are left go, and the staging root is listed for the check
    foreach ($plant in $plants) {
        $left = Join-Path $stagingRoot $plant.name
        if (Test-Path $left) { Remove-Item -Recurse -Force $left -ErrorAction SilentlyContinue }
    }
    $stagingAfter = @(Get-JobDirNames $stagingRoot $plantNames)
    "gateway job directories in the staging root after the session: $($stagingAfter.Count) (before: $($stagingBefore.Count))"

    # did code the session runs move on the tree while it ran (a landing)? a docs-only commit does not count
    $changedDuring = @(git -C $root diff --name-only $head HEAD -- backend native CMakeLists.txt tools/ops/run_generation_test.py 2>$null)
    if ($changedDuring.Count -gt 0) { "files changed on the tree while the session ran: $($changedDuring -join ', ')" }
    Write-Utf8 "$log\legs.json" (([ordered]@{ tag = $Tag; core_pid = $core.Id; head = $head; fix_present = $fixPresent; fix_files_dirty = $fixDirty
            code_changed_during = @($changedDuring); staging_before = @($stagingBefore); staging_after = @($stagingAfter); janitor_probe = $janitor
            legs = @($legs) }) | ConvertTo-Json -Depth 6)
    if ($legs.Count -gt 0) {
        "--- release_check (CPU)"
        $checkArgs = @("$PSScriptRoot\release_check.py", '--legs', "$log\legs.json", '--receipts-dir', (Join-Path $root 'outputs\receipts'))
        if ($Reference) { $checkArgs += @('--reference', $Reference) }
        if (-not $KeepCacheEntry) { $checkArgs += '--remove-cache-entry' }
        & $py @checkArgs *> "$log\release_check.log"
        $checkExit = $LASTEXITCODE
        Get-Content "$log\release_check.log" | Select-Object -Last 60
        "release_check exit: $checkExit"
        if ($checkExit -ne 0) { $failed = $true }
    } else { "no job ran: release_check not run"; $failed = $true }
}
finally {
    "--- teardown"
    [void](Stop-Gateway)
    foreach ($plant in $plants) {
        $left = Join-Path $stagingRoot $plant.name
        if (Test-Path $left) { Remove-Item -Recurse -Force $left -ErrorAction SilentlyContinue }
    }
    if ($core -and -not $core.HasExited) { Stop-Process -Id $core.Id -Force }
    Start-Sleep -Seconds 2
    Copy-Item (Join-Path $root 'backend\logs\backend-31100.log') "$log\gateway_last.log" -ErrorAction SilentlyContinue
    foreach ($leg in $legs) { "receipt $($leg.id): $($leg.receipt)" }
    python $lease release --agent cursor
    python $lease status 2>&1 | Out-File "$log\lease_status_after.txt"
    Remove-Item Env:ZETHUS_GPU_LEASE_HELD, Env:ZETHUS_CKPTS_DIR, Env:ZETHUS_NATIVE_RESIDENT_BUDGET_MB, Env:ZETHUS_TEXT_CACHE, Env:ZETHUS_KEEP_H3_STAGING -ErrorAction SilentlyContinue
    "session done; failed=$failed; logs: $log"
}
if ($failed) { exit 1 }

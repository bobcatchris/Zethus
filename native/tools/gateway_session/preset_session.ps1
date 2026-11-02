# One leased Z-247 session: the live proof that `preset: fast` expands on a real render, through the real gateway.
#
# lease -> HIP core (connected, so the catalogue can ask it about adapters) -> gateway on the product defaults -> the catalogue read -> the recipe
# job -> the control job -> preset_check.py -> teardown.
#
# Z-247 (Argon msg-065, specified in msg-077 section 3): the gateway's expansion of `preset: fast` (studio_presets.expand_preset, Z-187), the drawer's
# Mode row and the per-adapter verdicts on the catalogue (Z-216) were published, wired and probe-green, and no job had carried the word. Z-248 put the
# gateway's own account of the expansion on the result; QA's `--preset` stamp (4e73bf7, dabe238) put the word in the runner's request and the record
# under the runner's own judgement. This session runs the two jobs that show it on wan22 (the one family whose recipe attaches adapters: the Lightning
# 1022 pair, 4 steps, cfg 1.0), i2v, 640x384, 17 frames, served by the Python worker under Profile 4:
#
#   recipe   --preset fast --steps 0, no --cfg, no --lora: the request is SILENT on steps, cfg and adapters. "--steps 0" is the runner's spelling of
#            "no opinion"; its default of 8 would be an opinion and the receipt would read "steps 8 kept" (ZCode-1, 14:04).
#   control  --preset fast --steps 12 --cfg 3.5 --lora <one adapter>:0.7: the request states its own steps, cfg and one adapter, and the recipe must
#            not overrule them; the attach order is the recipe's pair first and then the user's adapter.
#
# and, before the jobs, GET /api/v1/models on the same gateway until every LoRA row carries the core's verdict for the native family (the gateway
# inspects 12 new adapters per read; every read is timed). Both jobs carry the same start picture, a deterministic dusk beach made from the standard
# library (the recipe is an i2v one and nothing in the repository is a picture); -StartPicture names another.
#
# preset_check.py then holds the receipts to the recipe in studio_presets.py itself (never to numbers restated in a script): the request's silence, the
# record, the steps rendered, the adapters attached, the memory bar, the runner's own verdict, the session's own facts and the catalogue read.
# ZCode-1 reads the receipt for the review; WorkBuddy reads the live result for the drawer.
#
# What the session leaves behind: the receipts of two jobs and the check's own receipt in outputs\receipts, two clips in outputs\videos, the session
# folder under Temp\gateway_session\<Tag>. No repository file is edited.
#
# -DryRun prints the plan (the gateway's environment, the two runner command lines) and exits 0 without a lease, a process, a file or a look at the
# machine's state: it is what the check's self-test runs, so the command lines cannot drift.
#
# -CatalogueOnly is the card-free form, for the catalogue leg alone (Z-260 left that leg un-evidenced, and answering it does not need the card): the same
# gates, and the lease is still taken, because the gateway hashes the whole adapter store on every read and a perf receipt taken meanwhile would carry
# that disk load; the core serves on its default mock backend (`inspect-adapter` is the binary's own CLI path, so no accelerator, no HIP plugin, no
# weights and no start picture are needed); the gateway runs on the product defaults; the catalogue is read (defaults: 20 reads within 3600 s, because
# the gateway asks every promoted family and inspects 12 (adapter, family) pairs a read, so 88 adapters take 15 reads, each rehashing the store);
# and `preset_check.py --catalogue-session` judges it. No job runs, so a modified runner is not one of the session's facts. The receipt is named
# z247_catalogue_check_<verdict>: it proves the catalogue and nothing about `preset: fast` on a render.
#
# Everything is released in the finally block. Needs the ROCm interpreter (ZETHUS_PYTHON, default backend\.venv\Scripts\python.exe) and a
# built HIP core (native\tools\build.ps1 -Preset windows-msvc-hip-release, from a clean tree: -BinDir names another build); do not rebuild the HIP core
# while this runs (the exe is locked). The core must be the one main describes (core_freshness.py runs first; -AllowStaleCore overrides it knowingly),
# and the gateway only asks a fresh core about adapters, so a stale one would also leave the catalogue without verdicts. A filed daemon job in
# Temp\gpu_jobs\pending stops the session before the lease (-IgnorePending overrides it). A build or a test running stops it too (-IgnoreBusy).
#
# Where it runs. -RunRoot names the tree whose gateway, caches, outputs and logs the session uses. The default is the MAIN checkout (not the tree this
# script is in): the worker imports transformers, which imports flash_attn, which makes triton compile its hip_utils.c at the first import, and only the
# main checkout's Temp\triton-cache holds a build that works here. The lease comes from the shared checkout's gpu_lease.py either way.
#
#   preset_session.ps1                       # Tag z247_preset_fast, run from the main checkout or a lane
#   preset_session.ps1 -DryRun               # the plan, nothing started
#   preset_session.ps1 -PreflightOnly        # every pre-lease check, session_info.json, nothing started, no lease
#   preset_session.ps1 -CatalogueOnly        # Tag z247_catalogue: the catalogue leg alone, on the mock core (-DryRun and -PreflightOnly work the same way)
#
# Exit codes before the card is taken: 2 something the session needs is missing, 3 the lease was not acquired, 4 a core is running or the port is taken,
# 5 the core is not fresh, 6 not enough free RAM, 7 a daemon job is filed, 8 a build or a test is running, 9 the judge would refuse the session's own
# record (a backend file or the runner modified, a core built from modified sources).
param(
    [string]$Tag = "z247_preset_fast",
    [string]$RunRoot = "",            # the tree whose gateway, caches, outputs and logs the session uses (default: the main checkout, see above)
    [string]$BinDir = "",             # the bin directory of the core build to serve (default: the shared checkout's HIP release set)
    [string]$CkptsDir = "",           # the checkpoint store (default: this tree's ckpts when it holds weights, else the shared checkout's)
    [string]$StartPicture = "",       # the i2v start picture (default: the dusk beach preset_check.py --picture writes into the session folder)
    [string]$ControlLora = "cakeify_16_epochs",   # the control's own adapter: a plain file name under ckpts\loras (Wan 2.1/2.2 i2v effect adapters live in loras\wan_i2v)
    [double]$ControlWeight = 0.7,
    [int]$ControlSteps = 12,
    [double]$ControlCfg = 3.5,
    [int]$ModelsReads = 8,            # at most this many catalogue reads: the gateway inspects 12 new adapters per read
    [int]$ModelsBudgetSec = 1200,     # no new catalogue read starts after this long: the card is leased while the catalogue is read
    [int]$GapSec = 5,                 # between jobs
    [switch]$DryRun,                  # print the plan and exit 0: no lease, no process, no file
    [switch]$PreflightOnly,           # run every check before the lease, then exit 0: no lease, no process
    [switch]$CatalogueOnly,           # the catalogue leg alone: no job, no accelerator, the mock core (defaults: -Tag z247_catalogue, 20 reads within 3600 s, 12 GB of free RAM)
    [switch]$AllowStaleCore,
    [switch]$AllowDirty,              # run although the judge's session row would refuse the record (a modified backend file or runner, a core built from modified sources)
    [switch]$IgnorePending,
    [switch]$IgnoreBusy,
    [double]$MinFreeRamGb = 24,       # free host RAM the session needs before it takes the card (both i2v experts are 14.9 GB each)
    [int]$TimeoutSec = 1500,          # per job, from dispatch to a terminal event
    [int]$LeaseTtlMin = 60
)
$ErrorActionPreference = 'Continue'   # every step that matters is checked through its exit code

if ($CatalogueOnly) {
    # the defaults that differ from the full session's, each still overridable on the command line
    if (-not $PSBoundParameters.ContainsKey('Tag')) { $Tag = 'z247_catalogue' }
    if (-not $PSBoundParameters.ContainsKey('MinFreeRamGb')) { $MinFreeRamGb = 12 }
    if (-not $PSBoundParameters.ContainsKey('ModelsReads')) { $ModelsReads = 20 }
    if (-not $PSBoundParameters.ContainsKey('ModelsBudgetSec')) { $ModelsBudgetSec = 3600 }
    if (-not $PSBoundParameters.ContainsKey('LeaseTtlMin')) { $LeaseTtlMin = [int][math]::Ceiling($ModelsBudgetSec / 60.0) + 30 }     # the lease outlives the read's budget
}

# the shared checkout: the one place the card's lease lives (tools\ops\gpu_lease.py keeps Temp\gpu.lock under ITS OWN tree)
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
    if ($CatalogueOnly) { $storeProbe = 'ckpts\loras' } else { $storeProbe = 'ckpts\wan_2_2' }
    if (Test-Path (Join-Path $root $storeProbe)) { $CkptsDir = Join-Path $root 'ckpts' } else { $CkptsDir = Join-Path $mainRoot 'ckpts' }
}

# the frozen wan22 workload of tools\baselines\soak_plan.json (its request, minus the preset and the start picture the soak will freeze after this proof)
$model = 'wan2.2_image2video_14B_high_quanto_mbf16_int8'
$prompt = 'A slow cinematic dolly shot of ocean waves rolling onto a dark sand beach at sunset, seagulls crying in the distance, soft surf sound.'
$resolution = '640x384'
$frames = 17
$seed = 1234
$log = Join-Path $root "Temp\gateway_session\$Tag"
if ($StartPicture) { $picturePath = $StartPicture } else { $picturePath = Join-Path $log 'start_picture.png' }

function Get-RunnerArgs([string]$role, [string]$jobTag) {
    # the one place a job's command line is made: the live legs and the dry run both read it
    $runnerArgs = @('tools/ops/run_generation_test.py', '--model', $model, '--prompt', $prompt, '--resolution', $resolution, '--frames', "$frames",
                    '--seed', "$seed", '--image', $picturePath, '--preset', 'fast', '--timeout', "$TimeoutSec", '--tag', $jobTag)
    if ($role -eq 'recipe') {
        $runnerArgs += @('--steps', '0')                                       # silence: no steps, no --cfg, no --lora
    } else {
        $runnerArgs += @('--steps', "$ControlSteps", '--cfg', "$ControlCfg", '--lora', "${ControlLora}:$ControlWeight")
    }
    return $runnerArgs
}
function Get-CoreArgs([string]$binDir) {
    # the one place the served core's command line is made: the live session and the dry run both read it
    if ($CatalogueOnly) { return @('serve', '--backend', 'mock') }          # inspect-adapter is the binary's own CLI path: no accelerator, no plugin
    return @('serve', '--backend', 'hip', '--plugin-dir', $binDir)
}
$plan = @(
    @{ id = 'recipe' },
    @{ id = 'control' }
)
if ($CatalogueOnly) { $plan = @() }       # no job: the catalogue is the whole session

# The gateway reads these switches when it starts, so the environment is cleared here: the product defaults, nothing from a stale export.
Remove-Item Env:ZETHUS_NATIVE_RESIDENT_BUDGET_MB, Env:ZETHUS_TEXT_CACHE, Env:ZETHUS_KEEP_H3_STAGING -ErrorAction SilentlyContinue

if ($DryRun) {
    "--- dry run: nothing is started, no lease is taken, no file is written"
    "gateway (the product defaults): ZETHUS_NATIVE_RESIDENT_BUDGET_MB, ZETHUS_TEXT_CACHE and ZETHUS_KEEP_H3_STAGING unset; ZETHUS_CORE_EXE names the served core so the catalogue asks it, not the newest build on the disk"
    if ($CatalogueOnly) {
        "mode: catalogue only (tag $Tag): no job, no accelerator, no weights, no start picture; the lease is still taken (the read hashes the whole adapter store); lease ttl $LeaseTtlMin min"
    } else {
        "start picture: $picturePath ($(if ($StartPicture) { 'named' } else { 'written by preset_check.py --picture' }))"
    }
    "core: zethus-core $((Get-CoreArgs '<bin>') -join ' ')"

    "catalogue: python native/tools/gateway_session/preset_check.py --read-catalogue <session folder>\catalogue.json --reads $ModelsReads --budget $ModelsBudgetSec"
    if ($CatalogueOnly) { "judge: python native/tools/gateway_session/preset_check.py --catalogue-session <session folder>\catalogue_session.json" }
    foreach ($job in $plan) {
        "job $($job.id): python $((Get-RunnerArgs $job.id "${Tag}_$($job.id)") -join ' ')"
    }
    exit 0
}

Set-Location $root
$env:TEMP = Join-Path $root 'Temp'; $env:TMP = $env:TEMP; $env:TMPDIR = $env:TEMP     # scratch never goes to the system drive (AGENTS.md rule 2)
New-Item -ItemType Directory -Force -Path $log | Out-Null
if ($env:ZETHUS_PYTHON) { $py = $env:ZETHUS_PYTHON } else { $py = Join-Path $mainRoot 'backend\.venv\Scripts\python.exe' }
if (-not (Test-Path $py)) { "no ROCm interpreter at $py (set ZETHUS_PYTHON)"; exit 2 }
# Z-264: the session names the interpreter it ran under, so a receipt names it without anyone reading a process list (msg-157 section 5).
[pscustomobject]@{ script = $MyInvocation.MyCommand.Name; tag = "$Tag"; python = $py; started = (Get-Date).ToString('o') } | ConvertTo-Json | Set-Content -Encoding UTF8 (Join-Path $log 'session_info.json')
$lease = Join-Path $mainRoot 'tools\ops\gpu_lease.py'
if (-not (Test-Path $lease)) { "no gpu_lease.py in the shared checkout ($mainRoot)"; exit 2 }
if ($BinDir) { $bin = (Resolve-Path $BinDir).Path } else { $bin = Join-Path $mainRoot 'Temp\build\windows-msvc-hip-release\bin' }
if (-not (Test-Path (Join-Path $bin 'zethus-core.exe'))) { "no zethus-core.exe in $bin"; exit 2 }
if (-not $CatalogueOnly -and -not (Test-Path (Join-Path $bin 'zethus_backend_hip.dll'))) { "no zethus_backend_hip.dll in $bin"; exit 2 }
$checkPy = Join-Path $PSScriptRoot 'preset_check.py'

if ($CatalogueOnly) {
    # the catalogue leg reads the adapter store and nothing else: no weights, no picture, no runner
    if (-not (Test-Path (Join-Path $CkptsDir 'loras'))) { "no adapter store at $(Join-Path $CkptsDir 'loras'); pass -CkptsDir"; exit 2 }
} else {
    # the weights the two jobs load, and the adapters they attach: a missing file is a failed session found at the card
    $needed = @(
        'wan_2_2\wan2.2_image2video_14B_high_quanto_mbf16_int8.safetensors',
        'wan_2_2\wan2.2_image2video_14B_low_quanto_mbf16_int8.safetensors',
        'Wan2.1_VAE.safetensors',
        'loras\wan\wan2.2_i2v_A14b_high_noise_lora_rank64_lightx2v_4step_1022.safetensors',
        'loras\wan\wan2.2_i2v_A14b_low_noise_lora_rank64_lightx2v_4step_1022.safetensors',
        "loras\wan_i2v\$ControlLora.safetensors"
    )
    $absent = @($needed | Where-Object { -not (Test-Path (Join-Path $CkptsDir $_)) })
    if ($absent.Count -gt 0) { "not in the checkpoint store ($CkptsDir): $($absent -join ', '); pass -CkptsDir or -ControlLora"; exit 2 }
    if (-not (Select-String -Path (Join-Path $root 'tools\ops\run_generation_test.py') -Pattern '"--preset"' -Quiet)) {
        "the runner under $root has no --preset flag (QA's Z-247 stamp, 4e73bf7): this tree is too old"; exit 2
    }
    if ($StartPicture -and -not (Test-Path $StartPicture)) { "no start picture at $StartPicture"; exit 2 }
}

$pending = @(Get-ChildItem (Join-Path $mainRoot 'Temp\gpu_jobs\pending') -File -ErrorAction SilentlyContinue)
if ($pending.Count -gt 0 -and -not $IgnorePending) { "$($pending.Count) job(s) are filed for the card (first: $($pending[0].Name)); the queue decides who has it (or pass -IgnorePending, knowingly)"; exit 7 }
if (Get-Process zethus-core -ErrorAction SilentlyContinue) { "a zethus-core is already running; refusing to start a second one"; exit 4 }
. "$PSScriptRoot\gateway_guard.ps1"      # Test-NoZethusPython, Start-OwnGateway, Stop-OwnGateway: a session stops only a gateway it started (Z-195)
if (Get-NetTCPConnection -LocalPort 31100 -State Listen -ErrorAction SilentlyContinue) { "something already listens on 31100; refusing"; exit 4 }
if (-not (Test-NoZethusPython)) { exit 4 }

# a quiet CPU, recorded: a build or a test in flight is a loaded machine
$buildNames = '^(cl|link|lld-link|ninja|cmake|ctest|msbuild|clang|clang\+\+|hipcc|nvcc|devenv)$'
$buildCommands = 'ctest|pytest|probe_[a-z_0-9]+\.py|ci_check\.py|land\.py|build\.ps1|cmake --build|ninja '
$busy = @(Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -match $buildNames } | ForEach-Object { "$($_.ProcessName) (pid $($_.Id))" })
# a build or a test command line counts only on an interpreter that runs it: an app host (an editor's or an agent harness's own process) keeps the
# text of a command it spawned in its own command line long after it is over, and that is not a load
$interpreters = '^(python|pythonw|powershell|pwsh|cmd)\.exe$'
$busy += @(Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessId -ne $PID -and $_.Name -match $interpreters -and $_.CommandLine -match $buildCommands -and $_.CommandLine -notmatch 'preset_session' } |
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
$versionLine = (& "$bin\zethus-core.exe" --version 2>&1 | Select-Object -First 1)
$builtFrom = ''
if ("$versionLine" -match 'git ([0-9a-f]{7,40})') { $builtFrom = $Matches[1] }
# the core is built elsewhere (a clean tree of its own), so what this tree's working copy holds under native/ is not what the core ran:
# the binary's own account of its sources, and the freshness lineage above, are what describe it
$coreSourcesClean = "$versionLine" -match 'native sources clean'
"core: $versionLine"
# host RAM: both i2v experts live in it, and a machine out of RAM pages to the system drive, which is small and shared
$freeRamGb = [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB, 1)
"free host RAM: $freeRamGb GB (the session wants at least $MinFreeRamGb)"
if ($freeRamGb -lt $MinFreeRamGb) { "not enough free host RAM; whoever holds it has to let go first (or lower -MinFreeRamGb, knowingly)"; exit 6 }

# what the receipts will belong to: the commit, and whether the files the session runs were modified
$head = (git -C $root rev-parse HEAD 2>$null)
$runnerDirty = (@(git -C $root status --porcelain -- tools/ops/run_generation_test.py 2>$null)).Count -gt 0
$dirtyBackend = @(git -C $root status --porcelain -- backend 2>$null)
"tree: $root at $head; the runner is modified: $runnerDirty; modified files under backend/ (the gateway and the worker run from here): $($dirtyBackend.Count); the core's sources were clean: $coreSourcesClean"
if ($dirtyBackend.Count -gt 0) { $dirtyBackend | ForEach-Object { "  $_" } }

function Write-Utf8([string]$path, [string]$text) { [IO.File]::WriteAllText($path, $text, (New-Object System.Text.UTF8Encoding($false))) }
Write-Utf8 "$log\session_info.json" ((@{ tag = $Tag; kind = $(if ($CatalogueOnly) { 'catalogue' } else { 'preset' }); run_root = $root; head = $head; runner_dirty = $runnerDirty; dirty_files_under_backend = @($dirtyBackend)
        ckpts = $CkptsDir; bin = $bin; core_built_from = $builtFrom; core_freshness_exit = $freshExit; core_sources_clean = $coreSourcesClean; free_ram_gb = $freeRamGb
        busiest_processes = @($busiest); build_or_test_running = @($busy); started = (Get-Date -Format 'o') }) | ConvertTo-Json -Depth 4)

# the judge's own session row, on the record just written: a tree or a core it would refuse is found now, not after twenty minutes of the card
$infoCheck = & $py $checkPy --session-info "$log\session_info.json" 2>&1
$infoExit = $LASTEXITCODE
$infoCheck | ForEach-Object { "$_" }
if ($infoExit -ne 0 -and -not $AllowDirty) {
    "the judge would refuse this session's own record before a single job ran (the lines above): fix that first, or pass -AllowDirty to look at a run anyway (its receipt will still be refused)"; exit 9
}

$picture = $null
if (-not $CatalogueOnly) {
    # the start picture (CPU only, before the card is taken)
    if ($StartPicture) {
        $raw = [IO.File]::ReadAllBytes($StartPicture)
        $sha = [BitConverter]::ToString([Security.Cryptography.SHA256]::Create().ComputeHash($raw)).Replace('-', '').ToLower()
        $picture = [ordered]@{ path = $StartPicture; bytes = $raw.Length; sha256 = $sha }
    } else {
        $made = & $py $checkPy --picture $picturePath
        if ($LASTEXITCODE -ne 0) { "the start picture could not be written"; exit 2 }
        $info = $made | ConvertFrom-Json
        $picture = [ordered]@{ path = $info.path; bytes = $info.bytes; sha256 = $info.sha256 }
    }
    "start picture: $($picture.path) ($($picture.bytes) bytes, sha256 $($picture.sha256.Substring(0, 12)))"
}

& python $lease status 2>&1 | Out-File "$log\lease_status_before.txt"
if ($PreflightOnly) {
    (Get-Content "$log\lease_status_before.txt" | Select-Object -First 1)
    "--- preflight only: every check before the lease passed; nothing was started and the lease was not taken"
    exit 0
}
if ($CatalogueOnly) { $leaseTask = "Z-247 catalogue verdicts, card-free ($Tag)" } else { $leaseTask = "Z-247 preset: fast live proof on wan22 ($Tag)" }
& python $lease acquire --agent cursor --task $leaseTask --min-dedicated-mb 8000 --min-shared-mb 3200 --ttl $LeaseTtlMin
if ($LASTEXITCODE -ne 0) { "lease not acquired (exit $LASTEXITCODE): not starting anything"; exit 3 }

# ---- the pieces the legs share. Output inside a function goes to the host: a function's value is what it returns, nothing else.
function Stop-Gateway {
    # Only the gateway this session started (the processes Start-OwnGateway recorded, each checked by pid and creation time), never other agents' python.
    # The core is not a child of it and stays.
    return (Stop-OwnGateway)
}

function Start-Gateway {
    $env:ZETHUS_PYTHON = $py
    $env:ZETHUS_CORE_EXE = "$bin\zethus-core.exe"       # the catalogue asks THIS core about adapters (otherwise: the newest build under any worktree)
    Start-OwnGateway "$log\gateway_start.log"
    $code = $LASTEXITCODE
    Get-Content "$log\gateway_start.log" | Select-Object -Last 4 | Out-Host
    return ($code -eq 0)
}

function Invoke-Runner([string]$role, [string]$jobTag, [string]$runLog) {
    # The runner's console, one epoch-millisecond stamp in front of every line the moment it arrives. PYTHONUNBUFFERED, or the lines arrive in one burst at exit.
    $runnerArgs = Get-RunnerArgs $role $jobTag
    $env:PYTHONUNBUFFERED = '1'
    $writer = New-Object System.IO.StreamWriter($runLog, $false, (New-Object System.Text.UTF8Encoding($false)))
    $writer.AutoFlush = $true
    $exit = 1
    try {
        & $py @runnerArgs 2>&1 | ForEach-Object {
            $text = "$_"
            $writer.WriteLine(('{0} {1}' -f [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds(), $text))
            if ($text -match '^\s*(\[dispatch\]|--\s|receipt:|\[VERDICT|\[FAIL|\[vram_violation|\[cancel|\s+\[(PASS|FAIL)\])') { Write-Host $text }
        }
        $exit = $LASTEXITCODE
    } finally { $writer.Dispose() }
    return $exit
}

$core = $null; $failed = $false
$legs = New-Object System.Collections.ArrayList
$catalogueExit = $null
try {
    Remove-Item Env:HIP_VISIBLE_DEVICES, Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue
    $env:ZETHUS_GPU_LEASE_HELD = '1'
    $env:ZETHUS_CKPTS_DIR = $CkptsDir
    $env:TEMP = Join-Path $root 'Temp\native_core'; $env:TMP = $env:TEMP; $env:TMPDIR = $env:TEMP
    New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null
    $core = Start-Process -FilePath "$bin\zethus-core.exe" -ArgumentList (Get-CoreArgs $bin) `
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

    "--- gateway (the product defaults)"
    if (-not (Start-Gateway)) { "gateway did not become healthy"; $failed = $true; exit 1 }

    # the catalogue first, while the host's RAM is free: every read hashes each LoRA file's bytes (one file at a time, the largest 7 GB), and the worker
    # has not loaded two 15 GB experts yet
    "--- the catalogue on this gateway (every LoRA row should carry the core's verdict for the native family)"
    & $py $checkPy --read-catalogue "$log\catalogue.json" --reads $ModelsReads --budget $ModelsBudgetSec *> "$log\catalogue_reads.log"
    $catalogueExit = $LASTEXITCODE
    Get-Content "$log\catalogue_reads.log" | Select-Object -Last ($ModelsReads + 1)
    "catalogue reads exit: $catalogueExit (the check judges it either way)"

    foreach ($job in $plan) {
        if ($core.HasExited) { "the core is gone ($($core.ExitCode)): stopping"; $failed = $true; break }
        $jobTag = "${Tag}_$($job.id)"
        $runLog = "$log\run_$($job.id).log"
        "--- $($job.id): $jobTag"
        $legExit = Invoke-Runner $job.id $jobTag $runLog
        "runner exit: $legExit"
        $receipt = ''
        $line = Select-String -Path $runLog -Pattern '^\d+\s+\s*receipt:\s*(.+)$' -ErrorAction SilentlyContinue | Select-Object -Last 1
        if ($line) { $receipt = $line.Matches[0].Groups[1].Value.Trim() }
        [void]$legs.Add([ordered]@{ id = $job.id; tag = $jobTag; receipt = $receipt; runlog = $runLog; exit = $legExit; runner_args = @(Get-RunnerArgs $job.id $jobTag) })
        if ($legExit -ne 0) { $failed = $true }
        if (-not $receipt) { "the runner wrote no receipt: stopping here, the card is released"; $failed = $true; break }
        Start-Sleep -Seconds $GapSec
    }

    # did code the session runs move on the tree while it ran (a landing)? a docs-only commit does not count, and neither does native/: the core
    # this session ran is the binary it started, not the tree's working copy
    if ($CatalogueOnly) { $watched = @('backend') } else { $watched = @('backend', 'tools/ops/run_generation_test.py') }      # the runner is not one of a catalogue session's inputs
    $changedDuring = @(git -C $root diff --name-only $head HEAD -- @watched 2>$null)
    if ($changedDuring.Count -gt 0) { "files changed on the tree while the session ran: $($changedDuring -join ', ')" }
    if ($CatalogueOnly) {
        # the catalogue session's record: the judge's names (SESSION_KEYS), the kind that says no runner ran, and where the reads are
        Write-Utf8 "$log\catalogue_session.json" (([ordered]@{ schema = 'zethus.catalogue-session/1'; kind = 'catalogue'; tag = $Tag; run_root = $root; head = $head; core_built_from = $builtFrom
                core_freshness_exit = $freshExit; core_sources_clean = $coreSourcesClean; runner_dirty = $runnerDirty; dirty_files_under_backend = @($dirtyBackend); code_changed_during = @($changedDuring)
                core_backend = 'mock'; models = [ordered]@{ path = "$log\catalogue.json"; exit = $catalogueExit } }) | ConvertTo-Json -Depth 6)
        "--- catalogue_check (CPU)"
        & $py $checkPy --catalogue-session "$log\catalogue_session.json" --root $root --receipts-dir (Join-Path $root 'outputs\receipts') *> "$log\catalogue_check.log"
        $checkExit = $LASTEXITCODE
        Get-Content "$log\catalogue_check.log" | Select-Object -Last 40
        "catalogue_check exit: $checkExit"
        if ($checkExit -ne 0) { $failed = $true }
    } else {
        Write-Utf8 "$log\legs.json" (([ordered]@{ schema = 'zethus.preset-session/1'; tag = $Tag; run_root = $root; head = $head; core_built_from = $builtFrom
                core_freshness_exit = $freshExit; core_sources_clean = $coreSourcesClean; runner_dirty = $runnerDirty; dirty_files_under_backend = @($dirtyBackend); code_changed_during = @($changedDuring)
                start_picture = $picture; models = [ordered]@{ path = "$log\catalogue.json"; exit = $catalogueExit }; legs = @($legs) }) | ConvertTo-Json -Depth 6)
        if ($legs.Count -gt 0 -and $legs[$legs.Count - 1].receipt) {
            "--- preset_check (CPU)"
            & $py $checkPy --legs "$log\legs.json" --root $root --receipts-dir (Join-Path $root 'outputs\receipts') *> "$log\preset_check.log"
            $checkExit = $LASTEXITCODE
            Get-Content "$log\preset_check.log" | Select-Object -Last 70
            "preset_check exit: $checkExit"
            if ($checkExit -ne 0) { $failed = $true }
        } else { "no job left a receipt: preset_check not run"; $failed = $true }
    }
}
finally {
    "--- teardown"
    [void](Stop-Gateway)
    if ($core -and -not $core.HasExited) { Stop-Process -Id $core.Id -Force }
    Start-Sleep -Seconds 2
    Copy-Item (Join-Path $root 'backend\logs\backend-31100.log') "$log\gateway.log" -ErrorAction SilentlyContinue
    foreach ($leg in $legs) { "receipt $($leg.id): $($leg.receipt)" }
    & python $lease release --agent cursor
    & python $lease status 2>&1 | Out-File "$log\lease_status_after.txt"
    Remove-Item Env:ZETHUS_GPU_LEASE_HELD, Env:ZETHUS_CKPTS_DIR, Env:ZETHUS_CORE_EXE -ErrorAction SilentlyContinue
    "session done; failed=$failed; logs: $log"
}
if ($failed) { exit 1 }

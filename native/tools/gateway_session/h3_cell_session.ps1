# One leased session: the first gateway job of an H3 cell on the hybrid route (Z-253: h3_fasth3_omni x the int8_convrot transformer x hybrid x windows+gfx1100, VSA attention).
#
# lease -> HIP core -> route check on a floor-lowered table -> gateway -> c1 completion -> c2 cancel at denoise:3 -> c3 completion -> teardown -> release
#   -> (CPU only, the card hidden) per completion: the anchor measurement merged into its receipt, then the Phase 3 gate; the determinism reference of c1 and c3
#   -> h3_cell_check.py
#
# Why it exists. native_routes.json holds the family at build_verified ("below the minimum until its own e2e receipt"), no native/qualification file exists for it, and the
# only native FastH3 runs so far went through h3_session.ps1 (the in-process gateway functions, no gateway, no worker, no HTTP). Nothing has put this family through the
# product's own gateway, worker and HIP core: the worker's own text pre-stage (the Qwen3-VL encoder), the hybrid split (the video and audio VAEs decode in the worker
# afterwards), the shared-memory spill accounting on the job's vram events, the sub-250 ms cancel. The three jobs are the baseline's frozen workload
# (tools/baselines/h3_fasth3_omni_short.json, read here, never typed): c1 is the first job of a cold gateway (a text-cache miss, so the worker's encoder runs), c2 the
# same job cancelled at denoise:3, c3 the same job again (a text-cache hit, on a core that has just been cancelled). h3_official.ps1 is the Z-147 exit pair of the other H3
# family (h3_fl2va) and stays as it was; this script keeps its post-steps (the anchor measurement, the Phase 3 gate) and takes the gates, the record and the judge of
# cell_session.ps1 (Z-251), which stays as it is too.
#
# The judge is two things. tools/ops/probe_phase3_gate.py (the FastH3 arm of Z-148, the latent envelope ratified in msg-069) holds each completion to the baseline's
# tolerances, the cancel receipt to the 250 ms law and, with the reference, the determinism arm; h3_cell_check.py holds the session itself to what the gate cannot see: the
# commit and the tree, the route table the gateway read and the manifest that decided, the one core, the worker's text pre-stage and the cache, the clip, the spill, the
# ledgers, and that the gate ran on this session's receipts with this baseline. Neither promotes the family: the route entry is raised by the gate owner after the receipts pass,
# and a state is claimed on its own receipts (plan 2.3).
#
# The repository's route table is not edited. The gateway is pointed (ZETHUS_NATIVE_ROUTES) at a COPY that differs from it in one key, minimum_qualification, lowered to the state
# this family's entry already reads (build_verified), and in one added comment line (provisional_floor.py --table, the table of the tree that runs the gateway;
# provisional_floor.py --check verifies the copy against the original here, h3_cell_check.py again at the end, and the table's digest before and after is in the record).
# The floor is lowered, the entry is not promoted, because the gateway routes a family to the core only when the table's entry AND the state the connected core advertises
# for it both reach the floor, and the core advertises the state of the family's claim file under native/qualification (build_verified when there is none, as there is
# none for this family): a copy that promoted the entry would route legacy ("the connected core reports build_verified, below the required e2e_verified"; measured CPU-only
# before this script ran), and a claim directory handed to the core would stamp the receipt e2e_verified with no committed claim behind it, which the Phase 3 gate refuses.
# With the floor lowered nothing is claimed: the entry keeps the state it has earned, the receipt is stamped build_verified and the gate's rule has nothing to refuse (the copy
# h3_gateway_check.py has always made for its rehearsals). -InTreeRoutes leaves the variable unset, for the session that follows the promotion (the claim file, the entry and
# the floor all in the tree). The route decision the repository's own code makes against the live core (route_check.py) and the manifest the gateway's own health names are both
# in the record: the letter that reports the receipt names the file that decided (Z-253, msg-099 section 3).
#
# The hybrid job keeps its two output latents (ZETHUS_KEEP_H3_STAGING, set for the gateway only), so that the anchor measurement can be made against the Z-148 legacy VSA
# dump after the card is released.
#
# What the session refuses (before it takes the lease, each with its exit code): a filed daemon job (7), a running core, a listener on 31100 or a live Zethus gateway or
# worker python - the Studio's, which is the owner's, and which this session never stops (4), a build or a test running (8), a core that is not the one main describes (5),
# too little host RAM (6), a checkpoint store that is not the baseline's manifest (2), a baseline whose geometry the core would not serve (2), a tree with modified files under
# backend/ or native/ (9: the judge fails the record of a tree that was not clean, and the lease would be spent for nothing), a lease that is not free (3). -PreflightOnly runs
# every one of these without stopping at the first, writes session_info.json and exits with the first refusal's code (0 if none): the facts an ACQUIRE INTENT quotes, read by
# the script that will rely on them. -DryRun prints the plan and exits 0 without a lease, a process, a file or a look at the machine's state; h3_cell_check.py's self-test runs
# it, so the command lines cannot drift from the baseline.
#
# The poll gauge (Z-267, F1) is the core's, shared with the LTX runner: the core is started with ZETHUS_POLL_GAUGE naming <log>\poll_gauge and writes one file there as each job
# ends. Each leg's record names its file and h3_cell_check.py reads it beside the receipts: a reading, never a verdict. -NoPollGauge leaves it off. At every ledger boundary the
# gateway's own health endpoint is read too (health_views): the worker's runtime view of the device beside the operating system's counter, and the manifest in force.
#
# Where it runs. -RunRoot names the tree whose gateway, caches, outputs and logs the session uses: the MAIN checkout by default, because the gateway's worker imports
# transformers, which imports flash_attn, which makes triton compile with MSVC at the first import, and only the main checkout's Temp\triton-cache holds a build that works
# (found by the Z-188 session). The lease comes from the shared checkout's gpu_lease.py either way. The script and the check are the lane's.
#
# Everything is released in the finally block; nothing here edits a repository file. Needs the ROCm interpreter (ZETHUS_PYTHON, default backend\.venv\Scripts\python.exe)
# and a built HIP core (native\tools\build.ps1 -Preset windows-msvc-hip-release); do not rebuild the HIP core while this runs (the exe is locked). Roughly twenty minutes of card:
# the first job's cold loads (the encoder, then the transformer's blocks) and the two clips' denoise and post-stage are most of it.
#
#   h3_cell_session.ps1                      # the Z-253 cell, tag z253_fasth3, run from the main checkout
#   h3_cell_session.ps1 -DryRun              # the plan, nothing started
#   h3_cell_session.ps1 -PreflightOnly       # every gate before the lease, nothing started, no lease
#   h3_cell_session.ps1 -InTreeRoutes -Tag z253_fasth3_intree     # after the family's claim file and route entry have been committed
param(
    [string]$Cell = "h3_fasth3_omni",
    [string]$Tag = "",                # default: the cell's own (z253_fasth3)
    [string]$RunRoot = "",            # the tree whose gateway, caches, outputs and logs the session uses (default: the main checkout, see above)
    [string]$BinDir = "",             # the bin directory of the core build to serve (default: the shared checkout's HIP release set)
    [string]$CkptsDir = "",           # the checkpoint store, ONE root for the core and the worker (default: the first of this tree's ckpts, the shared checkout's, the reference engine's that holds every component of the baseline's manifest)
    [string]$CancelAt = "denoise:3",  # c2's trigger: the runner's --cancel-at STATUS:STEP
    [switch]$NoCancel,                # leave c2 out (a debugging run: h3_cell_check.py then fails the session, a partial run is not the proof)
    [switch]$NoRepeat,                # leave c3 out (the same)
    [switch]$NoPost,                  # leave the CPU-only post-steps out (the anchor measurement, the reference, the gate): the judge then fails the session
    [switch]$NoPollGauge,             # leave the core's poll gauge off (on by default: one file per core job in <log>\poll_gauge, read by the judge, never judged)
    [switch]$InTreeRoutes,            # use the repository's own route table (the family's claim file and route entry have been committed)
    [switch]$DryRun,                  # print the plan and exit 0: no lease, no process, no file
    [switch]$PreflightOnly,           # run every check before the lease, then exit: no lease, no process
    [switch]$AllowStaleCore,
    [switch]$AllowDirty,              # run from a tree with modified files anyway: a look at a run, never a proof (the judge fails the record)
    [switch]$IgnorePending,
    [switch]$IgnoreBusy,
    [double]$MinFreeRamGb = 30,       # available host RAM the session needs before it takes the card (the encoder's 15.7 GB and the transformer's 23 GB go through the file cache)
    [int]$GapSec = 5,                 # between jobs
    [int]$TimeoutSec = 1500,
    [int]$LeaseTtlMin = 60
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
# the cells this script knows. The workload is NOT here: it is the baseline's frozen block, read below (h3_cell_check.py's self-test holds the model id and the anchor to the
# baseline's own record).
$cellTable = @{
    h3_fasth3_omni = @{ ticket = 'Z-253'; tag = 'z253_fasth3'; model = 'FastH3-Omni-8-Step-V1-pruned_rank8_int8_convrot'; baseline = 'tools\baselines\h3_fasth3_omni_short.json'
                        anchorReceipt = 'outputs/receipts/20261029-234000_z148_fasth3_legacy_anchor.json'; anchorDump = 'Temp\golden\h3_fasth3_omni_short_latents.pt'
                        minDedicatedMb = 16000 }   # the native drive's sampled peaks were 10.5 GB (core) and 3.7 GB (worker), the legacy reference's 14.9 GB; the desktop holds about 4 GB of 24
}
if (-not $cellTable.ContainsKey($Cell)) { "unknown cell '$Cell' (known: $($cellTable.Keys -join ', '))"; exit 2 }
$def = $cellTable[$Cell]
if (-not $Tag) { $Tag = $def.tag }
$baselineFile = Join-Path $root $def.baseline
if (-not (Test-Path $baselineFile)) { "no baseline at $baselineFile"; exit 2 }
$base = Get-Content $baselineFile -Raw | ConvertFrom-Json
$fz = $base.frozen
function Get-StoreFaults([string]$store) {
    # the faults of one checkpoint store against the baseline's manifest: a component missing, or present at another size than the baseline recorded
    $faults = @()
    foreach ($c in $base.manifest.components) {
        $p = Join-Path $store ($c.path -replace '/', '\')
        if (-not (Test-Path -LiteralPath $p)) { $faults += "$($c.id): missing $p" }
        elseif ((Get-Item -LiteralPath $p).Length -ne [int64]$c.file_size) { $faults += "$($c.id): $((Get-Item -LiteralPath $p).Length) bytes at $p, the baseline's manifest says $($c.file_size)" }
    }
    return $faults
}
if (-not $CkptsDir) {
    # This family's weights are split across stores on some machines (a store can hold empty placeholders for the transformer while the real file sits in the reference engine's store),
    # and the core and the worker take ONE root. The store is the first candidate that holds every component of the baseline's manifest at its recorded size: this tree's ckpts, the shared
    # checkout's, then the reference engine's own (ZETHUS_REFERENCE_ENGINE_ROOT\ckpts, the way backend/app/config.py names it). None does: the shared checkout's is kept, and the weights
    # gate below refuses with what is missing (pass -CkptsDir with the store that holds them).
    $storeCandidates = @((Join-Path $root 'ckpts'), (Join-Path $mainRoot 'ckpts'))
    if ($env:ZETHUS_REFERENCE_ENGINE_ROOT) { $storeCandidates += (Join-Path $env:ZETHUS_REFERENCE_ENGINE_ROOT 'ckpts') }
    $CkptsDir = Join-Path $mainRoot 'ckpts'
    foreach ($candidate in ($storeCandidates | Select-Object -Unique)) { if (@(Get-StoreFaults $candidate).Count -eq 0) { $CkptsDir = $candidate; break } }
}
# The core's H3 route serves the baseline's own geometry when each side's latent grid, ceil(size / snap), is even (the transformer's patch is 2x2; native/core/src/ipc_engine.cpp,
# the H3 job's validation; the snap is the manifest's size_snap, 16 for this family): 832x480 is a 52x30 grid. Nothing is rounded here, as the LTX cell's session has to do (its core
# serves multiples of 64), and the record says so; h3_cell_check.py holds the request and the clip to the baseline's size and works the grid out again.
$snap = 0
$manifestFile = Join-Path $root ([string]$base.manifest.path -replace '/', '\')
if (Test-Path -LiteralPath $manifestFile) { try { $snap = [int](Get-Content -LiteralPath $manifestFile -Raw | ConvertFrom-Json).size_snap } catch { $snap = 0 } }
$gridW = 0; $gridH = 0
if ($snap -gt 0) { $gridW = [int][math]::Ceiling([double]$fz.width / [double]$snap); $gridH = [int][math]::Ceiling([double]$fz.height / [double]$snap) }
$size = "{0}x{1}" -f $fz.width, $fz.height
$geometry = [ordered]@{ baseline = $size; requested = $size; snap = $snap; grid = ("{0}x{1}" -f $gridW, $gridH) }
$geometryServable = ($snap -gt 0 -and $gridW -gt 0 -and $gridH -gt 0 -and $gridW % 2 -eq 0 -and $gridH % 2 -eq 0)
"geometry: the baseline says $($geometry.baseline); served as it is (the core's H3 size rule: the latent grid ceil(size / $snap) is even on each axis: $($geometry.grid))"
$cancelMs = [int]$base.tolerances.cancel.cancel_latency_ms_max
$anchorDump = Join-Path $root $def.anchorDump

function Get-RunnerArgs([string]$kind, [string]$jobTag, [string]$trigger) {
    # the one place a job's command line is made: the live legs and the dry run both read it. Every field is the baseline's own.
    $a = @('tools/ops/run_generation_test.py', '--model', $def.model, '--prompt', [string]$fz.prompt, '--resolution', $size, '--frames', "$($fz.frames)",
           '--steps', "$($fz.steps)", '--seed', "$($fz.seed)", '--timeout', "$TimeoutSec")
    if ([string]$fz.negative_prompt) { $a += @('--negative', [string]$fz.negative_prompt) }
    if ($kind -eq 'cancel') {
        $a += @('--cancel-at', $trigger, '--test-cancel-ms', "$cancelMs")
    } else {
        $a += @('--expect-engine', 'hybrid')
        if ($fz.audio.enabled) { $a += '--expect-audio' }
    }
    $a += @('--tag', $jobTag)
    return $a
}

# the post-steps' command lines, made in one place for the live run and the dry run. The anchor measurement fills quality.tensor of a completion's receipt from the job's own two
# retained latents against the Z-148 legacy VSA dump; the gate then reads the merged receipt against the baseline and the anchor's receipt (the cancel receipt rides with c1's, the
# determinism reference with every completion's); the reference compares the two completions' latents, frames, audio and mp4 byte for byte.
function Get-CompareArgs([string]$video, [string]$audio, [string]$receiptPath, [string]$merged, [string]$cancelPath) {
    $a = @('native\tools\h3_latent_compare.py', '--video', $video, '--audio', $audio, '--anchor', $anchorDump, '--merge-into', $receiptPath, '--out', $merged)
    if ($cancelPath) { $a += @('--cancel-receipt', $cancelPath) }
    return $a
}
function Get-GateArgs([string]$merged, [string]$cancelPath, [string]$reference) {
    $a = @('tools\ops\probe_phase3_gate.py', '--baseline', ($def.baseline -replace '\\', '/'), '--receipt', $merged, '--anchor', $def.anchorReceipt)
    if ($cancelPath) { $a += @('--cancel-receipt', $cancelPath) }
    if ($reference) { $a += @('--native-reference', $reference) }
    return $a
}
function Get-ReferenceArgs([string]$c1Receipt, [string]$c3Receipt, [string]$out) {
    return @('native\tools\h3_native_reference.py', '--job', "gateway_c1=$c1Receipt", '--job', "gateway_c3=$c3Receipt", '--tag', "${Tag}_native_reference", '--out', $out)
}

$plan = @(@{ id = 'c1'; kind = 'completion'; cancel_at = '' }, @{ id = 'c2'; kind = 'cancel'; cancel_at = $CancelAt }, @{ id = 'c3'; kind = 'completion'; cancel_at = '' })
if ($NoCancel) { $plan = @($plan | Where-Object { $_.id -ne 'c2' }) }
if ($NoRepeat) { $plan = @($plan | Where-Object { $_.id -ne 'c3' }) }

if ($DryRun) {
    "--- dry run: nothing is started, no lease is taken, no file is written"
    "cell $Cell ($($def.ticket)), tag $Tag, route table: $(if ($InTreeRoutes) { 'the repository''s own (in-tree)' } else { 'a provisional copy with the floor lowered to the family''s own state' })"
    foreach ($job in $plan) { "leg $($job.id) [$($job.kind)]: python $((Get-RunnerArgs $job.kind "${Tag}_$($job.id)" $job.cancel_at) -join ' ')" }
    "poll gauge: $(if ($NoPollGauge) { 'off (-NoPollGauge)' } else { 'on, the core writes one file per job into the session''s own poll_gauge folder (ZETHUS_POLL_GAUGE)' })"
    "staging: the gateway is started with ZETHUS_KEEP_H3_STAGING=1 (the hybrid job keeps its two output latents for the anchor measurement); nothing else is set for it"
    if ($NoPost) { "post-steps: off (-NoPost)" }
    else {
        $hasC2 = [bool]($plan | Where-Object { $_.id -eq 'c2' })
        $hasC3 = [bool]($plan | Where-Object { $_.id -eq 'c3' })
        $refPlaceholder = if ($hasC3) { '<reference>' } else { '' }
        if ($hasC3) { "post-step reference: python $((Get-ReferenceArgs '<c1 receipt>' '<c3 receipt>' '<reference>') -join ' ')" }
        foreach ($job in @($plan | Where-Object { $_.kind -eq 'completion' })) {
            $cancelRef = if ($job.id -eq 'c1' -and $hasC2) { '<c2 receipt>' } else { '' }
            "post-step $($job.id) anchor measurement: python $((Get-CompareArgs "<$($job.id) retained dir>\video_latent.safetensors" "<$($job.id) retained dir>\audio_latent.safetensors" "<$($job.id) receipt>" "<$($job.id) merged>" $cancelRef) -join ' ')"
            "post-step $($job.id) gate: python $((Get-GateArgs "<$($job.id) merged>" $cancelRef $refPlaceholder) -join ' ')"
        }
    }
    "judge: python $PSScriptRoot\h3_cell_check.py --legs <log>\legs.json --post <log>\post.json --receipts-dir <root>\outputs\receipts"
    exit 0
}

# The production defaults. A stale export of any of these would make the proof a different experiment: ZETHUS_FORCE_ROUTE is a diagnostic override that
# routes around the policy under test, the text cache and the bank budget are read by the gateway when it starts, and ZETHUS_CORE_PIPE_BASE (a probe's
# private pipe name, left in an agent's shell) would put this session's core and gateway on a pipe the product never uses. The names present at the start
# are recorded; everything but the interpreter's name is cleared in THIS process (the caller's shell is not touched), and the session sets what it needs.
function Clear-ZethusEnv {
    $present = @(Get-ChildItem Env: | Where-Object { $_.Name -like 'ZETHUS_*' } | ForEach-Object { $_.Name })
    Remove-Item Env:ZETHUS_FORCE_ROUTE, Env:ZETHUS_NATIVE_ROUTES, Env:ZETHUS_TEXT_CACHE, Env:ZETHUS_NATIVE_RESIDENT_BUDGET_MB, Env:ZETHUS_KEEP_H3_STAGING -ErrorAction SilentlyContinue
    $cleared = @($present | Where-Object { $_ -ne 'ZETHUS_PYTHON' })
    foreach ($name in $cleared) { Remove-Item "Env:$name" -ErrorAction SilentlyContinue }
    return [ordered]@{ present = $present; cleared = $cleared }
}
$envSweep = Clear-ZethusEnv
$zethusEnv = @($envSweep.present)
$zethusCleared = @($envSweep.cleared)
if ($zethusCleared.Count -gt 0) { "ZETHUS_* variables present at the start and cleared for this session (the product defaults): $($zethusCleared -join ', ')" }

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

# ---- the gates before the lease. A live session stops at the first refusal; -PreflightOnly keeps going and reports them all.
$refusals = New-Object System.Collections.ArrayList
function Refuse([int]$code, [string]$why) {
    $why
    if ($PreflightOnly) { [void]$refusals.Add([ordered]@{ code = $code; why = $why }); return }
    exit $code
}

$pending = @(Get-ChildItem (Join-Path $mainRoot 'Temp\gpu_jobs\pending') -File -ErrorAction SilentlyContinue)
if ($pending.Count -gt 0 -and -not $IgnorePending) { Refuse 7 "$($pending.Count) job(s) are filed for the card (first: $($pending[0].Name)); the queue decides who has it (or pass -IgnorePending, knowingly)" }
if (Get-Process zethus-core -ErrorAction SilentlyContinue) { Refuse 4 "a zethus-core is already running; refusing to start a second one" }
. "$PSScriptRoot\gateway_guard.ps1"      # Test-NoZethusPython, Start-OwnGateway, Stop-OwnGateway: a session stops only a gateway it started (Z-195, Z-266)
if (Get-NetTCPConnection -LocalPort 31100 -State Listen -ErrorAction SilentlyContinue) {
    Refuse 4 "something already listens on 31100 (the Studio's gateway, the owner's: it holds the port and the card's memory, and this session never stops it); refusing"
}
if (-not (Test-NoZethusPython)) { Refuse 4 "a Zethus gateway or worker python is alive (listed above); it is not this session's, and the session does not touch it" }

# a quiet CPU, recorded: a build or a test in flight is a loaded machine, and a timing taken against one is not a baseline
$buildNames = '^(cl|link|lld-link|ninja|cmake|ctest|msbuild|clang|clang\+\+|hipcc|nvcc|devenv)$'
$buildCommands = 'ctest|pytest|probe_[a-z_0-9]+\.py|ci_check\.py|land\.py|build\.ps1|cmake --build|ninja '
$busy = @(Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -match $buildNames } | ForEach-Object { "$($_.ProcessName) (pid $($_.Id))" })
# a build or a test command line counts only on an interpreter that runs it: an app host (an editor's or an agent harness's own process) keeps the
# text of a command it spawned in its own command line long after it is over, and that is not a load (Z-241's session met one)
$interpreters = '^(python|pythonw|powershell|pwsh|cmd)\.exe$'
$busy += @(Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessId -ne $PID -and $_.Name -match $interpreters -and $_.CommandLine -match $buildCommands -and $_.CommandLine -notmatch 'cell_session|cell_check' } |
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
    if (-not $IgnoreBusy) { Refuse 8 "a timing taken against a loaded machine is not a baseline: wait for it (or pass -IgnoreBusy, knowingly)" }
}

# the core this tree describes (lineage of the last compiled-input commit, not a clock)
$fresh = & python (Join-Path $mainRoot 'tools\ops\core_freshness.py') (Join-Path $bin 'zethus-core.exe') --repo $mainRoot 2>&1
$freshExit = $LASTEXITCODE
$fresh | Out-File "$log\core_freshness.txt"
"core freshness against main's tree (exit $freshExit): $($fresh | Select-Object -First 1)"
if ($freshExit -ne 0 -and -not $AllowStaleCore) {
    Refuse 5 "the core is not fresh against main's tree; the shared HIP set is rebuilt from main (native\tools\build.ps1 -Preset windows-msvc-hip-release) or pass -AllowStaleCore, knowingly"
}
# host RAM: the int8_convrot transformer (23.1 GB) and the Qwen3-VL encoder (15.7 GB) are read through the file cache and staged in host memory, and a machine out of RAM pages to the system drive
$freeRamGb = [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB, 1)
"available host RAM: $freeRamGb GB (free plus the standby file cache; the session wants at least $MinFreeRamGb)"
if ($freeRamGb -lt $MinFreeRamGb) { Refuse 6 "not enough available host RAM; whoever holds it has to let go first (or lower -MinFreeRamGb, knowingly)" }

# the weights: every component of the baseline's manifest is in the store at the size the baseline recorded
$missingFiles = @(Get-StoreFaults $CkptsDir)
if ($missingFiles.Count -gt 0) { Refuse 2 "the checkpoint store does not match the baseline's manifest: $($missingFiles -join ' | ')" }
else { "checkpoint store ${CkptsDir}: all $(@($base.manifest.components).Count) components of the baseline's manifest are present at their recorded sizes" }

# the geometry: the core would refuse a size whose latent grid is odd on an axis, after the worker's text pre-stage had run (the LTX cell's first live attempt was refused that way)
if (-not $geometryServable) { Refuse 2 "the baseline's geometry $($geometry.baseline) is not one the core serves (snap $snap, latent grid $($geometry.grid): each axis must be even)" }
else { "geometry check: $($geometry.baseline) at snap $snap is a $($geometry.grid) latent grid, even on both axes" }

# the anchor the post-steps measure against: the Z-148 legacy VSA dump and the receipt that describes it (the post-steps run after the lease, so a missing file costs no card time,
# but the record names it before the lease is spent)
$anchorFiles = @($anchorDump, (Join-Path $root ($def.anchorReceipt -replace '/', '\')))
$anchorMissing = @($anchorFiles | Where-Object { -not (Test-Path -LiteralPath $_) })
if ($anchorMissing.Count -gt 0 -and -not $NoPost) { Refuse 2 "the anchor the post-steps measure against is not on disk: $($anchorMissing -join ' | ') (or pass -NoPost, and measure afterwards)" }
else { "anchor: the legacy VSA dump and its receipt are on disk" }

# the text cache: a first job that hits it never runs the encoder, and the session would prove nothing about the worker's pre-stage (h3_cell_check.py judges it)
$cacheDir = Join-Path $root "Temp\ipc_text_cache\$Cell"
$cacheEntries = @(Get-ChildItem $cacheDir -Directory -ErrorAction SilentlyContinue).Count
"text cache entries already on disk for $Cell : $cacheEntries (c1 is judged to miss; a cached prompt would make it a hit)"

function Get-Sha256Hex([string]$path) {
    # The digest of a file's bytes as lower-case hex, through .NET. Get-FileHash lives in Microsoft.PowerShell.Utility, and a Windows PowerShell started from PowerShell 7 (an agent
    # harness, Start-Process) inherits PowerShell 7's module path and loads its 7.0.0.0 stub of that module, which has no Get-FileHash: the statement died inside the try block of
    # the Z-267 window (2026-10-31) and took legs.json and the judge's verdict with it. $null when the file cannot be read, never an error.
    $sha = [System.Security.Cryptography.SHA256]::Create()
    try {
        $stream = [System.IO.File]::OpenRead($path)
        try { return ([BitConverter]::ToString($sha.ComputeHash($stream)) -replace '-', '').ToLower() } finally { $stream.Dispose() }
    } catch { return $null } finally { $sha.Dispose() }
}

# the route table: the gateway reads the repository's, or a provisional copy of it that differs in its floor only (lowered to the family's own state, the entry not promoted: see the header)
$repoRoutes = Join-Path $root 'backend\app\engine\ipc\native_routes.json'
$repoShaBefore = Get-Sha256Hex $repoRoutes
if (-not $repoShaBefore) { Refuse 2 "the repository's route table cannot be read for its digest ($repoRoutes)" }
$provFile = Join-Path $log 'native_routes.provisional.json'
$provSha = ''
if ($InTreeRoutes) { $routeMode = 'in_tree' } else { $routeMode = 'provisional_floor' }
if (-not $InTreeRoutes) {
    & $py "$PSScriptRoot\provisional_floor.py" --family $Cell --table $repoRoutes --out $provFile *> "$log\provisional_floor.log"
    if ($LASTEXITCODE -ne 0) { Refuse 2 "could not write the provisional route table (see $log\provisional_floor.log; when the family's entry already meets the floor, pass -InTreeRoutes): $(Get-Content "$log\provisional_floor.log" -ErrorAction SilentlyContinue | Select-Object -Last 1)" }
    else {
        $provSha = Get-Sha256Hex $provFile
        if (-not $provSha) { Refuse 2 "the provisional route table cannot be read for its digest ($provFile)" }
        $routesCheck = @(& $py "$PSScriptRoot\provisional_floor.py" --check --repo-table $repoRoutes --prov-table $provFile --family $Cell 2>&1)
        $routesExit = $LASTEXITCODE
        $routesCheck | Select-Object -Last 2
        if ($routesExit -ne 0) { Refuse 2 "the provisional route table is not the repository's table with the floor lowered to this family's own state" }
    }
}
# what the tables read, for the record (h3_cell_check.py reads both files itself and holds them to provisional_floor.py's check)
$repoFloor = ''; $provFloor = ''; $entryState = ''
try {
    $repoTable = Get-Content -LiteralPath $repoRoutes -Raw | ConvertFrom-Json
    $repoFloor = [string]$repoTable.minimum_qualification
    $entryState = [string]((@($repoTable.routes | Where-Object { $_.family -eq $Cell }) | Select-Object -First 1).qualification)
    if ($provSha) { $provFloor = [string]((Get-Content -LiteralPath $provFile -Raw | ConvertFrom-Json).minimum_qualification) }
} catch { Refuse 2 "the route tables cannot be read for their floors: $($_.Exception.Message)" }
"route tables: the repository's floor reads $repoFloor, $Cell's entry reads $entryState$(if ($provSha) { ", the session copy's floor reads $provFloor" })"

# what the numbers will belong to: the commit, and whether anything the session runs was modified
$head = (git -C $root rev-parse HEAD 2>$null)
$dirtyBackend = @(git -C $root status --porcelain -- backend native CMakeLists.txt tools/ops/run_generation_test.py 2>$null)
"tree: $root at $head; modified files under backend/ and native/: $($dirtyBackend.Count)"
if ($dirtyBackend.Count -gt 0 -and -not $AllowDirty) {
    $dirtyBackend | Select-Object -First 8 | ForEach-Object { "  $_" }
    Refuse 9 "the tree the session runs from has $($dirtyBackend.Count) modified file(s) under backend/ or native/ (the first are listed above): the judge fails the record of a tree that was not clean, so the lease would be spent for nothing; commit or stash them, run from a clean tree (-RunRoot), or pass -AllowDirty to look at a run anyway"
}

function Write-Utf8([string]$path, [string]$text) { [IO.File]::WriteAllText($path, $text, (New-Object System.Text.UTF8Encoding($false))) }
Write-Utf8 "$log\session_info.json" ((@{ cell = $Cell; ticket = $def.ticket; tag = $Tag; run_root = $root; head = $head; dirty_files = @($dirtyBackend); route_mode = $routeMode
        repo_floor = $repoFloor; provisional_floor = $provFloor; entry_state = $entryState
        provisional_sha256 = $provSha; repo_sha256_before = $repoShaBefore; core_freshness_exit = $freshExit; allow_stale_core = [bool]$AllowStaleCore
        ckpts = $CkptsDir; bin = $bin; python = $py; zethus_env_at_start = @($zethusEnv); zethus_env_cleared = @($zethusCleared); text_cache_entries = $cacheEntries; free_ram_gb = $freeRamGb
        min_dedicated_mb = $def.minDedicatedMb; busiest_processes = @($busiest); build_or_test_running = @($busy); geometry = $geometry; anchor_dump = $anchorDump
        refusals = @($refusals); started = (Get-Date -Format 'o') }) | ConvertTo-Json -Depth 4)

# which PowerShell runs this, and which Microsoft.PowerShell.Utility it loaded: a Windows PowerShell started from PowerShell 7 loads PowerShell 7's 7.0.0.0 stub (see Get-Sha256Hex)
$utilityModule = Get-Module Microsoft.PowerShell.Utility | Select-Object -First 1
$psHost = [ordered]@{ edition = [string]$PSVersionTable.PSEdition; version = [string]$PSVersionTable.PSVersion
                      utility_module = $(if ($utilityModule) { "$($utilityModule.Version) $($utilityModule.Path)" } else { '' }) }
"PowerShell host: $($psHost.edition) $($psHost.version), Microsoft.PowerShell.Utility $($psHost.utility_module)"

python $lease status 2>&1 | Out-File "$log\lease_status_before.txt"
if ($PreflightOnly) {
    (Get-Content "$log\lease_status_before.txt" | Select-Object -First 1)
    if ($refusals.Count -gt 0) {
        "--- preflight only: $($refusals.Count) gate(s) would refuse the session now:"
        foreach ($r in $refusals) { "  [exit $($r.code)] $($r.why)" }
        exit ([int]$refusals[0].code)
    }
    "--- preflight only: every check before the lease passed; nothing was started and the lease was not taken"
    exit 0
}
python $lease acquire --agent cursor --task "$($def.ticket) first gateway hybrid job on $Cell ($Tag)" --min-dedicated-mb $def.minDedicatedMb --min-shared-mb 3200 --ttl $LeaseTtlMin
if ($LASTEXITCODE -ne 0) { "lease not acquired (exit $LASTEXITCODE): not starting anything"; exit 3 }

# ---- the pieces the legs share. Output inside a function goes to the host: a function's value is what it returns, nothing else.
function Stop-Gateway {
    # Only the gateway this session started (the processes Start-OwnGateway recorded, each checked by pid and creation time), never other agents' python.
    # The core is not a child of it and stays.
    return (Stop-OwnGateway)
}

function Start-Gateway {
    $env:ZETHUS_PYTHON = $py
    Start-OwnGateway "$log\gateway_start.log"
    $code = $LASTEXITCODE
    Get-Content "$log\gateway_start.log" | Select-Object -Last 4 | Out-Host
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

function Invoke-Runner([string]$kind, [string]$jobTag, [string]$runLog, [string]$trigger) {
    # The runner's console, one epoch-millisecond stamp in front of every line the moment it arrives. PYTHONUNBUFFERED, or the lines arrive in one burst at exit.
    $runnerArgs = Get-RunnerArgs $kind $jobTag $trigger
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

function Get-JobRecord([string]$receiptFile, [int]$port = 31100) {
    # The gateway's own record of a job (GET /api/v1/jobs/<id>), read while the gateway is still up. The worker's cancel latency (the flag set -> the job unwound) is kept there and
    # nowhere in the runner's receipt, and it is the figure between the runner's (request -> terminal event) and the core's own (its poll said yes -> run() returned, in the core's
    # log). $null when the record cannot be read: the readings then say so, and nothing is judged on it.
    try {
        $path = if ([System.IO.Path]::IsPathRooted($receiptFile)) { $receiptFile } else { Join-Path $root $receiptFile }
        $jobId = (Get-Content -LiteralPath $path -Raw -ErrorAction Stop | ConvertFrom-Json).job_id
        if (-not $jobId) { return $null }
        $rec = Invoke-RestMethod -Uri "http://127.0.0.1:$port/api/v1/jobs/$jobId" -TimeoutSec 5 -ErrorAction Stop
        return [ordered]@{ job_id = [string]$jobId; status = $rec.status; event = $rec.event; cancel_latency_ms = $rec.cancel_latency_ms; ts = $rec.ts; error = $rec.error }
    } catch { return $null }
}

function Get-HealthView([string]$label, [int]$port = 31100) {
    # The worker's view of the device beside the operating system's counter, as the gateway publishes both (GET /api/v1/system/health): vram_dedicated_runtime_mb is what the
    # worker's own runtime says it holds, vram_dedicated_os_mb the counter the guard and the lease judge, vram_dedicated_os_source how fresh that counter is (live, last_sample,
    # unavailable), vram_dedicated_os_age_s its age, vram_dedicated_used_mb the larger of the two. Kept at every ledger boundary under the same label (Z-267, msg-099 section 2):
    # the runtime view against the counter is what separates what the worker's runtime holds from what the system has booked to it. A reading that could not be made is still a row
    # (read_ok false), and nothing is judged on it. The same reading names the route manifest the gateway has in force (native_routes.manifest, the file's name: Z-253, msg-099
    # section 3), which h3_cell_check.py holds to the table the session pointed the gateway at.
    $row = [ordered]@{ label = $label; read_ok = $false }
    try {
        $health = Invoke-RestMethod -Uri "http://127.0.0.1:$port/api/v1/system/health" -TimeoutSec 10 -ErrorAction Stop
        $row['read_ok'] = $true
        foreach ($key in 'vram_dedicated_used_mb', 'vram_dedicated_runtime_mb', 'vram_dedicated_os_mb', 'vram_dedicated_os_source', 'vram_dedicated_os_age_s') { $row[$key] = $health.$key }
        $row['native_routes_manifest'] = $health.native_routes.manifest
        $row['native_routes_core_connected'] = $health.native_routes.core_connected
    } catch { $row['read_ok'] = $false }
    return $row
}

function Get-GpuLedger([string]$label) {
    # Who holds the card at this moment, by process (gpu_ledger.py: the per-process counters the lease reads, each process named by its part in the session: core, gateway, worker,
    # shell, other). Kept at every leg boundary: what the other tenants held is what separates one session's shared-memory reading from another's (Z-268), and the worker's
    # footprint after a job is the residue the next job starts against. A reading that could not be made is still a row (read_ok false) and the judge fails the record for it.
    $file = Join-Path $log "ledger_$label.json"
    $unread = [ordered]@{ schema = 'zethus.gpu_ledger/1'; label = $label; read_ok = $false }
    try {
        $said = @(python (Join-Path $PSScriptRoot 'gpu_ledger.py') --label $label --out $file --core-pid ([int]$core.Id) --lease $lease 2>&1)
        if ($said.Count -gt 0) { "$($said[-1])" | Out-Host }
        if (-not (Test-Path -LiteralPath $file)) { return $unread }
        return (Get-Content -LiteralPath $file -Raw -ErrorAction Stop | ConvertFrom-Json)
    } catch { return $unread }
}

$core = $null; $failed = $false
$legs = New-Object System.Collections.ArrayList
$ledgers = New-Object System.Collections.ArrayList
$healthViews = New-Object System.Collections.ArrayList
try {
    Remove-Item Env:HIP_VISIBLE_DEVICES, Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue
    $env:ZETHUS_GPU_LEASE_HELD = '1'
    $env:ZETHUS_CKPTS_DIR = $CkptsDir
    # The core's poll gauge: a folder of the session's own, emptied of an earlier run's files (the core numbers its files from 0001 each time it starts), named for the core alone.
    $gaugeDir = ''
    if (-not $NoPollGauge) {
        $gaugeDir = Join-Path $log 'poll_gauge'
        New-Item -ItemType Directory -Force -Path $gaugeDir | Out-Null
        foreach ($stale in @(Get-ChildItem -LiteralPath $gaugeDir -Filter 'poll_gauge_*.json' -ErrorAction SilentlyContinue)) { Remove-Item -LiteralPath $stale.FullName -Force -ErrorAction SilentlyContinue }
    }
    $gaugeSeen = @()
    # c1 must be a text-cache miss (the worker's encoder runs). An entry an earlier run left would make it a hit, and h3_cell_check.py would fail the session after the lease was
    # spent. The cell's cache directory is set aside, never deleted: the engine makes a fresh one, c1 writes its entry, c3 reads it.
    $textCacheAside = ''
    if (Test-Path -LiteralPath $cacheDir) {
        $textCacheAside = Join-Path (Split-Path $cacheDir -Parent) ('{0}.aside_{1}_{2}' -f $Cell, $Tag, (Get-Date -Format 'yyyyMMdd-HHmmss'))
        try { Move-Item -LiteralPath $cacheDir -Destination $textCacheAside -ErrorAction Stop } catch { "could not set the text cache aside: $($_.Exception.Message)"; $failed = $true; exit 1 }
        "text cache: the $cacheEntries entr$(if ($cacheEntries -eq 1) { 'y' } else { 'ies' }) of $Cell set aside to $textCacheAside, so that c1 misses"
    }
    $env:TEMP = Join-Path $root 'Temp\native_core'; $env:TMP = $env:TEMP; $env:TMPDIR = $env:TEMP
    New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null
    if ($gaugeDir) { $env:ZETHUS_POLL_GAUGE = $gaugeDir }
    $core = Start-Process -FilePath "$bin\zethus-core.exe" -ArgumentList @('serve', '--backend', 'hip', '--plugin-dir', $bin) `
        -RedirectStandardOutput "$log\core_stdout.log" -RedirectStandardError "$log\core_stderr.log" -PassThru -WindowStyle Hidden
    $env:TEMP = Join-Path $root 'Temp'; $env:TMP = $env:TEMP; $env:TMPDIR = $env:TEMP
    Remove-Item Env:ZETHUS_POLL_GAUGE -ErrorAction SilentlyContinue
    "core pid $($core.Id)"
    $coreStarted = ''
    try { $coreStarted = $core.StartTime.ToString('o') } catch { $coreStarted = '' }
    $ready = $false
    for ($i = 0; $i -lt 60; $i++) {
        Start-Sleep -Seconds 1
        if ($core.HasExited) { "core exited early: $($core.ExitCode)"; break }
        if ((Get-Content "$log\core_stdout.log" -ErrorAction SilentlyContinue | Select-String 'core_ready')) { $ready = $true; break }
    }
    if (-not $ready) { "core did not become ready"; Get-Content "$log\core_stderr.log" -Tail 10; $failed = $true; exit 1 }
    (Get-Content "$log\core_stdout.log" | Select-String 'core_ready' | Select-Object -First 1).Line
    & "$bin\zethus-core.exe" --version 2>&1 | Select-Object -First 1

    # the route the gateway will choose, against the live core (CPU only): hybrid, or the session stops with nothing run
    if (-not $InTreeRoutes) { $env:ZETHUS_NATIVE_ROUTES = $provFile }
    "--- route check (CPU, the repo's own routing against the live core, on the $routeMode table)"
    & $py "$PSScriptRoot\route_check.py" --model $def.model *> "$log\route_check.log"
    $routeExit = $LASTEXITCODE
    Get-Content "$log\route_check.log" | Select-Object -Last 3
    # the decision the repository's own code made (route_check.py prints it as one JSON object after "route decision:"), kept whole: the file that decided is in it (manifest_path)
    $routeDecision = $null
    try {
        $decisionLine = Select-String -Path "$log\route_check.log" -Pattern '^route decision:\s*(\{.*\})\s*$' -ErrorAction Stop | Select-Object -Last 1
        if ($decisionLine) { $routeDecision = $decisionLine.Matches[0].Groups[1].Value | ConvertFrom-Json }
    } catch { $routeDecision = $null }
    if ($routeExit -ne 0) { "route check failed: the gateway would not choose hybrid for $($def.model)"; $failed = $true; exit 1 }

    "--- gateway"
    # the hybrid job keeps its two output latents (the worker's staging directory is named in the receipt): for the gateway only, and removed again in the finally block
    $env:ZETHUS_KEEP_H3_STAGING = '1'
    if (-not (Start-Gateway)) { "gateway did not become healthy"; $failed = $true; exit 1 }
    foreach ($job in $plan) {
        if ($core.HasExited) { "the core is gone ($($core.ExitCode)): stopping"; $failed = $true; break }
        $jobTag = "${Tag}_$($job.id)"
        $runLog = "$log\run_$($job.id).log"
        "--- $($job.id) ($($job.kind)): $jobTag"
        $memBefore = Get-HostMemory
        if ($memBefore) { "host memory before $($job.id): available $($memBefore.available_gb) GB, free $($memBefore.free_gb) GB, standby $($memBefore.standby_gb) GB, modified $($memBefore.modified_gb) GB" }
        [void]$ledgers.Add((Get-GpuLedger "before_$($job.id)"))
        [void]$healthViews.Add((Get-HealthView "before_$($job.id)"))
        $legExit = Invoke-Runner $job.kind $jobTag $runLog $job.cancel_at
        "runner exit: $legExit"
        [void]$ledgers.Add((Get-GpuLedger "after_$($job.id)"))
        [void]$healthViews.Add((Get-HealthView "after_$($job.id)"))
        $receipt = ''
        $line = Select-String -Path $runLog -Pattern '^\d+\s+\s*receipt:\s*(.+)$' -ErrorAction SilentlyContinue | Select-Object -Last 1
        if ($line) { $receipt = $line.Matches[0].Groups[1].Value.Trim() }
        $jobRecord = $null
        if ($receipt) { $jobRecord = Get-JobRecord $receipt }
        # The leg's gauge file: whatever the folder holds now that it did not before the leg. The core writes it as the job ends, before it reports the end; the wait below is for a slow disk.
        $gaugeFiles = @()
        if ($gaugeDir) {
            for ($attempt = 0; $attempt -lt 6 -and $gaugeFiles.Count -eq 0; $attempt++) {
                if ($attempt -gt 0) { Start-Sleep -Milliseconds 500 }
                $gaugeNow = @(Get-ChildItem -LiteralPath $gaugeDir -Filter 'poll_gauge_*.json' -ErrorAction SilentlyContinue | Sort-Object Name | ForEach-Object { $_.Name })
                $gaugeFiles = @($gaugeNow | Where-Object { $gaugeSeen -notcontains $_ })
            }
            $gaugeSeen = @($gaugeSeen) + $gaugeFiles
        }
        [void]$legs.Add([ordered]@{ id = $job.id; kind = $job.kind; tag = $jobTag; receipt = $receipt; runlog = $runLog; exit = $legExit; host_memory_before = $memBefore; job_record = $jobRecord
                                    poll_gauge = @($gaugeFiles) })
        if ($legExit -ne 0 -or -not $receipt) {
            $failed = $true
            # A cancel leg that wrote its receipt and left the core alive (the LTX cell's live attempt: unwound in 541 ms against a 250 ms bound) has not hurt the core or the
            # gateway, and the repeat still has something to show (a cache hit, the same latents after a cancel). The session goes on to it; the judge fails the session for the miss
            # either way. Every other failed leg stops here.
            if ($job.kind -eq 'cancel' -and $receipt -and -not $core.HasExited) { "the cancel leg missed (runner exit $legExit) but wrote its receipt and the core is alive: going on to the repeat (the judge fails the session for the miss either way)" }
            else { "the runner did not end well: stopping here, the card is released (the check will say what it can)"; break }
        }
        Start-Sleep -Seconds $GapSec
    }

    # the record the check reads about the session itself. Every read below is guarded: one that fails is named in record_errors (the judge fails a record that has one) and costs
    # nothing else, because legs.json is what the judge reads. A statement that died here once (Get-FileHash, the Z-267 window) took the record and the verdict with it.
    $recordErrors = New-Object System.Collections.ArrayList
    $coreAlive = $false; $shimLines = -1; $repoShaAfter = $null; $changedDuring = @()
    try { $coreAlive = -not $core.HasExited } catch { [void]$recordErrors.Add("core liveness: $($_.Exception.Message)") }
    $gwLog = Join-Path $root 'backend\logs\backend-31100.log'
    if (Test-Path -LiteralPath $gwLog) { $shimLines = @(Select-String -Path $gwLog -Pattern '\[rehearsal-shim\]' -ErrorAction SilentlyContinue).Count }
    else { [void]$recordErrors.Add("no gateway log at ${gwLog}: the shim lines cannot be counted") }
    $repoShaAfter = Get-Sha256Hex $repoRoutes
    if (-not $repoShaAfter) { [void]$recordErrors.Add("the repository's route table could not be read for its digest at the end of the session") }
    # did code the session runs move on the tree while it ran (a landing)? a docs-only commit does not count
    try {
        $changedDuring = @(git -C $root diff --name-only $head HEAD -- backend native CMakeLists.txt tools/ops/run_generation_test.py 2>$null)
        if ($LASTEXITCODE -ne 0) { [void]$recordErrors.Add("git diff exited ${LASTEXITCODE}: whether code moved during the session is not known") }
    } catch { [void]$recordErrors.Add("git diff: $($_.Exception.Message)") }
    if ($changedDuring.Count -gt 0) { "files changed on the tree while the session ran: $($changedDuring -join ', ')" }
    if ($recordErrors.Count -gt 0) { "the record has $($recordErrors.Count) failed read(s): $($recordErrors -join ' | ')"; $failed = $true }
    try {
        Write-Utf8 "$log\legs.json" (([ordered]@{ record_version = 1; cell = $Cell; ticket = $def.ticket; tag = $Tag; run_root = $root; head = $head; dirty_files = @($dirtyBackend)
                core_pid = $core.Id; core_started = $coreStarted; core_alive_at_end = $coreAlive; core_freshness_exit = $freshExit; allow_stale_core = [bool]$AllowStaleCore
                code_changed_during = @($changedDuring); shim_lines = $shimLines; cancel_at = $CancelAt; python = $py; ckpts = $CkptsDir; bin = $bin
                zethus_env_cleared = @($zethusCleared)
                geometry = $geometry
                keep_staging = $true
                ps_host = $psHost; record_errors = @($recordErrors)
                routes = [ordered]@{ mode = $routeMode; repo_floor = $repoFloor; provisional_floor = $provFloor; entry_state = $entryState; provisional_file = 'native_routes.provisional.json'; provisional_sha256 = $provSha
                                     repo_sha256_before = $repoShaBefore; repo_sha256_after = $repoShaAfter; decision = $routeDecision }
                ledgers = @($ledgers)
                health_views = @($healthViews)
                poll_gauge_on = [bool]$gaugeDir
                legs = @($legs) }) | ConvertTo-Json -Depth 6)
    } catch {
        # the whole record would not serialize: a short one the judge can still read, with the reason in it, so that a verdict comes out and it is red
        [void]$recordErrors.Add("the record could not be written whole: $($_.Exception.Message)")
        $failed = $true
        Write-Utf8 "$log\legs.json" (([ordered]@{ record_version = 1; cell = $Cell; ticket = $def.ticket; tag = $Tag; run_root = $root; head = $head
                record_errors = @($recordErrors); legs = @($legs) }) | ConvertTo-Json -Depth 6)
    }
}
finally {
    "--- teardown"
    [void](Stop-Gateway)
    if ($core -and -not $core.HasExited) { Stop-Process -Id $core.Id -Force }
    Start-Sleep -Seconds 2
    Copy-Item (Join-Path $root 'backend\logs\backend-31100.log') "$log\gateway.log" -ErrorAction SilentlyContinue
    $shimLines = @(Select-String -Path "$log\gateway.log" -Pattern '\[rehearsal-shim\]' -ErrorAction SilentlyContinue).Count
    "rehearsal-shim lines in the gateway log: $shimLines (an official run must show 0)"
    foreach ($leg in $legs) { "receipt $($leg.id): $($leg.receipt)" }
    python $lease release --agent cursor
    python $lease status 2>&1 | Out-File "$log\lease_status_after.txt"
    Remove-Item Env:ZETHUS_GPU_LEASE_HELD, Env:ZETHUS_CKPTS_DIR, Env:ZETHUS_NATIVE_ROUTES, Env:ZETHUS_POLL_GAUGE, Env:ZETHUS_KEEP_H3_STAGING -ErrorAction SilentlyContinue
    "session done; failed=$failed; logs: $log"
}

# ---- CPU only from here: the lease is released, and the card is hidden from the interpreter besides (the anchor is a torch dump, read on the CPU). The post-steps run on whatever
# completions the session left, a partial session included: a cancel leg that missed its bound has not spoiled the two clips, and their anchor measurement is evidence the judge
# reads either way. Every step records its command line, its exit and its log in post.json, which the judge reads beside legs.json; a step that cannot run is named there.
$env:HIP_VISIBLE_DEVICES = '-1'; $env:CUDA_VISIBLE_DEVICES = '-1'
function Resolve-Receipt([string]$path) {
    if (-not $path) { return '' }
    if ([IO.Path]::IsPathRooted($path)) { return $path }
    return (Join-Path $root $path)
}
$postErrors = New-Object System.Collections.ArrayList
$postLegs = New-Object System.Collections.ArrayList
$referenceRecord = $null
if ($legs.Count -gt 0 -and -not $NoPost) {
    "--- post-steps (CPU only: the lease is released and the card is hidden from the interpreter)"
    try {
        $legById = @{}
        foreach ($leg in $legs) { $legById[[string]$leg.id] = $leg }
        $paths = @{}
        foreach ($id in 'c1', 'c2', 'c3') {
            $paths[$id] = ''
            if ($legById.ContainsKey($id) -and $legById[$id].receipt) {
                $candidate = Resolve-Receipt ([string]$legById[$id].receipt)
                if (Test-Path -LiteralPath $candidate) { $paths[$id] = $candidate }
            }
        }
        # the determinism reference: the two completions' latents, frames, audio and mp4, byte for byte (two jobs of one session: the judge says so)
        $referencePath = ''
        if ($paths['c1'] -and $paths['c3']) {
            $referencePath = Join-Path $root ('outputs\receipts\{0}_{1}_native_reference.json' -f (Get-Date -Format 'yyyyMMdd-HHmmss'), $Tag)
            $refArgs = Get-ReferenceArgs $paths['c1'] $paths['c3'] $referencePath
            $refLog = "$log\native_reference.log"
            & $py @refArgs 2>&1 | Out-File -LiteralPath $refLog -Encoding utf8
            $refExit = $LASTEXITCODE
            "native reference exit: $refExit"
            Get-Content $refLog | Select-Object -Last 6
            $referenceRecord = [ordered]@{ path = $referencePath; args = @($refArgs); exit = $refExit; log = $refLog; written = [bool](Test-Path -LiteralPath $referencePath) }
            if (-not $referenceRecord.written) { $referencePath = '' }
        }
        foreach ($leg in @($legs | Where-Object { $_.kind -eq 'completion' })) {
            $id = [string]$leg.id
            $row = [ordered]@{ id = $id; receipt = $paths[$id]; retained_dir = ''; merged = ''; compare_args = @(); compare_exit = $null; compare_log = ''
                               gate_args = @(); gate_exit = $null; gate_log = '' }
            [void]$postLegs.Add($row)
            if (-not $paths[$id]) { [void]$postErrors.Add("${id}: the runner left no receipt to measure"); continue }
            $doc = Get-Content -LiteralPath $paths[$id] -Raw | ConvertFrom-Json
            $dir = ''
            if ($doc.result -and $doc.result.staging_retained -and $doc.result.staging_retained.dir) { $dir = [string]$doc.result.staging_retained.dir }
            if ($dir -and -not [IO.Path]::IsPathRooted($dir)) { $dir = Join-Path $root $dir }
            $row.retained_dir = $dir
            $video = if ($dir) { Join-Path $dir 'video_latent.safetensors' } else { '' }
            $audio = if ($dir) { Join-Path $dir 'audio_latent.safetensors' } else { '' }
            if (-not $dir -or -not (Test-Path -LiteralPath $video) -or -not (Test-Path -LiteralPath $audio)) {
                [void]$postErrors.Add("${id}: the job's output latents were not retained (the receipt's result.staging_retained names '$dir')")
                continue
            }
            $stampPart = (Split-Path $paths[$id] -Leaf).Substring(0, 15)
            $merged = Join-Path $root ('outputs\receipts\{0}_{1}_{2}_merged.json' -f $stampPart, $Tag, $id)
            $cancelHere = if ($id -eq 'c1') { $paths['c2'] } else { '' }
            $cmpArgs = Get-CompareArgs $video $audio $paths[$id] $merged $cancelHere
            $row.merged = $merged; $row.compare_args = @($cmpArgs); $row.compare_log = "$log\anchor_measurement_$id.log"
            & $py @cmpArgs 2>&1 | Out-File -LiteralPath $row.compare_log -Encoding utf8
            $row.compare_exit = $LASTEXITCODE
            "${id} anchor measurement exit: $($row.compare_exit)"
            Get-Content $row.compare_log | Select-Object -Last 5
            if (-not (Test-Path -LiteralPath $merged)) { [void]$postErrors.Add("${id}: the anchor measurement wrote no merged receipt"); continue }
            $gateArgs = Get-GateArgs $merged $cancelHere $referencePath
            $row.gate_args = @($gateArgs); $row.gate_log = "$log\phase3_gate_$id.log"
            & $py @gateArgs 2>&1 | Out-File -LiteralPath $row.gate_log -Encoding utf8
            $row.gate_exit = $LASTEXITCODE
            "${id} phase 3 gate exit: $($row.gate_exit)  (log: $($row.gate_log))"
            Get-Content $row.gate_log | Select-String -Pattern 'FAIL|speed|PASS /' | Select-Object -Last 8
            if ($row.compare_exit -ne 0 -or $row.gate_exit -ne 0) { $failed = $true }
        }
    } catch { [void]$postErrors.Add("post-steps: $($_.Exception.Message)") }
}
if ($legs.Count -gt 0) {
    if ($postErrors.Count -gt 0) { "the post-steps have $($postErrors.Count) failed step(s): $($postErrors -join ' | ')"; $failed = $true }
    Write-Utf8 "$log\post.json" (([ordered]@{ record_version = 1; cell = $Cell; tag = $Tag; skipped = [bool]$NoPost; reference = $referenceRecord; legs = @($postLegs)
            errors = @($postErrors) }) | ConvertTo-Json -Depth 6)
    "--- h3_cell_check (CPU)"
    & $py "$PSScriptRoot\h3_cell_check.py" --legs "$log\legs.json" --post "$log\post.json" --receipts-dir (Join-Path $root 'outputs\receipts') 2>&1 | Out-File -LiteralPath "$log\h3_cell_check.log" -Encoding utf8
    $checkExit = $LASTEXITCODE
    Get-Content "$log\h3_cell_check.log" | Select-Object -Last 90
    "h3_cell_check exit: $checkExit"
    if ($checkExit -ne 0) { $failed = $true }
} else { "no job ran: h3_cell_check not run"; $failed = $true }
if ($failed) { exit 1 }

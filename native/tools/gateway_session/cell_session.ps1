# One leased session: the first gateway job of a cell on the hybrid route (Z-251: ltx25_uncensored x the Q6_K GGUF transformer x hybrid x windows+gfx1100).
#
# lease -> HIP core -> route check on a provisional table -> gateway -> c1 completion -> c2 cancel at denoise:3 -> c3 completion -> c4 cancel at vae_decode:1
#   -> teardown -> cell_check.py
#
# Why it exists. native_routes.json holds the family at build_verified ("below the minimum until its own e2e receipt") and native/qualification/<family>.json
# says the gateway hybrid proof is still owed: the product's own gateway, worker and HIP core, the worker's own text pre-stage, the shared-memory spill
# accounting on the job's vram events, the sub-250 ms cancel. Nothing else has put this family through the gateway. The four jobs are the baseline's frozen
# workload (tools/baselines/<cell>.json, read here, never typed): c1 is the first job of a cold gateway (a text-cache miss, so the worker's encoder runs),
# c2 the same job cancelled at denoise:3, c3 the same job again (a text-cache hit, on a core that has just been cancelled), c4 the same job cancelled inside the
# video VAE decode (Z-267, msg-096: the 250 ms law of CONFORMANCE.md section 7 names no phase, and no cell verdict claims it until a cancel in a phase that has
# no poll of its own reads under it too; the denoise leg alone is a denoise-measured claim). cell_check.py then holds the receipts to what the claim needs;
# it does not promote the family. Raising the route entry is the gate owner's edit after the receipts pass.
#
# The repository's route table is not edited. The gateway is pointed (ZETHUS_NATIVE_ROUTES) at a COPY that differs from it in this family's entry, in
# its qualification and its reason, and in nothing else (provisional_routes.py --table, the table of the tree that runs the gateway; cell_check.py
# --routes-only checks the copy against the original here and again at the end, and the table's digest before and after is in the record).
# -InTreeRoutes leaves the variable unset, for the session that follows the promotion.
#
# What the session refuses (before it takes the lease, each with its exit code): a filed daemon job (7), a running core, a listener on 31100 or a live
# Zethus gateway or worker python - the Studio's, which is the owner's, and which this session never stops (4), a build or a test running (8), a core
# that is not the one main describes (5), too little host RAM (6), a checkpoint store that is not the baseline's manifest (2), a tree with modified files
# under backend/ or native/ (9: the judge fails the record of a tree that was not clean, and the lease would be spent for nothing), a lease that is not free (3).
# -PreflightOnly runs every one of these without stopping at the first, writes session_info.json and exits with the first refusal's code (0 if none):
# the facts an ACQUIRE INTENT quotes, read by the script that will rely on them. -DryRun prints the plan and exits 0 without a lease, a process, a file
# or a look at the machine's state; cell_check.py's self-test runs it, so the command lines cannot drift from the baseline.
#
# The poll gauge (Z-267, F1). The core is started with ZETHUS_POLL_GAUGE naming <log>\poll_gauge, and writes one file there as each job ends (poll_gauge_0001.json, ... in the
# order its jobs began): how many times the job asked whether to stop, the longest stretch between two asks and the two places it lay between, and for a cancel where the first
# yes was seen and how long the run took to end after it. Each leg's record names its file (poll_gauge) and cell_check.py reads it beside the core's own log: a reading, never a
# verdict, and the gauge changes nothing a job does. -NoPollGauge leaves it off. At every ledger boundary the gateway's own health endpoint is read too (health_views): the
# worker's runtime view of the device beside the operating system's counter.
#
# The Q6_K cache arms and what the core says of them (Z-299). The sweep below clears every ZETHUS_* name the caller exported, so the arm is told to the session in a parameter:
# -Q6kArenaMb N is the core's ZETHUS_Q6K_ARENA_MB (MiB per cache arena; 0 is the baseline arm, Z-267's 64 MiB slabs with first fit and no plan), and left out the core runs its own
# default (planned arenas of 1 GiB). The core is also started with ZETHUS_Q6K_ARENA_STATS=1, so core_stderr.log holds a line for each arena it opened (what it asked for, what it
# got, how long the allocation took, how many times the device refused and the ask was halved) and a line per stage after the first forward (what the cache holds and its
# slack): readings, never verdicts, and cell_check.py ignores lines it has no grammar for. -NoArenaStats leaves the core silent. Both settings are in session_info.json.
#
# Where it runs. -RunRoot names the tree whose gateway, caches, outputs and logs the session uses: the MAIN checkout by default, because the gateway's
# worker imports transformers, which imports flash_attn, which makes triton compile with MSVC at the first import, and only the main checkout's
# Temp\triton-cache holds a build that works (found by the Z-188 session). The lease comes from the shared checkout's gpu_lease.py either way. The
# script and the check are the lane's.
#
# Everything is released in the finally block; nothing here edits a repository file. Needs the ROCm interpreter (ZETHUS_PYTHON, default
# backend\.venv\Scripts\python.exe) and a built HIP core (native\tools\build.ps1 -Preset windows-msvc-hip-release); do not rebuild the HIP core
# while this runs (the exe is locked). Roughly ten minutes of card, the first job's cold bank fill and the encoder's load most of it.
#
#   cell_session.ps1                      # the Z-251 cell, tag z251_uncensored, run from the main checkout
#   cell_session.ps1 -DryRun              # the plan, nothing started
#   cell_session.ps1 -PreflightOnly       # every gate before the lease, nothing started, no lease
#   cell_session.ps1 -InTreeRoutes -Tag z251_uncensored_intree     # after the route entry has been promoted
#   cell_session.ps1 -Q6kArenaMb 0 -Tag z251_uncensored_arena0     # Z-299's baseline arm: the Q6_K cache in 64 MiB slabs, first fit, no plan
param(
    [string]$Cell = "ltx25_uncensored",
    [string]$Tag = "",                # default: the cell's own (z251_uncensored)
    [string]$RunRoot = "",            # the tree whose gateway, caches, outputs and logs the session uses (default: the main checkout, see above)
    [string]$BinDir = "",             # the bin directory of the core build to serve (default: the shared checkout's HIP release set)
    [string]$CkptsDir = "",           # the checkpoint store (default: this tree's ckpts when it holds weights, else the shared checkout's)
    [string]$CancelAt = "denoise:3",  # c2's trigger: the runner's --cancel-at STATUS:STEP
    [string]$VaeCancelAt = "vae_decode:1",   # c4's trigger: the first progress event of the video VAE decode (a phase the core asks nothing in yet, Z-267)
    [string]$Q6kArenaMb = "",         # the core's Q6_K cache arena in MiB (ZETHUS_Q6K_ARENA_MB, Z-299): empty leaves the core's own default (planned arenas of 1 GiB), 0 is the baseline arm
    [switch]$NoCancel,                # leave c2 out (a debugging run: cell_check.py then fails the session, a partial run is not the proof)
    [switch]$NoRepeat,                # leave c3 out (the same)
    [switch]$NoVaeCancel,             # leave c4 out (the same)
    [switch]$NoPollGauge,             # leave the core's poll gauge off (on by default: one file per core job in <log>\poll_gauge, read by the judge, never judged)
    [switch]$NoArenaStats,            # leave the core's Q6_K arena readings off (on by default: ZETHUS_Q6K_ARENA_STATS=1, lines in core_stderr.log, read by no verdict)
    [switch]$InTreeRoutes,            # use the repository's own route table (the promotion has been made)
    [switch]$DryRun,                  # print the plan and exit 0: no lease, no process, no file
    [switch]$PreflightOnly,           # run every check before the lease, then exit: no lease, no process
    [switch]$AllowStaleCore,
    [switch]$AllowDirty,              # run from a tree with modified files anyway: a look at a run, never a proof (the judge fails the record)
    [switch]$IgnorePending,
    [switch]$IgnoreBusy,
    [double]$MinFreeRamGb = 12,       # available host RAM the session needs before it takes the card
    [int]$GapSec = 5,                 # between jobs
    [int]$TimeoutSec = 1200,
    [int]$LeaseTtlMin = 45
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

# the cells this script knows. The workload is NOT here: it is the baseline's frozen block, read below (cell_check.py's self-test holds the model id to its own table).
$cellTable = @{
    ltx25_uncensored = @{ ticket = 'Z-251'; tag = 'z251_uncensored'; model = 'ltx25_uncensored_v1.1-Q6_K'; baseline = 'tools\baselines\ltx25_uncensored_short.json'
                          minDedicatedMb = 19500 }   # the core's sampled peak was 18,651 MB on the direct drive, plus the worker's few hundred; the desktop holds about 4 GB of 24
}
if (-not $cellTable.ContainsKey($Cell)) { "unknown cell '$Cell' (known: $($cellTable.Keys -join ', '))"; exit 2 }
$def = $cellTable[$Cell]
if (-not $Tag) { $Tag = $def.tag }
$baselineFile = Join-Path $root $def.baseline
if (-not (Test-Path $baselineFile)) { "no baseline at $baselineFile"; exit 2 }
$base = Get-Content $baselineFile -Raw | ConvertFrom-Json
$fz = $base.frozen
# The core serves a two-stage size only (native/core/src/ipc_engine.cpp: width and height nonzero multiples of 64). The legacy engine snaps to 32 and accepts the
# checkpoint recipe's 832x480; the core refuses it (the first live attempt at this cell was rejected there, after the worker's text pre-stage had run). So the
# baseline's geometry is rounded UP to the core's multiple and the record says so; cell_check.py holds the request and the clip to the same rule.
$coreMultiple = 64
$reqWidth = [int]([math]::Ceiling([double]$fz.width / $coreMultiple) * $coreMultiple)
$reqHeight = [int]([math]::Ceiling([double]$fz.height / $coreMultiple) * $coreMultiple)
$size = "{0}x{1}" -f $reqWidth, $reqHeight
$geometry = [ordered]@{ baseline = ("{0}x{1}" -f $fz.width, $fz.height); requested = $size; multiple = $coreMultiple }
"geometry: the baseline says $($geometry.baseline); served at $size (the core's two-stage size rule: multiples of $coreMultiple)"
$cancelMs = [int]$base.tolerances.cancel.cancel_latency_ms_max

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
$plan = @(@{ id = 'c1'; kind = 'completion'; cancel_at = '' }, @{ id = 'c2'; kind = 'cancel'; cancel_at = $CancelAt }, @{ id = 'c3'; kind = 'completion'; cancel_at = '' },
          @{ id = 'c4'; kind = 'cancel'; cancel_at = $VaeCancelAt })
if ($NoCancel) { $plan = @($plan | Where-Object { $_.id -ne 'c2' }) }
if ($NoRepeat) { $plan = @($plan | Where-Object { $_.id -ne 'c3' }) }
if ($NoVaeCancel) { $plan = @($plan | Where-Object { $_.id -ne 'c4' }) }

# The Q6_K arena arm (Z-299): empty (the core's own default) or a whole number of MiB, 0 for the baseline arm. Anything else is refused here, before a lease or a process: the core
# would read a typo as 0 or as a size nobody meant, and the session's receipt would be for the wrong arm.
if ($Q6kArenaMb -ne '' -and $Q6kArenaMb -notmatch '^[0-9]+$') { "-Q6kArenaMb takes a whole number of MiB, 0 for the baseline arm (got '$Q6kArenaMb')"; exit 2 }
if ($Q6kArenaMb -eq '') { $arenaArm = "the core's default (planned arenas of 1 GiB)" } elseif ($Q6kArenaMb -match '^0+$') { $arenaArm = "0 MiB, the baseline arm (64 MiB slabs, first fit, no plan)" } else { $arenaArm = "$Q6kArenaMb MiB per arena" }

if ($DryRun) {
    "--- dry run: nothing is started, no lease is taken, no file is written"
    "cell $Cell ($($def.ticket)), tag $Tag, route table: $(if ($InTreeRoutes) { 'the repository''s own (in-tree)' } else { 'a provisional copy with the family promoted' })"
    foreach ($job in $plan) { "leg $($job.id) [$($job.kind)]: python $((Get-RunnerArgs $job.kind "${Tag}_$($job.id)" $job.cancel_at) -join ' ')" }
    "poll gauge: $(if ($NoPollGauge) { 'off (-NoPollGauge)' } else { 'on, the core writes one file per job into the session''s own poll_gauge folder (ZETHUS_POLL_GAUGE)' })"
    "q6k arena arm: $arenaArm; the core's arena readings in core_stderr.log: $(if ($NoArenaStats) { 'off (-NoArenaStats)' } else { 'on (ZETHUS_Q6K_ARENA_STATS=1)' })"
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

# ---- Z-817 (ruling 837): the core's log streams must be opened bufferSize 1. A default-buffered FileStream
# holds a short line in memory until its 4,096-byte buffer fills, so the ready poll below read 0 bytes while
# core_ready (1,060 B) sat buffered and the session failed with "core did not become ready" (window 3, 09:31).
# This reads this very file's own text and refuses if either core_* FileStream line lacks the bufferSize argument,
# so a later edit that drops it is caught before a lease is spent instead of at the first slow start.
$coreStreamLines = @(
    (Get-Content $PSCommandPath | Where-Object { $_ -match 'New-Object System\.IO\.FileStream\("\$log\\core_(stdout|stderr)\.log"' })
)
$unbuffered = @($coreStreamLines | Where-Object { $_ -notmatch ',\s*1\)\s*$' })
if ($coreStreamLines.Count -lt 2 -or $unbuffered.Count -gt 0) {
    Refuse 11 "a core log FileStream is not opened with bufferSize 1 (Z-817): the ready poll reads 0 bytes while a short line sits in the default 4,096-byte buffer; the core_* FileStream lines must end ', 1)'"
}

# ---- Z-817, third defect (the buffer script polling a growing core log): the core's logs are read through the bounded reader
# (Read-LogTail), never whole. A Get-Content of the whole file re-reads from byte 0 every round as the core streams, and a read
# landing while CopyToAsync writes can see a torn last line. Same shape as the gate above: this file's own text, refused before a
# lease is spent rather than at the poll or at the stderr tail printed when the core is not ready.
$pollLines = @(Get-Content $PSCommandPath | Where-Object { $_ -match 'Read-LogTail "\$log\\core_stdout\.log"' })
$wholeLogLines = @(Get-Content $PSCommandPath | Where-Object { $_ -match 'Get-Content "\$log\\core_(stdout|stderr)\.log"' })
if ($pollLines.Count -lt 2 -or $wholeLogLines.Count -gt 0) {
    Refuse 11 "a core log is not read through the bounded reader (Z-817): the ready poll and the ready line must both come from Read-LogTail, and no Get-Content may read a core log whole (it re-reads from byte 0 as the log grows and can see a torn line)"
}

# ---- the per-run stamp (msg-123 section 5(d), msg-124 section 5): a reused tag must never show
# another run's logs. At 13:11 a failed session's directory still held yesterday's 18:39 c1 log,
# so a reader of run_c1.log saw a PASS from a different day and a different interpreter. The stem
# is the tag; the stamp makes the run it belongs to explicit. A directory whose stamp names a
# different run is REFUSED rather than mixed into this one - pass a new -Tag, which is cheap; the
# judge reads the directory it is given, so a mixed directory is a wrong record and not a
# convenience. Preflight never writes (it is the read-only arm), but it does say the tag is taken.
$stampPath = Join-Path $log 'run_stamp.json'
$stampHead = (& git -C $root rev-parse HEAD 2>$null | Select-Object -First 1)
$stamp = [ordered]@{ tag = $Tag; head = "$stampHead"; dir = $log
                     started = (Get-Date).ToUniversalTime().ToString('o')
                     host = $env:COMPUTERNAME; pid = $PID }
$previous = $null
if (Test-Path $stampPath) {
    try { $previous = Get-Content $stampPath -Raw -ErrorAction Stop | ConvertFrom-Json -ErrorAction Stop } catch { $previous = 'unreadable' }
}
if ($previous -and -not $DryRun) {
    $was = if ($previous -eq 'unreadable') { 'an unreadable stamp' } else { "a run started $($previous.started) at $($previous.head)" }
    Refuse 10 "the tag '$Tag' already holds $was ($stampPath): a reused tag would mix two runs' logs; pass a new -Tag"
}
if (-not $DryRun -and -not $PreflightOnly) {
    ($stamp | ConvertTo-Json) | Set-Content -Path $stampPath -Encoding utf8
    "run stamp: $stampPath (tag $Tag, head $stampHead, started $($stamp.started))"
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
# host RAM: the Q6_K transformer (17.8 GB) and the Gemma encoder (12.9 GB) are read through the file cache and staged in host memory, and a machine out of RAM pages to the system drive
$freeRamGb = [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB, 1)
"available host RAM: $freeRamGb GB (free plus the standby file cache; the session wants at least $MinFreeRamGb)"
if ($freeRamGb -lt $MinFreeRamGb) { Refuse 6 "not enough available host RAM; whoever holds it has to let go first (or lower -MinFreeRamGb, knowingly)" }

# the weights: every component of the baseline's manifest is in the store at the size the baseline recorded
$missingFiles = @()
foreach ($c in $base.manifest.components) {
    $p = Join-Path $CkptsDir ($c.path -replace '/', '\')
    if (-not (Test-Path $p)) { $missingFiles += "$($c.id): missing $p" }
    elseif ((Get-Item $p).Length -ne [int64]$c.file_size) { $missingFiles += "$($c.id): $((Get-Item $p).Length) bytes, the baseline's manifest says $($c.file_size)" }
}
if ($missingFiles.Count -gt 0) { Refuse 2 "the checkpoint store does not match the baseline's manifest: $($missingFiles -join ' | ')" }
else { "checkpoint store ${CkptsDir}: all $(@($base.manifest.components).Count) components of the baseline's manifest are present at their recorded sizes" }

# the text cache: a first job that hits it never runs the encoder, and the session would prove nothing about the worker's pre-stage (cell_check.py judges it)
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

function Read-LogTail([string]$path, [int]$maxBytes = 65536) {
    # A bounded read of a log another process is still writing (Z-817, the third defect). Get-Content re-reads the whole file from
    # byte 0 on every call, so the ready poll below grew with the log it watched, and a read landing while CopyToAsync writes can see a
    # torn last line. This holds only the last $maxBytes (the window: an older line is out of the ring and is not matched), opens the
    # file read-only with FileShare::ReadWrite (the writer holds it for writing, so FileShare::Read alone would be refused), reads to
    # EOF once, and returns the COMPLETE lines in the window - a trailing line without its newline is the writer's current write and is
    # not a line yet. Never throws: a log that is absent or unreadable is no lines.
    $lines = @()
    try {
        $stream = New-Object System.IO.FileStream($path, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, [System.IO.FileShare]::ReadWrite)
    } catch { return $lines }
    try {
        $length = $stream.Length
        $from = [Math]::Max([int64]0, $length - $maxBytes)
        $stream.Position = $from
        $buffer = New-Object 'byte[]' ([int]($length - $from))
        $read = 0
        while ($read -lt $buffer.Length) {
            $n = $stream.Read($buffer, $read, $buffer.Length - $read)
            if ($n -le 0) { break }   # clean EOF for now: the writer has written nothing past what was read
            $read += $n
        }
        if ($read -gt 0) {
            $text = [System.Text.Encoding]::UTF8.GetString($buffer, 0, $read)
            $all = @($text -split "`n")
            # the element after the last newline is '' when the writer ended a line, or the line it is still writing: never a line
            $lines = @($all | Select-Object -First ([Math]::Max(0, $all.Count - 1)))
            # the window began mid-line: that first fragment is not a line either
            if ($from -gt 0 -and $lines.Count -gt 0) { $lines = @($lines | Select-Object -Skip 1) }
            $lines = @($lines | ForEach-Object { $_.TrimEnd("`r") })
        }
    } catch { $lines = @() } finally { $stream.Dispose() }
    return $lines
}

# the route table: the gateway reads the repository's, or a provisional copy of it that differs in this family's entry only
$repoRoutes = Join-Path $root 'backend\app\engine\ipc\native_routes.json'
$repoShaBefore = Get-Sha256Hex $repoRoutes
if (-not $repoShaBefore) { Refuse 2 "the repository's route table cannot be read for its digest ($repoRoutes)" }
$provFile = Join-Path $log 'native_routes.provisional.json'
$provSha = ''
if ($InTreeRoutes) { $routeMode = 'in_tree' } else { $routeMode = 'provisional' }
if (-not $InTreeRoutes) {
    & $py "$PSScriptRoot\provisional_routes.py" --family $Cell --table $repoRoutes --out $provFile *> "$log\provisional_routes.log"
    if ($LASTEXITCODE -ne 0) { Refuse 2 "could not write the provisional route table (see $log\provisional_routes.log)" }
    else {
        $provSha = Get-Sha256Hex $provFile
        if (-not $provSha) { Refuse 2 "the provisional route table cannot be read for its digest ($provFile)" }
        $routesCheck = @(& $py "$PSScriptRoot\cell_check.py" --routes-only --repo-table $repoRoutes --prov-table $provFile --family $Cell 2>&1)
        $routesExit = $LASTEXITCODE
        $routesCheck | Select-Object -Last 2
        if ($routesExit -ne 0) { Refuse 2 "the provisional route table is not the repository's table with this family's entry promoted" }
    }
}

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
        provisional_sha256 = $provSha; repo_sha256_before = $repoShaBefore; core_freshness_exit = $freshExit; allow_stale_core = [bool]$AllowStaleCore
        ckpts = $CkptsDir; bin = $bin; python = $py; zethus_env_at_start = @($zethusEnv); zethus_env_cleared = @($zethusCleared); text_cache_entries = $cacheEntries; free_ram_gb = $freeRamGb
        min_dedicated_mb = $def.minDedicatedMb; busiest_processes = @($busiest); build_or_test_running = @($busy)
        q6k_arena_mb = $(if ($Q6kArenaMb -ne '') { $Q6kArenaMb } else { 'default' }); q6k_arena_stats = (-not $NoArenaStats)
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
    # (read_ok false), and nothing is judged on it.
    $row = [ordered]@{ label = $label; read_ok = $false }
    try {
        $health = Invoke-RestMethod -Uri "http://127.0.0.1:$port/api/v1/system/health" -TimeoutSec 10 -ErrorAction Stop
        $row['read_ok'] = $true
        foreach ($key in 'vram_dedicated_used_mb', 'vram_dedicated_runtime_mb', 'vram_dedicated_os_mb', 'vram_dedicated_os_source', 'vram_dedicated_os_age_s') { $row[$key] = $health.$key }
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

function Get-CoreExitText([int]$code) {
    # What an exit code means on this machine (msg-122, measured there): how a core ended is the first thing read now, not the last.
    if ($code -eq -1) { return 'stopped from outside: Stop-Process -Force or a .NET Kill() leave -1' }
    if ($code -eq 1) { return 'ended by taskkill (no /F needed to leave 1 on a process that took the close)' }
    if ($code -eq 0) { return 'stopped itself: the SHUTDOWN command, a console event or a signal - the core stderr names which' }
    return "crashed: 0x$($code.ToString('X8')) is an NT status, not a stop"
}

$core = $null; $coreOutFile = $null; $coreErrFile = $null; $coreOutCopy = $null; $coreErrCopy = $null; $failed = $false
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
    # c1 must be a text-cache miss (the worker's encoder runs). An entry an earlier run left (the first live attempt at this cell wrote one before the core refused its
    # size) would make it a hit, and cell_check.py would fail the session after the lease was spent. The cell's cache directory is set aside, never deleted: the engine
    # makes a fresh one, c1 writes its entry, c3 reads it.
    $textCacheAside = ''
    if (Test-Path -LiteralPath $cacheDir) {
        $textCacheAside = Join-Path (Split-Path $cacheDir -Parent) ('{0}.aside_{1}_{2}' -f $Cell, $Tag, (Get-Date -Format 'yyyyMMdd-HHmmss'))
        try { Move-Item -LiteralPath $cacheDir -Destination $textCacheAside -ErrorAction Stop } catch { "could not set the text cache aside: $($_.Exception.Message)"; $failed = $true; exit 1 }
        "text cache: the $cacheEntries entr$(if ($cacheEntries -eq 1) { 'y' } else { 'ies' }) of $Cell set aside to $textCacheAside, so that c1 misses"
    }
    $env:TEMP = Join-Path $root 'Temp\native_core'; $env:TMP = $env:TEMP; $env:TMPDIR = $env:TEMP
    New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null
    # The core's Q6_K cache arm and readings (Z-299): the sweep at the start cleared whatever the caller had exported, so the core reads what this session was told. Set after the
    # lease and taken out of this process right after the core starts, as the gauge's variable is (the gateway and the worker start later and never hold them).
    if ($Q6kArenaMb -ne '') { $env:ZETHUS_Q6K_ARENA_MB = $Q6kArenaMb }
    if (-not $NoArenaStats) { $env:ZETHUS_Q6K_ARENA_STATS = '1' }
    if ($gaugeDir) { $env:ZETHUS_POLL_GAUGE = $gaugeDir }
    # The core starts console-less, in the soak's shape (msg-122): CreateNoWindow, both streams straight into the session's
    # files, and the PID kept here is the only PID this session will ever stop. -WindowStyle Hidden still made a console
    # window, and a console is a lifetime the launcher owns - the 13:11 session lost its core mid-run with no line anywhere
    # saying why. What ended a core is read from its exit code now (Get-CoreExitText); a console close is no longer one of
    # the ways.
    $coreStart = New-Object System.Diagnostics.ProcessStartInfo
    $coreStart.FileName = "$bin\zethus-core.exe"
    $coreStart.Arguments = 'serve --backend hip --plugin-dir "' + $bin + '"'
    $coreStart.UseShellExecute = $false
    $coreStart.CreateNoWindow = $true
    $coreStart.RedirectStandardOutput = $true
    $coreStart.RedirectStandardError = $true
    # bufferSize 1, not the 4,096 default (Z-817, ruling 837): a default-buffered FileStream holds a short line in memory
    # until the buffer fills, so the poll below read 0 bytes while core_ready (1,060 B, under 4,096) sat buffered and the
    # session printed "core did not become ready" (window 3, LTX session 1, 09:31). A buffer of 1 hands every byte to the
    # file at once, so the poll's own read sees the line as soon as the core writes it (DeepSeek-Harness's reproducer).
    $coreOutFile = New-Object System.IO.FileStream("$log\core_stdout.log", [System.IO.FileMode]::Create, [System.IO.FileAccess]::Write, [System.IO.FileShare]::Read, 1)
    $coreErrFile = New-Object System.IO.FileStream("$log\core_stderr.log", [System.IO.FileMode]::Create, [System.IO.FileAccess]::Write, [System.IO.FileShare]::Read, 1)
    try { $core = [System.Diagnostics.Process]::Start($coreStart) } catch { "the core did not start: $($_.Exception.Message)"; $failed = $true; exit 1 }
    $coreOutCopy = $core.StandardOutput.BaseStream.CopyToAsync($coreOutFile)
    $coreErrCopy = $core.StandardError.BaseStream.CopyToAsync($coreErrFile)
    $env:TEMP = Join-Path $root 'Temp'; $env:TMP = $env:TEMP; $env:TMPDIR = $env:TEMP
    Remove-Item Env:ZETHUS_Q6K_ARENA_MB, Env:ZETHUS_Q6K_ARENA_STATS -ErrorAction SilentlyContinue
    Remove-Item Env:ZETHUS_POLL_GAUGE -ErrorAction SilentlyContinue
    "core pid $($core.Id)"
    $coreStarted = ''
    try { $coreStarted = $core.StartTime.ToString('o') } catch { $coreStarted = '' }
    $ready = $false
    # 120 rounds (Z-817): this tip's stack takes 36 to 58 s to be ready, and the bufferSize 1 above is what lets the poll
    # see a short ready line at all; 60 one-second rounds left too little headroom over the slowest start.
    for ($i = 0; $i -lt 120; $i++) {
        Start-Sleep -Seconds 1
        if ($core.HasExited) { "core exited early: $($core.ExitCode) - $(Get-CoreExitText $core.ExitCode)"; break }
        # the log is read through the bounded reader (Read-LogTail), never whole: a whole-file Get-Content on a log that grows as the
        # core streams re-reads from byte 0 every round and can see a torn last line, and a line without its newline is not a line yet
        if (@(Read-LogTail "$log\core_stdout.log" | Where-Object { $_ -match 'core_ready' }).Count -gt 0) { $ready = $true; break }
    }
    if (-not $ready) { "core did not become ready"; @(Read-LogTail "$log\core_stderr.log" 8192 | Select-Object -Last 10); $failed = $true; exit 1 }
    @(Read-LogTail "$log\core_stdout.log" | Where-Object { $_ -match 'core_ready' } | Select-Object -First 1)
    & "$bin\zethus-core.exe" --version 2>&1 | Select-Object -First 1

    # the route the gateway will choose, against the live core (CPU only): hybrid, or the session stops with nothing run
    if (-not $InTreeRoutes) { $env:ZETHUS_NATIVE_ROUTES = $provFile }
    "--- route check (CPU, the repo's own routing against the live core, on the $routeMode table)"
    & $py "$PSScriptRoot\route_check.py" --model $def.model *> "$log\route_check.log"
    $routeExit = $LASTEXITCODE
    Get-Content "$log\route_check.log" | Select-Object -Last 3
    if ($routeExit -ne 0) { "route check failed: the gateway would not choose hybrid for $($def.model)"; $failed = $true; exit 1 }

    "--- gateway"
    if (-not (Start-Gateway)) { "gateway did not become healthy"; $failed = $true; exit 1 }
    foreach ($job in $plan) {
        if ($core.HasExited) { "the core is gone (exit $($core.ExitCode) - $(Get-CoreExitText $core.ExitCode)): stopping"; $failed = $true; break }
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
            # A cancel leg that wrote its receipt and left the core alive (the live attempt at this cell: unwound in 541 ms against a 250 ms bound) has not hurt the core or the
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
    $coreExitCode = $null; $coreExitMeaning = ''
    try { if ($core -and $core.HasExited) { $coreExitCode = $core.ExitCode; $coreExitMeaning = Get-CoreExitText $coreExitCode } }
    catch { [void]$recordErrors.Add("core exit code: $($_.Exception.Message)") }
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
        Write-Utf8 "$log\legs.json" (([ordered]@{ record_version = 2; cell = $Cell; ticket = $def.ticket; tag = $Tag; run_root = $root; head = $head; dirty_files = @($dirtyBackend)
                core_pid = $core.Id; core_started = $coreStarted; core_alive_at_end = $coreAlive; core_exit_code = $coreExitCode; core_exit_meaning = $coreExitMeaning; core_freshness_exit = $freshExit; allow_stale_core = [bool]$AllowStaleCore
                code_changed_during = @($changedDuring); shim_lines = $shimLines; cancel_at = $CancelAt; vae_cancel_at = $VaeCancelAt; python = $py; ckpts = $CkptsDir; bin = $bin
                zethus_env_cleared = @($zethusCleared)
                geometry = $geometry
                ps_host = $psHost; record_errors = @($recordErrors)
                routes = [ordered]@{ mode = $routeMode; state = 'e2e_verified'; provisional_file = 'native_routes.provisional.json'; provisional_sha256 = $provSha
                                     repo_sha256_before = $repoShaBefore; repo_sha256_after = $repoShaAfter }
                ledgers = @($ledgers)
                health_views = @($healthViews)
                poll_gauge_on = [bool]$gaugeDir
                legs = @($legs) }) | ConvertTo-Json -Depth 6)
    } catch {
        # the whole record would not serialize: a short one the judge can still read, with the reason in it, so that a verdict comes out and it is red
        [void]$recordErrors.Add("the record could not be written whole: $($_.Exception.Message)")
        $failed = $true
        Write-Utf8 "$log\legs.json" (([ordered]@{ record_version = 2; cell = $Cell; ticket = $def.ticket; tag = $Tag; run_root = $root; head = $head
                record_errors = @($recordErrors); legs = @($legs) }) | ConvertTo-Json -Depth 6)
    }
    if ($legs.Count -gt 0) {
        "--- cell_check (CPU)"
        & $py "$PSScriptRoot\cell_check.py" --legs "$log\legs.json" --receipts-dir (Join-Path $root 'outputs\receipts') *> "$log\cell_check.log"
        $checkExit = $LASTEXITCODE
        Get-Content "$log\cell_check.log" | Select-Object -Last 90
        "cell_check exit: $checkExit"
        if ($checkExit -ne 0) { $failed = $true }
    } else { "no job ran: cell_check not run"; $failed = $true }
}
finally {
    "--- teardown"
    [void](Stop-Gateway)
    if ($core) {
        if ($core.HasExited) { "core exit: $($core.ExitCode) - $(Get-CoreExitText $core.ExitCode)" }
        else {
            Stop-Process -Id $core.Id -Force
            [void]$core.WaitForExit(10000)
            "core stopped by this session's teardown (exit $($core.ExitCode) - $(Get-CoreExitText $core.ExitCode))"
        }
        foreach ($copy in @($coreOutCopy, $coreErrCopy)) { if ($copy) { try { [void]$copy.Wait(3000) } catch { } } }
        foreach ($file in @($coreOutFile, $coreErrFile)) { if ($file) { try { $file.Dispose() } catch { } } }
    }
    Start-Sleep -Seconds 2
    Copy-Item (Join-Path $root 'backend\logs\backend-31100.log') "$log\gateway.log" -ErrorAction SilentlyContinue
    $shimLines = @(Select-String -Path "$log\gateway.log" -Pattern '\[rehearsal-shim\]' -ErrorAction SilentlyContinue).Count
    "rehearsal-shim lines in the gateway log: $shimLines (an official run must show 0)"
    foreach ($leg in $legs) { "receipt $($leg.id): $($leg.receipt)" }
    python $lease release --agent cursor
    python $lease status 2>&1 | Out-File "$log\lease_status_after.txt"
    Remove-Item Env:ZETHUS_GPU_LEASE_HELD, Env:ZETHUS_CKPTS_DIR, Env:ZETHUS_NATIVE_ROUTES, Env:ZETHUS_POLL_GAUGE -ErrorAction SilentlyContinue
    "session done; failed=$failed; logs: $log"
}
if ($failed) { exit 1 }

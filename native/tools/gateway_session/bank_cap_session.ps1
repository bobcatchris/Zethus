# One leased Z-280 session: the resident-bank cap A/B, on a bank-using family, at the Z-251 cell's geometry (Argon msg-124 R6, msg-126 section 3).
#
# lease -> HIP core -> route check -> gateway at the product DEFAULT budget -> jobs -> stop it -> gateway at the RAISED budget -> jobs ->
# bank_cap_check.py -> teardown.
#
# Z-280 raised the resident-bank cap from 10,500 MB to 15,273 MB (the owner's figure, msg-109: the 18,828 MB planning ceiling less the 2,531 MB a non-bank job
# peaks at, less a 1,024 MB safety). The raise landed before an A/B read it, no bank-using family had been judged at that geometry, and the default went back to
# 10,500 (f9ec188). 15,273 returns through this session's gate: the headroom the operating system leaves the core stays at +1,024 MB or more, the judged
# spill stays 0.0, and the session names its desktop. The family has to be one the bank applies to (the Z-251 cell, ltx25_uncensored Q6_K, banks nothing: the bank
# cannot keep Q6_K layers), so the model is the distilled int8 checkpoint the Z-188 session used, and the workload is the Z-251 cell's own frozen geometry, read
# from its baseline (tools\baselines\ltx25_uncensored_short.json) and served at the core's multiple of 64 (832x480 is refused by the core; 832x512 is served).
#
#   default  (unset)                                the product default (config.NATIVE_RESIDENT_BUDGET_MB, read here, not assumed)
#   raised   ZETHUS_NATIVE_RESIDENT_BUDGET_MB=15273 the owner's figure (-RaisedMb)
#
# -BaselineMb pins the lower arm (Argon msg-141 section 2). 0, the default, leaves it unset and the arm runs at the tree's product default, which is the whole of the A/B
# while main's default is 10,500. With the raise on main that default IS the raised figure, the arms would not differ and the session refuses; -BaselineMb 10500 sends
# ZETHUS_NATIVE_RESIDENT_BUDGET_MB=10500 to the lower arm instead, so the A/B still compares two budgets. The arm keeps the name "default" in the legs and the receipt
# (bank_cap_check.py reads it by that name) and its figure is what the check gets as --default-mb.
#
# -Baseline names the workload. The default is the Z-251 cell's. tools\baselines\ltx25_video_geometry.json is the Studio's 16:9 size (832x512 served) at the 20 s chip, 481
# frames (Argon msg-143 (e)1: the hardest point a job can still finish at, where the cap is the live variable; read its header for the arithmetic and its sources): a clip
# that long needs a longer job timeout, a longer lease and fewer jobs than the cell's A/B,
# so a baseline may carry a `session` block (timeout_s, lease_ttl_min, warmups, measured) that fills a parameter the caller did not pass. The session also refuses a
# geometry the decoder would refuse after a whole denoise (see the decoder check below).
#
# The gateway reads the budget when it starts, so each arm has its own gateway; the core is started once and serves both, and the core applies a budget to the next
# job only (settings are consumed at job start), so nothing carries over from one job to the next. Every job has a ledger of who holds the card (gpu_ledger.py) before
# and after it: the budget Windows grants the core is what is left of the adapter after the other tenants, and the A/B's headroom means nothing without them named.
# The core's stderr is kept (core_stderr.log): its per-job device-memory line is the system's reading of the core at every phase boundary and denoise step, which is
# where the headroom is read. bank_cap_check.py then holds the receipts, that log and the ledgers to the row's gate (read its header).
#
# Everything is released in the finally block; nothing here edits a repository file. Needs the ROCm interpreter (ZETHUS_PYTHON, default
# backend\.venv\Scripts\python.exe) and a built HIP core (native\tools\build.ps1 -Preset windows-msvc-hip-release); do not rebuild the HIP core while
# this runs (the exe is locked). The core must be the one main describes (core_freshness.py runs first, as in bank_session.ps1, and -AllowStaleCore overrides it
# knowingly). A filed daemon job in Temp\gpu_jobs\pending stops the session before the lease (-IgnorePending overrides it); so does a Studio gateway on 31100 and
# a build or a test running (-IgnoreBusy). The lease bar is the one the other Z-1xx sessions use: another process holding 8,000 MB of dedicated or 3,200 MB of shared
# GPU memory refuses it (the desktop's compositor and a browser sit under that). A desktop that holds more than usual does not refuse the session; it shows in the ledgers,
# and the headroom pin then fails for a reason the report names. Roughly 25 minutes of card, most of it the first job's cold load in each arm.
#
# Where it runs. -RunRoot names the tree whose gateway, caches, outputs and logs the session uses (default: the tree this script is in). Use the MAIN checkout, as the
# Z-094, Z-188 and Z-205 sessions did: only the main checkout's Temp\triton-cache holds a flash_attn import that works on this machine. The lease comes from the shared
# checkout's gpu_lease.py either way, and the check runs from the tree this script is in.
#
# -DryRun prints the plan (the arms, the budgets, the workload, the runner's command lines) and exits 0 without a lease, a process or a file.
#
#   bank_cap_session.ps1 -DryRun
#   bank_cap_session.ps1 -RunRoot <this tree>
param(
    [string]$Tag = "",                # default: z280_cap_ab_<date>_<time>; a reused tag is refused (one directory, one run)
    [string]$RunRoot = "",            # the tree whose gateway, caches, outputs and logs the session uses (see above; default: this script's own tree)
    [int]$RaisedMb = 15273,           # the raised cap under test (the owner's figure, msg-109)
    [int]$CapMb = 20876,              # the card's cap the geometry rule plans against (config.vram_cap_for(24560); adapter_check.DEFAULT_CAP_MB)
    [int]$BaselineMb = 0,             # the lower arm's budget: 0 leaves it unset (the tree's product default); a figure (10500) pins it, for a tree whose default has moved up to the raised one
    [string]$Baseline = "tools\baselines\ltx25_uncensored_short.json",   # the cell whose frozen workload the A/B runs at: read, never typed
    [string]$Model = "ltx-2.5-22b-distilled_diffusion_model_int8_convrot",   # a family the bank applies to (the int8 family: Q6_K layers cannot be banked)
    [int]$Warmups = 1,                # jobs at the start of each arm that are not measured: the cold file cache, the text pre-stage
    [int]$Measured = 2,               # the shape of Z-277's A/B: two measured jobs an arm
    [int]$GapSec = 6,                 # between jobs
    [string]$BinDir = "",             # the bin directory of the core build to serve (default: the shared checkout's HIP release set)
    [string]$CkptsDir = "",           # the checkpoint store (default: this tree's ckpts when it holds weights, else the shared checkout's)
    [switch]$AllowStaleCore,
    [switch]$IgnorePending,
    [switch]$IgnoreBusy,
    [switch]$DryRun,                  # print the plan and exit 0: no lease, no process, no file
    [double]$MinFreeRamGb = 30,       # free host RAM the session needs before it takes the card
    [int]$TimeoutSec = 900,
    [int]$LeaseTtlMin = 45
)
$ErrorActionPreference = 'Continue'   # every step that matters is checked through its exit code
if ($RunRoot) { $root = (Resolve-Path $RunRoot).Path } else { $root = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path }
if (-not (Test-Path (Join-Path $root 'tools\ops\start_backend.ps1')) -or -not (Test-Path (Join-Path $root 'tools\ops\run_generation_test.py'))) {
    "no gateway launcher or generation runner under $root (-RunRoot)"; exit 2
}
if (-not $Tag) { $Tag = "z280_cap_ab_$(Get-Date -Format 'yyyyMMdd_HHmm')" }

# the workload: the cell's own frozen block. The core serves a two-stage size only (width and height nonzero multiples of 64), so the baseline's geometry is rounded UP to
# that multiple, as cell_session.ps1 does, and the record says so; bank_cap_check.py holds every request to the same numbers.
$baselineFile = Join-Path $root $Baseline
if (-not (Test-Path $baselineFile)) { "no baseline at $baselineFile"; exit 2 }
$base = Get-Content $baselineFile -Raw | ConvertFrom-Json
$fz = $base.frozen
$coreMultiple = 64
$reqWidth = [int]([math]::Ceiling([double]$fz.width / $coreMultiple) * $coreMultiple)
$reqHeight = [int]([math]::Ceiling([double]$fz.height / $coreMultiple) * $coreMultiple)
$size = "{0}x{1}" -f $reqWidth, $reqHeight
$frames = [int]$fz.frames
$steps = [int]$fz.steps
$seed = [int]$fz.seed
$prompt = [string]$fz.prompt
if (-not $prompt -or $frames -le 0 -or $steps -le 0) { "the baseline's frozen block ($baselineFile) does not carry a prompt, frames and steps"; exit 2 }
"workload: the baseline says $($fz.width)x$($fz.height), served at $size (multiples of $coreMultiple); $frames frames, $steps steps, seed $seed; model $Model"

# The baseline's own session sizes (its `session` block), for a parameter the caller did not pass: a long clip's job outlasts the cell's 900 s timeout and 45 minute lease, and
# a lease that lapses mid-session hands the card to another agent. A value on the command line wins.
$sessionHint = $base.session
if ($sessionHint) {
    if (-not $PSBoundParameters.ContainsKey('TimeoutSec') -and $sessionHint.timeout_s) { $TimeoutSec = [int]$sessionHint.timeout_s }
    if (-not $PSBoundParameters.ContainsKey('LeaseTtlMin') -and $sessionHint.lease_ttl_min) { $LeaseTtlMin = [int]$sessionHint.lease_ttl_min }
    if (-not $PSBoundParameters.ContainsKey('Warmups') -and $null -ne $sessionHint.warmups) { $Warmups = [int]$sessionHint.warmups }
    if (-not $PSBoundParameters.ContainsKey('Measured') -and $sessionHint.measured) { $Measured = [int]$sessionHint.measured }
    "session sizes from the baseline: timeout $TimeoutSec s, lease $LeaseTtlMin min, $Warmups warm-up and $Measured measured jobs an arm (a value passed on the command line wins)"
}

# The decoder's own limit. The pipeline calls VideoDecoder::decode(), which refuses a latent whose largest tensor the device's operations cannot index (kVaeMaxElements = 2^31 - 1,
# ltx25_vae_kit.hpp) and never tiles by itself (ltx25_video_vae.hpp: decode_tiled() exists, the pipeline does not call it). For the 22B decoder (ltx25_video_decoder_plan) that tensor is
# 8 x output frames x height x width once the last two stages run (output frames = 8 x latent frames - 7, latent frames = (frames - 1) / 8 + 1). A job past the limit runs its whole
# denoise and ends at vae_decode with LimitExceeded: an A/B on it measures nothing and costs the card an hour, so it is refused here, before the lease. This mirrors the plan, not the
# core: when the pipeline tiles its decode, or the decoder's blocks change, this check is the line to change.
$vaeMaxElements = [int64]2147483647
$latentFrames = [int64][math]::Floor(($frames - 1) / 8) + 1
$outFrames = 8 * $latentFrames - 7
$decodePeak = [int64]8 * $outFrames * [int64]$reqWidth * [int64]$reqHeight
"decoder check: 8 x $outFrames frames x $size = $decodePeak elements at the decoder's largest tensor (it refuses above $vaeMaxElements)"
if ($decodePeak -gt $vaeMaxElements) {
    "the decoder would refuse this geometry after the whole denoise (LimitExceeded, 'decode it in tiles'): $decodePeak elements is above $vaeMaxElements; name a smaller baseline"
    exit 2
}

function Get-RunnerArgs([string]$jobTag) {
    # the one place a job's command line is made: the live jobs and the dry run both read it
    return @('tools/ops/run_generation_test.py', '--model', $Model, '--prompt', $prompt, '--resolution', $size, '--frames', "$frames", '--steps', "$steps",
             '--seed', "$seed", '--timeout', "$TimeoutSec", '--expect-engine', 'hybrid', '--tag', $jobTag)
}
if ($BaselineMb -lt 0) { "-BaselineMb is 0 (the lower arm runs at the tree's product default) or a budget in MB, not $BaselineMb"; exit 2 }
if ($BaselineMb -gt 0 -and $RaisedMb -le $BaselineMb) { "the raised budget ($RaisedMb MB) is not above the pinned baseline ($BaselineMb MB): the arms would not differ"; exit 2 }
$arms = @(
    @{ name = 'default'; budget = $(if ($BaselineMb -gt 0) { "$BaselineMb" } else { $null }) },   # unset: the gateway sends the product default; pinned (-BaselineMb): that figure
    @{ name = 'raised';  budget = "$RaisedMb" }                                                   # the cap under test
)

if ($DryRun) {
    "--- dry run: nothing is started, no lease is taken, no file is written"
    "tag $Tag, run root $root"
    if ($BaselineMb -gt 0) { "arm default: ZETHUS_NATIVE_RESIDENT_BUDGET_MB=$BaselineMb (the lower arm, pinned by -BaselineMb)" }
    else { "arm default: ZETHUS_NATIVE_RESIDENT_BUDGET_MB unset (the product default, config.NATIVE_RESIDENT_BUDGET_MB, read at the start of a live run)" }
    "arm raised:  ZETHUS_NATIVE_RESIDENT_BUDGET_MB=$RaisedMb"
    foreach ($arm in $arms) {
        for ($i = 0; $i -lt ($Warmups + $Measured); $i++) {
            $kind = if ($i -lt $Warmups) { 'warm-up' } else { 'measured' }
            "$($arm.name) job $i ($kind): python $((Get-RunnerArgs "${Tag}_$($arm.name)_$i") -join ' ')"
        }
    }
    "a ledger of who holds the card before and after every job; the core's stderr kept; then bank_cap_check.py --default-mb <the lower arm's figure> --raised-mb $RaisedMb --warmups $Warmups"
    "the lease is taken with the other sessions' bar (another process holding 8000 MB of dedicated or 3200 MB of shared refuses it) for $LeaseTtlMin minutes; a job's timeout is $TimeoutSec s"
    exit 0
}

# The production defaults. A stale export of any of these would make the A/B a different experiment: ZETHUS_FORCE_ROUTE is a diagnostic override that routes around the
# policy under test, the text cache and the bank budget are read by the gateway when it starts (a stale budget would make both arms the same one), and ZETHUS_CORE_PIPE_BASE
# (a probe's private pipe name, left in an agent's shell) would put this session's core and gateway on a pipe the product never uses. The names present at the start are
# recorded; everything but the interpreter's name is cleared in THIS process (the caller's shell is not touched), and the session sets what it needs.
function Clear-ZethusEnv {
    $present = @(Get-ChildItem Env: | Where-Object { $_.Name -like 'ZETHUS_*' } | ForEach-Object { $_.Name })
    Remove-Item Env:ZETHUS_FORCE_ROUTE, Env:ZETHUS_NATIVE_ROUTES, Env:ZETHUS_TEXT_CACHE, Env:ZETHUS_NATIVE_RESIDENT_BUDGET_MB, Env:ZETHUS_KEEP_H3_STAGING -ErrorAction SilentlyContinue
    $cleared = @($present | Where-Object { $_ -ne 'ZETHUS_PYTHON' })
    foreach ($name in $cleared) { Remove-Item "Env:$name" -ErrorAction SilentlyContinue }
    return [ordered]@{ present = $present; cleared = $cleared }
}
$envSweep = Clear-ZethusEnv
$zethusCleared = @($envSweep.cleared)
if ($zethusCleared.Count -gt 0) { "ZETHUS_* variables present at the start and cleared for this session (the product defaults): $($zethusCleared -join ', ')" }

Set-Location $root
$env:TEMP = Join-Path $root 'Temp'; $env:TMP = $env:TEMP; $env:TMPDIR = $env:TEMP     # scratch never goes to the system drive (AGENTS.md rule 2)
$log = Join-Path $root "Temp\gateway_session\$Tag"
if (Test-Path (Join-Path $log 'run_stamp.json')) { "the tag '$Tag' already holds a run ($log\run_stamp.json): a reused tag would mix two runs' logs; pass a new -Tag"; exit 10 }
New-Item -ItemType Directory -Force -Path $log | Out-Null

# The shared checkout: the one place the card's lease lives (tools\ops\gpu_lease.py keeps Temp\gpu.lock under ITS OWN tree) and the one HIP set the swarm's device
# work runs on. Run from the main checkout it is $root.
$mainRoot = $root
$gitCommon = (git -C $root rev-parse --git-common-dir 2>$null)
if ($gitCommon) {
    if (-not [IO.Path]::IsPathRooted($gitCommon)) { $gitCommon = Join-Path $root $gitCommon }
    $mainRoot = Split-Path (Resolve-Path $gitCommon).Path -Parent
}
if ($env:ZETHUS_PYTHON) { $py = $env:ZETHUS_PYTHON } else { $py = Join-Path $mainRoot 'backend\.venv\Scripts\python.exe' }
if (-not (Test-Path $py)) { "no ROCm interpreter at $py (set ZETHUS_PYTHON)"; exit 2 }
# Z-264: the session names the interpreter it ran under, so a receipt names it without anyone reading a process list (msg-157 section 5).
[pscustomobject]@{ script = $MyInvocation.MyCommand.Name; tag = "$Tag"; python = $py; started = (Get-Date).ToString('o') } | ConvertTo-Json | Set-Content -Encoding UTF8 (Join-Path $log 'session_info.json')
$lease = Join-Path $mainRoot 'tools\ops\gpu_lease.py'
if (-not (Test-Path $lease)) { "no gpu_lease.py in the shared checkout ($mainRoot)"; exit 2 }
if ($BinDir) { $bin = (Resolve-Path $BinDir).Path } else { $bin = Join-Path $mainRoot 'Temp\build\windows-msvc-hip-release\bin' }
if (-not (Test-Path (Join-Path $bin 'zethus-core.exe'))) { "no zethus-core.exe in $bin"; exit 2 }
if (-not (Test-Path (Join-Path $bin 'zethus_backend_hip.dll'))) { "no zethus_backend_hip.dll in $bin"; exit 2 }
if (-not $CkptsDir) {
    if (Test-Path (Join-Path $root 'ckpts\ltx_video')) { $CkptsDir = Join-Path $root 'ckpts' } else { $CkptsDir = Join-Path $mainRoot 'ckpts' }
}
$modelFile = Join-Path $CkptsDir "ltx_video\ltx_2_5\$Model.safetensors"
if (-not (Test-Path $modelFile)) { "the model is not in the checkpoint store ($modelFile); pass -CkptsDir or -Model"; exit 2 }

# The budget the product sends by default, read from the repository's own config (the gateway's PYTHONPATH is the run root's backend).
$env:PYTHONPATH = Join-Path $root 'backend'
# Since Z-330 the unset default is the geometry rule's figure for the job (frames and size), not the flat NATIVE_RESIDENT_BUDGET_MB: it is read through the rule at this session's own geometry.
$defaultBudget = [int](& python -c "from app import config; print(config.native_resident_budget_mb('ltx25_distilled', frames=$frames, resolution='$size', cap_mb=$CapMb))" 2>$null)
Remove-Item Env:PYTHONPATH -ErrorAction SilentlyContinue
# The lower arm's figure: the product default, or the one -BaselineMb pins. Everything below that says "default budget" (the legs, the session record, the check's --default-mb) means this.
if ($BaselineMb -gt 0) {
    $lowerBudget = $BaselineMb
    "production default budget: $defaultBudget MB (read for the record; -BaselineMb pins the lower arm at $BaselineMb MB); raised: $RaisedMb MB"
} else {
    if ($defaultBudget -le 0) { "the production default budget read from backend\app\config.py is ${defaultBudget} (a bank of 0 MB is no bank): nothing to compare (-BaselineMb names a lower arm)"; exit 2 }
    if ($RaisedMb -le $defaultBudget) { "the raised budget ($RaisedMb MB) is not above the production default ($defaultBudget MB): the arms would not differ (-BaselineMb pins the lower arm at a figure below it)"; exit 2 }
    $lowerBudget = $defaultBudget
    "production default budget: $defaultBudget MB; raised: $RaisedMb MB"
}

$pending = @(Get-ChildItem (Join-Path $mainRoot 'Temp\gpu_jobs\pending') -File -ErrorAction SilentlyContinue)
if ($pending.Count -gt 0 -and -not $IgnorePending) { "$($pending.Count) job(s) are filed for the card (first: $($pending[0].Name)); the queue decides who has it (or pass -IgnorePending, knowingly)"; exit 7 }
if (Get-Process zethus-core -ErrorAction SilentlyContinue) { "a zethus-core is already running; refusing to start a second one"; exit 4 }
. "$PSScriptRoot\gateway_guard.ps1"      # Test-NoZethusPython, Start-OwnGateway, Stop-OwnGateway: a session stops only a gateway it started (Z-195, Z-266)
if (Get-NetTCPConnection -LocalPort 31100 -State Listen -ErrorAction SilentlyContinue) {
    "something already listens on 31100 (the Studio's gateway, or another run's: it holds the port and the card's memory, and this session never stops it); refusing"; exit 4
}
if (-not (Test-NoZethusPython)) { "a Zethus gateway or worker python is alive (listed above); it is not this session's, and the session does not touch it"; exit 4 }

# a quiet CPU, recorded: a build or a test in flight is a loaded machine, and a timing taken against one is not a reading (the timing here is reported, not judged, and still
# belongs to a quiet machine)
$buildNames = '^(cl|link|lld-link|ninja|cmake|ctest|msbuild|clang|clang\+\+|hipcc|nvcc|devenv)$'
$buildCommands = 'ctest|pytest|probe_[a-z_0-9]+\.py|ci_check\.py|land\.py|build\.ps1|cmake --build|ninja '
$busy = @(Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -match $buildNames } | ForEach-Object { "$($_.ProcessName) (pid $($_.Id))" })
# a build or a test command line counts only on an interpreter that runs it: an app host keeps the text of a command it spawned in its own command line long after it is over
$interpreters = '^(python|pythonw|powershell|pwsh|cmd)\.exe$'
$busy += @(Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessId -ne $PID -and $_.Name -match $interpreters -and $_.CommandLine -match $buildCommands -and $_.CommandLine -notmatch 'bank_cap_session|bank_cap_check' } |
    ForEach-Object { "$($_.Name) (pid $($_.ProcessId)): $($_.CommandLine.Substring(0, [Math]::Min(110, $_.CommandLine.Length)))" })
if ($busy.Count -gt 0) {
    "a build or a test is running: $($busy -join ' | ')"
    if (-not $IgnoreBusy) { "a timing taken against a loaded machine is not a reading: wait for it (or pass -IgnoreBusy, knowingly)"; exit 8 }
}

# the core this tree describes (lineage, not a clock): a binary built before the last native change still answers with the old door
$fresh = & python (Join-Path $mainRoot 'tools\ops\core_freshness.py') (Join-Path $bin 'zethus-core.exe') --repo $mainRoot 2>&1
$freshExit = $LASTEXITCODE
$fresh | Out-File "$log\core_freshness.txt"
"core freshness against main's tree (exit $freshExit): $($fresh | Select-Object -First 1)"
if ($freshExit -ne 0 -and -not $AllowStaleCore) {
    # core_freshness.py counts every commit under native/ - this folder's tooling and the qualification stamps included - and none of those is compiled into the core. A
    # binary that is stale by lineage alone is still the core main describes when no file it is built from differs: judge that here, by the files, and say so. A modified
    # source tree, an unreadable binary or any compiled file that differs stops the session.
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
# host RAM: the int8 model and the text pre-stage live in it, and a machine out of RAM pages to the system drive, which is small and shared.
$freeRamGb = [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB, 1)
"free host RAM: $freeRamGb GB (the session wants at least $MinFreeRamGb)"
if ($freeRamGb -lt $MinFreeRamGb) { "not enough free host RAM; whoever holds it has to let go first (or lower -MinFreeRamGb, knowingly)"; exit 6 }

# the per-run stamp: a reused tag must never show another run's logs
([ordered]@{ tag = $Tag; head = (git -C $root rev-parse HEAD); dir = $log; started = (Get-Date).ToUniversalTime().ToString('o'); host = $env:COMPUTERNAME; pid = $PID } |
    ConvertTo-Json) | Set-Content -Path (Join-Path $log 'run_stamp.json') -Encoding utf8
@{ tag = $Tag; default_budget_mb = $lowerBudget; product_default_mb = $defaultBudget; baseline_pinned_mb = $BaselineMb; raised_budget_mb = $RaisedMb; warmups = $Warmups; measured = $Measured; model = $Model; resolution = $size; frames = $frames
   steps = $steps; seed = $seed; head = (git -C $root rev-parse HEAD); ckpts = $CkptsDir; core_freshness_exit = $freshExit; bin = $bin; free_ram_gb = $freeRamGb
   started = (Get-Date -Format 'o') } | ConvertTo-Json | Out-File "$log\session_info.json"

python $lease status 2>&1 | Out-File "$log\lease_status_before.txt"
python $lease acquire --agent cursor --task "Z-280 resident bank cap A/B ($Tag)" --min-dedicated-mb 8000 --min-shared-mb 3200 --ttl $LeaseTtlMin
if ($LASTEXITCODE -ne 0) { "lease not acquired (exit $LASTEXITCODE): not starting anything"; exit 3 }

# ---- the pieces the arms share. Output inside a function goes to the host: a function's value is what it returns, nothing else.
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
    # reads the transformer's weights from the file cache or from the disk, so what the cache held when a job began belongs next to that job's timings.
    $m = Get-CimInstance Win32_PerfRawData_PerfOS_Memory -ErrorAction SilentlyContinue
    if (-not $m) { return $null }
    return [ordered]@{
        available_gb = [math]::Round($m.AvailableBytes / 1GB, 1)
        free_gb      = [math]::Round($m.FreeAndZeroPageListBytes / 1GB, 1)
        standby_gb   = [math]::Round(($m.StandbyCacheCoreBytes + $m.StandbyCacheNormalPriorityBytes + $m.StandbyCacheReserveBytes) / 1GB, 1)
        modified_gb  = [math]::Round($m.ModifiedPageListBytes / 1GB, 1)
    }
}

function Invoke-Runner([string]$jobTag, [string]$runLog) {
    # The runner's console, one epoch-millisecond stamp in front of every line the moment it arrives. PYTHONUNBUFFERED, or the lines arrive in one burst at exit.
    $runnerArgs = Get-RunnerArgs $jobTag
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

function Get-GpuLedger([string]$label) {
    # Who holds the card at this moment, by process (gpu_ledger.py: the per-process counters the lease reads, each process named by its part in the session: core, gateway,
    # worker, shell, other). Kept at every job boundary: the budget Windows grants the core is what is left of the adapter after the other tenants, and the headroom this A/B
    # reads is judged against the desktop that was there. A reading that could not be made is still a row (read_ok false) and the check fails the record for it.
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
    & $py "$PSScriptRoot\route_check.py" *> "$log\route_check.log"
    $routeExit = $LASTEXITCODE
    Get-Content "$log\route_check.log" | Select-Object -Last 6
    if ($routeExit -ne 0) { "route check failed: the gateway would not choose hybrid"; $failed = $true; exit 1 }

    foreach ($arm in $arms) {
        if ($failed) { break }
        if ($null -eq $arm.budget) {
            Remove-Item Env:ZETHUS_NATIVE_RESIDENT_BUDGET_MB -ErrorAction SilentlyContinue
            "=== $($arm.name): ZETHUS_NATIVE_RESIDENT_BUDGET_MB unset (the product default, $defaultBudget MB)"
        } else {
            $env:ZETHUS_NATIVE_RESIDENT_BUDGET_MB = $arm.budget
            "=== $($arm.name): ZETHUS_NATIVE_RESIDENT_BUDGET_MB=$($arm.budget)"
        }
        if (-not (Start-Gateway $arm.name)) { "gateway did not become healthy"; $failed = $true; break }
        $jobs = $Warmups + $Measured
        for ($i = 0; $i -lt $jobs; $i++) {
            if ($core.HasExited) { "the core is gone ($($core.ExitCode)): stopping"; $failed = $true; break }
            $kind = if ($i -lt $Warmups) { 'warm-up' } else { 'measured' }
            $jobTag = "${Tag}_$($arm.name)_$i"
            $runLog = "$log\run_$($arm.name)_$i.log"
            "--- $($arm.name) job $i ($kind): $jobTag"
            $memBefore = Get-HostMemory
            if ($memBefore) { "host memory before the job: available $($memBefore.available_gb) GB, free $($memBefore.free_gb) GB, standby $($memBefore.standby_gb) GB, modified $($memBefore.modified_gb) GB" }
            [void]$ledgers.Add((Get-GpuLedger "before_$($arm.name)_$i"))
            $legExit = Invoke-Runner $jobTag $runLog
            "runner exit: $legExit"
            [void]$ledgers.Add((Get-GpuLedger "after_$($arm.name)_$i"))
            $receipt = ''
            $line = Select-String -Path $runLog -Pattern '^\d+\s+\s*receipt:\s*(.+)$' -ErrorAction SilentlyContinue | Select-Object -Last 1
            if ($line) { $receipt = $line.Matches[0].Groups[1].Value.Trim() }
            [void]$legs.Add([ordered]@{ arm = $arm.name; index = $i; tag = $jobTag; receipt = $receipt; runlog = $runLog; exit = $legExit; host_memory_before = $memBefore })
            if ($legExit -ne 0 -or -not $receipt) { "the runner did not end well: stopping here, the card is released (the check will say what it can)"; $failed = $true; break }
            Start-Sleep -Seconds $GapSec
        }
        [void](Stop-Gateway)
        Copy-Item (Join-Path $root 'backend\logs\backend-31100.log') "$log\gateway_$($arm.name).log" -ErrorAction SilentlyContinue
    }
    Remove-Item Env:ZETHUS_NATIVE_RESIDENT_BUDGET_MB -ErrorAction SilentlyContinue

    [ordered]@{ tag = $Tag; core_pid = $core.Id; default_budget_mb = $lowerBudget; product_default_mb = $defaultBudget; baseline_pinned_mb = $BaselineMb; raised_budget_mb = $RaisedMb; warmups = $Warmups; model = $Model
                geometry = [ordered]@{ resolution = $size; frames = $frames; steps = $steps; seed = $seed; baseline = ("{0}x{1}" -f $fz.width, $fz.height); multiple = $coreMultiple }
                zethus_env_cleared = @($zethusCleared); legs = @($legs); ledgers = @($ledgers) } |
        ConvertTo-Json -Depth 8 | Out-File "$log\legs.json" -Encoding utf8
    if ($legs.Count -gt 0) {
        "--- bank_cap_check (CPU)"
        $checkArgs = @("$PSScriptRoot\bank_cap_check.py", '--legs', "$log\legs.json", '--core-log', "$log\core_stderr.log", '--default-mb', "$lowerBudget",
                       '--raised-mb', "$RaisedMb", '--warmups', "$Warmups", '--receipts-dir', (Join-Path $root 'outputs\receipts'))
        & $py @checkArgs *> "$log\bank_cap_check.log"
        $checkExit = $LASTEXITCODE
        Get-Content "$log\bank_cap_check.log" | Select-Object -Last 80
        "bank_cap_check exit: $checkExit"
        if ($checkExit -ne 0) { $failed = $true }
    } else { "no job ran: bank_cap_check not run"; $failed = $true }
}
finally {
    "--- teardown"
    [void](Stop-Gateway)
    if ($core -and -not $core.HasExited) { Stop-Process -Id $core.Id -Force }
    Start-Sleep -Seconds 2
    Copy-Item (Join-Path $root 'backend\logs\backend-31100.log') "$log\gateway_last.log" -ErrorAction SilentlyContinue
    $shimLines = @(Select-String -Path "$log\gateway_*.log" -Pattern '\[rehearsal-shim\]' -ErrorAction SilentlyContinue).Count
    "rehearsal-shim lines in the gateway logs: $shimLines (an official run must show 0)"
    foreach ($leg in $legs) { "receipt $($leg.arm) #$($leg.index): $($leg.receipt)" }
    python $lease release --agent cursor
    python $lease status 2>&1 | Out-File "$log\lease_status_after.txt"
    Remove-Item Env:ZETHUS_GPU_LEASE_HELD, Env:ZETHUS_CKPTS_DIR, Env:ZETHUS_NATIVE_RESIDENT_BUDGET_MB -ErrorAction SilentlyContinue
    "session done; failed=$failed; logs: $log"
}
if ($failed) { exit 1 }

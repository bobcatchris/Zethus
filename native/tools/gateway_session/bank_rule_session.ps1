# One leased Z-330 session: the resident bank's budget follows the job's geometry, read on the card against the shipped flat 10,500 MB (Argon msg-148 section 3, msg-149).
#
# lease -> HIP core -> gateway of the tree under test -> jobs -> teardown, twice (an arm each), then bank_rule_check.py holds the receipts to the row's gate.
#
#   core S  FIRST   shipped  ZETHUS_NATIVE_RESIDENT_BUDGET_MB=10500   the gateway sends the flat figure for every job (pinned, as the arm W5(b) and W7 measured)
#                            a 17-frame warm-up, then the completions at every -Frames count
#   core R  SECOND  rule     (unset)                                  the product default: the gateway sends the rule's own figure for each job
#                            a 17-frame warm-up, the same completions, then ONE cancel at vae_decode:1 at the geometry whose plan holds the most blocks
# The shipped arm runs first on purpose (the control: any drift across the hour can then only count against the arm under test). Each arm has its own core and its own gateway, because the
# gateway reads the variable when it starts.
#
#   cap     THIRD   Z-197's cap group (Argon msg-150): the same lease, only when the A/B judge has just read green (a red leaves the shipped 10,500 and this group does not run)
#                            a core of its own and a gateway started with ZETHUS_TEXT_CACHE_MB = floor(-CapEntries x the staged text's size the first warm-up measured, in MiB), which is
#                            two entries and a half: two fit, a third does not. tools/ops/probe_text_cache_sweep.py then drives eight 17-frame jobs at 256x192 over four prompts and holds the
#                            receipts and the disk to the cache's rules (LRU by use, the entry just written never evicted). The cap and the probe's --cap-mb come from the one number here.
#
# Every job is the geometry baseline's frozen request (832x512, 8 steps, seed 424242) at the job's frame count, on the int8 family, through the gateway of -Worktree, hybrid route. The
# core is the worktree's HIP release set (built from its head, native sources clean: core_freshness.py runs first). The gateway, its worker and the runner come from -Worktree, so what
# the card reads is the tree under test: its config.py holds the rule, its engine_bridge.py applies it. The worktree borrows main's compiler-cache directories through junctions and
# the three compiled kernel modules (backend\app\kernels\*.pyd) - a fresh tree's first job otherwise dies in `cl` compiling flash_attn's hip_utils.c (found 2026-10-31, bank_session.ps1).
# Nothing is stopped by name: the session stops only the core and the gateway it started, by pid.
#
#   bank_rule_session.ps1 -DryRun                   # the plan, nothing started
#   bank_rule_session.ps1 -PreflightOnly            # every gate before the lease, nothing started
#   bank_rule_session.ps1 -Tag z330_ab_<hhmm>       # the live run (about 60 minutes of card at 17,241,481,601 frames)
#   -Frames 17,481,601                              # the row's three geometries only
#   -OnlyGroups R -Frames 17,481 -PriorLegs <the first session's legs.json> -TakeFromPrior 241,601
#                                                   # a rerun after the rule moved one geometry (Argon msg-152: 481 frames, one block fewer): the rule arm's warm-up, 17, 481 and cancel run on a
#                                                   # core of their own (about 10 minutes of card); the shipped arm and the rule arm's 241 and 601 are read from the first session's receipts, and
#                                                   # bank_rule_check.py holds every job to this tree's own plan (the first window's 28-block 481 cannot stand in for the rerun's)
#   -OnlyGroups R -Frames 17 -PriorLegs '<the first session's legs.json>=241,601','<the second's>=481'
#                                                   # a second rerun (Argon msg-156, window 2a-bis): the 17-frame warm-up, completion and cancel (the geometry whose plan holds the most blocks)
#                                                   # run on a core of their own (about 6 minutes of card); the shipped arm and the 241 and 601 are read from the first session, the 481 from the
#                                                   # second (each session names the frame counts read from it, after an equals sign; the first also ran a 481, at the plan the rule has since
#                                                   # left, and it is not read), and bank_rule_check.py reads the three as one, each with its own core and ledgers (call the script in-process)
param(
    [string]$Tag = "",
    [string]$Worktree = "",           # the tree under test: its gateway, worker, runner and checker (default: the tree this script is in)
    [string]$BinDir = "",             # the HIP release set to serve (default: <Worktree>\Temp\build\windows-msvc-hip-release\bin)
    [int[]]$Frames = @(17, 241, 481, 601),
    [int]$Warmups = 1,                # 17-frame jobs at the start of each arm that are not compared: the cold file cache, the first load, the text pre-stage
    [int]$CapMb = 20876,              # the card's cap the rule plans against and the judges hold (config.vram_cap_for(24560); adapter_check.DEFAULT_CAP_MB)
    [int]$LeaseTtlMin = 120,
    [int]$TimeoutSec = 2400,
    [double]$MinFreeRamGb = 12,
    [double]$MaxWorkerMb = 400,       # a judged leg starts only if the gateway's Python worker holds no more than this dedicated (195.8 MB on a clean worker; one cold text encode leaves 3,543 MB held in it, Z-330 window 2)
    [switch]$NoPollGauge,             # leave the core's poll gauge off (on by default: ZETHUS_POLL_GAUGE names a folder of the core's own, the core writes one file per job into it, each job's record names its file and the judge prints it as a reading, never judges it; cell_session.ps1 does the same, Z-267 F1)
    [double]$MinFreeSGb = 8,
    [string]$CkptsDir = "",
    [int]$GapSec = 5,
    [switch]$NoWarm,
    [string[]]$OnlyGroups = @('S', 'R'),  # the A/B groups to run (a rerun of one group after a block-count change: -OnlyGroups R -Frames 601); the cap group follows only a run of both, or a rerun that reads the session before (-PriorLegs)
    [switch]$NoCapGroup,              # leave out Z-197's cap group (the third group; it runs only when both A/B groups read green)
    [switch]$KeepLease,               # the window's next leg (Z-333's leg G) runs under this lease: do not release it at the end (the caller releases it, python tools\ops\gpu_lease.py release --agent cursor)
    [string[]]$PriorLegs = @(),       # a rerun (-OnlyGroups R): the legs.json of the session before, or of the sessions before in the order they ran; the shipped arm and the rule-arm jobs at -TakeFromPrior's frame counts are read with this session's own
    [int[]]$TakeFromPrior = @(),      # the frame counts whose rule-arm completions come from -PriorLegs (the geometries the change did not move), each from the one session that ran it; this session's own -Frames are the ones that moved, with 17 for the warm-up and the cancel
    [double]$CapEntries = 2.5,        # the cap group's cache cap, in entries of the size the first warm-up measured: two fit, a third does not
    [switch]$IgnorePending,
    [string[]]$AcceptStaleInputs = @(),   # the compiled inputs a core built before them lacks, named (core_freshness.py's changed_since_build, forward slashes): a stale verdict whose every changed input is named here is accepted and recorded (session_info.json core_stale_accepted); one more changed file, a core built from modified sources or a missing core refuses (exit 5)
    [switch]$IgnoreBusy,
    [switch]$DryRun,
    [switch]$PreflightOnly
)
$ErrorActionPreference = 'Continue'
# `pwsh -File` binds a comma list as ONE number ("17,481" reads as 17481, the comma taken for a thousands separator, and "17,241,601" as 17241601): the frame counts are lists only when the
# script is called in-process (& <script> -Frames 17,481 -TakeFromPrior 17,241,601 ...). No frame count is 10,000 or more, so such a number is refused before anything starts.
foreach ($listed in @(@('Frames', $Frames), @('TakeFromPrior', $TakeFromPrior))) {
    if (@($listed[1] | Where-Object { [int]$_ -ge 10000 }).Count -gt 0) { "-$($listed[0]) reads as $(@($listed[1]) -join ' '): a comma list is one number when the script is started with pwsh -File. Call it in-process instead: & <script> -$($listed[0]) 17,481 ..."; exit 2 }
}
if (-not $Worktree) { $Worktree = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path }
$Worktree = (Resolve-Path $Worktree).Path
# The shared checkout: the lease, the checkpoints and the logs live in the one tree every worktree shares, which is the parent of the git common dir (Z-264: a session script
# carries no machine path; run from the shared checkout itself it is $Worktree).
$root = $Worktree
$gitCommon = (& git -C $Worktree rev-parse --git-common-dir 2>$null)
if ($gitCommon) {
    if (-not [IO.Path]::IsPathRooted($gitCommon)) { $gitCommon = Join-Path $Worktree $gitCommon }
    $root = Split-Path (Resolve-Path $gitCommon).Path -Parent
}
$gs = Join-Path $Worktree 'native\tools\gateway_session'
if (-not $Tag) { $Tag = "z330_ab_$(Get-Date -Format 'HHmm')" }
if (-not $BinDir) { $BinDir = Join-Path $Worktree 'Temp\build\windows-msvc-hip-release\bin' }
$bin = $BinDir
$cBase = Get-Content (Join-Path $Worktree 'tools\baselines\ltx25_video_geometry.json') -Raw | ConvertFrom-Json
$fz = $cBase.frozen
$model = 'ltx-2.5-22b-distilled_diffusion_model_int8_convrot'
$w = [int]([math]::Ceiling([double]$fz.width / 64) * 64); $h = [int]([math]::Ceiling([double]$fz.height / 64) * 64)
$size = "{0}x{1}" -f $w, $h

# the geometry whose plan holds the most blocks takes the cancel: the plan comes from the tree's own config, not from a figure typed here
$env:PYTHONPATH = Join-Path $Worktree 'backend'
$planJson = & python -c "import json,sys; from app import config; print(json.dumps({str(f): config.native_resident_budget_plan('ltx25_distilled', frames=f, resolution='$size', cap_mb=$CapMb) for f in [$($Frames -join ',')]}))" 2>$null
Remove-Item Env:PYTHONPATH -ErrorAction SilentlyContinue
try { $plans = $planJson | ConvertFrom-Json } catch { $plans = $null }
if (-not $plans) { "the rule could not be read from $Worktree\backend\app\config.py (native_resident_budget_plan): nothing to run"; exit 2 }
$cancelFrames = ($Frames | Sort-Object { -[int]($plans.PSObject.Properties[[string]$_].Value.blocks) }, { [int]$_ } | Select-Object -First 1)
function New-Jobs([string]$arm, [bool]$withCancel) {
    $list = @()
    for ($i = 1; $i -le $Warmups; $i++) { $list += @{ id = "${arm}_warm$i"; frames = 17; kind = 'warmup' } }
    foreach ($f in $Frames) { $list += @{ id = "${arm}_$f"; frames = $f; kind = 'completion' } }
    if ($withCancel) { $list += @{ id = "${arm}_${cancelFrames}_cancel"; frames = $cancelFrames; kind = 'cancel' } }
    return $list
}
$groups = @(
    @{ id = 'S'; arm = 'shipped'; budget = '10500'; jobs = (New-Jobs 'shipped' $false) },
    @{ id = 'R'; arm = 'rule';    budget = $null;   jobs = (New-Jobs 'rule' $true) }
)
$groups = @($groups | Where-Object { @($OnlyGroups) -contains $_.id })
if ($groups.Count -eq 0) { "-OnlyGroups names no group (S, R): nothing to run"; exit 2 }
if ($groups.Count -lt 2 -and -not $NoCapGroup -and -not $PriorLegs) { $NoCapGroup = $true }
if ($PriorLegs) {
    # one session before: -PriorLegs <legs.json> -TakeFromPrior 241,601. Several (a second rerun): the frame counts go on each session, after an equals sign, so nothing is guessed from who ran a geometry last
    $namedFrames = @($TakeFromPrior)
    foreach ($earlier in $PriorLegs) {
        $sessionFile = $earlier -replace '=[0-9,\s]*$', ''
        if (-not (Test-Path -LiteralPath $sessionFile)) { "-PriorLegs $sessionFile is not a file"; exit 2 }
        if ($earlier -match '=([0-9,\s]*)$') { $namedFrames += @($Matches[1] -split '[,\s]+' | Where-Object { $_ } | ForEach-Object { [int]$_ }) }
    }
    if (@($PriorLegs).Count -gt 1 -and (@($TakeFromPrior).Count -gt 0 -or @($PriorLegs | Where-Object { $_ -notmatch '=[0-9,\s]*$' }).Count -gt 0)) {
        "-PriorLegs names more than one session: name the frame counts read from each on it (-PriorLegs 'first\legs.json=241,601','second\legs.json=481') and leave -TakeFromPrior out"; exit 2
    }
    if (@($OnlyGroups) -contains 'S') { "-PriorLegs reads the shipped arm from the session before: pass -OnlyGroups R"; exit 2 }
    if (@($namedFrames | Where-Object { @($Frames) -contains $_ }).Count -gt 0) { "-TakeFromPrior or -PriorLegs names a frame count this session runs itself ($($Frames -join ', ')): a geometry is read from one session"; exit 2 }
}
$priorArgs = @()
if ($PriorLegs) {
    foreach ($earlier in $PriorLegs) { $priorArgs += @('--prior', $earlier) }
    if (@($TakeFromPrior).Count -gt 0) { $priorArgs += @('--take-from-prior', ($TakeFromPrior -join ',')) }
    $priorArgs += @('--receipts-from', (Join-Path $root 'outputs\receipts'))
}
"workload: $model, $size, steps $($fz.steps), seed $($fz.seed), frames $($Frames -join ', '); warm-ups $Warmups; cancel at $cancelFrames frames; cap $CapMb MB; worktree $Worktree; core build $bin"
foreach ($f in $Frames) { $p = $plans.PSObject.Properties[[string]$f].Value; "  plan at $f frames: $($p.blocks) blocks, $($p.budget_mb) MB (tokens $($p.tokens), reference peak $($p.reference_peak_mb) MB)" }

function Get-RunnerArgs($job, [string]$jobTag) {
    $a = @('tools/ops/run_generation_test.py', '--model', $model, '--prompt', [string]$fz.prompt, '--resolution', $size, '--frames', "$($job.frames)", '--steps', "$($fz.steps)",
           '--seed', "$($fz.seed)", '--timeout', "$TimeoutSec")
    if ([string]$fz.negative_prompt) { $a += @('--negative', [string]$fz.negative_prompt) }
    if ($job.kind -eq 'cancel') { $a += @('--cancel-at', 'vae_decode:1', '--test-cancel-ms', '250') } else { $a += @('--expect-engine', 'hybrid') }
    $a += @('--tag', $jobTag)
    return $a
}

if ($DryRun) {
    "--- dry run: nothing is started, no lease is taken, no file is written"
    "tag $Tag; lease ttl $LeaseTtlMin min; file-cache warm step: $(if ($NoWarm) { 'off' } else { 'on' }); desktop baseline line before and after every job (Temp\argon_gpu_baseline.ps1)"
    "poll gauge: $(if ($NoPollGauge) { 'off (-NoPollGauge)' } else { 'on, the core writes one file per job into <log>\poll_gauge_<core> (ZETHUS_POLL_GAUGE); the judge prints it as a reading and never judges it' })"
    foreach ($g in $groups) {
        "core $($g.id) ($($g.arm) arm): gateway env $(if ($g.budget) { "ZETHUS_NATIVE_RESIDENT_BUDGET_MB=$($g.budget)" } else { 'ZETHUS_NATIVE_RESIDENT_BUDGET_MB unset (the product default: the rule)' })"
        foreach ($j in $g.jobs) { "    $($j.id) [$($j.kind)]: python $((Get-RunnerArgs $j "${Tag}_$($j.id)") -join ' ')" }
    }
    "afterwards: python $gs\bank_rule_check.py --legs <log>\legs.json --cap-mb $CapMb$(if ($PriorLegs) { "$(($PriorLegs | ForEach-Object { " --prior $_" }) -join '')$(if (@($TakeFromPrior).Count -gt 0) { " --take-from-prior $($TakeFromPrior -join ',')" }) --receipts-from $root\outputs\receipts" }) (read inside the lease, before the cap group, once every timed job is over)"
    if ($NoCapGroup) { "cap group (Z-197): off (-NoCapGroup)" }
    else {
        "cap group (Z-197): only if that judge reads green; core C (the rule's default), gateway env ZETHUS_TEXT_CACHE_MB = floor($CapEntries x the first warm-up's staged text bytes / 1 MiB), then:"
        "    python tools/ops/probe_text_cache_sweep.py --cap-mb <that> --holder cursor --agent Cursor --root $Worktree --lease-root $root --gateway http://127.0.0.1:31100 --model $model --frames 17 --resolution 256x192 --steps 8"
    }
    exit 0
}

# ---- the gates
$refusals = New-Object System.Collections.ArrayList
function Refuse([int]$code, [string]$why) { $why; if ($PreflightOnly) { [void]$refusals.Add([ordered]@{ code = $code; why = $why }); return }; exit $code }
function Clear-ZethusEnv {
    $present = @(Get-ChildItem Env: | Where-Object { $_.Name -like 'ZETHUS_*' } | ForEach-Object { $_.Name })
    Remove-Item Env:ZETHUS_FORCE_ROUTE, Env:ZETHUS_NATIVE_ROUTES, Env:ZETHUS_TEXT_CACHE, Env:ZETHUS_NATIVE_RESIDENT_BUDGET_MB, Env:ZETHUS_KEEP_H3_STAGING -ErrorAction SilentlyContinue
    $cleared = @($present | Where-Object { $_ -ne 'ZETHUS_PYTHON' })
    foreach ($name in $cleared) { Remove-Item "Env:$name" -ErrorAction SilentlyContinue }
    return $cleared
}
$zethusCleared = @(Clear-ZethusEnv)
if ($zethusCleared.Count -gt 0) { "ZETHUS_* variables present at the start and cleared for this session (the product defaults): $($zethusCleared -join ', ')" }
Set-Location $Worktree
$env:TEMP = Join-Path $root 'Temp'; $env:TMP = $env:TEMP; $env:TMPDIR = $env:TEMP
$log = Join-Path $root "Temp\gateway_session\$Tag"
if (Test-Path (Join-Path $log 'run_stamp.json')) { "the tag '$Tag' already holds a run ($log\run_stamp.json): pass a new -Tag"; exit 10 }
if ($env:ZETHUS_PYTHON) { $py = $env:ZETHUS_PYTHON } else { $py = Join-Path $root 'backend\.venv\Scripts\python.exe' }   # Z-264: the project venv the Studio runs on, derived from the shared checkout
if (-not (Test-Path $py)) { "no ROCm interpreter at $py (set ZETHUS_PYTHON)"; exit 2 }
$lease = Join-Path $root 'tools\ops\gpu_lease.py'
if (-not (Test-Path (Join-Path $bin 'zethus-core.exe')) -or -not (Test-Path (Join-Path $bin 'zethus_backend_hip.dll'))) { "no zethus-core.exe and zethus_backend_hip.dll in $bin (the worktree's HIP build has not been made)"; exit 2 }
if (-not $CkptsDir) { $CkptsDir = Join-Path $root 'ckpts' }
foreach ($need in 'tools\ops\start_backend.ps1', 'tools\ops\run_generation_test.py', 'native\tools\gateway_session\bank_rule_check.py') {
    if (-not (Test-Path (Join-Path $Worktree $need))) { "no $need under $Worktree"; exit 2 }
}
. "$gs\gateway_guard.ps1"

# the borrowed pieces a fresh tree lacks: main's compiler caches (junctions) and the three compiled kernel modules
foreach ($d in 'triton-cache', 'inductor-cache', 'miopen-db', 'miopen-cache') {
    $item = Get-Item (Join-Path $Worktree "Temp\$d") -Force -ErrorAction SilentlyContinue
    if (-not $item -or $item.LinkType -ne 'Junction') { Refuse 11 "Temp\$d in the worktree is not a junction to main's cache (New-Item -ItemType Junction -Path $Worktree\Temp\$d -Target $root\Temp\$d): a cold cache's first job dies in cl" }
}
foreach ($k in 'zethus_veda.pyd', 'zethus_vsa.pyd', 'zethus_wmma.pyd') {
    if (-not (Test-Path (Join-Path $Worktree "backend\app\kernels\$k"))) { Refuse 11 "backend\app\kernels\$k is not in the worktree (copy it from $root\backend\app\kernels)" }
}
$pending = @(Get-ChildItem (Join-Path $root 'Temp\gpu_jobs\pending') -File -ErrorAction SilentlyContinue)
if ($pending.Count -gt 0 -and -not $IgnorePending) { Refuse 7 "$($pending.Count) job(s) are filed for the card (first: $($pending[0].Name))" }
if (Get-Process zethus-core -ErrorAction SilentlyContinue) { Refuse 4 "a zethus-core is already running; refusing to start a second one" }
if (Get-NetTCPConnection -LocalPort 31100 -State Listen -ErrorAction SilentlyContinue) { Refuse 4 "something already listens on 31100; this session never stops what it did not start" }
if (-not (Test-NoZethusPython)) { Refuse 4 "a Zethus gateway or worker python is alive (listed above); it is not this session's" }
$buildNames = '^(cl|link|lld-link|ninja|cmake|ctest|msbuild|clang|clang\+\+|hipcc|nvcc|devenv)$'
$buildCommands = 'ctest|pytest|probe_[a-z_0-9]+\.py|ci_check\.py|land\.py|build\.ps1|cmake --build|ninja '
$busy = @(Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -match $buildNames } | ForEach-Object { "$($_.ProcessName) (pid $($_.Id))" })
$busy += @(Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessId -ne $PID -and $_.Name -match '^(python|pythonw|powershell|pwsh|cmd)\.exe$' -and $_.CommandLine -match $buildCommands -and $_.CommandLine -notmatch 'bank_rule_session' } |
    ForEach-Object { "$($_.Name) (pid $($_.ProcessId)): $($_.CommandLine.Substring(0, [Math]::Min(110, $_.CommandLine.Length)))" })
if ($busy.Count -gt 0) { "a build or a test is running: $($busy -join ' | ')"; if (-not $IgnoreBusy) { Refuse 8 "a timing taken against a loaded machine is not a reading: wait for it (or pass -IgnoreBusy, knowingly)" } }
# the core this worktree describes: built from its head, native sources clean
$fresh = & python (Join-Path $root 'tools\ops\core_freshness.py') (Join-Path $bin 'zethus-core.exe') --repo $Worktree 2>&1
$freshExit = $LASTEXITCODE
"core freshness against the worktree (exit $freshExit): $($fresh | Select-Object -First 1)"
$staleAccepted = @()
if ($freshExit -ne 0) {
    # stale by lineage is accepted only for the compiled inputs the operator names (-AcceptStaleInputs), every one of them, and the names are recorded; one more changed file refuses
    $freshDoc = $null
    try { $freshDoc = (& python (Join-Path $root 'tools\ops\core_freshness.py') (Join-Path $bin 'zethus-core.exe') --repo $Worktree --json 2>$null | Out-String | ConvertFrom-Json) } catch { $freshDoc = $null }
    $changedInputs = @()
    if ($freshDoc -and $freshDoc.verdict -eq 'stale' -and $freshDoc.sources -eq 'clean') { $changedInputs = @($freshDoc.changed_since_build) }
    $unnamedInputs = @($changedInputs | Where-Object { $AcceptStaleInputs -notcontains $_ })
    if ($changedInputs.Count -gt 0 -and $unnamedInputs.Count -eq 0) {
        $staleAccepted = $changedInputs
        "ACCEPTED: the core is stale by lineage in $($changedInputs.Count) compiled input(s), every one named by -AcceptStaleInputs: $($changedInputs -join ', ') (built from $($freshDoc.built_from); recorded in session_info.json as core_stale_accepted)"
    } else {
        Refuse 5 "the core is not fresh against the worktree's tree$(if ($unnamedInputs.Count -gt 0) { " (changed compiled inputs not named by -AcceptStaleInputs: $($unnamedInputs -join ', '))" })"
    }
}
$freeRamGb = [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB, 1)
"free host RAM: $freeRamGb GB (the session wants at least $MinFreeRamGb)"
if ($freeRamGb -lt $MinFreeRamGb) { Refuse 6 "not enough free host RAM" }
$sFree = [math]::Round((Get-PSDrive S).Free / 1GB, 2)
"S: free: $sFree GB (the session wants at least ${MinFreeSGb}; every job leaves its frames and latents under the worktree's outputs\)"
if ($sFree -lt $MinFreeSGb) { Refuse 12 "S: has $sFree GB free; the jobs' frames and latents need room" }
$modelFile = Join-Path $CkptsDir "ltx_video\ltx_2_5\$model.safetensors"
if (-not (Test-Path $modelFile)) { Refuse 2 "the int8 model is not in the checkpoint store ($modelFile)" }
$head = (git -C $Worktree rev-parse HEAD 2>$null)
$dirty = @(git -C $Worktree status --porcelain -- backend native tools CMakeLists.txt 2>$null)
"worktree: $Worktree at $head; modified files under backend/, native/ and tools/: $($dirty.Count)"
if ($dirty.Count -gt 0) { Refuse 9 "the worktree has modified files ($($dirty[0])): commit what is under test, so that the head names what ran" }
$mainHead = (git -C $root rev-parse HEAD 2>$null)
# Z-197's cap group needs the tree under test to carry its sweep probe and its receipt keys: said now, so that the end of an hour of card does not find it out
$probeFile = Join-Path $Worktree 'tools\ops\probe_text_cache_sweep.py'
$bridgeFile = Join-Path $Worktree 'backend\app\engine\engine_bridge.py'
$capStatic = ''
if ($NoCapGroup) { $capStatic = 'switched off (-NoCapGroup)' }
elseif (-not (Test-Path $probeFile) -or -not (Select-String -Path $probeFile -Pattern '--cap-mb' -SimpleMatch -Quiet) -or -not (Select-String -Path $bridgeFile -Pattern '_text_cache_receipt' -SimpleMatch -Quiet)) {
    $capStatic = "the tree under test does not carry Z-197's receipt keys and sweep probe (tools\ops\probe_text_cache_sweep.py with --cap-mb, engine_bridge._text_cache_receipt)"
}
"cap group (Z-197): $(if ($capStatic) { "will not run: $capStatic" } else { 'the tree carries the sweep probe and the receipt keys; it runs if the A/B judge reads green' })"
if ($PreflightOnly) {
    python $lease status 2>&1 | Select-Object -First 1
    if ($refusals.Count -gt 0) { "--- preflight only: $($refusals.Count) gate(s) would refuse the session now:"; foreach ($r in $refusals) { "  [exit $($r.code)] $($r.why)" }; exit ([int]$refusals[0].code) }
    "--- preflight only: every check before the lease passed; nothing was started and the lease was not taken"
    exit 0
}
New-Item -ItemType Directory -Force -Path $log | Out-Null
([ordered]@{ tag = $Tag; head = "$head"; main_head = "$mainHead"; dir = $log; started = (Get-Date).ToUniversalTime().ToString('o'); pid = $PID } | ConvertTo-Json) | Set-Content -Path (Join-Path $log 'run_stamp.json') -Encoding utf8
@{ tag = $Tag; worktree = $Worktree; head = "$head"; main_head = "$mainHead"; free_ram_gb = $freeRamGb; s_free_gb = $sFree; bin = $bin; ckpts = $CkptsDir; python = $py; frames = @($Frames); cap_mb = $CapMb
   plans = $plans; zethus_env_cleared = @($zethusCleared); core_freshness_exit = $freshExit; core_stale_accepted = @($staleAccepted); prior_legs = @($PriorLegs); take_from_prior = @($TakeFromPrior); started = (Get-Date -Format 'o') } | ConvertTo-Json -Depth 6 | Out-File "$log\session_info.json"
python $lease status 2>&1 | Out-File "$log\lease_status_before.txt"
python $lease acquire --agent cursor --task "Z-330 bank rule A/B ($Tag)" --min-dedicated-mb 8000 --min-shared-mb 3200 --ttl $LeaseTtlMin
if ($LASTEXITCODE -ne 0) { "lease not acquired (exit $LASTEXITCODE): not starting anything"; exit 3 }

# ---- the pieces the groups share
function Get-HostMemory {
    $m = Get-CimInstance Win32_PerfRawData_PerfOS_Memory -ErrorAction SilentlyContinue
    if (-not $m) { return $null }
    return [ordered]@{ available_gb = [math]::Round($m.AvailableBytes / 1GB, 1); free_gb = [math]::Round($m.FreeAndZeroPageListBytes / 1GB, 1)
                       standby_gb = [math]::Round(($m.StandbyCacheCoreBytes + $m.StandbyCacheNormalPriorityBytes + $m.StandbyCacheReserveBytes) / 1GB, 1); modified_gb = [math]::Round($m.ModifiedPageListBytes / 1GB, 1) }
}
function Get-GpuLedger([string]$label, [int]$corePid) {
    $file = Join-Path $log "ledger_$label.json"
    try { $said = @(python (Join-Path $gs 'gpu_ledger.py') --label $label --out $file --core-pid $corePid --lease $lease 2>&1); if ($said.Count -gt 0) { "$($said[-1])" | Out-Host } } catch { }
}
function Get-Baseline([string]$label, [int]$corePid) {
    # Argon's read-only line (msg-151 section 2(c), about 6 s): what the rest of the machine holds of the card, the core's pid listed. The adapter total is the number to use; the desktop is the
    # one thing the window cannot hold still, so every job carries it before and after.
    $script = Join-Path $root 'Temp\argon_gpu_baseline.ps1'
    $text = ''
    if (Test-Path $script) {
        try { $text = "$(& pwsh -NoProfile -File $script -ProcId "$corePid" 2>&1 | Select-Object -Last 1)" } catch { $text = "baseline unreadable: $_" }
    } else { $text = "baseline script not found: $script" }
    if ($text) { Set-Content -Path (Join-Path $log "baseline_$label.txt") -Value $text -Encoding utf8; $text | Out-Host }
    return $text
}
function Read-Warm([string]$path) {
    # a sequential read through the file cache, nothing kept: the same files, in the same order, before each core
    $buf = New-Object byte[] (16MB)
    $fs = [System.IO.File]::Open($path, 'Open', 'Read', 'ReadWrite')
    try { while ($fs.Read($buf, 0, $buf.Length) -gt 0) { } } finally { $fs.Dispose() }
}
function Invoke-Runner($job, [string]$jobTag, [string]$runLog) {
    $runnerArgs = Get-RunnerArgs $job $jobTag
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
$warmFiles = @($modelFile) + @(Get-ChildItem (Join-Path $CkptsDir 'ltx_video\ltx_2_5') -Filter '*int8_convrot.safetensors' -File -ErrorAction SilentlyContinue | ForEach-Object { $_.FullName } | Where-Object { $_ -ne $modelFile }) +
    @(Get-ChildItem (Join-Path $CkptsDir 'ltx_video\ltx_2_5') -Filter '*bf16.safetensors' -File -ErrorAction SilentlyContinue | ForEach-Object { $_.FullName })

$core = $null; $failed = $false
$jobRecords = New-Object System.Collections.ArrayList
$coreRecords = [ordered]@{}
$ledgerLabels = New-Object System.Collections.ArrayList
try {
    Remove-Item Env:HIP_VISIBLE_DEVICES, Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue
    $env:ZETHUS_GPU_LEASE_HELD = '1'
    $env:ZETHUS_CKPTS_DIR = $CkptsDir
    foreach ($g in $groups) {
        if ($failed) { break }
        "=== core $($g.id) ($($g.arm) arm)"
        if (-not $NoWarm) {
            $tw = Get-Date
            foreach ($f in $warmFiles) { Read-Warm $f }
            "file-cache warm: $($warmFiles.Count) files in $([math]::Round(((Get-Date) - $tw).TotalSeconds, 1)) s"
        }
        $env:TEMP = Join-Path $root 'Temp\native_core'; $env:TMP = $env:TEMP; $env:TMPDIR = $env:TEMP
        New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null
        # The core's poll gauge (Z-267 F1; cell_session.ps1 does the same): a folder of this core's own, emptied of an earlier run's files (a core numbers its files from 0001 when it starts), set
        # here for the core alone and taken out of this session's environment right after it starts, so that the gateway and the worker never hold it.
        $gaugeDir = ''
        $gaugeSeen = @()
        if (-not $NoPollGauge) {
            $gaugeDir = Join-Path $log "poll_gauge_$($g.id)"
            New-Item -ItemType Directory -Force -Path $gaugeDir | Out-Null
            foreach ($stale in @(Get-ChildItem -LiteralPath $gaugeDir -Filter 'poll_gauge_*.json' -ErrorAction SilentlyContinue)) { Remove-Item -LiteralPath $stale.FullName -Force -ErrorAction SilentlyContinue }
            $env:ZETHUS_POLL_GAUGE = $gaugeDir
        }
        $core = Start-Process -FilePath "$bin\zethus-core.exe" -ArgumentList @('serve', '--backend', 'hip', '--plugin-dir', $bin) `
            -RedirectStandardOutput "$log\core_stdout_$($g.id).log" -RedirectStandardError "$log\core_stderr_$($g.id).log" -PassThru -WindowStyle Hidden
        $env:TEMP = Join-Path $root 'Temp'; $env:TMP = $env:TEMP; $env:TMPDIR = $env:TEMP
        Remove-Item Env:ZETHUS_POLL_GAUGE -ErrorAction SilentlyContinue
        "core pid $($core.Id) ($($g.id))"
        $coreRecords[$g.arm] = [ordered]@{ pid = $core.Id; stderr = "$log\core_stderr_$($g.id).log"; stdout = "$log\core_stdout_$($g.id).log" }
        $ready = $false
        for ($i = 0; $i -lt 60; $i++) {
            Start-Sleep -Seconds 1
            if ($core.HasExited) { "core exited early: $($core.ExitCode)"; break }
            if ((Get-Content "$log\core_stdout_$($g.id).log" -ErrorAction SilentlyContinue | Select-String 'core_ready')) { $ready = $true; break }
        }
        if (-not $ready) { "core did not become ready"; Get-Content "$log\core_stderr_$($g.id).log" -Tail 10; $failed = $true; break }
        & $py "$gs\route_check.py" --model $model *> "$log\route_check_$($g.id).log"
        $routeExit = $LASTEXITCODE
        Get-Content "$log\route_check_$($g.id).log" | Select-Object -Last 3
        if ($routeExit -ne 0) { "route check failed: the gateway would not choose hybrid for $model"; $failed = $true; break }
        # the gateway of the tree under test, started from it (start_backend.ps1 takes its repository root from its own path)
        $env:ZETHUS_PYTHON = $py
        if ($g.budget) { $env:ZETHUS_NATIVE_RESIDENT_BUDGET_MB = $g.budget } else { Remove-Item Env:ZETHUS_NATIVE_RESIDENT_BUDGET_MB -ErrorAction SilentlyContinue }
        Set-Location $Worktree
        Start-OwnGateway "$log\gateway_start_$($g.id).log"
        $gwCode = $LASTEXITCODE
        Remove-Item Env:ZETHUS_NATIVE_RESIDENT_BUDGET_MB -ErrorAction SilentlyContinue
        Get-Content "$log\gateway_start_$($g.id).log" | Select-Object -Last 3 | Out-Host
        if ($gwCode -ne 0) { "gateway did not become healthy"; $failed = $true; break }
        foreach ($job in $g.jobs) {
            if ($core.HasExited) { "the core is gone ($($core.ExitCode)): stopping"; $failed = $true; break }
            "--- $($job.id) [$($job.kind)] at $($job.frames) frames"
            $jobTag = "${Tag}_$($job.id)"
            $runLog = "$log\run_$($job.id).log"
            $memBefore = Get-HostMemory
            if ($memBefore) { "host memory before: available $($memBefore.available_gb) GB, free $($memBefore.free_gb) GB, standby $($memBefore.standby_gb) GB" }
            Get-GpuLedger "before_$($job.id)" $core.Id
            if ($job.kind -ne 'warmup') {
                # Z-330 window 2: a cold text encode (a text-cache miss, which a fresh tree's warm-up always is) leaves about 3.5 GB held in the worker, so the core runs on a card that much smaller than
                # the rule was sized for and its stage-2 entry spills. Such a leg is not a reading of the bank: stop before it spends the card, and say why.
                $gate = $null
                try { $gate = Get-Content (Join-Path $log "ledger_before_$($job.id).json") -Raw | ConvertFrom-Json } catch { }
                if ($gate -and $gate.read_ok -and $gate.roles.worker.dedicated_mb -gt $MaxWorkerMb) {
                    "VOID: the Python worker holds $($gate.roles.worker.dedicated_mb) MB dedicated before $($job.id) (the gate is $MaxWorkerMb MB; a clean worker reads about 196). The core would run on a card that much smaller than the rule was sized for, so this leg and every later one on this gateway is not a reading of the bank. Stopping here with the readings so far kept; start a new session (the text cache is warm now, so its warm-up is a hit and leaves no residue)."
                    $failed = $true; break
                }
            }
            $baseBefore = Get-Baseline "before_$($job.id)" $core.Id
            $t0 = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()
            $legExit = Invoke-Runner $job $jobTag $runLog
            $t1 = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()
            "runner exit: $legExit"
            Start-Sleep -Seconds 3
            Get-GpuLedger "after_$($job.id)" $core.Id
            $baseAfter = Get-Baseline "after_$($job.id)" $core.Id
            # the gauge file this job's end wrote: what the folder holds now that it did not before (the core numbers its files in the order it began its jobs)
            $gaugeFiles = @()
            if ($gaugeDir) {
                $gaugeNow = @(Get-ChildItem -LiteralPath $gaugeDir -Filter 'poll_gauge_*.json' -ErrorAction SilentlyContinue | Sort-Object Name | ForEach-Object { $_.Name })
                $gaugeFiles = @($gaugeNow | Where-Object { $gaugeSeen -notcontains $_ })
                $gaugeSeen = $gaugeNow
            }
            [void]$ledgerLabels.Add("before_$($job.id)"); [void]$ledgerLabels.Add("after_$($job.id)")
            $receipt = ''
            $line = Select-String -Path $runLog -Pattern '^\d+\s+\s*receipt:\s*(.+)$' -ErrorAction SilentlyContinue | Select-Object -Last 1
            if ($line) { $receipt = $line.Matches[0].Groups[1].Value.Trim(); if (-not [IO.Path]::IsPathRooted($receipt)) { $receipt = Join-Path $Worktree $receipt } }
            [void]$jobRecords.Add([ordered]@{ group = $g.id; arm = $g.arm; job = $job.id; kind = $job.kind; frames = $job.frames; tag = $jobTag; core_pid = $core.Id; runner_exit = $legExit; receipt = $receipt
                                              runlog = $runLog; core_stderr = "$log\core_stderr_$($g.id).log"; job_started_ms = $t0; job_ended_ms = $t1; host_memory_before = $memBefore
                                              desktop_baseline_before = $baseBefore; desktop_baseline_after = $baseAfter
                                              poll_gauge = @($gaugeFiles); poll_gauge_dir = $gaugeDir })
            if (-not $receipt) { "no receipt from the runner for $($job.id): stopping here (the readings so far are kept)"; $failed = $true; break }
            Start-Sleep -Seconds $GapSec
        }
        [void](Stop-OwnGateway)
        Copy-Item (Join-Path $Worktree 'backend\logs\backend-31100.log') "$log\gateway_$($g.id).log" -ErrorAction SilentlyContinue
        if ($core -and -not $core.HasExited) { Stop-Process -Id $core.Id -Force }
        Start-Sleep -Seconds $GapSec
    }
    $ledgers = @()
    foreach ($label in $ledgerLabels) {
        $file = Join-Path $log "ledger_$label.json"
        if (Test-Path $file) { try { $ledgers += (Get-Content $file -Raw | ConvertFrom-Json) } catch { } }
    }
    [ordered]@{ tag = $Tag; head = "$head"; main_head = "$mainHead"; worktree = $Worktree; cap_mb = $CapMb; poll_gauge_on = [bool](-not $NoPollGauge); geometry = [ordered]@{ resolution = $size; steps = [int]$fz.steps; seed = [int]$fz.seed }
                cores = $coreRecords; jobs = @($jobRecords); ledgers = @($ledgers) } | ConvertTo-Json -Depth 12 | Out-File "$log\legs.json" -Encoding utf8

    # ---- the A/B verdict, read now: every timed job is over (the checker's CPU use is in no timing) and Z-197's cap group runs only if both groups read green
    $abExit = $null
    if (-not $failed) {
        $env:PYTHONPATH = Join-Path $Worktree 'backend'
        python "$gs\bank_rule_check.py" --legs "$log\legs.json" --cap-mb $CapMb @priorArgs --receipts-dir (Join-Path $Worktree 'outputs\receipts') *> "$log\bank_rule_check.txt"
        $abExit = $LASTEXITCODE
        Remove-Item Env:PYTHONPATH -ErrorAction SilentlyContinue
        Get-Content "$log\bank_rule_check.txt" | Select-Object -Last 40
        "bank_rule_check exit $abExit (output: $log\bank_rule_check.txt)"
    }

    # ---- Z-197's cap group: the cache's cap judged on the receipts and on the disk, on this lease, after both A/B groups read green
    $capGroup = [ordered]@{ ran = $false; why = ''; cap_mb = $null; entry_bytes = $null; probe_exit = $null; probe_output = "$log\cap_group_probe.txt"; core_pid = $null; probe_receipt = $null; desktop_baseline_before = $null; desktop_baseline_after = $null }
    if ($capStatic) { $capGroup.why = $capStatic }
    elseif ($failed) { $capGroup.why = 'the session stopped before both A/B groups were complete' }
    elseif ($abExit -ne 0) { $capGroup.why = "the A/B judge did not read green (exit $abExit): the cap group does not run" }
    else {
        $firstWarm = @($jobRecords | Where-Object { $_.kind -eq 'warmup' }) | Select-Object -First 1
        $entryBytes = [int64]0
        if ($firstWarm -and $firstWarm.receipt -and (Test-Path $firstWarm.receipt)) {
            try { $entryBytes = [int64]((Get-Content $firstWarm.receipt -Raw | ConvertFrom-Json).result.staging.text_hidden_states.bytes) } catch { $entryBytes = [int64]0 }
        }
        if ($entryBytes -le 0) { $capGroup.why = 'the first warm-up receipt carries no staged-text size (result.staging.text_hidden_states.bytes): a cap cannot be chosen from a measurement' }
        else {
            $capMbText = [int][math]::Floor($CapEntries * $entryBytes / 1MB)
            $capGroup.cap_mb = $capMbText; $capGroup.entry_bytes = $entryBytes
            "=== core C (the cap group, Z-197): one entry is $entryBytes B; the gateway starts with ZETHUS_TEXT_CACHE_MB=$capMbText ($CapEntries entries)"
            $env:TEMP = Join-Path $root 'Temp\native_core'; $env:TMP = $env:TEMP; $env:TMPDIR = $env:TEMP
            New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null
            $core = Start-Process -FilePath "$bin\zethus-core.exe" -ArgumentList @('serve', '--backend', 'hip', '--plugin-dir', $bin) `
                -RedirectStandardOutput "$log\core_stdout_C.log" -RedirectStandardError "$log\core_stderr_C.log" -PassThru -WindowStyle Hidden
            $env:TEMP = Join-Path $root 'Temp'; $env:TMP = $env:TEMP; $env:TMPDIR = $env:TEMP
            "core pid $($core.Id) (C)"
            $capGroup.core_pid = $core.Id
            $ready = $false
            for ($i = 0; $i -lt 60; $i++) {
                Start-Sleep -Seconds 1
                if ($core.HasExited) { "core exited early: $($core.ExitCode)"; break }
                if ((Get-Content "$log\core_stdout_C.log" -ErrorAction SilentlyContinue | Select-String 'core_ready')) { $ready = $true; break }
            }
            if (-not $ready) { $capGroup.why = 'core C did not become ready'; Get-Content "$log\core_stderr_C.log" -Tail 10 }
            else {
                & $py "$gs\route_check.py" --model $model *> "$log\route_check_C.log"
                if ($LASTEXITCODE -ne 0) { $capGroup.why = "route check failed: the gateway would not choose hybrid for $model" }
                else {
                    $env:ZETHUS_PYTHON = $py
                    Remove-Item Env:ZETHUS_NATIVE_RESIDENT_BUDGET_MB -ErrorAction SilentlyContinue
                    $env:ZETHUS_TEXT_CACHE_MB = "$capMbText"
                    Set-Location $Worktree
                    Start-OwnGateway "$log\gateway_start_C.log"
                    $gwCode = $LASTEXITCODE
                    Remove-Item Env:ZETHUS_TEXT_CACHE_MB -ErrorAction SilentlyContinue
                    Get-Content "$log\gateway_start_C.log" | Select-Object -Last 3 | Out-Host
                    if ($gwCode -ne 0) { $capGroup.why = 'the gateway did not become healthy' }
                    else {
                        $capGroup.ran = $true
                        # the probe takes the cap from this one number, the gateway's own variable; the lease is this session's, named as its holder
                        $probeArgs = @('tools/ops/probe_text_cache_sweep.py', '--cap-mb', "$capMbText", '--holder', 'cursor', '--agent', 'Cursor', '--root', $Worktree, '--lease-root', $root,
                                       '--gateway', 'http://127.0.0.1:31100', '--model', $model, '--frames', '17', '--resolution', '256x192', '--steps', '8', '--timeout-s', "$TimeoutSec")
                        $env:PYTHONUNBUFFERED = '1'
                        $capGroup.desktop_baseline_before = Get-Baseline 'before_cap_sweep' $core.Id
                        & $py @probeArgs 2>&1 | ForEach-Object { $t = "$_"; Add-Content -Path "$log\cap_group_probe.txt" -Value $t -Encoding utf8; $t }
                        $capGroup.probe_exit = $LASTEXITCODE
                        $capGroup.desktop_baseline_after = Get-Baseline 'after_cap_sweep' $core.Id
                        $said = Select-String -Path "$log\cap_group_probe.txt" -Pattern '(\S+_z197_text_cache_sweep\.json)' -ErrorAction SilentlyContinue | Select-Object -Last 1
                        if ($said) { $capGroup.probe_receipt = $said.Matches[0].Groups[1].Value }
                        "cap group: the sweep probe exited $($capGroup.probe_exit) (output: $log\cap_group_probe.txt)"
                    }
                    [void](Stop-OwnGateway)
                    Copy-Item (Join-Path $Worktree 'backend\logs\backend-31100.log') "$log\gateway_C.log" -ErrorAction SilentlyContinue
                }
            }
            if ($core -and -not $core.HasExited) { Stop-Process -Id $core.Id -Force }
            Start-Sleep -Seconds $GapSec
        }
    }
    if (-not $capGroup.ran) { "cap group (Z-197) not run: $($capGroup.why)" }
    ($capGroup | ConvertTo-Json -Depth 4) | Out-File "$log\cap_group.json" -Encoding utf8
}
finally {
    "--- teardown"
    [void](Stop-OwnGateway)
    if ($core -and -not $core.HasExited) { Stop-Process -Id $core.Id -Force }
    Start-Sleep -Seconds 2
    Copy-Item (Join-Path $Worktree 'backend\logs\backend-31100.log') "$log\gateway_last.log" -ErrorAction SilentlyContinue
    foreach ($r in $jobRecords) { "receipt $($r.job): $($r.receipt)" }
    if ($KeepLease) { "lease kept for the window's next leg (-KeepLease); release it with: python $lease release --agent cursor"; python $lease status 2>&1 | Out-File "$log\lease_status_kept.txt" }
    else { python $lease release --agent cursor; python $lease status 2>&1 | Out-File "$log\lease_status_after.txt" }
    Remove-Item Env:ZETHUS_GPU_LEASE_HELD, Env:ZETHUS_CKPTS_DIR, Env:ZETHUS_NATIVE_RESIDENT_BUDGET_MB, Env:ZETHUS_POLL_GAUGE -ErrorAction SilentlyContinue
    "session done; failed=$failed; logs: $log"
}
# the A/B verdict was read inside the lease, after the last timed job; a session that stopped early still reads the legs it has (its exit stays 1)
# exit codes: the A/B judge's own when it is red; 13 when the A/B groups read green and the cap group ran and read red; 1 when the session stopped early; 0 otherwise
if (Test-Path "$log\legs.json") {
    if ($null -eq $abExit) {
        $env:PYTHONPATH = Join-Path $Worktree 'backend'
        python "$gs\bank_rule_check.py" --legs "$log\legs.json" --cap-mb $CapMb @priorArgs --receipts-dir (Join-Path $Worktree 'outputs\receipts') *> "$log\bank_rule_check.txt"
        $abExit = $LASTEXITCODE
        Remove-Item Env:PYTHONPATH -ErrorAction SilentlyContinue
        Get-Content "$log\bank_rule_check.txt" | Select-Object -Last 40
        "bank_rule_check exit $abExit (output: $log\bank_rule_check.txt)"
    }
    if ($failed) { exit 1 }
    if ($abExit -ne 0) { exit $abExit }
    if ($capGroup -and $capGroup.ran -and $capGroup.probe_exit -ne 0) { exit 13 }
    exit 0
}
if ($failed) { exit 1 }

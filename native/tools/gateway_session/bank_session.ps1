# One leased Z-188 session: the resident block bank, proven on a whole gateway job (5(b) of the row).
#
# lease -> HIP core -> 1 Hz memory sampler on the core -> route check -> gateway with the budget OFF -> jobs -> stop it ->
# gateway on the production DEFAULT budget -> jobs -> bank_check.py -> teardown.
#
# The bank's device-level proofs ran a block, a stage and the joint model. This runs the Z-094 workload (640x384, 17 frames, 8 steps,
# seed 424242, the product's own text pre-stage) through the gateway in each configuration, a warm-up and the measured jobs in each:
#
#   stream   ZETHUS_NATIVE_RESIDENT_BUDGET_MB=0     the gateway sends no budget; every pass streams every block, as every job ran before
#   bank     ZETHUS_NATIVE_RESIDENT_BUDGET_MB=<flat> the flat default (config.NATIVE_RESIDENT_BUDGET_MB, read here, not assumed), PINNED: since Z-330 the unset default is
#                                                    the geometry rule's own figure per job (15,273 MB at this workload) and this session proves the bank's mechanics at a stated figure
#
# The gateway reads the budget when it starts, so each configuration has its own gateway; the core is started once and serves both,
# and the core applies a budget to the next job only (settings are consumed at job start), so nothing carries over from one to the next.
# bank_check.py then holds the receipts, the runner's epoch-stamped console and the sampler's rows to the row's proof: latents byte-identical
# bank on or off, the results naming the bank, the memory bar, the bank on the card in the denoise and given back before the decode.
#
# Everything is released in the finally block; nothing here edits a repository file. Needs the ROCm interpreter (ZETHUS_PYTHON, default
# backend\.venv\Scripts\python.exe) and a built HIP core (native\tools\build.ps1 -Preset windows-msvc-hip-release); do not rebuild
# the HIP core while this runs (the exe is locked). The core must be the one main describes (core_freshness.py runs first, as in
# adapter_session.ps1, and -AllowStaleCore overrides it knowingly). A filed daemon job in Temp\gpu_jobs\pending stops the session before the
# lease: the queue decides who has the card (-IgnorePending overrides it). Roughly 8 minutes of card, most of it the first job's cold load.
#
# Where it runs. -RunRoot names the tree whose gateway, caches, outputs and logs the session uses (default: the tree this script is in).
# Use the MAIN checkout, as the Z-094 and Z-205 sessions did: the gateway's worker imports transformers, which imports flash_attn, which makes
# triton compile its hip_utils.c with MSVC at the first import, and that compile fails on this machine's headers (C against C++ templates in
# amd_hip_vector_types.h). Only the main checkout's Temp\triton-cache holds a build that works; a fresh worktree's first job dies in `cl`
# (found 2026-10-31 09:00, the first attempt of this very session). The lease comes from the shared checkout's gpu_lease.py either way, and
# the scripts, the sampler and the check run from the tree they are in; the receipts, job folders and logs land under the run root's
# outputs\ and Temp\ (the slice then copies the receipts it cites, force-added, as the Z-094 and Z-205 sessions' were).
#
#   bank_session.ps1 -Tag z188_bank -RunRoot <this tree>
param(
    [string]$Tag = "z188_bank",
    [string]$RunRoot = "",            # the tree whose gateway, caches, outputs and logs the session uses (see above; default: this script's own tree)
    [int]$Warmups = 1,                # jobs at the start of each configuration that are not measured: the cold file cache, the text pre-stage
    [int]$Measured = 2,
    [int]$GapSec = 6,                 # between jobs: the sampler needs a few quiet seconds after each job's end to see the memory come back
    [int]$IdleSec = 15,               # after the last job
    [string]$BinDir = "",             # the bin directory of the core build to serve (default: the shared checkout's HIP release set)
    [string]$CkptsDir = "",           # the checkpoint store (default: this tree's ckpts when it holds weights, else the shared checkout's)
    [string]$Reference = "",          # a receipt of an earlier streaming job of this workload whose latent bytes every job here must reproduce
                                      # (default: the Z-205 baseline's, whose digests are the Z-094 pass's too)
    [switch]$AllowStaleCore,
    [switch]$IgnorePending,
    [double]$MinFreeRamGb = 30,       # free host RAM the session needs before it takes the card
    [int]$TimeoutSec = 900,
    [int]$LeaseTtlMin = 40
)
$ErrorActionPreference = 'Continue'   # every step that matters is checked through its exit code
if ($RunRoot) { $root = (Resolve-Path $RunRoot).Path } else { $root = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path }
if (-not (Test-Path (Join-Path $root 'tools\ops\start_backend.ps1')) -or -not (Test-Path (Join-Path $root 'tools\ops\run_generation_test.py'))) {
    "no gateway launcher or generation runner under $root (-RunRoot)"; exit 2
}
Set-Location $root
$env:TEMP = Join-Path $root 'Temp'; $env:TMP = $env:TEMP; $env:TMPDIR = $env:TEMP     # scratch never goes to the system drive (AGENTS.md rule 2)
$log = Join-Path $root "Temp\gateway_session\$Tag"
New-Item -ItemType Directory -Force -Path $log | Out-Null
# The shared checkout: the one place the card's lease lives (tools\ops\gpu_lease.py keeps Temp\gpu.lock under ITS OWN tree) and the one HIP
# set the swarm's device work runs on. Run from the main checkout it is $root.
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
$modelFile = Join-Path $CkptsDir 'ltx_video\ltx_2_5\ltx-2.5-22b-distilled_diffusion_model_int8_convrot.safetensors'
if (-not (Test-Path $modelFile)) { "the int8 model is not in the checkpoint store ($modelFile); pass -CkptsDir"; exit 2 }

if (-not $Reference) { $Reference = Join-Path $root 'outputs\receipts\20261031-081531_z205_adapter_baseline_pass.json' }
if (Test-Path $Reference) { "reference receipt: $Reference" } else { "no reference receipt at ${Reference} - the jobs will be compared with each other only (pass -Reference)"; $Reference = '' }

$model = 'ltx-2.5-22b-distilled_diffusion_model_int8_convrot'
$prompt = 'a red bicycle rolling down a cobbled street at sunset, brass bell ringing twice, camera tracking alongside, warm rim light, fine dust in the air'

# The budget the product sends by default. The gateway reads it from the environment when it starts, so the environment is cleared here
# (a stale export would make both configurations the same one) and only the streaming gateway gets a value.
Remove-Item Env:ZETHUS_NATIVE_RESIDENT_BUDGET_MB -ErrorAction SilentlyContinue
$env:PYTHONPATH = Join-Path $root 'backend'
$defaultBudget = [int](& python -c "from app import config; print(config.NATIVE_RESIDENT_BUDGET_MB)" 2>$null)
Remove-Item Env:PYTHONPATH -ErrorAction SilentlyContinue
if ($defaultBudget -le 0) { "the production default budget read from backend\app\config.py is ${defaultBudget} (a bank of 0 MB is no bank): nothing to prove"; exit 2 }
"production default budget: $defaultBudget MB"

$pending = @(Get-ChildItem (Join-Path $mainRoot 'Temp\gpu_jobs\pending') -File -ErrorAction SilentlyContinue)
if ($pending.Count -gt 0 -and -not $IgnorePending) { "$($pending.Count) job(s) are filed for the card (first: $($pending[0].Name)); the queue decides who has it (or pass -IgnorePending, knowingly)"; exit 7 }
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
# host RAM: the int8 model and the text pre-stage live in it, and a machine out of RAM pages to the system drive, which is small and shared.
$freeRamGb = [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB, 1)
"free host RAM: $freeRamGb GB (the session wants at least $MinFreeRamGb)"
if ($freeRamGb -lt $MinFreeRamGb) { "not enough free host RAM; whoever holds it has to let go first (or lower -MinFreeRamGb, knowingly)"; exit 6 }
@{ tag = $Tag; default_budget_mb = $defaultBudget; warmups = $Warmups; measured = $Measured; reference = $Reference; head = (git -C $root rev-parse HEAD); ckpts = $CkptsDir
   core_freshness_exit = $freshExit; bin = $bin; free_ram_gb = $freeRamGb; started = (Get-Date -Format 'o') } | ConvertTo-Json | Out-File "$log\session_info.json"

python $lease status 2>&1 | Out-File "$log\lease_status_before.txt"
python $lease acquire --agent cursor --task "Z-188 resident bank job-level proof ($Tag)" --min-dedicated-mb 8000 --min-shared-mb 3200 --ttl $LeaseTtlMin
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

function Invoke-Runner([string]$jobTag, [string]$runLog) {
    # The runner's console, one epoch-millisecond stamp in front of every line the moment it arrives: where the POST returned is
    # where its timeline starts, and bank_check.py aligns the sampler's rows to it. PYTHONUNBUFFERED, or the lines arrive in one burst at exit.
    $env:PYTHONUNBUFFERED = '1'
    $writer = New-Object System.IO.StreamWriter($runLog, $false, (New-Object System.Text.UTF8Encoding($false)))
    $writer.AutoFlush = $true
    $exit = 1
    try {
        & $py tools/ops/run_generation_test.py --model $model --prompt $prompt --resolution 640x384 --frames 17 --steps 8 --seed 424242 `
            --timeout "$TimeoutSec" --expect-engine hybrid --tag $jobTag 2>&1 | ForEach-Object {
            $text = "$_"
            $writer.WriteLine(('{0} {1}' -f [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds(), $text))
            if ($text -match '^\s*(\[dispatch\]|--\s|receipt:|\[VERDICT|\[FAIL|\[vram_violation|\[cancel)') { Write-Host $text }
        }
        $exit = $LASTEXITCODE
    } finally { $writer.Dispose() }
    return $exit
}

$core = $null; $sampler = $null; $failed = $false
$legs = New-Object System.Collections.ArrayList
$configs = @(
    @{ name = 'stream'; budget = '0' },     # the gateway sends no budget: every pass streams every block
    @{ name = 'bank';   budget = "$defaultBudget" }    # the flat default, pinned (Z-330: unset is the rule's figure per job, which the check does not hold this session to)
)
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
    # once a second, the core's own dedicated and shared GPU memory: the bank is a ten-second feature of a job, and the runner's own
    # five-second samples cannot see the decode window at all
    $sampler = Start-Process -FilePath 'powershell' -PassThru -WindowStyle Hidden -ArgumentList @('-NoProfile', '-ExecutionPolicy', 'Bypass',
        '-File', "$PSScriptRoot\bank_sampler.ps1", '-ProcessId', "$($core.Id)", '-Out', "$log\core_samples.jsonl", '-Seconds', '3000')

    "--- route check (CPU, the repo's own routing against the live core)"
    & $py "$PSScriptRoot\route_check.py" *> "$log\route_check.log"
    $routeExit = $LASTEXITCODE
    Get-Content "$log\route_check.log" | Select-Object -Last 6
    if ($routeExit -ne 0) { "route check failed: the gateway would not choose hybrid"; $failed = $true; exit 1 }

    foreach ($cfg in $configs) {
        if ($failed) { break }
        if ($null -eq $cfg.budget) {
            Remove-Item Env:ZETHUS_NATIVE_RESIDENT_BUDGET_MB -ErrorAction SilentlyContinue
            "=== $($cfg.name): ZETHUS_NATIVE_RESIDENT_BUDGET_MB unset (the product default, $defaultBudget MB)"
        } else {
            $env:ZETHUS_NATIVE_RESIDENT_BUDGET_MB = $cfg.budget
            "=== $($cfg.name): ZETHUS_NATIVE_RESIDENT_BUDGET_MB=$($cfg.budget)"
        }
        if (-not (Start-Gateway $cfg.name)) { "gateway did not become healthy"; $failed = $true; break }
        $jobs = $Warmups + $Measured
        for ($i = 0; $i -lt $jobs; $i++) {
            $kind = if ($i -lt $Warmups) { 'warm-up' } else { 'measured' }
            $jobTag = "${Tag}_$($cfg.name)_$i"
            $runLog = "$log\run_$($cfg.name)_$i.log"
            "--- $($cfg.name) job $i ($kind): $jobTag"
            $legExit = Invoke-Runner $jobTag $runLog
            "runner exit: $legExit"
            $receipt = ''
            $line = Select-String -Path $runLog -Pattern '^\d+\s+\s*receipt:\s*(.+)$' -ErrorAction SilentlyContinue | Select-Object -Last 1
            if ($line) { $receipt = $line.Matches[0].Groups[1].Value.Trim() }
            [void]$legs.Add([ordered]@{ config = $cfg.name; index = $i; tag = $jobTag; receipt = $receipt; runlog = $runLog; exit = $legExit })
            if ($legExit -ne 0 -or -not $receipt) { "the runner did not end well: stopping here, the card is released"; $failed = $true; break }
            Start-Sleep -Seconds $GapSec
        }
        if (-not $failed -and $cfg.name -eq $configs[-1].name) { "idle $IdleSec s: the sampler watches the core give the bank back"; Start-Sleep -Seconds $IdleSec }
        [void](Stop-Gateway)
        Copy-Item (Join-Path $root 'backend\logs\backend-31100.log') "$log\gateway_$($cfg.name).log" -ErrorAction SilentlyContinue
    }
    Remove-Item Env:ZETHUS_NATIVE_RESIDENT_BUDGET_MB -ErrorAction SilentlyContinue

    if ($sampler -and -not $sampler.HasExited) { Stop-Process -Id $sampler.Id -Force }
    [ordered]@{ tag = $Tag; core_pid = $core.Id; budget_mb = $defaultBudget; warmups = $Warmups; legs = @($legs) } |
        ConvertTo-Json -Depth 6 | Out-File "$log\legs.json" -Encoding utf8
    if ($legs.Count -gt 0) {
        "--- bank_check (CPU)"
        $checkArgs = @("$PSScriptRoot\bank_check.py", '--legs', "$log\legs.json", '--samples', "$log\core_samples.jsonl", '--budget-mb', "$defaultBudget", '--warmups', "$Warmups",
                       '--receipts-dir', (Join-Path $root 'outputs\receipts'))
        if ($Reference) { $checkArgs += @('--reference', $Reference) }
        & $py @checkArgs *> "$log\bank_check.log"
        $checkExit = $LASTEXITCODE
        Get-Content "$log\bank_check.log" | Select-Object -Last 70
        "bank_check exit: $checkExit"
        if ($checkExit -ne 0) { $failed = $true }
    } else { "no job ran: bank_check not run"; $failed = $true }
}
finally {
    "--- teardown"
    [void](Stop-Gateway)
    if ($sampler -and -not $sampler.HasExited) { Stop-Process -Id $sampler.Id -Force }
    if ($core -and -not $core.HasExited) { Stop-Process -Id $core.Id -Force }
    Start-Sleep -Seconds 2
    Copy-Item (Join-Path $root 'backend\logs\backend-31100.log') "$log\gateway_last.log" -ErrorAction SilentlyContinue
    $shimLines = @(Select-String -Path "$log\gateway_*.log" -Pattern '\[rehearsal-shim\]' -ErrorAction SilentlyContinue).Count
    "rehearsal-shim lines in the gateway logs: $shimLines (an official run must show 0)"
    foreach ($leg in $legs) { "receipt $($leg.config) #$($leg.index): $($leg.receipt)" }
    python $lease release --agent cursor
    python $lease status 2>&1 | Out-File "$log\lease_status_after.txt"
    Remove-Item Env:ZETHUS_GPU_LEASE_HELD, Env:ZETHUS_CKPTS_DIR, Env:ZETHUS_NATIVE_RESIDENT_BUDGET_MB -ErrorAction SilentlyContinue
    "session done; failed=$failed; logs: $log"
}
if ($failed) { exit 1 }

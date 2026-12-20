<#
  Start (or restart) the Zethus gateway on :31100 with every scratch path pinned to this tree's Temp
  (AGENTS.md section 2: nothing lands on the system drive) and its log in backend\logs\.

  Rule 1 (one GPU process at a time): if a Zethus python process is already alive the script
  refuses to start unless -Restart is given, in which case it stops the whole tree first.
  Unrelated python processes (editor language servers, tools) are never touched.

  A restart would cut off a render in progress, and the studio may be in someone else's hands, so while
  the gateway reports a running job -Restart refuses; -Force restarts anyway (and cancels that job).

    powershell -File tools\ops\start_backend.ps1 -Restart
    powershell -File tools\ops\start_backend.ps1 -ResolveOnly   # print the interpreter chain's pick
    powershell -File tools\ops\start_backend.ps1 -AllowCpuOnly  # start a gateway that cannot render (no ROCm torch)

  The venv interpreter may be a TRAMPOLINE: the trampoline-style venv python.exe spawns the base interpreter
  with the same command line, so two same-command uvicorn processes (parent <tree>\backend\.venv\python.exe, child
  base python) are ONE logical server, not a duplicate - the port-owning child carries the venv's
  site-packages and its ROCm torch (proven 2026-10-30; the "CPU-only twin owns the port" reading was wrong).
  What this script refuses is a port owner OUTSIDE that chain, checked after the start.

  Interpreter chain (documented in backend\requirements.txt). The gateway is torch-free, but the worker
  subprocess needs a ROCm build of torch, so the script resolves the interpreter in this order:
    1. ZETHUS_PYTHON                     an interpreter you name (your ROCm build)
    2. backend\.venv\Scripts\python.exe  the repo-local venv, the fresh-clone default
    3. backend\.venv\bin\python          the same venv on POSIX
    4. python on PATH                    the system interpreter, accepted with a warning
  The repository ships no interpreter and no machine path. -ResolveOnly prints the chain's pick and exits
  without starting or stopping anything, which is how the chain is checked without touching the GPU.
#>
param(
    [switch]$Restart,
    [switch]$Force,
    [switch]$ResolveOnly,
    [switch]$AllowCpuOnly,
    [int]$Port = 31100,
    [int]$WaitSeconds = 120
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)          # this tree
# Z-264: nothing from the parent environment may leak into the stack. A PYTHONPATH left by another project's
# shell can put ITS site-packages ahead of the venv's, PYTHONHOME can move the stdlib, and a stale VIRTUAL_ENV
# names an environment that is not the one running. Scrubbed before the interpreter is resolved, so the pick
# and the process agree; tools/ops/probe_venv_isolation.py pins these four names.
foreach ($v in "PYTHONPATH","PYTHONHOME","VIRTUAL_ENV","PYTHONSTARTUP") { Remove-Item "Env:$v" -ErrorAction SilentlyContinue }
# Interpreter chain, exactly as documented in backend\requirements.txt and the header above:
#   1. ZETHUS_PYTHON                     an interpreter you name (your ROCm build)
#   2. backend\.venv\Scripts\python.exe  the repo-local venv, the fresh-clone default
#   3. backend\.venv\bin\python          the same venv on POSIX
#   4. python on PATH                    the system interpreter, accepted with a warning
# No interpreter path from this machine is baked in: a stock Windows python carries CPU-only torch, which
# starts the gateway but cannot render. The chain's pick is now probed for torch.version.hip before the
# start, and a build without ROCm is refused (pass -AllowCpuOnly to start it anyway) - see the note there.
# Readiness is judged on a live worker pid, because health serves "gpu" and "torch" from the worker's cached
# report and still answers status=ok after that worker has died.
$pyCandidates = @()
if ($env:ZETHUS_PYTHON) { $pyCandidates += $env:ZETHUS_PYTHON }
$pyCandidates += (Join-Path $root "backend\.venv\Scripts\python.exe")
$pyCandidates += (Join-Path $root "backend\.venv\bin\python")
$py = $pyCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $py) {
    $onPath = (Get-Command python -ErrorAction SilentlyContinue).Source
    if (-not $onPath) { throw "No Python found: create backend\.venv (docs/AGENT_REBUILD_BRIEF.md) or set ZETHUS_PYTHON" }
    Write-Warning "No backend\.venv found; using $onPath. It must carry a ROCm build of torch to render (docs/AGENT_REBUILD_BRIEF.md)."
    $py = $onPath
}
if (-not (Test-Path $py)) { throw "python not found at $py (set ZETHUS_PYTHON)" }
if ($ResolveOnly) { Write-Host "[resolve] $py"; exit 0 }

# The worker subprocess runs on THIS interpreter, and the engine needs a ROCm build of torch. A CPU-only
# wheel starts the gateway perfectly well and then dies inside describe_gpu with
# "AssertionError: Torch not compiled with CUDA enabled" - leaving a gateway that answers health while the
# engine is dead. Check the build before starting rather than discovering it in the log afterwards.
if (-not $AllowCpuOnly) {
    $hip = ""
    try { $hip = (& $py -c "import torch,sys; sys.stdout.write(getattr(torch.version,'hip','') or '')" 2>$null) } catch { }
    if (-not ($hip -and "$hip".Trim())) {
        throw ("the chosen interpreter has no ROCm torch (torch.version.hip is empty): $py`n" +
               "  the worker would crash at startup and the gateway would report ready with no engine.`n" +
               "  set ZETHUS_PYTHON to a ROCm build (docs/AGENT_REBUILD_BRIEF.md), or pass -AllowCpuOnly to start a`n" +
               "  gateway that cannot render.")
    }
    Write-Host "[torch] hip $("$hip".Trim())"
}

function Get-ZethusPython {
    Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
        Where-Object { $_.CommandLine -match 'uvicorn app\.main|multiprocessing\.spawn|app\.engine' }
}

$live = @(Get-ZethusPython)
if ($live.Count -gt 0) {
    if (-not $Restart) {
        $live | ForEach-Object { Write-Host "[rule 1] zethus python pid $($_.ProcessId) is running" }
        throw "Rule 1: a Zethus process is already alive; re-run with -Restart to stop it first"
    }
    if (-not $Force) {
        $busy = $null
        try { $busy = (Invoke-RestMethod "http://127.0.0.1:$Port/api/v1/system/health" -TimeoutSec 3).active_job_id } catch { }
        if ($busy) { throw "job $busy is running and a restart would cut it off; wait for it to finish, or add -Force to cancel it" }
    }
    # every Zethus python process is listed individually (launcher, gateway, worker), so no tree kill is needed
    $live | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
    Start-Sleep -Seconds 3
    if (@(Get-ZethusPython).Count -gt 0) { throw "Rule 1: could not stop the running Zethus processes" }
    Write-Host "[rule 1] stopped $($live.Count) Zethus python process(es)"
}

# A GPU-free stub or another server can already own the port; uvicorn would then fail to bind with a stack
# trace and the gateway would look "started" while the studio talks to the wrong process.
$occupied = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
if ($occupied) {
    $owner = Get-CimInstance Win32_Process -Filter "ProcessId=$($occupied.OwningProcess)" -ErrorAction SilentlyContinue
    $isZethus = $owner -and $owner.CommandLine -match 'uvicorn app\.main|multiprocessing\.spawn|app\.engine'
    if (-not $isZethus) {
        $what = if ($owner) { "pid $($owner.ProcessId) ($($owner.Name)): $($owner.CommandLine)" } else { "pid $($occupied.OwningProcess)" }
        throw "port $Port is already held by $what; stop it before starting the gateway (a GPU-free stub belongs on 31103/31110)"
    }
}

# scratch + caches on S: only
$T = Join-Path $root "Temp"
foreach ($d in "triton-cache", "inductor-cache", "miopen-db", "miopen-cache") { New-Item -ItemType Directory -Force -Path (Join-Path $T $d) | Out-Null }
$env:TEMP = $T; $env:TMP = $T; $env:TMPDIR = $T
$env:TRITON_CACHE_DIR = Join-Path $T "triton-cache"
$env:TORCHINDUCTOR_CACHE_DIR = Join-Path $T "inductor-cache"
$env:MIOPEN_USER_DB_PATH = Join-Path $T "miopen-db"
$env:MIOPEN_CUSTOM_CACHE_DIR = Join-Path $T "miopen-cache"
# Z-420: the FP8 kernel's own autotune JSON (default %USERPROFILE%\.triton\autotune\, the user's profile folder on the system drive); the kernel creates the folder when it saves.
$env:ZETHUS_FP8_TRITON_CACHE = Join-Path (Join-Path $T "triton-autotune") "fp8_w8a16_cache.json"
# Engine switches. The VRAM cap is deliberately NOT pinned here: the worker derives it from the installed
# card (min(installed - 2048, 85 %), owner msg-010 item 3 / Z-052). ZETHUS_VRAM_CAP_MB still overrides it.
if (-not $env:ZETHUS_HOLD_MARGIN_MB) { $env:ZETHUS_HOLD_MARGIN_MB = "2048" }
if (-not $env:ZETHUS_SERVE_STUDIO) { $env:ZETHUS_SERVE_STUDIO = "1" }
$env:ZETHUS_PORT = "$Port"
$env:PYTHONUNBUFFERED = "1"

$logDir = Join-Path $root "backend\logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$log = Join-Path $logDir "backend-$Port.log"
$inner = "`"$py`" -m uvicorn app.main:app --host 127.0.0.1 --port $Port --log-level info > `"$log`" 2>&1"
# cmd /c strips the first and last quote of a command that starts with one, so the whole thing is quoted once more
$null = Start-Process -FilePath "cmd.exe" -ArgumentList @("/c", "`"$inner`"") -WorkingDirectory (Join-Path $root "backend") -WindowStyle Hidden -PassThru
Write-Host "[start] gateway on http://127.0.0.1:$Port  log: $log"

$deadline = (Get-Date).AddSeconds($WaitSeconds)
while ((Get-Date) -lt $deadline) {
    try {
        $h = Invoke-RestMethod "http://127.0.0.1:$Port/api/v1/system/health" -TimeoutSec 3
        # Readiness is a LIVE WORKER, not status/gpu alone. Health serves "gpu" and "torch" from the worker's
        # cached report, so a gateway whose worker died at worker_ready (CPU-only torch, a bad ckpts path, an
        # OOM during load) still answers status=ok with the card's name filled in. Without the pid check this
        # script printed "[ready]" over a dead engine and the studio then failed on the first render.
        $wpid = $h.worker_pid
        $alive = $false
        if ($wpid) { $alive = [bool](Get-Process -Id $wpid -ErrorAction SilentlyContinue) }
        if ($h.status -eq "ok" -and $h.gpu -ne "unknown" -and $wpid -and $alive) {
            Write-Host "[ready] $($h.gpu) | torch $($h.torch) | hip $($h.rocm_hip) | worker pid $($h.worker_pid) | limits $($h.limits | ConvertTo-Json -Compress)"
            # Ownership audit: Windows lets a second server double-bind the same port silently, and health
            # can then be answered by the impostor (the dead-engine shape of 2026-10-30 00:52). The owner
            # must be this interpreter or its trampoline child; anything else fails the start.
            $ownerPid = (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue |
                         Select-Object -First 1).OwningProcess
            $op = if ($ownerPid) { Get-CimInstance Win32_Process -Filter "ProcessId=$ownerPid" -ErrorAction SilentlyContinue } else { $null }
            $mine = $false
            $known = $false
            if ($op -and $op.CommandLine -match 'uvicorn app\.main') {
                if ($op.ExecutablePath) {
                    if ($op.ExecutablePath -eq $py) { $mine = $true; $known = $true }
                    else {
                        $parent = Get-CimInstance Win32_Process -Filter "ProcessId=$($op.ParentProcessId)" -ErrorAction SilentlyContinue
                        if ($parent -and $parent.ExecutablePath -eq $py) { $mine = $true; $known = $true }
                    }
                }
            }
            if (-not $known) {
                Write-Warning ("port $Port is owned by pid $ownerPid ($($op.ExecutablePath)) - not verifiably the started" +
                               " interpreter chain ($py). Health may be answered by a foreign process; investigate before rendering.")
                exit 1
            }
            exit 0
        }
    } catch { }
    Start-Sleep -Seconds 2
}
Write-Host "[fail] gateway not healthy after $WaitSeconds s - last log lines:"
Get-Content $log -Tail 25 -ErrorAction SilentlyContinue
exit 1

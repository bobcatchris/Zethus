<#
  Start (or restart) the Zethus gateway on :31100 with every scratch path pinned to S:\Zethus\Temp
  (AGENTS.md section 2: nothing lands on the system drive) and its log in backend\logs\.

  Rule 1 (one GPU process at a time): if a Zethus python process is already alive the script
  refuses to start unless -Restart is given, in which case it stops the whole tree first.
  Unrelated python processes (editor language servers, tools) are never touched.

  A restart would cut off a render in progress, and the studio may be in someone else's hands, so while
  the gateway reports a running job -Restart refuses; -Force restarts anyway (and cancels that job).

    powershell -File tools\ops\start_backend.ps1 -Restart
#>
param(
    [switch]$Restart,
    [switch]$Force,
    [int]$Port = 31100,
    [int]$WaitSeconds = 120
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)          # S:\Zethus
$py = if ($env:ZETHUS_PYTHON) { $env:ZETHUS_PYTHON } else { "G:\1ai\Wan2GP\wan2gp-env\Scripts\python.exe" }
if (-not (Test-Path $py)) { throw "python not found at $py (set ZETHUS_PYTHON)" }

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

# scratch + caches on S: only
$T = Join-Path $root "Temp"
foreach ($d in "triton-cache", "inductor-cache", "miopen-db", "miopen-cache") { New-Item -ItemType Directory -Force -Path (Join-Path $T $d) | Out-Null }
$env:TEMP = $T; $env:TMP = $T; $env:TMPDIR = $T
$env:TRITON_CACHE_DIR = Join-Path $T "triton-cache"
$env:TORCHINDUCTOR_CACHE_DIR = Join-Path $T "inductor-cache"
$env:MIOPEN_USER_DB_PATH = Join-Path $T "miopen-db"
$env:MIOPEN_CUSTOM_CACHE_DIR = Join-Path $T "miopen-cache"
# engine switches (same defaults as backend\run-backend.bat)
if (-not $env:ZETHUS_VRAM_CAP_MB) { $env:ZETHUS_VRAM_CAP_MB = "21280" }
if (-not $env:ZETHUS_HOLD_MARGIN_MB) { $env:ZETHUS_HOLD_MARGIN_MB = "2048" }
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
        if ($h.status -eq "ok" -and $h.gpu -ne "unknown") {
            Write-Host "[ready] $($h.gpu) | torch $($h.torch) | hip $($h.rocm_hip) | worker pid $($h.worker_pid) | limits $($h.limits | ConvertTo-Json -Compress)"
            exit 0
        }
    } catch { }
    Start-Sleep -Seconds 2
}
Write-Host "[fail] gateway not healthy after $WaitSeconds s - last log lines:"
Get-Content $log -Tail 25 -ErrorAction SilentlyContinue
exit 1

# Stop the Zethus native core (Z-117), by PID only (Argon msg-122, R1): a graceful SHUTDOWN over
# its own client first, a process kill only as a last resort, then a check that the pipe is gone.
#
# R1: nobody stops a core by name. This script stops only PIDs it can prove are the caller's:
#   * -CorePid <n[,n]> - PIDs the caller names (the PID you started, under the lease you hold);
#   * otherwise the registry start_native_core.ps1 wrote at launch: Temp\native_core\<PipeBase>.pid.json.
# With neither, it REFUSES: it prints the cores it can see (pid, start time, path - a reading, not a
# stop) and the two ways to name one. Enumeration is never piped into a stop (msg-122 section 2: a
# name-based sweep is the leading suspect for the core that died in the 13:11 window).
#
#   powershell -File tools\ops\stop_native_core.ps1 [-PipeBase zethus-core] [-CorePid 1234] [-TimeoutSeconds 10] [-Force]
param(
    [string]$PipeBase = "zethus-core",
    [int[]]$CorePid = @(),
    [int]$TimeoutSeconds = 10,
    [switch]$Force
)
$ErrorActionPreference = "Stop"

$repo = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$registry = Join-Path $repo "Temp\native_core\$PipeBase.pid.json"

# --- name the targets: only PIDs the caller owns -----------------------------------------------------
$targets = @()
$fromRegistry = $false
if ($CorePid.Count -gt 0) {
    $targets = @($CorePid)
} elseif (Test-Path $registry) {
    $rec = Get-Content $registry -Raw | ConvertFrom-Json
    $targets = @([int]$rec.pid)
    $fromRegistry = $true
} else {
    $seen = @(Get-Process zethus-core -ErrorAction SilentlyContinue | ForEach-Object {
        "pid $($_.Id) started $($_.StartTime.ToString('s')) path $($_.Path)" })
    if ($seen.Count -eq 0) {
        Write-Host "[stop] no zethus-core process is running"
        exit 0
    }
    Write-Host "[stop] cores are running but none is named for stopping:`n  $($seen -join "`n  ")"
    throw "R1 (msg-122): stop by PID, never by name - pass -CorePid <the pid you started>, or start the core with start_native_core.ps1 (it records $PipeBase.pid.json). Nothing was stopped."
}

function Alive([int]$p) { return [bool](Get-Process -Id $p -ErrorAction SilentlyContinue) }
$targets = @($targets | Where-Object { Alive $_ })
if ($targets.Count -eq 0) {
    Write-Host "[stop] the named core pid(s) are not running"
    exit 0
}
Write-Host "[stop] target pid(s): $($targets -join ', ')$(if ($fromRegistry) { ' (from ' + $registry + ')' })"

# --- graceful SHUTDOWN through the core's own client (protocol, not a signal) -------------------------
# One line, tolerant: a native command writing to stderr must not abort the script under
# ErrorActionPreference=Stop, and "no channel" is a normal fallback to the process stop.
$code = "import sys; sys.path.insert(0, r'$repo\backend'); from app.engine.ipc import protocol as P; P.PIPE_BASE='$PipeBase'; from app.engine.ipc.native_client import ZethusCoreClient; c=ZethusCoreClient.connect(timeout_s=3.0); c.request_shutdown(); c.close(); print('SHUTDOWN_SENT')"
$savedEap = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
$out = & python -c $code 2>$null | Select-Object -Last 1
$ErrorActionPreference = $savedEap
if ($out -eq "SHUTDOWN_SENT") {
    Write-Host "[stop] graceful SHUTDOWN sent to pipe base '$PipeBase'"
} else {
    Write-Host "[stop] no graceful channel; falling back to a process stop"
}

$deadline = (Get-Date).AddSeconds($TimeoutSeconds)
while ((Get-Date) -lt $deadline) {
    if (@($targets | Where-Object { Alive $_ }).Count -eq 0) { break }
    Start-Sleep -Milliseconds 250
}

$left = @($targets | Where-Object { Alive $_ })
if ($left.Count -gt 0) {
    if (-not $Force) {
        throw "the named core pid(s) still alive after ${TimeoutSeconds}s (pids $($left -join ', ')); re-run with -Force to terminate those pids"
    }
    foreach ($p in $left) {
        Write-Host "[stop] -Force: terminating pid $p"
        Stop-Process -Id $p -Force -ErrorAction SilentlyContinue
    }
    Start-Sleep -Seconds 1
}
$left = @($targets | Where-Object { Alive $_ })
if ($left.Count -gt 0) { throw "the named core pid(s) refused to stop: $($left -join ', ')" }
if ($fromRegistry -and (Test-Path $registry)) { Remove-Item $registry -Force }
Write-Host "[stop] the named core is gone; pipe base '$PipeBase' is free"

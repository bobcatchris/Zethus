# Stop the Zethus native core (Z-117): a graceful SHUTDOWN over its own client first, a process
# kill only as a last resort, then a check that the pipes are gone.
#
#   powershell -File tools\ops\stop_native_core.ps1 [-PipeBase zethus-core] [-TimeoutSeconds 10] [-Force]
param(
    [string]$PipeBase = "zethus-core",
    [int]$TimeoutSeconds = 10,
    [switch]$Force
)
$ErrorActionPreference = "Stop"

$repo = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path

function CorePids {
    Get-Process zethus-core -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Id
}

$pids = @(CorePids)
if ($pids.Count -eq 0) {
    Write-Host "[stop] no zethus-core process is running"
    exit 0
}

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
    if (@(CorePids).Count -eq 0) { break }
    Start-Sleep -Milliseconds 250
}

$left = @(CorePids)
if ($left.Count -gt 0) {
    if (-not $Force) {
        throw "zethus-core still alive after ${TimeoutSeconds}s (pids $($left -join ', ')); re-run with -Force to terminate"
    }
    foreach ($p in $left) {
        Write-Host "[stop] -Force: terminating pid $p"
        Stop-Process -Id $p -Force -ErrorAction SilentlyContinue
    }
    Start-Sleep -Seconds 1
}
if (@(CorePids).Count -gt 0) { throw "zethus-core refused to stop" }
Write-Host "[stop] zethus-core is gone; pipe base '$PipeBase' is free"

<#
  Stop the Zethus engine: the gateway, the worker behind it and the launcher around them, and nothing else.

  This is the counterpart of start_backend.ps1 and uses the same process filter (Rule 1: one GPU process at a
  time), so unrelated python processes (editor language servers, other tools) are never touched. The desktop
  window runs it when it closes an engine it started itself; it is just as good by hand:

    powershell -File tools\ops\stop_backend.ps1

  Exit code 0 = no Zethus process is left, 1 = some survived the wait.
#>
param(
    [int]$WaitSeconds = 20
)
$ErrorActionPreference = "Stop"

function Get-ZethusPython {
    # keep this filter identical to the one in start_backend.ps1
    Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
        Where-Object { $_.CommandLine -match 'uvicorn app\.main|multiprocessing\.spawn|app\.engine' }
}

$live = @(Get-ZethusPython)
if ($live.Count -eq 0) {
    Write-Host "[stop] no Zethus process is running"
    exit 0
}
# every Zethus python process is listed individually (launcher, gateway, worker), so no tree kill is needed
$live | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }

$deadline = (Get-Date).AddSeconds($WaitSeconds)
while ((Get-Date) -lt $deadline) {
    if (@(Get-ZethusPython).Count -eq 0) {
        Write-Host "[stop] stopped $($live.Count) Zethus python process(es)"
        exit 0
    }
    Start-Sleep -Milliseconds 500
}
Write-Host "[fail] still running after $WaitSeconds s: $((@(Get-ZethusPython) | ForEach-Object { $_.ProcessId }) -join ', ')"
exit 1

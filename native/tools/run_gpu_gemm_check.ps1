<#
.SYNOPSIS
  Runs the device half of the backend plugin conformance suite (hip_gpu_test) under the hardware lease.

.DESCRIPTION
  Operating Law 1: one process on the GPU at a time. This script is the only supported way to run a native
  test that creates a HIP context. It

    1. builds the preset (no GPU involved) unless -NoBuild is given;
    2. asks tools/ops/gpu_lease.py for the status and stops, running nothing, unless the GPU is FREE;
    3. acquires the lease, recording this PowerShell process as the holder so that a crash leaves a stale
       lock (dead PID) and never a live one;
    4. runs hip_gpu_test.exe with ZETHUS_GPU_LEASE_HELD=1 as a child process, samples that process' dedicated
       and shared GPU memory while it runs, and kills it if it outlives -TimeoutMinutes;
    5. releases the lease in a finally block, whatever happened;
    6. writes a receipt to outputs/receipts/ describing the run that really took place.

  A refused lease is not a failure of the code under test: the script exits 3, writes no run receipt (the
  lease tool records the refusal itself) and the tests stay "built, not run".

  Exit codes: 0 all device tests passed; 1 a test failed or timed out; 2 build or setup problem;
  3 the GPU was not free and nothing ran; 77 every selected test skipped.

.PARAMETER Preset
  CMake preset that builds the HIP plugin and hip_gpu_test (default windows-msvc-hip-release).

.PARAMETER Filter
  Substring of suite.name forwarded to the test binary (for example "hip_device.gemm_transposes").

.PARAMETER NoBuild
  Skip the build step; the binaries must already exist.

.PARAMETER TimeoutMinutes
  The test process is killed after this long (default 15).

.PARAMETER StatusOnly
  Print the lease status and exit (0 free, 3 not free) without building, acquiring or running anything.

.PARAMETER DryRunWith
  Test the script itself: run this host-only test binary (one that never creates a device context, such as
  mock_backend_test.exe) through the same launch, sampling, log-parsing and receipt code, but with no lease
  taken and no GPU variable exported. The receipt goes to Temp/gemm_check/<stamp>/ and never to
  outputs/receipts/, and its verdict is prefixed DRYRUN. A GPU test binary refuses to run in this mode.
#>
[CmdletBinding()]
param(
    [string]$Preset = 'windows-msvc-hip-release',
    [string]$Filter = '',
    [string]$Agent = 'Agent-Native',
    [string]$Task = 'Z-054',
    [int]$TimeoutMinutes = 15,
    [string]$DryRunWith = '',
    [switch]$NoBuild,
    [switch]$StatusOnly
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$lease = Join-Path $repo 'tools\ops\gpu_lease.py'
$buildScript = Join-Path $PSScriptRoot 'build.ps1'
$binDir = Join-Path $repo "Temp\build\$Preset\bin"
$testExe = Join-Path $binDir 'hip_gpu_test.exe'
$pluginDll = Join-Path $binDir 'zethus_backend_hip.dll'

# Rule: nothing is written to the system drive.
$scratch = Join-Path $repo 'Temp\tmp'
New-Item -ItemType Directory -Force $scratch | Out-Null
$env:TEMP = $scratch
$env:TMP = $scratch
$env:TMPDIR = $scratch

function Invoke-Lease {
    param([string[]]$Arguments)
    # The tool's own output goes to the console; only the exit code is returned.
    & python $lease @Arguments | Out-Host
    return $LASTEXITCODE
}

if ($StatusOnly) {
    exit (Invoke-Lease @('status'))
}

$dryRun = [bool]$DryRunWith
if ($dryRun) {
    # The dry run exists to test this script, never to reach a GPU: only a binary that is not a GPU test,
    # and that is not the device test under another name, is accepted.
    if (-not (Test-Path $DryRunWith)) {
        Write-Host "[gpu-check] -DryRunWith: $DryRunWith does not exist" -ForegroundColor Red
        exit 2
    }
    $testExe = (Resolve-Path $DryRunWith).Path
    if ((Split-Path $testExe -Leaf) -match 'gpu|cuda|hip_device') {
        Write-Host '[gpu-check] -DryRunWith refuses a device test binary; run it without -DryRunWith so the lease is taken.' -ForegroundColor Red
        exit 2
    }
    $binDir = Split-Path $testExe -Parent
    $NoBuild = [System.Management.Automation.SwitchParameter]$true
    Write-Host "[gpu-check] DRY RUN against ${testExe}: no lease, no GPU variable"
}

# ---- 1. build (touches no GPU) ---------------------------------------------------------------------------
if (-not $NoBuild) {
    # Only the device test and what it depends on (the HIP plugin and the host libraries): an unrelated target
    # that is mid-edit elsewhere in native/ must not cost the lease window.
    $buildTarget = [System.IO.Path]::GetFileNameWithoutExtension($testExe)
    Write-Host "[gpu-check] building preset $Preset (target $buildTarget)"
    & pwsh -NoProfile -ExecutionPolicy Bypass -File $buildScript -Preset $Preset -Target $buildTarget
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[gpu-check] the build failed ($LASTEXITCODE); nothing was run" -ForegroundColor Red
        exit 2
    }
}
$required = if ($dryRun) { @($testExe) } else { @($testExe, $pluginDll) }
foreach ($path in $required) {
    if (-not (Test-Path $path)) {
        Write-Host "[gpu-check] missing $path (build the $Preset preset first); nothing was run" -ForegroundColor Red
        exit 2
    }
}

# ---- 2. the lease ----------------------------------------------------------------------------------------
if (-not $dryRun) {
    Write-Host '[gpu-check] lease status:'
    $status = Invoke-Lease @('status')
    if ($status -ne 0) {
        Write-Host '[gpu-check] the GPU is not free; no GPU process was started. The device tests are built but NOT RUN.' -ForegroundColor Yellow
        exit 3
    }
    $acquired = Invoke-Lease @('acquire', '--agent', $Agent, '--app', 'zethus-gemm-check', '--task', $Task, '--pid', "$PID")
    if ($acquired -ne 0) {
        Write-Host '[gpu-check] the lease was refused; no GPU process was started.' -ForegroundColor Yellow
        exit 3
    }
}

# ---- 3. the run, always followed by the release ----------------------------------------------------------
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$runDir = Join-Path $repo "Temp\gemm_check\$stamp"
New-Item -ItemType Directory -Force $runDir | Out-Null
$exeName = [System.IO.Path]::GetFileNameWithoutExtension($testExe)
$stdoutLog = Join-Path $runDir "$exeName.log"
$stderrLog = Join-Path $runDir "$exeName.err.log"
$releasedWith = $null

$exitCode = 1
$timedOut = $false
$startedAt = Get-Date
$peakDedicatedMb = $null
$peakSharedMb = $null
$samples = 0

function Get-ProcessGpuMemoryMb {
    param([int]$ProcessId)
    $pattern = "pid_${ProcessId}_*"
    $result = @{ dedicated = $null; shared = $null }
    foreach ($kind in @('Dedicated', 'Shared')) {
        try {
            $counter = Get-Counter -Counter "\GPU Process Memory($pattern)\$kind Usage" -ErrorAction Stop
            $sum = 0.0
            foreach ($sample in $counter.CounterSamples) { $sum += [double]$sample.CookedValue }
            $result[$kind.ToLower()] = [math]::Round($sum / 1MB, 1)
        } catch {
            # The process may not have created a GPU context yet (or any more); that is not an error.
        }
    }
    return $result
}

try {
    if (-not $dryRun) { $env:ZETHUS_GPU_LEASE_HELD = '1' }
    $argumentList = @()
    if ($Filter) { $argumentList += $Filter }
    Write-Host "[gpu-check] running $exeName$(if ($Filter) { " ($Filter)" })$(if ($dryRun) { ' (dry run)' } else { ' under the lease' })"

    $startArgs = @{
        FilePath               = $testExe
        WorkingDirectory       = $binDir
        NoNewWindow            = $true
        PassThru               = $true
        RedirectStandardOutput = $stdoutLog
        RedirectStandardError  = $stderrLog
    }
    if ($argumentList.Count -gt 0) { $startArgs['ArgumentList'] = $argumentList }
    $proc = Start-Process @startArgs
    # Windows PowerShell 5.1 (`powershell -File ...`) drops the child's exit code unless the process handle was
    # opened while the child ran; without it ExitCode is $null and a passing run would be stamped FAIL.
    $null = $proc.Handle
    $deadline = $startedAt.AddMinutes($TimeoutMinutes)

    while (-not $proc.HasExited) {
        if ((Get-Date) -gt $deadline) {
            $timedOut = $true
            Write-Host "[gpu-check] the test outlived $TimeoutMinutes minutes; killing it" -ForegroundColor Red
            # Process.Kill($true) (whole tree) exists on PowerShell 7 only; taskkill /T does the same on both.
            try { & taskkill.exe /PID $proc.Id /T /F 2>&1 | Out-Null } catch { }
            try { if (-not $proc.HasExited) { $proc.Kill() } } catch { }
            break
        }
        $mem = Get-ProcessGpuMemoryMb -ProcessId $proc.Id
        if ($null -ne $mem.dedicated -or $null -ne $mem.shared) {
            $samples++
            if ($null -ne $mem.dedicated -and ($null -eq $peakDedicatedMb -or $mem.dedicated -gt $peakDedicatedMb)) { $peakDedicatedMb = $mem.dedicated }
            if ($null -ne $mem.shared -and ($null -eq $peakSharedMb -or $mem.shared -gt $peakSharedMb)) { $peakSharedMb = $mem.shared }
        }
        Start-Sleep -Milliseconds 500
    }
    $proc.WaitForExit()
    $proc.Refresh()
    # An exit code that could not be read is reported as such; it is never guessed into a pass or a fail.
    $exitCode = if ($timedOut) { 1 } elseif ($null -eq $proc.ExitCode) { -1 } else { $proc.ExitCode }
} finally {
    Remove-Item Env:ZETHUS_GPU_LEASE_HELD -ErrorAction SilentlyContinue
    if (-not $dryRun) {
        $releasedWith = Invoke-Lease @('release', '--agent', $Agent)
        if ($releasedWith -ne 0) {
            Write-Host "[gpu-check] WARNING: releasing the lease returned $releasedWith; check Temp/gpu.lock" -ForegroundColor Red
        }
    }
}

# ---- 4. what happened ------------------------------------------------------------------------------------
$stdoutText = if (Test-Path $stdoutLog) { Get-Content $stdoutLog -Raw } else { '' }
$summaryLine = ($stdoutText -split "`r?`n" | Where-Object { $_ -match '^\d+ tests? run,' } | Select-Object -Last 1)
$run = 0; $failed = 0; $skipped = 0
if ($summaryLine -match '^(\d+) tests? run, (\d+) failed, (\d+) skipped') {
    $run = [int]$Matches[1]; $failed = [int]$Matches[2]; $skipped = [int]$Matches[3]
}
$failedNames = @($stdoutText -split "`r?`n" | Where-Object { $_ -match '^\[ FAILED \]' })

$commit = (& git -C $repo rev-parse HEAD 2>$null)
$dirty = [bool](& git -C $repo status --porcelain -- native backend/app/kernels/src CMakeLists.txt CMakePresets.json 2>$null)
function Get-Hash { param([string]$Path) if (Test-Path $Path) { (Get-FileHash -Algorithm SHA256 $Path).Hash.ToLower() } else { $null } }

$verdict = if ($timedOut) { 'TIMEOUT' }
           elseif ($exitCode -eq -1) { 'UNKNOWN' }
           elseif ($exitCode -eq 0 -and $failed -eq 0 -and $run -gt 0) { 'PASS' }
           elseif ($exitCode -eq 77) { 'SKIPPED' }
           else { 'FAIL' }
$baseVerdict = $verdict
if ($dryRun) { $verdict = "DRYRUN-$verdict" }

$receipt = [ordered]@{
    schema            = 'zethus.native.gpu_gemm_check.v1'
    dry_run           = $dryRun
    task              = $Task
    agent             = $Agent
    verdict           = $verdict
    started_at        = $startedAt.ToString('o')
    duration_seconds  = [math]::Round(((Get-Date) - $startedAt).TotalSeconds, 1)
    preset            = $Preset
    filter            = $Filter
    commit            = $commit
    native_sources_modified_since_commit = $dirty
    test_binary       = @{ path = $testExe; sha256 = (Get-Hash $testExe) }
    plugin_binary     = @{ path = $pluginDll; sha256 = $(if ($dryRun) { $null } else { Get-Hash $pluginDll }) }
    exit_code         = $exitCode
    tests_run         = $run
    tests_failed      = $failed
    tests_skipped     = $skipped
    failed_tests      = $failedNames
    gpu_memory_of_test_process = @{
        samples          = $samples
        peak_dedicated_mb = $peakDedicatedMb
        peak_shared_mb    = $peakSharedMb
        shared_floor_mb   = 256
        note              = 'Windows books pinned host memory as shared GPU memory; the project judges the spill above a 256 MiB floor (AGENTS.md rule 4). A peak_shared_mb above the floor needs a look.'
    }
    log               = $stdoutLog
    error_log         = $stderrLog
    lease_released    = $(if ($dryRun) { $null } else { ($releasedWith -eq 0) })
}
# A dry run never writes into outputs/receipts/: that directory holds evidence about the GPU.
$receiptDir = if ($dryRun) { $runDir } else { Join-Path $repo 'outputs\receipts' }
New-Item -ItemType Directory -Force $receiptDir | Out-Null
$receiptPath = Join-Path $receiptDir $(if ($dryRun) { 'dryrun_receipt.json' } else { "native_gpu_gemm_check_$stamp.json" })
# UTF-8 without a byte-order mark on both shells: Windows PowerShell 5.1's `-Encoding UTF8` writes a BOM,
# which Python's json module refuses.
[System.IO.File]::WriteAllText($receiptPath, (($receipt | ConvertTo-Json -Depth 6) + "`n"), (New-Object System.Text.UTF8Encoding($false)))

Write-Host ''
Write-Host "[gpu-check] ${verdict}: $run run, $failed failed, $skipped skipped (exit $exitCode)"
if ($null -ne $peakDedicatedMb -or $null -ne $peakSharedMb) {
    Write-Host "[gpu-check] test process GPU memory peak: dedicated $peakDedicatedMb MB, shared $peakSharedMb MB"
}
foreach ($name in $failedNames) { Write-Host "[gpu-check]   $name" -ForegroundColor Red }
Write-Host "[gpu-check] log:     $stdoutLog"
Write-Host "[gpu-check] receipt: $receiptPath"

switch ($baseVerdict) {
    'PASS' { exit 0 }
    'SKIPPED' { exit 77 }
    default { exit 1 }
}

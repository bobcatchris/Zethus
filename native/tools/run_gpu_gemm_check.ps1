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
  3 the GPU was not free and nothing ran; 4 the tests passed but the process' shared GPU memory peaked above the
  256 MiB floor (AGENTS.md rule 4: that is a bug to fix, not a pass); 77 every selected test skipped.

.PARAMETER Preset
  CMake preset that builds the HIP plugin and hip_gpu_test (default windows-msvc-hip-release).

.PARAMETER Test
  The device test binary to run (default hip_gpu_test, the plugin conformance suite). ltx25_block_hip_test is the
  checkpoint block on the GPU against the engine's golden tensors. Every device test is a CTest target of the same
  preset and carries the label "gpu"; one invocation of this script runs one of them under one lease.

.PARAMETER MinDedicatedMb
  Forwarded to the lease tool's status and acquire as --min-dedicated-mb when above zero. The display compositor
  alone holds about 2.1 GB of dedicated memory on this machine, which the lease tool's default idle threshold
  (2048 MB) reads as busy; a run that needs the device while only the compositor holds memory passes a higher
  threshold, and the receipt records the one used. The lease tool still refuses when any other process holds the
  device or a lock exists.

.PARAMETER MinSharedMb
  Forwarded to the lease tool as --min-shared-mb when above zero: shared GPU memory above which another process
  counts as a holder. A desktop browser can hold gigabytes of shared memory that is ordinary system RAM, not
  spill; the dispatch for a run may raise this bar, and the receipt records the one used.

.PARAMETER Filter
  Substring of suite.name forwarded to the test binary (for example "hip_device.gemm_transposes").

.PARAMETER NoBuild
  Skip the build step; the binaries must already exist.

.PARAMETER TimeoutMinutes
  The test process is killed after this long (default 15).

.PARAMETER SampleMs
  Pause between two samples of the test process' dedicated and shared GPU memory (default 100). Every sample is
  written to gpu_memory_timeline.csv in the run directory and the receipt records the peak, when it happened and how
  many samples were above the floor. A pinned host copy of a large buffer shows up in the shared figure only while the
  copy lasts, so a sparse sampler can miss it: a clean peak from a slow sampler proves little.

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
    [string]$Test = 'hip_gpu_test',
    [int]$MinDedicatedMb = 0,
    [int]$MinSharedMb = 0,
    [int]$TimeoutMinutes = 15,
    [int]$SampleMs = 100,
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
$testExe = Join-Path $binDir "$Test.exe"
$pluginDll = Join-Path $binDir 'zethus_backend_hip.dll'
$leaseThreshold = @()
if ($MinDedicatedMb -gt 0) { $leaseThreshold += @('--min-dedicated-mb', "$MinDedicatedMb") }
if ($MinSharedMb -gt 0) { $leaseThreshold += @('--min-shared-mb', "$MinSharedMb") }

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
    exit (Invoke-Lease (@('status') + $leaseThreshold))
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
    if ((Split-Path $testExe -Leaf) -match 'gpu|cuda|hip') {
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
    $status = Invoke-Lease (@('status') + $leaseThreshold)
    if ($status -ne 0) {
        Write-Host '[gpu-check] the GPU is not free; no GPU process was started. The device tests are built but NOT RUN.' -ForegroundColor Yellow
        exit 3
    }
    $acquired = Invoke-Lease (@('acquire', '--agent', $Agent, '--app', 'zethus-gemm-check', '--task', $Task, '--pid', "$PID") + $leaseThreshold)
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
$peakSharedAt = $null
$samples = 0
$samplesAboveFloor = 0
$sharedFloorMb = 256
$timeline = New-Object System.Collections.Generic.List[string]
$timeline.Add('seconds,dedicated_mb,shared_mb')

# The per-process GPU memory counters are read through the .NET performance counter objects: a read costs well under a
# millisecond, where Get-Counter takes a second per call and would blind the sampler to anything shorter than that.
# The instance list is refreshed once a second (or on every sample while the process has no GPU instance yet).
$gpuCategory = $null
try { $gpuCategory = New-Object System.Diagnostics.PerformanceCounterCategory('GPU Process Memory') } catch { $gpuCategory = $null }
$gpuCounters = @{}
$gpuInstances = @()
$gpuInstanceReads = 0

function Get-ProcessGpuMemoryFast {
    param([int]$ProcessId)
    if ($null -eq $script:gpuCategory) { return $null }
    try {
        $prefix = "pid_${ProcessId}_"
        if ($script:gpuInstances.Count -eq 0 -or ($script:gpuInstanceReads % [math]::Max(1, [int](1000 / [math]::Max(1, $SampleMs)))) -eq 0) {
            $script:gpuInstances = @($script:gpuCategory.GetInstanceNames() | Where-Object { $_.StartsWith($prefix) })
        }
        $script:gpuInstanceReads++
        if ($script:gpuInstances.Count -eq 0) { return @{ dedicated = $null; shared = $null } }
        $dedicated = 0.0
        $shared = 0.0
        foreach ($instance in $script:gpuInstances) {
            if (-not $script:gpuCounters.ContainsKey($instance)) {
                $script:gpuCounters[$instance] = @{
                    dedicated = New-Object System.Diagnostics.PerformanceCounter('GPU Process Memory', 'Dedicated Usage', $instance, $true)
                    shared    = New-Object System.Diagnostics.PerformanceCounter('GPU Process Memory', 'Shared Usage', $instance, $true)
                }
            }
            try {
                $dedicated += [double]$script:gpuCounters[$instance].dedicated.NextValue()
                $shared += [double]$script:gpuCounters[$instance].shared.NextValue()
            } catch {
                # The instance went away between the listing and the read (the process is ending): drop it.
                $script:gpuCounters.Remove($instance)
                $script:gpuInstances = @()
            }
        }
        return @{ dedicated = [math]::Round($dedicated / 1MB, 1); shared = [math]::Round($shared / 1MB, 1) }
    } catch {
        return $null
    }
}

function Get-ProcessGpuMemoryMb {
    param([int]$ProcessId)
    $fast = Get-ProcessGpuMemoryFast -ProcessId $ProcessId
    if ($null -ne $fast) { return $fast }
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

# A shell may hide the GPU from every HIP program as a guard: HIP_VISIBLE_DEVICES=-1 (and CUDA_VISIBLE_DEVICES=-1,
# which the HIP runtime honours too) makes hipGetDeviceCount report "no device". Holding the lease is the
# authorization to use the device, so the test child runs without these variables; the values this script was started
# with are put back afterwards and are recorded in the receipt.
$deviceFilterNames = @('HIP_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'GPU_DEVICE_ORDINAL')
$inheritedFilters = [ordered]@{}
foreach ($name in $deviceFilterNames) {
    $value = [Environment]::GetEnvironmentVariable($name, 'Process')
    if ($null -ne $value) { $inheritedFilters[$name] = $value }
}

try {
    if (-not $dryRun) {
        $env:ZETHUS_GPU_LEASE_HELD = '1'
        foreach ($name in $inheritedFilters.Keys) {
            Write-Host "[gpu-check] $name='$($inheritedFilters[$name])' was inherited; it is cleared for the test process while the lease is held"
            # Remove-Item really unsets the variable. SetEnvironmentVariable($name, $null, ...) does not: PowerShell
            # turns the $null into "", and an empty HIP_VISIBLE_DEVICES / CUDA_VISIBLE_DEVICES hides every device.
            Remove-Item "Env:$name" -ErrorAction SilentlyContinue
        }
    }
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
            $at = [math]::Round(((Get-Date) - $startedAt).TotalSeconds, 2)
            if ($null -ne $mem.dedicated -and ($null -eq $peakDedicatedMb -or $mem.dedicated -gt $peakDedicatedMb)) { $peakDedicatedMb = $mem.dedicated }
            if ($null -ne $mem.shared -and ($null -eq $peakSharedMb -or $mem.shared -gt $peakSharedMb)) {
                $peakSharedMb = $mem.shared
                $peakSharedAt = $at
            }
            if ($null -ne $mem.shared -and $mem.shared -gt $sharedFloorMb) { $samplesAboveFloor++ }
            $timeline.Add("$at,$($mem.dedicated),$($mem.shared)")
        }
        Start-Sleep -Milliseconds $SampleMs
    }
    $proc.WaitForExit()
    $proc.Refresh()
    # An exit code that could not be read is reported as such; it is never guessed into a pass or a fail.
    $exitCode = if ($timedOut) { 1 } elseif ($null -eq $proc.ExitCode) { -1 } else { $proc.ExitCode }
} finally {
    foreach ($pair in $gpuCounters.Values) { try { $pair.dedicated.Dispose(); $pair.shared.Dispose() } catch { } }
    Remove-Item Env:ZETHUS_GPU_LEASE_HELD -ErrorAction SilentlyContinue
    if (-not $dryRun) {
        foreach ($name in $inheritedFilters.Keys) { [Environment]::SetEnvironmentVariable($name, $inheritedFilters[$name], 'Process') }
    }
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
function Get-Hash {
    # .NET, not Get-FileHash: a Windows PowerShell started from PowerShell 7 (an agent harness, Start-Process) loads PowerShell 7's module path, whose Utility module has no
    # Get-FileHash (the Z-267 window lost its record to it). $null for a file that is not there.
    param([string]$Path)
    if (-not (Test-Path -LiteralPath $Path)) { return $null }
    $sha = [System.Security.Cryptography.SHA256]::Create()
    try {
        $stream = [System.IO.File]::OpenRead($Path)
        try { return ([BitConverter]::ToString($sha.ComputeHash($stream)) -replace '-', '').ToLower() } finally { $stream.Dispose() }
    } finally { $sha.Dispose() }
}

# Binary-vs-sources staleness: $dirty is read at run time, so a binary built from a dirty tree reads clean
# the moment that tree is committed - the receipt would then claim an attribution it cannot support (the
# hole Agent-Perf flagged 2026-10-31 01:08). An incremental build that skips the relink leaves the same
# stale binary behind. The binary must be newer than every tracked *compile input* in the scope the dirty
# check watches; if it is not, the attribution flag goes true so the gate refuses, and the sub-fields say
# which file decided. Conservative bias is correct here: a rebuild is cheap, a dishonest receipt is not.
#
# Only what a build actually compiles counts. The first version of this check scanned every tracked file
# under native/, so a .ps1 tool or a test fixture newer than the binary read as "stale" - it reported
# native/tools/run_gpu_gemm_check.ps1 itself on the run that introduced it, which would have refused every
# receipt from then on. The plugin is checked the same way: a stale zethus_backend_hip.dll measures the
# kernels of some earlier commit just as surely as a stale test executable measures an earlier host build.
$compileExtensions = @('.c', '.cc', '.cpp', '.cxx', '.h', '.hh', '.hpp', '.hxx', '.inl', '.ipp', '.cmake')
$binaryMtime = (Get-Item $testExe).LastWriteTimeUtc
$pluginMtime = $(if (Test-Path $pluginDll) { (Get-Item $pluginDll).LastWriteTimeUtc } else { $null })
$newestSourcePath = $null
$newestSourceMtime = [datetime]::MinValue
foreach ($trackedFile in (& git -C $repo ls-files -- native backend/app/kernels/src CMakeLists.txt CMakePresets.json)) {
    $extension = [System.IO.Path]::GetExtension($trackedFile).ToLowerInvariant()
    $isCompileInput = ($compileExtensions -contains $extension) -or ([System.IO.Path]::GetFileName($trackedFile) -eq 'CMakeLists.txt')
    if (-not $isCompileInput) { continue }
    $fullPath = Join-Path $repo $trackedFile
    if (-not (Test-Path $fullPath)) { continue }
    $mtime = [System.IO.File]::GetLastWriteTimeUtc($fullPath)
    if ($mtime -gt $newestSourceMtime) { $newestSourceMtime = $mtime; $newestSourcePath = $trackedFile }
}
$binaryStale = ($newestSourceMtime -gt $binaryMtime)
$pluginStale = ($null -ne $pluginMtime -and $newestSourceMtime -gt $pluginMtime)

$sharedOverFloorMb = if ($null -ne $peakSharedMb) { [math]::Round([math]::Max(0.0, $peakSharedMb - $sharedFloorMb), 1) } else { $null }
$memoryVerdict = if ($null -eq $peakSharedMb) { 'not_sampled' } elseif ($peakSharedMb -gt $sharedFloorMb) { 'over_floor' } else { 'within_floor' }
$timelinePath = Join-Path $runDir 'gpu_memory_timeline.csv'
[System.IO.File]::WriteAllText($timelinePath, (($timeline -join "`n") + "`n"), (New-Object System.Text.UTF8Encoding($false)))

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
    test              = $Test
    lease_min_dedicated_mb = $(if ($MinDedicatedMb -gt 0) { $MinDedicatedMb } else { $null })
    lease_min_shared_mb = $(if ($MinSharedMb -gt 0) { $MinSharedMb } else { $null })
    device_filters_inherited_and_cleared = $(if ($dryRun) { $null } else { $inheritedFilters })
    commit            = $commit
    native_sources_modified_since_commit = ($dirty -or $binaryStale -or $pluginStale)
    native_binary_older_than_sources = $binaryStale
    native_plugin_older_than_sources = $pluginStale
    attribution_newest_source = $(if ($binaryStale -or $pluginStale) { @{ path = $newestSourcePath; mtime_utc = $newestSourceMtime.ToString('o') } } else { $null })
    test_binary       = @{ path = $testExe; sha256 = (Get-Hash $testExe); mtime_utc = $binaryMtime.ToString('o') }
    plugin_binary     = @{ path = $pluginDll; sha256 = $(if ($dryRun) { $null } else { Get-Hash $pluginDll }); mtime_utc = $(if ($null -ne $pluginMtime) { $pluginMtime.ToString('o') } else { $null }) }
    exit_code         = $exitCode
    tests_run         = $run
    tests_failed      = $failed
    tests_skipped     = $skipped
    failed_tests      = $failedNames
    gpu_memory_of_test_process = [ordered]@{
        sample_interval_ms = $SampleMs
        samples          = $samples
        peak_dedicated_mb = $peakDedicatedMb
        peak_shared_mb    = $peakSharedMb
        peak_shared_at_seconds = $peakSharedAt
        shared_floor_mb   = $sharedFloorMb
        shared_over_floor_mb = $sharedOverFloorMb
        samples_above_floor = $samplesAboveFloor
        memory_verdict    = $memoryVerdict
        timeline_csv      = $timelinePath
        note              = 'Windows books pinned host memory as shared GPU memory; the project judges the spill above a 256 MiB floor (AGENTS.md rule 4). The native processes hold no pinned host memory of their own, so every megabyte above the floor is a finding. A sample every sample_interval_ms: a copy shorter than that can still be missed.'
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
    Write-Host "[gpu-check] test process GPU memory peak: dedicated $peakDedicatedMb MB, shared $peakSharedMb MB (every ${SampleMs} ms, $samples samples; timeline: $timelinePath)"
}
if ($memoryVerdict -eq 'over_floor') {
    Write-Host "[gpu-check] SHARED GPU MEMORY ABOVE THE FLOOR: peak $peakSharedMb MB at $peakSharedAt s is $sharedOverFloorMb MB over the $sharedFloorMb MB floor, in $samplesAboveFloor of $samples samples (AGENTS.md rule 4: a bug, not a tuning knob)" -ForegroundColor Red
}
foreach ($name in $failedNames) { Write-Host "[gpu-check]   $name" -ForegroundColor Red }
Write-Host "[gpu-check] log:     $stdoutLog"
Write-Host "[gpu-check] receipt: $receiptPath"

switch ($baseVerdict) {
    'PASS' { if ($memoryVerdict -eq 'over_floor') { exit 4 } else { exit 0 } }
    'SKIPPED' { exit 77 }
    default { exit 1 }
}

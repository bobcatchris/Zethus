# Start the whole Zethus stack in one window: the native core, then the gateway and the Studio. (Z-366, Argon msg-186)
#
# Why this file exists: backend\run-backend.bat starts the gateway and nothing else. The gateway connects to a native core that is
# already answering on a pipe, and with none connected every family is a legacy route, so a Studio started by the bat alone is not the
# Studio the 30 second clips were judged on (a 721 frame job would not reach a core). This starts the core first, through
# tools\ops\start_native_core.ps1 (its freshness and plugin guards stay), then the gateway through the bat, waits until the gateway sees
# the core, prints the address, and holds this window open as the engine.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File <repo>\tools\ops\start_zethus.ps1
#   powershell -NoProfile -ExecutionPolicy Bypass -File <repo>\tools\ops\start_zethus.ps1 -Stop      # from another window
#   powershell -NoProfile -ExecutionPolicy Bypass -File <repo>\tools\ops\start_zethus.ps1 -Status
#
# What it promises:
#   * Nothing is half started. Everything that can be checked first is checked before a process exists (a start already running, a
#     missing core, a held lease, a missing interpreter), and each refusal is one sentence that says what to do. If a step after the
#     core has started fails, the core and whatever else this script started are stopped, by PID, before it exits.
#   * It cleans up after itself (owner direction, 2026-12-12): before the checks, the sweep stops a dead launcher's recorded
#     children, live Zethus workloads, whoever holds our port, and releases a stale lease - so a closed window or a hand-started
#     core never needs a human round-trip. A stale deployed core is rebuilt from this tree and redeployed instead of refused
#     (-NoRebuild restores the refusal; -AllowStaleCore starts on it knowingly). A launcher that is genuinely still running in
#     another window is never swept: check 1 refuses, naming that window.
#   * Closing this window stops everything. The script puts itself in a Windows job object that kills its members when it ends, so the
#     core, the gateway and the worker (all started after that) die with the window, with Ctrl+C, or with a kill of this process. A core
#     does not outlive its launcher and does not keep holding the card. Where the OS refuses the job (a shell already inside a job that
#     forbids it) the start goes on with a yellow warning that the core may outlive the window and names the -Stop line: no Studio at
#     midnight is worse than a core that -Stop and the next start's pre-flight both name.
#   * Stops are by PID, never by name (R1). The PIDs are in Temp\start_zethus.<port>.state.json.
#   * A hip core runs under the GPU lease (Operating Law 1). The core refuses a device backend unless ZETHUS_GPU_LEASE_HELD=1 is set, and
#     start_native_core.ps1 refuses to start one while a lease is held, so the flag is set for the core's start only and this script takes
#     the lease (agent owner-studio, tied to this window's PID) the moment the core answers, before the gateway starts. It is released when
#     this script ends or on -Stop; a closed window leaves a lease whose PID is gone, which the next acquire takes over.
#   * The owner's file is this file: it has no edits after the smoke that ran it.
#
# Exit codes: 0 stopped cleanly, 1 an unexpected failure (everything started is stopped first), 2 port held or not bindable, 3 core or lease refused,
# 4 gateway interpreter missing or lacking a hard dependency (probe_venv_hard_deps.py, Z-540), 6 the core did not start or answer, 7 the gateway did not become healthy or does not see the core,
# 8 a start is already running. (5 is retired: a window-close guard that cannot be bound is a yellow warning, not a refusal - Argon msg-187 5a.)
#
# -Backend mock, -AllowStaleCore, -TakeLease and -GatewayCommand exist for the probe (tools\ops\probe_start_zethus.py): a core with no card, a core
# built from an older commit, the lease path with a core that has no card, and a stand-in for the bat. The owner runs the script bare.
[CmdletBinding()]
param(
    [switch]$Stop,
    [switch]$Status,
    [int]$Port = 31100,
    [string]$PipeBase = 'zethus-core',
    [string]$CoreDir = '',
    [string]$Backend = 'hip',
    [int]$WaitSeconds = 180,
    [switch]$AllowStaleCore,
    [switch]$NoRebuild,
    [switch]$TakeLease,
    [string]$GatewayCommand = ''
)
# 'Continue', not 'Stop': under Windows PowerShell 5.1 a native tool's stderr line (python, taskkill) becomes a terminating error with 'Stop'.
# The few calls whose failure must stop the script say so themselves.
$ErrorActionPreference = 'Continue'

$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$tempRoot = Join-Path $repo 'Temp'
New-Item -ItemType Directory -Force -Path $tempRoot -ErrorAction Stop | Out-Null
$statePath = Join-Path $tempRoot ("start_zethus.{0}.state.json" -f $Port)
$self = Join-Path $PSScriptRoot 'start_zethus.ps1'
$stopCore = Join-Path $PSScriptRoot 'stop_native_core.ps1'
$startCore = Join-Path $PSScriptRoot 'start_native_core.ps1'
$bat = Join-Path $repo 'backend\run-backend.bat'
$venvScripts = Join-Path $repo 'backend\.venv\Scripts'
$venvPython = Join-Path $venvScripts 'python.exe'
if ($CoreDir -eq '') { $CoreDir = Join-Path $tempRoot 'cores\hip-main' }

# The tools this script calls (start_native_core.ps1, core_freshness.py, gpu_lease.py, stop_native_core.ps1) run `python` from the PATH; the
# project's interpreter goes first so that is the one they get, wherever the owner's PATH points.
if (Test-Path -LiteralPath $venvScripts) { $env:PATH = "$venvScripts;$env:PATH" }

function Say([string]$text) { Write-Host "[zethus] $text" }
function Refuse([int]$code, [string]$sentence) {
    Write-Host "[zethus] $sentence" -ForegroundColor Red
    exit $code
}
function Alive([int]$p) { return ($p -gt 0) -and [bool](Get-Process -Id $p -ErrorAction SilentlyContinue) }
function Read-State {
    if (-not (Test-Path -LiteralPath $statePath)) { return $null }
    try { return (Get-Content -LiteralPath $statePath -Raw | ConvertFrom-Json) } catch { return $null }
}
function Write-State([hashtable]$st) { ($st | ConvertTo-Json) | Set-Content -LiteralPath $statePath -Encoding ascii -ErrorAction Stop }
$script:listenerUnreadable = $null
function Get-Listener([int]$p) {
    try {
        return (Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction Stop | Select-Object -First 1)
    } catch {
        # With -ErrorAction Stop the cmdlet reports 'nothing listens there' as an error whose id starts CmdletizationQuery_NotFound: that is a clear port.
        # Any other error is 'could not tell'; it is remembered so the checks can say so, and the bind test below still decides.
        if ($_.FullyQualifiedErrorId -notlike 'CmdletizationQuery_NotFound*') { $script:listenerUnreadable = $_.Exception.Message }
        return $null
    }
}
# The reading the gateway's route decision uses: the real client handshake against the pipe base (the same one-liner start_native_core.ps1 -Status runs;
# probe_core_live.py is not used because it exits 0 with a SKIP when nothing listens).
function Get-CoreConnected {
    $code = "import sys; sys.path.insert(0, r'$repo\backend'); from app.engine.ipc import protocol as P; P.PIPE_BASE='$PipeBase'; from app.engine.ipc import routing; print('CONNECTED' if routing.connected_core_capabilities(refresh=True) else 'ABSENT')"
    $out = & python -c $code 2>$null | Select-Object -Last 1
    return ($out -eq 'CONNECTED')
}
# A real bind, the way the gateway will bind (ZETHUS_HOST defaults to 0.0.0.0): the listener list above can come back empty because
# the cmdlet failed, and an empty list must not read as 'the port is clear'.
function Test-PortBindable([int]$p) {
    # Windows lets a wildcard bind succeed beside a socket bound to one address, so the wildcard (what the gateway binds) and loopback (what the
    # Studio is opened on) are each tried; a holder on either refuses.
    foreach ($address in @([System.Net.IPAddress]::Any, [System.Net.IPAddress]::Loopback)) {
        try {
            $l = New-Object System.Net.Sockets.TcpListener($address, $p)
            $l.Start()
            $l.Stop()
        } catch { return $false }
    }
    return $true
}
function Describe-Pid([int]$p) {
    $row = Get-CimInstance Win32_Process -Filter "ProcessId=$p" -ErrorAction SilentlyContinue
    if ($row) { return ("pid {0} ({1})" -f $p, $row.Name) }
    return "pid $p"
}

# The GPU lease (Operating Law 1). A hip core runs under it, and this script takes it for the owner's session. The bars are the ones
# start_native_core.ps1 prints for a device run: the desktop compositor alone can read above the default, and its spread has grown
# (3686 MB adapter against the 3071-3245 the 3700 bar was sized for), so with the core's own HIP context up the compositor's
# effective share lands on the old floor and every acquire refused. 4000 admits the workload honestly (the native image
# models peak at ~7.8 GB dedicated) while staying under a model-resident worker.
# 2026-12-12: the desktop share on the owner's machine has grown again (dwm alone reads ~8.6 GB
# per-process; adapter share ~4.4 GB, and gpu_lease status itself suggests >=9500 on this desktop),
# so the 4000 bar refused every acquire with the core's HIP context up. 9500 admits the desktop
# honestly while staying above the ~7.8 GB a model-resident worker would hold.
$useLease = ($Backend -eq 'hip') -or $TakeLease
$leaseTool = Join-Path $PSScriptRoot 'gpu_lease.py'
$leaseAgent = 'owner-studio'
function Take-Lease([int]$corePid) {
    $out = (& python $leaseTool acquire --agent $leaseAgent --app 'start_zethus.ps1' --task "Studio session on port $Port" --pid $PID --adopt-core $corePid --min-dedicated-mb 9500 --min-shared-mb 3000 2>&1 | Out-String)
    $code = $LASTEXITCODE
    $why = @($out -split "`n" | Where-Object { $_ -match '\[(refused|acquired|stale)\]' } | ForEach-Object { $_.Trim() }) -join ' '
    return [pscustomobject]@{ ok = ($code -eq 0); text = $why }
}
function Release-Lease([string]$agent) {
    if ($agent -eq '') { return }
    $out = (& python $leaseTool release --agent $agent 2>&1 | Out-String)
    $code = $LASTEXITCODE
    if ($code -eq 0) { Say 'the GPU lease is released' }
    else { Say "NOTE: this script did not release the GPU lease ($((($out -split "`n")[0]).Trim())); python tools\ops\gpu_lease.py status says who holds it" }
}

# The gateway's tree, then the core, each by the PID this script recorded. The core goes through stop_native_core.ps1 (a graceful SHUTDOWN
# over its own client first, a PID stop as the last resort, which also removes the PID registry start_native_core.ps1 wrote).
function Stop-Recorded($st) {
    if ($null -eq $st) { return }
    $gw = [int]$st.gateway_pid
    if (Alive $gw) { & taskkill.exe /PID $gw /T /F 2>&1 | Out-Null }
    $core = [int]$st.core_pid
    if (Alive $core) {
        try { & $stopCore -PipeBase ([string]$st.pipe_base) -Force 2>&1 | ForEach-Object { Write-Host "  $_" } }
        catch {
            Say "the core's own stop refused ($($_.Exception.Message)); stopping its pid $core"
            Stop-Process -Id $core -Force -ErrorAction SilentlyContinue
        }
    }
}

# The sweep (owner direction, 2026-12-12): a start attempt cleans up what blocks it instead of
# refusing - a dead launcher's recorded children, live Zethus workloads the lease tool names
# (an orphan core, a worker python started by hand), whoever holds our port, and a stale lease.
# System-critical processes are never touched, and a launcher that is genuinely still running in
# another window still refuses below (check 1): sweeping a live owner's stack out from under
# them is the one case this must not do.
function Sweep-Blockers {
    # A genuinely running start owns its children: never sweep under a live launcher (check 1
    # refuses this start instead, naming that window).
    $stAlive = Read-State
    if ($null -ne $stAlive -and (Alive ([int]$stAlive.launcher_pid)) -and ([int]$stAlive.launcher_pid) -ne $PID) { return }
    $doNotKill = @(0, 4, 'dwm', 'csrss', 'explorer', 'wininit', 'winlogon', 'services', 'lsass', 'smss')
    $kill = [System.Collections.Generic.HashSet[int]]::new()
    $note = [System.Collections.Generic.List[string]]::new()
    # a dead launcher's recorded children
    $st0 = Read-State
    if ($null -ne $st0 -and -not (Alive ([int]$st0.launcher_pid))) {
        foreach ($k in @('gateway_pid', 'core_pid')) {
            $p = [int]$st0.$k
            if ((Alive $p) -and $p -ne $PID) { [void]$kill.Add($p); $note.Add("recorded $k $p from the $($st0.started_utc) start") }
        }
    }
    # live Zethus workloads + lease state, from the lease tool's own reading
    $leaseJson = $null
    try {
        $raw = (& python $leaseTool status --json 2>$null | Out-String)
        if ($raw) { $leaseJson = $raw | ConvertFrom-Json }
    } catch { $leaseJson = $null }
    if ($null -ne $leaseJson) {
        foreach ($w in @($leaseJson.workloads)) {
            $p = [int]$w.pid
            if ((Alive $p) -and $p -ne $PID) { [void]$kill.Add($p); $note.Add("live workload $($w.process) $p") }
        }
        if ($leaseJson.state -eq 'stale' -and $leaseJson.lease -and [string]$leaseJson.lease.agent) {
            Say "releasing the stale lease held by $($leaseJson.lease.agent) (its pid is gone)"
            Release-Lease ([string]$leaseJson.lease.agent) | Out-Null
        }
    }
    # a core already on our pipe (a hand-started core, or one a dead stack left behind): check 3
    # would refuse on it, so the sweep stops it instead. Its pid is proven two ways, never by
    # name alone (R1, msg-122): the registry start_native_core.ps1 wrote for this pipe base, and
    # a zethus-core process whose own command line carries this pipe base.
    $regPath = Join-Path $tempRoot "native_core\$PipeBase.pid.json"
    if (Test-Path -LiteralPath $regPath) {
        try {
            $rp = [int]((Get-Content -LiteralPath $regPath -Raw | ConvertFrom-Json).pid)
            if ((Alive $rp) -and $rp -ne $PID) { [void]$kill.Add($rp); $note.Add("registry core $rp on pipe '$PipeBase'") }
        } catch { }
    }
    foreach ($cp in @(Get-CimInstance Win32_Process -Filter "Name='zethus-core.exe'" -ErrorAction SilentlyContinue)) {
        if ($cp.CommandLine -match ("--pipe-base[= ]+`"?{0}" -f [regex]::Escape($PipeBase))) {
            $p = [int]$cp.ProcessId
            if ((Alive $p) -and $p -ne $PID) { [void]$kill.Add($p); $note.Add("core $p already on pipe '$PipeBase'") }
        }
    }
    # whoever holds our port - but only when it is ours to kill: a leftover gateway/core of this
    # tree (its command line names uvicorn/app.main, the core, or run-backend). A stranger's
    # service on the port is check 4's refusal to name, never a sweep victim.
    $heldNow = Get-Listener $Port
    if ($null -ne $heldNow) {
        $hp = [int]$heldNow.OwningProcess
        if ((Alive $hp) -and $hp -ne $PID) {
            $cmd = (Get-CimInstance Win32_Process -Filter "ProcessId=$hp" -ErrorAction SilentlyContinue).CommandLine
            if ($cmd -match 'uvicorn|app\.main|zethus-core|run-backend') {
                [void]$kill.Add($hp); $note.Add("port $Port holder $(Describe-Pid $hp)")
            } else {
                Say "port $Port is held by $(Describe-Pid $hp), which is not a Zethus process; leaving it for check 4 to refuse by name"
            }
        }
    }
    if ($kill.Count -eq 0) { return }
    foreach ($p in $kill) {
        $proc = Get-Process -Id $p -ErrorAction SilentlyContinue
        if ($null -eq $proc) { continue }
        if ($doNotKill -contains $proc.ProcessName -or $doNotKill -contains $p) {
            Say "not killing system-critical pid $p ($($proc.ProcessName)) named by the sweep"
            continue
        }
        Say "sweeping $p ($($proc.ProcessName))"
        & taskkill.exe /PID $p /T /F 2>&1 | Out-Null
    }
    foreach ($n in $note) { Say "  swept: $n" }
    # give the OS a moment to actually release the port and the pipe
    $until = (Get-Date).AddSeconds(10)
    while ((Get-Date) -lt $until) {
        $stillHeld = Get-Listener $Port
        $anyAlive = $false
        foreach ($p in $kill) { if (Alive $p) { $anyAlive = $true } }
        if ($null -eq $stillHeld -and -not $anyAlive) { break }
        Start-Sleep -Milliseconds 500
    }
}

# ------------------------------------------------------------------------------------------------------------- -Status and -Stop
if ($Status) {
    $st = Read-State
    if ($null -eq $st) { Say "no start is recorded for port $Port"; exit 0 }
    foreach ($pair in @(@('launcher', $st.launcher_pid), @('core', $st.core_pid), @('gateway', $st.gateway_pid))) {
        $p = [int]$pair[1]
        Say ("{0}: pid {1} {2}" -f $pair[0], $p, $(if (Alive $p) { 'running' } else { 'not running' }))
    }
    $l = Get-Listener $Port
    Say ("port {0}: {1}" -f $Port, $(if ($l) { "held by $(Describe-Pid $l.OwningProcess)" } else { 'clear' }))
    exit 0
}

if ($Stop) {
    $st = Read-State
    if ($null -eq $st) { Say "no start is recorded for port $Port; nothing to stop (a core or gateway started another way is not touched)"; exit 0 }
    Say "stopping what the start of $($st.started_utc) recorded (gateway pid $($st.gateway_pid), core pid $($st.core_pid), launcher pid $($st.launcher_pid))"
    Stop-Recorded $st
    $launcher = [int]$st.launcher_pid
    if ((Alive $launcher) -and $launcher -ne $PID) {
        $name = (Get-Process -Id $launcher -ErrorAction SilentlyContinue).ProcessName
        if ($name -match 'powershell|pwsh') {
            # The launcher's loop ends on its own once the gateway is gone (it stops what is left, releases the lease and exits with its own
            # code, 0 on a requested stop), so give it that time first. A forced Stop-Process ends it with exit code -1, which the Desktop shim
            # prints as '[ERROR] The launcher returned -1' after every normal stop and G11 counts as an ERROR line. Force only what does not leave.
            $until = (Get-Date).AddSeconds(20)
            while ((Alive $launcher) -and ((Get-Date) -lt $until)) { Start-Sleep -Milliseconds 250 }
            if (Alive $launcher) { Stop-Process -Id $launcher -Force -ErrorAction SilentlyContinue }
        }
    }
    Release-Lease ([string]$st.lease_agent)
    Start-Sleep -Seconds 1
    $left = @(@($st.gateway_pid, $st.core_pid, $st.launcher_pid) | Where-Object { Alive ([int]$_) -and ([int]$_ -ne $PID) })
    if ($left.Count -gt 0) { Refuse 1 "still running after the stop: pid $($left -join ', '); stop those pids by hand" }
    Remove-Item -LiteralPath $statePath -Force -ErrorAction SilentlyContinue
    $l = Get-Listener $Port
    if ($l) { Say "stopped; port $Port is held by $(Describe-Pid $l.OwningProcess), which this script did not start" } else { Say "stopped; port $Port is clear and the core is gone" }
    exit 0
}

# ------------------------------------------------------------------------------------------------------------------ the checks
# 0. The sweep: clear what a previous attempt (or a hand-started core/gateway) left blocking.
Sweep-Blockers

# 1. A start that is already running (its launcher still alive - the sweep never kills a live
#    owner's stack; everything else it could name has just been swept).
$old = Read-State
if ($null -ne $old) {
    $launcher = [int]$old.launcher_pid
    if ((Alive $launcher) -and $launcher -ne $PID) {
        Refuse 8 "a start is already running (launcher pid $launcher, started $($old.started_utc)): use that window, or stop it with: powershell -NoProfile -ExecutionPolicy Bypass -File `"$self`" -Stop"
    }
    Remove-Item -LiteralPath $statePath -Force -ErrorAction SilentlyContinue
}

# 2. The core: present, with its plugin, and a build of the tree it runs in.
$coreExe = Join-Path $CoreDir 'zethus-core.exe'
if (-not (Test-Path -LiteralPath $coreExe)) {
    Refuse 3 "no core at ${coreExe}: the core for this tree has not been built or copied there; ask for it by name (hip core, main's head) before starting"
}
if (-not (Test-Path -LiteralPath (Join-Path $CoreDir ("zethus_backend_{0}.dll" -f $Backend)))) {
    Refuse 3 "the core directory $CoreDir has no zethus_backend_$Backend.dll beside the core; it is not a complete build"
}
$freshOut = (& python (Join-Path $PSScriptRoot 'core_freshness.py') $coreExe 2>&1 | Out-String).Trim()
$freshCode = $LASTEXITCODE
if ($freshCode -eq 1 -and $freshOut -match 'git did not answer' -and -not $AllowStaleCore) {
    # Z-531: exit 1 here is a git that did not answer (another git holds a lock), not a core that is old: do not send the owner to a rebuild
    Refuse 3 "the lineage of the core at $coreExe could not be read: $freshOut. Nothing says the core is old. Wait for the other git (a landing, a CI run, another window's git) to finish and start again; or pass -AllowStaleCore to start on an unread lineage, knowingly"
}
if ($freshCode -eq 1 -and -not $AllowStaleCore) {
    if ($NoRebuild) {
        Refuse 3 "the core at $coreExe is stale: $freshOut. It was built before the last change to what a core is built from, so it answers with an old door. Build the core at this tree's head and copy it to $CoreDir (or start without -NoRebuild and this script rebuilds it for you)"
    }
    # Owner direction (2026-12-12): rebuild and redeploy instead of refusing - the core in
    # $CoreDir is this launcher's own, so keeping it current is this launcher's job.
    Say "the deployed core is stale ($freshOut); rebuilding from this tree and redeploying to $CoreDir"
    $buildPs1 = Join-Path $repo 'native\tools\build.ps1'
    $buildBin = Join-Path $tempRoot 'build\windows-msvc-hip-release\bin'
    $buildOk = $true
    foreach ($target in @('zethus-core', 'zethus_backend_hip', 'zethus_backend_mock')) {
        $bOut = (& powershell -NoProfile -ExecutionPolicy Bypass -File $buildPs1 -Preset windows-msvc-hip-release -Target $target 2>&1 | Out-String)
        if ($LASTEXITCODE -ne 0) {
            $buildOk = $false
            Say "build of $target failed (exit $LASTEXITCODE); tail:"
            ($bOut -split "`n" | Select-Object -Last 8) | ForEach-Object { Say "  $_" }
            break
        }
    }
    if ($buildOk) {
        foreach ($f in @('zethus-core.exe', 'zethus_backend_hip.dll', 'zethus_backend_mock.dll')) {
            $src = Join-Path $buildBin $f
            if (Test-Path -LiteralPath $src) { Copy-Item -LiteralPath $src -Destination (Join-Path $CoreDir $f) -Force }
            else { $buildOk = $false; Say "build produced no $f at $src" }
        }
    }
    if (-not $buildOk) {
        Refuse 3 "the deployed core is stale ($freshOut) and the automatic rebuild from this tree failed (see above); fix the build, or pass -AllowStaleCore to start on the stale core knowingly"
    }
    $freshOut = (& python (Join-Path $PSScriptRoot 'core_freshness.py') $coreExe 2>&1 | Out-String).Trim()
    $freshCode = $LASTEXITCODE
    if ($freshCode -eq 1) {
        Refuse 3 "the core at $coreExe is still stale after the rebuild: $freshOut. Build by hand (native\tools\build.ps1 -Preset windows-msvc-hip-release), copy zethus-core.exe and the two backend dlls to $CoreDir, or pass -AllowStaleCore"
    }
    Say "redeployed a fresh core: $freshOut"
}
if ($freshCode -eq 2) { Say "core lineage unknown ($freshOut); continuing, the core's own door verdicts still apply" } else { Say "core: $freshOut" }

# 3. Nothing else on the pipe, no lease, no other Zethus card workload: start_native_core.ps1 checks these before a process exists and
#    says why in its own words; the pipe is read here too so the refusal names this script's fix.
if (Get-CoreConnected) {
    Refuse 3 "a core already answers on the pipe '$PipeBase': stop it first (tools\ops\stop_native_core.ps1 -PipeBase $PipeBase -CorePid <its pid>) and start again; this script starts its own core and will not adopt one"
}
if ($useLease) {
    $leaseOut = (& python (Join-Path $PSScriptRoot 'gpu_lease.py') status 2>&1 | Out-String)
    if ($leaseOut -match '\[lease\] held') {
        $heldLine = ($leaseOut -split "`n")[0].Trim()
        # Z-377: the Studio's own lease (this script's agent) held with no start recorded here means another Studio window owns the card, or one
        # was closed and its stop has not finished. Name the way out; "ask them to release it" is wrong advice when the holder is this script.
        if ($heldLine -match ('held: ' + [regex]::Escape($leaseAgent) + ' /')) {
            Refuse 3 "the Studio already holds the GPU lease ($heldLine): another Studio window is running on this card, or one was closed a moment ago and is still stopping. Use that window, or stop it from any window with: powershell -NoProfile -ExecutionPolicy Bypass -File `"$self`" -Stop ; then start again"
        }
        Refuse 3 "an agent holds the GPU lease, so the card is not free: $heldLine. Ask them to release it, then start again"
    }
}

# 4. The port.
$held = Get-Listener $Port
if ($null -ne $script:listenerUnreadable) {
    Write-Host "[zethus] WARNING: could not read which processes listen on port $Port ($($script:listenerUnreadable)); the port is judged by a bind test alone" -ForegroundColor Yellow
}
if ($held) {
    Refuse 2 "port $Port is already held by $(Describe-Pid $held.OwningProcess): stop it, or start on another port with -Port <n>"
}
if (-not (Test-PortBindable $Port)) {
    Refuse 2 "port $Port cannot be bound on this machine (the OS refuses it, and the listener list does not say who holds it): start on another port with -Port <n>"
}

# 5. The gateway's interpreter (the bat checks it too, after the core would already be running).
if ($GatewayCommand -eq '') {
    if (-not (Test-Path -LiteralPath $bat)) { Refuse 4 "backend\run-backend.bat is missing at $bat" }
    if (-not (Test-Path -LiteralPath $venvPython)) {
        Refuse 4 "the project's python is not at $venvPython (backend\.venv is missing); the gateway cannot start, so the core is not started either"
    }
    # Z-540: the interpreter has what the engine and the gateway cannot run without. The probe imports nothing (find_spec and importlib.metadata), so it
    # is safe beside another lane's lease; a leaf package with no dist-info (flash_attn, aiter) is invisible to pip check, so nothing else says it is gone.
    $depsOut = (& $venvPython (Join-Path $PSScriptRoot 'probe_venv_hard_deps.py') 2>&1 | Out-String).Trim()
    if ($LASTEXITCODE -ne 0) {
        Refuse 4 "the project's python at $venvPython lacks hard dependencies, so the stack is not started (the core is not started either): $depsOut. Sources and the way back: docs\VENV_SOURCES.md"
    }
    # Z-540b: a degrading dependency that is gone does not stop the stack, so it is said here, where the owner is looking
    foreach ($noteLine in @($depsOut -split "`r?`n" | Where-Object { $_ -match '^\s*NOTE ' })) { Say "venv note: $($noteLine.Trim())" }
}

# 6. The Studio build is a warning, not a stop: the API is useful without it, and the bat serves a 404 on / when it is missing.
$dist = Join-Path $repo 'frontend\dist\index.html'
if (-not (Test-Path -LiteralPath $dist)) {
    Write-Host "[zethus] WARNING: frontend\dist\index.html does not exist: the Studio page will be a 404 on / until you run 'pnpm build' in frontend\" -ForegroundColor Yellow
} else {
    $newest = Get-ChildItem -LiteralPath (Join-Path $repo 'frontend\src') -Recurse -File -ErrorAction SilentlyContinue | Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if ($newest -and $newest.LastWriteTime -gt (Get-Item -LiteralPath $dist).LastWriteTime) {
        Write-Host ("[zethus] WARNING: the Studio build is older than its source (built {0:HH:mm}, newest source {1:HH:mm}): run 'pnpm build' in frontend\ to serve the current Studio" -f (Get-Item -LiteralPath $dist).LastWriteTime, $newest.LastWriteTime) -ForegroundColor Yellow
    }
}

# ------------------------------------------------------------------------------------------- bind the stack's life to this window
# A job object whose handle this process holds, set to kill its members when the handle closes (the process ending, however it ends).
# This process joins it before anything is started, so the core, the bat, the gateway and the worker are members from their first instant.
$jobSource = @'
using System;
using System.Runtime.InteropServices;
public static class ZethusJob {
    [StructLayout(LayoutKind.Sequential)]
    struct BasicLimit {
        public long PerProcessUserTimeLimit; public long PerJobUserTimeLimit; public uint LimitFlags;
        public UIntPtr MinimumWorkingSetSize; public UIntPtr MaximumWorkingSetSize; public uint ActiveProcessLimit;
        public UIntPtr Affinity; public uint PriorityClass; public uint SchedulingClass;
    }
    [StructLayout(LayoutKind.Sequential)]
    struct IoCounters { public ulong a, b, c, d, e, f; }
    [StructLayout(LayoutKind.Sequential)]
    struct ExtendedLimit {
        public BasicLimit Basic; public IoCounters Io;
        public UIntPtr ProcessMemoryLimit; public UIntPtr JobMemoryLimit; public UIntPtr PeakProcessMemoryUsed; public UIntPtr PeakJobMemoryUsed;
    }
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode)] static extern IntPtr CreateJobObject(IntPtr attrs, string name);
    [DllImport("kernel32.dll")] static extern bool SetInformationJobObject(IntPtr job, int infoClass, IntPtr info, uint size);
    [DllImport("kernel32.dll")] static extern bool AssignProcessToJobObject(IntPtr job, IntPtr process);
    [DllImport("kernel32.dll")] static extern IntPtr GetCurrentProcess();
    static IntPtr handle = IntPtr.Zero;
    public static string BindCurrentProcess() {
        if (handle != IntPtr.Zero) return "";
        IntPtr job = CreateJobObject(IntPtr.Zero, null);
        if (job == IntPtr.Zero) return "CreateJobObject failed, error " + Marshal.GetLastWin32Error();
        ExtendedLimit limit = new ExtendedLimit();
        limit.Basic.LimitFlags = 0x2000;  // JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        int size = Marshal.SizeOf(typeof(ExtendedLimit));
        IntPtr buffer = Marshal.AllocHGlobal(size);
        try {
            Marshal.StructureToPtr(limit, buffer, false);
            if (!SetInformationJobObject(job, 9, buffer, (uint)size)) return "SetInformationJobObject failed, error " + Marshal.GetLastWin32Error();
        } finally { Marshal.FreeHGlobal(buffer); }
        if (!AssignProcessToJobObject(job, GetCurrentProcess())) return "AssignProcessToJobObject failed, error " + Marshal.GetLastWin32Error();
        handle = job;
        return "";
    }
}
'@
try {
    if (-not ([System.Management.Automation.PSTypeName]'ZethusJob').Type) { Add-Type -TypeDefinition $jobSource -Language CSharp -ErrorAction Stop }
    $bound = [ZethusJob]::BindCurrentProcess()
} catch { $bound = "the job object code did not load: $($_.Exception.Message)" }
$jobBound = $true
if ($bound -ne '') {
    $jobBound = $false
    Write-Host "[zethus] WARNING: could not bind the core's life to this window ($bound). The Studio starts anyway, but if this window is closed without Ctrl+C the core may keep running and keep holding the card; stop it then with: powershell -NoProfile -ExecutionPolicy Bypass -File `"$self`" -Stop (the next start also names it and refuses until it is stopped)" -ForegroundColor Yellow
}

# --------------------------------------------------------------------------------------------------------------------- the stack
$state = @{
    launcher_pid = $PID; core_pid = 0; gateway_pid = 0; port = $Port; pipe_base = $PipeBase; backend = $Backend; job_bound = $jobBound; lease_agent = ''
    core_exe = $coreExe; started_utc = (Get-Date).ToUniversalTime().ToString('s') + 'Z'
}
$gateway = $null
$exitCode = 0
try {
    Write-State $state

    # The core, through the tool that guards it. Its refusals are thrown before a process exists; a throw after the launch (the core
    # did not answer in time) leaves a PID in its registry, which the cleanup below stops.
    $coreArgs = @{ PipeBase = $PipeBase; Backend = $Backend; CoreExe = $coreExe; PluginDir = $CoreDir; WaitSeconds = 40 }
    if ($AllowStaleCore) { $coreArgs['AllowStaleCore'] = $true }
    $registry = Join-Path $tempRoot ("native_core\{0}.pid.json" -f $PipeBase)
    # The core refuses a device backend unless ZETHUS_GPU_LEASE_HELD=1 is set (Operating Law 1, ipc_engine.cpp), and start_native_core.ps1
    # refuses to start one while a lease is held. So the flag is on for the core's start only, and the lease is taken the moment the core answers.
    if ($useLease) { $env:ZETHUS_GPU_LEASE_HELD = '1' }
    try {
        & $startCore @coreArgs 2>&1 | ForEach-Object { Write-Host "  $_" }
    } catch {
        if (Test-Path -LiteralPath $registry) {
            try { $state.core_pid = [int]((Get-Content -LiteralPath $registry -Raw | ConvertFrom-Json).pid) } catch { }
        }
        throw [System.Exception]::new("CORE: $($_.Exception.Message)")
    } finally {
        Remove-Item Env:ZETHUS_GPU_LEASE_HELD -ErrorAction SilentlyContinue
    }
    if (Test-Path -LiteralPath $registry) { $state.core_pid = [int]((Get-Content -LiteralPath $registry -Raw | ConvertFrom-Json).pid) }
    if (-not (Alive $state.core_pid)) { throw [System.Exception]::new("CORE: the core is not running after its start") }
    Write-State $state
    # start_native_core.ps1 calls the core ready on the first probe that does not fail, and that probe passes while nothing listens yet; the
    # gateway needs a core that answers, so the handshake is waited for here, by the reading the gateway itself uses.
    $answerBy = (Get-Date).AddSeconds(40)
    while (-not (Get-CoreConnected)) {
        if (-not (Alive $state.core_pid)) { throw [System.Exception]::new("CORE: the core (pid $($state.core_pid)) stopped before it answered on the pipe '$PipeBase'") }
        if ((Get-Date) -gt $answerBy) { throw [System.Exception]::new("CORE: the core (pid $($state.core_pid)) is running but does not answer the handshake on the pipe '$PipeBase' after 40 s") }
        Start-Sleep -Seconds 1
    }
    if ($useLease) {
        $lease = Take-Lease $state.core_pid
        if (-not $lease.ok) {
            throw [System.Exception]::new("LEASE: the GPU lease could not be taken after the core started ($($lease.text)); the core is being stopped and nothing else was started. See: python tools\ops\gpu_lease.py status")
        }
        $state.lease_agent = $leaseAgent
        Write-State $state
        Say "the GPU lease is taken as $leaseAgent (this window, pid $PID); it is released when this window ends or on -Stop"
    }
    $versionLine = (& $coreExe version 2>&1 | Select-Object -First 1)
    Say "core started: pid $($state.core_pid), pipe '$PipeBase', backend $Backend, $versionLine"

    # The gateway, through the bat, in this window: its log is this window's log.
    $env:ZETHUS_PORT = "$Port"
    if ($GatewayCommand -eq '') {
        $gateway = Start-Process -FilePath $bat -WorkingDirectory (Join-Path $repo 'backend') -NoNewWindow -PassThru
    } else {
        $gateway = Start-Process -FilePath $env:ComSpec -ArgumentList @('/c', $GatewayCommand) -WorkingDirectory $repo -NoNewWindow -PassThru
    }
    $null = $gateway.Handle
    $state.gateway_pid = $gateway.Id
    Write-State $state
    Say "gateway starting: pid $($gateway.Id), port $Port (the first start loads the engine; up to $WaitSeconds s)"

    # Ready is: the gateway answers health, its engine worker is alive, and it sees the core. A gateway that is up without the core is the
    # legacy Studio this script exists to prevent, so that is a failure with its own sentence.
    $deadline = (Get-Date).AddSeconds($WaitSeconds)
    $ready = $false
    $last = 'no answer yet'
    while ((Get-Date) -lt $deadline) {
        if ($gateway.HasExited) { throw [System.Exception]::new("GATEWAY: the gateway exited with code $($gateway.ExitCode) before it was healthy; its log is above in this window") }
        if (-not (Alive $state.core_pid)) { throw [System.Exception]::new("GATEWAY: the core (pid $($state.core_pid)) stopped while the gateway was starting") }
        try {
            $h = Invoke-RestMethod "http://127.0.0.1:$Port/api/v1/system/health" -TimeoutSec 3
            $wpid = [int]$h.worker_pid
            $connected = $false
            if ($null -ne $h.native_core) { $connected = ($h.native_core.connected -eq $true) }
            $last = "status $($h.status), gpu $($h.gpu), worker pid $wpid, core connected $connected"
            if ($h.status -eq 'ok' -and $h.gpu -ne 'unknown' -and (Alive $wpid) -and $connected) { $ready = $true; break }
        } catch { $last = $_.Exception.Message }
        Start-Sleep -Seconds 2
    }
    if (-not $ready) { throw [System.Exception]::new("GATEWAY: not healthy with the core connected after $WaitSeconds s (last reading: $last)") }

    # The listener must be this script's gateway and not something that raced onto the port.
    $listener = Get-Listener $Port
    $mine = $false
    if ($null -eq $listener) {
        # An unreadable or empty listener list cannot disprove the gateway (it answered health a moment ago): say so and go on.
        Say "NOTE: could not confirm which process answers on port $Port (no listener was listed); the health answer is taken as the gateway's"
        $mine = $true
    }
    $walk = if ($listener) { [int]$listener.OwningProcess } else { 0 }
    for ($i = 0; $i -lt 8 -and $walk -gt 0; $i++) {
        if ($walk -eq $gateway.Id) { $mine = $true; break }
        $row = Get-CimInstance Win32_Process -Filter "ProcessId=$walk" -ErrorAction SilentlyContinue
        $walk = if ($row) { [int]$row.ParentProcessId } else { 0 }
    }
    if (-not $mine) { throw [System.Exception]::new("GATEWAY: port $Port is answered by $(Describe-Pid $listener.OwningProcess), which is not the gateway this script started") }

    Write-Host ''
    Say "READY: open http://localhost:$Port/  (this PC's other addresses work too, same port)"
    Say "the core (pid $($state.core_pid)) and the gateway (pid $($gateway.Id)) are running; the engine's log scrolls in this window"
    Say "to stop everything: press Ctrl+C here, or close this window. From another window: powershell -NoProfile -ExecutionPolicy Bypass -File `"$self`" -Stop"
    Write-Host ''
    while (-not $gateway.HasExited) { Start-Sleep -Milliseconds 500 }
    Say "the gateway exited (code $($gateway.ExitCode)); stopping the core"
} catch {
    $text = $_.Exception.Message
    if ($text -like 'CORE: *') { $exitCode = 6; $text = $text.Substring(6) } elseif ($text -like 'LEASE: *') { $exitCode = 3; $text = $text.Substring(7) } elseif ($text -like 'GATEWAY: *') { $exitCode = 7; $text = $text.Substring(9) } else { $exitCode = 1 }
    Write-Host "[zethus] $text" -ForegroundColor Red
    Write-Host "[zethus] nothing is left running: the core and the gateway this script started are being stopped" -ForegroundColor Red
} finally {
    Stop-Recorded ([pscustomobject]$state)
    Release-Lease ([string]$state.lease_agent)
    Start-Sleep -Milliseconds 500
    Remove-Item -LiteralPath $statePath -Force -ErrorAction SilentlyContinue
}
exit $exitCode

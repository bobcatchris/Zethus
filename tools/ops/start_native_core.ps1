# Start the Zethus native core (zethus-core.exe serve) with the fleet's hygiene rules (Z-117).
#
# What it enforces before the process exists:
#   * scratch pinned to this tree's Temp (AGENTS.md rule 2: never the system drive);
#   * a plugin freshness guard: every zethus_backend_*.dll beside the core must exist and must not be
#     older than the core itself (a pre-ABI-1.2 plugin is refused by the host at load; this refuses it
#     earlier with an actionable build line, per Cursor's d4f3262 warning);
#   * the host's own load verdict: `zethus-core.exe backends --json` must report every plugin loaded;
#   * Operating Law 1 on -Backend hip: `gpu_lease.py status` must show no lease and no live Zethus
#     GPU workload (the desktop compositor may hold the card; the bar to pass is printed). Which cores are a
#     workload is the lease tool's one classifier (holds_no_card, Z-377): a core started with --backend mock holds
#     no card and is listed apart; a hip core, and a core whose --backend cannot be read, still refuse the start.
#
#   powershell -File tools\ops\start_native_core.ps1 [-PipeBase zethus-core] [-Backend mock|hip]
#   powershell -File tools\ops\start_native_core.ps1 -RequireAbiMinor 4     # H3 flash/veda ops (ABI 1.4)
#   powershell -File tools\ops\start_native_core.ps1 -AllowStaleCore        # start a core the freshness check calls stale (Z-218)
#   powershell -File tools\ops\start_native_core.ps1 -Status
param(
    [string]$PipeBase = "zethus-core",
    [string]$Backend = "mock",
    [string]$CoreExe = "",
    [string]$PluginDir = "",
    [int]$WaitSeconds = 20,
    [int]$RequireAbiMinor = 2,     # Z-144: default accepts ABI 1.2+ (so 1.3/1.4 pass); raise to 4 for the H3 op set
    [switch]$AllowStaleCore,       # Z-218's bypass, declared (Z-237): without it the switch lands in $args and the refusal has no way out
    [switch]$Status
)
$ErrorActionPreference = "Stop"

$repo = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$tempRoot = Join-Path $repo "Temp"
$scratch = Join-Path $tempRoot "native_core"          # pinned scratch (AGENTS.md rule 2)
New-Item -ItemType Directory -Force -Path $scratch | Out-Null

function Resolve-CoreExe {
    if ($CoreExe -ne "") { return (Resolve-Path $CoreExe).Path }
    $built = Join-Path $tempRoot "build\windows-msvc-release\bin\zethus-core.exe"
    if (Test-Path $built) { return (Resolve-Path $built).Path }
    throw "zethus-core.exe not found (build it: powershell -File native\tools\build.ps1)"
}

$exe = Resolve-CoreExe
$binDir = Split-Path $exe -Parent
if ($PluginDir -eq "") { $PluginDir = $binDir }

# --- core lineage freshness (Z-218: the Studio's promises are written against the sources) -----------
# The plugin guard below compares DLLs to each other; nothing compared the CORE to the sources, so a
# core built an hour before a native change still answers with the old door and reads as the model's
# answer. `core_freshness.py` asks git the one question that matters: does the commit the binary was
# built from descend from the last commit that touched native/? Exit 1 = stale: refuse, with the
# rebuild command, unless -AllowStaleCore was passed (an operator who knows, measuring).
if (-not $AllowStaleCore) {
    $freshOut = & python (Join-Path $PSScriptRoot "core_freshness.py") $exe 2>&1
    $freshCode = $LASTEXITCODE
    if ($freshCode -eq 1 -and "$freshOut" -match 'git did not answer') {
        # Z-531: exit 1 here is a git that did not answer (another git holds a lock), not a core that is old: no rebuild is called for
        throw ("the lineage of the core at $exe could not be read (core_freshness.py: $freshOut).`n  Nothing says the core is old: wait for the other git " +
               "(a landing, a CI run, another window's git) to finish and start again, or start it anyway with -AllowStaleCore.")
    }
    if ($freshCode -eq 1) {
        throw ("the core at $exe is STALE - it was built before the last native/ change, so it refuses " +
               "jobs the sources say it takes (Z-218; core_freshness.py: $freshOut).`n  Rebuild first " +
               "(BelowNormal so the desktop stays responsive): powershell -NoProfile -Command `"Start-Process " +
               "-NoNewWindow powershell '-ArgumentList -NoProfile,-Command,powershell -File " +
               "$repo\native\tools\build.ps1 -Preset windows-msvc-release' -Priority BelowNormal`"`n  " +
               "or start it anyway with -AllowStaleCore.")
    } elseif ($freshCode -eq 2) {
        Write-Host "[fresh] core lineage UNKNOWN ($freshOut); continuing - the core's own door verdicts still apply"
    } else {
        Write-Host "[fresh] core lineage OK: $freshOut"
    }
}

function Get-CoreStatus {
    # A single-line probe: the client only; any failure means "nothing answers" and must not abort the
    # script (a native command writing to stderr would, under ErrorActionPreference=Stop).
    $code = "import sys; sys.path.insert(0, r'$repo\backend'); from app.engine.ipc import protocol as P; P.PIPE_BASE='$PipeBase'; from app.engine.ipc import routing; print('CONNECTED' if routing.connected_core_capabilities(refresh=True) else 'ABSENT')"
    $out = & python -c $code 2>$null | Select-Object -Last 1
    if ($out -eq "CONNECTED") { return "CONNECTED" }
    return "ABSENT"
}

if ($Status) {
    $state = Get-CoreStatus
    Write-Host "[core] pipe base '$PipeBase': $state"
    if ($state -eq "CONNECTED") { exit 0 } else { exit 1 }
}

if ($env:ZETHUS_ALLOW_CORE_RESTART -ne "1") {
    $existing = Get-CoreStatus
    if ($existing -eq "CONNECTED") {
        throw "a core already answers on pipe base '$PipeBase'; stop it first (stop_native_core.ps1) or set ZETHUS_ALLOW_CORE_RESTART=1"
    }
}

# --- plugin freshness guard (Cursor d4f3262: a stale plugin is refused by the host at load) ----------
# Two signals, strongest first:
#   * the host's own verdict - `zethus-core.exe backends --json` loads each plugin and reports it; a
#     plugin whose ABI is below what the core requires is refused right there;
#   * an age skew: a plugin more than $StaleSkewMinutes older than the core is a leftover from an
#     earlier build (the linker writes the .exe a few seconds after the .dll in the same run, so a
#     strict "not older" rule would refuse a good build).
$StaleSkewMinutes = 10
$plugins = @(Get-ChildItem -Path $PluginDir -Filter "zethus_backend_*.dll" -ErrorAction SilentlyContinue)
if ($plugins.Count -eq 0) {
    throw "no zethus_backend_*.dll beside $exe; build the plugins: powershell -File native\tools\build.ps1"
}
$exeTime = (Get-Item $exe).LastWriteTimeUtc
foreach ($p in $plugins) {
    $skew = ($exeTime - $p.LastWriteTimeUtc).TotalMinutes
    if ($skew -gt $StaleSkewMinutes) {
        throw ("stale plugin $($p.Name): built $($p.LastWriteTimeUtc.ToString('s'))Z, $([int]$skew) minutes " +
               "before the core ($($exeTime.ToString('s'))Z). Rebuild so the plugin carries the current ABI " +
               "(1.2+): powershell -File native\tools\build.ps1")
    }
}
$backendsJson = & $exe backends --plugin-dir $PluginDir --json 2>$null | Out-String
try { $backends = $backendsJson | ConvertFrom-Json } catch { throw "zethus-core backends --json did not parse: $backendsJson" }
foreach ($b in $backends.backends) {
    if (-not $b.loaded) {
        throw ("the host refused plugin '$($b.name)' ($($b.file)); a plugin older than the core (below the " +
               "required ABI) is refused at load. Rebuild: powershell -File native\tools\build.ps1")
    }
}
Write-Host "[guard] $($plugins.Count) plugin(s) fresh and loaded: $(($plugins | ForEach-Object { $_.Name }) -join ', ')"

# --- the ABI each plugin itself declares (Z-117 dispatch; Cursor d4f3262) -----------------------------
# Read through the plugin's real export `zethus_backend_get_api`, whose table head carries
# abi_major/abi_minor. (The built plugins expose no `zethus_backend_api_version` symbol; the C ABI
# carries the version in that table, which is what the host itself reads.) A read that cannot happen
# is a warning, never a pass: the host's load verdict above stays the hard gate.
$abiCode = "import ctypes,struct,sys; lib=ctypes.WinDLL(sys.argv[1]); f=lib.zethus_backend_get_api; f.restype=ctypes.c_int32; f.argtypes=[ctypes.c_uint32,ctypes.c_uint32,ctypes.POINTER(ctypes.c_void_p),ctypes.c_void_p]; t=ctypes.c_void_p(); rc=f(1,0,ctypes.byref(t),None); raw=ctypes.string_at(t.value,16) if (rc==0 and t.value) else b''; print('%d %d' % struct.unpack('<II', raw[4:12]) if raw else 'READ_FAIL')"
$savedEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"
foreach ($p in $plugins) {
    $abi = (& python -c $abiCode $p.FullName 2>$null | Select-Object -Last 1)
    if ($abi -match '^\s*(\d+)\s+(\d+)\s*$') {
        $major = [int]$Matches[1]; $minor = [int]$Matches[2]
        if ($major -ne 1 -or $minor -lt $RequireAbiMinor) {
            throw ("plugin $($p.Name) declares ABI $major.$minor; this start requires 1.$RequireAbiMinor or later " +
                   "(1.3/1.4 are accepted by the default; -RequireAbiMinor 4 gates the H3 flash/veda ops). " +
                   "Rebuild: powershell -File native\tools\build.ps1")
        }
        Write-Host "[guard] $($p.Name) declares ABI $major.$minor"
    } else {
        Write-Host "[guard] ABI read unavailable for $($p.Name) via ctypes; the host's load verdict stands"
    }
}
$ErrorActionPreference = $savedEap

# --- Operating Law 1 preflight on a device backend ---------------------------------------------------
if ($Backend -eq "hip") {
    if (-not (Test-Path (Join-Path $PluginDir "zethus_backend_hip.dll"))) {
        throw ("-Backend hip was requested but $PluginDir has no zethus_backend_hip.dll; the HIP plugin is not " +
               "built here. Build it: powershell -File native\tools\build.ps1")
    }
    $leaseOut = & python (Join-Path $PSScriptRoot "gpu_lease.py") status 2>&1 | Out-String
    if ($leaseOut -match "\[lease\] held") {
        throw "gpu_lease.py reports a lease is HELD; release it before starting a HIP core (Operating Law 1).`n$leaseOut"
    }
    if ($leaseOut -match "\[zethus\] live Zethus GPU process") {
        throw "a live Zethus GPU workload is running; a HIP core must not start beside it (Operating Law 1).`n$leaseOut"
    }
    Write-Host "[guard] backend hip: hip plugin present, no lease, no live Zethus GPU workload. (The desktop compositor"
    Write-Host "        may hold the card; for a device run acquire with --min-dedicated-mb 3700 --min-shared-mb 3000.)"
}

# --- launch with scratch pinned ----------------------------------------------------------------------
# Launched detached with NO stream redirection: `Start-Process -NoNewWindow -Redirect*` blocks in some
# hosts, and the authoritative readiness signal is the client answering on the pipe base anyway.
$env:TEMP = $scratch; $env:TMP = $scratch; $env:TMPDIR = $scratch
# Z-391: the core is started from the repository, with the two roots it works under stated. A Studio started by a double-click has the Desktop for its working directory,
# and a core that inherited it read its weights from Desktop\ckpts and refused every native job ("the checkpoint of component 'transformer' was not found"). The weights are
# $env:ZETHUS_CKPTS_DIR when that is set (the variable the gateway reads too), else <repo>\ckpts; the clips go to <repo>\outputs, the directory the gateway serves at /outputs.
$ckptsRoot = if ($env:ZETHUS_CKPTS_DIR) { $env:ZETHUS_CKPTS_DIR } else { Join-Path $repo "ckpts" }
$outputsRoot = Join-Path $repo "outputs"
if ($Backend -ne "mock" -and -not (Test-Path -LiteralPath $ckptsRoot -PathType Container)) {
    throw "the checkpoint root '$ckptsRoot' is not a directory; the core would refuse to start on it (set ZETHUS_CKPTS_DIR to the directory that holds the checkpoints)"
}
$cliArgs = @("serve", "--pipe-base", $PipeBase, "--backend", $Backend, "--plugin-dir", $PluginDir, "--ckpts", "`"$ckptsRoot`"", "--outputs", "`"$outputsRoot`"")
$proc = Start-Process -FilePath $exe -ArgumentList $cliArgs -WorkingDirectory $repo -PassThru -WindowStyle Hidden
Write-Host "[start] $exe $($cliArgs -join ' ') (pid $($proc.Id), scratch $scratch)"

# R1 (Argon msg-122): record the PID this start owns, one registry per pipe base, so
# stop_native_core.ps1 stops THIS core by PID and never sweeps by name. Overwritten by the next
# start on the same pipe base; consumed by the stop that names it.
$registry = Join-Path $scratch "$PipeBase.pid.json"
@{ pid = $proc.Id; exe = $exe; pipe_base = $PipeBase; backend = $Backend;
   started_utc = (Get-Date).ToUniversalTime().ToString('s') + 'Z' } |
    ConvertTo-Json | Set-Content -Path $registry -Encoding utf8
Write-Host "[start] pid recorded in $registry (stop it with: stop_native_core.ps1 -PipeBase $PipeBase)"

$deadline = (Get-Date).AddSeconds($WaitSeconds)
$savedEap2 = $ErrorActionPreference
$ErrorActionPreference = "Continue"
while ((Get-Date) -lt $deadline) {
    Start-Sleep -Milliseconds 300
    if ($proc.HasExited) { throw "the core exited immediately (code $($proc.ExitCode)); run it by hand to see why" }
    # readiness = the core answers the real handshake (Z-117 dispatch: poll probe_core_live against the base)
    & python (Join-Path $PSScriptRoot "probe_core_live.py") --base $PipeBase *> $null
    if ($LASTEXITCODE -eq 0) {
        $ErrorActionPreference = $savedEap2
        Write-Host "[ready] core answers the handshake on pipe base '$PipeBase' (pid $($proc.Id))"
        exit 0
    }
}
$ErrorActionPreference = $savedEap2
throw "the core did not answer on pipe base '$PipeBase' within $WaitSeconds s (pid $($proc.Id) still running?)"

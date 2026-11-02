# One leased MiniMax H3 session in the gateway's own functions: lease -> h3_gateway_check.py --real (HIP core, the product's
# text pre-stage, the core's run, the post-stage, the latent comparison with the Z-143 anchor) -> release.
#
# The script starts and stops the core itself. The core takes the claims the repository commits (native/qualification), so a job's
# qualification stamp is what the tree carries for the family (h3_fasth3_omni has no claim: build_verified), and a rehearsal copy of the
# route table in Temp asks for that same state, so the route is granted without promoting anything; -RehearsalClaim is the older way (a
# claim of e2e_verified under Temp, never committed, which makes the core stamp the job with a state the tree does not carry), and the
# session receipt's `claims` field says which was used. The official run is not this one. Needs the ROCm
# interpreter (ZETHUS_PYTHON, default backend\.venv\Scripts\python.exe) and a built HIP core (native\tools\build.ps1
# -Preset windows-msvc-hip-release); do not rebuild the HIP core while this runs (the exe is locked).
#
#   dense flash, the whole job:      h3_session.ps1 -Tag z146_h3_direct -Attention flash -Poststage
#   FastH3 Omni (VSA), the whole job: h3_session.ps1 -Tag z148_fasth3 -Family h3_fasth3_omni -Attention auto -Poststage
#   FastH3's first call, layer by layer (the native half of native/tools/h3_step0_compare.py):
#                                    h3_session.ps1 -Tag z148_taps -Family h3_fasth3_omni -Attention auto -CancelAfterSteps 1 `
#                                      -ReuseText Temp\ipc_staging\h3-e2e -Taps Temp\golden\taps_native -TapBlocks 0,1,2,3,5,8,12,16,24,32,40,49
#   cancel at the third step:        h3_session.ps1 -Tag z146_h3_cancel -Attention flash -CancelAfterSteps 3
#   cancel 700 ms into the fourth step (the cancel lands in a different place of the step for each delay; the core's
#   cancel_latency_ms is in run.log), and where the job went without asking whether it was cancelled (-PollGauge: the stretches by the two
#   places they lie between, the longest of them, and for a cancelled job the place the cancel was seen and the teardown after it):
#                                    h3_session.ps1 -Tag z148_cancel -Family h3_fasth3_omni -Attention auto -CancelAfterSteps 3 `
#                                      -CancelDelayMs 700 -ReuseText Temp\ipc_staging\h3-e2e -JobId z148-cancel `
#                                      -PollGauge Temp\gateway_session\z148_cancel\poll_gauge.json
#   the f32 precision reference on the staged text of an earlier run:
#                                    h3_session.ps1 -Tag z146_h3_f32 -Attention sdpa -Activation f32 -JobId h3-e2e-f32 `
#                                      -ReuseText Temp\ipc_staging\h3-e2e -SaveLatentsAs native_f32 -AlsoCompare native_flash
param(
    [string]$Tag = "z146_h3_direct",
    [string]$Family = "h3_fl2va",     # h3_fl2va, or h3_fasth3_omni (Z-148: the frozen h3-fasth3-omni-short workload, 175 frames, VSA)
    [string]$Attention = "flash",     # the studio's attention setting for the run: flash, sdpa, veda, vsa or auto (FastH3's own mode is vsa; auto resolves to it)
    [string]$Keyframes = "none",      # none | first | last | both  (first/last use a 1x1 picture: for the door, not the look)
    [int]$Steps = 8,
    [int]$Frames = 0,                 # pixel frames; 0 = the family's reference workload: 22 is the Z-143 anchor's clip (7 latent frames), 175 FastH3's; 145 is 37 latent frames, the Veda plan's t37
    [string]$Resolution = "832x480",
    [int]$CancelAfterSteps = 0,
    [double]$CancelDelayMs = 0,       # with -CancelAfterSteps: the cancel is requested this long after that step's event, so it lands that far into the next step
    [switch]$Poststage,
    [switch]$RehearsalClaim,          # grant the route with a claim of e2e_verified written under Temp (the older behaviour; the stamp then backs nothing)
    [string]$JobId = "",              # the staging directory's name (Temp\ipc_staging\<JobId>); default h3-e2e
    [string]$ReuseText = "",          # a staging directory whose text states are staged again, skipping the Qwen encode
    [string]$Activation = "",         # f32: the exact-arithmetic reference (needs -Attention sdpa); default bf16
    [string]$SaveLatentsAs = "",      # keep the two output latents as Temp\golden\<name>_{video,audio}_latent.safetensors
    [string[]]$AlsoCompare = @(),     # compare them with latents saved earlier under these names
    [string]$Taps = "",               # a directory: the core writes the first model call's tensors there (ZETHUS_H3_TAPS), one file each
    [string]$TapBlocks = "",          # the blocks whose output the taps keep, "0,1,2,24,49"; empty = every block (a long call)
    [string]$OpProfile = "",          # a file: the core measures every GEMM, operation and transfer of the denoise loop there (ZETHUS_OP_PROFILE); every call is followed by a synchronize, so the steps are slower
    [string]$PollGauge = "",          # a file: the core writes there how long the job went without asking whether it was cancelled, by phase and step (ZETHUS_POLL_GAUGE); the steps are not slower
    [int]$TimeoutSec = 1500
)
$ErrorActionPreference = 'Continue'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path
Set-Location $root
$log = Join-Path $root "Temp\gateway_session\$Tag"
New-Item -ItemType Directory -Force -Path $log | Out-Null
if ($env:ZETHUS_PYTHON) { $py = $env:ZETHUS_PYTHON } else { $py = Join-Path $root 'backend\.venv\Scripts\python.exe' }
# Z-264: the session names the interpreter it ran under, so a receipt names it without anyone reading a process list (msg-157 section 5).
[pscustomobject]@{ script = $MyInvocation.MyCommand.Name; tag = "$Tag"; python = $py; started = (Get-Date).ToString('o') } | ConvertTo-Json | Set-Content -Encoding UTF8 (Join-Path $log 'session_info.json')

if (Get-Process zethus-core -ErrorAction SilentlyContinue) { "a zethus-core is already running; refusing to start a second one"; exit 4 }

python tools/ops/gpu_lease.py status 2>&1 | Out-File "$log\lease_status_before.txt"
python tools/ops/gpu_lease.py acquire --agent cursor --task "H3 direct e2e: $Family ($Tag)" --min-dedicated-mb 6500 --min-shared-mb 3500 --ttl 60
if ($LASTEXITCODE -ne 0) { "lease not acquired (exit $LASTEXITCODE): not starting anything"; exit 3 }

$exit = 1
try {
    Remove-Item Env:HIP_VISIBLE_DEVICES, Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue
    $env:ZETHUS_GPU_LEASE_HELD = '1'
    $env:ZETHUS_PYTHON = $py
    $env:TEMP = Join-Path $root 'Temp'; $env:TMP = $env:TEMP; $env:TMPDIR = $env:TEMP
    Remove-Item Env:ZETHUS_H3_TAPS, Env:ZETHUS_H3_TAP_BLOCKS, Env:ZETHUS_OP_PROFILE, Env:ZETHUS_POLL_GAUGE -ErrorAction SilentlyContinue
    if ($Taps) { $env:ZETHUS_H3_TAPS = $Taps; if ($TapBlocks) { $env:ZETHUS_H3_TAP_BLOCKS = $TapBlocks } }
    if ($OpProfile) { $env:ZETHUS_OP_PROFILE = (Join-Path $root $OpProfile) }
    if ($PollGauge) { $env:ZETHUS_POLL_GAUGE = (Join-Path $root $PollGauge) }
    $argList = @("$PSScriptRoot\h3_gateway_check.py", '--real', '--tag', $Tag, '--family', $Family, '--attention', $Attention, '--keyframes', $Keyframes,
                 '--steps', "$Steps", '--frames', "$Frames", '--resolution', $Resolution, '--timeout', "$TimeoutSec")
    if ($Poststage) { $argList += '--poststage' }
    if ($RehearsalClaim) { $argList += '--rehearsal-claim' }
    if ($CancelAfterSteps -gt 0) { $argList += @('--cancel-after-steps', "$CancelAfterSteps") }
    if ($CancelDelayMs -gt 0) { $argList += @('--cancel-delay-ms', "$CancelDelayMs") }
    if ($JobId) { $argList += @('--job-id', $JobId) }
    if ($ReuseText) { $argList += @('--reuse-text', $ReuseText) }
    if ($Activation) { $argList += @('--activation', $Activation) }
    if ($SaveLatentsAs) { $argList += @('--save-latents-as', $SaveLatentsAs) }
    # `powershell -File` hands a comma list over as one string, so a name may carry several, split here
    foreach ($entry in $AlsoCompare) { foreach ($name in ($entry -split ',')) { if ($name) { $argList += @('--also-compare', $name) } } }
    & $py @argList *> "$log\run.log"
    $exit = $LASTEXITCODE
    "run exit: $exit  (log: $log\run.log)"
    Get-Content "$log\run.log" | Select-Object -Last 70
}
finally {
    # R1 (Argon msg-122): stop only the core THIS session started. h3_gateway_check.py --real records
    # its core's pid in $log\core.pid; a core recorded nowhere here is another lane's, whatever it is
    # named, and is left running for its owner to stop by pid. (This finally used to force-stop every
    # core under the root by name - the shape R1 forbids.)
    $pidFile = Join-Path $log 'core.pid'
    if (Test-Path $pidFile) {
        $corePid = [int](Get-Content $pidFile -Raw).Trim()
        $coreProc = Get-Process -Id $corePid -ErrorAction SilentlyContinue
        if ($coreProc -and $coreProc.Path -like "$root*") {
            Stop-Process -Id $corePid -Force
            "stopped the core this session started (pid $corePid)"
        } else {
            "core pid $corePid is not a live core under the root; nothing stopped"
        }
        Remove-Item $pidFile -Force -ErrorAction SilentlyContinue
    } else {
        "no core.pid recorded in $log; no core stopped (R1: stop only the pid you started)"
    }
    Start-Sleep -Seconds 2
    python tools/ops/gpu_lease.py release --agent cursor
    # the lease is gone: a shell that kept these would let a later test believe it still held one, and tap the next run
    Remove-Item Env:ZETHUS_GPU_LEASE_HELD, Env:ZETHUS_H3_TAPS, Env:ZETHUS_H3_TAP_BLOCKS, Env:ZETHUS_OP_PROFILE, Env:ZETHUS_POLL_GAUGE -ErrorAction SilentlyContinue
    python tools/ops/gpu_lease.py status 2>&1 | Out-File "$log\lease_status_after.txt"
    "session done; exit=$exit; logs: $log"
}

# The engine's own FastH3 forward for the frozen anchor job, one model call, under the GPU lease: lease -> h3_legacy_probe.py -> release.
#
# The legacy side of the layer-by-layer comparison with the native core's taps (native/tools/h3_step0_compare.py reads both). It needs the
# ROCm interpreter (ZETHUS_PYTHON, default backend\.venv\Scripts\python.exe). The legacy pipeline peaks at about 15 GB of
# dedicated memory under Profile 4, so the lease asks for that much; nothing else of Zethus may be running on the card.
#
#   h3_probe.ps1 -Tag z148_probe1
#   h3_probe.ps1 -Tag z148_probe_deep -Blocks 0,1,2,3,4,5,6,7,8 -Selection 0,1
param(
    [string]$Tag = "z148_legacy_probe",
    [string]$Out = "",                                   # default Temp\golden\h3_fasth3_step0_legacy.safetensors
    [string]$Blocks = "0,1,2,3,5,8,12,16,24,32,40,49",
    [string]$Selection = "0,1,2,8,24,49",
    [string]$VsaIo = "0,24"                              # blocks whose whole VSA call is recorded (1.5 GB each); "" = none
)
$ErrorActionPreference = 'Continue'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path
Set-Location $root
$log = Join-Path $root "Temp\gateway_session\$Tag"
New-Item -ItemType Directory -Force -Path $log | Out-Null
if ($env:ZETHUS_PYTHON) { $py = $env:ZETHUS_PYTHON } else { $py = Join-Path $root 'backend\.venv\Scripts\python.exe' }
# Z-264: the session names the interpreter it ran under, so a receipt names it without anyone reading a process list (msg-157 section 5).
[pscustomobject]@{ script = $MyInvocation.MyCommand.Name; tag = "$Tag"; python = $py; started = (Get-Date).ToString('o') } | ConvertTo-Json | Set-Content -Encoding UTF8 (Join-Path $log 'session_info.json')
if (-not $Out) { $Out = Join-Path $root 'Temp\golden\h3_fasth3_step0_legacy.safetensors' }

if (Get-Process zethus-core -ErrorAction SilentlyContinue) { "a zethus-core is already running; refusing to start the probe beside it"; exit 4 }

python tools/ops/gpu_lease.py status 2>&1 | Out-File "$log\lease_status_before.txt"
python tools/ops/gpu_lease.py acquire --agent cursor --task "H3 legacy step-0 probe ($Tag)" --min-dedicated-mb 15500 --min-shared-mb 3500 --ttl 30
if ($LASTEXITCODE -ne 0) { "lease not acquired (exit $LASTEXITCODE): not starting anything"; exit 3 }

$exit = 1
try {
    Remove-Item Env:HIP_VISIBLE_DEVICES, Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue
    $env:ZETHUS_GPU_LEASE_HELD = '1'
    $env:TEMP = Join-Path $root 'Temp'; $env:TMP = $env:TEMP; $env:TMPDIR = $env:TEMP
    & $py "$root\native\tools\h3_legacy_probe.py" --out $Out --blocks $Blocks --selection $Selection --vsa-io "$VsaIo" *> "$log\probe.log"
    $exit = $LASTEXITCODE
    "probe exit: $exit  (log: $log\probe.log)"
    Get-Content "$log\probe.log" | Select-Object -Last 40
}
finally {
    python tools/ops/gpu_lease.py release --agent cursor
    # the lease is gone: a shell that kept this variable would let a later test believe it still held one
    Remove-Item Env:ZETHUS_GPU_LEASE_HELD -ErrorAction SilentlyContinue
    python tools/ops/gpu_lease.py status 2>&1 | Out-File "$log\lease_status_after.txt"
    "probe done; exit=$exit; logs: $log"
}

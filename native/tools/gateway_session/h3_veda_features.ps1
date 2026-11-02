# The engine's own FL2VA forward for the Z-143 anchor job, the pooled Veda features of a few layers, under the GPU lease:
# lease -> h3_veda_features_probe.py -> release.
#
# What DeepSeek's layer golden (native/tools/h3_veda_layer_golden.py --features-from) consumes: per tile shape of the job's plan, the F32 tensors
# <grid>/<shape>/features_q and features_k, [56, n_video_tiles, 384], one file per layer (Temp\golden\veda_features\veda_features_L<layer>.safetensors)
# and the real layout's numbers (veda_features_geometry.json). It needs the ROCm interpreter (ZETHUS_PYTHON, default
# backend\.venv\Scripts\python.exe); nothing else of Zethus may be running on the card.
#
#   h3_veda_features.ps1
#   h3_veda_features.ps1 -Layers 0,24 -Frames 22 -Tag z148_veda_features_b
param(
    [string]$Tag = "z148_veda_features",
    [string]$OutDir = "",                                # default Temp\golden\veda_features
    [string]$Layers = "0,12,25,37,49",
    [int]$Frames = 22
)
$ErrorActionPreference = 'Continue'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path
Set-Location $root
$log = Join-Path $root "Temp\gateway_session\$Tag"
New-Item -ItemType Directory -Force -Path $log | Out-Null
if ($env:ZETHUS_PYTHON) { $py = $env:ZETHUS_PYTHON } else { $py = Join-Path $root 'backend\.venv\Scripts\python.exe' }
# Z-264: the session names the interpreter it ran under, so a receipt names it without anyone reading a process list (msg-157 section 5).
[pscustomobject]@{ script = $MyInvocation.MyCommand.Name; tag = "$Tag"; python = $py; started = (Get-Date).ToString('o') } | ConvertTo-Json | Set-Content -Encoding UTF8 (Join-Path $log 'session_info.json')
if (-not $OutDir) { $OutDir = Join-Path $root 'Temp\golden\veda_features' }

if (Get-Process zethus-core -ErrorAction SilentlyContinue) { "a zethus-core is already running; refusing to start the probe beside it"; exit 4 }

python tools/ops/gpu_lease.py status 2>&1 | Out-File "$log\lease_status_before.txt"
python tools/ops/gpu_lease.py acquire --agent cursor --task "FL2VA Veda features probe ($Tag)" --min-dedicated-mb 15500 --min-shared-mb 3500 --ttl 30
if ($LASTEXITCODE -ne 0) { "lease not acquired (exit $LASTEXITCODE): not starting anything"; exit 3 }

$exit = 1
try {
    Remove-Item Env:HIP_VISIBLE_DEVICES, Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue
    $env:ZETHUS_GPU_LEASE_HELD = '1'
    $env:TEMP = Join-Path $root 'Temp'; $env:TMP = $env:TEMP; $env:TMPDIR = $env:TEMP
    & $py "$root\native\tools\h3_veda_features_probe.py" --out-dir $OutDir --layers $Layers --frames $Frames *> "$log\probe.log"
    $exit = $LASTEXITCODE
    "probe exit: $exit  (log: $log\probe.log)"
    Get-Content "$log\probe.log" | Select-Object -Last 30
}
finally {
    python tools/ops/gpu_lease.py release --agent cursor
    # the lease is gone: a shell that kept this variable would let a later test believe it still held one
    Remove-Item Env:ZETHUS_GPU_LEASE_HELD -ErrorAction SilentlyContinue
    python tools/ops/gpu_lease.py status 2>&1 | Out-File "$log\lease_status_after.txt"
    "probe done; exit=$exit; logs: $log"
}

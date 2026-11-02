# The engine's int8 linear (the ConvRot rotate-and-quantize and the Argon product) recorded on fixed inputs, under the GPU lease:
# lease -> h3_quant_probe.py -> release. It writes native/tests/data/h3_w8a8_golden.safetensors (committed size) and, with -Big, a larger
# file under Temp\golden for matching rates. A few hundred MB of the card, a few seconds; the ROCm interpreter is ZETHUS_PYTHON.
#
#   h3_quant_probe.ps1 -Tag z148_quant_probe
#   h3_quant_probe.ps1 -Tag z148_quant_probe_big -Big 2048
param(
    [string]$Tag = "z148_quant_probe",
    [int]$Big = 0,
    [string]$Out = ""
)
$ErrorActionPreference = 'Continue'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path
Set-Location $root
$log = Join-Path $root "Temp\gateway_session\$Tag"
New-Item -ItemType Directory -Force -Path $log | Out-Null
if ($env:ZETHUS_PYTHON) { $py = $env:ZETHUS_PYTHON } else { $py = Join-Path $root 'backend\.venv\Scripts\python.exe' }
# Z-264: the session names the interpreter it ran under, so a receipt names it without anyone reading a process list (msg-157 section 5).
[pscustomobject]@{ script = $MyInvocation.MyCommand.Name; tag = "$Tag"; python = $py; started = (Get-Date).ToString('o') } | ConvertTo-Json | Set-Content -Encoding UTF8 (Join-Path $log 'session_info.json')
if (-not $Out) { $Out = Join-Path $root 'native\tests\data\h3_w8a8_golden.safetensors' }

if (Get-Process zethus-core -ErrorAction SilentlyContinue) { "a zethus-core is already running; refusing to start the probe beside it"; exit 4 }

python tools/ops/gpu_lease.py acquire --agent cursor --task "H3 W8A8 quantizer probe ($Tag)" --min-dedicated-mb 3000 --min-shared-mb 3500 --ttl 10
if ($LASTEXITCODE -ne 0) { "lease not acquired (exit $LASTEXITCODE): not starting anything"; exit 3 }

$exit = 1
try {
    Remove-Item Env:HIP_VISIBLE_DEVICES, Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue
    $env:ZETHUS_GPU_LEASE_HELD = '1'
    $env:TEMP = Join-Path $root 'Temp'; $env:TMP = $env:TEMP; $env:TMPDIR = $env:TEMP
    & $py "$root\native\tools\h3_quant_probe.py" --out $Out --big $Big *> "$log\probe.log"
    $exit = $LASTEXITCODE
    "probe exit: $exit  (log: $log\probe.log)"
    Get-Content "$log\probe.log" | Select-Object -Last 30
}
finally {
    python tools/ops/gpu_lease.py release --agent cursor
    Remove-Item Env:ZETHUS_GPU_LEASE_HELD -ErrorAction SilentlyContinue
    "probe done; exit=$exit; logs: $log"
}

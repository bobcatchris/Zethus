# One leased LEGACY MiniMax H3 session with the latent dump on: lease -> gateway (no core, so the Python worker runs the job)
# -> the studio's attention setting -> the frozen h3-short job through the runner -> teardown -> the dump compared with the
# Z-143 anchor (Veda) and, when given, with a native run's latents.
#
# Why it exists. Z-146's first native run (dense FLASH) came out at latent_cosine 0.979 against the Z-143 anchor, which is a Veda
# run. The anchor cannot tell "the native pipeline differs from the engine" from "dense attention differs from Veda". The same
# engine run with dense attention and the same seed can: native dense against legacy dense isolates the pipeline, legacy dense
# against the Veda anchor measures the attention mode alone. Nothing in the repository is edited; the dump goes to Temp\golden.
#
#   legacy dense (flash):   legacy_session.ps1 -Tag z146_legacy_flash -Attention flash -Native Temp\ipc_staging\h3-e2e
#   legacy Veda at the 5 s product length (the engine's own sparse output, against which native Veda is measured; the Z-143 anchor
#   is a 22-frame clip, so it is not used for another length):
#                           legacy_session.ps1 -Tag z126_legacy_veda_f124 -Attention veda -Frames 124 -Native Temp\ipc_staging\h3-f124-veda
#
# Needs the ROCm interpreter (ZETHUS_PYTHON, default G:\1ai\Wan2GP\wan2gp-env\Scripts\python.exe). Do not start a native core.
param(
    [string]$Tag = "z146_legacy_flash",
    [string]$Attention = "flash",      # the studio setting for the run: flash, sdpa, veda or auto
    [string]$Native = "",              # a directory holding the native run's video_latent.safetensors and audio_latent.safetensors
    [int]$Steps = 8,
    [int]$Frames = 22,                 # pixel frames; 22 is the Z-143 anchor's clip, 124 the 5 s product length (37 latent frames)
    [int]$TimeoutSec = 1500
)
$ErrorActionPreference = 'Continue'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path
Set-Location $root
$log = Join-Path $root "Temp\gateway_session\$Tag"
New-Item -ItemType Directory -Force -Path $log | Out-Null
if ($env:ZETHUS_PYTHON) { $py = $env:ZETHUS_PYTHON } else { $py = 'G:\1ai\Wan2GP\wan2gp-env\Scripts\python.exe' }
# The 22-frame dump keeps its historical name; any other length gets the frame count in it, so a longer run never overwrites it.
if ($Frames -eq 22) { $dump = Join-Path $root "Temp\golden\h3_short_legacy_${Attention}_latents.pt" }
else { $dump = Join-Path $root "Temp\golden\h3_f${Frames}_legacy_${Attention}_latents.pt" }
$model = 'MiniMax-H3-FL2VA_int8_convrot'
$prompt = 'a red bicycle rolling down a cobbled street at sunset, brass bell ringing twice, camera tracking alongside, warm rim light, fine dust in the air'

if (Get-Process zethus-core -ErrorAction SilentlyContinue) { "a zethus-core is running: the job would take the native route; refusing"; exit 4 }
if (Get-NetTCPConnection -LocalPort 31100 -State Listen -ErrorAction SilentlyContinue) { "something already listens on 31100; refusing"; exit 4 }

python tools/ops/gpu_lease.py status 2>&1 | Out-File "$log\lease_status_before.txt"
python tools/ops/gpu_lease.py acquire --agent cursor --task "legacy H3 reference, attention $Attention, $Frames frames ($Tag)" --min-dedicated-mb 16000 --min-shared-mb 3500 --ttl 60
if ($LASTEXITCODE -ne 0) { "lease not acquired (exit $LASTEXITCODE): not starting anything"; exit 3 }

$failed = $false
try {
    Remove-Item Env:HIP_VISIBLE_DEVICES, Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue
    Remove-Item $dump -ErrorAction SilentlyContinue
    $env:ZETHUS_GPU_LEASE_HELD = '1'
    $env:ZETHUS_PYTHON = $py
    $env:WGP_H3_DUMP_LATENTS = $dump
    $env:TEMP = Join-Path $root 'Temp'; $env:TMP = $env:TEMP; $env:TMPDIR = $env:TEMP

    "--- gateway"
    powershell -NoProfile -File tools\ops\start_backend.ps1 *> "$log\gateway_start.log"
    $gwExit = $LASTEXITCODE
    Get-Content "$log\gateway_start.log" | Select-Object -Last 4
    if ($gwExit -ne 0) { "gateway did not become healthy"; $failed = $true; return }

    "--- studio attention: $Attention"
    $answer = Invoke-RestMethod -Method Put -Uri 'http://127.0.0.1:31100/api/v1/settings' -ContentType 'application/json' -Body (@{ attention = $Attention } | ConvertTo-Json)
    ($answer | ConvertTo-Json -Compress)

    "--- the frozen h3-short job on the legacy worker"
    & $py tools/ops/run_generation_test.py --model $model --prompt $prompt --resolution 832x480 --frames $Frames --steps $Steps --seed 1234 `
        --expect-engine legacy --expect-audio --timeout $TimeoutSec --tag $Tag *> "$log\run.log"
    "runner exit: $LASTEXITCODE"
    Get-Content "$log\run.log" | Select-Object -Last 16
}
finally {
    "--- teardown"
    Remove-Item Env:WGP_H3_DUMP_LATENTS -ErrorAction SilentlyContinue
    Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -match 'uvicorn app\.main' } |
        ForEach-Object { taskkill /PID $_.ProcessId /T /F *> $null }
    Start-Sleep -Seconds 2
    Copy-Item (Join-Path $root 'backend\logs\backend-31100.log') "$log\gateway.log" -ErrorAction SilentlyContinue
    python tools/ops/gpu_lease.py release --agent cursor
    python tools/ops/gpu_lease.py status 2>&1 | Out-File "$log\lease_status_after.txt"
    "session done; failed=$failed; logs: $log"
}

if (Test-Path $dump) {
    # The Z-143 anchor is a 22-frame clip: it is only a reference for a 22-frame run.
    if ($Frames -eq 22) {
        $anchor = Join-Path $root 'Temp\golden\h3_short_legacy_latents.pt'
        "--- legacy $Attention against the Z-143 anchor (Veda): the attention mode alone"
        & $py native\tools\h3_latent_compare.py --candidate $dump --anchor $anchor --out (Join-Path $root "outputs\receipts\$(Get-Date -Format 'yyyyMMdd-HHmmss')_${Tag}_vs_veda_anchor.json")
    }
    if ($Native) {
        "--- native run against legacy ${Attention}: the pipeline alone"
        & $py native\tools\h3_latent_compare.py --video (Join-Path $Native 'video_latent.safetensors') --audio (Join-Path $Native 'audio_latent.safetensors') `
            --anchor $dump --out (Join-Path $root "outputs\receipts\$(Get-Date -Format 'yyyyMMdd-HHmmss')_${Tag}_native_vs_legacy.json")
    }
} else {
    "no dump at ${dump}: the worker did not write one (check $log\gateway.log)"
}

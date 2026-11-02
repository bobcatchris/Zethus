# One leased LEGACY MiniMax H3 session with the latent dump on: lease -> gateway (no core, so the Python worker runs the job)
# -> the studio's attention setting -> the frozen h3-short job through the runner -> teardown -> the dump compared with the
# Z-143 anchor (recorded as a Veda run; see "What -Attention veda runs" below) and, when given, with a native run's latents.
#
# Why it exists. Z-146's first native run (dense FLASH) came out at latent_cosine 0.979 against the Z-143 anchor. The anchor cannot
# tell "the native pipeline differs from the engine" from "the attention mode differs". The same engine run with a known attention
# and the same seed can: native dense against legacy dense isolates the pipeline, legacy against the anchor measures what the anchor
# was run with. Nothing in the repository is edited; the dump goes to Temp\golden.
#
#   legacy dense (flash):   legacy_session.ps1 -Tag z146_legacy_flash -Attention flash -Native Temp\ipc_staging\h3-e2e
#   the legacy engine at the 5 s product length (the Z-143 anchor is a 22-frame clip, so it is not used for another length):
#                           legacy_session.ps1 -Tag z126_legacy_veda_f124 -Attention veda -Frames 124 -Native Temp\ipc_staging\h3-f124-veda
#   What "-Attention veda" runs. The studio's choice only decides which transformer the engine LOADS (Veda wiring plus predictor); the
#   switch that turns the sparse attention on is offload.shared_state["_attention"], which engine_bridge.prepare_environment() sets to
#   "flash". Until 30bd7dc nothing else set it: the 124-frame session above printed the HIP flash kernel's note and no "Veda Triton
#   Attention" line, i.e. it ran dense attention on the Veda-profile transformer. Since 30bd7dc the loader sets it to the wiring it loaded
#   (vsa for FastH3, veda for FL2VA when asked), and -ForceEngineAttention is for forcing another mode, through
#   engine_attention_shim\sitecustomize.py (PYTHONPATH for this session's processes only; nothing under backend\ is edited):
#                           legacy_session.ps1 -Tag z126_true_veda_f124 -Attention veda -ForceEngineAttention veda -Frames 124 -Native Temp\ipc_staging\h3-f124-veda
#   FastH3 Omni (the frozen Z-148 workload, 175 frames) on the legacy engine. This family ignores the studio's attention setting: its VSA is
#   always on (QA's anchor ran vsa, and a run with -Attention flash is tensor-identical to it), so the dense reference needs the shim:
#                           legacy_session.ps1 -Tag z148_legacy_vsa -Model FastH3-Omni-8-Step-V1-pruned_rank8_int8_convrot -Attention flash -Frames 175 `
#                               -DumpName h3_fasth3_legacy_vsa -Native Temp\ipc_staging\z148-vsa
#                           legacy_session.ps1 -Tag z148_legacy_dense -Model FastH3-Omni-8-Step-V1-pruned_rank8_int8_convrot -Attention flash -Frames 175 `
#                               -ForceEngineAttention flash -DumpName h3_fasth3_legacy_dense -Native Temp\ipc_staging\z148-dense
#   The engine's noise floor: the same run with a relative noise of one bf16 rounding (0.0016) added to every block's output by the shim,
#   to be held against the unperturbed engine (h3_fasth3_omni_short_latents.pt for VSA) by native\tools\h3_noise_floor.py; the draws are
#   seeded (ZETHUS_ENGINE_NOISE_SEED), so a run repeats, and below sigma 1e-4 the bf16 rounding gives the stream back unchanged:
#                           legacy_session.ps1 -Tag z148_legacy_noise16 -Model FastH3-Omni-8-Step-V1-pruned_rank8_int8_convrot -Attention flash -Frames 175 `
#                               -EngineNoise 0.0016 -DumpName h3_fasth3_legacy_noise0016
#
# Needs the ROCm interpreter (ZETHUS_PYTHON, default backend\.venv\Scripts\python.exe). Do not start a native core.
param(
    [string]$Tag = "z146_legacy_flash",
    [string]$Attention = "flash",      # the studio setting for the run: flash, sdpa, veda or auto
    [string]$Native = "",              # a directory holding the native run's video_latent.safetensors and audio_latent.safetensors
    [int]$Steps = 8,
    [int]$Frames = 22,                 # pixel frames; 22 is the Z-143 anchor's clip, 124 the 5 s product length (37 latent frames)
    [int]$TimeoutSec = 1500,
    [string]$ForceEngineAttention = "", # veda, vsa or flash: the engine's offload.shared_state["_attention"] for the run (see the header)
    [string]$Model = "MiniMax-H3-FL2VA_int8_convrot",  # the model the gateway lists; the frozen job below is the H3 family's (832x480, seed 1234)
    [string]$DumpName = "",            # a name for the latent dump (Temp\golden\<name>_latents.pt) when the default naming would be wrong for the model
    [double]$EngineNoise = 0           # sigma of a relative gaussian noise the shim adds to every block's output (about one bf16 rounding at 0.0016): the engine's noise floor
)
$ErrorActionPreference = 'Continue'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path
Set-Location $root
$log = Join-Path $root "Temp\gateway_session\$Tag"
New-Item -ItemType Directory -Force -Path $log | Out-Null
if ($env:ZETHUS_PYTHON) { $py = $env:ZETHUS_PYTHON } else { $py = Join-Path $root 'backend\.venv\Scripts\python.exe' }
# Z-264: the session names the interpreter it ran under, so a receipt names it without anyone reading a process list (msg-157 section 5).
[pscustomobject]@{ script = $MyInvocation.MyCommand.Name; tag = "$Tag"; python = $py; started = (Get-Date).ToString('o') } | ConvertTo-Json | Set-Content -Encoding UTF8 (Join-Path $log 'session_info.json')
# The 22-frame dump keeps its historical name; any other length gets the frame count in it, so a longer run never overwrites it.
# A forced engine attention is part of the name: it is a different function from the same studio setting left alone.
$what = $Attention
if ($ForceEngineAttention) { $what = "${Attention}_forced_${ForceEngineAttention}" }
$noiseText = $EngineNoise.ToString("R", [System.Globalization.CultureInfo]::InvariantCulture)
if ($EngineNoise -gt 0) { $what = "${what}_noise${noiseText}" }
if ($DumpName) { $dump = Join-Path $root "Temp\golden\${DumpName}_latents.pt" }
elseif ($Frames -eq 22) { $dump = Join-Path $root "Temp\golden\h3_short_legacy_${what}_latents.pt" }
else { $dump = Join-Path $root "Temp\golden\h3_f${Frames}_legacy_${what}_latents.pt" }
$model = $Model
$prompt = 'a red bicycle rolling down a cobbled street at sunset, brass bell ringing twice, camera tracking alongside, warm rim light, fine dust in the air'

if (Get-Process zethus-core -ErrorAction SilentlyContinue) { "a zethus-core is running: the job would take the native route; refusing"; exit 4 }
. "$PSScriptRoot\gateway_guard.ps1"      # Test-NoZethusPython, Start-OwnGateway, Stop-OwnGateway: a session stops only a gateway it started (Z-195)
if (Get-NetTCPConnection -LocalPort 31100 -State Listen -ErrorAction SilentlyContinue) { "something already listens on 31100; refusing"; exit 4 }
if (-not (Test-NoZethusPython)) { exit 4 }

python tools/ops/gpu_lease.py status 2>&1 | Out-File "$log\lease_status_before.txt"
python tools/ops/gpu_lease.py acquire --agent cursor --task "legacy H3 reference, attention $what, $Frames frames ($Tag)" --min-dedicated-mb 16000 --min-shared-mb 3500 --ttl 60
if ($LASTEXITCODE -ne 0) { "lease not acquired (exit $LASTEXITCODE): not starting anything"; exit 3 }

$failed = $false
try {
    Remove-Item Env:HIP_VISIBLE_DEVICES, Env:CUDA_VISIBLE_DEVICES -ErrorAction SilentlyContinue
    Remove-Item $dump -ErrorAction SilentlyContinue
    $env:ZETHUS_GPU_LEASE_HELD = '1'
    $env:ZETHUS_PYTHON = $py
    $env:WGP_H3_DUMP_LATENTS = $dump
    $savedPythonPath = $env:PYTHONPATH
    $shimmed = [bool]$ForceEngineAttention -or $EngineNoise -gt 0
    if ($ForceEngineAttention) { $env:ZETHUS_ENGINE_ATTENTION = $ForceEngineAttention }
    if ($EngineNoise -gt 0) { $env:ZETHUS_ENGINE_NOISE = $noiseText }
    if ($shimmed) {
        $env:PYTHONPATH = (Join-Path $PSScriptRoot "engine_attention_shim") + $(if ($savedPythonPath) { ";$savedPythonPath" } else { "" })
    }
    $env:TEMP = Join-Path $root 'Temp'; $env:TMP = $env:TEMP; $env:TMPDIR = $env:TEMP

    "--- gateway"
    Start-OwnGateway "$log\gateway_start.log"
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
    Remove-Item Env:ZETHUS_ENGINE_ATTENTION, Env:ZETHUS_ENGINE_NOISE -ErrorAction SilentlyContinue
    if ($shimmed) { if ($savedPythonPath) { $env:PYTHONPATH = $savedPythonPath } else { Remove-Item Env:PYTHONPATH -ErrorAction SilentlyContinue } }
    [void](Stop-OwnGateway)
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
        "--- legacy $what against the Z-143 anchor"
        & $py native\tools\h3_latent_compare.py --candidate $dump --anchor $anchor --out (Join-Path $root "outputs\receipts\$(Get-Date -Format 'yyyyMMdd-HHmmss')_${Tag}_vs_veda_anchor.json")
    }
    if ($Native) {
        "--- native run against legacy ${what}: the pipeline alone"
        & $py native\tools\h3_latent_compare.py --video (Join-Path $Native 'video_latent.safetensors') --audio (Join-Path $Native 'audio_latent.safetensors') `
            --anchor $dump --out (Join-Path $root "outputs\receipts\$(Get-Date -Format 'yyyyMMdd-HHmmss')_${Tag}_native_vs_legacy.json")
    }
} else {
    "no dump at ${dump}: the worker did not write one (check $log\gateway.log)"
}

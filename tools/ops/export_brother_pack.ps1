<#
.SYNOPSIS
    Exports the complete standalone model pack for Zethus to a specified destination directory or external drive.
.DESCRIPTION
    Packages all required image, video, prompt enhancer, text encoder, VAE, LoRA, and upscaler models into the
    exact directory structure required by Zethus without creating temporary local duplicate files.
.PARAMETER Destination
    Target folder (e.g. E:\Zethus_Pack or \\NAS\Share\Zethus_Pack)
.PARAMETER Mode
    Packaging mode: 'Copy' (default), 'Hardlink' (same volume, instant, 0 extra space), or 'Symlink' (requires dev mode/elevation).
#>

param (
    [Parameter(Mandatory = $true)]
    [string]$Destination,
    [ValidateSet("Copy", "Hardlink", "Symlink")]
    [string]$Mode = "Copy"
)

$ErrorActionPreference = "Stop"

$Manifest = @(
    # --- Prompt Enhancer & Tokenizer Sidecars ---
    @{ Src = "G:\1ai\Zethus\ckpts\Qwen3_5_9B_Abliterated\Qwen3.8-9B-Uncensored-Heretic-Q4_K_M.gguf"; Dst = "ckpts\Qwen3_5_9B_Abliterated\Qwen3.8-9B-Uncensored-Heretic-Q4_K_M.gguf"; Desc = "Text Prompt Enhancer" },
    @{ Src = "G:\1ai\Zethus\ckpts\Qwen3_5_9B_Abliterated\chat_template.jinja"; Dst = "ckpts\Qwen3_5_9B_Abliterated\chat_template.jinja"; Desc = "Qwen 3.8/3.5 Chat Template" },
    @{ Src = "G:\1ai\Zethus\ckpts\Qwen3_5_9B_Abliterated\config.json"; Dst = "ckpts\Qwen3_5_9B_Abliterated\config.json"; Desc = "Qwen 3.8/3.5 Config" },
    @{ Src = "G:\1ai\Zethus\ckpts\Qwen3_5_9B_Abliterated\tokenizer.json"; Dst = "ckpts\Qwen3_5_9B_Abliterated\tokenizer.json"; Desc = "Qwen 3.8/3.5 Tokenizer" },
    @{ Src = "G:\1ai\Zethus\ckpts\Qwen3_5_9B_Abliterated\tokenizer_config.json"; Dst = "ckpts\Qwen3_5_9B_Abliterated\tokenizer_config.json"; Desc = "Qwen 3.8/3.5 Tokenizer Config" },
    @{ Src = "G:\1ai\Zethus\ckpts\Qwen3_5_9B_Abliterated\vocab.json"; Dst = "ckpts\Qwen3_5_9B_Abliterated\vocab.json"; Desc = "Qwen 3.8/3.5 Vocab" },
    
    # --- Image Models ---
    @{ Src = "G:\1ai\Zethus\ckpts\NoctQ_V4_int8_convrot.safetensors"; Dst = "ckpts\qwen_2_1\NoctQ_V4_int8_convrot.safetensors"; Desc = "Qwen 2.1 Turbo Noct-Q Base" },
    @{ Src = "G:\1ai\Zethus\ckpts\qwen_vae.safetensors"; Dst = "ckpts\vae\qwen_vae.safetensors"; Desc = "Qwen / Krea Image VAE" },
    @{ Src = "G:\1ai\Zethus\ckpts\Qwen3-VL-4B-Instruct\Qwen3-VL-4B-Instruct_text_bf16.safetensors"; Dst = "ckpts\encoders\Qwen3-VL-4B-Instruct\Qwen3-VL-4B-Instruct_text_bf16.safetensors"; Desc = "Qwen 2.1 Text Encoder" },
    @{ Src = "G:\1ai\Zethus\ckpts\KreaNoct_V4_int8_convrot.safetensors"; Dst = "ckpts\krea\KreaNoct_V4_int8_convrot.safetensors"; Desc = "Krea 2 Turbo Noct Base" },
    @{ Src = "G:\1ai\Zethus\loras\krea2\krea2_identity_edit_v2.safetensors"; Dst = "loras\krea2\krea2_identity_edit_v2.safetensors"; Desc = "Krea 2 Identity LoRA" },
    @{ Src = "G:\1ai\Zethus\ckpts\Qwen3_5_9B_Abliterated\Qwen3.5-9B-Abliterated_quanto_bf16_int8.safetensors"; Dst = "ckpts\encoders\Qwen3_5_9B_Abliterated\Qwen3.5-9B-Abliterated_quanto_bf16_int8.safetensors"; Desc = "Krea 2 Text Encoder" },
    
    # --- Video Models: LTX 2.3 & 2.5 ---
    @{ Src = "G:\1ai\Zethus\ckpts\ltxv23_uncensored_v1.4_Q6_K.gguf"; Dst = "ckpts\ltx_video\ltx_2_3\ltxv23_uncensored_v1.4_Q6_K.gguf"; Desc = "LTX 2.3 22B Uncensored Q6_K" },
    @{ Src = "G:\1ai\Zethus\ckpts\gemma-3-12b-it-qat-q4_0-unquantized\gemma-3-12b-it-qat-q4_0-unquantized_quanto_bf16_int8.safetensors"; Dst = "ckpts\encoders\gemma-3-12b-it-qat-q4_0-unquantized\gemma-3-12b-it-qat-q4_0-unquantized_quanto_bf16_int8.safetensors"; Desc = "LTX 2.3 Gemma 3 Encoder" },
    @{ Src = "G:\1ai\Zethus\ckpts\ltx-2.3-22b_PrunaAI_vae.safetensors"; Dst = "ckpts\vae\ltx-2.3-22b_PrunaAI_vae.safetensors"; Desc = "LTX 2.3 PrunaAI VAE" },
    @{ Src = "G:\1ai\Zethus\ckpts\ltx-2.3-22b_audio_vae.safetensors"; Dst = "ckpts\vae\ltx-2.3-22b_audio_vae.safetensors"; Desc = "LTX 2.3 Audio VAE" },
    @{ Src = "G:\1ai\Zethus\ckpts\ltx-2.3-22b_embeddings_connector.safetensors"; Dst = "ckpts\ltx_video\ltx_2_3\ltx-2.3-22b_embeddings_connector.safetensors"; Desc = "LTX 2.3 Text Connector" },
    @{ Src = "G:\1ai\Zethus\ckpts\ltx-2.3-22b_text_embedding_projection.safetensors"; Dst = "ckpts\ltx_video\ltx_2_3\ltx-2.3-22b_text_embedding_projection.safetensors"; Desc = "LTX 2.3 Text Projection" },
    @{ Src = "G:\1ai\Zethus\ckpts\ltx-2.3-spatial-upscaler-x2-1.1.safetensors"; Dst = "ckpts\upscalers\ltx-2.3-spatial-upscaler-x2-1.1.safetensors"; Desc = "LTX 2.3 Spatial Upscaler" },
    @{ Src = "G:\1ai\Zethus\ckpts\ltx25_uncensored_v1.1-Q6_K.gguf"; Dst = "ckpts\ltx_video\ltx_2_5\ltx25_uncensored_v1.1-Q6_K.gguf"; Desc = "LTX 2.5 Extreme Uncensored Q6_K" },
    @{ Src = "G:\1ai\Zethus\ckpts\ltx-2.5-22b-distilled_diffusion_model_int8_convrot.safetensors"; Dst = "ckpts\ltx_video\ltx_2_5\ltx-2.5-22b-distilled_diffusion_model_int8_convrot.safetensors"; Desc = "LTX 2.5 22B Distilled Base" },
    @{ Src = "G:\1ai\Zethus\ckpts\gemma4-12b-ltx-v1\gemma4-12b-ltx-v1_int8_convrot.safetensors"; Dst = "ckpts\encoders\gemma4-12b-ltx-v1\gemma4-12b-ltx-v1_int8_convrot.safetensors"; Desc = "LTX 2.5 Gemma 4 Encoder" },
    @{ Src = "G:\1ai\Zethus\ckpts\gemma4-12b-ltx-v1\config.json"; Dst = "ckpts\encoders\gemma4-12b-ltx-v1\config.json"; Desc = "Gemma 4 Config" },
    @{ Src = "G:\1ai\Zethus\ckpts\gemma4-12b-ltx-v1\tokenizer.json"; Dst = "ckpts\encoders\gemma4-12b-ltx-v1\tokenizer.json"; Desc = "Gemma 4 Tokenizer" },
    @{ Src = "G:\1ai\Zethus\ckpts\gemma4-12b-ltx-v1\tokenizer_config.json"; Dst = "ckpts\encoders\gemma4-12b-ltx-v1\tokenizer_config.json"; Desc = "Gemma 4 Tokenizer Config" },
    @{ Src = "G:\1ai\Zethus\ckpts\gemma4-12b-ltx-v1\chat_template.jinja"; Dst = "ckpts\encoders\gemma4-12b-ltx-v1\chat_template.jinja"; Desc = "Gemma 4 Chat Template" },
    @{ Src = "G:\1ai\Zethus\ckpts\ltx-2.5-22b_diffusion_video_vae_bf16.safetensors"; Dst = "ckpts\vae\ltx-2.5-22b_diffusion_video_vae_bf16.safetensors"; Desc = "LTX 2.5 Video VAE" },
    @{ Src = "G:\1ai\Zethus\ckpts\ltx-2.5-22b_audio_vae_bf16.safetensors"; Dst = "ckpts\vae\ltx-2.5-22b_audio_vae_bf16.safetensors"; Desc = "LTX 2.5 Audio VAE" },
    @{ Src = "G:\1ai\Zethus\ckpts\ltx-2.5-22b_video_embeddings_connector_int8_convrot.safetensors"; Dst = "ckpts\ltx_video\ltx_2_5\ltx-2.5-22b_video_embeddings_connector_int8_convrot.safetensors"; Desc = "LTX 2.5 Video Connector" },
    @{ Src = "G:\1ai\Zethus\ckpts\ltx-2.5-22b_audio_embeddings_connector_int8_convrot.safetensors"; Dst = "ckpts\ltx_video\ltx_2_5\ltx-2.5-22b_audio_embeddings_connector_int8_convrot.safetensors"; Desc = "LTX 2.5 Audio Connector" },
    @{ Src = "G:\1ai\Zethus\ckpts\ltx-2.5-22b_text_embedding_projection_bf16.safetensors"; Dst = "ckpts\ltx_video\ltx_2_5\ltx-2.5-22b_text_embedding_projection_bf16.safetensors"; Desc = "LTX 2.5 Text Projection" },
    
    # --- Video Models: MiniMax H3 ---
    @{ Src = "G:\1ai\Zethus\ckpts\FastH3-Omni-8-Step-V1-pruned_rank8_int8_convrot.safetensors"; Dst = "ckpts\minimax_h3\FastH3-Omni-8-Step-V1-pruned_rank8_int8_convrot.safetensors"; Desc = "FastH3 Omni 8-Step Base" },
    @{ Src = "G:\1ai\Zethus\ckpts\10Eros_Max_H3_FL2VA-NVFP4-HQ.safetensors"; Dst = "ckpts\minimax_h3\10Eros_Max_H3_FL2VA-NVFP4-HQ.safetensors"; Desc = "MiniMax H3 NVFP4 HQ Base" },
    @{ Src = "G:\1ai\Zethus\ckpts\Qwen3-VL-32B-Instruct\qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"; Dst = "ckpts\encoders\Qwen3-VL-32B-Instruct\qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"; Desc = "MiniMax H3 Text Encoder (AWQ)" },
    @{ Src = "G:\1ai\Zethus\ckpts\minimax_h3\minimax_h3_t2va_veda_predictor_int8_convrot.safetensors"; Dst = "ckpts\minimax_h3\minimax_h3_t2va_veda_predictor_int8_convrot.safetensors"; Desc = "MiniMax H3 Veda Predictor" },
    @{ Src = "G:\1ai\Zethus\ckpts\minimax_h3\minimax_h3_video_vae_int8_convrot.safetensors"; Dst = "ckpts\vae\minimax_h3_video_vae_int8_convrot.safetensors"; Desc = "MiniMax H3 Video VAE" },
    @{ Src = "G:\1ai\Zethus\ckpts\MiniMax-H3-audio_vae_fp32.safetensors"; Dst = "ckpts\vae\MiniMax-H3-audio_vae_fp32.safetensors"; Desc = "MiniMax H3 Audio VAE" },
    
    # --- Upscaler ---
    @{ Src = "S:\Zethus\ckpts\upscalers\4xNomos2_hq_mosr.safetensors"; Dst = "ckpts\upscalers\4xNomos2_hq_mosr.safetensors"; Desc = "Fast 4xNomos2 Upscaler" }
)

Write-Host "============================================================"
Write-Host "Zethus Standalone Model Bundle Packager"
Write-Host "Destination: $Destination"
Write-Host "Mode: $(if ($SymlinkOnly) { 'Symlink/Junction' } else { 'Direct Copy' })"
Write-Host "Total Items: $($Manifest.Count)"
Write-Host "============================================================"

if (-not (Test-Path $Destination)) {
    New-Item -ItemType Directory -Path $Destination -Force | Out-Null
}

$CopiedBytes = 0
foreach ($Item in $Manifest) {
    $Src = $Item.Src
    $Dst = Join-Path $Destination $Item.Dst
    $Desc = $Item.Desc
    
    if (-not (Test-Path $Src)) {
        Write-Warning "Source not found: $Src ($Desc)"
        continue
    }
    
    $DstDir = Split-Path $Dst -Parent
    if (-not (Test-Path $DstDir)) {
        New-Item -ItemType Directory -Path $DstDir -Force | Out-Null
    }
    
    $Size = (Get-Item $Src).Length
    $SizeGB = [math]::Round($Size / 1GB, 2)
    Write-Host "[$SizeGB GB] $Desc -> $($Item.Dst)"
    
    if ($Mode -eq "Symlink") {
        if (Test-Path $Dst) { Remove-Item $Dst -Force }
        New-Item -ItemType SymbolicLink -Path $Dst -Target $Src | Out-Null
    } elseif ($Mode -eq "Hardlink") {
        if (Test-Path $Dst) { Remove-Item $Dst -Force }
        New-Item -ItemType HardLink -Path $Dst -Target $Src | Out-Null
    } else {
        Copy-Item -Path $Src -Destination $Dst -Force
    }
    $CopiedBytes += $Size
}

$TotalGB = [math]::Round($CopiedBytes / 1GB, 2)
Write-Host "============================================================"
Write-Host "Packaging complete: $TotalGB GB transferred to $Destination"
Write-Host "============================================================"

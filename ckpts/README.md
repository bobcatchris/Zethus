# Zethus Checkpoint Directory (`ckpts/`)

This directory contains model checkpoints, encoders, and support weights for Project Zethus.

## Model Families Layout

```text
ckpts/
  wan_2_2/
    wan2.2_image2video_14B_high_quanto_mbf16_int8.safetensors
    wan2.2_image2video_14B_low_quanto_mbf16_int8.safetensors
    Wan2.2_VAE.safetensors
    lightvaew2_1.safetensors
  ltx_video/
    ltx_2_5/
      ltx-2.5-22b-distilled_diffusion_model_int8_convrot.safetensors
      ltx-2.5-22b_video_vae_bf16.safetensors
      ltx-2.5-22b_audio_vae_bf16.safetensors
      ltx-2.5-22b_vocoder_bf16.safetensors
      ltx-2.5-22b_text_embedding_projection_bf16.safetensors
      ltx-2.5-22b_video_embeddings_connector_bf16.safetensors
      ltx-2.5-22b_video_embeddings_connector_int8_convrot.safetensors
      ltx-2.5-22b_audio_embeddings_connector_bf16.safetensors
      ltx-2.5-22b_audio_embeddings_connector_int8_convrot.safetensors
    ltx_2_3/
      ltx-2.3-22b-distilled_diffusion_model_quanto_int8.safetensors
      ltx-2.3-22b-distilled-1.1_diffusion_model_quanto_bf16_int8.safetensors
      ltx-2.3-22b-distilled-Q4_K_M_light.gguf
      ltx-2.3-22b-distilled-Q4_K_M_lightR.gguf
      ltxv23_uncensored_v1.4_Q6_K.gguf
      ltx-2.3-22b_vae.safetensors
      ltx-2.3-22b_audio_vae.safetensors
      ltx-2.3-22b_vocoder.safetensors
    upscalers/
      ltx-2.5-spatial-upscaler-x2-1.0_bf16.safetensors
      ltx-2.5-temporal-upscaler-x2-1.0_bf16.safetensors
      ltx-2.3-spatial-upscaler-x2-1.1.safetensors
      ltx-2.3-temporal-upscaler-x2-1.0.safetensors
      rife4.26.pkl
  qwen_2_1/
    qwen-image-2.1-turbo-int8-convrot.safetensors
    qwen_image_21_turbo_7B_int8_convrot.safetensors
    qwen_image_21_7B_int8_convrot.safetensors
    qwen_vae.safetensors
    qwen_vae_config.json
  minimax_h3/
    MiniMax-H3-FL2VA_int8_convrot.safetensors
    10Eros_Max_H3_FL2VA-NVFP4-HQ.safetensors
    minimax_h3_fl2va_pdd_8step_heads_bf16.safetensors
    MiniMax-H3-video_vae_fp16.safetensors
    MiniMax-H3-audio_vae_fp32.safetensors
  sulphur/
    sulphur_dev_fp8mixed.safetensors
    flux_vae.safetensors
  encoders/
    umt5-xxl/
    gemma4-12b-ltx-v1/
    gemma-2-2b-it/
    gemma-3-12b-it-qat-q4_0-unquantized/
    Qwen3_5_4B_Abliterated/
    Qwen3_5_9B_Abliterated/
    Qwen3-VL-4B-Instruct/
    Qwen3-VL-8B-Instruct/
    Qwen3-VL-32B-Instruct/
    chinese-wav2vec2-base/
    wav2vec/
    minimax_h3/
    xlm-roberta-large/
  support/
    depth/
    pose/
    mask/
    rembg/
```

## Presets
Model generation presets are stored as JSON files under `backend/app/presets/`.
The backend dynamically reads them via `GET /api/v1/presets`.

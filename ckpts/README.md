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
  krea/                    # Krea 2: Turbo and RAW from the vendor release, Noct V4 linked (see krea/README.md)
    KreaNoct_V4_int8_convrot.safetensors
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
  upscalers/
    4xNomos2_hq_mosr.safetensors        # the fast 4x upscaler (17 MB); fetched by tools/ops/fetch_mosr.py
```

## Fast upscaler weights (`upscalers/4xNomos2_hq_mosr.safetensors`)

The Stage's **Upscale** action (`POST /api/v1/upscale`, mode `fast4x`) enlarges a still 4x and a clip 2x with
a 17 MB super-resolution network instead of rendering the picture again: skin texture and lettering are kept,
not redrawn. Fetch the file once (the script checks the download against a pinned SHA-256 and the tensors
against the network's layout):

```powershell
python tools/ops/fetch_mosr.py
```

| | |
| --- | --- |
| Weights | `4xNomos2_hq_mosr` by Philip Hofmann (Phhofm), trained on the Nomos2 dataset |
| Weights licence | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) - attribution required |
| Architecture | MoSR by umzi2, built on the neosr framework - Apache-2.0 (the network is re-implemented in `backend/app/engine/mosr.py`) |
| Source | `https://github.com/Phhofm/models/releases/tag/4xNomos2_hq_mosr` |
| Changes made | the container was converted from `.pth` to `.safetensors`; the tensors are the author's, unchanged (`tools/ops/fetch_mosr.py` records the licence, source and source hash in the file header) |

Every file the action writes carries the credit line: `Upscaled 4x with 4xNomos2_hq_mosr by Philip Hofmann
(CC BY 4.0)` (PNG `Comment` text chunk, MP4 `comment` tag).

What to expect (measured, see `outputs/receipts/mosr/`):

- Type and cut-out edges gain the most: lettering at 14 px and taller in the source comes back clean, and
  sharper than a bicubic or Lanczos enlargement. Lettering under about 10 px in the source is not recoverable;
  the network invents plausible but wrong glyphs there.
- Photographic content comes back sharper with more fine texture than the generated source, and scores lower
  than a bicubic enlargement on pixel-fidelity metrics (PSNR/SSIM): it adds detail rather than reproducing the
  soft source. Near-white and near-black areas are pushed toward pure white and black.
- Results are held to 8192 px (stills) / 4096 px (clips) on the longest edge; a smaller factor is the 4x
  result reduced with Lanczos. Transparency is kept: the colour planes are enlarged by the network, the alpha
  plane by Lanczos.

## Presets
Model generation presets are stored as JSON files under `backend/app/presets/`.
The backend dynamically reads them via `GET /api/v1/presets`.

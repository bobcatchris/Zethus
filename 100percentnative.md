# 100% Native C++ Handoff & Execution Plan (`100percentnative`)

**Date:** 2026-11-14  
**Repo:** `S:/Zethus` (`main` at `551eb201` + uncommitted spatial-outpaint & Krea2 UI/bridge fixes)  
**Target:** Eliminate the Python inference worker (`worker.py` / PyTorch / MMGP / Comfy-Kitchen / Triton) completely. Every tokenizer, text/vision encoder, DiT, VAE, vocoder, LoRA loader, image/mask/outpaint preprocessor, sampler, and media exporter runs **100% in C++20 / HIP / CUDA** inside [`zethus-core`](S:/Zethus/native/core/CMakeLists.txt) and its plugin DLLs — modeled after the pure-C/C++ architecture proven in [`leejet/stable-diffusion.cpp`](https://github.com/leejet/stable-diffusion.cpp).  
**Primary GPU Baseline:** AMD Radeon RX 7900 XTX (`windows+gfx1100`, 24 GB VRAM, WDDM 3.2, `20,876 MB` Profile 4 cap, `0.0 MB` judged shared spill) + NVIDIA (`cuda`, `sm_120`) + lower-tier GPUs (8 / 12 / 16 GB VRAM).

> **No-BS Rule:** Previous docs ([`docs/ALL_MODELS_NATIVE_PLAN.md`](S:/Zethus/docs/ALL_MODELS_NATIVE_PLAN.md)) and commits (`9050e3ea`) left broken stubs and optimistic prose behind. Every claim below is verified against actual files on disk on `2026-11-14`. Nothing counts as "native" until C++ loads real weights, executes real tensor math on GPU, writes real `.png`/`.mp4` media, passes golden parity + cancel `< 250 ms` + `0.0 MB` spill, and passes [`tools/ops/native_receipt_judge.py`](S:/Zethus/tools/ops/native_receipt_judge.py) with **zero Python worker involvement**.

---

## 1. Ground-Truth Audit: Where Zethus Actually Stands Today

**0 out of 16 model families run 100% in C++ end-to-end.**  
Source of truth: [`backend/app/engine/ipc/native_routes.json`](S:/Zethus/backend/app/engine/ipc/native_routes.json) (corrected by the `2026-11-14` truth pass) and [`native/core/src/`](S:/Zethus/native/core/CMakeLists.txt).

### 1.1 Per-Family Truth Table (`windows+gfx1100`)

| Family | `native_routes.json` State | Execution Mode Today | Real C++ Components Already Built | Still Running in Python / Stubbed / Missing |
| :--- | :--- | :--- | :--- | :--- |
| `ltx25_distilled` | `memory_verified` | `hybrid` | LTX DiT, text proj & connectors ([`ltx25_text.cpp`](S:/Zethus/native/core/src/ltx25_text.cpp)), upscaler, video VAE, audio VAE, vocoder, LoRA branches ([`ltx25_adapters.cpp`](S:/Zethus/native/core/src/ltx25_adapters.cpp)), FFmpeg mux | **Gemma 4 12B text encoder + tokenizer** (`hybrid_components: ["text_encoder"]`); `"auto"` attention uses `sdpa` instead of `flash`; I2V/FL2V/mask/guide/outpaint/camera conditioning rejected or Python-only |
| `ltx25_uncensored` | `e2e_verified` (`<= 6,656` stage-2 tokens) | `hybrid` (legacy above 121f @ 832x512) | Same as `ltx25_distilled` + native `DEQUANT_Q6_K` GGUF transformer | **Gemma 4 12B text encoder + tokenizer**; fails/spills above 121f @ 832x512; cancel measured `264 ms` (`> 250 ms` limit); no LoRA route accepted |
| `ltx23_distilled` | `e2e_verified` | `hybrid` | Shared [`ltx25_pipeline.cpp`](S:/Zethus/native/core/src/ltx25_pipeline.cpp) two-stage + ConvRot INT8 | **Gemma 3 12B text encoder + tokenizer** (`text_encoder` staged by Python) |
| `ltx23_uncensored` | `e2e_verified` | `hybrid` | Shared `ltx25_pipeline` + GGUF `Q6_K` | **Gemma 3 12B text encoder + tokenizer** (`text_encoder` staged by Python) |
| `sulphur` | `e2e_verified` | `hybrid` | Shared `ltx25_pipeline` + FP8 host-dequant (`W8A16`) in [`ltx25_weights.cpp`](S:/Zethus/native/core/src/ltx25_weights.cpp) | **Gemma 3 12B text encoder + tokenizer**; host FP8 dequant instead of GPU kernel; missing native conditioning |
| `h3_fl2va` | `e2e_verified` | `hybrid` | H3 DiT ([`h3_transformer.cpp`](S:/Zethus/native/core/src/h3_transformer.cpp)), PDD, Veda sparse attn ([`h3_veda.cpp`](S:/Zethus/native/core/src/h3_veda.cpp)), `FLASH_ATTN` | **Qwen3-VL-32B text/vision encoder**, **noise tape**, **keyframe VAE encode**, **H3 Video VAE decode**, **H3 Audio VAE decode**, **FFmpeg mux** all in Python |
| `h3_eros` | `e2e_verified` | `hybrid` | H3 DiT + NVFP4 host dequant + Veda sparse attn | Same 3 Python components (`text_encoder`, `video_vae`, `audio_vae`) + NVFP4 dequant runs on host CPU instead of GPU |
| `h3_fasth3_omni` | `memory_verified` | `hybrid` | H3 DiT + VSA sparse attn ([`h3_vsa.cpp`](S:/Zethus/native/core/src/h3_vsa.cpp)) + multi-ref latent packing | Same 3 Python components (`text_encoder`, `video_vae`, `audio_vae`) + Python ref-image encoding |
| `h3_fasth3_omni_w4a8` | `memory_verified` | `hybrid` | H3 DiT + native HIP W4A8 kernel ([`zethus_w4a8_kernels.hip`](S:/Zethus/backend/app/kernels/src/zethus_w4a8_kernels.hip)) + VSA | Same `hybrid_components` in [`native_routes.json`](S:/Zethus/backend/app/engine/ipc/native_routes.json#L91-L96); no C++ `qwen3vl` or H3 VAEs in `native/core` on `main`; missing cancel leg (`<= 22f` only) |
| `wan22` | `build_verified` (demoted) | **Legacy Python** | [`wan22_pipeline.cpp`](S:/Zethus/native/core/src/wan22_pipeline.cpp), 40-block dual-expert DiT, UMT5 forward ([`wan22_text.cpp`](S:/Zethus/native/core/src/wan22_text.cpp)), Wan VAE enc/dec, Philox noise, `FLASH_ATTN` wired | **Gated closed** by `ZETHUS_WAN22_ROUTE=open` in [`ipc_engine.cpp:2302`](S:/Zethus/native/core/src/ipc_engine.cpp#L2302-L2306); still requires Python to stage `input_ids`/`attention_mask` (no C++ SentencePiece) & `pixel_values` `[1,3,H,W]` safetensors; GPU window (`<= 93.67 s`) in [`handoff.md`](S:/Zethus/handoff.md) pending; lacks T2V/LoRAs/outpaint |
| `qwen21_base` | `build_verified` (demoted) | **Legacy Python** | Only [`models::dit2d::plan`](S:/Zethus/native/models/src/dit2d.cpp) (dimension snap + step count) & manifest metadata | **100% NO-OP STUB** ([`dit2d_pipeline.cpp`](S:/Zethus/native/core/src/dit2d_pipeline.cpp#L15-L55)) — no weights, no Qwen3-VL-8B, no Qwen 2.1 DiT, no Qwen VAE, no PNG output |
| `qwen21_turbo` | `build_verified` (demoted) | **Legacy Python** | Same (`plan` only) | **100% NO-OP STUB** |
| `qwen21_noctq` | `build_verified` (demoted) | **Legacy Python** | Same (`plan` only) | **100% NO-OP STUB** |
| `krea_noct` | `build_verified` (demoted) | **Legacy Python** | Same (`plan` only) | **100% NO-OP STUB** — no Qwen3-VL-4B text/vision, no `SingleStreamDiT`, no Wan2.1 VAE, no Edit/Style/Pose LoRAs, no flow img2img |
| `krea2_turbo` | `build_verified` (demoted) | **Legacy Python** | Same (`plan` only) | **100% NO-OP STUB** |
| `krea2_raw` | `build_verified` (demoted) | **Legacy Python** | Same (`plan` only) | **100% NO-OP STUB** |

### 1.2 Explicit Stubs & Misleading Artifacts That Must Be Replaced (Not Built On)

1. **`Dit2dPipeline::run` ([`native/core/src/dit2d_pipeline.cpp:15-55`](S:/Zethus/native/core/src/dit2d_pipeline.cpp#L15-L55)):**  
   Loops `0..plan.steps` checking `cancel()`, computes zero tensors, writes no PNG file, and returns a hardcoded `peak_memory_bytes = 2 GB`.
2. **`Qwen9bEngine` ([`native/core/src/qwen9b_text.cpp:125-268`](S:/Zethus/native/core/src/qwen9b_text.cpp#L125-L268)):**  
   - Opens `Qwen3.5-9B-Abliterated_quanto_bf16_int8.safetensors` as a handle (`weights_file`) and **never reads a single tensor from it**.  
   - `encode_text()` hashes whitespace-delimited words via FNV-1a (`% vocab_size`) and `encode_ids()` fills output embeddings using `std::mt19937_64` normal noise!  
   - `enhance_prompt()` **does not run any neural network** — it literally concatenates static strings (`", cinematic lighting, detailed atmosphere..."`).  
   - **Architectural bug in commit `9050e3ea`:** Even if `Qwen9bEngine` ran real Qwen3.5-9B weights, a single 9B LLM **cannot** replace each DiT's native text encoder. Every model family's cross-attention / token-refiner expects embeddings from its own trained encoder (`Gemma 4 12B`, `Gemma 3 12B`, `Qwen3-VL-32B`, `Qwen3-VL-8B`, `Qwen3-VL-4B`, `UMT5-XXL`). Qwen3.5-9B is ONLY for **Prompt+ (`enhance_prompt`)**.
3. **Stage Qualification Pre-Registrations ([`native/qualification/stages/*.json`](S:/Zethus/native/qualification/stages/text_qwen3vl_hip_windows_gfx1100.json)):**  
   `text_qwen3vl_hip_windows_gfx1100.json`, `h3_video_vae_hip_windows_gfx1100.json`, and `h3_audio_vae_hip_windows_gfx1100.json` all sit at `build_verified` with `"receipts": []`. Neither Qwen3-VL nor H3 Video/Audio VAE exists in `native/core/src/` on `main` (prior Z-730 receipts came from an external integration tip `Temp/ds/tip`, not `main`).
4. **LTX `"auto"` Attention Path ([`native/core/src/ltx25_pipeline.cpp:994`](S:/Zethus/native/core/src/ltx25_pipeline.cpp#L994)):**  
   `model_options.flash_attn = job.attention == "flash";` — when the UI/gateway sends `"auto"`, LTX 2.5/2.3/Sulphur still falls back to unfused `heads_split -> score GEMM -> softmax_rows -> values GEMM -> heads_merge` SDPA (whereas [`wan22_pipeline.cpp:252`](S:/Zethus/native/core/src/wan22_pipeline.cpp#L252) defaults `"auto"` to `FLASH_ATTN`).
5. **Pre/Post-Processing Still Trapped in Python:**  
   - Base64/PNG/JPEG/WebP image decoding, alpha preservation, aspect-ratio resize, **spatial outpainting outward canvas expansion** (`_outpaint_canvas_and_mask`), inpaint mask processing, and DWPose skeleton extraction ([`backend/app/engine/krea_pose.py`](S:/Zethus/backend/app/engine/krea_pose.py)) all live in Python.  
   - Hybrid IPC staging writes multi-hundred-MB `.safetensors` files to `Temp/ipc_staging/` between Python and `zethus-core` ([`backend/app/engine/ipc/staging.py`](S:/Zethus/backend/app/engine/ipc/staging.py)).

---

## 2. Why `stable-diffusion.cpp` Works — And Our Exact C++ Target Architecture

The user cited [`leejet/stable-diffusion.cpp`](https://github.com/leejet/stable-diffusion.cpp) because it proves the exact thesis: **one C/C++ runtime can execute modern flow-matching DiTs (including Krea 2 + Qwen3-VL-4B + Wan 2.1 VAE + INT8 ConvRot + Qwen-Image + Flux + Wan2.2 + LoRAs) directly on HIP/ROCm, CUDA, Vulkan, and CPU with zero Python, zero PyTorch, and tiny RAM/VRAM overhead.**

### 2.1 Architecture Decision: Keep the ABI + Custom RDNA3 Video Kernels, Adopt `ggml` / `stable-diffusion.cpp` Patterns for Everything Missing

Do **not** throw away the working C++/HIP code in `native/` (`zethus_backend_hip.dll`, `zethus_ltx25`, `zethus_h3`, `zethus_wan22_block`) — it already solves the hardest RDNA3 WDDM problems (`flash_rdna3.hip`, `veda_sparse_rdna3.hip`, `vsa_sparse_rdna3.hip`, `zethus_w4a8_kernels.hip`, `DEQUANT_Q6_K`, `ROTATE_QUANT_INT8`, `DEQUANT_ACC`, `SWIGLU_ACC`, sub-250 ms cooperative cancel). Instead, unify `zethus-core` into a **single zero-Python C++ inference engine** using one of two clean C++ paths for the missing frontends and 2D DiTs:

- **ABI Rule:** Keep [`native/abi/include/zethus/abi/backend.h`](S:/Zethus/native/abi/include/zethus/abi/backend.h) (C ABI v1.18) backwards-compatible (`struct_size` bump only if adding ops like `CONV_2D`, `RMS_NORM_QKV`, `NVFP4_DEQUANT`, `FP8_DEQUANT`, `CLIP_U8_EXPORT` — never break existing ABI 1.0–1.18 structs).
- **Recommended Strategy (`sd.cpp`-style C++20 self-contained runtime inside `native/`):**
  1. **Native C++ Tokenizers (`native/tokenizers/`):** Pure C++20 BPE (`tokenizer.json` HuggingFace JSON / Tiktoken / Qwen2-VL byte-level BPE) + SentencePiece Unigram (`tokenizer.model` protobuf parser / `spiece.model` for Gemma 3, Gemma 4, UMT5). Zero Python `transformers` / `sentencepiece`.
  2. **Native C++ Image & Mask Processing (`native/media/`):** Header-only `stb_image.h` + `stb_image_write.h` + `stb_image_resize2.h` (or `libpng`/`libwebp` + `ffmpeg` subprocess/libav) for PNG/JPEG/WebP encode/decode, RGBA alpha handling, Lanczos/Bicubic resize, **spatial outpainting outward expansion**, mask feathering/inversion, and raw H264/AAC muxing.
  3. **Native C++ Pose Extraction (`native/vision/`):** Either C++ ONNX Runtime (`onnxruntime.dll` C API — zero Python) for DWPose `yolox_l` + `dw-ll_ucoco_384` OR lightweight `ggml` inference of DWPose weights.
  4. **Native C++ Encoders & 2D DiTs (`native/core/` + `native/backends/`):**
     - **Option 1 (Fastest path for `dit2d` + Qwen3-VL / Gemma, exact `stable-diffusion.cpp` parity):** Vendor/link a clean C++ static library (`ggml` + `ggml-hip` / `ggml-cuda` OR `stable-diffusion.cpp` core graph modules wrapped behind [`Dit2dPipeline`](S:/Zethus/native/core/src/dit2d_pipeline.cpp) and a shared `TextEncoderRegistry`) so `krea2` (`SingleStreamDiT` + `Qwen3-VL-4B` + `Wan2.1 VAE` + `int8_convrot` + Edit/Style/Pose LoRAs), `qwen21` (`QwenImage21Transformer2DModel` + `Qwen3-VL-8B` + `qwen_vae`), `gemma3/4`, and `qwen3.5-9b` run immediately in C++ with battle-tested `.gguf` and `.safetensors` loaders — while strictly enforcing Zethus's `poll_site` cancel checks between blocks/steps and DXGI/HIP VRAM budget accounting so shared spill stays `0.0 MB`.
     - **Option 2 (Unified Zethus ABI path):** Implement `Qwen3VLModel`, `GemmaModel`, `Qwen9bTransformer`, `SingleStreamDiT` (`krea2`), `QwenImage21DiT`, and `H3VideoVae`/`H3AudioVae` directly on `zethus::host::Context` + ABI 1.18 ops (`gemm`, `gemm.int8`, `op.flash_attn`, `op.conv`, `op.row_norm`, `op.head_rope`, `op.swiglu_acc`).
     - **Pragmatic Hybrid (Best engineering trade-off):** Use **Option 2** for H3 VAEs + Wan 2.2 + LTX 2.3/2.5 (where 80–95% of the C++/HIP code and custom RDNA3 kernels already live in `native/core/`), and either **Option 1 (`ggml`/GGUF engine embedded cleanly behind C++ interfaces)** or **Option 2** for **Gemma 3/4, Qwen3-VL 4B/8B/32B, Qwen3.5-9B Prompt+, and `Dit2dPipeline` (Krea 2 + Qwen 2.1)** — with a single hard constraint: **0 lines of Python in inference, 0 `.safetensors` staging files between processes, 100% C++ execution inside `zethus-core`.**

### 2.2 End-State Runtime Topology (Zero Python Inference)

```
Before (Today — Hybrid/Python):
  Studio UI -> FastAPI (main.py) -> worker.py (PyTorch/MMGP) -> staging/*.safetensors -> zethus-core.exe -> staging/*.safetensors -> worker.py (VAE/FFmpeg)

After (100% Native C++):
  Studio UI -> Thin Gateway (HTTP/WS, or C++ Crow/cpp-httplib server) -> zethus-core.exe (Named Pipe / Direct C++ Process)
                                                                            ├── native/tokenizers (BPE / SentencePiece)
                                                                            ├── native/media (stb_image / outpaint / ffmpeg)
                                                                            ├── native/vision (DWPose C++ / Qwen3-VL Vision)
                                                                            ├── text_encoders (Gemma 3/4, Qwen3-VL 4B/8B/32B, UMT5, Qwen3.5-9B Prompt+)
                                                                            ├── pipelines (LTX2.3/2.5/Sulphur, H3/FastH3/Eros, Wan2.2, Krea2, Qwen2.1)
                                                                            ├── LoRA runtime stack (all families, ConvRot/INT8/BF16/FP8/W4A8/Q6_K)
                                                                            └── zethus_backend_hip.dll / zethus_backend_cuda.dll (RDNA3 WMMA, FlashAttn, VSA, Veda, W4A8)
```

- `backend/app/engine/worker.py`, `backend/engine/`, `backend/app/engine/ipc/staging.py`, and PyTorch/MMGP/Triton/Comfy-Kitchen **are deleted from the runtime path** once all 16 families qualify at `memory_verified`+.
- FastAPI (`backend/app/main.py`) remains strictly torch-free as a lightweight HTTP/WebSocket job & asset server (or is optionally replaced later by a C++ HTTP/WS server if desired — zero inference happens in Python either way).

---

## 3. Existing Kernel & Hardware Foundation (`gfx1100` RX 7900 XTX & Lower-Tier GPUs)

Verified HIP kernels already in [`backend/app/kernels/src/`](S:/Zethus/native/backends/hip/CMakeLists.txt):
- **Attention:** [`flash_rdna3.hip`](S:/Zethus/backend/app/kernels/src/flash_rdna3.hip) (WMMA `16x16x16` dense FlashAttention, `head_dim=128`, `bf16`, `-ffp-contract=off`), [`vsa_sparse_rdna3.hip`](S:/Zethus/backend/app/kernels/src/vsa_sparse_rdna3.hip) (FastH3 Omni VSA), [`veda_sparse_rdna3.hip`](S:/Zethus/backend/app/kernels/src/veda_sparse_rdna3.hip) (H3 Veda sparse + `zethus_veda_kernels.hip` gather/scatter/pool).
- **GEMM / Quant:** [`gemm_argon_v2.hip`](S:/Zethus/backend/app/kernels/src/gemm_argon_v2.hip) (RDNA3 INT8 WMMA), `rocBLAS`/`hipBLASLt` BF16/FP16/I8 GEMM, [`zethus_w4a8_kernels.hip`](S:/Zethus/backend/app/kernels/src/zethus_w4a8_kernels.hip) (`W4A8` mixed), [`zethus_ops_kernels.hip`](S:/Zethus/backend/app/kernels/src/zethus_ops_kernels.hip) (`DEQUANT_INT8`, `DEQUANT_Q6_K`, `ROTATE_QUANT_INT8`, `DEQUANT_ACC`, `SWIGLU_ACC`, `HEAD_ROPE`, `ROW_NORM` incl. `L2_CLAMP`, `CONVERT_ROWS`, `DIV_ROWS`, `FINITE_ROWS`), [`zethus_conv_kernels.hpp`](S:/Zethus/backend/app/kernels/src/zethus_conv_kernels.hpp) (2D/3D causal conv + `CONV_TRANSPOSE`).

### Hardware Laws (Do Not Violate)
1. **RDNA3 (`gfx1100`) WMMA ISA:** Hardware matrix cores exist for **FP16, BF16, INT8, INT4** only. **Zero native FP8 or FP4 tensor cores** — FP8 and NVFP4 checkpoints (`sulphur`, `h3_eros`, NVFP4 Qwen3-VL) MUST dequantize to BF16/FP16 cleanly on device (or use INT8/W4A8).
2. **VRAM & Spill Law:** Dedicated VRAM peak `<= 20,876 MB` on 24 GB `gfx1100`, **0.0 MB judged shared GPU memory spill** (via OS DXGI `os_gpu_memory_win32.cpp` + plugin `context_memory`).
3. **Auto-Tiering Law (`Z-820 O4`):** Scale `resident_bank_bytes`, `kDecodeTilePeakLimitBytes`, and 2-slot block streaming automatically for **8 GB / 12 GB / 16 GB / 24 GB** cards (`vram_tier.hpp`).
4. **Cancel Law:** Every stage (including text encoding, cold load, denoise, tiled VAE decode, vocoder, PNG/FFmpeg export) must poll `cancel()` every `<= 100 ms` and unwind in **`< 250 ms`**.

---

## 4. Phased Execution Roadmap (Every Component, File, and Gate)

### Phase 0 — Clean Truth & Infrastructure Prerequisites
1. **Remove fake stubs cleanly:**
   - Gut the PRNG/string-append logic in [`native/core/src/qwen9b_text.cpp`](S:/Zethus/native/core/src/qwen9b_text.cpp) and the no-op loop in [`native/core/src/dit2d_pipeline.cpp`](S:/Zethus/native/core/src/dit2d_pipeline.cpp); failing loudly with `Errc::Unsupported` until real inference lands is mandatory — never ship fake outputs.
2. **Shared C++ Tokenizers (`native/tokenizers/`):**
   - Implement `BpeTokenizer` (reads HF `tokenizer.json` + `tokenizer_config.json` + `special_tokens_map.json`, chat-template formatter for Qwen3-VL / Gemma 3 / Gemma 4 / Qwen3.5) and `SentencePieceTokenizer` (`spiece.model` / `tokenizer.model` for Gemma 3/4 and UMT5-XXL).
   - **Unit gate:** Token IDs match HuggingFace `transformers` / `AutoTokenizer` **100% bit-for-bit** on ASCII, Unicode, punctuation, dialogue tags, and `<|vision_start|>`/`<|image_pad|>` prompts across all 5 tokenizer specs.
3. **Shared C++ Image / Outpaint / Media Kit (`native/media/`):**
   - Add PNG/JPEG/WebP decode & RGBA encode (`stb_image` + `stb_image_write` + `stb_image_resize2`), EXIF orientation normalization, 16px/32px grid alignment, and **exact C++ port of outward spatial outpainting** (preserve aspect ratio, place source on target canvas with user scale/offset, generate exact soft/binary outpaint mask + alpha preservation — matching the logic verified in `probe_spatial_outpaint_expansion.py`).
   - Add C++ `DWPose` runner (via `onnxruntime` C API on CPU/DirectML/ROCm or `ggml`) replacing [`backend/app/engine/krea_pose.py`](S:/Zethus/backend/app/engine/krea_pose.py).
4. **IPC Protocol Evolution (`zethus_ipc.proto` / `ipc_messages.cpp`):**
   - Make `text_hidden_states`, `text_token_tags`, `initial_video_noise`, `initial_audio_noise`, `first_frame_latent`, `end_frame_latent`, `image_refs`, and `image_start` **optional** when raw prompt / raw image paths / base64 bytes are supplied, so `zethus-core` runs standalone from CLI (`zethus-core generate ...`) and via gateway with **zero Python pre-staging**.

---

### Phase 1 — Universal Text, Vision & Prompt+ Engines in C++ (`Gemma 3/4`, `Qwen3-VL 4B/8B/32B`, `Qwen3.5-9B`)

Every family fails to be 100% C++ until its actual trained text/vision encoder runs in C++ and emits exact hidden states before freeing 100% of encoder VRAM/host-mmap pages (`O1` scoped lifetime).

1. **Real `Qwen3.5-9B` Prompt+ (`native/core/src/qwen9b_text.cpp`):**
   - Implement real Gated-DeltaNet / GQA transformer blocks (`Quanto bf16/int8` or `GGUF` weights from `Qwen3.5-9B-Abliterated_quanto_bf16_int8.safetensors`), KV cache, streaming token emission to `on_progress`, greedy/top-p sampling, and vision input support for I2V captioning.
   - **Gate:** Real autoregressive token generation matching `Qwen3.5-9B` logits/text quality, `< 250 ms` cancel mid-generation, `<= 12 GB` VRAM, zero memory left after unload.
2. **Real `Qwen3-VL` (`4B`, `8B`, `32B` + Vision Tower):**
   - Implement unified `Qwen3VLRunner` supporting:
     - `Qwen3-VL-4B-Instruct` (text + `vision_bf16`) -> **Krea 2** (`krea_noct`, `krea2_turbo`, `krea2_raw`)
     - `Qwen3-VL-8B-Instruct` (text + vision) -> **Qwen Image 2.1** (`qwen21_base`, `qwen21_turbo`, `qwen21_noctq`)
     - `Qwen3-VL-32B-Instruct` (`qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` with GPU/block-wise NVFP4/AWQ dequant) -> **MiniMax H3** (`h3_fl2va`, `h3_eros`, `h3_fasth3_omni`, `h3_fasth3_omni_w4a8`)
   - **Gate:** Hidden-state cosine similarity `>= 0.999` (rel L2 `<= 1e-3`) vs PyTorch reference on both text-only and multimodal image+text prompts; Peak VRAM `<= 20,876 MB` (even for 32B AWQ via layer-streaming/NVFP4).
3. **Real `Gemma 3 12B` & `Gemma 4 12B` (`ltx23_*`, `sulphur`, `ltx25_*`):**
   - Implement `GemmaEncoder` supporting `gemma-3-12b-it-qat` (`int8`/BF16) and `gemma4-12b-ltx-v1_int8_convrot.safetensors`, extracting multi-layer hidden states (`[tokens, 3840, layers]`) and feeding them directly in-memory to [`Ltx25TextProjection`](S:/Zethus/native/core/src/ltx25_text.cpp) — eliminating the 770 MB safetensors disk write/read round-trip.
   - **Gate:** Projected `video_context` + `audio_context` rel L2 `<= 1e-3` vs Python `encode_child.py`; complete removal of `hybrid_components: ["text_encoder"]` on LTX 2.3/2.5/Sulphur.

---

### Phase 2 — Close Wan 2.2 (`wan22`) & LTX Family (`ltx23_*`, `ltx25_*`, `sulphur`) to 100% Native C++

1. **Wan 2.2 (`Z-832` Closure -> `memory_verified`):**
   - Resolve the resident-INT8 GPU window (`S:/Zethus/Temp/z832_resident_gpu_window.log`) against the `<= 93.67 s` gate.
   - Replace Python-staged `input_ids` and `pixel_values` in [`JobEngine::run_wan22`](S:/Zethus/native/core/src/ipc_engine.cpp#L2296-L2420) with `SentencePieceTokenizer` (UMT5) + `native/media` image decode/resize.
   - Add LoRA adapter attachment (`lora_adapter.cpp` into `Wan22Transformer`), T2V / TI2V (when `image_start` omitted), `image_end`, and spatial outpaint support.
   - Remove the `ZETHUS_WAN22_ROUTE=open` gate and promote `wan22` (`mode: "native"`, `hybrid_components: []`) in `native_routes.json`.
2. **LTX 2.3 / 2.5 / Sulphur 100% Native Closure:**
   - Wire Phase 1's C++ `GemmaEncoder` directly into [`ltx25_pipeline.cpp`](S:/Zethus/native/core/src/ltx25_pipeline.cpp) (`hybrid_components: []`).
   - Switch `"auto"` attention at [`ltx25_pipeline.cpp:994`](S:/Zethus/native/core/src/ltx25_pipeline.cpp#L994) to use `FLASH_ATTN` on BF16 (matching Wan 2.2 and RDNA3 throughput, unless deterministic exact-SDPA test flag is passed).
   - Finish `CPP_FAST_OPTIMIZATION_PLAN` optimizations `O1`–`O5` (scope-drop `Ltx25JointModel` before `vae_decode`, zero-copy BF16 upload, async pinned DMA + `w4` byte reduction, GPU `float -> uint8` export, FP8 `W8A16`/`W8A8` GPU dequant kernel for `sulphur`) so `ltx25_uncensored` drops its `264 ms` cancel `< 250 ms` and breaks past the `6,656`-token (`121f`) ceiling without spill.
   - Wire C++ I2V (`image_start`), FL2V (`image_end`), `guide_frames` (IC-LoRA conditioning with downscale factor), spatial outpaint, and camera motion LoRA tokens directly inside `ipc_engine.cpp` + `ltx25_pipeline.cpp`.

---

### Phase 3 — Real C++ `Dit2dPipeline` (Krea 2 + Qwen Image 2.1 — All 6 Still-Image Families)

Replace the no-op [`Dit2dPipeline::run`](S:/Zethus/native/core/src/dit2d_pipeline.cpp) with real C++/HIP/CUDA inference (either cleanly porting/wrapping [`stable-diffusion.cpp`](https://github.com/leejet/stable-diffusion.cpp)'s `Krea2`/`QwenImage` GGML graphs or implementing directly on Zethus's `backend.h` ABI + `FLASH_ATTN` + `ROTATE_QUANT_INT8`):

1. **Krea 2 (`krea_noct`, `krea2_turbo`, `krea2_raw`):**
   - `SingleStreamDiT` (12B, `int8_convrot` + `quanto` support, RoPE + AdaLN + single/dual token stream).
   - Connected to Phase 1's `Qwen3-VL-4B` (text + optional `Qwen3-VL-4B-Instruct_vision_bf16` for reference/edit tokens).
   - **Wan 2.1 2D VAE** (`Wan2.1_VAE.safetensors`, `T=1` — already shareable with [`wan22_vae.cpp`](S:/Zethus/native/core/src/wan22_vae.cpp) / [`wan22_vae_encoder.cpp`](S:/Zethus/native/core/src/wan22_vae_encoder.cpp), plus Krea 2 Real/HD decoder variants `krea2_real_vae_fp32.safetensors`, `krea2_hd_vae_fp32.safetensors`).
   - Full conditioning parity with [`engine_bridge.py`](S:/Zethus/backend/app/engine/engine_bridge.py) & `551eb201`:
     - Maskless img2img: flow-matching latent mix + sliced timesteps (`denoising_strength=1.0 -> 0.75` default when non-LoRA img2img).
     - Masked inpainting + spatial outpainting outward canvas/mask.
     - Edit/Style/Pose LoRAs (`krea2_general_edit_v2`, `krea2_identity_edit_v2`, `krea2_style_reference`, `krea2_turbo_openpose_controlnet`) with `KI`/`I` reference token concatenation (`frame_no=1`) and C++ DWPose (`PV`) / raw pose (`V`).
     - Batch size, CFG (`krea2_raw`), NAG, Turbo 8-step schedule, PNG/WebP write to `outputs/images/`.
2. **Qwen Image 2.1 (`qwen21_base`, `qwen21_turbo`, `qwen21_noctq`):**
   - `QwenImage21Transformer2DModel` (7B, `int8_convrot` / `quanto_bf16_int8` / `FP8`).
   - Connected to Phase 1's `Qwen3-VL-8B`.
   - `qwen_vae.safetensors` (`qwen_vae_config.json`, 16-ch 2D/3D causal VAE encoder + decoder) with RGBA alpha preservation & 32px grid alignment (`59041732`).
   - Dynamic resolution timestep shifting, Turbo 8-step / NoctQ 25-step / Base 40-step schedules, CFG + negative prompt, LoRA stacking (`loras` + `loras_multipliers`), img2img, inpaint, and spatial outpaint.
3. **Memory Target:** Profile 1 (`<= 4 GB` resident / strict layer streaming on 8 GB GPUs) and Profile 4 fast-resident on 16–24 GB GPUs; `0.0 MB` spill; `< 250 ms` cancel.

---

### Phase 4 — MiniMax H3 100% Native (`h3_fl2va`, `h3_eros`, `h3_fasth3_omni`, `h3_fasth3_omni_w4a8`)

Eliminate all three `hybrid_components` (`text_encoder`, `video_vae`, `audio_vae`) on all 4 H3 families:

1. **In-Core Noise, Frame & Multi-Ref Prep:**
   - Generate initial video & audio Gaussian noise inside `H3PipelineRunner` (zero Python noise tape).
   - Use C++ `H3VideoVaeEncoder` to encode `image_start`, `image_end`, and up to 9 `image_refs` (`Ref2VA`) + spatial outpaint canvas directly from decoded PNG/JPEG buffers.
2. **C++ `H3VideoVaeDecoder` (`minimax_h3_video_vae_int8_convrot.safetensors` / `fp16`):**
   - Implement the H3 3D causal video VAE in `native/core/` (`zethus_h3_vae`) using existing ABI 1.2 `CONV` / `DEPTH_TO_SPACE` / `ROW_NORM` / `W8A8` ops + tiled spatial/temporal decoding (`<= 20,876 MB` dedicated VRAM, `0.0 MB` spill).
   - Implement optional `minimax_h3_latent_upscaler_3d_bf16.safetensors` in C++.
3. **C++ `H3AudioVaeDecoder` (`MiniMax-H3-audio_vae_fp32.safetensors`):**
   - Implement H3 32 kHz stereo audio VAE decoder in C++ -> `audio.s16le`, followed by direct C++ `ffmpeg` mux (`h264 + aac`, `faststart`), matching `ltx25_pipeline.cpp`.
4. **Device NVFP4 Kernel (`h3_eros` + `Qwen3-VL-32B`):**
   - Add `DEQUANT_NVFP4` (E2M1 + block-16 E4M3/BF16 scales, matching `native/formats/nvfp4.hpp`) as a HIP/CUDA kernel (`zethus_ops_kernels.hip`) so `10Eros_Max_H3_FL2VA-NVFP4-HQ.safetensors` and `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` stream compressed 4-bit blocks over PCIe instead of host-CPU dequantizing 14 GB tensors.
5. **LoRA Support + Conditioning Parity:**
   - Wire `lora_adapter.cpp` into `H3Transformer` (unlocking all H3 LoRAs natively).
   - Connect Phase 1's `Qwen3-VL-32B` hidden states + token tags directly to `H3PipelineRunner` and flip `native_routes.json` to `mode: "native"`, `hybrid_components: []`, `execution_mode: "native"`, `produced_media: true`.

---

### Phase 5 — Decommission Python Inference Completely

Once all 16 families + Prompt+ hold `>= memory_verified` receipts in `native_routes.json` with `mode: "native"` and `hybrid_components: []`:

1. **Kill `worker.py` & Legacy `backend/engine/`:**
   - Remove `EngineWorker` (`backend/app/engine/worker.py`), legacy PyTorch dispatch in `backend/app/engine/engine_bridge.py`, `backend/app/engine/ipc/staging.py`, and vendored `backend/engine/` Python model code.
   - Keep `backend/app/main.py` / `ws/` strictly as a thin, zero-ML HTTP/WebSocket job & model-catalog proxy talking to `zethus-core.exe` over named pipes (or replace with a pure C++ gateway binary if desired).
2. **Unified Model Discovery & LoRA Registry in C++:**
   - Move `ckpts/` + `ckpts/loras/` metadata discovery and preset JSON loading into `zethus_models` so `zethus-core --list-models` / IPC `settings` reports exact families, LoRAs, and capabilities directly.
3. **Single-Command Launch:**
   - `zethus-core.exe --backend hip` serves all 16 model families, Prompt+, LoRAs, outpainting, inpainting, img2img, pose control, and 4x MOSR upscaling (`4xNomos2_hq_mosr.safetensors` in C++) with zero `.venv` or ROCm-PyTorch dependency.

---

## 5. Non-Negotiable Acceptance Gates (Per PR / Card / Family)

No family moves above `build_verified` in [`native_routes.json`](S:/Zethus/backend/app/engine/ipc/native_routes.json) until **every** gate below passes on disk:

1. **Zero-Stub Verification:** Weight file bytes are actually mmap'd and read by tensor name; output files (`.png` or `h264+aac` `.mp4`) exist on disk, decode cleanly, and are non-trivial (`std > 0`, finite).
2. **Numerical Parity:**
   - Tokenizers: `100%` exact token ID match vs reference.
   - Text/Vision encoders & VAEs: rel L2 `<= 1e-3` (BF16/INT8) or `<= 1e-4` (FP32) vs golden tensors.
   - Single-step DiT & full denoised latent: cosine `>= 0.99` (dense/flash), VSA/Veda within family parity floor.
3. **VRAM & Zero-Spill Gate (`gfx1100`):**
   - `os_gpu_memory` + `context_memory` sampled every `100 ms`.
   - Profile 4 peak dedicated `<= 20,876 MB` (Profile 1 stills `<= 4,096 MB` / auto-tier limits on 8/12/16 GB GPUs).
   - Judged shared spill **`0.0 MB`** across all phases (`cold_load`, `text_encode`, `denoise`, `vae_decode`, `audio_vocoder`, `export`).
4. **Latency & Cancellation Gate:**
   - Warm runs CV `<= 3%` (2 warm-ups + 5 measured runs for `performance_qualified`).
   - Cooperative cancel unwinds in **`< 250 ms`** during text encode, cold load, denoise, and tiled VAE decode.
5. **CI & Receipt Judge Gate:**
   - `python tools/ops/ci_check.py` green (including `native/abi/include/zethus/abi/backend.h` ABI rules and brand-purity checks).
   - `python tools/ops/native_receipt_judge.py` rules **`NATIVE`** (not hybrid, zero `worker_ready`, zero staged `.safetensors`).

---

## 6. Immediate Next Build Order (Recommended Critical Path)

1. **Finish `Z-832` (`wan22`):** Judge `S:/Zethus/Temp/z832_resident_gpu_window.log` -> wire C++ UMT5 SentencePiece + PNG decode (`stb_image`) -> ungate `ZETHUS_WAN22_ROUTE=open`. (**Fastest win: Wan 2.2 becomes Zethus's first 100% end-to-end C++ video family.**)
2. **Build `native/tokenizers/` + `native/media/` (with outward spatial outpainting & `stb_image`)** as shared C++20 libraries linked by all pipelines.
3. **Replace [`Dit2dPipeline`](S:/Zethus/native/core/src/dit2d_pipeline.cpp) stub (`Z-833`):** Wire real C++ `Qwen3-VL-4B/8B` + `Krea 2` + `Qwen 2.1` + `Wan2.1/Qwen` 2D VAEs + Edit/Style/Pose LoRAs (following [`leejet/stable-diffusion.cpp`](https://github.com/leejet/stable-diffusion.cpp)) so all 6 still-image families drop Python completely.
4. **Implement C++ `Gemma 3/4 12B` + fix LTX `"auto" -> flash_attn` + `O1–O5`:** Eliminates Python from all 5 LTX/Sulphur families.
5. **Implement C++ `Qwen3-VL-32B`, `H3VideoVae`, `H3AudioVae`, & `DEQUANT_NVFP4` (`Z-831`/`Z-834`):** Eliminates Python from all 4 H3 families.
6. **Replace [`qwen9b_text.cpp`](S:/Zethus/native/core/src/qwen9b_text.cpp) stub** with real `Qwen3.5-9B` inference and **delete `worker.py`**.

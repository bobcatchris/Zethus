# 100% Native C++ Handoff & Execution Plan (`100percentnative`)

**Date:** 2026-11-14 (re-verified against HEAD `de057931`, clean working tree)
**Repo:** `S:/Zethus` (`main`; the spatial-outpaint / Krea2 conditioning / all-model LoRA work this plan depends on is **landed**: `0ac8e40e`, `de057931`, `551eb201`, `59041732`).
**Target:** Eliminate the Python inference worker (`worker.py` / PyTorch / MMGP / Comfy-Kitchen / Triton) completely. Every tokenizer, text/vision encoder, DiT, VAE, vocoder, LoRA loader, image/mask/outpaint preprocessor, sampler, and media exporter runs **100% in C++20 / HIP / CUDA** inside [`zethus-core`](S:/Zethus/native/core/CMakeLists.txt) and its plugin DLLs.
**Primary GPU Baseline:** AMD Radeon RX 7900 XTX (`windows+gfx1100`, 24 GB VRAM, WDDM 3.2, `20,876 MB` standing dedicated cap, `0.0 MB` judged shared spill) + NVIDIA (`cuda`, `sm_120`) + lower-tier GPUs (8 / 12 / 16 GB VRAM).

> **No-BS Rule:** Previous docs ([`docs/ALL_MODELS_NATIVE_PLAN.md`](S:/Zethus/docs/ALL_MODELS_NATIVE_PLAN.md)) and commits (`9050e3ea`, `63568411`) left broken stubs and optimistic prose behind. Nothing counts as "native" until C++ loads real weights, executes real tensor math on GPU, writes real `.png`/`.mp4` media, passes golden parity + cancel `< 250 ms` + `0.0 MB` judged spill, and passes [`tools/ops/native_receipt_judge.py`](S:/Zethus/tools/ops/native_receipt_judge.py) with **zero Python worker involvement**.
>
> **Board state:** cards `Z-830`–`Z-838` are **all DONE** — but several of their "DONE" claims are stubs or false receipts (§1.3). This plan does not "finish" those cards; it files **new** follow-up cards from `Z-839` in the **M4 lane** and repairs the truth they left behind. The build order (§4 / §6) is a strict dependency chain; every family-closing step banks a 100% native family.

---

## 1. Ground-Truth Audit: Where Zethus Actually Stands Today

**0 out of 16 model families run 100% in C++ end-to-end on `main`.**
Source of truth: [`backend/app/engine/ipc/native_routes.json`](S:/Zethus/backend/app/engine/ipc/native_routes.json) (2026-11-14 truth pass) and [`native/core/src/`](S:/Zethus/native/core/CMakeLists.txt).

### 1.1 Per-Family Truth Table (`windows+gfx1100`)

| Family | Route State | Execution Mode Today | Real C++ Components Already Built | Still Running in Python / Stubbed / Missing |
| :--- | :--- | :--- | :--- | :--- |
| `ltx25_distilled` | `memory_verified` | `hybrid` | LTX DiT, text proj & connectors ([`ltx25_text.cpp`](S:/Zethus/native/core/src/ltx25_text.cpp)), upscaler, video VAE, audio VAE, vocoder, LoRA branches ([`ltx25_adapters.cpp`](S:/Zethus/native/core/src/ltx25_adapters.cpp)), FFmpeg mux | **Gemma 4 12B encoder + tokenizer** (`hybrid_components: ["text_encoder"]`); `auto` attention is SDPA (byte-identical anchor, §1.2.4); native route **rejects** I2V/FL2V/mask/guide/outpaint/camera ([`ipc_engine.cpp:534-544`](S:/Zethus/native/core/src/ipc_engine.cpp#L534)) |
| `ltx25_uncensored` | `e2e_verified` (`<= 6,656` stage-2 tokens) | `hybrid` (legacy above 121f @ 832x512) | Same + native `DEQUANT_Q6_K` GGUF transformer | **Gemma 4 12B encoder + tokenizer**; fails/spills above 121f @ 832x512; cancel measured `264 ms` (`> 250 ms`); `accepts.adapters=false` (no LoRA route) |
| `ltx23_distilled` | `e2e_verified` | `hybrid` | Shared [`ltx25_pipeline.cpp`](S:/Zethus/native/core/src/ltx25_pipeline.cpp) two-stage + ConvRot INT8 | **Gemma 3 12B encoder + tokenizer** (`text_encoder` staged by Python) |
| `ltx23_uncensored` | `e2e_verified` | `hybrid` | Shared `ltx25_pipeline` + GGUF `Q6_K` | **Gemma 3 12B encoder + tokenizer** |
| `sulphur` | `e2e_verified` | `hybrid` | Shared `ltx25_pipeline` + FP8 host-dequant (`W8A16`) in [`ltx25_weights.cpp`](S:/Zethus/native/core/src/ltx25_weights.cpp) | **Gemma 3 12B encoder + tokenizer**; host FP8 dequant instead of GPU kernel; missing native conditioning |
| `h3_fl2va` | `e2e_verified` | `hybrid` | H3 DiT ([`h3_transformer.cpp`](S:/Zethus/native/core/src/h3_transformer.cpp)), PDD, Veda sparse attn ([`h3_veda.cpp`](S:/Zethus/native/core/src/h3_veda.cpp)), `FLASH_ATTN` | **Qwen3-VL-32B encoder**, **noise tape**, **keyframe VAE encode**, **H3 Video VAE decode**, **H3 Audio VAE decode**, **FFmpeg mux** all in Python |
| `h3_eros` | `e2e_verified` | `hybrid` | H3 DiT + NVFP4 **host** dequant + Veda (Z-834 DONE, `752497e9`) | Same 3 Python components + NVFP4 dequant on host CPU instead of GPU |
| `h3_fasth3_omni` | `memory_verified` | `hybrid` | H3 DiT + VSA sparse attn ([`h3_vsa.cpp`](S:/Zethus/native/core/src/h3_vsa.cpp)) + multi-ref latent packing + audio lane (Z-831 DONE, `6eb0842a`) | Same 3 Python components + Python ref-image encoding |
| `h3_fasth3_omni_w4a8` | `memory_verified` | `hybrid` | H3 DiT + native HIP W4A8 kernel ([`zethus_w4a8_kernels.hip`](S:/Zethus/backend/app/kernels/src/zethus_w4a8_kernels.hip)) + VSA | Same `hybrid_components`; **no C++ `qwen3vl` or H3 VAEs in `native/core` on `main`** — its cited all-core receipts ran on the external tip `Temp/ds/tip`, not `main` (§1.3); no cancel leg (`<= 22f` only) |
| `wan22` | `build_verified` (re-demoted) | **Legacy Python** (gate closed) | [`wan22_pipeline.cpp`](S:/Zethus/native/core/src/wan22_pipeline.cpp), 40-block dual-expert DiT, UMT5 forward ([`wan22_text.cpp`](S:/Zethus/native/core/src/wan22_text.cpp)), Wan VAE enc/dec, Philox noise, `FLASH_ATTN`, resident INT8 cache, GPU UniPC sampler — **Z-832 DONE (`39294709`), GPU window PASSED** | Gated closed by `ZETHUS_WAN22_ROUTE=open` ([`ipc_engine.cpp:2302`](S:/Zethus/native/core/src/ipc_engine.cpp#L2302)); still requires Python-staged `input_ids`/`attention_mask` (no C++ SentencePiece) & `pixel_values` `[1,3,H,W]`; lacks T2V/LoRAs/outpaint |
| `qwen21_base` | `build_verified` (demoted) | **Legacy Python** | Only [`models::dit2d::plan`](S:/Zethus/native/models/src/dit2d.cpp) (dimension snap + step count) & manifest metadata | **100% NO-OP STUB** ([`dit2d_pipeline.cpp:16-54`](S:/Zethus/native/core/src/dit2d_pipeline.cpp#L16)) — no weights, no Qwen3-VL-8B, no Qwen 2.1 DiT, no Qwen VAE, no PNG. **Qualification claim falsely `e2e_verified`** (§1.3) |
| `qwen21_turbo` | `build_verified` (demoted) | **Legacy Python** | Same (`plan` only) | **100% NO-OP STUB** + false claim |
| `qwen21_noctq` | `build_verified` (demoted) | **Legacy Python** | Same (`plan` only) | **100% NO-OP STUB** + false claim |
| `krea_noct` | `build_verified` (demoted) | **Legacy Python** | Same (`plan` only) | **100% NO-OP STUB** — no Qwen3-VL-4B text/vision, no `SingleStreamDiT`, no Wan2.1 VAE, no Edit/Style/Pose LoRAs, no flow img2img + false claim |
| `krea2_turbo` | `build_verified` (demoted) | **Legacy Python** | Same (`plan` only) | **100% NO-OP STUB** + false claim |
| `krea2_raw` | `build_verified` (demoted) | **Legacy Python** | Same (`plan` only) | **100% NO-OP STUB** + false claim |

### 1.2 Explicit Stubs & Misleading Artifacts That Must Be Replaced (Not Built On)

1. **`Dit2dPipeline::run` ([`dit2d_pipeline.cpp:16-54`](S:/Zethus/native/core/src/dit2d_pipeline.cpp#L16)):** loops `0..plan.steps` checking `cancel()`, computes no tensors, writes no PNG, returns hardcoded `peak_memory_bytes = 2 GB`. Z-833 (`63568411`) marked this DONE; it is a stub-DONE.
2. **`Qwen9bEngine` ([`qwen9b_text.cpp:111-268`](S:/Zethus/native/core/src/qwen9b_text.cpp#L111)):** opens `Qwen3.5-9B-Abliterated_quanto_bf16_int8.safetensors` and **never reads a tensor** (lines 132-139), hardcoding `hidden_size=4096, vocab_size=248320, num_layers=32`; `encode_text()` hashes whitespace words via FNV-1a (`% vocab_size`, lines 200-207); `encode_ids()` fills embeddings with `std::mt19937_64` normal noise (lines 169-183); `enhance_prompt()` runs **no network**, concatenating static strings (lines 233-248). **Architectural bug in `9050e3ea`:** a single 9B LLM cannot replace each DiT's trained encoder — every family's cross-attention expects its own (`Gemma 4/3 12B`, `Qwen3-VL-32B/8B/4B`, `UMT5-XXL`). Qwen3.5-9B is ONLY for **Prompt+ (`enhance_prompt`)**.
3. **Stage pre-registrations ([`native/qualification/stages/`](S:/Zethus/native/qualification/stages/text_qwen3vl_hip_windows_gfx1100.json)):** `text_qwen3vl`, `h3_video_vae`, `h3_audio_vae`, `h3_decode` all sit at `build_verified` with `"receipts": []`. No Qwen3-VL or H3 VAE implementation exists in `native/core/src/` on `main` (only `native/models/src/h3.cpp` mentions `qwen3vl`, as manifest metadata). Prior Z-730 all-core receipts came from the external tip `Temp/ds/tip`, not `main`.
4. **LTX `auto` attention ([`ltx25_pipeline.cpp:994`](S:/Zethus/native/core/src/ltx25_pipeline.cpp#L994)):** `model_options.flash_attn = job.attention == "flash";` — `auto` falls back to unfused SDPA **on purpose**: the family's stage latents are anchored **byte-identical** to the SDPA composition and flash is only bf16-accurate (comment lines 988-991). [`wan22_pipeline.cpp:252`](S:/Zethus/native/core/src/wan22_pipeline.cpp#L252) defaults `auto` to flash because *its* goldens were qualified that way. Keep `auto=sdpa` for LTX unless goldens are explicitly re-blessed for flash.
5. **Pre/Post-processing trapped in Python:** base64/PNG/JPEG/WebP decode, alpha preservation, aspect resize, **outward spatial outpainting** ([`_outpaint_placement`](S:/Zethus/backend/app/engine/engine_bridge.py#L1952) + `_h3_outpaint_placement` / `_ltx_outpaint_placement` / `_qwen21_outpaint_placement` / `_qwen21_outpaint_canvas`, lines 1832-2045), inpaint masks, DWPose ([`krea_pose.py`](S:/Zethus/backend/app/engine/krea_pose.py)); hybrid IPC staging writes multi-hundred-MB `text_hidden_states.safetensors` to `Temp/ipc_staging/` ([`staging.py`](S:/Zethus/backend/app/engine/ipc/staging.py)).

### 1.3 Qualification-Claim Truth (separate from route truth)

The route file and the claim files disagree; both must be repaired in Step 1:

- **Six false dit2d claims:** `qwen21_base/turbo/noctq`, `krea_noct`, `krea2_turbo/raw` are `e2e_verified` in [`native/qualification/`](S:/Zethus/native/qualification/qwen21_base.json) citing `20261029_z094_native_proof.json` — an **ltx25-short video** receipt (Z-094, 640x384 17f), not a still-image proof. Their pipeline is a no-op stub. **Demote all six to `build_verified`, `receipts: []`, with a stub note.** Never promote a family on another family's receipt.
- **`wan22.json` is legitimate:** `e2e_verified`, 3 real `native_gpu_gemm_check_*` receipts. The Z-832 GPU window ran 2026-11-12 and read **PASS** ([`native_gpu_gemm_check_20261112-235037.json`](S:/Zethus/outputs/receipts/native_gpu_gemm_check_20261112-235037.json): peak dedicated **20,014 MB**, raw shared **117.3 MB** < 256 MiB floor → judged spill 0.0, cancel **204.3 ms**). **Do not rerun it.** The route was re-demoted only because the env gate still closes production; Step 2 re-opens it on a fresh end-to-end `NATIVE PASS` receipt.
- **`h3_fasth3_omni_w4a8`:** route `memory_verified` stands under the current judge (the Z-730 staging allowlist landed: `ALLOWED_GATEWAY_STAGING_KEYS`, `poststage.produced_media` `False`/`None` accepted), but its cited receipts ran on `Temp/ds/tip` with a core `qwen3vl` + native H3 VAEs **not on `main`** — not reproducible here until Steps 4/5 land them. The route reason's "NOT NATIVE / owed widening" sentence is stale; reword it when next touched.

---

## 2. Architecture Decision: Option 2 — Unified Zethus ABI (committed)

**Build everything missing directly on `zethus::host::Context` + ABI 1.18+. Do not vendor `ggml` / `stable-diffusion.cpp`.**

Rationale:
- **Our checkpoints are `.safetensors` in `int8_convrot`, `quanto_bf16_int8`, `nvfp4_awq`** — they match the kernels we already have (`gemm_argon_v2`, `ROTATE_QUANT_INT8`, `DEQUANT_INT8`, `DEQUANT_Q6_K`, `flash_rdna3`, `zethus_w4a8_kernels`), **not GGUF**. Vendoring ggml means a second weight format and a second quant path for no gain.
- **A second ggml allocator beside `zethus::host::Context` risks VRAM fragmentation and WDDM shared spill** under the `20,876 MB` cap. One allocator, one resident-budget/tier arithmetic, one DXGI-accounted pool is the only way to keep judged spill at `0.0 MB` deterministically.
- The hard RDNA3 WDDM problems are already solved in `native/` (`zethus_backend_hip.dll`, `zethus_ltx25`, `zethus_h3`, `zethus_wan22_block`): flash/veda/vsa attention, W4A8, sub-250 ms cooperative cancel. Reuse them; extend the ABI for the missing ops.

**ABI Rule:** Keep [`backend.h`](S:/Zethus/native/abi/include/zethus/abi/backend.h) (C ABI **1.18**, verified) backwards-compatible — `struct_size` bump only when adding ops (`CONV_2D`, `RMS_NORM_QKV`, `NVFP4_DEQUANT`, `FP8_DEQUANT`, `CLIP_U8_EXPORT`); never break ABI 1.0–1.18 structs. New encoders/VAEs/2D DiTs are built from the existing op set (`gemm`, `gemm.int8`, `op.flash_attn`, `op.conv`, `op.row_norm`, `op.head_rope`, `op.swiglu_acc`) plus these additions.

### 2.1 End-State Runtime Topology (Zero Python Inference)

```
Before (Today — Hybrid/Python):
  Studio UI -> FastAPI (main.py) -> worker.py (PyTorch/MMGP) -> staging/*.safetensors -> zethus-core.exe -> staging/*.safetensors -> worker.py (VAE/FFmpeg)

After (100% Native C++):
  Studio UI -> Thin Gateway (HTTP/WS, torch-free) -> zethus-core.exe (Named Pipe)
                                                     ├── native/tokenizers (BPE / SentencePiece)
                                                     ├── native/media (stb_image / outpaint / ffmpeg)
                                                     ├── native/vision (DWPose C++ / Qwen3-VL Vision)
                                                     ├── text_encoders (Gemma 3/4, Qwen3-VL 4B/8B/32B, UMT5, Qwen3.5-9B Prompt+)
                                                     ├── pipelines (LTX2.3/2.5/Sulphur, H3/FastH3/Eros, Wan2.2, Krea2, Qwen2.1)
                                                     ├── LoRA runtime stack (all families, ConvRot/INT8/BF16/FP8/W4A8/Q6_K)
                                                     └── zethus_backend_hip.dll / zethus_backend_cuda.dll
```

- `worker.py`, `backend/engine/`, `staging.py`, `h3_hybrid.py`, `offload.py`, and PyTorch/MMGP/Triton/Comfy-Kitchen **leave the runtime path** once all 16 families qualify at `memory_verified`+ with `NATIVE PASS` receipts.
- FastAPI (`backend/app/main.py`) stays strictly torch-free (AGENTS.md rule 3) as a thin HTTP/WS job & asset server.
- **Port before delete:** the outpaint placement arithmetic, LoRA loading (`load_loras_into_model`), and profile composition (`_profile_pipe`) in [`engine_bridge.py`](S:/Zethus/backend/app/engine/engine_bridge.py) must have C++ equivalents (Steps 1/6/7) before the Python is removed.

---

## 3. Existing Kernel & Hardware Foundation

Verified HIP kernels in [`backend/app/kernels/src/`](S:/Zethus/native/backends/hip/CMakeLists.txt):
- **Attention:** [`flash_rdna3.hip`](S:/Zethus/backend/app/kernels/src/flash_rdna3.hip) (WMMA `16x16x16`, `head_dim=128`, bf16, `-ffp-contract=off`), [`vsa_sparse_rdna3.hip`](S:/Zethus/backend/app/kernels/src/vsa_sparse_rdna3.hip), [`veda_sparse_rdna3.hip`](S:/Zethus/backend/app/kernels/src/veda_sparse_rdna3.hip) + `zethus_veda_kernels.hip`.
- **GEMM / Quant:** [`gemm_argon_v2.hip`](S:/Zethus/backend/app/kernels/src/gemm_argon_v2.hip) (RDNA3 INT8 WMMA), rocBLAS/hipBLASLt, [`zethus_w4a8_kernels.hip`](S:/Zethus/backend/app/kernels/src/zethus_w4a8_kernels.hip), [`zethus_ops_kernels.hip`](S:/Zethus/backend/app/kernels/src/zethus_ops_kernels.hip) (`DEQUANT_INT8`, `DEQUANT_Q6_K`, `ROTATE_QUANT_INT8`, `DEQUANT_ACC`, `SWIGLU_ACC`, `HEAD_ROPE`, `ROW_NORM`/`L2_CLAMP`, `CONVERT_ROWS`, `DIV_ROWS`, `FINITE_ROWS`), [`zethus_conv_kernels.hpp`](S:/Zethus/backend/app/kernels/src/zethus_conv_kernels.hpp) (2D/3D causal conv + `CONV_TRANSPOSE`).

### Hardware Laws (Do Not Violate)
1. **RDNA3 WMMA ISA:** matrix cores for **FP16, BF16, INT8, INT4** only. **No native FP8/FP4 tensor cores** — FP8/NVFP4 checkpoints (`sulphur`, `h3_eros`, NVFP4 Qwen3-VL) MUST dequantize to BF16/FP16 on device (or use INT8/W4A8).
2. **VRAM & Spill:** dedicated peak `<= 20,876 MB` on 24 GB `gfx1100`; **0.0 MB judged shared spill**. Judged spill = process shared GPU memory − pinned host memory − 256 MiB floor ([`config.py:386-399`](S:/Zethus/backend/app/config.py#L386), [`shared_accounting.py`](S:/Zethus/backend/app/engine/shared_accounting.py)). Profile 4's pinned staging slots (0.6–1.2 GB raw shared) are **not** spill; a GPU allocation parked in shared memory counts in full and cancels the job. `ZETHUS_SHARED_ALLOWANCE_MB` is diagnostic, not a setting.
3. **Profiles are the memory manager's own (AGENTS.md rule 6):** precedence = user override → model stated default → kind split (**image 1, video 4**). Labels: **1 = everything resident (High RAM/High VRAM), 2 = fast staging, 4 = safe streaming (Low RAM/Low VRAM)** ([`config.py:92`](S:/Zethus/backend/app/config.py#L92)). Cards `< 20 GB` default images to 4 (`set_vram_cap_from_total`). Z-820 tier arithmetic: [`config.memory_profile_for_tier`](S:/Zethus/backend/app/config.py#L81) + decode-tile ceiling [`vram_tier.hpp`](S:/Zethus/native/core/include/zethus/core/vram_tier.hpp) (`kDecodeTilePeakStandingBytes`); the **resident bank** follows `config.py`'s Z-330 geometry rule (`NATIVE_RESIDENT_BUDGET_MB` + demand curve), not the tier header. Only `pinnedMemory=False` may be overridden. `ci_check.py` stage 4 enforces this statically. **Never re-tune a profile layout.**
4. **Cancel:** every stage (text encode, cold load, denoise, tiled VAE decode, vocoder, PNG/FFmpeg export) polls `cancel()` every `<= 100 ms` and unwinds in **`< 250 ms`**.

---

## 4. Phased Execution Roadmap (strict dependency chain)

> **One chain, seven steps.** Each step depends on the prior; each family-closing step banks a 100% native family (running total in §6). File each as a **new card from `Z-839`** in the **M4 lane only** (AGENTS.md rule 8 — this host is `m4-agent`). Each card lands one increment: local commit, full `ci_check` green, receipts on disk, Kanboard comment in the same session. §6 is the same order as a dependency table — they do not diverge.

### Step 1 — Truth Repair & Shared Frontend Libs (Phase 0; no family closes yet)
- **Kill the fake stubs:** replace the PRNG/string-append logic in [`qwen9b_text.cpp`](S:/Zethus/native/core/src/qwen9b_text.cpp) and the no-op loop in [`dit2d_pipeline.cpp`](S:/Zethus/native/core/src/dit2d_pipeline.cpp) with explicit `Errc::Unsupported` until real inference lands. Never ship fake outputs.
- **Repair false claims (§1.3):** demote the six dit2d qualification claims to `build_verified`, `receipts: []`, stub note; reword the stale `h3_fasth3_omni_w4a8` route reason. Leave `wan22.json` (legitimate) alone.
- **`native/tokenizers/`:** `SentencePieceTokenizer` (`spiece.model`/`tokenizer.model` for Gemma 3/4, UMT5-XXL) + `BpeTokenizer` (HF `tokenizer.json` + `tokenizer_config.json` + `special_tokens_map.json`, chat templates for Qwen3-VL / Gemma 3/4 / Qwen3.5). **Gate:** token IDs match HF `AutoTokenizer` **bit-for-bit** on ASCII, Unicode, punctuation, dialogue tags, `<|vision_start|>`/`<|image_pad|>` across all 5 specs.
  - **Approach (owner decision):** from-scratch C++20 — no Rust, no vendored HF `tokenizers`. The Unicode foundation (UTF-8, general category, NFC/NFKC with an empirically-derived composition map) is generated from Python `unicodedata` by [`gen_unicode_tables.py`](S:/Zethus/native/tokenizers/tools/gen_unicode_tables.py) and verified bit-exact (5036 cases). Unsupported configs refuse with `Errc::Unsupported`, never approximate.
  - **1b.1 landed (Qwen):** the BPE path — GPT-2 `ByteLevel`, the incremental min-rank-leftmost BPE merge (HF Rust semantics), the Qwen `Split` scanner in both variants (Qwen3-VL marks-out; Qwen3.5 marks-in-word), literal added-token extraction, and the `tokenizer.json` loader. Gate mechanism: [`gen_tokenizer_parity.py`](S:/Zethus/tools/ops/gen_tokenizer_parity.py) writes the committed golden [`tokenizer_parity.json`](S:/Zethus/native/tests/data/tokenizer_parity.json) from HF; host ctest `tokenizer_test` (in `native_suite` defaults) holds every ID bit-for-bit — 336 cases across the 4 Qwen tokenizer files (3-VL 4B/32B, 3.5 9B/4B), plus always-run unit cases.
  - **1b.2 landed (Gemma 3/4):** SentencePiece BPE — `Replace` normalizer (`" "`→U+2581), `Split` MergedWithPrevious (one piece after Replace), BPE `byte_fallback` (a char absent from the vocab → its UTF-8 bytes as `<0xNN>` tokens, before merging) + `fuse_unk` + `<unk>`, and `TemplateProcessing` (Gemma 3 prepends `<bos>`; Gemma 4 adds nothing). The loader is now a general pipeline (NFC/NFKC/Replace/Sequence normalizer; Qwen Sequence or Gemma Split pre-tokenizer; BPE config; ByteLevel/TemplateProcessing post). Gate extended to **6 specs / 606 cases** (4 Qwen + Gemma 3 12B + Gemma 4 12B), plus always-run host unit cases (Gemma literal Split, byte_fallback/fuse_unk, a synthetic Gemma pipeline, new loader refusals).
  - **1b.3 landed (UMT5-XXL):** Unigram — `Replace`-regex `" {2,}"`→`" "` normalizer (collapse space runs; the fast `tokenizer.json` does **not** apply NFKC), `Metaspace` pre-tokenizer (replace `" "`→U+2581, prepend one unless already leading, split MergedWithNext), Unigram Viterbi segmentation (max token 16 codepoints, `unk_id` 3, `byte_fallback` false; a maximal run of consecutive unknown characters fuses to one `<unk>`), and `TemplateProcessing` EOS (`</s>`). Gate extended to **7 specs / 805 cases** (4 Qwen + Gemma 3 12B + Gemma 4 12B + UMT5-XXL), plus always-run host unit cases (MergedWithNext split, Metaspace, Viterbi + unk-run fusion on a tiny vocab, a synthetic UMT5 pipeline, new loader refusals).
  - **1b.4 increment 1 landed (chat-template engine core + Gemma 3):** a from-scratch C++20 Jinja-subset interpreter ([`jinja.hpp`](S:/Zethus/native/tokenizers/include/zethus/tokenizers/jinja.hpp) / [`jinja.cpp`](S:/Zethus/native/tokenizers/src/jinja.cpp)) — no vendored Jinja. Lexer reproduces HF's `ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)` plus explicit `{%- -%}` whitespace control; recursive-descent expression/statement parser (if/elif/else, for/else, set, macro, filters, tests, ternary, `~` concat, slices, namespace mutation); evaluator with lexical scopes, `loop` (index0/index/first/last/length/previtem/nextitem), namespaces and closures. Filters `trim/string/safe/upper/lower/length/list/default/items`; tests `string/iterable/mapping/none/undefined/defined/sequence/boolean/number`; functions `namespace/raise_exception`. Unsupported constructs refuse with `Errc::Unsupported`. **Gate:** [`gen_chat_template_parity.py`](S:/Zethus/tools/ops/gen_chat_template_parity.py) writes the committed golden [`chat_template_parity.json`](S:/Zethus/native/tests/data/chat_template_parity.json) from HF `apply_chat_template` (rendered string **and** IDs); host ctest `chat_template_parity` renders natively, compares the string bit-for-bit, then encodes it with the native tokenizer and compares IDs. Increment 1 holds **Gemma 3 12B — 1 spec / 14 cases** bit-for-bit on first build, plus 5 always-run host unit cases (basic/loop/namespace/slice/refusals).
  - **1b.4 increment 2 landed (Qwen3-VL):** no new engine constructs — the core already renders the Qwen3-VL non-tools path (namespace vision counts, `'image' in content` dict membership, `loop.first`/`index0`, system/user/assistant turns, `add_vision_id`). The reference loader gained a fallback: `AutoTokenizer.from_pretrained` trips on Qwen3-VL's `extra_special_tokens` **list** (transformers expects a dict), so the generator builds `PreTrainedTokenizerFast(tokenizer_object=Tokenizer.from_file(tokenizer.json))` with the chat template and special tokens read explicitly from disk — the same raw-`tokenizer.json` encode pipeline `gen_tokenizer_parity` validates. Gate extended to **2 specs / 30 cases** (+ Qwen3-VL 4B 16 cases: text/system/multi-turn/unicode/vision image+video/legacy-image/`add_vision_id`/special-tags), bit-for-bit on first build.
  - **1b.4 increment 3 landed (Qwen3.5):** three engine additions — `is true`/`is false` tests (Jinja `sameas` boolean identity), char-set-aware `strip/lstrip/rstrip` (Python `str.strip([chars])`: with a chars argument strip only that codepoint set, else whitespace), and the `tojson` filter reproducing HF's override `json.dumps(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False)` — `, `/`: ` separators, insertion order, lowercase `\u00xx` control escapes and raw unicode (reuses the already-Python-compatible [`json::escape`](S:/Zethus/native/formats/src/json.cpp#L358)), shortest-round-trip floats via `std::to_chars`. The rest of the Qwen3.5 template was already covered: macros with positional/default/keyword args, `~` concat, ternary, `.split()[-1]`, the reversed pre-scan (`messages[::-1]`), `loop.previtem`/`nextitem`, tuple unpacking (`for k, v in …|items`), and `enable_thinking is defined`/`is false`. Gate extended to **3 specs / 50 cases** (+ Qwen3.5 9B 20 cases: core path, `enable_thinking` true/false, `reasoning_content` + `</think>` splitting, tools and tool_calls exercising `tojson`/`items`), bit-for-bit on first build.
  - **1b.4 increment 4 landed (Gemma 4) — 1b.4 complete:** engine additions — `range()` (1/2/3-arg), block-set capture (`{% set x %}…{% endset %}` renders the body to a string in a child scope), optional-else ternary (`x if cond` → undefined when false), `dictsort` (case-insensitive stable key sort → `[key, value]` pairs), `map('filter')` (per-element filter application; `eval_filter` refactored into a reusable `apply_filter`), and implicit adjacent-string-literal concatenation (`"a" "b"` → `"ab"`, needed by Gemma 4's multi-line `raise_exception`). Two correctness fixes: recursive-macro resolution (a macro's closure snapshot predates its own root binding, so `call_macro` now refreshes macro bindings from the caller's live root — `format_parameters`/`format_argument` self- and mutual recursion), and `default(x, true)` (Jinja's boolean flag is the **second** argument, not the first). Gemma 4 also uses the fallback loader (its `extra_special_tokens` is a list). Gate extended to **4 specs / 74 cases** (+ Gemma 4 12B 24 cases: thinking channels, `strip_thinking`, content-parts image/audio/video, nested OBJECT/ARRAY tool parameters exercising recursion + `map('upper')` + enum/nullable, nested tool arguments, legacy `tool_responses` with `default('unknown', true)`, `preserve_thinking`), bit-for-bit. **All four chat-template families (Gemma 3, Qwen3-VL, Qwen3.5, Gemma 4) now render + encode bit-for-bit vs HF `apply_chat_template`.**
- **`native/media/`:** `stb_image` + `stb_image_write` + `stb_image_resize2` for PNG/JPEG/WebP + RGBA, EXIF orientation, 16px/32px grid alignment, and an **exact C++ port of outward spatial outpainting** matching [`_outpaint_placement`](S:/Zethus/backend/app/engine/engine_bridge.py#L1952) and passing [`probe_spatial_outpaint_expansion.py`](S:/Zethus/tools/ops/probe_spatial_outpaint_expansion.py) (TS↔Python pixel-for-pixel placement, VRAM clamp, Frame-0 borders unlocked).
  - **1c.1 landed (outward outpaint placement):** the exact C++ port of [`_outpaint_placement`](S:/Zethus/backend/app/engine/engine_bridge.py#L1952) and its helper chain (`parse_outpainting_ratio`, `_split_outpainting_padding`, `resolve_outpainting_dims`, `_quantize_outpainting_axis`, `get_outpainting_frame_location`, `_round_half_up_grid`) in [`outpaint.hpp`](S:/Zethus/native/media/include/zethus/media/outpaint.hpp) / [`outpaint.cpp`](S:/Zethus/native/media/src/outpaint.cpp) — pure host arithmetic, no GPU, no decode. Parity-critical: Python's `round()` is round-half-to-even (`py_round` redirects an exact `.5` tie to the even neighbour; `std::round` alone is half-away-from-zero) and `int()` truncates toward zero; every float expression keeps the reference's left-to-right order under `/fp:precise` (no fused multiply-add contraction). **Gate:** [`gen_outpaint_parity.py`](S:/Zethus/tools/ops/gen_outpaint_parity.py) writes the committed golden [`outpaint_parity.json`](S:/Zethus/native/tests/data/outpaint_parity.json) from `engine_bridge._outpaint_placement` (the probe's A1/A2/B/C/D/E/F/G/G2 scenarios + a structured source×target×fit×margins×quantize grid + seeded random over both ceiling sets); host ctest `outpaint_test` (in `native_suite` defaults) holds every field — the four `dims` doubles and the six integer geometry values, or the same no-op — bit-for-bit. **1173 cases (765 placements, 408 no-ops)** matched on first build, plus always-run unit cases (the no-op rules, legacy shrink vs outward expand, A1 geometry). `native/media` is a new globbed library (AGENTS.md rule 7); stb decode/resize/EXIF/grid-align is 1c.2.
- **IPC evolution ([`zethus_ipc.proto`](S:/Zethus/backend/app/engine/ipc/proto/zethus_ipc.proto) / [`ipc_messages.cpp`](S:/Zethus/native/core/src/ipc_messages.cpp)):** make `text_hidden_states`, `text_token_tags`, `initial_video_noise`, `initial_audio_noise`, `first_frame_latent`, `end_frame_latent`, `image_refs`, `image_start` **optional** when raw prompt / image paths / base64 bytes are supplied, so `zethus-core generate ...` runs standalone with zero Python pre-staging.
- **Additive registration (AGENTS.md rule 7):** new model sources drop into `native/models/src/<family>.cpp` (globbed), host tests into `native/tests/families/<family>.cmake`, manifests into `native/manifests/<family>.json`. The Studio attention table is **generated** from manifests ([`declaredAttention.generated.ts`](S:/Zethus/frontend/src/lib/declaredAttention.generated.ts), Z-836) — no hand-edit. (AGENTS.md rule 8's "hand-mirrored" paragraph is stale; refresh it.)

### Step 2 — Wan 2.2 100% Native (first full family closure; +1 → 1/16)
The GPU window **passed** (§1.3) — **do not rerun the Z-832 resident GEMM window.**
- Wire `SentencePieceTokenizer` (UMT5) + `native/media` decode/resize into [`run_wan22`](S:/Zethus/native/core/src/ipc_engine.cpp#L2296), replacing Python-staged `input_ids`/`pixel_values`.
- Add LoRA attachment (`lora_adapter.cpp`→`Wan22Transformer`), T2V/TI2V (when `image_start` omitted), `image_end`, outward outpaint.
- Remove the `ZETHUS_WAN22_ROUTE=open` gate; capture a **fresh end-to-end `NATIVE PASS` receipt**; promote `wan22` to `mode: native`, `hybrid_components: []`.
- **Gates:** golden rel L2 `<= 1e-4`, e2e `<= 93.67 s` (≥1.5× vs legacy 140.51 s), cancel `< 250 ms`, peak `<= 20,876 MB`, judged spill 0.0 ([`handoff.md`](S:/Zethus/handoff.md)).

### Step 3 — LTX 2.3 / 2.5 / Sulphur 100% Native (+5 → 6/16)
- Build `GemmaEncoder` (Gemma 3 12B `gemma-3-12b-it-qat-q4_0-unquantized_quanto_bf16_int8.safetensors` + Gemma 4 12B `gemma4-12b-ltx-v1_int8_convrot.safetensors`) **on the Zethus ABI**; feed multi-layer hidden states `[tokens, 3840, layers]` **in-memory** to [`Ltx25TextProjection`](S:/Zethus/native/core/src/ltx25_text.cpp), eliminating `text_hidden_states.safetensors`.
- Complete `CPP_FAST_OPTIMIZATION_PLAN` **O1–O5**: scope-drop `Ltx25JointModel` before `vae_decode`, zero-copy BF16 upload, async pinned DMA + `w4` byte reduction, GPU float→uint8 export, **GPU FP8 `W8A16`/`W8A8` dequant for sulphur**; drop `ltx25_uncensored`'s `264 ms` cancel under `250 ms` and break past the `6,656`-token ceiling without spill.
- Wire C++ I2V/FL2V/`guide_frames`/outpaint/camera LoRA tokens into `ipc_engine.cpp` + `ltx25_pipeline.cpp` (currently rejected at [`ipc_engine.cpp:534`](S:/Zethus/native/core/src/ipc_engine.cpp#L534)).
- **Keep `auto=sdpa`** as the byte-identical default unless goldens are explicitly re-blessed for flash (§1.2.4). **Build on Z-837 (CFG/negative) and Z-838 (strength/base_image), already landed.**
- **Gate:** projected `video_context`+`audio_context` rel L2 `<= 1e-3` vs `encode_child.py`; remove `hybrid_components: ["text_encoder"]` on all 5; `NATIVE PASS`.

### Step 4 — Unified Qwen Backbone (Qwen3VLRunner 4B/8B/32B + Qwen9bEngine + device DEQUANT_NVFP4)
- Implement the **shared Qwen transformer/vision blocks on the Zethus ABI** once, parameterized for `Qwen3-VL-4B` (Krea2), `Qwen3-VL-8B` (Qwen Image 2.1), `Qwen3-VL-32B` (H3, `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`).
- Add the **device `DEQUANT_NVFP4` HIP/CUDA kernel** (E2M1 + block-16 E4M3/BF16 scales, [`nvfp4.hpp`](S:/Zethus/native/formats/include/zethus/formats/nvfp4.hpp)) so the 32B AWQ encoder and `h3_eros` stream compressed 4-bit blocks over PCIe instead of host-dequantizing 14 GB.
- Replace the [`qwen9b_text.cpp`](S:/Zethus/native/core/src/qwen9b_text.cpp) Prompt+ stub with real Qwen3.5-9B inference (read architecture from the checkpoint `config.json`, KV cache, streaming tokens, greedy/top-p).
- **Asset note:** weights resolve through `config.CKPTS_DIR` (falls back to the reference store). Krea2's vision tower is the separate `Qwen3-VL-4B-Instruct_vision_bf16.safetensors` ([`krea2_main.py:30`](S:/Zethus/backend/engine/models/krea2/krea2_main.py#L30)); Qwen2.1's vision is the 8B encoder's `.visual`. No silent downloads — a missing asset needs the owner's word.
- **Gates:** hidden-state cosine `>= 0.999` (rel L2 `<= 1e-3`) vs PyTorch on text-only and image+text; peak `<= 20,876 MB` for 32B via layer-streaming/NVFP4 (the tip's w4a8 receipts peaked 12,759 MB with core qwen3vl — existence proof, not reproducible on `main` yet); Prompt+ `< 250 ms` cancel, `<= 12 GB`, zero memory after unload.

### Step 5 — MiniMax H3 100% Native (+4 → 10/16; finish H3 before dit2d)
The H3 DiTs already work in C++ (Z-831 audio lane + multi-ref, Z-834 eros manifest + host NVFP4 + Veda are DONE). Land the remaining components:
- **In-core noise + keyframe prep:** generate video/audio Gaussian noise inside `H3PipelineRunner` (zero Python noise tape); C++ `H3VideoVaeEncoder` for `image_start`/`image_end`/up-to-9 `image_refs` + outpaint canvas from decoded buffers.
- **`H3VideoVae`** (`minimax_h3_video_vae_int8_convrot.safetensors`/fp16): 3D causal VAE encode + tiled spatial/temporal decode on ABI `CONV`/`DEPTH_TO_SPACE`/`ROW_NORM`/`W8A8` (`<= 20,876 MB`, 0.0 spill); optional `minimax_h3_latent_upscaler_3d_bf16.safetensors`.
- **`H3AudioVae`** (`MiniMax-H3-audio_vae_fp32.safetensors`): 32 kHz stereo → `audio.s16le` → **C++ FFmpeg mux** (h264+aac, faststart), matching `ltx25_pipeline.cpp`.
- **H3 LoRAs:** `lora_adapter.cpp`→`H3Transformer`.
- Wire **Step 4's** Qwen3-VL-32B hidden states + token tags + device `DEQUANT_NVFP4`; promote all 4 H3 routes to `mode: native`, `hybrid_components: []`, `execution_mode: native`, `produced_media: true` on `NATIVE PASS`.

### Step 6 — Real Dit2dPipeline (+6 → 16/16)
Build the 2D DiTs **on the Zethus ABI** (no ggml). Re-earn the six demoted claims with real still-image receipts.
- **`SingleStreamDiT` (Krea2, 12B,** `int8_convrot`/`quanto`, RoPE + AdaLN**)** and **`QwenImage21DiT` (Qwen 2.1, 7B,** `int8_convrot`/`quanto_bf16_int8`/FP8**)**.
- **Wan2.1 2D VAE:** reuse [`wan22_vae.cpp`](S:/Zethus/native/core/src/wan22_vae.cpp) at `T=1` (`Wan2.1_VAE.safetensors`) + Real/HD variants `krea2_real_vae_fp32.safetensors` / `krea2_hd_vae_fp32.safetensors` + upscale `Wan2.1_VAE_upscale2x_imageonly_real_v1.safetensors` ([`vae_variants.py`](S:/Zethus/backend/engine/models/qwen/vae_variants.py)).
- **`QwenVae`** (`qwen_vae.safetensors` + `qwen_vae_config.json`, 16-ch causal) with RGBA alpha + 32px grid (`59041732`); **C++ DWPose** replacing [`krea_pose.py`](S:/Zethus/backend/app/engine/krea_pose.py).
- Wire **Step 4's** Qwen3-VL-4B/8B + Edit/Style/Pose LoRAs (`krea2_general_edit_v2`, `krea2_identity_edit_v2`, `krea2_style_reference`, `krea2_turbo_openpose_controlnet`) with `KI`/`I` ref-token concat (`frame_no=1`), `PV`/`V` pose; maskless flow-matching img2img + sliced timesteps (`denoising_strength` 1.0→0.75 default), masked inpaint + outward outpaint, batch, CFG (`krea2_raw`), NAG, Turbo 8 / NoctQ 25 / Base 40 schedules, LoRA stacking (`loras` + `loras_multipliers`), PNG/WebP to `outputs/images/`.
- **Memory:** stills run **Profile 1** (everything resident) under the **intended `<= 4,096 MB` peak ceiling** Z-833 set — re-earned with real receipts, not the stub's hardcoded 2 GB; auto-tier per `config` on 8/12/16 GB cards. `0.0 MB` judged spill; `< 250 ms` cancel.

### Step 7 — Decommission Python Worker
Once all 16 families + Prompt+ hold `>= memory_verified` with `NATIVE PASS` (zero staging):
- Delete `EngineWorker` ([`worker.py`](S:/Zethus/backend/app/engine/worker.py)), [`staging.py`](S:/Zethus/backend/app/engine/ipc/staging.py), `h3_hybrid.py`, `offload.py`, legacy dispatch in `engine_bridge.py`, and vendored `backend/engine/`. Keep `main.py`/`ws/` as a thin torch-free proxy (AGENTS.md rule 3).
- **Unified discovery & LoRA registry in C++:** move `ckpts/` + `ckpts/loras/` metadata + preset JSON into `zethus_models` so `zethus-core --list-models` / IPC `settings` reports families, LoRAs, capabilities directly.
- **Single-command launch:** `zethus-core.exe --backend hip` serves all 16 families, Prompt+, LoRAs, outpaint/inpaint/img2img, pose control, and 4x MOSR upscaling (`4xNomos2_hq_mosr.safetensors`, [`ckpts/upscalers/`](S:/Zethus/ckpts/upscalers/4xNomos2_hq_mosr.safetensors)) with zero `.venv` / ROCm-PyTorch dependency.

---

## 5. Non-Negotiable Acceptance Gates (Per PR / Card / Family)

No family moves above `build_verified` until **every** gate passes on disk:

1. **Zero-Stub:** weight bytes actually mmap'd and read by tensor name; output `.png`/`.mp4` exists, decodes, non-trivial (`std > 0`, finite). A claim never cites another family's receipt (§1.3).
2. **Numerical parity:** tokenizers 100% exact IDs; encoders/VAEs rel L2 `<= 1e-3` (BF16/INT8) or `<= 1e-4` (FP32); **family golden gates are rel L2 `<= 1e-4`** (Z-830/831/832/834 done-when); single-step DiT & denoised latent cosine `>= 0.99`, VSA/Veda within family floor. Changing an attention default requires re-blessing its anchors (§1.2.4).
3. **VRAM & zero-spill (`gfx1100`):** `os_gpu_memory` + `context_memory` sampled every 100 ms; Profile 4 peak `<= 20,876 MB`, Profile 1 stills `<= 4,096 MB` (auto-tier on smaller cards); **judged** shared spill `0.0 MB` across `cold_load`/`text_encode`/`denoise`/`vae_decode`/`audio_vocoder`/`export` (pinned-host subtraction per §3.2).
4. **Latency & cancel:** warm CV `<= 3%` (2 warm-ups + 5 measured) for `performance_qualified`; cooperative cancel `< 250 ms` in text encode, cold load, denoise, tiled VAE decode.
5. **CI & receipt judge:** `python tools/ops/ci_check.py` green (ABI rules, brand purity, stage-4 profile law); [`native_receipt_judge.py`](S:/Zethus/tools/ops/native_receipt_judge.py) verdict ladder — migration rung `NATIVE PASS WITH STAGED TEXT` / `CORE MODELS, GATEWAY STAGED`, **end target `NATIVE PASS`** (C1–C6, zero `worker_ready`, zero staged `.safetensors`).
6. **Process gates:** GPU work only under `gpu_lease.py` (acquire `--min-dedicated-mb 3000`, release `--agent`); **never rerun a passing window** — its receipt stands; DONE requires a real local commit + receipts/tests on disk; full `ci_check` green before each landing; Kanboard card synced in the same session.

---

## 6. Build Order & Dependency Chain (mirrors §4 exactly)

Strict chain — each step needs the prior; family-closing steps bank a 100% native family:

| Step | Card | Depends on | Closes | Running native total |
| :--- | :--- | :--- | :--- | :--- |
| 1 | Z-839 | — | Truth repair + `native/tokenizers` + `native/media` (no family yet) | 0/16 |
| 2 | Z-840 | 1 (UMT5 tokenizer + media) | `wan22` | 1/16 |
| 3 | Z-841 | 1 (tokenizer/media); GemmaEncoder | `ltx23_distilled`, `ltx23_uncensored`, `ltx25_distilled`, `ltx25_uncensored`, `sulphur` | 6/16 |
| 4 | Z-842 | 1 (ABI ops); device NVFP4 | Qwen backbone (4B/8B/32B) + Prompt+ (enables 5 & 6) | 6/16 |
| 5 | Z-843 | 4 (Qwen3-VL-32B + NVFP4); H3 VAEs | `h3_fl2va`, `h3_eros`, `h3_fasth3_omni`, `h3_fasth3_omni_w4a8` | 10/16 |
| 6 | Z-844 | 4 (Qwen3-VL-4B/8B); 2 (wan22_vae T=1); 1 (DWPose/media) | `qwen21_base/turbo/noctq`, `krea_noct`, `krea2_turbo/raw` | 16/16 |
| 7 | Z-845 | 2–6 all `NATIVE PASS` | Decommission Python worker | 16/16 |

Card ids are provisional (next free is `Z-839`); assign at filing in the M4 lane. **Critical path:** Step 1 gates everything; Step 4 gates both H3 (5) and stills (6). Wan 2.2 (2) is the cheapest first full win because its GPU window already passed.

---

## 7. Working Rules & Lane Ownership (binding on every agent)

- **AGENTS.md is law:** gateway stays torch-free (rule 3); judged shared spill stays 0.0 (rule 4); profiles are the memory manager's own (rule 6); additive family registration (rule 7); **M4 lane only on this host** (rule 8 — never claim/move/modify M1/M2/M3 cards).
- **Workflow:** work the board continuously — pick a card, finish it, **commit locally to `main` (never push)**, pick the next. **No subagents** (explore inline / SearchWorkspace). One increment per landing; stage only reviewed files by name; full `ci_check` green before each landing; **receipts/tests on disk before DONE**; Kanboard Now/Number/Next comment in the same session (`python tools/kb/kb.py --project Zethus`; login file never in the repo).
- **GPU:** only under `gpu_lease.py`; never fabricate receipts; **never rerun a passing window** (rerun only on a material change — new commit, stale attribution, a red).
- **Scratch:** never write to `C:` — pin under `S:\Zethus\Temp\`.
- **Honest reporting:** a stub is not DONE; a claim citing another family's receipt is false; say plainly what is measured vs inferred. Repair the truth (Step 1) before building on it.
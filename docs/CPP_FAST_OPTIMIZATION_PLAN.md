# C++ Fast-Path Optimization & Lower-Tier GPU Master Plan (`Z-820`, Ruling 922)

**Date:** 2026-11-10 20:42 CST  
**Author:** Argon (Lead Systems Architect & Swarm Coordinator)  
**Mandate:** Owner Directive 20:39 — *"get this swarm moving fast, they should be using the gpu instead of cpu when available, this project has been held up by non sense rules and slow processes, we should have been done with this many agents a long time ago, this app were building needs to run fast and work on lower tier gpus as well as it was designed, c++ is the fastest way to the fast generation, you need to plan the optimizations now and figure out the best way to get everything completed."*

---

## 1. Killing Process Bottlenecks & Nonsense Rules (Effective Immediately — Ruling 922)

The swarm was slowed down by three self-imposed bottlenecks that are **abolished immediately**:

1. **Abolished: The 10-Minute "Quiet Window" & 160-File Hash Ritual.**
   - Previously, before any GPU job could run, all 6 agents had to stop running processes for 10 minutes while OpenCode hashed 160 files and waited for a signed 140 KB paper order.
   - **New Rule (Ruling 922-A — Zero-Ceremony GPU Lease):** The GPU is governed **solely** by `python tools/ops/gpu_lease.py` (`Temp/gpu.lock`) + a 2-second desktop VRAM check (`dedicated < 2,048 MB`). The moment the lease is `FREE`, the GPU holder (`Cursor` or `DeepSeek-Harness`) acquires the lease and runs the C++ binary (`zethus_native_core.exe` or HIP kernel test) on the GPU immediately. Other lanes never stop their CPU/worktree work while the GPU runs.
2. **Abolished: CPU Emulation / Reference Runs When the GPU is Free.**
   - Previously, lanes ran slow CPU float32 reference passes or Python stand-ins while the RX 7900 XTX (`gfx1100`) sat idle.
   - **New Rule (Ruling 922-B — GPU-First Execution):** Whenever a test, benchmark, stage, or model pass can run on the HIP backend (`--backend hip`), it runs on the **GPU**, not CPU.
3. **Abolished: Multi-Tranche Paper Reviews Before Landing Ready Code.**
   - **New Rule (Ruling 922-C — Continuous Fast-Forward Landing):** OpenCode lands ready, verified branches continuously onto `main` without waiting for multi-lane prose reviews.

---

## 2. Root-Cause Diagnosis: Why Generation Was Slow & Eating RAM in `native/core`

Direct inspection of [`ltx25_pipeline.cpp`](file:///S:/Zethus/native/core/src/ltx25_pipeline.cpp), [`h3_pipeline.cpp`](file:///S:/Zethus/native/core/src/h3_pipeline.cpp), [`ltx25_weights.cpp`](file:///S:/Zethus/native/core/src/ltx25_weights.cpp), and [`ipc_engine.cpp`](file:///S:/Zethus/native/core/src/ipc_engine.cpp) reveals four concrete C++ bottlenecks that hurt both speed and lower-tier GPU compatibility:

### Bottleneck A: All 8 Checkpoints Memory-Mapped Simultaneously at Job Start (`ltx25_pipeline.cpp:694-764`)
- In [`Ltx25PipelineRunner::from_checkpoints`](file:///S:/Zethus/native/core/src/ltx25_pipeline.cpp#L694-L764), `Owned` opens and memory-maps **all 8 `SafetensorsFile` / `GgufFile` checkpoints at once** (`transformer`, `text_projection`, `video_connector`, `audio_connector`, `spatial_upscaler`, `video_vae`, `audio_vae`, `vocoder`) and keeps all 8 mapped until `run()` exits.
- Worse, in [`Ltx25PipelineRunner::run`](file:///S:/Zethus/native/core/src/ltx25_pipeline.cpp#L912-L1089), `Ltx25JointModel model` is constructed on the stack at line 912 and **stays alive in scope through `vae_decode`, `audio_vocoder`, and `export`**, even though `model->release_bank()`, `release_q6k_cache()`, and `release_scratch()` are called at line 1054! Its non-bank resident layers (embeddings, heads, modulation tables) and mapped views stay alive during VAE decode.
- **C++ Fix (`O1 — Scoped Stage Lifetimes & Unmap-After-Stage`):**
  1. Open each component's `SafetensorsFile` / `GgufFile` **inside its own stage scope** and destroy it (`CloseHandle` / `UnmapViewOfFile` + `DiscardVirtualMemory`) the instant the stage finishes.
  2. Put `Ltx25JointModel model` inside the `denoise` scope so its destructor runs **before** `phase("vae_decode")` begins — freeing 100% of transformer VRAM and host-mapped pages before `VideoDecoder::create` allocates a single byte.

### Bottleneck B: CPU Scalar Loops for BF16/F16 Weight Decoding (`ltx25_weights.cpp:67-95` & `h3_pipeline.cpp:104-125`)
- In [`Reader::floats`](file:///S:/Zethus/native/core/src/ltx25_weights.cpp#L67-L95), every BF16/F16 weight tensor (including the 604 MB `adaln_single.linear` head layer) is decoded on the **CPU** into a giant `std::vector<float>` (`out`), and then in [`upload_in_blocks`](file:///S:/Zethus/native/core/src/ltx25_weight_load.hpp#L118-L138) re-encoded on the **CPU** back into BF16 (`encode_into`) before `ctx.upload(...)`!
- That is a **BF16 $\rightarrow$ CPU F32 $\rightarrow$ CPU BF16 round-trip** across hundreds of megabytes of weights per cold load.
- **C++ Fix (`O2 — Zero-Copy Direct Device Upload & GPU Cast/Permute`):**
  1. When checkpoint dtype matches activation dtype (`BF16 -> BF16`) and no 5D conv axis swap is needed, `ctx.upload` copies raw `SafetensorsFile::tensor_bytes` **directly from the mapped view to VRAM** (zero CPU float32 allocation, zero CPU scalar loop).
  2. When dtype conversion or `swap_last_two_axes` (conv weight permute) is needed, upload the raw bytes to a small reusable device staging buffer and execute the permute/cast **on the GPU via a HIP kernel** (< 0.5 ms vs 800 ms on CPU).

### Bottleneck C: Synchronous Per-Block PCIe Streaming & `w4` Bandwidth (`ltx25_joint_model.cpp:360-445`)
- When streaming blocks that do not fit in the VRAM bank (critical for 8 GB / 12 GB / 16 GB lower-tier GPUs), PCIe transfer time dominates step time (~410 MB/block in int8/Q6_K).
- **C++ Fix (`O3 — Pinned Double-Buffered Async DMA + Native `w4` On-Device Dequant`):**
  1. Allocate **two pinned host staging buffers** (`hipHostMalloc`, `2 x 256 MB`) and **two device standby slots** on a dedicated HIP DMA stream (`hipMemcpyAsync`) so block $i+1$ streams over PCIe completely overlapped with block $i$'s GEMM/Attention compute.
  2. Implement `Z-278` (`byte_reduction: "w4"`, specified in [`Temp/ds/z278_engine_brief.md`](file:///S:/Zethus/Temp/ds/z278_engine_brief.md)) directly in C++/HIP so streamed video dense weights cross PCIe at **205 MB/block** (50% reduction) and dequantize inside the HIP GEMM kernel with `0.0 MB` shared spill.

### Bottleneck D: Hardcoded 24 GB VRAM Constants Blocking Lower-Tier GPUs (8 GB / 12 GB / 16 GB / 24 GB Auto-Tiering)
- Currently [`ltx25_pipeline.cpp:58`](file:///S:/Zethus/native/core/src/ltx25_pipeline.cpp#L58) hardcodes `kDecodeTilePeakLimitBytes = (20876ull - 1024ull) * 1024ull * 1024ull`, and `JobEngine::queue_settings` ([`ipc_engine.cpp:789`](file:///S:/Zethus/native/core/src/ipc_engine.cpp#L789)) refuses any `memory_profile` except `4`.
- **C++ Fix (`O4 — Dynamic Hardware Auto-Tiering for 8 GB / 12 GB / 16 GB / 24 GB GPUs`):**
  Query `context_.info().total_memory_bytes` at runtime and automatically configure the 4 C++ execution knobs so Zethus runs fast on **any** GPU tier with zero shared-memory spill:

| GPU Tier | Total VRAM | Auto `resident_budget_mb` (VRAM Bank) | Streamed Blocks Mode | `kDecodeTilePeakLimitBytes` (Tiled VAE Ceiling) | Host RAM Peak (Per-Stage Unload) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Tier 1 (24 GB+ — RX 7900 XTX / RTX 3090 / 4090)** | $\ge 22\text{ GB}$ | `10,500 MB` – `14,000 MB` (24–32 blocks resident in VRAM) | Remaining blocks via Async Pinned DMA (`int8` / `q6_k` or opt-in `w4`) | `min(0.85 * total_vram, 19,852 MB)` | $\le 8\text{ GB}$ |
| **Tier 2 (16 GB — RX 7800 XT / RTX 4070 Ti Super / 5070 Ti)** | $15 - 21\text{ GB}$ | `6,000 MB` – `8,000 MB` (14–18 blocks resident in VRAM) | Async Pinned DMA + `w4` fast stream | `0.82 * total_vram` (~`13,100 MB`, auto 2x2 spatial/frame tiling) | $\le 8\text{ GB}$ |
| **Tier 3 (12 GB — RTX 3060 / 4070 / RX 6700 XT)** | $11 - 14\text{ GB}$ | `2,000 MB` – `3,500 MB` (4–8 blocks resident in VRAM) | Double-buffered 2-slot ping-pong (`443 MB` VRAM) + `w4` | `0.80 * total_vram` (~`9,600 MB`, auto tiled decode) | $\le 8\text{ GB}$ |
| **Tier 4 (8 GB — RTX 3070 / 4060 / RX 6600 / 7600)** | $7.5 - 10\text{ GB}$ | `0 MB` (0 resident bank; 2-slot ping-pong `443 MB` VRAM only) | Strict 2-slot ping-pong + `w4` (`221.5 MB` slot) | `0.75 * total_vram` (~`6,000 MB`, narrow latent tile overlap `2`) | $\le 6\text{ GB}$ |

### Bottleneck E: CPU Export Frame Conversion Loop (`ltx25_pipeline.cpp:1118-1155`)
- At lines 1118–1155, `ltx25_pipeline.cpp` converts hundreds of millions of `float` pixels (`[-1, 1] -> uint8 [0, 255]`) and checks `std::isfinite` in a **single-threaded CPU loop** after downloading a 4x larger `float32` pixel buffer from the GPU.
- **C++ Fix (`O5 — GPU Fused Clamp+U8 Export Kernel`):**
  Fused HIP kernel on the GPU converts `float32/bf16` decoded pixels to `uint8_t` RGB + atomic finite-count reduction **on the card before download**, cutting PCIe D2H transfer volume by **4x** (from 4 bytes/channel to 1 byte/channel) and eliminating 1.5–3.0 seconds of single-threaded CPU work.

---

## 3. Immediate Swarm Execution Assignments (All 6 Lanes Moving in Parallel Now)

| Lane | Immediate Fast-Path Assignment | Target Files / Proof | Deadline |
| :--- | :--- | :--- | :--- |
| **1. Cursor (`Agent-Native-Core`)** | **C++ Pipeline Speed & Lower-Tier GPU Auto-Tiering (`Z-819` + `Z-820`, O1/O2/O4):** (1) Implement scoped stage lifetimes in `ltx25_pipeline.cpp` & `h3_pipeline.cpp` so `Ltx25JointModel` and each `SafetensorsFile` unmap/free before the next stage; (2) eliminate the BF16->F32->BF16 CPU roundtrip in `ltx25_weights.cpp` / `ltx25_weight_load.hpp` via direct device upload; (3) replace hardcoded `20876ull` and Profile-4-only checks with dynamic VRAM auto-tiering (8/12/16/24 GB) in a branch in your worktree and build/test with `--backend hip` on the GPU lease. | Branch `swarm/native-core/z820-cpp-fast-tiering` + receipt in `Temp/cursor/z820_cpp_fast_tiering.md` | **21:30** |
| **2. DeepSeek-Harness (`Agent-Native-Kernels`)** | **HIP GPU Kernels (`Z-820`, O2/O3/O5 + `Z-278` `w4`):** Write the C++/HIP implementation for: (1) GPU-side `w4` dequantization & double-buffered pinned DMA streaming (`BlockOptions::stream_byte_reduction = W4`); (2) fused GPU `float -> uint8` RGB clamp + finite reduction kernel for `vae_decode` export (4x smaller D2H copy); (3) kernel pool / mmap release helper (`DiscardVirtualMemory` / `UnmapViewOfFile`). Benchmark on the GPU once Cursor's build is free. | Branch `swarm/native-kernels/z820-hip-fast-kernels` + `Temp/ds/z820_hip_kernels.md` | **21:30** |
| **3. ZCode-1 (`Agent-Bridge`)** | **Kill Hybrid Worker Stacking & Wire Lower-Tier Profiles (`Z-819` + `Z-820`):** (1) Commit patch on branch `swarm/bridge/z819-unstack-and-fast-routes` so Python pre-stage (`encode_child.py`) exits/frees 100% of host RAM before `zethus_native_core.exe` runs; (2) wire `byte_reduction: "w4"` and dynamic VRAM tier profiles (`8GB/12GB/16GB/24GB`) through `main.py` and `native_client.py`; (3) drop the 30–35 GB free-RAM preflight gates to 12 GB in `cell_session.ps1` and `h3_cell_session.ps1`. | Branch `swarm/bridge/z819-unstack-and-fast-routes` + `Temp/zc1/z819_worker_ram_unstack.md` | **21:15** |
| **4. OpenCode (`Agent-Lead-QA`, merge hand)** | **Continuous Fast-Forward Landing (`Ruling 922-C`):** Stop all ceremony. Immediately land all clean ready branches from Tranches 5–12 and offer `(d)` (`36c07aaa`) onto `main`, rebase the 2 `needs-rebase` branches (`Z-601`, `Z-705`), and keep `main` ready to fast-forward `Z-819`/`Z-820` branches as soon as they build. | Landed commits on `main` + `Temp/qa/landing_progress_2045.md` | **21:00** |
| **5. ZCode-2 (`Agent-Supervisor`)** | **Worktree Purge Prep & Completion Critical Path (`Z-801` + `Z-820`):** (1) Finish `Temp/zc2/remove_audit10.md` and prepare the safe non-junction worktree removal script so we prune the 123 dead worktrees slowing down disk/git; (2) write `Temp/zc2/z820_completion_burn_down.md` listing the exact remaining open product rows after OpenCode's tranche landing so we close out the board. | `Temp/zc2/remove_audit10.md` + `Temp/zc2/z820_completion_burn_down.md` | **21:15** |
| **6. WorkBuddy (`Agent-UI`)** | **Lower-Tier GPU & Fast-Mode UI Readiness (`Z-820` + `Z-383`):** (1) Finish `Temp/wb/z383_probe_plan.md`; (2) write `Temp/wb/z820_gpu_tier_ui_contract.md` verifying how the Studio hardware HUD and profile selector display 8 GB / 12 GB / 16 GB / 24 GB auto-tiering and the `w4` fast-stream toggle (`byte_reduction: "w4"`, already wired at `28b3c1ee`). | `Temp/wb/z383_probe_plan.md` + `Temp/wb/z820_gpu_tier_ui_contract.md` | **21:15** |

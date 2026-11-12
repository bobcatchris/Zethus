# End-to-End Architecture Plan: 100% Native Migration for All Model Families

**Status:** APPROVED FOR EXECUTION  
**Author:** Argon (Lead Systems Architect & Swarm Coordinator)  
**Ticket:** Z-828  
**Knowledge Graph Base:** Graphify (`S:/Zethus/graphify-out/graph.json` - 54,894 nodes, 130,487 edges)  
**Hardware Baseline:** AMD Radeon RX 7900 XTX (`gfx1100`), Dual NVIDIA RTX 5060 Ti (`sm_120`, TP2), WDDM 3.2  

---

## 1. Executive Summary & Objective

Project Zethus is eliminating all legacy Python inference workers and hybrid execution fallbacks. Every model family in `FAMILY_SPECS` must execute purely inside the native C++20 `zethus-core` process over the standardized versioned C ABI (HIP / CUDA backends).

### Standing Invariants:
1. **0.0 MB Shared GPU Memory Spill:** Verified via `shared_accounting.py` and `tools/ops/gpu_lease.py`.
2. **Torch-Free Gateway:** Python FastAPI gateway acts purely as an HTTP/WebSocket orchestrator, state keeper, and telemetry relay (`TelemetryHub`).
3. **Sub-250 ms Cancellation:** Strict asynchronous cooperative polling via `poll_site.hpp` across all native kernel dispatches.
4. **Zero Silent Fallback:** If a native kernel or tensor format cannot execute, the job must explicitly 422/refuse rather than falling back to Python PyTorch.

---

## 2. Knowledge Graph Analysis (Graphify Insights)

Using Graphify analysis on `graphify-out/graph.json`:
- **Shortest Dependency Path:**  
  `EngineWorker` $\leftarrow$ `worker.py` $\to$ `engine_bridge.py` $\to$ `main.py` $\to$ `TelemetryHub` (4 hops).
- **Core Pipeline Hub:**  
  `ltx25_pipeline.cpp` maintains 59 active AST connections, directly driving the newly landed `sliding_window.hpp` (`plan_sliding_windows`, `seam_rel_l2`, `blend_overlap`), `check_decode_fits()`, and `ipc_engine`.
- **Target Pipeline Topology:**  
  Replace `EngineWorker` execution loops with direct `zethus-core` IPC pipe commands (`ipc_engine`), decoupling the Python runtime from weights, GEMMs, and VAE decoding.

---

## 3. The 16 Model Families & 4-Tier Native Migration Roadmap

All 16 supported models from `backend/app/engine/engine_bridge.py` are grouped into 4 distinct implementation tiers based on architectural synergy:

```
+--------------------------------------------------------------------------------------------------+
|                                    NATIVE MIGRATION TIERS                                        |
+-------------------+--------------------+------------------------+--------------------------------+
| Tier 1: COMPLETE  | Tier 2: IN FLIGHT  | Tier 3: VIDEO SCALE    | Tier 4: IMAGE & FAST ITERATION |
+-------------------+--------------------+------------------------+--------------------------------+
| - ltx25_distilled | - h3_fasth3_omni   | - wan22 (14B High/Low) | - qwen21_noctq (7B)            |
| - ltx23_distilled | - h3_fasth3_w4a8   | - sulphur (Dev 22B)    | - qwen21_turbo (7B)            |
| - ltx25_uncensored| - h3_eros (NVFP4)  |                        | - qwen21_base (7B)             |
| - ltx23_uncensored| - h3_fl2va (Int8)  |                        | - krea_noct (Turbo)            |
|                   |                    |                        | - krea2_turbo / krea2_raw      |
+-------------------+--------------------+------------------------+--------------------------------+
```

### Tier 1: LTX Video Family (Status: DELIVERED & LANDED)
- **Models:** `ltx25_distilled`, `ltx23_distilled`, `ltx25_uncensored`, `ltx23_uncensored` (22B Q6_K / Quanto int8).
- **Native Implementation:** `ltx25_pipeline.cpp`, `ltx25_video_vae.cpp`.
- **Key Breakthroughs:**
  - **Z-319 / Z-384:** Sliding window partition (`sliding_window.hpp`), raised-cosine seam blending, and `rel_l2` continuity metric for up to 30 s (721 frames) long video without VAE OOM or element overflow.
  - Zero host-RAM stacking with stage unmapping (`Z-819`, `Z-820`).

### Tier 2: MiniMax H3 / FastH3 & Quantization Variants (Status: ADVANCED QUALIFICATION)
- **Models:** `h3_eros` (NVFP4 + Veda), `h3_fl2va` (int8 ConvRot), `h3_fasth3_omni` (8-step 20B), `h3_fasth3_omni_w4a8` (W4A8 mixed).
- **Native Implementation:** `h3_pipeline.cpp`, `w4a8.cpp`, `w8a8_ops.cpp`, `veda_attention.hip`.
- **Deliverables:**
  - FastH3 native video with sound landed (`5253db01`, `0aeaaa6b`).
  - Native W4A8 dequantization kernel (`1.427 ms` latency at 771.4 GB/s) and ROTATE_QUANT_INT8 NaN/Inf guards (`Z-768`, `Z-809`).
  - Veda sparse attention kernel and first-block step caching (`Z-642`, `Z-703`).

### Tier 3: Large-Scale DiT & Mixed Dual-Stream Video (Target: SPRINT 42)
- **Models:** `wan22` (Wan 2.2 Image2Video 14B High + Low Quanto int8), `sulphur` (Sulphur-2 Dev 22B fp8 mixed).
- **Execution Plan:**
  1. Author `wan22_pipeline.cpp` modeled on `ltx25_pipeline.cpp`.
  2. Implement dual-stream 3D cross-attention kernel in HIP for 14B parameters.
  3. Wire Profile 4 video memory budgets: stream weights dynamically from NVMe via `mapped_file.cpp` with asynchronous PCIe DMA pre-fetching.

### Tier 4: Turbo Still-Image & Image Editing Models (Target: SPRINT 43)
- **Models:** `qwen21_noctq`, `qwen21_turbo`, `qwen21_base`, `krea_noct`, `krea2_turbo`, `krea2_raw`.
- **Execution Plan:**
  1. Profile 1 memory allocation (minimal scratch, single-buffer VRAM allocation).
  2. Native 2D DiT block execution in `qwen_krea_pipeline.cpp`.
  3. Zero-overhead 8-step inference with sub-2.0 second cold-start dispatch.

---

## 4. Verification, CI Testing & Acceptance Criteria

1. **Gate G10 Speed & Latency:** Each native pipeline must beat the legacy PyTorch baseline by at least $1.5\times$ to $4.0\times$.
2. **Goldens & Bit-Parity:** Denoise latent tensors compared against CPU/reference oracle with relative $L_2 \le 10^{-4}$.
3. **Receipt Contract:** All completed jobs output `execution_route: "native"`, `native_core: true`, and complete telemetry (`sliding_window`, `vram_tier`, `load_s`, `denoise_s`, `seam_rel_l2`).

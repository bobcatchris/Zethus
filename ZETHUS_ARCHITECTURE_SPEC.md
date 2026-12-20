# Technical Architecture & Migration Specification: Project "Zethus"
**High-Performance Headless Engine & Modern Studio Platform for Generative Media**  
**Document Version:** 1.0.0  
**Target Hardware:** AMD Radeon RX 7900 XTX (Navi 31 / gfx1100, 24 GB GDDR6, ROCm 7.13 / HIP 7.2.0, Windows 11 WDDM 3.x)  
**Reference Source:** `G:\1ai\Zethus`  
**Authors:** Parent Agent & Argon (Silicon & GPU Kernel Architecture Specialist)  

---

## 1. Architectural Philosophy & System Topology

Project **Zethus** is engineered around the complete decoupling of deep learning inference from user interface presentation. The legacy monolithic Gradio architecture of Zethus is dismantled into a modern two-tier client/server system:

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          ZETHUS STUDIO (Frontend)                           │
│             React 19 + Vite + Tailwind CSS + shadcn/ui + Zustand            │
│  ┌───────────────────────┬───────────────────────┬───────────────────────┐  │
│  │     Studio Canvas     │      Prompt Lab       │     Telemetry HUD     │  │
│  │ (Latent Stream, Scruby│ (Syntax Tokens, LoRA  │ (VRAM Meter, TFLOP/s, │  │
│  │  Waveform, A/B Split) │  Aspect Ratio, Preset)│  Step Sparkline, Badg)│  │
│  └───────────────────────┴───────────────────────┴───────────────────────┘  │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │ HTTP REST (Port 8000) & WebSockets
┌──────────────────────────────────────▼──────────────────────────────────────┐
│                    ZETHUS API GATEWAY (FastAPI / Uvicorn)                   │
│  • Endpoint Routing: /api/v1/generate, /api/v1/models, /api/v1/cancel       │
│  • WebSocket Hub: Real-time telemetry broadcasting + 10 fps binary previews │
│  • Concurrency Gatekeeper: ZethusHardwareLock (strictly 1 active job)       │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │ Fast Inter-Process Queue (IPC / Shared Memory)
┌──────────────────────────────────────▼──────────────────────────────────────┐
│                   ZETHUS CORE ENGINE (Dedicated Worker Process)             │
│  ┌───────────────────────────┬───────────────────────────┬───────────────┐  │
│  │    Pipeline Scheduler     │     MMGP Memory Guard     │ Model Factory │  │
│  │  (TeaCache / Fast8 /      │   (Profile 4 / HoldBlocks │ (H3 / LTX /   │  │
│  │   Euler Flow Matching)    │    WDDM <20.8GB Ceiling)  │  Wan2.2 / Krea│  │
│  └─────────────┬─────────────┴─────────────┬─────────────┴───────┬───────┘  │
│                │                           │                     │          │
│  ┌─────────────▼───────────────────────────▼─────────────────────▼───────┐  │
│  │                     RDNA3 SILICON KERNEL SUITE (gfx1100)              │  │
│  │  • zethus_veda.pyd (Native Wave32 HIP Sparse Attention)                │  │
│  │  • hip_flash.py (Native HIP FlashAttention)                           │  │
│  │  • nvfp4_kmajor.py (Transposed K-Major GEMM @ 106 TFLOP/s)            │  │
│  │  • rocm_tuning.py (WDDM Command Pacing & Launch Flushes)              │  │
│  │  • rocm_elementwise.py (Fused SwiGLU, RMSNorm+RoPE, Gated Residuals)  │  │
│  │  • vae_pipeline.py (Tiled Spatial/Temporal Causal VAE)                │  │
│  └───────────────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Target Silicon Execution Specifications (AMD RDNA3 / `gfx1100`)

### 2.1 Silicon Physical Ceiling
* **GPU Architecture:** Navi 31 (`gfx1100`), 5 nm GCD + 6 nm MCDs.
* **Compute Units:** 96 CUs, 6,144 Stream Processors, boosting to 2.526 GHz.
* **Peak BF16 Matrix Compute:**
  $$\text{Peak TFLOP/s} = 6144 \text{ SPs} \times 4 \text{ ops/clock} \times 2.526 \text{ GHz} = \mathbf{124.18\text{ TFLOP/s}}$$
* **Memory Subsystem:** 24 GB GDDR6 @ 960 GB/s + 96 MB Infinity Cache (2.9 TB/s effective bandwidth).

### 2.2 Dense BF16 GEMM Throughput & Roofline Parity
* **rocBLAS Sustained Efficiency:** In steady-state diffusion forwards, dense matrix multiplications must sustain **103–106 TFLOP/s**, representing **83–86% of the theoretical physical ceiling**.
* Squeezing dense 20-step BF16 forwards below 6.95s on Navi 31 is mathematically impossible without algorithmic step skipping (TeaCache) or step distillation (Fast8), because GEMM arithmetic alone accounts for 5.47s of execution time.

### 2.3 RDNA3 Kernel Suite Specifications

| Kernel Subsystem | File & Implementation | Silicon Mechanism & Performance Ceiling |
| :--- | :--- | :--- |
| **Native Sparse Attention** | `backend/app/kernels/zethus_veda.pyd` (`veda_sparse_rdna3.hip`) | Hand-tuned C++/HIP kernel utilizing `v_wmma_f16_16x16x16_f16` instructions with FP32 accumulators. Drops 15,055-token forward attention from 2.5s to **0.71s/step** across 50 blocks. |
| **Native FlashAttention** | `backend/app/kernels/hip_flash.py` | Native HIP/WMMA flash attention implementation delivering **87 ms** forward passes per block without Triton compilation overhead. |
| **K-Major Transposed Dequantization** | `backend/app/quant/nvfp4_kmajor.py` | Slices and dequantizes 4-bit NVFP4 weights directly into transposed $(K, N)$ layout in GPU SRAM/L2. Allows rocBLAS to run contiguous $x \times W_t$ GEMMs at **106 TFLOP/s** (vs 64–78 TFLOP/s for standard TN GEMMs). Total dequant overhead: **$\le 0.125\text{ s/step}$**. |
| **WDDM Command Launch Pacer** | `backend/app/engine/rocm_pacing.py` (`rocm_tuning.py`) | Slices giant GEMM launches into **7–20 ms** execution chunks interleaved with `hipStreamQuery()` flushes. Prevents Windows 11 desktop compositor command starvation, recovering **7–12%** throughput. |
| **Fused Elementwise Kernels** | `backend/app/kernels/elementwise.py` | Fuses multi-pass PyTorch operations into single memory sweeps: <br>• Fused partial-rotary RMSNorm + RoPE: $\le 0.055\text{ s/step}$<br>• Fused SwiGLU (`silu_ * mul_`): $\le 0.100\text{ s/step}$<br>• Fused Gated Residuals: $\le 0.065\text{ s/step}$. |
| **Tiled Causal VAE Decoding** | `backend/app/engine/vae/tiled_vae.py` | Slices 124-frame decoding into $256\times 256$ spatial tiles and 16-frame temporal chunks with 4-frame blending. Cuts decode latency from **20.9s to 12.2s**. |

---

## 3. MMGP Memory Planner & Zero-PCIe Streaming

### 3.1 VRAM Allocation Budget & Safety Boundaries
Under Windows 11 WDDM 3.x, exceeding 22.8 GB triggers automatic paging into host system RAM over PCIe, causing a $17\times$ performance collapse. Zethus enforces strict memory guarding:

$$\begin{aligned}
\text{Model Transformer Weights (NVFP4 / int8)} &= 12.30\text{ GB} \\
\text{Forward Peak Activations} &= 2.90\text{ GB} \\
\text{Working Scratchpad \& KV Buffers} &= 1.40\text{ GB} \\
\hline
\mathbf{\text{Peak Dedicated Allocation}} &= \mathbf{16.60\text{ GB}} \\
\mathbf{\text{WDDM Safety Margin (Free)}} &= \mathbf{4.20\text{ GB}} \quad (\text{Strictly } \ge 2.0\text{ GB}) \\
\mathbf{\text{Shared GPU Memory}} &= \mathbf{0.0\text{ MB}} \quad (\text{Strictly zero})
\end{aligned}$$

### 3.2 The `hold_blocks` Zero-PCIe Streaming Mechanism
1. **Step 1 Warm-up:** The 50 transformer blocks are loaded into dedicated VRAM sequentially using asynchronous memory streams.
2. **Step 1 Exit Evaluation:** The `hold_blocks` allocator evaluates peak VRAM. Since total peak usage ($16.6\text{ GB}$) is well beneath the $20.8\text{ GB}$ operating cap, all 50 blocks are locked into high-bandwidth GDDR6 memory.
3. **Steps 2 through $N$:** PCIe bus streaming drops to **0.0 GB/s**. Denoising executes entirely within the GPU's local 960 GB/s memory bus and 96 MB Infinity Cache.

---

## 4. Algorithmic FLOP Reductions & Optimizations

### 4.1 TeaCache (Temporal Attention Caching)
Diffusion Transformers exhibit extreme temporal feature stability during middle timesteps ($t \in [0.2, 0.8]$). Zethus integrates TeaCache to skip redundant forward computations:

1. **Relative Delta Metric:**
   At each step $t$, compute the $L_1$ input difference ratio between the current modulated latent $x_t$ and previous latent $x_{t-1}$:
   $$\Delta_t = \frac{\|x_t - x_{t-1}\|_1}{\|x_{t-1}\|_1}$$
2. **Threshold Evaluation:**
   If $\Delta_t < \theta_{\text{tea}}$ (calibrated threshold $\theta_{\text{tea}} \approx 0.10$ for video DiTs):
   * Skip evaluation of all 50 DiT blocks.
   * Reuse the previous step's modulated velocity vector $v_{t-1}$.
   * Apply Euler step directly: $x_{t+1} = x_t + \Delta \sigma \cdot v_{t-1}$.
3. **Performance Impact:**
   Skips 30–40% of steps during a 20-step generation, requiring only **12–14 actual forward evaluations** and reducing total denoise time by **30–35%** with imperceptible quality difference.

### 4.2 Fast8 Distillation Scheduling
Native integration of Euler-Flow matching calibrated specifically for distilled 8-step checkpoints (`FastH3`, `LTX-2.5 8-step`, `Krea Noct Turbo`), achieving full generation in **~56s** for 33B models and **~24s** for 12B models.

### 4.3 Persistent HIP Graph Warm Starts
For steady-state diffusion iterations where sequence shapes remain static ($M=15,055$ tokens), capture the transformer block sequence into a persistent HIP Graph. This bypasses Python interpreter dispatch latency and executes denoise loops with microsecond-level host latency.

---

## 5. File-by-File Surgical Extraction Map from `G:\1ai\Zethus`

When initializing the Zethus codebase, extract the core math and kernel assets from `G:\1ai\Zethus` using this exact mapping:

| Source File in `G:\1ai\Zethus` | Target File in `S:\Zethus` | Extraction & Sanitization Instructions |
| :--- | :--- | :--- |
| `shared/kernels/zethus_veda.pyd` | `backend/app/kernels/zethus_veda.pyd` | Copy binary directly. Pure C++/HIP extension compiled for RDNA3. |
| `_diag/wmma_ext/veda_sparse_rdna3.hip` | `backend/app/kernels/src/veda_sparse_rdna3.hip` | Source HIP file for custom compilations. |
| `shared/kernels/hip_flash.py` | `backend/app/kernels/hip_flash.py` | Extract standalone FlashAttention wrapper; remove any Gradio dependencies. |
| `models/minimax_h3/nvfp4_kmajor.py` | `backend/app/quant/nvfp4_kmajor.py` | Extract K-major dequantizer; strip legacy print logs. |
| `models/minimax_h3/rocm_tuning.py` | `backend/app/engine/rocm_pacing.py` | Extract launch pacer, `hold_blocks` logic, and `hipStreamQuery` flushes. |
| `models/minimax_h3/rocm_elementwise.py` & `rocm_rms_rope.py` | `backend/app/kernels/elementwise.py` | Extract fused SwiGLU, RMSNorm+RoPE, and gated residual kernels. |
| `mmgp/` (`__init__.py`, `_lazy.py`, `offload.py`) | `backend/app/memory/mmgp/` | Extract Profile 4 allocation planner and memory budget manager. |
| `defaults/` (All tuned presets) | `backend/app/presets/` | Copy tuned JSON presets for LTX-2.5, Wan2.2, Krea2 Noct, MiniMax H3, and LTX-2.3. |

---

## 6. Project Directory Structure

```text
S:\Zethus\
├── backend/
│   ├── app/
│   │   ├── api/                     # FastAPI routing
│   │   │   ├── v1/
│   │   │   │   ├── generate.py      # POST /generate, POST /cancel
│   │   │   │   ├── models.py        # GET /models
│   │   │   │   ├── presets.py       # GET /presets
│   │   │   │   └── system.py        # GET /system/health
│   │   ├── engine/                  # Core inference runtime
│   │   │   ├── dit/                 # Wan 2.1/2.2, MiniMax H3, LTX-2, Krea 2
│   │   │   ├── vae/                 # Tiled spatial/temporal causal VAE
│   │   │   ├── schedulers/          # Euler, FlowMatching, TeaCache wrapper
│   │   │   ├── rocm_pacing.py       # WDDM launch pacer & stream queries
│   │   │   └── worker.py            # Isolated execution subprocess
│   │   ├── kernels/                 # Hardware acceleration suite
│   │   │   ├── zethus_veda.pyd       # Native RDNA3 sparse attention
│   │   │   ├── hip_flash.py         # Native RDNA3 FlashAttention
│   │   │   └── elementwise.py       # Fused RMSNorm, RoPE, SwiGLU
│   │   ├── memory/                  # VRAM management
│   │   │   └── mmgp/                # Profile 4 planner & hold_blocks
│   │   ├── quant/                   # Dequantization & loaders
│   │   │   ├── nvfp4_kmajor.py      # Transposed K-major dequantizer
│   │   │   └── gguf_loader.py       # Dense cached GGUF reader
│   │   ├── ws/                      # WebSocket hubs
│   │   │   └── telemetry.py         # Progress & 10 fps binary preview streaming
│   │   └── main.py                  # Server entry point
│   ├── requirements.txt
│   └── run-backend.bat
├── frontend/                        # React 19 + Vite + Tailwind CSS + shadcn/ui
│   ├── src/
│   │   ├── components/
│   │   │   ├── Canvas/              # Latent preview, timeline scrubber, A/B compare
│   │   │   ├── Controls/            # Prompt lab, LoRA drawer, aspect ratios
│   │   │   ├── Telemetry/           # VRAM thermometer, TFLOP/s gauge, sparkline
│   │   │   └── Presets/             # One-click cards (Instant, Cinematic, Lip-Sync)
│   │   ├── hooks/                   # useZethusSocket (binary frame decoding)
│   │   ├── stores/                  # Zustand state stores
│   │   ├── App.tsx
│   │   └── main.tsx
│   ├── package.json
│   ├── vite.config.ts
│   └── run-frontend.bat
└── docs/                            # PRD and Technical Architecture Specifications
    ├── ZETHUS_PRD.md
    └── ZETHUS_ARCHITECTURE_SPEC.md
```

---

## 7. Phased Implementation Roadmap

### Phase 1: Engine Scaffolding & Kernel Extraction
1. Initialize the `backend/` directory structure and create virtual environment.
2. Ingest `zethus_veda.pyd`, `hip_flash.py`, `nvfp4_kmajor.py`, and `mmgp/` from `G:\1ai\Zethus`.
3. Implement `worker.py` with `ZethusHardwareLock` and orphan process watchdog.
4. Execute test GEMM benchmark: verify 103+ TFLOP/s dense BF16 and 0.0 MB shared VRAM.

### Phase 2: FastAPI Gateway & WebSocket Hub
1. Implement REST endpoints (`/api/v1/generate`, `/api/v1/cancel`, `/api/v1/models`).
2. Build WebSocket telemetry broadcaster emitting JSON progress packets.
3. Build binary latent preview broadcaster streaming 10 fps WebP frames from intermediate latents.
4. Verify sub-250ms cancellation latency.

### Phase 3: Studio UI Construction
1. Scaffold `frontend/` using Vite, React 19, Tailwind CSS, and shadcn/ui.
2. Build the Studio Canvas with integrated timeline scrubber and audio waveform visualizer.
3. Build the Hardware Telemetry HUD with dedicated VRAM bar (20.8 GB ceiling) and 0.0 MB badge.
4. Connect the WebSocket client hook (`useZethusSocket`) to live backend streams.

### Phase 4: Full Validation & Packaging
1. Integrate TeaCache into the DiT scheduler and verify 30–35% step savings.
2. Test all 5 primary presets (Krea Noct, Wan 2.2, H3 Fast8, LTX-2.5, LTX-2.3) for bit-identity against Zethus.
3. Package root launch script (`run-zethus.bat`) launching backend and frontend concurrently.

# Zethus Backend Rebuild & Setup Brief (For Agent Execution)

This brief is designed for autonomous coding agents tasked with standing up, extending, or rebuilding the backend for **Project Zethus**.

---

## 1. Quick Start & Setup

You do **NOT** need access to any private drives (e.g. `G:\1ai\Wan2GP`). The repository is **100% self-contained**: all model pipelines, Triton kernels, prompt enhancers, and memory management modules have been vendored directly into `backend/engine/`.

### Clone & Dependencies
```bash
git clone https://github.com/chrisconcepcion/Zethus.git
cd Zethus
```

### Frontend (Studio UI)
```bash
cd frontend
npm install
npm run dev
```
- Local Studio UI will be live at `http://localhost:31101`.
- For phone/tablet companion access over LAN: `npm run dev:lan`.

### Backend Engine
```bash
cd backend
python -m venv .venv
# Activate environment:
# Windows: .venv\Scripts\activate
# Linux:   source .venv/bin/activate
pip install -r requirements.txt
python -m uvicorn app.main:app --host 0.0.0.0 --port 31100 --reload
```
- API Documentation (Swagger): `http://localhost:31100/docs`

---

## 2. Repository Layout

```
Zethus/
├── frontend/                     # Zethus Studio UI (React 19, Vite, Tailwind CSS, Zustand)
│   ├── src/
│   │   ├── components/           # Stage, HeroMedia, Inspector Deck, Composer, Sidebar
│   │   ├── stores/               # Zustand state stores (useStudioStore, useEngineStore)
│   │   └── services/             # REST & WebSocket client gateways
│   └── package.json
│
├── backend/
│   ├── app/                      # FastAPI Gateway & Engine Worker
│   │   ├── main.py               # REST API & WebSocket endpoints
│   │   ├── config.py             # Global constants & path resolutions
│   │   ├── engine/
│   │   │   ├── engine_bridge.py  # Model factory & generation executor
│   │   │   ├── worker.py         # Subprocess worker & telemetry daemon
│   │   │   ├── rocm_pacing.py    # Zero-spill WDDM memory guard
│   │   │   └── prompt_plus.py    # Qwen3-VL universal prompt enhancer
│   │   └── kernels/
│   │       ├── src/              # Native C++/HIP kernel sources (Argon v2, VSA, Veda)
│   │       └── *.pyd             # Precompiled Windows binaries for gfx1100
│   │
│   └── engine/                   # Vendored Engine Core (from Wan2GP perf/vsa-veda-2x)
│       ├── defaults/             # Model presets (minimax_h3, wan2.2, ltx2, etc.)
│       ├── mmgp/                 # Memory Management for GPU Poor (Profiles 1, 2, 4)
│       ├── models/               # Model definitions (minimax_h3, wan, ltx2, krea2, qwen21)
│       └── shared/               # Kernels, attention dispatch, prompt enhancers, solvers
│
├── ckpts/                        # Model weights store (place .safetensors here)
├── outputs/videos/               # Destination for generated MP4s and PNGs
└── docs/                         # Architecture specifications & rebuild instructions
```

---

## 3. Key Architecture & API Contracts

The Zethus Studio communicates with the backend exclusively via REST and WebSockets:

### A. REST Endpoints
1. `GET /api/v1/system/health`:
   - Returns hardware telemetry (GPU name, VRAM used/total, compute mode, current active job).
2. `GET /api/v1/models`:
   - Scans `ckpts/` and returns available models categorized as `checkpoint` (runnable) or `raw` (adapters/encoders).
3. `POST /api/v1/generate`:
   - Accepts generation payload (model ID, prompt, negative prompt, steps, resolution, seed, denoise, CFG, attention mode).
   - Spawns async generation job and returns `{ "job_id": "zethus_job_...", "status": "queued" }`.
4. `POST /api/v1/cancel`:
   - Sets the interrupt flag on the active worker to abort diffusion immediately without killing the process.
5. `GET /outputs/videos/{filename}`:
   - Serves generated media with **HTTP 206 Partial Content** (Range requests) support for video timeline scrubbing.

### B. WebSocket Telemetry (`/ws/telemetry` or `/ws/job/{job_id}`)
The worker pushes streaming packets to the frontend:
- `{ "type": "step", "step": 3, "total_steps": 8, "step_time_s": 2.85 }`
- `{ "type": "preview", "latent_b64": "..." }` (10 FPS real-time latent frame preview)
- `{ "type": "telemetry", "vram_allocated_mb": 18200, "vram_shared_mb": 0.0, "tflops": 104.2 }`
- `{ "type": "done", "output_path": "/outputs/videos/20261027_...mp4" }`

---

## 4. Hardware Optimization Rules (AMD RDNA3 / RX 7900 XTX)

If you are developing or compiling on AMD Radeon hardware (Navi 31 / gfx1100):
1. **Zero WDDM Spill Law:**
   - Dedicated VRAM must stay $\le 20.8\text{ GB}$.
   - Windows Shared GPU Memory must strictly read **0.0 MB**. Spilling to host RAM collapses throughput by $17\times$.
2. **Profile Guidelines:**
   - Video models (Wan 2.2, MiniMax FastH3, LTX-Video): use **Memory Profile 4** (`LowRAM_LowVRAM`, sequential block streaming).
   - Image models (Qwen Image 2.1, Krea 2 Turbo): use **Memory Profile 1** (resident in VRAM, 0 PCIe swapping).
3. **MiniMax FastH3 Omni Single-Window Mode:**
   - FastH3 Omni generates full 10-second clips (243 frames @ 1344x768) in **1 single window pass of 8 steps total**. Do not slice into sliding windows.
   - Uses VSA (Video Sparse Attention) or Veda sparse attention kernels in `backend/app/kernels/src/`.

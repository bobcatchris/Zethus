# Product Requirements Document (PRD): Project "Zethus"
**Next-Generation Studio UI & Headless Engine for Video & Audio Diffusion**  
**Document Version:** 1.1.0  
**Target Hardware:** AMD Radeon RX 7900 XTX (Navi 31 / gfx1100, 24 GB GDDR6, ROCm 7.13 / HIP 7.2.0, Windows 11 WDDM 3.x)  
**Reference Engine:** `G:\1ai\Zethus`  
**Authors:** Parent Agent & Argon (Silicon & GPU Kernel Architecture Specialist)  

---

## 1. Executive Summary & Vision

### 1.1 Vision
**Project Zethus** is the ground-up re-architecture and rebranding of Zethus into a professional, desktop-grade generative video and audio workstation. Zethus eliminates the legacy monolithic Gradio web interface and replaces it with a decoupled, high-performance architecture:
1. **Zethus Core:** A headless, high-efficiency C++/HIP/Python inference daemon that retains and elevates every battle-tested RDNA3 hardware optimization (sustaining 103–106 TFLOP/s in dense BF16, native INT8 WMMA, K-major transposed dequantization, and strict WDDM zero-spill memory guarding).
2. **Zethus Studio:** A modern, ultra-responsive web/desktop studio interface built on **React 19, Vite, Tailwind CSS, and shadcn/ui**, featuring real-time latent preview streaming, frame-by-frame timeline scrubbing, audio-video waveform visualization, hardware telemetry HUD gauges, and one-click generation presets.

### 1.2 Core Philosophy
* **Zero UI Bottlenecks:** The user interface must never lock, freeze, or drop below 60 fps during active diffusion runs.
* **Separation of Concerns:** The inference backend has zero awareness of web rendering or DOM structures; communication is strictly through standardized REST and WebSocket APIs.
* **Silicon Efficiency:** Every generation step must maximize the physical compute ceiling of the RX 7900 XTX while strictly respecting the 20.8 GB WDDM memory boundary.
* **Total Workspace Control:** Every preview panel, parameter deck, and control/reference image container must be independently hideable, collapsible, and muteable, with a dedicated Cinema Zen Mode for pure canvas immersion.

---

## 2. Problem Statement & User Pain Points

| Legacy Architecture (Zethus) | User Impact | Zethus Solution |
| :--- | :--- | :--- |
| **Monolithic Gradio Script (`wgp.py`)** | A single 15,000-line script couples engine logic with Gradio blocks, causing slow page reloads, layout thrashing, and unmaintainable code. | Clean headless FastAPI daemon decoupled from a modern React 19 / Vite single-page studio application. |
| **Synchronous UI Freezes** | Gradio event queues block user interaction while generating; sliders and canvas elements stutter. | Independent worker subprocess with asynchronous bi-directional WebSockets maintaining a constant 60 fps UI. |
| **Lack of Real-Time Feedback** | Users stare at a static progress bar for 60–120 seconds with no intermediate visual confirmation. | Real-time latent streaming (10 fps WebP/JPEG frames) pushed over WebSockets directly to the Studio Canvas. |
| **Control Image Screen Clutter** | Control and reference images permanently occupy 500+ vertical pixels with no option to hide or collapse them, pushing prompts and buttons offscreen. | Universal **`CollapsibleSection`** architecture: every control image, preview, and menu can be folded to a 36px header bar with a miniature thumbnail pip. |
| **WDDM Performance Cliffs** | Uncontrolled VRAM allocations spill into Windows Shared GPU Memory, dropping generation speeds by $17\times$ (from 6.98 s/it to >120 s/it). | Hardware-enforced Profile 4 with `hold_blocks` keeping VRAM $\le 20.8\text{ GB}$ and Shared GPU Memory strictly at **0.0 MB**. |
| **Cluttered Dropdown Hierarchy** | Confusing multi-tier model selection where users cannot distinguish distilled vs dev vs fine-tune checkpoints. | Curated Preset Deck with one-click cards (Instant Preview, Cinematic Master, Lip-Sync) and clear model cards. |

---

## 3. User Personas & Workflows

### 3.1 Personas
1. **The Local AI Filmmaker:** Demands cinematic visual fidelity, exact frame rate/length control, synchronized lip-sync audio, and frame-by-frame scrubbing to evaluate motion coherence.
2. **The Real-Time Iterative Creator:** Prioritizes turnaround speed; needs 8-step distilled generation (~25s), instant latent preview confirmation, and rapid prompt tweaking.
3. **The Hardware Power User:** Monitored on an RX 7900 XTX 24 GB card; needs explicit visibility into VRAM margins, sustained TFLOP/s, CU occupancy, and zero shared-memory spilling.

### 3.2 Primary Workflow
```mermaid
flowchart LR
    A["Select Preset or Model"] --> B["Craft Prompt & Conditioning"]
    B --> C["Click Generate (<50ms Dispatch)"]
    C --> D["Watch Live Latent Stream (10 fps)"]
    D --> E["Review Finished Video on Timeline"]
    E --> F["Scrub Frames & Export (MP4/ProRes)"]
```

---

## 4. Functional Requirements

### 4.1 Studio Canvas (Interactive Viewport)
* **Colorist Neutral Matte Frame:**
  * Viewport container sits inside an anti-glare matte frame (`#121316` in Light Mode, `#050507` in Dark Mode) ensuring that video luminance, saturation, and skin tones are judged with bit-exact accuracy regardless of ambient lighting.
* **Live Latent Preview Stream:**
  * Displays intermediate denoise progress in real time (minimum 10 fps).
  * Compressed via lightweight host WebP/JPEG directly from intermediate latents ($256\times 256$ resolution, decode latency $<8\text{ ms}$).
* **Integrated Timeline Scrubber:**
  * Frame-by-frame bidirectional scrubbing with exact frame-index counter (e.g. `Frame 142 / 241`).
  * Playback controls: Play/Pause (Spacebar), 0.5x / 1x / 2x speed, loop toggle.
  * Audio Waveform Overlay: Interactive audio visualizer displayed below the video scrubber for models generating synchronized speech/audio (MiniMax H3 FL2VA).
* **Comparison Mode (A/B Split Screen):**
  * Draggable vertical slider to compare generated output against reference image or previous seed.
* **One-Click Export:**
  * Direct downloads for MP4 (H.264 / H.265), WebM, and uncompressed frame sequences (PNG zip).

### 4.2 Prompt Lab & Conditioning Studio
* **Multi-Modal Input Drawers:**
  * Primary Prompt & Negative Prompt with syntax token-weighting support (`(word:1.2)`).
  * Drag-and-drop reference image and control image wells with automatic aspect-ratio clamping.
  * Audio Reference Input (for voice cloning and speech conditioning).
* **LoRA Management Deck:**
  * Visual cards showing installed LoRAs with interactive weight sliders (-2.0 to +2.0).
  * One-click bypass / mute per LoRA.
* **Resolution & Motion Controls:**
  * Aspect ratio presets: `16:9` (1280x720), `9:16` (720x1280), `1:1` (1024x1024), `2.39:1` (Cinemascope).
  * Video length slider: 49 frames (~2s), 121 frames (~5s), 241 frames (~10s).
  * Seed lock toggle with "Roll Dice" button.

### 4.3 Universal Hide/Collapse Architecture & Cinema Zen Mode
To completely eradicate Zethus's primary usability flaw (permanent control image vertical screen clutter):
* **Every Preview and Image Menu is Hideable/Collapsible:**
  * Every control image panel (Pose, Depth, Canny, Reference Face), inpainting mask, preview player, and parameter deck wraps in a standardized **`CollapsibleSection`**.
  * **Compact 36px Header Strip:** When folded, the entire box collapses down to a single 36px bar.
  * **Thumbnail Pip on Collapse:** When a reference/control image is loaded and folded, a miniature **$24\times 24\text{px}$ thumbnail pip** appears in the header so the user knows content is actively loaded without expanding the card.
  * **Instant Mute Toggle (`Eye` / `EyeOff`):** Allows muting a control image from generation conditioning without deleting the file from disk.
* **Cinema Zen Mode (Hotkey: `Tab` or `Z`):**
  * One keystroke instantly slides all left and right control sidebars offscreen.
  * Studio Canvas expands to fill **100% of the viewport width and height**.
  * The timeline scrubber and audio waveform dock seamlessly to the bottom bezel.
  * Pressing `Tab` or moving the cursor to the edges smoothly restores all sidebars.
* **Persistent Panel Layout States:**
  * Folded and unfolded states of all menus and image wells are persisted in `localStorage` via Zustand, ensuring the workspace opens exactly as the user left it.

### 4.4 Hardware Telemetry HUD (Heads-Up Display)
The Studio UI provides a dedicated, non-intrusive telemetry dock:
* **VRAM Thermometer:**
  * **Dedicated VRAM Bar:** Visual display with strict color coding:
    * 🟢 Green: $0.0\text{ GB} - 20.8\text{ GB}$ (Safe Operating Zone).
    * 🟡 Yellow: $20.8\text{ GB} - 21.8\text{ GB}$ (Tight Margin).
    * 🔴 Red: $>21.8\text{ GB}$ (Danger Zone approaching 22.8 GB WDDM cliff).
  * **Shared GPU Memory Badge:** A prominent badge displaying strictly **`0.0 MB`**. If shared memory exceeds 0.0 MB, the badge flashes red with an automated alert.
* **Compute Throughput Meter:** Live display of sustained TFLOP/s (Navi 31 theoretical ceiling: 124.2 TFLOP/s, expected: 103–106 TFLOP/s).
* **Iteration Sparkline:** Mini real-time chart tracking step times ($s/\text{it}$) across the diffusion trajectory.

### 4.5 The Preset Deck (One-Click Launchers)
Pre-configured, hardware-optimized cards selectable with a single click:
1. ⚡ **Instant Preview (Krea 2 Noct Turbo):**
   * 8 steps | 1024x1024 | FlashAttention | Profile 4 | ~24s generation.
2. 🎬 **Cinematic Master (Wan 2.2 PalinGenesis 14B):**
   * 20 steps + TeaCache (13 forward passes) | 1280x720 @ 24 fps | ~55s generation.
3. 🎙️ **Synchronized Lip-Sync (FastH3 FL2VA NVFP4/INT8):**
   * 8 steps | 480p joint video & speech audio | First-Block Cache | ~68s total video.
4. 🚀 **LTX-2.5 Distilled (Lightricks 22B):**
   * 8 steps | 1280x720 | `int8_convrot` + Gemma 4 12B | ~45s generation.
5. 🔓 **LTX-2.3 Uncensored (ChrisColeTech 22B):**
   * 8 steps | GGUF Q6_K with Dense Cache | FlashAttention | ~42s generation.

---

## 5. Non-Functional & Hardware-Enforced Requirements

### 5.1 Silicon Performance & Memory Boundaries
* **Dedicated VRAM Operating Cap:** Dedicated memory allocation must not exceed **20.8 GB** ($21,280\text{ MB}$).
* **Zero Shared Memory Spill:** Shared GPU memory must remain strictly **0.0 MB**. Any spill into host RAM represents an immediate test failure.
* **Sustained Compute:** Dense BF16 matrix operations must sustain $\ge 103\text{ TFLOP/s}$ ($\ge 83\%$ of Navi 31 peak).
* **Desktop Safety Margin:** At least **2,048 MB** of unallocated VRAM must remain free after Step 1 block holding to prevent Windows Desktop Window Manager (DWM) stuttering.

### 5.2 Latency & Responsiveness Budgets
* **UI Refresh Budget:** All UI controls (sliders, scrubbers, modals) must render within **16.6 ms** ($60\text{ fps}$).
* **Sub-Second Job Cancellation:** Clicking "Cancel" must trigger a hardware interrupt via an asynchronous HIP event flag in **$<250\text{ ms}$**, releasing scratchpad memory immediately without restarting the backend process.
* **Dispatch Latency:** Time from UI "Generate" click to Step 0 tensor allocation must be **$<50\text{ ms}$** when model weights are resident in VRAM.

### 5.3 Concurrency & Process Guarding (AGENTS.md Rule 1)
* **Single-Process Hardware Lock:** A file-based / named-pipe mutex (`ZethusHardwareLock`) must strictly prevent concurrent generation or benchmark runs.
* **Orphan Watchdog:** On startup or new job dispatch, the server checks the OS process table and terminates any dangling or orphaned Python worker processes.

---

## 6. API & WebSocket Protocol Contract

### 6.1 REST Endpoints
* `GET /api/v1/system/health`
  * Response: GPU model (`AMD Radeon RX 7900 XTX`), ROCm/HIP version, dedicated VRAM free/used, shared VRAM used, hardware lock status.
* `GET /api/v1/models`
  * Response: List of discovered checkpoints in `ckpts/` with quant types (`int8_convrot`, `NVFP4-HQ`, `Q6_K`, `bf16`).
* `GET /api/v1/presets`
  * Response: List of available one-click preset configurations.
* `POST /api/v1/generate`
  * Payload: `{ "model_id": "...", "prompt": "...", "negative_prompt": "...", "steps": 8, "resolution": "1280x720", "seed": 42, "cfg": 0, "teacache": true }`
  * Response: `{ "job_id": "zethus_job_09182", "status": "queued" }`
* `POST /api/v1/cancel`
  * Payload: `{ "job_id": "zethus_job_09182" }`
  * Response: `{ "status": "cancelled", "latency_ms": 112 }`

### 6.2 WebSocket Streams (`/ws/live`)

#### Telemetry Progress Packet (JSON)
```json
{
  "event": "step_progress",
  "job_id": "zethus_job_09182",
  "step": 5,
  "total_steps": 8,
  "step_time_s": 3.12,
  "eta_seconds": 9.36,
  "teacache_skipped": false,
  "vram_dedicated_mb": 16420,
  "vram_shared_mb": 0.0,
  "tflops_sustained": 105.2
}
```

#### Live Latent Preview Frame Packet (Binary)
* **Header (8 bytes):**
  * `[0..3]`: `job_id` hash (uint32)
  * `[4..5]`: `step` index (uint16)
  * `[6..7]`: `frame_idx` within video sequence (uint16)
* **Payload:** Binary WebP image bytes ($256\times 256$, quality 75).

---

## 7. Release Milestones & Acceptance Criteria

### Milestone 1: Headless Engine Core (Alpha)
* [ ] Complete extraction of kernels (`zethus_veda.pyd`, `hip_flash.py`, `nvfp4_kmajor.py`) from `G:\1ai\Zethus`.
* [ ] FastAPI backend operational with worker subprocess isolation.
* [ ] Verification of 103+ TFLOP/s rocBLAS GEMM and 0.0 MB shared VRAM.

### Milestone 2: Studio Frontend MVP (Beta)
* [ ] React 19 + Vite + Tailwind CSS studio scaffolded with dual Light/Dark mode.
* [ ] Universal `CollapsibleSection` implemented on all control images and preview panels.
* [ ] Live WebSocket telemetry HUD operational (VRAM gauge, TFLOP/s, sparkline).
* [ ] Binary latent preview stream rendering in Studio Canvas at $\ge 10\text{ fps}$.
* [ ] Cinema Zen Mode (`Tab` hotkey) functional.
* [ ] Sub-250ms cancellation verified.

### Milestone 3: Production Release (Zethus 1.0)
* [ ] TeaCache integrated with 30–35% generation time savings.
* [ ] Timeline frame scrubber and audio waveform visualizer complete.
* [ ] All 5 top-tier model presets verified bit-identical against Zethus reference runs.
* [ ] Packaging into standalone desktop launcher (`run-zethus.bat`).

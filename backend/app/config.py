# Zethus backend configuration constants.
#
# Torch-free on purpose: imported by both the FastAPI gateway (which must never
# link the ROCm runtime) and the engine worker subprocess.
import os
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parent.parent      # backend/
APP_ROOT = Path(__file__).resolve().parent                 # backend/app/
WORKSPACE_ROOT = BACKEND_ROOT.parent                       # S:\Zethus
LOGS_DIR = BACKEND_ROOT / "logs"
OUTPUTS_ROOT = WORKSPACE_ROOT / "outputs"                  # served at /outputs by app.main
OUTPUTS_DIR = OUTPUTS_ROOT / "videos"                      # generation artifacts land here
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

# Reference engine root for environment and runtime utilities
REFERENCE_ENGINE_ROOT = Path(os.environ.get("ZETHUS_REFERENCE_ENGINE_ROOT", r"G:\1ai\Wan2GP"))
# Every identifier that exists only to talk to the reference engine lives in this block.
# Fallback model configs it ships for checkpoints without an embedded config (pruned or re-quantized
# safetensors): ltx2_25_22b_config.json (LTX-2.5) and ltx2_22b_config.json (LTX-2.3 and the dev family).
REFERENCE_ENGINE_LTX_CONFIGS = REFERENCE_ENGINE_ROOT / "models" / "ltx2" / "configs"
# Kernel backends for the quantized linears of its checkpoints (int8 ConvRot / int8 transformers and text
# encoders, fp8 mixed dev models): "auto" picks the fastest the GPU runs (on the RDNA3 card the WMMA int8
# GEMM), "disabled" / "pytorch" force the portable fallback, which is several times slower and returns fp32.
REFERENCE_ENGINE_INT8_KERNELS = os.environ.get("ZETHUS_INT8_KERNELS", "auto")
REFERENCE_ENGINE_FP8_KERNELS = os.environ.get("ZETHUS_FP8_KERNELS", "auto")

# Checkpoints directory: the workspace S:\Zethus\ckpts wins only when it actually
# holds weights; otherwise the reference engine's populated store is used.
_ENGINE_CKPTS = REFERENCE_ENGINE_ROOT / "ckpts"


def _has_weights(path: Path) -> bool:
    return path.is_dir() and any(path.rglob("*.safetensors"))


_DEFAULT_CKPTS = (WORKSPACE_ROOT / "ckpts") if _has_weights(WORKSPACE_ROOT / "ckpts") else _ENGINE_CKPTS
CKPTS_DIR = Path(os.environ.get("ZETHUS_CKPTS_DIR", str(_DEFAULT_CKPTS)))

# --- VRAM policy (PRD 5.1 / ARCH 3.1) -------------------------------------------------------------
# Dedicated-VRAM operating cap on the 24 GB RX 7900 XTX. The WDDM paging cliff is
# ~22.8 GB; beyond it Windows pages allocations into host RAM over PCIe (the 17x
# performance collapse). 21280 MB = 20.8 GB leaves ~2.0 GB for DWM + the VAE.
VRAM_DEDICATED_CAP_MB = int(os.environ.get("ZETHUS_VRAM_CAP_MB", "21280"))
# Free VRAM the held blocks must leave of what the driver reports free after the
# sizing pass (desktop safety margin, PRD 5.1 requires >= 2048 MB).
VRAM_HOLD_MARGIN_MB = int(os.environ.get("ZETHUS_HOLD_MARGIN_MB", "2048"))
# Shared GPU memory (host-RAM paging) must be strictly 0.0 MB at all times.
VRAM_SHARED_LIMIT_MB = 0.0
# What counts toward that 0.0 is the *spill* (owner decision, MAILBOX msg-007, Z-026):
#     spill = process shared GPU memory - pinned host memory the process holds - VRAM_SHARED_FLOOR_MB
# Windows books system memory the GPU can touch against the process that mapped it, and Profile 4 does
# that on purpose: its staged transfers go through pinned host slots (the framework's pinned allocator
# rounds each block up to a power of two and keeps it cached, 0.6 to 1.2 GB across the families). That is
# host RAM the engine asked for, not a GPU allocation pushed out of VRAM, so it is subtracted. A real
# spill is a GPU allocation placed in shared memory; nothing pinned accounts for it, so it counts in full
# (pinned reserved RAM read 16.8 GB against 165 MB dedicated, a paged-out working set is gigabytes).
# The floor covers the runtime itself and the copy in flight: what stayed unaccounted measured 83 to
# 124 MB on Eros, LTX 2.5 and FL2VA (2026-10-26, Z-020). Reported as `vram_shared_mb`, it is 0.0 unless
# something beyond that is parked in shared memory; the raw process and adapter figures and the pinned
# figures travel beside it (vram_shared_process_mb, vram_shared_system_mb, vram_pinned_*).
VRAM_SHARED_FLOOR_MB = 256.0
# Fallback when the pinned figure cannot be read, and the diagnostic override: ZETHUS_SHARED_ALLOWANCE_MB=<n>
# judges the raw process figure minus n instead of the accounting above (0 judges the literal reading, so
# no job will pass).
VRAM_SHARED_RUNTIME_ALLOWANCE_MB = float(os.environ.get("ZETHUS_SHARED_ALLOWANCE_MB", "1024"))
VRAM_SHARED_ALLOWANCE_OVERRIDDEN = "ZETHUS_SHARED_ALLOWANCE_MB" in os.environ

# Memory profile of the engine (owner rule, MAILBOX msg-004): every family, generation and test runs on
# the memory manager's Profile 4 (LowRAM_LowVRAM), never another profile and never a re-tuned layout.
# Not an environment setting on purpose. The only permitted override is pinnedMemory=False, see
# engine_bridge._profile_pipe; tools/ops/ci_check.py fails the build if anything else tunes the profile.
MEMORY_PROFILE = 4

# --- Fast upscaler (POST /api/v1/upscale, mode "fast4x") -------------------------------------------
# The network is fixed at 4x (engine/mosr.SCALE); a request may ask for less. Kept here so the gateway,
# which never imports torch, can refuse a bad request before a job exists.
FAST_UPSCALE_MAX_SCALE = 4.0
PICTURE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp")      # files fast4x treats as a still rather than a clip

# --- Inpaint (POST /api/v1/generate carrying mask_png + base_image_url; backend/app/inpaint.py) -----------
# A masked repaint is sized to the picture it repaints: the picture's own proportions, on the pipeline's size
# grid, never above this many pixels (the 1.5K tier of the Composer; the picture goes into the model as a
# second set of tokens, so the working size stays at the tier a plain still of that cost is rendered at).
INPAINT_MAX_PIXELS = 1536 * 1536
INPAINT_MIN_SIDE = 256
# The result goes back at the picture's own size, so the pixels outside the mask are the picture's own pixels.
# A picture beyond these limits is refused (its pixel count) or brought down to the longest edge (the same
# 8192 the fast upscaler stops at), rather than decoded without bound.
INPAINT_MAX_BASE_PIXELS = 100_000_000
INPAINT_MAX_OUTPUT_EDGE = 8192

# --- IPC / process guarding (PRD 5.2 / 5.3) -------------------------------------------------------
HARDWARE_LOCK_NAME = os.environ.get("ZETHUS_HWLOCK_NAME", "ZethusHardwareLock")
CANCEL_FLAG_SUFFIX = ".cancel"          # cancel flag file appended to a job's event dir
CANCEL_LATENCY_BUDGET_MS = 250         # POST /cancel -> scratchpad release
DISPATCH_LATENCY_BUDGET_MS = 50        # generate click -> Step 0 allocation (weights resident)
JOB_ID_PREFIX = "zethus_job_"

# --- Network ---------------------------------------------------------------------------------------
# 31100 = "Navi 31" mnemonic: deliberately outside every common dev port (3000/5173/8000/8080/...)
# and below the Windows ephemeral range (49152+), so nothing else grabs or squats on it.
# Override with ZETHUS_PORT; the launcher and test scripts read this same default.
API_HOST = os.environ.get("ZETHUS_HOST", "127.0.0.1")
API_PORT = int(os.environ.get("ZETHUS_PORT", "31100"))
WS_PATH = "/ws/live"
# Studio dev server lives on engine port + 1 (31101) — see frontend/vite.config.ts.
CORS_ORIGINS = [o for o in os.environ.get("ZETHUS_CORS_ORIGINS", "http://localhost:31101,http://127.0.0.1:31101").split(",") if o]
# Optional: the gateway also serves the built studio (frontend/dist) on its own port, same origin as the API.
# Only the desktop window (src-tauri/) needs it; the browser workflow goes through the dev server and its
# proxy, so this stays off unless ZETHUS_SERVE_STUDIO=1 and that workflow is untouched.
SERVE_STUDIO = os.environ.get("ZETHUS_SERVE_STUDIO", "") == "1"
STUDIO_DIST = WORKSPACE_ROOT / "frontend" / "dist"

# --- Telemetry --------------------------------------------------------------------------------------
LATENT_PREVIEW_FPS = 10                 # binary WebP frames per second over /ws/live
LATENT_PREVIEW_SIZE = 256
LATENT_PREVIEW_QUALITY = 75

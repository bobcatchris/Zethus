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
OUTPUTS_DIR = WORKSPACE_ROOT / "outputs" / "videos"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

# Default to project's local ckpts directory (S:\Zethus\ckpts), fallback to G:\1ai\Wan2GP\ckpts
_DEFAULT_CKPTS = WORKSPACE_ROOT / "ckpts"
if not _DEFAULT_CKPTS.is_dir() and Path(r"G:\1ai\Wan2GP\ckpts").is_dir():
    _DEFAULT_CKPTS = Path(r"G:\1ai\Wan2GP\ckpts")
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

# --- Telemetry --------------------------------------------------------------------------------------
LATENT_PREVIEW_FPS = 10                 # binary WebP frames per second over /ws/live
LATENT_PREVIEW_SIZE = 256
LATENT_PREVIEW_QUALITY = 75

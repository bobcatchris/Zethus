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

# Reference engine root for environment and runtime utilities. The engine is vendored in this repo
# (backend/engine/, commit 57ff106); a different tree may be supplied with ZETHUS_REFERENCE_ENGINE_ROOT,
# but no machine path is hardcoded here (brand purity scan, CI stage 3).
_VENDORED_ENGINE_ROOT = BACKEND_ROOT / "engine"
_DEFAULT_ENGINE_ROOT = str(_VENDORED_ENGINE_ROOT)
REFERENCE_ENGINE_ROOT = Path(os.environ.get("ZETHUS_REFERENCE_ENGINE_ROOT", _DEFAULT_ENGINE_ROOT))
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

# --- Memory profile (owner msg-010 opens the choice msg-004 had locked) ------------------------------
# Profile 4 stays the default and the safe one: it fits a 24 GB card beside the desktop. Profiles 2 and 1
# keep more of the model resident and stream less over PCIe, which is faster on a machine with host-RAM
# headroom and a fast bus - the owner asked for that choice in the Studio settings drawer.
# Only these three ids are accepted. The profile's own offload layout, weight budgets and layer streaming
# stay untouched; tools/ops/ci_check.py fails the build if anything tunes them.
MEMORY_PROFILES = (1, 2, 4)
MEMORY_PROFILE_DEFAULT = 4
MEMORY_PROFILE_IMAGE_DEFAULT = 1
MEMORY_PROFILE_VIDEO_DEFAULT = 4
MEMORY_PROFILE_LABELS = {
    1: "Profile 1 - everything resident (High RAM, High VRAM)",
    2: "Profile 2 - fast staging (High RAM, Low VRAM)",
    4: "Profile 4 - safe streaming (Low RAM, Low VRAM)",
}
MEMORY_PROFILE = MEMORY_PROFILE_DEFAULT
_USER_MEMORY_PROFILE: int | None = None


def set_memory_profile(profile: int | None) -> int:
    """Make ``profile`` the active memory profile (one of :data:`MEMORY_PROFILES`), or 0/None for auto."""
    global MEMORY_PROFILE, _USER_MEMORY_PROFILE
    if profile is None or int(profile) in (0, -1):
        _USER_MEMORY_PROFILE = None
        return MEMORY_PROFILE
    profile = int(profile)
    if profile not in MEMORY_PROFILES:
        raise ValueError(f"memory profile must be one of {MEMORY_PROFILES}, not {profile}")
    _USER_MEMORY_PROFILE = profile
    MEMORY_PROFILE = profile
    return MEMORY_PROFILE


def set_profile_for_kind(kind: str) -> int:
    """Set MEMORY_PROFILE for the active family kind ('image' -> 1, 'video' -> 4), respecting user override."""
    global MEMORY_PROFILE
    if _USER_MEMORY_PROFILE is not None:
        MEMORY_PROFILE = _USER_MEMORY_PROFILE
    elif kind == "image":
        MEMORY_PROFILE = MEMORY_PROFILE_IMAGE_DEFAULT
    else:
        MEMORY_PROFILE = MEMORY_PROFILE_VIDEO_DEFAULT
    return MEMORY_PROFILE


# --- Attention backend (owner msg-010) --------------------------------------------------------------
# "auto" is each family's own best: the two MiniMax H3 checkpoints have a Veda sparse-attention path
# (trained predictor + sparse tile kernel, the one their reference defaults ship), everything else runs
# the RDNA3 WMMA flash kernel. An explicit mode overrides that for every family.
ATTENTION_MODES = ("auto", "veda", "vsa", "flash", "sage", "sdpa")
ATTENTION_DEFAULT = "auto"
ATTENTION_LABELS = {
    "auto": "Auto - each family's own best (Veda on MiniMax H3, VSA on FastH3 Omni, flash elsewhere)",
    "veda": "Veda - learned sparse attention (MiniMax H3 FL2VA's own path)",
    "vsa": "VSA - Video Sparse Attention (FastH3 Omni's own path; no predictor bundle)",
    "flash": "Flash - dense fused attention (the WMMA kernel on this card)",
    "sage": "Sage - quantized attention (needs its own runtime)",
    "sdpa": "SDPA - PyTorch's portable fallback",
}
ATTENTION_FAMILY_AUTO = {"h3_eros": "veda", "h3_fl2va": "veda", "h3_fasth3_omni": "vsa"}
# The modes each family's manifest DECLARES (``attention_modes`` in native/manifests/<family>.json).
# The core's H3 validator refuses an explicit mode outside the family's own list, by name
# (``ipc_engine.cpp:558-566``), so the hybrid path must never hand it one. Z-290: the Studio offers
# every ATTENTION_MODES chip, FastH3 Omni declares only ``vsa``, so picking Flash or SDPA there
# asked the core for a mode the family does not have and every such job was refused. Mirrored here
# because the gateway must not read the native tree at request time; ``probe_hybrid_prestage.py``
# pins the mirror against the manifests so the two cannot drift apart.
ATTENTION_FAMILY_MODES = {
    "h3_fasth3_omni": ("vsa",),
    "h3_fl2va": ("sdpa", "flash", "veda"),
}
_ATTENTION = ATTENTION_DEFAULT
# What the platform can run, filled in by the worker once it has probed the card (the gateway never
# imports torch, so it reads this from the worker's state instead of probing anything itself).
_PLATFORM_ATTENTION = "flash"


def attention_mode() -> str:
    """The mode the studio chose: "auto" or one of :data:`ATTENTION_MODES`."""
    return _ATTENTION


def set_attention_mode(mode: str) -> str:
    """Set the attention backend for every family; "auto" restores the per-family defaults."""
    global _ATTENTION
    mode = (mode or ATTENTION_DEFAULT).strip().lower()
    if mode in ("", "auto"):
        mode = "auto"
    if mode not in ATTENTION_MODES:
        raise ValueError(f"attention must be one of {ATTENTION_MODES}, not {mode}")
    _ATTENTION = mode
    return _ATTENTION


def set_platform_attention(mode: str) -> str:
    """What this card can actually run ("flash" on the RDNA3 card, "sdpa" wherever nothing fused exists)."""
    global _PLATFORM_ATTENTION
    if mode in ATTENTION_MODES and mode != "auto":
        _PLATFORM_ATTENTION = mode
    return _PLATFORM_ATTENTION


def attention_for(family: str, frames: int | None = None) -> str:
    """The attention backend a family runs: the explicit choice, else its own default, else the platform's.

    Z-189 (D3, Video Optimization Plan v3 §9.1): under ``auto``, a sparse resolution (veda/vsa)
    stands only at >= :data:`SPARSE_MIN_FRAMES` frames for a family whose sparse-vs-dense gate set
    has passed (:func:`sparse_gate_passed`); below that the platform's dense mode runs. Callers
    that do not know the job's frame count yet (``frames=None``) keep the pre-D3 answer - the
    worker's job-time resolution passes ``frames``; an explicit studio choice is never overruled.
    """
    if _ATTENTION != "auto":
        return _ATTENTION
    resolved = ATTENTION_FAMILY_AUTO.get(family, _PLATFORM_ATTENTION)
    if frames is not None and resolved in ("veda", "vsa"):
        if frames < SPARSE_MIN_FRAMES or not sparse_gate_passed(family):
            return _PLATFORM_ATTENTION
    return resolved


# --- D3 sparse attention gate (Video Optimization Plan v3 §9.1, Z-189) --------------------------------
# `auto` resolves to a sparse mode only at >= 100 frames (below that the sparse predictor keeps
# ~1.7 tiles per query tile - nothing to save), and only for a family whose automated gate set has
# passed: video latent cosine mean >= 0.99 (per-frame min >= 0.97), audio latent cosine >= 0.99,
# decoded SSIM >= 0.95, PSNR >= 30 dB against the same-sampler dense reference (plan §9.1; the
# owner may tighten, never loosen without a ruling). OpenCode's gate probe records a passing
# family here; an empty registry means every auto resolution lands dense.
SPARSE_MIN_FRAMES = 100
SPARSE_ATTENTION_GATES: dict = {}          # family -> {"passed": True, "receipts": [...], "passed_at": iso}


def sparse_gate_passed(family: str) -> bool:
    """Whether the family's sparse-vs-dense gate set (plan §9.1) has a recorded pass."""
    return bool(SPARSE_ATTENTION_GATES.get(family, {}).get("passed"))


# --- D6 two-stage idle lifecycle (Video Optimization Plan v3 §5.5, Z-189) -----------------------------
# Stage 1 (180 s idle): DEMOTE - the memory manager's unload_all() frees the VRAM weights while the
# host keeps them (the pipeline object stays resident; the next same-family job skips the reload).
# Stage 2 (600 s idle, the existing IDLE_UNLOAD_TIMEOUT_S): EVICT - full release, host RAM freed.
# A running job is never touched; the demote is one stage of the same idle period, so the 600 s
# clock runs from the last job, not from the demote.
IDLE_DEMOTE_TIMEOUT_S = int(os.environ.get("ZETHUS_IDLE_DEMOTE_TIMEOUT_S", "180"))
# Free host RAM below which the next load evicts the resident family immediately (plan §5.5 row 4;
# the load-time check itself sits in PipelineCache.ensure - engine_bridge, not this file).
HOST_RAM_MIN_FREE_GB = float(os.environ.get("ZETHUS_HOST_RAM_MIN_FREE_GB", "8"))


# --- Host RAM idle policy (owner msg-007 item 8, Z-034) ----------------------------------------------
# After this many seconds without a job the worker unloads the resident pipeline, so the 25-40 GB
# of host RAM the weights hold (and the VRAM their pinned staging locks) goes back to the OS; the
# next job reloads on demand. 0 disables the unload. ZETHUS_IDLE_UNLOAD_TIMEOUT_S overrides.
IDLE_UNLOAD_TIMEOUT_S = int(os.environ.get("ZETHUS_IDLE_UNLOAD_TIMEOUT_S", "600"))
# After this many idle seconds the worker process EXITS entirely (Z-095): the HIP runtime on Windows
# retains ~3.2 GB of committed segments even after a correct unload, and only process exit returns them
# to the OS. The gateway respawns a fresh worker on the next job (ensure_worker). 0 disables.
IDLE_WORKER_EXIT_S = int(os.environ.get("ZETHUS_IDLE_WORKER_EXIT_S", "3600"))


# --- VRAM policy (PRD 5.1 / ARCH 3.1) -------------------------------------------------------------
# Dedicated-VRAM operating cap. On the 24 GB RX 7900 XTX the WDDM paging cliff is ~22.8 GB; beyond it
# Windows pages allocations into host RAM over PCIe (the 17x performance collapse). 21280 MB = 20.8 GB
# leaves ~2.0 GB for DWM + the VAE. The worker replaces this with the card's own figure once it has
# probed the device (owner msg-010: min(installed - 2 GB, 85 %)), so Zethus runs on a 12, 16, 24 or 48 GB
# card without editing the file; ZETHUS_VRAM_CAP_MB still pins it when set by hand.
VRAM_CAP_FALLBACK_MB = 21280
VRAM_DEDICATED_CAP_MB = int(os.environ.get("ZETHUS_VRAM_CAP_MB", str(VRAM_CAP_FALLBACK_MB)))
VRAM_CAP_OVERRIDDEN = "ZETHUS_VRAM_CAP_MB" in os.environ


def vram_cap_for(total_mb: float) -> int:
    """The dedicated-VRAM cap for an installed size: 2 GB left to the desktop, never above 85 %."""
    total_mb = float(total_mb or 0.0)
    if total_mb <= 0.0:
        return VRAM_DEDICATED_CAP_MB
    return int(min(total_mb - 2048.0, total_mb * 0.85))


def set_vram_cap_from_total(total_mb: float) -> int:
    """Point the guard and the health figure at the card's own cap, unless the operator pinned one."""
    global VRAM_DEDICATED_CAP_MB, MEMORY_PROFILE_IMAGE_DEFAULT
    if not VRAM_CAP_OVERRIDDEN:
        VRAM_DEDICATED_CAP_MB = vram_cap_for(total_mb)
    if total_mb > 0 and total_mb < 20000:
        # Cards with < 20 GB VRAM default to Profile 4 for images as well to prevent OOM
        MEMORY_PROFILE_IMAGE_DEFAULT = 4
    return VRAM_DEDICATED_CAP_MB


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

# The native core is a second process on the card, and on a hybrid job it holds the memory (Z-298, Argon msg-124 section 5). The guard
# judges its shared GPU memory by the cell judge's own formula,
#     core excess = core process shared GPU memory - VRAM_CORE_PINNED_BOUND_MB - VRAM_SHARED_FLOOR_MB      (never negative)
# and cancels the job when the excess is above 0.0 on VRAM_CORE_SAMPLES_TO_CANCEL successive counter queries of the core's pid.
# The 80 MB is a contract bound and not a measurement (Z-268): the HIP staging ring (HipContext::kStagingSlots 4 x kStagingSlotBytes 16 MiB,
# 64 MiB of pinned host memory) and one piece in flight (at most one slot, 16 MiB). It has one home here; tools/ops/probe_core_guard.py holds
# it to the header and to the two copies the judges keep (native/tools/gateway_session/cell_check.py CORE_PINNED_BOUND_MB and
# tools/ops/soak.py CORE_PINNED_CONTRACT_MB). ZETHUS_SHARED_ALLOWANCE_MB is a diagnostic override of the worker's own accounting and does
# not reach this one. A core reading older than VRAM_CORE_READING_MAX_AGE_S is named `unmeasured` (the vram event's core_guard field): neither clean nor
# spilling, and it cancels nothing (a counter that cannot be read is not a spill, and it is not a pass either: the soak and the cell judge
# fail a hybrid job whose core was never measured).
VRAM_CORE_PINNED_BOUND_MB = 80.0
VRAM_CORE_SAMPLES_TO_CANCEL = 2
VRAM_CORE_READING_MAX_AGE_S = 10.0

# Memory profile of the engine (owner msg-010 keeps Profile 4 as the default and opens the choice):
# every family, generation and test runs on one of MEMORY_PROFILES, never another profile and never a
# re-tuned layout. See MEMORY_PROFILE above; tools/ops/ci_check.py enforces the allowed set.
# (MEMORY_PROFILE itself is defined with that block.)

# The native core's resident block bank (Z-188). The device memory, in MB, the gateway lets the core's transformer spend on
# keeping its first blocks' weights on the card between the passes of one job; engine_bridge hands it to the core's client, which
# sends it (SettingsCmd.resident_budget_mb) before every native generate, because the core applies a setting to the next job start only.
# Without the bank each pass streams every block across the link; with it the first blocks stay and the rest stream as before.
# It changes where the weights sit, not what is computed (the device runs held the stage latents byte-identical to the streaming
# ones). The budget is a ceiling, not a reservation: the core stops filling the bank where the card's free memory would drop under
# its own 8 GiB headroom (or a block fails to go in; a layer the bank cannot hold streams) and gives the bank up before the decode.
# The figure is the owner's (Z-280, ruled msg-109), from P0-7's headroom rule: the 18,828 MB planning ceiling (the 20,876 MB
# peak law less the 2,048 MB OS offset) less the measured non-bank peak of 2,531 MB less 1,024 MB of safety leaves 15,273 MB. It
# went in as the default once before its own A/B had been read and came out again (f9ec188); it returned through that A/B
# (session z280_cap_ab_20261102, receipt 20261102-020826_z280_bank_cap_ab_pass.json): the int8 LTX-2.5 distilled checkpoint at
# 832x512, 17 frames, 8 steps banked 38 of its 48 blocks (14,062.7 MB) at 15273 MB against 28 (10,362 MB) at the 10500 MB it
# replaced, with 4,545.5 MB of headroom at the tightest moment (the pin is 1,024 MB), judged shared spill 0.0 MB on all six jobs,
# a 17,324 MB peak under the 20,876 MB law and byte-identical latents. It buys 0.079 s a step and 0.055 s a job at that
# geometry; larger ones were not measured. The fill stopped at 38 blocks, short of the 41 the cap alone would hold (the core's
# own 8 GiB free-memory headroom, or a block that does not go in, ends it earlier), so the cap is a ceiling and never a
# promise. 0 sends nothing, and the core streams every block of every pass. Not a memory profile and not a per-job knob: the
# core's layout is Profile 4 either way. ZETHUS_NATIVE_RESIDENT_BUDGET_MB overrides.
NATIVE_RESIDENT_BUDGET_MB = min(max(0, int(os.environ.get("ZETHUS_NATIVE_RESIDENT_BUDGET_MB", "15273"))), 0xFFFFFFFF)   # a uint32 on the wire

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

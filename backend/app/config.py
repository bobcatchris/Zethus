# Zethus backend configuration constants.
#
# Torch-free on purpose: imported by both the FastAPI gateway (which must never
# link the ROCm runtime) and the engine worker subprocess.
import json
import os
import sys
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parent.parent      # backend/
APP_ROOT = Path(__file__).resolve().parent                 # backend/app/
WORKSPACE_ROOT = BACKEND_ROOT.parent                       # S:\Zethus
LOGS_DIR = BACKEND_ROOT / "logs"
OUTPUTS_ROOT = WORKSPACE_ROOT / "outputs"                  # served at /outputs by app.main
OUTPUTS_DIR = OUTPUTS_ROOT / "videos"                      # generation artifacts land here
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


def decode_tiled_enabled() -> bool:
    """Whether the core tiles a decode too large for one pass (Z-319). The core's own reading of ``ZETHUS_DECODE_TILED``: unset, empty or
    anything but ``0`` is on. Read at each call so the readout follows the environment the core was started with; torch-free."""
    return os.environ.get("ZETHUS_DECODE_TILED", "") != "0"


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

# --- Dynamic GPU Tier Profiles (Z-820 / CPP_FAST_OPTIMIZATION_PLAN.md) ---------------------
GPU_TIERS = ("8GB", "12GB", "16GB", "24GB")
GPU_TIER_DEFAULT = "24GB"

def gpu_tier_for_vram(total_mb: float | int | None) -> str:
    """Z-820: dynamic GPU tier mapping based on total dedicated VRAM."""
    if total_mb is None:
        return GPU_TIER_DEFAULT
    mb = float(total_mb)
    if mb >= 22000:
        return "24GB"
    elif mb >= 14000:
        return "16GB"
    elif mb >= 10000:
        return "12GB"
    else:
        return "8GB"

def memory_profile_for_tier(tier: str, kind: str = "video") -> int:
    """Z-820: map GPU tier to memory profile."""
    if tier == "24GB":
        return 4
    elif tier == "16GB":
        return 4 if kind == "video" else 2
    elif tier == "12GB":
        return 2
    else:
        return 1

MEMORY_PROFILE_LABELS = {
    1: "Profile 1 - everything resident (High RAM, High VRAM)",
    2: "Profile 2 - fast staging (High RAM, Low VRAM)",
    4: "Profile 4 - safe streaming (Low RAM, Low VRAM)",
}
MEMORY_PROFILE = MEMORY_PROFILE_DEFAULT
_USER_MEMORY_PROFILE: int | None = None
# Z-630: which layer decided the active profile - "user", "model" or "kind" - so every job's record names it.
# None until a job's set_profile_for_kind has run (or after the override is cleared).
MEMORY_PROFILE_LAYER: str | None = None


def memory_profile_override() -> int | None:
    """The profile a user chose (1, 2 or 4), or None while the split default decides (Z-401)."""
    return _USER_MEMORY_PROFILE


def memory_profile_automatic() -> dict:
    """What 'automatic' means per family kind: still images 1, video 4 (``set_profile_for_kind``)."""
    return {"image": MEMORY_PROFILE_IMAGE_DEFAULT, "video": MEMORY_PROFILE_VIDEO_DEFAULT}


def set_memory_profile(profile: int | None) -> int:
    """Make ``profile`` the active memory profile (one of :data:`MEMORY_PROFILES`), or 0/None/-1 for automatic.

    Z-401: clearing also puts the active figure back on the boot default, so a reader that looks before
    the next job starts (the settings event, GET /api/v1/settings) sees the split default and not the
    cleared override; the next job's ``set_profile_for_kind`` then picks its own kind's figure."""
    global MEMORY_PROFILE, MEMORY_PROFILE_LAYER, _USER_MEMORY_PROFILE
    if profile is None or int(profile) in (0, -1):
        _USER_MEMORY_PROFILE = None
        MEMORY_PROFILE = MEMORY_PROFILE_DEFAULT
        MEMORY_PROFILE_LAYER = None
        return MEMORY_PROFILE
    profile = int(profile)
    if profile not in MEMORY_PROFILES:
        raise ValueError(f"memory profile must be one of {MEMORY_PROFILES}, not {profile}")
    _USER_MEMORY_PROFILE = profile
    MEMORY_PROFILE = profile
    MEMORY_PROFILE_LAYER = "user"
    return MEMORY_PROFILE


# --- Per-model profile layer (Z-630, owner msg-427) -------------------------------------------------
# Precedence while the layer is on: user override > model-stated default > per-kind split.
# ONE switch. Off restores exactly the pre-Z-630 decision (user override, else the kind split) and the
# table below is never read. A settings change, not a code change: ZETHUS_PROFILE_MODEL_LAYER=0 turns it off.
PROFILE_MODEL_LAYER = os.environ.get("ZETHUS_PROFILE_MODEL_LAYER", "1").strip().lower() not in (
    "0", "off", "false", "no")
# ONE table: family -> (vendored defaults file under REFERENCE_ENGINE_ROOT/defaults, field), or None when
# the family states no profile here. The value is read from that file at job start, so the file is the
# reference's own statement and this table only points at it. Moving a model's stated value, or changing
# where stated values come from, is an edit in this table, never a code change.
MODEL_STATED_PROFILE_SOURCES = {
    # image: the Krea loaders open these files (engine_bridge._load_krea reads spec["defaults"])
    "krea_noct": ("krea2_noct_uncensored_v4", "override_profile"),
    "krea2_turbo": ("krea2_turbo", "override_profile"),
    "krea2_raw": ("krea2_raw", "override_profile"),
    # image, states 4 in the vendored file, but the Qwen loader opens no defaults file: None until it does
    "qwen21_noctq": None,
    "qwen21_turbo": None,
    "qwen21_base": None,      # qwen_image_21_7B.json states no profile
    # video: the kind default is already 4, so a stated 4 changes nothing for a video job
    "wan22": ("i2v_2_2", "override_profile"),
    "h3_eros": ("minimax_h3_fl2va_eros_nvfp4", "override_profile"),
    "h3_fl2va": None,         # minimax_h3_fl2va.json states no profile
    "h3_fasth3_omni": None,   # minimax_h3_ref2va_pruned.json states no profile
    "h3_fasth3_omni_w4a8": None,   # minimax_h3_ref2va_pruned.json states no profile
    "ph3_image": None,             # p-h3-image_w4a16: native image family, no override profile
    "minimax_h3_image": None,      # MiniMax-H3-Image W4A4: native image family, no override profile
    "minimax_h3_image_hybrid": None,  # MiniMax-H3-Image int8/W4A8 hybrid: native image family, no override profile
    "ltx25_uncensored": ("ltx2_25_22B_uncensored_q6_k", "override_profile"),
    "ltx23_uncensored": ("ltx2_22b_uncensored_q6_k", "override_profile"),
    "ltx25_distilled": ("ltx2_25_22B_distilled", "override_profile"),
    "ltx23_distilled": None,  # ltx2_22B_distilled_1_1.json states no profile
    "sulphur": ("ltx2_22b_sulphur_dev_fp8mixed", "override_profile"),
}


def model_stated_profile(family: str | None) -> int | None:
    """The profile the family's vendored reference defaults state (1, 2 or 4), or None.

    None when the layer is off, the family is absent from the table or states no profile, or the stated
    value is not a profile this engine runs (a bad or unreadable file fails closed to the kind split)."""
    if not PROFILE_MODEL_LAYER or not family:
        return None
    source = MODEL_STATED_PROFILE_SOURCES.get(family)
    if source is None:
        return None
    name, field = source
    try:
        stated = json.loads((REFERENCE_ENGINE_ROOT / "defaults" / f"{name}.json").read_text(encoding="utf-8"))
        value = stated.get(field)
    except (OSError, ValueError, AttributeError):
        return None
    if isinstance(value, int) and not isinstance(value, bool) and value in MEMORY_PROFILES:
        return value
    return None


def set_profile_for_kind(kind: str, family: str | None = None) -> int:
    """Set MEMORY_PROFILE and MEMORY_PROFILE_LAYER for the job about to run.

    Precedence: the user override (Studio Settings) first; then, while the model layer is on, the family's
    stated default; then the per-kind split ('image' -> 1, 'video' -> 4). With the layer off the decision is
    exactly the pre-Z-630 one (user override, else the kind split)."""
    global MEMORY_PROFILE, MEMORY_PROFILE_LAYER
    stated = model_stated_profile(family)
    if _USER_MEMORY_PROFILE is not None:
        MEMORY_PROFILE, MEMORY_PROFILE_LAYER = _USER_MEMORY_PROFILE, "user"
    elif stated is not None:
        MEMORY_PROFILE, MEMORY_PROFILE_LAYER = stated, "model"
    elif kind == "image":
        MEMORY_PROFILE, MEMORY_PROFILE_LAYER = MEMORY_PROFILE_IMAGE_DEFAULT, "kind"
    else:
        MEMORY_PROFILE, MEMORY_PROFILE_LAYER = MEMORY_PROFILE_VIDEO_DEFAULT, "kind"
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
# Ref2VA W4A8 has no predictor file, so its own automatic attention is dense flash. It must be NAMED here: a family with no entry resolves to the worker's platform word, which
# is "sdpa" on a card whose worker torch has no fused kernel (the 5070 Ti), and that word goes on the wire as it is (wire_attention_mode keeps a declared dense mode), so the
# core ran its SDPA path (a 243 frame job read 14.7 GB when the guard stopped it, against FL2VA W4A8's 12.9 GB at that length) instead of the flash kernel its own 'auto' picks for the family.
ATTENTION_FAMILY_AUTO = {"h3_eros": "veda", "h3_fl2va": "veda", "h3_fasth3_omni": "vsa", "h3_fl2va_w4a8": "veda", "h3_fasth3_omni_w4a8": "vsa", "h3_ref2va_w4a8": "flash", "ph3_image": "flash", "minimax_h3_image": "flash", "minimax_h3_image_hybrid": "flash"}
# The modes each family's manifest DECLARES (``attention_modes`` in native/manifests/<family>.json).
# The core's H3 validator refuses an explicit mode outside the family's own list, by name
# (``ipc_engine.cpp:558-566``), so the hybrid path must never hand it one. Z-290: the Studio offers
# every ATTENTION_MODES chip, FastH3 Omni declares only ``vsa``, so picking Flash or SDPA there
# asked the core for a mode the family does not have and every such job was refused. Mirrored here
# because the gateway must not read the native tree at request time; ``probe_hybrid_prestage.py``
# pins the mirror against the manifests so the two cannot drift apart.
ATTENTION_FAMILY_MODES = {
    "h3_fasth3_omni": ("vsa",),
    "h3_fasth3_omni_w4a8": ("vsa",),
    "h3_fl2va": ("sdpa", "flash", "veda"),
    "h3_eros": ("sdpa", "flash", "veda"),
    "h3_fl2va_w4a8": ("sdpa", "flash", "veda"),
    "h3_ref2va_w4a8": ("sdpa", "flash"),   # no predictor file: the two dense modes (the manifest declares the same two)
    "ph3_image": ("sdpa", "flash"),
    "minimax_h3_image": ("sdpa", "flash"),
    "minimax_h3_image_hybrid": ("sdpa", "flash"),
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


def attention_ran(family: str, frames: int | None = None) -> str:
    """What a job of this family runs for the studio's pick, which is not always the pick.

    :func:`attention_for` answers with the chip the user lit, and a receipt that repeated it said a backend had run
    that never did: Sage is read by no loader here (the engine's loaders set the dense mode, ``_load_h3`` the sparse
    wiring of its own family), Veda is the wiring of the MiniMax H3 families that ship its predictor and VSA the
    FastH3 Omni student's, which runs it whatever is picked. Every other pick of a sparse or quantized chip is a
    request nothing honours, and the job runs the platform's dense mode, as automatic would. The core's own report
    (``attention.ran``) still wins on the terminal event of a core job; this is the label before it exists.
    """
    if family in ("h3_fasth3_omni", "h3_fasth3_omni_w4a8"):
        return "vsa"
    resolved = attention_for(family, frames)
    if resolved == "veda" and family.startswith("h3_"):
        return "veda"
    if resolved in ("veda", "vsa", "sage"):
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
# Z-412 (a): OS dedicated VRAM threshold above which a live worker is recycled before dispatching
# a native or hybrid job, returning HIP committed segments to the OS.
NATIVE_PREJOB_WORKER_RECYCLE_MB = int(os.environ.get("ZETHUS_NATIVE_PREJOB_WORKER_RECYCLE_MB", "1024"))
# Z-412 (a): how long the gateway waits for the worker's live reading of that figure before a native or
# hybrid job. No answer in time is not "fine": it is recycled like a reading over the threshold. An idle
# worker that is clean reads below NATIVE_PREJOB_WORKER_RECYCLE_MB, so a reading above it on a worker that
# holds nothing means committed segments only a process exit returns.
PREJOB_PROBE_TIMEOUT_S = float(os.environ.get("ZETHUS_PREJOB_PROBE_TIMEOUT_S", "8.0"))
# Z-412 (c): Grace period (seconds) before worker exits when nothing resident and OS dedicated memory > 1024 MB.
POST_UNLOAD_WORKER_EXIT_GRACE_S = float(os.environ.get("ZETHUS_POST_UNLOAD_WORKER_EXIT_GRACE_S", "30.0"))
# Z-418: how long a worker process may be alive without reporting ready before the gateway stops it and starts one more (once per start; a
# second one that does not report either is left alone and every request says so by name). The budget counts from the process start, so a
# cold start that imports the ROCm runtime on a cold file cache is inside it. 0 disables the replacement (the old behaviour: wait for the
# process to die).
# The default comes from the measured starts: the slowest fresh stack (launcher to READY, which contains the worker's own spawn to ready) on
# the receipts and the mailbox is 42 s (W5's eight launches read 32 to 42 s, W4's G1 read 40.7 s, the 23:56 launch 40.2 s). The rule is the
# slowest, doubled, rounded up to 30 s, never below 120: 42 -> 84 -> 90 -> 120. So the measurement agrees with the 120 it replaces and the
# floor decides it; a slower measured start moves the figure only when twice it passes 120.
WORKER_READY_SLOWEST_MEASURED_S = 42.0


def derive_worker_ready_budget_s(slowest_s: float, floor_s: float = 120.0, step_s: float = 30.0) -> float:
    """The ready budget from the slowest measured spawn-to-ready: doubled, rounded up to ``step_s``, never below ``floor_s``."""
    import math
    return max(floor_s, math.ceil(2.0 * float(slowest_s) / step_s) * step_s)


WORKER_READY_BUDGET_S = float(os.environ.get("ZETHUS_WORKER_READY_BUDGET_S", str(derive_worker_ready_budget_s(WORKER_READY_SLOWEST_MEASURED_S))))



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
    global VRAM_DEDICATED_CAP_MB, MEMORY_PROFILE_IMAGE_DEFAULT, VRAM_TOTAL_MB
    if not VRAM_CAP_OVERRIDDEN:
        VRAM_DEDICATED_CAP_MB = vram_cap_for(total_mb)
    if total_mb > 0:
        VRAM_TOTAL_MB = float(total_mb)
    if total_mb > 0 and total_mb < 20000:
        # Cards with < 20 GB VRAM default to Profile 4 for images as well to prevent OOM
        MEMORY_PROFILE_IMAGE_DEFAULT = 4
    return VRAM_DEDICATED_CAP_MB


# --- The card's free memory, not an assumed cap (owner msg-55, msg-57) -----------------------------------------------------------------
# The cap above (``vram_cap_for``: 2 GB left to the desktop, never above 85 %) is a RULE about a card nobody has looked at: it takes the same
# 13,458 MB from a 5070 Ti whose desktop holds 0.5 GB and from one whose desktop holds 3 GB, and from a card with the whole pool to itself.
# On a Linux host there is no WDDM paging cliff to stay under, so what a run may use is what the card has free: the engine reads the card's
# own free memory BEFORE the run (``engine/card_memory.py``: nvidia-smi on an NVIDIA card, amdgpu's sysfs on an AMD one), which already has
# the desktop's use taken out, and adds back what its own core already holds. That figure is the run's budget: ``routing.card_cap_mb`` reads it
# in place of the rule, so a clip is judged by the memory estimate against what is free right now. Nothing is set aside for the desktop on top
# of what the desktop is seen to hold (owner msg-57); ``VRAM_HEADROOM_MB`` is 0 and is there only for an operator who wants a reserve.
# The guard cancels a job only when the card is out of room (``vram_guard_limit_mb``: less than ``VRAM_GUARD_FREE_MB`` free), not at the rule's line.
# Windows keeps the rule (its dedicated memory is the desktop's too, and the 7900 XTX's receipts are judged against it), a hand-pinned
# ``ZETHUS_VRAM_CAP_MB`` wins, ``ZETHUS_LIVE_VRAM=0`` switches the whole thing off, and a card that cannot be read falls back to the rule.
VRAM_HEADROOM_MB = max(0, int(os.environ.get("ZETHUS_VRAM_HEADROOM_MB", "0")))
VRAM_GUARD_FREE_MB = max(0, int(os.environ.get("ZETHUS_VRAM_GUARD_FREE_MB", "256")))
VRAM_GUARD_SLACK_MB = 128    # the measurement slack worker._vram_monitor adds to the line (``effective_used > limit_mb + 128``); keep the two in step
LIVE_VRAM_REQUESTED = os.environ.get("ZETHUS_LIVE_VRAM", "1") != "0"
VRAM_TOTAL_MB = 0.0          # the installed memory as the worker's runtime reports it (what its used + free memory add up to); set with the cap, 0.0 until probed
VRAM_BUDGET_STEP_MB = 128    # a budget is rounded DOWN to this step, so a desktop that moves by a few MB does not move a length


def live_vram_enabled() -> bool:
    """True where a run is judged by the card's live free memory: a Linux host, no hand-pinned cap, not switched off (ZETHUS_LIVE_VRAM=0)."""
    return sys.platform.startswith("linux") and LIVE_VRAM_REQUESTED and not VRAM_CAP_OVERRIDDEN


def vram_guard_limit_for(total_mb: float) -> int:
    """The device-wide used memory, MB, at which the guard cancels a job (before its ``VRAM_GUARD_SLACK_MB`` of measurement slack), for a card of ``total_mb``.

    The rule's cap (:func:`vram_cap_for`) wherever the live reading is off; on a Linux host the line is where the card has ``VRAM_GUARD_FREE_MB`` left
    once the slack is added (``total - free_floor - slack``), and never below the rule's cap (a card the rule already gave more is not squeezed)."""
    total_mb = float(total_mb or 0.0)
    if VRAM_CAP_OVERRIDDEN:
        return int(VRAM_DEDICATED_CAP_MB)                     # the operator's pin is the cap, whatever the card says
    rule = vram_cap_for(total_mb) if total_mb > 0.0 else VRAM_DEDICATED_CAP_MB
    if live_vram_enabled() and total_mb > 0.0:
        return max(int(rule), int(total_mb - VRAM_GUARD_FREE_MB - VRAM_GUARD_SLACK_MB))
    return int(rule)


def vram_guard_limit_mb() -> int:
    """:func:`vram_guard_limit_for` this process's card (the one the worker probed); the pinned or rule cap until a card has been probed."""
    if VRAM_TOTAL_MB > 0.0:
        return vram_guard_limit_for(VRAM_TOTAL_MB)
    return int(VRAM_DEDICATED_CAP_MB)


# Free VRAM the held blocks must leave of what the driver reports free after the
# sizing pass (desktop safety margin, PRD 5.1 requires >= 2048 MB).
VRAM_HOLD_MARGIN_MB = int(os.environ.get("ZETHUS_HOLD_MARGIN_MB", "2048"))
# Shared GPU memory (host-RAM paging) must be strictly 0.0 MB at all times.
# A Linux AMD host has no WDDM paging to read: its spill is the process's evicted VRAM (amdgpu's `amd-evicted-vram`, the buffers that ask for VRAM and sit
# in system memory), judged against this same 0.0 with no allowance, no floor and no staging bound (docs/AMD_LINUX_CELL.md section 4). The formula below
# is every other host's.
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
# fail a hybrid job whose core was never measured). The age bound for the FIRST reading of a job counts from the core's first event of that
# job (CoreGuard await_core, which the worker's relay sets), not from the moment the route was chosen: a job with a first or last picture is
# encoded in the gateway before the core is handed anything (a cold encoder load alone is about 9 s), and a core that is not on the card yet
# has nothing to read. Until it speaks the verdict is `awaiting`.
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
# 10500 MB is 28 of the 48 blocks of the int8 LTX-2.5 distilled checkpoint (370 MB each) on a 24 GB card. 0 sends nothing, and the
# core streams every block of every pass. Not a memory profile: the core's layout is Profile 4 either way. This is the FLAT figure: since Z-330 the
# figure a job is sent comes from the geometry rule below for the families that have a demand curve, and this one is what the rest get and what
# the rule falls back to. ZETHUS_NATIVE_RESIDENT_BUDGET_MB overrides it and pins every job.
NATIVE_RESIDENT_BUDGET_MB = min(max(0, int(os.environ.get("ZETHUS_NATIVE_RESIDENT_BUDGET_MB", "10500"))), 0xFFFFFFFF)   # a uint32 on the wire
# An explicit ZETHUS_NATIVE_RESIDENT_BUDGET_MB is the owner's word and always wins, for every job and every family (0 included: it sends nothing).
NATIVE_RESIDENT_BUDGET_PINNED = "ZETHUS_NATIVE_RESIDENT_BUDGET_MB" in os.environ

# --- The bank follows the job's geometry (Z-330) ----------------------------------------------------------------------------------------
# NATIVE_RESIDENT_BUDGET_MB above is the FLAT figure: what a family with no measured demand curve gets, and what an explicit environment value
# pins for every job. For the families named here the budget is worked out per job, because what the card can keep is what the job's own working
# set leaves, and that working set grows with the video tokens of stage 2 (the core's count, ltx25_pipeline.cpp: latent frames x (width / 32) x
# (height / 32), the size rounded up to 64 on both axes, 8 frames to a latent frame).
#   - the demand: the counted peak of the stage-2 passes with the shipped 28 blocks held, measured (W5(b), 17 and 481 frames; W7, 601 frames) at
#     the three points of NATIVE_BANK_DEMAND; between them the curve is the straight line through its neighbours, past the last it is that point
#     plus the steepest slope any segment measured (the curve bends down, so that over-reads and is the safe side);
#   - a block more costs the card 444 MB (Argon's reading of W5(b)'s two points; measured 401 to 439 MB, the 370.07 MB of its weights and the arena
#     and staging that go with it), a block fewer is trusted to give back its 370.07 MB and no more: the rule is slow to add and quick to drop;
#   - the plan is held under the card's cap (VRAM_DEDICATED_CAP_MB, the worker's probe of the card) less NATIVE_BANK_MARGIN_MB.
# So a short clip gets the owner's figure (the core stops where its own 8 GiB free-memory headroom says: 38 blocks at 17 frames), a job at 481 frames
# at 832x512 gets 27 (one under the 28 it was proven with: see NATIVE_BANK_MARGIN_MB), and a longer one gets fewer, so stage 2 does not spill (W7: 601
# frames with 28 blocks held ran stage 2 through 1.1 to 1.9 GB of shared GPU memory). A job that carries adapters is never given more than the flat figure (their weights ride on
# the card beside the bank and no demand point was measured with them). ltx25_uncensored banks nothing (its Q6_K layers cannot be kept) and is not here.
NATIVE_BANK_FAMILIES = ("ltx25_distilled",)
NATIVE_BANK_BLOCK_MB = 370.0714          # one block of the 22B int8 checkpoint as the core reports it (vram_resident_blocks_mb / blocks_resident)
NATIVE_BANK_REFERENCE_BLOCKS = 28        # the bank the demand points were measured with (the shipped 10,500 MB holds 28)
NATIVE_BANK_CEILING_MB = 15273           # the owner's figure (msg-109): the most a bank is ever asked to hold
# The margin was 64 MB in the rule's first window (z330_win_1345, 2026-11-02). At 481 frames the reference peak (20,780.4 MB, which that window's plugin count
# reproduced to the decimal) sat 31.6 MB inside the line (cap - margin), so the rule kept the shipped 28 blocks there, and the rule's 481-frame leg read 547.9 MB of
# core shared at the entry to stage 2 (judged spill 211.9 MB; the shipped twin, the same 28 blocks, read 291.9 MB in the same ramp) with the desktop's share of the
# card moving 148 MB before the leg and 200 MB inside it (428 MB across the window). 256 MB moves that one plan a block (27 blocks, 9,993 MB) and no other of the four
# measured geometries: any margin from 96 to 327 MB leaves 17, 241 and 601 frames at 41, 36 and 23 blocks (probe_resident_budget.py pins the range). A larger margin can
# only remove blocks, and never more than one against 64 (192 MB is under a block's 370).
NATIVE_BANK_MARGIN_MB = 256.0            # kept between the plan and the cap
NATIVE_BANK_COST_UP_MB = 444.0           # what one more block costs the card
NATIVE_BANK_SAVING_DOWN_MB = NATIVE_BANK_BLOCK_MB    # what one block fewer is trusted to give back
NATIVE_BANK_DEMAND = ((1248, 13465.4), (25376, 20780.4), (31616, 22386.1))   # (stage-2 video tokens, counted peak MB with 28 blocks held), ascending
# Z-478 (Argon msg-278): the plan above sizes the bank against the card's FIXED cap, but what the OS can give a job is the card less what the desktop holds at that
# minute. W4 (desktop 3,231.8 MB) and A1 (3,834.1 MB) read the same core total (dedicated plus shared, 19,518.9 MB): the core asked for the same memory and Windows had
# less to give, and A1 spilled further (core shared peak 921.3 MB against 645.4). So a job that is given the desktop's live figure at its start plans against
# min(cap, NATIVE_BANK_LOCAL_TOTAL_MB - desktop). The constant is 21,300 MB (Argon msg-279): A1d, nine blocks at a desktop of 3,548 MB (core dedicated plus shared
# 19.5 GB), is the one point run quiet, and 21,300 plans exactly those nine blocks there (8 at 3,834, 10 at 3,232, 11 at 2,990); every plan lands at or under A1d's proven
# total. It rises only on a leg that proves a bigger bank clean. The pure plan function given no figure (desktop_mb None) is exactly what it was; the BRIDGE never hands
# it None on Windows for a family with a demand curve: a counter that cannot be read plans as a desktop of NATIVE_BANK_DESKTOP_FAILCLOSED_MB (fail closed). The desktop share is the adapter's dedicated total less this process's and the core's own
# (`rocm_pacing.desktop_dedicated_mb`); the plan records it (`desktop_mb`) and the cap it started from (`card_cap_mb`).
NATIVE_BANK_LOCAL_TOTAL_MB = 21300.0
NATIVE_BANK_DESKTOP_FAILCLOSED_MB = 4000.0   # a desktop above the 3,834 MB seen (A1): what a failed or zero live read is planned as


def _ltx_stage2_tokens(frames, resolution) -> int:
    """The core's count of stage-2 video tokens for a job (ltx25_pipeline.cpp), or 0 when the job names no frames or no readable WxH size."""
    try:
        frames = int(frames or 0)
        left, sep, right = str(resolution or "").strip().lower().partition("x")
        width, height = (int(left.strip()), int(right.strip())) if sep else (0, 0)
    except (TypeError, ValueError):
        return 0
    if frames <= 0 or width <= 0 or height <= 0:
        return 0
    latent_frames = (frames - 1) // 8 + 1
    return latent_frames * (-(-height // 64) * 2) * (-(-width // 64) * 2)


def _bank_demand_mb(tokens: int) -> float:
    """The counted peak, in MB, the stage-2 passes reach with the reference bank held, for a job of `tokens` stage-2 video tokens."""
    points = NATIVE_BANK_DEMAND
    slopes = [(points[i + 1][1] - points[i][1]) / (points[i + 1][0] - points[i][0]) for i in range(len(points) - 1)]
    if tokens >= points[-1][0]:
        return points[-1][1] + max(slopes) * (tokens - points[-1][0])
    i = max(0, next((k for k in range(len(points) - 1) if tokens < points[k + 1][0]), len(points) - 2))
    return points[i][1] + slopes[i] * (tokens - points[i][0])


def native_bank_live_cap_mb(cap_mb, desktop_mb=None) -> float:
    """The cap a job's bank is planned against (Z-478): the card's cap, or what is left of NATIVE_BANK_LOCAL_TOTAL_MB once the desktop's live share is taken, whichever
    is lower. `desktop_mb` None (no reading) leaves the cap as it is; a negative or absurd reading is not trusted below 0 MB of cap, and the answer is never above `cap_mb`."""
    cap = float(cap_mb)
    if desktop_mb is None:
        return cap
    return max(0.0, min(cap, NATIVE_BANK_LOCAL_TOTAL_MB - max(0.0, float(desktop_mb))))


def native_resident_budget_plan(family: str, frames=0, resolution="", adapters: bool = False, cap_mb=None, desktop_mb=None) -> dict:
    """The resident bank budget for one native job and how it was reached: {"rule", "budget_mb", ...}. `rule` is "flat" (the flat figure: an explicit
    environment value, or a family with no demand curve) or "geometry" (the job's own plan: tokens, reference_peak_mb, cap_mb, card_cap_mb, desktop_mb, blocks, budget_mb).
    `resolution` is the size the core serves ("WxH"); `cap_mb` defaults to the card's cap this process knows (the worker's, once it has probed the card).
    `desktop_mb` (Z-478) is the desktop's live share of the card at this job's start; given, the plan's `cap_mb` is native_bank_live_cap_mb of it."""
    flat = NATIVE_RESIDENT_BUDGET_MB
    if NATIVE_RESIDENT_BUDGET_PINNED:
        return {"rule": "flat", "budget_mb": flat, "why": "ZETHUS_NATIVE_RESIDENT_BUDGET_MB is set"}
    if family not in NATIVE_BANK_FAMILIES:
        return {"rule": "flat", "budget_mb": flat, "why": f"no demand curve for family {family!r}"}
    tokens = _ltx_stage2_tokens(frames, resolution)
    card_cap = float(VRAM_DEDICATED_CAP_MB if cap_mb is None else cap_mb)
    cap = native_bank_live_cap_mb(card_cap, desktop_mb)
    reference = _bank_demand_mb(tokens)
    over = reference - (cap - NATIVE_BANK_MARGIN_MB)           # MB the reference bank's peak sits above the plan; negative: room
    ceiling_blocks = int(NATIVE_BANK_CEILING_MB // NATIVE_BANK_BLOCK_MB)
    if over <= 0:
        blocks = NATIVE_BANK_REFERENCE_BLOCKS + int(-over // NATIVE_BANK_COST_UP_MB)
    else:
        blocks = NATIVE_BANK_REFERENCE_BLOCKS - int(-(-over // NATIVE_BANK_SAVING_DOWN_MB))
    blocks = max(0, min(blocks, ceiling_blocks))
    if blocks >= ceiling_blocks:
        budget = NATIVE_BANK_CEILING_MB
    else:
        budget = 0 if blocks == 0 else int(-(-blocks * NATIVE_BANK_BLOCK_MB // 1)) + 1     # whole MB holding `blocks` blocks and not one more
    why = "the job's own demand against the card's cap"
    if adapters and budget > flat:
        budget, blocks, why = flat, int(flat // NATIVE_BANK_BLOCK_MB), "the job carries adapters: never more than the flat figure"
    if desktop_mb is not None and cap < card_cap:
        why += f"; the desktop holds {float(desktop_mb):.1f} MB, so the cap is {cap:.1f} of the card's {card_cap:.1f}"
    return {"rule": "geometry", "family": family, "tokens": tokens, "reference_peak_mb": round(reference, 1), "cap_mb": cap, "card_cap_mb": card_cap,
            "desktop_mb": None if desktop_mb is None else round(float(desktop_mb), 1), "blocks": blocks, "budget_mb": int(budget), "why": why}


def native_resident_budget_mb(family: str, frames=0, resolution="", adapters: bool = False, cap_mb=None, desktop_mb=None) -> int:
    """The budget, in MB, the gateway sends the core for this job (0 sends nothing). See native_resident_budget_plan."""
    return min(max(0, int(native_resident_budget_plan(family, frames, resolution, adapters, cap_mb, desktop_mb)["budget_mb"])), 0xFFFFFFFF)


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

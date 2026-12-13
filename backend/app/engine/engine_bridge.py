"""Project Zethus Engine Bridge: real model factories for the engine worker.

Executes generative diffusion pipelines for Wan 2.2 i2v 14B, MiniMax H3 FL2VA /
10Eros NVFP4, LTX-Video 2.3 / 2.5 distilled 22B, Krea Noct V4 and Qwen Image 2.1 (Turbo and
base, with Prompt+ and RGBA output) under Zethus' hardware isolation and memory protection rules:

* Dedicated VRAM capped strictly at 20.8 GB (21,280 MB), Shared Memory strictly 0.0 MB.
* Fused RDNA3 kernels (hip_flash, nvfp4_kmajor, wmma) bound to execution graphs.
* Single-generation hardware mutual exclusion lock.

* ``set_environment_defaults()`` (torch-free, called at worker import so flags are in place before ROCm initializes).
* ``prepare_environment()`` binds native kernels into the runtime execution namespaces so the code that executes is Zethus' own:
  - ``app.kernels.hip_flash``            -> ``shared.kernels.hip_flash``
  - ``app.kernels.*_wmma`` (.pyd)        -> ``shared.kernels.<same module name>``
  - ``app.kernels.*_veda`` (.pyd)        -> ``shared.kernels.<same module name>``
  - ``app.quant.nvfp4_qtypes``           -> ``shared.qtypes.nvfp4``
  - ``app.quant.nvfp4_kmajor``           -> ``models.minimax_h3.nvfp4_kmajor``
* mmgp Profile 4 (``LowRAM_LowVRAM``) as shipped, the only profile (``config.MEMORY_PROFILE``); the one
  override is ``pinnedMemory=False`` so no page-locked host memory is booked as shared GPU memory.

A tiny ``wgp`` stub module is registered in ``sys.modules`` because a few
optional code paths import helpers (``save_model`` etc.) from the orchestrator;
in the Zethus flow those paths only run when saving quantized copies, so the
stubs are no-ops.

Cancelling: every pipeline exposes an ``_interrupt`` flag checked inside its
loops, and the per-step callback raises :class:`GenerationCancelled` the moment
the worker's cancel flag is observed. ``WanAny2V`` returns ``None`` when its
interrupt fires, which the worker also treats as a cancellation.
"""
from __future__ import annotations

import base64
import gc
import io
import json
import os
import sys
import threading
import time
import types
import weakref
from pathlib import Path

from typing import TYPE_CHECKING

from .. import config, inpaint
from . import guide_clip as _guide_clip

if TYPE_CHECKING:   # Z-306: the quoted return annotation below names routing's RouteDecision; resolve it for checkers
    from .ipc.routing import RouteDecision

__all__ = [
    "GenerationCancelled", "set_environment_defaults", "prepare_environment",
    "resolve_family", "family_catalog", "family_features", "describe_model", "clip_spec", "snap_frames", "served_size",
    "feature_outcome",
    "ROLE_CHECKPOINT", "ROLE_RAW",
    "PipelineCache", "generate", "upscale",
    # native bridge (plan sections 3/4): qualification routing and dispatch to zethus-core
    "route_for", "capability_cell", "native_execution_report", "dispatch_generate",
    "stamp_preset_record", "stamp_geometry_record", "core_geometry", "CORE_SIZE_SNAP",
    # Z-306: RouteDecision, NativeCoreUnavailable, JobCancelled, JobFailed and JobRejected are the ipc package's
    # classes (routing.py, protocol.py, native_client.py); this module raises them through lazy imports inside the
    # dispatch path, so promising them from an import-star here promised names it never defines.
]


class GenerationCancelled(Exception):
    """Raised from the per-step callback when the worker's cancel flag is set."""


# ---------------------------------------------------------------------------
# Environment (torch-free part runs at worker import, before ROCm initializes)
# ---------------------------------------------------------------------------
_ROCM_ENV_DEFAULTS = {
    "HSA_OVERRIDE_GFX_VERSION": "11.0.0",             # gfx1100 (RX 7900 XTX); left out on a host whose GPUs are not gfx11 (rocm_environment_defaults)
    "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL": "0",   # AOTriton flash SDPA hangs gfx1100
    "TORCH_ROCM_AOTRITON": "1",
    "MIOPEN_FIND_MODE": "FAST",
    "MIOPEN_DEBUG_ENABLE_AI_IMMED_MODE_FALLBACK": "0",
    "MIOPEN_DEBUG_CONV_DIRECT_NAIVE_CONV_FWD": "0",   # naive solver cliff on Wan VAE conv3d
    # Z-395: this ROCm build ships no tuning model for gfx1100's 3D implicit-GEMM solver, so the learned kernel
    # lookup fails on every find (metadata file not found, then the candidate model is not built) and the solver falls
    # back to its default configuration. Switching the lookup off skips the failing attempt and the error text it
    # prints after every VAE decode; whether that also saves time is the card A/B of Z-395. Set the variable to 1 in the
    # worker's environment to get the old behaviour back (the A/B of Z-395).
    "MIOPEN_DEBUG_GROUP_CONV_IMPLICIT_GEMM_HIP_FWD_XDLOPS_AI_HEUR": "0",
    # Z-395 (the name b4746961 missed): the solver the console lines name is ConvHipImplicitGemm3DGroupFwdXdlops, the 3D
    # one, and its switch is the 3D variable; the GROUP variable above belongs to the 2D group solver. 1,456 error
    # lines in 22 of the 44 W4 stack logs (all three-dimensional, one solver) came with the group name set.
    "MIOPEN_DEBUG_3D_CONV_IMPLICIT_GEMM_HIP_FWD_XDLOPS_AI_HEUR": "0",
    "FLASH_ATTENTION_TRITON_AMD_ENABLE": "TRUE",
    "WGP_SYNC_TRANSFERS": "1",        # WDDM/ROCm flip race: synchronous staging waves
    "WGP_HIP_FLASH": "1",             # the RDNA3 WMMA flash kernel (app/kernels/hip_flash.py); "0" on a host whose GPUs are not gfx11 (rocm_environment_defaults)
    "WGP_ROWNORM_KERNELS": "1",       # fused q/k RMSNorm + fp32-affine LayerNorm Triton kernels
    "WGP_ARGON_EPILOGUE": "1",        # bias + GELU fused into the int8 GEMM epilogue
    "WGP_WAN_LIGHT_VAE": "1",         # decode-only LightVAE swap for the Wan 2.1 VAE
    "WGP_LAZY_IMPORTS": "1",
    "WGP_PREIMPORT": "1",
    "WGP_LLM_GRAPHS": "1",            # ROCm HIP: enable whole-model HIP graphs for resident models (Prompt+)
    "WGP_PAGED_DECODE_TRITON": "1",   # length-aware Triton paged decode on gfx1100
    "WGP_WAN_CROSS_KV": "1",
    "WGP_WAN_CFG_CACHE": "1",
    "WGP_WAN_CFG_CACHE_START_RATIO": "0.65",
    "WGP_WAN_CFG_CACHE_INTERVAL": "2",
    "WGP_WAN_CFG_CACHE_NORM_SCALE": "1",
    "WGP_WAN_CONTIGUOUS_RESIDUAL": "1",
    "SAGE_ROCM": "sage",
    "WGP_TRITON_ATTN": "1",
    "WGP_H3_ROCM_TUNING": "1",        # Eros NVFP4 / Veda fast paths incl. K-major dequant
    "OPENBLAS_NUM_THREADS": "8",
}

_KFD_NODES = Path("/sys/class/kfd/kfd/topology/nodes")


def amd_gpu_targets(nodes: Path | None = None) -> list[int]:
    """``gfx_target_version`` of every GPU the Linux amdgpu/KFD driver lists (major * 10000 + minor * 100 + stepping: gfx1100 reads
    110000, gfx1201 reads 120001), from sysfs, so before ROCm initializes and without torch. Empty where the host does not say: Windows,
    no AMD driver, no AMD GPU (the CPU nodes read 0). ``nodes`` is a topology folder other than the host's (the probe's fixtures)."""
    targets: list[int] = []
    try:
        entries = sorted((_KFD_NODES if nodes is None else nodes).iterdir())
    except OSError:
        return targets
    for entry in entries:
        try:
            lines = (entry / "properties").read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for line in lines:
            key, _, value = line.partition(" ")
            if key == "gfx_target_version":
                if value.strip().isdigit() and int(value) > 0:
                    targets.append(int(value))
                break
    return targets


def gfx_override_applies(targets: list[int] | None = None) -> bool:
    """Whether the start-up default ``HSA_OVERRIDE_GFX_VERSION=11.0.0`` suits this host.

    The override makes ROCm treat the GPU as gfx1100: right for the RDNA3 cards the engine was tuned on (gfx11), wrong for any other family.
    On gfx1201 (RX 9070 XT) it loads gfx1100 code objects, the runtime's own copy kernels included, and the first kernel of a library module
    the process had not touched yet never came back (the first picture encode, 120 s and killed; the native stack sat in ``hipLaunchKernel`` ->
    ``hsa_executable_freeze`` -> the blit copy's signal wait). So it is applied when every GPU the host lists is gfx11, and where the host lists
    none (Windows, a host with no AMD GPU) it stays as it always was. A value the operator sets is never touched (``setdefault``)."""
    found = amd_gpu_targets() if targets is None else targets
    return all(target // 10000 == 11 for target in found)


def rocm_flash_supported(arch_name: str) -> bool:
    """Whether the from-scratch WMMA flash-attention kernel (``app/kernels/hip_flash.py``) can run on a GPU of this architecture.

    It is written with gfx11's matrix instructions (RDNA3 and RDNA3.5, gfx1100 to gfx1151); a gfx12 card (RX 9070 XT, gfx1201) has other ones and
    every other family none of them. ``gcnArchName`` reads like ``gfx1100`` or ``gfx1201:sramecc+:xnack-``. Owner msg-010: a card the kernel does
    not suit falls back to the portable SDPA. One rule for what the page offers (``Worker.describe_gpu``) and for the attention the engine's shared
    state starts from (``_dense_attention_mode``)."""
    return str(arch_name).strip().lower().startswith("gfx11")


def rocm_environment_defaults(targets: list[int] | None = None) -> dict[str, str]:
    """``_ROCM_ENV_DEFAULTS`` for this host: without the gfx override where it would mislabel the GPU (``gfx_override_applies``), and with the RDNA3
    WMMA flash kernel switched off there too (``WGP_HIP_FLASH=0``: its matrix instructions are gfx11's, so on a gfx12 card the legacy route runs the
    Triton or SDPA attention instead of asking for code that card cannot run). Both follow the one host test, and an operator's value still wins
    (``set_environment_defaults`` uses ``setdefault``)."""
    defaults = dict(_ROCM_ENV_DEFAULTS)
    if not gfx_override_applies(targets):
        defaults.pop("HSA_OVERRIDE_GFX_VERSION", None)
        defaults["WGP_HIP_FLASH"] = "0"
    return defaults


_env_done = False


def fp8_triton_cache_default() -> str:
    """Z-420: where the FP8 kernel keeps its autotune JSON when the launcher did not say: under this tree's ``Temp`` (AGENTS.md rule 2),
    never the kernel's own default under the user's profile on C:. The launchers (backend/run-backend.bat, tools/ops/start_backend.ps1) pin
    the same path; this is the worker's own floor for any other way of starting it."""
    return str(Path(__file__).resolve().parents[3] / "Temp" / "triton-autotune" / "fp8_w8a16_cache.json")


def set_environment_defaults() -> None:
    global _env_done
    if _env_done:
        return
    for key, value in rocm_environment_defaults().items():
        os.environ.setdefault(key, value)
    os.environ.setdefault("ZETHUS_FP8_TRITON_CACHE", fp8_triton_cache_default())  # REFERENCE_ENGINE: the kernel's own variable name
    root = str(config.REFERENCE_ENGINE_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    _env_done = True


_prepared = False
_prepare_lock = threading.Lock()
_modules: dict = {}


def _dense_attention_mode() -> str:
    """The attention the legacy engine's shared state starts from, and returns to after a job.

    "flash" on a ROCm build whose card the WMMA kernel suits (gfx11: ``rocm_flash_supported``), else the portable SDPA (owner msg-010): a gfx12 card
    (RX 9070 XT) used to be sent to the RDNA3 kernel, and a ROCm card that cannot be read gets the SDPA, the path that cannot crash. On a CUDA build
    "flash" only where the flash_attn package is installed, else the portable SDPA: an NVIDIA board on a venv without flash_attn used to die in the
    first attention call with "'NoneType' object has no attribute 'flash_attn_varlen_func'". Where the probe itself fails (no torch) the answer
    stays "flash", the old behaviour.
    """
    try:
        import torch
        if getattr(torch.version, "hip", None):
            try:
                arch = str(torch.cuda.get_device_properties(0).gcnArchName)
            except Exception:
                return "sdpa"
            return "flash" if rocm_flash_supported(arch) else "sdpa"
        from shared import attention as engine_attention
        return "flash" if engine_attention.flash_attn is not None else "sdpa"
    except Exception:
        return "flash"


def prepare_environment() -> dict:
    """Heavy, idempotent preparation: kernel aliases, allocator, quant handlers."""
    global _prepared
    set_environment_defaults()
    with _prepare_lock:
        if _prepared:
            return _modules
        _install_wgp_stub()
        _alias_backend_kernels()
        from .triton_hip_shims import install as install_triton_shims
        install_triton_shims()       # HIP libdevice *_rn shims: fused RoPE kernels otherwise fail to compile
        from shared.native_runtime import preload_preferred_libstdcxx
        preload_preferred_libstdcxx()
        from shared.cuda_memory import apply_startup_settings
        apply_startup_settings([], "wgp_config.json")
        from mmgp import offload, quant_router
        for handler in ("shared.qtypes.scaled_fp8", "shared.qtypes.nvfp4", "shared.qtypes.bnb_nf4",
                        "shared.qtypes.nunchaku_int4", "shared.qtypes.nunchaku_fp4",
                        "shared.qtypes.asym_w4a8_int8", "shared.qtypes.int8_convrot", "shared.qtypes.gguf"):
            try:
                quant_router.register_handler(handler)
            except Exception:
                pass                      # optional formats; the target families register their own anyway
        # register_handler() only records a name; it does not import the module. The *file extension*
        # registry is a separate table filled at import time - shared/qtypes/gguf.py registers ".gguf" on
        # import - and nothing imports it this early, so a GGUF checkpoint (ltx25_uncensored) was handed
        # to the safetensors reader and died parsing its header. The reference engine wires this at startup
        # (wgp.py imports the handler and registers the extension); do the same here.
        try:
            from shared.qtypes import gguf as gguf_handler
            quant_router.register_file_extension("gguf", gguf_handler)
        except Exception:
            pass                          # without the 'gguf' package a GGUF family fails at load with its own message
        # "flash" on ROCm resolves to the WMMA HIP kernel through triton_attention / rocm_tuning
        offload.shared_state["_attention"] = _dense_attention_mode()
        offload.shared_state["_attention_fallback"] = _dense_attention_mode()
        _configure_file_locator()
        _configure_kernels()
        _modules.update({"offload": offload, "quant_router": quant_router})
        _prepared = True
        return _modules


def checkpoint_search_roots() -> list[str]:
    """Where the engine looks for weights it names by relative path (tokenizers, VAEs, upscalers):
    the workspace weight store first — its top level and every category folder, since the workspace
    tree keeps weights under ``<category>/<file>`` where the engine's own tree is flat
    (``qwen_vae.safetensors`` lives at ``qwen_2_1/qwen_vae.safetensors`` here, ``umt5-xxl/`` under
    ``encoders/``) — then the engine's own flat ``ckpts`` tree."""
    roots: list[str] = []
    store = config.CKPTS_DIR
    candidates: list = [store]
    try:
        candidates += [p for p in sorted(store.iterdir()) if p.is_dir()]
    except OSError:
        pass                                    # an unreadable store falls back to the top level
    candidates.append(config.REFERENCE_ENGINE_ROOT / "ckpts")
    for root in candidates:
        text = str(root)
        if text not in roots:
            roots.append(text)
    return roots


def _configure_file_locator() -> None:
    """The engine resolves many files by a relative name through its own locator, whose default search
    path is ``ckpts`` and ``.`` under the process's working directory (the backend folder here), so
    ``umt5-xxl/tokenizer_config.json`` and friends were never found. Hand it both weight stores."""
    from shared.utils import files_locator
    files_locator.set_checkpoints_paths(checkpoint_search_roots())


kernels_in_use: dict = {}


def _configure_kernels() -> None:
    """Select the quantized-linear kernel backends, once per process, before any model loads.

    The int8 and fp8 linears of the checkpoints only run fast, and only return the compute dtype,
    through these backends. Left unselected the engine falls back to its portable path: every call
    dequantizes the whole weight, multiplies in fp32 (the scales are stored as fp32) and hands back
    fp32. That broke the LTX text connectors (fp32 residual against bf16 gate weights) and would run
    the 19 GB transformers several times slower. On the RDNA3 card "auto" resolves to the WMMA int8
    GEMM; ``kernels_in_use`` records what was resolved so a job can report which kernels ran it."""
    from shared.kernels import fp8_backend, int8_backend
    int8_backend.configure(config.REFERENCE_ENGINE_INT8_KERNELS, 1)
    fp8_backend.configure(config.REFERENCE_ENGINE_FP8_KERNELS)
    kernels_in_use.update({"int8": int8_backend._backend,
                           "fp8": fp8_backend.backend, "fp8_scaled": fp8_backend.scaled_backend})


def _install_wgp_stub() -> None:
    """The reference packages import a few helpers from the wgp orchestrator in optional
    paths (quantized saving, outpainting helpers). The Zethus flow never exercises
    them; a stub keeps those imports cheap no-ops."""
    if "wgp" in sys.modules and getattr(sys.modules["wgp"], "__zethus_stub__", False):
        return
    stub = types.ModuleType("wgp")
    stub.__zethus_stub__ = True
    stub.server_config = {}
    stub.transformer_quantization = "int8"

    def _noop(*_args, **_kwargs):
        return None

    stub.save_model = lambda *_a, **_k: False
    stub.save_quantized_model = _noop
    stub.save_path = _noop
    stub.get_outpainting_dims = _noop
    stub.get_model_def = _noop
    stub.test_class_i = lambda *_a, **_k: False
    sys.modules["wgp"] = stub


def _alias(name: str, module) -> None:
    sys.modules[name] = module


def _alias_backend_kernels() -> None:
    """The backend carries the native kernel suite; register those modules into runtime aliases."""
    import app.kernels.hip_flash as backend_hip_flash
    _alias("shared.kernels.hip_flash", backend_hip_flash)
    from app.kernels import native_module
    for kind in ("wmma", "veda"):
        module = native_module(kind)
        if module is not None:
            # the runtime resolves each binary under its own module name (the file stem)
            _alias("shared.kernels." + module.__name__.rpartition(".")[2], module)
    try:
        import app.quant.nvfp4_qtypes as backend_nvfp4
        _alias("shared.qtypes.nvfp4", backend_nvfp4)
    except Exception:
        pass
    try:
        import app.quant.nvfp4_kmajor as backend_kmajor
        _alias("models.minimax_h3.nvfp4_kmajor", backend_kmajor)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Family registry
# ---------------------------------------------------------------------------
def _ck(name: str) -> str:
    """Resolve a checkpoint to disk. Accepts both layouts: the reference engine's
    flat ``G:\\...\\ckpts/<file>`` tree and the workspace's categorized
    ``S:\\Zethus\\ckpts/<category>/<file>`` tree (symlinked weights)."""
    from pathlib import Path
    filename = Path(name).name
    for root in (config.CKPTS_DIR, config.REFERENCE_ENGINE_ROOT / "ckpts"):
        candidate = root / filename
        if candidate.is_file():
            return str(candidate)
        for hit in root.rglob(filename):
            if hit.is_file():
                return str(hit)
    # names the file only: this text reaches the UI through the job_failed event, so it must not
    # expose where the engine's own weight store lives
    raise FileNotFoundError(f"checkpoint missing: {filename} (not found in the workspace weight store "
                            f"or the engine weight store)")


QWEN21_ENCODER = "Qwen3-VL-8B-Instruct/Qwen3-VL-8B-Instruct_bf16.safetensors"   # shared by both Qwen Image 2.1 checkpoints
QWEN3_VL_4B_FOLDER = "Qwen3-VL-4B-Instruct"   # config + tokenizer of the P-H3 image text encoder

FAMILY_SPECS: dict[str, dict] = {
    "wan22": {
        "label": "Wan 2.2 Image2Video 14B (high+low quanto int8)",
        "matches": ("wan2.2_image2video_14B_high", "wan2.2_image2video_14B_low"),
        "kind": "video",
        "fps": 16.0,
        "steps": 16,
        "size_snap": 16,          # width/height multiples of 16
        "frame_formula": (4, 1),  # frames = 4k + 1
        "files": {
            "high": "wan2.2_image2video_14B_high_quanto_mbf16_int8.safetensors",
            "low": "wan2.2_image2video_14B_low_quanto_mbf16_int8.safetensors",
            "text_encoder": "umt5-xxl/models_t5_umt5-xxl-enc-quanto_int8.safetensors",
        },
        "gen_defaults": {"shift": 5.0, "solver": "unipc", "guide_scale": 3.5,
                         "guide2_scale": 3.5, "guide_phases": 2, "switch_threshold": 900},
        "features": {"prompt_enhancer": "ready", "rgba": "none", "inpaint": "none"},
    },
    # The W4A8 exports of the two MiniMax H3 families (4-bit indices, E4M3 group scales, a codebook and row scales for the four big layers of every
    # block; the 8-bit activations run on the card's int8 units). They come before the families whose tokens they contain ("fasth3_omni" is in
    # "h3_fasth3_omni_w4a8"): resolve_family answers with the first family that has a token in the id.
    "h3_fasth3_omni_w4a8": {
        "label": "MiniMax H3 FastH3 Omni 8-Step 20B (W4A8 mixed)",
        "matches": ("fasth3-omni-8-step-v1-pruned_rank8_w4a8_mixed", "h3_fasth3_omni_w4a8"),
        "kind": "video",
        "fps": 24.0,
        "steps": 8,
        "size_snap": 16,
        "size_grid": 32,          # an even latent grid (16x VAE, 2x2 patches): sizes are served ROUNDED UP to multiples of 32, as the core route does (CORE_SIZE_SNAP); see served_size
        "frame_formula": (17, 5),
        "files": {
            "transformer": "FastH3-Omni-8-Step-V1-pruned_rank8_w4a8_mixed.safetensors",
            # as the int8 FastH3 Omni: a VSA student that ships no veda predictor bundle
            "text_encoder": "Qwen3-VL-32B-Instruct/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
            "video_vae": "minimax_h3/minimax_h3_video_vae_int8_convrot.safetensors",
            "audio_vae": "MiniMax-H3-audio_vae_fp32.safetensors",
            "latent_upscaler": "minimax_h3/minimax_h3_latent_upscaler_3d_bf16.safetensors",
        },
        "gen_defaults": {"shift": 12.0, "audio_shift": 3.0, "solver": "euler",
                         "guide_scale": 1.0, "guide_phases": 1},
        "model_type": "minimax_h3_ref2va_pruned",
        "audio_sample_rate": 32000,
        "features": {"prompt_enhancer": "ready", "rgba": "none", "inpaint": "none"},
    },
    "h3_fl2va_w4a8": {
        "label": "MiniMax H3 FL2VA 33B (W4A8 mixed + Veda)",
        "matches": ("minimax_h3_fl2va_pruned_w4a8_mixed", "h3_fl2va_w4a8"),
        "kind": "video",
        "fps": 24.0,
        "steps": 20,
        "size_snap": 16,
        "size_grid": 32,          # an even latent grid (16x VAE, 2x2 patches): sizes are served ROUNDED UP to multiples of 32, as the core route does (CORE_SIZE_SNAP); see served_size
        "frame_formula": (17, 5),  # frames = 17n + 5
        "files": {
            "transformer": "minimax_h3_fl2va_pruned_w4a8_mixed.safetensors",
            "veda_predictor": "minimax_h3/minimax_h3_t2va_veda_predictor_int8_convrot.safetensors",
            "text_encoder": "Qwen3-VL-32B-Instruct/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
            "video_vae": "minimax_h3/minimax_h3_video_vae_int8_convrot.safetensors",
            "audio_vae": "MiniMax-H3-audio_vae_fp32.safetensors",
            "latent_upscaler": "minimax_h3/minimax_h3_latent_upscaler_3d_bf16.safetensors",
        },
        "gen_defaults": {"shift": 12.0, "solver": "euler", "guide_scale": 1.0, "guide_phases": 1},
        "model_type": "minimax_h3_fl2va_pruned",
        "audio_sample_rate": 32000,
        "features": {"prompt_enhancer": "ready", "rgba": "none", "inpaint": "none"},
    },
    # MiniMax H3 Ref2VA (pruned): the reference-to-video-and-audio model of FL2VA's own architecture, in its W4A8 export (the one the core runs) and its int8 ConvRot one (the
    # worker's: the legacy anchor the W4A8 run is judged against). The Studio sends a prompt and a first and a last picture, as it does for FL2VA: no request of it carries a
    # reference image, video or audio clip, so the Ref2VA branch of the transformer (the packed sequence a reference makes) is never asked for. Both are dense-attention
    # models here: the model's own Veda predictor (minimax_h3_r2va_veda_predictor) is not a file the engine carries, and FL2VA's would be a wrong-model load. The W4A8 spec comes
    # first: "h3_ref2va" is a token of "h3_ref2va_w4a8", and resolve_family answers with the first family that has a token in the id.
    "h3_ref2va_w4a8": {
        "label": "MiniMax H3 Ref2VA 20B (W4A8 mixed)",
        "matches": ("minimax_h3_ref2va_pruned_w4a8_mixed", "h3_ref2va_w4a8"),
        "kind": "video",
        "fps": 24.0,
        "steps": 20,
        "size_snap": 16,
        "size_grid": 32,          # an even latent grid (16x VAE, 2x2 patches): sizes are served ROUNDED UP to multiples of 32, as the core route does (CORE_SIZE_SNAP); see served_size
        "frame_formula": (17, 5),  # frames = 17n + 5
        "files": {
            "transformer": "minimax_h3_ref2va_pruned_w4a8_mixed.safetensors",
            # no veda predictor: dense attention only (see above)
            "text_encoder": "Qwen3-VL-32B-Instruct/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
            "video_vae": "minimax_h3/minimax_h3_video_vae_int8_convrot.safetensors",
            "audio_vae": "MiniMax-H3-audio_vae_fp32.safetensors",
            "latent_upscaler": "minimax_h3/minimax_h3_latent_upscaler_3d_bf16.safetensors",
        },
        "gen_defaults": {"shift": 12.0, "solver": "euler", "guide_scale": 1.0, "guide_phases": 1},
        "model_type": "minimax_h3_ref2va_pruned",
        "audio_sample_rate": 32000,
        "features": {"prompt_enhancer": "ready", "rgba": "none", "inpaint": "none"},
    },
    "h3_ref2va": {
        "label": "MiniMax H3 Ref2VA 20B (int8 ConvRot)",
        "matches": ("minimax_h3_ref2va_pruned_int8_convrot", "h3_ref2va"),
        "kind": "video",
        "fps": 24.0,
        "steps": 20,
        "size_snap": 16,
        "size_grid": 32,          # an even latent grid (16x VAE, 2x2 patches): sizes are served ROUNDED UP to multiples of 32, as the core route does (CORE_SIZE_SNAP); see served_size
        "frame_formula": (17, 5),  # frames = 17n + 5
        "files": {
            "transformer": "minimax_h3_ref2va_pruned_int8_convrot.safetensors",
            "text_encoder": "Qwen3-VL-32B-Instruct/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
            "video_vae": "minimax_h3/minimax_h3_video_vae_int8_convrot.safetensors",
            "audio_vae": "MiniMax-H3-audio_vae_fp32.safetensors",
            "latent_upscaler": "minimax_h3/minimax_h3_latent_upscaler_3d_bf16.safetensors",
        },
        "gen_defaults": {"shift": 12.0, "solver": "euler", "guide_scale": 1.0, "guide_phases": 1},
        "model_type": "minimax_h3_ref2va_pruned",
        "audio_sample_rate": 32000,
        "features": {"prompt_enhancer": "ready", "rgba": "none", "inpaint": "none"},
    },
    "h3_eros": {
        "label": "MiniMax H3 FL2VA 33B (10Eros NVFP4-HQ + Veda)",
        "matches": ("10eros_max_h3_fl2va-nvfp4-hq",),
        "kind": "video",
        "fps": 24.0,
        "steps": 20,
        "size_snap": 16,
        "size_grid": 32,          # an even latent grid (16x VAE, 2x2 patches): sizes are served ROUNDED UP to multiples of 32, as the core route does (CORE_SIZE_SNAP); see served_size
        "frame_formula": (17, 5),  # frames = 17n + 5
        "files": {
            "transformer": "10Eros_Max_H3_FL2VA-NVFP4-HQ.safetensors",
            "veda_predictor": "minimax_h3/minimax_h3_t2va_veda_predictor_int8_convrot.safetensors",
            "text_encoder": "Qwen3-VL-32B-Instruct/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
            "video_vae": "minimax_h3/minimax_h3_video_vae_int8_convrot.safetensors",
            "audio_vae": "MiniMax-H3-audio_vae_fp32.safetensors",
            "latent_upscaler": "minimax_h3/minimax_h3_latent_upscaler_3d_bf16.safetensors",
        },
        "gen_defaults": {"shift": 12.0, "solver": "euler", "guide_scale": 1.0, "guide_phases": 1},
        "model_type": "minimax_h3_fl2va_eros_nvfp4",
        "audio_sample_rate": 32000,
        "features": {"prompt_enhancer": "ready", "rgba": "none", "inpaint": "none"},
    },
    "h3_fl2va": {
        "label": "MiniMax H3 FL2VA 33B (int8 ConvRot)",
        "matches": ("minimax-h3-fl2va_int8_convrot",),
        "kind": "video",
        "fps": 24.0,
        "steps": 20,
        "size_snap": 16,
        "size_grid": 32,          # an even latent grid (16x VAE, 2x2 patches): sizes are served ROUNDED UP to multiples of 32, as the core route does (CORE_SIZE_SNAP); see served_size
        "frame_formula": (17, 5),
        "files": {
            "transformer": "MiniMax-H3-FL2VA_int8_convrot.safetensors",
            "veda_predictor": "minimax_h3/minimax_h3_t2va_veda_predictor_int8_convrot.safetensors",
            # the layer50 bf16/int8 encoders are not on this install; the nvfp4_awq
            # encoder (the Eros pairing) serves both H3 variants
            "text_encoder": "Qwen3-VL-32B-Instruct/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
            "video_vae": "minimax_h3/minimax_h3_video_vae_int8_convrot.safetensors",
            "audio_vae": "MiniMax-H3-audio_vae_fp32.safetensors",
            "latent_upscaler": "minimax_h3/minimax_h3_latent_upscaler_3d_bf16.safetensors",
        },
        "gen_defaults": {"shift": 12.0, "solver": "euler", "guide_scale": 1.0, "guide_phases": 1},
        "model_type": "minimax_h3_fl2va",
        "audio_sample_rate": 32000,
        "features": {"prompt_enhancer": "ready", "rgba": "none", "inpaint": "none"},
    },
    "ltx25_uncensored": {
        "label": "LTX-Video 2.5 Extreme Uncensored Turbo v1.1 22B (Q6_K)",
        "matches": ("ltx25_uncensored_v1.1-q6_k", "ltx25_uncensored"),
        "kind": "video",
        "fps": 24.0,
        "steps": 8,
        "size_snap": 32,
        "frame_formula": (8, 1),
        "frame_min": 17,
        "files": {
            "transformer": "ltx25_uncensored_v1.1-Q6_K.gguf",
            # the uncensored checkpoint is a distilled pipeline (reference recipe preloads
            # ltx2_25_22B_distilled), so its companion VAE is the standard one the engine's own
            # ltx2_25_22B arch spec names - not the optional NAD diffusion decoder, which is a
            # user-selectable system config (ltx2_handler "NAD Diffusion Decoder") and is not
            # part of a default distilled load
            "video_vae": "ltx-2.5-22b_video_vae_bf16.safetensors",
            "audio_vae": "ltx-2.5-22b_audio_vae_bf16.safetensors",
            "vocoder": "ltx-2.5-22b_vocoder_bf16.safetensors",
            "text_embedding_projection": "ltx-2.5-22b_text_embedding_projection_bf16.safetensors",
            "video_connector": "ltx-2.5-22b_video_embeddings_connector_int8_convrot.safetensors",
            "audio_connector": "ltx-2.5-22b_audio_embeddings_connector_int8_convrot.safetensors",
            "spatial_upscaler": "ltx-2.5-spatial-upscaler-x2-1.0_bf16.safetensors",
            "temporal_upscaler": "ltx-2.5-temporal-upscaler-x2-1.0_bf16.safetensors",
            "text_encoder": "gemma4-12b-ltx-v1/gemma4-12b-ltx-v1_int8_convrot.safetensors",
        },
        "gen_defaults": {"solver": "distilled_8_steps_ancestral", "guide_scale": 1.0,
                         "guide_phases": 2, "alt_guide_scale": 1.0, "alt_scale": 0.0},
        "audio_sample_rate": 48000,
        "features": {"prompt_enhancer": "ready", "rgba": "none", "inpaint": "none"},
    },
    "ltx23_uncensored": {
        "label": "LTX-Video 2.3 22B Uncensored v1.4 22B (Q6_K)",
        "matches": ("ltxv23_uncensored_v1.4_q6_k", "ltxv23_uncensored"),
        "kind": "video",
        "fps": 24.0,
        "steps": 8,
        "size_snap": 32,
        "frame_formula": (8, 1),
        "frame_min": 17,
        "files": {
            "transformer": "ltxv23_uncensored_v1.4_Q6_K.gguf",
            "spatial_upscaler": "ltx-2.3-spatial-upscaler-x2-1.1.safetensors",
            "temporal_upscaler": "ltx-2.3-temporal-upscaler-x2-1.0.safetensors",
            "video_vae": "ltx-2.3-22b_PrunaAI_vae.safetensors",
            "audio_vae": "ltx-2.3-22b_audio_vae.safetensors",
            "vocoder": "ltx-2.3-22b_vocoder.safetensors",
            "text_embedding_projection": "ltx-2.3-22b_text_embedding_projection.safetensors",
            "text_connector": "ltx-2.3-22b_embeddings_connector.safetensors",
            "text_encoder": "gemma-3-12b-it-qat-q4_0-unquantized/gemma-3-12b-it-qat-q4_0-unquantized_quanto_bf16_int8.safetensors",
        },
        "gen_defaults": {"solver": "distilled_8_steps_ancestral", "guide_scale": 1.0,
                         "guide_phases": 2, "alt_guide_scale": 1.0, "alt_scale": 0.0},
        "audio_sample_rate": 48000,
        "features": {"prompt_enhancer": "ready", "rgba": "none", "inpaint": "none"},
    },
    "h3_fasth3_omni": {
        "label": "MiniMax H3 FastH3 Omni 8-Step 20B (int8 ConvRot)",
        "matches": ("fasth3-omni-8-step-v1-pruned_rank8_int8_convrot", "fasth3_omni", "minimax_h3_fasth3_omni"),
        "kind": "video",
        "fps": 24.0,
        "steps": 8,
        "size_snap": 16,
        "size_grid": 32,          # an even latent grid (16x VAE, 2x2 patches): sizes are served ROUNDED UP to multiples of 32, as the core route does (CORE_SIZE_SNAP); see served_size
        "frame_formula": (17, 5),
        "files": {
            "transformer": "FastH3-Omni-8-Step-V1-pruned_rank8_int8_convrot.safetensors",
            # FastH3 Omni is a VSA student (Lead directive 2026-10-29 19:30): it ships
            # NO veda predictor bundle - VSA attends through its own kernels
            # (vsa_sparse_rdna3), so a predictor lookup here would be a wrong-model load
            "text_encoder": "Qwen3-VL-32B-Instruct/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
            "video_vae": "minimax_h3/minimax_h3_video_vae_int8_convrot.safetensors",
            "audio_vae": "MiniMax-H3-audio_vae_fp32.safetensors",
            "latent_upscaler": "minimax_h3/minimax_h3_latent_upscaler_3d_bf16.safetensors",
        },
        "gen_defaults": {"shift": 12.0, "audio_shift": 3.0, "solver": "euler",
                         "guide_scale": 1.0, "guide_phases": 1},
        "model_type": "minimax_h3_ref2va_pruned",
        "audio_sample_rate": 32000,
        "features": {"prompt_enhancer": "ready", "rgba": "none", "inpaint": "none"},
    },
    "h3_fasth3_omni_w4a8": {
        "label": "MiniMax H3 FastH3 Omni 8-Step 20B (W4A8 mixed)",
        "matches": ("fasth3-omni-8-step-v1-pruned_rank8_w4a8_mixed", "fasth3_omni_w4a8", "h3_fasth3_omni_w4a8"),
        "kind": "video",
        "fps": 24.0,
        "steps": 8,
        "size_snap": 16,
        "frame_formula": (17, 5),
        "files": {
            "transformer": "FastH3-Omni-8-Step-V1-pruned_rank8_w4a8_mixed.safetensors",
            "text_encoder": "Qwen3-VL-32B-Instruct/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
            "video_vae": "minimax_h3/minimax_h3_video_vae_int8_convrot.safetensors",
            "audio_vae": "MiniMax-H3-audio_vae_fp32.safetensors",
            "latent_upscaler": "minimax_h3/minimax_h3_latent_upscaler_3d_bf16.safetensors",
        },
        "gen_defaults": {"shift": 12.0, "audio_shift": 3.0, "solver": "euler",
                         "guide_scale": 1.0, "guide_phases": 1},
        "model_type": "minimax_h3_ref2va_pruned",
        "audio_sample_rate": 32000,
        "features": {"prompt_enhancer": "ready", "rgba": "none", "inpaint": "none"},
    },
    "ph3_image": {
        "label": "P-H3 Image (W4A16, 8 steps)",
        "matches": ("p-h3-image_w4a16", "ph3_image", "p-h3-image"),
        "kind": "image",
        "fps": 24.0,
        "steps": 8,
        "size_snap": 32,
        "frame_formula": (1, 0),
        "files": {
            "transformer": "ph3_image/p-h3-image_w4a16.safetensors",
            "text_encoder": "ph3_image/p-h3-image_text_encoder_int8_convrot.safetensors",
            "video_vae": "ph3_image/p-h3-image_vae_int8_convrot.safetensors",
            "audio_vae": "MiniMax-H3-audio_vae_fp32.safetensors",
        },
        "gen_defaults": {"shift": 1.0, "audio_shift": 1.0, "solver": "euler",
                         "guide_scale": 1.0, "guide_phases": 1},
        "model_type": "minimax_h3_fl2va_pruned",
        "audio_sample_rate": 32000,
        "features": {"prompt_enhancer": "none", "rgba": "none", "inpaint": "none"},
    },
    "minimax_h3_image": {
        "label": "MiniMax H3 Image (W4A4, 6 steps)",
        "matches": ("minimax_h3_image_pruned_convrot_w4a4",),
        "kind": "image",
        "fps": 24.0,
        "steps": 6,
        "size_snap": 32,
        "frame_formula": (1, 0),
        "files": {
            "transformer": "ph3_image_w4a4/minimax_h3_image_pruned_convrot_w4a4.safetensors",
            "text_encoder": "ph3_image/p-h3-image_text_encoder_int8_convrot.safetensors",
            "video_vae": "minimax_h3_image/minimax_h3_image_vae_fp16.safetensors",
        },
        "gen_defaults": {"shift": 1.0, "solver": "euler", "guide_scale": 1.0, "guide_phases": 1},
        "model_type": "minimax_h3_image",
        "features": {"prompt_enhancer": "none", "rgba": "none", "inpaint": "none"},
    },
    "minimax_h3_image_hybrid": {
        "label": "MiniMax H3 Image (int8/W4A8 hybrid, 6 steps)",
        "matches": ("minimax_h3_image_pruned_int8_w4a8_hybrid",),
        "kind": "image",
        "fps": 24.0,
        "steps": 6,
        "size_snap": 32,
        "frame_formula": (1, 0),
        "files": {
            "transformer": "minimax_h3_image_hybrid/minimax_h3_image_pruned_int8_w4a8_hybrid.safetensors",
            "text_encoder": "ph3_image/p-h3-image_text_encoder_int8_convrot.safetensors",
            "video_vae": "minimax_h3_image/minimax_h3_image_vae_fp16.safetensors",
        },
        "gen_defaults": {"shift": 1.0, "solver": "euler", "guide_scale": 1.0, "guide_phases": 1},
        "model_type": "minimax_h3_image",
        "features": {"prompt_enhancer": "none", "rgba": "none", "inpaint": "none"},
    },
    "qwen21_noctq": {
        "label": "Qwen Image 2.1 Noct-Q 7B (int8 ConvRot, 25 steps)",
        "matches": ("noctq_v4_int8_convrot", "qwen_image_21_7b_noctq"),
        "kind": "image",
        "fps": 0.0,
        "steps": 25,
        "size_snap": 32,
        "frame_formula": None,
        "files": {
            "transformer": "NoctQ_V4_int8_convrot.safetensors",
            # the 8B encoder like every Qwen Image 2.1 family: qwen21_handler.load_model reads the 8B config and asks for the 8B vision
            # file when the encoder file carries no 'visual.' keys, which the text-only 4B file (Krea's encoder) never does (Z-432)
            "text_encoder": QWEN21_ENCODER,
        },
        "gen_defaults": {"solver": "default", "guide_scale": 3.0},
        "features": {"prompt_enhancer": "ready", "rgba": "ready", "inpaint": "ready"},
    },
    "ltx25_distilled": {
        "label": "LTX-Video 2.5 Distilled 22B (int8 ConvRot)",
        "matches": ("ltx-2.5-22b-distilled_diffusion_model_int8_convrot",),
        "kind": "video",
        "fps": 24.0,
        "steps": 8,               # distilled: locked 8-step schedule (stage1 8 + stage2 4 sigmas)
        "size_snap": 32,
        "frame_formula": (8, 1),  # frames = 8k + 1, minimum 17 (the 2.x latent grid)
        "frame_min": 17,
        "files": {
            "transformer": "ltx-2.5-22b-distilled_diffusion_model_int8_convrot.safetensors",
            "video_vae": "ltx-2.5-22b_video_vae_bf16.safetensors",
            "audio_vae": "ltx-2.5-22b_audio_vae_bf16.safetensors",
            "vocoder": "ltx-2.5-22b_vocoder_bf16.safetensors",
            "text_embedding_projection": "ltx-2.5-22b_text_embedding_projection_bf16.safetensors",
            "video_connector": "ltx-2.5-22b_video_embeddings_connector_int8_convrot.safetensors",
            "audio_connector": "ltx-2.5-22b_audio_embeddings_connector_int8_convrot.safetensors",
            "spatial_upscaler": "ltx-2.5-spatial-upscaler-x2-1.0_bf16.safetensors",
            "temporal_upscaler": "ltx-2.5-temporal-upscaler-x2-1.0_bf16.safetensors",
            # int8 ConvRot gemma: its linears run on the int8 kernels chosen in _configure_kernels;
            # the dtype guards installed in _load_ltx cover any fp32 that still reaches the connectors
            "text_encoder": "gemma4-12b-ltx-v1/gemma4-12b-ltx-v1_int8_convrot.safetensors",
        },
        "gen_defaults": {"solver": "distilled_8_steps_ancestral", "guide_scale": 1.0,
                         "guide_phases": 2, "alt_guide_scale": 1.0, "alt_scale": 0.0},
        "audio_sample_rate": 48000,
        "features": {"prompt_enhancer": "ready", "rgba": "none", "inpaint": "none"},
    },
    "ltx23_distilled": {
        "label": "LTX-Video 2.3 Distilled 1.1 22B (quanto int8)",
        "matches": ("ltx-2.3-22b-distilled-1.1", "ltx-2.3-22b-distilled_diffusion_model"),
        "kind": "video",
        "fps": 24.0,
        "steps": 8,
        "size_snap": 32,
        "frame_formula": (8, 1),
        "frame_min": 17,
        "files": {
            "transformer": "ltx-2.3-22b-distilled-1.1_diffusion_model_quanto_bf16_int8.safetensors",
            # LTX-2.3 has its own latent upscalers; without them the loader falls back to the LTX-2.0 file
            "spatial_upscaler": "ltx-2.3-spatial-upscaler-x2-1.1.safetensors",
            "temporal_upscaler": "ltx-2.3-temporal-upscaler-x2-1.0.safetensors",
            "video_vae": "ltx-2.3-22b_vae.safetensors",
            "audio_vae": "ltx-2.3-22b_audio_vae.safetensors",
            "vocoder": "ltx-2.3-22b_vocoder.safetensors",
            "text_embedding_projection": "ltx-2.3-22b_text_embedding_projection.safetensors",
            "text_connector": "ltx-2.3-22b_embeddings_connector.safetensors",
            # the int8 quanto encoder (12.3 GB) is the engine's own default; the unquantized file is
            # 22.7 GB and, next to an 18 GB transformer, would not leave room in host RAM under Profile 4
            "text_encoder": "gemma-3-12b-it-qat-q4_0-unquantized/gemma-3-12b-it-qat-q4_0-unquantized_quanto_bf16_int8.safetensors",
        },
        "gen_defaults": {"solver": "distilled_8_steps_ancestral", "guide_scale": 1.0,
                         "guide_phases": 2, "alt_guide_scale": 1.0, "alt_scale": 0.0},
        "audio_sample_rate": 48000,
        "features": {"prompt_enhancer": "ready", "rgba": "none", "inpaint": "none"},
    },
    "sulphur": {
        "label": "Sulphur-2 Dev 22B (fp8 mixed, LTX-2.3 two-stage)",
        "matches": ("sulphur_dev_fp8mixed",),
        "kind": "video",
        "fps": 24.0,
        "steps": 30,              # dev two-stage schedule
        "size_snap": 32,
        "frame_formula": (8, 1),
        "frame_min": 17,
        "files": {
            "transformer": "sulphur_dev_fp8mixed.safetensors",
            # Sulphur-2 is an LTX-2.3 finetune: same latent upscalers as 2.3
            "spatial_upscaler": "ltx-2.3-spatial-upscaler-x2-1.1.safetensors",
            "temporal_upscaler": "ltx-2.3-temporal-upscaler-x2-1.0.safetensors",
            "video_vae": "ltx-2.3-22b_vae.safetensors",
            "audio_vae": "ltx-2.3-22b_audio_vae.safetensors",
            "vocoder": "ltx-2.3-22b_vocoder.safetensors",
            "text_embedding_projection": "ltx-2.3-22b_text_embedding_projection.safetensors",
            "text_connector": "ltx-2.3-22b_embeddings_connector.safetensors",
            # the int8 quanto encoder (12.3 GB) is the engine's own default; the unquantized file is
            # 22.7 GB and, next to an 18 GB transformer, would not leave room in host RAM under Profile 4
            "text_encoder": "gemma-3-12b-it-qat-q4_0-unquantized/gemma-3-12b-it-qat-q4_0-unquantized_quanto_bf16_int8.safetensors",
        },
        "gen_defaults": {"solver": "euler", "guide_scale": 4.0, "guide_phases": 1},
        "audio_sample_rate": 48000,
        "features": {"prompt_enhancer": "ready", "rgba": "none", "inpaint": "none"},
    },
    "krea_noct": {
        "label": "Krea 2 Turbo (Noct V4 int8 ConvRot)",
        "matches": ("kreanoct_v4_int8_convrot", "krea2_noct_uncensored_v4", "krea2_turbo"),
        "kind": "image",
        "fps": 0.0,
        "steps": 8,
        "size_snap": 32,
        "frame_formula": None,
        "files": {
            "transformer": "KreaNoct_V4_int8_convrot.safetensors",
            "text_encoder": "Qwen3-VL-4B-Instruct/Qwen3-VL-4B-Instruct_quanto_bf16_int8.safetensors",
        },
        "gen_defaults": {"guide_scale": 1.0},
        # the reference pipeline reads the variant (turbo / raw) from the base model type and the
        # checkpoint's own defaults file carries the rest
        "defaults": "krea2_noct_uncensored_v4",
        "model_type": "krea2_noct_uncensored_v4",
        "base_model_type": "krea2_turbo",
        # Prompt+ rewriter wired via shared prompt enhancer
        "features": {"prompt_enhancer": "ready", "rgba": "none", "inpaint": "pending"},
    },
    # Krea 2 Turbo and RAW: the vendor checkpoints the Noct merge is built on. Same SingleStreamDiT, same
    # Qwen3-VL-4B encoder, same VAE; what differs is the schedule (Turbo: 8 steps, CFG 1; RAW: 52 steps,
    # CFG 3.5) and that RAW is undistilled, so it takes a negative prompt seriously. The weights are
    # fetched from the vendor release into ckpts/krea/ (see the README there); until they are on disk the
    # catalogue does not list them, because it lists what is in the weight store.
    "krea2_turbo": {
        "label": "Krea 2 Turbo (quanto int8, 8 steps)",
        "matches": ("krea2turbo_quanto_bf16_int8", "krea2turbo_bf16"),
        "kind": "image",
        "fps": 0.0,
        "steps": 8,
        "size_snap": 32,
        "frame_formula": None,
        "files": {
            "transformer": "Krea2Turbo_quanto_bf16_int8.safetensors",
            "text_encoder": "Qwen3-VL-4B-Instruct/Qwen3-VL-4B-Instruct_quanto_bf16_int8.safetensors",
        },
        "gen_defaults": {"guide_scale": 1.0},
        "defaults": "krea2_turbo",
        "model_type": "krea2_turbo",
        "base_model_type": "krea2_turbo",
        "features": {"prompt_enhancer": "ready", "rgba": "none", "inpaint": "pending"},
    },
    "krea2_raw": {
        "label": "Krea 2 RAW (quanto int8, CFG base)",
        "matches": ("krea2raw_quanto_bf16_int8", "krea2raw_bf16"),
        "kind": "image",
        "fps": 0.0,
        "steps": 52,
        "size_snap": 32,
        "frame_formula": None,
        "files": {
            "transformer": "Krea2Raw_quanto_bf16_int8.safetensors",
            "text_encoder": "Qwen3-VL-4B-Instruct/Qwen3-VL-4B-Instruct_quanto_bf16_int8.safetensors",
        },
        "gen_defaults": {"guide_scale": 3.5},
        "defaults": "krea2_raw",
        "model_type": "krea2_raw",
        "base_model_type": "krea2_raw",
        "features": {"prompt_enhancer": "ready", "rgba": "none", "inpaint": "pending"},
    },
    # Qwen Image 2.1: one 7B transformer in two checkpoints (the 8-step distilled one and the 40-step base),
    # a shared Qwen3-VL-8B text encoder and a 64-channel VAE that can decode an alpha channel.
    "qwen21_turbo": {
        "label": "Qwen Image 2.1 Turbo 7B (int8 ConvRot, 8 steps)",
        "matches": ("qwen-image-2.1-turbo-int8-convrot",),
        "kind": "image",
        "fps": 0.0,
        "steps": 8,
        "size_snap": 32,
        "frame_formula": None,
        "files": {
            "transformer": "qwen-image-2.1-turbo-int8-convrot.safetensors",
            "text_encoder": QWEN21_ENCODER,
        },
        "gen_defaults": {"solver": "qwen21_turbo", "guide_scale": 1.0},
        "features": {"prompt_enhancer": "ready", "rgba": "ready", "inpaint": "ready"},
    },
    "qwen21_base": {
        "label": "Qwen Image 2.1 7B (int8 ConvRot, 40 steps)",
        "matches": ("qwen_image_21_7b_int8_convrot",),
        "kind": "image",
        "fps": 0.0,
        "steps": 40,
        "size_snap": 32,
        "frame_formula": None,
        "files": {
            "transformer": "qwen_image_21_7B_int8_convrot.safetensors",
            "text_encoder": QWEN21_ENCODER,
        },
        "gen_defaults": {"solver": "default", "guide_scale": 4.0},
        "features": {"prompt_enhancer": "ready", "rgba": "ready", "inpaint": "ready"},
    },
}


# Z-380: the samplers a family's legacy pipeline can be asked for, as (value, label) in the order the Studio lists them, the family's own
# first. The values and labels are the engine handlers' own `sample_solvers` rows (minimax_h3_handler.py, wan_handler.py, qwen21_handler.py).
# A name is listed only where the pipeline runs it from this call path at the request's own step count, with no companion adapter or profile.
# Left out, each for its reason: LTX (a distilled checkpoint's sampler is fixed, and a dev checkpoint's res2s and distilled_8_steps run with
# the distilled adapter the engine's own loader attaches, ltx2.py 1324 to 1347, which this worker does not attach); FastH3, Ref2VA and the other
# fixed-schedule H3 files (Euler only); Wan's causvid and lcm (a distillation adapter's recipe); Qwen's qwen21_turbo, viggle_v02 and pruna
# (fixed 8 or 4 to 6 step schedules) and both Turbo checkpoints (their own schedule: the engine calls every other sampler there an experiment).
# A family with fewer than two names offers no choice: it publishes no list and the gateway refuses a name for it.
_H3_SOLVERS = (("euler", "Euler"), ("res_multistep", "RES Multistep"), ("ralston_2s", "Ralston 2S (~2x slower)"))
FAMILY_SOLVERS: dict[str, tuple[tuple[str, str], ...]] = {
    "wan22": (("unipc", "unipc"), ("euler", "euler"), ("dpm++", "dpm++")),
    "h3_fl2va": _H3_SOLVERS, "h3_eros": _H3_SOLVERS,
    "qwen21_base": (("default", "FlowMatch Euler"), ("dpm++_karras", "DPM++ 2M Karras"), ("dpm++", "DPM++ 2M"), ("unipc", "UniPC")),
    "qwen21_noctq": (("default", "FlowMatch Euler"), ("dpm++_karras", "DPM++ 2M Karras"), ("dpm++", "DPM++ 2M"), ("unipc", "UniPC")),
}


def solver_choices(family: str) -> list[dict]:
    """Z-380: the samplers the Studio may offer for a family on the legacy route, as ``{"value", "label"}`` rows; ``[]`` when the
    family has fewer than two (nothing to choose). The catalogue publishes this as ``defaults.solvers`` and the gateway checks a
    request's ``solver`` against it. Torch-free, like the catalogue."""
    names = FAMILY_SOLVERS.get(family, ())
    return [{"value": value, "label": label} for value, label in names] if len(names) >= 2 else []


# The three Krea 2 checkpoints share one pipeline class, one loader and one interrupt flag:
# the Noct V4 merge, the distilled Turbo and the undistilled RAW.
KREA_FAMILIES = ("krea_noct", "krea2_turbo", "krea2_raw")


# Composer capabilities per checkpoint, read by the UI from GET /api/v1/models:#   "ready"   the gateway can run it now
#   "pending" the model supports it but the engine integration is not wired yet (control shown disabled)
#   "none"    the model has no such feature (control hidden)
# "inpaint" is a masked repaint of a picture (mask_png + base_image_url, see app/inpaint.py): "ready" means
# generate() has a masked call for the family, and the gateway refuses a mask for any family without it.
_FEATURES_NONE = {"prompt_enhancer": "none", "rgba": "none", "inpaint": "none"}

# Checkpoint folders (first path segment under ckpts/) holding image models that have no runnable
# family yet. They still classify as image models so the Composer offers the still-image controls.
FOLDER_HINTS = {
    "qwen_2_1": {"kind": "image", "label": "Qwen Image 2.1",
                 "features": {"prompt_enhancer": "pending", "rgba": "pending", "inpaint": "pending"}},
}


def family_features(family: str) -> dict:
    """Composer capability map of a family: every feature of ``_FEATURES_NONE`` with its state.

    Prompt+ is the model-agnostic prompt rewrite (``_prompt_plus_stage`` accepts every family in
    ``PROMPT_PLUS_FAMILIES``), so it is offered on every render target - including the still-image
    H3 families, whose per-family spec previously said "none" and hid the control in the Studio."""
    features = {**_FEATURES_NONE, **FAMILY_SPECS[family].get("features", {})}
    features["prompt_enhancer"] = "ready"
    return features


# The FastH3 Omni student in each of its files: the int8 ConvRot one and the W4A8 one (same architecture, same PDD heads, same VSA attention, same sampler).
FASTH3_FAMILIES = ("h3_fasth3_omni", "h3_fasth3_omni_w4a8")
# The Ref2VA model (pruned) in each of its files: the int8 ConvRot one and the W4A8 one. The reference handler builds it reference_mode=True (not PDD, not VSA).
REF2VA_FAMILIES = ("h3_ref2va", "h3_ref2va_w4a8")
# The families whose hybrid handoff (the Qwen3-VL text encoder, the token tags, the noise tape, the post-stage) h3_hybrid stages: every MiniMax H3 family the core runs
# (the int8 Ref2VA file is the worker's only: it is the legacy anchor of the W4A8 one, and has no native pipeline).
H3_HYBRID_STAGE_FAMILIES = ("h3_fl2va", "h3_eros", "h3_fasth3_omni", "h3_fl2va_w4a8", "h3_fasth3_omni_w4a8", "h3_ref2va_w4a8")


def resolve_family(model_id: str) -> str | None:
    # Order-independent (Z-698): a family's token can sit inside another family's key (the int8 bare token "fasth3_omni" is inside
    # "h3_fasth3_omni_w4a8"), so the answer is the family whose matching token is the LONGEST one the id contains; a tie goes to the
    # smaller key. The ids are lowered here; a mixed-case token ("..._14B_high") never matched and still does not.
    low = (model_id or "").lower()
    best_key, best_len = None, -1
    for key, spec in FAMILY_SPECS.items():
        for token in spec["matches"]:
            token_low = token.lower()
            if token_low in low and (len(token_low) > best_len
                                     or (len(token_low) == best_len and key < best_key)):
                best_key, best_len = key, len(token_low)
    return best_key


def _family_presets(family: str) -> list[str]:
    """The Studio's preset choices a family publishes (Z-187/D4): quality always exists
    (the base recipe), fast only when a server-side recipe is defined."""
    from . import studio_presets
    return studio_presets.presets_for(family)


def _family_fast_steps(family: str) -> int | None:
    """The step count Fast applies where a request carries none (``studio_presets.FAMILY_PRESETS``), or None where the family has
    no Fast recipe or the recipe leaves the count alone. The Studio's Steps row prints it, so a Fast run reads the number it uses."""
    from . import studio_presets
    steps = (studio_presets.FAMILY_PRESETS.get(family) or {}).get("fast", {}).get("steps")
    return int(steps) if steps else None


def family_catalog() -> list[dict]:
    return [{"family": key, "label": spec["label"], "kind": spec["kind"],
             "fps": spec["fps"], "steps": spec["steps"], "files": spec["files"],
             # Z-184/D5: the family's own recipe beside the step count, so the Studio can
             # display what a "no opinion" run (steps/cfg sent as 0, both routes already
             # honour that as "the family's own") will actually apply. A knob the family
             # does not have stays absent; attention always answers (the family auto or
             # the platform's). Torch-free: the gateway serves this directly.
             "presets": _family_presets(key),
             # the count Fast applies where the request has none, beside the list of modes it belongs to (absent recipe: null)
             "fast_steps": _family_fast_steps(key),
             "defaults": {"steps": spec["steps"],
                          **({"cfg": gen["guide_scale"]} if gen.get("guide_scale") is not None else {}),
                          **({"solver": gen["solver"]} if gen.get("solver") else {}),
                          **({"solvers": solvers} if solvers else {}),
                          **({"shift": gen["shift"]} if gen.get("shift") is not None else {}),
                          "attention": config.attention_for(key)},
             # Z-272/Z-273: the core's geometry grid for this family, in pixels a side
             # (`CORE_SIZE_SNAP`). On a core-served route `dispatch_generate` rounds each side
             # UP to it before any pre-stage encode runs, so a Studio preset that is off the
             # grid is served a size it did not ask for (Z-273's 3-of-5 LTX presets).
             # Publishing it on the family row keeps the Studio from hardcoding the table as
             # a second source of truth (WorkBuddy's Z-273 open ask): the deck can warn BEFORE
             # the render, with the same number the dispatch applies. ``None`` means the
             # gateway applies no core geometry rule to this family - the size is left to the
             # core's own refusal, and no warning is owed. This is the gateway's rule for the
             # family, not a claim that the family is production-promoted: Z-253's cell raises
             # its own route on its own receipts.
             "geometry_multiple": CORE_SIZE_SNAP.get(key),
             # Z-193: TeaCache as a per-family capability. Measured (2026-10-31): the
             # field travels (messages.py tag 12 "B", ipc_messages.cpp:199/:235) and both
             # engines ignore it - the core's ipc_engine.cpp has no consumer and the
             # legacy generate() never reads job["teacache"] - so the honest value is
             # "none" for every family. "native" arrives for the core-routed families
             # (ltx25_distilled, ltx25_uncensored, h3_fl2va, h3_fasth3_omni) on the commit
             # where the core implements a step cache; until then "native" here would
             # promise what no route applies.
             # Z-642: the legacy H3 path builds the first-block cache for 10Eros (h3_eros) and nothing else
             # (_apply_step_cache sets transformer.cache from the job), so that family publishes first_block; the
             # others stay none. Spectrum is not built on this path, so it is not published.
             "features": {"step_cache": "first_block" if key == "h3_eros" else "none"}}
            for key, spec in FAMILY_SPECS.items()
            for gen in [spec.get("gen_defaults") or {}]
            for solvers in [solver_choices(key)]]


# What a file under ckpts/ is to the engine (GET /api/v1/models -> role):
#   "checkpoint"  the main weights of a family that has a loader: what a render really runs on
#   "raw"         every other file: text encoders, vocoders, segmenters, adapters, the second expert of
#                 a pair, models that have no pipeline yet. The Composer lists these only on request.
ROLE_CHECKPOINT = "checkpoint"
ROLE_RAW = "raw"
ROLE_LORA = "lora"


def _main_checkpoint(key: str) -> str:
    """Lower-cased stem of the weights file a family loads as its transformer. Wan 2.2 splits it into a
    high-noise and a low-noise expert; the high one stands for the pair (both load whichever is picked)."""
    files = FAMILY_SPECS[key]["files"]
    return Path(files.get("transformer") or files.get("high") or "").stem.lower()


def _family_checkpoint_stems(key: str) -> set[str]:
    """Lower-cased stems of EVERY weights file the family loads as its transformer (Z-844, NW-2):
    Wan 2.2's low-noise expert loads on every job beside the high one - it is a checkpoint of the
    family, not a raw file - and a family whose files name one transformer has the one-member set
    _main_checkpoint always answered."""
    files = FAMILY_SPECS[key]["files"]
    return {Path(files[which]).stem.lower() for which in ("transformer", "high", "low") if files.get(which)}


def main_checkpoint_file(key: str) -> str:
    """File name of the weights a family loads as its transformer (Wan 2.2: its high-noise expert): what the catalogue needs
    on disk before the family can render."""
    files = FAMILY_SPECS[key]["files"]
    return Path(files.get("transformer") or files.get("high") or "").name


def describe_model(model_id: str, folder: str) -> dict:
    """Catalogue facts for one checkpoint (torch-free: the gateway calls this while listing models).

    ``kind`` is "image" / "video" (None when the engine does not know the checkpoint), ``runnable`` says
    whether a loader exists for it, ``role`` says whether it is a checkpoint to render with or a raw file
    (see ``ROLE_CHECKPOINT``), ``features`` is the Composer capability map described above, ``clip`` is the
    frame grid and rate of a video family (see ``clip_spec``; None for everything else), and ``route`` is
    where a job for it runs today (native core or the supervised Python worker) with the reason (plan
    section 3.4: the health and model endpoints expose the route and reason).
    """
    if folder in ("loras", "lora"):
        return {"kind": "lora", "engine_family": None, "runnable": True, "role": ROLE_LORA,
                "features": dict(_FEATURES_NONE), "clip": None, "route": None}
    key = resolve_family(model_id)
    if key is not None:
        spec = FAMILY_SPECS[key]
        route = _route_summary(key)
        # Worker-retired families have no loader; they are still runnable on a native route.
        # Read the manifest statically: the effective route above is "legacy" while no core is
        # connected, which must not make a promoted family look unrunnable in the catalogue.
        from .ipc import routing as _routing
        native_route = any(r.get("family") == key and r.get("mode") == "native"
                           for r in _routing.load_manifest().get("routes", []))
        runnable = key in _LOADERS or native_route
        # a family claims several files (both Wan experts, an older LTX distil), but its loader reads
        # one set of weights whichever is picked: every transformer-side file of the family is a
        # checkpoint of it (Z-844: the Wan low expert is not a raw file), and a variant the family's
        # own files do not name (ph3's bf16 / pruna exports beside its w4a16) stays raw - honest,
        # because no loader reads those bytes
        main = runnable and model_id.lower() in _family_checkpoint_stems(key)
        return {"kind": spec["kind"], "engine_family": key, "runnable": runnable,
                "role": ROLE_CHECKPOINT if main else ROLE_RAW,
                "features": family_features(key), "clip": clip_spec(key),
                "route": _route_summary(key),
                # Z-113: per-component provenance from the native manifest (absent when the
                # family has none - older responses omit the key and consumers must cope)
                "components": family_components(key)}
    hint = FOLDER_HINTS.get(folder)
    if hint is not None:
        return {"kind": hint["kind"], "engine_family": None, "runnable": False, "role": ROLE_RAW,
                "features": {**_FEATURES_NONE, **hint["features"]}, "clip": None, "route": None}
    return {"kind": None, "engine_family": None, "runnable": False, "role": ROLE_RAW,
            "features": dict(_FEATURES_NONE), "clip": None, "route": None}


_manifest_cache: dict = {"at": None, "by_family": {}}


def family_manifest(family: str) -> dict | None:
    """The native manifest for an engine family, or None (torch-free, mtime-cached).

    The manifest's own `family` may use the hyphen spelling (ltx2_5_distilled); the
    routing alias table maps both to the canonical key."""
    from .ipc import routing
    manifests_dir = config.WORKSPACE_ROOT / "native" / "manifests"
    try:
        mtimes = sorted(p.stat().st_mtime for p in manifests_dir.glob("*.json"))
        stamp = (mtimes[-1] if mtimes else 0.0, len(mtimes))
    except OSError:
        return None
    if _manifest_cache["at"] != stamp:
        by_family: dict = {}
        for path in sorted(manifests_dir.glob("*.json")):
            try:
                manifest = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            names = manifest.get("family") or path.stem
            for spelling in (names, *_ALIAS_SPELLINGS.get(names, ())):
                key = spelling if spelling in FAMILY_SPECS else resolve_family(spelling)
                if key:
                    by_family[key] = manifest
        _manifest_cache.update({"at": stamp, "by_family": by_family})
    return _manifest_cache["by_family"].get(family)


_ALIAS_SPELLINGS = {"ltx2_5_distilled": ("ltx25_distilled",),
                    "ltx2_3_distilled": ("ltx23_distilled",),
                    "ltx25_distilled": ("ltx2_5_distilled",),
                    "ltx23_distilled": ("ltx2_3_distilled",)}


def family_components(family: str) -> list[dict] | None:
    """Per-component provenance from the family's manifest (None when there is no manifest).

    Each entry: id, file, bytes, tensors, the tensor/binding/config digests the manifest
    declares, and the quant tag derived from the filename the same way the catalogue does."""
    manifest = family_manifest(family)
    if not manifest or not manifest.get("components"):
        return None
    entries = []
    for component in manifest["components"]:
        path = str(component.get("path") or "")
        entries.append({"id": component.get("id") or Path(path).stem,
                        "file": Path(path).name,
                        "bytes": component.get("file_size"),
                        "tensors": component.get("tensor_count"),
                        "tensor_table_sha256": component.get("tensor_table_sha256"),
                        "binding_table_sha256": component.get("binding_table_sha256"),
                        "config_sha256": component.get("config_sha256"),
                        "rule": component.get("rule")})
    return entries


def _route_summary(family: str) -> dict:
    """Route + reason for one family as the catalogue publishes it (torch-free: the routing read is a
    small JSON manifest, and with no core connected every family is a legacy-with-reason route)."""
    from .ipc import route_for, routing
    caps = routing.connected_core_capabilities(timeout_s=0.2)
    hw = None
    try:
        from .. import main as gateway_main
        if hasattr(gateway_main, "state") and gateway_main.state and getattr(gateway_main.state, "hub", None):
            winfo = gateway_main.state.hub.state.get("worker") or {}
            gpu_name = winfo.get("gpu") or ""
            if gpu_name and gpu_name != "unknown":
                hw = {"backend": "rocm" if winfo.get("hip") else "cuda",
                      "device": gpu_name, "gpu": gpu_name,
                      "arch": "gfx1100" if "7900" in gpu_name else ("gfx1201" if "9070" in gpu_name else "")}
    except Exception:
        pass
    return effective_route(route_for(family, family, hardware=hw, core_capabilities=caps).as_dict(), family, caps)


# What the catalogue says about a route is what a job really leaves on the Python worker on the core that is connected now, not what the route table's
# entry was written with. Every H3 and LTX entry was written as "hybrid" (the text encoder, and for H3 the two VAEs, stay on the worker) before the core carried
# those stages; the dispatch drops each component whose stage the core takes (core_h3_text_wanted and the rest below), so a default family runs whole in the core
# and its receipt says "native" - while the page, which read the entry, showed HYBRID on every model (owner msg-54, 2026-11-09). The decision a JOB gets
# (route_for in dispatch_generate) is untouched: it still names the entry's components and the dispatch is what drops them. This reads the same rules.
_HYBRID_PICTURE_ENCODE = "picture_encode"     # display only: the worker's own encode of a first or last picture, for an LTX family whose core has no picture stage


def _hybrid_stage_label(component: str) -> str:
    return f"{component} ({'post' if component in ('video_vae', 'audio_vae') else 'pre'}-stage)"


def effective_route(summary: dict, family: str, core_capabilities: dict | None) -> dict:
    """``summary`` (a route decision as a dict) as the catalogue should tell it: ``native`` when every part of a job of this family runs in the connected
    core, ``hybrid`` with only what still stays on the worker, the entry's own words otherwise.

    An H3 family: the text stage takes a job without a picture and the pictures stage one with a picture (which makes the text as well), so the text
    encoder is off the worker only when both are taken; the decode stage takes the two VAEs. An LTX 2.5 family: the text stage takes the text encoder, and
    a route that takes a first or last picture keeps that picture's encode on the worker unless the core's picture stage is taken. Each stage is asked
    the rule the dispatch asks (default families, ``ZETHUS_*`` words, the core's advertised state), so the badge cannot say what a job will not do. With
    no core connected, or on a route that is not hybrid, the summary comes back as it is."""
    if summary.get("mode") != "hybrid" or not core_capabilities:
        return summary
    left = list(summary.get("hybrid_components") or [HYBRID_TEXT_ENCODER])
    taken: list[str] = []
    if family in H3_CORE_TEXT_FAMILIES:
        text = core_h3_text_wanted(family, None, core_capabilities)
        pictures = core_h3_pictures_wanted(family, {"image_path": "first_frame"}, core_capabilities)
        if text and pictures:
            left = [c for c in left if c != HYBRID_TEXT_ENCODER]
            taken += ["the text", "the pictures"]
        if core_h3_decode_wanted(family, None, core_capabilities):
            left = [c for c in left if c not in ("video_vae", "audio_vae")]
            taken.append("the clip decode")
    elif family.startswith("ltx25"):
        if core_text_wanted(family, tuple(left), core_capabilities):
            left = [c for c in left if c != HYBRID_TEXT_ENCODER]
            taken.append("the text")
            from .ipc import routing
            if summary.get("first_frame") or summary.get("last_frame"):
                if routing.picture_encode_stage(core_capabilities)[0]:
                    taken.append("the pictures")
                else:
                    left.append(_HYBRID_PICTURE_ENCODE)
    if not taken or left == list(summary.get("hybrid_components") or [HYBRID_TEXT_ENCODER]):
        return summary
    reason = str(summary.get("reason") or "")
    cut = reason.rfind(" (hybrid:")
    if cut >= 0 and reason.endswith("on the Python worker)"):
        reason = reason[:cut]
    out = dict(summary)
    if left:
        out["hybrid_components"] = left
        out["reason"] = f"{reason} (hybrid: {', '.join(_hybrid_stage_label(c) for c in left)} stays on the Python worker)"
    else:
        out["mode"] = "native"
        out.pop("hybrid_components", None)
        said = taken[0] if len(taken) == 1 else f"{', '.join(taken[:-1])} and {taken[-1]}"
        out["reason"] = f"{reason} (native: the core runs {said} itself, so no part of a job stays on the Python worker)"
    return out


def _stage_route_record(result) -> dict:
    """Z-677 (Argon msg-570): the LTX stage route a job took, read from the engine's result. ``{"skip_stage_2": bool}``
    when the engine reported it (True is the single-pass route: stage 2 skipped), ``{}`` otherwise (every other family,
    and an engine that does not report it). A reported False is kept, not dropped."""
    if isinstance(result, dict) and "skip_stage_2" in result:
        return {"skip_stage_2": bool(result["skip_stage_2"])}
    return {}


def feature_outcome(family: str, job: dict, gen: dict | None = None) -> dict:
    """What happened to the optional Composer features a job asked for (Prompt+, RGBA).

    A family that implements a feature reports it in its generation result (``rgba_applied``,
    ``prompt_enhancer_applied``, ``prompt_used``, ``notes``). A request nothing honoured is reported back
    with a note instead of being silently dropped.
    """
    gen = gen or {}
    notes = list(gen.get("notes") or [])
    prompt_done, rgba_done = bool(gen.get("prompt_enhancer_applied")), bool(gen.get("rgba_applied"))
    inpaint_done = bool(gen.get("inpaint_applied"))        # a repaint says for itself why Prompt+ and RGBA stayed off
    if job.get("prompt_enhancer") and not prompt_done and not notes:
        notes.append(f"Prompt+ ({job['prompt_enhancer']}) is not available for {family} yet; the original prompt was used")
    if job.get("rgba") and not rgba_done and not inpaint_done:
        notes.append(f"RGBA is not available for {family} yet; the output is opaque")
    outcome = {"prompt_enhancer_applied": prompt_done, "rgba_applied": rgba_done, "inpaint_applied": inpaint_done,
               "loras_applied": gen.get("loras_applied", []),   # Z-114: what the profile attached
               "notes": notes}
    if job.get("loras") and not gen.get("loras_applied"):
        notes.append("the LoRA adapters were not attached by this family's profile; "
                     "the base checkpoint rendered the job")
    if prompt_done:
        outcome.update(prompt_used=gen.get("prompt_used"), prompt_enhancer_seconds=gen.get("prompt_enhancer_seconds"))
    # M458 Z-642 read-back: the first-block cache the job ran with, copied only when the family reports it
    for key in ("step_cache_applied", "step_cache_threshold", "step_cache_skipped_steps",
                "continue_source", "continue_truncate", "continue_source_frames", "continue_prefix_frames",
                "guide_frames_sent", "guide_frames_used", "guide_indices",      # Z-665: the guide cut reaches the receipt
                "loras_passed", "ic_lora_downscale_factor", "ic_lora_phase2_multiplier",   # Z-665 A: what the LTX call was handed
                "reference_removal_count", "reference_cleaned_sha256", "skip_stage_2"):   # Z-671 (msg-568): the FastH3 cleaned pictures; Z-677 (msg-570): the LTX stage route
        if key in gen:
            outcome[key] = gen[key]
    return outcome


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
MAX_LORAS = 3
LORA_STRENGTH_RANGE = (-1.0, 2.0)


def memory_manager_stamp() -> dict:
    """P0-5 (Z-183): which memory manager is loaded and what it computed. Names the
    module file, the version, the transfer mode, the allocator it installed, the
    per-model budgets it applied (MB; 0 = the whole model) and whether the automatic
    VRAM preload is in effect. Worker-side only: importing the engine here is exactly
    what the gateway must never do, so the gateway calls this never."""
    try:
        import mmgp
        from mmgp import allocator, offload
    except Exception as exc:
        return {"loaded": False, "error": f"{type(exc).__name__}: {exc}"}
    stamp: dict = {"loaded": True}
    module_file = getattr(offload, "__file__", "") or ""
    try:
        module_file = str(Path(module_file).relative_to(config.WORKSPACE_ROOT))
    except Exception:
        pass
    stamp["module_file"] = module_file
    stamp["version"] = str(getattr(mmgp, "__version__", "") or "")
    mgr = getattr(offload, "last_offload_obj", None)
    stamp["async_transfers"] = bool(getattr(mgr, "async_transfers", False)) if mgr else None
    stamp["allocator_active"] = getattr(allocator, "active", None)
    stamp["budgets_by_model"] = dict(getattr(mgr, "model_budgets_mb", {}) or {}) if mgr else {}
    stamp["auto_preload_effective"] = mgr is not None and getattr(mgr, "auto_preload", None) is not None
    return stamp


class LoraRefused(ValueError):
    """A LoRA request the engine will not run (the gateway refuses it with 422 before a job)."""


def lora_dir():
    return config.CKPTS_DIR / "loras"


def resolve_loras(entries) -> list[dict]:
    """Validate and resolve a LoRA request to absolute paths inside ``ckpts/loras``.

    Rules (owner msg-007 item Z-031): at most MAX_LORAS adapters, each strength inside
    LORA_STRENGTH_RANGE, each a plain filename that exists in the store - a relative path,
    an absolute path or a traversal is refused by name, never resolved.
    """
    if not entries:
        return []
    if len(entries) > MAX_LORAS:
        raise LoraRefused(f"at most {MAX_LORAS} adapters, got {len(entries)}")
    store = lora_dir()
    resolved = []
    for entry in entries:
        entry = entry or {}
        # the Studio's request uses {id, weight} (studio Z-031); the IPC v1.1 field is
        # {name, strength} (Z-110). Both spellings are accepted here and normalised.
        name = str(entry.get("name") or entry.get("id") or "")
        strength = float(entry.get("strength", entry.get("weight", 0.0)))
        if not name or Path(name).name != name:
            raise LoraRefused(f"{name!r} must be a plain filename inside the LoRA store")
        if not LORA_STRENGTH_RANGE[0] <= strength <= LORA_STRENGTH_RANGE[1]:
            raise LoraRefused(f"{name}: strength {strength} outside "
                              f"[{LORA_STRENGTH_RANGE[0]}, {LORA_STRENGTH_RANGE[1]}]")
        candidates = (
            [store / name, store / f"{name}.safetensors", store / f"{name}.gguf"]
            + [p for p in store.rglob(name)]
            + [p for p in store.rglob(f"{name}.safetensors")]
            + [p for p in store.rglob(f"{name}.gguf")]
        ) if store.is_dir() else []
        hit = next((c for c in candidates if c.is_file()), None)
        if hit is None:
            raise LoraRefused(f"{name}: no such adapter in {store.name}/")
        resolved.append({"name": name, "strength": strength, "path": str(hit)})
    return resolved


# The LoRA set the next legacy load must attach. dispatch_generate (which runs first in
# run_job) records it; PipelineCache.ensure consumes it, because a LoRA set is a load-time
# property of the profile. worker.py needs no change for this to hold.
_pending_loras: list[dict] = []


def set_pending_loras(entries) -> list[dict]:
    """Record the validated LoRA set for the next pipeline load (see the note above)."""
    global _pending_loras
    _pending_loras = resolve_loras(entries)
    return _pending_loras


def pending_loras() -> list[dict]:
    return list(_pending_loras)


def _lora_signature() -> str:
    return ",".join(f"{entry['name']}:{entry['strength']:g}" for entry in _pending_loras)


def _profile_pipe(pipe: dict, loras=None, model_type: str | None = None):
    """The engine's one memory profile: Profile 4 (LowRAM_LowVRAM), exactly as the memory manager ships it.

    Owner rule (MAILBOX msg-004): every family, generation and test runs on Profile 4. Its offload
    layout, weight budgets and layer streaming are the profile's own; nothing here, or anywhere else
    in the engine, tunes them, and ``tools/ops/ci_check.py`` fails the build if something does.

    The single permitted override is ``pinnedMemory=False``. Profile 4 pins the transformer into
    reserved RAM, and on Windows the driver books every pinned host byte as *shared GPU memory* of
    the process (measured: 16.8 GB while the 19 GB transformer was pinned, 165 MB dedicated). The
    shared-memory law and the VRAM guard are judged on that counter, so the blocks stream from
    pageable RAM instead. With nothing pinned and no smart pinning the profile also creates no
    staging ring, so no page-locked host memory exists at all.

    The remaining arguments are plumbing, not profile choices: the checkpoints arrive quantized,
    nothing is compiled and compute runs in bf16. ``loras`` is the job's validated adapter set
    (Z-114): the profile hooks the transformer module(s) and loads the adapters at load time,
    which is why a LoRA change reloads."""
    import torch
    offload = prepare_environment()["offload"]
    lora_entries = list(loras or [])
    lora_targets = [name for name in ("transformer", "transformer2") if name in pipe]
    hook_targets = lora_targets if (lora_entries and lora_targets) else None
    profile = offload.profile(pipe, profile_no=config.MEMORY_PROFILE, pinnedMemory=False,
                              quantizeTransformer=False, compile=False, loras=hook_targets,
                              convertWeightsFloatTo=torch.bfloat16)
    if hook_targets:
        lora_paths = [entry["path"] for entry in lora_entries]
        lora_multi = [float(entry["strength"]) for entry in lora_entries]
        resolved_model_type = model_type or ""
        for target in hook_targets:
            model = pipe[target]
            split_map = getattr(model, "split_linear_modules_map", None)
            preprocess_fn = (
                (lambda sd, m=model, mt=resolved_model_type: m.preprocess_loras(mt, sd))
                if hasattr(model, "preprocess_loras")
                else None
            )
            loaded = offload.load_loras_into_model(
                model,
                lora_paths,
                lora_multi=lora_multi,
                activate_all_loras=True,
                split_linear_modules_map=split_map,
                preprocess_sd=preprocess_fn,
            )
            errors = getattr(model, "_loras_errors", None) or []
            if errors:
                detail = "; ".join(f"{Path(p).name}: {msg}" for p, msg in errors)
                raise RuntimeError(f"Failed to load LoRA into {target}: {detail}")
            if len(loaded) != len(lora_paths):
                raise RuntimeError(f"Loaded {len(loaded)} of {len(lora_paths)} LoRA(s) into {target}")
    # Z-215: the set the profile was actually given rides on the object it returns, so
    # "were the adapters attached" is answered from the attach site, not reconstructed.
    profile._loras_applied = [{"name": entry["name"], "strength": entry["strength"]}
                              for entry in lora_entries]
    return profile


def _defaults_json(name: str) -> dict:
    with open(config.REFERENCE_ENGINE_ROOT / "defaults" / f"{name}.json", "r", encoding="utf-8") as fh:
        return json.load(fh)


def _load_wan22(load_note, loras=None) -> dict:
    import torch
    from models.wan import WanAny2V
    from models.wan.configs import WAN_CONFIGS
    spec = FAMILY_SPECS["wan22"]
    model_def = _defaults_json("i2v_2_2")["model"]
    model_def.update({
        "i2v_2_2": True, "i2v_class": True, "t2v_class": False, "multitalk_class": False,
        "standin_class": False, "lynx_class": False, "alpha_class": False, "wan_5B_class": False,
        "vace_class": False, "bernini_class": False, "shotplan": False, "scial2": False,
        "animate2": False, "riflex": True, "device_explicit": True, "no_steps_skipping": True,
        "text_encoder_folder": "umt5-xxl",
        # the engine names this config relative to its own root; the worker runs from the backend folder
        "config_file": str(config.REFERENCE_ENGINE_ROOT / "models" / "wan" / "configs" / "i2v_2_2.json"),
    })
    load_note("wan22: umt5-xxl text encoder")
    pipeline = WanAny2V(
        config=WAN_CONFIGS["i2v-14B"],
        checkpoint_dir=str(config.CKPTS_DIR),
        model_filename=[_ck(spec["files"]["high"]), _ck(spec["files"]["low"])],
        submodel_no_list=[1, 2],
        model_type="i2v_2_2", base_model_type="i2v_2_2",
        model_def=model_def,
        text_encoder_filename=_ck(spec["files"]["text_encoder"]),
        quantizeTransformer=False, dtype=torch.bfloat16, VAE_dtype=torch.float16,
    )
    load_note("wan22: high + low 14B transformers")
    pipe = {"transformer": pipeline.model, "transformer2": pipeline.model2,
            "text_encoder": pipeline.text_encoder.model, "vae": pipeline.vae.model}
    offloadobj = _profile_pipe(pipe, loras, model_type="i2v_2_2")
    return {"family": "wan22", "pipeline": pipeline, "pipe": pipe, "offloadobj": offloadobj,
            "interrupt": lambda: setattr(pipeline, "_interrupt", True)}


def _load_h3(family: str, load_note, loras=None) -> dict:
    # The three MiniMax-H3-Image families are native-only: their routes render 100% in zethus-core and
    # their checkpoints have no legacy Python pipeline (the legacy H3 handler needs an audio VAE and a
    # latent upscaler that these still-image models do not ship). A dispatch that lands here means the
    # native core was not reachable when the route was decided - refuse by name instead of crashing on
    # a missing file key.
    if family in ("ph3_image", "minimax_h3_image", "minimax_h3_image_hybrid"):
        raise RuntimeError(
            f"{family} is a native-only family: it renders on the zethus-core native route and has no "
            "legacy Python pipeline. The native core was not reachable when the route was decided; "
            "start the core (tools/ops/start_zethus.ps1) and generate again.")
    import torch
    from models.minimax_h3 import pdd as h3_pdd
    from models.minimax_h3.minimax_h3_main import model_factory
    spec = FAMILY_SPECS[family]
    # Attention is a load-time choice on this family: the Veda sparse path is a separate transformer
    # wiring plus its trained predictor, so "veda" loads it and "flash" loads the dense one.
    # config.attention_for() answers with the studio's choice, or the family's own default
    # (veda for FL2VA, vsa for the FastH3 Omni student). A family that ships no predictor
    # file can never take the veda wiring, whatever the studio picked globally.
    veda = config.attention_for(family) == "veda" and "veda_predictor" in spec["files"]
    transformer_files = [_ck(spec["files"]["transformer"])]
    if veda:
        transformer_files.append(_ck(spec["files"]["veda_predictor"]))
    model_type = spec["model_type"]
    if veda and family == "h3_fl2va":
        # the Veda profile the RDNA3 fast paths are keyed on (rocm_tuning): same transformer weights,
        # sparse attention and the predictor it needs
        model_type = "minimax_h3_fl2va_veda"
    elif veda and family == "h3_fl2va_w4a8":
        model_type = "minimax_h3_fl2va_pruned_veda"  # the pruned FL2VA's Veda profile
    # the FastH3 Omni student is a Ref2VA PDD pruned model: the reference handler
    # (minimax_h3_handler.load_model) builds it reference_mode=True with pdd=True, the
    # distillation schedule PDD_NUM_STEPS/PDD_BLOCK_SIZE (32/4 - the "8" of the 8-step
    # student is the Euler SAMPLING step count, which gen_defaults carries), and
    # vsa=True from the model_def's fasth3 flag
    fasth3 = family in FASTH3_FAMILIES
    # Argon / ZCode-1: set offload.shared_state["_attention"] to match the loaded sparse wiring
    # so the Python worker actually runs the sparse Triton kernels (vsa/veda) rather than falling back to flash
    offload = prepare_environment()["offload"]
    if fasth3:
        offload.shared_state["_attention"] = "vsa"
    elif veda:
        offload.shared_state["_attention"] = "veda"
    else:
        offload.shared_state["_attention"] = _dense_attention_mode()
    load_note(f"{family}: transformer" + (" + veda predictor" if veda else "")
              + (" (attention vsa, pdd schedule)" if fasth3
                 else f" (attention {'veda' if veda else offload.shared_state['_attention']})"))
    pipeline = model_factory(
        transformer_files,
        _ck(spec["files"]["text_encoder"]),
        dtype=torch.bfloat16,
        model_type=model_type,
        qkv_splitting=True,
        qkv_layout="interleaved",
        video_vae_filename=spec["files"]["video_vae"],
        audio_vae_filename=spec["files"]["audio_vae"],
        latent_upscaler_filename=spec["files"]["latent_upscaler"],
        veda=veda,
        **(dict(reference_mode=True, pdd=True,
                pdd_num_steps=h3_pdd.PDD_NUM_STEPS, pdd_block_size=h3_pdd.PDD_BLOCK_SIZE,
                vsa=True) if fasth3 else dict(reference_mode=True) if family in REF2VA_FAMILIES else {}),
    )
    load_note(f"{family}: video/audio VAE + latent upscaler + Qwen3-VL text encoder")
    pipe = {"transformer": pipeline.transformer, "vae": pipeline.video_decoder,
            "video_encoder": pipeline.video_encoder, "audio_vae": pipeline.audio_vae,
            "text_encoder": pipeline.text_encoder.language_model,
            "vision_encoder": pipeline.text_encoder.visual,
            "latent_upscaler": pipeline.latent_upscaler}
    offloadobj = _profile_pipe(pipe, loras, model_type=model_type)
    return {"family": family, "pipeline": pipeline, "pipe": pipe, "offloadobj": offloadobj,
            "interrupt": lambda: setattr(pipeline, "_interrupt", True)}


_LTX_VARIANTS = {
    "ltx25_uncensored": {
        "defaults": "ltx2_25_22B_uncensored_q6_k", "base": "ltx2_25_22B",
        "model_type": "ltx2_25_22b_uncensored_q6_k", "pipeline": "distilled",
    },
    "ltx23_uncensored": {
        "defaults": "ltx2_22b_uncensored_q6_k", "base": "ltx2_22B",
        "model_type": "ltxv23_uncensored_v1_4_q6_k", "pipeline": "distilled",
    },
    "ltx25_distilled": {
        "defaults": "ltx2_25_22B_distilled", "base": "ltx2_25_22B",
        "model_type": "ltx2_25_22B_distilled", "pipeline": "distilled",
    },
    "ltx23_distilled": {
        "defaults": "ltx2_22B_distilled_1_1", "base": "ltx2_22B",
        "model_type": "ltx2_22B_distilled_1_1", "pipeline": "distilled",
    },
    "sulphur": {
        "defaults": "ltx2_22b_sulphur_dev_fp8mixed", "base": "ltx2_22B",
        "model_type": "ltx2_22b_sulphur_dev_fp8mixed", "pipeline": "two_stage",
    },
}

# Config JSON per base architecture, for checkpoints that carry no embedded ``config`` entry.
_LTX_FALLBACK_CONFIG_FILES = {
    "ltx2_25_22B": "ltx2_25_22b_config.json",
    "ltx2_22B": "ltx2_22b_config.json",
}


def _ltx_fallback_config(base_model_type: str) -> str:
    """Path of the fallback model config for an LTX architecture.

    Pruned and re-quantized safetensors can leave the loader with an empty config: the 2.3
    distilled transformer, for one, stores only a base64 copy that the loader never reads,
    and ``_init_models`` then aborts with "Missing config in transformer checkpoint"."""
    path = config.REFERENCE_ENGINE_LTX_CONFIGS / _LTX_FALLBACK_CONFIG_FILES[base_model_type]
    if not path.is_file():
        raise FileNotFoundError(f"model config missing: {path.name}")
    return str(path)


def _cast_floating(value, dtype, tally: dict):
    """Cast every floating tensor inside ``value`` (tensor, tuple or list) to ``dtype``; count the casts."""
    import torch
    if torch.is_tensor(value):
        if value.is_floating_point() and value.dtype != dtype:
            tally["casts"] += 1
            tally["from"].add(str(value.dtype).replace("torch.", ""))
            return value.to(dtype)
        return value
    if type(value) is tuple:
        return tuple(_cast_floating(item, dtype, tally) for item in value)
    if type(value) is list:
        return [_cast_floating(item, dtype, tally) for item in value]
    return value


def _guard_input_dtype(name: str, module, dtype) -> dict:
    """Forward pre-hook: the first (hidden-state) input of ``module`` is cast to ``dtype``, the
    compute dtype the pipeline was built with, before it runs.

    The Gemma hidden states can reach the LTX text projection and connectors in fp32 (the feature
    extractor normalizes in fp32). Against bf16 / int8-ConvRot weights that either fails as a matmul
    dtype mismatch or, worse, silently keeps the whole connector in fp32 (``fp32 * bf16`` gate and
    ``fp32 + bf16`` residual both promote). Casting at the module boundary keeps every op inside
    the connector in bf16, which is the path those weights were produced for. Masks and other
    arguments pass through untouched. Returns the tally the hook updates, for probes and logs."""
    tally = {"name": name, "dtype": str(dtype).replace("torch.", ""), "calls": 0, "casts": 0,
             "from": set(), "logged": False}

    def pre_hook(_module, args, kwargs):
        tally["calls"] += 1
        before = tally["casts"]
        if args:
            args = (_cast_floating(args[0], dtype, tally),) + tuple(args[1:])
        elif "hidden_states" in kwargs:
            kwargs = dict(kwargs, hidden_states=_cast_floating(kwargs["hidden_states"], dtype, tally))
        if tally["casts"] != before and not tally["logged"]:
            tally["logged"] = True
            print(f"[zethus.engine] {name}: input arrived as {sorted(tally['from'])}, cast to {tally['dtype']}",
                  flush=True)
        return args, kwargs

    module.register_forward_pre_hook(pre_hook, with_kwargs=True)
    return tally


def _load_ltx(family: str, load_note, loras=None) -> dict:
    """One loader for the three LTX-2 families: 2.5 distilled (split video/audio
    connectors), 2.3 distilled 1.1 and Sulphur-2 dev (single text connector,
    Sulphur runs the dev two-stage pipeline)."""
    import torch
    from models.ltx2.ltx2 import LTX2
    spec = FAMILY_SPECS[family]
    files = spec["files"]
    variant = _LTX_VARIANTS[family]
    model_def = _defaults_json(variant["defaults"])
    model_def["model"].update({"architecture": variant["base"]})
    model_def.update({"ltx2_pipeline": variant["pipeline"]})
    if "spatial_upscaler" in files:
        model_def["ltx2_spatial_upscaler_file"] = files["spatial_upscaler"]
    checkpoint_paths = {
        "transformer": [_ck(files["transformer"])],
        "video_vae": _ck(files["video_vae"]),
        "audio_vae": _ck(files["audio_vae"]),
        "vocoder": _ck(files["vocoder"]),
        "text_embedding_projection": _ck(files["text_embedding_projection"]),
    }
    if "video_connector" in files:                      # LTX-2.5: split connectors
        checkpoint_paths["video_embeddings_connector"] = _ck(files["video_connector"])
        checkpoint_paths["audio_embeddings_connector"] = _ck(files["audio_connector"])
    else:                                               # LTX-2.3 / Sulphur: single connector
        checkpoint_paths["text_embeddings_connector"] = _ck(files["text_connector"])
    if "spatial_upscaler" in files:
        checkpoint_paths["spatial_upsampler"] = _ck(files["spatial_upscaler"])
    checkpoint_paths["model_config"] = _ltx_fallback_config(variant["base"])
    load_note(f"{family}: transformer + VAEs + connectors")
    gemma_file = _ck(files["text_encoder"])
    pipeline = LTX2(
        model_filename=checkpoint_paths["transformer"],
        model_type=variant["model_type"],
        base_model_type=variant["base"],
        model_def=model_def,
        dtype=torch.bfloat16,
        VAE_dtype=torch.float16,
        text_encoder_filename=gemma_file,
        text_encoder_filepath=str(Path(gemma_file).parent),   # tokenizer/config live beside the ckpt
        checkpoint_paths=checkpoint_paths,
    )
    load_note(f"{family}: gemma text encoder")
    pipe = {"transformer": pipeline.model, "text_encoder": pipeline.text_encoder,
            "text_embedding_projection": pipeline.text_embedding_projection,
            "vae": pipeline.video_decoder, "video_encoder": pipeline.video_encoder,
            "audio_encoder": pipeline.audio_encoder, "audio_decoder": pipeline.audio_decoder,
            "vocoder": pipeline.vocoder}
    if pipeline.spatial_upsampler is not None:
        pipe["spatial_upsampler"] = pipeline.spatial_upsampler
    if pipeline.split_text_connectors:
        pipe["video_embeddings_connector"] = pipeline.text_embeddings_connector.video_embeddings_connector
        pipe["audio_embeddings_connector"] = pipeline.text_embeddings_connector.audio_embeddings_connector
    elif getattr(pipeline, "text_embeddings_connector", None) is not None:
        pipe["text_embeddings_connector"] = pipeline.text_embeddings_connector
    offloadobj = _profile_pipe(pipe, loras, model_type=variant["model_type"])
    # The guarded modules come from the `pipe` dict, which already holds the right objects for both
    # layouts (2.5: separate video/audio connectors, 2.3 and Sulphur: one text connector); the compute
    # dtype is the one the pipeline was built with (bf16).
    guards = [_guard_input_dtype(name.replace("_", " "), pipe[name], torch.bfloat16)
              for name in ("text_embedding_projection", "video_embeddings_connector",
                           "audio_embeddings_connector", "text_embeddings_connector") if name in pipe]
    return {"family": family, "pipeline": pipeline, "pipe": pipe, "offloadobj": offloadobj,
            "dtype_guards": guards,
            "interrupt": lambda: setattr(pipeline, "_interrupt", True)}


_LOADERS = {
    "wan22": _load_wan22,
    "h3_eros": lambda note, *a, **kw: _load_h3("h3_eros", note, *a, **kw),
    "h3_fl2va_w4a8": lambda note, *a, **kw: _load_h3("h3_fl2va_w4a8", note, *a, **kw),
    "h3_fasth3_omni_w4a8": lambda note, *a, **kw: _load_h3("h3_fasth3_omni_w4a8", note, *a, **kw),
    "h3_ref2va_w4a8": lambda note, *a, **kw: _load_h3("h3_ref2va_w4a8", note, *a, **kw),
    "h3_ref2va": lambda note, *a, **kw: _load_h3("h3_ref2va", note, *a, **kw),
    "h3_fl2va": lambda note, *a, **kw: _load_h3("h3_fl2va", note, *a, **kw),
    "ltx25_uncensored": lambda note, *a, **kw: _load_ltx("ltx25_uncensored", note, *a, **kw),
    "ltx23_uncensored": lambda note, *a, **kw: _load_ltx("ltx23_uncensored", note, *a, **kw),
    "h3_fasth3_omni": lambda note, *a, **kw: _load_h3("h3_fasth3_omni", note, *a, **kw),
    "h3_fasth3_omni_w4a8": lambda note, *a, **kw: _load_h3("h3_fasth3_omni_w4a8", note, *a, **kw),
    "ph3_image": lambda note, *a, **kw: _load_h3("ph3_image", note, *a, **kw),
    "minimax_h3_image": lambda note, *a, **kw: _load_h3("minimax_h3_image", note, *a, **kw),
    "minimax_h3_image_hybrid": lambda note, *a, **kw: _load_h3("minimax_h3_image_hybrid", note, *a, **kw),
    "ltx25_distilled": lambda note, *a, **kw: _load_ltx("ltx25_distilled", note, *a, **kw),
    "ltx23_distilled": lambda note, *a, **kw: _load_ltx("ltx23_distilled", note, *a, **kw),
    "sulphur": lambda note, *a, **kw: _load_ltx("sulphur", note, *a, **kw),
}


_LOADER_TAKES_LORAS: dict = {}


def _loader_takes_loras(loader) -> bool:
    """Whether a family loader accepts the adapter set (Z-215), decided once from its
    signature: a ``loras`` parameter or a ``**kw`` collector. Cached per loader name."""
    import inspect
    key = getattr(loader, "__name__", str(id(loader)))
    if key not in _LOADER_TAKES_LORAS:
        try:
            params = inspect.signature(loader).parameters.values()
            _LOADER_TAKES_LORAS[key] = any(
                p.kind == p.VAR_KEYWORD or p.name == "loras" for p in params)
        except (TypeError, ValueError):
            _LOADER_TAKES_LORAS[key] = True
    return _LOADER_TAKES_LORAS[key]


def _dense_attention_mode() -> str:
    """The dense word the engine falls back to when no sparse mode is loaded (Z-811).

    One definition, so callers reset to the fallback instead of repeating a literal, and
    so a probe can pin the reset by patching this single function."""
    return "flash"


def _reset_attention_state() -> None:
    """Put the legacy engine's attention word back to the dense default (Z-811).

    ``_load_h3`` sets the sparse word (vsa, veda) BEFORE it loads, so a load that fails (a missing file, an invalid grid, the loader guard's
    refusal of a damaged layer) leaves the word behind with no handle to release, and the next job of a family whose loader sets nothing was
    stamped with an attention that never ran (``attention_that_ran``, source engine). Nothing is imported or prepared here: a worker that has
    not prepared the engine holds no word."""
    state = getattr(_modules.get("offload"), "shared_state", None)
    if isinstance(state, dict):
        state["_attention"] = _dense_attention_mode()
    global _installed_attention_mode_stamp
    _installed_attention_mode_stamp = None


_installed_attention_mode_stamp: str | None = None

class PipelineCache:
    """One resident pipeline per worker process; family switches release the old one.

    Every instance registers itself so the hybrid pre-stage can release the worker's
    resident pipeline without reaching into the worker (`release_all`): the pre-stage
    must free VRAM before the native core is handed the job (Z-110)."""

    # WeakSet: the worker's single long-lived cache stays registered while it is alive
    # (a list pruned after release would forget it and a later release_all would miss it),
    # and dead objects drop out on their own.
    _instances: "weakref.WeakSet[PipelineCache]" = weakref.WeakSet()

    def __init__(self):
        self.key: str | None = None
        self.handle: dict | None = None
        PipelineCache._instances.add(self)

    @classmethod
    def release_all(cls, policy: str = "full") -> dict:
        """Release (or demote) every live cache in this process.

        ``policy="full"`` (the default, and everything the pre-Z-185 callers mean) tears
        each resident pipeline down; ``policy="demote"`` frees only the VRAM blocks and
        keeps the host weights + cache key (Z-185 commit 1), so the next same-family job
        reuses the resident pipeline without a reload. Returns what ran."""
        facts = {"released": 0, "demoted": 0, "skipped": 0}
        for cache in list(cls._instances):
            if cache.key is None and cache.handle is None:
                continue
            if policy == "demote":
                try:
                    demoted = cache.demote()
                except Exception:
                    demoted = False
                facts["demoted" if demoted else "skipped"] += 1
            else:
                try:
                    cache.release()
                    facts["released"] += 1
                except Exception:
                    pass
        return facts

    def demote(self) -> bool:
        """Free the VRAM blocks through the memory manager's own ``unload_all()`` while the
        host keeps the weights and the cache key stays (Z-185 commit 1; mmgp's documented
        non-destructive counterpart of ``release()``). The next same-family ``ensure()``
        hits the resident handle - the text encoder rides it, so the hybrid pre-stage's
        encoder load share is 0.0 by construction. False when there is nothing resident or
        the manager cannot demote (the caller then decides on a full release)."""
        import torch
        handle = self.handle
        if handle is None or self.key is None:
            return False
        offloadobj = handle.get("offloadobj")
        if offloadobj is None or not hasattr(offloadobj, "unload_all"):
            return False
        try:
            offloadobj.unload_all()
        except Exception:
            return False
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return True

    def ensure(self, family: str, load_note=None, loras=None) -> dict:
        signature = ",".join(f"{e['name']}:{e['strength']:g}" for e in (loras or _pending_loras))
        key = family if not signature else f"{family}|{signature}"
        if self.key == key and self.handle is not None:
            return self.handle
        loader = _LOADERS.get(family)
        if loader is None or family in NATIVE_ONLY_IMAGE_FAMILIES:
            raise RuntimeError(
                f"{family} is a native-only family: it renders on the zethus-core native route "
                "and has no Python worker loader."
            )
        self.release()
        release_warm_encoders()                 # a pipeline brings its own text encoder: never two of them in one worker
        prepare_environment()
        import torch
        note = load_note or (lambda _msg: None)
        previous_device = torch.get_default_device()
        torch.set_default_device(None)          # the reference loads weights with CPU default
        try:
            kind = FAMILY_SPECS.get(family, {}).get("kind", "video")
            config.set_profile_for_kind(kind, family)
            # the load-time adapter set: the job's own when given, else the pending context
            # dispatch_generate recorded (which is how the legacy path receives them)
            adapters = loras if loras is not None else _pending_loras
            # Z-215: whether the loader accepts an adapter set is a signature fact,
            # decided once - the old blind `except TypeError: loader(note)` retry also
            # swallowed a real TypeError raised inside a loader body and silently
            # re-ran the whole load without the adapters, reporting them as applied.
            if _loader_takes_loras(loader):
                self.handle = loader(note, adapters)
                applied = list(adapters)
                applied_note = ""
            else:
                self.handle = loader(note)
                applied = []
                applied_note = ("this family's loader takes no adapter set; the request's "
                                "adapters were validated but cannot apply to it")
            self.handle["loras"] = applied
            if applied_note:
                self.handle["loras_note"] = applied_note
            self.key = key
        finally:
            torch.set_default_device(previous_device)
        return self.handle

    def release(self):
        import torch
        handle, self.handle, self.key = self.handle, None, None
        if handle is None:
            _reset_attention_state()            # Z-811: a failed load leaves the word and no handle
            return
        try:
            handle["offloadobj"].release()      # frees GPU blocks, staging ring, pinned RAM
        except Exception:
            try:
                handle["offloadobj"].unload_all()
            except Exception:
                pass
        handle.clear()
        try:
            offload = prepare_environment()["offload"]
            offload.shared_state["_attention"] = _dense_attention_mode()
        except Exception:
            pass
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------
def _snap(value: int, multiple: int, minimum: int) -> int:
    return max(minimum, (int(value) // multiple) * multiple)


# Z-433: the LTX pipelines run stage 1 at half the size (backend/engine/models/ltx2/ltx_pipelines/distilled.py lines 764 and 765)
# and count latent rows as ``pixels // 32`` (ltx_core/types.py line 74), so the two stages meet only when a side's 32-px cell count
# is even: 832x480 gives a stage-1 grid of 13x7, doubled 26x14, against a stage-2 grid of 26x15, one row apart, and the first
# frame's conditioning lands on the wrong grid (first-frame SSIM 0.902 for ltx25_uncensored and sulphur, 0.997 at 640x384). The
# native core refuses these sizes (multiples of 64, CORE_SIZE_SNAP below) and the gateway serves them rounded UP; the legacy worker
# now serves the same size, so one request is one picture on both routes.
LTX_STAGE_GRID = 64


def served_size(family: str, width: int, height: int) -> tuple[int, int]:
    """The (width, height) the legacy worker renders a job at.

    A family that declares a ``size_grid`` (the three MiniMax H3 families: a 16x-compressed latent packed in 2x2 patches, so the latent grid must be
    EVEN) is ROUNDED UP to multiples of it, the rule the core route applies to the same families (``CORE_SIZE_SNAP``, Z-272): one family, one served
    size on either route. 1280x720 is served 1280x736; left at 720 the latent has 45 rows and the start picture cannot be packed (the Studio showed
    ``shape '[1, 24, 1, 1, 22, 2, 40, 2]' is invalid for input of size 86400``). Every other family is floored to its own ``size_snap`` (never below
    one step) and, for an LTX family, then rounded up to a multiple of 64 (``LTX_STAGE_GRID``, Z-433)."""
    spec = FAMILY_SPECS[family]
    grid = spec.get("size_grid")
    if grid:
        return max(grid, -(-int(width) // grid) * grid), max(grid, -(-int(height) // grid) * grid)
    width = _snap(width, spec["size_snap"], spec["size_snap"])
    height = _snap(height, spec["size_snap"], spec["size_snap"])
    if family in _LTX_VARIANTS:
        width = -(-width // LTX_STAGE_GRID) * LTX_STAGE_GRID
        height = -(-height // LTX_STAGE_GRID) * LTX_STAGE_GRID
    return width, height


def clip_spec(family: str) -> dict | None:
    """Frame grid and rate of a video family (None for stills): every valid clip has
    ``frame_offset + frame_step * k`` frames, and none is shorter than ``min_frames``.

    The one place that reads ``frame_formula`` / ``frame_min``: ``snap_frames`` rounds with it and the
    model catalogue publishes it, so the Composer's Length chip offers exactly the counts the engine renders.
    """
    spec = FAMILY_SPECS[family]
    if spec["kind"] != "video" or spec["frame_formula"] is None:
        return None
    step, offset = spec["frame_formula"]
    return {"fps": spec["fps"], "frame_step": step, "frame_offset": offset,
            "min_frames": max(offset + step, int(spec.get("frame_min") or 0))}


def snap_frames(family: str, requested: int | None) -> int:
    clip = clip_spec(family)
    if clip is None:
        return 1
    if requested is None:
        return clip["min_frames"]                    # smallest valid clip
    step, offset = clip["frame_step"], clip["frame_offset"]
    steps = max(1, (int(requested) - offset + step - 1) // step)
    return max(clip["min_frames"], offset + step * steps)


def _h3_reference_inputs(job: dict, family: str):
    """Z-668 (Argon msg-528/530): the FastH3 reference picker. Returns the reference pictures the Ref2VA pipeline takes as
    ``input_ref_images`` and their rescale (``image_refs_relative_size``, 50 to 400; 100 when the job omits it). Every other
    family gets ``(None, 100)``, the pipeline's own defaults, so their call is the same as before this picker."""
    if family not in ("h3_fasth3_omni", "h3_fasth3_omni_w4a8"):
        return None, 100
    pictures = [picture for picture in (_load_image_bytes(payload, None) for payload in (job.get("image_refs") or []))
                if picture is not None]
    if pictures:     # Z-671 (msg-542): automatic whenever a reference is used; no toggle
        pictures = _remove_reference_backgrounds(pictures)
    job["_reference_record"] = _reference_record(pictures)     # Z-671 (msg-568): the cleaned pictures the pipeline is handed, by hash
    size = job.get("image_refs_relative_size")
    return (pictures or None), (int(size) if size is not None else 100)


H3_REFERENCE_BACKGROUND_FILL = (255, 255, 255)     # Z-671: white, the vendored default background_removal_color (msg-524, msg-542)
REFERENCE_REMBG_MODEL = "u2net"


def _reference_rembg_session():
    """Z-671: the rembg u2net session on the CPU, built from the asset on disk (``ckpts/support/rembg/u2net.onnx``, 176 MB).

    The vendored ``new_rembg_session`` imports a ``preprocessing`` module this tree does not carry and fetches the asset when
    it is missing. This builds the same session (the vendored one's own construction, with the CPU provider) from the file that
    is there, and a missing file is a named refusal: nothing is fetched silently (owner rule, Z-671)."""
    import onnxruntime as ort
    from rembg.sessions import sessions_class
    home = Path(config.CKPTS_DIR) / "support" / "rembg"
    model = home / "u2net.onnx"
    if not model.is_file():
        raise RuntimeError(f"background removal: the u2net asset is not on disk at {model}; it is not fetched silently")
    os.environ["U2NET_HOME"] = str(home)
    session_class = next(cls for cls in sessions_class if cls.name() == REFERENCE_REMBG_MODEL)
    session = session_class.__new__(session_class)
    session.model_name = REFERENCE_REMBG_MODEL
    session.inner_session = ort.InferenceSession(str(model), sess_options=ort.SessionOptions(), providers=["CPUExecutionProvider"])
    return session


def _remove_reference_backgrounds(pictures):
    """Z-671 (Argon msg-542): every FastH3 reference with the background behind people or objects removed on the CPU and the
    background filled white. The call is the vendored one (``resize_and_remove_background``): alpha matting, erode 1, the fill
    with alpha 0, then RGB. The picture keeps its size. One session per job, so the model loads once."""
    from shared.utils.utils import remove     # the deferred rembg shim in utils.py: the entry point the vendored helper uses
    session = _reference_rembg_session()
    fill = list(H3_REFERENCE_BACKGROUND_FILL) + [0]
    return [remove(picture, session=session, alpha_matting_erode_size=1, alpha_matting=True, bgcolor=fill).convert("RGB")
            for picture in pictures]


def _reference_record(pictures) -> dict:
    """Z-671 receipt key (Argon msg-568): how many reference pictures the FastH3 pipeline was handed after the background
    removal, and a sha256 of each one's RGB pixel bytes. The hash names the cleaned picture, not the upload (the upload is
    named by ``conditioning_inputs.image_refs``). ``0`` and ``[]`` when no reference was used."""
    import hashlib
    hashes = [hashlib.sha256(picture.convert("RGB").tobytes()).hexdigest() for picture in (pictures or [])]
    return {"reference_removal_count": len(hashes), "reference_cleaned_sha256": hashes}


def _load_image_bytes(image_b64: str | None, image_path: str | None, keep_alpha: bool = False):
    """Decode an optional conditioning image into a PIL image (RGB; RGBA when ``keep_alpha`` and the
    picture has transparency). ``image_b64`` is plain base64 or a ``data:...;base64,`` URL, which is
    what the browser produces for a dropped or picked file. The picture comes back upright: a phone
    stores a portrait shot sideways with an orientation tag, and the browser shows it turned the right
    way, so the engine has to turn it the same way or it animates a sideways photo."""
    from PIL import Image, ImageOps
    image = None
    if image_b64:
        payload = image_b64.split(",", 1)[1] if image_b64.startswith("data:") else image_b64
        image = Image.open(io.BytesIO(base64.b64decode(payload)))
    elif image_path:
        source = image_path
        if source.startswith("/outputs/"):
            source = str(config.OUTPUTS_ROOT / source[len("/outputs/"):])
        image = Image.open(source)
    if image is None:
        return None
    image = ImageOps.exif_transpose(image)
    transparent = image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info)
    return image.convert("RGBA" if keep_alpha and transparent else "RGB")


def _load_ref_image(value: str):
    """Decode a data URL or /outputs/... path into an RGB PIL image."""
    if str(value).startswith("data:"):
        return _load_image_bytes(value, None)
    return _load_image_bytes(None, value)


def _build_loras_slists(attached: list, steps: int, *, nb_phases: int = 1, model_switch_phase: int = 1):
    """Build ``(loras_selected, loras_slists)`` for attached adapters, or ``(None, None)`` when empty."""
    if not attached:
        return None, None
    from shared.utils.loras_mutipliers import parse_loras_multipliers
    from . import studio_presets
    _nums, loras_slists, _error = parse_loras_multipliers(
        studio_presets.loras_multipliers_string(attached),
        len(attached),
        steps,
        nb_phases=nb_phases,
        model_switch_phase=model_switch_phase,
    )
    if _error:
        raise ValueError(f"loras multipliers: {_error}")
    return [str(entry["path"]) for entry in attached], loras_slists


def _image_tensor(image, width: int, height: int, frame: bool):
    """PIL image -> normalized float tensor: (3, H, W), or (3, 1, H, W) when frame."""
    import numpy as np
    import torch
    resized = image.resize((width, height))
    arr = (torch.from_numpy(np.array(resized)).float() / 127.5 - 1.0).permute(2, 0, 1)
    return arr.unsqueeze(1) if frame else arr


def _qwen21_ref_image(image, width: int, height: int):
    """Align a Qwen Image 2.1 reference image to its 32-pixel patch/VAE grid.

    Qwen3-VL's processor requires both dimensions to be multiples of
    ``patch_size * merge_size`` (32 px), and Qwen Image 2.1's VAE requires
    multiples of 16 px. Matches the reference ``fit_into_canvas=0, block_size=32``
    pixel-budget scaling: preserves the image's aspect ratio at roughly the target
    canvas pixel area, snapped to multiples of 32 (minimum 32 px).
    """
    import math
    from PIL import Image
    src_w, src_h = image.size
    if src_w <= 0 or src_h <= 0:
        return image
    target_area = max(32, int(width)) * max(32, int(height))
    scale = math.sqrt(target_area / (src_w * src_h))
    new_w = max(32, round(src_w * scale / 32) * 32)
    new_h = max(32, round(src_h * scale / 32) * 32)
    if (new_w, new_h) == (src_w, src_h):
        return image
    return image.resize((new_w, new_h), resample=Image.Resampling.LANCZOS)


H3_OUTPAINT_FAMILIES = frozenset({"h3_eros", "h3_fl2va"})    # Z-669: FastH3 is not declared (msg-528)
H3_OUTPAINT_GUIDE_MODES = frozenset({"V", "VG"})             # the control letters the Studio sends with a clip (H3 and LTX)
LTX_OUTPAINT_FAMILIES = frozenset({"ltx25_distilled", "ltx23_distilled", "ltx25_uncensored", "ltx23_uncensored", "sulphur"})   # Z-670 (msg-542, amended msg-546): the four LTX families and sulphur (V on the gateway list)
QWEN21_OUTPAINT_FAMILIES = frozenset({"qwen21_turbo", "qwen21_base", "qwen21_noctq"})
LTX_OUTPAINT_ADAPTER = "ltx-2.3-22b-ic-lora-outpaint.safetensors"   # the outpaint IC-LoRA the pipeline takes (LTX2_OUTPAINTING_METHOD = 1)


OUTPAINT_MAX_EDGE = 1920
OUTPAINT_MAX_AREA = 1920 * 1088  # ~1080p pixel budget ceiling for GPU safety
QWEN21_OUTPAINT_MAX_EDGE = 2560
QWEN21_OUTPAINT_MAX_AREA = 2048 * 2048
OUTPAINT_ASPECT_TOLERANCE = 0.03


def _round_half_up_grid(value: float, grid: int, minimum: int) -> int:
    import math
    snapped = int(math.floor(value / grid + 0.5)) * grid
    return max(minimum, snapped)


def _h3_outpaint_placement(
    guide_frames,
    family: str,
    guide_mode: str,
    width: int,
    height: int,
    *,
    outpaint_enabled: bool | None = None,
    outpaint_fit_aspect: bool | None = None,
    outpaint_margins=None,
    expand_outward: bool = False,
):
    """Z-669: where a control clip sits on the spatial-outpainting canvas, or None when nothing is expanded.

    Uses ``quantize_margins=32`` to match H3's ``pipeline._outpainting_frame_location`` pixel-for-pixel.
    When called from generation dispatch (``expand_outward=True`` or explicit outpaint options), expands the
    canvas outward around the control clip/image instead of shrinking the control image down."""
    if family not in H3_OUTPAINT_FAMILIES:
        return None
    return _outpaint_placement(
        guide_frames,
        guide_mode,
        width,
        height,
        quantize_margins=32,
        grid_snap=int(FAMILY_SPECS[family]["size_snap"]),
        outpaint_enabled=outpaint_enabled,
        outpaint_fit_aspect=outpaint_fit_aspect,
        outpaint_margins=outpaint_margins,
        expand_outward=expand_outward,
    )


def _ltx_outpaint_placement(
    guide_frames,
    family: str,
    guide_mode: str,
    width: int,
    height: int,
    selected=None,
    *,
    outpaint_enabled: bool | None = None,
    outpaint_fit_aspect: bool | None = None,
    outpaint_margins=None,
    expand_outward: bool = False,
):
    """Z-670: where an LTX control clip sits on the outpainting canvas, or None. Quantises at 0 to match
    ``inpainting._get_outpainting_inner_rect``."""
    if family not in LTX_OUTPAINT_FAMILIES:
        return None
    return _outpaint_placement(
        guide_frames,
        guide_mode,
        width,
        height,
        quantize_margins=0,
        selected=selected,
        grid_snap=LTX_STAGE_GRID,
        outpaint_enabled=outpaint_enabled,
        outpaint_fit_aspect=outpaint_fit_aspect,
        outpaint_margins=outpaint_margins,
        expand_outward=expand_outward,
    )


def _qwen21_outpaint_placement(
    image,
    family: str,
    width: int,
    height: int,
    selected=None,
    *,
    outpaint_enabled: bool | None = None,
    outpaint_fit_aspect: bool | None = None,
    outpaint_margins=None,
    repaint=None,
):
    """Spatial outpainting placement for Qwen Image 2.1 (Red Canvas pipeline).

    Uses ``quantize_margins=32`` and ``grid_snap=32`` to match
    ``models.qwen21.pipeline.crop_outpainting_source`` (``OUTPAINTING_ALIGNMENT = 32``)."""
    if family not in QWEN21_OUTPAINT_FAMILIES or image is None or repaint is not None:
        return None
    placement = _outpaint_placement(
        [image],
        "V",
        width,
        height,
        quantize_margins=32,
        selected=selected,
        grid_snap=32,
        max_edge=QWEN21_OUTPAINT_MAX_EDGE,
        max_area=QWEN21_OUTPAINT_MAX_AREA,
        outpaint_enabled=outpaint_enabled,
        outpaint_fit_aspect=outpaint_fit_aspect,
        outpaint_margins=outpaint_margins,
        expand_outward=True,
    )
    if placement is None:
        return None
    inner_h, inner_w = placement["inner"]
    if min(inner_h, inner_w) < 32:
        return None
    return placement


def _qwen21_outpaint_canvas(image, width: int, height: int, placement):
    """Prepare the (width, height) PIL image with ``image`` placed at the inner box so
    ``qwen21.pipeline.crop_outpainting_source`` extracts the aligned crop cleanly."""
    from PIL import Image
    inner_height, inner_width = placement["inner"]
    top, left = placement["top"], placement["left"]
    mode = "RGBA" if image.mode == "RGBA" else "RGB"
    fill = (0, 0, 0, 255) if mode == "RGBA" else (0, 0, 0)
    canvas = Image.new(mode, (width, height), fill)
    resized = image.convert(mode).resize((inner_width, inner_height), resample=Image.Resampling.LANCZOS)
    canvas.paste(resized, (left, top))
    return canvas


def _outpaint_placement(
    guide_frames,
    guide_mode: str,
    width: int,
    height: int,
    quantize_margins: int,
    selected=None,
    *,
    grid_snap: int = 16,
    max_edge: int = OUTPAINT_MAX_EDGE,
    max_area: int = OUTPAINT_MAX_AREA,
    outpaint_enabled: bool | None = None,
    outpaint_fit_aspect: bool | None = None,
    outpaint_margins=None,
    expand_outward: bool = False,
):
    """Compute spatial outpainting margins, expanded canvas size, and inner box."""
    import math
    from shared.utils.utils import get_outpainting_frame_location, resolve_outpainting_dims
    if outpaint_enabled is False:
        return None
    if guide_mode not in H3_OUTPAINT_GUIDE_MODES or not guide_frames:
        return None
    source_width, source_height = guide_frames[0].size
    if source_width <= 0 or source_height <= 0:
        return None

    raw_margins = [min(200.0, max(0.0, float(v))) for v in (outpaint_margins or (0.0, 0.0, 0.0, 0.0))]
    if len(raw_margins) != 4:
        raw_margins = [0.0, 0.0, 0.0, 0.0]

    use_outward = bool(
        expand_outward
        or outpaint_enabled is not None
        or outpaint_fit_aspect is not None
        or outpaint_margins is not None
    )
    if not use_outward:
        if selected is not None and not any(resolve_outpainting_dims(source_height, source_width, [0.0, 0.0, 0.0, 0.0], f"{selected[0]}:{selected[1]}")):
            return None
        dims = [float(v) for v in resolve_outpainting_dims(source_height, source_width, [0.0, 0.0, 0.0, 0.0], f"{width}:{height}")]
        if not any(dims):
            return None
        inner_height, inner_width, top, left = get_outpainting_frame_location(height, width, dims, 1, quantize_margins=quantize_margins)
        return {"dims": dims, "inner": (inner_height, inner_width), "top": top, "left": left, "width": width, "height": height}

    fit_aspect = True if outpaint_fit_aspect is None else bool(outpaint_fit_aspect)
    if fit_aspect:
        aspect_ref = selected if selected is not None else (width, height)
        if not any(raw_margins) and aspect_ref[0] > 0 and aspect_ref[1] > 0:
            src_ratio = source_width / source_height
            tgt_ratio = aspect_ref[0] / aspect_ref[1]
            if abs(src_ratio - tgt_ratio) / tgt_ratio <= OUTPAINT_ASPECT_TOLERANCE:
                return None
        dims = [float(v) for v in resolve_outpainting_dims(source_height, source_width, raw_margins, f"{aspect_ref[0]}:{aspect_ref[1]}")]
    else:
        dims = raw_margins
    if not any(v > 0.0 for v in dims):
        return None

    raw_h = source_height * (100.0 + dims[0] + dims[1]) / 100.0
    raw_w = source_width * (100.0 + dims[2] + dims[3]) / 100.0
    raw_area = raw_w * raw_h
    if raw_area <= 0.0:
        return None
    target_area = max(1, int(width) * int(height))
    edge_limit = max(int(max_edge), int(width), int(height))
    area_limit = max(target_area, int(max_area))
    scale = 1.0
    if raw_area < target_area:
        scale = math.sqrt(target_area / raw_area)
    if max(raw_w * scale, raw_h * scale) > edge_limit or (raw_area * scale * scale) > area_limit:
        scale = min(
            scale if raw_area < target_area else 1.0,
            edge_limit / max(raw_w, raw_h),
            math.sqrt(area_limit / raw_area),
        )
    snap = max(16, int(grid_snap))
    min_side = max(64, snap)
    out_w = min(edge_limit, _round_half_up_grid(raw_w * scale, snap, min_side))
    out_h = min(edge_limit, _round_half_up_grid(raw_h * scale, snap, min_side))
    while out_w * out_h > area_limit and (out_w > min_side or out_h > min_side):
        if out_w >= out_h and out_w > min_side:
            out_w -= snap
        else:
            out_h -= snap

    inner_height, inner_width, top, left = get_outpainting_frame_location(out_h, out_w, dims, 1, quantize_margins=quantize_margins)
    if inner_height >= out_h and inner_width >= out_w:
        return None
    return {"dims": dims, "inner": (inner_height, inner_width), "top": top, "left": left, "width": out_w, "height": out_h}


def _ltx_outpaint_adapter(job: dict, family: str) -> list[dict]:
    """Z-670: the outpaint IC-LoRA the job takes when the LTX expansion applies, else []."""
    guides = [b64 for b64 in (job.get("guide_frames") or []) if b64]
    guide_mode = (job.get("guide_mode") or "").strip().upper()
    if family not in LTX_OUTPAINT_FAMILIES or not guides or guide_mode not in H3_OUTPAINT_GUIDE_MODES:
        return []
    if job.get("outpaint_enabled") is False:
        return []
    selected = tuple(int(v) for v in (job.get("resolution") or "1280x720").lower().split("x", 1))
    width, height = served_size(family, *selected)
    if (
        _ltx_outpaint_placement(
            [_load_image_bytes(guides[0], None)],
            family,
            guide_mode,
            width,
            height,
            selected,
            outpaint_enabled=job.get("outpaint_enabled"),
            outpaint_fit_aspect=job.get("outpaint_fit_aspect"),
            outpaint_margins=job.get("outpaint_margins"),
            expand_outward=True,
        )
        is None
    ):
        return []
    return [{"name": LTX_OUTPAINT_ADAPTER, "strength": 1.0}]


def _h3_canvas_tensor(picture, width: int, height: int, placement):
    """Z-669: one picture as (3, H, W) on the outpainting canvas: the source resized into the inner box, grey (127.5,
    which is 0.0 after normalisation) around it. The border is the area the outpainting mask makes editable."""
    import numpy as np
    import torch
    inner_height, inner_width = placement["inner"]
    top, left = placement["top"], placement["left"]
    canvas = np.full((height, width, 3), 127.5, dtype=np.float32)
    canvas[top:top + inner_height, left:left + inner_width] = np.asarray(
        picture.convert("RGB").resize((inner_width, inner_height)), dtype=np.float32)
    return (torch.from_numpy(canvas) / 127.5 - 1.0).permute(2, 0, 1)


def _conditioning_tensors(end_image, guide_frames, width: int, height: int, guide_stride: int | None = None,
                          placement=None):
    """The rack's extra conditioning as the pipelines take it: a last frame (3, H, W) and a guide clip
    (3, T, H, W) - the layout the Wan, H3 and LTX pipelines read (`input_frames`).

    ``guide_stride`` (Z-665): when given, the clip is cut to the largest 1 + stride*k pictures and the kept pictures are
    picked evenly, first and last included (``guide_clip``). The LTX video encoder takes only 1 + 8k frames."""
    import torch

    def picture(image):     # Z-669: on the outpainting canvas when the H3 placement gives one; plain otherwise (unchanged)
        if placement is None:
            return _image_tensor(image, width, height, frame=False)
        return _h3_canvas_tensor(image, width, height, placement)

    end = picture(end_image) if end_image is not None else None
    # Z-438: each picture is (3, H, W); stacking them on dimension 1 gives (3, T, H, W). The old call stacked pictures that were
    # already (3, 1, H, W) and produced (3, T, 1, H, W), which the pipelines' video reader rejects.
    guide = (torch.stack([picture(frame) for frame in guide_frames], dim=1)
             if guide_frames else None)
    if guide is not None and guide_stride:
        sent = guide.shape[1]
        picked = _guide_clip.guide_indices(sent, _guide_clip.snap_guide_count(sent, guide_stride))
        guide = guide.index_select(1, torch.tensor(picked, dtype=torch.long, device=guide.device))
    return end, guide


def continuation_prefix(job: dict, family: str, width: int, height: int):
    """M458 Z-646: the continuation prefix as the H3 and LTX engines read it, or (None, None) when the job names no source.

    The source is an upload (``continue_source`` "upload": ``continue_video_b64`` is written to a scratch file first) or the
    file the gateway resolved (``continue_video_path``: a path, or the newest video for Continue Last Video). The plan is
    ``continuation.prefix_indices`` (torch-free); this reads those frames and returns ``(3, K, H, W)`` normalised as
    ``_image_tensor`` does, plus the record the receipt carries. Both engines read the FIRST frames of ``input_video``, so
    the tail of the truncated source is what they are handed."""
    source = job.get("continue_source")
    if not source:
        return None, None
    import tempfile
    import numpy as np
    import torch
    from PIL import Image
    from . import continuation as cont_plan
    from . import exporter
    dst_fps = float(FAMILY_SPECS[family]["fps"])
    scratch = None
    try:
        if source == "upload":
            payload = str(job.get("continue_video_b64") or "")
            payload = payload.split(",", 1)[1] if payload.startswith("data:") else payload
            scratch = tempfile.NamedTemporaryFile(suffix=".mkv", delete=False)
            scratch.write(base64.b64decode(payload))
            scratch.close()
            path = Path(scratch.name)
        else:
            path = Path(str(job["continue_video_path"]))
        src_fps = exporter.probe_video(path)["fps"]
        total = sum(1 for _ in exporter.decode_video_frames(path))
        truncate = int(job.get("continue_truncate") or 0)
        indices = cont_plan.prefix_indices(total, truncate, src_fps, dst_fps)
        if not indices:
            raise ValueError(f"the continuation source has {total} frames and its truncation leaves none to continue")
        wanted, held, last = set(indices), {}, max(indices)
        for i, frame in enumerate(exporter.decode_video_frames(path)):
            if i in wanted:
                held[i] = np.array(frame, copy=True)
            if i >= last:
                break
        frames = [_image_tensor(Image.fromarray(held[i]), width, height, frame=False) for i in indices]
        record = {"continue_source": source, "continue_truncate": truncate, "continue_source_frames": total,
                  "continue_prefix_frames": len(indices), "continue_source_fps": src_fps}
        return torch.stack(frames, dim=1), record
    finally:
        if scratch is not None:
            Path(scratch.name).unlink(missing_ok=True)


RGBA_LEAD = "This is an RGBA image with transparency."
RGBA_TAIL = "The image has alpha channel and the background is transparent."


def rgba_prompt(prompt: str) -> str:
    """Qwen Image 2.1 only draws transparency when the prompt asks for it in the words it was trained on:
    an opening line naming an RGBA image, the subject, and a closing line about the alpha channel.

    The two lines are always the trained ones, never a paraphrase: a Prompt+ rewrite that mentions an "RGBA
    image" somewhere in its last sentence does not count, the picture it describes is drawn opaque.
    Idempotent: lines the text already opens and closes with are taken off and put back once."""
    text = (prompt or "").strip()
    if text.lower().startswith(RGBA_LEAD.lower()):
        text = text[len(RGBA_LEAD):].strip()
    if text.lower().endswith(RGBA_TAIL.lower()):
        text = text[:-len(RGBA_TAIL)].strip()
    if text and text[-1] not in ".!?\"'":
        text += "."
    return " ".join(part for part in (RGBA_LEAD, text, RGBA_TAIL) if part)


def has_transparency(frame, minimum: float = 0.005) -> bool:
    """True when an (H, W, 4) picture has a real transparent area: at least ``minimum`` of its pixels are
    (nearly) clear. An RGBA file whose alpha is solid is an opaque picture that merely carries the channel."""
    import numpy as np
    arr = np.asarray(frame)
    if arr.ndim != 3 or arr.shape[2] != 4:
        return False
    return float((arr[..., 3] < 16).mean()) >= minimum


def image_planes_to_frames(result) -> list:
    """Qwen Image 2.1 output, uint8 planes (C, B, H, W) with C = 3 (RGB) or 4 (RGBA) -> one (H, W, C) array per image."""
    import numpy as np
    arr = result.detach().cpu().numpy() if hasattr(result, "detach") else np.asarray(result)
    if arr.ndim != 4 or arr.shape[0] not in (3, 4):
        raise ValueError(f"unrecognised image tensor shape {arr.shape}")
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).round().astype(np.uint8)
    return [np.ascontiguousarray(np.transpose(arr[:, b], (1, 2, 0))) for b in range(arr.shape[1])]


# Latent previews. Every latent space has a published linear map from its channels to RGB; projecting
# through it gives a picture that sharpens as the job runs. (family -> (factor table, table key))
_PREVIEW_TABLES = {
    "wan22": ("wan", "i2v_2_2"),
    "h3_eros": ("minimax_h3", None), "h3_fl2va": ("minimax_h3", None),
    "h3_fl2va_w4a8": ("minimax_h3", None), "h3_fasth3_omni_w4a8": ("minimax_h3", None),
    "h3_ref2va_w4a8": ("minimax_h3", None), "h3_ref2va": ("minimax_h3", None),
    "ltx25_uncensored": ("ltx2", "ltx2_22B"), "ltx23_uncensored": ("ltx2", "ltx2_22B"),
    "h3_fasth3_omni": ("minimax_h3", None), "h3_fasth3_omni_w4a8": ("minimax_h3", None),
    "ltx25_distilled": ("ltx2", "ltx2_22B"), "ltx23_distilled": ("ltx2", "ltx2_22B"), "sulphur": ("ltx2", "ltx2_22B"),
    "krea_noct": ("qwen", None), "krea2_turbo": ("qwen", None), "krea2_raw": ("qwen", None),
}


def _preview_factors(family: str):
    """(weights (C, 3), bias (3,)) float32 arrays that turn a latent of this family into RGB, or None."""
    import numpy as np
    try:
        if family.startswith("qwen21"):
            from models.qwen21.rgb_factors import RGB_BIAS, RGB_FACTORS
            weights, bias = RGB_FACTORS, RGB_BIAS
        elif family in _PREVIEW_TABLES:
            from shared.RGB_factors import get_rgb_factors
            weights, bias = get_rgb_factors(*_PREVIEW_TABLES[family])
        else:
            return None
        return np.asarray(weights, dtype=np.float32), np.asarray(bias, dtype=np.float32)
    except Exception:
        return None


def _project_latent(latent, factors):
    """(C, T, H, W) latent (or (C, H, W)) -> (H, W, 3) uint8 through the family's channel map, taken at the
    middle latent frame; None when the channel count does not fit the table."""
    import numpy as np
    weights, bias = factors
    tensor = latent.detach() if hasattr(latent, "detach") else np.asarray(latent)
    if tensor.ndim == 5:                                   # a batch axis in front
        tensor = tensor[0]
    if tensor.ndim == 3:
        tensor = tensor[:, None]
    if tensor.ndim != 4 or int(tensor.shape[0]) != weights.shape[0]:
        return None
    plane = tensor[:, int(tensor.shape[1]) // 2]                                # (C, H, W)
    plane = plane.float().cpu().numpy() if hasattr(plane, "cpu") else np.asarray(plane, dtype=np.float32)
    rgb = np.tensordot(plane, weights, axes=([0], [0])) + bias                  # (H, W, 3)
    return np.clip((rgb + 1.0) * 127.5, 0, 255).astype(np.uint8)


def _preview_webp(preview, factors=None) -> bytes | None:
    """Callback preview tensor -> 256x256 WebP. A latent of a family with a channel map is projected to colour;
    RGB-ish float tensors render directly; any other latent falls back to the worker's latent renderer."""
    import numpy as np
    from PIL import Image
    from .preview import encode_latent_webp
    if factors is not None:
        try:
            picture = _project_latent(preview, factors)
        except Exception:
            picture = None
        if picture is not None:
            image = Image.fromarray(picture).resize((config.LATENT_PREVIEW_SIZE, config.LATENT_PREVIEW_SIZE), Image.BILINEAR)
            buf = io.BytesIO()
            image.save(buf, format="WEBP", quality=config.LATENT_PREVIEW_QUALITY, method=4)
            return buf.getvalue()
    try:
        tensor = preview
        if hasattr(tensor, "detach"):
            tensor = tensor.detach()
        arr = tensor.cpu().float().numpy() if hasattr(tensor, "cpu") else np.asarray(tensor, dtype=np.float32)
    except Exception:
        return None
    if arr.ndim == 3 and arr.shape[0] in (1, 3):
        arr = np.transpose(arr, (1, 2, 0))
    if arr.ndim == 3 and arr.shape[-1] in (1, 3):
        lo, hi = float(arr.min()), float(arr.max())
        if hi <= lo:
            return encode_latent_webp(arr[..., 0])
        img = ((arr - lo) / (hi - lo) * 255.0).clip(0, 255).astype(np.uint8)
        if img.shape[-1] == 1:
            img = img[..., 0]
        image = Image.fromarray(img).resize((config.LATENT_PREVIEW_SIZE, config.LATENT_PREVIEW_SIZE), Image.BILINEAR)
        buf = io.BytesIO()
        image.save(buf, format="WEBP", quality=config.LATENT_PREVIEW_QUALITY, method=4)
        return buf.getvalue()
    return encode_latent_webp(arr)


def pipeline_output(result, cancelled: bool = False):
    """``(x, audio)`` of what a family's ``pipeline.generate`` answered.

    A pipeline that stopped at the cancel flag answers ``None`` (H3's ``_return_none_on_interrupt``, the LTX pipeline's
    ``if self._interrupt: return None``, Krea's interrupt returns, Wan's and Qwen's own paths): that is a cancelled job,
    not a clip, and it is mapped to :class:`GenerationCancelled` here so that ``_to_frame_list`` never sees it. A Cancel
    on an H3 job used to end in ``TypeError: float() argument must be a string or a real number, not 'NoneType'`` out of
    ``_to_frame_list``, and the job was reported as failed where it should have said cancelled. An answer that is a dict
    carries the video in ``x`` and the soundtrack in ``audio``; anything else is the video itself. A dict that holds no
    ``x`` is a cancel when the flag is set (``cancelled``) and an error otherwise.
    """
    if result is None:
        raise GenerationCancelled()
    if not isinstance(result, dict):
        return result, None
    x = result.get("x")
    if x is None:
        if cancelled:
            raise GenerationCancelled()
        raise RuntimeError("the pipeline answered without a video (its result holds no 'x')")
    return x, result.get("audio")


def _to_frame_list(result_x) -> list:
    """Pipeline output -> list of (H, W, 3) uint8 numpy frames.

    Accepts uint8/float tensors or ndarrays in any of the layouts the four
    families produce: channels-first (C, T, H, W) / (C, H, W), batch-first
    (1, C, T, H, W), or the LTX VAE's frame-first channels-last (T, H, W, 3).
    Floats are assumed to span [-1, 1] when negative values are present.
    """
    import numpy as np
    tensor = result_x
    if hasattr(tensor, "detach"):
        tensor = tensor.detach().cpu()
    arr = tensor.numpy() if hasattr(tensor, "numpy") else np.asarray(tensor)
    if arr.dtype != np.uint8:
        if float(arr.min()) < 0:
            arr = (arr + 1.0) * 127.5
        arr = np.clip(arr, 0, 255).round().astype(np.uint8)
    if arr.ndim == 4 and arr.shape[0] == 1:            # (1, ...) batch squeeze
        arr = arr[0]
    if arr.ndim == 4:
        if arr.shape[-1] == 3:                          # (T, H, W, 3): LTX VAE decode
            return [arr[t] for t in range(arr.shape[0])]
        if arr.shape[0] == 3:                           # (C, T, H, W): Wan / H3 / Krea
            return [np.transpose(arr[:, t], (1, 2, 0)) for t in range(arr.shape[1])]
        if arr.shape[1] == 3:                           # (T, C, H, W)
            return [np.transpose(arr[t], (1, 2, 0)) for t in range(arr.shape[0])]
        raise ValueError(f"unrecognised output tensor shape {arr.shape}")
    if arr.ndim == 3:
        if arr.shape[-1] == 3:                          # (H, W, 3)
            return [arr]
        if arr.shape[0] == 3:                           # (C, H, W): single still
            return [np.transpose(arr, (1, 2, 0))]
    raise ValueError(f"unrecognised output tensor shape {arr.shape}")


def fill_conditioning_frame(frames: list) -> list:
    """Wan 2.2 is an image-to-video checkpoint. With no start image the pipeline conditions the first
    frame on an all-zero picture, so a text-only clip opens on one black frame (measured: mean luma
    0.1 against about 48 for every other frame). The second frame is the first real picture; repeat
    it at the front. The frame count stays the same."""
    if len(frames) < 2:
        return list(frames)
    return [frames[1], *frames[1:]]


PROMPT_PLUS_FAMILIES = tuple(FAMILY_SPECS.keys())        # all supported families have prompt enhancer support

# The Director's camera moves (studio Z-028), as the words the video families were trained to follow. A move is
# conditioning, not a parameter: Wan 2.2 and LTX read a camera instruction out of the prompt, so the move is
# appended after what the user wrote and never replaces it. "static" is the absence of a move (a shot that
# holds) and an id this build does not know is dropped rather than guessed at.
CAMERA_MOTION_TOKENS = {
    "pan_left": "camera pans left",
    "pan_right": "camera pans right",
    "tilt_up": "camera tilts up",
    "tilt_down": "camera tilts down",
    "zoom_in": "camera pushes in",
    "zoom_out": "camera pulls out",
    "roll_cw": "camera rolls clockwise",
    "roll_ccw": "camera rolls counter-clockwise",
    "orbit_left": "camera orbits left around the subject",
    "orbit_right": "camera orbits right around the subject",
}


def camera_motion_prompt(prompt: str, motion: str | None) -> str:
    """The prompt with the camera move appended, or the prompt unchanged when there is no move to make.

    Idempotent: a prompt that already ends with the same clause is left alone, so a Regenerate of an animated
    shot does not stack the instruction."""
    tokens = CAMERA_MOTION_TOKENS.get(str(motion or "").strip().lower())
    if not tokens:
        return prompt
    text = (prompt or "").strip()
    if not text:
        return tokens
    if text.lower().endswith(tokens):
        return text
    return f"{text}, {tokens}"


def prompt_video_seconds(family: str, job: dict) -> float | None:
    """Z-648: the clip length this job renders, in seconds, for the Prompt+ writer. The frame count the family
    renders (snap_frames on the request, the same grid the pipeline uses) over the family's fps, so the writer
    is told the length the video will have. None for an image family: it has no clip length to write."""
    spec = FAMILY_SPECS.get(family, {})
    fps = float(spec.get("fps") or 0.0)
    if spec.get("kind") != "video" or fps <= 0:
        return None
    return round(snap_frames(family, job.get("frames")) / fps, 3)

def fold_camera_move(job: dict) -> dict:
    """The job with its camera move folded into its prompt, for a native route that takes the move (``RouteDecision.camera_motion``, M1-048).

    The move is conditioning, not a parameter (``camera_motion_prompt``): the old worker appends its words to the prompt before the text encoder reads it, and the
    core has no camera input (``validate_two_stage_job`` and ``validate_h3_job`` refuse every move but static). A native route that takes the move does what the
    worker does, at the one place every text stage reads from: the prompt the pre-stage tokenises or encodes (the core's own text stage, the worker's encoder,
    the H3 encoders) already has the words in it, and the field the core would refuse is cleared, so the core is not told of a move it has no input for. An id
    this build does not know is dropped, as the worker drops it (and cleared, so the core is not sent a word it would refuse). ``_camera_record`` keeps what was
    typed, what was encoded and the words used, for the receipt (``stamp_camera_record``). A job with no move, or the still camera, is returned as it came."""
    move = str(job.get("camera_motion") or "").strip().lower()
    if not move or move == "static":
        return job
    typed = job.get("prompt") or ""
    encoded = camera_motion_prompt(typed, move)
    record = {"move": move, "words": CAMERA_MOTION_TOKENS.get(move), "applied": move in CAMERA_MOTION_TOKENS,
              "prompt_typed": typed, "prompt_encoded": encoded, "already_in_prompt": move in CAMERA_MOTION_TOKENS and encoded == typed.strip() and bool(typed.strip())}
    return {**job, "prompt": encoded, "camera_motion": "", "_camera_record": record}


def stamp_camera_record(result, job: dict):
    """M1-048: put the job's camera-move record on its result as ``camera_move`` when a native route folded one into the prompt. A job with no move leaves the
    result as it was (the key is absent), and a result that is not a dict is returned untouched."""
    if isinstance(result, dict) and job.get("_camera_record"):
        result["camera_move"] = job["_camera_record"]
    return result


def _prompt_plus_stage(family: str, job: dict, prompt: str, seed: int, cancel_flag, emit, vram_sample,
                       cutout: bool = False) -> dict:
    """Run the Prompt+ stage when the job asked for it and the family has one.

    ``cutout``: the picture is drawn on a transparent background, so the writer is told to describe the
    subject alone.

    Never fatal: when the language model cannot run, the job renders with the original prompt and the outcome
    carries the reason, the same way every optional Composer feature reports itself. Cancelling is the one
    exception and propagates."""
    outcome = {"prompt": prompt, "applied": False, "seconds": None, "notes": []}
    if not job.get("prompt_enhancer") or family not in PROMPT_PLUS_FAMILIES:
        return outcome
    from . import prompt_plus
    job_id = job["job_id"]

    def sample() -> tuple[float, float]:
        try:
            return vram_sample()
        except Exception:
            return 0.0, 0.0

    def note(message: str) -> None:
        used_mb, shared_mb = sample()
        emit({"event": "model_load", "job_id": job_id, "phase": message,
              "vram_dedicated_mb": round(used_mb, 1), "vram_shared_mb": round(shared_mb, 3)})

    def progress(done: int, total: int, title: str) -> None:
        used_mb, shared_mb = sample()
        emit({"event": "step_progress", "job_id": job_id, "step": done, "total_steps": total,
              "step_time_s": 0.0, "eta_seconds": 0.0, "vram_dedicated_mb": round(used_mb, 1),
              "vram_shared_mb": round(shared_mb, 3), "status": "enhancing", "phase": title, "pass_no": 0})

    # If the prompt is already structured or accepted from Prompt+, don't re-run and overwrite it
    stripped = (prompt or "").strip()
    if stripped.startswith("integrated_multimodal_description:") or \
       stripped.startswith("overall_soundscape:") or \
       stripped.startswith("<Picture 1>"):
        return {"prompt": prompt, "applied": True, "seconds": 0.0, "notes": ["Using accepted Prompt+ rewrite"]}

    image = _load_image_bytes(job.get("image_b64"), job.get("image_path"))
    try:
        kind = FAMILY_SPECS.get(family, {}).get("kind", "image")
        is_i2v = bool(image is not None or job.get("image_b64") or job.get("image_path"))
        written = prompt_plus.rewrite(prompt, seed, cancel_flag, progress, note, cutout=cutout,
                                      family=family, kind=kind, is_i2v=is_i2v, image=image,
                                      duration_seconds=prompt_video_seconds(family, job))
    except prompt_plus.PromptPlusUnavailable as exc:
        outcome["notes"].append(f"Prompt+ could not run ({exc}); the original prompt was used")
        return outcome
    outcome.update(prompt=written["text"], applied=True, seconds=written["seconds"])
    return outcome


# Z-665 pass-through (A). The LTX generate() was never told which adapters are active, so a Studio control
# clip could not reach the reference-latent path: that path's factor comes from an IC-LoRA "-refN" name in
# loras_selected, and the phase-2 IC-LoRA rule reads loras_slists. Stage 1 runs the strength the user set; an
# IC-LoRA runs stage 2 at IC_LORA_PHASE2_MULTIPLIER (0 for the stacked arm of the Z-665 re-run, msg-522, so
# stage 2 runs as it does with no adapter). Adapters that are not IC-LoRAs keep their load-time strength and
# no slists, as before. The record names what the pipeline was handed.
IC_LORA_PHASE2_MULTIPLIER = 0.0


def ltx_adapter_steering(attached, phase2_multiplier: float = IC_LORA_PHASE2_MULTIPLIER):
    """(loras_selected, loras_slists, record) the LTX generate() is handed for the attached adapters.

    With no adapter the call is exactly what it was: (None, None, record). Torch-free, so the probe runs it on CPU.
    """
    if not attached:
        return None, None, {"loras_passed": [], "ic_lora_phase2_multiplier": None}
    from models.ltx2.lora_utils import is_ic_lora_filename     # worker side: the engine's own filename rule
    paths = [str(entry["path"]) for entry in attached]
    names = [str(entry["name"]) for entry in attached]
    is_ic = [is_ic_lora_filename(path) for path in paths]
    slists = None
    phase2 = None
    if any(is_ic):
        phase1 = [float(entry["strength"]) for entry in attached]
        phase2_values = [float(phase2_multiplier) if ic else value for ic, value in zip(is_ic, phase1)]
        slists = {"phase1": phase1, "phase2": phase2_values, "phase3": list(phase2_values),
                  "shared": [False] * len(attached)}
        phase2 = float(phase2_multiplier)
    return paths, slists, {"loras_passed": names, "ic_lora_phase2_multiplier": phase2}


def _ltx_ic_factor(loras_selected) -> int:
    """The downscale factor the pipeline will take: the engine's own rule, or 1 (the keyframe path) with no IC-LoRA."""
    if not loras_selected:
        return 1
    from models.ltx2.ltx2 import _infer_ic_lora_downscale_factor     # worker side; the same function the pipeline calls
    return _infer_ic_lora_downscale_factor(loras_selected) or 1


def generate(handle: dict, job: dict, cancel_flag, emit, vram_sample,
             stage: dict | None = None) -> dict:
    """Run one generation and report what the profile actually attached (Z-215, pinned
    at the attach site per Z-223).

    The family body (``_generate_family``) returns the render result; this wrapper
    stamps ``loras_applied`` onto it from the attach site - ``_profile_pipe`` recorded
    the ordered set on the profile object it returned (``_loras_applied``), which is
    the one record of what the memory manager was actually handed. ``handle["loras"]``
    (what ``ensure`` decided to pass) is the fallback when the profile carries no
    record - a loader without a loras parameter. ``[{name, strength}]`` in the named
    order, so every family's receipt says what was attached instead of "not attached";
    a family whose loader takes no adapter set reports an empty list and the
    not-attached note becomes truthful rather than reflexive."""
    result = _generate_family(handle, job, cancel_flag, emit, vram_sample, stage)
    if isinstance(result, dict) and "loras_applied" not in result:
        profile = handle.get("offloadobj")
        recorded = getattr(profile, "_loras_applied", None)
        if recorded is None:
            recorded = handle.get("loras") or []
        result["loras_applied"] = [{"name": entry["name"], "strength": entry["strength"]}
                                   for entry in recorded]
    return result


def _solver_for(job: dict, defaults: dict) -> str:
    """Z-380: the sampler a legacy pipeline call runs: the one the request named (the gateway checked it against
    :data:`FAMILY_SOLVERS` before a job existed), else the family's own. A request that names none runs exactly
    what it ran before the key existed."""
    return job.get("solver") or defaults["solver"]


def _generate_family(handle: dict, job: dict, cancel_flag, emit, vram_sample, stage: dict | None = None) -> dict:
    """Run one generation on a loaded family handle.

    Emits ``step_progress`` / ``latent_frame`` events through ``emit`` and returns
    ``{"frames": [(H, W, 3) uint8], "fps", "audio", "audio_sample_rate", ...}``.
    Raises :class:`GenerationCancelled` when the cancel flag is observed (a pipeline that
    stops at the flag returns ``None`` from its interrupt path, H3, LTX, Krea, Wan and Qwen
    alike; :func:`pipeline_output` and the two ``is None`` guards map that to the same exception).
    """
    import torch
    spec = FAMILY_SPECS[handle["family"]]
    defaults = spec["gen_defaults"]
    pipeline = handle["pipeline"]
    preview_factors = _preview_factors(handle["family"])
    # The pipelines read ``_interrupt`` in their loops, but only the reference orchestrator ever
    # initializes it (False before each run), so a freshly loaded pipeline has no such attribute.
    (pipeline.pipeline if handle["family"] in KREA_FAMILIES else pipeline)._interrupt = False
    prompt = job.get("prompt") or ""
    negative = job.get("negative_prompt") or ""
    # The camera move (studio Z-028) is conditioning the video families follow as prompt tokens. A still-image
    # family has no camera to move, so the field is ignored there rather than polluting its prompt.
    if spec.get("kind", "image") == "video":
        prompt = camera_motion_prompt(prompt, job.get("camera_motion"))
    steps = int(job.get("steps") or spec["steps"])
    width, height = (int(v) for v in (job.get("resolution") or "1280x720").lower().split("x", 1))
    selected_size = (width, height)     # Z-670: the size the user picked, before the family's grid snap
    width, height = served_size(handle["family"], width, height)
    frames_requested = job.get("frames")
    seed = int(job.get("seed") if job.get("seed") is not None else -1)
    if seed < 0:
        import random
        seed = random.randint(0, 2 ** 31 - 1)
    image = _load_image_bytes(job.get("image_b64"), job.get("image_path"),
                              keep_alpha=handle["family"].startswith("qwen21"))
    # The conditioning rack (owner msg-010): a last frame, and a guide clip the studio sampled into pictures.
    # Both stay optional; a family that cannot use one refuses the request at the gateway before a job exists.
    end_image = _load_image_bytes(job.get("image_end_b64"), job.get("image_end_path"))
    guide_frames = [_load_image_bytes(b64, None) for b64 in (job.get("guide_frames") or []) if b64]
    guide_mode = (job.get("guide_mode") or "").strip().upper()
    # A masked repaint (the mask editor's Apply) is sized to the picture it repaints, not to the request's resolution.
    # The gateway has already refused a mask for a family that cannot repaint; this refuses it again for any
    # other caller, since a family that ignored the mask would hand back a picture that has nothing to do with it.
    repaint = None
    if job.get("mask_png") or job.get("base_image_url"):
        if family_features(handle["family"])["inpaint"] != "ready":
            raise ValueError(f"{spec['label']} cannot inpaint")
        repaint = inpaint.plan(job.get("base_image_url") or "", job.get("mask_png") or "", spec["size_snap"])
        width, height = repaint.work

    # The pipelines report through one callback contract:
    #   callback(step_idx, latent, force_refresh, read_state, override_num_inference_steps, pass_no,
    #            preview_meta, denoising_extra, progress_unit, status_prefix, progress_title)
    #   read_state=True        -> abort poll only (the pipeline's interrupt check)
    #   step_idx < 0           -> announcement of a pass / phase and its length. CONSUMED HERE, not
    #                             emitted: it sets `total_steps` for the pass that follows and resets
    #                             the phase counters, and no event of its own reaches the wire. The
    #                             Studio therefore learns a pass's length when its first step reports,
    #                             which is why `step_progress` carries a PER-PHASE `total_steps` and
    #                             why the reader (Z-341's `advanceJobProgress`) accumulates across
    #                             passes. Emitting a `phase_start` event instead is a change to what
    #                             the wire carries and to every reader of it, so it is not done here.
    #   progress_unit None     -> denoising step `step_idx` of the announced pass (2-stage models run two passes)
    #   progress_unit "layers" -> text-encoder layers, "tiles" -> VAE tiles, named by progress_title
    total_steps = [steps]
    state = {"key": None, "done": 0, "last_t": None, "times": [],
             "last_preview": 0.0, "frame_idx": 0, "last_emit": 0.0}
    phase_status = {"layers": "loading", "tiles": "decoding_vae"}
    # Z-183 (P0-3): the receipt's per-step truth. ``state["times"]`` holds the raw deltas of
    # the current phase only; each finished phase's raw deltas move here, keyed by phase, so
    # the generate result can carry them instead of the smoothed 8-step mean the UI gets.
    raw_step_times: dict[str, list[float]] = {}

    def _phase_label(key) -> str:
        unit, title, pass_no = key
        base = title or unit or "denoising"
        return f"{base}#pass{pass_no}" if isinstance(pass_no, int) and pass_no >= 0 else base

    def _flush_raw_phase() -> None:
        """Move the current phase's raw deltas to the accumulator. Idempotent: after a
        flush ``state["times"]`` is empty until the next phase's first step."""
        if state["key"] is not None and state["times"]:
            raw_step_times.setdefault(_phase_label(state["key"]), []).extend(state["times"])
            state["times"] = []

    def _with_raw_steps(result: dict) -> dict:
        _flush_raw_phase()
        result["raw_step_times_s"] = {label: [round(v, 4) for v in times]
                                      for label, times in raw_step_times.items()}
        # Z-654: carry the resolved count (the request's steps, or the family's own default when the request says 0)
        # so the job result reports what the family ran, not what was asked for.
        result["steps"] = steps
        return result

    def callback(step_idx=-1, latent=None, force_refresh=True, read_state=False,
                 override_num_inference_steps=-1, pass_no=-1, preview_meta=None,
                 denoising_extra="", progress_unit=None, status_prefix="", progress_title=None, **_ignored):
        if cancel_flag is not None and cancel_flag.is_set():
            raise GenerationCancelled()
        if read_state:
            return
        now = time.perf_counter()
        key = (progress_unit, progress_title, pass_no)
        if key != state["key"]:                           # a new pass or phase: counters restart
            _flush_raw_phase()
            state.update(key=key, done=0, last_t=now, times=[])
            total_steps[0] = steps if progress_unit is None else total_steps[0]
        if isinstance(override_num_inference_steps, int) and override_num_inference_steps > 0:
            total_steps[0] = override_num_inference_steps
        if step_idx is None or step_idx < 0:
            return
        done = int(step_idx) + 1
        state["done"] = done
        state["times"].append(now - state["last_t"])
        state["last_t"] = now
        if now - state["last_emit"] < 0.1 and done < total_steps[0]:     # cap progress at 10 Hz, never drop a phase's last step
            return
        state["last_emit"] = now
        try:
            used_mb, shared_mb = vram_sample()
        except Exception:
            used_mb, shared_mb = 0.0, 0.0
        window = state["times"][-8:] or [0.0]
        mean_dt = sum(window) / len(window)
        remaining = max(0.0, mean_dt * (total_steps[0] - done))
        emit({"event": "step_progress", "job_id": job["job_id"], "step": done,
              "total_steps": total_steps[0], "step_time_s": round(mean_dt, 4),
              "step_time_raw_s": round(state["times"][-1], 4),
              "eta_seconds": round(remaining, 2), "vram_dedicated_mb": round(used_mb, 1),
              "vram_shared_mb": round(shared_mb, 3),
              "status": phase_status.get(progress_unit, "denoising"),
              "phase": progress_title or "Denoising", "pass_no": pass_no})
        if latent is not None and now - state["last_preview"] >= 1.0 / config.LATENT_PREVIEW_FPS:
            webp = _preview_webp(latent, preview_factors)
            if webp:
                emit({"event": "latent_frame", "job_id": job["job_id"], "step": done,
                      "frame_idx": state["frame_idx"], "webp": webp})
                state["frame_idx"] += 1
                state["last_preview"] = now

    family = handle["family"]
    # A repaint takes the prompt as written, and its picture is opaque: a rewritten prompt would describe a whole
    # scene for what is one region, and the alpha channel has nothing to do with a picture that is pasted back.
    rgba = bool(job.get("rgba")) and family.startswith("qwen21") and repaint is None
    # Prompt+ runs first, under the CPU default device, with its own short-lived memory profile. When a
    # transparent picture is wanted the rewriter is asked for it in the trained words and told to describe
    # the subject alone (cutout=True); left to its own devices it paints a whole scene around the subject and
    # the image model draws that scene opaque. The trained lines go around the rewrite again at the end.
    if stage is None:
        stage = _prompt_plus_stage(family, {**job, "prompt_enhancer": ""} if repaint is not None else job,
                                   rgba_prompt(prompt) if rgba else prompt, seed, cancel_flag, emit, vram_sample,
                                   cutout=rgba)
    prompt = stage["prompt"]
    guide_scale_val = float(job.get("cfg")) if job.get("cfg") is not None and float(job.get("cfg")) > 0 else defaults.get("guide_scale", 1.0)
    denoise_strength_val = float(job.get("denoising_strength")) if job.get("denoising_strength") is not None else 1.0
    previous_device = torch.get_default_device()
    torch.set_default_device("cuda")            # the reference pipelines run under a CUDA default
    try:
        if family == "wan22":
            start = _image_tensor(image, width, height, frame=True) if image is not None else None
            cont, cont_record = continuation_prefix(job, family, width, height)     # M458 fold: the wan22 prefix, or none
            if cont is not None and start is not None:
                # the gateway refuses this (422); both would ride input_video, which is one argument
                raise ValueError("wan22 takes a start picture or a continuation, not both: both ride input_video")
            # Z-187: the multiplier schedule is built from the adapters actually attached
            # (a preset's Lightning pair, the user's stack, or none) - the old call parsed
            # zero adapters, so an attached adapter's schedule was never activated
            from shared.utils.loras_mutipliers import parse_loras_multipliers
            from . import studio_presets
            attached = list(job.get("_attached_loras") or [])
            _nums, loras_slists, _error = parse_loras_multipliers(
                studio_presets.loras_multipliers_string(attached), len(attached), steps,
                nb_phases=defaults["guide_phases"], model_switch_phase=1)
            if _error:
                raise ValueError(f"loras multipliers: {_error}")
            end, control = _conditioning_tensors(end_image, guide_frames, width, height)
            result = pipeline.generate(
                loras_slists=loras_slists,
                input_prompt=prompt, n_prompt=negative,
                input_video=cont if cont is not None else start,
                prefix_frames_count=(cont_record or {}).get("continue_prefix_frames", 0),
                image_end=end, input_frames=control, video_prompt_type=guide_mode,
                width=width, height=height, frame_num=snap_frames(family, frames_requested),
                batch_size=1, shift=defaults["shift"], sample_solver=_solver_for(job, defaults),
                sampling_steps=steps, guide_scale=guide_scale_val,
                guide2_scale=guide_scale_val if defaults.get("guide2_scale") is not None else defaults.get("guide2_scale", 3.5),
                switch_threshold=defaults["switch_threshold"],
                guide_phases=defaults["guide_phases"], model_switch_phase=1, seed=seed,
                callback=callback, offloadobj=handle["offloadobj"], fps=int(spec["fps"]),
                # the orchestrator's UI header hook, called when the high/low expert schedule has phases;
                # the phase label already reaches the progress events through `denoising_extra`
                set_header_text=lambda _text: None,
            )
            if result is None:
                raise GenerationCancelled()
            x = result.get("x") if isinstance(result, dict) else result
            frames = _to_frame_list(x)
            if image is None and cont is None:     # a continuation supplies real footage as the first frame; the fill repairs only the all-zero picture
                frames = fill_conditioning_frame(frames)
            return _with_raw_steps({"frames": frames, "fps": spec["fps"], "audio": None,
                    "audio_sample_rate": None, "family": family, "seed": seed,
                    "width": width, "height": height,
                    "prompt_enhancer_applied": stage["applied"],
                    "prompt_used": prompt if stage["applied"] else None,
                    "prompt_enhancer_seconds": stage["seconds"], "notes": list(stage.get("notes") or []),
                    **(cont_record or {})})
        if family in ("h3_eros", "h3_fl2va", "h3_fasth3_omni") or family.startswith("h3_"):
            placement = _h3_outpaint_placement(
                guide_frames,
                family,
                guide_mode,
                width,
                height,
                outpaint_enabled=job.get("outpaint_enabled"),
                outpaint_fit_aspect=job.get("outpaint_fit_aspect"),
                outpaint_margins=job.get("outpaint_margins"),
                expand_outward=True,
            )     # Z-669: outward expansion, or none
            if placement is not None:
                width, height = placement["width"], placement["height"]
            start = None
            if image is not None:
                start = _h3_canvas_tensor(image, width, height, placement) if placement is not None else _image_tensor(image, width, height, frame=False)
            end, control = _conditioning_tensors(end_image, guide_frames, width, height, placement=placement)
            ref_images, ref_size = _h3_reference_inputs(job, family)     # Z-668: FastH3 reference pictures, or none
            # Z-627: the H3 sparse-attention tau travels with the job; when the field is omitted
            # the H3 profile's own default 1.3 runs, and the result records the tau that actually
            # ran, so a receipt proves the schedule rather than the pipeline's 1.0 fallback.
            attention_sparsity_val = job.get("attention_sparsity")
            attention_sparsity_val = float(attention_sparsity_val) if attention_sparsity_val is not None else 1.3
            _apply_step_cache(pipeline, job, steps)     # M458 Z-642: the Skip Steps first-block cache, or none
            cont, cont_record = continuation_prefix(job, family, width, height)     # M458 Z-646: the prefix, or none
            attached = list(job.get("_attached_loras") or [])
            lora_paths, loras_slists = _build_loras_slists(
                attached, steps, nb_phases=defaults["guide_phases"], model_switch_phase=1
            )
            result = pipeline.generate(
                input_prompt=prompt, image_start=start, image_end=end,
                input_frames=control, video_prompt_type=guide_mode,
                outpainting_dims=placement["dims"] if placement is not None else None,     # Z-669: the margins; None = no expansion
                input_ref_images=ref_images, image_refs_relative_size=ref_size,     # Z-668: FastH3 only; None and 100 elsewhere
                frame_num=snap_frames(family, frames_requested), height=height, width=width,
                shift=defaults["shift"], sampling_steps=steps, seed=seed,
                sample_solver=_solver_for(job, defaults), guide_phases=defaults["guide_phases"],
                guide_scale=guide_scale_val, fps=int(spec["fps"]),
                attention_sparsity=attention_sparsity_val,
                loras_selected=lora_paths, loras_slists=loras_slists,
                input_video=cont, prefix_frames_count=(cont_record or {}).get("continue_prefix_frames", 0),
                callback=callback,
            )
            x, audio = pipeline_output(result, cancel_flag is not None and cancel_flag.is_set())
            step_record = step_cache_record(getattr(pipeline.transformer, "cache", None))   # M458 Z-642 read-back
            return _with_raw_steps({"frames": _to_frame_list(x), "fps": spec["fps"], "audio": audio,
                    "audio_sample_rate": spec.get("audio_sample_rate"), "family": family,
                    "seed": seed, "width": width, "height": height,
                    "outpaint_applied": placement is not None,
                    "attention_sparsity": attention_sparsity_val,
                    "prompt_enhancer_applied": stage["applied"],
                    "prompt_used": prompt if stage["applied"] else None,
                    "prompt_enhancer_seconds": stage["seconds"], "notes": list(stage.get("notes") or []),
                    **step_record, **(cont_record or {}),
                    **(job.get("_reference_record") or {})})     # Z-671 (msg-568): FastH3 only; absent on every other family
        if family.startswith("ltx") or family == "sulphur":
            placement = _ltx_outpaint_placement(
                guide_frames,
                family,
                guide_mode,
                width,
                height,
                selected_size,
                outpaint_enabled=job.get("outpaint_enabled"),
                outpaint_fit_aspect=job.get("outpaint_fit_aspect"),
                outpaint_margins=job.get("outpaint_margins"),
                expand_outward=True,
            )     # Z-670: outward expansion, or none
            if placement is not None:
                width, height = placement["width"], placement["height"]
            start = None
            if image is not None:
                start = _h3_canvas_tensor(image, width, height, placement) if placement is not None else _image_tensor(image, width, height, frame=False)
            # Z-665: the LTX video encoder takes 1 + 8k guide pictures; the cut is recorded on the job (guide_plan)
            end, control = _conditioning_tensors(end_image, guide_frames, width, height, guide_stride=_guide_clip.LTX_STRIDE, placement=placement)
            guide_record = _guide_clip.guide_plan(len(guide_frames), _guide_clip.LTX_STRIDE) if guide_frames else {}
            cont, cont_record = continuation_prefix(job, family, width, height)     # M458 Z-646: the prefix, or none
            cont_record = {**(cont_record or {}), **guide_record}                   # Z-665: the cut rides the job's record
            # Z-665 pass-through: the adapters the profile attached, named to the pipeline; the record names the factor it takes
            steer_paths, steer_slists, steer_record = ltx_adapter_steering(list(job.get("_attached_loras") or []))
            steer_record = {**steer_record, "ic_lora_downscale_factor": _ltx_ic_factor(steer_paths)}
            cont_record = {**cont_record, **steer_record}
            result = pipeline.generate(
                input_prompt=prompt, n_prompt=negative, image_start=start, image_end=end,
                input_frames=control, video_prompt_type=guide_mode,
                sampling_steps=steps, frame_num=snap_frames(family, frames_requested),
                height=height, width=width, fps=spec["fps"], seed=seed,
                loras_selected=steer_paths, loras_slists=steer_slists,
                sample_solver=_solver_for(job, defaults), guide_scale=guide_scale_val,
                guide_phases=defaults["guide_phases"],
                alt_guide_scale=defaults.get("alt_guide_scale", 1.0),
                alt_scale=defaults.get("alt_scale", 0.0),
                input_video=cont, prefix_frames_count=(cont_record or {}).get("continue_prefix_frames", 0),
                input_video_strength=(1.0 if cont is not None else denoise_strength_val),   # the prefix is the source: full conditioning
                denoising_strength=denoise_strength_val, masking_strength=0.0,
                callback=callback,
                **({"outpainting_dims": placement["dims"]} if placement is not None else {}),     # Z-670: the margins; no kwarg = no expansion
            )
            x, audio = pipeline_output(result, cancel_flag is not None and cancel_flag.is_set())
            return _with_raw_steps({"frames": _to_frame_list(x), "fps": spec["fps"], "audio": audio,
                    "audio_sample_rate": spec.get("audio_sample_rate"), "family": family,
                    "seed": seed, "width": width, "height": height,
                    "outpaint_applied": placement is not None,
                    "prompt_enhancer_applied": stage["applied"],
                    "prompt_used": prompt if stage["applied"] else None,
                    "prompt_enhancer_seconds": stage["seconds"], "notes": list(stage.get("notes") or []),
                    **(cont_record or {}),
                    **_stage_route_record(result)})     # Z-677 (msg-570): the LTX stage route, when the engine reports it
        if family in ("krea_noct", "krea2_turbo", "krea2_raw"):
            # one call for the three Krea 2 checkpoints: the reference pipeline reads "turbo" from the
            # base model type (it forces CFG 1 and its own schedule) and "raw" from the same field (it
            # keeps the CFG the request asked for)
            extra_img = {}
            notes = list(stage.get("notes") or [])
            attached = list(job.get("_attached_loras") or [])
            _, loras_slists = _build_loras_slists(attached, steps)
            raw_refs = [r for r in (job.get("krea_ref_images") or []) if r]
            ref_mode = (job.get("krea_ref_mode") or "").strip().upper()
            raw_pose = job.get("krea_pose_image")
            pose_mode = (job.get("krea_pose_mode") or "").strip().upper()
            if raw_refs or raw_pose:
                krea_refs = []
                if raw_pose:
                    pose_img = _load_ref_image(raw_pose)
                    if pose_mode != "V":
                        from .krea_pose import extract_openpose
                        pose_img = extract_openpose(pose_img, width, height)
                    krea_refs.append(pose_img)
                for ref_src in raw_refs:
                    krea_refs.append(_load_ref_image(ref_src))
                vpt = "KI" if raw_pose else (ref_mode if ref_mode in ("KI", "I") else "KI")
                extra_img = {
                    "input_ref_images": krea_refs,
                    "video_prompt_type": vpt,
                    "denoising_strength": denoise_strength_val,
                }
                if image is not None:
                    extra_img["input_frames"] = image
            elif image is not None:
                # In-context reference token concatenation (`input_ref_images` / `video_prompt_type="I"`)
                # adds frame-1 latents alongside the target canvas and requires a Krea 2 Edit/Style/Control
                # LoRA; on base/Noct checkpoints without an edit adapter it overlays the source image over
                # the generated frame, so ordinary runs use flow-matching img2img (`input_frames` + strength).
                has_edit_lora = any(
                    any(tag in str(entry.get("name") or entry.get("id") or entry.get("path") or "").lower()
                        for tag in ("edit", "style_reference", "controlnet", "pose_control"))
                    for entry in attached
                )
                if has_edit_lora:
                    extra_img = {
                        "input_frames": image,
                        "input_ref_images": [image],
                        "video_prompt_type": "I",
                        "denoising_strength": denoise_strength_val,
                    }
                else:
                    effective_denoise = denoise_strength_val
                    if effective_denoise >= 1.0:
                        effective_denoise = 0.75
                        notes.append(
                            "Krea 2 image-to-image: denoising strength defaulted to 0.75 "
                            "(lower Denoise keeps more of the source image)"
                        )
                    extra_img = {
                        "input_frames": image,
                        "denoising_strength": effective_denoise,
                    }
            result = pipeline.generate(
                seed=seed, input_prompt=prompt, n_prompt=negative or None,
                sampling_steps=steps, width=width, height=height,
                guide_scale=guide_scale_val, loras_slists=loras_slists, callback=callback,
                **extra_img,
            )
            if result is None:
                raise GenerationCancelled()
            x, _audio = pipeline_output(result, cancel_flag is not None and cancel_flag.is_set())
            return _with_raw_steps({"frames": _to_frame_list(x), "fps": 0.0, "audio": None,
                    "audio_sample_rate": None, "family": family, "seed": seed,
                    "width": width, "height": height,
                    "prompt_enhancer_applied": stage["applied"],
                    "prompt_used": prompt if stage["applied"] else None,
                    "prompt_enhancer_seconds": stage["seconds"], "notes": notes})
        if family.startswith("qwen21"):
            guide = guide_scale_val
            attached = list(job.get("_attached_loras") or [])
            _, loras_slists = _build_loras_slists(attached, steps)
            placement = _qwen21_outpaint_placement(
                image,
                family,
                width,
                height,
                selected=selected_size,
                outpaint_enabled=job.get("outpaint_enabled"),
                outpaint_fit_aspect=job.get("outpaint_fit_aspect"),
                outpaint_margins=job.get("outpaint_margins"),
                repaint=repaint,
            )
            masked = {}
            if repaint is not None:
                # The pipeline's own masked denoising: every step the cells outside the mask are put back to the
                # picture's latents at that step's noise level, so only the repainted cells are drawn. Strength 1
                # starts them from pure noise. The picture it is shown has the area to replace painted red, which
                # is how the model is told which part the prompt is about (see app/inpaint.py).
                masked = {"input_frames": torch.from_numpy(repaint.guide).permute(2, 0, 1).unsqueeze(1),
                          "input_masks": torch.from_numpy(repaint.cells).unsqueeze(0).unsqueeze(0),
                          "denoising_strength": denoise_strength_val, "masking_strength": 1.0, "model_mode": 0}
            elif placement is not None:
                width, height = placement["width"], placement["height"]
                canvas = _qwen21_outpaint_canvas(image, width, height, placement)
                masked = {"input_ref_images": [canvas], "outpainting_dims": placement["dims"]}
            elif image is not None:
                image = _qwen21_ref_image(image, width, height)
                masked = {"input_ref_images": [image]}
            result = pipeline.generate(
                input_prompt=rgba_prompt(prompt) if rgba else prompt, n_prompt=negative or None,
                seed=seed, sampling_steps=steps, sample_solver=_solver_for(job, defaults),
                width=width, height=height, guide_scale=guide, batch_size=1,
                loras_slists=loras_slists, callback=callback,
                set_progress_status=lambda _title: None,
                custom_settings={"qwen21_kv_cache": "Disabled", "rgba": "Enabled" if rgba else "Disabled"},
                **masked)
            if result is None:
                raise GenerationCancelled()
            frames = image_planes_to_frames(result)
            notes = list(stage["notes"])
            if repaint is not None:
                frames = [inpaint.paste_back(repaint, frames[0])]
                width, height = repaint.size
                if job.get("prompt_enhancer"):
                    notes.append("Prompt+ does not apply to an inpaint; the prompt was used as written")
                if job.get("rgba"):
                    notes.append("RGBA does not apply to an inpaint; the picture is opaque")
                notes.append(inpaint.describe(repaint))
            if rgba and not any(has_transparency(frame) for frame in frames):
                notes.append("RGBA: the picture came out with no transparent area; describe the subject on its own, "
                             "without a setting, to get a cut-out")
            return _with_raw_steps({"frames": frames, "fps": 0.0, "audio": None,
                    "audio_sample_rate": None, "family": family, "seed": seed,
                    "width": width, "height": height, "rgba_applied": rgba,
                    "inpaint_applied": repaint is not None,
                    "outpaint_applied": placement is not None,
                    "prompt_enhancer_applied": stage["applied"],
                    "prompt_used": prompt if stage["applied"] else None,
                    "prompt_enhancer_seconds": stage["seconds"], "notes": notes})
        raise ValueError(f"unknown family {family}")
    finally:
        torch.set_default_device(previous_device)


# ---------------------------------------------------------------------------
# Upscalers (POST /api/v1/upscale)
# ---------------------------------------------------------------------------
_UPSCALE_CACHE: dict = {}


def _release_upscale_cache():
    import torch
    handle = _UPSCALE_CACHE.pop("handle", None)
    if handle is not None:
        try:
            handle["offloadobj"].release()
        except Exception:
            pass
        handle.clear()
        try:
            offload = prepare_environment()["offload"]
            offload.shared_state["_attention"] = _dense_attention_mode()
        except Exception:
            pass
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _load_ltx_vae_upscalers(load_note) -> dict:
    """Video encoder + video decoder + spatial and temporal latent upsamplers, without
    the 22B transformer: the upscaler path only needs the VAE pair + LatentUpsampler."""
    import torch
    from accelerate import init_empty_weights
    from mmgp import offload as mmgp_offload
    from models.ltx2.ltx2 import (_VAEContainer, _load_config_from_checkpoint,
                                  _make_vae_postprocess)
    from models.ltx2.ltx_core.model.video_vae import (VideoDecoderConfigurator,
                                                      VideoEncoderConfigurator,
                                                      decode_video_to_tensor, encode_video)
    from models.ltx2.ltx_core.model.upsampler.model_configurator import LatentUpsamplerConfigurator
    files = FAMILY_SPECS["ltx25_distilled"]["files"]
    fallback = _ltx_fallback_config("ltx2_25_22B")
    load_note("upscaler: ltx video VAE encoder + decoder")
    video_config = dict(_load_config_from_checkpoint(_ck(files["video_vae"]), fallback_config_path=fallback))
    vae_cfg = video_config.setdefault("vae", {})
    vae_cfg["spatial_padding_mode"] = "reflect"
    vae_cfg["encoder_spatial_padding_mode"] = "reflect"
    vae_cfg["decoder_spatial_padding_mode"] = "reflect"
    with init_empty_weights():
        vae = _VAEContainer(VideoEncoderConfigurator.from_config(video_config),
                            VideoDecoderConfigurator.from_config(video_config))
    mmgp_offload.load_model_data(vae, _ck(files["video_vae"]), postprocess_sd=_make_vae_postprocess("vae."),   # the engine's own keyword (ltx2.py _load_component); `postprocess=` is not one
                                 default_dtype=torch.bfloat16, writable_tensors=False,
                                 ignore_unused_weights=True)
    vae.eval().requires_grad_(False)

    def _load_upsampler(name):
        path = _ck(name)
        with init_empty_weights():
            upsampler = LatentUpsamplerConfigurator.from_config(_load_config_from_checkpoint(path))
        mmgp_offload.load_model_data(upsampler, path, default_dtype=torch.bfloat16, writable_tensors=False)
        return upsampler.eval().requires_grad_(False)

    load_note("upscaler: spatial + temporal latent upsamplers")
    handle = {
        "pipe": {"video_encoder": vae.encoder, "vae": vae.decoder,
                 "spatial_upsampler": _load_upsampler(files["spatial_upscaler"]),
                 "temporal_upsampler": _load_upsampler(files["temporal_upscaler"])},
        "modules": {"decode_video_to_tensor": decode_video_to_tensor, "encode_video": encode_video},
    }
    handle["offloadobj"] = _profile_pipe(handle["pipe"])
    _UPSCALE_CACHE["handle"] = handle
    return handle


def _load_wan_upscale_vae(load_note) -> dict:
    """Wan2.1 VAE pair: the standard VAE encodes, the upscale2x image-only VAE decodes."""
    import torch
    from models.wan.modules.vae import WanVAE
    load_note("upscaler: Wan2.1 VAE + upscale2x image-only VAE")
    encoder_vae = WanVAE(vae_pth=_ck("Wan2.1_VAE.safetensors"), dtype=torch.float16, device="cpu")
    upscale_vae = WanVAE(vae_pth=_ck("Wan2.1_VAE_upscale2x_imageonly_real_v1.safetensors"),
                         dtype=torch.float16, upsampler_factor=2, device="cpu")
    encoder_vae.device = torch.device("cuda")
    upscale_vae.device = torch.device("cuda")
    handle = {"encoder_vae": encoder_vae, "upscale_vae": upscale_vae,
              "offloadobj": _profile_pipe({"vae": encoder_vae.model, "vae2": upscale_vae.model})}
    _UPSCALE_CACHE["handle"] = handle
    return handle


def _load_mosr(load_note) -> dict:
    """The fast 4x upscaler: a 17 MB network, loaded through the engine's one memory profile."""
    from . import mosr
    load_note("upscaler: fast 4x network")
    try:
        path = _ck(mosr.WEIGHTS_FILE)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"{exc}. Fetch it once with tools/ops/fetch_mosr.py") from None
    model = mosr.load_weights(mosr.build_network(), path)
    handle = {"pipe": {"mosr": model}, "device": "cuda"}
    handle["offloadobj"] = _profile_pipe(handle["pipe"])
    _UPSCALE_CACHE["handle"] = handle
    return handle


MOSR_CLIP_INPUT_BYTES = 2 << 30         # decoded input frames of a clip are held in memory: 2 GiB of RGB at most


def _upscale_fast(job: dict, cancel_flag, emit, vram_sample, decode_frames) -> dict:
    """Fast 4x upscale of a still or of every frame of a clip, resampled to the requested ``scale``.

    A still comes back as one frame with ``fps`` 0.0 (the exporter writes a PNG and keeps transparency:
    the colour planes are upscaled by the network, the alpha plane by Lanczos). A clip comes back as a
    generator, so the exporter encodes it frame by frame and a long result is never held in memory."""
    import numpy as np
    from . import exporter, mosr
    job_id = job["job_id"]

    def note(message: str) -> None:
        emit({"event": "model_load", "job_id": job_id, "phase": message})

    def stop_if_cancelled() -> None:
        if cancel_flag is not None and cancel_flag.is_set():
            raise GenerationCancelled()

    scale = float(job.get("scale") or mosr.SCALE)
    image = _load_image_bytes(job.get("image_b64"), job.get("image_path"), keep_alpha=True)
    if image is not None:
        rgba = np.asarray(image)
        alpha = rgba[..., 3] if rgba.shape[2] == 4 and int(rgba[..., 3].min()) < 255 else None
        sources, fps, limit = [(np.ascontiguousarray(rgba[..., :3]), alpha)], 0.0, mosr.MAX_OUTPUT_EDGE
    else:
        sources = [(frame, None) for frame in decode_frames()]
        if not sources:
            raise ValueError("no input frames to upscale")
        if sum(frame.nbytes for frame, _ in sources) > MOSR_CLIP_INPUT_BYTES:
            raise ValueError("the clip is too long for the fast upscaler at this size: trim it first")
        fps, limit = float(job.get("fps") or 24.0), mosr.MAX_VIDEO_EDGE
    height, width = sources[0][0].shape[:2]
    out_width, out_height = mosr.fit_scale(width, height, scale, limit)    # also refuses a picture already at the limit
    scale = round(max(out_width, out_height) / max(width, height), 2)      # what the limit left of the factor asked for

    handle = _UPSCALE_CACHE.get("handle")
    if handle is None or "mosr" not in handle.get("pipe", {}):
        _release_upscale_cache()
        handle = _load_mosr(note)
    model, device = handle["pipe"]["mosr"], handle.get("device", "cuda")
    dtype = next(model.parameters()).dtype

    still = image is not None
    total = mosr.tile_count(width, height) if still else len(sources)     # progress: tiles of a still, frames of a clip
    started = time.perf_counter()
    frames_done = 0

    def tell(step: int) -> None:
        try:
            used_mb, shared_mb = vram_sample()
        except Exception:
            used_mb, shared_mb = 0.0, 0.0
        per_step = (time.perf_counter() - started) / step
        emit({"event": "step_progress", "job_id": job_id, "step": step, "total_steps": total,
              "step_time_s": round(per_step, 3), "eta_seconds": round(per_step * (total - step), 2),
              "vram_dedicated_mb": round(used_mb, 1), "vram_shared_mb": round(shared_mb, 3)})

    def on_tile(done: int, tiles: int) -> None:
        nonlocal frames_done
        if still:
            tell(done)
        elif done == tiles:
            frames_done += 1
            tell(frames_done)

    def one(rgb, plane):
        big = mosr.upscale_array(model, rgb, device=device, dtype=dtype, check=stop_if_cancelled, progress=on_tile)
        big = exporter.resize_frame(big, out_width, out_height)
        if plane is not None:
            big = np.dstack([big, exporter.resize_frame(plane, out_width, out_height)])
        return big

    frames = [one(*sources[0])] if still else (one(*source) for source in sources)
    return {"frames": frames, "fps": fps, "audio": None, "audio_sample_rate": None,
            "family": "fast_4x_upscale", "width": out_width, "height": out_height, "scale": scale, "note": mosr.credit(scale)}


def _snap_to_ltx_frames(count: int) -> int:
    """The LTX VAE encodes 1 + 8k frames; trim the tail of longer inputs."""
    return max(1, (count - 1) // 8 * 8 + 1)


def upscale(job: dict, cancel_flag, emit, vram_sample, decode_frames) -> dict:
    """Spatial x2 (LTX latent upsampler), temporal x2 (LTX temporal upsampler), image x2 (Wan VAE
    upscale2x image-only) or fast x4 (``fast4x``: a still or a clip through the fast super-resolution
    network). Returns the same descriptor as :func:`generate`; ``decode_frames`` supplies the input
    video's frames."""
    prepare_environment()
    if job.get("mode") == "fast4x":
        return _upscale_fast(job, cancel_flag, emit, vram_sample, decode_frames)
    import numpy as np
    import torch
    from models.ltx2.ltx_core.model.upsampler.model import upsample_video
    mode = job.get("mode", "spatial")

    def cancelled():
        return cancel_flag is not None and cancel_flag.is_set()

    if mode == "image2x":
        handle = _UPSCALE_CACHE.get("handle")
        if handle is None or "upscale_vae" not in handle:
            _release_upscale_cache()
            handle = _load_wan_upscale_vae(
                lambda msg: emit({"event": "model_load", "job_id": job["job_id"], "phase": msg}))
        image = _load_image_bytes(job.get("image_b64"), job.get("image_path"))
        if image is None:
            raise ValueError("image2x upscale requires image_b64 or image_path")
        width, height = image.size
        width, height = _snap(width, 32, 32), _snap(height, 32, 32)
        frame = (_image_tensor(image, width, height, frame=False).unsqueeze(1).to("cuda"))  # (3,1,H,W)
        with torch.no_grad():
            latent = handle["encoder_vae"].encode([frame], 0)[0]                            # (16,1,h,w)
            if cancelled():
                raise GenerationCancelled()
            decoded = handle["upscale_vae"].decode_to_cpu_uint8([latent])
        out = decoded[0] if isinstance(decoded, (list, tuple)) and not hasattr(decoded, "shape") else decoded
        if isinstance(out, (list, tuple)):
            out = out[0]
        return {"frames": _to_frame_list(out), "fps": 0.0, "audio": None,
                "audio_sample_rate": None, "family": "wan_vae_upscale"}

    handle = _UPSCALE_CACHE.get("handle")
    if handle is None or "spatial_upsampler" not in handle.get("pipe", {}):
        _release_upscale_cache()
        handle = _load_ltx_vae_upscalers(
            lambda msg: emit({"event": "model_load", "job_id": job["job_id"], "phase": msg}))
    pipe, modules = handle["pipe"], handle["modules"]
    upsampler = pipe["temporal_upsampler" if mode == "temporal" else "spatial_upsampler"]

    frames = list(decode_frames())
    if not frames:
        raise ValueError("no input frames to upscale")
    keep = _snap_to_ltx_frames(len(frames))
    frames = frames[:keep]
    height, width = frames[0].shape[:2]
    width, height = _snap(width, 32, 32), _snap(height, 32, 32)
    if (width, height) != (frames[0].shape[1], frames[0].shape[0]):
        from PIL import Image as PILImage
        frames = [np.asarray(PILImage.fromarray(f).resize((width, height))) for f in frames]
    video = torch.from_numpy(np.stack(frames)).permute(3, 0, 1, 2).unsqueeze(0)             # (1,3,T,H,W) uint8

    def progress(step: int):
        emit({"event": "step_progress", "job_id": job["job_id"], "step": step, "total_steps": 4,
              "step_time_s": 0.0, "eta_seconds": 0.0})

    progress(1)
    with torch.no_grad():
        # the clip is uint8 (0-255): encode_video normalises it per tile to `dtype` in [-1, 1], and with no dtype that is an in-place divide of a uint8 tensor
        # ("result type Float can't be cast to Byte"); the encoder's weights are bfloat16 (loaded above)
        latent = modules["encode_video"](video, pipe["video_encoder"], device=torch.device("cuda"), dtype=torch.bfloat16)
        if cancelled():
            raise GenerationCancelled()
        progress(2)
        latent = upsample_video(latent=latent, video_encoder=pipe["video_encoder"], upsampler=upsampler)
        progress(3)
        decoded = modules["decode_video_to_tensor"](latent, pipe["vae"], None)
    if cancelled():
        raise GenerationCancelled()
    progress(4)
    if decoded is None:
        raise RuntimeError("upscaler decode returned nothing")
    return {"frames": _to_frame_list(decoded), "fps": float(job.get("fps") or 24.0),
            "audio": None, "audio_sample_rate": None, "family": f"ltx_{mode}_upscale"}


# ---------------------------------------------------------------------------
# Native bridge: qualification routing and dispatch to zethus-core
# (docs/NATIVE_BACKEND_ARCHITECTURE_PLAN.md sections 3 and 4)
# ---------------------------------------------------------------------------
def route_for(model_id: str, family: str | None, hardware: dict | None = None,
              core_capabilities: dict[str, str] | None = None, shape: dict | None = None,
              inputs: dict | None = None) -> "RouteDecision":
    """Where one request runs — the native core or the supervised Python worker — with the reason.

    Policy comes from ``ipc/native_routes.json`` plus the connected core's advertised capabilities;
    the decision is data, so promotion and rollback are manifest edits, never code (plan section 3.4).
    """
    from .ipc import route_for as _route_for
    return _route_for(model_id, family, hardware=hardware, core_capabilities=core_capabilities, shape=shape, inputs=inputs)


def _apply_step_cache(pipeline, job: dict, steps: int) -> None:
    """M458 Z-642: set the first-block cache the job asks for as the H3 transformer's ``cache``, the object the pipeline
    reads (pipeline.py: ``self.transformer.cache``). Set on every H3 job, to None when the job asks for none, so a job
    never runs with the previous job's cache."""
    from models.minimax_h3.step_cache import build_step_cache
    strength = job.get("step_cache_strength")
    pipeline.transformer.cache = build_step_cache(job.get("step_cache"), steps, None if strength is None else float(strength))


def step_cache_record(cache) -> dict:
    """M458 Z-642 read-back: what the first-block cache the job ran with reports, read from the cache object itself
    (``pipeline.transformer.cache`` after the run), never from the request. A job that ran no cache reads "none", 0."""
    if cache is None or getattr(cache, "cache_type", None) != "first_block":
        return {"step_cache_applied": "none", "step_cache_threshold": None, "step_cache_skipped_steps": 0}
    return {"step_cache_applied": "first_block", "step_cache_threshold": float(cache.threshold),
            "step_cache_skipped_steps": int(cache.skipped_steps)}

def with_live_card(hardware: dict | None, *, fresh: bool = False, worker_pid: int | None = None) -> dict | None:
    """The worker's hardware block with the card's free memory laid over it (owner msg-55), or the block itself when there is nothing to lay.

    A run used to be judged against a RULE (``config.vram_cap_for``: 13,458 MB on a 15.8 GB card, whatever the desktop holds). On a Linux host the
    card is read instead (``card_memory``: nvidia-smi, or amdgpu's sysfs; torch-free, cached for two seconds, ``fresh`` for a job's start), and
    the block carries ``vram_budget_mb`` (the free memory, which has the desktop's use out of it, plus what the engine's own core already holds, less
    ``config.VRAM_HEADROOM_MB`` (0: nothing is set aside for the desktop on top of what it is seen to hold); ``routing.card_cap_mb`` reads it in place of the rule) and ``vram_live`` (the figures behind it, for a refusal's sentence and
    a limits answer). ``worker_pid`` is the Python worker: when it holds more than ``config.NATIVE_PREJOB_WORKER_RECYCLE_MB`` it is replaced before a native
    or hybrid run and the replacement holds only its own context, so the rest of what it held is given back and a still image's resident pipeline does not
    shrink a clip's length. A copy: the worker's own block is never changed. Unchanged where the reading is off (Windows, a hand-pinned cap,
    ``ZETHUS_LIVE_VRAM=0``) and where the card cannot be read (no tool, two cards of one name, a core whose own figure is unreadable): the
    rule decides there, exactly as it did."""
    if not hardware:
        return hardware
    # a block that already carries a reading (one a caller laid earlier) never carries it on: the reading is as old as the minute it was taken
    stale = [key for key in ("vram_budget_mb", "vram_live") if key in hardware]
    bare = {k: v for k, v in hardware.items() if k not in ("vram_budget_mb", "vram_live")} if stale else hardware
    if not config.live_vram_enabled():
        return bare
    try:
        from . import card_memory
        reading = card_memory.read(bare, fresh=fresh, worker_pid=worker_pid)
        if reading is None:
            return bare
        live = card_memory.describe(reading, config.VRAM_HEADROOM_MB, config.VRAM_BUDGET_STEP_MB, config.NATIVE_PREJOB_WORKER_RECYCLE_MB)
    except Exception:                      # noqa: BLE001 - a reading that fails is the rule, never a failed request
        return bare
    out = dict(bare)
    out["vram_budget_mb"] = float(live["budget_mb"])
    out["vram_live"] = live
    return out


# The still-image H3 family routes run one CFG-free pass per step (the core's validator: cfg 1.0 or 0).
# The Studio still publishes a guidance slider for them, and its default is 6 - which the route reader
# treated as an input the native core would refuse, sending the job to a worker that has no pipeline
# for these families. These families have NO legacy route, so the only honest reading of that slider
# is 1.0: normalize before the route AND before the spec, and record what was ignored.
NATIVE_ONLY_IMAGE_FAMILIES = frozenset({"ph3_image", "minimax_h3_image", "minimax_h3_image_hybrid"})


def normalize_native_only_cfg(job: dict) -> None:
    """Make a native-only image job routable: their CFG-free core takes 1.0 whatever the request says."""
    family = resolve_family(job.get("model_id") or "")
    if family not in NATIVE_ONLY_IMAGE_FAMILIES:
        return
    try:
        asked = float(job.get("cfg") or 0.0)
    except (TypeError, ValueError):
        asked = 0.0
    if asked != 0.0 and abs(asked - 1.0) > 1e-9:
        job["cfg"] = 1.0
        job["_cfg_ignored"] = asked
    # the same decision is made by the pre-job recycle gate, before dispatch sets the image format:
    # set it here too so the two readers of the job cannot disagree
    if FAMILY_SPECS.get(family, {}).get("kind") == "image":
        job["format"] = "rgba" if job.get("rgba") else "png"
        # A denoise below 1 means something only with a start image (img2img). Without one, the run is
        # text-to-image and always crosses the full ladder - a stale slider value from an earlier img2img
        # session would otherwise refuse the request (the route reads 0.5 as an input the t2i route does
        # not define) instead of just running from noise.
        if not (job.get("image_b64") or job.get("image_path") or job.get("image_start")):
            job["denoising_strength"] = 1.0


def _job_inputs(job: dict) -> dict | None:
    """What the request carries that a native route may not define (Z-411): the route decision's ``inputs``."""
    from .ipc import job_inputs
    return job_inputs(job)


def _job_shape(job: dict, family: str | None) -> dict | None:
    """The request's width, height and frame count for the route decision (Z-251), or None when the job
    does not carry them in a form that reads (an image job, a malformed size): no shape means no shape rule."""
    try:
        width, height = (int(part) for part in str(job.get("resolution") or "").lower().split("x"))
        frames = int(job.get("frames") or 0)
    except (TypeError, ValueError):
        return None
    if width <= 0 or height <= 0 or frames <= 0:
        return None
    if family:
        frames = snap_frames(family, frames)
    return {"width": width, "height": height, "frames": frames}


def capability_cell(hardware: dict | None) -> str:
    """This machine's capability label (plan section 12.1, e.g. ``windows+gfx1100``) from the
    hardware block the worker reports; the gateway may call it torch-free."""
    from .ipc import capability_cell as _cell
    return _cell(hardware)


def native_execution_report(hardware: dict | None = None) -> dict:
    """The execution summary ``worker_ready`` carries: which engine runs, whether a native core
    is reachable, and how many families are qualified natively on this machine.

    **This is a WORKER-START SNAPSHOT, not a live poll** (msg-123 section 5 corrects an earlier
    version of this docstring, which said "live"): the worker calls it once, at ``worker_ready``
    (``worker.py:1183``, kept by ``telemetry.py:126``), so ``connected`` here is what was true when
    the worker started and cannot know a core that answered later or died since. Health overlays
    the live answer from the gateway's own cached probe (``main.py:_native_core_live``), which is
    what readers should trust; this function's value is the snapshot that overlay keeps beside it
    as ``snapshot_connected``.

    ``native_core.connected`` is the SAME cached pipe probe routing uses (Z-100 filed this field
    as a hardcoded ``False`` on 2026-10-28; it stayed one, so health, the Studio's engine pill and
    every reader of this block were told no core was up even while one served jobs - and on
    2026-11-01 that constant was read as evidence that a good core's handshake had failed). It is
    ``connected_core_capabilities()``, TTL-cached, so a poll costs at most one 0.5 s connect per
    TTL window and usually nothing; a probe that raises is reported as not connected rather than
    taking the health read down with it. ``core_connected`` in ``health.native_routes`` is the
    same answer from the same cache."""
    from .ipc import protocol as P
    from .ipc import routing
    manifest = routing.load_manifest()
    cell = capability_cell(hardware)
    qualified = [r.get("family") for r in manifest.get("routes", [])
                 if not r.get("capability_cell") or r.get("capability_cell") == cell]
    try:
        capabilities = routing.connected_core_capabilities()
    except Exception:
        capabilities = None
    return {"engine": "python_worker",
            "native_core": {"connected": capabilities is not None,
                            "families": sorted(k for k in (capabilities or {}) if k.startswith("model.")),
                            "protocol": f"{P.PROTOCOL_MAJOR}.{P.PROTOCOL_MINOR}",
                            "control_endpoint": P.control_endpoint()},
            "capability_cell": cell,
            "native_qualified_families": qualified}


HYBRID_TEXT_ENCODER = "text_encoder"


class HybridStagingRefused(RuntimeError):
    """A hybrid job that must not run in this mode (benchmark/strict runs refuse compatibility
    routes: a benchmark that delegates its text stage is not measuring one backend)."""


class _PrestageClock:
    """Per-phase wall-clock milliseconds for a hybrid pre-stage (Z-112 item 4, Cursor
    19:38: about 10 s of every hybrid job sat between ``route_selected`` and the core
    handoff named by no receipt field - the candidates were the encoder load, the
    staging writes and the VRAM flush, so each gets its own named phase). Spans are
    mutually exclusive, so ``total_ms >= sum(phases_ms)`` holds; a callee's own
    refinement of a span (the encoder's load share of the encode wall) is a
    :meth:`subshare`, never a phase."""

    SCHEMA = "zethus.prestage_breakdown/1"

    def __init__(self) -> None:
        self.phases_ms: dict[str, float] = {}
        self.subshares_ms: dict[str, float] = {}
        self._all_started = time.perf_counter()

    @staticmethod
    def _key(name: str) -> str:
        """Every phase is a millisecond value, so the suffix is normalized on:
        ``span("encode")`` and ``subshare("encode_ms", ...)`` name the same key."""
        return name if name.endswith("_ms") else f"{name}_ms"

    def span(self, name: str) -> "_PrestageSpan":
        return _PrestageSpan(self, self._key(name))

    def subshare(self, name: str, value_ms: float) -> None:
        """A duration a callee reports inside a span (the encoder's load share)."""
        key = self._key(name)
        self.subshares_ms[key] = round(self.subshares_ms.get(key, 0.0) + float(value_ms), 1)

    def measured(self, name: str, value_ms: float) -> None:
        """An additive phase duration measured outside a span."""
        key = self._key(name)
        self.phases_ms[key] = round(self.phases_ms.get(key, 0.0) + float(value_ms), 1)

    def breakdown(self) -> dict:
        return {"schema": self.SCHEMA,
                "total_ms": round((time.perf_counter() - self._all_started) * 1000.0, 1),
                "phases_ms": dict(sorted(self.phases_ms.items())),
                "subshares_ms": dict(sorted(self.subshares_ms.items()))}


class _PrestageSpan:
    """One timed prestage phase: ``with clock.span("encode"):``."""

    def __init__(self, clock: _PrestageClock, name: str) -> None:
        self._clock, self._name, self._started = clock, name, None

    def __enter__(self) -> "_PrestageSpan":
        self._started = time.perf_counter()
        return self

    def __exit__(self, *exc) -> None:
        if self._started is not None:
            self._clock.measured(self._name, (time.perf_counter() - self._started) * 1000.0)


def device_counters(torch=None) -> dict:
    """Z-444 instrumentation (read-only, no behavior change): what the runtime itself says is held on the device right now.

    ``allocated_mb`` is live tensors (a reference still holds them), ``reserved_mb`` is the caching allocator's blocks (what
    ``empty_cache()`` should have returned), ``inactive_split_mb`` is reserved space pinned by a live neighbour (fragmentation), and
    ``last_offload_obj_is_none`` says whether the memory manager's module global still names a manager after its ``release()``.
    Each key is read when this runs, from the runtime; a key that cannot be read is absent, not zero. Worker-side only (lazy imports)."""
    out: dict = {}
    try:
        if torch is None:
            import torch                                    # noqa: PLC0415
        if not torch.cuda.is_available():
            return {"cuda_available": False}
        mb = 1024.0 * 1024.0
        out["allocated_mb"] = round(torch.cuda.memory_allocated() / mb, 1)
        out["reserved_mb"] = round(torch.cuda.memory_reserved() / mb, 1)
        try:
            stats = torch.cuda.memory_stats()
            out["inactive_split_mb"] = round(stats["inactive_split_bytes.all.current"] / mb, 1)
        except Exception:
            pass
    except Exception:
        pass
    import sys                                              # noqa: PLC0415 - stdlib, already loaded
    manager = sys.modules.get("mmgp.offload")               # read it, never import it: a reading must not load a package,
    if manager is not None:                                 # and a manager can only be alive if its module is loaded
        out["last_offload_obj_is_none"] = getattr(manager, "last_offload_obj", None) is None
    return out


def _flush_worker_vram(note=None, policy: str = "full") -> dict:
    """Release the resident pipeline and flush VRAM, in the order the directive names.
    Torch is imported lazily: this runs in the worker process, never in the gateway.

    ``policy`` (Z-185 commit 1): ``"full"`` tears the resident pipeline down (release ->
    gc -> empty_cache, the pre-Z-185 behaviour every existing caller means); ``"demote"``
    frees only the VRAM blocks and keeps the host weights + cache key, so the next
    same-family job reuses the resident pipeline (the facts dict names what ran)."""
    facts = {"policy": policy, "pipelines_released": 0, "pipelines_demoted": 0,
             "pipelines_skipped": 0, "gc_collected": False, "cache_emptied": False}
    ran = PipelineCache.release_all(policy)
    facts["pipelines_released"] = ran["released"]
    facts["pipelines_demoted"] = ran["demoted"]
    facts["pipelines_skipped"] = ran["skipped"]
    if note:
        if policy == "demote":
            note(f"hybrid: demoted {facts['pipelines_demoted']} resident pipeline(s) "
                 f"(host weights kept), {facts['pipelines_skipped']} skipped")
        else:
            note(f"hybrid: released {facts['pipelines_released']} resident pipeline(s)")
    import gc
    gc.collect()
    facts["gc_collected"] = True
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            facts["cache_emptied"] = True
    except Exception:
        pass
    facts["device_after_flush"] = device_counters()           # Z-444: read once, after the flush, from the runtime
    return facts


def _free_host_ram_gb() -> float | None:
    """Free host RAM in GiB, or None when it cannot be read (the policy decision then
    refuses the demote - a flush that must never fail falls back to the full release)."""
    try:
        import psutil
        return psutil.virtual_memory().available / (1024 ** 3)
    except Exception:
        return None


# the previous hybrid job's family (Z-185 commit 1): a same-family hybrid job may demote
# (host weights stay, the next encode reuses the resident encoder); a family switch must
# release - the resident weights of the other family are dead weight in host RAM
_hybrid_last_family: dict = {"family": None}


# --- the prompt-hash staged-text cache (Z-185 commit 2) -------------------------------------
# The staged text material of a hybrid job depends only on (family, prompt, effective
# negative, camera motion, and - H3 - the conditioning presentation shown to the encoder),
# never on the seed, steps or resolution. Caching the safetensors under
# Temp/ipc_text_cache/<family>/<key16>/ (survives worker restarts, unlike the Tier-1 RAM
# state) lets a seed sweep over one prompt - the common Studio case - skip the encoder
# entirely: a hit links the cached files into the job's staging dir.
TEXT_CACHE_CAP_MB = 2048          # the cache's byte budget; ZETHUS_TEXT_CACHE_MB overrides it
TEXT_CACHE_VERSION = "2"          # bump to invalidate every entry; "2" = the JSON-canonical
# key (QA 033d5d6 find 2: the unescaped "|"-join made "a|b"/"c" and "a"/"b|c" collide - a
# hit would have served another job's text embeddings)


def _text_cache_dir(root, family: str, key: str):
    from pathlib import Path
    return Path(root) / "Temp" / "ipc_text_cache" / family / key


def _text_cache_enabled() -> bool:
    """The cache is on by default; ``ZETHUS_TEXT_CACHE=off`` (or 0) turns it off for a
    run - a debugging escape hatch with the ZETHUS_KEEP_H3_STAGING precedent, never a
    setting the Studio offers."""
    return os.environ.get("ZETHUS_TEXT_CACHE", "").strip().lower() not in ("off", "0", "false")


def _text_cache_key(family: str, prompt: str, negative: str, camera_motion: str = "",
                    presentations=()) -> str:
    """The entry key: everything the staged text bytes depend on, and nothing else.
    ``presentations`` are the H3 conditioning frames shown to the encoder (hash by
    content, so an edited conditioning image invalidates). The parts ride in a JSON
    canonical form (QA 033d5d6 find 2): an unescaped separator is not injective -
    ``("a|b", "c")`` and ``("a", "b|c")`` must never share an entry."""
    import hashlib
    import numpy as np
    payload = json.dumps([TEXT_CACHE_VERSION, family, prompt, negative, camera_motion,
                          [hashlib.sha256(np.ascontiguousarray(p).tobytes()).hexdigest()
                           for p in (presentations or ())]], separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _link_or_copy(src, dst) -> None:
    """A same-volume hard link when the filesystem allows it (instant, and the cache
    survives the job staging dir's cleanup because it holds the other link), else a copy.
    A freshly written file can sit in an exclusive-open window for a moment (Windows
    real-time scanning holds new files briefly): both paths retry a sharing violation
    with a short backoff, because losing that race costs a pointless re-encode."""
    import shutil
    import time
    dst = str(dst)
    last: Exception = OSError("_link_or_copy did not run")
    for attempt in range(4):
        try:
            os.link(str(src), dst)
            return
        except FileExistsError:
            break                                   # refresh an existing copy below
        except OSError as exc:
            last = exc
            time.sleep(0.05 * (attempt + 1))
    for attempt in range(4):
        try:
            if os.path.exists(dst):
                os.remove(dst)                      # a hard link: only this entry goes
            shutil.copy2(str(src), dst)
            return
        except OSError as exc:
            last = exc
            time.sleep(0.05 * (attempt + 1))
    raise last


def _text_cache_cap_bytes() -> int:
    """The cache's byte budget: ``ZETHUS_TEXT_CACHE_MB`` (default 2,048 MB, 0 = unbounded).

    A prompt-hash cache that never evicts is a disk leak with a hit rate: the LTX entry was
    770 MB per prompt before the trim, so a seed sweep over a dozen prompts would have left
    ~9 GB of staged tensors under ``Temp/`` with nothing to reclaim them. The cap is a
    budget, not a tuning knob - the Studio does not offer it.
    """
    raw = os.environ.get("ZETHUS_TEXT_CACHE_MB", "")
    try:
        megabytes = int(raw)
    except (TypeError, ValueError):
        megabytes = TEXT_CACHE_CAP_MB
    return max(0, megabytes) * 1024 * 1024


def _text_cache_evict(root, keep=None) -> dict:
    """Bring ``Temp/ipc_text_cache`` under its cap, least-recently-used entry first.

    An entry is one ``<family>/<key16>/`` directory. Its age is its ``meta.json`` mtime,
    which ``_text_cache_load`` touches on every hit, so the order is real use and not
    creation time. ``keep`` (the entry just written) is never evicted: a commit that
    immediately evicted its own entry would be a cache that never hits. Best effort, like
    every other part of this cache - a directory that cannot be removed is a miss later,
    never a failed job.
    """
    import shutil
    from pathlib import Path
    base = Path(root) / "Temp" / "ipc_text_cache"
    cap = _text_cache_cap_bytes()
    entries = []
    total = 0
    try:
        for meta in base.glob("*/*/meta.json"):
            try:
                size = sum(child.stat().st_size for child in meta.parent.iterdir() if child.is_file())
                entries.append((meta.stat().st_mtime, size, meta.parent))
                total += size
            except OSError:
                continue
    except OSError:
        return {"bytes": 0, "cap": cap, "evicted": []}
    evicted = []
    if cap:
        keep_dir = None if keep is None else Path(keep)
        for _mtime, size, path in sorted(entries, key=lambda item: item[0]):
            if total <= cap:
                break
            if keep_dir is not None and path == keep_dir:
                continue
            try:
                shutil.rmtree(path, ignore_errors=True)
                total -= size
                evicted.append(str(path))
            except OSError:
                continue
    return {"bytes": total, "cap": cap, "evicted": evicted}


def _text_cache_load(cache_dir, staging_dir, required, optional=()) -> dict | None:
    """The cached receipts when a complete entry exists: every ``required`` file linked
    into the job's staging dir under its staging name, plus whatever ``optional`` files
    the entry also carries. None on any absence - a partial entry is a miss and gets
    rewritten."""
    import json
    from pathlib import Path
    meta_path = Path(cache_dir) / "meta.json"
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    files = meta.get("files") or {}
    if meta.get("version") != TEXT_CACHE_VERSION or not set(required) <= set(files):
        return None
    receipts: dict = {}
    for name in tuple(required) + tuple(optional):
        if name not in files:
            continue
        src, dst = Path(cache_dir) / f"{name}.safetensors", Path(staging_dir) / f"{name}.safetensors"
        if not src.is_file():
            return None
        try:
            # the hit job's staging dir may not exist yet (a hit never writes anything
            # else into it; stage_dir computes the path, the first write creates it)
            dst.parent.mkdir(parents=True, exist_ok=True)
            _link_or_copy(src, dst)
        except Exception:
            return None
        receipts[name] = {**files[name], "path": str(dst)}
    try:
        os.utime(meta_path)                       # LRU: a hit is use, and the cap reads this
    except OSError:
        pass
    return receipts


def _text_cache_receipt(facts: dict) -> dict:
    """What a commit puts on the job's receipt (Z-197): the entries it pushed out, the byte budget the worker
    itself applied, and the bytes the cache held once the commit was done. A card run judges the cap off these,
    so it reads the worker's own figures and trusts no variable on either side of the process boundary. `bytes`
    is None when the commit could not count (a cache that cannot be written reports no count rather than a zero)."""
    return {"evicted": list(facts.get("evicted") or []), "cap": facts.get("cap"), "bytes": facts.get("bytes")}


def _text_cache_commit(cache_dir, staging_dir, files: dict) -> dict:
    """Link freshly staged files (name -> receipt block with sha256/shape/bytes, paths
    pointing at the staging copies) into the cache, record the entry's meta.json, and bring
    the directory back under its cap. Best effort by design: a cache that cannot be written
    is a cache that is always a miss, never a failed job."""
    import json
    from pathlib import Path
    facts = {"cap": _text_cache_cap_bytes(), "evicted": []}
    try:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        for name, receipt in files.items():
            _link_or_copy(Path(staging_dir) / f"{name}.safetensors",
                          Path(cache_dir) / f"{name}.safetensors")
        (Path(cache_dir) / "meta.json").write_text(json.dumps(
            {"version": TEXT_CACHE_VERSION,
             "files": {name: {k: v for k, v in receipt.items() if k != "path"}
                       for name, receipt in files.items()}}, indent=2), encoding="utf-8")
        facts = _text_cache_evict(Path(cache_dir).parents[3], keep=cache_dir)
    except Exception:
        pass
    return facts


def _effective_guidance(job: dict, family: str) -> float:
    """The guidance a run will actually apply: the job's cfg when it is a real override
    (>0; None/0 is Z-184's "no opinion"), else the family's own guide_scale (Z-185
    commit 3 reads this to skip the negative pass at guidance 1.0)."""
    spec = FAMILY_SPECS.get(family) or {}
    try:
        cfg = float(job.get("cfg") or 0.0)
    except (TypeError, ValueError):
        cfg = 0.0
    if cfg > 0:
        return cfg
    try:
        return float((spec.get("gen_defaults") or {}).get("guide_scale") or 1.0)
    except (TypeError, ValueError):
        return 1.0


def _hybrid_flush_policy(family: str, hybrid_components, previous_family: str | None,
                         free_host_ram_gb: float | None) -> str:
    """Under Ruling 921/922 (Z-819), NO HYBRID DUAL-PROCESS RAM STACKING is permitted.
    Always return 'full' so host weights are never retained during core execution."""
    return "full"

def unstack_host_ram_before_core(note=None) -> dict:
    """Z-819 (Ruling 921/922): complete teardown of Python worker host RAM before native core invocation.
    
    Tears down resident pipelines, closes all safetensors2 memory-mapped views,
    forces Python garbage collection, empties CUDA/HIP caches, and flushes the process
    working set via Windows EmptyWorkingSet so zero Python weights/contexts sit in host RAM
    while zethus_native_core.exe executes.
    """
    facts = {"pipelines_released": 0, "safetensors_closed": False, "gc_collected": False, "working_set_emptied": False}
    # 1. Release all resident pipeline models fully (no host weight retention)
    try:
        rel = PipelineCache.release_all("full")
        facts["pipelines_released"] = rel.get("released", 0)
    except Exception:
        pass

    # 2. Close all safetensors2 mmap handles and trackers
    try:
        from engine.mmgp import safetensors2
        if hasattr(safetensors2, "close_all"):
            safetensors2.close_all()
            facts["safetensors_closed"] = True
    except Exception:
        pass

    # 3. Python garbage collection
    import gc
    gc.collect()
    facts["gc_collected"] = True

    # 4. Empty GPU runtime caches if present
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

    # 5. Empty working set pages back to OS
    try:
        import ctypes
        h_proc = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.EmptyWorkingSet(h_proc):
            facts["working_set_emptied"] = True
    except Exception:
        pass

    if note:
        note(f"unstack: pre-core host RAM teardown complete (pipelines={facts['pipelines_released']}, "
             f"safetensors_closed={facts['safetensors_closed']}, working_set_emptied={facts['working_set_emptied']})")
    return facts



TEXT_STATE_LAYERS_PLUS_EMBED = 49          # the feature extractor's own num_layers_plus_embed
TEXT_STATE_EMBED_DIM = 3840                # ... and its embedding_dim


def _real_row_window(mask) -> tuple:
    """(start, count) of the trailing run of ones in a 0/1 attention mask, or None.

    ``encode_raw(..., padding_side="left")`` pads on the left, so the real tokens are the
    trailing ``mask.sum()`` rows. None means "do not trim": no mask, an empty mask, or a
    mask whose ones are not one contiguous suffix - the plan's rule is to fall back to the
    untrimmed tensor rather than guess, because a wrong slice would change the conditioning.
    """
    import numpy as np
    if mask is None:
        return None
    rows = np.asarray(mask).reshape(-1)
    ones = rows > 0
    count = int(ones.sum())
    if count == 0:
        return None
    if count == rows.size:
        return (0, count)                     # a prompt that fills the window: no trim
    if not ones[-count:].all() or ones[:-count].any():
        return None                           # not a left-padded suffix: leave it alone
    return (rows.size - count, count)


def stack_text_states(raw) -> tuple:
    """The reference engine's raw text embeddings -> the staged pair the core reads.

    ``raw`` is what the gemma text encoder returns from ``encode_raw``: a tuple of
    ``num_layers_plus_embed`` (49) tensors shaped [1, tokens, 3840] - the input embeddings plus
    one per layer - and the 0/1 attention mask. Stacking at the last axis gives the
    [tokens, 3840, 49] block the core's text conditioning head consumes (it does the
    projection itself, which is Z-091), so the states are staged BEFORE that projection.

    Two things the plan's §5.3 C1 pins, both measured on this machine:

    * the stack is written into one preallocated array, not grown with ``np.concatenate``
      49 times (4,112 ms -> 1,002 ms at 1,024 tokens, bit-identical), and
    * only the real rows are staged. The encoder pads on the left to the engine's fixed
      length, and a padded row cannot matter: the core's staged-text reader front-pads with
      zeros, the feature normaliser leaves a masked row at zero, and the connector replaces
      padding with its registers. Keeping the trailing ``mask.sum()`` rows gives the core the
      same mask and the same real rows at ~0.75 MB per token instead of 770 MB. The slice
      happens before ``.cpu()`` so the D2H copy shrinks too; a mask that is not one
      contiguous suffix falls back to the untrimmed tensor.
    """
    import numpy as np
    states = list(getattr(raw, "hidden_states", raw) or [])
    if not states:
        raise RuntimeError("the text encoder returned no hidden states")
    if len(states) != TEXT_STATE_LAYERS_PLUS_EMBED:
        raise RuntimeError(f"the text encoder returned {len(states)} states; the feature "
                           f"extractor expects {TEXT_STATE_LAYERS_PLUS_EMBED} "
                           "(num_layers_plus_embed)")

    raw_mask = getattr(raw, "attention_mask", None)
    mask_rows = None
    if raw_mask is not None:
        mask_rows = (raw_mask.detach().cpu().float().numpy()
                     if hasattr(raw_mask, "detach") else np.asarray(raw_mask, dtype="<f4"))
        if mask_rows.ndim == 2 and mask_rows.shape[0] == 1:
            mask_rows = mask_rows[0]
    window = _real_row_window(mask_rows)

    stacked = None
    for index, state in enumerate(states):
        on_device = hasattr(state, "detach")
        trimmed = state
        if window is not None and on_device and getattr(state, "ndim", 0) == 3:
            start, count = window
            trimmed = state[:, start:start + count, :]      # slice on the device, before D2H
        array = (trimmed.detach().cpu().float().numpy()
                 if on_device else np.asarray(trimmed, dtype="<f4"))
        if array.ndim == 3 and array.shape[0] == 1:
            array = array[0]                      # drop the batch axis
        if window is not None and not on_device:
            start, count = window                 # a host array: the slice is a view, no copy
            array = array[start:start + count]
        if array.shape[-1] != TEXT_STATE_EMBED_DIM:
            raise RuntimeError(f"a text state has last dim {array.shape[-1]}, expected "
                               f"{TEXT_STATE_EMBED_DIM}")
        if stacked is None:
            stacked = np.empty(array.shape + (len(states),), "<f4")
        elif array.shape != stacked.shape[:-1]:
            raise RuntimeError(f"text state {index} is {array.shape}, the first was "
                               f"{stacked.shape[:-1]}")
        stacked[..., index] = array
    mask = None
    if mask_rows is not None:
        mask = mask_rows[window[0]:window[0] + window[1]] if window is not None else mask_rows
    return stacked, mask


def _build_text_only_encoder(family: str, note=None):
    """Build the family's text encoder on its own (no DiT, no VAE) and hand it to the memory manager.

    Returns ``(encoder, offload, encoder_load_ms)``; the caller owns the encoder and releases it."""
    import torch                                                    # noqa: PLC0415
    from pathlib import Path                                        # noqa: PLC0415

    note = note or (lambda _message: None)
    spec = FAMILY_SPECS[family]
    gemma_file = _ck(spec["files"]["text_encoder"])

    # the load-vs-run split the prestage breakdown names (Z-112 item 4): on a fresh
    # worker the load is the cost, on a warm one the encode is
    load_started = time.perf_counter()
    prepare_environment()
    config.set_profile_for_kind(spec.get("kind", "video"), family)
    from models.ltx2.ltx_core.text_encoders.gemma.encoders.base_encoder import build_gemma_text_encoder  # noqa: PLC0415

    note(f"{family}: gemma text encoder (text-only load)")
    previous_device = torch.get_default_device()
    torch.set_default_device(None)
    try:
        encoder = build_gemma_text_encoder(gemma_file, default_dtype=torch.bfloat16,
                                           side_files_root=str(Path(gemma_file).parent))
    finally:
        torch.set_default_device(previous_device)
    encoder.eval().requires_grad_(False)
    offload = _profile_pipe({"text_encoder": encoder}, None)
    return encoder, offload, round((time.perf_counter() - load_started) * 1000.0, 1)


def _encode_raw_states(encoder, prompt: str, negative: str, family: str, encoder_load_ms: float) -> dict:
    """Run a built encoder over the prompt (and the negative, when there is one) and shape what the staging writes."""
    import torch                                                    # noqa: PLC0415

    with torch.no_grad():
        positive, mask = stack_text_states(encoder.encode_raw(prompt, padding_side="left"))
        negative_pair = (stack_text_states(encoder.encode_raw(negative, padding_side="left"))
                         if negative else (None, None))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return {"text_hidden_states": positive, "text_attention_mask": mask,
            "negative_text_hidden_states": negative_pair[0],
            "negative_text_attention_mask": negative_pair[1],
            "prompt": prompt, "negative_prompt": negative, "family": family,
            "encoder_load_ms": encoder_load_ms}


def _encode_text_only(family: str, prompt: str, negative: str, note=None) -> dict:
    """Standalone text encoder builder and encoder for hybrid pre-stage on fresh workers (Z-136)."""
    import torch                                                    # noqa: PLC0415

    encoder, offload, encoder_load_ms = _build_text_only_encoder(family, note)
    try:
        return _encode_raw_states(encoder, prompt, negative, family, encoder_load_ms)
    finally:
        try:
            offload.release()
        except Exception:
            pass
        del encoder
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# The warm text encoder (CUDA only; on by default on Linux, `ZETHUS_WARM_ENCODER=0` turns it off): a cold text encode on a
# worker with no resident pipeline keeps its encoder between jobs instead of building it again in a child process
# ---------------------------------------------------------------------------
# The child exists because the HIP runtime keeps the segments it committed for an encoder until the process exits
# (Z-343, `rocm_pacing.py:296-302`). The CUDA runtime does not: the memory manager's release and the allocator's
# `empty_cache` return the card. So on a CUDA worker the encoder can stay in the worker's host memory (Gemma 4 int8 is
# 12 GiB there) and a new prompt costs its forward pass (about 2 s) instead of a process start, the imports, the weight
# read and the forward (8.6 to 10.3 s measured on the 5070 Ti cell, `docs/NVIDIA_LINUX_CELL.md` section 2.5).
#
# What it costs, and the three things that bound it: the host memory of the encoder (so it is only kept while the host
# has room: `ZETHUS_WARM_ENCODER_MIN_AVAILABLE_GIB`, default 16, and a host that has less uses the child as before);
# the time it is kept (`ZETHUS_WARM_ENCODER_IDLE_S`, default 900 s, 0 = until the process ends or a pipeline loads); and
# the card, which gets everything but the CUDA context back after every encode (`unload_all` + `empty_cache`). A resident
# pipeline loading in the same worker releases it first (`PipelineCache.ensure`), so the encoder never exists twice.
_WARM_ENCODERS: dict[str, dict] = {}
_WARM_LOCK = threading.RLock()
WARM_ENCODER_IDLE_S_DEFAULT = 900.0
WARM_ENCODER_MIN_AVAILABLE_GIB_DEFAULT = 16.0


def warm_encoder_wanted() -> bool:
    """Off unless asked for: ``ZETHUS_WARM_ENCODER=1`` (or on / true / yes) keeps the cold encode's encoder in the worker between jobs.

    Opt-in on every host since the owner's call (msg-16): it holds the encoder's ~12 GiB of host RAM for up to 15 minutes and the worker's
    CUDA context (332 MiB on the card) between jobs, which is a machine-wide cost to pay only on request. Anything else, including a value
    that is neither on nor off, is off and the cold encode takes the child (Z-343). It is never taken on a HIP runtime or without a CUDA
    device, whatever the variable says."""
    setting = os.environ.get("ZETHUS_WARM_ENCODER", "").strip().lower()
    if setting not in ("1", "on", "true", "yes"):
        return False
    try:
        import torch                                                # noqa: PLC0415
    except ImportError:
        return False
    return bool(torch.cuda.is_available()) and not getattr(torch.version, "hip", None)


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "").strip() or default)
    except ValueError:
        return default


def _host_available_gib() -> float | None:
    """MemAvailable from /proc/meminfo in GiB; None where the host does not say (the brake then does not apply)."""
    try:
        with open("/proc/meminfo", encoding="ascii") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / (1024.0 * 1024.0)
    except (OSError, ValueError, IndexError):
        return None
    return None


def warm_encoder_state() -> dict:
    """What is warm right now (for the job's notes and the probes): family -> profile, encodes served and seconds idle."""
    with _WARM_LOCK:
        return {family: {"profile": entry["profile"], "encodes": entry["encodes"],
                         "idle_s": round(time.monotonic() - entry["last_used"], 1), "busy": entry["busy"]}
                for family, entry in _WARM_ENCODERS.items()}


def release_warm_encoders(*, only_idle: bool = False) -> int:
    """Drop the warm encoders (the memory manager's hold, the host weights, the allocator's cache). Returns how many went.

    A busy entry is never dropped from under its encode. ``only_idle`` is the timer's call: it also leaves an entry
    alone that was used again after the timer was set."""
    gone = []
    with _WARM_LOCK:
        for family, entry in list(_WARM_ENCODERS.items()):
            if entry["busy"]:
                continue
            if only_idle and entry["idle_limit"] > 0 and time.monotonic() - entry["last_used"] < entry["idle_limit"] - 0.5:
                continue
            gone.append(_WARM_ENCODERS.pop(family))
    for entry in gone:
        timer = entry.get("timer")
        if timer is not None:
            timer.cancel()
        try:
            entry["offload"].release()
        except Exception:
            pass
        entry["encoder"] = None
    if gone:
        gc.collect()
        try:
            import torch                                            # noqa: PLC0415
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
    return len(gone)


def _arm_warm_timer(entry: dict) -> None:
    """(Re)start the idle timer of an entry; a limit of 0 or less means no timer."""
    timer = entry.get("timer")
    if timer is not None:
        timer.cancel()
        entry["timer"] = None
    limit = entry["idle_limit"]
    if limit <= 0:
        return
    timer = threading.Timer(limit, release_warm_encoders, kwargs={"only_idle": True})
    timer.daemon = True
    entry["timer"] = timer
    timer.start()


def _encode_text_warm(family: str, prompt: str, negative: str, note=None) -> dict | None:
    """The cold text encode on a warm encoder: build it once, keep it, encode every prompt on it.

    Returns the same dict as ``_encode_text_only``, or None when the host has less than the floor of memory available and
    the encoder is not already kept (the caller then takes the child). The card is handed back after every encode."""
    import torch                                                    # noqa: PLC0415

    note = note or (lambda _message: None)
    spec = FAMILY_SPECS[family]
    config.set_profile_for_kind(spec.get("kind", "video"))
    profile = config.MEMORY_PROFILE
    with _WARM_LOCK:
        entry = _WARM_ENCODERS.get(family)
        if entry is not None and entry["busy"]:
            return None                                             # a second encode at once: the caller takes the child
    if entry is not None and entry["profile"] != profile:
        note(f"{family}: the memory profile changed ({entry['profile']} -> {profile}); the warm text encoder is built again")
        release_warm_encoders()
        entry = None
    encoder_load_ms = 0.0
    if entry is None:
        release_warm_encoders()                                     # one warm encoder at a time: another family's goes first
        floor = _env_float("ZETHUS_WARM_ENCODER_MIN_AVAILABLE_GIB", WARM_ENCODER_MIN_AVAILABLE_GIB_DEFAULT)
        available = _host_available_gib()
        if available is not None and available < floor:
            note(f"{family}: host memory {available:.1f} GiB available is under the {floor:.1f} GiB the warm text encoder needs; "
                 "this encode takes the child")
            return None
        encoder, offload, encoder_load_ms = _build_text_only_encoder(family, note)
        entry = {"encoder": encoder, "offload": offload, "profile": profile, "encodes": 0, "busy": False,
                 "last_used": time.monotonic(), "timer": None,
                 "idle_limit": _env_float("ZETHUS_WARM_ENCODER_IDLE_S", WARM_ENCODER_IDLE_S_DEFAULT)}
        with _WARM_LOCK:
            _WARM_ENCODERS[family] = entry
    else:
        note(f"{family}: warm text encoder (encode {entry['encodes'] + 1}, idle {time.monotonic() - entry['last_used']:.0f} s)")
    timer = entry.get("timer")
    if timer is not None:
        timer.cancel()                                              # no release while this encode runs
        entry["timer"] = None
    entry["busy"] = True
    try:
        result = _encode_raw_states(entry["encoder"], prompt, negative, family, encoder_load_ms)
        entry["encodes"] += 1
    except BaseException:
        entry["busy"] = False
        release_warm_encoders()                                      # an encoder that failed mid-pass is not kept
        raise
    finally:
        # the card goes back to the job that follows: the manager's blocks first, then the allocator's cache
        try:
            unload = getattr(entry["offload"], "unload_all", None)
            if unload is not None:
                unload()
        except Exception:
            pass
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    entry["busy"] = False
    entry["last_used"] = time.monotonic()
    _arm_warm_timer(entry)
    return result


from . import encode_child as encode_child          # noqa: E402  (torch-free; Z-343's child side)


def pop_child_spill(job_id: str | None) -> dict | None:
    """Take the cold-encode child's spill for this job, once (Z-343 condition 5)."""
    return encode_child.pop_child_spill(job_id or "")


_CHILD_EXITED_AT: dict[str, float] = {}      # job_id -> time.monotonic() of the cold encode child's end (Z-546); taken once by the dispatch, bounded below
_CHILD_EXITED_KEEP = 8


def _record_child_exit(job_id: str | None) -> None:
    """Stamp normal cold-encode child exit for desktop settle in _dispatch_generate (Z-546)."""
    if not job_id:
        return
    _CHILD_EXITED_AT[job_id] = time.monotonic()
    while len(_CHILD_EXITED_AT) > _CHILD_EXITED_KEEP:
        _CHILD_EXITED_AT.pop(next(iter(_CHILD_EXITED_AT)))

# Z-547: the two worker stamps a receipt needs to tell a cold plan from a warm one without arithmetic on timings.
_BANK_PLANS_MADE = 0
_WORKER_STARTED_AT = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime())


def _first_job_since_worker_start() -> bool:
    """Whether this is the first bank-planned job of this worker process (Z-547), counted as it is asked.

    A receipt that carries only timings cannot say whether a plan was made on a cold worker: `prestage_breakdown`
    shows a cold ENCODE, which is a different thing (a warm worker can run a cold child, and a cold worker a warm
    one). This answers from the process itself, once per plan."""
    global _BANK_PLANS_MADE
    first = _BANK_PLANS_MADE == 0
    _BANK_PLANS_MADE += 1
    return first


def _encode_text_via_child(family: str, prompt: str, negative: str, note=None, job_id: str | None = None) -> dict:
    """Run the cold text encode in a short-lived child (Z-343); return what it staged.

    The child is ``sys.executable`` with this process's environment - so the TEMP/TMP/TMPDIR pins on
    S: travel with it - spawned from the engine side only. Its own spill samples ride back in the
    result and are emitted here as ``vram`` lines stamped with their source, so the guard judges the
    encode as part of the job instead of not seeing it."""
    import os as _os                                   # noqa: PLC0415
    import sys as _sys                                 # noqa: PLC0415
    import tempfile as _tempfile                       # noqa: PLC0415
    from . import encode_child as _child                # noqa: PLC0415

    staging = _tempfile.mkdtemp(prefix="z343_encode_")
    work = Path(staging)
    # the user's Settings choice (1, 2 or 4; null while the split default decides) is process-local to this
    # worker, so it has to travel in the request or the child encodes under the default whatever was chosen
    request = {"family": family, "prompt": prompt, "negative": negative,
               "memory_profile": config.memory_profile_override()}
    try:
        result = _child.run_child(
            request, python=_sys.executable, cwd=Path(__file__).resolve().parents[2],
            env=dict(_os.environ), request_path=work / "request.json",
            result_path=work / "result.json", log_path=work / "child.log")
    except _child.EncodeChildFailed as exc:
        if job_id and getattr(exc, "spill", None):
            _child.record_child_spill(job_id, exc.spill)     # Z-409: a breach receipt shows the figures its error names
        raise HybridStagingRefused(str(exc)) from exc
    _record_child_exit(job_id)                                # Z-546: ended NORMALLY now; Z-556: not in a `finally`

    spill = result.get("spill") or {}
    if job_id:
        _child.record_child_spill(job_id, spill)      # folded by the job's next vram event
    if note is not None:
        if spill.get("samples"):
            note(f"hybrid: cold text encode in a child, peak shared {spill.get('peak_shared_process_mb')} MB "
                 f"over {spill.get('samples')} samples (source {spill.get('source')})")
        else:
            note("hybrid: cold text encode in a child reported NO spill samples - the guard cannot see "
                 "this encode (Z-343 condition 5)")
    return result


def _encode_text_hidden_states_worker(job: dict, note=None) -> dict:
    """The real encoder path: run the family's text encoder on the resident pipeline and
    stage its raw hidden states. Only callable inside the worker (torch + the pipeline)."""
    import torch                                                    # noqa: PLC0415
    family = resolve_family(job.get("model_id") or "")
    prompt = job.get("prompt") or ""
    spec = FAMILY_SPECS.get(family, {})
    if spec.get("kind", "image") == "video":
        prompt = camera_motion_prompt(prompt, job.get("camera_motion"))
    negative = job.get("negative_prompt") or ""

    cache = next((c for c in PipelineCache._instances if c.key == family and c.handle), None)
    if cache is None:
        # Z-343: the cold encode runs in a CHILD. In-process, the HIP runtime keeps the encoder's
        # committed segments until this process exits (rocm_pacing.py:296-302), and G4 measured the
        # consequence: an in-process release, a counter that did not move, 3,543 MB held after a new
        # prompt. The child dies and returns the commit. There is no in-process fallback: one would
        # recreate the residue and make the acceptance unmeasurable.
        #
        # The one exception is a CUDA worker that takes a warm encoder (the default on Linux, ZETHUS_WARM_ENCODER=0 refuses
        # it): the CUDA runtime gives its memory back without the process ending, so the encoder stays in this worker
        # between jobs and a new prompt costs its forward pass. A host short of memory, or an encode already running,
        # takes the child.
        if warm_encoder_wanted():
            warm = _encode_text_warm(family, prompt, negative, note)
            if warm is not None:
                return warm
        return _encode_text_via_child(family, prompt, negative, note, job_id=job.get("job_id"))

    handle = cache.ensure(family, note)
    encoder = (handle.get("pipe") or {}).get("text_encoder")
    if encoder is None:
        raise RuntimeError(f"{family}: no text encoder in the resident pipeline")
    if not hasattr(encoder, "encode_raw"):
        raise RuntimeError(f"{family}: the text encoder does not expose encode_raw, so the "
                           "hybrid pre-stage cannot reproduce the pipeline's own material")
    with torch.no_grad():
        positive, mask = stack_text_states(encoder.encode_raw(prompt, padding_side="left"))
        negative_pair = (stack_text_states(encoder.encode_raw(negative, padding_side="left"))
                         if negative else (None, None))
    # the encoder is already resident here, so its load share is zero
    return {"text_hidden_states": positive, "text_attention_mask": mask,
            "negative_text_hidden_states": negative_pair[0],
            "negative_text_attention_mask": negative_pair[1],
            "prompt": prompt, "negative_prompt": negative, "family": family,
            "encoder_load_ms": 0.0}


def hybrid_prestage(job: dict, *, emit, encode=None, flush=None, staging_root=None,
                    conditions=None, hybrid_components=None, flush_policy: str = "full",
                    core_text: bool = False, core_decode: bool = False,
                    core_pictures: bool = False) -> dict:
    """The explicit hybrid pre-stage (Z-110; the H3 family has its own, Z-141).

    1. encode the prompt (and the negative prompt) with the Python-resident text encoder;
    2. stage the hidden states as safetensors under ``Temp/ipc_staging/<job>/``;
    3. release (or demote, ``flush_policy``, Z-185) the resident pipeline and flush VRAM;
    4. return the GenerateSpec additions the handoff needs.

    ``h3_fl2va`` dispatches to :func:`app.engine.h3_hybrid.h3_prestage`, which stages the
    Qwen3-VL context and token tags plus the deterministic CPU noise tape. The route's
    own component split arrives as ``hybrid_components`` (Cursor 17:50: the staged list
    must be the manifest entry's, never a hardcoded subset - the dispatch runs the
    post-stage only for the components the route names). ``encode``, ``conditions`` and
    ``flush`` are injectable so the probes run this on the CPU with no torch and no
    model. A benchmark/strict job is refused here, not silently hybridised.
    """
    from .ipc import staging

    family = resolve_family(job.get("model_id") or "")
    # all H3 families share the hybrid handoff (Lead directive 2026-10-29 19:30):
    # the same Qwen3-VL text encoder, token tags and CPU noise tape, staged by
    # h3_hybrid for the FL2VA route and the FastH3 Omni route alike. A fasth3 job
    # falling through to the Z-110 text-only path would stage the wrong material.
    if family in H3_HYBRID_STAGE_FAMILIES or family == "ph3_image" or family == "minimax_h3_image" or family == "minimax_h3_image_hybrid" or (family and family.startswith("h3_")):
        from . import h3_hybrid
        return h3_hybrid.h3_prestage(job, emit=emit, encode=encode, flush=flush,
                                     conditions=conditions, staging_root=staging_root,
                                     hybrid_components=hybrid_components,
                                     flush_policy=flush_policy, core_text=core_text,
                                     core_decode=core_decode, core_pictures=core_pictures)
    job_id = job.get("job_id") or "unnamed"
    if job.get("benchmark") or job.get("strict_backend"):
        raise HybridStagingRefused(
            "a benchmark/strict run refuses the hybrid route: its text stage would run on a "
            "different backend than the part being measured")
    root = staging_root if staging_root is not None else config.WORKSPACE_ROOT
    directory = staging.stage_dir(root, job_id)
    note = None if emit is None else (lambda message: emit({"event": "model_load",
                                                            "job_id": job_id, "phase": message}))
    clock = _PrestageClock()
    # Z-185 commit 3: the negative is only real when the run applies guidance > 1.0 - at
    # guidance 1.0 (every LTX distilled / uncensored family and both H3 hybrids) the
    # classifier-free-guidance branch never reads it, so encoding it is a whole second
    # encoder pass wasted (fp32 [tokens, 3840, 49], ~770 MB staged, plus the second
    # standalone encode). None/0 cfg is Z-184's "no opinion" -> the family's own.
    #
    # Plan v4 section 5.3 C1 part 3 pins a stronger rule for the LTX route: never stage a
    # negative there, at any cfg. The core fixes that route's guide at 1.0 and refuses a
    # job that asks for anything else ("cfg must be 1.0 for the distilled route",
    # ipc_engine.cpp:465), and the pre-stage runs before the core sees the job - so the
    # second encoder pass and its ~770 MB write are spent on a job that is about to be
    # refused. Scoped to LTX on purpose: wan 2.2's guide is 3.5 by default and its negative
    # is read, so the guidance test above still decides there.
    ltx_route = family.startswith("ltx25")
    effective_negative = "" if ltx_route or _effective_guidance(job, family) <= 1.0 \
        else (job.get("negative_prompt") or "")
    # HELD (owner option c, not on the assembly line): a non-empty negative this encoder blanks at guidance 1.0 is
    # not applied, so the job record says so. The note rides the job's event stream (the pre-stage's note callable).
    if not ltx_route and not effective_negative and (job.get("negative_prompt") or "") and note is not None:
        note(f"{family}: the negative prompt is not applied at guidance {_effective_guidance(job, family):g} "
             "(the encoder runs the positive prompt only; a guidance above 1.0 applies it)")
    # the cache key (Z-185 commit 2) rides the EFFECTIVE negative: two guidance-1.0 jobs
    # that differ only in an unread negative share one entry, and a guidance-3.5 job
    # with the same prompt gets its own (its staged bytes really do include the pass).
    # On the LTX route the effective negative is always empty, so a job that asks for
    # cfg 3.5 shares the entry with the same prompt at the family's own guide - the bytes
    # it would have staged are the same bytes, which is the point of the rule.
    cache_on = _text_cache_enabled()
    cache_key = _text_cache_key(family, job.get("prompt") or "", effective_negative,
                                job.get("camera_motion") or "")
    cache_dir = _text_cache_dir(root, family, cache_key)
    cached = (_text_cache_load(cache_dir, directory, ("text_hidden_states",),
                               optional=("negative_text_hidden_states",)) if cache_on else None)
    if cached is not None:
        # Z-185 commit 2: no encoder, no write - the staged text bytes depend on the key
        # inputs only, so the linked files are the ones the encode would have produced
        result = {"text_hidden_states_path": cached["text_hidden_states"]["path"],
                  "hybrid_components": [c for c in (hybrid_components or [HYBRID_TEXT_ENCODER])
                                        if c in (HYBRID_TEXT_ENCODER,)] or [HYBRID_TEXT_ENCODER],
                  "staging": {"dir": str(directory),
                              "text_hidden_states": cached["text_hidden_states"],
                              "prompt": job.get("prompt"), "family": family,
                              "text_cache": {"hit": True, "key": cache_key}}}
        if "negative_text_hidden_states" in cached:
            result["negative_text_hidden_states_path"] = cached["negative_text_hidden_states"]["path"]
            result["staging"]["negative_text_hidden_states"] = cached["negative_text_hidden_states"]
        if note is not None:
            note(f"hybrid: staged text cache HIT {cache_key} (encoder skipped)")
    else:
        with clock.span("encode"):
            # the encoder sees the EFFECTIVE negative (commit 3): empty at guidance 1.0,
            # so both real encoder paths skip their second pass entirely
            states = (encode or _encode_text_hidden_states_worker)(
                {**job, "negative_prompt": effective_negative}, note)
        # the encoder's own load share, when the real path reported one (an injected probe
        # encoder does not; the span above still names the whole encode wall)
        reported_load = states.pop("encoder_load_ms", None)
        if reported_load is not None:
            clock.subshare("encoder_load_ms", reported_load)
        with clock.span("stage_write"):
            import numpy as np                                            # noqa: PLC0415
            positive = np.asarray(states["text_hidden_states"], dtype="<f4")
            tensors = {"hidden_states": positive}
            if states.get("text_attention_mask") is not None:
                tensors["attention_mask"] = np.asarray(states["text_attention_mask"], dtype="<f4")
            write = staging.write_safetensors(directory / "text_hidden_states.safetensors", tensors)
            cache_files = {"text_hidden_states": {"shape": list(positive.shape),
                                                  "sha256": write["sha256"],
                                                  "bytes": write["bytes"]}}
        result = {"text_hidden_states_path": write["path"],
                  # the route's own split when the dispatch hands it in (the text pre-stage
                  # can only ever own the encoder side, so a post-stage component here would
                  # be a manifest lie - but the list still comes from the route, not code)
                  "hybrid_components": [c for c in (hybrid_components or [HYBRID_TEXT_ENCODER])
                                        if c in (HYBRID_TEXT_ENCODER,)] or [HYBRID_TEXT_ENCODER],
                  "staging": {"dir": str(directory),
                              "text_hidden_states": cache_files["text_hidden_states"],
                              "prompt": states.get("prompt"), "family": states.get("family"),
                              "text_cache": {"hit": False, "key": cache_key}}}
        negative = states.get("negative_text_hidden_states")
        if negative is not None:
            negative = np.asarray(negative, dtype="<f4")
            negative_tensors = {"hidden_states": negative}
            if states.get("negative_text_attention_mask") is not None:
                negative_tensors["attention_mask"] = np.asarray(
                    states["negative_text_attention_mask"], dtype="<f4")
            write_n = staging.write_safetensors(directory / "negative_text_hidden_states.safetensors",
                                                negative_tensors)
            result["negative_text_hidden_states_path"] = write_n["path"]
            result["staging"]["negative_text_hidden_states"] = {"shape": list(negative.shape),
                                                               "sha256": write_n["sha256"],
                                                               "bytes": write_n["bytes"]}
            cache_files["negative_text_hidden_states"] = result["staging"]["negative_text_hidden_states"]
        # the entry is complete: link the staged files into the cache (best effort)
        if cache_on:
            result["staging"]["text_cache"].update(_text_cache_receipt(
                _text_cache_commit(cache_dir, directory, cache_files)))
    kept = (directory / "manifest.json")
    kept.write_text(json.dumps({"job_id": job_id, **result["staging"]}, indent=2), encoding="utf-8")
    # stage first, then free: the core is handed the job only after the VRAM is back.
    # policy comes from the dispatch's decision (Z-185 commit 1); an injected flush
    # (the probes) keeps its own signature and takes no policy
    with clock.span("flush"):
        if flush is not None:
            facts = flush(note)
        else:
            facts = _flush_worker_vram(note, policy=flush_policy)
        result["flush"] = facts
    _hybrid_last_family["family"] = family
    result["prestage_breakdown"] = clock.breakdown()
    if note is not None:
        phases = result["prestage_breakdown"]["phases_ms"]
        note("prestage breakdown: " + ", ".join(f"{name} {value:g} ms"
                                                for name, value in phases.items())
             + f" (total {result['prestage_breakdown']['total_ms']:g} ms)")
    return result


CORE_TEXT_CAPABILITY = "text.gemma4"        # IPC 1.4: the core advertises it when it can encode a prompt itself


def core_text_setting() -> str | None:
    """The owner's word in ``ZETHUS_GEMMA_CORE``: ``"on"`` (1, true, yes, on), ``"off"`` (0, false, no, off), or None when it says nothing and the
    product's default decides (see ``core_text_wanted``)."""
    raw = os.environ.get("ZETHUS_GEMMA_CORE", "").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return "on"
    if raw in ("0", "false", "no", "off"):
        return "off"
    return None


def core_text_requested() -> bool:
    """``ZETHUS_GEMMA_CORE=1`` asks for the core's own Gemma 4 text encoder by name, whatever state the core claims it at."""
    return core_text_setting() == "on"


def core_text_wanted(family: str, hybrid_components, core_capabilities: dict | None = None) -> bool:
    """Whether this job's text is encoded by the core (IPC 1.4) in place of the staged states of the worker's encoder: an LTX family whose route keeps
    nothing but the text encoder here, and a connected core that advertised ``text.gemma4`` (a core that did not would refuse the ids by name, so none are
    sent to it). Then ``ZETHUS_GEMMA_CORE`` decides: ``0`` keeps the worker's encoder, ``1`` uses the core's whatever it claims, and when it says nothing the
    core's is used only if the core's own claim for ``text.gemma4`` reaches the route table's minimum (``e2e_verified``): a judged stage is the default, an
    unjudged one (a build that carries it and no claim, like the AMD cell's) stays opt-in."""
    setting = core_text_setting()
    if setting == "off" or not family.startswith("ltx25"):
        return False
    if tuple(hybrid_components or ()) != (HYBRID_TEXT_ENCODER,):
        return False
    capabilities = core_capabilities
    if capabilities is None:
        from .ipc import connected_core_capabilities
        capabilities = connected_core_capabilities()
    state = (capabilities or {}).get(CORE_TEXT_CAPABILITY)
    if not state:
        return False
    if setting == "on":
        return True
    from .ipc import routing
    return routing.qualification_at_least(state)


CORE_H3_TEXT_CAPABILITY = "text.qwen3vl"    # IPC 1.4: the core advertises it when it can encode an H3 prompt itself (the Qwen3-VL layers)
H3_CORE_TEXT_FAMILIES = ("h3_fl2va", "h3_eros", "h3_fasth3_omni", "h3_fl2va_w4a8", "h3_fasth3_omni_w4a8", "h3_ref2va_w4a8")
# The owner's word of 2026-11-07 (msg-46, "default now"): for these families the core's own text encoder and clip decode are the default of a job that goes
# to the core at all, whatever state the core's claim for the two stages is at (neither has a claim yet: both are measured, 26.4 s a clip, not judged). The
# word covers the two stages; it does not promote a family to the core (that is the route table's entry and the judged run behind it), and ``=0`` still
# keeps the worker's. Every other H3 family keeps the rule that an unjudged stage is an opt-in.
H3_CORE_STAGE_DEFAULT_FAMILIES = ("h3_eros", "h3_fl2va_w4a8", "h3_fasth3_omni_w4a8", "h3_ref2va_w4a8")


def core_h3_text_setting() -> str | None:
    """The owner's word in ``ZETHUS_QWEN_CORE``: ``"on"`` (1, true, yes, on), ``"off"`` (0, false, no, off), or None when it says nothing and the
    product's default decides (see ``core_h3_text_wanted``)."""
    raw = os.environ.get("ZETHUS_QWEN_CORE", "").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return "on"
    if raw in ("0", "false", "no", "off"):
        return "off"
    return None


def core_h3_text_wanted(family: str, job: dict | None = None, core_capabilities: dict | None = None) -> bool:
    """Whether this H3 job's text is encoded by the core (IPC 1.4, the capability ``text.qwen3vl``) in place of the worker's Qwen3-VL: an H3 family, a
    prompt with no first/last picture (a picture is shown to the encoder, which needs the vision tower the core does not have: those jobs keep staging
    their text), and a connected core that advertised the capability (a core that did not would refuse the ids by name, so none are sent to it). Then
    ``ZETHUS_QWEN_CORE`` decides: ``0`` keeps the worker's encoder, ``1`` uses the core's whatever it claims, and when it says nothing the core's is used
    for the families the owner made the stage's default (``H3_CORE_STAGE_DEFAULT_FAMILIES``, Eros) and, for the others, only if the core's own claim for
    ``text.qwen3vl`` reaches the route table's minimum (``e2e_verified``): a judged stage is the default, an unjudged one stays opt-in."""
    setting = core_h3_text_setting()
    if setting == "off" or family not in H3_CORE_TEXT_FAMILIES:
        return False
    job = job or {}
    if job.get("benchmark") or job.get("strict_backend"):
        return False
    if any(job.get(key) is not None for key in ("image_b64", "image_path", "image_end_b64", "image_end_path")):
        return False
    # Z-845: references need the core's picture stage (its vision tower); until a core that
    # advertises pictures.h3 claims that stage, keep the worker's staged text for these jobs.
    if job.get("image_refs") and not core_h3_pictures_wanted(family, job, core_capabilities):
        return False
    capabilities = core_capabilities
    if capabilities is None:
        from .ipc import connected_core_capabilities
        capabilities = connected_core_capabilities()
    state = (capabilities or {}).get(CORE_H3_TEXT_CAPABILITY)
    if not state:
        return False
    if setting == "on" or family in H3_CORE_STAGE_DEFAULT_FAMILIES:
        return True
    from .ipc import routing
    return routing.qualification_at_least(state)


CORE_H3_DECODE_CAPABILITY = "decode.h3"    # IPC 1.5: the core advertises it when it can decode an H3 clip itself (the two VAEs on the job's own context)


def core_h3_decode_setting() -> str | None:
    """The owner's word in ``ZETHUS_H3_CORE_DECODE``: ``"on"`` (1, true, yes, on), ``"off"`` (0, false, no, off), or None when it says nothing and the
    product's default decides (see ``core_h3_decode_wanted``)."""
    raw = os.environ.get("ZETHUS_H3_CORE_DECODE", "").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return "on"
    if raw in ("0", "false", "no", "off"):
        return "off"
    return None


def core_h3_decode_wanted(family: str, job: dict | None = None, core_capabilities: dict | None = None) -> bool:
    """Whether the core decodes this H3 job's clip itself (IPC 1.5, the capability ``decode.h3``) in place of the worker's two VAEs: an H3 family and a
    connected core that advertised the capability (a core that did not would answer with the latents alone, and the job would be left with nothing to
    mux). Then ``ZETHUS_H3_CORE_DECODE`` decides: ``0`` keeps the worker's VAEs, ``1`` uses the core's whatever it claims, and when it says nothing the
    core's are used for the families the owner made the stage's default (``H3_CORE_STAGE_DEFAULT_FAMILIES``, Eros) and, for the others, only if the core's own
    claim for ``decode.h3`` reaches the route table's minimum (``e2e_verified``): a judged stage is the default, an unjudged one stays opt-in. The opt-in native video decode of the worker's post-stage (``ZETHUS_NATIVE_VAE``) is superseded when this is on."""
    setting = core_h3_decode_setting()
    if setting == "off" or family not in H3_CORE_TEXT_FAMILIES:
        return False
    job = job or {}
    if job.get("benchmark") or job.get("strict_backend"):
        return False
    capabilities = core_capabilities
    if capabilities is None:
        from .ipc import connected_core_capabilities
        capabilities = connected_core_capabilities()
    state = (capabilities or {}).get(CORE_H3_DECODE_CAPABILITY)
    if not state:
        return False
    if setting == "on" or family in H3_CORE_STAGE_DEFAULT_FAMILIES:
        return True
    from .ipc import routing
    return routing.qualification_at_least(state)


CORE_H3_PICTURES_CAPABILITY = "pictures.h3"    # IPC 1.6: the core advertises it when it can take an H3 job's first and last pictures as pixels (encoder, vision tower, tape)
# The families whose pictures the core makes by default: the same as the text stage's and the decode's (H3_CORE_STAGE_DEFAULT_FAMILIES), by the owner's word of
# 2026-11-07 (msg-41: only native implementations). The stage was checked on the card against the worker's own picture stage on 2026-11-08, the same job run twice
# on the core's transformer, once with the worker's pictures and once with the core's: FL2VA W4A8 with a first and a last picture (video cosine 0.9974, audio 0.9632),
# with a first picture only (0.9930, 0.9985), FastH3 Omni W4A8 with both (0.9667, 0.9993) and Eros with both (0.9568, 0.9811). It has no claim of its own, so any
# other family stays an opt-in (ZETHUS_H3_CORE_PICTURES=1) until one exists; ZETHUS_H3_CORE_PICTURES=0 gives the worker's pictures back to these.
H3_CORE_PICTURES_DEFAULT_FAMILIES: tuple[str, ...] = H3_CORE_STAGE_DEFAULT_FAMILIES


def core_h3_pictures_setting() -> str | None:
    """The owner's word in ``ZETHUS_H3_CORE_PICTURES``: ``"on"`` (1, true, yes, on), ``"off"`` (0, false, no, off), or None when it says nothing and the
    product's default decides (see ``core_h3_pictures_wanted``)."""
    raw = os.environ.get("ZETHUS_H3_CORE_PICTURES", "").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return "on"
    if raw in ("0", "false", "no", "off"):
        return "off"
    return None


def core_h3_pictures_wanted(family: str, job: dict | None = None, core_capabilities: dict | None = None) -> bool:
    """Whether the core makes this H3 job's pictures itself (IPC 1.6, the capability ``pictures.h3``) in place of the worker's video VAE encoder and Qwen3-VL:
    an H3 family, a job with a first and/or last picture, and a connected core that advertised the capability (a core that did not would refuse the pixel
    fields by name, so none are sent to it). Then ``ZETHUS_H3_CORE_PICTURES`` decides: ``0`` keeps the worker's, ``1`` uses the core's whatever it claims, and
    when it says nothing the core's is used for the families in ``H3_CORE_PICTURES_DEFAULT_FAMILIES`` and, for the others, only if the core's own claim for
    ``pictures.h3`` reaches the route table's minimum (``e2e_verified``): a judged stage is the default, an unjudged one stays opt-in."""
    setting = core_h3_pictures_setting()
    if setting == "off" or family not in H3_CORE_TEXT_FAMILIES:
        return False
    job = job or {}
    if job.get("benchmark") or job.get("strict_backend"):
        return False
    if not any(job.get(key) is not None for key in ("image_b64", "image_path", "image_end_b64", "image_end_path")) \
            and not job.get("image_refs"):
        return False
    capabilities = core_capabilities
    if capabilities is None:
        from .ipc import connected_core_capabilities
        capabilities = connected_core_capabilities()
    state = (capabilities or {}).get(CORE_H3_PICTURES_CAPABILITY)
    if not state:
        return False
    if setting == "on" or family in H3_CORE_PICTURES_DEFAULT_FAMILIES:
        return True
    from .ipc import routing
    return routing.qualification_at_least(state)


def core_h3_tape_wanted(family: str, job: dict | None = None, core_capabilities: dict | None = None) -> bool:
    """Whether the core draws this H3 job's noise tape itself (IPC 1.8, the capability ``tape.h3``)
    in place of the gateway's ``draw_initial_noise``: an H3 family, a text-only job (a job with
    pictures draws its tape in the core's picture stage already), and a connected core that
    advertised the capability (a core that did not would refuse the two omitted files by name).
    Then ``ZETHUS_H3_CORE_TAPE`` decides: ``0`` keeps drawing it here, ``1`` omits the two files
    whatever the core claims, and when it says nothing the core's is used only if its own claim
    for ``tape.h3`` reaches the route table's minimum (``e2e_verified``): a judged stage is the
    default, an unjudged one stays opt-in. The core's draw is the same tape within the generator
    port's parity tolerance (h3_torch_rng.hpp is the torch CPU generator's port; observed max
    |err| ~1e-7, the golden's 2e-5 standard - not bit-exact), so the same seed is the same tape
    for every purpose but a byte-identical clip digest; only the draw moves."""
    setting = core_h3_tape_setting()
    if setting == "off" or family not in H3_CORE_TEXT_FAMILIES:
        return False
    job = job or {}
    if job.get("benchmark") or job.get("strict_backend"):
        return False
    if any(job.get(key) is not None for key in ("image_b64", "image_path", "image_end_b64", "image_end_path")):
        return False
    if job.get("image_refs"):  # a reference latent rides its own noise draw from the tape's generator: the tape stays here
        return False
    capabilities = core_capabilities
    if capabilities is None:
        from .ipc import connected_core_capabilities
        capabilities = connected_core_capabilities()
    state = (capabilities or {}).get("tape.h3")
    if not state:
        return False
    if setting == "on":
        return True
    from .ipc import routing
    return routing.qualification_at_least(state)


def core_h3_tape_setting() -> str | None:
    """The owner's word in ``ZETHUS_H3_CORE_TAPE``: ``"on"`` (1, true, yes, on), ``"off"`` (0, false, no, off), or None when it says nothing and the claim decides."""
    raw = os.environ.get("ZETHUS_H3_CORE_TAPE", "").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return "on"
    if raw in ("0", "false", "no", "off"):
        return "off"
    return None


def text_token_ids_digest(ids) -> str:
    """SHA-256 (lower-case hex) of the ids as the IPC carries them, int32 little endian: the same figure the core's receipt (``staged_text.token_ids_sha256``) and a
    direct-drive run (``text conditioning ids: N ids, sha256 H``) give for the prompt, so that the three can say they were given the same one without carrying it."""
    import hashlib
    import struct
    return hashlib.sha256(struct.pack(f"<{len(ids)}i", *ids)).hexdigest()


def core_text_prestage(job: dict, *, emit, flush=None, encoder_file=None) -> dict:
    """The pre-stage of a job whose text the core encodes itself (IPC 1.4): the prompt becomes its token ids (the engine's own
    tokenizer through :mod:`app.engine.gemma_tokens`, no torch), the worker's warm text encoder and resident pipelines are released so
    the card is the core's, and the ids ride the job to the core, which runs the Gemma 4 encoder, the text head and everything after it.
    Nothing is staged, so there is no text cache either: the core's encode is a few seconds of streamed weights and no host copy. The
    route keeps no component here (``hybrid_components`` is empty), so the receipt's ``component_routes`` are the core's own words.
    ``flush`` and ``encoder_file`` are injectable so a probe runs it with no worker and no checkpoint."""
    from . import gemma_tokens

    family = resolve_family(job.get("model_id") or "")
    job_id = job.get("job_id") or "unnamed"
    if job.get("benchmark") or job.get("strict_backend"):
        raise HybridStagingRefused(
            "a benchmark/strict run refuses the hybrid route: its text stage would run on a "
            "different backend than the part being measured")
    note = None if emit is None else (lambda message: emit({"event": "model_load", "job_id": job_id, "phase": message}))
    clock = _PrestageClock()
    with clock.span("tokenize"):
        if encoder_file is None:
            named = ((FAMILY_SPECS.get(family) or {}).get("files") or {}).get("text_encoder")
            if not named:
                raise HybridStagingRefused(f"no text encoder is known for the model {job.get('model_id')!r}: the core's own text stage has nothing to tokenise for")
            encoder_file = _ck(named)
        # the prompt the worker's encoder would be given: a video family's job has its camera move appended (_encode_text_hidden_states_worker),
        # so the core's ids are the same words' ids and a camera move chosen in the Studio is not lost on this route
        prompt = job.get("prompt") or ""
        if ((FAMILY_SPECS.get(family) or {}).get("kind", "image")) == "video":
            prompt = camera_motion_prompt(prompt, job.get("camera_motion"))
        ids = gemma_tokens.prompt_token_ids(encoder_file, prompt)
    with clock.span("flush"):
        release_warm_encoders()                       # the core's encoder replaces the worker's: its host copy and card memory go back
        facts = flush(note) if flush is not None else _flush_worker_vram(note, policy="full")
    _hybrid_last_family["family"] = family
    result = {"text_token_ids": ids, "hybrid_components": [], "flush": facts,
              "staging": {"family": family, "text_stage": "core_gemma4", "prompt": job.get("prompt"), "tokens": len(ids),
                          "camera_motion": job.get("camera_motion") or None, "encoded_prompt": prompt,
                          "token_ids_sha256": text_token_ids_digest(ids),
                          "encoder_checkpoint": Path(str(encoder_file)).name},
              "prestage_breakdown": clock.breakdown()}
    if note is not None:
        phases = result["prestage_breakdown"]["phases_ms"]
        note(f"core text: {len(ids)} tokens for the core's own encoder; prestage "
             + ", ".join(f"{name} {value:g} ms" for name, value in phases.items()))
    return result


# ---------------------------------------------------------------------------
# Native DiT (Qwen-Image-2.1 / Krea 2) text prestage. These families are native-mode, so the
# hybrid prestage above never runs for a job; the core needs the prompt's token ids to run its own
# Qwen3-VL 4B/8B encoder (stage C, native/core/src/dit2d_pipeline.cpp). Tokenise with the family's
# own Qwen3-VL tokenizer, torch-free, and ride the ids on the job (native_client sends them inline).
# ---------------------------------------------------------------------------
NATIVE_DIT2D_FAMILIES = frozenset({"qwen21_turbo", "qwen21_base", "qwen21_noctq",
                                  "krea_noct", "krea2_turbo", "krea2_raw"})
NATIVE_LTX_FAMILIES = frozenset({"ltx25_distilled", "ltx25_uncensored",
                                 "ltx23_distilled", "ltx23_uncensored", "sulphur"})
NATIVE_DIT2D_KREA_FAMILIES = frozenset({"krea_noct", "krea2_turbo", "krea2_raw"})
NATIVE_DIT2D_TOKENIZERS = {
    "qwen21_turbo": QWEN21_ENCODER, "qwen21_base": QWEN21_ENCODER, "qwen21_noctq": QWEN21_ENCODER,
    "krea_noct": "Qwen3-VL-4B-Instruct/Qwen3-VL-4B-Instruct_text_bf16.safetensors",
    "krea2_turbo": "Qwen3-VL-4B-Instruct/Qwen3-VL-4B-Instruct_text_bf16.safetensors",
    "krea2_raw": "Qwen3-VL-4B-Instruct/Qwen3-VL-4B-Instruct_text_bf16.safetensors",
}


def native_dit2d_prestage(job: dict, *, emit=None) -> dict:
    """Return the prompt's token ids for a native DiT job, tokenised with the family's encoder.

    No torch, no worker, no staged states: the core runs the text encoder itself. Refuses by name
    when a family has no known tokenizer, so a job never reaches the core with an empty text stage.
    """
    from . import qwen_tokens

    family = resolve_family(job.get("model_id") or "")
    if family not in NATIVE_DIT2D_FAMILIES:
        raise HybridStagingRefused(f"family {family!r} has no native DiT text prestage")
    named = NATIVE_DIT2D_TOKENIZERS.get(family)
    encoder = _ck(named) if named else ""
    krea = family in NATIVE_DIT2D_KREA_FAMILIES
    # Resolve the tokenizer beside this encoder's own checkpoint: the 8B folder ships
    # tokenizer_legacy.json, the 4B folder ships tokenizer.json. Resolving by bare filename
    # through _ck could pick a different model's tokenizer.
    tokenizer_name = "tokenizer.json" if krea else "tokenizer_legacy.json"
    tokenizer_file = Path(encoder).parent / tokenizer_name if encoder else Path()
    if not tokenizer_file.is_file():
        raise HybridStagingRefused(f"no Qwen3-VL tokenizer for family {family!r}: {tokenizer_file!r}")
    tok = qwen_tokens.QwenPromptTokenizer(str(tokenizer_file))
    prompt = job.get("prompt") or ""
    if krea:
        ids = tok.encode_krea_conditioning(prompt)
    else:
        # the reference's t2i template (system + user + assistant); the core drops the 14 system rows
        ids = tok.encode_qwen21_conditioning(prompt)
    if not ids:
        raise HybridStagingRefused(f"the tokenizer produced no ids for family {family!r}")
    staged = {"text_token_ids": ids, "hybrid_components": [],
              "staging": {"family": family, "text_stage": "core_qwen3vl", "prompt": prompt,
                          "tokens": len(ids), "token_ids_sha256": text_token_ids_digest(ids),
                          "tokenizer": tokenizer_file.name,
                          "conditioning": "krea_cond" if krea else "qwen21_cond"}}
    # Krea conditioning (edit/style/pose), native: every picture rides as a conditioning
    # picture - grounded in the text encoding (vision spans spliced into the ids after the
    # 34-token prefix) and prepended as latent tokens in the denoise stage, the reference's
    # two halves (krea2_main.py: grounding_images + reference_tokens). Order: pose first,
    # then references (the worker's construction). A PV pose is extracted here (the DWPose
    # detector is the one Python island left; generation itself is all core).
    if krea:
        refs = [r for r in (job.get("krea_ref_images") or []) if r]
        pose = job.get("krea_pose_image")
        pose_mode = (job.get("krea_pose_mode") or "PV").strip().upper()
        pictures = []
        if pose:
            pose_img = _load_ref_image(pose)
            if pose_img is None:
                raise HybridStagingRefused(f"the Krea pose image could not be read for family {family!r}")
            if pose_mode != "V":
                try:
                    from .krea_pose import extract_openpose

                    _res = str(job.get("resolution") or "1024x1024").lower()
                    _w_s, _, _h_s = _res.partition("x")
                    res_w, res_h = int(_w_s or 1024), int(_h_s or 1024)
                    pose_img = extract_openpose(pose_img, res_w, res_h)
                except Exception as exc:  # noqa: BLE001 - named refusal, never a silent drop
                    raise HybridStagingRefused(
                        f"Krea pose extraction (PV) failed for family {family!r}: {exc}") from exc
            pictures.append(pose_img)
        for ref_src in refs:
            ref_img = _load_ref_image(ref_src)
            if ref_img is None:
                raise HybridStagingRefused(f"the Krea reference image could not be read for family {family!r}")
            pictures.append(ref_img)
        if pictures:
            import io as _io

            # Grounding span sizes: the reference caps grounding pictures at a 768 edge, then
            # the processor smart-resizes (factor 32). Mirror that arithmetic here; the core
            # recomputes the same grid in its tower path and refuses on any mismatch.
            def _merged_tokens(w: int, h: int) -> int:
                import math

                if max(w, h) > 768:
                    s = 768.0 / max(w, h)
                    w, h = max(1, round(w * s)), max(1, round(h * s))
                factor = 32.0
                hb = max(factor, round(h / factor) * factor)
                wb = max(factor, round(w / factor) * factor)
                px = float(h * w)
                if hb * wb > 16777216:
                    beta = math.sqrt(px / 16777216.0)
                    hb = max(factor, math.floor(h / beta / factor) * factor)
                    wb = max(factor, math.floor(w / beta / factor) * factor)
                elif hb * wb < 65536:
                    beta = math.sqrt(65536.0 / px)
                    hb = math.ceil(h * beta / factor) * factor
                    wb = math.ceil(w * beta / factor) * factor
                return int(hb) // 32 * (int(wb) // 32)

            spans = []
            cond_b64 = []
            for pic in pictures:
                buf = _io.BytesIO()
                pic.convert("RGB").save(buf, format="PNG")
                cond_b64.append("data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii"))
                spans.append(_merged_tokens(pic.width, pic.height))
            prefix_len = qwen_tokens.QwenPromptTokenizer.KREA_PREFIX_TOKENS
            ids_with_spans = list(ids[:prefix_len])
            for count in spans:
                ids_with_spans += [151652] + [151655] * count + [151653]
            ids_with_spans += list(ids[prefix_len:])
            staged["text_token_ids"] = ids_with_spans
            staged["cond_picture_b64"] = cond_b64
            staged["staging"]["conditioning_refs"] = len(refs)
            staged["staging"]["conditioning_pose"] = bool(pose)
            staged["staging"]["conditioning_tokens"] = sum(spans)
    if krea:
        # CFG leg (guide > 1): the negative prompt through the same template + grounding
        # splice (the reference encodes the negative with the grounding images too). The core
        # encodes it in-stage; absent here, a cfg>1 job is refused there by name.
        neg_ids = tok.encode_krea_conditioning(job.get("negative_prompt") or "")
        if pictures:
            neg_with_spans = list(neg_ids[:prefix_len])
            for count in spans:
                neg_with_spans += [151652] + [151655] * count + [151653]
            neg_with_spans += list(neg_ids[prefix_len:])
            neg_ids = neg_with_spans
        staged["negative_token_ids"] = neg_ids
    return staged


# ---------------------------------------------------------------------------
# The first frame of an LTX clip: the core holds it at a picture the worker's video VAE encoder staged (capability ltx.first_frame)
# ---------------------------------------------------------------------------
# The engine conditions a start image by encoding it with the video VAE encoder at each stage's size and replacing the first latent frame (stage 1 at half
# the pixels of stage 2, stage 2 at the full size, the same picture in both: `image_conditionings_by_replacing_latent`). The core holds the frame at those
# latents (`ltx25::FrameCondition`) and reads no pictures, so the worker does the one thing the core has no encoder for: the encode, in a child process that
# loads the video VAE and nothing else (a second or two of weights and one convolutional pass), and writes both latents to one staged file
# (`first_frame_latent.safetensors`: "stage_1" and "stage_2", float32, [1, 128, 1, h, w]). The gateway sends it as the spec's `first_frame_latent`, the field the H3
# route's keyframe latents travel in. The same picture at the same size is the same file, so a seed sweep over one picture pays the encode once (the staged-text cache).
#
# The last frame is the same stage with the engine's other conditioning (capability ltx.last_frame): the engine takes a clip's end picture as a guide
# (`image_conditionings_by_adding_guiding_latent`), appended to the video stream after the clip's own tokens, and loads it with no resample (its entry is a
# three-tuple; the start picture's names "lanczos"). Everything else about the encode is the first frame's: the picture prepared as the worker's route prepares
# it, the encoder at the two stage sizes, both latents in one staged file (`last_frame_latent.safetensors`, the spec's `end_frame_latent`), the same child
# and the same cache (its own entry: the key names the role, so one picture used as both a first and a last frame is two encodes and two entries).
FIRST_FRAME_CACHE_VERSION = 1
FIRST_FRAME_LATENT_FILE = "first_frame_latent.safetensors"
LAST_FRAME_CACHE_VERSION = 1
LAST_FRAME_LATENT_FILE = "last_frame_latent.safetensors"


def first_frame_wanted(job: dict, family: str, core_capabilities: dict | None = None) -> bool:
    """Whether this job's start picture goes to the core as a staged latent: an LTX family's job that carries a start picture, on a core that advertised
    ``ltx.first_frame`` (a core that did not would refuse the picture by name). The ROUTE decided the rest: it keeps a first frame native only when its entry
    declares ``accepts.first_frame`` and the core's state (or the owner's ``ZETHUS_FIRST_FRAME_CORE=1``) takes it, so a job that reaches here with a picture
    on a native route is one the route took."""
    if not family.startswith("ltx25"):
        return False
    if not (job.get("image_b64") or job.get("image_path")):
        return False
    from .ipc import routing
    capabilities = core_capabilities
    if capabilities is None:
        from .ipc import connected_core_capabilities
        capabilities = connected_core_capabilities()
    return bool((capabilities or {}).get(routing.FIRST_FRAME_CAPABILITY))


def last_frame_wanted(job: dict, family: str, core_capabilities: dict | None = None) -> bool:
    """Whether this job's end picture goes to the core as a staged latent: an LTX family's job that carries one, on a core that advertised
    ``ltx.last_frame`` (a core that did not would refuse the picture by name). As for the first frame, the ROUTE decided the rest: it keeps a last frame native
    only when its entry declares ``accepts.last_frame`` and the core's state (or the owner's ``ZETHUS_LAST_FRAME_CORE=1``) takes it."""
    if not family.startswith("ltx25"):
        return False
    if not (job.get("image_end_b64") or job.get("image_end_path")):
        return False
    from .ipc import routing
    capabilities = core_capabilities
    if capabilities is None:
        from .ipc import connected_core_capabilities
        capabilities = connected_core_capabilities()
    return bool((capabilities or {}).get(routing.LAST_FRAME_CAPABILITY))


def _start_picture_bytes(job: dict) -> bytes | None:
    """The bytes of the job's start picture, read where ``_load_image_bytes`` reads it: the request's base64 (plain or a ``data:`` URL), or its stored path
    (``/outputs/...`` resolved against the outputs root)."""
    return _picture_bytes(job.get("image_b64"), job.get("image_path"))


def _end_picture_bytes(job: dict) -> bytes | None:
    """The bytes of the job's end picture, read where the start picture's are (the request's ``image_end_b64`` / ``image_end_path``)."""
    return _picture_bytes(job.get("image_end_b64"), job.get("image_end_path"))


def _picture_bytes(image_b64, image_path) -> bytes | None:
    """The bytes of a request's picture: its base64 (plain or a ``data:`` URL), or its stored path (``/outputs/...`` resolved against the outputs root)."""
    if image_b64:
        payload = image_b64.split(",", 1)[1] if image_b64.startswith("data:") else image_b64
        return base64.b64decode(payload)
    if image_path:
        source = image_path
        if source.startswith("/outputs/"):
            source = str(config.OUTPUTS_ROOT / source[len("/outputs/"):])
        return Path(source).read_bytes()
    return None


def _decode_start_picture(data: bytes):
    """The picture as ``_load_image_bytes`` hands it to the pipeline: upright by its orientation tag, RGB."""
    from PIL import Image, ImageOps
    image = ImageOps.exif_transpose(Image.open(io.BytesIO(data)))
    return image.convert("RGB")


def _picture_cache_key(role: str, version: int, family: str, picture_sha256: str, width: int, height: int, vae_file: str) -> str:
    """Everything the staged latents depend on and nothing else: the picture's role (the recipe each role encodes with), the picture's bytes, the size the clip
    is served at, the encoder's weights file, and the recipe's version. Canonical JSON, as the text cache's key is, so no two parts can run together."""
    import hashlib
    payload = json.dumps([role, version, family, picture_sha256, int(width), int(height), vae_file], separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _first_frame_cache_key(family: str, picture_sha256: str, width: int, height: int, vae_file: str) -> str:
    """The key of a staged first frame (see :func:`_picture_cache_key`)."""
    return _picture_cache_key("first_frame", FIRST_FRAME_CACHE_VERSION, family, picture_sha256, width, height, vae_file)


def _last_frame_cache_key(family: str, picture_sha256: str, width: int, height: int, vae_file: str) -> str:
    """The key of a staged last frame (see :func:`_picture_cache_key`): the same picture as a first frame is another key."""
    return _picture_cache_key("last_frame", LAST_FRAME_CACHE_VERSION, family, picture_sha256, width, height, vae_file)


def _encode_first_frame_only(request: dict, note=None) -> dict:
    """The child's half for a clip's first frame: the start picture through the family's video VAE encoder (see :func:`_encode_picture_only`)."""
    return _encode_picture_only(request, note, last=False)


def _encode_last_frame_only(request: dict, note=None) -> dict:
    """The child's half for a clip's last frame: the end picture through the same encoder, loaded as the engine loads a guide (see :func:`_encode_picture_only`)."""
    return _encode_picture_only(request, note, last=True)


def _encode_picture_only(request: dict, note=None, *, last: bool = False) -> dict:
    """The child's half: a clip's start picture (or its end picture, ``last``) through the family's video VAE encoder, at both stage sizes, with no transformer
    and no text encoder built.

    ``request`` names the family, the served size (``width`` x ``height``, the multiples of 64 the core renders) and ``picture_file`` (the picture's bytes).
    Its ``device`` is "cuda" and only a test says otherwise: the same body then runs on the CPU with the real weights, minus the memory manager's placement.
    The picture is prepared as the worker's own LTX route prepares it: upright and RGB (``_load_image_bytes``), resized to the served size (``_image_tensor``),
    then each stage's size is the engine's ``load_image_conditioning`` ([-1, 1], bfloat16; lanczos for the start picture, whose entry names it, and none for the
    end picture, whose entry is a guide's three-tuple) and the encoder is the engine's ``encode_video``. Stage 1
    is half the served size, which is what ``distilled_pipeline`` conditions its first pass at. Returns ``stage_1`` and ``stage_2`` as float32 arrays
    [1, 128, 1, h / 32, w / 32] and the facts the receipt carries; the encoder is released and the allocator emptied before it returns."""
    import numpy as np                                              # noqa: PLC0415
    import torch                                                    # noqa: PLC0415

    note = note or (lambda _message: None)
    noun = "last frame" if last else "first frame"
    resample = None if last else "lanczos"
    family = request["family"]
    width, height = int(request["width"]), int(request["height"])
    if width <= 0 or height <= 0 or width % 64 or height % 64:
        raise ValueError(f"the {noun.replace(' ', '-')} encode takes the served size, a multiple of 64 on both sides; got {width}x{height}")
    device_name = str(request.get("device") or "cuda")
    on_card = device_name == "cuda"
    spec = FAMILY_SPECS[family]
    vae_file = spec["files"]["video_vae"]
    load_started = time.perf_counter()
    prepare_environment()
    config.set_profile_for_kind(spec.get("kind", "video"))
    from accelerate import init_empty_weights                        # noqa: PLC0415
    from mmgp import offload as mmgp_offload                         # noqa: PLC0415
    from models.ltx2.ltx2 import (_VAEContainer, _build_tiling_config,                  # noqa: PLC0415
                                  _load_config_from_checkpoint, _make_vae_postprocess)
    from models.ltx2.ltx_core.model.video_vae import (VideoDecoderConfigurator,         # noqa: PLC0415
                                                      VideoEncoderConfigurator, encode_video)
    from models.ltx2.ltx_pipelines.utils.media_io import load_image_conditioning        # noqa: PLC0415

    picture = _decode_start_picture(Path(request["picture_file"]).read_bytes())
    note(f"{family}: video VAE encoder for the {noun} ({picture.size[0]}x{picture.size[1]} picture, served {width}x{height})")
    video_config = dict(_load_config_from_checkpoint(_ck(vae_file), fallback_config_path=_ltx_fallback_config("ltx2_25_22B")))
    vae_config = video_config.setdefault("vae", {})
    vae_config["spatial_padding_mode"] = "reflect"
    vae_config["encoder_spatial_padding_mode"] = "reflect"
    vae_config["decoder_spatial_padding_mode"] = "reflect"
    with init_empty_weights():
        vae = _VAEContainer(VideoEncoderConfigurator.from_config(video_config), VideoDecoderConfigurator.from_config(video_config))
    # the engine's own call (ltx2.py `_load_component`): the state-dict hook is `postprocess_sd`, there is no `postprocess`
    mmgp_offload.load_model_data(vae, _ck(vae_file), postprocess_sd=_make_vae_postprocess("vae."), default_dtype=torch.bfloat16,
                                 writable_tensors=False, ignore_missing_keys=False, ignore_unused_weights=True)
    vae.eval().requires_grad_(False)
    encoder = vae.encoder
    vae.decoder = None                      # the clip's decode is the core's; only the encoder is wanted here
    offload = _profile_pipe({"video_encoder": encoder}, None) if on_card else None
    load_ms = round((time.perf_counter() - load_started) * 1000.0, 1)
    previous_device = torch.get_default_device()
    torch.set_default_device(device_name)   # the reference pipelines run under a CUDA default
    # the tiling the worker's own call builds (its LTX `generate` gets fps=spec["fps"] and no VAE_tile_size, and builds _build_tiling_config(VAE_tile_size, fps)):
    # no spatial tiles, and a temporal config that a single frame still takes through the streamed encoder, so the staged latents are the ones the worker's
    # route holds the picture at
    tiling = _build_tiling_config(None, spec["fps"])
    encode_ms: dict[str, float] = {}
    out: dict = {}
    try:
        start = _image_tensor(picture, width, height, frame=False)
        with torch.no_grad():
            for stage, (h, w) in (("stage_1", (height // 2, width // 2)), ("stage_2", (height, width))):
                began = time.perf_counter()
                tensor = load_image_conditioning(start, h, w, dtype=torch.bfloat16, device=torch.device(device_name), resample=resample)
                latent = encode_video(tensor, encoder, tiling)
                if on_card:
                    torch.cuda.synchronize()
                out[stage] = latent.detach().float().cpu().numpy().astype(np.float32, copy=False)
                encode_ms[stage] = round((time.perf_counter() - began) * 1000.0, 1)
                note(f"{noun} {stage}: {w}x{h} pixels -> latent {tuple(out[stage].shape)} in {encode_ms[stage]:g} ms")
    finally:
        torch.set_default_device(previous_device)
        try:
            if offload is not None:
                offload.release()
        except Exception:
            pass
        del encoder, vae, offload
        gc.collect()
        if on_card and torch.cuda.is_available():
            torch.cuda.empty_cache()
    return {**out, "family": family, "video_vae": vae_file, "picture_size": [picture.size[0], picture.size[1]],
            "served_size": [width, height], "encoder_load_ms": load_ms, "encode_ms": encode_ms, "dtype": "bfloat16"}


def _encode_first_frame_via_child(request: dict, work: Path, note=None, job_id: str | None = None) -> dict:
    """Run the first-frame encode in a short-lived child (see :func:`_encode_picture_via_child`)."""
    return _encode_picture_via_child(request, work, note, job_id, last=False)


def _encode_last_frame_via_child(request: dict, work: Path, note=None, job_id: str | None = None) -> dict:
    """Run the last-frame encode in a short-lived child (see :func:`_encode_picture_via_child`)."""
    return _encode_picture_via_child(request, work, note, job_id, last=True)


def _encode_picture_via_child(request: dict, work: Path, note=None, job_id: str | None = None, *, last: bool = False) -> dict:
    """Run a picture's encode in a short-lived child (the cold text encode's way: a CUDA context that ends with the process, the spill sampled at 1 Hz and judged
    by the job's guard, every way it can end badly a named sentence, no in-process fallback). Returns what the child staged, the arrays read back."""
    import sys as _sys                                 # noqa: PLC0415
    from . import encode_child as _child                # noqa: PLC0415

    noun = "last frame" if last else "first frame"
    work.mkdir(parents=True, exist_ok=True)
    request = {**request, "kind": "last_frame" if last else "first_frame", "memory_profile": config.memory_profile_override()}
    try:
        result = _child.run_child(
            request, python=_sys.executable, cwd=Path(__file__).resolve().parents[2],
            env=dict(os.environ), request_path=work / "request.json",
            result_path=work / "result.json", log_path=work / "child.log", what=_child.LAST_FRAME_WHAT if last else _child.FIRST_FRAME_WHAT)
    except _child.EncodeChildFailed as exc:
        if job_id and getattr(exc, "spill", None):
            _child.record_child_spill(job_id, exc.spill)
        raise HybridStagingRefused(str(exc)) from exc
    spill = result.get("spill") or {}
    if job_id:
        _child.record_child_spill(job_id, spill)
    if note is not None:
        if spill.get("samples"):
            note(f"{noun}: encode in a child, peak shared {spill.get('peak_shared_process_mb')} MB over {spill.get('samples')} samples")
        else:
            note(f"{noun}: the encode child reported NO spill samples - the guard cannot see this encode (Z-343 condition 5)")
    return result


def first_frame_prestage(job: dict, *, emit, encode=None, staging_root=None) -> dict:
    """The pre-stage of a job whose first frame the core holds at a staged picture: encode the start picture (or take the cached latents of the same picture at the
    same size), stage ``first_frame_latent.safetensors`` under the job's directory, and return what the spec needs (``first_frame_latent_path``) with the facts a
    receipt carries (``first_frame``) and the stage's own clock (``first_frame_breakdown``).

    The card is the encode child's alone while it runs and the core's after: nothing stays resident here. ``encode`` is injectable so a probe runs this with no
    torch and no checkpoint; it takes ``(request, work_dir, note)`` and returns the arrays as :func:`_encode_first_frame_only` does."""
    return _picture_prestage(job, emit=emit, encode=encode, staging_root=staging_root, last=False,
                             via_child=lambda *args, **kwargs: _encode_first_frame_via_child(*args, **kwargs))


def last_frame_prestage(job: dict, *, emit, encode=None, staging_root=None) -> dict:
    """The pre-stage of a job whose last frame the core guides the clip with: the same as :func:`first_frame_prestage` for the job's end picture
    (``image_end_b64`` / ``image_end_path``), staged as ``last_frame_latent.safetensors``. It returns what the spec needs (``last_frame_latent_path``, which the
    dispatch sends as the spec's ``end_frame_latent``), the facts a receipt carries (``last_frame``) and the stage's own clock (``last_frame_breakdown``).
    ``encode`` takes ``(request, work_dir, note)`` and returns the arrays as :func:`_encode_last_frame_only` does."""
    return _picture_prestage(job, emit=emit, encode=encode, staging_root=staging_root, last=True,
                             via_child=lambda *args, **kwargs: _encode_last_frame_via_child(*args, **kwargs))


def _picture_prestage(job: dict, *, emit, encode, staging_root, last: bool, via_child) -> dict:
    """The one pre-stage both pictures go through; the role (``last``) decides which picture of the job, which recipe the child encodes it with, and every name the
    stage's files, cache entry, clock phases and receipt keys carry."""
    from .ipc import staging

    name = "last_frame" if last else "first_frame"          # the receipt's, the clock's, the cache entry's and the staged file's name for this picture
    noun = "last frame" if last else "first frame"
    dashed = "last-frame" if last else "first-frame"
    family = resolve_family(job.get("model_id") or "")
    job_id = job.get("job_id") or "unnamed"
    if not family or not family.startswith("ltx25"):
        raise HybridStagingRefused(
            f"the {dashed} stage has no video encoder for {job.get('model_id')!r}: it stages the {noun} of the LTX 2.5 families' clips")
    if job.get("benchmark") or job.get("strict_backend"):
        raise HybridStagingRefused(
            f"a benchmark/strict run refuses the {dashed} stage: its picture encode would run in a worker process, not on the part being measured")
    width, height = _resolution_pair(job.get("resolution"))
    if not width or not height:
        raise HybridStagingRefused(f"the {dashed} stage needs the job's size (resolution as WxH), and this job has none")
    try:
        picture = (_end_picture_bytes if last else _start_picture_bytes)(job)
    except (OSError, ValueError) as exc:               # a stored path that is not there, a base64 that is not base64 (binascii.Error is a ValueError)
        raise HybridStagingRefused(f"the job's {noun} could not be read: {exc}") from exc
    if not picture:
        raise HybridStagingRefused(f"the job names a {noun} that could not be read")
    import hashlib
    picture_sha256 = hashlib.sha256(picture).hexdigest()
    root = staging_root if staging_root is not None else config.WORKSPACE_ROOT
    directory = staging.stage_dir(root, job_id)
    note = None if emit is None else (lambda message: emit({"event": "model_load", "job_id": job_id, "phase": message}))
    clock = _PrestageClock()
    vae_file = ((FAMILY_SPECS.get(family) or {}).get("files") or {}).get("video_vae") or ""
    cache_on = _text_cache_enabled()
    key = (_last_frame_cache_key if last else _first_frame_cache_key)(family, picture_sha256, width, height, vae_file)
    cache_dir = _text_cache_dir(root, family, key)
    cached = _text_cache_load(cache_dir, directory, (f"{name}_latent",)) if cache_on else None
    facts: dict = {"picture_sha256": picture_sha256, "picture_bytes": len(picture), "served_size": [width, height],
                   "stage_sizes": {"stage_1": [width // 2, height // 2], "stage_2": [width, height]}, "video_vae": vae_file,
                   "cache": {"hit": cached is not None, "key": key}}
    if cached is not None:
        entry = cached[f"{name}_latent"]
        facts.update(path=entry["path"], sha256=entry.get("sha256"), bytes=entry.get("bytes"), shapes=entry.get("shapes"))
        if note is not None:
            note(f"{noun}: staged latents cache HIT {key} (encoder skipped)")
    else:
        work = directory / f"{name}_child"
        with clock.span(f"{name}_encode"):
            directory.mkdir(parents=True, exist_ok=True)
            source = directory / f"{name}_source.bin"
            source.write_bytes(picture)
            request = {"family": family, "width": width, "height": height, "picture_file": str(source)}
            if encode is not None:
                staged = encode(request, work, note)
            else:
                staged = via_child(request, work, note, job_id=job_id)
        if staged.get("encoder_load_ms") is not None:
            clock.subshare(f"{name}_encoder_load", staged["encoder_load_ms"])
        with clock.span(f"{name}_write"):
            import numpy as np                                            # noqa: PLC0415
            stage_1 = np.asarray(staged["stage_1"], dtype="<f4")
            stage_2 = np.asarray(staged["stage_2"], dtype="<f4")
            write = staging.write_safetensors(directory / (LAST_FRAME_LATENT_FILE if last else FIRST_FRAME_LATENT_FILE), {"stage_1": stage_1, "stage_2": stage_2})
        shapes = {"stage_1": list(stage_1.shape), "stage_2": list(stage_2.shape)}
        facts.update(path=write["path"], sha256=write["sha256"], bytes=write["bytes"], shapes=shapes,
                     encode_ms=staged.get("encode_ms"), encoder_load_ms=staged.get("encoder_load_ms"), dtype=staged.get("dtype"))
        if cache_on:
            facts["cache"].update(_text_cache_receipt(_text_cache_commit(
                cache_dir, directory, {f"{name}_latent": {"shapes": shapes, "sha256": write["sha256"], "bytes": write["bytes"]}})))
        try:
            (directory / f"{name}_source.bin").unlink()      # the picture is the job's, and it already travels in the request; the stage keeps its latents
        except OSError:
            pass
    breakdown = clock.breakdown()
    if note is not None:
        phases = breakdown["phases_ms"]
        note(f"{noun}: " + (", ".join(f"{phase} {value:g} ms" for phase, value in phases.items()) or "no phase (cache)") + f" (total {breakdown['total_ms']:g} ms)")
    return {f"{name}_latent_path": facts["path"], name: facts, f"{name}_breakdown": breakdown}


def _with_first_frame_stage(staged: dict, first: dict) -> dict:
    """The job's staging after the first-frame stage: its facts under ``first_frame`` and its phases in the one pre-stage breakdown (the text stage's, when the route
    has one), so ``total_ms`` is every wall second between ``route_selected`` and the core's handoff, not the text stage's alone."""
    return _with_picture_stage(staged, first, "first_frame")


def _with_last_frame_stage(staged: dict, last: dict) -> dict:
    """The job's staging after the last-frame stage: its facts under ``last_frame`` and its phases in the same one pre-stage breakdown (the first-frame stage's
    and the text stage's, when the job has them), see :func:`_with_first_frame_stage`."""
    return _with_picture_stage(staged, last, "last_frame")


def _with_picture_stage(staged: dict, stage: dict, name: str) -> dict:
    own = stage[f"{name}_breakdown"]
    breakdown = dict(staged.get("prestage_breakdown") or {})
    if breakdown:
        breakdown = {**breakdown, "total_ms": round(float(breakdown.get("total_ms") or 0.0) + float(own.get("total_ms") or 0.0), 1),
                     "phases_ms": dict(sorted({**(breakdown.get("phases_ms") or {}), **(own.get("phases_ms") or {})}.items())),
                     "subshares_ms": dict(sorted({**(breakdown.get("subshares_ms") or {}), **(own.get("subshares_ms") or {})}.items()))}
    else:
        breakdown = own
    return {**staged, name: stage[name], "prestage_breakdown": breakdown}


# ---------------------------------------------------------------------------
# The pictures as pixels: the core encodes them itself (IPC 1.7, capability ltx.picture_encode)
# ---------------------------------------------------------------------------
# The staged-latent stages above need a process that holds the video VAE encoder (the encode child). The core has its own encoder now, so on a core that advertises
# ``ltx.picture_encode`` the gateway does only the image work that precedes it (``picture_pixels.py``: upright, RGB, resized as the engine resizes, normalised; Pillow
# and numpy, no torch, no card, no child) and stages the pixels, ``first_frame_pixels.safetensors`` for the start picture and ``end_frame_pixels.safetensors`` for the end one.
# The core encodes every picture of a job or none, so when this route is taken both pictures of a job go this way and no staged latent is made for either.
CORE_PICTURE_CAPABILITY = "ltx.picture_encode"      # = routing.PICTURE_ENCODE_CAPABILITY; the core advertises it when it can encode a picture itself


def core_pictures_wanted(job: dict, family: str, core_capabilities: dict | None = None) -> bool:
    """Whether this job's pictures go to the core as prepared pixels (IPC 1.7) in place of staged latents: an LTX 2.5 family's job that carries a picture, on a core that
    advertised ``ltx.picture_encode`` (a core that did not would refuse the pixels by name, so none are sent to it). Then ``ZETHUS_PICTURE_CORE`` decides, as the route table
    does for the same stage (:func:`routing.picture_encode_stage`, the one rule): ``0`` keeps the staged-latent route, ``1`` takes the stage whatever it claims, and when it
    says nothing the stage's own claim must reach the manifest's minimum. The ROUTE decided the rest (it took the picture natively), so this only says how the picture travels."""
    if not family.startswith("ltx25"):
        return False
    if not (job.get("image_b64") or job.get("image_path") or job.get("image_end_b64") or job.get("image_end_path")):
        return False
    from .ipc import routing
    capabilities = core_capabilities
    if capabilities is None:
        from .ipc import connected_core_capabilities
        capabilities = connected_core_capabilities()
    return routing.picture_encode_stage(capabilities)[0]


def first_frame_pixels_prestage(job: dict, *, emit, staging_root=None) -> dict:
    """The pre-stage of a job whose first frame goes to the core as pixels: prepare the start picture (:mod:`app.engine.picture_pixels`) and stage
    ``first_frame_pixels.safetensors`` under the job's directory. Returns what the spec needs (``first_frame_pixels_path``), the facts a receipt carries (``first_frame``, with
    ``source: "core_pixels"``) and the stage's own clock (``first_frame_breakdown``), the keys the staged-latent stage returns, so the dispatch merges both the same way."""
    return _picture_pixels_prestage(job, emit=emit, staging_root=staging_root, last=False)


def last_frame_pixels_prestage(job: dict, *, emit, staging_root=None) -> dict:
    """The same for the end picture (``image_end_b64`` / ``image_end_path``), staged as ``end_frame_pixels.safetensors``; it returns ``last_frame_pixels_path`` (which the dispatch
    sends as the spec's ``end_frame_pixels``), ``last_frame`` and ``last_frame_breakdown``."""
    return _picture_pixels_prestage(job, emit=emit, staging_root=staging_root, last=True)


def _picture_pixels_prestage(job: dict, *, emit, staging_root, last: bool) -> dict:
    """The one pre-stage both pictures go through (see :func:`first_frame_pixels_prestage`); the role decides which picture of the job, which half-size resize the engine applies
    to it, and every name the file, the clock and the receipt carry. A picture that cannot be read or prepared ends the job here with a sentence of its own, as the child's did."""
    from . import picture_pixels
    from .ipc import staging

    name = "last_frame" if last else "first_frame"
    noun = "last frame" if last else "first frame"
    family = resolve_family(job.get("model_id") or "")
    job_id = job.get("job_id") or "unnamed"
    if not family or not family.startswith("ltx25"):
        raise HybridStagingRefused(
            f"the picture stage has no video encoder for {job.get('model_id')!r}: it prepares the pictures of the LTX 2.5 families' clips")
    width, height = _resolution_pair(job.get("resolution"))
    if not width or not height:
        raise HybridStagingRefused("the picture stage needs the job's size (resolution as WxH), and this job has none")
    try:
        picture = (_end_picture_bytes if last else _start_picture_bytes)(job)
    except (OSError, ValueError) as exc:               # a stored path that is not there, a base64 that is not base64 (binascii.Error is a ValueError)
        raise HybridStagingRefused(f"the job's {noun} could not be read: {exc}") from exc
    if not picture:
        raise HybridStagingRefused(f"the job names a {noun} that could not be read")
    import hashlib
    picture_sha256 = hashlib.sha256(picture).hexdigest()
    root = staging_root if staging_root is not None else config.WORKSPACE_ROOT
    directory = staging.stage_dir(root, job_id)
    note = None if emit is None else (lambda message: emit({"event": "model_load", "job_id": job_id, "phase": message}))
    clock = _PrestageClock()
    with clock.span(f"{name}_pixels"):
        try:
            prepared = picture_pixels.prepare_picture_pixels(picture, width, height, last=last)
        except Exception as exc:                        # noqa: BLE001  (Pillow's own errors for a file that is not a picture, a size the stage does not take)
            raise HybridStagingRefused(f"the job's {noun} could not be prepared for the core's picture stage: {type(exc).__name__}: {exc}") from exc
    for part, value in prepared["prepare_ms"].items():
        clock.subshare(f"{name}_{part}", value)
    with clock.span(f"{name}_write"):
        write = picture_pixels.write_picture_pixels(
            directory / (picture_pixels.END_FRAME_PIXELS_FILE if last else picture_pixels.FIRST_FRAME_PIXELS_FILE), prepared)
    facts = {"source": "core_pixels", "recipe": picture_pixels.RECIPE_VERSION, "picture_sha256": picture_sha256, "picture_bytes": len(picture),
             "picture_size": prepared["picture_size"], "served_size": [width, height], "stage_sizes": picture_pixels.stage_sizes(width, height),
             "path": write["path"], "sha256": write["sha256"], "bytes": write["bytes"],
             "shapes": {stage: write["header"][stage]["shape"] for stage in picture_pixels.STAGES},
             "dtype": "float32", "prepare_ms": prepared["prepare_ms"]}
    breakdown = clock.breakdown()
    if note is not None:
        phases = breakdown["phases_ms"]
        note(f"{noun}: prepared as pixels for the core's encoder, " + ", ".join(f"{phase} {value:g} ms" for phase, value in phases.items())
             + f" (total {breakdown['total_ms']:g} ms)")
    return {f"{name}_pixels_path": write["path"], name: facts, f"{name}_breakdown": breakdown}


STAGING_JANITOR_MAX_AGE_S = 24 * 3600.0     # Z-241: a gateway job directory untouched for a day is an orphan


def _sweep_old_staging(job: dict) -> dict:
    """The janitor's pass before a job stages anything (Z-241): the gateway's own job
    directories that a failed worker never released and a day has aged. It names itself on
    the receipt only when it removed (or failed to remove) something, and it never raises:
    a janitor that cannot run is no reason to refuse a job."""
    from .ipc import staging
    try:
        swept = staging.sweep_stale(config.WORKSPACE_ROOT, prefix=config.JOB_ID_PREFIX,
                                    max_age_s=STAGING_JANITOR_MAX_AGE_S,
                                    keep=(job.get("job_id") or "unnamed",))
    except Exception as exc:                                       # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}"}
    if not swept["removed"] and not swept["failed"]:
        return {}
    return {"removed": len(swept["removed"]), "freed_bytes": swept["freed_bytes"],
            "failed": swept["failed"]}


def _release_job_staging(job: dict, result: dict | None = None) -> dict:
    """Remove the job's staging directory now that the job is over (Z-241) and name the
    release on the result: ``staging_cleaned`` (the key the H3 post-stage already writes)
    and ``staging_released`` with the files, bytes and bytes really freed. The text cache's
    hard link to the staged text survives the removal. ZETHUS_KEEP_H3_STAGING keeps the
    directory, and the result then says so. Never raises."""
    from .ipc import staging
    job_id = job.get("job_id") or "unnamed"
    if staging.keep_requested():
        directory = staging.stage_dir(config.WORKSPACE_ROOT, job_id)
        if isinstance(result, dict) and directory.is_dir():
            result.setdefault("staging_retained", {"reason": "ZETHUS_KEEP_H3_STAGING",
                                                   "dir": str(directory)})
        return {}
    try:
        facts = staging.remove_stage_dir(config.WORKSPACE_ROOT, job_id)
    except Exception as exc:                                       # noqa: BLE001
        facts = {"error": f"{type(exc).__name__}: {exc}"}
    if isinstance(result, dict) and facts:
        result.setdefault("staging_cleaned", bool(facts.get("removed")))
        result["staging_released"] = facts
    return facts


def stamp_preset_record(result, job: dict):
    """Z-248: put the job's recorded preset expansion on its result as ``preset``, on both routes.

    ``_dispatch_generate`` writes the record into ``job["_preset_record"]`` when it expands a
    Studio preset (msg-067: the name, the adapters added with their strengths, and which of the
    request's own values stood) and this stamps it on the result the receipt reads. ``None``
    means the request carried no preset word - Quality is the family's empty recipe, so a job
    that asked for nothing is recorded as having expanded nothing, not as a choice the caller
    did not make. A result that is not a dict is returned untouched (no result to paint)."""
    if isinstance(result, dict):
        result["preset"] = job.get("_preset_record")
    return result


# Z-272: what the core's validators accept, per core-served family. The two-stage (LTX) job
# validator requires width and height to be nonzero multiples of 64
# (native/core/src/ipc_engine.cpp L451-452); the H3 validator requires an even latent grid on
# the family's 16 px size_snap, i.e. multiples of 32 (L542-549). The gateway applies the
# family's rule to the job BEFORE the pre-stage encode runs: the pre-stage is 28-33 s of
# encoder work, and learning the size is refused after it is the waste Z-251's 18:18 leg paid
# (the core refused 832x480 for LTX's 64 rule after the whole encode). A family on a native
# route without an entry here is left to the core's own refusal.
CORE_SIZE_SNAP = {
    "ltx25_distilled": 64, "ltx25_uncensored": 64,
    "h3_fl2va": 32, "h3_eros": 32, "h3_fasth3_omni": 32, "h3_fl2va_w4a8": 32, "h3_fasth3_omni_w4a8": 32, "h3_ref2va_w4a8": 32, "ph3_image": 32,
}


def _native_wan22_prestage(job: dict, cancel_flag=None) -> dict:
    import html

    import ftfy
    import numpy as np
    import regex
    from tokenizers import Tokenizer

    from .ipc import staging

    started = time.perf_counter()
    job_id = job.get("job_id") or "unnamed"
    if not isinstance(job_id, str) or not staging._plain_name(job_id):
        raise ValueError("native Wan staging requires a single-directory job ID")
    if cancel_flag is not None and cancel_flag.is_set():
        raise GenerationCancelled("cancelled before native Wan input staging")
    width, height = (int(part) for part in job["resolution"].lower().split("x"))
    image = _load_image_bytes(job.get("image_b64"), job.get("image_path"))
    if image is None:
        raise ValueError("native Wan image-to-video requires a start picture")
    tokenizer_path = next((Path(root) / "umt5-xxl" / "tokenizer.json"
                           for root in checkpoint_search_roots()
                           if (Path(root) / "umt5-xxl" / "tokenizer.json").is_file()), None)
    if tokenizer_path is None:
        raise FileNotFoundError("native Wan tokenizer missing: umt5-xxl/tokenizer.json")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.enable_truncation(max_length=512)
    tokenizer.enable_padding(length=512, pad_id=0, pad_token="<pad>")
    texts = [regex.sub(r"\s+", " ", html.unescape(html.unescape(ftfy.fix_text(text))).strip()).strip()
             for text in (job.get("prompt") or "", job.get("negative_prompt") or "")]
    encoded = tokenizer.encode_batch(texts, add_special_tokens=True)
    pixels = np.asarray(image.resize((width, height)), dtype=np.float32) / np.float32(127.5) - np.float32(1.0)
    if cancel_flag is not None and cancel_flag.is_set():
        raise GenerationCancelled("cancelled during native Wan input staging")
    directory = staging.stage_dir(config.WORKSPACE_ROOT, job_id)
    positive = staging.write_safetensors(directory / "prompt_ids.safetensors",
        {"input_ids": encoded[0].ids, "attention_mask": encoded[0].attention_mask}, dtype="I64")
    negative = staging.write_safetensors(directory / "negative_ids.safetensors",
        {"input_ids": encoded[1].ids, "attention_mask": encoded[1].attention_mask}, dtype="I64")
    picture = staging.write_safetensors(directory / "image_start.safetensors",
        {"pixel_values": pixels.transpose(2, 0, 1)[None]}, dtype="F32")
    if cancel_flag is not None and cancel_flag.is_set():
        raise GenerationCancelled("cancelled after native Wan input staging")
    total_ms = round((time.perf_counter() - started) * 1000.0, 1)
    return {"text_hidden_states_path": positive["path"],
            "negative_text_hidden_states_path": negative["path"],
            "image_start_path": picture["path"],
            "staging": {"dir": str(directory), "files": [positive, negative, picture],
                        "positive_tokens": sum(encoded[0].attention_mask),
                        "negative_tokens": sum(encoded[1].attention_mask)},
            "prestage_breakdown": {"total_ms": total_ms, "phases_ms": {"native_inputs": total_ms}}}


def _resolution_pair(resolution) -> tuple[int, int]:
    """(width, height) of a ``WxH`` string, ``(0, 0)`` when it is not one. The door (Z-246)
    holds the API grammar; a direct dispatch caller is not required to pass through it."""
    text = str(resolution or "").strip().lower()
    left, sep, right = text.partition("x")
    left, right = left.strip(), right.strip()
    if not sep or not left.isdigit() or not right.isdigit():
        return 0, 0
    return int(left), int(right)


def core_geometry(resolution, multiple: int) -> dict:
    """The geometry record of a core-served job (Z-272): what was asked and what is served.

    ``served`` is the requested size rounded UP to the core's multiple, one rule per family
    (``CORE_SIZE_SNAP``); ``snapped`` says whether the two differ. A size already on the grid
    is served unchanged. An unreadable size is returned as written and left to the core to
    refuse - this is the dispatch's geometry rule, not a second validator."""
    record = {"requested": str(resolution or ""), "served": str(resolution or ""),
              "multiple": int(multiple), "snapped": False}
    width, height = _resolution_pair(resolution)
    if not width or not height:
        return record
    served_w = ((width + multiple - 1) // multiple) * multiple
    served_h = ((height + multiple - 1) // multiple) * multiple
    if (served_w, served_h) != (width, height):
        record.update(served=f"{served_w}x{served_h}", snapped=True)
    return record


def stamp_solver_record(result, job: dict):
    """Z-380: put the sampler the request named on its result as ``solver``, on both routes.

    ``None`` means the request named none and the family ran its own sampler, what every job ran before the key existed. A name is
    the word the gateway checked against ``FAMILY_SOLVERS`` and handed the legacy pipeline as ``sample_solver``: a native or hybrid
    job never carries one (``_dispatch_generate`` refuses it), so a name on a receipt is a sampler that ran on the worker route.
    A result that is not a dict is returned untouched."""
    if isinstance(result, dict):
        result["solver"] = (job.get("solver") if isinstance(job, dict) else None) or None
    return result


def stamp_geometry_record(result, job: dict):
    """Z-272: put the job's core-geometry record on its result as ``geometry``.

    ``None`` on a worker-route job: the legacy engine applies its own per-family ``size_snap``
    and there is no core geometry rule to report. A result that is not a dict is untouched."""
    if isinstance(result, dict):
        result["geometry"] = job.get("_geometry")
    return result


def normalise_clip_duration(result, family: str | None, job: dict | None = None):
    """Z-399: ``duration_s`` is the CLIP's length in seconds on every route.

    The legacy worker and the H3 post-stage take it from the exporter (frames over fps). The native core
    writes the job's WALL seconds under the same key (``ipc_engine.cpp`` writes ``wall_s`` there), so one
    key meant two things by route. A result that comes back from the core is rewritten here, once, at the
    seam it passes: the core's figure moves to ``native_wall_s`` and ``duration_s`` becomes frames over fps
    (``frames_out`` as written, else ``frames``; the family's own fps, 0.0 for a still, as the exporter
    writes it). Idempotent: a result that already carries ``native_wall_s`` is left alone, so a second
    pass cannot read the clip's length as wall seconds. The core is not changed."""
    if not isinstance(result, dict) or "native_wall_s" in result:
        return result
    wall = result.get("duration_s")
    frames = result.get("frames_out") or result.get("frames")
    fps = result.get("fps") or (job or {}).get("fps") or FAMILY_SPECS.get(family or "", {}).get("fps") or 0.0
    if wall is not None:
        result["native_wall_s"] = wall
    try:
        result["duration_s"] = round(int(frames) / float(fps), 3) if frames and float(fps) > 0 else (
            0.0 if frames else None)
    except (TypeError, ValueError):
        result["duration_s"] = None
    return result


def written_clip(out):
    """The file a core's ``output_file`` names, found: as written when it is there, else (a core started with a relative output
    directory) under the workspace, else by its name in the videos folder. A path that is nowhere comes back as written, so the
    caller's message names what the core said."""
    from pathlib import Path
    path = Path(str(out))
    if path.is_file():
        return path
    for guess in (config.WORKSPACE_ROOT / path, config.OUTPUTS_DIR / path.name):
        if guess.is_file():
            return guess
    return path


def convert_export(job: dict | None, result):
    """M1-051: the export format of a native job, made here from the clip the core wrote.

    The core writes H.264 (mp4) and is asked for nothing else (``ipc.export_format.core_format``). A request for a format the gateway
    makes itself (ProRes) is answered from that file once the job is done, so the format no longer decides the route and a model with no
    old-worker path (the 4-bit H3 families) can still export it. A result that already is in the wanted container is left alone: the H3
    post-stage encodes the job's own format as it muxes. A conversion that fails ends the job by name and leaves the finished mp4 where it
    is (its path is in the message): a clip is never handed back as another format than the one asked for."""
    from pathlib import Path
    from . import exporter
    from .ipc import export_format
    if not isinstance(result, dict) or not result:
        return result
    wanted = export_format.wanted(job)
    out = result.get("output_file")
    if wanted not in export_format.GATEWAY_FORMATS or not out:
        return result
    if Path(out).suffix.lower() == (".mov" if wanted == "prores" else ".mp4"):
        return result
    if not export_format.gateway_can_make(wanted):
        raise RuntimeError(f"the clip is finished as {Path(out).name}, but this machine cannot make {wanted}: no ffmpeg was found")
    started = time.perf_counter()
    try:
        info = exporter.transcode_clip(written_clip(out), wanted)
    except BaseException as exc:
        raise RuntimeError(f"the clip is finished as {out}, but making {wanted} from it failed: {exc}") from exc
    done = Path(info["file"])
    result.update({"output_file": info["file"], "file_size_bytes": info["bytes"], "codec": wanted,
                   "video_url": f"/outputs/{done.parent.name}/{done.name}" if done.parent.name else f"/outputs/{done.name}",
                   # the receipt says where the format came from: the engine wrote H.264 and this gateway made the other one from it
                   "export_conversion": {"from": "h264", "to": wanted, "by": "gateway", "encode_s": info["encode_s"],
                                         "wall_s": round(time.perf_counter() - started, 3)}})
    return result


def hybrid_component_routes(result, components, *, kept=()) -> dict:
    """The receipt's ``component_routes`` after a hybrid job: the core's own words, with every
    hybrid component on the worker's ``python_compatibility`` route, except a component the
    post-stage ran elsewhere and said so with one of the route words in ``kept`` (the opt-in
    native video VAE, ``h3_hybrid.NATIVE_VAE_ROUTE``): that word is the receipt's."""
    routes = dict((result or {}).get("component_routes") or {})
    for component in components:
        if routes.get(component) not in kept:
            routes[component] = "python_compatibility"
    return routes


def engine_attention_state() -> str | None:
    """What the legacy engine itself holds as its attention backend (``offload.shared_state["_attention"]``), or None.

    Read from the module the worker already prepared; nothing is imported or prepared here, so the gateway stays torch-free and a
    process that never ran the engine answers None."""
    offload = _modules.get("offload")
    state = getattr(offload, "shared_state", None)
    value = state.get("_attention") if isinstance(state, dict) else None
    return str(value) if value else None


def attention_that_ran(family: str | None, result: dict | None = None, staged: dict | None = None, *,
                       legacy: bool = False) -> tuple[str | None, str]:
    """The attention a finished job reports, and where the word came from (Z-426, Z-436 option A).

    The receipt says what ran, never what the Studio picked. In order:
      core      the core's own report (``result["attention"]["ran"]``), the answer on a promoted H3 job where the wire mode is "auto";
      wire      the mode the pre-stage put on the wire (a hybrid H3 job without a core report);
      engine    (``legacy=True``, a job the supervised Python worker ran) the legacy engine's own state after the job,
                ``offload.shared_state["_attention"]``: the loader sets veda, vsa or flash and nothing else in the legacy engine reads the
                Studio's pick, so a pick of sdpa or sage is not what ran there;
      manifest  the family's manifest ``attention_modes`` when the core reported none: the Studio's resolution if the family declares
                it, else the family's first declared mode (the native LTX manifest declares sdpa only, so a Veda pick there ran sdpa);
      studio    a family with no report, no engine state and no manifest list: the Studio's resolution, and the source says so.
    """
    core = (result or {}).get("attention") if isinstance(result, dict) else None
    ran = core.get("ran") if isinstance(core, dict) else None
    if ran:
        return str(ran), "core"
    wire = (staged or {}).get("attention_mode")
    if wire:
        return str(wire), "wire"
    if legacy:
        state = engine_attention_state()
        if state:
            return state, "engine"
    manifest = family_manifest(family) if family else None
    declared = [str(m) for m in ((manifest or {}).get("attention_modes") or [])]
    if declared:
        pick = config.attention_for(family)
        return (pick if pick in declared else declared[0]), "manifest"
    return (config.attention_for(family) if family else None), "studio"


def job_started_attention(family: str | None, frames: int | None = None) -> dict:
    """What the ``job_started`` event says about attention (Z-426): the Studio's resolution for the family, marked as exactly that.

    It is the pre-job answer to "what will the Studio's choice mean for this family", not a report of what ran; the report is the finished
    result's ``attention_resolved`` with its ``attention_source``. The field is kept (the receipts' timeline and the page read it) and
    the source is named beside it, so the two are never mistaken for each other."""
    if not family:
        return {}
    return {"attention_resolved": config.attention_for(family, frames=frames), "attention_source": "studio"}


def stamp_attention_record(result: dict | None, family: str | None, staged: dict | None = None, *, legacy: bool = False) -> dict | None:
    """Put the attention that ran on a finished result, with its source, unless the result already carries one (Z-426).

    The one seam both routes pass: the native dispatch calls it with the pre-stage's record, the worker calls it with ``legacy=True`` for a
    job the supervised Python worker ran. ``attention_source`` is core, wire, engine, manifest or studio (see :func:`attention_that_ran`)."""
    if isinstance(result, dict) and result.get("attention_resolved") in (None, ""):
        attention, source = attention_that_ran(family, result, staged, legacy=legacy)
        result["attention_resolved"], result["attention_source"] = attention, source
    return result


def _bank_desktop_mb(family: str):
    """The desktop's live share of the card (MiB) for a job of `family`'s bank plan (Z-478), or None where the rule does not apply: no demand curve for the family, an
    explicit budget pinned by the owner, or a host with no WDDM counter (not Windows). On Windows a counter that cannot be read, or answers 0, FAILS CLOSED (Argon msg-279):
    the plan is made as if the desktop held config.NATIVE_BANK_DESKTOP_FAILCLOSED_MB, never as if it held nothing. The one place the plan's live input is read, so a probe
    can replace it."""
    if config.NATIVE_RESIDENT_BUDGET_PINNED or family not in config.NATIVE_BANK_FAMILIES or os.name != "nt":
        return None
    from . import rocm_pacing
    read = rocm_pacing.desktop_dedicated_mb()
    if read is None:
        rocm_pacing._note("desktop_failclosed", f"no desktop reading; the bank is planned as if the desktop held {config.NATIVE_BANK_DESKTOP_FAILCLOSED_MB:.0f} MB (fail closed)")
        return config.NATIVE_BANK_DESKTOP_FAILCLOSED_MB
    return read


BANK_SETTLE_MAX_READS = 4          # Z-546: a cold job's desktop is read at most this many times in a row (each read is one PowerShell round trip, about 1.5 s)
BANK_SETTLE_FALL_MB = 150.0        # ...and a step of more than this is a fall (or a rise); within it, the figure is flat


def _bank_desktop_reading(family: str, *, cold_since: float | None = None, cancel_flag=None):
    """(the desktop's MiB for the bank plan, the series it was read in or None) for a job of `family` (Z-546).

    A job whose pre-stage ran a cold text-encode child passes `cold_since`, the `time.monotonic()` at the end of the pre-stage: the child's
    megabytes can still be on the adapter counter then (W7 job 1 read 6,042.2 MB against 2,758.2 at the job's start and cut the bank from 39 to 31
    blocks on the same family). So it reads up to BANK_SETTLE_MAX_READS times in a row, and what it does after each read is:
      * the reading ROSE by more than BANK_SETTLE_FALL_MB since the one before: stop and take it (a desktop that really grew is accepted at once);
      * the series has FALLEN (first reading less this one by more than BANK_SETTLE_FALL_MB) and this reading is within BANK_SETTLE_FALL_MB of the one
        before: stop, it has settled;
      * otherwise read again: still falling, or flat and not yet fallen (a leftover the counter holds for a few seconds and then drops reads flat first,
        so two equal readings prove nothing; a settled desktop costs the full count, about 4.5 s, on a cold job only).
    The last reading is the plan's; the series, `[seconds since `cold_since`, MiB]` for every read, rides on the plan (`bank_plan.desktop_series`) so
    the receipt shows what settled. A warm job (no `cold_since`) reads once, exactly as before, and has no series. A counter that cannot be read
    answers the fail-closed figure of `_bank_desktop_mb`, which ends the settle at once: that is no reading to wait on.
    A job whose `cancel_flag` (Z-556) is already set reads once and does not settle (no series); one cancelled during the settle takes no further read, so
    the 4.5 s the settle can take is never an uninterruptible wait before the core connects (the single read the settle replaces took 1.5 s)."""
    first = _bank_desktop_mb(family)
    if cold_since is None or first is None or (cancel_flag is not None and cancel_flag.is_set()):
        return first, None
    series = [[round(time.monotonic() - cold_since, 1), first]]
    last = first
    while len(series) < BANK_SETTLE_MAX_READS and last != config.NATIVE_BANK_DESKTOP_FAILCLOSED_MB:
        if cancel_flag is not None and cancel_flag.is_set():
            break                                       # cancelled between reads: no further round trip
        reading = _bank_desktop_mb(family)
        if reading is None:
            break
        series.append([round(time.monotonic() - cold_since, 1), reading])
        step, fallen, last = reading - last, first - reading > BANK_SETTLE_FALL_MB, reading
        if step > BANK_SETTLE_FALL_MB:
            break                                       # rose: a desktop that grew
        if fallen and abs(step) <= BANK_SETTLE_FALL_MB:
            break                                       # fell, and has stopped falling
    return last, series

def _bank_plan_on_live_card(plan: dict, family: str, job: dict, hardware: dict | None) -> dict:
    """The bank's plan, made again against the card's own free memory when the card was read before this job and has LESS for the engine than the rule's cap
    assumed (owner msg-55 and msg-57, M1-043; the same reading the route and the guard use, ``with_live_card``). The rule's cap stays the ceiling: a card with
    more free than the rule assumed plans exactly as before (the judged sessions' memory bar is that cap), and only a busy desktop shrinks the bank, so a job
    started beside a heavy desktop holds fewer resident blocks and streams the rest instead of running into the guard's line. Nothing changes for a plan that
    is not a geometry plan (a pinned or flat figure, a family with no demand curve), for a host that took no reading (Windows, an unreadable card) or for a
    card with room."""
    if plan.get("rule") != "geometry" or not isinstance(hardware, dict) or not hardware.get("vram_live"):
        return plan
    try:
        budget = float(hardware.get("vram_budget_mb"))
        rule = float(plan.get("card_cap_mb"))
    except (TypeError, ValueError):
        return plan
    if not 0.0 <= budget < rule:
        return plan
    again = config.native_resident_budget_plan(family, frames=job.get("frames"), resolution=job.get("resolution"), adapters=bool(job.get("loras")), cap_mb=budget, desktop_mb=_bank_desktop_mb(family))
    again["why"] = f"{again.get('why', '')}; the card had {budget:,.0f} MB for the engine when the job started, under the rule's {rule:,.0f} MB".lstrip("; ")
    return again


def dispatch_generate(job: dict, *, emit, cancel_flag=None, hardware: dict | None = None,
                      core_capabilities: dict[str, str] | None = None) -> dict | None:
    """Dispatch one generate request to its executor, and clean up after it (Z-241).

    :func:`_dispatch_generate` is the routing seam and its docstring the contract for the
    return value. This wrapper adds what no route may skip: before the job stages anything
    the janitor removes the gateway's job directories a day has aged, and when the job ends
    - finished, failed, refused or cancelled - its own ``Temp/ipc_staging/<job>/`` is removed
    (the LTX route never did; only the H3 post-stage did). A failed H3 decode keeps its
    directory, as :func:`app.engine.h3_hybrid.h3_poststage` always has: the core's output
    latents are in it. The result names both the release and the janitor."""
    janitor = _sweep_old_staging(job)
    try:
        result = _dispatch_generate(job, emit=emit, cancel_flag=cancel_flag, hardware=hardware,
                                    core_capabilities=core_capabilities)
    except BaseException as exc:
        # a failed, refused or cancelled job leaves nothing behind either - except a failed
        # H3 decode, whose directory holds the core's output latents (marked where it fails)
        if not getattr(exc, "keep_job_staging", False):
            _release_job_staging(job)
        raise
    _release_job_staging(job, result)
    if janitor and isinstance(result, dict):
        result["staging_janitor"] = janitor
    return result


def _dispatch_generate(job: dict, *, emit, cancel_flag=None, hardware: dict | None = None,
                       core_capabilities: dict[str, str] | None = None) -> dict | None:
    """Dispatch one generate request to its executor (the engine's single routing seam).

    Returns the result dict when the job ran on the native ``zethus-core`` backend (every core event
    having been relayed through ``emit`` exactly as the Python worker would have emitted it), or
    ``None`` when the request belongs to the supervised Python worker — the caller then runs its
    legacy path. The decision is :func:`route_for`'s, from the qualification manifest and the
    core's handshake capabilities.

    A route that says native with no core able to take the job raises ``NativeCoreUnavailable`` —
    it never degrades into a legacy run (plan section 1.1: no silent fallback).
    """
    family = resolve_family(job.get("model_id") or "")
    normalize_native_only_cfg(job)   # CFG-free image families: the core takes 1.0, never the slider's 6
    # Z-187/D4: a Studio fast/quality preset expands server-side into the concrete recipe
    # BEFORE the route decision, so both routes see concrete values and the receipt carries
    # one recorded expansion. The request's own opinions win: a steps/cfg the caller chose
    # is never overruled, and quality (or no choice) expands to nothing.
    # Z-248: the expansion is kept on the job as `_preset_record` and stamped on the result
    # as `preset` on both routes (native here, the worker at the seam where the two meet),
    # so a receipt reads back the name, the adapters the recipe added with their strengths
    # and which of the request's own values stood - without the gateway log.
    preset_loras: list = []
    preset_record: dict | None = None
    if job.get("preset"):
        from . import studio_presets
        expansion = studio_presets.expand_preset(family, job.get("preset"), job)
        preset_loras = resolve_loras(expansion["loras"])
        if expansion["steps"] is not None and job.get("steps") in (None, 0):
            job["steps"] = expansion["steps"]
        if expansion["cfg"] is not None and job.get("cfg") in (None, 0):
            job["cfg"] = expansion["cfg"]
        preset_record = studio_presets.expansion_record(job.get("preset"), expansion, preset_loras)
        job["_preset_record"] = preset_record     # the worker route stamps it on its own result
    # Z-114 + Z-187: the legacy path loads the pipeline AFTER this returns, so the validated
    # LoRA set is recorded here for PipelineCache.ensure to attach at load time - the
    # recipe's adapters first (they define the wan22 loras_slists order), the user's after.
    # Z-248: these are the set the worker's profile attaches. No native family publishes a
    # fast recipe carrying adapters today, and `native_client._generate_spec` carries the
    # request's own `loras` only - if one ever does, the spec must carry this merged set or
    # the record would name adapters the core never received.
    merged_loras = preset_loras + list(job.get("loras") or []) + _ltx_outpaint_adapter(job, family)     # Z-670: the outpaint IC-LoRA when the expansion applies
    # Z-248 probe: the set the profile is handed is validated and normalised ({name, strength,
    # path}), and THAT is what the wan22 branch builds its loras_slists schedules from. The
    # Studio's request spelling is {id, weight}, so keeping the raw merge here made
    # `loras_multipliers_string` raise KeyError('strength') on the user's own adapter - the
    # shape of Z-247's control job (fast + one stated adapter). The record and the schedules
    # now read the same validated set.
    if merged_loras:
        job["_attached_loras"] = set_pending_loras(merged_loras)
    else:
        job["_attached_loras"] = []
        if pending_loras():
            set_pending_loras([])
    # An image family produces a still: the Studio sends no export format and GenerateRequest defaults to h264, a video
    # codec the still route refuses (validate_ph3_image_job: PNG stills only). Default the format to the still the family
    # produces - rgba when the alpha channel was asked for, else png - before the route decision, so both the route's input
    # check and the core spec carry a format the image route runs. A video family keeps its h264 (or the caller's choice).
    if FAMILY_SPECS.get(family, {}).get("kind") == "image":
        job["format"] = "rgba" if job.get("rgba") else "png"
        # A denoise below 1 means something only with a start image (img2img). Without one, the run is
        # text-to-image and always crosses the full ladder - a stale slider value from an earlier img2img
        # session would otherwise refuse the request (the route reads 0.5 as an input the t2i route does
        # not define) instead of just running from noise.
        if not (job.get("image_b64") or job.get("image_path") or job.get("image_start")):
            job["denoising_strength"] = 1.0
    # Z-102 priority 2: when the manifest qualifies this family on this machine, ask a
    # connected core for its capabilities (TTL-cached) so the grant can happen without
    # the caller passing them. FORCE_ROUTE still wins inside route_for (priority 1);
    # no manifest route at all means no negotiation is attempted (priority 3).
    # A native-only family has NO legacy Python pipeline (_load_h3 refuses by name). If its route lands on the
    # worker, the decision was made from a stale 'no core' reading (a negative probe is cached for 5 s, and a
    # gateway started before the core can carry one across a whole session). Re-probe the core beyond the cache
    # before accepting that legacy decision - the family cannot run that way at all.
    # Native-only families (owner direction: these run on the GPU, in zethus-core, and nowhere else). The
    # decision is native, unconditionally - no capability probe gates it, and no legacy worker exists for
    # them to fall back to (the loader refuses by name). The manifest's standing qualification rides as the
    # capability claim; the core still refuses by name at submit if it does not carry the family, and a
    # down core fails loudly at the dispatch connection instead of as a worker crash.
    native_only = (
        family in NATIVE_ONLY_IMAGE_FAMILIES
        or (family is not None and family in NATIVE_DIT2D_FAMILIES)
    )
    if native_only:
        from .ipc import production_route_for
        production_entry = production_route_for(family, hardware)
        core_capabilities = {f"model.{family}": (production_entry or {}).get("qualification") or "e2e_verified"}
    elif core_capabilities is None:
        from .ipc import force_route, production_route_for, connected_core_capabilities
        should_probe = force_route() is None and production_route_for(family, hardware) is not None
        if should_probe:
            core_capabilities = connected_core_capabilities()
    decision = route_for(job.get("model_id") or "", family, hardware=hardware,
                         core_capabilities=core_capabilities, shape=_job_shape(job, family),
                         inputs=_job_inputs(job))
    emit({"event": "route_selected", "job_id": job.get("job_id"), "route": decision.as_dict(),
          # owner msg-55: what the card had free when this route was decided (absent where the rule decided: Windows, a pinned cap, no reading)
          **({"vram_budget": dict(hardware["vram_live"])} if isinstance(hardware, dict) and isinstance(hardware.get("vram_live"), dict) else {})})
    if decision.mode == "legacy":
        if family is not None and family in FAMILY_SPECS and family not in _LOADERS:
            why = (decision.reason or "").replace("; the supervised Python worker runs it", "")
            raise ValueError(
                f"{family} is a native-only family (no Python worker loader exists) and cannot run this request"
                + (f": {why}" if why else "")
            )
        if decision.reason:
            # A qualified-native family that lands on the worker is the one failure mode that hides (the event
            # only reaches the WS hub, and a native-only family then dies inside a loader). One stdout line.
            print(f"[zethus.engine] {job.get('job_id')}: routed to the Python worker - {decision.reason}", flush=True)
        return None
    # M1-048: a route that takes the camera move folds its words into the prompt here, before any text stage reads it, and the core is not told of it
    if decision.camera_motion:
        job = fold_camera_move(job)
    if job.get("solver"):
        # Z-380: a sampler choice is the legacy pipelines' (sample_solver); the core runs the family's own sampler and would drop it without
        # a trace. Refused here, before anything is staged, never run as if applied: the Studio offers the control on a legacy route only.
        raise ValueError(f"solver {job['solver']!r} is a legacy-route choice: this job's route is {decision.mode}, which runs the family's own "
                         "sampler; leave solver out")
    # Z-272: the core's geometry law, applied before anything expensive runs. The pre-stage is
    # 28-33 s of text-encoder work on these routes; a size the core will refuse must be known
    # before it, not after (Z-251's 18:18 leg paid the encode, then ipc_engine.cpp refused
    # 832x480 for the LTX 64 rule). The job carries the served size from here on - the
    # pre-stage, the native spec and the post-stage all read it - and `geometry` says what was
    # asked, what was served and by which multiple.
    snap = CORE_SIZE_SNAP.get(family)
    if snap:
        geometry = core_geometry(job.get("resolution"), snap)
        if geometry["snapped"]:
            job["resolution"] = geometry["served"]
        job["_geometry"] = geometry
    if family == "wan22":
        width, height = _resolution_pair(job.get("resolution"))
        if width and height:
            served_width, served_height = served_size(family, width, height)
            served = f"{served_width}x{served_height}"
            job["_geometry"] = {"requested": job["resolution"], "served": served,
                                "multiple": 16, "snapped": (served_width, served_height) != (width, height)}
            job["resolution"] = served
    # Prompt+ on core routes (owner report 2026-12-13: the toggle changed nothing on native jobs -
    # _prompt_plus_stage only ever ran inside the legacy generate()). The core's own enhancer rewrites
    # the prompt here, with the attached picture when there is one, BEFORE any prestage tokenizes it.
    # Never fatal (the legacy stage's semantics): a failed rewrite keeps the original prompt and the
    # outcome says so; cancelling propagates.
    prompt_enhancer_outcome = None
    if job.get("prompt_enhancer") and decision.mode in ("native", "hybrid"):
        _stripped = (job.get("prompt") or "").strip()
        if _stripped.startswith(("integrated_multimodal_description:", "overall_soundscape:", "<Picture 1>")):
            prompt_enhancer_outcome = {"applied": True, "prompt": job.get("prompt") or "", "seconds": 0.0,
                                       "notes": ["Using accepted Prompt+ rewrite"]}
        else:
            from .ipc import native_client as _nc
            _kind = FAMILY_SPECS.get(family, {}).get("kind", "image")
            _has_image = bool(job.get("image_b64") or job.get("image_path"))
            _eje = {
                "job_id": job.get("job_id") or "",
                "prompt": job.get("prompt") or "",
                "mode": "text_image" if _has_image else "text",
                "image": job.get("image_b64") or job.get("image_path"),
                "seed": job.get("seed") or 42,
                "family": family,
                "generation_kind": _kind,
            }
            try:
                _ec = _nc.ZethusCoreClient.connect()
                try:
                    _res = _ec.run_enhance_prompt(_eje, emit=emit, cancel_flag=cancel_flag)
                finally:
                    _ec.close()
                _text = str(_res.get("text") or "")
                if _text.strip():
                    job["prompt"] = _text
                    prompt_enhancer_outcome = {"applied": True, "prompt": _text,
                                               "seconds": _res.get("seconds"), "notes": []}
                else:
                    prompt_enhancer_outcome = {"applied": False,
                                               "notes": ["Prompt+ returned no rewrite; the original prompt was used"]}
            except _nc.JobCancelled:
                raise
            except Exception as _exc:  # noqa: BLE001 - never fatal, mirror the legacy stage
                prompt_enhancer_outcome = {"applied": False,
                                           "notes": [f"Prompt+ could not run ({_exc}); the original prompt was used"]}
    staged = {}
    if decision.mode == "native" and family == "wan22":
        staged = _native_wan22_prestage(job, cancel_flag)
        job = {**job, **staged}
    if decision.mode == "native" and family in NATIVE_DIT2D_FAMILIES:
        staged = native_dit2d_prestage(job, emit=emit)
        job = {**job, **staged}
    if decision.mode == "native" and family in NATIVE_LTX_FAMILIES:
        if (
            family in ("ltx25_distilled", "ltx25_uncensored")
            and not job.get("text_token_ids")
            and not job.get("text_hidden_states_path")
        ):
            # Native LTX 2.5 routes run the GPU Ltx25Gemma text encoder via token ids
            # (gemma_text.cpp's CPU GemmaEncoder lacks Gemma 4 hybrid global-layer k=v support).
            staged = core_text_prestage(job, emit=emit)
            job = {**job, **staged}
        elif not job.get("text_hidden_states_path") and not job.get("text_token_ids"):
            # LTX 2.3 / Sulphur use Gemma 3 in-core GemmaEncoder via the "native" sentinel.
            job = {**job, "text_hidden_states_path": "native"}
    h3_seam = decision.mode == "hybrid" or (decision.mode == "native" and family in H3_CORE_TEXT_FAMILIES)
    if h3_seam:
        # the text encoder stays here; everything downstream runs on the core. The staged
        # states and the VRAM flush happen BEFORE the handoff (Z-110).
        # the route decision is the single source of truth for the component split
        # (Cursor 17:50 item A): the pre-stage records what the manifest entry names,
        # and the post-stage below fires for the components the route keeps here
        # the flush policy is the Z-185 commit-1 rule: a same-family consecutive hybrid
        # job with host room and no post-stage pending demotes (host weights stay, the
        # next encode skips the reload); anything else releases
        # Z-845: a PROMOTED native H3 entry rides the same seam - the core's h3 pipeline is
        # input-staged by design (kind h3_staged: token ids and the noise tape envelope), and
        # the capability negotiation takes the models; only the Python stages are gone
        if decision.mode == "native":
            staged = hybrid_prestage(job, emit=emit,
                                     hybrid_components=(),
                                     flush_policy="full",
                                     core_text=core_h3_text_wanted(family, job, core_capabilities),
                                     core_decode=core_h3_decode_wanted(family, job, core_capabilities),
                                     core_pictures=core_h3_pictures_wanted(family, job, core_capabilities))
        elif core_text_wanted(family, tuple(decision.hybrid_components) or (), core_capabilities):
            # IPC 1.4 (ZETHUS_GEMMA_CORE=1, a core that advertises text.gemma4): the prompt goes to the core as token ids and the
            # core runs the Gemma 4 text encoder itself: no worker encoder, no staged states, nothing kept here
            staged = core_text_prestage(job, emit=emit)
        else:
            policy = _hybrid_flush_policy(family, tuple(decision.hybrid_components) or (),
                                          _hybrid_last_family["family"], _free_host_ram_gb())
            # IPC 1.4 for the H3 families (ZETHUS_QWEN_CORE=1, a core that advertises text.qwen3vl, a prompt with no picture): the prompt goes to the core as
            # token ids and the core runs the Qwen3-VL encoder itself; the noise tape is still drawn here and the VAEs are still this side's post-stage
            staged = hybrid_prestage(job, emit=emit,
                                     hybrid_components=tuple(decision.hybrid_components) or None,
                                     flush_policy=policy,
                                     core_text=core_h3_text_wanted(family, job, core_capabilities),
                                     core_decode=core_h3_decode_wanted(family, job, core_capabilities),
                                     core_pictures=core_h3_pictures_wanted(family, job, core_capabilities))
        job = {**job, **staged}
    # Z-546: a job whose pre-stage ran a cold encode child has its desktop read after the counter has let the child go; any other job reads once
    cold_child_ended = _CHILD_EXITED_AT.pop(job.get("job_id") or "", None) if decision.mode == "hybrid" else None
    cold_since = time.monotonic() if cold_child_ended is not None else None

    # The first frame: when the core advertises the stage and the route kept the picture native, the worker's video VAE encoder stages the picture's latents
    # (a child that loads the encoder and nothing else) and the core is sent them beside the picture. After the text stage, so the card is free when the
    # child loads; before the core, so a picture that cannot be encoded ends the job here and not at the core.
    if core_pictures_wanted(job, family, core_capabilities):
        # IPC 1.7 (a core that advertises ltx.picture_encode, taken by its claim or by ZETHUS_PICTURE_CORE=1): the pictures go to the core as prepared pixels and the core's own
        # video VAE encoder makes their latents, so no child is started and no latents are staged. The core encodes every picture of a job or none: both pictures take this way.
        if job.get("image_b64") or job.get("image_path"):
            first = first_frame_pixels_prestage(job, emit=emit)
            job = {**job, "first_frame_pixels_path": first["first_frame_pixels_path"]}
            staged = _with_first_frame_stage(staged, first)
        if job.get("image_end_b64") or job.get("image_end_path"):
            last = last_frame_pixels_prestage(job, emit=emit)
            job = {**job, "end_frame_pixels_path": last["last_frame_pixels_path"]}
            staged = _with_last_frame_stage(staged, last)
    else:
        if first_frame_wanted(job, family, core_capabilities):
            first = first_frame_prestage(job, emit=emit)
            job = {**job, "first_frame_latent_path": first["first_frame_latent_path"]}
            staged = _with_first_frame_stage(staged, first)
        # The last frame, the same way (its own child, its own latents file, its own cache entry): the core guides the clip with it. The spec field is the one the H3
        # route's end-frame latent travels in (`end_frame_latent`); an H3 family never gets here (last_frame_wanted is for the LTX 2.5 families).
        if last_frame_wanted(job, family, core_capabilities):
            last = last_frame_prestage(job, emit=emit)
            job = {**job, "end_frame_latent_path": last["last_frame_latent_path"]}
            staged = _with_last_frame_stage(staged, last)
    # Z-330: the resident block bank's budget follows the job's geometry (config owns the rule and the flat figure it falls back to)
    # Z-478: against the desktop's live share of the card at this job's start, for the families that have a demand curve (a reading is one PowerShell round trip)
    plan_started_at = time.monotonic()                       # Z-547: a stash older than this belongs to an earlier job
    # Z-547 (c): the first-job flag is counted HERE, where the plan is made, not when the core's result arrives. A
    # first job whose core raises (a guard, a cancel) never reaches the result, so counting at the result reported
    # True again on a warm worker. Counting here, before the core runs, is what "first job of this process" means.
    job_is_first = _first_job_since_worker_start()
    desktop_mb, desktop_series = _bank_desktop_reading(family, cold_since=cold_since, cancel_flag=cancel_flag)
    bank_plan = config.native_resident_budget_plan(family, frames=job.get("frames"), resolution=job.get("resolution"),
                                                   adapters=bool(job.get("loras")), desktop_mb=desktop_mb)
    if desktop_series:
        bank_plan["desktop_series"] = desktop_series      # Z-546: [seconds since the pre-stage ended, MiB] per read, a cold job only
    # Z-547: what the last read saw, COPIED out of the stash (a new dict per read, so no two plans can share one),
    # and nothing at all when the stash predates this plan. The holders are raw process rows, not a share of the
    # figure: `desktop_mb + desktop_own_mb == desktop_adapter_mb` is the only arithmetic they support.
    _reading = None
    try:
        from . import rocm_pacing as _rp
        _reading = _rp.last_desktop_reading(since=plan_started_at)
    except Exception:                                        # noqa: BLE001 - a provenance field must never stop a job
        _reading = None
    bank_plan["desktop_adapter_mb"] = _reading.get("adapter_mb") if _reading else None
    bank_plan["desktop_own_mb"] = _reading.get("own_mb") if _reading else None
    # Z-547 (b): the pids the figure subtracted, so the W8 poller can recompute adapter minus those rows offline.
    bank_plan["desktop_own_pids"] = list(_reading.get("own_pids") or []) if _reading else []
    # Z-547 (g): the reading's own wall clock and how long its query took, copied from the reading the figure came
    # from. A failed read leaves both None, never 0: no query ran, so there is no stamp and no duration to report.
    bank_plan["desktop_read_at"] = _reading.get("read_at") if _reading else None
    bank_plan["desktop_read_s"] = _reading.get("read_s") if _reading else None
    # Z-612: seconds between the counter snapshot the reading was taken at (its query's return) and the moment
    # this plan is made (monotonic, two decimals). About 0.0 when the read was made for this job; positive when
    # served from the sampler's stash (the pre-job gate's sample, up to ZETHUS_DESKTOP_SAMPLE_MAX_AGE_S old).
    # Beside read_at and read_s so a reader can tell how old the reading was when the plan was made.
    if _reading is None:
        bank_plan["desktop_sample_age_s"] = None
    else:
        _snap = _reading.get("snap_at")
        if not isinstance(_snap, (int, float)):
            _snap = (_reading.get("at") or 0.0) + (_reading.get("read_s") or 0.0)
        bank_plan["desktop_sample_age_s"] = round(max(0.0, time.monotonic() - _snap), 2)
    bank_plan["desktop_holders"] = [dict(h) for h in (_reading.get("holders") or [])] if _reading else []
    # rows larger than the adapter row (dwm): they are not in its sum, so they are named apart and never counted as
    # holders of the figure.
    bank_plan["desktop_rows_over_adapter"] = [dict(h) for h in (_reading.get("rows_over_adapter") or [])] if _reading else []
    # Z-819 (Ruling 921/922): complete teardown of Python pre-stage worker host RAM before core runs
    unstack_facts = unstack_host_ram_before_core()

    # M1-043: on a host whose card was read before this job (Linux, vram_live on the hardware block), a card with
    # less free than the rule assumed gets a smaller bank; unchanged elsewhere (Windows reads the desktop share instead).
    bank_plan = _bank_plan_on_live_card(bank_plan, family, job, hardware)
    from .ipc import ZethusCoreClient
    connect_started = time.perf_counter()
    client = ZethusCoreClient.connect()
    core_connect_ms = round((time.perf_counter() - connect_started) * 1000.0, 1)
    try:
        # Z-188: the resident block bank's budget goes out before every native generate (the core applies a setting to the
        # next job start only); config owns the number, and 0 sends nothing
        result = client.run_generate(job, emit=emit, cancel_flag=cancel_flag,
                                     resident_budget_mb=bank_plan["budget_mb"])
    finally:
        client.close()
    normalise_clip_duration(result, family, job)       # Z-399: the core's wall seconds leave `duration_s`
    if isinstance(result, dict):
        if prompt_enhancer_outcome is not None:
            _gen = {"prompt_enhancer_applied": bool(prompt_enhancer_outcome.get("applied")),
                    "prompt_used": prompt_enhancer_outcome.get("prompt"),
                    "prompt_enhancer_seconds": prompt_enhancer_outcome.get("seconds"),
                    "notes": list(prompt_enhancer_outcome.get("notes") or []),
                    "loras_applied": (result.get("features") or {}).get("loras_applied") or result.get("loras_applied") or []}
            result["features"] = {**(result.get("features") or {}), **feature_outcome(family, job, _gen)}
        result["bank_plan"] = bank_plan      # what the rule worked out for this job, beside what the core says it ran with (resident_budget_mb)
        # Z-547: the two worker stamps ride on the RESULT, so a receipt can tell a cold plan from a warm one without
        # arithmetic on a 48 s first step. `worker_started_at` is this process's start; the flag counts bank plans.
        result["worker_started_at"] = _WORKER_STARTED_AT
        result["job_is_first_since_worker_start"] = job_is_first
    if h3_seam:
        components = staged.get("hybrid_components") or ([HYBRID_TEXT_ENCODER] if decision.mode == "hybrid" else [])
        post_stage_routes: tuple[str, ...] = ()
        post_stage_routes: tuple[str, ...] = ()
        if any(component in ("video_vae", "audio_vae") for component in components):
            # the route keeps the VAE decode + mux here (Z-129 multi-component hybrid):
            # the core returns its final latents as output refs and the Python post-stage
            # turns them into the served artifact. Missing refs fail the job loudly -
            # the route promised a post-stage, so a latent-less result is never returned
            # as if it were a video.
            from . import h3_hybrid
            post_stage_routes = (h3_hybrid.NATIVE_VAE_ROUTE,)
            try:
                result = h3_hybrid.h3_poststage(job, result or {}, emit=emit)
            except BaseException as exc:
                # the core's output latents are in the job's staging directory by now and
                # h3_poststage's rule (Z-142) is that a failed decode leaves them for the
                # receipt: tell dispatch_generate's release to spare the directory
                exc.keep_job_staging = True
                raise
        elif staged.get("decode_outputs"):
            # IPC 1.5: the core decoded the clip itself (it ran the two VAEs on its own context): this side reads the two files it wrote and muxes them.
            # A core that answered with latents alone was not the one that advertised the capability, and the job fails by name instead of returning
            # a latent as if it were a video.
            from . import h3_hybrid
            try:
                result = h3_hybrid.h3_poststage_core(job, result or {}, emit=emit)
            except BaseException as exc:
                exc.keep_job_staging = True
                raise
        routes = hybrid_component_routes(result, components, kept=post_stage_routes)
        # a route that kept a component here is hybrid; the core's own text stage keeps none, and then every component ran in the core
        result = {**result, "execution_mode": "hybrid" if components else "native",
                  "hybrid_components": components, "component_routes": routes,
                  "staging": staged.get("staging"),
                  "staging_flush": staged.get("flush"),
                  # Z-112 item 4 (Cursor 19:38): the prestage wall is named, not lost
                  # between route_selected and the core handoff; the pipe connect rides
                  # beside it (the handoff's other unnamed cost)
                  "prestage_breakdown": {**staged.get("prestage_breakdown", {}),
                                         "core_connect_ms": core_connect_ms}}
    elif result is not None:
        result["core_connect_ms"] = core_connect_ms
        if family == "wan22":
            result["staging"] = staged["staging"]
            result["prestage_breakdown"] = staged["prestage_breakdown"]
        elif family in NATIVE_LTX_FAMILIES and staged.get("staging"):
            result["staging"] = staged["staging"]
            if staged.get("prestage_breakdown"):
                result["prestage_breakdown"] = staged["prestage_breakdown"]
    if result and not result.get("video_url") and result.get("output_file"):
        from pathlib import Path
        out = Path(result["output_file"])
        url = f"/outputs/{out.parent.name}/{out.name}" if out.parent.name else f"/outputs/{out.name}"
        # The core writes native stills under outputs/images; serve them as images, not clips.
        if out.parent.name == "images" or result.get("codec") in ("png", "rgba"):
            result["image_url"] = url
        else:
            result["video_url"] = url

    if isinstance(result, dict) and staged.get("first_frame"):
        # what the picture's stage did (the picture's digest, both latents' shapes, the cache entry, the encode's own milliseconds), beside what the core says
        # it held (result["conditioning"]["first_frame"]): a receipt can show the one picture was staged, and the core held that file
        result["first_frame_stage"] = {**staged["first_frame"], "breakdown": (staged.get("prestage_breakdown") or {})}
    if isinstance(result, dict) and staged.get("last_frame"):
        # the same for the last frame (result["conditioning"]["last_frame"] is what the core says it guided the clip with)
        result["last_frame_stage"] = {**staged["last_frame"], "breakdown": (staged.get("prestage_breakdown") or {})}
    if result and not result.get("video_url") and result.get("output_file"):
        from pathlib import Path
        out = Path(result["output_file"])
        # same URL shape the legacy path serves (/outputs/videos/<name>); the core writes under outputs/videos
        result["video_url"] = f"/outputs/{out.parent.name}/{out.name}" if out.parent.name else f"/outputs/{out.name}"
    result = convert_export(job, result)     # M1-051: a format other than the core's H.264, made from the clip it wrote
    if result:
        # the attention that actually ran, on the terminal payload (Agent-UI 19:25):
        # job_started carries attention_resolved only while the session lives, so a
        # receipt loses its attention badge on reload unless the terminal event has it
        # too. The core's own report is the answer when it carries one (Agent-UI 21:22:
        # on a promoted H3 job the wire mode is "auto" - the question - while the core
        # reports what ran, e.g. "flash"; the field promises the resolution); a hybrid
        # job without a core report falls back to the staged wire mode, and a pure
        # native one to the family resolution.
        # Z-426 / Z-436 (option A): attention_that_ran names the report it took; the Studio's pick is the last resort and a family whose
        # manifest declares its modes never gets a mode outside them.
        stamp_attention_record(result, family, staged)
    return stamp_camera_record(stamp_geometry_record(stamp_preset_record(result, job), job), job)

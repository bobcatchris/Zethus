"""Project Zethus Engine Bridge: the worker's side of the native route.

Every model stage runs in zethus-core. This module is what the worker does around it: it resolves the family, the LoRAs
and the route, stages a job's inputs (token ids, picture pixels, the noise tape: raw inputs, never a hidden state), hands
the job to the core over the ipc package, and records what ran (the route, the execution, the attention, the geometry).

* Shared GPU memory is judged at 0.0 MB (``config.VRAM_SHARED_LIMIT_MB``); the worker's monitor cancels a job over it.
* One generation holds the hardware lock at a time.
* ``set_environment_defaults()`` (torch-free, called at worker import) puts the launch-time defaults in place.

The legacy Python generator (the Wan 2.2 / MiniMax-H3 / LTX-2 pipelines under the mmgp memory manager, their loaders and
their cache) is deleted (handoff 2026-12-20): nothing here imports a model, loads a weight or runs a diffusion step.
"""
from __future__ import annotations

import base64
import io
import json
import os
import sys
import time
from pathlib import Path

from typing import TYPE_CHECKING

from .. import config

if TYPE_CHECKING:   # Z-306: the quoted return annotation below names routing's RouteDecision; resolve it for checkers
    from .ipc.routing import RouteDecision

__all__ = [
    "GenerationCancelled", "set_environment_defaults",
    "resolve_family", "family_catalog", "family_features", "describe_model", "clip_spec", "snap_frames", "served_size",
    "feature_outcome",
    "ROLE_CHECKPOINT", "ROLE_RAW",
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
    "WGP_HIP_FLASH": "1",             # the Python engine's RDNA3 WMMA flash kernel (deleted); "0" on a host whose GPUs are not gfx11 (rocm_environment_defaults)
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
    """Whether the from-scratch WMMA flash-attention kernel could run on a GPU of this architecture (the kernel was the Python
    engine's and is deleted; the function stays for the platform-attention label the worker publishes).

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
        "features": {"prompt_enhancer": "ready", "rgba": "none", "inpaint": "pending",
                     "krea_pose_pv": "pending"},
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
        "features": {"prompt_enhancer": "ready", "rgba": "none", "inpaint": "pending",
                     "krea_pose_pv": "pending"},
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
        "features": {"prompt_enhancer": "ready", "rgba": "none", "inpaint": "pending",
                     "krea_pose_pv": "pending"},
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
# Pose Control's two modes. V is an already-rendered OpenPose map: the pre-stage passes it on as it is, natively. PV is a photo that
# the DWPose detector (two ONNX models under ckpts/support/pose) is run over first to draw that map. The detector ran in Python
# (krea_pose.py, deleted handoff 2026-12-20) and the native route has no port of it, so no route offers PV: the request is refused by
# this name, at admission (main.check_krea_conditioning) and again in native_dit2d_prestage, and the legacy generator refuses it the
# same way; the catalogue publishes the feature as pending. A PV request is never run as V: that would condition on the photo itself.
# Offering PV again takes a native port of the detector, qualified like any other stage (IPC goldens and a live receipt against a
# reference capture of the detector); then this constant, the three refusals and the entries' krea_pose_pv state go together.
KREA_POSE_PV_UNAVAILABLE = ("Krea Pose Control's PV mode (extracting a DWPose skeleton from a photo) is not available on the native route: "
                            "the detector has no native port yet. Use V with a rendered OpenPose map.")


# Composer capabilities per checkpoint, read by the UI from GET /api/v1/models:#   "ready"   the gateway can run it now
#   "pending" the model supports it but the engine integration is not wired yet (control shown disabled)
#   "none"    the model has no such feature (control hidden)
# "inpaint" is a masked repaint of a picture (mask_png + base_image_url, see app/inpaint.py): "ready" means
# generate() has a masked call for the family, and the gateway refuses a mask for any family without it.
# "krea_pose_pv" is Krea Pose Control's PV mode. It sits on the three Krea entries only (no other family has the control, so it is not
# in the table above): "pending" until the DWPose detector has a native port (KREA_POSE_PV_UNAVAILABLE). The Studio reads a missing
# key as "none".
_FEATURES_NONE = {"prompt_enhancer": "none", "rgba": "none", "inpaint": "none"}

# Checkpoint folders (first path segment under ckpts/) holding image models that have no runnable
# family yet. They still classify as image models so the Composer offers the still-image controls.
FOLDER_HINTS = {
    "qwen_2_1": {"kind": "image", "label": "Qwen Image 2.1",
                 "features": {"prompt_enhancer": "pending", "rgba": "pending", "inpaint": "pending"}},
}


def family_features(family: str) -> dict:
    """Composer capability map of a family: every feature of ``_FEATURES_NONE`` with its state.

    Prompt+ is the model-agnostic prompt rewrite (the core's enhancer accepts every family in
    ``PROMPT_PLUS_FAMILIES``), so it is offered on every render target - including the still-image
    H3 families, whose per-family spec previously said "none" and hid the control in the Studio."""
    features = {**_FEATURES_NONE, **FAMILY_SPECS[family].get("features", {})}
    features["prompt_enhancer"] = "ready"
    return features


# The FastH3 Omni student in each of its files: the int8 ConvRot one and the W4A8 one (same architecture, same PDD heads, same VSA attention, same sampler).
FASTH3_FAMILIES = ("h3_fasth3_omni", "h3_fasth3_omni_w4a8")
# The Ref2VA model (pruned) in each of its files: the int8 ConvRot one and the W4A8 one. The reference handler builds it reference_mode=True (not PDD, not VSA).
REF2VA_FAMILIES = ("h3_ref2va", "h3_ref2va_w4a8")
# The families whose pre-stage (token ids, picture pixels, the noise tape: inputs only) h3_hybrid stages: every MiniMax H3 family the core runs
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
    whether the route table has a row for its family, ``role`` says whether it is a checkpoint to render with or a raw file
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
        # A family is runnable when the route table has a row for it (a hybrid row runs on the core too); no Python
        # loader exists for any family, so a table of loaders is no reason to call a checkpoint runnable.
        # Read the manifest statically: the effective route above is "legacy" while no core is
        # connected, which must not make a promoted family look unrunnable in the catalogue.
        from .ipc import routing as _routing
        runnable = any(r.get("family") == key and r.get("mode") in ("native", "hybrid")
                       for r in _routing.load_manifest().get("routes", []))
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


# What the catalogue says about a route is what a job of this family does on the core that is connected now, not what the route table's entry was
# written with. Every H3 and LTX 2.5 entry of the Linux cells is still "hybrid", a label from before the core carried those stages. Nothing runs on the
# Python worker: the pre-stage stages a job's inputs (token ids, picture pixels, the noise tape) and the core runs every model stage, each asked by the
# rule the dispatch asks (core_h3_text_wanted and the rest below). A stage the core does not take ends the job by name, and the badge says which. The
# decision a JOB gets (route_for in dispatch_generate) is untouched: it names the entry's components and the dispatch is what judges them.


def _hybrid_stage_label(component: str) -> str:
    return f"{component} ({'post' if component in ('video_vae', 'audio_vae') else 'pre'}-stage)"


def effective_route(summary: dict, family: str, core_capabilities: dict | None) -> dict:
    """``summary`` (a route decision as a dict) as the catalogue should tell it: ``native`` when every stage a job of this family needs runs in the
    connected core; otherwise the entry's own words, with the stages the core does not take named - nothing runs on the Python worker, so a job that
    needs one of them ends by name at its pre-stage.

    An H3 family: the text stage takes a job without a picture and the pictures stage one with a picture (which makes the text as well), so the text
    encoder is the core's only when both are taken; the decode stage takes the two VAEs. An LTX 2.5 family: the text stage takes the text encoder, and
    a route that takes a first or last picture took it through the core's picture stage already (nothing on this side encodes one). Each stage is asked
    the rule the dispatch asks (default families, ``ZETHUS_*`` words, the core's advertised state), so the badge cannot say what a job will not do. With
    no core connected, or on a route that is not hybrid, the summary comes back as it is."""
    if summary.get("mode") != "hybrid" or not core_capabilities:
        return summary
    entry = list(summary.get("hybrid_components") or [HYBRID_TEXT_ENCODER])
    left = list(entry)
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
            if summary.get("first_frame") or summary.get("last_frame"):
                taken.append("the pictures")          # the route takes a picture only through the core's picture stage
    reason = str(summary.get("reason") or "")
    cut = reason.rfind(" (hybrid:")                   # the entry's own clause about its components: replaced by what the core takes
    if cut >= 0:
        reason = reason[:cut]
    said = (taken[0] if len(taken) == 1 else f"{', '.join(taken[:-1])} and {taken[-1]}") if taken else "every stage"
    out = dict(summary)
    if not left:
        out["mode"] = "native"
        out.pop("hybrid_components", None)
        out["reason"] = f"{reason} (native: the core runs {said} itself, so no part of a job stays on the Python worker)"
        return out
    if not taken or left == entry:
        return summary        # the core takes no stage of this family: the entry's own words already say that a job ends by name
    out["hybrid_components"] = left
    out["reason"] = (f"{reason} (hybrid: the core runs {said} itself and does not take {', '.join(_hybrid_stage_label(c) for c in left)}; "
                     "nothing on this side runs them, so a job that needs one ends by name)")
    return out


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


# Config JSON per base architecture, for checkpoints that carry no embedded ``config`` entry.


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
    if family in NATIVE_LTX_FAMILIES:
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


def _image_tensor(image, width: int, height: int, frame: bool):
    """PIL image -> normalized float tensor: (3, H, W), or (3, 1, H, W) when frame."""
    import numpy as np
    import torch
    resized = image.resize((width, height))
    arr = (torch.from_numpy(np.array(resized)).float() / 127.5 - 1.0).permute(2, 0, 1)
    return arr.unsqueeze(1) if frame else arr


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
    """Compute spatial outpainting margins, expanded canvas size, and inner box.

    Torch-free: the helper chain is ``outpaint_math`` (the reference's ``shared.utils.utils`` functions, verbatim; that module
    imports torchvision at its top and the native dispatch is this function's only caller)."""
    import math
    from .outpaint_math import get_outpainting_frame_location, resolve_outpainting_dims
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


# Latent previews. Every latent space has a published linear map from its channels to RGB; projecting
# through it gives a picture that sharpens as the job runs. (family -> (factor table, table key))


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


# Z-665 pass-through (A). The LTX generate() was never told which adapters are active, so a Studio control
# clip could not reach the reference-latent path: that path's factor comes from an IC-LoRA "-refN" name in
# loras_selected, and the phase-2 IC-LoRA rule reads loras_slists. Stage 1 runs the strength the user set; an
# IC-LoRA runs stage 2 at IC_LORA_PHASE2_MULTIPLIER (0 for the stacked arm of the Z-665 re-run, msg-522, so
# stage 2 runs as it does with no adapter). Adapters that are not IC-LoRAs keep their load-time strength and
# no slists, as before. The record names what the pipeline was handed.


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
    """The pre-stage's flush phase: collect, return the runtime's free blocks, read the device counters.

    Torch is imported lazily: this runs in the worker process, never in the gateway. ``policy`` is recorded for the callers
    (``"full"`` everywhere): no Python pipeline is resident, so there is nothing to release or demote (the legacy generator
    and its cache are deleted, handoff 2026-12-20). The phase stays so the pre-stage breakdown keeps its shape."""
    facts = {"policy": policy, "gc_collected": False, "cache_emptied": False}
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


def unstack_host_ram_before_core(note=None) -> dict:
    """Z-819 (Ruling 921/922): the worker's own host RAM is trimmed before the native core is invoked.

    Forces Python garbage collection, empties the runtime's caches and flushes the process working set via Windows
    EmptyWorkingSet, so what the worker's staging and tokenizers touched is back with the OS while zethus-core executes.
    No Python pipeline is resident (the legacy generator and its cache are deleted, handoff 2026-12-20): there is no weight
    to release and no memory manager's view to close.
    """
    facts = {"gc_collected": False, "working_set_emptied": False}
    import gc
    gc.collect()
    facts["gc_collected"] = True

    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

    try:
        import ctypes
        h_proc = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.EmptyWorkingSet(h_proc):
            facts["working_set_emptied"] = True
    except Exception:
        pass

    if note:
        note(f"unstack: pre-core host RAM teardown complete (working_set_emptied={facts['working_set_emptied']})")
    return facts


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


def hybrid_prestage(job: dict, *, emit, draw=None, flush=None, staging_root=None, encoder_file=None,
                    core_capabilities: dict | None = None) -> dict:
    """The pre-stage of a row labelled hybrid: the H3 families', :func:`app.engine.h3_hybrid.h3_prestage`, which stages a job's inputs (token ids, picture
    pixels, the noise tape) and leaves every model stage to the core. It is the pre-stage of a promoted native H3 entry too (Z-845).

    No other family has one. An LTX 2.5 row labelled hybrid is a ``core_text_prestage`` job when the core encodes the text, and otherwise ends at the
    dispatch by name: the worker's Gemma encoder, its hidden states and their cache are gone, and so are the H3 worker's Qwen3-VL encode, its conditioning
    latents and its two VAEs. ``draw``, ``flush`` and ``encoder_file`` are injectable so the probes run this on the CPU with no torch and no model."""
    from . import h3_hybrid

    family = resolve_family(job.get("model_id") or "")
    if family in H3_HYBRID_STAGE_FAMILIES:
        return h3_hybrid.h3_prestage(job, emit=emit, draw=draw, flush=flush, staging_root=staging_root,
                                     encoder_file=encoder_file, core_capabilities=core_capabilities)
    raise HybridStagingRefused(f"{family or job.get('model_id')}: nothing on this side stages a job of this family; the core is the only executor, "
                               "and an LTX 2.5 row labelled hybrid is taken only through the core's own text stage (text.gemma4)")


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


def core_text_wanted(family: str, hybrid_components, core_capabilities: dict | None = None) -> bool:
    """Whether the core encodes this job's text (IPC 1.4): an LTX 2.5 family whose row keeps nothing but the text encoder here, and a connected
    core that advertised ``text.gemma4``. Then ``ZETHUS_GEMMA_CORE`` decides: ``0`` keeps the stage off and the job ends by name (nothing on this
    side encodes text), ``1`` uses the core's whatever it claims, and when it says nothing the core's is used only if its own claim for
    ``text.gemma4`` reaches the route table's minimum (``e2e_verified``): a judged stage is the default, an unjudged one (a build that carries it
    and no claim, like the AMD cell's) stays opt-in."""
    setting = core_text_setting()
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
# word covers the two stages; it does not promote a family to the core (that is the route table's entry and the judged run behind it), and ``=0`` now ends
# the job by name (nothing on this side runs the stage). Every other H3 family keeps the rule that an unjudged stage is an opt-in.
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
    """Whether the core encodes this H3 job's text (IPC 1.4, the capability ``text.qwen3vl``): an H3 family, a job with no picture (a picture is
    shown to the encoder by the core's pictures stage, which makes the text as well), and a connected core that advertised the capability. Then
    ``ZETHUS_QWEN_CORE`` decides: ``0`` keeps the stage off and the job ends by name (nothing on this side encodes text), ``1`` uses the core's
    whatever it claims, and when it says nothing the core's is used for the families the owner made the stage's default
    (``H3_CORE_STAGE_DEFAULT_FAMILIES``) and, for the others, only if the core's own claim for ``text.qwen3vl`` reaches the route table's
    minimum (``e2e_verified``): a judged stage is the default, an unjudged one stays opt-in."""
    setting = core_h3_text_setting()
    setting = core_h3_text_setting()
    if setting == "off" or family not in H3_CORE_TEXT_FAMILIES:
        return False
    job = job or {}
    if job.get("benchmark") or job.get("strict_backend"):
        return False
    if any(job.get(key) is not None for key in ("image_b64", "image_path", "image_end_b64", "image_end_path")):
        return False
    # Z-845: references need the core's picture stage (its vision tower); with no pictures stage taken such a job ends by name in the pre-stage
    # (nothing on this side makes its pictures)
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
    """Whether the core decodes this H3 job's clip itself (IPC 1.5, the capability ``decode.h3``): an H3 family and a connected core that
    advertised the capability (the post-stage is then :func:`app.engine.h3_hybrid.h3_poststage_core`, which only muxes). Then
    ``ZETHUS_H3_CORE_DECODE`` decides: ``0`` keeps the stage off and the job ends by name (nothing on this side decodes a clip), ``1`` uses the
    core's whatever it claims, and when it says nothing the core's are used for the families the owner made the stage's default
    (``H3_CORE_STAGE_DEFAULT_FAMILIES``) and, for the others, only if the core's own claim for ``decode.h3`` reaches the route table's
    minimum (``e2e_verified``): a judged stage is the default, an unjudged one stays opt-in."""
    setting = core_h3_decode_setting()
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
# other family stays an opt-in (ZETHUS_H3_CORE_PICTURES=1) until one exists; ZETHUS_H3_CORE_PICTURES=0 ends a pictured job by name (nothing on this
# side makes its pictures).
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
    """Whether the core makes this H3 job's pictures itself (IPC 1.6, the capability ``pictures.h3``): the keyframe latents, the rows the vision
    tower sees and the tape a pictured job needs. An H3 family, a job with a first and/or last picture or with references, and a connected core
    that advertised the capability. Then ``ZETHUS_H3_CORE_PICTURES`` decides: ``0`` keeps the stage off and the job ends by name (nothing on this
    side makes a job's pictures), ``1`` uses the core's whatever it claims, and when it says nothing the core's is used for the families in
    ``H3_CORE_PICTURES_DEFAULT_FAMILIES`` and, for the others, only if the core's own claim for ``pictures.h3`` reaches the route table's
    minimum (``e2e_verified``): a judged stage is the default, an unjudged one stays opt-in."""
    setting = core_h3_pictures_setting()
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


# The H3 stages a job needs the core to take, and what asks for each: the owner's word, the capability the core advertises, the rule the dispatch
# asks, what this side cannot do without it, and the families the stage is the default of.
_H3_CORE_STAGES = {
    "text": ("ZETHUS_QWEN_CORE", CORE_H3_TEXT_CAPABILITY, core_h3_text_setting, core_h3_text_wanted, "encodes text",
             H3_CORE_STAGE_DEFAULT_FAMILIES),
    "pictures": ("ZETHUS_H3_CORE_PICTURES", CORE_H3_PICTURES_CAPABILITY, core_h3_pictures_setting, core_h3_pictures_wanted,
                 "makes a job's pictures", H3_CORE_PICTURES_DEFAULT_FAMILIES),
    "decode": ("ZETHUS_H3_CORE_DECODE", CORE_H3_DECODE_CAPABILITY, core_h3_decode_setting, core_h3_decode_wanted, "decodes a clip",
               H3_CORE_STAGE_DEFAULT_FAMILIES),
}


def core_stage_refusal(family: str, stage: str, job: dict | None = None, core_capabilities: dict | None = None,
                       hybrid_components: tuple = (HYBRID_TEXT_ENCODER,)) -> str | None:
    """The sentence a job ends with when the connected core does not take its ``stage``, or None when it takes it.

    Nothing on this side encodes text, makes a job's pictures or decodes a clip: the worker's encoders, the H3 conditioning latents and the two VAEs
    are gone. So each stage is asked the rule the dispatch asks (the owner's ``ZETHUS_*`` word, the core's advertised state, the route table's
    minimum) and the answer says which of them said no. ``stage`` is ``"ltx_text"`` (an LTX 2.5 row labelled hybrid: the core's Gemma 4 encoder,
    ``text.gemma4``, with the row's components as ``hybrid_components``) or an H3 family's ``"text"``, ``"pictures"`` or ``"decode"``."""
    if stage == "ltx_text":
        if not family.startswith("ltx25"):
            names = ", ".join(_hybrid_stage_label(c) for c in hybrid_components) or "a stage"
            return f"{family}: nothing on this side runs {names} of this job; the core is the only executor"
        word, capability = "ZETHUS_GEMMA_CORE", CORE_TEXT_CAPABILITY
        setting = core_text_setting()
        wanted = core_text_wanted(family, tuple(hybrid_components), core_capabilities)
        side, default_families = "encodes text", None
    else:
        word, capability, setting_of, rule, side, default_families = _H3_CORE_STAGES[stage]
        setting = setting_of()
        wanted = rule(family, job, core_capabilities)
    if wanted:
        return None
    if setting == "off":
        why = f"{word}=0 turns the core's stage off"
    else:
        capabilities = core_capabilities
        if capabilities is None:
            from .ipc import connected_core_capabilities
            capabilities = connected_core_capabilities()
        state = (capabilities or {}).get(capability)
        if not state:
            why = "the connected core does not advertise it"
        elif setting != "on" and (default_families is None or family not in default_families):
            from .ipc import routing
            why = (f"the core claims it as {state}, below the {routing.load_manifest().get('minimum_qualification', routing.DEFAULT_MINIMUM_QUALIFICATION)} "
                   f"this route's table asks for, and {word}=1 does not ask for it by name")
        else:
            why = "the core does not take it for this job"
    return f"{family}: the core does not take this job's {'text' if stage == 'ltx_text' else stage} stage ({capability}) - {why}; nothing on this side {side}"


def admit_core_stage(family: str, stage: str, job: dict | None = None, core_capabilities: dict | None = None) -> None:
    """End a job whose connected core does not take one of its stages, by name (:func:`core_stage_refusal`)."""
    refusal = core_stage_refusal(family, stage, job, core_capabilities)
    if refusal is not None:
        raise HybridStagingRefused(refusal)


def text_token_ids_digest(ids) -> str:
    """SHA-256 (lower-case hex) of the ids as the IPC carries them, int32 little endian: the same figure the core's receipt (``staged_text.token_ids_sha256``) and a
    direct-drive run (``text conditioning ids: N ids, sha256 H``) give for the prompt, so that the three can say they were given the same one without carrying it."""
    import hashlib
    import struct
    return hashlib.sha256(struct.pack(f"<{len(ids)}i", *ids)).hexdigest()


def core_text_prestage(job: dict, *, emit, flush=None, encoder_file=None) -> dict:
    """The pre-stage of a job whose text the core encodes itself (IPC 1.4): the prompt becomes its token ids (the engine's own
    tokenizer through :mod:`app.engine.gemma_tokens`, no torch), the resident pipelines are released so the card is the
    core's, and the ids ride the job to the core, which runs the Gemma 4 encoder, the text head and everything after it.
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
        # the prompt the core's encoder is given: a video family's job has its camera move appended here, so the ids are the words' ids and a
        # camera move chosen in the Studio is not lost on this route
        prompt = job.get("prompt") or ""
        if ((FAMILY_SPECS.get(family) or {}).get("kind", "image")) == "video":
            prompt = camera_motion_prompt(prompt, job.get("camera_motion"))
        ids = gemma_tokens.prompt_token_ids(encoder_file, prompt)
    with clock.span("flush"):
        facts = flush(note) if flush is not None else _flush_worker_vram(note, policy="full")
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
    when a family has no known tokenizer, so a job never reaches the core with an empty text stage,
    and when a Krea job asks for Pose Control's PV mode (``KREA_POSE_PV_UNAVAILABLE``: the DWPose
    detector has no native port; V, a rendered OpenPose map, is staged here).
    """
    from . import qwen_tokens

    family = resolve_family(job.get("model_id") or "")
    if family not in NATIVE_DIT2D_FAMILIES:
        raise HybridStagingRefused(f"family {family!r} has no native DiT text prestage")
    krea = family in NATIVE_DIT2D_KREA_FAMILIES
    # Pose Control is V here (an already-rendered OpenPose map). PV, the DWPose extraction, has no native port: it is refused by
    # name before anything is read from the model store, and never run as V (that would condition on the photo itself).
    pose = job.get("krea_pose_image") if krea else None
    pose_mode = (job.get("krea_pose_mode") or "PV").strip().upper()
    if pose and pose_mode != "V":
        raise HybridStagingRefused(KREA_POSE_PV_UNAVAILABLE)
    named = NATIVE_DIT2D_TOKENIZERS.get(family)
    encoder = _ck(named) if named else ""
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
    # then references (the worker's construction). Pose Control is V only: the pose picture is
    # an already-rendered OpenPose map and travels as it is (PV was refused above, by name).
    if krea:
        refs = [r for r in (job.get("krea_ref_images") or []) if r]
        pictures = []
        if pose:
            pose_img = _load_ref_image(pose)
            if pose_img is None:
                raise HybridStagingRefused(f"the Krea pose image could not be read for family {family!r}")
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
# Nothing on this side encodes a picture (commit 1B): on a core that advertises ``ltx.picture_encode`` the gateway does only the image work that precedes the core's
# encoder (``picture_pixels.py``: upright, RGB, resized as the engine resizes, normalised; Pillow and numpy, no torch, no card, no child) and stages the pixels,
# ``first_frame_pixels.safetensors`` for the start picture and ``end_frame_pixels.safetensors`` for the end one. The core encodes every picture of a job or none, so
# both pictures of a job go this way; a core without the stage takes no picture at all (the route says so).
CORE_PICTURE_CAPABILITY = "ltx.picture_encode"      # = routing.PICTURE_ENCODE_CAPABILITY; the core advertises it when it can encode a picture itself


def core_pictures_wanted(job: dict, family: str, core_capabilities: dict | None = None) -> bool:
    """Whether this job's pictures go to the core as prepared pixels (IPC 1.7) in place of staged latents: an LTX 2.5 family's job that carries a picture, on a core that
    advertised ``ltx.picture_encode`` (a core that did not would refuse the pixels by name, so none are sent to it). Then ``ZETHUS_PICTURE_CORE`` decides, as the route table
    does for the same stage (:func:`routing.picture_encode_stage`, the one rule): ``0`` keeps the pictures off the core, ``1`` takes the stage whatever it claims, and when it
    says nothing the stage's own claim must reach the manifest's minimum. The ROUTE decided the rest (it took the picture through this very stage), so the two never differ."""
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


def hybrid_component_routes(result, components) -> dict:
    """The receipt's ``component_routes`` after a job on a row labelled hybrid: the core's own words, with every component the pre-stage says it kept
    on this side on the worker's ``python_compatibility`` route. No pre-stage keeps one (``kept_components``): an injected one that says nothing is
    still read as the retired worker pre-stage's split."""
    routes = dict((result or {}).get("component_routes") or {})
    for component in components:
        routes[component] = "python_compatibility"
    return routes


def kept_components(staged: dict, route_mode: str) -> list[str]:
    """The components a job kept on this side, as its pre-stage reports them. ``hybrid_components`` present and empty means none: every stage
    ran in the core, on a row labelled hybrid or native alike. The key missing is not an empty list: a pre-stage that said nothing is read
    as the retired worker pre-stage's own split, the text encoder of a hybrid row (an injected probe pre-stage, or nothing in this tree).
    The seam once read the two alike (``staged.get(...) or [...]``), which wrote a worker text encoder into the receipt of an all-core job."""
    if "hybrid_components" in staged:
        return list(staged["hybrid_components"] or ())
    return [HYBRID_TEXT_ENCODER] if route_mode == "hybrid" else []


def attention_that_ran(family: str | None, result: dict | None = None, staged: dict | None = None) -> tuple[str | None, str]:
    """The attention a finished job reports, and where the word came from (Z-426, Z-436 option A).

    The receipt says what ran, never what the Studio picked. In order:
      core      the core's own report (``result["attention"]["ran"]``), the answer on a promoted H3 job where the wire mode is "auto";
      wire      the mode the pre-stage put on the wire (a hybrid H3 job without a core report);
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


def stamp_attention_record(result: dict | None, family: str | None, staged: dict | None = None) -> dict | None:
    """Put the attention that ran on a finished result, with its source, unless the result already carries one (Z-426).

    The one seam both pass: the dispatch calls it with the pre-stage's record, the worker with the finished result.
    ``attention_source`` is core, wire, manifest or studio (see :func:`attention_that_ran`)."""
    if isinstance(result, dict) and result.get("attention_resolved") in (None, ""):
        attention, source = attention_that_ran(family, result, staged)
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
                      core_capabilities: dict[str, str] | None = None) -> dict:
    """Dispatch one generate request to its executor, and clean up after it (Z-241).

    :func:`_dispatch_generate` is the routing seam and its docstring the contract for the
    return value. This wrapper adds what no route may skip: before the job stages anything
    the janitor removes the gateway's job directories a day has aged, and when the job ends
    - finished, failed, refused or cancelled - its own ``Temp/ipc_staging/<job>/`` is removed
    (the LTX route never did; only the H3 post-stage did). A failed H3 decode keeps its
    directory, as :func:`app.engine.h3_hybrid.h3_poststage_core` does: the core's output latents
    are in it. The result names both the release and the janitor."""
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
                       core_capabilities: dict[str, str] | None = None) -> dict:
    """Dispatch one generate request to its executor (the engine's single routing seam).

    Returns the result dict: the job ran on ``zethus-core``, every core event having been relayed
    through ``emit``. The decision is :func:`route_for`'s, from the qualification manifest and the
    connected core's handshake capabilities.

    The core is the only executor. A decision the core cannot take raises ``NativeCoreUnavailable``
    with the route's reason - a disconnected core, an unsupported input, an unavailable stage -
    before anything is staged or loaded (plan section 1.1: no silent fallback).
    """
    family = resolve_family(job.get("model_id") or "")
    normalize_native_only_cfg(job)   # CFG-free image families: the core takes 1.0, never the slider's 6
    # Z-187/D4: a Studio fast/quality preset expands server-side into the concrete recipe
    # BEFORE the route decision, so both routes see concrete values and the receipt carries
    # one recorded expansion. The request's own opinions win: a steps/cfg the caller chose
    # is never overruled, and quality (or no choice) expands to nothing.
    # Z-248: the expansion is kept on the job as `_preset_record` and stamped on the result
    # as `preset`, so a receipt reads back the name, the adapters the recipe added with their
    # strengths and which of the request's own values stood - without the gateway log.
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
        job["_preset_record"] = preset_record     # stamp_preset_record copies it onto the result
    # Z-114 + Z-187: the validated LoRA set is recorded here for PipelineCache.ensure to
    # attach at load time - the recipe's adapters first (they define the wan22 loras_slists
    # order), the user's after.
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
    # The connected core's own handshake decides, read live for this job: never a cached negative (a core that came up seconds
    # ago), and never the manifest's standing qualification standing in for a core that is not there. FORCE_ROUTE still wins
    # inside route_for; a family with no route row for this cell is decided by the table alone.
    if core_capabilities is None:
        from .ipc import force_route, production_route_for
        if force_route() is None and (production_route_for(family, hardware) is not None
                                      or family in NATIVE_ONLY_IMAGE_FAMILIES or family in NATIVE_DIT2D_FAMILIES):
            from .ipc import connected_core_capabilities
            core_capabilities = connected_core_capabilities(refresh=True)
    decision = route_for(job.get("model_id") or "", family, hardware=hardware,
                         core_capabilities=core_capabilities, shape=_job_shape(job, family),
                         inputs=_job_inputs(job))
    emit({"event": "route_selected", "job_id": job.get("job_id"), "route": decision.as_dict(),
          # owner msg-55: what the card had free when this route was decided (absent where the rule decided: Windows, a pinned cap, no reading)
          **({"vram_budget": dict(hardware["vram_live"])} if isinstance(hardware, dict) and isinstance(hardware.get("vram_live"), dict) else {})})
    if decision.mode == "legacy":
        # The core is the only executor: a legacy decision ends the job here, with the route's own reason - the input the
        # route does not define, the qualification this cell lacks, or the core that is not there. Nothing is staged or loaded.
        from .ipc.protocol import NativeCoreUnavailable
        raise NativeCoreUnavailable(
            decision.reason or f"{family or job.get('model_id')}: the native core does not take this request")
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
        # A row labelled hybrid and a promoted native H3 entry ride the same seam. This side stages a job's inputs only - token ids, picture pixels, the
        # noise tape - and the core runs every model stage; nothing is encoded, conditioned or decoded here (the worker's text encoders, the H3
        # conditioning latents and the two VAEs are gone). A stage the connected core does not take ends the job in the pre-stage, by name.
        if family in H3_CORE_TEXT_FAMILIES:
            # Z-845: the core's h3 pipeline is input-staged by design (kind h3_staged: token ids and the noise tape envelope), and the capability
            # negotiation takes the models. The core encodes the prompt (IPC 1.4), makes the pictures (IPC 1.6) and decodes the clip (IPC 1.5);
            # h3_hybrid.h3_prestage admits each of them for this job or refuses it by name
            staged = hybrid_prestage(job, emit=emit, core_capabilities=core_capabilities)
        elif core_text_wanted(family, tuple(decision.hybrid_components) or (), core_capabilities):
            # IPC 1.4 (ZETHUS_GEMMA_CORE=1, a core that advertises text.gemma4): the prompt goes to the core as token ids and the
            # core runs the Gemma 4 text encoder itself: no staged states, nothing kept here
            staged = core_text_prestage(job, emit=emit)
        else:
            # an LTX 2.5 row labelled hybrid is taken through the core's own text stage or not at all: the worker's Gemma encoder and its staged
            # states are gone, so a core that does not take the text ends the job here, by name
            raise HybridStagingRefused(core_stage_refusal(family, "ltx_text", job, core_capabilities,
                                                          tuple(decision.hybrid_components) or ()))
        job = {**job, **staged}
    # A picture the route takes goes to the core as prepared pixels (IPC 1.7, ltx.picture_encode): the gateway does the image work only (upright, RGB, resized as
    # the engine resizes, normalised - Pillow and numpy) and the core's own video VAE encoder makes the latents. Nothing here encodes a picture: the worker's
    # latent-child stage is gone, and the route takes a picture only on a core that advertises the stage. The core encodes every picture of a job or none, so
    # both pictures of a job take this way. After the text stage, before the core, so a picture that cannot be prepared ends the job here and not at the core.
    if core_pictures_wanted(job, family, core_capabilities):
        if job.get("image_b64") or job.get("image_path"):
            first = first_frame_pixels_prestage(job, emit=emit)
            job = {**job, "first_frame_pixels_path": first["first_frame_pixels_path"]}
            staged = _with_first_frame_stage(staged, first)
        if job.get("image_end_b64") or job.get("image_end_path"):
            last = last_frame_pixels_prestage(job, emit=emit)
            job = {**job, "end_frame_pixels_path": last["last_frame_pixels_path"]}
            staged = _with_last_frame_stage(staged, last)
    elif family.startswith("ltx25") and any(job.get(key) for key in ("image_b64", "image_path", "image_end_b64", "image_end_path")):
        # an LTX 2.5 job that got past the route with a picture had it taken (a picture the route does not take ends the job at the route),
        # and the route takes one only through the picture stage - the same rule core_pictures_wanted asks. So this cannot happen while
        # the two agree; if they ever stop, the job ends here by name rather than reach the core with a picture nothing conditioned
        raise HybridStagingRefused(f"{family}: the route took the job's picture, but the connected core's {CORE_PICTURE_CAPABILITY} stage is not taken; "
                                   "nothing on this side encodes a picture")
    # Z-330: the resident block bank's budget follows the job's geometry (config owns the rule and the flat figure it falls back to)
    # Z-478: against the desktop's live share of the card at this job's start, for the families that have a demand curve (a reading is one PowerShell round trip)
    plan_started_at = time.monotonic()                       # Z-547: a stash older than this belongs to an earlier job
    # Z-547 (c): the first-job flag is counted HERE, where the plan is made, not when the core's result arrives. A
    # first job whose core raises (a guard, a cancel) never reaches the result, so counting at the result reported
    # True again on a warm worker. Counting here, before the core runs, is what "first job of this process" means.
    job_is_first = _first_job_since_worker_start()
    desktop_mb = _bank_desktop_mb(family)                   # the one place the plan's live input is read
    bank_plan = config.native_resident_budget_plan(family, frames=job.get("frames"), resolution=job.get("resolution"),
                                                   adapters=bool(job.get("loras")), desktop_mb=desktop_mb)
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
        components = kept_components(staged, decision.mode)
        if staged.get("decode_outputs"):
            # IPC 1.5: the core decoded the clip itself (it ran the two VAEs on its own context): this side reads the two files it wrote and muxes them.
            # A core that answered with latents alone was not the one that advertised the capability, and the job fails by name instead of returning
            # a latent as if it were a video. Nothing is decoded here: the worker's VAE post-stage is gone.
            from . import h3_hybrid
            try:
                result = h3_hybrid.h3_poststage_core(job, result or {}, emit=emit)
            except BaseException as exc:
                exc.keep_job_staging = True
                raise
        routes = hybrid_component_routes(result, components)
        # a route that kept a component here is hybrid; the core's own stages keep none, and then every component ran in the core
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

# Copyright (c) 2026 the mmgp author - part of Zethus, Zethus Community License 2.0 (see LICENSE.txt)
"""Optional Wan DiT denoiser fusions (adjacent-pair RoPE, LayerNorm + per-frame AdaLN modulation). Every gate failure
returns a falsy value and the caller runs the original PyTorch code. First use on a GPU is checked once against the
PyTorch paths the kernels replace. WGP_WAN_DIT_KERNELS=0 opts out without touching code."""
import functools
import os

import torch
import torch.nn.functional as F
from shared.kernels import kernel_policy

from .posemb_layers import _apply_rope_inplace

try:
    from . import denoiser_triton
except ImportError:
    denoiser_triton = None

ENABLED = os.environ.get("WGP_WAN_DIT_KERNELS", "1") == "1"
_DEBUG = os.environ.get("WGP_WAN_DIT_DEBUG", "") == "1"  # one-shot print of the first gate rejection cause
_rope_reported = False
_mod_reported = False
_reject_reported = False


def _reject(reason):
    global _reject_reported
    if _DEBUG and not _reject_reported:
        print(f"[Wan] denoiser fusion gate rejected: {reason}", flush=True)
        _reject_reported = True


def _rope_gfx_ok(device):
    """The probe synchronizes the device, so it is skipped during a CUDA graph capture (each graphed block runs one
    eager warmup first, which populates the cache)."""
    if torch.cuda.is_current_stream_capturing():
        return False
    return denoiser_triton is not None and _probe_rope(device)


def _mod_gfx_ok(device):
    if torch.cuda.is_current_stream_capturing():
        return False
    return denoiser_triton is not None and _probe_norm_mod(device)


@functools.cache
def _probe_rope(device):
    """Adjacent-pair RoPE versus the production fp32 path of _apply_rope_inplace, in both 16-bit dtypes. The tables are
    built repeat-interleaved like get_rotary_pos_embed's (cos[2j] == cos[2j+1]): the kernel loads one angle per pair."""
    try:
        for dtype in (torch.bfloat16, torch.float16):
            x = torch.randn((1, 8, 2, 32), dtype=dtype, device=device)
            cos = torch.randn((8, 16), dtype=torch.float32, device=device).mul_(0.5).repeat_interleave(2, dim=1)
            sin = torch.randn((8, 16), dtype=torch.float32, device=device).mul_(0.5).repeat_interleave(2, dim=1)
            reference = x.clone()
            _apply_rope_inplace(reference, cos.view(1, 8, 1, 32), sin.view(1, 8, 1, 32), True)
            denoiser_triton.rope(x, cos, sin)
            torch.cuda.synchronize(device)
            if not torch.allclose(x.float(), reference.float(), rtol=0.02, atol=0.02):
                return False
        return True
    except Exception:
        return False


@functools.cache
def _probe_norm_mod(device):
    """Fused LayerNorm + per-frame scale/shift versus the WanAttentionBlock chain (layer_norm, * (1 + e), + e), in both 16-bit dtypes."""
    try:
        frames, tokens, width = 2, 8, 256
        eps = 1e-6
        for dtype in (torch.bfloat16, torch.float16):
            x = torch.randn((1, tokens, width), dtype=dtype, device=device)
            e = torch.randn((frames, 6, width), dtype=dtype, device=device).mul_(0.1).chunk(6, dim=1)
            reference = F.layer_norm(x.clone(), (width,), None, None, eps)
            reference = reference.reshape(1, frames, tokens // frames, width)
            reference = reference * (1 + e[1]) + e[0]
            reference = reference.reshape(1, tokens, width)
            out = denoiser_triton.norm_frame_mod(x, e[0].squeeze(1), e[1].squeeze(1), frames, eps)
            torch.cuda.synchronize(device)
            if not torch.allclose(out.float(), reference.float(), rtol=0.05, atol=0.05):
                return False
        return True
    except Exception:
        return False


def rope(q, k, freqs):
    """In-place adjacent-pair RoPE for q/k [B, S, heads, head_dim] with fp32 cos/sin [S, head_dim]."""
    global _rope_reported
    if not ENABLED:
        _reject("disabled")
        return False
    if (denoiser_triton is None or not kernel_policy.allow_approximate()
            or torch.is_grad_enabled() or torch.compiler.is_compiling()
            or not isinstance(freqs, tuple) or len(freqs) != 2
            or q.ndim != 4 or k.shape != q.shape
            or q.dtype not in (torch.bfloat16, torch.float16) or not q.is_cuda
            or not q.is_contiguous() or not k.is_contiguous()
            or q.shape[-1] % 2 != 0):
        _reject(f"rope cheap conjunct: triton={denoiser_triton is not None} approx={kernel_policy.allow_approximate()} "
                f"grad={torch.is_grad_enabled()} compiling={torch.compiler.is_compiling()} tuple={isinstance(freqs, tuple)} "
                f"ndim={q.ndim} shape_eq={k.shape == q.shape} dtype={q.dtype} cuda={q.is_cuda} "
                f"q_contig={q.is_contiguous()} k_contig={k.is_contiguous()}")
        return False
    cos, sin = freqs
    if (cos.shape != (q.shape[1], q.shape[3]) or sin.shape != cos.shape
            or cos.dtype != torch.float32 or sin.dtype != torch.float32
            or cos.device != q.device or sin.device != q.device
            or not cos.is_contiguous() or not sin.is_contiguous()
            or not _rope_gfx_ok(q.device)):
        return False
    denoiser_triton.rope(q, cos, sin)
    denoiser_triton.rope(k, cos, sin)
    if not _rope_reported:
        print('[Wan] Triton adjacent-pair RoPE fusion is being used.')
        _rope_reported = True
    return True


def norm_frame_mod(x, norm, e_shift, e_scale, frames):
    """norm(x) * (1 + e_scale[frame]) + e_shift[frame], out of place; None → the caller runs the PyTorch chain."""
    global _mod_reported
    if not ENABLED:
        _reject("disabled")
        return None
    if (denoiser_triton is None or not kernel_policy.allow_approximate()
            or torch.is_grad_enabled() or torch.compiler.is_compiling() or not x.is_cuda
            or x.dtype not in (torch.bfloat16, torch.float16) or x.ndim != 3
            or getattr(norm, "elementwise_affine", True)
            or frames <= 0 or x.shape[1] % frames != 0
            or e_shift.ndim != 3 or e_scale.ndim != 3 or e_shift.shape != e_scale.shape
            or e_shift.shape[1] != 1 or e_shift.shape[0] != frames or e_shift.shape[2] != x.shape[2]
            or e_shift.dtype != x.dtype or e_scale.dtype != x.dtype
            or e_shift.device != x.device or e_scale.device != x.device
            or e_shift.stride(-1) != 1 or e_scale.stride(-1) != 1
            or e_shift.stride(0) != e_scale.stride(0)):
        _reject(f"mod cheap conjunct: triton={denoiser_triton is not None} approx={kernel_policy.allow_approximate()} "
                f"grad={torch.is_grad_enabled()} x_dtype={x.dtype} ndim={x.ndim} contig={x.is_contiguous()} "
                f"affine={getattr(norm, 'elementwise_affine', True)} frames={frames} S={x.shape[1]} "
                f"e_shape={tuple(e_shift.shape)} e_dtype={e_shift.dtype} "
                f"e_strides=({e_shift.stride(-1)},{e_shift.stride(0)},{e_scale.stride(0)})")
        return None
    if not _mod_gfx_ok(x.device):
        _reject("mod probe failed")
        return None
    if not x.is_contiguous():
        # the patch-embedding flatten/transpose leaves every block's residual x token-major; one copy (~1 ms) makes
        # the fused kernel's row addressing valid (and the fallback paid hidden copies anyway)
        x = x.contiguous()
    out = denoiser_triton.norm_frame_mod(x, e_shift.squeeze(1), e_scale.squeeze(1), frames, norm.eps)
    if not _mod_reported:
        print('[Wan] Triton LayerNorm + per-frame modulation fusion is being used.')
        _mod_reported = True
    return out

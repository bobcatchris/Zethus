# Copyright (c) 2026 the mmgp author - part of Zethus, Zethus Community License 2.0 (see LICENSE.txt)
"""Wan denoiser fusions: adjacent-pair RoPE and LayerNorm + per-frame modulation. They replicate the rounding of the
PyTorch ops they replace: fp32 math with explicit round-to-nearest (no fused multiply-add) and one 16-bit rounding per
PyTorch output boundary."""
import torch
import triton
import triton.language as tl
from shared.kernels import libdevice_rn as libdevice


@triton.jit(do_not_specialize=['N', 'S', 'HN'], do_not_specialize_on_alignment=['N', 'S', 'HN'])
def _rope(X, COS, SIN, N, S, HN, HALF: tl.constexpr, BLOCK: tl.constexpr):
    # N pairs over a contiguous [batch, token, head, 2*HALF] tensor; cos/sin hold one angle per pair, repeat-interleaved
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    token = i // HN % S
    pair = i % HALF
    offset = (i // HALF) * (2 * HALF) + 2 * pair
    mask = i < N
    x0 = tl.load(X + offset, mask, 0).to(tl.float32)
    x1 = tl.load(X + offset + 1, mask, 0).to(tl.float32)
    c = tl.load(COS + token * (2 * HALF) + 2 * pair, mask, 0).to(tl.float32)
    s = tl.load(SIN + token * (2 * HALF) + 2 * pair, mask, 0).to(tl.float32)
    a = libdevice.mul_rn(x0, c)
    b = libdevice.mul_rn(x1, c)
    tl.store(X + offset, libdevice.sub_rn(a, libdevice.mul_rn(x1, s)), mask)
    tl.store(X + offset + 1, libdevice.add_rn(b, libdevice.mul_rn(x0, s)), mask)


def rope(x, cos, sin):
    """In-place adjacent-pair rotation of x [B, S, heads, head_dim] against fp32 cos/sin [S, head_dim]."""
    half = x.shape[-1] // 2
    pairs = x.numel() // 2
    _rope[(triton.cdiv(pairs, 512),)](
        x, cos, sin, pairs, x.shape[1], x.shape[2] * half, half, 512, enable_fp_fusion=False)
    return x


@triton.jit(do_not_specialize=['S', 'TPF', 'ES', 'EPS'], do_not_specialize_on_alignment=['S', 'TPF', 'ES'])
def _norm_frame_mod(X, ESHIFT, ESCALE, Y, S, TPF, ES, EPS, C: tl.constexpr, BLOCK_C: tl.constexpr):
    # One program per token row of a contiguous [B, S, C] tensor: LayerNorm, then the frame's (1 + scale) * x + shift,
    # keeping the boxed rounding of the unfused chain (layer_norm output, `1 + e`, the multiply, the final add)
    row = tl.program_id(0).to(tl.int64)
    token = row % S
    frame = token // TPF
    cols = tl.arange(0, BLOCK_C)
    mask = cols < C
    x = tl.load(X + row * C + cols, mask, 0.0).to(tl.float32)
    mean = tl.sum(x, 0) / C
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, 0) / C
    rstd = libdevice.div_rn(1.0, libdevice.sqrt_rn(var + EPS))
    y = (xc * rstd).to(Y.dtype.element_ty).to(tl.float32)
    e_scale = tl.load(ESCALE + frame * ES + cols, mask, 0.0).to(tl.float32)
    e_shift = tl.load(ESHIFT + frame * ES + cols, mask, 0.0).to(tl.float32)
    factor = libdevice.add_rn(1.0, e_scale).to(Y.dtype.element_ty).to(tl.float32)
    y = (y * factor).to(Y.dtype.element_ty).to(tl.float32)
    tl.store(Y + row * C + cols, y + e_shift, mask)


def norm_frame_mod(x, e_shift, e_scale, frames, eps):
    """LayerNorm(x) * (1 + e_scale[frame]) + e_shift[frame] for x [B, S, C] and e_* [frames, C] (stride-1 rows)."""
    y = torch.empty_like(x)
    c = x.shape[2]
    _norm_frame_mod[(x.shape[0] * x.shape[1],)](
        x, e_shift, e_scale, y, x.shape[1], x.shape[1] // frames, e_shift.stride(0), eps, c,
        triton.next_power_of_2(c), num_warps=16, enable_fp_fusion=False)
    return y


from shared.kernels.triton_compilation_log import install_triton_compilation_logger
install_triton_compilation_logger()

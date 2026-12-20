# Copyright (c) 2026 the mmgp author - part of Zethus, Zethus Community License 2.0 (see LICENSE.txt)
"""Fused Q/K RMSNorm + split-half RoPE in place, for AMD (gfx11) Triton.

Written for the H3 attention path on ROCm: `shared.sol_attn.qk_rms_norm_rope_` does the same on NVIDIA but rounds through PTX inline assembly,
so the denoiser fusion (`denoiser_kernels.can_rms`) is NVIDIA-only and the AMD path runs `_rms_norm_` (3.7 ms per tensor, in chunks) and
`_rope_` (4.2 ms per pair, with a scratch copy). This is one pass over each tensor, with the roundings of those two functions: the norm is
an fp32 `x * rsqrt(mean(x^2) + eps) * weight` rounded once to bf16 (what torch's bf16 RMSNorm does), the rotation rounds `x * cos` to bf16 and
adds `x' * sin` (an exact product) in fp32 before the last rounding (`mul_` then `addcmul_`).

A head of D channels is laid out as [first half of the rotated channels (P), second half (P), the channels that are only normalised (D - 2P)].
One program handles one token and a group of heads: the (cos, sin) pairs of the token are read once for the whole group.
"""
import torch
import triton
import triton.language as tl

HEADS_PER_PROGRAM = 8


@triton.jit
def _rms_rope_kernel(X, W, R, eps, SXT, SXH, SRT, SRP, SRC, H, HB: tl.constexpr, D: tl.constexpr, P: tl.constexpr, PB: tl.constexpr, RB: tl.constexpr):
    token = tl.program_id(0).to(tl.int64)
    heads = tl.program_id(1) * HB + tl.arange(0, HB)
    head_valid = (heads < H)[:, None]
    pair = tl.arange(0, PB)
    pair_valid = (pair < P)[None, :]
    mask = head_valid & pair_valid
    row = X + token * SXT + heads[:, None].to(tl.int64) * SXH
    a = tl.load(row + pair[None, :], mask=mask, other=0.0).to(tl.float32)
    b = tl.load(row + (P + pair)[None, :], mask=mask, other=0.0).to(tl.float32)
    squares = tl.sum(a * a, axis=1) + tl.sum(b * b, axis=1)
    if RB > 0:  # channels beyond the rotated ones are only normalised
        rest = tl.arange(0, RB)
        rest_mask = head_valid & (rest < D - 2 * P)[None, :]
        c = tl.load(row + (2 * P + rest)[None, :], mask=rest_mask, other=0.0).to(tl.float32)
        squares += tl.sum(c * c, axis=1)
    inv_rms = tl.rsqrt(squares / D + eps)[:, None]
    weight_a = tl.load(W + pair, mask=pair < P, other=0.0).to(tl.float32)[None, :]
    weight_b = tl.load(W + P + pair, mask=pair < P, other=0.0).to(tl.float32)[None, :]
    a = (a * inv_rms * weight_a).to(tl.bfloat16).to(tl.float32)
    b = (b * inv_rms * weight_b).to(tl.bfloat16).to(tl.float32)
    cosine = tl.load(R + token * SRT + pair * SRP, mask=pair < P, other=1.0).to(tl.float32)[None, :]
    sine = tl.load(R + token * SRT + pair * SRP + SRC, mask=pair < P, other=0.0).to(tl.float32)[None, :]
    rotated_a = ((a * cosine).to(tl.bfloat16).to(tl.float32) - b * sine).to(tl.bfloat16)
    rotated_b = ((b * cosine).to(tl.bfloat16).to(tl.float32) + a * sine).to(tl.bfloat16)
    tl.store(row + pair[None, :], rotated_a, mask=mask)
    tl.store(row + (P + pair)[None, :], rotated_b, mask=mask)
    if RB > 0:
        weight_c = tl.load(W + 2 * P + rest, mask=rest < D - 2 * P, other=0.0).to(tl.float32)[None, :]
        tl.store(row + (2 * P + rest)[None, :], (c * inv_rms * weight_c).to(tl.bfloat16), mask=rest_mask)


def supported_rope(rope, tokens, head_dim):
    """rope (1, tokens, 1, pairs, 2) bf16 holding (cos, sin), 2 * pairs <= head_dim."""
    return (rope.dtype is torch.bfloat16 and rope.dim() == 5 and rope.shape[0] == 1 and rope.shape[1] == tokens and rope.shape[2] == 1
            and rope.shape[4] == 2 and 0 < rope.shape[3] * 2 <= head_dim)


def supported(x, weight, rope):
    """x (1, tokens, heads, head_dim) bf16 with a contiguous head dimension, one bf16 weight per channel."""
    return (x.dtype is torch.bfloat16 and weight.dtype is torch.bfloat16 and x.is_cuda and weight.device == x.device and rope.device == x.device
            and x.dim() == 4 and x.shape[0] == 1 and x.stride(3) == 1 and weight.dim() == 1 and weight.numel() == x.shape[3]
            and weight.is_contiguous() and supported_rope(rope, x.shape[1], x.shape[3]))


def rms_norm_rope_(x, weight, rope, eps):
    """x <- rope(rms_norm(x) * weight), in place."""
    _, tokens, heads, head_dim = x.shape
    pairs = rope.shape[3]
    rest = head_dim - 2 * pairs
    _rms_rope_kernel[(tokens, triton.cdiv(heads, HEADS_PER_PROGRAM))](
        x, weight, rope, float(eps), x.stride(1), x.stride(2), rope.stride(1), rope.stride(3), rope.stride(4), heads,
        HB=HEADS_PER_PROGRAM, D=head_dim, P=pairs, PB=triton.next_power_of_2(pairs), RB=triton.next_power_of_2(rest) if rest else 0, num_warps=4)


def rms_rope_(q, k, q_weight, k_weight, rope, eps):
    rms_norm_rope_(q, q_weight, rope, eps)
    rms_norm_rope_(k, k_weight, rope, eps)

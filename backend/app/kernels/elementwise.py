# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Fused elementwise kernels for AMD (gfx11) Triton, extracted into Zethus from Wan2GP `rocm_elementwise.py` + `rocm_rms_rope.py`.

Each kernel does what the torch ops it replaces do, with their roundings, in one pass instead of several:

* `swiglu`: `F.silu(gate, inplace=True).mul_(value)` on the two halves of the fc1 output. The SiLU is torch's `x / (1 + exp(-x))` in fp32
  (the OCML `exp`, which is what torch's HIP kernel calls) rounded to bf16, then the product with the value half in fp32 rounded to bf16.
  Reading both halves and writing the product straight into the fc2 input takes 3 passes over (rows, ffn) instead of 5, and no in-place
  write into the strided halves of the fc1 output.
* `gated_residual_`: `branch.mul_(gate[row]).add_(hidden)` followed by `hidden.copy_(branch)` per segment (3 kernels, 7 passes over the
  activations) as one kernel: `hidden <- bf16(hidden + bf16(branch * gate))`, 3 passes.
* `rms_norm_rope_` / `rms_rope_`: the Q/K RMSNorm and the partial rotary embedding in one pass instead of five elementwise kernels per
  tensor. The norm is an fp32 `x * rsqrt(mean(x^2) + eps) * weight` rounded once to bf16 (what torch's bf16 RMSNorm does), the rotation
  rounds `x * cos` to bf16 and adds `x' * sin` (an exact product) in fp32 before the last rounding (`mul_` then `addcmul_`).

The elementwise pair is checked against the torch ops once per device before use (`ready`), bit-for-bit on the checked inputs.
"""
import os

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

BLOCK = 4096    # elements per program along a row; 4096 / 8 warps was the fastest of {1024..8192} x {4, 8} on both kernels (dev_elementwise_probe.py)
WARPS = 8
_checked = {}


# --------------------------------------------------------------- SwiGLU + gated residual (from rocm_elementwise.py)
@triton.jit
def _swiglu_kernel(E, O, F, SE, SO, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = col < F
    gate = tl.load(E + row * SE + col, mask=mask, other=0.0).to(tl.float32)
    value = tl.load(E + row * SE + F + col, mask=mask, other=0.0).to(tl.float32)
    silu = (gate / (1.0 + libdevice.exp(-gate))).to(tl.bfloat16).to(tl.float32)
    tl.store(O + row * SO + col, (silu * value).to(tl.bfloat16), mask=mask)


def swiglu(expanded, out):
    """out <- silu(expanded[:, :F]) * expanded[:, F:] for expanded (rows, 2F) and out (rows, F), bf16, last dimension contiguous."""
    rows, width = out.shape
    _swiglu_kernel[(rows, triton.cdiv(width, BLOCK))](expanded, out, width, expanded.stride(0), out.stride(0), BLOCK, num_warps=WARPS,
                                                      enable_fp_fusion=False)
    return out


@triton.jit
def _gated_residual_kernel(H, B, G, D, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = col < D
    branch = tl.load(B + row * D + col, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(G + col, mask=mask, other=0.0).to(tl.float32)
    hidden = tl.load(H + row * D + col, mask=mask, other=0.0).to(tl.float32)
    gated = (branch * gate).to(tl.bfloat16).to(tl.float32)
    tl.store(H + row * D + col, (hidden + gated).to(tl.bfloat16), mask=mask)


def gated_residual_(hidden, branch, gate, segments):
    """hidden[start:stop] <- hidden[start:stop] + branch[start:stop] * gate[row] for every (start, stop, row) segment; gate (rows, D), all bf16
    and contiguous. `branch` is only read."""
    width = hidden.shape[-1]
    for start, stop, row in segments:
        if stop > start:
            _gated_residual_kernel[(stop - start, triton.cdiv(width, BLOCK))](hidden[start:], branch[start:], gate[row], width, BLOCK,
                                                                             num_warps=WARPS, enable_fp_fusion=False)
    return hidden


def _probe(device):
    """Both kernels against the torch ops they replace, bit for bit, on inputs of the activations' scale. Synchronizes."""
    try:
        generator = torch.Generator(device=device).manual_seed(0)
        rows, ffn, width = 48, 1000, 520   # ragged against BLOCK on purpose
        expanded = (torch.randn(rows, 2 * ffn, device=device, generator=generator) * 4).to(torch.bfloat16)
        reference = expanded.clone()
        gate_half, value_half = reference.chunk(2, dim=-1)
        torch.nn.functional.silu(gate_half, inplace=True).mul_(value_half)
        out = torch.empty(rows, ffn, device=device, dtype=torch.bfloat16)
        swiglu(expanded, out)
        swiglu_ok = torch.equal(out.view(torch.int16), gate_half.contiguous().view(torch.int16))
        hidden = (torch.randn(rows, width, device=device, generator=generator) * 3).to(torch.bfloat16)
        branch = (torch.randn(rows, width, device=device, generator=generator) * 3).to(torch.bfloat16)
        gate = torch.randn(3, width, device=device, generator=generator).to(torch.bfloat16)
        segments = [(0, 20, 2), (20, 20, 0), (20, 48, 1)]
        expected, scratch = hidden.clone(), branch.clone()
        for start, stop, row in segments:
            scratch[start:stop].mul_(gate[row]).add_(expected[start:stop])
            expected[start:stop].copy_(scratch[start:stop])
        gated_residual_(hidden, branch, gate, segments)
        residual_ok = torch.equal(hidden.view(torch.int16), expected.view(torch.int16))
        torch.cuda.synchronize(device)
        return swiglu_ok, residual_ok
    except Exception as exc:
        if os.environ.get("ZETHUS_ROCM_DEBUG", os.environ.get("WGP_H3_ROCM_DEBUG")) == "1":
            print(f"[zethus.rocm] fast path declined: elementwise probe failed ({exc!r})")
        return False, False


def ready(device, kind):
    """True when `kind` ('swiglu' / 'gated_residual') reproduces the torch ops on this device (checked once; never while a graph is captured)."""
    status = _checked.get(device)
    if status is None:
        if torch.cuda.is_current_stream_capturing():
            return False
        status = _checked[device] = _probe(device)
    return status[0] if kind == "swiglu" else status[1]


# --------------------------------------------------------------- Fused RMSNorm + partial RoPE (from rocm_rms_rope.py)
# A head of D channels is laid out as [first half of the rotated channels (P), second half (P), the channels that are only normalised
# (D - 2P)]. One program handles one token and a group of heads: the (cos, sin) pairs of the token are read once for the whole group.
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

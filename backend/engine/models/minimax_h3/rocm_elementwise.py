# Copyright (c) 2026 the mmgp author - part of Zethus, Zethus Community License 2.0 (see LICENSE.txt)
"""Fused elementwise passes of the H3 block for AMD (gfx11) Triton: the MLP's SwiGLU and the gated residual.

Each kernel does what the torch ops it replaces do, with their roundings, in one pass instead of several:

* `swiglu`: `F.silu(gate, inplace=True).mul_(value)` on the two halves of the fc1 output. The SiLU is torch's `x / (1 + exp(-x))` in fp32
  (the OCML `exp`, which is what torch's HIP kernel calls) rounded to bf16, then the product with the value half in fp32 rounded to bf16.
  Reading both halves and writing the product straight into the fc2 input takes 3 passes over (rows, ffn) instead of 5, and no in-place
  write into the strided halves of the fc1 output.
* `gated_residual_`: `branch.mul_(gate[row]).add_(hidden)` followed by `hidden.copy_(branch)` per segment (3 kernels, 7 passes over the
  activations) as one kernel: `hidden <- bf16(hidden + bf16(branch * gate))`, 3 passes.

Both are checked against the torch ops once per device before they are used (`ready`), and bit-for-bit equal to them on the checked inputs.
"""
import os

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

BLOCK = 4096    # elements per program along a row; 4096 / 8 warps was the fastest of {1024..8192} x {4, 8} on both kernels (dev_elementwise_probe.py)
WARPS = 8
_checked = {}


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
        if os.environ.get("WGP_H3_ROCM_DEBUG") == "1":
            print(f"[H3][ROCm] fast path declined: elementwise probe failed ({exc!r})")
        return False, False


def ready(device, kind):
    """True when `kind` ('swiglu' / 'gated_residual') reproduces the torch ops on this device (checked once; never while a graph is captured)."""
    status = _checked.get(device)
    if status is None:
        if torch.cuda.is_current_stream_capturing():
            return False
        status = _checked[device] = _probe(device)
    return status[0] if kind == "swiglu" else status[1]

# Copyright (c) 2026 the mmgp author - part of Zethus, Zethus Community License 2.0 (see LICENSE.txt)
"""Single-pass row normalisations for 16-bit activations (Wan DiT q/k RMSNorm, cross-attention LayerNorm).

The PyTorch code these replace is a chain of memory-bound passes over multi-hundred-MB tensors:

* WanRMSNorm (in place): float32 copy of the rows, pow, mean, add, rsqrt, multiply back, multiply by the weight --
  ~10 kernels and ~1 GB of traffic per call for a 6,240 x 5,120 bf16 tensor (~1.1 ms on a 7900 XTX), three calls per block.
* WanLayerNorm with float32 affine weights: widening copy of x, float32 layer_norm, narrowing copy -- ~0.64 GB.

Each kernel here reads a row once, keeps it in registers, and writes the result once (128 MB -> ~0.2 ms). They keep the
rounding boundaries of the code they replace (float32 statistics; one 16-bit rounding where PyTorch rounded to 16 bit),
so results agree to the last 16-bit ulp except for rows whose float32 reduction order flips a rounding tie.
WGP_ROWNORM_KERNELS=0 opts out (WGP_ROWNORM_RMS=0 / WGP_ROWNORM_LN=0 switch one kernel off). Every gate failure returns a falsy
value and the caller runs the PyTorch code; first use on a device is checked once against that PyTorch code.

The first-use check draws its random inputs from a private generator: a probe that draws from the global CUDA generator shifts
the random stream the rest of the generation consumes and changes the decoded video (measured: ~35 dB PSNR against a run
without the probe, instead of bit-identical output), whatever the kernels compute.
"""
import os

import torch
import triton
import triton.language as tl

from shared.kernels import kernel_policy, libdevice_rn as libdevice

ENABLED = os.environ.get("WGP_ROWNORM_KERNELS", "1") == "1"
_RMS_ENABLED = os.environ.get("WGP_ROWNORM_RMS", "1") == "1"   # per-kernel switches (attribution): the q/k RMSNorm and the LayerNorm
_LN_ENABLED = os.environ.get("WGP_ROWNORM_LN", "1") == "1"
_MAX_WIDTH = 16384


@triton.jit
def _rmsnorm_inplace(X, W, EPS, C: tl.constexpr, BLOCK_C: tl.constexpr):
    # one program per row of a contiguous [rows, C] tensor: x * rsqrt(mean(x^2) + eps) rounded to 16 bit, then * weight rounded again
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_C)
    mask = cols < C
    ptr = X + row * C + cols
    x = tl.load(ptr, mask, 0.0)
    xf = x.to(tl.float32)
    rstd = libdevice.rsqrt(tl.sum(xf * xf, 0) * (1.0 / C) + EPS)  # torch.mean scales the sum by float32(1 / C), it does not divide
    y = (xf * rstd).to(x.dtype).to(tl.float32)
    w = tl.load(W + cols, mask, 0.0).to(tl.float32)
    tl.store(ptr, (y * w).to(x.dtype), mask)


@triton.jit
def _layernorm_affine(X, W, B, Y, EPS, C: tl.constexpr, BLOCK_C: tl.constexpr, HAS_BIAS: tl.constexpr):
    # one program per row: float32 layer norm with affine weights, a single rounding to the activation dtype
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_C)
    mask = cols < C
    x = tl.load(X + row * C + cols, mask, 0.0)
    xf = x.to(tl.float32)
    mean = tl.sum(xf, 0) * (1.0 / C)
    xc = tl.where(mask, xf - mean, 0.0)
    rstd = libdevice.rsqrt(tl.sum(xc * xc, 0) * (1.0 / C) + EPS)
    w = tl.load(W + cols, mask, 0.0).to(tl.float32)
    t = rstd * xc
    if HAS_BIAS:  # the evaluation order of PyTorch's layer-norm kernel: gamma * (rstd * (x - mean)) + beta, the last step one fma
        y = tl.fma(w, t, tl.load(B + cols, mask, 0.0).to(tl.float32))
    else:
        y = w * t
    tl.store(Y + row * C + cols, y.to(x.dtype), mask)


def _launch_config(c):
    block = triton.next_power_of_2(c)
    return block, (16 if block >= 8192 else 8 if block >= 2048 else 4)


def _gate(x, weight):
    if not ENABLED or not kernel_policy.allow_approximate():
        return False
    if (torch.is_grad_enabled() or torch.compiler.is_compiling() or not x.is_cuda
            or x.dtype not in (torch.bfloat16, torch.float16) or not x.is_contiguous()
            or x.ndim < 2 or x.shape[-1] > _MAX_WIDTH or x.numel() == 0):
        return False
    return (weight is not None and weight.is_cuda and weight.device == x.device and weight.ndim == 1
            and weight.shape[0] == x.shape[-1] and weight.dtype in (torch.float32, torch.bfloat16, torch.float16)
            and weight.is_contiguous())


def _torch_rmsnorm_(x, weight, eps):
    """The in-place chain of WanRMSNorm.forward (without its row blocking, which only bounds scratch memory)."""
    rows = x.view(-1, x.shape[-1])
    y = rows.float()
    y.pow_(2)
    y = y.mean(dim=-1, keepdim=True)
    y += eps
    y.rsqrt_()
    rows *= y
    x *= weight
    return x


def _run_probe(device):
    """First use: both kernels versus the PyTorch chains they replace, in both 16-bit dtypes, with float32 and 16-bit weights."""
    try:
        gen = torch.Generator(device=device)  # a private generator: the probe must not advance the global RNG stream of the caller
        gen.manual_seed(20240607)
        for dtype in (torch.bfloat16, torch.float16):
            for wdtype in (torch.float32, dtype):
                width = 1280  # not a power of two: exercises the masked tail
                x = (torch.randn((6, width), dtype=torch.float32, device=device, generator=gen) * 3).to(dtype)
                w = (torch.rand(width, dtype=torch.float32, device=device, generator=gen) + 0.5).to(wdtype)
                reference = _torch_rmsnorm_(x.clone(), w, 1e-6)
                out = x.clone()
                block, warps = _launch_config(width)
                _rmsnorm_inplace[(6,)](out, w, 1e-6, width, block, num_warps=warps)
                bias = torch.randn(width, dtype=torch.float32, device=device, generator=gen).to(wdtype)
                ln_ref = torch.nn.functional.layer_norm(x.to(wdtype), (width,), w, bias, 1e-6).to(dtype)
                ln = torch.empty_like(x)
                _layernorm_affine[(6,)](x, w, bias, ln, 1e-6, width, block, True, num_warps=warps)
                torch.cuda.synchronize(device)
                if not (torch.allclose(out.float(), reference.float(), rtol=2e-2, atol=2e-2)
                        and torch.allclose(ln.float(), ln_ref.float(), rtol=2e-2, atol=2e-2)
                        and bool(torch.isfinite(out).all()) and bool(torch.isfinite(ln).all())):
                    return False
        return True
    except Exception:
        return False


_probed = {}


def _ready(device):
    state = _probed.get(device)
    if state is None:
        if torch.cuda.is_current_stream_capturing():
            return False  # a probe synchronizes: not probed yet, not failed either; the next eager call probes
        state = _probed[device] = _run_probe(device)
    return state


# Call counters (reported by WGP_BLOCK_PROFILE=1): which paths a generation really took.
stats = {"rmsnorm_fused": 0, "rmsnorm_declined": 0, "layernorm_fused": 0, "layernorm_declined": 0}


def rmsnorm_(x, weight, eps):
    """In-place RMSNorm over the last dim: True when the fused kernel ran, False when the caller must run the PyTorch chain."""
    if not _RMS_ENABLED or not _gate(x, weight) or not _ready(x.device):
        stats["rmsnorm_declined"] += 1
        return False
    c = x.shape[-1]
    block, warps = _launch_config(c)
    _rmsnorm_inplace[(x.numel() // c,)](x, weight, eps, c, block, num_warps=warps)
    stats["rmsnorm_fused"] += 1
    return True


def layernorm_affine(x, weight, bias, eps):
    """LayerNorm(x) * weight + bias in float32, rounded once to x's dtype, out of place; None when the caller must fall back."""
    if not _LN_ENABLED or not _gate(x, weight) or weight.dtype not in (torch.float32, x.dtype):
        stats["layernorm_declined"] += 1
        stats["layernorm_decline_reason"] = (f"x={tuple(x.shape)} {x.dtype} contiguous={x.is_contiguous()} cuda={x.is_cuda} "
                                             f"weight={tuple(weight.shape) if weight is not None else None} {weight.dtype if weight is not None else None} "
                                             f"grad={torch.is_grad_enabled()} policy={kernel_policy.allow_approximate()} enabled={ENABLED}")
        return None  # (PyTorch would first round x to a different 16-bit format for the other pairings)
    if bias is not None and not (bias.is_cuda and bias.device == x.device and bias.shape == weight.shape and bias.is_contiguous()):
        stats["layernorm_declined"] += 1
        return None
    if not _ready(x.device):
        stats["layernorm_declined"] += 1
        return None
    c = x.shape[-1]
    block, warps = _launch_config(c)
    out = torch.empty_like(x)
    _layernorm_affine[(x.numel() // c,)](x, weight, bias if bias is not None else weight, out, eps, c, block,
                                         bias is not None, num_warps=warps)
    stats["layernorm_fused"] += 1
    return out

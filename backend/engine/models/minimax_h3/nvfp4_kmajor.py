# Copyright (c) 2026 the mmgp author - part of Zethus, Zethus Community License 2.0 (see LICENSE.txt)
"""NVFP4 dequantisation straight into the K-major (in_features, out_features) layout, for the H3 block Linears on ROCm.

rocBLAS runs `x @ Wt` with Wt (in, out) contiguous at 83-93 TFLOP/s on the H3 shapes of this GPU, but F.linear's `x @ W^T` on the same data
(W (out, in), the "TN" product) at 64-78. The weight is dequantised on every call (shared/qtypes/nvfp4.py, one Triton launch per Linear),
so producing it already transposed costs the same traffic as the plain dequantisation, while transposing the result afterwards is a second
pass over it that torch implements at a fraction of the memory bandwidth (1.5 s per H3 forward).

Each program decodes one (BM rows of W) x (BK input features) tile and stores it transposed, so both the nibble loads (along in_features)
and the stores (along out_features) are contiguous. The per-element arithmetic is that of `_nvfp4_dequant_kernel` (FP4 LUT, E4M3 block
scale from the 128x4-swizzled scale tensor, global alpha / input scale, the same casts to the output dtype in the same order), so the result
is bit-identical to `weight.dequantize().t()`; `_probe()` checks that once per device and otherwise the caller keeps the plain path.

`exact=True` is the other arithmetic the repo has for the same weight: the unrounded fp32 per-tensor factor of the PyTorch reference chain and
of the W4A16 kernel. `_nvfp4_dequant_kernel` rounds alpha / input scale to the output dtype first, which moves every weight of a tensor by
the same relative amount (up to 0.4%; 0.15% on average for the Eros q/k/v tensors, with a different sign from block to block); that is
not noise, and the 20-step generation does not average it out (final-latent cosine 0.94 against the W4A16 result). Callers that replace
the W4A16 kernel with this layout ask for exact=True.

Provenance: written for this repo from the decode rules of the NVFP4 format as already implemented in shared/qtypes/nvfp4.py.
"""
import os

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = None

_ENABLED = os.environ.get("WGP_H3_NVFP4_KMAJOR", "1") == "1"
# (BM, BK, num_warps): tuned on gfx1100 with dev_kmajor_probe.py; WGP_H3_KMAJOR_CFG="BM,BK,warps" overrides
_CONFIG = tuple(int(v) for v in os.environ.get("WGP_H3_KMAJOR_CFG", "64,64,4").split(","))
_probes = {}

if triton is not None:

    @triton.jit
    def _dequant_kmajor_kernel(W, SC, LUT, ALPHA, IGS, Y, M, K, KB, KT, LD,
                               TC: tl.constexpr, EXACT: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr):
        m = (tl.program_id(0) * BM + tl.arange(0, BM))[:, None]
        k = (tl.program_id(1) * BK + tl.arange(0, BK))[None, :]
        mask = (m < M) & (k < K)
        byte = tl.load(W + m.to(tl.int64) * KB + (k // 2), mask, 0).to(tl.int32)
        lo = byte & 0xF
        hi = (byte >> 4) & 0xF
        # tensorcore packed weights swap the two nibbles of each byte before the LUT
        if TC:
            nib = tl.where((k & 1) == 0, hi, lo)
        else:
            nib = tl.where((k & 1) == 0, lo, hi)
        v = tl.load(LUT + nib, mask, 0.0)
        # E4M3FN block scale stored in 128x4 swizzle tiles: flat offset of the scale of (row m, 16-wide block k // 16)
        j = k // 16
        sidx = (((m // 128) * KT + (j // 4)) * 32 + (m % 32)) * 16 + ((m % 128) // 32) * 4 + (j % 4)
        sb = tl.load(SC + sidx, mask, 0).to(tl.int32)
        e = (sb >> 3) & 0xF
        man = (sb & 0x7).to(tl.float32)
        pow2 = ((e - 7 + 127) << 23).to(tl.float32, bitcast=True)
        s = tl.where(e == 0, man * 0.001953125, (1.0 + man * 0.125) * pow2)
        s = tl.where((e == 15) & (sb & 7) == 7, float("nan"), s)
        s = tl.where((sb >> 7) != 0, -s, s)
        es = s.to(Y.dtype.element_ty).to(tl.float32)  # the scale is rounded to the output dtype once
        a = tl.load(ALPHA).to(tl.float32)
        if EXACT:
            # the per-tensor factor stays an unrounded fp32 number, as in `_dequantize_nvfp4_weight_torch` and the W4A16 kernel (`_factor`):
            # (value * block scale) * factor is rounded to the output dtype once, at the store
            if TC:
                sf = a
            else:
                sf = a * tl.load(IGS).to(tl.float32)
        else:
            a = a.to(Y.dtype.element_ty).to(tl.float32)
            if TC:
                sf = a
            else:
                g = tl.load(IGS).to(tl.float32).to(Y.dtype.element_ty).to(tl.float32)
                sf = (a * g).to(Y.dtype.element_ty).to(tl.float32)
        out = (v * es).to(Y.dtype.element_ty).to(tl.float32)
        tl.store(Y + k.to(tl.int64) * LD + m, out * sf, mask)


if triton is not None:

    @triton.jit
    def _transpose_kernel(X, Y, M, N, BM: tl.constexpr, BN: tl.constexpr):
        m = (tl.program_id(0) * BM + tl.arange(0, BM))[:, None]
        n = (tl.program_id(1) * BN + tl.arange(0, BN))[None, :]
        mask = (m < M) & (n < N)
        tl.store(Y + n.to(tl.int64) * M + m, tl.load(X + m.to(tl.int64) * N + n, mask), mask)


def transpose_2d(weight, config=(128, 128, 8)):
    """weight.t().contiguous() for a contiguous 2-D 16-bit tensor, at memory speed (torch's transpose copy runs at ~3% of it here)."""
    m, n = weight.shape
    out = torch.empty((n, m), dtype=weight.dtype, device=weight.device)
    block_m, block_n, warps = config
    _transpose_kernel[(triton.cdiv(m, block_m), triton.cdiv(n, block_n))](weight, out, m, n, block_m, block_n, num_warps=warps)
    return out


def _launch(weight_u8, weight_scale, input_global_scale, alpha, dtype, layout_is_tensorcore, config=None, exact=False, out=None):
    """The (in, out) weight. `out`: a caller-owned (k, m) tensor of `dtype` with unit column stride (a persistent scratch buffer, or a column
    block of a wider one) that the kernel fills instead of a fresh allocation; its row stride is whatever it is."""
    from shared.qtypes.nvfp4 import _get_fp4_lut
    m, k_bytes = weight_u8.shape
    k = k_bytes * 2
    if out is None:
        out = torch.empty((k, m), dtype=dtype, device=weight_u8.device)
    block_m, block_k, warps = config or _CONFIG
    lut = _get_fp4_lut(weight_u8.device, torch.float32)
    grid = (triton.cdiv(m, block_m), triton.cdiv(k, block_k))
    _dequant_kmajor_kernel[grid](weight_u8, weight_scale.view(torch.uint8), lut, alpha, input_global_scale, out,
                                 m, k, k_bytes, (k + 63) // 64, out.stride(0), layout_is_tensorcore, exact, block_m, block_k, num_warps=warps)
    return out


def _probe(device, exact=False):
    """Exact comparison on both packing layouts, once per device and mode (False: keep the plain path). The default mode is compared with
    the reference Triton kernel (`_nvfp4_dequant_launch`, per-tensor factors rounded to bf16 first); the exact mode with the PyTorch chain
    (`_dequantize_nvfp4_weight_torch`, unrounded fp32 factor). The factors are not bf16-representable, so the two modes cannot be confused."""
    key = (device, exact)
    ok = _probes.get(key)
    if ok is not None:
        return ok
    if torch.cuda.is_current_stream_capturing():
        return False
    try:
        from shared.qtypes import nvfp4
        ok = True
        for layout in (nvfp4._NVFP4_LAYOUT_LEGACY, nvfp4._NVFP4_LAYOUT_TENSORCORE):
            m, k = 200, 192
            weight_u8 = torch.randint(0, 256, (m, k // 2), dtype=torch.uint8, device=device)
            scale = torch.randn((((m + 127) // 128) * 128, ((k + 63) // 64) * 4), dtype=torch.float32, device=device).to(torch.float8_e4m3fn)
            alpha = torch.tensor(0.37215, dtype=torch.float32, device=device)
            igs = torch.tensor(0.28731, dtype=torch.float32, device=device)
            if exact:
                reference = nvfp4._dequantize_nvfp4_weight_torch(weight_u8, scale, igs, alpha, torch.bfloat16, device, 16, layout)
            else:
                reference = nvfp4._nvfp4_dequant_launch(weight_u8, scale, igs, alpha, torch.bfloat16, layout)
            mine = _launch(weight_u8, scale, igs, alpha, torch.bfloat16, layout == nvfp4._NVFP4_LAYOUT_TENSORCORE, exact=exact)
            torch.cuda.synchronize(device)
            expected = reference.t().contiguous()
            # the PyTorch chain and the kernels disagree on the sign of a zero (-0.0 FP4 code times a negative scale): equal as numbers, which is
            # all a product needs; the default mode is compared bit for bit with the kernel it copies
            same = torch.equal(mine, expected) if exact else torch.equal(mine.view(torch.int16), expected.view(torch.int16))
            if not same:
                ok = False
                break
    except Exception:
        ok = False
    _probes[key] = ok
    return ok


def dequantize_kmajor(weight, dtype, device, exact=False, out=None):
    """`weight.dequantize(dtype=dtype, device=device).t().contiguous()` for an NVFP4WeightTensor, or None when the fused kernel does not
    apply (the caller then takes the plain route). `out`: write into this (in, out) tensor of `dtype` (unit column stride) instead of a
    new one; a shape or dtype that is not the weight's makes the caller's buffer unusable, which is reported as None as well.

    exact=True returns the weight as the W4A16 kernel (shared/kernels/nvfp4_w4a16_triton.py) and the PyTorch reference chain build it, i.e.
    (value * block scale) * the unrounded fp32 per-tensor factor, rounded to `dtype` once. The default mode is the arithmetic of
    `_nvfp4_dequant_kernel`, which first rounds the factors to `dtype`: up to 2^-8 apart per tensor, one common sign for all of its weights."""
    if not _ENABLED or triton is None or dtype is not torch.bfloat16 or device.type != "cuda":
        return None
    from shared.qtypes import nvfp4
    if not nvfp4._NVFP4_TRITON_DEQUANT:
        return None
    data, scale, alpha, igs = weight._data, weight._scale, weight._alpha, weight._input_global_scale
    if (weight._block_size != 16 or data.device != device or scale.device != device or alpha.device != device or igs.device != device
            or data.dtype != torch.uint8 or not data.is_contiguous() or scale.dtype != torch.float8_e4m3fn or not scale.is_contiguous()
            or alpha.numel() != 1 or igs.numel() != 1):
        return None
    m, k_bytes = data.shape
    k = k_bytes * 2
    if k % 16 != 0 or scale.numel() != ((scale.shape[0] + 127) // 128) * ((k + 63) // 64) * 512:
        return None
    if out is not None and (out.dtype is not dtype or out.device != device or tuple(out.shape) != (k, m) or out.stride(1) != 1):
        return None
    if not nvfp4._nvfp4_dequant_ok(device) or not _probe(device, exact):
        return None
    return _launch(data, scale, igs, alpha, dtype, weight._layout == nvfp4._NVFP4_LAYOUT_TENSORCORE, exact=exact, out=out)

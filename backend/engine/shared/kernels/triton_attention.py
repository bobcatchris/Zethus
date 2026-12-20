# Copyright (c) 2026 the mmgp author - part of Zethus, Zethus Community License 2.0 (see LICENSE.txt)
"""A from-scratch Triton flash attention (online softmax, 16-bit tensor cores) for AMD RDNA3.

Why this exists
---------------
The SageAttention path quantizes q and k to int8 and multiplies them with `tl.dot`. On gfx11
(RX 7900 XTX / gfx1100) that product measures ~20 TFLOP/s at the shapes this pipeline actually
runs, while a 16-bit `tl.dot` reaches ~55 TFLOP/s on the same card. Measured kernel-only through
this module on the real production shape (1, 6240, 40, 128) and the benchmark shape
(1, 24960, 40, 128), bf16:

    sage (int8, before this kernel)       39.7 ms at 6240
    sdpa (CK mem-efficient)               37.1 ms at 6240
    this kernel                           14.1 ms at 6240  (56.6 TFLOP/s)
    this kernel                          232.9 ms at 24960 (54.8 TFLOP/s, waves_per_eu=4)
    aiter flash wheel                    211.0 ms at 24960 (60.5 TFLOP/s)

Dropping the int8 quantization in favour of a dense 16-bit product is both faster (the int8 pass
was emulated) and more accurate (no quantization error: measured max relative error vs the SDPA
reference 2.4e-3 at 6240 and 3.4e-3 at 24960).

Provenance
----------
Nothing here is derived from SageAttention, FlashAttention, xformers, FLA or the vendor bundles
under shared/vendor/. It is the textbook online-softmax flash loop (Dao 2023, "FlashAttention-2")
written directly against Triton primitives: one program per (query block, batch*head), K/V
streamed in BLOCK_N tiles, running max/sum rescaling, exp2 instead of exp, and a single fp32
accumulator divided by the running sum at the end.

Two things that matter for the shape this actually runs at
----------------------------------------------------------
* 6240 = 32 * 195, so no power-of-two BLOCK_N divides it. A single `EVEN_N` constexpr for the
  whole loop therefore forced a mask and a `tl.where` onto *every* K/V tile. The loop is now
  split: an unmasked main loop over the full tiles, then one masked tail tile.
* The softmax scale is applied to the fp32 score tile instead of to q. Folding it into q (in
  fp32, then rounding back to bf16) costs a full 2^-9 ulp on every element that feeds the score,
  which measured as the dominant error term, and kept an extra 16 KB of fp32 registers live.
  Applying it to the score tile is one multiply and keeps q bit-exact (max rel. error vs SDPA
  at 6240: 3.4e-3 -> 2.35e-3).

Layout
------
q, k, v are (batch, tokens, heads, head_dim) with the last dim contiguous - the layout
`pay_attention` produces. Strides are passed explicitly so a head-slice view works too. Grouped
query attention (fewer k/v heads than q heads) is not handled here; callers expand it first.
"""
import os

import torch
import triton
import triton.language as tl

try:  # optional from-scratch HIP/WMMA kernel (head_dim 128, bf16): tried first, this Triton kernel is its fallback
    from . import hip_flash as _hip_flash
except Exception:
    _hip_flash = None

# head dims that are a power of two (tl.arange needs one) and that the tensor cores take
SUPPORTED_HEAD_DIMS = (32, 64, 128)

# (BLOCK_M, BLOCK_N, num_warps, num_stages, waves_per_eu) per role, tuned on gfx1100 by sweeping the
# real shapes (_diag/sweep_attn2.py, _diag/sweep_attn3.py). The optimum is shape-dependent:
#   * short q (the 6240-token production denoise shape) wants 64x64 with 4 warps, no occupancy cap
#     (56.6 TFLOP/s);
#   * long q (24960 tokens) is occupancy-bound, so waves_per_eu=4 caps VGPRs to 128/thread and fits a
#     second wave per SIMD: 128x32/8 warps measures 232.9 ms against 285.5 ms uncapped (+22.6%);
#   * cross-attention (512 keys) has only a handful of K/V tiles, so a narrow 64x32 query tile with
#     4 warps amortises the prologue best: 5.23 ms vs 5.87 ms at 24960, and 40.0 TFLOP/s at 6240.
# Overridable with WGP_TRITON_ATTN_CFG="BM,BN,warps,stages[,waves[,hint]]" for experiments.
_SMALL_SEQ = 8192
_CROSS_SEQ = 1024
_CONFIGS = {
    128: ((64, 64, 4, 1, 0), (128, 32, 8, 1, 4), (64, 32, 4, 1, 0)),
    64: ((64, 64, 4, 1, 0), (128, 32, 8, 1, 4), (64, 32, 4, 1, 0)),
    32: ((64, 64, 4, 1, 0), (128, 32, 8, 1, 4), (64, 32, 4, 1, 0)),
}

_ENABLED = os.environ.get("WGP_TRITON_ATTN", "1") == "1"
# gfx11: lower tl.trans(k) to an in-thread register transpose instead of an LDS round trip. The
# backend gates this to gfx942 by default, but it is the same permutation (max rel. error vs SDPA
# unchanged at 3.38e-3, 0 NaN/Inf) and measures 235.1 -> 221.1 ms at the 24960 benchmark shape.
# It is scoped to this kernel's compilation: the knob re-lowers every Triton kernel built while it
# is set, and the VAE's conv3d Triton path also transposes a dot operand. Set it to "0" to opt out.
_TRANSPOSE_ENV = "TRITON_HIP_USE_IN_THREAD_TRANSPOSE"
# AMD codegen knobs: see _config(). 0/"" mean "leave to the compiler".
_WAVES = int(os.environ.get("WGP_TRITON_ATTN_WAVES", "0") or 0)
_HINT = os.environ.get("WGP_TRITON_ATTN_HINT", "")
_reported = False
# constexpr sets already compiled in this process: a launch that is not in here would JIT-compile,
# which is illegal inside a CUDA graph capture, so `attention` declines until an eager call has done it
_COMPILED = set()


def available():
    return _ENABLED


@triton.jit
def _tile(q, k_base, v_base, start_n, offs_n, offs_d, sk_m, sv_m, acc, l_i, m_i, qk_scale,
          MASKED: tl.constexpr, BLOCK_N: tl.constexpr, D: tl.constexpr, Sk):
    """One K/V tile of the online-softmax loop, updating the running max, sum and accumulator."""
    cols = start_n + offs_n
    if MASKED:
        n_mask = cols < Sk
        k = tl.load(k_base + cols[:, None] * sk_m + offs_d[None, :], mask=n_mask[:, None], other=0.0)
        v = tl.load(v_base + cols[:, None] * sv_m + offs_d[None, :], mask=n_mask[:, None], other=0.0)
    else:
        k = tl.load(k_base + cols[:, None] * sk_m + offs_d[None, :])
        v = tl.load(v_base + cols[:, None] * sv_m + offs_d[None, :])
    # The softmax scale is applied to the fp32 score tile, not to q: scaling q in fp32 and
    # rounding it back to bf16 costs a full 2^-9 ulp of the *input* to every score (the
    # dominant error term of this kernel) plus a 16 KB register round trip. One multiply on
    # the score tile is cheaper and keeps q bit-exact.
    qk = tl.dot(q, tl.trans(k)) * qk_scale
    if MASKED:
        qk = tl.where(n_mask[None, :], qk, float("-inf"))
    m_new = tl.maximum(m_i, tl.max(qk, 1))
    alpha = tl.exp2(m_i - m_new)
    p = tl.exp2(qk - m_new[:, None])
    l_i = l_i * alpha + tl.sum(p, 1)
    # The rescaled accumulator goes in as tl.dot's C operand instead of a separate elementwise add.
    acc = tl.dot(p.to(v.dtype), v, acc * alpha[:, None])
    return acc, l_i, m_new


@triton.jit
def _attn_fwd(
    Q, K, V, Out,
    S, Sk, H,
    sq_b, sq_m, sq_h,
    sk_b, sk_m, sk_h,
    sv_b, sv_m, sv_h,
    so_b, so_m, so_h,
    qk_scale,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    D: tl.constexpr, EVEN_M: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh - b * H

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)
    m_mask = offs_m < S

    q_ptrs = Q + b * sq_b + h * sq_h + offs_m[:, None] * sq_m + offs_d[None, :]
    if EVEN_M:
        q = tl.load(q_ptrs)
    else:
        q = tl.load(q_ptrs, mask=m_mask[:, None], other=0.0)

    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)

    k_base = K + b * sk_b + h * sk_h
    v_base = V + b * sv_b + h * sv_h

    # full tiles unmasked, then at most one masked tail tile (6240 is not a power-of-two multiple)
    n_full = Sk - (Sk % BLOCK_N)
    for start_n in range(0, n_full, BLOCK_N):
        acc, l_i, m_i = _tile(q, k_base, v_base, start_n, offs_n, offs_d, sk_m, sv_m,
                              acc, l_i, m_i, qk_scale, False, BLOCK_N, D, Sk)
    if n_full < Sk:
        acc, l_i, m_i = _tile(q, k_base, v_base, n_full, offs_n, offs_d, sk_m, sv_m,
                              acc, l_i, m_i, qk_scale, True, BLOCK_N, D, Sk)

    acc = acc / l_i[:, None]

    o_ptrs = Out + b * so_b + h * so_h + offs_m[:, None] * so_m + offs_d[None, :]
    if EVEN_M:
        tl.store(o_ptrs, acc.to(Out.dtype.element_ty))
    else:
        tl.store(o_ptrs, acc.to(Out.dtype.element_ty), mask=m_mask[:, None])


def _config(head_dim, seq_q, seq_k):
    """(BLOCK_M, BLOCK_N, num_warps, num_stages, waves_per_eu, schedule_hint) for this launch.

    WGP_TRITON_ATTN_CFG="BM,BN,warps,stages[,waves[,hint]]" overrides everything, for sweeps and
    for experiments on a card where the table below is not the measured optimum."""
    override = os.environ.get("WGP_TRITON_ATTN_CFG", "")
    if override:
        try:
            fields = override.split(",")
            block_m, block_n, warps, stages = (int(x) for x in fields[:4])
            waves = int(fields[4]) if len(fields) > 4 and fields[4] else 0
            hint = fields[5] if len(fields) > 5 else ""
            return block_m, block_n, warps, stages, waves, hint
        except Exception:
            pass
    small, large, cross = _CONFIGS[head_dim]
    if seq_k <= _CROSS_SEQ:
        block_m, block_n, warps, stages, waves = cross
    else:
        block_m, block_n, warps, stages, waves = small if seq_q <= _SMALL_SEQ else large
    return block_m, block_n, warps, stages, (_WAVES or waves), _HINT


def attention(qkv_list, recycle_q=False, out=None):
    """Flash attention of q, k, v (batch, tokens, heads, head_dim). Returns None when the shapes or the
    dtypes are outside what this kernel handles, so the caller can run its own path.

    recycle_q writes the result over q (safe: a program only ever stores the rows it has already read)."""
    global _reported
    if not _ENABLED:
        return None
    try:
        q, k, v = qkv_list[0], qkv_list[1], qkv_list[2]
    except (IndexError, TypeError):
        return None
    if q is None or k is None or v is None:
        return None
    if q.ndim != 4 or q.shape[-1] not in SUPPORTED_HEAD_DIMS:
        return None
    if not (q.is_cuda and k.is_cuda and v.is_cuda):
        return None
    # One device for all three: a mixed-device call would read across the bus or fault.
    if q.device != k.device or q.device != v.device:
        return None
    if k.shape[-1] != q.shape[-1] or v.shape[-1] != q.shape[-1]:
        return None  # D is used to index k and v as well, so all three must agree
    if q.dtype not in (torch.bfloat16, torch.float16) or v.dtype != q.dtype or k.dtype != q.dtype:
        return None
    if q.shape[0] != k.shape[0] or q.shape[0] != v.shape[0]:
        return None
    if q.shape[2] != k.shape[2] or q.shape[2] != v.shape[2]:
        return None
    if k.shape[1] != v.shape[1]:
        return None
    if q.stride(-1) != 1 or k.stride(-1) != 1 or v.stride(-1) != 1:
        return None

    batch, seq_q, heads, head_dim = q.shape
    seq_k = k.shape[1]
    if seq_q == 0 or seq_k == 0:
        return None

    block_m, block_n, warps, stages, waves, hint = _config(head_dim, seq_q, seq_k)
    # A Triton launch compiles on first use, which would abort a graph capture. Key the guard on the
    # exact constexpr set rather than on "some shape has compiled": a second head_dim, or the shorter
    # cross-attention loop, is a different kernel and would otherwise compile inside the capture.
    compiled_key = (head_dim, block_m, block_n, warps, stages, waves, hint, seq_q % block_m == 0)
    if torch.cuda.is_current_stream_capturing() and compiled_key not in _COMPILED:
        return None

    if out is None:
        out = q if recycle_q else torch.empty_like(q)
    if out.shape != q.shape or out.dtype != q.dtype or out.stride(-1) != 1:
        return None
    if out.data_ptr() == k.data_ptr() or out.data_ptr() == v.data_ptr():
        return None  # writing over k or v would corrupt the tiles still being read

    if head_dim == 128 and _hip_flash is not None and _hip_flash.attention(q, k, v, out):
        return out

    grid = (triton.cdiv(seq_q, block_m), batch * heads)
    launch_options = {}
    if waves:
        # AMD VGPR budget: waves_per_eu caps the registers per thread (512/waves on gfx11), which is
        # what decides whether a second CTA fits per SIMD. 0 leaves it to LLVM.
        launch_options["waves_per_eu"] = waves
    if hint:
        # "attention" enables the backend's IGLS/sched.barrier + spill-sinking schedule.
        launch_options["schedule_hint"] = hint
    # Compile this kernel with the gfx11 in-thread transpose, then restore the ambient value: the
    # knob is process-wide at compile time and other Triton users (VAE conv3d) must keep stock codegen.
    scoped_transpose = compiled_key not in _COMPILED and os.environ.get(_TRANSPOSE_ENV) != "0"
    previous_transpose = os.environ.get(_TRANSPOSE_ENV) if scoped_transpose else None
    if scoped_transpose:
        os.environ[_TRANSPOSE_ENV] = "1"
    try:
        _attn_fwd[grid](
            q, k, v, out,
            seq_q, seq_k, heads,
            q.stride(0), q.stride(1), q.stride(2),
            k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
            1.4426950408889634 / (head_dim ** 0.5),   # softmax scale, base-2 exponent
            BLOCK_M=block_m, BLOCK_N=block_n, D=head_dim,
            EVEN_M=(seq_q % block_m == 0),
            num_warps=warps, num_stages=stages,
            **launch_options,
        )
    finally:
        if scoped_transpose:
            if previous_transpose is None:
                os.environ.pop(_TRANSPOSE_ENV, None)
            else:
                os.environ[_TRANSPOSE_ENV] = previous_transpose
    _COMPILED.add(compiled_key)
    if not _reported:
        print(f"[Triton] bf16 flash attention is being used (head_dim {head_dim}, "
              f"{block_m}x{block_n}, {warps} warps, waves {waves or 'auto'}, hint {hint or 'none'}).")
        _reported = True
    return out

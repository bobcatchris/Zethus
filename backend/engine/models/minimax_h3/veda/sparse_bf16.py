# Copyright (c) 2026 the mmgp author - part of Zethus, Zethus Community License 2.0 (see LICENSE.txt)
"""Veda block-sparse attention in bf16, written for AMD RDNA3 (gfx11) Triton.

`sparse_int8.attend` quantises Q and K to INT8 and runs `tl.dot` on INT8 operands, which RDNA3 has no fast path for from Triton (the dot
is emulated at ~20 TFLOP/s), so on a gfx11 GPU most of a Veda layer goes to a kernel that is slower than dense flash attention. This
kernel keeps the same selection (the compact per-(head, query tile) lists of 128-token key tiles that `preprocess.indices` builds) and
computes it with bf16 operands on the WMMA path, fp32 scores and accumulation and a bf16 probability matrix, the numerics of the dense
bf16 flash kernels (`shared/kernels/triton_attention.py`, `hip_flash.py`). It reads no quantised copies, so the quantise passes go too.

Written from scratch around the layout `preprocess` produces: Q, K, V and the output are (slots, heads, 128) bf16, `slots` a whole number of
128-token tiles whose real rows are a prefix of each tile (the rest zeros); key tiles that are entirely padding are skipped, a partially
padded one is masked to -inf. Programs are issued last query tile first: the text/audio tiles at the end attend to every tile, so
starting them first keeps the long programs out of the tail of the launch.
"""
import os

import torch
import triton
import triton.language as tl

TILE = 128
LOG2E = 1.4426950408889634
# (BLOCK_M, BLOCK_N, num_warps, num_stages, waves_per_eu): overridable with WGP_H3_VEDA_CFG="BM,BN,warps,stages[,waves]" for sweeps
_DEFAULT = (128, 32, 8, 1, 4)   # dev_veda_probe.py sweep on gfx1100: 3.5 ms per 8 heads at the 15,360-slot H3 shape (BLOCK_M=64/BLOCK_N=64: 6.5 ms)
_TRANSPOSE_ENV = "TRITON_HIP_USE_IN_THREAD_TRANSPOSE"   # gfx11 in-thread register transpose of the K tile, scoped to this kernel's compilation
_compiled = set()


@triton.jit
def _sparse_attention_kernel(Q, K, V, Index, Count, Valid, Out, stride_n, stride_h, stride_ih, stride_iq, n_tiles, qk_scale,
                             D: tl.constexpr, TILE: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    row_blocks: tl.constexpr = TILE // BLOCK_M
    key_blocks: tl.constexpr = TILE // BLOCK_N
    program = tl.program_id(0)
    head = tl.program_id(1)
    query_tile = n_tiles - 1 - program // row_blocks
    offs_m = query_tile * TILE + (program % row_blocks) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)
    base = head.to(tl.int64) * stride_h

    q = tl.load(Q + base + offs_m[:, None].to(tl.int64) * stride_n + offs_d[None, :])
    m_i = tl.full([BLOCK_M], -1e30, dtype=tl.float32)   # finite: a fully masked row must not make (-inf) - (-inf)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)

    count = tl.load(Count + head * n_tiles + query_tile)
    index_row = Index + head.to(tl.int64) * stride_ih + query_tile.to(tl.int64) * stride_iq
    for i in range(0, count):
        tile = tl.load(index_row + i)
        valid = tl.load(Valid + tile)
        for sub in range(0, key_blocks):
            rows = valid - sub * BLOCK_N
            if rows > 0:
                cols = tile * TILE + sub * BLOCK_N + offs_n
                k = tl.load(K + base + cols[:, None].to(tl.int64) * stride_n + offs_d[None, :])
                v = tl.load(V + base + cols[:, None].to(tl.int64) * stride_n + offs_d[None, :])
                qk = tl.dot(q, tl.trans(k)) * qk_scale
                qk = tl.where(offs_n[None, :] < rows, qk, float("-inf"))
                m_new = tl.maximum(m_i, tl.max(qk, 1))
                alpha = tl.exp2(m_i - m_new)
                p = tl.exp2(qk - m_new[:, None])
                l_i = l_i * alpha + tl.sum(p, 1)
                acc = tl.dot(p.to(v.dtype), v, acc * alpha[:, None])
                m_i = m_new

    # a query tile that kept nothing would divide by zero; selection always keeps the diagonal, this only guards a malformed mask
    l_i = tl.where(l_i > 0.0, l_i, 1.0)
    acc = acc / l_i[:, None]
    tl.store(Out + base + offs_m[:, None].to(tl.int64) * stride_n + offs_d[None, :], acc.to(Out.dtype.element_ty))


def _config():
    override = os.environ.get("WGP_H3_VEDA_CFG", "")
    if override:
        try:
            fields = [int(field) for field in override.split(",") if field]
            if len(fields) >= 4:
                return tuple(fields[:4]) + ((fields[4],) if len(fields) > 4 else (0,))
        except ValueError:
            pass
    return _DEFAULT


def available(q, k, v):
    """The kernel handles the layout `preprocess` produces: bf16, 128-channel heads, whole 128-slot tiles, q/k/v laid out alike."""
    return (q.dtype is torch.bfloat16 and k.dtype is q.dtype and v.dtype is q.dtype and q.is_cuda and q.dim() == 3 and q.shape[2] == 128
            and q.shape[0] % TILE == 0 and q.is_contiguous() and k.is_contiguous() and v.is_contiguous() and k.shape == q.shape == v.shape
            and os.environ.get("WGP_H3_VEDA_BF16", "1") != "0")


def attend(q, k, v, index, count, valid_count, config=None):
    """Same contract as sparse_int8.attend: (slots, heads, dim) q/k/v, int32 index (heads, tiles, tiles) and count (heads, tiles) of the kept
    key tiles per query tile, valid_count (tiles) real rows per tile. Returns the attention output, bf16 (slots, heads, dim)."""
    slots, heads, dim = q.shape
    block_m, block_n, warps, stages, waves = config or _config()
    n_tiles = slots // TILE
    out = torch.empty_like(q)
    options = {"waves_per_eu": waves} if waves else {}
    key = (block_m, block_n, warps, stages, waves)
    scoped = key not in _compiled and os.environ.get(_TRANSPOSE_ENV) != "0"
    previous = os.environ.get(_TRANSPOSE_ENV) if scoped else None
    if scoped:
        os.environ[_TRANSPOSE_ENV] = "1"
    try:
        _sparse_attention_kernel[(n_tiles * (TILE // block_m), heads)](
            q, k, v, index, count, valid_count, out, q.stride(0), q.stride(1), index.stride(0), index.stride(1), n_tiles,
            LOG2E / dim ** 0.5, D=dim, TILE=TILE, BLOCK_M=block_m, BLOCK_N=block_n, num_warps=warps, num_stages=stages, **options)
    finally:
        if scoped:
            if previous is None:
                os.environ.pop(_TRANSPOSE_ENV, None)
            else:
                os.environ[_TRANSPOSE_ENV] = previous
    if not _compiled:
        print("[H3][ROCm] Veda sparse attention runs on the bf16 WMMA kernel (veda/sparse_bf16.py), not the INT8 one.")
    _compiled.add(key)
    return out

# Copyright (c) 2026 the mmgp author - part of Zethus, Zethus Community License 2.0 (see LICENSE.txt)
"""Veda's tile-order gather + TripPool for AMD (gfx11) Triton: `preprocess.gather_pool` with its programs issued in a better order.

`preprocess._gather_pool` launches (tiles, heads, channel blocks) programs with the tile as the fastest grid axis and the 32-channel block as the
slowest. A head row is 128 channels = 256 bytes, so the four 64-byte pieces of one row belong to programs that run (tiles x heads) ~ 3,300
programs apart, long after the L2 line that carried the other three pieces was evicted (the Q or K tensor is 216 MB, the L2 6 MB): every line is
fetched about twice and the call takes 1.0 ms for 28 heads at the 832x480x124 shape.

The kernel here is the same program line for line (same loads, same fp32 mean / max / min over the tile's 128 rows with the same layout and
`num_warps`, no fp contraction); only the program id is decoded channel-block-fastest, so the four pieces of a row are fetched together. It
runs in 0.55 ms (dev_veda_gather_probe.py) and every output, the tiled copy and the pooled statistics, is bit-identical to the original's, which
`gather_pool` verifies once per device on the first real call before it trusts the kernel. `WGP_H3_VEDA_POOL=0` turns it off.
"""
import os

import torch
import triton
import triton.language as tl

CHANNELS = 32   # channels per program, as in preprocess._gather_pool
_checked = {}


@triton.jit
def _gather_pool_kernel(X, Perm, Heads, Valid, Out, Pool, sxn, sxh, heads, video_tiles, D: tl.constexpr, C: tl.constexpr):
    NC: tl.constexpr = D // C
    pid = tl.program_id(0)
    block = pid % NC
    head = (pid // NC) % heads
    tile = pid // (NC * heads)
    channel = block * C + tl.arange(0, C)
    row = tile * 128 + tl.arange(0, 128)
    source = tl.load(Perm + row)
    source_head = tl.load(Heads + head)
    x = tl.load(X + source[:, None] * sxn + source_head * sxh + channel[None, :], source[:, None] >= 0, 0)
    tl.store(Out + (row[:, None] * heads + head) * D + channel[None, :], x)
    if tile < video_tiles:
        valid = tl.load(Valid + tile)
        xf = x.to(tl.float32)
        mean = tl.sum(xf, 0) / tl.maximum(valid, 1)
        high = tl.max(tl.where(source[:, None] >= 0, xf, -float('inf')), 0)
        low = tl.min(tl.where(source[:, None] >= 0, xf, float('inf')), 0)
        base = Pool + (head * video_tiles + tile) * (3 * D) + channel
        tl.store(base, mean)
        tl.store(base + D, tl.where(valid > 0, high, 0.))
        tl.store(base + 2 * D, tl.where(valid > 0, low, 0.))


def _launch(x, layout, heads):
    count, dim = heads.numel(), x.shape[-1]
    out = x.new_empty((layout.num_slots, count, dim))
    pooled = torch.empty((count, layout.n_video_tiles, dim * 3), device=x.device, dtype=torch.float32)
    grid = (layout.n_tiles * count * (dim // CHANNELS),)
    _gather_pool_kernel[grid](x, layout.perm, heads, layout.valid_count, out, pooled, x.stride(0), x.stride(1), count, layout.n_video_tiles,
                              D=dim, C=CHANNELS, num_warps=4, enable_fp_fusion=False)
    return out, pooled


def gather_pool(x, layout, heads):
    """`preprocess.gather_pool(x, layout, heads)`: (tile-order copy (slots, heads, dim), pooled (heads, video tiles, 3 * dim) fp32 statistics)."""
    from .veda import preprocess
    if os.environ.get("WGP_H3_VEDA_POOL", "1") == "0" or x.dim() != 3 or x.shape[-1] % CHANNELS or x.stride(2) != 1 or not x.is_cuda:
        return preprocess.gather_pool(x, layout, heads)
    status = _checked.get(x.device)
    if status is None:
        if torch.cuda.is_current_stream_capturing():
            return preprocess.gather_pool(x, layout, heads)
        reference = preprocess.gather_pool(x, layout, heads)
        mine = _launch(x, layout, heads)
        torch.cuda.synchronize(x.device)
        status = _checked[x.device] = all(torch.equal(a, b) for a, b in zip(mine, reference))
        print("[H3][ROCm] Veda tile gather + TripPool run with the channel block as the fastest grid axis (bit-identical to the shipped kernel)." if status
              else "[H3][ROCm] fast path declined: Veda gather+pool with another grid order does not reproduce the shipped kernel here.")
        return reference
    return _launch(x, layout, heads) if status else preprocess.gather_pool(x, layout, heads)

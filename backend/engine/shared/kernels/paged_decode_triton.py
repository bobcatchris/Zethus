"""Length-aware paged decode attention for ROCm (RDNA3) in Triton: one new token per sequence attends to its own paged KV cache.

Why this exists: on HIP the nano-vLLM engine cannot use FlashAttention's paged API, so its decode step fell back to PyTorch SDPA over a
STATIC window: every token gathered all `block_tables.shape[1]` cache blocks (8192 slots), expanded K and V 4x for GQA with
`repeat_interleave`, masked them with `where`, and ran a masked SDPA over 8192 keys. On a 7900 XTX that was ~4.9 ms per full-attention layer,
i.e. 58 % of a 66 ms decode step of Qwen3.5-4B, although the real context is ~1k tokens.

This kernel reads only the blocks that hold real tokens, straight from the paged cache (no gather copy, no GQA expansion), in two launches
that are safe to record in a HIP graph (every shape is static; the number of tokens is read from `context_lens` on the GPU):

  1. partial   grid (batch, kv_head, split): online softmax over <= SPLIT_TOKENS tokens of one split, all GROUP query heads of the kv head at
               once (padded to 16 rows for the WMMA tile); splits past the context exit immediately
  2. combine   grid (batch, kv_head): log-sum-exp merge of the active splits, writes the [B, 1, H, D] output

Semantics are those of the SDPA fallback it replaces: tokens at positions >= context_len and tokens in blocks whose table entry is < 0 are
masked (their cache memory is never read, so unwritten `torch.empty` slots cannot leak NaN); a sequence with no valid token yields zeros;
fp32 scores/softmax/accumulation, probabilities rounded to the cache dtype before P@V, output in the cache dtype.

WGP_PAGED_DECODE_TRITON=0 turns it off (the caller then keeps its SDPA fallback). Any compile/launch failure disables it for the process.
"""
import os

import torch

try:
    import triton
    import triton.language as tl
except ImportError:                                                      # pragma: no cover
    triton = None

SPLIT_TOKENS = 128                  # tokens per split program (one split = half a 256-token cache block)
BLOCK_N = 64                        # tokens per tile inside a split
NUM_WARPS = 4
_GP = 16                            # query rows of a WMMA tile (GROUP query heads, zero padded)
_MIN_SPLIT_CAPACITY = 64            # 8192 tokens: the workspace of the usual graph never has to grow
_workspaces = {}
_disabled = False


if triton is not None:
    @triton.jit(do_not_specialize=["sbt", "max_tokens", "num_blocks", "split_stride"])      # runtime scalars that vary with the table width: one binary
    def _partial_kernel(q, k_cache, v_cache, block_tables, context_lens, m_part, l_part, acc_part,
                        sqb, sqh, skb, skt, skh, svb, svt, svh, sbt, scale, max_tokens, num_blocks, split_stride,
                        GROUP: tl.constexpr, GP: tl.constexpr, D: tl.constexpr, BS: tl.constexpr, KVH: tl.constexpr,
                        SPLIT_TOKENS: tl.constexpr, BLOCK_N: tl.constexpr):
        b = tl.program_id(0)
        hk = tl.program_id(1)
        s = tl.program_id(2)
        ctx = tl.minimum(tl.load(context_lens + b), max_tokens)
        start = s * SPLIT_TOKENS
        if start >= ctx:
            return                                                       # inactive split: the combine kernel never reads it
        end = tl.minimum(start + SPLIT_TOKENS, ctx)
        offs_g = tl.arange(0, GP)
        offs_d = tl.arange(0, D)
        offs_n = tl.arange(0, BLOCK_N)
        g_ok = offs_g < GROUP
        qv = tl.load(q + b * sqb + (hk * GROUP + offs_g)[:, None] * sqh + offs_d[None, :], mask=g_ok[:, None], other=0.0)
        m_i = tl.full([GP], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([GP], dtype=tl.float32)
        acc = tl.zeros([GP, D], dtype=tl.float32)
        for t0 in range(start, end, BLOCK_N):
            tok = t0 + offs_n
            in_range = tok < end
            phys = tl.load(block_tables + b * sbt + tok // BS, mask=in_range, other=-1).to(tl.int64)
            valid = in_range & (phys >= 0) & (phys < num_blocks)
            phys = tl.where(valid, phys, 0)
            kt = tl.load(k_cache + (phys * skb + (tok % BS) * skt + hk * skh)[:, None] + offs_d[None, :], mask=valid[:, None], other=0.0)
            scores = tl.dot(qv, tl.trans(kt)) * scale                       # [GP, BLOCK_N] fp32
            scores = tl.where(valid[None, :], scores, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(scores, 1))
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)           # a tile without a valid token must not make exp(-inf - -inf)
            p = tl.exp(scores - m_safe[:, None])
            alpha = tl.exp(m_i - m_safe)
            l_i = l_i * alpha + tl.sum(p, 1)
            vt = tl.load(v_cache + (phys * svb + (tok % BS) * svt + hk * svh)[:, None] + offs_d[None, :], mask=valid[:, None], other=0.0)
            acc = acc * alpha[:, None] + tl.dot(p.to(vt.dtype), vt)
            m_i = m_new
        idx = (b * KVH + hk) * split_stride + s
        tl.store(m_part + idx * GP + offs_g, m_i)
        tl.store(l_part + idx * GP + offs_g, l_i)
        tl.store(acc_part + (idx * GP + offs_g)[:, None] * D + offs_d[None, :], acc)

    @triton.jit(do_not_specialize=["max_tokens", "split_stride"])
    def _combine_kernel(m_part, l_part, acc_part, out, context_lens, sob, soh, max_tokens, split_stride,
                        GROUP: tl.constexpr, GP: tl.constexpr, D: tl.constexpr, KVH: tl.constexpr, SPLIT_TOKENS: tl.constexpr):
        b = tl.program_id(0)
        hk = tl.program_id(1)
        ctx = tl.minimum(tl.load(context_lens + b), max_tokens)
        active = tl.cdiv(tl.maximum(ctx, 0), SPLIT_TOKENS)
        offs_g = tl.arange(0, GP)
        offs_d = tl.arange(0, D)
        base = (b * KVH + hk) * split_stride
        m_g = tl.full([GP], float("-inf"), dtype=tl.float32)
        for s in range(0, active):
            m_g = tl.maximum(m_g, tl.load(m_part + (base + s) * GP + offs_g))
        m_safe = tl.where(m_g == float("-inf"), 0.0, m_g)
        l_g = tl.zeros([GP], dtype=tl.float32)
        acc = tl.zeros([GP, D], dtype=tl.float32)
        for s in range(0, active):
            w = tl.exp(tl.load(m_part + (base + s) * GP + offs_g) - m_safe)
            l_g += tl.load(l_part + (base + s) * GP + offs_g) * w
            acc += tl.load(acc_part + ((base + s) * GP + offs_g)[:, None] * D + offs_d[None, :]) * w[:, None]
        result = tl.where(l_g[:, None] > 0.0, acc / tl.where(l_g > 0.0, l_g, 1.0)[:, None], 0.0)
        tl.store(out + b * sob + (hk * GROUP + offs_g)[:, None] * soh + offs_d[None, :], result.to(out.dtype.element_ty), mask=(offs_g < GROUP)[:, None])


def supported(q, k_cache, v_cache):
    """True when this kernel can serve the call (otherwise the caller keeps its SDPA fallback)."""
    if _disabled or triton is None or os.environ.get("WGP_PAGED_DECODE_TRITON", "1") == "0":
        return False
    if torch.version.hip is None or not q.is_cuda or q.dtype not in (torch.bfloat16, torch.float16):
        return False
    if k_cache.dtype != q.dtype or v_cache.dtype != q.dtype or k_cache.ndim != 4 or v_cache.shape != k_cache.shape or q.ndim != 3:
        return False
    block_size, kv_heads, head_dim = int(k_cache.shape[1]), int(k_cache.shape[2]), int(k_cache.shape[3])
    if head_dim not in (64, 128, 256) or q.shape[-1] != head_dim or block_size & (block_size - 1) or block_size < 16:
        return False
    if q.shape[1] % kv_heads or q.shape[1] // kv_heads > _GP:
        return False
    return k_cache.stride(3) == 1 and v_cache.stride(3) == 1 and q.stride(2) == 1


def disable(reason):
    global _disabled
    if not _disabled:
        _disabled = True
        print(f"[Paged decode] Triton kernel disabled for this process ({reason}); the SDPA fallback is used.")


def _workspace(device, batch, kv_heads, splits, head_dim):
    """Partial-result buffers [batch, kv_heads, capacity, GP(, D)]; the capacity (a power of two) only grows, so a CUDA graph that recorded the
    first one keeps valid pointers (the usual 8192-token table needs 64 splits, the minimum capacity)."""
    key = (device.index, batch, kv_heads, head_dim)
    ws = _workspaces.get(key)
    if ws is None or ws[3] < splits:
        capacity = max(_MIN_SPLIT_CAPACITY, 1 << (int(splits) - 1).bit_length())
        n = batch * kv_heads * capacity
        ws = (torch.empty(n * _GP, device=device, dtype=torch.float32), torch.empty(n * _GP, device=device, dtype=torch.float32),
              torch.empty(n * _GP * head_dim, device=device, dtype=torch.float32), capacity)
        _workspaces[key] = ws
    return ws


def paged_decode_attention(q, k_cache, v_cache, block_tables, context_lens, scale):
    """q [B, H, D] (the new token), caches [num_blocks, block_size, KVH, D], block_tables [B, max_blocks] (int, < 0 = unused),
    context_lens [B] (tokens in the cache INCLUDING the new one). Returns [B, 1, H, D] in q.dtype."""
    batch, heads, head_dim = q.shape
    num_blocks, block_size, kv_heads, _ = k_cache.shape
    group = heads // kv_heads
    max_tokens = int(block_tables.shape[1]) * block_size
    splits = triton.cdiv(max_tokens, SPLIT_TOKENS)
    m_part, l_part, acc_part, capacity = _workspace(q.device, batch, kv_heads, splits, head_dim)
    out = torch.empty((batch, 1, heads, head_dim), device=q.device, dtype=q.dtype)
    if block_tables.dtype not in (torch.int32, torch.int64):
        block_tables = block_tables.to(torch.int32)
    if context_lens.dtype not in (torch.int32, torch.int64):
        context_lens = context_lens.to(torch.int32)
    _partial_kernel[(batch, kv_heads, splits)](
        q, k_cache, v_cache, block_tables, context_lens, m_part, l_part, acc_part,
        q.stride(0), q.stride(1), k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2), block_tables.stride(0), float(scale), max_tokens, int(num_blocks), capacity,
        GROUP=group, GP=_GP, D=head_dim, BS=block_size, KVH=kv_heads, SPLIT_TOKENS=SPLIT_TOKENS, BLOCK_N=BLOCK_N,
        num_warps=NUM_WARPS, num_stages=1)
    _combine_kernel[(batch, kv_heads)](
        m_part, l_part, acc_part, out, context_lens, out.stride(0), out.stride(2), max_tokens, capacity,
        GROUP=group, GP=_GP, D=head_dim, KVH=kv_heads, SPLIT_TOKENS=SPLIT_TOKENS, num_warps=4, num_stages=1)
    return out


def reference_decode(q, k_cache, v_cache, block_tables, context_lens, scale):
    """fp32 reference with the semantics above (per-sequence gather of exactly the valid tokens). For tests only."""
    batch, heads, head_dim = q.shape
    _, block_size, kv_heads, _ = k_cache.shape
    group = heads // kv_heads
    out = torch.zeros((batch, 1, heads, head_dim), device=q.device, dtype=torch.float32)
    for b in range(batch):
        ctx = min(int(context_lens[b]), int(block_tables.shape[1]) * block_size)
        if ctx <= 0:
            continue
        positions = torch.arange(ctx, device=q.device)
        blocks = block_tables[b][positions // block_size].long()
        ok = (blocks >= 0) & (blocks < k_cache.shape[0])
        if not bool(ok.any()):
            continue
        blocks, within = blocks[ok], (positions % block_size)[ok]
        k = k_cache[blocks, within].float()                              # [T, KVH, D]
        v = v_cache[blocks, within].float()
        qf = q[b].float().view(kv_heads, group, head_dim)
        scores = torch.einsum("hgd,thd->hgt", qf, k) * scale
        out[b, 0] = torch.einsum("hgt,thd->hgd", torch.softmax(scores, dim=-1), v).reshape(heads, head_dim)
    return out

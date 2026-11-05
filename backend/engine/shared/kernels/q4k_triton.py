"""Q4_K (GGUF) kernels for ROCm / RDNA3 in Triton: decode GEMV, dequantisation, embedding rows. No dense copy of the weights ever exists.
They are plain Triton, so a CUDA build runs them too (on by default since an RTX 5070 Ti measured them, see `vendor_enabled`); the tuning constants below were
measured on RDNA3, and the CUDA launch shape (`_GEMV_CUDA`) on that card.

Why: llama.cpp's CUDA kernels are NVIDIA-only, so on HIP the GGUF linear fell back to "dequantise the whole weight once to dense bf16 and
call F.linear" (`GGUFWeightTensor._materialized_weight`). For Qwen3.5-4B that is 7.1 GB of dense projections (+2.5 GB for the embedding and the LM
head) next to the 2.7 GB of packed weights, a ~3-6 s first-generation stall to build them, and a decode GEMV that streams 3.5x more bytes per
token than necessary (14.9 ms for the 168 projections at 478 GB/s). Here the GEMV reads the packed blocks (4.5 bits per weight) and dequantises in
registers; prefill (many rows) dequantises one weight at a time into a transient bf16 tile.

Q4_K block, 256 weights, 144 bytes (identical to llama.cpp / shared/qtypes/gguf.py): fp16 d, fp16 dmin, 12 bytes of packed 6-bit
(scale, min) for 8 sub-blocks of 32 weights, 128 bytes of 4-bit quants where bytes [32*i, 32*i+32) hold sub-block 2i in their low nibbles and
sub-block 2i+1 in their high nibbles.  w = d * sc[j] * q - dmin * mn[j].

The arithmetic is fp32 (d*sc*q - dmin*mn with one rounding at the end), i.e. at least as accurate as the multi-step bf16 dequantisation it
replaces; sums are fp32 and the output is rounded once to the activation dtype.
"""
import os

import torch

try:
    import triton
    import triton.language as tl
except ImportError:                                                      # pragma: no cover
    triton = None

QK_K = 256
BLOCK_BYTES = 144
MAX_GEMV_ROWS = 8                   # activation rows served by the GEMV (decode, short speculative batches); more rows dequantise + GEMM
_GEMV_WARPS = 2                     # tuned on a 7900 XTX (bench_h3_q4k.py sweep): 8 rows x 2 warps x 2 super-blocks per iteration
_GEMV_UNROLL = 2
_disabled = False


if triton is not None:
    @triton.jit
    def _block_weights(blk, row_ok, oi, ol, ROUND: tl.constexpr, WDT: tl.constexpr):
        """Dequantised weights of one super-block per row: (w_lo, w_hi), each [BN, 4, 32] fp32; w_lo[r, i, l] is weight 64*i + l and
        w_hi[r, i, l] is weight 64*i + 32 + l of the super-block. blk: [BN] uint8 pointers to the first byte of each row's block.
        ROUND: round each weight to WDT (bf16/fp16) before use, exactly as the dense weight it replaces was stored (fp32 value, one rounding)."""
        d = tl.load(blk.to(tl.pointer_type(tl.float16)), mask=row_ok, other=0.0).to(tl.float32)
        dmin = tl.load((blk + 2).to(tl.pointer_type(tl.float16)), mask=row_ok, other=0.0).to(tl.float32)
        s = blk + 4
        j_lo = oi * 2
        j_hi = j_lo + 1
        a_lo = tl.load(s[:, None] + j_lo[None, :], mask=row_ok[:, None], other=0).to(tl.int32)
        b_lo = tl.load(s[:, None] + (j_lo + 4)[None, :], mask=row_ok[:, None], other=0).to(tl.int32)
        c_lo = tl.load(s[:, None] + tl.maximum(j_lo - 4, 0)[None, :], mask=row_ok[:, None], other=0).to(tl.int32)
        a_hi = tl.load(s[:, None] + j_hi[None, :], mask=row_ok[:, None], other=0).to(tl.int32)
        b_hi = tl.load(s[:, None] + (j_hi + 4)[None, :], mask=row_ok[:, None], other=0).to(tl.int32)
        c_hi = tl.load(s[:, None] + tl.maximum(j_hi - 4, 0)[None, :], mask=row_ok[:, None], other=0).to(tl.int32)
        small_lo = (j_lo < 4)[None, :]
        small_hi = (j_hi < 4)[None, :]
        sc_lo = tl.where(small_lo, a_lo & 63, (b_lo & 15) | ((c_lo >> 6) << 4))
        mn_lo = tl.where(small_lo, b_lo & 63, (b_lo >> 4) | ((a_lo >> 6) << 4))
        sc_hi = tl.where(small_hi, a_hi & 63, (b_hi & 15) | ((c_hi >> 6) << 4))
        mn_hi = tl.where(small_hi, b_hi & 63, (b_hi >> 4) | ((a_hi >> 6) << 4))
        ds_lo = d[:, None] * sc_lo.to(tl.float32)
        dm_lo = dmin[:, None] * mn_lo.to(tl.float32)
        ds_hi = d[:, None] * sc_hi.to(tl.float32)
        dm_hi = dmin[:, None] * mn_hi.to(tl.float32)
        qb = tl.load(blk[:, None, None] + 16 + oi[None, :, None] * 32 + ol[None, None, :], mask=row_ok[:, None, None], other=0).to(tl.int32)
        w_lo = (qb & 15).to(tl.float32) * ds_lo[:, :, None] - dm_lo[:, :, None]
        w_hi = (qb >> 4).to(tl.float32) * ds_hi[:, :, None] - dm_hi[:, :, None]
        if ROUND:
            w_lo = w_lo.to(WDT).to(tl.float32)
            w_hi = w_hi.to(WDT).to(tl.float32)
        return w_lo, w_hi

    @triton.jit(do_not_specialize=["N", "KB"])
    def _gemv_kernel(x, raw, bias, y, N, KB, sxm, sym, BN: tl.constexpr, HAS_BIAS: tl.constexpr, ROUND: tl.constexpr, WDT: tl.constexpr,
                     UNROLL: tl.constexpr):
        pid = tl.program_id(0)
        m = tl.program_id(1)
        rows = pid * BN + tl.arange(0, BN)
        row_ok = rows < N
        row_base = raw + rows.to(tl.int64) * (KB * 144)
        oi = tl.arange(0, 4)
        ol = tl.arange(0, 32)
        x_row = x + m * sxm
        acc = tl.zeros([BN, 4, 32], dtype=tl.float32)
        for sb0 in range(0, KB, UNROLL):
            # UNROLL super-blocks per iteration: their loads are independent, so several are in flight before the first is consumed
            for u in tl.static_range(UNROLL):
                sb = sb0 + u
                in_range = sb < KB
                w_lo, w_hi = _block_weights(row_base + sb * 144, row_ok & in_range, oi, ol, ROUND, WDT)
                xo = sb * 256 + oi[:, None] * 64 + ol[None, :]
                x_lo = tl.load(x_row + xo, mask=in_range, other=0.0).to(tl.float32)
                x_hi = tl.load(x_row + xo + 32, mask=in_range, other=0.0).to(tl.float32)
                acc += w_lo * x_lo[None, :, :] + w_hi * x_hi[None, :, :]
        out = tl.sum(tl.sum(acc, axis=2), axis=1)
        if HAS_BIAS:
            out += tl.load(bias + rows, mask=row_ok, other=0.0).to(tl.float32)
        tl.store(y + m * sym + rows, out.to(y.dtype.element_ty), mask=row_ok)

    @triton.jit(do_not_specialize=["N", "KB"])
    def _dequant_kernel(raw, out, N, KB, BN: tl.constexpr):
        pid = tl.program_id(0)
        sb = tl.program_id(1)
        rows = pid * BN + tl.arange(0, BN)
        row_ok = rows < N
        oi = tl.arange(0, 4)
        ol = tl.arange(0, 32)
        w_lo, w_hi = _block_weights(raw + rows.to(tl.int64) * (KB * 144) + sb * 144, row_ok, oi, ol, False, tl.float32)
        o = out + rows.to(tl.int64)[:, None, None] * (KB * 256) + sb * 256 + oi[None, :, None] * 64 + ol[None, None, :]
        tl.store(o, w_lo.to(out.dtype.element_ty), mask=row_ok[:, None, None])
        tl.store(o + 32, w_hi.to(out.dtype.element_ty), mask=row_ok[:, None, None])

    @triton.jit(do_not_specialize=["num_rows", "KB"])
    def _embed_kernel(ids, raw, out, num_rows, KB, BN: tl.constexpr):
        t = tl.program_id(0)
        sb = tl.program_id(1)
        row = tl.load(ids + t)
        row_ok = (tl.arange(0, BN) == 0) & (row >= 0) & (row < num_rows)
        oi = tl.arange(0, 4)
        ol = tl.arange(0, 32)
        w_lo, w_hi = _block_weights(raw + row.to(tl.int64) * (KB * 144) + sb * 144 + tl.zeros([BN], dtype=tl.int64), row_ok, oi, ol, False, tl.float32)
        o = out + t.to(tl.int64) * (KB * 256) + sb * 256 + oi[None, :, None] * 64 + ol[None, None, :] + tl.zeros([BN, 4, 32], dtype=tl.int64)
        tl.store(o, w_lo.to(out.dtype.element_ty), mask=row_ok[:, None, None])
        tl.store(o + 32, w_hi.to(out.dtype.element_ty), mask=row_ok[:, None, None])


# Whether these kernels serve a CUDA build by default. They are plain Triton (no ROCm intrinsics) and compile for sm_120. They were opt-in on
# CUDA (WGP_Q4K_TRITON=1) until a card measured them; the RTX 5070 Ti did on 2026-11-05 (tools/ops/bench_gguf_triton_cuda.py, receipt
# outputs/receipts/20261105-160654_nvtp1_gguf_triton_cuda_bench.json, run from the committed tree): 35 of 35 checks pass (the dequantised weights equal the
# engine's dense dequantiser exactly, the decode GEMV lands within one bf16 ulp of the exact product, the embedding rows equal the dense rows) and
# Prompt+ through the Studio's own endpoint takes 4.8 s for a text prompt instead of 39.3 s and 8.9 s with a picture instead of 70.8 s, and the
# whole card (desktop included) peaks at 6,346 MiB instead of 9,307 MiB. So a CUDA build now runs them unless WGP_Q4K_TRITON=0 says otherwise. On CUDA only the modules the prompt
# enhancer flags are served (see `vendor_enabled` and gguf._q4k_triton_weight), and a kernel failure disables the path and falls back to the dense
# weights. A HIP build is unchanged: on unless WGP_Q4K_TRITON=0.
CUDA_DEFAULT_ON = True


def vendor_enabled(environ=None, hip=None, cuda=None):
    """The one place that decides whether the packed-block kernels may run in this process (Q4_K here, Q6_K in q6k_triton, the
    enhancer's `_q4k_fast` flag, the GGUF linear's dispatch). `WGP_Q4K_TRITON=0` is off everywhere; HIP is on; CUDA is on with
    `WGP_Q4K_TRITON=1` or, with nothing set, by CUDA_DEFAULT_ON (True since a card measured the kernels). Arguments exist for tests (None
    reads the process, "" says "not this build"); the defaults read the process."""
    environ = os.environ if environ is None else environ
    hip = torch.version.hip if hip is None else hip
    cuda = torch.version.cuda if cuda is None else cuda
    flag = environ.get("WGP_Q4K_TRITON")
    if flag == "0":
        return False
    if hip:
        return True
    return bool(cuda) and (flag == "1" or CUDA_DEFAULT_ON)


def supported(raw, n_rows, n_cols):
    if _disabled or triton is None or not vendor_enabled():
        return False
    return (raw.is_cuda and raw.dtype == torch.uint8 and raw.is_contiguous() and n_cols % QK_K == 0
            and raw.numel() == n_rows * (n_cols // QK_K) * BLOCK_BYTES)


def disable(reason):
    global _disabled
    if not _disabled:
        _disabled = True
        print(f"[Q4_K] Triton kernels disabled for this process ({reason}); the dense-weight fallback is used.")


# rows per program of the decode GEMV by output width (tuned on a 7900 XTX with bench_h3_q4k.py)
def _gemv_rows(n_rows):
    return 8


# CUDA launch shape (rows per program, warps, super-blocks per iteration), MEASURED on the RTX 5070 Ti (sm_120) by tools/ops/bench_gguf_triton_cuda.py
# (receipt outputs/receipts/20261105-160654_nvtp1_gguf_triton_cuda_bench.json): the geometric mean over the model's real shapes of the decode GEMV's
# device time is 25.7 us for 8 x 2 x 2, 26.1 for 8 x 2 x 1, 26.6 for 4 x 1 x 1, 30.7 for 8 x 4 x 1, 31.0 for 4 x 2 x 2 and 40.2 for 4 x 4 x 2. The first
# choice here was 4 x 2 x 2 because ptxas builds 8 x 2 x 2 for sm_120 with 251 registers per thread (4 blocks, 8 warps resident per SM) against 64
# registers (32 warps) for 4 x 2 x 2; the card says the loads in flight per warp matter more than the resident warps, so the RDNA3 shape (which equals
# the HIP default above) is also the CUDA one. Kept as its own row so a later sweep can move it without touching the HIP choice.
_GEMV_CUDA = (8, 2, 2)


def _gemv_defaults(n_rows):
    """(rows per program, warps, super-blocks per iteration) when the caller names none."""
    if torch.version.hip is None:
        return _GEMV_CUDA
    return _gemv_rows(n_rows), _GEMV_WARPS, _GEMV_UNROLL


_TL_DTYPES = {torch.bfloat16: "bfloat16", torch.float16: "float16"}


def gemv(x, raw, n_rows, bias=None, out_dtype=None, weight_dtype=None, bn=None, num_warps=None, unroll=None, round_weights=True):
    """y[m, n] = sum_k x[m, k] * W[n, k] (+ bias[n]) for x [M, K] with M <= MAX_GEMV_ROWS; raw is the packed [n_rows, K/256*144] uint8 weight.
    Each weight is rounded to `weight_dtype` (default: the activation dtype) as the dense weight it replaces was, then multiplied in fp32."""
    m, k = x.shape
    kb = k // QK_K
    out = torch.empty((m, n_rows), device=x.device, dtype=out_dtype or x.dtype)
    wdt = weight_dtype or x.dtype
    d_bn, d_warps, d_unroll = _gemv_defaults(n_rows)
    bn = bn or d_bn
    _gemv_kernel[(triton.cdiv(n_rows, bn), m)](x, raw, bias if bias is not None else out, out, n_rows, kb, x.stride(0), out.stride(0),
                                               BN=bn, HAS_BIAS=bias is not None, ROUND=round_weights and wdt in _TL_DTYPES,
                                               WDT=getattr(tl, _TL_DTYPES.get(wdt, "float32")), UNROLL=unroll or d_unroll,
                                               num_warps=num_warps or d_warps, num_stages=1)
    return out


def dequantize(raw, n_rows, n_cols, dtype):
    """Dense [n_rows, n_cols] weight in `dtype` (a transient: callers drop it after the matmul)."""
    out = torch.empty((n_rows, n_cols), device=raw.device, dtype=dtype)
    bn = 8
    _dequant_kernel[(triton.cdiv(n_rows, bn), n_cols // QK_K)](raw, out, n_rows, n_cols // QK_K, BN=bn, num_warps=4, num_stages=1)
    return out


def embedding(ids, raw, n_rows, n_cols, dtype):
    """Rows `ids` of the packed table dequantised to `dtype`: [ids.numel(), n_cols] (out-of-range ids give zeros)."""
    flat = ids.reshape(-1)
    out = torch.zeros((flat.numel(), n_cols), device=raw.device, dtype=dtype)   # rows of invalid ids are never written -> stay zero
    if flat.numel():
        _embed_kernel[(flat.numel(), n_cols // QK_K)](flat, raw, out, n_rows, n_cols // QK_K, BN=2, num_warps=1, num_stages=1)
    return out.reshape(*ids.shape, n_cols)


def linear(x, raw, n_rows, bias=None, out_dtype=None, weight_dtype=None):
    """F.linear(x, W^T) for a packed Q4_K weight, any number of rows: GEMV for a few rows, transient dequantisation + GEMM otherwise.
    x must already be in the weight dtype (the dense path casts it the same way)."""
    n_cols = x.shape[-1]
    x2 = x.reshape(-1, n_cols)
    if x2.shape[0] <= MAX_GEMV_ROWS:
        if not x2.is_contiguous():
            x2 = x2.contiguous()
        out = gemv(x2, raw, n_rows, bias, out_dtype, weight_dtype)
    else:
        weight = dequantize(raw, n_rows, n_cols, weight_dtype or x.dtype)
        out = torch.nn.functional.linear(x2, weight, bias)
        if out_dtype is not None and out.dtype != out_dtype:
            out = out.to(out_dtype)
    return out.reshape(*x.shape[:-1], n_rows)

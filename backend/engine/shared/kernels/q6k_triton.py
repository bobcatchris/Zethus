"""Q6_K (GGUF) kernels for ROCm / RDNA3 in Triton: decode GEMV, dequantisation, embedding rows. No dense copy of the weights ever exists.
Plain Triton, so a CUDA build runs them too (on by default since an RTX 5070 Ti measured them, `q4k_triton.vendor_enabled`); the HIP launch shapes below were
chosen on RDNA3, the CUDA one (`_GEMV_CUDA`) on that card.

Why: In GGUF Q4_K_M, sensitive layers (LM Head, FFN down projections, attention projections) are quantized as Q6_K.
Without a Q6_K Triton kernel, HIP execution fell back to PyTorch dense weight materialization (`_materialized_weight`),
expanding ~3.5 GB of packed weights into ~6.7 GB of dense 16-bit float weights and streaming ~9.25 GB from VRAM per token
instead of 5.4 GB. Here GEMV dequantises directly in registers from the packed 210-byte super-blocks.

Q6_K super-block, 256 weights, 210 bytes:
- ql: bytes 0..127 (low 4 bits of 256 quants)
- qh: bytes 128..191 (high 2 bits of 256 quants)
- scales: bytes 192..207 (16 int8 scales, 1 scale per 16 weights)
- d: bytes 208..209 (fp16 super-block scale)
w = d * scales[group] * ((ql | (qh << 4)) - 32)
"""
import os
import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

QK_K = 256
BLOCK_BYTES = 210
MAX_GEMV_ROWS = 8
_disabled = False


if triton is not None:
    @triton.jit(do_not_specialize=["N", "KB"])
    def _gemv_q6k_kernel(x, raw, bias, y, N, KB, sxm, sym, BN: tl.constexpr, HAS_BIAS: tl.constexpr):
        pid = tl.program_id(0)
        m = tl.program_id(1)
        rows = pid * BN + tl.arange(0, BN)
        row_ok = rows < N
        row_base = raw + rows.to(tl.int64) * (KB * 210)

        x_row = x + m * sxm
        l = tl.arange(0, 32)
        is_1 = (l >= 16)
        acc = tl.zeros([BN, 32], dtype=tl.float32)

        for sb in range(KB):
            blk = row_base + sb * 210
            d = tl.load((blk + 208).to(tl.pointer_type(tl.float16)), mask=row_ok, other=0.0).to(tl.float32)
            scales_ptr = (blk + 192).to(tl.pointer_type(tl.int8))

            # --- First 128 weights (n = 0) ---
            ql0 = tl.load(blk[:, None] + l[None, :], mask=row_ok[:, None], other=0).to(tl.int32)
            ql1 = tl.load(blk[:, None] + 32 + l[None, :], mask=row_ok[:, None], other=0).to(tl.int32)
            qh0 = tl.load(blk[:, None] + 128 + l[None, :], mask=row_ok[:, None], other=0).to(tl.int32)

            sc0 = (tl.where(is_1[None, :], tl.load(scales_ptr + 1, mask=row_ok, other=0)[:, None], tl.load(scales_ptr + 0, mask=row_ok, other=0)[:, None]).to(tl.float32)) * d[:, None]
            sc1 = (tl.where(is_1[None, :], tl.load(scales_ptr + 3, mask=row_ok, other=0)[:, None], tl.load(scales_ptr + 2, mask=row_ok, other=0)[:, None]).to(tl.float32)) * d[:, None]
            sc2 = (tl.where(is_1[None, :], tl.load(scales_ptr + 5, mask=row_ok, other=0)[:, None], tl.load(scales_ptr + 4, mask=row_ok, other=0)[:, None]).to(tl.float32)) * d[:, None]
            sc3 = (tl.where(is_1[None, :], tl.load(scales_ptr + 7, mask=row_ok, other=0)[:, None], tl.load(scales_ptr + 6, mask=row_ok, other=0)[:, None]).to(tl.float32)) * d[:, None]

            q0 = ((ql0 & 15) | ((qh0 & 3) << 4)) - 32
            q1 = ((ql1 & 15) | (((qh0 >> 2) & 3) << 4)) - 32
            q2 = ((ql0 >> 4) | (((qh0 >> 4) & 3) << 4)) - 32
            q3 = ((ql1 >> 4) | (((qh0 >> 6) & 3) << 4)) - 32

            x0 = tl.load(x_row + sb * 256 + 0 + l).to(tl.float32)
            x1 = tl.load(x_row + sb * 256 + 32 + l).to(tl.float32)
            x2 = tl.load(x_row + sb * 256 + 64 + l).to(tl.float32)
            x3 = tl.load(x_row + sb * 256 + 96 + l).to(tl.float32)

            acc += (q0.to(tl.float32) * sc0) * x0[None, :]
            acc += (q1.to(tl.float32) * sc1) * x1[None, :]
            acc += (q2.to(tl.float32) * sc2) * x2[None, :]
            acc += (q3.to(tl.float32) * sc3) * x3[None, :]

            # --- Second 128 weights (n = 128) ---
            ql2 = tl.load(blk[:, None] + 64 + l[None, :], mask=row_ok[:, None], other=0).to(tl.int32)
            ql3 = tl.load(blk[:, None] + 96 + l[None, :], mask=row_ok[:, None], other=0).to(tl.int32)
            qh1 = tl.load(blk[:, None] + 160 + l[None, :], mask=row_ok[:, None], other=0).to(tl.int32)

            sc4 = (tl.where(is_1[None, :], tl.load(scales_ptr + 9, mask=row_ok, other=0)[:, None], tl.load(scales_ptr + 8, mask=row_ok, other=0)[:, None]).to(tl.float32)) * d[:, None]
            sc5 = (tl.where(is_1[None, :], tl.load(scales_ptr + 11, mask=row_ok, other=0)[:, None], tl.load(scales_ptr + 10, mask=row_ok, other=0)[:, None]).to(tl.float32)) * d[:, None]
            sc6 = (tl.where(is_1[None, :], tl.load(scales_ptr + 13, mask=row_ok, other=0)[:, None], tl.load(scales_ptr + 12, mask=row_ok, other=0)[:, None]).to(tl.float32)) * d[:, None]
            sc7 = (tl.where(is_1[None, :], tl.load(scales_ptr + 15, mask=row_ok, other=0)[:, None], tl.load(scales_ptr + 14, mask=row_ok, other=0)[:, None]).to(tl.float32)) * d[:, None]

            q4 = ((ql2 & 15) | ((qh1 & 3) << 4)) - 32
            q5 = ((ql3 & 15) | (((qh1 >> 2) & 3) << 4)) - 32
            q6 = ((ql2 >> 4) | (((qh1 >> 4) & 3) << 4)) - 32
            q7 = ((ql3 >> 4) | (((qh1 >> 6) & 3) << 4)) - 32

            x4 = tl.load(x_row + sb * 256 + 128 + l).to(tl.float32)
            x5 = tl.load(x_row + sb * 256 + 160 + l).to(tl.float32)
            x6 = tl.load(x_row + sb * 256 + 192 + l).to(tl.float32)
            x7 = tl.load(x_row + sb * 256 + 224 + l).to(tl.float32)

            acc += (q4.to(tl.float32) * sc4) * x4[None, :]
            acc += (q5.to(tl.float32) * sc5) * x5[None, :]
            acc += (q6.to(tl.float32) * sc6) * x6[None, :]
            acc += (q7.to(tl.float32) * sc7) * x7[None, :]

        out = tl.sum(acc, axis=1)
        if HAS_BIAS:
            out += tl.load(bias + rows, mask=row_ok, other=0.0).to(tl.float32)
        tl.store(y + m * sym + rows, out.to(y.dtype.element_ty), mask=row_ok)

    @triton.jit(do_not_specialize=["N", "KB"])
    def _dequant_q6k_kernel(raw, out, N, KB, BN: tl.constexpr):
        pid = tl.program_id(0)
        sb = tl.program_id(1)
        rows = pid * BN + tl.arange(0, BN)
        row_ok = rows < N
        row_base = raw + rows.to(tl.int64) * (KB * 210)
        blk = row_base + sb * 210
        d = tl.load((blk + 208).to(tl.pointer_type(tl.float16)), mask=row_ok, other=0.0).to(tl.float32)
        scales_ptr = (blk + 192).to(tl.pointer_type(tl.int8))
        l = tl.arange(0, 32)
        is_1 = (l >= 16)

        # First 128
        ql0 = tl.load(blk[:, None] + l[None, :], mask=row_ok[:, None], other=0).to(tl.int32)
        ql1 = tl.load(blk[:, None] + 32 + l[None, :], mask=row_ok[:, None], other=0).to(tl.int32)
        qh0 = tl.load(blk[:, None] + 128 + l[None, :], mask=row_ok[:, None], other=0).to(tl.int32)

        sc0 = (tl.where(is_1[None, :], tl.load(scales_ptr + 1, mask=row_ok, other=0)[:, None], tl.load(scales_ptr + 0, mask=row_ok, other=0)[:, None]).to(tl.float32)) * d[:, None]
        sc1 = (tl.where(is_1[None, :], tl.load(scales_ptr + 3, mask=row_ok, other=0)[:, None], tl.load(scales_ptr + 2, mask=row_ok, other=0)[:, None]).to(tl.float32)) * d[:, None]
        sc2 = (tl.where(is_1[None, :], tl.load(scales_ptr + 5, mask=row_ok, other=0)[:, None], tl.load(scales_ptr + 4, mask=row_ok, other=0)[:, None]).to(tl.float32)) * d[:, None]
        sc3 = (tl.where(is_1[None, :], tl.load(scales_ptr + 7, mask=row_ok, other=0)[:, None], tl.load(scales_ptr + 6, mask=row_ok, other=0)[:, None]).to(tl.float32)) * d[:, None]

        q0 = ((ql0 & 15) | ((qh0 & 3) << 4)) - 32
        q1 = ((ql1 & 15) | (((qh0 >> 2) & 3) << 4)) - 32
        q2 = ((ql0 >> 4) | (((qh0 >> 4) & 3) << 4)) - 32
        q3 = ((ql1 >> 4) | (((qh0 >> 6) & 3) << 4)) - 32

        base_out = out + rows.to(tl.int64)[:, None] * (KB * 256) + sb * 256
        tl.store(base_out + 0 + l[None, :], (q0.to(tl.float32) * sc0).to(out.dtype.element_ty), mask=row_ok[:, None])
        tl.store(base_out + 32 + l[None, :], (q1.to(tl.float32) * sc1).to(out.dtype.element_ty), mask=row_ok[:, None])
        tl.store(base_out + 64 + l[None, :], (q2.to(tl.float32) * sc2).to(out.dtype.element_ty), mask=row_ok[:, None])
        tl.store(base_out + 96 + l[None, :], (q3.to(tl.float32) * sc3).to(out.dtype.element_ty), mask=row_ok[:, None])

        # Second 128
        ql2 = tl.load(blk[:, None] + 64 + l[None, :], mask=row_ok[:, None], other=0).to(tl.int32)
        ql3 = tl.load(blk[:, None] + 96 + l[None, :], mask=row_ok[:, None], other=0).to(tl.int32)
        qh1 = tl.load(blk[:, None] + 160 + l[None, :], mask=row_ok[:, None], other=0).to(tl.int32)

        sc4 = (tl.where(is_1[None, :], tl.load(scales_ptr + 9, mask=row_ok, other=0)[:, None], tl.load(scales_ptr + 8, mask=row_ok, other=0)[:, None]).to(tl.float32)) * d[:, None]
        sc5 = (tl.where(is_1[None, :], tl.load(scales_ptr + 11, mask=row_ok, other=0)[:, None], tl.load(scales_ptr + 10, mask=row_ok, other=0)[:, None]).to(tl.float32)) * d[:, None]
        sc6 = (tl.where(is_1[None, :], tl.load(scales_ptr + 13, mask=row_ok, other=0)[:, None], tl.load(scales_ptr + 12, mask=row_ok, other=0)[:, None]).to(tl.float32)) * d[:, None]
        sc7 = (tl.where(is_1[None, :], tl.load(scales_ptr + 15, mask=row_ok, other=0)[:, None], tl.load(scales_ptr + 14, mask=row_ok, other=0)[:, None]).to(tl.float32)) * d[:, None]

        q4 = ((ql2 & 15) | ((qh1 & 3) << 4)) - 32
        q5 = ((ql3 & 15) | (((qh1 >> 2) & 3) << 4)) - 32
        q6 = ((ql2 >> 4) | (((qh1 >> 4) & 3) << 4)) - 32
        q7 = ((ql3 >> 4) | (((qh1 >> 6) & 3) << 4)) - 32

        tl.store(base_out + 128 + l[None, :], (q4.to(tl.float32) * sc4).to(out.dtype.element_ty), mask=row_ok[:, None])
        tl.store(base_out + 160 + l[None, :], (q5.to(tl.float32) * sc5).to(out.dtype.element_ty), mask=row_ok[:, None])
        tl.store(base_out + 192 + l[None, :], (q6.to(tl.float32) * sc6).to(out.dtype.element_ty), mask=row_ok[:, None])
        tl.store(base_out + 224 + l[None, :], (q7.to(tl.float32) * sc7).to(out.dtype.element_ty), mask=row_ok[:, None])

    @triton.jit(do_not_specialize=["num_rows", "KB"])
    def _embed_q6k_kernel(ids, raw, out, num_rows, KB, BN: tl.constexpr):
        t = tl.program_id(0)
        sb = tl.program_id(1)
        row = tl.load(ids + t)
        row_ok = (tl.arange(0, BN) == 0) & (row >= 0) & (row < num_rows)
        row_base = raw + row.to(tl.int64) * (KB * 210) + tl.zeros([BN], dtype=tl.int64)   # a block of pointers: the mask below is a block
        blk = row_base + sb * 210
        d = tl.load((blk + 208).to(tl.pointer_type(tl.float16)), mask=row_ok, other=0.0).to(tl.float32)
        scales_ptr = (blk + 192).to(tl.pointer_type(tl.int8))
        l = tl.arange(0, 32)
        is_1 = (l >= 16)

        # First 128
        ql0 = tl.load(blk[:, None] + l[None, :], mask=row_ok[:, None], other=0).to(tl.int32)
        ql1 = tl.load(blk[:, None] + 32 + l[None, :], mask=row_ok[:, None], other=0).to(tl.int32)
        qh0 = tl.load(blk[:, None] + 128 + l[None, :], mask=row_ok[:, None], other=0).to(tl.int32)

        sc0 = (tl.where(is_1[None, :], tl.load(scales_ptr + 1, mask=row_ok, other=0)[:, None], tl.load(scales_ptr + 0, mask=row_ok, other=0)[:, None]).to(tl.float32)) * d[:, None]
        sc1 = (tl.where(is_1[None, :], tl.load(scales_ptr + 3, mask=row_ok, other=0)[:, None], tl.load(scales_ptr + 2, mask=row_ok, other=0)[:, None]).to(tl.float32)) * d[:, None]
        sc2 = (tl.where(is_1[None, :], tl.load(scales_ptr + 5, mask=row_ok, other=0)[:, None], tl.load(scales_ptr + 4, mask=row_ok, other=0)[:, None]).to(tl.float32)) * d[:, None]
        sc3 = (tl.where(is_1[None, :], tl.load(scales_ptr + 7, mask=row_ok, other=0)[:, None], tl.load(scales_ptr + 6, mask=row_ok, other=0)[:, None]).to(tl.float32)) * d[:, None]

        q0 = ((ql0 & 15) | ((qh0 & 3) << 4)) - 32
        q1 = ((ql1 & 15) | (((qh0 >> 2) & 3) << 4)) - 32
        q2 = ((ql0 >> 4) | (((qh0 >> 4) & 3) << 4)) - 32
        q3 = ((ql1 >> 4) | (((qh0 >> 6) & 3) << 4)) - 32

        base_out = out + t.to(tl.int64) * (KB * 256) + sb * 256 + l[None, :] + tl.zeros([BN, 32], dtype=tl.int64)
        tl.store(base_out + 0, (q0.to(tl.float32) * sc0).to(out.dtype.element_ty), mask=row_ok[:, None])
        tl.store(base_out + 32, (q1.to(tl.float32) * sc1).to(out.dtype.element_ty), mask=row_ok[:, None])
        tl.store(base_out + 64, (q2.to(tl.float32) * sc2).to(out.dtype.element_ty), mask=row_ok[:, None])
        tl.store(base_out + 96, (q3.to(tl.float32) * sc3).to(out.dtype.element_ty), mask=row_ok[:, None])

        # Second 128
        ql2 = tl.load(blk[:, None] + 64 + l[None, :], mask=row_ok[:, None], other=0).to(tl.int32)
        ql3 = tl.load(blk[:, None] + 96 + l[None, :], mask=row_ok[:, None], other=0).to(tl.int32)
        qh1 = tl.load(blk[:, None] + 160 + l[None, :], mask=row_ok[:, None], other=0).to(tl.int32)

        sc4 = (tl.where(is_1[None, :], tl.load(scales_ptr + 9, mask=row_ok, other=0)[:, None], tl.load(scales_ptr + 8, mask=row_ok, other=0)[:, None]).to(tl.float32)) * d[:, None]
        sc5 = (tl.where(is_1[None, :], tl.load(scales_ptr + 11, mask=row_ok, other=0)[:, None], tl.load(scales_ptr + 10, mask=row_ok, other=0)[:, None]).to(tl.float32)) * d[:, None]
        sc6 = (tl.where(is_1[None, :], tl.load(scales_ptr + 13, mask=row_ok, other=0)[:, None], tl.load(scales_ptr + 12, mask=row_ok, other=0)[:, None]).to(tl.float32)) * d[:, None]
        sc7 = (tl.where(is_1[None, :], tl.load(scales_ptr + 15, mask=row_ok, other=0)[:, None], tl.load(scales_ptr + 14, mask=row_ok, other=0)[:, None]).to(tl.float32)) * d[:, None]

        q4 = ((ql2 & 15) | ((qh1 & 3) << 4)) - 32
        q5 = ((ql3 & 15) | (((qh1 >> 2) & 3) << 4)) - 32
        q6 = ((ql2 >> 4) | (((qh1 >> 4) & 3) << 4)) - 32
        q7 = ((ql3 >> 4) | (((qh1 >> 6) & 3) << 4)) - 32

        tl.store(base_out + 128, (q4.to(tl.float32) * sc4).to(out.dtype.element_ty), mask=row_ok[:, None])
        tl.store(base_out + 160, (q5.to(tl.float32) * sc5).to(out.dtype.element_ty), mask=row_ok[:, None])
        tl.store(base_out + 192, (q6.to(tl.float32) * sc6).to(out.dtype.element_ty), mask=row_ok[:, None])
        tl.store(base_out + 224, (q7.to(tl.float32) * sc7).to(out.dtype.element_ty), mask=row_ok[:, None])


def supported(raw, n_rows, n_cols):
    if _disabled or triton is None or os.environ.get("WGP_Q6K_TRITON", "1") == "0":
        return False
    if torch.version.hip is None:
        # Not a HIP build: the Q4_K module's vendor decision (a CUDA build runs these kernels only with WGP_Q4K_TRITON=1). A HIP build is as it always
        # was: on, and WGP_Q6K_TRITON=0 turns off Q6_K alone.
        from shared.kernels import q4k_triton
        if not q4k_triton.vendor_enabled():
            return False
    return (raw.is_cuda and raw.dtype == torch.uint8 and raw.is_contiguous() and n_cols % QK_K == 0
            and raw.numel() == n_rows * (n_cols // QK_K) * BLOCK_BYTES)


def disable(reason):
    global _disabled
    if not _disabled:
        _disabled = True
        print(f"[Q6_K] Triton kernels disabled for this process ({reason}); the dense-weight fallback is used.")


# CUDA launch shape of the decode GEMV (rows per program, warps), MEASURED on the RTX 5070 Ti (sm_120) by tools/ops/bench_gguf_triton_cuda.py (receipt
# outputs/receipts/20261105-160654_nvtp1_gguf_triton_cuda_bench.json): the geometric mean over the model's real shapes of the device time is 26.5 us for
# 4 x 2, 26.7 for 16 x 4, 28.4 for 8 x 2, 29.4 for 8 x 4 (the shape this module had on CUDA before the sweep) and 35.8 for 4 x 4.
_GEMV_CUDA = (4, 2)


def _gemv_rows(n_rows):
    """Rows per program of the decode GEMV. A HIP build: 16 for a wide output (the LM head, the RDNA3 choice), else 8. A CUDA build: the measured row above."""
    if torch.version.hip is None:
        return _GEMV_CUDA[0]
    return 16 if n_rows >= 65536 else 8


def _gemv_warps():
    """Warps per program of the decode GEMV: 4 on a HIP build (as always), the measured row's on a CUDA build."""
    return _GEMV_CUDA[1] if torch.version.hip is None else 4


def gemv(x, raw, n_rows, bias=None, out_dtype=None, weight_dtype=None, bn=None, num_warps=None, num_stages=1):
    m, k = x.shape
    kb = k // QK_K
    out = torch.empty((m, n_rows), device=x.device, dtype=out_dtype or x.dtype)
    bn = bn or _gemv_rows(n_rows)
    nw = num_warps or _gemv_warps()
    grid = (triton.cdiv(n_rows, bn), m)
    _gemv_q6k_kernel[grid](
        x, raw, bias if bias is not None else out, out,
        n_rows, kb, x.stride(0), out.stride(0),
        BN=bn, HAS_BIAS=bias is not None,
        num_warps=nw, num_stages=num_stages
    )
    return out


def dequantize(raw, n_rows, n_cols, dtype):
    out = torch.empty((n_rows, n_cols), device=raw.device, dtype=dtype)
    bn = 8
    kb = n_cols // QK_K
    grid = (triton.cdiv(n_rows, bn), kb)
    _dequant_q6k_kernel[grid](raw, out, n_rows, kb, BN=bn, num_warps=4, num_stages=1)
    return out


def embedding(ids, raw, n_rows, n_cols, dtype):
    flat = ids.reshape(-1)
    out = torch.zeros((flat.numel(), n_cols), device=raw.device, dtype=dtype)
    if flat.numel():
        _embed_q6k_kernel[(flat.numel(), n_cols // QK_K)](flat, raw, out, n_rows, n_cols // QK_K, BN=2, num_warps=2, num_stages=1)
    return out.reshape(*ids.shape, n_cols)


def linear(x, raw, n_rows, bias=None, out_dtype=None, weight_dtype=None):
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

# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""Host side of the from-scratch HIP/WMMA flash attention for RDNA3 (kernel source: app/kernels/src/flash_rdna3.hip, shipped inside the
`wangp_wmma` extension next to the Argon int8 GEMM). Extracted into Zethus from Wan2GP `shared/kernels/hip_flash.py`.

Why it exists
-------------
The Triton kernel it replaces (Wan2GP triton_attention.py) tops out at ~55 TFLOP/s on gfx1100 because Triton's AMD backend spills the
K/V tiles through LDS with a generic layout and cannot keep one operand of the tensor-core product resident in registers. This kernel
does what the hardware wants instead (head_dim 128, bf16):

* S^T = K Q^T on `v_wmma_f32_16x16x16_bf16`: the Q^T fragments (64 VGPRs) stay in registers as the B operand for the whole key loop, K tiles
  stream through LDS as the A operand. The accumulator layout of S^T (rows = keys, columns = queries) is the layout the next product wants
  as its B operand, so P goes from the softmax to the P V product through `v_permlanex16` alone - it never touches LDS.
* V is transposed once per call by a small bandwidth-bound prepass (it is the A operand of O^T += V^T P^T), into a scratch the size of V.
* Online softmax in exp2 form with a lazy rescale of the O accumulator (only when the running maximum grew by more than 2^8, a wave-uniform
  branch), one `__syncthreads` per 32-key tile, 16-key softmax/PV sub-tiles so the working set fits in 203 VGPRs without a spill.
* CTAs are ordered in groups of 4 heads (head fastest): at 6240+ tokens a [S, H, 128] tensor is far larger than the TLB reach and the plain
  (query tile, head) order thrashes it on the 512-key cross attention.

Measured on the RX 7900 XTX: 6240x6240x40 heads 10.4 ms vs 15.5 ms (76 TFLOP/s), 24960x24960 163 ms vs 220 ms, cross attention 6240x512
0.87 ms vs 1.4 ms, 24960x512 3.4 ms vs 6.1 ms. Accuracy equals the Triton path's (same bf16 P, fp32 accumulation, bf16 round-to-nearest-even
output).

Provenance
----------
Nothing here is derived from SageAttention, FlashAttention, xformers, FLA, composable_kernel or the vendor bundles. It is the textbook
online-softmax loop written against the RDNA3 WMMA fragment layouts.

`attention()` returns False when the call is outside what the kernel takes (anything but bf16 / head_dim 128 / 16-byte aligned rows, a
missing extension, a launch error) and the caller then runs the reference kernel; ZETHUS_HIP_FLASH=0 (or the Wan2GP name WGP_HIP_FLASH=0)
turns the kernel off.
"""
import os

import torch

_ENABLED = (os.environ.get("ZETHUS_HIP_FLASH", os.environ.get("WGP_HIP_FLASH", "1")) == "1")
HEAD_DIM = 128
_HEAD_GROUP = max(1, int(os.environ.get("ZETHUS_HIP_FLASH_HG", os.environ.get("WGP_HIP_FLASH_HG", "4")) or 4))  # heads per CTA group; see the kernel header
_SCALE_LOG2E = 1.4426950408889634 / (HEAD_DIM ** 0.5)                       # softmax scale folded into the exp2 argument
_state = {"module": None, "checked": False, "failed": False, "reported": False}
stats = {"calls": 0, "declined": 0, "errors": 0}


def _module():
    state = _state
    if not state["checked"]:
        state["checked"] = True
        try:
            try:
                from app.kernels import wangp_wmma          # Zethus layout: app package importable
            except ImportError:
                from . import wangp_wmma                    # loaded as part of the kernels package
            if hasattr(wangp_wmma, "fa_fwd"):
                state["module"] = wangp_wmma
        except Exception:
            state["module"] = None
    return state["module"]


def available():
    return _ENABLED and not _state["failed"] and _module() is not None


def attention(q, k, v, out):
    """Writes softmax(q k^T / sqrt(128)) v into `out` (all four (batch, tokens, heads, 128) bf16 CUDA tensors, last dim contiguous). `out` may
    be `q` itself (every CTA reads its query rows before it stores them) but must not overlap k or v. Returns True when the kernel ran."""
    if not _ENABLED or _state["failed"]:
        return False
    wmma = _module()
    if wmma is None:
        return False
    bf16 = torch.bfloat16
    if q.dtype is not bf16 or k.dtype is not bf16 or v.dtype is not bf16 or out.dtype is not bf16:
        return False
    if q.ndim != 4 or q.shape[-1] != HEAD_DIM or k.ndim != 4 or v.ndim != 4 or out.shape != q.shape:
        return False
    batch, seq_q, heads, _ = q.shape
    seq_k = k.shape[1]
    if (batch * seq_q * heads * seq_k == 0 or k.shape != (batch, seq_k, heads, HEAD_DIM) or v.shape != k.shape
            or seq_q >= 1 << 30 or seq_k >= 1 << 30):
        return False
    qs, ks, vs, os_ = q.stride(), k.stride(), v.stride(), out.stride()
    if qs[3] != 1 or ks[3] != 1 or vs[3] != 1 or os_[3] != 1:
        return False
    # the kernel moves rows with 16-byte vector loads: every row start has to be 16-byte aligned
    for t, s in ((q, qs), (k, ks), (v, vs)):
        if (t.data_ptr() | (s[0] * 2) | (s[1] * 2) | (s[2] * 2)) & 15 or not t.is_cuda or t.device != q.device:
            stats["declined"] += 1
            return False
    if not out.is_cuda or out.device != q.device or q.device.index != torch.cuda.current_device():
        return False
    kv_bytes = k.numel() * 2
    for other in (k, v):
        if out.data_ptr() < other.data_ptr() + kv_bytes and other.data_ptr() < out.data_ptr() + out.numel() * 2:
            return False   # writing over k or v would corrupt the tiles still being read
    vt = torch.empty(batch * heads * HEAD_DIM * ((seq_k + 63) // 64 * 64), dtype=bf16, device=q.device)   # V^T scratch, freed stream-ordered
    stream = torch._C._cuda_getCurrentRawStream(q.device.index)
    try:
        status = wmma.fa_fwd(q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(), vt.data_ptr(), batch, heads, seq_q, seq_k,
                             qs[0], qs[1], qs[2], ks[0], ks[1], ks[2], vs[0], vs[1], vs[2], os_[0], os_[1], os_[2],
                             _SCALE_LOG2E, _HEAD_GROUP, stream)
    except Exception as exc:   # pragma: no cover - extension/ABI trouble: stay on the reference path from now on
        status, _state["failed"] = repr(exc), True
    if status != 0:
        _state["failed"] = True
        stats["errors"] += 1
        print(f"[zethus.hip] flash attention kernel failed ({status}); using the reference kernel instead.")
        return False
    stats["calls"] += 1
    if not _state["reported"]:
        _state["reported"] = True
        print(f"[zethus.hip] from-scratch WMMA flash attention is being used (head_dim {HEAD_DIM}, bf16, head group {_HEAD_GROUP}).")
    return True

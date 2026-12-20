# Copyright (c) 2026 the mmgp author - part of Zethus, Zethus Community License 2.0 (see LICENSE.txt)
"""Host side of the from-scratch HIP/WMMA VSA block-sparse attention for RDNA3 (kernel source: _diag/wmma_ext/vsa_sparse_rdna3.hip, built by
_diag/wmma_ext/build_vsa.ps1 into the `zethus_vsa` extension; without the extension the Triton kernel of kernel.py simply stays in place).

`kernel.attend` (Triton) runs the selected key blocks at ~15 TFLOP/s effective on gfx1100: the per-(head, query block) index lists are
gathered with indirect loads and the K tile is loaded transposed through LDS with a generic layout. The HIP kernel is the Veda WMMA
kernel (veda_sparse_rdna3.hip) re-geometried to VSA's lists: one CTA walks the shared list of a 128-token tile for its 128 queries
(block_index builds one list per tile and repeat_interleaves it over the tile's two 64-row blocks), Q^T fragments held in registers
as the B operand of S^T = K Q^T, double-buffered LDS K / V^T tiles. It uses the same flash numerics as the Triton kernel (fp32
online softmax in log2 space, bf16 P, fp32 accumulation) with the rescale taken every 32 keys instead of every 64, so the two agree
to bf16 rounding rather than bit for bit (dev_vsa_hip_probe.py).

`attend()` has the contract of `kernel.attend` and returns True when the HIP kernel ran; WGP_H3_VSA_HIP=0 keeps the Triton kernel.
The first call per device is also checked against the Triton kernel; a result outside bf16 noise turns the HIP kernel off for the
rest of the session.
"""
import os

import torch

from . import kernel

BLOCK = 64
MAX_LIST = 2048                                                           # kept key blocks per (head, query block) the kernel's LDS list holds
_SCALE_LOG2E = 1.4426950408889634 / (128 ** 0.5)
_HEAD_GROUP = max(1, int(os.environ.get("WGP_H3_VSA_HIP_HG", "2") or 2))   # heads per CTA group (bench sweep: HG 1/2/4/7/14/28 = 52.93/51.74/52.01/52.4/52.95/53.58 ms)
_state = {"module": None, "checked": False, "failed": False, "verified": set()}


def _module():
    state = _state
    if not state["checked"]:
        state["checked"] = True
        try:
            from app.kernels import engine_native_module
            module = engine_native_module("vsa")
            state["module"] = module if module is not None and hasattr(module, "vsa_fwd") else None
        except Exception:
            state["module"] = None
    return state["module"]


def usable():
    return os.environ.get("WGP_H3_VSA_HIP", "1") != "0" and not _state["failed"] and _module() is not None


def available(q, k, v, index):
    return (usable() and q.dtype is torch.bfloat16 and k.dtype is q.dtype and v.dtype is q.dtype and q.is_cuda and q.dim() == 3
            and q.shape[2] == 128 and q.shape[0] % BLOCK == 0 and q.is_contiguous() and k.is_contiguous() and v.is_contiguous()
            and k.shape == q.shape == v.shape and index.dtype is torch.int32 and index.is_contiguous()
            and index.shape[2] <= MAX_LIST and (q.data_ptr() | k.data_ptr() | v.data_ptr()) & 15 == 0
            and q.device.index == torch.cuda.current_device())


def make_vt(q):
    """Shared V^T scratch for the launches of one attention call (same V): the transpose prepass of the first launch
    fills it, later launches pass vt_ready=True. Sized heads * 128 * slots bf16."""
    slots, heads, dim = q.shape
    return torch.empty(heads * dim * slots, dtype=torch.bfloat16, device=q.device)


def _launch(q, k, v, index, count, valid_count, out, row_offset, vt=None, vt_ready=False):
    slots, heads, dim = q.shape
    rows = index.shape[1]
    if vt is None:
        vt = make_vt(q)
    stream = torch._C._cuda_getCurrentRawStream(q.device.index)
    return _module().vsa_fwd(q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(), vt.data_ptr(), index.data_ptr(), count.data_ptr(),
                             valid_count.data_ptr(), heads, rows, row_offset, slots, index.shape[2], q.stride(0), index.stride(0),
                             index.stride(1), _SCALE_LOG2E, _HEAD_GROUP, 1 if vt_ready else 0, stream)


def attend(q, k, v, out, index, count, valid_count, row_offset, vt=None, vt_ready=False):
    """Same contract as kernel.attend; returns True when the HIP kernel handled the launch, False to use the Triton kernel.

    One CTA covers two query blocks through their shared list, so the row count and the row offset must be even;
    the caller (attention.py) only offers the kernel for 128-token tiles, whose two blocks share a list by
    construction (tiling.blocks_per_tile == 2 and block_index's repeat_interleave). vt / vt_ready share one V^T
    buffer between the launches of an attention call (see make_vt); a launch that runs with vt_ready=False leaves
    the buffer filled, a declined or failed one does not."""
    if index.shape[1] % 2 or row_offset % 2 or not available(q, k, v, index):
        return False
    device = q.device
    status = _launch(q, k, v, index, count, valid_count, out, row_offset, vt, vt_ready)
    if status != 0:
        _state["failed"] = True
        print(f"[H3][ROCm] VSA HIP sparse attention failed ({status}); using the Triton kernel instead.")
        return False
    if device not in _state["verified"]:
        reference = torch.empty_like(out)
        kernel.attend(q, k, v, reference, index, count, valid_count, row_offset)
        rows = slice(row_offset * BLOCK, (row_offset + index.shape[1]) * BLOCK)
        diff = (out[rows].float() - reference[rows].float()).norm() / reference[rows].float().norm().clamp_min(1e-12)
        cos = torch.nn.functional.cosine_similarity(out[rows].float().flatten(), reference[rows].float().flatten(), dim=0)
        good = bool(torch.isfinite(out[rows]).all()) and float(diff) < 2e-2 and float(cos) > 0.9999
        _state["verified"].add(device)
        if good:
            print(f"[H3][ROCm] VSA sparse attention runs on the from-scratch HIP/WMMA kernel "
                  f"(relative L2 against the Triton kernel {float(diff):.2e}, cosine {float(cos):.6f}).")
        else:
            _state["failed"] = True
            print(f"[H3][ROCm] VSA HIP sparse attention declined: differs from the Triton kernel "
                  f"(relative L2 {float(diff):.2e}, cosine {float(cos):.6f}); using the Triton kernel.")
            out.copy_(reference)
    return True

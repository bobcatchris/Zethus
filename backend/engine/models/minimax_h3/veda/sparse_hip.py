# Copyright (c) 2026 the mmgp author - part of Zethus, Zethus Community License 2.0 (see LICENSE.txt)
"""Host side of the from-scratch HIP/WMMA Veda block-sparse attention for RDNA3 (kernel source: _diag/wmma_ext/veda_sparse_rdna3.hip, built by
_diag/wmma_ext/build_veda.ps1 into the `zethus_veda` extension next to `zethus_wmma`; without the extension the Triton kernel simply stays in place).

`sparse_bf16.attend` (Triton) runs the selected key tiles at ~49 TFLOP/s effective on gfx1100: the Triton AMD backend spills the K/V tiles through
LDS with a generic layout and cannot keep Q^T in registers as the B operand of S^T = K Q^T. The HIP kernel is the dense flash kernel of
`shared/kernels/hip_flash.py` with its key loop driven by the compact per-(head, query tile) lists that `preprocess.indices` builds. It uses the
same selection and the same bf16 P / fp32 accumulation, and reproduces the rounding steps of the Triton kernel one for one (separately rounded
scale and subtraction, the same row-sum order, round-to-nearest-even P, IEEE division), so its output is BIT-IDENTICAL to `sparse_bf16.attend`.
That is what makes it shippable: Veda chooses the tiles of the next layer and step with a discrete top-k of this output, and a kernel that was
only 5e-5 off in relative L2 drifted the final latents to cosine 0.95-0.98. Checked with dev_veda_hip_probe.py (0 differing bits), with
dev_veda_hip_sweep.py (108 randomised selections with ragged tiles and flat to peaky logits: 0 of 603 M elements differ) and with
WGP_H3_VEDA_HIP_AUDIT over all ~2,900 launches of a 20-step 832x480x124 run (0 differing elements); the final video and audio latents of a whole run
on this kernel are bit-identical to those of the same tree on the Triton kernel. It takes 0.70-0.73 of the Triton kernel's time in the probe (3.75
against 5.3-5.4 ms for 14 heads, 80 against 57 TFLOP/s effective: 220 VGPRs, no spill, 42 KB of LDS, 3 CTAs per WGP), 0.23 s of a 7.45 s denoise step
in the pipeline (launches of 14 heads, see rocm_tuning._install_veda).

`available()` is the contract of `sparse_bf16.available` plus the extension being present and the problem fitting the kernel's list buffer;
`attend()` has the contract of `sparse_bf16.attend`. WGP_H3_VEDA_HIP=0 keeps the Triton kernel. The first call per device is also checked
against the Triton kernel; a result outside bf16 noise turns the HIP kernel off for the rest of the session.
"""
import os

import torch

from . import sparse_bf16

TILE = 128
MAX_LIST = 256                                                            # kept tiles per (head, query tile) the kernel's LDS list holds
_SCALE_LOG2E = 1.4426950408889634 / (128 ** 0.5)
_HEAD_GROUP = max(1, int(os.environ.get("WGP_H3_VEDA_HIP_HG", "14") or 14))   # heads per CTA group (dev_veda_hip_probe.py: 14 heads, group 1 -> 4.13, 7 -> 3.81, 14 -> 3.79 ms; 28 heads, 14 -> 7.95, 28 -> 8.06)
_state = {"module": None, "checked": False, "failed": False, "verified": {}}
# Diagnostic, off by default: WGP_H3_VEDA_HIP_AUDIT=N runs every N-th launch on the Triton kernel as well and compares the bf16 bits of the rows that are
# read; what differs (and a running total every 100 audited launches) goes to WGP_H3_VEDA_HIP_AUDIT_FILE, or to stdout without it.
_AUDIT_EVERY = int(os.environ.get("WGP_H3_VEDA_HIP_AUDIT", "0") or 0)
_AUDIT_FILE = os.environ.get("WGP_H3_VEDA_HIP_AUDIT_FILE", "")
_audit_stats = {"launches": 0, "audited": 0, "differing": 0, "elements": 0}


def _module():
    state = _state
    if not state["checked"]:
        state["checked"] = True
        try:
            from app.kernels import engine_native_module
            module = engine_native_module("veda")
            state["module"] = module if module is not None and hasattr(module, "veda_fwd") else None
        except Exception:
            state["module"] = None
    return state["module"]


def usable():
    return os.environ.get("WGP_H3_VEDA_HIP", "1") != "0" and not _state["failed"] and _module() is not None


def available(q, k, v):
    return (usable() and sparse_bf16.available(q, k, v) and q.shape[0] // TILE <= MAX_LIST
            and (q.data_ptr() | k.data_ptr() | v.data_ptr()) & 15 == 0 and q.device.index == torch.cuda.current_device())


def _launch(q, k, v, index, count, valid_count, out):
    slots, heads, dim = q.shape
    n_tiles = slots // TILE
    vt = torch.empty(heads * dim * slots, dtype=torch.bfloat16, device=q.device)       # V^T scratch, freed stream-ordered
    stream = torch._C._cuda_getCurrentRawStream(q.device.index)
    return _module().veda_fwd(q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(), vt.data_ptr(), index.data_ptr(), count.data_ptr(),
                              valid_count.data_ptr(), heads, n_tiles, q.stride(0), index.stride(0), index.stride(1), _SCALE_LOG2E,
                              _HEAD_GROUP, stream)


def _audit(q, out, count, valid_count, reference):
    """Bit comparison of the HIP output with the Triton kernel's over the rows that are read (WGP_H3_VEDA_HIP_AUDIT)."""
    slots, heads, dim = q.shape
    n_tiles = slots // TILE
    stats = _audit_stats
    stats["audited"] += 1
    rows = (torch.arange(slots, device=q.device) % TILE)[:, None] < valid_count.repeat_interleave(TILE)[:, None]
    bits_hip, bits_triton = out.view(torch.int16), reference.view(torch.int16)
    diff = (bits_hip != bits_triton) & rows[:, :, None]
    n = int(diff.sum())
    lines = []
    if n:
        stats["differing"] += 1
        stats["elements"] += n
        pattern = (bits_hip.int() - bits_triton.int()).abs()[diff]
        pairs = diff.view(n_tiles, TILE, heads, dim).any(dim=3).any(dim=1).nonzero()          # (tile, head) pairs with a differing element
        kept = count[pairs[:, 1], pairs[:, 0]]
        ragged = valid_count[pairs[:, 0]] < TILE
        first = " ".join(f"(tile {t}, head {h}, kept {int(count[h, t])}, valid {int(valid_count[t])})" for t, h in pairs[:6].tolist())
        lines.append(f"launch {stats['launches']}: {n} differing elements ({n / diff.numel():.2e}), max bf16 pattern diff {int(pattern.max())}, "
                     f"{pairs.shape[0]} (tile, head) pairs ({int(ragged.sum())} on ragged tiles), kept tiles min/median/max "
                     f"{int(kept.min())}/{int(kept.median())}/{int(kept.max())}; first: {first}")
    if lines or stats["audited"] % 100 == 0:
        lines.append(f"audited {stats['audited']} of {stats['launches']} launches: {stats['differing']} differ, {stats['elements']} differing elements")
        text = "\n".join(lines)
        if _AUDIT_FILE:
            with open(_AUDIT_FILE, "a", encoding="utf-8") as handle:
                handle.write(text + "\n")
        else:
            print(f"[H3][ROCm] Veda HIP audit: {text}")


def attend(q, k, v, index, count, valid_count):
    """Same contract as sparse_bf16.attend: (slots, heads, 128) bf16 q/k/v, int32 index (heads, tiles, tiles) and count (heads, tiles),
    valid_count (tiles) real rows per tile. Returns the attention output, bf16 (slots, heads, 128)."""
    device = q.device
    if index.dtype is not torch.int32 or count.dtype is not torch.int32 or valid_count.dtype is not torch.int32 or not index.is_contiguous():
        return sparse_bf16.attend(q, k, v, index, count, valid_count)
    out = torch.empty_like(q)
    status = _launch(q, k, v, index, count, valid_count, out)
    if status != 0:
        _state["failed"] = True
        print(f"[H3][ROCm] Veda HIP sparse attention failed ({status}); using the Triton kernel instead.")
        return sparse_bf16.attend(q, k, v, index, count, valid_count)
    if device not in _state["verified"]:
        reference = sparse_bf16.attend(q, k, v, index, count, valid_count)
        # rows past a tile's real tokens are padding whose output is never read (scatter drops them)
        rows = (torch.arange(q.shape[0], device=device) % TILE)[:, None] < valid_count.repeat_interleave(TILE)[:, None]
        diff = ((out.float() - reference.float()) * rows[:, :, None]).norm() / (reference.float() * rows[:, :, None]).norm().clamp_min(1e-12)
        good = bool(torch.isfinite(out).all()) and float(diff) < 2e-2
        _state["verified"][device] = good
        if good:
            print(f"[H3][ROCm] Veda sparse attention runs on the from-scratch HIP/WMMA kernel (relative L2 against the Triton kernel {float(diff):.2e}).")
        else:
            _state["failed"] = True
            print(f"[H3][ROCm] Veda HIP sparse attention declined: differs from the Triton kernel (relative L2 {float(diff):.2e}); using the Triton kernel.")
            return reference
    if _AUDIT_EVERY:
        _audit_stats["launches"] += 1
        if _audit_stats["launches"] % _AUDIT_EVERY == 0:
            _audit(q, out, count, valid_count, sparse_bf16.attend(q, k, v, index, count, valid_count))
    return out

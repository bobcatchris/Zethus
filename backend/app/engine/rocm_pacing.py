"""WDDM command pacing, stream flushes and the `hold_blocks` VRAM residency planner.

Standalone extraction of the pacing / residency subsystem of Wan2GP
`models/minimax_h3/rocm_tuning.py` (the H3-specific GEMM/attention hooks stay in
Wan2GP; only the silicon-generic machinery lives here). The extraction map in
ZETHUS_ARCHITECTURE_SPEC.md section 5 calls for exactly this: "launch pacer,
`hold_blocks` logic, and `hipStreamQuery` flushes".

Why pacing exists (verbatim rationale from the source): the host runs a whole
forward ahead of the GPU, and on this stack (Windows/WDDM, a desktop on the same
GPU: the compositor draws every 16.7 ms) the kernels of a long batched
submission run 7-12% slower than the same kernels handed to the GPU every
~7-17 ms of work. Sizing the big launches to those durations and following each
with a `hipStreamQuery` (what makes the runtime submit what it has batched)
recovers the throughput; same kernels, same values, ~10% shorter forwards.

Environment switches (ZETHUS_ names take precedence, Wan2GP WGP_ names honoured):
* ZETHUS_PACE=0                    - pacing off altogether
* ZETHUS_PACE_{QKV,OUT,FC1,FC2,ATTN}_MS - per-launch-duration targets
* ZETHUS_TARGET_VRAM_MB            - dedicated-VRAM cap the held blocks plan against (default 21280 = 20.8 GB on 24 GB)
* ZETHUS_HOLD_MARGIN_MB            - free-VRAM margin left below the held blocks (default 2048)
* ZETHUS_HOLD_BLOCKS=0             - residency planning off
"""
import math
import os

import torch

from .. import config

# Launch pacing: GPU milliseconds a launch of each kind should not exceed.
# fc1's 20 ms is the measured optimum at the 15,055-row H3 shape: 53.1 TFLOP per block split into
# 3 row chunks of ~5,019 rows runs 7.05 s/it end to end, against 7.24 s/it at 5 chunks (12 ms).
PACE = os.environ.get("ZETHUS_PACE", os.environ.get("WGP_H3_PACE", "1")) != "0"
PACE_GEMM_RATE = 92e12      # FLOP/s that turns a product's size into the milliseconds its chunks are sized by (what rocBLAS reaches on these shapes)
PACE_ATTN_RATE = 76e12      # FLOP/s of the HIP flash kernel (app/kernels/hip_flash.py) at the H3 shape
PACE_MS = {name: float(os.environ.get(f"ZETHUS_PACE_{name.upper()}_MS", os.environ.get(f"WGP_H3_PACE_{name.upper()}_MS", default)))
           for name, default in (("qkv", "7"), ("out", "14"), ("fc1", "20"), ("fc2", "14"), ("attn", "17"))}
HOLD_MARGIN_BYTES = config.VRAM_HOLD_MARGIN_MB << 20
_announced = set()


class Cancelled(Exception):
    """Raised out of a paced launch loop when the generation's cancel flag was observed (PRD 5.2: sub-250 ms hardware interrupt)."""


# Set by the engine worker: called after every paced launch chunk (7-20 ms of GPU work); a truthy return aborts the launch loop with
# `Cancelled`. This is what gives cancellation its latency bound — the flag is polled at launch granularity, not step granularity.
cancel_poll = None


def _note(name, text):
    if name not in _announced:
        _announced.add(name)
        print(f"[zethus.rocm] {text}")


# --------------------------------------------------------------- launch pacing
def flush():
    """Hand the kernels the HIP runtime has batched so far to the GPU (`hipStreamQuery` submits them; nothing waits and the result is not
    used). Costs ~15 us of host time; never while a CUDA/HIP graph is being captured. Also polls the worker's cancel flag here, so an
    abort lands within one paced chunk (~7-20 ms) instead of one step."""
    if cancel_poll is not None and cancel_poll():
        raise Cancelled()
    if PACE and not torch.cuda.is_current_stream_capturing():
        torch.cuda.current_stream().query()


def pace_chunks(rows, k, n, kind):
    """Number of row chunks of a (rows, k) @ (k, n) product whose launches stay near PACE_MS[kind] milliseconds each (1 without pacing)."""
    if not PACE:
        return 1
    return max(1, math.ceil(2.0 * rows * k * n / PACE_GEMM_RATE * 1e3 / PACE_MS[kind]))


def paced_matmul(x, w, kind, out=None):
    """`torch.matmul(x, w)` for a 2-D x as launches of ~PACE_MS[kind] ms, flushed one by one (x @ w when pacing is off or x is not 2-D)."""
    chunks = pace_chunks(x.shape[0], x.shape[1], w.shape[1], kind) if x.dim() == 2 else 1
    if chunks == 1:
        out = torch.matmul(x, w) if out is None else torch.matmul(x, w, out=out)
        flush()
        return out
    rows = x.shape[0]
    if out is None:
        out = torch.empty((rows, w.shape[1]), dtype=x.dtype, device=x.device)
    step = -(-rows // chunks)
    for start in range(0, rows, step):
        stop = min(rows, start + step)
        torch.matmul(x[start:stop], w, out=out[start:stop])
        flush()
    return out


def attention_heads_per_launch(seq_q, seq_k, heads):
    """Heads of one flash-attention launch: a multiple of the kernel's 4-head group that takes ~PACE_MS['attn'] ms (all heads when that is
    not fewer)."""
    if not PACE or heads % 4:
        return heads
    ms_per_head = 4.0 * seq_q * seq_k * 128 / PACE_ATTN_RATE * 1e3   # QK^T and PV: 2 x 2*seq_q*seq_k*128 FLOP per head
    step = max(4, 4 * round(PACE_MS["attn"] / ms_per_head / 4))
    return heads if step >= heads else step


def flash_attention(q, k, v, fallback):
    """softmax(q k^T / sqrt(d)) v over (1, tokens, heads, 128) bf16, written over q: the native WMMA kernel in paced head launches,
    `fallback(q, k, v)` (the caller's reference attention, returning the output tensor) when the kernel declines."""
    from ..kernels import hip_flash
    heads = q.shape[2]
    step = attention_heads_per_launch(q.shape[1], k.shape[1], heads)
    if step >= heads:
        if hip_flash.attention(q, k, v, q):
            _note("flash", "attention runs on the from-scratch HIP/WMMA flash kernel.")
            flush()
            return q
        return fallback(q, k, v)
    # launches of `step` heads, each written over its own heads of q (the kernel reads a CTA's query rows before storing them; heads are disjoint)
    for first in range(0, heads, step):
        last = min(heads, first + step)
        if not hip_flash.attention(q[:, :, first:last], k[:, :, first:last], v[:, :, first:last], q[:, :, first:last]):
            if first == 0:
                return fallback(q, k, v)      # declined before anything was written
            q[:, :, first:].copy_(fallback(q[:, :, first:], k[:, :, first:], v[:, :, first:]))   # a later launch declined: dense for the rest
            return q
        flush()
    _note("flash", f"attention runs on the from-scratch HIP/WMMA flash kernel, {step} heads per launch.")
    return q


# --------------------------------------------------------------- VRAM residency (hold_blocks)
def offload_manager(transformer):
    """(MMGP offload object, model id) that streams the blocks of the transformer, (None, None) when it is not offloaded by one."""
    for module in transformer.blocks[0].modules():
        manager = module.__dict__.get("_mm_manager")
        if manager is not None:
            return next(((manager, model_id) for model_id, model in manager.models.items() if model is transformer), (None, None))
    return None, None


def vram_target_bytes():
    """Dedicated-VRAM target the held blocks plan against: app/config.py's 20.8 GB cap on 24 GB cards, scaled down on smaller ones
    (13,280 MB on 16 GB, the Wan2GP default) and never above physical memory."""
    if not torch.cuda.is_available():
        return 0
    _, total = torch.cuda.mem_get_info()
    is_16gb = total < 20 * 1024 ** 3
    default_target_mb = (13280 if is_16gb else config.VRAM_DEDICATED_CAP_MB) if os.name == "nt" else (14336 if is_16gb else 22528)
    target = int(os.environ.get("ZETHUS_TARGET_VRAM_MB", os.environ.get("WGP_H3_TARGET_VRAM_MB", str(default_target_mb)))) << 20
    return min(target, total)


def hold_blocks(manager, model_id):
    """Size the blocks to keep in VRAM so that (peak activations + held weights) stays under the dedicated-VRAM cap with the desktop
    margin free, and lock them in (zero-PCIe streaming for every later step). Must run right after a measuring forward pass."""
    if os.environ.get("ZETHUS_HOLD_BLOCKS", os.environ.get("WGP_H3_HOLD_BLOCKS", "1")) == "0":
        return 0
    torch.cuda.synchronize()
    free, _total = torch.cuda.mem_get_info()
    peak = torch.cuda.max_memory_reserved()
    target_cap = vram_target_bytes()
    # Budget for held blocks while keeping (peak activations + held weights) <= target_cap ...
    budget = max(0, target_cap - peak)
    # ... and respecting physical free VRAM minus the desktop safety margin.
    budget = min(budget, max(0, free - HOLD_MARGIN_BYTES))
    held = manager.hold_blocks(model_id, budget)
    if held:
        _note("hold", f"{len(manager.held_blocks_per_model[model_id])} blocks ({held / 2 ** 30:.1f} GB) of the transformer stay in VRAM between steps "
                      f"(forward peaks at {peak / 2 ** 30:.1f} GB, total targeted: ~{target_cap / 2 ** 30:.1f} GB).")
    return held


def release_held_blocks(transformer):
    """Release all held transformer blocks from VRAM so subsequent stages (e.g. VAE decode) have full VRAM headroom."""
    if transformer is None:
        return
    manager, model_id = offload_manager(transformer)
    if manager is not None and hasattr(manager, "release_held_blocks"):
        if model_id in getattr(manager, "held_blocks_per_model", {}):
            manager.release_held_blocks(model_id)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            _note("release_held", "held transformer blocks released from VRAM before VAE decode.")


def install_residency(transformer):
    """Wrap a transformer's forward so that after the first (measuring) pass of a load, the blocks that fit beside that pass's VRAM peak
    under the 20.8 GB cap are held in VRAM until the model is unloaded; a later pass larger than the sized one gives them back and sizes
    again. Requires the MMGP synchronous-transfer manager (`WGP_SYNC_TRANSFERS=1` profiles)."""
    if os.environ.get("ZETHUS_HOLD_BLOCKS", os.environ.get("WGP_H3_HOLD_BLOCKS", "1")) == "0":
        return
    original = transformer.forward
    sized_for = [0]

    def forward(video_x, audio_x, *args, **kwargs):
        manager, model_id = offload_manager(transformer)
        if manager is None or manager.async_transfers or not hasattr(manager, "hold_blocks") or torch.cuda.is_current_stream_capturing():
            return original(video_x, audio_x, *args, **kwargs)
        work = video_x.numel() + audio_x.numel()
        if model_id in manager.held_blocks_per_model and work > sized_for[0]:
            manager.release_held_blocks(model_id)
        measuring = model_id not in manager.held_blocks_per_model
        if measuring:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        result = original(video_x, audio_x, *args, **kwargs)
        if measuring:
            sized_for[0] = work
            hold_blocks(manager, model_id)
        return result

    transformer.forward = forward


# --------------------------------------------------------------- VRAM telemetry
def vram_probe():
    """(dedicated_used_mb, dedicated_total_mb, shared_mb) for the Zethus GPU. Shared memory comes from the Windows performance counter
   ('GPU Process Memory' is not exposed via torch); it stays 0.0 while no allocation paged out."""
    free, total = torch.cuda.mem_get_info()
    used_mb = (total - free) / (1024 * 1024)
    total_mb = total / (1024 * 1024)
    shared_mb = _shared_gpu_memory_mb()
    return used_mb, total_mb, shared_mb


def _shared_gpu_memory_mb():
    """Dedicated *shared* (paged-out-to-host) GPU memory in MB via the Windows 'GPU Adapter Memory' performance counters; 0.0 when the
    counters are unavailable (non-Windows, remote sessions). This is the number the PRD requires to stay strictly 0.0 MB."""
    if os.name != "nt":
        return 0.0
    try:
        import ctypes
        import subprocess
        # Type: 0 = dedicated, 1 = shared (AMD/Intel unified) adapter memory, per process, aggregated.
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "(Get-Counter '\\\\GPU Adapter Memory(*)\\\\Shared Usage').CounterSamples | Measure-Object -Property CookedValue -Sum | "
             "Select-Object -ExpandProperty Sum"],
            capture_output=True, text=True, timeout=5)
        return float(out.stdout.strip() or 0.0) / 1e6   # bytes -> MB
    except Exception:
        return 0.0

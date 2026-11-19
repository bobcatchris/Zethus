"""WDDM command pacing, stream flushes and the `hold_blocks` VRAM residency planner.

Native pacing and residency subsystem for Project Zethus.
Implements the launch pacer, `hold_blocks` logic, and `hipStreamQuery` flushes
tuned specifically for AMD RDNA3 (gfx1100 / RX 7900 XTX) on Windows WDDM.

Why pacing exists: the host runs a whole forward ahead of the GPU, and on this stack
(Windows/WDDM, a desktop on the same GPU: the compositor draws every 16.7 ms) the
kernels of a long batched submission run 7-12% slower than the same kernels handed
to the GPU every ~7-17 ms of work. Sizing the big launches to those durations and
following each with a `hipStreamQuery` (what makes the runtime submit what it has
batched) recovers the throughput; same kernels, same values, ~10% shorter forwards.

Environment switches:
* ZETHUS_PACE=0                    - pacing off altogether
* ZETHUS_PACE_{QKV,OUT,FC1,FC2,ATTN}_MS - per-launch-duration targets
* ZETHUS_TARGET_VRAM_MB            - dedicated-VRAM cap the held blocks plan against (default 21280 = 20.8 GB on 24 GB)
* ZETHUS_HOLD_MARGIN_MB            - free-VRAM margin left below the held blocks (default 2048)
* ZETHUS_HOLD_BLOCKS=0             - residency planning off
"""
import math
import os
import sys
import threading
import time

from datetime import datetime

import torch

from .. import config
from . import amd_fdinfo, shared_accounting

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
    (13,280 MB on 16 GB) and never above physical memory."""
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
def pinned_registered_mb():
    """MiB of host RAM the memory manager has locked in place for the GPU (rings and pinned blocks), or None before the manager is
    loaded. Read from its own counter without importing it, so a monitor thread never waits on a model load. The vendored engine
    keeps the total in ``mmgp.pinned.total_bytes``; the reference stack's ``mmgp.offload.total_pinned_bytes`` is the fallback."""
    pinned_mod = sys.modules.get("mmgp.pinned")
    total = getattr(pinned_mod, "total_bytes", None)
    if total is None:
        total = getattr(sys.modules.get("mmgp.offload"), "total_pinned_bytes", None)
    return None if total is None else round(total / (1024 * 1024), 1)


def pinned_allocator_mb():
    """MiB of pinned host memory held by the framework's pinned allocator (the staged transfers take their slots from it; blocks are
    rounded up to a power of two and stay cached after use), or None while the GPU runtime is not initialised or the stats fail."""
    try:
        stats = torch.cuda.memory.host_memory_stats_as_nested_dict()
        return round(stats["allocated_bytes"]["current"] / (1024 * 1024), 1) if stats else None
    except Exception:                                           # noqa: BLE001 - telemetry must never kill a job
        return None


def pinned_held_mb():
    """Pinned host memory this process holds, MiB: locked RAM plus the pinned allocator. None when the allocator cannot be read, so
    the guard falls back to the fixed allowance instead of guessing."""
    allocator = pinned_allocator_mb()
    if allocator is None:
        return None
    return allocator + (pinned_registered_mb() or 0.0)


def vram_probe():
    """(dedicated_used_mb, dedicated_total_mb, shared_spill_mb) for the Zethus GPU. Dedicated is the whole device (every process on the
    card counts toward the WDDM paging cliff). The shared figure is this process's *spill*: its shared GPU memory beyond the pinned host
    memory it holds and the runtime floor (engine/shared_accounting.py); the raw reading stays in `last_process_shared_mb`. On a Linux AMD host it is
    this process's evicted VRAM instead, with no allowance (`amd_spill_mb`)."""
    global last_shared_allowance_mb
    free, total = torch.cuda.mem_get_info()
    used_mb = (total - free) / (1024 * 1024)
    total_mb = total / (1024 * 1024)
    if spill_is_evicted_vram():
        # no pinned figure and no floor here: pinned host memory asks for system memory, so it is never in the evicted figure; the query refreshes that figure
        _gpu_memory_counters()
        last_shared_allowance_mb = 0.0
        return used_mb, total_mb, amd_spill_mb()
    held_before = pinned_held_mb()
    raw_mb = _shared_gpu_memory_mb()                            # a ~1.5 s round trip, the allocator moves meanwhile
    held_after = pinned_held_mb()
    last_shared_allowance_mb = shared_accounting.allowance_mb(held_before, held_after)
    return used_mb, total_mb, shared_accounting.spill_mb(raw_mb, held_before, held_after)


# Raw readings of the last counter query, MiB. `last_process_shared_mb` is this process (what the spill is derived from);
# `last_system_shared_mb` is the whole adapter, every process: diagnostic only. A desktop with a browser, a compositor and a few
# Electron apps open holds hundreds of MiB there, none of it ours, so the guard never acts on that figure.
# `last_process_dedicated_mb` is this process's dedicated commit as the OS books it - the runtime's own view
# (`torch.cuda.mem_get_info`) ignores other processes' holds on WDDM and can sit ~2 GB under the OS figure (Z-089).
last_process_shared_mb = 0.0
last_system_shared_mb = 0.0
last_process_dedicated_mb = 0.0
dedicated_sampled = False      # True once a counter query has succeeded: 0.0 before that is not a reading
last_shared_allowance_mb = 0.0      # what the guard let the process hold at the last probe (pinned memory + floor, or the fixed figure)
_shared_probe_failures = 0

# A Linux host with an AMD card (docs/AMD_LINUX_CELL.md): the OS counter is the amdgpu driver's per-process statistics in procfs
# (engine/amd_fdinfo.py), and `last_process_dedicated_mb` above is the process's resident VRAM from it. The same pass reads two more figures:
# `last_process_gtt_mb` (system memory the GPU maps: pinned host buffers, queue rings, anything evicted from VRAM; the closest counterpart of WDDM's
# shared usage, kept as a raw reading and judged by nothing) and `last_process_evicted_vram_mb` (buffers that ask for VRAM and sit elsewhere, None
# when the kernel does not print it). The card has said what a healthy run reads: 0.0 for the core and the worker on every sample of every job of both
# judged sessions (2026-11-05). So the evicted figure is the spill the guard judges there (`amd_spill_mb`, section 4 of the cell page): against 0.0,
# no allowance, no floor, nothing counted as pinned (pinned host memory asks for system memory, so it is never in it). The WDDM-style shared figures above
# stay 0.0 on this host: there is no such counter, and `vram_shared_mb` carries the evicted figure. A kernel that does not print the line gives no reading,
# and a missing reading judges nothing: every event says which (`vram_spill_judged`).
AMD_PROC_ROOT = amd_fdinfo.PROC_ROOT            # a probe points it at a fake /proc tree
last_process_gtt_mb = 0.0
last_process_evicted_vram_mb = None
amd_sampled = False            # True once the amdgpu counter was read in this process

# '\GPU Process Memory(*)\...' lists every process's instances; the pid filter runs on the instance name
# (`pid_<pid>_<label>`), which is how the lease audit reads the same counters. A process with no GPU
# instances matches nothing, so the sums coerce null to 0 and the output is always three numbers.
# Single backslashes: a leading '\\' makes the counter path parse as a machine name and match nothing.
# Dedicated and Shared come from one query: both are needed per sample and the round trip is the expensive part.
# Z-333: `$proc`, not `$pid`. $PID is PowerShell's read-only automatic variable (the host's own pid): assigning it fails
# with VariableNotWritable, `$pid` stays an Int32, `-like ($pid + '_*')` throws a cast error on every sample, and the sums
# coerce to 0 - so this query answered 0 for every process from Z-089 until 2 November, and a guard that armed and counted
# correctly judged nothing (CoreGuard saw 0.0 MB while a core held 1.9 GB). Named after the variable, not the process.
# Z-612 rebuild: ONE Get-Counter call (Z-502's shape, carried over v3). Each call blocks for its one-second sample
# interval (measured: a bare `powershell -NoProfile` 0.10 s, one Get-Counter call 1.38 s, three 3.40 s), so the three
# calls this query used to make cost 3.4 s a round trip, paid inside POST-to-job_started by the Z-412 pre-job gate on
# every native job. The five paths now come from one call and are told apart by their path text. The first three
# figures are what they always were (this pid's dedicated, this pid's shared, the adapter's shared); the fourth is
# the adapter's dedicated total and the fifth the core's (`__CORE__`, a pid_ label or the word none), so one sample
# is also the planner's desktop reading (adapter - this process - core, Z-478) under `record_desktop_sample`.
_SHARED_QUERY = (
    r"$proc = '__PID__'; $core = '__CORE__'; "
    r"$s = (Get-Counter -Counter '\GPU Process Memory(*)\Dedicated Usage','\GPU Process Memory(*)\Shared Usage',"
    r"'\GPU Adapter Memory(*)\Shared Usage','\GPU Adapter Memory(*)\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples; "
    r"$d = $s | Where-Object { $_.Path -like '*gpu process memory(*)\dedicated usage' -and $_.InstanceName -like ($proc + '_*') } | Measure-Object -Property CookedValue -Sum; "
    r"$p = $s | Where-Object { $_.Path -like '*gpu process memory(*)\shared usage' -and $_.InstanceName -like ($proc + '_*') } | Measure-Object -Property CookedValue -Sum; "
    r"$a = $s | Where-Object { $_.Path -like '*gpu adapter memory(*)\shared usage' } | Measure-Object -Property CookedValue -Sum; "
    r"$ad = $s | Where-Object { $_.Path -like '*gpu adapter memory(*)\dedicated usage' } | Measure-Object -Property CookedValue -Sum; "
    r"$c = $s | Where-Object { $_.Path -like '*gpu process memory(*)\dedicated usage' -and $_.InstanceName -like ($core + '_*') } | Measure-Object -Property CookedValue -Sum; "
    r"'{0} {1} {2} {3} {4}' -f ($d.Sum + 0), ($p.Sum + 0), ($a.Sum + 0), ($ad.Sum + 0), ($c.Sum + 0)"
)


_linux_probe_at = 0.0
_linux_probe_lock = threading.Lock()


def own_dedicated_mb(smi_text: str, pid: int) -> float:
    """MiB this pid holds, from ``nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits`` (one 'pid, MiB' row per context;
    a process with no context on the card has no row and holds 0.0; a row whose figure the driver does not report, '[N/A]', is an unreadable
    answer and raises, because 0.0 there would pass for a clean worker). Pure, so a test can feed it a canned answer."""
    total = 0.0
    for row in smi_text.splitlines():
        cells = [cell.strip() for cell in row.split(",")]
        if len(cells) == 2 and cells[0] == str(pid):
            if not cells[1].replace(".", "", 1).isdigit():
                raise ValueError(f"nvidia-smi gives no per-process memory for pid {pid} ({cells[1]!r})")
            total += float(cells[1])
    return total


def _amd_linux() -> bool:
    """A Linux host whose torch runs on an AMD card (the ROCm build): the host the amdgpu procfs counters are read on."""
    return sys.platform.startswith("linux") and bool(getattr(torch.version, "hip", None))


def _amd_linux_gpu_memory_counters():
    """Linux with an AMD card: this process's dedicated GPU memory as the amdgpu driver books it (resident VRAM of the process's DRM files, read from
    procfs in about a millisecond: engine/amd_fdinfo.py), so the pre-job gate and the vram events have a reading to judge. The same pass keeps the
    GTT and evicted-VRAM figures (`last_process_gtt_mb`, `last_process_evicted_vram_mb`); the evicted one is the spill (`amd_spill_mb`, see the comment
    at AMD_PROC_ROOT), and the WDDM-style shared figures returned stay 0.0 because this host has no such counter. A process with no amdgpu DRM file
    open reads 0.0 dedicated, which is an answer (it holds nothing); a kernel that prints no memory lines is a failed query, so a 0.0 never stands in
    for a reading that was not made. The monitor asks several times a second, so a reading younger than a second is reused."""
    global last_process_dedicated_mb, dedicated_sampled, last_process_gtt_mb, last_process_evicted_vram_mb, amd_sampled
    global _shared_probe_failures, _linux_probe_at
    with _linux_probe_lock:
        now = time.monotonic()
        if now - _linux_probe_at < 1.0:
            return last_process_dedicated_mb, last_process_shared_mb, last_system_shared_mb
        _linux_probe_at = now
    try:
        reading = amd_fdinfo.process_memory(os.getpid(), AMD_PROC_ROOT)
        if not reading.memory_reported:
            raise ValueError("the amdgpu fdinfo of this process carries no memory lines")
        last_process_dedicated_mb = reading.vram_mb
        last_process_gtt_mb = reading.gtt_mb
        last_process_evicted_vram_mb = reading.evicted_vram_mb
        dedicated_sampled = amd_sampled = True
    except Exception as exc:                                    # noqa: BLE001 - a probe hiccup must not kill the job
        _shared_probe_failures += 1
        _note("shared_probe", f"GPU memory counter unreadable ({type(exc).__name__}: {exc}); keeping the last readings "
                              f"(dedicated {last_process_dedicated_mb:.1f} MB)")
    return last_process_dedicated_mb, last_process_shared_mb, last_system_shared_mb


def spill_is_evicted_vram() -> bool:
    """True on a Linux AMD host: the spill the guard judges there is the evicted VRAM (see the comment at AMD_PROC_ROOT), not a shared-memory counter."""
    return _amd_linux()


def spill_figure() -> str:
    """What the guard calls the spill on this host, for the words of a cancel: 'evicted VRAM' on a Linux AMD host, 'shared GPU memory' anywhere else."""
    return "evicted VRAM" if spill_is_evicted_vram() else "shared GPU memory"


def amd_spill_mb() -> float:
    """The spill the guard judges on a Linux AMD host: this process's evicted VRAM at the last counter query, MiB, against 0.0. 0.0 while the counter has
    not been read or the kernel does not print the line; `amd_vram_stamp()['vram_spill_judged']` says whether that 0.0 is a reading."""
    return 0.0 if last_process_evicted_vram_mb is None else last_process_evicted_vram_mb


def amd_vram_stamp():
    """The event fields only a Linux AMD host has, `{}` anywhere else (every other host's events keep their shape): the raw GTT and evicted-VRAM
    readings, where they came from, which figure is the spill, and whether the spill judged beside them (`vram_shared_mb`) is a reading: it is the
    evicted figure, so it is one exactly when the kernel printed that line (a 0.0 from a kernel that does not is not a measurement)."""
    if not amd_sampled:
        return {}
    return {"vram_gtt_process_mb": round(last_process_gtt_mb, 1),
            "vram_evicted_process_mb": None if last_process_evicted_vram_mb is None else round(last_process_evicted_vram_mb, 1),
            "vram_counter_source": "amdgpu_fdinfo",
            "vram_spill_figure": "amd-evicted-vram",
            "vram_spill_judged": last_process_evicted_vram_mb is not None}


def _linux_gpu_memory_counters():
    """Linux with an NVIDIA card: this process's dedicated GPU memory as the driver books it (nvidia-smi's per-process figure, about 35 ms), so the
    pre-job gate and the vram events have a reading to judge. There is no WDDM to page into, so the shared figures stay 0.0 and the spill the guard
    judges is 0.0 by construction. The monitor asks several times a second, so a reading younger than a second is reused. A Linux ROCm card reads
    amdgpu's procfs statistics instead (`_amd_linux_gpu_memory_counters`)."""
    global last_process_dedicated_mb, dedicated_sampled, _shared_probe_failures, _linux_probe_at
    if not sys.platform.startswith("linux"):
        return 0.0, 0.0, 0.0
    if getattr(torch.version, "hip", None):
        return _amd_linux_gpu_memory_counters()
    with _linux_probe_lock:
        now = time.monotonic()
        if now - _linux_probe_at < 1.0:
            return last_process_dedicated_mb, last_process_shared_mb, last_system_shared_mb
        _linux_probe_at = now
    try:
        import subprocess
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5, check=True)
        last_process_dedicated_mb = own_dedicated_mb(out.stdout, os.getpid())
        dedicated_sampled = True
    except Exception as exc:                                    # noqa: BLE001 - a probe hiccup must not kill the job
        _shared_probe_failures += 1
        _note("shared_probe", f"GPU memory counter unreadable ({type(exc).__name__}: {exc}); keeping the last readings "
                              f"(dedicated {last_process_dedicated_mb:.1f} MB)")
    return last_process_dedicated_mb, last_process_shared_mb, last_system_shared_mb


def _gpu_memory_counters():
    """Dedicated and shared GPU memory of THIS process (plus the adapter-wide shared figure), MiB, from the
    Windows performance counters. A probe that cannot be read is reported once and the last values are kept
    (never silently 0.0); non-Windows hosts have no WDDM paging, so the shared figures read 0.0 there (a Linux NVIDIA host still
    reads its dedicated figure, from nvidia-smi, and a Linux AMD host from amdgpu's procfs statistics: ``_linux_gpu_memory_counters``).

    The two views this feeds disagree by design (docs/VRAM_WDDM_NOTES.md): after a model cycle plus the
    Z-034 idle unload, the runtime's mem_get_info view returns to the context baseline (~409 MB) while the
    OS per-process commit stays at ~3570-3822 MB - the HIP runtime retains its committed segments for reuse
    by this process and only process exit returns them to the OS. The guard judges max(runtime, OS) and
    every vram event carries both (worker._vram_monitor, Z-089)."""
    global last_system_shared_mb, last_process_shared_mb, last_process_dedicated_mb, _shared_probe_failures
    global dedicated_sampled
    if os.name != "nt":
        return _linux_gpu_memory_counters()
    try:
        import subprocess
        core = core_pid()
        query = (_SHARED_QUERY.replace("__PID__", "pid_" + str(os.getpid()))
                               .replace("__CORE__", "none" if core is None else "pid_" + str(core)))
        read_at = datetime.now().astimezone().isoformat(timespec="milliseconds")   # Z-612: the sample's wall clock
        _q0 = time.monotonic()
        out = subprocess.run(["powershell", "-NoProfile", "-Command", query],
                             capture_output=True, text=True, timeout=10)
        read_s = round(time.monotonic() - _q0, 2)                                  # Z-612: the sample's query duration
        tokens = [float(token) for token in out.stdout.split()]
        dedicated_bytes, process_bytes, system_bytes = tokens[:3]
        last_process_dedicated_mb = dedicated_bytes / (1024 * 1024)
        dedicated_sampled = True
        last_process_shared_mb = process_bytes / (1024 * 1024)
        last_system_shared_mb = system_bytes / (1024 * 1024)
        if len(tokens) >= 5:                                    # Z-612: the same sample is the planner's desktop reading
            record_desktop_sample(tokens[3], dedicated_bytes + tokens[4], read_at=read_at, read_s=read_s)
    except Exception as exc:                                    # noqa: BLE001 - a probe hiccup must not kill the job
        _shared_probe_failures += 1
        _note("shared_probe", f"GPU memory counter unreadable ({type(exc).__name__}: {exc}); keeping the last readings "
                              f"(dedicated {last_process_dedicated_mb:.1f} MB, shared {last_process_shared_mb:.1f} MB)")
    return last_process_dedicated_mb, last_process_shared_mb, last_system_shared_mb


def _shared_gpu_memory_mb():
    """MiB of *shared* GPU memory held by THIS process (the spill's raw figure). Kept for callers that only
    want the shared figure; the query now also refreshes the dedicated reading."""
    _gpu_memory_counters()
    return last_process_shared_mb


# --- the native core's own OS footprint (Z-143) -----------------------------------------------
# A hybrid job's heaviest allocations live in the zethus-core.exe process, not this one, so the
# receipts need that process's WDDM figures beside the engine's own. Everything here is a no-op
# (no query, no scan) while no core is running - the common case on legacy routes.
_core_pid = None
last_core_dedicated_mb = 0.0
last_core_shared_mb = 0.0
core_sampled = False              # True once a core counter query has succeeded
_core_query_t = 0.0               # rate limit: the counter query is a ~1.5 s round trip
CORE_MIN_QUERY_INTERVAL_S = 3.0
# Z-298: the guard counts samples and judges how old a reading is, so every successful query is stamped: `core_query_seq` counts them,
# `last_core_taken_at` is time.monotonic() when the last one returned (0.0 = never) and `last_core_query_pid` is the process it read. The core's
# probe thread writes these and the monitor thread reads them, so they move together under `_core_lock`. A failed query changes none of them.
_core_lock = threading.Lock()
core_query_seq = 0
last_core_taken_at = 0.0
last_core_query_pid = None
# A Linux AMD host reads the core the way it reads this process (see AMD_PROC_ROOT): the raw GTT and evicted-VRAM figures ride on the event, and a query
# that read the evicted figure is stamped for the guard like any other (`core_query_seq`, `last_core_taken_at`, `last_core_query_pid`), with that figure in
# `last_core_shared_mb`, the slot the guard's reading carries its judged number in (CoreGuard(figure="evicted") judges it against 0.0). A query that read no
# evicted line stamps nothing, so `core_reading()` stays None and the guard says `unmeasured`: neither clean nor spilling. A reading that judges nothing
# must not read as the guard having looked and found nothing.
last_core_gtt_mb = 0.0
last_core_evicted_vram_mb = None
AMD_CORE_QUERY_INTERVAL_S = 1.0   # the core's procfs read costs about a millisecond (the Windows counter is a ~1.5 s round trip), so it is asked more often
CORE_RESCAN_INTERVAL_S = 2.0      # while no core is known, the process table is searched at most this often
_core_search_at = -CORE_RESCAN_INTERVAL_S


def _amd_linux_core_pid():
    """The pid of this host's native core on a Linux AMD host: the one ``zethus-core`` with an amdgpu DRM file open (amd_fdinfo.find_core; the
    NVIDIA lane's core is also a zethus-core, and the card tells them apart). Cached and re-checked by name on every call (pid reuse happens on
    Linux too), searched again at most every CORE_RESCAN_INTERVAL_S while there is none. Two candidates are not guessed between: None, said once."""
    global _core_pid, _core_search_at
    if _core_pid is not None and amd_fdinfo.process_name(_core_pid, AMD_PROC_ROOT) == "zethus-core":
        return _core_pid
    _core_pid = None
    now = time.monotonic()
    if now - _core_search_at < CORE_RESCAN_INTERVAL_S:
        return None
    _core_search_at = now
    try:
        found = amd_fdinfo.find_core("zethus-core", AMD_PROC_ROOT, uid=os.getuid())
    except OSError:
        return None
    if found.pid is None and found.candidates:
        _note("core_ambiguous", f"{found.reason}: not guessing which is this engine's core, so its GPU figures are left out of the events")
    _core_pid = found.pid
    return _core_pid


def _amd_linux_core_memory(pid):
    """(dedicated_mb, judged_mb) of the core on a Linux AMD host: its resident VRAM, and its evicted VRAM (the judged figure; see AMD_PROC_ROOT, kept in
    the slot the Windows reading calls shared). The raw GTT and evicted readings are kept beside them. A query that read the evicted line is stamped for the
    guard (count, time, pid) together with the figures, in one step under the lock; one that did not is not, and a failed one changes nothing."""
    global last_core_dedicated_mb, last_core_shared_mb, last_core_gtt_mb, last_core_evicted_vram_mb, core_sampled
    global core_query_seq, last_core_taken_at, last_core_query_pid
    try:
        reading = amd_fdinfo.process_memory(pid, AMD_PROC_ROOT)
        if not reading.memory_reported:
            raise ValueError("the amdgpu fdinfo of this process carries no memory lines")
        with _core_lock:
            last_core_dedicated_mb = reading.vram_mb
            last_core_gtt_mb = reading.gtt_mb
            last_core_evicted_vram_mb = reading.evicted_vram_mb
            core_sampled = True
            if reading.evicted_vram_mb is not None:
                last_core_shared_mb = reading.evicted_vram_mb
                core_query_seq += 1
                last_core_taken_at = time.monotonic()
                last_core_query_pid = pid
    except Exception as exc:                                    # noqa: BLE001 - telemetry must never kill a job
        _note("core_probe", f"core {pid} GPU counters unreadable ({type(exc).__name__}: {exc}); keeping the last readings")
    return last_core_dedicated_mb, last_core_shared_mb


# Z-478: the desktop's share of the card at a job's start, for the native bank's plan (config.native_bank_live_cap_mb). The adapter's dedicated total is every process
# together (gpu_lease.adapter_dedicated_mb, Z-336); this process's and the core's own rows are taken off it, so what is left is what is not ours: the compositor, the browser,
# whatever else holds the card. One PowerShell round trip (about 1.5 s), run once per native job of a family that has a demand curve. Single backslashes in the counter
# paths and no variable named `$pid` (see _SHARED_QUERY).
_TOP_HOLDERS = 5        # Z-547: how many processes the one query reports beside the figure (no second round trip)
_HOLDER_KEEP = 3        # Z-547 (b): how many of them a plan carries, after the rows over the adapter are set aside
# Z-547 (a): every number crosses this boundary as an INTEGER of BYTES and no MiB is formatted here, so no decimal
# separator is ever the PowerShell side's to choose. `-f` prints a decimal comma under a comma locale, which made the
# extra tokens able to destroy the plan's figure; `[math]::Round` is gone with them and the MiB are computed in Python.
_DESKTOP_QUERY = (
    # Z-612 rebuild: one Get-Counter call samples BOTH counters (Z-502's shape; two calls cost 2.4 s, one 1.4 s).
    # The adapters' dedicated row is the first figure, our own rows' sum the second, exactly the two-token prefix
    # v3's fresh parse reads; the holders ride in the third token after them and cannot reach the figure.
    r"$s = (Get-Counter -Counter '\GPU Adapter Memory(*)\Dedicated Usage','\GPU Process Memory(*)\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples; "
    r"$a = $s | Where-Object { $_.Path -like '*gpu adapter memory(*)\dedicated usage' } | Measure-Object -Property CookedValue -Sum; "
    r"$o = $s | Where-Object { $_.Path -like '*gpu process memory(*)\dedicated usage' -and $_.InstanceName -match '^pid_(__PIDS__)_' } | Measure-Object -Property CookedValue -Sum; "
    r"$t = $s | Where-Object { $_.Path -like '*gpu process memory(*)\dedicated usage' } | Sort-Object -Property CookedValue -Descending | Select-Object -First __TOP__ | "
    r"ForEach-Object { '{0}:{1}' -f ($_.InstanceName -replace '^pid_(\d+)_.*$', '$1'), [long]$_.CookedValue }; "
    r"'{0} {1} {2}' -f [long]($a.Sum + 0), [long]($o.Sum + 0), ($t -join ',')"
)


def desktop_dedicated_mb():
    """MiB of the card's dedicated memory held by everything but this process and the native core, read now; None when it cannot be read (a non-Windows host, a counter
    that fails or answers nothing): the caller (engine_bridge._bank_desktop_mb) then fails closed on Windows, and says so. Never a guess.

    Z-547: this is `desktop_reading()["mb"]`, so the read that produces the plan's figure is the read that leaves the
    stash. Answering here and stashing in another function is how the second version would have shipped three fields
    that are always empty: `_bank_desktop_mb` calls THIS, never `desktop_reading`, so a stash filled only there would
    never be filled at all. The answer, the fail-closed cases and the single round trip are unchanged."""
    return desktop_reading()["mb"]


_LAST_READING: dict | None = None       # Z-547: the last `desktop_reading()`, a NEW dict per read, never mutated


# Z-612 (the Z-502 sampler, rebuilt on v3): every worker counter query (the pre-job gate's, the in-job monitor's,
# the idle sample's) is ALSO a desktop reading - adapter - this process - core, the very figure the fresh query
# computes - so `desktop_reading` serves the newest one no older than DESKTOP_SAMPLE_MAX_AGE_S and only reads fresh
# when there is none. The served figure is bit for bit the plan's (the samplers feed it through fail-closed too), and
# the reading carries how old it was at the moment it was handed out (sample_age_s), so a reader can tell a query
# made for this job from one borrowed from the gate.
DESKTOP_SAMPLE_MAX_AGE_S = float(os.environ.get("ZETHUS_DESKTOP_SAMPLE_MAX_AGE_S", "10"))
last_desktop_mb = None            # MiB, from the newest counter query that carried the adapter total; None = never
last_desktop_adapter_mb = None    # the same sample's adapter row, MiB (None = never)
last_desktop_own_mb = None        # the same sample's this-process-plus-core rows, MiB (None = never)
last_desktop_own_pids: list[int] = []   # the pids that sample subtracted
last_desktop_taken_at = 0.0       # time.monotonic() of that query's return (the snapshot's age anchor)
last_desktop_read_at = None       # the sample's wall clock, ISO 8601 with offset
last_desktop_read_s = None        # the sample's query duration, two decimals
last_served_taken_at = None       # time.monotonic() of the query behind the reading last handed out


def _set_served(taken_at):
    """Record the monotonic moment of the counter query behind the reading `desktop_reading` is handing out
    (a fresh read: when the query returned; a served sample: when its query returned). `desktop_sample_age_s`
    reads this."""
    global last_served_taken_at
    last_served_taken_at = taken_at


def desktop_sample_age_s():
    """Z-612: seconds since the counter query behind the reading last handed out was taken (a served sample, or the
    fresh read this function's caller just made), or None before the first hand-out. A receipt stamp taken when the
    plan is made can carry this beside it so the stamp is not read as the moment the counter was."""
    if last_served_taken_at is None:
        return None
    return round(max(0.0, time.monotonic() - last_served_taken_at), 2)


def record_desktop_sample(adapter_bytes, own_bytes, taken_at=None, read_at=None, read_s=None, own_pids=None):
    """Z-612: keep one counter query's desktop reading (adapter dedicated - this process - core, bytes in, MiB out),
    unless the adapter counter answered nothing (that is no reading, as in `desktop_reading` of a failed query; the
    sampler never overwrites a good reading with a bad one). The worker's counter query calls it; so can a probe
    with a mocked sampler."""
    global last_desktop_mb, last_desktop_adapter_mb, last_desktop_own_mb, last_desktop_own_pids
    global last_desktop_taken_at, last_desktop_read_at, last_desktop_read_s
    if adapter_bytes is None or adapter_bytes <= 0:
        return
    last_desktop_mb = round(max(0.0, adapter_bytes - own_bytes) / 1048576, 1)
    last_desktop_adapter_mb = round(adapter_bytes / 1048576, 1)
    last_desktop_own_mb = round(own_bytes / 1048576, 1)
    last_desktop_own_pids = list(own_pids or [])
    last_desktop_taken_at = time.monotonic() if taken_at is None else taken_at
    last_desktop_read_at = read_at
    last_desktop_read_s = read_s


def desktop_reading() -> dict:
    """One counter read, everything it saw, as a NEW dict: the figure, the adapter row, our own rows, the holders.

    Z-547 (second version, Argon msg-353): the stash lives HERE, where the reading is made, not in a module list
    the dispatch writes into a plan. `desktop_dedicated_mb` delegates to this function, so the ONE read per job is
    also the read that leaves the stash; it keeps its answer, its fail-closed cases and its single round trip, and
    `engine_bridge._bank_desktop_reading` / `_bank_desktop_mb` are untouched. The extended query appends its extra
    fields AFTER the two numbers the old body parsed, so the figure is bit for bit the same number.

        mb          the figure `desktop_dedicated_mb` returns: adapter minus our rows         (the plan uses this)
        adapter_mb  the adapter's own row, every process together                            Z-547 (b)
        own_mb      our rows (this process + the core), what `mb` already took off            Z-547 (b)
        own_pids    the pids those rows were taken for (the W8 poller recomputes offline)      Z-547 (b)
        holders     up to `_HOLDER_KEEP` RAW PROCESS rows no larger than the adapter row;
                    they are still rows, NOT a share: they do not sum to `mb`
        rows_over_adapter  the rows LARGER than the adapter row (dwm): not in its sum at all  Z-547 (b)
        at          `time.monotonic()` when the read was made, so a caller can reject a stale stash

    Every number crosses the PowerShell boundary as an integer of BYTES; the MiB are computed here, so a comma
    decimal separator cannot reach the figure (Z-547 a, Argon msg-354).

    `mb + own_mb == adapter_mb` is the only arithmetic a reader may do. Measured on this machine the process
    rows sum to three times the adapter row (Windows books a shared surface once per process), so a holder can be
    LARGER than the figure beside it; that is why the two are named apart.
    """
    if os.name != "nt":
        return {"mb": None, "adapter_mb": None, "own_mb": None, "own_pids": [], "holders": [],
                "rows_over_adapter": [], "at": time.monotonic(), "snap_at": time.monotonic(),
                "read_at": None, "read_s": None}
    global _LAST_READING
    # Z-612 (the Z-502 serve path, on v3): the freshest sampler reading less than DESKTOP_SAMPLE_MAX_AGE_S old is
    # handed out without any round trip - the same shape a fresh read returns, stamped with how old the snapshot
    # was. It is stashed like a fresh read, so `last_desktop_reading(since=plan_started_at)` finds it for the plan.
    if last_desktop_mb is not None:
        _age = time.monotonic() - last_desktop_taken_at
        if 0.0 <= _age <= DESKTOP_SAMPLE_MAX_AGE_S:
            served = {"mb": last_desktop_mb,
                      "adapter_mb": last_desktop_adapter_mb,
                      "own_mb": last_desktop_own_mb,
                      "own_pids": list(last_desktop_own_pids),
                      "holders": [],                       # the sampler's shared query names no process rows
                      "rows_over_adapter": [],
                      "read_at": last_desktop_read_at,     # the sample's own wall clock, not this call's
                      "read_s": last_desktop_read_s,       # the sample's own query duration
                      "sample_age_s": round(max(0.0, _age), 2),
                      "at": time.monotonic(),              # handed out now: the plan's since-filter passes it
                      "snap_at": last_desktop_taken_at}    # the snapshot is last_desktop_taken_at old
            _LAST_READING = served                         # a NEW dict per serve: no aliasing of the module state
            _set_served(last_desktop_taken_at)
            return served
    pids = [os.getpid()]
    core = core_pid()
    if core is not None:
        pids.append(core)
    query = (_DESKTOP_QUERY.replace("__PIDS__", "|".join(str(p) for p in pids))
                          .replace("__TOP__", str(_TOP_HOLDERS)))
    at = time.monotonic()
    # Z-547 (g): the client wall clock just before the query, and the seconds the query took. The receipt's own stamp
    # is what z502 measured; a plan that carries only a monotonic `at` cannot be matched to the poller's ticks, so a
    # reader had no way to say which reading a figure came from. ISO 8601 with the local offset and milliseconds.
    read_at = datetime.now().astimezone().isoformat(timespec="milliseconds")
    # Z-547 (a): the FIGURE is parsed from the first two tokens in a `try` of its own, exactly as the old body did,
    # and nothing that follows can reach it. The extras get a second `try` with defaults, so a malformed, absent or
    # locale-mangled extra costs the extras and never the plan's number.
    try:
        import subprocess
        _q0 = time.monotonic()
        out = subprocess.run(["powershell", "-NoProfile", "-Command", query],
                             capture_output=True, text=True, timeout=15)
        read_s = round(time.monotonic() - _q0, 2)                # Z-547 (g): how long the query took
        tokens = out.stdout.split()
        adapter_bytes, own_bytes = float(tokens[0]), float(tokens[1])
    except Exception as exc:                                    # noqa: BLE001 - a counter that cannot be read must not stop a job
        _note("desktop_probe", f"adapter dedicated counter unreadable ({type(exc).__name__}: {exc}); the bridge plans the bank as if the desktop held its fail-closed figure")
        return {"mb": None, "adapter_mb": None, "own_mb": None, "own_pids": [], "holders": [],
                "rows_over_adapter": [], "at": at, "snap_at": None, "read_at": None, "read_s": None}
    if adapter_bytes <= 0:
        # the adapter counter answered nothing: no reading, and NO holders - a receipt with holders beside no
        # figure is the silent-zero failure Z-333 names.
        return {"mb": None, "adapter_mb": None, "own_mb": None, "own_pids": [], "holders": [],
                "rows_over_adapter": [], "at": at, "snap_at": None, "read_at": None, "read_s": None}
    mb = round(max(0.0, adapter_bytes - own_bytes) / 1048576, 1)
    # the extras, and only the extras, are at risk from here. There is no separate adapter-MiB token: the adapter
    # row IS adapter_bytes, so the MiB are computed here and no separator can cross the boundary. tokens[2] is the
    # row list; the old two-token shape has none.
    adapter_mb = adapter_bytes / 1048576.0
    rows: list[dict] = []
    try:
        for row in (tokens[2] if len(tokens) > 2 else "").split(","):
            pid_s, _, bytes_s = row.partition(":")
            rows.append({"pid": int(pid_s), "mb": round(float(bytes_s) / 1048576.0, 1)})
    except Exception:                                           # noqa: BLE001 - a malformed row list costs the rows
        rows = []
    # Z-547 (b): a row larger than the adapter row is NOT a holder of the figure - dwm's 5,846 MiB row is not in the
    # adapter's sum at all (Argon, msg-354 item 4, from Z-558: adapter minus every other row is a flat 334.5 MiB), so
    # it would otherwise always take the first slot and tell a reader nothing. Those rows are named apart, not lost.
    holders, over = [], []
    for row in rows:
        (over if row["mb"] > adapter_mb else holders).append(row)
    reading = {"mb": mb,
               "adapter_mb": round(adapter_mb, 1),
               "own_mb": round(own_bytes / 1048576, 1),
               "own_pids": list(pids),                          # the pids this read subtracted (Z-547 b, for the W8 poller)
               "holders": holders[:_HOLDER_KEEP],
               "rows_over_adapter": over,
               "read_at": read_at,                              # Z-547 (g): client wall clock, ISO 8601 with offset
               "read_s": read_s,                                # Z-547 (g): seconds the query took, two decimals
               # Z-612: snap_at is the moment the counter snapshot was taken (the query's return); the plan's age
               # stamp reads how far behind hand-out the snapshot was, so a fresh read reads about 0.0 and a served
               # sample its true age.
               "snap_at": at + read_s,
               "at": at}
    _LAST_READING = reading                                     # a NEW dict per read: nothing aliases a previous one
    _set_served(at + read_s)                                    # Z-612: the hand-out's age anchor (the query's return)
    return reading


def last_desktop_reading(since: float | None = None) -> dict | None:
    """The last reading, or None when there is none or it was taken before `since`.

    Z-547: the dispatch passes its own start time, so a plan never carries process rows from an earlier job; a
    stash older than the job's start reads as no reading at all."""
    if _LAST_READING is None:
        return None
    if since is not None and _LAST_READING.get("at", 0.0) < since:
        return None
    return _LAST_READING


def core_pid():
    """The live ``zethus-core.exe`` pid, cached and re-verified by name (pid reuse is real on Windows);
    None while no core is running. psutil when present, else the cached guess stands. On a Linux AMD host the core is found by
    `_amd_linux_core_pid`; on any other Linux host there is nothing to read it with and the answer is None."""
    global _core_pid
    if os.name != "nt":
        return _amd_linux_core_pid() if _amd_linux() else None
    try:
        import psutil
    except ImportError:
        return _core_pid
    if _core_pid is not None and psutil.pid_exists(_core_pid):
        try:
            if psutil.Process(_core_pid).name().lower() == "zethus-core.exe":
                return _core_pid
        except psutil.Error:
            pass                                   # raced exit; fall through and rescan
    _core_pid = None
    for proc in psutil.process_iter(["name"]):
        if (proc.info.get("name") or "").lower() == "zethus-core.exe":
            _core_pid = proc.pid
            break
    return _core_pid


def core_gpu_memory_mb(min_interval_s: float = CORE_MIN_QUERY_INTERVAL_S):
    """(dedicated_mb, shared_mb) the OS books against zethus-core.exe, from the same per-instance
    counter set the engine's own reading uses. The query is rate-limited (callers poll at 1 Hz);
    between queries the last readings are served. (None, None) when no core is live."""
    global last_core_dedicated_mb, last_core_shared_mb, core_sampled, _core_query_t
    global core_query_seq, last_core_taken_at, last_core_query_pid
    pid = core_pid()
    if pid is None:
        return None, None
    if _amd_linux():
        min_interval_s = min(min_interval_s, AMD_CORE_QUERY_INTERVAL_S)     # a procfs read, not a counter round trip
    now = time.monotonic()
    if now - _core_query_t < min_interval_s:
        return last_core_dedicated_mb, last_core_shared_mb
    _core_query_t = now
    if _amd_linux():
        return _amd_linux_core_memory(pid)
    try:
        import subprocess
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command", _SHARED_QUERY.replace("__PID__", "pid_" + str(pid))],
            capture_output=True, text=True, timeout=10)
        dedicated_bytes, process_bytes, _adapter_bytes = (float(token) for token in out.stdout.split()[:3])
        with _core_lock:                                        # one query's figures, stamp and count land together
            last_core_dedicated_mb = dedicated_bytes / (1024 * 1024)
            last_core_shared_mb = process_bytes / (1024 * 1024)
            core_sampled = True
            core_query_seq += 1
            last_core_taken_at = time.monotonic()
            last_core_query_pid = pid
    except Exception as exc:                                    # noqa: BLE001 - telemetry must never kill a job
        _note("core_probe", f"core {pid} GPU counters unreadable ({type(exc).__name__}: {exc}); keeping the last readings")
    return last_core_dedicated_mb, last_core_shared_mb


def core_reading():
    """The newest successful core counter query, the way the guard reads it (Z-298), or None while there is none:
    ``{"pid", "dedicated_mb", "shared_mb", "taken_at" (time.monotonic()), "seq" (counts the successful queries)}``.

    Served from memory: no query and no process scan, so the monitor's tick never waits on PowerShell. None too when the core that answered is not the one
    running now (it was restarted since): a reading of a dead process is not a reading of this one."""
    with _core_lock:
        if core_query_seq == 0 or last_core_query_pid is None:
            return None
        reading = {"pid": last_core_query_pid, "dedicated_mb": last_core_dedicated_mb, "shared_mb": last_core_shared_mb,
                   "taken_at": last_core_taken_at, "seq": core_query_seq}
    if _core_pid is not None and _core_pid != reading["pid"]:
        return None
    return reading


def core_vram_stamp(min_interval_s: float = CORE_MIN_QUERY_INTERVAL_S, query: bool = True):
    """The vram-event fields for the native core's own footprint: empty dict while no core is live
    (legacy runs keep their event shape), else pid + the two WDDM figures.

    ``query=False`` serves the cached readings and queries nothing: the worker's guard has a probe thread of its own for the core on a job whose route
    puts the core on the hook (Z-298), and the 1 Hz monitor tick must not stall on a ~1.5 s counter query."""
    if core_pid() is None:
        return {}
    dedicated, shared = core_gpu_memory_mb(min_interval_s) if query else (last_core_dedicated_mb, last_core_shared_mb)
    if _amd_linux():
        # this host has no OS shared counter (see AMD_PROC_ROOT), so none is claimed: null, with the readings under their own names; the judged one is
        # `core_evicted_vram_mb`
        return {"core_pid": _core_pid,
                "core_dedicated_mb": round(dedicated, 1),
                "core_shared_mb": None,
                "core_gtt_mb": round(last_core_gtt_mb, 1),
                "core_evicted_vram_mb": None if last_core_evicted_vram_mb is None else round(last_core_evicted_vram_mb, 1),
                "core_sampled": core_sampled}
    return {"core_pid": _core_pid,
            "core_dedicated_mb": round(dedicated, 1),
            "core_shared_mb": round(shared, 1),
            "core_sampled": core_sampled}

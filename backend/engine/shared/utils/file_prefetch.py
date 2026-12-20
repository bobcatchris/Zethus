# Copyright (c) 2026 the mmgp author - part of Zethus, Zethus Community License 2.0 (see LICENSE.txt)
"""Populate the OS page cache with model files ahead of the reader that faults them in.

mmgp loads weights as lazy read-only mappings. Every tensor that a profile does not pin is
therefore faulted in one 4 KB page at a time by whichever copy first touches it, and that
measures ~0.9 GB/s here, against ~2.2 GB/s for a plain sequential read of the same file.
With the Wan i2v 14B setup that is 15.8 GB of transformer read during the pinning pass plus
9.3 GB of bf16 text encoder read inside the first text-encode forward, i.e. ~25 GB of the
critical path read at less than half the achievable rate.

Reading the same files sequentially in background threads, in the order the loader will
consume them, fills the standby list with exactly the pages the faults will ask for, so they
become soft faults served from RAM. Each thread only issues reads, never writes, and keeps one
reusable chunk, so a wrong guess costs nothing but spare I/O during the load.

Measured on the Wan 2.1 i2v 14B / 832x480 / 16 step workload: pinning 16.9 s -> 3.4 s,
t5_encode 9.5 s -> 4.2 s, clip.visual 6.6 s -> 0.9 s, total wall 122.0 s -> 103.3 s.
"""

import os
import threading
import time

from shared.phase_timing import note as _note

CHUNK = 16 << 20

# Set once by wgp.load_models from the config key `prefetch_model_files`, so every call site
# (including the CLIP one in the Wan pipeline) honours the same switch.
DISABLED = os.environ.get("ZETHUS_PREFETCH_MODEL_FILES", "1") == "0"

# The cache this fills is reclaimable, but on a machine too small to hold the files it would just
# evict what mmgp is about to use, so stay out of the way when the working set does not fit.
MAX_RAM_SHARE = 0.6


def _total_ram():
    try:
        import ctypes

        class _Status(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        status = _Status()
        status.dwLength = ctypes.sizeof(_Status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return status.ullTotalPhys
    except Exception:
        pass
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, ValueError, OSError):
        return 0


def _run(paths, chunk, label):
    buffer = bytearray(chunk)
    view = memoryview(buffer)
    started = time.perf_counter()
    moved = 0
    for path in paths:
        try:
            with open(path, "rb", buffering=0) as handle:
                while True:
                    count = handle.readinto(view)
                    if not count:
                        break
                    moved += count
        except OSError as exc:
            # One unreadable file must not abandon the rest of the list.
            _note(f"prefetch[{label}] skipped {os.path.basename(path)}: {exc}")
            continue
    elapsed = time.perf_counter() - started
    if elapsed > 0:
        _note(f"prefetch[{label}] {moved / 2**30:.2f}GB in {elapsed:.2f}s ({moved / 2**30 / elapsed:.2f} GB/s)")


def start(paths, enabled=True, chunk=CHUNK, label="models"):
    """Start one prefetch thread for `paths`. Returns it, or None when there is nothing to do."""
    if not enabled or DISABLED:
        return None
    unique = [p for p in dict.fromkeys(paths) if p]
    sizes = []
    for path in unique:
        try:
            sizes.append(os.path.getsize(path))
        except OSError:
            sizes.append(0)
    # Drop entries that do not exist (a remote provider, an unresolved name) without losing the others.
    unique = [p for p, size in zip(unique, sizes) if size > 0]
    if not unique:
        return None
    total = sum(size for size in sizes if size > 0)
    ram = _total_ram()
    if ram and total > MAX_RAM_SHARE * ram:
        _note(f"prefetch[{label}] skipped: {total / 2**30:.1f}GB does not fit in {ram / 2**30:.1f}GB of RAM")
        return None
    thread = threading.Thread(target=_run, args=(unique, chunk, label), name="zethus-file-prefetch", daemon=True)
    thread.start()
    return thread

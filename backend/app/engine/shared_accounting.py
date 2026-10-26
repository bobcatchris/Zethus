"""How the shared-GPU-memory law reads this process (owner decision, MAILBOX msg-007, Z-026).

    spill = raw process shared memory - allowance
    allowance = pinned host memory the process holds + config.VRAM_SHARED_FLOOR_MB

The pinned part is host RAM the engine's own staged transfers asked for; Windows books it as shared
GPU memory, but it is not a GPU allocation pushed out of VRAM. Anything beyond it and the floor is
read as paging and counts in full. Two readings are taken, one on each side of the performance
counter query (a PowerShell round trip of about 1.5 s during which the allocator keeps moving), and
the larger pinned figure is used: a block freed meanwhile is still in the raw figure, a block added
meanwhile only makes the difference smaller.

When no pinned figure can be read, or the operator set ZETHUS_SHARED_ALLOWANCE_MB, the fixed allowance
of config.VRAM_SHARED_RUNTIME_ALLOWANCE_MB is used instead.

Pure arithmetic and no torch, so the gateway and tools/ops/probe_shared_accounting.py can import it.
"""
from __future__ import annotations

from .. import config


def allowance_mb(held_before_mb, held_after_mb, floor_mb=None, fixed_mb=None, fixed_only=None) -> float:
    """The shared memory this process may hold before it counts as spill, MiB."""
    floor_mb = config.VRAM_SHARED_FLOOR_MB if floor_mb is None else floor_mb
    fixed_mb = config.VRAM_SHARED_RUNTIME_ALLOWANCE_MB if fixed_mb is None else fixed_mb
    fixed_only = config.VRAM_SHARED_ALLOWANCE_OVERRIDDEN if fixed_only is None else fixed_only
    known = [mb for mb in (held_before_mb, held_after_mb) if mb is not None]
    if fixed_only or not known:
        return fixed_mb
    return max(known) + floor_mb


def spill_mb(raw_mb, held_before_mb, held_after_mb, floor_mb=None, fixed_mb=None, fixed_only=None) -> float:
    """The spill the guard judges against 0.0, MiB, never negative."""
    return max(0.0, raw_mb - allowance_mb(held_before_mb, held_after_mb, floor_mb, fixed_mb, fixed_only))


def mode() -> str:
    """'pinned' (the accounting above) or 'fixed' (the operator's override), for the health report."""
    return "fixed" if config.VRAM_SHARED_ALLOWANCE_OVERRIDDEN else "pinned"

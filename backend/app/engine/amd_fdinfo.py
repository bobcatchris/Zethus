"""What a process holds on an AMD card, read from procfs (Linux, amdgpu), and who holds a card.

The Windows engine reads the OS's per-process GPU counters (rocm_pacing._SHARED_QUERY). A Linux host with an AMD card has no such
counter service, but the amdgpu driver prints the same thing per DRM file into procfs: every open DRM file of a process is a symlink
in /proc/<pid>/fd that points at /dev/dri/..., and /proc/<pid>/fdinfo/<fd> carries that file's statistics as ``key: value`` lines
(drm-driver, drm-pdev, drm-client-id, the memory lines, the engine times). The kernel documents the common keys in
Documentation/gpu/drm-usage-stats.rst; the amd-* keys are amdgpu's own.

This module reads only those two procfs paths. It never opens a device node (the symlink is read, not followed), loads no GPU
runtime and imports no torch, so the gateway side may import it, a test may feed it a fake /proc tree, and a monitor may call it
on a card that is busy without being in its way.

What the figures mean on amdgpu (the BOs of one DRM file, by where the buffer lives now):

* ``vram``            resident in VRAM: this process's dedicated GPU memory (the counterpart of WDDM's "Dedicated Usage");
* ``gtt``             resident in GTT, system memory the GPU maps: pinned host buffers, queue rings, and anything evicted from VRAM
                      (the closest counterpart of WDDM's "Shared Usage");
* ``evicted_vram``    buffers that ask for VRAM and sit elsewhere (amd-evicted-vram): the Linux form of "an allocation was pushed out
                      of VRAM". It is 0 while the card has room, which is why it needs no pinned-memory allowance the way the raw GTT
                      figure does. A kernel that does not print it gives None, never 0.

A process may hold several DRM files on one card (the runtime opens one per device it uses, a graphics library another) and may
hand a file to a child, so figures are summed over distinct clients, (drm-pdev, drm-client-id), and not over file descriptors: a dup'ed
descriptor prints the same client twice. Buffers shared between two clients of the same process are counted once in each; the
``shared_vram`` figure says how much of it there is.

Everything that parses is pure. Calibration of what a healthy run reads, and the decision whether any of this judges a job, belong to
the card: see docs/AMD_LINUX_CELL.md.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional

PROC_ROOT = "/proc"
MIB = 1024 * 1024

_UNITS = {"": 1, "b": 1, "kib": 1024, "kb": 1024, "mib": MIB, "mb": MIB, "gib": 1024 * MIB, "gb": 1024 * MIB}
_MAX_FDINFO_BYTES = 65536     # an fdinfo file is a few hundred bytes; the bound only keeps a broken file from being read forever


def parse_size(text: str) -> Optional[int]:
    """Bytes of an fdinfo size value: '4096 KiB' is 4194304, '123' is 123 (no unit means bytes), '0' is 0. None when the text is not a size."""
    parts = text.split()
    if not parts or len(parts) > 2:
        return None
    try:
        number = int(parts[0])
    except ValueError:
        return None
    scale = _UNITS.get(parts[1].lower() if len(parts) == 2 else "")
    if scale is None or number < 0:
        return None
    return number * scale


@dataclass(frozen=True)
class DrmClient:
    """One amdgpu DRM file as the driver reports it. Sizes are bytes."""
    pdev: str                              # drm-pdev, "0000:03:00.0": which card
    client_id: Optional[int]               # drm-client-id: the same for every descriptor of one file
    pasid: Optional[int]                   # the older kernels' identity when there is no client id
    vram_bytes: int
    gtt_bytes: int
    cpu_bytes: int
    evicted_vram_bytes: Optional[int]      # amd-evicted-vram; None when the kernel does not print it
    requested_vram_bytes: Optional[int]    # amd-requested-vram: what the buffers asked for, wherever they are
    shared_vram_bytes: Optional[int]       # drm-shared-vram: buffers with more than one handle
    memory_reported: bool                  # False when no memory line was in the file: the sizes above are then absent, not zero
    approximate: bool = False              # the sizes came from drm-total-* because no resident line was printed

    @property
    def identity(self) -> tuple:
        """What two descriptors of the same file have in common; a file with neither id is its own client (may then count twice)."""
        if self.client_id is not None:
            return (self.pdev, "client", self.client_id)
        if self.pasid is not None:
            return (self.pdev, "pasid", self.pasid)
        return ()


def _fields(text: str) -> dict:
    out = {}
    for line in text.splitlines():
        key, sep, value = line.partition(":")
        if sep:
            out[key.strip()] = value.strip()
    return out


def _size(fields: dict, *keys: str):
    """(bytes, key) of the first of `keys` that is present and a size; (None, None) when none is."""
    for key in keys:
        if key in fields:
            value = parse_size(fields[key])
            if value is not None:
                return value, key
    return None, None


def _int(text) -> Optional[int]:
    try:
        return int(str(text).strip())
    except ValueError:
        return None


def parse_fdinfo(text: str) -> Optional[DrmClient]:
    """The amdgpu client an fdinfo file describes, or None when it is the fdinfo of anything else (another driver, a socket, a plain file).

    Resident sizes come from drm-resident-<region> (the kernel's current keys) or drm-memory-<region> (the older ones); a file that has
    only drm-total-<region> is read from that and marked approximate; a file with none of them is a client with ``memory_reported`` False."""
    fields = _fields(text)
    if fields.get("drm-driver") != "amdgpu":
        return None
    sizes, used_total = {}, False
    for region in ("vram", "gtt", "cpu"):
        value = _size(fields, f"drm-resident-{region}", f"drm-memory-{region}")[0]
        if value is None:
            value = _size(fields, f"drm-total-{region}")[0]
            used_total = used_total or value is not None
        sizes[region] = value
    return DrmClient(
        pdev=fields.get("drm-pdev", ""),
        client_id=_int(fields.get("drm-client-id")),
        pasid=_int(fields.get("pasid")),
        vram_bytes=sizes["vram"] or 0, gtt_bytes=sizes["gtt"] or 0, cpu_bytes=sizes["cpu"] or 0,
        evicted_vram_bytes=_size(fields, "amd-evicted-vram")[0],
        requested_vram_bytes=_size(fields, "amd-requested-vram")[0],
        shared_vram_bytes=_size(fields, "drm-shared-vram")[0],
        memory_reported=any(v is not None for v in sizes.values()),
        approximate=used_total)


@dataclass(frozen=True)
class ProcessMemory:
    """What one process holds, over the distinct amdgpu clients it has open (all of them, or those of one card when a pdev was asked for)."""
    pid: int
    clients: tuple = field(default_factory=tuple)

    @property
    def present(self) -> bool:
        """The process has at least one amdgpu DRM file open (it is on the card at all)."""
        return bool(self.clients)

    @property
    def memory_reported(self) -> bool:
        """True when there is no client (so the answer 'it holds nothing' is a real one) or when at least one client printed memory lines."""
        return not self.clients or any(c.memory_reported for c in self.clients)

    @property
    def approximate(self) -> bool:
        return any(c.approximate for c in self.clients)

    @property
    def vram_bytes(self) -> int:
        return sum(c.vram_bytes for c in self.clients)

    @property
    def gtt_bytes(self) -> int:
        return sum(c.gtt_bytes for c in self.clients)

    @property
    def evicted_vram_bytes(self) -> Optional[int]:
        """Summed over the clients that print it; None when none does."""
        known = [c.evicted_vram_bytes for c in self.clients if c.evicted_vram_bytes is not None]
        return sum(known) if known else None

    @property
    def shared_vram_bytes(self) -> Optional[int]:
        known = [c.shared_vram_bytes for c in self.clients if c.shared_vram_bytes is not None]
        return sum(known) if known else None

    @property
    def vram_mb(self) -> float:
        return self.vram_bytes / MIB

    @property
    def gtt_mb(self) -> float:
        return self.gtt_bytes / MIB

    @property
    def evicted_vram_mb(self) -> Optional[float]:
        evicted = self.evicted_vram_bytes
        return None if evicted is None else evicted / MIB

    @property
    def pdevs(self) -> tuple:
        return tuple(sorted({c.pdev for c in self.clients}))


def process_memory(pid: int, proc_root: str = PROC_ROOT, pdev: Optional[str] = None) -> ProcessMemory:
    """The amdgpu memory process `pid` holds, from its fd and fdinfo directories under `proc_root`.

    Raises FileNotFoundError when the process is gone and PermissionError when its descriptors are not ours to list: a caller that cannot
    read a process must say so and not read 0. A descriptor that closes between the listing and the read is skipped (that is the race of
    reading a live process, not an error). `pdev` keeps the clients of one card ("0000:03:00.0")."""
    base = os.path.join(proc_root, str(pid))
    fd_dir = os.path.join(base, "fd")
    clients: dict = {}
    for name in sorted(os.listdir(fd_dir)):
        try:
            target = os.readlink(os.path.join(fd_dir, name))
        except OSError:
            continue
        if not target.startswith("/dev/dri/"):
            continue
        try:
            with open(os.path.join(base, "fdinfo", name), "r", encoding="utf-8", errors="replace") as handle:
                text = handle.read(_MAX_FDINFO_BYTES)
        except OSError:
            continue
        client = parse_fdinfo(text)
        if client is None or (pdev is not None and client.pdev != pdev):
            continue
        clients.setdefault(client.identity or ("fd", name), client)
    return ProcessMemory(pid=pid, clients=tuple(clients.values()))


def process_name(pid: int, proc_root: str = PROC_ROOT) -> Optional[str]:
    """The kernel's name of the process (comm, at most 15 characters), or None when it is gone."""
    try:
        with open(os.path.join(proc_root, str(pid), "comm"), "r", encoding="utf-8", errors="replace") as handle:
            return handle.read().strip()
    except OSError:
        return None


@dataclass(frozen=True)
class Holder:
    pid: int
    name: Optional[str]
    memory: ProcessMemory


@dataclass(frozen=True)
class HolderScan:
    """Who has an amdgpu DRM file open, by pid; `unreadable` counts the processes whose descriptors could not be listed (not ours), so a caller
    that needs 'nobody holds the card' knows whether the scan could see everybody."""
    holders: tuple
    unreadable: int


def scan_holders(proc_root: str = PROC_ROOT, pdev: Optional[str] = None, skip_pids: tuple = ()) -> HolderScan:
    """Every process with an amdgpu client (on card `pdev` when given). Reads other processes' fd and fdinfo directories, which the kernel lets
    their owner (and root) do; it opens nothing of theirs."""
    holders, unreadable = [], 0
    for pid in sorted(int(entry) for entry in os.listdir(proc_root) if entry.isdigit()):
        if pid in skip_pids:
            continue
        try:
            memory = process_memory(pid, proc_root, pdev)
        except FileNotFoundError:
            continue                                    # exited while the scan ran
        except OSError:
            unreadable += 1
            continue
        if memory.present:
            holders.append(Holder(pid=pid, name=process_name(pid, proc_root), memory=memory))
    return HolderScan(holders=tuple(holders), unreadable=unreadable)


@dataclass(frozen=True)
class CoreSearch:
    """The answer to 'which process is this engine's native core': `pid` when exactly one qualifies, else None with the reason."""
    pid: Optional[int]
    candidates: tuple
    reason: str


def find_core(name: str = "zethus-core", proc_root: str = PROC_ROOT, uid: Optional[int] = None, pdev: Optional[str] = None) -> CoreSearch:
    """The one process called `name` (owned by `uid` when given) that is on an AMD card (`pdev` when given).

    A host runs more than one core when more than one card does (the NVIDIA lane's core is also a zethus-core), so the name alone does not say
    which is this card's; having an amdgpu DRM file open does. Two candidates are not guessed between: a wrong core's memory in a receipt is
    worse than none, so the search answers None and says why. A core that has not opened the card yet is not a candidate yet."""
    wanted = name[:15]                                  # comm is cut at 15 characters
    candidates = []
    for entry in os.listdir(proc_root):
        if not entry.isdigit():
            continue
        pid = int(entry)
        if process_name(pid, proc_root) != wanted:
            continue
        if uid is not None:
            try:
                if os.stat(os.path.join(proc_root, entry)).st_uid != uid:
                    continue
            except OSError:
                continue
        try:
            if not process_memory(pid, proc_root, pdev).present:
                continue
        except OSError:
            continue
        candidates.append(pid)
    candidates.sort()
    if len(candidates) == 1:
        return CoreSearch(candidates[0], tuple(candidates), "one")
    if not candidates:
        return CoreSearch(None, (), "none on an amdgpu card")
    return CoreSearch(None, tuple(candidates), "several (%s)" % ", ".join(str(p) for p in candidates))

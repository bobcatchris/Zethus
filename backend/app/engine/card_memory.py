"""What the card has free right now, read without torch (owner msg-55).

The engine used to judge a run against a RULE: 13,458 MB on a 15.8 GB card (2 GB left to the desktop, never above 85 %), the same
figure whether the desktop holds half a gigabyte or three, and whether or not the card is the whole pool. This module is the other
half of replacing the rule with a reading: how much of the card is free at this minute, and how much of what is not free is the
engine's own core (which gives it back to the next job), so that a run is judged by the memory it can really have.

It reads what the driver prints, the way a person would, and nothing else:

* NVIDIA: ``nvidia-smi`` for the card's total, used and free memory, and its compute-process table for what ``zethus-core`` holds;
* AMD (Linux, amdgpu): the card's ``mem_info_vram_*`` files under sysfs, and the core's resident VRAM from its procfs fdinfo
  (``amd_fdinfo``).

It loads no GPU runtime and imports no torch, so the gateway (which never links the ROCm or CUDA runtime) can ask it for a limits answer, and
the worker can ask it at a job's start. Every reader takes its inputs as arguments (a runner for the command, a sysfs and a proc root), so a
test feeds it canned answers and a fake tree.

A reading that is not a reading is None, never a guess: no tool, a card the process cannot tell from another of the same name, a core whose
own figure cannot be read (a ``[N/A]`` row, an fdinfo with no memory lines, two candidate cores). The caller then keeps the fixed rule, which
is exactly what the engine did before this module existed.
"""
from __future__ import annotations

import os
import re
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional

MIB = 1024 * 1024
CORE_NAME = "zethus-core"
WORKER_FRESH_MB = 256.0         # what the worker that replaces a recycled one holds once it is up (its device context: 222 MiB read on the 5070 Ti, 2026-11-09)
CACHE_TTL_S = 2.0               # a limits answer or a health read reuses a reading younger than this
FAIL_TTL_S = 5.0                # a reading that failed is not retried for this long (a missing tool is not run on every request)
SMI_TIMEOUT_S = 3.0
DRM_ROOT = "/sys/class/drm"
PROC_ROOT = "/proc"
AMD_VENDOR_ID = "0x1002"
AMD_TOTAL_TOLERANCE = 0.06      # the runtime's installed figure and sysfs's differ by a fraction of a percent; another card differs by far more


@dataclass(frozen=True)
class CardReading:
    """The card at one moment, MiB. ``engine_mb`` is what this engine's own core holds of ``used_mb``; ``engine_known`` is False when that
    figure could not be read, and a reading without it is not used (the free figure would count the core's own resident weights as taken).
    ``worker_mb`` is what the Python worker holds (None when no worker was named or its figure could not be read): a worker that holds more
    than ``config.NATIVE_PREJOB_WORKER_RECYCLE_MB`` is replaced before a native job, and the replacement holds only its own context, so what the
    old one held less that context is memory the next run gets."""
    total_mb: float
    used_mb: float
    free_mb: float
    engine_mb: float
    engine_known: bool
    source: str
    taken_at: float
    worker_mb: Optional[float] = None

    @property
    def others_mb(self) -> float:
        """What everything but the engine's core and the worker holds: the desktop, the browser, whatever else is on the card."""
        return max(0.0, self.used_mb - self.engine_mb - (self.worker_mb or 0.0))


def reclaimable_mb(reading: CardReading, recycle_mb: float, fresh_mb: float = WORKER_FRESH_MB) -> float:
    """What the pre-job recycle gives back before a native or hybrid run: when the worker holds more than ``recycle_mb`` it is replaced, and the
    replacement holds ``fresh_mb`` (its own context), so the rest of what it held is free for the run. A worker at or under the line is kept
    and keeps what it holds. 0 when its figure is unknown."""
    if reading.worker_mb is None:
        return 0.0
    held = float(reading.worker_mb)
    if held <= max(0.0, float(recycle_mb)):
        return 0.0
    return max(0.0, held - max(0.0, float(fresh_mb)))


def budget_mb(reading: CardReading, headroom_mb: float, step_mb: float = 128.0, recycle_mb: float = 1024.0, fresh_mb: float = WORKER_FRESH_MB) -> float:
    """What the engine's core may have for one run: the card's free memory, plus what the core already holds (a warm core gives its own weights
    back to the next run), plus what the worker's replacement leaves free (the pre-job recycle, ``reclaimable_mb``), less the headroom kept for
    the desktop, rounded DOWN to ``step_mb`` so a desktop that moves by a few MB does not move a length. Never below 0."""
    raw = max(0.0, float(reading.free_mb) + float(reading.engine_mb) + reclaimable_mb(reading, recycle_mb, fresh_mb) - max(0.0, float(headroom_mb)))
    if step_mb and step_mb > 0:
        raw = (raw // float(step_mb)) * float(step_mb)
    return raw


def describe(reading: CardReading, headroom_mb: float, step_mb: float = 128.0, recycle_mb: float = 1024.0, fresh_mb: float = WORKER_FRESH_MB) -> dict:
    """The reading as the plain fields an event, a limits answer and a probe carry (whole MiB)."""
    return {"source": reading.source,
            "total_mb": round(reading.total_mb), "used_mb": round(reading.used_mb), "free_mb": round(reading.free_mb),
            "engine_mb": round(reading.engine_mb),
            "worker_mb": None if reading.worker_mb is None else round(reading.worker_mb),
            "reclaimable_mb": round(reclaimable_mb(reading, recycle_mb, fresh_mb)),
            "others_mb": round(reading.others_mb),
            "headroom_mb": round(float(headroom_mb)),
            "budget_mb": round(budget_mb(reading, headroom_mb, step_mb, recycle_mb, fresh_mb))}


# ---------------------------------------------------------------------------------------------------------------------------------
# NVIDIA
# ---------------------------------------------------------------------------------------------------------------------------------
def parse_gpu_rows(text: str) -> list[dict]:
    """``nvidia-smi --query-gpu=uuid,name,memory.total,memory.used,memory.free --format=csv,noheader,nounits`` -> one dict per card. A row that does
    not carry three numbers at its end is skipped (``[N/A]`` is not a reading)."""
    rows = []
    for line in (text or "").splitlines():
        cells = [cell.strip() for cell in line.split(",")]
        if len(cells) < 5:
            continue
        try:
            total, used, free = (float(cell) for cell in cells[-3:])
        except ValueError:
            continue
        rows.append({"uuid": cells[0], "name": ",".join(cells[1:-3]).strip(), "total_mb": total, "used_mb": used, "free_mb": free})
    return rows


def parse_app_rows(text: str) -> list[tuple[str, int, Optional[float]]]:
    """``nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader,nounits`` -> ``(gpu uuid, pid, MiB or None)``. The memory is
    None when the driver does not report it (``[N/A]``): an unreadable answer is not 0.0."""
    apps = []
    for line in (text or "").splitlines():
        cells = [cell.strip() for cell in line.split(",")]
        if len(cells) != 3 or not cells[1].isdigit():
            continue
        used = float(cells[2]) if cells[2].replace(".", "", 1).isdigit() else None
        apps.append((cells[0], int(cells[1]), used))
    return apps


def _comm(pid: int, proc_root: str) -> Optional[str]:
    try:
        with open(os.path.join(proc_root, str(pid), "comm"), "r", encoding="utf-8", errors="replace") as handle:
            return handle.read().strip()
    except OSError:
        return None


def _run_smi(args: list[str]) -> str:
    return subprocess.run(["nvidia-smi", *args], capture_output=True, text=True, timeout=SMI_TIMEOUT_S, check=True).stdout


def read_nvidia(hardware: dict, run: Callable[[list[str]], str] = _run_smi, proc_root: str = PROC_ROOT,
                clock: Callable[[], float] = time.monotonic, worker_pid: Optional[int] = None) -> Optional[CardReading]:
    """The NVIDIA card the worker reported, or None. The card is found by the name the runtime gave (a machine with two cards of one name is
    not guessed at: None), or is the only one there is."""
    name = str(hardware.get("gpu") or hardware.get("device") or "").strip()
    gpus = parse_gpu_rows(run(["--query-gpu=uuid,name,memory.total,memory.used,memory.free", "--format=csv,noheader,nounits"]))
    named = [gpu for gpu in gpus if name and gpu["name"] == name]
    candidates = named or (gpus if len(gpus) == 1 else [])
    if len(candidates) != 1:
        return None
    gpu = candidates[0]
    apps = parse_app_rows(run(["--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,nounits"]))
    engine, known = 0.0, True
    worker: Optional[float] = 0.0 if worker_pid is not None else None       # a named worker with no row holds nothing on this card
    for uuid, pid, used in apps:
        if uuid != gpu["uuid"]:
            continue
        if worker_pid is not None and pid == worker_pid:
            worker = None if (used is None or worker is None) else worker + used
        elif _comm(pid, proc_root) == CORE_NAME[:15]:
            if used is None:
                known = False
            else:
                engine += used
    return CardReading(total_mb=gpu["total_mb"], used_mb=gpu["used_mb"], free_mb=gpu["free_mb"], engine_mb=engine, engine_known=known,
                       source="nvidia-smi", taken_at=clock(), worker_mb=worker)


# ---------------------------------------------------------------------------------------------------------------------------------
# AMD (Linux, amdgpu)
# ---------------------------------------------------------------------------------------------------------------------------------
def _read_text(path: str) -> Optional[str]:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            return handle.read().strip()
    except OSError:
        return None


def _read_bytes(path: str) -> Optional[int]:
    text = _read_text(path)
    return int(text) if text is not None and text.isdigit() else None


def amd_cards(drm_root: str = DRM_ROOT) -> list[dict]:
    """Every AMD card sysfs lists with its memory counters: ``pdev`` (the PCI address amdgpu's fdinfo names it by), total and used MiB."""
    cards = []
    try:
        entries = sorted(os.listdir(drm_root))
    except OSError:
        return cards
    for entry in entries:
        if not re.fullmatch(r"card\d+", entry):
            continue
        device = os.path.join(drm_root, entry, "device")
        vendor = _read_text(os.path.join(device, "vendor"))
        total = _read_bytes(os.path.join(device, "mem_info_vram_total"))
        used = _read_bytes(os.path.join(device, "mem_info_vram_used"))
        if vendor is None or vendor.lower() != AMD_VENDOR_ID or not total or used is None:
            continue
        cards.append({"pdev": os.path.basename(os.path.realpath(device)), "total_mb": total / MIB, "used_mb": used / MIB})
    return cards


def read_amd(hardware: dict, drm_root: str = DRM_ROOT, proc_root: str = PROC_ROOT, clock: Callable[[], float] = time.monotonic,
             uid: Optional[int] = None, worker_pid: Optional[int] = None) -> Optional[CardReading]:
    """The AMD card the worker reported, or None. It is the one whose installed memory matches the worker's figure (within
    ``AMD_TOTAL_TOLERANCE``); two that match are not guessed between."""
    from . import amd_fdinfo
    cards = amd_cards(drm_root)
    try:
        wanted = float(hardware.get("total_vram_mb") or 0.0)
    except (TypeError, ValueError):
        wanted = 0.0
    if wanted > 0.0:
        cards = [card for card in cards if abs(card["total_mb"] - wanted) <= AMD_TOTAL_TOLERANCE * wanted]
    if len(cards) != 1:
        return None
    card = cards[0]
    found = amd_fdinfo.find_core(CORE_NAME, proc_root, uid=os.getuid() if uid is None else uid, pdev=card["pdev"])
    engine, known = 0.0, True
    if found.pid is not None:
        memory = amd_fdinfo.process_memory(found.pid, proc_root, card["pdev"])
        if memory.memory_reported:
            engine = memory.vram_mb
        else:
            known = False
    elif found.candidates:
        known = False                       # two cores on the card: whose figure is whose is not guessed
    worker: Optional[float] = None
    if worker_pid is not None:
        try:
            held = amd_fdinfo.process_memory(worker_pid, proc_root, card["pdev"])
            worker = held.vram_mb if held.memory_reported else None
        except OSError:
            worker = None                   # gone, or not ours to list: an unknown figure is not 0.0
    return CardReading(total_mb=card["total_mb"], used_mb=card["used_mb"], free_mb=max(0.0, card["total_mb"] - card["used_mb"]),
                       engine_mb=engine, engine_known=known, source="amdgpu sysfs", taken_at=clock(), worker_mb=worker)


# ---------------------------------------------------------------------------------------------------------------------------------
# The one door
# ---------------------------------------------------------------------------------------------------------------------------------
_cache: dict = {}
_cache_lock = threading.Lock()


def forget() -> None:
    """Drop every cached reading (a test, or a session tool that has just started or stopped a core)."""
    with _cache_lock:
        _cache.clear()


def read(hardware: Optional[dict], *, fresh: bool = False, clock: Callable[[], float] = time.monotonic,
         reader: Optional[Callable[..., Optional[CardReading]]] = None, worker_pid: Optional[int] = None) -> Optional[CardReading]:
    """The card's reading for the worker's hardware block, or None when it cannot be read (see the module note). Cached for ``CACHE_TTL_S``
    (a failure for ``FAIL_TTL_S``) so a page that asks for a length on every change does not run a tool on every request; ``fresh`` skips the
    cache (a job's start reads the card as it is then). ``worker_pid`` names the Python worker whose own holding is read beside the card's.
    ``reader`` replaces the vendor reader (a probe)."""
    if not hardware:
        return None
    backend = str(hardware.get("backend") or "")
    if reader is None:
        reader = {"cuda": read_nvidia, "rocm": read_amd}.get(backend)
        if reader is None:
            return None
    key = (backend, str(hardware.get("gpu") or hardware.get("device") or ""), worker_pid)
    now = clock()
    if not fresh:
        with _cache_lock:
            hit = _cache.get(key)
        if hit is not None and now - hit[0] < (CACHE_TTL_S if hit[1] is not None else FAIL_TTL_S):
            return hit[1]
    try:
        reading = reader(hardware, worker_pid=worker_pid)
    except Exception:                       # noqa: BLE001 - a tool that is missing or slow is "no reading", never a failed request
        reading = None
    if reading is not None and not reading.engine_known:
        reading = None
    with _cache_lock:
        _cache[key] = (now, reading)
    return reading

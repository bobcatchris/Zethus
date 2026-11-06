#!/usr/bin/env python3
"""Runs one device test binary of the native build on an AMD card under Linux, under a lane lock, and writes a receipt.

The AMD counterpart of native/tools/run_gpu_check.py (NVIDIA, Linux) and of native/tools/run_gpu_gemm_check.ps1 (AMD, Windows). Nothing here uses the
Windows counters, tools/ops/gpu_lease.py, nvidia-smi, rocm-smi, amd-smi or rocminfo: the card is read from sysfs and procfs only, and the
only thing that ever opens a device node is the test binary it starts. What it keeps from the others is the discipline:

  0. The card is not touched without a release. The real run, and --status-only, which reads the card, need the token file Temp/GO_9070 (its first
     line starts "go 9070"; the owner's word, copied in by the agent that read it). Without it the script exits 2 before it has read the card.
     --dry-run-with runs a HOST-only binary with no card read, no lock and no lease, to test the script itself.
  1. One process on the card at a time. A flock on Temp/gpu_amd.lock is the lane's lease; the kernel drops it when the holder dies, so a crash
     leaves no stale lock and a live one is never taken over.
  2. It refuses, runs nothing and writes no run receipt (exit 3) when the lock is held, when any other process this user can read has an amdgpu DRM
     file open on the card (amd_fdinfo.scan_holders; --allow-proc names a program, --allow-pid a process), when more VRAM is in use than the readable
     processes account for (--max-unattributed-mib: a process of another user cannot be read, so what it holds shows up as this difference; the display's
     and the kernel's own are a few hundred MiB), or when less than --min-free-mib of VRAM is free. Unreadable processes are counted and reported, and are
     a reason only under --strict-unreadable, since root always has some. A desktop's own graphics clients on a card are DRM clients and are a reason to
     refuse on a card that drives a display: that is on purpose.
  3. The test binary gets ZETHUS_GPU_LEASE_HELD=1 only as a child of this process, so it cannot be set by accident for a manual run. The child runs in
     a memory-capped systemd scope with swap off and at oom_score_adj 1000, so that if anything ever outgrows its cap the kernel takes this process,
     not the desktop or the editor. No cap mechanism available = refuse, unless --no-memory-cap says otherwise. A child that outlives its SIGKILL (a
     wedged card keeps a process in the kernel) is reported HUNG, leaves Temp/gpu_amd.wedged behind, and nothing runs again, or reads as free, while
     that process exists.
  4. The card is selected by the ROCm runtime's own index (derived from the KFD topology: the n-th GPU node) in ROCR_VISIBLE_DEVICES, with
     HIP_VISIBLE_DEVICES=0 over it, and the NVIDIA card is made invisible (CUDA_VISIBLE_DEVICES empty). The script signals only the child it started.
  5. The card's memory is sampled for the whole run (the board's VRAM and GTT every --sample-ms from sysfs, the child's own VRAM, GTT and evicted
     figures from its amdgpu fdinfo beside it) and the receipt records the baseline, the peak and when it happened. A run quick enough to fall between
     two samples says so through the sample count, not through a clean peak.
  6. The receipt in outputs/receipts/ names the run that really took place: the commit and whether the tree was dirty, the sha256 of the test binary
     and of the plugin, the card and the ROCm the plugin was pointed at, the verdict and the counts. Receipts are never deleted.

  7. The binary gets the arguments CTest registers for it (zethus_add_test ... ARGS ..., read from the build tree's CTestTestfile.cmake), so that a receipt
     means what `ctest` means by the test: ltx25_joint_adapter_hip_test is registered with "adapters", and without that filter the binary also runs the
     mock-oriented cases of ltx25_joint_test, which size a pretend device through ZETHUS_MOCK_* variables that only the mock plugin reads (the first run on
     this card ran all 52 and 7 of them failed for that reason). --filter chooses another one, --no-ctest-args runs the binary with none; the receipt says
     which of the three happened.

Qualification states (docs/NATIVE_BACKEND_ARCHITECTURE_PLAN.md section 2.3) are not decided here. The receipt says what ran and what passed; the state it
earns is written by whoever reads it, and only for the exact device, driver, ROCm and binary the receipt names.

Shared GPU memory (AGENTS.md rule 4): this host's readings are in docs/AMD_LINUX_CELL.md section 4. The receipt carries the child's GTT and evicted-VRAM
peaks as raw figures, judges none of them, and scans the plugin sources for the calls that put a device buffer or its stand-in in host memory so that
"none" is a finding and not an assumption (the staging ring's pinned host memory is expected there).

Exit codes: 0 all selected device tests passed; 1 a test failed, timed out or hung; 2 setup problem (including no release token); 3 the card was not
free and nothing ran; 77 every selected test skipped.

    python native/tools/run_gpu_check_amd.py --status-only
    python native/tools/run_gpu_check_amd.py --dry-run-with hip_image_test
    python native/tools/run_gpu_check_amd.py --test hip_gpu_test
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "backend"))
from app.engine import amd_fdinfo  # (standard library only: no torch, no ROCm runtime)

DEFAULT_PDEV = "0000:03:00.0"

EXIT_OK, EXIT_FAIL, EXIT_SETUP, EXIT_NOT_FREE, EXIT_SKIPPED = 0, 1, 2, 3, 77
MIB = 1024 * 1024

# Calls that put a device buffer, or what stands in for one, somewhere other than dedicated device memory.
HOST_PAGED_CALLS = ("hipMallocManaged", "hipHostMalloc", "hipMallocHost", "hipHostRegister", "hipMemAllocHost", "hipExtMallocWithFlags")
PLUGIN_SOURCE_GLOBS = ("native/backends/hip", "backend/app/kernels/src")


def say(message: str) -> None:
    print(message, flush=True)


def run_text(cmd: list[str], timeout: float = 30.0) -> tuple[int, str]:
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        return done.returncode, (done.stdout or "") + (done.stderr or "")
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 127, f"{type(exc).__name__}: {exc}"


def sha256_of(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git(*args: str) -> str:
    code, out = run_text(["git", "-C", str(REPO), *args])
    return out.strip() if code == 0 else ""


# ---------------------------------------------------------------------------------------------- the release

def read_go(path: Path) -> str | None:
    """The owner's release as the agent copied it into the token file, or None. Its first line must start with 'go 9070' (any case)."""
    try:
        first = path.read_text(encoding="utf-8").strip().splitlines()[0].strip()
    except (OSError, IndexError):
        return None
    return first if first.lower().startswith("go 9070") else None


# ---------------------------------------------------------------------------------------------- the card (sysfs and procfs only)

def read_file(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def read_int(path: Path, base: int = 10) -> int | None:
    text = read_file(path)
    try:
        return int(text, base) if text is not None else None
    except ValueError:
        return None


def kfd_gpu_nodes(sysfs_root: Path) -> list[dict]:
    """The GPU nodes of the KFD topology in node order (a node with SIMDs is a GPU; the n-th of them is ROCR_VISIBLE_DEVICES index n), each with the PCI
    address its location id encodes. Static sysfs files: nothing opens the device."""
    base = sysfs_root / "class" / "kfd" / "kfd" / "topology" / "nodes"
    nodes = []
    if not base.is_dir():
        return nodes
    for entry in sorted((e for e in base.iterdir() if e.name.isdigit()), key=lambda e: int(e.name)):
        props = {}
        for line in (read_file(entry / "properties") or "").splitlines():
            parts = line.split()
            if len(parts) == 2:
                props[parts[0]] = parts[1]
        try:
            if int(props.get("simd_count", "0")) <= 0:
                continue
            location, domain = int(props["location_id"]), int(props.get("domain", "0"))
        except (KeyError, ValueError):
            continue
        target = int(props.get("gfx_target_version", "0") or 0)
        pdev = f"{domain:04x}:{(location >> 8) & 0xFF:02x}:{(location >> 3) & 0x1F:02x}.{location & 7}"
        gfx = f"gfx{target // 10000}{(target // 100) % 100:x}{target % 100:x}" if target else None
        nodes.append({"node": int(entry.name), "pdev": pdev, "gfx": gfx, "unique_id": props.get("unique_id")})
    return nodes


@dataclass
class Card:
    pdev: str
    vendor: str | None
    device: str | None
    gfx: str | None
    hip_index: int | None
    unique_id: str | None
    vram_total_mib: int | None
    vram_used_mib: int | None
    gtt_total_mib: int | None
    gtt_used_mib: int | None
    runtime_status: str | None
    link: str | None

    @property
    def vram_free_mib(self) -> int | None:
        return None if self.vram_total_mib is None or self.vram_used_mib is None else self.vram_total_mib - self.vram_used_mib


def _mib(value: int | None) -> int | None:
    return None if value is None else value // MIB


def read_card(sysfs_root: Path, pdev: str) -> Card | None:
    """The card at `pdev` as sysfs states it, or None when there is no such PCI device. The amdgpu memory attributes are counters the driver keeps; reading
    them does not wake the card or take any lock a job holds."""
    dev = sysfs_root / "bus" / "pci" / "devices" / pdev
    if not dev.is_dir():
        return None
    nodes = kfd_gpu_nodes(sysfs_root)
    index = next((i for i, node in enumerate(nodes) if node["pdev"] == pdev), None)
    node = nodes[index] if index is not None else {}
    speed, width = read_file(dev / "current_link_speed"), read_file(dev / "current_link_width")
    return Card(pdev=pdev, vendor=read_file(dev / "vendor"), device=read_file(dev / "device"), gfx=node.get("gfx"), hip_index=index,
                unique_id=node.get("unique_id"),
                vram_total_mib=_mib(read_int(dev / "mem_info_vram_total")), vram_used_mib=_mib(read_int(dev / "mem_info_vram_used")),
                gtt_total_mib=_mib(read_int(dev / "mem_info_gtt_total")), gtt_used_mib=_mib(read_int(dev / "mem_info_gtt_used")),
                runtime_status=read_file(dev / "power" / "runtime_status"), link=f"{speed} x{width}" if speed and width else None)


def board_memory(sysfs_root: Path, pdev: str) -> tuple[int, int, int] | None:
    """(VRAM used MiB, VRAM free MiB, GTT used MiB) of the card from the driver's counters, or None when they cannot be read."""
    dev = sysfs_root / "bus" / "pci" / "devices" / pdev
    total, used, gtt = read_int(dev / "mem_info_vram_total"), read_int(dev / "mem_info_vram_used"), read_int(dev / "mem_info_gtt_used")
    if total is None or used is None:
        return None
    return used // MIB, (total - used) // MIB, (gtt or 0) // MIB


def holders_of(proc_root: str, pdev: str, own_pids: tuple = ()) -> amd_fdinfo.HolderScan:
    return amd_fdinfo.scan_holders(proc_root, pdev=pdev, skip_pids=own_pids)


def unattributed_vram_mib(card: Card | None, scan: amd_fdinfo.HolderScan) -> float | None:
    """VRAM the board reports used that no readable process accounts for: the display's and the kernel's own, and whatever a process we cannot read holds."""
    if card is None or card.vram_used_mib is None:
        return None
    return max(0.0, card.vram_used_mib - sum(h.memory.vram_mb for h in scan.holders))


def not_free_reasons(card: Card | None, scan: amd_fdinfo.HolderScan, allow_proc: list[str], allow_pid: list[int], strict_unreadable: bool,
                     min_free_mib: int, max_unattributed_mib: int) -> list[str]:
    """Why this card is not free for a run: empty when it is. Pure: a probe feeds it a card and a scan. Processes this user cannot read (root's) are
    not a reason by themselves, since there are always some; what they could be holding shows up as VRAM no readable process accounts for."""
    if card is None:
        return ["no such PCI device"]
    problems = []
    foreign = [h for h in scan.holders if (h.name or "") not in set(allow_proc) and h.pid not in set(allow_pid)]
    if foreign:
        problems.append("another process has the card open: " + ", ".join(f"{h.pid} {h.name} ({h.memory.vram_mb:.0f} MiB VRAM)" for h in foreign))
    if scan.unreadable and strict_unreadable:
        problems.append(f"{scan.unreadable} process(es) could not be read, so nobody else being on the card cannot be shown (--strict-unreadable)")
    free = card.vram_free_mib
    if free is None:
        problems.append("the card's VRAM figures could not be read")
    elif free < min_free_mib:
        problems.append(f"{free} MiB of VRAM free is below the {min_free_mib} MiB this run requires")
    hidden = unattributed_vram_mib(card, scan)
    if hidden is not None and hidden > max_unattributed_mib:
        problems.append(f"{hidden:.0f} MiB of the VRAM in use is held by no process this user can read (more than the {max_unattributed_mib} MiB "
                        "allowed: a process of another user, or something that should have gone)")
    return problems


# ---------------------------------------------------------------------------------------------- the sampler

class Sampler:
    """One thread: every interval the board's VRAM and GTT from sysfs, and the child's own figures from its amdgpu fdinfo. Reads files only."""

    def __init__(self, sysfs_root: Path, proc_root: str, pdev: str, interval_ms: int, timeline: Path, read_board: bool = True):
        self.sysfs_root, self.proc_root, self.pdev, self.interval_s = sysfs_root, proc_root, pdev, interval_ms / 1000.0
        self.timeline, self.read_board = timeline, read_board
        self.board: list[tuple[float, int, int, int]] = []        # (monotonic, vram used MiB, vram free MiB, gtt used MiB)
        self.child: list[tuple[float, float, float, float | None]] = []   # (monotonic, vram MiB, gtt MiB, evicted MiB or None)
        self.child_pid: int | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._file = None

    def start(self) -> None:
        self._file = self.timeline.open("w", encoding="utf-8")
        self._file.write("kind,monotonic_s,vram_used_or_child_vram_mib,vram_free_or_child_gtt_mib,gtt_used_or_child_evicted_mib\n")
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _tick(self) -> None:
        now = time.monotonic()
        if self.read_board:
            figures = board_memory(self.sysfs_root, self.pdev)
            if figures is not None:
                self.board.append((now, *figures))
                self._file.write(f"board,{now:.3f},{figures[0]},{figures[1]},{figures[2]}\n")
        pid = self.child_pid
        if pid is not None:
            try:
                memory = amd_fdinfo.process_memory(pid, self.proc_root, self.pdev)
            except OSError:
                return
            if memory.present and memory.memory_reported:
                evicted = memory.evicted_vram_mb
                self.child.append((now, memory.vram_mb, memory.gtt_mb, evicted))
                self._file.write(f"child,{now:.3f},{memory.vram_mb:.1f},{memory.gtt_mb:.1f},{'' if evicted is None else f'{evicted:.1f}'}\n")

    def _run(self) -> None:
        while not self._stop.is_set():
            self._tick()
            self._stop.wait(self.interval_s)

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        if self._file:
            self._file.flush()
            self._file.close()


# ---------------------------------------------------------------------------------------------- the lease and the cap

def take_lock(lock_path: Path, agent: str, task: str):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    handle = lock_path.open("a+")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.seek(0)
        holder = handle.read().strip()
        handle.close()
        return None, holder or "(holder did not record itself)"
    handle.seek(0)
    handle.truncate()
    handle.write(json.dumps({"agent": agent, "task": task, "pid": os.getpid(), "started": datetime.now().astimezone().isoformat(timespec="seconds")}))
    handle.flush()
    return handle, ""


def memory_cap_prefix(mem: str, allow_uncapped: bool) -> list[str]:
    if shutil.which("systemd-run") and shutil.which("choom"):
        code, _ = run_text(["systemd-run", "--user", "--scope", "-q", "-p", f"MemoryMax={mem}", "-p", "MemorySwapMax=0", "--", "true"], timeout=20)
        if code == 0:
            return ["systemd-run", "--user", "--scope", "-q", "-p", f"MemoryMax={mem}", "-p", "MemorySwapMax=0",
                    "--", "choom", "-n", "1000", "--", "nice", "-n", "5"]
    if allow_uncapped:
        return ["nice", "-n", "5"]
    raise RuntimeError("no way to cap the child's memory here (needs systemd --user scopes and choom); pass --no-memory-cap to run without one")


def scan_host_paged_calls() -> dict:
    hits = []
    for rel in PLUGIN_SOURCE_GLOBS:
        base = REPO / rel
        files = [base] if base.is_file() else sorted(base.rglob("*")) if base.exists() else []
        for path in files:
            if not path.is_file() or path.suffix not in {".cpp", ".hip", ".cu", ".cuh", ".hpp", ".h", ".c"}:
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            for call in HOST_PAGED_CALLS:
                if re.search(rf"\b{call}\b", text):
                    hits.append(f"{path.relative_to(REPO).as_posix()}: {call}")
    return {"calls_searched": list(HOST_PAGED_CALLS), "scope": list(PLUGIN_SOURCE_GLOBS), "found": hits}


def finish(child, timeout_s: float, kill_wait_s: float, kill=None) -> tuple[int | None, bool, bool]:
    """Waits for the child. (exit code, timed out, hung): past the timeout the child's own process group is killed (`kill(pid)`; only that group, the one
    this script started), and a child still not gone `kill_wait_s` later is hung, with no exit code."""
    kill = kill or (lambda pid: os.killpg(pid, signal.SIGKILL))
    try:
        return child.wait(timeout=timeout_s), False, False
    except subprocess.TimeoutExpired:
        pass
    try:
        kill(child.pid)
    except ProcessLookupError:
        pass
    try:
        return child.wait(timeout=kill_wait_s), True, False
    except subprocess.TimeoutExpired:
        return None, True, True


def pid_alive(pid: int, proc_root: str) -> bool:
    """A process that still exists and is not a zombie (a zombie holds nothing; it only waits to be reaped)."""
    base = Path(proc_root) / str(pid)
    if not base.is_dir():
        return False
    state = next((line.split(":", 1)[1].strip() for line in (read_file(base / "status") or "").splitlines() if line.startswith("State:")), "")
    return not state.startswith(("Z", "X"))


def wedged_reason(marker: Path, proc_root: str) -> str | None:
    """Why nothing may run: an earlier child outlived its SIGKILL and is still there. None when there is no marker or that process is gone."""
    try:
        note = json.loads(marker.read_text(encoding="utf-8"))
        pid = int(note["pid"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if not pid_alive(pid, proc_root):
        return None
    return f"an earlier child (pid {pid}, {note.get('test')}, {note.get('since')}) did not die after SIGKILL and is still there: the card may be wedged ({marker})"


def rocm_root_of(build_dir: Path, given: str) -> str:
    """The ROCm the plugin is pointed at: the one named, else the SDK the build was configured with (the images are that compiler's), else ROCM_PATH."""
    if given:
        return given
    cache = read_file(build_dir / "CMakeCache.txt") or ""
    found = re.search(r"^ZETHUS_HIP_ROOT:PATH=(.+)$", cache, re.MULTILINE)
    return found.group(1).strip() if found and found.group(1).strip() else os.environ.get("ROCM_PATH", "")


# ------------------------------------------------------------------------------------------------ the arguments CTest registers

_CMAKE_WORD = re.compile(r'"((?:[^"\\]|\\.)*)"|(\S+)')
_ADD_TEST = re.compile(r"^\s*add_test\(\[=\[(?P<name>[^\]]*)\]=\]\s+(?P<rest>.*)\)\s*$")


def cmake_words(text: str) -> list[str]:
    """The words of the tail of an add_test line: quoted (with the backslash escapes CMake writes) or bare."""
    words = []
    for quoted, bare in _CMAKE_WORD.findall(text):
        words.append(re.sub(r"\\(.)", r"\1", quoted) if quoted or not bare else bare)
    return words


def ctest_arguments(build_dir: Path, test_name: str) -> list[str]:
    """The arguments CTest passes the binary of `test_name` (zethus_add_test(... ARGS ...)): the words after the command in the test's add_test line of the
    build tree's CTestTestfile.cmake files. [] when the test is registered with none, is not registered, or the files cannot be read. The name must match
    exactly: ltx25_adapter_hip_test is not ltx25_joint_adapter_hip_test."""
    try:
        files = sorted(build_dir.rglob("CTestTestfile.cmake"))
    except OSError:
        return []
    for file in files:
        text = read_file(file)
        for line in (text or "").splitlines():
            found = _ADD_TEST.match(line)
            if found and found.group("name") == test_name:
                return cmake_words(found.group("rest"))[1:]
    return []


# ------------------------------------------------------------------------------------------------ main

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--preset", default="linux-gcc-hip-release")
    ap.add_argument("--test", default="hip_gpu_test", help="device test binary (a CTest target of the preset)")
    ap.add_argument("--filter", default="", help="substring of suite.name forwarded to the test binary (default: the arguments CTest registers for the test)")
    ap.add_argument("--no-ctest-args", action="store_true", help="run the binary with no arguments even where CTest registers some (the whole binary)")
    ap.add_argument("--agent", default="Agent-Amd-TP1")
    ap.add_argument("--task", default="amd-tp1")
    ap.add_argument("--pdev", default=DEFAULT_PDEV, help="PCI address of the card (default the RX 9070 XT's)")
    ap.add_argument("--rocm-root", default="", help="the ROCm the plugin is pointed at (default: the SDK the build was configured with)")
    ap.add_argument("--timeout-min", type=float, default=15.0)
    ap.add_argument("--kill-wait-s", type=float, default=60.0, help="how long a killed child may take to go before it is called hung")
    ap.add_argument("--mem-cap", default="8G", help="host memory cap of the child (systemd MemoryMax)")
    ap.add_argument("--no-memory-cap", action="store_true")
    ap.add_argument("--min-free-mib", type=int, default=4096, help="refuse unless this much VRAM is free")
    ap.add_argument("--allow-proc", action="append", default=[], help="program name (comm) allowed to have the card open (repeatable)")
    ap.add_argument("--allow-pid", action="append", type=int, default=[], help="process allowed to have the card open (repeatable)")
    ap.add_argument("--strict-unreadable", action="store_true", help="refuse when any process could not be read (there are always root's; off by default)")
    ap.add_argument("--max-unattributed-mib", type=int, default=1024,
                    help="refuse when more than this much VRAM in use is held by no readable process (the display's and the kernel's own is a few hundred)")
    ap.add_argument("--sample-ms", type=int, default=100)
    ap.add_argument("--status-only", action="store_true", help="print the card's state and exit (0 free, 3 not free); needs the release token")
    ap.add_argument("--dry-run-with", default="", help="test the script: run this HOST-only binary, no card read, no lock, no lease")
    ap.add_argument("--go-file", default="", help="the release token (default <repo>/Temp/GO_9070; its first line starts 'go 9070')")
    ap.add_argument("--sysfs-root", default="/sys", help="for a probe: a fake sysfs tree")
    ap.add_argument("--proc-root", default="/proc", help="for a probe: a fake procfs tree")
    ap.add_argument("--repo", default=str(REPO), help="for a probe: where the build, Temp/ and outputs/ live")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    repo = Path(args.repo)
    sysfs_root = Path(args.sysfs_root)
    dry = bool(args.dry_run_with)
    # a dry run reads the card only when a fake tree was given: with the real /sys it reads nothing
    reads_card = not dry or args.sysfs_root != "/sys"

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    build_dir = repo / "Temp" / "build" / args.preset
    bin_dir = build_dir / "bin"
    test_name = args.dry_run_with or args.test
    binary = bin_dir / test_name

    # ---- the release
    go = None
    if not dry:
        go_file = Path(args.go_file) if args.go_file else repo / "Temp" / "GO_9070"
        go = read_go(go_file)
        if go is None:
            say(f"SETUP: no release. {go_file} must exist and its first line start 'go 9070' (the owner's word, copied in by the agent that read it); "
                "nothing has read the card")
            return EXIT_SETUP

    # ---- the card
    card, scan = None, amd_fdinfo.HolderScan(holders=(), unreadable=0)
    if reads_card:
        card = read_card(sysfs_root, args.pdev)
        if card is None:
            say(f"SETUP: no PCI device {args.pdev} under {sysfs_root}")
            return EXIT_SETUP
        scan = holders_of(args.proc_root, args.pdev, (os.getpid(),))
        held = ", ".join(f"{h.pid} {h.name} {h.memory.vram_mb:.0f} MiB" for h in scan.holders) or "none"
        say(f"card {card.pdev} ({card.gfx or 'no KFD node'}, vendor {card.vendor} device {card.device}, runtime pm {card.runtime_status}, link {card.link}): "
            f"{card.vram_used_mib} of {card.vram_total_mib} MiB VRAM used, {card.vram_free_mib} free; ROCR index {card.hip_index}")
        say(f"processes with it open: {held} ({scan.unreadable} unreadable); allowed: {', '.join(args.allow_proc + [str(p) for p in args.allow_pid]) or 'none'}")
    problems = not_free_reasons(card, scan, args.allow_proc, args.allow_pid, args.strict_unreadable, args.min_free_mib, args.max_unattributed_mib) if reads_card else []
    wedge_marker = repo / "Temp" / "gpu_amd.wedged"
    wedged = wedged_reason(wedge_marker, args.proc_root) if reads_card else None
    if wedged:
        problems.insert(0, wedged)
    if card is not None and card.hip_index is None:
        problems.append("the KFD topology has no GPU node at this address, so no ROCm device index can be chosen")
    if args.status_only:
        say("STATUS: " + ("NOT FREE: " + "; ".join(problems) if problems else "FREE"))
        return EXIT_NOT_FREE if problems else EXIT_OK
    if problems and not dry:
        say("REFUSED, nothing ran: " + "; ".join(problems))
        return EXIT_NOT_FREE

    if not binary.is_file():
        say(f"SETUP: {binary} does not exist; build it first (cmake --build --preset {args.preset} --target {test_name})")
        return EXIT_SETUP
    try:
        prefix = memory_cap_prefix(args.mem_cap, args.no_memory_cap)
    except RuntimeError as exc:
        say(f"SETUP: {exc}")
        return EXIT_SETUP

    # ---- the lease
    lock = None
    if not dry:
        lock_path = repo / "Temp" / "gpu_amd.lock"
        lock, holder = take_lock(lock_path, args.agent, args.task)
        if lock is None:
            say(f"REFUSED, nothing ran: the lane lock {lock_path} is held: {holder}")
            return EXIT_NOT_FREE

    run_dir = (repo / "Temp" / ("gpu_check_amd" if not dry else "gpu_check_amd_dryrun")) / stamp
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / f"{test_name}.log"
    registered = [] if args.no_ctest_args else ctest_arguments(build_dir, test_name)
    if args.filter:
        test_args, arguments_from = [args.filter], "operator"
    elif registered:
        test_args, arguments_from = registered, "ctest"
        say(f"{test_name} gets the arguments CTest registers for it: {' '.join(registered)} (--filter picks another, --no-ctest-args none)")
    else:
        test_args, arguments_from = [], None
    cmd = prefix + [str(binary)] + test_args
    rocm = rocm_root_of(build_dir, args.rocm_root)
    visible = {"CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": "-1" if dry or card is None else "0",
               "ROCR_VISIBLE_DEVICES": "-1" if dry or card is None else str(card.hip_index)}
    env = dict(os.environ)
    env.update(visible)
    overridden = {name: env.pop(name) for name in ("ZETHUS_BACKEND_DLL_DIRS", "ZETHUS_BACKEND_NO_CONVENTIONAL_DIRS", "HSA_OVERRIDE_GFX_VERSION") if name in env}
    if rocm:
        env["ROCM_PATH"] = env["HIP_PATH"] = rocm
    if dry:
        env.pop("ZETHUS_GPU_LEASE_HELD", None)
    else:
        env["ZETHUS_GPU_LEASE_HELD"] = "1"

    sampler = Sampler(sysfs_root, args.proc_root, args.pdev, args.sample_ms, run_dir / "gpu_memory_timeline.csv", read_board=reads_card)
    sampler.start()
    time.sleep(max(0.1, 3 * args.sample_ms / 1000.0))      # a few samples of the card before the child exists
    baseline = sampler.board[-1][1] if sampler.board else None

    say(f"running {' '.join(cmd[len(prefix):])}  (lease {'NOT taken: dry run' if dry else 'held'}, cap {None if args.no_memory_cap else args.mem_cap}, "
        f"timeout {args.timeout_min:g} min, ROCR_VISIBLE_DEVICES={visible['ROCR_VISIBLE_DEVICES']}, ROCm {rocm or 'unset'})")
    started_mono, started_wall = time.monotonic(), datetime.now().astimezone()
    with log_path.open("w", encoding="utf-8") as log:
        child = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=str(bin_dir), start_new_session=True)
        sampler.child_pid = child.pid
        exit_code, timed_out, hung = finish(child, args.timeout_min * 60, args.kill_wait_s)
    if hung:
        wedge_marker.parent.mkdir(parents=True, exist_ok=True)
        wedge_marker.write_text(json.dumps({"pid": child.pid, "test": test_name, "since": started_wall.isoformat(timespec="seconds")}) + "\n", encoding="utf-8")
    duration = time.monotonic() - started_mono
    time.sleep(max(0.1, 2 * args.sample_ms / 1000.0))      # let the card settle into the sampler
    ended_mono = time.monotonic()
    after_scan = holders_of(args.proc_root, args.pdev, (os.getpid(),)) if reads_card else scan
    after_card = read_card(sysfs_root, args.pdev) if reads_card else None
    sampler.stop()
    if lock is not None:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()

    # ---- read the run
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    summary = re.search(r"(\d+) tests? run, (\d+) failed, (\d+) skipped", log_text)
    run_n, failed_n, skipped_n = (int(x) for x in summary.groups()) if summary else (0, 0, 0)
    window = [s for s in sampler.board if started_mono - 0.05 <= s[0] <= ended_mono]
    peak = max(window, key=lambda s: s[1]) if window else None
    mine = [s for s in sampler.child if started_mono <= s[0] <= ended_mono]
    evicted_known = [s[3] for s in mine if s[3] is not None]

    if hung:
        verdict = "HUNG"
    elif timed_out:
        verdict = "TIMEOUT"
    elif exit_code == 77 or (run_n and skipped_n == run_n):
        verdict = "SKIPPED"
    elif exit_code == 0 and failed_n == 0 and run_n > 0:
        verdict = "PASS"
    else:
        verdict = "FAIL"
    if dry:
        verdict = "DRYRUN-" + verdict

    receipt = {
        "schema": "zethus.gpu-check/1",
        "stamp": stamp, "agent": args.agent, "task": args.task, "verdict": verdict, "dry_run": dry,
        "release": go,
        "what_ran": {"test": test_name, "filter": args.filter or None, "arguments": test_args, "arguments_from": arguments_from,
                     "command": cmd[len(prefix):], "exit_code": exit_code, "timed_out": timed_out, "hung": hung,
                     "tests_run": run_n, "failed": failed_n, "skipped": skipped_n, "duration_s": round(duration, 3),
                     "started": started_wall.isoformat(timespec="seconds")},
        "code": {"commit": git("rev-parse", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
                 "tree_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
                 "test_binary_sha256": sha256_of(binary), "hip_plugin_sha256": sha256_of(bin_dir / "libzethus_backend_hip.so")},
        "device": None if card is None else {"pdev": card.pdev, "vendor": card.vendor, "device": card.device, "gfx": card.gfx, "rocr_index": card.hip_index,
                                             "unique_id": card.unique_id, "vram_total_mib": card.vram_total_mib, "link": card.link,
                                             "runtime_pm_before": card.runtime_status},
        "toolchain": {"rocm_root": rocm or None, "rocm_version": read_file(Path(rocm) / ".info" / "version") if rocm else None,
                      "host": platform.platform(), "python": platform.python_version()},
        "preconditions": {"vram_free_mib_before": None if card is None else card.vram_free_mib, "vram_used_mib_before": None if card is None else card.vram_used_mib,
                          "holders_before": [{"pid": h.pid, "name": h.name, "vram_mib": round(h.memory.vram_mb, 1)} for h in scan.holders],
                          "unreadable_processes": scan.unreadable, "unattributed_vram_mib_before": unattributed_vram_mib(card, scan),
                          "removed_from_the_childs_environment": overridden, "allowed_processes": args.allow_proc, "allowed_pids": args.allow_pid,
                          "min_free_mib": args.min_free_mib, "memory_cap": None if args.no_memory_cap else args.mem_cap, "visible": visible},
        "memory": {"board_vram_baseline_mib": baseline,
                   "board_vram_peak_mib": peak[1] if peak else None,
                   "board_peak_over_baseline_mib": (peak[1] - baseline) if peak and baseline is not None else None,
                   "board_vram_free_min_mib": min((s[2] for s in window), default=None),
                   "board_gtt_peak_mib": max((s[3] for s in window), default=None),
                   "peak_at_s_after_start": round(peak[0] - started_mono, 3) if peak else None,
                   "board_samples_during_run": len(window), "sample_interval_ms": args.sample_ms,
                   "child_vram_peak_mib": round(max((s[1] for s in mine), default=0.0), 1) if mine else None,
                   "child_gtt_peak_mib": round(max((s[2] for s in mine), default=0.0), 1) if mine else None,
                   "child_evicted_vram_peak_mib": round(max(evicted_known), 1) if evicted_known else None,
                   "child_samples": len(mine), "child_figures_judged": False,
                   "board_vram_used_after_mib": None if after_card is None else after_card.vram_used_mib,
                   "holders_after": [{"pid": h.pid, "name": h.name} for h in after_scan.holders],
                   "host_paged_allocation_scan": scan_host_paged_calls()},
        "log": {"path": str(log_path.relative_to(repo)), "timeline": str((run_dir / "gpu_memory_timeline.csv").relative_to(repo)),
                "tail": log_text.strip().splitlines()[-12:]},
    }
    out_dir = repo / "outputs" / "receipts" if not dry else run_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = out_dir / f"{stamp}_amdtp1_{test_name}_{verdict.lower()}.json"
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    mem = receipt["memory"]
    say(f"verdict {verdict}: {run_n} run, {failed_n} failed, {skipped_n} skipped in {duration:.2f} s; board VRAM peak {mem['board_vram_peak_mib']} MiB over a "
        f"baseline of {baseline}, child VRAM peak {mem['child_vram_peak_mib']} MiB, GTT {mem['child_gtt_peak_mib']}, evicted {mem['child_evicted_vram_peak_mib']}, "
        f"{len(window)} board and {len(mine)} child samples")
    say(f"receipt {receipt_path.relative_to(repo)}")
    say(f"log     {log_path.relative_to(repo)}")
    if verdict.endswith("PASS"):
        return EXIT_OK
    if verdict.endswith("SKIPPED"):
        return EXIT_SKIPPED
    return EXIT_FAIL


if __name__ == "__main__":
    sys.exit(main())

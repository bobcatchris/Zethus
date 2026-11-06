"""CPU-only probe: what a process holds on an AMD card, read from procfs, and the wiring that carries it (AMD TP1, Linux).

    python tools/ops/probe_amd_fdinfo.py

The amdgpu driver prints one block of statistics per open DRM file into /proc/<pid>/fdinfo/<fd> (Documentation/gpu/drm-usage-stats.rst, plus its own
amd-* keys), and backend/app/engine/amd_fdinfo.py reads them into the per-process figures the Windows engine gets from the OS counters. This probe feeds
that module the kernel's format as text, and as a fake /proc tree it builds under a scratch directory; the real /proc is never read, no device node is
opened, no GPU runtime or torch is loaded, nothing touches a card. The fixtures are written from the documented format and from the driver's source as
I know it; none is a capture. The first process on the card is the check that matters (the memory lines of a real kernel are read there), and the
probe says so in its summary instead of calling the format confirmed.

Four layers, and each ruler must go RED on the mutants named for it (a ruler that reads green on its own mutants is not measuring anything):

  A  the parser   sizes with and without a unit, the current and the older memory keys, the approximate fallback, other drivers and garbage ignored,
                  an absent evicted line read as None and never as 0
  B  the tree     a process's descriptors walked under a fake /proc: the same file through two descriptors counted once, two clients summed, one card
                  chosen by pdev, non-DRM descriptors and descriptors that vanish skipped, a process that is gone or not ours raising, who holds the
                  card (and how many processes could not be read), and which process is the core (the one on the card, not guessed between two)
  C  the wiring  rocm_pacing's Linux AMD branch run against that tree with a stand-in for torch: the dedicated figure, the raw GTT and evicted readings,
                  the WDDM-style shared figures that stay 0.0, the one-second reuse, a failed query that keeps the last reading, the spill the guard judges
                  (this process's evicted VRAM, no allowance, no floor, no pinned figure asked for), the core's evicted figure stamped for the guard on every
                  query that read it and on none that did not, and the NVIDIA host unchanged
  D  the stamp   the worker's emit() carries the raw readings, the figure that is the spill and `vram_spill_judged` (True exactly when the kernel printed the
                  evicted line) on an AMD host, and nothing new elsewhere; the module is stdlib only (the gateway may import it)

Any Python 3.10+ will do. Exit 1 on any failure; --self-test also runs every mutant and exits 1 if one reads green."""
from __future__ import annotations

import ast
import importlib
import io
import os
import queue
import shutil
import sys
import tempfile
import types
from contextlib import contextmanager, redirect_stderr
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
sys.path.insert(0, str(BACKEND))
SCRATCH = Path(tempfile.mkdtemp(prefix="probe_amd_fdinfo_", dir=os.environ.get("TMPDIR") or None))
os.environ["LOCALAPPDATA"] = str(SCRATCH)       # worker.py makes its hardware-lock directory under it when imported: the scratch directory, never the system drive

KIB = 1024
MIB = 1024 * 1024
UID = os.getuid()

# ---- the fixtures: the kernel's format, written out ---------------------------------------------------------------------------------------------------

def fdinfo(pdev="0000:03:00.0", client=29, vram_kib=0, gtt_kib=0, cpu_kib=0, evicted_kib=0, requested_vram_kib=None, shared_vram_kib=0,
           driver="amdgpu", style="current", name="python3", pasid=None, evicted=True):
    """One fdinfo file as amdgpu prints it. style 'current' has drm-total/shared/resident-<region> (the kernel's common keys), 'older' has drm-memory-<region>."""
    lines = ["pos:\t0", "flags:\t02100002", "mnt_id:\t26", "ino:\t617", f"drm-driver:\t{driver}", f"drm-pdev:\t{pdev}"]
    if client is not None:
        lines.append(f"drm-client-id:\t{client}")
    lines.append(f"drm-client-name:\t{name}")
    if pasid is not None:
        lines.append(f"pasid:\t{pasid}")
    if style == "current":
        for region, kib in (("cpu", cpu_kib), ("gtt", gtt_kib), ("vram", vram_kib)):
            shared = shared_vram_kib if region == "vram" else 0
            lines += [f"drm-total-{region}:\t{kib} KiB", f"drm-shared-{region}:\t{shared} KiB", f"drm-resident-{region}:\t{kib} KiB"]
    elif style == "older":
        lines += [f"drm-memory-vram:\t{vram_kib} KiB", f"drm-memory-gtt: \t{gtt_kib} KiB", f"drm-memory-cpu: \t{cpu_kib} KiB"]
    elif style == "total_only":
        for region, kib in (("cpu", cpu_kib), ("gtt", gtt_kib), ("vram", vram_kib)):
            lines.append(f"drm-total-{region}:\t{kib} KiB")
    elif style == "none":
        pass
    lines.append("amd-memory-visible-vram:\t0 KiB")
    if evicted:
        lines += [f"amd-evicted-vram:\t{evicted_kib} KiB", "amd-evicted-visible-vram:\t0 KiB"]
    lines += [f"amd-requested-vram:\t{vram_kib if requested_vram_kib is None else requested_vram_kib} KiB", f"amd-requested-gtt:\t{gtt_kib} KiB",
              "drm-engine-gfx:\t1234567 ns", "drm-engine-compute:\t98765432100 ns"]
    return "\n".join(lines) + "\n"


class FakeProc:
    """A /proc tree under a scratch directory: <root>/<pid>/{comm, fd/<n> symlinks, fdinfo/<n> files}."""

    def __init__(self, root: Path):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)

    def process(self, pid, comm, fds=None):
        base = self.root / str(pid)
        (base / "fd").mkdir(parents=True, exist_ok=True)
        (base / "fdinfo").mkdir(parents=True, exist_ok=True)
        (base / "comm").write_text(comm[:15] + "\n")           # the kernel cuts comm at 15 characters
        for number, (target, text) in (fds or {}).items():
            os.symlink(target, base / "fd" / str(number))
            if text is not None:
                (base / "fdinfo" / str(number)).write_text(text)
        return base

    def gone(self, pid):
        shutil.rmtree(self.root / str(pid), ignore_errors=True)


RENDER = "/dev/dri/renderD128"
CARD_A, CARD_B = "0000:03:00.0", "0000:0a:00.0"

# ---- the rulers -----------------------------------------------------------------------------------------------------------------------------------------

class Recorder:
    def __init__(self, quiet):
        self.quiet, self.passes, self.failed = quiet, 0, []

    def check(self, label, ok, detail=""):
        if ok:
            self.passes += 1
        else:
            self.failed.append(label)
        if not self.quiet:
            print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f"  -- {detail}" if detail and not ok else ""))


def attempt(function, *args):
    """(result, None) or (None, the exception): a check reads the exception as the answer, and a probe that dies is not a probe."""
    try:
        return function(*args), None
    except Exception as exc:                 # noqa: BLE001
        return None, exc


def near(a, b, tol=1e-6):
    return a is not None and b is not None and abs(a - b) <= tol


def layer_a(fd, rec):
    c = rec.check
    c("a size with a unit is bytes times the unit: 4096 KiB, 2 MiB, 1 GiB", [fd.parse_size(t) for t in ("4096 KiB", "2 MiB", "1 GiB")] == [4194304, 2097152, 1073741824])
    c("a size with no unit is bytes, and zero is zero", fd.parse_size("123") == 123 and fd.parse_size("0") == 0)
    c("text that is not a size is None: '', 'x', '-1', '1 furlong', '1 2 3'", all(fd.parse_size(t) is None for t in ("", "x", "-1", "1 furlong", "1 2 3")))

    cur = fd.parse_fdinfo(fdinfo(vram_kib=10 * 1024 * 1024, gtt_kib=70656, cpu_kib=4, evicted_kib=0, shared_vram_kib=2048))
    c("the current keys: resident VRAM, GTT and CPU read in bytes", cur is not None and cur.vram_bytes == 10 * 1024 * MIB and cur.gtt_bytes == 70656 * KIB and cur.cpu_bytes == 4 * KIB,
      repr(cur))
    c("the card and the client are read from drm-pdev and drm-client-id", cur is not None and cur.pdev == CARD_A and cur.client_id == 29)
    c("amd-evicted-vram 0 reads as 0, a real zero", cur is not None and cur.evicted_vram_bytes == 0)
    c("amd-evicted-vram 512 MiB reads as 512 MiB", (lambda x: x is not None and x.evicted_vram_bytes == 512 * MIB)(fd.parse_fdinfo(fdinfo(evicted_kib=512 * 1024))))
    c("a kernel that prints no amd-evicted-vram line gives None, never 0", (lambda x: x is not None and x.evicted_vram_bytes is None)(fd.parse_fdinfo(fdinfo(evicted=False))))
    c("amd-requested-vram and drm-shared-vram are read", cur is not None and cur.requested_vram_bytes == 10 * 1024 * MIB and cur.shared_vram_bytes == 2048 * KIB)
    older = fd.parse_fdinfo(fdinfo(style="older", vram_kib=3000, gtt_kib=500, cpu_kib=8))
    c("the older drm-memory-<region> keys are read the same way (and 'key: \\tvalue' with a space before the tab)", older is not None and older.vram_bytes == 3000 * KIB
      and older.gtt_bytes == 500 * KIB and older.cpu_bytes == 8 * KIB and not older.approximate)
    both = "drm-driver: amdgpu\ndrm-pdev: %s\ndrm-client-id: 1\ndrm-resident-vram: 5 MiB\ndrm-memory-vram: 9 MiB\ndrm-total-vram: 20 MiB\n" % CARD_A
    c("drm-resident-vram wins over drm-memory-vram and drm-total-vram", (lambda x: x is not None and x.vram_bytes == 5 * MIB and not x.approximate)(fd.parse_fdinfo(both)))
    approx = fd.parse_fdinfo(fdinfo(style="total_only", vram_kib=2048))
    c("a file with only drm-total-vram is read from it and marked approximate", approx is not None and approx.vram_bytes == 2048 * KIB and approx.approximate and approx.memory_reported)
    none = fd.parse_fdinfo(fdinfo(style="none"))
    c("a file with no memory line is a client with memory_reported False, not a client holding 0", none is not None and none.memory_reported is False)
    c("another driver's fdinfo is not an amdgpu client", fd.parse_fdinfo(fdinfo(driver="i915")) is None and fd.parse_fdinfo(fdinfo(driver="nvidia")) is None)
    c("the fdinfo of a socket or a plain file is not a client", fd.parse_fdinfo("pos:\t0\nflags:\t02\nmnt_id:\t9\nino:\t1\n") is None and fd.parse_fdinfo("") is None)
    c("garbage lines are skipped and the rest still read", (lambda x: x is not None and x.vram_bytes == 5 * MIB)(
        fd.parse_fdinfo("???\nno colon here\ndrm-driver: amdgpu\ndrm-pdev: %s\ndrm-client-id: 4\ndrm-resident-vram: 5 MiB\ndrm-resident-gtt: lots\n" % CARD_A)))
    c("a file with no client id is read, and its identity falls back to the pasid", (lambda x: x is not None and x.client_id is None and x.identity == (CARD_A, "pasid", 7))(
        fd.parse_fdinfo(fdinfo(client=None, pasid=7))))
    c("a client with neither id has no identity (it is its own client)", (lambda x: x is not None and x.identity == ())(fd.parse_fdinfo(fdinfo(client=None))))


def layer_b(fd, rec, scratch):
    c = rec.check
    proc = FakeProc(scratch / "b")
    # 100: one file on card A through two descriptors (a dup), one more client on card A, a client on card B, and descriptors that are not DRM files
    proc.process(100, "python3", {
        3: (RENDER, fdinfo(client=29, vram_kib=4 * 1024 * 1024, gtt_kib=70 * 1024, evicted_kib=0)),
        4: (RENDER, fdinfo(client=29, vram_kib=4 * 1024 * 1024, gtt_kib=70 * 1024, evicted_kib=0)),          # the same client again: a dup
        5: ("/dev/dri/renderD129", fdinfo(client=31, vram_kib=1024 * 1024, gtt_kib=10 * 1024, evicted_kib=256 * 1024)),
        6: ("/dev/dri/renderD130", fdinfo(pdev=CARD_B, client=2, vram_kib=512 * 1024)),
        7: ("/dev/kfd", "pos:\t0\nflags:\t02\n"),
        8: ("socket:[1234]", "pos:\t0\n"),
        9: ("/dev/dri/renderD128", None),                                                                  # fdinfo gone: skipped
    })
    mem = fd.process_memory(100, str(proc.root))
    c("the same client through two descriptors is counted once", len(mem.clients) == 3, f"{len(mem.clients)} clients")
    c("two clients on one card and one on another sum: VRAM 4 GiB + 1 GiB + 512 MiB", mem.vram_bytes == (4096 + 1024 + 512) * MIB, f"{mem.vram_mb} MiB")
    c("GTT sums over the clients", near(mem.gtt_mb, 80.0), f"{mem.gtt_mb}")
    c("evicted VRAM sums over the clients that print it", near(mem.evicted_vram_mb, 256.0), f"{mem.evicted_vram_mb}")
    c("memory_reported and not approximate", mem.memory_reported and not mem.approximate)
    c("the process has two cards' clients, listed", mem.pdevs == (CARD_A, CARD_B), repr(mem.pdevs))
    only_a = fd.process_memory(100, str(proc.root), pdev=CARD_A)
    c("a pdev keeps the clients of that card only", len(only_a.clients) == 2 and only_a.vram_bytes == (4096 + 1024) * MIB and only_a.pdevs == (CARD_A,))
    c("a pdev the process is not on gives a present=False process that holds 0, which is an answer", (lambda m: not m.present and m.vram_bytes == 0 and m.memory_reported)(
        fd.process_memory(100, str(proc.root), pdev="0000:ff:00.0")))
    proc.process(101, "plain", {0: ("/dev/null", "pos:\t0\n"), 1: ("pipe:[9]", "pos:\t0\n")})
    quiet = fd.process_memory(101, str(proc.root))
    c("a process with no amdgpu file open holds 0.0 and is not present", not quiet.present and quiet.vram_mb == 0.0 and quiet.evicted_vram_mb is None)
    proc.process(102, "oldkernel", {3: (RENDER, fdinfo(style="none", client=5))})
    c("a process whose file prints no memory lines is not memory_reported (the caller must treat that as a failed query)", fd.process_memory(102, str(proc.root)).memory_reported is False)
    c("a process that is gone raises FileNotFoundError", isinstance(attempt(fd.process_memory, 4242, str(proc.root))[1], FileNotFoundError))
    locked = proc.process(103, "locked", {3: (RENDER, fdinfo(client=1, vram_kib=1))})
    if hasattr(os, "geteuid") and os.geteuid() != 0:
        os.chmod(locked / "fd", 0)
        try:
            c("descriptors that are not ours to list raise PermissionError", isinstance(attempt(fd.process_memory, 103, str(proc.root))[1], PermissionError))
            scan = fd.scan_holders(str(proc.root))
            c("scan_holders counts the process it could not read", scan.unreadable == 1, f"{scan.unreadable}")
        finally:
            os.chmod(locked / "fd", 0o755)
    scan = fd.scan_holders(str(proc.root))
    c("scan_holders lists every process on a card by pid, with its name", [h.pid for h in scan.holders] == [100, 102, 103] and scan.holders[0].name == "python3", repr([h.pid for h in scan.holders]))
    c("scan_holders on one card lists the processes on that card only", [h.pid for h in fd.scan_holders(str(proc.root), pdev=CARD_B).holders] == [100])
    c("scan_holders can leave a pid out (the caller's own)", [h.pid for h in fd.scan_holders(str(proc.root), skip_pids=(100,)).holders] == [102, 103])
    c("scan_holders skips entries that are not pids", (proc.root / "self").mkdir() is None and [h.pid for h in fd.scan_holders(str(proc.root)).holders] == [100, 102, 103])

    cores = FakeProc(scratch / "cores")
    cores.process(200, "zethus-core", {3: (RENDER, fdinfo(client=3, vram_kib=1))})
    cores.process(201, "python3", {3: (RENDER, fdinfo(client=4, vram_kib=1))})
    found = fd.find_core("zethus-core", str(cores.root), uid=UID)
    c("find_core: the one zethus-core on an amdgpu card, by its name", found.pid == 200 and found.candidates == (200,), repr(found))
    cores.process(202, "zethus-core", {3: ("/dev/dri/renderD128", "drm-driver: nvidia\n")})
    cores.process(203, "zethus-core", {0: ("/dev/null", "pos:\t0\n")})
    found = fd.find_core("zethus-core", str(cores.root), uid=UID)
    c("find_core: another lane's zethus-core (not on an amdgpu card) is not a candidate", found.pid == 200 and found.candidates == (200,), repr(found))
    c("find_core: another user's core is not a candidate", fd.find_core("zethus-core", str(cores.root), uid=UID + 1).pid is None)
    c("find_core: a core on another card is not this card's", fd.find_core("zethus-core", str(cores.root), uid=UID, pdev=CARD_B).pid is None)
    cores.process(204, "zethus-core", {3: (RENDER, fdinfo(client=9, vram_kib=1))})
    found = fd.find_core("zethus-core", str(cores.root), uid=UID)
    c("find_core: two cores on the card are not guessed between", found.pid is None and found.candidates == (200, 204) and "several" in found.reason, repr(found))
    cores.gone(204)
    cores.gone(200)
    found = fd.find_core("zethus-core", str(cores.root), uid=UID)
    c("find_core: no core on the card is None with a reason", found.pid is None and found.candidates == () and found.reason, repr(found))
    cores.process(205, "zethus-core-extra-long", {3: (RENDER, fdinfo(client=1, vram_kib=1))})
    c("find_core compares the name the way the kernel cuts it (15 characters)", fd.find_core("zethus-core-extra-long", str(cores.root), uid=UID).pid == 205)
    c("process_name reads comm; a process that is gone is None", fd.process_name(205, str(cores.root)) == "zethus-core-ext" and fd.process_name(9, str(cores.root)) is None)


PACING_HOOK = None      # a mutant of rocm_pacing itself is applied to each fresh import through this


def import_pacing(hip="7.2.0"):
    """app.engine.rocm_pacing imports torch at the top; a stand-in for it is all the Linux AMD branch reads (torch.version.hip)."""
    fake = types.ModuleType("torch")
    fake.version = types.SimpleNamespace(hip=hip)
    fake.cuda = types.SimpleNamespace(mem_get_info=lambda: (10 * 1024 ** 3, 16 * 1024 ** 3))        # (free, total): vram_probe reads the card's own figures
    sys.modules["torch"] = fake
    sys.modules.pop("app.engine.rocm_pacing", None)
    module = importlib.import_module("app.engine.rocm_pacing")
    if PACING_HOOK is not None:
        PACING_HOOK(module)
    return module, fake


def reset_pacing(rp, proc_root):
    rp.AMD_PROC_ROOT = str(proc_root)
    rp._linux_probe_at = 0.0
    rp._announced.clear()
    rp.dedicated_sampled = rp.amd_sampled = False
    rp.last_process_dedicated_mb = rp.last_process_shared_mb = rp.last_system_shared_mb = rp.last_process_gtt_mb = 0.0
    rp.last_process_evicted_vram_mb = None
    rp._shared_probe_failures = 0
    rp._core_pid = None
    rp._core_search_at = -rp.CORE_RESCAN_INTERVAL_S
    rp._core_query_t = 0.0
    rp.core_sampled = False
    rp.last_core_dedicated_mb = rp.last_core_shared_mb = rp.last_core_gtt_mb = 0.0
    rp.last_core_evicted_vram_mb = None
    rp.core_query_seq, rp.last_core_taken_at, rp.last_core_query_pid = 0, 0.0, None


def layer_c(fd, rec, scratch):
    c = rec.check
    rp, fake = import_pacing("7.2.0")
    proc = FakeProc(scratch / "c")
    me = os.getpid()
    base = proc.process(me, "python3", {
        3: (RENDER, fdinfo(client=40, vram_kib=6 * 1024 * 1024, gtt_kib=100 * 1024, evicted_kib=0)),
        4: (RENDER, fdinfo(client=40, vram_kib=6 * 1024 * 1024, gtt_kib=100 * 1024, evicted_kib=0)),
    })
    reset_pacing(rp, proc.root)
    dedicated, shared, system = rp._gpu_memory_counters()
    c("an AMD Linux host: the dedicated figure is the process's resident VRAM", near(dedicated, 6144.0) and rp.dedicated_sampled and rp.amd_sampled, f"{dedicated}")
    c("the shared figures it returns stay 0.0, so the spill the guard judges is 0.0 by construction", shared == 0.0 and system == 0.0 and rp.last_process_shared_mb == 0.0)
    c("the raw GTT and evicted-VRAM readings are kept beside it", near(rp.last_process_gtt_mb, 100.0) and rp.last_process_evicted_vram_mb == 0.0)
    c("the stamp carries the raw readings, the source, which figure is the spill, and that it is judged (the kernel printed the evicted line)", rp.amd_vram_stamp() == {
        "vram_gtt_process_mb": 100.0, "vram_evicted_process_mb": 0.0, "vram_counter_source": "amdgpu_fdinfo", "vram_spill_figure": "amd-evicted-vram",
        "vram_spill_judged": True}, repr(rp.amd_vram_stamp()))
    c("the raw shared figure (`_shared_gpu_memory_mb`) stays 0.0 on this host: there is no WDDM counter, and the spill is a figure of its own", rp._shared_gpu_memory_mb() == 0.0)
    c("this host judges the evicted VRAM: spill_is_evicted_vram() and the words of a cancel say so", rp.spill_is_evicted_vram() is True and rp.spill_figure() == "evicted VRAM")
    with mock.patch.object(rp, "pinned_held_mb", side_effect=AssertionError("the pinned figure was asked for")):
        quiet_probe = attempt(rp.vram_probe)
    c("vram_probe on this host: the card's own used and total, a spill of 0.0 from 0.0 evicted, no allowance, and no pinned figure asked for (pinned host memory is never in it)",
      quiet_probe[1] is None and near(quiet_probe[0][0], 6144.0) and near(quiet_probe[0][1], 16384.0) and quiet_probe[0][2] == 0.0 and rp.last_shared_allowance_mb == 0.0, repr(quiet_probe))

    (base / "fdinfo" / "3").write_text(fdinfo(client=40, vram_kib=9 * 1024 * 1024, gtt_kib=100 * 1024, evicted_kib=300 * 1024))
    (base / "fdinfo" / "4").write_text(fdinfo(client=40, vram_kib=9 * 1024 * 1024, gtt_kib=100 * 1024, evicted_kib=300 * 1024))
    dedicated, _, _ = rp._gpu_memory_counters()
    c("a reading younger than a second is reused: the changed file is not read yet", near(dedicated, 6144.0), f"{dedicated}")
    rp._linux_probe_at = 0.0
    dedicated, shared, _ = rp._gpu_memory_counters()
    c("after the second the new reading is taken: 9 GiB resident, 300 MiB evicted, the WDDM-style shared figure still 0.0", near(dedicated, 9216.0) and near(rp.last_process_evicted_vram_mb, 300.0)
      and shared == 0.0, f"{dedicated} / {rp.last_process_evicted_vram_mb}")
    with mock.patch.object(rp, "pinned_held_mb", side_effect=AssertionError("the pinned figure was asked for")), \
            mock.patch.object(rp.shared_accounting, "spill_mb", side_effect=AssertionError("the shared accounting was asked for")):
        spilling_probe = attempt(rp.vram_probe)
    c("vram_probe: 300 MiB evicted is a spill of 300.0, in full: no 256 MiB floor and no pinned figure is taken off it (the shared accounting is not consulted)",
      spilling_probe[1] is None and spilling_probe[0][2] == 300.0 and rp.last_shared_allowance_mb == 0.0 and rp.amd_spill_mb() == 300.0, repr(spilling_probe))
    c("the stamp then reads the same 300 MiB, judged", rp.amd_vram_stamp()["vram_evicted_process_mb"] == 300.0 and rp.amd_vram_stamp()["vram_spill_judged"] is True)

    shutil.rmtree(base / "fd")
    rp._linux_probe_at = 0.0
    dedicated, _, _ = rp._gpu_memory_counters()
    c("a query that fails keeps the last readings and counts the failure (it never reads 0 in their place)", near(dedicated, 9216.0) and rp._shared_probe_failures == 1, f"{dedicated}")
    reset_pacing(rp, proc.root)
    rp._gpu_memory_counters()
    c("a first query that fails leaves dedicated_sampled False: a 0.0 before the first reading is not a reading", rp.dedicated_sampled is False and rp.amd_sampled is False and rp.amd_vram_stamp() == {})
    c("... and the spill it would judge is 0.0 with no reading behind it, which the stamp does not hide: nothing is claimed before the first query", rp.amd_spill_mb() == 0.0 and rp.amd_vram_stamp() == {})

    quiet = FakeProc(scratch / "c_quiet")
    quiet.process(me, "python3", {0: ("/dev/null", "pos:\t0\n")})
    reset_pacing(rp, quiet.root)
    dedicated, _, _ = rp._gpu_memory_counters()
    c("a process with no amdgpu file open reads 0.0 dedicated, and that is a sample (it holds nothing)", dedicated == 0.0 and rp.dedicated_sampled is True)
    nomem = FakeProc(scratch / "c_nomem")
    nomem.process(me, "python3", {3: (RENDER, fdinfo(style="none", client=1))})
    reset_pacing(rp, nomem.root)
    rp._gpu_memory_counters()
    c("a kernel that prints no memory lines is a failed query: not sampled, and the failure is counted", rp.dedicated_sampled is False and rp._shared_probe_failures == 1)
    noevict = FakeProc(scratch / "c_noevict")
    noevict.process(me, "python3", {3: (RENDER, fdinfo(client=2, vram_kib=2048 * 1024, evicted=False))})
    reset_pacing(rp, noevict.root)
    rp._gpu_memory_counters()
    stamp_ne = rp.amd_vram_stamp()
    c("a kernel that prints memory but no evicted line: VRAM is read, the evicted figure is None (never 0), and the stamp says the spill is NOT judged",
      near(rp.last_process_dedicated_mb, 2048.0) and rp.last_process_evicted_vram_mb is None and stamp_ne.get("vram_evicted_process_mb") is None
      and stamp_ne.get("vram_spill_judged") is False and rp.amd_spill_mb() == 0.0, repr(stamp_ne))

    # the core
    cprocs = FakeProc(scratch / "c_core")
    cprocs.process(me, "python3", {3: (RENDER, fdinfo(client=1, vram_kib=1024))})
    cprocs.process(300, "zethus-core", {3: (RENDER, fdinfo(client=7, vram_kib=7 * 1024 * 1024, gtt_kib=90 * 1024, evicted_kib=0))})
    cprocs.process(301, "zethus-core", {3: ("/dev/dri/renderD128", "drm-driver: nvidia\n")})
    reset_pacing(rp, cprocs.root)
    c("core_pid on an AMD host finds the one zethus-core on the card", rp.core_pid() == 300, repr(rp.core_pid()))
    rp._core_query_t = 0.0
    before_query = rp.time.monotonic()
    dedicated, judged = rp.core_gpu_memory_mb(0.0)
    c("the core's dedicated figure is its resident VRAM, and the figure beside it is its evicted VRAM (0.0 here), the one the guard judges", near(dedicated, 7168.0) and judged == 0.0, f"{dedicated} / {judged}")
    c("the core's raw GTT and evicted readings are kept", near(rp.last_core_gtt_mb, 90.0) and rp.last_core_evicted_vram_mb == 0.0 and rp.core_sampled)
    reading = rp.core_reading()
    c("the guard's reading IS written: a query that read the evicted line is counted, dated after this one began, and names the core's pid",
      reading is not None and reading["seq"] == 1 and reading["pid"] == 300 and reading["taken_at"] >= before_query and near(reading["dedicated_mb"], 7168.0), repr(reading))
    c("... and its judged figure is the evicted VRAM (0.0), which is what CoreGuard(figure='evicted') is handed", reading is not None and reading["shared_mb"] == 0.0)
    stamp = rp.core_vram_stamp(0.0, query=False)
    c("the core's event fields: pid, dedicated, null shared, raw GTT and evicted, sampled", stamp == {"core_pid": 300, "core_dedicated_mb": 7168.0, "core_shared_mb": None,
                                                                                                "core_gtt_mb": 90.0, "core_evicted_vram_mb": 0.0, "core_sampled": True}, repr(stamp))
    from app.engine import shared_accounting as acct
    guard = acct.CoreGuard(before_query - 1.0, figure="evicted")
    verdict_clean = guard.judge(reading, rp.time.monotonic())
    c("the evicted guard reads that reading as clean, from the real module's own stamp (not as unmeasured, which is what the unwired rule said)", verdict_clean["state"] == "clean" and verdict_clean["excess_mb"] == 0.0, repr(verdict_clean))
    (cprocs.root / "300" / "fdinfo" / "3").write_text(fdinfo(client=7, vram_kib=7 * 1024 * 1024, gtt_kib=90 * 1024, evicted_kib=640 * 1024))
    rp._core_query_t = 0.0
    dedicated, judged = rp.core_gpu_memory_mb(0.0)
    reading2 = rp.core_reading()
    c("a second query that finds 640 MiB evicted is a second sample, newer than the first, and its judged figure is 640.0",
      judged == 640.0 and reading2 is not None and reading2["seq"] == 2 and reading2["taken_at"] >= reading["taken_at"] and reading2["shared_mb"] == 640.0, repr(reading2))
    verdict_over = guard.judge(reading2, rp.time.monotonic())
    (cprocs.root / "300" / "fdinfo" / "3").write_text(fdinfo(client=7, vram_kib=7 * 1024 * 1024, gtt_kib=90 * 1024, evicted_kib=640 * 1024))
    rp._core_query_t = 0.0
    rp.core_gpu_memory_mb(0.0)
    verdict_breach = guard.judge(rp.core_reading(), rp.time.monotonic())
    c("the evicted guard calls the first 640 MiB over and the second a breach, and the reason says evicted VRAM", verdict_over["state"] == "over" and verdict_breach["breach"] is True
      and "evicted VRAM: 640.0 MB" in (verdict_breach["reason"] or ""), repr((verdict_over["state"], verdict_breach["state"], verdict_breach["reason"])))
    before_seq = rp.core_query_seq
    rp._core_query_t = rp.time.monotonic()
    rp.core_gpu_memory_mb()
    c("the rate limit holds on this host: a query asked for inside the interval is served from memory and counts nothing", rp.core_query_seq == before_seq, f"{before_seq} / {rp.core_query_seq}")
    rp._core_query_t = rp.time.monotonic() - 1.5
    rp.core_gpu_memory_mb()
    c("... and one older than AMD_CORE_QUERY_INTERVAL_S (1 s) is asked again although the default interval is 3 s: the procfs read costs a millisecond, so the guard asks about every second",
      rp.core_query_seq == before_seq + 1 and rp.AMD_CORE_QUERY_INTERVAL_S == 1.0, f"{before_seq} -> {rp.core_query_seq}")
    (cprocs.root / "300" / "fdinfo" / "3").write_text(fdinfo(client=7, vram_kib=7 * 1024 * 1024, gtt_kib=90 * 1024, evicted_kib=0))
    # a core whose kernel prints no evicted line: nothing is stamped, the guard stays unmeasured
    nev = FakeProc(scratch / "c_core_noevict")
    nev.process(me, "python3", {3: (RENDER, fdinfo(client=1, vram_kib=1024))})
    nev.process(310, "zethus-core", {3: (RENDER, fdinfo(client=7, vram_kib=3 * 1024 * 1024, evicted=False))})
    reset_pacing(rp, nev.root)
    rp._core_query_t = 0.0
    dedicated, judged = rp.core_gpu_memory_mb(0.0)
    c("a core whose kernel prints no evicted line: VRAM is read, nothing is stamped (core_reading() None, no count, no date), so the guard says unmeasured and never clean",
      near(dedicated, 3072.0) and rp.core_sampled and rp.last_core_evicted_vram_mb is None and rp.core_reading() is None and rp.core_query_seq == 0 and rp.last_core_taken_at == 0.0,
      f"{dedicated} / {rp.core_reading()}")
    reset_pacing(rp, cprocs.root)
    cprocs.process(302, "zethus-core", {3: (RENDER, fdinfo(client=8, vram_kib=1))})
    cprocs.gone(300)
    rp._core_search_at = -rp.CORE_RESCAN_INTERVAL_S
    c("a core that exits is dropped on the next call and the one still on the card is found", rp.core_pid() == 302, repr(rp.core_pid()))
    cprocs.process(303, "zethus-core", {3: (RENDER, fdinfo(client=9, vram_kib=1))})
    rp._core_pid = None
    rp._core_search_at = -rp.CORE_RESCAN_INTERVAL_S
    c("two cores on the card: None, and the engine says why once", rp.core_pid() is None and "core_ambiguous" in rp._announced)
    rp._core_pid = None
    rp._core_search_at = rp.time.monotonic()
    with mock.patch.object(rp.amd_fdinfo, "find_core", side_effect=AssertionError("searched")):
        again = attempt(rp.core_pid)
    c("with no core known the process table is not searched again inside CORE_RESCAN_INTERVAL_S", again == (None, None), repr(again))

    # the hosts that are not AMD stay as they were
    rp2, fake2 = import_pacing(None)
    reset_pacing(rp2, cprocs.root)
    canned = types.SimpleNamespace(stdout=f"{me}, 4096\n999, 1024\n", returncode=0)
    with mock.patch("subprocess.run", return_value=canned) as run:
        dedicated, shared, system = rp2._gpu_memory_counters()
    c("a Linux NVIDIA host still reads nvidia-smi and nothing else (4096 MiB for this pid)", near(dedicated, 4096.0) and shared == 0.0 and run.call_args[0][0][0] == "nvidia-smi" and rp2.amd_sampled is False)
    with mock.patch.object(rp2.amd_fdinfo, "find_core", side_effect=AssertionError("searched")):
        c("a Linux NVIDIA host has no core pid (None, no search of the process table)", rp2.core_pid() is None)
    c("and its events carry nothing new: the AMD stamp is empty", rp2.amd_vram_stamp() == {})
    rp2._core_pid = 123
    with mock.patch.object(rp2, "core_pid", return_value=123), mock.patch.object(rp2, "core_gpu_memory_mb", return_value=(10.0, 2.0)):
        old_shape = rp2.core_vram_stamp(0.0)
    c("its core stamp is the old shape: shared is a number and there are no GTT or evicted fields",
      old_shape == {"core_pid": 123, "core_dedicated_mb": 10.0, "core_shared_mb": 2.0, "core_sampled": rp2.core_sampled}, repr(old_shape))
    rp3, fake3 = import_pacing("7.2.0")
    reset_pacing(rp3, cprocs.root)
    sys.modules.pop("torch", None)
    return rp3


def layer_d(rec, rp, scratch):
    c = rec.check
    worker_mod = importlib.import_module("app.engine.worker")
    sys.modules["app.engine.rocm_pacing"] = rp
    importlib.import_module("app.engine").rocm_pacing = rp
    w = worker_mod.EngineWorker(queue.Queue(), queue.Queue())
    sent = []
    w._relay = types.SimpleNamespace(deliver=lambda event, terminal: sent.append(dict(event)))
    rp.amd_sampled, rp.last_process_gtt_mb, rp.last_process_evicted_vram_mb = True, 123.4, 7.0
    w.emit({"event": "step", "job_id": "j"})
    e = sent[-1]
    c("emit(): on an AMD host every event carries the raw GTT and evicted readings, their source, which figure is the spill, and vram_spill_judged True (the evicted line was read)",
      e.get("vram_gtt_process_mb") == 123.4 and e.get("vram_evicted_process_mb") == 7.0 and e.get("vram_counter_source") == "amdgpu_fdinfo"
      and e.get("vram_spill_figure") == "amd-evicted-vram" and e.get("vram_spill_judged") is True, repr(e))
    rp.last_process_evicted_vram_mb = None
    w.emit({"event": "step", "job_id": "j"})
    e = sent[-1]
    c("emit(): from a kernel that prints no evicted line the event says so: the evicted figure null and vram_spill_judged False (a 0.0 spill there is not a measurement)",
      e.get("vram_evicted_process_mb") is None and e.get("vram_spill_judged") is False, repr(e))
    rp.last_process_evicted_vram_mb = 7.0
    w.emit({"event": "vram", "job_id": "j", "vram_gtt_process_mb": 1.0})
    c("emit(): a field the event already has is not overwritten", sent[-1]["vram_gtt_process_mb"] == 1.0)
    rp.amd_sampled = False
    w.emit({"event": "step", "job_id": "j"})
    e = sent[-1]
    c("emit(): before the first reading, and on any other host, the event keeps its shape (no AMD field)", not any(k in e for k in ("vram_gtt_process_mb", "vram_evicted_process_mb", "vram_counter_source", "vram_spill_figure", "vram_spill_judged")), repr(sorted(e)))
    # the encode child's sampler (the worker route's cold text encode and the picture encodes run in a child that judges its own spill)
    ec = importlib.import_module("app.engine.encode_child")
    with mock.patch.object(rp, "_gpu_memory_counters", lambda: None):
        rp.last_process_evicted_vram_mb, rp.last_process_dedicated_mb = 0.0, 2048.0
        quiet_read = attempt(ec._SpillSampler(interval=0.01)._read)
        rp.last_process_evicted_vram_mb = 48.0
        spill_read = attempt(ec._SpillSampler(interval=0.01)._read)
        rp.last_process_evicted_vram_mb = None
        none_read = attempt(ec._SpillSampler(interval=0.01)._read)
    c("the encode child's sampler on this host: 0.0 evicted is a judged spill of 0.0 with no floor, and the reading names the evicted VRAM as its bar",
      quiet_read[1] is None and quiet_read[0] is not None and quiet_read[0]["judged_mb"] == 0.0 and quiet_read[0]["floor_mb"] == 0.0 and quiet_read[0].get("bar") == "evicted VRAM", repr(quiet_read))
    c("... 48 MiB evicted is a judged spill of 48.0 in full: no 256 MiB floor and no pinned figure comes off it",
      spill_read[1] is None and spill_read[0] is not None and spill_read[0]["judged_mb"] == 48.0 and spill_read[0]["raw_mb"] == 48.0 and spill_read[0]["floor_mb"] == 0.0, repr(spill_read))
    c("... a kernel that prints no evicted line gives no reading (None): a reading that was not made is not a sample, and not a clean one", none_read == (None, None), repr(none_read))
    sampler = ec._SpillSampler(interval=0.01)
    said = io.StringIO()
    with redirect_stderr(said):
        first_over = sampler.observe(spill_read[0], 0.0)
        second_over = sampler.observe(spill_read[0], 0.0)
    c("... two successive readings of 48 MiB end the child, and the sentence names the evicted VRAM bar and not the shared GPU memory one",
      first_over is False and second_over is True and "breached the evicted VRAM bar: judged spill 48.0 MB then 48.0 MB" in said.getvalue() and "shared GPU memory bar" not in said.getvalue(), said.getvalue()[:200])
    plain = ec._SpillSampler(interval=0.01)
    said_plain = io.StringIO()
    with redirect_stderr(said_plain):
        plain.observe({"raw_mb": 400.0, "judged_mb": 144.0, "floor_mb": 256.0, "pinned_registered_mb": 0.0, "pinned_allocator_mb": 0.0}, 0.0)
        plain.observe({"raw_mb": 400.0, "judged_mb": 144.0, "floor_mb": 256.0, "pinned_registered_mb": 0.0, "pinned_allocator_mb": 0.0}, 0.0)
    c("a reading that names no bar (every other host's) keeps the sentence the other probes pin: 'breached the shared GPU memory bar'", "breached the shared GPU memory bar" in said_plain.getvalue(), said_plain.getvalue()[:160])

    tree = ast.parse((BACKEND / "app" / "engine" / "amd_fdinfo.py").read_text(encoding="utf-8"))
    imported = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names} | {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    c("amd_fdinfo imports the standard library only (the gateway side may import it; no torch, no ROCm runtime)", imported <= {"__future__", "os", "dataclasses", "typing"}, repr(sorted(imported)))
    opens = [n for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str) and ("/dev/kfd" in n.value or n.value.rstrip("/") == "/dev/dri")]
    c("and it never opens a device node: the only /dev/dri string is the prefix a symlink target is compared with", all(n.value == "/dev/dri/" for n in opens), repr([n.value for n in opens]))


def run_all(fd, quiet):
    rec = Recorder(quiet)
    scratch = Path(tempfile.mkdtemp(prefix="run_", dir=SCRATCH))
    try:
        layer_a(fd, rec)
        layer_b(fd, rec, scratch)
        rp = layer_c(fd, rec, scratch)
        layer_d(rec, rp, scratch)
    except Exception as exc:                 # noqa: BLE001 - a layer that dies is a failure, said with where
        import traceback
        rec.check("the probe itself ran to the end", False, "".join(traceback.format_exception_only(type(exc), exc)).strip() + " @ " + traceback.format_exc(limit=-2).splitlines()[-3].strip())
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
        sys.modules.pop("torch", None)
    return rec


@contextmanager
def mutant(name):
    """The module with one thing broken on purpose; every ruler above must see it."""
    global PACING_HOOK
    fd = importlib.import_module("app.engine.amd_fdinfo")
    patches, hooks = [], []
    if name == "no dedupe: every descriptor is its own client":
        patches.append(mock.patch.object(fd.DrmClient, "identity", property(lambda self: ())))
    elif name == "sizes read as bytes whatever the unit":
        patches.append(mock.patch.dict(fd._UNITS, {"kib": 1, "mib": 1}))
    elif name == "an absent evicted line reads 0":
        real = fd._size
        patches.append(mock.patch.object(fd, "_size", lambda fields, *keys: ((0, keys[0]) if keys == ("amd-evicted-vram",) and real(fields, *keys)[0] is None else real(fields, *keys))))
    elif name == "any driver is an amdgpu client":
        real_fields = fd._fields
        patches.append(mock.patch.object(fd, "_fields", lambda text: dict(real_fields(text), **{"drm-driver": "amdgpu"}) if "drm-driver" in real_fields(text) else real_fields(text)))
    elif name == "pdev is ignored":
        real_pm = fd.process_memory
        patches.append(mock.patch.object(fd, "process_memory", lambda pid, proc_root=fd.PROC_ROOT, pdev=None: real_pm(pid, proc_root, None)))
    elif name == "a core needs no card":
        patches.append(mock.patch.object(fd.ProcessMemory, "present", property(lambda self: True)))
    elif name == "a file with no memory lines counts as a reading":
        patches.append(mock.patch.object(fd.ProcessMemory, "memory_reported", property(lambda self: True)))
    elif name == "GTT is the judged shared figure":
        def hook(rp):
            real = rp._amd_linux_gpu_memory_counters

            def gtt_judged():
                out = real()
                rp.last_process_shared_mb = rp.last_process_gtt_mb
                return out[0], rp.last_process_shared_mb, out[2]
            rp._amd_linux_gpu_memory_counters = gtt_judged
        hooks.append(hook)
    elif name == "the spill is judged with the Windows accounting (pinned figure and floor)":
        def hook(rp):
            def windows_spill():
                rp._gpu_memory_counters()
                held = rp.pinned_held_mb()
                return rp.shared_accounting.spill_mb(rp.last_process_evicted_vram_mb or 0.0, held, held)
            rp.amd_spill_mb = windows_spill
        hooks.append(hook)
    elif name == "the spill is the GTT figure, not the evicted one":
        def hook(rp):
            rp.amd_spill_mb = lambda: rp.last_process_gtt_mb
        hooks.append(hook)
    elif name == "a kernel with no evicted line reads as judged":
        def hook(rp):
            def always_judged():
                stamp = {"vram_gtt_process_mb": round(rp.last_process_gtt_mb, 1),
                         "vram_evicted_process_mb": None if rp.last_process_evicted_vram_mb is None else round(rp.last_process_evicted_vram_mb, 1),
                         "vram_counter_source": "amdgpu_fdinfo", "vram_spill_figure": "amd-evicted-vram", "vram_spill_judged": True}
                return stamp if rp.amd_sampled else {}
            rp.amd_vram_stamp = always_judged
        hooks.append(hook)
    elif name == "the core's query stamps nothing for the guard":
        def hook(rp):
            real = rp._amd_linux_core_memory

            def silent(pid):
                seq, taken, owner = rp.core_query_seq, rp.last_core_taken_at, rp.last_core_query_pid
                out = real(pid)
                with rp._core_lock:
                    rp.core_query_seq, rp.last_core_taken_at, rp.last_core_query_pid = seq, taken, owner
                return out
            rp._amd_linux_core_memory = silent
        hooks.append(hook)
    elif name == "the core's query stamps the guard when the evicted line was not printed":
        def hook(rp):
            real = rp._amd_linux_core_memory

            def always_stamping(pid):
                out = real(pid)
                with rp._core_lock:
                    if rp.last_core_evicted_vram_mb is None:
                        rp.core_query_seq += 1
                        rp.last_core_taken_at = rp.time.monotonic()
                        rp.last_core_query_pid = pid
                return out
            rp._amd_linux_core_memory = always_stamping
        hooks.append(hook)
    elif name == "the encode child's sampler keeps the shared accounting on this host":
        def old_read(self):
            from app import config
            from app.engine import rocm_pacing, shared_accounting
            try:
                rocm_pacing._gpu_memory_counters()
            except Exception:                                                       # noqa: BLE001
                return None
            raw = float(rocm_pacing.last_process_shared_mb)
            registered, allocator = rocm_pacing.pinned_registered_mb(), rocm_pacing.pinned_allocator_mb()
            return {"raw_mb": raw, "dedicated_mb": float(rocm_pacing.last_process_dedicated_mb), "pinned_registered_mb": registered, "pinned_allocator_mb": allocator,
                    "floor_mb": float(config.VRAM_SHARED_FLOOR_MB), "judged_mb": shared_accounting.spill_mb(raw, registered, allocator)}
        ec = importlib.import_module("app.engine.encode_child")
        patches.append(mock.patch.object(ec._SpillSampler, "_read", old_read))
    elif name == "the core's judged figure is its GTT":
        def hook(rp):
            real = rp._amd_linux_core_memory

            def gtt_core(pid):
                out = real(pid)
                with rp._core_lock:
                    if rp.last_core_query_pid == pid:
                        rp.last_core_shared_mb = rp.last_core_gtt_mb
                return out
            rp._amd_linux_core_memory = gtt_core
        hooks.append(hook)
    else:
        raise KeyError(name)
    for p in patches:
        p.start()
    PACING_HOOK = (lambda module: [hook(module) for hook in hooks]) if hooks else None
    try:
        yield
    finally:
        PACING_HOOK = None
        mock.patch.stopall()


MUTANTS = (
    "no dedupe: every descriptor is its own client",
    "sizes read as bytes whatever the unit",
    "an absent evicted line reads 0",
    "any driver is an amdgpu client",
    "pdev is ignored",
    "a core needs no card",
    "a file with no memory lines counts as a reading",
    "GTT is the judged shared figure",
    "the spill is judged with the Windows accounting (pinned figure and floor)",
    "the spill is the GTT figure, not the evicted one",
    "a kernel with no evicted line reads as judged",
    "the core's query stamps nothing for the guard",
    "the core's query stamps the guard when the evicted line was not printed",
    "the core's judged figure is its GTT",
    "the encode child's sampler keeps the shared accounting on this host",
)


def main(argv):
    self_test = "--self-test" in argv
    fd = importlib.import_module("app.engine.amd_fdinfo")
    rec = run_all(fd, quiet=False)
    print(f"\n{rec.passes} passed, {len(rec.failed)} failed")
    if rec.failed:
        return 1
    if not self_test:
        print("(--self-test also runs the mutants; the first process on the card is where the memory lines of a real kernel are read for the first time)")
        return 0
    survivors = []
    for name in MUTANTS:
        try:
            with mutant(name):
                result = run_all(importlib.import_module("app.engine.amd_fdinfo"), quiet=True)
        finally:
            mock.patch.stopall()
        killed = bool(result.failed)
        print(f"[{'KILLED ' if killed else 'SURVIVED'}] mutant: {name}" + (f"  ({len(result.failed)} checks red, first: {result.failed[0]})" if killed else ""))
        if not killed:
            survivors.append(name)
    shutil.rmtree(SCRATCH, ignore_errors=True)
    print(f"\n{len(MUTANTS) - len(survivors)} of {len(MUTANTS)} mutants killed")
    return 1 if survivors else 0


if __name__ == "__main__":
    try:
        code = main(sys.argv[1:])
    finally:
        shutil.rmtree(SCRATCH, ignore_errors=True)
    sys.exit(code)

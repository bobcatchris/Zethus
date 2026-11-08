"""CPU-only probe: the AMD lease runner for device tests, run against a fake machine (AMD TP1, Linux).

    python tools/ops/probe_amd_gpu_check.py

native/tools/run_gpu_check_amd.py is what will put a device test on the Radeon RX 9070 XT: it checks the release, who else has the card, the memory
that is free, takes the lane lock, caps the child's host memory, pins the card for the child, samples the board and the child, and writes the receipt a
qualification claim is read from. This probe runs that script's own `main` against a fake sysfs, a fake procfs and a fake repository with a shell
script for a test binary, all under a scratch directory. The real /sys and /proc are never read for a card or for another process (every call here
names fake roots, or reads no card at all), no device node is opened, no GPU runtime is loaded, nothing touches a card.

Six layers, and each ruler must go RED on the mutants named for it (a ruler that reads green on its own mutants is not measuring anything):

  A  the pieces     the release token's words, the KFD topology read into GPU nodes (the n-th GPU is the ROCm index, a CPU node is not a GPU, the PCI
                    address decoded from the location id), the card read from sysfs, the free-card rules over a card and a scan of holders (a foreign
                    process, an allowed one by name or pid, too little VRAM, VRAM no readable process accounts for, an unreadable process only when
                    strict), the memory cap's command line, and the scan of the plugin's sources for host-memory allocations
  B  the status     --status-only on the fake machine: free, held by a foreigner, allowed by name, by pid, the release required before any read of the
                    card, the card unknown
  C  the dry run    a host-only binary: no lease taken, no lock, no card read with the real /sys, every GPU hidden from the child, the plugin search
                    variables the run must not inherit removed, the verdicts of a passing, failing, skipped and silent binary
  D  the real run   the release, the lane lock, the refusals that run nothing and write nothing, the child's environment (lease held, the card chosen by
                    its ROCm index, HIP over it, NVIDIA hidden, the SDK the build used), the board and child figures in the receipt, the verdicts, the
                    timeout that kills the child's whole group and nothing else
  E  the source     the runner must not call any tool that opens the card (rocminfo, rocm-smi, amd-smi, clinfo, nvidia-smi) or a device node
  F  the arguments  what the binary is started with: the arguments CTest registers for it (read from the build tree's CTestTestfile.cmake, the exact test
                    name only), an operator's --filter instead of them, --no-ctest-args for none, the receipt saying which of the three happened, the
                    dry run doing the same, and a file that cannot be read meaning none

Any Python 3.10+ on Linux will do. Exit 1 on any failure; --self-test also runs every mutant and exits 1 if one reads green."""
from __future__ import annotations

import ast
import contextlib
import fcntl
import importlib
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
RUNNER = ROOT / "native" / "tools" / "run_gpu_check_amd.py"
sys.path.insert(0, str(ROOT / "backend"))
SCRATCH = Path(tempfile.mkdtemp(prefix="probe_amd_gpu_check_", dir=os.environ.get("TMPDIR") or None))

KIB, MIB = 1024, 1024 * 1024
CARD, OTHER_CARD, NO_SUCH = "0000:03:00.0", "0000:0a:00.0", "0000:ff:00.0"
RENDER = "/dev/dri/renderD128"
PRESET = "linux-gcc-hip-release"
TOKEN = "go 9070 -- probe, not the owner"


def load(source: str | None = None, tag: str = "run_gpu_check_amd_probe"):
    """The runner's module, from the file or from mutated text, in a namespace of its own so that a mutant never leaks into the next run."""
    module = types.ModuleType(tag)
    module.__file__ = str(RUNNER)
    sys.modules[tag] = module
    try:
        exec(compile(source if source is not None else RUNNER.read_text(encoding="utf-8"), str(RUNNER), "exec"), module.__dict__)  # noqa: S102 (the runner, or its mutant)
    except BaseException:
        sys.modules.pop(tag, None)
        raise
    return module


# ---- the fixtures ----------------------------------------------------------------------------------------------------------------------------------------

def fdinfo(pdev=CARD, client=29, vram_kib=0, gtt_kib=0, evicted_kib=0):
    """One fdinfo file as amdgpu prints it (the keys the reader uses; the fdinfo probe holds the other shapes)."""
    lines = ["pos:\t0", "flags:\t02100002", "drm-driver:\tamdgpu", f"drm-pdev:\t{pdev}", f"drm-client-id:\t{client}", "drm-client-name:\tfake"]
    for region, kib in (("cpu", 0), ("gtt", gtt_kib), ("vram", vram_kib)):
        lines += [f"drm-total-{region}:\t{kib} KiB", f"drm-shared-{region}:\t0 KiB", f"drm-resident-{region}:\t{kib} KiB"]
    lines += [f"amd-evicted-vram:\t{evicted_kib} KiB", f"amd-requested-vram:\t{vram_kib} KiB", f"amd-requested-gtt:\t{gtt_kib} KiB"]
    return "\n".join(lines) + "\n"


def gpu_node(location, target, simd=96, unique="0"):
    return f"cpu_cores_count 0\nsimd_count {simd}\nlocation_id {location}\ndomain 0\nunique_id {unique}\ngfx_target_version {target}\n"


SCRIPT = r"""#!/bin/bash
echo "$$" > "$PROBE_MARK/ran"
if [ "$#" -gt 0 ]; then printf '%s\n' "$@" > "$PROBE_MARK/args"; else : > "$PROBE_MARK/args"; fi
printenv | sort | grep -E '^(ZETHUS_GPU_LEASE_HELD|HIP_VISIBLE_DEVICES|ROCR_VISIBLE_DEVICES|CUDA_VISIBLE_DEVICES|ROCM_PATH|HIP_PATH|HSA_OVERRIDE_GFX_VERSION|ZETHUS_BACKEND_DLL_DIRS|ZETHUS_BACKEND_NO_CONVENTIONAL_DIRS)='
if [ -n "$PROBE_PROC" ]; then
  mkdir -p "$PROBE_PROC/$$/fd" "$PROBE_PROC/$$/fdinfo"
  ln -s /dev/dri/renderD128 "$PROBE_PROC/$$/fd/3"
  cp "$PROBE_FDINFO" "$PROBE_PROC/$$/fdinfo/3"
  echo fake_gpu_test > "$PROBE_PROC/$$/comm"
  trap 'rm -rf "$PROBE_PROC/$$"; if [ -n "$PROBE_SYS_RESTORE" ]; then echo "$PROBE_SYS_RESTORE" > "$PROBE_SYS_FILE"; fi' EXIT
fi
if [ -n "$PROBE_SYS_FILE" ]; then echo "$PROBE_SYS_PEAK" > "$PROBE_SYS_FILE"; fi
if [ -n "$PROBE_LOCK" ]; then if flock -n "$PROBE_LOCK" true 2>/dev/null; then echo "LOCK_STATE=free"; else echo "LOCK_STATE=held"; fi; fi
if [ -n "$PROBE_BG" ]; then sleep 29.77 & echo $! > "$PROBE_MARK/bg.pid"; fi
sleep "${PROBE_SLEEP:-0.3}"
echo "${PROBE_SUMMARY:-3 tests run, 0 failed, 1 skipped}"
exit "${PROBE_EXIT:-0}"
"""


class Box:
    """A fake machine: sysfs with two GPUs (the card under test is the second), a procfs, and a repository with a build tree holding one test binary."""

    base = SCRATCH            # run_layers points this at a directory of its own for every run, so that no run finds the last one's machine

    def __init__(self, name, used_mib=300, total_mib=16304, gtt_used_mib=200, token=TOKEN):
        self.root = Box.base / name
        self.sys, self.proc, self.repo, self.mark = self.root / "sys", self.root / "proc", self.root / "repo", self.root / "mark"
        self.rocm = self.root / "rocm"
        for path in (self.sys, self.proc, self.mark, self.rocm / ".info"):
            path.mkdir(parents=True)
        (self.rocm / ".info" / "version").write_text("7.2.4-fake\n")
        dev = self.sys / "bus" / "pci" / "devices"
        for pdev, vram in ((OTHER_CARD, 24560), (CARD, total_mib)):
            (dev / pdev / "power").mkdir(parents=True)
            for name_, text in (("vendor", "0x1002"), ("device", "0x7550" if pdev == CARD else "0x744c"), ("current_link_speed", "16.0 GT/s PCIe"),
                                ("current_link_width", "16"), ("mem_info_vram_total", str(vram * MIB)), ("mem_info_vram_used", str(used_mib * MIB)),
                                ("mem_info_gtt_total", str(32768 * MIB)), ("mem_info_gtt_used", str(gtt_used_mib * MIB))):
                (dev / pdev / name_).write_text(text + "\n")
            (dev / pdev / "power" / "runtime_status").write_text("active\n")
        nodes = self.sys / "class" / "kfd" / "kfd" / "topology" / "nodes"
        for number, props in ((0, "cpu_cores_count 24\nsimd_count 0\nlocation_id 0\ndomain 0\nunique_id 0\ngfx_target_version 0\n"),
                              (1, gpu_node(0x0A << 8, 110000)),
                              (2, gpu_node(0x03 << 8, 120001, unique="14736381847266009811"))):
            (nodes / str(number)).mkdir(parents=True)
            (nodes / str(number) / "properties").write_text(props)
        (nodes / "notanode").mkdir()
        bindir = self.repo / "Temp" / "build" / PRESET / "bin"
        bindir.mkdir(parents=True)
        (self.repo / "Temp" / "build" / PRESET / "CMakeCache.txt").write_text(f"CMAKE_BUILD_TYPE:STRING=Release\nZETHUS_HIP_ROOT:PATH={self.rocm}\n")
        script = bindir / "fake_gpu_test"
        script.write_text(SCRIPT)
        script.chmod(0o755)
        if token is not None:
            (self.repo / "Temp" / "GO_9070").write_text(token + "\n")
        self.fdinfo = self.root / "fdinfo_child"
        self.fdinfo.write_text(fdinfo(vram_kib=512 * 1024, gtt_kib=64 * 1024, evicted_kib=0))
        self.vram_used_file = dev / CARD / "mem_info_vram_used"

    def holder(self, pid, comm, vram_mib=100, pdev=CARD):
        base = self.proc / str(pid)
        (base / "fd").mkdir(parents=True)
        (base / "fdinfo").mkdir()
        (base / "comm").write_text(comm[:15] + "\n")
        os.symlink(RENDER, base / "fd" / "3")
        (base / "fdinfo" / "3").write_text(fdinfo(pdev=pdev, vram_kib=vram_mib * KIB))

    def bystander(self, pid, comm="bash"):
        base = self.proc / str(pid)
        (base / "fd").mkdir(parents=True)
        (base / "fdinfo").mkdir()
        (base / "comm").write_text(comm + "\n")
        os.symlink("/dev/null", base / "fd" / "0")

    def argv(self, *more, test="fake_gpu_test"):
        return ["--repo", str(self.repo), "--sysfs-root", str(self.sys), "--proc-root", str(self.proc), "--pdev", CARD, "--sample-ms", "20",
                "--timeout-min", "0.5", "--test", test, *more]

    def env(self, **extra):
        env = {"PROBE_MARK": str(self.mark), "PROBE_PROC": str(self.proc), "PROBE_FDINFO": str(self.fdinfo), "PROBE_SYS_FILE": str(self.vram_used_file),
               "PROBE_SYS_PEAK": str(9000 * MIB), "PROBE_SYS_RESTORE": str(self.vram_used_file.read_text().strip()),
               "PROBE_LOCK": str(self.repo / "Temp" / "gpu_amd.lock")}
        env.update(extra)
        return env

    def ran(self):
        return (self.mark / "ran").exists()

    def receipts(self, suffix=None):
        """What is under outputs/receipts (the real runs')."""
        folder = self.repo / "outputs" / "receipts"
        if not folder.is_dir():
            return []
        return sorted(folder.glob("*.json" if suffix is None else f"*_{suffix}.json"))

    def dry_receipts(self, suffix):
        folder = self.repo / "Temp" / "gpu_check_amd_dryrun"
        return sorted(folder.glob(f"*/*_{suffix}.json")) if folder.is_dir() else []

    def log_lines(self):
        logs = sorted((self.repo / "Temp" / "gpu_check_amd").glob("*/fake_gpu_test.log")) + sorted((self.repo / "Temp" / "gpu_check_amd_dryrun").glob("*/fake_gpu_test.log"))
        return logs[-1].read_text().splitlines() if logs else []


def run_main(mod, argv, env=None):
    """(exit code, what it printed). The child inherits `env` on top of this process's, and the cap is replaced by plain `nice` so the probe starts no scope."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out), mock.patch.dict(os.environ, env or {}), mock.patch.object(mod, "memory_cap_prefix", return_value=["nice", "-n", "5"]):
        code = mod.main(argv)
    return code, out.getvalue()


class Recorder:
    def __init__(self, quiet):
        self.quiet, self.passes, self.failed, self.details = quiet, 0, [], []

    def check(self, label, ok, detail=""):
        if ok:
            self.passes += 1
        else:
            self.failed.append(label)
            self.details.append(detail)
        if not self.quiet:
            print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f"  -- {detail}" if detail and not ok else ""))


def attempt(function, *args, **kwargs):
    """(result, None) or (None, the exception): a check reads the exception as the answer, and a probe that dies is not a probe."""
    try:
        return function(*args, **kwargs), None
    except BaseException as exc:             # noqa: BLE001
        return None, exc


def receipt_of(box, suffix):
    found = box.dry_receipts(suffix) if suffix.startswith("dryrun") else box.receipts(suffix)
    return json.loads(found[-1].read_text()) if found else None


def env_lines(box):
    return {line.split("=", 1)[0]: line.split("=", 1)[1] for line in box.log_lines() if "=" in line and line.split("=", 1)[0].isupper()}


# ---- A: the pieces ----------------------------------------------------------------------------------------------------------------------------------------

def layer_a(mod, rec):
    c = rec.check
    fd = importlib.import_module("app.engine.amd_fdinfo")
    box = Box("a")
    go = Box.base / "go_files"
    go.mkdir(exist_ok=True)
    cases = {"ok": ("go 9070\n", "go 9070"), "upper": ("GO 9070 msg-31 2026\n", "GO 9070 msg-31 2026"), "lead": ("ok go 9070\n", None), "empty": ("", None),
             "second": ("hello\ngo 9070\n", None), "other": ("go 9071\n", None), "space": ("  go 9070 x  \n", "go 9070 x")}
    for name, (text, want) in cases.items():
        (go / name).write_text(text)
    c("the release token is a file whose first line starts 'go 9070' in any case, and its line is what the receipt will carry",
      all(mod.read_go(go / name) == want for name, (text, want) in cases.items()), str({n: mod.read_go(go / n) for n in cases}))
    c("a missing token file is no release", mod.read_go(go / "absent") is None)

    nodes = mod.kfd_gpu_nodes(box.sys)
    c("the KFD topology gives the GPU nodes in node order and leaves out the CPU node and a directory that is not a node",
      [n["node"] for n in nodes] == [1, 2], str(nodes))
    c("a node's PCI address is decoded from its location id: bus, device, function after the domain",
      [n["pdev"] for n in nodes] == [OTHER_CARD, CARD], str(nodes))
    c("a node's gfx name is decoded from gfx_target_version: 110000 is gfx1100, 120001 is gfx1201", [n["gfx"] for n in nodes] == ["gfx1100", "gfx1201"], str(nodes))
    c("a node's unique id is kept as text", nodes[1]["unique_id"] == "14736381847266009811")
    odd = Box.base / "odd" / "class" / "kfd" / "kfd" / "topology" / "nodes"
    for number, props in ((0, "simd_count 8\n"), (1, gpu_node(0x03 << 8 | 0x10 | 0x1, 90010)), (2, "simd_count x\nlocation_id 1\n")):
        (odd / str(number)).mkdir(parents=True)
        (odd / str(number) / "properties").write_text(props)
    odd_nodes = mod.kfd_gpu_nodes(Box.base / "odd")
    c("a node without a location id or with figures that are not numbers is skipped, a function number and a device number decode (0000:03:02.1), gfx90a keeps its letter",
      [n["pdev"] for n in odd_nodes] == ["0000:03:02.1"] and odd_nodes[0]["gfx"] == "gfx90a", str(odd_nodes))
    c("no topology directory is no nodes", mod.kfd_gpu_nodes(Box.base / "nowhere") == [])

    card = mod.read_card(box.sys, CARD)
    c("the card is read from sysfs: ids, link, runtime state, VRAM and GTT in MiB",
      card is not None and (card.vendor, card.device, card.link, card.runtime_status) == ("0x1002", "0x7550", "16.0 GT/s PCIe x16", "active")
      and (card.vram_total_mib, card.vram_used_mib, card.vram_free_mib, card.gtt_used_mib) == (16304, 300, 16004, 200), repr(card))
    c("the card's ROCm index is its place among the GPU nodes (1, not its node number 2 and not 0), and its gfx and unique id come from its node",
      card is not None and (card.hip_index, card.gfx, card.unique_id) == (1, "gfx1201", "14736381847266009811"), repr(card))
    c("a PCI device that is not there is None", mod.read_card(box.sys, NO_SUCH) is None)
    lone = Box.base / "lone"
    (lone / "bus" / "pci" / "devices" / CARD).mkdir(parents=True)
    bare = mod.read_card(lone, CARD)
    c("a card with no KFD node has no ROCm index and no figures it cannot read", bare is not None and bare.hip_index is None and bare.vram_free_mib is None, repr(bare))
    c("board_memory gives (VRAM used, VRAM free, GTT used) in MiB, and None when the counters cannot be read",
      mod.board_memory(box.sys, CARD) == (300, 16004, 200) and mod.board_memory(lone, CARD) is None, str(mod.board_memory(box.sys, CARD)))

    def scan(*holders, unreadable=0):
        made = []
        for pid, name, vram in holders:
            client = fd.parse_fdinfo(fdinfo(vram_kib=vram * KIB))
            made.append(fd.Holder(pid=pid, name=name, memory=fd.ProcessMemory(pid=pid, clients=(client,))))
        return fd.HolderScan(holders=tuple(made), unreadable=unreadable)

    def reasons(card_, scan_, allow_proc=(), allow_pid=(), strict=False, min_free=4096, max_hidden=1024):
        return mod.not_free_reasons(card_, scan_, list(allow_proc), list(allow_pid), strict, min_free, max_hidden)

    free_card = mod.read_card(box.sys, CARD)
    c("an empty card with room is free", reasons(free_card, scan()) == [], str(reasons(free_card, scan())))
    c("a card that is not there is not free", reasons(None, scan()) != [])
    foreign = reasons(free_card, scan((77, "python3", 1900)))
    c("another process with the card open is a reason, named with its pid", len(foreign) == 1 and "77 python3" in foreign[0], str(foreign))
    c("a holder allowed by program name is not a reason", reasons(free_card, scan((77, "python3", 1900)), allow_proc=["python3"]) == [])
    c("a holder allowed by pid is not a reason, and another pid is", reasons(free_card, scan((77, "python3", 1900)), allow_pid=[77]) == []
      and reasons(free_card, scan((78, "python3", 1900)), allow_pid=[77]) != [])
    c("a holder allowed by one name is not excused by another's: two holders, one allowed, one reason", len(reasons(free_card, scan((77, "a", 100), (78, "b", 100)), allow_proc=["a"])) == 1)
    tight = mod.read_card(Box("a_tight", used_mib=14000).sys, CARD)
    low = reasons(tight, scan((77, "x", 14000)), allow_proc=["x"])
    c("less VRAM free than the run requires is a reason that gives both figures", len(low) == 1 and "2304" in low[0] and "4096" in low[0], str(low))
    c("exactly the required VRAM free is enough", reasons(mod.read_card(Box("a_exact", used_mib=16304 - 4096).sys, CARD), scan((77, "x", 12208)), allow_proc=["x"]) == [])
    busy = mod.read_card(Box("a_busy", used_mib=6000).sys, CARD)
    hidden = reasons(busy, scan())
    c("VRAM in use that no readable process accounts for is a reason when it is over the allowance, with the figure", len(hidden) == 1 and "6000" in hidden[0], str(hidden))
    c("the allowance moves that line, and what a readable holder accounts for is not hidden", reasons(busy, scan(), max_hidden=8000) == []
      and reasons(busy, scan((77, "x", 5500)), allow_proc=["x"]) == [])
    c("hidden VRAM is the difference and never negative: holders over the board's figure leave it at zero",
      mod.unattributed_vram_mib(free_card, scan((77, "x", 9000))) == 0.0 and mod.unattributed_vram_mib(free_card, scan()) == 300.0
      and mod.unattributed_vram_mib(None, scan()) is None)
    c("a process that could not be read is no reason by itself, and is one when strictness is asked for",
      reasons(free_card, scan(unreadable=40)) == [] and len(reasons(free_card, scan(unreadable=40), strict=True)) == 1)
    c("a card whose VRAM cannot be read is not free", reasons(bare, scan()) != [])

    with mock.patch.object(mod.shutil, "which", return_value=None):
        none_available, exc = attempt(mod.memory_cap_prefix, "8G", False)
        uncapped, _ = attempt(mod.memory_cap_prefix, "8G", True)
    c("with no way to cap the child's memory the runner refuses unless it was told to run without one",
      none_available is None and isinstance(exc, RuntimeError) and uncapped == ["nice", "-n", "5"], f"{none_available} {exc} {uncapped}")
    with mock.patch.object(mod.shutil, "which", return_value="/usr/bin/x"), mock.patch.object(mod, "run_text", return_value=(0, "")):
        capped = mod.memory_cap_prefix("8G", False)
    c("the cap is a systemd scope with MemoryMax and no swap, at oom_score_adj 1000, with nice",
      "MemoryMax=8G" in capped and "MemorySwapMax=0" in capped and capped[capped.index("choom") + 1:capped.index("choom") + 3] == ["-n", "1000"] and "nice" in capped, str(capped))
    with mock.patch.object(mod.shutil, "which", return_value="/usr/bin/x"), mock.patch.object(mod, "run_text", return_value=(1, "denied")):
        refused, exc = attempt(mod.memory_cap_prefix, "8G", False)
    c("a scope the user manager will not make is no cap: refuse", refused is None and isinstance(exc, RuntimeError), f"{refused} {exc}")

    class FakeChild:
        pid = 31337

        def __init__(self, outcomes):
            self.outcomes, self.waits = list(outcomes), []

        def wait(self, timeout=None):
            self.waits.append(timeout)
            outcome = self.outcomes.pop(0)
            if outcome == "timeout":
                raise subprocess.TimeoutExpired("fake", timeout)
            return outcome

    killed = []
    quick = FakeChild([0])
    c("a child that ends in time is (its exit code, not timed out, not hung) and nothing is killed", mod.finish(quick, 5.0, 2.0, kill=killed.append) == (0, False, False) and killed == [])
    slow = FakeChild(["timeout", -9])
    c("a child past its time is killed once, by pid, and its exit code is read within the kill wait",
      mod.finish(slow, 5.0, 2.0, kill=killed.append) == (-9, True, False) and killed == [31337] and slow.waits == [5.0, 2.0], f"{killed} {slow.waits}")
    killed.clear()
    stuck = FakeChild(["timeout", "timeout"])
    c("a child still there after the kill wait is hung: no exit code, timed out, hung", mod.finish(stuck, 5.0, 2.0, kill=killed.append) == (None, True, True) and killed == [31337])

    def gone(pid):
        raise ProcessLookupError

    c("a child that is already gone when it is killed is not an error", mod.finish(FakeChild(["timeout", -9]), 5.0, 2.0, kill=gone) == (-9, True, False))

    fake = Box.base / "wedge_proc"
    for pid, state in ((901, "S (sleeping)"), (902, "D (disk sleep)"), (903, "Z (zombie)"), (904, "X (dead)")):
        (fake / str(pid)).mkdir(parents=True)
        (fake / str(pid) / "status").write_text(f"Name:\tx\nState:\t{state}\nPid:\t{pid}\n")
    (fake / "905").mkdir()
    c("a process is alive when its directory is there and it is not a zombie or dead: sleeping, in disk wait, and one with no status file are; zombie, dead and absent are not",
      [mod.pid_alive(pid, str(fake)) for pid in (901, 902, 903, 904, 905, 906)] == [True, True, False, False, True, False])
    marker = Box.base / "marker.json"
    marker.write_text(json.dumps({"pid": 902, "test": "hip_gpu_test", "since": "2026-11-05T09:00:00+00:00"}))
    reason = mod.wedged_reason(marker, str(fake))
    c("a wedge marker whose process is still there is a reason that names the pid and the test", reason is not None and "902" in reason and "hip_gpu_test" in reason, str(reason))
    marker.write_text(json.dumps({"pid": 903, "test": "x", "since": "y"}))
    c("a marker whose process is a zombie or gone is no reason", mod.wedged_reason(marker, str(fake)) is None)
    marker.write_text("not json")
    c("a marker that cannot be read is no reason, and neither is no marker", mod.wedged_reason(marker, str(fake)) is None and mod.wedged_reason(Box.base / "none.json", str(fake)) is None)

    found = mod.scan_host_paged_calls()
    c("the scan of the plugin sources names every call it looked for and where the plugin allocates pinned host memory (the staging ring)",
      set(found["calls_searched"]) >= {"hipMallocManaged", "hipHostMalloc", "hipHostRegister", "hipMallocHost"} and any("hipHostMalloc" in hit for hit in found["found"]), str(found["found"])[:300])
    c("the scan reports file and call, never just a count", all(": hip" in hit for hit in found["found"]))
    c("a ROCm root is the one named, else the SDK the build was configured with, else ROCM_PATH",
      mod.rocm_root_of(box.repo / "Temp" / "build" / PRESET, "/x/y") == "/x/y" and mod.rocm_root_of(box.repo / "Temp" / "build" / PRESET, "") == str(box.rocm)
      and mod.rocm_root_of(Box.base / "nobuild", "") == os.environ.get("ROCM_PATH", ""))


# ---- B: the status ----------------------------------------------------------------------------------------------------------------------------------------

def layer_b(mod, rec):
    c = rec.check
    box = Box("b")
    code, out = run_main(mod, box.argv("--status-only"))
    c("--status-only on a free card says FREE, names the ROCm index and the card, and exits 0", code == 0 and "STATUS: FREE" in out and "ROCR index 1" in out and "gfx1201" in out, f"{code} {out}")
    c("--status-only never starts the test binary", not box.ran())

    box = Box("b_foreign")
    box.holder(4242, "python3", vram_mib=1900)
    code, out = run_main(mod, box.argv("--status-only"))
    c("--status-only with another process on the card says NOT FREE, names it, and exits 3", code == 3 and "NOT FREE" in out and "4242 python3" in out, f"{code} {out}")
    code, out = run_main(mod, box.argv("--status-only", "--allow-proc", "python3"))
    c("--status-only allows a program by name", code == 0 and "STATUS: FREE" in out, f"{code} {out}")
    code, out = run_main(mod, box.argv("--status-only", "--allow-pid", "4242"))
    c("--status-only allows a process by pid", code == 0 and "STATUS: FREE" in out, f"{code} {out}")

    box = Box("b_other_card")
    box.holder(4243, "python3", vram_mib=1900, pdev=OTHER_CARD)
    box.bystander(4244)
    code, out = run_main(mod, box.argv("--status-only"))
    c("a process on the other GPU is no reason, and a process with no DRM file is not a holder", code == 0 and "STATUS: FREE" in out, f"{code} {out}")

    box = Box("b_no_token", token=None)
    with mock.patch.object(mod, "read_card", side_effect=AssertionError("the card was read without a release")), \
            mock.patch.object(mod, "holders_of", side_effect=AssertionError("the processes were scanned without a release")):
        result, exc = attempt(run_main, mod, box.argv("--status-only"))
    c("without the release token nothing reads the card or the processes, and --status-only exits 2 saying so",
      exc is None and result[0] == 2 and "no release" in result[1], f"{result} {exc}")
    box = Box("b_bad_token", token="wait for it")
    with mock.patch.object(mod, "read_card", side_effect=AssertionError("the card was read without a release")):
        result, exc = attempt(run_main, mod, box.argv("--status-only"))
    c("a token that is not the owner's words is no release", exc is None and result[0] == 2, f"{result} {exc}")

    box = Box("b_unknown")
    code, out = run_main(mod, box.argv("--status-only") + ["--pdev", NO_SUCH])
    c("a PCI address that is not a device is a setup problem (2), not a free card", code == 2 and "no PCI device" in out, f"{code} {out}")

    box = Box("b_unreadable")
    box.bystander(5001)
    locked = box.proc / "5001" / "fd"
    locked.chmod(0)
    try:
        code_lenient, out_lenient = run_main(mod, box.argv("--status-only"))
        code_strict, out_strict = run_main(mod, box.argv("--status-only", "--strict-unreadable"))
    finally:
        locked.chmod(0o755)
    if os.geteuid() != 0:
        c("a process that cannot be read is counted and no reason; under --strict-unreadable it is", code_lenient == 0 and "1 unreadable" in out_lenient
          and code_strict == 3 and "could not be read" in out_strict, f"{code_lenient} {out_lenient} / {code_strict} {out_strict}")

    box = Box("b_wedged")
    (box.proc / "7001").mkdir()
    (box.proc / "7001" / "status").write_text("Name:\tfake_gpu_test\nState:\tD (disk sleep)\n")
    (box.repo / "Temp").mkdir(parents=True, exist_ok=True)
    (box.repo / "Temp" / "gpu_amd.wedged").write_text(json.dumps({"pid": 7001, "test": "hip_gpu_test", "since": "now"}))
    code, out = run_main(mod, box.argv("--status-only"))
    c("--status-only with a wedge marker whose process is still there says NOT FREE and names it", code == 3 and "7001" in out and "may be wedged" in out, f"{code} {out}")
    (box.proc / "7001" / "status").write_text("Name:\tfake_gpu_test\nState:\tZ (zombie)\n")
    code, out = run_main(mod, box.argv("--status-only"))
    c("--status-only once that process is gone says FREE again (the marker is not deleted, it is read)", code == 0 and (box.repo / "Temp" / "gpu_amd.wedged").exists(), f"{code} {out}")

    box = Box("b_low", used_mib=14000)
    box.holder(4245, "x", vram_mib=14000)
    code, out = run_main(mod, box.argv("--status-only", "--allow-proc", "x"))
    c("--status-only on a card with too little VRAM says NOT FREE with the figures", code == 3 and "2304 MiB of VRAM free" in out, f"{code} {out}")


# ---- C: the dry run ---------------------------------------------------------------------------------------------------------------------------------------

def dry_argv(box, *more, test="fake_gpu_test"):
    """A dry run on a machine whose card is not read: the real /sys (for which the PCI address does not exist) and a fake empty /proc, so that even a
    runner that wrongly reads the card finds nothing and touches nothing."""
    return ["--repo", str(box.repo), "--proc-root", str(box.proc), "--pdev", NO_SUCH, "--sample-ms", "20", "--timeout-min", "0.5", "--dry-run-with", test, "--no-memory-cap", *more]


def layer_c(mod, rec):
    c = rec.check
    box = Box("c", token=None)
    hostile = {"ZETHUS_GPU_LEASE_HELD": "1", "HSA_OVERRIDE_GFX_VERSION": "11.0.0", "ZETHUS_BACKEND_DLL_DIRS": "/nowhere", "ZETHUS_BACKEND_NO_CONVENTIONAL_DIRS": "1",
               "PROBE_MARK": str(box.mark), "CUDA_VISIBLE_DEVICES": "0", "HIP_VISIBLE_DEVICES": "0", "ROCR_VISIBLE_DEVICES": "0"}
    code, out = run_main(mod, dry_argv(box), hostile)
    seen = env_lines(box)
    receipt = receipt_of(box, "dryrun-pass")
    c("a dry run of a passing host-only binary exits 0 with the verdict DRYRUN-PASS and counts from the binary's summary line",
      code == 0 and receipt is not None and receipt["verdict"] == "DRYRUN-PASS" and receipt["what_ran"]["tests_run"] == 3 and receipt["what_ran"]["skipped"] == 1, f"{code} {out}")
    c("a dry run needs no release and takes no lease: the child does not see ZETHUS_GPU_LEASE_HELD even when the caller has it set",
      "ZETHUS_GPU_LEASE_HELD" not in seen and receipt is not None and receipt["release"] is None, str(seen))
    c("a dry run takes no lane lock", not (box.repo / "Temp" / "gpu_amd.lock").exists())
    c("a dry run hides every GPU from the child: ROCR and HIP -1, CUDA empty (whatever the caller had set)",
      seen.get("ROCR_VISIBLE_DEVICES") == "-1" and seen.get("HIP_VISIBLE_DEVICES") == "-1" and seen.get("CUDA_VISIBLE_DEVICES") == "", str(seen))
    c("the child does not inherit a plugin search override or a gfx override: they are removed, and the receipt says that they were set",
      not any(name in seen for name in ("HSA_OVERRIDE_GFX_VERSION", "ZETHUS_BACKEND_DLL_DIRS", "ZETHUS_BACKEND_NO_CONVENTIONAL_DIRS"))
      and receipt is not None and set(receipt["preconditions"]["removed_from_the_childs_environment"]) == {"HSA_OVERRIDE_GFX_VERSION", "ZETHUS_BACKEND_DLL_DIRS", "ZETHUS_BACKEND_NO_CONVENTIONAL_DIRS"}, str(seen))
    c("the child is pointed at the SDK the build was configured with, through ROCM_PATH and HIP_PATH",
      seen.get("ROCM_PATH") == str(box.rocm) and seen.get("HIP_PATH") == str(box.rocm), str(seen))
    c("a dry run reads no card: the receipt has no device and no board figures", receipt is not None and receipt["device"] is None and receipt["memory"]["board_samples_during_run"] == 0
      and receipt["memory"]["board_vram_baseline_mib"] is None, str(receipt and receipt["memory"]))
    c("the receipt names the code, the binary's hash and the ROCm version, and says the child's figures are not judged",
      receipt is not None and len(receipt["code"]["test_binary_sha256"] or "") == 64 and receipt["toolchain"]["rocm_version"] == "7.2.4-fake"
      and receipt["memory"]["child_figures_judged"] is False and receipt["code"]["commit"], str(receipt and receipt["code"]))
    c("the receipt of a dry run is written beside the run, never under outputs/receipts", box.receipts() == [], str(box.receipts()))

    cases = (("a failing binary", {"PROBE_SUMMARY": "3 tests run, 1 failed, 0 skipped", "PROBE_EXIT": "1"}, 1, "dryrun-fail"),
             ("a binary that skipped everything", {"PROBE_SUMMARY": "2 tests run, 0 failed, 2 skipped", "PROBE_EXIT": "77"}, 77, "dryrun-skipped"),
             ("a binary that exits 0 and prints no summary", {"PROBE_SUMMARY": "all fine, trust me", "PROBE_EXIT": "0"}, 1, "dryrun-fail"),
             ("a binary that exits 0 with a failure counted", {"PROBE_SUMMARY": "3 tests run, 1 failed, 0 skipped", "PROBE_EXIT": "0"}, 1, "dryrun-fail"))
    for number, (name, env, want_code, suffix) in enumerate(cases):
        box = Box(f"c_case{number}", token=None)
        code, out = run_main(mod, dry_argv(box), {"PROBE_MARK": str(box.mark), **env})
        c(f"{name} is verdict {suffix.upper()} and exit {want_code}", code == want_code and receipt_of(box, suffix) is not None, f"{code} {out}")

    box = Box("c_missing", token=None)
    code, out = run_main(mod, dry_argv(box, test="not_built"))
    c("a test binary that was not built is a setup problem (2) that says how to build it", code == 2 and "cmake --build" in out, f"{code} {out}")

    # the real /sys is the default for a dry run, and a card under a fake tree is read when one is given (the board figures are then in the receipt)
    box = Box("c_fake_card", token=None)
    code, out = run_main(mod, ["--repo", str(box.repo), "--sysfs-root", str(box.sys), "--proc-root", str(box.proc), "--pdev", CARD, "--sample-ms", "20",
                               "--timeout-min", "0.5", "--dry-run-with", "fake_gpu_test", "--no-memory-cap"], box.env())
    receipt = receipt_of(box, "dryrun-pass")
    seen = env_lines(box)
    c("a dry run given a fake card reads it (the board is sampled) and still hides every GPU from the child",
      code == 0 and receipt is not None and receipt["memory"]["board_samples_during_run"] > 0 and seen.get("ROCR_VISIBLE_DEVICES") == "-1" and seen.get("HIP_VISIBLE_DEVICES") == "-1",
      f"{code} {out} {seen}")


# ---- D: the real run --------------------------------------------------------------------------------------------------------------------------------------

def layer_d(mod, rec):
    c = rec.check
    box = Box("d")
    hostile = {"HSA_OVERRIDE_GFX_VERSION": "11.0.0", "ZETHUS_BACKEND_NO_CONVENTIONAL_DIRS": "1", "ZETHUS_BACKEND_DLL_DIRS": "/nowhere", "HIP_VISIBLE_DEVICES": "3"}
    code, out = run_main(mod, box.argv(), box.env(**hostile))
    seen = env_lines(box)
    receipt = receipt_of(box, "pass")
    c("a real run on a free card passes: exit 0, verdict PASS, the receipt under outputs/receipts, no lease marker for a dry run", code == 0 and receipt is not None
      and receipt["verdict"] == "PASS" and receipt["dry_run"] is False and len(box.receipts()) == 1, f"{code} {out}")
    c("the child holds the lease: ZETHUS_GPU_LEASE_HELD=1 only as the runner's child", seen.get("ZETHUS_GPU_LEASE_HELD") == "1" and "ZETHUS_GPU_LEASE_HELD" not in os.environ, str(seen))
    c("the lane lock is held for as long as the child runs (the child cannot take it)", seen.get("LOCK_STATE") == "held", str(seen))
    c("the child sees the card by its ROCm index (1) with HIP over it at 0, and NVIDIA hidden (empty)",
      seen.get("ROCR_VISIBLE_DEVICES") == "1" and seen.get("HIP_VISIBLE_DEVICES") == "0" and seen.get("CUDA_VISIBLE_DEVICES") == "", str(seen))
    c("the child gets the SDK the build used and none of the overrides the caller had", seen.get("ROCM_PATH") == str(box.rocm)
      and not any(name in seen for name in ("HSA_OVERRIDE_GFX_VERSION", "ZETHUS_BACKEND_DLL_DIRS", "ZETHUS_BACKEND_NO_CONVENTIONAL_DIRS")), str(seen))
    c("the receipt carries the owner's release line as it was copied", receipt is not None and receipt["release"] == TOKEN, str(receipt and receipt["release"]))
    dev = receipt["device"] if receipt else {}
    c("the receipt names the device: PCI address, ids, gfx, ROCm index, unique id, VRAM, link, runtime pm",
      dev.get("pdev") == CARD and dev.get("gfx") == "gfx1201" and dev.get("rocr_index") == 1 and dev.get("vram_total_mib") == 16304 and dev.get("unique_id") == "14736381847266009811"
      and dev.get("link") == "16.0 GT/s PCIe x16" and dev.get("runtime_pm_before") == "active" and dev.get("device") == "0x7550", str(dev))
    mem = receipt["memory"] if receipt else {}
    c("the board's baseline is what the card held before the child (300 MiB) and its peak what the child made it (9000), found by the sampler during the run",
      mem.get("board_vram_baseline_mib") == 300 and mem.get("board_vram_peak_mib") == 9000 and mem.get("board_peak_over_baseline_mib") == 8700 and mem.get("board_samples_during_run", 0) >= 2, str(mem))
    c("the child's own figures come from its fdinfo: 512 MiB VRAM, 64 MiB GTT, evicted 0 (a figure, not an absent line), none of them judged",
      mem.get("child_vram_peak_mib") == 512.0 and mem.get("child_gtt_peak_mib") == 64.0 and mem.get("child_evicted_vram_peak_mib") == 0.0 and mem.get("child_figures_judged") is False
      and mem.get("child_samples", 0) >= 2, str(mem))
    c("the board's VRAM after the run is the card's again (the child gave it back) and nobody is listed on it afterwards",
      mem.get("board_vram_used_after_mib") == 300 and mem.get("holders_after") == [], str(mem))
    c("the receipt scans the plugin sources for host-memory allocations and lists what it found", bool(mem.get("host_paged_allocation_scan", {}).get("found")), str(mem.get("host_paged_allocation_scan")))
    pre = receipt["preconditions"] if receipt else {}
    c("the receipt records what was true before: VRAM free and used, holders, the allowance, the cap, the visibility",
      pre.get("vram_free_mib_before") == 16004 and pre.get("vram_used_mib_before") == 300 and pre.get("holders_before") == [] and pre.get("min_free_mib") == 4096
      and pre.get("visible", {}).get("ROCR_VISIBLE_DEVICES") == "1" and pre.get("unattributed_vram_mib_before") == 300.0, str(pre))
    lock = box.repo / "Temp" / "gpu_amd.lock"
    with lock.open("a+") as handle:
        free, _ = attempt(fcntl.flock, handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        c("the lane lock exists, recorded who held it, and is free again when the run ends", free is None and "Agent-Amd-TP1" in lock.read_text(), lock.read_text())

    box = Box("d_locked")
    lock = box.repo / "Temp" / "gpu_amd.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a+") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        held.write(json.dumps({"agent": "someone-else", "task": "their-test"}))
        held.flush()
        code, out = run_main(mod, box.argv(), box.env())
    c("with the lane lock held the run is refused (3), says whose it is, runs nothing and writes no receipt",
      code == 3 and "lane lock" in out and "someone-else" in out and not box.ran() and box.receipts() == [], f"{code} {out}")

    box = Box("d_foreign")
    box.holder(4242, "python3", vram_mib=1900)
    code, out = run_main(mod, box.argv(), box.env())
    c("with another process on the card the run is refused (3), runs nothing, writes no receipt, and the lock is not left taken",
      code == 3 and "REFUSED" in out and not box.ran() and box.receipts() == [] and not (box.repo / "Temp" / "gpu_amd.lock").exists(), f"{code} {out}")
    code, out = run_main(mod, box.argv("--allow-proc", "python3"), box.env())
    c("the same card with that process allowed by name runs (the holder is in the receipt)", code == 0 and box.ran()
      and [h["name"] for h in (receipt_of(box, "pass") or {"preconditions": {"holders_before": []}})["preconditions"]["holders_before"]] == ["python3"], f"{code} {out}")

    box = Box("d_no_token", token=None)
    with mock.patch.object(mod, "read_card", side_effect=AssertionError("the card was read without a release")):
        result, exc = attempt(run_main, mod, box.argv(), box.env())
    c("with no release token a real run exits 2 before it reads the card, takes a lock or starts the binary", exc is None and result[0] == 2 and "no release" in result[1]
      and not box.ran() and not (box.repo / "Temp" / "gpu_amd.lock").exists() and box.receipts() == [], f"{result} {exc}")

    box = Box("d_low", used_mib=14000)
    box.holder(4246, "x", vram_mib=14000)
    code, out = run_main(mod, box.argv("--allow-proc", "x"), box.env())
    c("with too little VRAM free the run is refused (3) and runs nothing", code == 3 and "below the 4096" in out and not box.ran(), f"{code} {out}")

    box = Box("d_hidden", used_mib=6000)
    code, out = run_main(mod, box.argv(), box.env())
    c("with VRAM in use that no readable process holds the run is refused (3) and runs nothing", code == 3 and "no process this user can read" in out and not box.ran(), f"{code} {out}")
    code, out = run_main(mod, box.argv("--max-unattributed-mib", "8000"), box.env())
    c("--max-unattributed-mib raises that allowance and the run goes ahead", code == 0 and box.ran(), f"{code} {out}")

    box = Box("d_fail")
    code, out = run_main(mod, box.argv(), box.env(PROBE_SUMMARY="3 tests run, 2 failed, 0 skipped", PROBE_EXIT="1"))
    c("a failing real run is exit 1 with a FAIL receipt under outputs/receipts", code == 1 and receipt_of(box, "fail") is not None, f"{code} {out}")
    box = Box("d_skip")
    code, out = run_main(mod, box.argv(), box.env(PROBE_SUMMARY="4 tests run, 0 failed, 4 skipped", PROBE_EXIT="77"))
    c("a real run that skipped everything is exit 77, not a pass", code == 77 and receipt_of(box, "skipped") is not None and receipt_of(box, "pass") is None, f"{code} {out}")
    box = Box("d_silent")
    code, out = run_main(mod, box.argv(), box.env(PROBE_SUMMARY="all fine", PROBE_EXIT="0"))
    c("a real run that exits 0 and counts no test is a FAIL, not a pass", code == 1 and receipt_of(box, "fail") is not None, f"{code} {out}")

    box = Box("d_wedged")
    (box.proc / "7002").mkdir()
    (box.proc / "7002" / "status").write_text("Name:\tfake_gpu_test\nState:\tD (disk sleep)\n")
    (box.repo / "Temp").mkdir(parents=True, exist_ok=True)
    (box.repo / "Temp" / "gpu_amd.wedged").write_text(json.dumps({"pid": 7002, "test": "hip_gpu_test", "since": "now"}))
    code, out = run_main(mod, box.argv(), box.env())
    c("with the card wedged by an earlier child the run is refused (3) and runs nothing", code == 3 and "may be wedged" in out and not box.ran() and box.receipts() == [], f"{code} {out}")

    box = Box("d_hung")
    with mock.patch.object(mod, "finish", return_value=(None, True, True)):
        code, out = run_main(mod, box.argv(), box.env())
    note = json.loads((box.repo / "Temp" / "gpu_amd.wedged").read_text()) if (box.repo / "Temp" / "gpu_amd.wedged").exists() else {}
    hung = receipt_of(box, "hung")
    c("a child that outlives its kill is the verdict HUNG (exit 1), the receipt says so with no exit code, and a wedge marker names its pid",
      code == 1 and hung is not None and hung["what_ran"]["hung"] is True and hung["what_ran"]["exit_code"] is None and isinstance(note.get("pid"), int)
      and note.get("test") == "fake_gpu_test", f"{code} {out} {note}")
    time.sleep(0.4)                         # the fake child ends on its own: the marker is for a process that is not there now
    code, out = run_main(mod, box.argv("--status-only"))
    c("the marker of a process that has since gone does not hold the card", code == 0, f"{code} {out}")

    box = Box("d_timeout")
    code, out = run_main(mod, box.argv("--timeout-min", "0.01"), box.env(PROBE_SLEEP="30", PROBE_BG="1"))
    bg = int((box.mark / "bg.pid").read_text()) if (box.mark / "bg.pid").exists() else None
    time.sleep(0.2)
    alive = bg is not None and os.path.exists(f"/proc/{bg}") and "29.77" in Path(f"/proc/{bg}/cmdline").read_text().replace("\0", " ")
    if alive:
        os.kill(bg, signal.SIGKILL)         # the probe's own sleeper, found by its pid file and its unique argument
    c("a run that exceeds its time is TIMEOUT (exit 1) and its whole process group is killed, so nothing the child started outlives it",
      code == 1 and receipt_of(box, "timeout") is not None and bg is not None and not alive, f"{code} {out} bg={bg} alive={alive}")
    c("a child that dies of the kill leaves no wedge marker", not (box.repo / "Temp" / "gpu_amd.wedged").exists())


# ---- E: the source ----------------------------------------------------------------------------------------------------------------------------------------

def layer_e(mod, rec):
    c = rec.check
    tree = ast.parse(RUNNER.read_text(encoding="utf-8"))
    docstrings = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef)) and node.body and isinstance(node.body[0], ast.Expr) \
                and isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str):
            docstrings.add(id(node.body[0].value))
    strings = [node.value for node in ast.walk(tree) if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings]
    bad = sorted({word for word in ("rocminfo", "rocm-smi", "amd-smi", "clinfo", "nvidia-smi", "/dev/kfd", "/dev/dri", "hipGetDeviceCount") for text in strings if word in text})
    c("the runner's code (not its docstrings or comments) names no tool that opens the card and no device node", not bad, str(bad))
    imported = {alias.name.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    imported |= {(node.module or "").split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    c("the runner links no GPU runtime and no torch: it is the standard library and amd_fdinfo", not imported & {"ctypes", "torch", "cffi"}, str(sorted(imported)))


# ---- F: the arguments -------------------------------------------------------------------------------------------------------------------------------------

def register(box, *lines):
    """The build tree's CTest file, as `cmake` writes it: one add_test line per test (the command in quotes, then the ARGS), and a properties line after it."""
    tests = box.repo / "Temp" / "build" / PRESET / "native" / "tests"
    tests.mkdir(parents=True, exist_ok=True)
    (tests / "CTestTestfile.cmake").write_text("# fake\n" + "\n".join(lines) + "\n")


def add_test(box, name, *words, command=None):
    command = command or f"{box.repo}/Temp/build/{PRESET}/bin/{name}"
    quoted = " ".join('"' + word.replace("\\", "\\\\").replace('"', '\\"') + '"' for word in (command, *words))
    return f"add_test([=[{name}]=] {quoted})"


def argument_lines(box):
    """The arguments the fake binary was started with (one per line), or None if it never ran."""
    path = box.mark / "args"
    return path.read_text().splitlines() if path.exists() else None


def layer_f(mod, rec):
    c = rec.check

    box = Box("f_none")
    code, out = run_main(mod, box.argv(), box.env())
    receipt = receipt_of(box, "pass")
    ran = receipt["what_ran"] if receipt else {}
    c("a test CTest registers nothing for (no CTest file in the build tree) is started with no arguments, and the receipt says none were chosen",
      code == 0 and argument_lines(box) == [] and ran.get("arguments") == [] and ran.get("arguments_from") is None and ran.get("filter") is None, f"{code} {ran}")

    box = Box("f_ctest")
    register(box, add_test(box, "fake_gpu_test", "adapters"), 'set_tests_properties([=[fake_gpu_test]=] PROPERTIES  LABELS "gpu" TIMEOUT "900")')
    code, out = run_main(mod, box.argv(), box.env())
    receipt = receipt_of(box, "pass")
    ran = receipt["what_ran"] if receipt else {}
    c("a test registered with ARGS adapters is started with adapters and nothing else (not its own path), and says so on the console",
      code == 0 and argument_lines(box) == ["adapters"] and "CTest registers" in out and "adapters" in out, f"{code} {argument_lines(box)} {out[-300:]}")
    c("the receipt records the arguments, that they came from CTest, and no operator filter",
      ran.get("arguments") == ["adapters"] and ran.get("arguments_from") == "ctest" and ran.get("filter") is None
      and ran.get("command", [])[-1:] == ["adapters"], str(ran))

    box = Box("f_filter")
    register(box, add_test(box, "fake_gpu_test", "adapters"))
    code, out = run_main(mod, box.argv("--filter", "w8a8"), box.env())
    receipt = receipt_of(box, "pass")
    ran = receipt["what_ran"] if receipt else {}
    c("the operator's --filter replaces what CTest registers (only the operator's word is passed) and the receipt says it was the operator's",
      code == 0 and argument_lines(box) == ["w8a8"] and ran.get("arguments") == ["w8a8"] and ran.get("arguments_from") == "operator" and ran.get("filter") == "w8a8",
      f"{code} {argument_lines(box)} {ran}")

    box = Box("f_nothing")
    register(box, add_test(box, "fake_gpu_test", "adapters"))
    code, out = run_main(mod, box.argv("--no-ctest-args"), box.env())
    receipt = receipt_of(box, "pass")
    ran = receipt["what_ran"] if receipt else {}
    c("--no-ctest-args runs the whole binary: no arguments, and the receipt records none chosen",
      code == 0 and argument_lines(box) == [] and ran.get("arguments") == [] and ran.get("arguments_from") is None, f"{code} {argument_lines(box)} {ran}")

    box = Box("f_names")
    register(box, add_test(box, "fake_gpu_test_long", "long"), add_test(box, "fake_gpu", "short"), add_test(box, "other_fake_gpu_test", "other"))
    code, out = run_main(mod, box.argv(), box.env())
    c("the name must match exactly: tests registered under a longer name, a shorter one or one that ends the same do not lend their arguments (none are passed)",
      code == 0 and argument_lines(box) == [], f"{code} {argument_lines(box)}")
    box = Box("f_names2")
    register(box, add_test(box, "fake_gpu_test_long", "long"), add_test(box, "fake_gpu", "short"), add_test(box, "fake_gpu_test", "adapters"), add_test(box, "fake_gpu_test2", "two"))
    code, out = run_main(mod, box.argv(), box.env())
    c("registered among neighbours with prefixes of its name, the test gets its own arguments", code == 0 and argument_lines(box) == ["adapters"], f"{code} {argument_lines(box)}")

    box = Box("f_words")
    register(box, add_test(box, "fake_gpu_test", "two words", 'a "quoted" one', "back\\slash", "last"))
    code, out = run_main(mod, box.argv(), box.env())
    c("several arguments are passed as several, in order, a quoted one with spaces, quotes and a backslash whole",
      code == 0 and argument_lines(box) == ["two words", 'a "quoted" one', "back\\slash", "last"], f"{code} {argument_lines(box)}")

    box = Box("f_garbage")
    tests = box.repo / "Temp" / "build" / PRESET / "native" / "tests"
    tests.mkdir(parents=True)
    (tests / "CTestTestfile.cmake").write_bytes(b"\xff\xfe add_test([=[fake_gpu_test]=\n add_test(\n\x00\x00 )]=] ((( \n")
    code, out = run_main(mod, box.argv(), box.env())
    c("a CTest file that is not what cmake writes means no arguments, not a crash and not a refusal to run", code == 0 and argument_lines(box) == [], f"{code} {argument_lines(box)} {out[-200:]}")

    box = Box("f_unreadable")
    build = box.repo / "Temp" / "build" / PRESET
    (build / "native" / "aaa" / "CTestTestfile.cmake").mkdir(parents=True)        # sorts first and cannot be read as a file
    (build / "native" / "zzz").mkdir(parents=True)
    (build / "native" / "zzz" / "CTestTestfile.cmake").write_text(add_test(box, "fake_gpu_test", "adapters") + "\n")
    code, out = run_main(mod, box.argv(), box.env())
    c("a CTest file that cannot be read is skipped, and does not hide the registration in the next one", code == 0 and argument_lines(box) == ["adapters"], f"{code} {argument_lines(box)} {out[-200:]}")

    box = Box("f_dry", token=None)
    register(box, add_test(box, "fake_gpu_test", "adapters"))
    code, out = run_main(mod, dry_argv(box), {"PROBE_MARK": str(box.mark)})
    receipt = receipt_of(box, "dryrun-pass")
    ran = receipt["what_ran"] if receipt else {}
    c("the dry run starts the binary the same way (CTest's arguments), so a probe of the script sees what a real run would", code == 0 and argument_lines(box) == ["adapters"]
      and ran.get("arguments_from") == "ctest", f"{code} {argument_lines(box)} {ran}")


# ---- the run ----------------------------------------------------------------------------------------------------------------------------------------------

LAYERS = {"A": layer_a, "B": layer_b, "C": layer_c, "D": layer_d, "E": layer_e, "F": layer_f}


RUNS = [0]


def run_layers(mod, quiet, layers="ABCDEF"):
    rec = Recorder(quiet)
    RUNS[0] += 1
    Box.base = SCRATCH / f"run{RUNS[0]}"
    Box.base.mkdir()
    for name in layers:
        _, exc = attempt(LAYERS[name], mod, rec)
        if exc is not None:
            rec.check(f"layer {name} ran to its end", False, f"{type(exc).__name__}: {exc}")
    return rec


# (what the mutant breaks, the exact text it replaces, the text it puts there, the layers that must catch it)
MUTANTS = (
    ("a release is not required", "        if go is None:\n", "        if False:\n", "BD"),
    ("any text is a release", 'return first if first.lower().startswith("go 9070") else None', "return first", "ABD"),
    ("foreign holders are ignored", "    if foreign:\n", "    if False:\n", "ABD"),
    ("holders allowed by pid are not honoured", "and h.pid not in set(allow_pid)]", "and True]", "AB"),
    ("too little free VRAM is ignored", "    elif free < min_free_mib:\n", "    elif False:\n", "ABD"),
    ("VRAM nobody accounts for is ignored", "    if hidden is not None and hidden > max_unattributed_mib:\n", "    if False:\n", "AD"),
    ("unreadable processes always refuse", "    if scan.unreadable and strict_unreadable:\n", "    if scan.unreadable:\n", "AB"),
    ("the dry run holds the lease", '    if dry:\n        env.pop("ZETHUS_GPU_LEASE_HELD", None)\n    else:\n', "    if False:\n        pass\n    else:\n", "C"),
    ("the real run never holds the lease", 'env["ZETHUS_GPU_LEASE_HELD"] = "1"', 'env["ZETHUS_GPU_LEASE_HELD"] = "0"', "D"),
    ("the dry run reads the real card", 'reads_card = not dry or args.sysfs_root != "/sys"', "reads_card = True", "C"),
    ("the dry run takes the lock", "    lock = None\n    if not dry:\n", "    lock = None\n    if True:\n", "C"),
    ("the lock is a file of its own", 'lock_path = repo / "Temp" / "gpu_amd.lock"', 'lock_path = repo / "Temp" / "gpu_amd.private.lock"', "D"),
    ("the card is chosen by index 0", '"ROCR_VISIBLE_DEVICES": "-1" if dry or card is None else str(card.hip_index)', '"ROCR_VISIBLE_DEVICES": "-1" if dry or card is None else "0"', "D"),
    ("HIP is not pinned over ROCR", '"HIP_VISIBLE_DEVICES": "-1" if dry or card is None else "0"', '"HIP_VISIBLE_DEVICES": "-1"', "D"),
    ("NVIDIA stays visible", 'visible = {"CUDA_VISIBLE_DEVICES": "",', 'visible = {', "CD"),
    ("the gfx override is inherited", '"ZETHUS_BACKEND_NO_CONVENTIONAL_DIRS", "HSA_OVERRIDE_GFX_VERSION")', '"ZETHUS_BACKEND_NO_CONVENTIONAL_DIRS")', "CD"),
    ("the plugin search override is inherited", '("ZETHUS_BACKEND_DLL_DIRS", "ZETHUS_BACKEND_NO_CONVENTIONAL_DIRS", "HSA_OVERRIDE_GFX_VERSION")', '("HSA_OVERRIDE_GFX_VERSION",)', "CD"),
    ("the SDK of the build is not passed on", 'env["ROCM_PATH"] = env["HIP_PATH"] = rocm', "pass", "CD"),
    ("a run with no counted tests passes", "elif exit_code == 0 and failed_n == 0 and run_n > 0:", "elif exit_code == 0 and failed_n == 0:", "CD"),
    ("all-skipped is not told from a pass", "elif exit_code == 77 or (run_n and skipped_n == run_n):", "elif False:", "CD"),
    ("a timeout kills only the child", "os.killpg(pid, signal.SIGKILL)", "os.kill(pid, signal.SIGKILL)", "D"),
    ("a child that outlives its kill is called finished", "        return None, True, True\n", "        return None, True, False\n", "A"),
    ("a live wedge marker is ignored", "    if not pid_alive(pid, proc_root):\n        return None\n", "    if True:\n        return None\n", "ABD"),
    ("a zombie counts as alive", 'return not state.startswith(("Z", "X"))', "return True", "AB"),
    ("a hung child gets no HUNG verdict", '    if hung:\n        verdict = "HUNG"\n', '    if False:\n        verdict = "HUNG"\n', "D"),
    ("a hung child leaves no wedge marker", "    if hung:\n        wedge_marker.parent.mkdir", "    if False:\n        wedge_marker.parent.mkdir", "D"),
    ("the host-memory scan finds nothing", 'hits.append(f"{path.relative_to(REPO).as_posix()}: {call}")', "pass", "AD"),
    ("the ROCm index is 0", 'index = next((i for i, node in enumerate(nodes) if node["pdev"] == pdev), None)', "index = 0", "AD"),
    ("the KFD node number is the ROCm index", "hip_index=index,", 'hip_index=node.get("node"),', "AD"),
    ("a CPU node counts as a GPU", 'if int(props.get("simd_count", "0")) <= 0:', "if False:", "AD"),
    ("the bus is decoded one bit off", "(location >> 8) & 0xFF", "(location >> 9) & 0xFF", "A"),
    ("the child's evicted figure is lost", "evicted = memory.evicted_vram_mb\n", "evicted = None\n", "D"),
    ("the board baseline is taken after the child", "baseline = sampler.board[-1][1] if sampler.board else None\n", "baseline = None\n", "D"),
    ("CTest's arguments are never read", "registered = [] if args.no_ctest_args else ctest_arguments(build_dir, test_name)", "registered = []", "F"),
    ("--no-ctest-args is ignored", "registered = [] if args.no_ctest_args else ctest_arguments(build_dir, test_name)", "registered = ctest_arguments(build_dir, test_name)", "F"),
    ("the operator's filter and CTest's arguments are both passed", 'test_args, arguments_from = [args.filter], "operator"', 'test_args, arguments_from = [args.filter] + registered, "operator"', "F"),
    ("the operator's filter is dropped when CTest has arguments", "    if args.filter:\n        test_args, arguments_from = [args.filter], \"operator\"\n    elif registered:",
     "    if registered:\n        test_args, arguments_from = registered, \"ctest\"\n    elif args.filter:", "F"),
    ("a test takes the arguments of a longer name", 'if found and found.group("name") == test_name:', 'if found and found.group("name").startswith(test_name):', "F"),
    ("a test takes the arguments of a shorter name", 'if found and found.group("name") == test_name:', 'if found and test_name.startswith(found.group("name")):', "F"),
    ("a test takes the arguments of a name that ends the same", 'if found and found.group("name") == test_name:', 'if found and found.group("name").endswith(test_name[-8:]):', "F"),
    ("the command is passed as the first argument", 'return cmake_words(found.group("rest"))[1:]', 'return cmake_words(found.group("rest"))', "F"),
    ("the words are split at every space", r'''_CMAKE_WORD = re.compile(r'"((?:[^"\\]|\\.)*)"|(\S+)')''', r'''_CMAKE_WORD = re.compile(r'()(\S+)')''', "F"),
    ("the backslash escapes are kept", r'''words.append(re.sub(r"\\(.)", r"\1", quoted) if quoted or not bare else bare)''', "words.append(quoted if quoted or not bare else bare)", "F"),
    ("the receipt does not say where the arguments came from", '"arguments_from": arguments_from,', '"arguments_from": None,', "F"),
    ("the dry run starts the binary without them", "    registered = [] if args.no_ctest_args else ctest_arguments(build_dir, test_name)\n",
     "    registered = [] if (args.no_ctest_args or dry) else ctest_arguments(build_dir, test_name)\n", "F"),
    ("an unreadable CTest file stops the run", "        text = read_file(file)\n        for line in (text or \"\").splitlines():",
     "        text = read_file(file)\n        assert text is not None\n        for line in (text or \"\").splitlines():", "F"),
    ("the lock is let go before the child starts", "lock, holder = take_lock(lock_path, args.agent, args.task)\n", "lock, holder = take_lock(lock_path, args.agent, args.task); lock and fcntl.flock(lock, fcntl.LOCK_UN)\n", "D"),
)


def mutated(old, new):
    text = RUNNER.read_text(encoding="utf-8")
    assert text.count(old) == 1, f"the mutant's text is not in the runner exactly once: {old!r} x{text.count(old)}"
    return load(text.replace(old, new), tag="run_gpu_check_amd_mutant")


def main(argv):
    self_test = "--self-test" in argv
    mod = load()
    rec = run_layers(mod, quiet=False)
    print(f"\n{rec.passes} passed, {len(rec.failed)} failed")
    if rec.failed:
        return 1
    if not self_test:
        print("(--self-test also runs the mutants. Nothing here has seen a real kernel's sysfs or a real card: the first run under the owner's release is that check.)")
        return 0
    survivors = []
    for name, old, new, layers in MUTANTS:
        mutant = mutated(old, new)
        result = run_layers(mutant, quiet=True, layers=layers)
        killed = bool(result.failed)
        by_checks = [label for label in result.failed if not (label.startswith("layer ") and label.endswith("ran to its end"))]
        how = (f"{len(by_checks)} checks red, first: {by_checks[0]}" if by_checks else f"ONLY CRASHES: {result.details[0][:160]}") if killed else ""
        print(f"[{'KILLED ' if killed else 'SURVIVED'}] mutant: {name}" + (f"  ({how})" if killed else ""))
        if not killed:
            survivors.append(name)
        sys.modules.pop("run_gpu_check_amd_mutant", None)
    print(f"\n{len(MUTANTS) - len(survivors)} of {len(MUTANTS)} mutants killed")
    return 1 if survivors else 0


if __name__ == "__main__":
    try:
        code = main(sys.argv[1:])
    finally:
        shutil.rmtree(SCRATCH, ignore_errors=True)
    sys.exit(code)

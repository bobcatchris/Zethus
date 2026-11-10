"""CPU probe (hygiene only, no GPU, no torch): a run is judged by the memory the card has FREE, not by an assumed cap (owner msg-55).

The engine used to take a clip when a memory estimate (the core's measured peaks plus a margin) stayed under a fixed cap, 13,458 MB on a
15.8 GB card, and the guard cancelled a job at the same line, whatever the desktop held. On a Linux host the engine now reads the card
(``engine/card_memory.py``), judges the estimate against what is free (``routing.card_cap_mb`` reads ``vram_budget_mb``), lets the entries'
token ceilings stand down for a family that carries a measured memory model, and lets the guard cancel only when the card is out of room
(``config.vram_guard_limit_mb``). Everything here is pure or runs against a fake driver tool and a fake proc and sysfs tree.

  A  the NVIDIA reader: nvidia-smi's rows are parsed (an unreadable row is skipped, an unreadable per-process figure is None and never 0.0), the
     card is found by name or is the only one, two cards of one name are not guessed at, the core's memory is the rows of ``zethus-core`` and
     the worker's the row of the pid it is given, and a core whose own figure cannot be read gives no reading at all
  B  the AMD reader: sysfs's counters of the card whose installed memory matches the worker's figure, the core found by its name on that card, the
     worker's resident VRAM by its pid; two matching cards, two cores and a core with no memory lines give no reading
  C  the arithmetic: free plus what the core holds plus what a recycled worker gives back (what it held less a fresh one's context, once it is over
     the recycle line), less the headroom, rounded down to the step,
     never below 0; a warm core's own weights are given back to the next run
  D  the door: a reading is cached for its time-to-live, ``fresh`` skips the cache, a failure is cached shorter, and a reading with an unknown core is none
  E  the policy: the guard's line is the card's capacity less the headroom on a Linux host and never below the rule's cap; a pinned cap, a Windows
     host and the switch all give the rule back; a card with no probe gives the cap
  F  the route: ``card_cap_mb`` prefers the reading and falls back to the rule; with a reading the H3 entries' ceilings stand down and the memory
     estimate decides (Eros reads 277 frames at the rule's cap, more at a larger budget, fewer at a smaller one); an entry with no memory model
     (the LTX entries, the Windows cell) keeps its ceilings under any reading; the sentence names the free memory and what the desktop holds; the
     tested range is carried beside the answer
  G  the bridge: ``with_live_card`` lays the reading on a COPY (never the worker's block), carries no stale reading on, is the block itself when the
     reading is off or none, and the gateway side stays torch-free
  H  the guard and the report: the worker judges the device-wide figure against ``config.vram_guard_limit_mb()``, reports it, and the health read
     names it beside the rule's cap

    python tools/ops/probe_live_budget.py
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
os.environ.pop("ZETHUS_FORCE_ROUTE", None)
os.environ.pop("ZETHUS_NATIVE_ROUTES", None)
os.environ.pop("ZETHUS_VRAM_CAP_MB", None)
os.environ.pop("ZETHUS_LIVE_VRAM", None)
os.environ.pop("ZETHUS_VRAM_HEADROOM_MB", None)

from app import config                                           # noqa: E402
from app.engine import card_memory as cm                          # noqa: E402
from app.engine import engine_bridge as eb                        # noqa: E402
from app.engine.ipc import routing                                # noqa: E402

TORCH_FREE_AT_IMPORT = "torch" not in sys.modules

SCRATCH = Path(tempfile.mkdtemp(prefix="probe_live_budget_", dir=os.environ.get("TMPDIR") or None))
failures = 0


def check(ok: bool, label: str, detail: str = "") -> None:
    global failures
    failures += 0 if ok else 1
    print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f"  -- {detail}" if detail and not ok else ""))


# ---- fixtures: what the driver tools print, and a fake /proc and sysfs ---------------------------------------------------------------------------------
GPU_UUID = "GPU-8f74b7ef-8b70-3881-1e98-4cef030be7ef"
OTHER_UUID = "GPU-11111111-2222-3333-4444-555555555555"
NV_NAME = "NVIDIA GeForce RTX 5070 Ti"
NV_HW = {"backend": "cuda", "gpu": NV_NAME, "device": NV_NAME, "total_vram_mb": 15833.4, "vram_cap_mb": 13458, "arch": "sm_120"}
CORE_PID, WORKER_PID, OTHER_PID = 4101, 4102, 4103


def smi_gpu(rows) -> str:
    return "\n".join(", ".join(str(cell) for cell in row) for row in rows) + "\n"


def smi_apps(rows) -> str:
    return "\n".join(", ".join(str(cell) for cell in row) for row in rows) + "\n"


class FakeProc:
    def __init__(self, root: Path):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)

    def process(self, pid: int, comm: str, fds=None, owner_uid=None):
        base = self.root / str(pid)
        (base / "fd").mkdir(parents=True, exist_ok=True)
        (base / "fdinfo").mkdir(parents=True, exist_ok=True)
        (base / "comm").write_text(comm[:15] + "\n")
        for number, (target, text) in (fds or {}).items():
            os.symlink(target, base / "fd" / str(number))
            if text is not None:
                (base / "fdinfo" / str(number)).write_text(text)
        return base


def fdinfo(pdev: str, client: int, vram_kib: int) -> str:
    lines = ["pos:\t0", "flags:\t02100002", "drm-driver:\tamdgpu", f"drm-pdev:\t{pdev}", f"drm-client-id:\t{client}", "drm-client-name:\tpython3"]
    for region, kib in (("cpu", 0), ("gtt", 0), ("vram", vram_kib)):
        lines += [f"drm-total-{region}:\t{kib} KiB", f"drm-shared-{region}:\t0 KiB", f"drm-resident-{region}:\t{kib} KiB"]
    lines += ["amd-evicted-vram:\t0 KiB"]
    return "\n".join(lines) + "\n"


def fake_sysfs(root: Path, cards) -> None:
    """cards: [(name, pdev, vendor, total_bytes, used_bytes)] -> <root>/<name>/device -> <root>/pci/<pdev>/ with the counters."""
    for name, pdev, vendor, total, used in cards:
        pci = root / "pci" / pdev
        pci.mkdir(parents=True, exist_ok=True)
        (pci / "vendor").write_text(vendor + "\n")
        if total is not None:
            (pci / "mem_info_vram_total").write_text(f"{total}\n")
        if used is not None:
            (pci / "mem_info_vram_used").write_text(f"{used}\n")
        (root / name).mkdir(parents=True, exist_ok=True)
        os.symlink(pci, root / name / "device")


MIB = 1024 * 1024

# ---- A. the NVIDIA reader -----------------------------------------------------------------------------------------------------------------------------
gpus_ok = smi_gpu([(GPU_UUID, NV_NAME, 16303, 1033, 14762)])
check(cm.parse_gpu_rows(gpus_ok) == [{"uuid": GPU_UUID, "name": NV_NAME, "total_mb": 16303.0, "used_mb": 1033.0, "free_mb": 14762.0}],
      "A: a card row is parsed (uuid, name, total, used, free)", str(cm.parse_gpu_rows(gpus_ok)))
check(cm.parse_gpu_rows(smi_gpu([(GPU_UUID, NV_NAME, "[N/A]", "[N/A]", "[N/A]")])) == [] and cm.parse_gpu_rows("") == [] and cm.parse_gpu_rows("garbage\n") == [],
      "A: a row whose figures the driver does not report is skipped, never read as 0")
apps = cm.parse_app_rows(smi_apps([(GPU_UUID, CORE_PID, 11800), (GPU_UUID, WORKER_PID, "[N/A]"), (GPU_UUID, "x", 5)]))
check(apps == [(GPU_UUID, CORE_PID, 11800.0), (GPU_UUID, WORKER_PID, None)], "A: a process row is parsed; [N/A] is None and a row with no pid is skipped", str(apps))

proc = FakeProc(SCRATCH / "proc_nv")
proc.process(CORE_PID, "zethus-core")
proc.process(WORKER_PID, "python3")
proc.process(OTHER_PID, "obsidian")


def runner(gpu_rows, app_rows):
    def run(args):
        return smi_gpu(gpu_rows) if args[0].startswith("--query-gpu") else smi_apps(app_rows)
    return run


idle = cm.read_nvidia(NV_HW, run=runner([(GPU_UUID, NV_NAME, 16303, 844, 14991)], [(GPU_UUID, OTHER_PID, 300)]), proc_root=str(proc.root))
check(idle is not None and idle.free_mb == 14991 and idle.used_mb == 844 and idle.engine_mb == 0.0 and idle.engine_known and idle.worker_mb is None,
      "A: an idle card reads its free memory, no core (a known 0.0) and no worker named", repr(idle))
warm = cm.read_nvidia(NV_HW, run=runner([(GPU_UUID, NV_NAME, 16303, 12900, 3091)],
                                         [(GPU_UUID, CORE_PID, 11800), (GPU_UUID, WORKER_PID, 450), (GPU_UUID, OTHER_PID, 300)]),
                      proc_root=str(proc.root), worker_pid=WORKER_PID)
check(warm is not None and warm.engine_mb == 11800 and warm.worker_mb == 450 and warm.others_mb == 650,
      "A: a warm core's rows are the engine's (found by the process name), the named pid's row is the worker's, the rest is the desktop", repr(warm))
unk_core = cm.read_nvidia(NV_HW, run=runner([(GPU_UUID, NV_NAME, 16303, 12900, 3091)], [(GPU_UUID, CORE_PID, "[N/A]")]), proc_root=str(proc.root))
check(unk_core is not None and unk_core.engine_known is False, "A: a core whose own figure is [N/A] is a reading with an unknown core (the door will not use it)")
check(cm.read_nvidia(NV_HW, run=runner([(GPU_UUID, NV_NAME, 16303, 844, 14991), (OTHER_UUID, NV_NAME, 16303, 10, 16293)], []), proc_root=str(proc.root)) is None,
      "A: two cards of one name are not guessed between (no reading)")
renamed = cm.read_nvidia({**NV_HW, "gpu": "another name"}, run=runner([(GPU_UUID, NV_NAME, 16303, 844, 14991)], []), proc_root=str(proc.root))
check(renamed is not None and renamed.free_mb == 14991, "A: the only card there is, is the card whatever the name says")
check(cm.read_nvidia({**NV_HW, "gpu": "another name"}, run=runner([(GPU_UUID, NV_NAME, 16303, 844, 14991), (OTHER_UUID, "x", 1, 1, 1)], []), proc_root=str(proc.root)) is None,
      "A: a name that matches none of several cards is no reading")
other_card_core = cm.read_nvidia(NV_HW, run=runner([(GPU_UUID, NV_NAME, 16303, 844, 14991)], [(OTHER_UUID, CORE_PID, 9000)]), proc_root=str(proc.root))
check(other_card_core is not None and other_card_core.engine_mb == 0.0, "A: a core on another card is not this card's engine")

# ---- B. the AMD reader --------------------------------------------------------------------------------------------------------------------------------
PDEV, PDEV_B = "0000:03:00.0", "0000:0a:00.0"
amd_hw = {"backend": "rocm", "gpu": "AMD Radeon RX 9070 XT", "total_vram_mb": 16304.0, "vram_cap_mb": 13858}
amd_root = SCRATCH / "sysfs_amd"
fake_sysfs(amd_root, [("card0", PDEV, "0x1002", 16304 * MIB, 700 * MIB), ("card1", "0000:12:00.0", "0x1002", 512 * MIB, 40 * MIB),
                      ("card2", "0000:01:00.0", "0x10de", 16303 * MIB, 100 * MIB)])
amd_proc = FakeProc(SCRATCH / "proc_amd")
amd_proc.process(5201, "zethus-core", {3: ("/dev/dri/renderD128", fdinfo(PDEV, 7, 9 * 1024 * 1024))})
amd_proc.process(5202, "python3", {3: ("/dev/dri/renderD128", fdinfo(PDEV, 8, 600 * 1024))})      # 600 MiB, in KiB as the kernel prints it
idle_amd = cm.read_amd(amd_hw, drm_root=str(amd_root), proc_root=str(amd_proc.root), uid=os.getuid(), worker_pid=5202)
check(idle_amd is not None and idle_amd.total_mb == 16304 and idle_amd.used_mb == 700 and idle_amd.free_mb == 15604 and abs(idle_amd.engine_mb - 9216) < 0.5
      and idle_amd.engine_known and abs((idle_amd.worker_mb or 0) - 600) < 0.5,
      "B: the AMD card is the one whose installed memory matches the worker's figure; the core's resident VRAM and the worker's are read from fdinfo", repr(idle_amd))
check(cm.read_amd({**amd_hw, "total_vram_mb": 8000.0}, drm_root=str(amd_root), proc_root=str(amd_proc.root), uid=os.getuid()) is None,
      "B: a card of another size than the worker's figure is no reading")
fake_sysfs(SCRATCH / "sysfs_two", [("card0", PDEV, "0x1002", 16304 * MIB, 700 * MIB), ("card1", PDEV_B, "0x1002", 16300 * MIB, 20 * MIB)])
check(cm.read_amd(amd_hw, drm_root=str(SCRATCH / "sysfs_two"), proc_root=str(amd_proc.root), uid=os.getuid()) is None,
      "B: two cards that both match are not guessed between (no reading)")
two_cores = FakeProc(SCRATCH / "proc_two_cores")
two_cores.process(5301, "zethus-core", {3: ("/dev/dri/renderD128", fdinfo(PDEV, 7, 1024))})
two_cores.process(5302, "zethus-core", {3: ("/dev/dri/renderD128", fdinfo(PDEV, 9, 1024))})
amb = cm.read_amd(amd_hw, drm_root=str(amd_root), proc_root=str(two_cores.root), uid=os.getuid())
check(amb is not None and amb.engine_known is False, "B: two cores on the card: whose memory is whose is not guessed (an unknown core)")
no_core = cm.read_amd(amd_hw, drm_root=str(amd_root), proc_root=str(FakeProc(SCRATCH / "proc_none").root), uid=os.getuid())
check(no_core is not None and no_core.engine_mb == 0.0 and no_core.engine_known, "B: no core on the card is a known 0.0")
bare_core = FakeProc(SCRATCH / "proc_bare")
bare_core.process(5401, "zethus-core", {3: ("/dev/dri/renderD128", "drm-driver:\tamdgpu\ndrm-pdev:\t%s\ndrm-client-id:\t7\n" % PDEV)})
bare = cm.read_amd(amd_hw, drm_root=str(amd_root), proc_root=str(bare_core.root), uid=os.getuid())
check(bare is not None and bare.engine_known is False, "B: a core whose fdinfo carries no memory lines is an unknown core, never 0.0")
check(cm.amd_cards(str(SCRATCH / "no_such_sysfs")) == [], "B: a host with no sysfs tree lists no card")

# ---- C. the arithmetic --------------------------------------------------------------------------------------------------------------------------------
def reading(free, engine=0.0, worker=None, used=None, known=True):
    return cm.CardReading(total_mb=16303.0, used_mb=(16303.0 - free) if used is None else used, free_mb=free, engine_mb=engine, engine_known=known,
                          source="test", taken_at=0.0, worker_mb=worker)


check(cm.budget_mb(reading(14991), 1024) == 13952.0, "C: an idle card gives its free memory less the headroom, rounded down to 128 MB (14,991 - 1,024 = 13,967 -> 13,952)",
      str(cm.budget_mb(reading(14991), 1024)))
check(cm.budget_mb(reading(3091, engine=11800), 1024) == 13824.0 and cm.budget_mb(reading(3091, engine=11800), 1024) > cm.budget_mb(reading(3091), 1024),
      "C: a warm core's own weights are given back to the next run (the same card with and without the core's 11.8 GB)")
check(cm.budget_mb(reading(2000, worker=6000), 1024) == cm.budget_mb(reading(2000 + 6000 - 256), 1024),
      "C: a worker over the recycle line (1,024 MB) is replaced, and the replacement holds its own 256 MB, so the rest of what it held is given back",
      f"{cm.budget_mb(reading(2000, worker=6000), 1024)} vs {cm.budget_mb(reading(2000 + 6000 - 256), 1024)}")
check(cm.reclaimable_mb(reading(2000, worker=1024), 1024) == 0.0 and cm.reclaimable_mb(reading(2000, worker=1025), 1024) == 769.0
      and cm.reclaimable_mb(reading(2000, worker=1422), 1024) == 1166.0,
      "C: a worker AT the line is kept and keeps what it holds; one MB over it is replaced and gives back all but the replacement's 256 MB (the 1,422 MB a cancelled job left: 1,166)")
check(cm.reclaimable_mb(reading(2000, worker=6000), 1024, fresh_mb=500) == 5500.0 and cm.reclaimable_mb(reading(2000, worker=6000), 99999) == 0.0
      and cm.reclaimable_mb(reading(2000, worker=None), 1024) == 0.0,
      "C: the replacement's context and the line are arguments (a different card's worker can be told), and an unknown worker gives nothing back")
check(cm.budget_mb(reading(2000, worker=900), 1024) == cm.budget_mb(reading(2000), 1024), "C: a worker under the clean figure adds nothing")
check(cm.budget_mb(reading(500), 1024) == 0.0, "C: a card with less free than the headroom has a budget of 0, never negative")
check(cm.budget_mb(reading(14991), 1024, step_mb=0) == 13967.0, "C: a step of 0 turns the rounding off")
desc = cm.describe(reading(3091, engine=11800, worker=450), 1024)
check(desc["free_mb"] == 3091 and desc["engine_mb"] == 11800 and desc["worker_mb"] == 450 and desc["headroom_mb"] == 1024 and desc["budget_mb"] == 13824
      and desc["reclaimable_mb"] == 0 and desc["others_mb"] == round(reading(3091, engine=11800, worker=450).others_mb) and desc["source"] == "test",
      "C: the reading is described in the plain fields an event and a limits answer carry", json.dumps(desc))

# ---- D. the door --------------------------------------------------------------------------------------------------------------------------------------
cm.forget()
calls = {"n": 0}
clock_now = {"t": 100.0}


def counting_reader(hardware, worker_pid=None):
    calls["n"] += 1
    return reading(14991)


def clock():
    return clock_now["t"]


first = cm.read(NV_HW, clock=clock, reader=counting_reader)
second = cm.read(NV_HW, clock=clock, reader=counting_reader)
check(first is not None and second is first and calls["n"] == 1, "D: a reading younger than its time-to-live is reused (one tool run for two asks)")
cm.read(NV_HW, fresh=True, clock=clock, reader=counting_reader)
check(calls["n"] == 2, "D: a job's start asks fresh and the cache is skipped")
clock_now["t"] += cm.CACHE_TTL_S + 0.1
cm.read(NV_HW, clock=clock, reader=counting_reader)
check(calls["n"] == 3, "D: a reading older than its time-to-live is read again")
cm.forget()
broken = {"n": 0}


def failing_reader(hardware, worker_pid=None):
    broken["n"] += 1
    raise FileNotFoundError("nvidia-smi")


check(cm.read(NV_HW, clock=clock, reader=failing_reader) is None and cm.read(NV_HW, clock=clock, reader=failing_reader) is None and broken["n"] == 1,
      "D: a tool that is missing is no reading, and the failure is cached so the next ask does not run it again")
clock_now["t"] += cm.FAIL_TTL_S + 0.1
cm.read(NV_HW, clock=clock, reader=failing_reader)
check(broken["n"] == 2, "D: a failure is retried after its (shorter) time-to-live")
cm.forget()
check(cm.read(NV_HW, clock=clock, reader=lambda hw, worker_pid=None: reading(2000, known=False)) is None,
      "D: a reading with an unknown core is not used (the free figure would count the core's own weights as taken)")
check(cm.read(None) is None and cm.read({}) is None and cm.read({"backend": "cpu"}) is None, "D: no hardware block, or a backend with no reader, is no reading")
cm.forget()
check(cm.read(NV_HW, clock=clock, worker_pid=1, reader=lambda hw, worker_pid=None: reading(100 + (worker_pid or 0))).free_mb == 101
      and cm.read(NV_HW, clock=clock, worker_pid=2, reader=lambda hw, worker_pid=None: reading(100 + (worker_pid or 0))).free_mb == 102,
      "D: the worker's pid is part of what a cached reading is for")
cm.forget()

# ---- E. the policy -------------------------------------------------------------------------------------------------------------------------------------
class Flip:
    """Set config attributes for a block and put them back."""

    def __init__(self, **names):
        self.names, self.saved = names, {}

    def __enter__(self):
        for name, value in self.names.items():
            self.saved[name] = getattr(config, name)
            setattr(config, name, value)
        return self

    def __exit__(self, *exc):
        for name, value in self.saved.items():
            setattr(config, name, value)


TOTAL = 15833.4                       # the card's total as the worker's runtime counts it: what its used and free memory add up to (nvidia-smi's 16,303 holds 470 MiB back)
rule_cap = config.vram_cap_for(TOTAL)
with Flip(VRAM_CAP_OVERRIDDEN=False, LIVE_VRAM_REQUESTED=True, VRAM_DEDICATED_CAP_MB=rule_cap, VRAM_GUARD_FREE_MB=256, VRAM_GUARD_SLACK_MB=128):
    on_linux = sys.platform.startswith("linux")
    check(rule_cap == 13458, "E: the rule's cap on the 15.8 GB card is still 13,458 MB (the figure the judged receipts name)", str(rule_cap))
    check((config.vram_guard_limit_for(TOTAL) == 15449) == on_linux and (on_linux or config.vram_guard_limit_for(TOTAL) == rule_cap),
          "E: on a Linux host the guard's line is the card's total less the 256 MB it keeps and the monitor's 128 MB of slack (15,833 - 256 - 128 = 15,449), elsewhere it is the rule's cap",
          str(config.vram_guard_limit_for(TOTAL)))
    if on_linux:
        check(abs(config.vram_guard_limit_for(TOTAL) + 128 - (TOTAL - 256)) < 1.0,
              "E: the monitor cancels past the line plus its 128 MB of slack, which is where the card has 256 MB free: a job is cancelled only when the card is out of room")
        check(config.vram_guard_limit_for(TOTAL) >= rule_cap, "E: the guard's line is never below the rule's cap")
        with Flip(VRAM_GUARD_FREE_MB=6000):
            check(config.vram_guard_limit_for(TOTAL) == rule_cap, "E: a floor so large that it would squeeze the card below the rule gives the rule's cap, not less")
        with Flip(VRAM_TOTAL_MB=0.0):
            check(config.vram_guard_limit_mb() == rule_cap, "E: a card that has not been probed (no total) holds the cap")
        with Flip(VRAM_TOTAL_MB=TOTAL):
            check(config.vram_guard_limit_mb() == 15449, "E: the process's own guard line reads the total the worker probed")
    with Flip(VRAM_CAP_OVERRIDDEN=True, VRAM_DEDICATED_CAP_MB=12000):
        check(config.live_vram_enabled() is False and config.vram_guard_limit_for(TOTAL) == 12000 and config.vram_guard_limit_mb() == 12000,
              "E: a hand-pinned cap wins: the reading is off and the guard holds the pin")
    with Flip(LIVE_VRAM_REQUESTED=False):
        check(config.live_vram_enabled() is False and config.vram_guard_limit_for(TOTAL) == rule_cap, "E: the switch (ZETHUS_LIVE_VRAM=0) gives the rule back")
if "ZETHUS_VRAM_HEADROOM_MB" not in os.environ and "ZETHUS_VRAM_GUARD_FREE_MB" not in os.environ:
    check(config.VRAM_HEADROOM_MB == 0 and config.VRAM_GUARD_FREE_MB == 256 and config.VRAM_GUARD_SLACK_MB == 128,
          "E: nothing is set aside for the desktop on top of what it is seen to hold (headroom 0, owner msg-57); the guard keeps 256 MB; the slack is the monitor's 128 MB")
check("effective_used > limit_mb + 128" in (ROOT / "backend" / "app" / "engine" / "worker.py").read_text(encoding="utf-8") and config.VRAM_GUARD_SLACK_MB == 128,
      "E: the slack the line is computed with is the 128 MB the monitor adds to it (the two are kept in step)")
real_platform = sys.platform
try:
    sys.platform = "win32"
    with Flip(VRAM_CAP_OVERRIDDEN=False, LIVE_VRAM_REQUESTED=True, VRAM_DEDICATED_CAP_MB=rule_cap):
        check(config.live_vram_enabled() is False and config.vram_guard_limit_for(TOTAL) == rule_cap,
              "E: a Windows host keeps the rule: no reading, and the guard's line is the cap (the 7900 XTX's receipts are judged against it)")
finally:
    sys.platform = real_platform

# ---- F. the route --------------------------------------------------------------------------------------------------------------------------------------
NV_CELL = "linux+sm120+single"
AMD_CELL = "linux+gfx1201"
manifest = json.loads((ROOT / "backend" / "app" / "engine" / "ipc" / "native_routes.json").read_text(encoding="utf-8"))
shipped = manifest["routes"]


def entry_for(family: str, cell: str) -> dict:
    return next(r for r in shipped if r["family"] == family and r.get("capability_cell") == cell)


def block(budget=None, cell_hw=None, **extra):
    hardware = dict(cell_hw or NV_HW)
    if budget is not None:
        hardware["vram_budget_mb"] = float(budget)
        hardware["vram_live"] = {"source": "test", "free_mb": 14000, "engine_mb": 0, "others_mb": 844, "headroom_mb": 1024, "budget_mb": budget}
    hardware.update(extra)
    return hardware


CLIP = {"frame_offset": 5, "frame_step": 17, "min_frames": 22, "fps": 24.0}
real_cell = routing.capability_cell
routing.capability_cell = lambda hardware: NV_CELL if (hardware or {}).get("backend") == "cuda" else AMD_CELL
try:
    check(routing.card_cap_mb(block()) == 13458.0 and routing.cap_source(block()) == "rule",
          "F: with no reading the cap is the worker's (13,458 MB), named a rule")
    check(routing.card_cap_mb(block(14336)) == 14336.0 and routing.cap_source(block(14336)) == "live" and routing.live_budget_mb(block(14336)) == 14336.0,
          "F: with a reading the cap is the card's free memory, named live")
    check(routing.card_cap_mb(block(0)) == 0.0 and routing.cap_source(block(0)) == "live", "F: a card with nothing free is a live cap of 0 (everything goes to the worker), not a fall-back to the rule")
    check(routing.live_budget_mb({"vram_budget_mb": "x"}) is None and routing.live_budget_mb({"vram_budget_mb": -1}) is None and routing.live_budget_mb(None) is None,
          "F: a budget that is not a number, or is negative, is no reading")
    eros = entry_for("h3_eros", NV_CELL)
    check(routing.ceiling_is_advisory(eros, block(14336)) and not routing.ceiling_is_advisory(eros, block()),
          "F: an entry with a memory model has its ceiling stand down under a reading, and not without one")

    rule_limit = routing.native_clip_limit("h3_eros", block(), 832, 480, CLIP)
    check(rule_limit and rule_limit["max_frames"] == 277 and rule_limit["limited_by"] == "ceiling" and rule_limit["cap_source"] == "rule" and "judged_frames" not in rule_limit,
          "F: with no reading Eros reads 277 frames (11.54 s) on its ceiling, exactly the answer it gave before", json.dumps(rule_limit)[:260])
    at_rule = routing.native_clip_limit("h3_eros", block(13458), 832, 480, CLIP)
    check(at_rule and at_rule["max_frames"] == 294 and at_rule["limited_by"] == "card" and at_rule["cap_source"] == "live" and at_rule["judged_frames"] == 277
          and at_rule["judged_seconds"] == 11.54,
          "F: a reading equal to the rule's cap reads 294 frames (12.25 s): the estimate leaves the desktop's 400 MB out of the points (it is out of the free figure), "
          "stopped by the card, with the tested range (277 frames, 11.54 s) beside it", json.dumps(at_rule)[:300])
    more = routing.native_clip_limit("h3_eros", block(14336), 832, 480, CLIP)
    most = routing.native_clip_limit("h3_eros", block(16000), 832, 480, CLIP)
    less = routing.native_clip_limit("h3_eros", block(11000), 832, 480, CLIP)
    check(more and most and less and less["max_frames"] < 294 < more["max_frames"] < most["max_frames"] and more["max_frames"] == 311 and most["max_frames"] == 362
          and less["max_frames"] == 226 and more["limited_by"] == "card",
          "F: a larger budget gives a longer clip (14,336 MB: %s frames, 16,000 MB: 362), a smaller one a shorter one (11,000 MB: %s)"
          % ((more or {}).get("max_frames"), (less or {}).get("max_frames")), json.dumps([more, most, less])[:300])
    check(more and more["expected_peak_mb"] <= 14336.0 and most["expected_peak_mb"] <= 16000.0 and less["expected_peak_mb"] <= 11000.0,
          "F: the expected peak of the longest clip is under the budget in every answer (the estimate decides)")
    # the points of the NVIDIA cell are the board's total at the peak (the desktop's share in them, as each entry's note says); the estimate of a run judged by
    # the free memory reads them as the core's own footprint, the fixed rule's cap keeps reading them as measured
    model = eros["memory_model"]
    board_311 = 13388.0                                  # the last measured point: 311 frames, 36,926 tokens, the board's total in MiB
    check(routing.desktop_share_mb(model) == 400.0 and abs(routing.core_peak_mb(model, 36926) - board_311 * 1.08) < 0.01
          and abs(routing.core_peak_mb(model, 36926, own_only=True) - (board_311 - 400.0) * 1.08) < 0.01,
          "F: the curve read as measured gives the board's 13,388 MiB x 1.08, read as the core's own footprint it gives (13,388 - 400) x 1.08",
          f"{routing.core_peak_mb(model, 36926)} / {routing.core_peak_mb(model, 36926, own_only=True)}")
    check(routing.core_peak_mb(model, 100000, own_only=True) < routing.core_peak_mb(model, 100000) and routing.core_peak_mb(model, 22, own_only=True) > 0.0,
          "F: the desktop's share comes off past the last point and below the first too, and never makes an estimate negative")
    check(routing.core_peak_mb({"tokens": "h3_tokens", "margin": 1.0, "core_peak_mb": [[1, 100.0], [2, 200.0]], "desktop_mb": 1000}, 2, own_only=True) == 0.0,
          "F: a share larger than the point reads as 0, not negative")
    amd_entry = entry_for("h3_eros", AMD_CELL)
    check(routing.desktop_share_mb(amd_entry["memory_model"]) == 0.0
          and routing.core_peak_mb(amd_entry["memory_model"], 36926, own_only=True) == routing.core_peak_mb(amd_entry["memory_model"], 36926),
          "F: the AMD cell's points are the core process's own counter (no desktop in them): no share, and the live estimate is the one it always was")
    check(all(routing.desktop_share_mb(r["memory_model"]) == (400.0 if r.get("capability_cell") == NV_CELL else 0.0) for r in shipped if r.get("memory_model")),
          "F: every shipped memory model of the 5070 Ti cell names the desktop's 400 MB (the lowest of the notes' 0.4 to 1.1 GB, so the estimate leans conservative) and no other cell names one")
    check(routing.desktop_share_mb({"desktop_mb": "x"}) == 0.0 and routing.desktop_share_mb({"desktop_mb": -5}) == 0.0 and routing.desktop_share_mb({}) == 0.0,
          "F: a share that is not a number, or is negative, reads as none")
    lora = routing.native_clip_limit("h3_fl2va_w4a8", block(14336), 832, 480, CLIP, adapters=True)
    check(lora is None or lora["limited_by"] == "adapters" or lora["max_frames"] is not None, "F: a LoRA is still answered by the entry's own acceptance (adapters)")

    # the decision of a job: the same function the limit asks
    def decide(hardware, frames, family="h3_eros", cell=NV_CELL):
        return routing.route_for(family, family, hardware=hardware, core_capabilities={f"model.{family}": "e2e_verified"},
                                 shape={"width": 832, "height": 480, "frames": frames})

    over_ceiling = more["max_frames"]                  # the longest clip the 14,336 MB budget holds, one step or more past Eros's 277-frame ceiling
    old_way = decide(block(), over_ceiling)
    check(old_way.mode == "legacy" and "ceiling" in old_way.reason, "F: a clip over the ceiling with no reading runs on the worker and the reason names the ceiling (as before)", old_way.reason[:160])
    live_ok = decide(block(14336), over_ceiling)
    check(live_ok.mode in ("hybrid", "native"), "F: the same clip under a reading that has room is granted on the core", f"{live_ok.mode}: {live_ok.reason[:200]}")
    live_no = decide(block(11000), 277)
    check(live_no.mode == "legacy" and "free for the core right now" in live_no.reason and "MB is held by the desktop" in live_no.reason
          and "kept free for the desktop" in live_no.reason and "less the 400 MB of desktop in them" in live_no.reason,
          "F: a clip the free memory cannot hold runs on the worker and the reason says what is free, what the desktop holds, the headroom and the share taken out of the points",
          live_no.reason[:400])
    small = {**NV_HW, "vram_cap_mb": 6103}                  # an 8 GB-class card under the rule: a clip inside the ceiling that its cap cannot hold
    zero_reserve = block(11000)
    zero_reserve["vram_live"] = {**zero_reserve["vram_live"], "headroom_mb": 0}
    no_reserve = routing.shape_refusal_detail("h3_eros", entry_for("h3_eros", NV_CELL), zero_reserve, {"width": 832, "height": 480, "frames": 294})
    check(no_reserve is not None and "is held by the desktop and other programs)" in no_reserve[1] and "kept free for the desktop" not in no_reserve[1],
          "F: with nothing set aside the refusal names what the desktop and others hold and says nothing of a reserve", str(no_reserve)[:300])
    rule_reason = routing.shape_refusal_detail("h3_eros", entry_for("h3_eros", NV_CELL), small, {"width": 832, "height": 480, "frames": 100})
    check(rule_reason is not None and rule_reason[0] == "card" and "of desktop in them" not in rule_reason[1] and "this card's 6,103 MB cap" in rule_reason[1]
          and "expected to hold 10,655 MB" in rule_reason[1],
          "F: under the rule the refusal reads the points as measured (9,866 x 1.08) and names the cap, as it always did", str(rule_reason)[:260])
    rule_no = decide(block(), 277, cell=NV_CELL)
    check(rule_no.mode in ("hybrid", "native"), "F: the clip at the ceiling is granted under the rule, as before")
    check(decide(block(14336), 22).mode in ("hybrid", "native"), "F: a short clip is granted under a reading that has room")

    # M1-044: the LTX entries of the 5070 Ti carry the floors measured on the card. They refuse a clip a busy card cannot hold (the card's free memory against the
    # smallest the core holds for it) and keep the judged 20 s length as their ceiling: the curve is not a claim about longer clips (ceiling_advisory false).
    ltx_clip = {"frame_offset": 1, "frame_step": 8, "min_frames": 9, "fps": 24.0}
    ltx_entries = {family: entry_for(family, NV_CELL) for family in ("ltx25_distilled", "ltx25_uncensored")}
    for ltx_family, ltx in ltx_entries.items():
        ltx_model = ltx.get("memory_model") or {}
        ltx_points = ltx_model.get("core_peak_mb") or []
        check(ltx_model.get("tokens") == "stage2_tokens" and ltx_model.get("ceiling_advisory") is False and routing.desktop_share_mb(ltx_model) == 400.0
              and float(ltx_model.get("margin") or 0) >= 1.0 and ltx_model.get("measured") and not routing.ceiling_is_advisory(ltx, block(16000)),
              f"F: the 5070 Ti's {ltx_family} entry carries its measured floors (stage-2 tokens, the desktop's 400 MB, a margin) and its ceiling stays a ceiling under a reading")
        check(len(ltx_points) >= 4 and ltx_points == sorted(ltx_points) and all(b[1] >= a[1] for a, b in zip(ltx_points, ltx_points[1:]))
              and ltx_points[-1][0] >= ltx["max_stage2_tokens"],
              f"F: the {ltx_family} curve never falls as the clip grows and reaches the ceiling's {ltx['max_stage2_tokens']:,} tokens", str(ltx_points))
        ltx_roomy = routing.native_clip_limit(ltx_family, block(16000), 832, 512, ltx_clip)
        ltx_ruled = routing.native_clip_limit(ltx_family, block(), 832, 512, ltx_clip)
        check(ltx_roomy and ltx_ruled and ltx_roomy["limited_by"] == "ceiling" and ltx_ruled["limited_by"] == "ceiling" and ltx_roomy["max_frames"] == 481
              and ltx_ruled["max_frames"] == 481 and "judged_frames" not in ltx_roomy,
              f"F: {ltx_family} on the 5070 Ti reads 481 frames (its judged 20 s ceiling since 2026-11-09) on a roomy card and under the rule's cap, stopped by the ceiling and not the card",
              json.dumps([ltx_roomy, ltx_ruled])[:260])
    # what the card was measured to hold (M1-044, the 5070 Ti with another program holding part of it): the 20 s distilled clip completed with 8,242 MiB free and stopped
    # at its first stage 2 step with 7,242 MiB; the 361-frame uncensored clip completed with 9,686 and was cancelled at its decode with 8,186
    ltx_busy = {family: {budget: routing.native_clip_limit(family, block(budget), 832, 512, ltx_clip) for budget in (8448, 7424, 5000)} for family in ltx_entries}
    check(ltx_busy["ltx25_distilled"][8448]["max_frames"] == 481 and ltx_busy["ltx25_distilled"][8448]["limited_by"] == "ceiling"
          and ltx_busy["ltx25_distilled"][7424]["max_frames"] == 233 and ltx_busy["ltx25_distilled"][7424]["limited_by"] == "card",
          "F: the distilled model keeps its 20 s clip with 8,448 MB for the core (the 6.5 GB holder that completed it) and reads 233 frames with 7,424 MB (the 7.5 GB holder that stopped it)",
          json.dumps({k: (v["max_frames"], v["limited_by"]) for k, v in ltx_busy["ltx25_distilled"].items()}))
    check(ltx_busy["ltx25_uncensored"][8448]["max_frames"] == 329 and ltx_busy["ltx25_uncensored"][7424]["max_frames"] == 217
          and all(ltx_busy["ltx25_uncensored"][b]["limited_by"] == "card" for b in (8448, 7424)),
          "F: the uncensored model reads 329 frames with 8,448 MB for the core and 217 with 7,424 MB, stopped by the card (its Q6_K layers follow the free memory, its floor is higher)",
          json.dumps({k: (v["max_frames"], v["limited_by"]) for k, v in ltx_busy["ltx25_uncensored"].items()}))
    check(all(ltx_busy[family][5000]["max_frames"] is None and ltx_busy[family][5000]["limited_by"] == "card" for family in ltx_entries),
          "F: with 5,000 MB free the shortest clip is more than either model holds: no length is taken natively and the refusal names the card",
          json.dumps({f: (v[5000]["max_frames"], v[5000]["limited_by"]) for f, v in ltx_busy.items()}))
    ltx_lora = routing.native_clip_limit("ltx25_distilled", block(8448), 832, 512, ltx_clip, adapters=True)
    check(ltx_lora and ltx_lora["max_frames"] == 257 and ltx_lora["limited_by"] == "card" and ltx_lora["max_frames"] < ltx_busy["ltx25_distilled"][8448]["max_frames"],
          "F: the official LoRA's 800 MB (adapter_mb, measured at 481 frames) shortens the distilled clip a busy card holds: 257 frames with 8,448 MB, against 481 without it", json.dumps(ltx_lora)[:200])
    ltx_decide = lambda budget, frames, family="ltx25_distilled": routing.route_for(family, family, hardware=block(budget), core_capabilities={f"model.{family}": "e2e_verified"},
                                                                                   shape={"width": 832, "height": 512, "frames": frames})
    ltx_over, ltx_fits = ltx_decide(7424, 481), ltx_decide(7424, 233)
    check(ltx_over.mode == "legacy" and "free for the core right now" in ltx_over.reason and "less the 400 MB of desktop in them" in ltx_over.reason and "2 % margin" in ltx_over.reason
          and "25,376 tokens" in ltx_over.reason and ltx_fits.mode in ("hybrid", "native"),
          "F: a 20 s clip the free memory cannot hold runs on the worker and the reason says what is free, the desktop's share and the margin; a 233-frame clip on the same card is granted",
          ltx_over.reason[:300])
    check(ltx_decide(16000, 481).mode in ("hybrid", "native") and ltx_decide(16000, 481, "ltx25_uncensored").mode in ("hybrid", "native") and ltx_decide(None, 481).mode in ("hybrid", "native"),
          "F: the 20 s clip is granted on a roomy card and with no reading (the rule's cap), for both models")
    win = next(r for r in shipped if r.get("capability_cell") == "windows+gfx1100" and r["family"] == "ltx25_uncensored")
    check(not routing.ceiling_is_advisory(win, block(16000)) and not win.get("memory_model"), "F: a Windows cell entry keeps its ceiling whatever a block says, and carries no memory model")
    # the AMD cell
    amd = {"backend": "rocm", "gpu": "AMD Radeon RX 9070 XT", "device": "AMD Radeon RX 9070 XT", "total_vram_mb": 16304.0, "vram_cap_mb": 13858}
    amd_rule = routing.native_clip_limit("h3_eros", amd, 832, 480, CLIP)
    amd_live = routing.native_clip_limit("h3_eros", {**amd, "vram_budget_mb": 15000.0, "vram_live": {"others_mb": 600, "headroom_mb": 1024}}, 832, 480, CLIP)
    check(amd_rule and amd_rule["max_frames"] == 311 and amd_live and amd_live["max_frames"] > 311 and amd_live["limited_by"] == "card",
          "F: the 9070 XT cell reads 311 frames on the rule and more on a roomy card", f"{(amd_rule or {}).get('max_frames')} -> {(amd_live or {}).get('max_frames')}")
finally:
    routing.capability_cell = real_cell

# ---- G. the bridge -------------------------------------------------------------------------------------------------------------------------------------
real_read = cm.read
try:
    seen = {}

    def stub_read(hardware, fresh=False, worker_pid=None, **kw):
        seen["fresh"], seen["worker_pid"], seen["hardware"] = fresh, worker_pid, dict(hardware)
        return reading(14991, worker=2000)

    cm.read = stub_read
    with Flip(LIVE_VRAM_REQUESTED=True, VRAM_CAP_OVERRIDDEN=False):
        original = dict(NV_HW)
        if sys.platform.startswith("linux"):
            live_block = eb.with_live_card(NV_HW, fresh=True, worker_pid=777)
            check(live_block is not NV_HW and NV_HW == original, "G: the reading is laid on a COPY; the worker's own block is not changed")
            check(live_block.get("vram_budget_mb") == 16640.0 and live_block["vram_live"]["reclaimable_mb"] == 1744 and live_block["vram_live"]["headroom_mb"] == 0,
                  "G: the copy carries the budget: 14,991 free + the 1,744 MB a 2,000 MB worker gives back (less its replacement's 256), nothing set aside for the desktop = 16,735, down to the 128 step: 16,640",
                  str(live_block.get("vram_budget_mb")))
            check(isinstance(live_block.get("vram_live"), dict) and live_block["vram_live"]["free_mb"] == 14991 and live_block["vram_live"]["headroom_mb"] == config.VRAM_HEADROOM_MB,
                  "G: the copy carries the figures behind it (free, headroom...)")
            check(seen.get("fresh") is True and seen.get("worker_pid") == 777, "G: a job's start asks fresh and names the worker")
            stale = {**NV_HW, "vram_budget_mb": 99999.0, "vram_live": {"x": 1}}
            cm.read = lambda hardware, fresh=False, worker_pid=None, **kw: None
            carried = eb.with_live_card(stale)
            check("vram_budget_mb" not in carried and "vram_live" not in carried and carried["gpu"] == NV_NAME,
                  "G: a block that carried an older reading does not carry it on when this one cannot be read (the hub merges job_started's fields into its stored block)")
        with Flip(LIVE_VRAM_REQUESTED=False):
            check(eb.with_live_card(NV_HW) is NV_HW, "G: with the switch off the block comes back unchanged")
        check(eb.with_live_card(None) is None and eb.with_live_card({}) == {}, "G: no block, no change")
        cm.read = lambda hardware, fresh=False, worker_pid=None, **kw: (_ for _ in ()).throw(RuntimeError("tool exploded"))
        check(eb.with_live_card(NV_HW) is NV_HW or "vram_budget_mb" not in eb.with_live_card(NV_HW), "G: a reader that raises is the rule, never a failed request")
finally:
    cm.read = real_read
check(TORCH_FREE_AT_IMPORT and "torch" not in sys.modules, "G: the gateway side (card_memory, routing, engine_bridge, config) stays torch-free")

# ---- H. the guard and the report -----------------------------------------------------------------------------------------------------------------------
worker_src = (ROOT / "backend" / "app" / "engine" / "worker.py").read_text(encoding="utf-8")
main_src = (ROOT / "backend" / "app" / "main.py").read_text(encoding="utf-8")
check("limit_mb = config.vram_guard_limit_mb()" in worker_src and "effective_used > limit_mb + 128" in worker_src,
      "H: the worker judges the device-wide figure against config.vram_guard_limit_mb() (+128 MB of slack), not the rule's cap")
check('"vram_guard_limit_mb": config.vram_guard_limit_mb()' in worker_src, "H: the worker reports where its guard cancels")
check("with_live_card(hardware, fresh=True)" in worker_src and "hardware=engine_bridge.with_live_card" in worker_src,
      "H: the job's route is decided on a fresh reading, laid on a copy (job_started keeps the plain block)")
check('"vram_guard_limit_mb"' in main_src and '"vram_guard_live"' in main_src and '"vram_headroom_mb"' in main_src, "H: the health read names the guard's line, the headroom and whether the line is the free-memory one")
check("with_live_card(hardware, worker_pid=" in main_src, "H: the limits answer reads the card (and names the worker, whose resident pipeline the recycle gives back)")
gate = main_src[main_src.index("async def _prejob_recycle_gate"):main_src.index('@app.post("/api/v1/generate")')]
check("with_live_card, worker_block, worker_pid=getattr(state.proc, \"pid\", None)" in gate and "asyncio.to_thread" in gate and "hardware=hardware," in gate,
      "H: the pre-job recycle decision reads the card with the worker named (what it holds less a fresh worker's context is what the recycle gives back), off the event loop")

shutil.rmtree(SCRATCH, ignore_errors=True)
print(f"\nprobe_live_budget: {'ALL PASS' if failures == 0 else str(failures) + ' FAILED'}")
sys.exit(1 if failures else 0)

"""QA probe for tools/ops/cpu_load.py and its wiring (Z-200, msg-031): the receipt that attributes itself.

A receipt without the machine's CPU load is not quotable for step times (msg-031). Z-200 makes the generation runner stamp
the load on every receipt (and an event timeline beside it), and the attribution tool judge "quotable" by a stamp that
actually measured something. This probe holds each link to its own claim, CPU-only, no gateway, no GPU.

  A  load_pct(): known vectors (idle, busy, kernel-includes-idle, clamp, 64-bit magnitudes), 2000 seeded intervals against an
     independent formula, FILETIME hi/lo composition
  B  windows: a sample belongs to the window that holds its midpoint; unsorted marks; an empty window is None, not 0;
     process_windows(): CPU deltas per window, new process from zero, exited process unseen, a reused PID is a new process,
     the idle "process" never listed, top-N and the 1 % floor
  C  recorded(): a stamp is a measurement, not a field (nine hollow shapes are refused, a measured one passes)
  D  CpuLoadSampler on scripted readers: busy-then-idle is read as busy then idle, a reader that fails (at once, or later)
     is an error stamp and never a hang, a run shorter than one interval says so, stop() is prompt and idempotent, the
     thread is a daemon, a sweeper that fails costs the stamp only its process figures, the stamp is plain JSON
  E  event_timeline(): grouping, ordering, offsets from the POST, dispatch_ms on job_started, strangers skipped
  F  the runner (run_generation_test.main against a fake gateway): the stamp and timeline land on the receipt, the baseline
     is honoured, windows line up with the dispatch, a sampler that cannot read, cannot start or fails to stop leaves the
     run's outcome unchanged and says NOT RECORDED, and attribute_e2e agrees with cpu_load on what is quotable
  G  the real machine: GetSystemTimes reads are monotonic and kernel >= idle; two burner processes show up in the busiest
     list of the window they ran in, and in the machine-wide mean; the CLI prints a recorded stamp

Exit: 0 pass; 1 fail. Receipt: outputs/receipts/<stamp>_cpu_load_probe.json
Options: --no-live (skip G2-G4: they start two short CPU burners and a subprocess)
         --groups FG (default) | F | G | '' (A-E only, a few seconds; the mutation harness uses these)
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import io
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
try:
    sys.stdout.reconfigure(errors="backslashreplace")
except Exception:
    pass

import attribute_e2e as A  # noqa: E402
import cpu_load as C  # noqa: E402
import run_generation_test as R  # noqa: E402

RECEIPTS = ROOT / "outputs" / "receipts"
SCRATCH = ROOT / "Temp" / "qa_scratch"
RESULTS: list[dict] = []
NOTES: list[dict] = []
TOOL = HERE / "cpu_load.py"


def check(name: str, ok: bool, detail: str = "") -> bool:
    RESULTS.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return bool(ok)


def note(name: str, detail: str) -> None:
    NOTES.append({"note": name, "detail": detail})
    print(f"[NOTE] {name} - {detail}", flush=True)


def holds(fn) -> tuple[bool, str]:
    try:
        return bool(fn()), ""
    except Exception as exc:                                   # noqa: BLE001 - a raise is a failed check, not an aborted probe
        return False, f"{type(exc).__name__}: {exc}"


def attempt(fn, default=None):
    try:
        return fn()
    except Exception as exc:                                   # noqa: BLE001
        print(f"  (raised {type(exc).__name__}: {exc})", flush=True)
        return default


def tree_state() -> dict:
    snapshot = ROOT / ".rev"
    if snapshot.exists():
        return {"rev": snapshot.read_text(encoding="utf-8").strip(), "kind": "clean git-archive snapshot", "dirty": []}
    try:
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                             timeout=30).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "tools/ops"], cwd=ROOT, capture_output=True,
                               text=True, timeout=30).stdout.splitlines()
        return {"rev": rev, "kind": "shared working tree", "dirty": [line.strip() for line in dirty]}
    except Exception as exc:                                   # noqa: BLE001
        return {"rev": "unknown", "kind": f"git unavailable ({type(exc).__name__})", "dirty": []}


def stamp_of(before=4.0, during=21.5, **extra) -> dict:
    """A well-formed stamp, to be spoiled one way at a time."""
    out = {"schema": C.SCHEMA, "windows": {"before_dispatch": {"n": 3, "mean_pct": before},
                                           "during_job": {"n": 30, "mean_pct": during}}}
    out.update(extra)
    return out


class ScriptedReader:
    """A machine whose load the test decides: busy adds user time, idle adds idle time (which kernel includes)."""

    def __init__(self, busy=True, fail_after=None):
        self.busy, self.fail_after, self.calls = busy, fail_after, 0
        self.idle = self.kernel = self.user = 0

    def __call__(self):
        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            raise OSError("scripted failure")
        if self.busy:
            self.user += 1_000_000
        else:
            self.idle += 1_000_000
            self.kernel += 1_000_000
        return (self.idle, self.kernel, self.user)


def quiet_sweeper():
    return {(1, 1.0): ("a.exe", 1.0)}


def group_f() -> None:
    # ---- F. the runner against a fake gateway
    job_id = "job-cpu-probe-1"
    script = [(0.1, {"event": "job_started", "dispatch_ms": 12.5}),
              (0.6, {"event": "step_progress", "status": "denoising", "phase": "base", "step": 1, "total_steps": 2, "step_time_s": 0.5}),
              (1.1, {"event": "step_progress", "status": "denoising", "phase": "base", "step": 2, "total_steps": 2, "step_time_s": 0.5}),
              (1.6, {"event": "job_completed", "wall_s": 1.5, "result": {"timing": {"total_ms": 1400}}}),
              (1.7, {"event": "job_released"})]
    saved = {k: getattr(R, k) for k in ("get_json", "http", "collect", "adapter_counters", "core_counters", "OUTPUTS", "CPU_BASELINE_S")}
    real_sampler = C.CpuLoadSampler

    def drive(factory, tag: str) -> dict:
        SCRATCH.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix="cpu_probe_", dir=str(SCRATCH)))
        state = {"events": None}
        timers = []

        def fake_get_json(url, timeout=15.0):
            if url.endswith("/api/v1/system/health"):
                return {"status": "ok", "gpu": "Fake GPU", "torch": "0", "rocm_hip": "0", "active_job_id": None,
                        "limits": {"vram_dedicated_cap_mb": 14000, "vram_shared_limit_mb": 0.0}}
            return {"status": "running"}

        def fake_http(method, url, payload=None, headers=None, **kw):
            if method == "POST" and url.endswith("/api/v1/generate"):
                for delay, evt in script:
                    tm = threading.Timer(delay, lambda e=evt: state["events"].append({**e, "job_id": job_id, "_t": time.time()}))
                    tm.daemon = True
                    tm.start()
                    timers.append(tm)
                return 200, {}, json.dumps({"job_id": job_id}).encode()
            return 404, {}, b"{}"

        async def fake_collect(ws_url, events, ready, stop):
            state["events"] = events
            ready.set()
            while not stop.is_set():
                await asyncio.sleep(0.05)

        R.get_json, R.http, R.collect = fake_get_json, fake_http, fake_collect
        R.adapter_counters = lambda: {"dedicated_mb": 100.0, "shared_mb": 0.0}
        R.core_counters = lambda: {}
        R.OUTPUTS = work / "outputs"
        R.CPU_BASELINE_S = 2.2
        C.CpuLoadSampler = factory
        out = io.StringIO()
        argv = sys.argv
        sys.argv = ["run_generation_test.py", "--model", "fake-model", "--tag", tag, "--steps", "2", "--frames", "9",
                    "--wait-ready", "10", "--timeout", "30"]
        rc, raised = None, None
        t0 = time.time()
        try:
            with contextlib.redirect_stdout(out):
                rc = R.main()
        except BaseException as exc:                                 # noqa: BLE001 - reported as a failed check, not an aborted probe
            raised = f"{type(exc).__name__}: {exc}"
        finally:
            sys.argv = argv
            C.CpuLoadSampler = real_sampler
            for k, v in saved.items():
                setattr(R, k, v)
            for tm in timers:
                tm.cancel()
        files = sorted((work / "outputs" / "receipts").glob(f"*_{tag}_*.json")) if (work / "outputs" / "receipts").is_dir() else []
        receipt = json.loads(files[-1].read_text(encoding="utf-8")) if files else None
        shutil.rmtree(work, ignore_errors=True)
        return {"rc": rc, "raised": raised, "stdout": out.getvalue(), "receipt": receipt, "seconds": time.time() - t0}

    check("F0 the shipped baseline wait is at least 3 s (two samples at the default one-second interval before the POST)",
          saved["CPU_BASELINE_S"] >= 3.0, f"CPU_BASELINE_S = {saved['CPU_BASELINE_S']}")

    happy = drive(lambda: real_sampler(), "cpu_probe_ok")
    rc_ok = happy["rc"]
    rcpt = happy["receipt"] or {}
    stamp = ((rcpt.get("conditions") or {}).get("cpu_load")) or {}
    check("F1 the run completes against the fake gateway and writes a receipt with a conditions.cpu_load stamp that cpu_load.recorded() "
          "accepts, three windows (before_dispatch / during_job / after_job)",
          happy["raised"] is None and happy["receipt"] is not None and C.recorded(stamp)
          and set(stamp.get("windows", {})) == {"before_dispatch", "during_job", "after_job"},
          happy["raised"] or f"rc {rc_ok}, windows {list(stamp.get('windows', {}))}, error {stamp.get('error')}")
    before = (stamp.get("windows") or {}).get("before_dispatch") or {}
    during = (stamp.get("windows") or {}).get("during_job") or {}
    e2e = ((rcpt.get("timing") or {}).get("end_to_end_s")) or 0.0
    check("F2 the machine is watched before the POST (before_dispatch lasts at least the baseline) and the during-job window is the job: "
          "it lasts end-to-end plus at most a second of pre-POST bookkeeping, never less",
          before.get("seconds", 0) >= 2.2 - 0.25 and 0.0 <= during.get("seconds", -1) - e2e <= 1.0 and before.get("n", 0) >= 1
          and during.get("n", 0) >= 1,
          f"before {before.get('seconds')} s (n {before.get('n')}), during {during.get('seconds')} s (n {during.get('n')}), end-to-end {e2e} s")
    tl = rcpt.get("timeline") or []
    order = [r["event"] for r in tl]
    by = {r["event"]: r for r in tl}
    check("F3 the receipt carries the event timeline: job_started, step_progress (2), job_completed, job_released in order, job_started "
          "with the worker's dispatch_ms (12.5), the terminal event at least a second after the start",
          order == ["job_started", "step_progress", "job_completed", "job_released"] and by.get("step_progress", {}).get("n") == 2
          and by.get("job_started", {}).get("dispatch_ms") == 12.5
          and by.get("job_completed", {}).get("first_s", 0) - by.get("job_started", {}).get("first_s", 99) >= 1.0
          and all(tl[i]["first_s"] <= tl[i + 1]["first_s"] for i in range(len(tl) - 1)), json.dumps(tl)[:400])
    quot = A.decompose(rcpt) if rcpt else {}
    check("F4 attribute_e2e agrees with cpu_load on what is quotable: this receipt is, and the before/during means it prints are the stamp's",
          quot.get("step_times_quotable") is True and quot.get("cpu_before_during_pct") == [before.get("mean_pct"), during.get("mean_pct")],
          f"{quot.get('step_times_quotable')} / {quot.get('cpu_before_during_pct')}")
    check("F5 the console says what was measured (CPU load line with the before and during means)",
          "CPU load (whole machine): before dispatch" in happy["stdout"] and "during the job" in happy["stdout"],
          [ln for ln in happy["stdout"].splitlines() if "CPU load" in ln][:1].__repr__())

    class Unreadable(real_sampler):
        def __init__(self):
            super().__init__(reader=ScriptedReader(fail_after=0), track_processes=False)

    sick = drive(lambda: Unreadable(), "cpu_probe_sick")
    sst = (((sick["receipt"] or {}).get("conditions") or {}).get("cpu_load")) or {}
    check("F6 a sampler whose reader fails leaves the run as it was (same exit code, a receipt, the timeline still there), the stamp "
          "carries the error, cpu_load.recorded() and attribute_e2e both say not quotable, and the console says NOT RECORDED",
          sick["raised"] is None and sick["rc"] == rc_ok and sick["receipt"] is not None and "error" in sst and not C.recorded(sst)
          and A.decompose(sick["receipt"])["step_times_quotable"] is False and bool(sick["receipt"].get("timeline"))
          and "CPU load: NOT RECORDED" in sick["stdout"], sick["raised"] or f"rc {sick['rc']} vs {rc_ok}; {sst.get('error')}")

    class StopFails(real_sampler):
        def stop(self):
            super().stop()
            raise RuntimeError("stop blew up")

    broke = drive(lambda: StopFails(), "cpu_probe_stopfail")
    bst = (((broke["receipt"] or {}).get("conditions") or {}).get("cpu_load")) or {}
    check("F8 a sampler whose stop() raises leaves the run as it was and the receipt says so ('the sampler failed: RuntimeError: stop "
          "blew up'), not quotable", broke["raised"] is None and broke["rc"] == rc_ok and broke["receipt"] is not None
          and "stop blew up" in bst.get("error", "") and not C.recorded(bst) and bool(broke["receipt"].get("timeline")),
          broke["raised"] or f"rc {broke['rc']} vs {rc_ok}; {bst.get('error')}")

    def cannot_start():
        raise RuntimeError("no sampler today")

    nostart = drive(cannot_start, "cpu_probe_nostart")
    nst = (((nostart["receipt"] or {}).get("conditions") or {}).get("cpu_load")) or {}
    check("F7 a sampler that cannot even be created leaves the run as it was and the receipt says why ('the sampler did not start: "
          "RuntimeError: no sampler today'), not quotable, NOT RECORDED on the console",
          nostart["raised"] is None and nostart["rc"] == rc_ok and nostart["receipt"] is not None
          and "no sampler today" in nst.get("error", "") and nst.get("schema") == C.SCHEMA and not C.recorded(nst)
          and "CPU load: NOT RECORDED" in nostart["stdout"], nostart["raised"] or f"rc {nostart['rc']} vs {rc_ok}; {nst.get('error')}")


def group_g(opts) -> None:
    # ---- G. the real machine
    a1 = C.read_system_times()
    time.sleep(0.3)
    a2 = C.read_system_times()
    pct = C.load_pct(a1, a2)
    check("G1 GetSystemTimes: three integers, none going backwards, kernel (which includes idle) >= idle, and the load between two "
          "reads is a percentage", all(isinstance(x, int) for x in a1 + a2) and all(y >= x for x, y in zip(a1, a2)) and a1[1] >= a1[0]
          and (pct is None or 0.0 <= pct <= 100.0), f"{a1} -> {a2}: {pct} %")

    if opts.no_live:
        note("G2/G3 skipped", "--no-live: the burner and CLI checks were not run")
    else:
        try:
            import psutil  # noqa: F401
            have_psutil = True
        except ImportError:
            have_psutil = False
        burners = []
        try:
            live = C.CpuLoadSampler(interval_s=0.5, top=200).start()
            time.sleep(1.2)
            base_py = getattr(sys, "_base_executable", sys.executable)
            burners = [subprocess.Popen([base_py, "-c", "while True: pass"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                       for _ in range(2)]
            live.mark("during_job")
            time.sleep(2.5)
            live.mark("after_job")
            lst = live.stop()
        finally:
            for p in burners:
                with contextlib.suppress(Exception):
                    p.kill()
                    p.wait(timeout=10)
        ids = {p.pid for p in burners}
        if have_psutil:
            for p in burners:
                with contextlib.suppress(Exception):
                    for child in psutil.Process(p.pid).children(recursive=True):
                        ids.add(child.pid)
        lw = (lst.get("windows") or {}).get("during_job") or {}
        floor = 0.4 * len(burners) / max(1, lst.get("logical_cpus", 1)) * 100.0
        check("G2 two real burner processes: the machine-wide during-job mean is at least 40 % of what two busy cores add "
              f"({floor:.1f} %), and the stamp is recorded", C.recorded(lst) and (lw.get("mean_pct") or 0.0) >= floor,
              f"during mean {lw.get('mean_pct')} % over {lw.get('n')} samples, logical cpus {lst.get('logical_cpus')}")
        if have_psutil:
            top = (((lst.get("processes") or {}).get("windows") or {}).get("during_job") or {}).get("top", [])
            seen = {r["pid"]: r["cpu_pct"] for r in top if r["pid"] in ids}
            check("G3 the burners appear in the busiest-processes list of the window they ran in, at 25 % of a core or more for at "
                  "least one of them (a neighbour can slow them; it cannot hide them)", bool(seen) and max(seen.values()) >= 25.0,
                  f"burner pids {sorted(ids)} -> {seen}; window {((lst.get('processes') or {}).get('windows') or {}).get('during_job', {}).get('seconds')} s")
        else:
            note("G3 skipped", "psutil is not installed: no per-process figures to check")
        run = subprocess.run([sys.executable, str(TOOL), "--seconds", "1.5"], capture_output=True, text=True, timeout=60)
        cli = attempt(lambda: json.loads(run.stdout), {})
        check("G4 the CLI prints a recorded stamp for the next few seconds and exits 0", run.returncode == 0 and C.recorded(cli),
              f"exit {run.returncode}; {run.stderr.strip()[:200]}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--no-live", action="store_true")
    ap.add_argument("--no-receipt", action="store_true", help="print only (the mutation harness)")
    ap.add_argument("--groups", default="FG", help="which of the slow groups to run besides A-E: F (the runner against a fake gateway), G (the real machine); default FG")
    opts = ap.parse_args()
    started = time.time()
    tree = tree_state()
    print(f"judging: {tree['kind']} @ {tree['rev']} ({len(tree['dirty'])} dirty path(s) under tools/ops)")

    # ---- A. the arithmetic
    vectors = [((0, 0, 0), (100, 100, 0), 0.0, "all idle (kernel includes idle)"),
               ((0, 0, 0), (0, 0, 100), 100.0, "all user"),
               ((0, 0, 0), (50, 100, 0), 50.0, "half idle"),
               ((0, 0, 0), (25, 50, 50), 75.0, "25 idle of 100 (kernel 50 + user 50)"),
               ((10, 20, 30), (10, 20, 30), None, "no time elapsed"),
               ((0, 0, 0), (0, 0, 0), None, "zero readings"),
               ((0, 0, 0), (200, 100, 0), 0.0, "idle > total: clamped, never negative"),
               ((5_000_000_000_000, 6_000_000_000_000, 1_000_000_000_000),
                (5_000_000_000_700, 6_000_000_001_000, 1_000_000_000_000), 30.0, "64-bit magnitudes: 300 busy of 1000")]
    bad = []
    for prev, cur, want, what in vectors:
        got = attempt(lambda: C.load_pct(prev, cur), "raised")
        if got != want:
            bad.append(f"{what}: got {got}, want {want}")
    check("A1 load_pct on eight known vectors: idle 0, user-only 100, half idle 50, kernel-includes-idle 75, no elapsed time None, "
          "clamped at 0, 64-bit magnitudes", not bad, "; ".join(bad))
    rng, off = random.Random(2000), 0
    worst = 0.0
    for _ in range(2000):
        i0, u0 = rng.randrange(0, 10 ** 12), rng.randrange(0, 10 ** 12)
        k0 = i0 + rng.randrange(0, 10 ** 12)
        di, dw, du = rng.randrange(0, 10 ** 7), rng.randrange(0, 10 ** 7), rng.randrange(0, 10 ** 7)
        dk = di + dw                                       # kernel time includes idle
        got = C.load_pct((i0, k0, u0), (i0 + di, k0 + dk, u0 + du))
        want = None if dk + du <= 0 else 100.0 * (1.0 - di / (dk + du))
        if (got is None) != (want is None) or (got is not None and not (0.0 <= got <= 100.0)):
            off += 1
        elif got is not None:
            worst = max(worst, abs(got - want))
    check("A2 2000 seeded intervals: within [0, 100], None only for an empty interval, and equal (to the 0.1 it is rounded to) "
          "to 100 x (1 - idle / (kernel + user))", off == 0 and worst <= 0.0501, f"{off} out of range, worst error {worst:.4f}")
    check("A3 FILETIME composition: hi/lo words make a 64-bit value (no 32-bit truncation, no swapped words)",
          C._ft(C._FileTime(lo=0xFFFFFFFF, hi=1)) == 0x1FFFFFFFF and C._ft(C._FileTime(lo=5, hi=0)) == 5
          and C._ft(C._FileTime(lo=0, hi=3)) == 3 << 32)

    # ---- B. windows
    samples = [(t - 1.0, float(t), t * 10.0) for t in range(1, 11)]          # (from, to, pct): midpoints 0.5 .. 9.5
    marks = [(0.0, "before_dispatch"), (4.0, "during_job"), (9.0, "after_job")]
    win = C.summarise(samples, marks, 10.0)
    b, d, a = win["before_dispatch"], win["during_job"], win["after_job"]
    check("B1 a sample belongs to the window holding its midpoint: before = intervals ending 1-4 (mean 25), during = 5-9 (mean 70, "
          "min 50, max 90), after = 10 (100); seconds 4 / 5 / 1",
          (b["n"], b["mean_pct"], b["seconds"]) == (4, 25.0, 4.0)
          and (d["n"], d["mean_pct"], d["min_pct"], d["max_pct"], d["seconds"]) == (5, 70.0, 50.0, 90.0, 5.0)
          and (a["n"], a["mean_pct"], a["seconds"]) == (1, 100.0, 1.0), json.dumps(win))
    straddle = C.summarise([(3.5, 4.5, 80.0)], [(0.0, "x"), (4.0, "y")], 6.0)       # midpoint exactly on the mark: the later window
    check("B2 a sample whose midpoint is exactly on a mark belongs to the window that starts there",
          straddle["x"]["n"] == 0 and straddle["y"]["n"] == 1, json.dumps(straddle))
    shuffled = C.summarise(samples, list(reversed(marks)), 10.0)
    check("B3 marks given out of order give the same windows", shuffled == win)
    nones = attempt(lambda: C.summarise([(0.0, 1.0, None), (1.0, 2.0, 40.0), (2.0, 3.0, None)], [(0.0, "w")], 3.0)["w"], {"n": -1})
    empty = attempt(lambda: C.summarise([], [(0.0, "w")], 3.0)["w"], {"n": -1})
    check("B4 a sample with no reading is skipped, and a window with nothing in it has n 0 and a mean of None (not 0.0)",
          nones["n"] == 1 and nones["mean_pct"] == 40.0 and empty["n"] == 0 and empty["mean_pct"] is None
          and empty["max_pct"] is None and empty["min_pct"] is None, f"{nones} / {empty}")

    snaps = [
        (0.0, "before_dispatch", {(0, 0.0): ("System Idle Process", 0.0), (10, 1.0): ("busy.exe", 100.0),
                                  (11, 2.0): ("quiet.exe", 5.0), (12, 3.0): ("gone.exe", 7.0), (12, 3.5): ("old12.exe", 9.0)}),
        (4.0, "during_job", {(0, 0.0): ("System Idle Process", 60.0), (10, 1.0): ("busy.exe", 104.0), (11, 2.0): ("quiet.exe", 5.01),
                             (13, 4.0): ("new.exe", 2.0), (12, 9.0): ("reborn.exe", 3.0)}),
        (10.0, "after_job", {(10, 1.0): ("busy.exe", 104.6), (13, 4.0): ("new.exe", 2.0)}),
        (12.0, "end", {(10, 1.0): ("busy.exe", 106.6)}),
    ]
    pw = C.process_windows(snaps, top=5)
    first = pw.get("before_dispatch", {})
    names = [(r["name"], r["cpu_pct"]) for r in first.get("top", [])]
    check("B5 process_windows over 4 s: busy.exe used 4.0 s = 100 %, a process that started inside the window counts from zero "
          "(new.exe 2.0 s = 50 %), a PID reused by a different process is a new process (reborn.exe 3.0 s = 75 %, not 3 - 9), "
          "quiet.exe (0.25 %) is under the floor, gone.exe (exited) is not seen, pid 0 is never listed",
          names == [("busy.exe", 100.0), ("reborn.exe", 75.0), ("new.exe", 50.0)] and first.get("seconds") == 4.0
          and first.get("seen") == 5, json.dumps(first))
    dup = attempt(lambda: C.process_windows(snaps + [(12.0, "dup", {(10, 1.0): ("busy.exe", 999.0)})], top=5), {"raised": True})
    top1 = attempt(lambda: C.process_windows(snaps, top=1)["before_dispatch"]["top"], [])
    check("B6 one window per pair of sweeps, named by the first (the last sweep, 'end', names none); a window whose sweeps share a "
          "timestamp is dropped without dividing by zero; top-N truncates",
          list(pw) == ["before_dispatch", "during_job", "after_job"] and "raised" not in dup and dup.get("end") is None
          and len(top1) == 1 and pw["during_job"]["top"][0] == {"pid": 10, "name": "busy.exe", "cpu_pct": round(100 * 0.6 / 6.0, 1)},
          json.dumps(pw["during_job"]))

    # ---- C. recorded()
    hollow = {"the schema alone": {"schema": C.SCHEMA},
              "the pre-Z-200 fixture shape": {"schema": C.SCHEMA, "baseline": {"mean_pct": 4.0}},
              "an error stamp": stamp_of(error="cannot read the machine's CPU times"),
              "no during-job window": {"schema": C.SCHEMA, "windows": {"before_dispatch": {"n": 3, "mean_pct": 4.0}}},
              "no before-dispatch window": {"schema": C.SCHEMA, "windows": {"during_job": {"n": 30, "mean_pct": 21.5}}},
              "a window with no samples": {"schema": C.SCHEMA, "windows": {"before_dispatch": {"n": 0, "mean_pct": 4.0},
                                                                            "during_job": {"n": 30, "mean_pct": 21.5}}},
              "a mean of None": {"schema": C.SCHEMA, "windows": {"before_dispatch": {"n": 3, "mean_pct": None},
                                                                  "during_job": {"n": 30, "mean_pct": 21.5}}},
              "a text mean": {"schema": C.SCHEMA, "windows": {"before_dispatch": {"n": 3, "mean_pct": "4"},
                                                               "during_job": {"n": 30, "mean_pct": 21.5}}},
              "a boolean mean": {"schema": C.SCHEMA, "windows": {"before_dispatch": {"n": 3, "mean_pct": True},
                                                                  "during_job": {"n": 30, "mean_pct": 21.5}}},
              "the wrong schema": stamp_of(schema="something.else/1"),
              "windows that are not an object": {"schema": C.SCHEMA, "windows": [1, 2]},
              "None": None, "a number": 12.5, "a list": [stamp_of()], "a string": "cpu_load"}
    leaked = [name for name, stamp in hollow.items() if attempt(lambda: C.recorded(stamp), "raised") is not False]
    check("C1 recorded(): fifteen hollow shapes are refused (schema alone, the old fixture, an error stamp, a missing window, "
          "an empty window, None / text / boolean means, the wrong schema, not-an-object windows, None, a number, a list, a string) "
          "and none raises", not leaked, f"accepted by mistake: {leaked}")
    check("C2 recorded(): a stamp with a mean in both the before-dispatch and the during-job window passes (and a zero mean is a mean)",
          C.recorded(stamp_of()) is True and C.recorded(stamp_of(before=0.0, during=0.0)) is True)

    # ---- D. the sampler on scripted readers
    rd = ScriptedReader(busy=True)
    s = C.CpuLoadSampler(interval_s=0.05, reader=rd, track_processes=False).start()
    time.sleep(0.5)
    rd.busy = False
    s.mark("during_job")
    time.sleep(0.5)
    s.mark("after_job")
    time.sleep(0.15)
    st = s.stop()
    w = st["windows"]
    check("D1 busy then idle is read as busy then idle: before-dispatch reads 100 % at its peak, during-job 0 % at its trough, means "
          "above 80 and below 20, at least 4 samples each, three windows, recorded",
          set(w) == {"before_dispatch", "during_job", "after_job"} and w["before_dispatch"]["n"] >= 4 and w["during_job"]["n"] >= 4
          and w["before_dispatch"]["max_pct"] == 100.0 and w["during_job"]["min_pct"] == 0.0
          and w["before_dispatch"]["mean_pct"] > 80.0 and w["during_job"]["mean_pct"] < 20.0 and C.recorded(st) and "error" not in st,
          json.dumps({k: (v["n"], v["mean_pct"]) for k, v in w.items()}))
    check("D2 the stamp says what it is: schema, source, logical CPU count, interval, a sample count that matches the windows, plain JSON "
          "(no NaN)", st["schema"] == C.SCHEMA and st["source"] in ("GetSystemTimes", "psutil") and st["logical_cpus"] >= 1
          and st["interval_s"] == 0.05 and st["samples"] >= sum(v["n"] for v in w.values())
          and holds(lambda: json.loads(json.dumps(st, allow_nan=False)) == st)[0], f"samples {st['samples']}")

    t = time.time()
    dead = C.CpuLoadSampler(interval_s=0.05, reader=ScriptedReader(fail_after=0), track_processes=False).start()
    time.sleep(0.3)
    dead.mark("during_job")
    st = dead.stop()
    check("D3 a reader that fails at once gives an error stamp (naming the failure), no samples, not recorded, and no hang",
          "cannot read" in st.get("error", "") and "scripted failure" in st["error"] and st["samples"] == 0 and not C.recorded(st)
          and time.time() - t < 3.0, st.get("error", "no error"))
    later = C.CpuLoadSampler(interval_s=0.05, reader=ScriptedReader(fail_after=4), track_processes=False).start()
    time.sleep(0.2)
    later.mark("during_job")
    time.sleep(0.3)
    st = later.stop()
    check("D4 a reader that dies mid-run keeps the samples it took, says it became unreadable, and the stamp is NOT recorded "
          "(a partial window is not a measurement)", "unreadable" in st.get("error", "") and 1 <= st["samples"] <= 4
          and not C.recorded(st), f"samples {st['samples']}, error {st.get('error')}")

    t = time.time()
    brief = C.CpuLoadSampler(interval_s=1.0, reader=ScriptedReader(), track_processes=False).start()
    st = brief.stop()
    check("D5 a run shorter than one interval says so (no sample was taken), is not recorded, and stop() does not wait out the interval",
          "no sample" in st.get("error", "") and not C.recorded(st) and time.time() - t < 1.0,
          f"{time.time() - t:.2f} s, {st.get('error')}")

    t = time.time()
    slow = C.CpuLoadSampler(interval_s=5.0, reader=ScriptedReader(), track_processes=False).start()
    time.sleep(0.2)
    alive_daemon = [th.daemon for th in threading.enumerate() if th.name == "cpu-load-sampler" and th.is_alive()]
    slow.stop()
    gone = not any(th.name == "cpu-load-sampler" and th.is_alive() for th in threading.enumerate())
    check("D6 the sampler thread is a daemon while it runs (a crashed run cannot hang at exit); stop() on a 5 s interval returns "
          "within 2 s and the thread is gone", alive_daemon == [True] and gone and time.time() - t < 2.0,
          f"daemon flags {alive_daemon}, gone {gone}, {time.time() - t:.2f} s")

    once = {"n": 0}

    def counting_sweeper():
        once["n"] += 1
        return {(1, 1.0): ("a.exe", 1.0 * once["n"])}

    s2 = C.CpuLoadSampler(interval_s=0.05, reader=ScriptedReader(), track_processes=True, sweeper=counting_sweeper).start()
    time.sleep(0.25)
    first_stop = s2.stop()
    time.sleep(0.12)
    second_stop = s2.stop()
    check("D7 stop() twice returns the very same stamp and sweeps the processes once for the end (two sweeps in all, start and end): "
          "no second 'end' sweep, no spurious window, no moved end time", first_stop == second_stop and once["n"] == 2
          and list((first_stop.get("processes") or {}).get("windows", {})) == ["before_dispatch"],
          f"{once['n']} sweeps; windows {list((second_stop.get('processes') or {}).get('windows', {}))}")

    calls = {"n": 0}

    def burner_sweeper():
        calls["n"] += 1
        return {(100, 1.0): ("burner.exe", 10.0 * calls["n"]), (0, 0.0): ("System Idle Process", 1e6 * calls["n"])}

    s3 = C.CpuLoadSampler(interval_s=0.05, reader=ScriptedReader(), track_processes=True, sweeper=burner_sweeper).start()
    time.sleep(0.25)
    s3.mark("during_job")
    time.sleep(0.25)
    s3.mark("after_job")
    time.sleep(0.1)
    st = s3.stop()
    pwin = (st.get("processes") or {}).get("windows", {})
    check("D8 per-window processes ride the stamp: a sweep at start, at each mark and at stop (four sweeps, three windows named "
          "before_dispatch / during_job / after_job), burner.exe on top of each, the idle process listed in none",
          calls["n"] == 4 and list(pwin) == ["before_dispatch", "during_job", "after_job"]
          and all(v["top"] and v["top"][0]["name"] == "burner.exe" and all(r["pid"] != 0 for r in v["top"]) for v in pwin.values()),
          f"sweeps {calls['n']}, windows {list(pwin)}")

    tries = {"n": 0}

    def failing_sweeper():
        tries["n"] += 1
        raise RuntimeError("psutil is not installed")

    def with_failing_sweeper() -> dict:
        s4 = C.CpuLoadSampler(interval_s=0.05, reader=ScriptedReader(), track_processes=True, sweeper=failing_sweeper).start()
        time.sleep(0.2)
        s4.mark("during_job")
        time.sleep(0.2)
        return s4.stop()

    st = attempt(with_failing_sweeper, {"error": "the sampler raised instead of carrying on"})
    check("D9 a sweeper that fails costs the stamp its process figures only: a note says why, the machine-wide windows stand and the "
          "stamp is still recorded, and the failure is not retried on every mark (one attempt for start, mark and stop together)",
          "psutil is not installed" in (st.get("processes") or {}).get("note", "") and "windows" not in (st.get("processes") or {})
          and C.recorded(st) and "error" not in st and tries["n"] == 1,
          f"{tries['n']} attempt(s); {json.dumps(st.get('processes') or st.get('error'))}")

    # ---- E. event_timeline
    evs = [{"event": "job_started", "job_id": "J", "_t": 100.5, "dispatch_ms": 12.5},
           {"event": "step_progress", "job_id": "J", "status": "loading", "phase": "text", "_t": 101.0},
           {"event": "step_progress", "job_id": "J", "status": "denoising", "phase": "base", "_t": 103.0},
           {"event": "step_progress", "job_id": "J", "status": "denoising", "phase": "base", "_t": 104.25},
           {"event": "step_progress", "job_id": "J", "status": "denoising", "phase": "base", "_t": 105.5},
           {"event": "vram", "job_id": "J", "_t": 102.0, "dispatch_ms": 99.0},
           {"event": "job_completed", "job_id": "J", "_t": 106.12345},
           {"event": "job_released", "job_id": "J", "_t": 106.5},
           {"event": "job_started", "job_id": "OTHER", "_t": 100.1, "dispatch_ms": 1.0},
           {"event": "driver_ws_error", "_t": 100.2},
           {"event": "step_progress", "job_id": "J"},
           {"event": "step_progress", "job_id": "J", "_t": "x"},
           {"event": "step_progress", "job_id": "J", "_t": True}]
    rows = attempt(lambda: R.event_timeline(evs, "J", 100.0), [])
    got = [(r["event"], r.get("status"), r.get("phase"), r["first_s"], r["last_s"], r["n"]) for r in rows]
    want = [("job_started", None, None, 0.5, 0.5, 1), ("step_progress", "loading", "text", 1.0, 1.0, 1), ("vram", None, None, 2.0, 2.0, 1),
            ("step_progress", "denoising", "base", 3.0, 5.5, 3), ("job_completed", None, None, 6.123, 6.123, 1),
            ("job_released", None, None, 6.5, 6.5, 1)]
    check("E1 event_timeline: one row per (event, status, phase) in order of first appearance, offsets from the POST in seconds "
          "(three decimals), first/last/n; another job's events, events with no job, no _t, a text _t and a boolean _t are skipped",
          got == want, f"got {got}")
    check("E2 dispatch_ms rides job_started only (not other events that happen to carry the key), and absent fields are dropped "
          "from the row rather than written as null",
          rows and rows[0].get("dispatch_ms") == 12.5 and all("dispatch_ms" not in r for r in rows[1:])
          and all(None not in r.values() for r in rows) and "status" not in rows[0] and "phase" not in rows[2])
    check("E3 an empty event list, or a job with no events, gives an empty timeline without raising",
          R.event_timeline([], "J", 0.0) == [] and R.event_timeline(evs, "NOBODY", 100.0) == [])

    # E4 (Z-434): the worker's job_started stamps ride on that row and on no other
    ev4 = [{"event": "job_started", "job_id": "J", "_t": 10.5, "dispatch_ms": 3.0, "attention_resolved": "sdpa", "memory_profile": 4,
            "settings_applied": {"attention": "sdpa"}},
           {"event": "step_progress", "job_id": "J", "_t": 11.0, "status": "denoising", "attention_resolved": "flash", "memory_profile": 4},
           {"event": "job_started", "job_id": "OTHER", "_t": 10.1, "attention_resolved": "veda", "memory_profile": 2},
           {"event": "job_completed", "job_id": "J", "_t": 12.0, "memory_profile": 4}]
    rows4 = attempt(lambda: R.event_timeline(ev4, "J", 10.0), [])
    started4 = rows4[0] if rows4 else {}
    check("E4 job_started keeps the worker's attention_resolved, memory_profile and settings_applied (the receipt's own copy of what ran); no other event's row "
          "carries them, another job's stamps are not read, and an absent stamp is dropped rather than written as null",
          started4.get("attention_resolved") == "sdpa" and started4.get("memory_profile") == 4
          and started4.get("settings_applied") == {"attention": "sdpa"} and started4.get("dispatch_ms") == 3.0
          and all(k not in r for r in rows4[1:] for k in ("attention_resolved", "memory_profile", "settings_applied"))
          and all(k not in R.event_timeline([{"event": "job_started", "job_id": "J", "_t": 1.0}], "J", 0.0)[0]
                  for k in ("attention_resolved", "memory_profile", "settings_applied")),
          f"got {rows4}")

    groups = set(opts.groups.upper())
    if "F" in groups:
        group_f()
    if "G" in groups:
        group_g(opts)

    failed = [r for r in RESULTS if not r["pass"]]
    out = "(no receipt: --no-receipt)"
    if not opts.no_receipt:
        stamp_name = time.strftime("%Y%m%d-%H%M%S")
        RECEIPTS.mkdir(parents=True, exist_ok=True)
        out = RECEIPTS / f"{stamp_name}_cpu_load_probe.json"
        out.write_text(json.dumps({"probe": "probe_cpu_load.py", "task": "Z-200 (CPU-load + event-timeline stamps on receipts)", "tree": tree,
                                   "groups": "ABCDE" + opts.groups.upper(), "no_live": opts.no_live,
                                   "seconds": round(time.time() - started, 1), "passed": len(RESULTS) - len(failed),
                                   "failed": len(failed), "results": RESULTS, "notes": NOTES}, indent=2), encoding="utf-8")
    print(f"\n{len(RESULTS) - len(failed)} passed, {len(failed)} failed, {len(NOTES)} notes ({time.time() - started:.1f}s) -> {out}")
    for entry in failed:
        print(f"  FAIL {entry['check']} - {entry['detail']}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

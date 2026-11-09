"""CPU-only probe: the runtime guard reads the native core's shared GPU memory (Z-298).

On a hybrid job the native core holds the memory and the engine worker holds almost none, so a guard that judges only the worker's own process cannot see
rule 4 broken: in the Z-251 c1 session of 14:09 the core read 2,869 MB of OS shared memory, the worker read 0.0 and no vram_violation was raised. The
guard now judges the core's pid by the cell judge's own formula and cancels the job on two successive counter queries over 0.0:

    core excess = core process shared GPU memory - 80 MB staging bound (a contract bound, Z-268, not a measurement) - 256 MiB floor       (never negative)

    python tools/ops/probe_core_guard.py [--no-receipt]

Any Python 3.12 will do: no GPU, no torch, no gateway, no PowerShell counter query, no sleeping. It writes outputs/receipts/<stamp>_z298_core_guard_<pass|fail>.json
(every check with its verdict; --no-receipt skips it) and exits 1 on any failure. Four layers, and each ruler must go RED on the mutants named
for it (a ruler that reads green on its own mutants is not measuring anything):

  A  the guard    shared_accounting.CoreGuard judged against the core_vram timelines of the two Z-251 c1 receipts (10:26 clean, 93.7 MB peak shared; 14:09
                  spilling, 2,869.4 MB), the stale / absent / earlier-job / restarted-core / one-query-on-many-ticks cases, and the exact bar (336 MB reads 0.0,
                  337 MB reads 1.0)
  B  the bound    the 80 MB read back from the HIP header (4 staging slots of 16 MiB and one slot in flight) and from the two judges that keep a copy
                  (native/tools/gateway_session/cell_check.py, tools/ops/soak.py), and the cell judge's own function run against core_excess_mb
  C  the monitor  the worker's own EngineWorker._vram_monitor, _relay_emit and _core_probe_loop run for scripted 1 Hz ticks against a stub rocm_pacing (the real
                  one imports torch): the same two timelines through the whole path, a legacy route that must stay unjudged, the worker's own spill and the
                  card's cap reasons unchanged, and the vram_violation naming the process
  D  the wiring   teardown clears the guard, the query stamp is written on success only, the stamp still queries by default, the gateway's import closure stays
                  torch-free, and ZETHUS_SHARED_ALLOWANCE_MB does not reach the core's formula

The replay model: a timeline row is the probe thread's cached reading from half a second after its time stamp on, and the monitor judges the newest cached reading
on every whole second. The receipts' rows are 5 s apart and the real probe thread queries about every 3 s (rocm_pacing.CORE_MIN_QUERY_INTERVAL_S), so the cancel
times below are the slow side of what a live job would see.
"""
from __future__ import annotations

import ast
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import traceback
import types
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
SCRATCH = ROOT / "Temp" / "probe_core_guard"
SCRATCH.mkdir(parents=True, exist_ok=True)
os.environ["LOCALAPPDATA"] = str(SCRATCH)       # worker.py makes its hardware-lock directory under it when imported: the scratch drive, never the system drive
sys.path.insert(0, str(BACKEND))

from app import config  # noqa: E402
from app.engine import shared_accounting as acct  # noqa: E402

try:
    import app.engine as engine_pkg  # noqa: E402
    from app.engine import worker as worker_mod  # noqa: E402  (stdlib + config + engine_bridge at import: the gateway imports it too)
    WORKER_IMPORT_ERROR = None
except Exception:  # noqa: BLE001
    engine_pkg = worker_mod = None
    WORKER_IMPORT_ERROR = traceback.format_exc(limit=3)[-600:]

passes = 0
failures = 0
results = []


def check(label: str, ok: bool, detail: str = "") -> None:
    global passes, failures
    passes += 1 if ok else 0
    failures += 0 if ok else 1
    results.append({"check": label, "ok": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f"  -- {detail}" if detail else ""))


def read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def grab(pattern: str, text: str, cast=float):
    found = re.search(pattern, text, re.M)
    return cast(found.group(1)) if found else None


def attempt(fn, *args):
    """(result, None), or (None, the end of the traceback): a slip in this harness is one FAIL line, not a crash that hides the other layers."""
    try:
        return fn(*args), None
    except Exception:  # noqa: BLE001
        return None, traceback.format_exc(limit=5)[-700:]


@contextmanager
def patched(obj, name, value):
    old = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, old)


# ---- the two Z-251 c1 receipts' core_vram.timeline: (seconds since the job began, the core process's shared GPU memory in MB) --------------------------------
CLEAN_PID = 23488       # outputs/receipts/20261101-102633_z251_judged_c1_pass.json: peak shared 93.7 MB
CLEAN = [(3.1, 0.0), (7.6, 0.0), (12.7, 0.0), (17.7, 0.0), (22.7, 0.0), (27.8, 0.0), (32.9, 0.0), (37.9, 8.2), (43.0, 8.2), (47.5, 93.7), (52.6, 93.7),
         (57.6, 93.7), (62.7, 93.7), (67.8, 93.7), (72.8, 93.7), (78.0, 93.7)]
SPILL_PID = 14740       # outputs/receipts/20261101-140920_z251_rerun_1357_c1_pass.json: peak shared 2,869.4 MB
SPILL = [(3.1, 0.0), (7.7, 0.0), (12.8, 0.0), (18.0, 0.0), (22.7, 0.0), (27.8, 32.4), (32.9, 51.1), (37.9, 129.7), (42.9, 125.7), (47.5, 125.7), (52.7, 1597.7),
         (57.7, 2101.7), (62.7, 2024.9), (67.8, 2024.9), (72.9, 2024.9), (78.0, 2869.4), (83.0, 2313.1)]

VISIBLE_AFTER_S = 0.5                           # a row is the probe thread's cached reading from half a second after its time stamp on
MAX_AGE_S = config.VRAM_CORE_READING_MAX_AGE_S


def provenance(file_name: str, rows) -> None:
    """The embedded rows are copied from the receipt; where the receipt is on this checkout, say so and compare."""
    path = ROOT / "outputs" / "receipts" / file_name
    if not path.is_file():
        print(f"[skip] {file_name} is not on this checkout; the embedded rows stand (copied from its core_vram.timeline)")
        return
    try:
        timeline = json.loads(path.read_text(encoding="utf-8"))["core_vram"]["timeline"]
        on_disk = [(float(row["t"]), float(row["shared_mb"])) for row in timeline]
    except Exception as exc:  # noqa: BLE001
        check(f"{file_name} reads", False, repr(exc))
        return
    check(f"the embedded timeline is the receipt's own ({file_name})", on_disk == [(float(t), float(s)) for t, s in rows])


def reading_at(rows, pid, now):
    """The newest cached reading the monitor holds at `now`: the last row whose time stamp is at least VISIBLE_AFTER_S behind it (None before the first)."""
    newest = None
    for index, (taken_at, shared_mb) in enumerate(rows):
        if taken_at + VISIBLE_AFTER_S <= now:
            newest = {"pid": pid, "shared_mb": shared_mb, "dedicated_mb": 0.0, "taken_at": taken_at, "seq": index + 1}
    return newest


def replay(make_guard, rows, pid, ticks=None, armed_at=0.0):
    """One job judged on every whole second after it was armed: [(now, verdict)]."""
    guard = make_guard(armed_at)
    out = []
    for k in range(ticks if ticks is not None else int(rows[-1][0]) + 3):
        now = armed_at + k + 1.0
        out.append((now, guard.judge(reading_at(rows, pid, now), now)))
    return out


def first(verdicts, predicate):
    for now, verdict in verdicts:
        if predicate(verdict):
            return now, verdict
    return None


# ---- layer A: the guard ------------------------------------------------------------------------------------------------------------------------------------
def guard_ruler(make_guard) -> dict:
    """Every property the guard must hold, as {name: bool}. `make_guard(started_at)` builds one job's guard."""
    got = {}

    def reading(shared, seq, taken, pid=7):
        return {"pid": pid, "shared_mb": shared, "dedicated_mb": 1.0, "taken_at": taken, "seq": seq}

    clean = replay(make_guard, CLEAN, CLEAN_PID)
    got["the clean 10:26 core (93.7 MB peak shared) is never cancelled"] = not any(v["breach"] for _, v in clean)
    got["... and it is read: clean from its first reading on, not skipped"] = (any(v["state"] == "clean" for _, v in clean)
                                                                             and all(v["state"] in ("awaiting", "clean") for _, v in clean))

    spill = replay(make_guard, SPILL, SPILL_PID)
    hit = first(spill, lambda v: v["breach"])
    got["the spilling 14:09 core (2,869.4 MB peak shared) is cancelled"] = hit is not None
    got["... on the second reading over the bar (the 57.7 s row, seen at 59 s: 24 s before that job's end)"] = hit is not None and hit[0] == 59.0
    got["... with the excess the cell judge's formula reads on that row (2,101.7 - 80 - 256 = 1,765.7)"] = hit is not None and abs(hit[1]["excess_mb"] - 1765.7) < 1e-6
    got["... and a reason that names the core's pid, the excess and the formula"] = (
        hit is not None and "native core (pid 14740)" in hit[1]["reason"] and "1765.7 MB (limit 0.0 MB)" in hit[1]["reason"]
        and "80 MB staging bound" in hit[1]["reason"] and "256 MB floor" in hit[1]["reason"])
    over = first(spill, lambda v: v["state"] == "over")
    got["the first reading over the bar (the 52.7 s row, seen at 54 s) is one sample and cancels nothing"] = (
        over is not None and over[0] == 54.0 and over[1]["streak"] == 1 and not over[1]["breach"])
    later = [v for now, v in spill if now >= 59.0]
    got["... and the cancel holds while the readings stay over (every later tick is a breach)"] = bool(later) and all(v["breach"] for v in later)

    g = make_guard(0.0)
    v1 = g.judge(reading(2000.0, 1, 10.0), 10.5)
    v2 = g.judge(reading(2000.0, 1, 10.0), 10.5 + MAX_AGE_S + 5.0)
    v3 = g.judge(reading(0.0, 2, 12.0), 12.0 + MAX_AGE_S + 5.0)
    v4 = g.judge(reading(2000.0, 3, 30.0), 30.5)
    got["a reading older than the age bound is `unmeasured`: neither clean nor over, and it cancels nothing"] = (
        v1["state"] == "over" and v2["state"] == "unmeasured" and v2["excess_mb"] is None and not v2["breach"])
    got["... a stale spell neither adds to the count nor clears it (the next fresh reading over the bar is the second)"] = (
        v3["state"] == "unmeasured" and v3["streak"] == 1 and v4["breach"] and v4["streak"] == 2)

    g = make_guard(0.0)
    held = reading(2000.0, 1, 5.0)
    seen = [g.judge(held, 6.0 + i) for i in range(4)]
    got["one query seen on four ticks is one sample, not four"] = all(v["streak"] == 1 and not v["breach"] for v in seen)

    g = make_guard(0.0)
    a = g.judge(reading(2000.0, 1, 5.0), 6.0)
    b = g.judge(reading(0.0, 2, 10.0), 11.0)
    c = g.judge(reading(2000.0, 3, 15.0), 16.0)
    got["a clean query between two over queries starts the count again"] = (
        a["state"] == "over" and b["state"] == "clean" and c["state"] == "over" and c["streak"] == 1 and not c["breach"])

    g = make_guard(0.0)
    g.judge(reading(2000.0, 1, 5.0, pid=7), 6.0)
    d = g.judge(reading(2000.0, 2, 10.0, pid=8), 11.0)
    got["a restarted core (another pid) starts the count again"] = d["state"] == "over" and d["streak"] == 1 and not d["breach"]

    leftover = replay(make_guard, [(99.0, 2800.0), (105.0, 2800.0)], 7, ticks=12, armed_at=100.0)
    got["a reading taken before the job began (the earlier job's last, still young) is never counted"] = (
        leftover[0][1]["state"] == "awaiting" and not any(v["breach"] for _, v in leftover) and first(leftover, lambda v: v["state"] == "over") is not None)

    def after_two(shared):
        guard = make_guard(0.0)
        out = None
        for i in range(2):
            out = guard.judge(reading(shared, i + 1, 5.0 + 5.0 * i), 6.0 + 5.0 * i)
        return out

    at_bar, past_bar = after_two(336.0), after_two(337.0)
    got["exactly at the bar (80 + 256 MB) reads 0.0 and passes"] = at_bar["state"] == "clean" and at_bar["excess_mb"] == 0.0
    got["one MB over the bar (337 MB) is cancelled on the second reading, with excess 1.0"] = past_bar["breach"] and abs(past_bar["excess_mb"] - 1.0) < 1e-9

    figures = [make_guard(0.0).judge(reading(figure, 1, 5.0), 6.0)["state"] for figure in (None, float("nan"), float("inf"), True, "2000")]
    got["a figure that is not a finite number is `unmeasured`, never clean"] = figures == ["unmeasured"] * 5

    nothing = replay(make_guard, [], 7, ticks=14)
    got["no reading at all: awaiting for the age bound, then unmeasured, never a cancel"] = (
        all(v["state"] == "awaiting" for now, v in nothing if now <= MAX_AGE_S) and all(v["state"] == "unmeasured" for now, v in nothing if now > MAX_AGE_S)
        and not any(v["breach"] for _, v in nothing))
    return got


# The guard that waits for the core (await_core, what the worker arms): the clock for the first reading is the core's first event of the job and not the arm. The
# AMD session record 20261105-212312 (c1, a cold first picture): the gateway's encode filled the first 9 s, the core's first event came at 9.0 s and its first
# reading at 11 s, and the verdicts read awaiting x9, unmeasured x1, clean x38 - the one `unmeasured` being the arm's clock running out on a core that was not yet
# on the card. A job whose encode takes a little longer would have read unmeasured on several ticks.
def await_core_ruler(make_guard) -> dict:
    """Every property of a guard made with await_core, as {name: bool}. `make_guard(started_at)` builds one job's guard; the ruler tells it the core is engaged
    (core_engaged) at the times named below and judges it on every whole second, with the replay model's readings."""
    got = {}

    def run(engaged_at, rows, ticks, pid=7, again=()):
        guard = make_guard(0.0)
        out = []
        for k in range(ticks):
            now = k + 1.0
            for t in sorted(((engaged_at,) if engaged_at is not None else ()) + tuple(again)):
                if t <= now and t > now - 1.0:
                    guard.core_engaged(t)
            out.append((now, guard.judge(reading_at(rows, pid, now), now)))
        return out

    # a cold first picture: the encode takes 12 s, the core's first event comes at 12 s and its first reading at 14.5 s (a core that is read every 5 s from there)
    cold_rows = [(14.5, 0.0), (19.5, 0.0), (24.5, 0.0), (29.5, 0.0)]
    cold = run(12.0, cold_rows, 33)
    states = [v["state"] for _, v in cold]
    got["a job whose core joins at 12 s (a cold picture encode) and is first read at 14.5 s is awaiting, then clean: not unmeasured on any tick"] = (
        "unmeasured" not in states and states[:14] == ["awaiting"] * 14 and states[14:15] == ["clean"] and set(states[14:]) == {"clean"}
        and not any(v["breach"] for _, v in cold))
    got["... and the same job read by a guard whose clock is its start would have been `unmeasured` from 11 s to its first reading (the record's one verdict, longer)"] = (
        [v["state"] for _, v in replay(lambda t: acct.CoreGuard(t), cold_rows, 7, ticks=33)][10:14] == ["unmeasured"] * 4)

    silent = run(None, [], 60)
    got["a core that has sent nothing of this job is awaiting however long the job has been armed (the gateway is still encoding): never unmeasured, never a cancel"] = (
        all(v["state"] == "awaiting" for _, v in silent) and not any(v["breach"] for _, v in silent))

    unread = run(3.0, [], 30)
    got["a core that joined at 3 s and is never read: awaiting for the age bound counted from 3 s (to 13 s), then unmeasured, never a cancel"] = (
        all(v["state"] == "awaiting" for now, v in unread if now <= 3.0 + MAX_AGE_S) and all(v["state"] == "unmeasured" for now, v in unread if now > 3.0 + MAX_AGE_S)
        and not any(v["breach"] for _, v in unread))

    again = run(3.0, [], 30, again=(8.0, 20.0))
    got["only the first event counts: later events of the core do not restart the clock (a core never read is unmeasured from 13 s on, not later)"] = (
        all(v["state"] == "unmeasured" for now, v in again if now > 3.0 + MAX_AGE_S))

    early_read = make_guard(0.0)
    early = early_read.judge({"pid": 7, "shared_mb": 2000.0, "dedicated_mb": 1.0, "taken_at": 5.0, "seq": 1}, 6.0)
    got["a reading of this job taken before the core was seen is judged as any other (the wait masks no reading): 2,000 MB over the bar reads `over`"] = (
        early["state"] == "over" and early["excess_mb"] is not None and early["excess_mb"] > 0.0)

    spill = run(2.0, SPILL, 86)
    hit = first(spill, lambda v: v["breach"])
    got["the spilling 14:09 core, joined at 2 s, is still cancelled on the second reading over the bar (59 s)"] = hit is not None and hit[0] == 59.0

    bad = make_guard(0.0)
    for junk in (None, float("nan"), float("inf"), True, "3"):
        bad.core_engaged(junk)
    verdict = bad.judge(None, 50.0)
    got["a time that is not a finite number does not engage the guard: it is still awaiting a core that has not been seen, 50 s into the job"] = (
        verdict["state"] == "awaiting" and bad.engaged_at is None)

    early_clock = make_guard(100.0)
    early_clock.core_engaged(90.0)
    got["a time before the guard's own start is held to the start (the core cannot have joined a job before it was armed)"] = early_clock.engaged_at == 100.0
    return got


# The evicted-VRAM guard (a Linux AMD host, docs/AMD_LINUX_CELL.md section 4): the readings carry amdgpu's evicted figure for the core's pid, judged against 0.0 with
# no staging bound and no floor. The same replay model as above; the rows are (seconds since the job began, the core's evicted VRAM in MiB).
EVICTED_PID = 4242
EVICTED_CLEAN = [(3.0, 0.0), (7.5, 0.0), (12.5, 0.0), (17.5, 0.0), (22.5, 0.0), (27.5, 0.0), (32.5, 0.0), (37.5, 0.0)]
EVICTED_SPILL = [(3.0, 0.0), (7.5, 0.0), (12.5, 0.0), (17.5, 0.0), (22.5, 0.5), (27.5, 0.5), (32.5, 0.0), (37.5, 0.0)]    # half a MiB, on two queries, and gone


def evicted_guard_ruler(make_guard) -> dict:
    """Every property the evicted-VRAM guard must hold, as {name: bool}. `make_guard(started_at)` builds one job's guard, made for the evicted figure."""
    got = {}

    def reading(evicted, seq, taken, pid=7):
        return {"pid": pid, "shared_mb": evicted, "dedicated_mb": 1.0, "taken_at": taken, "seq": seq}

    clean = replay(make_guard, EVICTED_CLEAN, EVICTED_PID)
    got["a core whose evicted VRAM reads 0.0 on every query is never cancelled, and is read: clean from its first reading on"] = (
        not any(v["breach"] for _, v in clean) and any(v["state"] == "clean" for _, v in clean) and all(v["state"] in ("awaiting", "clean") for _, v in clean)
        and all(v["excess_mb"] in (None, 0.0) for _, v in clean))

    spill = replay(make_guard, EVICTED_SPILL, EVICTED_PID)
    over = first(spill, lambda v: v["state"] == "over")
    hit = first(spill, lambda v: v["breach"])
    got["half a MiB evicted on the first query is one sample over the bar and cancels nothing"] = (
        over is not None and over[0] == 23.0 and over[1]["streak"] == 1 and abs(over[1]["excess_mb"] - 0.5) < 1e-9 and not over[1]["breach"])
    got["... and on the second query it is cancelled: nothing is allowed in host memory, there is no bound or floor for 0.5 MiB to hide in"] = (
        hit is not None and hit[0] == 28.0 and hit[1]["streak"] == 2 and abs(hit[1]["excess_mb"] - 0.5) < 1e-9)

    g = make_guard(0.0)
    last = None
    for i in range(2):
        last = g.judge(reading(300.0, i + 1, 5.0 + 5.0 * i), 6.0 + 5.0 * i)
    got["300 MiB evicted is cancelled on the second query (the shared rule would let it sit under its 336 MB of staging bound and floor)"] = (
        last["breach"] and abs(last["excess_mb"] - 300.0) < 1e-9)
    reason = last["reason"] or ""
    got["... the reason names the core, the evicted figure and the limit, and none of the shared rule's words (staging bound, floor)"] = (
        "native core (pid 7)" in reason and "evicted VRAM: 300.0 MB (limit 0.0 MB)" in reason and "staging bound" not in reason and "floor" not in reason
        and "shared GPU memory" not in reason)
    got["... and the verdict says which figure it judged"] = last["figure"] == "evicted"

    g = make_guard(0.0)
    a = g.judge(reading(2.0, 1, 5.0), 6.0)
    b = g.judge(reading(0.0, 2, 10.0), 11.0)
    c = g.judge(reading(2.0, 3, 15.0), 16.0)
    got["a query reading 0.0 between two over queries starts the count again"] = a["state"] == "over" and b["state"] == "clean" and c["state"] == "over" and c["streak"] == 1 and not c["breach"]

    g = make_guard(0.0)
    held = reading(2.0, 1, 5.0)
    seen = [g.judge(held, 6.0 + i) for i in range(4)]
    got["one query seen on four ticks is one sample, not four"] = all(v["streak"] == 1 and not v["breach"] for v in seen)

    g = make_guard(0.0)
    v1 = g.judge(reading(2.0, 1, 10.0), 10.5)
    v2 = g.judge(reading(2.0, 1, 10.0), 10.5 + MAX_AGE_S + 5.0)
    got["a reading older than the age bound is `unmeasured`: neither clean nor over, and it cancels nothing"] = (
        v1["state"] == "over" and v2["state"] == "unmeasured" and v2["excess_mb"] is None and not v2["breach"])

    g = make_guard(0.0)
    unreadable = [g.judge(reading(figure, 1, 5.0), 6.0)["state"] for figure in (None, float("nan"), float("inf"), True, "2")]
    got["an evicted figure that is not a finite number (the kernel printed no such line) is `unmeasured`, never clean"] = unreadable == ["unmeasured"] * 5

    g = make_guard(0.0)
    g.judge(reading(2.0, 1, 5.0, pid=7), 6.0)
    d = g.judge(reading(2.0, 2, 10.0, pid=8), 11.0)
    got["a restarted core (another pid) starts the count again"] = d["state"] == "over" and d["streak"] == 1 and not d["breach"]

    leftover = replay(make_guard, [(99.0, 2.0), (105.0, 2.0)], 7, ticks=12, armed_at=100.0)
    got["a reading taken before the job began (the earlier job's last, still young) is never counted"] = (
        leftover[0][1]["state"] == "awaiting" and not any(v["breach"] for _, v in leftover) and first(leftover, lambda v: v["state"] == "over") is not None)

    nothing = replay(make_guard, [], 7, ticks=14)
    got["no reading at all: awaiting for the age bound, then unmeasured, never a cancel"] = (
        all(v["state"] == "awaiting" for now, v in nothing if now <= MAX_AGE_S) and all(v["state"] == "unmeasured" for now, v in nothing if now > MAX_AGE_S)
        and not any(v["breach"] for _, v in nothing))
    return got


class BlindGuard(acct.CoreGuard):
    """MUTANT: the core's figure is ignored, the guard reads clean whatever it is told (the worker-only guard of before Z-298)."""

    def judge(self, reading, now):
        return self._verdict(self.CLEAN, excess=0.0)


class TickCountingGuard(acct.CoreGuard):
    """MUTANT: a sample is a monitor tick and not a counter query."""

    def judge(self, reading, now):
        self._ticks = getattr(self, "_ticks", 0) + 1
        if isinstance(reading, dict):
            reading = {**reading, "seq": self._ticks}
        return super().judge(reading, now)


class SamePidGuard(acct.CoreGuard):
    """MUTANT: a restarted core carries the count over."""

    def judge(self, reading, now):
        if isinstance(reading, dict):
            reading = {**reading, "pid": 1}
        return super().judge(reading, now)


class CleanLeavesCountGuard(acct.CoreGuard):
    """MUTANT: a clean reading is swallowed - it is reported clean and never reaches the count, so a clean query between two over queries leaves the streak where it was
    (the guard's `streak + 1 if excess > 0.0 else 0` read as `else streak`). The ruler's "a clean query between two over queries starts the count again" must see it."""

    def judge(self, reading, now):
        if isinstance(reading, dict):
            taken = reading.get("taken_at")
            excess = acct.core_excess_mb(reading.get("shared_mb"), self.bound_mb, self.floor_mb)
            if (isinstance(taken, (int, float)) and not isinstance(taken, bool) and taken >= self.started_at
                    and excess == 0.0 and now - taken <= self.max_age_s):
                return self._verdict(self.CLEAN, age=max(0.0, now - taken), pid=reading.get("pid"), shared=reading.get("shared_mb"), excess=0.0)
        return super().judge(reading, now)


class StaleClearsCountGuard(acct.CoreGuard):
    """MUTANT: an `unmeasured` verdict (a reading older than the age bound) resets the count, so a stale spell between two over queries starts it again (the guard returns
    before the streak is touched, which is the whole of "a stale spell neither adds to the count nor clears it"). The ruler's stale-spell property must see it."""

    def judge(self, reading, now):
        verdict = super().judge(reading, now)
        if verdict["state"] == self.UNMEASURED:
            self.streak = 0
            verdict = {**verdict, "streak": 0}
        return verdict


class NeverEngagedGuard(acct.CoreGuard):
    """MUTANT: the core's first event is never taken in (the clock for the first reading stays where the arm put it, or the wait never ends)."""

    def core_engaged(self, now):
        return None


class RestartingEngagedGuard(acct.CoreGuard):
    """MUTANT: every event of the core restarts the clock for the first reading, so a core that is never read is awaited for ever as long as it keeps talking."""

    def core_engaged(self, now):
        if self.await_core and isinstance(now, (int, float)) and not isinstance(now, bool):
            self.engaged_at = float(now)


class UnengagedAgesGuard(acct.CoreGuard):
    """MUTANT: the wait for the core is bounded by the age from the arm: a core that has sent nothing is `unmeasured` once the job has been armed longer than the bound."""

    def judge(self, reading, now):
        verdict = super().judge(reading, now)
        if verdict["state"] == self.AWAITING and self.engaged_at is None and now - self.started_at > self.max_age_s:
            verdict = {**verdict, "state": self.UNMEASURED}
        return verdict


class EngagedGatesReadingsGuard(acct.CoreGuard):
    """MUTANT: no reading is judged until the core has been seen (a reading that came first is taken for nothing)."""

    def judge(self, reading, now):
        if self.await_core and self.engaged_at is None:
            return self._verdict(self.AWAITING)
        return super().judge(reading, now)


class AnyTimeEngagesGuard(acct.CoreGuard):
    """MUTANT: whatever the time is, it engages (a nan or a string is taken as the moment the core was seen)."""

    def core_engaged(self, now):
        if self.await_core and self.engaged_at is None:
            self.engaged_at = 0.0


def layer_guard() -> None:
    print("\n-- A: the guard against the two Z-251 c1 timelines and the cases around them")
    provenance("20261101-102633_z251_judged_c1_pass.json", CLEAN)
    provenance("20261101-140920_z251_rerun_1357_c1_pass.json", SPILL)
    for name, ok in guard_ruler(lambda t: acct.CoreGuard(t)).items():
        check(name, ok)
    mutants = {
        "the core's figure ignored": lambda t: BlindGuard(t),
        "one sample cancelling": lambda t: acct.CoreGuard(t, samples=1),
        "the 256 MB floor dropped": lambda t: acct.CoreGuard(t, floor_mb=0.0),
        "the 80 MB bound dropped": lambda t: acct.CoreGuard(t, bound_mb=0.0),
        "the age bound ignored": lambda t: acct.CoreGuard(t, max_age_s=1.0e12),
        "ticks counted, not queries": lambda t: TickCountingGuard(t),
        "the pid ignored": lambda t: SamePidGuard(t),
        "a clean query leaving the count": lambda t: CleanLeavesCountGuard(t),
        "a stale spell clearing the count": lambda t: StaleClearsCountGuard(t),
        "readings before the job began counted": lambda t: acct.CoreGuard(-1.0e9),
    }
    for name, make in mutants.items():
        red = [label for label, ok in guard_ruler(make).items() if not ok]
        check(f"mutant, {name}: the ruler goes RED", bool(red), f"first failing: {red[0]}" if red else "every property still held")

    print("   (the guard that waits for the core: await_core, the clock for the first reading is the core's first event of the job)")
    for name, ok in await_core_ruler(lambda t: acct.CoreGuard(t, await_core=True)).items():
        check("await_core: " + name, ok)
    await_mutants = {
        "the wait switched off (the clock is the arm)": lambda t: acct.CoreGuard(t, await_core=False),
        "the core's first event never taken in": lambda t: NeverEngagedGuard(t, await_core=True),
        "every event of the core restarting the clock": lambda t: RestartingEngagedGuard(t, await_core=True),
        "a silent core unmeasured after the age bound from the arm": lambda t: UnengagedAgesGuard(t, await_core=True),
        "no reading judged until the core is seen": lambda t: EngagedGatesReadingsGuard(t, await_core=True),
        "any time taken as the moment the core was seen": lambda t: AnyTimeEngagesGuard(t, await_core=True),
        "the age bound ignored": lambda t: acct.CoreGuard(t, max_age_s=1.0e12, await_core=True),
        "readings before the job began counted": lambda t: acct.CoreGuard(-1.0e9, await_core=True),
    }
    for name, make in await_mutants.items():
        red = [label for label, ok in await_core_ruler(make).items() if not ok]
        check(f"mutant, await_core guard, {name}: the ruler goes RED", bool(red), f"first failing: {red[0]}" if red else "every property still held")
    plain = acct.CoreGuard(0.0)
    plain.core_engaged(5.0)
    check("a guard made without await_core ignores core_engaged: its clock is its start (every caller outside the worker is unchanged)",
          plain.await_core is False and plain.engaged_at is None and plain.judge(None, 10.0)["state"] == "awaiting" and plain.judge(None, 10.5)["state"] == "unmeasured")

    print("   (the evicted-VRAM guard of a Linux AMD host: the figure is amdgpu's, the bar 0.0 with no bound and no floor)")
    for name, ok in evicted_guard_ruler(lambda t: acct.CoreGuard(t, figure="evicted")).items():
        check("evicted: " + name, ok)
    evicted_mutants = {
        "the evicted figure judged by the shared rule (80 MB bound, 256 MB floor)": lambda t: acct.CoreGuard(t, figure="shared"),
        "one sample cancelling": lambda t: acct.CoreGuard(t, samples=1, figure="evicted"),
        "the age bound ignored": lambda t: acct.CoreGuard(t, max_age_s=1.0e12, figure="evicted"),
        "the core's figure ignored": lambda t: BlindGuard(t, figure="evicted"),
        "ticks counted, not queries": lambda t: TickCountingGuard(t, figure="evicted"),
        "the pid ignored": lambda t: SamePidGuard(t, figure="evicted"),
        "readings before the job began counted": lambda t: acct.CoreGuard(-1.0e9, figure="evicted"),
    }
    for name, make in evicted_mutants.items():
        red = [label for label, ok in evicted_guard_ruler(make).items() if not ok]
        check(f"mutant, evicted guard, {name}: the ruler goes RED", bool(red), f"first failing: {red[0]}" if red else "every property still held")
    softened = acct.CoreGuard(0.0, bound_mb=80.0, floor_mb=256.0, figure="evicted")
    check("an evicted guard has no bound and no floor, whatever it is handed (they would hide up to 336 MiB of evicted VRAM)",
          (softened.bound_mb, softened.floor_mb) == (0.0, 0.0) and (acct.CoreGuard(0.0, figure="evicted").bound_mb, acct.CoreGuard(0.0, figure="evicted").floor_mb) == (0.0, 0.0))
    check("a guard's figure is `shared` unless it is asked for `evicted`, and any other word is refused",
          acct.CoreGuard(0.0).figure == "shared" and acct.CoreGuard(0.0, figure="evicted").figure == "evicted" and attempt(acct.CoreGuard, 0.0, None, None, None, None, "gtt")[0] is None)


# ---- layer B: the 80 MB bound and the judges' copies --------------------------------------------------------------------------------------------------------
def judged_formula(src: str, name: str, consts: dict):
    """A judge's own function lifted out of its module by name and run against its own constants, so none of its imports are needed."""
    try:
        node = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == name)
        namespace = dict(consts)
        exec(compile(ast.Module(body=[node], type_ignores=[]), "<" + name + ">", "exec"), namespace)
        return namespace[name]
    except Exception:  # noqa: BLE001
        return None


def layer_bound() -> None:
    print("\n-- B: the 80 MB bound and the copies the judges keep")
    header = read(ROOT / "native" / "backends" / "hip" / "include" / "zethus" / "hip" / "hip_context.hpp")
    cell_src = read(ROOT / "native" / "tools" / "gateway_session" / "cell_check.py")
    soak_src = read(ROOT / "tools" / "ops" / "soak.py")
    slots = grab(r"kStagingSlots\s*=\s*(\d+)\s*;", header, int)
    slot_mb = grab(r"kStagingSlotBytes\s*=\s*(\d+)ULL\s*\*\s*1024ULL\s*\*\s*1024ULL", header, int)
    contract = None if slots is None or slot_mb is None else (slots + 1) * slot_mb
    check("the 80 MB is the HIP staging ring and one slot in flight: (4 + 1) x 16 MiB read from the header", contract == config.VRAM_CORE_PINNED_BOUND_MB,
          f"header {slots} slots of {slot_mb} MiB -> {contract}; config {config.VRAM_CORE_PINNED_BOUND_MB}")
    cell_bound = grab(r"^CORE_PINNED_BOUND_MB\s*=\s*([0-9.]+)", cell_src)
    cell_floor = grab(r"^CORE_SHARED_FLOOR_MB\s*=\s*([0-9.]+)", cell_src)
    soak_bound = grab(r"^CORE_PINNED_CONTRACT_MB\s*=\s*([0-9.]+)", soak_src)
    soak_floor = grab(r"^CORE_SHARED_FLOOR_MB\s*=\s*([0-9.]+)", soak_src)
    check("the cell judge's bound and floor are the config's", cell_bound == config.VRAM_CORE_PINNED_BOUND_MB and cell_floor == config.VRAM_SHARED_FLOOR_MB,
          f"cell_check {cell_bound} / {cell_floor}; config {config.VRAM_CORE_PINNED_BOUND_MB} / {config.VRAM_SHARED_FLOOR_MB}")
    check("the soak's bound and floor are the config's", soak_bound == config.VRAM_CORE_PINNED_BOUND_MB and soak_floor == config.VRAM_SHARED_FLOOR_MB,
          f"soak {soak_bound} / {soak_floor}; config {config.VRAM_CORE_PINNED_BOUND_MB} / {config.VRAM_SHARED_FLOOR_MB}")
    cell_formula = judged_formula(cell_src, "core_shared_excess", {"CORE_PINNED_BOUND_MB": cell_bound, "CORE_SHARED_FLOOR_MB": cell_floor})
    figures = (0.0, 93.7, 335.9, 336.0, 337.0, 2101.7, 2869.4)

    def same_as_cell_judge():
        return cell_formula is not None and all(cell_formula(x) == acct.core_excess_mb(x) for x in figures)

    check("core_excess_mb is the cell judge's own core_shared_excess on 0.0, 93.7, 335.9, 336.0, 337.0, 2,101.7 and 2,869.4 MB",
          attempt(same_as_cell_judge)[0] is True)
    check("the soak's inline formula is the same expression", re.search(r"max\(0\.0, float\(peak_shared\) - CORE_PINNED_CONTRACT_MB - CORE_SHARED_FLOOR_MB\)", soak_src) is not None)
    check("the law itself is still 0.0 MB, the floor 256 MiB, the cancel on two queries", config.VRAM_SHARED_LIMIT_MB == 0.0 and config.VRAM_SHARED_FLOOR_MB == 256.0
          and config.VRAM_CORE_SAMPLES_TO_CANCEL == 2)
    check("core_excess_mb: 336 MB reads 0.0, 337 MB reads 1.0, an absent or unusable figure reads None",
          acct.core_excess_mb(336.0) == 0.0 and acct.core_excess_mb(337.0) == 1.0
          and all(acct.core_excess_mb(x) is None for x in (None, float("nan"), float("inf"), True, "2000")))


# ---- layer C: the worker's own monitor, relay and probe loop ------------------------------------------------------------------------------------------------
def install_pacing_stub(evicted=False):
    """A stand-in for app.engine.rocm_pacing (the real one imports torch). The worker imports it inside its methods, so the module table is all it reads.
    `evicted` makes it a Linux AMD host: the spill it judges is the evicted VRAM (`spill_is_evicted_vram`), and the words of a cancel say so (`spill_figure`)."""
    stub = types.ModuleType("app.engine.rocm_pacing")
    stub.spill_is_evicted_vram = lambda: evicted
    stub.spill_figure = lambda: "evicted VRAM" if evicted else "shared GPU memory"
    stub.last_process_dedicated_mb = 500.0
    stub.last_process_shared_mb = 0.0
    stub.last_system_shared_mb = 0.0
    stub.last_shared_allowance_mb = 256.0
    stub.dedicated_sampled = True
    stub.pinned_registered_mb = lambda: 0.0
    stub.pinned_allocator_mb = lambda: 0.0
    stub.core_query_seq = 0             # the probe loop compares it before and after each query (Z-333's first-reading line)
    stub.last_core_dedicated_mb = 0.0
    stub.last_core_shared_mb = 0.0
    stub.reading = None                 # the cached core reading the monitor is handed
    stub.stamp_queries = []             # the `query` argument of every core_vram_stamp call
    stub.core_queries = 0               # calls of core_gpu_memory_mb (the probe thread's query)

    def core_vram_stamp(min_interval_s=3.0, query=True):
        stub.stamp_queries.append(query)
        return {}

    def core_gpu_memory_mb(min_interval_s=3.0):
        stub.core_queries += 1
        return None, None

    stub.core_reading = lambda: stub.reading
    stub.core_vram_stamp = core_vram_stamp
    stub.core_gpu_memory_mb = core_gpu_memory_mb
    sys.modules["app.engine.rocm_pacing"] = stub
    setattr(engine_pkg, "rocm_pacing", stub)
    return stub


class CountedStop:
    """The probe loop's stop event: not set for `loops` waits, then set. wait() never sleeps."""

    def __init__(self, loops):
        self.loops, self.n = loops, 0

    def is_set(self):
        return self.n >= self.loops

    def wait(self, timeout=None):
        self.n += 1
        return self.is_set()


def run_monitor(mode, rows, pid=1, ticks=60, shared=0.0, used=17000.0, armed_at=0.0, evicted=False, core_events=(0.0,), worker_notes=()):
    """The worker's real _relay_emit and _vram_monitor for `ticks` scripted whole seconds. `rows` is a core timeline (see reading_at) and `mode` the route the
    job was given; `shared` is the worker's own shared-spill figure and `used` the card's dedicated figure (the device-wide view, the core's footprint in it).
    `evicted` runs it as a Linux AMD host, whose rows and `shared` are evicted-VRAM figures. `core_events` is when, in seconds after the arm, an event of the core's
    own (a step_progress of this job) reaches the relay: the default is one at the arm, so the guard's clock for the first reading is the job's start, as it was
    before the guard waited for the core; a job with a picture sees its first core event only after the gateway's encode (`(9.0,)`), a silent core none (`()`).
    `worker_notes` is when the worker's OWN stage writes a note through the same emit (a model_load of the H3 text pre-stage): it reaches the relay but is not the core's."""
    stub = install_pacing_stub(evicted)
    w = worker_mod.EngineWorker(queue.Queue(), queue.Queue())
    job = "job-probe"
    state = {"now": armed_at, "tick": -1}
    events = []
    started = []
    core_pending = sorted(core_events)
    notes_pending = sorted(worker_notes)
    relay_holder = []

    def core_events_due():
        while notes_pending and armed_at + notes_pending[0] <= state["now"]:
            notes_pending.pop(0)
            relay_holder[0]({"event": "model_load", "job_id": job, "phase": "Loading the Qwen3-VL text encoder"})
        while core_pending and armed_at + core_pending[0] <= state["now"]:
            core_pending.pop(0)
            relay_holder[0]({"event": "step_progress", "job_id": job, "step": 0, "total_steps": 11, "phase": "core_text"})
    flag = threading.Event()
    w._cancel_flags[job] = flag
    w.active_job = job
    w._torch = types.SimpleNamespace(cuda=types.SimpleNamespace(memory_allocated=lambda: 1.0e9, memory_reserved=lambda: 2.0e9))
    w._vram_sample = lambda with_shared=False: (used, shared)
    w.emit = lambda event: events.append((state["tick"], dict(event)))

    class Stop:
        """The monitor's stop event: each wait() is one scripted second (set the clock, hand over the newest cached reading, return False), the last returns True."""

        def __init__(self):
            self.n = 0

        def wait(self, timeout=None):
            k, self.n = self.n, self.n + 1
            if k >= ticks:
                return True
            state["tick"] = k
            state["now"] = armed_at + k + 1.0
            core_events_due()
            stub.reading = reading_at(rows, pid, state["now"])
            return False

        def is_set(self):
            return self.n > ticks

        def set(self):
            self.n = ticks + 1

    class FakeThread:
        def __init__(self, target=None, args=(), daemon=None, **kwargs):
            self.target = target

        def start(self):
            started.append(self.target.__name__)

    clock = types.SimpleNamespace(monotonic=lambda: state["now"], time=time.time, perf_counter=time.perf_counter, sleep=lambda seconds: None)
    threads = types.SimpleNamespace(Thread=FakeThread, Event=threading.Event, Lock=threading.Lock)
    saved = (worker_mod.time, worker_mod.threading)
    worker_mod.time, worker_mod.threading = clock, threads
    try:
        relay_holder.append(w._relay_emit())
        relay_holder[0]({"event": "route_selected", "job_id": job, "route": {"mode": mode}})
        armed = w._core_job == job
        core_events_due()                       # an event at second 0.0: the core had the job when the route was chosen
        w._monitor_stop = Stop()
        w._vram_monitor(job)
    finally:
        worker_mod.time, worker_mod.threading = saved
    return {"events": events, "flag": flag, "stub": stub, "armed": armed, "started": started, "figure": getattr(w._core_guard, "figure", None),
            "guard": w._core_guard}


def violations_of(run):
    return [(tick, event) for tick, event in run["events"] if event.get("event") == "vram_violation"]


def vrams_of(run):
    return [event for _tick, event in run["events"] if event.get("event") == "vram"]


def probe_loop_calls(armed, raises=False):
    stub = install_pacing_stub()
    if raises:
        def core_gpu_memory_mb(min_interval_s=3.0):
            stub.core_queries += 1
            raise RuntimeError("counter query failed")
        stub.core_gpu_memory_mb = core_gpu_memory_mb
    w = worker_mod.EngineWorker(queue.Queue(), queue.Queue())
    w.active_job = "job-1"
    w._core_job = "job-1" if armed else None
    w._monitor_stop = CountedStop(3)
    w._core_probe_loop("job-1")
    return stub.core_queries


def worker_ruler() -> dict:
    """Every property of the worker's wiring, as {name: bool}."""
    got = {}
    cap = config.VRAM_DEDICATED_CAP_MB

    hybrid = run_monitor("hybrid", SPILL, SPILL_PID, ticks=86)
    hits = violations_of(hybrid)
    top = hits[0] if hits else None
    got["hybrid route, core spilling (14:09 timeline), worker at 0.0 MB: the job is cancelled"] = top is not None and hybrid["flag"].is_set()
    got["... on the tick that sees the second reading over the bar (59 s), 24 s before that job's end"] = top is not None and top[0] == 58
    got["... the vram_violation names the core: process, pid, shared figure, judged excess, and the formula in the reason"] = (
        top is not None and top[1].get("process") == "core" and top[1].get("core_pid") == SPILL_PID and top[1].get("core_shared_mb") == 2101.7
        and abs(top[1].get("core_judged_excess_mb", -1.0) - 1765.7) < 0.051 and "native core (pid 14740)" in top[1].get("reason", ""))
    vrams = vrams_of(hybrid)
    got["... every vram event of an armed job carries the verdict (core_guard, core_judged_excess_mb, core_over_readings, core_reading_age_s)"] = (
        bool(vrams) and all(all(key in e for key in ("core_guard", "core_judged_excess_mb", "core_over_readings", "core_reading_age_s")) for e in vrams))
    over_ticks = [t for t, e in hybrid["events"] if e.get("event") == "vram" and e.get("core_guard") == "over"]
    got["... the first reading over the bar is shown as `over` (54 s), five seconds before the cancel"] = (
        bool(over_ticks) and top is not None and over_ticks[0] == 53 and top[0] - over_ticks[0] == 5)
    got["... an armed job's tick queries nothing (the stamp is served from the probe thread's cache) and the probe thread runs beside the monitor"] = (
        bool(hybrid["stub"].stamp_queries) and not any(hybrid["stub"].stamp_queries) and "_core_probe_loop" in hybrid["started"])

    quiet = run_monitor("hybrid", CLEAN, CLEAN_PID, ticks=81)
    got["hybrid route, clean core (10:26 timeline, 93.7 MB peak shared): no violation, the cancel flag stays down"] = (
        not violations_of(quiet) and not quiet["flag"].is_set())
    got["... and its verdicts are only awaiting or clean"] = {e.get("core_guard") for e in vrams_of(quiet)} <= {"awaiting", "clean"}

    flat = run_monitor("hybrid", [(5.0, 300.0), (10.0, 300.0), (15.0, 300.0), (20.0, 300.0)], 7, ticks=24)
    got["a core holding 300 MB shared (inside the 80 MB bound + 256 MB floor = 336 MB) is not cancelled"] = not violations_of(flat) and not flat["flag"].is_set()

    stale = run_monitor("hybrid", [(5.0, 2000.0)], 7, ticks=30)
    last = (vrams_of(stale) or [{}])[-1]
    got["a core reading that stops updating (the probe thread is gone) turns `unmeasured` after the age bound, and cancels nothing"] = (
        not violations_of(stale) and last.get("core_guard") == "unmeasured" and (last.get("core_reading_age_s") or 0.0) > config.VRAM_CORE_READING_MAX_AGE_S)

    absent = run_monitor("native", [], 7, ticks=15)
    absent_states = [e.get("core_guard") for e in vrams_of(absent)]
    got["a native route whose core is never read: awaiting for the age bound, then unmeasured, never a cancel"] = (
        not violations_of(absent) and absent_states[:10] == ["awaiting"] * 10 and absent_states[-1:] == ["unmeasured"])

    # the core's first event comes after the gateway's own work on the job (a picture's encode, the cold encoder load among it): the wait is for the core, not the arm.
    # The AMD session record 20261105-212312, c1: awaiting x9, unmeasured x1, clean x38 (the encode took 8.8 s, the first reading came at 11 s).
    cold = run_monitor("native", [(14.5, 0.0), (19.5, 0.0), (24.5, 0.0), (29.5, 0.0)], 7, ticks=33, core_events=(12.0,))
    cold_states = [e.get("core_guard") for e in vrams_of(cold)]
    got["a native job whose core joins after a 12 s encode in the gateway: awaiting through the encode, clean from its first reading, never unmeasured, no cancel"] = (
        not violations_of(cold) and "unmeasured" not in cold_states and cold_states[:14] == ["awaiting"] * 14 and set(cold_states[14:]) == {"clean"})
    # the AMD session record 20261106-162735, c1 (FastH3 on the 9070 XT, a cold text encode): the worker's encode wrote model_load notes from 3.9 s, the core was not on the card
    # until the encode ended, its first reading came at 17.0 s and its first event at 17.8 s. The relay took the first note for the core's first event: awaiting x13,
    # unmeasured x3 (14 to 16 s), clean x110, and the judge failed that one check.
    encode = run_monitor("hybrid", [(17.0, 0.0), (22.0, 0.0), (27.0, 0.0), (32.0, 0.0), (37.0, 0.0)], 7, ticks=40, core_events=(17.8,), worker_notes=(3.9, 5.0, 9.0, 14.0))
    encode_states = [e.get("core_guard") for e in vrams_of(encode)]
    got["a hybrid job whose worker encodes the text for 15 s before the core touches the card (notes from 3.9 s, first reading at 17 s): awaiting until the reading, then clean, never unmeasured, no cancel"] = (
        not violations_of(encode) and "unmeasured" not in encode_states and encode_states[:17] == ["awaiting"] * 17 and set(encode_states[17:]) == {"clean"})
    silent = run_monitor("native", [], 7, ticks=40, core_events=())
    got["a native job whose core has sent nothing (the gateway is still at work) is awaiting on every tick: never unmeasured, never a cancel"] = (
        not violations_of(silent) and [e.get("core_guard") for e in vrams_of(silent)] == ["awaiting"] * 40)
    joined = run_monitor("native", [], 7, ticks=30, core_events=(3.0, 8.0))
    joined_states = [e.get("core_guard") for e in vrams_of(joined)]
    got["a core that sent its first event at 3 s and is never read: awaiting to 13 s counted from that event, then unmeasured; its later events do not restart the clock"] = (
        not violations_of(joined) and joined_states[:13] == ["awaiting"] * 13 and set(joined_states[13:]) == {"unmeasured"})
    got["a core that joins late is still judged on its first readings: the spilling 14:09 timeline, joined at 5 s, is cancelled on the second reading over the bar"] = (
        bool(violations_of(run_monitor("native", SPILL, SPILL_PID, ticks=86, core_events=(5.0,)))))

    early = run_monitor("hybrid", [(99.0, 2800.0), (105.0, 2800.0)], 7, ticks=12, armed_at=100.0)
    early_states = [e.get("core_guard") for e in vrams_of(early)]
    got["an earlier job's last reading, still young when this job is armed, is never counted: no cancel on this job's first over reading"] = (
        not violations_of(early) and early_states[:1] == ["awaiting"] and "over" in early_states)

    legacy = run_monitor("legacy", SPILL, SPILL_PID, ticks=86)
    # Z-333: a job with no guard says so on every tick (core_guard "unarmed"), and carries none of the verdict's figures
    got["legacy route: the core is not on the hook (its counters are cached but not judged): no violation, every tick says unarmed and carries no verdict figure"] = (
        not legacy["armed"] and not violations_of(legacy) and bool(vrams_of(legacy))
        and all(e.get("core_guard") == "unarmed" and not any(k in e for k in ("core_judged_excess_mb", "core_over_readings", "core_reading_age_s"))
                for e in vrams_of(legacy)))
    got["... and the stamp queries on the tick exactly as before"] = bool(legacy["stub"].stamp_queries) and all(legacy["stub"].stamp_queries)

    native = run_monitor("native", SPILL, SPILL_PID, ticks=86)
    native_hits = violations_of(native)
    got["a native route is judged as a hybrid one is"] = native["armed"] and bool(native_hits) and native_hits[0][0] == 58

    own = run_monitor("legacy", [], 1, ticks=3, shared=120.0)
    own_hits = violations_of(own)
    got["the worker's own shared spill still cancels with the same words, and is the worker's"] = (
        bool(own_hits) and own_hits[0][1].get("reason") == "shared GPU memory spill: 120.0 MB (limit 0.0 MB)" and own_hits[0][1].get("process") == "worker"
        and "core_pid" not in own_hits[0][1])
    dedicated = cap + 1000.0
    card = run_monitor("legacy", [], 1, ticks=3, used=dedicated)
    card_hits = violations_of(card)
    got["the card's dedicated cap still cancels with the same words, and is the card's (a device-wide figure, the core's footprint in it)"] = (
        bool(card_hits) and card_hits[0][1].get("reason") == "dedicated VRAM %.0f MB above the %.0f MB cap (runtime view %.0f MB)" % (dedicated, cap, dedicated)
        and card_hits[0][1].get("process") == "card")

    both = run_monitor("hybrid", SPILL, SPILL_PID, ticks=86, shared=120.0)
    both_hits = violations_of(both)
    got["the worker's spill and the core's breach on one job: the worker's reason stands, on every tick"] = (
        bool(both_hits) and both_hits[0][0] == 0
        and all(e.get("process") == "worker" and str(e.get("reason", "")).startswith("shared GPU memory spill") for _t, e in both_hits))

    def armed_by(event, active="job-1", evicted=False):
        install_pacing_stub(evicted)
        w = worker_mod.EngineWorker(queue.Queue(), queue.Queue())
        w.emit = lambda e: None
        w.active_job = active
        w._relay_emit()(event)
        return w

    def route(mode, job="job-1"):
        return {"event": "route_selected", "job_id": job, "route": {"mode": mode}}

    got["the guard is armed by a native or hybrid route_selected for the active job, and by nothing else"] = (
        armed_by(route("hybrid"))._core_job == "job-1" and armed_by(route("native"))._core_job == "job-1"
        and armed_by(route("legacy"))._core_job is None and armed_by(route("hybrid", "job-2"))._core_job is None
        and armed_by({"event": "route_selected", "job_id": "job-1", "route": None})._core_job is None
        and armed_by({"event": "route_selected", "route": {"mode": "hybrid"}})._core_job is None
        and armed_by({"event": "progress", "job_id": "job-1", "route": {"mode": "hybrid"}})._core_job is None)
    def engaged_by(*events, mode="hybrid"):
        w = armed_by(route(mode))
        relay = w._relay_emit()
        for event in events:
            relay(event)
        return w._core_guard.engaged_at if w._core_guard is not None else "unarmed"

    progress = {"event": "step_progress", "job_id": "job-1", "step": 0, "total_steps": 11, "phase": "core_text"}
    got["the worker arms the guard to wait for the core (await_core), and the route_selected that arms it is not the core's first event"] = (
        armed_by(route("hybrid"))._core_guard.await_core is True and engaged_by() is None)
    got["the core's first event of the job (a step_progress carrying its id) is what engages the guard, on a hybrid and on a native route"] = (
        engaged_by(progress) is not None and engaged_by(progress, mode="native") is not None)
    got["... an event of another job, or one with no job id, engages nothing"] = (
        engaged_by({**progress, "job_id": "job-2"}) is None and engaged_by({k: v for k, v in progress.items() if k != "job_id"}) is None)
    got["... a lifecycle event of the worker's own (job_started, job_completed) never reaches the relay's guard"] = (
        engaged_by({"event": "job_started", "job_id": "job-1"}) is None and engaged_by({"event": "job_completed", "job_id": "job-1"}) is None)
    note = {"event": "model_load", "job_id": "job-1", "phase": "Loading the Qwen3-VL text encoder"}
    got["... a note of the worker's own stage (model_load: the H3 text pre-stage, the VAEs, the picture stage) is not the core's event: it engages nothing, and the core's first progress event after it still does"] = (
        engaged_by(note) is None and engaged_by(note, note) is None and engaged_by(note, progress) is not None)
    twice = armed_by(route("hybrid"))
    guard_then = twice._core_guard
    twice._relay_emit()(route("hybrid"))
    got["a second route_selected for the same job keeps the guard and its count"] = guard_then is not None and twice._core_guard is guard_then

    got["the probe thread queries the core's counters while its job is armed, and not otherwise"] = probe_loop_calls(True) == 3 and probe_loop_calls(False) == 0
    got["... and a query that raises does not end it (the reading just ages)"] = probe_loop_calls(True, raises=True) == 3

    # a Linux AMD host: the figures are amdgpu's evicted VRAM, judged against 0.0 with no staging bound and no floor
    amd = run_monitor("hybrid", EVICTED_SPILL, EVICTED_PID, ticks=40, evicted=True)
    amd_hits = violations_of(amd)
    amd_top = amd_hits[0] if amd_hits else None
    got["a Linux AMD host: a hybrid job whose core has 0.5 MiB evicted on two queries is cancelled (the guard is armed for the evicted figure)"] = (
        amd["armed"] and amd["figure"] == "evicted" and amd_top is not None and amd["flag"].is_set())
    got["... on the tick that sees the second query (the 27.5 s row, seen at 28 s)"] = amd_top is not None and amd_top[0] == 27
    got["... the vram_violation names the core, carries the figure under its own name and not as a shared one, and the words say evicted VRAM"] = (
        amd_top is not None and amd_top[1].get("process") == "core" and amd_top[1].get("core_pid") == EVICTED_PID and amd_top[1].get("core_evicted_vram_mb") == 0.5
        and "core_shared_mb" not in amd_top[1] and abs(amd_top[1].get("core_judged_excess_mb", -1.0) - 0.5) < 0.051
        and str(amd_top[1].get("reason", "")).startswith("native core (pid 4242) evicted VRAM: 0.5 MB (limit 0.0 MB)"))
    amd_quiet = run_monitor("hybrid", EVICTED_CLEAN, EVICTED_PID, ticks=40, evicted=True)
    quiet_states = {e.get("core_guard") for e in vrams_of(amd_quiet)}
    got["a Linux AMD host: a core that reads 0.0 evicted on every query is not cancelled, and it is read (clean), never skipped"] = (
        not violations_of(amd_quiet) and not amd_quiet["flag"].is_set() and quiet_states <= {"awaiting", "clean"} and "clean" in quiet_states)
    amd_300 = run_monitor("hybrid", [(5.0, 300.0), (10.0, 300.0), (15.0, 300.0), (20.0, 300.0)], 7, ticks=24, evicted=True)
    got["a Linux AMD host: 300 MiB evicted is cancelled (as a shared figure it sits inside the 336 MB the shared rule allows, and is not)"] = (
        bool(violations_of(amd_300)) and amd_300["flag"].is_set() and not violations_of(flat) and not flat["flag"].is_set())
    amd_own = run_monitor("legacy", [], 1, ticks=3, shared=120.0, evicted=True)
    amd_own_hits = violations_of(amd_own)
    got["a Linux AMD host: the worker's own evicted VRAM cancels with its own words, and is the worker's"] = (
        bool(amd_own_hits) and amd_own_hits[0][1].get("reason") == "evicted VRAM spill: 120.0 MB (limit 0.0 MB)" and amd_own_hits[0][1].get("process") == "worker"
        and "core_pid" not in amd_own_hits[0][1])
    got["the guard is armed for the evicted figure on a Linux AMD host and for the shared one on any other"] = (
        armed_by(route("hybrid"), evicted=True)._core_guard.figure == "evicted" and armed_by(route("native"), evicted=True)._core_guard.figure == "evicted"
        and armed_by(route("hybrid"))._core_guard.figure == "shared" and hybrid["figure"] == "shared")
    install_pacing_stub()
    return got


def worker_mutations():
    cls = worker_mod.EngineWorker

    def relay_arming_every_route(self):
        def relay(event):
            if event.get("event") == "route_selected":
                self._arm_core_guard(event.get("job_id"))
            self.emit(event)
        return relay

    def relay_never_engaging(self):
        def relay(event):
            if event.get("event") in self.LIFECYCLE_EVENTS:
                return
            if event.get("event") == "route_selected":
                route = event.get("route")
                if isinstance(route, dict) and route.get("mode") in ("native", "hybrid"):
                    self._arm_core_guard(event.get("job_id"))
            self.emit(event)
        return relay

    def relay_engaging_on_the_route(self):
        def relay(event):
            if event.get("event") in self.LIFECYCLE_EVENTS:
                return
            if event.get("event") == "route_selected":
                route = event.get("route")
                if isinstance(route, dict) and route.get("mode") in ("native", "hybrid"):
                    self._arm_core_guard(event.get("job_id"))
                    if self._core_guard is not None:
                        self._core_guard.core_engaged(worker_mod.time.monotonic())
            self.emit(event)
        return relay

    def relay_engaging_on_worker_notes(self):       # the relay before 2026-11-06: any event of this job but a lifecycle one, the worker's own notes included
        def relay(event):
            if event.get("event") in self.LIFECYCLE_EVENTS:
                return
            if event.get("event") == "route_selected":
                route = event.get("route")
                if isinstance(route, dict) and route.get("mode") in ("native", "hybrid"):
                    self._arm_core_guard(event.get("job_id"))
            elif self._core_guard is not None and event.get("job_id") == self._core_job:
                self._core_guard.core_engaged(worker_mod.time.monotonic())
            self.emit(event)
        return relay

    def relay_engaging_on_any_job(self):
        def relay(event):
            if event.get("event") in self.LIFECYCLE_EVENTS:
                return
            if event.get("event") == "route_selected":
                route = event.get("route")
                if isinstance(route, dict) and route.get("mode") in ("native", "hybrid"):
                    self._arm_core_guard(event.get("job_id"))
            elif self._core_guard is not None:
                self._core_guard.core_engaged(worker_mod.time.monotonic())
            self.emit(event)
        return relay

    def arm_without_await(self, job_id):
        if job_id and job_id == self.active_job and self._core_job != job_id:
            from app.engine import rocm_pacing
            figure = acct.CoreGuard.EVICTED if rocm_pacing.spill_is_evicted_vram() else acct.CoreGuard.SHARED
            self._core_guard = acct.CoreGuard(worker_mod.time.monotonic(), figure=figure)     # the clock is the arm
            self._core_job = job_id

    def arm_for_shared_rule(self, job_id):
        if job_id and job_id == self.active_job and self._core_job != job_id:
            self._core_guard = acct.CoreGuard(worker_mod.time.monotonic())          # the shared rule's bound and floor, on every host
            self._core_job = job_id

    return [
        ("the core's figure ignored (the guard is never armed)", lambda: patched(cls, "_arm_core_guard", lambda self, job_id: None)),
        ("the guard armed for the shared rule on a Linux AMD host too", lambda: patched(cls, "_arm_core_guard", arm_for_shared_rule)),
        ("every route armed, the legacy one too", lambda: patched(cls, "_relay_emit", relay_arming_every_route)),
        ("the core's first event never taken in by the relay (the clock is the arm)", lambda: patched(cls, "_relay_emit", relay_never_engaging)),
        ("the route_selected that arms the guard taken for the core's first event", lambda: patched(cls, "_relay_emit", relay_engaging_on_the_route)),
        ("an event of any job taken for the core's first", lambda: patched(cls, "_relay_emit", relay_engaging_on_any_job)),
        ("a note of the worker's own stage (model_load) taken for the core's first event", lambda: patched(cls, "_relay_emit", relay_engaging_on_worker_notes)),
        ("the guard armed without the wait for the core (the clock is the arm)", lambda: patched(cls, "_arm_core_guard", arm_without_await)),
        ("one sample cancelling", lambda: patched(config, "VRAM_CORE_SAMPLES_TO_CANCEL", 1)),
        ("the 256 MB floor dropped", lambda: patched(config, "VRAM_SHARED_FLOOR_MB", 0.0)),
        ("the 80 MB bound dropped", lambda: patched(config, "VRAM_CORE_PINNED_BOUND_MB", 0.0)),
        ("the age bound ignored", lambda: patched(config, "VRAM_CORE_READING_MAX_AGE_S", 1.0e12)),
    ]


def layer_monitor() -> None:
    print("\n-- C: the worker's monitor, relay and probe loop, run for scripted seconds against a stub rocm_pacing")
    if worker_mod is None:
        check("app.engine.worker imports without torch", False, WORKER_IMPORT_ERROR or "")
        return
    got, error = attempt(worker_ruler)
    if error:
        check("the monitor harness ran", False, error)
        return
    for name, ok in got.items():
        check(name, ok)
    for name, mutation in worker_mutations():
        with mutation():
            result, error = attempt(worker_ruler)
        red = [label for label, ok in (result or {}).items() if not ok]
        check(f"mutant, {name}: the ruler goes RED", bool(red) or error is not None,
              f"first failing: {red[0]}" if red else ("the harness raised: " + error.strip().splitlines()[-1] if error else "every property still held"))


# ---- layer D: the wiring ------------------------------------------------------------------------------------------------------------------------------------
def function_named(tree, name):
    return next((n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name), None)


def import_closure(allowance):
    env = {k: v for k, v in os.environ.items() if k != "ZETHUS_SHARED_ALLOWANCE_MB"}
    if allowance is not None:
        env["ZETHUS_SHARED_ALLOWANCE_MB"] = allowance
    code = ("import sys; sys.path.insert(0, r'%s'); import app.config, app.engine.worker, app.engine.shared_accounting as a; "
            "print('torch' in sys.modules, 'app.engine.rocm_pacing' in sys.modules, round(a.core_excess_mb(2101.7), 1))" % BACKEND)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=120)
    return out.stdout.split() if out.returncode == 0 else [out.stderr.strip()[-200:]]


def layer_wiring() -> None:
    print("\n-- D: the wiring")
    worker_src = read(BACKEND / "app" / "engine" / "worker.py")
    pacing_src = read(BACKEND / "app" / "engine" / "rocm_pacing.py")
    check("the guard still cancels on any worker spill above config.VRAM_SHARED_LIMIT_MB (the words probe_shared_accounting pins)",
          "max(shared_mb, child_judged) > config.VRAM_SHARED_LIMIT_MB" in worker_src)
    # owner msg-55: the line the device-wide figure is judged against is config.vram_guard_limit_mb() (the card's capacity less the desktop's headroom on
    # a Linux host, the cap itself everywhere else); the figure is still the card's, with the core's footprint in it
    check("the dedicated cap is judged on the device-wide figure (torch's mem_get_info is the card's, so the core's footprint is in it)",
          "torch.cuda.mem_get_info()" in worker_src and "limit_mb = config.vram_guard_limit_mb()" in worker_src
          and "effective_used > limit_mb + 128" in worker_src)

    teardown = function_named(ast.parse(worker_src), "_teardown_job")
    cleared = set()
    for node in ast.walk(teardown) if teardown is not None else []:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) and node.value.value is None:
            for target in node.targets:
                if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name) and target.value.id == "self":
                    cleared.add(target.attr)
    check("teardown clears the job's guard (the next job's route decides again)", {"_core_job", "_core_guard"} <= cleared, str(sorted(cleared)))

    pacing_tree = ast.parse(pacing_src)
    query = function_named(pacing_tree, "core_gpu_memory_mb")
    tries = [n for n in ast.walk(query) if isinstance(n, ast.Try)] if query is not None else []

    def bumps(nodes):
        return any(isinstance(x, ast.AugAssign) and isinstance(x.target, ast.Name) and x.target.id == "core_query_seq" for n in nodes for x in ast.walk(n))

    check("the query count and time stamp are written when a query succeeded and never when it failed",
          len(tries) == 1 and bumps(tries[0].body) and not bumps(tries[0].handlers))
    amd_query = function_named(pacing_tree, "_amd_linux_core_memory")
    amd_tries = [n for n in ast.walk(amd_query) if isinstance(n, ast.Try)] if amd_query is not None else []
    check("a Linux AMD host's core query is stamped the same way: on success only, never in the failure handler (probe_amd_fdinfo.py runs it against fake /proc trees)",
          len(amd_tries) == 1 and bumps(amd_tries[0].body) and not bumps(amd_tries[0].handlers))
    stamp = function_named(pacing_tree, "core_vram_stamp")
    defaults = [d.value if isinstance(d, ast.Constant) else None for d in stamp.args.defaults] if stamp is not None else []
    check("core_vram_stamp still queries by default (every caller outside an armed job is unchanged)",
          stamp is not None and [a.arg for a in stamp.args.args] == ["min_interval_s", "query"] and defaults[-1:] == [True])

    gateway = [BACKEND / "app" / "main.py", BACKEND / "app" / "config.py", BACKEND / "app" / "engine" / "shared_accounting.py",
               *sorted((BACKEND / "app" / "ws").glob("*.py"))]
    check("the gateway files import no torch (AGENTS.md rule 3)", not any(re.search(r"^\s*(import|from)\s+torch\b", read(p), re.M) for p in gateway))
    check("worker.py links neither torch nor rocm_pacing at import (the gateway imports it)",
          not re.search(r"^(import\s+torch\b|from\s+torch\b|from\s+\.\s+import\s+rocm_pacing|from\s+\.rocm_pacing\b)", worker_src, re.M))

    default_run = import_closure(None)
    check("importing config, worker and shared_accounting pulls in no torch and no rocm_pacing, and 2,101.7 MB reads 1,765.7 excess",
          default_run == ["False", "False", "1765.7"], str(default_run))
    override_run = import_closure("1536")
    check("ZETHUS_SHARED_ALLOWANCE_MB (the worker's own diagnostic override) does not reach the core's formula",
          override_run == ["False", "False", "1765.7"], str(override_run))


def write_receipt():
    """The probe's receipt (Z-298's done-when asks for one on disk): the verdict, what was replayed, and every check with its result."""
    verdict = "pass" if failures == 0 else "fail"
    try:
        head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=30).stdout.strip() or None
    except Exception:  # noqa: BLE001
        head = None
    doc = {
        "schema": "zethus.z298-core-guard/v1", "ticket": "Z-298", "verdict": verdict, "passed": passes, "failed": failures, "commit": head,
        "python": sys.version.split()[0], "root": str(ROOT),
        "formula": ("core excess = core process shared GPU memory - %.0f MB staging bound - %.0f MB floor, never negative; cancel on %d successive counter queries over 0.0"
                    % (config.VRAM_CORE_PINNED_BOUND_MB, config.VRAM_SHARED_FLOOR_MB, config.VRAM_CORE_SAMPLES_TO_CANCEL)),
        "replays": {"clean": {"receipt": "20261101-102633_z251_judged_c1_pass.json", "core_pid": CLEAN_PID, "rows": len(CLEAN)},
                    "spill": {"receipt": "20261101-140920_z251_rerun_1357_c1_pass.json", "core_pid": SPILL_PID, "rows": len(SPILL)}},
        "checks": results,
    }
    try:
        out_dir = ROOT / "outputs" / "receipts"
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{time.strftime('%Y%m%d-%H%M%S')}_z298_core_guard_{verdict}.json"
        path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
        return path
    except OSError:
        return None


def main() -> int:
    layer_guard()
    layer_bound()
    layer_monitor()
    layer_wiring()
    print(f"\nprobe_core_guard: {passes} passed, {failures} failed")
    if "--no-receipt" not in sys.argv[1:]:
        path = write_receipt()
        print(f"receipt: {path}" if path is not None else "receipt: not written")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

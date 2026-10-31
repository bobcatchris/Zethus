#!/usr/bin/env python
"""Machine CPU load as a measurement condition (Z-200, msg-031).

A step time taken while a neighbour was compiling is a number about the neighbour. Msg-031 made the rule: a receipt
without the machine's CPU load is not quotable for step times. This module takes the stamp, so every receipt (the
generation runner's, and the GPU job daemon's `zethus.gpu-job/1`) carries the same one.

    from cpu_load import CpuLoadSampler, recorded
    sampler = CpuLoadSampler().start()          # a daemon thread, one sample per second
    ...                                         # (the machine idles before the job: that window is the neighbours' load)
    sampler.mark("during_job")                  # the job is dispatched now
    ...
    sampler.mark("after_job")
    stamp = sampler.stop()                      # {"schema": "zethus.cpu_load/1", "windows": {...}, "processes": {...}}
    recorded(stamp)                             # True only for a stamp that actually measured something

The stamp (schema ``zethus.cpu_load/1``)
  logical_cpus, interval_s, seconds, samples, source ("GetSystemTimes" or "psutil")
  windows        {label: {n, seconds, mean_pct, max_pct, min_pct}}; a window runs from its mark to the next mark, and a
                 one-second sample belongs to the window that holds its midpoint (the sample a mark falls inside goes
                 to the side that has most of it). ``before_dispatch`` starts when the sampler does, so before the job it is the load of everything
                 else on the machine; ``during_job`` is the whole machine while the job ran (the job's own processes
                 included, so compare the two windows, and read ``processes`` to see who else was busy).
  processes      {basis, windows: {label: {seconds, seen, top: [{pid, name, cpu_pct}]}}}: for each window the processes
                 that used at least 1 % of a core, the busiest few, from the CPU seconds psutil reports at the window's
                 two ends (percent of ONE core; all cores = 100 x logical_cpus). A process that started inside the
                 window counts from zero; one that exited inside it is not seen (so this under-counts short compiles;
                 the machine-wide figure above does not). Omitted without psutil.
  error          present when the stamp could not be taken, and then ``recorded()`` is False. A stamp that cannot be
                 taken says why; it never fails the run it was meant to describe.

Reading is `GetSystemTimes` (kernel32, no dependency): the busy share of the interval between two reads of
(idle, kernel including idle, user), the same arithmetic as Task Manager's whole-machine figure.

    python tools/ops/cpu_load.py [--seconds 5]      # print a stamp for the next N seconds
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import statistics
import sys
import threading
import time

SCHEMA = "zethus.cpu_load/1"
FIRST_WINDOW = "before_dispatch"
JOB_WINDOW = "during_job"
PROCESS_FLOOR_PCT = 1.0            # a process below this share of one core over a window is not worth naming


# ------------------------------------------------------------------------------------------------- the reading
class _FileTime(ctypes.Structure):
    _fields_ = [("lo", ctypes.c_uint32), ("hi", ctypes.c_uint32)]


def _ft(value: "_FileTime") -> int:
    return (value.hi << 32) | value.lo


def read_system_times() -> tuple[int, int, int]:
    """(idle, kernel, user) in 100 ns units; kernel includes idle, as GetSystemTimes reports it."""
    if os.name == "nt":
        idle, kernel, user = _FileTime(), _FileTime(), _FileTime()
        if not ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
            raise OSError("GetSystemTimes failed")
        return _ft(idle), _ft(kernel), _ft(user)
    import psutil                                                  # the fallback off Windows
    t = psutil.cpu_times()
    scale = 1e7
    return int(t.idle * scale), int((t.system + t.idle) * scale), int((t.user + getattr(t, "nice", 0.0)) * scale)


def source_name() -> str:
    return "GetSystemTimes" if os.name == "nt" else "psutil"


def load_pct(prev: tuple[int, int, int], cur: tuple[int, int, int]) -> float | None:
    """Busy share of the interval between two readings, 0-100; None when the interval carries no time."""
    d_idle, d_kernel, d_user = (c - p for p, c in zip(prev, cur))
    total = d_kernel + d_user
    if total <= 0:
        return None
    return round(max(0.0, min(100.0, 100.0 * (total - d_idle) / total)), 1)


def psutil_sweep() -> dict:
    """{(pid, create_time): (name, cpu_seconds)} for every process that can be read right now (psutil)."""
    import psutil
    out = {}
    for proc in psutil.process_iter(["pid", "name", "cpu_times", "create_time"]):
        info = proc.info
        times = info.get("cpu_times")
        if times is None or info["pid"] == 0:                      # access denied: not ours to read; pid 0 is the idle "process"
            continue
        out[(info["pid"], round(info.get("create_time") or 0.0, 2))] = (info.get("name") or "?", times.user + times.system)
    return out


# ------------------------------------------------------------------------------------------------- windows
def window_stats(samples: list[tuple[float, float, float | None]], start: float, end: float) -> dict:
    """A sample is ``(t_from, t_to, pct)``, the load over the interval between two readings. It belongs to the window
    that holds its midpoint, so the one sample a mark falls inside goes to the side that has most of it."""
    vals = [pct for t0, t1, pct in samples if start <= (t0 + t1) / 2.0 < end and pct is not None]
    out = {"n": len(vals), "seconds": round(max(0.0, end - start), 2), "mean_pct": None, "max_pct": None, "min_pct": None}
    if vals:
        out.update(mean_pct=round(statistics.mean(vals), 1), max_pct=max(vals), min_pct=min(vals))
    return out


def summarise(samples: list[tuple[float, float, float | None]], marks: list[tuple[float, str]], t_end: float) -> dict:
    """One window per mark: from the mark to the next one (the last runs to t_end). Marks need not arrive sorted."""
    ordered = sorted(marks, key=lambda m: m[0])
    windows = {}
    for i, (t, label) in enumerate(ordered):
        nxt = ordered[i + 1][0] if i + 1 < len(ordered) else t_end
        windows[label] = window_stats(samples, t, nxt)
    return windows


def process_windows(snaps: list[tuple[float, str, dict]], top: int = 5) -> dict:
    """Per-window busiest processes from consecutive sweeps ``(t, label, {key: (name, cpu_seconds)})``.

    A window is the span from one sweep to the next, named by the first. A key absent from the earlier sweep started
    inside the window (counted from zero); a key absent from the later one exited inside it (not seen)."""
    ordered = sorted(snaps, key=lambda s: s[0])
    windows = {}
    for (t_a, label, before), (t_b, _next, after) in zip(ordered, ordered[1:]):
        span = t_b - t_a
        if span <= 0:
            continue
        rows = []
        for key, (name, cpu_s) in after.items():
            if key[0] == 0:                                          # pid 0 is "System Idle Process": idle time, not load
                continue
            base = before.get(key)
            used = cpu_s - (base[1] if base else 0.0)
            if used <= 0:
                continue
            pct = 100.0 * used / span
            if pct >= PROCESS_FLOOR_PCT:
                rows.append({"pid": key[0], "name": name, "cpu_pct": round(pct, 1)})
        rows.sort(key=lambda r: r["cpu_pct"], reverse=True)
        windows[label] = {"seconds": round(span, 2), "seen": len(after), "top": rows[:top]}
    return windows


def recorded(stamp) -> bool:
    """True only for a stamp that measured the machine before the job and during it (a stamp with an error is not one)."""
    if not isinstance(stamp, dict) or stamp.get("schema") != SCHEMA or stamp.get("error"):
        return False
    windows = stamp.get("windows")
    if not isinstance(windows, dict):
        return False

    def measured(label: str) -> bool:
        w = windows.get(label)
        if not isinstance(w, dict):
            return False
        mean = w.get("mean_pct")
        return isinstance(mean, (int, float)) and not isinstance(mean, bool) and (w.get("n") or 0) > 0

    return measured(FIRST_WINDOW) and measured(JOB_WINDOW)


# ------------------------------------------------------------------------------------------------- the sampler
class CpuLoadSampler:
    def __init__(self, interval_s: float = 1.0, reader=read_system_times, clock=time.monotonic, track_processes: bool = True,
                 top: int = 5, sweeper=None) -> None:
        self.interval_s = float(interval_s)
        self._reader = reader
        self._clock = clock
        self._top = top
        self._sweeper = (sweeper or psutil_sweep) if track_processes else None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._samples: list[tuple[float, float, float | None]] = []
        self._marks: list[tuple[float, str]] = []
        self._snaps: list[tuple[float, str, dict]] = []
        self._error: str | None = None
        self._proc_note: str | None = None
        self._t0 = clock()
        self._t_end: float | None = None

    # -- control
    def start(self) -> "CpuLoadSampler":
        self._t0 = self._clock()
        self._marks = [(0.0, FIRST_WINDOW)]
        self._thread = threading.Thread(target=self._run, name="cpu-load-sampler", daemon=True)
        self._thread.start()
        self._sweep(FIRST_WINDOW)                    # the thread is already sampling; a cold first sweep can take a while
        return self

    def elapsed(self) -> float:
        return self._clock() - self._t0

    def mark(self, label: str) -> None:
        """A window ends and the next one, named `label`, begins; the process sweep that closes the old one runs here."""
        with self._lock:
            self._marks.append((self._clock() - self._t0, label))
        self._sweep(label)

    def stop(self) -> dict:
        if self._t_end is not None:                                  # already stopped: the same stamp again
            return self.stamp()
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.interval_s + 3.0)
        self._t_end = self._clock() - self._t0
        self._sweep("end")
        return self.stamp()

    # -- the thread
    def _run(self) -> None:
        try:
            prev = self._reader()
        except Exception as exc:                                    # noqa: BLE001
            self._error = f"cannot read the machine's CPU times: {type(exc).__name__}: {exc}"
            return
        t_prev = self._clock() - self._t0
        next_t = self._clock() + self.interval_s
        while not self._stop.wait(max(0.0, next_t - self._clock())):
            try:
                cur = self._reader()
            except Exception as exc:                                # noqa: BLE001
                self._error = f"the CPU times became unreadable: {type(exc).__name__}: {exc}"
                return
            t_now = self._clock() - self._t0
            pct = load_pct(prev, cur)
            prev, t_from, t_prev = cur, t_prev, t_now
            with self._lock:
                self._samples.append((t_from, t_now, pct))
            next_t += self.interval_s

    def _sweep(self, label: str) -> None:
        if self._sweeper is None:
            return
        t = self._clock() - self._t0
        try:
            procs = self._sweeper()
        except Exception as exc:                                    # noqa: BLE001 - e.g. no psutil: the machine-wide figure stands
            self._proc_note = f"no per-process figures: {type(exc).__name__}: {exc}"
            self._sweeper = None
            return
        with self._lock:
            self._snaps.append((t, label, procs))

    # -- the stamp
    def stamp(self) -> dict:
        t_end = self._t_end if self._t_end is not None else self._clock() - self._t0
        with self._lock:
            samples, marks, snaps = list(self._samples), list(self._marks), list(self._snaps)
        out = {"schema": SCHEMA, "source": source_name(), "logical_cpus": os.cpu_count() or 0, "interval_s": self.interval_s,
               "seconds": round(t_end, 1), "samples": len(samples), "windows": summarise(samples, marks, t_end)}
        per_window = process_windows(snaps, self._top) if len(snaps) >= 2 else {}
        if per_window:
            out["processes"] = {"basis": "CPU seconds psutil reports at a window's two ends, in percent of one core "
                                         "(all cores = 100 x logical_cpus); a process that exited inside the window is not seen",
                                "windows": per_window}
        elif self._proc_note:
            out["processes"] = {"note": self._proc_note}
        if self._error:
            out["error"] = self._error
        elif not samples:
            out["error"] = "no sample was taken (the run ended before the first interval)"
        return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seconds", type=float, default=5.0)
    args = ap.parse_args()
    sampler = CpuLoadSampler().start()
    time.sleep(max(1.5, args.seconds))
    sampler.mark(JOB_WINDOW)
    time.sleep(1.5)
    print(json.dumps(sampler.stop(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

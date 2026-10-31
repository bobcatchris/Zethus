"""Z-203 probe: the worker pays the first process-table enumeration before it says it is ready.

A fresh worker's first `kill_orphan_workers` call enumerates the process table with cmdlines
(~2 s over this machine's ~440 processes; ~32 ms warm once psutil has the table). That call
used to be made by the serve loop before the first job, so the first job of a session carried
it inside POST-to-job_started. `serve()` now does one sweep before `worker_ready`; the
gateway waits for readiness before it serves, so the cost moves into startup, and the
per-job call stays as the warm re-check.

Proves, torch-free and card-free:
  A. `serve()` sweeps orphans exactly once BEFORE it emits `worker_ready`, excluding its own
     pid, and announces readiness afterwards - the ordering the fix depends on
  B. a sweep that raises does not stop the worker from becoming ready
  C. the per-job sweep is still in the serve loop (the source carries the call twice: once at
     startup, once before each job) - the fix moved the cost, it did not drop the check
  D. the cost being moved is the cold process-table enumeration: measured cold and warm in
     this fresh process and reported on the receipt (an observation, not a threshold - the
     machine's process count changes over time)

Run:  python tools/ops/probe_worker_startup.py
"""
from __future__ import annotations

import json
import os
import queue as _queue
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

try:
    sys.stdout.reconfigure(errors="backslashreplace")
except Exception:
    pass

results: list[dict] = []
measurements: dict = {}


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return ok


def section_measure() -> None:
    """D. the enumeration the fix moves: cold in this fresh process, warm right after."""
    import psutil
    t0 = time.perf_counter()
    first = len(list(psutil.process_iter(["pid", "cmdline", "ppid"])))
    cold = time.perf_counter() - t0
    t1 = time.perf_counter()
    second = len(list(psutil.process_iter(["pid", "cmdline", "ppid"])))
    warm = time.perf_counter() - t1
    measurements.update(processes=second, cold_enumeration_ms=round(cold * 1000.0, 1),
                        warm_enumeration_ms=round(warm * 1000.0, 1))
    print(f"       process table: {first}/{second} processes; first enumeration {cold * 1000.0:.0f} ms, "
          f"second {warm * 1000.0:.0f} ms", flush=True)
    check("D. the cold enumeration is the expensive one (the seconds the first job paid)",
          warm < cold, json.dumps(measurements))


def _serve_until_ready(worker_mod, raising: bool):
    """Run one EngineWorker.serve() in a thread with the sweep recorded; report what it saw."""
    calls: list[tuple] = []
    real_kill = worker_mod.kill_orphan_workers

    def recording_kill(exclude_pids=()):
        calls.append(tuple(exclude_pids))
        if raising:
            raise RuntimeError("probe: the sweep failed")
        return []

    worker_mod.kill_orphan_workers = recording_kill
    cmd_q, evt_q = _queue.Queue(), _queue.Queue()
    worker = worker_mod.EngineWorker(cmd_q, evt_q)
    worker.describe_gpu = lambda: {"gpu": "probe-fake", "vram_cap_mb": 0}
    worker._maybe_idle_vram_sample = lambda: None
    worker._maybe_idle_unload = lambda stop=None: None
    events: list[str] = []
    thread = threading.Thread(target=worker.serve, daemon=True)
    try:
        thread.start()
        calls_at_ready = None
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            try:
                event = evt_q.get(timeout=0.2)
            except _queue.Empty:
                continue
            events.append(str(event.get("event")))
            if event.get("event") == "worker_ready":
                calls_at_ready = list(calls)
                break
        cmd_q.put({"cmd": "shutdown"})
        thread.join(timeout=10.0)
        while True:                                   # the terminal event lands after the join
            try:
                events.append(str(evt_q.get_nowait().get("event")))
            except _queue.Empty:
                break
        return {"events": events, "calls_at_ready": calls_at_ready, "calls": list(calls),
                "stopped": not thread.is_alive(), "pid": os.getpid()}
    finally:
        worker_mod.kill_orphan_workers = real_kill


def section_serve() -> None:
    """A and B: one sweep before readiness, readiness survives a failed sweep."""
    from app.engine import worker as worker_mod

    saw = _serve_until_ready(worker_mod, raising=False)
    at_ready = saw["calls_at_ready"] or []
    check("A. serve() sweeps orphans before it announces worker_ready, and only once by then",
          at_ready == [tuple([saw["pid"]])] and saw["events"][:1] == ["worker_ready"],
          f"calls at readiness {at_ready}, events {saw['events']}")
    check("A2. the startup sweep excludes the worker's own pid (it is not its own orphan)",
          bool(at_ready) and at_ready[0] == (saw["pid"],), f"{at_ready} vs pid {saw['pid']}")
    check("A3. the worker still stops cleanly after announcing readiness",
          saw["stopped"] and "worker_stopped" in saw["events"], f"events {saw['events']}")

    failed = _serve_until_ready(worker_mod, raising=True)
    check("B. a sweep that raises does not stop the worker from becoming ready",
          "worker_ready" in failed["events"] and failed["stopped"],
          f"events {failed['events']}")


def section_source() -> None:
    """C. the per-job sweep is still in the serve loop - the fix moved the cost, not the check."""
    source = (ROOT / "backend" / "app" / "engine" / "worker.py").read_text(encoding="utf-8")
    calls = source.count("kill_orphan_workers(exclude_pids=(os.getpid(),))")
    check("C. the source carries the sweep twice: once at startup, once before every job",
          calls == 2, f"{calls} call(s) of kill_orphan_workers(exclude_pids=(os.getpid(),))")


def main() -> int:
    started = time.time()
    section_measure()
    section_serve()
    section_source()
    failed = [r for r in results if not r["pass"]]
    receipts = ROOT / "outputs" / "receipts"
    receipts.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    receipt = receipts / f"{stamp}_worker_startup.json"
    receipt.write_text(json.dumps({
        "task": "Z-203 first-job cost: the worker sweeps before it is ready",
        "agent": "ZCode-1: Agent-Bridge",
        "verdict": "PASS" if not failed else "FAIL",
        "checks": len(results), "failed": len(failed),
        "measurements": measurements,
        "duration_s": round(time.time() - started, 2), "results": results}, indent=2),
        encoding="utf-8")
    print(f"\n{len(results) - len(failed)}/{len(results)} checks PASS -> receipt {receipt.name}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

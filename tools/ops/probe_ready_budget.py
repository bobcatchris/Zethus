#!/usr/bin/env python
"""Z-418 probe: a worker that is alive but never reports ready is replaced once inside its start budget.

``ensure_worker`` started a process only when the old one was dead, so a worker that was alive and never sent ``worker_ready`` was waited on
for ever: every request waited its 25 s and answered 503 "engine worker unavailable", and the lifespan start had the same shape. Now a process
that has not reported ready within ``config.WORKER_READY_BUDGET_S`` of its start is stopped and one more is started (once per start), in
``ensure_worker`` for the request that waits and in ``watch_worker`` for the case nobody asks, with one ``worker_replaced`` event and one console
line; a second worker that does not report either is left running and the 503 says so by name.

The real ``GatewayState`` against stand-in worker processes (spawned through multiprocessing, no engine, no torch, no card). The plan for each
case says what each successive spawn does: ``never`` (alive, no worker_ready), ``ready`` (worker_ready at once), ``slow`` (ready after 0.8 s).

  A  never, ready  : ensure_worker answers True with a NEW pid; the first process is gone; one worker_replaced event naming the old pid, the
                     waited time and the budget; one console line; the counters reset once a worker is ready
  B  never, never  : exactly one replacement; the second process is left running; ensure_worker answers False and the 503 text names it
                     ("did not report ready within ... and neither did the one that replaced it")
  C  slow, inside the budget: no replacement, the same pid answers ready
  D  never, ready, with no request: watch_worker replaces it on its own (the lifespan start shape)
  E  budget 0 turns it off: the old behaviour (nothing replaced)
  F  mutants turn it red: the kill skipped (A: the first process survives), no replacement at all (A, D), the once-limit removed (B)

    python tools/ops/probe_ready_budget.py
"""
from __future__ import annotations

import asyncio
import contextlib
import io
import multiprocessing as mp
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
BUDGET_S = 1.5
SLOW_S = 0.8


def stand_in_entry(cmd_q, evt_q):
    """The stand-in worker: what it does is the plan's next entry, counted by the pid files in PROBE_RDY_DIR."""
    plan = os.environ["PROBE_RDY_PLAN"].split(",")
    spawn_dir = Path(os.environ["PROBE_RDY_DIR"])
    index = len(list(spawn_dir.iterdir()))
    (spawn_dir / str(os.getpid())).write_text(str(index), encoding="utf-8")
    mode = plan[min(index, len(plan) - 1)]
    if mode == "slow":
        time.sleep(SLOW_S)
    if mode in ("ready", "slow"):
        evt_q.put({"event": "worker_ready", "gpu": "stand-in", "pid": os.getpid()})
    while True:
        time.sleep(0.05)                          # alive until the gateway ends it


results: list[tuple[str, bool]] = []


def check(name: str, ok: bool, detail: str = "", quiet: bool = False) -> bool:
    if not quiet:
        results.append((name, bool(ok)))
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return bool(ok)


def pid_alive(pid: int) -> bool:
    try:
        import psutil
        return psutil.pid_exists(pid) and psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except Exception:
        return False


def load_gateway():
    if str(BACKEND) not in sys.path:
        sys.path.insert(0, str(BACKEND))
    from app import main
    main.kill_orphan_workers = lambda *a, **k: []          # the real sweep spares a live gateway's workers; this probe has none
    main.worker_entry = stand_in_entry
    return main


def spawned(spawn_dir: Path) -> list[int]:
    """The pids in the order they were started (each stand-in writes its own start index into its pid file)."""
    return [int(p.name) for p in sorted(spawn_dir.iterdir(), key=lambda p: int(p.read_text(encoding="utf-8") or 0))]


async def run_case(main, plan: str, *, budget: float = BUDGET_S, timeout: float = 8.0, watch_for: float = 0.0, mutant=None) -> dict:
    st = main.state
    spawn_dir = Path(tempfile.mkdtemp(prefix="rdy_", dir=ROOT / "Temp" if (ROOT / "Temp").is_dir() else None))
    os.environ["PROBE_RDY_PLAN"], os.environ["PROBE_RDY_DIR"] = plan, str(spawn_dir)
    main.config.WORKER_READY_BUDGET_S = budget
    st.proc, st.active_job_id, st.pending_settings, st.proc_started_at = None, None, None, None
    st.unready_replacements, st.worker_note = 0, ""
    st.hub.state["worker"] = None
    events: list[dict] = []
    real_broadcast = st.hub.broadcast_json

    async def recorder(evt):
        events.append(evt)
        await real_broadcast(evt)
    st.hub.broadcast_json = recorder
    real_replace = main.GatewayState.replace_unready_worker
    if mutant is not None:
        main.GatewayState.replace_unready_worker = mutant(real_replace)
    out = io.StringIO()
    try:
        t0 = time.monotonic()
        with contextlib.redirect_stdout(out):
            if watch_for:
                first_try = await st.ensure_worker(timeout=0.3)          # the lifespan shape: nobody waits for long
                first_pids = spawned(spawn_dir)
                watcher = asyncio.create_task(st.watch_worker())
                await asyncio.sleep(watch_for)
                watcher.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await watcher
                answer = st.hub.state.get("worker") is not None
            else:
                first_try, first_pids = None, []
                answer = await st.ensure_worker(timeout=timeout)
        pids = spawned(spawn_dir)
        await asyncio.sleep(0.3)
        return {"answer": answer, "first_try": first_try, "first_pids": first_pids, "pids": pids, "waited": time.monotonic() - t0,
                "alive": {p: pid_alive(p) for p in pids}, "events": [e for e in events if e.get("event") == "worker_replaced"],
                "console": [ln for ln in out.getvalue().splitlines() if ln.startswith("[worker]")], "detail": st.unavailable_detail(),
                "replacements": st.unready_replacements, "note": st.worker_note, "current": st.proc.pid if st.proc else None}
    finally:
        main.GatewayState.replace_unready_worker = real_replace
        st.hub.broadcast_json = real_broadcast
        for pid in spawned(spawn_dir):
            with contextlib.suppress(Exception):
                import psutil
                psutil.Process(pid).kill()
        if st.proc is not None:
            with contextlib.suppress(Exception):
                if st.proc.is_alive():
                    st.proc.kill()
                    await asyncio.to_thread(st.proc.join, 5)
        st.proc = None
        st.hub.state["worker"] = None


def mutant_skip_kill(real):
    async def wrapped(self):
        if self.proc is not None:
            self.proc.terminate = lambda: None          # the kill skipped: the first process stays
            self.proc.kill = lambda: None
        return await real(self)
    return wrapped


def mutant_no_replace(real):
    async def wrapped(self):
        return False
    return wrapped


def mutant_unlimited(real):
    async def wrapped(self):
        self.unready_replacements = 0                    # the once-limit removed: every overdue worker is replaced again
        return await real(self)
    return wrapped


def section_a(r: dict, quiet=False) -> bool:
    first = r["pids"][0] if r["pids"] else None
    ok = check("A. ensure_worker answers True once the replacement reports ready", r["answer"] is True and len(r["pids"]) == 2,
               f"answer={r['answer']} spawned={len(r['pids'])} in {r['waited']:.1f} s", quiet)
    ok &= check("A. the first process was stopped and the new one is the current worker", first is not None and not r["alive"].get(first, True)
                and r["current"] == (r["pids"][1] if len(r["pids"]) > 1 else None), f"first alive={r['alive'].get(first)} current={r['current']}", quiet)
    ev = r["events"]
    ok &= check("A. one worker_replaced event names the reason, the old pid, the wait and the budget",
                len(ev) == 1 and ev[0].get("reason") == "not_ready" and ev[0].get("old_pid") == first and ev[0].get("budget_s") == BUDGET_S
                and ev[0].get("waited_s", 0) >= BUDGET_S - 0.1, str(ev), quiet)
    ok &= check("A. one console line says it", len(r["console"]) == 1 and str(first) in r["console"][0], str(r["console"]), quiet)
    ok &= check("A. once a worker is ready the counters are clear", r["replacements"] == 0 and r["note"] == "", f"{r['replacements']} {r['note']!r}", quiet)
    return bool(ok)


def section_b(r: dict, quiet=False) -> bool:
    ok = check("B. exactly one replacement: two processes were started and the second is still running",
               len(r["pids"]) == 2 and len(r["events"]) == 1 and r["alive"].get(r["pids"][-1]) is True,
               f"spawned={len(r['pids'])} events={len(r['events'])} alive={r['alive']}", quiet)
    ok &= check("B. ensure_worker answers False", r["answer"] is False, str(r["answer"]), quiet)
    ok &= check("B. the 503 text names it", r["detail"].startswith("engine worker unavailable: ") and "neither did the one that replaced it" in r["detail"],
                r["detail"], quiet)
    return bool(ok)


def section_d(r: dict, quiet=False) -> bool:
    ok = check("D. nobody waited: the first try gave up", r["first_try"] is False and len(r["first_pids"]) == 1, f"{r['first_try']} {r['first_pids']}", quiet)
    ok &= check("D. watch_worker replaced the worker on its own and the new one is ready",
                r["answer"] is True and len(r["pids"]) == 2 and len(r["events"]) == 1, f"ready={r['answer']} spawned={len(r['pids'])} events={len(r['events'])}", quiet)
    return bool(ok)


def fresh_default_budget() -> float:
    """The default as a new interpreter reads it with the knob unset (the cases above set the live attribute)."""
    import subprocess
    env = {k: v for k, v in os.environ.items() if k != "ZETHUS_WORKER_READY_BUDGET_S"}
    out = subprocess.run([sys.executable, "-c", "import sys; sys.path.insert(0, sys.argv[1]); from app import config; print(config.WORKER_READY_BUDGET_S)", str(BACKEND)],
                         capture_output=True, text=True, env=env, timeout=60)
    return float(out.stdout.strip().splitlines()[-1])


def section_g(derive, default_budget: float, slowest: float, quiet=False) -> bool:
    """The default is the slowest measured start, doubled, rounded up to 30 s, never below 120 (Argon msg-262)."""
    ok = check("G. the measured slowest start (42 s) gives 120 s: 42 -> 84 -> 90 -> floor 120", derive(42.0) == 120.0 and slowest == 42.0,
               f"derive(42)={derive(42.0)} slowest={slowest}", quiet)
    ok &= check("G. a slower start moves it: 61 s -> 122 -> 150, 75 s -> 150, 76 s -> 180",
                [derive(61.0), derive(75.0), derive(76.0)] == [150.0, 150.0, 180.0], str([derive(61.0), derive(75.0), derive(76.0)]), quiet)
    ok &= check("G. a faster start never goes under the floor: 10 s -> 120", derive(10.0) == 120.0, str(derive(10.0)), quiet)
    ok &= check("G. the shipped default is that derivation (unless the knob is set)",
                os.environ.get("ZETHUS_WORKER_READY_BUDGET_S") is not None or default_budget == derive(slowest), f"default={default_budget}", quiet)
    return bool(ok)


async def main_async() -> None:
    main = load_gateway()
    print("== Z-418: a worker alive but never ready is replaced once inside its budget ==")
    r = await run_case(main, "never,ready")
    section_a(r)
    r = await run_case(main, "never,never", timeout=6.5)
    section_b(r)
    print("   the text a request gets after that: " + r["detail"])
    r = await run_case(main, "slow", budget=2.5)
    check("C. a slow start inside the budget is not replaced", r["answer"] is True and len(r["pids"]) == 1 and not r["events"],
          f"answer={r['answer']} spawned={len(r['pids'])} events={len(r['events'])}")
    r = await run_case(main, "never,ready", watch_for=5.0)
    section_d(r)
    r = await run_case(main, "never,ready", budget=0.0, timeout=3.0)
    check("E. budget 0 turns it off: nothing is replaced, the answer is False", r["answer"] is False and len(r["pids"]) == 1 and not r["events"],
          f"answer={r['answer']} spawned={len(r['pids'])}")
    from app import config as _cfg
    shipped = fresh_default_budget()
    section_g(_cfg.derive_worker_ready_budget_s, shipped, _cfg.WORKER_READY_SLOWEST_MEASURED_S)
    print("-- mutants: each must turn its section red --")
    r = await run_case(main, "never,ready", mutant=mutant_skip_kill)
    check("F. MUTANT [the kill skipped] turns A red", not section_a(r, quiet=True))
    r = await run_case(main, "never,ready", mutant=mutant_no_replace, timeout=4.0)
    check("F. MUTANT [no replacement at all] turns A red", not section_a(r, quiet=True))
    r = await run_case(main, "never,ready", watch_for=4.0, mutant=mutant_no_replace)
    check("F. MUTANT [no replacement at all] turns D red", not section_d(r, quiet=True))
    r = await run_case(main, "never,never", timeout=6.5, mutant=mutant_unlimited)
    check("F. MUTANT [the once-limit removed] turns B red", not section_b(r, quiet=True))
    import math
    check("F. MUTANT [not doubled] turns G red",
          not section_g(lambda x: max(120.0, math.ceil(float(x) / 30.0) * 30.0), shipped, 42.0, quiet=True))
    check("F. MUTANT [no floor] turns G red",
          not section_g(lambda x: math.ceil(2.0 * float(x) / 30.0) * 30.0, shipped, 42.0, quiet=True))
    check("F. MUTANT [not rounded up to 30 s] turns G red",
          not section_g(lambda x: max(120.0, 2.0 * float(x)), shipped, 42.0, quiet=True))


def main() -> int:
    asyncio.run(main_async())
    bad = [n for n, ok in results if not ok]
    print("ALL PASS" if not bad else f"FAILED: {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    mp.freeze_support()
    sys.exit(main())

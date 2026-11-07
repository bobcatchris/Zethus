#!/usr/bin/env python
"""Z-425 probe: a worker that ends inside a command-queue read must not deafen the next worker.

The gateway used to build one command queue and hand it to every worker it spawned. A multiprocessing queue's reader takes a
cross-process lock around each get(); the worker's command listener holds it almost all of its life. A process that ends inside
get() takes the lock with it (a Windows semaphore has no owner), and the next worker's listener then reads nothing: it still
sends worker_ready, so the gateway calls it healthy, while settings, jobs, cancel and probes all vanish. This probe makes the
exits for real (processes spawned through multiprocessing, no engine, no torch, no GPU) and then sends a command.

  Part 1  the old design  : ONE queue shared by two workers in a row. Terminate, kill and a fast exit are expected to POISON it;
                            the clean exit (stop, join the listener, return: what serve() does now) is expected to leave it
                            readable. This part is the reproduction: if nothing poisons the queue the fix is not demonstrated.
  Part 2  the fix         : the real GatewayState.ensure_worker with stand-in workers. Every exit style, then a replacement:
                            the replacement has fresh queues, reads the command, is re-sent the unapplied settings, and a claim
                            held by the dead worker is failed (not kept for a process that cannot hear).
  Part 3  cancel          : a worker that is alive but deaf. POST /api/v1/cancel releases the claim locally and the worker is
                            replaced; a later command is read.
  Part 4  mutant          : with _fresh_queues made a no-op the terminate case of part 2 must go red.

Each case prints the exit order the child used (stop.set -> join -> exit, with offsets), so the race can be read: an exit that
ends the process within about 0.1 s of stop.set() poisons the queue, a worker with HIP state tears down for seconds and usually
does not. The real worker's serve() joins the listener on every exit (worker.py finally), and the gateway gives each spawn fresh
queues, which covers the exits that never reach that line.

Hygiene only: the gateway's decisions against stand-in processes, not an engine run. Never touches the hardware lock, the worker
pid registry or a live gateway's workers (kill_orphan_workers is stubbed).

    python tools/ops/probe_cmdq_reader_exit.py [--reps N]
"""
from __future__ import annotations

import asyncio
import multiprocessing as mp
import os
import queue
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
STYLES = ("terminate", "kill", "fast_exit", "clean")
LISTENER_READ_S = 0.25
READ_WITHIN_S = 4.0


# ---- the stand-in worker (module level so a spawned child can import it) -----------------------------------------------------
_NOTE_LOCK = threading.Lock()


def _note(log: str, text: str) -> None:
    """One line, one write, under a lock: the stand-in's main thread ("ready") and its listener thread ("read settings") can write in the same
    millisecond, and two buffered appends on Windows interleave into a torn line that the log reader then cannot match (seen at 08:58)."""
    line = f"{os.getpid()} {time.monotonic():.4f} {text}\n".encode("utf-8")
    with _NOTE_LOCK:
        fd = os.open(log, os.O_WRONLY | os.O_APPEND | os.O_CREAT)
        try:
            os.write(fd, line)
        finally:
            os.close(fd)


def stand_in_entry(cmd_q, evt_q):
    """What worker.entry is to the gateway: a command listener thread on cmd_q.get(timeout=0.25), a main thread that waits for an
    exit request and ends the process the way the named style says. ``PROBE_CMDQ_DEAF`` makes the listener never read."""
    log = os.environ["PROBE_CMDQ_LOG"]
    flag_dir = Path(os.environ["PROBE_CMDQ_FLAGS"])
    deaf = os.environ.get("PROBE_CMDQ_DEAF") == "1"
    stop = threading.Event()

    def listener():
        while not stop.is_set():
            if deaf:
                time.sleep(LISTENER_READ_S)
                continue
            try:
                cmd = cmd_q.get(timeout=LISTENER_READ_S)
            except queue.Empty:
                continue
            _note(log, f"read {cmd.get('cmd')}")

    t = threading.Thread(target=listener, daemon=True)
    t.start()
    evt_q.put({"event": "worker_ready", "gpu": "stand-in", "pid": os.getpid()})
    _note(log, "ready")
    while not stop.is_set():
        style = next((s for s in ("fast_exit", "clean") if (flag_dir / s).exists()), None)
        if style is None:
            time.sleep(0.02)
            continue
        _note(log, f"order {style}: stop.set")
        stop.set()
        if style == "fast_exit":
            _note(log, "order fast_exit: os._exit, no join")
            os._exit(0)
        t.join(timeout=1.0)                       # clean: serve()'s finally, joined before the process ends
        _note(log, f"order clean: listener joined={not t.is_alive()}, return")
        return


# ---- helpers -----------------------------------------------------------------------------------------------------------------
results: list[tuple[str, bool]] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append((name, bool(ok)))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return ok


def read_log(log: Path) -> list[str]:
    return log.read_text(encoding="utf-8").splitlines() if log.exists() else []


def order_text(lines: list[str]) -> str:
    """The exit order the first worker used, from its own log, with offsets from stop.set."""
    orders = [ln.split(" ", 2) for ln in lines if " order " in ln]
    if not orders:
        return "(no order line: the process was ended from outside)"
    t0 = float(orders[0][1])
    return " -> ".join(f"{o[2].split(': ', 1)[-1]} (+{float(o[1]) - t0:.3f}s)" for o in orders)


def read_commands(log: Path, pid: int | None, cmd: str) -> bool:
    return any(ln.endswith(f"read {cmd}") and (pid is None or ln.startswith(f"{pid} ")) for ln in read_log(log))


def wait_read(log: Path, pid: int | None, cmd: str, timeout: float = READ_WITHIN_S) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if read_commands(log, pid, cmd):
            return True
        time.sleep(0.05)
    return False


def end_process(proc, style: str, flags: Path) -> None:
    """Make the exit the style names; for terminate and kill the process is ended from outside."""
    if style == "terminate":
        proc.terminate()
    elif style == "kill":
        proc.kill()
    else:
        (flags / style).touch()                   # the child's own main thread ends itself
    proc.join(10)


def new_case(base: Path, name: str) -> tuple[Path, Path]:
    flags = base / f"{name}.flags"
    flags.mkdir(parents=True, exist_ok=True)
    log = base / f"{name}.log"
    os.environ["PROBE_CMDQ_LOG"] = str(log)
    os.environ["PROBE_CMDQ_FLAGS"] = str(flags)
    os.environ.pop("PROBE_CMDQ_DEAF", None)
    return log, flags


# ---- part 1: one queue, two workers in a row ---------------------------------------------------------------------------------
def part1(base: Path, reps: int) -> dict[str, int]:
    print(f"\n== part 1: the old design, one queue shared by two workers in a row ({reps} run(s) per exit) ==")
    ctx = mp.get_context("spawn")
    poisoned: dict[str, int] = {}
    for style in STYLES:
        bad, order = 0, ""
        for rep in range(reps):
            log, flags = new_case(base, f"p1_{style}_{rep}")
            q, e = ctx.Queue(), ctx.Queue()
            first = ctx.Process(target=stand_in_entry, args=(q, e), daemon=True)
            first.start()
            e.get(timeout=60)
            time.sleep(0.4)                      # the listener is inside get()
            end_process(first, style, flags)
            for f in flags.iterdir():
                f.unlink()
            second = ctx.Process(target=stand_in_entry, args=(q, e), daemon=True)
            second.start()
            e.get(timeout=60)                    # worker_ready: the gateway would call this worker healthy
            q.put({"cmd": "ping"})
            if not wait_read(log, second.pid, "ping"):
                bad += 1
            order = order or order_text(read_log(log))
            second.terminate()
            second.join(5)
        poisoned[style] = bad
        print(f"   {style:<10} next worker never read the command in {bad}/{reps} run(s); exit order: {order}", flush=True)
    return poisoned


# ---- parts 2 to 4: the real gateway ------------------------------------------------------------------------------------------
def load_gateway():
    if str(BACKEND) not in sys.path:
        sys.path.insert(0, str(BACKEND))
    from app import main
    main.kill_orphan_workers = lambda *a, **k: []          # the real sweep spares a live gateway's workers; this probe has none
    main.worker_entry = stand_in_entry
    return main


async def gateway_case(main, base: Path, style: str, mutant: bool = False) -> dict:
    st = main.state
    log, flags = new_case(base, f"p2_{style}{'_mutant' if mutant else ''}")
    seen: list[dict] = []
    real_broadcast = st.hub.broadcast_json

    async def recorder(evt):
        seen.append(evt)
        await real_broadcast(evt)
    st.hub.broadcast_json = recorder
    st.proc, st.active_job_id, st.pending_settings = None, None, None
    st.hub.state["worker"] = None
    gen0 = st.queue_generation
    try:
        up = await st.ensure_worker(timeout=60)
        first = st.proc
        await asyncio.sleep(0.4)
        st.active_job_id = "probe-job"
        st.pending_settings = {"attention": "sage"}
        await asyncio.to_thread(end_process, first, style, flags)
        for f in flags.iterdir():
            f.unlink()
        st.hub.state["worker"] = None
        back = await st.ensure_worker(timeout=60)
        second = st.proc
        st.cmd_q.put({"cmd": "ping"})
        heard = await asyncio.to_thread(wait_read, log, second.pid if second else None, "ping")
        settings = await asyncio.to_thread(wait_read, log, second.pid if second else None, "settings", 2.0)
        return {"up": up, "back": back, "replaced": second is not None and first is not second, "heard": heard, "settings": settings,
                "generation": st.queue_generation - gen0, "claim_cleared": st.active_job_id is None,
                "claim_failed": any(e.get("event") == "job_failed" and e.get("job_id") == "probe-job" for e in seen),
                "order": order_text(read_log(log)), "log": read_log(log)}
    finally:
        st.hub.broadcast_json = real_broadcast
        if st.proc is not None and st.proc.is_alive():
            st.proc.terminate()
            await asyncio.to_thread(st.proc.join, 5)


async def cancel_case(main, base: Path) -> dict:
    st = main.state
    log, flags = new_case(base, "p3_cancel")
    st.proc, st.active_job_id, st.pending_settings = None, None, None
    st.hub.state["worker"] = None
    os.environ["PROBE_CMDQ_DEAF"] = "1"
    try:
        await st.ensure_worker(timeout=60)
        deaf_pid = st.proc.pid
        os.environ.pop("PROBE_CMDQ_DEAF", None)            # the replacement hears
        st.active_job_id = "probe-job-deaf"
        reply = await main.cancel(main.CancelRequest(job_id="probe-job-deaf"))
        for _ in range(400):                               # the background replacement: 3 s grace for the shutdown, then terminate
            if not st.recycling and st.proc is not None and st.proc.pid != deaf_pid and st.hub.state.get("worker") is not None:
                break
            await asyncio.sleep(0.05)
        st.cmd_q.put({"cmd": "ping"})
        heard = await asyncio.to_thread(wait_read, log, st.proc.pid, "ping")
        return {"reply": reply, "claim_cleared": st.active_job_id is None, "replaced": st.proc.pid != deaf_pid, "heard": heard}
    finally:
        os.environ.pop("PROBE_CMDQ_DEAF", None)
        if st.proc is not None and st.proc.is_alive():
            st.proc.terminate()
            await asyncio.to_thread(st.proc.join, 5)


async def gateway_parts(base: Path) -> None:
    main = load_gateway()
    print("\n== part 2: the real GatewayState.ensure_worker, every exit style, then a replacement ==")
    for style in STYLES:
        r = await gateway_case(main, base, style)
        print(f"   {style:<10} exit order: {r['order']}", flush=True)
        check(f"2. {style}: a replacement comes up on fresh queues and reads the command sent to it",
              r["up"] and r["back"] and r["replaced"] and r["heard"] and r["generation"] == 1,
              f"queue generation +{r['generation']}, ping read={r['heard']}")
        check(f"2. {style}: the settings the dead worker never applied are sent again and read", r["settings"], "" if r["settings"] else " | ".join(r["log"]))
        check(f"2. {style}: the claim the dead worker held is failed, not kept", r["claim_cleared"] and r["claim_failed"])

    print("\n== part 3: POST /api/v1/cancel against a worker that is alive but deaf ==")
    c = await cancel_case(main, base)
    check("3. no acknowledgement for a job that never started: the claim is released and the answer says so",
          c["reply"].get("status") == "cancelled_unstarted" and c["claim_cleared"], f"reply status {c['reply'].get('status')!r}")
    check("3. ...and the deaf worker is replaced by one that reads commands", c["replaced"] and c["heard"])

    print("\n== part 4: mutant, _fresh_queues made a no-op ==")
    real = main.GatewayState._fresh_queues

    async def noop(self):
        return None
    main.GatewayState._fresh_queues = noop
    try:
        m = await gateway_case(main, base, "terminate", mutant=True)
    finally:
        main.GatewayState._fresh_queues = real
    check("4. MUTANT [queues shared again] turns the terminate case red (the replacement never reads the command)",
          not m["heard"], f"ping read={m['heard']}")


def main_() -> int:
    reps = 3
    if "--reps" in sys.argv:
        reps = int(sys.argv[sys.argv.index("--reps") + 1])
    base = Path(tempfile.mkdtemp(prefix="cmdq_probe_", dir=os.environ.get("TEMP")))
    poisoned = part1(base, reps)
    check("1. the reproduction: terminate poisons a shared queue (otherwise the fix is not demonstrated)", poisoned["terminate"] == reps,
          f"{poisoned['terminate']}/{reps}")
    check("1. a kill poisons it too", poisoned["kill"] == reps, f"{poisoned['kill']}/{reps}")
    check("1. a fast exit (stop.set, then the process ends with no join) poisons it", poisoned["fast_exit"] >= 1,
          f"{poisoned['fast_exit']}/{reps}")
    check("1. the clean exit (stop, join the listener, return) leaves it readable", poisoned["clean"] == 0, f"{poisoned['clean']}/{reps}")
    asyncio.run(gateway_parts(base))
    worker_src = (BACKEND / "app" / "engine" / "worker.py").read_text(encoding="utf-8")
    finally_at = worker_src.index("listener.join(timeout=COMMAND_LISTENER_JOIN_S)")
    check("5. the real worker.serve() joins its command listener before it releases the hardware lock",
          finally_at < worker_src.index("self.lock.release()", finally_at) and "stop.set()" in worker_src[finally_at - 1500:finally_at])
    failed = [n for n, ok in results if not ok]
    print(f"\n{'ALL PASS' if not failed else 'FAILED'}  {len(results) - len(failed)}/{len(results)}"
          "  (hygiene only: the gateway's decisions against stand-in workers, not an engine run)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main_())

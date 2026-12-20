"""Z-416 probe: a Prompt+ job that is busy but silent keeps the gateway's wait alive.

Cursor measured a COLD Prompt+ after a worker respawn answering 504 "no progress for 90 s" after
106.7 s: the language model's weight load reports one stage and then nothing for as long as it takes,
and the gateway's wait (`TelemetryHub.await_progress`, idle bound 90 s) follows PROGRESS. The worker's
enhance job now runs under `worker._ProgressHeartbeat`: a side thread re-emits the job's last stage
every `ENHANCE_HEARTBEAT_S` seconds, stops when the job ends (normally or by an exception) and when the
cancel flag is seen. The gateway's bound is untouched.

The probe runs the real `EngineWorker._enhance_prompt_job` with the core's enhancer replaced by a
silent stand-in at the client's door (ZethusCoreClient; the job goes to the core or fails by name - the
Python writer it used to fall to is gone, handoff 2026-12-20), and feeds its events into a real
`TelemetryHub` waiting with an injected short idle bound (0.6 s against a 2.0 s silent load, heartbeat
0.1 s). Hygiene only: no model, no engine, no card.

  A  a silent load longer than the idle bound completes, and the beats name the stage the job is in
  B  the same load with no heartbeat is the defect: the idle bound fires and names that stage
  C  the bound still stands: a worker that stops speaking altogether (events dropped from 0.5 s on)
     ends at the idle bound, heartbeat thread or no
  D  a cancelled job stops beating at once (the load keeps running; no beat after the flag is seen)
  E  the heartbeat thread is gone when the job ends, normally and by an exception, and no beat follows
  F  the production interval is at most a third of the gateway's idle bound
  G  three mutants turn it red: never started (A), never stopped (E), blind to the cancel flag (D)

Run with backend\\.venv\\Scripts\\python.exe.
"""
from __future__ import annotations

import asyncio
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

results: list[bool] = []
STAGE = "Prompt+: loading the language model"


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return ok


def main() -> int:
    print("== Z-416: a silent Prompt+ load keeps the gateway's wait alive ==")
    from app.engine import worker
    from app.engine.ipc import ZethusCoreClient as real_client
    import app.engine.ipc as ipc_package
    from app.ws.telemetry import TelemetryHub

    def make_worker(emit):
        w = object.__new__(worker.EngineWorker)          # no queues, no GPU: only what the enhance job touches
        w.emit = emit
        w._core_guard, w._core_job = None, None          # the relay the job hands the client reads these; no core guard on a standalone job
        return w

    def silent_core(load_s: float, fail: bool = False):
        """The core's enhancer as a stand-in at the client's door: the one stage the real load says, then nothing for as long as it takes."""
        class Client:
            capabilities = {"commands": "generate,enhance_prompt,upscale,cancel"}

            @classmethod
            def connect(cls, timeout_s=None, **_more):
                return cls()

            def run_enhance_prompt(self, job, *, emit=None, cancel_flag=None, timeout_s=None):
                emit({"event": "stage_changed", "job_id": job.get("job_id"), "stage": STAGE})   # the one thing the real load says
                end = time.monotonic() + load_s
                while time.monotonic() < end:             # ... and then nothing, for as long as it takes
                    time.sleep(0.02)
                if fail:
                    raise ValueError("the load failed")
                return {"text": "a rewritten prompt", "seconds": load_s, "load_s": load_s, "tokens_generated": 0}

            def close(self):
                pass
        return Client

    async def scenario(*, load_s=2.0, interval=0.1, idle_s=0.6, drop_after=None, fail=False):
        """One enhance job against a real hub; returns (outcome, events, thread names alive afterwards)."""
        loop = asyncio.get_running_loop()
        hub = TelemetryHub()
        events: list[dict] = []
        t0 = time.monotonic()
        job = {"job_id": "job_h", "prompt": "p", "seed": 1, "family": "qwen21_turbo", "mode": "text"}

        def emit(evt):
            events.append(dict(evt))
            if drop_after is not None and time.monotonic() - t0 > drop_after:
                return                                     # a worker that went quiet: nothing reaches the hub
            asyncio.run_coroutine_threadsafe(hub.ingest(dict(evt)), loop)

        worker.ENHANCE_HEARTBEAT_S = interval
        ipc_package.ZethusCoreClient = silent_core(load_s, fail)
        w = make_worker(emit)
        flag = threading.Event()
        await hub.ingest({"event": "enhance_started", "job_id": "job_h", "stage": "queued"})   # as main.py does
        fut = loop.create_future()
        task = asyncio.ensure_future(asyncio.to_thread(w._enhance_prompt_job, job, flag))

        def done(t):
            if fut.done():
                return
            if t.exception() is not None:
                fut.set_exception(t.exception())
            else:
                fut.set_result(t.result())

        task.add_done_callback(done)
        try:
            outcome = ("result", await hub.await_progress("job_h", fut, idle_s=idle_s, ceiling_s=30.0))
        except RuntimeError as exc:
            outcome = ("gateway", str(exc))                # the hub's own idle or ceiling refusal
        except Exception as exc:                          # the job's own failure
            outcome = ("job", str(exc))
        try:
            await task                                    # let the stand-in finish: the cases do not leak into each other
        except Exception:
            pass
        await asyncio.sleep(0.05)
        alive = [t.name for t in threading.enumerate() if t.name == "enhance-heartbeat"]
        return outcome, events, alive

    async def cancel_scenario():
        events: list[dict] = []
        worker.ENHANCE_HEARTBEAT_S = 0.1
        ipc_package.ZethusCoreClient = silent_core(1.2)
        w = make_worker(lambda evt: events.append(dict(evt)))
        flag = threading.Event()
        task = asyncio.ensure_future(asyncio.to_thread(w._enhance_prompt_job, {"job_id": "job_c"}, flag))
        await asyncio.sleep(0.45)
        beats_before = sum(1 for e in events if e.get("heartbeat"))
        flag.set()
        await asyncio.sleep(0.25)                          # one interval and a half: any beat in flight lands now
        settled = sum(1 for e in events if e.get("heartbeat"))
        await asyncio.sleep(0.35)                          # the load is still running (1.2 s)
        after = sum(1 for e in events if e.get("heartbeat"))
        await task
        return beats_before, settled, after

    def beats(events):
        return [e for e in events if e.get("heartbeat")]

    async def cases(label: str):
        out, events, alive = await scenario()
        b = beats(events)
        check(f"{label}A. a 2.0 s silent load outlives the 0.6 s idle bound: the result arrives and the beats name the stage",
              out[0] == "result" and out[1].get("text") == "a rewritten prompt" and len(b) >= 10
              and all(STAGE in e["stage"] for e in b), f"{out[0]}, {len(b)} beats, e.g. {b[0]['stage'] if b else None!r}")
        before, settled, after = await cancel_scenario()
        check(f"{label}D. a cancelled job stops beating: none after the flag is seen, while the load still runs",
              before >= 3 and after == settled, f"{before} beats before the flag, {settled} then {after} after")
        out, events, alive = await scenario(load_s=0.5)
        n = len(beats(events))
        await asyncio.sleep(0.4)
        check(f"{label}E. the heartbeat thread is gone and silent when the job ends normally",
              alive == [] and len(beats(events)) == n, f"alive {alive}, beats {n} then {len(beats(events))}")
        out, events, alive = await scenario(load_s=0.5, fail=True)
        n = len(beats(events))
        await asyncio.sleep(0.4)
        check(f"{label}E. ...and when the job ends by an exception",
              out == ("job", "the load failed") and alive == [] and len(beats(events)) == n,
              f"{out}, alive {alive}, beats {n} then {len(beats(events))}")

    async def run_all():
        await cases("")

        # B. the defect itself: the same load, no heartbeat
        out, events, _ = await scenario(interval=1000.0)
        check("B. WITHOUT the heartbeat the same load trips the idle bound, naming the last stage (the 504)",
              out[0] == "gateway" and "no progress" in out[1] and "loading the language model" in out[1], str(out))

        # C. the bound stands for a worker that stopped speaking
        out, events, _ = await scenario(load_s=3.0, drop_after=0.5)
        check("C. a worker whose events stop reaching the hub still ends at the idle bound, heartbeat thread or not",
              out[0] == "gateway" and "no progress" in out[1], str(out))

        # F. the production setting against the gateway's own bound
        from app import main as gateway
        import importlib
        fresh = importlib.reload(worker)           # drop what the cases patched
        ipc_package.ZethusCoreClient = real_client
        check("F. the production heartbeat interval is at most a third of the gateway's idle bound",
              fresh.ENHANCE_HEARTBEAT_S * 3 <= gateway.ENHANCE_IDLE_S,
              f"{fresh.ENHANCE_HEARTBEAT_S} s against {gateway.ENHANCE_IDLE_S} s")
        return fresh

    asyncio.run(run_all())

    # G. mutants - each patched into the real class, then the case that must catch it
    async def mutants():
        cls = worker._ProgressHeartbeat

        original = cls.__enter__
        cls.__enter__ = lambda self: self                  # never started
        out, events, _ = await scenario()
        check("G. MUTANT: the heartbeat never started - the long silent load trips the idle bound (A's check would go red)",
              out[0] == "gateway", str(out))
        cls.__enter__ = original

        original = cls.__exit__
        cls.__exit__ = lambda self, *a: False              # never stopped
        out, events, alive = await scenario(load_s=0.5)
        n = len(beats(events))
        await asyncio.sleep(0.4)
        check("G. MUTANT: the heartbeat never stopped - the thread outlives the job and keeps beating (E's check would go red)",
              alive != [] and len(beats(events)) > n, f"alive {alive}, beats {n} then {len(beats(events))}")
        cls.__exit__ = original

        original = cls._cancelled
        cls._cancelled = lambda self: False                # blind to the cancel flag
        before, settled, after = await cancel_scenario()
        check("G. MUTANT: a heartbeat blind to the cancel flag keeps beating after it (D's check would go red)",
              after > settled, f"{settled} then {after}")
        cls._cancelled = original

    asyncio.run(mutants())

    passed = sum(results)
    print(f"\n{'ALL PASS' if passed == len(results) else 'FAILED'}  {passed}/{len(results)}  "
          "(hygiene only: the wait's behaviour against a silent stand-in, not a model load)")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    import os
    os._exit(code)          # the never-stopped mutant leaves daemon threads beating; do not wait for them

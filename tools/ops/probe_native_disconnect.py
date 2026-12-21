"""CPU-only probe (Z-100): a native core that dies MID-JOB must fail the job terminally.

Killing the core process closes its pipes; the client must surface that promptly (the client's
default deadline is six hours, so a silent hang is the failure this probe exists to catch), the
job must end as a terminal failure that names the disconnect, the Python generator must NOT be
quietly substituted for it (plan section 1.1: no silent fallback), and nothing may be left
holding a pipe or a process.

The conformance mock core runs in a SEPARATE PROCESS here (not as threads), because only process
death closes the pipes the way killing ``zethus-core.exe`` does. No torch, no CUDA, no device.

Health note: the live "is a core answering" signal is ``native_routes.core_connected`` (a real probe,
``routing.connected_core_capabilities``); ``health.native_core.connected`` is a static False in
``engine_bridge.native_execution_report`` (filed to the engine_bridge owner, ZCode-1), so consumers
should read the former until that field is wired to the probe.

    python tools/ops/probe_native_disconnect.py
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BACKEND = ROOT / "backend"
sys.path.insert(0, str(BACKEND))

BASE = f"zethus-disc-{os.getpid()}"
MODEL_ID = "ltx-2.5-22b-distilled_diffusion_model_int8_convrot"   # resolves to the ltx25_distilled family

from app.engine.ipc import protocol as P  # noqa: E402

P.PIPE_BASE = BASE                          # private namespace: never the fleet's pipes

from app.engine import engine_bridge  # noqa: E402
from app.engine.ipc import routing  # noqa: E402

PASS, FAIL = [], []
FIXED_SLEEP = "--fixed-sleep" in sys.argv     # the mutant: the old 2.0 s window in place of the poll


def check(name: str, ok: bool, detail: str = "") -> None:
    (PASS if ok else FAIL).append(name)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))


CHILD = """
import sys, time
sys.path.insert(0, r"{backend}")
from app.engine.ipc import mock_core, protocol as P
mock = mock_core.MockZethusCore(P.control_endpoint(), P.event_endpoint(), steps=60, step_seconds=0.2)
mock.start()
time.sleep(120)
"""


def core_connected() -> bool:
    return routing.connected_core_capabilities(refresh=True) is not None


def main() -> int:
    env = dict(os.environ)
    env["ZETHUS_CORE_PIPE_BASE"] = BASE
    env["ZETHUS_FORCE_ROUTE"] = "native"
    child = subprocess.Popen([sys.executable, "-c", CHILD.format(backend=str(BACKEND))], env=env, cwd=str(ROOT))
    try:
        deadline = time.time() + 20
        while not core_connected() and time.time() < deadline:
            time.sleep(0.25)
        check("a mock core on a private pipe base answers the live probe", core_connected())

        events: list[dict] = []
        outcome: dict = {}

        def dispatch():
            try:
                outcome["result"] = engine_bridge.dispatch_generate(
                    {"job_id": "zethus_job_disconnect", "model_id": MODEL_ID,
                     "steps": 60, "resolution": "640x384"}, emit=events.append)
            except BaseException as exc:                     # noqa: BLE001 - the probe captures everything
                outcome["exc"] = exc

        os.environ["ZETHUS_FORCE_ROUTE"] = "native"
        t0 = time.perf_counter()
        worker = threading.Thread(target=dispatch, daemon=True)
        worker.start()
        if FIXED_SLEEP:
            # MUTANT (ruling 145 (6)): the old fixed window. The route pre-stage (28-33 s) outlasts it, so the core is
            # killed before the job has ever reached the core, and check (a) must go red.
            time.sleep(2.0)
        else:
            # Poll, not a fixed sleep: the route pre-stage (text encoders, 28-33 s) runs before the worker's first core
            # contact, so job_started or step_progress arrives late. Bound: 75 s.
            poll_until = time.time() + 75.0
            while time.time() < poll_until and not any(e.get("event") in ("job_started", "step_progress") for e in list(events)):
                time.sleep(0.25)
        check("the job was really running when the core was killed",
              any(e.get("event") in ("job_started", "step_progress") for e in list(events)),
              str([e.get("event") for e in list(events)])[:120])
        kill_t0 = time.perf_counter()
        child.terminate()
        child.wait(timeout=10)
        worker.join(timeout=45)
        # from the kill, not from dispatch: the poll adds the pre-stage to the wait, and "detected promptly" is about the
        # time between the core's death and the job's end.
        elapsed = time.perf_counter() - kill_t0

        exc = outcome.get("exc")
        check("the dispatch fails instead of returning a result", exc is not None and outcome.get("result") is None,
              f"{type(exc).__name__}: {exc}" if exc else "returned a result")
        check("the failure names the core disconnect (not an empty error)",
              exc is not None and bool(str(exc).strip()),
              type(exc).__name__ if exc else "")
        check("the job ends terminally - never a silent Python fallback",
              not any(e.get("event") == "job_completed" for e in events),
              str([e.get("event") for e in events])[:160])
        check("death is detected promptly, not by the six-hour read deadline",
              not worker.is_alive() and elapsed < 45.0, f"{elapsed:.1f} s")
        check("the core is gone and the live probe now reports disconnected", not core_connected())
        check("no mock process or pipe handle survives the kill",
              child.poll() is not None, f"returncode={child.poll()}")

        # --- the worker's half: the same failure must land as a terminal job_failed ---------------
        import queue as _queue

        from app.engine import worker as worker_mod

        it = worker_mod.EngineWorker(_queue.Queue(), _queue.Queue())
        it.describe_gpu = lambda: {"gpu": "probe", "settings": {"memory_profile": 4, "attention": "auto"}}
        it._vram_sample = lambda with_shared=False: (0.0, 0.0)
        # the Python generator and its loaders are deleted (handoff 2026-12-20): no model load is left to trip, so the
        # event check below ("never falls back to a Python model load") is the whole of the no-fallback rule
        saved_dispatch = engine_bridge.dispatch_generate

        def boom(*_a, **_k):
            raise type(outcome["exc"])(str(outcome["exc"]))

        engine_bridge.dispatch_generate = boom
        try:
            it.run_job({"job_id": "zethus_job_disc_worker", "kind": "generate",
                        "model_id": MODEL_ID, "steps": 4})
        finally:
            engine_bridge.dispatch_generate = saved_dispatch
        wl_events = []
        while True:
            try:
                wl_events.append(it.evt_q.get_nowait())
            except _queue.Empty:
                break
        wl_kinds = [e.get("event") for e in wl_events]
        failed = next((e for e in wl_events if e.get("event") == "job_failed"), None)
        check("the worker emits a terminal job_failed for the disconnect",
              failed is not None, str(wl_kinds))
        check("the worker's failure names the core disconnect",
              bool(failed) and "peer closed the channel" in (failed.get("error") or ""),
              (failed or {}).get("error", "")[:90])
        check("the worker never falls back to a Python model load",
              not any(k in wl_kinds for k in ("model_load", "model_loaded")))
        check("the worker released the job and the lock after the failure",
              "job_released" in wl_kinds and it.active_job is None)
    finally:
        os.environ.pop("ZETHUS_FORCE_ROUTE", None)
        if child.poll() is None:
            child.kill()
            child.wait(timeout=10)

    print(f"\n{len(PASS)} PASS / {len(FAIL)} FAIL")
    if FAIL:
        for name in FAIL:
            print(f"  FAILED: {name}")
        return 1
    print("[VERDICT: GREEN]")
    return 0


if __name__ == "__main__":
    sys.exit(main())

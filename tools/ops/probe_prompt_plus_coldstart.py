"""Unit probe (asyncio test): verifies that ensure_worker() awaits worker_ready before returning (Z-162).

Eliminates the cold-start race where commands (e.g. POST /api/v1/prompt/enhance) were dispatched
to a worker that had not finished booting or initializing its listener thread.
"""
from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.main import GatewayState, kill_orphan_workers


async def run_coldstart_test():
    state = GatewayState()
    state.hub.event_tap = state.on_event

    print("[test] starting event pump...")
    pump_task = asyncio.create_task(state.hub.pump(state.evt_q))
    state.pump_task = pump_task

    try:
        print("[test] calling ensure_worker() on cold state...")
        t0 = time.monotonic()
        ready = await state.ensure_worker(timeout=25.0)
        dt = time.monotonic() - t0

        assert ready is True, "ensure_worker() must return True"
        assert state.worker_alive() is True, "worker process must be alive"
        assert state.hub.state.get("worker") is not None, "hub.state['worker'] must be populated on return"

        worker_info = state.hub.state["worker"]
        assert worker_info.get("event") == "worker_ready", f"expected worker_ready event, got {worker_info.get('event')}"
        print(f"PASS  cold-start ensure_worker() returned ready in {dt:.2f}s with worker PID {worker_info.get('pid')}")

        # Immediate follow-up call should be instantaneous (0 ms)
        t1 = time.monotonic()
        ready_warm = await state.ensure_worker(timeout=5.0)
        dt_warm = time.monotonic() - t1
        assert ready_warm is True, "warm ensure_worker() must return True"
        assert dt_warm < 0.05, f"warm check must be < 50ms, took {dt_warm * 1000:.1f}ms"
        print(f"PASS  warm ensure_worker() check took {dt_warm * 1000:.2f}ms")

        return 0
    finally:
        if state.worker_alive():
            state.cmd_q.put({"cmd": "shutdown"})
            state.proc.join(timeout=5)
            if state.proc.is_alive():
                state.proc.terminate()
        if state.pump_task is not None and not state.pump_task.done():
            state.pump_task.cancel()
        state.lock.release()
        kill_orphan_workers()


def main() -> int:
    return asyncio.run(run_coldstart_test())


if __name__ == "__main__":
    sys.exit(main())

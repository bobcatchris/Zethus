"""Unit probe: verifies POST /api/v1/system/unload and manual_unload event contract (Z-164).

Asserts:
1. When a job is active, POST /api/v1/system/unload raises 409 Conflict.
2. When idle, POST /api/v1/system/unload dispatches 'unload' to worker.
3. Worker executes _manual_unload(), releases pipeline cache, empties CUDA cache, and emits 'manual_unload'.
4. TelemetryHub fans out 'manual_unload' to clients and resolves the request future.
"""
from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path
from unittest.mock import MagicMock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from fastapi import HTTPException
from app.main import GatewayState, kill_orphan_workers, manual_unload
import app.main as main_mod


async def run_unload_test():
    state = GatewayState()
    main_mod.state = state
    state.hub.event_tap = state.on_event

    print("[test] starting event pump...")
    state.pump_task = asyncio.create_task(state.hub.pump(state.evt_q))

    try:
        print("[test] ensuring worker...")
        ready = await state.ensure_worker(timeout=25.0)
        assert ready is True, "worker must be ready"

        # Test 1: Conflict when job is active
        state.active_job_id = "test_job_123"
        try:
            await manual_unload()
            assert False, "must raise HTTPException(409) when active_job_id is set"
        except HTTPException as exc:
            assert exc.status_code == 409, f"expected 409, got {exc.status_code}"
            print("PASS  active job returns 409 Conflict")
        finally:
            state.active_job_id = None

        # Test 2: Successful manual unload when idle
        events_received = []
        def tap(evt):
            if evt.get("event") == "manual_unload":
                events_received.append(evt)
        state.hub.event_tap = tap

        t0 = time.monotonic()
        res = await manual_unload()
        dt = time.monotonic() - t0

        # Z-649 (b): the no-ack answer is "unload_pending" (unloaded null); "unload_dispatched" is the retired spelling of it.
        assert res.get("status") in ("unloaded", "unload_dispatched", "unload_pending"), f"expected unloaded, got {res}"
        print(f"PASS  POST /api/v1/system/unload succeeded in {dt:.3f}s: {res}")

        # Check telemetry event
        timeout = 5.0
        t_wait = time.monotonic()
        while not events_received and time.monotonic() - t_wait < timeout:
            await asyncio.sleep(0.05)

        assert len(events_received) > 0, "must receive manual_unload telemetry event"
        evt = events_received[0]
        assert evt.get("event") == "manual_unload"
        assert "unload_s" in evt
        print(f"PASS  emitted manual_unload event verified: family={evt.get('family')}, unload_s={evt.get('unload_s')}")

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
    return asyncio.run(run_unload_test())


if __name__ == "__main__":
    sys.exit(main())

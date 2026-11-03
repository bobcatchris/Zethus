"""Z-387: the enhancer's wait follows progress, and the three endings are the only three.

A flat 120 s deadline cancelled an enhancer whose first stage was a Triton compile that ran about
six minutes and **kept going after the gateway gave up**. The settled design (00:41): an **idle**
bound of 90 s without an event for the job, under a **ceiling** of 900 s, with the last stage named
in the refusal.

The probe drives `TelemetryHub.await_progress` with real events and fake futures - no worker, no
gateway, no card:

  A  events keep arriving -> the result is returned (a six-minute compile would survive)
  B  events stop -> the idle bound fires, and the sentence names the last stage
  C  events stop but the ceiling is reached first -> the ceiling is named, not the idle bound
  D  the result arrives immediately -> returned without waiting for any event

    python tools/ops/probe_enhance_wait.py
"""
from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

results: list[dict] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return ok


def hub_with_events(stages: list[str], gap_s: float):
    """A hub fed one stage event every `gap_s` seconds, in a background task."""
    from app.ws.telemetry import TelemetryHub

    hub = TelemetryHub()
    stop = asyncio.Event()

    async def pump():
        for stage in stages:
            if stop.is_set():
                return
            await asyncio.sleep(gap_s)
            await hub.ingest({"event": "stage_changed", "job_id": "job_x", "stage": stage})

    return hub, pump(), stop


async def run_cases() -> None:
    # A. progress keeps arriving far beyond the idle bound: the result is still returned
    hub, pump_task, stop = hub_with_events(["loading", "compiling", "writing", "writing more"], 0.6)
    fut = asyncio.get_running_loop().create_future()

    async def resolve_later():
        await asyncio.sleep(2.4)          # four events at 0.6 s
        if not fut.done():
            fut.set_result({"text": "a rewritten prompt", "seconds": 30.0})

    asyncio.ensure_future(pump_task)
    asyncio.ensure_future(resolve_later())
    got = await hub.await_progress("job_x", fut, idle_s=1.0, ceiling_s=30.0)
    stop.set()
    check("A. events that keep arriving outlive the idle bound and the result is returned",
          got.get("text") == "a rewritten prompt", str(got)[:100])

    # B. events stop: the idle bound fires and names the last stage
    hub2, pump2, stop2 = hub_with_events(["loading", "compiling"], 0.2)
    fut2 = asyncio.get_running_loop().create_future()
    asyncio.ensure_future(pump2)
    started = time.monotonic()
    try:
        await hub2.await_progress("job_x", fut2, idle_s=0.8, ceiling_s=30.0)
        check("B. silence ends the wait", False, "no exception")
    except RuntimeError as exc:
        stop2.set()
        elapsed = time.monotonic() - started
        check("B. silence fires the IDLE bound (not the ceiling) and names the last stage",
              "no progress" in str(exc) and "compiling" in str(exc) and elapsed < 5.0,
              f"{elapsed:.1f} s: {exc}")
    if not fut2.done():
        fut2.cancel()

    # C. the ceiling wins when it is shorter than the idle bound would allow
    hub3 = __import__("app.ws.telemetry", fromlist=["TelemetryHub"]).TelemetryHub()
    fut3 = asyncio.get_running_loop().create_future()
    try:
        await hub3.await_progress("job_y", fut3, idle_s=90.0, ceiling_s=0.9)
        check("C. the ceiling ends the wait", False, "no exception")
    except RuntimeError as exc:
        check("C. the CEILING is named when it is reached first",
              "still running after" in str(exc), str(exc)[:110])
    if not fut3.done():
        fut3.cancel()

    # D. an instant result needs no event at all
    hub4 = __import__("app.ws.telemetry", fromlist=["TelemetryHub"]).TelemetryHub()
    fut4 = asyncio.get_running_loop().create_future()
    fut4.set_result({"text": "fast"})
    got4 = await hub4.await_progress("job_z", fut4, idle_s=1.0, ceiling_s=5.0)
    check("D. a result that is already there is returned without waiting for an event",
          got4.get("text") == "fast")


def main() -> int:
    asyncio.run(run_cases())
    failed = [r for r in results if not r["pass"]]
    receipts = ROOT / "outputs" / "receipts"
    receipts.mkdir(parents=True, exist_ok=True)
    receipt = receipts / f"{time.strftime('%Y%m%d-%H%M%S')}_z387_enhance_wait.json"
    receipt.write_text(json.dumps({"task": "Z-387 the enhancer's wait follows progress",
                                   "agent": "ZCode-1: Agent-Bridge",
                                   "verdict": "PASS" if not failed else "FAIL",
                                   "checks": len(results), "failed": len(failed), "results": results},
                                  indent=2), encoding="utf-8")
    print(f"\n{len(results) - len(failed)}/{len(results)} checks PASS -> receipt {receipt.name}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

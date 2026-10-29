"""CPU-only: feed the events the core really sent (a session's tap file) through the gateway's own telemetry hub.

usage: hub_replay.py <events_tap.jsonl>
For every event: the repo's own TelemetryHub.ingest, guarded, with the exception named if it raises. This is what the
hub's pump does with each worker event, minus the multiprocessing queue; an event that raises here would have killed
the pump in the live gateway (Z-137). Ends with the job record the hub would serve for GET /api/v1/jobs/<id>.
The tap file is written by session.ps1 -WithShim (ZETHUS_REHEARSAL_EVENT_TAP)."""
import asyncio
import json
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "backend"))
from app.ws.telemetry import TelemetryHub  # noqa: E402


async def main(path: str) -> int:
    hub = TelemetryHub()
    failures = 0
    count = 0
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            event = json.loads(line)["event"]
            count += 1
            try:
                await hub.ingest(event)
            except Exception as exc:  # noqa: BLE001
                failures += 1
                print(f"[RAISES] event #{count} {event.get('event')!r} (keys {sorted(event)[:8]}): {type(exc).__name__}: {exc}")
                if failures <= 2:
                    traceback.print_exc()
    print(f"{count} events replayed, {failures} raised")
    for job_id, record in hub.job_status.items():
        shown = {k: v for k, v in record.items() if k != "result"}
        print(f"job record {job_id}: {json.dumps(shown, default=str)[:400]}")
        if record.get("result"):
            print(f"  result keys: {sorted(record['result'])}")
    return 1 if failures else 0


sys.exit(asyncio.run(main(sys.argv[1])))

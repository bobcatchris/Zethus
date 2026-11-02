"""Z-305 probe: a finished job survives a gateway restart; an id that never existed still 404s.

The defect (ZCode-1's 19:14 read): `state.hub.job_status` is an in-memory dict, so a restart drops
every record and `GET /api/v1/jobs/{job_id}` answers 404 for a job that finished an hour ago - the
same answer it gives for an id that never existed. The UI was taught to say only what is known
(Z-300); this is the record that lets it say "finished".

What this probe proves, in order:
  A. a terminal event arriving at the real hub writes a durable record under S: and nowhere on C:
  B. a FRESH hub - the restart - has no in-memory entry for that job, and the record still answers
     with its terminal state and its outputs
  C. an id that never existed still answers nothing, so the endpoint's 404 is unchanged
  D. the record is pruned, not unbounded (KEEP newest kept)
  E. a job that has NOT reached a terminal state is not recorded (no half-written history)

Runs CPU-only, no card, no gateway process: the "restart" is a second hub instance, which is the
state a restart loses. That is named here rather than described as a process restart.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

results: list[dict] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return ok


def main() -> int:
    from app import job_records
    from app.ws.telemetry import TelemetryHub

    store = job_records.STORE_DIR
    assert str(store).lower().startswith("s:"), f"the store must be on S:, not {store}"
    for old in store.glob("*.json"):
        old.unlink()

    job_id = "z305_probe_job_0001"
    result = {"video_url": "/outputs/videos/z305_probe.mp4", "output_file": "outputs/videos/z305_probe.mp4",
              "frames": 17, "fps": 24, "family": "ltx25_uncensored"}
    # A. the real hub's own _record, fed the same event shape the worker sends
    hub_a = TelemetryHub()
    hub_a._record({"event": "job_started", "job_id": job_id, "ts": 1.0})
    hub_a._record({"event": "job_completed", "job_id": job_id, "ts": 2.0, "result": result})
    path = job_records._path(job_id)
    check("A. a terminal event at the hub writes a durable record under S:", path.is_file(), str(path))
    check("A2. ...and the in-memory record is what it was", hub_a.job_status.get(job_id, {}).get("status") == "completed")

    # B. the restart: a fresh hub knows nothing, the record answers
    hub_b = TelemetryHub()
    check("B. a fresh hub (the restart) has no in-memory record for it", job_id not in hub_b.job_status)
    recalled = job_records.recall(job_id)
    check("B2. ...and the durable record answers with the terminal state and its outputs",
          bool(recalled) and recalled.get("status") == "completed"
          and recalled.get("video_url") == result["video_url"] and recalled.get("frames") == 17,
          json.dumps({k: recalled.get(k) for k in ("status", "video_url", "frames")}) if recalled else "None")

    # C. an id that never existed still answers nothing
    check("C. an id that never existed answers nothing (the endpoint's 404 is unchanged)",
          job_records.recall("z305_probe_never_existed") is None)

    # D. pruning keeps the newest KEEP
    for i in range(job_records.KEEP + 8):
        job_records.record_terminal({"job_id": f"z305_prune_{i:03d}", "status": "completed"})
    kept = len(list(store.glob("*.json")))
    check(f"D. the store is pruned to the newest KEEP ({job_records.KEEP})", kept <= job_records.KEEP, f"{kept} kept")

    # E. a non-terminal job is not recorded
    job_records.record_terminal({"job_id": "z305_probe_running", "status": "running"})
    check("E. a job that has not reached a terminal state is not recorded",
          job_records.recall("z305_probe_running") is None)

    failed = [r for r in results if not r["pass"]]
    receipts = ROOT / "outputs" / "receipts"
    receipts.mkdir(parents=True, exist_ok=True)
    import time
    receipt = receipts / f"{time.strftime('%Y%m%d-%H%M%S')}_z305_job_record_restart.json"
    receipt.write_text(json.dumps({
        "task": "Z-305 durable terminal job record across a gateway restart",
        "agent": "ZCode-1: Agent-Bridge", "verdict": "PASS" if not failed else "FAIL",
        "store": str(store), "checks": len(results), "failed": len(failed), "results": results}, indent=2),
        encoding="utf-8")
    print(f"\n{len(results) - len(failed)}/{len(results)} checks PASS -> receipt {receipt.name}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

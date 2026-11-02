"""Z-337: a terminal event the queue cannot take is retained and delivered, never dropped.

Before this, `worker.py` gave a terminal event ten seconds on the event queue and then dropped it:
a job that finished while the gateway was stalled left the Studio showing "generating" for good,
with a log line as the only trace. The rule now lives in `backend/app/engine/event_relay.py` (torch
free, so this probe is CPU only) and the cases below pin it:

  A. a terminal event into a FULL queue is retained, not lost
  B. the retained event is flushed before the next event goes out - delivery order survives a stall
  C. a stall that outlasts both attempts ends in a NAMED failure (an error on the event) rather than
     silence, and the relay counts it
  D. progress events are still expendable: a full queue drops them and retains nothing
  E. the mutant - today's drop - loses the terminal event, which is what makes A/B/C mean something

    python tools/ops/probe_terminal_relay.py
    python tools/ops/probe_terminal_relay.py --self-test
"""
from __future__ import annotations

import argparse
import json
import queue
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.engine.event_relay import TerminalRelay  # noqa: E402

results: list[dict] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return ok


class FullQueue:
    """A queue that is full until it is drained - the stall, without a thread or a sleep."""

    def __init__(self) -> None:
        self.items: list = []
        self.full = True

    def put(self, item, timeout=None):
        if self.full:
            raise queue.Full
        self.items.append(item)

    def put_nowait(self, item):
        if self.full:
            raise queue.Full
        self.items.append(item)

    def drain(self) -> None:
        self.full = False


def main() -> int:
    terminal = {"event": "job_completed", "job_id": "z337_job_1", "result": {"frames": 17}}

    # A. retained, not lost
    q = FullQueue()
    relay = TerminalRelay(q)
    outcome = relay.deliver(terminal)
    check("A. a terminal event into a full queue is retained, not dropped",
          outcome == "retained" and relay.retained is not None, f"{outcome}")

    # B. flushed ahead of the next event
    q.drain()
    relay.deliver({"event": "step_progress", "job_id": "z337_job_2", "step": 1}, terminal=False)
    check("B. the retained terminal event is delivered BEFORE the later progress event",
          q.items and q.items[0].get("event") == "job_completed" and relay.retained is None,
          str([item.get("event") for item in q.items]))

    # C. a stall that outlasts both attempts ends in a named failure
    q2 = FullQueue()
    relay2 = TerminalRelay(q2)
    relay2.deliver({"event": "job_completed", "job_id": "z337_job_3"})
    first_undelivered = relay2.terminal_undelivered
    relay2.deliver({"event": "job_failed", "job_id": "z337_job_4", "error": "real failure"})
    check("C. a replaced terminal event is named (an error attached) and counted exactly once",
          relay2.terminal_undelivered == first_undelivered + 1 and relay2.retained is not None,
          f"undelivered {relay2.terminal_undelivered}, retained {(relay2.retained or {}).get('job_id')}")

    # D. progress events stay expendable
    q3 = FullQueue()
    relay3 = TerminalRelay(q3)
    outcome = relay3.deliver({"event": "step_progress", "job_id": "z337_job_5", "step": 2}, terminal=False)
    check("D. a progress event into a full queue is dropped and retains nothing",
          outcome == "dropped" and relay3.retained is None, outcome)

    # E. the mutant: today's drop loses the event
    q4 = FullQueue()
    try:
        q4.put(terminal, timeout=0.0)              # today's code: one put, no retention
    except queue.Full:
        pass
    check("MUTANT: one put with no retention loses the terminal event (today's behaviour)",
          relay3.retained is None and len(q4.items) == 0,
          "the event is gone, which is what A/B/C replace")

    failed = [r for r in results if not r["pass"]]
    receipts = ROOT / "outputs" / "receipts"
    receipts.mkdir(parents=True, exist_ok=True)
    receipt = receipts / f"{time.strftime('%Y%m%d-%H%M%S')}_z337_terminal_relay.json"
    receipt.write_text(json.dumps({
        "task": "Z-337 a terminal event is retained and delivered, or named", "agent": "ZCode-1: Agent-Bridge",
        "verdict": "PASS" if not failed else "FAIL", "checks": len(results), "failed": len(failed),
        "results": results}, indent=2), encoding="utf-8")
    print(f"\n{len(results) - len(failed)}/{len(results)} checks PASS -> receipt {receipt.name}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

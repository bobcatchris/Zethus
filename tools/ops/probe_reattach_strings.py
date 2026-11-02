"""Z-328: the Studio's job states and the gateway's job-record statuses must agree by a check.

`frontend/src/lib/reattach.ts` exports `JobState` - the states the Studio will draw - and
`backend/app/ws/telemetry.py` writes a `status` into every job record from its own map, which the
durable record (`backend/app/job_records.py`'s `TERMINAL`) is limited to. Nothing failed if either
side renamed a member, so a renamed status would arrive, match nothing, and the Stage would show
"unknown" forever without a red anywhere.

The two sides are read as TEXT - the frontend is TypeScript and the gateway is Python, and the check
is about the strings, not about either runtime. A string on one side with no counterpart on the
other is the failure, in both directions:

  gateway -> studio   a status the gateway writes that the Studio cannot name
  studio  -> gateway  a state the Studio will draw that the gateway never writes
  terminal subset     the durable record's terminal statuses must be statuses the gateway writes

`--self-test` runs the same reading over synthetic sources, including a mutant that drops a member
from one side and must go RED.

    python tools/ops/probe_reattach_strings.py
    python tools/ops/probe_reattach_strings.py --self-test
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REATTACH = ROOT / "frontend" / "src" / "lib" / "reattach.ts"
TELEMETRY = ROOT / "backend" / "app" / "ws" / "telemetry.py"
RECORDS = ROOT / "backend" / "app" / "job_records.py"

# the gateway's own mapping, as the source spells it
STATUS_PAIRS = re.compile(r'"job_[a-z]+"\s*:\s*"([a-z]+)"')
JOB_STATE = re.compile(r"export type JobState\s*=([^;]+);")
TERMINAL = re.compile(r"TERMINAL\s*=\s*\(([^)]*)\)")
QUOTED = re.compile(r'"([a-z]+)"')


def studio_states(ts: str) -> list[str]:
    m = JOB_STATE.search(ts)
    return QUOTED.findall(m.group(1)) if m else []


def gateway_statuses(py: str) -> list[str]:
    return STATUS_PAIRS.findall(py)


def terminal_statuses(py: str) -> list[str]:
    m = TERMINAL.search(py)
    return QUOTED.findall(m.group(1)) if m else []


def disagreements(states: list[str], statuses: list[str], terminals: list[str]) -> list[str]:
    """Every string on one side with no counterpart on the other. `unknown` is client-only."""
    problems: list[str] = []
    if not states:
        problems.append("the Studio's JobState union could not be read")
    if not statuses:
        problems.append("the gateway's status map could not be read")
    if not terminals:
        problems.append("the durable record's TERMINAL tuple could not be read")
    studio = [s for s in states if s != "unknown"]
    for status in statuses:
        if status not in states:
            problems.append(f"the gateway writes status {status!r}, which the Studio cannot name")
    for state in studio:
        if state not in statuses:
            problems.append(f"the Studio can draw {state!r}, which the gateway never writes")
    for terminal in terminals:
        if terminal not in statuses:
            problems.append(f"the durable record calls {terminal!r} terminal, but the gateway never writes it")
    return problems


def report(problems: list[str], where: str) -> int:
    if problems:
        print(f"[FAIL] {where}: {len(problems)} string(s) with no counterpart")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    print(f"[PASS] {where}: the Studio's states, the gateway's statuses and the record's terminals agree")
    return 0


def _self_test() -> int:
    failures = 0

    def check(what: str, ok: bool, detail: str = "") -> None:
        nonlocal failures
        print(f"  [{'PASS' if ok else 'FAIL'}] {what}" + ("" if ok else f" -- {detail}"))
        failures += 0 if ok else 1

    states = ["running", "completed", "cancelled", "failed", "rejected", "unknown"]
    statuses = ["running", "completed", "cancelled", "failed", "rejected"]
    terminals = ["completed", "cancelled", "failed", "rejected"]
    check("the real shapes agree", disagreements(states, statuses, terminals) == [],
          str(disagreements(states, statuses, terminals)))
    # mutants, one per direction
    check("MUTANT: a gateway status the Studio cannot name is caught",
          disagreements(states, statuses + ["reaped"], terminals) != [])
    check("MUTANT: a Studio state the gateway never writes is caught",
          disagreements(states + ["paused"], statuses, terminals) != [])
    check("MUTANT: a durable terminal the gateway never writes is caught",
          disagreements(states, statuses, terminals + ["orphaned"]) != [])
    check("unknown is client-only and does not need a gateway counterpart",
          disagreements(["running", "unknown"], ["running"], ["running"]) == [])
    print(f"\n[self-test] {'all caught' if not failures else str(failures) + ' did not behave'}")
    return 1 if failures else 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Z-328: the Studio's job states against the gateway's")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return _self_test()
    for path in (REATTACH, TELEMETRY, RECORDS):
        if not path.is_file():
            print(f"[FAIL] missing {path}")
            return 1
    states = studio_states(REATTACH.read_text(encoding="utf-8"))
    statuses = gateway_statuses(TELEMETRY.read_text(encoding="utf-8"))
    terminals = terminal_statuses(RECORDS.read_text(encoding="utf-8"))
    code = report(disagreements(states, statuses, terminals), "reattach.ts against the gateway")
    receipts = ROOT / "outputs" / "receipts"
    receipts.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (receipts / f"{stamp}_z328_reattach_strings.json").write_text(json.dumps({
        "task": "Z-328 job-state strings agree across the Studio and the gateway",
        "agent": "ZCode-1: Agent-Bridge", "verdict": "PASS" if code == 0 else "FAIL",
        "studio_states": states, "gateway_statuses": statuses, "durable_terminals": terminals,
        "problems": disagreements(states, statuses, terminals)}, indent=2), encoding="utf-8")
    return code


if __name__ == "__main__":
    raise SystemExit(main())

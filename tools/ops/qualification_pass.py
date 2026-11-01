"""Z-256 qualification pass legs (msg-066 item 4; Argon msg-126 section 3).

AUTHORED 2026-11-01 under the soak window, UNEXECUTED. It runs at the soak's close,
in QA's leased window, one leg at a time. Three legs, each judged from receipts:

1. fault-suites  - the IPC fault suites as they stand (CPU probes, exit-code judged).
2. switching     - model switching cold/warm per hybrid cell (Z-185 apparatus):
                   cell A cold, cell B, cell A warm; every job PASS, judged spill 0.0,
                   cold and warm both stamped; warm-vs-cold is reported, not gated.
3. cancel        - the cancellation number measured on the core's own events:
                   a job cancelled mid-flight must read `seconds_to_terminal_event`
                   at or under the 250 ms law (msg-091 section 1: the whole unwind,
                   request to job_released) with `lag_source == "ws_event"` (QA's gate
                   rule, Z-256 row 2026-10-31), judged spill 0.0.

The judges below are pure functions over receipt dicts so probe_qualification_pass.py
can feed them fixtures shaped like the producers' own receipts
(run_generation_test.py writes receipt["cancel"]["seconds_to_terminal_event"] and
["lag_source"]; soak/job records carry core_judged_excess_mb). Running a leg requires
the GPU lease held by this agent (Temp/gpu.lock) for the GPU legs; the fault-suites
leg is CPU-only and lease-free.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RECEIPTS = ROOT / "outputs" / "receipts"
LOCK = ROOT / "Temp" / "gpu.lock"

CANCEL_LAW_S = 0.250          # msg-091 section 1: request to job_released, free included
SPILL_LAW_MB = 0.0            # AGENTS.md rule 4

FAULT_SUITES = (
    ("ipc_protocol", "{python} tools/ops/probe_ipc_protocol.py"),
    ("ipc_adapters", "{python} tools/ops/probe_ipc_adapters.py"),
    ("cell_check_selftest", "{python} native/tools/gateway_session/cell_check.py --self-test"),
    ("h3_cell_check_selftest", "{python} native/tools/gateway_session/h3_cell_check.py --self-test"),
)

# The hybrid cells the pass switches between and cancels on: the frozen stat-suite rows.
CELLS = ("ltx25-short", "h3-short", "h3-fasth3-omni-short")


# ---------------------------------------------------------------- judges (pure)
def judge_fault_suite(name: str, exit_code: int) -> dict:
    return {"leg": "fault-suites", "suite": name, "ok": exit_code == 0,
            "detail": f"exit {exit_code}"}


def judge_cancel(receipt: dict) -> dict:
    """One generation-proof receipt's cancel, judged on the core's own events."""
    cancel = receipt.get("cancel") or {}
    lag = cancel.get("seconds_to_terminal_event")
    source = cancel.get("lag_source")
    spill = receipt.get("core_judged_excess_mb", receipt.get("peak_shared_spill_mb"))
    problems = []
    if lag is None:
        problems.append("the receipt carries no cancel.seconds_to_terminal_event")
    elif lag > CANCEL_LAW_S:
        problems.append(f"cancel unwind {lag:.3f} s exceeds the 250 ms law")
    if source != "ws_event":
        problems.append(f"lag_source is {source!r}, not 'ws_event' (the gate reads the core's own events)")
    if spill is None:
        problems.append("the receipt carries no judged spill figure")
    elif spill > SPILL_LAW_MB:
        problems.append(f"judged spill {spill} MB above 0.0")
    return {"leg": "cancel", "ok": not problems, "lag_s": lag, "lag_source": source,
            "spill_mb": spill, "problems": problems}


def judge_switch(jobs: list[dict]) -> dict:
    """A->B->A job records: all PASS, spill 0.0, cold and warm both present."""
    problems = []
    if len(jobs) < 3:
        problems.append(f"the switch leg needs at least 3 jobs (A cold, B, A warm), got {len(jobs)}")
    for job in jobs:
        if job.get("verdict") != "PASS":
            problems.append(f"job {job.get('workload')} verdict {job.get('verdict')!r}")
        excess = job.get("core_judged_excess_mb")
        if excess is not None and excess > SPILL_LAW_MB:
            problems.append(f"job {job.get('workload')} judged core excess {excess} MB")
    workloads = [j.get("workload") for j in jobs]
    cold_warm = None
    if len(jobs) >= 3 and workloads[0] == workloads[-1]:
        cold, warm = jobs[0], jobs[-1]
        c_ms, w_ms = cold.get("denoise_ms"), warm.get("denoise_ms")
        if c_ms and w_ms:
            cold_warm = {"workload": workloads[0], "cold_ms": c_ms, "warm_ms": w_ms,
                         "warm_over_cold": round(w_ms / c_ms, 4)}
    elif len(jobs) >= 3:
        problems.append("the switch leg must return to its first cell (A, B, A)")
    return {"leg": "switching", "ok": not problems, "cold_warm": cold_warm, "problems": problems}


# ---------------------------------------------------------------- execution
def lease_held_by(agent: str) -> bool:
    try:
        lock = json.loads(LOCK.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return lock.get("agent") == agent


def run_fault_suites(python: str) -> list[dict]:
    results = []
    for name, template in FAULT_SUITES:
        cmd = template.format(python=python).split()
        code = subprocess.run(cmd, cwd=str(ROOT)).returncode
        results.append(judge_fault_suite(name, code))
    return results


def main(argv: list[str]) -> int:
    args = argv[1:]
    if "--dry-run" in args:
        print("Z-256 qualification pass (authored 2026-11-01, unexecuted in the soak window)")
        print("  leg fault-suites (CPU): " + ", ".join(n for n, _ in FAULT_SUITES))
        print(f"  leg switching (GPU, leased): {' -> '.join(CELLS)} -> {CELLS[0]} (warm)")
        print(f"  leg cancel (GPU, leased): cancel per cell, law {CANCEL_LAW_S} s on ws_event")
        return 0
    agent = "OpenCode"
    gpu_legs = [a for a in args if a in ("switching", "cancel")]
    if gpu_legs and not lease_held_by(agent):
        print(f"[refused] GPU legs {gpu_legs} need the lease held by {agent} (Temp/gpu.lock)")
        return 2
    results = []
    if not args or "fault-suites" in args:
        results += run_fault_suites(sys.executable)
    if gpu_legs:
        # Executed at the soak's close in QA's window: the switch and cancel runs drive
        # tools/ops/run_generation_test.py per cell and feed its receipts to the judges
        # above. Wiring lands with the first execution, judged by probe_qualification_pass.
        print("[refused] GPU legs execute at the soak's close; see the Z-256 row")
        return 2
    ok = all(r["ok"] for r in results)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    out = RECEIPTS / f"{stamp}_z256_qualification_{'pass' if ok else 'fail'}.json"
    out.write_text(json.dumps({"schema": "zethus.z256-qualification/v1", "ok": ok,
                               "results": results}, indent=1), encoding="utf-8")
    print(f"[{'PASS' if ok else 'FAIL'}] {len(results)} suite(s); receipt {out}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

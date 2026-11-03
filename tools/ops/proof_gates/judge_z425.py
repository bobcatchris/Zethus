"""Z-425 / Z-450: W6 Judge Row for Z-425 Idle-Worker Leg.

Evaluates the stack-B idle worker replacement leg (w6_b_z425_idle_worker):
After w6_b_z425_load_job, the worker unloads and exits after grace (ZETHUS_IDLE_UNLOAD_TIMEOUT_S=45,
ZETHUS_IDLE_DEMOTE_TIMEOUT_S=20). The gateway spawns a replacement worker on fresh command queues.
The replacement worker must read the next generate command (w6_b_z425_idle_worker) and complete it.

Bars (Plan B19w / proof_w6.json lines 371-372, 477):
  - The replacement worker pid is different from the load job's worker pid.
  - job_started within 20.0 s of POST (deaf worker fails to acknowledge within 60 s).
  - outcome == 'job_completed' with no error.

Contract for the by-hand receipt (exact keys, for the judge to read):
  - worker_pid_before (health worker_pid before request, status 'degraded', dead worker)
  - worker_pid_after  (health worker_pid once job_started arrived, status 'ok', new worker)
  - woke_by           ("PUT /api/v1/settings" or "POST /api/v1/generate")
  - start_wait_s      (seconds from woke_by's send to job_started, from client clock)
  - outcome           (terminal event name, e.g. "job_completed")
  - error             (null / empty string)
  - job_id            (unique job id)
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

try:
    from .context import Criterion
except ImportError:
    from tools.ops.proof_gates.context import Criterion

ROW_NAME = "Z-425 idle worker"
BAR_TEXT = "new worker_pid != first worker_pid; job_started within 20 s; job_completed"
START_WAIT_BAR_S = 20.0


def _find_job(receipts: list[Any], target_id: str) -> Any | None:
    for r in receipts:
        d = getattr(r, "data", r) if not isinstance(r, dict) else r
        fn = getattr(r, "filename", "") if not isinstance(r, dict) else r.get("filename", "")
        job_id = d.get("job_id") or d.get("id") or d.get("ticket") or ""
        if target_id in str(job_id) or target_id in fn:
            return r
    return None


def judge_z425_idle_row(
    receipts: list[Any],
    *,
    override_bar_s: float | None = None,
    invert_pid_check: bool = False,
) -> Criterion:
    """Judge the Z-425 idle-worker leg from candidate receipts.

    Supports override_bar_s and invert_pid_check for mutant testing.
    """
    bar_s = override_bar_s if override_bar_s is not None else START_WAIT_BAR_S

    idle_r = _find_job(receipts, "w6_b_z425_idle_worker")
    if idle_r is None:
        return Criterion(
            name=ROW_NAME,
            bar=BAR_TEXT,
            value=None,
            verdict="NO RECEIPT",
            receipt=None,
            detail="No receipt found for w6_b_z425_idle_worker",
        )

    idle_d = getattr(idle_r, "data", idle_r) if not isinstance(idle_r, dict) else idle_r
    idle_fn = getattr(idle_r, "filename", "") if not isinstance(idle_r, dict) else idle_r.get("filename", "")

    load_r = _find_job(receipts, "w6_b_z425_load_job")
    load_d = (getattr(load_r, "data", load_r) if not isinstance(load_r, dict) else load_r) if load_r else {}

    # Worker PIDs: either from dedicated load receipt or from by-hand receipt fields
    load_pid = load_d.get("worker_pid") if load_r else None
    if load_pid is None:
        load_pid = idle_d.get("worker_pid_before")

    idle_pid = idle_d.get("worker_pid")
    if idle_pid is None:
        idle_pid = idle_d.get("worker_pid_after")

    # A missing load receipt or missing worker_pid is NO RECEIPT
    if load_r is None and idle_d.get("worker_pid_before") is None:
        return Criterion(
            name=ROW_NAME,
            bar=BAR_TEXT,
            value=None,
            verdict="NO RECEIPT",
            receipt=idle_fn,
            detail="Load receipt and worker_pid_before are both missing",
        )

    if load_pid is None:
        return Criterion(
            name=ROW_NAME,
            bar=BAR_TEXT,
            value=None,
            verdict="NO RECEIPT",
            receipt=idle_fn,
            detail="Load receipt carries no worker_pid and worker_pid_before is absent",
        )

    if idle_pid is None:
        return Criterion(
            name=ROW_NAME,
            bar=BAR_TEXT,
            value=None,
            verdict="NO RECEIPT",
            receipt=idle_fn,
            detail="Idle worker receipt carries neither worker_pid nor worker_pid_after",
        )

    # Start wait calculation
    start_wait_raw = idle_d.get("start_wait_s")
    if start_wait_raw is None:
        t = idle_d.get("timing") or {}
        start_wait_raw = t.get("start_wait_s") or t.get("job_started_wait_s")

    start_wait: float | None = None
    if start_wait_raw is not None:
        if isinstance(start_wait_raw, str) and start_wait_raw.strip().lower() == "n/a":
            return Criterion(
                name=ROW_NAME,
                bar=BAR_TEXT,
                value=None,
                verdict="NO RECEIPT",
                receipt=idle_fn,
                detail=f"start_wait_s is non-numeric string: {start_wait_raw!r}",
            )
        try:
            start_wait = float(start_wait_raw)
        except (ValueError, TypeError):
            return Criterion(
                name=ROW_NAME,
                bar=BAR_TEXT,
                value=None,
                verdict="NO RECEIPT",
                receipt=idle_fn,
                detail=f"start_wait_s is unparseable: {start_wait_raw!r}",
            )
    elif "started_at" in idle_d and "created" in idle_d:
        try:
            t0 = datetime.fromisoformat(idle_d["created"].replace("Z", "+00:00")).timestamp()
            t1 = datetime.fromisoformat(idle_d["started_at"].replace("Z", "+00:00")).timestamp()
            start_wait = max(0.0, round(t1 - t0, 3))
        except Exception as exc:
            return Criterion(
                name=ROW_NAME,
                bar=BAR_TEXT,
                value=None,
                verdict="NO RECEIPT",
                receipt=idle_fn,
                detail=f"Timestamps created/started_at are unparseable: {exc}",
            )
    else:
        return Criterion(
            name=ROW_NAME,
            bar=BAR_TEXT,
            value=None,
            verdict="NO RECEIPT",
            receipt=idle_fn,
            detail="Neither start_wait_s nor created/started_at timestamps found in idle receipt",
        )

    outcome = idle_d.get("outcome")
    error = idle_d.get("error")

    reasons: list[str] = []
    if outcome != "job_completed" or error not in (None, "", "None"):
        reasons.append(f"outcome is {outcome!r} (error: {error!r})")

    pid_same = (idle_pid == load_pid)
    if invert_pid_check:
        pid_same = not pid_same

    if pid_same:
        reasons.append(f"worker pid did not change ({idle_pid} == {load_pid}: worker was not replaced after idle)")

    if start_wait > bar_s:
        reasons.append(f"job_started wait {start_wait:.1f} s > {bar_s} s (deaf worker)")

    ok = len(reasons) == 0
    val_str = (
        f"load_pid={load_pid}, idle_pid={idle_pid}, "
        f"start_wait={start_wait:.1f}s, outcome={outcome}"
    )

    detail_str = (
        "Replacement worker read command and completed job cleanly"
        if ok
        else "; ".join(reasons)
    )

    return Criterion(
        name=ROW_NAME,
        bar=BAR_TEXT,
        value=val_str,
        verdict="GREEN" if ok else "RED",
        receipt=idle_fn,
        detail=detail_str,
    )


FIXTURES: list[dict[str, Any]] = [
    # 1. Passing fixture
    {
        "name": "green_idle_worker_replaced",
        "description": "Passing fixture: replacement worker (pid 2048 != 1024) reads command in 1.2s and completes job",
        "receipts": [
            {
                "filename": "20261103-134000_w6_b_z425_load_job.json",
                "ticket": "Z-450/w6_b_z425_load_job",
                "worker_pid": 1024,
                "outcome": "job_completed",
                "created": "2026-11-03T13:40:00Z",
            },
            {
                "filename": "20261103-134215_w6_b_z425_idle_worker.json",
                "ticket": "Z-450/w6_b_z425_idle_worker",
                "worker_pid": 2048,
                "start_wait_s": 1.2,
                "outcome": "job_completed",
                "error": None,
                "created": "2026-11-03T13:42:15Z",
            },
        ],
        "expected_verdict": "GREEN",
    },
    # 2. Failing fixture: start wait timeout
    {
        "name": "red_deaf_worker_start_timeout",
        "description": "Failing fixture: deaf worker holds queue read lock; job_started waits 60s (> 20s bar)",
        "receipts": [
            {
                "filename": "20261103-134000_w6_b_z425_load_job.json",
                "ticket": "Z-450/w6_b_z425_load_job",
                "worker_pid": 1024,
                "outcome": "job_completed",
                "created": "2026-11-03T13:40:00Z",
            },
            {
                "filename": "20261103-134215_w6_b_z425_idle_worker.json",
                "ticket": "Z-450/w6_b_z425_idle_worker",
                "worker_pid": 2048,
                "start_wait_s": 60.0,
                "outcome": "job_completed",
                "error": None,
                "created": "2026-11-03T13:42:15Z",
            },
        ],
        "expected_verdict": "RED",
    },
    # 3. Failing fixture: worker pid did not change
    {
        "name": "red_worker_not_replaced_same_pid",
        "description": "Failing fixture: worker process was not replaced after idle exit (same PID 1024)",
        "receipts": [
            {
                "filename": "20261103-134000_w6_b_z425_load_job.json",
                "ticket": "Z-450/w6_b_z425_load_job",
                "worker_pid": 1024,
                "outcome": "job_completed",
                "created": "2026-11-03T13:40:00Z",
            },
            {
                "filename": "20261103-134215_w6_b_z425_idle_worker.json",
                "ticket": "Z-450/w6_b_z425_idle_worker",
                "worker_pid": 1024,
                "start_wait_s": 1.0,
                "outcome": "job_completed",
                "error": None,
                "created": "2026-11-03T13:42:15Z",
            },
        ],
        "expected_verdict": "RED",
    },
    # 4. Missing fixture: idle worker receipt missing
    {
        "name": "no_receipt_idle_worker_missing",
        "description": "Missing fixture: w6_b_z425_idle_worker receipt absent",
        "receipts": [
            {
                "filename": "20261103-134000_w6_b_z425_load_job.json",
                "ticket": "Z-450/w6_b_z425_load_job",
                "worker_pid": 1024,
                "outcome": "job_completed",
            }
        ],
        "expected_verdict": "NO RECEIPT",
    },
    # 5. NO RECEIPT fixture 1: start_wait_s missing completely (no timestamps)
    {
        "name": "no_receipt_start_wait_missing",
        "description": "NO RECEIPT fixture: start_wait_s missing completely and no timestamps",
        "receipts": [
            {
                "filename": "20261103-134000_w6_b_z425_load_job.json",
                "ticket": "Z-450/w6_b_z425_load_job",
                "worker_pid": 1024,
                "outcome": "job_completed",
            },
            {
                "filename": "20261103-134215_w6_b_z425_idle_worker.json",
                "ticket": "Z-450/w6_b_z425_idle_worker",
                "worker_pid": 2048,
                "outcome": "job_completed",
            },
        ],
        "expected_verdict": "NO RECEIPT",
    },
    # 6. NO RECEIPT fixture 2: start_wait_s is 'n/a'
    {
        "name": "no_receipt_start_wait_na",
        "description": "NO RECEIPT fixture: start_wait_s is string 'n/a'",
        "receipts": [
            {
                "filename": "20261103-134000_w6_b_z425_load_job.json",
                "ticket": "Z-450/w6_b_z425_load_job",
                "worker_pid": 1024,
                "outcome": "job_completed",
            },
            {
                "filename": "20261103-134215_w6_b_z425_idle_worker.json",
                "ticket": "Z-450/w6_b_z425_idle_worker",
                "worker_pid": 2048,
                "start_wait_s": "n/a",
                "outcome": "job_completed",
            },
        ],
        "expected_verdict": "NO RECEIPT",
    },
    # 7. NO RECEIPT fixture 3: unparseable timestamps
    {
        "name": "no_receipt_unparseable_timestamps",
        "description": "NO RECEIPT fixture: created and started_at timestamps are corrupted/unparseable",
        "receipts": [
            {
                "filename": "20261103-134000_w6_b_z425_load_job.json",
                "ticket": "Z-450/w6_b_z425_load_job",
                "worker_pid": 1024,
                "outcome": "job_completed",
            },
            {
                "filename": "20261103-134215_w6_b_z425_idle_worker.json",
                "ticket": "Z-450/w6_b_z425_idle_worker",
                "worker_pid": 2048,
                "created": "corrupted-date-format",
                "started_at": "invalid-time",
                "outcome": "job_completed",
            },
        ],
        "expected_verdict": "NO RECEIPT",
    },
    # 8. NO RECEIPT fixture 4: load receipt missing entirely
    {
        "name": "no_receipt_load_receipt_missing",
        "description": "NO RECEIPT fixture: load receipt missing and idle receipt carries no worker_pid_before",
        "receipts": [
            {
                "filename": "20261103-134215_w6_b_z425_idle_worker.json",
                "ticket": "Z-450/w6_b_z425_idle_worker",
                "worker_pid": 2048,
                "start_wait_s": 1.2,
                "outcome": "job_completed",
            },
        ],
        "expected_verdict": "NO RECEIPT",
    },
    # 9. NO RECEIPT fixture 5: load receipt exists but has no worker_pid
    {
        "name": "no_receipt_load_receipt_without_worker_pid",
        "description": "NO RECEIPT fixture: load receipt present but lacks worker_pid",
        "receipts": [
            {
                "filename": "20261103-134000_w6_b_z425_load_job.json",
                "ticket": "Z-450/w6_b_z425_load_job",
                "outcome": "job_completed",
            },
            {
                "filename": "20261103-134215_w6_b_z425_idle_worker.json",
                "ticket": "Z-450/w6_b_z425_idle_worker",
                "worker_pid": 2048,
                "start_wait_s": 1.2,
                "outcome": "job_completed",
            },
        ],
        "expected_verdict": "NO RECEIPT",
    },
]


def run_fixtures() -> int:
    """Run all 9 fixtures and check verdicts."""
    failures = 0
    print(f"=== Z-425 Idle Worker Judge: Running {len(FIXTURES)} Fixtures ===")
    for fix in FIXTURES:
        res = judge_z425_idle_row(fix["receipts"])
        exp = fix["expected_verdict"]
        passed = (res.verdict == exp)
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}] {fix['name']}: got {res.verdict!r}, expected {exp!r}")
        if not passed:
            print(f"         detail: {res.detail}")
            failures += 1
    return failures


def test_mutants() -> int:
    """Run mutant tests:

    Mutant 1: bar 20s -> 200s (must fail deaf worker timeout fixture).
    Mutant 2: pid != to == (must fail passing fixture and/or same-pid fixture).
    """
    failures = 0
    print("\n=== Z-425 Idle Worker Judge: Testing Mutants ===")

    # Mutant 1: bar 20.0 -> 200.0
    deaf_fix = next(f for f in FIXTURES if f["name"] == "red_deaf_worker_start_timeout")
    m1_res = judge_z425_idle_row(deaf_fix["receipts"], override_bar_s=200.0)
    if m1_res.verdict == "RED":
        print("  [FAIL] Mutant 1 (bar 20 -> 200) SURVIVED: deaf worker still flagged RED")
        failures += 1
    else:
        print(f"  [PASS] Mutant 1 (bar 20 -> 200) KILLED: deaf worker incorrectly read {m1_res.verdict!r} (bar inflated)")

    # Mutant 2: pid != to ==
    green_fix = next(f for f in FIXTURES if f["name"] == "green_idle_worker_replaced")
    m2_res = judge_z425_idle_row(green_fix["receipts"], invert_pid_check=True)
    if m2_res.verdict == "GREEN":
        print("  [FAIL] Mutant 2 (pid != to ==) SURVIVED: replacement worker still read GREEN")
        failures += 1
    else:
        print(f"  [PASS] Mutant 2 (pid != to ==) KILLED: replacement worker read {m2_res.verdict!r}")

    return failures


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true", help="run fixtures and mutant tests")
    args = ap.parse_args()

    fix_fails = run_fixtures()
    mut_fails = test_mutants()

    total = fix_fails + mut_fails
    print(f"\n[VERDICT: {'GREEN' if total == 0 else 'RED'}] {fix_fails} fixture failures, {mut_fails} mutant failures")
    return 1 if total != 0 else 0


if __name__ == "__main__":
    sys.exit(main())

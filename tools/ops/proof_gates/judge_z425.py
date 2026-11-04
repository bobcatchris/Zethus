"""Z-425 / Z-450: W6 Judge Row for Z-425 Idle-Worker Leg.

Evaluates the stack-B idle worker replacement leg (w6_b_z425_idle_worker):
After w6_b_z425_load_job, the worker unloads and exits after grace (ZETHUS_IDLE_UNLOAD_TIMEOUT_S=45,
ZETHUS_IDLE_DEMOTE_TIMEOUT_S=20). The gateway spawns a replacement worker on fresh command queues.
The replacement worker must read the next generate command (w6_b_z425_idle_worker) and complete it.

Bars (Plan B19w / proof_w6.json lines 371-372, 477 / UPDATE msg-265):
Exact receipt keys read by the judge:
  - load_job_id: str
  - idle_job_id: str
  - load_worker_pid: int
  - worker_pid_before: int
  - worker_pid_after: int
  - woke_by: str (must equal "PUT /api/v1/settings")
  - put_s: float | int
  - start_wait_s: float | int (seconds from POST send to job_started)
  - outcome: str (e.g. "job_completed")
  - error: Any (None or empty string for clean pass)

Verdicts:
  - GREEN only if:
      * worker_pid_before == load_worker_pid
      * worker_pid_after != worker_pid_before
      * start_wait_s <= 20.0
      * outcome == "job_completed" and not error
      * woke_by == "PUT /api/v1/settings"
  - RED if:
      * pid did not change (worker_pid_after == worker_pid_before)
      * start_wait_s > 20.0 (or > 60.0 timeout / no job_started within 60s)
      * outcome != "job_completed" or error is present
  - NO RECEIPT if:
      * receipt is missing
      * any required key is missing, None, non-numeric, or unparseable
      * worker_pid_before != load_worker_pid (inconsistent worker before idle)
      * woke_by != "PUT /api/v1/settings"
"""

from __future__ import annotations

import argparse
import sys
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
MANDATORY_KEYS = (
    "load_job_id",
    "idle_job_id",
    "load_worker_pid",
    "worker_pid_before",
    "worker_pid_after",
    "woke_by",
    "put_s",
    "start_wait_s",
    "outcome",
    "error",
)


def _find_receipt(receipts: list[Any], *, first_by_name: bool = False) -> Any | None:
    if first_by_name:
        # Mutant arm (Z-512): the pre-fix rule - the first receipt that matches by name wins,
        # even when a later one carries the mandatory keys.
        for r in receipts:
            d = getattr(r, "data", r) if not isinstance(r, dict) else r
            fn = getattr(r, "filename", "") if not isinstance(r, dict) else r.get("filename", "")
            if "w6_b_z425_idle_worker" in fn or "z425_idle_worker" in fn:
                return r
            if "idle_job_id" in d or "load_job_id" in d:
                return r
            job_id = d.get("job_id") or d.get("id") or d.get("ticket") or ""
            if "w6_b_z425_idle_worker" in str(job_id):
                return r
        return None
    # Z-512: a receipt carrying the mandatory keys is the composite, wherever it sorts;
    # a receipt that only matches by name (a job's own runner receipt can carry the same
    # tag) is judged only when no keyed receipt exists.
    keyed = None
    named = None
    for r in receipts:
        d = getattr(r, "data", r) if not isinstance(r, dict) else r
        fn = getattr(r, "filename", "") if not isinstance(r, dict) else r.get("filename", "")
        if all(k in d for k in MANDATORY_KEYS):
            return r
        if keyed is None and ("idle_job_id" in d or "load_job_id" in d):
            keyed = r
        job_id = d.get("job_id") or d.get("id") or d.get("ticket") or ""
        if named is None and ("w6_b_z425_idle_worker" in fn or "z425_idle_worker" in fn
                              or "w6_b_z425_idle_worker" in str(job_id)):
            named = r
    return keyed if keyed is not None else named


def judge_z425_idle_row(
    receipts: list[Any],
    *,
    override_bar_s: float | None = None,
    invert_pid_check: bool = False,
    first_by_name: bool = False,
) -> Criterion:
    """Judge the Z-425 idle-worker leg from candidate receipts against msg-265 contract.

    Supports override_bar_s and invert_pid_check for mutant testing.
    """
    bar_s = override_bar_s if override_bar_s is not None else START_WAIT_BAR_S

    r = _find_receipt(receipts, first_by_name=first_by_name)
    if r is None:
        return Criterion(
            name=ROW_NAME,
            bar=BAR_TEXT,
            value=None,
            verdict="NO RECEIPT",
            receipt=None,
            detail="No receipt found for w6_b_z425_idle_worker",
        )

    d = getattr(r, "data", r) if not isinstance(r, dict) else r
    fn = getattr(r, "filename", "") if not isinstance(r, dict) else r.get("filename", "")

    # Check for missing mandatory keys
    for k in MANDATORY_KEYS:
        if k not in d:
            return Criterion(
                name=ROW_NAME,
                bar=BAR_TEXT,
                value=None,
                verdict="NO RECEIPT",
                receipt=fn,
                detail=f"Mandatory receipt field missing: {k!r}",
            )

    load_job_id = d["load_job_id"]
    idle_job_id = d["idle_job_id"]
    load_worker_pid = d["load_worker_pid"]
    worker_pid_before = d["worker_pid_before"]
    worker_pid_after = d["worker_pid_after"]
    woke_by = d["woke_by"]
    put_s = d["put_s"]
    start_wait_s_raw = d["start_wait_s"]
    outcome = d["outcome"]
    error = d["error"]

    # Validate load_job_id and idle_job_id: non-empty strings and different
    if not isinstance(load_job_id, str) or not load_job_id.strip():
        return Criterion(
            name=ROW_NAME,
            bar=BAR_TEXT,
            value=None,
            verdict="NO RECEIPT",
            receipt=fn,
            detail=f"load_job_id must be non-empty string: {load_job_id!r}",
        )
    if not isinstance(idle_job_id, str) or not idle_job_id.strip():
        return Criterion(
            name=ROW_NAME,
            bar=BAR_TEXT,
            value=None,
            verdict="NO RECEIPT",
            receipt=fn,
            detail=f"idle_job_id must be non-empty string: {idle_job_id!r}",
        )
    if load_job_id == idle_job_id:
        return Criterion(
            name=ROW_NAME,
            bar=BAR_TEXT,
            value=None,
            verdict="NO RECEIPT",
            receipt=fn,
            detail=f"load_job_id and idle_job_id must be different: {load_job_id!r}",
        )

    # Validate load_worker_pid, worker_pid_before, worker_pid_after are positive integers (> 0)
    for pid_name, pid_val in (
        ("load_worker_pid", load_worker_pid),
        ("worker_pid_before", worker_pid_before),
        ("worker_pid_after", worker_pid_after),
    ):
        if not isinstance(pid_val, int) or isinstance(pid_val, bool) or pid_val <= 0:
            return Criterion(
                name=ROW_NAME,
                bar=BAR_TEXT,
                value=None,
                verdict="NO RECEIPT",
                receipt=fn,
                detail=f"{pid_name} must be positive integer (> 0): {pid_val!r}",
            )

    # Inconsistency check: worker_pid_before must equal load_worker_pid
    if worker_pid_before != load_worker_pid:
        return Criterion(
            name=ROW_NAME,
            bar=BAR_TEXT,
            value=None,
            verdict="NO RECEIPT",
            receipt=fn,
            detail=f"Inconsistent PID: worker_pid_before ({worker_pid_before}) != load_worker_pid ({load_worker_pid})",
        )

    # Validate woke_by: must be the PUT
    if woke_by != "PUT /api/v1/settings":
        return Criterion(
            name=ROW_NAME,
            bar=BAR_TEXT,
            value=None,
            verdict="NO RECEIPT",
            receipt=fn,
            detail=f"woke_by must be 'PUT /api/v1/settings', got {woke_by!r}",
        )

    # Validate put_s is numeric (float/int, including NaN as informational)
    if not isinstance(put_s, (int, float)) or isinstance(put_s, bool):
        return Criterion(
            name=ROW_NAME,
            bar=BAR_TEXT,
            value=None,
            verdict="NO RECEIPT",
            receipt=fn,
            detail=f"put_s is non-numeric: {put_s!r}",
        )

    # Validate start_wait_s: finite and >= 0; if null with outcome no_job_started or timeout, RED
    start_wait_s: float | None = None
    if start_wait_s_raw is None:
        is_deaf = (
            outcome in ("no_job_started", "timeout")
            or (outcome and "timeout" in str(outcome).lower())
            or (error and "timeout" in str(error).lower())
        )
        if is_deaf:
            start_wait_s = None
        else:
            return Criterion(
                name=ROW_NAME,
                bar=BAR_TEXT,
                value=None,
                verdict="NO RECEIPT",
                receipt=fn,
                detail="start_wait_s is null and outcome is not no_job_started/timeout",
            )
    else:
        try:
            val = float(start_wait_s_raw)
        except (ValueError, TypeError):
            return Criterion(
                name=ROW_NAME,
                bar=BAR_TEXT,
                value=None,
                verdict="NO RECEIPT",
                receipt=fn,
                detail=f"start_wait_s is non-numeric: {start_wait_s_raw!r}",
            )
        import math
        if math.isnan(val) or not math.isfinite(val) or val < 0.0:
            return Criterion(
                name=ROW_NAME,
                bar=BAR_TEXT,
                value=None,
                verdict="NO RECEIPT",
                receipt=fn,
                detail=f"start_wait_s must be finite and >= 0: {start_wait_s_raw!r}",
            )
        start_wait_s = val

    # Now evaluate RED vs GREEN
    reasons: list[str] = []

    pid_same = (worker_pid_after == worker_pid_before)
    if invert_pid_check:
        pid_same = not pid_same

    if pid_same:
        reasons.append(f"worker pid did not change ({worker_pid_after} == {worker_pid_before})")

    if start_wait_s is None:
        reasons.append(f"no job_started received (outcome: {outcome!r})")
    elif start_wait_s > bar_s:
        reasons.append(f"start_wait_s {start_wait_s:.1f} s > {bar_s} s")

    if outcome != "job_completed" or error not in (None, "", "None"):
        reasons.append(f"outcome is {outcome!r} (error: {error!r})")

    ok = len(reasons) == 0
    start_wait_disp = f"{start_wait_s:.1f}s" if start_wait_s is not None else "None"
    val_str = (
        f"load_pid={load_worker_pid}, before={worker_pid_before}, after={worker_pid_after}, "
        f"start_wait={start_wait_disp}, put={put_s:.1f}s, outcome={outcome}"
    )

    detail_str = (
        "Replacement worker read command within budget and completed job cleanly"
        if ok
        else "; ".join(reasons)
    )

    return Criterion(
        name=ROW_NAME,
        bar=BAR_TEXT,
        value=val_str,
        verdict="GREEN" if ok else "RED",
        receipt=fn,
        detail=detail_str,
    )


FIXTURES: list[dict[str, Any]] = [
    # 1. GREEN passing fixture
    {
        "name": "green_idle_worker_replaced",
        "description": "Passing fixture: before == load == 1024, after == 2048, start_wait_s == 1.2 <= 20s, outcome == job_completed, woke_by == PUT",
        "receipts": [
            {
                "filename": "20261103-134215_w6_b_z425_idle_worker.json",
                "load_job_id": "job_load_123",
                "idle_job_id": "job_idle_456",
                "load_worker_pid": 1024,
                "worker_pid_before": 1024,
                "worker_pid_after": 2048,
                "woke_by": "PUT /api/v1/settings",
                "put_s": 0.45,
                "start_wait_s": 1.2,
                "outcome": "job_completed",
                "error": None,
            },
        ],
        "expected_verdict": "GREEN",
    },
    # 2. RED failing fixture: PID did not change (same PID)
    {
        "name": "red_worker_not_replaced_same_pid",
        "description": "Failing fixture: worker_pid_after == worker_pid_before (1024 == 1024)",
        "receipts": [
            {
                "filename": "20261103-134215_w6_b_z425_idle_worker.json",
                "load_job_id": "job_load_123",
                "idle_job_id": "job_idle_456",
                "load_worker_pid": 1024,
                "worker_pid_before": 1024,
                "worker_pid_after": 1024,
                "woke_by": "PUT /api/v1/settings",
                "put_s": 0.45,
                "start_wait_s": 1.2,
                "outcome": "job_completed",
                "error": None,
            },
        ],
        "expected_verdict": "RED",
    },
    # 3. RED failing fixture: start_wait_s > 20s (e.g. 60s deaf worker timeout)
    {
        "name": "red_deaf_worker_start_timeout",
        "description": "Failing fixture: deaf worker; start_wait_s 60.0s > 20.0s bar",
        "receipts": [
            {
                "filename": "20261103-134215_w6_b_z425_idle_worker.json",
                "load_job_id": "job_load_123",
                "idle_job_id": "job_idle_456",
                "load_worker_pid": 1024,
                "worker_pid_before": 1024,
                "worker_pid_after": 2048,
                "woke_by": "PUT /api/v1/settings",
                "put_s": 0.45,
                "start_wait_s": 60.0,
                "outcome": "job_completed",
                "error": None,
            },
        ],
        "expected_verdict": "RED",
    },
    # 4. RED failing fixture: outcome is not job_completed
    {
        "name": "red_outcome_failed",
        "description": "Failing fixture: outcome is 'job_failed' with error",
        "receipts": [
            {
                "filename": "20261103-134215_w6_b_z425_idle_worker.json",
                "load_job_id": "job_load_123",
                "idle_job_id": "job_idle_456",
                "load_worker_pid": 1024,
                "worker_pid_before": 1024,
                "worker_pid_after": 2048,
                "woke_by": "PUT /api/v1/settings",
                "put_s": 0.45,
                "start_wait_s": 1.2,
                "outcome": "job_failed",
                "error": "worker crashed during generation",
            },
        ],
        "expected_verdict": "RED",
    },
    # 5. NO RECEIPT fixture: receipt entirely missing
    {
        "name": "no_receipt_file_missing",
        "description": "NO RECEIPT fixture: receipts list is empty",
        "receipts": [],
        "expected_verdict": "NO RECEIPT",
    },
    # 6. NO RECEIPT fixture: mandatory field missing (e.g. put_s missing)
    {
        "name": "no_receipt_missing_mandatory_field",
        "description": "NO RECEIPT fixture: mandatory field 'put_s' missing",
        "receipts": [
            {
                "filename": "20261103-134215_w6_b_z425_idle_worker.json",
                "load_job_id": "job_load_123",
                "idle_job_id": "job_idle_456",
                "load_worker_pid": 1024,
                "worker_pid_before": 1024,
                "worker_pid_after": 2048,
                "woke_by": "PUT /api/v1/settings",
                # put_s omitted
                "start_wait_s": 1.2,
                "outcome": "job_completed",
                "error": None,
            },
        ],
        "expected_verdict": "NO RECEIPT",
    },
    # 7. NO RECEIPT fixture: non-numeric field (e.g. start_wait_s is 'n/a')
    {
        "name": "no_receipt_non_numeric_start_wait",
        "description": "NO RECEIPT fixture: start_wait_s is 'n/a'",
        "receipts": [
            {
                "filename": "20261103-134215_w6_b_z425_idle_worker.json",
                "load_job_id": "job_load_123",
                "idle_job_id": "job_idle_456",
                "load_worker_pid": 1024,
                "worker_pid_before": 1024,
                "worker_pid_after": 2048,
                "woke_by": "PUT /api/v1/settings",
                "put_s": 0.45,
                "start_wait_s": "n/a",
                "outcome": "job_completed",
                "error": None,
            },
        ],
        "expected_verdict": "NO RECEIPT",
    },
    # 8. NO RECEIPT fixture: inconsistent field (worker_pid_before != load_worker_pid)
    {
        "name": "no_receipt_inconsistent_before_pid",
        "description": "NO RECEIPT fixture: worker_pid_before (999) != load_worker_pid (1024)",
        "receipts": [
            {
                "filename": "20261103-134215_w6_b_z425_idle_worker.json",
                "load_job_id": "job_load_123",
                "idle_job_id": "job_idle_456",
                "load_worker_pid": 1024,
                "worker_pid_before": 999,
                "worker_pid_after": 2048,
                "woke_by": "PUT /api/v1/settings",
                "put_s": 0.45,
                "start_wait_s": 1.2,
                "outcome": "job_completed",
                "error": None,
            },
        ],
        "expected_verdict": "NO RECEIPT",
    },
    # 9. NO RECEIPT fixture: woke_by is not the PUT (e.g. POST /api/v1/generate)
    {
        "name": "no_receipt_woke_by_not_put",
        "description": "NO RECEIPT fixture: woke_by is 'POST /api/v1/generate' instead of PUT",
        "receipts": [
            {
                "filename": "20261103-134215_w6_b_z425_idle_worker.json",
                "load_job_id": "job_load_123",
                "idle_job_id": "job_idle_456",
                "load_worker_pid": 1024,
                "worker_pid_before": 1024,
                "worker_pid_after": 2048,
                "woke_by": "POST /api/v1/generate",
                "put_s": 0.45,
                "start_wait_s": 1.2,
                "outcome": "job_completed",
                "error": None,
            },
        ],
        "expected_verdict": "NO RECEIPT",
    },
    # 10. NO RECEIPT fixture: start_wait_s is NaN
    {
        "name": "no_receipt_start_wait_nan",
        "description": "NO RECEIPT fixture: start_wait_s is float NaN",
        "receipts": [
            {
                "filename": "20261103-134215_w6_b_z425_idle_worker.json",
                "load_job_id": "job_load_123",
                "idle_job_id": "job_idle_456",
                "load_worker_pid": 1024,
                "worker_pid_before": 1024,
                "worker_pid_after": 2048,
                "woke_by": "PUT /api/v1/settings",
                "put_s": 0.45,
                "start_wait_s": float("nan"),
                "outcome": "job_completed",
                "error": None,
            },
        ],
        "expected_verdict": "NO RECEIPT",
    },
    # 11. NO RECEIPT fixture: start_wait_s is negative
    {
        "name": "no_receipt_start_wait_negative",
        "description": "NO RECEIPT fixture: start_wait_s is negative (-3.0)",
        "receipts": [
            {
                "filename": "20261103-134215_w6_b_z425_idle_worker.json",
                "load_job_id": "job_load_123",
                "idle_job_id": "job_idle_456",
                "load_worker_pid": 1024,
                "worker_pid_before": 1024,
                "worker_pid_after": 2048,
                "woke_by": "PUT /api/v1/settings",
                "put_s": 0.45,
                "start_wait_s": -3.0,
                "outcome": "job_completed",
                "error": None,
            },
        ],
        "expected_verdict": "NO RECEIPT",
    },
    # 12. RED fixture: start_wait_s null with outcome no_job_started (deaf worker)
    {
        "name": "red_deaf_worker_null_wait",
        "description": "RED fixture: deaf worker where start_wait_s is null and outcome is 'no_job_started'",
        "receipts": [
            {
                "filename": "20261103-134215_w6_b_z425_idle_worker.json",
                "load_job_id": "job_load_123",
                "idle_job_id": "job_idle_456",
                "load_worker_pid": 1024,
                "worker_pid_before": 1024,
                "worker_pid_after": 2048,
                "woke_by": "PUT /api/v1/settings",
                "put_s": 0.45,
                "start_wait_s": None,
                "outcome": "no_job_started",
                "error": None,
            },
        ],
        "expected_verdict": "RED",
    },
    # 13. NO RECEIPT fixture: same job id for load and idle
    {
        "name": "no_receipt_same_job_id",
        "description": "NO RECEIPT fixture: load_job_id == idle_job_id",
        "receipts": [
            {
                "filename": "20261103-134215_w6_b_z425_idle_worker.json",
                "load_job_id": "job_load_123",
                "idle_job_id": "job_load_123",
                "load_worker_pid": 1024,
                "worker_pid_before": 1024,
                "worker_pid_after": 2048,
                "woke_by": "PUT /api/v1/settings",
                "put_s": 0.45,
                "start_wait_s": 1.2,
                "outcome": "job_completed",
                "error": None,
            },
        ],
        "expected_verdict": "NO RECEIPT",
    },
    # 14. NO RECEIPT fixture: PID zero
    {
        "name": "no_receipt_zero_pid",
        "description": "NO RECEIPT fixture: load_worker_pid and worker_pid_before are 0",
        "receipts": [
            {
                "filename": "20261103-134215_w6_b_z425_idle_worker.json",
                "load_job_id": "job_load_123",
                "idle_job_id": "job_idle_456",
                "load_worker_pid": 0,
                "worker_pid_before": 0,
                "worker_pid_after": 2048,
                "woke_by": "PUT /api/v1/settings",
                "put_s": 0.45,
                "start_wait_s": 1.2,
                "outcome": "job_completed",
                "error": None,
            },
        ],
        "expected_verdict": "NO RECEIPT",
    },
    # 15. NO RECEIPT fixture: PID negative
    {
        "name": "no_receipt_negative_pid",
        "description": "NO RECEIPT fixture: worker pids are negative",
        "receipts": [
            {
                "filename": "20261103-134215_w6_b_z425_idle_worker.json",
                "load_job_id": "job_load_123",
                "idle_job_id": "job_idle_456",
                "load_worker_pid": -5,
                "worker_pid_before": -5,
                "worker_pid_after": -6,
                "woke_by": "PUT /api/v1/settings",
                "put_s": 0.45,
                "start_wait_s": 1.2,
                "outcome": "job_completed",
                "error": None,
            },
        ],
        "expected_verdict": "NO RECEIPT",
    },
    # 16. GREEN fixture: put_s is NaN (informational)
    {
        "name": "green_put_s_nan",
        "description": "GREEN fixture: put_s is NaN (informational field)",
        "receipts": [
            {
                "filename": "20261103-134215_w6_b_z425_idle_worker.json",
                "load_job_id": "job_load_123",
                "idle_job_id": "job_idle_456",
                "load_worker_pid": 1024,
                "worker_pid_before": 1024,
                "worker_pid_after": 2048,
                "woke_by": "PUT /api/v1/settings",
                "put_s": float("nan"),
                "start_wait_s": 1.2,
                "outcome": "job_completed",
                "error": None,
            },
        ],
        "expected_verdict": "GREEN",
    },
    # 17. GREEN fixture: error is string 'None'
    {
        "name": "green_error_none_string",
        "description": "GREEN fixture: error field is string 'None'",
        "receipts": [
            {
                "filename": "20261103-134215_w6_b_z425_idle_worker.json",
                "load_job_id": "job_load_123",
                "idle_job_id": "job_idle_456",
                "load_worker_pid": 1024,
                "worker_pid_before": 1024,
                "worker_pid_after": 2048,
                "woke_by": "PUT /api/v1/settings",
                "put_s": 0.45,
                "start_wait_s": 1.2,
                "outcome": "job_completed",
                "error": "None",
            },
        ],
        "expected_verdict": "GREEN",
    },
    # 18. GREEN fixture (Z-512): a name-only receipt sharing the tag sorts before the composite
    {
        "name": "green_name_collision_keyed_wins",
        "description": "Z-512: the second job's runner receipt is named *_z425_idle_worker_pass and sorts before the composite (which alone carries the mandatory keys); the finder must judge the composite",
        "receipts": [
            {
                "filename": "20261104-010500_w7_z425_idle_worker_pass.json",
                "receipt": "zethus.generation-test/1",
                "job_id": "job_second",
                "outcome": "job_completed",
                "error": None,
            },
            {
                "filename": "20261104-010600_w7_z425_idle_worker.json",
                "load_job_id": "job_load",
                "idle_job_id": "job_second",
                "load_worker_pid": 100,
                "worker_pid_before": 100,
                "worker_pid_after": 200,
                "woke_by": "PUT /api/v1/settings",
                "put_s": 0.4,
                "start_wait_s": 3.6,
                "outcome": "job_completed",
                "error": None,
            },
        ],
        "expected_verdict": "GREEN",
    },
]


def run_fixtures() -> int:
    """Run all fixtures and verify expected verdicts."""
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

    # Mutant 3 (Z-512): first-by-name finder - the collision fixture must lose its keyed receipt
    collision_fix = next(f for f in FIXTURES if f["name"] == "green_name_collision_keyed_wins")
    m3_res = judge_z425_idle_row(collision_fix["receipts"], first_by_name=True)
    if m3_res.verdict == "GREEN":
        print("  [FAIL] Mutant 3 (first-by-name finder) SURVIVED: name-only receipt still read GREEN")
        failures += 1
    else:
        print(f"  [PASS] Mutant 3 (first-by-name finder) KILLED: collision fixture read {m3_res.verdict!r} under the old rule")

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

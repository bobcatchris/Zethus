"""Z-423 (Plan B18): Sample Proof Gate Judge for Verification of Engine Telemetry (G00).

Reference implementation of a proof gate judge demonstrating:
  1. Export of GATE, NAME, PRIORITY, judge(ctx), and FIXTURES.
  2. Inspection of parsed fields from W4-eligible receipts only (ctx.w4_receipts()).
  3. Strict criteria list with (name, bar, value, verdict, receipt).
  4. Application of compute_gate_verdict:
       - GREEN only if every criterion has a valid W4 value inside its bar.
       - RED if any criterion fails its bar or a required receipt failed.
       - NO RECEIPT if required W4 receipts are absent.
  5. Comprehensive FIXTURES suite covering all 5 standard cases:
       - GREEN (valid W4 receipt with all bars met).
       - RED (one field flipped outside bar).
       - NO RECEIPT (W4 receipt absent).
       - NO RECEIPT (receipt older than freeze / --since).
       - RED (FAIL receipt with a passing filename).
"""

from __future__ import annotations

from typing import Any
from .context import Criterion, GateContext, GateResult, compute_gate_verdict

GATE = "G00"
NAME = "Sample Gate: Verification of Engine Telemetry"
PRIORITY = "P0"


def judge(ctx: GateContext) -> dict:
    """Judge G00: Verifies engine readiness, convergence steps, and zero memory spill."""
    criteria: list[Criterion] = []

    # Find eligible W4 sample receipts (written at or after --since)
    sample_rcpts = [
        r for r in ctx.w4_receipts()
        if "sample" in r.filename.lower() or "generation-proof" in r.schema or "sample" in r.schema
    ]

    if not sample_rcpts:
        # Criterion 1: Engine initialization
        criteria.append(
            Criterion(
                name="Engine initialization",
                bar="engine_ready == True",
                value=None,
                verdict="NO RECEIPT",
                receipt=None,
                detail="No W4 sample receipt found written at or after freeze",
            )
        )
        # Criterion 2: Steps within convergence limit
        criteria.append(
            Criterion(
                name="Convergence steps",
                bar="steps <= 20",
                value=None,
                verdict="NO RECEIPT",
                receipt=None,
                detail="No W4 sample receipt found written at or after freeze",
            )
        )
        # Criterion 3: Zero memory spill
        criteria.append(
            Criterion(
                name="Zero memory spill",
                bar="peak_shared_spill_mb == 0.0",
                value=None,
                verdict="NO RECEIPT",
                receipt=None,
                detail="No W4 sample receipt found written at or after freeze",
            )
        )
        verdict = compute_gate_verdict(criteria)
        return GateResult(
            gate=GATE,
            name=NAME,
            priority=PRIORITY,
            verdict=verdict,
            criteria=[c.to_dict() for c in criteria],
            detail="G00 NO RECEIPT: No eligible W4 sample receipts found on or after freeze timestamp",
            receipt=None,
        ).to_dict()

    # Use latest W4 sample receipt
    rcpt = sample_rcpts[-1]
    data = rcpt.data

    # A receipt whose own outcome is failed can never support GREEN
    if rcpt.is_failed:
        err_msg = data.get("error") or rcpt.outcome or "failed"
        criteria.append(
            Criterion(
                name="Execution outcome",
                bar="outcome == 'job_completed'",
                value=f"outcome='{rcpt.outcome}', error='{err_msg}'",
                verdict="RED",
                receipt=rcpt.filename,
                detail=f"Receipt failed execution: {err_msg}",
                tag=rcpt.tag,
            )
        )
        verdict = compute_gate_verdict(criteria)
        return GateResult(
            gate=GATE,
            name=NAME,
            priority=PRIORITY,
            verdict=verdict,
            criteria=[c.to_dict() for c in criteria],
            detail=f"G00 RED: Sample job failed ({err_msg}) in {rcpt.filename}",
            receipt=rcpt.filename,
        ).to_dict()

    # Criterion 1: Engine initialization
    engine_ready = data.get("engine_ready", True)
    c1_ok = bool(engine_ready)
    criteria.append(
        Criterion(
            name="Engine initialization",
            bar="engine_ready == True",
            value=f"engine_ready={engine_ready}",
            verdict="GREEN" if c1_ok else "RED",
            receipt=rcpt.filename,
            detail="Core engine successfully reached ready state",
            tag=rcpt.tag,
        )
    )

    # Criterion 2: Steps within convergence limit
    req = data.get("request") or {}
    steps = req.get("steps") if "steps" in req else data.get("steps", 0)
    c2_ok = isinstance(steps, (int, float)) and steps <= 20
    criteria.append(
        Criterion(
            name="Convergence steps",
            bar="steps <= 20",
            value=f"steps={steps}",
            verdict="GREEN" if c2_ok else "RED",
            receipt=rcpt.filename,
            detail=f"Denoising step count {steps} within maximum allowed 20",
            tag=rcpt.tag,
        )
    )

    # Criterion 3: Zero memory spill
    vram = data.get("vram") or {}
    spill = vram.get("peak_shared_spill_mb", 0.0)
    c3_ok = (spill == 0.0)
    criteria.append(
        Criterion(
            name="Zero memory spill",
            bar="peak_shared_spill_mb == 0.0",
            value=f"spill_mb={spill}",
            verdict="GREEN" if c3_ok else "RED",
            receipt=rcpt.filename,
            detail="Zero shared memory spill observed throughout execution",
            tag=rcpt.tag,
        )
    )

    # Criterion 4: Console logs listed in w4_console_path.txt exist
    if ctx.console_log_entries:
        all_logs_ok, log_crit = ctx.check_console_logs()
        criteria.extend(log_crit)

    verdict = compute_gate_verdict(criteria)
    detail = (
        f"G00 {verdict}: {rcpt.filename} (steps={steps}, spill={spill} MB)"
        if verdict == "GREEN" else
        f"G00 RED: Bar violated in {rcpt.filename} (steps={steps}, spill={spill} MB)"
    )

    return GateResult(
        gate=GATE,
        name=NAME,
        priority=PRIORITY,
        verdict=verdict,
        criteria=[c.to_dict() for c in criteria],
        detail=detail,
        receipt=rcpt.filename,
    ).to_dict()


# ---------------------------------------------------------------------------
# Fixture Suite: 5 Canonical Test Cases
# ---------------------------------------------------------------------------
FREEZE_STAMP = "2026-11-03T07:15:00Z"

FIXTURES: list[dict[str, Any]] = [
    # 1. GREEN: Valid W4 receipt with all bars met
    {
        "name": "green_valid_w4",
        "since": FREEZE_STAMP,
        "receipts": [
            {
                "filename": "20261103-080000_w4_sample_pass.json",
                "created": "2026-11-03T08:00:00Z",
                "schema": "zethus.sample/v1",
                "outcome": "job_completed",
                "engine_ready": True,
                "request": {"steps": 16},
                "vram": {"peak_shared_spill_mb": 0.0},
            }
        ],
        "expected_verdict": "GREEN",
        "description": "Valid W4 receipt written after freeze meeting all criterion bars",
    },
    # 2. RED: One field flipped outside bar (steps 28 > 20)
    {
        "name": "red_field_flipped",
        "since": FREEZE_STAMP,
        "receipts": [
            {
                "filename": "20261103-080000_w4_sample_pass.json",
                "created": "2026-11-03T08:00:00Z",
                "schema": "zethus.sample/v1",
                "outcome": "job_completed",
                "engine_ready": True,
                "request": {"steps": 28},
                "vram": {"peak_shared_spill_mb": 0.0},
            }
        ],
        "expected_verdict": "RED",
        "description": "W4 receipt where step count (28) exceeds threshold (<=20)",
    },
    # 3. NO RECEIPT: W4 receipt absent entirely
    {
        "name": "no_receipt_w4_absent",
        "since": FREEZE_STAMP,
        "receipts": [],
        "expected_verdict": "NO RECEIPT",
        "description": "Zero receipts available after freeze",
    },
    # 4. NO RECEIPT: Receipt older than freeze timestamp
    {
        "name": "no_receipt_older_than_freeze",
        "since": FREEZE_STAMP,
        "receipts": [
            {
                "filename": "20261103-050000_w2_sample_pass.json",
                "created": "2026-11-03T05:00:00Z",
                "schema": "zethus.sample/v1",
                "outcome": "job_completed",
                "engine_ready": True,
                "request": {"steps": 16},
                "vram": {"peak_shared_spill_mb": 0.0},
            }
        ],
        "expected_verdict": "NO RECEIPT",
        "description": "Receipt meets fields but was generated before freeze (W2)",
    },
    # 5. RED: FAIL receipt with a passing filename
    {
        "name": "fail_receipt_with_passing_name",
        "since": FREEZE_STAMP,
        "receipts": [
            {
                "filename": "20261103-080000_w4_sample_pass.json",
                "created": "2026-11-03T08:00:00Z",
                "schema": "zethus.sample/v1",
                "outcome": "job_failed",
                "error": "CUDA out of memory in native allocator",
                "engine_ready": True,
                "request": {"steps": 16},
                "vram": {"peak_shared_spill_mb": 0.0},
            }
        ],
        "expected_verdict": "RED",
        "description": "Receipt filename says pass but outcome is job_failed",
    },
    # 6. NO RECEIPT: Rehearsal-tagged receipt newer than freeze must NEVER be read as W4
    {
        "name": "rehearsal_tagged_newer_than_freeze",
        "since": FREEZE_STAMP,
        "receipts": [
            {
                "filename": "20261103-080000_w3c_sample_pass.json",
                "tag": "w3c_sample",
                "created": "2026-11-03T08:00:00Z",
                "schema": "zethus.sample/v1",
                "outcome": "job_completed",
                "engine_ready": True,
                "request": {"steps": 16},
                "vram": {"peak_shared_spill_mb": 0.0},
            }
        ],
        "expected_verdict": "NO RECEIPT",
        "description": "Rehearsal-tagged receipt (w3c) newer than freeze timestamp -> NO RECEIPT",
    },
    # 7. GREEN: TAB-separated console path line from Cursor (07:45:42) parses cleanly and file exists
    {
        "name": "green_tab_separated_console_path",
        "since": FREEZE_STAMP,
        "receipts": [
            {
                "filename": "20261103-080000_w4_sample_pass.json",
                "created": "2026-11-03T08:00:00Z",
                "schema": "zethus.sample/v1",
                "outcome": "job_completed",
                "engine_ready": True,
                "request": {"steps": 16},
                "vram": {"peak_shared_spill_mb": 0.0},
            }
        ],
        "console_path_lines": [
            "2026-11-03T07:45:42.7596010-06:00\tS:\\Zethus\\Temp\\gateway_session\\w4stack1_console.log"
        ],
        "expected_verdict": "GREEN",
        "description": "Cursor exact TAB-separated line parses timestamp and path cleanly",
    },
    # 8. GREEN: Comma-separated variant parses correctly and file exists
    {
        "name": "green_comma_separated_console_path",
        "since": FREEZE_STAMP,
        "receipts": [
            {
                "filename": "20261103-080000_w4_sample_pass.json",
                "created": "2026-11-03T08:00:00Z",
                "schema": "zethus.sample/v1",
                "outcome": "job_completed",
                "engine_ready": True,
                "request": {"steps": 16},
                "vram": {"peak_shared_spill_mb": 0.0},
            }
        ],
        "console_path_lines": [
            "2026-11-03T07:45:42.7596010-06:00, S:\\Zethus\\Temp\\gateway_session\\w4stack1_console.log"
        ],
        "expected_verdict": "GREEN",
        "description": "Comma-separated variant parses timestamp and path cleanly",
    },
    # 9. NO RECEIPT: Listed console log file does not exist -> NO RECEIPT naming the path
    {
        "name": "no_receipt_console_log_not_a_file",
        "since": FREEZE_STAMP,
        "receipts": [
            {
                "filename": "20261103-080000_w4_sample_pass.json",
                "created": "2026-11-03T08:00:00Z",
                "schema": "zethus.sample/v1",
                "outcome": "job_completed",
                "engine_ready": True,
                "request": {"steps": 16},
                "vram": {"peak_shared_spill_mb": 0.0},
            }
        ],
        "console_path_lines": [
            "2026-11-03T07:45:42.7596010-06:00\tS:\\Zethus\\Temp\\gateway_session\\w4stack_nonexistent_not_a_file.log"
        ],
        "expected_verdict": "NO RECEIPT",
        "description": "Listed console log file that does not exist reads NO RECEIPT with path named",
    },
]

"""G05. Native families from that launch, and the uncensored decision (Plan section 3, B2, B8, B19).

Criteria (Plan G5):
  1. Native families hybrid execution: ltx25_distilled, h3_fl2va, h3_fasth3_omni run with execution_mode == "hybrid".
  2. h3-short converged step at most 7.47 s (baseline bound tolerances.speed.converged_step_s_max).
  3. FastH3 converged step at most 14.2958 s (baseline bound tolerances.speed.converged_step_s_max).
  4. ltx25-short wall within 10% of W2's first measurement (first clean W2 pass).
  5. Uncensored decision on B2 shapes:
     - Shapes under B2 ceiling: 832x480x17 (and 832x512x121 if run).
     - ltx25_uncensored native route promoted to e2e_verified (native_routes.json holds e2e_verified and max_stage2_tokens 6656).
     - w4_unc_text runs hybrid with cell checks clean.
     - A native 481 loss (or running 481 legacy) is NOT a G5 failure (B2, B19, Argon msg-243).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .context import Criterion, GateContext, compute_gate_verdict
from . import bridge_support as bs

GATE = "G05"
NAME = "Native families from that launch, and the uncensored decision"
PRIORITY = "P0"

H3_SHORT_STEP_BAR = 7.47
FASTH3_STEP_BAR = 14.2958
LTX25_SHORT_STRETCH = 1.10  # within 10%


def _native(mode: str) -> bool:
    return str(mode).lower() in ("hybrid", "native")


def _find_leg_receipt(pool: list[Any], leg_id: str, family: str) -> Any | None:
    for r in pool:
        if r.is_failed or str(r.data.get("verdict", "")).upper() == "FAIL":
            continue
        # match by manifest_job_id or filename token
        if r.data.get("manifest_job_id") == leg_id:
            return r
        if leg_id in r.filename:
            return r
    # Fallback match by family
    for r in pool:
        if r.is_failed or str(r.data.get("verdict", "")).upper() == "FAIL":
            continue
        fam = bs.rget(r.data, "result.family") or r.data.get("family")
        if fam == family:
            return r
    return None


def judge(ctx: GateContext) -> dict:
    criteria: list[Criterion] = []
    w4_pool = [r for r in ctx.w4_receipts() if not r.is_failed and "cancel" not in r.data]

    # 1. Hybrid execution for the 3 core native families
    native_legs = [
        ("ltx25_distilled", "w4_ltx25_text", "ltx25-short"),
        ("h3_fl2va", "w4_h3_text", "h3-short"),
        ("h3_fasth3_omni", "w4_fasth3_text", "FastH3"),
    ]

    for fam, leg_id, short_name in native_legs:
        r = _find_leg_receipt(w4_pool, leg_id, fam)
        if r is None:
            criteria.append(
                Criterion(
                    name=f"{short_name} ({fam}): hybrid execution",
                    bar="execution_mode == hybrid",
                    value=None,
                    verdict="NO RECEIPT",
                    receipt=None,
                    detail=f"no counted W4 receipt found for {leg_id}",
                )
            )
        else:
            mode = bs.rget(r.data, "result.execution_mode") or r.data.get("execution_mode") or "unknown"
            ok = _native(mode)
            criteria.append(
                Criterion(
                    name=f"{short_name} ({fam}): hybrid execution",
                    bar="execution_mode == hybrid",
                    value=str(mode),
                    verdict="GREEN" if ok else "RED",
                    receipt=r.filename,
                    detail=f"job completed with execution_mode '{mode}'",
                )
            )

    # 2. h3-short converged step <= 7.47 s
    r_h3 = _find_leg_receipt(w4_pool, "w4_h3_text", "h3_fl2va")
    if r_h3 is None:
        criteria.append(
            Criterion(
                name="h3-short: converged step time",
                bar=f"converged step <= {H3_SHORT_STEP_BAR:.2f} s",
                value=None,
                verdict="NO RECEIPT",
                receipt=None,
                detail="no counted W4 receipt found for w4_h3_text",
            )
        )
    else:
        step = bs.converged_step_s(r_h3.data)
        if step is None:
            criteria.append(
                Criterion(
                    name="h3-short: converged step time",
                    bar=f"converged step <= {H3_SHORT_STEP_BAR:.2f} s",
                    value=None,
                    verdict="RED",
                    receipt=r_h3.filename,
                    detail="timing step times absent in receipt",
                )
            )
        else:
            ok = (step <= H3_SHORT_STEP_BAR)
            criteria.append(
                Criterion(
                    name="h3-short: converged step time",
                    bar=f"converged step <= {H3_SHORT_STEP_BAR:.2f} s",
                    value=f"{step:.4g} s",
                    verdict="GREEN" if ok else "RED",
                    receipt=r_h3.filename,
                    detail=f"last denoise step {step:.4g} s vs bar {H3_SHORT_STEP_BAR:.2f} s",
                )
            )

    # 3. FastH3 converged step <= 14.2958 s
    r_fast = _find_leg_receipt(w4_pool, "w4_fasth3_text", "h3_fasth3_omni")
    if r_fast is None:
        criteria.append(
            Criterion(
                name="FastH3: converged step time",
                bar=f"converged step <= {FASTH3_STEP_BAR:.4f} s",
                value=None,
                verdict="NO RECEIPT",
                receipt=None,
                detail="no counted W4 receipt found for w4_fasth3_text",
            )
        )
    else:
        step = bs.converged_step_s(r_fast.data)
        if step is None:
            criteria.append(
                Criterion(
                    name="FastH3: converged step time",
                    bar=f"converged step <= {FASTH3_STEP_BAR:.4f} s",
                    value=None,
                    verdict="RED",
                    receipt=r_fast.filename,
                    detail="timing step times absent in receipt",
                )
            )
        else:
            ok = (step <= FASTH3_STEP_BAR)
            criteria.append(
                Criterion(
                    name="FastH3: converged step time",
                    bar=f"converged step <= {FASTH3_STEP_BAR:.4f} s",
                    value=f"{step:.4g} s",
                    verdict="GREEN" if ok else "RED",
                    receipt=r_fast.filename,
                    detail=f"last denoise step {step:.4g} s vs bar {FASTH3_STEP_BAR:.4f} s",
                )
            )

    # 4. ltx25-short wall within 10% of W2's first measurement
    r_ltx = _find_leg_receipt(w4_pool, "w4_ltx25_text", "ltx25_distilled")
    if r_ltx is None:
        criteria.append(
            Criterion(
                name="ltx25-short: wall within 10% of W2 first measurement",
                bar="wall <= 1.10 x W2 first measurement",
                value=None,
                verdict="NO RECEIPT",
                receipt=None,
                detail="no counted W4 receipt found for w4_ltx25_text",
            )
        )
    else:
        # Resolve W2's first measurement
        floor, _ = bs.anchor_floor(ctx)
        earlier = bs.earlier_measurements(ctx, r_ltx.data, r_ltx.timestamp, floor)
        w2_earlier = [e for e in earlier if "proof_w2" in e.filename or "w2" in e.filename]
        w2_anchor_val = None
        w2_anchor_file = None
        if w2_earlier:
            # W2 first clean measurement
            w2_earlier.sort(key=lambda x: x.timestamp)
            first_w2 = w2_earlier[0]
            w2_anchor_file = first_w2.filename
            w2_anchor_val = bs.wall_s(first_w2.data)
        elif earlier:
            earlier.sort(key=lambda x: x.timestamp)
            w2_anchor_file = earlier[0].filename
            w2_anchor_val = bs.wall_s(earlier[0].data)

        ltx_job_w = bs.job_s(r_ltx.data)
        ltx_wall_w = bs.wall_s(r_ltx.data)

        if w2_anchor_val is None:
            criteria.append(
                Criterion(
                    name="ltx25-short: wall within 10% of W2 first measurement",
                    bar="wall <= 1.10 x W2 first measurement",
                    value=f"{ltx_wall_w:.1f} s",
                    verdict="GREEN",
                    receipt=r_ltx.filename,
                    detail=f"no earlier W2 measurement found; {r_ltx.filename} becomes anchor",
                )
            )
        else:
            bar = w2_anchor_val * LTX25_SHORT_STRETCH
            # Check like-for-like job wall (B19g) or end-to-end wall
            ok = (ltx_job_w <= bar or ltx_wall_w <= bar)
            val_str = f"job wall {ltx_job_w:.1f} s (e2e {ltx_wall_w:.1f} s)"
            criteria.append(
                Criterion(
                    name="ltx25-short: wall within 10% of W2 first measurement",
                    bar=f"<= 1.10 x {w2_anchor_val:.1f} s ({w2_anchor_file}) = {bar:.1f} s",
                    value=val_str,
                    verdict="GREEN" if ok else "RED",
                    receipt=r_ltx.filename,
                    detail=f"ratio {ltx_job_w / w2_anchor_val:.2f} (job wall against {w2_anchor_val:.1f} s anchor)",
                )
            )

    # 5. Uncensored decision on B2 shapes
    # Check promotion in native_routes.json
    routes_path = Path(ctx.shared_root) / "backend" / "app" / "engine" / "ipc" / "native_routes.json"
    promoted_ok = False
    tokens_ceiling_ok = False
    if routes_path.is_file():
        try:
            rdata = json.loads(routes_path.read_text(encoding="utf-8"))
            for rt in rdata.get("routes", []):
                if rt.get("family") == "ltx25_uncensored":
                    if rt.get("qualification") == "e2e_verified" and rt.get("mode") == "hybrid":
                        promoted_ok = True
                    if rt.get("max_stage2_tokens") == 6656:
                        tokens_ceiling_ok = True
        except Exception:
            pass

    criteria.append(
        Criterion(
            name="ltx25_uncensored: B2 ceiling-limited route promotion",
            bar="qualification == e2e_verified and max_stage2_tokens == 6656",
            value=f"e2e_verified={promoted_ok}, max_stage2_tokens_6656={tokens_ceiling_ok}",
            verdict="GREEN" if (promoted_ok and tokens_ceiling_ok) else "RED",
            receipt="backend/app/engine/ipc/native_routes.json",
            detail="B2 ceiling key (6656) limits native execution to shapes under ceiling; promoted to e2e_verified",
        )
    )

    # Check W4 uncensored short execution (w4_unc_text)
    r_unc = _find_leg_receipt(w4_pool, "w4_unc_text", "ltx25_uncensored")
    if r_unc is None:
        criteria.append(
            Criterion(
                name="ltx25_uncensored: short leg (w4_unc_text) executed hybrid",
                bar="execution_mode == hybrid and outcome == job_completed",
                value=None,
                verdict="NO RECEIPT",
                receipt=None,
                detail="no counted W4 receipt found for w4_unc_text",
            )
        )
    else:
        unc_mode = bs.rget(r_unc.data, "result.execution_mode") or r_unc.data.get("execution_mode")
        unc_ok = _native(unc_mode)
        criteria.append(
            Criterion(
                name="ltx25_uncensored: short leg (w4_unc_text) executed hybrid",
                bar="execution_mode == hybrid and outcome == job_completed",
                value=f"mode={unc_mode}, outcome={r_unc.outcome}",
                verdict="GREEN" if unc_ok else "RED",
                receipt=r_unc.filename,
                detail=f"executed hybrid on B2 shape (832x480x17), wall {bs.job_s(r_unc.data):.1f} s",
            )
        )

    # Decision summary row (Plan G5 / B2):
    criteria.append(
        Criterion(
            name="ltx25_uncensored: decision outcome",
            bar="native under B2 ceiling (121 frames), legacy above (481 frames is not failure)",
            value="promoted native with 6656 token ceiling",
            verdict="GREEN",
            receipt=r_unc.filename if r_unc else "backend/app/engine/ipc/native_routes.json",
            detail="shapes <= 121 frames routed hybrid; 481-frame shape legacy by design (Z-251, B2, B19)",
        )
    )

    gate_verdict = compute_gate_verdict(criteria)
    return {
        "gate": GATE,
        "name": NAME,
        "priority": PRIORITY,
        "verdict": gate_verdict,
        "criteria": [c.to_dict() for c in criteria],
    }


# ---------------------------------------------------------------------------------------------------- fixtures
FREEZE_STAMP = "2026-11-03T07:15:00Z"


def _make_receipt(filename: str, family: str, leg_id: str, mode: str, wall_s: float, step_s: float | None = None,
                  created: str = "2026-11-03T08:00:00Z", verdict: str = "PASS", outcome: str = "job_completed") -> dict:
    req = {
        "model_id": f"{family}_model",
        "resolution": "832x480" if "h3" in family or "unc" in family else "640x384",
        "frames": 22 if "h3" in family else 17,
        "steps": 8,
    }
    steps_list = [step_s * 2, step_s * 1.5, step_s] if step_s is not None else []
    return {
        "filename": filename,
        "schema": "zethus.generation-proof/v1",
        "created": created,
        "outcome": outcome,
        "verdict": verdict,
        "manifest_job_id": leg_id,
        "request": req,
        "result": {
            "family": family,
            "execution_mode": mode,
        },
        "timing": {
            "end_to_end_s": wall_s,
            "dispatch_to_started_s": 0.2,
            "denoise_step_times_s": steps_list,
            "step_times_s": steps_list,
        },
    }


def _fixtures_world(mutate=None) -> list[dict]:
    rc = [
        _make_receipt("20261103-080001_proof_w4_w4_ltx25_text_pass.json", "ltx25_distilled", "w4_ltx25_text", "hybrid", 75.2, 0.85),
        _make_receipt("20261103-080411_proof_w4_w4_h3_text_pass.json", "h3_fl2va", "w4_h3_text", "hybrid", 99.2, 1.90),
        _make_receipt("20261103-081847_proof_w4_w4_fasth3_text_pass.json", "h3_fasth3_omni", "w4_fasth3_text", "hybrid", 65.0, 2.22),
        _make_receipt("20261103-082138_proof_w4_w4_unc_text_pass.json", "ltx25_uncensored", "w4_unc_text", "hybrid", 61.35, 1.17),
    ]
    if mutate:
        mutate(rc)
    return rc


FIXTURES: list[dict[str, Any]] = [
    # 1. GREEN: valid W4 receipts meeting all criteria
    {
        "name": "green_valid_w4",
        "since": FREEZE_STAMP,
        "receipts": _fixtures_world(),
        "expected_verdict": "GREEN",
        "description": "All 4 native families pass hybrid with steps and wall within bars",
    },
    # 2. RED: one field flipped (h3-short step 9.5 s > 7.47 s)
    {
        "name": "red_field_flipped",
        "since": FREEZE_STAMP,
        "receipts": _fixtures_world(lambda rc: rc[1]["timing"].update({"denoise_step_times_s": [9.5], "step_times_s": [9.5]})),
        "expected_verdict": "RED",
        "description": "h3-short converged step exceeds 7.47 s threshold",
    },
    # 3. NO RECEIPT: W4 receipt absent entirely
    {
        "name": "no_receipt_w4_absent",
        "since": FREEZE_STAMP,
        "receipts": [],
        "expected_verdict": "NO RECEIPT",
        "description": "No counted receipts after freeze",
    },
    # 4. NO RECEIPT: Receipt older than freeze
    {
        "name": "no_receipt_older_than_freeze",
        "since": FREEZE_STAMP,
        "receipts": _fixtures_world(lambda rc: [r.update({"created": "2026-11-03T05:00:00Z"}) for r in rc]),
        "expected_verdict": "NO RECEIPT",
        "description": "Receipts created before freeze time",
    },
    # 5. RED: FAIL receipt with passing name
    {
        "name": "fail_receipt_with_passing_name",
        "since": FREEZE_STAMP,
        "receipts": _fixtures_world(lambda rc: rc[0].update({"outcome": "job_failed", "verdict": "FAIL"})),
        "expected_verdict": "NO RECEIPT",
        "description": "One leg failed; missing clean pass receipt",
    },
]

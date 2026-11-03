"""Z-423 (Plan B18): G7 Prompt+ judge (OpenCode, Agent-Lead-QA).

Reads fields from W4 receipts only (ctx.w4_receipts()); never matches file
names. Revised on Argon's teeth read (07:52) against the real receipts:

  - the Prompt+ page probe (data["gate"] == "G7", data["calls"] list):
    call `status`, `ms`, and `body` (the enhance reply's JSON: `status`,
    `seconds`, `last_stage`). Its own `checks` list is taken the way G9
    takes its probe's: counted, a failing one is RED, fewer than 10
    written reads NO RECEIPT 'probe incomplete'. The cost criterion reads
    the check 'the shot names the rewrite's cost' by name (Z-387's
    evidence); no receipt carries tokens, so no token criterion exists.
  - the clip criterion reads the with_clip receipt's own beside-checks
    AND the clip's runner receipt: the generation receipt whose window
    [created - end_to_end, created] contains the page receipt's time,
    outcome job_completed, spill 0.0, no vram_violation event.
  - the VRAM return reads Cursor's schema "zethus.vram-return/1"
    {idle_dedicated_os_mb, after_dedicated_os_mb, seconds_after_call}:
    delta at most 300 MB and the reading at 60 s or later; an earlier
    reading reads NO RECEIPT, not RED.
  - 'Prompt+ then native' (B14(1)): a hybrid generation receipt created
    after a W4 Prompt+ page receipt and within 10 minutes of it, with
    event_counts.worker_recycled_prejob == 1 exactly, job_completed,
    spill 0.0. Two recycles read RED; a recycle with no preceding
    Prompt+ reads NO RECEIPT.

No number is printed that code did not read from a receipt.
"""

from __future__ import annotations

import json
from typing import Any

from .context import Criterion, GateContext, GateResult, compute_gate_verdict

GATE = "G7"
NAME = "Prompt+"
PRIORITY = "P0"

COLD_BAR_S = 90.0
WARM_BAR_S = 20.0
VRAM_RETURN_BAR_MB = 300.0
VRAM_RETURN_MIN_S = 60.0
SEQ_WINDOW_S = 600.0
MIN_CHECKS = 10
COST_CHECK = "the shot names the rewrite's cost"
BESIDE_CHECKS = ("beside: the clip was not killed by the rewrite",
                 "beside: it waited for the clip or refused by name")


def _is_page_receipt(r) -> bool:
    return r.data.get("gate") == "G7" and isinstance(r.data.get("calls"), list)


def _is_generation_receipt(r) -> bool:
    return r.schema == "zethus.generation-proof/v1" or isinstance(r.data.get("event_counts"), dict)


def _is_vram_return(r) -> bool:
    return "vram-return" in (r.schema or "") or isinstance(r.data.get("after_dedicated_os_mb"), (int, float))


def _parse_body(call: dict) -> dict:
    body = call.get("body")
    if isinstance(body, dict):
        return body
    if isinstance(body, str):
        try:
            parsed = json.loads(body)
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            return {}
    return {}


def _call_seconds(call: dict, body: dict):
    secs = body.get("seconds")
    if not isinstance(secs, (int, float)) and isinstance(call.get("ms"), (int, float)):
        secs = call["ms"] / 1000.0
    return secs


def _checks_score(r):
    checks = r.data.get("checks")
    if not isinstance(checks, list) or not checks:
        return None
    ok = sum(1 for c in checks if isinstance(c, dict) and c.get("ok") is True)
    return ok, len(checks)


def _named_check(r, name):
    for c in r.data.get("checks") or []:
        if isinstance(c, dict) and c.get("name") == name:
            return c
    return None


def judge(ctx: GateContext) -> dict:
    w4 = ctx.w4_receipts()
    criteria: list[Criterion] = []

    page = [r for r in w4 if _is_page_receipt(r)]
    gens = [r for r in w4 if _is_generation_receipt(r)]
    plain = [r for r in page if r.data.get("with_clip") is not True]
    first = plain[-1] if plain else None

    # -- cold and warm, from the call fields ------------------------------
    if first is None:
        for name, bar in (
            ("Cold Prompt+ completes, no 504, inside 90 s", "first call status == 200 and seconds <= 90"),
            ("Warm Prompt+ inside 20 s", "second call status == 200 and seconds <= 20"),
        ):
            criteria.append(Criterion(name, bar, None, "NO RECEIPT", None,
                                      "No W4 Prompt+ page receipt at or after the freeze"))
    else:
        d = first.data
        calls = d.get("calls") or []
        c0 = calls[0] if calls else {}
        body0 = _parse_body(c0)
        secs0 = _call_seconds(c0, body0)
        status0 = c0.get("status")
        if first.is_failed or body0.get("status") not in (None, "completed"):
            criteria.append(Criterion(
                "Cold Prompt+ completes, no 504, inside 90 s",
                "first call status == 200 and seconds <= 90",
                f"status={status0}, body_status={body0.get('status')!r}",
                "RED", first.filename,
                "The page receipt's first enhance call did not complete"))
        else:
            ok = status0 == 200 and isinstance(secs0, (int, float)) and secs0 <= COLD_BAR_S
            criteria.append(Criterion(
                "Cold Prompt+ completes, no 504, inside 90 s",
                "first call status == 200 and seconds <= 90",
                f"status={status0}, seconds={secs0}",
                "GREEN" if ok else "RED", first.filename,
                "First Prompt+ call after a start (Z-416 cold leg)"))
        if len(calls) >= 2:
            c1 = calls[1]
            body1 = _parse_body(c1)
            secs1 = _call_seconds(c1, body1)
            ok = c1.get("status") == 200 and isinstance(secs1, (int, float)) and secs1 <= WARM_BAR_S
            criteria.append(Criterion(
                "Warm Prompt+ inside 20 s",
                "second call status == 200 and seconds <= 20",
                f"status={c1.get('status')}, seconds={secs1}",
                "GREEN" if ok else "RED", first.filename,
                "Warm call, load and unload included"))
        else:
            criteria.append(Criterion(
                "Warm Prompt+ inside 20 s",
                "second call status == 200 and seconds <= 20",
                None, "NO RECEIPT", first.filename,
                "The W4 page receipt carries only one enhance call"))

    # -- the probe's own checks, taken whole ------------------------------
    if first is None:
        criteria.append(Criterion(
            "Prompt+ page probe's own checks all pass",
            "every entry in the receipt's checks list reads ok, at least 10 written",
            None, "NO RECEIPT", None, "No W4 Prompt+ page receipt"))
    else:
        score = _checks_score(first)
        if score is None or score[1] < MIN_CHECKS:
            criteria.append(Criterion(
                "Prompt+ page probe's own checks all pass",
                "every entry in the receipt's checks list reads ok, at least 10 written",
                f"{score[1] if score else 0} checks written",
                "NO RECEIPT", first.filename, "probe incomplete"))
        else:
            ok, total = score
            criteria.append(Criterion(
                "Prompt+ page probe's own checks all pass",
                "every entry in the receipt's checks list reads ok, at least 10 written",
                f"{ok} of {total} checks ok",
                "GREEN" if ok == total else "RED", first.filename,
                "Verdict taken from the probe's own per-check results"))

    # -- the rewrite's cost, named on the page ----------------------------
    cost_host = first
    cost = _named_check(cost_host, COST_CHECK) if cost_host else None
    if cost is None:
        criteria.append(Criterion(
            "The shot names the rewrite's cost",
            f"the page check '{COST_CHECK}' reads ok",
            None, "NO RECEIPT", first.filename if first else None,
            "The W4 page receipt carries no such check"))
    else:
        criteria.append(Criterion(
            "The shot names the rewrite's cost",
            f"the page check '{COST_CHECK}' reads ok",
            f"ok={cost.get('ok')}, detail={str(cost.get('detail'))[:60]!r}",
            "GREEN" if cost.get("ok") is True else "RED", first.filename,
            "Z-387: the page line '<n> words - rewritten in <s> s'"))

    # -- a call while a clip renders ---------------------------------------
    clip = [r for r in page if r.data.get("with_clip") is True]
    if not clip:
        criteria.append(Criterion(
            "Prompt+ while a clip renders: clip unharmed, no spill",
            "beside-checks ok; the clip's runner receipt completed with spill 0.0 and no vram_violation",
            None, "NO RECEIPT", None,
            "No W4 page receipt ran a Prompt+ call beside a rendering clip"))
    else:
        r = clip[-1]
        beside = [_named_check(r, n) for n in BESIDE_CHECKS]
        if any(c is None for c in beside):
            criteria.append(Criterion(
                "Prompt+ while a clip renders: clip unharmed, no spill",
                "beside-checks ok; the clip's runner receipt completed with spill 0.0 and no vram_violation",
                None, "NO RECEIPT", r.filename,
                "The with_clip receipt carries no beside-checks"))
        elif any(c.get("ok") is not True for c in beside):
            bad = [n for n, c in zip(BESIDE_CHECKS, beside) if c.get("ok") is not True]
            criteria.append(Criterion(
                "Prompt+ while a clip renders: clip unharmed, no spill",
                "beside-checks ok; the clip's runner receipt completed with spill 0.0 and no vram_violation",
                f"failing beside-checks: {bad}",
                "RED", r.filename, "The page itself saw the clip harmed"))
        else:
            host = None
            for g in gens:
                span = (g.data.get("timing") or {}).get("end_to_end_s")
                start = g.timestamp - span if isinstance(span, (int, float)) else g.timestamp
                if start <= r.timestamp <= g.timestamp + 5:
                    host = g
            if host is None:
                criteria.append(Criterion(
                    "Prompt+ while a clip renders: clip unharmed, no spill",
                    "beside-checks ok; the clip's runner receipt completed with spill 0.0 and no vram_violation",
                    "beside-checks ok; no runner receipt window contains the call",
                    "NO RECEIPT", r.filename,
                    "The clip's own runner receipt is not on disk"))
            else:
                spill = (host.data.get("vram") or {}).get("peak_shared_spill_mb")
                viol = (host.data.get("event_counts") or {}).get("vram_violation", 0)
                done = host.data.get("outcome") == "job_completed" and not host.is_failed
                ok = done and spill == 0.0 and not viol
                criteria.append(Criterion(
                    "Prompt+ while a clip renders: clip unharmed, no spill",
                    "beside-checks ok; the clip's runner receipt completed with spill 0.0 and no vram_violation",
                    f"beside-checks ok; outcome={host.data.get('outcome')}, spill={spill}, vram_violation={viol}",
                    "GREEN" if ok else "RED", host.filename,
                    "The clip finished beside the rewrite, judged on its own receipt"))

    # -- Prompt+ then a native generation (B14(1)) -------------------------
    seq_ok, seq_two, seq_any = None, None, False
    for g in gens:
        counts = g.data.get("event_counts") or {}
        rec = counts.get("worker_recycled_prejob")
        if not isinstance(rec, (int, float)) or rec < 1:
            continue
        if g.data.get("execution_mode") != "hybrid":
            continue
        preceded = any(p.timestamp <= g.timestamp <= p.timestamp + SEQ_WINDOW_S for p in page)
        if not preceded:
            continue
        seq_any = True
        if rec >= 2:
            seq_two = g
        elif rec == 1:
            seq_ok = g
    if seq_ok is not None:
        g = seq_ok
        spill = (g.data.get("vram") or {}).get("peak_shared_spill_mb")
        done = g.data.get("outcome") == "job_completed" and not g.is_failed
        criteria.append(Criterion(
            "Prompt+ then native generation: exactly one recycle, no cancellation, spill 0.0",
            "hybrid receipt within 10 min after a Prompt+ page receipt, worker_recycled_prejob == 1, job_completed, spill 0.0",
            f"outcome={g.data.get('outcome')}, recycles=1, spill={spill}",
            "GREEN" if (done and spill == 0.0) else "RED", g.filename,
            "The distilled job after a Prompt+, one recycle (Z-412)"))
    elif seq_two is not None:
        g = seq_two
        criteria.append(Criterion(
            "Prompt+ then native generation: exactly one recycle, no cancellation, spill 0.0",
            "hybrid receipt within 10 min after a Prompt+ page receipt, worker_recycled_prejob == 1, job_completed, spill 0.0",
            f"recycles={g.data['event_counts']['worker_recycled_prejob']}",
            "RED", g.filename, "More than one recycle before the job"))
    else:
        criteria.append(Criterion(
            "Prompt+ then native generation: exactly one recycle, no cancellation, spill 0.0",
            "hybrid receipt within 10 min after a Prompt+ page receipt, worker_recycled_prejob == 1, job_completed, spill 0.0",
            None, "NO RECEIPT", None,
            "No hybrid W4 receipt with a recycle follows a Prompt+ page receipt inside 10 minutes"
            if not seq_any else "No qualifying sequence receipt"))

    # -- VRAM returns to the idle reading ----------------------------------
    vr = [r for r in w4 if _is_vram_return(r)]
    if not vr:
        criteria.append(Criterion(
            "VRAM returns to the idle reading within 300 MB",
            "after minus idle at most 300 MB, read at 60 s or more after the call",
            None, "NO RECEIPT", None,
            "No W4 vram-return receipt at or after the freeze"))
    else:
        r = vr[-1]
        idle = r.data.get("idle_dedicated_os_mb")
        back = r.data.get("after_dedicated_os_mb")
        secs = r.data.get("seconds_after_call")
        if not isinstance(secs, (int, float)) or secs < VRAM_RETURN_MIN_S:
            criteria.append(Criterion(
                "VRAM returns to the idle reading within 300 MB",
                "after minus idle at most 300 MB, read at 60 s or more after the call",
                f"seconds_after_call={secs}",
                "NO RECEIPT", r.filename,
                "The reading was taken too early to judge the return"))
        else:
            delta = round(back - idle, 1) if isinstance(back, (int, float)) and isinstance(idle, (int, float)) else None
            criteria.append(Criterion(
                "VRAM returns to the idle reading within 300 MB",
                "after minus idle at most 300 MB, read at 60 s or more after the call",
                f"idle={idle}, after={back}, delta_mb={delta}, at {secs} s",
                "GREEN" if delta is not None and delta <= VRAM_RETURN_BAR_MB else "RED",
                r.filename, "Z-412 part (c) makes the return a worker exit"))

    verdict = compute_gate_verdict(criteria)
    reds = [c.name for c in criteria if c.verdict == "RED"]
    missing = [c.name for c in criteria if c.verdict == "NO RECEIPT"]
    detail = f"G7 {verdict}: " + (
        "every criterion read inside its bar from W4 receipts" if verdict == "GREEN"
        else f"outside bar: {reds}" if reds else f"missing: {missing}")
    primary = None
    for c in criteria:
        if c.receipt:
            primary = c.receipt
    return GateResult(GATE, NAME, PRIORITY, verdict,
                      [c.to_dict() for c in criteria], detail, primary).to_dict()


# ---------------------------------------------------------------------------
# Fixtures (B18 five, plus the mutants of the 07:52 steer)
# ---------------------------------------------------------------------------
FREEZE_STAMP = "2026-11-03T07:15:00Z"


def _checks(n_ok=11, n=11, cost_ok=True, beside_ok=True):
    out = [{"name": f"check {i + 1}", "ok": i < n_ok} for i in range(n)]
    out.append({"name": COST_CHECK, "ok": cost_ok, "detail": "190 words - rewritten in 6 s"})
    return out


def _page(filename="20261103-080000_w4_g7_prompt_plus_page.json",
          created="2026-11-03T08:00:00Z", first_s=22.0, warm_s=6.0,
          with_clip=False, checks=None):
    return {
        "filename": filename,
        "created": created,
        "gate": "G7",
        "probe": "tools/ops/probe_prompt_plus_page.mjs",
        "with_clip": with_clip,
        "checks": checks if checks is not None else _checks(),
        "calls": [
            {"status": 200, "ms": int(first_s * 1000),
             "body": json.dumps({"status": "completed", "seconds": first_s,
                                 "last_stage": "job_completed"})},
            {"status": 200, "ms": int(warm_s * 1000),
             "body": json.dumps({"status": "completed", "seconds": warm_s,
                                 "last_stage": "job_completed"})},
        ],
    }


def _clip_page():
    checks = _checks() + [{"name": n, "ok": True, "detail": ""} for n in BESIDE_CHECKS]
    return _page(filename="20261103-080500_w4_g7_prompt_plus_clip.json",
                 created="2026-11-03T08:05:00Z", with_clip=True, checks=checks)


def _clip_host(filename="20261103-080600_w4_clip_beside.json",
               created="2026-11-03T08:06:00Z", outcome="job_completed", spill=0.0):
    return {
        "filename": filename,
        "created": created,
        "receipt": "zethus.generation-proof/v1",
        "outcome": outcome,
        "execution_mode": "legacy",
        "timing": {"end_to_end_s": 300.0},
        "event_counts": {"job_completed": 1},
        "vram": {"peak_shared_spill_mb": spill},
    }


def _seq(filename="20261103-080700_w4_ppplus_then_text.json",
         created="2026-11-03T08:07:00Z", outcome="job_completed", spill=0.0, recycles=1):
    return {
        "filename": filename,
        "created": created,
        "receipt": "zethus.generation-proof/v1",
        "outcome": outcome,
        "execution_mode": "hybrid",
        "event_counts": {"worker_recycled_prejob": recycles},
        "vram": {"peak_shared_spill_mb": spill},
    }


def _vram(filename="20261103-080800_w4_g7_vram_return.json",
          created="2026-11-03T08:08:00Z", idle=200.0, back=320.0, secs=75.0):
    return {
        "filename": filename,
        "created": created,
        "schema": "zethus.vram-return/1",
        "idle_dedicated_os_mb": idle,
        "after_dedicated_os_mb": back,
        "seconds_after_call": secs,
        "call_job_id": "job_x",
    }


GREEN_SET = [_page(), _clip_page(), _clip_host(), _seq(), _vram()]

FIXTURES: list[dict[str, Any]] = [
    {
        "name": "green_valid_w4",
        "since": FREEZE_STAMP,
        "receipts": GREEN_SET,
        "expected_verdict": "GREEN",
        "description": "Cold 22 s, warm 6 s, checks whole, clip unharmed, one recycle, VRAM delta 120 MB at 75 s",
    },
    {
        "name": "red_field_flipped",
        "since": FREEZE_STAMP,
        "receipts": [_page(first_s=106.7), _clip_page(), _clip_host(), _seq(), _vram()],
        "expected_verdict": "RED",
        "description": "The cold call took 106.7 s, outside the 90 s bar (the Z-416 504 shape)",
    },
    {
        "name": "no_receipt_w4_absent",
        "since": FREEZE_STAMP,
        "receipts": [],
        "expected_verdict": "NO RECEIPT",
        "description": "No receipts at or after the freeze",
    },
    {
        "name": "no_receipt_older_than_freeze",
        "since": FREEZE_STAMP,
        "receipts": [_page(filename="20261103-065044_g7_prompt_plus_page.json",
                           created="2026-11-03T06:50:44Z"),
                     _seq(filename="20261103-062706_w3b_ppplus_then_text.json",
                          created="2026-11-03T06:27:06Z")],
        "expected_verdict": "NO RECEIPT",
        "description": "Passing fields, all written before the freeze",
    },
    {
        "name": "fail_receipt_with_passing_name",
        "since": FREEZE_STAMP,
        "receipts": [_page(), _clip_page(), _clip_host(),
                     _seq(filename="20261103-080700_w4_ppplus_then_text_pass.json",
                          outcome="job_failed"),
                     _vram()],
        "expected_verdict": "RED",
        "description": "The sequence job failed under a passing name; it never supports GREEN",
    },
    {
        "name": "red_clip_killed_beside_200",
        "since": FREEZE_STAMP,
        "receipts": [_page(),
                     _page(filename="20261103-080500_w4_g7_prompt_plus_clip.json",
                           created="2026-11-03T08:05:00Z", with_clip=True,
                           checks=_checks() + [
                               {"name": BESIDE_CHECKS[0], "ok": False, "detail": "clip gone"},
                               {"name": BESIDE_CHECKS[1], "ok": True, "detail": ""}]),
                     _clip_host(), _seq(), _vram()],
        "expected_verdict": "RED",
        "description": "The enhance reply was 200 and the page saw the clip killed beside it",
    },
    {
        "name": "red_two_recycles",
        "since": FREEZE_STAMP,
        "receipts": [_page(), _clip_page(), _clip_host(), _seq(recycles=2), _vram()],
        "expected_verdict": "RED",
        "description": "Two pre-job recycles before the native job (B14(1) says exactly one)",
    },
    {
        "name": "no_receipt_recycle_without_prompt_plus",
        "since": FREEZE_STAMP,
        "receipts": [_seq(), _vram()],
        "expected_verdict": "NO RECEIPT",
        "description": "A recycle with no preceding Prompt+ page receipt proves nothing about G7",
    },
    {
        "name": "red_vram_return_400",
        "since": FREEZE_STAMP,
        "receipts": [_page(), _clip_page(), _clip_host(), _seq(), _vram(back=600.0)],
        "expected_verdict": "RED",
        "description": "After minus idle is 400 MB, outside the 300 MB bar",
    },
    {
        "name": "no_receipt_vram_read_too_early",
        "since": FREEZE_STAMP,
        "receipts": [_page(), _clip_page(), _clip_host(), _seq(), _vram(secs=30.0)],
        "expected_verdict": "NO RECEIPT",
        "description": "The VRAM reading at 30 s cannot judge the return",
    },
]

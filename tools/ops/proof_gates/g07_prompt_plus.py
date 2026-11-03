"""Z-423 (Plan B18): G7 Prompt+ judge (OpenCode, Agent-Lead-QA).

Reads fields from W4 receipts only (ctx.w4_receipts()); never matches file
names. Receipt shapes read (all observed on disk in W2/W3 receipts):

  - the Prompt+ page probe (data["gate"] == "G7", data["calls"] a list):
    each call carries `status` (HTTP), `ms` (wall), and `body`, the JSON
    string of the enhance reply with `status`, `seconds`, `last_stage`,
    `enhanced_prompt`. `with_clip` says the call ran beside a rendering clip.
  - a generation proof receipt (schema "zethus.generation-proof/v1"):
    `outcome`, `event_counts` (the event tallies, incl.
    `worker_recycled_prejob`), and `vram.peak_shared_spill_mb`.

Criteria are the plan's G7 text plus B12(3), B13(1) and B14(1). A criterion
whose receipt field does not exist yet reads NO RECEIPT and names itself;
no number is printed that code did not read from a receipt.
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


def _is_page_receipt(r) -> bool:
    return r.data.get("gate") == "G7" and isinstance(r.data.get("calls"), list)


def _is_generation_receipt(r) -> bool:
    return r.schema == "zethus.generation-proof/v1" or isinstance(r.data.get("event_counts"), dict)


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


def judge(ctx: GateContext) -> dict:
    w4 = ctx.w4_receipts()
    criteria: list[Criterion] = []

    page = [r for r in w4 if _is_page_receipt(r)]
    gens = [r for r in w4 if _is_generation_receipt(r)]

    # -- 1+2+3: cold and warm Prompt+ through the page -------------------
    plain = [r for r in page if r.data.get("with_clip") is not True]
    first = plain[-1] if plain else (page[-1] if page else None)
    if first is None:
        for name, bar in (
            ("Cold Prompt+ completes, no 504, inside 90 s", "first call status == 200 and seconds <= 90"),
            ("Warm Prompt+ inside 20 s", "second call status == 200 and seconds <= 20"),
            ("Stage visible while Prompt+ runs", "enhance reply last_stage non-empty"),
        ):
            criteria.append(Criterion(name, bar, None, "NO RECEIPT", None,
                                      "No W4 Prompt+ page receipt at or after the freeze"))
    else:
        d = first.data
        calls = d.get("calls") or []
        c0 = calls[0] if calls else {}
        body0 = _parse_body(c0)
        secs0 = body0.get("seconds")
        if not isinstance(secs0, (int, float)) and isinstance(c0.get("ms"), (int, float)):
            secs0 = c0["ms"] / 1000.0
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
        stage = body0.get("last_stage")
        criteria.append(Criterion(
            "Stage visible while Prompt+ runs",
            "enhance reply last_stage non-empty",
            f"last_stage={stage!r}",
            "GREEN" if isinstance(stage, str) and stage else "RED",
            first.filename, "The enhance reply names the stage it ended in"))
        if len(calls) >= 2:
            c1 = calls[1]
            body1 = _parse_body(c1)
            secs1 = body1.get("seconds")
            if not isinstance(secs1, (int, float)) and isinstance(c1.get("ms"), (int, float)):
                secs1 = c1["ms"] / 1000.0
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

    # -- 4: the receipt carries the token count and rate (Z-387) ---------
    tok_rcpt = None
    tok_val = None
    for r in page:
        for call in r.data.get("calls") or []:
            b = _parse_body(call)
            for key in ("tokens", "token_count", "prompt_tokens"):
                if isinstance(b.get(key), (int, float)):
                    rate = b.get("tokens_per_s", b.get("rate"))
                    tok_rcpt, tok_val = r, (b[key], rate)
                    break
            if tok_rcpt:
                break
        if tok_rcpt:
            break
    if tok_rcpt is None:
        criteria.append(Criterion(
            "Receipt carries token count and rate",
            "enhance reply carries a token count and a rate",
            None, "NO RECEIPT", page[-1].filename if page else None,
            "No W4 enhance reply carries token/rate fields yet"))
    else:
        count, rate = tok_val
        criteria.append(Criterion(
            "Receipt carries token count and rate",
            "enhance reply carries a token count and a rate",
            f"tokens={count}, rate={rate}",
            "GREEN" if isinstance(rate, (int, float)) else "NO RECEIPT",
            tok_rcpt.filename, "Z-387: cost named on the receipt"))

    # -- 5: Prompt+ then a native generation (B12(3), B14(1)) -----------
    seq = [r for r in gens
           if isinstance((r.data.get("event_counts") or {}).get("worker_recycled_prejob"), (int, float))
           and r.data["event_counts"]["worker_recycled_prejob"] >= 1]
    if not seq:
        criteria.append(Criterion(
            "Prompt+ then native generation: no cancellation, spill 0.0",
            "outcome == 'job_completed', worker_recycled_prejob >= 1, peak_shared_spill_mb == 0.0",
            None, "NO RECEIPT", None,
            "No W4 generation receipt shows a pre-job recycle after Prompt+"))
    else:
        r = seq[-1]
        spill = (r.data.get("vram") or {}).get("peak_shared_spill_mb")
        outcome = r.data.get("outcome")
        if r.is_failed or outcome != "job_completed":
            verdict, val = "RED", f"outcome={outcome!r}"
        else:
            verdict = "GREEN" if spill == 0.0 else "RED"
            val = f"outcome={outcome}, peak_shared_spill_mb={spill}"
        criteria.append(Criterion(
            "Prompt+ then native generation: no cancellation, spill 0.0",
            "outcome == 'job_completed', worker_recycled_prejob >= 1, peak_shared_spill_mb == 0.0",
            val, verdict, r.filename,
            "The distilled job after a Prompt+ ran with one recycle (Z-412)"))

    # -- 6: a call while a clip renders (plan G7) ------------------------
    clip = [r for r in page if r.data.get("with_clip") is True]
    if not clip:
        criteria.append(Criterion(
            "Prompt+ while a clip renders: waits or refused by name, clip unharmed",
            "with_clip call status == 200, or a refusal status with a named message",
            None, "NO RECEIPT", None,
            "No W4 page receipt ran a Prompt+ call beside a rendering clip"))
    else:
        r = clip[-1]
        calls = r.data.get("calls") or []
        c0 = calls[0] if calls else {}
        status = c0.get("status")
        body = _parse_body(c0)
        named = body.get("detail") or body.get("error") or body.get("message")
        waited = status == 200
        refused = status in (409, 422, 429) and isinstance(named, str) and bool(named)
        criteria.append(Criterion(
            "Prompt+ while a clip renders: waits or refused by name, clip unharmed",
            "with_clip call status == 200, or a refusal status with a named message",
            f"status={status}, named={named!r}" if refused else f"status={status}",
            "GREEN" if (waited or refused) else "RED", r.filename,
            "It waited for the clip" if waited else "It was refused with a named message" if refused
            else "Neither waited nor refused by name"))

    # -- 7: VRAM returns to the idle reading within 300 MB ---------------
    vram_rcpt, vram_val = None, None
    for r in w4:
        v = r.data.get("vram_return") or {}
        idle = v.get("idle_mb", r.data.get("idle_vram_mb"))
        back = v.get("after_unload_mb", r.data.get("vram_after_unload_mb"))
        if isinstance(idle, (int, float)) and isinstance(back, (int, float)):
            vram_rcpt, vram_val = r, (idle, back)
    if vram_rcpt is None:
        criteria.append(Criterion(
            "VRAM returns to the idle reading within 300 MB",
            "after-unload dedicated minus idle <= 300 MB (read at 60 s or more after the unload)",
            None, "NO RECEIPT", None,
            "No W4 receipt carries idle and after-unload VRAM fields yet"))
    else:
        idle, back = vram_val
        criteria.append(Criterion(
            "VRAM returns to the idle reading within 300 MB",
            "after-unload dedicated minus idle <= 300 MB (read at 60 s or more after the unload)",
            f"idle_mb={idle}, after_unload_mb={back}, delta_mb={round(back - idle, 1)}",
            "GREEN" if (back - idle) <= VRAM_RETURN_BAR_MB else "RED",
            vram_rcpt.filename, "Z-412 part (c) makes the return a worker exit"))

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
# Fixtures (B18: GREEN; one field flipped to RED; W4 receipt absent; a
# receipt older than the freeze; a FAIL receipt with a passing name)
# ---------------------------------------------------------------------------
FREEZE_STAMP = "2026-11-03T07:15:00Z"


def _page_receipt(filename="20261103-080000_w4_g7_prompt_plus_page.json",
                  created="2026-11-03T08:00:00Z", first_s=22.0, warm_s=6.0,
                  with_clip=False, stage="job_completed"):
    return {
        "filename": filename,
        "created": created,
        "gate": "G7",
        "probe": "tools/ops/probe_prompt_plus_page.mjs",
        "with_clip": with_clip,
        "calls": [
            {"status": 200, "ms": int(first_s * 1000),
             "body": json.dumps({"status": "completed", "seconds": first_s,
                                 "last_stage": stage, "tokens": 190, "tokens_per_s": 9.0})},
            {"status": 200, "ms": int(warm_s * 1000),
             "body": json.dumps({"status": "completed", "seconds": warm_s,
                                 "last_stage": stage})},
        ],
    }


def _seq_receipt(filename="20261103-081000_w4_ppplus_then_text.json",
                 created="2026-11-03T08:10:00Z", outcome="job_completed", spill=0.0):
    return {
        "filename": filename,
        "created": created,
        "receipt": "zethus.generation-proof/v1",
        "outcome": outcome,
        "event_counts": {"worker_recycled_prejob": 1},
        "vram": {"peak_shared_spill_mb": spill},
        "vram_return": {"idle_mb": 200.0, "after_unload_mb": 320.0},
    }


FIXTURES: list[dict[str, Any]] = [
    {
        "name": "green_valid_w4",
        "since": FREEZE_STAMP,
        "receipts": [_page_receipt(),
                     _page_receipt(filename="20261103-080500_w4_g7_prompt_plus_clip.json",
                                   created="2026-11-03T08:05:00Z", with_clip=True),
                     _seq_receipt()],
        "expected_verdict": "GREEN",
        "description": "Cold 22 s, warm 6 s, tokens carried, sequence spill 0.0, VRAM delta 120 MB",
    },
    {
        "name": "red_field_flipped",
        "since": FREEZE_STAMP,
        "receipts": [_page_receipt(first_s=106.7),
                     _page_receipt(filename="20261103-080500_w4_g7_prompt_plus_clip.json",
                                   created="2026-11-03T08:05:00Z", with_clip=True),
                     _seq_receipt()],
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
        "receipts": [_page_receipt(filename="20261103-065044_g7_prompt_plus_page.json",
                                   created="2026-11-03T06:50:44Z"),
                     _seq_receipt(filename="20261103-062706_w3b_ppplus_then_text.json",
                                  created="2026-11-03T06:27:06Z")],
        "expected_verdict": "NO RECEIPT",
        "description": "Passing fields, all written before the freeze",
    },
    {
        "name": "fail_receipt_with_passing_name",
        "since": FREEZE_STAMP,
        "receipts": [_page_receipt(),
                     _page_receipt(filename="20261103-080500_w4_g7_prompt_plus_clip.json",
                                   created="2026-11-03T08:05:00Z", with_clip=True),
                     _seq_receipt(filename="20261103-081000_w4_ppplus_then_text_pass.json",
                                  outcome="job_failed")],
        "expected_verdict": "RED",
        "description": "The sequence receipt failed its job under a passing name; it never supports GREEN",
    },
]

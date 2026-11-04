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
    outcome job_completed, spill 0.0, no vram_violation event. A second
    source satisfies the same row: Cursor's hand receipt
    (zethus.hand-receipt/1, tag w4_prompt_during_clip) -- answered 2xx,
    or refused 4xx with the refusal sentence naming the running job
    (printed verbatim), active job identical before and after, and
    that job's own generation receipt job_completed with spill 0.0.
  - the VRAM return reads Cursor's schema "zethus.vram-return/1"
    {idle_dedicated_os_mb, after_dedicated_os_mb, seconds_after_call}:
    delta at most 300 MB and the reading at 60 s or later; an earlier
    reading reads NO RECEIPT, not RED.
  - 'Prompt+ then native' (B14(1)): the newest qualifying chain. The
    preceding Prompt+ is the latest receipt recording a Prompt+ call
    before the hybrid job's start, within 10 minutes of it: the page
    receipt, a hand receipt tagged w4_prompt_*, or the vram-return
    receipt's call_job_id. Job starts come from Temp/proof/
    w4_events.jsonl when the hybrid's own job_id is listed there
    (an unreadable events file reads NO RECEIPT naming it), else from
    the generation receipts' times. NO other generation job started
    between that call and the hybrid job -- a job between reads NO
    RECEIPT naming it. worker_recycled_prejob == 1 exactly,
    job_completed, spill 0.0; two recycles read RED.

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
HAND_CLIP_TAG = "w4_prompt_during_clip"
HAND_PROMPT_PREFIX = "w4_prompt_"
CLIP_BAR = ("page beside-checks ok with clip runner completed spill 0.0, "
            "OR hand receipt: answered, or refused 4xx naming the running job, "
            "active job unchanged, that job's receipt completed spill 0.0")
SEQ_BAR = ("hybrid job starts within 10 min after a Prompt+ call (page, hand "
           "w4_prompt_* or vram call), no other job started between, "
           "worker_recycled_prejob == 1, job_completed, spill 0.0")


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


def _gen_start(g) -> float:
    span = (g.data.get("timing") or {}).get("end_to_end_s")
    return g.timestamp - span if isinstance(span, (int, float)) else g.timestamp


def _events_job_starts(ctx: GateContext):
    """job_id -> start epoch from Temp/proof/w4_events.jsonl, if present.

    Returns (starts, error_path). Absent file: (None, None). Corrupt file:
    (None, path) -- uninterpretable evidence, which the sequence row
    names rather than falling back silently.
    """
    path = ctx.live_root / "Temp" / "proof" / "w4_events.jsonl"
    if not path.is_file():
        return None, None
    starts: dict[str, float] = {}
    try:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            event = json.loads(line)
            t = event.get("t")
            if event.get("event") == "job_started" and event.get("job_id") \
                    and isinstance(t, (int, float)):
                starts[str(event["job_id"])] = float(t)
    except Exception:
        return None, str(path)
    return starts, None


def _is_hand_receipt(r) -> bool:
    return "hand-receipt" in (r.schema or "")


def _hand_result(r) -> dict:
    res = r.data.get("result")
    return res if isinstance(res, dict) else {}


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
        is_ok = cost.get("ok") is True
        val_str = "ok" if is_ok else f"ok=False, detail={str(cost.get('detail'))[:60]!r}"
        criteria.append(Criterion(
            "The shot names the rewrite's cost",
            f"the page check '{COST_CHECK}' reads ok",
            val_str,
            "GREEN" if is_ok else "RED", first.filename,
            "Z-387: the page line '<n> words - rewritten in <s> s'"))

    # -- a call while a clip renders (either source satisfies the row) ---
    clip_name = "Prompt+ while a clip renders: clip unharmed, no spill"
    clip_page = [r for r in page if r.data.get("with_clip") is True]
    page_clip: Criterion | None = None
    if clip_page:
        r = clip_page[-1]
        beside = [_named_check(r, n) for n in BESIDE_CHECKS]
        if any(c is None for c in beside):
            page_clip = Criterion(
                clip_name, CLIP_BAR, None, "NO RECEIPT", r.filename,
                "The with_clip receipt carries no beside-checks")
        elif any(c.get("ok") is not True for c in beside):
            bad = [n for n, c in zip(BESIDE_CHECKS, beside) if c.get("ok") is not True]
            page_clip = Criterion(
                clip_name, CLIP_BAR, f"failing beside-checks: {bad}",
                "RED", r.filename, "The page itself saw the clip harmed")
        else:
            host = None
            for g in gens:
                if _gen_start(g) <= r.timestamp <= g.timestamp + 5:
                    host = g
            if host is None:
                page_clip = Criterion(
                    clip_name, CLIP_BAR,
                    "beside-checks ok; no runner receipt window contains the call",
                    "NO RECEIPT", r.filename,
                    "The clip's own runner receipt is not on disk")
            else:
                spill = (host.data.get("vram") or {}).get("peak_shared_spill_mb")
                viol = (host.data.get("event_counts") or {}).get("vram_violation", 0)
                done = host.data.get("outcome") == "job_completed" and not host.is_failed
                ok = done and spill == 0.0 and not viol
                page_clip = Criterion(
                    clip_name, CLIP_BAR,
                    f"beside-checks ok; outcome={host.data.get('outcome')}, spill={spill}, vram_violation={viol}",
                    "GREEN" if ok else "RED", host.filename,
                    "The clip finished beside the rewrite, judged on its own receipt")

    hand_clip: Criterion | None = None
    hands_clip = [r for r in w4 if _is_hand_receipt(r) and r.tag == HAND_CLIP_TAG]
    if hands_clip:
        hr = hands_clip[-1]
        res = _hand_result(hr)
        http = res.get("http")
        body = res.get("body")
        detail = ""
        if isinstance(body, str):
            try:
                detail = str(json.loads(body).get("detail") or "")
            except Exception:
                detail = ""
        elif isinstance(body, dict):
            detail = str(body.get("detail") or "")
        before = (res.get("before") or {}).get("active_job")
        after = (res.get("after") or {}).get("active_job")
        host = next((g for g in gens if before and g.data.get("job_id") == before), None)
        if not before or before != after:
            hand_clip = Criterion(
                clip_name, CLIP_BAR,
                f"active job before={before!r}, after={after!r}",
                "RED", hr.filename,
                "The running job changed across the Prompt+ call")
        elif host is None:
            hand_clip = Criterion(
                clip_name, CLIP_BAR,
                f"http={http}; the running job {before} has no generation receipt",
                "NO RECEIPT", hr.filename,
                "The clip leg's own receipt is not on disk; the hand receipt alone cannot judge it")
        else:
            spill = (host.data.get("vram") or {}).get("peak_shared_spill_mb")
            viol = (host.data.get("event_counts") or {}).get("vram_violation", 0)
            done = host.data.get("outcome") == "job_completed" and not host.is_failed
            answered = isinstance(http, int) and 200 <= http < 300
            refused = (isinstance(http, int) and 400 <= http < 500
                       and before in detail)
            verdict = "GREEN" if (done and spill == 0.0 and not viol
                                  and (answered or refused)) else "RED"
            value = (f"refused {http}: {detail} "
                     f"(active job {before} unchanged; outcome={host.data.get('outcome')}, "
                     f"spill={spill}, vram_violation={viol})") if refused else \
                    (f"answered {http}; active job {before} unchanged "
                     f"(outcome={host.data.get('outcome')}, spill={spill}, vram_violation={viol})")
            hand_clip = Criterion(
                clip_name, CLIP_BAR, value, verdict, host.filename,
                "Cursor's hand receipt witnessed the call beside the running clip")

    chosen = next((c for c in (page_clip, hand_clip)
                   if c is not None and c.verdict == "GREEN"), None) \
        or next((c for c in (page_clip, hand_clip)
                 if c is not None and c.verdict == "RED"), None) \
        or page_clip or hand_clip \
        or Criterion(clip_name, CLIP_BAR, None, "NO RECEIPT", None,
                     "No W4 page receipt ran a Prompt+ call beside a rendering clip")
    criteria.append(chosen)

    # -- Prompt+ then a native generation (B14(1)) -------------------------
    seq_name = ("Prompt+ then native generation: exactly one recycle, "
                "no cancellation, spill 0.0")
    starts, starts_err = _events_job_starts(ctx)
    hybrids = sorted(
        (g for g in gens if g.data.get("execution_mode") == "hybrid"),
        key=lambda g: g.timestamp, reverse=True)

    def _prompt_calls():
        out = []
        for p in page:
            out.append((p.timestamp, None, p))
        for hr in w4:
            if _is_hand_receipt(hr) and hr.tag.startswith(HAND_PROMPT_PREFIX):
                out.append((hr.timestamp, _hand_result(hr).get("job_id"), hr))
        for r in w4:
            if _is_vram_return(r) and r.data.get("call_job_id"):
                # The vram receipt is written after its post-call wait; the
                # reading time anchors when its Prompt+ call is known done.
                secs = r.data.get("seconds_after_call")
                at = r.timestamp - secs if isinstance(secs, (int, float)) else r.timestamp
                out.append((at, r.data.get("call_job_id"), r))
        out.sort(key=lambda item: item[0])
        return out

    prompt_calls = _prompt_calls()
    seq: Criterion | None = None
    newest_note = ""
    blocked: Criterion | None = None
    if not hybrids:
        seq = Criterion(seq_name, SEQ_BAR, None, "NO RECEIPT", None,
                        "No hybrid W4 generation receipt at or after the freeze")
    elif starts_err:
        seq = Criterion(seq_name, SEQ_BAR, None, "NO RECEIPT",
                        hybrids[0].filename,
                        f"The events file {starts_err} does not parse; job starts cannot be certified")
    else:
        for g in hybrids:
            counts = g.data.get("event_counts") or {}
            rec = counts.get("worker_recycled_prejob")
            if not isinstance(rec, (int, float)) or rec < 1:
                newest_note = "its receipt names no pre-job recycle"
                continue
            job_id = g.data.get("job_id")
            use_events = starts is not None and job_id in starts
            start = starts[job_id] if use_events else _gen_start(g)
            before = [p for p in prompt_calls if p[0] < start <= p[0] + SEQ_WINDOW_S]
            if not before:
                newest_note = "no Prompt+ call precedes its job start inside 10 minutes"
                continue
            p_time, p_own, p_rec = before[-1]
            if use_events:
                between = [j for j, t in starts.items()
                           if p_time < t < start and j != p_own and j != job_id]
            else:
                between = [o.data.get("job_id") or o.filename for o in gens
                           if o is not g and p_time < _gen_start(o) < start
                           and o.data.get("job_id") != p_own]
            if between:
                if blocked is None:
                    blocked = Criterion(
                        seq_name, SEQ_BAR,
                        f"job {between[0]} started between the Prompt+ call "
                        f"and this hybrid job", "NO RECEIPT", g.filename,
                        f"{between[0]} started after {p_rec.filename} and before "
                        f"this hybrid job started; the chain is not clean")
                continue
            if rec >= 2:
                seq = Criterion(seq_name, SEQ_BAR, f"recycles={rec}", "RED",
                                g.filename, "More than one recycle before the job")
                break
            spill = (g.data.get("vram") or {}).get("peak_shared_spill_mb")
            done = g.data.get("outcome") == "job_completed" and not g.is_failed
            src = "events file" if use_events else "receipt times"
            seq = Criterion(
                seq_name, SEQ_BAR,
                f"outcome={g.data.get('outcome')}, recycles=1, spill={spill}; "
                f"preceded by {p_rec.filename} {round(start - p_time, 1)} s before "
                f"job start (read from {src}); no generation job started between",
                "GREEN" if (done and spill == 0.0) else "RED", g.filename,
                "The distilled job after a Prompt+, one recycle (Z-412)")
            break
        if seq is None:
            seq = blocked or Criterion(
                seq_name, SEQ_BAR, None, "NO RECEIPT", hybrids[0].filename,
                f"No hybrid receipt heads a clean chain: {newest_note}")
    criteria.append(seq)

    # -- VRAM returns to the idle reading ----------------------------------
    # Rule (Argon 08:12): The G7 judge reads the NEWEST vram-return receipt
    # (card-level units, kind warm) and the pack should print its unit and
    # the cold residue receipt beside it.
    vr = [r for r in w4 if _is_vram_return(r)]
    cold_rcpts = [r for r in w4 if (r.schema == "zethus.cold-residue/1" or r.data.get("receipt") == "zethus.cold-residue/1" or "cold_idle_os_mb" in r.data)]
    cold_note = f" (cold residue: {cold_rcpts[-1].filename})" if cold_rcpts else ""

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
        unit_str = r.data.get("unit", "card-adapter-dedicated")

        if not isinstance(secs, (int, float)) or secs < VRAM_RETURN_MIN_S:
            criteria.append(Criterion(
                "VRAM returns to the idle reading within 300 MB",
                "after minus idle at most 300 MB, read at 60 s or more after the call",
                f"unit={unit_str}, seconds_after_call={secs}{cold_note}",
                "NO RECEIPT", r.filename,
                f"The reading was taken too early ({secs} s < {int(VRAM_RETURN_MIN_S)} s) to judge the return"))
        else:
            delta = round(back - idle, 1) if isinstance(back, (int, float)) and isinstance(idle, (int, float)) else None
            criteria.append(Criterion(
                "VRAM returns to the idle reading within 300 MB",
                "after minus idle at most 300 MB, read at 60 s or more after the call",
                f"unit={unit_str}, idle={idle}, after={back}, delta_mb={delta}, at {secs} s{cold_note}",
                "GREEN" if delta is not None and delta <= VRAM_RETURN_BAR_MB else "RED",
                r.filename, "Z-412 part (c) makes the return a worker exit"))

    # Note row (not a failing bar) for the latest with-clip page probe (msg-249 / B19l(47))
    latest_clip_probe = [r for r in page if r.data.get("with_clip") is True]
    if latest_clip_probe:
        lcp = latest_clip_probe[-1]
        lcp_checks = lcp.data.get("checks") or []
        lcp_bad = [c for c in lcp_checks if isinstance(c, dict) and c.get("ok") is False]
        lcp_ok_count = len([c for c in lcp_checks if isinstance(c, dict) and c.get("ok") is True])
        bad_desc = "; ".join(f"'{c.get('name')}' <- {c.get('detail')}" for c in lcp_bad) if lcp_bad else "all ok"
        criteria.append(Criterion(
            "Note: latest with-clip page probe checks",
            "informational note (no bar)",
            f"{lcp_ok_count} of {len(lcp_checks)} ok ({bad_desc})",
            "GREEN",
            lcp.filename,
            "Latest with-clip probe note (hand-receipt 409 refusal satisfies the gate)",
        ))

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


CLIP_JOB = "zethus_job_0715650e30e"
REFUSAL = ("a job is already running (zethus_job_0715650e30e); "
           "ZethusHardwareLock allows strictly one run at a time")


def _hand_clip(http=409, detail=REFUSAL, before=CLIP_JOB, after=CLIP_JOB):
    body = json.dumps({"detail": detail}) if detail is not None else "{}"
    return {
        "filename": "20261103-075841_w4_prompt_during_clip.json",
        "created": "2026-11-03T07:58:41Z",
        "schema": "zethus.hand-receipt/1",
        "tag": "w4_prompt_during_clip",
        "result": {"http": http, "body": body,
                   "before": {"active_job": before}, "after": {"active_job": after}},
    }


def _clip_job_gen(outcome="job_completed", spill=0.0):
    return {
        "filename": "20261103-080001_proof_w4_ltx25_text_pass.json",
        "created": "2026-11-03T08:00:01Z",
        "receipt": "zethus.generation-proof/v1",
        "job_id": CLIP_JOB,
        "outcome": outcome,
        "execution_mode": "hybrid",
        "timing": {"end_to_end_s": 76.0},
        "event_counts": {"job_completed": 1},
        "vram": {"peak_shared_spill_mb": spill},
    }


def _hand_prompt():
    return {
        "filename": "20261103-080852_w4_prompt_cold_fresh.json",
        "created": "2026-11-03T08:08:52Z",
        "schema": "zethus.hand-receipt/1",
        "tag": "w4_prompt_cold_fresh",
        "result": {"http": 200, "seconds": 18.68,
                   "job_id": "zethus_job_enh_14232268a"},
    }


def _seq_new(created="2026-11-03T08:13:01Z", recycles=1, spill=0.0):
    r = _seq(filename="20261103-081301_proof_w4_h3_firstlast_pass.json",
             created=created, recycles=recycles, spill=spill)
    r["job_id"] = "zethus_job_456717eaa0b"
    r["timing"] = {"end_to_end_s": 130.0}
    return r


def _between_gen():
    return {
        "filename": "20261103-081000_proof_w4_legacy_between.json",
        "created": "2026-11-03T08:10:00Z",
        "receipt": "zethus.generation-proof/v1",
        "job_id": "zethus_job_between00",
        "outcome": "job_completed",
        "execution_mode": "legacy",
        "timing": {"end_to_end_s": 30.0},
        "event_counts": {"job_completed": 1},
        "vram": {"peak_shared_spill_mb": 0.0},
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
    {
        "name": "green_hand_refusal_beside_clip",
        "since": FREEZE_STAMP,
        "receipts": [_page(), _hand_clip(), _clip_job_gen(), _seq(), _vram()],
        "expected_verdict": "GREEN",
        "description": "Cursor's hand receipt: the call was refused 409 naming the running clip job, the job ran unchanged and completed with spill 0.0",
    },
    {
        "name": "red_hand_clip_refusal_names_no_job",
        "since": FREEZE_STAMP,
        "receipts": [_page(), _hand_clip(
            detail="a job is already running; the lock allows one run at a time"),
            _clip_job_gen(), _seq(), _vram()],
        "expected_verdict": "RED",
        "description": "The refusal sentence does not name the running job, so the lock did not refuse by name",
    },
    {
        "name": "red_hand_clip_job_killed",
        "since": FREEZE_STAMP,
        "receipts": [_page(), _hand_clip(after="zethus_job_deadbeef00"),
                     _clip_job_gen(), _seq(), _vram()],
        "expected_verdict": "RED",
        "description": "The active job changed across the call; the clip was not left running",
    },
    {
        "name": "green_hand_prompt_then_hybrid",
        "since": FREEZE_STAMP,
        "receipts": [_page(), _clip_page(), _clip_host(),
                     _hand_prompt(), _seq_new(), _vram()],
        "expected_verdict": "GREEN",
        "description": "The 08:08-08:13 shape: hand Prompt+ receipts, then the firstlast hybrid job with exactly one recycle and no job between",
    },
    {
        "name": "green_a_live_events_file_in_the_run_tree_is_not_read",
        "since": FREEZE_STAMP,
        "receipts": [_page(), _clip_page(), _clip_host(),
                     _hand_prompt(), _seq_new(), _vram()],
        "expected_verdict": "GREEN",
        "description": "Z-563: the same world as green_hand_prompt_then_hybrid, pinned as the hermeticity case: on the landed runner a live Temp/proof/w4_events.jsonl in the run tree supplies real job starts and turns this NO RECEIPT (measured on the root tree, 2026-11-04); the fixture world owns its root, so no live file may enter it",
    },
    {
        "name": "no_receipt_job_started_between",
        "since": FREEZE_STAMP,
        "receipts": [_page(), _clip_page(), _clip_host(), _hand_prompt(),
                     _between_gen(), _seq_new(), _vram()],
        "expected_verdict": "NO RECEIPT",
        "description": "A legacy job started between the last hand Prompt+ and the hybrid job; the sequence row names it instead of reading GREEN",
    },
]

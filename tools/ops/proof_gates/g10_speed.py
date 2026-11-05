"""G10. Speed against the anchors (plan section 3, amended by B8 and B19a).

One table in the pack: family, shape, route, wall, per-step, anchor, ratio. Every counted PASS generation receipt
(written at or after --since) is a row, and each row is judged against ONE anchor, read from a file, never typed:

  baseline     a family with a frozen baseline that writes ``tolerances.speed.converged_step_s_max``
               (``tools/baselines/*short.json``: h3-short 7.47 s a step, FastH3 14.2958): a receipt at the baseline's own
               frozen shape (size, frames, steps) must have a converged step (the last denoise step) at or under it
  receipt      every other leg: wall within 10 percent of its own earlier receipt (same model, shape, route, conditioning);
               ``ltx25_uncensored`` reads the LOWER of its earlier clean measurements (B8 item 2); a leg with no earlier
               receipt becomes its own anchor (GREEN, named as the first measurement)
  reference    ``ltx25_uncensored`` at its baseline's shape also prints its frozen warm wall (67.59 s) as a row with its
               ratio; it is not a pass condition (B8 item 2)
  pairs        a shape that ran on both the native (hybrid) and the legacy route: the native wall is at or under the
               legacy wall; where it is not the loss is a RED row and the route stays legacy
  Z-395        a ``zethus.ab-pair/1`` receipt (``decode_before_s``, ``decode_after_s``, ``wall_before_s``, ``wall_after_s``,
               ``before_receipt``, ``after_receipt``) goes in the table; none counted reads NO RECEIPT (Z-395 runs only if W4
               ends with slack)

WARMTH (Argon 08:36): a receipt is compared with earlier receipts of its OWN class. A leg is COLD when its first denoise step is at
least 8 times the median of the steps after it (kernel warm-up on a fresh worker: the W4 uncensored leg 16.97 s against 0.5 s steps,
34x), else WARM (a second job on the same worker: 2.0 s, 3.9x). The four real receipts of ltx25_uncensored 832x480x17 hybrid
(20261103-082138_proof_w4_w4_unc_text_pass.json 61.4 s, 20261103-045231_w2ovl2_ovl5f_n17_a_lighthouse_pass.json 60.4 s,
20261103-040007_w1k_n17_480_default_pass.json 73.6 s, 20261103-045322_w2ovl2_ovl5f_n17_b_walker_pass.json 38.2 s) have identical
stage-1 (0.50 s) and stage-2 (1.17 s) steps; they differ only in that first step, so cold is read against cold and warm against warm.
The bound is the lower of the earlier receipts of the class (B8 item 2); a class with earlier receipts of other classes only is the
FIRST MEASUREMENT of its class (GREEN, class named; Argon 08:39), so a cold leg is never held to a warm anchor; a WARM leg must also not
exceed 1.1 x the lowest COLD anchor of its shape (a warm job is faster than a cold one by construction, so over it is a real regression: RED); a receipt without step times keeps the old rule and the headline says 'warmth unreadable'. Not read
from dispatch_to_started_s or worker_recycled_prejob (a cold job had a 0.18 s dispatch). The converged-step bars are unchanged.

LIKE FOR LIKE (plan B19g, Argon 08:10): every wall in this table is the JOB's wall, ``timing.end_to_end_s`` minus
``timing.dispatch_to_started_s`` (the time from job_started), on both sides of every comparison. This is decided on data Argon
looked at: ltx25_distilled 640x384x17 hybrid read RED at 89.3 s against 1.1 x 75.8 s = 83.3 s (receipt
20261103-080001_proof_w4_w4_ltx25_text_pass.json against 20261103-021154_w1a_distilled_short_pass.json), and the two receipts' timing
blocks show the JOB 0.4 percent faster (worker_wall_s 74.942 against 75.241, denoise_ms 25,423 against 29,620, total_ms 40,792 against
44,416); the extra 13.6 s is dispatch_to_started_s 14.12 against 0.13, the planned pre-job recycle (``worker_recycled_prejob`` 1: the
leg followed G9's still on the same worker). Nothing is hidden: each row also prints the end-to-end figure, and a receipt with
``event_counts.worker_recycled_prejob`` 1 gets its own reported row, "pre-job recycle cost: <dispatch_to_started_s> s (Z-412, a
designed cost, no bar)", which the owner reads and which has no bar.
"""
from __future__ import annotations

from . import bridge_fixtures as bf
from .bridge_support import (GREEN, NR, RED, SPEED_FACTOR_RECEIPT, anchor_floor, baselines, converged_step_s, crit, dispatch_s, earlier_measurements,
                             fmt, freeze_info, generation_receipts, job_s, missing, num, override_job_ids, receipt_conditioning, recovery_job_ids, recycled_prejob, result, rget, served_shape, wall_s, warmth)
from .context import GateContext

GATE = "G10"
BASELINE_ALL_FIRSTS = False   # True: every first measurement of a shape is a baseline for the owner, not a pass (the wide reading of Argon's 18:24 rule)
NAME = "Speed against the anchors"
PRIORITY = "P1"

AB_PAIR_SCHEMA = "zethus.ab-pair/1"
LOWEST_OF_CLEAN = ("ltx25_uncensored",)          # B8 item 2: the bound is the lower of the clean measurements

# Z-639 (Argon msg-456): the owner's acceptance of a recorded baseline. A leg with no anchor of its served shape and class is "baseline
# recorded, owner decides", NO RECEIPT, never a pass (Z-483). The owner's word is the only thing that turns such a row into an accepted
# baseline, and a word is a durable decision record, so it lives in a TRACKED file beside this judge, not in a session file:
#   tools/ops/proof_gates/g10_owner_acceptance.json  {"schema": "zethus.g10-owner-acceptance/1", "accepted_baselines": [
#       {"receipt": <file name>, "seconds": <job wall from job_started, 0.1 s>, "word": <the owner's word>, "date": <when>, "msg": <letter>}]}
# A row changes reading only when an entry names ITS receipt file, carries a word, a date and a letter, and (when it names seconds) the
# receipt's job wall still reads those seconds to 0.1 s; anything else keeps the row NO RECEIPT. A receipt-shaped item named
# g10_owner_acceptance.json wins over the file (fixtures), the way freeze.json does.
ACCEPTANCE_FILE = "g10_owner_acceptance.json"
ACCEPTANCE_SCHEMA = "zethus.g10-owner-acceptance/1"


def _acceptance_entries(ctx) -> list[dict]:
    import json as _json
    from pathlib import Path as _Path
    data = None
    for r in ctx.receipts:
        if r.filename == ACCEPTANCE_FILE and isinstance(r.data, dict):
            data = r.data
            break
    if data is None:
        try:
            data = _json.loads((_Path(__file__).resolve().parent / ACCEPTANCE_FILE).read_text(encoding="utf-8"))
        except Exception:
            return []
    if not isinstance(data, dict) or data.get("schema") != ACCEPTANCE_SCHEMA or not isinstance(data.get("accepted_baselines"), list):
        return []
    return [e for e in data["accepted_baselines"] if isinstance(e, dict)]


def _accepted(ctx, filename: str, job_wall_s: float):
    """The acceptance entry that holds for this receipt file, or None."""
    for e in _acceptance_entries(ctx):
        if e.get("receipt") != filename:
            continue
        if not all(isinstance(e.get(k), str) and e.get(k).strip() for k in ("word", "date", "msg")):
            continue
        secs = e.get("seconds")
        if secs is not None and (not isinstance(secs, (int, float)) or isinstance(secs, bool) or round(float(secs), 1) != round(float(job_wall_s), 1)):
            continue
        return e
    return None


def _mode(d: dict) -> str:
    return str(rget(d, "result.execution_mode") or d.get("execution_mode") or "unknown")


def _native(mode: str) -> bool:
    return mode in ("native", "hybrid")


def _family(d: dict) -> str:
    return str(rget(d, "result.family") or "unknown")


def _shape(d: dict) -> str:
    s = served_shape(d)
    if s:
        return s
    rq = d.get("request") or {}
    return f"{rq.get('resolution')}x{rq.get('frames')}"


def _baseline_match(b: dict, d: dict) -> bool:
    fr = b.get("frozen") or {}
    rq = d.get("request") or {}
    return (_family(d) == b.get("family") and rq.get("frames") == fr.get("frames") and rq.get("steps") == fr.get("steps")
            and rq.get("resolution") == f"{fr.get('width')}x{fr.get('height')}")


def _line(fam, shape, route, wall, step, anchor, ratio, cls="") -> str:
    return f"  {fam:<22} {shape:<14} {route:<8} {wall:>26} {step:>9} {anchor:>22} {ratio:>7}  {cls}"


def _cls(d: dict) -> str:
    """Every row's warmth class and first denoise step: 'cold, first step 16.97 s (34x the rest)'."""
    c, first, ratio = warmth(d)
    return "warmth unreadable" if c is None else f"{c}, first step {first:.2f} s ({ratio:.0f}x the rest)"


def _wall_cell(d: dict) -> str:
    """The job's wall with the end-to-end figure beside it, always (B19g): '75.2 s (e2e 89.3 s)'."""
    j, e = job_s(d), wall_s(d)
    return "n/a" if j is None else f"{j:.1f} s (e2e {e:.1f} s)"


def judge(ctx):
    criteria, table = [], []
    passed = [r for r in generation_receipts(ctx) if str(r.data.get("verdict", "")).upper() == "PASS"
              and not r.is_failed and "cancel" not in r.data]
    # Argon 08:25: a generation that followed a settings PUT (a settings-put receipt's followed_by_job_id) ran under the owner's override
    # (G9's override still, memory_profile 2). It is listed, never counted: it is no measurement of the default path and no bar or anchor.
    # Z-608 (held): freeze.json "measures_from" - measured rows count from
    # that session on; earlier receipts remain anchors, never rows. This is
    # the cutoff Road A needs after a re-measure session on a landed tree.
    mf = freeze_info(ctx).get("measures_from")
    cutoff = 0.0
    if mf:
        try:
            from datetime import datetime as _dtm
            cutoff = _dtm.fromisoformat(str(mf).replace("Z", "+00:00")).timestamp()
        except Exception:
            cutoff = 0.0
    if cutoff:
        passed = [r for r in passed if r.timestamp >= cutoff]
    overrides = override_job_ids(ctx)
    # Argon B19q(65): a job that follows a cancel is a recovery proof (G8 reads it), not a speed leg: listed, never counted, no anchor.
    recovery = recovery_job_ids(ctx)
    pool = [r for r in passed if r.data.get("job_id") not in overrides and r.data.get("job_id") not in recovery]
    override_legs = [r for r in passed if r.data.get("job_id") in overrides]
    recovery_legs = [r for r in passed if r.data.get("job_id") in recovery and r.data.get("job_id") not in overrides]
    covered = set()
    floor, floor_why = anchor_floor(ctx)

    # --- baseline bounds -------------------------------------------------------------------------------------------
    for b in baselines(ctx):
        bound = num(rget(b, "tolerances.speed.converged_step_s_max"))
        if bound is None:
            continue
        fam = b["family"]
        hits = [r for r in pool if _baseline_match(b, r.data)]
        label = f"{fam}: converged step against {b.get('workload')}"
        if not hits:
            fr = b.get("frozen") or {}
            criteria.append(missing(label, f"converged step <= {fmt(bound)} s (tolerances.speed.converged_step_s_max)",
                                    f"no counted PASS receipt of {fam} at the baseline's shape {fr.get('width')}x{fr.get('height')}x{fr.get('frames')}, {fr.get('steps')} steps"))
            continue
        for r in sorted(hits, key=lambda x: x.timestamp):
            covered.add(r.filename)
            step = converged_step_s(r.data)
            criteria.append(crit(f"{fam} ({_shape(r.data)}): converged step", f"<= {fmt(bound)} s ({b.get('workload')} tolerances.speed.converged_step_s_max)",
                                 None if step is None else f"{step:.4g} s", None if step is None else step <= bound, r.filename,
                                 detail=f"the last denoise step of {len((rget(r.data, 'timing.denoise_step_times_s') or []))} reported"))
            w = wall_s(r.data)
            table.append(_line(fam, _shape(r.data), _mode(r.data), _wall_cell(r.data), "n/a" if step is None else f"{step:.2f} s",
                               f"<= {bound:.4g} s/step", "n/a" if step is None else f"{step / bound:.2f}", _cls(r.data)))

    # --- receipt anchors -------------------------------------------------------------------------------------------
    unreadable: list[str] = []
    baselines_recorded: list[tuple] = []
    baselines_accepted: list[tuple] = []
    for r in sorted(pool, key=lambda x: x.timestamp):
        if r.filename in covered:
            continue
        d = r.data
        fam, mode, shape = _family(d), _mode(d), _shape(d)
        w = job_s(d)
        step = converged_step_s(d)
        label = f"{fam} ({shape}, {mode})"
        if w is None:
            criteria.append(missing(f"{label}: wall", "timing.end_to_end_s in the receipt", f"{r.filename}: timing.end_to_end_s absent"))
            continue
        earlier = earlier_measurements(ctx, d, r.timestamp, floor)
        klass, first_step, _ratio = warmth(d)
        cls_txt = _cls(d)
        if klass is None:
            unreadable.append(r.filename)
            bars = [("", earlier)] if earlier else []
        else:
            same_class = [e for e in earlier if warmth(e.data)[0] == klass]
            cold_e = [e for e in earlier if warmth(e.data)[0] == "cold"]
            bars = [(f" {klass}", same_class)] if same_class else []
            # Argon 08:39: a warm job is faster than a cold one by construction, so a warm leg over 1.1 x the lowest cold anchor of its shape is
            # a real regression (RED). A cold leg is never held to a warm anchor.
            if klass == "warm" and cold_e:
                bars.append((" cold anchor of a warm leg", cold_e))
        if not bars:
            # no earlier receipt, or none of the leg's own class (a cold leg with only warm ones): the FIRST MEASUREMENT of its class.
            of = "" if klass is None else f" {klass}"
            s_curr = served_shape(d)
            req_shape = f"{(d.get('request') or {}).get('resolution')}x{(d.get('request') or {}).get('frames')}"
            # Z-483 (second hand, Argon 18:24): a leg served a shape the request did not name has no anchor of that shape. It is a baseline
            # recorded for the owner, never a pass: NO RECEIPT with the number in the text, listed in one block of the gate report.
            if BASELINE_ALL_FIRSTS or (s_curr and s_curr.rsplit('x', 1)[0] != str((d.get('request') or {}).get('resolution'))):
                shape_desc = f"served shape {s_curr}" if s_curr else f"shape {req_shape}"
                why = f"no earlier receipt of {shape_desc}" if not earlier else f"the {len(earlier)} earlier receipt(s) of {shape_desc} are all of the other class"
                acc = _accepted(ctx, r.filename, w)
                if acc is not None:
                    # Z-639: the owner accepted this reading as the baseline of record. Still no ratio against anything: the row says what was read
                    # and quotes the record, so the acceptance is visible in the table and can be checked against the file.
                    quote = f"{acc['word'].strip()} ({acc['msg'].strip()}, {acc['date'].strip()})"
                    criteria.append(crit(f"{label}: job wall", f"an earlier receipt of {shape_desc}, route, conditioning{' and warmth class' if klass else ''} to hold it to a ratio, or the owner's acceptance of the recorded baseline",
                                         f"baseline accepted by the owner: {w:.1f} s from job_started, end-to-end {wall_s(d):.1f} s ({why}); requested {req_shape}, served {s_curr or 'not reported'}; {cls_txt}",
                                         True, r.filename, detail=f"accepted baseline of record, not a ratio: {quote}"))
                    baselines_accepted.append((fam, mode, req_shape, s_curr or "n/a", w, of.strip() or "n/a", r.filename, quote))
                    table.append(_line(fam, shape, mode, _wall_cell(d), "n/a" if step is None else f"{step:.2f} s", f"baseline accepted{of}", "n/a", cls_txt))
                    continue
                criteria.append(crit(f"{label}: job wall", f"an earlier receipt of {shape_desc}, route, conditioning{' and warmth class' if klass else ''} to hold it to a ratio",
                                     f"baseline recorded, owner decides: {w:.1f} s from job_started, end-to-end {wall_s(d):.1f} s ({why}); requested {req_shape}, served {s_curr or 'not reported'}; {cls_txt}",
                                     None, r.filename, detail="baseline recorded, owner decides; this leg is not a pass"))
                baselines_recorded.append((fam, mode, req_shape, s_curr or "n/a", w, of.strip() or "n/a", r.filename))
                table.append(_line(fam, shape, mode, _wall_cell(d), "n/a" if step is None else f"{step:.2f} s", f"baseline recorded{of}", "n/a", cls_txt))
            else:
                why = "no earlier receipt" if not earlier else f"the {len(earlier)} earlier receipt(s) of this shape are all of the other class"
                criteria.append(crit(f"{label}: job wall", f"the first measurement of this model, shape, route, conditioning{' and warmth class' if klass else ''} becomes its anchor",
                                     f"{w:.1f} s from job_started, end-to-end {wall_s(d):.1f} s ({why}); first measurement of class {klass}; {cls_txt}" if klass else f"{w:.1f} s from job_started, end-to-end {wall_s(d):.1f} s ({why}); {cls_txt}",
                                     True, r.filename))
                table.append(_line(fam, shape, mode, _wall_cell(d), "n/a" if step is None else f"{step:.2f} s", f"first measurement{of}", "1.00", cls_txt))
        for of_class, pool_e in bars:
            walls = [(job_s(e.data), e) for e in pool_e]
            low = fam in LOWEST_OF_CLEAN or of_class.endswith("warm leg")
            a, ae = (min(walls, key=lambda x: x[0]) if low else walls[0])
            bar = a * SPEED_FACTOR_RECEIPT
            criteria.append(crit(f"{label}: job wall (from job_started)", f"<= {SPEED_FACTOR_RECEIPT:g} x {'the lower of the earlier clean' if low else 'its earliest'}{of_class} measurement{'s' if low else ''} {a:.1f} s job wall ({ae.filename}, end-to-end {wall_s(ae.data):.1f} s) = {bar:.1f} s",
                                 f"{w:.1f} s, ratio {w / a:.2f}; end-to-end {wall_s(d):.1f} s, dispatch_to_started {dispatch_s(d):.2f} s; {cls_txt}", w <= bar, r.filename))
            table.append(_line(fam, shape, mode, _wall_cell(d), "n/a" if step is None else f"{step:.2f} s", f"{a:.1f} s ({'lowest' if low else 'earliest'}{of_class})", f"{w / a:.2f}", cls_txt))

    # --- the frozen warm wall: a reference row, not a bar (B8 item 2) -----------------------------------------------------
    for b in baselines(ctx):
        runs = rget(b, "measured.runs")
        if not isinstance(runs, list):
            continue
        warm = min((num(x.get("end_to_end_s")) for x in runs if isinstance(x, dict) and num(x.get("end_to_end_s")) is not None), default=None)
        if warm is None:
            continue
        for r in pool:
            if _baseline_match(b, r.data) and _mode(r.data) == "legacy" and job_s(r.data) is not None:
                w = job_s(r.data)
                criteria.append(crit(f"{b['family']} ({_shape(r.data)}, legacy): the frozen warm wall (reference row, B8 item 2)",
                                     "printed with its ratio; not a pass condition", f"{w:.1f} s job wall (end-to-end {wall_s(r.data):.1f} s) against {warm:.2f} s, ratio {w / warm:.2f}", True, r.filename,
                                     detail=f"{b.get('workload')} measured.runs: the lowest end_to_end_s of the frozen bring-up"))
                table.append(_line(b["family"], _shape(r.data), "legacy", _wall_cell(r.data), "n/a", f"{warm:.2f} s (reference)", f"{w / warm:.2f}", _cls(r.data)))

    # --- native at or under legacy where both ran ------------------------------------------------------------------------
    groups: dict[tuple, dict] = {}
    for r in sorted(pool, key=lambda x: x.timestamp):
        rq = r.data.get("request") or {}
        key = (rq.get("model_id"), rq.get("resolution"), rq.get("frames"), rq.get("steps"), tuple(sorted(receipt_conditioning(r.data).items())))
        groups.setdefault(key, {})["native" if _native(_mode(r.data)) else _mode(r.data)] = r
    pairs = 0
    for key, g in groups.items():
        if "native" in g and "legacy" in g and job_s(g["native"].data) is not None and job_s(g["legacy"].data) is not None:
            pairs += 1
            n, l = job_s(g["native"].data), job_s(g["legacy"].data)
            criteria.append(crit(f"{key[0]} ({key[1]}x{key[2]}): native at or under legacy", f"native job wall <= legacy job wall {l:.1f} s ({g['legacy'].filename})",
                                 f"{n:.1f} s, ratio {n / l:.2f} (end-to-end {wall_s(g['native'].data):.1f} s against {wall_s(g['legacy'].data):.1f} s)", n <= l, g["native"].filename,
                                 detail="" if n <= l else "native is slower on this shape: the route stays legacy and the loss is this row (plan G10)"))
            table.append(_line(str(key[0])[:22], f"{key[1]}x{key[2]}", "native", _wall_cell(g["native"].data), "n/a", f"legacy {l:.1f} s", f"{n / l:.2f}", _cls(g["native"].data)))

    # --- override legs: listed, not counted ---------------------------------------------------------------------------------------
    for r in sorted(override_legs, key=lambda x: x.timestamp):
        prof = rget(r.data, "result.memory_profile")
        criteria.append(crit(f"{_family(r.data)} ({_shape(r.data)}, {_mode(r.data)}): override leg, not counted",
                             "a leg run under an owner override is no speed bar and no anchor (it is listed)",
                             f"job {r.data.get('job_id')} followed {overrides[r.data.get('job_id')]}; memory_profile {fmt(prof)}; job wall {fmt(job_s(r.data))} s, end-to-end {fmt(wall_s(r.data))} s",
                             True, r.filename))
        table.append(_line(_family(r.data), _shape(r.data), _mode(r.data), _wall_cell(r.data), "n/a", "override leg, not counted", "n/a", _cls(r.data)))

    # --- recovery jobs after a cancel: listed, not counted ----------------------------------------------------------------------
    for r in sorted(recovery_legs, key=lambda x: x.timestamp):
        criteria.append(crit(f"{_family(r.data)} ({_shape(r.data)}, {_mode(r.data)}): recovery job after a cancel, not a speed leg",
                             "a job that follows a cancel proves recovery (G8) and is no speed bar and no anchor (it is listed)",
                             f"job {r.data.get('job_id')} followed {recovery[r.data.get('job_id')]}; job wall {fmt(job_s(r.data))} s, end-to-end {fmt(wall_s(r.data))} s",
                             True, r.filename))
        table.append(_line(_family(r.data), _shape(r.data), _mode(r.data), _wall_cell(r.data), "n/a", "recovery job, not counted", "n/a", _cls(r.data)))

    # --- the pre-job recycle: a designed cost, reported beside the job it sat in front of, no bar (B19g) ---------------------------
    for r in sorted(pool, key=lambda x: x.timestamp):
        if recycled_prejob(r.data):
            c = dispatch_s(r.data)
            criteria.append(crit(f"{_family(r.data)} ({_shape(r.data)}, {_mode(r.data)}): pre-job recycle cost", "reported, no bar (Z-412, a designed cost)",
                                 f"{c:.2f} s (dispatch_to_started_s, worker_recycled_prejob 1)", True, r.filename,
                                 detail=f"pre-job recycle cost: {c:.2f} s (Z-412, a designed cost, no bar); the job's own wall {fmt(job_s(r.data))} s is what the rows above compare, end-to-end {fmt(wall_s(r.data))} s"))
            table.append(_line(_family(r.data), _shape(r.data), "recycle", f"{c:.1f} s", "n/a", "no bar (Z-412)", "n/a", _cls(r.data)))

    # --- Z-395: before and after decode times --------------------------------------------------------------------------
    abs_ = sorted((r for r in ctx.w4_receipts() if r.schema == AB_PAIR_SCHEMA), key=lambda x: x.timestamp)
    if not abs_:
        criteria.append(missing("Z-395: VAE decode before and after", f"a counted {AB_PAIR_SCHEMA} receipt (decode_before_s, decode_after_s)",
                                "no counted before/after pair receipt (Z-395 runs only if W4 ends with slack)"))
    for r in abs_:
        b_, a_ = num(r.data.get("decode_before_s")), num(r.data.get("decode_after_s"))
        ok = None if b_ is None or a_ is None else a_ <= b_
        criteria.append(crit("Z-395: VAE decode after at or under before", "decode_after_s <= decode_before_s",
                             "decode times not in the receipt" if ok is None else f"{a_:.2f} s after, {b_:.2f} s before, ratio {a_ / b_:.2f}", ok, r.filename,
                             detail=f"walls {fmt(r.data.get('wall_before_s'))} s before, {fmt(r.data.get('wall_after_s'))} s after; receipts {fmt(r.data.get('before_receipt'))} and {fmt(r.data.get('after_receipt'))}"))
        if ok is not None:
            table.append(_line("Z-395 decode", "before/after", "n/a", f"{fmt(r.data.get('wall_after_s'))} s", "n/a", f"{b_:.2f} s decode before", f"{a_ / b_:.2f}"))

    from datetime import datetime
    pool_n = sum(1 for r in generation_receipts(ctx, counted=False) if r.timestamp >= floor and str(r.data.get("verdict")).upper() == "PASS"
                 and "cancel" not in r.data)
    floor_txt = (datetime.fromtimestamp(floor).astimezone().strftime("%Y-%m-%d %H:%M:%S %z") if floor else "the beginning of the receipt directory")
    head = f"anchor pool: {pool_n} PASS generation receipts since {floor_txt} ({floor_why}); {len(pool)} counted PASS receipts in the table, {pairs} native-against-legacy pair(s), {len(abs_)} Z-395 pair(s)"
    if cutoff:
        head += (f"; measured rows count from {mf} (freeze.json measures_from, Z-608); "
                 f"earlier receipts are anchors only, never rows")
    if unreadable:
        head += f"; warmth unreadable (no usable step times, the old rule kept): {', '.join(unreadable)}"
    if baselines_recorded:
        head += "\nBASELINES RECORDED, OWNER DECIDES (no anchor of the served shape; none of these is a pass):"
        for fam_, mode_, req_, srv_, w_, cls_, fn_ in baselines_recorded:
            head += f"\n  {fam_} {mode_} requested {req_} served {srv_} {cls_}: {w_:.1f} s job wall ({fn_})"
    if baselines_accepted:
        head += "\nBASELINES ACCEPTED BY THE OWNER (recorded as the baseline of record, tracked in g10_owner_acceptance.json; no ratio is read against them):"
        for fam_, mode_, req_, srv_, w_, cls_, fn_, quote_ in baselines_accepted:
            head += f"\n  {fam_} {mode_} requested {req_} served {srv_} {cls_}: {w_:.1f} s job wall ({fn_}); {quote_}"
    if table:
        head += "\n" + _line("family", "shape", "route", "wall", "per-step", "anchor", "ratio", "class (first denoise step)") + "\n" + "\n".join(table)
    return result(GATE, NAME, PRIORITY, criteria or [missing("G10", "receipts", "no counted PASS receipt to put in the table")], head)


# ---------------------------------------------------------------------------------------------------- fixtures
def _gen(fam, res, frames, steps, wall, last_step, mode="hybrid", stamp="2026-11-03T08:10:00Z", name=None, clips=None, steps_list=None, **over):
    j = bf.job(f"w4_{fam}_{frames}", fam, "G3", frames=frames, res=res, steps=steps)
    steps_s = [last_step * 3, last_step * 2, last_step * 1.5] + [last_step] * max(0, steps - 3)
    return bf.gen(j, clips, stamp=stamp, wall=wall, steps_s=steps_list if steps_list is not None else steps_s[:steps][:-1] + [last_step], mode=mode, name=name, **over)


# the four real ltx25_uncensored 832x480x17 hybrid receipts (denoise_step_times_s, None entries dropped; end_to_end_s, dispatch_to_started_s)
REAL_COLD_W4 = ([16.96512, 0.512234, 0.501929, 0.505892, 0.503242, 0.500991, 0.501535, 0.505905, 1.206037, 1.174497, 1.174252], 64.87, 3.52)
REAL_COLD_A = ([17.480614, 0.510504, 0.501794, 0.510527, 0.502039, 0.505445, 0.501311, 0.505236, 1.199087, 1.170897, 1.161015], 60.37, 0.18)
REAL_COLD_B = ([16.659813, 0.508592, 0.502476, 0.503368, 0.514615, 0.501793, 0.499782, 0.504934, 1.206158, 1.173213, 1.175266], 73.6, 0.13)
REAL_WARM = ([1.99989, 0.511568, 0.514806, 0.504655, 0.513868, 0.504198, 0.509521, 0.512702, 1.199172, 1.170499, 1.173846], 38.21, 0.12)


def _unc(real, name, stamp, clips, wall=None, steps_list="real"):
    st, e2e, disp = real
    return _gen("ltx25_uncensored", "832x480", 17, 8, e2e if wall is None else wall, st[-1], mode="hybrid", stamp=stamp, name=name, clips=clips,
                steps_list=list(st) if steps_list == "real" else steps_list, timing__dispatch_to_started_s=disp)


def _world(clips, mutate=None):
    rc = {
        "h3": _gen("h3_fl2va", "832x480", 22, 8, 100.0, 6.0, clips=clips),
        "fast": _gen("h3_fasth3_omni", "832x480", 175, 8, 160.0, 13.0, clips=clips),
        "unc": _gen("ltx25_uncensored", "832x480", 17, 8, 70.0, 3.6, mode="legacy", clips=clips),
        "qwen_old": _gen("qwen21_turbo", "1024x1024", 1, 8, 30.0, 2.0, mode="legacy", stamp=bf.BEFORE, name="20261103-050000_w3_qwen_pass.json", clips=clips),
        "qwen": _gen("qwen21_turbo", "1024x1024", 1, 8, 31.0, 2.0, mode="legacy", clips=clips),
        # a dev-era receipt from before the proof windows: a much faster run on a different build, not an anchor
        "qwen_dev": _gen("qwen21_turbo", "1024x1024", 1, 8, 10.0, 2.0, mode="legacy", stamp="2026-11-01T10:00:00Z", name="20261101-100000_z251_dev_pass.json", clips=clips),
        "session": {"filename": "20261103-050500_w2_session.json", "schema": "zethus.window-session/1", "created": "2026-11-03T05:05:00Z",
                    "tree_sha": "a" * 40, "legs": [{"receipt": "outputs/receipts/20261103-050000_w3_qwen_pass.json"}]},
        "ab": {"filename": "20261103-082000_z395_ab_pair.json", "schema": AB_PAIR_SCHEMA, "created": "2026-11-03T08:20:00Z", "verdict": "PASS",
               "decode_before_s": 41.0, "decode_after_s": 30.5, "wall_before_s": 600.0, "wall_after_s": 590.0,
               "before_receipt": "20261103-050000_before.json", "after_receipt": "20261103-082000_after.json"},
    }
    if mutate:
        mutate(rc, clips)
    return [v for v in rc.values() if v is not None]


def _build():
    clips = bf._clips()

    def over_bound(rc, c):
        rc["h3"] = _gen("h3_fl2va", "832x480", 22, 8, 100.0, 8.0, clips=c)

    def no_steps(rc, c):
        for k in ("timing",):
            rc["h3"]["data"][k].pop("denoise_step_times_s")
            rc["h3"]["data"][k].pop("step_times_s")

    def no_fasth3(rc, c):
        rc["fast"] = None

    def slow_vs_earlier(rc, c):
        rc["qwen"] = _gen("qwen21_turbo", "1024x1024", 1, 8, 40.0, 2.0, mode="legacy", clips=c)

    def diag_slow(rc, c):
        # Z-604: the same slow leg under a diag_ tag the lane chose before the run
        rc["diag"] = _gen("qwen21_turbo", "1024x1024", 1, 8, 40.0, 2.0, mode="legacy",
                          stamp="2026-11-03T08:13:00Z", name="20261103-081300_diag_qwen_probe.json", clips=c)

    def slow_no_marker(rc, c):
        # Z-604 mutant: the identical slow leg without the marker
        rc["diag"] = _gen("qwen21_turbo", "1024x1024", 1, 8, 40.0, 2.0, mode="legacy",
                          stamp="2026-11-03T08:13:00Z", name="20261103-081300_w6_slow_qwen.json", clips=c)

    def diag_fast_early(rc, c):
        # Z-604: a fast diag_ leg early enough to anchor if it were counted (10 s against qwen's 31)
        rc["diagfast"] = _gen("qwen21_turbo", "1024x1024", 1, 8, 10.0, 2.0, mode="legacy",
                              stamp="2026-11-03T06:00:00Z", name="20261103-060000_diag_qwen_fast.json", clips=c)

    def measures_from(rc, c):
        # Z-608: freeze.json counts measured rows from 08:05 on; the 40 s leg at 08:02 is an anchor only
        rc["freeze"] = {"filename": "freeze.json", "created": "2026-11-03T08:00:00Z",
                        "measures_from": "2026-11-03T08:05:00Z"}
        rc["preslow"] = _gen("qwen21_turbo", "1024x1024", 1, 8, 40.0, 2.0, mode="legacy",
                             stamp="2026-11-03T08:02:00Z", name="20261103-080200_w5_slow_qwen.json", clips=c)

    def slow_after_cutoff(rc, c):
        # Z-608 mutant: the same slow leg, run after the cutoff - it is a measured row again
        rc["freeze"] = {"filename": "freeze.json", "created": "2026-11-03T08:00:00Z",
                        "measures_from": "2026-11-03T08:05:00Z"}
        rc["preslow"] = _gen("qwen21_turbo", "1024x1024", 1, 8, 40.0, 2.0, mode="legacy",
                             stamp="2026-11-03T08:13:00Z", name="20261103-081300_w5_slow_qwen.json", clips=c)

    def first_measurement(rc, c):
        rc["qwen_old"] = rc["qwen_dev"] = rc["session"] = None

    def unc_pair_over(rc, c):
        rc["unc_old1"] = _gen("ltx25_uncensored", "832x512", 121, 8, 78.0, 3.6, mode="legacy", stamp=bf.BEFORE, name="20261103-050100_w2_unc_a.json", clips=c)
        rc["unc_old2"] = _gen("ltx25_uncensored", "832x512", 121, 8, 90.0, 3.6, mode="legacy", stamp="2026-11-03T05:30:00Z", name="20261103-053000_w2_unc_b.json", clips=c)
        rc["unc121"] = _gen("ltx25_uncensored", "832x512", 121, 8, 88.0, 3.6, mode="legacy", clips=c)

    def native_over_legacy(rc, c):
        rc["n"] = _gen("ltx25_uncensored", "832x512", 121, 8, 95.0, 3.0, mode="hybrid", stamp="2026-11-03T08:11:00Z", name="20261103-081100_n.json", clips=c)
        rc["l"] = _gen("ltx25_uncensored", "832x512", 121, 8, 80.0, 3.6, mode="legacy", stamp="2026-11-03T08:12:00Z", name="20261103-081200_l.json", clips=c)

    def native_under_legacy(rc, c):
        rc["n"] = _gen("ltx25_uncensored", "832x512", 121, 8, 78.0, 3.0, mode="hybrid", stamp="2026-11-03T08:11:00Z", name="20261103-081100_n.json", clips=c)
        rc["l"] = _gen("ltx25_uncensored", "832x512", 121, 8, 80.0, 3.6, mode="legacy", stamp="2026-11-03T08:12:00Z", name="20261103-081200_l.json", clips=c)

    def recycle_in_front(rc, c, job_wall=75.2):
        # B19g (Argon 08:10): the earlier receipt ran 75.77 s end to end with a 0.13 s dispatch (job 75.64 s); this one ran a 14.12 s
        # planned pre-job recycle in front of a job of `job_wall` seconds. The old end-to-end rule read 89.3 against 83.2 = RED.
        rc["dist_old"] = _gen("ltx25_distilled", "640x384", 17, 8, 75.77, 0.5, stamp="2026-11-03T06:00:00Z", name="20261103-060000_w3_distilled_pass.json",
                              clips=c, timing__dispatch_to_started_s=0.13)
        rc["dist_new"] = _gen("ltx25_distilled", "640x384", 17, 8, round(job_wall + 14.12, 2), 0.5, stamp="2026-11-03T08:00:00Z",
                              name="20261103-080000_proof_w4_dist_pass.json", clips=c, timing__dispatch_to_started_s=14.12,
                              event_counts__worker_recycled_prejob=1)

    def recycle_in_front_slow_job(rc, c):
        recycle_in_front(rc, c, job_wall=75.64 * 1.15)

    def dispatch_without_recycle(rc, c):
        # a 14 s dispatch with no recycle event is still time before job_started, so it is not the job; the recycle row is not printed
        recycle_in_front(rc, c)
        rc["dist_new"]["data"]["event_counts"].pop("worker_recycled_prejob")

    def real_four(rc, c, drop=(), w4_wall=None, w4_steps="real"):
        # Argon 08:36: the four real receipts. W4 unc_text (cold, 61.4 s job), the 04:52 and 04:00 cold ones, the 04:53 warm one (38.2 s)
        parts = {"b": (REAL_COLD_B, "20261103-040007_w1k_n17_480_default_pass.json", "2026-11-03T05:10:00Z"),
                 "a": (REAL_COLD_A, "20261103-045231_w2ovl2_ovl5f_n17_a_lighthouse_pass.json", "2026-11-03T05:20:00Z"),
                 "warm": (REAL_WARM, "20261103-045322_w2ovl2_ovl5f_n17_b_walker_pass.json", "2026-11-03T05:30:00Z")}
        for k, (real, name, stamp) in parts.items():
            if k not in drop:
                rc["unc_" + k] = _unc(real, name, stamp, c)
        rc["unc_w4"] = _unc(REAL_COLD_W4, "20261103-082138_proof_w4_w4_unc_text_pass.json", "2026-11-03T08:21:38Z", c, wall=w4_wall, steps_list=w4_steps)

    def real_four_cold_slow(rc, c):
        real_four(rc, c, w4_wall=90.0)                    # a cold leg 90 s end to end against 60.4 s cold: over 1.1 x

    def real_four_no_cold_earlier(rc, c):
        real_four(rc, c, drop=("a", "b"))                 # only the warm 38.2 s receipt is earlier: no cold class to compare with

    def real_four_warm_over_cold(rc, c):
        real_four(rc, c, drop=("warm",))                  # only cold earlier (60.2 s, 60.4 s): a warm leg at 70 s job wall is over 1.1 x 60.2
        rc["unc_w4"] = _unc(REAL_WARM, "20261103-082138_proof_w4_w4_unc_text_pass.json", "2026-11-03T08:21:38Z", c, wall=71.0)

    def real_four_warm_first_under_cold(rc, c):
        real_four(rc, c, drop=("warm",))                  # no earlier warm receipt: the first warm one, 50 s, is under the cold bar 66.2 s
        rc["unc_w4"] = _unc(REAL_WARM, "20261103-082138_proof_w4_w4_unc_text_pass.json", "2026-11-03T08:21:38Z", c, wall=50.0)

    def real_four_warm_slow(rc, c):
        real_four(rc, c, drop=("a", "b"))
        rc["unc_w4"] = _unc(REAL_WARM, "20261103-082138_proof_w4_w4_unc_text_pass.json", "2026-11-03T08:21:38Z", c, wall=48.0)   # warm 48 s vs warm 38.2 s

    def real_four_unreadable(rc, c):
        real_four(rc, c, w4_steps=[None, None])           # the W4 leg carries no step times: the old rule (against the lower, the warm one)

    def override_leg(rc, c):
        # the 08:00 W4 shape: the override still ran under memory_profile 2 right after a settings PUT; its 33 s must not be a qwen bar
        rc["qwen_override"] = _gen("qwen21_turbo", "1024x1024", 1, 8, 95.0, 2.0, mode="legacy", stamp="2026-11-03T07:58:00Z",
                                   name="20261103-075800_w4_g9_override_still_pass.json", clips=c, job_id="zethus_job_39628381553")
        rc["put"] = bf.settings_put("zethus_job_39628381553")

    def override_leg_without_the_put(rc, c):
        override_leg(rc, c)
        rc["put"] = None

    def recovery_job(rc, c):
        # a 95 s qwen still written two minutes after a cancel leg: it proves the worker recovered (G8), it is no speed leg (B19q(65))
        rc["qwen_recovery"] = _gen("qwen21_turbo", "1024x1024", 1, 8, 95.0, 2.0, mode="legacy", stamp="2026-11-03T07:58:00Z",
                                   name="20261103-075800_w4_cancel_cold_followup_pass.json", clips=c, job_id="zethus_job_cancel_followup")
        rc["cancel_leg"] = {"filename": "20261103-075600_w4_cancel_cold_load_leg.json", "schema": "zethus.cancel-leg/1", "created": "2026-11-03T07:56:00Z",
                            "leg": "cold_load"}

    def recovery_job_without_the_cancel(rc, c):
        recovery_job(rc, c)
        rc["cancel_leg"] = None

    def recovery_job_after_a_guard_cancel(rc, c):
        recovery_job(rc, c)
        rc["cancel_leg"] = _gen("qwen21_turbo", "1024x1024", 1, 8, 20.0, 2.0, mode="legacy", stamp="2026-11-03T07:56:00Z",
                                name="20261103-075600_w4_ltx25d_721_fail.json", clips=c, outcome="job_cancelled", verdict="FAIL",
                                event_counts__vram_violation=1, event_counts__job_cancelled=1)

    def recovery_job_too_late(rc, c):
        recovery_job(rc, c)
        rc["cancel_leg"]["created"] = "2026-11-03T07:20:00Z"

    def no_session(rc, c):
        rc["session"] = None

    def no_pair(rc, c):
        rc["ab"] = None

    def pair_decode_slower(rc, c):
        rc["ab"]["decode_after_s"] = 45.0

    def stale(rc, c):
        for k, v in rc.items():
            if isinstance(v, dict) and "data" in v:
                v["data"]["created"] = bf.BEFORE
            elif isinstance(v, dict):
                v["created"] = bf.BEFORE

    def z483_served_shape_differs(rc, c):
        # Earlier receipt asked 832x480 and was served 832x480 at 72.27 s (warm)
        rc["unc_earlier_480"] = _gen("ltx25_uncensored", "832x480", 17, 8, 72.27, 3.6, mode="legacy",
                                     stamp="2026-11-03T09:33:02Z", name="20261103-093302_unc_first_pass.json", clips=c,
                                     result__width=832, result__height=480)
        # Later receipt asked 832x480 and was served 832x512 (Z-433) at 95.98 s (1.33x ratio over 72.27 s if compared)
        rc["unc_later_512"] = _gen("ltx25_uncensored", "832x480", 17, 8, 95.98, 3.6, mode="legacy",
                                   stamp="2026-11-03T10:42:16Z", name="20261103-104216_unc_second_pass.json", clips=c,
                                   result__width=832, result__height=512)

    _LATE_512 = "20261103-104216_unc_second_pass.json"

    def _acceptance(entries, schema=ACCEPTANCE_SCHEMA):
        return {"filename": ACCEPTANCE_FILE, "created": "2026-11-03T11:00:00Z", "schema": schema, "accepted_baselines": entries}

    def _entry(**over):
        e = {"receipt": _LATE_512, "seconds": 96.0, "word": "owner: accept this reading as the baseline of record", "date": "2026-11-03T11:00:00-06:00", "msg": "msg-455"}
        e.update(over)
        return {k: v for k, v in e.items() if v is not None}

    def z639_accepted(rc, c):
        z483_served_shape_differs(rc, c)
        rc["acc"] = _acceptance([_entry()])

    def z639_accepted_no_seconds(rc, c):
        z483_served_shape_differs(rc, c)
        rc["acc"] = _acceptance([_entry(seconds=None)])

    def z639_other_receipt(rc, c):
        z483_served_shape_differs(rc, c)
        rc["acc"] = _acceptance([_entry(receipt="20261103-093302_unc_first_pass.json")])

    def z639_wrong_seconds(rc, c):
        z483_served_shape_differs(rc, c)
        rc["acc"] = _acceptance([_entry(seconds=50.0)])

    def z639_no_word(rc, c):
        z483_served_shape_differs(rc, c)
        rc["acc"] = _acceptance([_entry(word="  ")])

    def z639_no_msg(rc, c):
        z483_served_shape_differs(rc, c)
        rc["acc"] = _acceptance([_entry(msg=None)])

    def z639_wrong_schema(rc, c):
        z483_served_shape_differs(rc, c)
        rc["acc"] = _acceptance([_entry()], schema="zethus.g10-owner-acceptance/0")

    def failed(rc, c):
        d = rc["h3"]["data"]
        d["outcome"], d["verdict"], d["error"] = "job_failed", "FAIL", "x"

    base = lambda **kw: dict(since=bf.FREEZE, **kw)
    return [
        base(name="green_every_row_inside_its_anchor", receipts=_world(clips), expected_verdict="GREEN",
             description="h3 at 6.0 s a step (bound 7.47), FastH3 at 13.0 (14.2958), qwen 31 s against 30 s, the uncensored warm wall as a reference row, a Z-395 pair"),
        base(name="red_h3_converged_step_over_the_baseline_bound", receipts=_world(clips, over_bound), expected_verdict="RED",
             description="h3-short converged step 8.0 s against 7.47"),
        base(name="no_receipt_h3_step_times_absent", receipts=_world(clips, no_steps), expected_verdict="NO RECEIPT",
             description="the h3 receipt carries no step times"),
        base(name="no_receipt_baseline_family_has_no_counted_receipt", receipts=_world(clips, no_fasth3), expected_verdict="NO RECEIPT",
             description="FastH3 has a baseline bound and no counted receipt at its shape"),
        base(name="red_wall_over_ten_percent_of_its_earlier_receipt", receipts=_world(clips, slow_vs_earlier), expected_verdict="RED",
             description="qwen 40 s against an earlier 30 s (ratio 1.33)"),
        base(name="green_first_measurement_becomes_its_anchor", receipts=_world(clips, first_measurement), expected_verdict="GREEN",
             description="no earlier qwen receipt: this one is the anchor"),
        base(name="red_uncensored_bound_is_the_lower_clean_measurement", receipts=_world(clips, unc_pair_over), expected_verdict="RED",
             description="88 s against earlier 78 s and 90 s: the bound is 1.1 x 78 = 85.8 (B8 item 2), not 1.1 x the earliest 78"),
        base(name="red_native_slower_than_legacy_on_the_same_shape", receipts=_world(clips, native_over_legacy), expected_verdict="RED",
             description="native 95 s against legacy 80 s on one shape"),
        base(name="green_native_under_legacy_on_the_same_shape", receipts=_world(clips, native_under_legacy), expected_verdict="GREEN",
             description="native 78 s against legacy 80 s"),
        base(name="green_a_14_s_prejob_recycle_in_front_of_the_same_job_time_prints_the_recycle_row", receipts=_world(clips, recycle_in_front),
             expected_verdict="GREEN", expected_text=["pre-job recycle cost: 14.12 s (Z-412, a designed cost, no bar)", "e2e 89.3 s"],
             description="the 08:00 W4 shape: end to end 89.3 s against an earlier 75.8 s is the same job time with a 14.12 s recycle in front"),
        base(name="red_the_same_recycle_and_a_job_15_percent_slower", receipts=_world(clips, recycle_in_front_slow_job), expected_verdict="RED",
             expected_text=["pre-job recycle cost: 14.12 s"], description="job 87.0 s against 75.64 s (ratio 1.15, bar 1.1) with the recycle in front: RED, the recycle is reported and does not excuse it"),
        base(name="green_a_dispatch_delay_without_a_recycle_event_is_not_the_job_and_prints_no_recycle_row", receipts=_world(clips, dispatch_without_recycle),
             expected_verdict="GREEN", forbidden_text=["pre-job recycle cost"], description="dispatch_to_started_s 14.12 and no worker_recycled_prejob event: still read from job_started, no recycle row"),
        base(name="green_cold_start_read_against_cold_starts_the_four_real_receipts", receipts=_world(clips, real_four), expected_verdict="GREEN",
             expected_text=["cold, first step 16.97 s (34x the rest)", "(lowest cold)"],
             forbidden_text=["warmth unreadable"],
             description="W4 unc_text 61.4 s against the lower cold job 60.2 s (bar 66.2 s), not against the warm 38.1 s: the first denoise step is the only difference"),
        base(name="red_a_slow_cold_leg_against_cold_starts", receipts=_world(clips, real_four_cold_slow), expected_verdict="RED",
             expected_text=["cold, first step 16.97 s"], description="the same cold leg at 86 s job wall against the lower cold 60.2 s: RED, warmth excuses nothing"),
        base(name="green_a_cold_leg_with_only_warm_earlier_receipts_is_the_first_measurement_of_cold", receipts=_world(clips, real_four_no_cold_earlier), expected_verdict="GREEN",
             expected_text=["first measurement cold"], description="only the warm 38.2 s receipt is earlier: the cold 61.4 s leg is the first measurement of its class, GREEN, never RED (Argon 08:39)"),
        base(name="red_a_warm_leg_over_1_1_x_the_lowest_cold_anchor", receipts=_world(clips, real_four_warm_over_cold), expected_verdict="RED",
             expected_text=["cold anchor of a warm leg", "warm, first step 2.00 s"],
             description="no earlier warm receipt, earlier cold 60.2 s and 60.4 s: a warm leg at 71 s job wall is over 1.1 x 60.2 = 66.2 s, a real regression (Argon 08:39)"),
        base(name="green_a_first_warm_leg_inside_the_cold_anchor_is_the_first_measurement_of_warm", receipts=_world(clips, real_four_warm_first_under_cold), expected_verdict="GREEN",
             expected_text=["cold anchor of a warm leg"], description="no earlier warm receipt: a warm leg at 50 s job wall is under the cold bar 66.2 s and reads against it, GREEN"),
        base(name="red_a_warm_leg_slower_than_the_earlier_warm_one", receipts=_world(clips, real_four_warm_slow), expected_verdict="RED",
             expected_text=["warm, first step 2.00 s"], description="a warm leg of 47.9 s against the warm 38.1 s (ratio 1.26)"),
        base(name="red_without_step_times_the_old_rule_holds_and_the_headline_says_warmth_unreadable", receipts=_world(clips, real_four_unreadable), expected_verdict="RED",
             expected_text=["warmth unreadable"], description="no step times on the W4 leg: it is read against the lowest earlier receipt as before (61.4 s against 38.1 s)"),
        base(name="green_a_leg_run_under_an_override_is_listed_and_not_counted", receipts=_world(clips, override_leg), expected_verdict="GREEN",
             expected_text=["override leg, not counted", "zethus_job_39628381553"],
             description="a 95 s qwen still that followed a settings PUT (followed_by_job_id): not a speed bar, listed by name"),
        base(name="red_the_same_leg_without_a_settings_put_is_a_measurement_and_is_slow", receipts=_world(clips, override_leg_without_the_put), expected_verdict="RED",
             forbidden_text=["override leg, not counted"], description="no settings-put receipt names that job, so its 95 s is read against the 30 s anchor"),
        base(name="green_a_recovery_job_after_a_cancel_leg_is_listed_and_not_counted", receipts=_world(clips, recovery_job), expected_verdict="GREEN",
             expected_text=["recovery job after a cancel, not a speed leg", "zethus_job_cancel_followup"],
             description="a 95 s qwen still two minutes after a cancel leg: listed by name, no bar, no anchor (Argon B19q(65))"),
        base(name="red_the_same_job_without_a_cancel_before_it_is_a_measurement_and_is_slow", receipts=_world(clips, recovery_job_without_the_cancel), expected_verdict="RED",
             forbidden_text=["recovery job after a cancel"], description="no cancel receipt precedes it: 95 s against the 30 s anchor"),
        base(name="red_a_job_after_a_guard_cancel_is_not_a_recovery_job", receipts=_world(clips, recovery_job_after_a_guard_cancel), expected_verdict="RED",
             forbidden_text=["recovery job after a cancel"], description="the cancelled job carries a vram_violation: a guard cancel is not one the operator asked for"),
        base(name="red_a_job_long_after_the_cancel_is_not_a_recovery_job", receipts=_world(clips, recovery_job_too_late), expected_verdict="RED",
             forbidden_text=["recovery job after a cancel"], description="the cancel leg is 38 minutes before the job: beyond the 15 minute recovery window"),
        base(name="red_without_a_window_session_the_dev_era_receipt_is_the_anchor", receipts=_world(clips, no_session), expected_verdict="RED",
             description="no session receipt names the proof windows' runs, so the 10 s dev-era qwen is the earliest anchor and 31 s is 3.1x it"),
        base(name="no_receipt_z395_pair_absent", receipts=_world(clips, no_pair), expected_verdict="NO RECEIPT",
             description="no before and after decode pair"),
        base(name="red_z395_decode_after_slower_than_before", receipts=_world(clips, pair_decode_slower), expected_verdict="RED",
             description="decode 45 s after against 41 s before"),
        base(name="no_receipt_older_than_freeze", receipts=_world(clips, stale), expected_verdict="NO RECEIPT",
             description="every receipt predates the freeze"),
        base(name="no_receipt_fail_receipt_is_not_a_measurement", receipts=_world(clips, failed), expected_verdict="NO RECEIPT",
             description="the h3 receipt is a FAIL: it is no measurement, so the baseline bound has no counted receipt"),
        base(name="no_receipt_served_shape_differs_baseline_recorded", receipts=_world(clips, z483_served_shape_differs),
             expected_verdict="NO RECEIPT", expected_text=["baseline recorded, owner decides: ", "BASELINES RECORDED, OWNER DECIDES"],
             description="Z-483: 832x480 request served 832x512 at 95.98 s is not held against earlier 72.27 s served at 832x480; baseline recorded for the owner, NO RECEIPT, never a pass"),
        base(name="green_z639_owner_accepted_baseline_reads_accepted_and_quotes_the_record", receipts=_world(clips, z639_accepted), expected_verdict="GREEN",
             expected_text=["baseline accepted by the owner: ", "BASELINES ACCEPTED BY THE OWNER", "owner: accept this reading as the baseline of record (msg-455, 2026-11-03T11:00:00-06:00)"],
             forbidden_text=["baseline recorded, owner decides: ", "BASELINES RECORDED, OWNER DECIDES"],
             description="Z-639: the Z-483 world (832x480 request served 832x512 at 95.98 s) with the owner's acceptance naming that receipt and its 96.0 s: the row reads an accepted baseline whose detail quotes the word, the letter and the date; the world is otherwise unchanged and reads GREEN"),
        base(name="green_z639_acceptance_without_seconds_holds_by_receipt_name", receipts=_world(clips, z639_accepted_no_seconds), expected_verdict="GREEN",
             expected_text=["baseline accepted by the owner: "],
             description="Z-639: seconds is optional; an entry naming the receipt file with a word, a date and a letter is enough"),
        base(name="no_receipt_z639_acceptance_names_another_receipt", receipts=_world(clips, z639_other_receipt), expected_verdict="NO RECEIPT",
             expected_text=["baseline recorded, owner decides: "], forbidden_text=["baseline accepted by the owner"],
             description="Z-639: the record names the earlier 832x480 receipt, not the 832x512 leg: the leg stays a baseline for the owner to decide"),
        base(name="no_receipt_z639_acceptance_whose_seconds_no_longer_match", receipts=_world(clips, z639_wrong_seconds), expected_verdict="NO RECEIPT",
             expected_text=["baseline recorded, owner decides: "], forbidden_text=["baseline accepted by the owner"],
             description="Z-639: the entry names 50.0 s and the receipt reads 96.0 s: an acceptance bound to other bytes holds nothing"),
        base(name="no_receipt_z639_acceptance_without_a_word", receipts=_world(clips, z639_no_word), expected_verdict="NO RECEIPT",
             forbidden_text=["baseline accepted by the owner"], description="Z-639: an entry with a blank word is not an owner's word"),
        base(name="no_receipt_z639_acceptance_without_a_letter", receipts=_world(clips, z639_no_msg), expected_verdict="NO RECEIPT",
             forbidden_text=["baseline accepted by the owner"], description="Z-639: an entry that names no letter has no record to point at"),
        base(name="no_receipt_z639_acceptance_with_another_schema", receipts=_world(clips, z639_wrong_schema), expected_verdict="NO RECEIPT",
             forbidden_text=["baseline accepted by the owner"], description="Z-639: a record that is not zethus.g10-owner-acceptance/1 is not read"),
        base(name="green_a_diag_tagged_slow_leg_is_never_counted", receipts=_world(clips, diag_slow), expected_verdict="GREEN",
             forbidden_text=["diag_qwen_probe"],
             description="Z-604 (held): a 40 s qwen leg under a diag_ tag chosen before the run is a diagnostic leg (Z-486 A): not measured, not an anchor, not in the table - the world reads as if it never ran"),
        base(name="red_the_same_slow_leg_without_the_marker", receipts=_world(clips, slow_no_marker), expected_verdict="RED",
             description="Z-604 mutant: the identical 40 s qwen leg with an ordinary tag stays a counted measurement and reads RED against its 30 s anchor"),
        base(name="green_a_fast_diag_leg_is_no_anchor_either", receipts=_world(clips, diag_fast_early), expected_verdict="GREEN",
             forbidden_text=["diag_qwen_fast"],
             description="Z-604 (held): a fast 10 s diag_ leg leaves the tables too - qwen's 31 s still judges against its counted 30 s anchor, not against the diagnostic's 10 s; the GREEN ones leave with the RED ones"),

        base(name="green_measured_rows_count_from_the_cutoff", receipts=_world(clips, measures_from), expected_verdict="GREEN",
             expected_text=["measured rows count from 2026-11-03T08:05:00Z"],
             forbidden_text=["w5_slow_qwen"],
             description="Z-608 (held): freeze.json measures_from counts measured rows from the re-measure session on - the 40 s leg before it is an anchor only and never a row, so the world's 31 s leg judges GREEN against the 30 s anchor"),
        base(name="red_a_slow_leg_after_the_cutoff_is_measured", receipts=_world(clips, slow_after_cutoff), expected_verdict="RED",
             description="Z-608 mutant: the identical 40 s leg run after the cutoff is a measured row again and reads RED against the 30 s anchor"),
    ]


def mutant_z483_ignore_served_shape(ctx: GateContext) -> dict:
    """Mutant for Z-483: Ignores served_shape and compares only requested resolution.

    Under this mutant, the 95.98 s leg (served 832x512) is compared against earlier legs
    served at 832x480, yielding a failing ratio (> 1.1x bar) and turning RED.
    """
    global earlier_measurements
    orig = earlier_measurements

    def bad_earlier(c, data, before_ts, floor_ts=0.0):
        rq = data.get("request") or {}
        mode = rget(data, "result.execution_mode") or data.get("execution_mode")
        overrides = override_job_ids(c)
        recovery = recovery_job_ids(c)
        cands = []
        for r in generation_receipts(c, counted=False):
            q = r.data.get("request") or {}
            if r.timestamp >= before_ts or r.timestamp < floor_ts or str(r.data.get("verdict")).upper() != "PASS" or "cancel" in r.data:
                continue
            if r.data.get("job_id") in overrides or r.data.get("job_id") in recovery:
                continue
            if (q.get("model_id"), q.get("frames"), q.get("resolution")) != (rq.get("model_id"), rq.get("frames"), rq.get("resolution")):
                continue
            if (rget(r.data, "result.execution_mode") or r.data.get("execution_mode")) != mode:
                continue
            if receipt_conditioning(r.data) != receipt_conditioning(data) or job_s(r.data) is None:
                continue
            cands.append(r)
        cands.sort(key=lambda r: r.timestamp)
        return cands

    earlier_measurements = bad_earlier
    try:
        return judge(ctx)
    finally:
        earlier_measurements = orig


def mutant_z639_ignore_acceptance(ctx: GateContext) -> dict:
    """Mutant for Z-639: the judge as it was before the acceptance record existed. Every baseline-recorded row stays NO RECEIPT whatever the
    record says, so the accepted-baseline fixtures cannot pass under it (they expect GREEN and the quoted word)."""
    global _acceptance_entries
    orig = _acceptance_entries
    _acceptance_entries = lambda c: []
    try:
        return judge(ctx)
    finally:
        _acceptance_entries = orig


try:
    FIXTURES = _build()
except Exception as _exc:
    FIXTURES = []
    FIXTURE_ERROR = str(_exc)

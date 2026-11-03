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
                             fmt, generation_receipts, job_s, missing, num, override_job_ids, receipt_conditioning, recycled_prejob, result, rget, wall_s)

GATE = "G10"
NAME = "Speed against the anchors"
PRIORITY = "P1"

AB_PAIR_SCHEMA = "zethus.ab-pair/1"
LOWEST_OF_CLEAN = ("ltx25_uncensored",)          # B8 item 2: the bound is the lower of the clean measurements


def _mode(d: dict) -> str:
    return str(rget(d, "result.execution_mode") or d.get("execution_mode") or "unknown")


def _native(mode: str) -> bool:
    return mode in ("native", "hybrid")


def _family(d: dict) -> str:
    return str(rget(d, "result.family") or "unknown")


def _shape(d: dict) -> str:
    rq = d.get("request") or {}
    return f"{rq.get('resolution')}x{rq.get('frames')}"


def _baseline_match(b: dict, d: dict) -> bool:
    fr = b.get("frozen") or {}
    rq = d.get("request") or {}
    return (_family(d) == b.get("family") and rq.get("frames") == fr.get("frames") and rq.get("steps") == fr.get("steps")
            and rq.get("resolution") == f"{fr.get('width')}x{fr.get('height')}")


def _line(fam, shape, route, wall, step, anchor, ratio) -> str:
    return f"  {fam:<22} {shape:<14} {route:<8} {wall:>26} {step:>9} {anchor:>22} {ratio:>7}"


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
    overrides = override_job_ids(ctx)
    pool = [r for r in passed if r.data.get("job_id") not in overrides]
    override_legs = [r for r in passed if r.data.get("job_id") in overrides]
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
                               f"<= {bound:.4g} s/step", "n/a" if step is None else f"{step / bound:.2f}"))

    # --- receipt anchors -------------------------------------------------------------------------------------------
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
        if not earlier:
            criteria.append(crit(f"{label}: job wall", "the first measurement of this model, shape, route and conditioning becomes its anchor",
                                 f"{w:.1f} s from job_started, end-to-end {wall_s(d):.1f} s (no earlier receipt)", True, r.filename))
            table.append(_line(fam, shape, mode, _wall_cell(d), "n/a" if step is None else f"{step:.2f} s", "first measurement", "1.00"))
        else:
            walls = [(job_s(e.data), e) for e in earlier]
            low = fam in LOWEST_OF_CLEAN
            a, ae = (min(walls, key=lambda x: x[0]) if low else walls[0])
            bar = a * SPEED_FACTOR_RECEIPT
            criteria.append(crit(f"{label}: job wall (from job_started)", f"<= {SPEED_FACTOR_RECEIPT:g} x {'the lower of the earlier clean measurements' if low else 'its earliest receipt'} {a:.1f} s job wall ({ae.filename}, end-to-end {wall_s(ae.data):.1f} s) = {bar:.1f} s",
                                 f"{w:.1f} s, ratio {w / a:.2f}; end-to-end {wall_s(d):.1f} s, dispatch_to_started {dispatch_s(d):.2f} s", w <= bar, r.filename))
            table.append(_line(fam, shape, mode, _wall_cell(d), "n/a" if step is None else f"{step:.2f} s", f"{a:.1f} s ({'lowest' if low else 'earliest'})", f"{w / a:.2f}"))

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
                table.append(_line(b["family"], _shape(r.data), "legacy", _wall_cell(r.data), "n/a", f"{warm:.2f} s (reference)", f"{w / warm:.2f}"))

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
            table.append(_line(str(key[0])[:22], f"{key[1]}x{key[2]}", "native", _wall_cell(g["native"].data), "n/a", f"legacy {l:.1f} s", f"{n / l:.2f}"))

    # --- override legs: listed, not counted ---------------------------------------------------------------------------------------
    for r in sorted(override_legs, key=lambda x: x.timestamp):
        prof = rget(r.data, "result.memory_profile")
        criteria.append(crit(f"{_family(r.data)} ({_shape(r.data)}, {_mode(r.data)}): override leg, not counted",
                             "a leg run under an owner override is no speed bar and no anchor (it is listed)",
                             f"job {r.data.get('job_id')} followed {overrides[r.data.get('job_id')]}; memory_profile {fmt(prof)}; job wall {fmt(job_s(r.data))} s, end-to-end {fmt(wall_s(r.data))} s",
                             True, r.filename))
        table.append(_line(_family(r.data), _shape(r.data), _mode(r.data), _wall_cell(r.data), "n/a", "override leg, not counted", "n/a"))

    # --- the pre-job recycle: a designed cost, reported beside the job it sat in front of, no bar (B19g) ---------------------------
    for r in sorted(pool, key=lambda x: x.timestamp):
        if recycled_prejob(r.data):
            c = dispatch_s(r.data)
            criteria.append(crit(f"{_family(r.data)} ({_shape(r.data)}, {_mode(r.data)}): pre-job recycle cost", "reported, no bar (Z-412, a designed cost)",
                                 f"{c:.2f} s (dispatch_to_started_s, worker_recycled_prejob 1)", True, r.filename,
                                 detail=f"pre-job recycle cost: {c:.2f} s (Z-412, a designed cost, no bar); the job's own wall {fmt(job_s(r.data))} s is what the rows above compare, end-to-end {fmt(wall_s(r.data))} s"))
            table.append(_line(_family(r.data), _shape(r.data), "recycle", f"{c:.1f} s", "n/a", "no bar (Z-412)", "n/a"))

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
    if table:
        head += "\n" + _line("family", "shape", "route", "wall", "per-step", "anchor", "ratio") + "\n" + "\n".join(table)
    return result(GATE, NAME, PRIORITY, criteria or [missing("G10", "receipts", "no counted PASS receipt to put in the table")], head)


# ---------------------------------------------------------------------------------------------------- fixtures
def _gen(fam, res, frames, steps, wall, last_step, mode="hybrid", stamp="2026-11-03T08:10:00Z", name=None, clips=None, **over):
    j = bf.job(f"w4_{fam}_{frames}", fam, "G3", frames=frames, res=res, steps=steps)
    steps_s = [last_step * 3, last_step * 2, last_step * 1.5] + [last_step] * max(0, steps - 3)
    return bf.gen(j, clips, stamp=stamp, wall=wall, steps_s=steps_s[:steps][:-1] + [last_step], mode=mode, name=name, **over)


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

    def override_leg(rc, c):
        # the 08:00 W4 shape: the override still ran under memory_profile 2 right after a settings PUT; its 33 s must not be a qwen bar
        rc["qwen_override"] = _gen("qwen21_turbo", "1024x1024", 1, 8, 95.0, 2.0, mode="legacy", stamp="2026-11-03T07:58:00Z",
                                   name="20261103-075800_w4_g9_override_still_pass.json", clips=c, job_id="zethus_job_39628381553")
        rc["put"] = bf.settings_put("zethus_job_39628381553")

    def override_leg_without_the_put(rc, c):
        override_leg(rc, c)
        rc["put"] = None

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
        base(name="green_a_leg_run_under_an_override_is_listed_and_not_counted", receipts=_world(clips, override_leg), expected_verdict="GREEN",
             expected_text=["override leg, not counted", "zethus_job_39628381553"],
             description="a 95 s qwen still that followed a settings PUT (followed_by_job_id): not a speed bar, listed by name"),
        base(name="red_the_same_leg_without_a_settings_put_is_a_measurement_and_is_slow", receipts=_world(clips, override_leg_without_the_put), expected_verdict="RED",
             forbidden_text=["override leg, not counted"], description="no settings-put receipt names that job, so its 95 s is read against the 30 s anchor"),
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
    ]


try:
    FIXTURES = _build()
except Exception as _exc:
    FIXTURES = []
    FIXTURE_ERROR = str(_exc)

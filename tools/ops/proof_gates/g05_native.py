"""G5. Native families, and the uncensored decision (plan section 3 G5, amended by B2, B8, B12, B19g and B19l).

Z-435: DeepSeek-Harness's draft (``Temp/worktrees/z423-gate-g5/.../gate_g5.py``, untracked) rebuilt on the landed framework. It
found legs by a ``manifest_job_id`` or a file-name token with a family-only fallback, built ``Criterion`` objects by hand, divided
by a wall that could be None, and ended with an unconditional GREEN "decision" row. This module reads fields:

  hybrid          ``ltx25_distilled``, ``h3_fl2va`` and ``h3_fasth3_omni`` at their frozen shorts (the manifest's
                  ``w4_ltx25_text``, ``w4_h3_text``, ``w4_fasth3_text``): the counted PASS receipt has ``result.execution_mode``
                  ``hybrid`` and was not run under an owner override
  h3-short        the converged step (the last denoise step) at most the baseline's ``tolerances.speed.converged_step_s_max``
  FastH3          the same, read from ``tools/baselines/h3_fasth3_omni_short.json`` (14.2958 s)
  ltx25-short     the job's wall (``end_to_end_s`` minus ``dispatch_to_started_s``, B19g) within 10 percent of W2's first
                  measurement of the same model, shape, route and conditioning (the earliest PASS receipt whose file name
                  carries the driver's ``_proof_w2_`` window label: a receipt holds no window field, and this is the one
                  place the pack reads a name, to pick the window the plan names); that wall then is the bound
  routes          ``backend/app/engine/ipc/native_routes.json``: ``ltx25_uncensored`` is ``e2e_verified`` with
                  ``max_stage2_tokens`` 6656 (B2: the ceiling and the promotion are one commit or neither)
  decision        ``ltx25_uncensored`` native against legacy on the shapes under the ceiling, same model and conditioning, both
                  PASS, both with a judged shared spill of 0.0 MB, no owner override, on the job's own wall (B2, B8):
                    832x480 x 17   the counted W4 native leg (``w4_unc_text``) against the lowest earlier legacy PASS
                    832x512 x 121  the lowest native PASS against the lowest legacy PASS (W2's pair: 78.48 s and 81.54 s)
                  native at or under legacy on each; a loss is a RED row and the route stays legacy
  first frame     ``w4_unc_img`` (a first-frame uncensored job) did not run native: the native route declares no first frame,
                  so it runs on the Python worker with the reason named (B12 item 2, Z-411)
  481 frames      printed as a reported row with no bar when a receipt exists: a 481-frame uncensored job runs legacy by design
                  and the native loss above 241 frames is Z-403, not a G5 failure (B2); it never turns the gate RED or NO RECEIPT

Only receipts taken with default settings count toward a promotion (plan G5, msg-210): a leg whose job followed a settings PUT
with a diagnostic override finds a cause and promotes nothing, so ``override_job_ids`` receipts are not read here.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import bridge_fixtures as bf
from . import bridge_support as bs
from .bridge_support import crit, missing, num, rget

GATE = "G5"
NAME = "Native families from that launch, and the uncensored decision"
PRIORITY = "P0"

SHORT_LEGS = (("w4_ltx25_text", "ltx25_distilled"), ("w4_h3_text", "h3_fl2va"), ("w4_fasth3_text", "h3_fasth3_omni"))
QUAL_ORDER = ("build_verified", "operator_verified", "graph_verified", "e2e_verified", "memory_verified", "performance_qualified", "production_enabled")
NATIVE_FAMILIES = ("ltx25_distilled", "ltx25_uncensored", "h3_fl2va", "h3_fasth3_omni")
UNC = "ltx25_uncensored"
CEILING = 6656
WALL_FACTOR = bs.SPEED_FACTOR_RECEIPT
W2_LABEL = "_proof_w2_"


# ---------------------------------------------------------------------------------------------------------------- readers

def _mode(d: dict) -> str | None:
    return rget(d, "result.execution_mode") or d.get("execution_mode")


def _pass(r) -> bool:
    return str(r.data.get("verdict")).upper() == "PASS" and "cancel" not in r.data


def _spill(d: dict):
    """The judged shared spill (AGENTS rule 4) of a receipt: the larger of the gateway's and the worker's ``peak_shared_spill_mb``
    (the receipt's ``vram`` block; the core's own peak is a raw counter, not the guard's reading). (None, None) when it has neither."""
    vals = [(num(rget(d, k)), k) for k in ("vram.peak_shared_spill_mb", "vram.worker_peak_shared_spill_mb")]
    vals = [v for v in vals if v[0] is not None]
    return max(vals) if vals else (None, None)


def _shape(d: dict) -> tuple:
    q = d.get("request") or {}
    return (q.get("resolution"), q.get("frames"))


def _clean(ctx, r, overrides) -> bool:
    return _pass(r) and r.data.get("job_id") not in overrides


def _text_only(d: dict) -> bool:
    return bs.receipt_conditioning(d) == bs.job_conditioning({})


def _leg(ctx, job: dict, overrides) -> tuple[list, list]:
    """(counted PASS receipts of a manifest job, counted receipts that are not usable: FAIL or an override leg)."""
    got = bs.match_leg(ctx, job["request"])
    good = [r for r in got if _clean(ctx, r, overrides)]
    return good, [r for r in got if r not in good]


def _pool(ctx, model: str, shape: tuple, mode: str, overrides, before: float | None = None) -> list:
    """Every PASS text-only generation receipt of one model, shape and route, default settings, with a job wall, written at or after
    the anchor floor (G10's: the proof windows' own runs from W1 on; the dev-era receipts before them are no decision evidence)."""
    floor = bs.anchor_floor(ctx)[0]
    out = []
    for r in bs.generation_receipts(ctx, counted=False):
        d = r.data
        if bs.receipt_family(d) != model or _shape(d) != shape or _mode(d) != mode:
            continue
        if not _clean(ctx, r, overrides) or not _text_only(d) or bs.job_s(d) is None:
            continue
        if (before is not None and r.timestamp >= before) or r.timestamp < floor:
            continue
        out.append(r)
    out.sort(key=lambda r: (bs.job_s(r.data), r.timestamp))
    return out


def _routes(ctx) -> tuple[dict | None, str]:
    p = Path(ctx.shared_root) / "backend" / "app" / "engine" / "ipc" / "native_routes.json"
    try:
        return json.loads(p.read_text(encoding="utf-8")), str(p)
    except Exception as e:
        return None, f"{p}: {type(e).__name__}"


def _route_entry(doc, family: str) -> dict | None:
    """native_routes.json is read by shape, not by position: the entry for ``family`` wherever the file keeps it."""
    def walk(x):
        if isinstance(x, dict):
            if x.get("family") == family or x.get("model_family") == family:
                return x
            if family in x and isinstance(x[family], dict):
                return x[family]
            for v in x.values():
                got = walk(v)
                if got is not None:
                    return got
        elif isinstance(x, list):
            for v in x:
                got = walk(v)
                if got is not None:
                    return got
        return None
    return walk(doc)


# ---------------------------------------------------------------------------------------------------------------- criteria

def _hybrid(job_id, family, r) -> object:
    m = _mode(r.data)
    return crit(f"{job_id}: native route ({family})", "result.execution_mode == hybrid", m, m == "hybrid", r.filename)


def _short_leg(ctx, jobs, overrides, job_id, family, base_by_family):
    out = []
    job = jobs.get(job_id)
    if job is None:
        return [missing(f"{job_id}: native leg", "the manifest job", "not in the W4 manifest (no manifest receipt)")]
    good, bad = _leg(ctx, job, overrides)
    if not good:
        why = "no counted PASS receipt"
        if bad:
            why = "counted receipts are not usable: " + "; ".join(f"{r.filename} (verdict {r.data.get('verdict')}, job {r.data.get('job_id')})" for r in bad[:3])
        return [missing(f"{job_id}: native leg ({family})", "execution_mode hybrid", why)]
    r = good[0]
    out.append(_hybrid(job_id, family, r))
    b = base_by_family.get(family)
    if family in ("h3_fl2va", "h3_fasth3_omni"):
        bar = num(rget(b or {}, "tolerances.speed.converged_step_s_max"))
        step = bs.converged_step_s(r.data)
        nm = f"{job_id}: converged step"
        if bar is None:
            out.append(missing(nm, "baseline converged_step_s_max", f"no frozen baseline for {family} under tools/baselines"))
        elif step is None:
            out.append(missing(nm, f"at most {bar:g} s", f"{r.filename} carries no denoise step times"))
        else:
            out.append(crit(nm, f"at most {bar:g} s", f"{step:.4f} s", step <= bar, r.filename))
    return out


def _ltx_wall(ctx, jobs, overrides):
    """ltx25-short wall within 10 percent of W2's first measurement, read like for like (G10's warmth rule, Argon 08:36/08:39): the
    anchor is the earliest W2 receipt of the leg's OWN class (cold against cold); a class with no W2 receipt is its first measurement
    (GREEN, named); a WARM leg must also be within 10 percent of the lowest W2 COLD receipt. W2's very first receipt is named in the
    detail whatever its class."""
    nm = "w4_ltx25_text: job wall against W2's first measurement"
    bar0 = "within 10 percent of W2's first measurement"
    job = jobs.get("w4_ltx25_text")
    if job is None:
        return [missing(nm, bar0, "not in the W4 manifest")]
    good, _ = _leg(ctx, job, overrides)
    if not good:
        return [missing(nm, bar0, "no counted PASS receipt of the leg")]
    r = good[0]
    mine = bs.job_s(r.data)
    cls = bs.warmth(r.data)[0]
    w2 = [e for e in bs.earlier_measurements(ctx, r.data, r.timestamp) if W2_LABEL in e.filename and e.data.get("job_id") not in overrides]
    if not w2:
        return [missing(nm, bar0, f"no earlier PASS receipt of this model, shape, route and conditioning carries the window label {W2_LABEL}")]
    val = None if mine is None else f"{mine:.2f} s (end to end {bs.wall_s(r.data):.2f} s, class {cls})"
    first = w2[0]
    ref = f"W2's very first: {first.filename}, {bs.job_s(first.data):.2f} s, {bs.warmth(first.data)[0]}"
    same = [e for e in w2 if cls is None or bs.warmth(e.data)[0] == cls]
    rows = []
    if not same:
        rows.append(crit(nm, f"first measurement of class {cls} (no W2 receipt of that class; {ref})", val, True if mine is not None else None, r.filename))
    else:
        a = same[0]
        anchor = bs.job_s(a.data)
        bar = anchor * WALL_FACTOR
        rows.append(crit(nm, f"at most {bar:.2f} s (1.10 x {anchor:.2f} s, the earliest W2 {cls} receipt {a.filename}; job wall, B19g)", val,
                         None if mine is None else mine <= bar, r.filename, ref))
    if cls == "warm":
        cold = [e for e in w2 if bs.warmth(e.data)[0] == "cold"]
        if cold:
            low = min(cold, key=lambda e: bs.job_s(e.data))
            bar = bs.job_s(low.data) * WALL_FACTOR
            rows.append(crit(nm + " (warm leg against the lowest W2 cold anchor)", f"at most {bar:.2f} s (1.10 x {bs.job_s(low.data):.2f} s, {low.filename})",
                             val, None if mine is None else mine <= bar, r.filename))
    return rows


def _qualified(e: dict) -> bool:
    q = e.get("qualification")
    return q in QUAL_ORDER and QUAL_ORDER.index(q) >= QUAL_ORDER.index("e2e_verified")


def _routes_rows(ctx) -> list:
    nm = "native_routes.json: ltx25_uncensored promotion"
    bar = f"qualification at least e2e_verified, mode hybrid, max_stage2_tokens {CEILING}"
    doc, where = _routes(ctx)
    if doc is None:
        return [missing(nm, bar, f"could not read {where}")]
    rows = []
    e = _route_entry(doc, UNC)
    if e is None:
        rows.append(crit(nm, bar, "no ltx25_uncensored entry (it stays legacy)", False, where))
    else:
        ok = _qualified(e) and e.get("mode") == "hybrid" and e.get("max_stage2_tokens") == CEILING
        rows.append(crit(nm, bar, f"{e.get('qualification')}, {e.get('mode')}, max_stage2_tokens {e.get('max_stage2_tokens')}", ok, where))
    others = {}
    for fam in NATIVE_FAMILIES:
        if fam != UNC:
            x = _route_entry(doc, fam)
            others[fam] = x is not None and _qualified(x) and x.get("mode") == "hybrid"
    rows.append(crit("native_routes.json: the three native families routed", "ltx25_distilled, h3_fl2va, h3_fasth3_omni: hybrid at e2e_verified or better",
                     ", ".join(f"{k} {'ok' if v else 'missing'}" for k, v in others.items()), all(others.values()), where))
    return rows


def _pair(label, native, legacy):
    """native and legacy are PASS receipts (or None)."""
    nm = f"uncensored {label}: native against legacy"
    bar = "native job wall at or under legacy's, both spill 0.0 MB"
    if native is None or legacy is None:
        which = " and ".join(w for w, v in (("native", native), ("legacy", legacy)) if v is None)
        return missing(nm, bar, f"no default-settings PASS receipt of the {which} route at this shape")
    nj, lj = bs.job_s(native.data), bs.job_s(legacy.data)
    ns, _ = _spill(native.data)
    ls, _ = _spill(legacy.data)
    spill_ok = ns is not None and ls is not None and ns <= 0.0 and ls <= 0.0
    val = f"native {nj:.2f} s ({native.filename}), legacy {lj:.2f} s ({legacy.filename}), spill {ns} / {ls} MB"
    return crit(nm, bar, val, nj <= lj and spill_ok, native.filename)


def _unc_rows(ctx, jobs, overrides):
    rows = []
    text = jobs.get("w4_unc_text")
    # 832x480 x 17: the counted W4 leg against the lowest earlier legacy receipt
    nat17 = None
    if text is not None:
        good, _ = _leg(ctx, text, overrides)
        nat17 = good[0] if good else None
        if nat17 is not None:
            rows.append(crit("w4_unc_text: native route (ltx25_uncensored, under the ceiling)", "result.execution_mode == hybrid",
                             _mode(nat17.data), _mode(nat17.data) == "hybrid", nat17.filename))
        else:
            rows.append(missing("w4_unc_text: native route (ltx25_uncensored, under the ceiling)", "result.execution_mode == hybrid",
                                "no counted PASS receipt of the leg"))
    else:
        rows.append(missing("w4_unc_text: native route (ltx25_uncensored, under the ceiling)", "the manifest job", "not in the W4 manifest"))
    shape17 = (f"832x480", 17)
    leg17 = _pool(ctx, UNC, shape17, "legacy", overrides)
    rows.append(_pair("832x480 x 17", nat17, leg17[0] if leg17 else None))
    # 832x512 x 121: W2's pair, the lowest clean measurement of each route (B8 items 1 and 3)
    shape121 = ("832x512", 121)
    n121, l121 = _pool(ctx, UNC, shape121, "hybrid", overrides), _pool(ctx, UNC, shape121, "legacy", overrides)
    rows.append(_pair("832x512 x 121", n121[0] if n121 else None, l121[0] if l121 else None))
    return rows


def _first_frame_row(ctx, jobs, overrides):
    nm = "w4_unc_img: a first-frame uncensored job did not run native"
    bar = "execution_mode is not hybrid (Z-411: the route declares no first frame)"
    job = jobs.get("w4_unc_img")
    if job is None:
        return missing(nm, bar, "not in the W4 manifest")
    good, bad = _leg(ctx, job, overrides)
    if not good:
        return missing(nm, bar, "no counted PASS receipt of the leg")
    m = _mode(good[0].data)
    return crit(nm, bar, m, m is not None and m != "hybrid", good[0].filename)


def _reported_481(ctx, overrides) -> list:
    """No bar: a 481-frame uncensored receipt, if any, is a row of what ran (B2: legacy by design, the native loss is Z-403)."""
    for r in ctx.w4_receipts():
        d = r.data
        q = d.get("request") or {}
        if bs.receipt_family(d) != UNC or q.get("frames") != 481 or not _pass(r) or not _text_only(d):
            continue
        j = bs.job_s(d)
        return [crit("uncensored 832x512 x 481 (reported, no bar: B2, Z-403)", "none; legacy by design above the ceiling",
                     f"{_mode(d)}, job wall {j:.2f} s" if j is not None else str(_mode(d)), True, r.filename)]
    return []


# ---------------------------------------------------------------------------------------------------------------- judge

def judge(ctx) -> dict:
    man = bs.load_manifest(ctx)
    if not man:
        return bs.result(GATE, NAME, PRIORITY, [missing("the W4 manifest", "zethus.proof-manifest/1", "no manifest receipt")], "no manifest")
    jobs = {j.get("id"): j for j in man.get("jobs", []) if isinstance(j, dict)}
    overrides = bs.override_job_ids(ctx)
    base_by_family = {b.get("family"): b for b in bs.baselines(ctx)}
    criteria = []
    for job_id, family in SHORT_LEGS:
        criteria += _short_leg(ctx, jobs, overrides, job_id, family, base_by_family)
    criteria += _ltx_wall(ctx, jobs, overrides)
    criteria += _routes_rows(ctx)
    criteria += _unc_rows(ctx, jobs, overrides)
    criteria.append(_first_frame_row(ctx, jobs, overrides))
    criteria += _reported_481(ctx, overrides)
    reds = [c for c in criteria if c.verdict == bs.RED]
    head = (f"{len(criteria)} criteria read from the counted receipts, the baselines and native_routes.json; "
            f"the uncensored decision is read per shape: a native loss is a row and the route stays legacy")
    if reds:
        head += f"; {len(reds)} red"
    return bs.result(GATE, NAME, PRIORITY, criteria, head)



# ---------------------------------------------------------------------------------------------------------------- fixtures
def _jobs():
    return [bf.job("w4_ltx25_text", "ltx25_distilled", "G5", frames=17, res="640x384", steps=8),
            bf.job("w4_h3_text", "h3_fl2va", "G5", frames=22, res="832x480", steps=8),
            bf.job("w4_fasth3_text", "h3_fasth3_omni", "G5", frames=175, res="832x480", steps=8),
            bf.job("w4_unc_text", UNC, "G5", frames=17, res="832x480", steps=8),
            bf.job("w4_unc_img", UNC, "G5", frames=17, res="832x480", steps=8, image=True)]


def _world(clips, mutate=None):
    """The passing world: the three shorts hybrid inside their bars, W2's first ltx25 measurement 70.0 s, the W4 leg 72.0 s, the
    uncensored native legs under legacy at 832x480 x 17 (W4 61.4 s against W2's 66.0 s) and at 832x512 x 121 (78.48 s against 81.54 s,
    the real W2 pair), a first-frame uncensored job on the legacy route."""
    jobs = _jobs()
    J = {j["id"]: j for j in jobs}
    pair480 = bf.job("w2g5b", UNC, "G5", frames=17, res="832x480", steps=8)
    pair121 = bf.job("w2g5", UNC, "G5", frames=121, res="832x512", steps=8)
    h3 = [20.0, 6.0, 5.0, 5.0, 4.0, 4.0, 4.0, 3.9]
    fast = [30.0, 15.0, 14.5, 14.2, 14.1, 14.0, 14.0, 13.9]
    rc = {
        "ltx_w2": bf.gen(J["w4_ltx25_text"], clips, stamp="2026-11-03T04:47:39Z", name="20261103-044739_proof_w2_w2_ltx25_text_pass.json", wall=70.0),
        "ltx": bf.gen(J["w4_ltx25_text"], clips, stamp="2026-11-03T08:00:01Z", name="20261103-080001_proof_w4_w4_ltx25_text_pass.json", wall=72.0),
        "h3": bf.gen(J["w4_h3_text"], clips, stamp="2026-11-03T08:05:00Z", name="20261103-080500_proof_w4_w4_h3_text_pass.json", steps_s=h3),
        "fast": bf.gen(J["w4_fasth3_text"], clips, stamp="2026-11-03T08:12:00Z", name="20261103-081200_proof_w4_w4_fasth3_text_pass.json", steps_s=fast),
        "unc": bf.gen(J["w4_unc_text"], clips, stamp="2026-11-03T08:21:38Z", name="20261103-082138_proof_w4_w4_unc_text_pass.json", wall=61.4),
        "img": bf.gen(J["w4_unc_img"], clips, stamp="2026-11-03T08:22:42Z", name="20261103-082242_proof_w4_w4_unc_img_pass.json", wall=70.0,
                      mode="legacy"),
        "l480": bf.gen(pair480, clips, stamp="2026-11-03T04:30:09Z", name="20261103-043009_w2g5b_g5_l17_480_pass.json", wall=66.0, mode="legacy"),
        "n121": bf.gen(pair121, clips, stamp="2026-11-03T04:24:31Z", name="20261103-042431_w2g5_g5_n121_pass.json", wall=78.48, mode="hybrid"),
        "l121": bf.gen(pair121, clips, stamp="2026-11-03T04:26:25Z", name="20261103-042625_w2g5_g5_l121_pass.json", wall=81.54, mode="legacy"),
    }
    if mutate:
        mutate(jobs, rc, clips)
    return [bf.manifest(jobs)] + [v for v in rc.values() if v is not None]


def _build():
    clips = bf._clips()
    base = lambda **kw: dict(since=bf.FREEZE, **kw)

    def steps(key, vals):
        def m(jobs, rc, c):
            rc[key]["data"]["timing"]["denoise_step_times_s"] = vals
            rc[key]["data"]["timing"]["step_times_s"] = vals
        return m

    def mode(key, v):
        def m(jobs, rc, c):
            rc[key]["data"]["execution_mode"] = v
            rc[key]["data"]["result"]["execution_mode"] = v
        return m

    def wall(key, v):
        def m(jobs, rc, c):
            rc[key]["data"]["timing"]["end_to_end_s"] = v
        return m

    def spill(key, v):
        def m(jobs, rc, c):
            rc[key]["data"]["vram"]["peak_shared_spill_mb"] = v
        return m

    def fail(key):
        def m(jobs, rc, c):
            d = rc[key]["data"]
            d["outcome"], d["verdict"], d["error"] = "job_failed", "FAIL", "cancelled"
        return m

    def stale(key):
        def m(jobs, rc, c):
            rc[key]["data"]["created"] = bf.BEFORE
        return m

    def drop(key):
        def m(jobs, rc, c):
            rc[key] = None
        return m

    def plus_481(jobs, rc, c):
        j = bf.job("unc_481", UNC, "G6", frames=481, res="832x512", steps=8)
        rc["u481"] = bf.gen(j, c, stamp="2026-11-03T09:00:00Z", name="20261103-090000_proof_w4_w4_unc_481_pass.json", wall=400.0, mode="legacy")

    def override(key):
        def m(jobs, rc, c):
            rc["ovr"] = {"filename": "20261103-082100_w4_settings_put.json", "data": {
                "receipt": "zethus.settings-put/1", "created": "2026-11-03T08:21:00Z", "followed_by_job_id": rc[key]["data"]["job_id"],
                "request": {"body": {"memory_profile": 2}}, "response": {"status": 200}}}
        return m

    COLD = [30.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0]

    def cold_leg(jobs, rc, c):
        steps("ltx", COLD)(jobs, rc, c)
        rc["ltx"]["data"]["timing"]["end_to_end_s"] = 140.0       # far over 1.1 x the warm W2 anchor: a cold leg is never held to it

    def warm_leg_over_cold_anchor(jobs, rc, c):
        steps("ltx_w2c", COLD)(jobs, rc, c)

    def add_cold_w2(jobs, rc, c):
        rc["ltx_w2c"] = bf.gen(jobs[0], c, stamp="2026-11-03T04:55:44Z", name="20261103-045544_proof_w2_w2_ltx25_text_pass.json", wall=60.0, steps_s=COLD)

    def cold_anchor_only(jobs, rc, c):
        add_cold_w2(jobs, rc, c)

    return [
        base(name="green_cold_leg_with_only_a_warm_w2_anchor_is_the_first_measurement_of_its_class", receipts=_world(clips, cold_leg),
             expected_verdict="GREEN", expected_text=["first measurement of class cold"], forbidden_text=["at most 77.00 s"],
             description="the leg reads cold (30 s first step) against a warm W2 receipt: first measurement, never RED"),
        base(name="red_warm_leg_over_1_1x_the_lowest_w2_cold_anchor", receipts=_world(clips, cold_anchor_only), expected_verdict="RED",
             expected_text=["warm leg against the lowest W2 cold anchor", "at most 66.00 s"],
             description="warm 72.0 s inside 1.1 x the warm W2's 70.0 s, but over 1.1 x the W2 cold leg's 60.0 s"),
        base(name="green_every_native_row_inside_its_bar", receipts=_world(clips), expected_verdict="GREEN",
             expected_text=["832x512 x 121", "78.48", "81.54", "1.10 x 70.00 s"],
             description="h3 and FastH3 hybrid at their converged-step bars, ltx25 72.0 s against 1.1 x 70.0, the uncensored native at or under legacy at 480x17 and 512x121"),
        base(name="red_h3_converged_step_over_7_47", receipts=_world(clips, steps("h3", [20.0, 6.0, 5.0, 5.0, 4.0, 8.0, 7.6, 7.9])), expected_verdict="RED",
             expected_text=["w4_h3_text: converged step", "7.9"], description="the last denoise step 7.9 s against 7.47"),
        base(name="red_fasth3_converged_step_over_14_2958", receipts=_world(clips, steps("fast", [30.0, 15.0, 14.5, 14.2, 14.1, 14.0, 14.0, 15.1])),
             expected_verdict="RED", expected_text=["w4_fasth3_text: converged step"], description="15.1 s against 14.2958"),
        base(name="red_h3_ran_on_the_legacy_route", receipts=_world(clips, mode("h3", "legacy")), expected_verdict="RED",
             expected_text=["w4_h3_text: native route"], description="execution_mode legacy"),
        base(name="red_ltx25_wall_over_1_1x_the_w2_first_measurement", receipts=_world(clips, wall("ltx", 80.0)), expected_verdict="RED",
             expected_text=["W2's first measurement"], description="80.0 s against 77.00"),
        base(name="red_uncensored_native_loses_at_832x512x121", receipts=_world(clips, wall("n121", 90.0)), expected_verdict="RED",
             expected_text=["832x512 x 121"], description="native 90.0 s against legacy 81.54 s: the route stays legacy"),
        base(name="red_uncensored_native_loses_at_832x480x17", receipts=_world(clips, wall("l480", 55.0)), expected_verdict="RED",
             expected_text=["832x480 x 17"], description="native 61.4 s against legacy 55.0 s"),
        base(name="red_uncensored_native_pair_spilled", receipts=_world(clips, spill("n121", 120.0)), expected_verdict="RED",
             expected_text=["spill 120.0"], description="native faster but its judged spill is not 0.0 MB"),
        base(name="red_first_frame_uncensored_job_ran_native", receipts=_world(clips, mode("img", "hybrid")), expected_verdict="RED",
             expected_text=["did not run native"], description="the native route declares no first frame (Z-411)"),
        base(name="green_a_481_frame_native_loss_is_reported_not_failed", receipts=_world(clips, plus_481), expected_verdict="GREEN",
             expected_text=["x 481", "legacy by design"], description="B2: the 481-frame uncensored job runs legacy and has no bar"),
        base(name="no_receipt_nothing_but_the_manifest", receipts=[bf.manifest(_jobs())], expected_verdict="NO RECEIPT",
             description="the W4 receipts are absent"),
        base(name="no_receipt_h3_leg_is_a_fail_under_a_passing_name", receipts=_world(clips, fail("h3")), expected_verdict="NO RECEIPT",
             expected_text=["w4_h3_text"], description="a FAIL receipt supports nothing"),
        base(name="no_receipt_uncensored_leg_older_than_the_freeze", receipts=_world(clips, stale("unc")), expected_verdict="NO RECEIPT",
             expected_text=["w4_unc_text"], description="written before the freeze"),
        base(name="no_receipt_no_w2_first_measurement_of_ltx25", receipts=_world(clips, drop("ltx_w2")), expected_verdict="NO RECEIPT",
             expected_text=["W2's first measurement"], description="no earlier receipt with the W2 window label"),
        base(name="no_receipt_uncensored_leg_ran_under_an_override", receipts=_world(clips, override("unc")), expected_verdict="NO RECEIPT",
             expected_text=["w4_unc_text"], description="a leg whose job followed a settings PUT counts toward no promotion"),
    ]


try:
    FIXTURES = _build()
except Exception as _exc:
    FIXTURES = []
    FIXTURE_ERROR = str(_exc)

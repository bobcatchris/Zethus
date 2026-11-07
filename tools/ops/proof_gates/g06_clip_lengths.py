"""G6. The owner's clip lengths, the long clips, the limits (plan section 3; amended by B15 item 1 and 3, B16 item 2).

Reads the W4 manifest's G6 jobs (the long legs the runner was told to run), matches each to a counted generation receipt
by its fields, and judges the G3 conditions on it plus the leg's own bars:

  wall           the manifest's own bar for the leg (``pass_wall_s_at_most``: 700 s for the 721-frame clip, the smoke's
                 641.68 s plus 10 percent), read from the manifest, not typed here
  seams          the seam score of the finished clip inside the Z-319 gate, for the legs the seam plan
                 (Temp/proof/w4_seam_plan.json) says tile; the score comes from DeepSeek's seam tool, never from here
  decode tiling  B15 item 1: named in the receipt if the core logged it; when it did not, the verdict names that gap
                 (reported, no bar)
  limits         the saved GET /api/v1/limits for the long family at the long size names a source (core or measured) and
                 a frame ceiling at least the longest clip the family was asked for

B16 item 2 withdrew the refusal clause: the gateway enforces no ceiling, so the over-ceiling request is not a bar.
A core guard over tick on a PASS receipt is printed as a count and a maximum (B15 item 3).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .bridge_support import (CENSUS_SCHEMA, NR, RED, GREEN, check_generation, crit, fmt, load_manifest, match_leg, missing,
                             num, receipt_family, result, rget, wall_s)
from . import bridge_fixtures as bf

GATE = "G06"
NAME = "The owner's clip lengths, the long clips, the limits"
PRIORITY = "P1"

LIMIT_SOURCES = ("core", "measured")
SEAM_PLAN_SCHEMA = "zethus.seam-plan/1"


def _has_gate(job: dict, gate: str) -> bool:
    return gate in re.split(r"[/, ]+", str(job.get("gate", "")))


def _no_seam(entry) -> bool:
    """B19 item 2: the plan says ``none`` where the chooser decided nothing tiles and ``not computed`` for every family it
    does not govern (legacy, FastH3); neither has a seam to score. The axis of a tiled leg is ``tiles.axis``."""
    seams = str(entry.get("seams", "none")).strip().lower()
    return seams in ("none", "") or seams.startswith("not computed")


def _seam_plan(ctx) -> dict | None:
    for r in ctx.receipts:
        if r.schema == SEAM_PLAN_SCHEMA:
            return r.data.get("legs") or {}
    try:
        return json.loads((Path(ctx.shared_root) / "Temp" / "proof" / "w4_seam_plan.json").read_text(encoding="utf-8"))
    except Exception:
        return None


SCAN_FROM_FRAMES = 121          # B19 item 2: every clip of at least 121 frames on any route also gets the whole-clip scan
HALO_SCHEMA = "zethus.halo-probe/1"
_HALO_RE = re.compile(r"\[halo_probe\]\s+(?P<leg>\w+)\s+(?P<size>\d+x\d+)\s+(?P<case>[\w ]+?):.*?rel_l2\s+(?P<val>[0-9.eE+-]+)\s+"
                      r"\((?P<kind>rule <=|control, must be >=)\s*(?P<bar>[0-9.eE+-]+)\)")


def _seam_tool():
    """DeepSeek's seam_score (Z-319, tools/ops/seam_score.py): score_temporal / score / whole_clip_scan / judge / calibrate."""
    try:
        import importlib.util
        path = Path(__file__).resolve().parents[1] / "seam_score.py"
        spec = importlib.util.spec_from_file_location("zethus_seam_score", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod, ""
    except Exception as exc:
        return None, f"tools/ops/seam_score.py is not importable here ({exc.__class__.__name__}: {exc})"


def _deltas(tool, frames):
    """Consecutive frame-to-frame mean absolute change, the tool's own measure (``_frame_delta``), through numpy when present."""
    try:
        import numpy as np
        arr = [np.frombuffer(f, dtype=np.uint8).astype(np.int16) for f in frames]
        return [float(np.abs(arr[i] - arr[i + 1]).mean()) for i in range(len(arr) - 1)]
    except ImportError:
        return [tool._frame_delta(frames[i], frames[i + 1]) for i in range(len(frames) - 1)]


def _pop_criterion(tool, frames, locs, margin, ratio_bar, interior_p99, label, receipt):
    """Argon 07:53: for a TILED leg the largest frame-to-frame change outside the planned seam windows must not exceed the gate
    times the interior p99; a plan whose seam locations are wrong would otherwise score GREEN while a pop sits elsewhere."""
    deltas = _deltas(tool, frames)
    outside = [(d, i) for i, d in enumerate(deltas) if not any(abs(i - s_) <= margin for s_ in locs)]
    if not outside or not interior_p99:
        return missing(f"{label}: no unplanned pop", "the largest change outside the planned seam windows",
                       "the clip has no frames outside the planned windows, or the interior p99 is zero")
    d, i = max(outside)
    ratio = d / interior_p99
    return crit(f"{label}: no unplanned pop outside the planned seam windows", f"largest change <= {fmt(ratio_bar)} x the interior p99 {fmt(interior_p99)} outside frames +-{margin} of {locs}",
                f"{d:.4g} at frames {i}-{i + 1}, ratio {ratio:.2f}", ratio <= ratio_bar, receipt,
                detail="" if ratio <= ratio_bar else f"a pop at frames {i}-{i + 1}, away from every planned seam: either the clip has a defect there or the plan's seam locations are wrong")


def _seam_criteria(ctx, r, job, label):
    """B19 items 2 and 9: the plan's axis and seam locations drive the seam tool on the finished clip; a clip of at least
    121 frames also gets the whole-clip scan (reported). Nothing here is typed: axis, locations and the 2.0 gate come
    from the plan and the tool."""
    plan = _seam_plan(ctx)
    if plan is None:
        return [missing(f"{label}: seam score", "the seam plan (Temp/proof/w4_seam_plan.json) names this leg's seams",
                        "the seam plan is not readable")]
    entry = plan.get(job["id"])
    if entry is None:
        return [missing(f"{label}: seam score", "the seam plan has an entry for this leg", f"{job['id']} is not in the seam plan")]
    frames_asked = int(job["request"].get("frames") or 0)
    tiled = not _no_seam(entry)
    if not tiled and frames_asked < SCAN_FROM_FRAMES:
        return []                                      # nothing tiles and the clip is short: no seam, no scan
    out = rget(r.data, "result.output_file")
    if not out or not Path(out).is_file():
        return [missing(f"{label}: seam score", "the seam tool's verdict on the finished clip", f"{r.filename}: result.output_file {fmt(out)} is not on disk")]
    tool, why = _seam_tool()
    if tool is None:
        return [missing(f"{label}: seam score", "inside the Z-319 gate (the seam tool's verdict)", why)]
    try:
        frames, w, h = tool.read_video(Path(out))
    except Exception as exc:
        return [missing(f"{label}: seam score", "the clip decodes for the seam tool", f"read_video raised {exc.__class__.__name__}: {exc}")]
    cs = []
    if tiled:
        tiles = entry.get("tiles")
        axis = tiles.get("axis") if isinstance(tiles, dict) else None
        locs = entry.get("seam_locations")
        if axis not in ("frames", "width") or not isinstance(locs, list) or not locs:
            cs.append(missing(f"{label}: seam score", "the plan's tiles.axis (frames or width) and seam_locations",
                              f"the plan's axis is {fmt(axis)} and its seam_locations {fmt(locs)}; the tool scores frames and columns, so this leg cannot be scored"))
        else:
            thr = tool.calibrate()
            res = tool.judge(tool.score_temporal(frames, w, h, locs) if axis == "frames" else tool.score(frames, w, h, locs), thr)
            v = str(res.get("verdict", "")).upper()
            rows = res.get("seams") or []
            where = "; ".join(f"{('frame' if 'frame' in x else 'column')} {x.get('frame', x.get('column'))}: across {x.get('across')} / p99 {x.get('interior_p99')} = {x.get('ratio')}"
                              for x in rows)
            if v not in ("GREEN", "RED"):
                cs.append(missing(f"{label}: seam score on {axis}", "inside the Z-319 gate", f"the seam tool answered {fmt(res.get('verdict'))} for the plan's locations {locs} on a {len(frames)}-frame clip"))
            else:
                cs.append(crit(f"{label}: seam score on {axis} at {locs}", f"below the Z-319 gate {fmt(thr)} (the worst seam's change over the interior p99)",
                               fmt(res.get("score")), v == "GREEN", r.filename, detail=where))
                if axis == "frames":
                    p99 = max((num(x.get("interior_p99")) or 0.0 for x in rows), default=0.0)
                    cs.append(_pop_criterion(tool, frames, locs, getattr(tool, "FRAME_INTERIOR_MARGIN", 4), thr, p99, label, r.filename))
    if frames_asked >= SCAN_FROM_FRAMES:
        sc = tool.whole_clip_scan(frames)
        cs.append(crit(f"{label}: whole-clip scan (reported, B19 item 2)", "the largest frame-to-frame change anywhere, and where; no bar of its own",
                       f"{fmt(sc.get('max_delta'))} at frames {sc.get('max_frame')}-{(sc.get('max_frame') or 0) + 1} (mean {fmt(sc.get('mean_delta'))} over {sc.get('total_deltas')} steps)",
                       True, r.filename))
    return cs


def _halo_criteria(ctx):
    """B19a 9: the core's halo probe is exactness evidence. A receipt written at or after --since counts (rule per line, from the
    receipt); an older one is printed as prior evidence, not counted."""
    probes = sorted((r for r in ctx.receipts if r.schema == HALO_SCHEMA), key=lambda x: x.timestamp)
    if not probes:
        return [missing("halo probe: tiled decode against whole decode", "a zethus.halo-probe/1 receipt (the core's exactness evidence)",
                        "no halo-probe receipt is on file")]
    counted = [r for r in probes if r.after_since]
    pick = (counted or probes)[-1]
    rows = []
    for ln in pick.data.get("probe_lines") or []:
        m = _HALO_RE.search(str(ln))
        if m:
            rows.append((m.group("leg"), m.group("size"), m.group("case").strip(), float(m.group("val")), m.group("kind"), float(m.group("bar"))))
    if not rows:
        return [missing("halo probe: tiled decode against whole decode", "rel_l2 lines with their rule in the receipt's probe_lines",
                        f"{pick.filename} has no parsable rel_l2 line")]
    if not counted:
        figs = "; ".join(f"{leg} {size} {case} rel_l2 {val:.3e} ({'rule <=' if kind.startswith('rule') else 'control >='} {bar:.1e})" for leg, size, case, val, kind, bar in rows)
        return [crit("halo probe: tiled decode against whole decode (reported)", "a halo-probe receipt written at or after --since counts; an older one does not",
                     "prior evidence, not counted", True, pick.filename, detail=f"{pick.filename} is from {pick.data.get('created')}: {figs}")]
    cs = []
    for leg, size, case, val, kind, bar in rows:
        rule = kind.startswith("rule")
        cs.append(crit(f"halo probe {leg} {size} {case}: rel_l2", f"{'<=' if rule else '>='} {bar:.1e} ({'the rule' if rule else 'the no-halo control must be worse'})",
                       f"{val:.3e}", (val <= bar) if rule else (val >= bar), pick.filename))
    cs.append(crit("halo probe: verdict", "the probe's own verdict PASS, every leg asked for was run", fmt(pick.data.get("verdict")),
                   str(pick.data.get("verdict", "")).upper() == "PASS" and (pick.data.get("legs_check") or {}).get("verdict", "ok") == "ok", pick.filename))
    return cs


def _tiling_criterion(r, job, label, plan_entry):
    if not isinstance(plan_entry, dict) or _no_seam(plan_entry):
        return None
    named = rget(r.data, "result.decode_tiling") or r.data.get("decode_tiling")
    tiles = plan_entry.get("tiles")
    planned = (f"{tiles.get('count')} tiles on {tiles.get('axis')}, seams {plan_entry.get('seams')}" if isinstance(tiles, dict)
               else f"seams {plan_entry.get('seams')}")
    return crit(f"{label}: decode tiling named (reported, B15 item 1)", "named in the receipt when the core logged it; otherwise the gap is named",
                fmt(named) if named else "not named in the receipt (a gap, named here)", True, r.filename,
                detail=f"the plan's chooser: {planned}" + ("" if named else "; the core did not log the tiling it chose, so the receipt cannot say how the clip was decoded"))


def _limits(ctx, jobs):
    """Counted census-style receipts that saved GET /api/v1/limits: yield (receipt, body)."""
    for r in ctx.w4_receipts():
        if r.schema != CENSUS_SCHEMA:
            continue
        for key, resp in (r.data.get("responses") or {}).items():
            if str(key).startswith("/api/v1/limits") and isinstance(resp, dict) and isinstance(resp.get("body"), dict):
                yield r, resp["body"]


BANK_FAMILIES = ("ltx25_distilled",)      # config.NATIVE_BANK_FAMILIES (a judge imports nothing from backend/)


def _bank_row(r, label, family):
    """Z-486 B: a long leg of a bank family counts only with the bank the engine planned itself (`result.bank_plan.rule == "geometry"`). A bank pinned by
    ZETHUS_NATIVE_RESIDENT_BUDGET_MB (`rule "flat"`, why "... is set": A1g, 9 blocks at 3,332 MB) is a diagnostic reading, not the G6 proof (owner, Z-478)."""
    name = f"{label}: the bank is the engine's own plan, not pinned by the environment"
    bar = "result.bank_plan.rule == 'geometry' (Z-478 live-desktop rule); a pinned bank is a diagnostic"
    if family not in BANK_FAMILIES:
        return crit(name, "not a bank family: no bank plan to read", f"{family} carries no bank", True, r.filename)
    plan = rget(r.data, "result.bank_plan")
    if not isinstance(plan, dict):
        return crit(name, bar, None, None, r.filename, detail="result.bank_plan is absent: a core older than Z-478, or a receipt that did not keep it")
    if plan.get("rule") == "flat" and "is set" in str(plan.get("why", "")):
        return crit(name, bar, f"pinned: rule flat, {plan.get('budget_mb')} MB, {plan.get('why')}", False, r.filename,
                    detail="the bank was pinned by the environment: a diagnostic reading, G6 needs the unpinned re-proof")
    if plan.get("rule") == "geometry":
        return crit(name, bar, f"geometry: {plan.get('blocks')} blocks, budget {plan.get('budget_mb')} MB, cap {plan.get('cap_mb')} MB, desktop {plan.get('desktop_mb')} MB",
                    True, r.filename)
    return crit(name, bar, None, None, r.filename, detail=f"result.bank_plan.rule is {plan.get('rule')!r}: not a rule this judge knows")


def judge(ctx):
    criteria = []
    manifest = load_manifest(ctx)
    if manifest is None:
        return result(GATE, NAME, PRIORITY, [missing("manifest: the planned G6 legs", "the W4 manifest (Temp/gpu_manifests/proof_w4.json)",
                                                   "the manifest is not readable")], "no manifest")
    jobs = [j for j in manifest.get("jobs", []) if _has_gate(j, "G6")]
    plan = _seam_plan(ctx) or {}
    over_ticks, worst, got = 0, 0.0, 0
    for j in sorted(jobs, key=lambda x: x["id"]):
        label = f"{j.get('family')} ({j['id']}, {j['request'].get('frames')} frames)"
        rs = match_leg(ctx, j["request"])
        if not rs:
            criteria.append(missing(f"{label}: W4 receipt", "a generation receipt at or after the freeze for this leg",
                                    f"no counted receipt carries model {j['request'].get('model_id')}, {j['request'].get('frames')} frames, "
                                    f"{j['request'].get('resolution')} (tier {j.get('tier', 1)})"))
            continue
        r = rs[-1]
        got += 1
        criteria.extend(check_generation(ctx, r, label, receipt_family(r.data, j)))
        criteria.append(_bank_row(r, label, receipt_family(r.data, j)))
        cg = r.data.get("core_guard") or {}
        over_ticks += int(rget(cg, "states.over", 0) or 0)
        worst = max(worst, num(cg.get("max_judged_excess_mb")) or 0.0)
        if str(r.data.get("verdict", "")).upper() != "PASS":
            continue
        bar = num(j.get("pass_wall_s_at_most"))
        w = wall_s(r.data)
        if bar is not None:
            criteria.append(crit(f"{label}: wall", f"<= {fmt(bar)} s (the manifest's pass_wall_s_at_most)", None if w is None else f"{w:.1f} s",
                                 None if w is None else w <= bar, r.filename))
        criteria.extend(_seam_criteria(ctx, r, j, label))
        tc = _tiling_criterion(r, j, label, plan.get(j["id"]))
        if tc is not None:
            criteria.append(tc)

    # the limits legs: the ceiling the long family reports against the longest clip asked of it
    ask = [j for j in jobs if j.get("family")]
    longest = {}
    for j in ask:
        longest[j["family"]] = max(longest.get(j["family"], 0), int(j["request"].get("frames") or 0))
    wanted = [b for b in manifest.get("by_hand", []) if _has_gate(b, "G6") and "limits" in str(b.get("http", "")) and "GET" in str(b.get("http", ""))]
    for b in wanted:
        q = dict(re.findall(r"[?&](\w+)=([^&\s]+)", str(b.get("http"))))
        fam, w_, h_ = q.get("model_id"), q.get("width"), q.get("height")
        bodies = [(r, body) for r, body in _limits(ctx, jobs) if str(body.get("family")) == str(fam)
                  and str(body.get("width")) == str(w_) and str(body.get("height")) == str(h_)]
        need = longest.get(fam)
        label = f"limits {fam} {w_}x{h_} ({b['id']})"
        if not bodies:
            criteria.append(missing(f"{label}: the saved reading", "a counted receipt that saved GET /api/v1/limits for this family and size",
                                    "no counted census-style receipt carries a limits body for it"))
            continue
        r, body = sorted(bodies, key=lambda x: x[0].timestamp)[-1]
        src, mf = body.get("source"), body.get("max_frames")
        criteria.append(crit(f"{label}: source", f"one of {', '.join(LIMIT_SOURCES)}", fmt(src), src in LIMIT_SOURCES, r.filename))
        criteria.append(crit(f"{label}: frame ceiling", f"max_frames >= {fmt(need)} (the longest {fam} clip in this window)" if need else "max_frames named",
                             fmt(mf), None if need is None else (isinstance(mf, int) and mf >= need), r.filename))
    criteria.extend(_halo_criteria(ctx))
    head = f"{got} of {len(jobs)} long legs have a counted receipt; core guard over ticks across them: {over_ticks} (max {worst:.1f} MB)"
    head += "; over-ceiling refusal is not a bar (B16 item 2, Z-421)"
    return result(GATE, NAME, PRIORITY, criteria or [missing("G6", "receipts", "no G6 leg in the manifest")], head)


# ---------------------------------------------------------------------------------------------------- fixtures
SEAM_AT = 20                    # the fixture plan's seam frame


def _seam_clips(clips):
    """A smooth moving clip, the same clip with a brightness step at SEAM_AT (a tile seam), and a 125-frame smooth clip for the scan."""
    import numpy as np
    h, w = 48, 64
    yy, xx = np.mgrid[0:h, 0:w]
    base = np.stack([(xx * 3) % 256, (yy * 4) % 256, ((xx + yy) * 2) % 256], axis=-1).astype("uint8")

    def smooth(i):
        return np.roll(base, i, axis=1)

    def stepped(i):
        f = smooth(i).astype("int16")
        return np.clip(f + (70 if i >= SEAM_AT else 0), 0, 255).astype("uint8")

    out = dict(clips)
    out["seam_green"] = bf.write_video("seam_green.mp4", smooth, 40)
    out["seam_red"] = bf.write_video("seam_red.mp4", stepped, 40)
    out["long125"] = bf.write_video("long125.mp4", smooth, 125)

    def popped(i):                       # a step at frame 30, away from the planned seam at SEAM_AT
        f = smooth(i).astype("int16")
        return np.clip(f + (70 if i >= 30 else 0), 0, 255).astype("uint8")

    out["pop30"] = bf.write_video("pop30.mp4", popped, 40)
    return out


def _halo_receipt(created, verdict="PASS", val=3.267e-09, control=2.381e-02):
    return {"filename": f"{created[:4]}{created[5:7]}{created[8:10]}-{created[11:13]}{created[14:16]}{created[17:19]}_z319_halo_probe_pass.json",
            "schema": HALO_SCHEMA, "created": created, "verdict": verdict, "legs_check": {"run": 1, "asked": 1, "verdict": "ok"},
            "probe_lines": [
                "[halo_probe] legs 'c', pairs '832x512'",
                f"[halo_probe] c 832x512 clip_split: tile frames 46 rows 0 cols 0, tiled 65.66s; same-every-frame field, tiled vs whole: rel_l2 {val:.3e} (rule <= 1.0e-06) max_abs 1.192e-07 peak 1.641e+00",
                "[halo_probe] c 832x512 columns: tile frames 0 rows 0 cols 13, tiled 119.48s; same-every-frame field, tiled vs whole: rel_l2 6.961e-09 (rule <= 1.0e-06) max_abs 1.192e-07 peak 1.641e+00",
                f"[halo_probe] c 832x512 columns_no_halo: tile frames 0 rows 0 cols 13, tiled 50.47s; same-every-frame field, tiled vs whole: rel_l2 {control:.3e} (control, must be >= 1.0e-04) max_abs 3.053e-01 peak 1.641e+00"]}


def _world(clips, mutate=None, tiled=True, clip="seam_green", loc=(SEAM_AT,), halo="prior", frames=24, h3_clip="good"):
    jobs = [bf.job("w4_long", "ltx25_distilled", "G6", frames=frames, res="64x48", pass_wall_s_at_most=700),
            bf.job("w4_h3_long", "h3_fasth3_omni", "G6", frames=24, res="64x48")]
    by_hand = [{"id": "w4_limits", "gate": "G6", "order": 7, "http": "GET /api/v1/limits?model_id=ltx25_distilled&width=64&height=48"}]
    rc = {"long": bf.gen(jobs[0], clips, wall=640.0, clip=clip), "h3": bf.gen(jobs[1], clips, clip=h3_clip),
          "limits": {"filename": "20261103-081500_w4_limits_census.json", "schema": CENSUS_SCHEMA, "name": "limits", "taken": "2026-11-03T08:15:00Z",
                     "responses": {"/api/v1/limits?model_id=ltx25_distilled&width=64&height=48": {"status": 200, "body": {
                         "family": "ltx25_distilled", "width": 64, "height": 48, "max_frames": 721, "source": "measured"}}}}}
    rc["long"]["data"].setdefault("result", {})["bank_plan"] = {"rule": "geometry", "family": "ltx25_distilled", "blocks": 9, "budget_mb": 3332, "cap_mb": 17800.0,
                                                               "card_cap_mb": 20876.0, "desktop_mb": 3500.0, "why": "the job's own demand against the card's cap"}
    entry = ({"family": "ltx25_distilled", "frames": frames, "tiling": "tiled",
              "tiles": {"axis": "frames", "split": 2, "count": 2, "tile_size": 46, "overlap": 2},
              "seams": f"frames {list(loc)}", "seam_locations": list(loc)} if tiled else
             {"family": "ltx25_distilled", "frames": frames, "tiling": "whole decode fits", "tiles": "none", "seams": "none"})
    plan = {"filename": "w4_seam_plan.json", "schema": SEAM_PLAN_SCHEMA, "created": bf.BEFORE,
            "legs": {"w4_long": entry,
                     "w4_h3_long": {"family": "h3_fasth3_omni", "frames": 24, "tiles": "not computed", "seams": "not computed",
                                    "reason": "family h3_fasth3_omni not governed by native ltx25 vae chooser"}}}
    if mutate:
        mutate(jobs, rc, clips, plan)
    items = [bf.manifest(jobs, by_hand), plan] + [v for v in rc.values() if v is not None]
    if halo == "prior":
        items.append(_halo_receipt("2026-11-02T23:39:45Z"))
    elif halo == "counted":
        items.append(_halo_receipt("2026-11-03T08:20:00Z"))
    elif halo == "counted_red":
        items.append(_halo_receipt("2026-11-03T08:20:00Z", val=4.2e-05))
    return items


def _build():
    clips = _seam_clips(bf._clips())

    def slow(jobs, rc, c, plan):
        rc["long"]["data"]["timing"]["end_to_end_s"] = 760.0

    def low_ceiling(jobs, rc, c, plan):
        rc["limits"]["responses"][next(iter(rc["limits"]["responses"]))]["body"]["max_frames"] = 12

    def no_source(jobs, rc, c, plan):
        rc["limits"]["responses"][next(iter(rc["limits"]["responses"]))]["body"]["source"] = "none"

    def no_limits(jobs, rc, c, plan):
        rc["limits"] = None

    def stale(jobs, rc, c, plan):
        for k, v in rc.items():
            if k != "limits":
                v["data"]["created"] = bf.BEFORE
        rc["limits"]["taken"] = bf.BEFORE

    def failed(jobs, rc, c, plan):
        d = rc["long"]["data"]
        d["outcome"], d["verdict"], d["error"] = "job_failed", "FAIL", "cancelled by the core guard: vram_violation"

    def over(jobs, rc, c, plan):
        rc["long"]["data"]["core_guard"] = {"ticks": 600, "states": {"awaiting": 3, "clean": 594, "over": 3}, "max_judged_excess_mb": 53.4}

    def no_locations(jobs, rc, c, plan):
        plan["legs"]["w4_long"].pop("seam_locations")

    def axis_height(jobs, rc, c, plan):
        plan["legs"]["w4_long"]["tiles"]["axis"] = "height"

    def no_plan_entry(jobs, rc, c, plan):
        plan["legs"].pop("w4_h3_long")

    def pinned_bank(jobs, rc, c, plan):
        rc["long"]["data"]["result"]["bank_plan"] = {"rule": "flat", "budget_mb": 3332, "why": "ZETHUS_NATIVE_RESIDENT_BUDGET_MB is set"}

    def no_bank_plan(jobs, rc, c, plan):
        rc["long"]["data"]["result"].pop("bank_plan")

    def later_diag_fail(jobs, rc, c, plan):
        rc["later"] = bf.gen(jobs[0], c, stamp="2026-11-03T17:00:00Z", name="20261103-170000_d1_z350_diag_cancelled.json", wall=40.0, verdict="FAIL", outcome="job_cancelled")

    def later_real_fail(jobs, rc, c, plan):
        rc["later"] = bf.gen(jobs[0], c, stamp="2026-11-03T17:00:00Z", name="20261103-170000_w4_w4_long_later_fail.json", wall=40.0, verdict="FAIL", outcome="job_cancelled")

    base = lambda **kw: dict(since=bf.FREEZE, **kw)
    return [
        base(name="green_long_legs_limits_seam_and_prior_halo", receipts=_world(clips), expected_verdict="GREEN",
             description="a tiled leg whose seam is smooth, the limits reading, the halo probe printed as prior evidence, not counted"),
        base(name="green_core_guard_over_ticks_are_printed_not_red", receipts=_world(clips, over), expected_verdict="GREEN",
             description="3 core guard over ticks, max 53.4 MB, no cancel: reported (B15 item 3), not a pass bar"),
        base(name="green_whole_decode_no_seam_short_clip", receipts=_world(clips, tiled=False), expected_verdict="GREEN",
             description="the plan says whole decode fits: no seam to score"),
        base(name="green_counted_halo_probe_inside_its_rules", receipts=_world(clips, halo="counted"), expected_verdict="GREEN",
             description="a halo-probe receipt written after --since: rel_l2 under its rule, the no-halo control above its floor"),
        base(name="red_seam_step_at_the_planned_frame", receipts=_world(clips, clip="seam_red"), expected_verdict="RED",
             description="a brightness step at the plan's seam frame: the seam ratio is over the gate"),
        base(name="red_pop_at_an_unplanned_frame_though_the_planned_seam_reads_green", receipts=_world(clips, clip="pop30"), expected_verdict="RED",
             description="a step at frame 30 while the plan's seam is frame 20: the seam row is GREEN, the unplanned-pop row is RED naming frames 30-31"),
        base(name="red_plan_names_the_wrong_seam_frame", receipts=_world(clips, clip="seam_red", loc=(30,)), expected_verdict="RED",
             description="the step is at frame 20 and the plan says 30: the seam row reads GREEN and the pop check catches the step (the wrong-location mutant of B19a 9)"),
        base(name="red_counted_halo_probe_over_its_rule", receipts=_world(clips, halo="counted_red"), expected_verdict="RED",
             description="a counted halo probe whose tiled-vs-whole rel_l2 is 4.2e-05 against a rule of 1.0e-06"),
        base(name="red_pinned_bank_is_a_diagnostic_not_the_proof", receipts=_world(clips, pinned_bank), expected_verdict="RED",
             expected_text=["pinned: rule flat, 3332 MB"],
             description="Z-486 B: the 721-frame leg ran with the bank pinned by ZETHUS_NATIVE_RESIDENT_BUDGET_MB (A1g): every other row is green and the leg is still not the G6 proof"),
        base(name="no_receipt_bank_plan_absent_on_a_bank_family", receipts=_world(clips, no_bank_plan), expected_verdict="NO RECEIPT",
             description="Z-486 B: a core older than Z-478 keeps no result.bank_plan: the bank row reads NO RECEIPT"),
        base(name="green_a_later_diagnostic_leg_does_not_displace_the_counted_one", receipts=_world(clips, later_diag_fail), expected_verdict="GREEN",
             description="Z-486 A: a newer d1_ receipt of the same shape (cancelled, FAIL) is not counted: the 640 s PASS leg stays the leg"),
        base(name="red_a_later_counted_fail_still_wins", receipts=_world(clips, later_real_fail), expected_verdict="RED",
             description="Z-486 A, the control: the same newer receipt without a d1_ name is counted, so a real regression after a pass stays visible"),
        base(name="red_wall_over_the_manifest_bar", receipts=_world(clips, slow), expected_verdict="RED",
             description="760 s against the manifest's 700 s"),
        base(name="red_ceiling_below_the_longest_clip", receipts=_world(clips, low_ceiling), expected_verdict="RED",
             description="the limits reading names 12 frames for a family asked for 24"),
        base(name="red_limits_source_none", receipts=_world(clips, no_source), expected_verdict="RED",
             description="the limits reading has source none"),
        base(name="no_receipt_limits_reading_absent", receipts=_world(clips, no_limits), expected_verdict="NO RECEIPT",
             description="no saved limits reading"),
        base(name="no_receipt_older_than_freeze", receipts=_world(clips, stale), expected_verdict="NO RECEIPT",
             description="every receipt predates the freeze"),
        base(name="red_fail_receipt_with_passing_name", receipts=_world(clips, failed), expected_verdict="RED",
             description="a FAIL receipt whose file name says pass"),
        base(name="no_receipt_plan_names_no_seam_locations", receipts=_world(clips, no_locations), expected_verdict="NO RECEIPT",
             description="a tiled leg whose plan entry has no seam_locations: the judge does not assume a column or frame"),
        base(name="no_receipt_axis_the_tool_does_not_score", receipts=_world(clips, axis_height), expected_verdict="NO RECEIPT",
             description="the plan's axis is height: the seam tool scores frames and columns only"),
        base(name="no_receipt_leg_missing_from_the_seam_plan", receipts=_world(clips, no_plan_entry), expected_verdict="NO RECEIPT",
             description="a G6 leg with no entry in the seam plan"),
        base(name="no_receipt_no_halo_probe_receipt_at_all", receipts=_world(clips, halo="none"), expected_verdict="NO RECEIPT",
             description="no halo-probe receipt on file, counted or prior"),
        base(name="green_long_clip_gets_the_whole_clip_scan_reported", receipts=_world(clips, tiled=False, clip="long125", frames=125), expected_verdict="GREEN",
             description="a 125-frame clip on a whole-decode leg: the largest frame-to-frame change is reported, no bar"),
    ]


try:
    FIXTURES = _build()
except Exception as _exc:
    FIXTURES = []
    FIXTURE_ERROR = str(_exc)

"""G3. Every runnable family, short, text only (plan section 3; amended by B9, B12, B15).

Reads: the census receipt (which families are runnable), the W4 manifest (the legs the runner was told to run for G3),
and for each runnable family the counted generation receipt that matches the leg by its fields (model, frames, size,
steps, conditioning); not by file name. For each receipt the plan's pass conditions: completed; duration equals frames
over fps within 0.05 s; audio present for the LTX and H3 families; the file decodes and is not blank (the judge
measures the clip); judged spill 0.0 MB; peak dedicated at or under the receipt's own cap; wall at or under three
times the anchor (the first measurement of that family, shape and route when it has no other); the receipt names the
family, execution mode, attention, memory profile and the tree's sha.

A family the census does not call runnable leaves the sweep (named in the headline, not red). A runnable family with
no planned G3 leg, or whose leg has no counted receipt, is NO RECEIPT with the family named. A FAIL receipt is RED.
"""
from __future__ import annotations

import re

import zlib

from .bridge_support import (NR, RED, GREEN, attention_unshown, census_models, check_generation, crit, latest_census, load_manifest, match_leg, missing,
                             receipt_family, result, runnable_families)
from . import bridge_fixtures as bf

GATE = "G03"
NAME = "Every runnable family, short, text only"
PRIORITY = "P0"


def _has_gate(job: dict, gate: str) -> bool:
    return gate in re.split(r"[/, ]+", str(job.get("gate", "")))


def judge(ctx):
    criteria = []
    manifest = load_manifest(ctx)
    census = latest_census(ctx)
    if census is None:
        criteria.append(missing("census: the runnable families", "a census receipt written at or after the freeze",
                                "no counted census receipt (G2's receipt); G3 cannot know which families must have a short"))
    if manifest is None:
        criteria.append(missing("manifest: the planned G3 legs", "the W4 manifest (Temp/gpu_manifests/proof_w4.json)",
                                "the manifest is not readable"))
    fams = runnable_families(census) if census is not None else None
    if census is not None and fams is None:
        criteria.append(missing("census: the runnable families", "responses['/api/v1/models'].body.models in the census receipt",
                                f"{census.filename} has no model list"))
    if census is not None and fams is not None:
        criteria.append(crit("census: the runnable families", "a counted census receipt with the model list (read by content: responses['/api/v1/models'].body.models)",
                             f"{len(fams)} runnable checkpoint families from {census.filename}", True, census.filename,
                             detail=f"the receipt's name is its leg label ({census.data.get('name')!r}), not 'census'; models listed {len(census_models(census) or [])}"))
    left, done = [], []
    if fams is not None and manifest is not None:
        jobs = [j for j in manifest.get("jobs", []) if _has_gate(j, "G3")]
        planned = {j["family"] for j in jobs}
        left = sorted(planned - fams)
        for fam in sorted(fams):
            fjobs = [j for j in jobs if j["family"] == fam]
            if not fjobs:
                criteria.append(missing(f"{fam}: a planned G3 leg", "the manifest plans a G3 job for every runnable family",
                                        f"the census calls {fam} runnable and the manifest has no G3 job for it"))
                continue
            for j in sorted(fjobs, key=lambda x: x.get("tier", 1)):
                rs = match_leg(ctx, j["request"])
                if not rs:
                    criteria.append(missing(f"{fam} ({j['id']}): W4 receipt", "a generation receipt at or after the freeze for this leg",
                                            f"no counted receipt matches model {j['request'].get('model_id')}, {j['request'].get('frames')} frames, "
                                            f"{j['request'].get('resolution')} (tier {j.get('tier', 1)})"))
                    continue
                r = rs[-1]
                is_still = j["request"].get("frames") == 1
                criteria.extend(check_generation(ctx, r, f"{fam} ({j['id']})", receipt_family(r.data, j), is_still=is_still))
                done.append(fam)
    head = (f"{len(set(done))} of {len(fams)} runnable families have a counted receipt" if fams is not None else "families unknown")
    if left:
        head += f"; left the sweep (not runnable in the census): {', '.join(left)}"
    unshown = attention_unshown(criteria)
    if unshown:
        head += f"; could not show the attention that ran (B19a 7, receipt and console both silent): {', '.join(unshown)}"
    return result(GATE, NAME, PRIORITY, criteria or [missing("G3", "receipts", "nothing to judge")], head)


# ---------------------------------------------------------------------------------------------------- fixtures
def _console_lines(attention_line=True, misplaced=False):
    lines = ["INFO:     127.0.0.1:14686 - \"GET /api/v1/jobs/zethus_job_w4_ltx_text HTTP/1.1\" 200 OK",
             "INFO:     127.0.0.1:14686 - \"GET /api/v1/jobs/zethus_job_w4_qwen HTTP/1.1\" 200 OK"]
    if attention_line and not misplaced:
        lines.append("[probe +   3.1s] qwen21_turbo: transformer (attention sdpa)")
    lines.append("INFO:     127.0.0.1:14690 - \"GET /api/v1/jobs/zethus_job_w4_qwen HTTP/1.1\" 200 OK")
    lines.append("INFO:     127.0.0.1:14691 - \"GET /api/v1/jobs/zethus_job_w4_other HTTP/1.1\" 200 OK")
    if misplaced:
        lines.append("[probe +   9.1s] other: transformer (attention flash)")      # belongs to the next job, not to qwen's window
    return lines


def _h3_lines(note="h3_fl2va: transformer (attention veda)", where="before"):
    """A console for a legacy H3 leg: a loader line before the leg's first poll (a warm worker), inside its window (a cold load), or for another family."""
    poll = "INFO:     127.0.0.1:14686 - \"GET /api/v1/jobs/zethus_job_w4_h3_text HTTP/1.1\" 200 OK"
    other = "INFO:     127.0.0.1:14690 - \"GET /api/v1/jobs/zethus_job_w4_other HTTP/1.1\" 200 OK"
    note_line = f"[probe +   3.1s] {note}"
    if where == "before":
        return [note_line, poll, "INFO: more", other]
    if where == "inside":
        return [poll, note_line, "INFO: more", other]
    return [poll, "INFO: more", other, note_line]                      # after the next job's id: not this leg's


def _world(clips, mutate=None):
    jobs = [bf.job("w4_ltx_text", "ltx25_distilled", "G3/G5", frames=12, res="64x48"),
            bf.job("w4_h3_text", "h3_fl2va", "G3/G5", frames=12, res="64x48"),
            bf.job("w4_qwen", "qwen21_turbo", "G3", frames=1, res="64x48")]
    rc = {"ltx": bf.gen(jobs[0], clips), "h3": bf.gen(jobs[1], clips),
          # a legacy receipt carries no attention that ran (B19a 7): the console's line for its job id is the evidence
          "qwen": bf.gen(jobs[2], clips, mode="legacy", audio=False, attention=None)}
    console = {"lines": _console_lines(), "encoding": "utf-16", "present": True}
    if mutate:
        mutate(jobs, rc, clips, console) if mutate.__code__.co_argcount >= 4 else mutate(jobs, rc, clips)
    tag = zlib.crc32(("|".join(console["lines"]) + console["encoding"]).encode("utf-8"))
    log = bf.console_log(f"g03_console_{tag:08x}.log", console["lines"], console["encoding"]) if console["present"] else None
    items = [bf.freeze(log), bf.manifest(jobs), bf.census(["ltx25_distilled", "h3_fl2va", "qwen21_turbo"])]
    items += [v for v in rc.values() if v is not None]
    return items


def _loader_priority_check():
    """Argon 07:56: a fresh loader line inside the leg's window beats an older one before the poll. The probe compares verdicts only,
    so the value itself is checked here and a wrong order makes the module fail to build, loudly."""
    from .bridge_support import _loader_note
    lines = ["[probe] h3_fl2va: transformer (attention sdpa)", "INFO: GET /api/v1/jobs/zethus_job_w4_h3_text 200",
             "[probe] h3_fl2va: transformer (attention sage)", "INFO: GET /api/v1/jobs/zethus_job_w4_other 200"]
    val, where = _loader_note(lines, 1, 3, "h3_fl2va")
    if val != "sage" or "loader line 3" not in where or "older line 1" not in where:
        raise RuntimeError(f"loader priority: read {val!r} ({where}); the line inside the window must win and name the older one")
    val2, where2 = _loader_note(lines[:2] + lines[3:], 1, 2, "h3_fl2va")
    if val2 != "sdpa" or "line 1" not in where2:
        raise RuntimeError(f"loader priority: with no line inside the window the last one before the poll must be read, read {val2!r}")


def _build():
    _loader_priority_check()
    try:
        clips = bf._clips()
    except Exception as exc:                       # no av or numpy: the probe reports the module as failing, loudly
        raise RuntimeError(f"G3 fixtures need av, numpy and PIL: {exc}")

    def stale(jobs, rc, c):
        for k, v in rc.items():
            v["data"]["created"] = bf.BEFORE
            v["filename"] = v["filename"].replace("20261103-0801", "20261103-0500")

    def red_spill(jobs, rc, c):
        rc["ltx"]["data"]["vram"]["peak_shared_spill_mb"] = 12.0

    def absent(jobs, rc, c):
        rc["h3"] = None

    def failed(jobs, rc, c):
        d = rc["h3"]["data"]
        d["outcome"], d["verdict"], d["error"] = "job_failed", "FAIL", "HybridStagingRefused: judged spill 45.6 MB"

    def blank(jobs, rc, c):
        rc["ltx"]["data"]["result"]["output_file"] = str(c["blank"])

    def no_audio(jobs, rc, c):
        rc["h3"]["data"]["media"]["audio"] = None

    def short_duration(jobs, rc, c):
        rc["ltx"]["data"]["media"]["duration_s"] = 2.0

    def slow(jobs, rc, c):
        # an earlier measurement ten times faster makes this wall more than three times the anchor
        old = bf.gen(jobs[0], c, stamp=bf.BEFORE, wall=3.0, name="20261103-050000_w3_ltx_pass.json")
        rc["old"] = old
        rc["ltx"]["data"]["timing"]["end_to_end_s"] = 40.0

    def no_tree(jobs, rc, c):
        rc["qwen"]["data"].pop("tree_sha")

    def tree_from_launch(jobs, rc, c):
        # B19g(28): the W4 driver writes no window-session receipt; the tree is the HEAD at the launch (zethus.g1-launch/1)
        for v in rc.values():
            v["data"].pop("tree_sha", None)
        rc["launch"] = bf.launch()

    def tree_from_a_launch_after_the_leg(jobs, rc, c):
        tree_from_launch(jobs, rc, c)
        rc["launch"] = bf.launch(created="2026-11-03T08:30:00Z")

    def own_stack_launch_newest_before_leg_cited(jobs, rc, c):
        # msg-359 (c): the legs' tree (a..., via the session) has three launches: 07:53 and 08:05 before the
        # legs (08:10) and 08:20 after them. The cited one is the newest BEFORE the leg, never the later one.
        own_stack_launch_cited(jobs, rc, c)
        newer = bf.launch(created="2026-11-03T08:05:00Z", tree_sha="a" * 40)
        newer["filename"] = "20261103-080500_w4_g1_launch.json"
        rc["launch_newer"] = newer
        later = bf.launch(created="2026-11-03T08:20:00Z", tree_sha="a" * 40)
        later["filename"] = "20261103-082000_w4_g1_launch.json"
        rc["launch_later"] = later

    def own_stack_launch_cited(jobs, rc, c):
        # Z-504 (2): no leg names its tree; the window-session receipt lists the legs on tree a*40. Their own
        # stack's launch (07:53, tree a...) must be cited, not the newer launch of another stack (08:05,
        # tree c...) that pure time-pairing picks.
        for v in rc.values():
            v["data"].pop("tree_sha", None)
        rc["session"] = {"filename": "20261103-081500_w4_session.json", "schema": "zethus.window-session/1",
                         "created": "2026-11-03T08:15:00Z", "tree_sha": "a" * 40,
                         "legs": [{"receipt": f"outputs/receipts/{v['filename']}"} for v in rc.values()]}
        rc["launch"] = bf.launch(tree_sha="a" * 40)
        other = bf.launch(created="2026-11-03T08:05:00Z", tree_sha="c" * 40)
        other["filename"] = "20261103-080500_w4_g1_launch.json"
        rc["launch_other"] = other

    def h3_legacy(where="before", note="h3_fl2va: transformer (attention veda)"):
        def m(jobs, rc, c, con):
            rc["h3"] = bf.gen(jobs[1], c, mode="legacy", attention=None)
            qwen_lines = [ln for ln in _console_lines() if "w4_other" not in ln]
            con["lines"] = _h3_lines(note, where) + qwen_lines
        return m

    def h3_stale_and_fresh(jobs, rc, c, con):
        rc["h3"] = bf.gen(jobs[1], c, mode="legacy", attention=None)
        poll = "INFO:     127.0.0.1:14686 - \"GET /api/v1/jobs/zethus_job_w4_h3_text HTTP/1.1\" 200 OK"
        con["lines"] = (["[probe +   3.1s] h3_fl2va: transformer (attention sdpa)", poll, "[probe +  44.0s] h3_fl2va: transformer (attention sage)"]
                        + [ln for ln in _console_lines() if "w4_other" not in ln])

    def _legacy_qwen_without_attention(jobs, rc, c, con, **over):
        # the legacy receipt carries no attention_resolved; the console never printed one for it either
        rc["qwen"] = bf.gen(jobs[2], c, mode="legacy", audio=False, attention=None, **over)
        con["lines"] = _console_lines(attention_line=False)

    def timeline_copy(jobs, rc, c, con):
        _legacy_qwen_without_attention(jobs, rc, c, con, timeline=[
            {"event": "job_started", "first_s": 0.17, "last_s": 0.17, "n": 1, "dispatch_ms": 83.3, "attention_resolved": "sdpa", "memory_profile": 4}])

    def _later_leg(jobs, rc, c, **over):
        # the same family at another shape (so it is no manifest leg of its own), later, counted, on the same tree
        later = bf.job("w4_qwen_later", "qwen21_turbo", "G3", frames=1, res="96x64")
        rc["qwen_later"] = bf.gen(later, c, stamp="2026-11-03T08:40:00Z", mode="legacy", audio=False, attention="sdpa", **over)
        return later

    def later_default_leg(jobs, rc, c, con):
        _legacy_qwen_without_attention(jobs, rc, c, con)
        _later_leg(jobs, rc, c)

    def soak_loop_receipt(jobs, rc, c, con):
        # Plan msg-249: the 30-minute mixed loop (tools/ops/soak.py) runs tools/ops/run_generation_test.py, so its receipts are the same
        # generation-proof shape. This one is written the way the loop writes it: its own name, NO tree_sha in the body (the tree is the
        # launch's), the stamp only on the timeline's job_started row (the W4 runner keeps it there, Z-434), the family's own shape.
        _legacy_qwen_without_attention(jobs, rc, c, con, tree_sha=None)      # neither receipt names its tree: both are the launch's
        rc["launch"] = bf.launch()
        soak = bf.job("soak_qwen", "qwen21_turbo", "G11", frames=1, res="96x64")
        d = bf.gen(soak, c, stamp="2026-11-03T08:40:00Z", mode="legacy", audio=False, attention=None, tree_sha=None, name="20261103-084000_soak-637_a4550b20-0042-qwen21_turbo_pass.json",
                   timeline=[{"event": "job_started", "first_s": 0.1, "last_s": 0.1, "n": 1, "dispatch_ms": 80.0, "attention_resolved": "sdpa", "memory_profile": 4}])
        rc["soak"] = d

    def soak_loop_receipt_on_a_later_launch(jobs, rc, c, con):
        # a restart between the leg and the loop receipt: the launch receipt's tree changes, so the loop's receipt is another tree's
        soak_loop_receipt(jobs, rc, c, con)
        rc["launch2"] = bf.launch(created="2026-11-03T08:30:00Z", tree_sha="c" * 40)
        rc["launch2"]["filename"] = "20261103-083000_w4_g1_launch.json"

    def later_leg_followed_a_settings_put(jobs, rc, c, con):
        _legacy_qwen_without_attention(jobs, rc, c, con)
        later = _later_leg(jobs, rc, c)
        rc["put"] = bf.settings_put(rc["qwen_later"]["data"]["job_id"])

    def later_leg_on_another_tree(jobs, rc, c, con):
        _legacy_qwen_without_attention(jobs, rc, c, con)
        _later_leg(jobs, rc, c, tree_sha="b" * 40)

    def override_leg_with_the_sweep_body(jobs, rc, c):
        # w4_g9_profile2_h3 has w4_h3_text's body and ran later under memory_profile 2 after a settings PUT: it must not stand in for the sweep leg
        rc["h3_override"] = bf.gen(jobs[1], c, stamp="2026-11-03T08:40:00Z", name="20261103-084000_w4_g9_profile2_h3_pass.json", profile=2, job_id="zethus_job_g9_profile2_h3")
        rc["put"] = bf.settings_put("zethus_job_g9_profile2_h3")

    def no_stamp_anywhere(jobs, rc, c, con):
        _legacy_qwen_without_attention(jobs, rc, c, con)

    def no_console_line(jobs, rc, c, con):
        con["lines"] = _console_lines(attention_line=False)

    def no_console_log(jobs, rc, c, con):
        con["present"] = False

    def misplaced_line(jobs, rc, c, con):
        con["lines"] = _console_lines(misplaced=True)

    def utf8_console(jobs, rc, c, con):
        con["encoding"] = "utf-8"

    base = lambda **kw: dict(since=bf.FREEZE, **kw)
    return [
        base(name="green_legacy_attention_from_the_receipts_job_started_timeline_row", receipts=_world(clips, timeline_copy), expected_verdict="GREEN",
             expected_text=["attention read from the receipt's timeline (job_started)"], forbidden_text=["gateway console"],
             description="a legacy receipt with no attention in result and a console with no line for it: the timeline copy of the worker's job_started stamp names sdpa (Z-434)"),
        base(name="green_legacy_attention_from_a_later_counted_pass_on_the_same_tree", receipts=_world(clips, later_default_leg), expected_verdict="GREEN",
             expected_text=["a later counted PASS of qwen21_turbo on the same tree under default settings", "20261103-084000_proof_w4_w4_qwen_later_pass.json"],
             description="no stamp in the receipt or its timeline and no console line: the same family's later counted PASS under default settings on the same tree says sdpa, and the criterion names that file"),
        base(name="green_a_soak_loop_receipt_is_a_later_counted_pass_of_its_family", receipts=_world(clips, soak_loop_receipt), expected_verdict="GREEN",
             expected_text=["a later counted PASS of qwen21_turbo on the same tree under default settings", "soak-637_a4550b20-0042-qwen21_turbo_pass.json"],
             description="the mixed loop's receipt (soak name, no tree_sha, stamp on the timeline's job_started row) stands in for a legacy leg with no stamp of its own"),
        base(name="no_receipt_a_soak_loop_receipt_after_a_restart_is_another_tree", receipts=_world(clips, soak_loop_receipt_on_a_later_launch), expected_verdict="NO RECEIPT",
             expected_text=["no later counted PASS of qwen21_turbo"], description="a second launch (another tree sha) sits between the leg and the loop receipt"),
        base(name="no_receipt_a_later_leg_that_followed_a_settings_put_is_not_default_settings", receipts=_world(clips, later_leg_followed_a_settings_put), expected_verdict="NO RECEIPT",
             expected_text=["no later counted PASS of qwen21_turbo"], description="the only later leg ran after a settings PUT (an override): its attention is not the default"),
        base(name="no_receipt_a_later_leg_on_another_tree_is_not_this_tree", receipts=_world(clips, later_leg_on_another_tree), expected_verdict="NO RECEIPT",
             expected_text=["no later counted PASS of qwen21_turbo"], description="the later leg carries another tree sha"),
        base(name="no_receipt_no_stamp_anywhere_names_every_place_looked", receipts=_world(clips, no_stamp_anywhere), expected_verdict="NO RECEIPT",
             expected_text=["neither the receipt nor its timeline carries it"], description="no result field, no timeline stamp, no later leg, no console line"),
        base(name="green_a_later_override_leg_with_the_sweep_legs_body_does_not_replace_it", receipts=_world(clips, override_leg_with_the_sweep_body), expected_verdict="GREEN",
             forbidden_text=["memory_profile 2", "w4_g9_profile2_h3"], description="the real 09:02 case: the G9 profile-2 H3 leg (same body, later, after a settings PUT) was read as the h3_fl2va sweep leg"),
        base(name="green_every_family", receipts=_world(clips), expected_verdict="GREEN",
             description="three runnable families, each with a counted receipt inside every bar"),
        base(name="red_spill_flipped", receipts=_world(clips, red_spill), expected_verdict="RED",
             description="one receipt reads judged spill 12.0 MB"),
        base(name="no_receipt_family_absent", receipts=_world(clips, absent), expected_verdict="NO RECEIPT",
             description="the h3_fl2va leg has no receipt"),
        base(name="no_receipt_older_than_freeze", receipts=_world(clips, stale), expected_verdict="NO RECEIPT",
             description="every receipt was written before the freeze"),
        base(name="red_fail_receipt_with_passing_name", receipts=_world(clips, failed), expected_verdict="RED",
             description="outcome job_failed, verdict FAIL, file name says pass"),
        base(name="red_blank_clip", receipts=_world(clips, blank), expected_verdict="RED",
             description="the clip decodes and is flat"),
        base(name="red_no_audio_on_h3", receipts=_world(clips, no_audio), expected_verdict="RED",
             description="an H3 clip with no audio stream"),
        base(name="red_duration_not_frames_over_fps", receipts=_world(clips, short_duration), expected_verdict="RED",
             description="duration 2.0 s for 12 frames at 24 fps"),
        base(name="red_wall_over_three_times_first_measurement", receipts=_world(clips, slow), expected_verdict="RED",
             description="40 s against a first measurement of 3 s"),
        base(name="green_legacy_attention_read_from_a_utf8_console", receipts=_world(clips, utf8_console), expected_verdict="GREEN",
             description="the same console log saved as UTF-8: the attention line is found either way"),
        base(name="no_receipt_legacy_console_has_no_attention_line", receipts=_world(clips, no_console_line), expected_verdict="NO RECEIPT",
             description="a legacy receipt with no attention and a console that never printed one for its job"),
        base(name="no_receipt_legacy_no_console_log_named", receipts=_world(clips, no_console_log), expected_verdict="NO RECEIPT",
             description="freeze.json names no console_log: the attention cannot be shown"),
        base(name="no_receipt_attention_line_belongs_to_the_next_job", receipts=_world(clips, misplaced_line), expected_verdict="NO RECEIPT",
             description="the only attention line sits after another job's id: it is not this leg's"),
        base(name="green_h3_legacy_attention_from_the_loader_line_before_the_poll", receipts=_world(clips, h3_legacy("before")), expected_verdict="GREEN",
             description="a legacy H3 leg: the loader line for h3_fl2va (attention veda) precedes the leg's first poll; the judge prints the line and its position"),
        base(name="green_h3_fresh_loader_line_in_the_window_beats_a_stale_one_before_the_poll", receipts=_world(clips, h3_stale_and_fresh), expected_verdict="GREEN",
             description="attention sdpa before the poll, attention sage inside the window: the module's build check asserts the value read is sage and names both lines"),
        base(name="green_h3_legacy_attention_from_a_cold_load_inside_the_window", receipts=_world(clips, h3_legacy("inside")), expected_verdict="GREEN",
             description="the loader line prints after the leg's first poll (a cold load) and before the next job's: read and named as inside the window"),
        base(name="no_receipt_h3_loader_line_names_another_family", receipts=_world(clips, h3_legacy("before", "h3_fasth3_omni: transformer (attention vsa)")), expected_verdict="NO RECEIPT",
             description="the only loader line is FastH3's: it does not name this leg's family"),
        base(name="no_receipt_h3_loader_line_belongs_to_the_next_job", receipts=_world(clips, h3_legacy("after")), expected_verdict="NO RECEIPT",
             description="the loader line sits after another job's id: not this leg's"),
        base(name="green_the_census_is_read_by_content_although_its_name_is_the_leg_label", receipts=_world(clips), expected_verdict="GREEN",
             expected_text=["3 runnable checkpoint families from 20261103-075543_w4_g2_census.json", "w4_g2_census"],
             description="the real census receipt's name is 'w4_g2_census'; the judge picks it by the model list it holds"),
        base(name="green_tree_sha_read_from_the_launch_receipt_and_named_with_the_product_diff", receipts=_world(clips, tree_from_launch), expected_verdict="GREEN",
             expected_text=["tree_sha 135a665b from launch receipt 20261103-075342_w4_g1_launch.json; product diff against proof-final: none"],
             description="no leg receipt carries a tree sha and no window-session exists: the newest launch receipt at or before the leg names it"),
        base(name="no_receipt_a_launch_receipt_written_after_the_leg_is_not_its_tree", receipts=_world(clips, tree_from_a_launch_after_the_leg), expected_verdict="NO RECEIPT",
             description="the only launch receipt is newer than the legs"),
        base(name="no_receipt_tree_sha_not_carried", receipts=_world(clips, no_tree), expected_verdict="NO RECEIPT",
             description="a receipt with no tree sha and no session receipt naming it"),
        base(name="green_the_leg_cites_its_own_stacks_launch_not_the_newest", receipts=_world(clips, own_stack_launch_cited), expected_verdict="GREEN",
             expected_text=["tree_sha aaaaaaaa from launch receipt 20261103-075342_w4_g1_launch.json"],
             description="Z-504 (2): two launches precede the legs; the legs cite their own stack's launch (tree a..., 07:53), not the newer launch of another stack (tree c..., 08:05) that time-pairing alone would name"),
        base(name="green_the_leg_cites_the_newest_own_launch_before_it_not_the_one_after", receipts=_world(clips, own_stack_launch_newest_before_leg_cited), expected_verdict="GREEN",
             expected_text=["tree_sha aaaaaaaa from launch receipt 20261103-080500_w4_g1_launch.json"],
             description="msg-359 (c): three launches of the legs' own tree (07:53, 08:05, 08:20; legs 08:10): the newest before the leg is cited, not the one after it (kills m8_own_no_time_filter)"),
    ]


try:
    FIXTURES = _build()
except Exception as _exc:                          # the probe prints this as a failing module
    FIXTURES = []
    FIXTURE_ERROR = str(_exc)

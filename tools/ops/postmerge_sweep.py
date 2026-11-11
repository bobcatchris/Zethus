#!/usr/bin/env python3
"""ZCode-2 postmerge sweep v2 (Argon 20:36 item 1): run the CPU-only invariant
probes against a tree and write JSON (probe, exit code, parsed counts + the
matched line; UNPARSED when the format is unknown - never a guess).

Usage: python Temp/zc2/postmerge_sweep.py <tree> <out.json>
"""
import json
import os
import re
import subprocess
import sys

MAIN = r"S:\Zethus"
PY = os.path.join(MAIN, "backend", ".venv", "Scripts", "python.exe")

# name, expected state (the merge diff's texture: an expected red is a finding only if absent)
PROBES = [
    # --- the invariant set (all green on main today) ---
    ("probe_child_imports.py", "green"),
    ("probe_venv_hard_deps.py", "green"),
    ("probe_undefined_names.py", "green"),
    ("probe_shared_accounting.py", "green"),
    ("probe_profile_layer.py", "green"),
    ("probe_preset_record.py", "green"),
    ("probe_core_guard.py", "green"),
    ("probe_cpu_load.py", "green"),
    ("probe_resident_budget.py", "green"),
    ("probe_supervisor_cancel.py", "green"),
    ("probe_route_inputs.py", "green"),
    ("probe_route_promotion.py", "green on main; ~45/50 EXPECTED-RED on the merge (five hybrid checks, probe defect Z-703)"),
    ("probe_route_honesty.py", "green"),
    ("probe_limits_route.py", "green"),
    ("probe_hybrid_prestage.py", "green"),
    # msg-646 item 2 (ZCode-2): the one red was the Z-260 check - core_freshness's 60 s timeout under
    # load (tree B sweep 44/45 beside the load, 45/45 alone, OpenCode ruling 144 (d); tree F sweep
    # 06:33 the same, receipt 62 s after the prior probe; tree G's quiet sweep 45/45). c924f887
    # (the Z-260 re-cut) keeps the red-on-stall behaviour and adds the watchdog, so a stall now
    # reds WITH its children named in the detail. Expectation: 45 of 45.
    ("probe_family_catalog.py", "45/45 PASS on main and the merge (the one red is the Z-260 check, a core_freshness 60 s timeout under load, not a code defect; a load stall reds it with the watchdog's children named)"),
    ("probe_unknown_model_id.py", "green"),
    ("probe_thread_internal_names.py", "green"),
    # --- ZCode-1's four on swarm/bridge/m1-zc1-prep (Argon 20:36 item 5) ---
    ("probe_resolve_family.py", "green (ZCode-1's m1-prep branch; must exist on the merge)"),
    ("probe_windows_cell_decision.py", "UNJUDGED BY DESIGN (ruling 262 a: the dump mode, exit 0, kind judged_unjudged, never green; the compare forms are exercised by the probe's own --root and --baseline runs, not by the sweep)"),
    ("probe_route_identity.py", "green (ZCode-1's m1-prep branch; must exist on the merge)"),
    ("probe_route_negative.py", "silent/h3 red ON M1'S TREE BY DESIGN (Z-665 main refuses an H3 negative at the door); SHOULD PASS on the merge"),
    # --- Cursor's release-cells self-test (6d81fb17, swarm/native-core/gfx1100-w4a8-cell) ---
    ("probe_release_cells.py", "green self-test"),
    # --- Argon 23:45: the four reviewed probes join the sweep (23:21 letter: all SAFE) ---
    ("probe_residency_lifecycle.py", "green (reviewed: mock handles, the CPU-import class)"),
    ("probe_worktree_rm.py", "green (reviewed: scratch repo, fixture junctions)"),
    ("probe_land_junctions.py", "green (reviewed: scratch discipline)"),
    # --- Argon 00:27 item 2: ZCode-1's three join the G3 sweep (ruling 68: stage 16 keeps its five) ---
    ("probe_g5_route_cell.py", "green (0.5 s; the 13-check ac4a0985 form)"),
    ("probe_run_job_refusal.py", "green (6.9 s; the ML import chain, no card)"),
    ("probe_core_geometry.py", "green (7.6 s; runs with --no-receipt: writes nothing under outputs/receipts, 9d96bb2c)"),
    # --- Tranche 3 (Argon 02:14 item 3; all ten hold on b9139d12, counts recorded 02:2x) ---
    ("probe_sparse_gate.py", "green (20/20; writes a receipt into the scratch tree)"),
    ("probe_z647_enhancer_accept.py", "green (VERDICT GREEN; reads the TSX source)"),
    ("probe_g11_amend_mutants.py", "green (ALL MUTANTS CAUGHT)"),
    ("probe_bytes_reader.py", "green (Z-283; writes a receipt into the scratch tree)"),
    ("probe_runner_image_facts.py", "green (7 PASS / 0 FAIL; needs numpy - the venv has it)"),
    ("probe_job_record_restart.py", "green (7/7; writes a receipt into the scratch tree)"),
    ("probe_run_queue_dryrun.py", "green (ALL PASS; stubs, no gateway)"),
    ("probe_enhance_wait.py", "green (4/4; real asyncio waits - the slowest of the ten; writes a receipt into the scratch tree)"),
    ("probe_mask_ops.mjs", "green (ALL PASS; node)"),
    ("probe_style_matrix.mjs", "green (21/0; esbuild + localStorage shim)"),
    ("probe_z820_auto_tiering.py", "green (Z-820 4 hardware tiers, live config mapping, 12 GB session gates)"),
    ("probe_z819_ram_unstack.py", "green (Z-819 worker host-RAM unstack, full flush, and w4/gpu_tier routing)"),
    ("probe_z819_per_stage_unload.py", "green (Z-819 strict per-stage host-RAM unloading, accounting peak dip < 8 GB)"),
    ("probe_wb_z384_sliding_window_contract.mjs", "green (7/7 PASS; sliding window partition & overlap arithmetic)"),
    ("probe_wb_z820_tier_thermometer.mjs", "green (5/5 PASS; dynamic safe/warning/cliff VRAM zones across 4 tiers)"),
    ("probe_wb_z385_continuation_contract.mjs", "green (12/12 PASS; continuation refusals, wired prefixes, clean wire serialization)"),
    ("probe_wb_z424_veda_contract.mjs", "green (7/7 PASS; chosenAttention, Option 2 honest SDPA on LTX, native Veda on H3)"),
    ("probe_wb_z380_z381_parity_contract.mjs", "green (10/10 PASS; sampler route gating, honesty rule, 24-shot cap, queue runner)"),
    ("probe_wb_z382_z383_controls_contract.mjs", "green (11/11 PASS; grain pass-through, filename sanitization, quality controls gating)"),
    ("probe_z728_route_selected_ws.py", "green (Z-728: 3 PASS / 0 FAIL, 1 of 1 mutants red; route_selected relays to the socket)"),
    ("probe_wb_z812_z733_disconnect_and_route_guard.mjs", "green (20 passed / 0 failed; Z-812 disconnect words, Z-733 route guard, Z-748 refusal copy)"),
    ("probe_wb_z375_midjob_death_contract.mjs", "green (12 passed / 0 failed; five mid-job death scenarios, reattach words kept, no false banner)"),
]

# Argon 20:36 item 1: the counted formats, matched line kept, UNPARSED otherwise.
PATTERNS = [
    # "N/N checks PASS" / "N / N checks PASS"
    (re.compile(r"(\d+)\s*/\s*(\d+)\s+checks\s+PASS", re.I), "n_slash_m_pass"),
    # "N of M (checks|pass|green)" - first number is the pass count
    (re.compile(r"(\d+)\s+of\s+(\d+)\s+(?:checks?\s+)?(?:PASS|pass|green)", re.I), "n_of_m_pass"),
    # "N passed(,| and) M failed"
    (re.compile(r"(\d+)\s+passed[,\s]+(\d+)\s+failed", re.I), "passed_failed"),
    # "N pass(,| ) M fail"
    (re.compile(r"(\d+)\s+pass(?:ed)?[,\s]+(\d+)\s+fail", re.I), "pass_fail"),
    # "N PASS / M FAIL" (msg-647 step 1): five probes print their counted verdict in this
    # shape (supervisor_cancel, residency_lifecycle with a trailing "/ K SKIP" that does
    # not hurt, bytes_reader, runner_image_facts bracketed, style_matrix.mjs); the slash is
    # the only difference from pass_fail. First number is the pass count, M the failures.
    (re.compile(r"(\d+)\s+pass(?:ed)?\s*/\s*(\d+)\s+fail", re.I), "pass_slash_fail"),
    # "mutants caught N of N" / "N of N mutants caught"
    (re.compile(r"mutants?\s+caught\s+(\d+)\s+of\s+(\d+)", re.I), "mutants_caught"),
    (re.compile(r"(\d+)\s+of\s+(\d+)\s+mutants?\s+caught", re.I), "mutants_caught2"),
    # "ALL PASS" alone (no counts)
    (re.compile(r"^\s*ALL PASS\s*$", re.I | re.M), "all_pass"),
]

# ruling 234 (row Z-777): the judged forms
_JUDGED_RE = re.compile(r"(\d+)\s+of\s+(\d+)\s+judged(?:,\s*(\d+)\s+failed)?", re.I)
_UNJUDGED_RE = re.compile(r"UNJUDGED", re.I)
_NOT_COMPARED_RE = re.compile(r"NOT COMPARED", re.I)
# the kinds that can carry a green verdict (counted probes and a FULL judged line with exit 0);
# UNJUDGED and PARTIAL are never green and never in the pass total, whatever their exit
_GREEN_KINDS = ("n_slash_m_pass", "n_of_m_pass", "passed_failed", "pass_fail", "pass_slash_fail",
                "mutants_caught", "mutants_caught2", "all_pass", "n_of_m_judged")


def sweep_verdicts(results: list) -> dict:
    """Ruling 257: the green and red decision in ONE place, over a list of result dicts.

    Green: exit 0, a green kind, and no failed checks on a judged line (the kind normally
    guarantees it; this is the guard a later edit could lose). Red: a non-zero exit (an
    absent probe is not red - the diff letter judges absences), or kind judged_not_compared
    (red by name, whatever its exit). UNJUDGED and PARTIAL: named kinds, never green,
    never in the pass total, counted in the end line.
    """
    greens = [r for r in results
              if r.get("exit_code") == 0 and r.get("kind") in _GREEN_KINDS
              and (r.get("failed") or 0) == 0]
    # ruling 262 (c): a counted or judged line with failed above 0 is RED whatever the exit
    # ("14/15 checks PASS" with exit 0 is a failed run), and a probe lands in the red list
    # ONCE however many of its rules fired (the NOT COMPARED output with exit 2 once, not twice)
    reds = [r["probe"] for r in results
            if r.get("exit_code") not in (0, None) or r.get("kind") == "judged_not_compared"
            or (r.get("failed") or 0) > 0]
    unjudged = [r["probe"] for r in results if r.get("kind") == "judged_unjudged"]
    partial = [r["probe"] for r in results if r.get("kind") == "judged_partial"]
    return {"green": len(greens), "reds": reds, "unjudged": unjudged, "partial": partial}


def parse_counts(out: str):
    for pat, kind in PATTERNS:
        m = pat.search(out)
        if not m:
            continue
        line = next((l for l in out.splitlines() if pat.search(l)), "")
        if kind == "all_pass":
            return 1, 0, kind, line.strip()[:160]
        a, b = int(m.group(1)), int(m.group(2))
        if kind == "n_of_m_pass":
            return a, b - a, kind, line.strip()[:160]
        if kind == "mutants_caught2":
            return a, b - a, kind, line.strip()[:160]
        if kind in ("n_slash_m_pass", "mutants_caught"):
            return a, b - a, kind, line.strip()[:160]
        return a, b, kind, line.strip()[:160]  # passed_failed / pass_fail
    # ruling 234 (row Z-777): the judged forms. "N of M judged[, F failed]" - passed is N;
    # failed is the line's own count when it prints one, else M - N. The counted formats above
    # keep their priority: a probe that prints both is read by its counted line.
    # ruling 257 (c): the LAST "N of M judged" line is the summary; a probe that prints a
    # subtotal before its final line must be read by the final one, not the first
    m = None
    for _m in _JUDGED_RE.finditer(out):
        m = _m
    if m:
        n, total = int(m.group(1)), int(m.group(2))
        # ruling 262 (c): the line's own printed failed count is the failures; when it prints none,
        # nothing failed and the remainder is UNJUDGED, not failed (the M - N conflation is gone) -
        # so the red-by-count rule (failed > 0, whatever the exit) bites only lines that name failures
        printed_failed = m.group(3) is not None
        failed = int(m.group(3)) if printed_failed else 0
        passed = n - failed if printed_failed else n
        line = next((l for l in reversed(out.splitlines()) if _JUDGED_RE.search(l)), "")
        text = line.strip()
        # ruling 257 (a): the real 874c759a absent-baseline output is TWO lines ("NOT COMPARED: ..." then
        # "0 of 15 judged"), so the kind must search the whole output, not only the matched line
        if _NOT_COMPARED_RE.search(out):
            return passed, failed, "judged_not_compared", text[:160]
        # ruling 255: a line with 0 < N < M judged reads PARTIAL even when it also prints
        # UNJUDGED (the 62-of-67 shape); the UNJUDGED word decides only when N = 0
        if n == 0:
            return passed, failed, "judged_unjudged", text[:160]
        if n < total or failed > 0:
            return passed, failed, "judged_partial", text[:160]
        return passed, failed, "n_of_m_judged", text[:160]  # full judged shape: green only with exit 0
    return None, None, "UNPARSED", (out.strip().splitlines()[-1][:160] if out.strip() else "")


def _self_test() -> int:
    """Ruling 234 (row Z-777): the exact judged lines, and the mutant that counts an UNJUDGED
    line into the pass total - the named check goes red. Unit lines only; no probe is run."""
    import importlib.util
    import tempfile

    import pathlib

    fails: list[str] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""))
        if not ok:
            fails.append(name)

    src = pathlib.Path(__file__).read_text(encoding="utf-8")  # the mutant blocks rewrite this source
    # Cursor's two forms (ruling 226)
    p, f, kind, _ = parse_counts("...\n31 of 31 judged, 0 failed\n")
    check("Cursor's full judged line reads kind n_of_m_judged, 31 passed, 0 failed",
          kind == "n_of_m_judged" and p == 31 and f == 0, f"kind={kind} passed={p} failed={f}")
    p, f, kind, _ = parse_counts("...\n0 of 31 judged (UNJUDGED: nothing was compared; this is not a pass)\n")
    check("Cursor's UNJUDGED line reads kind judged_unjudged and never a pass",
          kind == "judged_unjudged" and p == 0, f"kind={kind} passed={p}")
    # ZCode-1's dump line (commit 874c759a) and the NOT COMPARED line
    p, f, kind, _ = parse_counts("...\ndump only, nothing compared (0 of 15 judged)\n")
    check("ZCode-1's dump line reads kind judged_unjudged (N = 0)",
          kind == "judged_unjudged" and p == 0, f"kind={kind} passed={p}")
    p, f, kind, _ = parse_counts("...\nNOT COMPARED: no baseline at C:\\x\\b.json; nothing was compared\n0 of 15 judged\n")
    check("the real 874c759a absent-baseline output (two lines, exit 2) reads judged_not_compared BY KIND",
          kind == "judged_not_compared", f"kind={kind}")
    # the partial form: 0 < N < M - the line prints its own failed count, so failed is that
    p, f, kind, _ = parse_counts("...\n17 of 31 judged, 0 failed\n")
    check("a partial judged line reads kind judged_partial, 17 passed, never green",
          kind == "judged_partial" and p == 17 and f == 0, f"kind={kind} passed={p} failed={f}")
    # ruling 257 (b): judged includes the failures, so a line that prints its own failed count
    # DISPLAYS passed = N - F (31 of 31 judged with 2 failed is 29 passed, 2 failed, never green)
    p, f, kind, _ = parse_counts("...\n31 of 31 judged, 2 failed\n")
    check("31 of 31 judged with 2 failed displays passed 29 (judged includes the failures)",
          kind == "judged_partial" and p == 29 and f == 2, f"kind={kind} passed={p} failed={f}")
    # ruling 257 (c): the LAST judged line is the summary - a subtotal before the final line
    # must not be read as the whole run
    p, f, kind, _ = parse_counts("...\n3 of 3 judged, 0 failed\n...\n0 of 20 judged (UNJUDGED: nothing was compared; this is not a pass)\n")
    check("a subtotal before an UNJUDGED final line reads the FINAL line (0 of 20, judged_unjudged)",
          kind == "judged_unjudged" and p == 0, f"kind={kind} passed={p}")
    # ruling 255: the mixed line - 62 judged of 67 with UNJUDGED printed - reads PARTIAL
    p, f, kind, _ = parse_counts("...\n62 of 67 judged, 0 failed, 5 UNJUDGED (the tokenizer files are not here)\n")
    check("ruling 255: a line with 0 < N < M judged reads PARTIAL even when it also prints UNJUDGED",
          kind == "judged_partial" and p == 62 and f == 0, f"kind={kind} passed={p} failed={f}")
    # the ruled mutant: the UNJUDGED word deciding again (m6's shape) - the mixed line would
    # read judged_unjudged instead of PARTIAL, and the named check above must go red
    msrc255 = src.replace("        if n == 0:\n            return passed, failed, \"judged_unjudged\", text[:160]",
                         "        if _UNJUDGED_RE.search(text) or n == 0:\n            return passed, failed, \"judged_unjudged\", text[:160]")
    assert msrc255 != src, "the ruling-255 anchor moved - rewrite this self-test"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, dir=str(pathlib.Path(__file__).parent)) as tf:
        tf.write(msrc255)
        mpath255 = tf.name
    try:
        spec255 = importlib.util.spec_from_file_location("postmerge_sweep_255", mpath255)
        mod255 = importlib.util.module_from_spec(spec255)
        spec255.loader.exec_module(mod255)
        mp255, mf255, mk255, _ = mod255.parse_counts("...\n62 of 67 judged, 0 failed, 5 UNJUDGED (the tokenizer files are not here)\n")
        check("m6 mutant: the UNJUDGED word deciding again is caught - the mixed line stays PARTIAL",
              mk255 == "judged_unjudged" and mk255 != "judged_partial", f"mutant kind={mk255}")
    finally:
        pathlib.Path(mpath255).unlink(missing_ok=True)
    # the counted formats keep their priority over the judged forms
    p, f, kind, _ = parse_counts("...\n20/20 checks PASS\n...\n15 of 31 judged, 0 failed\n")
    check("a counted line beats a judged line in the same output",
          kind == "n_slash_m_pass" and p == 20 and f == 0, f"kind={kind}")
    # msg-652 order (1): probe_windows_cell_decision's compare forms (ZCode-1's 874c759a chain)
    p, f, kind, _ = parse_counts("...\n15/15 checks PASS\n")
    check("the compare line 15/15 checks PASS reads counted, 15 passed of 15",
          kind == "n_slash_m_pass" and p == 15 and f == 0, f"kind={kind} passed={p} failed={f}")
    p, f, kind, _ = parse_counts("...\n14/15 checks PASS\n")
    check("a failing compare reads counted with one failed of 15 (and red by count, whatever the exit)",
          kind == "n_slash_m_pass" and p == 14 and f == 1, f"kind={kind} passed={p} failed={f}")
    # ruling 257: the green and red decision lives in sweep_verdicts; the self-test puts
    # one dict per kind through it, then each of Cursor's six mutants in turn
    rrs = [
        {"probe": "p_counted", "exit_code": 0, "kind": "n_slash_m_pass", "passed": 45, "failed": 0},
        {"probe": "p_judged_full", "exit_code": 0, "kind": "n_of_m_judged", "passed": 31, "failed": 0},
        {"probe": "p_judged_fail", "exit_code": 0, "kind": "n_of_m_judged", "passed": 29, "failed": 2},
        {"probe": "p_partial", "exit_code": 0, "kind": "judged_partial", "passed": 17, "failed": 0},
        {"probe": "p_unjudged", "exit_code": 0, "kind": "judged_unjudged", "passed": 0, "failed": 0},
        {"probe": "p_not_compared", "exit_code": 2, "kind": "judged_not_compared", "passed": 0, "failed": 0},
        {"probe": "p_not_compared_e0", "exit_code": 0, "kind": "judged_not_compared", "passed": 0, "failed": 0},
        {"probe": "p_counted_red", "exit_code": 1, "kind": "n_slash_m_pass", "passed": 14, "failed": 1},
        {"probe": "p_counted_exit1", "exit_code": 1, "kind": "n_slash_m_pass", "passed": 45, "failed": 0},
        {"probe": "p_counted_fail0", "exit_code": 0, "kind": "n_slash_m_pass", "passed": 14, "failed": 1},
        {"probe": "p_absent", "exit_code": None, "kind": "absent", "passed": None, "failed": None},
    ]
    v = sweep_verdicts(rrs)
    check("the decision function: two greens only (the counted and the full judged), both exit 0 and no failures",
          v["green"] == 2 and v["reds"] == ["p_judged_fail", "p_not_compared", "p_not_compared_e0",
                                            "p_counted_red", "p_counted_exit1", "p_counted_fail0"]
          and v["unjudged"] == ["p_unjudged"] and v["partial"] == ["p_partial"],
          f"verdicts={v}")
    check("ruling 262 (c): a NOT COMPARED output with exit 2 is listed in the red list ONCE, not twice",
          v["reds"].count("p_not_compared") == 1, f"reds={v['reds']}")

    def _mutated_verdicts(anchor: str, replacement: str, name: str):
        msrc = src.replace(anchor, replacement)
        assert msrc != src, f"the {name} anchor moved - rewrite this self-test"
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, dir=str(pathlib.Path(__file__).parent)) as tf:
            tf.write(msrc)
            mpath = tf.name
        try:
            mspec = importlib.util.spec_from_file_location(f"postmerge_sweep_{name}", mpath)
            mmod = importlib.util.module_from_spec(mspec)
            mspec.loader.exec_module(mmod)
            return mmod.sweep_verdicts(rrs)
        finally:
            pathlib.Path(mpath).unlink(missing_ok=True)

    check("m1: judged_partial added to the green kinds - the partial dict must NOT turn green",
          _mutated_verdicts('"mutants_caught2", "all_pass", "n_of_m_judged")',
                            '"mutants_caught2", "all_pass", "n_of_m_judged", "judged_partial")',
                            "m1")["green"] == 3)
    check("m1b: judged_unjudged added to the green kinds - the unjudged dict must NOT turn green",
          _mutated_verdicts('"mutants_caught2", "all_pass", "n_of_m_judged")',
                            '"mutants_caught2", "all_pass", "n_of_m_judged", "judged_unjudged")',
                            "m1b")["green"] == 3)
    check("m2: the exit_code == 0 test dropped - a red counted probe must NOT turn green",
          _mutated_verdicts('if r.get("exit_code") == 0 and r.get("kind") in _GREEN_KINDS',
                            'if r.get("kind") in _GREEN_KINDS', "m2")["green"] == 3)
    check("m3: the failed > 0 guard dropped - a judged line with failures must NOT turn green",
          _mutated_verdicts('and (r.get("failed") or 0) == 0]', ']', "m3")["green"] == 4)
    check("m5: judged_not_compared out of the red list - an exit-0 NOT COMPARED probe must stay red by name",
          _mutated_verdicts('if r.get("exit_code") not in (0, None) or r.get("kind") == "judged_not_compared"' + "\n" +
                            '            or (r.get("failed") or 0) > 0]',
                            'if r.get("exit_code") not in (0, None)' + "\n" +
                            '            or (r.get("failed") or 0) > 0]', "m5")["reds"]
          == ["p_judged_fail", "p_not_compared", "p_counted_red", "p_counted_exit1", "p_counted_fail0"])
    # the mutant (ruling 234): the UNJUDGED branch replaced by the full-pass kind - the line
    # would be counted into the pass total, and the named check above must go red
    anchor = 'return passed, failed, "judged_unjudged", text[:160]'
    mut_src = src.replace(anchor, 'return n, failed, "n_of_m_judged", text[:160]')
    assert mut_src != src, "the judged_unjudged anchor moved - rewrite this self-test"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, dir=str(pathlib.Path(__file__).parent)) as tf:
        tf.write(mut_src)
        mut_path = tf.name
    try:
        spec = importlib.util.spec_from_file_location("postmerge_sweep_mutant", mut_path)
        mut = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mut)
        mp, mf, mkind, _ = mut.parse_counts("...\n0 of 31 judged (UNJUDGED: nothing was compared; this is not a pass)\n")
        check("mutant: the UNJUDGED line counted into the pass total reds the named check (the mutant's kind is the pass kind)",
              mkind == "n_of_m_judged", f"mutant kind={mkind}")
    finally:
        pathlib.Path(mut_path).unlink(missing_ok=True)
    print(f"{len(fails)} failure(s)")
    return 1 if fails else 0


def main():
    if "--self-test" in sys.argv[1:3]:
        return _self_test()
    tree, out_path = sys.argv[1], sys.argv[2]
    results = []
    for probe, expected in PROBES:
        path = os.path.join(tree, "tools", "ops", probe)
        entry = {"probe": probe, "expected": expected, "exists": os.path.isfile(path)}
        if not entry["exists"]:
            entry.update(exit_code=None, passed=None, failed=None, kind="absent", matched="")
            results.append(entry)
            print(f"{probe}: ABSENT", flush=True)
            continue
        env = dict(os.environ)
        env.update(TEMP=r"S:\Zethus\Temp", TMP=r"S:\Zethus\Temp",
                   ZETHUS_CKPTS_DIR=r"S:\Zethus\ckpts", PYTHONIOENCODING="utf-8")
        try:
            # ruling 123: .mjs probes run under node, everything else under the venv python
            exe = "node" if path.endswith(".mjs") else PY
            proc = subprocess.run([exe, path], cwd=tree, capture_output=True, text=True,
                                   timeout=900, env=env)
            out = proc.stdout + "\n" + proc.stderr
            p, f, kind, matched = parse_counts(out)
            entry.update(exit_code=proc.returncode, passed=p, failed=f, kind=kind, matched=matched)
        except subprocess.TimeoutExpired:
            entry.update(exit_code=-1, passed=None, failed=None, kind="timeout", matched="")
        results.append(entry)
        print(f"{probe}: exit={entry.get('exit_code')} {entry.get('kind')} passed={entry.get('passed')} failed={entry.get('failed')}", flush=True)
    head = subprocess.check_output(["git", "-C", tree, "rev-parse", "HEAD"], text=True).strip()
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"tree": tree, "head": head, "results": results}, fh, indent=1)
    v = sweep_verdicts(results)
    # ruling 257: the decision lives in sweep_verdicts - UNJUDGED and PARTIAL never green and
    # never in the pass total, whatever their exit; a NOT COMPARED line is red by name
    print(f"SWEEP DONE: head={head} {len(results)} probes, {v['green']} green, {len(v['reds'])} red: {v['reds']}"
          f", {len(v['unjudged'])} UNJUDGED: {v['unjudged']}, {len(v['partial'])} PARTIAL: {v['partial']}")
    return 0  # the diff letter judges reds against the expected list, not this exit


if __name__ == "__main__":
    sys.exit(main())

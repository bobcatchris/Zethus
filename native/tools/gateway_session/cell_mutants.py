"""Mutation check for the cell session (Z-251): the proof that cell_check.py's self-test would notice if the judge, the session script or the provisional route
table tool were wrong.

Each mutant is ONE edit of a file (cell_check.py: a check loosened, dropped or pointed at the wrong field; cell_session.ps1: a runner argument, a gate, a record
key or a teardown step changed; provisional_routes.py: --table ignored). The command that must go red is cell_check.py's own self-test. The check must go red on
a [FAIL] row; a crash does not count as a kill, and a mutant whose find string is no longer in its file is reported as NOT APPLIED (so the table cannot silently
rot). Every file is restored byte for byte after each mutant (the hash is verified).

    python native/tools/gateway_session/cell_mutants.py            # every mutant
    python native/tools/gateway_session/cell_mutants.py NAME ...   # only these

Exit 0 when every mutant was killed. The files are edited in place while this runs: run it on a tree nobody else reads from (a lane). If it is interrupted,
`git diff` shows what was left. Results go to Temp/cell_mutants.json under this tree (gitignored). What no mutant here can reach: the machine gates of the session
script (RAM, queue, listeners, checkpoints, freshness) - they read the live machine and are exercised by `cell_session.ps1 -PreflightOnly`, not by a synthetic self-test."""
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

GS = Path(__file__).resolve().parent
LANE = GS.parents[2]
CHECK = GS / "cell_check.py"
SESSION = GS / "cell_session.ps1"
PROV = GS / "provisional_routes.py"
LEDGER = GS / "gpu_ledger.py"
GEMM_CHECK = GS.parent / "run_gpu_gemm_check.ps1"
H3_OFFICIAL = GS / "h3_official.ps1"
PY = sys.executable
FULL = [PY, str(CHECK), "--self-test"]


def jm(name, find, replace, what):
    return (name, CHECK, find, replace, what, FULL)


def sm(name, find, replace, what):
    return (name, SESSION, find, replace, what, FULL)


def gm(name, find, replace, what):
    return (name, LEDGER, find, replace, what, FULL)


REASON = 'if not str(y.get("reason", "")).startswith(str(x.get("reason", ""))) or "provisional copy" not in str(y.get("reason", "")):'
IN_TREE = 'bool(entry) and rank(entry.get("qualification")) >= rank(minimum) >= 0 and routes.get("repo_sha256_before") == routes.get("repo_sha256_after"),'
FRESH = 'session.get("core_freshness_exit") == 0 and session.get("allow_stale_core") is False,'
GATE = 'if (-not (Test-NoZethusPython)) { Refuse 4 "a Zethus gateway or worker python is alive (listed above); it is not this session\'s, and the session does not touch it" }'

# (name, file, find, replace, what it models, the command that must go red)
M = [
    # ---- the judge: the session's own record
    jm("J01-head-length-unchecked", 'len(head) == 40 and ', '', "a commit name that is not 40 characters is accepted"),
    jm("J02-head-not-hex-checked", 'all(c in "0123456789abcdef" for c in head)', 'True', "a head that is not a hash is accepted"),
    jm("J03-cell-unchecked", 'session.get("cell") == cell_key and len(head)', 'len(head)', "a session of another cell is judged as this one"),
    jm("J04-dirty-tree-accepted", 'isinstance(dirty, list) and not dirty,', 'True,', "a tree with modified files passes"),
    jm("J05-landing-during-accepted", 'isinstance(changed, list) and not changed,', 'True,', "a landing during the session passes"),
    jm("J06-freshness-unread", FRESH, 'session.get("allow_stale_core") is False,', "a core the freshness tool flagged passes"),
    jm("J07-stale-allowed", FRESH, 'session.get("core_freshness_exit") == 0,', "-AllowStaleCore passes"),
    jm("J08-shim-lines-ignored", 'session.get("shim_lines") == 0,', 'True,', "a rehearsal shim in the gateway log passes"),
    # ---- the judge: the route
    jm("R01-extra-fields-allowed", 'if not fields <= {"qualification", "reason"}:', 'if False:', "a provisional copy may change fields other than qualification and reason"),
    jm("R02-several-entries-allowed", 'if len(changed) != 1:', 'if len(changed) < 1:', "a provisional copy may change more than one entry"),
    jm("R03-other-family-allowed", 'if x.get("family") != family:', 'if False:', "the promoted entry may be another family's"),
    jm("R04-any-state-allowed", 'if y.get("qualification") != state:', 'if False:', "the copy may read a state other than the one named"),
    jm("R05-already-promoted-allowed", 'if not (rank(x.get("qualification")) < rank(state)):', 'if False:', "a copy of an entry that already reads the state counts as provisional"),
    jm("R06-reason-prefix-unchecked", REASON, 'if "provisional copy" not in str(y.get("reason", "")):', "the copy's reason may replace the entry's own"),
    jm("R07-reason-note-unchecked", REASON, 'if not str(y.get("reason", "")).startswith(str(x.get("reason", ""))):', "the copy may carry no provisional note"),
    jm("R08-outside-routes-unchecked", 'if {k: v for k, v in repo.items() if k != "routes"} != {k: v for k, v in prov.items() if k != "routes"}:', 'if False:',
       "a copy may change the minimum or the diagnostic routes"),
    jm("R09-entry-order-unchecked", 'if [r.get("family") for r in a] != [r.get("family") for r in b]:', 'if False:', "a copy may drop or reorder entries"),
    jm("R10-mode-unchecked", 'routes.get("mode") == "provisional" and ok,', 'ok,', "a gateway that read a forced or unknown table mode passes"),
    jm("R11-provisional-digest-unchecked", 'bool(routes.get("provisional_sha256")) and routes.get("provisional_sha256") == prov_file_sha,', 'True,',
       "the copy the check read need not be the file the session wrote"),
    jm("R12-repo-digest-unchecked", 'bool(routes.get("repo_sha256_before")) and routes.get("repo_sha256_before") == routes.get("repo_sha256_after"),', 'True,',
       "the repository's table may change while the session runs"),
    jm("R13-in-tree-unchecked", IN_TREE, 'True,', "an in-tree session passes whatever the table says"),
    jm("R14-in-tree-digest-unchecked", IN_TREE, 'bool(entry) and rank(entry.get("qualification")) >= rank(minimum) >= 0,', "an in-tree session passes with a table that moved"),
    jm("R15-in-tree-minimum-unchecked", IN_TREE, 'bool(entry) and routes.get("repo_sha256_before") == routes.get("repo_sha256_after"),', "an in-tree session passes below the minimum"),
    # ---- the judge: the plan, the runners, the request, the core
    jm("P01-plan-unchecked", 'not missing and not unknown and not wrong,', 'True,', "a partial session passes"),
    jm("P02-runner-exit-ignored", 'leg.get("exit") == 0 and r.get("verdict") == "PASS",', 'r.get("verdict") == "PASS",', "a runner that exited non-zero passes"),
    jm("P03-runner-verdict-ignored", 'leg.get("exit") == 0 and r.get("verdict") == "PASS",', 'leg.get("exit") == 0,', "a receipt whose own verdict is FAIL passes"),
    jm("P04-request-unchecked", 'got == want_request,', 'True,', "a job of another workload passes"),
    jm("P05-core-pid-not-the-sessions", 'pids == {core_pid} and ', '', "receipts from a core the session did not start pass"),
    jm("P06-core-liveness-ignored", 'and session.get("core_alive_at_end") is True,', 'and True,', "a core that died before the last job ended passes"),
    # ---- the judge: the completions
    jm("C01-outcome-unchecked", 'r.get("outcome") == "job_completed" and mode == "hybrid"', 'mode == "hybrid"', "a completion whose outcome is not job_completed passes"),
    jm("C02-receipt-mode-unchecked", 'and r.get("execution_mode") == "hybrid" and res.get("engine")', 'and res.get("engine")', "a receipt may disagree with its own result about the mode"),
    jm("C03-engine-unchecked", 'and res.get("engine") == cell["engine"]', 'and True', "a completion by another engine passes"),
    jm("C04-family-unchecked", 'and res.get("family") == cell_key and res.get("produced_media") is True,', 'and res.get("produced_media") is True,', "a completion of another family passes"),
    jm("C05-media-unchecked", 'and res.get("family") == cell_key and res.get("produced_media") is True,', 'and res.get("family") == cell_key,', "a completion without media passes"),
    jm("C06-transformer-route-unchecked", 'routes_by.get("transformer") == "native" and routes_by.get("text_encoder") == "python_compatibility"', 'routes_by.get("text_encoder") == "python_compatibility"',
       "a transformer that was not native passes"),
    jm("C07-text-route-unchecked", 'routes_by.get("transformer") == "native" and routes_by.get("text_encoder") == "python_compatibility"', 'routes_by.get("transformer") == "native"',
       "a text encoder that was not in the worker passes"),
    jm("C08-split-unchecked", 'and list(res.get("hybrid_components") or []) == split', 'and True', "a split the route entry does not name passes"),
    jm("C09-kernel-ids-unchecked", 'and isinstance(kernels, list) and bool(kernels) and all(str(k).startswith("hip.") for k in kernels),', 'and isinstance(kernels, list) and bool(kernels),',
       "kernel ids that are not the HIP core's pass"),
    jm("C10-staged-shape-unchecked", 'shape[1:] == [3840, 49]', 'True', "a staged text of another shape passes"),
    jm("C11-staged-rows-unchecked", 'hs.get("staged_rows") == shape[0]', 'True', "a staged text with unstaged rows passes"),
    jm("C12-staged-finite-unchecked", 'hs.get("all_finite") is True', 'True', "a staged text that is not finite passes"),
    jm("C13-staged-digest-unchecked", 'and (res.get("staging") or {}).get("text_hidden_states", {}).get("sha256"),', 'and True,', "a staged text with no digest passes"),
    jm("C14-width-unchecked", 'v.get("width") == rw and ', '', "a clip of another width passes"),
    jm("C15-height-unchecked", 'v.get("height") == rh and ', '', "a clip of another height passes"),
    jm("C16-fps-unchecked", 'v.get("fps") == video["fps_exact"]', 'True', "a clip of another frame rate passes"),
    jm("C17-frames-unchecked", 'media.get("frames_decoded") == frozen["frames"]', 'True', "a clip of another frame count passes"),
    jm("C18-audio-rate-unchecked", 'a.get("sample_rate") == video["audio_sample_rate_exact"]', 'True', "a clip without audio, or of another rate, passes"),
    jm("C19-decode-errors-ignored", 'and not media.get("decode_errors"))', 'and True)', "a clip that decoded with errors passes"),
    jm("C20-qualification-unchecked", 'rank(res.get("qualification")) >= rank("e2e_verified"),', 'True,', "a family the core reads below e2e_verified passes"),
    # ---- the judge: the cache and the latents
    jm("K01-first-hit-unchecked", 'f1["hit"] is False and is_number(f1["encode_ms"]) and f1["encode_ms"] > 0,', 'is_number(f1["encode_ms"]) and f1["encode_ms"] > 0,',
       "a first job whose cache says hit passes"),
    jm("K02-first-encode-time-unchecked", 'f1["hit"] is False and is_number(f1["encode_ms"]) and f1["encode_ms"] > 0,', 'f1["hit"] is False and is_number(f1["encode_ms"]),',
       "a first job whose encode phase timed zero passes"),
    jm("K03-repeat-encode-unchecked", 'f3["hit"] is True and f3["encode_ms"] is None,', 'f3["hit"] is True,', "a repeat that still timed an encode passes"),
    jm("K04-repeat-hit-unchecked", 'f3["hit"] is True and f3["encode_ms"] is None,', 'f3["encode_ms"] is None,', "a repeat whose cache says miss passes"),
    jm("K05-latent-digest-unnamed", 'bool(d1) and d1 == d3,', 'd1 == d3,', "two jobs with no digest on record are equal"),
    jm("K06-latent-digests-unequal", 'bool(d1) and d1 == d3,', 'bool(d1),', "latents that differ between c1 and c3 pass"),
    jm("K07-latent-file-digest-unchecked", 'actual == digest(c1, stage) and stats["finite"] and not stats["all_zero"],', 'stats["finite"] and not stats["all_zero"],',
       "a latent file whose bytes are not the receipt's digest passes"),
    jm("K08-latent-finite-unchecked", 'actual == digest(c1, stage) and stats["finite"] and not stats["all_zero"],', 'actual == digest(c1, stage) and not stats["all_zero"],',
       "a latent holding a NaN passes"),
    jm("K09-latent-zero-unchecked", 'actual == digest(c1, stage) and stats["finite"] and not stats["all_zero"],', 'actual == digest(c1, stage) and stats["finite"],',
       "a latent of zeros passes"),
    # ---- the judge: the memory bar
    jm("M01-spill-unchecked", 'and v["peak_shared_spill_mb"] == 0.0', 'and True', "a judged spill above zero passes"),
    jm("M02-accounting-unchecked", 'and v.get("shared_accounting") == "pinned"', 'and True', "an accounting that is not the pinned one passes"),
    jm("M03-shared-total-unchecked", 'and r.get("vram_shared_mb") == 0.0', 'and True', "a job with a shared-memory total above zero passes"),
    jm("M04-violation-event-ignored", 'and "vram_violation" not in events', 'and True', "a vram_violation event passes"),
    jm("M05-worker-samples-unchecked", 'v["samples"] >= 3,', 'v["samples"] >= 0,', "a job whose vram was barely sampled passes"),
    jm("M06-core-samples-unchecked", 'cv["samples"] >= 2 and', 'cv["samples"] >= 0 and', "a core sampled once passes"),
    jm("M07-core-floor-unchecked", 'cv["peak_dedicated_mb"] >= cell["core_floor_mb"],', 'cv["peak_dedicated_mb"] >= 0,', "a core that never held the card's memory passes"),
    # ---- the judge: the core's shared GPU memory is one bar, the standing formula (Z-281). The floor-only check these replace (M08, M09) is gone; the bar is the three
    # functions below, the leg's check that calls them and the reading that prints their judged spill.
    #      the formula and its constants
    jm("B06-floor-only", 'return max(0.0, peak_mb - CORE_PINNED_BOUND_MB - CORE_SHARED_FLOOR_MB)', 'return max(0.0, peak_mb - CORE_SHARED_FLOOR_MB)',
       "the formula leaves out the pinned bound: the floor-only bar this replaced, which reds the window's c1"),
    jm("B07-bound-only", 'return max(0.0, peak_mb - CORE_PINNED_BOUND_MB - CORE_SHARED_FLOOR_MB)', 'return max(0.0, peak_mb - CORE_PINNED_BOUND_MB)', "the formula leaves out the floor"),
    jm("B08-excess-below-zero", 'return max(0.0, peak_mb - CORE_PINNED_BOUND_MB - CORE_SHARED_FLOOR_MB)', 'return peak_mb - CORE_PINNED_BOUND_MB - CORE_SHARED_FLOOR_MB',
       "a core under the allowance has a negative excess"),
    jm("B09-bound-doubled", 'CORE_PINNED_BOUND_MB = 80.0', 'CORE_PINNED_BOUND_MB = 160.0', "the contract bound of the core's pinned staging is doubled"),
    jm("B10-floor-doubled", 'CORE_SHARED_FLOOR_MB = 256.0', 'CORE_SHARED_FLOOR_MB = 512.0', "the runtime's floor is doubled"),
    jm("B11-bound-zero", 'CORE_PINNED_BOUND_MB = 80.0', 'CORE_PINNED_BOUND_MB = 0.0', "the contract bound is zero: the floor-only bar again"),
    #      the core's own reading
    jm("B01-own-reading-is-its-lowest", 'return max(shared) if shared else None', 'return min(shared) if shared else None', "the core's own reading is its lowest sample, not its highest"),
    jm("B02-own-reading-absent-is-zero", 'return max(shared) if shared else None', 'return max(shared) if shared else 0.0', "a line with no system reading reads as zero"),
    jm("B03-own-reading-bool", 'if is_number(row.get("os_shared_mb"))]', 'if row.get("os_shared_mb") is not None]', "a boolean in the core's own timeline is a reading"),
    jm("B04-own-reading-never-read", 'shared = [row["os_shared_mb"] for row in (dev or {}).get("timeline") or [] if is_number(row.get("os_shared_mb"))]', 'shared = []',
       "the core's own system reading is never read"),
    #      the judgement: which reading judges
    jm("B12-counter-bool", 'sampled = float(sampled) if is_number(sampled) else None', 'sampled = float(sampled) if sampled is not None else None', "a boolean in the runner's counter is a reading"),
    jm("B13-counter-absent-is-zero", 'sampled = float(sampled) if is_number(sampled) else None', 'sampled = float(sampled) if is_number(sampled) else 0.0', "an unread counter is zero"),
    jm("B14-own-reading-not-judged", 'figures = [x for x in (sampled, own) if x is not None]', 'figures = [x for x in (sampled,) if x is not None]', "the core's own reading is never judged"),
    jm("B15-counter-not-judged", 'figures = [x for x in (sampled, own) if x is not None]', 'figures = [x for x in (own,) if x is not None]', "the runner's counter is never judged"),
    jm("B16-the-lower-judges", 'peak = max(figures) if figures else None', 'peak = min(figures) if figures else None', "the lower of the two readings judges"),
    jm("B17-no-reading-is-an-excess-of-zero", 'raw = None if peak is None else core_shared_excess(peak)', 'raw = 0.0 if peak is None else core_shared_excess(peak)', "no reading from either is an excess of zero"),
    jm("B18-tie-is-the-counters", '(sampled is None or own >= sampled)', '(sampled is None or own > sampled)', "two equal readings are named as the runner's"),
    jm("B19-the-lower-is-named", '(sampled is None or own >= sampled)', '(sampled is None or own <= sampled)', "the lower reading is named as the one that judged"),
    jm("B20-own-alone-is-named-the-counters", '(sampled is None or own >= sampled)', '(sampled is not None and own >= sampled)', "an own reading with no counter is named as the counter's"),
    jm("B21-excess-from-the-counter", 'raw = None if peak is None else core_shared_excess(peak)', 'raw = None if peak is None else core_shared_excess(sampled if sampled is not None else peak)',
       "the excess is the counter's alone when there is one"),
    #      the judgement: what is shown and what passes
    jm("B22-sliver-shown-as-zero", '(0.0 if raw == 0.0 else max(round(raw, 1), 0.1))', 'round(raw, 1)', "an excess under 0.05 MB is shown as 0.0"),
    jm("B23-sliver-floor-zero", 'max(round(raw, 1), 0.1)', 'max(round(raw, 1), 0.0)', "an excess under 0.05 MB is rounded to 0.0"),
    jm("B51-excess-unrounded", 'shown = None if raw is None else (0.0 if raw == 0.0 else max(round(raw, 1), 0.1))', 'shown = raw', "the shown excess is the raw float"),
    jm("B24-own-stands-in-for-the-counter", '"within": sampled is not None and raw == 0.0', '"within": raw == 0.0', "the core's own reading judges alone when the counter gave no figure"),
    jm("B25-any-reading-passes", '"within": sampled is not None and raw == 0.0', '"within": sampled is not None and raw is not None', "a reading over the formula passes"),
    jm("B26-a-megabyte-of-tolerance", '"within": sampled is not None and raw == 0.0', '"within": sampled is not None and raw <= 1.0', "a leg may be a megabyte over the formula"),
    jm("B28-uninstrumented-not-named", "(the core's own line carries no system reading: an uninstrumented reading)", "(the core's own line carries no system reading: a reading)",
       "a counter judged without the core's line is not called an uninstrumented reading"),
    jm("B29-the-wrong-one-is-named", '''f"the {'core' if source == 'own' else 'runner'}'s")''', '''f"the {'runner' if source == 'own' else 'core'}'s")''', "the figure that judged is named the other one"),
    jm("B30-detail-without-the-formula", 'detail = basis if peak is None else (', 'detail = basis if True else (', "the detail names the readings and not the formula, the bound or the judged spill"),
    jm("B31-detail-unrounded", 'judged spill {shown:.1f} MB")', 'judged spill {raw:.1f} MB")', "the detail shows the unrounded excess (a sliver as 0.0)"),
    jm("B32-bound-not-named", 'MB contract bound (Z-268: the HIP staging ring', 'MB (Z-268: the HIP staging ring', "the 80 MB is not named as a contract bound in the detail"),
    #      the leg's check
    jm("B33-check-ignores-the-core-line", 'shared = core_shared_judgement(cv, (jobs.get(str(r.get("job_id"))) or {}).get("device"))', 'shared = core_shared_judgement(cv, None)',
       "the check never consults the core's own reading"),
    jm("B34-check-ignores-the-counter", 'shared = core_shared_judgement(cv, (jobs.get(str(r.get("job_id"))) or {}).get("device"))',
       'shared = core_shared_judgement({}, (jobs.get(str(r.get("job_id"))) or {}).get("device"))', "the check never consults the runner's counter"),
    jm("B35-check-reads-the-first-legs-line", 'shared = core_shared_judgement(cv, (jobs.get(str(r.get("job_id"))) or {}).get("device"))',
       'shared = core_shared_judgement(cv, (jobs.get("job_c1") or {}).get("device"))', "every leg is judged on the first leg's own reading"),
    jm("B36-check-always-passes", 'shared["within"], shared["detail"])', 'True, shared["detail"])', "the check passes whatever the bar says"),
    jm("B37-check-has-no-detail", 'shared["within"], shared["detail"])', 'shared["within"], "")', "the check carries no detail"),
    jm("B38-check-renamed", "{i}: the core's own shared GPU memory is inside the standing formula", "{i}: the core's shared GPU memory is inside the standing formula",
       "the check is named so that the faults the self-test files against it do not find it"),
    #      the reading: the same bar, printed
    jm("B40-reading-ignores-the-counter", 'judged = core_shared_judgement(core_vram, dev)', 'judged = core_shared_judgement({}, dev)', "the reading's judged spill takes no account of the runner's counter"),
    jm("B41-reading-ignores-the-core-line", 'judged = core_shared_judgement(core_vram, dev)', 'judged = core_shared_judgement(core_vram, {})', "the reading's judged spill takes no account of the core's own reading"),
    jm("B42-reading-carries-no-peak", '"judged_peak_mb": judged["peak_mb"], "judged_source": judged["source"],', '"judged_peak_mb": None, "judged_source": judged["source"],', "the reading carries no judged peak"),
    jm("B43-reading-carries-no-source", '"judged_peak_mb": judged["peak_mb"], "judged_source": judged["source"],', '"judged_peak_mb": judged["peak_mb"], "judged_source": None,',
       "the reading does not say which figure judged"),
    jm("B44-reading-carries-no-spill", '"judged_spill_mb": judged["excess_mb"], "table": []}', '"judged_spill_mb": None, "table": []}', "the reading carries no judged spill"),
    jm("B45-reading-spill-is-the-peak", '"judged_spill_mb": judged["excess_mb"], "table": []}', '"judged_spill_mb": judged["peak_mb"], "table": []}', "the reading's judged spill is the peak"),
    jm("B46-line-without-system-prints-the-peak", '''f"judged spill {f1(mem.get('judged_spill_mb'))} MB")''', '''f"judged spill {f1(mem.get('judged_peak_mb'))} MB")''',
       "a reading with no system figure prints the peak as the judged spill"),
    jm("B47-line-prints-the-peak", """judged spill {f1(mem['judged_spill_mb'])} MB (the figure the leg's check judges)")""", """judged spill {f1(mem['judged_peak_mb'])} MB (the figure the leg's check judges)")""",
       "the reading line prints the peak as the judged spill"),
    jm("B48-line-names-the-core", '''from the {mem['judged_source']}: judged spill''', '''from the core: judged spill''', "the reading line always names the core's own figure as the one that judged"),
    jm("B49-line-own-peak-is-the-judged", """and the core's own peak ({f1(mem['shared_peak_mb'])} MB)""", """and the core's own peak ({f1(mem['judged_peak_mb'])} MB)""",
       "the reading line prints the judged peak as the core's own"),
    jm("B50-fixture-c1-without-the-shape", '"peak_shared_mb": 314.7 if leg_id == "c1" else 93.7}', '"peak_shared_mb": 93.7}', "the clean session's c1 does not carry the window's transient"),
    jm("M10-cap-without-core", '"core sampled" in figures and max(figures.values()) <= cap_mb,', 'max(figures.values()) <= cap_mb,', "the cap is judged without the core's own figure"),
    jm("M11-cap-doubled", '"core sampled" in figures and max(figures.values()) <= cap_mb,', '"core sampled" in figures and max(figures.values()) <= cap_mb * 2,', "the cap is twice the baseline's"),
    jm("M12-worker-peak-ignored", '("worker", v.get("peak_dedicated_mb"))', '("worker", None)', "the worker's peak is left out of the cap"),
    jm("M13-core-result-ignored", '("core result", res.get("vram_dedicated_peak_mb"))', '("core result", None)', "the core's own reported peak is left out of the cap"),
    jm("M14-core-sampled-ignored", '("core sampled", cv.get("peak_dedicated_mb"))', '("core sampled", None)', "the core's sampled peak is left out of the cap"),
    # ---- the judge: the cancel and the conditions
    jm("X01-cancel-outcome-unchecked", 'r.get("outcome") == "job_cancelled" and cancel.get("requested") == target and trig.get("status") == want_status',
       'cancel.get("requested") == target and trig.get("status") == want_status', "a cancel that did not end the job passes"),
    jm("X02-cancel-request-unchecked", 'r.get("outcome") == "job_cancelled" and cancel.get("requested") == target and trig.get("status") == want_status',
       'r.get("outcome") == "job_cancelled" and trig.get("status") == want_status', "a cancel request that is not the one the plan fixes passes"),
    jm("X03-cancel-phase-unchecked", 'r.get("outcome") == "job_cancelled" and cancel.get("requested") == target and trig.get("status") == want_status',
       'r.get("outcome") == "job_cancelled" and cancel.get("requested") == target', "a cancel fired in another phase passes"),
    jm("X04-cancel-step-unchecked", 'is_number(trig.get("step")) and trig["step"] >= int(want_step or 0)', 'True', "a cancel fired before the requested step passes"),
    jm("X05-cancel-http-unchecked", 'cancel.get("http") == 200', 'True', "a cancel the gateway refused passes"),
    jm("X06-cancel-result-media-ignored", 'and not result_of(r).get("produced_media")', 'and True', "a cancel whose result says it produced media passes"),
    jm("X07-cancel-clip-ignored", 'and not r.get("media") and (r.get("event_counts") or {}).get("cancel_ack", 0) >= 1,', 'and (r.get("event_counts") or {}).get("cancel_ack", 0) >= 1,',
       "a cancel that left a clip passes"),
    jm("X08-cancel-ack-unchecked", '.get("cancel_ack", 0) >= 1,', '.get("cancel_ack", 0) >= 0,', "a cancel nobody acknowledged passes"),
    jm("X09-cancel-latency-unchecked", 'is_number(latency) and latency <= cancel_ms and runner_held,', 'is_number(latency) and runner_held,', "a cancel past the bound passes"),
    jm("X10-runner-bound-unchecked", 'is_number(latency) and latency <= cancel_ms and runner_held,', 'is_number(latency) and latency <= cancel_ms,',
       "a runner that was not held to the same bound passes"),
    jm("X11-runner-red-check-accepted", 'c.get("name") == wanted and c.get("ok") is True', 'c.get("name") == wanted', "a runner whose bound check was red passes"),
    jm("X12-runner-bound-drifts", 'wanted = f"cancel unwound within {int(cancel_ms)} ms"', 'wanted = f"cancel unwound within {int(cancel_ms) + 1} ms"',
       "the bound the judge looks for is not the one the runner names"),
    jm("Z01-cpu-stamp-unchecked", 'cpu["recorded"] and is_number(before.get("available_mb")) and is_number(after.get("available_mb")),',
       'is_number(before.get("available_mb")) and is_number(after.get("available_mb")),', "a job with no CPU load stamp passes"),
    jm("Z02-ram-before-unchecked", 'cpu["recorded"] and is_number(before.get("available_mb")) and is_number(after.get("available_mb")),',
       'cpu["recorded"] and is_number(after.get("available_mb")),', "a job with no host RAM reading before the dispatch passes"),
    jm("Z03-ram-after-unchecked", 'cpu["recorded"] and is_number(before.get("available_mb")) and is_number(after.get("available_mb")),',
       'cpu["recorded"] and is_number(before.get("available_mb")),', "a job with no host RAM reading after the job passes"),
    # ---- the readings and the command
    jm("D01-speedup-dropped", '"c1_end_to_end_speedup_vs_legacy_cold": ratio(legacy["cold_end_to_end_s"], c1.get("end_to_end_s")),', '"c1_end_to_end_speedup_vs_legacy_cold": None,',
       "the report carries no reading against the legacy route"),
    jm("D02-legacy-cold-picked-wrong", 'cold = next((r for r in runs if "cold" in str(r.get("note", "")) or "first job" in str(r.get("note", ""))), runs[0] if runs else {})',
       'cold = runs[1] if len(runs) > 1 else {}', "the legacy cold run is read from the warm one"),
    jm("T01-exit-code-always-zero", 'print(f"[VERDICT: {report[\'verdict\']}]")\n    return 0 if ok else 1', 'print(f"[VERDICT: {report[\'verdict\']}]")\n    return 0',
       "a red judge exits 0"),
    jm("T02-receipt-always-pass", "_cell_check_{report['verdict'].lower()}.json\"", "_cell_check_pass.json\"", "a failing session's receipt is named pass"),
    jm("T03-verdict-always-pass", '"verdict": "PASS" if ok else "FAIL"})', '"verdict": "PASS"})', "a failing session's receipt says PASS"),
    jm("T04-missing-receipt-exits-zero", 'the runner exited {leg.get(\'exit\')}")\n            return 1', 'the runner exited {leg.get(\'exit\')}")\n            return 0',
       "a session whose receipt is missing exits 0"),
    jm("T05-judge-ignores-checks", 'ok = all(ok for _n, ok, _d in checks)', 'ok = True', "a session with red checks is called green"),
    # ---- the session script: the runner's command line is the baseline's
    sm("S01-no-expect-audio", "if ($fz.audio.enabled) { $a += '--expect-audio' }", '$null = 0', "the completions do not ask for the audio track"),
    sm("S02-wrong-engine-expected", "$a += @('--expect-engine', 'hybrid')", "$a += @('--expect-engine', 'native')", "the completions expect another engine"),
    sm("S03-cancel-bound-not-passed", """$a += @('--cancel-at', $trigger, '--test-cancel-ms', "$cancelMs")""", "$a += @('--cancel-at', $trigger)",
       "the runner is not told the baseline's cancel bound"),
    sm("S04-cancel-bound-hardcoded", "$cancelMs = [int]$base.tolerances.cancel.cancel_latency_ms_max", "$cancelMs = 500", "the cancel bound is not the baseline's"),
    sm("S05-legs-in-the-wrong-order", "@{ id = 'c2'; kind = 'cancel'; cancel_at = $CancelAt }, @{ id = 'c3'; kind = 'completion'; cancel_at = '' },",
       "@{ id = 'c2'; kind = 'completion'; cancel_at = '' }, @{ id = 'c3'; kind = 'cancel'; cancel_at = $CancelAt },", "the denoise cancel leg runs after the repeat"),
    sm("S06-model-id-drifts", "model = 'ltx25_uncensored_v1.1-Q6_K'", "model = 'ltx25_uncensored_v1.1-Q5_K'", "the session runs another model than the baseline's"),
    sm("S07-negative-always-sent", "if ([string]$fz.negative_prompt) { $a += @('--negative', [string]$fz.negative_prompt) }", "$a += @('--negative', 'blurry')",
       "a negative prompt the baseline does not freeze is sent"),
    sm("S08-seed-hardcoded", """'--seed', "$($fz.seed)\"""", """'--seed', "1234\"""", "the seed is not the baseline's"),
    sm("S09-frames-hardcoded", """'--frames', "$($fz.frames)\"""", """'--frames', "25\"""", "the frame count is not the baseline's"),
    sm("S10-height-hardcoded", '$reqHeight = [int]([math]::Ceiling([double]$fz.height / $coreMultiple) * $coreMultiple)', '$reqHeight = 576', "the resolution is not the baseline's"),
    sm("S11-steps-hardcoded", """'--steps', "$($fz.steps)\"""", """'--steps', "20\"""", "the step count is not the baseline's"),
    # ---- the session script: the gates, the guard, the sweep
    sm("S12-no-live-python-gate", GATE, '$null = 0', "the session takes the lease with a Zethus python alive"),
    sm("S13-gateway-started-behind-the-guard", 'Start-OwnGateway "$log\\gateway_start.log"', 'powershell -NoProfile -File tools\\ops\\start_backend.ps1 *> "$log\\gateway_start.log"',
       "the gateway is started by the launcher directly"),
    sm("S14-stop-does-nothing", "    return (Stop-OwnGateway)", "    return $true", "the teardown stops no gateway"),
    sm("S15-table-from-its-own-tree", "--table $repoRoutes --out $provFile", "--out $provFile", "the provisional copy is made from this script's tree, not the run tree's"),
    sm("S16-sweep-clears-the-interpreter", "Where-Object { $_ -ne 'ZETHUS_PYTHON' }", "Where-Object { $true }", "the sweep clears the interpreter's name too"),
    sm("S17-sweep-removes-nothing", 'foreach ($name in $cleared) { Remove-Item "Env:$name" -ErrorAction SilentlyContinue }', 'foreach ($name in $cleared) { }', "the sweep names the variables and leaves them"),
    sm("S18-sweep-sees-only-some", "Where-Object { $_.Name -like 'ZETHUS_*' }", "Where-Object { $_.Name -like 'ZETHUS_P*' }", "the sweep misses a stale ZETHUS_ name"),
    sm("S19-sweep-never-called", "$envSweep = Clear-ZethusEnv", "$envSweep = [ordered]@{ present = @(); cleared = @() }", "the sweep is defined and never run"),
    sm("S20-refuse-never-collects", "    if ($PreflightOnly) { [void]$refusals.Add(", "    if ($false) { [void]$refusals.Add(", "a preflight stops at its first refusal"),
    sm("S21-refuse-never-exits", "    exit $code", "    return", "a live session carries on past a refusal"),
    sm("S22-refuse-silent", "    $why\n    if ($PreflightOnly)", "    if ($PreflightOnly)", "a refusal says nothing"),
    # ---- the session script: the record, the route, the teardown
    sm("S23-no-host-memory-read", "$memBefore = Get-HostMemory", "$memBefore = $null", "no job's host memory is read"),
    sm("S24-host-memory-not-recorded", "; host_memory_before = $memBefore; job_record = $jobRecord })", "; job_record = $jobRecord })", "the host memory is read and not written into the leg"),
    sm("S25-core-liveness-unrecorded", "core_alive_at_end = $coreAlive;", "core_alive = $coreAlive;", "the record carries no liveness the judge reads"),
    sm("S26-shim-lines-unrecorded", "shim_lines = $shimLines;", "shim = $shimLines;", "the record carries no shim count the judge reads"),
    sm("S27-landing-unrecorded", "code_changed_during = @($changedDuring);", "changed = @($changedDuring);", "the record carries no landing the judge reads"),
    sm("S28-lease-never-released", "    python $lease release --agent cursor", "    $null = 0", "the lease is held until its TTL"),
    sm("S29-provisional-digest-unrecorded", "provisional_file = 'native_routes.provisional.json'; provisional_sha256 = $provSha", "provisional_file = 'native_routes.provisional.json'; provisional = $provSha",
       "the record carries no digest of the copy"),
    sm("S30-repo-digest-unrecorded", "repo_sha256_after = $repoShaAfter }", "repo_after = $repoShaAfter }", "the record carries no digest of the table after the run"),
    sm("S31-cancel-step-unrecorded", "cancel_at = $CancelAt;", "cancel = $CancelAt;", "the record carries no cancel request the judge reads"),
    sm("S32-core-pid-unrecorded", "core_pid = $core.Id;", "pid = $core.Id;", "the record carries no core pid"),
    sm("S33-gateway-reads-the-repo-table", "if (-not $InTreeRoutes) { $env:ZETHUS_NATIVE_ROUTES = $provFile }", "$null = 0", "the gateway reads the repository's table, not the provisional copy"),
    sm("S34-bad-route-check-carries-on", 'if ($routeExit -ne 0) { "route check failed', 'if ($false) { "route check failed', "the session runs jobs after the route check said the gateway would not choose hybrid"),
    sm("S35-red-judge-passes-the-session", "if ($checkExit -ne 0) { $failed = $true }", "$null = 0", "a red judge does not fail the session"),
    sm("S36-judge-reads-another-record", '--legs "$log\\legs.json"', '--legs "$log\\legs2.json"', "the judge is pointed at a file the session did not write"),
    sm("S37-dirty-gate-never-fires", "if ($dirtyBackend.Count -gt 0 -and -not $AllowDirty) {", "if ($dirtyBackend.Count -gt 99 -and -not $AllowDirty) {", "a modified tree starts the session and the lease is spent on a record the judge fails"),
    sm("S38-dirty-switch-ignored", "if ($dirtyBackend.Count -gt 0 -and -not $AllowDirty) {", "if ($dirtyBackend.Count -gt 0 -and $false) {", "the dirty-tree gate never refuses and its switch is never read"),
    sm("S39-dirty-wrong-exit-code", '    Refuse 9 "the tree the session runs from', '    Refuse 1 "the tree the session runs from', "the dirty-tree refusal carries another gate's exit code"),
    sm("S40-dirty-files-unnamed", '    $dirtyBackend | Select-Object -First 8 | ForEach-Object { "  $_" }', "    $null = 0", "the refusal does not say which files it refused over"),
    sm("S41-dirty-gate-refuses-a-clean-tree", "if ($dirtyBackend.Count -gt 0 -and -not $AllowDirty) {", "if ($dirtyBackend.Count -ge 0 -and -not $AllowDirty) {", "a clean tree is refused too"),
    jm("J40-core-size-identity", "up = lambda v: -(-int(v) // CORE_SIZE_MULTIPLE) * CORE_SIZE_MULTIPLE  # noqa: E731", "up = lambda v: int(v)  # noqa: E731", "the judge expects the baseline's own, unrounded geometry"),
    jm("J41-core-size-rounds-down", "up = lambda v: -(-int(v) // CORE_SIZE_MULTIPLE) * CORE_SIZE_MULTIPLE  # noqa: E731", "up = lambda v: int(v) // CORE_SIZE_MULTIPLE * CORE_SIZE_MULTIPLE  # noqa: E731", "the judge rounds the geometry down, to a size the baseline never named"),
    jm("J42-core-multiple-32", "CORE_SIZE_MULTIPLE = 64", "CORE_SIZE_MULTIPLE = 32", "the judge rounds to the legacy engine's multiple, not the core's"),
    jm("J43-geometry-record-unchecked", '''          geo == {"baseline": f"{frozen['width']}x{frozen['height']}", "requested": f"{rw}x{rh}", "multiple": CORE_SIZE_MULTIPLE},''', "          True,", "a record that does not name the rounding passes"),
    jm("J44-clip-at-baseline-height", '''v.get("height") == rh and v.get("fps")''', '''v.get("height") == frozen["height"] and v.get("fps")''', "a clip at a height the core cannot have made passes"),
    jm("J45-core-rule-unread", "    return rule in text and str(multiple) in rule", "    return True", "the rounding rule is no longer held to the core's own source"),
    jm("J46-core-rule-constant-unchecked", "    return rule in text and str(multiple) in rule", "    return rule in text", "the constant may drift from the words the core states"),
    sm("S43-resolution-unrounded", '$size = "{0}x{1}" -f $reqWidth, $reqHeight', '$size = "{0}x{1}" -f $fz.width, $fz.height', "the session asks the core for the geometry it refused at the first attempt"),
    sm("S44-height-rounds-down", "[math]::Ceiling([double]$fz.height / $coreMultiple)", "[math]::Floor([double]$fz.height / $coreMultiple)", "the session rounds the height down, to a size the baseline never named"),
    sm("S45-multiple-32", "$coreMultiple = 64\n", "$coreMultiple = 32\n", "the session rounds to the legacy engine's multiple"),
    sm("S47-text-cache-left-in-place", "try { Move-Item -LiteralPath $cacheDir -Destination $textCacheAside -ErrorAction Stop } catch", "try { $null = 0 } catch", "an entry an earlier run wrote stays, so c1 hits the cache"),
    sm("S48-text-cache-deleted", "try { Move-Item -LiteralPath $cacheDir -Destination $textCacheAside -ErrorAction Stop } catch", "try { Remove-Item -LiteralPath $cacheDir -Recurse -Force -ErrorAction Stop } catch", "the earlier run's entry is deleted, not set aside"),
    sm("S49-every-failed-leg-stops", "if ($job.kind -eq 'cancel' -and $receipt -and -not $core.HasExited) {", "if ($false) {", "a missed cancel ends the session again, so the repeat never runs"),
    sm("S50-any-failed-leg-goes-on", "if ($job.kind -eq 'cancel' -and $receipt -and -not $core.HasExited) {", "if ($true) {", "a failed completion leg no longer stops the session"),
    sm("S51-goes-on-with-a-dead-core", "if ($job.kind -eq 'cancel' -and $receipt -and -not $core.HasExited) {", "if ($job.kind -eq 'cancel' -and $receipt) {", "a cancel leg that left no core alive still goes on to the repeat"),
    sm("S46-geometry-unrecorded", "                zethus_env_cleared = @($zethusCleared)\n                geometry = $geometry\n", "                zethus_env_cleared = @($zethusCleared)\n", "the record does not say the geometry was rounded"),
    sm("S42-dirty-gate-dropped", 'if ($dirtyBackend.Count -gt 0 -and -not $AllowDirty) {\n    $dirtyBackend | Select-Object -First 8 | ForEach-Object { "  $_" }\n    Refuse 9 "the tree the session runs from has $($dirtyBackend.Count) modified file(s) under backend/ or native/ (the first are listed above): the judge fails the record of a tree that was not clean, so the lease would be spent for nothing; commit or stash them, run from a clean tree (-RunRoot), or pass -AllowDirty to look at a run anyway"\n}\n', "", "no gate: a modified tree starts the session"),
    # ---- the core's own log (Z-267, Z-268): the judge's section 9, the reader of the log, the readings, the command's wiring
    jm("L01-exit-kind-unchecked", 'ex.get("kind") == want and not absent,', 'not absent,', "an exit line of the wrong kind passes"),
    jm("L02-exit-timings-unchecked", 'ex.get("kind") == want and not absent,', 'ex.get("kind") == want,', "an exit line without its timings passes"),
    jm("L03-cancel-expects-a-completion", 'want = EXIT_KIND[kind]', 'want = "completed"', "a cancel leg is expected to report a completion"),
    jm("L04-every-leg-a-completion", 'kind = leg["kind"] if leg["kind"] in EXIT_KEYS else "completion"', 'kind = "completion"', "every leg is read as a completion"),
    jm("L05-first-job-read-for-every-leg", 'kind = leg["kind"] if leg["kind"] in EXIT_KEYS else "completion"\n        entry = jobs.get(str(r.get("job_id"))) or {}',
       'kind = leg["kind"] if leg["kind"] in EXIT_KEYS else "completion"\n        entry = next(iter(jobs.values()), {})', "the first job in the core's log is judged for every leg"),
    jm("L06-first-job-read-for-every-reading", 'r = leg["receipt"]\n        entry = jobs.get(str(r.get("job_id"))) or {}', 'r = leg["receipt"]\n        entry = next(iter(jobs.values()), {})',
       "the first job in the core's log is read for every leg's reading"),
    jm("L07-malformed-rows-unchecked", 'not dev.get("malformed_rows") and ', '', "rows the reader could not read pass"),
    jm("L08-sample-count-unchecked", 'dev.get("samples") == len(rows) and ', '', "a sample count the timeline does not have passes"),
    jm("L09-sample-floor-unchecked", 'len(rows) >= MIN_DEVICE_SAMPLES', 'len(rows) >= 0', "a timeline of a few samples passes"),
    jm("L10-denoise-not-required", '{"cold_load", "denoise"} <= phases', '{"cold_load"} <= phases', "a timeline with no denoise passes"),
    jm("L11-cold-load-not-required", '{"cold_load", "denoise"} <= phases', '{"denoise"} <= phases', "a timeline with no cold load passes"),
    jm("L12-time-order-unchecked", 'in_order = times == sorted(times) and all(row["live_mb"] >= 0.0 for row in rows)', 'in_order = all(row["live_mb"] >= 0.0 for row in rows)',
       "a timeline whose times run backwards passes"),
    jm("L13-negative-count-accepted", 'in_order = times == sorted(times) and all(row["live_mb"] >= 0.0 for row in rows)', 'in_order = times == sorted(times)', "a count below zero passes"),
    jm("L14-peak-below-a-count-accepted", 'dev["peak_mb"] + 0.1 >= largest', 'True', "a peak lower than a count the timeline holds passes"),
    jm("L15-peak-not-required", 'is_number(dev.get("peak_mb")) and dev["peak_mb"] + 0.1 >= largest', 'dev.get("peak_mb", 1e9) + 0.1 >= largest', "a line with no peak passes"),
    jm("L16-consistency-skipped", 'consistent, why = exit_consistency(kind, ex, r.get("cancel_latency_ms"))', 'consistent, why = True, "skipped"',
       "the exit figures are held neither to each other nor to the runner's"),
    jm("L17-runner-latency-ignored", 'consistent, why = exit_consistency(kind, ex, r.get("cancel_latency_ms"))', 'consistent, why = exit_consistency(kind, ex, 1e9)',
       "the core's share of a cancel may be longer than what the runner saw"),
    jm("E01-split-unchecked", 'if abs((seen + unwound) - total) > ARITHMETIC_SLACK_MS:', 'if False:', "a cancel whose two parts do not add up to its whole passes"),
    jm("E02-split-slack-loose", 'ARITHMETIC_SLACK_MS = 0.25 ', 'ARITHMETIC_SLACK_MS = 5.0 ', "a cancel whose parts are off by a few milliseconds passes"),
    jm("E03-split-slack-nil", 'ARITHMETIC_SLACK_MS = 0.25 ', 'ARITHMETIC_SLACK_MS = 0.0 ', "the line's own rounding fails a cancel"),
    jm("E04-free-longer-than-unwind-accepted", 'if free > unwound + LAYER_SLACK_MS:', 'if False:', "a free longer than the unwind it is part of passes"),
    jm("E05-free-longer-than-tail-accepted", 'if free > tail + LAYER_SLACK_MS:', 'if False:', "a free longer than the tail it is part of passes"),
    jm("E06-missing-runner-latency-accepted", '''problems.append("the runner's own latency is not in the receipt")''', 'pass', "a cancel the runner did not time passes the nesting"),
    jm("E07-nesting-unchecked", 'elif total > runner_latency_ms + LAYER_SLACK_MS:', 'elif False:', "the core's share of a cancel may be longer than the runner's whole"),
    jm("E08-nesting-slack-wide", 'elif total > runner_latency_ms + LAYER_SLACK_MS:', 'elif total > runner_latency_ms + 1000.0:', "the core's share may exceed the runner's by a second"),
    jm("E09-layer-slack-nil", 'LAYER_SLACK_MS = 1.0 ', 'LAYER_SLACK_MS = 0.0 ', "two clocks of one machine may not touch"),
    jm("E10-layer-slack-wide", 'LAYER_SLACK_MS = 1.0 ', 'LAYER_SLACK_MS = 100.0 ', "the layers may overlap by a tenth of a second"),
    jm("G01-device-lines-unread", '(?P<what>exit|device_memory)', '(?P<what>exit)', "the reader skips every device-memory line"),
    jm("G02-exit-figures-as-text", 'fields[key] = float(value)', 'fields[key] = value', "the reader keeps an exit figure as the text it was printed in"),
    jm("G03-kind-as-a-figure", 'if key == "kind":', 'if False:', "the reader tries to turn the exit kind into a number"),
    jm("G04-rows-of-four-only", 'len(row) in (4, 7)', 'len(row) == 4', "a row with the system's figures is unreadable"),
    jm("G05-rows-of-seven-only", 'len(row) in (4, 7)', 'len(row) == 7', "a row without the system's figures is unreadable"),
    jm("G06-budget-and-shared-swapped", 'os_budget_mb=float(row[5]), os_shared_mb=float(row[6])', 'os_budget_mb=float(row[6]), os_shared_mb=float(row[5])', "a row's budget and its shared figure change places"),
    jm("G07-every-plugin-counts", 'out: dict = {"counted": raw.get("counted") is True}', 'out: dict = {"counted": True}', "a plugin that does not count is read as one that does"),
    jm("G08-malformed-rows-unnoticed", 'malformed += 1', 'malformed += 0', "rows the reader could not read are not counted"),
    jm("G09-os-flag-false", 'os=raw.get("os") is True', 'os=False', "the line says it carries the system's reading and the reader says it does not"),
    jm("G10-adapter-dropped", 'adapter=raw.get("adapter")', 'adapter=None', "the adapter the reading came from is not kept"),
    jm("Q01-never-asked-for-unclamped", 'unrequested = min(max(gap_growth, 0.0), max(growth, 0.0))', 'unrequested = max(gap_growth, 0.0)',
       "memory the plugin never asked for may exceed the rise in shared memory"),
    jm("Q02-never-asked-for-negative", 'unrequested = min(max(gap_growth, 0.0), max(growth, 0.0))', 'unrequested = min(gap_growth, max(growth, 0.0))', "a gap that fell adds to what the system placed"),
    jm("Q03-gap-without-shared", 'gap = lambda row: row["os_local_mb"] + row["os_shared_mb"] - row["live_mb"]  # noqa: E731', 'gap = lambda row: row["os_local_mb"] - row["live_mb"]  # noqa: E731',
       "the process's GPU-side total leaves out its shared memory"),
    jm("Q04-base-is-the-last-sample", 'base = seen[0]', 'base = seen[-1]', "the shared rise is read from the end"),
    jm("Q05-peak-is-the-last-sample", 'peak = max(seen, key=lambda row: row["os_shared_mb"])', 'peak = seen[-1]', "the shared peak is the last sample, not the highest"),
    jm("Q06-peak-is-the-lowest", 'peak = max(seen, key=lambda row: row["os_shared_mb"])', 'peak = min(seen, key=lambda row: row["os_shared_mb"])', "the shared peak is the lowest sample"),
    jm("Q07-headroom-is-the-most", 'tightest = min(seen, key=lambda row: row["os_budget_mb"] - row["os_local_mb"])', 'tightest = max(seen, key=lambda row: row["os_budget_mb"] - row["os_local_mb"])',
       "the least headroom is the most"),
    jm("Q10-table-first-of-each-phase-only", 'if row["phase"] != last_phase or row is peak or index == len(seen) - 1:', 'if row["phase"] != last_phase:', "the table leaves out the peak and the last sample"),
    jm("Q11-table-without-the-peak", 'if row["phase"] != last_phase or row is peak or index == len(seen) - 1:', 'if row["phase"] != last_phase or index == len(seen) - 1:', "the table leaves out the shared peak"),
    jm("Q12-table-without-the-last", 'if row["phase"] != last_phase or row is peak or index == len(seen) - 1:', 'if row["phase"] != last_phase or row is peak:', "the table leaves out the last sample"),
    jm("Q13-system-reading-never-seen", 'seen = [row for row in rows if "os_shared_mb" in row]', 'seen = []', "a reading with the system's figures is read as one without"),
    jm("Q14-sampled-peak-dropped", '"sampled_core_peak_shared_mb": core_vram.get("peak_shared_mb"), "judged_peak_mb"', '"sampled_core_peak_shared_mb": None, "judged_peak_mb"',
       "the runner's sampled shared peak is not carried"),
    jm("Q15-runner-counters-not-passed", '"memory": memory_reading(dev, r.get("core_vram") or {})}', '"memory": memory_reading(dev, {})}', "the readings take no account of the runner's counters"),
    jm("Q16-worker-latency-dropped", '"worker_ms": (leg.get("job_record") or {}).get("cancel_latency_ms"),', '"worker_ms": None,', "the worker's own cancel latency is not in the layers"),
    jm("Q17-layers-around-reversed", 'around = (ly["runner_ms"] - ly["core_flag_to_returned_ms"])', 'around = (ly["core_flag_to_returned_ms"] - ly["runner_ms"])', "what the pipes add around the core is told backwards"),
    jm("Q18-worker-label-reads-the-runner", """the worker's own flag -> unwound {f1(ly.get('worker_ms'))}""", """the worker's own flag -> unwound {f1(ly.get('runner_ms'))}""",
       "the worker's layer prints the runner's figure"),
    jm("W01-core-log-from-the-wrong-file", 'core_log_file = session_dir / "core_stderr.log"', 'core_log_file = session_dir / "core_stdout.log"', "the command reads the core's stdout, not its log"),
    jm("W02-core-log-not-judged", 'roots, cell_key, prov_file_sha=prov_sha, core_log=core_log)', 'roots, cell_key, prov_file_sha=prov_sha)', "the command reads the core's log and never hands it to the judge"),
    jm("W03-core-log-always-present", '"present": core_log_file.is_file()', '"present": True', "the receipt says the core's log is there when it is not"),
    jm("W04-core-lines-not-printed", 'for line in core_reading_lines(report["core_readings"]):', 'for line in []:', "the command prints nothing of what the core's log says"),
    jm("W05-job-record-not-read", '"job_record": leg.get("job_record")})', '"job_record": None})', "the command drops the gateway's record of each job"),
    jm("W06-job-record-not-reported", '"job_record": leg.get("job_record"), "core_exit"', '"job_record": None, "core_exit"', "the report carries no gateway record of a job"),
    jm("W07-core-exit-not-reported", '"core_exit": (jobs.get(str(leg["receipt"].get("job_id"))) or {}).get("exit"),', '"core_exit": None,', "the report carries no exit line"),
    jm("W08-core-device-not-reported", '"core_device": (jobs.get(str(leg["receipt"].get("job_id"))) or {}).get("device")}', '"core_device": None}', "the report carries no device-memory timeline"),
    jm("W09-core-readings-not-reported", 'report["core_readings"] = core_readings(legs, jobs)', 'report["core_readings"] = {}', "the report carries no readings of the core's log"),
    sm("S52-job-record-not-read", 'if ($receipt) { $jobRecord = Get-JobRecord $receipt }', 'if ($receipt) { $jobRecord = $null }', "the gateway's record of a job is never read"),
    sm("S53-job-record-unrecorded", "host_memory_before = $memBefore; job_record = $jobRecord })", "host_memory_before = $memBefore })", "the record carries no gateway record of the job"),
    sm("S54-job-record-latency-field", 'cancel_latency_ms = $rec.cancel_latency_ms;', 'cancel_latency_ms = $rec.latency_ms;', "the record reads the wrong field for the worker's cancel latency"),
    sm("S55-job-record-url", '/api/v1/jobs/$jobId', '/api/v1/job/$jobId', "the record is asked for at an address the gateway does not serve"),
    sm("S56-job-record-error-escapes", '} catch { return $null }\n}\n\nfunction Get-GpuLedger', '} catch { return [ordered]@{ job_id = "x" } }\n}\n\nfunction Get-GpuLedger', "a gateway that cannot be read gives a record with nothing in it"),
    sm("S57-job-record-relative-path", 'Join-Path $root $receiptFile', '$receiptFile', "a receipt path relative to the run root is looked up in the current directory"),
    # ---- the Z-267 window's follow-up: the digest, the record that is always written, and who holds the card (the ledgers)
    jm("A01-record-errors-ignored", 'isinstance(errors, list) and not errors, f"record_errors {errors!r}")', 'True, f"record_errors {errors!r}")', "a record that names a failed read passes"),
    jm("A02-record-errors-optional", 'isinstance(errors, list) and not errors,', 'not errors,', "a record with no failed-read list at all passes"),
    jm("A03-record-version-unchecked", 'session.get("record_version") == RECORD_VERSION,', 'True,', "a record of any version, or none, passes"),
    jm("A04-ledgers-unjudged", '          not ledger_problems,', '          True,', "a session whose ledgers are missing, unread or wrong passes"),
    jm("A05-ledger-labels-unchecked", 'problems = [] if got == want else [f"the ledgers are {got}, the jobs that ran call for {want}"]', 'problems = []',
       "ledgers that are not one before and one after every job, in order, pass"),
    jm("A06-ledger-unread-accepted", '        if entry.get("read_ok") is not True:', '        if False:', "a ledger whose counters could not be read passes"),
    jm("A07-ledger-core-unchecked", '        if entry.get("core_pid") != core_pid:', '        if False:', "a ledger read for another core than the session's passes"),
    jm("A08-ledger-schema-unchecked", '        if entry.get("schema") != LEDGER_SCHEMA:', '        if False:', "a ledger of another schema passes"),
    jm("A09-ledger-roles-need-both-faults", 'if set(roles) != set(LEDGER_ROLES) or not all(', 'if set(roles) != set(LEDGER_ROLES) and not all(',
       "a ledger with a role too many, or a figure below zero, passes (only both together fail)"),
    jm("A10-ledger-negative-accepted", 'roles[n][k] >= 0.0 for n in LEDGER_ROLES', 'True for n in LEDGER_ROLES', "a ledger with a figure below zero passes"),
    jm("A11-ledger-sum-unchecked", 'if not is_number(total.get(key)) or abs(added - total[key]) > LEDGER_SUM_SLACK_MB:', 'if not is_number(total.get(key)):',
       "a ledger whose roles do not add up to its total passes"),
    jm("A12-ledger-sum-slack-wide", 'LEDGER_SUM_SLACK_MB = 0.6 ', 'LEDGER_SUM_SLACK_MB = 600.0 ', "a ledger whose total is hundreds of MB off its roles passes"),
    jm("A13-ledger-sum-slack-nil", 'LEDGER_SUM_SLACK_MB = 0.6 ', 'LEDGER_SUM_SLACK_MB = 0.0 ', "the rounding of a ledger's own figures fails it"),
    jm("A14-ledger-empty-card-accepted", 'if not (is_number(total.get("dedicated_mb")) and total["dedicated_mb"] > 0.0):', 'if not is_number(total.get("dedicated_mb")):',
       "a ledger of a card with nothing on it (counters that read nothing) passes"),
    jm("A15-others-include-the-core", 'others[leg] = round(before["total"]["dedicated_mb"] - before["roles"]["core"]["dedicated_mb"], 1)', 'others[leg] = round(before["total"]["dedicated_mb"], 1)',
       "everything but the core is told as everything"),
    jm("A16-worker-after-reads-the-gateway", 'worker_after[leg] = after["roles"]["worker"]["dedicated_mb"]', 'worker_after[leg] = after["roles"]["gateway"]["dedicated_mb"]',
       "the worker's footprint after a job is the gateway's"),
    jm("A17-others-read-after-the-job", '        if before and is_number(before["total"].get("dedicated_mb")):\n            others[leg] = round(before["total"]["dedicated_mb"] - before["roles"]["core"]["dedicated_mb"], 1)',
       '        if after and before and is_number(before["total"].get("dedicated_mb")) and is_number(after["total"].get("dedicated_mb")):\n            others[leg] = round(after["total"]["dedicated_mb"] - before["roles"]["core"]["dedicated_mb"], 1)',
       "what the others held at dispatch is taken from the total of the ledger read after the job"),
    jm("A18-ledger-readings-not-in-report", 'report["ledger_readings"] = ledger_readings(session.get("ledgers"), fx, [leg["id"] for leg in legs])',
       'report["ledger_readings"] = ledger_readings(None, fx, [leg["id"] for leg in legs])', "the report carries no ledger readings"),
    jm("A19-ledger-lines-not-printed", 'for line in ledger_lines(report["ledger_readings"]):', 'for line in []:', "the command prints nothing of who held the card"),
    jm("A20-session-keys-not-passed", '"geometry", "record_version", "record_errors", "ledgers", "ps_host")}', '"geometry")}', "the command hands the judge a session without its version, failed reads and ledgers"),
    jm("A21-adapter-before-dropped", '"adapter_before_mb": (vram.get("adapter_before") or {}).get("dedicated_mb"),', '"adapter_before_mb": None,', "the runner's adapter-wide counter at dispatch is not carried"),
    jm("A22-version-drifts-from-the-script", 'RECORD_VERSION = 2 ', 'RECORD_VERSION = 3 ', "the judge reads a record version the script does not write"),
    gm("H01-core-by-name-only", '    if (core_pid and int(row.get("pid") or 0) == int(core_pid)) or name == "zethus-core":', '    if name == "zethus-core":', "the pid the session started is not its core"),
    gm("H02-core-by-pid-only", '    if (core_pid and int(row.get("pid") or 0) == int(core_pid)) or name == "zethus-core":', '    if (core_pid and int(row.get("pid") or 0) == int(core_pid)):',
       "a zethus-core the session did not start is another tenant's"),
    gm("H03-every-zethus-python-a-worker", '        return "gateway" if "uvicorn" in str(work.get("commandline") or "") else "worker"', '        return "worker"', "the gateway is counted as its worker"),
    gm("H04-every-zethus-python-a-gateway", '        return "gateway" if "uvicorn" in str(work.get("commandline") or "") else "worker"', '        return "gateway"', "the worker is counted as the gateway"),
    gm("H05-a-strangers-python-is-a-worker", '    work = workloads.get(int(row.get("pid") or 0))\n', '    work = workloads.get(int(row.get("pid") or 0)) or ({} if name == "python" else None)\n',
       "a python the session did not start is counted as its worker"),
    gm("H06-shell-not-recognised", '    return "shell" if name in shell_names else "other"', '    return "other"', "the compositor is another tenant"),
    gm("H07-listed-bar-low", 'LISTED_MIN_MB = 16.0 ', 'LISTED_MIN_MB = 1.0 ', "a holder of a few MB is listed"),
    gm("H08-listed-bar-high", 'LISTED_MIN_MB = 16.0 ', 'LISTED_MIN_MB = 100.0 ', "a holder of tens of MB is left out of the list"),
    gm("H09-holders-unsorted", '    holders.sort(key=lambda h: h["dedicated_mb"] + h["shared_mb"], reverse=True)', '    pass', "the holders are not listed largest first"),
    gm("H10-holders-uncapped", '"holders": holders[:LISTED_MAX],', '"holders": holders,', "the list of holders has no end"),
    gm("H11-ledger-always-read", '"read_ok": bool(rows) and total["dedicated_mb"] > 0.0,', '"read_ok": True,', "a ledger of nothing says it read the counters"),
    gm("H12-ledger-read-without-memory", '"read_ok": bool(rows) and total["dedicated_mb"] > 0.0,', '"read_ok": bool(rows),', "rows that hold nothing read as a card with nothing on it"),
    gm("H13-core-pid-unrecorded", '"core_pid": core_pid,', '"core_pid": None,', "the ledger does not say which core it was made for"),
    gm("H14-shared-not-summed", '        roles[role]["shared_mb"] += shr\n', '', "a role's shared memory is never added up"),
    gm("H15-unread-summary-says-nothing", '    if not doc.get("read_ok"):', '    if False:', "the one line of a ledger that could not read the counters reads as a card with nothing on it"),
    gm("H16-no-reading-made", 'READ_TRIES = 2 ', 'READ_TRIES = 0 ', "the helper reads no counters at all"),
    gm("H17-listed-by-dedicated-only", '        if ded >= LISTED_MIN_MB or shr >= LISTED_MIN_MB:', '        if ded >= LISTED_MIN_MB:', "a process holding shared memory only is left out of the list"),
    gm("H18-summary-prints-shared", """f"{name} {r[name]['dedicated_mb']:.0f}" for name in ROLES""", """f"{name} {r[name]['shared_mb']:.0f}" for name in ROLES""", "the line says shared where it says dedicated"),
    sm("S58-digest-by-get-filehash", "try { return ([BitConverter]::ToString($sha.ComputeHash($stream)) -replace '-', '').ToLower() } finally { $stream.Dispose() }",
       "try { return (Get-FileHash -Algorithm SHA256 $path).Hash.ToLower() } finally { $stream.Dispose() }", "the digest needs Get-FileHash, which a harness-started Windows PowerShell does not have"),
    sm("S59-digest-errors-escape", "    } catch { return $null } finally { $sha.Dispose() }", "    } finally { $sha.Dispose() }", "a file that cannot be read for its digest is an error, not a null"),
    sm("S60-digest-upper-case", "-replace '-', '').ToLower() }", "-replace '-', '').ToUpper() }", "the digest is in capitals, and never equals the judge's"),
    sm("S61-digest-with-dashes", " -replace '-', '').ToLower() }", ").ToLower() }", "the digest keeps the dashes of .NET's own spelling"),
    sm("S62-no-ledger-before-a-job", '        [void]$ledgers.Add((Get-GpuLedger "before_$($job.id)"))\n', '', "who holds the card is not read before a job"),
    sm("S63-no-ledger-after-a-job", '        [void]$ledgers.Add((Get-GpuLedger "after_$($job.id)"))\n', '', "who holds the card is not read after a job"),
    sm("S64-ledgers-unrecorded", '                ledgers = @($ledgers)\n', '', "the ledgers are read and left out of the record"),
    sm("S65-version-unrecorded", "record_version = 2; cell = $Cell; ticket = $def.ticket; tag = $Tag; run_root = $root; head = $head; dirty_files",
       "cell = $Cell; ticket = $def.ticket; tag = $Tag; run_root = $root; head = $head; dirty_files", "the record names no version"),
    sm("S66-version-drifts", "record_version = 2; cell = $Cell; ticket = $def.ticket; tag = $Tag; run_root = $root; head = $head; dirty_files",
       "record_version = 3; cell = $Cell; ticket = $def.ticket; tag = $Tag; run_root = $root; head = $head; dirty_files", "the record names a version the judge does not read"),
    sm("S67-record-errors-unrecorded", "ps_host = $psHost; record_errors = @($recordErrors)", "ps_host = $psHost", "the failed reads are collected and left out of the record"),
    sm("S68-ps-host-unrecorded", "ps_host = $psHost; record_errors = @($recordErrors)", "record_errors = @($recordErrors)", "the record does not say which PowerShell ran the session"),
    sm("S69-missing-gateway-log-is-clean", '    else { [void]$recordErrors.Add("no gateway log at ${gwLog}: the shim lines cannot be counted") }', '    else { $shimLines = 0 }',
       "a gateway log that is not there counts as no shim lines"),
    sm("S70-shim-count-defaults-to-zero", '$coreAlive = $false; $shimLines = -1; $repoShaAfter = $null; $changedDuring = @()', '$coreAlive = $false; $shimLines = 0; $repoShaAfter = $null; $changedDuring = @()',
       "a shim count that was never made reads as zero"),
    sm("S71-route-digest-after-unchecked", '    if (-not $repoShaAfter) { [void]$recordErrors.Add("the repository\'s route table could not be read for its digest at the end of the session") }\n', '',
       "a route table that cannot be read at the end is not a failed read"),
    sm("S72-git-failure-ignored", '        if ($LASTEXITCODE -ne 0) { [void]$recordErrors.Add("git diff exited ${LASTEXITCODE}: whether code moved during the session is not known") }\n', '',
       "a git that failed reads as no file changed"),
    sm("S73-failed-reads-do-not-fail-the-session", """$($recordErrors -join ' | ')"; $failed = $true }""", """$($recordErrors -join ' | ')" }""", "a record with failed reads is named and the session is not failed"),
    sm("S74-short-record-without-legs", "                record_errors = @($recordErrors); legs = @($legs) }) | ConvertTo-Json -Depth 6)", "                record_errors = @($recordErrors) }) | ConvertTo-Json -Depth 6)",
       "the record written in place of one that would not serialize carries no legs"),
    sm("S75-short-record-hides-the-reason", '[void]$recordErrors.Add("the record could not be written whole: $($_.Exception.Message)")', '[void]$recordErrors.Add("the record could not be written whole")',
       "the short record does not say why the whole one was not written"),
    sm("S76-unread-ledger-reads-ok", "$unread = [ordered]@{ schema = 'zethus.gpu_ledger/1'; label = $label; read_ok = $false }", "$unread = [ordered]@{ schema = 'zethus.gpu_ledger/1'; label = $label; read_ok = $true }",
       "a ledger that could not be made is recorded as one that was"),
    sm("S77-ledger-for-no-core", "--core-pid ([int]$core.Id)", "--core-pid 0", "the ledger is told no core pid, so the core is just another tenant"),
    sm("S78-ledger-label-lost", "--label $label --out $file", "--label ledger --out $file", "every ledger carries the same label"),
    sm("S79-ledger-lease-not-passed", " --lease $lease 2>&1)", " 2>&1)", "the ledger helper reads its default lease, not the shared checkout's"),
    sm("S80-ledger-line-not-printed", '        if ($said.Count -gt 0) { "$($said[-1])" | Out-Host }', '        $null = 0', "the session never says what a ledger read"),
    sm("S81-ledger-file-elsewhere", '$file = Join-Path $log "ledger_$label.json"', '$file = Join-Path $env:TEMP "ledger_$label.json"', "the ledger files are not kept with the session's log"),
    ("S82-gemm-check-hashes-by-get-filehash", GEMM_CHECK, "try { return ([BitConverter]::ToString($sha.ComputeHash($stream)) -replace '-', '').ToLower() } finally { $stream.Dispose() }",
     "try { return (Get-FileHash -Algorithm SHA256 $Path).Hash.ToLower() } finally { $stream.Dispose() }", "the GPU gemm check's receipt digests need a cmdlet a harness-started Windows PowerShell lacks", FULL),
    ("S83-h3-official-hashes-by-get-filehash", H3_OFFICIAL, "try { return ([BitConverter]::ToString($sha.ComputeHash($stream)) -replace '-', '').ToLower() } finally { $stream.Dispose() }",
     "try { return (Get-FileHash -Algorithm SHA256 $path).Hash.ToLower() } finally { $stream.Dispose() }", "the H3 official session's provenance digests need the same cmdlet", FULL),
    # ---- the judge: c4, the cancel inside the video VAE decode (Z-267, msg-096), held to the bound and to the phase it names
    jm("Y01-vae-cancel-not-judged", ', ("c4", vae_cancel_at, VAE_CANCEL_PHASE)):', ',):', "the cancel inside the video VAE decode is never held to the bound"),
    jm("Y02-vae-cancel-takes-the-denoise-trigger", '("c4", vae_cancel_at, VAE_CANCEL_PHASE)', '("c4", cancel_at, VAE_CANCEL_PHASE)', "c4 is judged against c2's trigger"),
    jm("Y03-vae-phase-not-held", ' and (phase_rule is None or want_status == phase_rule)', '', "a c4 whose trigger names another phase than the decode passes"),
    jm("Y04-denoise-cancel-held-to-the-decode", '("c2", cancel_at, None)', '("c2", cancel_at, VAE_CANCEL_PHASE)', "c2 is held to c4's phase"),
    jm("Y05-landing-unchecked", 'landed == VAE_CANCEL_PHASE, f"the timeline ends in', 'True, f"the timeline ends in', "a c4 that landed in another phase passes"),
    jm("Y06-landing-read-from-the-first-row", 'landed = rows[-1]["phase"] if rows else None', 'landed = rows[0]["phase"] if rows else None', "the landing is read from the job's first row"),
    jm("Y07-landing-any-row", 'landed = rows[-1]["phase"] if rows else None', 'landed = VAE_CANCEL_PHASE if any(row["phase"] == VAE_CANCEL_PHASE for row in rows) else None',
       "a timeline that went on past the decode still counts as landed in it"),
    jm("Y08-landing-unknown-passes", 'landed = rows[-1]["phase"] if rows else None', 'landed = rows[-1]["phase"] if rows else VAE_CANCEL_PHASE', "a job with no timeline counts as landed in the decode"),
    jm("Y09-plan-check-forgives-a-missing-c4", 'missing = sorted(set(PLAN) - set(by_id))', 'missing = sorted(set(PLAN) - set(by_id) - {"c4"})', "a session that ran no cancel inside the VAE decode passes the plan check"),
    jm("Y10-plan-c4-a-completion", '"c4": "cancel"}', '"c4": "completion"}', "the plan has c4 as a completion"),
    jm("Y11-vae-trigger-drifts", 'VAE_CANCEL_AT = "vae_decode:1"', 'VAE_CANCEL_AT = "vae_decode:2"', "the judge's c4 trigger is not the session's default"),
    jm("Y12-vae-phase-drifts", 'VAE_CANCEL_PHASE = "vae_decode"', 'VAE_CANCEL_PHASE = "audio_vocoder"', "the phase c4 is held to is not the decode"),
    jm("Y13-vae-trigger-not-read-from-the-record", 'vae_cancel_at = str(session.get("vae_cancel_at") or VAE_CANCEL_AT)', 'vae_cancel_at = VAE_CANCEL_AT',
       "the judge ignores the trigger the session recorded for c4"),
    jm("Y14-landing-not-in-the-readings", 'reading["landed_in"] = {"phase": rows[-1]["phase"], "step": rows[-1]["step"], "t": rows[-1]["t"]} if rows else None', 'reading["landed_in"] = None',
       "the readings carry no phase the cancel found the job in"),
    jm("Y15-landing-line-reworded", "the cancel found the job in the {landed['phase']} phase", "the cancel was seen in the {landed['phase']} phase", "the reading line does not say where the cancel found the job"),
    jm("Y16-landing-unknown-says-nothing", """if landed else f"  [READ] {leg_id} the core's timeline has no row, so the phase the cancel found the job in is not known")""", 'if landed else "")',
       "a cancel whose timeline has no row is read as nothing"),
    jm("Y17-law-sentence-dropped", """; the law (CONFORMANCE.md section 7) binds at any moment, so a claim of it needs every phase measured - this leg measures {landed['phase']}\"""", '"',
       "the reading line does not say that a claim of the law needs every phase measured"),
    # ---- the session script: c4
    sm("S84-no-vae-cancel-leg-in-the-plan", "@{ id = 'c3'; kind = 'completion'; cancel_at = '' },\n          @{ id = 'c4'; kind = 'cancel'; cancel_at = $VaeCancelAt })", "@{ id = 'c3'; kind = 'completion'; cancel_at = '' })",
       "the session's plan has no cancel inside the video VAE decode"),
    sm("S85-vae-cancel-takes-the-denoise-trigger", "@{ id = 'c4'; kind = 'cancel'; cancel_at = $VaeCancelAt }", "@{ id = 'c4'; kind = 'cancel'; cancel_at = $CancelAt }", "c4 is run with c2's trigger"),
    sm("S86-vae-switch-never-read", "if ($NoVaeCancel) { $plan = @($plan | Where-Object { $_.id -ne 'c4' }) }", "$null = 0", "-NoVaeCancel is declared and does nothing"),
    sm("S87-vae-switch-drops-the-repeat", "if ($NoVaeCancel) { $plan = @($plan | Where-Object { $_.id -ne 'c4' }) }", "if ($NoVaeCancel) { $plan = @($plan | Where-Object { $_.id -ne 'c3' }) }", "-NoVaeCancel leaves out the repeat"),
    sm("S88-vae-trigger-unrecorded", "vae_cancel_at = $VaeCancelAt;", "vae_cancel = $VaeCancelAt;", "the record carries no trigger for c4 the judge reads"),
    sm("S89-live-leg-gets-the-denoise-trigger", "$legExit = Invoke-Runner $job.kind $jobTag $runLog $job.cancel_at", "$legExit = Invoke-Runner $job.kind $jobTag $runLog $CancelAt",
       "the live legs run every cancel at c2's trigger (the dry run, which reads the plan, does not show it)"),
    sm("S90-runner-ignores-its-trigger-argument", "$runnerArgs = Get-RunnerArgs $kind $jobTag $trigger", "$runnerArgs = Get-RunnerArgs $kind $jobTag $CancelAt", "the live runner's command line takes c2's trigger whatever the leg"),
    sm("S91-dry-run-prints-the-denoise-trigger", '(Get-RunnerArgs $job.kind "${Tag}_$($job.id)" $job.cancel_at)', '(Get-RunnerArgs $job.kind "${Tag}_$($job.id)" $CancelAt)',
       "the dry run prints c2's trigger on c4's line"),
    sm("S92-vae-trigger-default-drifts", '[string]$VaeCancelAt = "vae_decode:1",', '[string]$VaeCancelAt = "vae_decode:2",', "c4's default trigger is not the judge's"),
    sm("S93-vae-switch-undeclared", "    [switch]$NoVaeCancel,             # leave c4 out (the same)\n", "", "-NoVaeCancel is read and never declared"),
    # ---- the provisional route table tool
    ("V01-table-flag-ignored", PROV, "source = args.table", "source = TABLE", "--table is accepted and the tool copies its own tree's table", FULL),
]


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def run(cmd: list[str], timeout: int) -> tuple[int, str, bool]:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=str(LANE))
        fails = [ln.strip() for ln in proc.stdout.splitlines() if "[FAIL]" in ln]
        crashed = "Traceback" in proc.stderr or "Traceback" in proc.stdout
        return proc.returncode, " | ".join(f[:150] for f in fails[:3]) or proc.stderr.strip()[-220:], crashed
    except subprocess.TimeoutExpired:
        return 124, "the check timed out", True


def main() -> int:
    only = set(sys.argv[1:])
    files = {m[1] for m in M}
    originals = {p: p.read_bytes() for p in files}
    hashes = {p: sha(b) for p, b in originals.items()}
    results = []
    for name, target, find, replace, expect, cmd in M:
        if only and name not in only:
            continue
        text = originals[target].decode("utf-8")
        crlf = "\r\n" in text
        f, r = (find.replace("\n", "\r\n"), replace.replace("\n", "\r\n")) if crlf else (find, replace)
        count = text.count(f)
        if count != 1:
            print(f"[{name}] NOT APPLIED: the find string occurs {count} times", flush=True)
            results.append({"mutant": name, "verdict": "not applied", "count": count})
            continue
        start = time.time()
        try:
            target.write_bytes(text.replace(f, r).encode("utf-8"))
            code, why, crashed = run(cmd, 300)
        finally:
            target.write_bytes(originals[target])
            if sha(target.read_bytes()) != hashes[target]:
                raise SystemExit(f"restore of {target} failed")
        verdict = "SURVIVED" if code == 0 else ("KILLED" if not crashed or "[FAIL]" in why else "CRASHED")
        print(f"[{name}] {verdict} (exit {code}, {time.time() - start:.0f} s)  models: {expect}\n      {why}", flush=True)
        results.append({"mutant": name, "verdict": verdict, "exit": code, "why": why, "models": expect})
    out = LANE / "Temp" / "cell_mutants.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    bad = [x["mutant"] for x in results if x["verdict"] != "KILLED"]
    print(f"mutants: {len(results)}, killed: {sum(1 for x in results if x['verdict'] == 'KILLED')}, others: {bad}")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())

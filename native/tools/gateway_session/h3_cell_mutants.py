"""Mutation check for the FastH3 cell session (Z-253): the proof that h3_cell_check.py's self-test would notice if the judge, the session script or the floor tool were wrong.

Each mutant is ONE edit of one file. Three kinds:

  G  generated from the judge's own text: every check(...) in h3_cell_check.judge() is dropped in turn (its verdict becomes True), every conjunct of every check is dropped in turn
     (that term becomes True), and every strict or non-strict comparison in a check has its boundary moved one notch (>= becomes >, < becomes <=). A mutant that survives is a check, a
     term or a boundary no fault in the self-test depends on: add the fault, or argue the mutant equivalent in EQUIVALENT below (the argument is printed with the run).
  J  written by hand against the rest of h3_cell_check.py (the loader, the gate-log reader, the digests, the constants, the command line) and provisional_floor.py;
  S  written by hand against h3_cell_session.ps1 (a runner or post-step argument, a record key, the floor call, a teardown step changed).

The command that must go red is h3_cell_check.py's own self-test (the judge part for G and J mutants, the part that binds the session script for S mutants; the floor tool's own
self-test runs first for its mutants). A mutant is KILLED only by a [FAIL] row: a crash does not count; a mutant whose edit no longer applies (a find string that is not in its
file exactly once) is reported as NOT APPLIED so the table cannot silently rot. Every file is restored byte for byte after each mutant (the hash is verified).

    python native/tools/gateway_session/h3_cell_mutants.py                 # every mutant
    python native/tools/gateway_session/h3_cell_mutants.py NAME ...        # only these (exact names)
    python native/tools/gateway_session/h3_cell_mutants.py --kind G|J|S    # only that kind
    python native/tools/gateway_session/h3_cell_mutants.py --list          # the names and what each models, nothing run
    python native/tools/gateway_session/h3_cell_mutants.py --check-anchors # every hand-written edit still applies, nothing run

Exit 0 when every mutant was killed or is argued equivalent. The files are edited in place while this runs: run it on a tree nobody else reads from (a lane). If it is interrupted,
`git diff` shows what was left. Results go to Temp/h3_cell_mutants.json under this tree (gitignored). What no mutant here can reach: the machine gates of the session script (RAM,
queue, listeners, checkpoints, freshness) - they read the live machine and are exercised by `h3_cell_session.ps1 -PreflightOnly`, not by a synthetic self-test."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

GS = Path(__file__).resolve().parent
LANE = GS.parents[2]
CHECK = GS / "h3_cell_check.py"
SESSION = GS / "h3_cell_session.ps1"
FLOOR = GS / "provisional_floor.py"
PY = sys.executable
JUDGE_PART = [PY, str(CHECK), "--self-test", "--part", "judge"]
SCRIPT_PART = [PY, str(CHECK), "--self-test", "--part", "script"]
BINDING_PART = [PY, str(CHECK), "--self-test", "--part", "binding"]
FLOOR_TEST = [PY, str(FLOOR), "--self-test"]

# generated mutants that no fault can reach, with the argument (key: the mutant's name). An entry whose name no longer exists is reported, so this list cannot rot either.
EQUIVALENT: dict[str, str] = {
    "G:the-session-served-the-baseline-s-geometry-as-:c0":
        "'want is not None' is implied by 'even': with no geometry to expect the grid defaults to 0x0, which is not a positive even pair, so 'even' is False",
    "G:the-repository-s-own-route-entry-already-reads:c0":
        "'bool(entry)' is implied by the rank chain: an absent entry ranks -1, and no minimum is -1 or lower and 0 or higher at once",
    "G:the-gateway-s-own-health-names-the-same-manife:c0": "'bool(views)' is implied by names == {manifest}: no reading names no manifest, and the empty set is never the one-element set",
    "G:every-job-ran-on-the-one-core-process-the-sess:c0": "'len(pids) == 1' is implied by pids == {core_pid}: a set equal to a one-element set has one element",
    "G:f-i-the-merged-receipt-is-this-job-s-receipt-p:c0": "'merged is not None' is implied by own == theirs: a job's own receipt is never empty and a missing merged receipt reads as {}",
    "G:f-i-the-merged-receipt-is-this-job-s-receipt-p:c4": "'bool(anc)' is implied by last_name(anc) == the dump's name: a missing anchor path has no name",
    "G:f-i-the-phase-3-gate-ran-on-the-merged-receipt:c2": "'gv.get(\"read\") is True' is implied by 'tally is not None': a log that was not read has no tally",
    "G:f-i-the-gate-s-log-shows-the-arms-ran-join-arm:c0": "'gv.get(\"read\") is True' is implied by all(arms.values()): a log that was not read shows no arm",
}

# ---------------------------------------------------------------------------------------------------------------- the hand-written mutants
# (name, file, find, replace, what it models, the commands that must go red - the first red one kills)
M: list[tuple] = []


def jm(name: str, find: str, replace: str, what: str, cmds=None) -> None:
    M.append((name, CHECK, find, replace, what, cmds or [JUDGE_PART]))


def sm(name: str, find: str, replace: str, what: str) -> None:
    M.append((name, SESSION, find, replace, what, [BINDING_PART]))


def fm(name: str, find: str, replace: str, what: str) -> None:
    M.append((name, FLOOR, find, replace, what, [FLOOR_TEST, JUDGE_PART]))


# ---------------------------------------------------------------------------------------------------------------- J: the judge's constants, loader, helpers and command line
BOTH = [JUDGE_PART, BINDING_PART]          # a constant the judge shares with the session script: the self-test's synthetic session agrees with it whatever it is, the binding does not
# not mutated here: the plan (PLAN), the reference's drive paths (REFERENCE_JOBS) and the baseline's path (CELL["baseline"]) in the judge. The synthetic session and the self-test's vectors are
# built from them and index by their literal names, so changing one only crashes the builder (a crash is not a kill here). The divergence they guard against, the script's plan, drive paths and
# baseline path not being the judge's, is exercised from the script's side by S:plan-*, S:reference-* and S:args-*.
jm("J:record-version", "RECORD_VERSION = 1 ", "RECORD_VERSION = 2 ", "the judge reads another legs.json version than the script writes", BOTH)
jm("J:post-version", "POST_VERSION = 1 ", "POST_VERSION = 2 ", "the judge reads another post.json version than the script writes", BOTH)
jm("J:cell-model", '"model": "FastH3-Omni-8-Step-V1-pruned_rank8_int8_convrot"', '"model": "FastH3-Omni-8-Step-V1-pruned_rank8_int8"', "the judge's model id is not the baseline's and the script's", BOTH)
jm("J:cell-anchor-receipt", "20261029-234000_z148_fasth3_legacy_anchor", "20261029-234001_z148_fasth3_legacy_anchor", "the judge's anchor receipt is not the script's", BOTH)
jm("J:cell-engine", '"baseline": "tools/baselines/h3_fasth3_omni_short.json", "engine": "zethus-core"', '"baseline": "tools/baselines/h3_fasth3_omni_short.json", "engine": "zethus-engine"', "the judge expects another engine name than the core reports")
jm("J:cell-capability", '"capability_cell": "windows+gfx1100"', '"capability_cell": "windows+gfx1030"', "the judge's capability cell is not the route entry's")
jm("J:cell-core-floor", '"core_floor_mb": 1000.0', '"core_floor_mb": 100.0', "the idle-card floor of the core is lowered")
jm("J:text-hidden", "TEXT_HIDDEN = 5120 ", "TEXT_HIDDEN = 4096 ", "the staged text states' hidden size is another encoder's")
jm("J:hybrid-kernels", 'HYBRID_KERNELS = ("hip.gemm", "hip.ops", "hip.vsa")', 'HYBRID_KERNELS = ("hip.gemm", "hip.ops")', "the VSA kernel is no longer required of the hybrid job")
jm("J:merge-keys", 'MERGE_KEYS = ("quality", "latent_compare", "cancel_latency_ms", "cancel_receipt")', 'MERGE_KEYS = ("quality", "latent_compare", "cancel_latency_ms")', "the merged receipt is compared with the receipt without one of the keys the comparison adds")
jm("J:gate-tally-unanchored", r'GATE_TALLY = re.compile(r"^\[(\d+) PASS / (\d+) FAIL\]$")', r'GATE_TALLY = re.compile(r"\[(\d+) PASS / (\d+) FAIL\]")', "a tally anywhere in a line counts")
jm("J:gate-tally-digits", r'GATE_TALLY = re.compile(r"^\[(\d+) PASS / (\d+) FAIL\]$")', r'GATE_TALLY = re.compile(r"^\[(\d*) PASS / (\d*) FAIL\]$")', "a tally with no digits matches")
jm("J:vsa-line", 'VSA_LOG_LINE = "H3 sparse attention (h3_fasth3_omni): VSA"', 'VSA_LOG_LINE = "VSA"', "the VSA startup line is looked for by one word")
jm("J:gate-speed-word", 'GATE_SPEED = "[speed] converged"', 'GATE_SPEED = "[speed]"', "the speed line is looked for by a looser prefix")
jm("J:loose-utf16-bom", r'if raw.startswith((b"\xff\xfe", b"\xfe\xff")):', r'if raw.startswith(b"\xff\xfe"):', "a big-endian UTF-16 log is read as UTF-8")
jm("J:loose-utf8-bom", r'return raw[3:].decode("utf-8", errors="replace")', r'return raw[2:].decode("utf-8", errors="replace")', "the UTF-8 byte order mark is cut one byte short")
jm("J:loose-utf16-bare", r'if len(raw) >= 4 and raw[1:2] == b"\x00" and raw[3:4] == b"\x00":', r'if len(raw) >= 4 and (raw[1:2] == b"\x00" or raw[3:4] == b"\x00"):', "a UTF-16 log with no byte order mark is guessed from one NUL")
jm("J:json-loose-error", '        return json.loads(read_text_loose(path) or "")\n    except ValueError:', '        return json.loads(read_text_loose(path) or "")\n    except KeyError:', "a log that is not JSON raises instead of reading as nothing")
jm("J:last-name-split", r'return re.split(r"[\\/]", str(text or ""))[-1]', r'return re.split(r"[\\]", str(text or ""))[-1]', "a forward-slash path has no last name")
jm("J:norm-case", "return os.path.normcase(os.path.normpath(s)) if", "return os.path.normpath(s) if", "paths that differ in case are different")
jm("J:norm-which", r'if re.search(r"[\\/]|^[A-Za-z]:", s) else s', r'if re.search(r"[\\]", s) else s', "a path with forward slashes is not normalized")
jm("J:args-equal-len", "return len(got) == len(want) and all(", "return len(got) >= len(want) and all(", "an argument list with extra arguments equals the wanted one")
jm("J:args-equal-each", "all(norm(g) == norm(w) for g, w in zip(got, want))", "all(True for g, w in zip(got, want))", "the arguments are not compared")
jm("J:bundle-cell", 'or doc.get("cell") != KEY:', "or False:", "a record of another cell is read as this one")
jm("J:bundle-relative", "path = run_root / path\n", "path = ROOT / path\n", "a relative receipt path resolves under this tree instead of the session's run root")
jm("J:bundle-claim", 'run_root / "native" / "qualification" / f"{KEY}.json"', 'run_root / "native" / "qualification" / f"{KEY}_x.json"', "the committed claim is looked for under another name")
jm("J:bundle-prov-sha", '"prov_sha": hashlib.sha256(prov_file.read_bytes()).hexdigest() if prov_file.is_file() else None,', '"prov_sha": None,', "the floor copy's digest is never taken")
jm("J:request-negative", 'frozen.get("negative_prompt", "")', 'frozen.get("negative_prompt", "x")', "a baseline with no negative prompt expects one")
jm("J:request-format", '''{frozen['height']}", "seed": frozen["seed"], "format": "h264"''', '''{frozen['height']}", "seed": frozen["seed"], "format": "prores"''', "the request's format is not the runner's default")
jm("J:geometry-ceiling", "{-(-int(frozen['width']) // snap)}", "{int(frozen['width']) // snap}", "the grid is the size over the snap, rounded down")
jm("J:geometry-snap-zero", "if snap <= 0:\n        return None", "if snap < 0:\n        return None", "a manifest with no snap serves a geometry")
jm("J:digest-hash", "return hashlib.sha256(values.tobytes()).hexdigest()", "return hashlib.sha1(values.tobytes()).hexdigest()", "the tensor digest is another hash")
jm("J:gate-view-last-tally", "        if m:\n            tally = (int(m.group(1)), int(m.group(2)))", "        if m and tally is None:\n            tally = (int(m.group(1)), int(m.group(2)))", "the first tally in a gate log wins, not the last")
jm("J:gate-view-cancel", 'any(ln.startswith("PASS") and GATE_CANCEL in ln for ln in lines)', "any(GATE_CANCEL in ln for ln in lines)", "a cancel arm that FAILED counts as one that ran")
jm("J:gate-view-reference", 'any(ln.startswith("PASS") and GATE_REFERENCE in ln for ln in lines)', "any(GATE_REFERENCE in ln for ln in lines)", "a determinism arm that FAILED counts as one that ran")
jm("J:facts-converged", 'fx["converged_step_s"] = steps[-1] if steps else None', 'fx["converged_step_s"] = steps[0] if steps else None', "the converged step is the first, not the last")
jm("J:facts-steady", 'fx["steady_step_ms"] = steps[-1] * 1000.0', 'fx["steady_step_ms"] = steps[-1]', "the steady step is in seconds, not milliseconds")
jm("J:facts-numbers", "if lc.is_number(s)]", "if True]", "a step time that is not a number is kept")
jm("J:derived-cap", 'cap_mb = float(tol["memory"]["vram_dedicated_peak_mb_max"])', 'cap_mb = float(tol["memory"]["vram_dedicated_peak_mb_max"]) + 2000.0', "the dedicated-memory bound is looser than the baseline's")
jm("J:derived-cancel", 'cancel_ms = float(tol["cancel"]["cancel_latency_ms_max"])', 'cancel_ms = float(tol["cancel"]["cancel_latency_ms_max"]) + 100.0', "the cancel bound is looser than the baseline's")
jm("J:derived-cancel-at", 'cancel_at = str(doc.get("cancel_at") or "denoise:3")', 'cancel_at = str(doc.get("cancel_at") or "denoise:5")', "the default trigger is another one")
jm("J:derived-manifest-name", 'manifest_name = "native_routes.json" if in_tree else', 'manifest_name = "native_routes.json" if not in_tree else', "the manifest in force is named the wrong way round")
jm("J:derived-in-tree", 'in_tree = routes.get("mode") == "in_tree"', 'in_tree = routes.get("mode") != "in_tree"', "a floor-copy session is judged as in-tree")
jm("J:main-exit", "    return 0 if ok else 1\n", "    return 0\n", "the command line exits 0 on a red verdict")
jm("J:main-receipt-name", "{report['verdict'].lower()}.json", "pass.json", "a failing check's receipt is named for a pass")
jm("J:binding-record-sep", r'''elif ch in ";\n" and depth == 1:''', r'''elif ch in ";\n":''', "a statement of a nested hashtable is read as a key of the outer one", [BINDING_PART])
jm("J:binding-record-depth", '''        elif ch in "{(":\n            depth += 1''', '''        elif ch in "{":\n            depth += 1''', "a parenthesised expression's own separators split a statement", [BINDING_PART])

# ---------------------------------------------------------------------------------------------------------------- F: the floor tool
fm("F:rank-unknown", "return LADDER.index(state) if state in LADDER else -1", "return LADDER.index(state) if state in LADDER else 0", "a state off the ladder ranks at the bottom")
fm("F:ladder-order", '"operator_verified", "graph_verified", "e2e_verified"', '"operator_verified", "e2e_verified", "graph_verified"', "two rungs of the ladder are swapped")
fm("F:entry-unique", "return rows[0] if len(rows) == 1 else None", "return rows[0] if rows else None", "a family named twice is served by its first entry")
fm("F:copy-at-floor", "if rank(state) >= rank(floor):", "if rank(state) > rank(floor):", "a family already at the floor is copied")
fm("F:copy-ladder", "if rank(floor) < 0 or rank(state) < 0:", "if rank(floor) < 0 and rank(state) < 0:", "a floor or a state off the ladder is copied")
fm("F:copy-comment", 'if not isinstance(repo.get("comment"), list):', "if False:", "a table whose comment is not lines is copied")
fm("F:copy-floor", 'out["minimum_qualification"] = state', 'out["minimum_qualification"] = floor', "the copy keeps the repository's floor")
fm("F:copy-note-order", "[note_for(floor, state, family)]", "[note_for(state, floor, family)]", "the note names the states the wrong way round")
fm("F:diff-skip", 'skip = ("minimum_qualification", "comment", "routes")', 'skip = ("minimum_qualification", "comment", "routes", "version")', "a copy with another table version is accepted")
fm("F:diff-routes", 'if repo.get("routes") != prov.get("routes"):', "if False:", "a copy with a changed entry is accepted")
fm("F:diff-ladder", "if rank(new) < 0 or rank(old) < 0:", "if rank(new) < 0 and rank(old) < 0:", "a copy whose floor is off the ladder is accepted")
fm("F:diff-state", "if new != state:", "if False:", "a copy whose floor is not the family's own state is accepted")
fm("F:diff-lowered", "if not rank(new) < rank(old):", "if False:", "a copy whose floor was not lowered is accepted")
fm("F:diff-note-count", "len(b) != len(a) + 1", "False", "a copy with the note twice is accepted")
fm("F:diff-note-prefix", "b[:len(a)] != a", "False", "a copy that rewrote the table's own comment is accepted")
fm("F:diff-note-last", "b[-1] != note_for(old, new, family)", "False", "a copy whose last comment line says something else is accepted")
fm("F:write-newline", 'json.dumps(prov, indent=2) + "\\n"', "json.dumps(prov, indent=2)", "the copy has no final newline")
fm("F:main-check-exit", "return 0 if ok else 1", "return 0", "--check exits 0 on a copy that is not the floor copy")
fm("F:main-refuse-exit", '        print(f"provisional_floor: {exc}", file=sys.stderr)\n        return 1', '        print(f"provisional_floor: {exc}", file=sys.stderr)\n        return 0', "a family that cannot be lowered exits 0")

# ---------------------------------------------------------------------------------------------------------------- S: the session script
# the plan and the command lines (-DryRun, with every switch that changes them)
sm("S:plan-c2-trigger", "@{ id = 'c2'; kind = 'cancel'; cancel_at = $CancelAt }", "@{ id = 'c2'; kind = 'cancel'; cancel_at = '' }", "the cancel leg has no trigger")
sm("S:plan-order", "@{ id = 'c2'; kind = 'cancel'; cancel_at = $CancelAt }, @{ id = 'c3'; kind = 'completion'; cancel_at = '' })", "@{ id = 'c3'; kind = 'completion'; cancel_at = '' }, @{ id = 'c2'; kind = 'cancel'; cancel_at = $CancelAt })", "the repeat runs before the cancel")
sm("S:plan-kinds", "@{ id = 'c3'; kind = 'completion'; cancel_at = '' })", "@{ id = 'c3'; kind = 'cancel'; cancel_at = '' })", "the repeat is a cancel")
sm("S:nocancel-filter", "$plan = @($plan | Where-Object { $_.id -ne 'c2' })", "$plan = @($plan | Where-Object { $_.id -ne 'c1' })", "-NoCancel drops c1")
sm("S:norepeat-filter", "$plan = @($plan | Where-Object { $_.id -ne 'c3' })", "$plan = @($plan | Where-Object { $_.id -ne 'c1' })", "-NoRepeat drops c1")
sm("S:args-steps", "'--steps', \"$($fz.steps)\"", "'--steps', '4'", "the step count is not the baseline's")
sm("S:args-seed", "'--seed', \"$($fz.seed)\"", "'--seed', '1'", "the seed is not the baseline's")
sm("S:args-frames", "'--frames', \"$($fz.frames)\"", "'--frames', '17'", "the frame count is not the baseline's")
sm("S:args-resolution", "'--resolution', $size", "'--resolution', '640x384'", "the size is not the baseline's")
sm("S:args-model", "'--model', $def.model", "'--model', 'FastH3-Omni-8-Step-V1'", "the model is not the cell's")
sm("S:args-prompt", "'--prompt', [string]$fz.prompt", "'--prompt', 'a cat'", "the prompt is not the baseline's")
sm("S:args-timeout", "'--timeout', \"$TimeoutSec\")", "'--timeout', '600')", "the timeout is not the parameter's")
sm("S:args-negative", "if ([string]$fz.negative_prompt) {", "if ($true) {", "a negative prompt is always passed")
sm("S:args-audio", "if ($fz.audio.enabled) { $a += '--expect-audio' }", "if (-not $fz.audio.enabled) { $a += '--expect-audio' }", "the audio track is expected when the baseline has none")
sm("S:args-cancel-ms", "'--test-cancel-ms', \"$cancelMs\"", "'--test-cancel-ms', \"$($cancelMs * 2)\"", "the cancel bound is twice the baseline's")
sm("S:args-cancel-at", "'--cancel-at', $trigger", "'--cancel-at', 'denoise:1'", "the trigger is fixed")
sm("S:args-engine", "$a += @('--expect-engine', 'hybrid')", "$a += @('--expect-engine', 'native')", "a completion expects the native engine")
sm("S:args-tag", "$a += @('--tag', $jobTag)", "$a += @('--tag', \"x_$jobTag\")", "the tag is not the job's")
sm("S:args-kind", "if ($kind -eq 'cancel') {", "if ($kind -ne 'cancel') {", "a completion is cancelled and a cancel completes")
sm("S:compare-videos", "'--video', $video, '--audio', $audio,", "'--video', $audio, '--audio', $video,", "the two latents are swapped")
sm("S:compare-anchor", "'--anchor', $anchorDump, '--merge-into'", "'--anchor', $def.anchorReceipt, '--merge-into'", "the latents are measured against the anchor's receipt, not its dump")
sm("S:compare-merge", "'--merge-into', $receiptPath, '--out', $merged)", "'--merge-into', $merged, '--out', $receiptPath)", "the measurement is merged into the wrong file")
sm("S:compare-cancel", "if ($cancelPath) { $a += @('--cancel-receipt', $cancelPath) }\n    return $a\n}\nfunction Get-GateArgs", "if (-not $cancelPath) { $a += @('--cancel-receipt', $cancelPath) }\n    return $a\n}\nfunction Get-GateArgs", "the cancel receipt rides with the wrong measurement")
sm("S:gate-baseline", "'--baseline', ($def.baseline -replace '\\\\', '/')", "'--baseline', $def.baseline", "the baseline is passed with backslashes")
sm("S:gate-receipt", "'--receipt', $merged, '--anchor', $def.anchorReceipt)", "'--receipt', $cancelPath, '--anchor', $def.anchorReceipt)", "the gate reads another receipt")
sm("S:gate-anchor", "'--anchor', $def.anchorReceipt)", "'--anchor', $anchorDump)", "the gate's anchor is the dump")
sm("S:gate-cancel", "if ($cancelPath) { $a += @('--cancel-receipt', $cancelPath) }\n    if ($reference)", "if (-not $cancelPath) { $a += @('--cancel-receipt', $cancelPath) }\n    if ($reference)", "the gate's cancel receipt rides with the wrong completion")
sm("S:gate-reference", "if ($reference) { $a += @('--native-reference', $reference) }", "if (-not $reference) { $a += @('--native-reference', $reference) }", "the reference rides with the wrong gate")
sm("S:reference-tag", "\"${Tag}_native_reference\"", "\"${Tag}_ref\"", "the reference's tag is another")
sm("S:reference-jobs", "'--job', \"gateway_c1=$c1Receipt\", '--job', \"gateway_c3=$c3Receipt\"", "'--job', \"gateway_c1=$c3Receipt\", '--job', \"gateway_c3=$c1Receipt\"", "the two completions are swapped in the reference")
sm("S:reference-out", "'--out', $out)", "'--out', $c1Receipt)", "the reference overwrites c1's receipt")
sm("S:dry-job-tag", "Get-RunnerArgs $job.kind \"${Tag}_$($job.id)\" $job.cancel_at", "Get-RunnerArgs $job.kind \"${Tag}-$($job.id)\" $job.cancel_at", "the dry run tags the jobs differently from the live run")
sm("S:dry-job-tag-live", "$jobTag = \"${Tag}_$($job.id)\"", "$jobTag = \"${Tag}-$($job.id)\"", "the live run tags the jobs differently from the dry run")
sm("S:dry-cancelref", "$cancelRef = if ($job.id -eq 'c1' -and $hasC2) { '<c2 receipt>' } else { '' }", "$cancelRef = if ($job.id -eq 'c1') { '<c2 receipt>' } else { '' }", "the dry run names a cancel receipt that does not exist")
sm("S:dry-refplaceholder", "$refPlaceholder = if ($hasC3) { '<reference>' } else { '' }", "$refPlaceholder = '<reference>'", "the dry run names a reference that is never made")
sm("S:dry-reference-step", "if ($hasC3) { \"post-step reference:", "if ($true) { \"post-step reference:", "the dry run plans a reference with no repeat")
sm("S:dry-nopost", "if ($NoPost) { \"post-steps: off (-NoPost)\" }", "if ($false) { \"post-steps: off (-NoPost)\" }", "-NoPost plans the post-steps")
sm("S:dry-gauge", "$(if ($NoPollGauge) { 'off (-NoPollGauge)' }", "$(if (-not $NoPollGauge) { 'off (-NoPollGauge)' }", "the dry run says the gauge is off when it is on")
sm("S:dry-intree", "$(if ($InTreeRoutes) { 'the repository''s own (in-tree)' }", "$(if (-not $InTreeRoutes) { 'the repository''s own (in-tree)' }", "the dry run names the wrong route table")
sm("S:dry-stray-line", '    "staging: the gateway is started with ZETHUS_KEEP_H3_STAGING=1', '    "post-step c9 gate: python stray.py --cancel-receipt <c2 receipt>"\n    "staging: the gateway is started with ZETHUS_KEEP_H3_STAGING=1', "the dry run prints a line the plan does not have")
sm("S:dry-banner", '"--- dry run: nothing is started, no lease is taken, no file is written"', '"--- dry run: nothing is started"', "the dry run no longer says it takes no lease and writes no file")
sm("S:dry-completions", "foreach ($job in @($plan | Where-Object { $_.kind -eq 'completion' })) {", "foreach ($job in @($plan | Where-Object { $_.kind -ne 'completion' })) {", "the dry run plans the post-steps for the cancel")
# the records (legs.json and post.json)
sm("S:rec-keep-staging", "                keep_staging = $true\n", "", "legs.json does not say the staging was kept")
sm("S:rec-core-pid", "core_pid = $core.Id;", "core_pid = 0;", "the core's pid is not recorded")
sm("S:rec-freshness", "core_alive_at_end = $coreAlive; core_freshness_exit = $freshExit;", "core_alive_at_end = $coreAlive; core_freshness_exit = 0;", "a stale core is recorded as fresh")
sm("S:rec-dirty", "dirty_files = @($dirtyBackend)\n                core_pid", "dirty_files = @()\n                core_pid", "a dirty tree is recorded as clean")
sm("S:rec-changed", "code_changed_during = @($changedDuring);", "code_changed_during = @();", "code that moved during the session is not recorded")
sm("S:rec-shim", "shim_lines = $shimLines;", "shim_lines = 0;", "the rehearsal shim lines are not counted")
sm("S:rec-cancel-at", "cancel_at = $CancelAt;", "cancel_at = 'denoise:3';", "the trigger recorded is not the one asked for")
sm("S:rec-ps-host", "ps_host = $psHost; record_errors = @($recordErrors)", "record_errors = @($recordErrors)", "the PowerShell host is not recorded")
sm("S:rec-errors", "ps_host = $psHost; record_errors = @($recordErrors)", "ps_host = $psHost; record_errors = @()", "the failed reads are not recorded")
sm("S:rec-geometry", "                geometry = $geometry\n", "                geometry = $null\n", "the geometry is not recorded")
sm("S:rec-version", "record_version = 1; cell = $Cell; ticket = $def.ticket; tag = $Tag; run_root = $root; head = $head; dirty_files", "record_version = 2; cell = $Cell; ticket = $def.ticket; tag = $Tag; run_root = $root; head = $head; dirty_files", "legs.json is another version")
sm("S:rec-head", "run_root = $root; head = $head; dirty_files = @($dirtyBackend)\n                core_pid", "run_root = $root; head = ''; dirty_files = @($dirtyBackend)\n                core_pid", "the commit is not recorded")
sm("S:rec-sha-after", "repo_sha256_after = $repoShaAfter", "repo_sha256_after = $repoShaBefore", "the table's digest after the session is its digest before")
sm("S:rec-decision", "decision = $routeDecision }", "decision = $null }", "the route decision is not recorded")
sm("S:rec-prov-file", "provisional_file = 'native_routes.provisional.json'", "provisional_file = 'routes.json'", "the floor copy is recorded under another name")
sm("S:rec-prov-floor", "provisional_floor = $provFloor; entry_state = $entryState; provisional_file", "provisional_floor = $repoFloor; entry_state = $entryState; provisional_file", "the copy's floor is recorded as the repository's")
sm("S:rec-gauge", "poll_gauge = @($gaugeFiles)", "poll_gauge = @()", "a leg's gauge files are not recorded")
sm("S:rec-gauge-on", "poll_gauge_on = [bool]$gaugeDir", "poll_gauge_on = $true", "the gauge is recorded as on when it was off")
sm("S:rec-receipt", "receipt = $receipt; runlog", "receipt = $receipt.ToLower(); runlog", "a leg's receipt path is changed")
sm("S:rec-exit", "exit = $legExit;", "exit = 0;", "a leg's failed exit is recorded as 0")
sm("S:rec-mem", "host_memory_before = $memBefore; job_record", "host_memory_before = $null; job_record", "the host memory before a leg is not recorded")
sm("S:post-skipped", "skipped = [bool]$NoPost", "skipped = $false", "a session with no post-steps says it had them")
sm("S:post-errors", "errors = @($postErrors)", "errors = @()", "the post-steps' failures are not recorded")
sm("S:post-version", "Write-Utf8 \"$log\\post.json\" (([ordered]@{ record_version = 1;", "Write-Utf8 \"$log\\post.json\" (([ordered]@{ record_version = 2;", "post.json is another version")
sm("S:post-row-exit", "gate_args = @(); gate_exit = $null; gate_log = ''", "gate_args = @(); gate_log = ''", "a post-step row has no gate exit")
sm("S:post-row-retained", "retained_dir = ''; merged = ''", "merged = ''", "a post-step row has no retained directory")
sm("S:post-ref-written", "written = [bool](Test-Path -LiteralPath $referencePath)", "written = $true", "a reference that was not written says it was")
# the machine gates and their exit codes
sm("S:refuse-pending", "{ Refuse 7 \"$($pending.Count)", "{ Refuse 1 \"$($pending.Count)", "a filed job refuses with another code")
sm("S:refuse-dirty", "Refuse 9 \"the tree the session runs from has", "Refuse 1 \"the tree the session runs from has", "a dirty tree refuses with another code")
sm("S:refuse-ram", "if ($freeRamGb -lt $MinFreeRamGb)", "if ($freeRamGb -le $MinFreeRamGb)", "the RAM bound is moved one notch")
sm("S:refuse-ram-default", "[double]$MinFreeRamGb = 30,", "[double]$MinFreeRamGb = 16,", "the session wants half the RAM")
sm("S:refuse-stale", "if ($freshExit -ne 0 -and -not $AllowStaleCore) {", "if ($freshExit -ne 0 -and $AllowStaleCore) {", "a stale core is refused only when it is allowed")
sm("S:refuse-busy", "if (-not $IgnoreBusy) { Refuse 8", "if ($IgnoreBusy) { Refuse 8", "a busy machine is refused only when it is ignored")
sm("S:refuse-pending-ignored", "-and -not $IgnorePending) { Refuse 7", "-and $IgnorePending) { Refuse 7", "a filed job is refused only when it is ignored")
sm("S:refuse-listener", "-LocalPort 31100 -State Listen", "-LocalPort 31101 -State Listen", "the Studio's port is not the one looked at")
sm("S:refuse-core", "Get-Process zethus-core -ErrorAction SilentlyContinue) { Refuse 4", "Get-Process zethus-corex -ErrorAction SilentlyContinue) { Refuse 4", "a running core is not noticed")
sm("S:refuse-dirty-allowed", "if ($dirtyBackend.Count -gt 0 -and -not $AllowDirty) {", "if ($dirtyBackend.Count -gt 0 -and $AllowDirty) {", "a dirty tree is refused only when it is allowed")
sm("S:refuse-geometry", "$gridW % 2 -eq 0 -and $gridH % 2 -eq 0", "$gridW % 2 -eq 0 -and $gridH % 2 -eq 1", "a grid odd on the second axis is served")
sm("S:grid-ceiling", "[math]::Ceiling([double]$fz.width", "[math]::Floor([double]$fz.width", "the grid is rounded down")
sm("S:store-size", "-ne [int64]$c.file_size", "-gt [int64]$c.file_size", "a component smaller than the manifest's passes")
sm("S:anchor-gate", "-and -not $NoPost) { Refuse 2 \"the anchor", "-and $NoPost) { Refuse 2 \"the anchor", "a missing anchor is refused only when no post-steps run")
sm("S:floor-write-table", "--family $Cell --table $repoRoutes --out $provFile", "--family $Cell --table $provFile --out $provFile", "the floor copy is made from itself")
sm("S:floor-check-tables", "--check --repo-table $repoRoutes --prov-table $provFile", "--check --repo-table $provFile --prov-table $provFile", "the floor copy is checked against itself")
sm("S:floor-check-exit", "if ($routesExit -ne 0)", "if ($routesExit -eq 0)", "a floor copy that fails its check is used")
sm("S:floor-in-tree", "if (-not $InTreeRoutes) {\n    & $py", "if ($InTreeRoutes) {\n    & $py", "an in-tree session writes a floor copy and a floor session does not")
sm("S:routes-env-cond", "if (-not $InTreeRoutes) { $env:ZETHUS_NATIVE_ROUTES = $provFile }", "if ($InTreeRoutes) { $env:ZETHUS_NATIVE_ROUTES = $provFile }", "an in-tree session reads the floor copy")
sm("S:routes-env-file", "$env:ZETHUS_NATIVE_ROUTES = $provFile }", "$env:ZETHUS_NATIVE_ROUTES = $repoRoutes }", "the gateway reads the repository's table, not the copy")
sm("S:routes-env-late", "    if (-not $InTreeRoutes) { $env:ZETHUS_NATIVE_ROUTES = $provFile }\n    \"--- route check (CPU, the repo's own routing against the live core, on the $routeMode table)\"\n    & $py \"$PSScriptRoot\\route_check.py\" --model $def.model *> \"$log\\route_check.log\"\n",
   "    \"--- route check (CPU, the repo's own routing against the live core, on the $routeMode table)\"\n    & $py \"$PSScriptRoot\\route_check.py\" --model $def.model *> \"$log\\route_check.log\"\n    if (-not $InTreeRoutes) { $env:ZETHUS_NATIVE_ROUTES = $provFile }\n", "the route is checked against the repository's table, the gateway reads the copy")
sm("S:staging-value", "$env:ZETHUS_KEEP_H3_STAGING = '1'", "$env:ZETHUS_KEEP_H3_STAGING = '0'", "the staging is not kept")
sm("S:staging-late", "    $env:ZETHUS_KEEP_H3_STAGING = '1'\n    if (-not (Start-Gateway)) { \"gateway did not become healthy\"; $failed = $true; exit 1 }\n", "    if (-not (Start-Gateway)) { \"gateway did not become healthy\"; $failed = $true; exit 1 }\n    $env:ZETHUS_KEEP_H3_STAGING = '1'\n", "the staging is kept only after the gateway has started")
sm("S:gauge-not-removed", "    Remove-Item Env:ZETHUS_POLL_GAUGE -ErrorAction SilentlyContinue\n    \"core pid", "    \"core pid", "the gauge variable stays set for the gateway and the runner")
sm("S:gauge-dir", "Join-Path $log 'poll_gauge'", "Join-Path $log 'gauge'", "the gauge folder is another one")
sm("S:gauge-stale", "Remove-Item -LiteralPath $stale.FullName -Force -ErrorAction SilentlyContinue", "$null = $stale", "an earlier run's gauge files are kept")
sm("S:gauge-seen", "$gaugeSeen = @($gaugeSeen) + $gaugeFiles", "$gaugeSeen = @($gaugeSeen)", "a leg's gauge files are claimed again by the next leg")
sm("S:gauge-wait", "$attempt -lt 6 -and", "$attempt -lt 1 -and", "the gauge file is not waited for")
sm("S:core-backend", "'serve', '--backend', 'hip'", "'serve', '--backend', 'cpu'", "the core serves on the CPU backend")
sm("S:core-streams", "-RedirectStandardOutput \"$log\\core_stdout.log\" -RedirectStandardError \"$log\\core_stderr.log\"", "-RedirectStandardOutput \"$log\\core_stderr.log\" -RedirectStandardError \"$log\\core_stdout.log\"", "the core's streams are swapped")
sm("S:core-ready", "Select-String 'core_ready')) { $ready = $true; break }", "Select-String 'core_readyx')) { $ready = $true; break }", "the core is never ready")
sm("S:core-wait", "for ($i = 0; $i -lt 60; $i++) {", "for ($i = 0; $i -lt 5; $i++) {", "the core is waited for 5 s")
sm("S:core-stop", "Stop-Process -Id $core.Id -Force", "Stop-Process -Id $PID -Force", "the teardown stops the session instead of the core")
sm("S:lease-release", "python $lease release --agent cursor", "python $lease release --agent other", "the lease is released by another agent")
sm("S:lease-shared", "--min-shared-mb 3200", "--min-shared-mb 0", "the lease asks for no shared-memory headroom")
sm("S:lease-ttl", "--ttl $LeaseTtlMin", "--ttl 5", "the lease lasts five minutes")
sm("S:lease-exit", "not starting anything\"; exit 3 }", "not starting anything\"; exit 1 }", "a lease that is not free ends the session with another code")
sm("S:teardown-env", "Env:ZETHUS_CKPTS_DIR, Env:ZETHUS_NATIVE_ROUTES, Env:ZETHUS_POLL_GAUGE, Env:ZETHUS_KEEP_H3_STAGING", "Env:ZETHUS_CKPTS_DIR, Env:ZETHUS_NATIVE_ROUTES, Env:ZETHUS_POLL_GAUGE", "the staging variable stays set after the session")
sm("S:clear-force", "Remove-Item Env:ZETHUS_FORCE_ROUTE, Env:ZETHUS_NATIVE_ROUTES", "Remove-Item Env:ZETHUS_NATIVE_ROUTES", "a forced route survives into the session")
sm("S:clear-python", "$_ -ne 'ZETHUS_PYTHON'", "$_ -ne 'ZETHUS_PYTHONX'", "the interpreter's name is cleared too")
sm("S:card-visible", "Remove-Item Env:HIP_VISIBLE_DEVICES, Env:CUDA_VISIBLE_DEVICES", "Remove-Item Env:HIP_VISIBLE_DEVICES", "the card may stay hidden from the live session")
sm("S:card-hidden", "$env:HIP_VISIBLE_DEVICES = '-1'; $env:CUDA_VISIBLE_DEVICES = '-1'", "$env:HIP_VISIBLE_DEVICES = '0'; $env:CUDA_VISIBLE_DEVICES = '-1'", "the card is not hidden from the post-steps")
sm("S:lease-held", "$env:ZETHUS_GPU_LEASE_HELD = '1'", "$env:ZETHUS_GPU_LEASE_HELD = '0'", "the runner is told the lease is not held")
sm("S:ckpts-dir", "$env:ZETHUS_CKPTS_DIR = $CkptsDir", "$env:ZETHUS_CKPTS_DIR = $mainRoot", "the worker reads another checkpoint root")
# the legs
sm("S:leg-stop", "if ($legExit -ne 0 -or -not $receipt) {", "if ($legExit -ne 0 -and -not $receipt) {", "a failed leg that left a receipt does not fail the session")
sm("S:leg-cancel-continue", "if ($job.kind -eq 'cancel' -and $receipt -and -not $core.HasExited) {", "if ($job.kind -eq 'cancel' -and -not $receipt -and -not $core.HasExited) {", "a cancel leg that left no receipt lets the repeat go on")
sm("S:leg-gap", "[int]$GapSec = 5,", "[int]$GapSec = 0,", "the jobs are not spaced")
sm("S:leg-unbuffered", "$env:PYTHONUNBUFFERED = '1'", "$env:PYTHONUNBUFFERED = '0'", "the runner's lines arrive in one burst at its end")
sm("S:leg-core-gone", "if ($core.HasExited) { \"the core is gone", "if (-not $core.HasExited) { \"the core is gone", "a live core stops the legs")
sm("S:receipt-pattern", "receipt:\\s*(.+)$' -ErrorAction SilentlyContinue", "receipts:\\s*(.+)$' -ErrorAction SilentlyContinue", "the runner's receipt line is not found")
sm("S:decision-pattern", "'^route decision:\\s*", "'^route-decision:\\s*", "the route decision is not found")
sm("S:text-cache-dir", "Temp\\ipc_text_cache\\$Cell", "Temp\\ipc_text_cache_x\\$Cell", "the text cache set aside is not the engine's")
sm("S:text-cache-delete", "try { Move-Item -LiteralPath $cacheDir -Destination $textCacheAside -ErrorAction Stop }", "try { Remove-Item -LiteralPath $cacheDir -Recurse -Force -ErrorAction Stop }", "the text cache is deleted instead of set aside")
sm("S:health-endpoint", "\"http://127.0.0.1:$port/api/v1/system/health\"", "\"http://127.0.0.1:$port/api/v1/health\"", "the health view reads another endpoint")
sm("S:health-manifest", "$health.native_routes.manifest", "$health.native_routes.minimum_qualification", "the health view names the floor, not the manifest")
sm("S:ledger-core-pid", "--core-pid ([int]$core.Id)", "--core-pid 0", "the ledger does not know the core")
sm("S:ledger-label-after", "Get-GpuLedger \"after_$($job.id)\"", "Get-GpuLedger \"before_$($job.id)\"", "the ledger after a leg carries the label of the one before")
sm("S:health-label-before", "Get-HealthView \"before_$($job.id)\"", "Get-HealthView \"after_$($job.id)\"", "the health view before a leg carries the label of the one after")
# the post-steps
sm("S:post-guard", "if ($legs.Count -gt 0 -and -not $NoPost) {", "if ($legs.Count -gt 0 -and $NoPost) {", "the post-steps run only when they are switched off")
sm("S:post-reference-both", "if ($paths['c1'] -and $paths['c3']) {", "if ($paths['c1'] -or $paths['c3']) {", "a reference is made of one completion")
sm("S:post-cancel-here", "$cancelHere = if ($id -eq 'c1') {", "$cancelHere = if ($id -eq 'c3') {", "the cancel receipt rides with the repeat")
sm("S:post-stamp", ".Substring(0, 15)", ".Substring(0, 8)", "the merged receipt's name carries a shortened stamp")
sm("S:post-merged-name", "_{2}_merged.json'", "_{2}_m.json'", "the merged receipt is named another way")
sm("S:post-video", "Join-Path $dir 'video_latent.safetensors'", "Join-Path $dir 'video.safetensors'", "the video latent has another name")
sm("S:post-audio", "Join-Path $dir 'audio_latent.safetensors'", "Join-Path $dir 'audio.safetensors'", "the audio latent has another name")
sm("S:post-gate-exit", "$row.gate_exit = $LASTEXITCODE", "$row.gate_exit = 0", "a failed gate is recorded as passed")
sm("S:post-compare-exit", "$row.compare_exit = $LASTEXITCODE", "$row.compare_exit = 0", "a failed measurement is recorded as done")
sm("S:post-failed", "if ($row.compare_exit -ne 0 -or $row.gate_exit -ne 0) { $failed = $true }", "if ($row.compare_exit -ne 0 -and $row.gate_exit -ne 0) { $failed = $true }", "a failed gate fails the session only when the measurement failed too")
sm("S:judge-post", "--post \"$log\\post.json\" --receipts-dir (Join-Path", "--post \"$log\\legs.json\" --receipts-dir (Join-Path", "the judge reads legs.json as the post-steps' record")
sm("S:judge-exit", "if ($checkExit -ne 0) { $failed = $true }", "if ($checkExit -eq 0) { $failed = $true }", "a judge that fails does not fail the session")
sm("S:final-exit", "if ($failed) { exit 1 }", "if ($failed) { exit 0 }", "a failed session exits 0")
sm("S:no-job", "\"no job ran: h3_cell_check not run\"; $failed = $true", "\"no job ran: h3_cell_check not run\"; $failed = $false", "a session that ran no job is not a failure")


# ---------------------------------------------------------------------------------------------------------------- generated mutants
CMP_FLIP = {ast.Lt: ("<", "<="), ast.LtE: ("<=", "<"), ast.Gt: (">", ">="), ast.GtE: (">=", ">")}


def _offsets(data: bytes) -> list[int]:
    starts, pos = [0], 0
    for line in data.split(b"\n")[:-1]:
        pos += len(line) + 1
        starts.append(pos)
    return starts


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:46] or "check"


def generated(data: bytes) -> list[tuple[str, int, int, bytes, str]]:
    """(name, start, end, replacement, what it models) for every check(...) in judge(), by byte range in `data`."""
    tree = ast.parse(data.decode("utf-8"))
    judge = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "judge")
    starts = _offsets(data)

    def span(node) -> tuple[int, int]:
        return starts[node.lineno - 1] + node.col_offset, starts[node.end_lineno - 1] + node.end_col_offset

    def text(node) -> str:
        a, b = span(node)
        return re.sub(r"\s+", " ", data[a:b].decode("utf-8"))

    calls = sorted((n for n in ast.walk(judge) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "check" and len(n.args) >= 2), key=lambda n: (n.lineno, n.col_offset))
    out, seen = [], {}
    for call in calls:
        label = call.args[0]
        if isinstance(label, ast.Constant) and isinstance(label.value, str):
            words = label.value
        elif isinstance(label, ast.JoinedStr):
            words = "".join(v.value for v in label.values if isinstance(v, ast.Constant) and isinstance(v.value, str))
        else:
            words = text(label)
        slug = _slug(words)
        seen[slug] = seen.get(slug, 0) + 1
        base = f"G:{slug}" + (f".{seen[slug]}" if seen[slug] > 1 else "")
        ok = call.args[1]
        a, b = span(ok)
        out.append((f"{base}:drop", a, b, b"True", f"the whole check is dropped: its verdict is always true (line {call.lineno})"))
        if isinstance(ok, ast.BoolOp) and isinstance(ok.op, ast.And):
            for k, term in enumerate(ok.values):
                ta, tb = span(term)
                out.append((f"{base}:c{k}", ta, tb, b"True", f"the term is dropped from the check: {text(term)[:150]} (line {call.lineno})"))
        count = 0
        for node in ast.walk(ok):
            if not isinstance(node, ast.Compare):
                continue
            left = node.left
            for i, op in enumerate(node.ops):
                if type(op) not in CMP_FLIP:
                    continue
                right = node.comparators[i]
                la, lb = span(left)
                ra, rb = span(right)
                seg = data[lb:ra]
                old, new = CMP_FLIP[type(op)]
                pos = seg.find(old.encode())
                if pos >= 0:
                    out.append((f"{base}:b{count}", lb + pos, lb + pos + len(old), new.encode(), f"the boundary moves: '{old}' becomes '{new}' in {text(node)[:120]} (line {call.lineno})"))
                    count += 1
                left = right
    return out


# ---------------------------------------------------------------------------------------------------------------- engine
def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def run(cmds: list[list[str]], timeout: int) -> tuple[int, str, bool]:
    """The first command that goes red decides; a crash (a traceback with no [FAIL] row) is reported as a crash."""
    last = (0, "", False)
    for cmd in cmds:
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout, cwd=str(LANE))
        except subprocess.TimeoutExpired:
            return 124, "the check timed out", True
        fails = [ln.strip() for ln in proc.stdout.splitlines() if "[FAIL]" in ln]
        crashed = "Traceback" in proc.stderr or "Traceback" in proc.stdout
        last = (proc.returncode, " | ".join(f[:150] for f in fails[:3]) or proc.stderr.strip()[-220:], crashed)
        if proc.returncode != 0:
            return last
    return last


def all_mutants(originals: dict[Path, bytes]) -> list[tuple]:
    """Hand-written mutants first, then the generated ones: (name, file, make(data) -> bytes | None, what, cmds)."""
    out = []
    for name, target, find, replace, what, cmds in M:
        def make(data: bytes, find=find, replace=replace) -> bytes | None:
            text = data.decode("utf-8")
            crlf = "\r\n" in text
            f, r = (find.replace("\n", "\r\n"), replace.replace("\n", "\r\n")) if crlf else (find, replace)
            return text.replace(f, r).encode("utf-8") if text.count(f) == 1 else None
        out.append((name, target, make, what, cmds, "J" if target is not SESSION else "S"))
    for name, a, b, repl, what in generated(originals[CHECK]):
        def make(data: bytes, a=a, b=b, repl=repl) -> bytes | None:
            return data[:a] + repl + data[b:]
        out.append((name, CHECK, make, what, [JUDGE_PART], "G"))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("names", nargs="*", help="run only these mutants (exact names)")
    ap.add_argument("--kind", choices=("G", "J", "S"), help="only the generated (G), hand-written judge/floor (J) or session-script (S) mutants")
    ap.add_argument("--list", action="store_true", help="print every mutant and what it models; run nothing")
    ap.add_argument("--check-anchors", action="store_true", help="check every hand-written edit still applies exactly once; run nothing")
    ap.add_argument("--shard", help="i/n: run only every n-th mutant starting at i (for several runs on separate copies of the tree)")
    args = ap.parse_args()
    files = {CHECK, SESSION, FLOOR}
    originals = {p: p.read_bytes() for p in files}
    hashes = {p: sha(b) for p, b in originals.items()}
    mutants = all_mutants(originals)
    names = [m[0] for m in mutants]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        print(f"duplicate mutant names: {dupes}")
        return 2
    stale = sorted(k for k in EQUIVALENT if k not in names)
    if stale:
        print(f"EQUIVALENT names with no mutant (stale): {stale}")
        return 2
    if args.list:
        for name, _t, _m, what, _c, kind in mutants:
            print(f"{name}\n      {what}" + (f"\n      EQUIVALENT: {EQUIVALENT[name]}" if name in EQUIVALENT else ""))
        print(f"{len(mutants)} mutants ({sum(1 for m in mutants if m[5] == 'G')} generated, {sum(1 for m in mutants if m[5] == 'J')} hand-written for the judge and the floor tool, "
              f"{sum(1 for m in mutants if m[5] == 'S')} for the session script)")
        return 0
    if args.check_anchors:
        bad = [m[0] for m in mutants if m[5] != "G" and m[2](originals[m[1]]) is None]
        print(f"hand-written mutants that no longer apply: {bad}" if bad else f"every hand-written mutant applies ({sum(1 for m in mutants if m[5] != 'G')})")
        return 1 if bad else 0
    chosen = [m for m in mutants if (not args.names or m[0] in set(args.names)) and (not args.kind or m[5] == args.kind)]
    if args.shard:
        i, n = (int(x) for x in args.shard.split("/"))
        chosen = [m for k, m in enumerate(chosen) if k % n == i]
    unknown = sorted(set(args.names) - set(names))
    if unknown:
        print(f"unknown mutants: {unknown}")
        return 2
    results = []
    for name, target, make, what, cmds, kind in chosen:
        mutated = make(originals[target])
        if mutated is None:
            print(f"[{name}] NOT APPLIED: its find string is not in {target.name} exactly once", flush=True)
            results.append({"mutant": name, "verdict": "not applied"})
            continue
        start = time.time()
        try:
            target.write_bytes(mutated)
            code, why, crashed = run(cmds, 300)
        finally:
            target.write_bytes(originals[target])
            if sha(target.read_bytes()) != hashes[target]:
                raise SystemExit(f"restore of {target} failed")
        verdict = "SURVIVED" if code == 0 else ("KILLED" if (not crashed or "[FAIL]" in why) else "CRASHED")
        if verdict == "SURVIVED" and name in EQUIVALENT:
            verdict = "EQUIVALENT"
        print(f"[{name}] {verdict} (exit {code}, {time.time() - start:.1f} s)  models: {what}\n      {why}" + (f"\n      argued: {EQUIVALENT[name]}" if verdict == "EQUIVALENT" else ""), flush=True)
        results.append({"mutant": name, "verdict": verdict, "exit": code, "why": why, "models": what})
    out = LANE / "Temp" / "h3_cell_mutants.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    bad = [x["mutant"] for x in results if x["verdict"] not in ("KILLED", "EQUIVALENT")]
    print(f"mutants: {len(results)}, killed: {sum(1 for x in results if x['verdict'] == 'KILLED')}, argued equivalent: {sum(1 for x in results if x['verdict'] == 'EQUIVALENT')}, others: {bad}")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())

"""Mutation check for the Z-247 session tooling: the proof that preset_check.py's --self-test would notice if the judge or the session script were wrong.

Each mutant is ONE edit of preset_check.py (the judge, the catalogue reader, the pre-card session check) or of preset_session.ps1 (the two command
lines, the dry run, the names written into session_info.json and legs.json, the gate before the lease). The check's own `--self-test` must then go
red on a [FAIL] row; a crash or a syntax error does not count as a kill, and a mutant whose find string is no longer in the file is reported as NOT
APPLIED (so the table cannot silently rot when the files change). Both files are restored byte for byte after every mutant (the hash is verified).

    python native/tools/gateway_session/preset_mutants.py            # every mutant (about 6 s each)
    python native/tools/gateway_session/preset_mutants.py NAME ...   # only these

Exit 0 when every mutant was killed. The files are edited in place while this runs, so run it on a tree nobody else is reading from (a lane). If it
is interrupted, `git diff` shows what was left and `git checkout -- native/tools/gateway_session` puts it back. The results go to
Temp/preset_mutants.json under this tree (gitignored)."""
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

GS = Path(__file__).resolve().parent
LANE = GS.parents[2]                                      # the tree this file is in
CHECK = GS / "preset_check.py"
SESSION = GS / "preset_session.ps1"
PY = sys.executable

# (name, file, find, replace, what it models)
M = [
    # ---- the judge
    ("J01-request-compare-off", CHECK, "wrong = [f\"{k}: sent {said[k]!r}, meant {meant[k]!r}\" for k in said if said[k] != meant[k]]",
     "wrong = [f\"{k}: sent {said[k]!r}, meant {meant[k]!r}\" for k in said if False and said[k] != meant[k]]", "a request that says something else than the leg meant passes"),
    ("J02-picture-not-checked", CHECK, "if not (image.startswith(\"<\") and picture_digest and picture_digest[:12] in image):",
     "if False and not (image.startswith(\"<\") and picture_digest and picture_digest[:12] in image):", "any start picture, or none, passes"),
    ("J03-failed-job-passes", CHECK, 'receipt.get("outcome") == "job_completed", f"outcome', 'receipt.get("outcome") != "job_cancelled", f"outcome', "a failed job counts as completed"),
    ("J04-native-route-passes", CHECK, 'check("the job ran on the Python worker (execution_mode legacy)", mode == "legacy"',
     'check("the job ran on the Python worker (execution_mode legacy)", mode in ("legacy", "native")', "a job on the native route counts as the worker's"),
    ("J05-notes-not-compared", CHECK, 'for key in ("name", "applied", "steps", "cfg", "notes"):', 'for key in ("name", "applied", "steps", "cfg"):', "the record's notes are not compared"),
    ("J06-record-steps-not-compared", CHECK, 'for key in ("name", "applied", "steps", "cfg", "notes"):', 'for key in ("name", "applied", "cfg", "notes"):', "the record's steps are not compared"),
    ("J07-record-cfg-not-compared", CHECK, 'for key in ("name", "applied", "steps", "cfg", "notes"):', 'for key in ("name", "applied", "steps", "notes"):', "the record's cfg is not compared"),
    ("J08-record-adapters-not-compared", CHECK, "        if not pairs_match(got, want):\n            diffs.append(f\"loras: the job says",
     "        if False and not pairs_match(got, want):\n            diffs.append(f\"loras: the job says", "the recipe's adapters on the record are not compared"),
    ("J09-overrule-ignores-cfg", CHECK, 'record.get("steps") is None and record.get("cfg") is None and len(record.get("loras") or [])',
     'record.get("steps") is None and len(record.get("loras") or [])', "the never-overrule rule forgets cfg"),
    ("J10-overrule-ignores-adapters", CHECK, 'and len(record.get("loras") or []) == len(exp["record"]["loras"]),\n              f"steps {record.get(\'steps\')!r}, cfg',
     'and True,\n              f"steps {record.get(\'steps\')!r}, cfg', "the never-overrule rule forgets the recipe's pair"),
    ("J11-steps-not-compared", CHECK, 'result.get("steps") == exp["steps"] and denoise_n == exp["steps"]', 'denoise_n == exp["steps"]', "result.steps is not compared"),
    ("J12-denoising-events-not-compared", CHECK, 'and denoise_n == exp["steps"] and seen_n', "and seen_n", "the denoising events of the timeline are not compared"),
    ("J12b-event-count-not-matched-to-timeline", CHECK, 'and seen_n == counts.get("step_progress")', "and True", "an event count that does not add up to the timeline passes"),
    ("J13-step-times-not-compared", CHECK, 'and seen_n == counts.get("step_progress") and step_times is not None,', 'and seen_n == counts.get("step_progress"),',
     "the step times are not required"),
    ("J36-every-phase-counts-as-denoising", CHECK, 'denoise_n = sum(n for status, _p, n, _f, _l in phases if status == "denoising")',
     "denoise_n = sum(n for status, _p, n, _f, _l in phases)", "the text encoder's layers and the VAE's tiles are counted as steps (the first draft's flaw)"),
    ("J37-times-slice-takes-every-phase", CHECK, '        if status == "denoising":\n            out.extend(', "        if True:\n            out.extend(", "the denoising step times include the other phases' events"),
    ("J38-times-cover-unchecked", CHECK, "if not isinstance(times, list) or len(times) != sum(n for _s, _p, n, _f, _l in phases):", "if not isinstance(times, list):",
     "step times that do not cover the timeline's events are sliced anyway"),
    ("J39-phases-unsorted", CHECK, '    rows.sort(key=lambda r: float(r.get("first_s") or 0.0))\n', "    pass\n", "a timeline listed out of order is sliced in the wrong order"),
    ("J40-times-offset-not-advanced", CHECK, "        offset += n\n    return out", "        pass\n    return out", "every group's step times are read from the start of the list"),
    ("J41-phases-read-every-event", CHECK, 'if isinstance(r, dict) and r.get("event") == "step_progress"]', "if isinstance(r, dict)]", "the timeline's other events are counted as step_progress"),
    ("J43-first-denoise-is-first-phase", CHECK, "denoising[0][3] if denoising else None", "phases[0][3] if phases else None", "the first step is read from the text encoder's first layer"),
    ("J44-supersedes-hash-dropped", CHECK, '"sha256": sha256_file(path), "verdict": body.get("verdict")', '"sha256": None, "verdict": body.get("verdict")',
     "a corrected judgement does not fix the bytes of the one it replaces"),
    ("J45-supersedes-without-why", CHECK, "if bool(args.supersedes) != bool(args.supersedes_why):", "if False:", "a correction that does not say why is accepted"),
    ("J46-supersedes-missing-file", CHECK, "if args.supersedes and not args.supersedes.is_file():", "if False:", "a correction of a receipt that is not there is accepted"),
    ("J47-supersedes-block-not-written", CHECK, 'out_doc["supersedes"] = supersedes_record(args.supersedes, args.supersedes_why)', "pass", "the new receipt never names the one it replaces"),
    ("J48-sources-not-hashed", CHECK, '"sha256": sha256_file(Path(leg["receipt"])), "runner_exit"', '"sha256": None, "runner_exit"', "the receipt does not fix the bytes of the legs it judged"),
    ("J49-receipt-verdict-always-pass", CHECK, '"verdict": "PASS" if ok else "FAIL"}', '"verdict": "PASS"}', "the judge's receipt says PASS over red rows"),
    ("J50-exit-code-always-zero", CHECK, "    print(f\"[VERDICT: {out_doc['verdict']}]\")\n    return 0 if ok else 1", "    print(f\"[VERDICT: {out_doc['verdict']}]\")\n    return 0",
     "the command exits 0 over red rows"),
    ("J14-attach-not-compared", CHECK, "pairs_match(got_attach, exp[\"attach\"]), f\"expected {exp['attach']} | reported {got_attach}\")",
     "got_attach is not None, f\"expected {exp['attach']} | reported {got_attach}\")", "any attached list passes"),
    ("J15-spill-tolerated", CHECK, "isinstance(spill, (int, float)) and spill == 0.0 and not counts.get(\"vram_violation\")",
     "isinstance(spill, (int, float)) and spill <= 20.0 and not counts.get(\"vram_violation\")", "17.9 MB of spill passes"),
    ("J16-violation-ignored", CHECK, "isinstance(spill, (int, float)) and spill == 0.0 and not counts.get(\"vram_violation\")",
     "isinstance(spill, (int, float)) and spill == 0.0 and True", "a vram_violation event passes"),
    ("J17-cap-ignored", CHECK, "and isinstance(cap, (int, float)) and peak <= cap,", "and isinstance(cap, (int, float)),", "a peak over the cap passes"),
    ("J18-runner-verdict-ignored", CHECK, 'receipt.get("verdict") == "PASS" and not reds and bool(receipt.get("checks"))', 'not reds and bool(receipt.get("checks"))',
     "the runner's FAIL verdict is not read"),
    ("J19-runner-red-rows-ignored", CHECK, 'receipt.get("verdict") == "PASS" and not reds and bool(receipt.get("checks"))', 'receipt.get("verdict") == "PASS" and bool(receipt.get("checks"))',
     "a red row under a PASS is not read"),
    ("J20-stale-core-passes", CHECK, 'and doc.get("core_freshness_exit") == 0 and doc.get("core_sources_clean") is True and not dirty',
     'and doc.get("core_sources_clean") is True and not dirty', "a stale core passes"),
    ("J20b-unclean-core-passes", CHECK, 'and doc.get("core_freshness_exit") == 0 and doc.get("core_sources_clean") is True and not dirty',
     'and doc.get("core_freshness_exit") == 0 and not dirty', "a core built from modified sources passes"),
    ("J21-dirty-backend-passes", CHECK, 'doc.get("core_sources_clean") is True and not dirty', 'doc.get("core_sources_clean") is True', "modified backend files pass"),
    ("J21b-dirty-runner-passes", CHECK, 'and (not runs_runner or not doc.get("runner_dirty")) and not doc.get("code_changed_during"))', 'and not doc.get("code_changed_during"))', "a modified runner passes"),
    ("J21c-moved-code-passes", CHECK, 'and (not runs_runner or not doc.get("runner_dirty")) and not doc.get("code_changed_during"))', 'and (not runs_runner or not doc.get("runner_dirty")))', "code that moved while the session ran passes"),
    ("J21d-no-commit-passes", CHECK, 'ok = (bool(doc.get("head")) and', 'ok = (True and', "a session without a commit passes"),
    ("K01-info-names-unread", CHECK, "        if key not in info:\n            ok = False", "        if False and key not in info:\n            ok = False", "a record without a name the judge reads passes"),
    ("K02-info-row-unread", CHECK, "return ok and row_ok, lines", "return ok, lines", "the session row's verdict is dropped from the pre-card check"),
    ("J09b-overrule-ignores-steps", CHECK, 'record.get("steps") is None and record.get("cfg") is None and len(record.get("loras") or [])',
     'record.get("cfg") is None and len(record.get("loras") or [])', "the never-overrule rule forgets steps"),
    ("J22-order-not-checked", CHECK, "len(set(jobs)) == 2 and created[0] <= created[1],", "len(set(jobs)) == 2,", "a control that began before the recipe job passes"),
    ("J23-same-job-twice", CHECK, "len(bases) == 1 and len(set(jobs)) == 2 and", "len(bases) == 1 and", "one job counted twice passes"),
    ("J24-two-gateways", CHECK, "len(bases) == 1 and len(set(jobs)) == 2 and", "len(set(jobs)) == 2 and", "two gateways pass"),
    ("J25-partial-verdicts-pass", CHECK, "bool(entries) and len(with_v) == len(entries),", "bool(entries) and len(with_v) > 0,", "one row with a verdict is enough"),
    ("J26-never-refuses", CHECK, "len(fit) > 0 and len(refused) > 0,", "len(fit) + len(refused) > 0,", "a core that refuses nothing passes"),
    ("J27-named-refusals-unread", CHECK, "missing = [n for n in NAMED_REFUSALS if n not in ids]", "missing = [n for n in NAMED_REFUSALS if False and n not in ids]", "the named refusals are not read"),
    ("J28-catalogue-status-unread", CHECK, "bool(reads) and last.get(\"http\") == 200 and len(entries) > 0,", "bool(reads) and len(entries) > 0,", "a catalogue read that failed passes"),
    ("J29-any-family-verdict", CHECK, "v = (m.get(\"core_verdicts\") or {}).get(VERDICT_FAMILY) if isinstance(m.get(\"core_verdicts\"), dict) else None",
     "v = next(iter((m.get(\"core_verdicts\") or {}).values()), None) if isinstance(m.get(\"core_verdicts\"), dict) else None", "a verdict for another family stands in"),
    ("J30-attach-order", CHECK, "attach = [(e[\"name\"], float(e[\"strength\"])) for e in record[\"loras\"]] + user", "attach = user + [(e[\"name\"], float(e[\"strength\"])) for e in record[\"loras\"]]",
     "the expectation puts the user's adapter before the recipe's"),
    ("J31-user-weight-zero-expected", CHECK, "if float(e.get(\"weight\") or 0.0) != 0.0]", "if True]", "an adapter of weight zero would be expected among the attached"),
    ("J32-catalogue-reader-never-stops", CHECK, "if http != 200 or (rows and len(with_v) == len(rows)):", "if http != 200:", "the reader keeps reading after every row has its verdict"),
    ("J33-catalogue-reader-ignores-failure", CHECK, "if http != 200 or (rows and len(with_v) == len(rows)):", "if (rows and len(with_v) == len(rows)):", "the reader keeps going after a failed read"),
    ("J34-budget-ignored", CHECK, "if n > 1 and time.perf_counter() - began >= budget_s:", "if False and n > 1 and time.perf_counter() - began >= budget_s:", "the catalogue reader never stops on its time budget"),
    ("J35-budget-stops-before-first-read", CHECK, "if n > 1 and time.perf_counter() - began >= budget_s:", "if time.perf_counter() - began >= budget_s:", "a spent budget stops even the first read"),
    # ---- the session script's plan (the check's -DryRun assertions)
    ("S01-recipe-states-steps", SESSION, "$runnerArgs += @('--steps', '0')", "$runnerArgs += @('--steps', '8')", "the recipe job states the runner's default steps"),
    ("S02-recipe-gets-control-args", SESSION, "if ($role -eq 'recipe') {", "if ($role -eq 'recipex') {", "both jobs state the control's own values"),
    ("S03-no-preset-word", SESSION, "'--image', $picturePath, '--preset', 'fast', '--timeout'", "'--image', $picturePath, '--timeout'", "neither job carries the preset word"),
    ("S04-no-picture", SESSION, "'--seed', \"$seed\", '--image', $picturePath, '--preset'", "'--seed', \"$seed\", '--preset'", "neither job carries the start picture"),
    ("S05-control-steps", SESSION, "'--steps', \"$ControlSteps\", '--cfg'", "'--steps', \"6\", '--cfg'", "the control states another step count"),
    ("S06-control-no-cfg", SESSION, "'--steps', \"$ControlSteps\", '--cfg', \"$ControlCfg\", '--lora'", "'--steps', \"$ControlSteps\", '--lora'", "the control states no cfg"),
    ("S07-control-no-adapter", SESSION, ", '--lora', \"${ControlLora}:$ControlWeight\")", ")", "the control carries no adapter of its own"),
    ("S08-control-weight", SESSION, "\"${ControlLora}:$ControlWeight\"", "\"${ControlLora}:1\"", "the control's adapter at another weight"),
    ("S09-model", SESSION, "$model = 'wan2.2_image2video_14B_high_quanto_mbf16_int8'", "$model = 'wan2.2_image2video_14B_low_quanto_mbf16_int8'", "the other expert is named as the model"),
    ("S10-seed", SESSION, "$seed = 1234", "$seed = 4321", "another seed"),
    ("S11-dry-run-writes", SESSION, "\"--- dry run: nothing is started, no lease is taken, no file is written\"",
     "\"--- dry run: nothing is started, no lease is taken, no file is written\"; New-Item -ItemType Directory -Force -Path $log | Out-Null", "the dry run makes the session folder"),
    ("S12-dry-run-falls-through", SESSION, "        \"job $($job.id): python $((Get-RunnerArgs $job.id \"${Tag}_$($job.id)\") -join ' ')\"\n    }\n    exit 0", "        \"job $($job.id): python $((Get-RunnerArgs $job.id \"${Tag}_$($job.id)\") -join ' ')\"\n    }\n    exit 3",
     "the dry run exits non-zero"),
    ("S13-syntax-slip", SESSION, "if ($failed) { exit 1 }", "if ($failed) { exit 1 ", "an unclosed brace (the parse check)"),
    ("S14-no-session-row-gate", SESSION, '$infoCheck = & $py $checkPy --session-info "$log\\session_info.json" 2>&1', "$infoCheck = @()", "the script never judges its own record before the card"),
    ("S15-session-info-rename", SESSION, "head = $head; runner_dirty = $runnerDirty; dirty_files_under_backend = @($dirtyBackend)",
     "head = $head; runner_dirty = $runnerDirty; dirty_files_in_backend = @($dirtyBackend)", "session_info.json names the dirty files differently from the judge"),
    ("S16-legs-rename", SESSION, "core_sources_clean = $coreSourcesClean; runner_dirty = $runnerDirty; dirty_files_under_backend = @($dirtyBackend); code_changed_during = @($changedDuring)\n                start_picture = $picture;",
     "core_sources_ok = $coreSourcesClean; runner_dirty = $runnerDirty; dirty_files_under_backend = @($dirtyBackend); code_changed_during = @($changedDuring)\n                start_picture = $picture;",
     "legs.json names the core's sources differently from the judge"),
    ("S16b-catalogue-record-rename", SESSION, "core_sources_clean = $coreSourcesClean; runner_dirty = $runnerDirty; dirty_files_under_backend = @($dirtyBackend); code_changed_during = @($changedDuring)\n                core_backend = 'mock';",
     "core_sources_ok = $coreSourcesClean; runner_dirty = $runnerDirty; dirty_files_under_backend = @($dirtyBackend); code_changed_during = @($changedDuring)\n                core_backend = 'mock';",
     "catalogue_session.json names the core's sources differently from the judge"),
    ("S17-gate-after-lease", SESSION, "if ($infoExit -ne 0 -and -not $AllowDirty) {", "if ($infoExit -ne 0 -and -not $AllowDirty -and $false) {", "the gate never stops the session (the check on the script's text sees the call; the dry run cannot see the exit)"),
    # ---- the catalogue-only session (-CatalogueOnly, judged by --catalogue-session)
    ("N01-catalogue-kind-unchecked", CHECK, 'doc.get("kind") == "catalogue" and not doc.get("legs"),', 'not doc.get("legs"),', "a record that does not say it is a catalogue-only session's is judged as one"),
    ("N02-catalogue-legs-unchecked", CHECK, 'doc.get("kind") == "catalogue" and not doc.get("legs"),', 'doc.get("kind") == "catalogue",', "a full session's record (job legs) is judged as a catalogue-only one"),
    ("N03-runner-always-counts", CHECK, 'runs_runner = doc.get("kind") != "catalogue"', "runs_runner = True", "a modified runner refuses a session that runs none"),
    ("N04-runner-never-counts", CHECK, 'runs_runner = doc.get("kind") != "catalogue"', "runs_runner = False", "a modified runner passes a full session"),
    ("N05-catalogue-session-row-dropped", CHECK, "    checks.append(session_row(doc))\n    cat_rows, cat_reading", "    cat_rows, cat_reading", "a catalogue-only judgement forgets the session's facts"),
    ("N06-catalogue-rows-dropped", CHECK, "    checks.extend(cat_rows)\n    return checks, {\"jobs\": {}", "    return checks, {\"jobs\": {}", "a catalogue-only judgement forgets the catalogue rows"),
    ("N07-catalogue-reads-unread", CHECK, 'judge_models(models, (doc.get("models") or {}).get("reads") or [])\n    checks.extend(cat_rows)\n    return checks, {"jobs": {}, "catalogue": cat_reading}',
     'judge_models(models, [])\n    checks.extend(cat_rows)\n    return checks, {"jobs": {}, "catalogue": cat_reading}',
     "the reads of a catalogue-only session are not judged"),
    ("N08-catalogue-reports-jobs", CHECK, 'return checks, {"jobs": {}, "catalogue": cat_reading}', 'return checks, {"jobs": {"recipe": {}}, "catalogue": cat_reading}', "a catalogue-only report carries a job"),
    ("N09-by-family-counts-one", CHECK, "counts[str(family)] = counts.get(str(family), 0) + 1", "counts[str(family)] = 1", "the verdicts by family count one per family"),
    ("N10-by-family-empty", CHECK, "    return dict(sorted(counts.items()))", "    return {}", "the verdicts by family are never counted"),
    ("N11-reading-by-family-unset", CHECK, '    reading["by_family"] = verdicts_by_family(entries)', '    reading["by_family"] = {}', "the catalogue reading carries no count by family"),
    ("N12-reader-by-family-unset", CHECK, "        by_family = verdicts_by_family(rows)", "        by_family = {}", "the reader's own log carries no count by family"),
    ("N13-catalogue-flag-ignored", CHECK, "    if args.catalogue_session:", "    if False and args.catalogue_session:", "--catalogue-session is accepted and never judged"),
    ("N14-catalogue-receipt-named-preset", CHECK, 'stem="catalogue", schema=', 'stem="preset", schema=', "a catalogue-only receipt is named like the preset's"),
    ("N15-catalogue-receipt-schema", CHECK, 'schema="zethus.catalogue-check/1"', 'schema="zethus.preset-check/1"', "a catalogue-only receipt carries the preset check's schema"),
    ("N16-receipt-kind-dropped", CHECK, '{k: doc.get(k) for k in ("kind", "head", "core_built_from",', '{k: doc.get(k) for k in ("head", "core_built_from",', "the receipt does not say which kind of session it judged"),
    ("N17-reads-not-attached", CHECK, 'doc["models"] = {**(doc.get("models") or {}), "reads": catalogue.get("reads") or []}', 'doc["models"] = {**(doc.get("models") or {})}',
     "the reads the reader timed never reach the judge"),
    ("N20-catalogue-serves-hip", SESSION, "if ($CatalogueOnly) { return @('serve', '--backend', 'mock') }", "if ($false) { return @('serve', '--backend', 'mock') }", "a catalogue-only session serves the HIP core"),
    ("N21-catalogue-needs-plugin", SESSION, "if (-not $CatalogueOnly -and -not (Test-Path (Join-Path $bin 'zethus_backend_hip.dll'))) {", "if (-not (Test-Path (Join-Path $bin 'zethus_backend_hip.dll'))) {",
     "a catalogue-only session needs the HIP plugin"),
    ("N22-catalogue-plans-jobs", SESSION, "if ($CatalogueOnly) { $plan = @() }", "if ($CatalogueOnly) { }", "a catalogue-only session plans the two jobs"),
    ("N23-kind-always-preset", SESSION, "kind = $(if ($CatalogueOnly) { 'catalogue' } else { 'preset' })", "kind = 'preset'", "a catalogue-only session's info says it is a preset session"),
    ("N24-judge-flag", SESSION, '--catalogue-session "$log\\catalogue_session.json"', '--legs "$log\\catalogue_session.json"', "the catalogue-only record is handed to the full judge"),
    ("N25-default-reads", SESSION, "if (-not $PSBoundParameters.ContainsKey('ModelsReads')) { $ModelsReads = 20 }", "if (-not $PSBoundParameters.ContainsKey('ModelsReads')) { $ModelsReads = 8 }",
     "the catalogue session asks for too few reads for 88 adapters and two families"),
    ("N26-default-budget", SESSION, "if (-not $PSBoundParameters.ContainsKey('ModelsBudgetSec')) { $ModelsBudgetSec = 3600 }", "if (-not $PSBoundParameters.ContainsKey('ModelsBudgetSec')) { $ModelsBudgetSec = 1200 }",
     "the catalogue session's budget is the preset session's"),
    ("N27-default-lease", SESSION, "[math]::Ceiling($ModelsBudgetSec / 60.0) + 30", "[math]::Ceiling($ModelsBudgetSec / 60.0) + 0", "the lease does not outlive the read's budget"),
    ("N28-default-tag-always", SESSION, "if (-not $PSBoundParameters.ContainsKey('Tag')) { $Tag = 'z247_catalogue' }", "$Tag = 'z247_catalogue'", "a tag given on the command line is overwritten"),
    ("N29-default-reads-always", SESSION, "if (-not $PSBoundParameters.ContainsKey('ModelsReads')) { $ModelsReads = 20 }", "$ModelsReads = 20", "a read count given on the command line is overwritten"),
    ("N31-adapter-store-probe", SESSION, "if (-not (Test-Path (Join-Path $CkptsDir 'loras'))) { \"no adapter store at", "if (-not (Test-Path (Join-Path $CkptsDir 'lorax'))) { \"no adapter store at",
     "a catalogue-only session looks for the adapter store under another name"),
]


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def run_selftest(timeout: int) -> tuple[int, str, bool]:
    try:
        proc = subprocess.run([PY, str(CHECK), "--self-test"], capture_output=True, text=True, timeout=timeout, cwd=str(LANE))
        fails = [ln.strip() for ln in proc.stdout.splitlines() if "[FAIL]" in ln]
        crashed = "Traceback" in proc.stderr or "Traceback" in proc.stdout
        return proc.returncode, " | ".join(f[:140] for f in fails[:3]) or (proc.stderr.strip()[-220:]), crashed
    except subprocess.TimeoutExpired:
        return 124, "the self-test timed out", True


def main() -> int:
    only = set(sys.argv[1:])
    originals = {p: p.read_bytes() for p in (CHECK, SESSION)}
    hashes = {p: sha(b) for p, b in originals.items()}
    results = []
    for name, target, find, replace, expect in M:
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
            code, why, crashed = run_selftest(240)
        finally:
            target.write_bytes(originals[target])
            if sha(target.read_bytes()) != hashes[target]:
                raise SystemExit(f"restore of {target} failed")
        verdict = "SURVIVED" if code == 0 else ("KILLED" if not crashed or "[FAIL]" in why else "CRASHED")
        print(f"[{name}] {verdict} (exit {code}, {time.time() - start:.0f} s)  models: {expect}\n      {why}", flush=True)
        results.append({"mutant": name, "verdict": verdict, "exit": code, "why": why, "models": expect})
    shutil.rmtree(LANE / "Temp" / "gateway_session" / "dryrun_selftest", ignore_errors=True)    # the dry-run mutant makes it
    out = LANE / "Temp" / "preset_mutants.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    bad = [x["mutant"] for x in results if x["verdict"] != "KILLED"]
    print(f"mutants: {len(results)}, killed: {sum(1 for x in results if x['verdict'] == 'KILLED')}, others: {bad}")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())

"""CPU-only: the receipts of a Z-247 session, held to what makes them the live proof that `preset: fast` expands on a real render.

Z-247 (Argon msg-065): the gateway's expansion of `preset: fast` (Z-187, `studio_presets.expand_preset`), the drawer's Mode row and the
per-adapter verdicts on the catalogue (Z-216) were published, wired and probe-green, and no job had ever carried the word. Z-248 then put the
gateway's own account of the expansion on the result (`result.preset`). The session (preset_session.ps1) runs two jobs on the real gateway at the
product defaults, wan22 i2v (the one family whose recipe attaches adapters) served by the Python worker under Profile 4, with the HIP core
connected, and reads the catalogue once on the same gateway:

    recipe   `--preset fast --steps 0` and no cfg, no adapter: the request is SILENT on steps, cfg and adapters ("--steps 0" is the runner's
             spelling of "no opinion"; its default of 8 would be an opinion, and the recipe must not be judged on one)
    control  `--preset fast --steps 12 --cfg 3.5 --lora <one adapter>:0.7` (Argon msg-077 section 3): the request states its own steps, cfg and one
             adapter, which the recipe must not overrule (the adapters are the recipe's pair first and then the user's)

and a start picture on both (the recipe is an i2v one). The check holds the receipts to the recipe in `studio_presets.py` itself, loaded from the
tree the gateway ran from, never to numbers restated here:

    1. the session names a commit, ran a fresh core built from clean sources, and no backend file or runner it ran was modified (and none moved
       while it ran): the core is a binary built in a tree of its own, so what the run tree's working copy holds under native/ is not what it ran;
    2. both jobs ran, the recipe job first, on one gateway, as two jobs;
    3. each job says what the leg meant to say (the request block: preset, steps, cfg, adapters, picture), completed, and ran on the Python worker;
    4. each job's `result.preset` is the record the recipe computes for that request: the name, what it applied, the notes, the recipe's adapters in
       attach order, and steps/cfg None exactly where the request's own value stood (the never-overrule rule, read off the record);
    5. each job rendered the steps that record implies (`result.steps`, the denoising events of the receipt's timeline, the denoising step times, and
       the event count adding up to the timeline): the recipe's 4 where the request was silent, the request's 12 where it was not. Wan 2.2 reports
       its text encoder's layers and its VAE's tiles as step_progress as well (7 + 4 + 3 events for the 4-step job), so only the group whose status is
       denoising is a step count;
    6. each job attached what the merge says: `features.loras_applied` is the recipe's pair, then the user's adapter at its strength, in that order;
    7. the memory bar held (judged spill 0.0, no vram_violation, the peak under the cap);
    8. the runner's own verdict is PASS with no red row (its rows now include QA's "the preset record is the expansion the recipe table predicts" and
       the preset-aware adapter audit, so the control's merged set reads true);
    9. the catalogue read on the same gateway answered 200, and every LoRA row carries the core's verdict for the native family (`ltx25_distilled`):
       fit and refused both seen, the two refusals the row names refused. (The gateway asks every promoted native family, two today; the other
       families' counts are read, not judged.)

This check is a second reader of the same receipts: it recomputes the record from `studio_presets` itself (as the runner does) and adds what the runner
does not look at: the silence of the request, the step_progress phases and the denoising step times, the worker route, the session's own facts and the
catalogue read.

Read, not judged: the table (steps, cfg, adapters, e2e, load, when denoising began, the phases, the denoising step times, peaks), the verdict counts against the 37 fit / 51 refused the
row was filed with (a store that grew is not a failure of the preset), and what each catalogue read cost.
A catalogue-only session (`preset_session.ps1 -CatalogueOnly`, judged by `--catalogue-session`) holds rule 1's session facts and rule 9 alone, with no job.
Rule 9 asks only for a connected core with a fresh binary and the gateway, and the core's `inspect-adapter` is its own CLI path, so the core serves on its
default mock backend and the card is not used; the lease is still taken, because the gateway hashes the whole store on every read (88 adapters, 76 GiB
today, 15 reads for two families) and a perf receipt taken meanwhile would carry that disk load. The session runs no runner, so a modified runner is
not one of its facts. It proves the catalogue and nothing about `preset: fast` on a render: its receipt is named `z247_catalogue_check_<verdict>` and does not close the
preset half of Z-247's row.

    python preset_check.py --legs legs.json [--root DIR] [--receipts-dir DIR] [--no-receipt] [--supersedes RECEIPT --supersedes-why TEXT]
    python preset_check.py --catalogue-session catalogue_session.json [--root DIR] [--receipts-dir DIR] [--no-receipt] [--supersedes RECEIPT --supersedes-why TEXT]
    python preset_check.py --picture OUT.png          # the deterministic dusk-beach start picture (640x384, stdlib only)
    python preset_check.py --read-catalogue OUT.json [--base URL] [--reads 8] [--budget 1200]   # GET /api/v1/models until every LoRA row carries the core's verdict, each read timed
    python preset_check.py --session-info PATH        # session_info.json (before the card is taken): the judge's session row passes on it
    python preset_check.py --self-test                # synthetic receipts: the clean set passes, each fault is caught

Exit 0 only when every judged check passes. The receipt lands in outputs/receipts/<stamp>_z247_preset_check_<verdict>.json
(<stamp>_z247_catalogue_check_<verdict>.json for a catalogue-only session)."""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import zlib
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(HERE))
from adapter_check import ps_parse_errors  # noqa: E402

FAMILY = "wan22"
MODEL = "wan2.2_image2video_14B_high_quanto_mbf16_int8"
PROMPT = ("A slow cinematic dolly shot of ocean waves rolling onto a dark sand beach at sunset, seagulls crying in the distance, "
          "soft surf sound.")                                        # the soak plan's wan22 workload (tools/baselines/soak_plan.json)
RESOLUTION, FRAMES, SEED = "640x384", 17, 1234
CONTROL_LORA, CONTROL_WEIGHT, CONTROL_STEPS, CONTROL_CFG = "cakeify_16_epochs", 0.7, 12, 3.5
VERDICT_FAMILY = "ltx25_distilled"                                   # a native family at e2e_verified: the one the catalogue asks the core about
NAMED_REFUSALS = ("bounceV2_5_LTX23_I2V.comfy", "ltx-2-19b-distilled-lora-384")     # Z-247's row: among the 51 the core refuses
FILED_COUNTS = {"fit": 37, "refused": 51}                            # what the row was filed with; read, not judged
LEGS = ("recipe", "control")


def load_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def supersedes_record(path: Path, why: str) -> dict:
    """What a corrected judgement says of the one it replaces: its file, the hash of its bytes, the verdict it gave, and why it is replaced. The earlier
    receipt stays on disk unedited (letters cite it by name); the corrected one points at it."""
    body = load_json(path)
    return {"receipt": Path(path).name, "sha256": sha256_file(path), "verdict": body.get("verdict") if isinstance(body, dict) else None, "why": why}


def load_recipe_module(root: Path):
    """studio_presets.py of the tree the gateway ran from: stdlib only (its docstring says torch-free), loaded by path so no package import runs."""
    path = Path(root) / "backend" / "app" / "engine" / "studio_presets.py"
    spec = importlib.util.spec_from_file_location("zethus_studio_presets_for_check", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def leg_request(role: str) -> dict:
    """What each leg means to say: the fields of the receipt's request block the check compares (None = absent)."""
    base = {"model_id": MODEL, "preset": "fast", "resolution": RESOLUTION, "frames": FRAMES, "seed": SEED}
    if role == "recipe":
        return {**base, "steps": 0, "cfg": None, "loras": None}
    return {**base, "steps": CONTROL_STEPS, "cfg": CONTROL_CFG, "loras": [{"id": CONTROL_LORA, "weight": CONTROL_WEIGHT}]}


def expected_for(mod, request: dict) -> dict:
    """The record the recipe computes for a request, the attach order it implies and the steps/cfg the job should have run with."""
    steps, cfg = request.get("steps"), request.get("cfg")
    record = mod.expansion_record("fast", mod.expand_preset(FAMILY, "fast", {"steps": steps, "cfg": cfg}))
    user = [(str(e.get("id")), float(e.get("weight"))) for e in (request.get("loras") or []) if float(e.get("weight") or 0.0) != 0.0]
    attach = [(e["name"], float(e["strength"])) for e in record["loras"]] + user
    return {"record": record, "attach": attach,
            "steps": record["steps"] if record["steps"] is not None else steps,
            "cfg": record["cfg"] if record["cfg"] is not None else cfg}


def same(a, b) -> bool:
    try:
        return abs(float(a) - float(b)) <= 1e-6
    except (TypeError, ValueError):
        return False


def attached_pairs(result: dict):
    reported = ((result.get("features") or {}).get("loras_applied")) if isinstance(result, dict) else None
    if isinstance(reported, list) and all(isinstance(g, dict) for g in reported):
        return [(g.get("name"), g.get("strength")) for g in reported]
    return None


def pairs_match(got, want) -> bool:
    return got is not None and len(got) == len(want) and all(n == wn and same(s, ws) for (n, s), (wn, ws) in zip(got, want))


def progress_phases(receipt: dict) -> list[tuple]:
    """The step_progress groups of the receipt's timeline in order of appearance: (status, phase title, events, first_s, last_s). Wan 2.2 reports its text
    encoder's layers (status loading), its denoising steps and its VAE's tiles (decoding_vae) all as step_progress, so the event count of a job is not its
    step count (the first draft of this check assumed it was, and the live recipe job read 14 events for 4 steps: 7 layers, 4 steps, 3 tiles). Only the
    group whose status is denoising counts steps."""
    rows = [r for r in (receipt.get("timeline") or []) if isinstance(r, dict) and r.get("event") == "step_progress"]
    rows.sort(key=lambda r: float(r.get("first_s") or 0.0))
    return [(str(r.get("status")), str(r.get("phase")), int(r.get("n") or 0), r.get("first_s"), r.get("last_s")) for r in rows]


def denoise_times_s(receipt: dict, phases: list[tuple]) -> list[float] | None:
    """The raw time of each denoising step (the runner keeps one entry per step_progress event, in arrival order, so the denoising groups are a slice of
    it). None when the receipt carries no times or they do not cover every event the timeline counts."""
    timing = receipt.get("timing") if isinstance(receipt.get("timing"), dict) else {}
    raw = timing.get("raw_step_times_ms")
    times = [float(v) / 1000.0 for v in raw] if isinstance(raw, list) and raw else timing.get("step_times_s")
    if not isinstance(times, list) or len(times) != sum(n for _s, _p, n, _f, _l in phases):
        return None
    out: list[float] = []
    offset = 0
    for status, _phase, n, _first, _last in phases:
        if status == "denoising":
            out.extend(float(v) for v in times[offset: offset + n])
        offset += n
    return out


def judge_job(role: str, receipt: dict, doc: dict, mod, picture_digest: str) -> list[tuple[str, bool, str]]:
    rows: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        rows.append((f"{role}: {name}", bool(ok), detail))

    request = receipt.get("request") if isinstance(receipt.get("request"), dict) else {}
    result = receipt.get("result") if isinstance(receipt.get("result"), dict) else {}
    meant = leg_request(role)

    # 3. the request says what the leg meant to say
    said = {k: request.get(k) for k in ("model_id", "preset", "steps", "cfg", "resolution", "frames", "seed")}
    said_loras = [{"id": e.get("id"), "weight": e.get("weight")} for e in (request.get("loras") or []) if isinstance(e, dict)] or None
    want_loras = meant["loras"]
    image = str(request.get("image_b64") or "")
    wrong = [f"{k}: sent {said[k]!r}, meant {meant[k]!r}" for k in said if said[k] != meant[k]]
    if said_loras != want_loras:
        wrong.append(f"loras: sent {said_loras!r}, meant {want_loras!r}")
    if not (image.startswith("<") and picture_digest and picture_digest[:12] in image):
        wrong.append(f"the start picture is not the session's ({image[:60]!r} against sha256 {picture_digest[:12]})")
    check("the request says what the leg meant to say (the preset word, steps and cfg as meant, the adapters, the start picture)", not wrong, "; ".join(wrong)[:400])
    check("the job completed", receipt.get("outcome") == "job_completed", f"outcome {receipt.get('outcome')!r}, error {receipt.get('error')!r}")
    mode = receipt.get("execution_mode") or result.get("execution_mode")
    check("the job ran on the Python worker (execution_mode legacy)", mode == "legacy", f"execution_mode {mode!r}")

    # 4. result.preset is the record the recipe computes for this request
    exp = expected_for(mod, request)
    record = result.get("preset")
    diffs = []
    if not isinstance(record, dict):
        diffs.append(f"result.preset is {record!r}")
    else:
        for key in ("name", "applied", "steps", "cfg", "notes"):
            if record.get(key) != exp["record"].get(key) and not (key in ("steps", "cfg") and same(record.get(key), exp["record"].get(key))):
                diffs.append(f"{key}: the job says {record.get(key)!r}, the recipe computes {exp['record'].get(key)!r}")
        got = [(e.get("name"), e.get("strength")) for e in (record.get("loras") or []) if isinstance(e, dict)]
        want = [(e["name"], e["strength"]) for e in exp["record"]["loras"]]
        if not pairs_match(got, want):
            diffs.append(f"loras: the job says {got}, the recipe attaches {want}")
    check("result.preset is the record the recipe computes for this request (name, applied, notes, the recipe's adapters in order, steps/cfg None where the request's own stood)",
          not diffs, "; ".join(diffs)[:500])
    if role == "control" and isinstance(record, dict):
        check("the never-overrule rule on the record: the control's own steps and cfg stood (steps and cfg None), the adapters are still the recipe's pair",
              record.get("steps") is None and record.get("cfg") is None and len(record.get("loras") or []) == len(exp["record"]["loras"]),
              f"steps {record.get('steps')!r}, cfg {record.get('cfg')!r}, {len(record.get('loras') or [])} adapter(s)")
    if role == "recipe" and isinstance(record, dict):
        check("the recipe took the empty request's place: its steps and cfg are on the record, the request's absent",
              same(record.get("steps"), exp["steps"]) and same(record.get("cfg"), exp["cfg"]) and record.get("applied") is True,
              f"record steps {record.get('steps')!r}, cfg {record.get('cfg')!r}, applied {record.get('applied')!r}")

    # 5. the steps it rendered
    timing = receipt.get("timing") if isinstance(receipt.get("timing"), dict) else {}
    counts = receipt.get("event_counts") if isinstance(receipt.get("event_counts"), dict) else {}
    phases = progress_phases(receipt)
    denoise_n = sum(n for status, _p, n, _f, _l in phases if status == "denoising")
    seen_n = sum(n for _s, _p, n, _f, _l in phases)
    step_times = denoise_times_s(receipt, phases)
    check("the job rendered the steps the record implies (result.steps, the denoising events of the timeline and the denoising step times agree; the text encoder's "
          "layers and the VAE's tiles are step_progress too, in phases of their own)",
          result.get("steps") == exp["steps"] and denoise_n == exp["steps"] and seen_n == counts.get("step_progress") and step_times is not None,
          f"expected {exp['steps']}: result.steps {result.get('steps')!r}, denoising events {denoise_n}, phases {[(s, n) for s, _p, n, _f, _l in phases]} "
          f"({seen_n} of {counts.get('step_progress')!r} step_progress events), denoising step times {None if step_times is None else len(step_times)}")

    # 6. the adapters it attached
    got_attach = attached_pairs(result)
    check("features.loras_applied is the recipe's adapters in attach order, then the user's at its strength",
          pairs_match(got_attach, exp["attach"]), f"expected {exp['attach']} | reported {got_attach}")

    # 7. the memory bar
    vram = receipt.get("vram") if isinstance(receipt.get("vram"), dict) else {}
    cap, spill, peak = vram.get("cap_mb"), vram.get("peak_shared_spill_mb"), vram.get("peak_dedicated_mb")
    check("the memory bar held: judged spill 0.0, no vram_violation, the dedicated peak under the cap",
          isinstance(spill, (int, float)) and spill == 0.0 and not counts.get("vram_violation") and isinstance(peak, (int, float))
          and isinstance(cap, (int, float)) and peak <= cap,
          f"spill {spill!r} MB, violations {counts.get('vram_violation', 0)}, peak dedicated {peak!r} of {cap!r} MB")

    # 8. the runner's own verdict
    reds = [c.get("name") for c in (receipt.get("checks") or []) if isinstance(c, dict) and not c.get("ok")]
    check("the runner's own verdict is PASS and none of its rows is red",
          receipt.get("verdict") == "PASS" and not reds and bool(receipt.get("checks")), f"verdict {receipt.get('verdict')!r}; red rows {reds[:4]}")
    return rows


def verdicts_by_family(rows: list) -> dict:
    """How many of the LoRA rows carry the core's verdict for each family the gateway asked about. The gateway asks every promoted native family (two
    here), and its budget of 12 new inspections per read is counted per (adapter, family), so a store of N adapters takes N x families / 12 reads."""
    counts: dict[str, int] = {}
    for m in rows:
        verdicts = m.get("core_verdicts") if isinstance(m, dict) else None
        for family, v in (verdicts.items() if isinstance(verdicts, dict) else []):
            if isinstance(v, dict) and isinstance(v.get("fit"), bool):
                counts[str(family)] = counts.get(str(family), 0) + 1
    return dict(sorted(counts.items()))


def judge_models(models: dict | None, reads: list) -> tuple[list[tuple[str, bool, str]], dict]:
    rows: list[tuple[str, bool, str]] = []
    reading = {"lora_rows": 0, "with_verdict": 0, "fit": 0, "refused": 0, "by_family": {}, "reads": reads}

    def check(name: str, ok: bool, detail: str = "") -> None:
        rows.append((f"catalogue: {name}", bool(ok), detail))

    entries = [m for m in ((models or {}).get("models") or []) if isinstance(m, dict) and m.get("role") == "lora"]
    reading["by_family"] = verdicts_by_family(entries)

    def verdict(m):
        v = (m.get("core_verdicts") or {}).get(VERDICT_FAMILY) if isinstance(m.get("core_verdicts"), dict) else None
        return v if isinstance(v, dict) and isinstance(v.get("fit"), bool) else None

    with_v = [m for m in entries if verdict(m) is not None]
    fit = [m for m in with_v if verdict(m)["fit"]]
    refused = [m for m in with_v if not verdict(m)["fit"]]
    reading.update(lora_rows=len(entries), with_verdict=len(with_v), fit=len(fit), refused=len(refused))
    last = reads[-1] if reads else {}
    check("the read on the session's gateway answered 200 and lists LoRA rows", bool(reads) and last.get("http") == 200 and len(entries) > 0,
          f"{len(reads)} read(s), last http {last.get('http')!r}, {len(entries)} LoRA rows")
    check(f"every LoRA row carries the core's verdict for {VERDICT_FAMILY}", bool(entries) and len(with_v) == len(entries),
          f"{len(with_v)} of {len(entries)} rows carry one ({len(fit)} fit, {len(refused)} refused)")
    check("the core both fits and refuses adapters (a verdict that never refuses is a promise nobody asked the core about)", len(fit) > 0 and len(refused) > 0,
          f"{len(fit)} fit, {len(refused)} refused")
    ids = {m.get("model_id") for m in refused}
    missing = [n for n in NAMED_REFUSALS if n not in ids]
    check("the refusals Z-247's row names are refused", not missing, f"not refused (or not listed): {missing}" if missing else f"both refused: {list(NAMED_REFUSALS)}")
    return rows, reading


# the names the session script writes into session_info.json (before the card is taken) and legs.json (after), and the judge reads
SESSION_KEYS = ("head", "core_built_from", "core_freshness_exit", "core_sources_clean", "dirty_files_under_backend", "runner_dirty")


def session_row(doc: dict) -> tuple[str, bool, str]:
    """The session's own facts. What the gateway and the worker ran is `backend/` in the run tree (and the runner), so those must be unmodified and must
    not have moved while the session ran; the core is a separate binary, built from a tree of its own, so what the tree's working copy holds under
    native/ is not what it ran: the core's own account of its sources and the freshness lineage describe it. A catalogue-only session (kind "catalogue")
    runs no runner, so the runner's state is not one of its facts."""
    dirty = [str(f) for f in (doc.get("dirty_files_under_backend") or [])]
    runs_runner = doc.get("kind") != "catalogue"
    ok = (bool(doc.get("head")) and doc.get("core_freshness_exit") == 0 and doc.get("core_sources_clean") is True and not dirty
          and (not runs_runner or not doc.get("runner_dirty")) and not doc.get("code_changed_during"))
    return ("the session names its commit, ran a fresh core built from clean sources, and no backend file or runner it ran was modified or moved while it ran", ok,
            f"head {str(doc.get('head') or '')[:12]}; core built from {str(doc.get('core_built_from') or '')[:12]} (freshness exit {doc.get('core_freshness_exit')!r}, "
            f"sources clean {doc.get('core_sources_clean')!r}); modified: {dirty[:4]}; runner modified: {doc.get('runner_dirty')!r}"
            + ("" if runs_runner else " (a catalogue-only session runs no runner)") + f"; moved while it ran: {doc.get('code_changed_during')}")


def check_session_info(info) -> tuple[bool, list[str]]:
    """The record the session script writes before it takes the card: every name the judge reads is in it, and the judge's session row passes on it.
    A tree or a core the judge would refuse is found here, before twenty minutes of the card, not after."""
    if not isinstance(info, dict):
        return False, ["  [FAIL] session_info.json is not an object"]
    lines, ok = [], True
    for key in SESSION_KEYS:
        if key not in info:
            ok = False
            lines.append(f"  [FAIL] session_info.json has no {key!r}: the script and the judge disagree on a name")
    name, row_ok, detail = session_row(info)
    lines.append(f"  [{'PASS' if row_ok else 'FAIL'}] {name}" + ("" if row_ok else f"  -- {detail}"))
    return ok and row_ok, lines


def judge(doc: dict, receipts: dict, models: dict | None, mod, picture_digest: str) -> tuple[list[tuple[str, bool, str]], dict]:
    checks: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append((name, bool(ok), detail))

    # 1. the session
    checks.append(session_row(doc))
    # 2. two jobs, one gateway, in order
    ids = [leg.get("id") for leg in (doc.get("legs") or [])]
    have = all(isinstance(receipts.get(r), dict) for r in LEGS)
    check("both jobs ran, the recipe job first", ids == list(LEGS) and have, f"legs {ids}; receipts read: {[r for r in LEGS if isinstance(receipts.get(r), dict)]}")
    if not have:
        return checks, {"jobs": {}, "catalogue": {}}
    bases = {receipts[r].get("base") for r in LEGS}
    jobs = [receipts[r].get("job_id") for r in LEGS]
    created = [str(receipts[r].get("created") or "") for r in LEGS]
    check("one gateway, two different jobs, the recipe job started before the control", len(bases) == 1 and len(set(jobs)) == 2 and created[0] <= created[1],
          f"bases {sorted(map(str, bases))}; jobs {jobs}; created {created}")
    for role in LEGS:
        checks.extend(judge_job(role, receipts[role], doc, mod, picture_digest))
    cat_rows, cat_reading = judge_models(models, (doc.get("models") or {}).get("reads") or [])
    checks.extend(cat_rows)
    return checks, {"jobs": {r: readings(receipts[r], mod) for r in LEGS}, "catalogue": cat_reading}


def judge_catalogue_session(doc: dict, models: dict | None) -> tuple[list[tuple[str, bool, str]], dict]:
    """The catalogue-only session (preset_session.ps1 -CatalogueOnly): the catalogue leg of Z-247 on its own, with no render. The session's facts (a
    runner is not one of them) and the read of the catalogue; the record must say it is a catalogue-only session's, so a full session's record is not
    judged by half of its rows."""
    checks: list[tuple[str, bool, str]] = [("the record is a catalogue-only session's (kind catalogue, no job legs)", doc.get("kind") == "catalogue" and not doc.get("legs"),
                                            f"kind {doc.get('kind')!r}, legs {len(doc.get('legs') or [])}")]
    checks.append(session_row(doc))
    cat_rows, cat_reading = judge_models(models, (doc.get("models") or {}).get("reads") or [])
    checks.extend(cat_rows)
    return checks, {"jobs": {}, "catalogue": cat_reading}


def readings(receipt: dict, mod) -> dict:
    request = receipt.get("request") or {}
    result = receipt.get("result") or {}
    timing = receipt.get("timing") or {}
    vram = receipt.get("vram") or {}
    exp = expected_for(mod, request)
    phases = progress_phases(receipt)
    denoising = [p for p in phases if p[0] == "denoising"]
    times = denoise_times_s(receipt, phases)
    return {"job_id": receipt.get("job_id"), "steps": result.get("steps"), "cfg_recorded": (result.get("preset") or {}).get("cfg"), "cfg_in_effect": exp["cfg"],
            "preset": result.get("preset"), "attached": attached_pairs(result), "end_to_end_s": timing.get("end_to_end_s"), "load_s": result.get("load_s"),
            "first_denoise_s": denoising[0][3] if denoising else None, "step_times_s": [round(v, 3) for v in times] if times else None,
            "phases": [{"status": s, "phase": p, "events": n, "first_s": f, "last_s": l} for s, p, n, f, l in phases],
            "peak_dedicated_mb": vram.get("peak_dedicated_mb"), "peak_shared_spill_mb": vram.get("peak_shared_spill_mb"),
            "peak_pinned_held_mb": vram.get("peak_pinned_held_mb"), "clip": result.get("output_file"), "runner_verdict": receipt.get("verdict")}


def table(report: dict) -> list[str]:
    lines = [f"  {'job':<8} {'steps':>5} {'cfg':>5}  {'attached adapters (attach order)':<64} {'e2e s':>7} {'load s':>7} {'denoise at':>10} {'dedicated':>9} {'spill':>6}"]
    for role in LEGS:
        rd = (report.get("jobs") or {}).get(role)
        if not rd:
            continue
        attached = ", ".join(f"{str(n)[:26]}@{s:g}" if isinstance(s, (int, float)) else str(n) for n, s in (rd.get("attached") or [])) or "-"
        lines.append(f"  {role:<8} {str(rd.get('steps')):>5} {str(rd.get('cfg_in_effect')):>5}  {attached[:64]:<64} {str(rd.get('end_to_end_s')):>7} {str(rd.get('load_s')):>7} "
                     f"{str(rd.get('first_denoise_s')):>10} {str(rd.get('peak_dedicated_mb')):>9} {str(rd.get('peak_shared_spill_mb')):>6}")
        for ph in rd.get("phases") or []:
            lines.append(f"  {'':<8} {ph.get('events')!s:>5} x {ph.get('phase')} ({ph.get('status')}) from {ph.get('first_s')} s to {ph.get('last_s')} s")
        if rd.get("step_times_s"):
            lines.append(f"  {'':<8} denoising step times (s): {rd['step_times_s']}")
    return lines


def catalogue_lines(reading: dict) -> list[str]:
    if not reading:
        return []
    lines = [f"  catalogue: {reading.get('with_verdict')} of {reading.get('lora_rows')} LoRA rows carry the core's verdict for {VERDICT_FAMILY}: "
             f"{reading.get('fit')} fit, {reading.get('refused')} refused (the row was filed at {FILED_COUNTS['fit']} fit and {FILED_COUNTS['refused']} refused"
             + ("; the same" if (reading.get("fit"), reading.get("refused")) == (FILED_COUNTS["fit"], FILED_COUNTS["refused"]) else "; a store that grew or shrank since is not the preset's doing") + ")"]
    if reading.get("by_family"):
        lines.append("    verdicts by family: " + ", ".join(f"{family} {n}" for family, n in reading["by_family"].items()))
    for i, read in enumerate(reading.get("reads") or [], 1):
        lines.append(f"    read {i}: http {read.get('http')}, {read.get('seconds')} s, {read.get('with_verdict')} of {read.get('lora_rows')} LoRA rows with a verdict")
    return lines


# ---------------------------------------------------------------- the catalogue read
def read_catalogue(base: str, out: Path, reads_max: int, timeout_s: float = 900.0, log=print, budget_s: float = 1200.0) -> list[dict]:
    """GET /api/v1/models on the session's gateway until every LoRA row carries the core's verdict for the native family, or `reads_max` reads, or a read
    that does not answer 200, or `budget_s` seconds are spent (no new read starts after that: the machine is held while this runs). The gateway makes at
    most 12 new inspections per read (`_CORE_VERDICT_BUDGET`, counted per adapter and family, and it asks every promoted native family: two here, so
    88 adapters take 15 reads); each read is timed, because the catalogue hashes every LoRA file's bytes before it looks at its cache and what that
    costs is a finding if it is large. The last body and the reads land in `out` (the check reads them from there)."""
    import time
    import urllib.request
    reads: list[dict] = []
    body = None
    began = time.perf_counter()
    for n in range(1, reads_max + 1):
        if n > 1 and time.perf_counter() - began >= budget_s:
            log(f"  the catalogue budget of {budget_s:g} s is spent after {n - 1} read(s): no further read")
            break
        remaining = budget_s - (time.perf_counter() - began)
        started = time.perf_counter()
        http, doc = 0, None
        try:
            with urllib.request.urlopen(f"{base.rstrip('/')}/api/v1/models", timeout=min(timeout_s, max(60.0, remaining))) as resp:
                http = resp.status
                doc = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:                                          # noqa: BLE001 - the read is recorded as it failed, never raised
            http = getattr(exc, "code", 0) or 0
            log(f"  read {n}: {type(exc).__name__}: {exc}")
        seconds = round(time.perf_counter() - started, 2)
        rows = [m for m in ((doc or {}).get("models") or []) if isinstance(m, dict) and m.get("role") == "lora"] if isinstance(doc, dict) else []
        with_v = [m for m in rows if isinstance(m.get("core_verdicts"), dict) and VERDICT_FAMILY in m["core_verdicts"]]
        by_family = verdicts_by_family(rows)
        reads.append({"http": http, "seconds": seconds, "lora_rows": len(rows), "with_verdict": len(with_v), "by_family": by_family})
        log(f"  read {n}: http {http}, {seconds} s, {len(with_v)} of {len(rows)} LoRA rows carry a verdict for {VERDICT_FAMILY} (by family: {by_family})")
        if isinstance(doc, dict):
            body = doc
        if http != 200 or (rows and len(with_v) == len(rows)):
            break
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps({"base": base, "family": VERDICT_FAMILY, "reads": reads, "models": (body or {}).get("models") or []}), encoding="utf-8")
    return reads


# ---------------------------------------------------------------- the start picture
def write_dusk_beach(path: Path, width: int = 640, height: int = 384) -> dict:
    """A deterministic dusk beach (sky gradient, a low sun, a glinting sea, foam lines, dark wet sand), written as an 8-bit RGB PNG from the standard library
    alone. The session needs a start picture for an i2v job and nothing in the repository is one; this one is the prompt's own scene, and the same bytes every time."""
    horizon, shore = int(height * 0.56), int(height * 0.76)
    sun_x, sun_y, sun_r = int(width * 0.64), int(height * 0.53), max(6, int(height * 0.06))
    rows = bytearray()
    state = 0x2545F491
    for y in range(height):
        rows.append(0)                                           # PNG filter type 0 (none) for every row
        for x in range(width):
            if y < horizon:                                       # sky: deep violet at the top, ember orange at the horizon
                t = (y / horizon) ** 1.4
                r, g, b = 26 + 206 * t, 22 + 96 * t, 70 - 6 * t
                d2 = (x - sun_x) ** 2 + (y - sun_y) ** 2
                glow = 190.0 / (1.0 + d2 / (sun_r * sun_r * 9.0))
                r, g, b = r + glow, g + glow * 0.62, b + glow * 0.2
                if d2 <= sun_r * sun_r:
                    r, g, b = 255, 218, 150
            elif y < shore:                                       # sea: dark teal, a glint column under the sun, a foam line every so often
                t = (y - horizon) / (shore - horizon)
                r, g, b = 30 - 16 * t, 58 - 26 * t, 92 - 36 * t
                reach = max(0.0, 1.0 - abs(x - sun_x) / (width * (0.05 + 0.20 * t)))
                streak = 0.5 + 0.5 * __import__("math").sin(y * 1.9 + x * 0.045)
                r, g, b = r + 170 * reach * streak, g + 110 * reach * streak, b + 40 * reach * streak
                band = (t * 7.0) % 1.0
                if band > 0.9 and 0.12 < t < 0.98:
                    foam = 60 + 60 * t
                    r, g, b = r + foam, g + foam, b + foam
            else:                                                 # sand: dark, a wet sheen near the water, grain from a fixed generator
                t = (y - shore) / (height - shore)
                state = (state * 1103515245 + 12345) & 0x7FFFFFFF
                grain = (state >> 16) % 13 - 6
                sheen = 34 * max(0.0, 1.0 - t * 2.2)
                r, g, b = 48 + sheen + grain, 40 + sheen * 0.8 + grain, 36 + sheen * 0.7 + grain
            rows += bytes((min(255, max(0, int(r))), min(255, max(0, int(g))), min(255, max(0, int(b)))))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(bytes(rows), 9)) + chunk(b"IEND", b""))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)
    return {"path": str(path), "bytes": len(png), "sha256": hashlib.sha256(png).hexdigest(), "width": width, "height": height}


def png_problems(path: Path, width: int, height: int) -> list[str]:
    """What is wrong with a PNG this file wrote: the signature, every chunk's CRC, the header's size and the decompressed length."""
    data = Path(path).read_bytes()
    problems = []
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        return ["no PNG signature"]
    pos, idat, ihdr = 8, b"", None
    while pos + 12 <= len(data):
        length = struct.unpack(">I", data[pos:pos + 4])[0]
        kind, body = data[pos + 4:pos + 8], data[pos + 8:pos + 8 + length]
        crc = struct.unpack(">I", data[pos + 8 + length:pos + 12 + length])[0]
        if zlib.crc32(kind + body) & 0xFFFFFFFF != crc:
            problems.append(f"{kind!r} chunk CRC differs")
        if kind == b"IHDR":
            ihdr = struct.unpack(">IIBBBBB", body)
        elif kind == b"IDAT":
            idat += body
        pos += 12 + length
    if ihdr is None or (ihdr[0], ihdr[1]) != (width, height) or ihdr[2:] != (8, 2, 0, 0, 0):
        problems.append(f"IHDR is {ihdr}")
    try:
        if len(zlib.decompress(idat)) != height * (1 + 3 * width):
            problems.append("the decompressed length is not height x (1 + 3 x width)")
    except zlib.error as exc:
        problems.append(f"IDAT does not decompress: {exc}")
    return problems


# ---------------------------------------------------------------- the self-test
def _synthetic(mod, root: Path, picture: dict) -> tuple[dict, dict, dict]:
    """A clean session as the real runner and gateway would have written it, built from the recipe itself."""
    receipts = {}
    for n, role in enumerate(LEGS):
        meant = leg_request(role)
        request = {"model_id": meant["model_id"], "prompt": PROMPT, "negative_prompt": "", "steps": meant["steps"], "resolution": RESOLUTION, "seed": SEED,
                   "format": "h264", "frames": FRAMES, "preset": "fast"}
        if meant["cfg"] is not None:
            request["cfg"] = meant["cfg"]
        if meant["loras"]:
            request["loras"] = [dict(e) for e in meant["loras"]]
        request["image_b64"] = f"<start.png: {picture['bytes']} bytes, sha256 {picture['sha256'][:12]}>"
        exp = expected_for(mod, request)
        steps = exp["steps"]
        layers, tiles = 7, 3                       # the live wan22 job read 7 text-encoder layers, its denoising steps and 3 VAE tiles: all of them step_progress
        events_s = [0.5] * layers + [30.0] + [6.0] * (steps - 1) + [2.0] * tiles
        receipts[role] = {
            "receipt": "zethus.generation-proof/v1", "created": f"2026-10-31T15:{10 + 20 * n:02d}:00", "base": "http://127.0.0.1:31100", "request": request,
            "job_id": f"zethus_job_synth{role}", "outcome": "job_completed", "error": None,
            "timing": {"end_to_end_s": 240.0 - 30 * n, "dispatch_to_started_s": 0.4, "first_step_after_dispatch_s": 20.0, "denoise_span_s": 50.0,
                       "step_times_s": events_s, "raw_step_times_ms": [round(v * 1000.0, 1) for v in events_s], "worker_wall_s": 230.0},
            "vram": {"cap_mb": 20876.0, "shared_limit_mb": 0.0, "peak_dedicated_mb": 9100.0, "peak_shared_spill_mb": 0.0, "peak_pinned_held_mb": 640.0},
            "event_counts": {"snapshot": 1, "job_started": 1, "vram": 40, "step_progress": layers + steps + tiles, "job_completed": 1, "job_released": 1},
            "timeline": [{"event": "job_started", "first_s": 2.4, "last_s": 2.4, "n": 1},
                         {"event": "step_progress", "status": "loading", "phase": "Encoding Text Prompt", "first_s": 20.0, "last_s": 23.0, "n": layers},
                         {"event": "step_progress", "status": "denoising", "phase": "Denoising", "first_s": 38.0, "last_s": 38.0 + 6.0 * steps, "n": steps},
                         {"event": "step_progress", "status": "decoding_vae", "phase": "VAE Decoding", "first_s": 100.0, "last_s": 104.0, "n": tiles},
                         {"event": "job_completed", "first_s": 105.0, "last_s": 105.0, "n": 1}],
            "result": {"family": FAMILY, "seed": SEED, "steps": steps, "frames": FRAMES, "width": 640, "height": 384, "load_s": 95.0, "execution_mode": "legacy",
                       "output_file": f"S:\\Zethus\\outputs\\videos\\synth_{role}.mp4",
                       "features": {"loras_applied": [{"name": nm, "strength": st} for nm, st in exp["attach"]], "notes": []},
                       "preset": copy.deepcopy(exp["record"])},
            "execution_mode": "legacy",
            "checks": [{"name": "job completed", "ok": True, "detail": ""}, {"name": "shared GPU memory spill == 0.0 MB", "ok": True, "detail": "peak spill 0.0 MB"},
                       {"name": "step_progress observed", "ok": True, "detail": f"{steps} steps"},
                       {"name": "the preset record is the expansion the recipe table predicts", "ok": True, "detail": ""},
                       {"name": "features.loras_applied names the requested adapters at their strengths, in the order given", "ok": True, "detail": ""}],
            "verdict": "PASS"}
    models = {"models": [{"model_id": f"lora_{i:02d}", "role": "lora", "core_verdicts": {VERDICT_FAMILY: {"fit": i % 3 != 0, "reason": ""}, "h3_fl2va": {"fit": True, "reason": ""}}}
                         for i in range(24)]
              + [{"model_id": n, "role": "lora", "core_verdicts": {VERDICT_FAMILY: {"fit": False, "reason": "refused"}}} for n in NAMED_REFUSALS]
              + [{"model_id": "some_checkpoint", "role": "checkpoint"}]}
    doc = {"schema": "zethus.preset-session/1", "tag": "synthetic", "head": "0123456789abcdef0123456789abcdef01234567", "core_built_from": "0123456789ab",
           "core_freshness_exit": 0, "core_sources_clean": True, "dirty_files_under_backend": [], "runner_dirty": False, "code_changed_during": [],
           "start_picture": picture, "models": {"reads": [{"http": 200, "seconds": 41.5, "lora_rows": 26, "with_verdict": 14}, {"http": 200, "seconds": 38.2, "lora_rows": 26, "with_verdict": 26}]},
           "legs": [{"id": "recipe", "exit": 0}, {"id": "control", "exit": 0}]}
    return doc, receipts, models


def self_test() -> int:
    failures = 0
    (ROOT / "Temp").mkdir(exist_ok=True)                    # scratch never goes to the system drive (AGENTS.md rule 2)
    mod = load_recipe_module(ROOT)
    with tempfile.TemporaryDirectory(dir=str(ROOT / "Temp")) as tmp:
        tmp_path = Path(tmp)
        picture = write_dusk_beach(tmp_path / "start.png")
        doc0, receipts0, models0 = _synthetic(mod, tmp_path, picture)
        digest = picture["sha256"]

        def verdict(name: str, ok: bool, detail: str = "") -> None:
            nonlocal failures
            if not ok:
                failures += 1
            print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail and not ok else ""))

        def run(label: str, mutate, expect_fail: str | None) -> None:
            doc, receipts, models = copy.deepcopy(doc0), copy.deepcopy(receipts0), copy.deepcopy(models0)
            mutate(doc, receipts, models)
            checks, _report = judge(doc, receipts, models, mod, digest)
            bad = [n for n, ok, _d in checks if not ok]
            if expect_fail is None:
                verdict(label, not bad, "; ".join(bad)[:300])
            else:
                hit = [n for n in bad if expect_fail in n]
                verdict(label, bool(hit), f"expected a red row naming {expect_fail!r}; reds were {[b[:60] for b in bad][:5]}")

        # the start picture
        problems = png_problems(Path(picture["path"]), 640, 384)
        verdict("the start picture is a whole 640x384 RGB PNG (signature, every CRC, the header, the decompressed length)", not problems, "; ".join(problems))
        again = write_dusk_beach(tmp_path / "start2.png")
        verdict("the start picture is the same bytes every time", again["sha256"] == picture["sha256"])

        run("the clean session passes", lambda d, r, m: None, None)
        base_checks, base_report = judge(doc0, receipts0, models0, mod, digest)
        verdict("the clean session has no red row and the readings carry both jobs", all(ok for _n, ok, _d in base_checks) and set(base_report["jobs"]) == set(LEGS))
        verdict("the recipe job's expectation is the recipe's: steps 4, cfg 1.0 and the Lightning pair (read from studio_presets, not restated)",
                receipts0["recipe"]["result"]["steps"] == 4 and base_report["jobs"]["recipe"]["cfg_in_effect"] == 1.0 and len(base_report["jobs"]["recipe"]["attached"]) == 2)
        verdict("the control's expectation is the pair, then its own adapter, at its own steps and cfg",
                [n for n, _s in base_report["jobs"]["control"]["attached"]][-1] == CONTROL_LORA and base_report["jobs"]["control"]["steps"] == CONTROL_STEPS
                and base_report["jobs"]["control"]["cfg_in_effect"] == CONTROL_CFG)

        def red_row(role, index):
            def mutate(d, r, m):
                r[role]["verdict"] = "FAIL"
                r[role]["checks"][index]["ok"] = False
            return mutate

        run("a control whose adapter audit row is red is refused (no excuse is left: QA's audit is preset-aware)", red_row("control", -1), "control: the runner's own verdict")
        run("a recipe job whose preset record row is red is refused", red_row("recipe", -2), "recipe: the runner's own verdict")
        run("a job whose other runner row is red is refused", red_row("recipe", 1), "recipe: the runner's own verdict")
        run("a runner verdict of PASS over a red row is refused", lambda d, r, m: r["control"]["checks"][1].update(ok=False), "control: the runner's own verdict")
        run("a receipt with no rows at all is refused", lambda d, r, m: r["recipe"].update(checks=[]), "recipe: the runner's own verdict")
        run("a runner verdict of FAIL over rows that are all green is refused", lambda d, r, m: r["control"].update(verdict="FAIL"), "control: the runner's own verdict")
        run("a receipt without a runner verdict is refused", lambda d, r, m: r["recipe"].pop("verdict"), "recipe: the runner's own verdict")

        zero = expected_for(mod, {"steps": 0, "cfg": None, "loras": [{"id": "idle_adapter", "weight": 0.0}, {"id": CONTROL_LORA, "weight": CONTROL_WEIGHT}]})
        verdict("an adapter at weight 0 is not expected among the attached (QA's audit: it is opened and checked and contributes nothing)",
                [n for n, _s in zero["attach"]] == [e["name"] for e in zero["record"]["loras"]] + [CONTROL_LORA], f"attach {zero['attach']}")

        def set_req(role, key, value):
            def mutate(d, r, m):
                r[role]["request"][key] = value
            return mutate

        def drop_req(role, key):
            def mutate(d, r, m):
                r[role]["request"].pop(key, None)
            return mutate

        run("a recipe job that states steps 8 (the runner's default) is refused", set_req("recipe", "steps", 8), "recipe: the request says")
        run("a recipe job that states a cfg is refused", set_req("recipe", "cfg", 1.0), "recipe: the request says")
        run("a recipe job that carries an adapter of its own is refused", set_req("recipe", "loras", [{"id": CONTROL_LORA, "weight": 0.7}]), "recipe: the request says")
        run("a request without the preset word is refused", drop_req("control", "preset"), "control: the request says")
        run("a control that does not state its own steps is refused", set_req("control", "steps", 0), "control: the request says")
        run("a control with another adapter weight is refused", set_req("control", "loras", [{"id": CONTROL_LORA, "weight": 1.0}]), "control: the request says")
        run("a start picture that is not the session's is refused", set_req("recipe", "image_b64", "<other.png: 10 bytes, sha256 deadbeefdead>"), "recipe: the request says")
        run("a start picture that is missing is refused", drop_req("control", "image_b64"), "control: the request says")

        def set_result(role, key, value):
            def mutate(d, r, m):
                r[role]["result"][key] = value
            return mutate

        def set_preset(role, key, value):
            def mutate(d, r, m):
                r[role]["result"]["preset"][key] = value
            return mutate

        run("a job that failed is refused", lambda d, r, m: r["recipe"].update(outcome="job_failed", error="Exception: x"), "recipe: the job completed")
        run("a job that ran on the native route is refused", lambda d, r, m: r["control"].update(execution_mode="native"), "control: the job ran on the Python worker")
        run("a result without the preset record is refused", set_result("recipe", "preset", None), "recipe: result.preset is the record")
        run("a record that did not apply is refused", set_preset("recipe", "applied", False), "recipe: result.preset is the record")
        run("a record with the wrong name is refused", set_preset("recipe", "name", "quality"), "recipe: result.preset is the record")
        run("a record whose notes claim the request's steps stood on a silent request is refused",
            set_preset("recipe", "notes", ["preset fast: steps 8 kept (request had its own)", "preset fast: cfg 1.0", "preset fast: 2 adapters attached"]), "recipe: result.preset is the record")
        run("a recipe record that lost an adapter is refused", lambda d, r, m: r["recipe"]["result"]["preset"].update(loras=r["recipe"]["result"]["preset"]["loras"][:1]), "recipe: result.preset is the record")
        run("a recipe record with its adapters swapped is refused", lambda d, r, m: r["recipe"]["result"]["preset"].update(loras=list(reversed(r["recipe"]["result"]["preset"]["loras"]))), "recipe: result.preset is the record")
        run("a recipe record with an adapter at another strength is refused", lambda d, r, m: r["recipe"]["result"]["preset"]["loras"][0].update(strength=0.5), "recipe: result.preset is the record")
        run("a recipe record that carries no steps is refused", set_preset("recipe", "steps", None), "recipe: result.preset is the record")
        run("a control record that says the recipe's steps won (the request's own overruled) is refused", set_preset("control", "steps", 4), "control: result.preset is the record")
        run("a control record that says the recipe's cfg won is refused", set_preset("control", "cfg", 1.0), "control: result.preset is the record")
        run("a control record that says the recipe's steps won also breaks the never-overrule rule", set_preset("control", "steps", 4), "control: the never-overrule rule")
        run("a control record that says the recipe's cfg won also breaks the never-overrule rule", set_preset("control", "cfg", 1.0), "control: the never-overrule rule")
        run("a control record that lists the user's adapter among the recipe's is refused",
            lambda d, r, m: r["control"]["result"]["preset"]["loras"].append({"name": CONTROL_LORA, "strength": 0.7}), "control: the never-overrule rule")
        def denoising_group(role, **fields):
            def mutate(d, r, m):
                next(g for g in r[role]["timeline"] if g.get("status") == "denoising").update(fields)
            return mutate

        def split_denoising(d, r, m):                       # a two-pass model reports its denoising in two groups: still one count
            timeline = r["control"]["timeline"]
            group = next(x for x in timeline if x.get("status") == "denoising")
            half = group["n"] // 2
            second = {**group, "phase": "Denoising pass 2", "first_s": group["first_s"] + 1.0, "n": group["n"] - half}
            group["n"] = half
            timeline.insert(timeline.index(group) + 1, second)

        run("a recipe job that rendered the request-less default of 8 steps is refused", set_result("recipe", "steps", 8), "recipe: the job rendered the steps")
        run("a recipe job whose denoising events say 8 is refused", denoising_group("recipe", n=8), "recipe: the job rendered the steps")
        run("a control job whose denoising events say the recipe's 4 is refused", denoising_group("control", n=4), "control: the job rendered the steps")
        run("a recipe job whose event count does not add up to its timeline is refused", lambda d, r, m: r["recipe"]["event_counts"].update(step_progress=8), "recipe: the job rendered the steps")
        run("a recipe job whose step times are missing is refused", lambda d, r, m: r["recipe"]["timing"].update(step_times_s=[], raw_step_times_ms=[]), "recipe: the job rendered the steps")
        run("a recipe job whose step times do not cover its events is refused",
            lambda d, r, m: r["recipe"]["timing"].update(raw_step_times_ms=r["recipe"]["timing"]["raw_step_times_ms"][:-1]), "recipe: the job rendered the steps")
        run("a control job that rendered the recipe's 4 steps is refused", set_result("control", "steps", 4), "control: the job rendered the steps")
        run("a job with no timeline at all is refused", lambda d, r, m: r["recipe"].pop("timeline"), "recipe: the job rendered the steps")
        run("a denoising count split over two groups (a two-pass model) still adds up", split_denoising, None)

        def consistent_denoising(role, n):                  # every step number agrees with the others and none with the record: only the denoising count can tell
            def mutate(d, r, m):
                receipt = r[role]
                next(g for g in receipt["timeline"] if g.get("status") == "denoising")["n"] = n
                events_s = [0.5] * 7 + [6.0] * n + [2.0] * 3
                receipt["timing"].update(step_times_s=events_s, raw_step_times_ms=[v * 1000.0 for v in events_s])
                receipt["event_counts"]["step_progress"] = 7 + n + 3
            return mutate

        run("a recipe job whose step numbers all agree with each other and not with the record (8 denoising steps) is refused", consistent_denoising("recipe", 8),
            "recipe: the job rendered the steps")
        run("a control job that denoised the recipe's 4 steps in a self-consistent receipt is refused", consistent_denoising("control", 4), "control: the job rendered the steps")
        run("a timeline that lists its groups out of order is judged the same", lambda d, r, m: r["control"]["timeline"].reverse(), None)
        reordered = copy.deepcopy(receipts0)
        reordered["control"]["timeline"].reverse()
        _checks, reordered_report = judge(doc0, reordered, models0, mod, digest)
        verdict("the denoising step times are the slice of the receipt's event times that belongs to the denoising group",
                base_report["jobs"]["recipe"]["step_times_s"] == [30.0] + [6.0] * 3 and base_report["jobs"]["control"]["step_times_s"] == [30.0] + [6.0] * (CONTROL_STEPS - 1),
                f"{base_report['jobs']['recipe']['step_times_s']}")
        verdict("the same slice is read when the timeline lists its groups out of order (the groups are put in order of first_s)",
                reordered_report["jobs"]["control"]["step_times_s"] == base_report["jobs"]["control"]["step_times_s"], f"{reordered_report['jobs']['control']['step_times_s']}")
        verdict("the readings carry the phases in order, the text encoder's layers, the denoising steps and the VAE's tiles, and when denoising began",
                [p["status"] for p in base_report["jobs"]["recipe"]["phases"]] == ["loading", "denoising", "decoding_vae"]
                and [p["events"] for p in base_report["jobs"]["recipe"]["phases"]] == [7, 4, 3] and base_report["jobs"]["recipe"]["first_denoise_s"] == 38.0,
                f"{base_report['jobs']['recipe']['phases']}")

        def loras(role, edit):
            def mutate(d, r, m):
                r[role]["result"]["features"]["loras_applied"] = edit(r[role]["result"]["features"]["loras_applied"])
            return mutate

        run("a recipe job whose adapters were attached in the wrong order is refused", loras("recipe", lambda g: list(reversed(g))), "recipe: features.loras_applied")
        run("a recipe job that attached only one adapter is refused", loras("recipe", lambda g: g[:1]), "recipe: features.loras_applied")
        run("a recipe job that attached nothing is refused", loras("recipe", lambda g: []), "recipe: features.loras_applied")
        run("a control job that dropped the recipe's pair (the user's adapter alone) is refused", loras("control", lambda g: g[2:]), "control: features.loras_applied")
        run("a control job that put the user's adapter first is refused", loras("control", lambda g: [g[2]] + g[:2]), "control: features.loras_applied")
        run("a control job that dropped the user's adapter is refused", loras("control", lambda g: g[:2]), "control: features.loras_applied")
        run("a control job that attached the user's adapter at another strength is refused", loras("control", lambda g: g[:2] + [{**g[2], "strength": 1.0}]), "control: features.loras_applied")

        def vram(role, **fields):
            def mutate(d, r, m):
                r[role]["vram"].update(fields)
            return mutate

        run("a job with judged spill above zero is refused", vram("recipe", peak_shared_spill_mb=17.855), "recipe: the memory bar")
        run("a job with an unmeasured spill is refused", vram("control", peak_shared_spill_mb=None), "control: the memory bar")
        run("a job over the dedicated cap is refused", vram("control", peak_dedicated_mb=21000.0), "control: the memory bar")
        run("a job with a vram_violation event is refused", lambda d, r, m: r["recipe"]["event_counts"].update(vram_violation=1), "recipe: the memory bar")

        run("a session that ran on a stale core is refused", lambda d, r, m: d.update(core_freshness_exit=1), "the session names its commit")
        run("a session that ran on a core built from modified sources is refused", lambda d, r, m: d.update(core_sources_clean=False), "the session names its commit")
        run("a session that does not say whether the core's sources were clean is refused", lambda d, r, m: d.pop("core_sources_clean"), "the session names its commit")
        run("a session that ran on a modified backend source is refused", lambda d, r, m: d.update(dirty_files_under_backend=[" M backend/app/engine/engine_bridge.py"]), "the session names its commit")
        run("a session that ran a modified runner is refused", lambda d, r, m: d.update(runner_dirty=True), "the session names its commit")
        run("a session whose code moved while it ran is refused", lambda d, r, m: d.update(code_changed_during=["backend/app/main.py"]), "the session names its commit")
        run("a session without a commit is refused", lambda d, r, m: d.update(head=""), "the session names its commit")
        run("a control that started before the recipe job is refused", lambda d, r, m: r["control"].update(created="2026-10-31T15:00:00"), "one gateway, two different jobs")
        run("two legs that are one job are refused", lambda d, r, m: r["control"].update(job_id=r["recipe"]["job_id"]), "one gateway, two different jobs")
        run("two jobs on two gateways are refused", lambda d, r, m: r["control"].update(base="http://127.0.0.1:31101"), "one gateway, two different jobs")
        run("a session with a missing leg is refused", lambda d, r, m: r.pop("control"), "both jobs ran")

        def verdicts(edit):
            def mutate(d, r, m):
                for row in m["models"]:
                    if row.get("role") == "lora":
                        edit(row)
            return mutate

        run("a catalogue without any core verdict is refused", verdicts(lambda row: row.pop("core_verdicts", None)), "every LoRA row carries")
        run("a catalogue where one row has no verdict is refused", lambda d, r, m: m["models"][0].pop("core_verdicts"), "every LoRA row carries")
        run("a catalogue where the core refuses nothing is refused", verdicts(lambda row: row["core_verdicts"][VERDICT_FAMILY].update(fit=True)), "the core both fits and refuses")
        run("a catalogue where the core fits nothing is refused", verdicts(lambda row: row["core_verdicts"][VERDICT_FAMILY].update(fit=False)), "the core both fits and refuses")
        run("a catalogue where a named refusal reads fit is refused",
            lambda d, r, m: next(x for x in m["models"] if x["model_id"] == NAMED_REFUSALS[0])["core_verdicts"][VERDICT_FAMILY].update(fit=True), "the refusals Z-247's row names")
        run("a catalogue where a named refusal is not listed is refused", lambda d, r, m: m["models"].remove(next(x for x in m["models"] if x["model_id"] == NAMED_REFUSALS[1])), "the refusals Z-247's row names")
        run("a verdict for another family does not stand in for the native one", verdicts(lambda row: row.update(core_verdicts={"h3_fl2va": row["core_verdicts"][VERDICT_FAMILY]})), "every LoRA row carries")
        run("a catalogue read that did not answer 200 is refused", lambda d, r, m: d["models"]["reads"].append({"http": 500, "seconds": 3.0}), "the read on the session's gateway")
        run("a session with no catalogue read is refused", lambda d, r, m: d["models"].update(reads=[]), "the read on the session's gateway")

        # the catalogue reader, against a local stand-in for the gateway: a store of 30 adapters the gateway inspects 12 at a time
        import http.server
        import threading

        def serve(handler_factory):
            server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler_factory)
            threading.Thread(target=server.serve_forever, daemon=True).start()
            return server, f"http://127.0.0.1:{server.server_address[1]}"

        class Growing(http.server.BaseHTTPRequestHandler):
            reads, rows, per_read = 0, 30, 12

            def do_GET(self):                                             # noqa: N802 - the stdlib's name
                type(self).reads += 1
                known = min(type(self).rows, type(self).reads * type(self).per_read)
                models = [{"model_id": f"lora_{i:02d}", "role": "lora", **({"core_verdicts": {VERDICT_FAMILY: {"fit": i % 2 == 0, "reason": ""}, "h3_fl2va": {"fit": True, "reason": ""}}} if i < known else {})}
                          for i in range(type(self).rows)]
                body = json.dumps({"models": models, "ckpts_dir": "x"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):                                    # noqa: D401
                pass

        class Failing(Growing):
            def do_GET(self):                                             # noqa: N802
                type(self).reads += 1
                self.send_response(500)
                self.send_header("Content-Length", "0")
                self.end_headers()

        class NeverDone(Growing):
            per_read = 1

        quiet = lambda *_a: None                                          # noqa: E731
        for cls, label, max_reads, want_reads, want_http, want_complete in (
                (Growing, "reads until every row carries a verdict and then stops (30 rows, 12 a read: three reads)", 8, 3, 200, True),
                (NeverDone, "stops at the read budget when the gateway never finishes (1 row a read, 30 rows, budget 4)", 4, 4, 200, False),
                (Failing, "stops at the first read that does not answer 200", 8, 1, 500, False)):
            cls.reads = 0
            server, url = serve(cls)
            try:
                got = read_catalogue(url, tmp_path / "catalogue_test.json", max_reads, timeout_s=20, log=quiet)
            finally:
                server.shutdown()
            complete = bool(got and got[-1]["lora_rows"] > 0 and got[-1]["with_verdict"] == got[-1]["lora_rows"])
            verdict(f"the catalogue reader {label}", len(got) == want_reads and got[-1]["http"] == want_http and complete == want_complete,
                    f"{len(got)} reads, last {got[-1] if got else None}")
            if cls is Growing:
                verdict("the catalogue reader counts the verdicts by family on every read (the gateway asks every promoted family)",
                        [r["by_family"] for r in got] == [{"h3_fl2va": 12, VERDICT_FAMILY: 12}, {"h3_fl2va": 24, VERDICT_FAMILY: 24}, {"h3_fl2va": 30, VERDICT_FAMILY: 30}],
                        f"{[r.get('by_family') for r in got]}")
        NeverDone.reads = 0
        server, url = serve(NeverDone)
        try:
            spent = read_catalogue(url, tmp_path / "catalogue_budget.json", 8, timeout_s=20, log=quiet, budget_s=0.0)
        finally:
            server.shutdown()
        verdict("the catalogue reader starts no new read once its time budget is spent (the card is leased while it runs): one read at a budget of 0 s", len(spent) == 1,
                f"{len(spent)} reads")
        saved = load_json(tmp_path / "catalogue_test.json")
        verdict("the catalogue reader saves the reads and the last body for the check", saved.get("family") == VERDICT_FAMILY and isinstance(saved.get("reads"), list) and "models" in saved)
        # nothing listening: recorded as a failed read (http 0), never raised
        dead = read_catalogue("http://127.0.0.1:9", tmp_path / "catalogue_dead.json", 2, timeout_s=3, log=quiet)
        verdict("the catalogue reader records a gateway that is not there as a failed read, not an exception", len(dead) == 1 and dead[0]["http"] == 0)

        # the record the script writes before it takes the card: the judge's names, and its session row on them
        good_info = {k: doc0[k] for k in SESSION_KEYS}
        ok_info, info_lines = check_session_info(good_info)
        verdict("a session_info.json with the judge's names and a clean tree passes the judge's session row", ok_info, "; ".join(info_lines)[:300])
        for label, edit in (("a missing name (the script and the judge disagree on it)", lambda i: i.pop("dirty_files_under_backend")),
                            ("a stale core", lambda i: i.update(core_freshness_exit=5)),
                            ("a core built from modified sources", lambda i: i.update(core_sources_clean=False)),
                            ("a modified backend file", lambda i: i.update(dirty_files_under_backend=[" M backend/app/main.py"])),
                            ("a modified runner", lambda i: i.update(runner_dirty=True)),
                            ("no commit", lambda i: i.update(head=""))):
            info = copy.deepcopy(good_info)
            edit(info)
            verdict(f"a session_info.json with {label} is refused before the card is taken", not check_session_info(info)[0])
        verdict("a session_info.json that is not an object is refused", not check_session_info([])[0])

        # the catalogue-only session (preset_session.ps1 -CatalogueOnly): the session's facts without a runner, and the catalogue rows, no job
        cat_doc0 = {**{k: doc0[k] for k in SESSION_KEYS}, "schema": "zethus.catalogue-session/1", "kind": "catalogue", "tag": "synthetic_catalogue", "code_changed_during": [],
                    "core_backend": "mock", "models": copy.deepcopy(doc0["models"])}

        def run_cat(label: str, mutate, expect_fail: str | None) -> None:
            doc, models = copy.deepcopy(cat_doc0), copy.deepcopy(models0)
            mutate(doc, models)
            checks, _report = judge_catalogue_session(doc, models if models["models"] else None)
            bad = [n for n, ok, _d in checks if not ok]
            if expect_fail is None:
                verdict(label, not bad, "; ".join(bad)[:300])
            else:
                hit = [n for n in bad if expect_fail in n]
                verdict(label, bool(hit), f"expected a red row naming {expect_fail!r}; reds were {[b[:60] for b in bad][:5]}")

        run_cat("the clean catalogue-only session passes", lambda d, m: None, None)
        cat_checks, cat_report = judge_catalogue_session(cat_doc0, models0)
        verdict("a catalogue-only judgement is the record row, the session row and the four catalogue rows, and no job row", len(cat_checks) == 6 and not cat_report["jobs"],
                f"{[n[:50] for n, _o, _d in cat_checks]}")
        verdict("the readings count the verdicts by family (the gateway asks every promoted family: 26 rows carry one for the first, 24 for the second here)",
                cat_report["catalogue"]["by_family"] == {"h3_fl2va": 24, VERDICT_FAMILY: 26}, f"{cat_report['catalogue']['by_family']}")
        run_cat("a catalogue-only session whose core is stale is refused", lambda d, m: d.update(core_freshness_exit=5), "the session names its commit")
        run_cat("a catalogue-only session with a modified backend file is refused (the gateway ran from it)",
                lambda d, m: d.update(dirty_files_under_backend=[" M backend/app/main.py"]), "the session names its commit")
        run_cat("a catalogue-only session with backend code that moved while it ran is refused", lambda d, m: d.update(code_changed_during=["backend/app/main.py"]),
                "the session names its commit")
        run_cat("a modified runner does not refuse a catalogue-only session (it runs none)", lambda d, m: d.update(runner_dirty=True), None)
        run_cat("a record that does not say it is a catalogue-only session's is refused", lambda d, m: d.pop("kind"), "the record is a catalogue-only session's")
        run_cat("a full session's record (job legs) is not judged as a catalogue-only one", lambda d, m: d.update(legs=[{"id": "recipe"}, {"id": "control"}]),
                "the record is a catalogue-only session's")
        run_cat("a catalogue-only session with no catalogue at all is refused", lambda d, m: m.update(models=[]), "the read on the session's gateway")
        run_cat("a catalogue-only session whose read answered 500 is refused", lambda d, m: d["models"]["reads"].append({"http": 500, "seconds": 0.4}),
                "the read on the session's gateway")
        run_cat("a catalogue-only session where one row lacks its verdict is refused", lambda d, m: m["models"][0].pop("core_verdicts"), "every LoRA row carries")
        info_cat = {**good_info, "kind": "catalogue", "runner_dirty": True}
        verdict("a catalogue-only session_info.json passes the pre-card row although the runner is modified (it runs none)", check_session_info(info_cat)[0])
        verdict("the same record without its kind is refused before the card is taken (the runner counts again)", not check_session_info({k: v for k, v in info_cat.items() if k != "kind"})[0])

        # a corrected judgement names the one it replaces (and the command line end to end, on the clean synthetic session)
        old_receipt = tmp_path / "20261031-000000_z247_preset_check_fail.json"
        old_receipt.write_text(json.dumps({"verdict": "FAIL", "checks": []}), encoding="utf-8")
        why = "the first judge counted every step_progress event as a step"
        record = supersedes_record(old_receipt, why)
        verdict("a corrected judgement names the receipt it supersedes: its file, the hash of its bytes, the verdict it gave and why",
                record == {"receipt": old_receipt.name, "sha256": sha256_file(old_receipt), "verdict": "FAIL", "why": why}, f"{record}")
        this_file = str(Path(__file__).resolve())
        for label, argv in (("--supersedes without its reason", ["--legs", "x.json", "--supersedes", str(old_receipt)]),
                            ("a reason without the receipt it is for", ["--legs", "x.json", "--supersedes-why", "because"]),
                            ("--supersedes naming no file", ["--legs", "x.json", "--supersedes", str(tmp_path / "none.json"), "--supersedes-why", "because"])):
            proc = subprocess.run([sys.executable, this_file, *argv], capture_output=True, text=True, timeout=60)
            verdict(f"{label} is refused as a usage error (exit 2) before anything is read", proc.returncode == 2, (proc.stderr or proc.stdout)[-200:])
        leg_files = {}
        for role in LEGS:
            leg_files[role] = tmp_path / f"{role}.json"
            leg_files[role].write_text(json.dumps(receipts0[role]), encoding="utf-8")
        catalogue_file = tmp_path / "catalogue.json"
        catalogue_file.write_text(json.dumps({"reads": doc0["models"]["reads"], "models": models0["models"]}), encoding="utf-8")
        legs_doc = {**copy.deepcopy(doc0), "models": {"path": str(catalogue_file)}, "legs": [{"id": r, "exit": 0, "receipt": str(leg_files[r])} for r in LEGS]}
        (tmp_path / "legs.json").write_text(json.dumps(legs_doc), encoding="utf-8")
        out_dir = tmp_path / "receipts_out"
        proc = subprocess.run([sys.executable, this_file, "--legs", str(tmp_path / "legs.json"), "--root", str(ROOT), "--receipts-dir", str(out_dir),
                               "--supersedes", str(old_receipt), "--supersedes-why", why], capture_output=True, text=True, timeout=120)
        written = sorted(out_dir.glob("*_z247_preset_check_*.json")) if out_dir.is_dir() else []
        body = load_json(written[0]) if len(written) == 1 else {}
        verdict("the command line judges the clean synthetic session end to end: exit 0, one receipt, verdict PASS, both sources hashed", proc.returncode == 0 and len(written) == 1
                and body.get("verdict") == "PASS" and {k: v.get("sha256") for k, v in (body.get("sources") or {}).items()} == {r: sha256_file(leg_files[r]) for r in LEGS},
                (proc.stdout + proc.stderr)[-300:])
        verdict("that receipt carries the supersedes block, and the superseded receipt is left where it was, byte for byte",
                body.get("supersedes") == record and old_receipt.is_file() and sha256_file(old_receipt) == record["sha256"], f"{body.get('supersedes')}")
        bad_receipt = copy.deepcopy(receipts0["recipe"])
        bad_receipt["result"]["steps"] = 8
        (tmp_path / "recipe_bad.json").write_text(json.dumps(bad_receipt), encoding="utf-8")
        bad_doc = {**legs_doc, "legs": [{"id": "recipe", "exit": 0, "receipt": str(tmp_path / "recipe_bad.json")}, {"id": "control", "exit": 0, "receipt": str(leg_files["control"])}]}
        (tmp_path / "legs_bad.json").write_text(json.dumps(bad_doc), encoding="utf-8")
        out_bad = tmp_path / "receipts_bad"
        proc = subprocess.run([sys.executable, this_file, "--legs", str(tmp_path / "legs_bad.json"), "--root", str(ROOT), "--receipts-dir", str(out_bad)],
                              capture_output=True, text=True, timeout=120)
        written_bad = sorted(out_bad.glob("*_z247_preset_check_fail.json")) if out_bad.is_dir() else []
        body_bad = load_json(written_bad[0]) if len(written_bad) == 1 else {}
        verdict("the command line refuses a session whose recipe job rendered 8 steps: exit 1, one receipt named for the FAIL, saying FAIL, with no supersedes block it was not asked for",
                proc.returncode == 1 and len(written_bad) == 1 and body_bad.get("verdict") == "FAIL" and "supersedes" not in body_bad
                and any(c.get("ok") is False and "the job rendered the steps" in c.get("name", "") for c in body_bad.get("checks") or []), (proc.stdout + proc.stderr)[-300:])
        catalogue_only_doc = {**copy.deepcopy(cat_doc0), "models": {"path": str(catalogue_file), "exit": 0}}
        (tmp_path / "catalogue_session.json").write_text(json.dumps(catalogue_only_doc), encoding="utf-8")
        out_cat = tmp_path / "receipts_catalogue"
        proc = subprocess.run([sys.executable, this_file, "--catalogue-session", str(tmp_path / "catalogue_session.json"), "--root", str(ROOT), "--receipts-dir", str(out_cat)],
                              capture_output=True, text=True, timeout=120)
        written_cat = sorted(out_cat.glob("*_z247_catalogue_check_pass.json")) if out_cat.is_dir() else []
        body_cat = load_json(written_cat[0]) if len(written_cat) == 1 else {}
        verdict("the command line judges the clean catalogue-only session end to end: exit 0, one receipt named catalogue_check_pass, its own schema, the verdicts counted by family, no job",
                proc.returncode == 0 and len(written_cat) == 1 and body_cat.get("verdict") == "PASS" and body_cat.get("schema") == "zethus.catalogue-check/1"
                and (body_cat.get("readings") or {}).get("catalogue", {}).get("by_family") == {"h3_fl2va": 24, VERDICT_FAMILY: 26} and not (body_cat.get("readings") or {}).get("jobs")
                and body_cat.get("session", {}).get("kind") == "catalogue", (proc.stdout + proc.stderr)[-300:])
        thin_file = tmp_path / "catalogue_thin.json"
        thin_file.write_text(json.dumps({"reads": doc0["models"]["reads"], "models": [{k: v for k, v in m.items() if k != "core_verdicts"} for m in models0["models"]]}), encoding="utf-8")
        (tmp_path / "catalogue_session_bad.json").write_text(json.dumps({**catalogue_only_doc, "models": {"path": str(thin_file), "exit": 1}}), encoding="utf-8")
        out_cat_bad = tmp_path / "receipts_catalogue_bad"
        proc = subprocess.run([sys.executable, this_file, "--catalogue-session", str(tmp_path / "catalogue_session_bad.json"), "--root", str(ROOT), "--receipts-dir", str(out_cat_bad)],
                              capture_output=True, text=True, timeout=120)
        written_cat_bad = sorted(out_cat_bad.glob("*_z247_catalogue_check_fail.json")) if out_cat_bad.is_dir() else []
        verdict("the command line refuses a catalogue-only session whose rows carry no verdicts: exit 1 and a receipt named catalogue_check_fail",
                proc.returncode == 1 and len(written_cat_bad) == 1 and load_json(written_cat_bad[0]).get("verdict") == "FAIL", (proc.stdout + proc.stderr)[-300:])

        # the session script: parse, and its dry run (no lease, no process, no file)
        script = HERE / "preset_session.ps1"
        if script.is_file():
            text = script.read_text(encoding="utf-8")
            def writes(key: str) -> int:                  # a key in a hashtable literal, not the variable of the same word ($head = ...)
                return len(re.findall(rf"(?<![\$\w]){key} =", text))
            lacking = [k for k in SESSION_KEYS if writes(k) < 3] + [k for k in ("code_changed_during",) if writes(k) < 2]
            verdict("the script writes every name the judge reads, into session_info.json, legs.json and catalogue_session.json (a rename on one side only is found here)", not lacking,
                    f"not written in all: {lacking}")
            verdict("the script says kind 'catalogue' in a catalogue-only session's record and in its session_info.json (the judge lets a modified runner pass on that word)",
                    re.search(r"kind = 'catalogue'", text) is not None and re.search(r"kind = \$\(if \(\$CatalogueOnly\) \{ 'catalogue' \} else \{ 'preset' \}\)", text) is not None)
            verdict("the HIP plugin is a prerequisite of every session but a catalogue-only one (the mock core needs none)",
                    re.search(r"-not \$CatalogueOnly -and -not \(Test-Path \(Join-Path \$bin 'zethus_backend_hip\.dll'\)\)", text) is not None)
            verdict("a catalogue-only session needs the adapter store and nothing else of the checkpoint store (no weights, no picture, no runner flag)",
                    "no adapter store at" in text and re.search(r"if \(\$CatalogueOnly\) \{\s*#[^\n]*\n\s*if \(-not \(Test-Path \(Join-Path \$CkptsDir 'loras'\)\)\)", text) is not None)
            verdict("the script hands a catalogue-only session's record to the judge's --catalogue-session",
                    re.search(r'--catalogue-session "\$log\\catalogue_session\.json"', text) is not None)
            gate, take = text.find('--session-info "$log'), text.find("& python $lease acquire")
            verdict("the script runs the judge's session row on its own record before it takes the card", 0 <= gate < take, f"gate at {gate}, lease acquire at {take}")
            verdict("the script stops on the judge's refusal (exit 9) unless -AllowDirty says it knows",
                    re.search(r"\$infoExit -ne 0 -and -not \$AllowDirty\)\s*\{[^}]*exit 9", text) is not None)
            errors = ps_parse_errors(script)
            if errors is None:
                print("  [SKIP] preset_session.ps1 under PowerShell's own parser (no PowerShell on this machine)")
            else:
                verdict("preset_session.ps1 parses under PowerShell's own parser", errors == [], f"{errors[:3]}")
            shell = shutil.which("pwsh") or shutil.which("powershell")
            if shell is not None:
                shutil.rmtree(ROOT / "Temp" / "gateway_session" / "dryrun_selftest", ignore_errors=True)    # this test's own name: only this run can have made it
                proc = subprocess.run([shell, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(script), "-Tag", "dryrun_selftest", "-RunRoot", str(ROOT), "-DryRun"],
                                      capture_output=True, text=True, timeout=180, cwd=str(ROOT))
                out = proc.stdout
                verdict("-DryRun exits 0", proc.returncode == 0, (out + proc.stderr)[-300:])
                recipe_line = next((ln for ln in out.splitlines() if ln.startswith("job recipe")), "")
                control_line = next((ln for ln in out.splitlines() if ln.startswith("job control")), "")
                verdict("-DryRun's recipe job is silent: --preset fast --steps 0, no --cfg, no --lora, and the start picture",
                        "--preset fast" in recipe_line and "--steps 0" in recipe_line and "--cfg" not in recipe_line and "--lora" not in recipe_line and "--image" in recipe_line, recipe_line[-300:])
                verdict(f"-DryRun's control job states its own: --preset fast --steps {CONTROL_STEPS} --cfg {CONTROL_CFG:g} --lora {CONTROL_LORA}:{CONTROL_WEIGHT:g}",
                        all(tok in control_line for tok in ("--preset fast", f"--steps {CONTROL_STEPS}", f"--cfg {CONTROL_CFG:g}", f"--lora {CONTROL_LORA}:{CONTROL_WEIGHT:g}")) and "--image" in control_line,
                        control_line[-300:])
                verdict("-DryRun names the wan22 model and the frozen workload's size, frames and seed in both jobs",
                        all(f"--model {MODEL}" in ln and f"--resolution {RESOLUTION}" in ln and f"--frames {FRAMES}" in ln and f"--seed {SEED}" in ln for ln in (recipe_line, control_line)))
                verdict("-DryRun writes no file (no session folder appears)", not (ROOT / "Temp" / "gateway_session" / "dryrun_selftest").exists())

                # -CatalogueOnly: the card-free plan (no job, the mock core, the catalogue's own defaults), and an explicit value beats a default
                cat_folder = ROOT / "Temp" / "gateway_session" / "z247_catalogue"
                existed = cat_folder.exists()
                proc = subprocess.run([shell, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(script), "-RunRoot", str(ROOT), "-CatalogueOnly", "-DryRun"],
                                      capture_output=True, text=True, timeout=180, cwd=str(ROOT))
                cat_out = proc.stdout
                verdict("-CatalogueOnly -DryRun exits 0", proc.returncode == 0, (cat_out + proc.stderr)[-300:])
                verdict("-CatalogueOnly -DryRun plans no job and no start picture (no 'job ' line, no 'start picture' line)",
                        not any(ln.startswith(("job ", "start picture")) for ln in cat_out.splitlines()), cat_out[-300:])
                core_line = next((ln for ln in cat_out.splitlines() if ln.startswith("core:")), "")
                verdict("-CatalogueOnly -DryRun serves the mock core without the HIP plugin (core: ... serve --backend mock, no --plugin-dir)",
                        "serve --backend mock" in core_line and "--plugin-dir" not in core_line, core_line)
                full_core_line = next((ln for ln in out.splitlines() if ln.startswith("core:")), "")
                verdict("-DryRun of the full session serves the HIP core with its plugin directory (core: ... serve --backend hip --plugin-dir)",
                        "serve --backend hip --plugin-dir" in full_core_line, full_core_line)
                verdict("-CatalogueOnly -DryRun takes the catalogue's own defaults: tag z247_catalogue, --reads 20 --budget 3600, a lease of 90 minutes",
                        "tag z247_catalogue" in cat_out and "--reads 20 --budget 3600" in cat_out and "lease ttl 90 min" in cat_out, cat_out[-300:])
                verdict("-CatalogueOnly -DryRun names the judge's --catalogue-session entry", "--catalogue-session" in cat_out, cat_out[-300:])
                proc = subprocess.run([shell, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(script), "-RunRoot", str(ROOT), "-CatalogueOnly", "-DryRun",
                                       "-Tag", "dryrun_selftest", "-ModelsReads", "3", "-ModelsBudgetSec", "100", "-LeaseTtlMin", "7"],
                                      capture_output=True, text=True, timeout=180, cwd=str(ROOT))
                verdict("-CatalogueOnly: a value given on the command line beats the catalogue defaults (--reads 3 --budget 100, lease 7, the tag given)",
                        proc.returncode == 0 and "--reads 3 --budget 100" in proc.stdout and "lease ttl 7 min" in proc.stdout and "tag dryrun_selftest" in proc.stdout, proc.stdout[-300:])
                verdict("-CatalogueOnly -DryRun writes no file (the catalogue session folder is as it was)", cat_folder.exists() == existed and not (ROOT / "Temp" / "gateway_session" / "dryrun_selftest").exists())
            else:
                print("  [SKIP] preset_session.ps1's -DryRun plan (no PowerShell on this machine)")
        else:
            verdict("preset_session.ps1 exists next to this check", False)
    print(f"\n[{'SELF-TEST PASS' if failures == 0 else f'SELF-TEST FAIL: {failures}'}]")
    return 0 if failures == 0 else 1


def load_catalogue_models(doc: dict):
    """What --read-catalogue wrote (the reads and the last body), joined to the session record: the models body for the judge, and the reads put into the
    record. None when the session made no catalogue file."""
    models = None
    models_path = (doc.get("models") or {}).get("path")
    if models_path and Path(models_path).is_file():
        catalogue = load_json(Path(models_path))
        models = {"models": catalogue.get("models") or []}
        doc["models"] = {**(doc.get("models") or {}), "reads": catalogue.get("reads") or []}
    return models


def emit(args, doc: dict, checks: list, report: dict, stem: str, schema: str, sources: dict) -> int:
    """Print the rows and the readings, write the check's own receipt (outputs/receipts/<stamp>_z247_<stem>_check_<verdict>.json unless --no-receipt),
    and return the exit code: 0 only when every judged check passed."""
    print()
    for name, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))
    print()
    for line in (table(report) if report.get("jobs") else []) + catalogue_lines(report.get("catalogue")):
        print(line)
    ok = all(o for _n, o, _d in checks)
    out_doc = {"schema": schema, "created": datetime.now().isoformat(timespec="seconds"), "tag": doc.get("tag"), "root": str(args.root),
               "session": {k: doc.get(k) for k in ("kind", "head", "core_built_from", "core_freshness_exit", "core_sources_clean", "dirty_files_under_backend", "runner_dirty",
                                                   "code_changed_during", "start_picture")},
               "sources": sources, "readings": report, "checks": [{"name": n, "ok": o, "detail": d} for n, o, d in checks], "verdict": "PASS" if ok else "FAIL"}
    if args.supersedes:
        out_doc["supersedes"] = supersedes_record(args.supersedes, args.supersedes_why)
    if not args.no_receipt:
        out = args.receipts_dir or ROOT / "outputs" / "receipts"
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"{datetime.now():%Y%m%d-%H%M%S}_z247_{stem}_check_{out_doc['verdict'].lower()}.json"
        path.write_text(json.dumps(out_doc, indent=2, default=str), encoding="utf-8")
        print(f"  receipt: {path}")
    print(f"[VERDICT: {out_doc['verdict']}]")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--legs", type=Path, help="legs.json written by preset_session.ps1: the commit, the core, the start picture, the catalogue reads and, per job, its receipt")
    ap.add_argument("--root", type=Path, default=ROOT, help="the tree the gateway ran from: studio_presets.py is read from it (default: the tree this file is in)")
    ap.add_argument("--receipts-dir", type=Path, help="where the check's own receipt goes (default: outputs/receipts of the tree this file is in)")
    ap.add_argument("--no-receipt", action="store_true", help="do not write outputs/receipts/<stamp>_z247_preset_check_<verdict>.json")
    ap.add_argument("--picture", type=Path, help="write the deterministic dusk-beach start picture to this path and exit")
    ap.add_argument("--read-catalogue", type=Path, metavar="OUT", help="read GET /api/v1/models on --base until every LoRA row carries the core's verdict (at most --reads reads); the reads "
                                                                       "and the last body go to OUT; exit 0 when every row carries one")
    ap.add_argument("--base", default="http://127.0.0.1:31100", help="the gateway for --read-catalogue (default %(default)s)")
    ap.add_argument("--reads", type=int, default=8, help="at most this many catalogue reads (default %(default)s: the gateway inspects 12 new adapters per read)")
    ap.add_argument("--budget", type=float, default=1200.0, help="no new catalogue read starts after this many seconds (default %(default)s: the card is leased while it runs)")
    ap.add_argument("--session-info", type=Path, metavar="PATH", help="judge session_info.json (written before the card is taken): every name the judge reads is there and the session row passes; "
                                                                      "exit 0 when it does")
    ap.add_argument("--catalogue-session", type=Path, metavar="PATH", help="judge a catalogue-only session's record (preset_session.ps1 -CatalogueOnly writes it): the session row and "
                                                                           "the catalogue rows, no job; the receipt lands in outputs/receipts/<stamp>_z247_catalogue_check_<verdict>.json")
    ap.add_argument("--supersedes", type=Path, metavar="RECEIPT", help="with --legs or --catalogue-session: the earlier aggregate receipt this judgement replaces; it is named in the new receipt with the hash of its "
                                                                       "bytes and the verdict it gave, and left where it is (needs --supersedes-why)")
    ap.add_argument("--supersedes-why", metavar="TEXT", help="why the earlier receipt is replaced (a judge that was wrong, a gateway fault since fixed)")
    ap.add_argument("--self-test", action="store_true", help="synthetic receipts: the clean set passes, each fault is caught")
    args = ap.parse_args()
    if bool(args.supersedes) != bool(args.supersedes_why):
        ap.error("--supersedes and --supersedes-why go together (a correction says what it corrects and why)")
    if args.supersedes and not args.supersedes.is_file():
        ap.error(f"--supersedes: {args.supersedes} is not a file")
    if args.self_test:
        return self_test()
    if args.session_info:
        ok, lines = check_session_info(load_json(args.session_info))
        print("\n".join(lines))
        return 0 if ok else 1
    if args.picture:
        info = write_dusk_beach(args.picture)
        print(json.dumps(info))
        return 0
    if args.read_catalogue:
        reads = read_catalogue(args.base, args.read_catalogue, max(1, args.reads), budget_s=args.budget)
        last = reads[-1]
        return 0 if last["http"] == 200 and last["lora_rows"] > 0 and last["with_verdict"] == last["lora_rows"] else 1
    if args.catalogue_session:
        doc = load_json(args.catalogue_session)
        if not isinstance(doc, dict):
            print("[FAIL] the catalogue session record is not an object")
            return 1
        checks, report = judge_catalogue_session(doc, load_catalogue_models(doc))
        return emit(args, doc, checks, report, stem="catalogue", schema="zethus.catalogue-check/1", sources={})
    if not args.legs:
        ap.error("--legs is needed (or --picture, --read-catalogue, --catalogue-session, --session-info or --self-test)")
    doc = load_json(args.legs)
    if not isinstance(doc, dict) or not isinstance(doc.get("legs"), list):
        print("[FAIL] legs.json is not a session record (an object with a legs list)")
        return 1
    receipts = {}
    for leg in doc["legs"]:
        path = Path(str(leg.get("receipt") or ""))
        if not path.is_file():
            print(f"[FAIL] {leg.get('id')}: no receipt ({leg.get('receipt')!r}); the runner exited {leg.get('exit')}")
            return 1
        receipts[leg["id"]] = load_json(path)
    models = load_catalogue_models(doc)
    mod = load_recipe_module(args.root)
    picture_digest = str((doc.get("start_picture") or {}).get("sha256") or "")
    checks, report = judge(doc, receipts, models, mod, picture_digest)
    sources = {leg["id"]: {"receipt": leg.get("receipt"), "sha256": sha256_file(Path(leg["receipt"])), "runner_exit": leg.get("exit")} for leg in doc["legs"]}
    return emit(args, doc, checks, report, stem="preset", schema="zethus.preset-check/1", sources=sources)


if __name__ == "__main__":
    sys.exit(main())

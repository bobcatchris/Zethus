"""CPU-only: the receipts of a Z-185 pre-stage session (P0-1 of docs/VIDEO_OPTIMIZATION_PLAN.md), held to what makes them a measurement.

Z-185 closed with three commits (the demote policy, the prompt-hash text cache, no negative text at guidance 1.0) and a claim, "a warm
same-family hybrid job saves 15 to 25 s of Python pre-stage stall", that the plan bounds by a measurement nobody has taken: where the
pre-stage's wall goes on whole jobs through the gateway, on the card (P0-1). The session runs six jobs on one core and two gateways, every
one at the production default (the resident bank on), the Studio's default negative prompt, the hybrid route:

    gateway A   ZETHUS_TEXT_CACHE=off      a1 LTX, cold worker | a2 LTX, warm worker | a3 LTX, warm worker, another seed | a4 H3-FL2VA, warm worker
    gateway B   the product default        b1 LTX, cold worker | b2 LTX, warm worker, the same prompt (the cache's hit control)

The cache is off in A because since Z-185 commit 2 a repeated prompt skips the encoder and would turn jobs 2 to 4 into hits that never
reach the code under test. This file does not decide the claim and does not decide C2 (the plan's `HybridEncoderSlot`). It decides whether
the receipts are a measurement of them, and then prints the readings the plan asks for.

Judged (a red makes the session FAIL; each is a way the numbers would not mean what the plan reads them as):

    1. the session names the commit and whether engine_bridge.py was modified, and it was not; every job the plan names ran;
    2. every job completed on the hybrid route with the runner's own verdict PASS, on the one core process, the LTX jobs one workload
       (a3 differs in its seed only), every job carrying the Studio's default negative prompt, a4 the H3 job, no adapter;
    3. the pre-stage was timed in every job (schema, total, the flush phase, core_connect_ms, total covering its phases) and the flush
       facts are in the result;
    4. the cache did what its gateway was set to: jobs in A encoded (hit false, the encode and stage_write phases timed), b2 hit (no
       encoder phase, no encoder load), b1's result says which and its phases agree;
    5. the bank ran at the flat default, pinned to the gateway, in every LTX job (the budget the gateway sends, blocks resident, inside the budget);
    6. the latents: a1, a2, b1 and b2 byte-identical (a text-cache hit stages the bytes an encode makes), equal to a reference receipt of
       this workload when one is given (the negative prompt aside: LTX distilled never reads one), a3 different (the seed arrives),
       and a3's files are on disk, match their digests, are finite and not all zero;
    7. the memory bar held in every job (peak under the cap, judged spill 0.0) and the machine's CPU load was recorded (msg-031).

Read, not judged (the plan's own expectations and gate, so a red here is a finding, not a broken session):

    - the table: per job the cache hit, the pre-stage total and its phases (encode, stage_write, flush), the encoder's load share, the
      core connect, the flush facts, when the first core phase began and when the job completed (timeline seconds after the POST);
    - the C2 gate: GO C2 iff a2's encoder_load_ms is at least 8,000 (the standalone build recurs although the demote policy ran);
    - the hit control: b2's whole pre-stage under 200 ms; what a hit saves against a warm miss;
    - stage_write under 1 s on the misses (C2's acceptance), whether a negative was staged, and the encoder_slot once C2 exists.

    python prestage_check.py --legs legs.json [--reference RECEIPT] [--budget-mb 10500] [--cap-mb 20876]
    python prestage_check.py --self-test        # synthetic receipts: the clean set passes, each fault is caught

Exit 0 only when every judged check passes. The receipt lands in outputs/receipts/<stamp>_z185_prestage_check_<verdict>.json."""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from adapter_check import (DEFAULT_CAP_MB, STAGES, _write_tensor, cpu_summary, describe, ps_parse_errors,  # noqa: E402
                           read_tensor, sha256_of)

ROOT = Path(__file__).resolve().parents[3]
SCHEMA = "zethus.prestage_breakdown/1"
LTX_MODEL = "ltx-2.5-22b-distilled_diffusion_model_int8_convrot"
H3_MODEL = "MiniMax-H3-FL2VA_int8_convrot"
# --- Z-312's kind, on this file: the hand-run budget is pinned to the config ---------------
# DEFAULT_BUDGET_MB is the fallback a hand-run uses when no --budget-mb is given. It mirrors
# config.NATIVE_RESIDENT_BUDGET_MB, and a change to the config would otherwise leave this file
# judging arriving jobs against a budget the product no longer ships - silently, because the
# fallback is a plausible number. Read out of the config TEXT (not imported: this is a check, and
# it must not need the backend importable), and refuse on a mismatch.
DEFAULT_BUDGET_MB = 10500.0        # config.NATIVE_RESIDENT_BUDGET_MB at the time of writing
_CONFIG_SOURCE = "backend/app/config.py"
_CONFIG_ENV = "ZETHUS_NATIVE_RESIDENT_BUDGET_MB"


def _config_default(sources: tuple | None = None) -> tuple[float | None, str]:
    """The default MB the config ships: the literal fallback in its env lookup, or (None, why)."""
    import re as _re
    paths = sources or (ROOT / _CONFIG_SOURCE,)
    pattern = _re.compile(rf'{_CONFIG_ENV}"\s*,\s*"(\d+)"')
    for path in paths:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        found = pattern.search(text)
        if found:
            return float(found.group(1)), f"{path}:{text[:found.start()].count(chr(10)) + 1}"
    return None, f"no {_CONFIG_ENV} fallback readable in {', '.join(str(p) for p in paths)}"


def pin_config_budget(sources: tuple | None = None) -> list[str]:
    """DEFAULT_BUDGET_MB disagreeing with the config, as one line - empty when they agree."""
    shipped, where = _config_default(sources)
    if shipped is None:
        return [f"DEFAULT_BUDGET_MB ({DEFAULT_BUDGET_MB:g}) has no readable source: {where}"]
    if float(shipped) != float(DEFAULT_BUDGET_MB):
        return [f"DEFAULT_BUDGET_MB is {DEFAULT_BUDGET_MB:g} MB but the config ships {shipped:g} at {where}"]
    return []


STUDIO_NEGATIVE = "blurry, low quality, artifacts, watermark"      # frontend/src/store/useSettingsStore.ts DEFAULT_NEGATIVE_PROMPT
FROZEN_SEED = 424242
HIT_CONTROL_MS = 200.0               # the plan: a hit's whole pre-stage stays under this
C2_GATE_MS = 8000.0                  # the plan: GO C2 iff job 2's encoder_load_ms reaches this
STAGE_WRITE_LIMIT_MS = 1000.0        # the plan's C2 acceptance: the staging write under a second
PLAN = {                             # the six jobs, in the order the session runs them
    "a1": {"gw": "cacheoff", "kind": "ltx", "what": "cold worker, cache off"},
    "a2": {"gw": "cacheoff", "kind": "ltx", "what": "warm worker, cache off (the C2 gate job)"},
    "a3": {"gw": "cacheoff", "kind": "ltx", "what": "warm worker, another seed, cache off"},
    "a4": {"gw": "cacheoff", "kind": "h3", "what": "warm worker, H3-FL2VA, cache off"},
    "b1": {"gw": "cacheon", "kind": "ltx", "what": "cold worker, cache on"},
    "b2": {"gw": "cacheon", "kind": "ltx", "what": "warm worker, cache on (the hit control)"},
}
OPTIONAL = {"a4"}                    # the only job that may be skipped (no checkpoint, or the route is not hybrid), and only with its reason
FROZEN = ("a1", "a2", "b1", "b2")    # the seed-424242 jobs of the Z-094 workload


# ---------------------------------------------------------------------------------------------------- reading the session's files
def load_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def result_of(receipt: dict) -> dict:
    return receipt.get("result") or {}


def request_of(receipt: dict) -> dict:
    return {k: v for k, v in (receipt.get("request") or {}).items() if k != "loras"}


def timeline_seconds(receipt: dict, event: str, phase: str | None = None) -> float | None:
    """When the gateway's socket first delivered an event (or a step_progress phase), in seconds after the POST."""
    for entry in receipt.get("timeline") or []:
        if entry.get("event") != event:
            continue
        if phase is not None and (entry.get("phase") or entry.get("status")) != phase:
            continue
        value = entry.get("first_s")
        if isinstance(value, (int, float)):
            return float(value)
    return None


def facts(receipt: dict) -> dict:
    """One job's pre-stage and timing figures as its receipt carries them (None where a field is absent)."""
    res, timing, vram = result_of(receipt), receipt.get("timing") or {}, receipt.get("vram") or {}
    breakdown = res.get("prestage_breakdown") or {}
    phases, subs = breakdown.get("phases_ms") or {}, breakdown.get("subshares_ms") or {}
    staging, flush = res.get("staging") or {}, res.get("staging_flush") or {}
    cpu = cpu_summary(receipt)
    return {
        "hit": (staging.get("text_cache") or {}).get("hit"),
        "total_ms": breakdown.get("total_ms"),
        "encode_ms": phases.get("encode_ms"),
        "stage_write_ms": phases.get("stage_write_ms"),
        "flush_ms": phases.get("flush_ms"),
        "encoder_load_ms": subs.get("encoder_load_ms"),
        "core_connect_ms": breakdown.get("core_connect_ms"),
        "flush": {k: flush.get(k) for k in ("policy", "pipelines_released", "pipelines_demoted", "pipelines_skipped")},
        "staged_mb": round(((staging.get("text_hidden_states") or {}).get("bytes") or 0) / 1e6, 1) or None,
        "negative_staged": "negative_text_hidden_states" in staging,
        "encoder_slot": res.get("encoder_slot") or breakdown.get("encoder_slot"),
        "cold_load_at_s": timeline_seconds(receipt, "step_progress", "cold_load"),
        "job_completed_at_s": timeline_seconds(receipt, "job_completed"),
        "dispatch_to_started_s": timing.get("dispatch_to_started_s"),
        "first_step_after_dispatch_s": timing.get("first_step_after_dispatch_s"),
        "peak_dedicated_mb": vram.get("peak_dedicated_mb"),
        "cpu_before_pct": cpu["before_mean_pct"] if cpu["recorded"] else None,
        "cpu_during_pct": cpu["during_mean_pct"] if cpu["recorded"] else None,
    }


def is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


# ---------------------------------------------------------------------------------------------------- the judgement
def judge(jobs: list[dict], session: dict, budget_mb: float, cap_mb: float, roots: list[Path],
          reference: dict | None = None) -> tuple[list[tuple[str, bool, str]], dict]:
    """`jobs`: one dict per job that ran - id (a1..b2), gw ('cacheoff' or 'cacheon'), kind ('ltx' or 'h3') and receipt (the loaded
    receipt). `session`: core_pid, head, engine_bridge_dirty, new_seed and skipped ([{id, reason}]). `reference`: a receipt of an
    earlier streaming job of the LTX workload (the Z-205 baseline, the Z-094 pass) whose latents every seed-424242 job must reproduce."""
    checks: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append((name, bool(ok), detail))

    by_id = {j["id"]: j for j in jobs}
    digest = lambda j, s: ((j["receipt"].get("latents") or {}).get(s) or {}).get("sha256")  # noqa: E731
    fx = {j["id"]: facts(j["receipt"]) for j in jobs}

    # 1. the session's own record, and the plan's jobs
    head = str(session.get("head") or "")
    dirty = session.get("engine_bridge_dirty")
    check("the session records the commit and whether engine_bridge.py was modified (the plan's P0-1 record)",
          len(head) == 40 and all(c in "0123456789abcdef" for c in head) and isinstance(dirty, bool), f"head {head[:12] or None}, dirty flag {dirty!r}")
    check("engine_bridge.py was as committed when the gateway ran (the numbers belong to a commit)", dirty is False, f"dirty flag {dirty!r}")
    changed = session.get("code_changed_during")
    check("no file under backend/ or native/ changed on the tree while the session ran (a landing would move the code the numbers belong to)",
          isinstance(changed, list) and not changed, f"files changed between the session's start and its end: {changed!r}")
    skipped = {str(s.get("id")): str(s.get("reason") or "").strip() for s in (session.get("skipped") or [])}
    unknown = sorted(set(by_id) - set(PLAN))
    missing = sorted(set(PLAN) - set(by_id) - set(skipped))
    bad_skip = sorted(i for i, why in skipped.items() if i not in OPTIONAL or not why or i in by_id)
    mismatch = sorted(i for i in by_id if i in PLAN and (by_id[i]["gw"], by_id[i]["kind"]) != (PLAN[i]["gw"], PLAN[i]["kind"]))
    check("every job the plan names ran (only the H3 job may be skipped, and only with its reason, never one that also ran)",
          not unknown and not missing and not bad_skip and not mismatch,
          f"ran {sorted(by_id)}" + (f" | unknown {unknown}" if unknown else "") + (f" | missing {missing}" if missing else "")
          + (f" | skipped wrongly {bad_skip}" if bad_skip else "") + (f" | wrong gateway or kind {mismatch}" if mismatch else "")
          + (f" | skipped: {skipped}" if skipped else ""))

    # 2. each job completed on the hybrid route, on the one core, as one workload
    for j in jobs:
        r = j["receipt"]
        mode = result_of(r).get("execution_mode") or r.get("execution_mode")
        check(f"{j['id']}: completed on the hybrid route with the runner's own verdict PASS",
              r.get("outcome") == "job_completed" and r.get("verdict") == "PASS" and mode == "hybrid",
              f"outcome {r.get('outcome')!r}, verdict {r.get('verdict')!r}, execution_mode {mode!r}")
    pids = {(j["receipt"].get("core_vram") or {}).get("pid") for j in jobs}
    core_pid = session.get("core_pid")
    check("every job ran on the one core process" + (f" the session started (pid {core_pid})" if core_pid else ""),
          len(pids) == 1 and None not in pids and 0 not in pids and (core_pid is None or pids == {core_pid}),
          f"core pids in the receipts: {sorted(p for p in pids if p is not None)}")
    frozen = [by_id[i] for i in FROZEN if i in by_id]
    base = request_of(frozen[0]["receipt"]) if frozen else {}
    same = bool(base) and base.get("seed") == FROZEN_SEED and base.get("model_id") == LTX_MODEL and all(request_of(j["receipt"]) == base for j in frozen)
    a3 = by_id.get("a3")
    only_seed = (a3 is not None and bool(base) and {k: v for k, v in request_of(a3["receipt"]).items() if k != "seed"} == {k: v for k, v in base.items() if k != "seed"}
                 and request_of(a3["receipt"]).get("seed") not in (None, FROZEN_SEED)
                 and (session.get("new_seed") is None or request_of(a3["receipt"]).get("seed") == session.get("new_seed")))
    check("the LTX jobs are one workload: a1, a2, b1 and b2 are identical (the LTX model, seed 424242), and a3 differs from them in its seed only",
          same and only_seed, "" if same and only_seed else json.dumps({i: request_of(by_id[i]["receipt"]) for i in ("a1", "a3") if i in by_id}, default=str)[:420])
    check("every job sent the Studio's default negative prompt (the plan's workload)",
          bool(jobs) and all(request_of(j["receipt"]).get("negative_prompt") == STUDIO_NEGATIVE for j in jobs),
          ", ".join(sorted({repr(request_of(j['receipt']).get('negative_prompt')) for j in jobs})))
    check("no job names an adapter", not any((j["receipt"].get("request") or {}).get("loras") for j in jobs))
    if "a4" in by_id:
        q = request_of(by_id["a4"]["receipt"])
        check("a4 is the H3-FL2VA job (832x480, 22 frames), not an LTX one",
              "H3" in str(q.get("model_id")) and q.get("model_id") != LTX_MODEL and q.get("resolution") == "832x480" and q.get("frames") == 22,
              f"model {q.get('model_id')!r}, {q.get('resolution')!r}, {q.get('frames')!r} frames")

    # 3. the pre-stage was timed, and the flush said what it did
    for j in jobs:
        f, res = fx[j["id"]], result_of(j["receipt"])
        breakdown = res.get("prestage_breakdown") or {}
        phases = breakdown.get("phases_ms") or {}
        timed = (breakdown.get("schema") == SCHEMA and is_number(f["total_ms"]) and isinstance(phases, dict) and is_number(f["flush_ms"])
                 and is_number(f["core_connect_ms"]) and all(is_number(v) for v in phases.values())
                 and f["total_ms"] + 0.5 >= sum(v for v in phases.values() if is_number(v)))
        check(f"{j['id']}: the pre-stage was timed (schema, total, the flush phase, core_connect_ms; the total covers its phases)", timed,
              f"schema {breakdown.get('schema')!r}, total {f['total_ms']}, phases {phases}, core_connect_ms {f['core_connect_ms']}")
        fl = f["flush"]
        check(f"{j['id']}: the flush facts are in the result (policy, pipelines released, demoted and skipped)",
              fl["policy"] in ("full", "demote") and all(isinstance(fl[k], int) and not isinstance(fl[k], bool) for k in
                                                         ("pipelines_released", "pipelines_demoted", "pipelines_skipped")), f"{fl}")

    # 4. the cache did what its gateway was set to
    def consistent(f: dict) -> bool:
        encoded = is_number(f["encode_ms"]) and is_number(f["stage_write_ms"])
        ran_nothing = f["encode_ms"] is None and f["stage_write_ms"] is None and not f["encoder_load_ms"]
        return (f["hit"] is False and encoded) or (f["hit"] is True and ran_nothing)

    for j in jobs:
        f = fx[j["id"]]
        detail = f"hit {f['hit']!r}, encode {f['encode_ms']} ms, stage_write {f['stage_write_ms']} ms, encoder_load {f['encoder_load_ms']} ms"
        if j["gw"] == "cacheoff":
            check(f"{j['id']}: the text cache was off - this job encoded (hit false; the encode and stage_write phases timed)",
                  f["hit"] is False and consistent(f), detail)
        elif j["id"] == "b2":
            check("b2: the cache hit - no encoder ran (hit true; no encode phase, no stage_write phase, no encoder load)",
                  f["hit"] is True and consistent(f), detail)
        else:
            check(f"{j['id']}: the cache was on and the result says what happened (hit true or false, and the phases agree with it)",
                  f["hit"] in (True, False) and consistent(f), detail)

    # 5. the bank at the production default, every LTX job
    for j in jobs:
        if j["kind"] != "ltx":
            continue
        res = result_of(j["receipt"])
        asked, blocks, mb = res.get("resident_budget_mb"), res.get("blocks_resident"), res.get("vram_resident_blocks_mb")
        ok = (is_number(asked) and asked == budget_mb and isinstance(blocks, int) and not isinstance(blocks, bool) and blocks >= 1
              and is_number(mb) and 0 < mb <= budget_mb)
        check(f"{j['id']}: the bank ran at the production default ({budget_mb:g} MB), holding blocks within it", ok,
              f"resident_budget_mb {asked}, blocks_resident {blocks}, vram_resident_blocks_mb {mb}")

    # 6. the latents
    for stage in STAGES:
        values = {j["id"]: digest(j, stage) for j in frozen}
        ok = len(frozen) == len(FROZEN) and all(values.values()) and len(set(values.values())) == 1
        check(f"{stage}: a1, a2, b1 and b2 have byte-identical latents - a text-cache hit stages the bytes an encode makes", ok,
              ", ".join(f"{i} {str(v)[:12]}" for i, v in values.items()))
    if reference is not None:
        ref_req = {k: v for k, v in request_of(reference).items() if k != "negative_prompt"}
        job_req = {k: v for k, v in base.items() if k != "negative_prompt"}
        check("the reference receipt is a job of this workload (model, prompt, seed, steps, resolution, frames; the negative prompt aside: "
              "LTX distilled never reads one)", bool(job_req) and ref_req == job_req, "" if ref_req == job_req else json.dumps(ref_req, default=str)[:300])
        for stage in STAGES:
            want = ((reference.get("latents") or {}).get(stage) or {}).get("sha256")
            got = {digest(j, stage) for j in frozen}
            check(f"{stage}: the seed-424242 jobs' latents equal the reference job's ({str(want)[:12]}), an earlier session's job",
                  bool(want) and got == {want}, ", ".join(sorted(str(v)[:12] for v in got)))
    if a3 is not None:
        for stage in STAGES:
            mine, theirs = digest(a3, stage), {digest(j, stage) for j in frozen}
            check(f"{stage}: a3 (another seed) differs from the seed-424242 jobs - the seed reaches the model",
                  bool(mine) and len(theirs) == 1 and None not in theirs and mine not in theirs, f"a3 {str(mine)[:12]} | seed-424242 jobs {sorted(str(v)[:12] for v in theirs)}")

    def find_latent(receipt: dict, stage: str) -> Path | None:
        name = ((receipt.get("latents") or {}).get(stage) or {}).get("file")
        if not name:
            return None
        for root in roots:
            candidate = Path(name) if Path(name).is_absolute() else root / name
            if candidate.is_file():
                return candidate
        return None

    if a3 is not None:
        for stage in STAGES:
            what = f"a3's {stage} latent file is there, matches the digest its receipt names, is finite and not all zero"
            path = find_latent(a3["receipt"], stage)
            if path is None:
                check(what, False, f"no file {((a3['receipt'].get('latents') or {}).get(stage) or {}).get('file')!r}")
                continue
            try:
                values, _entry = read_tensor(path)
            except (OSError, ValueError, KeyError) as exc:
                check(what, False, f"{type(exc).__name__}: {exc}")
                continue
            stats = describe(values)
            actual = sha256_of(path)
            check(what, actual == digest(a3, stage) and stats["finite"] and not stats["all_zero"],
                  f"{stats['count']} values, {stats['nonfinite']} not finite, max |x| {stats['max_abs']:.4g}, file {actual[:12]}")

    # 7. the memory bar and the machine's load, every job
    for j in jobs:
        r = j["receipt"]
        v, cv, res = r.get("vram") or {}, r.get("core_vram") or {}, result_of(r)
        figures = [x for x in (v.get("peak_dedicated_mb"), cv.get("peak_dedicated_mb"), res.get("vram_dedicated_peak_mb")) if is_number(x)]
        spill = v.get("peak_shared_spill_mb")
        check(f"{j['id']}: the core's peak dedicated memory is under the {cap_mb:.0f} MB cap and the judged shared spill is 0.0",
              len(figures) >= 2 and max(figures) <= cap_mb and is_number(spill) and spill == 0.0,
              f"worker {v.get('peak_dedicated_mb')} | core (receipt) {cv.get('peak_dedicated_mb')} | core result {res.get('vram_dedicated_peak_mb')} MB | judged spill {spill} MB")
    for j in jobs:
        c = cpu_summary(j["receipt"])
        check(f"{j['id']}: the machine's CPU load was recorded (msg-031)", c["recorded"],
              (f"before dispatch {c['before_mean_pct']}% mean | during the job {c['during_mean_pct']}% mean / {c['during_max_pct']}% max")
              if c["recorded"] else f"not recorded: {c['error'] or 'no windows'}")

    report = {"jobs": [{"id": j["id"], "gateway": j["gw"], "kind": j["kind"], "what": PLAN.get(j["id"], {}).get("what"), "job_id": j["receipt"].get("job_id"),
                        "receipt": j["receipt"].get("_path"), **fx[j["id"]], "host_memory_before": j.get("host_memory_before"),
                        "latent_sha256": {st: digest(j, st) for st in STAGES}}
                       for j in jobs]}
    report["readings"] = readings(fx)
    return checks, report


def readings(fx: dict[str, dict]) -> dict:
    """What the plan reads off the table. Never judged: a no-go or an unmet expectation is a finding about Z-185, not a broken session."""
    a2 = fx.get("a2")
    load = a2["encoder_load_ms"] if a2 else None
    if a2 is None or a2["hit"] is not False or not is_number(load):
        gate = {"job": "a2", "encoder_load_ms": load, "threshold_ms": C2_GATE_MS, "verdict": "not measured",
                "why": "a2 is missing, was a cache hit, or its result carries no encoder_load_ms"}
    else:
        gate = {"job": "a2", "encoder_load_ms": load, "threshold_ms": C2_GATE_MS, "verdict": "GO C2" if load >= C2_GATE_MS else "NO-GO C2",
                "flush": a2["flush"], "total_ms": a2["total_ms"], "encode_ms": a2["encode_ms"]}
    b2 = fx.get("b2")
    total = b2["total_ms"] if b2 else None
    control = {"job": "b2", "total_ms": total, "threshold_ms": HIT_CONTROL_MS,
               "met": (b2 is not None and b2["hit"] is True and is_number(total) and total < HIT_CONTROL_MS)}
    misses = [i for i in PLAN if i in fx and fx[i]["hit"] is False]
    writes = {i: fx[i]["stage_write_ms"] for i in misses}
    saving = None
    if a2 and b2 and is_number(a2["total_ms"]) and is_number(b2["total_ms"]):
        saving = {"warm_miss_total_ms": a2["total_ms"], "warm_hit_total_ms": b2["total_ms"], "pre_stage_saved_ms": round(a2["total_ms"] - b2["total_ms"], 1)}
        if is_number(a2["cold_load_at_s"]) and is_number(b2["cold_load_at_s"]):
            saving["cold_load_at_s_miss"], saving["cold_load_at_s_hit"] = a2["cold_load_at_s"], b2["cold_load_at_s"]
            saving["stall_before_cold_load_saved_s"] = round(a2["cold_load_at_s"] - b2["cold_load_at_s"], 3)
    return {"c2_gate": gate, "hit_control": control, "warm_miss_against_warm_hit": saving,
            "stage_write_under_1s": {"limit_ms": STAGE_WRITE_LIMIT_MS, "per_miss_ms": writes,
                                     "met": bool(writes) and all(is_number(v) and v < STAGE_WRITE_LIMIT_MS for v in writes.values())},
            "negative_staged_in": [i for i in PLAN if i in fx and fx[i]["negative_staged"]],
            "encoder_slot_seen_in": [i for i in PLAN if i in fx and fx[i]["encoder_slot"]]}


def ram_cell(job: dict) -> str:
    """The host memory the session read just before the dispatch, GB: available / free / standby. '-' for a record from before the stamp."""
    m = job.get("host_memory_before")
    if not isinstance(m, dict) or not all(is_number(m.get(k)) for k in ("available_gb", "free_gb", "standby_gb")):
        return "-"
    return f"{m['available_gb']:g}/{m['free_gb']:g}/{m['standby_gb']:g}"


def table(report: dict) -> list[str]:
    def cell(v, width=9):
        return f"{'-':>{width}}" if v is None else (f"{v:>{width}.1f}" if isinstance(v, float) else f"{str(v):>{width}}")
    lines = [f"  {'job':3s} {'gw':8s} {'kind':4s} {'hit':>5s} {'prestage':>9s} {'encode':>9s} {'enc_load':>9s} {'stage_wr':>9s} {'flush':>9s} {'connect':>9s} "
             f"{'cold_load@':>10s} {'done@':>8s} {'cpu%':>11s} {'ram_gb':>14s}  flush facts"]
    for j in report["jobs"]:
        fl = j["flush"]
        cpu = "-" if j["cpu_before_pct"] is None else f"{j['cpu_before_pct']:g}/{j['cpu_during_pct']:g}"
        lines.append(f"  {j['id']:3s} {j['gateway']:8s} {j['kind']:4s} {str(j['hit']):>5s} {cell(j['total_ms'])} {cell(j['encode_ms'])} {cell(j['encoder_load_ms'])} "
                     f"{cell(j['stage_write_ms'])} {cell(j['flush_ms'])} {cell(j['core_connect_ms'])} {cell(j['cold_load_at_s'], 10)} {cell(j['job_completed_at_s'], 8)} {cpu:>11s} {ram_cell(j):>14s}  "
                     f"{fl['policy']} released {fl['pipelines_released']} demoted {fl['pipelines_demoted']} skipped {fl['pipelines_skipped']}"
                     f"{' | negative staged' if j['negative_staged'] else ''}{' | encoder_slot ' + json.dumps(j['encoder_slot']) if j['encoder_slot'] else ''}")
    lines.append("  (ms for the pre-stage columns; cold_load@ and done@ are seconds after the POST; connect is the pipe connect to the core; "
                 "cpu% is the machine's mean load before the dispatch / during the job; ram_gb is the host memory just before the dispatch: "
                 "available / free / standby, where available includes the standby file cache a cold bank fill reads the weights from. Read, never judged.)")
    return lines


def reading_lines(rd: dict) -> list[str]:
    g, c, s, w = rd["c2_gate"], rd["hit_control"], rd["warm_miss_against_warm_hit"], rd["stage_write_under_1s"]
    out = []
    if g["verdict"] == "not measured":
        out.append(f"  [GATE] C2 (HybridEncoderSlot): not measured - {g['why']}")
    else:
        out.append(f"  [GATE] C2 (HybridEncoderSlot): {g['verdict']} - a2's encoder_load_ms is {g['encoder_load_ms']} against the gate's {g['threshold_ms']:g} "
                   f"(a2: prestage {g['total_ms']} ms, encode {g['encode_ms']} ms, flush facts {g['flush']})")
    out.append(f"  [EXPECT] hit control: b2's whole pre-stage is {c['total_ms']} ms against under {c['threshold_ms']:g} - {'met' if c['met'] else 'NOT met'}")
    if s:
        out.append(f"  [READ] a warm miss against a warm hit: pre-stage {s['warm_miss_total_ms']} ms against {s['warm_hit_total_ms']} ms (saved {s['pre_stage_saved_ms']} ms)"
                   + (f"; the stall before cold_load {s['cold_load_at_s_miss']} s against {s['cold_load_at_s_hit']} s (saved {s['stall_before_cold_load_saved_s']} s)"
                      if "cold_load_at_s_miss" in s else ""))
    out.append(f"  [READ] stage_write under {w['limit_ms']:g} ms on the misses (C2's acceptance): {w['per_miss_ms']} - {'met' if w['met'] else 'NOT met'}")
    out.append(f"  [READ] negative text staged in: {rd['negative_staged_in'] or 'no job'} | encoder_slot in the result of: {rd['encoder_slot_seen_in'] or 'no job (C2 is not in the tree)'}")
    return out


# ---------------------------------------------------------------------------------------------------- the self-test
def _synthetic(root: Path, budget_mb: float = 10500.0) -> tuple[list[dict], dict, dict]:
    """Six jobs shaped like the runner's, real latent files for the LTX ones under root/outputs/jobs/, the session record and a reference receipt."""
    shapes = {"stage1": [2, 3, 2, 2], "stage2": [2, 3, 4, 4]}
    seeded = {424242: {"stage1": [0.1 * ((i % 7) - 3) for i in range(24)], "stage2": [0.05 * ((i % 5) - 2) for i in range(96)]},
              7: {"stage1": [0.07 * ((i % 9) - 4) for i in range(24)], "stage2": [0.03 * ((i % 11) - 5) for i in range(96)]}}
    miss = {"a1": (18200.0, 14800.0, 9200.0, 3100.0), "a2": (15500.0, 12500.0, 8600.0, 2900.0), "a3": (15300.0, 12400.0, 8500.0, 2800.0),
            "a4": (11200.0, 9000.0, 7000.0, 1500.0)}                                    # total, encode, encoder_load, stage_write
    jobs: list[dict] = []
    for index, (job_id, plan) in enumerate(PLAN.items()):
        ltx = plan["kind"] == "ltx"
        seed = 7 if job_id == "a3" else (FROZEN_SEED if ltx else 1234)
        hit = job_id in ("b1", "b2")
        if hit:
            total, phases, subs = (71.7 if job_id == "b1" else 70.1), {"flush_ms": 70.0}, {}
        else:
            total, encode, load, write = miss[job_id]
            phases, subs = {"encode_ms": encode, "flush_ms": 5.0, "stage_write_ms": write}, {"encoder_load_ms": load}
        request = {"model_id": LTX_MODEL if ltx else H3_MODEL, "prompt": "p", "negative_prompt": STUDIO_NEGATIVE, "steps": 8,
                   "resolution": "640x384" if ltx else "832x480", "seed": seed, "format": "h264", "frames": 17 if ltx else 22}
        latents = {}
        if ltx:
            for stage in STAGES:
                file = Path("outputs") / "jobs" / f"job_{job_id}" / f"latent_{stage}.safetensors"
                digest = _write_tensor(root / file, seeded[seed][stage], shapes[stage])
                latents[stage] = {"file": str(file), "sha256": digest, "bytes": (root / file).stat().st_size, "dtype": "F32", "shape": shapes[stage]}
        offs = 0.6 if hit else 19.8
        receipt = {"receipt": "zethus.generation-proof/v1", "job_id": f"job_{job_id}", "outcome": "job_completed", "verdict": "PASS",
                   "request": request, "execution_mode": "hybrid",
                   "result": {"execution_mode": "hybrid", "vram_dedicated_peak_mb": 13458.4,
                              **({"resident_budget_mb": int(budget_mb), "blocks_resident": 28, "vram_resident_blocks_mb": 10362.8} if ltx else {}),
                              "staging": {"dir": "d", "text_hidden_states": {"shape": [1024, 3840, 49], "bytes": 770707624, "sha256": "ab"},
                                          "text_cache": {"hit": hit, "key": "b98a3906cde3161f"}},
                              "staging_flush": {"policy": "demote", "pipelines_released": 0, "pipelines_demoted": 0, "pipelines_skipped": 0,
                                                "gc_collected": True, "cache_emptied": True},
                              "prestage_breakdown": {"schema": SCHEMA, "total_ms": total, "phases_ms": phases, "subshares_ms": subs, "core_connect_ms": 2.9}},
                   **({"latents": latents} if ltx else {}),
                   "timeline": [{"event": "job_started", "first_s": 0.1, "last_s": 0.1, "n": 1},
                                {"event": "step_progress", "status": "cold_load", "phase": "cold_load", "first_s": offs, "last_s": offs, "n": 1},
                                {"event": "step_progress", "status": "denoise", "phase": "denoise", "first_s": offs + 2.0, "last_s": offs + 14.0, "n": 12},
                                {"event": "job_completed", "first_s": offs + 22.0, "last_s": offs + 22.0, "n": 1}],
                   "timing": {"end_to_end_s": offs + 23.0, "dispatch_to_started_s": offs, "first_step_after_dispatch_s": offs + 3.0},
                   "vram": {"cap_mb": 20876.0, "peak_dedicated_mb": 3900.0, "peak_shared_spill_mb": 0.0, "peak_shared_process_mb": 0.0},
                   "core_vram": {"pid": 4242, "peak_dedicated_mb": 13458.4, "peak_shared_mb": 93.7},
                   "conditions": {"cpu_load": {"schema": "zethus.cpu_load/1", "windows": {
                       "before_dispatch": {"n": 5, "mean_pct": 4.0, "max_pct": 9.0}, "during_job": {"n": 20, "mean_pct": 11.0, "max_pct": 30.0}}}},
                   "_path": f"receipt_{job_id}.json"}
        jobs.append({"id": job_id, "gw": plan["gw"], "kind": plan["kind"], "seed": seed, "receipt": receipt,
                     "host_memory_before": {"available_gb": 34.6, "free_gb": 3.3, "standby_gb": 31.3, "modified_gb": 0.1}})
    session = {"core_pid": 4242, "head": "0123456789abcdef0123456789abcdef01234567", "engine_bridge_dirty": False, "new_seed": 7, "skipped": [],
               "code_changed_during": []}
    reference = copy.deepcopy(jobs[0]["receipt"])
    reference["request"]["negative_prompt"] = ""             # the Z-205 baseline sent none: the bytes must still agree
    return jobs, session, reference


def self_test() -> int:
    failures = 0
    (ROOT / "Temp").mkdir(exist_ok=True)                    # scratch never goes to the system drive (AGENTS.md rule 2)
    with tempfile.TemporaryDirectory(dir=str(ROOT / "Temp")) as tmp:
        root = Path(tmp)
        clean_jobs, clean_session, clean_reference = _synthetic(root)

        def run(what: str, expect_fail: str | None, mutate=None, session_mutate=None, ref_mutate=None, reference: bool = True) -> None:
            nonlocal failures
            jobs, session, ref = copy.deepcopy(clean_jobs), copy.deepcopy(clean_session), copy.deepcopy(clean_reference)
            if mutate:
                mutate({j["id"]: j for j in jobs}, jobs)
            if session_mutate:
                session_mutate(session)
            if ref_mutate:
                ref_mutate(ref)
            checks, _report = judge(jobs, session, 10500.0, DEFAULT_CAP_MB, [root], ref if reference else None)
            failed = [n for n, ok, _d in checks if not ok]
            good = (not failed) if expect_fail is None else any(expect_fail in n for n in failed)
            print(f"  [{'PASS' if good else 'FAIL'}] {what}" + ("" if good else f"  -- failed checks: {failed[:4]}"))
            failures += 0 if good else 1

        def res(by, i):
            return by[i]["receipt"]["result"]

        run("a clean session passes every check", None)
        run("a clean session passes without a reference receipt too", None, reference=False)

        # the cache did what its gateway was set to
        run("a gateway-A job that hit the cache although it was to be off is caught", "a2: the text cache was off",
            lambda by, jobs: res(by, "a2")["staging"]["text_cache"].update(hit=True))
        run("a gateway-A job that says it encoded but timed no encode phase is caught", "a1: the text cache was off",
            lambda by, jobs: res(by, "a1")["prestage_breakdown"]["phases_ms"].pop("encode_ms"))
        run("a hit control that missed is caught", "b2: the cache hit",
            lambda by, jobs: res(by, "b2")["staging"]["text_cache"].update(hit=False))
        run("a hit that still ran the encoder is caught", "b2: the cache hit",
            lambda by, jobs: res(by, "b2")["prestage_breakdown"]["phases_ms"].update(encode_ms=5000.0))
        run("a hit that still carries an encoder load share is caught", "b2: the cache hit",
            lambda by, jobs: res(by, "b2")["prestage_breakdown"]["subshares_ms"].update(encoder_load_ms=4000.0))
        run("a cache-on job whose hit flag is missing is caught", "b1: the cache was on",
            lambda by, jobs: res(by, "b1")["staging"]["text_cache"].pop("hit"))
        run("b1 as a miss that did encode is fine (the cache entry may be new)", None,
            lambda by, jobs: (res(by, "b1")["staging"]["text_cache"].update(hit=False),
                              res(by, "b1")["prestage_breakdown"].update(total_ms=15000.0, phases_ms={"encode_ms": 12000.0, "stage_write_ms": 2900.0, "flush_ms": 5.0},
                                                                         subshares_ms={"encoder_load_ms": 8000.0})))

        # the pre-stage timing and the flush facts
        run("a job with no prestage_breakdown is caught", "a3: the pre-stage was timed",
            lambda by, jobs: res(by, "a3").pop("prestage_breakdown"))
        run("a total smaller than the sum of its phases is caught", "a1: the pre-stage was timed",
            lambda by, jobs: res(by, "a1")["prestage_breakdown"].update(total_ms=100.0))
        run("a breakdown with no core_connect_ms is caught", "a2: the pre-stage was timed",
            lambda by, jobs: res(by, "a2")["prestage_breakdown"].pop("core_connect_ms"))
        run("a breakdown of another schema is caught", "a2: the pre-stage was timed",
            lambda by, jobs: res(by, "a2")["prestage_breakdown"].update(schema="zethus.prestage_breakdown/0"))
        run("a result without the flush facts is caught", "b1: the flush facts",
            lambda by, jobs: res(by, "b1").pop("staging_flush"))
        run("a flush with a policy that is neither full nor demote is caught", "a4: the flush facts",
            lambda by, jobs: res(by, "a4")["staging_flush"].update(policy="maybe"))

        # one core, one workload, the plan's jobs
        run("jobs on two different core processes are caught", "every job ran on the one core process",
            lambda by, jobs: by["b2"]["receipt"]["core_vram"].update(pid=777))
        run("jobs on a core other than the one the session started are caught", "every job ran on the one core process",
            session_mutate=lambda s: s.update(core_pid=999))
        run("an LTX job with another prompt is caught", "the LTX jobs are one workload",
            lambda by, jobs: by["a2"]["receipt"]["request"].update(prompt="another"))
        run("an a3 that kept the frozen seed is caught", "the LTX jobs are one workload",
            lambda by, jobs: by["a3"]["receipt"]["request"].update(seed=FROZEN_SEED))
        run("an a3 that differs in more than its seed is caught", "the LTX jobs are one workload",
            lambda by, jobs: by["a3"]["receipt"]["request"].update(steps=4))
        run("an a3 whose seed is not the one the session says it passed is caught", "the LTX jobs are one workload",
            lambda by, jobs: by["a3"]["receipt"]["request"].update(seed=8))
        run("an a3 that kept the frozen seed is caught even when the session never recorded the seed it meant", "the LTX jobs are one workload",
            lambda by, jobs: by["a3"]["receipt"]["request"].update(seed=FROZEN_SEED), lambda s: s.pop("new_seed"))
        run("a job that did not send the Studio's negative prompt is caught", "every job sent the Studio's default negative prompt",
            lambda by, jobs: by["b2"]["receipt"]["request"].update(negative_prompt=""))
        run("a job that names an adapter is caught", "no job names an adapter",
            lambda by, jobs: by["a1"]["receipt"]["request"].update(loras=[{"id": "x", "weight": 1.0}]))
        run("an a4 that is an LTX job is caught", "a4 is the H3-FL2VA job",
            lambda by, jobs: by["a4"]["receipt"]["request"].update(model_id=LTX_MODEL))
        run("an a4 at another size is caught", "a4 is the H3-FL2VA job",
            lambda by, jobs: by["a4"]["receipt"]["request"].update(resolution="640x384"))
        run("a job the runner itself failed is caught", "a2: completed on the hybrid route",
            lambda by, jobs: by["a2"]["receipt"].update(verdict="FAIL"))
        run("a job that fell back to the legacy route is caught", "b1: completed on the hybrid route",
            lambda by, jobs: (by["b1"]["receipt"].update(execution_mode="legacy"), res(by, "b1").update(execution_mode="legacy")))
        run("a missing job is caught", "every job the plan names ran",
            lambda by, jobs: jobs.remove(by["a3"]))
        run("an H3 job skipped without a reason is caught", "every job the plan names ran",
            lambda by, jobs: jobs.remove(by["a4"]), lambda s: s.update(skipped=[{"id": "a4", "reason": ""}]))
        run("an LTX job named as skipped is caught (only the H3 job may be)", "every job the plan names ran",
            lambda by, jobs: jobs.remove(by["a2"]), lambda s: s.update(skipped=[{"id": "a2", "reason": "no time"}]))
        run("a job that both ran and is named skipped is caught", "every job the plan names ran",
            session_mutate=lambda s: s.update(skipped=[{"id": "a4", "reason": "the checkpoint was absent"}]))
        run("a job run on the wrong gateway is caught", "every job the plan names ran",
            lambda by, jobs: by["b2"].update(gw="cacheoff"))
        run("an H3 job skipped with its reason still passes", None,
            lambda by, jobs: jobs.remove(by["a4"]), lambda s: s.update(skipped=[{"id": "a4", "reason": "the H3 route is not hybrid on this core"}]))

        # the session's own record
        run("an engine_bridge.py that was modified when the gateway ran is caught", "engine_bridge.py was as committed",
            session_mutate=lambda s: s.update(engine_bridge_dirty=True))
        run("a session that never recorded the commit is caught", "the session records the commit",
            session_mutate=lambda s: s.pop("head"))
        run("a session that never recorded the dirty flag is caught", "the session records the commit",
            session_mutate=lambda s: s.pop("engine_bridge_dirty"))
        run("code that changed on the tree while the session ran (a landing) is caught", "no file under backend/ or native/ changed",
            session_mutate=lambda s: s.update(code_changed_during=["backend/app/engine/engine_bridge.py"]))
        run("a session that never recorded what changed while it ran is caught", "no file under backend/ or native/ changed",
            session_mutate=lambda s: s.pop("code_changed_during"))

        # the bank at the production default
        run("an LTX job whose result says the budget was not applied is caught", "a1: the bank ran at the production default",
            lambda by, jobs: res(by, "a1").update(resident_budget_mb=0))
        run("an LTX job that held no resident block is caught", "b2: the bank ran at the production default",
            lambda by, jobs: res(by, "b2").update(blocks_resident=0))
        run("a bank that holds more than its budget is caught", "a3: the bank ran at the production default",
            lambda by, jobs: res(by, "a3").update(vram_resident_blocks_mb=11000.0))
        run("a bank at a budget other than the production default is caught", "a2: the bank ran at the production default",
            lambda by, jobs: res(by, "a2").update(resident_budget_mb=4000))

        # the latents
        def digest_of(by, i, stage, value):
            by[i]["receipt"]["latents"][stage]["sha256"] = value
        run("a cache hit whose latents differ from the encoded jobs' is caught", "stage2: a1, a2, b1 and b2 have byte-identical latents",
            lambda by, jobs: digest_of(by, "b2", "stage2", "0" * 64))
        run("jobs that agree with each other but not with the reference job's bytes are caught", "equal the reference job's",
            ref_mutate=lambda ref: ref["latents"]["stage1"].update(sha256="0" * 64))
        run("a reference receipt of another workload is caught, not compared", "the reference receipt is a job of this workload",
            ref_mutate=lambda ref: ref["request"].update(seed=7))
        run("an a3 whose latents equal the frozen jobs' (the seed never arrived) is caught", "a3 (another seed) differs",
            lambda by, jobs: [digest_of(by, "a3", st, by["a1"]["receipt"]["latents"][st]["sha256"]) for st in STAGES])

        def m_a3_missing(by, jobs):
            for st in STAGES:
                (root / by["a3"]["receipt"]["latents"][st]["file"]).unlink(missing_ok=True)
        run("an a3 latent file that is not on disk is caught", "a3's stage1 latent file is there", m_a3_missing)
        # the files are shared between the copies, so a mutation that edits one rewrites it and a later run must start from the same bytes
        _jobs0, _s0, _r0 = _synthetic(root)

        def m_a3_nan(by, jobs):                                  # one value in 24: describe() calls an all-NaN tensor all-zero, which would hide the finite test
            by["a3"]["receipt"]["latents"]["stage1"]["sha256"] = _write_tensor(root / by["a3"]["receipt"]["latents"]["stage1"]["file"],
                                                                                [float("nan")] + [0.5] * 23, [2, 3, 2, 2])
        run("an a3 latent file with a value that is not finite is caught", "a3's stage1 latent file is there", m_a3_nan)
        _jobs0, _s0, _r0 = _synthetic(root)

        # the memory bar and the load
        run("a judged spill above zero is caught", "a4: the core's peak dedicated memory",
            lambda by, jobs: by["a4"]["receipt"]["vram"].update(peak_shared_spill_mb=12.5))
        run("a core peak above the cap is caught", "b1: the core's peak dedicated memory",
            lambda by, jobs: by["b1"]["receipt"]["core_vram"].update(peak_dedicated_mb=22000.0))
        run("a missing CPU stamp is caught", "a4: the machine's CPU load was recorded",
            lambda by, jobs: by["a4"]["receipt"]["conditions"].update(cpu_load={"schema": "zethus.cpu_load/1", "error": "the sampler did not start"}))

        # the readings
        facts_clean = {j["id"]: facts(j["receipt"]) for j in clean_jobs}
        rd = readings(facts_clean)

        def verdict(what: str, good: bool, detail: str = "") -> None:
            nonlocal failures
            print(f"  [{'PASS' if good else 'FAIL'}] {what}" + ("" if good else f"  -- {detail}"))
            failures += 0 if good else 1

        verdict("the C2 gate reads GO at an encoder load of 8,600 ms on a2 (the clean set)", rd["c2_gate"]["verdict"] == "GO C2", f"{rd['c2_gate']}")
        low = copy.deepcopy(facts_clean)
        low["a2"]["encoder_load_ms"] = 1200.0
        verdict("the C2 gate reads NO-GO at 1,200 ms", readings(low)["c2_gate"]["verdict"] == "NO-GO C2")
        edge = copy.deepcopy(facts_clean)
        edge["a2"]["encoder_load_ms"] = C2_GATE_MS
        verdict("the C2 gate reads GO at exactly 8,000 ms (the plan says at least)", readings(edge)["c2_gate"]["verdict"] == "GO C2")
        none = copy.deepcopy(facts_clean)
        none["a2"]["encoder_load_ms"] = None
        verdict("the C2 gate is 'not measured' when a2 carries no encoder load", readings(none)["c2_gate"]["verdict"] == "not measured")
        hit = copy.deepcopy(facts_clean)
        hit["a2"]["hit"] = True
        verdict("the C2 gate is 'not measured' when a2 was a cache hit", readings(hit)["c2_gate"]["verdict"] == "not measured")
        verdict("the hit control is met at 70 ms and says so", rd["hit_control"]["met"] is True, f"{rd['hit_control']}")
        slow = copy.deepcopy(facts_clean)
        slow["b2"]["total_ms"] = 350.0
        verdict("the hit control is not met at 350 ms", readings(slow)["hit_control"]["met"] is False)
        edge_hit = copy.deepcopy(facts_clean)
        edge_hit["b2"]["total_ms"] = HIT_CONTROL_MS
        verdict("the hit control is not met at exactly 200 ms (the plan says under)", readings(edge_hit)["hit_control"]["met"] is False)
        miss = copy.deepcopy(facts_clean)
        miss["b2"]["hit"] = False
        verdict("the hit control is not met when b2 was a miss, however fast", readings(miss)["hit_control"]["met"] is False)
        verdict("stage_write over a second on the misses is reported as not met", rd["stage_write_under_1s"]["met"] is False,
                f"{rd['stage_write_under_1s']}")
        verdict("the warm miss against the warm hit reads off a2 and b2",
                rd["warm_miss_against_warm_hit"]["pre_stage_saved_ms"] == round(15500.0 - 70.1, 1)
                and rd["warm_miss_against_warm_hit"]["stall_before_cold_load_saved_s"] == round(19.8 - 0.6, 3), f"{rd['warm_miss_against_warm_hit']}")
        slot = copy.deepcopy(facts_clean)
        slot["a3"]["encoder_slot"] = {"hit": True}
        verdict("an encoder_slot in a result is noticed (C2 in the tree)", readings(slot)["encoder_slot_seen_in"] == ["a3"])

        # the command, end to end, over a session folder
        def write_session(folder: Path, jobs: list[dict], session: dict) -> Path:
            folder.mkdir(parents=True, exist_ok=True)
            legs = []
            for j in jobs:
                receipt = {k: v for k, v in copy.deepcopy(j["receipt"]).items() if k != "_path"}
                rpath = root / "outputs" / "receipts" / f"{folder.name}_{j['id']}_pass.json"
                rpath.parent.mkdir(parents=True, exist_ok=True)
                rpath.write_text(json.dumps(receipt), encoding="utf-8")
                legs.append({"id": j["id"], "gw": j["gw"], "kind": j["kind"], "seed": j["seed"], "tag": f"t_{j['id']}", "receipt": str(rpath),
                             "runlog": str(folder / f"run_{j['id']}.log"), "exit": 0,
                             **({"host_memory_before": j["host_memory_before"]} if j.get("host_memory_before") else {})})
            (folder / "legs.json").write_text(json.dumps({"tag": "t", "budget_mb": 10500, **session, "legs": legs}), encoding="utf-8-sig")
            return folder

        def run_command(what: str, expect_exit: int, folder: Path, expect_text: str = "", extra: list[str] | None = None) -> None:
            nonlocal failures
            proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--legs", str(folder / "legs.json"), "--no-receipt", "--root", str(root)]
                                  + (extra or []), capture_output=True, text=True, timeout=120)
            good = proc.returncode == expect_exit and expect_text in proc.stdout
            print(f"  [{'PASS' if good else 'FAIL'}] {what}" + ("" if good else f"  -- exit {proc.returncode}: {(proc.stdout + proc.stderr)[-500:]}"))
            failures += 0 if good else 1

        ok_dir = write_session(root / "session_ok", clean_jobs, clean_session)
        run_command("the command reads a session folder (legs.json, receipts), prints the table and the gate, and passes it", 0, ok_dir, "[GATE] C2")
        run_command("the command passes the clean session", 0, ok_dir, "[VERDICT: PASS]")
        run_command("the table carries the host memory the session read before each job (available/free/standby)", 0, ok_dir, "34.6/3.3/31.3")
        unstamped = copy.deepcopy(clean_jobs)
        for j in unstamped:
            j.pop("host_memory_before", None)
        run_command("a session record from before the host-memory stamp still passes (the reading is never judged)", 0,
                    write_session(root / "session_unstamped", unstamped, clean_session), "[VERDICT: PASS]")
        _c, stamped_report = judge(copy.deepcopy(clean_jobs), copy.deepcopy(clean_session), 10500.0, DEFAULT_CAP_MB, [root], copy.deepcopy(clean_reference))
        _c, bare_report = judge(copy.deepcopy(unstamped), copy.deepcopy(clean_session), 10500.0, DEFAULT_CAP_MB, [root], copy.deepcopy(clean_reference))
        verdict("the ram column reads available/free/standby, and a dash for a job without the stamp or with half of it",
                ram_cell({"host_memory_before": {"available_gb": 34.6, "free_gb": 3.3, "standby_gb": 31.3}}) == "34.6/3.3/31.3" and ram_cell({}) == "-"
                and ram_cell({"host_memory_before": {"available_gb": 1.0}}) == "-" and all(ram_cell(r) == "34.6/3.3/31.3" for r in stamped_report["jobs"])
                and all(ram_cell(r) == "-" for r in bare_report["jobs"]), f"{[ram_cell(r) for r in stamped_report['jobs']]} | {[ram_cell(r) for r in bare_report['jobs']]}")
        verdict("the table names the ram_gb column and says in its footnote that it is read, never judged",
                "ram_gb" in table(stamped_report)[0] and "never judged" in table(stamped_report)[-1])
        bad = copy.deepcopy(clean_jobs)
        bad[1]["receipt"]["result"]["staging"]["text_cache"]["hit"] = True
        run_command("the command fails a session whose gateway-A job hit the cache", 1, write_session(root / "session_hit", bad, clean_session), "[VERDICT: FAIL]")
        missing = write_session(root / "session_missing", clean_jobs, clean_session)
        doc = json.loads((missing / "legs.json").read_text(encoding="utf-8-sig"))
        doc["legs"][2]["receipt"] = ""                          # the runner never printed its receipt line
        (missing / "legs.json").write_text(json.dumps(doc), encoding="utf-8")
        run_command("the command fails, naming the job, when a runner left no receipt", 1, missing, "no receipt")
        ref_file = root / "reference_receipt.json"
        ref_doc = {k: v for k, v in copy.deepcopy(clean_reference).items() if k != "_path"}
        ref_file.write_text(json.dumps(ref_doc), encoding="utf-8")
        run_command("the command compares the seed-424242 jobs' latents with a reference receipt's and passes when they are the same bytes", 0, ok_dir,
                    "equal the reference job's", ["--reference", str(ref_file)])
        ref_doc["latents"]["stage2"]["sha256"] = "f" * 64
        ref_file.write_text(json.dumps(ref_doc), encoding="utf-8")
        run_command("the command fails a session whose latents are not the reference's", 1, ok_dir, "[VERDICT: FAIL]", ["--reference", str(ref_file)])
        landed = root / "where_the_receipt_goes"
        proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--legs", str(ok_dir / "legs.json"), "--root", str(root), "--receipts-dir", str(landed)],
                              capture_output=True, text=True, timeout=120)
        written = sorted(landed.glob("*_z185_prestage_check_pass.json")) if landed.is_dir() else []
        good = proc.returncode == 0 and len(written) == 1 and json.loads(written[0].read_text(encoding="utf-8")).get("verdict") == "PASS"
        if good:
            doc = json.loads(written[0].read_text(encoding="utf-8"))
            good = doc.get("schema") == "zethus.prestage-check/1" and doc["readings"]["c2_gate"]["verdict"] == "GO C2" and len(doc["jobs"]) == 6
        print(f"  [{'PASS' if good else 'FAIL'}] the check's own receipt lands in --receipts-dir, named for its verdict, with the table and the readings"
              + ("" if good else f"  -- {proc.stdout[-300:]}"))
        failures += 0 if good else 1

        # the session script's own plan, from its -DryRun (no lease, no process, no file): the command lines, held to the plan this checker judges
        shell = shutil.which("pwsh") or shutil.which("powershell")

        def dry_run(extra: list[str], env: dict | None = None, run_root: Path | None = None) -> tuple[int, str]:
            proc = subprocess.run([shell, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(HERE / "prestage_session.ps1"),
                                   "-Tag", "dryrun_selftest", "-DryRun"] + extra
                  + (["-RunRoot", str(run_root)] if run_root is not None else []),
                   capture_output=True, text=True, timeout=180, cwd=str(ROOT),
                                  env={**os.environ, **(env or {})})
            return proc.returncode, proc.stdout

        if shell is None:
            print("  [SKIP] the session script's -DryRun plan (no PowerShell on this machine)")
        else:
            code, out = dry_run([])
            current, header, seen, left_out, budget_read = None, {}, {}, {}, None
            for line in out.splitlines():
                m = re.match(r"^gateway [AB] \((\w+)\): (.*)$", line)
                if m:
                    current, header[m.group(1)] = m.group(1), m.group(2)
                    continue
                m = re.match(r"^job (\w+) \[(\w+), seed (\d+)\]: python (.*)$", line)
                if m:
                    seen[m.group(1)] = {"gw": current, "kind": m.group(2), "seed": int(m.group(3)), "args": m.group(4)}
                    continue
                m = re.match(r"^job (\w+) \[(\w+)\]: skipped - (.*)$", line)
                if m:
                    left_out[m.group(1)] = m.group(3)
                    continue
                m = re.match(r"^production default budget: (\d+) MB$", line)
                if m:
                    budget_read = int(m.group(1))
            verdict("-DryRun exits 0 and names every job of the plan, the H3 one either run or left out with its reason",
                    code == 0 and set(seen) | set(left_out) == set(PLAN) and set(left_out) <= OPTIONAL and not (set(seen) & set(left_out)),
                    f"exit {code}, ran {sorted(seen)}, left out {left_out}, output {out[-300:]!r}")
            verdict("-DryRun puts every job under the gateway the plan names, of the kind the plan names",
                    bool(seen) and all(seen[i]["gw"] == PLAN[i]["gw"] and seen[i]["kind"] == PLAN[i]["kind"] for i in seen), f"{ {i: (v['gw'], v['kind']) for i, v in seen.items()} }")
            verdict("-DryRun runs gateway A with the text cache off and gateway B with it on, the bank budget pinned to the flat default in both (Z-330: unset is the rule's figure per job)",
                    budget_read is not None and header.get("cacheoff", "").startswith("ZETHUS_TEXT_CACHE=off") and f"ZETHUS_NATIVE_RESIDENT_BUDGET_MB={budget_read}" in header.get("cacheoff", "")
                    and "ZETHUS_TEXT_CACHE unset" in header.get("cacheon", "") and f"ZETHUS_NATIVE_RESIDENT_BUDGET_MB={budget_read}" in header.get("cacheon", ""), f"{header}")
            verdict("-DryRun seeds a1, a2, b1 and b2 with the frozen 424242 and a3 with another",
                    all(seen.get(i, {}).get("seed") == FROZEN_SEED and f"--seed {FROZEN_SEED}" in seen[i]["args"] for i in FROZEN)
                    and seen.get("a3", {}).get("seed") not in (None, FROZEN_SEED) and f"--seed {seen['a3']['seed']} " in seen["a3"]["args"] + " ",
                    f"{ {i: v['seed'] for i, v in seen.items()} }")
            verdict("-DryRun's every command line carries the Studio's negative prompt, the hybrid expectation and 8 steps",
                    bool(seen) and all(f"--negative {STUDIO_NEGATIVE} --" in v["args"] and "--expect-engine hybrid" in v["args"] and "--steps 8 " in v["args"] for v in seen.values()))
            verdict("-DryRun's LTX lines run the LTX model at 640x384 and 17 frames, the H3 line (when it runs) the H3 model at 832x480 and 22",
                    bool(seen) and all((f"--model {LTX_MODEL} " in v["args"] and "--resolution 640x384 --frames 17 " in v["args"]) if v["kind"] == "ltx"
                                       else (f"--model {H3_MODEL} " in v["args"] and "--resolution 832x480 --frames 22 " in v["args"]) for v in seen.values()))
            config_budget = subprocess.run([sys.executable, "-c", "from app import config; print(config.NATIVE_RESIDENT_BUDGET_MB)"], capture_output=True, text=True,
                                           cwd=str(ROOT), env={**os.environ, "PYTHONPATH": str(ROOT / "backend")}, timeout=60)
            try:
                expected_budget = int(float(config_budget.stdout.strip()))
            except ValueError:
                expected_budget = None
            verdict("-DryRun reads the production default budget from backend/app/config.py", expected_budget is not None and budget_read == expected_budget,
                    f"dry run read {budget_read}, config says {config_budget.stdout.strip()!r} {config_budget.stderr[-200:]}")
            code2, out2 = dry_run(["-SkipH3"])
            verdict("-DryRun -SkipH3 leaves a4 out with its reason and keeps the five LTX jobs",
                    code2 == 0 and "job a4 [h3]: skipped - -SkipH3 was passed" in out2 and "[h3, seed" not in out2 and out2.count("[ltx, seed") == 5, f"exit {code2}, {out2[-300:]!r}")
            code3, out3 = dry_run([], {"ZETHUS_NATIVE_RESIDENT_BUDGET_MB": "4000", "ZETHUS_TEXT_CACHE": "off"})
            verdict("-DryRun clears a stale export of either switch: gateway B still starts with the cache on and the flat default budget pinned (not the stale 4000)",
                    code3 == 0 and "ZETHUS_NATIVE_RESIDENT_BUDGET_MB=4000" not in out3 and expected_budget is not None
                    and f"production default budget: {expected_budget} MB" in out3 and f"ZETHUS_NATIVE_RESIDENT_BUDGET_MB={expected_budget}" in out3
                    and re.search(r"gateway B \(cacheon\): ZETHUS_TEXT_CACHE unset", out3) is not None, f"exit {code3}, {out3[:600]!r}")
            wrote = (ROOT / "Temp" / "gateway_session" / "dryrun_selftest").exists()
            verdict("-DryRun writes no file (no session folder appears)", not wrote)

        # the session's own script: it parses, and the parse check itself is not a rubber stamp
        slip = root / "slip.ps1"
        slip.write_text("param([string]$Tag)\nif ($Tag -eq 'x' {\n  Write-Host 'unclosed'\n}\n", encoding="utf-8")
        found = ps_parse_errors(slip)
        if found is None:
            print("  [SKIP] the session's PowerShell script parses (no PowerShell on this machine)")
        else:
            good = bool(found)
            print(f"  [{'PASS' if good else 'FAIL'}] a script with a syntax slip is caught by the parse check")
            failures += 0 if good else 1
            errors = ps_parse_errors(Path(__file__).resolve().parent / "prestage_session.ps1")
            good = errors == []
            print(f"  [{'PASS' if good else 'FAIL'}] prestage_session.ps1 parses under PowerShell's own parser" + ("" if good else f"  -- {errors[:3]}"))
            failures += 0 if good else 1
        # a switch the body reads but the param block never declares lands in $args and is ignored without a word (-AllowStaleCore, Z-218, Z-237);
        # one that is declared and never read does nothing: both are caught from the text, with no PowerShell and no machine state
        text = (HERE / "prestage_session.ps1").read_text(encoding="utf-8")
        block = re.search(r"(?s)\nparam\((.*?)\n\)\r?\n", text)
        declared = set(re.findall(r"\[switch\]\s*\$(\w+)", block.group(1))) if block else set()
        body = text[block.end():] if block else ""
        used = set(re.findall(r"\$((?:Skip|Allow|Ignore|Dry|Preflight|Force|No)[A-Z]\w*)", body))
        verdict("every switch the script's body reads is declared in its param block, and every declared switch is read",
                bool(block) and bool(declared) and used == declared and all(re.search(rf"\${n}\b", body) for n in declared),
                f"declared {sorted(declared)}, read {sorted(used)}")
        # the host-memory stamp: read before each runner starts, written into the leg under the name the judge reads
        verdict("the session reads the host memory before each job's runner and records it in the leg as host_memory_before",
                "$memBefore = Get-HostMemory" in text and "host_memory_before = $memBefore" in text
                and 0 <= text.find("$memBefore = Get-HostMemory") < text.find("$legExit = Invoke-Runner"))
        func = re.search(r"(?s)function Get-HostMemory \{.*?\r?\n\}\r?\n", text)
        if shell is None or not func:
            verdict("Get-HostMemory is in the script", bool(func), "not found")
        else:
            proc = subprocess.run([shell, "-NoProfile", "-NonInteractive", "-Command", func.group(0) + "\nGet-HostMemory | ConvertTo-Json -Compress"],
                                  capture_output=True, text=True, timeout=120)
            try:
                got = json.loads(proc.stdout)
            except ValueError:
                got = {}
            keys = ("available_gb", "free_gb", "standby_gb", "modified_gb")
            verdict("Get-HostMemory reads available, free, standby and modified GB from the machine's counters (available covers free and standby)",
                    all(is_number(got.get(k)) and got[k] >= 0 for k in keys) and abs(got.get("available_gb", 0) - got.get("free_gb", 1) - got.get("standby_gb", 1)) <= 0.3,
                    f"exit {proc.returncode}: {proc.stdout[-200:]!r} {proc.stderr[-200:]!r}")
    # Z-312's kind: the config pin, three cases, in this file's own verdict() shape. They run in
    # --self-test, which is where the gate looks - a pin reachable only from main() reads green
    # until a window (Cursor's read of the placement pin, 02:26).
    with tempfile.TemporaryDirectory(dir=str(ROOT / "Temp")) as _ptmp:
        verdict("Z-312 pin: the config's default and DEFAULT_BUDGET_MB agree today",
                not pin_config_budget(), str(pin_config_budget()))
        _other = int(DEFAULT_BUDGET_MB) + 1000      # derived: still a mutant if the default moves
        _flipped = Path(_ptmp) / "config.py"
        _flipped.write_text(
            'NATIVE_RESIDENT_BUDGET_MB = min(max(0, int(os.environ.get("ZETHUS_NATIVE_RESIDENT_BUDGET_MB",'
            f' "{_other}"))), 0xFFFFFFFF)\n', encoding="utf-8")
        _moved = pin_config_budget((_flipped,))
        verdict(f"Z-312 pin: a changed default ({_other}) is named as drift",
                bool(_moved) and str(_other) in _moved[0], str(_moved))
        _gone = pin_config_budget((Path(_ptmp) / "absent.py",))
        verdict("Z-312 pin: an unreadable config is refused, and says so",
                bool(_gone) and "no readable source" in _gone[0], str(_gone))

    # Z-331: the check must test the tree it runs in. A temp directory is enough to prove the
    # MECHANISM, because -RunRoot is what the script reports about: with it, the dry run names the
    # tree under test (and refuses for that tree's reasons); without it, it names whichever tree the
    # script defaults to. That is exactly the defect - a gate reading another tree's config - and
    # the second case is the mutant that restores the old default.
    import tempfile as _tf
    with _tf.TemporaryDirectory(dir=str(ROOT / "Temp")) as _tree:
        _tree_path = Path(_tree).resolve()
        _code, _out = dry_run([], run_root=_tree_path)
        verdict("Z-331: -RunRoot makes the dry run report on the tree under test",
                str(_tree_path) in _out, f"exit {_code}; first lines: {_out.splitlines()[:3]}")
        _code_old, _out_old = dry_run([])
        verdict("MUTANT: without -RunRoot the same run reports on another tree, so the case above discriminates",
                str(_tree_path) not in _out_old, f"first lines: {_out_old.splitlines()[:3]}")

    print(f"self-test: {'all caught' if not failures else str(failures) + ' did not behave'}")
    return 1 if failures else 0


# ---------------------------------------------------------------------------------------------------- the command
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--legs", type=Path, help="legs.json written by prestage_session.ps1: the core's pid, the commit, the dirty flag, the skipped jobs and, "
                                              "for every job, its id, gateway, kind, receipt and run log")
    ap.add_argument("--budget-mb", type=float, default=DEFAULT_BUDGET_MB, help="the resident budget the gateway's default sends (default %(default)s)")
    ap.add_argument("--cap-mb", type=float, default=DEFAULT_CAP_MB, help="the dedicated-memory cap (default %(default)s)")
    ap.add_argument("--reference", type=Path, help="a receipt of an earlier job of the LTX workload (Z-205 baseline, Z-094 pass): the seed-424242 jobs' latent digests must equal its")
    ap.add_argument("--root", type=Path, action="append", default=[], help="a directory the receipts' relative latent paths resolve under")
    ap.add_argument("--receipts-dir", type=Path, help="where the check's own receipt goes (default: outputs/receipts of the tree this file is in)")
    ap.add_argument("--no-receipt", action="store_true", help="do not write outputs/receipts/<stamp>_z185_prestage_check_<verdict>.json")
    ap.add_argument("--self-test", action="store_true", help="synthetic receipts: the clean set passes, each fault is caught")
    args = ap.parse_args()

    # Z-312's kind: the fallback below is only about THIS product if it still matches the config
    drift = pin_config_budget()
    if drift:
        print("this check's hand-run budget has drifted from the config's (Z-312):", file=sys.stderr)
        for line in drift:
            print(f"  - {line}", file=sys.stderr)
        print("refusing: a hand-run judged against a stale budget names nothing when it disagrees", file=sys.stderr)
        return 4
    if args.self_test:
        return self_test()
    if not args.legs:
        ap.error("--legs is needed (or --self-test)")
    doc = load_json(args.legs)
    if not isinstance(doc, dict) or not isinstance(doc.get("legs"), list):
        print("[FAIL] legs.json is not a session record (an object with a legs list)")
        return 1
    jobs = []
    for leg in doc["legs"]:
        receipt_path = Path(str(leg.get("receipt") or ""))
        if not receipt_path.is_file():
            print(f"[FAIL] {leg.get('id')}: no receipt ({leg.get('receipt')!r}); the runner exited {leg.get('exit')}")
            return 1
        receipt = load_json(receipt_path)
        receipt["_path"] = str(receipt_path)
        jobs.append({"id": leg["id"], "gw": leg["gw"], "kind": leg["kind"], "seed": leg.get("seed"), "receipt": receipt,
                     "host_memory_before": leg.get("host_memory_before")})
    budget = float(doc.get("budget_mb") or args.budget_mb)
    session = {k: doc.get(k) for k in ("core_pid", "head", "engine_bridge_dirty", "new_seed", "skipped", "code_changed_during")}
    roots = list(args.root) + [ROOT] + [Path(j["receipt"]["_path"]).resolve().parents[2] for j in jobs]
    reference = load_json(args.reference) if args.reference else None
    checks, report = judge(jobs, session, budget, args.cap_mb, roots, reference)
    print()
    for name, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))
    print()
    for line in table(report):
        print(line)
    print()
    for line in reading_lines(report["readings"]):
        print(line)
    ok = all(ok for _n, ok, _d in checks)
    report.update({"schema": "zethus.prestage-check/1", "created": datetime.now().isoformat(timespec="seconds"), "cap_mb": args.cap_mb, "budget_mb": budget,
                   "session": {**session, "tag": doc.get("tag")}, "reference": str(args.reference) if args.reference else None,
                   "checks": [{"name": n, "ok": o, "detail": d} for n, o, d in checks], "verdict": "PASS" if ok else "FAIL"})
    if not args.no_receipt:
        out = args.receipts_dir or ROOT / "outputs" / "receipts"
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"{datetime.now():%Y%m%d-%H%M%S}_z185_prestage_check_{report['verdict'].lower()}.json"
        path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        print(f"  receipt: {path}")
    print(f"[VERDICT: {report['verdict']}]")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

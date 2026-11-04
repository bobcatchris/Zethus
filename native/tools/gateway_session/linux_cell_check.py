#!/usr/bin/env python3
"""CPU-only: the record of a Linux / NVIDIA cell's first gateway session, held to what the qualification claim for that cell has to say.

linux_cell_session.py ran the plan of tools/baselines/ltx25_distilled_sm120.json through the product's own gateway, its Python worker's text
pre-stage and the CUDA core, on one card; this file reads what it recorded (legs.json, the core's own log beside it, the files the jobs left on
disk) and decides whether that record is the proof the claim names. It does not promote the family and does not edit the route table or the claim:
that is the owner's edit after the receipt passes. It prints the readings (never judged) after the verdict.

The plan (c1 .. c5, the baseline's): a cold completion (the worker's text pre-stage encodes), a text-cache hit, the long workload (the largest
clip the route claims), a cancel at denoise step 3, a completion after the cancel.

Judged (a red makes the session FAIL; each is a way the claim would not be what it says):

    1. provenance: the record names the commit, the tracked tree under backend/, native/ and tools/ was clean before and after and the commit did
       not move, the core binary says it was built from clean sources at that commit, and the core's own core_ready line agrees (cuda backend)
    2. the route and the claim: the gateway read either the repository's own table and claims (--use-repo-tables) or a session copy that differs
       from them in the one entry and the one claim under test and in nothing else; the repository's table did not change while the session ran
       (and, for a session on the repository's own tables, is still the file the session ran under, and its entry for the cell sets the baseline's
       stage-2 ceiling and takes no adapters); the core loaded a claim for this family at or above the route's minimum for the CUDA backend
    3. the plan ran: exactly the baseline's plan (the whole of it), each job the baseline's frozen request for its workload, accepted, ended as
       planned, one core process for all of them, the core and the gateway both alive at the end, no recorded error, no process of the session left
       after the teardown
    4. the hybrid route on the CUDA core: every completion ran on the zethus core for this family (execution_mode hybrid, backend cuda / nvidia /
       device), the text encoder in the worker and every other component native, stamped at or above the minimum, the clip the baseline's geometry,
       codec and audio, its file the size the result says; the cell the gateway's own function derives from the worker's hardware report is this cell (linux+sm120+single) and a core stayed connected
    5. the worker's own text pre-stage: c1 missed the text cache and timed a real encode, c2 hit the entry c1 made, the staged states are finite and
       the same bytes in every job of the prompt, the job's staging directory is gone, and (against the reference) they are the bytes the direct
       drive was given
    6. the results: every completion of a workload left byte-identical stage latents and a byte-identical clip (before and after the cancel), the
       files are on disk, match their digests, are F32, finite and not all zero, and are the direct-drive reference's bytes for that workload
    7. the memory bar: every job's own peak (the core's counted peak) under the card's cap, the board's rise inside the cap, no violation event and no
       failed job, the worker's shared limit 0.0, the plugin free of calls that put a device buffer in host memory, and the card back at its
       starting level after the session. (Shared GPU memory is a Windows notion: this platform has no counter for it, the events say so, and this file
       says so; a pass here is not memory_verified.)
    8. the cancel: c4 ended cancelled on the requested step with no clip, the gateway's own figure and the core's own figure (its log's
       flag_to_returned) both inside the bound, the core freed memory, and the next job (c5) started from a card that had given it back
    9. the core's own log: for every job the GENERATE line, an exit line and a device-memory timeline (counted, ordered, spanning the phases)
   10. the record's own health: the schema, the lease, a zero exit, no timeout, both process groups torn down, the references read

Read, not judged: per job the wall, cold load, pre-stage and its encode, denoise, steady step, the core's and the board's peaks, the bank plan;
the versions of the gateway's interpreter and its libraries; the card and its link.

    python linux_cell_check.py --legs legs.json [--reference WORKLOAD=RECEIPT ...] [--reference-clip WORKLOAD=FILE ...] [--no-receipt]
    python linux_cell_check.py --self-test        # a synthetic clean session passes, each fault is caught

Exit 0 only when every judged check passes. The receipt lands in outputs/receipts/<stamp>_nvtp1_linux_cell_check_<verdict>.json."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import struct
import subprocess
import sys
import tempfile
from array import array
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
LADDER = ["unsupported", "build_verified", "operator_verified", "graph_verified", "e2e_verified", "memory_verified",
          "performance_qualified", "production_enabled"]
LEGS_SCHEMA = "zethus.linux_cell_legs/1"
HOST_SIDE_COMPONENTS = {"text_encoder"}


# ------------------------------------------------------------------------------------------------ small readers

def rank(state) -> int:
    return LADDER.index(state) if state in LADDER else -1


def dig(obj, path: str, default=None):
    cur = obj
    for key in path.split("."):
        if isinstance(cur, dict) and key in cur:
            cur = cur[key]
        else:
            return default
    return cur


def sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_latent(path: Path) -> dict:
    """The one F32 'latent' tensor of a safetensors file: its extents, whether every value is finite, whether any is not zero."""
    with path.open("rb") as handle:
        (header_len,) = struct.unpack("<Q", handle.read(8))
        header = json.loads(handle.read(header_len))
        info = header.get("latent")
        if info is None:
            return {"error": "no 'latent' tensor"}
        begin, end = info["data_offsets"]
        handle.seek(8 + header_len + begin)
        raw = handle.read(end - begin)
    out = {"dtype": info.get("dtype"), "shape": info.get("shape")}
    if info.get("dtype") != "F32":
        out["error"] = f"dtype {info.get('dtype')}"
        return out
    values = array("f")
    values.frombytes(raw)
    out["finite"] = all(math.isfinite(v) for v in values)
    out["nonzero"] = any(v != 0.0 for v in values)
    out["count"] = len(values)
    return out


CORE_SESSION = re.compile(r"^\[core\] (control|events) session (\d+) (opened|closed)")
CORE_GENERATE = re.compile(r"^\[core\] GENERATE (\S+) model '([^']*)'")
CORE_EXIT = re.compile(r"^\[core\] job (\S+) exit kind=(\w+)(.*)$")
CORE_MEM = re.compile(r"^\[core\] job (\S+) device_memory (\{.*\})\s*$")
CORE_TEXT = re.compile(r"^\[core\] job (\S+) core_text tokens=(\d+) ids_sha256=([0-9a-f]{64}) layers_s=([\d.]+) load_s=([\d.]+) total_s=([\d.]+)\s*$")
KV = re.compile(r"(\w+)=([-+\d.eE]+)")


def parse_core_log(path: Path) -> dict:
    out = {"ready": [], "generate": {}, "exit": {}, "memory": {}, "core_text": {}, "lines": 0, "max_open_control": 0, "open_control_at_end": 0, "refused": 0}
    if not path.is_file():
        return out
    open_control: set[str] = set()
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        out["lines"] += 1
        m = CORE_SESSION.match(line)
        if m:
            if m.group(1) == "control":
                (open_control.add if m.group(3) == "opened" else open_control.discard)(m.group(2))
                out["max_open_control"] = max(out["max_open_control"], len(open_control))
            continue
        if "connection refused" in line:
            out["refused"] += 1
            continue
        if line.startswith("{") and "core_ready" in line:
            try:
                record = json.loads(line)
            except ValueError:
                record = None
            if isinstance(record, dict) and record.get("event") == "core_ready":
                out["ready"].append(record)
            continue
        m = CORE_GENERATE.match(line)
        if m:
            out["generate"][m.group(1)] = m.group(2)
            continue
        m = CORE_EXIT.match(line)
        if m:
            out["exit"][m.group(1)] = {"kind": m.group(2), **{k: float(v) for k, v in KV.findall(m.group(3))}}
            continue
        m = CORE_MEM.match(line)
        if m:
            try:
                out["memory"][m.group(1)] = json.loads(m.group(2))
            except ValueError:
                pass
            continue
        m = CORE_TEXT.match(line)
        if m:   # the core's own text stage (IPC 1.4): one line a job, the ids' digest and the stage's seconds
            out["core_text"][m.group(1)] = {"tokens": int(m.group(2)), "ids_sha256": m.group(3), "layers_s": float(m.group(4)), "load_s": float(m.group(5)), "total_s": float(m.group(6))}
    out["open_control_at_end"] = len(open_control)
    return out


def derive_cell(hardware: dict | None, recorded_platform: str | None) -> str:
    """The cell the gateway's own capability_cell() derives from the worker's hardware report (the repository's function, torch-free)."""
    if not (recorded_platform or "").startswith("linux") or not sys.platform.startswith("linux"):
        return f"not derivable here (recorded on {recorded_platform}, checked on {sys.platform}): this check judges a Linux cell"
    backend_dir = str(REPO / "backend")
    if backend_dir not in sys.path:
        sys.path.insert(0, backend_dir)
    from app.engine.ipc import routing  # noqa: E402 - the gateway's own code, imported where it is needed
    return routing.capability_cell(hardware)


RUN_STAGE = re.compile(r"run (\d+): stage(\d): (\d+) bytes, sha256 ([0-9a-f]{64})")
TEXT_FILE = re.compile(r"text conditioning file: (\d+) bytes, sha256 ([0-9a-f]{64})")
TEXT_IDS = re.compile(r"text conditioning ids: (\d+) ids, sha256 ([0-9a-f]{64})")   # a direct drive whose conditioning is the core's own encode (ZETHUS_TEST_LTX_GEMMA_IDS)


def read_reference(receipt_ref: str, repo: Path) -> dict:
    """The digests a direct-drive run left (cuda_ltx25_distilled_run_test): read from the log its receipt names, with the receipt's own verdict and commit."""
    path = Path(receipt_ref)
    if not path.is_absolute():
        path = repo / path
    out: dict = {"receipt": str(receipt_ref), "ok": False}
    if not path.is_file():
        out["error"] = "receipt not found"
        return out
    receipt = json.loads(path.read_text(encoding="utf-8"))
    out["verdict"] = receipt.get("verdict")
    out["commit"] = dig(receipt, "code.commit")
    out["tree_dirty"] = dig(receipt, "code.tree_dirty")
    out["test"] = dig(receipt, "what_ran.test")
    log_path = repo / str(dig(receipt, "log.path", ""))
    if not log_path.is_file():
        out["error"] = f"log {dig(receipt, 'log.path')} not found"
        return out
    text = log_path.read_text(encoding="utf-8", errors="replace")
    stages: dict[str, set] = {"1": set(), "2": set()}
    for _, stage, _, digest in RUN_STAGE.findall(text):
        stages[stage].add(digest)
    runs = len({r for r, *_ in RUN_STAGE.findall(text)})
    text_match = TEXT_FILE.search(text)
    ids_match = TEXT_IDS.search(text)
    out.update({"runs": runs, "stage1": sorted(stages["1"]), "stage2": sorted(stages["2"]),
                "text_sha256": text_match.group(2) if text_match else None,
                "ids_count": int(ids_match.group(1)) if ids_match else None, "ids_sha256": ids_match.group(2) if ids_match else None})
    out["ok"] = (out["verdict"] == "PASS" and runs >= 2 and len(stages["1"]) == 1 and len(stages["2"]) == 1)
    return out


# ------------------------------------------------------------------------------------------------ the judgement

class Verdict:
    def __init__(self) -> None:
        self.checks: list[dict] = []

    def add(self, group: int, name: str, ok: bool, detail: str = "") -> bool:
        self.checks.append({"group": group, "name": name, "ok": bool(ok), "detail": detail})
        return bool(ok)

    @property
    def failed(self) -> list[dict]:
        return [c for c in self.checks if not c["ok"]]


def judge(legs: dict, session_dir: Path, references: dict[str, dict], reference_clips: dict[str, str], repo: Path = REPO) -> tuple[Verdict, dict]:
    v = Verdict()
    readings: dict = {"jobs": []}
    baseline_path = repo / str(dig(legs, "baseline.path", ""))
    baseline = json.loads(baseline_path.read_text(encoding="utf-8")) if baseline_path.is_file() else {}
    family, cell, backend = baseline.get("family"), baseline.get("cell"), baseline.get("backend")
    bounds = baseline.get("bounds", {})
    jobs = legs.get("jobs", [])
    by_id = {j.get("id"): j for j in jobs}
    core = parse_core_log(session_dir / "core_stderr.log")
    minimum = "e2e_verified"
    # The text route the baseline declares: the worker's own pre-stage (the default, and every baseline before v3) or the core's Gemma 4 stage (IPC 1.4,
    # "text_route": "core"). The route table's entry is the same for both (the gateway sends token ids only to a core that advertises text.gemma4 and is
    # asked to); what differs is what a completion's receipt has to say about where the text came from.
    text_route = baseline.get("text_route", "worker")
    core_text = text_route == "core"

    # ---- 10 (first, because everything below reads the record): the record's own health
    v.add(10, "the record is this checker's version", legs.get("schema") == LEGS_SCHEMA, str(legs.get("schema")))
    v.add(10, "the record names no error", not legs.get("errors"), "; ".join(legs.get("errors") or []) or "none")
    v.add(10, "the baseline is the file the session read", bool(baseline) and sha256_file(baseline_path) == dig(legs, "baseline.sha256"),
          f"{dig(legs, 'baseline.path')}")
    lease = legs.get("lease") or {}
    v.add(10, "the session ran under the GPU lease and exited 0 without a timeout",
          bool(lease) and lease.get("session_exit_code") == 0 and not lease.get("timed_out"),
          f"exit {lease.get('session_exit_code')}, timed_out {lease.get('timed_out')}, task {lease.get('task')}")
    td = legs.get("teardown") or []
    v.add(10, "both process groups the session started ended (gateway, core)",
          len(td) == 2 and all(t.get("exit_code") is not None for t in td), json.dumps(td)[:200])
    for wl, ref in references.items():
        v.add(10, f"the direct-drive reference of '{wl}' was read: a passing receipt, two runs with one digest per stage",
              bool(ref.get("ok")), json.dumps({k: ref.get(k) for k in ("receipt", "verdict", "runs", "error")})[:240])
    v.add(10, "a reference was given for every workload of the plan",
          all(wl in references for wl in {j.get("workload") for j in jobs}), f"given: {sorted(references)}")

    # ---- 1. provenance
    code = legs.get("code") or {}
    commit = str(code.get("commit") or "")
    v.add(1, "the record names the commit", bool(re.fullmatch(r"[0-9a-f]{40}", commit)), commit[:12])
    v.add(1, "the tracked tree under backend/ native/ tools/ was clean before and after (and no untracked file there), and the commit did not move",
          code.get("tracked_dirty_before") == [] and code.get("tracked_dirty_after") == [] and code.get("untracked_before") == []
          and code.get("commit_after") == commit,
          f"dirty before {code.get('tracked_dirty_before')}, after {code.get('tracked_dirty_after')}, untracked {code.get('untracked_before')}")
    version = str(code.get("core_version") or "")
    m = re.search(r"git ([0-9a-f]{7,40}),? native sources clean", version)
    v.add(1, "the core binary says it was built from clean sources at that commit", bool(m) and commit.startswith(m.group(1)), version)
    ready = core["ready"]
    v.add(1, "the core's own core_ready line names the commit and the CUDA backend",
          len(ready) >= 1 and commit.startswith(str(ready[0].get("commit"))) and ready[0].get("backend") == backend,
          f"{ready[0].get('commit') if ready else None} / {ready[0].get('backend') if ready else None}")
    v.add(1, "the cuda plugin and the core binary are hashed in the record", bool(code.get("core_sha256")) and bool(code.get("cuda_plugin_sha256")), "")

    # ---- 2. the route and the claim
    tables = legs.get("tables") or {}
    repo_table_path = repo / "backend" / "app" / "engine" / "ipc" / "native_routes.json"
    repo_table = json.loads(repo_table_path.read_text(encoding="utf-8")) if repo_table_path.is_file() else {}
    v.add(2, "the repository's route table did not change while the session ran",
          tables.get("repo_routes_sha256") == code.get("routes_sha256_after") and bool(tables.get("repo_routes_sha256")), "")
    if tables.get("source") == "repo":
        entry = next((r for r in repo_table.get("routes", []) if r.get("family") == family and r.get("capability_cell") == cell), None)
        v.add(2, "the repository's own table carries this family's entry for this cell at the minimum or above",
              bool(entry) and rank(entry.get("qualification")) >= rank(repo_table.get("minimum_qualification")) and entry.get("mode") == "hybrid"
              and entry.get("hybrid_components") == ["text_encoder"], json.dumps(entry)[:200])
        v.add(2, "the repository's entry sets the baseline's stage-2 ceiling and takes no adapters",
              bool(entry) and entry.get("max_stage2_tokens") == bounds.get("stage2_tokens_ceiling") and dig(entry, "accepts.adapters") is False,
              f"{(entry or {}).get('max_stage2_tokens')} vs {bounds.get('stage2_tokens_ceiling')}, adapters {dig(entry or {}, 'accepts.adapters')}")
        v.add(2, "the repository's route table is still the file the session ran under",
              bool(tables.get("repo_routes_sha256")) and sha256_file(repo_table_path) == tables.get("repo_routes_sha256"), "")
        claim_path = repo / "native" / "qualification" / f"{family}_{backend}.json"
        claim = json.loads(claim_path.read_text(encoding="utf-8")) if claim_path.is_file() else {}
        v.add(2, "the repository carries this family's claim for the CUDA backend and cell at the minimum or above",
              claim.get("backend") == backend and claim.get("cell") == cell and rank(claim.get("state")) >= rank(minimum), json.dumps(claim)[:160])
        if core_text:
            # the core's own stage is claimed by a file of the claims directory's stages directory (a core built before the stages never reads it)
            stage_path = repo / REPO_STAGE_CLAIM_REL
            stage = json.loads(stage_path.read_text(encoding="utf-8")) if stage_path.is_file() else {}
            v.add(2, "the repository carries the core's text stage claim (text.gemma4, native/qualification/stages) for the CUDA backend and cell at the minimum or above, "
                     "which the committed claim must say for the stage to be the default",
                  stage.get("family") == "text.gemma4" and stage.get("backend") == backend and stage.get("cell") == cell and rank(stage.get("state")) >= rank(minimum)
                  and bool(stage.get("receipts")), json.dumps(stage)[:160])
    else:
        prov_path = Path(str(tables.get("routes_path") or ""))
        prov = json.loads(prov_path.read_text(encoding="utf-8")) if prov_path.is_file() else {}
        expected = copy.deepcopy(repo_table)
        if tables.get("added_route"):
            expected["routes"] = list(expected.get("routes", [])) + [tables["added_route"]]
        v.add(2, "the table the gateway read is the repository's plus the one entry under test, and nothing else",
              bool(prov) and prov == expected and sha256_file(prov_path) == tables.get("routes_sha256"),
              f"added: {json.dumps(tables.get('added_route'))[:160]}")
        added = tables.get("added_route") or {}
        v.add(2, "the added entry is this family on this cell, hybrid with the text encoder in the worker, at the minimum, no adapters",
              added.get("family") == family and added.get("capability_cell") == cell and added.get("mode") == "hybrid"
              and added.get("hybrid_components") == ["text_encoder"] and rank(added.get("qualification")) >= rank(minimum)
              and dig(added, "accepts.adapters") is False, json.dumps(added)[:200])
        v.add(2, "the ceiling the entry sets is the baseline's", added.get("max_stage2_tokens") == bounds.get("stage2_tokens_ceiling"),
              f"{added.get('max_stage2_tokens')} vs {bounds.get('stage2_tokens_ceiling')}")
        added_claim = tables.get("added_claim") or {}
        v.add(2, "the claim added for the core is this family's for the CUDA backend and cell, at the minimum",
              added_claim.get("family") == family and added_claim.get("backend") == backend and added_claim.get("cell") == cell
              and rank(added_claim.get("state")) >= rank(minimum), json.dumps(added_claim)[:200])
    ready_quals = (ready[0].get("qualifications") if ready else None) or {}
    v.add(2, "the core loaded a claim for this family at or above the minimum", rank(ready_quals.get(family)) >= rank(minimum),
          f"{family}: {ready_quals.get(family)}")
    if core_text:
        env_word = (legs.get("text_route") or {}).get("env_gemma_core")
        v.add(2, "the core's claim for its text stage (text.gemma4) is at or above the minimum, which is what makes the stage the product's default; a session that forced the stage on (ZETHUS_GEMMA_CORE=1) needs none",
              env_word == "1" or rank(ready_quals.get("text.gemma4")) >= rank(minimum), f"text.gemma4: {ready_quals.get('text.gemma4')}, ZETHUS_GEMMA_CORE {env_word!r}")
    hb = legs.get("health_before") or {}
    v.add(2, "the gateway read the table the session named and its minimum", dig(hb, "native_routes.minimum_qualification") == repo_table.get("minimum_qualification"),
          f"{dig(hb, 'native_routes.manifest')}")

    # ---- 3. the plan ran
    plan = legs.get("plan") or []
    v.add(3, "the plan is the baseline's whole plan, in order", plan == baseline.get("plan") and [j.get("id") for j in jobs] == [p.get("id") for p in plan],
          f"ran {[j.get('id') for j in jobs]}")
    for item in plan:
        job = by_id.get(item["id"])
        work = (baseline.get("workloads") or {}).get(item["workload"], {})
        frozen = {k: work.get(k) for k in ("model_id", "prompt", "negative_prompt", "resolution", "frames", "seed", "steps")}
        got = (job or {}).get("request")
        v.add(3, f"{item['id']}: the request is the baseline's frozen '{item['workload']}' request", job is not None and got == frozen, "")
        final = (job or {}).get("final_event") or {}
        if item["kind"] == "complete":
            v.add(3, f"{item['id']}: accepted and completed", (job or {}).get("post_status") == 200 and final.get("event") == "job_completed", str(final.get("event")))
        else:
            v.add(3, f"{item['id']}: accepted and ended cancelled", (job or {}).get("post_status") == 200 and final.get("event") == "job_cancelled", str(final.get("event")))
    route_rec = legs.get("text_route") or {}
    if core_text:
        v.add(3, "the session ran the baseline's declared text route: the core's own Gemma 4 stage (ZETHUS_GEMMA_CORE unset in the stack's environment, the product's default, or 1)",
              route_rec.get("declared") == "core" and route_rec.get("env_gemma_core") in (None, "1"), json.dumps(route_rec))
    elif route_rec:   # a record that names its route (every session since the core's text stage) must not have had the opt-in on under a worker baseline
        v.add(3, "the session ran the worker's text pre-stage (ZETHUS_GEMMA_CORE was not 1 in the stack's environment)",
              route_rec.get("declared") == "worker" and route_rec.get("env_gemma_core") != "1", json.dumps(route_rec))
    v.add(3, "one core process served every job: one core_ready line, the pid the session started",
          len(ready) == 1 and ready[0].get("pid") == dig(legs, "core.pid"), f"{len(ready)} ready line(s)")
    v.add(3, "the core and the gateway were both alive at the end", dig(legs, "alive_at_end.core") is True and dig(legs, "alive_at_end.gateway") is True, json.dumps(legs.get("alive_at_end")))
    v.add(3, "nothing of the session is left running after the teardown", legs.get("leftovers") == [], json.dumps(legs.get("leftovers"))[:200])

    # ---- 4. the hybrid route on the CUDA core
    completions = [j for j in jobs if dig(j, "final_event.event") == "job_completed"]
    for job in completions:
        res = dig(job, "final_event.result", {}) or {}
        served = (baseline.get("workloads", {}).get(job["workload"], {}) or {}).get("served", {})
        comps = res.get("component_routes") or {}
        mode = "native" if core_text else "hybrid"
        v.add(4, f"{job['id']}: ran on the zethus core, {mode}, for {family}, on the CUDA device",
              res.get("execution_mode") == mode and res.get("engine") == "zethus-core" and res.get("family") == family
              and dig(res, "backend.name") == backend and dig(res, "backend.vendor") == "nvidia" and dig(res, "backend.device") is True,
              f"{res.get('execution_mode')} / {res.get('engine')} / {json.dumps(res.get('backend'))}")
        if core_text:
            v.add(4, f"{job['id']}: the text encoder on the core as well: no component left in the worker, every one native",
                  res.get("hybrid_components") == [] and comps.get("text_encoder") == "native" and len(comps) >= 5 and all(r == "native" for r in comps.values()),
                  json.dumps(comps)[:260])
        else:
            v.add(4, f"{job['id']}: the text encoder in the worker, every other component native",
                  res.get("hybrid_components") == ["text_encoder"] and comps.get("text_encoder") == "python_compatibility"
                  and len(comps) >= 5 and all(r == "native" for k, r in comps.items() if k not in HOST_SIDE_COMPONENTS), json.dumps(comps)[:260])
        v.add(4, f"{job['id']}: stamped at or above the minimum", rank(res.get("qualification")) >= rank(minimum), str(res.get("qualification")))
        v.add(4, f"{job['id']}: the clip is the baseline's geometry, frames, codec and audio",
              res.get("width_out") == served.get("width") and res.get("height_out") == served.get("height") and res.get("frames_out") == served.get("frames_out")
              and res.get("audio_sample_rate") == served.get("audio_sample_rate") and res.get("codec") == served.get("codec")
              and int(res.get("audio_samples") or 0) > 0 and res.get("produced_media") is True,
              f"{res.get('width_out')}x{res.get('height_out')} {res.get('frames_out')}f {res.get('codec')} {res.get('audio_samples')} samples")
        v.add(4, f"{job['id']}: the stage-2 token count is the workload's and inside the ceiling",
              dig(res, "bank_plan.tokens") == served.get("stage2_tokens") and (dig(res, "bank_plan.tokens") or 10 ** 9) <= bounds.get("stage2_tokens_ceiling", 0),
              f"{dig(res, 'bank_plan.tokens')} tokens")
        clip = job.get("clip") or {}
        on_disk = Path(str(clip.get("path") or ""))
        v.add(4, f"{job['id']}: the clip is on disk, whole, the size the result says and the digest the record says",
              on_disk.is_file() and on_disk.stat().st_size == res.get("file_size_bytes") == clip.get("bytes") and sha256_file(on_disk) == clip.get("sha256"),
              f"{clip.get('bytes')} bytes")
        probe = clip.get("probe") or {}
        video = next((s for s in probe.get("streams") or [] if s.get("codec_type") == "video"), {})
        audio = next((s for s in probe.get("streams") or [] if s.get("codec_type") == "audio"), {})
        v.add(4, f"{job['id']}: the file decodes without an error, with the baseline's video (h264, size, frames) and audio (aac, rate) streams",
              probe.get("decode_exit") == 0 and probe.get("decode_stderr") == "" and video.get("codec_name") == "h264"
              and video.get("width") == served.get("width") and video.get("height") == served.get("height") and str(video.get("nb_frames")) == str(served.get("frames_out"))
              and audio.get("codec_name") == "aac" and str(audio.get("sample_rate")) == str(served.get("audio_sample_rate")) and float(audio.get("duration") or 0) > 0.5,
              f"decode exit {probe.get('decode_exit')} {probe.get('decode_stderr')!r}; video {video}; audio {audio}")
    hardware = dict(hb.get("hardware") or {})
    hardware.setdefault("gpu", hb.get("gpu"))
    derived = derive_cell(hardware, legs.get("platform"))
    v.add(4, "the worker reported an NVIDIA CUDA card, and the cell the gateway's own function derives from its report is this cell",
          dig(hb, "hardware.vendor") == "NVIDIA" and dig(hb, "hardware.backend") == "cuda" and derived == cell, f"derived {derived} from {json.dumps(hb.get('hardware'))[:120]}")
    v.add(4, "the gateway saw a connected core, advertising the family, after every job (its probe's sessions closed)",
          all(dig(j, "health_after.native_core.connected") is True and f"model.{family}" in (dig(j, "health_after.native_core.families") or []) for j in jobs),
          f"{[dig(j, 'health_after.native_core.connected') for j in jobs]}")

    # ---- 5. the text stage: the worker's own pre-stage, or (the baseline's "text_route": "core") the core's Gemma 4 stage
    c1, c2 = by_id.get("c1"), by_id.get("c2")
    if core_text:
        for job in completions:
            res = dig(job, "final_event.result", {}) or {}
            stg = res.get("staging") or {}
            st = res.get("staged_text") or {}
            hs = st.get("hidden_states") or {}
            ref = references.get(job["workload"]) or {}
            logged = core["core_text"].get(job.get("job_id")) or {}
            v.add(5, f"{job['id']}: the text came from the core's own encoder, not from a staged file or the cache",
                  st.get("source") == "core_gemma4" and stg.get("text_stage") == "core_gemma4" and "text_hidden_states" not in stg and "text_cache" not in stg,
                  json.dumps({"source": st.get("source"), "text_stage": stg.get("text_stage"), "staging keys": sorted(stg)})[:240])
            v.add(5, f"{job['id']}: the states are finite, and the rows the encoder ran are the prompt's tokens the gateway counted and the core logged",
                  hs.get("all_finite") is True and int(hs.get("staged_rows") or 0) > 0 and st.get("encoder_tokens") == hs.get("staged_rows") == stg.get("tokens") == logged.get("tokens"),
                  f"states {json.dumps(hs)[:100]}, encoder {st.get('encoder_tokens')}, gateway {stg.get('tokens')}, core log {logged.get('tokens')}")
            v.add(5, f"{job['id']}: one prompt: the gateway's receipt, the core's receipt and log and the direct drive's give the same ids digest and count",
                  bool(ref.get("ids_sha256")) and stg.get("token_ids_sha256") == st.get("token_ids_sha256") == logged.get("ids_sha256") == ref.get("ids_sha256")
                  and ref.get("ids_count") == st.get("encoder_tokens"),
                  f"gateway {str(stg.get('token_ids_sha256'))[:12]}, core {str(st.get('token_ids_sha256'))[:12]}, log {str(logged.get('ids_sha256'))[:12]}, "
                  f"reference {str(ref.get('ids_sha256'))[:12]} ({ref.get('ids_count')} ids)")
            v.add(5, f"{job['id']}: the core's stopwatch saw an encode: weights read and uploaded, layers run, the stage's total holding both",
                  float(st.get("encoder_ms") or 0) > 300.0 and float(st.get("encoder_load_ms") or 0) > 100.0 and float(st.get("encoder_run_ms") or 0) > 0.0
                  and float(st.get("encoder_ms") or 0) >= float(st.get("encoder_load_ms") or 0) + float(st.get("encoder_run_ms") or 0),
                  json.dumps({k: st.get(k) for k in ("encoder_ms", "encoder_made_ms", "encoder_load_ms", "encoder_run_ms")}))
            # The pipeline's own clock (phase_ms.end_to_end) starts after the core's text stage, and phase_ms.text_encode is the pipeline's conditioning stage (the staged states
            # through the projection and the connector), which a staged job runs too: the stage has its own entry, and the reported prestage holds it.
            core_ms, stage_ms = float(dig(res, "phase_ms.core_text") or -1.0), float(st.get("encoder_ms") or 0.0)
            prestage_parts = core_ms + float(dig(res, "phase_ms.cold_load") or 0.0) + float(dig(res, "phase_ms.text_encode") or 0.0)
            v.add(5, f"{job['id']}: the receipt's phases hold the stage: phase core_text is its time, timing.prestage_ms is core_text + cold_load + text_encode, and the job's wall holds the stage and the pipeline",
                  abs(core_ms - stage_ms) <= 0.5 and abs(float(dig(res, "timing.prestage_ms") or 0.0) - prestage_parts) <= 1.0
                  and float(job.get("wall_s") or 0.0) * 1000.0 >= float(dig(res, "phase_ms.end_to_end") or 0.0) + core_ms,
                  f"core_text {core_ms}, encoder_ms {stage_ms}, prestage {dig(res, 'timing.prestage_ms')} vs {prestage_parts:.1f}, wall {job.get('wall_s')} s vs end_to_end {dig(res, 'phase_ms.end_to_end')} + stage")
            v.add(5, f"{job['id']}: the gateway tokenised the prompt itself (no worker encode ran)",
                  "tokenize_ms" in (dig(res, "prestage_breakdown.phases_ms") or {}) and "encode_ms" not in (dig(res, "prestage_breakdown.phases_ms") or {}),
                  json.dumps(dig(res, "prestage_breakdown.phases_ms"))[:160])
        cache_record = legs.get("text_cache") or {}
        v.add(5, "the session started from an empty text cache for the family, and this route left it empty (the core's text stage has no cache)",
              isinstance(cache_record.get("purged"), list) and cache_record.get("keys_after") == [],
              f"purged {[e.get('key') for e in cache_record.get('purged') or []]}, entries after {cache_record.get('keys_after')}")
        ids_seen = {(references.get(wl) or {}).get("ids_sha256") for wl in {j["workload"] for j in completions}}
        v.add(5, "every workload's reference was conditioned on the same prompt's ids (the baseline has one prompt)", len(ids_seen) == 1 and None not in ids_seen, f"{sorted(map(str, ids_seen))}")
    else:
        # the worker's own text pre-stage
        seen_keys: dict[str, set] = {}
        texts: dict[str, set] = {}
        for job in completions:
            res = dig(job, "final_event.result", {}) or {}
            stg = res.get("staging") or {}
            cache = stg.get("text_cache") or {}
            hs = dig(res, "staged_text.hidden_states", {}) or {}
            v.add(5, f"{job['id']}: the staged states are finite with real rows", hs.get("all_finite") is True and int(hs.get("staged_rows") or 0) > 0, json.dumps(hs)[:120])
            v.add(5, f"{job['id']}: the job's staging directory was removed", res.get("staging_cleaned") is True and dig(res, "staging_released.removed") is True, "")
            seen_keys.setdefault(job["workload"], set()).add(cache.get("key"))
            texts.setdefault(job["workload"], set()).add(dig(stg, "text_hidden_states.sha256"))
        if c1 is not None:
            r1 = dig(c1, "final_event.result", {}) or {}
            v.add(5, "c1: a text-cache miss, with an encode the stopwatch saw", dig(r1, "staging.text_cache.hit") is False and float(dig(r1, "prestage_breakdown.phases_ms.encode_ms", 0) or 0) > 1000.0,
                  f"hit {dig(r1, 'staging.text_cache.hit')}, encode {dig(r1, 'prestage_breakdown.phases_ms.encode_ms')} ms")
        if c1 is not None and c2 is not None:
            r1, r2 = (dig(c1, "final_event.result", {}) or {}), (dig(c2, "final_event.result", {}) or {})
            v.add(5, "c2: a text-cache hit on the entry c1 made", dig(r2, "staging.text_cache.hit") is True and dig(r2, "staging.text_cache.key") == dig(r1, "staging.text_cache.key"),
                  f"hit {dig(r2, 'staging.text_cache.hit')}, key {dig(r2, 'staging.text_cache.key')} vs {dig(r1, 'staging.text_cache.key')}")
        cache_record = legs.get("text_cache") or {}
        keys_made = sorted({k for ks in seen_keys.values() for k in ks if k})
        v.add(5, "the session started from an empty text cache for the family, and the plan's prompt left exactly its own entry in it",
              isinstance(cache_record.get("purged"), list) and bool(keys_made) and cache_record.get("keys_after") == keys_made,
              f"purged {[e.get('key') for e in cache_record.get('purged') or []]}, entries after {cache_record.get('keys_after')}, keys the jobs used {keys_made}")
        for wl, hashes in texts.items():
            ref = references.get(wl) or {}
            v.add(5, f"'{wl}': every job staged the same text bytes, and they are the bytes the direct drive was given",
                  len(hashes) == 1 and None not in hashes and ref.get("text_sha256") in hashes, f"{sorted(map(str, hashes))} vs reference {ref.get('text_sha256')}")

    # ---- 6. the results
    for wl in sorted({j["workload"] for j in completions}):
        group = [j for j in completions if j["workload"] == wl]
        ref = references.get(wl) or {}
        digests: dict[str, set] = {"stage1": set(), "stage2": set(), "clip": set()}
        for job in group:
            res = dig(job, "final_event.result", {}) or {}
            for stage in ("stage1", "stage2"):
                info = dig(res, f"latents.{stage}", {}) or {}
                digests[stage].add(info.get("sha256"))
                path = Path(str(info.get("file") or ""))
                facts = read_latent(path) if path.is_file() else {"error": "missing"}
                v.add(6, f"{job['id']} {stage}: on disk, the digest the result says, F32, finite, not all zero, the extents the result says",
                      path.is_file() and sha256_file(path) == info.get("sha256") and facts.get("dtype") == "F32" and facts.get("finite") is True
                      and facts.get("nonzero") is True and facts.get("shape") == info.get("shape") and path.stat().st_size == info.get("bytes"),
                      f"{info.get('sha256', '')[:12]} {facts if 'error' in facts else ''}")
            digests["clip"].add(dig(job, "clip.sha256"))
        v.add(6, f"'{wl}': every completion left byte-identical stage latents and a byte-identical clip",
              all(len(s) == 1 and None not in s for s in digests.values()), f"{ {k: len(s) for k, s in digests.items()} } over {[j['id'] for j in group]}")
        v.add(6, f"'{wl}': the stage latents are the direct-drive reference's bytes",
              digests["stage1"] == set(ref.get("stage1") or [None]) and digests["stage2"] == set(ref.get("stage2") or [None]),
              f"{sorted(map(str, digests['stage1']))[0][:12]}/{sorted(map(str, digests['stage2']))[0][:12]} vs {[d[:12] for d in ref.get('stage1', [])]}/{[d[:12] for d in ref.get('stage2', [])]}")
        clip_ref = reference_clips.get(wl)
        if clip_ref:
            v.add(6, f"'{wl}': the clip is the direct-drive reference's bytes", digests["clip"] == {sha256_file(Path(clip_ref))}, str(clip_ref))
    first_by_wl: dict[str, dict] = {}
    for job in completions:
        first_by_wl.setdefault(job["workload"], job)
    c5 = by_id.get("c5")
    if c1 is not None and c5 is not None and dig(c5, "final_event.event") == "job_completed" and dig(c1, "final_event.event") == "job_completed":
        v.add(6, "c5 (after the cancel) is c1's bytes: latents and clip",
              dig(c5, "final_event.result.latents.stage1.sha256") == dig(c1, "final_event.result.latents.stage1.sha256")
              and dig(c5, "final_event.result.latents.stage2.sha256") == dig(c1, "final_event.result.latents.stage2.sha256")
              and dig(c5, "clip.sha256") == dig(c1, "clip.sha256"), "")

    # ---- 7. the memory bar
    cap = float(dig(hb, "hardware.vram_cap_mb") or dig(hb, "limits.vram_dedicated_cap_mb") or 0)
    v.add(7, "the worker reported the card's cap, from the card", cap > 0 and dig(hb, "limits.vram_cap_source") == "card", f"cap {cap} MB ({dig(hb, 'limits.vram_cap_source')})")
    v.add(7, "the worker's shared-memory limit is 0.0", dig(hb, "limits.vram_shared_limit_mb") == 0.0, str(dig(hb, "limits.vram_shared_limit_mb")))
    for job in jobs:
        res = dig(job, "final_event.result", {}) or {}
        vram = job.get("vram_events") or {}
        board = job.get("board") or {}
        if dig(job, "final_event.event") == "job_completed":
            peak = res.get("vram_dedicated_peak_mb")
            v.add(7, f"{job['id']}: the core's counted peak is under the cap", isinstance(peak, (int, float)) and 0 < peak <= cap, f"{peak} MB of {cap}")
        rise = (board.get("peak_mib") or 0) - (board.get("before_mib") or 0)
        v.add(7, f"{job['id']}: the board's rise during the job is inside the cap, and the board was sampled", (board.get("samples") or 0) >= 3 and 0 < rise <= cap,
              f"+{rise} MiB over {board.get('before_mib')} ({board.get('samples')} samples)")
        v.add(7, f"{job['id']}: no violation event, the shared reading 0.0", not vram.get("violations") and float(vram.get("shared_process_max_mb") or 0.0) == 0.0,
              f"{len(vram.get('violations') or [])} violation(s)")
        v.add(7, f"{job['id']}: the job did not fail", dig(job, "final_event.event") in ("job_completed", "job_cancelled"), str(dig(job, "final_event.event")))
    use = legs.get("host_memory_use") or {}
    sites = use.get("host_allocation_sites") or []
    v.add(7, "the plugin calls no managed-memory, host-registration or host-mapping API (no device buffer can sit in host memory)",
          use.get("forbidden_found") == [] and bool(use.get("forbidden_tokens")) and bool(use.get("scope")), f"found {use.get('forbidden_found')}")
    v.add(7, "the plugin's one host allocation is the pinned staging ring of the copy path: default flags, not mapped",
          len(sites) == 1 and sites[0].get("flags") == "cudaHostAllocDefault" and str(sites[0].get("file", "")).endswith("src/cuda_context.cpp"), f"{sites}")
    card = legs.get("card") or {}
    # The card is the desktop's, so a desktop app's compute context (obsidian holds one of a few tens of MiB) may be on it before the session and stay on it
    # after: the session refuses any context its --allow-proc does not name, and what has to be gone is every context that was not there at the start.
    contexts_after = card.get("contexts_after")
    started_with = {c.get("pid") for c in (card.get("contexts_before") or [])}
    left_behind = [c for c in (contexts_after or []) if c.get("pid") not in started_with]
    v.add(7, "the card is back within 300 MiB of its starting level after the session",
          card.get("used_after_mib") is not None and card["used_after_mib"] <= card.get("used_before_mib", 0) + 300 and isinstance(contexts_after, list) and not left_behind,
          f"{card.get('used_before_mib')} -> {card.get('used_after_mib')} MiB, contexts before {card.get('contexts_before')}, after {contexts_after}, left behind {left_behind}")

    # ---- 8. the cancel
    cancels = [j for j in jobs if j.get("kind") == "cancel"]
    v.add(8, "the plan carries a cancel", bool(cancels), "")
    for job in cancels:
        c = job.get("cancel") or {}
        final = job.get("final_event") or {}
        v.add(8, f"{job['id']}: the cancel went out at the requested denoise step and the gateway took it",
              bool(c) and c.get("saw_step") is not None and int(c["saw_step"]) >= int(c.get("requested_at_step") or 0) > 0 and c.get("http_status") == 200
              and dig(c, "http_body.status") == "cancelled", json.dumps({k: c.get(k) for k in ("requested_at_step", "saw_step", "http_status")}))
        v.add(8, f"{job['id']}: ended cancelled, no clip", final.get("event") == "job_cancelled" and not job.get("clip"), "")
        bound = float(bounds.get("cancel_ms", 250))
        gw = final.get("cancel_latency_ms")
        v.add(8, f"{job['id']}: the gateway's own cancel figure is inside the bound", isinstance(gw, (int, float)) and gw <= bound, f"{gw} ms against {bound}")
        exit_line = core["exit"].get(job.get("job_id"), {})
        f2r = exit_line.get("flag_to_returned_ms")
        v.add(8, f"{job['id']}: the core's own figure (flag to returned) is inside the bound, and it freed memory",
              exit_line.get("kind") == "cancelled" and isinstance(f2r, float) and f2r <= bound and float(exit_line.get("model_freed_mb", 0)) > 0,
              f"flag_to_returned {f2r} ms, freed {exit_line.get('model_freed_mb')} MB")
        later = [j for j in jobs if j.get("t_post", 0) > job.get("t_end", 0)]
        first = jobs[0] if jobs else {}
        if later:
            # the last reading before the next job's POST can be half a second old, and the gateway announces the cancel the moment the core returns:
            # what counts is that the card read as given back before the next job began to load its model (its cold_load phase)
            nxt = later[0]
            series = dig(nxt, "board.series") or []

            # The baseline is the level the card sat at between jobs once the stack was up, which is not the level at the first job's start: a long-lived CUDA
            # context comes after it (the core's, and the worker's when its text encoder is kept warm between jobs). It is the lowest reading the jobs from the
            # second up to the cancelled one took (never the job after it: its own readings are what is being judged); a plan with none falls back to the first
            # job's starting reading.
            at = next(i for i, j in enumerate(jobs) if j is nxt)
            between = [used for j in jobs[1:at] for _, used in (dig(j, "board.series") or [])]
            base = min(between) if between else (first.get("board") or {}).get("before_mib")
            cold = next((e.get("t") for e in nxt.get("step_events") or [] if e.get("phase") == "cold_load"), None)
            back = [t for t, used in series if base is not None and used <= base + 500]
            v.add(8, "the card had given the cancelled job's memory back before the job after it began to load its model",
                  bool(back) and cold is not None and back[0] < float(cold),
                  f"first reading within 500 MiB of the {base} MiB level the card sat at between jobs at +{back[0] if back else None} s; the next job's cold load began at +{cold} s; "
                  f"readings {series[:5]}")
        else:
            v.add(8, "a job followed the cancel", False, "none did")

    # ---- 9. the core's own log
    v.add(9, "the core's own log is beside the record", core["lines"] > 0, str(session_dir / "core_stderr.log"))
    v.add(9, "the core never held more than 4 control sessions at once, refused none, and none was open at the end (the gateway's probes close their sessions)",
          core["max_open_control"] <= 4 and core["refused"] == 0 and core["open_control_at_end"] == 0,
          f"max open {core['max_open_control']}, refused {core['refused']}, open at end {core['open_control_at_end']}")
    for job in jobs:
        jid = job.get("job_id")
        exit_line = core["exit"].get(jid)
        want = "completed" if job.get("kind") == "complete" else "cancelled"
        v.add(9, f"{job['id']}: a GENERATE line and an exit line of the expected kind", jid in core["generate"] and exit_line is not None and exit_line.get("kind") == want,
              f"{(exit_line or {}).get('kind')} (wanted {want})")
        mem = core["memory"].get(jid) or {}
        timeline = mem.get("timeline") or []
        times = [row[0] for row in timeline if isinstance(row, list) and row]
        phases = {row[1] for row in timeline if isinstance(row, list) and len(row) > 1}
        needed = {"cold_load", "denoise"} | ({"vae_decode", "audio_vocoder", "export"} if job.get("kind") == "complete" else set())
        v.add(9, f"{job['id']}: a counted device-memory timeline, ordered, spanning the phases",
              mem.get("counted") is True and int(mem.get("samples") or 0) > 0 and times == sorted(times) and needed <= phases and float(mem.get("peak_mb") or 0) > 0,
              f"samples {mem.get('samples')}, peak {mem.get('peak_mb')}, phases {sorted(map(str, phases))}")

    # ---- readings (never judged)
    for job in jobs:
        res = dig(job, "final_event.result", {}) or {}
        steps = [s for s in (job.get("step_events") or []) if s.get("phase") == "denoise"]
        gaps = [b["t"] - a["t"] for a, b in zip(steps, steps[1:])] if len(steps) > 1 else []
        readings["jobs"].append({
            "id": job.get("id"), "kind": job.get("kind"), "workload": job.get("workload"), "wall_s": job.get("wall_s"),
            "prestage_ms": dig(res, "timing.prestage_ms"), "encode_ms": dig(res, "prestage_breakdown.phases_ms.encode_ms"),
            "encoder_load_ms": dig(res, "prestage_breakdown.subshares_ms.encoder_load_ms"), "cold_load_ms": dig(res, "phase_ms.cold_load"),
            "core_text_ms": dig(res, "staged_text.encoder_ms"),
            "denoise_ms": dig(res, "timing.denoise_ms"), "median_step_s": round(sorted(gaps)[len(gaps) // 2], 2) if gaps else None,
            "core_peak_mb": res.get("vram_dedicated_peak_mb"), "board_peak_mib": dig(job, "board.peak_mib"), "board_before_mib": dig(job, "board.before_mib"),
            "bank_budget_mb": res.get("resident_budget_mb"), "blocks_resident": res.get("blocks_resident"), "resident_blocks_mb": res.get("vram_resident_blocks_mb"),
            "host_mem_available_mb": [dig(job, "host_before.mem_available_mb"), dig(job, "host_after.mem_available_mb")],
            "loadavg_1m": [(dig(job, "host_before.loadavg") or [None])[0], (dig(job, "host_after.loadavg") or [None])[0]],
            "core_exit": core["exit"].get(job.get("job_id")),
        })
    readings["gateway_python"] = legs.get("gateway_python")
    readings["card"] = legs.get("card")
    readings["cap_mb"] = cap
    readings["shared_gpu_memory"] = "not measured: this platform has no counter for it (core_guard: %s); the verdict is not memory_verified" % dig(
        (jobs[0].get("vram_events") or {}) if jobs else {}, "last.core_guard", "unmeasured")
    readings["runner_host_scan"] = dig(legs, "host_paged_allocation_scan.found")
    readings["text_cache"] = legs.get("text_cache")
    return v, readings


# ------------------------------------------------------------------------------------------------ the receipt

def judge_identity(repo: Path) -> dict:
    """Which judge wrote a verdict: this file's digest, and the commit and cleanliness of the tree it ran in. A record judged again later,
    by a judge that has changed since the session, then says so in its receipt instead of passing as the session's own judge."""
    def git(*args: str) -> str | None:
        try:
            done = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=30, check=False)
        except (OSError, subprocess.SubprocessError):
            return None
        return done.stdout.strip() if done.returncode == 0 else None

    dirty = git("status", "--porcelain", "--untracked-files=no", "--", "backend", "native", "tools")
    here = Path(__file__).resolve()
    return {"file": str(here.relative_to(repo)) if here.is_relative_to(repo) else str(here), "sha256": sha256_file(here),
            "commit": git("rev-parse", "HEAD"), "tree_dirty": None if dirty is None else bool(dirty)}


def write_receipt(legs: dict, legs_path: Path, verdict: Verdict, readings: dict, references: dict, repo: Path) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    label = "pass" if not verdict.failed else "fail"
    code = legs.get("code") or {}
    receipt = {
        "schema": "zethus.linux_cell_check/1", "stamp": stamp, "agent": dig(legs, "lease.agent"), "task": dig(legs, "lease.task"),
        "verdict": label.upper(), "family": dig(legs, "baseline.family"), "cell": dig(legs, "baseline.cell"), "backend": dig(legs, "baseline.backend"),
        "tables": dig(legs, "tables.source"),
        "code": {"commit": code.get("commit"), "branch": code.get("branch"),
                 "tree_dirty": bool(code.get("tracked_dirty_before") or code.get("tracked_dirty_after")),
                 "core_version": code.get("core_version"), "core_sha256": code.get("core_sha256"), "cuda_plugin_sha256": code.get("cuda_plugin_sha256")},
        "judge": judge_identity(repo),
        "device": legs.get("card"), "gateway_python": legs.get("gateway_python"),
        "checks": {"total": len(verdict.checks), "failed": len(verdict.failed),
                   "failed_list": [f"[{c['group']}] {c['name']}: {c['detail']}" for c in verdict.failed],
                   "all": [{"group": c["group"], "name": c["name"], "ok": c["ok"], "detail": c["detail"][:300]} for c in verdict.checks]},
        "references": references, "readings": readings,
        "legs": {"path": str(legs_path.relative_to(repo)) if legs_path.is_relative_to(repo) else str(legs_path), "sha256": sha256_file(legs_path),
                 "started": legs.get("started"), "ended": legs.get("ended"), "plan": [p.get("id") for p in legs.get("plan", [])]},
    }
    out_dir = repo / "outputs" / "receipts"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{stamp}_nvtp1_linux_cell_check_{label}.json"
    path.write_text(json.dumps(receipt, indent=2, default=str) + "\n", encoding="utf-8")
    return path


def print_report(verdict: Verdict, readings: dict) -> None:
    current = None
    for check in verdict.checks:
        if check["group"] != current:
            current = check["group"]
            print(f"\n[{current}]")
        print(f"  {'ok  ' if check['ok'] else 'FAIL'} {check['name']}" + ("" if check["ok"] else f"\n       -> {check['detail']}"))
    print("\nReadings (not judged):")
    for row in readings["jobs"]:
        print(f"  {row['id']} {row['kind']:8s} {row['workload']:5s} wall {row['wall_s']} s, prestage {row['prestage_ms']} ms (encode {row['encode_ms']}), cold load {row['cold_load_ms']} ms, "
              f"denoise {row['denoise_ms']} ms (median step {row['median_step_s']} s), core peak {row['core_peak_mb']} MB, board peak {row['board_peak_mib']} MiB, "
              f"bank {row['bank_budget_mb']} MB / {row['blocks_resident']} blocks, cancel/exit {row['core_exit']}")
    print(f"  cap {readings['cap_mb']} MB; {readings['shared_gpu_memory']}")
    print(f"  the runner's host-call list found: {readings['runner_host_scan']}")
    print(f"  gateway python: {readings['gateway_python']}")
    print(f"\n{'PASS' if not verdict.failed else 'FAIL'}: {len(verdict.checks)} checks, {len(verdict.failed)} failed")
    for c in verdict.failed:
        print(f"  FAILED [{c['group']}] {c['name']}: {c['detail']}")


# ------------------------------------------------------------------------------------------------ the self-test

def synthetic(tmp: Path, text_route: str = "worker", text_env: str | None = None, text_state: str = "e2e_verified") -> tuple[dict, dict, dict, Path, Path]:
    """A clean synthetic session, built inside tmp: a fake repository root (the baseline, the route table), the files the jobs left, the core's log.
    text_route "core" is the session of a baseline that declares the core's own Gemma 4 stage (the receipts then say where the text came from): text_env is
    the ZETHUS_GEMMA_CORE the stack ran with (None: unset, the product's default) and text_state the claim the core's ready line says for text.gemma4."""
    core_text = text_route == "core"
    repo = tmp / "repo"
    (repo / "tools" / "baselines").mkdir(parents=True)
    (repo / "backend" / "app" / "engine" / "ipc").mkdir(parents=True)
    session = tmp / "session"
    session.mkdir()
    base = json.loads((REPO / "tools" / "baselines" / "ltx25_distilled_sm120.json").read_text(encoding="utf-8"))
    if core_text:
        base["text_route"] = "core"
    ids_sha = "5a" * 32          # the prompt's token ids' digest, as the gateway, the core and the direct drive each say it
    base_path = repo / "tools" / "baselines" / "ltx25_distilled_sm120.json"
    base_path.write_text(json.dumps(base, indent=2), encoding="utf-8")
    table = {"version": 1, "minimum_qualification": "e2e_verified",
             "routes": [{"family": "ltx25_distilled", "capability_cell": "windows+gfx1100", "mode": "hybrid", "hybrid_components": ["text_encoder"],
                         "accepts": {"kind": "two_stage", "adapters": True}, "qualification": "e2e_verified", "reason": "x"}]}
    table_path = repo / "backend" / "app" / "engine" / "ipc" / "native_routes.json"
    table_path.write_text(json.dumps(table, indent=2), encoding="utf-8")
    added = {"family": "ltx25_distilled", "capability_cell": "linux+sm120+single", "mode": "hybrid", "hybrid_components": ["text_encoder"],
             "accepts": {"kind": "two_stage", "adapters": False}, "qualification": "e2e_verified", "max_stage2_tokens": 6656, "reason": "SESSION-LOCAL"}
    prov = copy.deepcopy(table)
    prov["routes"].append(added)
    prov_path = session / "native_routes.provisional.json"
    prov_path.write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")
    claim = {"schema": "zethus.qualification/1", "family": "ltx25_distilled", "state": "e2e_verified", "backend": "cuda", "cell": "linux+sm120+single",
             "receipts": ["outputs/receipts/x.json"], "note": "SESSION-LOCAL"}

    commit = "ab" * 20

    def latent(name: str, seed: int, count: int) -> dict:
        data = array("f", [((i * 7 + seed) % 13) / 13.0 - 0.4 for i in range(count)])
        header = json.dumps({"latent": {"dtype": "F32", "shape": [count], "data_offsets": [0, count * 4]}}).encode()
        path = session / f"{name}.safetensors"
        path.write_bytes(struct.pack("<Q", len(header)) + header + data.tobytes())
        return {"file": str(path), "sha256": sha256_file(path), "bytes": path.stat().st_size, "dtype": "F32", "shape": [count]}

    stage = {"short": {"stage1": latent("s1", 1, 240), "stage2": latent("s2", 2, 960)},
             "long": {"stage1": latent("l1", 3, 400), "stage2": latent("l2", 4, 1600)}}
    clips = {}
    for wl in ("short", "long"):
        cp = session / f"clip_{wl}.mp4"
        cp.write_bytes((wl * 100).encode())
        sv = base["workloads"][wl]["served"]
        clips[wl] = {"path": str(cp), "bytes": cp.stat().st_size, "sha256": sha256_file(cp),
                     "probe": {"streams": [{"codec_type": "video", "codec_name": "h264", "width": sv["width"], "height": sv["height"], "nb_frames": str(sv["frames_out"])},
                                           {"codec_type": "audio", "codec_name": "aac", "sample_rate": str(sv["audio_sample_rate"]), "channels": 2, "duration": "2.7"}],
                               "decode_exit": 0, "decode_stderr": ""}}
    text_sha = {"short": "11" * 32, "long": "11" * 32}
    comps = {"transformer": "native", "text_embedding_projection": "native", "video_connector": "native", "audio_connector": "native", "spatial_upscaler": "native",
             "video_vae": "native", "audio_vae": "native", "vocoder": "native", "text_encoder": "native" if core_text else "python_compatibility"}

    def result(wl: str, job_id: str, hit: bool) -> dict:
        served = base["workloads"][wl]["served"]
        return {"family": "ltx25_distilled", "execution_mode": "native" if core_text else "hybrid", "engine": "zethus-core", "qualification": "e2e_verified", "produced_media": True,
                "backend": {"name": "cuda", "vendor": "nvidia", "version": "0.1.0", "device": True}, "component_routes": comps,
                "hybrid_components": [] if core_text else ["text_encoder"],
                "width_out": served["width"], "height_out": served["height"], "frames_out": served["frames_out"], "audio_sample_rate": 48000, "audio_samples": 129120,
                "codec": "h264+aac", "file_size_bytes": clips[wl]["bytes"], "vram_dedicated_peak_mb": 8648.4, "bank_plan": {"tokens": served["stage2_tokens"], "cap_mb": 13458.0},
                "latents": stage[wl],
                **({"staged_text": {"source": "core_gemma4", "encoder_tokens": 30, "token_ids_sha256": ids_sha, "encoder_ms": 1450.0, "encoder_made_ms": 1.3,
                                    "encoder_load_ms": 930.0, "encoder_run_ms": 250.0, "hidden_states": {"shape": [1024, 3840, 49], "staged_rows": 30, "all_finite": True}},
                   "staging": {"family": "ltx25_distilled", "text_stage": "core_gemma4", "prompt": "p", "tokens": 30, "token_ids_sha256": ids_sha},
                   "prestage_breakdown": {"phases_ms": {"tokenize_ms": 650.0, "flush_ms": 95.0}, "subshares_ms": {}},
                   "timing": {"prestage_ms": 4220.0, "denoise_ms": 24000.0}, "phase_ms": {"core_text": 1450.0, "cold_load": 1200.0, "text_encode": 1570.0, "end_to_end": 36000.0}}
                   if core_text else
                   {"staged_text": {"hidden_states": {"shape": [1024, 3840, 49], "staged_rows": 30, "all_finite": True}},
                    "staging": {"text_hidden_states": {"sha256": text_sha[wl]}, "text_cache": {"hit": hit, "key": "k1"}},
                    "prestage_breakdown": {"phases_ms": {"encode_ms": 0.0 if hit else 19932.5}, "subshares_ms": {"encoder_load_ms": 8150.0}},
                    "staging_cleaned": True, "staging_released": {"removed": True}, "timing": {"prestage_ms": 100.0, "denoise_ms": 24000.0},
                    "phase_ms": {"cold_load": 2245.0}}), "resident_budget_mb": 9253, "blocks_resident": 12, "vram_resident_blocks_mb": 4440.9}

    health = {"capability_cell": "unknown", "gpu": "NVIDIA GeForce RTX 5070 Ti", "native_core": {"connected": True, "families": ["model.ltx25_distilled"]},
              "native_routes": {"minimum_qualification": "e2e_verified", "manifest": "native_routes.provisional.json"},
              "hardware": {"vendor": "NVIDIA", "backend": "cuda", "device": "NVIDIA GeForce RTX 5070 Ti", "vram_cap_mb": 13458},
              "limits": {"vram_cap_source": "card", "vram_shared_limit_mb": 0.0, "vram_dedicated_cap_mb": 13458}}
    jobs, core_lines, clock = [], [], 1000.0
    core_lines.append(json.dumps({"event": "core_ready", "pid": 4242, "commit": commit[:12], "backend": "cuda",
                                  "qualifications": {"ltx25_distilled": "e2e_verified", "h3_fl2va": "build_verified", **({"text.gemma4": text_state} if core_text else {})}}))
    for n in (1, 3):
        core_lines.append(f"[core] control session {n} opened (peer process 4343)")
        core_lines.append(f"[core] events session {n + 1} opened (peer process 4343)")
        core_lines.append(f"[core] control session {n} closed")
        core_lines.append(f"[core] events session {n + 1} closed")
    timeline_done = [[0.1, "cold_load", 0, 0], [2.0, "text_encode", 0, 800], [4.0, "denoise", 0, 800], [8.0, "denoise", 1, 6800], [20.0, "vae_decode", 11, 1900],
                     [25.0, "audio_vocoder", 11, 1900], [28.0, "export", 11, 1900]]
    timeline_cancel = [[0.1, "cold_load", 0, 0], [2.0, "text_encode", 0, 800], [4.0, "denoise", 0, 800], [8.0, "denoise", 3, 6800]]
    for i, item in enumerate(base["plan"]):
        wl = item["workload"]
        job_id = f"zethus_job_{i}"
        work = base["workloads"][wl]
        request = {k: work.get(k) for k in ("model_id", "prompt", "negative_prompt", "resolution", "frames", "seed", "steps")}
        job = {"id": item["id"], "kind": item["kind"], "workload": wl, "request": request, "post_status": 200, "job_id": job_id, "t_post": clock, "t_end": clock + 40,
               "wall_s": 40.0, "vram_events": {"count": 5, "violations": [], "shared_process_max_mb": 0.0, "dedicated_peak_mb": 8000.0, "last": {"core_guard": "unmeasured"}},
               "board": {"samples": 70, "peak_mib": 8900, "min_mib": 180, "before_mib": 181,
                         "series": [[0.0, 7500], [0.5, 650], [1.0, 181], [1.5, 181], [3.5, 5000], [4.0, 8900]]}, "host_before": {"mem_available_mb": 50000, "loadavg": [0.5, 0.4, 0.3]},
               "host_after": {"mem_available_mb": 49000, "loadavg": [1.5, 0.7, 0.4]}, "health_after": copy.deepcopy(health),
               "step_events": [{"phase": "cold_load", "step": 0, "steps": None, "t": 3.0}]}
        if item["kind"] == "complete":
            job["final_event"] = {"event": "job_completed", "job_id": job_id, "result": result(wl, job_id, hit=(item["id"] != "c1"))}
            job["clip"] = clips[wl]
            core_lines.append(f"[core] GENERATE {job_id} model '{work['model_id']}'")
            if core_text:
                core_lines.append(f"[core] job {job_id} core_text tokens=30 ids_sha256={ids_sha} layers_s=0.250 load_s=0.930 total_s=1.450")
            core_lines.append(f"[core] job {job_id} exit kind=completed marker_to_returned_ms=48.5 model_free_ms=15.3 model_frees=307 model_freed_mb=1923.4")
            core_lines.append(f"[core] job {job_id} device_memory " + json.dumps({"counted": True, "samples": 18, "peak_mb": 7937.7, "os": False, "timeline": timeline_done}))
        else:
            job["final_event"] = {"event": "job_cancelled", "job_id": job_id, "cancel_latency_ms": 59.3}
            job["cancel"] = {"requested_at_step": 3, "saw_step": 3, "http_status": 200, "http_body": {"status": "cancelled", "latency_ms": 0.6}}
            core_lines.append(f"[core] GENERATE {job_id} model '{work['model_id']}'")
            core_lines.append(f"[core] job {job_id} exit kind=cancelled flag_to_seen_ms=27.4 seen_to_returned_ms=31.1 flag_to_returned_ms=58.5 model_free_ms=27.4 model_frees=542 model_freed_mb=6893.6")
            core_lines.append(f"[core] job {job_id} device_memory " + json.dumps({"counted": True, "samples": 6, "peak_mb": 6901.1, "os": False, "timeline": timeline_cancel}))
        jobs.append(job)
        clock += 60
    (session / "core_stderr.log").write_text("\n".join(core_lines) + "\n", encoding="utf-8")
    legs = {"schema": LEGS_SCHEMA, "platform": "linux", "started": "2026-11-03T16:30:00+00:00", "ended": "2026-11-03T16:36:00+00:00",
            "baseline": {"path": "tools/baselines/ltx25_distilled_sm120.json", "sha256": sha256_file(base_path), "family": "ltx25_distilled", "cell": "linux+sm120+single",
                         "backend": "cuda", "bounds": base["bounds"]},
            "plan": base["plan"], "jobs": jobs, "errors": [],
            "code": {"commit": commit, "branch": "x", "tracked_dirty_before": [], "tracked_dirty_after": [], "commit_after": commit, "untracked_before": [],
                     "core_version": f"zethus-core 0.1.0 (git {commit[:12]}, native sources clean)", "core_sha256": "c" * 64, "cuda_plugin_sha256": "d" * 64,
                     "routes_sha256_after": sha256_file(table_path)},
            "tables": {"source": "provisional", "routes_path": str(prov_path), "routes_sha256": sha256_file(prov_path), "repo_routes_sha256": sha256_file(table_path),
                       "added_route": added, "added_claim": claim, "quals_dir": str(session / "qualifications")},
            "core": {"pid": 4242}, "gateway": {"pid": 4343}, "health_before": health, "alive_at_end": {"core": True, "gateway": True},
            "teardown": [{"name": "gateway", "exit_code": 0}, {"name": "core", "exit_code": 0}], "leftovers": [],
            "lease": {"agent": "a", "task": "t", "session_exit_code": 0, "timed_out": False},
            "card": {"name": "RTX 5070 Ti", "used_before_mib": 181, "used_after_mib": 183, "contexts_before": [], "contexts_after": []},
            "host_paged_allocation_scan": {"calls_searched": ["cudaMallocManaged", "cudaHostAlloc"], "found": ["native/backends/cuda/src/cuda_context.cpp: cudaHostAlloc"]},
            "host_memory_use": {"scope": ["native/backends/cuda"], "forbidden_tokens": ["cudaMallocManaged"], "forbidden_found": [],
                                "host_allocation_sites": [{"file": "native/backends/cuda/src/cuda_context.cpp", "line": 369, "flags": "cudaHostAllocDefault"}]},
            "text_cache": ({"family_dir": "Temp/ipc_text_cache/ltx25_distilled", "purged": [], "keys_after": []} if core_text else
                           {"family_dir": "Temp/ipc_text_cache/ltx25_distilled", "purged": [{"key": "k1", "bytes": 5}], "keys_after": ["k1"]}),
            "text_route": {"declared": "core" if core_text else "worker", "env_gemma_core": text_env if core_text else "0"},
            "gateway_python": {"torch": "2.15.0"}}
    refs = {wl: {"receipt": f"ref_{wl}.json", "ok": True, "verdict": "PASS", "runs": 2, "text_sha256": None if core_text else text_sha[wl],
                 "ids_count": 30 if core_text else None, "ids_sha256": ids_sha if core_text else None,
                 "stage1": [stage[wl]["stage1"]["sha256"]], "stage2": [stage[wl]["stage2"]["sha256"]]} for wl in ("short", "long")}
    return legs, refs, {}, session, repo


REPO_ROUTES_REL = Path("backend") / "app" / "engine" / "ipc" / "native_routes.json"
REPO_CLAIM_REL = Path("native") / "qualification" / "ltx25_distilled_cuda.json"
REPO_STAGE_CLAIM_REL = Path("native") / "qualification" / "stages" / "text_gemma4_cuda.json"


def repo_mode(legs: dict, session: Path) -> None:
    """Turn the clean synthetic record into that of a session that read the repository's own tables: the entry and the claim are committed in the
    fake repository, and the record names the table by its digest."""
    repo = session.parent / "repo"
    table_path = repo / REPO_ROUTES_REL
    table = json.loads(table_path.read_text(encoding="utf-8"))
    table["routes"].append(copy.deepcopy(legs["tables"]["added_route"]))
    table_path.write_text(json.dumps(table, indent=2), encoding="utf-8")
    claim_path = repo / REPO_CLAIM_REL
    claim_path.parent.mkdir(parents=True, exist_ok=True)
    claim = copy.deepcopy(legs["tables"]["added_claim"])
    claim["note"] = "COMMITTED"
    claim_path.write_text(json.dumps(claim, indent=2), encoding="utf-8")
    if (legs.get("text_route") or {}).get("declared") == "core":
        stage_path = repo / REPO_STAGE_CLAIM_REL
        stage_path.parent.mkdir(parents=True, exist_ok=True)
        stage_path.write_text(json.dumps({"schema": "zethus.qualification/1", "family": "text.gemma4", "state": "e2e_verified", "backend": claim["backend"],
                                          "cell": claim["cell"], "receipts": ["outputs/receipts/example.json"], "note": "COMMITTED"}, indent=2), encoding="utf-8")
    digest = sha256_file(table_path)
    legs["tables"] = {"source": "repo", "repo_routes_sha256": digest}
    legs["code"]["routes_sha256_after"] = digest
    legs["health_before"]["native_routes"]["manifest"] = REPO_ROUTES_REL.as_posix()


def self_test() -> int:
    failures = 0
    scratch = REPO / "Temp"
    scratch.mkdir(exist_ok=True)   # AGENTS.md rule 2: scratch lives under the tree's own Temp, never the system temp
    with tempfile.TemporaryDirectory(prefix="linux_cell_check_", dir=scratch) as tmp_name:
        tmp = Path(tmp_name)
        legs, refs, clips, session, repo = synthetic(tmp)
        verdict, _ = judge(legs, session, refs, clips, repo)
        if verdict.failed:
            print("SELF-TEST FAIL: the clean synthetic session does not pass:")
            for c in verdict.failed:
                print(f"  [{c['group']}] {c['name']}: {c['detail']}")
            return 1
        print(f"clean session: PASS ({len(verdict.checks)} checks)")

        with tempfile.TemporaryDirectory(prefix="linux_cell_repo_", dir=scratch) as clean_tmp:
            legs_r, refs_r, clips_r, session_r, repo_r = synthetic(Path(clean_tmp))
            repo_mode(legs_r, session_r)
            verdict_r, _ = judge(legs_r, session_r, refs_r, clips_r, repo_r)
            if verdict_r.failed:
                print("SELF-TEST FAIL: the clean synthetic session on the repository's own tables does not pass:")
                for c in verdict_r.failed:
                    print(f"  [{c['group']}] {c['name']}: {c['detail']}")
                return 1
            print(f"clean session on the repository's own tables: PASS ({len(verdict_r.checks)} checks)")

        with tempfile.TemporaryDirectory(prefix="linux_cell_desktop_", dir=scratch) as desk_tmp:
            legs_d, refs_d, clips_d, session_d, repo_d = synthetic(Path(desk_tmp))
            desktop = {"pid": 396127, "name": "/snap/obsidian/72/app/obsidian --type=gpu-process --no-sandbox", "used_mib": 39}
            legs_d["card"]["contexts_before"] = [desktop]
            legs_d["card"]["contexts_after"] = [dict(desktop, used_mib=41)]       # the desktop app is on the card before the session, and after it
            verdict_d, _ = judge(legs_d, session_d, refs_d, clips_d, repo_d)
            if verdict_d.failed:
                print("SELF-TEST FAIL: the clean synthetic session beside a desktop app's compute context does not pass:")
                for c in verdict_d.failed:
                    print(f"  [{c['group']}] {c['name']}: {c['detail']}")
                return 1
            print(f"clean session beside a desktop app's compute context: PASS ({len(verdict_d.checks)} checks)")

        with tempfile.TemporaryDirectory(prefix="linux_cell_contexts_", dir=scratch) as ctx_tmp:
            legs_c, refs_c, clips_c, session_c, repo_c = synthetic(Path(ctx_tmp))
            for j_ in legs_c["jobs"][1:]:      # long-lived CUDA contexts (the core's, the worker's warm encoder's) came up with the first job and sit on the card between the others
                j_["board"]["series"] = [[0.0, 7500], [0.5, 1100], [1.0, 1050], [1.5, 1050], [3.5, 5000], [4.0, 8900]]
            verdict_c, _ = judge(legs_c, session_c, refs_c, clips_c, repo_c)
            if verdict_c.failed:
                print("SELF-TEST FAIL: the clean synthetic session whose later jobs sit above the first one's level (long-lived CUDA contexts) does not pass:")
                for c in verdict_c.failed:
                    print(f"  [{c['group']}] {c['name']}: {c['detail']}")
                return 1
            print(f"clean session with long-lived contexts on the card between jobs: PASS ({len(verdict_c.checks)} checks)")

        with tempfile.TemporaryDirectory(prefix="linux_cell_core_", dir=scratch) as core_tmp:
            legs_k, refs_k, clips_k, session_k, repo_k = synthetic(Path(core_tmp), "core")
            verdict_k, _ = judge(legs_k, session_k, refs_k, clips_k, repo_k)
            if verdict_k.failed:
                print("SELF-TEST FAIL: the clean synthetic session of a baseline that declares the core's own text stage does not pass:")
                for c in verdict_k.failed:
                    print(f"  [{c['group']}] {c['name']}: {c['detail']}")
                return 1
            print(f"clean session on the core's own text stage (the product's default, the stage claimed): PASS ({len(verdict_k.checks)} checks)")

        with tempfile.TemporaryDirectory(prefix="linux_cell_corerepo_", dir=scratch) as corerepo_tmp:
            legs_q, refs_q, clips_q, session_q, repo_q = synthetic(Path(corerepo_tmp), "core")
            repo_mode(legs_q, session_q)
            verdict_q, _ = judge(legs_q, session_q, refs_q, clips_q, repo_q)
            if verdict_q.failed:
                print("SELF-TEST FAIL: the clean synthetic core-text session on the repository's own tables (the stage's committed claim) does not pass:")
                for c in verdict_q.failed:
                    print(f"  [{c['group']}] {c['name']}: {c['detail']}")
                return 1
            print(f"clean session on the core's own text stage on the repository's own tables: PASS ({len(verdict_q.checks)} checks)")

        with tempfile.TemporaryDirectory(prefix="linux_cell_corefix_", dir=scratch) as forced_tmp:
            legs_f, refs_f, clips_f, session_f, repo_f = synthetic(Path(forced_tmp), "core", text_env="1", text_state="build_verified")
            verdict_f, _ = judge(legs_f, session_f, refs_f, clips_f, repo_f)
            if verdict_f.failed:
                print("SELF-TEST FAIL: the clean synthetic core-text session that forced the stage on (ZETHUS_GEMMA_CORE=1, the stage not yet claimed) does not pass:")
                for c in verdict_f.failed:
                    print(f"  [{c['group']}] {c['name']}: {c['detail']}")
                return 1
            print(f"clean session on the core's own text stage, forced on before any claim: PASS ({len(verdict_f.checks)} checks)")

        def job(legs_, jid):
            return next(j for j in legs_["jobs"] if j["id"] == jid)

        def mut_dirty(l, r, s):
            l["code"]["tracked_dirty_before"] = [" M native/x.cpp"]

        def mut_commit_moved(l, r, s):
            l["code"]["commit_after"] = "cd" * 20

        def mut_core_dirty(l, r, s):
            l["code"]["core_version"] = "zethus-core 0.1.0 (git abababababab, native sources dirty)"

        def mut_route_extra(l, r, s):
            p = Path(l["tables"]["routes_path"])
            d = json.loads(p.read_text())
            d["routes"][0]["qualification"] = "build_verified"
            p.write_text(json.dumps(d, indent=2) + "\n")

        def mut_request(l, r, s):
            job(l, "c2")["request"]["seed"] = 99

        def mut_legacy(l, r, s):
            job(l, "c1")["final_event"]["result"]["execution_mode"] = "python"

        def mut_encoder_native(l, r, s):
            job(l, "c1")["final_event"]["result"]["component_routes"]["text_encoder"] = "native"

        def mut_below_min(l, r, s):
            job(l, "c3")["final_event"]["result"]["qualification"] = "graph_verified"

        def mut_c1_hit(l, r, s):
            job(l, "c1")["final_event"]["result"]["staging"]["text_cache"]["hit"] = True

        def mut_c2_miss(l, r, s):
            job(l, "c2")["final_event"]["result"]["staging"]["text_cache"]["hit"] = False

        def mut_ref_differs(l, r, s):
            r["long"]["stage2"] = ["ff" * 32]

        def mut_latent_altered(l, r, s):
            p = Path(job(l, "c2")["final_event"]["result"]["latents"]["stage1"]["file"])
            raw = bytearray(p.read_bytes())
            raw[-1] ^= 0x7F
            p.write_bytes(bytes(raw))

        def mut_nan(l, r, s):
            p = Path(job(l, "c1")["final_event"]["result"]["latents"]["stage2"]["file"])
            raw = bytearray(p.read_bytes())
            raw[-4:] = struct.pack("<f", float("nan"))
            p.write_bytes(bytes(raw))
            for jid in ("c1", "c2", "c5"):
                info = job(l, jid)["final_event"]["result"]["latents"]["stage2"]
                info["sha256"] = sha256_file(p)

        def mut_peak(l, r, s):
            job(l, "c3")["final_event"]["result"]["vram_dedicated_peak_mb"] = 14000.0

        def mut_cancel_slow(l, r, s):
            job(l, "c4")["final_event"]["cancel_latency_ms"] = 300.0

        def mut_cancel_core_slow(l, r, s):
            lines = (s / "core_stderr.log").read_text().replace("flag_to_returned_ms=58.5", "flag_to_returned_ms=400.0")
            (s / "core_stderr.log").write_text(lines)

        def mut_cancel_clip(l, r, s):
            job(l, "c4")["clip"] = {"path": "x", "bytes": 1, "sha256": "e" * 64}

        def mut_leftover(l, r, s):
            l["leftovers"] = ["4545 python -m uvicorn app.main:app --port 31199"]

        def mut_leak(l, r, s):
            l["card"]["used_after_mib"] = 5000

        def mut_back_to_a_higher_level(l, r, s):
            for j_ in l["jobs"][1:]:           # the card sits at 1,050 MiB between the jobs (long-lived contexts) ...
                j_["board"]["series"] = [[0.0, 7500], [0.5, 1100], [1.0, 1050], [1.5, 1050], [3.5, 5000], [4.0, 8900]]
            job(l, "c5")["board"]["series"] = [[0.0, 7500], [0.5, 2300], [1.0, 2300], [1.5, 2300], [3.5, 5000], [4.0, 8900]]   # ... and the cancelled job left 1,250 MiB of it behind

        def mut_judged_against_itself(l, r, s):
            for j_ in l["jobs"][1:4]:          # the jobs before the cancel carry no board readings, so the level the card sat at is the first job's starting one ...
                j_["board"]["series"] = []
            job(l, "c5")["board"]["series"] = [[0.0, 8009], [0.5, 8009], [1.0, 8009], [1.5, 8009], [3.5, 8009]]   # ... and the card never came back

        def mut_context_left(l, r, s):
            desktop = {"pid": 396127, "name": "obsidian --type=gpu-process", "used_mib": 39}
            l["card"]["contexts_before"] = [desktop]
            l["card"]["contexts_after"] = [desktop, {"pid": 4242, "name": "zethus-core serve", "used_mib": 300}]   # a context that was not there at the start

        def mut_contexts_unrecorded(l, r, s):
            del l["card"]["contexts_after"]

        def mut_two_cores(l, r, s):
            lines = (s / "core_stderr.log").read_text().splitlines()
            lines.insert(5, lines[0])
            (s / "core_stderr.log").write_text("\n".join(lines) + "\n")

        def mut_error(l, r, s):
            l["errors"] = ["c5 did not end as planned"]

        def mut_no_exit_line(l, r, s):
            text = (s / "core_stderr.log").read_text().splitlines()
            (s / "core_stderr.log").write_text("\n".join(x for x in text if "zethus_job_3 exit" not in x) + "\n")

        def mut_partial_plan(l, r, s):
            l["plan"] = l["plan"][:3]
            l["jobs"] = l["jobs"][:3]

        def mut_shared(l, r, s):
            job(l, "c1")["vram_events"]["shared_process_max_mb"] = 900.0

        def mut_text_differs(l, r, s):
            job(l, "c5")["final_event"]["result"]["staging"]["text_hidden_states"]["sha256"] = "22" * 32

        def mut_clip_differs(l, r, s):
            job(l, "c5")["clip"] = {**job(l, "c5")["clip"], "sha256": "33" * 32}

        def mut_host_paged(l, r, s):
            l["host_memory_use"]["forbidden_found"] = ["native/backends/cuda/src/x.cu:12: cudaMallocManaged"]

        def mut_host_mapped(l, r, s):
            l["host_memory_use"]["host_allocation_sites"][0]["flags"] = "cudaHostAllocMapped"

        def mut_host_second(l, r, s):
            l["host_memory_use"]["host_allocation_sites"].append({"file": "native/backends/cuda/src/x.cpp", "line": 9, "flags": "cudaHostAllocDefault"})

        def mut_cache_not_emptied(l, r, s):
            l["text_cache"].pop("purged")

        def mut_cache_extra(l, r, s):
            l["text_cache"]["keys_after"] = ["k1", "stranger"]

        def mut_clip_undecodable(l, r, s):
            job(l, "c2")["clip"]["probe"]["decode_exit"] = 1
            job(l, "c2")["clip"]["probe"]["decode_stderr"] = "moov atom not found"

        def mut_clip_frames(l, r, s):
            job(l, "c3")["clip"]["probe"]["streams"][0]["nb_frames"] = "60"

        def mut_clip_no_audio(l, r, s):
            job(l, "c1")["clip"]["probe"]["streams"] = job(l, "c1")["clip"]["probe"]["streams"][:1]

        def mut_card_not_back(l, r, s):
            job(l, "c5")["board"]["series"] = [[0.0, 8009], [0.5, 8009], [1.0, 8009], [1.5, 8009], [3.5, 8009]]

        def mut_back_too_late(l, r, s):
            job(l, "c5")["board"]["series"] = [[0.0, 8009], [1.0, 8009], [3.5, 8009], [4.0, 181]]

        def mut_timeout(l, r, s):
            l["lease"]["timed_out"] = True

        def mut_untracked(l, r, s):
            l["code"]["untracked_before"] = ["native/tools/gateway_session/new_tool.py"]

        def mut_session_leak(l, r, s):
            lines = (s / "core_stderr.log").read_text().splitlines()
            extra = [f"[core] control session {n} opened (peer process 4343)" for n in range(50, 56)]
            (s / "core_stderr.log").write_text("\n".join(lines[:5] + extra + lines[5:]) + "\n")

        def mut_refused(l, r, s):
            lines = (s / "core_stderr.log").read_text().splitlines()
            lines.insert(6, "[core] control connection refused: 8 sessions are already open")
            (s / "core_stderr.log").write_text("\n".join(lines) + "\n")

        def mut_core_not_seen(l, r, s):
            job(l, "c3")["health_after"]["native_core"]["connected"] = False

        def mut_wrong_card(l, r, s):
            l["health_before"]["hardware"]["backend"] = "rocm"

        def mut_worker_under_core_env(l, r, s):
            l["text_route"]["env_gemma_core"] = "1"      # a worker baseline whose stack had the opt-in on: its hybrid receipts would be a different route's

        mutants = [
            ("a dirty tracked tree before the session", mut_dirty, "tracked tree"), ("the commit moved during the session", mut_commit_moved, "tracked tree"),
            ("a core that says its sources were dirty", mut_core_dirty, "clean sources"), ("a route table that differs from the repository's beyond the entry", mut_route_extra, "plus the one entry"),
            ("a job that is not the frozen request", mut_request, "frozen"), ("a job that ran on the legacy route", mut_legacy, "ran on the zethus core"),
            ("a native text encoder", mut_encoder_native, "text encoder in the worker"), ("a stamp below the minimum", mut_below_min, "stamped at or above"),
            ("a cold first job that hit the cache", mut_c1_hit, "text-cache miss"), ("a second job that missed the cache", mut_c2_miss, "text-cache hit"),
            ("latents that are not the reference's", mut_ref_differs, "reference's bytes"), ("a latent file altered after the record", mut_latent_altered, "on disk, the digest"),
            ("a latent with a NaN in it", mut_nan, "on disk, the digest"), ("a peak above the cap", mut_peak, "under the cap"),
            ("a cancel the gateway reports too slow", mut_cancel_slow, "gateway's own cancel figure"), ("a cancel the core reports too slow", mut_cancel_core_slow, "core's own figure"),
            ("a cancelled job that produced a clip", mut_cancel_clip, "ended cancelled, no clip"), ("a process left running", mut_leftover, "nothing of the session is left"),
            ("a card that did not give its memory back", mut_leak, "back within 300 MiB"), ("a core that restarted", mut_two_cores, "one core process"),
            ("a cancel that gave its memory back only to a level above where the card sat between jobs", mut_back_to_a_higher_level, "given the cancelled job's memory back"),
            ("a cancel held to its own readings: the jobs before it carry none and the card never came back", mut_judged_against_itself, "given the cancelled job's memory back"),
            ("a compute context the session left on the card", mut_context_left, "back within 300 MiB"),
            ("a record without the card's contexts after the session", mut_contexts_unrecorded, "back within 300 MiB"),
            ("a recorded error", mut_error, "names no error"), ("a job with no exit line in the core's log", mut_no_exit_line, "exit line of the expected kind"),
            ("a partial plan", mut_partial_plan, "whole plan"),
            ("a shared-memory reading above zero", mut_shared, "violation event"), ("a different staged text in the last job", mut_text_differs, "same text bytes"),
            ("a different clip after the cancel", mut_clip_differs, "byte-identical"), ("a plugin that calls managed allocation", mut_host_paged, "no managed-memory"),
            ("a staging ring mapped into the device's address space", mut_host_mapped, "one host allocation"), ("a second host allocation site", mut_host_second, "one host allocation"),
            ("a session that did not empty the text cache", mut_cache_not_emptied, "empty text cache"), ("an entry in the cache the plan did not make", mut_cache_extra, "empty text cache"),
            ("a clip file that does not decode", mut_clip_undecodable, "decodes without an error"),
            ("a clip whose container holds other than the baseline's frames", mut_clip_frames, "decodes without an error"),
            ("a clip with no audio stream", mut_clip_no_audio, "decodes without an error"),
            ("a card that never gave the cancelled job's memory back", mut_card_not_back, "given the cancelled job's memory back"),
            ("a card that gave it back only after the next job began to load", mut_back_too_late, "given the cancelled job's memory back"),
            ("a session that timed out", mut_timeout, "exited 0 without a timeout"), ("an untracked source file in the tree", mut_untracked, "no untracked file"),
            ("a core that held nine control sessions at once", mut_session_leak, "never held more than 4"), ("a refused control connection", mut_refused, "refused none"),
            ("a gateway that lost the core after a job", mut_core_not_seen, "saw a connected core"), ("a worker that reports an AMD card", mut_wrong_card, "derives from its report"),
            ("a worker baseline whose stack ran with ZETHUS_GEMMA_CORE=1", mut_worker_under_core_env, "worker's text pre-stage (ZETHUS_GEMMA_CORE"),
        ]
        # The same faults, on a record of a session that read the repository's own tables (the permanent state of a promotion).
        def edit_table(l, s, edit, keep_digest=True):
            path = s.parent / "repo" / REPO_ROUTES_REL
            doc = json.loads(path.read_text(encoding="utf-8"))
            edit(next(r for r in doc["routes"] if r["capability_cell"] == "linux+sm120+single"), doc)
            path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
            if keep_digest:   # as if the session had run under the edited table; the digest of an edit made later is left stale
                l["tables"]["repo_routes_sha256"] = l["code"]["routes_sha256_after"] = sha256_file(path)

        def edit_claim(s, edit):
            path = s.parent / "repo" / REPO_CLAIM_REL
            doc = json.loads(path.read_text(encoding="utf-8"))
            edit(doc)
            path.write_text(json.dumps(doc, indent=2), encoding="utf-8")

        def mut_repo_ceiling_raised(l, r, s):
            edit_table(l, s, lambda e, d: e.__setitem__("max_stage2_tokens", 9000))

        def mut_repo_ceiling_gone(l, r, s):
            edit_table(l, s, lambda e, d: e.pop("max_stage2_tokens"))

        def mut_repo_adapters(l, r, s):
            edit_table(l, s, lambda e, d: e["accepts"].__setitem__("adapters", True))

        def mut_repo_entry_gone(l, r, s):
            edit_table(l, s, lambda e, d: d["routes"].remove(e))

        def mut_repo_entry_low(l, r, s):
            edit_table(l, s, lambda e, d: e.__setitem__("qualification", "build_verified"))

        def mut_repo_table_edited_later(l, r, s):
            edit_table(l, s, lambda e, d: e.__setitem__("reason", "edited after the session"), keep_digest=False)

        def mut_repo_claim_low(l, r, s):
            edit_claim(s, lambda d: d.__setitem__("state", "build_verified"))

        def mut_repo_claim_other_cell(l, r, s):
            edit_claim(s, lambda d: d.__setitem__("cell", "windows+gfx1100"))

        def mut_repo_claim_gone(l, r, s):
            (s.parent / "repo" / REPO_CLAIM_REL).unlink()

        repo_mutants = [
            ("a repository entry whose ceiling is above the baseline's", mut_repo_ceiling_raised, "stage-2 ceiling"),
            ("a repository entry with no ceiling", mut_repo_ceiling_gone, "stage-2 ceiling"),
            ("a repository entry that takes adapters", mut_repo_adapters, "stage-2 ceiling"),
            ("a repository table with no entry for the cell", mut_repo_entry_gone, "carries this family's entry"),
            ("a repository entry stamped below the minimum", mut_repo_entry_low, "carries this family's entry"),
            ("a repository table edited after the session ran", mut_repo_table_edited_later, "still the file the session ran under"),
            ("a repository claim below the minimum", mut_repo_claim_low, "carries this family's claim"),
            ("a repository claim for another cell", mut_repo_claim_other_cell, "carries this family's claim"),
            ("no repository claim file", mut_repo_claim_gone, "carries this family's claim"),
        ]
        # The faults of a session of a baseline that declares the core's own text stage: each way the record would not prove that the text was the core's.
        def edit_core_log(s, edit):
            path = s / "core_stderr.log"
            path.write_text("\n".join(edit(line) for line in path.read_text().splitlines()) + "\n")

        def res_of(l, jid):
            return job(l, jid)["final_event"]["result"]

        def mut_core_mode_hybrid(l, r, s):
            res_of(l, "c1")["execution_mode"] = "hybrid"

        def mut_core_encoder_in_worker(l, r, s):
            res_of(l, "c1")["component_routes"]["text_encoder"] = "python_compatibility"

        def mut_core_component_left(l, r, s):
            res_of(l, "c3")["hybrid_components"] = ["text_encoder"]

        def mut_core_source_staged(l, r, s):
            res_of(l, "c1")["staged_text"]["source"] = "staged_file"

        def mut_core_cache_used(l, r, s):
            res_of(l, "c2")["staging"]["text_cache"] = {"hit": True, "key": "k1"}

        def mut_core_gateway_ids(l, r, s):
            res_of(l, "c5")["staging"]["token_ids_sha256"] = "77" * 32

        def mut_core_receipt_ids(l, r, s):
            res_of(l, "c5")["staged_text"]["token_ids_sha256"] = "88" * 32

        def mut_core_log_ids(l, r, s):
            edit_core_log(s, lambda line: line.replace("5a" * 32, "99" * 32) if "zethus_job_2 core_text" in line else line)

        def mut_core_reference_ids(l, r, s):
            r["long"]["ids_sha256"] = "66" * 32

        def mut_core_reference_without_ids(l, r, s):
            r["short"]["ids_sha256"], r["short"]["ids_count"] = None, None

        def mut_core_no_text_line(l, r, s):
            path = s / "core_stderr.log"
            path.write_text("\n".join(x for x in path.read_text().splitlines() if "zethus_job_1 core_text" not in x) + "\n")

        def mut_core_token_count(l, r, s):
            res_of(l, "c1")["staging"]["tokens"] = 31

        def mut_core_stub_encode(l, r, s):
            res_of(l, "c1")["staged_text"].update({"encoder_ms": 12.0, "encoder_load_ms": 1.0, "encoder_run_ms": 1.0})

        def mut_core_phase_is_not_the_stage(l, r, s):
            res_of(l, "c1")["phase_ms"]["core_text"] = 300.0

        def mut_core_prestage_without_the_stage(l, r, s):
            res_of(l, "c1")["timing"]["prestage_ms"] = 2770.0

        def mut_core_wall_too_short(l, r, s):
            job(l, "c1")["wall_s"] = 30.0          # the pipeline's own clock says 36 s, and the stage came before it

        def mut_core_worker_encoded(l, r, s):
            res_of(l, "c1")["prestage_breakdown"]["phases_ms"]["encode_ms"] = 9000.0

        def mut_core_cache_entry_made(l, r, s):
            l["text_cache"]["keys_after"] = ["k1"]

        def mut_core_cache_not_emptied(l, r, s):
            l["text_cache"].pop("purged")

        def mut_core_env_off(l, r, s):
            l["text_route"]["env_gemma_core"] = "0"

        def mut_core_declared_worker(l, r, s):
            l["text_route"]["declared"] = "worker"

        def mut_core_route_unrecorded(l, r, s):
            del l["text_route"]

        def mut_core_env_other(l, r, s):
            l["text_route"]["env_gemma_core"] = "0"

        def mut_core_claim_below(l, r, s):
            edit_core_log(s, lambda line: line.replace('"text.gemma4": "e2e_verified"', '"text.gemma4": "build_verified"'))

        def mut_core_claim_unsaid(l, r, s):
            edit_core_log(s, lambda line: line.replace(', "text.gemma4": "e2e_verified"', ""))

        def mut_core_latents_differ(l, r, s):
            r["short"]["stage1"] = ["ee" * 32]

        core_mutants = [
            ("a completion that says hybrid under a core-text baseline", mut_core_mode_hybrid, "ran on the zethus core, native"),
            ("a text encoder still in the worker", mut_core_encoder_in_worker, "text encoder on the core as well"),
            ("a component the route left in the worker", mut_core_component_left, "text encoder on the core as well"),
            ("a text that came from a staged file", mut_core_source_staged, "text came from the core's own encoder"),
            ("a text-cache block on the core's route", mut_core_cache_used, "text came from the core's own encoder"),
            ("a gateway that sent other ids than the core received", mut_core_gateway_ids, "one prompt"),
            ("a core receipt that names other ids", mut_core_receipt_ids, "one prompt"),
            ("a core log line that names other ids", mut_core_log_ids, "one prompt"),
            ("a direct-drive reference conditioned on other ids", mut_core_reference_ids, "one prompt"),
            ("a reference that does not say its ids", mut_core_reference_without_ids, "one prompt"),
            ("a job with no core_text line in the core's log", mut_core_no_text_line, "states are finite, and the rows"),
            ("a token count the gateway and the core disagree on", mut_core_token_count, "states are finite, and the rows"),
            ("a text stage the stopwatch did not see (12 ms)", mut_core_stub_encode, "stopwatch saw an encode"),
            ("a core_text phase that is not the stage's own time", mut_core_phase_is_not_the_stage, "receipt's phases hold the stage"),
            ("a prestage that leaves the stage out", mut_core_prestage_without_the_stage, "receipt's phases hold the stage"),
            ("a job whose wall is shorter than its pipeline and the stage before it", mut_core_wall_too_short, "receipt's phases hold the stage"),
            ("an encode the worker's pre-stage made", mut_core_worker_encoded, "tokenised the prompt itself"),
            ("an entry the route left in the text cache", mut_core_cache_entry_made, "left it empty"),
            ("a session that did not empty the text cache first", mut_core_cache_not_emptied, "left it empty"),
            ("a stack that ran without ZETHUS_GEMMA_CORE=1", mut_core_env_off, "declared text route"),
            ("a record that declares the worker's route under a core baseline", mut_core_declared_worker, "declared text route"),
            ("a record that names no text route", mut_core_route_unrecorded, "declared text route"),
            ("a stack that ran with ZETHUS_GEMMA_CORE=0 under a core baseline", mut_core_env_other, "declared text route"),
            ("a core whose claim for the text stage is below the minimum, the stage left to the default", mut_core_claim_below, "claim for its text stage"),
            ("a core whose ready line says nothing of the text stage, the stage left to the default", mut_core_claim_unsaid, "claim for its text stage"),
            ("latents that are not the core-text reference's", mut_core_latents_differ, "reference's bytes"),
        ]
        for name, mutate, needle in core_mutants:
            with tempfile.TemporaryDirectory(prefix="linux_cell_coremut_", dir=scratch) as mut_tmp:
                legs2, refs2, clips2, session2, repo2 = synthetic(Path(mut_tmp), "core")
                mutate(legs2, refs2, session2)
                verdict2, _ = judge(legs2, session2, refs2, clips2, repo2)
                hit = [c for c in verdict2.failed if needle.lower() in c["name"].lower()]
                if not verdict2.failed or not hit:
                    failures += 1
                    print(f"  NOT CAUGHT: {name} (wanted a failed check naming '{needle}'; failed: {[c['name'][:50] for c in verdict2.failed][:4]})")
                else:
                    print(f"  caught: {name}")

        def edit_stage_claim(s, edit):
            path = s.parent / "repo" / REPO_STAGE_CLAIM_REL
            doc = json.loads(path.read_text(encoding="utf-8"))
            edit(doc)
            path.write_text(json.dumps(doc, indent=2), encoding="utf-8")

        def mut_stage_claim_low(l, r, s):
            edit_stage_claim(s, lambda d: d.__setitem__("state", "build_verified"))

        def mut_stage_claim_other_cell(l, r, s):
            edit_stage_claim(s, lambda d: d.__setitem__("cell", "windows+gfx1100"))

        def mut_stage_claim_other_backend(l, r, s):
            edit_stage_claim(s, lambda d: d.__setitem__("backend", "hip"))

        def mut_stage_claim_no_receipt(l, r, s):
            edit_stage_claim(s, lambda d: d.__setitem__("receipts", []))

        def mut_stage_claim_gone(l, r, s):
            (s.parent / "repo" / REPO_STAGE_CLAIM_REL).unlink()

        stage_mutants = [
            ("a repository stage claim below the minimum", mut_stage_claim_low, "text stage claim"),
            ("a repository stage claim for another cell", mut_stage_claim_other_cell, "text stage claim"),
            ("a repository stage claim for another backend", mut_stage_claim_other_backend, "text stage claim"),
            ("a repository stage claim that cites no receipt", mut_stage_claim_no_receipt, "text stage claim"),
            ("no repository stage claim file", mut_stage_claim_gone, "text stage claim"),
        ]
        for name, mutate, needle in stage_mutants:
            with tempfile.TemporaryDirectory(prefix="linux_cell_stagemut_", dir=scratch) as mut_tmp:
                legs2, refs2, clips2, session2, repo2 = synthetic(Path(mut_tmp), "core")
                repo_mode(legs2, session2)
                mutate(legs2, refs2, session2)
                verdict2, _ = judge(legs2, session2, refs2, clips2, repo2)
                hit = [c for c in verdict2.failed if needle.lower() in c["name"].lower()]
                if not verdict2.failed or not hit:
                    failures += 1
                    print(f"  NOT CAUGHT: {name} (wanted a failed check naming '{needle}'; failed: {[c['name'][:50] for c in verdict2.failed][:4]})")
                else:
                    print(f"  caught: {name}")

        for name, mutate, needle, on_repo_tables in [(*m, False) for m in mutants] + [(*m, True) for m in repo_mutants]:
            with tempfile.TemporaryDirectory(prefix="linux_cell_mut_", dir=scratch) as mut_tmp:
                legs2, refs2, clips2, session2, repo2 = synthetic(Path(mut_tmp))
                if on_repo_tables:
                    repo_mode(legs2, session2)
                mutate(legs2, refs2, session2)
                verdict2, _ = judge(legs2, session2, refs2, clips2, repo2)
                hit = [c for c in verdict2.failed if needle.lower() in c["name"].lower()]
                if not verdict2.failed or not hit:
                    failures += 1
                    print(f"  NOT CAUGHT: {name} (wanted a failed check naming '{needle}'; failed: {[c['name'][:50] for c in verdict2.failed][:4]})")
                else:
                    print(f"  caught: {name}")
    print(f"SELF-TEST {'PASS' if failures == 0 else 'FAIL'}: {len(mutants) + len(repo_mutants) + len(core_mutants) + len(stage_mutants)} faults, {failures} not caught")
    return 0 if failures == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--legs")
    ap.add_argument("--reference", action="append", default=[], help="WORKLOAD=RECEIPT of the direct-drive run (cuda_ltx25_distilled_run_test)")
    ap.add_argument("--reference-clip", action="append", default=[], help="WORKLOAD=FILE: the clip the direct-drive run kept")
    ap.add_argument("--no-receipt", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    if not args.legs:
        ap.error("--legs is required (or --self-test)")
    legs_path = Path(args.legs).resolve()
    legs = json.loads(legs_path.read_text(encoding="utf-8"))
    pairs = [item.split("=", 1) for item in args.reference] or [[k, v] for k, v in (legs.get("references") or {}).items()]
    references = {wl: read_reference(ref, REPO) for wl, ref in pairs}
    reference_clips = dict(item.split("=", 1) for item in args.reference_clip)
    verdict, readings = judge(legs, legs_path.parent, references, reference_clips, REPO)
    print_report(verdict, readings)
    if not args.no_receipt:
        path = write_receipt(legs, legs_path, verdict, readings, references, REPO)
        print(f"\nreceipt {path.relative_to(REPO)}")
    return 0 if not verdict.failed else 1


if __name__ == "__main__":
    sys.exit(main())

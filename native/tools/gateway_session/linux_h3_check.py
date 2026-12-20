#!/usr/bin/env python3
"""CPU-only: the record of the first gateway session of MiniMax H3 (FastH3 Omni, FL2VA, Eros) on a Linux cell (NVIDIA CUDA or AMD HIP), held to what the claim for that cell has to say.

linux_cell_session.py ran the plan of the baseline (tools/baselines/h3_fasth3_omni_sm120.json on the CUDA cell, h3_fasth3_omni_gfx1201.json on the HIP one) through
the product's own gateway, its Python worker's text pre-stage and post-stage (the Qwen3-VL encoder, the two VAEs, the mux) and the core (the token refiner, the
50-block transformer, the Euler sampler, the sparse attention), on one card; this file reads what it recorded (legs.json, the core's own log beside it, the files
the jobs left on disk: the clip and the output latents the gateway kept for it) and decides whether that record is the proof the claim names. It does not promote
the family and does not edit the route table or the claim: that is the owner's edit after the receipt passes. It prints the readings (never judged) after the verdict.

What differs between the two backends is the profile of linux_cell_check.py (PROFILES, profile_of): the vendor words, the key the plugin is hashed under, the one host
allocation the plugin may make, the claim file's name, the receipt's tag, and, on the AMD cell, the spill rule of group 7 (amdgpu's evicted-VRAM figure of every
process must read 0.0 and the gateway's own guard must have judged that same figure live). Nothing else is different: one judge, two profiles.

The plan (c1 .. c3, the baseline's): a cold completion (the worker's text pre-stage encodes), a cancel at denoise step 3, a completion after the cancel
(the text cache hits). The sibling of linux_cell_check.py (the LTX family on this cell) and of h3_cell_check.py (this family on the AMD cell); the
measurement of two latents is native/tools/h3_latent_compare.py's own, the bounds are the baseline's.

Judged (a red makes the session FAIL; each is a way the claim would not be what it says):

    1. provenance: the record names the commit, the tracked tree under backend/, native/ and tools/ was clean before and after (and no untracked file
       there) and the commit did not move, the core binary says it was built from clean sources at that commit, and the core's own core_ready line agrees
    2. the route and the claim: the gateway read either the repository's own table and claims (--use-repo-tables) or a session copy that differs from
       them in the one entry and the one claim under test and in nothing else; the repository's table did not change while the session ran; the core
       loaded a claim for this family at or above the route's minimum for the profile's backend
    3. the plan ran: exactly the baseline's plan, each job the baseline's frozen request, accepted, ended as planned, one core process for all of them,
       the core and the gateway both alive at the end, no recorded error, no process of the session left after the teardown
    4. the hybrid route on the core: every completion ran on the zethus core for this family (execution_mode hybrid, the profile's backend and vendor,
       device), the transformer native and the text encoder and the two VAEs in the worker (the baseline's split), the kernels and the attention mode the
       baseline froze, the core's own steps, schedule and geometry as frozen, the core produced no media and the worker's post-stage did: the clip is
       the baseline's geometry, duration, codec and audio, whole on disk and decoding without an error; the cell the gateway's own function derives from
       the worker's hardware report is this cell and a core stayed connected
    5. the worker's own text pre-stage: c1 missed the text cache and timed a real encode, c3 hit the entry c1 made, the staged states are the shape the
       encoder makes, finite, and the same bytes in every completion, as is the noise tape the worker drew with the job's seed
    6. the results: c1 and c3 left byte-identical output latents (the files the gateway kept are on disk, the digest the result names, F32, finite, not
       all zero, the baseline's shapes) and a byte-identical clip, and each completion's latents sit inside the baseline's latent envelope against the
       legacy engine's own latents for the job on this card (the anchor): the video and audio cosine, and the statistical deviation. The envelope must be
       ratified (status 'ratified' in the baseline): a proposed one is measured and reported but a session under it can not PASS
    7. the memory bar: every job's own peak (the core's counted peak) under the card's cap, the board's rise inside the cap, no violation event and no
       failed job, the worker's shared limit 0.0, the plugin free of calls that put a device buffer in host memory, and the card back at its starting
       level, with the same contexts, after the session. (Shared GPU memory is a Windows notion: this platform has no counter for it and a pass here
       is not memory_verified. On the AMD profile the spill rule is added: the core's evicted VRAM and every other process's read 0.0 on amdgpu's own
       counter and the gateway's guard judged that figure live.)
    8. the cancel: c2 ended cancelled on the requested step with no clip, the gateway's own figure inside the bound, the card gave the cancelled job's
       memory back before the next job's first denoise step, and the next job completed
    9. the core's own log: one core, its startup line for this family's attention mode, a GENERATE line for every job, no control session left open or
       refused. (This core's H3 path writes no per-job exit or device-memory line: the peak is the result's own counted figure, group 7.)
   10. the record's own health: the schema, the lease, a zero exit, no timeout, both process groups torn down, the gateway asked to keep the output
       latents and each completion's result saying it did, the anchor files read and their digests the baseline's

A baseline whose frozen route says "execution_mode": "native" (the 4-bit families: Eros NVFP4, FL2VA W4A8, FastH3 Omni W4A8) is judged by the same ten groups with
three differences, each named in the baseline and not guessed. The route table's entry still keeps the three components on the worker as a fallback for a core
without the two stages ("entry_hybrid_components", read by group 2), but the owner's word of 2026-11-07 makes the core's own text stage and decode the default of
these families, so a receipt says native with no component kept ("hybrid_components": [], every component_routes entry native: group 4) and the post-stage's
source is the core's ("poststage_source": "core"). Group 5 then reads the core's text stage in place of the worker's: "text_stage": "core" means every completion
says staged_text.source core_qwen3vl, the tokens of the staged grid, the ids the gateway's tokenizer made (the digest the core and the gateway both name, and
the baseline's own when it pins one), no staged text states and no cache entry, and the same ids and noise tape in every completion. The anchor of such a baseline
is a sibling's: the legacy engine's latents for the same frozen job from the family's int8 file (it cannot read the 4-bit file), so group 6 bounds how far the
4-bit weights move the picture, which is why its envelope is proposed by a measurement and ratified before a session can PASS.

Read, not judged: per job the wall, the pre-stage and its encode, cold load, denoise and the step times, the post-stage's decode, audio and mux, the
core's and the board's peaks; the measured envelope beside its bounds; the legacy engine's step time beside the core's; the versions of the gateway's
interpreter and its libraries; the card and its link.

    python linux_h3_check.py --legs legs.json [--no-receipt]
    python linux_h3_check.py --self-test        # a synthetic clean session passes, each fault is caught

Exit 0 only when every judged check passes. The receipt lands in outputs/receipts/<stamp>_<nvtp1|amdtp1>_linux_h3_check_<verdict>.json (the profile's tag)."""
from __future__ import annotations

import argparse
import copy
import json
import math
import re
import struct
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import linux_cell_check as lc  # noqa: E402 - the LTX cell's judge: its readers, its verdict class and its core-log parser are this cell's too
import h3_latent_compare as hc  # noqa: E402 - the AMD cell's measurement of two latents against an anchor (numpy only; a .pt anchor also needs torch)
import numpy as np  # noqa: E402

Verdict, dig, rank, sha256_file = lc.Verdict, lc.dig, lc.rank, lc.sha256_file
SCHEMA = "zethus.linux_h3_check/1"
MINIMUM = "e2e_verified"
VSA_STARTUP = "H3 sparse attention ({family}): VSA"      # native/core/src/cli.cpp: printed once at the core's start when it carries the family's VSA factory
ROUTES_REL = Path("backend") / "app" / "engine" / "ipc" / "native_routes.json"
BASELINES = ("h3_fasth3_omni_sm120.json", "h3_fl2va_sm120.json", "h3_fasth3_omni_w4a8_sm120.json", "h3_fl2va_w4a8_sm120.json",
             "h3_eros_sm120.json", "h3_ref2va_w4a8_sm120.json")   # the NVIDIA cell's baselines this judge reads; --self-test runs its whole fault list against each (the last four are the native ones: the core's own text stage and decode)
BASELINE_FILES = {"cuda": "h3_fasth3_omni_sm120.json", "hip": "h3_fasth3_omni_gfx1201.json"}   # the baseline of each backend's cell (the self-test builds a session from its backend's own)
SELF_TEST_RUNS = tuple(("cuda", name) for name in BASELINES) + (("hip", BASELINE_FILES["hip"]),)   # every baseline the self-test builds a clean session from, with its backend


# ------------------------------------------------------------------------------------------------ small readers

def read_tensor_file(path: Path) -> dict:
    """The one tensor of a safetensors file (F32 or BF16 widened to float32): its dtype and shape, whether every value is finite and any is not zero."""
    with path.open("rb") as handle:
        (header_len,) = struct.unpack("<Q", handle.read(8))
        header = json.loads(handle.read(header_len))
        tensors = [(k, v) for k, v in header.items() if k != "__metadata__"]
        if len(tensors) != 1:
            return {"error": f"{len(tensors)} tensors"}
        name, info = tensors[0]
        begin, end = info["data_offsets"]
        handle.seek(8 + header_len + begin)
        raw = handle.read(end - begin)
    out = {"name": name, "dtype": info.get("dtype"), "shape": info.get("shape")}
    if info.get("dtype") == "BF16":
        wide = (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
    elif info.get("dtype") == "F32":
        wide = np.frombuffer(raw, dtype=np.float32)
    else:
        out["error"] = f"dtype {info.get('dtype')}"
        return out
    out.update({"finite": bool(np.isfinite(wide).all()), "nonzero": bool(np.any(wide != 0.0)), "count": int(wide.size)})
    return out


def read_latent_array(path: Path, kind: str):
    array, _ = hc.read_safetensors(path, kind, None)
    return array


def probe_streams(clip: dict) -> tuple[dict, dict, dict]:
    probe = clip.get("probe") or {}
    video = next((s for s in probe.get("streams") or [] if s.get("codec_type") == "video"), {})
    audio = next((s for s in probe.get("streams") or [] if s.get("codec_type") == "audio"), {})
    return probe, video, audio


def load_anchor(baseline: dict, repo: Path) -> tuple[dict | None, list[dict], str]:
    """The anchor of the baseline: the arrays of its first file, and one reading per file (does it exist, are its digests the baseline's)."""
    readings, arrays, note = [], None, ""
    for item in dig(baseline, "anchor.files", []) or []:
        path = repo / str(item.get("path"))
        row = {"id": item.get("id"), "path": item.get("path"), "present": path.is_file()}
        if path.is_file():
            try:
                loaded = hc.read_anchor(path)
                row["video_sha256"] = hc.sha256_of(loaded["video"])
                row["audio_sha256"] = hc.sha256_of(loaded["audio"])
                row["digests_ok"] = row["video_sha256"] == item.get("video_sha256") and row["audio_sha256"] == item.get("audio_sha256")
                row["shapes"] = {"video": list(loaded["video"].shape), "audio": list(loaded["audio"].shape)}
                if arrays is None:
                    arrays = loaded
            except (SystemExit, Exception) as exc:  # noqa: BLE001 - an unreadable anchor is a failed check, not a crash
                row["error"] = f"{type(exc).__name__}: {exc}"[:200]
        readings.append(row)
    return arrays, readings, note


# ------------------------------------------------------------------------------------------------ the judgement

def judge(legs: dict, session_dir: Path, repo: Path = REPO) -> tuple[Verdict, dict]:
    v = Verdict()
    readings: dict = {"jobs": [], "measurements": {}}
    baseline_path = repo / str(dig(legs, "baseline.path", ""))
    baseline = json.loads(baseline_path.read_text(encoding="utf-8")) if baseline_path.is_file() else {}
    family, cell, backend = baseline.get("family"), baseline.get("cell"), baseline.get("backend")
    P = lc.profile_of(backend, cell)     # what differs between the backends: the vendor words, the plugin's hash key, the host allocation site, the claim file, the spill rule
    bounds = baseline.get("bounds", {})
    envelope = bounds.get("latent_envelope") or {}
    route = baseline.get("frozen_route") or {}
    work = (baseline.get("workloads") or {}).get("frozen") or {}
    served = work.get("served") or {}
    jobs = legs.get("jobs", [])
    by_id = {j.get("id"): j for j in jobs}
    core = lc.parse_core_log(session_dir / "core_stderr.log")
    core_text = (session_dir / "core_stderr.log").read_text(encoding="utf-8", errors="replace") if (session_dir / "core_stderr.log").is_file() else ""
    completions = [j for j in jobs if dig(j, "final_event.event") == "job_completed"]
    hb = legs.get("health_before") or {}

    # ---- 10 (first, because everything below reads the record): the record's own health
    v.add(10, "the record is this checker's version", legs.get("schema") == lc.LEGS_SCHEMA, str(legs.get("schema")))
    v.add(10, "the record names no error", not legs.get("errors"), "; ".join(legs.get("errors") or []) or "none")
    v.add(10, "the baseline is the file the session read", bool(baseline) and sha256_file(baseline_path) == dig(legs, "baseline.sha256"), f"{dig(legs, 'baseline.path')}")
    v.add(10, "the baseline names this judge", baseline.get("judge") == Path(__file__).name, str(baseline.get("judge")))
    v.add(10, "the baseline's backend is one this judge has a profile for (cuda, hip)", P["known"], str(backend))
    lease = legs.get("lease") or {}
    v.add(10, "the session ran under the GPU lease and exited 0 without a timeout",
          bool(lease) and lease.get("session_exit_code") == 0 and not lease.get("timed_out"),
          f"exit {lease.get('session_exit_code')}, timed_out {lease.get('timed_out')}, task {lease.get('task')}")
    td = legs.get("teardown") or []
    v.add(10, "both process groups the session started ended (gateway, core)", len(td) == 2 and all(t.get("exit_code") is not None for t in td), json.dumps(td)[:200])
    v.add(10, "the gateway was asked to keep the jobs' output latents, and the record says so", legs.get("keep_staging") is True, str(legs.get("keep_staging")))
    anchor, anchor_rows, _ = load_anchor(baseline, repo)
    pinned = dig(baseline, "anchor.files", []) or []
    v.add(10, "the anchor files are present, readable, and have the digests the baseline pins (over their float32 bytes)",
          bool(pinned) and anchor is not None and len(anchor_rows) == len(pinned) and all(r.get("present") and r.get("digests_ok") for r in anchor_rows), json.dumps(anchor_rows)[:300])
    shapes = {"video": tuple(served.get("video_latent_shape") or ()), "audio": tuple(served.get("audio_latent_shape") or ())}
    v.add(10, "the anchor has the baseline's latent shapes",
          anchor is not None and tuple(anchor["video"].shape) == shapes["video"] and tuple(anchor["audio"].shape) == shapes["audio"],
          f"{None if anchor is None else (list(anchor['video'].shape), list(anchor['audio'].shape))} vs {shapes}")
    readings["anchor"] = anchor_rows

    # ---- 1. provenance
    code = legs.get("code") or {}
    commit = str(code.get("commit") or "")
    v.add(1, "the record names the commit", bool(re.fullmatch(r"[0-9a-f]{40}", commit)), commit[:12])
    v.add(1, "the tracked tree under backend/ native/ tools/ was clean before and after (and no untracked file there), and the commit did not move",
          code.get("tracked_dirty_before") == [] and code.get("tracked_dirty_after") == [] and code.get("untracked_before") == [] and code.get("commit_after") == commit,
          f"dirty before {code.get('tracked_dirty_before')}, after {code.get('tracked_dirty_after')}, untracked {code.get('untracked_before')}")
    version = str(code.get("core_version") or "")
    m = re.search(r"git ([0-9a-f]{7,40}),? native sources clean", version)
    v.add(1, "the core binary says it was built from clean sources at that commit", bool(m) and commit.startswith(m.group(1)), version)
    ready = core["ready"]
    v.add(1, f"the core's own core_ready line names the commit and the {P['label']} backend",
          len(ready) >= 1 and commit.startswith(str(ready[0].get("commit"))) and ready[0].get("backend") == backend,
          f"{ready[0].get('commit') if ready else None} / {ready[0].get('backend') if ready else None}")
    v.add(1, f"the {P['plugin_name']} and the core binary are hashed in the record", bool(code.get("core_sha256")) and bool(code.get(P["plugin_key"])), "")

    # ---- 2. the route and the claim
    tables = legs.get("tables") or {}
    repo_table_path = repo / ROUTES_REL
    repo_table = json.loads(repo_table_path.read_text(encoding="utf-8")) if repo_table_path.is_file() else {}
    mode_job = route.get("execution_mode") or "hybrid"              # what each completion's receipt says ("native" when the core's own stages left nothing here)
    components = route.get("hybrid_components")                    # what each completion's receipt says the route kept on the worker
    entry_components = route.get("entry_hybrid_components", components)   # what the route table's entry keeps there when the core's own stages are not present
    text_core = route.get("text_stage") == "core"                  # the prompt is encoded by the core (IPC 1.4), not by the worker's encoder: group 5 reads that stage
    v.add(2, "the repository's route table did not change while the session ran",
          tables.get("repo_routes_sha256") == code.get("routes_sha256_after") and bool(tables.get("repo_routes_sha256")), "")
    ceiling = bounds.get("h3_tokens_ceiling")
    if tables.get("source") == "repo":
        entry = next((r for r in repo_table.get("routes", []) if r.get("family") == family and r.get("capability_cell") == cell), None)
        v.add(2, "the repository's own table carries this family's entry for this cell at the minimum or above, hybrid with the baseline's split",
              bool(entry) and rank(entry.get("qualification")) >= rank(repo_table.get("minimum_qualification")) and entry.get("mode") == "hybrid"
              and entry.get("hybrid_components") == entry_components and dig(entry, "accepts.kind") == "h3_staged", json.dumps(entry)[:240])
        v.add(2, "the repository's entry carries the baseline's token ceiling (the frozen workload's own count) and says why it stops there",
              isinstance(ceiling, int) and bool(entry) and entry.get("max_h3_tokens") == ceiling and bool(str(entry.get("ceiling_reason") or "").strip()),
              f"{(entry or {}).get('max_h3_tokens')} against the baseline's {ceiling}")
        v.add(2, "the repository's route table is still the file the session ran under",
              bool(tables.get("repo_routes_sha256")) and sha256_file(repo_table_path) == tables.get("repo_routes_sha256"), "")
        claim_path = repo / "native" / "qualification" / f"{family}_{P['claim_tag']}.json"
        claim = json.loads(claim_path.read_text(encoding="utf-8")) if claim_path.is_file() else {}
        v.add(2, f"the repository carries this family's claim for the {P['label']} backend and cell at the minimum or above",
              claim.get("backend") == backend and claim.get("cell") == cell and rank(claim.get("state")) >= rank(MINIMUM), json.dumps(claim)[:200])
    else:
        prov_path = Path(str(tables.get("routes_path") or ""))
        prov = json.loads(prov_path.read_text(encoding="utf-8")) if prov_path.is_file() else {}
        expected = copy.deepcopy(repo_table)
        if tables.get("added_route"):
            expected["routes"] = list(expected.get("routes", [])) + [tables["added_route"]]
        v.add(2, "the table the gateway read is the repository's plus the one entry under test, and nothing else",
              bool(prov) and prov == expected and sha256_file(prov_path) == tables.get("routes_sha256"), f"added: {json.dumps(tables.get('added_route'))[:200]}")
        added = tables.get("added_route") or {}
        v.add(2, "the added entry is this family on this cell, hybrid with the baseline's split, accepting the staged H3 job, at the minimum",
              added.get("family") == family and added.get("capability_cell") == cell and added.get("mode") == "hybrid" and added.get("hybrid_components") == entry_components
              and dig(added, "accepts.kind") == "h3_staged" and rank(added.get("qualification")) >= rank(MINIMUM), json.dumps(added)[:240])
        v.add(2, "the added entry carries the baseline's token ceiling (the frozen workload's own count)",
              isinstance(ceiling, int) and added.get("max_h3_tokens") == ceiling, f"{added.get('max_h3_tokens')} against the baseline's {ceiling}")
        added_claim = tables.get("added_claim") or {}
        v.add(2, f"the claim added for the core is this family's for the {P['label']} backend and cell, at the minimum",
              added_claim.get("family") == family and added_claim.get("backend") == backend and added_claim.get("cell") == cell
              and rank(added_claim.get("state")) >= rank(MINIMUM), json.dumps(added_claim)[:240])
    ready_quals = (ready[0].get("qualifications") if ready else None) or {}
    v.add(2, "the core loaded a claim for this family at or above the minimum", rank(ready_quals.get(family)) >= rank(MINIMUM), f"{family}: {ready_quals.get(family)}")
    v.add(2, "the gateway read the table the session named and its minimum", dig(hb, "native_routes.minimum_qualification") == repo_table.get("minimum_qualification"),
          f"{dig(hb, 'native_routes.manifest')}")

    # ---- 3. the plan ran
    plan = legs.get("plan") or []
    v.add(3, "the plan is the baseline's whole plan, in order", plan == baseline.get("plan") and [j.get("id") for j in jobs] == [p.get("id") for p in plan], f"ran {[j.get('id') for j in jobs]}")
    for item in plan:
        job = by_id.get(item["id"])
        frozen = {k: work.get(k) for k in ("model_id", "prompt", "negative_prompt", "resolution", "frames", "seed", "steps")}
        v.add(3, f"{item['id']}: the request is the baseline's frozen request", job is not None and job.get("request") == frozen, "")
        final = (job or {}).get("final_event") or {}
        if item["kind"] == "complete":
            v.add(3, f"{item['id']}: accepted and completed", (job or {}).get("post_status") == 200 and final.get("event") == "job_completed", str(final.get("event")))
        else:
            v.add(3, f"{item['id']}: accepted and ended cancelled", (job or {}).get("post_status") == 200 and final.get("event") == "job_cancelled", str(final.get("event")))
    v.add(3, "one core process served every job: one core_ready line, the pid the session started",
          len(ready) == 1 and ready[0].get("pid") == dig(legs, "core.pid"), f"{len(ready)} ready line(s)")
    v.add(3, "the core and the gateway were both alive at the end", dig(legs, "alive_at_end.core") is True and dig(legs, "alive_at_end.gateway") is True, json.dumps(legs.get("alive_at_end")))
    v.add(3, "nothing of the session is left running after the teardown", legs.get("leftovers") == [], json.dumps(legs.get("leftovers"))[:200])

    # ---- 4. the hybrid route on the core
    for job in completions:
        res = dig(job, "final_event.result", {}) or {}
        jid = job["id"]
        staged = res.get("staged") or {}
        v.add(4, f"{jid}: ran on the zethus core, {mode_job}, for {family}, on the {P['label']} device",
              res.get("execution_mode") == mode_job and res.get("engine") == "zethus-core" and res.get("family") == family
              and dig(res, "backend.name") == backend and dig(res, "backend.vendor") == P["vendor"] and dig(res, "backend.device") is True,
              f"{res.get('execution_mode')} / {res.get('engine')} / {json.dumps(res.get('backend'))}")
        split_label = ("the transformer native, the text encoder and the two VAEs in the worker, the Veda route unused (the baseline's split)" if components
                       else "the transformer, the text encoder and the two VAEs all native (the core's own text stage and decode), nothing kept in the worker (the baseline's split)")
        v.add(4, f"{jid}: {split_label}",
              res.get("hybrid_components") == components and res.get("component_routes") == route.get("component_routes"), json.dumps(res.get("component_routes"))[:260])
        v.add(4, f"{jid}: stamped at or above the minimum", rank(res.get("qualification")) >= rank(MINIMUM), str(res.get("qualification")))
        v.add(4, f"{jid}: the kernels and the attention mode the baseline froze (and the attention that ran is the one it froze)",
              sorted(res.get("kernel_ids") or []) == sorted(route.get("kernel_ids") or []) and dig(res, "attention.ran") == route.get("attention")
              and dig(res, "attention.kernel") == route.get("attention") and res.get("attention_resolved") == route.get("attention"),
              f"{res.get('kernel_ids')}, ran {dig(res, 'attention.ran')}, resolved {res.get('attention_resolved')}")
        v.add(4, f"{jid}: the core's own steps, schedule and geometry as frozen",
              res.get("steps") == route.get("steps") == res.get("steps_requested") and res.get("pdd_plans") == route.get("pdd_plans", route.get("steps"))
              and res.get("workload") == route.get("workload")
              and res.get("grid_max_t") == route.get("grid_max_t") and res.get("memory_profile") == route.get("memory_profile") and res.get("seed") == work.get("seed")
              and res.get("width") == served.get("width") and res.get("height") == served.get("height") and res.get("frames") == work.get("frames"),
              f"steps {res.get('steps')}/{res.get('steps_requested')}/{res.get('pdd_plans')}, {res.get('workload')}, grid_max_t {res.get('grid_max_t')}, profile {res.get('memory_profile')}, "
              f"{res.get('width')}x{res.get('height')} {res.get('frames')}f")
        v.add(4, f"{jid}: the staged grid is the baseline's (latent frames, rows, columns, audio latents, packed tokens) and the geometry was served as asked",
              (staged.get("latent_frames"), staged.get("latent_height"), staged.get("latent_width")) == tuple(shapes["video"][2:5]) and staged.get("audio_latents") == shapes["audio"][3]
              and staged.get("packed_tokens") == served.get("packed_tokens") and int(staged.get("text_tokens") or 0) > 0
              and dig(res, "geometry.served") == work.get("resolution") and dig(res, "geometry.snapped") is False, json.dumps(staged))
        v.add(4, f"{jid}: the job's video and audio tokens (the core's packed tokens less the prompt's) are the ceiling the baseline names",
              isinstance(ceiling, int) and int(staged.get("packed_tokens") or 0) - int(staged.get("text_tokens") or 0) == ceiling,
              f"{staged.get('packed_tokens')} - {staged.get('text_tokens')} against {ceiling}")
        post = res.get("poststage") or {}
        v.add(4, f"{jid}: the core produced no media and the post-stage did: every frame decoded, audio at the baseline's rate",
              res.get("produced_media") is False and post.get("frames_decoded") == served.get("frames_out") and post.get("audio_sample_rate") == served.get("audio_sample_rate")
              and int(post.get("audio_samples") or 0) > 0 and abs(float(res.get("duration_s") or 0) - float(served.get("duration_s") or 0)) <= float(bounds.get("duration_tolerance_s", 0.05)),
              f"produced_media {res.get('produced_media')}, {json.dumps(post)}, duration {res.get('duration_s')}")
        if route.get("poststage_source"):
            v.add(4, f"{jid}: the post-stage source is the baseline's ({route['poststage_source']}: the decode ran where the baseline says)",
                  post.get("source") == route["poststage_source"], f"{post.get('source')!r} against {route['poststage_source']!r}")
        clip = job.get("clip") or {}
        on_disk = Path(str(clip.get("path") or ""))
        v.add(4, f"{jid}: the clip is on disk, whole, the size the result says and the digest the record says",
              on_disk.is_file() and on_disk.stat().st_size == res.get("file_size_bytes") == clip.get("bytes") and sha256_file(on_disk) == clip.get("sha256"), f"{clip.get('bytes')} bytes")
        probe, video, audio = probe_streams(clip)
        tol = float(bounds.get("duration_tolerance_s", 0.05))
        v.add(4, f"{jid}: the file decodes without an error, with the baseline's video (h264, size, frames, duration) and audio (aac, rate, duration) streams",
              probe.get("decode_exit") == 0 and probe.get("decode_stderr") == "" and video.get("codec_name") == "h264"
              and video.get("width") == served.get("width") and video.get("height") == served.get("height") and str(video.get("nb_frames")) == str(served.get("frames_out"))
              and abs(float(video.get("duration") or 0) - float(served.get("duration_s") or 0)) <= tol
              and audio.get("codec_name") == "aac" and str(audio.get("sample_rate")) == str(served.get("audio_sample_rate"))
              and abs(float(audio.get("duration") or 0) - float(served.get("duration_s") or 0)) <= tol,
              f"decode exit {probe.get('decode_exit')} {probe.get('decode_stderr')!r}; video {video}; audio {audio}")
    hardware = dict(hb.get("hardware") or {})
    hardware.setdefault("gpu", hb.get("gpu"))
    derived = lc.derive_cell(hardware, legs.get("platform"))
    v.add(4, f"the worker reported {P['card_words']}, and the cell the gateway's own function derives from its report is this cell",
          dig(hb, "hardware.vendor") == P["hardware_vendor"] and dig(hb, "hardware.backend") == P["hardware_backend"] and derived == cell, f"derived {derived} from {json.dumps(hb.get('hardware'))[:120]}")
    v.add(4, "the gateway saw a connected core, advertising the family, after every job",
          all(dig(j, "health_after.native_core.connected") is True and f"model.{family}" in (dig(j, "health_after.native_core.families") or []) for j in jobs),
          f"{[dig(j, 'health_after.native_core.connected') for j in jobs]}")

    # ---- 5. the text stage: the core's own encoder for a baseline whose frozen route says text_stage "core". A baseline whose frozen route names the
    # worker's staged text freezes a route that is gone (2026-12-20: nothing on this side encodes text): its checks still read the files such a receipt names
    keys_seen, text_files, noise_files, token_digests = set(), set(), set(), set()
    for job in completions:
        res = dig(job, "final_event.result", {}) or {}
        stg = res.get("staging") or {}
        keys_seen.add(dig(stg, "text_cache.key"))
        text_files.add(dig(stg, "text_hidden_states.sha256"))
        noise_files.add((dig(stg, "video_noise.sha256"), dig(stg, "audio_noise.sha256")))
        retained = Path(str(dig(res, "staging_retained.dir") or ""))
        if text_core:
            st = res.get("staged_text") or {}
            token_digests.add(st.get("token_ids_sha256"))
            pinned_ids = served.get("text_token_ids_sha256")
            v.add(5, f"{job['id']}: the core's own text stage encoded the prompt: the tokens of the staged grid, the ids the gateway's tokenizer made, nothing staged by the worker and no text cache entry",
                  st.get("source") == "core_qwen3vl" and stg.get("text_stage") == "core_qwen3vl"
                  and st.get("encoder_tokens") == dig(res, "staged.text_tokens") == stg.get("tokens") and int(st.get("encoder_tokens") or 0) > 0
                  and bool(re.fullmatch(r"[0-9a-f]{64}", str(st.get("token_ids_sha256") or ""))) and st.get("token_ids_sha256") == stg.get("token_ids_sha256")
                  and (pinned_ids is None or st.get("token_ids_sha256") == pinned_ids)
                  and stg.get("text_cache") is None and stg.get("text_hidden_states") is None and float(st.get("encoder_ms") or 0) > 0.0,
                  json.dumps(st)[:240])
        else:
            states = read_tensor_file(retained / "text_hidden_states.safetensors") if (retained / "text_hidden_states.safetensors").is_file() else {"error": "missing"}
            hidden = served.get("text_hidden_size")
            v.add(5, f"{job['id']}: the staged text states are the file the result names, [1, tokens, {hidden}], finite, not all zero",
                  "error" not in states and sha256_file(retained / "text_hidden_states.safetensors") == dig(stg, "text_hidden_states.sha256")
                  and states.get("shape") == dig(stg, "text_hidden_states.shape") and len(states.get("shape") or []) == 3 and (states.get("shape") or [0, 0, 0])[2] == hidden
                  and (states.get("shape") or [0, 0, 0])[1] == dig(res, "staged.text_tokens") and states.get("finite") is True and states.get("nonzero") is True,
                  json.dumps(states)[:200])
        noise_ok = True
        for name, kind_shape in (("video_noise", shapes["video"]), ("audio_noise", shapes["audio"])):
            f = retained / f"{name}.safetensors"
            facts = read_tensor_file(f) if f.is_file() else {"error": "missing"}
            noise_ok = noise_ok and "error" not in facts and sha256_file(f) == dig(stg, f"{name}.sha256") and tuple(facts.get("shape") or ()) == tuple(kind_shape) and facts.get("finite") is True
        v.add(5, f"{job['id']}: the gateway's noise tape (video and audio) is on disk with the digests and the shapes the result names, finite", noise_ok, "")
    c1, c3 = by_id.get("c1"), by_id.get("c3")
    if c1 is not None and not text_core:
        r1 = dig(c1, "final_event.result", {}) or {}
        v.add(5, "c1: a text-cache miss, with an encode the stopwatch saw", dig(r1, "staging.text_cache.hit") is False and float(dig(r1, "prestage_breakdown.phases_ms.encode_ms", 0) or 0) > 1000.0,
              f"hit {dig(r1, 'staging.text_cache.hit')}, encode {dig(r1, 'prestage_breakdown.phases_ms.encode_ms')} ms")
    if c1 is not None and c3 is not None and not text_core:
        r1, r3 = (dig(c1, "final_event.result", {}) or {}), (dig(c3, "final_event.result", {}) or {})
        v.add(5, "c3: a text-cache hit on the entry c1 made", dig(r3, "staging.text_cache.hit") is True and dig(r3, "staging.text_cache.key") == dig(r1, "staging.text_cache.key"),
              f"hit {dig(r3, 'staging.text_cache.hit')}, key {dig(r3, 'staging.text_cache.key')} vs {dig(r1, 'staging.text_cache.key')}")
    cache_record = legs.get("text_cache") or {}
    keys_made = sorted(k for k in keys_seen if k)
    if not text_core:
        v.add(5, "the session started from an empty text cache for the family, and the plan's prompt left exactly its own entry in it",
              isinstance(cache_record.get("purged"), list) and bool(keys_made) and cache_record.get("keys_after") == keys_made,
              f"purged {[e.get('key') for e in cache_record.get('purged') or []]}, entries after {cache_record.get('keys_after')}, keys the jobs used {keys_made}")
    texts = token_digests if text_core else text_files
    v.add(5, "every completion staged the same text bytes and the same noise tape" + (" (the text is the token ids the core encoded)" if text_core else ""),
          len(texts) == 1 and None not in texts and len(noise_files) == 1 and (None, None) not in noise_files,
          f"{sorted(map(str, texts))}, {len(noise_files)} noise tape(s)")

    # ---- 6. the results
    arrays: dict[str, dict] = {}
    for job in completions:
        res = dig(job, "final_event.result", {}) or {}
        got: dict = {}
        for kind in ("video", "audio"):
            info = dig(res, f"latents.{kind}", {}) or {}
            path = Path(str(info.get("source") or ""))
            facts = {"error": "missing"}
            array = None
            if path.is_file():
                try:
                    array = read_latent_array(path, kind)
                    facts = {"dtype": str(array.dtype), "shape": list(array.shape), "finite": bool(np.isfinite(array).all()), "nonzero": bool(np.any(array != 0.0)),
                             "sha256": hc.sha256_of(array)}
                except (SystemExit, Exception) as exc:  # noqa: BLE001
                    facts = {"error": f"{type(exc).__name__}: {exc}"[:160]}
            v.add(6, f"{job['id']} {kind}: on disk (kept by the gateway), the digest the result says, F32, finite, not all zero, the baseline's shape",
                  "error" not in facts and facts["sha256"] == info.get("sha256") and facts["dtype"] == "float32" and facts["finite"] and facts["nonzero"]
                  and tuple(facts["shape"]) == shapes[kind] and tuple(info.get("shape") or ()) == shapes[kind] and info.get("finite") is True,
                  f"{str(info.get('sha256'))[:12]} {facts if 'error' in facts else ''}")
            got[kind] = array
        arrays[job["id"]] = got
    if c1 is not None and c3 is not None and len(completions) >= 2:
        r1, r3 = (dig(c1, "final_event.result", {}) or {}), (dig(c3, "final_event.result", {}) or {})
        same = {k: dig(r1, f"latents.{k}.sha256") == dig(r3, f"latents.{k}.sha256") and dig(r1, f"latents.{k}.sha256") is not None for k in ("video", "audio")}
        v.add(6, "c1 and c3 (after the cancel, on a cache hit) left byte-identical output latents and a byte-identical clip",
              all(same.values()) and dig(c1, "clip.sha256") == dig(c3, "clip.sha256") and dig(c1, "clip.sha256") is not None, f"latents {same}, clip {str(dig(c1, 'clip.sha256'))[:12]} / {str(dig(c3, 'clip.sha256'))[:12]}")
    v.add(6, "the latent envelope the baseline holds the latents to is ratified (an envelope that is only proposed can not make a PASS)",
          envelope.get("status") == "ratified", f"status {envelope.get('status')!r}")
    for job in completions:
        got = arrays.get(job["id"]) or {}
        measurement = None
        if anchor is not None and got.get("video") is not None and got.get("audio") is not None:
            try:
                measurement = hc.measure(got["video"], got["audio"], anchor)
            except (SystemExit, Exception) as exc:  # noqa: BLE001
                measurement = {"error": f"{type(exc).__name__}: {exc}"[:200]}
        readings["measurements"][job["id"]] = measurement
        ok = bool(measurement) and "error" not in measurement
        cv = measurement.get("latent_cosine_video") if ok else None
        ca = measurement.get("latent_cosine_audio") if ok else None
        sd = measurement.get("latent_std_rel_dev") if ok else None
        v.add(6, f"{job['id']}: the video latent's cosine against the anchor is inside the baseline's envelope",
              ok and isinstance(cv, float) and not math.isnan(cv) and cv >= float(envelope.get("video_cosine_min", 2.0)), f"{cv} against {envelope.get('video_cosine_min')}")
        v.add(6, f"{job['id']}: the audio latent's cosine against the anchor is inside the baseline's envelope",
              ok and isinstance(ca, float) and not math.isnan(ca) and ca >= float(envelope.get("audio_cosine_min", 2.0)), f"{ca} against {envelope.get('audio_cosine_min')}")
        v.add(6, f"{job['id']}: the standard deviation of both latents is within the baseline's envelope of the anchor's",
              ok and isinstance(sd, float) and not math.isnan(sd) and sd <= float(envelope.get("std_rel_dev_max", -1.0)), f"{sd} against {envelope.get('std_rel_dev_max')}")

    # ---- 7. the memory bar
    cap = float(dig(hb, "hardware.vram_cap_mb") or dig(hb, "limits.vram_dedicated_cap_mb") or 0)
    v.add(7, "the worker reported the card's cap, from the card", cap > 0 and dig(hb, "limits.vram_cap_source") == "card", f"cap {cap} MB ({dig(hb, 'limits.vram_cap_source')})")
    v.add(7, "the worker's shared-memory limit is 0.0", dig(hb, "limits.vram_shared_limit_mb") == 0.0, str(dig(hb, "limits.vram_shared_limit_mb")))
    if P["has_fdinfo"]:
        accounting = {k: dig(hb, f"limits.{k}") for k in ("vram_shared_accounting", "vram_shared_floor_mb", "vram_shared_allowance_mb")}
        v.add(7, "the gateway judges the spill by evicted VRAM on this host: its health names that rule, with no floor and no allowance (the shared-GPU-memory formula is Windows's)",
              accounting == {"vram_shared_accounting": "evicted", "vram_shared_floor_mb": 0.0, "vram_shared_allowance_mb": 0.0}, json.dumps(accounting))
    for job in jobs:
        res = dig(job, "final_event.result", {}) or {}
        vram = job.get("vram_events") or {}
        board = job.get("board") or {}
        if dig(job, "final_event.event") == "job_completed":
            peak = res.get("vram_dedicated_peak_mb")
            v.add(7, f"{job['id']}: the core's counted peak is under the cap", isinstance(peak, (int, float)) and 0 < peak <= cap, f"{peak} MB of {cap}")
        # the board's reading at the POST is the card as the last job left it: a cancelled job's memory is still being given back then, so the floor is the
        # lowest reading of the job as well
        floor = min(board.get("before_mib") if board.get("before_mib") is not None else 10 ** 9, board.get("min_mib") if board.get("min_mib") is not None else 10 ** 9)
        rise = (board.get("peak_mib") or 0) - floor
        v.add(7, f"{job['id']}: the board's rise during the job is inside the cap, and the board was sampled", (board.get("samples") or 0) >= 3 and 0 < rise <= cap,
              f"+{rise} MiB over {floor} ({board.get('samples')} samples)")
        v.add(7, f"{job['id']}: no violation event, the shared reading 0.0", not vram.get("violations") and float(vram.get("shared_process_max_mb") or 0.0) == 0.0,
              f"{len(vram.get('violations') or [])} violation(s)")
        v.add(7, f"{job['id']}: the job did not fail", dig(job, "final_event.event") in ("job_completed", "job_cancelled"), str(dig(job, "final_event.event")))
        if P["has_fdinfo"]:
            # The AMD cell's spill rule (amd-evicted-vram): the VRAM amdgpu says it moved out of the card for a process, from that process's own fdinfo. The core is the
            # process under test; the worker (the gateway's child, a torch process on the same card: it runs this family's text pre-stage and post-stage) is held to the same
            # figure, never to a looser one. A cancelled job is read too: the spill rule does not stop at the jobs that complete.
            procs = board.get("processes") or {}
            mine = procs.get(str(dig(legs, "core.pid"))) or {}
            v.add(7, f"{job['id']}: the core process's evicted VRAM read 0.0 on amdgpu's own counter: nothing it placed on the card was moved to host memory",
                  (mine.get("samples") or 0) >= 3 and mine.get("evicted_reported") is True and float(mine.get("evicted_peak_mib") or 0.0) == 0.0, json.dumps(mine)[:240])
            moved = {pid: info for pid, info in procs.items() if pid != str(dig(legs, "core.pid")) and float(info.get("evicted_peak_mib") or 0.0) > 0.0}
            v.add(7, f"{job['id']}: no other process of the session had VRAM evicted either", not moved, json.dumps(moved)[:240])
            # The counters above are the kernel's. These two are the gateway's own guard, the code that would have cancelled the job: it judged the same figure live (the
            # worker's events carry the figure's name, a reading, and a judged spill of 0.0), and the guard it armed on the core read the core and found it clean.
            guard = (vram.get("guard") or {}) if isinstance(vram.get("guard"), dict) else {}
            states = guard.get("states") or {}
            v.add(7, f"{job['id']}: the gateway's own guard judged the spill live, by evicted VRAM: every event that says so names amd-evicted-vram as the figure and a reading, and the worker's judged spill read 0.0",
                  guard.get("spill_figures") == ["amd-evicted-vram"] and guard.get("spill_judged") == [True] and guard.get("worker_spill_max_mb") == 0.0
                  and guard.get("evicted_unreported") == 0, json.dumps(guard)[:240])
            v.add(7, f"{job['id']}: the gateway's guard was armed on the core and read it: at least 3 verdicts, only awaiting and clean, the last one clean, no evicted byte and no excess ever counted",
                  (guard.get("events") or 0) >= 3 and bool(states) and set(states) <= {"awaiting", "clean"} and states.get("clean", 0) >= 1 and guard.get("last_state") == "clean"
                  and guard.get("core_evicted_max_mb") == 0.0 and float(guard.get("core_judged_excess_max_mb") or 0.0) == 0.0 and not guard.get("core_over_readings_max"),
                  json.dumps(guard)[:240])
    use = legs.get("host_memory_use") or {}
    sites = use.get("host_allocation_sites") or []
    v.add(7, "the plugin calls no managed-memory, host-registration or host-mapping API (no device buffer can sit in host memory)",
          use.get("forbidden_found") == [] and bool(use.get("forbidden_tokens")) and bool(use.get("scope")), f"found {use.get('forbidden_found')}")
    v.add(7, "the plugin's one host allocation is the pinned staging ring of the copy path: default flags, not mapped",
          len(sites) == 1 and sites[0].get("flags") == P["host_site_flag"] and str(sites[0].get("file", "")).endswith(P["host_site_file"]), f"{sites}")
    card = legs.get("card") or {}
    names = lambda rows: sorted(str(r.get("name", "")).split(" --", 1)[0].split("/")[-1] for r in rows or [])  # noqa: E731 - a desktop app is named by its whole command line
    if P["has_fdinfo"]:
        # The card is the desktop's, so a desktop app's compute context (obsidian holds one of a few tens of MiB) may be on it before the session and stay on it after: the
        # session refuses any context its --allow-proc does not name, and what has to be gone is every context that was not there at the start (by process, as the LTX judge does).
        contexts_after = card.get("contexts_after")
        started_with = {c.get("pid") for c in (card.get("contexts_before") or [])}
        left_behind = [c for c in (contexts_after or []) if c.get("pid") not in started_with]
        v.add(7, "the card is back within 300 MiB of its starting level after the session, with the contexts it started with",
              card.get("used_after_mib") is not None and card["used_after_mib"] <= card.get("used_before_mib", 0) + 300 and isinstance(contexts_after, list) and not left_behind,
              f"{card.get('used_before_mib')} -> {card.get('used_after_mib')} MiB, contexts before {card.get('contexts_before')}, after {contexts_after}, left behind {left_behind}")
    else:
        v.add(7, "the card is back within 300 MiB of its starting level after the session, with the contexts it started with",
              card.get("used_after_mib") is not None and card["used_after_mib"] <= card.get("used_before_mib", 0) + 300 and names(card.get("contexts_after")) == names(card.get("contexts_before")),
              f"{card.get('used_before_mib')} -> {card.get('used_after_mib')} MiB, contexts {names(card.get('contexts_before'))} -> {names(card.get('contexts_after'))}")

    # ---- 8. the cancel
    cancels = [j for j in jobs if j.get("kind") == "cancel"]
    v.add(8, "the plan carries a cancel", bool(cancels), "")
    bound = float(bounds.get("cancel_ms", 250))
    for job in cancels:
        c = job.get("cancel") or {}
        final = job.get("final_event") or {}
        v.add(8, f"{job['id']}: the cancel went out at the requested denoise step and the gateway took it",
              bool(c) and c.get("saw_step") is not None and int(c["saw_step"]) >= int(c.get("requested_at_step") or 0) > 0 and c.get("http_status") == 200
              and dig(c, "http_body.status") == "cancelled", json.dumps({k: c.get(k) for k in ("requested_at_step", "saw_step", "http_status")}))
        v.add(8, f"{job['id']}: ended cancelled before the last step, no clip", final.get("event") == "job_cancelled" and not job.get("clip")
              and int(c.get("saw_step") or 0) < int(route.get("steps") or 0), f"saw step {c.get('saw_step')} of {route.get('steps')}")
        gw = final.get("cancel_latency_ms")
        v.add(8, f"{job['id']}: the gateway's own cancel figure is inside the bound", isinstance(gw, (int, float)) and 0 <= gw <= bound, f"{gw} ms against {bound}")
        later = [j for j in jobs if j.get("t_post", 0) >= job.get("t_end", 0)]
        earlier = [j for j in jobs if j.get("t_end", 0) <= job.get("t_post", 0)]
        if later:
            # the card must have given the cancelled job's memory back for the job after it. The job after the cancel is held against the first complete job
            # of the session, which had no cancel before it: if the cancelled job's memory were still on the card while the next job ran, the next job's peak
            # on the board would stand that much higher than the first job's. The first form of this check asked for a reading within 300 MiB of the idle level
            # before the next job's first denoise step; that holds only while the text stage runs in the worker (the hybrid families) and fails for every job of a
            # family whose text stage is the core's (its plateau of about 1.9 GB sits in a job's first second). The second form compared the highest reading of the
            # two jobs' windows up to their first denoise step; the board is read about every 0.5 s and a job's level climbs in steps of up to 0.9 GiB there (the
            # text stage's plateau and its release, then the weights), so two jobs on the same staircase can end their windows on different treads (the Eros
            # session read 3,380 MiB against the cancelled job's 2,818 MiB, both on the way to 10.5 GB 0.2 s later), and no allowance small enough to catch a
            # leak is large enough for that. Whole-job peaks have no alignment (the plateau at a job's peak is seconds long), and the first and the third
            # job of every session agree to within 10 MiB on the board.
            nxt = later[0]
            series = dig(nxt, "board.series") or []
            first_done = next((j for j in earlier if j.get("kind") == "complete" and dig(j, "final_event.event") == "job_completed"), None)
            peak_next = dig(nxt, "board.peak_mib")
            peak_ref = dig(first_done, "board.peak_mib") if first_done else None
            v.add(8, "the card had given the cancelled job's memory back: the job after the cancel peaked no higher on the board than the first complete job, which had no cancel before it",
                  first_done is not None and isinstance(peak_next, (int, float)) and isinstance(peak_ref, (int, float)) and peak_next <= peak_ref + 300
                  and dig(nxt, "final_event.event") == "job_completed",
                  f"the board's peak in the job after the cancel ({nxt.get('id')}) is {peak_next} MiB, in the first complete job ({first_done.get('id') if first_done else None}) {peak_ref} MiB "
                  f"(within 300 MiB of it is back); the next job's first readings {series[:5]}")
        else:
            v.add(8, "a job followed the cancel", False, "none did")

    # ---- 9. the core's own log
    v.add(9, "the core's own log is beside the record", core["lines"] > 0, str(session_dir / "core_stderr.log"))
    # the startup text the core prints for this family's attention: a sparse-only family (FastH3 Omni's VSA) has the one line the constant names; a family with a
    # dense default names its own lines in the baseline's route ("core_startup", every one must be there)
    startup = [str(s) for s in route.get("core_startup") or []] or [VSA_STARTUP.format(family=family)]
    v.add(9, "the core started with this family's attention mode (its startup line)", all(s in core_text for s in startup), " + ".join(startup))
    v.add(9, "the core never held more than 4 control sessions at once, refused none, and none was open at the end",
          core["max_open_control"] <= 4 and core["refused"] == 0 and core["open_control_at_end"] == 0,
          f"max open {core['max_open_control']}, refused {core['refused']}, open at end {core['open_control_at_end']}")
    for job in jobs:
        jid = job.get("job_id")
        v.add(9, f"{job['id']}: a GENERATE line for the job's model", jid in core["generate"] and core["generate"].get(jid) == work.get("model_id"), str(core["generate"].get(jid)))

    # ---- readings (never judged)
    for job in jobs:
        res = dig(job, "final_event.result", {}) or {}
        steps = [s for s in (job.get("step_events") or []) if s.get("phase") == "denoise"]
        gaps = [b["t"] - a["t"] for a, b in zip(steps, steps[1:])] if len(steps) > 1 else []
        readings["jobs"].append({
            "id": job.get("id"), "kind": job.get("kind"), "wall_s": job.get("wall_s"), "prestage_ms": dig(res, "timing.prestage_ms"), "encode_ms": dig(res, "prestage_breakdown.phases_ms.encode_ms"),
            "encoder_load_ms": dig(res, "prestage_breakdown.subshares_ms.encoder_load_ms"), "cold_load_ms": dig(res, "phase_ms.cold_load"), "denoise_ms": dig(res, "timing.denoise_ms"),
            "step_times_s": dig(res, "timing.step_times_s"), "median_step_s": round(sorted(gaps)[len(gaps) // 2], 2) if gaps else None, "vae_decode_ms": res.get("vae_decode_ms"),
            "audio_vae_ms": res.get("audio_vae_ms"), "mux_ms": res.get("mux_ms"), "core_peak_mb": res.get("vram_dedicated_peak_mb"), "board_peak_mib": dig(job, "board.peak_mib"),
            "cancel_latency_ms": dig(job, "final_event.cancel_latency_ms"), "host_mem_available_mb": [dig(job, "host_before.mem_available_mb"), dig(job, "host_after.mem_available_mb")],
        })
    readings["envelope_bounds"] = {k: envelope.get(k) for k in ("video_cosine_min", "audio_cosine_min", "std_rel_dev_max")}
    readings["legacy_reading"] = dig(baseline, "anchor.legacy_reading")
    readings["gateway_python"] = legs.get("gateway_python")
    readings["card"] = legs.get("card")
    readings["cap_mb"] = cap
    if P["has_fdinfo"]:
        readings["shared_gpu_memory"] = ("not a Windows shared-memory counter: the spill is amdgpu's evicted-VRAM figure of the core process and of every other process of the session, which "
                                         "the checks of group 7 hold at 0.0 and which the gateway's own guard judged live (the raw GTT figures are in each job's board record); the "
                                         "verdict is not memory_verified, which the owner ratifies")
        readings["gateway_guard"] = {j.get("id"): (j.get("vram_events") or {}).get("guard") for j in jobs}
        readings["amd_process_memory"] = legs.get("amd_process_memory")
    else:
        readings["shared_gpu_memory"] = "not measured: this platform has no counter for it; the verdict is not memory_verified"
    return v, readings


# ------------------------------------------------------------------------------------------------ the receipt

def judge_identity(repo: Path) -> dict:
    """Which judge wrote a verdict: this file's digest, and the commit and cleanliness of the tree it ran in."""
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


def write_receipt(legs: dict, legs_path: Path, verdict: Verdict, readings: dict, repo: Path) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    label = "pass" if not verdict.failed else "fail"
    code = legs.get("code") or {}
    P = lc.profile_of(dig(legs, "baseline.backend"), dig(legs, "baseline.cell"))
    receipt = {
        "schema": SCHEMA, "stamp": stamp, "agent": dig(legs, "lease.agent"), "task": dig(legs, "lease.task"), "verdict": label.upper(),
        "family": dig(legs, "baseline.family"), "cell": dig(legs, "baseline.cell"), "backend": dig(legs, "baseline.backend"), "tables": dig(legs, "tables.source"),
        "code": {"commit": code.get("commit"), "branch": code.get("branch"), "tree_dirty": bool(code.get("tracked_dirty_before") or code.get("tracked_dirty_after")),
                 "core_version": code.get("core_version"), "core_sha256": code.get("core_sha256"), P["plugin_key"]: code.get(P["plugin_key"])},
        "judge": judge_identity(repo), "device": legs.get("card"), "gateway_python": legs.get("gateway_python"),
        "checks": {"total": len(verdict.checks), "failed": len(verdict.failed),
                   "failed_list": [f"[{c['group']}] {c['name']}: {c['detail']}" for c in verdict.failed],
                   "all": [{"group": c["group"], "name": c["name"], "ok": c["ok"], "detail": c["detail"][:300]} for c in verdict.checks]},
        "readings": readings,
        "legs": {"path": str(legs_path.relative_to(repo)) if legs_path.is_relative_to(repo) else str(legs_path), "sha256": sha256_file(legs_path),
                 "started": legs.get("started"), "ended": legs.get("ended"), "plan": [p.get("id") for p in legs.get("plan", [])]},
    }
    out_dir = repo / "outputs" / "receipts"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{stamp}_{P['receipt_tag']}_linux_h3_check_{label}.json"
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
        print(f"  {row['id']} {row['kind']:8s} wall {row['wall_s']} s, prestage {row['prestage_ms']} ms (encode {row['encode_ms']}, encoder load {row['encoder_load_ms']}), "
              f"denoise {row['denoise_ms']} ms (median step {row['median_step_s']} s), decode {row['vae_decode_ms']} ms, audio {row['audio_vae_ms']} ms, mux {row['mux_ms']} ms, "
              f"core peak {row['core_peak_mb']} MB, board peak {row['board_peak_mib']} MiB, cancel {row['cancel_latency_ms']} ms")
    bounds = readings.get("envelope_bounds") or {}
    for jid, m in (readings.get("measurements") or {}).items():
        if m and "error" not in m:
            print(f"  {jid} against the anchor: video cosine {m['latent_cosine_video']:.4f} (>= {bounds.get('video_cosine_min')}), audio cosine {m['latent_cosine_audio']:.4f} "
                  f"(>= {bounds.get('audio_cosine_min')}), std deviation {m['latent_std_rel_dev']:.4f} (<= {bounds.get('std_rel_dev_max')}), abs_max deviation {m['latent_abs_max_rel_dev']:.4f} (not judged)")
    print(f"  the legacy engine on this card: {readings.get('legacy_reading')}")
    print(f"  cap {readings['cap_mb']} MB; {readings['shared_gpu_memory']}")
    print(f"  gateway python: {readings['gateway_python']}")
    print(f"\n{'PASS' if not verdict.failed else 'FAIL'}: {len(verdict.checks)} checks, {len(verdict.failed)} failed")
    for c in verdict.failed:
        print(f"  FAILED [{c['group']}] {c['name']}: {c['detail']}")


# ------------------------------------------------------------------------------------------------ the self-test

def write_tensor(path: Path, tensors: dict) -> None:
    """A safetensors file of float32 arrays (dict name -> ndarray), or of BF16 when the value is a (shape, raw bytes) pair."""
    header, blobs, offset = {}, [], 0
    for name, value in tensors.items():
        if isinstance(value, tuple):
            shape, raw = value
            dtype = "BF16"
        else:
            raw = np.ascontiguousarray(value, dtype=np.float32).tobytes()
            shape, dtype = list(value.shape), "F32"
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + len(raw)]}
        blobs.append(raw)
        offset += len(raw)
    head = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(head)) + head + b"".join(blobs))


def synthetic(tmp: Path, baseline_name: str | None = None, backend: str = "cuda") -> tuple[dict, Path, Path]:
    """A clean synthetic session, built inside tmp: a fake repository root (the baseline, the route table, the anchor), the files the jobs left, the core's log.
    `baseline_name` is the baseline's file (default: the backend's own FastH3 Omni baseline). `backend` picks the cell: cuda (linux+sm120+single, an RTX 5070 Ti) or hip
    (linux+gfx1201, a Radeon RX 9070 XT, with amdgpu's per-process figures and the guard's verdicts)."""
    repo = tmp / "repo"
    (repo / "tools" / "baselines").mkdir(parents=True)
    (repo / "backend" / "app" / "engine" / "ipc").mkdir(parents=True)
    (repo / "Temp" / "golden").mkdir(parents=True)
    session = tmp / "session"
    session.mkdir()
    base = json.loads((REPO / "tools" / "baselines" / baseline_name).read_text(encoding="utf-8"))
    base["bounds"]["latent_envelope"]["status"] = "ratified"   # a clean session is one under a ratified envelope (a mutant puts 'proposed' back)
    family, route_ = base["family"], base["frozen_route"]
    work_ = base["workloads"]["frozen"]
    native_base = route_.get("text_stage") == "core"       # the core's own text stage and decode: nothing of the text is staged by the worker
    entry_comps = route_.get("entry_hybrid_components", route_["hybrid_components"])
    token_digest = str(work_["served"].get("text_token_ids_sha256") or "ab" * 32)
    cell, P = base["cell"], lc.profile_of(base["backend"], base["cell"])
    amd = P["has_fdinfo"]
    vshape, ashape = [1, 4, 5, 8, 8], [1, 4, 2, 11]
    rng = np.random.default_rng(20261103)

    def unit(shape):
        x = rng.standard_normal(shape)
        return (x - x.mean()) / x.std()

    def rotate(anchor, cosine):
        """A vector of the anchor's norm and mean whose cosine with it is `cosine`: its std is the anchor's, so the deviation test sees only the cosine."""
        other = unit(anchor.shape)
        other = other - (other.ravel() @ anchor.ravel()) / (anchor.ravel() @ anchor.ravel()) * anchor
        other = other / np.linalg.norm(other) * np.linalg.norm(anchor)
        return (cosine * anchor + math.sqrt(1 - cosine ** 2) * other).astype(np.float32)

    anchor_v, anchor_a = unit(vshape).astype(np.float32), unit(ashape).astype(np.float32)
    vmin = float(base["bounds"]["latent_envelope"]["video_cosine_min"])
    cand_v, cand_a = rotate(anchor_v, (1.0 + vmin) / 2.0), rotate(anchor_a, 0.998)      # a video latent halfway between the bound and the anchor
    anchor_path = repo / "Temp" / "golden" / "anchor.safetensors"
    write_tensor(anchor_path, {"video_latent": anchor_v, "audio_latent": anchor_a})
    dv, da = hc.sha256_of(anchor_v), hc.sha256_of(anchor_a)
    served = base["workloads"]["frozen"]["served"]
    served.update({"video_latent_shape": vshape, "audio_latent_shape": ashape, "packed_tokens": 4 * 8 * 8 + 7})   # the synthetic job's staged grid reports the same number
    base["bounds"]["h3_tokens_ceiling"] = served["packed_tokens"] - 30                                              # its video and audio tokens: 30 are the prompt's
    base["anchor"]["files"] = [{"id": "a1", "path": "Temp/golden/anchor.safetensors", "video_sha256": dv, "audio_sha256": da}]
    base_path = repo / "tools" / "baselines" / baseline_name
    base_path.write_text(json.dumps(base, indent=2), encoding="utf-8")
    table = {"version": 1, "minimum_qualification": "e2e_verified",
             "routes": [{"family": family, "capability_cell": "windows+gfx1100", "mode": "hybrid", "hybrid_components": list(entry_comps),
                         "accepts": {"kind": "h3_staged"}, "qualification": "e2e_verified", "reason": "x"}]}
    table_path = repo / ROUTES_REL
    table_path.write_text(json.dumps(table, indent=2), encoding="utf-8")
    added = {"family": family, "capability_cell": cell, "mode": "hybrid", "hybrid_components": list(entry_comps),
             "accepts": {"kind": "h3_staged"}, "qualification": "e2e_verified", "max_h3_tokens": base["bounds"]["h3_tokens_ceiling"],
             "ceiling_reason": "the frozen workload", "reason": "SESSION-LOCAL"}
    prov = copy.deepcopy(table)
    prov["routes"].append(added)
    prov_path = session / "native_routes.provisional.json"
    prov_path.write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")
    claim = {"schema": "zethus.qualification/1", "family": family, "state": "e2e_verified", "backend": base["backend"], "cell": cell,
             "receipts": ["outputs/receipts/x.json"], "note": "SESSION-LOCAL"}
    commit = "ab" * 20
    tokens, hidden = 30, served.get("text_hidden_size", 5120)
    text_raw = (np.full(tokens * hidden, 0x3F80, dtype=np.uint16)).tobytes()      # bf16 1.0
    clip_bytes = b"fake mp4 " * 40
    clip_path = session / "clip.mp4"
    clip_path.write_bytes(clip_bytes)

    def stage_dir(job_id: str, with_latents: bool) -> Path:
        d = repo / "Temp" / "ipc_staging" / job_id
        d.mkdir(parents=True)
        if not native_base:
            write_tensor(d / "text_hidden_states.safetensors", {"hidden_states": ([1, tokens, hidden], text_raw)})
        write_tensor(d / "video_noise.safetensors", {"video_noise": np.ones(vshape, dtype=np.float32)})
        write_tensor(d / "audio_noise.safetensors", {"audio_noise": np.ones(ashape, dtype=np.float32)})
        if with_latents:
            write_tensor(d / "video_latent.safetensors", {"video_latent": cand_v})
            write_tensor(d / "audio_latent.safetensors", {"audio_latent": cand_a})
        return d

    gpu_name, gpu_cap = ("AMD Radeon RX 9070 XT", 13858) if amd else ("NVIDIA GeForce RTX 5070 Ti", 13458)
    health = {"capability_cell": "unknown", "gpu": gpu_name, "native_core": {"connected": True, "families": [f"model.{family}"]},
              "native_routes": {"minimum_qualification": "e2e_verified", "manifest": "native_routes.provisional.json"},
              "hardware": {"vendor": P["hardware_vendor"], "backend": P["hardware_backend"], "device": gpu_name, "vram_cap_mb": gpu_cap},
              "limits": {"vram_cap_source": "card", "vram_shared_limit_mb": 0.0, "vram_dedicated_cap_mb": gpu_cap,
                         **({"vram_shared_accounting": "evicted", "vram_shared_floor_mb": 0.0, "vram_shared_allowance_mb": 0.0} if amd else {})}}
    core_lines = [json.dumps({"event": "core_ready", "pid": 4242, "commit": commit[:12], "backend": base["backend"], "qualifications": {family: "e2e_verified"}}),
                  "[core] " + (", ".join(route_["core_startup"]) if route_.get("core_startup") else VSA_STARTUP.format(family=family) + ", no file; the family's one mode, so 'auto' runs it")]
    for n in (1, 3):
        core_lines += [f"[core] control session {n} opened (peer process 4343)", f"[core] events session {n + 1} opened (peer process 4343)",
                       f"[core] control session {n} closed", f"[core] events session {n + 1} closed"]

    def result(job_id: str, hit: bool, d: Path) -> dict:
        text_sha = None if native_base else sha256_file(d / "text_hidden_states.safetensors")
        return {"family": family, "execution_mode": route_.get("execution_mode") or "hybrid", "engine": "zethus-core", "qualification": "e2e_verified", "produced_media": False,
                "backend": {"name": base["backend"], "vendor": P["vendor"], "version": "0.1.0", "device": True}, "component_routes": copy.deepcopy(base["frozen_route"]["component_routes"]),
                "hybrid_components": list(base["frozen_route"]["hybrid_components"]), "kernel_ids": list(base["frozen_route"]["kernel_ids"]),
                "attention": {"requested": "auto", "ran": route_["attention"], "kernel": route_["attention"]}, "attention_resolved": route_["attention"],
                "steps": route_["steps"], "steps_requested": route_["steps"], "pdd_plans": route_.get("pdd_plans", route_["steps"]),
                "workload": base["frozen_route"]["workload"], "grid_max_t": route_["grid_max_t"], "memory_profile": route_["memory_profile"], "seed": work_["seed"],
                "width": served["width"], "height": served["height"],
                "frames": work_["frames"], "duration_s": served["duration_s"], "file_size_bytes": len(clip_bytes), "codec": "h264", "geometry": {"requested": "832x480", "served": "832x480", "snapped": False},
                "staged": {"text_tokens": tokens, "packed_tokens": served["packed_tokens"], "keyframes": 0, "latent_frames": vshape[2], "latent_height": vshape[3], "latent_width": vshape[4],
                           "audio_latents": ashape[3]},
                "poststage": {**({"source": route_["poststage_source"]} if route_.get("poststage_source") else {}),
                              "frames_decoded": served["frames_out"], "audio_samples": 237333, "audio_sample_rate": served["audio_sample_rate"]},
                "latents": {"video": {"sha256": hc.sha256_of(cand_v), "shape": vshape, "dtype": "F32", "source": str(d / "video_latent.safetensors"), "finite": True},
                            "audio": {"sha256": hc.sha256_of(cand_a), "shape": ashape, "dtype": "F32", "source": str(d / "audio_latent.safetensors"), "finite": True}},
                "staging": ({"text_stage": "core_qwen3vl", "tokens": tokens,
                             "token_ids_sha256": token_digest} if native_base else
                            {"text_cache": {"hit": hit, "key": "k1"}, "text_hidden_states": {"shape": [1, tokens, hidden], "sha256": text_sha, "bytes": 1}}) | {
                            "video_noise": {"shape": vshape, "sha256": sha256_file(d / "video_noise.safetensors")}, "audio_noise": {"shape": ashape, "sha256": sha256_file(d / "audio_noise.safetensors")}},
                **({"staged_text": {"source": "core_qwen3vl", "encoder_tokens": tokens, "token_ids_sha256": token_digest, "encoder_ms": 5736.6}} if native_base else {}),
                "staging_retained": {"reason": "ZETHUS_KEEP_H3_STAGING", "dir": str(d)},
                "prestage_breakdown": {"phases_ms": {"encode_ms": 0.0 if hit else 5535.4}, "subshares_ms": {"encoder_load_ms": 2566.9}},
                "timing": {"prestage_ms": 1313.2, "denoise_ms": 48789.4, "step_times_s": [6.1] * 8}, "phase_ms": {"cold_load": 306.4}, "vae_decode_ms": 15672.9, "audio_vae_ms": 390.9,
                "mux_ms": 1242.3, "vram_dedicated_peak_mb": 11023.8}

    jobs, clock = [], 1000.0
    for i, item in enumerate(base["plan"]):
        job_id = f"zethus_job_{i}"
        request = {k: base["workloads"]["frozen"].get(k) for k in ("model_id", "prompt", "negative_prompt", "resolution", "frames", "seed", "steps")}
        board = {"samples": 140, "peak_mib": 11034, "min_mib": 861, "before_mib": 509 if i == 0 else 11034 if i == 2 else 862,
                 "series": [[0.43, 862], [0.95, 1342], [1.46, 1918], [1.98, 10388], [2.5, 10388]] if i == 2 else [[0.5, 545], [1.0, 545], [1.5, 2100], [2.0, 10388], [39.5, 862]]}
        job = {"id": item["id"], "kind": item["kind"], "workload": item["workload"], "request": request, "post_status": 200, "job_id": job_id, "t_post": clock, "t_end": clock + 40,
               "wall_s": 40.0, "vram_events": {"count": 80, "violations": [], "shared_process_max_mb": 0.0, "dedicated_peak_mb": 11023.8}, "board": board,
               "host_before": {"mem_available_mb": 50000}, "host_after": {"mem_available_mb": 49000}, "health_after": copy.deepcopy(health),
               "step_events": [{"phase": "cold_load", "step": 0, "t": 0.45}, {"phase": "text_encode", "step": 0, "t": 0.55}, {"phase": "denoise", "step": 0, "t": 1.76},
                               {"phase": "denoise", "step": 1, "t": 7.8}, {"phase": "denoise", "step": 2, "t": 13.9}, {"phase": "denoise", "step": 3, "t": 20.0}]}
        if amd:   # the AMD cell's spill evidence: amdgpu's own per-process figures (the core and the worker) and the gateway guard's verdicts over the job
            job["board"].update(gtt_peak_mib=20, processes={
                "4242": {"name": "zethus-core", "samples": 70, "vram_peak_mib": 8400.0, "gtt_peak_mib": 8.1, "evicted_peak_mib": 0.0, "evicted_reported": True},
                "4350": {"name": "python3", "samples": 70, "vram_peak_mib": 380.0, "gtt_peak_mib": 2.0, "evicted_peak_mib": 0.0, "evicted_reported": True}})
            job["vram_events"]["guard"] = {"events": 38, "states": {"awaiting": 1, "clean": 37}, "last_state": "clean", "core_judged_excess_max_mb": 0.0, "core_evicted_max_mb": 0.0,
                                           "core_over_readings_max": 0, "worker_spill_max_mb": 0.0, "spill_judged": [True], "spill_figures": ["amd-evicted-vram"], "evicted_unreported": 0}
        core_lines.append(f"[core] GENERATE {job_id} model '{base['workloads']['frozen']['model_id']}'")
        if item["kind"] == "complete":
            d = stage_dir(job_id, True)
            job["final_event"] = {"event": "job_completed", "job_id": job_id, "result": result(job_id, item["id"] != "c1", d)}
            job["clip"] = {"path": str(clip_path), "bytes": len(clip_bytes), "sha256": sha256_file(clip_path),
                           "probe": {"streams": [{"codec_type": "video", "codec_name": "h264", "width": served["width"], "height": served["height"], "nb_frames": str(served["frames_out"]),
                                                  "duration": str(served["duration_s"])},
                                                 {"codec_type": "audio", "codec_name": "aac", "sample_rate": str(served["audio_sample_rate"]), "channels": 2, "duration": f"{served['duration_s'] - 0.02:.3f}"}],
                                     "decode_exit": 0, "decode_stderr": ""}}
        else:
            stage_dir(job_id, False)
            job["final_event"] = {"event": "job_cancelled", "job_id": job_id, "cancel_latency_ms": 45.3}
            job["cancel"] = {"requested_at_step": 3, "saw_step": 3, "http_status": 200, "http_body": {"status": "cancelled", "latency_ms": 0.4}}
        jobs.append(job)
        clock += 60
    (session / "core_stderr.log").write_text("\n".join(core_lines) + "\n", encoding="utf-8")
    legs = {"schema": lc.LEGS_SCHEMA, "platform": "linux", "started": "2026-11-03T16:30:00+00:00", "ended": "2026-11-03T16:36:00+00:00", "keep_staging": True,
            "baseline": {"path": f"tools/baselines/{baseline_name}", "sha256": sha256_file(base_path), "family": family, "cell": cell, "backend": base["backend"],
                         "bounds": base["bounds"]},
            "plan": base["plan"], "jobs": jobs, "errors": [],
            "code": {"commit": commit, "branch": "x", "tracked_dirty_before": [], "tracked_dirty_after": [], "commit_after": commit, "untracked_before": [],
                     "core_version": f"zethus-core 0.1.0 (git {commit[:12]}, native sources clean)", "core_sha256": "c" * 64, P["plugin_key"]: "d" * 64,
                     "routes_sha256_after": sha256_file(table_path)},
            "tables": {"source": "provisional", "routes_path": str(prov_path), "routes_sha256": sha256_file(prov_path), "repo_routes_sha256": sha256_file(table_path),
                       "added_route": added, "added_claim": claim, "quals_dir": str(session / "qualifications")},
            "core": {"pid": 4242}, "gateway": {"pid": 4343}, "health_before": health, "alive_at_end": {"core": True, "gateway": True},
            "teardown": [{"name": "gateway", "exit_code": 0}, {"name": "core", "exit_code": 0}], "leftovers": [],
            "lease": {"agent": "a", "task": "t", "session_exit_code": 0, "timed_out": False},
            "card": {**({"vendor": "AMD", "gfx": "gfx1201", "memory_total_mib": 16304} if amd else {"name": "RTX 5070 Ti"}), "used_before_mib": 279, "used_after_mib": 281,
                     "contexts_before": [{"pid": 1, "name": "/snap/obsidian/72/app/obsidian --type=gpu-process --no-sandbox"}],
                     "contexts_after": [{"pid": 1, "name": "/snap/obsidian/72/app/obsidian --type=gpu-process --no-sandbox"}]},
            "host_memory_use": {"scope": [f"native/backends/{base['backend'] if amd else 'cuda'}"], "forbidden_tokens": ["hipMallocManaged" if amd else "cudaMallocManaged"], "forbidden_found": [],
                                "host_allocation_sites": [{"file": f"native/backends/{'hip' if amd else 'cuda'}/{P['host_site_file']}", "line": 369, "flags": P["host_site_flag"]}]},
            "text_cache": {"family_dir": f"Temp/ipc_text_cache/{family}", "purged": [{"key": "old", "bytes": 5}], "keys_after": ["k1"]},
            "gateway_python": {"torch": "2.15.0"}}
    return legs, session, repo


def repo_mode(legs: dict, session: Path) -> None:
    """Turn the clean synthetic record into that of a session that read the repository's own tables: the entry and the claim are committed in the fake repository."""
    repo = session.parent / "repo"
    table_path = repo / ROUTES_REL
    table = json.loads(table_path.read_text(encoding="utf-8"))
    table["routes"].append(copy.deepcopy(legs["tables"]["added_route"]))
    table_path.write_text(json.dumps(table, indent=2), encoding="utf-8")
    claim = copy.deepcopy(legs["tables"]["added_claim"])
    claim["note"] = "COMMITTED"
    claim_path = repo / "native" / "qualification" / f"{claim['family']}_{lc.profile_of(claim['backend'], claim['cell'])['claim_tag']}.json"
    claim_path.parent.mkdir(parents=True, exist_ok=True)
    claim_path.write_text(json.dumps(claim, indent=2), encoding="utf-8")
    digest = sha256_file(table_path)
    legs["tables"] = {"source": "repo", "repo_routes_sha256": digest}
    legs["code"]["routes_sha256_after"] = digest
    legs["health_before"]["native_routes"]["manifest"] = ROUTES_REL.as_posix()


def self_test_profile(scratch: Path, backend: str, baseline_name: str) -> tuple[int, int]:
    """One backend's side of the self-test, against one baseline of it: a clean synthetic session of its cell passes (on the session's own tables and on the repository's),
    and each fault is caught. The faults every backend shares are the same functions with the backend's words; the AMD cell adds the ones only its record can have (the spill
    rule, the vendor strings, the plugin's hash key, the host allocation, the claim file's name). Returns (faults tried, faults not caught)."""
    failures = 0
    cell, P = {"cuda": ("linux+sm120+single", lc.profile_of("cuda", "linux+sm120+single")), "hip": ("linux+gfx1201", lc.profile_of("hip", "linux+gfx1201"))}[backend]
    label = f"{P['label']} ({cell})"
    print(f"== self-test against tools/baselines/{baseline_name}")
    with tempfile.TemporaryDirectory(prefix="linux_h3_check_", dir=scratch) as tmp_name:
        legs, session, repo = synthetic(Path(tmp_name), baseline_name, backend)
        verdict, _ = judge(legs, session, repo)
        if verdict.failed:
            print(f"SELF-TEST FAIL: the clean synthetic {label} session does not pass:")
            for c in verdict.failed:
                print(f"  [{c['group']}] {c['name']}: {c['detail']}")
            return 1, 1
        print(f"clean {label} session: PASS ({len(verdict.checks)} checks)")
    with tempfile.TemporaryDirectory(prefix="linux_h3_repo_", dir=scratch) as tmp_name:
        legs_r, session_r, repo_r = synthetic(Path(tmp_name), baseline_name, backend)
        repo_mode(legs_r, session_r)
        verdict_r, _ = judge(legs_r, session_r, repo_r)
        if verdict_r.failed:
            print(f"SELF-TEST FAIL: the clean synthetic {label} session on the repository's own tables does not pass:")
            for c in verdict_r.failed:
                print(f"  [{c['group']}] {c['name']}: {c['detail']}")
            return 1, 1
        print(f"clean {label} session on the repository's own tables: PASS ({len(verdict_r.checks)} checks)")

    def job(legs_, jid):
        return next(j for j in legs_["jobs"] if j["id"] == jid)

    def res(legs_, jid):
        return job(legs_, jid)["final_event"]["result"]

    def rewrite(path: Path, edit) -> None:
        raw = bytearray(path.read_bytes())
        edit(raw)
        path.write_bytes(bytes(raw))

    mutants = []
    native_base = (json.loads((REPO / "tools" / "baselines" / baseline_name).read_text(encoding="utf-8")).get("frozen_route") or {}).get("text_stage") == "core"

    def mutant(name, needle, only=None):
        """``only`` names the kind of baseline the fault is a fault of: "hybrid" (the worker's text pre-stage and cache) or "native" (the core's own text stage)."""
        def deco(fn):
            if only is None or (only == "native") == native_base:
                mutants.append((name, fn, needle))
            return fn
        return deco

    @mutant("a dirty tracked tree before the session", "tracked tree")
    def _(l, s, r): l["code"]["tracked_dirty_before"] = [" M native/x.cpp"]

    @mutant("the commit moved during the session", "tracked tree")
    def _(l, s, r): l["code"]["commit_after"] = "cd" * 20

    @mutant("a core that says its sources were dirty", "clean sources")
    def _(l, s, r): l["code"]["core_version"] = "zethus-core 0.1.0 (git abababababab, native sources dirty)"

    @mutant("a route table that differs from the repository's beyond the entry", "plus the one entry")
    def _(l, s, r):
        p = Path(l["tables"]["routes_path"]); d = json.loads(p.read_text()); d["routes"][0]["qualification"] = "build_verified"; p.write_text(json.dumps(d, indent=2) + "\n")

    @mutant("an added entry with the wrong split", "added entry is this family")
    def _(l, s, r):
        l["tables"]["added_route"]["hybrid_components"] = ["text_encoder"]
        p = Path(l["tables"]["routes_path"]); d = json.loads(p.read_text()); d["routes"][-1]["hybrid_components"] = ["text_encoder"]; p.write_text(json.dumps(d, indent=2) + "\n")

    @mutant("a job that is not the frozen request", "frozen request")
    def _(l, s, r): job(l, "c3")["request"]["seed"] = 99

    @mutant("a job that ran on the legacy route", "ran on the zethus core")
    def _(l, s, r): res(l, "c1")["execution_mode"] = "legacy"

    @mutant("a native text encoder", "(the baseline's split)", only="hybrid")
    def _(l, s, r): res(l, "c1")["component_routes"]["text_encoder"] = "native"

    @mutant("a worker's text encoder behind a native receipt", "(the baseline's split)", only="native")
    def _(l, s, r): res(l, "c1")["component_routes"]["text_encoder"] = "python_compatibility"

    @mutant("a native video VAE claimed without being listed", "(the baseline's split)")
    def _(l, s, r): res(l, "c3")["hybrid_components"] = ["text_encoder"]

    @mutant("a stamp below the minimum", "stamped at or above")
    def _(l, s, r): res(l, "c3")["qualification"] = "graph_verified"

    @mutant("an attention that was not the one the baseline froze", "kernels and the attention mode")
    def _(l, s, r): res(l, "c1")["attention"]["ran"] = "sdpa"

    @mutant("a kernel list that lacks the attention kernel", "kernels and the attention mode")
    def _(l, s, r): res(l, "c3")["kernel_ids"] = [f"{backend}.gemm", f"{backend}.ops"]

    @mutant("a run of other than eight steps", "steps, schedule and geometry")
    def _(l, s, r): res(l, "c1")["steps"] = 4

    @mutant("a core that produced the media itself", "produced no media")
    def _(l, s, r): res(l, "c1")["produced_media"] = True

    @mutant("fewer frames decoded than asked", "produced no media")
    def _(l, s, r): res(l, "c3")["poststage"]["frames_decoded"] = 100

    @mutant("a clip that does not decode", "decodes without an error")
    def _(l, s, r): job(l, "c1")["clip"]["probe"]["decode_exit"] = 1

    @mutant("a clip of the wrong length", "decodes without an error")
    def _(l, s, r): job(l, "c3")["clip"]["probe"]["streams"][0]["duration"] = "5.0"

    @mutant("a clip with no audio stream", "decodes without an error")
    def _(l, s, r): job(l, "c1")["clip"]["probe"]["streams"] = job(l, "c1")["clip"]["probe"]["streams"][:1]

    @mutant("a clip altered after the record", "clip is on disk")
    def _(l, s, r): Path(job(l, "c1")["clip"]["path"]).write_bytes(b"other")

    @mutant("a cold first job that hit the cache", "text-cache miss", only="hybrid")
    def _(l, s, r): res(l, "c1")["staging"]["text_cache"]["hit"] = True

    @mutant("a third job that missed the cache", "text-cache hit", only="hybrid")
    def _(l, s, r): res(l, "c3")["staging"]["text_cache"]["hit"] = False

    @mutant("a session that did not empty the text cache", "empty text cache", only="hybrid")
    def _(l, s, r): l["text_cache"].pop("purged")

    @mutant("an entry in the cache the plan did not make", "empty text cache", only="hybrid")
    def _(l, s, r): l["text_cache"]["keys_after"] = ["k1", "stranger"]

    @mutant("a staged text file altered after the record", "staged text states", only="hybrid")
    def _(l, s, r): rewrite(Path(res(l, "c1")["staging_retained"]["dir"]) / "text_hidden_states.safetensors", lambda raw: raw.__setitem__(-1, raw[-1] ^ 0x7F))

    @mutant("a different noise tape in the last job", "same text bytes and the same noise tape")
    def _(l, s, r): res(l, "c3")["staging"]["video_noise"]["sha256"] = "33" * 32

    @mutant("a job whose text stage left no record (the worker's encoder, not the core's)", "core's own text stage", only="native")
    def _(l, s, r): res(l, "c1").pop("staged_text")

    @mutant("a core stage that encoded other tokens than the staged grid holds", "core's own text stage", only="native")
    def _(l, s, r): res(l, "c3")["staged_text"]["encoder_tokens"] = 7

    @mutant("a token digest the gateway's tokenizer did not make", "core's own text stage", only="native")
    def _(l, s, r): res(l, "c1")["staged_text"]["token_ids_sha256"] = "12" * 32

    @mutant("a text stage taken from the worker's cache", "core's own text stage", only="native")
    def _(l, s, r): res(l, "c1")["staging"]["text_cache"] = {"hit": True, "key": "k1"}

    @mutant("token ids that differ between completions", "same text bytes and the same noise tape", only="native")
    def _(l, s, r):
        res(l, "c3")["staged_text"]["token_ids_sha256"] = "12" * 32
        res(l, "c3")["staging"]["token_ids_sha256"] = "12" * 32

    @mutant("a decode the worker did (the post-stage's source)", "post-stage source", only="native")
    def _(l, s, r): res(l, "c1")["poststage"]["source"] = "worker"

    @mutant("a native job that reports itself hybrid", "ran on the zethus core", only="native")
    def _(l, s, r): res(l, "c1")["execution_mode"] = "hybrid"

    @mutant("a latent file altered after the record", "on disk (kept by the gateway)")
    def _(l, s, r): rewrite(Path(res(l, "c3")["latents"]["video"]["source"]), lambda raw: raw.__setitem__(-1, raw[-1] ^ 0x7F))

    @mutant("a latent file the gateway did not keep", "on disk (kept by the gateway)")
    def _(l, s, r): Path(res(l, "c1")["latents"]["audio"]["source"]).unlink()

    @mutant("the gateway not asked to keep the latents", "asked to keep")
    def _(l, s, r): l["keep_staging"] = False

    @mutant("a different clip after the cancel", "byte-identical")
    def _(l, s, r): job(l, "c3")["clip"]["sha256"] = "44" * 32

    @mutant("different latents after the cancel", "byte-identical")
    def _(l, s, r): res(l, "c3")["latents"]["audio"]["sha256"] = "55" * 32

    @mutant("a video latent outside the envelope (the wrong attention path)", "video latent's cosine")
    def _(l, s, r):
        # the same job on a path that only shares 30% of the anchor's direction: the files and the digests the result names are rewritten consistently
        d = Path(res(l, "c1")["staging_retained"]["dir"]); anchor = hc.read_anchor(Path(l["_anchor"]))["video"].astype(np.float64)
        rng = np.random.default_rng(5); other = rng.standard_normal(anchor.shape); other -= other.mean()
        other -= (other.ravel() @ anchor.ravel()) / (anchor.ravel() @ anchor.ravel()) * anchor; other *= np.linalg.norm(anchor) / np.linalg.norm(other)
        bad = (0.3 * anchor + math.sqrt(1 - 0.09) * other).astype(np.float32)
        for jid in ("c1", "c3"):
            write_tensor(Path(res(l, jid)["latents"]["video"]["source"]), {"video_latent": bad}); res(l, jid)["latents"]["video"]["sha256"] = hc.sha256_of(bad)

    @mutant("an audio latent outside the envelope", "audio latent's cosine")
    def _(l, s, r):
        anchor = hc.read_anchor(Path(l["_anchor"]))["audio"].astype(np.float64)
        rng = np.random.default_rng(6); other = rng.standard_normal(anchor.shape); other -= other.mean()
        other -= (other.ravel() @ anchor.ravel()) / (anchor.ravel() @ anchor.ravel()) * anchor; other *= np.linalg.norm(anchor) / np.linalg.norm(other)
        bad = (0.5 * anchor + math.sqrt(1 - 0.25) * other).astype(np.float32)
        for jid in ("c1", "c3"):
            write_tensor(Path(res(l, jid)["latents"]["audio"]["source"]), {"audio_latent": bad}); res(l, jid)["latents"]["audio"]["sha256"] = hc.sha256_of(bad)

    @mutant("a latent with a scale error", "standard deviation")
    def _(l, s, r):
        # a scale error beyond the baseline's own bound (5 % at least, a fixed 5 % sat inside the 4-bit families' wide drift guard)
        bound = float(json.loads((REPO / "tools" / "baselines" / baseline_name).read_text(encoding="utf-8"))["bounds"]["latent_envelope"]["std_rel_dev_max"])
        scale = np.float32(1.0 + max(0.05, 1.5 * bound))
        for jid in ("c1", "c3"):
            p = Path(res(l, jid)["latents"]["video"]["source"]); arr = read_latent_array(p, "video") * scale
            write_tensor(p, {"video_latent": arr}); res(l, jid)["latents"]["video"]["sha256"] = hc.sha256_of(arr)

    @mutant("a latent with a NaN in it", "on disk (kept by the gateway)")
    def _(l, s, r):
        for jid in ("c1", "c3"):
            p = Path(res(l, jid)["latents"]["audio"]["source"]); arr = read_latent_array(p, "audio").copy(); arr.flat[3] = np.nan
            write_tensor(p, {"audio_latent": arr}); res(l, jid)["latents"]["audio"]["sha256"] = hc.sha256_of(arr)

    @mutant("a latent envelope that is only proposed", "envelope the baseline holds the latents to is ratified")
    def _(l, s, r):
        bp = s.parent / "repo" / "tools" / "baselines" / baseline_name
        doc = json.loads(bp.read_text(encoding="utf-8")); doc["bounds"]["latent_envelope"]["status"] = "proposed"
        bp.write_text(json.dumps(doc, indent=2), encoding="utf-8"); l["baseline"]["sha256"] = sha256_file(bp)

    @mutant("an anchor file that changed", "anchor files are present")
    def _(l, s, r): write_tensor(Path(l["_anchor"]), {"video_latent": np.zeros([1, 4, 5, 8, 8], dtype=np.float32) + 1.0, "audio_latent": np.zeros([1, 4, 2, 11], dtype=np.float32) + 1.0})

    @mutant("a peak above the cap", "under the cap")
    def _(l, s, r): res(l, "c3")["vram_dedicated_peak_mb"] = 14000.0

    @mutant("a shared-memory reading above zero", "violation event")
    def _(l, s, r): job(l, "c1")["vram_events"]["shared_process_max_mb"] = 900.0

    @mutant("a violation event", "violation event")
    def _(l, s, r): job(l, "c3")["vram_events"]["violations"] = [{"event": "vram_violation"}]

    @mutant("a plugin that calls managed allocation", "no managed-memory")
    def _(l, s, r): l["host_memory_use"]["forbidden_found"] = [f"native/backends/{backend}/src/x.cu:12: {'hipMallocManaged' if backend == 'hip' else 'cudaMallocManaged'}"]

    @mutant("a staging ring mapped into the device's address space", "one host allocation")
    def _(l, s, r): l["host_memory_use"]["host_allocation_sites"][0]["flags"] = P["host_site_flag"].replace("Default", "Mapped")

    @mutant("a card that did not give its memory back", "back within 300 MiB")
    def _(l, s, r): l["card"]["used_after_mib"] = 5000

    @mutant("a foreign context after the session that was not there before", "back within 300 MiB")
    def _(l, s, r): l["card"]["contexts_after"].append({"pid": 9, "name": "/usr/bin/python3 stray.py"})

    @mutant("a cancel the gateway reports too slow", "gateway's own cancel figure")
    def _(l, s, r): job(l, "c2")["final_event"]["cancel_latency_ms"] = 300.0

    @mutant("a cancel with no figure", "gateway's own cancel figure")
    def _(l, s, r): job(l, "c2")["final_event"]["cancel_latency_ms"] = None

    @mutant("a cancelled job that produced a clip", "ended cancelled before the last step")
    def _(l, s, r): job(l, "c2")["clip"] = {"path": "x", "bytes": 1, "sha256": "e" * 64}

    @mutant("a cancel that went out at the last step", "ended cancelled before the last step")
    def _(l, s, r): job(l, "c2")["cancel"]["saw_step"] = res(l, "c1")["steps"]

    def _leak(l, mib):  # the next job's board shows the cancelled job's memory on top of its own: its peak (and the readings of its first seconds) rise by it
        c1_peak = job(l, "c1")["board"]["peak_mib"]
        job(l, "c3")["board"]["peak_mib"] = c1_peak + mib
        job(l, "c3")["board"]["series"] = [[t, used + mib] for t, used in job(l, "c3")["board"]["series"]]

    @mutant("a card that never gave the cancelled job's memory back", "given the cancelled job's memory back")
    def _(l, s, r): _leak(l, 10388)

    @mutant("a card that gave it back only after the next job began to denoise", "given the cancelled job's memory back")
    def _(l, s, r): _leak(l, 6000)

    @mutant("an added entry with no token ceiling", "token ceiling")
    def _(l, s, r):
        l["tables"]["added_route"].pop("max_h3_tokens")
        p = Path(l["tables"]["routes_path"]); d = json.loads(p.read_text()); d["routes"][-1].pop("max_h3_tokens"); p.write_text(json.dumps(d, indent=2) + "\n")

    @mutant("a job that is not the clip the ceiling was set from", "video and audio tokens")
    def _(l, s, r): res(l, "c3")["staged"]["packed_tokens"] += 17

    @mutant("a card that kept 1.2 GiB of the cancelled job (a leak) while the next job ran", "given the cancelled job's memory back")
    def _(l, s, r): _leak(l, 1228)

    @mutant("a job after the cancel that did not complete", "accepted and completed")
    def _(l, s, r): job(l, "c3")["final_event"] = {"event": "job_failed", "job_id": "zethus_job_2"}

    @mutant("a process left running", "nothing of the session is left")
    def _(l, s, r): l["leftovers"] = ["4545 python -m uvicorn app.main:app --port 31199"]

    @mutant("a recorded error", "names no error")
    def _(l, s, r): l["errors"] = ["c3 did not end as planned"]

    @mutant("a session that timed out", "exited 0 without a timeout")
    def _(l, s, r): l["lease"]["timed_out"] = True

    @mutant("an untracked source file in the tree", "no untracked file")
    def _(l, s, r): l["code"]["untracked_before"] = ["native/tools/gateway_session/new_tool.py"]

    @mutant("a partial plan", "whole plan")
    def _(l, s, r): l["plan"] = l["plan"][:2]; l["jobs"] = l["jobs"][:2]

    @mutant("a core that restarted", "one core process")
    def _(l, s, r):
        lines = (s / "core_stderr.log").read_text().splitlines(); lines.insert(5, lines[0]); (s / "core_stderr.log").write_text("\n".join(lines) + "\n")

    @mutant("a core log without the family's startup line", "startup line")
    def _(l, s, r):
        (s / "core_stderr.log").write_text("\n".join(x for x in (s / "core_stderr.log").read_text().splitlines() if "sparse attention" not in x) + "\n")

    @mutant("a job with no GENERATE line in the core's log", "GENERATE line")
    def _(l, s, r):
        (s / "core_stderr.log").write_text("\n".join(x for x in (s / "core_stderr.log").read_text().splitlines() if "zethus_job_2" not in x) + "\n")

    @mutant("a core that held nine control sessions at once", "never held more than 4")
    def _(l, s, r):
        lines = (s / "core_stderr.log").read_text().splitlines(); extra = [f"[core] control session {n} opened (peer process 4343)" for n in range(50, 56)]
        (s / "core_stderr.log").write_text("\n".join(lines[:5] + extra + lines[5:]) + "\n")

    @mutant("a gateway that lost the core after a job", "saw a connected core")
    def _(l, s, r): job(l, "c3")["health_after"]["native_core"]["connected"] = False

    @mutant("a worker that reports the other vendor's card", "derives from its report")
    def _(l, s, r):
        l["health_before"]["hardware"].update(vendor="NVIDIA", backend="cuda") if backend == "hip" else l["health_before"]["hardware"].__setitem__("backend", "rocm")

    repo_mutants = []

    def repo_mutant(name, needle):
        def deco(fn):
            repo_mutants.append((name, fn, needle))
            return fn
        return deco

    def edit_table(l, s, edit, keep_digest=True):
        path = s.parent / "repo" / ROUTES_REL
        doc = json.loads(path.read_text(encoding="utf-8"))
        edit(next(r for r in doc["routes"] if r["capability_cell"] == cell), doc)
        path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
        if keep_digest:
            l["tables"]["repo_routes_sha256"] = l["code"]["routes_sha256_after"] = sha256_file(path)

    def edit_claim(s, edit):
        path = next((s.parent / "repo" / "native" / "qualification").glob(f"*_{P['claim_tag']}.json"))
        doc = json.loads(path.read_text(encoding="utf-8"))
        edit(doc)
        path.write_text(json.dumps(doc, indent=2), encoding="utf-8")

    @repo_mutant("a repository entry with the wrong split", "carries this family's entry")
    def _(l, s, r): edit_table(l, s, lambda e, d: e.__setitem__("hybrid_components", ["text_encoder"]))

    @repo_mutant("a repository entry that does not accept the staged job", "carries this family's entry")
    def _(l, s, r): edit_table(l, s, lambda e, d: e.__setitem__("accepts", {"kind": "two_stage"}))

    @repo_mutant("a repository entry with another ceiling than the baseline's", "token ceiling")
    def _(l, s, r): edit_table(l, s, lambda e, d: e.__setitem__("max_h3_tokens", 30000))

    @repo_mutant("a repository entry with no ceiling", "token ceiling")
    def _(l, s, r): edit_table(l, s, lambda e, d: e.pop("max_h3_tokens"))

    @repo_mutant("a repository entry with a ceiling and no reason for it", "token ceiling")
    def _(l, s, r): edit_table(l, s, lambda e, d: e.pop("ceiling_reason"))

    @repo_mutant("a repository table with no entry for the cell", "carries this family's entry")
    def _(l, s, r): edit_table(l, s, lambda e, d: d["routes"].remove(e))

    @repo_mutant("a repository entry stamped below the minimum", "carries this family's entry")
    def _(l, s, r): edit_table(l, s, lambda e, d: e.__setitem__("qualification", "build_verified"))

    @repo_mutant("a repository table edited after the session ran", "still the file the session ran under")
    def _(l, s, r): edit_table(l, s, lambda e, d: e.__setitem__("reason", "edited after the session"), keep_digest=False)

    @repo_mutant("a repository claim below the minimum", "carries this family's claim")
    def _(l, s, r): edit_claim(s, lambda d: d.__setitem__("state", "build_verified"))

    @repo_mutant("a repository claim for another cell", "carries this family's claim")
    def _(l, s, r): edit_claim(s, lambda d: d.__setitem__("cell", "windows+gfx1100"))

    @repo_mutant("no repository claim file", "carries this family's claim")
    def _(l, s, r): next((s.parent / "repo" / "native" / "qualification").glob(f"*_{P['claim_tag']}.json")).unlink()

    if backend == "hip":
        # The faults only the AMD cell's record can have (the same ones linux_cell_check.py holds for the LTX family on this cell), each aimed at the check that must catch it.
        def procs(l, jid="c2"):
            return job(l, jid)["board"]["processes"]

        def guard_of(l, jid="c2"):
            return job(l, jid)["vram_events"]["guard"]

        def edit_claim_hip(s, edit):
            path = s.parent / "repo" / "native" / "qualification" / f"h3_fasth3_omni_{P['claim_tag']}.json"
            doc = json.loads(path.read_text(encoding="utf-8"))
            edit(doc)
            path.write_text(json.dumps(doc, indent=2), encoding="utf-8")

        @mutant("a core process whose evicted VRAM read above zero", "evicted VRAM read 0.0")
        def _(l, s, r): procs(l)["4242"]["evicted_peak_mib"] = 12.5

        @mutant("a last job whose core process had VRAM evicted", "evicted VRAM read 0.0")
        def _(l, s, r): procs(l, "c3")["4242"]["evicted_peak_mib"] = 0.5

        @mutant("a core process whose evicted figure the kernel did not report", "evicted VRAM read 0.0")
        def _(l, s, r): procs(l)["4242"]["evicted_reported"] = False

        @mutant("a core process the poll never saw on the card", "evicted VRAM read 0.0")
        def _(l, s, r): del procs(l)["4242"]

        @mutant("a core process read once (a reading too short to mean anything)", "evicted VRAM read 0.0")
        def _(l, s, r): procs(l)["4242"]["samples"] = 1

        @mutant("a job with no per-process record at all", "evicted VRAM read 0.0")
        def _(l, s, r): del job(l, "c3")["board"]["processes"]

        @mutant("a worker process that had VRAM evicted (the pre-stage or the post-stage)", "no other process")
        def _(l, s, r): procs(l)["4350"]["evicted_peak_mib"] = 3.0

        @mutant("a record with no guard evidence at all", "gateway's own guard judged the spill live")
        def _(l, s, r): del job(l, "c3")["vram_events"]["guard"]

        @mutant("a record with no guard evidence at all: the armed-on-the-core check too", "guard was armed on the core")
        def _(l, s, r): del job(l, "c3")["vram_events"]["guard"]

        @mutant("a guard that was armed and never given a reading of the core", "guard was armed on the core")
        def _(l, s, r): guard_of(l).update(states={"awaiting": 1, "unmeasured": 37}, last_state="unmeasured")

        @mutant("a job the guard was never armed for", "guard was armed on the core")
        def _(l, s, r): guard_of(l, "c3").update(states={"unarmed": 38}, last_state="unarmed")

        @mutant("a guard that breached", "guard was armed on the core")
        def _(l, s, r): guard_of(l).update(states={"awaiting": 1, "clean": 30, "over": 1, "breach": 1}, last_state="breach", core_judged_excess_max_mb=0.5, core_over_readings_max=2)

        @mutant("a guard that saw a reading over the bar and then recovered", "guard was armed on the core")
        def _(l, s, r): guard_of(l).update(states={"awaiting": 1, "clean": 36, "over": 1}, core_over_readings_max=1)

        @mutant("a guard that spoke twice in a whole job", "guard was armed on the core")
        def _(l, s, r): guard_of(l)["events"] = 2

        @mutant("a guard that stayed awaiting for the whole job", "guard was armed on the core")
        def _(l, s, r): guard_of(l).update(states={"awaiting": 38}, last_state="awaiting")

        @mutant("a guard whose last word was not clean", "guard was armed on the core")
        def _(l, s, r): guard_of(l).update(last_state="awaiting")

        @mutant("a guard that saw evicted VRAM of the core", "guard was armed on the core")
        def _(l, s, r): guard_of(l, "c3")["core_evicted_max_mb"] = 0.5

        @mutant("a guard that was never given an evicted figure of the core", "guard was armed on the core")
        def _(l, s, r): guard_of(l)["core_evicted_max_mb"] = None

        @mutant("a job in which the spill was not judged for a stretch", "gateway's own guard judged the spill live")
        def _(l, s, r): guard_of(l)["spill_judged"] = [False, True]

        @mutant("a worker that judged another figure (amd-gtt)", "gateway's own guard judged the spill live")
        def _(l, s, r): guard_of(l)["spill_figures"] = ["amd-gtt"]

        @mutant("a worker whose events name no figure", "gateway's own guard judged the spill live")
        def _(l, s, r): guard_of(l)["spill_figures"] = []

        @mutant("a worker whose judged spill read above zero", "gateway's own guard judged the spill live")
        def _(l, s, r): guard_of(l)["worker_spill_max_mb"] = 0.5

        @mutant("a worker whose judged spill was never read", "gateway's own guard judged the spill live")
        def _(l, s, r): guard_of(l)["worker_spill_max_mb"] = None

        @mutant("a worker whose events carried an evicted figure the kernel did not report", "gateway's own guard judged the spill live")
        def _(l, s, r): guard_of(l)["evicted_unreported"] = 3

        @mutant("a gateway still on the pinned shared-memory formula", "judges the spill by evicted VRAM")
        def _(l, s, r): l["health_before"]["limits"].update(vram_shared_accounting="pinned", vram_shared_floor_mb=256.0, vram_shared_allowance_mb=256.0)

        @mutant("a gateway that kept the 256 MiB floor", "judges the spill by evicted VRAM")
        def _(l, s, r): l["health_before"]["limits"]["vram_shared_floor_mb"] = 256.0

        @mutant("a gateway that kept the 256 MiB allowance", "judges the spill by evicted VRAM")
        def _(l, s, r): l["health_before"]["limits"]["vram_shared_allowance_mb"] = 256.0

        @mutant("a gateway whose health does not name the rule", "judges the spill by evicted VRAM")
        def _(l, s, r): del l["health_before"]["limits"]["vram_shared_accounting"]

        @mutant("a worker that reports another AMD card (gfx1100)", "derives from its report")
        def _(l, s, r): l["health_before"]["hardware"].update(device="AMD Radeon RX 7900 XTX"); l["health_before"]["gpu"] = "AMD Radeon RX 7900 XTX"

        @mutant("a core result that names the nvidia vendor", "on the HIP device")
        def _(l, s, r): res(l, "c1")["backend"]["vendor"] = "nvidia"

        @mutant("a core whose ready line names the cuda backend", "core_ready line names")
        def _(l, s, r): (s / "core_stderr.log").write_text((s / "core_stderr.log").read_text(encoding="utf-8").replace('"backend": "hip"', '"backend": "cuda"'), encoding="utf-8")

        @mutant("a record that hashed the plugin under the CUDA key", "hip plugin and the core binary")
        def _(l, s, r): l["code"]["cuda_plugin_sha256"] = l["code"].pop("hip_plugin_sha256")

        @mutant("a host allocation in the CUDA plugin's file", "one host allocation")
        def _(l, s, r): l["host_memory_use"]["host_allocation_sites"][0].update(file="native/backends/cuda/src/cuda_context.cpp", flags="cudaHostAllocDefault")

        @mutant("a staging ring registered rather than allocated (a second allocation site)", "one host allocation")
        def _(l, s, r): l["host_memory_use"]["host_allocation_sites"].append({"file": "native/backends/hip/src/hip_context.cpp", "line": 500, "flags": "hipHostRegisterMapped"})

        @repo_mutant("a repository claim for the CUDA backend under the AMD cell's name", "carries this family's claim")
        def _(l, s, r): edit_claim_hip(s, lambda d: d.__setitem__("backend", "cuda"))

        @repo_mutant("a repository claim filed under the CUDA claim's name", "carries this family's claim")
        def _(l, s, r):
            quals = s.parent / "repo" / "native" / "qualification"
            (quals / f"h3_fasth3_omni_{P['claim_tag']}.json").rename(quals / "h3_fasth3_omni_cuda.json")

    for name, mutate, needle, on_repo_tables in [(*m, False) for m in mutants] + [(*m, True) for m in repo_mutants]:
        with tempfile.TemporaryDirectory(prefix="linux_h3_mut_", dir=scratch) as mut_tmp:
            legs2, session2, repo2 = synthetic(Path(mut_tmp), baseline_name, backend)
            legs2["_anchor"] = str(repo2 / "Temp" / "golden" / "anchor.safetensors")
            if on_repo_tables:
                repo_mode(legs2, session2)
            mutate(legs2, session2, repo2)
            verdict2, _ = judge(legs2, session2, repo2)
            hit = [c for c in verdict2.failed if needle.lower() in c["name"].lower()]
            if not verdict2.failed or not hit:
                failures += 1
                print(f"  NOT CAUGHT: {name} (wanted a failed check naming '{needle}'; failed: {[c['name'][:50] for c in verdict2.failed][:4]})")
            else:
                print(f"  caught: {name}")
    print(f"{label} ({baseline_name}): {len(mutants) + len(repo_mutants)} faults, {failures} not caught")
    return len(mutants) + len(repo_mutants), failures


def self_test() -> int:
    """Every baseline's self-test on its backend's profile, one after the other: a clean session of each passes and each fault of each is caught."""
    scratch = REPO / "Temp"
    scratch.mkdir(exist_ok=True)   # AGENTS.md rule 2: scratch lives under the tree's own Temp, never the system temp
    tried = missed = 0
    for backend, baseline_name in SELF_TEST_RUNS:
        t, m = self_test_profile(scratch, backend, baseline_name)
        tried, missed = tried + t, missed + m
    print(f"SELF-TEST {'PASS' if missed == 0 else 'FAIL'}: {tried} faults over {len(SELF_TEST_RUNS)} baselines of the cuda and hip profiles, {missed} not caught")
    return 0 if missed == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--legs")
    ap.add_argument("--no-receipt", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    if not args.legs:
        ap.error("--legs is required (or --self-test)")
    legs_path = Path(args.legs).resolve()
    legs = json.loads(legs_path.read_text(encoding="utf-8"))
    verdict, readings = judge(legs, legs_path.parent, REPO)
    print_report(verdict, readings)
    if not args.no_receipt:
        path = write_receipt(legs, legs_path, verdict, readings, REPO)
        print(f"\nreceipt {path.relative_to(REPO)}")
    return 0 if not verdict.failed else 1


if __name__ == "__main__":
    sys.exit(main())

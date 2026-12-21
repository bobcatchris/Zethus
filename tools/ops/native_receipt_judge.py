#!/usr/bin/env python
"""Native-only receipt judge (OpenCode, Lead QA; CPU only, reads a receipt and its clip; starts nothing, takes no lease).  Criteria: docs/NATIVE_RECEIPT_JUDGE.md (Argon).  Drafted 19:19, sha256 104cb401 in Temp/qa/native_judge; this repo copy differs only in the three path lines (ROOT).

Question it answers: is this generation receipt a NATIVE-ONLY proof?  Argon's four conditions (direct task 19:14, item 3) plus the evidence a receipt can carry
that a real, undamaged clip came out.  It is a judge of the RECEIPT and the clip it names; it does not run a job and says nothing about image quality.

Receipt fields it reads (zethus.generation-proof/v1, as written by the native proof runs, e.g. 20261107-232553_m458_ge3_c3_native_pass.json):
  top level : verdict, vram_shared_mb, vram{cap_mb, shared_limit_mb, peak_dedicated_mb, peak_shared_spill_mb, worker_peak_shared_spill_mb}, core_vram{peak_dedicated_mb, pid},
              core_guard{max_judged_excess_mb}, event_counts, checks[], request{model_id, seed}, execution_mode
  result    : execution_mode, engine, component_routes{}, hybrid_components[], kernel_ids[], frames, width, height, steps, memory_profile, output_file,
              worker_started_at, job_is_first_since_worker_start, staging, prestage_breakdown, poststage

THE CONDITIONS (every one must hold; the first that fails is reported with ALL the others still evaluated, so a failing receipt shows its whole picture):
  C1 ROUTE       result.execution_mode == "native" (and the top-level execution_mode, when present, agrees).  "hybrid" and "legacy" are NOT NATIVE.
  C2 NO WORKER   (a) result.engine is the native core ("zethus-core"); (b) no result.hybrid_components entry (absent or empty); (c) every result.component_routes value is
                 "native" or "not_used" (a "python_compatibility", "worker", "legacy" or unknown value fails and names the component); (d) the receipt carries no worker
                 staging evidence: no result.worker_started_at, no staging / prestage_breakdown / poststage, and event_counts has no worker_ready; (e) when a process sidecar is
                 given (--sidecar, a JSON list of {"t", "procs":[{"pid","name","cmd"}], "registered_workers":[pid,...]} sampled during the job, as native/tools/gateway_session/proc_sidecar.py
                 writes it), no sample shows an engine worker.  The worker is an anonymous multiprocessing spawn child (backend/app/engine/worker.py), so three kinds of evidence count, each
                 named in the reason: REGISTRY (a pid in the sample's registered_workers, the engine's own pid registry %LOCALAPPDATA%\\Zethus\\workers.pids; a registered pid that is not in
                 that sample's process list is still a failure and the reason says it may be a stale entry), SPAWN (a python process whose command line holds spawn_main or --multiprocessing-fork),
                 COMMAND (a python process whose command line names the worker module).  Without a sidecar the receipt can show the worker's ABSENCE ONLY AS EVIDENCE, never as an OS fact; the
                 verdict says so.  A sidecar of fewer than 2 samples covers no interval and the verdict says that too.
  C3 SPILL       shared GPU spill is exactly 0.0 MB after pinned-host subtraction: vram_shared_mb == 0, vram.peak_shared_spill_mb == 0, vram.worker_peak_shared_spill_mb in
                 (0, null), vram.shared_limit_mb == 0 (AGENTS.md rule 4), core_guard.max_judged_excess_mb in (0, absent), and no vram_violation event.  A nonzero reading is a bug.
  C4 PROFILE/PEAK result.memory_profile == 4; vram.cap_mb == 20876; vram.peak_dedicated_mb <= 20876.0; core_vram.peak_dedicated_mb <= 20876.0 when the core's own counters are present.
  C5 MEDIA       the clip named by result.output_file exists, decodes, has result.frames frames at result.width x result.height, is not blank (mean luma >= 8) and has picture in it
                 (frame std >= 4, and the frames are not all identical).  The receipt's own verdict is PASS and none of its own checks[] is ok:false.
  C6 KERNELS     result.kernel_ids is non-empty (the core ran a kernel; a receipt with none did not run a model), and every id names a device
                 backend the tree builds and a kernel ("<backend>.<kernel>", backend hip or cuda: native/backends/).  The conformance build's
                 "mock" is a stand-in and the stage record's "core" an unnamed device: neither says a card ran anything.
STILLS (handoff 2026-12-20).  A still is recognised by its output file's suffix (.png, .webp, .jpg, .jpeg: the dit2d pipelines - Krea2 Turbo, Noct and
  Raw, Qwen Image 2.1, ...).  Its result carries the still pipeline's stage record (native/core/src/ipc/dit2d_receipt.cpp), written as each stage
  ends from what the stage's own calls submitted to the host layer, and that record is the proof:
  C2 (c)     every route is one of the still record's own words: "native" (ran in the core), "unused" (the job had no such stage), "host" (the
             core's CPU export, no model), "not_used".  "staged" - the gateway supplied a stage's output - and any other word is refused.
             component_routes.transformer is "native".
  C2 record  stage_kernels.transformer is non-empty and every id is a device kernel; stage_work.transformer.gemms >= 1 (a denoise step is GEMMs: a
             stage that submitted none ran no model).  A still whose result carries no stage record is NOT NATIVE: its denoise is unproven.
             The record is read from the result, or from the receipt's top level where tools/ops/run_generation_test.py carries it.
  C2 (d)     no staging, prestage_breakdown, poststage or staged_text, and no worker_ready event, as for a video.  result.worker_started_at is
             NOT refused for a still: the gateway stamps the dispatcher's start on every result it relays (engine_bridge.py, after the core's
             result), and on a native-only build that process runs no model - the stage record is the proof, not the stamp's absence.  The
             verdict's notes say so.  --allow-staged-text does not carry a still: that exception is the H3 text encoder's.
  C4         result.memory_profile is one of the memory manager's own profiles (1, 2 or 4: config.MEMORY_PROFILES).  A still runs on the kind
             split's 1, or on what the model layer's default names for it (a Krea2 Turbo still has run on 4).  The peak rules are the same.
  C5         the picture named by result.output_file exists, decodes, is result.width x result.height, says one frame, is not blank (mean luma
             >= 8) and has picture in it (std >= 4).  A still that passes is NATIVE PASS.
C2(d) ALLOWED GATEWAY STAGING (Z-730): result.staging may carry the six keys the all-core design writes (text_stage, text_cache, tokens, token_ids_sha256,
video_noise, audio_noise) plus the gateway's own job and routing metadata (dir, prompt, family, seed, geometry, attention_mode, attention_requested,
encoder_checkpoint, decode_stage, noise_tape).  Any other key is refused, and text_hidden_states stays refused: that is the worker text encoder's own
output, not an envelope fact.  result.poststage.produced_media may be False or absent (None): the core writes the clip itself and does not always stamp
the field, so its absence is no evidence of a worker.
Options: --expect-family F (result.family, the family the CORE says it ran, must equal F, e.g. h3_fasth3_omni_w4a8 for the Z-686 switch; R4: the request's model name is what was asked, result.family is what ran,
and a receipt that names no result.family cannot satisfy the option); --allow-staged-text names the ONE worker piece Argon allowed until the H3 text encoder
is native (Z-690): result.hybrid_components == ["text_encoder"] exactly, every other route native/not_used, and the verdict reads NATIVE PASS WITH STAGED TEXT, never NATIVE PASS; C1 then
accepts "hybrid" and C2 (a), (b), (d) are waived (the staging is the named exception), (c) still holds for every other component.

VERDICTS: NATIVE PASS (C1..C6 hold); NATIVE PASS WITH STAGED TEXT (the same, under --allow-staged-text); CORE MODELS, GATEWAY STAGED (all neural network models ran natively in zethus-core, tokens and tape staged by gateway); NOT NATIVE (any condition fails; the reasons are listed, each tagged C1..C6);
NOT JUDGED (the receipt or the clip cannot be read: no verdict about the route).
CLAIM LIMIT: it says the receipt is a native-only proof by these conditions and the clip is a real clip of the stated size.  It does not say the video is good or follows the prompt, that
another seed or model would pass, or that the OS had no worker unless a sidecar was given.

CLI:  --criteria | --selftest | --receipt R [--allow-staged-text] [--expect-family F] [--sidecar F] [--out F]
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(os.environ.get("ZETHUS_ROOT") or Path(__file__).resolve().parents[2])   # the repo root; scratch lives under ROOT/Temp (AGENTS.md rule 2)
CAP_MB = 20876.0
PROFILE = 4
NATIVE_ENGINE = "zethus-core"
OK_ROUTES = ("native", "not_used")
# A still's stage record (native/core/src/ipc/dit2d_receipt.cpp): a stage that ran in the core, one the job did not need, the core's own
# CPU export. "staged" - the gateway supplied a stage's output - is refused like every other word.
STILL_OK_ROUTES = ("native", "not_used", "unused", "host")
STILL_SUFFIXES = (".png", ".webp", ".jpg", ".jpeg")
STILL_PROFILES = (1, 2, 4)        # config.MEMORY_PROFILES: a still runs on the kind split's 1, or on the model layer's default for it
# The device backends the tree builds (native/backends/). A kernel id is "<backend>.<kernel>": the conformance build's "mock" is a stand-in
# and the stage record's "core" an unnamed device, so neither says a card ran anything.
DEVICE_BACKENDS = ("hip", "cuda")
MIN_LUMA, MIN_STD = 8.0, 4.0
WORKER_MARKERS = ("engine\\worker.py", "engine/worker.py", "app.engine.worker", "engine.worker")
SPAWN_MARKERS = ("spawn_main", "--multiprocessing-fork")   # the engine worker's own command line (worker.py: a spawn-context child is anonymous)


def _is_python(name: str) -> bool:
    n = str(name or "").lower()
    return "python" in n or n.startswith("py.")


def worker_hits(sidecar: list) -> list:
    """Every (t, pid, evidence, note) at which a sidecar sample shows an engine worker; evidence is registry, spawn or command.

    registry: the pid is in the sample's registered_workers (digits only, as worker.py reads the file).  A registered pid is a worker whether or not the
    sample's process list holds it; when it does not, the note says so (a crashed worker leaves its entry behind), and the verdict is the same."""
    hits = []
    for s in sidecar:
        procs = s.get("procs") or []
        live = {p.get("pid") for p in procs}
        for pid in s.get("registered_workers") or []:
            if str(pid).isdigit():
                pid = int(pid)
                hits.append((s.get("t"), pid, "registry", "" if pid in live else "not in that sample's process list: may be a stale registry entry"))
        for p in procs:
            if not _is_python(p.get("name")):
                continue
            cmd = str(p.get("cmd") or "")
            if any(m in cmd for m in SPAWN_MARKERS):
                hits.append((s.get("t"), p.get("pid"), "spawn", ""))
            if any(m in cmd for m in WORKER_MARKERS):
                hits.append((s.get("t"), p.get("pid"), "command", ""))
    return hits
STAGING_KEYS = ("worker_started_at", "staging", "prestage_breakdown", "poststage")

VERDICT_NATIVE_PASS = "NATIVE PASS"
VERDICT_NATIVE_PASS_WITH_STAGED_TEXT = "NATIVE PASS WITH STAGED TEXT"
VERDICT_CORE_MODELS_GATEWAY_STAGED = "CORE MODELS, GATEWAY STAGED"
VERDICT_NOT_NATIVE = "NOT NATIVE"
VERDICT_NOT_JUDGED = "NOT JUDGED"
# the verdicts that mean the receipt is a pass; the CLI's exit code reads this tuple (Z-730: CORE MODELS, GATEWAY STAGED
# was added as a verdict at Z-712 but the exit code still read only NATIVE PASS, so a granted verdict exited 1)
PASSING_VERDICTS = (VERDICT_NATIVE_PASS, VERDICT_NATIVE_PASS_WITH_STAGED_TEXT, VERDICT_CORE_MODELS_GATEWAY_STAGED)

EXPLANATION_CORE_MODELS_GATEWAY_STAGED = "NO MODEL COMPONENT RAN IN THE WORKER; the gateway staged tokens and tape"

ALLOWED_GATEWAY_STAGING_KEYS = frozenset({
    "text_cache",
    "text_stage",
    "tokens",
    "token_ids_sha256",
    "video_noise",
    "audio_noise",
    # Gateway job and routing metadata (harmless envelope facts; not model executions).  Z-730: the gateway writes these
    # beside the staging keys, so an allowlist cut against a synthetic fixture refused its own receipts (the int8 family's
    # Z-253 receipts and the W4A8 family's three W4A8-1 receipts carry them).
    "dir",
    "prompt",
    "family",
    "seed",
    "geometry",
    "attention_mode",
    "attention_requested",
    "encoder_checkpoint",
    "decode_stage",
    "noise_tape",
    # Z-845 IPC 1.6/1.9: the core's own picture stage writes which pictures it made and what
    # they were (first/end frames and FastH3 references, their file names, sizes and digests).
    # They are gateway envelope facts about RAW PIXELS, not a worker model execution.
    "picture_stage",
    "pictures",
})


def sha_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def clip_facts(path: Path, want_frames, want_w, want_h) -> tuple[dict, list[str]]:
    bad: list[str] = []
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    if not frames:
        return {"decoded": False}, [f"C5 the clip {path} does not decode"]
    h, w = frames[0].shape[:2]
    luma = np.array([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames], dtype=np.float32)
    facts = {"decoded": True, "frames": len(frames), "width": w, "height": h, "mean_luma": round(float(luma.mean()), 2),
             "frame_std": round(float(luma.std(axis=(1, 2)).mean()), 2), "identical": bool(len(frames) > 1 and float(np.abs(luma - luma[0]).max()) == 0.0)}
    if want_frames is not None and len(frames) != int(want_frames):
        bad.append(f"C5 the clip has {len(frames)} frames, the receipt says {want_frames}")
    if want_w is not None and want_h is not None and (w, h) != (int(want_w), int(want_h)):
        bad.append(f"C5 the clip is {w}x{h}, the receipt says {want_w}x{want_h}")
    if facts["mean_luma"] < MIN_LUMA:
        bad.append(f"C5 the clip is blank (mean luma {facts['mean_luma']} < {MIN_LUMA})")
    if facts["frame_std"] < MIN_STD:
        bad.append(f"C5 the clip has no picture in it (frame std {facts['frame_std']} < {MIN_STD})")
    if facts["identical"]:
        bad.append("C5 every frame is identical")
    return facts, bad


def still_facts(path: Path, want_frames, want_w, want_h) -> tuple[dict, list[str]]:
    """C5 for a still: one picture, read as a picture (the clip reader is a video reader)."""
    bad: list[str] = []
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        return {"decoded": False}, [f"C5 the still {path} does not decode"]
    h, w = img.shape[:2]
    luma = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    facts = {"decoded": True, "frames": 1, "width": w, "height": h, "mean_luma": round(float(luma.mean()), 2),
             "frame_std": round(float(luma.std()), 2), "identical": False}
    if want_frames is not None and _num(want_frames) != 1.0:
        bad.append(f"C5 the receipt says {want_frames} frames for a still (one picture)")
    if want_w is not None and want_h is not None and (w, h) != (int(want_w), int(want_h)):
        bad.append(f"C5 the still is {w}x{h}, the receipt says {want_w}x{want_h}")
    if facts["mean_luma"] < MIN_LUMA:
        bad.append(f"C5 the still is blank (mean luma {facts['mean_luma']} < {MIN_LUMA})")
    if facts["frame_std"] < MIN_STD:
        bad.append(f"C5 the still has no picture in it (std {facts['frame_std']} < {MIN_STD})")
    return facts, bad


def _is_still(res: dict) -> bool:
    return Path(str(res.get("output_file") or "")).suffix.lower() in STILL_SUFFIXES


def _kernel_id_problem(kernels) -> str | None:
    """The first kernel id that does not name a device backend the tree builds and a kernel, or None."""
    for kernel in kernels or []:
        backend, dot, name = str(kernel).partition(".")
        if not dot or backend not in DEVICE_BACKENDS or not name.strip("."):
            return (f"kernel id {kernel!r} names no device backend and kernel (the tree builds {' and '.join(DEVICE_BACKENDS)}; "
                    "a kernel id is <backend>.<kernel>)")
    return None


def _stage_record_problem(res: dict, rec: dict) -> str | None:
    """The still's denoise, proven from the pipeline's stage record (the result's, or the receipt's top level where the generation runner
    carries it). None when it is proven; otherwise what is missing."""
    stage_kernels = res.get("stage_kernels") or rec.get("stage_kernels")
    stage_work = res.get("stage_work") or rec.get("stage_work")
    if not stage_kernels and not stage_work:
        return "the result carries no stage record: the denoise stage's execution is unproven (stage_kernels, stage_work)"
    kernels = (stage_kernels or {}).get("transformer")
    if not kernels:
        return "stage_kernels.transformer is empty: the denoise stage published no kernel"
    problem = _kernel_id_problem(kernels)
    if problem:
        return "stage_kernels.transformer: " + problem
    gemms = ((stage_work or {}).get("transformer") or {}).get("gemms")
    if isinstance(gemms, bool) or not isinstance(gemms, (int, float)) or gemms < 1:
        return f"stage_work.transformer.gemms is {gemms!r}: the denoise stage submitted no GEMM"
    return None


def resolve_clip(p) -> Path:
    p = Path(str(p or ""))
    if p.is_file():
        return p
    for folder in ("videos", "images"):
        alt = ROOT / "outputs" / folder / p.name
        if p.name and alt.is_file():
            return alt
    return p


def judge_receipt(rec: dict, allow_staged_text: bool = False, expect_family: str | None = None, sidecar: list | None = None,
                  clip_override: Path | None = None, expect_transformer_file: str | None = None,
                  expect_transformer_bytes: int | None = None) -> dict:
    res = rec.get("result") or {}
    req = rec.get("request") or {}
    vram = rec.get("vram") or {}
    bad: list[str] = []
    notes: list[str] = []
    mode = res.get("execution_mode")
    top_mode = rec.get("execution_mode")
    hybrid = res.get("hybrid_components") or []
    routes = res.get("component_routes") or {}

    # C1 ROUTE
    allowed_modes = ("native", "hybrid") if allow_staged_text else ("native",)
    if mode not in allowed_modes:
        bad.append(f"C1 result.execution_mode is {mode!r}, not native")
    if top_mode is not None and top_mode != mode:
        bad.append(f"C1 the top-level execution_mode {top_mode!r} disagrees with result.execution_mode {mode!r}")

    # C2 NO WORKER
    staged_text_only = allow_staged_text and list(hybrid) == ["text_encoder"]
    # A still never takes the H3 gateway-staged branch: nothing is staged for it, and any staging key on it is refused below.
    still_file = _is_still(res)
    is_still = still_file and not staged_text_only
    is_all_core_candidate = (
        not staged_text_only
        and not still_file
        and (
            bool(res.get("staged_text"))
            or bool(res.get("poststage"))
            or "text_stage" in (res.get("staging") or {})
        )
    )
    if is_all_core_candidate:
        if res.get("engine") != NATIVE_ENGINE:
            bad.append(f"C2 result.engine is {res.get('engine')!r}, not {NATIVE_ENGINE!r}")
        if hybrid:
            bad.append(f"C2 result.hybrid_components is {list(hybrid)!r}, not empty")
        if not routes:
            bad.append("C2 the receipt carries no component_routes")
        else:
            for comp in ("transformer", "text_encoder", "video_vae", "audio_vae"):
                r = routes.get(comp)
                if r != "native":
                    bad.append(f"C2 component_routes[{comp!r}] is {r!r}, expected 'native'")
            vp = routes.get("veda_predictor")
            if vp is not None and vp not in OK_ROUTES:
                bad.append(f"C2 component_routes['veda_predictor'] is {vp!r}, expected 'native' or 'not_used'")
            for comp, r in routes.items():
                r_str = str(r).lower()
                if "worker" in r_str or "python" in r_str:
                    bad.append(f"C2 component_routes[{comp!r}] is {r!r}, no route may be worker or python")

        # Core Text Execution
        st = res.get("staged_text")
        if not isinstance(st, dict):
            bad.append("C2 result.staged_text is missing or empty")
        else:
            if st.get("source") != "core_qwen3vl":
                bad.append(f"C2 result.staged_text.source is {st.get('source')!r}, expected 'core_qwen3vl'")
            enc_tokens = st.get("encoder_tokens")
            if enc_tokens is None or not isinstance(enc_tokens, (int, float)) or enc_tokens <= 0:
                bad.append(f"C2 result.staged_text.encoder_tokens is {enc_tokens!r}, expected > 0")
            if not st.get("token_ids_sha256"):
                bad.append("C2 result.staged_text.token_ids_sha256 is missing or empty")

        staging = res.get("staging")
        if not isinstance(staging, dict):
            bad.append("C2 result.staging is missing or empty")
        else:
            if staging.get("text_stage") != "core_qwen3vl":
                bad.append(f"C2 result.staging.text_stage is {staging.get('text_stage')!r}, expected 'core_qwen3vl'")
            if "text_hidden_states" in staging:
                bad.append("C2 result.staging carries text_hidden_states (worker text encoder evidence)")
            tc = staging.get("text_cache")
            if isinstance(tc, dict) and tc.get("hit"):
                bad.append("C2 result.staging.text_cache has hit=True (worker cache hit)")
            elif tc is True or tc == "hit":
                bad.append("C2 result.staging.text_cache indicates a cache hit")
            disallowed = sorted(set(staging.keys()) - ALLOWED_GATEWAY_STAGING_KEYS)
            if disallowed:
                bad.append(f"C2 result.staging contains disallowed key(s): {disallowed}")

        # Core Decode Execution
        poststage = res.get("poststage")
        if not isinstance(poststage, dict):
            bad.append("C2 result.poststage is missing or empty")
        else:
            if poststage.get("source") != "core":
                bad.append(f"C2 result.poststage.source is {poststage.get('source')!r}, expected 'core'")
            f_dec = poststage.get("frames_decoded")
            if f_dec is None or not isinstance(f_dec, (int, float)) or f_dec <= 0:
                bad.append(f"C2 result.poststage.frames_decoded is {f_dec!r}, expected > 0")
            if poststage.get("produced_media") not in (False, None):
                bad.append(f"C2 result.poststage.produced_media is {poststage.get('produced_media')!r}, expected False or None")

        # Prestage Breakdown
        pb = res.get("prestage_breakdown")
        if isinstance(pb, dict):
            enc_ms = _num(pb.get("encode_ms"))
            if enc_ms is not None and enc_ms > 0:
                bad.append(f"C2 prestage_breakdown.encode_ms is {pb.get('encode_ms')}, expected 0 or absent")
            enc_load_ms = _num(pb.get("encoder_load_ms"))
            if enc_load_ms is not None and enc_load_ms > 0:
                bad.append(f"C2 prestage_breakdown.encoder_load_ms is {pb.get('encoder_load_ms')}, expected 0 or absent")

        if (rec.get("event_counts") or {}).get("worker_ready"):
            bad.append(f"C2 event_counts.worker_ready is {rec['event_counts']['worker_ready']} (a worker started)")

        if sidecar is not None:
            hits = worker_hits(sidecar)
            for s in sidecar:
                for p in (s.get("procs") or []):
                    if _is_python(p.get("name")) or any(m in str(p.get("cmd") or "") for m in SPAWN_MARKERS + WORKER_MARKERS):
                        mm = _num(p.get("model_memory")) or _num(p.get("model_memory_mb"))
                        if mm is not None and mm > 0:
                            bad.append(f"C2 the process sidecar shows a worker with model memory ({mm} MB)")
                        if p.get("model_loaded") or p.get("models") or p.get("model"):
                            bad.append(f"C2 the process sidecar shows a worker with a loaded model")
            notes.append(f"process sidecar: {len(sidecar)} samples, {len(hits)} worker hit(s)" + (" (worker staged tokens and tape)" if hits else ""))
            if len(sidecar) < 2:
                notes.append("the sidecar has fewer than 2 samples: it covers no interval of the job, so it shows no worker absence")
        else:
            notes.append("no process sidecar given: the worker's absence is shown by the receipt's evidence only, not by an OS sample")
    else:
        if res.get("engine") != NATIVE_ENGINE and not staged_text_only:
            bad.append(f"C2 result.engine is {res.get('engine')!r}, not {NATIVE_ENGINE!r}")
        if hybrid and not staged_text_only:
            bad.append(f"C2 result.hybrid_components is {list(hybrid)!r}, not empty")
        if allow_staged_text and hybrid and not staged_text_only:
            bad.append("C2 --allow-staged-text permits only ['text_encoder']")
        if still_file and staged_text_only:
            bad.append("C2 --allow-staged-text is the H3 text encoder's exception; a still has none (every stage is the core's own, or the still is not native)")
        for comp, route in routes.items():
            if staged_text_only and comp == "text_encoder":
                continue
            if is_still:
                if route not in STILL_OK_ROUTES:
                    bad.append(f"C2 component_routes[{comp!r}] is {route!r}, not one of the still record's own words {STILL_OK_ROUTES}")
            elif route not in OK_ROUTES:
                bad.append(f"C2 component_routes[{comp!r}] is {route!r}, not native or not_used")
        if not routes:
            bad.append("C2 the receipt carries no component_routes")
        if is_still:
            if routes.get("transformer") != "native":
                bad.append(f"C2 component_routes['transformer'] is {routes.get('transformer')!r}, expected 'native' (the denoise ran in the core)")
            record = _stage_record_problem(res, rec)
            if record:
                bad.append("C2 " + record)
        if not staged_text_only:
            for k in STAGING_KEYS:
                if is_still and k == "worker_started_at":
                    continue    # the dispatcher's start stamp: the gateway writes it on every result it relays
                if res.get(k) not in (None, {}, [], False, ""):
                    bad.append(f"C2 result.{k} is present (worker staging evidence)")
            if is_still and res.get("staged_text") not in (None, {}, [], False, ""):
                bad.append("C2 result.staged_text is present (worker staging evidence)")
            if (rec.get("event_counts") or {}).get("worker_ready"):
                bad.append(f"C2 event_counts.worker_ready is {rec['event_counts']['worker_ready']} (a worker started)")
        if sidecar is not None:
            hits = worker_hits(sidecar)
            if hits and not staged_text_only:
                kinds = sorted({h[2] for h in hits})
                pids = sorted({h[1] for h in hits if h[1] is not None})
                first = hits[0]
                bad.append(f"C2 the process sidecar shows an engine worker at t={first[0]} (pid {first[1]}, evidence {'+'.join(kinds)}, pids {pids}, {len(hits)} hit(s))"
                           + (f"; {first[3]}" if first[3] else ""))
            notes.append(f"process sidecar: {len(sidecar)} samples, {len(hits)} worker hit(s)" + (" (a worker is expected: staged text)" if hits and staged_text_only else ""))
            if len(sidecar) < 2:
                notes.append("the sidecar has fewer than 2 samples: it covers no interval of the job, so it shows no worker absence")
        else:
            notes.append("no process sidecar given: the worker's absence is shown by the receipt's evidence only, not by an OS sample")
        if is_still:
            notes.append("a still: worker_started_at is the dispatcher's start stamp, which the gateway writes on every result it relays; the "
                         "stage record is the proof that no model ran outside the core, not the stamp's absence")

    # C3 SPILL
    sh = _num(rec.get("vram_shared_mb"))
    if sh is None or sh != 0.0:
        bad.append(f"C3 vram_shared_mb is {rec.get('vram_shared_mb')!r}, not 0.0")
    for k in ("peak_shared_spill_mb",):
        v = _num(vram.get(k))
        if v is None or v != 0.0:
            bad.append(f"C3 vram.{k} is {vram.get(k)!r}, not 0.0")
    v = vram.get("worker_peak_shared_spill_mb")
    if v is not None and _num(v) != 0.0:
        bad.append(f"C3 vram.worker_peak_shared_spill_mb is {v!r}, not 0.0")
    v = _num(vram.get("shared_limit_mb"))
    if v is None or v != 0.0:
        bad.append(f"C3 vram.shared_limit_mb is {vram.get('shared_limit_mb')!r}, not 0.0 (AGENTS.md rule 4)")
    cg = (rec.get("core_guard") or {}).get("max_judged_excess_mb")
    if cg is not None and _num(cg) != 0.0:
        bad.append(f"C3 core_guard.max_judged_excess_mb is {cg!r}, not 0.0")
    if (rec.get("event_counts") or {}).get("vram_violation"):
        bad.append("C3 the receipt counts a vram_violation event")

    # C4 PROFILE / PEAK
    if is_still:
        if res.get("memory_profile") not in STILL_PROFILES:
            bad.append(f"C4 result.memory_profile is {res.get('memory_profile')!r}, not one of the memory manager's own profiles {STILL_PROFILES}")
    elif res.get("memory_profile") != PROFILE:
        bad.append(f"C4 result.memory_profile is {res.get('memory_profile')!r}, not {PROFILE}")
    if _num(vram.get("cap_mb")) != CAP_MB:
        bad.append(f"C4 vram.cap_mb is {vram.get('cap_mb')!r}, not {CAP_MB}")
    pk = _num(vram.get("peak_dedicated_mb"))
    if pk is None:
        bad.append("C4 vram.peak_dedicated_mb is missing")
    elif pk > CAP_MB:
        bad.append(f"C4 vram.peak_dedicated_mb {pk} exceeds {CAP_MB}")
    cp = _num((rec.get("core_vram") or {}).get("peak_dedicated_mb"))
    if cp is not None and cp > CAP_MB:
        bad.append(f"C4 core_vram.peak_dedicated_mb {cp} exceeds {CAP_MB}")

    # C6 KERNELS
    kernels = res.get("kernel_ids") or rec.get("kernel_ids")
    if not kernels:
        bad.append("C6 the receipt names no kernel_ids")
    else:
        shape = _kernel_id_problem(kernels)
        if shape:
            bad.append("C6 " + shape)

    # receipt's own verdict and checks
    if rec.get("verdict") != "PASS":
        bad.append(f"C5 the receipt's own verdict is {rec.get('verdict')!r}, not PASS")
    for c in rec.get("checks") or []:
        if isinstance(c, dict) and c.get("ok") is False:
            bad.append(f"C5 the receipt's own check failed: {c.get('name')}")
    if expect_family:
        ran = res.get("family")
        if not ran:
            bad.append(f"C5 result.family is absent: the receipt does not say which family the core ran, so {expect_family!r} cannot be confirmed (the request's model name is not evidence)")
        elif str(ran).lower() != expect_family.lower():
            bad.append(f"C5 result.family is {ran!r}, expected {expect_family!r} (request.model_id {req.get('model_id')!r} is what was asked, not what ran)")

    # R3: the transformer file the core says it located (result.transformer_file / transformer_bytes, Z-687); the request's model name proves nothing
    if expect_transformer_file:
        tf = res.get("transformer_file")
        if not tf:
            bad.append(f"C5 result.transformer_file is absent: the receipt does not say which file the core loaded, so {expect_transformer_file!r} cannot be confirmed (the request's model name is not evidence)")
        elif str(tf).lower() != expect_transformer_file.lower():
            bad.append(f"C5 result.transformer_file is {tf!r}, expected {expect_transformer_file!r} (request.model_id {req.get('model_id')!r} is what was asked, not what loaded)")
    if expect_transformer_bytes is not None:
        tb = res.get("transformer_bytes")
        if tb is None:
            bad.append(f"C5 result.transformer_bytes is {'absent' if 'transformer_bytes' not in res else 'null (the size could not be read)'}, so {expect_transformer_bytes} cannot be confirmed")
        elif isinstance(tb, bool) or not isinstance(tb, int) or tb != expect_transformer_bytes:
            bad.append(f"C5 result.transformer_bytes is {tb!r}, expected {expect_transformer_bytes}")

    # C5 MEDIA
    clip = clip_override or resolve_clip(res.get("output_file"))
    facts = {"clip": str(clip), "kind": "still" if still_file else "video", "mode": mode, "hybrid_components": list(hybrid), "routes": routes,
             "peak_dedicated_mb": pk, "core_peak_dedicated_mb": cp, "memory_profile": res.get("memory_profile"), "model": req.get("model_id")}
    if not clip.is_file():
        return {"verdict": "NOT JUDGED", "reasons": [f"the clip {clip} is missing; no verdict about the route"], "facts": facts, "notes": notes}
    if still_file:
        cf, cbad = still_facts(clip, res.get("frames"), res.get("width"), res.get("height"))
    else:
        cf, cbad = clip_facts(clip, res.get("frames"), res.get("width"), res.get("height"))
    facts["clip_facts"] = cf
    facts["clip_sha256"] = sha_file(clip)
    if not cf.get("decoded"):
        return {"verdict": "NOT JUDGED", "reasons": cbad, "facts": facts, "notes": notes}
    bad += cbad

    if bad:
        return {"verdict": VERDICT_NOT_NATIVE, "reasons": bad, "facts": facts, "notes": notes}
    if staged_text_only:
        return {"verdict": VERDICT_NATIVE_PASS_WITH_STAGED_TEXT, "reasons": [], "facts": facts, "notes": notes}
    if is_all_core_candidate:
        notes.append(EXPLANATION_CORE_MODELS_GATEWAY_STAGED)
        return {
            "verdict": VERDICT_CORE_MODELS_GATEWAY_STAGED,
            "explanation": EXPLANATION_CORE_MODELS_GATEWAY_STAGED,
            "reasons": [],
            "facts": facts,
            "notes": notes,
        }
    return {"verdict": VERDICT_NATIVE_PASS, "reasons": [], "facts": facts, "notes": notes}


# ------------------------------------------------------------------------------------------------ self test
_fails: list[str] = []


def check(cond: bool, what: str) -> None:
    print(("[PASS] " if cond else "[FAIL] ") + what)
    if not cond:
        _fails.append(what)


def _good(clip: Path) -> dict:
    return {"verdict": "PASS", "execution_mode": "native", "vram_shared_mb": 0.0, "request": {"model_id": "FastH3-Omni-8-Step-V1-pruned_rank8_w4a8_mixed", "seed": 1},
            "vram": {"cap_mb": 20876.0, "shared_limit_mb": 0.0, "peak_dedicated_mb": 15000.0, "peak_shared_spill_mb": 0.0, "worker_peak_shared_spill_mb": None},
            "core_vram": {"pid": 1, "peak_dedicated_mb": 14800.0}, "core_guard": {"max_judged_excess_mb": 0.0}, "event_counts": {"job_started": 1, "vram": 40, "job_completed": 1},
            "checks": [{"name": "job completed", "ok": True}],
            "result": {"execution_mode": "native", "engine": "zethus-core", "component_routes": {"text_encoder": "native", "transformer": "native", "video_vae": "native",
                       "audio_vae": "native", "veda_predictor": "not_used"}, "hybrid_components": [], "kernel_ids": ["hip.gemm"], "frames": 9, "width": 64, "height": 48,
                       "memory_profile": 4, "output_file": str(clip), "steps": 8, "family": "h3_fasth3_omni_w4a8"}}


def _write_clip(path: Path, blank: bool = False, same: bool = False, frames: int = 9, size=(64, 48)) -> None:
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 24, size)
    rng = np.random.default_rng(3)
    base = rng.integers(40, 220, (size[1], size[0], 3), dtype=np.uint8)
    for i in range(frames):
        if blank:
            f = np.zeros((size[1], size[0], 3), np.uint8)
        elif same:
            f = base.copy()
        else:
            f = np.roll(base, i * 3, axis=1)
        w.write(f)
    w.release()


def _write_still(path: Path, blank: bool = False, size=(64, 48)) -> None:
    img = np.zeros((size[1], size[0], 3), np.uint8) if blank else np.random.default_rng(5).integers(40, 220, (size[1], size[0], 3), dtype=np.uint8)
    cv2.imwrite(str(path), img)


def _good_still(path: Path, profile: int = 4) -> dict:
    """A still as the core and the gateway write it: the dit2d result with the pipeline's stage record (dit2d_receipt.cpp), the gateway's
    dispatcher stamp, and a memory profile the manager owns (the model layer may put a still on 4; the kind split gives it 1)."""
    rec = _good(path)
    rec["request"]["model_id"] = "Krea2Turbo_quanto_bf16_int8"
    rec["result"] = {
        "execution_mode": "native", "engine": "zethus-core", "family": "krea2_turbo", "hybrid_components": [],
        "component_routes": {"vision_encoder": "unused", "text_encoder": "native", "vae_encoder": "unused",
                             "transformer": "native", "vae_decoder": "native", "export": "host"},
        "kernel_ids": ["hip.op.row_norm", "hip.gemm", "hip.weight_decode", "hip.op.conv"],
        "stage_kernels": {"vision_encoder": [], "text_encoder": ["hip.op.row_norm", "hip.gemm"], "vae_encoder": [],
                          "transformer": ["hip.gemm", "hip.weight_decode"], "vae_decoder": ["hip.op.conv"], "export": []},
        "stage_work": {"text_encoder": {"ms": 250, "gemms": 7, "ops": 11}, "transformer": {"ms": 4000, "gemms": 112, "ops": 9000},
                       "vae_decoder": {"ms": 900, "gemms": 0, "ops": 400}, "export": {"ms": 40, "gemms": 0, "ops": 0}},
        "frames": 1, "width": 64, "height": 48, "memory_profile": profile, "output_file": str(path), "steps": 4,
        "worker_started_at": "2026-12-20T10:00:00", "job_is_first_since_worker_start": True, "bank_plan": {"budget_mb": 0},
    }
    return rec


def selftest() -> int:
    (ROOT / "Temp").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(ROOT / "Temp")) as td:
        d = Path(td)
        clip = d / "ok.mp4"; _write_clip(clip)
        good = _good(clip)
        r = judge_receipt(good, expect_family="h3_fasth3_omni_w4a8")
        check(r["verdict"] == "NATIVE PASS", f"a clean native receipt is NATIVE PASS ({r['verdict']}, {r['reasons']})")

        def mut(fn, tag, want, **kw):
            rec = copy.deepcopy(good); fn(rec)
            out = judge_receipt(rec, **kw)
            check(out["verdict"] == "NOT NATIVE" and any(x.startswith(want) for x in out["reasons"]), f"{tag}: NOT NATIVE with a {want} reason ({out['verdict']}: {out['reasons'][:2]})")
            return out

        mut(lambda x: x["result"].update(execution_mode="hybrid"), "execution_mode hybrid", "C1")
        mut(lambda x: x["result"].update(execution_mode="legacy"), "execution_mode legacy", "C1")
        mut(lambda x: x.update(execution_mode="legacy"), "top-level mode disagrees", "C1")
        mut(lambda x: x["result"].update(engine="python-worker"), "engine is the python worker", "C2")
        mut(lambda x: x["result"].update(hybrid_components=["text_encoder"]), "a hybrid component listed", "C2")
        mut(lambda x: x["result"]["component_routes"].update(video_vae="python_compatibility"), "video_vae on python_compatibility", "C2")
        mut(lambda x: x["result"]["component_routes"].update(text_encoder="worker"), "text_encoder on the worker", "C2")
        mut(lambda x: x["result"].update(component_routes={}), "no component_routes", "C2")
        mut(lambda x: x["result"].update(worker_started_at="Saturday"), "worker_started_at present", "C2")
        mut(lambda x: x["result"].update(staging={"root": "x"}), "staging present", "C2")
        mut(lambda x: x["event_counts"].update(worker_ready=1), "a worker_ready event", "C2")
        side = [{"t": 1.0, "procs": [{"pid": 7, "name": "python.exe", "cmd": "python S:\\Zethus\\backend\\app\\engine\\worker.py"}]}]
        out = judge_receipt(copy.deepcopy(good), sidecar=side)
        check(out["verdict"] == "NOT NATIVE" and any("sidecar shows an engine worker" in x for x in out["reasons"]), "a sampled python worker process fails C2")
        side_ok = [{"t": 1.0, "procs": [{"pid": 9, "name": "zethus-core.exe", "cmd": "zethus-core.exe"}, {"pid": 8, "name": "python.exe", "cmd": "python gateway.py"}]}]
        check(judge_receipt(copy.deepcopy(good), sidecar=side_ok)["verdict"] == "NATIVE PASS", "a sidecar with only the core and the gateway passes")
        # C2(e) as the OS shows the worker (Cursor, Argon 19:58): the registry, the spawn command line, the module name
        SPAWN_CMD = 'python.exe -c "from multiprocessing.spawn import spawn_main; spawn_main(parent_pid=4, pipe_handle=8)" --multiprocessing-fork'
        core = {"pid": 9, "name": "zethus-core.exe", "cmd": "zethus-core.exe"}

        def side_case(procs, registered=None):
            return [{"t": 1.0, "procs": procs, "registered_workers": registered or []}, {"t": 6.0, "procs": procs, "registered_workers": registered or []}]

        def c2_text(side):
            r = judge_receipt(copy.deepcopy(good), sidecar=side)
            return r["verdict"], " | ".join(x for x in r["reasons"] if "sidecar" in x)

        v, why = c2_text(side_case([core, {"pid": 1234, "name": "python.exe", "cmd": SPAWN_CMD}]))
        check(v == "NOT NATIVE" and "spawn" in why, f"a python spawn child (spawn_main and --multiprocessing-fork) fails C2 as spawn evidence ({v}: {why[:80]})")
        v, why = c2_text(side_case([core, {"pid": 1234, "name": "python.exe", "cmd": 'python.exe -c "x" --multiprocessing-fork'}]))
        check(v == "NOT NATIVE" and "spawn" in why, "a python process with only --multiprocessing-fork fails C2")
        v, why = c2_text(side_case([core, {"pid": 1234, "name": "pythonw.exe", "cmd": 'pythonw.exe -c "from multiprocessing.spawn import spawn_main; spawn_main()"'}]))
        check(v == "NOT NATIVE" and "spawn" in why, "a pythonw spawn child with only spawn_main fails C2")
        v, why = c2_text(side_case([core, {"pid": 1234, "name": "python.exe", "cmd": "python gateway.py"}], registered=[1234]))
        check(v == "NOT NATIVE" and "registry" in why and "stale" not in why, f"a registered pid that is a live python process fails C2 as registry evidence ({v}: {why[:80]})")
        v, why = c2_text(side_case([core], registered=[777]))
        check(v == "NOT NATIVE" and "registry" in why and "stale" in why, f"a registered pid not in the process list still fails C2 and says it may be stale ({v}: {why[:80]})")
        v, why = c2_text(side_case([core], registered=["888"]))
        check(v == "NOT NATIVE" and "registry" in why, "a registered pid written as a string of digits fails C2")
        check(c2_text(side_case([core], registered=["abc", ""]))[0] == "NATIVE PASS", "registry entries that are not digits are ignored")
        check(c2_text(side_case([core, {"pid": 8, "name": "python.exe", "cmd": "python gateway.py"}], registered=[]))[0] == "NATIVE PASS", "an empty registry and a plain python gateway pass")
        check(c2_text(side_case([core, {"pid": 5, "name": "notepad.exe", "cmd": "notepad.exe spawn_main.txt --multiprocessing-fork"}]))[0] == "NATIVE PASS", "a non-python process that merely names spawn_main is not a worker")
        v, why = c2_text(side_case([core, {"pid": 6, "name": "python.exe", "cmd": "python S:\\Zethus\\backend\\app\\engine\\worker.py"}]))
        check(v == "NOT NATIVE" and "command" in why, "the worker module on the command line still fails C2 as command evidence")
        one = judge_receipt(copy.deepcopy(good), sidecar=[{"t": 1.0, "procs": [core], "registered_workers": []}])
        check(one["verdict"] == "NATIVE PASS" and any("fewer than 2 samples" in n for n in one["notes"]), "a one-sample sidecar passes but says it covers no interval")
        real_shape = [{"t": 1.0, "total_processes": 210, "registered_workers": [], "procs": [{"pid": 9, "ppid": 4, "name": "zethus-core.exe", "cmd": "zethus-core.exe", "started": 1.0}]}] * 3
        check(judge_receipt(copy.deepcopy(good), sidecar=real_shape)["verdict"] == "NATIVE PASS", "the sidecar tool's own sample shape (ppid, started, total_processes) is read")
        mut(lambda x: x.update(vram_shared_mb=0.5), "vram_shared_mb 0.5", "C3")
        mut(lambda x: x["vram"].update(peak_shared_spill_mb=3.0), "peak spill 3.0", "C3")
        mut(lambda x: x["vram"].update(worker_peak_shared_spill_mb=2.0), "worker spill 2.0", "C3")
        mut(lambda x: x["vram"].update(shared_limit_mb=1024.0), "shared limit raised", "C3")
        mut(lambda x: x["core_guard"].update(max_judged_excess_mb=5.0), "core guard excess", "C3")
        mut(lambda x: x["event_counts"].update(vram_violation=1), "a vram_violation event", "C3")
        mut(lambda x: x["result"].update(memory_profile=1), "profile 1", "C4")
        mut(lambda x: x["vram"].update(cap_mb=24000.0), "cap raised", "C4")
        mut(lambda x: x["vram"].update(peak_dedicated_mb=20876.5), "peak over the cap", "C4")
        mut(lambda x: x["core_vram"].update(peak_dedicated_mb=21000.0), "core peak over the cap", "C4")
        mut(lambda x: x["vram"].pop("peak_dedicated_mb"), "no peak", "C4")
        mut(lambda x: x["result"].update(kernel_ids=[]), "no kernel ids", "C6")
        mut(lambda x: x["result"].update(kernel_ids=["mock.gemm"]), "a stand-in kernel id (the conformance build's backend)", "C6")
        mut(lambda x: x["result"].update(kernel_ids=["k.gemm.v1"]), "a kernel id naming a backend the tree does not build", "C6")
        mut(lambda x: x["result"].update(kernel_ids=["hip"]), "a backend with no kernel", "C6")
        mut(lambda x: x.update(verdict="FAIL"), "receipt verdict FAIL", "C5")
        mut(lambda x: x["checks"].append({"name": "spill == 0", "ok": False}), "a failed receipt check", "C5")
        mut(lambda x: x["result"].update(frames=17), "frame count mismatch", "C5")
        mut(lambda x: x["result"].update(width=80), "size mismatch", "C5")
        # R4: the family the core ran, not the model name the request asked for
        rec = copy.deepcopy(good)
        out = judge_receipt(rec, expect_family="h3_fasth3_omni")
        check(out["verdict"] == "NOT NATIVE" and any("expected 'h3_fasth3_omni'" in x for x in out["reasons"]), "the wrong family is refused (--expect-family)")
        rec = copy.deepcopy(good); rec["result"]["family"] = "h3_fasth3_omni"      # request still names the w4a8 file: asked w4a8, ran int8
        out = judge_receipt(rec, expect_family="h3_fasth3_omni_w4a8")
        check(out["verdict"] == "NOT NATIVE" and any(x.startswith("C5 result.family is 'h3_fasth3_omni'") for x in out["reasons"]),
              "a request that names the w4a8 file but a result that ran the int8 family is NOT NATIVE (the old --expect-model-substr passed it)")
        rec = copy.deepcopy(good); del rec["result"]["family"]
        out = judge_receipt(rec, expect_family="h3_fasth3_omni_w4a8")
        check(out["verdict"] == "NOT NATIVE" and any("result.family is absent" in x for x in out["reasons"]), "a receipt with no result.family cannot satisfy --expect-family")
        rec = copy.deepcopy(good); rec["result"]["family"] = "H3_FastH3_Omni_W4A8"
        check(judge_receipt(rec, expect_family="h3_fasth3_omni_w4a8")["verdict"] == "NATIVE PASS", "the family compares case-insensitively and exactly (not by substring)")
        rec = copy.deepcopy(good); rec["result"]["family"] = "h3_fasth3_omni_w4a8_extra"
        check(judge_receipt(rec, expect_family="h3_fasth3_omni_w4a8")["verdict"] == "NOT NATIVE", "a family that merely contains the expected name is refused (exact match)")
        # R3: the transformer file the core located (Z-687), compared exactly; a receipt without it cannot satisfy the flag
        W4 = "MiniMax-H3-FL2VA_int8_convrot.safetensors"
        rec = copy.deepcopy(good); rec["result"].update(transformer_file=W4, transformer_bytes=1234567)
        check(judge_receipt(rec, expect_transformer_file=W4, expect_transformer_bytes=1234567)["verdict"] == "NATIVE PASS", "the file and its size match (--expect-transformer-file, --expect-transformer-bytes)")
        check(judge_receipt(rec, expect_transformer_file=W4.upper())["verdict"] == "NATIVE PASS", "the file name compares case-insensitively")
        out = judge_receipt(rec, expect_transformer_file="MiniMax-H3-FL2VA_w4a8.safetensors")
        check(out["verdict"] == "NOT NATIVE" and any(x.startswith("C5 result.transformer_file is") for x in out["reasons"]), "another file than the one expected is NOT NATIVE")
        check(judge_receipt(rec, expect_transformer_file=W4[:-4])["verdict"] == "NOT NATIVE", "a file name that is a prefix of the real one is refused (exact match)")
        rec2 = copy.deepcopy(good)
        out = judge_receipt(rec2, expect_transformer_file=W4)
        check(out["verdict"] == "NOT NATIVE" and any("transformer_file is absent" in x for x in out["reasons"]), "a receipt with no transformer_file cannot satisfy --expect-transformer-file")
        out = judge_receipt(rec, expect_transformer_file=W4, expect_transformer_bytes=1)
        check(out["verdict"] == "NOT NATIVE" and any("transformer_bytes is 1234567, expected 1" in x for x in out["reasons"]), "a size that differs is NOT NATIVE")
        rec3 = copy.deepcopy(rec); rec3["result"]["transformer_bytes"] = None
        out = judge_receipt(rec3, expect_transformer_file=W4, expect_transformer_bytes=1234567)
        check(out["verdict"] == "NOT NATIVE" and any("null (the size could not be read)" in x for x in out["reasons"]), "a null size (unreadable) cannot satisfy --expect-transformer-bytes")
        rec4 = copy.deepcopy(rec); rec4["result"]["transformer_bytes"] = True
        check(judge_receipt(rec4, expect_transformer_file=W4, expect_transformer_bytes=1)["verdict"] == "NOT NATIVE", "a boolean is not a size")
        check(judge_receipt(copy.deepcopy(good))["verdict"] == "NATIVE PASS", "without the flags nothing about the file is judged (R4 behaviour unchanged)")
        b = d / "blank.mp4"; _write_clip(b, blank=True)
        rec = copy.deepcopy(good); rec["result"]["output_file"] = str(b)
        out = judge_receipt(rec)
        check(out["verdict"] == "NOT NATIVE" and any("blank" in x for x in out["reasons"]), "a black clip is refused")
        s = d / "same.mp4"; _write_clip(s, same=True)
        rec = copy.deepcopy(good); rec["result"]["output_file"] = str(s)
        out = judge_receipt(rec)
        check(out["verdict"] == "NOT NATIVE" and any("identical" in x for x in out["reasons"]), "a clip of one repeated frame is refused")
        rec = copy.deepcopy(good); rec["result"]["output_file"] = str(d / "missing.mp4")
        check(judge_receipt(rec)["verdict"] == "NOT JUDGED", "a missing clip is NOT JUDGED, not a route verdict")
        bad_file = d / "bad.mp4"; bad_file.write_bytes(b"not a video")
        rec = copy.deepcopy(good); rec["result"]["output_file"] = str(bad_file)
        check(judge_receipt(rec)["verdict"] == "NOT JUDGED", "an undecodable clip is NOT JUDGED")

        # A still (the dit2d pipelines: Krea2 Turbo, Noct and Raw, Qwen Image 2.1, ...). Its result carries the pipeline's own stage
        # record, and that record is the proof - the way the staged-text block is for a video. No --allow-staged-text anywhere here.
        png = d / "ok.png"; _write_still(png)
        good_still = _good_still(png)
        r_still = judge_receipt(good_still, expect_family="krea2_turbo")
        check(r_still["verdict"] == "NATIVE PASS", f"a clean native still is NATIVE PASS ({r_still['verdict']}: {r_still['reasons']})")
        check(judge_receipt(_good_still(png, profile=1))["verdict"] == "NATIVE PASS", "a still on the kind split's Profile 1 passes as well")

        def mut_still(fn, tag, want, **kw):
            rec = copy.deepcopy(good_still); fn(rec)
            out = judge_receipt(rec, **kw)
            check(out["verdict"] == "NOT NATIVE" and any(x.startswith(want) for x in out["reasons"]),
                  f"still {tag}: NOT NATIVE with a {want} reason ({out['verdict']}: {out['reasons'][:2]})")

        mut_still(lambda x: x["result"].update(execution_mode="unrecorded"), "that ran nothing in the core", "C1")
        mut_still(lambda x: x["result"].update(execution_mode="staged"), "the gateway staged a stage for", "C1")
        mut_still(lambda x: x["result"].pop("engine"), "that names no engine", "C2")
        mut_still(lambda x: x["result"].update(engine="python_worker"), "whose engine is the python worker", "C2")
        mut_still(lambda x: x["result"].update(hybrid_components=["text_encoder"]), "with a hybrid component listed", "C2")
        mut_still(lambda x: x["result"]["component_routes"].update(transformer="staged"), "whose transformer was staged", "C2")
        mut_still(lambda x: x["result"]["component_routes"].update(text_encoder="python_compatibility"), "with a python component", "C2")
        mut_still(lambda x: x["result"]["component_routes"].update(transformer="Native"), "with a route word in another case", "C2")
        mut_still(lambda x: x["result"].pop("component_routes"), "with no component map", "C2")
        mut_still(lambda x: x["result"].update(component_routes={"text_encoder": "native", "export": "host"}), "whose map names no transformer", "C2")
        mut_still(lambda x: (x["result"].pop("stage_kernels"), x["result"].pop("stage_work")), "with no stage record", "C2")
        mut_still(lambda x: x["result"].update(stage_kernels={**x["result"]["stage_kernels"], "transformer": []}), "whose denoise published no kernel", "C2")
        mut_still(lambda x: x["result"]["stage_work"].update(transformer={"ms": 4000, "gemms": 0, "ops": 0}), "whose denoise submitted no GEMM", "C2")
        mut_still(lambda x: x["result"]["stage_work"].pop("transformer"), "whose denoise has no work record", "C2")
        mut_still(lambda x: x["result"].update(stage_kernels={**x["result"]["stage_kernels"], "transformer": ["mock.gemm"]}),
                  "whose denoise used stand-in kernels", "C2")
        mut_still(lambda x: x["result"].update(kernel_ids=["mock.gemm"]), "with stand-in kernel ids", "C6")
        mut_still(lambda x: x["result"].update(staging={"root": "x"}), "with staging", "C2")
        mut_still(lambda x: x["result"].update(prestage_breakdown={"encode_ms": 1.0}), "with a prestage breakdown", "C2")
        mut_still(lambda x: x["result"].update(staged_text={"source": "worker"}), "with staged text", "C2")
        mut_still(lambda x: x["result"].update(poststage={"source": "core"}), "with a poststage", "C2")
        mut_still(lambda x: x["event_counts"].update(worker_ready=1), "with a worker_ready event", "C2")
        mut_still(lambda x: x["result"].update(memory_profile=7), "on a profile the memory manager does not own", "C4")
        mut_still(lambda x: x["result"].pop("memory_profile"), "that names no memory profile", "C4")
        mut_still(lambda x: x["result"].update(frames=2), "that says two frames", "C5")
        mut_still(lambda x: x["result"].update(width=80), "of another size than its picture", "C5")
        mut_still(lambda x: x["vram"].update(peak_shared_spill_mb=3.0), "with spill", "C3")
        rec = copy.deepcopy(good_still); rec["result"]["family"] = "krea2_raw"
        out = judge_receipt(rec, expect_family="krea2_turbo")
        check(out["verdict"] == "NOT NATIVE" and any("expected 'krea2_turbo'" in x for x in out["reasons"]), "a still that ran another family than asked is refused (--expect-family)")
        rec = copy.deepcopy(good_still); del rec["result"]["family"]
        out = judge_receipt(rec, expect_family="krea2_turbo")
        check(out["verdict"] == "NOT NATIVE" and any("result.family is absent" in x for x in out["reasons"]), "a still that names no family cannot satisfy --expect-family")
        out = judge_receipt(copy.deepcopy(good_still), sidecar=side_case([core, {"pid": 1234, "name": "python.exe", "cmd": SPAWN_CMD}]))
        check(out["verdict"] == "NOT NATIVE" and any("sidecar shows an engine worker" in x for x in out["reasons"]), "a sampled python worker fails a still too")
        out = judge_receipt(copy.deepcopy(good_still))
        check(any("dispatcher" in n for n in out["notes"]), "the verdict says the worker_started_at stamp is the dispatcher's, on every gateway result")
        out = judge_receipt(copy.deepcopy(good_still), expect_transformer_file="krea2_dit.safetensors")
        check(out["verdict"] == "NOT NATIVE" and any("transformer_file is absent" in x for x in out["reasons"]), "a still that names no transformer file cannot satisfy --expect-transformer-file")
        # the record carried to a receipt's top level (run_generation_test.carry_result_fields) is read when the result block lacks it
        rec = copy.deepcopy(good_still)
        rec["stage_kernels"] = rec["result"].pop("stage_kernels"); rec["stage_work"] = rec["result"].pop("stage_work")
        check(judge_receipt(rec)["verdict"] == "NATIVE PASS", "a stage record carried at the receipt's top level is read")
        blank_png = d / "blank.png"; _write_still(blank_png, blank=True)
        rec = copy.deepcopy(good_still); rec["result"]["output_file"] = str(blank_png)
        out = judge_receipt(rec)
        check(out["verdict"] == "NOT NATIVE" and any("blank" in x for x in out["reasons"]), "a black still is refused")
        rec = copy.deepcopy(good_still); rec["result"]["output_file"] = str(d / "missing.png")
        check(judge_receipt(rec)["verdict"] == "NOT JUDGED", "a missing still is NOT JUDGED, not a route verdict")
        bad_png = d / "bad.png"; bad_png.write_bytes(b"not a picture")
        rec = copy.deepcopy(good_still); rec["result"]["output_file"] = str(bad_png)
        check(judge_receipt(rec)["verdict"] == "NOT JUDGED", "an undecodable still is NOT JUDGED")
        # a video is held to its own rules as before: its profile is 4 and its result carries no dispatcher stamp
        mut(lambda x: x["result"].update(memory_profile=1), "video on Profile 1", "C4")
        # a still that asks for the staged-text exception is refused it: the exception is the H3 text encoder's
        st_still = copy.deepcopy(good_still); st_still["result"].update(execution_mode="hybrid", hybrid_components=["text_encoder"],
                                                                         staged_text={"source": "worker"}, worker_started_at="Saturday")
        st_still["execution_mode"] = "hybrid"
        check(judge_receipt(st_still, allow_staged_text=True)["verdict"] == "NOT NATIVE", "--allow-staged-text does not carry a still")
        # the staged-text exception
        st = copy.deepcopy(good)
        st["result"].update(execution_mode="hybrid", engine="zethus-core", hybrid_components=["text_encoder"], worker_started_at="Saturday", staging={"root": "x"})
        st["result"]["component_routes"]["text_encoder"] = "python_compatibility"; st["execution_mode"] = "hybrid"; st["event_counts"]["worker_ready"] = 1
        check(judge_receipt(st)["verdict"] == "NOT NATIVE", "without --allow-staged-text a staged-text receipt is NOT NATIVE")
        out = judge_receipt(st, allow_staged_text=True)
        check(out["verdict"] == "NATIVE PASS WITH STAGED TEXT", f"with --allow-staged-text it is NATIVE PASS WITH STAGED TEXT, never plain NATIVE PASS ({out['verdict']}, {out['reasons']})")
        out = judge_receipt(st, allow_staged_text=True, sidecar=side_case([core, {"pid": 1234, "name": "python.exe", "cmd": SPAWN_CMD}], registered=[1234]))
        check(out["verdict"] == "NATIVE PASS WITH STAGED TEXT" and any("expected: staged text" in n for n in out["notes"]), "under staged text a sampled worker is expected, noted, and does not fail")
        st2 = copy.deepcopy(st); st2["result"]["component_routes"]["video_vae"] = "python_compatibility"
        out = judge_receipt(st2, allow_staged_text=True)
        check(out["verdict"] == "NOT NATIVE" and any("video_vae" in x for x in out["reasons"]), "staged text does not excuse a Python video_vae")
        st3 = copy.deepcopy(st); st3["result"]["hybrid_components"] = ["text_encoder", "video_vae"]
        out = judge_receipt(st3, allow_staged_text=True)
        check(out["verdict"] == "NOT NATIVE", "the exception is the text encoder alone, not two components")
        st4 = copy.deepcopy(st); st4["vram_shared_mb"] = 3.0
        check(judge_receipt(st4, allow_staged_text=True)["verdict"] == "NOT NATIVE", "the exception does not waive the spill rule")
        # CORE MODELS, GATEWAY STAGED (Z-712)
        def _good_all_core(c: Path) -> dict:
            rec = _good(c)
            rec["result"]["staged_text"] = {
                "source": "core_qwen3vl",
                "encoder_tokens": 128,
                "token_ids_sha256": "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789",
            }
            rec["result"]["staging"] = {
                "text_stage": "core_qwen3vl",
                "text_cache": {"hit": False},
                "tokens": 128,
                "token_ids_sha256": "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789",
                "video_noise": {"shape": [1, 16, 9, 6, 8], "sha256": "1234567890abcdef1234567890abcdef1234567890abcdef1234567890abcdef"},
                "audio_noise": {"shape": [1, 8, 9, 16], "sha256": "fedcba0987654321fedcba0987654321fedcba0987654321fedcba0987654321"},
            }
            rec["result"]["poststage"] = {
                "source": "core",
                "frames_decoded": 9,
                "produced_media": False,
            }
            rec["result"]["prestage_breakdown"] = {
                "encode_ms": 0.0,
                "encoder_load_ms": 0.0,
            }
            rec["result"]["worker_started_at"] = "2026-11-08T17:22:20Z"
            return rec

        good_ac = _good_all_core(clip)
        r_ac = judge_receipt(good_ac, expect_family="h3_fasth3_omni_w4a8")
        check(r_ac["verdict"] == VERDICT_CORE_MODELS_GATEWAY_STAGED, f"synthetic all-core gateway-staged receipt is CORE MODELS, GATEWAY STAGED ({r_ac['verdict']}, {r_ac['reasons']})")
        check(EXPLANATION_CORE_MODELS_GATEWAY_STAGED in r_ac["notes"], "explanation note present in all-core receipt output")
        check("NATIVE PASS" not in r_ac["verdict"], "verdict does not contain 'NATIVE PASS'")
        # Z-730: the shape the gateway actually writes must be admitted (the six staging keys plus its own envelope facts, no poststage.produced_media)
        good_real = _good_all_core(clip)
        good_real["result"]["staging"].update({
            "dir": "outputs/videos", "prompt": "a red fox in the snow", "family": "h3_fasth3_omni_w4a8", "seed": 1234,
            "geometry": {"width": 832, "height": 480, "frames": 22}, "attention_mode": "vsa", "attention_requested": "vsa",
            "encoder_checkpoint": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "decode_stage": "core", "noise_tape": {"seed": 1234},
        })
        good_real["result"]["poststage"].pop("produced_media")      # the gateway does not stamp the field on every receipt
        out_real = judge_receipt(good_real, expect_family="h3_fasth3_omni_w4a8")
        check(out_real["verdict"] == VERDICT_CORE_MODELS_GATEWAY_STAGED,
              f"Z-730: gateway metadata in staging and no poststage.produced_media are CORE MODELS, GATEWAY STAGED ({out_real['verdict']}: {out_real['reasons'][:2]})")
        rec_pm = copy.deepcopy(good_real); rec_pm["result"]["poststage"]["produced_media"] = True
        out_pm = judge_receipt(rec_pm)
        check(out_pm["verdict"] == "NOT NATIVE" and any("produced_media" in x for x in out_pm["reasons"]),
              "a core poststage that says it produced the media is NOT NATIVE")
        rec_hs = copy.deepcopy(good_real); rec_hs["result"]["staging"]["text_hidden_states"] = "ckpts/hidden.pt"
        out_hs = judge_receipt(rec_hs)
        check(out_hs["verdict"] == "NOT NATIVE" and any("text_hidden_states" in x for x in out_hs["reasons"]),
              "Z-730: text_hidden_states is still refused under the widened allowlist")
        check(VERDICT_CORE_MODELS_GATEWAY_STAGED in PASSING_VERDICTS,
              "the CLI's exit code counts CORE MODELS, GATEWAY STAGED as a pass (it exited 1 before Z-730)")

        def mut_ac(fn, tag, want="C2", **kw):
            rec = copy.deepcopy(good_ac); fn(rec)
            out = judge_receipt(rec, **kw)
            check(out["verdict"] == "NOT NATIVE" and any(x.startswith(want) for x in out["reasons"]),
                  f"all-core mutant {tag}: NOT NATIVE with a {want} reason ({out['verdict']}: {out['reasons'][:2]})")
            return out

        # 1. text_hidden_states present in staging
        mut_ac(lambda x: x["result"]["staging"].update(text_hidden_states="ckpts/hidden.pt"), "text_hidden_states in staging")
        # 2. text_cache hit is True
        mut_ac(lambda x: x["result"]["staging"]["text_cache"].update(hit=True), "text_cache hit is True")
        # 3. Staging contains an unknown key
        mut_ac(lambda x: x["result"]["staging"].update(unknown_key={"data": 123}), "staging contains unknown key")
        # 4. poststage.source == 'worker'
        mut_ac(lambda x: x["result"]["poststage"].update(source="worker"), "poststage.source == 'worker'")
        # 5. hybrid_components non-empty (e.g. ['video_vae'])
        mut_ac(lambda x: x["result"].update(hybrid_components=["video_vae"]), "hybrid_components non-empty")
        # 6. component_routes has any component routed to 'worker'
        mut_ac(lambda x: x["result"]["component_routes"].update(video_vae="worker"), "component_routes has worker")
        # 7. staged_text.source != 'core_qwen3vl'
        mut_ac(lambda x: x["result"]["staged_text"].update(source="worker"), "staged_text.source != 'core_qwen3vl'")
        # 8. prestage_breakdown has encode_ms > 0
        mut_ac(lambda x: x["result"]["prestage_breakdown"].update(encode_ms=45.2), "prestage_breakdown encode_ms > 0")
        # Sidecar with idle worker (0 model memory) passes as CORE MODELS, GATEWAY STAGED
        side_worker_idle = side_case([core, {"pid": 1234, "name": "python.exe", "cmd": "python worker.py", "model_memory": 0.0}])
        out_si = judge_receipt(copy.deepcopy(good_ac), sidecar=side_worker_idle)
        check(out_si["verdict"] == VERDICT_CORE_MODELS_GATEWAY_STAGED, "sidecar with idle 0-model-memory worker passes as CORE MODELS, GATEWAY STAGED")
        # Sidecar worker with model memory drops to NOT NATIVE
        side_worker_model = side_case([core, {"pid": 1234, "name": "python.exe", "cmd": "python worker.py", "model_memory": 512.0}])
        out_sm = judge_receipt(copy.deepcopy(good_ac), sidecar=side_worker_model)
        check(out_sm["verdict"] == "NOT NATIVE" and any("model memory" in x for x in out_sm["reasons"]), "sidecar worker with model memory fails C2")
        # worker_ready counted in event_counts drops to NOT NATIVE
        mut_ac(lambda x: x["event_counts"].update(worker_ready=1), "worker_ready counted in event_counts")
        # a real receipt on disk, read-only: the hybrid proof must not pass as native
        real = ROOT / "outputs" / "receipts" / "20261107-232553_m458_ge3_c3_native_pass.json"
        if real.is_file():
            rr = json.loads(real.read_text(encoding="utf-8"))
            o = judge_receipt(rr)
            check(o["verdict"] in ("NOT NATIVE", "NOT JUDGED") and (o["verdict"] == "NOT JUDGED" or any(x.startswith("C1") for x in o["reasons"])),
                  f"the real hybrid receipt on disk is not passed as native ({o['verdict']}: {o['reasons'][:2]})")
    print("SELFTEST OK" if not _fails else f"SELFTEST FAILED: {len(_fails)}")
    return 0 if not _fails else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--criteria", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--receipt")
    ap.add_argument("--allow-staged-text", action="store_true")
    ap.add_argument("--expect-family")
    ap.add_argument("--expect-transformer-file")
    ap.add_argument("--expect-transformer-bytes", type=int)
    ap.add_argument("--sidecar")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.criteria:
        print(__doc__)
        return 0
    if a.selftest:
        return selftest()
    if not a.receipt:
        ap.error("--receipt is required")
    rp = Path(a.receipt)
    try:
        rec = json.loads(rp.read_text(encoding="utf-8"))
    except Exception as e:  # noqa: BLE001
        print(json.dumps({"verdict": "NOT JUDGED", "reasons": [f"the receipt cannot be read: {e}"]}, indent=1))
        return 2
    side = json.loads(Path(a.sidecar).read_text(encoding="utf-8")) if a.sidecar else None
    out = judge_receipt(rec, allow_staged_text=a.allow_staged_text, expect_family=a.expect_family, sidecar=side,
                        expect_transformer_file=a.expect_transformer_file, expect_transformer_bytes=a.expect_transformer_bytes)
    out["judge_sha256"] = sha_file(Path(__file__))
    out["receipt"] = str(rp)
    out["receipt_sha256"] = sha_file(rp)
    s = json.dumps(out, indent=1)
    print(s)
    if a.out:
        Path(a.out).write_text(s, encoding="utf-8")
    return 0 if out["verdict"] in PASSING_VERDICTS else 1


if __name__ == "__main__":
    sys.exit(main())

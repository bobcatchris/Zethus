#!/usr/bin/env python
"""Live generation driver for the Zethus gateway.

Dispatches ONE generation to a running gateway, records the telemetry stream, verifies the
produced clip and writes a JSON proof receipt to S:\\Zethus\\outputs\\receipts\\.

    python tools\\ops\\run_generation_test.py --model ltx-2.5-22b-distilled_diffusion_model_int8_convrot ^
        --resolution 640x384 --frames 17 --steps 8 --seed 1234

    --image START.png sends the picture as ``image_b64`` (the field the studio's Animate sends); the receipt
    records its name, size and sha256 instead of the bytes.

    --image-end END.png (Z-407, the G4 last frame) sends the second picture as ``image_end_b64``, the studio's
    own rule (gateway.ts); ``conditioning_inputs`` in the receipt names both inputs with their full sha256. A
    family that refuses a last frame is left to the gateway: the refusal comes back as the answer and a
    rejection receipt records it.

    --guide-frame F.png (Z-665, repeatable up to the gateway's MAX_GUIDE_FRAMES) sends the control image or the
    sampled control clip as ``guide_frames``, a list of data URLs in the order given; --guide-mode V|VG sends
    ``guide_mode`` (frames given and no mode: ``VG``, what the Studio sent for the uncensored LTX pair in the Z-665
    capture). --continue-video START.mp4 sends the start video as ``continue_video_b64``. All three are off unless
    given, so a run without them is the request it always was; the receipt's ``conditioning_inputs`` names each by
    name, size and sha256 and never embeds it, and a refused request carrying one leaves a rejection receipt.

    --image-ref R.png (Z-668, repeatable up to the gateway's MAX_IMAGE_REFS) sends FastH3's reference pictures as
    ``image_refs``, a list of data URLs in the order given, with ``image_refs_relative_size`` beside them: --image-ref-size
    PERCENT (50 to 400, the handler's own range) or, with pictures and no size, 100, what the Studio sends on every FastH3
    job. Both are off unless given, so a run without them is the request it always was; the receipt's ``conditioning_inputs``
    names the set by count, file names, size and sha256 and never embeds it, and a refused request carrying one leaves a
    rejection receipt. Which families take a reference is the gateway's call (any other family answers 422), never pre-judged here.

    --camera-motion NAME (Z-665) sends ``camera_motion`` with that move, the field the Studio's Director sends. Every
    run now carries one, ``static`` by default, as the Studio's request always does (the gateway's own default is
    static too, so a run without the flag behaves as it did; its body gains the key the Studio always sent). A named
    move is read by the gateway as prompt tokens on the worker route, and a native route takes static only, so any other
    move sends the job to the worker. Whether the model follows the move is read from the frames, not from this flag.

    --base-image BASE.png --mask-image MASK.png repaints BASE under MASK (white = repaint) on an image model that
    can inpaint, sending ``base_image_url`` and ``mask_png`` like the mask editor's Apply. The job is sized to BASE
    (--resolution plays no part), and the receipt checks the result against it: BASE's size, BASE's own bytes
    outside the mask, a changed masked area that is not the red the model is shown, and a contact sheet.

    --lora ID[:WEIGHT] (repeat it, up to 3) stacks LoRA adapters on the job, sending ``loras`` like the studio's adapter
    drawer: ID is a plain file name from ckpts/loras, WEIGHT -1.0 to 2.0 (default 1.0). The request carrying an adapter
    proves nothing, so the receipt holds the run to the engine's own account: ``features.loras_applied`` names the
    adapters attached at the strengths asked, in order, and on the native route ``adapters[]`` has an entry for each,
    ``applied`` with its merged module count. A gateway refusal of the request (422) gets a receipt too, with its reason.

Rule 1 (one GPU process at a time) is enforced up front: the driver refuses to dispatch while the
gateway reports an active job.  VRAM law: peak dedicated <= the gateway's cap, shared == 0.0 MB.
The receipt's ``vram.shared_timeline`` reads the engine process's raw shared figure against the pinned
host memory it holds (memory-manager locks + the framework's pinned allocator): the difference is the
runtime floor (about 80-125 MB), so the rest of the raw figure is staging memory, not paged allocations.

Exit code: 0 every check passed | 1 a check failed | 2 the job did not complete | 3 gateway not ready.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
import os
import re
import shutil
import statistics
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zlib
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = ROOT / "outputs"
TERMINAL = ("job_completed", "job_failed", "job_cancelled", "job_rejected")
# Z-256: from the cancel request until the job's terminal event (or this many seconds, if the socket dropped and only the hub can say), the
# driver does nothing but listen - no PowerShell counter query, no hub poll. Both are measurement tools that spend the machine's CPU (a
# PowerShell start-up and two Get-Counter queries are seconds of one core) and a round trip to the gateway, and a cancel number taken while
# they run is the job's unwind plus the driver's own noise.
CANCEL_QUIET_S = 5.0
# Z-325: the pre-fix shape, kept behind a diagnostic switch so a probe can prove the case discriminates. Set, the hub poll is
# awaited inline again and the follow loop stalls for its duration (a test-double arm, not a setting).
_INLINE_POLL = os.environ.get("ZETHUS_RUNNER_INLINE_POLL") == "1"
# Z-316: a cancelled run has no completed-run record, so the "it ran on the core" half is read from the core
# process's own counters instead. The floor is one block's worth of dedicated memory: the smallest peak the
# Z-256 cancel leg read on the three cells was 3,236.4 MB, so 1,024 MB is three times under the observed
# figure and still far above an idle core (the core idles under 200 MB).
CORE_CANCEL_FLOOR_MB = 1024.0
CORE_STATUSES = frozenset({"cold_load", "text_encode", "denoise", "vae_decode", "audio_vocoder", "export"})
WORKER_STATUSES = frozenset({"loading", "denoising", "decoding_vae"})
EARLY_TRIGGERS = frozenset({"text_encode", "cold_load"})


def check_engine_status_mismatch(expect_engine: str, status: str | None) -> str | None:
    """If expect_engine is given and status belongs to the other engine, return a mismatch description."""
    if not expect_engine or not status:
        return None
    st = str(status).lower()
    if expect_engine in ("native", "hybrid") and st in WORKER_STATUSES:
        return f"first progress event has status {status!r} from worker engine (expected {expect_engine})"
    if expect_engine == "legacy" and st in CORE_STATUSES:
        return f"first progress event has status {status!r} from core engine (expected legacy)"
    return None


def steady_step_ms(raw_ms: list[float]) -> float | None:
    """Z-183 (P0-3): the plateau of the raw per-step deltas - the median of the last
    80% of the values, the first step excluded (it carries load and warm-up)."""
    trimmed = list(raw_ms)[1:]
    if not trimmed:
        return None
    tail = trimmed[-max(1, int(len(trimmed) * 0.8)):]
    return round(statistics.median(tail), 1)


STILL_SUFFIXES = (".png", ".webp", ".jpg", ".jpeg")

# What the core writes for a component's route: a stage that ran in the core, one the job did not need, the core's own CPU export (a
# still's stage record, native/core/src/ipc/dit2d_receipt.cpp; the video lanes in ipc_engine.cpp). "staged" - the gateway supplied a
# stage's output - is not among them, and no word that names another engine is.
CORE_ROUTE_WORDS = ("native", "not_used", "unused", "host")
# The device backends the tree builds (native/backends/). A kernel id is "<backend>.<kernel>": the conformance build's "mock" is a
# stand-in and the stage record's "core" an unnamed device, so neither says a card ran anything.
DEVICE_BACKENDS = ("hip", "cuda")


def route_words_problem(routes) -> str | None:
    """The first component whose route is not one of the core's own words, or None when every component stayed in the core."""
    for component, route in (routes or {}).items():
        if route not in CORE_ROUTE_WORDS:
            return f"component_routes[{component!r}] is {route!r}, not one of the core's own route words {CORE_ROUTE_WORDS}"
    return None


def kernel_id_problem(kernels) -> str | None:
    """The first kernel id that does not name a device backend the tree builds and a kernel, or None."""
    for kernel in kernels or []:
        backend, dot, name = str(kernel).partition(".")
        if not dot or backend not in DEVICE_BACKENDS or not name.strip("."):
            return (f"kernel id {kernel!r} names no device backend and kernel (the tree builds {' and '.join(DEVICE_BACKENDS)}; "
                    "a kernel id is <backend>.<kernel>)")
    return None


def _is_still(result: dict) -> bool:
    """A still's result says one frame (the dit2d lanes write frames 1; no video lane makes a one-frame clip)."""
    try:
        return int(result.get("frames") or 0) == 1
    except (TypeError, ValueError):
        return False


def stage_record_problem(result: dict) -> str | None:
    """The still pipeline's stage record: what the denoise stage ran and submitted, from the host layer's own ledger.

    ``None`` when the result is not a still's (the video lanes carry no stage record), and when a still's denoise is proven: the
    transformer stage published device kernels and submitted at least one GEMM. A still without the record, or with a denoise that
    published nothing, submitted no GEMM, or ran stand-in kernels, is named.
    """
    if not _is_still(result):
        return None
    kernels = (result.get("stage_kernels") or {}).get("transformer")
    work = (result.get("stage_work") or {}).get("transformer")
    if kernels is None and work is None:
        return "the still result carries no stage record: the denoise stage's execution is unproven (stage_kernels, stage_work)"
    if not kernels:
        return "stage_kernels.transformer is empty: the denoise stage published no kernel"
    problem = kernel_id_problem(kernels)
    if problem:
        return "stage_kernels.transformer: " + problem
    gemms = (work or {}).get("gemms")
    if isinstance(gemms, bool) or not isinstance(gemms, (int, float)) or gemms < 1:
        return f"stage_work.transformer.gemms is {gemms!r}: the denoise stage submitted no GEMM"
    return None


def _int_or_none(value) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def timed_denoise_steps(steps: list) -> int:
    """How many denoise steps were timed, counted by step number (the release gate, handoff 2026-12-20).

    The core announces every phase with a ``step_progress`` event whose status is the phase's name (``emit_phase("denoise")`` in
    dit2d_pipeline.cpp, ``phase("denoise")`` in the video pipelines), so one denoise-status event carries step 0 and no time. Counted
    as events, that announcement alone satisfied "denoising steps observed", and it added one to every real receipt (an LTX 2.5 receipt
    on this host read 12 over 11 timed steps). A step counts here when it is numbered, in the denoise phase, and carries a time
    (``step_time_s`` from the core, ``step_time_raw_s`` from the worker engine). A number seen twice counts once: the core numbers a
    job's steps once across its passes (LTX 2.5 numbers its two stages cumulatively).
    """
    seen: set[int] = set()
    for e in steps or []:
        if str(e.get("status") or "").lower() not in ("denoising", "denoise"):
            continue
        if _int_or_none(e.get("step")) is None or int(e["step"]) < 1:
            continue                                      # the phase's announcement, or an unnumbered event: a marker, not a step
        if not any(isinstance(e.get(key), (int, float)) and not isinstance(e.get(key), bool) for key in ("step_time_s", "step_time_raw_s")):
            continue                                      # numbered, but not timed
        seen.add(int(e["step"]))
    return len(seen)


def output_location_verdict(out_file: Path) -> tuple[str, bool, str]:
    """Where the engine's output may live: ``(kind, ok, detail)``.

    A still belongs under an ``outputs/images`` directory and a clip under ``outputs/videos``. The completed-job block
    judged every output against ``outputs/videos`` before it read the suffix, so a still it had just validated as a
    PNG also reported a failed clip check. The convention is the one Z-845 pinned for clips: the path holds an
    ``outputs`` directory above its ``images`` (or ``videos``) directory, whichever tree's outputs root serves the
    run. Neither check gives way to the other - a clip under ``images`` fails exactly as before.
    """
    resolved = out_file.resolve()
    kind = "still" if out_file.suffix.lower() in STILL_SUFFIXES else "video"
    folder = "images" if kind == "still" else "videos"
    parts = resolved.parts[:-1]
    under_root = (OUTPUTS / folder).resolve() in resolved.parents
    if not under_root:
        under_root = any(part == folder for part in parts) and "outputs" in parts
    return kind, under_root, f"{out_file} ({kind}; must sit under an outputs{os.sep}{folder} directory)"


def engine_expectation_checks(expect: str, result: dict, core_vram: dict | None = None,
                              cancelled: bool = False, trigger: str | dict | None = None,
                              wrong_engine: str | bool = False) -> list[tuple[str, bool, str]]:
    """The ``--expect-engine`` audit (Z-118, for the Z-094 qualification receipts).

    A native or hybrid run must publish its provenance - ``component_routes`` (which components ran
    where) and ``kernel_ids`` (which native kernels did the work) - so a receipt can be judged
    without trusting a label. A legacy run only has to say so.

    Z-316: a run that ends **cancelled** never completes, so its record carries none of those fields
    by construction. The leg exists to measure the cancel on the core, so the cancelled run proves
    the same thing from the core process's own WDDM counters (``core_vram``, Z-143): a live core pid,
    at least one sample, and a dedicated peak above ``CORE_CANCEL_FLOOR_MB``. A completed run keeps
    the three checks unchanged; the cancel-law checks are judged elsewhere and untouched.

    Z-481: waives the memory floor for early triggers before weight load (text_encode, cold_load);
    and fails immediately if wrong_engine was triggered.

    Release gate (handoff 2026-12-20): a label is not provenance. Beyond publishing the two fields, a run must show that its
    component map holds only the core's own route words (under the ``native`` label; the historical ``hybrid`` label keeps the
    routes it reports) and that every kernel id names a device backend the tree builds. A still (one frame) must also carry the
    still pipeline's stage record with its denoise proven (``stage_record_problem``).
    """
    result = result or {}
    if wrong_engine:
        return [(f"execution_mode is '{expect}'", False, f"wrong engine: {wrong_engine}")]
    if cancelled and expect in ("native", "hybrid"):
        core = core_vram or {}
        pid = core.get("pid")
        samples = int(core.get("samples") or 0)
        peak = float(core.get("peak_dedicated_mb") or 0.0)
        trig_phase = ""
        if isinstance(trigger, dict):
            trig_phase = str(trigger.get("phase") or trigger.get("status") or "")
        elif isinstance(trigger, str):
            trig_phase = trigger.partition(":")[0]
        waived = trig_phase in EARLY_TRIGGERS
        # Z-498: the sampler ticks every 5 s, so a short cancelled run can end with one tick (taken before
        # the weights were on the card: W6's ltx_step2 read 343.8 MB at t 7.6 s and cancelled at step 2) or
        # none (W6's cold_load). One tick or none cannot show a peak, so the floor is not judged from it.
        # The run is still proved to be the core's by the core's own status event: the cancel's trigger is
        # a dict read off the stream (a requested "denoise:2" string is not an observation) whose phase is
        # in CORE_STATUSES, the vocabulary the worker engine never emits (the wrong-engine abort reads the
        # same split). Two or more ticks keep the old reading, floor included, so a core that sat under the
        # floor for a whole run still fails.
        observed_core_status = isinstance(trigger, dict) and trig_phase in CORE_STATUSES
        unjudgeable = observed_core_status and samples < 2
        if unjudgeable and samples == 0:
            live = waived       # no tick at all: only an early trigger can end before the first one
        elif unjudgeable:
            live = bool(pid)    # one tick: the core's pid was read, the floor cannot be
        else:
            live = bool(pid) and samples >= 1 and (peak >= CORE_CANCEL_FLOOR_MB or waived)
        check_name = (
            f"the cancelled run ran on the core (core_vram: live pid, a sample, peak dedicated >= {CORE_CANCEL_FLOOR_MB:.0f} MB"
            + (f"; waived for early trigger '{trig_phase}')" if waived else ")")
        )
        detail = (
            f"pid {str(pid)[:8] or 'none'}, {samples} sample(s), peak dedicated {peak:.1f} MB"
            + (f" (floor waived for {trig_phase})" if waived else "")
        )
        if unjudgeable and live and peak < CORE_CANCEL_FLOOR_MB:
            detail += (f" (floor not judgeable from {samples} sample(s); the core's own '{trig_phase}' status event"
                       " is the proof, Z-498)")
        return [(check_name, live, detail)]
    engine = result.get("execution_mode")
    rows: list[tuple[str, bool, str]] = [(f"execution_mode is '{expect}'", engine == expect, f"got {engine!r}")]
    if expect in ("native", "hybrid"):
        routes = result.get("component_routes") or {}
        rows.append(("component_routes published for a native/hybrid run", bool(routes), json.dumps(routes)[:220]))
        kernels = result.get("kernel_ids") or []
        rows.append(("kernel_ids published for a native/hybrid run", bool(kernels), json.dumps(kernels)[:220]))
        shape = kernel_id_problem(kernels) if kernels else None
        rows.append(("every kernel id names a device backend the tree builds and a kernel (no stand-in)",
                     bool(kernels) and shape is None, shape or json.dumps(kernels)[:220]))
        if expect == "native":
            word = route_words_problem(routes) if routes else None
            rows.append(("every component ran in the core (no staged, python or unknown route)",
                         bool(routes) and word is None, word or json.dumps(routes)[:220]))
            if _is_still(result):
                record = stage_record_problem(result)
                rows.append(("the denoise stage's execution is recorded: the kernels it used and the GEMMs it submitted",
                             record is None, record or json.dumps((result.get("stage_kernels") or {}).get("transformer"))[:220]))
    return rows


def core_peak_check(core_vram: dict | None, cap: float) -> tuple[str, bool, str] | None:
    """Z-402 (msg-212 s4): the receipt's line for the CORE's own dedicated peak, beside the worker's.

    The worker's ``peak dedicated VRAM <= cap`` line judges the WORKER's process (Z-329); on the native
    route the core holds the weights, so its own OS WDDM peak (``receipt["core_vram"]``, Z-143) is
    judged against the SAME ``cap`` the worker line reads - never a retyped figure. A run that carries
    no ``core_vram`` block (legacy: ``None``) gets no line, because the law it states does not exist
    there. ``None`` from this helper means "no line".
    """
    peak = core_vram.get("peak_dedicated_mb") if isinstance(core_vram, dict) else None
    if peak is None:
        return None
    return (f"core peak dedicated <= {cap:.0f} MB", float(peak) <= cap, f"core peak {peak} MB")


def core_guard_block(events: list, job_id: str) -> dict | str:
    """Z-333: the guard's own record for one receipt, from the vram events' fields.

    The worker puts `core_guard` (its state: awaiting, clean, over, breach, unmeasured, or unarmed) on every tick, with the
    excess the formula read, how many successive readings were over and the age of the reading judged. This keeps that per
    receipt: the count of ticks by state, the largest judged excess, the largest streak and the largest age - or the word
    UNARMED when no tick carried the field, so a receipt can never be silent about whether a guard was watching."""
    ticks = [e for e in events if e.get("job_id") == job_id and "core_guard" in e]
    if not ticks:
        return "UNARMED"
    by_state: dict[str, int] = {}
    for e in ticks:
        state = str(e["core_guard"])
        by_state[state] = by_state.get(state, 0) + 1
    excesses = [e["core_judged_excess_mb"] for e in ticks if isinstance(e.get("core_judged_excess_mb"), (int, float))]
    overs = [e["core_over_readings"] for e in ticks if isinstance(e.get("core_over_readings"), int)]
    ages = [e["core_reading_age_s"] for e in ticks if isinstance(e.get("core_reading_age_s"), (int, float))]
    return {"ticks": len(ticks), "states": by_state,
            "max_judged_excess_mb": max(excesses) if excesses else None,
            "max_over_readings": max(overs) if overs else None,
            "max_reading_age_s": max(ages) if ages else None}


def backend_config():
    """The gateway's own ``app.config``, imported from the backend tree (Z-333's second commit).

    ``app`` lives under ``backend/`` and this runner is started from the repo root, where it is not importable, so the tree goes
    onto ``sys.path`` first - the way ``preset_expectation`` and the media helpers do. ``run()`` imported it bare at the spill
    line, and every live job that reached its receipt died there with ModuleNotFoundError after the core had finished and before
    anything was written (Z-330's first window start, 13:36: the 17-frame warm-up completed, the receipt never existed)."""
    backend = ROOT / "backend"
    if str(backend) not in sys.path:
        sys.path.insert(0, str(backend))
    from app import config
    return config


def preset_expectation(family: str, preset: str, steps, cfg) -> dict:
    """What the gateway's record must say for one ``--preset`` request (Z-247, the request-side half of Z-248).

    The recipe table is the gateway's own (``studio_presets``, pure data, imported from the backend tree the
    same way the media helpers import theirs): the expansion is computed for the opinions this runner sent
    (``steps``/``cfg`` as passed, where 0/None is no opinion), and the record is the one ``expansion_record``
    builds from the recipe's plain entries - the dispatch's resolved set names the same adapters at the same
    strengths. Raises ValueError for a word or a family the table refuses, exactly as the dispatch does."""
    backend = Path(__file__).resolve().parents[2] / "backend"
    if str(backend) not in sys.path:
        sys.path.insert(0, str(backend))
    from app.engine import studio_presets

    expansion = studio_presets.expand_preset(family, preset, {"steps": steps, "cfg": cfg})
    return studio_presets.expansion_record(preset, expansion)


def preset_mismatch(expected: dict | None, record, outcome: str) -> str:
    """How the record on the result differs from the expected expansion ("" when they agree, Z-247).

    ``expected`` None means the recipe table refuses this request: then the only honest outcome is a job
    that did not complete and carries no record. A completed job must carry the record, field for field:
    the name, whether anything was applied, the steps/cfg the recipe set (null where the request's own
    value stood), and the recipe's adapters in attach order at their strengths."""
    if expected is None:
        if outcome == "job_completed":
            return "the job completed although the recipe table refuses this preset request"
        return "" if record is None else "a refused preset still left a record on the result"
    if not isinstance(record, dict):
        return "the result carries no preset record (result.preset is missing or null)"
    diffs = []
    for key in ("name", "applied", "steps", "cfg"):
        if record.get(key) != expected.get(key):
            diffs.append(f"{key}: recorded {record.get(key)!r}, expected {expected.get(key)!r}")
    if record.get("loras") != expected.get("loras"):
        diffs.append(f"loras: recorded {record.get('loras')!r}, expected {expected.get('loras')!r}")
    return "; ".join(diffs)


def cancel_landing(mine: list, terminal: dict | None, cancel_at: float | None) -> tuple[float | None, str | None, int]:
    """When the job's terminal event reached the driver, on the driver's clock, and whose clock stamped it (Z-256).

    The stamp that counts is the telemetry socket's: ``collect`` stamps every event the moment the socket delivers it, so it does not
    depend on what the follow loop was doing at the time. The hub poll is a safety net for a dropped socket and its record is stamped when
    the poll *returned*, which can be a whole query later than the event; it is used only when no socket event exists, and is named as
    such. Terminal events from before the request are not an answer to it. Of several (the core relays its own, then the worker emits the
    merged one) the last is the job's final word, as the follow loop has always kept. Returns (stamp, "ws_event" | "hub_poll" | None, how
    many socket terminal events were counted)."""
    ws = [e for e in mine if e.get("event") in TERMINAL and e.get("_t") is not None
          and (cancel_at is None or float(e["_t"]) >= float(cancel_at))]
    if ws:
        return float(ws[-1]["_t"]), "ws_event", len(ws)
    polled = (terminal or {}).get("_t")
    if polled is not None and (cancel_at is None or float(polled) >= float(cancel_at)):
        return float(polled), "hub_poll", 0
    return None, None, 0


def cancel_budget_check(budget_ms: float, seconds_to_terminal, source: str | None = "ws_event") -> tuple[str, bool, str]:
    """The ``--test-cancel-ms`` budget (Z-118): the unwind from the cancel request to the terminal
    event must fit the owner's sub-250 ms cancellation law. Judged only on a stamp the socket took
    (Z-256): a number from the hub poll is a poll's lateness, not the job's unwind, and fails by saying so."""
    name = f"cancel unwound within {budget_ms:.0f} ms"
    ms = None if seconds_to_terminal is None else float(seconds_to_terminal) * 1000.0
    if ms is None:
        return (name, False, "no terminal event")
    if source != "ws_event":
        return (name, False, f"{ms:.1f} ms, but the terminal event only reached the driver through the hub poll "
                             f"({source or 'unknown source'}): the stamp is the poll's, so the unwind is not measured")
    return (name, ms <= budget_ms, f"{ms:.1f} ms")


def busiest_process(cpu: dict) -> dict | None:
    """The busiest process the CPU stamp names (Z-200), looked for where the stamp keeps it:
    ``processes.windows.<label>.top`` - the job's own window first, then the baseline before it.
    ``None`` when the stamp holds no process data (psutil missing, or every process under the floor)."""
    windows = (((cpu or {}).get("processes") or {}).get("windows")) or {}
    for label in ("during_job", "before_dispatch"):
        top = (windows.get(label) or {}).get("top") or []
        if top and isinstance(top[0], dict):
            return {**top[0], "window": label}
    return None


# -------------------------------------------------------------------------------- LoRA stacks (Z-207)
LORA_MAX = 3                          # the gateway's limit on stacked adapters (engine_bridge.MAX_LORAS)
LORA_WEIGHT_RANGE = (-1.0, 2.0)       # and on a weight (LoraRef, engine_bridge.LORA_STRENGTH_RANGE)


def parse_lora(text: str) -> dict:
    """One ``--lora ID[:WEIGHT]`` as the ``{"id", "weight"}`` entry the gateway's ``loras`` list takes.

    ID is a plain file name from ``ckpts/loras``: the store resolves it, and a path, a traversal or a colon in it is
    refused here, before a job exists, as the gateway would refuse it. WEIGHT is a number from -1.0 to 2.0 and
    defaults to 1.0, the gateway's own default. Anything else raises ``argparse.ArgumentTypeError`` naming the problem."""
    raw = str(text).strip()
    if "/" in raw or "\\" in raw:
        raise argparse.ArgumentTypeError(f"{text!r}: the adapter must be a plain file name from ckpts/loras, not a path")
    name, sep, tail = raw.rpartition(":")
    if not sep:
        name, tail = raw, None
    name = name.strip()
    if not name:
        raise argparse.ArgumentTypeError(f"{text!r}: no adapter file name before the weight")
    if ":" in name or name in (".", "..") or any(ord(c) < 32 for c in name):
        raise argparse.ArgumentTypeError(f"{text!r}: the adapter must be a plain file name from ckpts/loras")
    weight = 1.0
    if tail is not None:
        try:
            weight = float(tail)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{text!r}: weight {tail.strip()!r} is not a number") from None
        low, high = LORA_WEIGHT_RANGE
        if not low <= weight <= high:                                  # a nan fails this too
            raise argparse.ArgumentTypeError(f"{text!r}: weight {weight} is outside {low} to {high}")
    return {"id": name, "weight": weight}


def _same_strength(a, b) -> bool:
    try:
        return abs(float(a) - float(b)) <= 1e-6
    except (TypeError, ValueError):
        return False


def lora_checks(requested: list[dict], result: dict, preset_loras: list | None = None) -> list[tuple[str, bool, str]]:
    """The ``--lora`` audit: what a finished job reports about the adapters it was asked to carry.

    The request carrying an adapter proves nothing, and the native conformance core echoes every descriptor it is handed
    while merging none, so the receipt is held to the engine's own account:

    * ``features.loras_applied``, which every route writes: the adapters that were attached, in the order named, each at
      the strength asked. An adapter of weight 0 is opened and checked and contributes nothing, so it is not expected
      here. One that was dropped, reordered, re-weighted or padded in fails, with the family's own note quoted.
    * ``adapters[]``, which the native route writes (a legacy run has none and is judged on the list above): an entry per
      requested adapter, in order, at the strength asked, ``applied`` (false only at weight 0), and an applied one with its
      merge counts: ``applied_modules`` above zero, and ``applied_modules + skipped_modules`` within ``modules``.

    A request that carried a preset (Z-247) asked for more than its own list: the recipe's adapters lead the
    attach order (the Z-248 record's ``loras``), so ``preset_loras`` is prefixed to both expectations. The
    audit loses no strictness - a dropped, reordered, re-weighted or padded adapter still fails, including a
    recipe adapter at the wrong strength; what stops is counting the recipe's legitimate lead as padding."""
    result = result if isinstance(result, dict) else {}
    features = result.get("features") if isinstance(result.get("features"), dict) else {}
    recipe = [(str(g["name"]), float(g["strength"])) for g in preset_loras or []
              if isinstance(g, dict) and g.get("name") is not None and isinstance(g.get("strength"), (int, float))]
    want = recipe + [(str(r["id"]), float(r["weight"])) for r in requested]
    live = [(n, w) for n, w in want if w != 0.0]
    rows: list[tuple[str, bool, str]] = []

    reported = features.get("loras_applied")
    pairs = ([(g.get("name"), g.get("strength")) for g in reported]
             if isinstance(reported, list) and all(isinstance(g, dict) for g in reported) else None)
    raw_notes = features.get("notes")
    notes = "; ".join(n for n in (raw_notes if isinstance(raw_notes, list) else []) if isinstance(n, str) and ("LoRA" in n or "adapter" in n))
    ok = (pairs is not None and len(pairs) == len(live)
          and all(n == wn and _same_strength(s, ws) for (n, s), (wn, ws) in zip(pairs, live)))
    rows.append(("features.loras_applied names the requested adapters at their strengths, in the order given", ok,
                 f"asked {live} | reported {pairs}" + (f" | {notes[:240]}" if notes and not ok else "")))

    entries = result.get("adapters")
    if entries is None:
        return rows                                                    # a legacy run: no adapters[] to judge
    if not (isinstance(entries, list) and all(isinstance(e, dict) for e in entries)):
        rows.append(("adapters[] is a list of entries", False, json.dumps(entries, default=str)[:200]))
        return rows
    echoed = [(e.get("name"), e.get("strength")) for e in entries]
    rows.append(("adapters[] has an entry for every requested adapter, in order, at the strength asked",
                 len(entries) == len(want) and all(n == wn and _same_strength(s, ws) for (n, s), (wn, ws) in zip(echoed, want)),
                 f"asked {want} | reported {echoed}"))
    wrong = [f"{wn} @ {ws:g} reports applied={e.get('applied')!r}" + (f" ({e['note']})" if e.get("note") else "")
             for e, (wn, ws) in zip(entries, want) if bool(e.get("applied")) != (ws != 0.0)]
    rows.append(("every adapter of non-zero weight says applied, and one of weight 0 does not", not wrong, "; ".join(wrong)[:300]))
    bad = []
    for e, (wn, _ws) in zip(entries, want):
        if not e.get("applied"):
            continue
        modules, applied, skipped = e.get("modules"), e.get("applied_modules"), e.get("skipped_modules", 0)
        counted = all(isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in (modules, applied, skipped))
        if not (counted and applied > 0 and applied + skipped <= modules):
            bad.append(f"{wn}: modules {modules!r}, applied {applied!r}, skipped {skipped!r}")
    rows.append(("an applied adapter reports its merge: applied modules above zero, applied + skipped within the modules it holds",
                 not bad, "; ".join(bad)[:300]))
    return rows


def lora_summary_lines(requested: list[dict], result: dict) -> list[str]:
    """One console line per requested adapter: what the engine said became of it."""
    result = result if isinstance(result, dict) else {}
    features = result.get("features") if isinstance(result.get("features"), dict) else {}
    attached = {g.get("name") for g in (features.get("loras_applied") or []) if isinstance(g, dict)}
    entries = {e.get("name"): e for e in (result.get("adapters") or []) if isinstance(e, dict)} if isinstance(result.get("adapters"), list) else {}
    lines = []
    for r in requested:
        e = entries.get(r["id"]) or {}
        merge = (f" ({e.get('applied_modules')} of {e.get('modules')} modules merged, {e.get('skipped_modules')} skipped, "
                 f"rank {e.get('rank_min')}-{e.get('rank_max')})" if "modules" in e else "")
        lines.append(f"  LoRA {r['id']} @ {r['weight']:g}: {'attached' if r['id'] in attached else 'NOT reported attached'}{merge}")
    return lines


def rejection_receipt(base: str, health: dict | None, shown: dict, status: int, body: bytes, cpu_stamp: dict | None) -> dict:
    """The receipt of a request the gateway refused before a job existed: what was asked and what the gateway said."""
    text = (body or b"")[:2000].decode("utf-8", "replace")
    try:
        parsed = json.loads(text)
    except ValueError:
        parsed = None
    reason = parsed.get("detail") if isinstance(parsed, dict) else None
    reason = reason if isinstance(reason, str) else (json.dumps(reason, default=str)[:500] if reason is not None else text[:500])
    return {"receipt": "zethus.generation-proof/v1", "created": datetime.now().isoformat(timespec="seconds"),
            "base": base, "gpu": (health or {}).get("gpu"), "request": shown, "job_id": None,
            "outcome": "dispatch_rejected", "error": f"HTTP {status}: {reason}", "http": {"status": status, "reason": reason},
            "conditions": {"cpu_load": cpu_stamp},
            "checks": [{"name": "the gateway accepted the request", "ok": False, "detail": f"HTTP {status}: {reason}"}],
            "verdict": "FAIL"}


# -------------------------------------------------------------------------------- http helpers
def http(method: str, url: str, payload: dict | None = None, headers: dict | None = None,
         timeout: float = 30.0, read: bool = True):
    """(status, headers, body_bytes). HTTP errors are returned, not raised."""
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    hdrs = {"Content-Type": "application/json", **(headers or {})} if payload is not None else dict(headers or {})
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        resp = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as err:
        resp = err
    body = resp.read() if read else b""
    return resp.status if hasattr(resp, "status") else resp.code, dict(resp.headers.items()), body


def get_json(url: str, timeout: float = 15.0) -> dict:
    status, _headers, body = http("GET", url, timeout=timeout)
    if status != 200:
        raise RuntimeError(f"GET {url} -> HTTP {status}")
    return json.loads(body)


# -------------------------------------------------------------------------------- media probes
def find_ffmpeg() -> str | None:
    found = shutil.which("ffmpeg")
    if found:
        return found
    sys.path.insert(0, str(ROOT / "backend"))
    try:
        from app.engine.exporter import find_ffmpeg as _find          # same resolver the engine uses
        return _find()
    except Exception:
        return None


def mp4_boxes(path: Path, limit: int = 24) -> list[str]:
    """Top-level ISO-BMFF box order, e.g. ['ftyp', 'moov', 'free', 'mdat']."""
    names: list[str] = []
    total = path.stat().st_size
    with open(path, "rb") as fh:
        pos = 0
        while pos + 8 <= total and len(names) < limit:
            fh.seek(pos)
            head = fh.read(16)
            size, kind = struct.unpack(">I4s", head[:8])
            header_len = 8
            if size == 1:
                size = struct.unpack(">Q", head[8:16])[0]
                header_len = 16
            elif size == 0:
                size = total - pos
            names.append(kind.decode("latin1"))
            if size < header_len:
                break
            pos += size
    return names


def probe_media(ffmpeg: str, path: Path) -> dict:
    run = lambda *a: subprocess.run([ffmpeg, "-hide_banner", "-nostdin", *a], capture_output=True,
                                    text=True, encoding="utf-8", errors="replace").stderr
    head = run("-i", str(path))
    media: dict = {"video": None, "audio": None, "duration_s": None}
    duration = re.search(r"Duration: (\d+):(\d+):(\d+(?:\.\d+)?)", head)
    if duration:
        h, m, s = duration.groups()
        media["duration_s"] = round(int(h) * 3600 + int(m) * 60 + float(s), 3)
    for line in head.splitlines():
        if "Video:" in line and media["video"] is None:
            size = re.search(r"\b(\d{2,5})x(\d{2,5})\b", line)
            fps = re.search(r"(\d+(?:\.\d+)?) fps", line)
            pix = re.search(r"\b(yuv\w+|rgb\w+|gbr\w+|gray\w*)\b", line)
            media["video"] = {"codec": re.search(r"Video: (\w+)", line).group(1),
                              "width": int(size.group(1)) if size else None,
                              "height": int(size.group(2)) if size else None,
                              "fps": float(fps.group(1)) if fps else None,
                              "pix_fmt": pix.group(1) if pix else None}
        elif "Audio:" in line and media["audio"] is None:
            rate = re.search(r"(\d+) Hz", line)
            media["audio"] = {"codec": re.search(r"Audio: (\w+)", line).group(1),
                              "sample_rate": int(rate.group(1)) if rate else None,
                              "layout": "stereo" if "stereo" in line else ("mono" if "mono" in line else "other")}
    decode = run("-i", str(path), "-map", "0:v:0", "-f", "null", "-")
    counts = re.findall(r"frame=\s*(\d+)", decode)
    media["frames_decoded"] = int(counts[-1]) if counts else None
    media["decode_errors"] = [ln for ln in decode.splitlines() if re.search(r"error|invalid|corrupt", ln, re.I)][:5]
    return media


def probe_image(path: Path) -> dict:
    """Facts about a still: format, size, alpha coverage and tonal spread."""
    from PIL import Image
    with Image.open(path) as im:
        im.load()
        facts: dict = {"format": im.format, "mode": im.mode, "width": im.width, "height": im.height}
        try:
            import numpy as np
            if "A" in im.getbands():
                alpha = np.asarray(im.getchannel("A"))
                facts.update(alpha_min=int(alpha.min()), alpha_max=int(alpha.max()),
                             transparent_fraction=round(float((alpha < 16).mean()), 4),
                             opaque_fraction=round(float((alpha > 240).mean()), 4))
            luma = np.asarray(im.convert("L"), dtype=np.float32)
            facts.update(mean_luma=round(float(luma.mean()), 2), std_luma=round(float(luma.std()), 2))
        except ImportError:
            facts["numpy_missing"] = True       # alpha and tonal facts cannot be measured here; the checks say so (Z-385)
    return facts


def tonal_content_verdict(facts: dict) -> tuple[bool, str]:
    """The 'not flat' check on a still's facts. Without numpy the spread was never measured, and that is a failed check that
    says why, not a KeyError: the 2026-11-02 smoke ran this runner with the PATH interpreter (no numpy) and it died instead of reporting."""
    spread = facts.get("std_luma")
    if spread is None:
        return False, ("numpy is not importable in this interpreter, so the tonal spread was not measured; "
                       "run the runner with the project's interpreter (backend\\.venv\\Scripts\\python.exe)")
    return spread > 3.0, f"luma std {spread}"


def alpha_on_checker(path: Path, target: Path) -> str:
    """Composite an RGBA still over a grey checkerboard so the transparency can be judged by eye."""
    import numpy as np
    from PIL import Image
    with Image.open(path) as im:
        rgba = im.convert("RGBA")
    yy, xx = np.mgrid[0:rgba.height, 0:rgba.width]
    light = (((yy // 32) + (xx // 32)) % 2 == 0)[..., None]
    ground = np.where(light, np.uint8(205), np.uint8(130)) * np.ones((1, 1, 3), dtype=np.uint8)
    canvas = Image.fromarray(ground.astype(np.uint8)).convert("RGBA")
    canvas.alpha_composite(rgba)
    target.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(target)
    return str(target)


def picture_data_url(path: Path) -> str:
    """The picture as the studio sends it: a base64 data URL."""
    kinds = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}
    return f"data:{kinds.get(path.suffix.lower(), 'image/png')};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def image_payload_fields(image: str, image_end: str) -> tuple[dict, dict, dict]:
    """The start/end picture fields for the payload, what the console and the receipt show of them, and the
    receipt's ``conditioning_inputs`` block (Z-407): both inputs by name with their full sha256, which is what
    the G4 first/last-frame comparison needs. The field rule is the studio's own (``frontend/src/lib/gateway.ts``):
    the bytes travel as a data: URL, so a start picture is ``image_b64`` and an end picture ``image_end_b64``.
    Whether the family honours an end frame is the gateway's call and is never pre-judged here - a family that
    refuses one (FastH3 Omni) gets the refusal back as the answer, and the receipt records it.
    """
    fields: dict = {}
    shown: dict = {}
    inputs: dict = {}
    for slot, raw_path in (("image_start", image), ("image_end", image_end)):
        if not raw_path:
            continue
        picture = Path(raw_path)
        raw = picture.read_bytes()
        field = "image_b64" if slot == "image_start" else "image_end_b64"
        fields[field] = picture_data_url(picture)
        shown[field] = f"<{picture.name}: {len(raw)} bytes, sha256 {hashlib.sha256(raw).hexdigest()[:12]}>"
        inputs[slot] = {"name": picture.name, "path": str(picture), "bytes": len(raw),
                        "sha256": hashlib.sha256(raw).hexdigest(), "sent_as": field}
    return fields, shown, inputs


# Z-665: the control slot's frames and the Continue video panel's clip. The field names and the shapes are the Studio's own, read off the
# generate request it posted (Temp/cursor/r3/z665_capture_after_held.json: guide_frames a list of data URLs, guide_mode "VG", continue_video_b64
# one data URL) and the gateway's own request model (GenerateRequest.guide_frames, guide_mode Literal["", "V", "VG"], continue_video_b64;
# MAX_GUIDE_FRAMES). Whether the gateway honours any of them, refuses them or routes the job to the worker is its call and is never
# pre-judged here: a refusal comes back as the answer and a rejection receipt records it.
GUIDE_MODES = ("V", "VG")                      # GenerateRequest.guide_mode is Literal["", "V", "VG"]; "" is the absent flag
GUIDE_MODE_DEFAULT = "VG"                      # what the Studio sent with frames in the Z-665 capture
GUIDE_FRAMES_MAX = 64                          # main.py MAX_GUIDE_FRAMES: a control clip travels as at most this many sampled pictures
CAMERA_MOTIONS = ("static", "pan_left", "pan_right", "tilt_up", "tilt_down", "zoom_in", "zoom_out", "roll_cw", "roll_ccw",
                  "orbit_left", "orbit_right")   # GenerateRequest.camera_motion's own list (main.py, the Director's moves)
CAMERA_MOTION_DEFAULT = "static"                 # GenerateRequest.camera_motion's own default, and what the Studio sends when no move is chosen
PICTURE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp")
VIDEO_KINDS = {".mp4": "video/mp4", ".webm": "video/webm", ".mov": "video/quicktime"}


def parse_picture_file(text: str) -> str:
    """``--guide-frame``: a picture file that exists and is a kind the Studio sends (PNG, JPEG or WebP). Refused here by name before
    anything is sent, so a typo is an exit-2 usage error and not a job that dies after the queue wait."""
    path = Path(str(text).strip())
    if path.suffix.lower() not in PICTURE_SUFFIXES:
        raise argparse.ArgumentTypeError(f"--guide-frame {text!r}: not a PNG, JPEG or WebP file name")
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"--guide-frame {text!r}: no such file")
    return str(path)


def parse_video_file(text: str) -> str:
    """``--continue-video``: a video file that exists and is a kind the Studio's Continue video panel sends (MP4, WebM or MOV)."""
    path = Path(str(text).strip())
    if path.suffix.lower() not in VIDEO_KINDS:
        raise argparse.ArgumentTypeError(f"--continue-video {text!r}: not an MP4, WebM or MOV file name")
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"--continue-video {text!r}: no such file")
    return str(path)


def video_data_url(path: Path) -> str:
    """The clip as the Studio sends it: a base64 data URL."""
    return f"data:{VIDEO_KINDS.get(path.suffix.lower(), 'video/mp4')};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def guide_payload_fields(frames: list[str], mode: str, video: str) -> tuple[dict, dict, dict]:
    """The control frames, guide mode and start video for the payload, what the console and the receipt show of them, and the
    receipt's ``conditioning_inputs`` entries (the same block Z-407 made for the first and last frame). Nothing given adds nothing:
    a run without these flags is the request it always was. Frames given and no mode sends ``GUIDE_MODE_DEFAULT``; a mode with no
    frames adds nothing (the CLI refuses that pair by name before this runs). The frame list is named by count, total bytes, first
    and last file and the sha256 of each end, plus one sha256 over the per-frame hashes in order, so a receipt reader can tell the
    exact set and its order without the bytes; the start video by name, size and sha256."""
    fields: dict = {}
    shown: dict = {}
    inputs: dict = {}
    if frames:
        paths = [Path(f) for f in frames]
        raws = [p.read_bytes() for p in paths]
        digests = [hashlib.sha256(r).hexdigest() for r in raws]
        use = mode or GUIDE_MODE_DEFAULT
        fields["guide_frames"] = [picture_data_url(p) for p in paths]
        fields["guide_mode"] = use
        total = sum(len(r) for r in raws)
        shown["guide_frames"] = (f"<{len(paths)} frame(s): {paths[0].name} .. {paths[-1].name}, {total} bytes, "
                                 f"sha256 first {digests[0][:12]} last {digests[-1][:12]}>")
        shown["guide_mode"] = use
        inputs["guide_frames"] = {"count": len(paths), "bytes": total, "first": paths[0].name, "last": paths[-1].name,
                                  "sha256_first": digests[0], "sha256_last": digests[-1],
                                  "sha256_of_hashes": hashlib.sha256("\n".join(digests).encode("ascii")).hexdigest(),
                                  "sent_as": "guide_frames", "mode": use}
    if video:
        clip = Path(video)
        raw = clip.read_bytes()
        fields["continue_video_b64"] = video_data_url(clip)
        shown["continue_video_b64"] = f"<{clip.name}: {len(raw)} bytes, sha256 {hashlib.sha256(raw).hexdigest()[:12]}>"
        inputs["continue_video"] = {"name": clip.name, "path": str(clip), "bytes": len(raw),
                                    "sha256": hashlib.sha256(raw).hexdigest(), "sent_as": "continue_video_b64"}
    return fields, shown, inputs


# Z-668: the reference picker's pictures and their size. The names and the limits are the gateway's own (GenerateRequest.image_refs, a list of
# image data URLs, at most MAX_IMAGE_REFS; image_refs_relative_size, an int from 50 to 400) and the Studio's (gateway.ts: image_refs when the
# picker holds any, image_refs_relative_size beside it, 100 by default). Which models take a reference is the gateway's call (the rest answer
# 422) and is never pre-judged here: a refusal comes back as the answer and a rejection receipt records it.
IMAGE_REFS_MAX = 9                             # main.py MAX_IMAGE_REFS
IMAGE_REF_SIZE_RANGE = (50, 400)               # GenerateRequest.image_refs_relative_size: ge=50, le=400
IMAGE_REF_SIZE_DEFAULT = 100                   # what the Studio sends beside its references; the bridge applies the same 100 when a job omits it


def parse_image_ref_file(text: str) -> str:
    """``--image-ref``: a picture file that exists and is a kind the Studio sends (PNG, JPEG or WebP). Refused here by name before anything is
    sent, so a typo is an exit-2 usage error and not a job that dies after the queue wait."""
    path = Path(str(text).strip())
    if path.suffix.lower() not in PICTURE_SUFFIXES:
        raise argparse.ArgumentTypeError(f"--image-ref {text!r}: not a PNG, JPEG or WebP file name")
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"--image-ref {text!r}: no such file")
    return str(path)


def parse_image_ref_size(text: str) -> int:
    """``--image-ref-size``: a whole percent from 50 to 400, the range the gateway's own request field takes."""
    try:
        value = int(str(text).strip())
    except ValueError:
        raise argparse.ArgumentTypeError(f"--image-ref-size {text!r}: not a whole number") from None
    if not IMAGE_REF_SIZE_RANGE[0] <= value <= IMAGE_REF_SIZE_RANGE[1]:
        raise argparse.ArgumentTypeError(f"--image-ref-size {text!r}: outside {IMAGE_REF_SIZE_RANGE[0]} to {IMAGE_REF_SIZE_RANGE[1]} (the gateway's range)")
    return value


def reference_payload_fields(refs: list[str], size) -> tuple[dict, dict, dict]:
    """The reference pictures and their size for the payload, what the console and the receipt show of them, and the receipt's
    ``conditioning_inputs`` entry. Nothing given adds nothing: a run without these flags is the request it always was. Pictures given and no
    size sends ``IMAGE_REF_SIZE_DEFAULT`` (what the Studio sends); a size alone is sent alone and the gateway decides. The set is named by
    count, total bytes, every file name in order, the sha256 of each end and one sha256 over the per-picture hashes in order, so a receipt
    reader can tell the exact set and its order without the bytes."""
    fields: dict = {}
    shown: dict = {}
    inputs: dict = {}
    if refs:
        paths = [Path(r) for r in refs]
        raws = [p.read_bytes() for p in paths]
        digests = [hashlib.sha256(r).hexdigest() for r in raws]
        use = IMAGE_REF_SIZE_DEFAULT if size is None else size
        total = sum(len(r) for r in raws)
        fields["image_refs"] = [picture_data_url(p) for p in paths]
        fields["image_refs_relative_size"] = use
        shown["image_refs"] = (f"<{len(paths)} picture(s): {paths[0].name} .. {paths[-1].name}, {total} bytes, "
                               f"sha256 first {digests[0][:12]} last {digests[-1][:12]}>")
        shown["image_refs_relative_size"] = use
        inputs["image_refs"] = {"count": len(paths), "bytes": total, "names": [p.name for p in paths],
                                "sha256_first": digests[0], "sha256_last": digests[-1],
                                "sha256_of_hashes": hashlib.sha256("\n".join(digests).encode("ascii")).hexdigest(),
                                "sent_as": "image_refs", "relative_size": use}
    elif size is not None:
        fields["image_refs_relative_size"] = size
        shown["image_refs_relative_size"] = size
        inputs["image_refs_relative_size"] = {"relative_size": size, "sent_as": "image_refs_relative_size", "pictures": 0}
    return fields, shown, inputs


def parse_denoise(text: str) -> float:
    """``--denoising-strength``: a finite fraction from 0 to 1, the range the gateway's own request field takes
    (``denoising_strength: float = Field(1.0, ge=0.0, le=1.0)``). Refused here by name before anything is sent, so a
    typo is an exit-2 usage error and not a job that dies after the queue wait."""
    try:
        value = float(str(text).strip())
    except ValueError:
        raise argparse.ArgumentTypeError(f"--denoising-strength {text!r}: not a number") from None
    if not 0.0 <= value <= 1.0:                      # also refuses nan and both infinities: every comparison with nan is false
        raise argparse.ArgumentTypeError(f"--denoising-strength {text!r}: outside 0 to 1 (the gateway takes a fraction)")
    return value


def denoise_payload_fields(value: float | None) -> dict:
    """The request field for a denoise value, or nothing. ``None`` (the flag not given) adds no key at all, so a run
    without the flag sends the same request it always did and the gateway's own default (1.0) applies. Whether a
    family honours a value, refuses it or routes the job elsewhere because of it is the gateway's call and is never
    pre-judged here; the receipt's ``request`` names what was sent."""
    return {} if value is None else {"denoising_strength": float(value)}


# The Skip Steps cache the Studio offers on 10Eros (M458 Z-642). The two lists are the gateway's own: GenerateRequest.step_cache is
# ``Literal["none", "first_block"]`` and check_step_cache accepts a strength when ``round(strength, 2)`` is one of STEP_CACHE_STRENGTHS.
# tools/ops/probe_runner_step_cache.py compares them with the gateway's text, and the leg driver compares them again on the tree it runs.
STEP_CACHE_KINDS = ("none", "first_block")
STEP_CACHE_STRENGTHS = (0.06, 0.08, 0.10, 0.12, 0.14)


def parse_step_cache(text: str) -> str:
    """``--step-cache``: ``none`` or ``first_block``, the two values the gateway's ``step_cache`` field takes. Refused here by
    name before anything is sent. Whether a family can run the cache is the gateway's call (422 for the others)."""
    kind = str(text).strip()
    if kind not in STEP_CACHE_KINDS:
        raise argparse.ArgumentTypeError(f"--step-cache {text!r}: not one of {', '.join(STEP_CACHE_KINDS)}")
    return kind


def parse_step_cache_strength(text: str) -> float:
    """``--step-cache-strength``: the threshold the Studio's Skip Steps row sends, one of the gateway's listed values by its own
    test (``round(value, 2)`` in the list, so 0.081 passes at the gateway and here alike). Refused here by name, with exit 2,
    before anything is sent. nan and the infinities are refused: they are not in the list."""
    try:
        value = float(str(text).strip())
    except ValueError:
        raise argparse.ArgumentTypeError(f"--step-cache-strength {text!r}: not a number") from None
    if round(value, 2) not in STEP_CACHE_STRENGTHS:
        raise argparse.ArgumentTypeError(
            f"--step-cache-strength {text!r}: not one of {', '.join(f'{s:g}' for s in STEP_CACHE_STRENGTHS)} (the gateway's list)")
    return value


def step_cache_payload_fields(kind: str | None, strength: float | None) -> dict:
    """The request fields for a step cache, or nothing. ``None`` (a flag not given) adds no key at all, so a run without the
    flags sends the same request it always did (the gateway's default, no cache, applies) and ``none`` given on purpose is a
    different request from an absent flag. A strength without a kind is sent as it is: the gateway refuses it by name, and
    that refusal is a result, not something the runner pre-judges."""
    fields: dict = {}
    if kind is not None:
        fields["step_cache"] = kind
    if strength is not None:
        fields["step_cache_strength"] = float(strength)
    return fields


def inpaint_checks(out_file: Path, base_path: Path, mask_path: Path, sheet: Path) -> list[tuple[str, bool, str]]:
    """What a masked repaint has to have done, judged on the files: the result has the base picture's size, every
    pixel outside the mask is the base picture's own byte, the masked area really changed and is not the red the
    model was shown. Writes a contact sheet (base | mask | result) for the eye."""
    import numpy as np
    from PIL import Image
    sys.path.insert(0, str(ROOT / "backend"))
    from app import inpaint                                  # the plan the engine built: same sizes, same soft mask
    plan = inpaint.plan(picture_data_url(base_path), picture_data_url(mask_path), 32)
    with Image.open(out_file) as im:
        out = np.asarray(im.convert("RGB"))
    found: list[tuple[str, bool, str]] = []
    found.append(("inpaint: the result has the base picture's size",
                  out.shape[:2] == (plan.size[1], plan.size[0]), f"result {out.shape[1]}x{out.shape[0]} | base {plan.size[0]}x{plan.size[1]} | worked at {plan.work[0]}x{plan.work[1]}"))
    if out.shape[:2] != plan.base.shape[:2]:
        return found
    outside = plan.mask == 0
    differing = int((out[outside] != plan.base[outside]).any(axis=1).sum())
    found.append(("inpaint: outside the mask the result is the base picture, byte for byte",
                  differing == 0, f"{int(outside.sum())} pixels outside the mask, {differing} differ"))
    inside = plan.mask >= 0.999
    moved = float(np.abs(out[inside].astype(np.int16) - plan.base[inside].astype(np.int16)).mean()) if inside.any() else 0.0
    found.append(("inpaint: the masked area changed", moved >= 10.0, f"mean change {moved:.1f} levels over {int(inside.sum())} pixels"))
    mean_colour = out[inside].reshape(-1, 3).mean(axis=0) if inside.any() else np.zeros(3)
    found.append(("inpaint: the masked area is not the red the model was shown",
                  float(np.abs(mean_colour - np.array(inpaint.GUIDE_FILL, np.float32)).sum()) > 120.0,
                  f"mean colour there {[round(float(v)) for v in mean_colour]}"))
    shade = np.asarray(Image.fromarray(plan.base).convert("RGB"), dtype=np.float32)
    tint = shade * (1 - 0.65 * plan.mask[..., None]) + np.array([0, 220, 255], np.float32) * 0.65 * plan.mask[..., None]
    panels = [Image.fromarray(a.astype(np.uint8)) for a in (plan.base, tint, out)]
    height = 512
    panels = [p.resize((max(1, round(p.width * height / p.height)), height), Image.Resampling.LANCZOS) for p in panels]
    canvas = Image.new("RGB", (sum(p.width for p in panels) + 8 * (len(panels) - 1), height), (24, 24, 24))
    left = 0
    for panel in panels:
        canvas.paste(panel, (left, 0))
        left += panel.width + 8
    sheet.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(sheet)
    found.append(("inpaint: contact sheet written (base | mask | result)", sheet.is_file(), str(sheet)))
    return found


def save_previews(packets: list[bytes], directory: Path, label: str) -> dict:
    """Write one job's latent preview frames and a contact sheet; say whether they carry colour and
    spatial structure (a preview that is grey noise reads as a smoothness near 1.1, a picture well under 0.5)."""
    import io
    import numpy as np
    from PIL import Image, ImageDraw
    directory.mkdir(parents=True, exist_ok=True)
    decoded = []
    for n, packet in enumerate(packets):
        step, _idx = struct.unpack("<HH", packet[4:8])
        (directory / f"{n:03d}_step{step:03d}.webp").write_bytes(packet[8:])
        decoded.append((step, Image.open(io.BytesIO(packet[8:])).convert("RGB")))
    report: dict = {"count": len(decoded), "dir": str(directory), "sheet": None}
    if not decoded:
        return report

    def measures(image) -> dict:
        arr = np.asarray(image, dtype=np.float32)
        luma = arr.mean(axis=2)
        spread = float(luma.std()) or 1.0
        return {"chroma": float((np.abs(arr[..., 0] - arr[..., 1]) + np.abs(arr[..., 1] - arr[..., 2])).mean() / 2.0),
                "smooth_h": float(np.abs(np.diff(luma, axis=1)).mean() / spread),
                "smooth_v": float(np.abs(np.diff(luma, axis=0)).mean() / spread)}

    final = measures(decoded[-1][1])
    report["last_frame"] = {key: round(value, 3) for key, value in final.items()}
    report["max_chroma"] = round(max(measures(img)["chroma"] for _s, img in decoded), 3)
    pick = sorted({round(i * (len(decoded) - 1) / max(1, min(11, len(decoded) - 1))) for i in range(min(12, len(decoded)))})
    cell, cols = 256, 4
    rows = (len(pick) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell, rows * cell), (16, 16, 20))
    draw = ImageDraw.Draw(sheet)
    for slot, index in enumerate(pick):
        step, image = decoded[index]
        x, y = (slot % cols) * cell, (slot // cols) * cell
        sheet.paste(image.resize((cell, cell)), (x, y))
        draw.text((x + 6, y + 4), f"step {step}", fill=(255, 255, 0))
    sheet_path = directory / f"{label}_sheet.png"
    sheet.save(sheet_path)
    report["sheet"] = str(sheet_path)
    return report


# -------------------------------------------------------------------------------- telemetry
async def collect(ws_url: str, events: list, ready: asyncio.Event, stop: asyncio.Event) -> None:
    """Append every JSON telemetry event (stamped with arrival time) until `stop`; reconnect on drops."""
    from websockets.asyncio.client import connect
    attempt = 0
    while not stop.is_set() and attempt < 20:
        try:
            async with connect(ws_url, max_size=None, ping_interval=20, open_timeout=10) as ws:
                ready.set()
                attempt = 0
                while not stop.is_set():
                    try:
                        msg = await asyncio.wait_for(ws.recv(), timeout=0.5)
                    except asyncio.TimeoutError:
                        continue
                    now = time.time()
                    if isinstance(msg, bytes):
                        events.append({"event": "latent_frame_bytes", "bytes": len(msg), "data": msg, "_t": now})
                        continue
                    evt = json.loads(msg)
                    evt["_t"] = now
                    events.append(evt)
        except Exception as exc:                                    # noqa: BLE001 - reconnect on any socket drop
            attempt += 1
            events.append({"event": "driver_ws_error", "error": f"{type(exc).__name__}: {exc}", "_t": time.time()})
            await asyncio.sleep(min(2.0 * attempt, 10.0))


def adapter_counters() -> dict:
    """Adapter-wide GPU memory in MiB, every process on the card, straight from the Windows counters ({} off Windows).
    Informational: it includes the desktop's own buffers, so it is not what the 0.0 MB law is judged on."""
    if os.name != "nt":
        return {}
    script = ("$d=(Get-Counter '\\GPU Adapter Memory(*)\\Dedicated Usage').CounterSamples | Measure-Object CookedValue -Sum;"
              "$s=(Get-Counter '\\GPU Adapter Memory(*)\\Shared Usage').CounterSamples | Measure-Object CookedValue -Sum;"
              "'{0} {1}' -f [double]$d.Sum,[double]$s.Sum")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", script], capture_output=True, text=True, timeout=30)
        dedicated, shared = (float(t) for t in out.stdout.split()[:2])
        return {"dedicated_mb": round(dedicated / 1048576, 1), "shared_mb": round(shared / 1048576, 1)}
    except Exception as exc:                                    # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}"}


def core_counters() -> dict:
    """The zethus-core.exe process's own WDDM figures (pid, dedicated_mb, shared_mb, MiB) from the Windows
    per-instance GPU counters ({} off Windows or while no core is running). Z-143: a hybrid job's heaviest
    allocations sit in that process, so the receipt carries its footprint beside the engine's own."""
    if os.name != "nt":
        return {}
    try:
        task = subprocess.run(["tasklist", "/FI", "IMAGENAME eq zethus-core.exe", "/FO", "CSV", "/NH"],
                              capture_output=True, text=True, timeout=10)
        pid = None
        for line in task.stdout.splitlines():
            fields = [f.strip('"') for f in line.split('","')]
            if len(fields) >= 2 and fields[0].lower() == "zethus-core.exe":
                pid = int(fields[1])
                break
        if pid is None:
            return {}
        pid_tag = "pid_" + str(pid) + "_*"
        script = ("$d=(Get-Counter '\\GPU Process Memory(*)\\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples |"
                  f" Where-Object {{ $_.InstanceName -like '{pid_tag}' }} | Measure-Object CookedValue -Sum;"
                  "$s=(Get-Counter '\\GPU Process Memory(*)\\Shared Usage' -ErrorAction SilentlyContinue).CounterSamples |"
                  f" Where-Object {{ $_.InstanceName -like '{pid_tag}' }} | Measure-Object CookedValue -Sum;"
                  "'{0} {1}' -f [double]($d.Sum + 0),[double]($s.Sum + 0)")
        out = subprocess.run(["powershell", "-NoProfile", "-Command", script], capture_output=True, text=True, timeout=30)
        dedicated, shared = (float(t) for t in out.stdout.split()[:2])
        return {"pid": pid, "dedicated_mb": round(dedicated / 1048576, 1), "shared_mb": round(shared / 1048576, 1)}
    except Exception as exc:                                    # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}"}


def summarise_vram(events: list, job_id: str) -> dict:
    ded, shr, proc, system, pinned, rest, allowed = [], [], [], [], [], [], []
    timeline, phases, last_raw, t0 = [], [], None, None
    spill_event = None                                  # Z-364: the event the spill peak came from
    worker_spill = None                                 # Z-364: the largest spill on an event with no child figure
    child_single = None                                 # Z-409: the cold-encode child's highest SINGLE judged reading
    child_breach = None                                 # Z-409: the figures of a breach the child ended the job on, as the vram event carried them
    for e in events:
        if e.get("job_id") != job_id:
            continue
        t0 = e["_t"] if t0 is None else t0
        if e.get("event") == "step_progress":                        # name each phase where it starts
            label = [e.get("status"), e.get("phase")]
            if not phases or phases[-1][1:] != label:
                phases.append([round(e["_t"] - t0, 1), *label])
        if "vram_dedicated_mb" in e:
            ded.append(float(e["vram_dedicated_mb"]))
            shr.append(float(e.get("vram_shared_mb") or 0.0))
            held = (e.get("vram_pinned_registered_mb") or 0.0) + (e.get("vram_pinned_allocator_mb") or 0.0)
            if "vram_shared_process_mb" in e:
                proc.append(float(e["vram_shared_process_mb"]))
                raw = round(proc[-1], 1)
                pinned.append(held)
                rest.append(raw - held)                              # shared memory that no pinned host allocation accounts for
                if last_raw is None or abs(raw - last_raw) >= 8.0:   # keep the moments the raw figure moves
                    timeline.append([round(e["_t"] - t0, 1), round(ded[-1], 1), round(shr[-1], 1), raw, round(held, 1),
                                     round(raw - held, 1)])
                    last_raw = raw
            if "vram_shared_system_mb" in e:
                system.append(float(e["vram_shared_system_mb"]))
            if e.get("vram_shared_allowance_mb") is not None:
                allowed.append(float(e["vram_shared_allowance_mb"]))
            # Z-364: the event the peak came from, and whose figure it is. The fold (Z-343) can raise vram_shared_mb with
            # a child's RAW reading, so the peak cannot judge on its own; keep the event, the worker's own figure (from
            # the events with no child field) and any folded figure with its source, so the row can say whose it is.
            spill = float(e.get("vram_shared_mb") or 0.0)
            # Z-409: on a tie the event that carries the child's figures wins over one that does not, so a child's 0.0 judged
            # peak (with its single peak beside it) is not hidden behind an earlier worker event at 0.0
            _child_tie = (spill_event is not None and spill == float(spill_event.get("vram_shared_mb") or 0.0)
                          and "child_spill_judged_mb" in e and "child_spill_judged_mb" not in spill_event)
            if spill_event is None or spill > float(spill_event.get("vram_shared_mb") or 0.0) or _child_tie:
                spill_event = {"t_s": round(e["_t"] - t0, 1), "vram_shared_mb": spill,
                               "vram_shared_process_mb": e.get("vram_shared_process_mb"),
                               "vram_pinned_registered_mb": e.get("vram_pinned_registered_mb"),
                               "vram_pinned_allocator_mb": e.get("vram_pinned_allocator_mb"),
                               "vram_shared_allowance_mb": e.get("vram_shared_allowance_mb")}
                for key in ("child_spill_mb", "child_spill_judged_mb", "child_peak_single_judged_mb", "child_spill_samples",
                            "child_spill_source", "child_spill_breach", "child_spill_pinned_registered_mb",
                            "child_spill_pinned_allocator_mb", "child_spill_floor_mb", "child_spill_previous_judged_mb"):
                    if key in e:
                        spill_event[key] = e[key]
            if e.get("child_spill_breach"):
                # Z-409 clause 3: a breach's figures are kept whole beside the peak, so a later event with a larger figure cannot replace them
                child_breach = {"raw_mb": e.get("child_spill_mb"), "judged_mb": e.get("child_spill_judged_mb"),
                                "pinned_registered_mb": e.get("child_spill_pinned_registered_mb"),
                                "pinned_allocator_mb": e.get("child_spill_pinned_allocator_mb"),
                                "floor_mb": e.get("child_spill_floor_mb"), "previous_judged_mb": e.get("child_spill_previous_judged_mb")}
            if e.get("child_peak_single_judged_mb") is not None:
                child_single = max(child_single or 0.0, float(e["child_peak_single_judged_mb"]))     # Z-409: never absent from the receipt
            if not any(k in e for k in ("child_spill_mb", "child_spill_judged_mb")):
                if worker_spill is None or spill > worker_spill:
                    worker_spill = spill
    return {"samples": len(ded), "peak_dedicated_mb": max(ded) if ded else None,
            "peak_shared_allowance_mb": max(allowed) if allowed else None,
            "peak_shared_spill_mb": max(shr) if shr else None,
            "worker_peak_shared_spill_mb": worker_spill,          # Z-364: the worker's own, fold excluded
            "spill_event": spill_event,                           # Z-364: the event the peak came from, with its child fields
            "child_peak_single_judged_mb": child_single,          # Z-409: beside the sustained figure the guard judges; None = no child figure
            "child_breach": child_breach,                        # Z-409: raw, both pinned figures, floor, judged and previous judged of a breach; None = no breach
            "peak_shared_process_mb": max(proc) if proc else None,
            "peak_shared_system_mb": max(system) if system else None,
            "peak_pinned_held_mb": max(pinned) if pinned else None, "peak_shared_unaccounted_mb": max(rest) if rest else None,
            # [seconds since the job's first event, adapter dedicated MB, spill MB, the engine process's raw shared MB, pinned host memory
            # held (memory-manager locks + the framework's pinned allocator), raw minus held], one row each time the raw figure moves by
            # 8 MB or more; and where each progress phase began
            "shared_timeline": timeline[:200], "phases": phases}


def event_timeline(events: list, job_id: str, t_dispatch: float) -> list[dict]:
    """Z-200: where each kind of event the job produced sits on the client's clock, seconds after the POST.

    One row per distinct (event, status, phase): the first and last offset and how many arrived, ordered by first
    appearance. The worker's own ``dispatch_ms`` (gateway-to-worker queue time) rides on the ``job_started`` row, since
    no other receipt field keeps it, and so do the worker's ``attention_resolved``, ``memory_profile`` and ``settings_applied`` stamps (Z-434). This is what lets a receipt split its own end to end without a second run."""
    rows: dict[tuple, dict] = {}
    for e in events:
        stamp = e.get("_t")
        if e.get("job_id") != job_id or not isinstance(stamp, (int, float)) or isinstance(stamp, bool):
            continue
        key = (e.get("event"), e.get("status"), e.get("phase"))
        offset = round(e["_t"] - t_dispatch, 3)
        row = rows.get(key)
        if row is None:
            row = rows[key] = {"event": key[0], "status": key[1], "phase": key[2], "first_s": offset, "last_s": offset, "n": 0}
        row["last_s"] = offset
        row["n"] += 1
        if e.get("event") == "job_completed" and isinstance(e.get("result"), dict):
            # Z-426: the attention the finished job reports (core, wire, engine or manifest) and where the word came from, on the row of the
            # terminal event, so a receipt's timeline answers "what ran" without the result block or the gateway console
            for field in ("attention_resolved", "attention_source"):
                if e["result"].get(field) not in (None, "", {}):
                    row[field] = e["result"][field]
        if e.get("event") == "job_started":
            if isinstance(e.get("dispatch_ms"), (int, float)):
                row["dispatch_ms"] = e["dispatch_ms"]
            # Z-434: what the worker stamped on the job's first event (worker.py line 1219, Z-132; Worker.emit adds memory_profile to every
            # event). The proof judges read these so a legacy receipt can say which attention and profile ran without the gateway console.
            for field in ("attention_resolved", "attention_source", "memory_profile", "settings_applied"):
                if e.get(field) not in (None, "", {}):
                    row[field] = e[field]
    ordered = sorted(rows.values(), key=lambda r: (r["first_s"], str(r["event"])))
    return [{k: v for k, v in r.items() if v is not None} for r in ordered]


# What a finished job's result hands up to the top of its receipt, beside the result block that already holds all of it.
# Z-371: ``decode_tiling`` is the core's own account of how the video decode was cut (axis, tile size, overlap, tile count; Cursor's
# b2b8d223, native/core/src/ipc_engine.cpp), copied as the core wrote it. A result WITHOUT the key (an older core, a legacy job, the
# hybrid path whose decode is the gateway's) leaves the receipt WITHOUT it, so a judge reads "no reading" and never mistakes the gap for
# "one piece"; a key that is present with a null value is copied as null. The Python side assumes no key inside it.
# The still pipeline's stage record (stage_kernels, stage_work: dit2d_receipt.cpp) rides up the same way, so the judge of a receipt
# reads the denoise's executed evidence in one place.
CARRIED_RESULT_KEYS = ("execution_mode", "component_routes", "kernel_ids", "phases", "latents", "staged_text", "decode_tiling",
                       "stage_kernels", "stage_work")


def carry_result_fields(receipt: dict, result: dict) -> dict:
    """Copy CARRIED_RESULT_KEYS from the job's terminal result to the receipt's top level, never over a key the receipt already has."""
    for k in CARRIED_RESULT_KEYS:
        if k in result and k not in receipt:
            receipt[k] = result[k]
    return receipt


def host_ram() -> dict:
    """The machine's physical memory right now (Z-195: a cold bank refill is a number, not an inference).

    Read with cpu_load's zero-dependency rule: ``GlobalMemoryStatusEx`` on Windows, psutil elsewhere.
    ``available_mb`` is what can be handed out without paging - on Windows it includes the standby file
    cache, the part a cold weight refill must re-read from disk when the encoder's run has displaced it.
    A machine that cannot be read says so instead of inventing a number."""
    try:
        if os.name == "nt":
            import ctypes

            class _MemoryStatus(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

            status = _MemoryStatus()
            status.dwLength = ctypes.sizeof(_MemoryStatus)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                raise OSError("GlobalMemoryStatusEx returned no reading")
            return {"total_mb": round(status.ullTotalPhys / 1048576.0, 1),
                    "available_mb": round(status.ullAvailPhys / 1048576.0, 1),
                    "used_pct": int(status.dwMemoryLoad),
                    "source": "GlobalMemoryStatusEx (available includes the standby file cache)"}
        import psutil

        vm = psutil.virtual_memory()
        return {"total_mb": round(vm.total / 1048576.0, 1), "available_mb": round(vm.available / 1048576.0, 1),
                "used_pct": int(vm.percent), "source": "psutil.virtual_memory (available includes the standby file cache)"}
    except Exception as exc:                                          # noqa: BLE001 - an unstamped condition, never a failed job
        return {"error": f"{type(exc).__name__}: {exc}"}


CPU_BASELINE_S = 3.0        # Z-200: the machine is watched this long before the POST, so the load before the job is on the receipt


def gateway_ready(health, accept_released_worker: bool = False) -> str | None:
    """Z-661: how the readiness wait reads one health payload: ``"ok"``, ``"released_worker"`` or ``None`` (keep waiting).

    The gateway reports ``degraded`` whenever no worker process is alive (``backend/app/main.py``: ``"ok" if state.worker_alive() else
    "degraded"``). That is the designed reading after the Studio's Unload click (Z-649): the click releases the worker, and the next
    generate respawns one itself (``ensure_worker``). A runner that waits for ``ok`` before it posts that generate can therefore never
    start a job after a click. ``accept_released_worker`` (the opt-in ``--accept-released-worker``, default off) lets the wait take that one
    reading and no other: ``degraded`` with no job active and the native core connected. Everything else, and everything without the
    flag, is judged exactly as before: ``ok`` with a known GPU. The GPU clause is the one clause both readings share (a gateway whose
    worker never started reports ``unknown`` and is not ready either way)."""
    if not isinstance(health, dict) or health.get("gpu") in (None, "unknown"):
        return None
    status = health.get("status")
    if status == "ok":
        return "ok"
    if accept_released_worker and status == "degraded" and not health.get("active_job_id"):
        native = health.get("native_core")
        if isinstance(native, dict) and native.get("connected") is True:
            return "released_worker"
    return None


# -------------------------------------------------------------------------------- the run
async def run(args) -> int:
    base = args.base.rstrip("/")
    ws_url = base.replace("http://", "ws://").replace("https://", "wss://") + "/ws/live"

    # ---- Z-200: the machine's CPU load is a measurement condition (msg-031). A stamp that cannot be taken says why
    # on the receipt; it never fails the run it describes.
    sampler, cpu_stamp = None, None
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from cpu_load import CpuLoadSampler
        sampler = CpuLoadSampler().start()
    except Exception as exc:                                              # noqa: BLE001
        cpu_stamp = {"schema": "zethus.cpu_load/1", "error": f"the sampler did not start: {type(exc).__name__}: {exc}"}

    # ---- readiness + Rule 1 pre-flight
    deadline = time.time() + args.wait_ready
    accept_released = bool(getattr(args, "accept_released_worker", False))      # Z-661: absent on an args object built before the flag existed = off
    health, ready_how = None, None
    while time.time() < deadline:
        try:
            health = get_json(f"{base}/api/v1/system/health")
            ready_how = gateway_ready(health, accept_released)
            if ready_how:
                break
        except Exception:
            pass
        await asyncio.sleep(2.0)
    else:
        print(f"[FAIL] gateway at {base} not ready after {args.wait_ready:.0f}s (last health: {health})")
        return 3
    if health.get("active_job_id"):
        print(f"[FAIL] Rule 1: gateway reports an active job ({health['active_job_id']}); refusing to dispatch")
        return 3
    readiness = None
    if accept_released:                       # Z-661: only a run that asked for the flag carries the record; every other receipt is as it was
        native = health.get("native_core")
        readiness = {"flag": "--accept-released-worker", "accepted_as": ready_how, "health_status": health.get("status"),
                     "active_job_id": health.get("active_job_id"),
                     "native_core_connected": native.get("connected") if isinstance(native, dict) else None}
        if ready_how == "released_worker":
            print("[ready] the gateway reads 'degraded' (no live worker) and --accept-released-worker takes it: no active job, native core connected; "
                  "the generate respawns the worker")
    cap = float(health["limits"]["vram_dedicated_cap_mb"])
    shared_limit = float(health["limits"]["vram_shared_limit_mb"])
    baseline = adapter_counters()
    print(f"[ready] {health['gpu']} | torch {health.get('torch')} | hip {health.get('rocm_hip')} | cap {cap:.0f} MB | "
          f"adapter baseline (all processes): dedicated {baseline.get('dedicated_mb')} MB, shared {baseline.get('shared_mb')} MB")

    payload = {"model_id": args.model, "prompt": args.prompt, "negative_prompt": args.negative,
               "steps": args.steps, "resolution": args.resolution, "seed": args.seed, "format": args.format}
    if args.frames:
        payload["frames"] = args.frames
    if args.cfg is not None:
        payload["cfg"] = args.cfg
    payload["camera_motion"] = args.camera_motion             # Z-665: the Director's move on every run, static unless named, as the Studio sends it
    payload.update(denoise_payload_fields(args.denoising_strength))
    payload.update(step_cache_payload_fields(args.step_cache, args.step_cache_strength))
    if args.rgba:
        payload["rgba"] = True
    if args.prompt_enhancer:
        payload["prompt_enhancer"] = args.prompt_enhancer
    if args.preset:                                           # Z-247: the word the Studio's Mode row sends; the gateway expands it server-side
        payload["preset"] = args.preset
    if args.lora:                                             # the studio's adapter drawer sends the same list: [{id, weight}]
        payload["loras"] = [dict(entry) for entry in args.lora]
    # what the receipt and the console show of the request: the pictures are named, never embedded
    shown = dict(payload)
    _image_fields, _image_shown, _conditioning_inputs = image_payload_fields(args.image, args.image_end)
    if _image_fields:
        payload.update(_image_fields)
        shown = {**payload, **_image_shown}
    _guide_fields, _guide_shown, _guide_inputs = guide_payload_fields(args.guide_frame, args.guide_mode, args.continue_video or "")
    if _guide_fields:                                         # Z-665: control frames, their mode and the start video; named in `shown`, never embedded
        payload.update(_guide_fields)
        shown = {**shown, **_guide_shown}
        _conditioning_inputs = {**_conditioning_inputs, **_guide_inputs}
    _ref_fields, _ref_shown, _ref_inputs = reference_payload_fields(args.image_ref, args.image_ref_size)
    if _ref_fields:                                           # Z-668: FastH3's reference pictures and their size; named in `shown`, never embedded
        payload.update(_ref_fields)
        shown = {**shown, **_ref_shown}
        _conditioning_inputs = {**_conditioning_inputs, **_ref_inputs}
    if args.base_image:                                       # an inpaint: the same two fields the mask editor's Apply sends
        pair = {"base_image_url": Path(args.base_image), "mask_png": Path(args.mask_image)}
        for field, file in pair.items():
            payload[field] = picture_data_url(file)
            raw = file.read_bytes()
            shown = {**shown, field: f"<{file.name}: {len(raw)} bytes, sha256 {hashlib.sha256(raw).hexdigest()[:12]}>"}
    tag = args.tag or re.sub(r"[^A-Za-z0-9._-]+", "_", f"{args.model}_{args.resolution}_{args.frames or 'auto'}f")
    if args.lora and not args.tag:
        tag += f"_lora{len(args.lora)}"                       # a stacked run never overwrites the receipt of the plain one

    events: list = []
    ready, stop = asyncio.Event(), asyncio.Event()
    collector = asyncio.create_task(collect(ws_url, events, ready, stop))
    try:
        await asyncio.wait_for(ready.wait(), timeout=15)
    except asyncio.TimeoutError:
        print("[FAIL] telemetry socket did not open")
        stop.set()
        return 3

    if sampler is not None:
        pause = CPU_BASELINE_S - sampler.elapsed()
        if pause > 0:
            await asyncio.sleep(pause)                    # the load before the job is the neighbours' load; t_dispatch is stamped after
        sampler.mark("during_job")
    ram_before = host_ram()
    t_dispatch = time.time()
    status, _h, body = http("POST", f"{base}/api/v1/generate", payload)
    if status != 200:
        print(f"[FAIL] dispatch rejected: HTTP {status} {body[:300]!r}")
        stop.set()
        if args.lora or args.image_end or _ref_fields or _guide_fields or accept_released or args.denoising_strength is not None or args.step_cache is not None or args.step_cache_strength is not None:   # a refused adapter request, end frame, Denoise value, step cache or post-click dispatch (Z-661) is a result: a receipt with the reason
            if sampler is not None:
                try:
                    cpu_stamp = sampler.stop()
                except Exception as exc:                      # noqa: BLE001
                    cpu_stamp = {"schema": "zethus.cpu_load/1", "error": f"the sampler failed: {type(exc).__name__}: {exc}"}
            refused = rejection_receipt(base, health, shown, status, body, cpu_stamp)
            if _conditioning_inputs:
                refused["conditioning_inputs"] = _conditioning_inputs
            if readiness:
                refused["readiness"] = readiness
            receipts_dir = OUTPUTS / "receipts"
            receipts_dir.mkdir(parents=True, exist_ok=True)
            path = receipts_dir / f"{datetime.now():%Y%m%d-%H%M%S}_{tag}_rejected.json"
            path.write_text(json.dumps(refused, indent=2, default=str), encoding="utf-8")
            print(f"  receipt: {path}")
            print("[VERDICT: FAIL]")
        return 3
    job_id = json.loads(body)["job_id"]
    print(f"[dispatch] job {job_id}: {shown}")

    # ---- follow the job
    terminal = None
    terminal_at = 0.0
    last_print, seen_steps, last_label = 0.0, 0, None
    cancel = {"at": None, "http": None, "body": None, "trigger": None}
    cancel_task: asyncio.Task | None = None
    wrong_engine: str | None = None
    core_samples: list[dict] = []          # Z-143: zethus-core.exe's own WDDM footprint, sampled beside the job
    cancel_status, _, cancel_step = args.cancel_at.partition(":")

    async def send_cancel_request(delay_ms: float = 0.0, reason: str = "") -> None:
        """Send cancel POST to gateway after optional delay_ms (Z-481)."""
        delay_s = max(0.0, float(delay_ms or 0.0) / 1000.0)
        if delay_s > 0:
            await asyncio.sleep(delay_s)
        cancel["at"] = time.time()
        try:
            cancel["http"], _h, raw = await asyncio.to_thread(http, "POST", f"{base}/api/v1/cancel", {"job_id": job_id})
            cancel["body"] = raw.decode("utf-8", "replace")[:300]
        except Exception as exc:
            cancel["http"], cancel["body"] = 500, str(exc)[:300]
        print(f"  [cancel] sent at t+{cancel['at'] - t_dispatch:.1f}s on {cancel.get('trigger')}"
              + (f" ({reason})" if reason else "") + f": HTTP {cancel['http']} {cancel['body']}")

    async def poll_hub() -> dict:
        """One hub poll, off the loop. Its two calls are blocking round trips (tasklist + two Get-Counter queries ~2.5 s;
        the hub GET up to 5 s): the pre-fix loop awaited them in sequence and an iteration could not reach its cancel-hit
        check for up to ~7.5 s, so a phase shorter than that was skipped and the request left late (Z-325). As a task, the
        loop keeps iterating every 0.5 s and picks the result up when it lands."""
        out: dict = {"core": {}, "record": None}
        try:
            out["core"] = await asyncio.to_thread(core_counters)
        except Exception:                                         # noqa: BLE001 - a poll that fails is a poll with nothing in it
            pass
        try:
            out["record"] = await asyncio.to_thread(get_json, f"{base}/api/v1/jobs/{job_id}", timeout=5)
        except Exception:                                         # noqa: BLE001
            pass
        return out

    poll_task: asyncio.Task | None = None
    try:
        from .gpu_yield import yield_paused_seconds
    except Exception:
        try:
            from tools.ops.gpu_yield import yield_paused_seconds
        except Exception:
            yield_paused_seconds = lambda: 0.0
    p0 = yield_paused_seconds()
    while (time.time() - t_dispatch) - max(0.0, yield_paused_seconds() - p0) < args.timeout:
        await asyncio.sleep(0.5)
        mine = [e for e in events if e.get("job_id") == job_id]
        latest = next((e for e in reversed(mine) if e["event"] in TERMINAL), None)
        if latest is not None and latest.get("_t") != (terminal or {}).get("_t"):
            # Z-139: a native route can carry more than one terminal event (the core relays its own
            # result, then the worker emits the merged one). Keep the LAST - that is the gateway's
            # merged payload - and stop once the job is released, or a short grace after the terminal.
            terminal, terminal_at = latest, time.time()
        steps = [e for e in mine if e["event"] == "step_progress"]
        for e in steps[seen_steps:]:
            label = (e.get("status"), e.get("phase"))
            if label != last_label:                       # name each phase once, where it starts
                print(f"  -- {label[0]}: {label[1]}")
                last_label = label
            print(f"  step {e.get('step')}/{e.get('total_steps')}  {e.get('step_time_s')} s  "
                  f"vram {e.get('vram_dedicated_mb')} MB  shared {e.get('vram_shared_mb')} MB")
        seen_steps = len(steps)

        # Z-481: early wrong-engine detection on first progress event, abort within 10 s
        if steps and wrong_engine is None and args.expect_engine:
            first_status = steps[0].get("status") or steps[0].get("phase")
            mismatch = check_engine_status_mismatch(args.expect_engine, first_status)
            if mismatch:
                wrong_engine = mismatch
                print(f"  [expect-engine mismatch] {wrong_engine}; aborting job {job_id}")
                if cancel["at"] is None and cancel_task is None:
                    cancel["trigger"] = {k: steps[0].get(k) for k in ("status", "step", "total_steps", "phase")}
                    cancel_task = asyncio.create_task(send_cancel_request(delay_ms=0.0, reason=wrong_engine))

        # Z-481: cancel on trigger event with optional delay
        if cancel_status and cancel["at"] is None and cancel_task is None:
            hit = next((e for e in steps if e.get("status") == cancel_status
                        and int(e.get("step") or 0) >= int(cancel_step or 1)), None)
            if hit:
                cancel["trigger"] = {k: hit.get(k) for k in ("status", "step", "total_steps", "phase")}
                delay = getattr(args, "cancel_delay_ms", 0.0) or 0.0
                cancel_task = asyncio.create_task(send_cancel_request(delay_ms=delay, reason="trigger hit"))
        if time.time() - last_print > 20:
            vr = [e for e in mine if "vram_dedicated_mb" in e]
            tail = f"vram {vr[-1]['vram_dedicated_mb']} MB shared {vr[-1].get('vram_shared_mb')} MB" if vr else "no vram sample yet"
            print(f"  [t+{time.time() - t_dispatch:5.0f}s] {len(mine)} events, {tail}")
            last_print = time.time()
        if any(e["event"] == "vram_violation" for e in mine):
            print("  [vram_violation] " + json.dumps([e for e in mine if e["event"] == "vram_violation"][-1]))
        # Z-256: a cancel in flight is listened to, not polled. From the request until a terminal event is in (or CANCEL_QUIET_S passes, in
        # case the socket dropped) neither the PowerShell counters nor the hub are touched: they cost the machine seconds of a core and the
        # gateway a round trip in the middle of the unwind this run is there to time.
        held_back = (cancel["at"] is not None and terminal is None and time.time() - cancel["at"] < CANCEL_QUIET_S)
        if held_back and int(time.time() - t_dispatch) % 5 == 0:
            cancel["ticks_held_back"] = cancel.get("ticks_held_back", 0) + 1
        if int(time.time() - t_dispatch) % 5 == 0 and not held_back and poll_task is None:
            # Z-325: spawn only - the poll's two blocking calls never hold this iteration. One in flight at a time.
            poll_task = asyncio.create_task(poll_hub())
        polled: dict | None = None
        if poll_task is not None:
            if _INLINE_POLL:
                # the mutant arm: the pre-fix inline await, which is exactly what the probe's slow-counter case must red.
                polled, poll_task = await poll_task, None
            elif poll_task.done():
                polled, poll_task = poll_task.result(), None
        if polled is not None:
            core = polled.get("core") or {}
            if core.get("pid"):
                core_samples.append({"t": round(time.time() - t_dispatch, 1), **core})
            rec = polled.get("record") or {}
            if rec.get("status") in ("completed", "failed", "cancelled", "rejected") and terminal is None:
                terminal = {"event": {"completed": "job_completed", "failed": "job_failed",
                                      "cancelled": "job_cancelled", "rejected": "job_rejected"}[rec["status"]],
                            "job_id": job_id, "result": rec.get("result"), "error": rec.get("error"), "_t": time.time()}
                terminal_at = time.time()

        # Z-481: abort within 10 s on wrong engine
        if wrong_engine and cancel["at"] is not None:
            if time.time() - cancel["at"] >= 10.0 or terminal is not None:
                print(f"  [expect-engine] abort completed (terminal: {terminal is not None}, elapsed: {time.time() - cancel['at']:.1f}s)")
                break

        if terminal is not None and (any(e["event"] == "job_released" for e in mine)
                                     or time.time() - terminal_at > 3.0):
            break
    t_end = time.time()
    if cancel_task is not None and not cancel_task.done():
        try:
            await asyncio.wait_for(cancel_task, timeout=2.0)
        except Exception:
            cancel_task.cancel()
    if poll_task is not None and not poll_task.done():            # Z-325: nothing outlives the follow loop
        poll_task.cancel()
    if sampler is not None:
        sampler.mark("after_job")
    await asyncio.sleep(2.5)                                         # let job_released + trailing vram land
    stop.set()
    await collector
    if sampler is not None:
        try:
            cpu_stamp = sampler.stop()
        except Exception as exc:                                      # noqa: BLE001
            cpu_stamp = {"schema": "zethus.cpu_load/1", "error": f"the sampler failed: {type(exc).__name__}: {exc}"}
    ram_after = host_ram()

    mine = [e for e in events if e.get("job_id") == job_id]
    vram = summarise_vram(events, job_id)
    post = adapter_counters()
    core_vram = None
    if core_samples:
        core_vram = {"pid": core_samples[0].get("pid"), "samples": len(core_samples),
                     "peak_dedicated_mb": max(s.get("dedicated_mb") or 0.0 for s in core_samples),
                     "peak_shared_mb": max(s.get("shared_mb") or 0.0 for s in core_samples),
                     "timeline": [{"t": s["t"], "dedicated_mb": s.get("dedicated_mb"),
                                   "shared_mb": s.get("shared_mb")} for s in core_samples],
                     "note": "the zethus-core.exe process's own OS WDDM counters, sampled every 5 s beside the job "
                             "(Z-143); empty on legacy runs, where no core is live"}
    previews = None
    if args.save_previews:
        wanted = zlib.crc32(job_id.encode()) & 0xFFFFFFFF
        packets = [e["data"] for e in events if e["event"] == "latent_frame_bytes" and len(e["data"]) > 8
                   and struct.unpack("<I", e["data"][:4])[0] == wanted]
        previews = save_previews(packets, OUTPUTS / "receipts" / "previews" / tag, tag)
    started = next((e for e in mine if e["event"] == "job_started"), None)
    steps = [e for e in mine if e["event"] == "step_progress"]
    # Z-263, additive by the msg-129 review: step_progress fires in EVERY phase, so the timing
    # figures below measure the span from the first event of any phase to the last. That is what
    # the old names have always meant and what several readers depend on (soak's
    # timeline_denoise_ms zips raw_step_times_ms against the timeline's step_progress counts, and
    # the cell/bank/adapter/preset checks read step_times_s) - so NOTHING old changes. The
    # phase-true figures are added under new names only, and a reader moves by choice.
    denoise_steps = [e for e in steps if str(e.get("status") or "").lower() in ("denoising", "denoise")]
    raw_denoise_ms = [round(e["step_time_raw_s"] * 1000.0, 1) for e in denoise_steps
                      if e.get("step_time_raw_s") is not None]
    # Z-183 (P0-3): the raw per-step deltas (the smoothed step_time_s stays beside them);
    # the steady state is the raw plateau, not a mean of means
    raw_ms = [round(e["step_time_raw_s"] * 1000.0, 1) for e in steps
              if e.get("step_time_raw_s") is not None]
    receipt: dict = {
        "receipt": "zethus.generation-proof/v1",
        "created": datetime.now().isoformat(timespec="seconds"),
        "base": base, "gpu": health.get("gpu"), "torch": health.get("torch"), "rocm_hip": health.get("rocm_hip"),
        "request": shown, "job_id": job_id,
        **({"conditioning_inputs": _conditioning_inputs} if _conditioning_inputs else {}),
        **({"readiness": readiness} if readiness else {}),
        "outcome": terminal["event"] if terminal else "timeout",
        "error": (terminal or {}).get("error"),
        "timing": {
            "end_to_end_s": round(t_end - t_dispatch, 2),
            "dispatch_to_started_s": round(started["_t"] - t_dispatch, 2) if started else None,
            # --- unchanged, and pinned by readers: these measure first-event-of-any-phase -> last ---
            "first_step_after_dispatch_s": round(steps[0]["_t"] - t_dispatch, 2) if steps else None,
            "denoise_span_s": round(steps[-1]["_t"] - steps[0]["_t"], 2) if len(steps) > 1 else None,
            "step_times_s": [e.get("step_time_s") for e in steps],
            "raw_step_times_ms": raw_ms,
            "steady_step_ms": steady_step_ms(raw_ms),
            "first_step_ms": raw_ms[0] if raw_ms else None,
            # --- Z-263: phase-true, new names only (a reader moves to these by choice) ---
            "first_denoise_step_after_dispatch_s": round(denoise_steps[0]["_t"] - t_dispatch, 2) if denoise_steps else None,
            "denoise_steps_span_s": round(denoise_steps[-1]["_t"] - denoise_steps[0]["_t"], 2) if len(denoise_steps) > 1 else None,
            "denoise_step_times_s": [e.get("step_time_s") for e in denoise_steps],
            "raw_denoise_step_times_ms": raw_denoise_ms,
            "denoise_steady_step_ms": steady_step_ms(raw_denoise_ms),
            "denoise_steps": len(denoise_steps),
            # counted by step number, with a time: the denoise-status events above include the phase's announcement
            "denoise_steps_timed": timed_denoise_steps(steps),
            "step_progress_events": len(steps),
            "step_progress_phases": sorted({str(e.get("status") or e.get("phase") or "?") for e in steps}),
            "worker_wall_s": (terminal or {}).get("wall_s"),
        },
        "vram": {"cap_mb": cap, "shared_limit_mb": shared_limit,
                 "shared_accounting": health["limits"].get("vram_shared_accounting"),
                 "shared_floor_mb": health["limits"].get("vram_shared_floor_mb"),
                 "shared_allowance_mb": health["limits"].get("vram_shared_allowance_mb"), **vram,
                 # Z-183/P0-5: the runtime's own device view peaks from the terminal event
                 "vram_device_allocated_mb": (terminal or {}).get("vram_device_allocated_mb"),
                 "vram_device_reserved_mb": (terminal or {}).get("vram_device_reserved_mb"),
                 "adapter_before": baseline, "adapter_after": post,
                 # Z-336: the desktop's share of the card when the job started, named. It is the adapter-level total every
                 # process together - the per-process counters count other windows' surfaces twice - and it is what the OS
                 # budget a window allocates against is missing.
                 "desktop_mb": (baseline or {}).get("dedicated_mb"),
                 "note": "peak_shared_spill_mb = engine-process shared GPU memory beyond the pinned host memory it holds and the floor "
                         "(the 0.0 MB law; shared_allowance_mb is only the fixed fallback / override); "
                         "peak_shared_process_mb = the raw process figure; peak_shared_system_mb / adapter_* include every "
                         "other process on the card"},
        "event_counts": {},
        "core_vram": core_vram,
        # Z-200: the conditions the numbers above were taken under, and where each event landed on the client's clock
        "conditions": {"cpu_load": cpu_stamp,
                       "host_ram": {"before_dispatch": ram_before, "after_job": ram_after}},
        "timeline": event_timeline(events, job_id, t_dispatch),
    }
    for e in events:
        receipt["event_counts"][e["event"]] = receipt["event_counts"].get(e["event"], 0) + 1
    # Z-333: the guard's own record would otherwise be dropped here, which is why a receipt could not say whether a guard
    # was watching. UNARMED is a state, not an absence: it means no tick carried the field.
    receipt["core_guard"] = core_guard_block(events, job_id)

    checks: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append((name, bool(ok), detail))

    if args.cancel_at or wrong_engine:
        # Z-256: the lag is the telemetry socket's own stamp of the terminal event (cancel_landing), read from the events the collector
        # stamped on arrival; the follow loop's `terminal` record only says what the job ended as. A hub-poll stamp is used only when no
        # socket event exists, and the receipt says so.
        landed, lag_source, ws_terminals = cancel_landing(mine, terminal, cancel["at"])
        lag = round(landed - cancel["at"], 3) if landed is not None and cancel["at"] is not None else None
        receipt["cancel"] = {"requested": args.cancel_at or f"wrong_engine:{wrong_engine}",
                             "trigger": cancel["trigger"], "http": cancel["http"],
                             "response": cancel["body"], "seconds_to_terminal_event": lag,
                             "lag_source": lag_source, "terminal_events_seen": ws_terminals,
                             "quiet_window_s": CANCEL_QUIET_S, "poll_ticks_held_back": cancel.get("ticks_held_back", 0),
                             "delay_ms": getattr(args, "cancel_delay_ms", 0.0)}
        if args.cancel_at:
            check("cancel fired on the requested progress event", cancel["at"] is not None,
                  f"wanted {args.cancel_at} | fired on {cancel['trigger']}")
        if wrong_engine:
            check("wrong engine abort triggered", cancel["at"] is not None, wrong_engine)
        check("job ended as cancelled", terminal is not None and terminal["event"] == "job_cancelled", receipt["outcome"])
        check("cancel landed within 30 s", lag is not None and lag <= 30.0, f"{lag} s from the request to the terminal event")
        check("no clip was produced", not (((terminal or {}).get("result") or {}).get("output_file")),
              str(((terminal or {}).get("result") or {}).get("output_file")))
    else:
        check("job completed", terminal is not None and terminal["event"] == "job_completed",
              receipt["outcome"] if not terminal or terminal["event"] != "job_completed" else "")
    result = (terminal or {}).get("result") or {}
    receipt["result"] = result
    if result:
        carry_result_fields(receipt, result)
        if "timing" in result and isinstance(result["timing"], dict):
            for tk, tv in result["timing"].items():
                receipt["timing"][tk] = tv
    if "peak_shared_spill_mb" in vram:
        receipt["vram_shared_mb"] = vram["peak_shared_spill_mb"] or 0.0
    if receipt.get("cancel") and "seconds_to_terminal_event" in receipt["cancel"]:
        lag_s = receipt["cancel"]["seconds_to_terminal_event"]
        if lag_s is not None:
            receipt["cancel_latency_ms"] = round(lag_s * 1000.0, 1)
    check("vram sampled during the job", vram["samples"] > 0, f"{vram['samples']} samples")
    if vram["peak_dedicated_mb"] is not None:
        check(f"peak dedicated VRAM <= {cap:.0f} MB", vram["peak_dedicated_mb"] <= cap, f"peak {vram['peak_dedicated_mb']} MB")
        # Z-329's label (msg-150 s3(b)): this line judges the WORKER's process. The core's own judged figure - the cell judge's
        # formula, shared - the 80 MB contract bound - the 256 MiB floor - is printed beside it, so no reader can take a green
        # worker line for a statement about the core.
        _config = backend_config()
        core_shared = (receipt.get("core_vram") or {}).get("peak_shared_mb")
        core_excess = (max(0.0, core_shared - _config.VRAM_CORE_PINNED_BOUND_MB - _config.VRAM_SHARED_FLOOR_MB)
                       if isinstance(core_shared, (int, float)) else None)
        # Z-364: the row judges by source. The worker's own peak (events with no child field) above 0.0 is red; a folded
        # child figure is red only by its JUDGED value, and a raw-only child figure says so instead of condemning the clip.
        _worker_peak = vram.get("worker_peak_shared_spill_mb")
        _event = vram.get("spill_event") or {}
        _child_judged = _event.get("child_spill_judged_mb")
        _child_raw = _event.get("child_spill_mb")
        _whose = ("the worker's own" if _worker_peak is not None and (_worker_peak or 0.0) > 0.0
                  else "a folded child's judged figure" if _child_judged is not None and float(_child_judged) > 0.0
                  else "a folded child's RAW figure only - reporting, not judged" if _child_raw is not None
                  else "no source named")
        _spill_red = ((_worker_peak or 0.0) > shared_limit) or (_child_judged is not None and float(_child_judged) > 0.0)
        check("shared GPU memory spill == 0.0 MB", not _spill_red,
              f"the peak is {_whose} ({vram['peak_shared_spill_mb']} MB, worker's own peak {_worker_peak} MB, at t+{_event.get('t_s')} s); "
              f"the worker's raw is {vram['peak_shared_process_mb']} MB, "
              f"pinned held {vram['peak_pinned_held_mb']} MB, guard allowed up to {vram['peak_shared_allowance_mb']} MB; "
              f"accounting {health['limits'].get('vram_shared_accounting', 'n/a')}, "
              f"floor {health['limits'].get('vram_shared_floor_mb', 'n/a')} MB); "
              f"the core's judged figure is {core_excess} MB (core shared {core_shared} MB - {_config.VRAM_CORE_PINNED_BOUND_MB:.0f} - "
              f"{_config.VRAM_SHARED_FLOOR_MB:.0f}); the desktop held {vram.get('desktop_mb')} MB of the card at this job's start")
    # Z-402 (msg-212 s4): the core's own peak judged beside the worker's, from the same cap, on any run that
    # sampled the core. Legacy receipts (no core_vram block) get no line - core_peak_check returns None.
    _core_line = core_peak_check(receipt.get("core_vram"), cap)
    if _core_line is not None:
        check(*_core_line)
    check("no vram_violation event", not any(e["event"] == "vram_violation" for e in mine))

    if terminal and terminal["event"] == "job_completed":
        check("step_progress observed", len(steps) >= 1, f"{len(steps)} steps (requested {args.steps})")
        # Release gate (handoff 2026-12-20): counted by step number. The denoise-status events include the phase's announcement (a
        # marker at step 0 with no time), which alone used to satisfy this line and added one to every real receipt.
        _timed = timed_denoise_steps(steps)
        check("timed denoise steps observed (counted by step number: a phase announcement is not a step)",
              _timed >= 1,
              f"{_timed} timed denoise step(s) by number, of {len(denoise_steps)} denoise-status events and {len(steps)} step_progress events (requested {args.steps})")
        # the result says how many steps the core executed; the stream must have shown each of them timed
        _executed = _int_or_none(result.get("steps"))
        if _executed:
            check("timed denoise steps agree with the result's step count", _timed == _executed,
                  f"{_timed} timed by number, the result says {_executed}")
        video_url = result.get("video_url") or ""
        out_file = Path(result.get("output_file") or "")
        if not out_file.is_file() and video_url.startswith("/outputs/"):
            out_file = OUTPUTS / video_url[len("/outputs/"):]
        check("clip on disk", out_file.is_file() and out_file.stat().st_size > 0,
              f"{out_file} ({out_file.stat().st_size if out_file.is_file() else 0} bytes)")
        # A still is held to outputs/images and a clip to outputs/videos (Z-845: the convention, not one tree's root, because a
        # gateway run from a worktree serves that tree's outputs root). Reading the suffix first is the fix: the old videos-first
        # verdict failed every still the block below then validated as a good PNG.
        kind, under_root, where = output_location_verdict(out_file)
        check(f"{'still' if kind == 'still' else 'clip'} under outputs\\{'images' if kind == 'still' else 'videos'}",
              under_root and out_file.is_file(), where)
        still = kind == "still"
        if still and out_file.is_file():
            facts = probe_image(out_file)
            receipt["media"] = facts
            check("image decodes as a PNG", facts["format"] == "PNG", json.dumps(facts))
            check("image size matches the engine report",
                  (facts["width"], facts["height"]) == (result.get("width"), result.get("height")),
                  f"file {facts['width']}x{facts['height']} | engine {result.get('width')}x{result.get('height')} | requested {args.resolution}")
            tone_ok, tone_detail = tonal_content_verdict(facts)
            check("image has tonal content (not flat)", tone_ok, tone_detail)
            if args.rgba:
                proof = alpha_on_checker(out_file, OUTPUTS / "receipts" / "previews" / tag / f"{tag}_alpha_on_checker.png") \
                    if facts["mode"] == "RGBA" else None
                receipt["alpha_proof"] = proof
                check("RGBA: transparent background and an opaque subject",
                      facts["mode"] == "RGBA" and facts.get("transparent_fraction", 0.0) > 0.02 and facts.get("opaque_fraction", 0.0) > 0.02,
                      f"mode {facts['mode']} | transparent {facts.get('transparent_fraction')} | opaque {facts.get('opaque_fraction')} | on a checkerboard: {proof}")
            else:
                check("opaque RGB output when RGBA was not requested", facts["mode"] in ("RGB", "L"), f"mode {facts['mode']}")
            if args.base_image:
                for name, ok, detail in inpaint_checks(out_file, Path(args.base_image), Path(args.mask_image),
                                                       OUTPUTS / "receipts" / "previews" / tag / f"{tag}_inpaint.png"):
                    check(name, ok, detail)
                check("inpaint reported as applied", bool((result.get("features") or {}).get("inpaint_applied")),
                      json.dumps(result.get("features"))[:300])
        elif out_file.is_file():
            ffmpeg = find_ffmpeg()
            if ffmpeg:
                media = probe_media(ffmpeg, out_file)
                media["boxes"] = mp4_boxes(out_file) if out_file.suffix.lower() in (".mp4", ".mov", ".m4v") else []
                media["bytes"] = out_file.stat().st_size
                receipt["media"] = media
                video = media["video"] or {}
                check("video stream is h264/yuv420p" if args.format == "h264" else "video stream present",
                      bool(video) and (args.format != "h264" or (video.get("codec") == "h264" and video.get("pix_fmt") == "yuv420p")),
                      json.dumps(video))
                want_w, want_h = (int(x) for x in args.resolution.lower().split("x"))
                check("resolution matches the request (after family snapping)",
                      (video.get("width"), video.get("height")) == (result.get("width"), result.get("height")),
                      f"file {video.get('width')}x{video.get('height')} | engine {result.get('width')}x{result.get('height')} | "
                      f"requested {want_w}x{want_h}")
                check("decoded frame count == reported frames",
                      media["frames_decoded"] == result.get("frames"),
                      f"decoded {media['frames_decoded']} | reported {result.get('frames')} | requested {args.frames}")
                check("decode is clean", not media["decode_errors"], "; ".join(media["decode_errors"]))
                if args.expect_audio:
                    check("audio track muxed", media["audio"] is not None, json.dumps(media["audio"]))
                if media["boxes"]:
                    boxes = media["boxes"]
                    check("faststart (moov before mdat)", "moov" in boxes and "mdat" in boxes and boxes.index("moov") < boxes.index("mdat"),
                          " > ".join(boxes))
            else:
                check("ffmpeg available for the media probe", False, "ffmpeg not found")
        # HTTP: the clip is served by the gateway with Range support (the timeline scrubber's contract)
        if video_url:
            targets = [("gateway", base)] + [(f"via {v}", v.rstrip("/")) for v in args.via]
            receipt["http"] = {}
            for label, root in targets:
                url = root + video_url
                try:
                    st_full, hd_full, _ = http("GET", url, read=False)
                    st_rng, hd_rng, body_rng = http("GET", url, headers={"Range": "bytes=0-1023"})
                    size = out_file.stat().st_size
                    rng_ok = (st_rng == 206 and hd_rng.get("content-range", "").lower().startswith("bytes 0-")
                              and len(body_rng) == min(1024, size))
                    receipt["http"][label] = {"get": st_full, "accept_ranges": hd_full.get("accept-ranges"),
                                              "content_type": hd_full.get("content-type"),
                                              "range": st_rng, "content_range": hd_rng.get("content-range"),
                                              "range_body_bytes": len(body_rng)}
                    check(f"{label}: GET 200 + Range 206", st_full == 200 and rng_ok,
                          f"GET {st_full} | Range {st_rng} {hd_rng.get('content-range')} body {len(body_rng)}")
                except Exception as exc:                            # noqa: BLE001
                    check(f"{label}: GET 200 + Range 206", False, f"{type(exc).__name__}: {exc}")
    features = result.get("features") or {}
    if terminal and terminal["event"] == "job_completed":
        if args.rgba:
            check("RGBA reported as applied", bool(features.get("rgba_applied")), json.dumps(features)[:300])
        if args.prompt_enhancer:
            used = features.get("prompt_used") or ""
            check("Prompt+ reported as applied with a rewritten prompt",
                  bool(features.get("prompt_enhancer_applied")) and bool(used) and used.strip() != args.prompt.strip(),
                  f"applied {features.get('prompt_enhancer_applied')} | notes {features.get('notes')}")
        if args.lora:
            record = result.get("preset") if isinstance(result.get("preset"), dict) else {}
            for name, ok, detail in lora_checks(payload["loras"], result, record.get("loras")):
                check(name, ok, detail)
    if args.preset:
        # Z-247: both halves of the preset on the receipt - the word this run asked for, and the record the
        # gateway stamped on the result (Z-248), judged against the recipe table's own expansion. The family
        # is the result's own word where it gives one; the bridge's resolver is the fallback (torch-free).
        family = result.get("family") or ""
        if not family:
            try:
                backend = Path(__file__).resolve().parents[2] / "backend"
                if str(backend) not in sys.path:
                    sys.path.insert(0, str(backend))
                from app.engine import engine_bridge

                family = engine_bridge.resolve_family(args.model) or ""
            except Exception:                                     # noqa: BLE001 - no family, no expectation: the check says so
                family = ""
        expected, refusal = None, ""
        if family:
            try:
                expected = preset_expectation(family, args.preset, args.steps, args.cfg)
            except ValueError as exc:
                refusal = str(exc)
        recorded = result.get("preset")
        receipt["preset"] = {"requested": args.preset, "family": family or None,
                             "expected": expected if expected is not None else ({"refused": refusal} if refusal else None),
                             "recorded": recorded}
        mismatch = preset_mismatch(expected, recorded, receipt["outcome"]) if family else \
            "the result names no family, so the expansion cannot be predicted"
        check("the preset record is the expansion the recipe table predicts", not mismatch, mismatch)
    if args.expect_engine:
        check(f"engine expectation given: {args.expect_engine}", True)
        ended_cancelled = terminal is not None and terminal.get("event") == "job_cancelled"
        for name, ok, detail in engine_expectation_checks(args.expect_engine, result, core_vram,
                                                          cancelled=ended_cancelled,
                                                          trigger=cancel.get("trigger") or args.cancel_at,
                                                          wrong_engine=wrong_engine):
            check(name, ok, detail)
    if args.test_cancel_ms:
        lag = (receipt.get("cancel") or {}).get("seconds_to_terminal_event")
        check(*cancel_budget_check(args.test_cancel_ms, lag, (receipt.get("cancel") or {}).get("lag_source")))
    if previews is not None:
        receipt["previews"] = previews
        check("latent previews arrived", previews["count"] >= 1, f"{previews['count']} frames in {previews['dir']}")
        if previews["count"]:
            last = previews["last_frame"]
            check("latent previews carry colour", previews["max_chroma"] > 6.0, f"max chroma {previews['max_chroma']}")
            check("latent previews are spatial (not scrambled)", max(last["smooth_h"], last["smooth_v"]) < 0.75,
                  f"neighbour contrast h {last['smooth_h']} v {last['smooth_v']} (noise is about 1.1) | sheet {previews['sheet']}")
    receipt["checks"] = [{"name": n, "ok": ok, "detail": d} for n, ok, d in checks]
    receipt["verdict"] = "PASS" if checks and all(ok for _n, ok, _d in checks) else "FAIL"

    # ---- report + receipt
    print()
    for name, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))
    tm = receipt["timing"]
    print(f"\n  end-to-end {tm['end_to_end_s']} s | load {result.get('load_s')} s | steps {tm['step_times_s']} | "
          f"peak dedicated {vram['peak_dedicated_mb']} MB | peak shared spill {vram['peak_shared_spill_mb']} MB "
          f"(engine raw {vram['peak_shared_process_mb']} MB)")
    print(f"  adapter-wide (all processes): before {baseline} | after {post} | peak shared {vram['peak_shared_system_mb']} MB")
    if args.lora:
        for line in lora_summary_lines(payload["loras"], result):
            print(line)
    cpu = (receipt["conditions"] or {}).get("cpu_load") or {}
    win = cpu.get("windows") or {}
    if cpu.get("error") or not win:
        print(f"  CPU load: NOT RECORDED ({cpu.get('error') or 'no windows'}) - step times from this receipt are not quotable")
    else:
        before, during = win.get("before_dispatch") or {}, win.get("during_job") or {}
        busiest = busiest_process(cpu)                 # the stamp keeps it under processes.windows.<label>.top, not processes.top
        print(f"  CPU load (whole machine): before dispatch {before.get('mean_pct')}% mean / {before.get('max_pct')}% max | "
              f"during the job {during.get('mean_pct')}% mean / {during.get('max_pct')}% max" +
              (f" | busiest process {busiest.get('name')} {busiest.get('cpu_pct')}% of one core ({busiest['window'].replace('_', ' ')})"
               if busiest else ""))
    ram = ((receipt.get("conditions") or {}).get("host_ram") or {})
    ram_b, ram_a = ram.get("before_dispatch") or {}, ram.get("after_job") or {}
    if "available_mb" in ram_b and "available_mb" in ram_a:
        print(f"  Host RAM: {ram_b['available_mb']:.0f} MB available of {ram_b['total_mb']:.0f} before dispatch, "
              f"{ram_a['available_mb']:.0f} MB after the job (available includes the standby file cache)")
    if receipt["error"]:
        print(f"  error: {receipt['error']}")
    receipts_dir = OUTPUTS / "receipts"
    receipts_dir.mkdir(parents=True, exist_ok=True)
    if features.get("prompt_used") and args.prompt_enhancer:
        print(f"  Prompt+ wrote ({features.get('prompt_enhancer_seconds')} s): {features['prompt_used']}")
    path = receipts_dir / f"{datetime.now():%Y%m%d-%H%M%S}_{tag}_{receipt['verdict'].lower()}.json"
    path.write_text(json.dumps(receipt, indent=2, default=str), encoding="utf-8")
    print(f"  receipt: {path}")
    print(f"[VERDICT: {receipt['verdict']}]")
    if receipt["outcome"] != "job_completed" and not args.cancel_at:
        return 2
    return 0 if receipt["verdict"] == "PASS" else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="http://127.0.0.1:31100")
    ap.add_argument("--via", action="append", default=[], help="extra base URL (e.g. the Vite proxy) the clip must also be served from")
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt", default="A slow cinematic dolly shot of ocean waves rolling onto a dark sand beach at sunset, "
                                        "seagulls crying in the distance, soft surf sound.")
    ap.add_argument("--negative", default="")
    ap.add_argument("--resolution", default="640x384")
    ap.add_argument("--frames", type=int, default=17)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--cfg", type=float, default=None)
    ap.add_argument("--denoising-strength", type=parse_denoise, default=None, metavar="X",
                    help="send denoising_strength (0 to 1) in the request, the field the Studio's Denoise slider sends; "
                         "absent: nothing is sent and the gateway's default applies")
    ap.add_argument("--step-cache", type=parse_step_cache, default=None, metavar="KIND",
                    help="send step_cache (none or first_block) in the request, the field the Studio's Skip Steps row sends; "
                         "absent: nothing is sent and the gateway's default (none) applies")
    ap.add_argument("--step-cache-strength", type=parse_step_cache_strength, default=None, metavar="X",
                    help="send step_cache_strength (0.06, 0.08, 0.1, 0.12 or 0.14), the Skip Steps threshold; absent: nothing is sent "
                         "and the gateway's default (0.08) applies")
    ap.add_argument("--format", default="h264", choices=("h264", "prores"))
    ap.add_argument("--image", default="", metavar="PATH",
                    help="start picture (PNG, JPEG or WebP) sent as image_b64, like the studio's Animate; the receipt names it, never embeds it")
    ap.add_argument("--image-end", default="", metavar="PATH",
                    help="end picture (Z-407, the G4 last frame): sent by the studio's own rule as image_end_b64; a family that "
                         "refuses a last frame is left to the gateway and the refusal is recorded as the answer; the receipt "
                         "names both inputs with their sha256")
    ap.add_argument("--guide-frame", action="append", default=[], type=parse_picture_file, metavar="PATH",
                    help=f"Z-665: a control picture (PNG, JPEG or WebP) sent in guide_frames, the field the Studio's control slot sends; repeat it "
                         f"for a sampled control clip, in order, up to {GUIDE_FRAMES_MAX} (the gateway's MAX_GUIDE_FRAMES); one file is a control image; "
                         f"the receipt names the set by count and sha256, never embeds it; absent: nothing is sent")
    ap.add_argument("--guide-mode", default="", choices=("",) + GUIDE_MODES, metavar="V|VG",
                    help=f"Z-665: send guide_mode with the frames (the gateway's own letters {', '.join(GUIDE_MODES)}); frames given and no mode sends "
                         f"{GUIDE_MODE_DEFAULT}, what the Studio sent for the uncensored LTX pair; a mode without --guide-frame is refused")
    ap.add_argument("--continue-video", default=None, type=parse_video_file, metavar="PATH",
                    help="Z-665: a start video (MP4, WebM or MOV) sent as continue_video_b64, the field the Studio's Continue video panel sends; the "
                         "receipt names it with its size and sha256, never embeds it; absent: nothing is sent")
    ap.add_argument("--image-ref", action="append", default=[], type=parse_image_ref_file, metavar="PATH",
                    help=f"Z-668: a reference picture (PNG, JPEG or WebP) sent in image_refs, the field the Studio's FastH3 reference picker sends; repeat it "
                         f"in order, up to {IMAGE_REFS_MAX} (the gateway's MAX_IMAGE_REFS); the receipt names the set by count, names and sha256, never "
                         f"embeds it; a family that takes no reference is left to the gateway (422 is the answer); absent: nothing is sent")
    ap.add_argument("--image-ref-size", default=None, type=parse_image_ref_size, metavar="PERCENT",
                    help=f"Z-668: send image_refs_relative_size, the references' size as a percent of the output ({IMAGE_REF_SIZE_RANGE[0]} to "
                         f"{IMAGE_REF_SIZE_RANGE[1]}, the handler's range); with --image-ref and no size {IMAGE_REF_SIZE_DEFAULT} is sent, what the Studio "
                         f"sends on every FastH3 job; absent and no --image-ref: nothing is sent")
    ap.add_argument("--camera-motion", default=CAMERA_MOTION_DEFAULT, choices=CAMERA_MOTIONS, metavar="NAME",
                    help=f"Z-665: the camera_motion the request carries, the field the Studio's Director sends on every run ({', '.join(CAMERA_MOTIONS)}); "
                         f"default {CAMERA_MOTION_DEFAULT}; the gateway reads a move as prompt tokens on the worker route and a native route takes "
                         f"{CAMERA_MOTION_DEFAULT} only, so any other move sends the job to the worker")
    ap.add_argument("--base-image", default="", metavar="PATH",
                    help="inpaint: the picture to repaint, sent as base_image_url (with --mask-image); the job is sized to it, "
                         "and the receipt checks the result against it")
    ap.add_argument("--mask-image", default="", metavar="PATH",
                    help="inpaint: the mask over --base-image, sent as mask_png (white = repaint, black = keep)")
    ap.add_argument("--rgba", action="store_true", help="image models: ask for a transparent background and verify the alpha channel")
    ap.add_argument("--prompt-enhancer", default="", choices=("", "T"), help="image models: Prompt+ rewrite of the text prompt")
    ap.add_argument("--lora", action="append", default=[], type=parse_lora, metavar="ID[:WEIGHT]",
                    help=f"stack a LoRA adapter on the job (repeat it, up to {LORA_MAX}): ID is a plain file name from ckpts/loras, WEIGHT is "
                         f"{LORA_WEIGHT_RANGE[0]} to {LORA_WEIGHT_RANGE[1]} (default 1.0); the receipt checks that the engine reports "
                         "the adapters attached, at those strengths, in that order (a refused request gets a receipt too)")
    ap.add_argument("--cancel-at", default="", metavar="STATUS:STEP",
                    help="cancel once a progress event with this status reaches this step (the status is the phase the core reports, "
                         "the words in the receipt's step_progress_phases: denoise:3, cold_load:1) and verify the job ends as cancelled")
    ap.add_argument("--cancel-delay-ms", type=float, default=0.0,
                    help="delay in milliseconds after the trigger event before sending the cancel request")
    ap.add_argument("--save-previews", action="store_true",
                    help="keep the binary latent previews under outputs/receipts/previews/<tag>/ with a contact sheet, and check they carry colour and structure")
    ap.add_argument("--expect-audio", action="store_true", help="fail unless the clip carries an audio track")
    ap.add_argument("--timeout", type=float, default=2700.0, help="seconds from dispatch to a terminal event")
    ap.add_argument("--wait-ready", type=float, default=240.0, help="seconds to wait for the gateway + worker")
    ap.add_argument("--accept-released-worker", action="store_true",
                    help="Z-661: let the readiness wait take a gateway that reads 'degraded' because its worker was released (the Studio's Unload "
                         "click, Z-649) when no job is active and the native core is connected; the generate then respawns the worker. "
                         "Default off: without it the wait takes only 'ok'. The receipt of a run with the flag carries a `readiness` record")
    ap.add_argument("--preset", default="", help="ask for a Studio preset ('fast' / 'quality', Z-247): the word is sent in the request "
                         "and the receipt judges the gateway's preset record against the recipe table's own expansion "
                         "(steps 0 says the request has no step opinion, as the gateway reads it)")
    ap.add_argument("--expect-engine", default="", choices=("", "native", "hybrid", "legacy"),
                    help="fail the receipt unless result.execution_mode matches, and require component_routes/kernel_ids "
                         "for a native/hybrid run (Z-094 qualification)")
    ap.add_argument("--test-cancel-ms", type=float, default=0.0,
                    help="fail the receipt unless the cancel unwind fits this budget in ms (owner law: 250)")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    if bool(args.base_image) != bool(args.mask_image):
        ap.error("--base-image and --mask-image go together")
    if args.guide_mode and not args.guide_frame:
        ap.error("--guide-mode needs at least one --guide-frame (the gateway: a guide mode needs a control clip)")
    if len(args.guide_frame) > GUIDE_FRAMES_MAX:
        ap.error(f"at most {GUIDE_FRAMES_MAX} --guide-frame (the gateway's MAX_GUIDE_FRAMES), got {len(args.guide_frame)}")
    if len(args.image_ref) > IMAGE_REFS_MAX:
        ap.error(f"at most {IMAGE_REFS_MAX} --image-ref (the gateway's MAX_IMAGE_REFS), got {len(args.image_ref)}")
    if len(args.lora) > LORA_MAX:
        ap.error(f"at most {LORA_MAX} --lora (the gateway's limit), got {len(args.lora)}")
    return asyncio.run(run(args))


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python
"""The Phase 5 statistical suite (msg-066 item 3; the statistical halves of cells Z-250 and Z-252).

A cell's ``performance_qualified`` state rests on its frozen workload run as a **distribution** on a quiet card,
not on one number: two warm-ups and at least five measured runs, the mean and CV of the engine's own denoise time,
judged shared spill 0.0 on every run (after the pinned-host subtraction, never the raw figure), byte-identical
latents where the workload claims them, and verify_stage1_perf.py's gate 14 - "the set is this run's" - over
**every run-pair**. This harness produces that record, one workload at a time, and files each distribution through
``tools/ops/gpu_job_daemon.py`` so exactly one holder owns the card while it runs.

    python tools/ops/stat_suite.py --plan tools/baselines/stat_suite_plan.json --dry-run
    python tools/ops/stat_suite.py --plan ... --submit --core-bin <dir> [--python <exe>] [--base URL]
    python tools/ops/stat_suite.py --plan ... --run --workload ltx25-short --core-bin <dir> [--set-receipt PATH]
    python tools/ops/stat_suite.py --plan ... --self-test

Why the daemon files it, and what the daemon does not measure:

  * The daemon takes the one lease, exports ``ZETHUS_GPU_LEASE_HELD`` only after its own grant (msg-035), runs the
    job under its timeout and records the machine's CPU load around it. One job = one distribution, so the card
    has one holder for the whole set and the daemon receipt covers the set's window.
  * The daemon's ``gpu_memory_of_test_process`` samples **the suite's own process**, not the engine or the core:
    a gateway job's allocations sit in grandchildren. So its crash-free 0.0 is not evidence about the law, and this
    harness deliberately does **not** submit ``shared_spill_mb_max`` as a job expectation - a limit on the launcher's
    figure would be a limit on a measurement of nothing. The judged spill is read from each run's own ``vram``
    block, which the *engine* wrote for its own process (raw, pinned held, allowance, spill, sample count), and a run
    whose raw figure or sample count is missing is refused rather than counted as clean.

What gate 14 means in the generation shape (stated, because it is not the same shape as the Stage-1 pair):

  * gate 14 ties a set to its run by any of three independent facts: a printed summary, a preserved byte copy, or
    the file having been written inside the run's window. At distribution granularity the **window alone cannot
    tie a run**, because a set's runs are minutes apart and the gate's own 30 s of slack reaches backwards into the
    previous run's output: a stale copy lands inside the next run's window and would satisfy it. That is the Z-231
    defect one level down. So here the tie must be positive identity, from two programs:
      - the gateway's ``job_id`` as the receipt reports it **and** as the runner printed it at dispatch - the
        receipt is written by run_generation_test.py from the engine's result, the dispatch line by the harness
        from the gateway's response, so agreement is not one program agreeing with itself;
      - the harness's own printed ``end-to-end`` figure equals the receipt's ``timing.end_to_end_s`` at the
        printed precision (gate 14's own 0.0051 s tolerance).
    The window is recorded as corroboration and a file written outside it is still refused; a pair that offers only
    the window is refused with the reason, never counted as tied. One receipt file may serve exactly one run: the
    sample refuses two runs claiming the same path and digest.

Statistics: CV is the **population** standard deviation over the mean,
``sqrt(sum((x-mean)^2)/n)/mean``, which is the definition ``native/tests/core/ltx25_uncensored_pipeline_test.cpp``
line 242 uses and therefore the one every gate that judged "CV 1.15 %" has read. The sample estimate at n=5 is 12 %
larger; picking it here would quietly refuse sets the project has already accepted, so the plan pins the definition
and ``--dry-run`` prints it.

A run without its machine-load stamp is not quotable (msg-031, Z-200): the harness records it, keeps it out of the
statistic, and runs a spare up to the plan's ``max_extra_runs``. Beyond that the set is INCOMPLETE rather than
quietly short.

Exit codes: 0 qualified; 1 failed (a bar missed or a run refused); 2 incomplete (too few quotable runs); 3 preflight
refused before the card was touched; 5 usage or plan error.
"""
from __future__ import annotations

import argparse
import ast
import dataclasses
import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
(ROOT / "Temp").mkdir(parents=True, exist_ok=True)   # rule 2: scratch never goes to the system drive

SCHEMA_PLAN = "zethus.stat-plan/v1"
SCHEMA_RUN = "zethus.stat-run/v1"
SCHEMA_SET = "zethus.stat-set/v1"
SCHEMA_JOB = "zethus.gpu-job/1"

STATES = ("frozen", "proposed", "dropped")
QUALIFICATION_ORDER = ("build_verified", "operator_verified", "graph_verified", "e2e_verified", "memory_verified",
                       "performance_qualified", "production_enabled")
NATIVE_MODES = ("hybrid", "native")

# Bars. The CV and run counts are checked against the frozen baseline's own `claim` block, so the plan cannot
# judge a set against a looser bar than the file the workload was frozen with.
CV_MAX_PCT = 3.0
SPILL_MAX_MB = 0.0
SHARED_FLOOR_MB = 256.0
DEDICATED_CAP_MB = 20876.0
# verify_stage1_perf.py's STEADY_MARGIN: a set whose first warm-up is above this multiple of the measured mean
# measured the cold ramp, not the steady job.
STEADY_MARGIN = 1.15
# verify_stage1_perf.py's WINDOW_SLACK_S and PRINTED_TOLERANCE, reused rather than re-invented.
WINDOW_SLACK_S = 30.0
PRINTED_TOLERANCE = 0.0051

EXIT_PASS, EXIT_FAILED, EXIT_INCOMPLETE, EXIT_PREFLIGHT, EXIT_USAGE = 0, 1, 2, 3, 5

SET_RECEIPT_ENV = "ZETHUS_STAT_SET_RECEIPT"


# ============================================================================================================ plan


def canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    """sha256 with CRLF read as LF, so a Windows checkout and the committed blob pin the same digest (soak.py's rule)."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def plan_hash(plan: dict) -> str:
    """The frozen plan's hash: the file's own content, never the local path a caller hung on the dict."""
    return sha256_text(canonical({k: v for k, v in plan.items() if k not in ("path", "_source")}))


def rows_by_id(plan: dict) -> dict[str, dict]:
    return {row["id"]: row for row in plan.get("workloads", []) if isinstance(row, dict) and row.get("id")}


def active_rows(plan: dict) -> list[dict]:
    return [row for row in plan.get("workloads", []) if isinstance(row, dict) and row.get("state") == "frozen"]


def validate_plan(plan: dict) -> list[str]:
    """Every problem with the plan's shape; empty means it can be run (or refused later for a reason about the machine)."""
    problems: list[str] = []
    if plan.get("schema") != SCHEMA_PLAN:
        problems.append(f"schema is {plan.get('schema')!r}, want {SCHEMA_PLAN!r}")
    if not isinstance(plan.get("distribution_id"), str) or not plan["distribution_id"]:
        problems.append("distribution_id must be a non-empty string")
    for key in ("warmups", "runs", "max_extra_runs"):
        if not isinstance(plan.get(key), int) or isinstance(plan.get(key), bool) or plan[key] < 0:
            problems.append(f"{key} must be a non-negative integer")
    if isinstance(plan.get("runs"), int) and plan["runs"] < 1:
        problems.append("runs must be at least 1")
    bars = plan.get("bars") or {}
    if not isinstance(bars.get("cv_max_pct"), (int, float)) or bars["cv_max_pct"] != CV_MAX_PCT:
        problems.append(f"bars.cv_max_pct must be exactly {CV_MAX_PCT} (the cells' and the baselines' bar), got {bars.get('cv_max_pct')!r}")
    if not isinstance(bars.get("judged_spill_mb_max"), (int, float)) or bars["judged_spill_mb_max"] != SPILL_MAX_MB:
        problems.append(f"bars.judged_spill_mb_max must be exactly {SPILL_MAX_MB} (AGENTS.md rule 4), got {bars.get('judged_spill_mb_max')!r}")
    if not isinstance(bars.get("shared_floor_mb"), (int, float)) or bars["shared_floor_mb"] != SHARED_FLOOR_MB:
        problems.append(f"bars.shared_floor_mb must be {SHARED_FLOOR_MB}, got {bars.get('shared_floor_mb')!r}")
    if not isinstance(bars.get("dedicated_peak_mb_max"), (int, float)) or bars["dedicated_peak_mb_max"] > DEDICATED_CAP_MB:
        problems.append(f"bars.dedicated_peak_mb_max must be at most the {DEDICATED_CAP_MB:.0f} MB cap")
    metrics = plan.get("metrics") or {}
    if metrics.get("primary") != "timing.denoise_ms":
        problems.append(f"metrics.primary must be timing.denoise_ms, got {metrics.get('primary')!r}")
    rows = plan.get("workloads")
    if not isinstance(rows, list) or not rows:
        problems.append("workloads must be a non-empty list")
        rows = []
    seen: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            problems.append("a workload entry is not an object")
            continue
        wid = row.get("id")
        if not isinstance(wid, str) or not wid:
            problems.append("a workload has no id")
            continue
        if wid in seen:
            problems.append(f"workload id {wid!r} appears twice")
        seen.add(wid)
        if row.get("state") not in STATES:
            problems.append(f"{wid}: state is {row.get('state')!r}, want one of {STATES}")
        if row.get("state") == "dropped" and not row.get("dropped_by"):
            problems.append(f"{wid}: a dropped workload names the ticket that dropped it (dropped_by)")
        for key in ("family", "baseline", "baseline_sha256", "request"):
            if not row.get(key):
                problems.append(f"{wid}: {key} is missing")
        req = row.get("request") or {}
        if not isinstance(req, dict):
            problems.append(f"{wid}: request must be an object")
            continue
        for key in ("model_id", "prompt", "resolution", "steps", "seed"):
            if key not in req:
                problems.append(f"{wid}: request.{key} is missing")
        if not re.fullmatch(r"\d+x\d+", str(req.get("resolution", ""))):
            problems.append(f"{wid}: request.resolution must look like 640x384")
        if not isinstance(row.get("timeout_s"), (int, float)) or row["timeout_s"] <= 0:
            problems.append(f"{wid}: timeout_s must be a positive number")
    cond = plan.get("conditions") or {}
    for key in ("ram_floor_mb", "disk_floor_mb"):
        if not isinstance(cond.get(key), (int, float)) or cond[key] <= 0:
            problems.append(f"conditions.{key} must be a positive number")
    if not isinstance((plan.get("environment") or {}).get("allowed"), list):
        problems.append("environment.allowed must be a list of variable names")
    if not isinstance(plan.get("production_defaults"), dict):
        problems.append("production_defaults must be an object")
    return problems


# ============================================================================================================ statistics


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def population_sd(values: list[float]) -> float | None:
    """Population standard deviation (sum of squares over n), the definition the engine test and verify_stage1_perf use."""
    if len(values) < 2:
        return None
    m = sum(values) / len(values)
    return math.sqrt(sum((x - m) ** 2 for x in values) / len(values))


def cv_pct(values: list[float]) -> float | None:
    """Population sd over the mean, in percent, exactly as native/tests/core/ltx25_uncensored_pipeline_test.cpp:242 computes it."""
    if len(values) < 2:
        return None
    m = sum(values) / len(values)
    if m == 0:
        return None
    sd = population_sd(values)
    return None if sd is None else 100.0 * sd / m


# ============================================================================================================ receipts


def nested(obj: Any, *path: str) -> Any:
    for key in path:
        if not isinstance(obj, dict):
            return None
        obj = obj.get(key)
    return obj


def denoise_ms(receipt: dict) -> float | None:
    value = nested(receipt, "timing", "denoise_ms")
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def denoise_metric(receipt: dict) -> tuple[float | None, str]:
    """The denoise figure and where it came from - or why there is none.

    `timing.denoise_ms` is the engine's own denoise phase total: run_generation_test.py merges `result.timing` into the
    receipt (its lines 954-956), so the field is the worker's phase account, not arithmetic over step events. Two
    neighbouring fields are **not** that number and must never stand in for it (Cursor's 15:28 letter, and Z-262 for the
    soak): `denoise_span_s` runs from the first text-encoder layer to the last VAE tile - 44.11 s where the denoising
    group was 16.19 s on the Z-247 recipe job - and `steady_step_ms` is over every `step_progress` event, 14 of them for
    a 4-step job because the encoder's layers and the VAE's tiles report through the same event. A receipt with neither
    the phase total nor a way to slice the denoising group is refused, not measured on the span.
    """
    phase = denoise_ms(receipt)
    if phase is not None:
        return phase, "timing.denoise_ms (the engine's denoise phase total)"
    span = nested(receipt, "timing", "denoise_span_s")
    if isinstance(span, (int, float)) and not isinstance(span, bool):
        return None, (f"no timing.denoise_ms; the receipt offers only denoise_span_s = {span} s, which runs from the "
                      f"first text-encoder layer to the last VAE tile and is not the denoising time (Z-262's shape)")
    return None, "no timing.denoise_ms and no span: the run has no denoise figure at all"


def steady_step_ms(receipt: dict) -> float | None:
    value = nested(receipt, "timing", "steady_step_ms")
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def end_to_end_s(receipt: dict) -> float | None:
    value = nested(receipt, "timing", "end_to_end_s")
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def spill_of(receipt: dict) -> dict:
    """The engine's own memory account for its process: the judged spill and the figures it rests on.

    ``peak_shared_spill_mb`` is the judged figure (raw - pinned - floor, never negative, shared_accounting.py);
    ``peak_shared_process_mb`` is the raw WDDM figure and must never stand in for it. ``complete`` is False when the
    receipt cannot support the judgement - a missing raw figure, or no successful VRAM sample at all (Z-211/E14).
    """
    vram = receipt.get("vram") if isinstance(receipt.get("vram"), dict) else {}
    judged = vram.get("peak_shared_spill_mb")
    raw = vram.get("peak_shared_process_mb")
    samples = vram.get("samples")
    complete = (isinstance(judged, (int, float)) and not isinstance(judged, bool)
                and isinstance(raw, (int, float)) and not isinstance(raw, bool)
                and isinstance(samples, int) and samples > 0)
    return {
        "judged_mb": float(judged) if isinstance(judged, (int, float)) and not isinstance(judged, bool) else None,
        "raw_process_mb": float(raw) if isinstance(raw, (int, float)) and not isinstance(raw, bool) else None,
        "pinned_held_mb": vram.get("peak_pinned_held_mb"),
        "allowance_mb": vram.get("peak_shared_allowance_mb"),
        "floor_mb": vram.get("shared_floor_mb", SHARED_FLOOR_MB),
        "accounting": vram.get("shared_accounting"),
        "samples": samples if isinstance(samples, int) else None,
        "dedicated_peak_mb": vram.get("peak_dedicated_mb"),
        "unaccounted_mb": vram.get("peak_shared_unaccounted_mb"),
        "complete": complete,
    }


def desktop_of(receipt: dict) -> dict:
    """The desktop the run was measured under: the adapter-wide counters at dispatch and after the job (msg-096 s4).

    `adapter_before`/`adapter_after` in the receipt's vram block sum every process on the card. The worker's and the
    core's own figures are judged separately; this is the machine state the verdict holds under, named rather than
    cleared. A block that is absent or errored is SKIP, never zero.
    """
    vram = receipt.get("vram") if isinstance(receipt.get("vram"), dict) else {}
    before = vram.get("adapter_before") if isinstance(vram.get("adapter_before"), dict) else {}
    after = vram.get("adapter_after") if isinstance(vram.get("adapter_after"), dict) else {}
    usable = bool(before) and not before.get("error")
    return {"present": usable, "at_dispatch": before or None, "after": after or None,
            "at_dispatch_dedicated_mb": _number(before.get("dedicated_mb")) if usable else None,
            "at_dispatch_shared_mb": _number(before.get("shared_mb")) if usable else None,
            "after_dedicated_mb": _number(after.get("dedicated_mb")) if after and not after.get("error") else None,
            "note": ("adapter-wide, every process on the card: the desktop this run was measured under, named and not "
                     "cleared (msg-096 section 4)")}


def desktop_checks(receipt: dict) -> list[Check]:
    """The machine state beside the two processes' own figures, or a named absence."""
    desktop = desktop_of(receipt)
    if not desktop["present"]:
        return [check("the desktop this run was measured under is on the receipt", None,
                      "no adapter-wide counters before dispatch (a non-Windows runner, or a receipt from before Z-200): "
                      "the verdict cannot name the machine state it holds under")]
    return [check("the desktop this run was measured under is on the receipt", True,
                  f"adapter-wide at dispatch: dedicated {desktop['at_dispatch_dedicated_mb']} MB, shared "
                  f"{desktop['at_dispatch_shared_mb']} MB (every process on the card); after the job dedicated "
                  f"{desktop['after_dedicated_mb']} MB")]


def latent_blocks(receipt: dict) -> dict[str, dict]:
    blocks = receipt.get("latents")
    return {name: block for name, block in blocks.items() if isinstance(block, dict)} if isinstance(blocks, dict) else {}


def digests_of(receipt: dict) -> dict[str, str]:
    out: dict[str, str] = {}
    for name, block in latent_blocks(receipt).items():
        if isinstance(block.get("sha256"), str) and block["sha256"]:
            out[name] = block["sha256"]
    return out


def scan_safetensors_nonfinite(path: Path) -> bool | None:
    """True if a floating tensor holds an Inf/NaN, False if none does, None if the file cannot be read (soak.py's scan)."""
    try:
        import numpy as np
        with open(path, "rb") as handle:
            (header_len,) = struct.unpack("<Q", handle.read(8))
            header = json.loads(handle.read(header_len))
            base = 8 + header_len
            for name, meta in header.items():
                if name == "__metadata__":
                    continue
                start, end = meta["data_offsets"]
                dtype = meta["dtype"]
                if dtype not in ("F32", "F16", "BF16", "F64"):
                    continue
                handle.seek(base + start)
                raw = handle.read(end - start)
                if dtype == "F32":
                    if not np.isfinite(np.frombuffer(raw, dtype="<f4")).all():
                        return True
                elif dtype == "F64":
                    if not np.isfinite(np.frombuffer(raw, dtype="<f8")).all():
                        return True
                elif dtype == "F16":
                    if ((np.frombuffer(raw, dtype="<u2") & 0x7C00) == 0x7C00).any():
                        return True
                else:
                    if ((np.frombuffer(raw, dtype="<u2") & 0x7F80) == 0x7F80).any():
                        return True
        return False
    except Exception:                                            # noqa: BLE001 - unreadable is "unverified", never "finite"
        return None


def latent_finiteness(receipt: dict, root: Path) -> dict:
    """(non_finite, verified, unverified): the receipt's own flag wins, else the file is scanned; a gone file is unverified."""
    non_finite, verified, unverified = False, 0, 0
    for block in latent_blocks(receipt).values():
        flag = block.get("finite")
        if flag is False:
            non_finite = True
            continue
        if flag is True:
            verified += 1
            continue
        found = None
        for key in ("file", "source"):
            if block.get(key):
                candidate = Path(str(block[key]))
                candidate = candidate if candidate.is_absolute() else root / candidate
                if candidate.is_file():
                    found = scan_safetensors_nonfinite(candidate)
                    break
        if found is True:
            non_finite = True
        elif found is False:
            verified += 1
        else:
            unverified += 1
    return {"non_finite": non_finite, "verified": verified, "unverified": unverified}


# The core's own pinned host memory, by the contract Z-268 states: a 4 x 16 MiB staging ring plus 16 MiB pageable
# pieces, so at most ~80 MiB. A hybrid job has TWO GPU processes - the worker and the core - and the worker's `vram`
# block only accounts for the first. The core's `device_memory` line does not report pinned bytes, so this figure is
# subtracted as a BOUND wherever the core's shared memory is judged, and every check that uses it says "contract bound".
# By Argon's msg-096 section 4 the core is judged on its OWN figure where the instrument supplies one (counted=true);
# the contract judgement is what survives for uninstrumented readings.
CORE_PINNED_CONTRACT_MB = 80.0


def _number(value: Any) -> float | None:
    """A real number or None - `True` is not a memory reading."""
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def core_device_for(receipt: dict, record: dict | None) -> tuple[dict | None, str | None]:
    """This job's own device account from the core's log, and the reason when there is none."""
    expected = receipt.get("job_id") if isinstance(receipt.get("job_id"), str) else None
    device = (record.get("core_device") or {}) if isinstance(record, dict) else {}
    if not device:
        return None, ("the core logged no device_memory line for this job (a core built before b3b551e, or a route with "
                      "no core)")
    if expected and expected not in device:
        return None, f"the core logged device_memory for {sorted(device)} but not for this job ({expected})"
    return (device[expected] if expected else next(iter(device.values()))), None


def core_own_reading(payload: dict | None) -> dict:
    """What the core's own `device_memory` line says, per job: its count of asked-for device memory and its own
    system readings.

    The line is `[core] job <id> device_memory {json}` (the instrument of Z-267/Z-268, b3b551e). Its timeline rows are
    the 4-number form `[t_s, phase, step, live_mb]` or the 7-number form that adds the operating system's reading of the
    same process `[..., os_local_mb, os_budget_mb, os_shared_mb]`; a row already made into an object is read as one.
    `live_mb` is the plugin's own count of what it asked the device for, which is why this is "its own figure" and the
    runner's `core_vram` (WDDM counters every 5 s) is the system's separate reading.
    """
    raw = payload if isinstance(payload, dict) else {}
    rows: list[dict] = []
    malformed = 0
    for row in raw.get("timeline") or []:
        if isinstance(row, dict):
            rows.append(row)
        elif isinstance(row, (list, tuple)) and len(row) >= 4:
            item: dict[str, Any] = {"t": row[0], "phase": row[1], "step": row[2], "live_mb": _number(row[3])}
            if len(row) >= 7:
                item.update(os_local_mb=_number(row[4]), os_budget_mb=_number(row[5]), os_shared_mb=_number(row[6]))
            rows.append(item)
        else:
            malformed += 1
    shared = [r["os_shared_mb"] for r in rows if _number(r.get("os_shared_mb")) is not None]
    peak_at = max(rows, key=lambda r: _number(r.get("os_shared_mb")) or -1.0) if shared else {}
    # The least card headroom the core saw: its granted budget minus what it held at the same instant. msg-096 section 4
    # puts this on the memory line beside the desktop, so a verdict says which machine state it holds under.
    room = [(r["os_budget_mb"] - r["os_local_mb"], r) for r in rows
            if _number(r.get("os_budget_mb")) is not None and _number(r.get("os_local_mb")) is not None]
    tightest = min(room, key=lambda pair: pair[0])[1] if room else {}
    return {"counted": raw.get("counted") is True,
            "plugin_peak_mb": _number(raw.get("peak_mb")),
            "shared_peak_mb": max(shared) if shared else None,
            "shared_peak_at": ({"phase": peak_at.get("phase"), "step": peak_at.get("step"), "t": peak_at.get("t")}
                               if shared else None),
            "headroom_min_mb": round(min(pair[0] for pair in room), 1) if room else None,
            "headroom_min_at": ({"phase": tightest.get("phase"), "step": tightest.get("step"), "t": tightest.get("t")}
                                if room else None),
            "samples": raw.get("samples"), "rows": len(rows), "os_rows": len(shared),
            "os": raw.get("os") is True, "adapter": raw.get("adapter"), "malformed_rows": malformed}


def core_memory_of(receipt: dict, record: dict | None = None) -> dict:
    """The core process's memory: its own count where the instrument supplies one, the system's counters otherwise.

    `peak_shared_mb` is the judged figure. Where the core counts and its line carries the operating system's reading
    (os=true), the peak is the larger of that own reading and the runner's 5 s counter - the core's own figure first by
    Argon's msg-096 section 4, the sampled counter kept as the cross-check. `judged_excess_mb` is the standing formula
    on that peak: shared - the pinned contract bound - the floor, never negative.
    """
    cv = receipt.get("core_vram") if isinstance(receipt.get("core_vram"), dict) else {}
    payload, absence = core_device_for(receipt, record)
    own = core_own_reading(payload)
    sampled_shared = _number(cv.get("peak_shared_mb"))
    sampled_dedicated = _number(cv.get("peak_dedicated_mb"))
    own_shared = own["shared_peak_mb"]
    if own_shared is not None and (sampled_shared is None or own_shared >= sampled_shared):
        peak_shared, peak_source = own_shared, "own"
    elif sampled_shared is not None:
        peak_shared, peak_source = sampled_shared, "sampler"
    else:
        peak_shared, peak_source = None, None
    excess = round(max(0.0, peak_shared - CORE_PINNED_CONTRACT_MB - SHARED_FLOOR_MB), 1) if peak_shared is not None else None
    return {"present": bool(cv) or payload is not None, "peak_shared_mb": peak_shared, "peak_source": peak_source,
            "sampled_shared_mb": sampled_shared, "own_shared_mb": own_shared, "own_rows": own["os_rows"],
            "own_samples": own["samples"], "counted": own["counted"], "device_reason": absence,
            "own_device_peak_mb": own["plugin_peak_mb"],
            "headroom_min_mb": own["headroom_min_mb"], "headroom_min_at": own["headroom_min_at"],
            "peak_dedicated_mb": sampled_dedicated,
            "samples": cv.get("samples"), "judged_excess_mb": excess,
            "allowance_mb": CORE_PINNED_CONTRACT_MB,
            "allowance_basis": "Z-268's contract bound: 4 x 16 MiB staging ring plus 16 MiB pageable pieces, at most ~80 MiB"}


def core_memory_checks(receipt: dict, row: dict, record: dict | None = None) -> list[Check]:
    """The second GPU process on a hybrid job: the core's shared memory, judged on its own figure where it counts.

    AGENTS.md rule 4 judges "the process's shared GPU memory"; a hybrid job has two processes doing GPU work, and the
    worker's block does not see the core's. The board already treats the core's share as a red that gates a cell
    (Z-251's second red: 1,278/1,252 MB against the floor, filed as Z-268), so this applies that red to my records
    rather than letting "judged spill 0.0" describe only half the machine. Argon's msg-096 section 4 settles the basis:
    the core is judged on its own `device_memory` count where the instrument supplies one, and the 80 MB contract
    survives only for an uninstrumented reading, where it is named as a contract bound. The formula is unchanged and
    the check says which figure it judged.
    """
    expect = (row.get("request") or {}).get("expect_engine")
    if expect not in NATIVE_MODES:
        return [check("the core's shared memory is judged beside the worker's", None,
                      "a worker-served route has no second GPU process to judge")]
    core = core_memory_of(receipt, record)
    if not core["present"]:
        return [check("the core's shared memory is judged beside the worker's", False,
                      "the receipt carries neither a core_vram block nor the core's own device_memory line although the "
                      "route is hybrid: the second GPU process's memory is unmeasured, and an unmeasured figure is not zero")]
    excess = core["judged_excess_mb"]
    room = ""
    if core.get("headroom_min_mb") is not None and isinstance(core.get("headroom_min_at"), dict):
        at = core["headroom_min_at"]
        room = (f"; the least card headroom it saw: {core['headroom_min_mb']} MB at {at.get('phase')} step "
                f"{at.get('step')} - the desktop this verdict holds under")
    if core["peak_source"] == "own":
        basis = (f"the core's own reading (its device_memory line): shared peak {core['own_shared_mb']} MB over "
                 f"{core['own_rows']} of {core['own_samples']} samples")
    elif core["counted"] and core["own_shared_mb"] is not None:
        basis = (f"the runner's 5 s counter read higher than the core's own reading ({core['own_shared_mb']} MB at its "
                 f"phase boundaries): peak {core['sampled_shared_mb']} MB, and the larger of the two is the judged figure")
    elif core["counted"]:
        basis = (f"the runner's sampled counters - the core counts but its line carries no system reading: peak "
                 f"{core['sampled_shared_mb']} MB")
    else:
        basis = (f"the runner's sampled counters - an uninstrumented reading (no counted core line): peak "
                 f"{core['sampled_shared_mb']} MB")
    return [check("the core's shared memory is inside the floor plus the contract bound (Z-268's red)",
                  excess is not None and excess <= SPILL_MAX_MB,
                  f"{basis}, against the {SHARED_FLOOR_MB:.0f} MB floor plus at most {CORE_PINNED_CONTRACT_MB:.0f} MB of "
                  f"pinned staging (Z-268's contract bound) -> judged spill {excess} MB{room}"
                  + ("" if excess is None or excess <= SPILL_MAX_MB else
                     "; the worker's own spill can read 0.0 while this stands, which is why both processes are judged"))]


def parse_core_device_memory(text: str) -> dict[str, dict]:
    """The core's own device accounting, per job, from its stderr (Z-267/Z-268's instrument, b3b551e).

    The line is `[core] job <job_id> device_memory {json}` with `counted`, `samples`, `peak_mb`, `os`, `adapter` and a
    timeline. This is the core's own answer to "what did you ask the device for", which Argon's msg-095 section 3 puts
    beside the system's count in the judged invariants: the WDDM counters say what the OS booked, this says what the
    plugin allocated. The harness starts the core and owns its stderr, so it can attach both to the same job.
    """
    found: dict[str, dict] = {}
    match = re.compile(r"\[core\] job (?P<job>\S+) device_memory (?P<payload>\{.*\})\s*$")
    for line in (text or "").splitlines():
        hit = match.search(line)
        if not hit:
            continue
        try:
            payload = json.loads(hit.group("payload"))
        except ValueError:
            continue
        if isinstance(payload, dict):
            found[hit.group("job")] = payload
    return found


def core_device_checks(receipt: dict, record: dict | None, row: dict | None = None) -> list[Check]:
    """The core's own report beside the system's count, or a named absence - and the core judged on its own figure.

    `counted: true` is accepted and then judged: its own peak is the core's device figure (the cell judge's rule, and
    Argon's msg-096 section 4), held against the same dedicated cap as the worker's, with the runner's 5 s counter
    named beside it because the two measure different things. `counted: false` is a refusal: a core that has the
    instrument and declines to use it is not judged by the contract bound standing in for a measurement. An absent
    line is a SKIP that names the contract bound as the uninstrumented fallback.
    """
    payload, absence = core_device_for(receipt, record)
    if payload is None:
        return [check("the core's own device accounting is beside the system's count", None,
                      f"{absence}: the system's counters are the only figure on this receipt, so the core is judged by "
                      f"the {CORE_PINNED_CONTRACT_MB:.0f} MB contract bound (an uninstrumented reading)")]
    counted = payload.get("counted")
    if counted is not True:
        return [check("the core's own device accounting is beside the system's count", False,
                      f"the core reports counted={counted!r}, samples={payload.get('samples')}, peak "
                      f"{payload.get('peak_mb')} MB - it declined to count, so its own figure is absent; an instrumented "
                      f"core that declines is refused, not judged by the contract bound")]
    own = core_own_reading(payload)
    peak = own["plugin_peak_mb"]
    cap = float((row.get("bars") or {}).get("dedicated_peak_mb_max") or DEDICATED_CAP_MB) if isinstance(row, dict) else DEDICATED_CAP_MB
    cv = receipt.get("core_vram") if isinstance(receipt.get("core_vram"), dict) else {}
    figures = {name: value for name, value in (("its own count", peak), ("the 5 s sampled counter", _number(cv.get("peak_dedicated_mb"))))
               if value is not None}
    return [check("the core's own device accounting is beside the system's count", True,
                  f"the core reports counted=true, samples={payload.get('samples')}, peak {peak} MB - its own count of "
                  f"what it asked the device for"),
            check(f"the core's dedicated peak is inside the {cap:.0f} MB cap, on its own figure",
                  bool(figures) and max(figures.values()) <= cap,
                  (", ".join(f"{name} {value} MB" for name, value in figures.items()) if figures else
                   "the core reports counted=true but carries no numeric peak_mb")
                  + f" (cap {cap:.0f} MB)")]


def cpu_load_of(receipt: dict) -> dict:
    """The machine's load while the run happened, as the receipt's own stamp records it (Z-200).

    The standing rule is that a step time without its stamp is not quotable; this keeps the stamp's *numbers* in the
    statistical record too, so a reader can see whether a sample was taken on a quiet machine or beside something that
    was not invited - the difference between a distribution and a distribution taken under a runaway process.
    """
    windows = nested(receipt, "conditions", "cpu_load", "windows")
    during = windows.get("during_job") if isinstance(windows, dict) and isinstance(windows.get("during_job"), dict) else {}
    before = windows.get("before_dispatch") if isinstance(windows, dict) and isinstance(windows.get("before_dispatch"), dict) else {}
    return {"during_mean_pct": during.get("mean_pct"), "during_max_pct": during.get("max_pct"),
            "before_dispatch_mean_pct": before.get("mean_pct"),
            "samples": nested(receipt, "conditions", "cpu_load", "samples")}


def cpu_quotable(receipt: dict) -> tuple[bool, str]:
    """A step time without its machine-load stamp is not quotable (msg-031; Z-200). The stamp names its own absence."""
    stamp = nested(receipt, "conditions", "cpu_load")
    if not isinstance(stamp, dict) or not stamp:
        return False, "the receipt carries no conditions.cpu_load stamp"
    if stamp.get("schema") != "zethus.cpu_load/1":
        return False, f"conditions.cpu_load is not a zethus.cpu_load/1 stamp ({stamp.get('schema')!r})"
    if stamp.get("error"):
        return False, f"the sampler did not start: {stamp['error']}"
    windows = stamp.get("windows") if isinstance(stamp.get("windows"), dict) else {}
    during = windows.get("during_job") if isinstance(windows.get("during_job"), dict) else {}
    if not isinstance(during.get("mean_pct"), (int, float)):
        return False, "the stamp carries no during_job window, so the load the run saw is not on the receipt"
    return True, f"during_job mean {during['mean_pct']} % max {during.get('max_pct')} % over {stamp.get('samples')} samples"


# ============================================================================================================ gate 14


DISPATCH_LINE = re.compile(r"^\s*\[dispatch\]\s+job\s+(?P<job>\S+?):", re.M)
RECEIPT_LINE = re.compile(r"^\s*receipt:\s*(?P<path>.+?)\s*$", re.M)
END_TO_END_LINE = re.compile(r"end-to-end\s+(?P<value>[0-9]+\.[0-9]+)\s+s")


def printed_job_id(stdout_text: str) -> str | None:
    matches = DISPATCH_LINE.findall(stdout_text or "")
    return matches[-1] if matches else None


def printed_receipt_path(stdout_text: str) -> str | None:
    matches = RECEIPT_LINE.findall(stdout_text or "")
    return matches[-1] if matches else None


def printed_end_to_end(stdout_text: str) -> float | None:
    matches = END_TO_END_LINE.findall(stdout_text or "")
    return float(matches[-1]) if matches else None


def gate14_tie(receipt: dict, receipt_path: str | None, started: float, finished: float, stdout_text: str,
               claimed: list[str], stale_names: tuple[str, ...] = (),
               preserved: tuple[str, ...] = ()) -> tuple[bool | None, str]:
    """gate 14 for one run-pair: does the receipt on disk belong to this run, and only this run?

    Returns (True tied, False refused, None cannot show). Every applicable fact that fails refuses the pair; a pair
    with no positive identity fact (job id from two programs, or a preserved byte copy, or the printed figure) is
    None even when the window matches - see the module docstring for why the window alone cannot tie a run here.
    """
    held: list[str] = []
    broken: list[str] = []
    identity = 0
    base = os.path.basename(str(receipt_path).replace("\\", "/")) if receipt_path else ""
    if base and any(base == str(name).replace("\\", "/").split("/")[-1] for name in stale_names):
        broken.append("the run's own output lists this file as stale: the job did not write it")

    observed = printed_job_id(stdout_text)
    reported = receipt.get("job_id")
    if observed and isinstance(reported, str) and reported:
        if observed == reported:
            identity += 1
            held.append(f"job id {reported} is both what the runner dispatched and what the receipt reports")
        else:
            broken.append(f"the runner dispatched {observed} but the receipt reports {reported}")
    elif not reported:
        broken.append("the receipt carries no job_id, so its own run cannot be named")

    printed = printed_end_to_end(stdout_text)
    stored = end_to_end_s(receipt)
    if printed is not None and stored is not None:
        if abs(printed - stored) <= PRINTED_TOLERANCE:
            identity += 1
            held.append(f"the runner printed end-to-end {printed:.2f} s and the receipt stores {stored:.2f} s")
        else:
            broken.append(f"the runner printed end-to-end {printed:.2f} s but the receipt stores {stored:.2f} s")
    elif printed is not None and stored is None:
        broken.append("the runner printed an end-to-end figure the receipt does not store")

    for copy in preserved:
        try:
            if receipt_path and Path(copy).read_bytes() == Path(receipt_path).read_bytes():
                identity += 1
                held.append(f"byte-equal to the preserved copy {os.path.basename(copy)}")
                break
        except OSError:
            continue

    written = None
    try:
        written = Path(str(receipt_path)).stat().st_mtime
    except OSError:
        broken.append("the receipt path does not exist on disk")
    if written is not None:
        low, high = started - WINDOW_SLACK_S, finished + WINDOW_SLACK_S
        if low <= written <= high:
            held.append(f"written inside the run's window ({_clock(written)} in {_clock(low)} to {_clock(high)})")
        else:
            broken.append(f"written {_clock(written)}, outside the run's window {_clock(low)} to {_clock(high)}")

    key = _normpath(receipt_path)
    if key and key in claimed:
        broken.append(f"the file {os.path.basename(key)} already served another run of this set - one file cannot be two runs' set")

    if broken:
        return False, "; ".join(broken)
    if identity == 0:
        return None, ("no job id, no printed end-to-end figure and no preserved copy: the window alone cannot show that this "
                      "is this run's file at run granularity (the next run's slack reaches into the previous one)")
    return True, "; ".join(held)


def _normpath(path: str | None) -> str:
    if not path:
        return ""
    try:
        return str(Path(path).resolve()).lower()
    except OSError:
        return str(path).lower()


def _clock(epoch: float) -> str:
    return datetime.fromtimestamp(epoch).strftime("%H:%M:%S")


# ============================================================================================================ judging


@dataclasses.dataclass
class Check:
    name: str
    ok: bool | None
    detail: str = ""


def check(name: str, ok: bool | None, detail: str = "") -> Check:
    return Check(name, ok, detail)


def request_identity(receipt: dict, row: dict) -> list[Check]:
    """The receipt's request block against the frozen request, on the fields both carry and the route reads.

    negative_prompt is excluded for the reason Z-241's check states: a route that never reads one records the
    gateway's family default ("blurry, low quality, artifacts, watermark") whatever the request asked, so comparing
    it would refuse every honest run. The frozen baseline's ``negative_prompt: ""`` is still the request that is sent.
    """
    req = row["request"]
    seen = receipt.get("request") if isinstance(receipt.get("request"), dict) else {}
    checks: list[Check] = []
    pairs = [("model_id", req.get("model_id"), seen.get("model_id")),
             ("prompt", req.get("prompt"), seen.get("prompt")),
             ("resolution", req.get("resolution"), seen.get("resolution")),
             ("steps", req.get("steps"), seen.get("steps")),
             ("seed", req.get("seed"), seen.get("seed"))]
    if req.get("frames") is not None:
        pairs.append(("frames", req.get("frames"), seen.get("frames")))
    for name, want, got in pairs:
        if got is None:
            checks.append(check(f"request.{name} on the receipt", None, "not carried by this route's receipt - not judged"))
        else:
            checks.append(check(f"request.{name} is the frozen workload's", str(want) == str(got), f"want {want!r}, receipt {got!r}"))
    return checks


# A completed job's receipt cannot carry a cancel leg's number: cancel_latency_ms belongs to a cancelled job, and the
# cancel proof is the drain's (Z-256's leg, and Z-251/Z-253 ask for their own). The baselines' `claim.receipt_fields`
# name it, so the suite names the exclusion instead of failing every honest run on it.
NOT_ON_A_COMPLETED_JOB = {
    "cancel_latency_ms": "a cancel latency is a cancelled job's number; this set runs completed jobs, and the cancel leg "
                         "is Z-256's and the cells' own drain proof",
}
ROUTE_MODES = ("native", "python_compatibility", "not_used")


def claim_field_checks(receipt: dict, claim: dict) -> list[Check]:
    """Every receipt field the frozen claim names, present; the ones a completed job cannot carry, named as scoped out."""
    named = list(claim.get("receipt_fields") or ["execution_mode", "component_routes", "kernel_ids", "vram_shared_mb", "phases"])
    missing = [field for field in named if field not in receipt and field not in NOT_ON_A_COMPLETED_JOB]
    scoped = [field for field in named if field in NOT_ON_A_COMPLETED_JOB]
    detail = (f"missing {missing}" if missing else f"{len(named) - len(scoped)} of {len(named)} present")
    if scoped:
        detail += "; scoped out: " + "; ".join(f"{field} ({NOT_ON_A_COMPLETED_JOB[field]})" for field in scoped)
    return [check("the receipt carries every field the frozen claim names", not missing, detail)]


def component_route_checks(receipt: dict, route_entry: dict | None) -> list[Check]:
    """The receipt's component routes against the route table's own hybrid split: no silent worker fallback.

    A "hybrid" job that quietly served the transformer from the Python worker is not this cell, whatever its speed;
    and a component the route table says the worker owns must read as the worker's, not travel through the core.
    """
    routes = receipt.get("component_routes")
    if not isinstance(routes, dict) or not routes:
        return [check("the receipt publishes its component routes", False,
                      "no component_routes block: a hybrid claim cannot say who did the work")]
    unknown = {name: mode for name, mode in routes.items() if mode not in ROUTE_MODES}
    hybrid = list((route_entry or {}).get("hybrid_components") or [])
    checks = [check("no component reports a route outside the vocabulary", not unknown,
                    f"{unknown} not in {ROUTE_MODES}" if unknown else f"{len(routes)} components, all in vocabulary")]
    if hybrid:
        wrong = {name: routes.get(name) for name in hybrid if routes.get(name) != "python_compatibility"}
        checks.append(check(f"every hybrid component the route entry names ({', '.join(hybrid)}) is served by the worker",
                            not wrong, f"{wrong}" if wrong else ", ".join(f"{name}=python_compatibility" for name in hybrid)))
    else:
        checks.append(check("the route entry's hybrid components are the worker's", None,
                            "the route entry names no hybrid components, so there is no worker half to check"))
    native_count = sum(1 for mode in routes.values() if mode == "native")
    checks.append(check("the core serves at least one component", native_count > 0,
                        f"{native_count} native component(s); a 'hybrid' job that ran entirely in Python is not the cell"))
    if "transformer" in routes:
        checks.append(check("the transformer is the core's", routes.get("transformer") == "native",
                            f"transformer={routes.get('transformer')!r}"))
    return checks


def runner_contract(path: Path) -> dict:
    """The parts of run_generation_test.py this suite depends on, read from its source without importing it.

    Two dependencies, both other lanes' file: the flags `LiveRunner.argv` emits must exist (a rename would make every
    run die at argument parsing), and the three lines gate 14's ties are parsed from must still be printed (the dispatch
    line, the receipt path, the end-to-end figure). A drift in either is caught here, before the card is used, instead
    of as a run that cannot be tied to its receipt.
    """
    out: dict[str, Any] = {"flags": set(), "prints": {}, "error": None}
    try:
        source = path.read_text(encoding="utf-8")
    except OSError as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
        return out
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        out["error"] = f"SyntaxError: {exc}"
        return out
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
            for arg in node.args:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.startswith("--"):
                    out["flags"].add(arg.value)
    out["prints"] = {
        "dispatch": "[dispatch] job " in source,
        "receipt": "  receipt: " in source,
        "end_to_end": "end-to-end " in source,
    }
    return out


def runner_contract_checks(root: Path, rows: list[dict]) -> list[Check]:
    """The suite's two dependencies on the runner, against the four rows' own argv."""
    script = root / "tools" / "ops" / "run_generation_test.py"
    contract = runner_contract(script)
    if contract["error"]:
        return [check("the runner's contract is readable", None,
                      f"{script}: {contract['error']} - the set cannot check what it will send it")]
    wanted: set[str] = {"--base", "--model", "--prompt", "--negative", "--resolution", "--steps", "--seed",
                        "--timeout", "--tag", "--frames", "--expect-engine", "--expect-audio"}
    for row in rows:
        if (row.get("request") or {}).get("cfg") is not None:
            wanted.add("--cfg")
    missing = sorted(flag for flag in wanted if flag not in contract["flags"])
    prints = contract["prints"]
    broken_prints = sorted(name for name, present in prints.items() if not present)
    return [
        check("the runner offers every flag this suite sends", not missing,
              f"missing {missing} from run_generation_test.py's argparse" if missing else
              f"all {len(wanted)} flags present ({', '.join(sorted(wanted))})"),
        check("the runner still prints the three lines gate 14 parses", not broken_prints,
              f"missing {broken_prints} - the dispatch line, the receipt path and the end-to-end figure are the ties"
              if broken_prints else "dispatch line, receipt path and end-to-end figure all still printed"),
    ]


def stack_interpreter_info(python: str | Path, timeout: float = 120.0) -> dict:
    """What the interpreter that will run the gateway and the worker actually is.

    `start_backend.ps1` prefers `ZETHUS_PYTHON`, then `backend/.venv`, then PATH - so the harness must name the one the
    cell's baselines were read on, not the interpreter this suite happens to run under (the suite needs only the stdlib;
    the stack needs the ROCm build of torch). Z-264 is the live case: `backend/.venv` is a *different* torch build from
    the qualified one, and Phase-5 sessions name the qualified env explicitly until the baselines are re-read on the venv.
    A stack interpreter without torch is refused before the stack starts rather than as a gateway that dies on import.
    """
    path = Path(str(python))
    info: dict[str, Any] = {"path": str(path), "exists": path.is_file(), "torch": None, "hip": None, "error": None}
    if not info["exists"]:
        info["error"] = "no such interpreter"
        return info
    code = ("import json,torch;print(json.dumps({'torch':torch.__version__,"
            "'hip':getattr(torch.version,'hip',None),'file':getattr(torch,'__file__',None)}))")
    try:
        proc = subprocess.run([str(path), "-c", code], capture_output=True, text=True, timeout=timeout)
    except Exception as exc:                                    # noqa: BLE001 - an interpreter that cannot be asked is a finding
        info["error"] = f"{type(exc).__name__}: {exc}"
        return info
    if proc.returncode != 0:
        info["error"] = ((proc.stderr or proc.stdout or "").strip().splitlines() or ["exit %d" % proc.returncode])[-1][:300]
        return info
    try:
        payload = json.loads((proc.stdout or "").strip().splitlines()[-1])
        info.update({"torch": payload.get("torch"), "hip": payload.get("hip"), "torch_file": payload.get("file")})
    except (ValueError, IndexError) as exc:
        info["error"] = f"unreadable answer: {exc}"
    return info


def stack_interpreter_check(info: dict) -> Check:
    """The stack interpreter verdict: a **HIP** build of torch, with both versions on the record.

    Torch alone is not enough, and this machine proves it: the system Python carries `torch 2.13.0+cpu` (HIP None), which
    is the trap start_backend.ps1 warns about. A CPU build would measure a different engine than the cell's baselines.
    """
    hip = info.get("hip")
    detail = f"{info.get('path')}: torch {info.get('torch')}, HIP {hip}"
    if info.get("error"):
        return check("the stack's interpreter carries a HIP build of torch", False, f"{info.get('path')}: {info['error']}")
    if not info.get("torch"):
        return check("the stack's interpreter carries a HIP build of torch", False, f"{detail} - no torch at all")
    if not hip:
        return check("the stack's interpreter carries a HIP build of torch", False,
                     f"{detail} - a CPU build: the cell's baselines are a ROCm build's, so this stack would measure a "
                     f"different engine (start_backend.ps1's warning, measured here)")
    return check("the stack's interpreter carries a HIP build of torch", True, detail)


def applied_profile_check(reported: int | None, wanted: int | None, kind: str) -> Check:
    """The gateway's applied memory profile against the plan's per-kind default.

    An unreported profile is a refusal, not a skip: the cells' memory state cites a Profile 4 trace, and a claim cannot
    stand on a profile nobody reported.
    """
    if reported is None:
        return check(f"the applied memory profile is {wanted} for a {kind} workload", False,
                     "the gateway's health reports no applied memory profile, so the set cannot show which profile ran - "
                     "a memory claim needs the profile it rests on")
    return check(f"the applied memory profile is {wanted} for a {kind} workload", reported == wanted,
                 f"health.limits.memory_profile = {reported!r} (the plan says {wanted!r})")


def memory_trace_checks(receipt: dict) -> list[Check]:
    """The memory behaviour the Profile 4 claim cites has to be *on* the receipt, not inferred from a peak.

    The plan's wording is "zero shared spill and the same Profile 4 behavior" (2.2), and the cells' memory_verified
    asks for a "Profile 4 trace". Phase vocabularies differ by family (the h3 baseline requires prestage/poststage where
    the receipt's trace narrates cold_load/text_encode/denoise), so this does not map one to the other - it requires the
    trace itself: a timeline of the shared figures, a phase sequence, a successful sample count, and a dedicated peak.
    A receipt missing them cannot be cited as a memory trace whatever its peak was.
    """
    vram = receipt.get("vram") if isinstance(receipt.get("vram"), dict) else {}
    timeline = vram.get("shared_timeline") or []
    phases = vram.get("phases") or []
    samples = vram.get("samples")
    peak = vram.get("peak_dedicated_mb")
    missing = [name for name, present in (("shared_timeline", bool(timeline)), ("phases", bool(phases)),
                                          ("peak_dedicated_mb", isinstance(peak, (int, float))),
                                          ("samples", isinstance(samples, int) and samples > 0)) if not present]
    return [check("the receipt carries the memory trace the Profile 4 claim cites", not missing,
                  f"missing {missing} from the vram block" if missing else
                  f"{len(timeline)} timeline row(s), {len(phases)} phase(s), {samples} samples, peak {peak} MB dedicated")]


def judge_run(record: dict, row: dict, receipts_root: Path = ROOT, *, claim: dict | None = None,
              route_entry: dict | None = None) -> list[Check]:
    """Every condition one run must meet to enter the statistic."""
    receipt = record.get("receipt") or {}
    checks: list[Check] = []
    checks.append(check("the run exited 0", record.get("exit_code") == 0, f"exit {record.get('exit_code')}"))
    checks.append(check("the job completed and its verdict is PASS", receipt.get("verdict") == "PASS" and receipt.get("outcome") == "job_completed",
                        f"verdict {receipt.get('verdict')!r} outcome {receipt.get('outcome')!r}"))
    expect = (row.get("request") or {}).get("expect_engine")
    if expect:
        checks.append(check(f"the run is the {expect} route the cell claims", receipt.get("execution_mode") == expect,
                            f"execution_mode {receipt.get('execution_mode')!r}"))
        checks.extend(claim_field_checks(receipt, claim or {}))
        checks.extend(component_route_checks(receipt, route_entry))
    spill = record.get("spill") or spill_of(receipt)
    judged, raw = spill.get("judged_mb"), spill.get("raw_process_mb")
    checks.append(check("the memory law is measurable on this run", bool(spill.get("complete")),
                        f"judged {judged} MB, raw {raw} MB, {spill.get('samples')} samples"
                        if spill.get("complete") else
                        "the receipt carries no raw shared figure or no successful VRAM sample: its spill is unmeasured, "
                        "not zero (Z-211/E14)"))
    checks.append(check("judged shared spill is 0.0 MB", judged == SPILL_MAX_MB,
                        f"spill {judged} MB (raw {raw} MB, pinned held {spill.get('pinned_held_mb')} MB, allowance "
                        f"{spill.get('allowance_mb')} MB, floor {spill.get('floor_mb')} MB, {spill.get('accounting')} accounting)"
                        + ("" if judged == SPILL_MAX_MB or judged is None else " - the raw figure never stands in for the judged one")))
    busy = spill.get("dedicated_peak_mb")
    cap = float((row.get("bars") or {}).get("dedicated_peak_mb_max") or DEDICATED_CAP_MB)
    checks.append(check("peak dedicated VRAM is inside the cap", isinstance(busy, (int, float)) and busy < cap,
                        f"{busy} MB < {cap:.0f} MB"))
    fin = record.get("finiteness") or latent_finiteness(receipt, receipts_root)
    checks.append(check("no non-finite latent", fin.get("non_finite") is False, f"{fin.get('verified')} verified, {fin.get('unverified')} unverified"))
    checks.append(check("every latent was checked", fin.get("unverified") == 0,
                        f"{fin.get('unverified')} latent(s) could not be read off disk - an unverified latent is not a finite one"))
    quotable, why = cpu_quotable(receipt)
    # Not a pass and not a failure: a run whose machine-load stamp is missing is excluded and recorded as such. The
    # set's own bar (at least five quotable measured runs) is what refuses an unquotable distribution.
    checks.append(check("the step time is quotable (its machine-load stamp is on the receipt)", True if quotable else None, why))
    checks.extend(memory_trace_checks(receipt))
    checks.extend(core_memory_checks(receipt, row, record))
    checks.extend(core_device_checks(receipt, record, row))
    checks.extend(desktop_checks(receipt))
    # The speed metric's own provenance: the engine's denoise phase total, never the span or an all-step-events mean.
    metric_value, metric_why = denoise_metric(receipt)
    checks.append(check("the denoise figure is the engine's denoise phase total", metric_value is not None, metric_why))
    checks.extend(request_identity(receipt, row))
    tie = record.get("tie") or {}
    checks.append(check("gate 14: the set is this run's", tie.get("held") is True, str(tie.get("detail") or "no tie recorded")))
    return checks


def _ok(entry: Any) -> bool | None:
    """A check's verdict, whether it is a Check or the dict a record stores."""
    return entry.ok if isinstance(entry, Check) else (entry or {}).get("ok")


def _name(entry: Any) -> str:
    return entry.name if isinstance(entry, Check) else str((entry or {}).get("name", "?"))


def _detail(entry: Any) -> str:
    return entry.detail if isinstance(entry, Check) else str((entry or {}).get("detail", ""))


def judge_set(plan: dict, row: dict, baseline: dict, records: list[dict], conditions: dict,
              receipts_root: Path = ROOT) -> dict:
    """The distribution's verdict. Pure: it reads the records, the frozen baseline and the plan, never the card."""
    bars = plan["bars"]
    warmups = [r for r in records if r.get("kind") == "warmup"]
    measured = [r for r in records if r.get("kind") == "measured"]
    quotable = [r for r in measured if r.get("quotable")]
    series = [r["figures"]["denoise_ms"] for r in quotable if isinstance(nested(r, "figures", "denoise_ms"), (int, float))]
    steady = [r["figures"]["steady_step_ms"] for r in quotable if isinstance(nested(r, "figures", "steady_step_ms"), (int, float))]

    checks: list[Check] = []
    for name, value in conditions.items():
        # A condition that could not be evaluated stays SKIP: turning it into a failure would refuse an honest set for
        # something nobody measured, and turning it into a pass is the silent path this project keeps closing.
        ok = value.get("ok")
        checks.append(check(f"condition: {name}", None if ok is None else bool(ok), str(value.get("detail", ""))))

    checks.append(check(f"exactly {bars['warmups_exact']} warm-ups were run", len(warmups) == bars["warmups_exact"],
                        f"{len(warmups)} warm-ups"))
    checks.append(check(f"at least {bars['min_measured_runs']} measured runs were attempted", len(measured) >= bars["min_measured_runs"],
                        f"{len(measured)} measured, {len(quotable)} quotable"))
    unquotable_warmups = [f"warm-up {r.get('index')}" for r in warmups if not r.get("quotable")]
    # A warm-up cannot be replaced by a spare the way a measured run can, and the steady-at-start ratio is judged on
    # the first one: without its stamp the set cannot show it started steady, so the set is refused rather than
    # silently short of evidence.
    checks.append(check("every warm-up is quotable", not unquotable_warmups,
                        f"{', '.join(unquotable_warmups)} has no machine-load stamp, so the steady-at-start ratio cannot be judged"
                        if unquotable_warmups else "every warm-up carries its machine-load stamp"))
    checks.append(check(f"at least {bars['min_measured_runs']} quotable measured runs", len(quotable) >= bars["min_measured_runs"],
                        f"{len(quotable)} quotable of {len(measured)} attempted"
                        + (f" ({len(measured) - len(quotable)} excluded for a missing or broken machine-load stamp)"
                           if len(measured) > len(quotable) else "")))
    failing_run_checks = [f"{r.get('kind')}{r.get('index')}: {_name(c)} - {_detail(c)}"
                          for r in (warmups + quotable) for c in r.get("checks", []) if _ok(c) is False]
    checks.append(check("every run that enters the statistic holds its own conditions", not failing_run_checks,
                        ("; ".join(failing_run_checks[:3]) + (f" (+{len(failing_run_checks) - 3} more)" if len(failing_run_checks) > 3 else ""))
                        if failing_run_checks else "every check on every run that counted passed"))

    m = mean(series)
    cv = cv_pct(series)
    checks.append(check("the denoise mean can be computed", m is not None, f"{len(series)} measured values"))
    checks.append(check(f"CV is at most {bars['cv_max_pct']:.1f} %", cv is not None and cv <= float(bars["cv_max_pct"]),
                        f"{cv:.2f} % over {len(series)} runs (population sd / mean)" if cv is not None else "CV cannot be computed from fewer than two runs"))

    first_warmup = denoise_ms(warmups[0]["receipt"]) if warmups and warmups[0].get("receipt") and warmups[0].get("quotable") else None
    if isinstance(first_warmup, (int, float)) and m:
        ratio = first_warmup / m
        checks.append(check(f"steady at start (first warm-up within {STEADY_MARGIN:.2f}x the measured mean)", ratio <= STEADY_MARGIN,
                            f"first warm-up {first_warmup / 1000.0:.2f} s is {ratio:.2f}x the mean {m / 1000.0:.2f} s; above it the set "
                            f"measured the cold ramp, not the steady job"))
    else:
        checks.append(check("steady at start (first warm-up within the margin)", None, "no warm-up figure and measured mean to compare"))

    if row.get("expect_identical_latents"):
        signatures = {tuple(sorted((digests_of(r["receipt"]) or {}).items())) for r in quotable if r.get("receipt")}
        checks.append(check("latents are byte-identical across every measured run", len(signatures) == 1 and all(signatures),
                            f"{len(signatures)} distinct digest set(s) across {len(quotable)} runs"))
    else:
        checks.append(check("latents are byte-identical across every measured run", None,
                            "this workload does not claim identical repeats; finiteness is judged per run instead"))

    ratified = baseline.get("tolerances", {}).get("provisional") is not True
    checks.append(check("the baseline's tolerances are ratified (a speed claim cannot rest on provisional bars)",
                        True if ratified else None,
                        "tolerances are ratified" if ratified else
                        "the baseline still says \"provisional\": true, so the numbers are recorded and NO speed claim is made "
                        "until a plan-12.3 baseline update ratifies them (Argon's)"))
    claim = baseline.get("claim") or {}
    checks.append(check("the plan's bar is the frozen baseline's own bar",
                        claim.get("cv_max_percent") == bars["cv_max_pct"] and claim.get("warmup_runs") == bars["warmups_exact"]
                        and claim.get("measured_runs_min") == bars["min_measured_runs"],
                        (f"the baseline carries no claim block at all, so no frozen bar can judge this row"
                         if not claim else
                         f"baseline claim: CV {claim.get('cv_max_percent')} %, {claim.get('warmup_runs')} warm-ups, "
                         f"{claim.get('measured_runs_min')} measured; plan: CV {bars['cv_max_pct']} %, {bars['warmups_exact']} warm-ups, "
                         f"{bars['min_measured_runs']} measured")))

    failed = [c for c in checks if c.ok is False]
    if failed:
        verdict = "FAILED"
    elif len(quotable) < int(bars["min_measured_runs"]) or len(series) < 2:
        verdict = "INCOMPLETE"
    elif not ratified:
        verdict = "MEASURED_NOT_CLAIMABLE"
    else:
        verdict = "QUALIFIED"

    drift = None
    if len(series) >= 2 and series[0]:
        drift = 100.0 * (series[-1] - series[0]) / series[0]
    stats = {
        "runs_attempted": len(measured), "runs_quotable": len(quotable), "warmups": len(warmups),
        "metric": plan["metrics"]["primary"],
        "metric_source": "timing.denoise_ms (the engine's denoise phase total, merged from result.timing)",
        "secondary_note": ("steady_step_ms is recorded for continuity with the older vocabulary and is NOT judged: it is "
                           "over every step_progress event, so it includes the text encoder's layers and the VAE's tiles "
                           "(14 events for a 4-step job on the Z-247 recipe; Z-262). denoise_span_s is refused outright - "
                           "it runs from the first text layer to the last VAE tile."),
        "cv_definition": plan["metrics"]["cv_definition"],
        "denoise_ms": series, "denoise_mean_ms": m, "denoise_sd_ms": population_sd(series), "cv_pct": cv,
        "denoise_min_ms": min(series) if series else None, "denoise_max_ms": max(series) if series else None,
        "steady_step_ms": steady, "steady_step_mean_ms": mean(steady),
        "first_warmup_ms": first_warmup,
        "first_warmup_ratio": (first_warmup / m) if (isinstance(first_warmup, (int, float)) and m) else None,
        "drift_first_to_last_pct": drift,
        "judged_spill_max_mb": max([r["spill"]["judged_mb"] for r in records if nested(r, "spill", "judged_mb") is not None], default=None),
        "raw_shared_max_mb": max([r["spill"]["raw_process_mb"] for r in records if nested(r, "spill", "raw_process_mb") is not None], default=None),
        "raw_is_not_the_judged_figure": True,
        "load_during_mean_pct": [nested(r, "load", "during_mean_pct") for r in quotable],
        "load_during_max_pct": max([nested(r, "load", "during_max_pct") for r in quotable
                                    if isinstance(nested(r, "load", "during_max_pct"), (int, float))], default=None),
        "load_note": ("the machine's load during each quotable run, as the receipt's own stamp records it; the sample's "
                      "step times are quotable only because these exist, and they are printed here so the condition the "
                      "distribution was taken under is readable beside its CV"),
        "core_shared_peak_mb": max([nested(r, "core_memory", "peak_shared_mb") for r in records
                                    if isinstance(nested(r, "core_memory", "peak_shared_mb"), (int, float))], default=None),
        "core_device_peak_mb": max([nested(v, "peak_mb") for r in records
                                    for v in (r.get("core_device") or {}).values()
                                    if isinstance(nested(v, "peak_mb"), (int, float))], default=None),
        "core_device_counted_runs": sum(1 for r in records if any(v.get("counted") is True for v in (r.get("core_device") or {}).values())),
        "core_own_reading_runs": sum(1 for r in records if nested(r, "core_memory", "peak_source") == "own"),
        "core_headroom_min_mb": min([nested(r, "core_memory", "headroom_min_mb") for r in records
                                     if isinstance(nested(r, "core_memory", "headroom_min_mb"), (int, float))], default=None),
        "desktop_at_dispatch_dedicated_mb": max([nested(r, "desktop", "at_dispatch_dedicated_mb") for r in records
                                                 if isinstance(nested(r, "desktop", "at_dispatch_dedicated_mb"), (int, float))], default=None),
        "desktop_at_dispatch_shared_mb": max([nested(r, "desktop", "at_dispatch_shared_mb") for r in records
                                              if isinstance(nested(r, "desktop", "at_dispatch_shared_mb"), (int, float))], default=None),
        "desktop_named_runs": sum(1 for r in records if nested(r, "desktop", "present") is True),
        "core_judged_excess_max_mb": max([nested(r, "core_memory", "judged_excess_mb") for r in records
                                          if isinstance(nested(r, "core_memory", "judged_excess_mb"), (int, float))], default=None),
        "memory_scope": {
            "judged_worker_figure": "the worker's vram block (peak_shared_spill_mb: raw minus pinned minus the floor)",
            "judged_core_figure": ("the core's own device_memory line where it counts - its count of asked-for device "
                                   "memory and its own system readings, per phase boundary and denoise step; the "
                                   "runner's 5 s counters otherwise"),
            "core_contract_bound": (f"Z-268's {CORE_PINNED_CONTRACT_MB:.0f} MB contract bound (a 4 x 16 MiB staging ring "
                                    f"plus 16 MiB pageable pieces) is the pinned term the shared judgement subtracts; it "
                                    f"is a bound, not a measurement, and the check names it as one"),
            "uninstrumented": ("a core that logs no count (built before b3b551e) is judged by the contract bound and the "
                               "check says the reading is uninstrumented; a core that reports counted=false is refused"),
            "desktop_named": ("a memory verdict names the desktop it was measured under: the adapter-wide footprint at "
                              "dispatch and the core's least headroom ride the record (msg-096 section 4)"),
            "does_not_cover": ["the vendor libraries' own workspaces", "any other process on the card (dwm, the Studio)"],
            "consequence": ("a memory_verified claim on a hybrid cell rests on both figures; where the core counted, its "
                            "own figure is the one judged, and where it did not the contract bound is named as a bound"),
        },
    }
    return {"verdict": verdict, "checks": checks, "stats": stats, "reasons": [f"{c.name}: {c.detail}" for c in failed]}


# ============================================================================================================ adapters


@dataclasses.dataclass
class RunResult:
    exit_code: int
    receipt_path: str | None
    receipt: dict | None
    stdout_text: str
    log_path: str | None
    timed_out: bool = False


class SystemClock:
    def now(self) -> float:
        return time.time()

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)

    def iso(self, epoch: float | None = None) -> str:
        return datetime.fromtimestamp(self.now() if epoch is None else epoch).astimezone().isoformat(timespec="seconds")


class LiveHost:
    def __init__(self, root: Path, disk_path: Path):
        self.root, self.disk_path = root, disk_path

    def free_ram_mb(self) -> float:
        import psutil
        return psutil.virtual_memory().available / (1024 * 1024)

    def free_disk_mb(self) -> float:
        return shutil.disk_usage(self.disk_path).free / (1024 * 1024)

    def staging_dirs(self) -> int:
        staging = self.root / "Temp" / "ipc_staging"
        return len([p for p in staging.glob("zethus_job_*") if p.is_dir()]) if staging.is_dir() else 0

    def pending_jobs(self) -> int:
        pending = self.root / "Temp" / "gpu_jobs" / "pending"
        return len(list(pending.glob("*.json"))) if pending.is_dir() else 0

    def lease_holder(self) -> dict | None:
        try:
            data = json.loads((self.root / "Temp" / "gpu.lock").read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {"agent": "unreadable"}
        except FileNotFoundError:
            return None
        except Exception:                                        # noqa: BLE001
            return {"agent": "unreadable"}


class LiveStack:
    """The core and the gateway of one set, started the way release_session.ps1 and soak.py start them: core, then gateway.

    The lease is NOT taken here: the daemon that filed the job holds it, and this refuses to start a stack without
    ``ZETHUS_GPU_LEASE_HELD=1`` in the environment, because a hand-set flag is the 2026-10-29 failure (msg-035).
    """

    def __init__(self, root: Path, python: str, base: str, core_bin: Path | None, ckpts_dir: str | None, log_dir: Path,
                 stack_python: str | None = None):
        self.root, self.python, self.base = root, python, base.rstrip("/")
        # The interpreter the gateway and the worker run under, which is not necessarily the one this suite runs under:
        # `start_backend.ps1` prefers ZETHUS_PYTHON, and the cell's baselines name the torch build (Z-264).
        self.stack_python = stack_python or python
        self.core_bin, self.ckpts_dir, self.log_dir = core_bin, ckpts_dir, log_dir
        self.core: subprocess.Popen | None = None
        match = re.search(r":(\d+)$", self.base)
        self.port = int(match.group(1)) if match else 31100

    def interpreter_info(self) -> dict:
        return stack_interpreter_info(self.stack_python)

    def child_env(self) -> dict[str, str]:
        env = {k: v for k, v in os.environ.items() if not k.upper().startswith("ZETHUS_")}
        held = os.environ.get("ZETHUS_GPU_LEASE_HELD")
        if held != "1":
            raise RuntimeError("ZETHUS_GPU_LEASE_HELD is not 1: the daemon grants the lease, a submitter may not assert it (msg-035)")
        env["ZETHUS_GPU_LEASE_HELD"] = "1"
        env["ZETHUS_PYTHON"] = self.stack_python
        if self.ckpts_dir:
            env["ZETHUS_CKPTS_DIR"] = self.ckpts_dir
        env["TEMP"] = env["TMP"] = env["TMPDIR"] = str(self.root / "Temp")
        env["PYTHONUNBUFFERED"] = "1"
        return env

    def health(self) -> dict | None:
        import urllib.request
        try:
            with urllib.request.urlopen(f"{self.base}/api/v1/system/health", timeout=10) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:                                        # noqa: BLE001
            return None

    def device_memory(self) -> dict[str, dict]:
        """The core's own per-job device accounting, read from the stderr log this harness started it with."""
        log = self.log_dir / "core_stderr.log"
        if not log.is_file():
            return {}
        try:
            return parse_core_device_memory(log.read_text(encoding="utf-8", errors="replace"))
        except OSError:
            return {}

    def listening(self) -> bool:
        import socket
        with socket.socket() as sock:
            sock.settimeout(1.0)
            return sock.connect_ex(("127.0.0.1", self.port)) == 0

    def core_info(self) -> dict:
        if self.core_bin is None:
            return {"built_from": "", "fresh": None, "reason": "no --core-bin given"}
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import core_freshness
        exe = self.core_bin / "zethus-core.exe"
        result = core_freshness.check(exe, self.root)
        return {"exe": str(exe), "built_from": result.built_from, "fresh": result.fresh, "reason": result.reason}

    def preflight(self) -> tuple[bool, str]:
        if self.core_bin is None or not (self.core_bin / "zethus-core.exe").is_file():
            return False, f"no zethus-core.exe in {self.core_bin}"
        if self.listening():
            return False, f"something already listens on port {self.port}; the suite starts its own stack"
        return True, f"port {self.port} is free and {self.core_bin / 'zethus-core.exe'} exists"

    def start(self) -> tuple[bool, str]:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        env = self.child_env()
        core_temp = self.root / "Temp" / "native_core"
        core_temp.mkdir(parents=True, exist_ok=True)
        env["TEMP"] = env["TMP"] = env["TMPDIR"] = str(core_temp)
        for var in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
            env.pop(var, None)
        out = open(self.log_dir / "core_stdout.log", "wb")
        err = open(self.log_dir / "core_stderr.log", "wb")
        self.core = subprocess.Popen([str(self.core_bin / "zethus-core.exe"), "serve", "--backend", "hip", "--plugin-dir", str(self.core_bin)],
                                     stdout=out, stderr=err, env=env, cwd=self.root,
                                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        for _ in range(60):
            time.sleep(1.0)
            if self.core.poll() is not None:
                return False, f"the core exited at once with {self.core.returncode}"
            if "core_ready" in (self.log_dir / "core_stdout.log").read_text(encoding="utf-8", errors="ignore"):
                break
        else:
            return False, "the core did not say core_ready in 60 s"
        genv = self.child_env()
        proc = subprocess.run(["powershell", "-NoProfile", "-File", str(self.root / "tools" / "ops" / "start_backend.ps1")],
                              cwd=self.root, env=genv, capture_output=True, text=True)
        (self.log_dir / "gateway_start.log").write_text(proc.stdout + proc.stderr, encoding="utf-8")
        if proc.returncode != 0:
            return False, f"start_backend.ps1 exited {proc.returncode}"
        for _ in range(120):
            health = self.health()
            if health and health.get("status") == "ok":
                return True, "core ready, gateway healthy"
            time.sleep(1.0)
        return False, "the gateway did not report ok in 120 s"

    def stop(self) -> None:
        try:
            import psutil
            for proc in psutil.process_iter(["pid", "name", "cmdline"]):
                cmd = " ".join(proc.info.get("cmdline") or [])
                if str(proc.info.get("name", "")).lower().startswith("python") and re.search(r"uvicorn app\.main", cmd):
                    subprocess.run(["taskkill", "/PID", str(proc.info["pid"]), "/T", "/F"], capture_output=True)
        except Exception:                                        # noqa: BLE001
            pass
        if self.core is not None and self.core.poll() is None:
            self.core.terminate()
            try:
                self.core.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.core.kill()


class LiveRunner:
    """One run = one run_generation_test.py against the started stack; its receipt is read back from the path it prints."""

    def __init__(self, root: Path, python: str, base: str, env: dict[str, str], log_dir: Path):
        self.root, self.python, self.base, self.env, self.log_dir = root, python, base, env, log_dir
        self.script = root / "tools" / "ops" / "run_generation_test.py"

    def argv(self, row: dict, tag: str) -> list[str]:
        req = row["request"]
        args = [self.python, str(self.script), "--base", self.base, "--model", req["model_id"], "--prompt", req["prompt"],
                "--negative", req.get("negative", ""), "--resolution", req["resolution"], "--steps", str(req["steps"]),
                "--seed", str(req["seed"]), "--timeout", str(int(row["timeout_s"])), "--tag", tag]
        if req.get("frames"):
            args += ["--frames", str(req["frames"])]
        if req.get("cfg") is not None:
            args += ["--cfg", str(req["cfg"])]
        if req.get("expect_engine"):
            args += ["--expect-engine", req["expect_engine"]]
        if req.get("expect_audio"):
            args.append("--expect-audio")
        return args

    def run(self, row: dict, tag: str, timeout_s: float) -> RunResult:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.log_dir / f"{tag}.log"
        try:
            proc = subprocess.run(self.argv(row, tag), cwd=self.root, env=self.env, capture_output=True, text=True,
                                  timeout=timeout_s, encoding="utf-8", errors="replace")
        except subprocess.TimeoutExpired as exc:
            text = exc.stdout if isinstance(exc.stdout, str) else (exc.stdout or b"").decode("utf-8", "replace")
            log_path.write_text(text, encoding="utf-8")
            return RunResult(-1, None, None, text, str(log_path), timed_out=True)
        text = (proc.stdout or "") + (proc.stderr or "")
        log_path.write_text(text, encoding="utf-8")
        path = printed_receipt_path(text)
        receipt = None
        if path and Path(path).is_file():
            try:
                receipt = json.loads(Path(path).read_text(encoding="utf-8"))
            except Exception:                                    # noqa: BLE001
                receipt = None
        return RunResult(proc.returncode, path, receipt, text, str(log_path))


@dataclasses.dataclass
class Env:
    clock: Any
    host: Any
    stack: Any
    runner: Any
    root: Path = ROOT


# ============================================================================================================ the harness


class StatSuite:
    def __init__(self, plan: dict, env: Env, out_dir: Path, *, receipts_root: Path = ROOT, write: bool = True):
        self.plan = plan
        self.plan_sha = plan_hash(plan)
        self.env = env
        self.out_dir = out_dir
        self.receipts_root = receipts_root
        self.write = write
        self.rows = rows_by_id(plan)
        self._interpreter: dict | None = None

    def stack_interpreter(self) -> dict:
        """The stack's interpreter, read once per set (the read imports torch, so it is not repeated)."""
        if self._interpreter is None:
            self._interpreter = self.env.stack.interpreter_info() if hasattr(self.env.stack, "interpreter_info") else {}
        return self._interpreter

    # ------------------------------------------------------------------ preflight
    def preflight(self, row: dict, native_routes: dict | None = None, config_values: dict | None = None) -> list[Check]:
        checks: list[Check] = []
        problems = validate_plan(self.plan)
        checks.append(check("the plan is well formed", not problems, "; ".join(problems[:4]) or f"plan sha256 {self.plan_sha[:16]}"))
        if problems:
            return checks
        checks.append(check("the workload is frozen (the suite runs the cells the soak endures)", row.get("state") == "frozen",
                            f"state {row.get('state')!r}" + ("" if row.get("state") == "frozen" else
                                                              " - a proposed row has not passed its drain run; flip it at drain end with the soak plan")))
        baseline_path = self.env.root / row["baseline"]
        baseline_sha = sha256_file(baseline_path) if baseline_path.is_file() else "missing"
        checks.append(check("the baseline is the file the plan froze against", baseline_sha == row["baseline_sha256"],
                            f"{row['baseline']} sha256 {baseline_sha[:16]}... vs plan {row['baseline_sha256'][:16]}..."))
        checks.append(check("the lease was granted by the daemon (msg-035), not asserted by this process",
                            os.environ.get("ZETHUS_GPU_LEASE_HELD") == "1",
                            f"ZETHUS_GPU_LEASE_HELD={os.environ.get('ZETHUS_GPU_LEASE_HELD')!r}"))
        allowed = set(self.plan["environment"]["allowed"])
        stray = sorted(k for k in os.environ if k.upper().startswith("ZETHUS_") and k.upper() not in allowed)
        checks.append(check("no ZETHUS_* variable beyond the plan's allowance", not stray, ", ".join(stray) or f"allowed: {', '.join(sorted(allowed))}"))

        expect = (row.get("request") or {}).get("expect_engine")
        routes = native_routes if native_routes is not None else read_native_routes(self.env.root / "backend" / "app" / "engine" / "ipc" / "native_routes.json")
        if expect in NATIVE_MODES:
            entry = next((e for e in routes.get("routes", []) if e.get("family") == row["family"]), None)
            minimum = routes.get("minimum_qualification", "e2e_verified")
            state = (entry or {}).get("qualification")
            # A missing or unreadable route table is a refusal, never a "nothing to check": the router's minimum is
            # what keeps a family that has never served a gateway job out of a release claim, and an empty file must
            # not be able to skip it (the soak's own rule, applied here).
            checks.append(check(f"the route entry for {row['family']} is at least {minimum}",
                                bool(routes) and entry is not None and state is not None
                                and state in QUALIFICATION_ORDER and minimum in QUALIFICATION_ORDER
                                and QUALIFICATION_ORDER.index(state) >= QUALIFICATION_ORDER.index(minimum),
                                (f"route qualification {state!r}" if entry else
                                 (f"no route entry for {row['family']} in native_routes.json" if routes else
                                  "native_routes.json could not be read, so no route claim can be checked"))))
            checks.append(check("the route entry is the mode the cell claims", (entry or {}).get("mode") == expect,
                                f"route mode {(entry or {}).get('mode')!r}, cell {expect!r}"))
        else:
            checks.append(check("the route entry is at least the router's minimum", None,
                                "no native route entry is consulted for this workload (the Python worker serves it)"))

        host = self.env.host
        cond = self.plan["conditions"]
        if cond.get("require_queue_empty"):
            pending = host.pending_jobs()
            checks.append(check("the daemon's queue holds nothing else (this job is the one holder)", pending == 0,
                                f"{pending} other job(s) pending"))
        elif cond.get("queue_check") == "record":
            # A pending job does not run *during* this set: the daemon runs one job at a time and holds the lease for
            # the whole set, so the queue is scheduling, not contention. The one-holder proof is the lease row below.
            # It is recorded rather than refused because this suite files one job per workload: refusing on a non-empty
            # queue would make sets 2..4 refuse themselves on their own siblings.
            pending = host.pending_jobs()
            checks.append(check("the daemon's queue is recorded (one holder is proved by the lease, not the queue)", None,
                                f"{pending} job(s) pending at set start; they run before or after this set, never during it"))
        if cond.get("require_one_holder"):
            holder = host.lease_holder()
            checks.append(check("one lease holder, and it is this suite's daemon job",
                                bool(holder) and holder.get("agent") == "gpu-daemon",
                                f"lease holder {holder}" if holder else "no lease holder recorded - not filed through the daemon?"))
        checks.append(check(f"free RAM is above {cond['ram_floor_mb']:.0f} MB", host.free_ram_mb() >= cond["ram_floor_mb"],
                            f"{host.free_ram_mb():.0f} MB free"))
        checks.append(check(f"free disk is above {cond['disk_floor_mb']:.0f} MB", host.free_disk_mb() >= cond["disk_floor_mb"],
                            f"{host.free_disk_mb():.0f} MB free"))
        checks.append(check("no IPC staging directory is left over", host.staging_dirs() == 0, f"{host.staging_dirs()} staging dir(s)"))
        defaults = self.plan["production_defaults"]
        values = config_values if config_values is not None else read_config_values(self.env.root / "backend" / "app" / "config.py")
        wanted = {"MEMORY_PROFILE_IMAGE_DEFAULT": defaults.get("image_profile"), "MEMORY_PROFILE_VIDEO_DEFAULT": defaults.get("video_profile"),
                  "VRAM_SHARED_LIMIT_MB": defaults.get("vram_shared_limit_mb")}
        wrong = [f"{k} is {values.get(k)!r}, the plan says {v!r}" for k, v in wanted.items() if values.get(k) != v]
        checks.append(check("production defaults are the plan's (image Profile 1, video Profile 4, shared limit 0.0)", not wrong,
                            "; ".join(wrong) or "config.py matches"))
        ok, detail = self.env.stack.preflight() if hasattr(self.env.stack, "preflight") else (True, "stack not preflighted")
        checks.append(check("the stack can start here", ok, detail))
        info = self.env.stack.core_info() if hasattr(self.env.stack, "core_info") else {"fresh": None, "reason": "no stack"}
        checks.append(check("the core is built from a commit the tree has", info.get("fresh") is not False,
                            f"built_from {info.get('built_from') or 'unknown'}: {info.get('reason', '')}"))
        # The other lane's file this suite depends on: a fake tree has no runner, so the check is a SKIP there and a
        # real judgement where the runner exists.
        runner_script = self.env.root / "tools" / "ops" / "run_generation_test.py"
        if runner_script.is_file():
            checks.extend(runner_contract_checks(self.env.root, [row]))
        else:
            checks.append(check("the runner offers every flag this suite sends", None,
                                f"no {runner_script} in this tree (a fake environment), so the contract is not checked here"))
        if hasattr(self.env.stack, "interpreter_info"):
            checks.append(stack_interpreter_check(self.stack_interpreter()))
        else:
            checks.append(check("the stack's interpreter carries a HIP build of torch", None, "a fake stack names no interpreter"))
        return checks

    # ------------------------------------------------------------------ one set
    def run_set(self, row: dict) -> dict:
        """Run the distribution for one workload and return its set receipt (also written when ``write`` is set)."""
        plan, env = self.plan, self.env
        warmups, runs = plan["warmups"], plan["runs"]
        out = self.out_dir / row["id"]
        run_dir = out / "runs"
        log_dir = out / "logs"
        if self.write:
            run_dir.mkdir(parents=True, exist_ok=True)
            log_dir.mkdir(parents=True, exist_ok=True)
        started_iso = env.clock.iso()
        checks = self.preflight(row)
        blocked = [c for c in checks if c.ok is False]
        conditions = {c.name: {"ok": c.ok, "detail": c.detail} for c in checks}
        records: list[dict] = []
        abort: str | None = None
        stack_detail = ""
        # The frozen baseline and the route entry are read once, before the first run: every run is judged against the
        # cell's own claim fields and its own hybrid split, not only against the plan.
        baseline = (json.loads((env.root / row["baseline"]).read_text(encoding="utf-8"))
                    if (env.root / row["baseline"]).is_file() else {})
        claim = baseline.get("claim") or {}
        routes = read_native_routes(env.root / "backend" / "app" / "engine" / "ipc" / "native_routes.json")
        route_entry = next((entry for entry in routes.get("routes", []) if entry.get("family") == row.get("family")), None)
        routes_path = env.root / "backend" / "app" / "engine" / "ipc" / "native_routes.json"
        # The route shape is part of what the set validates, so the record names the table it read and the entry it
        # judged against: an entry that moves (Z-251's promotion, a rollback) must not be able to move under the record.
        route_attribution = {"path": "backend/app/engine/ipc/native_routes.json",
                             "sha256": sha256_file(routes_path) if routes_path.is_file() else "missing",
                             "minimum_qualification": routes.get("minimum_qualification"),
                             "entry": route_entry}

        if blocked:
            abort = "preflight refused before the card was touched: " + "; ".join(f"{c.name} ({c.detail})" for c in blocked[:4])
        else:
            ok, detail = env.stack.start()
            stack_detail = detail
            if not ok:
                abort = f"the stack did not start: {detail}"
            else:
                # The applied memory profile, read from the running gateway (health.limits.memory_profile): the only
                # literal "Profile 4" reading a set can take, and it has to be taken while the gateway serves. An
                # unreported profile is a refusal, not a skip: the cells' memory state cites a Profile 4 trace, and a
                # claim cannot stand on a profile nobody reported. The per-run trace checks say what the run carries.
                kind = row.get("kind") or "video"
                wanted_profile = plan["production_defaults"].get("video_profile" if kind == "video" else "image_profile")
                health = env.stack.health() if hasattr(env.stack, "health") else None
                reported = nested(health or {}, "limits", "memory_profile")
                profile_check = applied_profile_check(reported, wanted_profile, kind)
                checks.append(profile_check)
                conditions[profile_check.name] = {"ok": profile_check.ok, "detail": profile_check.detail}
        try:
            if abort is None:
                claimed: list[str] = []
                queue: list[tuple[str, int]] = ([("warmup", i) for i in range(1, warmups + 1)]
                                                + [("measured", i) for i in range(1, runs + 1)])
                spares_left = int(plan["max_extra_runs"])
                spare_number = 0
                quotable_measured = 0
                while queue:
                    kind, number = queue.pop(0)
                    record = self.run_once(row, kind, number, len(records) + 1, claimed, run_dir, log_dir,
                                           claim=claim, route_entry=route_entry)
                    records.append(record)
                    if record.get("receipt_path"):
                        claimed.append(_normpath(record["receipt_path"]))
                    spill_now = nested(record, "spill", "judged_mb")
                    if record.get("aborted"):
                        abort = f"run {record['kind']}{record['index']} ({record['tag']}) aborted: {record.get('abort_reason')}"
                        break
                    if isinstance(spill_now, (int, float)) and spill_now > SPILL_MAX_MB:
                        abort = (f"judged spill {spill_now} MB on run {record['kind']}{record['index']} - a nonzero reading is a bug, "
                                 f"not a tuning knob (AGENTS.md rule 4); the set stops here and files it")
                        break
                    if kind == "measured":
                        clean = record.get("quotable") and all(_ok(c) is not False for c in record.get("checks", []))
                        if clean:
                            quotable_measured += 1
                        elif not record.get("quotable") and spares_left > 0 and quotable_measured < runs:
                            # A spare exists for ONE reason: a run excluded because the machine's load stamp is missing
                            # (someone else's work ran beside it), which a second attempt can genuinely avoid. A run that
                            # failed a judged condition - a spill, the core's share, a digest that moved - is a finding,
                            # and repeating it would spend card time to reproduce the same red.
                            spares_left -= 1
                            spare_number += 1
                            queue.append(("measured", runs + spare_number))
        finally:
            try:
                env.stack.stop()
            except Exception:                                    # noqa: BLE001 - a stop failure must not eat the record
                pass

        baseline = (json.loads((env.root / row["baseline"]).read_text(encoding="utf-8"))
                    if (env.root / row["baseline"]).is_file() else {})
        judged = judge_set(plan, row, baseline, records, conditions, receipts_root=self.receipts_root)
        if abort:
            judged["verdict"] = "FAILED"
            judged["reasons"].insert(0, abort)
        set_receipt = {
            "schema": SCHEMA_SET, "created": env.clock.iso(), "started": started_iso,
            "plan": str(self.plan.get("path") or "tools/baselines/stat_suite_plan.json"),
            "plan_sha256": self.plan_sha,
            "distribution_id": plan["distribution_id"],
            "workload": row["id"], "family": row.get("family"), "cell": row.get("cell"), "state": row.get("state"),
            "baseline": {"path": row["baseline"], "sha256_plan": row["baseline_sha256"],
                         "sha256_now": sha256_file(env.root / row["baseline"]) if (env.root / row["baseline"]).is_file() else "missing",
                         "tolerances_provisional": baseline.get("tolerances", {}).get("provisional") is True},
            "request": row["request"], "warmups": warmups, "runs": runs,
            "verdict": judged["verdict"], "checks": [dataclasses.asdict(c) for c in judged["checks"]],
            "reasons": judged["reasons"], "stats": judged["stats"],
            "conditions": conditions, "stack": stack_detail, "abort": abort,
            "stack_interpreter": self.stack_interpreter(),
            "core": env.stack.core_info() if hasattr(env.stack, "core_info") else {},
            "attribution": attribution(env.root),
            "route": route_attribution,
            # The review affordance, on the record itself rather than in a letter: this set's verdict can be re-derived
            # from the receipts it cites, without the card, and the digest checks prove the files are the ones it read.
            "review": "re-derive this verdict from its cited receipts with: python tools/ops/stat_suite.py --judge <this file>",
            "runs": [self.public_run(r) for r in records],
        }
        if self.write:
            out.mkdir(parents=True, exist_ok=True)
            (out / "set.json").write_text(json.dumps(set_receipt, indent=1) + "\n", encoding="utf-8")
        return set_receipt

    def run_once(self, row: dict, kind: str, number: int, index: int, claimed: list[str],
                 run_dir: Path, log_dir: Path, *, claim: dict | None = None,
                 route_entry: dict | None = None) -> dict:
        env = self.env
        tag = f"stat_{self.plan['distribution_id']}_{row['id']}_{kind}{number}"
        started = env.clock.now()
        result = env.runner.run(row, tag, float(row["timeout_s"]))
        finished = env.clock.now()
        receipt = result.receipt or {}
        receipt_path = result.receipt_path
        record: dict[str, Any] = {
            "schema": SCHEMA_RUN, "workload": row["id"], "kind": kind, "index": number, "run": index, "tag": tag,
            "started": env.clock.iso(started), "finished": env.clock.iso(finished), "wall_s": round(finished - started, 2),
            "exit_code": result.exit_code, "timed_out": bool(result.timed_out),
            "receipt_path": receipt_path, "receipt_sha256": None, "stdout_log": result.log_path,
            "receipt": receipt,
        }
        if receipt_path and Path(str(receipt_path)).is_file():
            record["receipt_sha256"] = sha256_file(Path(str(receipt_path)))
        record["spill"] = spill_of(receipt) if receipt else {"complete": False, "judged_mb": None, "raw_process_mb": None}
        # The core's own device accounting for this job, from the stderr log this harness started it with: the other
        # half of Argon's msg-095 reading (the core's context_memory beside the system's count), read BEFORE the memory
        # judgement so that judgement can rest on the core's own figure where it counted (msg-096 section 4).
        record["core_device"] = ({receipt.get("job_id"): (self.env.stack.device_memory() or {}).get(receipt.get("job_id"))}
                                 if receipt.get("job_id") and hasattr(self.env.stack, "device_memory") else {})
        record["core_device"] = {k: v for k, v in (record["core_device"] or {}).items() if v}
        record["core_memory"] = core_memory_of(receipt, record) if receipt else {"present": False}
        record["desktop"] = desktop_of(receipt) if receipt else {"present": False}
        metric_value, metric_source = denoise_metric(receipt) if receipt else (None, "no receipt")
        record["figures"] = {"denoise_ms": metric_value, "denoise_source": metric_source,
                             "steady_step_ms": steady_step_ms(receipt), "end_to_end_s": end_to_end_s(receipt)}
        record["finiteness"] = latent_finiteness(receipt, self.receipts_root) if receipt else {"non_finite": None, "verified": 0, "unverified": 0}
        quotable, why = cpu_quotable(receipt) if receipt else (False, "no receipt")
        record["quotable"] = quotable
        record["quotable_detail"] = why
        record["load"] = cpu_load_of(receipt)
        tied, tie_detail = gate14_tie(receipt, receipt_path, started, finished, result.stdout_text, claimed)
        record["tie"] = {"held": tied, "detail": tie_detail}
        record["checks"] = [dataclasses.asdict(c) for c in judge_run(record, row, receipts_root=self.receipts_root,
                                                                     claim=claim, route_entry=route_entry)]
        if result.timed_out:
            record["aborted"] = True
            record["abort_reason"] = f"the runner hit its {row['timeout_s']} s ceiling"
        elif not receipt:
            record["aborted"] = True
            record["abort_reason"] = "no receipt was written (the job did not reach a terminal state the runner could read)"
        elif nested(record, "finiteness", "non_finite") is True:
            record["aborted"] = True
            record["abort_reason"] = "a latent holds a non-finite value"
        if self.write and run_dir:
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / f"{kind}{number:02d}_{index:02d}.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
        return record

    @staticmethod
    def public_run(record: dict) -> dict:
        """The run record as the set receipt keeps it: no receipt body (it is cited by path and digest), all judgements."""
        return {k: v for k, v in record.items() if k in ("kind", "index", "tag", "started", "finished", "wall_s", "exit_code",
                                                         "receipt_path", "receipt_sha256", "job_id_observed", "stdout_log",
                                                         "figures", "spill", "core_memory", "core_device", "desktop", "finiteness",
                                                         "quotable", "quotable_detail", "load", "tie", "checks",
                                                         "aborted", "abort_reason")}


def attribution(root: Path) -> dict:
    """What tree produced the numbers: the commit, what is dirty in the judged paths, and the daemon's caveat."""
    out: dict[str, Any] = {"daemon_freshness_rule": "the daemon names an interpreter as the job's binary and scans native/ only, "
                                                    "so its binary-vs-sources rule cannot speak for the python gateway; this block does"}
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(root), capture_output=True, text=True, timeout=30)
        out["commit"] = head.stdout.strip() if head.returncode == 0 else None
        status = subprocess.run(["git", "status", "--porcelain", "--", "backend", "native", "tools", "tools/baselines"],
                                cwd=str(root), capture_output=True, text=True, timeout=30)
        out["dirty_paths"] = [line for line in status.stdout.splitlines() if line.strip()] if status.returncode == 0 else None
    except Exception as exc:                                     # noqa: BLE001 - attribution must never kill a set
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


# ============================================================================================================ readers


def read_config_values(path: Path) -> dict[str, Any]:
    """The literal module-level assignments of config.py (no import: the gateway's config must stay importable without torch)."""
    wanted = {"MEMORY_PROFILE_IMAGE_DEFAULT", "MEMORY_PROFILE_VIDEO_DEFAULT", "VRAM_SHARED_LIMIT_MB"}
    out: dict[str, Any] = {}
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return out
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id in wanted:
            try:
                out[node.targets[0].id] = ast.literal_eval(node.value)
            except Exception:                                    # noqa: BLE001
                pass
    return out


def read_native_routes(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


# ============================================================================================================ submission


def build_job(plan: dict, plan_path: Path, row: dict, python_exe: str, core_bin: Path, base: str,
              ckpts_dir: str | None, stamp: str | None = None, stack_python: str | None = None) -> dict:
    """The daemon job for one workload's distribution: one job = one set = one holder.

    The set receipt's path is stamped per submission, never just per workload: receipts are tracked evidence in this
    project now (Z-259, and `outputs/receipts`' byte-for-byte rule), so a rerun must not overwrite the file an earlier
    claim cites. The same stamp names the scratch directory, so a second attempt never mixes its logs with the first.
    """
    dist = plan["distribution_id"]
    stamp = stamp or datetime.now().strftime("%Y%m%d-%H%M%S")
    job_id = f"stat_{dist}_{row['id']}_{stamp}"
    out_dir = ROOT / "Temp" / "stat_suite" / dist / stamp / row["id"]
    # Absolute, because the daemon's Z-226 preserve step resolves an env-named file against the daemon's own cwd: a
    # relative path here would be found or lost depending on where the daemon was started.
    set_receipt = str(ROOT / "outputs" / "receipts" / f"{stamp}_{dist}_{row['id']}_set.json")
    script = ROOT / "tools" / "ops" / "stat_suite.py"
    command = [str(script), "--plan", str(plan_path), "--run", "--workload", row["id"], "--core-bin", str(core_bin),
               "--base", base, "--python", python_exe, "--out", str(out_dir), "--set-receipt", set_receipt]
    if stack_python and stack_python != python_exe:
        command += ["--stack-python", stack_python]
    if ckpts_dir:
        command += ["--ckpts-dir", ckpts_dir]
    total_runs = plan["warmups"] + plan["runs"] + plan["max_extra_runs"]
    return {
        "schema": SCHEMA_JOB, "job_id": job_id, "lane": plan["submission"]["lane"], "ticket": plan["submission"]["tickets"],
        "submitted_by": "tools/ops/stat_suite.py --submit",
        "submitted_at": datetime.now().isoformat(timespec="seconds"),
        "priority": 20,
        "binary": {"path": str(python_exe), "sha256": hashlib.sha256(Path(python_exe).read_bytes()).hexdigest(), "sources_globs": []},
        "command": command,
        "env": {SET_RECEIPT_ENV: set_receipt},
        "timeout_s": int(240 + (row["timeout_s"] + 30) * total_runs),
        "expectations": {"exit_code": 0, "stdout_must_contain": ["STAT SET:", f"workload {row['id']}"],
                         "peak_dedicated_mb_max": plan["bars"]["dedicated_peak_mb_max"]},
    }


def submit(plan: dict, plan_path: Path, python_exe: str, core_bin: Path, base: str, ckpts_dir: str | None,
           queue_dir: Path | None = None, stack_python: str | None = None) -> int:
    pending = queue_dir or (ROOT / "Temp" / "gpu_jobs" / "pending")
    pending.mkdir(parents=True, exist_ok=True)
    rows = active_rows(plan)
    if not rows:
        print("no frozen workload to file: every row is proposed or dropped (freeze the plan at drain end)")
        return EXIT_USAGE
    # One stamp for the whole submission, so the four sets of a suite share a run id in their paths and the letter that
    # announces them can name it.
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    for row in rows:
        job = build_job(plan, plan_path, row, python_exe, core_bin, base, ckpts_dir, stamp=stamp, stack_python=stack_python)
        path = pending / f"{job['job_id']}.json"
        path.write_text(json.dumps(job, indent=1) + "\n", encoding="utf-8")
        try:
            shown = path.relative_to(ROOT)
        except ValueError:                                   # a rehearsal queue outside the tree
            shown = path
        print(f"[filed] {shown}  job {job['job_id']}  timeout {job['timeout_s']} s  "
              f"set receipt {job['env'][SET_RECEIPT_ENV]}")
    print(f"\n{len(rows)} distribution(s) filed. The daemon runs one at a time; each job is one holder for its whole set.")
    return EXIT_PASS


# ============================================================================================================ command line


def rejudge(plan: dict, set_path: Path, receipts_root: Path = ROOT) -> tuple[dict, list[Check]]:
    """Re-derive a recorded set's verdict from the receipts it cites, without a card.

    This is the review affordance: Agent-Perf's reserved review (msg-066 item 3) should be able to re-run the judgement
    on the record rather than trust it or re-derive it by hand. Two things are verified rather than assumed: the plan
    the set was judged under is the plan on disk (its hash), and every receipt file is byte-for-byte the file the set
    read (its recorded sha256). Everything else is recomputed from the receipt bodies.
    """
    checks: list[Check] = []
    try:
        recorded = json.loads(set_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {}, [check("the set receipt is readable", False, f"{set_path}: {exc}")]
    checks.append(check("the set receipt is a stat set", recorded.get("schema") == SCHEMA_SET, str(recorded.get("schema"))))
    checks.append(check("the set was judged under the plan on disk", recorded.get("plan_sha256") == plan_hash(plan),
                        f"set {str(recorded.get('plan_sha256'))[:16]}... vs plan {plan_hash(plan)[:16]}..."))
    row = rows_by_id(plan).get(recorded.get("workload"))
    checks.append(check("the workload is in the plan", row is not None, str(recorded.get("workload"))))
    baseline_path = receipts_root / (row or {}).get("baseline", "")
    baseline = json.loads(baseline_path.read_text(encoding="utf-8")) if baseline_path.is_file() else {}
    checks.append(check("the baseline is still the file the plan froze against",
                        baseline_path.is_file() and sha256_file(baseline_path) == (row or {}).get("baseline_sha256"),
                        str((row or {}).get("baseline"))))
    routes_path = receipts_root / "backend" / "app" / "engine" / "ipc" / "native_routes.json"
    routes_sha_now = sha256_file(routes_path) if routes_path.is_file() else "missing"
    checks.append(check("the route table is still the one the set validated against",
                        (recorded.get("route") or {}).get("sha256") == routes_sha_now,
                        f"recorded {str((recorded.get('route') or {}).get('sha256'))[:16]}... vs now {routes_sha_now[:16]}... - "
                        f"an entry that moved after the set was judged is a different cell state"))
    if any(c.ok is False for c in checks):
        return {}, checks

    claim = baseline.get("claim") or {}
    routes = read_native_routes(routes_path)
    route_entry = next((entry for entry in routes.get("routes", []) if entry.get("family") == row.get("family")), None)
    records: list[dict] = []
    identity_ok = True
    for run in recorded.get("runs") or []:
        path = run.get("receipt_path")
        receipt: dict = {}
        if path and Path(str(path)).is_file():
            try:
                receipt = json.loads(Path(str(path)).read_text(encoding="utf-8"))
            except ValueError:
                receipt = {}
            digest_now = sha256_file(Path(str(path)))
            same_bytes = run.get("receipt_sha256") == digest_now
            identity_ok = identity_ok and same_bytes
            checks.append(check(f"{run.get('kind')}{run.get('index')}: the cited receipt is byte-for-byte the file the set read",
                                same_bytes,
                                f"{Path(str(path)).name}: recorded {str(run.get('receipt_sha256'))[:16]}..., now {digest_now[:16]}..."))
        else:
            identity_ok = False
            checks.append(check(f"{run.get('kind')}{run.get('index')}: the cited receipt exists", False, f"missing {path}"))
        record = {**run, "receipt": receipt}
        if not run.get("spill"):
            record["spill"] = spill_of(receipt)
        if not run.get("figures"):
            record["figures"] = {"denoise_ms": denoise_ms(receipt), "steady_step_ms": steady_step_ms(receipt),
                                 "end_to_end_s": end_to_end_s(receipt)}
        if not run.get("finiteness"):
            record["finiteness"] = latent_finiteness(receipt, receipts_root)
        record["checks"] = [dataclasses.asdict(c) for c in judge_run(record, row, receipts_root=receipts_root,
                                                                     claim=claim, route_entry=route_entry)]
        records.append(record)

    conditions = recorded.get("conditions") or {}
    if not identity_ok:
        # The record and the files no longer line up, so there is nothing to re-judge: a verdict recomputed over files
        # the set did not read would be a verdict about different runs.
        return {}, checks
    judged = judge_set(plan, row, baseline, records, conditions, receipts_root=receipts_root)
    if recorded.get("abort"):
        judged["verdict"] = "FAILED"
        judged["reasons"].insert(0, recorded["abort"])
    checks.append(check("the recomputed verdict is the recorded one", judged["verdict"] == recorded.get("verdict"),
                        f"recorded {recorded.get('verdict')!r}, recomputed {judged['verdict']!r}"))
    stats_now, stats_then = judged["stats"], recorded.get("stats") or {}
    same = (stats_now.get("runs_quotable") == stats_then.get("runs_quotable")
            and stats_now.get("denoise_ms") == stats_then.get("denoise_ms")
            and (stats_now.get("cv_pct") is None or stats_then.get("cv_pct") is None
                 or abs(stats_now["cv_pct"] - stats_then["cv_pct"]) < 1e-9))
    checks.append(check("the recomputed statistic is the recorded one (same runs, same series, same CV)", same,
                        f"now {stats_now.get('cv_pct')} over {stats_now.get('runs_quotable')}, recorded "
                        f"{stats_then.get('cv_pct')} over {stats_then.get('runs_quotable')}"))
    return {"recorded": recorded.get("verdict"), "recomputed": judged["verdict"], "stats": judged["stats"],
            "checks": judged["checks"]}, checks


CELL_STATES = {
    "memory_verified": [
        "the receipt carries the memory trace the Profile 4 claim cites",
        "the core's shared memory is inside the floor plus the contract bound (Z-268's red)",
        "the applied memory profile is",
    ],
    "performance_qualified": [
        "exactly 2 warm-ups were run",
        "at least 5 quotable measured runs",
        "CV is at most 3.0 %",
        "steady at start (first warm-up within 1.15x the measured mean)",
        "latents are byte-identical across every measured run",
        "every run that enters the statistic holds its own conditions",
    ],
}


def report_state(supported: bool, unmet: list[str]) -> str:
    if supported:
        return "**SUPPORTED** by this receipt's own checks"
    return "**NOT claimed** - " + "; ".join(unmet[:4])


def cell_report(set_paths: list[Path]) -> str:
    """Read set receipts into the shape a cell row needs, with every number taken from the record.

    A reading of the receipts, not a claim: each state is printed as SUPPORTED only when the receipt's own checks for it
    are TRUE, and every unmet one is named with the check that refused it. It exists because the row text is written by
    reading receipts, and a number typed from memory is the class of error this board keeps catching.
    """
    out: list[str] = []
    for path in set_paths:
        try:
            rec = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            out.append(f"### {Path(path).name}\n\ncannot read: {exc}\n")
            continue
        stats = rec.get("stats") or {}
        runs = rec.get("runs") or []
        per_run = [c for r in runs for c in r.get("checks") or []]
        set_checks = list(rec.get("checks") or [])
        all_checks = per_run + set_checks

        def verdicts(names: list[str]) -> tuple[bool, list[str]]:
            unmet: list[str] = []
            for name in names:
                rows = [c for c in all_checks if name in str(c.get("name", ""))]
                if not rows:
                    unmet.append(f"{name}: not on the receipt")
                elif any(c.get("ok") is False for c in rows):
                    failed = next(c for c in rows if c.get("ok") is False)
                    unmet.append(f"{failed.get('name')}: {failed.get('detail')}")
                elif all(c.get("ok") is None for c in rows):
                    unmet.append(f"{rows[0].get('name')}: SKIP ({rows[0].get('detail')})")
            return (not unmet), unmet

        def figure(value, unit: str = "") -> str:
            return "none" if value is None else f"{value}{unit}"

        def seconds(ms):
            return "none" if ms is None else f"{round(ms / 1000.0, 2)} s"

        out.append(f"### {rec.get('workload')} - {rec.get('family')} - verdict **{rec.get('verdict')}**")
        out.append("")
        out.append(f"- cell: {rec.get('cell')}")
        out.append(f"- plan `{str(rec.get('plan_sha256'))[:16]}...`, baseline `{str((rec.get('baseline') or {}).get('sha256_now'))[:16]}...` "
                   f"(tolerances provisional: {(rec.get('baseline') or {}).get('tolerances_provisional')})")
        out.append(f"- route entry `{json.dumps((rec.get('route') or {}).get('entry'))}`, table `{str((rec.get('route') or {}).get('sha256'))[:16]}...`")
        out.append(f"- stack `{(rec.get('stack_interpreter') or {}).get('path')}`: torch {(rec.get('stack_interpreter') or {}).get('torch')}, "
                   f"HIP {(rec.get('stack_interpreter') or {}).get('hip')}")
        out.append("")
        out.append("| figure | value |")
        out.append("|---|---|")
        out.append(f"| warm-ups + measured attempted/quotable | {figure(stats.get('warmups'))} + "
                   f"{figure(stats.get('runs_attempted'))}/{figure(stats.get('runs_quotable'))} |")
        out.append(f"| denoise mean ({figure(stats.get('metric'))}) | {seconds(stats.get('denoise_mean_ms'))} |")
        out.append(f"| CV, population sd / mean | {figure(None if stats.get('cv_pct') is None else round(stats['cv_pct'], 2))} % |")
        out.append(f"| first warm-up / mean | {figure(None if stats.get('first_warmup_ratio') is None else round(stats['first_warmup_ratio'], 2))}x (<= 1.15) |")
        out.append(f"| judged spill (worker) | {figure(stats.get('judged_spill_max_mb'))} MB; raw shared {figure(stats.get('raw_shared_max_mb'))} MB (not the judged figure) |")
        out.append(f"| core shared peak / judged spill | {figure(stats.get('core_shared_peak_mb'))} / {figure(stats.get('core_judged_excess_max_mb'))} MB "
                   f"(the core's own reading on {figure(stats.get('core_own_reading_runs'))} run(s); "
                   f"{figure(stats.get('core_device_counted_runs'))} of {len(runs)} run(s) counted) |")
        out.append(f"| core device peak, its own count | {figure(stats.get('core_device_peak_mb'))} MB "
                   f"({figure(stats.get('core_device_counted_runs'))}/{len(runs)} run(s) counted) |")
        out.append(f"| desktop at dispatch (adapter-wide, worst run) | {figure(stats.get('desktop_at_dispatch_dedicated_mb'))} MB dedicated / "
                   f"{figure(stats.get('desktop_at_dispatch_shared_mb'))} MB shared; least core headroom "
                   f"{figure(stats.get('core_headroom_min_mb'))} MB ({figure(stats.get('desktop_named_runs'))}/{len(runs)} run(s) named) |")
        out.append(f"| machine load, during runs (mean %) | {figure(stats.get('load_during_mean_pct'))} |")
        out.append(f"| gate 14 ties held | {sum(1 for r in runs if (r.get('tie') or {}).get('held') is True)}/{len(runs)} |")
        out.append("")
        out.append(f"- `memory_verified`: {report_state(*verdicts(CELL_STATES['memory_verified']))}")
        out.append(f"- `performance_qualified`: {report_state(*verdicts(CELL_STATES['performance_qualified']))}")
        ratified = [c for c in all_checks if "tolerances are ratified" in str(c.get("name", ""))]
        if ratified and ratified[0].get("ok") is None:
            out.append("- `performance_qualified` carries the numbers but **no speed claim** until the baseline's tolerances "
                       "are ratified (plan 12.3, Argon's)")
        for reason in rec.get("reasons") or []:
            out.append(f"- refusal: {reason}")
        out.append(f"- review the record: `python tools/ops/stat_suite.py --judge {path}`")
        out.append("")
    return "\n".join(out)


def print_checks(checks: list[Check]) -> None:
    width = max((len(c.name) for c in checks), default=10)
    for c in checks:
        mark = "PASS" if c.ok is True else ("SKIP" if c.ok is None else "FAIL")
        print(f"  [{mark}] {c.name.ljust(width)}  {c.detail}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plan", default=str(ROOT / "tools" / "baselines" / "stat_suite_plan.json"))
    parser.add_argument("--dry-run", action="store_true", help="print the plan, its hash, the schedule and the filed jobs; start nothing")
    parser.add_argument("--submit", action="store_true", help="file one daemon job per frozen workload")
    parser.add_argument("--queue-dir", help="file --submit's jobs here instead of the daemon's queue (a rehearsal)")
    parser.add_argument("--run", action="store_true", help="inside a daemon job: run one workload's distribution")
    parser.add_argument("--self-test", action="store_true", help="CPU only: drive the judgement with fakes, no card")
    parser.add_argument("--judge", metavar="SET", help="re-derive a recorded set's verdict from its cited receipts (no card)")
    parser.add_argument("--cell-report", nargs="+", metavar="SET", help="read set receipts into a cell row's shape and numbers")
    parser.add_argument("--preflight-only", action="store_true",
                        help="read the window (lease, queue, RAM, disk, routes, config, port) and start nothing")
    parser.add_argument("--workload")
    parser.add_argument("--core-bin", help="directory holding zethus-core.exe")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--stack-python", help="the interpreter the gateway and worker run under (default: --python); "
                                               "the cell's baselines name the torch build, so a Phase-5 window may name a "
                                               "different one from the suite's own (Z-264)")
    parser.add_argument("--base", default="http://127.0.0.1:31100")
    parser.add_argument("--ckpts-dir", default=os.environ.get("ZETHUS_CKPTS_DIR"))
    parser.add_argument("--out", help="scratch directory for the set (default Temp/stat_suite/<distribution>/<workload>)")
    parser.add_argument("--set-receipt", help="where the set receipt is written; the daemon preserves this file (Z-226)")
    parser.add_argument("--allow-proposed", action="store_true", help="never counts as a set: rehearse the harness on a proposed row")
    args = parser.parse_args(argv)

    plan_path = Path(args.plan)
    try:
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"cannot read the plan {plan_path}: {exc}", file=sys.stderr)
        return EXIT_USAGE
    plan.setdefault("path", str(plan_path))

    if args.self_test:
        return self_test()

    if args.cell_report:
        print(cell_report([Path(p) for p in args.cell_report]))
        return EXIT_PASS

    if args.judge:
        verdict, checks = rejudge(plan, Path(args.judge))
        print_checks(checks)
        print()
        if not verdict:
            print("the set cannot be re-judged: the record and the files do not line up (see above)")
            return EXIT_FAILED
        print(f"recorded {verdict['recorded']} | recomputed {verdict['recomputed']} | "
              f"CV {verdict['stats'].get('cv_pct')} over {verdict['stats'].get('runs_quotable')} quotable runs")
        return EXIT_PASS if not any(c.ok is False for c in checks) else EXIT_FAILED

    problems = validate_plan(plan)
    if problems:
        print("the plan cannot be run:", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return EXIT_USAGE

    if args.dry_run:
        return dry_run(plan, plan_path)

    if args.submit:
        if not args.core_bin:
            print("--submit needs --core-bin (the directory the daemon job will start the core from)", file=sys.stderr)
            return EXIT_USAGE
        return submit(plan, plan_path, args.python, Path(args.core_bin), args.base, args.ckpts_dir,
                      queue_dir=Path(args.queue_dir) if args.queue_dir else None, stack_python=args.stack_python)

    if args.run or args.preflight_only:
        if not args.workload:
            print("--run needs --workload <id>", file=sys.stderr)
            return EXIT_USAGE
        row = rows_by_id(plan).get(args.workload)
        if row is None:
            print(f"no workload {args.workload!r} in the plan", file=sys.stderr)
            return EXIT_USAGE
        if row.get("state") != "frozen" and not args.allow_proposed:
            print(f"{row['id']} is {row.get('state')!r}: the suite runs frozen cells only (a proposed row has not passed its "
                  f"drain run); flip it at drain end with the soak plan, or pass --allow-proposed for a rehearsal that counts for nothing",
                  file=sys.stderr)
            return EXIT_USAGE
        if not args.core_bin:
            print("--run needs --core-bin", file=sys.stderr)
            return EXIT_USAGE
        out_dir = Path(args.out) if args.out else ROOT / "Temp" / "stat_suite" / plan["distribution_id"] / row["id"]
        clock = SystemClock()
        host = LiveHost(ROOT, ROOT)
        stack = LiveStack(ROOT, args.python, args.base, Path(args.core_bin), args.ckpts_dir, out_dir / "logs",
                          stack_python=args.stack_python)
        if args.preflight_only:
            # The window, read without starting anything: no stack, no lease taken, no job filed. This is the check to
            # run at the hour the card frees, and the same checks the set would refuse on a moment later.
            suite = StatSuite(plan, Env(clock, host, stack, None), out_dir)
            checks = suite.preflight(row)
            print_checks(checks)
            blocked = [c for c in checks if c.ok is False]
            print()
            print(f"PREFLIGHT: {'READY' if not blocked else 'REFUSED'}  workload {row['id']}  "
                  f"plan {plan_hash(plan)[:16]}...  ({len(checks) - len(blocked)}/{len(checks)} conditions hold)")
            for entry in blocked:
                print(f"  - {entry.name}: {entry.detail}")
            return EXIT_PASS if not blocked else EXIT_PREFLIGHT
        try:
            runner_env = stack.child_env()
        except RuntimeError as exc:
            print(f"refused: {exc}", file=sys.stderr)
            return EXIT_PREFLIGHT
        runner = LiveRunner(ROOT, args.python, args.base, runner_env, out_dir / "logs")
        suite = StatSuite(plan, Env(clock, host, stack, runner), out_dir)
        receipt = suite.run_set(row)
        print_checks([Check(c["name"], c["ok"], c["detail"]) for c in receipt["checks"]])
        stats = receipt["stats"]
        print()
        print(f"STAT SET: {receipt['verdict']}  workload {row['id']}  measured {stats['runs_quotable']}/{stats['runs_attempted']}")
        if stats["denoise_mean_ms"] is not None:
            print(f"  denoise mean {stats['denoise_mean_ms'] / 1000.0:.2f} s | CV {stats['cv_pct']:.2f} % "
                  f"(population sd / mean) | warm-ups {stats['warmups']} first/mean {stats['first_warmup_ratio']:.2f}x")
        print(f"  judged spill max {stats['judged_spill_max_mb']} MB (raw shared max {stats['raw_shared_max_mb']} MB, not the judged figure)")
        for reason in receipt["reasons"]:
            print(f"  - {reason}")
        if args.set_receipt:
            target = Path(args.set_receipt)
            target = target if target.is_absolute() else ROOT / target
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8")
            print(f"  receipt: {target}")
        else:
            print(f"  receipt: {out_dir / 'set.json'}")
        return {"QUALIFIED": EXIT_PASS, "MEASURED_NOT_CLAIMABLE": EXIT_PASS}.get(receipt["verdict"], EXIT_FAILED if receipt["verdict"] == "FAILED" else EXIT_INCOMPLETE)

    parser.print_help()
    return EXIT_USAGE


def dry_run(plan: dict, plan_path: Path) -> int:
    """Everything a reader can check before a card is touched: the hash, the pins, the schedule, the jobs."""
    sha = plan_hash(plan)
    print(f"plan      : {plan_path}")
    print(f"sha256    : {sha}")
    print(f"distribution: {plan['distribution_id']}")
    metrics = plan["metrics"]
    print(f"metric    : {metrics['primary']} (secondary {metrics['secondary']})")
    print(f"CV        : {metrics['cv_definition'].split('.')[0]}. The rest of the definition, and why the sample estimate is "
          f"the wrong one here, is in the plan.")
    print()
    rows = plan["workloads"]
    runs_per_row = plan["warmups"] + plan["runs"] + plan["max_extra_runs"]
    print(f"{'workload':<26} {'state':<9} {'family':<20} {'baseline pin':<18} {'warm+meas':<10} {'card'}")
    total_s = 0.0
    for row in rows:
        path = ROOT / row["baseline"]
        now = sha256_file(path) if path.is_file() else "missing"
        pin = "MATCH" if now == row["baseline_sha256"] else "MISMATCH"
        estimate = float(row.get("estimate_s") or 60) * runs_per_row + 120.0
        total_s += estimate
        print(f"{row['id']:<26} {row['state']:<9} {row.get('family',''):<20} {pin + ' ' + now[:8]:<18} "
              f"{str(plan['warmups']) + '+' + str(plan['runs']):<10} ~{estimate / 60.0:.0f} min")
    print(f"\ncard for the whole suite (with the spares and four stack starts): ~{total_s / 60.0:.0f} min "
          f"({total_s / 3600.0:.1f} h) at the rows' own estimate_s")
    print()
    print("filed jobs (one job = one set = one holder):")
    for row in active_rows(plan):
        job = build_job(plan, plan_path, row, sys.executable, Path("<core-bin>"), "http://127.0.0.1:31100", None)
        print(f"  {job['job_id']:<40} timeout {job['timeout_s']:>6} s   set receipt {job['env']['ZETHUS_STAT_SET_RECEIPT']}")
    print()
    print("refusals, by design:")
    print("  - a proposed or dropped row is refused (the suite is the layer over the cells the soak endures)")
    print("  - a native route below the router's minimum qualification is refused before the stack starts")
    print("  - a run without its machine-load stamp is recorded and excluded, never asked to be quotable")
    print("  - a nonzero judged spill stops the set and files it; the raw shared figure is never the judged one")
    return EXIT_PASS


def self_test() -> int:
    """CPU only: a fake clock, host, stack and runner drive a real distribution and every refusal path."""
    import tempfile
    ok: list[bool] = []

    def check(name: str, cond: bool, detail: str = "") -> None:
        ok.append(bool(cond))
        print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))

    tmp = Path(tempfile.mkdtemp(prefix="stat_suite_selftest_", dir=str(ROOT / "Temp")))

    def fake_receipt(denoise: float, spill: float = 0.0, raw: float = 120.0, digests: tuple[str, str] = ("a" * 64, "b" * 64),
                     stamp: bool = True, mode: str = "hybrid", e2e: float = 80.0) -> dict:
        receipt = {
            "receipt": "zethus.generation-proof/v1", "job_id": "zethus_job_selftest", "outcome": "job_completed", "verdict": "PASS",
            "execution_mode": mode,
            "request": {"model_id": "m", "prompt": "p", "steps": 8, "resolution": "640x384", "seed": 1, "frames": 17},
            "timing": {"denoise_ms": denoise, "steady_step_ms": denoise / 20.0, "end_to_end_s": e2e},
            # The fields the frozen claims name, so a fake run is judged like a real one rather than passing because the
            # checks are absent: a fake that cannot be refused is not testing the judgement.
            "component_routes": {"transformer": "native", "text_encoder": "python_compatibility"},
            "kernel_ids": ["hip.gemm"], "vram_shared_mb": round(spill, 1), "phases": ["cold_load", "denoise", "end_to_end"],
            "vram": {"peak_shared_spill_mb": spill, "peak_shared_process_mb": raw, "peak_pinned_held_mb": 176.0,
                     "peak_shared_allowance_mb": 432.0, "shared_floor_mb": 256.0, "shared_accounting": "pinned",
                     "samples": 22, "peak_dedicated_mb": 15000.0, "peak_shared_unaccounted_mb": raw - 176.0,
                     "shared_timeline": [[0.0, 15000.0, spill, raw, 176.0, raw - 176.0]],
                     "phases": [[0.0, "cold_load", "cold_load"], [1.0, "denoise", "denoise"]]},
            "latents": {"stage1": {"sha256": digests[0], "finite": True}, "stage2": {"sha256": digests[1], "finite": True}},
            "core_vram": {"peak_shared_mb": 60.0, "peak_dedicated_mb": 15000.0, "samples": 7,
                          "timeline": [[0.0, 1000.0, 40.0]], "pid": 1234},
        }
        if stamp:
            receipt["conditions"] = {"cpu_load": {"schema": "zethus.cpu_load/1", "samples": 85,
                                                  "windows": {"during_job": {"mean_pct": 22.0, "max_pct": 40.0}}}}
        return receipt

    class FakeClock:
        def __init__(self):
            self.t = 1_700_000_000.0

        def now(self):
            return self.t

        def sleep(self, seconds):
            self.t += seconds

        def iso(self, epoch=None):
            return datetime.fromtimestamp(self.t if epoch is None else epoch).astimezone().isoformat(timespec="seconds")

    class FakeHost:
        def __init__(self, pending=0, ram=32_000.0, disk=200_000.0, staging=0, holder=True):
            self._pending, self._ram, self._disk, self._staging, self._holder = pending, ram, disk, staging, holder

        def free_ram_mb(self):
            return self._ram

        def free_disk_mb(self):
            return self._disk

        def staging_dirs(self):
            return self._staging

        def pending_jobs(self):
            return self._pending

        def lease_holder(self):
            return {"agent": "gpu-daemon"} if self._holder else None

    class FakeStack:
        def __init__(self, fail=False):
            self.started, self.stopped, self._fail = 0, 0, fail

        def preflight(self):
            return True, "fake port free"

        def core_info(self):
            return {"built_from": "deadbeef", "fresh": True, "reason": "fake"}

        def health(self):
            return {"status": "ok", "limits": {"memory_profile": 4}}

        def start(self):
            self.started += 1
            return (False, "fake core died") if self._fail else (True, "fake stack up")

        def stop(self):
            self.stopped += 1

    class FakeRunner:
        """Yields receipts with the given denoise series; writes them to disk so gate 14 has a file to judge."""

        def __init__(self, clock, series, spill=0.0, stamp=True, mode="hybrid", identical=True, mutate=None):
            self.clock, self.series, self.spill, self.stamp, self.mode = clock, list(series), spill, stamp, mode
            self.identical, self.mutate, self.calls = identical, mutate, 0

        def run(self, row, tag, timeout_s):
            index = self.calls
            self.calls += 1
            denoise = self.series[min(index, len(self.series) - 1)]
            digest = (("a" * 63 + str(index % 10)), "b" * 64) if not self.identical else ("a" * 64, "b" * 64)
            receipt = fake_receipt(denoise, spill=self.spill, stamp=self.stamp, mode=self.mode, digests=digest)
            path = tmp / f"{tag}.json"
            path.write_text(json.dumps(receipt), encoding="utf-8")
            written_at = self.clock.now()
            self.clock.t += 60.0
            text = (f"[dispatch] job {receipt['job_id']}: {row['id']}\n  end-to-end {receipt['timing']['end_to_end_s']:.2f} s\n"
                    f"  receipt: {path}\n[VERDICT: PASS]\n")
            if self.mutate:
                self.mutate(receipt, text)
                path.write_text(json.dumps(receipt), encoding="utf-8")
            os.utime(path, (written_at, written_at))     # the file is written on the fake clock's time, mutation included
            return RunResult(0, str(path), receipt, text, str(tmp / f"{tag}.log"))

    def plan_and_row(**overrides):
        plan = {"schema": SCHEMA_PLAN, "distribution_id": "selftest", "warmups": 2, "runs": 5, "max_extra_runs": 2,
                "metrics": {"primary": "timing.denoise_ms", "secondary": "timing.steady_step_ms", "cv_definition": "population"},
                "bars": {"cv_max_pct": 3.0, "judged_spill_mb_max": 0.0, "shared_floor_mb": 256.0, "dedicated_peak_mb_max": 20876.0,
                         "steady_first_warmup_ratio_max": 1.15, "min_measured_runs": 5, "warmups_exact": 2},
                "conditions": {"require_queue_empty": True, "require_one_holder": True, "ram_floor_mb": 4096, "disk_floor_mb": 20480},
                "workloads": [{"id": "fake-short", "state": "frozen", "family": "ltx25_distilled", "baseline": "fake.json",
                               "baseline_sha256": "x", "timeout_s": 60, "expect_identical_latents": True,
                               "request": {"model_id": "m", "prompt": "p", "resolution": "640x384", "frames": 17, "steps": 8,
                                           "seed": 1, "expect_engine": "hybrid", "expect_audio": True}}],
                "environment": {"allowed": ["ZETHUS_GPU_LEASE_HELD", "ZETHUS_PYTHON", "ZETHUS_CKPTS_DIR"]},
                "production_defaults": {"image_profile": 1, "video_profile": 4, "vram_shared_limit_mb": 0.0},
                "submission": {"lane": "supervisor", "tickets": "Z-250 Z-252"}}
        plan.update(overrides)
        return plan, plan["workloads"][0]

    baseline = {"claim": {"warmup_runs": 2, "measured_runs_min": 5, "cv_max_percent": 3.0},
                "tolerances": {"provisional": False}}

    def run_suite(plan, row, runner, host=None, stack=None, write=False):
        clock = runner.clock if hasattr(runner, "clock") else FakeClock()
        env = Env(clock, host or FakeHost(), stack or FakeStack(), runner, root=tmp)
        suite = StatSuite(plan, env, tmp / "out", receipts_root=tmp, write=write)
        return suite.run_set(row), env

    # write a baseline and a config the preflight can read
    (tmp / "fake.json").write_text(json.dumps(baseline), encoding="utf-8")
    (tmp / "backend" / "app").mkdir(parents=True, exist_ok=True)
    (tmp / "backend" / "app" / "config.py").write_text("MEMORY_PROFILE_IMAGE_DEFAULT = 1\nMEMORY_PROFILE_VIDEO_DEFAULT = 4\n"
                                                       "VRAM_SHARED_LIMIT_MB = 0.0\n", encoding="utf-8")
    (tmp / "backend" / "app" / "engine" / "ipc").mkdir(parents=True, exist_ok=True)
    (tmp / "backend" / "app" / "engine" / "ipc" / "native_routes.json").write_text(
        json.dumps({"minimum_qualification": "e2e_verified",
                    "routes": [{"family": "ltx25_distilled", "qualification": "e2e_verified", "mode": "hybrid"}]}), encoding="utf-8")
    # The stray-variable condition is real, so the self-test must hold the environment it asserts: save the machine's
    # ZETHUS_* variables, run with only what the plan allows, and put them back.
    saved_env = {k: v for k, v in os.environ.items() if k.upper().startswith("ZETHUS_")}
    for key in saved_env:
        os.environ.pop(key, None)
    os.environ["ZETHUS_GPU_LEASE_HELD"] = "1"

    plan, row = plan_and_row()
    row["baseline_sha256"] = sha256_file(tmp / "fake.json")
    plan["plan_path"] = None

    # 1. a clean distribution
    runner = FakeRunner(FakeClock(), [55_000] * 2 + [50_000, 50_500, 49_800, 50_200, 50_100])
    receipt, env = run_suite(plan, row, runner, write=True)
    check("self-test: a clean set is QUALIFIED", receipt["verdict"] == "QUALIFIED",
          f"{receipt['verdict']}: {'; '.join(receipt['reasons'][:2])}")
    check("self-test: two warm-ups and five measured runs", receipt["stats"]["warmups"] == 2 and receipt["stats"]["runs_attempted"] == 5,
          f"{receipt['stats']['warmups']} + {receipt['stats']['runs_attempted']}")
    check("self-test: the CV is the population definition", abs(receipt["stats"]["cv_pct"] - cv_pct([50_000, 50_500, 49_800, 50_200, 50_100])) < 1e-9,
          f"{receipt['stats']['cv_pct']:.4f} %")
    check("self-test: every run-pair is tied by gate 14", all(r["tie"]["held"] is True for r in receipt["runs"]),
          str([r["tie"]["held"] for r in receipt["runs"]]))
    check("self-test: the stack was stopped once", env.stack.stopped == 1, f"{env.stack.stopped} stops")
    check("self-test: the set receipt names the judged spill and the raw figure separately",
          receipt["stats"]["judged_spill_max_mb"] == 0.0 and receipt["stats"]["raw_shared_max_mb"] == 120.0
          and receipt["stats"]["raw_is_not_the_judged_figure"] is True,
          f"judged {receipt['stats']['judged_spill_max_mb']} raw {receipt['stats']['raw_shared_max_mb']}")

    # 2. a nonzero judged spill stops the set at once
    runner = FakeRunner(FakeClock(), [55_000] * 2 + [50_000, 50_500, 49_800, 50_200, 50_100], spill=12.5)
    receipt, env = run_suite(plan, row, runner)
    check("self-test: a nonzero judged spill aborts the set and names the run",
          receipt["verdict"] == "FAILED" and "judged spill 12.5 MB" in receipt["reasons"][0], receipt["reasons"][0][:160])
    check("self-test: the set stops at the offending run (no later runs measured)", receipt["stats"]["runs_attempted"] < 5,
          f"{receipt['stats']['runs_attempted']} runs")

    # 3. an unquotable run is excluded and a spare is run
    runner = FakeRunner(FakeClock(), [55_000] * 2 + [50_000] * 6)
    original = runner.run

    def unquotable_third(row, tag, timeout_s):
        result = original(row, tag, timeout_s)
        if tag.endswith("measured3"):
            result.receipt.pop("conditions", None)
        return result
    runner.run = unquotable_third
    receipt, _ = run_suite(plan, row, runner)
    check("self-test: a run without its machine-load stamp is excluded and a spare takes its place",
          receipt["stats"]["runs_attempted"] == 6 and receipt["stats"]["runs_quotable"] == 5 and receipt["verdict"] == "QUALIFIED",
          f"attempted {receipt['stats']['runs_attempted']}, quotable {receipt['stats']['runs_quotable']}, {receipt['verdict']}")

    # 4. a receipt from the previous run cannot serve the next one (Z-231 at run granularity)
    runner = FakeRunner(FakeClock(), [55_000] * 2 + [50_000] * 5)

    def stale_receipt(receipt_dict, text):
        pass
    original_run = runner.run
    state = {"n": 0}

    def reuse_path(row, tag, timeout_s):
        result = original_run(row, tag, timeout_s)
        state["n"] += 1
        if state["n"] >= 4:                                    # a measured run claims the previous receipt file
            result.receipt_path, _ = str(tmp / f"stat_selftest_fake-short_warmup2.json"), None
            result.receipt = json.loads(Path(result.receipt_path).read_text(encoding="utf-8"))
        return result
    runner.run = reuse_path
    receipt, _ = run_suite(plan, row, runner)
    tie_failures = [r for r in receipt["runs"] if r["tie"]["held"] is not True]
    check("self-test: a receipt that already served another run is refused (one file cannot be two runs' set)",
          bool(tie_failures) and "already served another run" in (tie_failures[0]["tie"]["detail"] or ""),
          (tie_failures[0]["tie"]["detail"][:140] if tie_failures else "no refusal"))

    # 5. a receipt whose job id is not the dispatched one is refused
    runner = FakeRunner(FakeClock(), [55_000] * 2 + [50_000] * 5)

    def wrong_job(receipt_dict, text):
        receipt_dict["job_id"] = "zethus_job_someone_else"
    runner.mutate = wrong_job
    receipt, _ = run_suite(plan, row, runner)
    check("self-test: a receipt reporting a job the runner did not dispatch is refused",
          any(r["tie"]["held"] is False and "dispatched" in (r["tie"]["detail"] or "") for r in receipt["runs"]),
          next((r["tie"]["detail"][:140] for r in receipt["runs"] if r["tie"]["held"] is False), "no refusal"))

    # 6. a cold-ramp set is refused
    runner = FakeRunner(FakeClock(), [72_000, 60_000] + [50_000] * 5)
    receipt, _ = run_suite(plan, row, runner)
    check("self-test: a first warm-up above 1.15x the mean refuses the set as a cold ramp",
          receipt["verdict"] == "FAILED" and any("cold ramp" in reason for reason in receipt["reasons"]),
          next((reason[:140] for reason in receipt["reasons"] if "cold ramp" in reason), "not refused"))

    # 7. digests that differ across runs are refused where the workload claims identity
    runner = FakeRunner(FakeClock(), [55_000] * 2 + [50_000] * 5, identical=False)
    receipt, _ = run_suite(plan, row, runner)
    check("self-test: digests that differ across measured runs are refused",
          receipt["verdict"] == "FAILED" and any("byte-identical" in reason for reason in receipt["reasons"]),
          next((reason[:140] for reason in receipt["reasons"] if "byte-identical" in reason), "not refused"))

    # 8. a CV above the bar is refused
    runner = FakeRunner(FakeClock(), [55_000] * 2 + [44_000, 56_000, 45_000, 55_000, 50_000])
    receipt, _ = run_suite(plan, row, runner)
    check("self-test: a CV above 3 % is refused", receipt["verdict"] == "FAILED" and any("CV is at most" in r for r in receipt["reasons"]),
          f"CV {receipt['stats']['cv_pct']:.2f} %")

    # 9. provisional tolerances make the numbers recorded but not claimable
    (tmp / "fake.json").write_text(json.dumps({**baseline, "tolerances": {"provisional": True}}), encoding="utf-8")
    row["baseline_sha256"] = sha256_file(tmp / "fake.json")
    runner = FakeRunner(FakeClock(), [55_000] * 2 + [50_000] * 5)
    receipt, _ = run_suite(plan, row, runner)
    check("self-test: provisional tolerances give MEASURED_NOT_CLAIMABLE, not QUALIFIED",
          receipt["verdict"] == "MEASURED_NOT_CLAIMABLE", receipt["verdict"])
    (tmp / "fake.json").write_text(json.dumps(baseline), encoding="utf-8")
    row["baseline_sha256"] = sha256_file(tmp / "fake.json")

    # 10. preflight refusals: queue busy, no lease, wrong mode, route below minimum, plan bar loosened
    receipt, _ = run_suite(plan, row, FakeRunner(FakeClock(), [55_000] * 2 + [50_000] * 5), host=FakeHost(pending=3))
    check("self-test: a non-empty queue is refused before the card is touched",
          receipt["verdict"] == "FAILED" and "queue holds nothing else" in receipt["reasons"][0], receipt["reasons"][0][:140])
    os.environ.pop("ZETHUS_GPU_LEASE_HELD", None)
    receipt, _ = run_suite(plan, row, FakeRunner(FakeClock(), [55_000] * 2 + [50_000] * 5))
    check("self-test: no daemon-granted lease is refused (a hand-set flag is not a lease)",
          any("daemon (msg-035)" in reason for reason in receipt["reasons"]), receipt["reasons"][0][:140])
    os.environ["ZETHUS_GPU_LEASE_HELD"] = "1"
    runner = FakeRunner(FakeClock(), [55_000] * 2 + [50_000] * 5, mode="legacy")
    receipt, _ = run_suite(plan, row, runner)
    check("self-test: a run on the wrong route is refused", any("route the cell claims" in r for r in receipt["reasons"]),
          next((r[:140] for r in receipt["reasons"] if "route the cell claims" in r), "not refused"))
    loose = plan_and_row()[0]
    loose["bars"]["cv_max_pct"] = 5.0
    check("self-test: a plan that loosens the CV bar is refused by the plan validator",
          any("cv_max_pct" in problem for problem in validate_plan(loose)), "; ".join(validate_plan(loose))[:140])

    # 11. the stack failing to start is a FAILED set, not a crash, and the stop still runs
    stack = FakeStack(fail=True)
    receipt, env = run_suite(plan, row, FakeRunner(FakeClock(), [50_000] * 7), stack=stack)
    check("self-test: a stack that does not start yields a FAILED set naming it, and stop() still runs",
          receipt["verdict"] == "FAILED" and "did not start" in receipt["reasons"][0] and stack.stopped == 1,
          receipt["reasons"][0][:120])

    # 12. the tie's own unit cases
    quiet = tmp / "x.json"
    quiet.write_text(json.dumps(fake_receipt(1000.0)), encoding="utf-8")
    tied, detail = gate14_tie(fake_receipt(1000.0), str(quiet), quiet.stat().st_mtime - 60, quiet.stat().st_mtime + 60, "", [])
    check("self-test: gate 14 refuses a pair with no identity fact even when the window matches",
          tied is None and "window alone" in detail, detail[:140])
    path = tmp / "y.json"
    path.write_text(json.dumps(fake_receipt(1000.0)), encoding="utf-8")
    text = f"[dispatch] job zethus_job_selftest:\n  end-to-end 80.00 s\n  receipt: {path}\n"
    tied, detail = gate14_tie(fake_receipt(1000.0), str(path), path.stat().st_mtime - 60, path.stat().st_mtime + 60, text, [])
    check("self-test: gate 14 ties on the job id and the printed figure", tied is True, detail[:140])
    tied, detail = gate14_tie(fake_receipt(1000.0), str(path), path.stat().st_mtime + 600, path.stat().st_mtime + 660, text, [])
    check("self-test: gate 14 refuses a file written outside the run's window", tied is False and "outside" in detail, detail[:140])
    tied, detail = gate14_tie(fake_receipt(1000.0), str(path), path.stat().st_mtime - 60, path.stat().st_mtime + 60, text,
                              [_normpath(str(path))])
    check("self-test: gate 14 refuses a file another run already claimed", tied is False and "another run" in detail, detail[:140])

    # 13. the plan pins are checked against the tree
    real = json.loads((ROOT / "tools" / "baselines" / "stat_suite_plan.json").read_text(encoding="utf-8"))
    check("self-test: the real plan is well formed", not validate_plan(real), "; ".join(validate_plan(real))[:200])
    bad_pins = [row["id"] for row in real["workloads"]
                if sha256_file(ROOT / row["baseline"]) != row["baseline_sha256"]]
    check("self-test: every baseline pin in the real plan matches the file on disk", not bad_pins, str(bad_pins))
    check("self-test: the real plan's rows match the soak plan's workloads",
          [row["id"] for row in real["workloads"]] == ["ltx25-short", "h3-short", "ltx25-uncensored-short", "h3-fasth3-omni-short"],
          str([row["id"] for row in real["workloads"]]))

    # 14. the cell's own shape: claim fields and the route split
    good_routes = {"transformer": "native", "text_encoder": "python_compatibility"}
    entry = {"hybrid_components": ["text_encoder"], "mode": "hybrid"}
    claim = {"receipt_fields": ["execution_mode", "component_routes", "kernel_ids", "vram_shared_mb", "cancel_latency_ms", "phases"]}
    complete = fake_receipt(1000.0)
    complete.update({"component_routes": good_routes, "kernel_ids": ["hip.gemm"], "vram_shared_mb": 0.0, "phases": ["denoise"]})
    rows_ok = claim_field_checks(complete, claim) + component_route_checks(complete, entry)
    check("self-test: a receipt carrying the claim's fields and the route split passes those checks",
          all(c.ok is True for c in rows_ok), str([(c.name, c.ok) for c in rows_ok if c.ok is not True]))
    thin = fake_receipt(1000.0)
    for field in ("kernel_ids", "vram_shared_mb", "phases"):
        thin.pop(field, None)
    missing = [c for c in claim_field_checks(thin, claim) if c.ok is False]
    check("self-test: a receipt missing the claim's fields is refused, naming them",
          bool(missing) and "kernel_ids" in missing[0].detail, missing[0].detail if missing else "not refused")
    check("self-test: the cancel latency is scoped out with its reason, not failed",
          all("cancel leg" in c.detail for c in claim_field_checks(complete, claim) if "scoped out" in c.detail),
          "named")
    fallback = fake_receipt(1000.0)
    fallback["component_routes"] = {"transformer": "python_compatibility", "text_encoder": "python_compatibility"}
    bad = [c for c in component_route_checks(fallback, entry) if c.ok is False]
    check("self-test: a 'hybrid' run whose transformer fell back to Python is refused",
          any("transformer" in c.name for c in bad), str([c.name for c in bad]))
    wrong_hybrid = fake_receipt(1000.0)
    wrong_hybrid["component_routes"] = {"transformer": "native", "text_encoder": "native"}
    bad = [c for c in component_route_checks(wrong_hybrid, entry) if c.ok is False]
    check("self-test: a component the route entry gives to the worker but the core served is refused",
          any("hybrid component" in c.name for c in bad), str([c.name for c in bad]))
    unknown_route = fake_receipt(1000.0)
    unknown_route["component_routes"] = {"transformer": "native", "text_encoder": "python"}
    bad = [c for c in component_route_checks(unknown_route, entry) if c.ok is False]
    check("self-test: a route outside the vocabulary is refused", any("vocabulary" in c.name for c in bad),
          str([c.name for c in bad]))
    not_used = fake_receipt(1000.0)
    not_used["component_routes"] = {"transformer": "native", "veda_predictor": "not_used", "text_encoder": "python_compatibility"}
    check("self-test: not_used is an accepted route (the dense-flash cell's own state)",
          all(c.ok is not False for c in component_route_checks(not_used, {"hybrid_components": ["text_encoder"]})),
          str([(c.name, c.ok) for c in component_route_checks(not_used, {"hybrid_components": ["text_encoder"]})]))

    # 14b. the memory trace and the applied profile
    traced = fake_receipt(1000.0)
    check("self-test: a receipt carrying the memory trace passes", all(c.ok is True for c in memory_trace_checks(traced)),
          str([(c.name, c.ok) for c in memory_trace_checks(traced)]))
    untraced = fake_receipt(1000.0)
    for field in ("shared_timeline", "phases", "samples"):
        untraced["vram"].pop(field, None)
    bad = [c for c in memory_trace_checks(untraced) if c.ok is False]
    check("self-test: a receipt with no memory trace is refused, naming what is missing",
          bool(bad) and "shared_timeline" in bad[0].detail, bad[0].detail if bad else "not refused")

    class WrongProfile(FakeStack):
        def health(self):
            return {"status": "ok", "limits": {"memory_profile": 2}}

    class SilentProfile(FakeStack):
        def health(self):
            return {"status": "ok"}

    runner = FakeRunner(FakeClock(), [55_000] * 2 + [50_000] * 5)
    receipt, _ = run_suite(plan, row, runner, stack=WrongProfile())
    check("self-test: a set on a gateway reporting Profile 2 for a video workload is refused",
          receipt["verdict"] == "FAILED" and any("applied memory profile" in r for r in receipt["reasons"]),
          next((r[:140] for r in receipt["reasons"] if "applied memory profile" in r), "not refused"))
    runner = FakeRunner(FakeClock(), [55_000] * 2 + [50_000] * 5)
    receipt, _ = run_suite(plan, row, runner, stack=SilentProfile())
    silenced = [c for c in receipt["checks"] if "applied memory profile" in c["name"]]
    check("self-test: a gateway that reports no profile is refused, not skipped (a claim needs the profile it rests on)",
          bool(silenced) and silenced[0]["ok"] is False, silenced[0]["detail"] if silenced else "no row")

    # 15. a recorded set is re-judgeable from its own files, and tampering is caught
    plan_j, row_j = plan_and_row()
    row_j["baseline_sha256"] = sha256_file(tmp / "fake.json")
    runner = FakeRunner(FakeClock(), [55_000] * 2 + [50_000, 50_500, 49_800, 50_200, 50_100])
    env = Env(runner.clock, FakeHost(), FakeStack(), runner, root=tmp)
    suite = StatSuite(plan_j, env, tmp / "out_j", receipts_root=tmp, write=True)
    written = suite.run_set(row_j)
    set_path = tmp / "out_j" / row_j["id"] / "set.json"
    plan_j["path"] = None
    verdict, rchecks = rejudge(plan_j, set_path, receipts_root=tmp)
    check("self-test: a recorded set re-judges to its own verdict from its cited receipts",
          bool(verdict) and verdict["recorded"] == verdict["recomputed"] == written["verdict"]
          and all(c.ok is True for c in rchecks), f"{verdict.get('recorded')} -> {verdict.get('recomputed')}")
    check("self-test: the set receipt names the route table it validated against",
          bool(written.get("route", {}).get("sha256")) and written["route"].get("entry", {}).get("mode") == "hybrid",
          str(written.get("route", {}).get("entry")))
    first = json.loads(Path(written["runs"][0]["receipt_path"]).read_text(encoding="utf-8"))
    first["timing"]["denoise_ms"] = 1.0
    Path(written["runs"][0]["receipt_path"]).write_text(json.dumps(first), encoding="utf-8")
    verdict2, rchecks2 = rejudge(plan_j, set_path, receipts_root=tmp)
    check("self-test: a receipt altered after the fact is caught by its digest, and the set refuses to be re-judged",
          not verdict2 and any("byte-for-byte" in c.name and c.ok is False for c in rchecks2),
          next((c.detail[:120] for c in rchecks2 if c.ok is False), "not caught"))

    # 14c. the speed metric's provenance: the phase total, never the span
    runner = FakeRunner(FakeClock(), [55_000] * 2 + [50_000] * 5)

    def span_only(receipt_dict, text):
        receipt_dict["timing"].pop("denoise_ms", None)
        receipt_dict["timing"]["denoise_span_s"] = 44.11
    runner.mutate = span_only
    receipt, _ = run_suite(plan, row, runner)
    check("self-test: a receipt offering only denoise_span_s is refused, naming the span (Z-262's shape)",
          receipt["verdict"] == "FAILED" and any("denoise_span_s = 44.11" in r for r in receipt["reasons"]),
          next((r[:150] for r in receipt["reasons"] if "denoise" in r), "not refused"))
    runner = FakeRunner(FakeClock(), [55_000] * 2 + [50_000] * 5)
    receipt, _ = run_suite(plan, row, runner)
    check("self-test: the metric's source is recorded with the statistic",
          "timing.denoise_ms" in (receipt["stats"].get("metric_source") or "")
          and "NOT judged" in (receipt["stats"].get("secondary_note") or ""),
          str(receipt["stats"].get("metric_source"))[:120])

    # 14d. the second GPU process: the core's shared memory, on the real Z-251 numbers
    clean_core = fake_receipt(1000.0)
    contract = core_memory_checks(clean_core, row)
    check("self-test: an uninstrumented core inside the contract bound passes, and the check says which basis it used",
          all(c.ok is True for c in contract) and "contract bound" in contract[0].detail and "uninstrumented" in contract[0].detail,
          contract[0].detail[:200])
    z251 = fake_receipt(1000.0)
    z251["core_vram"]["peak_shared_mb"] = 1252.4                     # the Z-251 c3 reading
    bad = [c for c in core_memory_checks(z251, row) if c.ok is False]
    check("self-test: the Z-251 core reading (1,252.4 MB shared) is refused with its excess named",
          bool(bad) and "916.4" in bad[0].detail, bad[0].detail[:180] if bad else "not refused")
    missing_core = fake_receipt(1000.0)
    missing_core.pop("core_vram", None)
    bad = [c for c in core_memory_checks(missing_core, row) if c.ok is False]
    check("self-test: a hybrid receipt with no core_vram is refused (an unmeasured process is not zero)",
          bool(bad) and "unmeasured figure is not zero" in bad[0].detail, bad[0].detail[:160] if bad else "not refused")
    worker_row = {"request": {"expect_engine": ""}}
    check("self-test: a worker-served route has no second process to judge (SKIP, not a pass)",
          all(c.ok is None for c in core_memory_checks(clean_core, worker_row)),
          str([(c.name, c.ok) for c in core_memory_checks(clean_core, worker_row)]))

    # 16. the cell report reads a written set into a row's shape
    report = cell_report([set_path])
    check("self-test: the cell report names the verdict, the states and the numbers",
          "verdict **QUALIFIED**" in report and "`memory_verified`: **SUPPORTED**" in report
          and "`performance_qualified`: **SUPPORTED**" in report and "CV, population sd / mean" in report
          and "desktop at dispatch" in report and "least core headroom" in report,
          report.splitlines()[0] if report else "empty report")
    check("self-test: the cell report prints the gate-14 tie count from the record",
          f"{len(written['runs'])}/{len(written['runs'])} |" in report, "tie count")
    runner = FakeRunner(FakeClock(), [55_000] * 2 + [50_000] * 5, spill=12.5)
    envelope = StatSuite(plan_j, Env(runner.clock, FakeHost(), FakeStack(), runner, root=tmp), tmp / "out_r",
                         receipts_root=tmp, write=True)
    envelope.run_set(row_j)
    bad_report = cell_report([tmp / "out_r" / row_j["id"] / "set.json"])
    check("self-test: a refused set's report names the refusal instead of the numbers",
          "verdict **FAILED**" in bad_report and "refusal:" in bad_report and "**NOT claimed**" in bad_report,
          next((line for line in bad_report.splitlines() if "refusal:" in line), "no refusal line")[:150])

    # 14f. the core's own device accounting, on the instrument's real line shape
    real_line = ('[core] job zethus_job_abc123 device_memory {"counted":true,"samples":18,"peak_mb":17809.6,"os":true,'
                 '"adapter":"AMD Radeon RX 7900 XTX","timeline":[[1.355,"cold_load",0,0,160.9,23748.9,7.1]]}')
    parsed = parse_core_device_memory(real_line + "\n[core] something else\n")
    check("self-test: the core's device_memory line is parsed per job",
          list(parsed) == ["zethus_job_abc123"] and parsed["zethus_job_abc123"]["peak_mb"] == 17809.6
          and parsed["zethus_job_abc123"]["counted"] is True, json.dumps(parsed)[:160])
    with_device = {"job_id": "zethus_job_selftest", "core_device": {"zethus_job_selftest": {"counted": True, "peak_mb": 17809.6}}}
    check("self-test: a counted core report is accepted beside the system's count",
          all(c.ok is True for c in core_device_checks(fake_receipt(1000.0), with_device)), "accepted")
    declined = {"job_id": "zethus_job_selftest", "core_device": {"zethus_job_selftest": {"counted": False}}}
    check("self-test: a core that declines to count is refused, not passed",
          any(c.ok is False for c in core_device_checks(fake_receipt(1000.0), declined)), "declined")
    check("self-test: a core that logged nothing is SKIP with the reason, not a pass",
          all(c.ok is None for c in core_device_checks(fake_receipt(1000.0), {}))
          and "contract bound" in core_device_checks(fake_receipt(1000.0), {})[0].detail
          and "uninstrumented" in core_device_checks(fake_receipt(1000.0), {})[0].detail, "absent")

    # 14g. msg-096 section 4: judged on the core's own figure where it counts, and every check names its basis
    counted_own = {"job_id": "zethus_job_selftest", "core_device": {"zethus_job_selftest": {
        "counted": True, "samples": 18, "peak_mb": 17809.6, "os": True, "adapter": "AMD Radeon RX 7900 XTX",
        "timeline": [[1.355, "cold_load", 0, 0, 160.9, 23748.9, 7.1],
                     [37.832, "vae_decode", 11, 16701.5, 17418.0, 19109.1, 314.7]]}}}
    by_own = core_memory_checks(fake_receipt(1000.0), row, counted_own)
    check("self-test: a counted core is judged on its own reading, not the 5 s sampler",
          all(c.ok is True for c in by_own) and "own reading" in by_own[0].detail and "314.7" in by_own[0].detail,
          by_own[0].detail[:200])
    heavy_own = json.loads(json.dumps(counted_own))
    heavy_own["core_device"]["zethus_job_selftest"]["timeline"][1][6] = 1252.4
    bad = [c for c in core_memory_checks(fake_receipt(1000.0), row, heavy_own) if c.ok is False]
    check("self-test: the core's own shared reading above the floor plus the contract bound is refused",
          bool(bad) and "916.4" in bad[0].detail and "own reading" in bad[0].detail,
          bad[0].detail[:200] if bad else "not refused")
    over_cap = json.loads(json.dumps(counted_own))
    over_cap["core_device"]["zethus_job_selftest"]["peak_mb"] = 22000.0
    bad = [c for c in core_device_checks(fake_receipt(1000.0), over_cap, row) if c.ok is False]
    check("self-test: the core's own device peak above the cap is refused (its own figure is the judged one)",
          bool(bad) and "22000" in bad[0].detail and "20876" in bad[0].detail, bad[0].detail[:200] if bad else "not refused")
    # The instrumented window's c1 shape: the core's own phase samples read 93.5 MB while the runner's 5 s counter
    # caught 314.7 MB between them. The larger figure is judged and the record names both, so neither hides the other.
    sampler_higher = fake_receipt(1000.0)
    sampler_higher["core_vram"]["peak_shared_mb"] = 314.7
    counted_low = json.loads(json.dumps(counted_own))
    counted_low["core_device"]["zethus_job_selftest"]["timeline"][1][6] = 93.5
    picked = core_memory_checks(sampler_higher, row, counted_low)
    check("self-test: a 5 s counter above the core's own reading is judged on the larger figure, both named (c1's shape)",
          all(c.ok is True for c in picked) and "314.7" in picked[0].detail and "93.5" in picked[0].detail,
          picked[0].detail[:220])
    # 14h. the desktop and the least headroom (msg-096 section 4): the memory line names the machine state it holds under
    check("self-test: the core's memory line names the least card headroom it saw, with where",
          "1691.1" in by_own[0].detail and "the least card headroom it saw" in by_own[0].detail,
          by_own[0].detail[-200:])
    with_desktop = fake_receipt(1000.0)
    with_desktop["vram"]["adapter_before"] = {"dedicated_mb": 3250.4, "shared_mb": 44.0}
    with_desktop["vram"]["adapter_after"] = {"dedicated_mb": 3300.0, "shared_mb": 44.0}
    named = desktop_checks(with_desktop)
    check("self-test: the desktop at dispatch is on the record and named, adapter-wide",
          named[0].ok is True and "3250.4" in named[0].detail and "every process on the card" in named[0].detail,
          named[0].detail[:200])
    check("self-test: a receipt with no adapter baseline is SKIP with the reason, not zero",
          desktop_checks(fake_receipt(1000.0))[0].ok is None
          and "cannot name the machine state" in desktop_checks(fake_receipt(1000.0))[0].detail,
          desktop_checks(fake_receipt(1000.0))[0].detail[:180])

    # 14e. a systematic finding must not burn the spares
    runner = FakeRunner(FakeClock(), [55_000] * 2 + [50_000] * 5)

    def heavy_core(receipt_dict, text):
        receipt_dict["core_vram"]["peak_shared_mb"] = 1252.4
    runner.mutate = heavy_core
    receipt, _ = run_suite(plan, row, runner)
    check("self-test: a systematic red (the core's share) fails the set without spending its spares",
          receipt["verdict"] == "FAILED" and receipt["stats"]["runs_attempted"] == 5
          and any("916.4" in r for r in receipt["reasons"]),
          f"attempted {receipt['stats']['runs_attempted']} (5 planned, 2 spares available), {receipt['verdict']}")

    failures = ok.count(False)
    for key in list(os.environ):
        if key.upper().startswith("ZETHUS_"):
            os.environ.pop(key, None)
    os.environ.update(saved_env)
    print(f"\n{ok.count(True)} PASS / {failures} FAIL")
    return EXIT_PASS if failures == 0 else EXIT_FAILED


if __name__ == "__main__":
    sys.exit(main())

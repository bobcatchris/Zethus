#!/usr/bin/env python
"""The eight-hour soak harness (Z-249; plan 12.2 tier 4; Argon msg-066 item 1, msg-067, msg-068, msg-069).

One gateway, one native core, one manual GPU lease, and the canonical workloads of tools/baselines/soak_plan.json looped in a deterministic mixed order
at production defaults for the plan's duration. Every job is receipted (the generation-proof receipt of tools/ops/run_generation_test.py plus one line in
jobs.jsonl), a hash-chained checkpoint receipt lands every hour, and the run ends on its duration or on one of the abort conditions the plan names.

    python tools/ops/soak.py --plan tools/baselines/soak_plan.json --dry-run                      # plan, hash, mix, the first scheduled jobs
    python tools/ops/soak.py --plan ... --preflight-only --core-bin <bin>                         # every check, nothing started
    python tools/ops/soak.py --plan ... --shakedown --core-bin <bin> --agent <lane>                # the plan's shakedown terms; SHAKEDOWN receipts, none counted
    python tools/ops/soak.py --plan ... --core-bin <bin> --agent <lane>                            # the soak (--agent is required: the lease names the lane)
    python tools/ops/soak.py --plan ... --resume outputs/soak/<run id> --core-bin <bin> --agent <lane>   # continue at the next job (same plan hash)

What it holds to (each is a named condition on the final receipt, never a silent skip):

  abort   judged shared-GPU spill above the plan's 0.0 (a nonzero reading is a bug, AGENTS.md rule 4); a non-finite latent; two consecutive failed jobs or more
          than two in the last twenty (a pass whose receipt does not say what the card spilled is a failed job: spill_unmeasured); the core gone or the gateway
          unhealthy for 60 s, or a job still active 60 s after the previous one ended (job_stuck; a runner timeout asks the gateway to cancel it first); free RAM
          under 4 GB on three consecutive samples (one before and one after every job); free disk under 20 GB; the lease lost (it never releases a lease it
          does not hold); the plan file changed under it
  finding drift of a workload's denoise time against its first hour above 10 %; a repeat whose latent digests differ from the first (workloads that claim
          bit-identical repeats); idle dedicated VRAM that grew run over run; staging directories left behind; a latent that could not be checked for Inf/NaN
  refuse  a plan that still holds `proposed` workloads (unless --allow-proposed, which never counts as the soak); a native workload whose route sits below the
          route table's minimum qualification; a baseline that is no longer the file the plan froze against; any ZETHUS_* variable beyond the three the plan
          allows; production defaults that differ from the plan's; a core that is not fresh

The harness never touches the real GPU lease or queue from a probe: `tools/ops/probe_soak.py` drives it with fakes for the clock, lease, stack, runner and host.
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
import statistics
import struct
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]

SCHEMA_PLAN = "zethus.soak-plan/v1"
SCHEMA_JOB = "zethus.soak-job/v1"
SCHEMA_CHECKPOINT = "zethus.soak-checkpoint/v1"
SCHEMA_FINAL = "zethus.soak-final/v1"
SCHEMA_STATE = "zethus.soak-state/v1"

STATES = ("frozen", "proposed", "dropped")
QUALIFICATION_ORDER = ("build_verified", "operator_verified", "graph_verified", "e2e_verified", "memory_verified", "performance_qualified",
                       "production_enabled")
NATIVE_MODES = ("hybrid", "native")

# A hybrid job has TWO GPU processes (msg-092 section 2, ratifying the stat suite's two-process judging):
# the worker's vram block accounts for the engine process, the runner's core_vram block (the core's own
# sampled WDDM counters, Z-143) for the core. The core's pinned host memory is Z-268's contract figure -
# a 4 x 16 MiB staging ring plus 16 MiB pageable pieces - until the core reports its own device accounting
# (ABI 1.16 context_memory); the figure is a bound, not a measurement, and the record says so.
CORE_PINNED_CONTRACT_MB = 80.0
CORE_SHARED_FLOOR_MB = 256.0

MEMORY_SCOPE = {
    "judged_worker_figure": "the worker's vram block (peak_shared_spill_mb: raw minus pinned minus the floor; the 0.0 MB law)",
    "judged_core_figure": "the core's core_vram peak shared, against Z-268's 80 MB contract allowance plus the 256 MB floor -> judged excess",
    "does_not_cover": ["the vendor libraries' own workspaces", "any other process on the card (dwm, the Studio)"],
    "open_row": "Z-268: the core reports no device accounting of its own yet (ABI 1.16 context_memory, instrument first)",
    "consequence": ("a memory claim on a hybrid soak job rests on both figures; while the core's share is judged against a contract "
                    "allowance rather than its own report, that figure is a bound and the record says so"),
}

EXIT_PASS, EXIT_FINDINGS, EXIT_ABORTED, EXIT_INCOMPLETE, EXIT_PREFLIGHT, EXIT_USAGE = 0, 1, 2, 3, 4, 5


# ============================================================================================================== plan: pure functions

def canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    """sha256 of the file with CRLF read as LF, so a Windows checkout and the committed blob pin the same digest."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def plan_hash(plan: dict) -> str:
    return sha256_text(canonical(plan))


def validate_plan(plan: dict) -> list[str]:
    """Every problem with the plan's shape, as sentences; empty means the plan can be run (or refused later for a reason that is about the machine)."""
    problems: list[str] = []
    if plan.get("schema") != SCHEMA_PLAN:
        problems.append(f"schema is {plan.get('schema')!r}, want {SCHEMA_PLAN!r}")
    for key in ("duration_s", "checkpoint_s", "seed"):
        if not isinstance(plan.get(key), int) or isinstance(plan.get(key), bool):
            problems.append(f"{key} must be an integer")
    if isinstance(plan.get("duration_s"), int) and plan["duration_s"] <= 0:
        problems.append("duration_s must be positive")
    if isinstance(plan.get("checkpoint_s"), int) and plan["checkpoint_s"] <= 0:
        problems.append("checkpoint_s must be positive")
    workloads = plan.get("workloads")
    if not isinstance(workloads, list) or not workloads:
        problems.append("workloads must be a non-empty list")
        workloads = []
    seen: set[str] = set()
    for w in workloads:
        wid = w.get("id") if isinstance(w, dict) else None
        if not isinstance(wid, str) or not wid:
            problems.append("a workload has no id")
            continue
        if wid in seen:
            problems.append(f"workload id {wid!r} appears twice")
        seen.add(wid)
        if not isinstance(w.get("weight"), int) or isinstance(w.get("weight"), bool) or w["weight"] < 1:
            problems.append(f"{wid}: weight must be an integer of at least 1")
        if w.get("state") not in STATES:
            problems.append(f"{wid}: state is {w.get('state')!r}, want one of {STATES}")
        if w.get("state") == "dropped" and not w.get("dropped_by"):
            problems.append(f"{wid}: a dropped workload names the ticket that dropped it (dropped_by)")
        req = w.get("request")
        if not isinstance(req, dict):
            problems.append(f"{wid}: no request block")
            continue
        for key in ("model_id", "prompt", "resolution", "steps", "seed"):
            if key not in req:
                problems.append(f"{wid}: request.{key} is missing")
        if not re.fullmatch(r"\d+x\d+", str(req.get("resolution", ""))):
            problems.append(f"{wid}: request.resolution must look like 640x384")
        if not isinstance(w.get("timeout_s"), (int, float)) or w["timeout_s"] <= 0:
            problems.append(f"{wid}: timeout_s must be a positive number")
    abort = plan.get("abort") or {}
    spill = abort.get("max_spill_mb")
    if not isinstance(spill, (int, float)) or spill != 0.0:
        problems.append(f"abort.max_spill_mb must be exactly 0.0 (AGENTS.md rule 4: a nonzero shared-GPU reading is a bug, not a tuning knob), got {spill!r}")
    for key in ("consecutive_failures", "unhealthy_grace_s", "ram_floor_mb", "ram_samples", "disk_floor_mb"):
        if not isinstance(abort.get(key), (int, float)) or abort[key] <= 0:
            problems.append(f"abort.{key} must be a positive number")
    window = abort.get("failure_window") or {}
    if not (isinstance(window.get("jobs"), int) and window["jobs"] >= 1 and isinstance(window.get("max_failures"), int) and window["max_failures"] >= 0):
        problems.append("abort.failure_window needs integer jobs (>= 1) and max_failures (>= 0)")
    drift = plan.get("drift") or {}
    for key in ("flag_pct", "min_samples", "idle_growth_mb"):
        if not isinstance(drift.get(key), (int, float)) or drift[key] <= 0:
            problems.append(f"drift.{key} must be a positive number")
    shake = plan.get("shakedown") or {}
    for key in ("duration_s", "checkpoint_s", "min_jobs_total"):
        if not isinstance(shake.get(key), int) or shake[key] <= 0:
            problems.append(f"shakedown.{key} must be a positive integer")
    if not isinstance((plan.get("pass") or {}).get("min_runs_per_workload"), int) or plan["pass"]["min_runs_per_workload"] < 1:
        problems.append("pass.min_runs_per_workload must be an integer of at least 1")
    if not isinstance((plan.get("environment") or {}).get("allowed"), list):
        problems.append("environment.allowed must be a list of variable names")
    if not isinstance(plan.get("production_defaults"), dict):
        problems.append("production_defaults must be an object")
    return problems


def workloads_by_id(plan: dict) -> dict[str, dict]:
    return {w["id"]: w for w in plan["workloads"]}


def active_mix(plan: dict, allow_proposed: bool = False) -> dict[str, int]:
    """id -> weight of the workloads that run: `frozen` always, `proposed` only when told so, `dropped` never."""
    allowed = ("frozen", "proposed") if allow_proposed else ("frozen",)
    return {w["id"]: w["weight"] for w in plan["workloads"] if w["state"] in allowed}


def mix_hash(mix: dict[str, int]) -> str:
    return sha256_text(canonical(mix))


def schedule_bag(mix: dict[str, int]) -> list[str]:
    """The canonical bag: every workload id repeated by its weight, in id order. One round of the schedule is one permutation of it."""
    bag: list[str] = []
    for wid in sorted(mix):
        bag.extend([wid] * mix[wid])
    return bag


def workload_at(seed: int, mix: dict[str, int], index: int) -> str:
    """The workload of the index-th job: a pure function of (seed, mix, index), so a restart at job N reproduces the schedule exactly."""
    bag = schedule_bag(mix)
    rnd, pos = divmod(index, len(bag))
    order = sorted(range(len(bag)), key=lambda i: hashlib.sha256(f"{seed}:{rnd}:{i}".encode("utf-8")).digest())
    return bag[order[pos]]


# ============================================================================================================== receipts: pure functions

def nested(obj: Any, *path: str) -> Any:
    for key in path:
        if not isinstance(obj, dict):
            return None
        obj = obj.get(key)
    return obj


def latent_blocks(receipt: dict) -> dict[str, dict]:
    blocks = receipt.get("latents")
    if not isinstance(blocks, dict):
        return {}
    return {name: b for name, b in blocks.items() if isinstance(b, dict)}


def latent_signature(receipt: dict) -> list[list[str]]:
    return sorted([name, str(b["sha256"])] for name, b in latent_blocks(receipt).items() if b.get("sha256"))


def scan_safetensors_nonfinite(path: Path) -> bool | None:
    """True if any floating tensor in the file holds an Inf or a NaN, False if none does, None if the file cannot be read as safetensors."""
    try:
        import numpy as np
        with open(path, "rb") as fh:
            (header_len,) = struct.unpack("<Q", fh.read(8))
            header = json.loads(fh.read(header_len))
            base = 8 + header_len
            for name, meta in header.items():
                if name == "__metadata__":
                    continue
                start, end = meta["data_offsets"]
                dtype = meta["dtype"]
                if dtype not in ("F32", "F16", "BF16", "F64"):
                    continue
                fh.seek(base + start)
                raw = fh.read(end - start)
                if dtype == "F32":
                    if not np.isfinite(np.frombuffer(raw, dtype="<f4")).all():
                        return True
                elif dtype == "F64":
                    if not np.isfinite(np.frombuffer(raw, dtype="<f8")).all():
                        return True
                elif dtype == "F16":
                    if ((np.frombuffer(raw, dtype="<u2") & 0x7C00) == 0x7C00).any():
                        return True
                else:                                             # BF16: the top 16 bits of a float32; non-finite when the 8 exponent bits are all ones
                    if ((np.frombuffer(raw, dtype="<u2") & 0x7F80) == 0x7F80).any():
                        return True
        return False
    except Exception:                                             # noqa: BLE001 - an unreadable file is "unverified", never "finite"
        return None


def latent_finiteness(receipt: dict, root: Path) -> tuple[bool, int, int]:
    """(any non-finite, how many latents were verified finite, how many could not be checked). The receipt's own `finite` flag wins; else the file is scanned."""
    nonfinite, verified, unverified = False, 0, 0
    for block in latent_blocks(receipt).values():
        flag = block.get("finite")
        if flag is False:
            nonfinite = True
            continue
        if flag is True:
            verified += 1
            continue
        found = None
        for key in ("file", "source"):
            if block.get(key):
                candidate = Path(block[key])
                candidate = candidate if candidate.is_absolute() else root / candidate
                if candidate.is_file():
                    found = scan_safetensors_nonfinite(candidate)
                    break
        if found is True:
            nonfinite = True
        elif found is False:
            verified += 1
        else:
            unverified += 1
    return nonfinite, verified, unverified


def timeline_denoise_ms(receipt: dict) -> float | None:
    """The denoising steps' own summed time from the receipt's timeline, in milliseconds - the runner keeps
    one raw entry per ``step_progress`` event in arrival order, so the groups whose status is ``denoising``
    are a slice of it (summed over groups: a two-pass model reports two). None when the receipt carries no
    timeline, or the times do not cover every event the timeline counts."""
    phases = [r for r in (receipt.get("timeline") or []) if isinstance(r, dict) and r.get("event") == "step_progress"]
    phases.sort(key=lambda r: float(r.get("first_s") or 0.0))
    raw = nested(receipt, "timing", "raw_step_times_ms")
    times = [float(v) for v in raw] if isinstance(raw, list) and raw else nested(receipt, "timing", "step_times_s")
    if not phases or not isinstance(times, list) or not all(isinstance(v, (int, float)) for v in times) \
            or len(times) != sum(int(r.get("n") or 0) for r in phases):
        return None
    total, offset, covered = 0.0, 0, False
    for row in phases:
        n = int(row.get("n") or 0)
        if row.get("status") == "denoising":
            total += sum(float(v) for v in times[offset:offset + n]) * (1.0 if isinstance(raw, list) and raw else 1000.0)
            covered = covered or n > 0
        offset += n
    return total if covered else None


def denoise_measurement(receipt: dict) -> tuple[float | None, str]:
    """What one job's denoise figure is, and what the number measures - the drift series may only ever
    compare numbers that measure the same thing, so the source is recorded beside the value.

    Preference order: the result's own ``timing.denoise_ms`` (the engine's denoising time, native routes);
    then the timeline's denoising groups summed from the raw per-event times (worker routes: on them
    ``step_progress`` is also the text encoder's layers and the VAE's tiles, and ``denoise_span_s`` runs
    from the first text layer to the last tile with the staging gap inside it - the span Z-247's judge
    first mistook for the step count); then that span, named as what it is, for receipts with no timeline
    to slice; then the whole job."""
    value = nested(receipt, "result", "timing", "denoise_ms")
    if isinstance(value, (int, float)):
        return float(value), "result_denoise_ms"
    window = timeline_denoise_ms(receipt)
    if window is not None:
        return window, "timeline_denoising_steps"
    span = nested(receipt, "timing", "denoise_span_s")
    if isinstance(span, (int, float)):
        return float(span) * 1000.0, "span_first_event_to_last"
    total = nested(receipt, "timing", "end_to_end_s")
    return (float(total) * 1000.0, "end_to_end") if isinstance(total, (int, float)) else (None, "unmeasured")


def denoise_ms(receipt: dict) -> float | None:
    return denoise_measurement(receipt)[0]


def core_memory_of(receipt: dict) -> dict:
    """The second GPU process's memory, from the runner receipt's core_vram block (the stat suite's shape)."""
    cv = receipt.get("core_vram") if isinstance(receipt.get("core_vram"), dict) else {}
    peak_shared = cv.get("peak_shared_mb")
    excess = None
    if isinstance(peak_shared, (int, float)) and not isinstance(peak_shared, bool):
        excess = round(max(0.0, float(peak_shared) - CORE_PINNED_CONTRACT_MB - CORE_SHARED_FLOOR_MB), 1)
    return {"present": bool(cv), "peak_shared_mb": peak_shared, "peak_dedicated_mb": cv.get("peak_dedicated_mb"),
            "samples": cv.get("samples"), "judged_excess_mb": excess,
            "allowance_mb": CORE_PINNED_CONTRACT_MB,
            "allowance_basis": "Z-268's contract: 4 x 16 MiB staging ring plus 16 MiB pageable pieces, so at most ~80 MiB"}


def job_record(index: int, workload: dict, tag: str, run: "RunResult", start_s: float, finish_s: float, root: Path) -> dict:
    receipt = run.receipt if isinstance(run.receipt, dict) else None
    verdict = receipt.get("verdict") if receipt else None
    outcome = receipt.get("outcome") if receipt else None
    core = core_memory_of(receipt) if receipt else {"present": False, "peak_shared_mb": None, "peak_dedicated_mb": None, "samples": None, "judged_excess_mb": None}
    core_expected = nested(workload, "request", "expect_engine") in NATIVE_MODES
    failure = None
    if run.timed_out:
        failure = "runner_timeout"
    elif receipt is None:
        failure = "no_receipt"
    elif run.exit_code != 0:
        failure = f"runner_exit_{run.exit_code}"
    elif verdict != "PASS":
        failure = f"verdict_{verdict}"
    elif outcome != "job_completed":
        failure = f"outcome_{outcome}"
    elif not isinstance(nested(receipt, "vram", "peak_shared_spill_mb"), (int, float)):
        failure = "spill_unmeasured"                              # a pass that does not say what the card spilled proves nothing about the 0.0 MB rule
    elif core_expected and core["judged_excess_mb"] is None:
        failure = "core_unmeasured"                               # a hybrid job whose second GPU process was not measured proves nothing about it either (msg-092 section 2)
    elif core_expected and core["judged_excess_mb"] > 0.0:
        failure = "core_spill"
    rec: dict[str, Any] = {
        "schema": SCHEMA_JOB, "n": index, "workload": workload["id"], "tag": tag, "start_s": round(start_s, 3), "finish_s": round(finish_s, 3),
        "wall_s": round(finish_s - start_s, 3), "exit_code": run.exit_code, "verdict": verdict, "outcome": outcome, "ok": failure is None,
        "failure": failure, "receipt": run.receipt_path, "execution_mode": None, "peak_dedicated_mb": None, "spill_mb": None, "end_to_end_s": None,
        "denoise_ms": None, "denoise_source": None, "denoise_window_ms": None, "nonfinite": False, "latents_verified": 0, "latents_unverified": 0, "latent_signature": [], "staging_released": None,
        "idle_dedicated_mb": None, "free_ram_mb": None, "free_disk_mb": None, "gateway_job": None, "gateway_job_source": None,
        "core_shared_peak_mb": None, "core_dedicated_peak_mb": None, "core_judged_excess_mb": None, "core_samples": None,
        "adapter_dedicated_before_mb": None,
    }
    if receipt:
        rec["execution_mode"] = receipt.get("execution_mode") or nested(receipt, "result", "execution_mode")
        rec["peak_dedicated_mb"] = nested(receipt, "vram", "peak_dedicated_mb")
        rec["spill_mb"] = nested(receipt, "vram", "peak_shared_spill_mb")
        # Z-249's memory judgment says a verdict names the desktop it rides on. The receipt already carries it at
        # dispatch (vram.adapter_before); this lifts it into the job record so the checkpoint and the final can name
        # the desktop rather than leaving it in each receipt for a reader to find.
        rec["adapter_dedicated_before_mb"] = nested(receipt, "vram", "adapter_before", "dedicated_mb")
        rec["end_to_end_s"] = nested(receipt, "timing", "end_to_end_s")
        rec["denoise_ms"], rec["denoise_source"] = denoise_measurement(receipt)
        # the timeline window beside the winning figure (ZCode-2's note on the same fix): the phase total
        # and the summed denoising steps are different quantities, and the record shows both so a reader
        # can see the cross-check move instead of trusting one of them
        rec["denoise_window_ms"] = timeline_denoise_ms(receipt)
        rec["nonfinite"], rec["latents_verified"], rec["latents_unverified"] = latent_finiteness(receipt, root)
        rec["latent_signature"] = latent_signature(receipt)
        released = nested(receipt, "result", "staging_released")
        if isinstance(released, dict) and "removed" in released:
            rec["staging_released"] = bool(released["removed"])
        if core_expected:
            rec["core_shared_peak_mb"] = core["peak_shared_mb"]
            rec["core_dedicated_peak_mb"] = core["peak_dedicated_mb"]
            rec["core_judged_excess_mb"] = core["judged_excess_mb"]
            rec["core_samples"] = core["samples"]
    return rec


def median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def write_atomic(path: Path, text: str) -> None:
    """Whole file or nothing: written beside the target, flushed to disk, then put in place. LF line ends, UTF-8."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        fh.write(text.replace("\r\n", "\n").encode("utf-8"))
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def append_line(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "ab") as fh:
        fh.write(text.encode("utf-8") + b"\n")
        fh.flush()
        os.fsync(fh.fileno())


def verify_chain(run_dir: Path) -> list[str]:
    """Problems with a run directory's checkpoint chain (empty when sound): each checkpoint names the hash of the one before it, the first the plan's."""
    problems: list[str] = []
    final_path = run_dir / "final.json"
    plan_path = run_dir / "plan.json"
    if not plan_path.is_file():
        return ["plan.json is missing"]
    expected_prev = plan_hash(json.loads(plan_path.read_text(encoding="utf-8")))
    files = sorted(run_dir.glob("checkpoint_*.json"))
    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("prev_sha256") != expected_prev:
            problems.append(f"{path.name}: prev_sha256 {str(data.get('prev_sha256'))[:12]} is not {expected_prev[:12]}")
        if data.get("plan_sha256") != plan_hash(json.loads(plan_path.read_text(encoding="utf-8"))):
            problems.append(f"{path.name}: plan_sha256 differs from plan.json")
        expected_prev = sha256_file(path)
    if final_path.is_file():
        final = json.loads(final_path.read_text(encoding="utf-8"))
        if final.get("chain_head_sha256") != expected_prev:
            problems.append(f"final.json: chain_head_sha256 {str(final.get('chain_head_sha256'))[:12]} is not {expected_prev[:12]}")
    return problems


# ============================================================================================================== adapters

@dataclasses.dataclass
class RunResult:
    exit_code: int
    receipt_path: str | None
    receipt: dict | None
    tail: list[str]
    timed_out: bool = False


@dataclasses.dataclass
class Check:
    name: str
    ok: bool
    detail: str = ""


class SystemClock:
    def now(self) -> float:
        return time.time()

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)

    def iso(self) -> str:
        return datetime.fromtimestamp(self.now()).astimezone().isoformat(timespec="seconds")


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


class LiveLease:
    """The one manual lease, taken with the harness's own pid (a lease with a pid lives while the pid does) and released only by the agent that holds it."""

    def __init__(self, root: Path, python: str, agent: str, app: str, task: str, ttl_min: int, min_dedicated_mb: float, min_shared_mb: float):
        self.root, self.python, self.agent, self.app, self.task = root, python, agent, app, task
        self.ttl_min, self.min_dedicated_mb, self.min_shared_mb = ttl_min, min_dedicated_mb, min_shared_mb
        self.pid = os.getpid()
        self.script = root / "tools" / "ops" / "gpu_lease.py"
        self.lock = root / "Temp" / "gpu.lock"

    def _run(self, *args: str) -> tuple[int, str]:
        proc = subprocess.run([self.python, str(self.script), *args], capture_output=True, text=True, cwd=self.root)
        return proc.returncode, (proc.stdout + proc.stderr).strip()

    def status_free(self) -> tuple[bool, str]:
        code, out = self._run("status", "--min-dedicated-mb", str(self.min_dedicated_mb), "--min-shared-mb", str(self.min_shared_mb))
        return code == 0, out.splitlines()[0] if out else f"exit {code}"

    def acquire(self) -> tuple[bool, str]:
        code, out = self._run("acquire", "--agent", self.agent, "--app", self.app, "--task", self.task, "--ttl", str(self.ttl_min), "--pid", str(self.pid),
                              "--min-dedicated-mb", str(self.min_dedicated_mb), "--min-shared-mb", str(self.min_shared_mb))
        return code == 0, out.splitlines()[-1] if out else f"exit {code}"

    def holder(self) -> dict | None:
        try:
            data = json.loads(self.lock.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {"agent": "unreadable"}
        except FileNotFoundError:
            return None
        except Exception:                                         # noqa: BLE001
            return {"agent": "unreadable"}

    def release(self) -> tuple[bool, str]:
        code, out = self._run("release", "--agent", self.agent)
        return code == 0, out.splitlines()[-1] if out else f"exit {code}"


class LiveStack:
    """The core and the gateway of one soak: started by the harness in managed mode (the order release_session.ps1 uses: core, then gateway), only watched with --attach."""

    def __init__(self, root: Path, python: str, base: str, core_bin: Path | None, ckpts_dir: str | None, attach: bool, log_dir: Path):
        self.root, self.python, self.base, self.core_bin, self.ckpts_dir, self.attach, self.log_dir = root, python, base.rstrip("/"), core_bin, ckpts_dir, attach, log_dir
        self.core: subprocess.Popen | None = None
        self._gateway_pid: int | None = None   # Z-301 (b): the gateway this run started, found once and kept
        self.port = int(re.search(r":(\d+)$", self.base).group(1)) if re.search(r":(\d+)$", self.base) else 31100

    def child_env(self) -> dict[str, str]:
        env = {k: v for k, v in os.environ.items() if not k.upper().startswith("ZETHUS_")}
        for var in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):          # release_session.ps1 removes both: the core and the gateway see the whole card
            env.pop(var, None)
        for keep in ("ZETHUS_PYTHON",):
            if keep in os.environ:
                env[keep] = os.environ[keep]
        env["ZETHUS_PYTHON"] = self.python
        env["ZETHUS_GPU_LEASE_HELD"] = "1"
        if self.ckpts_dir:
            env["ZETHUS_CKPTS_DIR"] = self.ckpts_dir
        env["TEMP"] = env["TMP"] = env["TMPDIR"] = str(self.root / "Temp")          # AGENTS.md rule 2: nothing is written to the system drive
        env["PYTHONUNBUFFERED"] = "1"
        return env

    def health(self) -> dict | None:
        import urllib.request
        try:
            with urllib.request.urlopen(f"{self.base}/api/v1/system/health", timeout=10) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:                                         # noqa: BLE001
            return None

    def handshake_ok(self) -> bool:
        """The gateway's own view of its core connection (`health.native_core.connected`).

        A live core process is not a connected core: DeepSeek's 2026-11-01 13:04 finding was a core that reached
        `core_ready` advertising all four families while the gateway's control handshake never completed and this
        field stayed false for 40 s with `/api/v1/models` unanswered (Z-292). Job 1 must not dispatch on
        `status == "ok"` alone.

        Read the FIELD, not the dict: msg-122 section 4's finding is that `native_core` is a non-empty dict whose
        `connected` was a constant False, so `bool(health.get("native_core"))` was true whenever the worker reported
        and never false - a door that cannot say no. `connected` is wired to `connected_core_capabilities()` by
        Z-100 (`b79b69a`); this reads that field and treats any other shape (a bare dict, a bool, a missing key) as
        not connected rather than as a truthy object.
        """
        health = self.health()
        core = health.get("native_core") if isinstance(health, dict) else None
        return isinstance(core, dict) and core.get("connected") is True

    def wait_connected(self, timeout_s: float = 20.0) -> tuple[bool, str]:
        """Bound the handshake: a healthy gateway with no connected core is a stack a soak must not dispatch on.

        The bound is the soak's own (Z-292's second half is that the gateway lets an unresponsive core hang its
        catalogue); it is deliberately shorter than the 120 s gateway-start bound because the core is already
        `core_ready` by the time this is called.
        """
        for _ in range(max(1, int(timeout_s))):
            if self.handshake_ok():
                return True, "the gateway reports its core connected"
            time.sleep(1.0)
        return False, f"the gateway reported no connected core within {timeout_s:.0f} s"

    def cancel_active(self) -> None:
        """Cancel the job the gateway still holds, by the route run_generation_test.py's --cancel-at uses; the gate then waits for the gateway to say idle."""
        import urllib.request
        health = self.health()
        job_id = health.get("active_job_id") if isinstance(health, dict) else None
        if not job_id:
            return
        try:
            req = urllib.request.Request(f"{self.base}/api/v1/cancel", data=json.dumps({"job_id": job_id}).encode("utf-8"), method="POST",
                                         headers={"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=10).read()
        except Exception:                                         # noqa: BLE001 - the gate decides what a job that stays active means
            pass

    def job_detail(self, job_id: str) -> dict | None:
        """The gateway's own record of a finished job (GET /api/v1/jobs/<id>): the record the worker's
        terminal events accumulate into, cancel_latency_ms among them - the stamp Z-267's instrument
        reads, so a soak record can carry the ruling clock beside the harness's own."""
        import urllib.request
        try:
            with urllib.request.urlopen(f"{self.base}/api/v1/jobs/{job_id}", timeout=10) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            return body if isinstance(body, dict) else None
        except Exception:                                         # noqa: BLE001 - evidence, never a gate
            return None

    def listening(self) -> bool:
        import socket
        with socket.socket() as s:
            s.settimeout(1.0)
            return s.connect_ex(("127.0.0.1", self.port)) == 0

    def stack_pids(self) -> dict:
        """The pids this harness started: the core's and the gateway listening on its port.

        msg-126 section 0: a discarded launch must be stopped by PID, not by name (R1). A hard kill of this process runs
        no `finally`, so the state file and the `stack_pids.json` beside the logs are where the next hand finds the pids
        it must stop. In `--attach` mode nothing was started here, so this names **nothing** rather than the port's
        listener: a discarder must never stop a stack that belongs to another lane.
        """
        if self.attach:
            return {"core": None, "gateway": None, "attached": True}
        if self._gateway_pid is None:
            try:
                import psutil
                for conn in psutil.net_connections(kind="tcp"):
                    laddr = getattr(conn, "laddr", None)
                    if laddr and laddr.port == self.port and conn.status == psutil.CONN_LISTEN and conn.pid:
                        self._gateway_pid = conn.pid
                        break
            except Exception:                                     # noqa: BLE001 - evidence, never a gate
                pass
        return {"core": self.core.pid if self.core is not None else None, "gateway": self._gateway_pid, "attached": False}

    def _write_stack_pids(self) -> None:
        """Write the started pids beside the logs at each step, not only after the stack is up (Z-301 (b)).

        `stack.start()` can run about 200 s (60 s core, 120 s gateway, 20 s handshake); a hard kill inside it would leave
        a state file that predates the pids. This file is written the moment each pid exists, so the next hand can stop
        what this run started without stopping anything else (R1).
        """
        self.log_dir.mkdir(parents=True, exist_ok=True)
        body = dict(self.stack_pids())
        body["written_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
        write_atomic(self.log_dir / "stack_pids.json", json.dumps(body, indent=1) + "\n")

    def core_alive(self) -> bool:
        # In attach mode the core is not our child, so the gateway's field is the only reading; it must be the
        # connected field, not the dict (msg-122 section 4 - the same defect as handshake_ok).
        if self.attach or self.core is None:
            return self.handshake_ok()
        return self.core.poll() is None

    def core_info(self) -> dict:
        if self.core_bin is None:
            return {"built_from": "", "fresh": None, "reason": "no --core-bin given"}
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import core_freshness
        exe = self.core_bin / "zethus-core.exe"
        result = core_freshness.check(exe, self.root)
        return {"exe": str(exe), "built_from": result.built_from, "fresh": result.fresh, "reason": result.reason}

    def preflight_stack(self) -> tuple[bool, str]:
        if self.attach:
            health = self.health()
            return bool(health and health.get("status") == "ok"), f"attached gateway reports {health.get('status') if health else 'nothing'}"
        if self.core_bin is None or not (self.core_bin / "zethus-core.exe").is_file():
            return False, f"no zethus-core.exe in {self.core_bin}"
        if self.listening():
            return False, f"something already listens on port {self.port}; the harness starts its own gateway"
        return True, f"port {self.port} is free and {self.core_bin / 'zethus-core.exe'} exists"

    def start(self) -> tuple[bool, str]:
        if self.attach:
            return True, "attached to a running stack"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        env = self.child_env()
        env["TEMP"] = env["TMP"] = env["TMPDIR"] = str(self.root / "Temp" / "native_core")
        (self.root / "Temp" / "native_core").mkdir(parents=True, exist_ok=True)
        for var in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
            env.pop(var, None)
        out = open(self.log_dir / "core_stdout.log", "wb")
        err = open(self.log_dir / "core_stderr.log", "wb")
        self.core = subprocess.Popen([str(self.core_bin / "zethus-core.exe"), "serve", "--backend", "hip", "--plugin-dir", str(self.core_bin)],
                                     stdout=out, stderr=err, env=env, cwd=self.root, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self._gateway_pid = None
        self._write_stack_pids()
        for _ in range(60):
            time.sleep(1.0)
            if self.core.poll() is not None:
                return False, f"the core exited at once with {self.core.returncode}"
            if "core_ready" in (self.log_dir / "core_stdout.log").read_text(encoding="utf-8", errors="ignore"):
                break
        else:
            return False, "the core did not say core_ready in 60 s"
        genv = self.child_env()
        # Z-301: start_backend.ps1 waits up to 120 s for health, and the gateway's pid exists as soon as its port
        # listens - so sample the port while the script runs and write the pid the moment it appears. A hard kill
        # inside the script's wait must leave the gateway's pid in stack_pids.json, not only the core's (Cursor's read:
        # the docstring said "the moment each pid exists" while this wrote it after the script returned).
        script = str(self.root / "tools" / "ops" / "start_backend.ps1")
        # The script's output goes straight to its log rather than to a pipe: a pipe that is polled but not drained fills
        # and blocks the script (Cursor's 21:20 read), and the log is what a reader opens anyway.
        with open(self.log_dir / "gateway_start.log", "w", encoding="utf-8", errors="replace") as start_log:
            proc = subprocess.Popen(["powershell", "-NoProfile", "-File", script], cwd=self.root, env=genv,
                                    stdout=start_log, stderr=subprocess.STDOUT, text=True)
            while proc.poll() is None:
                if self._gateway_pid is None and self.listening():
                    self._write_stack_pids()
                time.sleep(0.5)
        self._write_stack_pids()
        if proc.returncode != 0:
            return False, f"start_backend.ps1 exited {proc.returncode}"
        for _ in range(120):
            health = self.health()
            if health and health.get("status") == "ok":
                break
            time.sleep(1.0)
        else:
            return False, "the gateway did not report ok in 120 s"
        # Z-292: a healthy gateway is not a connected core. The handshake is bounded here, at the stack start,
        # so a soak aborts on `core_not_connected` before job 1 instead of running eight hours against a
        # gateway that cannot reach its core.
        ok, detail = self.wait_connected()
        if not ok:
            return False, f"core ready, gateway healthy, but {detail}"
        return True, f"core ready, gateway healthy, {detail}"

    def stop(self) -> None:
        if self.attach:
            return
        # R1: stop the PID this run started, never every python on the machine whose command line says uvicorn. A sweep
        # by name would stop another lane's gateway on another port; the recorded pid with /T takes this gateway and its
        # worker down. If the pid was never found, say so and leave it - the next preflight's "port already listening"
        # refuses the run rather than a by-name cleanup guessing (Z-301 (b), Cursor's review item 3(iii)).
        gateway_pid = self._gateway_pid
        if gateway_pid is None:
            gateway_pid = self.stack_pids().get("gateway")
        if gateway_pid is None:
            print("[stack] the gateway pid was never recorded; not stopping anything by name (R1)")
        else:
            subprocess.run(["taskkill", "/PID", str(gateway_pid), "/T", "/F"], capture_output=True)
        if self.core is not None and self.core.poll() is None:
            self.core.terminate()
            try:
                self.core.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.core.kill()


class LiveRunner:
    """One job = one run of tools/ops/run_generation_test.py against the gateway; its receipt is read back from the path it prints."""

    def __init__(self, root: Path, python: str, base: str, env: dict[str, str], log_dir: Path):
        self.root, self.python, self.base, self.env, self.log_dir = root, python, base, env, log_dir
        self.script = root / "tools" / "ops" / "run_generation_test.py"

    def supports(self, flag: str) -> bool:
        try:
            return flag in self.script.read_text(encoding="utf-8")
        except OSError:
            return False

    def argv(self, workload: dict, tag: str) -> list[str]:
        req = workload["request"]
        args = [self.python, str(self.script), "--base", self.base, "--model", req["model_id"], "--prompt", req["prompt"], "--negative", req.get("negative", ""),
                "--resolution", req["resolution"], "--steps", str(req["steps"]), "--seed", str(req["seed"]), "--timeout", str(int(workload["timeout_s"])), "--tag", tag]
        if req.get("frames"):
            args += ["--frames", str(req["frames"])]
        if req.get("cfg") is not None:
            args += ["--cfg", str(req["cfg"])]
        if req.get("expect_engine"):
            args += ["--expect-engine", req["expect_engine"]]
        if req.get("expect_audio"):
            args.append("--expect-audio")
        if req.get("preset"):
            args += ["--preset", req["preset"]]
        return args

    def run(self, workload: dict, tag: str, timeout_s: float) -> RunResult:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.log_dir / f"{tag}.log"
        try:
            proc = subprocess.run(self.argv(workload, tag), cwd=self.root, env=self.env, capture_output=True, text=True, timeout=timeout_s, encoding="utf-8", errors="replace")
        except subprocess.TimeoutExpired as exc:
            out = (exc.stdout or b"") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            log_path.write_text(out if isinstance(out, str) else out.decode("utf-8", "replace"), encoding="utf-8")
            return RunResult(-1, None, None, [], timed_out=True)
        text = (proc.stdout or "") + (proc.stderr or "")
        log_path.write_text(text, encoding="utf-8")
        match = re.findall(r"^\s*receipt:\s*(.+?)\s*$", text, re.M)
        path = match[-1] if match else None
        receipt = None
        if path and Path(path).is_file():
            try:
                receipt = json.loads(Path(path).read_text(encoding="utf-8"))
            except Exception:                                     # noqa: BLE001
                receipt = None
        return RunResult(proc.returncode, path, receipt, text.splitlines()[-6:])


class FilePlanSource:
    def __init__(self, path: Path):
        self.path = path

    def load(self) -> dict:
        return json.loads(self.path.read_text(encoding="utf-8"))


@dataclasses.dataclass
class Env:
    clock: Any
    host: Any
    lease: Any
    stack: Any
    runner: Any
    plan_source: Any
    root: Path = ROOT


# ============================================================================================================== the harness

class Soak:
    def __init__(self, plan: dict, env: Env, out_dir: Path, *, shakedown: bool = False, allow_proposed: bool = False, allow_stale_core: bool = False,
                 resume: bool = False, poll_s: float = 5.0):
        self.plan = plan
        self.plan_sha = plan_hash(plan)
        self.env = env
        self.out_dir = out_dir
        self.shakedown = shakedown
        self.allow_proposed = allow_proposed or shakedown
        self.allow_stale_core = allow_stale_core
        self.resume = resume
        self.poll_s = poll_s
        terms = plan["shakedown"] if shakedown else None
        self.duration_s = terms["duration_s"] if terms else plan["duration_s"]
        self.checkpoint_s = terms["checkpoint_s"] if terms else plan["checkpoint_s"]
        self.min_runs = 0 if terms else plan["pass"]["min_runs_per_workload"]       # a shakedown asks for jobs overall, not a sample of every workload
        self.min_jobs_total = terms["min_jobs_total"] if terms else 1
        self.rules = plan["abort"]
        self.drift = plan["drift"]
        self.by_id = workloads_by_id(plan)
        self.mix = active_mix(plan, self.allow_proposed)
        self.plan_frozen = not any(w["state"] == "proposed" for w in plan["workloads"])
        self.run_id = out_dir.name
        # run state (reloaded by --resume)
        self.jobs: list[dict] = []
        self.next_index = 0
        self.next_checkpoint = 0
        self.last_checkpoint_sha = self.plan_sha
        self.checkpoint_files: list[dict] = []
        self.latent_reference: dict[str, list] = {wid: w["latent_reference"] for wid, w in self.by_id.items() if w.get("latent_reference")}
        self.findings: list[dict] = []
        self.ram_low_samples = 0
        self.last_ram_mb = 0.0
        self.unhealthy_since: float | None = None
        self.active_before = 0.0
        self.t_start = 0.0
        self.preflight_checks: list[Check] = []
        self.abort: dict | None = None
        self.started_iso = ""

    # ---------------------------------------------------------------- time
    def active_s(self) -> float:
        return self.active_before + (self.env.clock.now() - self.t_start)

    # ---------------------------------------------------------------- preflight
    def preflight(self, native_routes: dict | None = None, config_values: dict | None = None) -> list[Check]:
        plan, checks = self.plan, []

        def add(name: str, ok: bool, detail: str = "") -> None:
            checks.append(Check(name, bool(ok), detail))

        problems = validate_plan(plan)
        add("the plan is well formed", not problems, "; ".join(problems[:4]) or f"plan sha256 {self.plan_sha[:16]}")
        if problems:
            return checks
        proposed = [w["id"] for w in plan["workloads"] if w["state"] == "proposed"]
        add("the plan is frozen (no workload still proposed) or the run is told it may rehearse", not proposed or self.allow_proposed,
            f"still proposed: {', '.join(proposed)}; freeze the plan (flip what passed to frozen, drop what failed with its ticket) or pass --allow-proposed" if proposed and not self.allow_proposed
            else (f"rehearsal with proposed workloads: {', '.join(proposed)}" if proposed else "every workload is frozen or dropped"))
        add("the mix has at least one workload", bool(self.mix), ", ".join(f"{k} x{v}" for k, v in sorted(self.mix.items())) or "empty")
        allowed = set(plan["environment"]["allowed"])
        stray = sorted(k for k in os.environ if k.upper().startswith("ZETHUS_") and k.upper() not in allowed)
        add("the environment carries no ZETHUS_* variable beyond the plan's allowance", not stray, ", ".join(stray) or f"allowed: {', '.join(sorted(allowed))}")
        defaults = plan["production_defaults"]
        values = config_values if config_values is not None else read_config_values(self.env.root / "backend" / "app" / "config.py")
        wanted = {"MEMORY_PROFILE_IMAGE_DEFAULT": defaults.get("image_profile"), "MEMORY_PROFILE_VIDEO_DEFAULT": defaults.get("video_profile"),
                  "VRAM_SHARED_LIMIT_MB": defaults.get("vram_shared_limit_mb")}
        wrong = [f"{k} is {values.get(k)!r}, the plan says {v!r}" for k, v in wanted.items() if values.get(k) != v]
        add("production defaults are the plan's (image Profile 1, video Profile 4, shared limit 0.0)", not wrong, "; ".join(wrong) or "config.py matches")
        drifted = []
        for wid in self.mix:
            w = self.by_id[wid]
            if w.get("baseline"):
                path = self.env.root / w["baseline"]
                now = sha256_file(path) if path.is_file() else "missing"
                if now != w.get("baseline_sha256"):
                    drifted.append(f"{wid}: {w['baseline']} is {now[:12]}, the plan froze {str(w.get('baseline_sha256'))[:12]}")
        add("every baseline is the file the plan froze against", not drifted, "; ".join(drifted) or "pinned baselines match")
        routes = native_routes if native_routes is not None else read_native_routes(self.env.root / "backend" / "app" / "engine" / "ipc" / "native_routes.json")
        minimum = routes.get("minimum_qualification", "e2e_verified")
        below = []
        for wid in sorted(self.mix):
            w = self.by_id[wid]
            if w["request"].get("expect_engine") in NATIVE_MODES:
                route = next((r for r in routes.get("routes", []) if r.get("family") == w["family"] and r.get("capability_cell") == "windows+gfx1100"), None)
                state = route.get("qualification") if route else None
                if state not in QUALIFICATION_ORDER or QUALIFICATION_ORDER.index(state) < QUALIFICATION_ORDER.index(minimum):
                    below.append(f"{wid}: {w['family']} route is {state or 'absent'}, the table's minimum is {minimum}")
        add("every native workload's route sits at or above the table's minimum qualification", not below, "; ".join(below) or "routes qualify")
        flags = [f for f in ("--preset",) if any(self.by_id[wid]["request"].get("preset") for wid in self.mix) and not self.env.runner.supports(f)]
        add("the runner supports every flag the mix uses", not flags, f"run_generation_test.py lacks {', '.join(flags)}" if flags else "runner flags present")
        core = self.env.stack.core_info()
        fresh_ok = core.get("fresh") is True or self.allow_stale_core           # main() grants allow_stale_core to a shakedown or a preflight-only run, never to a soak
        add("the core is fresh (built clean from a commit that holds every compiled change)", fresh_ok,
            f"{core.get('built_from', '')[:12]}: {core.get('reason') or 'fresh'}" if core.get("fresh") is not True else f"built_from {core.get('built_from', '')[:12]}, fresh")
        stack_ok, stack_detail = self.env.stack.preflight_stack()
        add("the stack can be started (or is healthy when attached)", stack_ok, stack_detail)
        free, lease_detail = self.env.lease.status_free()
        add("the GPU lease is free to take", free, lease_detail)
        pending = self.env.host.pending_jobs()
        add("no daemon job is pending", pending == 0, f"{pending} pending")
        ram, disk = self.env.host.free_ram_mb(), self.env.host.free_disk_mb()
        add("free RAM and disk are above the plan's floors", ram >= self.rules["ram_floor_mb"] and disk >= self.rules["disk_floor_mb"],
            f"RAM {ram:.0f} MB (floor {self.rules['ram_floor_mb']}), disk {disk:.0f} MB (floor {self.rules['disk_floor_mb']})")
        return checks

    # ---------------------------------------------------------------- state files
    def _write_state(self, status: str = "running") -> None:
        write_atomic(self.out_dir / "state.json", json.dumps({
            "schema": SCHEMA_STATE, "run_id": self.run_id, "status": status, "plan_sha256": self.plan_sha, "mix": self.mix, "shakedown": self.shakedown,
            "allow_proposed": self.allow_proposed, "started": self.started_iso, "active_s": round(self.active_s(), 3), "next_index": self.next_index,
            "next_checkpoint": self.next_checkpoint, "last_checkpoint_sha256": self.last_checkpoint_sha, "checkpoint_files": self.checkpoint_files,
            "latent_reference": self.latent_reference, "findings": self.findings,
            "stack": (self.env.stack.stack_pids() if hasattr(self.env.stack, "stack_pids") else None)}, indent=2) + "\n")

    def _load_resume(self) -> str | None:
        state_path = self.out_dir / "state.json"
        if not state_path.is_file():
            return f"no state.json in {self.out_dir}"
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("plan_sha256") != self.plan_sha:
            return f"plan_changed: the run started on plan {str(state.get('plan_sha256'))[:12]}, the plan now is {self.plan_sha[:12]}"
        if state.get("mix") != self.mix or state.get("shakedown") != self.shakedown:
            return "the mix or the shakedown stamp differs from the run being resumed"
        self.next_index, self.next_checkpoint = state["next_index"], state["next_checkpoint"]
        self.last_checkpoint_sha, self.checkpoint_files = state["last_checkpoint_sha256"], state["checkpoint_files"]
        self.latent_reference, self.findings = state["latent_reference"], state["findings"]
        self.active_before, self.started_iso = float(state["active_s"]), state["started"]
        jobs_path = self.out_dir / "jobs.jsonl"
        self.jobs = [json.loads(line) for line in jobs_path.read_text(encoding="utf-8").splitlines() if line.strip()] if jobs_path.is_file() else []
        return None

    # ---------------------------------------------------------------- gates (the abort conditions that are about the machine)
    def _gate(self) -> tuple[str, str] | None:
        holder = self.env.lease.holder()
        if holder is None or holder.get("agent") != self.env.lease.agent or holder.get("pid") != self.env.lease.pid:
            return "lease_lost", f"the lease is {holder!r}, this run holds it as {self.env.lease.agent} pid {self.env.lease.pid}"
        try:
            current = self.env.plan_source.load()
        except Exception as exc:                                  # noqa: BLE001
            return "plan_changed", f"the plan file cannot be read: {exc}"
        if plan_hash(current) != self.plan_sha:
            return "plan_changed", f"the plan is {plan_hash(current)[:12]}, the run started on {self.plan_sha[:12]}"
        stack = self._stack_gate()
        if stack:
            return stack
        return self._host_gate()

    def _stack_gate(self) -> tuple[str, str] | None:
        while True:
            health = self.env.stack.health()
            gateway_ok = health is not None and health.get("status") == "ok"
            core_ok = self.env.stack.core_alive()
            busy = health.get("active_job_id") if gateway_ok else None           # between jobs the gateway has no active job: one still running is a stuck one
            if gateway_ok and core_ok and not busy:
                self.unhealthy_since = None
                return None
            if self.unhealthy_since is None:
                self.unhealthy_since = self.env.clock.now()
            waited = self.env.clock.now() - self.unhealthy_since
            if waited >= self.rules["unhealthy_grace_s"]:
                if not core_ok:
                    return "core_gone", f"the core has been gone for {waited:.0f} s"
                if not gateway_ok:
                    return "gateway_unhealthy", f"the gateway reported {health.get('status') if health else 'nothing'} for {waited:.0f} s"
                return "job_stuck", f"job {busy} was still active {waited:.0f} s after the previous job ended"
            self.env.clock.sleep(self.poll_s)

    def _note_ram(self, ram: float) -> None:
        """One sample of free RAM (one before each job and one after it): under the floor it adds to the run of low samples, otherwise the run restarts."""
        self.last_ram_mb = ram
        if ram < self.rules["ram_floor_mb"]:
            self.ram_low_samples += 1
        else:
            self.ram_low_samples = 0

    def _ram_verdict(self) -> tuple[str, str] | None:
        if self.ram_low_samples >= self.rules["ram_samples"]:
            return "ram_low", f"free RAM {self.last_ram_mb:.0f} MB, under {self.rules['ram_floor_mb']} MB on {self.ram_low_samples} consecutive samples"
        return None

    def _host_gate(self) -> tuple[str, str] | None:
        self._note_ram(self.env.host.free_ram_mb())
        low = self._ram_verdict()
        if low:
            return low
        disk = self.env.host.free_disk_mb()
        if disk < self.rules["disk_floor_mb"]:
            return "disk_low", f"free disk {disk:.0f} MB, under {self.rules['disk_floor_mb']} MB"
        return None

    # ---------------------------------------------------------------- one job
    def _run_job(self, index: int, wid: str) -> dict:
        workload = self.by_id[wid]
        tag = f"soak-{self.run_id[-12:]}-{index:04d}-{wid}"
        begun = self.active_s()
        result = self.env.runner.run(workload, tag, float(workload["timeout_s"]) + 120.0)
        if result.timed_out:
            self.env.stack.cancel_active()                       # the client was killed, the job was not: ask the gateway to unwind it so the next job does not meet a 409
        finished = self.active_s()
        rec = job_record(index, workload, tag, result, begun, finished, self.env.root)
        job_id = result.receipt.get("job_id") if isinstance(result.receipt, dict) else None
        detail = None
        if job_id:
            try:
                detail = self.env.stack.job_detail(job_id)
            except Exception:                                 # noqa: BLE001 - evidence, never a gate
                detail = None
        rec["gateway_job"] = detail
        rec["gateway_job_source"] = "get_jobs_detail" if detail is not None else ("no_job_id" if not job_id else "detail_unavailable")
        health = self.env.stack.health()
        rec["idle_dedicated_mb"] = health.get("vram_dedicated_used_mb") if isinstance(health, dict) else None
        ram = self.env.host.free_ram_mb()
        rec["free_ram_mb"] = round(ram, 1)
        self._note_ram(ram)
        # Z-301 (c) / msg-130 section 2: a full disk is the machine-level hazard the soak does not depend on but every
        # lane's tool does (C: read 0 MB at 18:38 with the soak untouched, TEMP on S:). The job row names the free space
        # on the soak's own disk beside free RAM, so a checkpoint can say which resource was tight without a reader
        # reconstructing it from the wall clock.
        rec["free_disk_mb"] = round(self.env.host.free_disk_mb(), 1)
        return rec

    def _after_job(self, rec: dict) -> tuple[str, str] | None:
        """The abort conditions that are about a job; the findings that are not."""
        spill = rec.get("spill_mb")
        if isinstance(spill, (int, float)) and spill > self.rules["max_spill_mb"]:
            return "spill", f"job {rec['n']} ({rec['workload']}) judged shared-GPU spill {spill} MB, the plan's limit is {self.rules['max_spill_mb']}"
        if rec["nonfinite"]:
            return "nonfinite_latent", f"job {rec['n']} ({rec['workload']}) produced a non-finite latent"
        outcomes = [j["ok"] for j in self.jobs]
        consecutive = 0
        for ok in reversed(outcomes):
            if ok:
                break
            consecutive += 1
        if consecutive >= self.rules["consecutive_failures"]:
            return "consecutive_failures", f"{consecutive} consecutive failed jobs, the last {rec['failure']} ({rec['workload']})"
        window = outcomes[-self.rules["failure_window"]["jobs"]:]
        failed = len([ok for ok in window if not ok])
        if failed > self.rules["failure_window"]["max_failures"]:
            return "failure_window", f"{failed} failed jobs in the last {len(window)}, the plan allows {self.rules['failure_window']['max_failures']}"
        low = self._ram_verdict()
        if low:
            return low
        self._job_findings(rec)
        return None

    def _job_findings(self, rec: dict) -> None:
        wid = rec["workload"]
        workload = self.by_id[wid]
        if rec["ok"] and workload.get("expect_identical_latents") and rec["latent_signature"]:
            reference = self.latent_reference.get(wid)
            if reference is None:
                self.latent_reference[wid] = rec["latent_signature"]
            elif reference != rec["latent_signature"]:
                self.findings.append({"kind": "latent_digest_changed", "workload": wid, "job": rec["n"],
                                      "detail": "a repeat of the same request produced latents that differ from the first run's"})
        if rec["ok"] and rec["staging_released"] is False:
            self.findings.append({"kind": "staging_not_released", "workload": wid, "job": rec["n"], "detail": "the job's staging directory was not removed"})
        if rec["ok"] and rec["latents_unverified"]:
            self.findings.append({"kind": "latent_unverified", "workload": wid, "job": rec["n"],
                                  "detail": f"{rec['latents_unverified']} latent(s) in the receipt could not be checked for Inf/NaN (no finite flag, file missing or unreadable)"})

    # ---------------------------------------------------------------- checkpoints
    def _window_jobs(self, start_s: float, end_s: float, inclusive_end: bool = False) -> list[dict]:
        """The jobs that finished in [start_s, end_s): one that ends exactly on a boundary belongs to the window after it (the last, partial window is closed on both ends)."""
        return [j for j in self.jobs if start_s <= j["finish_s"] and (j["finish_s"] <= end_s if inclusive_end else j["finish_s"] < end_s)]

    def _per_workload(self, jobs: list[dict]) -> dict[str, dict]:
        out: dict[str, dict] = {}
        for wid in sorted(self.mix):
            mine = [j for j in jobs if j["workload"] == wid]
            ok = [j for j in mine if j["ok"]]
            # the drift series of one measurement only: the source of the workload's first measured job in
            # the run, and jobs that measured something else (a route changed mid-run) wait outside it
            measured = [j for j in ok if j["denoise_ms"] is not None]
            source = measured[0].get("denoise_source") if measured else None
            series = [j["denoise_ms"] for j in measured if j.get("denoise_source") == source]
            out[wid] = {"ok": len(ok), "failed": len(mine) - len(ok), "median_denoise_ms": median(series), "denoise_samples": len(series),
                        "denoise_source": source,
                        "median_idle_dedicated_mb": median([j["idle_dedicated_mb"] for j in ok if isinstance(j["idle_dedicated_mb"], (int, float))])}
        return out

    def _drift(self, window: dict[str, dict], first: dict[str, dict], index: int, counts: dict[str, int], first_counts: dict[str, int]) -> list[dict]:
        found: list[dict] = []
        if index == 0:
            return found
        for wid, now in window.items():
            base = first.get(wid, {})
            enough = now.get("denoise_samples", 0) >= self.drift["min_samples"] and base.get("denoise_samples", 0) >= self.drift["min_samples"]
            if enough and now["median_denoise_ms"] and base.get("median_denoise_ms"):
                pct = round((now["median_denoise_ms"] / base["median_denoise_ms"] - 1.0) * 100.0, 6)     # rounded so that exactly 10 % is not 10.000000000000009
                now["drift_pct_vs_first"] = round(pct, 2)
                if abs(pct) > self.drift["flag_pct"]:
                    found.append({"kind": "step_time_drift", "workload": wid, "window": index, "detail": f"denoise median {pct:+.1f} % against the first window"})
            grew = None
            if now["median_idle_dedicated_mb"] is not None and base.get("median_idle_dedicated_mb") is not None:
                grew = now["median_idle_dedicated_mb"] - base["median_idle_dedicated_mb"]
                now["idle_dedicated_growth_mb"] = round(grew, 1)
            if grew is not None and grew > self.drift["idle_growth_mb"]:
                found.append({"kind": "idle_vram_growth", "workload": wid, "window": index, "detail": f"idle dedicated VRAM after this workload grew {grew:.0f} MB against the first window"})
        return found

    def _write_checkpoint(self, end_s: float, partial: bool = False) -> None:
        index = self.next_checkpoint
        start_s = index * self.checkpoint_s
        window_jobs = self._window_jobs(start_s, end_s, inclusive_end=partial)
        per = self._per_workload(window_jobs)
        first_jobs = self._window_jobs(0.0, float(self.checkpoint_s))
        first = self._per_workload(first_jobs)
        counts = {wid: p["ok"] for wid, p in per.items()}
        first_counts = {wid: p["ok"] for wid, p in first.items()}
        new_findings = self._drift(per, first, index, counts, first_counts)
        staging_left = self.env.host.staging_dirs()
        if staging_left > 0:
            new_findings.append({"kind": "staging_left", "window": index, "detail": f"{staging_left} staging directories on disk between jobs"})
        self.findings.extend(new_findings)
        spills = [j["spill_mb"] for j in window_jobs if isinstance(j["spill_mb"], (int, float))]
        peaks = [j["peak_dedicated_mb"] for j in window_jobs if isinstance(j["peak_dedicated_mb"], (int, float))]
        rams = [j["free_ram_mb"] for j in window_jobs if isinstance(j["free_ram_mb"], (int, float))]
        disks = [j["free_disk_mb"] for j in window_jobs if isinstance(j.get("free_disk_mb"), (int, float))]
        adapters = [j["adapter_dedicated_before_mb"] for j in window_jobs if isinstance(j.get("adapter_dedicated_before_mb"), (int, float))]
        core = self.env.stack.core_info()
        body = {
            "schema": SCHEMA_CHECKPOINT, "run_id": self.run_id, "shakedown": self.shakedown, "partial": partial, "counts_as_soak": self.counts_as_soak(),
            "plan_sha256": self.plan_sha, "mix": self.mix, "mix_sha256": mix_hash(self.mix), "plan_frozen": self.plan_frozen,
            "index": index, "window": {"start_s": start_s, "end_s": round(end_s, 3), "active_s_total": round(self.active_s(), 3)},
            "jobs": {"total": len(self.jobs), "window": len(window_jobs), "window_ok": len([j for j in window_jobs if j["ok"]]),
                     "window_failed": len([j for j in window_jobs if not j["ok"]])},
            "failures": [{"n": j["n"], "workload": j["workload"], "failure": j["failure"]} for j in window_jobs if not j["ok"]],
            "judged_spill_mb_max": max(spills) if spills else 0.0, "peak_dedicated_mb_max": max(peaks) if peaks else None,
            "core_judged_excess_mb_max": max([j["core_judged_excess_mb"] for j in window_jobs if isinstance(j["core_judged_excess_mb"], (int, float))], default=None),
            "core_shared_peak_mb_max": max([j["core_shared_peak_mb"] for j in window_jobs if isinstance(j["core_shared_peak_mb"], (int, float))], default=None),
            "memory_scope": MEMORY_SCOPE,
            "free_ram_mb_min": min(rams) if rams else None, "free_disk_mb_min": min(disks) if disks else None, "staging_dirs": staging_left,
            "adapter_dedicated_before_mb": {"min": min(adapters) if adapters else None, "max": max(adapters) if adapters else None}, "per_workload": per, "findings": new_findings,
            "findings_total": len(self.findings), "core": {"alive": self.env.stack.core_alive(), "built_from": core.get("built_from"), "fresh": core.get("fresh")},
            "lease": self.env.lease.holder(), "created": self.env.clock.iso(), "prev_sha256": self.last_checkpoint_sha,
        }
        name = f"checkpoint_{index:03d}.json"
        path = self.out_dir / name
        write_atomic(path, json.dumps(body, indent=2) + "\n")
        self.last_checkpoint_sha = sha256_file(path)
        self.checkpoint_files.append({"file": name, "sha256": self.last_checkpoint_sha})
        self.next_checkpoint += 1

    def _checkpoints_due(self) -> None:
        while self.active_s() >= (self.next_checkpoint + 1) * self.checkpoint_s:
            self._write_checkpoint((self.next_checkpoint + 1) * self.checkpoint_s)

    # ---------------------------------------------------------------- verdict
    def counts_as_soak(self) -> bool:
        return (not self.shakedown) and self.plan_frozen and not self.allow_proposed

    def _verdict(self, interrupted: bool) -> str:
        failures = len([j for j in self.jobs if not j["ok"]])
        per = {wid: len([j for j in self.jobs if j["workload"] == wid and j["ok"]]) for wid in self.mix}
        short = [wid for wid, n in per.items() if n < self.min_runs]
        if self.abort:
            verdict = "ABORTED"
        elif interrupted or self.active_s() < self.duration_s:
            verdict = "INCOMPLETE"
        elif short or len([j for j in self.jobs if j["ok"]]) < self.min_jobs_total:
            verdict = "INCOMPLETE"
        elif failures or self.findings:
            verdict = "PASS_WITH_FINDINGS"
        else:
            verdict = "PASS"
        return f"SHAKEDOWN_{verdict}" if self.shakedown else verdict

    def _final(self, interrupted: bool = False, preflight_failed: bool = False) -> dict:
        failures = len([j for j in self.jobs if not j["ok"]])
        verdict = "PREFLIGHT_FAILED" if preflight_failed else self._verdict(interrupted)
        if preflight_failed and self.shakedown:
            verdict = "SHAKEDOWN_PREFLIGHT_FAILED"
        per = {wid: {"ok": len([j for j in self.jobs if j["workload"] == wid and j["ok"]]), "failed": len([j for j in self.jobs if j["workload"] == wid and not j["ok"]]),
                     "min_required": self.min_runs} for wid in sorted(self.mix)}
        body = {
            "schema": SCHEMA_FINAL, "run_id": self.run_id, "verdict": verdict, "shakedown": self.shakedown, "counts_as_soak": self.counts_as_soak(),
            "plan_sha256": self.plan_sha, "mix": self.mix, "mix_sha256": mix_hash(self.mix), "plan_frozen": self.plan_frozen, "abort": self.abort,
            "duration_target_s": self.duration_s, "active_s": round(self.active_s(), 3) if self.t_start else 0.0, "started": self.started_iso,
            "finished": self.env.clock.iso(), "jobs": {"total": len(self.jobs), "ok": len(self.jobs) - failures, "failed": failures}, "per_workload": per,
            "core_judged_excess_mb_max": max([j["core_judged_excess_mb"] for j in self.jobs if isinstance(j["core_judged_excess_mb"], (int, float))], default=None),
            "core_shared_peak_mb_max": max([j["core_shared_peak_mb"] for j in self.jobs if isinstance(j["core_shared_peak_mb"], (int, float))], default=None),
            "memory_scope": MEMORY_SCOPE,
            "adapter_dedicated_before_mb": {
                "min": min([j.get("adapter_dedicated_before_mb") for j in self.jobs if isinstance(j.get("adapter_dedicated_before_mb"), (int, float))], default=None),
                "max": max([j.get("adapter_dedicated_before_mb") for j in self.jobs if isinstance(j.get("adapter_dedicated_before_mb"), (int, float))], default=None),
            },
            "findings": self.findings, "checkpoints": self.checkpoint_files, "chain_head_sha256": self.last_checkpoint_sha,
            "stack": (self.env.stack.stack_pids() if hasattr(self.env.stack, "stack_pids") else None),
            "preflight": [dataclasses.asdict(c) for c in self.preflight_checks],
        }
        # Z-309: the maxima the checkpoints carry, lifted into the final so a reader of final.json alone sees the run's
        # worst readings and the window each fell in. Read from the files the chain above hashes; a checkpoint that
        # carries no figure is skipped rather than counted as a zero.
        windows: list[dict] = []
        for entry in self.checkpoint_files:
            try:
                checkpoint_body = json.loads((self.out_dir / entry["file"]).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            windows.append({
                "file": entry["file"], "sha256": entry["sha256"], "index": checkpoint_body.get("index"),
                "partial": checkpoint_body.get("partial"), "window_end_s": (checkpoint_body.get("window") or {}).get("end_s"),
                "judged_spill_mb_max": checkpoint_body.get("judged_spill_mb_max"),
                "peak_dedicated_mb_max": checkpoint_body.get("peak_dedicated_mb_max"),
                "free_ram_mb_min": checkpoint_body.get("free_ram_mb_min"),
            })
        def _max_figure(key: str):
            figures = [w[key] for w in windows if isinstance(w[key], (int, float))]
            return max(figures) if figures else None
        free_ram_min = (min([w["free_ram_mb_min"] for w in windows if isinstance(w["free_ram_mb_min"], (int, float))])
                        if any(isinstance(w["free_ram_mb_min"], (int, float)) for w in windows) else None)
        free_ram_at = next((w["file"] for w in windows if free_ram_min is not None and w["free_ram_mb_min"] == free_ram_min), None)
        body.update({
            "judged_spill_mb_max": _max_figure("judged_spill_mb_max"),
            "peak_dedicated_mb_max": _max_figure("peak_dedicated_mb_max"),
            "free_ram_mb_min": free_ram_min,
            "free_ram_mb_min_window": free_ram_at,
            "per_window": windows,
        })
        write_atomic(self.out_dir / "final.json", json.dumps(body, indent=2) + "\n")
        return body

    # ---------------------------------------------------------------- the run
    def run(self, native_routes: dict | None = None, config_values: dict | None = None) -> dict:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        write_atomic(self.out_dir / "plan.json", json.dumps(self.plan, indent=2, sort_keys=True) + "\n")
        self.t_start = self.env.clock.now()
        self.started_iso = self.env.clock.iso()
        self.preflight_checks = self.preflight(native_routes, config_values)
        if any(not c.ok for c in self.preflight_checks):
            return self._final(preflight_failed=True)
        if self.resume:
            problem = self._load_resume()
            if problem:
                self.preflight_checks.append(Check("the run can be resumed", False, problem))
                return self._final(preflight_failed=True)
        ok, detail = self.env.lease.acquire()
        if not ok:
            self.preflight_checks.append(Check("the lease was acquired", False, detail))
            return self._final(preflight_failed=True)
        self.t_start = self.env.clock.now()
        interrupted = False
        try:
            ok, detail = self.env.stack.start()
            if not ok:
                self.abort = {"condition": "stack_start_failed", "detail": detail}
            else:
                # Z-292: the first check before job 1 is the gateway's own view of its core, not the core process.
                connected, connected_detail = self.env.stack.wait_connected()
                self.preflight_checks.append(Check("the gateway sees its core connected before job 1", connected, connected_detail))
                if not connected:
                    self.abort = {"condition": "core_not_connected", "detail": connected_detail}
            self._write_state()
            while self.abort is None:
                gate = self._gate()
                if gate:
                    self.abort = {"condition": gate[0], "detail": gate[1]}
                    break
                if self.active_s() >= self.duration_s:
                    break
                index = self.next_index
                rec = self._run_job(index, workload_at(self.plan["seed"], self.mix, index))
                self.jobs.append(rec)
                append_line(self.out_dir / "jobs.jsonl", json.dumps(rec))
                self.next_index = index + 1
                reason = self._after_job(rec)
                self._checkpoints_due()
                self._write_state()
                if reason:
                    self.abort = {"condition": reason[0], "detail": reason[1]}
        except KeyboardInterrupt:
            interrupted = True
        except Exception as exc:                                  # noqa: BLE001 - a harness defect ends the run on a named condition and still leaves receipts
            self.abort = {"condition": "harness_error", "detail": f"{type(exc).__name__}: {exc}"}
        finally:
            tail = self.active_s()
            if self.t_start and tail > self.next_checkpoint * self.checkpoint_s:
                self._write_checkpoint(tail, partial=True)
            self._write_state("aborted" if self.abort else ("interrupted" if interrupted else "finished"))
            self.env.stack.stop()
            holder = self.env.lease.holder()
            if holder and holder.get("agent") == self.env.lease.agent and holder.get("pid") == self.env.lease.pid:
                self.env.lease.release()
        return self._final(interrupted=interrupted)


# ============================================================================================================== readers of the tree

def read_config_values(path: Path) -> dict[str, Any]:
    """The literal module-level assignments of config.py (no import: the gateway's config must stay importable without torch, and this must not execute it)."""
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
            except Exception:                                     # noqa: BLE001
                pass
    return out


def read_native_routes(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def keep_awake() -> None:
    """Ask Windows not to sleep while this process runs (the soak is hours of unattended wall clock)."""
    if os.name != "nt":
        return
    try:
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001 | 0x00000040)   # CONTINUOUS | SYSTEM_REQUIRED | AWAYMODE_REQUIRED
    except Exception:                                             # noqa: BLE001
        pass


# ============================================================================================================== command line

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", default=str(ROOT / "tools" / "baselines" / "soak_plan.json"))
    ap.add_argument("--out-root", default=str(ROOT / "outputs" / "soak"))
    ap.add_argument("--run-id", default="")
    ap.add_argument("--resume", default="", metavar="RUN_DIR")
    ap.add_argument("--shakedown", action="store_true", help="the plan's shakedown terms (600 s, 120 s checkpoints); every receipt is stamped SHAKEDOWN and none counts toward the soak")
    ap.add_argument("--allow-proposed", action="store_true", help="include workloads the plan still marks proposed (a rehearsal: it never counts as the soak)")
    ap.add_argument("--allow-stale-core", action="store_true", help="shakedown or preflight-only: accept a core that is not fresh (a real soak refuses it)")
    ap.add_argument("--dry-run", action="store_true", help="validate the plan and print its hash, mix and first jobs; touch nothing else")
    ap.add_argument("--preflight-only", action="store_true", help="run every check against the live machine, start nothing, hold nothing")
    ap.add_argument("--attach", action="store_true", help="watch a stack someone else started instead of starting the core and the gateway")
    ap.add_argument("--core-bin", default="", help="directory holding zethus-core.exe and the plugins (the clean HIP set)")
    ap.add_argument("--gateway", default="http://127.0.0.1:31100")
    ap.add_argument("--agent", default="",
                    help="the lane that takes the lease; REQUIRED for a real run. The plan's lease.agent is not used: a plan "
                         "cannot know which lane is running it, and the 16:01 launch took the lease as Cursor though QA ran it "
                         "(msg-126 section 0)")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--ckpts-dir", default=os.environ.get("ZETHUS_CKPTS_DIR", ""))
    args = ap.parse_args(argv)

    plan_path = Path(args.plan)
    try:
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"[soak] cannot read the plan {plan_path}: {exc}")
        return EXIT_USAGE
    problems = validate_plan(plan)
    if problems:
        print("[soak] the plan is not well formed:")
        for p in problems:
            print(f"        {p}")
        return EXIT_USAGE
    sha = plan_hash(plan)
    mix = active_mix(plan, args.allow_proposed or args.shakedown)
    print(f"[soak] plan {plan_path.name} sha256 {sha}")
    print(f"[soak] mix {mix_hash(mix)[:16]}: " + ", ".join(f"{k} x{v}" for k, v in sorted(mix.items())))
    if args.dry_run:
        if not mix:
            print("[soak] the mix is empty")
            return EXIT_USAGE
        for i in range(24):
            print(f"        job {i:3d}  {workload_at(plan['seed'], mix, i)}")
        print(f"[soak] one round is {len(schedule_bag(mix))} jobs; the plan asks for {plan['duration_s']} s in {plan['checkpoint_s']} s checkpoints")
        return EXIT_PASS

    root = ROOT
    lease_terms = plan.get("lease") or {}
    # msg-126 section 0: the plan's lease.agent is a default, not a statement of who is running. The 16:01 launch took
    # the lease as "Cursor" because that is what the plan says, while QA was the lane running it; the launch was then
    # discarded and its own stack had to be cleaned by hand. Refuse instead of guessing.
    if not args.agent and not args.preflight_only:   # --preflight-only starts nothing and holds nothing
        print("[soak] --agent is required: the lease names the lane holding the card, and the plan's lease.agent cannot know "
              "which lane is running it (msg-126 section 0). Pass --agent <lane>.")
        return EXIT_USAGE
    agent = args.agent or lease_terms.get("agent", "OpenCode")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    if args.resume:
        out_dir = Path(args.resume)
    else:
        out_dir = Path(args.out_root) / (args.run_id or f"{stamp}_{sha[:8]}{'_SHAKEDOWN' if args.shakedown else ''}")
    clock = SystemClock()
    ttl_min = int((plan["shakedown"]["duration_s"] if args.shakedown else plan["duration_s"]) / 60) + 120
    lease = LiveLease(root, args.python, agent, lease_terms.get("app", "soak"), f"{lease_terms.get('task', 'Z-249 soak')}{' SHAKEDOWN' if args.shakedown else ''}",
                      ttl_min, float(lease_terms.get("min_dedicated_mb", 8000)), float(lease_terms.get("min_shared_mb", 3200)))
    core_bin = Path(args.core_bin) if args.core_bin else None
    stack = LiveStack(root, args.python, args.gateway, core_bin, args.ckpts_dir or None, args.attach, out_dir / "logs")
    runner = LiveRunner(root, args.python, args.gateway, stack.child_env(), out_dir / "logs")
    host = LiveHost(root, root)
    env = Env(clock, host, lease, stack, runner, FilePlanSource(plan_path), root)
    soak = Soak(plan, env, out_dir, shakedown=args.shakedown, allow_proposed=args.allow_proposed, allow_stale_core=args.allow_stale_core and (args.shakedown or args.preflight_only),
                resume=bool(args.resume))
    if args.preflight_only:
        soak.t_start = clock.now()
        checks = soak.preflight()
        for c in checks:
            print(f"  {'PASS' if c.ok else 'FAIL'}  {c.name}: {c.detail}")
        bad = [c for c in checks if not c.ok]
        print(f"[soak] preflight {'GREEN' if not bad else 'RED'} ({len(checks) - len(bad)} of {len(checks)})")
        return EXIT_PASS if not bad else EXIT_PREFLIGHT
    keep_awake()
    final = soak.run()
    print(f"[soak] {final['verdict']}: {final['jobs']['ok']} of {final['jobs']['total']} jobs ok in {final['active_s']} s; "
          f"{len(final['findings'])} findings; abort {final['abort']}")
    print(f"[soak] receipts in {out_dir}")
    if final["verdict"].endswith("PREFLIGHT_FAILED"):
        for c in final["preflight"]:
            if not c["ok"]:
                print(f"  FAIL  {c['name']}: {c['detail']}")
        return EXIT_PREFLIGHT
    if "ABORTED" in final["verdict"]:
        return EXIT_ABORTED
    if "INCOMPLETE" in final["verdict"]:
        return EXIT_INCOMPLETE
    return EXIT_PASS if final["verdict"].endswith("PASS") else EXIT_FINDINGS


if __name__ == "__main__":
    sys.exit(main())

"""Z-256 qualification pass legs (msg-066 item 4; Argon msg-126 section 3).

AUTHORED 2026-11-01 under the soak window, UNEXECUTED. It runs at the soak's close,
in QA's leased window, one leg at a time. Three legs, each judged from receipts:

1. fault-suites  - the IPC fault suites as they stand (CPU probes, exit-code judged).
2. switching     - model switching cold/warm per hybrid cell (Z-185 apparatus), run as a
                   six-job switching sequence (Argon msg-130 section 3(e)): A, B, C, A, B, C.
                   Every cell is cold on its first visit and warm on its second, after the
                   other two cells ran between; every job PASS, judged spill 0.0, cold and
                   warm both stamped; warm-vs-cold is reported per cell, not gated. The judge
                   takes the sequence the leg was asked to run and fails records that are not
                   that order (a lost job, A A B B C C), a revisited cell whose warm visit
                   follows no other cell, and a cold or warm visit with no denoise figure.
3. cancel        - the cancellation number measured on the core's own events:
                   a job cancelled mid-flight must read `seconds_to_terminal_event`
                   at or under the 250 ms law (msg-091 section 1: the whole unwind,
                   request to job_released) with `lag_source == "ws_event"` (QA's gate
                   rule, Z-256 row 2026-10-31), judged spill 0.0.

A QUALIFICATION PASS RUNS THE DEFAULT SEQUENCE ONLY (Argon msg-132 ruling 2(a)). The switching leg is judged against the six jobs it was
asked for, A, B, C, A, B, C, so a run that lost jobs reads RED and a record that says "six jobs" is a record the judge checked as six. A custom
--sequence (and --allow-stale-core, which its own help always called "a look, never the pass") makes the run a DIAGNOSTIC: the receipt is filed
as <stamp>_z256_diagnostic_pass|fail.json, carries schema zethus.z256-diagnostic/v1, "diagnostic": true and a verdict that says "not a
qualification pass", and it cannot close a Z-256 criterion. A --sequence equal to the default is the default run.

The judges below are pure functions over receipt dicts so probe_qualification_pass.py
can feed them fixtures shaped like the producers' own receipts
(run_generation_test.py writes receipt["cancel"]["seconds_to_terminal_event"] and
["lag_source"]; soak/job records carry core_judged_excess_mb). Running a leg requires
the GPU lease held by this agent (Temp/gpu.lock) for the GPU legs; the fault-suites
leg is CPU-only and lease-free.

EXECUTION WIRING (Cursor, Argon msg-128 section 3 (ii); authored 2026-11-01, UNEXECUTED).
The switch and cancel runs are soak.py's own pieces: the pass starts one core and one
gateway with soak.LiveStack (the order release_session.ps1 uses), runs each job with the
runner the soak runs (tools/ops/run_generation_test.py, argv built by soak.LiveRunner from
the soak plan's frozen workloads, so a cell here is the cell the soak qualifies), and builds
each switching record with soak.job_record, the record judge_switch is shaped on. The cancel
runs add the cell session's own flags (--cancel-at denoise:3, --test-cancel-ms 250) to the
same argv and are judged from the runner's receipt. Everything the legs touch goes through a
small runtime object (LiveRuntime here; a scripted one in probe_qualification_pass.py), so
the legs' own logic runs on the CPU with no card, no process and no network.

    python tools/ops/qualification_pass.py --dry-run
    python tools/ops/qualification_pass.py fault-suites
    python tools/ops/qualification_pass.py switching cancel --preflight-only --core-bin <clean HIP set> --ckpts-dir <checkpoints> --python <ROCm interpreter>
    python tools/ops/qualification_pass.py fault-suites switching cancel --agent OpenCode --core-bin <clean HIP set> --ckpts-dir <checkpoints> --python <ROCm interpreter>

The legs come first on the line, the options after them.

Exit codes: 0 every result passed, 1 a result was RED, 2 refused (usage, plan, or the lease is not
held by --agent), 3 preflight RED, 4 the stack did not start, 5 the pass crashed (a RED receipt is written).
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
RECEIPTS = ROOT / "outputs" / "receipts"
OUT_ROOT = ROOT / "outputs" / "qualification"
LOCK = ROOT / "Temp" / "gpu.lock"
SOAK_PLAN = ROOT / "tools" / "baselines" / "soak_plan.json"

CANCEL_LAW_S = 0.250          # msg-091 section 1: request to job_released, free included
SPILL_LAW_MB = 0.0            # AGENTS.md rule 4

FAULT_SUITES = (
    ("ipc_protocol", "{python} tools/ops/probe_ipc_protocol.py"),
    ("ipc_adapters", "{python} tools/ops/probe_ipc_adapters.py"),
    ("cell_check_selftest", "{python} native/tools/gateway_session/cell_check.py --self-test"),
    ("h3_cell_check_selftest", "{python} native/tools/gateway_session/h3_cell_check.py --self-test"),
)

# The hybrid cells the pass switches between and cancels on: the frozen stat-suite rows.
CELLS = ("ltx25-short", "h3-short", "h3-fasth3-omni-short")

LEGS = ("fault-suites", "switching", "cancel")
GPU_LEGS = ("switching", "cancel")

# The switching leg's default order (Argon msg-130 section 3(e): cold and warm per cell run as a six-job switching sequence):
# A -> B -> C -> A -> B -> C. A cell's first visit is its cold figure and its second, after the other two cells ran, its warm one.
SEQUENCE = CELLS + CELLS

# The cancel runs' trigger: the runner's --cancel-at STATUS:STEP, the cell session's c2 (cell_session.ps1). Every cell above is a native route, and the soak's own
# receipts for all three carry step_progress events whose status is "denoise" (nine or twelve of them), so step 3 is mid-denoise on each.
CANCEL_AT = "denoise:3"
CANCEL_BUDGET_MS = 250        # the runner's --test-cancel-ms: its own check beside this pass's judge (the baseline's tolerances.cancel.cancel_latency_ms_max)

JOB_SLACK_S = 120.0           # soak.Soak._run_job's own: the runner's --timeout plus this is how long a job may run before the client is killed
IDLE_GRACE_S = 60.0           # the soak plan's unhealthy_grace_s: between jobs the gateway is ok, the core alive and no job active
IDLE_POLL_S = 2.0

EXIT_PASS, EXIT_RED, EXIT_REFUSED, EXIT_PREFLIGHT, EXIT_STACK, EXIT_CRASH = 0, 1, 2, 3, 4, 5


# ---------------------------------------------------------------- judges (pure)
def judge_fault_suite(name: str, exit_code: int) -> dict:
    return {"leg": "fault-suites", "suite": name, "ok": exit_code == 0,
            "detail": f"exit {exit_code}"}


def judge_cancel(receipt: dict) -> dict:
    """One generation-proof receipt's cancel, judged on the core's own events."""
    cancel = receipt.get("cancel") or {}
    lag = cancel.get("seconds_to_terminal_event")
    source = cancel.get("lag_source")
    spill = receipt.get("core_judged_excess_mb", receipt.get("peak_shared_spill_mb"))
    vram = receipt.get("vram")
    worker = vram.get("peak_shared_spill_mb") if isinstance(vram, dict) else None     # a runner receipt keeps the worker's judged spill here
    verdict = receipt.get("verdict")
    problems = []
    if lag is None:
        problems.append("the receipt carries no cancel.seconds_to_terminal_event")
    elif lag > CANCEL_LAW_S:
        problems.append(f"cancel unwind {lag:.3f} s exceeds the 250 ms law")
    if source != "ws_event":
        problems.append(f"lag_source is {source!r}, not 'ws_event' (the gate reads the core's own events)")
    if spill is None:
        problems.append("the receipt carries no judged spill figure")
    elif spill > SPILL_LAW_MB:
        problems.append(f"judged spill {spill} MB above 0.0")
    if isinstance(worker, (int, float)) and worker > SPILL_LAW_MB:
        problems.append(f"the worker's judged spill {worker} MB is above 0.0")
    if verdict is not None and verdict != "PASS":
        problems.append(f"the runner's own verdict is {verdict!r}")
    return {"leg": "cancel", "ok": not problems, "lag_s": lag, "lag_source": source,
            "spill_mb": spill, "worker_spill_mb": worker, "verdict": verdict, "problems": problems}


def _stamped(job: dict) -> bool:
    """A job record that carries a usable denoise figure: a number above zero (the soak's denoise_ms is None when it could not read one)."""
    figure = job.get("denoise_ms")
    return isinstance(figure, (int, float)) and not isinstance(figure, bool) and figure > 0


def judge_switch(jobs: list[dict], sequence=None) -> dict:
    """A->B->...->A job records: all PASS, spill 0.0, the first cell cold and then warm, every revisited cell reported cold and warm.

    The default sequence is six jobs (A, B, C, A, B, C; Argon msg-130 section 3(e)), so the first cell's warm figure is its SECOND visit, not the leg's last job;
    a three-job A, B, A is the shortest switch the judge accepts.

    Three ways the first version let a bad run read GREEN (ZCode-2's read of 200536c, msg-131 item 1, and QA's agreement), each closed here:
      * `sequence` is the order the leg was asked to run (run_switching passes it). When it is given the records must be exactly that, job for job, so a run that lost
        jobs or ran another order is not the run that was claimed: A, A, B, B, C, C and a five-job run both fail. Without it the judge takes the records on their own terms.
      * a cell visited more than once must have another cell run between its first and last visits (else its "warm" figure follows no switch), and both of those
        visits must carry a denoise figure (a missing one is a problem, not a skipped ratio).
      * the verdict names what it judged (jobs_judged, cells_judged, judged_sequence, and expected_sequence when one was given), so a three-job A, B, A reads as a
        two-cell switch and not as the six-job one."""
    problems = []
    judged = [j.get("workload") for j in jobs]
    if len(jobs) < 3:
        problems.append(f"the switch leg needs at least 3 jobs (A cold, B, A warm), got {len(jobs)}")
    if sequence is not None and judged != list(sequence):
        problems.append(f"the records are not the sequence the leg was asked to run: judged {len(judged)} job(s) [{', '.join(map(str, judged))}], "
                        f"asked for {len(list(sequence))} [{', '.join(map(str, sequence))}]")
    for job in jobs:
        if job.get("verdict") != "PASS":
            problems.append(f"job {job.get('workload')} verdict {job.get('verdict')!r}")
        elif job.get("ok") is False:
            problems.append(f"job {job.get('workload')} failed the soak's own job judging: {job.get('failure')}")
        excess = job.get("core_judged_excess_mb")
        if excess is not None and excess > SPILL_LAW_MB:
            problems.append(f"job {job.get('workload')} judged core excess {excess} MB")
    first_cell = jobs[0].get("workload") if jobs else None
    first_visits = [j for j in jobs if j.get("workload") == first_cell]
    cold_warm = None
    if len(jobs) >= 3 and len(first_visits) >= 2:
        cold, warm = first_visits[0], first_visits[-1]
        c_ms, w_ms = cold.get("denoise_ms"), warm.get("denoise_ms")
        if _stamped(cold) and _stamped(warm):          # a missing figure is named below, per cell; here it only means there is no ratio to give
            cold_warm = {"workload": first_cell, "cold_ms": c_ms, "warm_ms": w_ms,
                         "warm_over_cold": round(w_ms / c_ms, 4)}
    elif len(jobs) >= 3:
        problems.append("the switch leg must return to its first cell (A, B, A)")
    visits: dict = {}
    for index, workload in enumerate(judged):
        visits.setdefault(workload, []).append(index)
    for workload, at in visits.items():
        if len(at) < 2:
            continue                       # a cell visited once owes no cold/warm pair
        cold_at, warm_at = at[0], at[-1]
        if all(judged[k] == workload for k in range(cold_at, warm_at + 1)):
            problems.append(f"cell {workload}: its warm visit (job {warm_at}) follows its cold visit (job {cold_at}) with no other cell between, so it is not a switch")
        for label, k in (("cold", cold_at), ("warm", warm_at)):
            if not _stamped(jobs[k]):
                problems.append(f"cell {workload}: its {label} visit (job {k}) carries no denoise figure, so cold and warm are not both stamped")
    return {"leg": "switching", "ok": not problems, "cold_warm": cold_warm,
            "cold_warm_by_cell": cold_warm_by_cell(jobs), "jobs_judged": len(jobs), "cells_judged": len(visits),
            "judged_sequence": judged, "expected_sequence": None if sequence is None else list(sequence), "problems": problems}


def cold_warm_by_cell(jobs: list[dict]) -> dict:
    """Every cell the sequence visits more than once: its first visit against its last (reported, not gated).

    The ratio is given only when both figures measure the same thing: the soak's denoise figure names its source (the engine's own denoising time, the timeline's
    denoising steps, a span), and a cold figure from one source over a warm figure from another is not a ratio."""
    visits: dict = {}
    for job in jobs:
        visits.setdefault(job.get("workload"), []).append(job)
    out = {}
    for workload, rows in visits.items():
        if len(rows) < 2:
            continue
        first, last = rows[0], rows[-1]
        cold_ms, warm_ms = first.get("denoise_ms"), last.get("denoise_ms")
        same = first.get("denoise_source") == last.get("denoise_source")
        entry = {"visits": len(rows), "cold_ms": cold_ms, "warm_ms": warm_ms, "source": first.get("denoise_source"), "same_measure": same}
        if cold_ms and warm_ms and same:
            entry["warm_over_cold"] = round(warm_ms / cold_ms, 4)
        out[workload] = entry
    return out


def denoise_sources(results: list[dict]) -> dict:
    """Which span each workload's denoise figure carries, read off the switching jobs' own records.

    The soak names the source beside every figure (soak.denoise_measurement): the engine's own denoising time on a native route, the timeline's denoising groups, or the
    runner's first-event-to-last span. That last one is the span Z-263 changed (the first text layer to the last VAE tile before it, the denoising steps after it), so a row
    from one source is not comparable with a row from another, and a row from the span source is not comparable across the Z-263 landing. The receipt names the sources
    rather than leaving the reader to assume continuity (ZCode-1's 17:40 letter, section 4)."""
    seen: dict = {}
    for result in results:
        for job in result.get("jobs") or []:
            if isinstance(job, dict):
                seen.setdefault(job.get("workload"), set()).add(job.get("denoise_source"))
    return {str(wid): sorted(str(s) for s in sources) for wid, sources in seen.items()}


def load_soak():
    """soak.py, imported on first use: the GPU legs run, parse and record a job the way the soak does, from its own classes rather than a copy of them.

    It has no side effects at import (its constants and classes only), and sits beside this file."""
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    import soak
    return soak


def cancel_judge_input(receipt: dict) -> dict:
    """A runner receipt in the shape judge_cancel reads.

    The judge looks for the core's judged excess at the top of the receipt, where a soak job record keeps it; a raw runner receipt keeps the core's own samples under
    core_vram. The figure is built the soak's way (soak.core_memory_of: the core's peak shared memory less Z-268's 80 MB contract and the 256 MB floor). It is set even
    when it cannot be built (None), so a hybrid cell whose core was not sampled reads 'no judged spill figure' and is not quietly judged on the worker's number alone. A receipt
    that already carries the figure at the top (a soak job record does) and has no core samples keeps it."""
    judged = dict(receipt)
    figure = load_soak().core_memory_of(receipt)["judged_excess_mb"]
    if figure is None and isinstance(receipt.get("core_judged_excess_mb"), (int, float)):
        figure = receipt["core_judged_excess_mb"]
    judged["core_judged_excess_mb"] = figure
    return judged


# ---------------------------------------------------------------- the cells
def load_cells(plan_path, wanted=CELLS):
    """The frozen workloads the legs run, by id, from the soak plan: the pass runs the soak's own requests.

    Returns (cells, plan sha256). Raises ValueError for a plan that cannot be read, lacks a cell, or lists a cell that is not a native route (a legacy cell has no
    core to cancel on and none to judge)."""
    try:
        plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"cannot read the plan {plan_path}: {exc}") from exc
    listed = plan.get("workloads") if isinstance(plan, dict) else None
    by_id = {w.get("id"): w for w in (listed or []) if isinstance(w, dict)}
    missing = [c for c in wanted if c not in by_id]
    if missing:
        raise ValueError("the plan has no workload named " + ", ".join(missing))
    cells = {c: by_id[c] for c in wanted}
    legacy = [c for c, w in cells.items() if not isinstance(w.get("request"), dict) or w["request"].get("expect_engine") not in ("hybrid", "native")]
    if legacy:
        raise ValueError("cells that are not native routes: " + ", ".join(legacy))
    untimed = [c for c, w in cells.items() if not isinstance(w.get("timeout_s"), (int, float))]
    if untimed:
        raise ValueError("cells with no timeout_s: " + ", ".join(untimed))
    return cells, load_soak().plan_hash(plan)


# ---------------------------------------------------------------- execution
def lease_held_by(agent: str, lock=LOCK) -> bool:
    try:
        held = json.loads(Path(lock).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(held, dict) and held.get("agent") == agent


def run_fault_suites(python: str) -> list[dict]:
    results = []
    for name, template in FAULT_SUITES:
        cmd = template.format(python=python).split()
        code = subprocess.run(cmd, cwd=str(ROOT)).returncode
        results.append(judge_fault_suite(name, code))
    return results


class LiveRuntime:
    """What the GPU legs touch, live: soak.py's own stack and runner behind the small surface the legs use.

    now, sleep, preflight, start, stop, health, core_alive, core_info, cancel_active, detail, run_job and record. probe_qualification_pass.py drives the same surface
    with a scripted object. `spawn` is subprocess.run; the probe passes a fake to read the argv and the receipt parsing without starting anything."""

    def __init__(self, soak, stack, runner, log_dir, allow_stale_core=False, spawn=subprocess.run):
        self.soak, self.stack, self.runner, self.log_dir = soak, stack, runner, Path(log_dir)
        self.allow_stale_core, self.spawn = allow_stale_core, spawn

    def now(self) -> float:
        return time.time()

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)

    def preflight(self) -> list:
        """(name, ok, detail) rows; nothing is started or held."""
        checks = []
        ok, detail = self.stack.preflight_stack()
        checks.append(("the stack can start", bool(ok), detail))
        pending = self.soak.LiveHost(ROOT, ROOT).pending_jobs()
        checks.append(("no filed jobs", pending == 0, f"{pending} job(s) in Temp/gpu_jobs/pending"))
        try:
            info = self.stack.core_info()
        except Exception as exc:                                  # noqa: BLE001 - an unreadable freshness check is a RED row, not a crash
            info = {"fresh": None, "reason": f"{type(exc).__name__}: {exc}", "built_from": ""}
        fresh = info.get("fresh")
        unknown_ok = bool(self.allow_stale_core or (self.stack.attach and fresh is None))
        checks.append(("the core is fresh", fresh is True or unknown_ok,
                       f"built from {info.get('built_from') or 'unknown'}: {info.get('reason') or ('fresh' if fresh else 'not fresh')}"))
        return checks

    def start(self):
        return self.stack.start()

    def stop(self) -> None:
        self.stack.stop()

    def health(self):
        return self.stack.health()

    def core_alive(self) -> bool:
        return self.stack.core_alive()

    def core_info(self) -> dict:
        return self.stack.core_info()

    def cancel_active(self) -> None:
        self.stack.cancel_active()

    def detail(self, job_id):
        return self.stack.job_detail(job_id)

    def record(self, index, workload, tag, run, start_s, finish_s) -> dict:
        return self.soak.job_record(index, workload, tag, run, start_s, finish_s, ROOT)

    def run_job(self, workload, tag, timeout_s, extra_args=()):
        """One run of the generation runner against the gateway, as soak.LiveRunner.run does it, with extra arguments after the plan's own."""
        argv = self.runner.argv(workload, tag) + [str(a) for a in extra_args]
        self.log_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.log_dir / (tag + ".log")
        try:
            proc = self.spawn(argv, cwd=str(ROOT), env=self.runner.env, capture_output=True, text=True, timeout=timeout_s, encoding="utf-8", errors="replace")
        except subprocess.TimeoutExpired as exc:
            raw = exc.stdout
            log_path.write_text(raw if isinstance(raw, str) else (raw or b"").decode("utf-8", "replace"), encoding="utf-8")
            return self.soak.RunResult(-1, None, None, [], timed_out=True)
        text = (proc.stdout or "") + (proc.stderr or "")
        log_path.write_text(text, encoding="utf-8")
        found = re.findall(r"^\s*receipt:\s*(.+?)\s*$", text, re.M)
        path = found[-1] if found else None
        receipt = None
        if path and Path(path).is_file():
            try:
                receipt = json.loads(Path(path).read_text(encoding="utf-8"))
            except Exception:                                     # noqa: BLE001 - an unreadable receipt is a missing one, and the leg says so
                receipt = None
        return self.soak.RunResult(proc.returncode, path, receipt, text.splitlines()[-6:])


def build_live_runtime(args, log_dir) -> LiveRuntime:
    soak = load_soak()
    core_bin = Path(args.core_bin) if args.core_bin else None
    stack = soak.LiveStack(ROOT, args.python, args.gateway, core_bin, args.ckpts_dir or None, args.attach, Path(log_dir))
    runner = soak.LiveRunner(ROOT, args.python, args.gateway, stack.child_env(), Path(log_dir))
    return LiveRuntime(soak, stack, runner, log_dir, allow_stale_core=args.allow_stale_core)


def wait_idle(rt, grace_s: float = IDLE_GRACE_S, poll_s: float = IDLE_POLL_S):
    """Between jobs: the gateway ok, the core alive and no job active (the soak's stack gate, without its abort bookkeeping). Returns (idle, why)."""
    began = rt.now()
    while True:
        health = rt.health()
        gateway_ok = isinstance(health, dict) and health.get("status") == "ok"
        core_ok = rt.core_alive()
        busy = health.get("active_job_id") if gateway_ok else None
        if gateway_ok and core_ok and not busy:
            return True, "idle"
        waited = rt.now() - began
        if waited >= grace_s:
            if not core_ok:
                return False, f"the core was gone for {waited:.0f} s"
            if not gateway_ok:
                return False, f"the gateway reported {health.get('status') if isinstance(health, dict) else 'nothing'} for {waited:.0f} s"
            return False, f"job {busy} was still active {waited:.0f} s after the previous job ended"
        rt.sleep(poll_s)


def run_one(rt, workload, tag, extra_args=()):
    """One job: (run result, start, finish). A client that timed out is killed but the job is not, so the gateway is asked to unwind it before the next one."""
    begun = rt.now()
    run = rt.run_job(workload, tag, float(workload["timeout_s"]) + JOB_SLACK_S, tuple(extra_args))
    if run.timed_out:
        rt.cancel_active()
    return run, begun, rt.now()


def run_switching(rt, cells: dict, sequence, stamp: str) -> dict:
    """The switching leg: the sequence's jobs one after another through one gateway and one core, each recorded the soak's way, judged by judge_switch.

    The leg stops at its first failed job (the rest would not be a switch from a known state) and says so beside the judge's own findings."""
    jobs, stopped = [], None
    for index, wid in enumerate(sequence):
        idle, why = wait_idle(rt)
        if not idle:
            stopped = f"the stack was not idle before job {index} ({wid}): {why}"
            break
        workload = cells[wid]
        tag = f"qual-{stamp}-sw{index:02d}-{wid}"
        run, begun, finished = run_one(rt, workload, tag)
        rec = rt.record(index, workload, tag, run, begun, finished)
        jobs.append(rec)
        print(f"  switching job {index} {wid}: {rec.get('verdict')} ok={rec.get('ok')} {rec.get('failure') or ''} wall {rec.get('wall_s')} s denoise {rec.get('denoise_ms')} ms")
        if not rec.get("ok"):
            stopped = f"job {index} ({wid}) failed: {rec.get('failure')}"
            break
    result = judge_switch(jobs, sequence)
    if stopped:
        result["ok"] = False
        result["problems"].append("the leg stopped early: " + stopped)
    result["sequence"] = list(sequence)
    result["jobs"] = jobs
    return result


def run_cancels(rt, cells: dict, order, stamp: str, cancel_at: str = CANCEL_AT, budget_ms: int = CANCEL_BUDGET_MS) -> list[dict]:
    """The cancel leg: each cell once, cancelled at `cancel_at`, judged from the runner's receipt.

    The runner stamps the lag from the telemetry socket's own terminal event (lag_source ws_event); the gateway's own record of the unwind (cancel_latency_ms on
    GET /api/v1/jobs/<id>) is kept beside it and the difference is the share that is not the worker's unwind: reported, not gated."""
    results = []
    for index, wid in enumerate(order):
        idle, why = wait_idle(rt)
        if not idle:
            results.append({"leg": "cancel", "workload": wid, "ok": False, "problems": [f"the stack was not idle before the cancel run on {wid}: {why}"]})
            break
        workload = cells[wid]
        tag = f"qual-{stamp}-cx{index:02d}-{wid}"
        run, _begun, _finished = run_one(rt, workload, tag, ("--cancel-at", cancel_at, "--test-cancel-ms", str(int(budget_ms))))
        receipt = run.receipt if isinstance(run.receipt, dict) else None
        if receipt is None:
            how = "the runner timed out" if run.timed_out else f"the runner exited {run.exit_code}"
            result = {"leg": "cancel", "ok": False, "lag_s": None, "lag_source": None, "spill_mb": None, "worker_spill_mb": None, "verdict": None,
                      "problems": [f"no receipt came back ({how})"]}
        else:
            result = judge_cancel(cancel_judge_input(receipt))
        result.update({"workload": wid, "tag": tag, "receipt": run.receipt_path, "runner_exit": run.exit_code, "cancel_at": cancel_at})
        job_id = receipt.get("job_id") if receipt else None
        detail = rt.detail(job_id) if job_id else None
        gateway_ms = detail.get("cancel_latency_ms") if isinstance(detail, dict) else None
        if isinstance(gateway_ms, (int, float)) and not isinstance(gateway_ms, bool):
            result["gateway_unwind_ms"] = gateway_ms
            if isinstance(result.get("lag_s"), (int, float)):
                result["driver_minus_gateway_ms"] = round(result["lag_s"] * 1000.0 - gateway_ms, 1)
        results.append(result)
        lag = result.get("lag_s")
        print(f"  cancel {wid}: {'PASS' if result['ok'] else 'RED'} lag {'%.0f ms' % (lag * 1000.0) if isinstance(lag, (int, float)) else 'none'} "
              f"({result.get('lag_source')}) {'; '.join(result['problems'])}")
    return results


def run_gpu_legs(rt, legs, cells: dict, sequence, cancel_at: str, stamp: str) -> list[dict]:
    """Start the stack, run the requested GPU legs (switching first, then cancel), and stop the stack whatever happens."""
    results = []
    try:
        started, detail = rt.start()
        print(f"[stack] {detail}")
        if not started:
            return [{"leg": "stack", "ok": False, "problems": [f"the stack did not start: {detail}"]}]
        if "switching" in legs:
            results.append(run_switching(rt, cells, sequence, stamp))
        if "cancel" in legs:
            results += run_cancels(rt, cells, CELLS, stamp, cancel_at)
    finally:
        rt.stop()
    return results


# ---------------------------------------------------------------- the command
def diagnostic_reasons(gpu_legs, sequence, allow_stale_core: bool = False) -> list[str]:
    """Why a run is not a qualification pass (Argon msg-132 ruling 2(a)); an empty list means it is the pass.

    The switching leg qualifies only on the default sequence, the six jobs the judge is asked to check, and a GPU leg qualifies only on a core that was checked fresh.
    A --sequence that is not the default, and --allow-stale-core, make the run a diagnostic: it is filed and named as one and cannot close a Z-256 criterion."""
    reasons = []
    if "switching" in gpu_legs and list(sequence) != list(SEQUENCE):
        reasons.append(f"a custom --sequence ({', '.join(sequence) or 'empty'}) instead of the default six jobs ({', '.join(SEQUENCE)})")
    if gpu_legs and allow_stale_core:
        reasons.append("--allow-stale-core accepted a core that was not checked fresh")
    return reasons


def parse_args(argv: list[str]):
    ap = argparse.ArgumentParser(prog="qualification_pass.py", description="Z-256 qualification pass: fault suites, model switching and the cancel number, judged from receipts")
    ap.add_argument("legs", nargs="*", help="fault-suites, switching and/or cancel (none named: fault-suites alone)")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and exit 0: no lease read, no process, no file")
    ap.add_argument("--preflight-only", action="store_true", help="run the GPU legs' checks against the live machine, then exit: no stack, no job, no receipt")
    ap.add_argument("--agent", default="", help="the agent holding the GPU lease (Temp/gpu.lock); the GPU legs refuse without it, and nothing is assumed")
    ap.add_argument("--core-bin", default="", help="directory holding zethus-core.exe and the plugins (the clean HIP set)")
    ap.add_argument("--ckpts-dir", default="", help="the checkpoints directory the core and gateway read (ZETHUS_CKPTS_DIR)")
    ap.add_argument("--python", default=sys.executable, help="the interpreter for the gateway and the runner (the ROCm one)")
    ap.add_argument("--gateway", default="http://127.0.0.1:31100")
    ap.add_argument("--attach", action="store_true", help="use a stack someone else started (soak.py's --attach): nothing is started or stopped")
    ap.add_argument("--allow-stale-core", action="store_true", help="accept a core that is not fresh: a look, never the pass (the receipt is filed as a diagnostic)")
    ap.add_argument("--plan", default=str(SOAK_PLAN), help="the soak plan whose frozen workloads are the cells")
    ap.add_argument("--sequence", default=None,
                    help="DIAGNOSTIC: a switching order other than the default (" + ",".join(SEQUENCE) + ": each cell cold, then warm) makes the run a diagnostic; "
                         "its receipt names itself not a qualification pass and cannot close a Z-256 criterion")
    ap.add_argument("--cancel-at", default=CANCEL_AT, help="the runner's STATUS:STEP trigger for the cancel runs")
    args = ap.parse_args(argv)
    unknown = [leg for leg in args.legs if leg not in LEGS]
    if unknown:
        ap.error("unknown leg " + ", ".join(unknown) + "; the legs are " + ", ".join(LEGS))
    return args


def safe(call):
    try:
        return call()
    except Exception as exc:                                      # noqa: BLE001 - evidence for the receipt, never a reason to lose it
        return {"error": f"{type(exc).__name__}: {exc}"}


def main(argv: list[str], *, lock=LOCK, receipts=RECEIPTS, out_root=OUT_ROOT, runtime_factory=None, fault_suite_runner=None) -> int:
    args = parse_args(argv[1:])
    legs = list(args.legs) or ["fault-suites"]
    gpu_legs = [leg for leg in GPU_LEGS if leg in legs]
    sequence = list(SEQUENCE) if args.sequence is None else [s.strip() for s in args.sequence.split(",") if s.strip()]
    reasons = diagnostic_reasons(gpu_legs, sequence, args.allow_stale_core)
    if args.dry_run:
        print("Z-256 qualification pass (authored 2026-11-01, unexecuted in the soak window)")
        print("  leg fault-suites (CPU): " + ", ".join(n for n, _ in FAULT_SUITES))
        print(f"  leg switching (GPU, leased): {' -> '.join(sequence)}; one core and one gateway started by the pass, each job the soak's own runner and record")
        print(f"  leg cancel (GPU, leased): cancel per cell ({', '.join(CELLS)}) at {args.cancel_at}, law {CANCEL_LAW_S} s on ws_event, judged spill 0.0")
        print("  GPU legs need --agent (the lease holder), --core-bin, --ckpts-dir and --python (the ROCm interpreter)")
        if reasons:
            print("  NOT A QUALIFICATION PASS: " + "; ".join(reasons) + " (the receipt would be filed as a diagnostic)")
        return EXIT_PASS
    if args.preflight_only and not gpu_legs:
        print("[preflight] nothing to check: only the GPU legs have a preflight")
        return EXIT_PASS
    cells, plan_sha = {}, None
    if gpu_legs:
        if not args.preflight_only:                               # a preflight reads the machine and holds nothing, so it needs no lease and no agent
            if not args.agent:
                print(f"[refused] GPU legs {gpu_legs} need --agent, the agent that holds the lease; none is assumed")
                return EXIT_REFUSED
            if not lease_held_by(args.agent, lock):
                print(f"[refused] GPU legs {gpu_legs} need the lease held by {args.agent} ({lock})")
                return EXIT_REFUSED
        try:
            cells, plan_sha = load_cells(args.plan)
        except ValueError as exc:
            print(f"[refused] {exc}")
            return EXIT_REFUSED
        unknown = [s for s in sequence if s not in cells]
        if unknown:
            print(f"[refused] the switching sequence names cells the pass does not run: {', '.join(unknown)} (the cells are {', '.join(CELLS)})")
            return EXIT_REFUSED
    if reasons:
        print("[diagnostic] NOT A QUALIFICATION PASS: " + "; ".join(reasons) + "; this run's receipt is filed as a diagnostic")
    stamp = time.strftime("%Y%m%d-%H%M%S")
    rt = None
    if gpu_legs:
        rt = (runtime_factory or build_live_runtime)(args, Path(out_root) / stamp / "logs")
        checks = rt.preflight()
        for name, ok, detail in checks:
            print(f"  {'PASS' if ok else 'FAIL'}  {name}: {detail}")
        bad = [c for c in checks if not c[1]]
        if bad:
            print(f"[preflight] RED ({len(checks) - len(bad)} of {len(checks)})")
            return EXIT_PREFLIGHT
        print(f"[preflight] GREEN ({len(checks)} checks)")
        if args.preflight_only:
            return EXIT_PASS
    results, crashed = [], None
    begun = time.strftime("%Y-%m-%dT%H:%M:%S")
    try:
        if "fault-suites" in legs:
            results += (fault_suite_runner or run_fault_suites)(sys.executable)
        if gpu_legs:
            results += run_gpu_legs(rt, gpu_legs, cells, sequence, args.cancel_at, stamp)
    except Exception as exc:                                      # noqa: BLE001 - a crash is a RED result with a receipt, not a silent exit
        crashed = f"{type(exc).__name__}: {exc}"
        results.append({"leg": "crash", "ok": False, "problems": [crashed], "traceback": traceback.format_exc()[-2000:]})
    ok = bool(results) and all(r.get("ok") for r in results)
    stack_failed = any(r.get("leg") == "stack" and not r.get("ok") for r in results)
    Path(receipts).mkdir(parents=True, exist_ok=True)
    kind = "diagnostic" if reasons else "qualification"
    out = Path(receipts) / f"{stamp}_z256_{kind}_{'pass' if ok else 'fail'}.json"
    verdict = "PASS" if ok else "FAIL"
    if reasons:
        verdict = f"DIAGNOSTIC {verdict} - not a qualification pass: " + "; ".join(reasons)
    doc = {"schema": f"zethus.z256-{kind}/v1", "ok": ok, "diagnostic": bool(reasons), "not_a_qualification_pass": reasons, "verdict": verdict,
           "legs": legs, "results": results, "agent": args.agent or None, "stamp": stamp,
           "started": begun, "finished": time.strftime("%Y-%m-%dT%H:%M:%S"), "sequence": sequence if "switching" in gpu_legs else None,
           "cancel_at": args.cancel_at if "cancel" in gpu_legs else None, "plan_sha256": plan_sha, "argv": argv[1:],
           "core": safe(rt.core_info) if rt is not None else None, "denoise_sources": denoise_sources(results)}
    out.write_text(json.dumps(doc, indent=1, default=str), encoding="utf-8")
    for wid, sources in doc["denoise_sources"].items():
        print(f"  denoise figure of {wid}: {', '.join(sources)}")
    print(f"[{'DIAGNOSTIC ' if reasons else ''}{'PASS' if ok else 'FAIL'}] {len(results)} result(s); receipt {out}")
    if reasons:
        print("  NOT A QUALIFICATION PASS: " + "; ".join(reasons) + "; this receipt cannot close a Z-256 criterion")
    if crashed:
        return EXIT_CRASH
    if stack_failed:
        return EXIT_STACK
    return EXIT_PASS if ok else EXIT_RED


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

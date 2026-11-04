"""Z-372 second half: the card-train runner.

Reads a manifest (`Temp/gpu_manifests/*.json`), takes the GPU lease under its own agent name,
submits each job through the gateway, ends a window on a rule, writes one receipt per window, and
**yields to `owner-studio`** the moment the owner asks for the card.

The design rule that makes this testable without a card: every decision is a **pure function**, and
every side effect goes through a seam the caller passes in -

    should_stop(state, rules, now)      -> (bool, reason)   the window's stop rules
    should_yield(state, now)            -> (bool, reason)   the owner's claims on the card
    window_receipt(window)              -> dict             one receipt per window

so `probe_run_queue.py` drives the whole loop with fakes and no process is started by the probe.

Three yield conditions, from the manifest's own contract, and the runner never takes the card back
from the owner:

1. `owner-studio` holds the lease (the owner's Studio started);
2. `Temp/owner_back.flag` appears;
3. a process that is not Zethus holds more than 15 % of the card for 10 s.

    python tools/ops/run_queue.py --manifest Temp/gpu_manifests/train1.json [--dry-run]
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LEADER = "queue-runner"
OWNER = "owner-studio"
FOREIGN_GPU_PERCENT = 15.0
FOREIGN_GPU_SECONDS = 10.0


# --------------------------------------------------------------------------------- the pure decisions
@dataclass
class WindowState:
    """Everything a stop or yield rule may look at, filled by the caller each tick."""
    job_id: str = ""
    jobs_done: int = 0
    jobs_total: int = 0
    started: float = 0.0
    now: float = 0.0
    judged_spill_mb: float = 0.0
    peak_dedicated_mb: float = 0.0
    job_budget_s: float = 0.0
    lease_holder: str = ""
    owner_flag: bool = False
    foreign_gpu_percent: float = 0.0
    foreign_since: float = 0.0
    failures: list[str] = field(default_factory=list)
    host_ram_available_mb: float | None = None       # Z-400: the figure the plan's stop rule reads
    results: list = field(default_factory=list)      # one row per job the window ran or skipped
    jobs_walked: int = 0                             # Z-460: a --dry-run counts the jobs it READ here, never as jobs_done


def should_yield(state: WindowState, now: float | None = None) -> tuple[bool, str]:
    """The owner's claims on the card. Checked FIRST: the runner yields, the owner never waits."""
    now = state.now if now is None else now
    if state.lease_holder == OWNER:
        return True, "owner-studio holds the lease"
    if state.owner_flag:
        return True, "Temp/owner_back.flag exists"
    if state.lease_holder and state.lease_holder != LEADER:
        # Z-372 live: the lease is one card, one holder. Another agent taking it ends this window; the
        # runner never keeps running beside a holder it did not start.
        return True, f"{state.lease_holder} holds the lease"
    if (state.foreign_gpu_percent > FOREIGN_GPU_PERCENT
            and state.foreign_since and (now - state.foreign_since) >= FOREIGN_GPU_SECONDS):
        return True, (f"a process that is not Zethus has held more than {FOREIGN_GPU_PERCENT:g} % of "
                      f"the card for {now - state.foreign_since:.0f} s")
    return False, ""


def should_stop(state: WindowState, rules: dict, now: float | None = None) -> tuple[bool, str]:
    """The window's stop rules: a spill, a peak, a wall budget, a deadline, or a failure."""
    now = state.now if now is None else now
    if state.failures:
        return True, "a job failed: " + state.failures[-1]
    spill_above = rules.get("judged_spill_mb_above")
    if spill_above is not None and state.judged_spill_mb > float(spill_above):
        return True, f"the judged spill reached {state.judged_spill_mb:.1f} MB (bar {spill_above:g} MB)"
    peak_above = rules.get("peak_dedicated_mb_above")
    if peak_above is not None and state.peak_dedicated_mb > float(peak_above):
        return True, (f"the peak dedicated reading reached {state.peak_dedicated_mb:.1f} MB "
                      f"(bar {peak_above:g} MB)")
    # Z-372: the budget is judged against the `now` this call was given, like every other branch -
    # reading `state.now` here made the rule depend on a field the caller had to remember to fill.
    if state.job_budget_s and now - state.started > state.job_budget_s:
        return True, (f"the job's wall budget of {state.job_budget_s:.0f} s is spent "
                      f"({now - state.started:.0f} s)")
    deadline = rules.get("deadline_ts")
    if deadline is not None and now > float(deadline):
        return True, "the manifest's deadline passed"
    ram_below = rules.get("host_ram_available_mb_below")
    if (ram_below is not None and state.host_ram_available_mb is not None
            and state.host_ram_available_mb < float(ram_below)):
        return True, (f"host RAM available read {state.host_ram_available_mb:.0f} MB (bar {ram_below:g} MB, "
                      "plan section 6 rule 5)")
    return False, ""


DRY_RUN_STOP_REASON = "dry run: the manifest was read and walked, nothing was started, leased or run"


def window_receipt(manifest: dict, state: WindowState, stop_reason: str, yield_reason: str = "", *, dry_run: bool = False) -> dict:
    """One receipt per window: what ran, why it ended, and which rules were in force.

    Z-460: ``dry_run`` is on every receipt, true or false, so no reader takes a walk of the manifest for a window. A dry run's
    ``jobs_done`` stays 0 (nothing ran); the jobs it read are ``jobs_walked``."""
    return {
        "manifest": manifest.get("manifest"),
        "dry_run": bool(dry_run),
        **({"jobs_walked": state.jobs_walked} if dry_run else {}),
        "agent": LEADER,
        "ended_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "jobs_done": state.jobs_done,
        "jobs_total": state.jobs_total,
        "last_job": state.job_id,
        "judged_spill_mb": round(state.judged_spill_mb, 1),
        "peak_dedicated_mb": round(state.peak_dedicated_mb, 1),
        "stop_reason": stop_reason,
        "yield_reason": yield_reason,
        "failures": list(state.failures),
        "jobs": list(state.results),
        "host_ram_available_mb": state.host_ram_available_mb,
        "rules": {key: value for key, value in (manifest.get("stop_rules") or {}).items()
                  if key != "deadline_utc"},
    }


def load_manifest(path: Path) -> dict:
    """The manifest, refused by name when it is missing, unreadable, or has no jobs.

    The bodies are validated by the same function that wrote them (``make_train_manifest.validate``),
    so the runner cannot consume a manifest the writer would have refused.
    """
    here = Path(__file__).resolve().parent
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))
    import make_train_manifest as writer      # the validator that wrote the file is the one that reads it

    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    problems = writer.validate(doc)
    if problems:
        raise SystemExit("run_queue: the manifest is refused: " + "; ".join(problems))
    if not doc.get("jobs"):
        raise SystemExit("run_queue: the manifest carries no jobs")
    return doc


# --------------------------------------------------------------------------------- the loop
def _submit(submit, job: dict) -> str:
    """Hand the job to the seam. A seam that declares a `job` parameter also gets the whole job (its id, its run
    arguments, its RAM bar); the one-argument form the first probe uses still works."""
    import inspect
    try:
        takes_job = "job" in inspect.signature(submit).parameters
    except (TypeError, ValueError):
        takes_job = False
    return submit(job["request"], job=job) if takes_job else submit(job["request"])


def run(manifest: dict, *, start_stack, take_lease, submit, poll, state_of, sleep=time.sleep,
        now=time.time, dry_run: bool = False, after_job=None) -> dict:
    """One window. Every effect is a callable the caller owns, so the probe can fake all of them.

    ``after_job(state)`` (optional) reads the state once more right after a job ends, so a failure or a judged
    figure the job just produced stops the window BEFORE the next job is submitted."""
    rules = dict(manifest.get("stop_rules") or {})
    deadline = manifest.get("deadline_utc")
    if deadline:
        rules["deadline_ts"] = _parse_utc(deadline)
    jobs = manifest["jobs"]
    state = WindowState(jobs_total=len(jobs), started=now())
    state = state_of(state)

    if not dry_run:
        # The owner's claim is read BEFORE a core is started: a window that opens onto a raised flag starts nothing.
        stop, why = should_yield(state, now())
        if stop:
            return window_receipt(manifest, state, "", why)
        start_stack(manifest)
        take_lease(LEADER)

    for job in jobs:
        state.job_id = job["id"]
        state.job_budget_s = float(job.get("budget_s") or rules.get("wall_budget_s_default") or 0)
        state.started = now()
        if dry_run:
            state.jobs_walked += 1
            continue
        job_id = _submit(submit, job)
        while True:
            state = state_of(state)
            stop, why = should_yield(state, now())
            if stop:
                return window_receipt(manifest, state, "", why)
            stop, why = should_stop(state, rules, now())
            if stop:
                state.failures.append(why) if why.startswith("a job failed") else None
                return window_receipt(manifest, state, why)
            if poll(job_id):
                break
            sleep(1.0)
        if after_job is not None:
            state = after_job(state)
            stop, why = should_yield(state, now())
            if stop:
                return window_receipt(manifest, state, "", why)
            stop, why = should_stop(state, rules, now())
            if stop and not state.failures:
                return window_receipt(manifest, state, why)
        if state.failures:
            return window_receipt(manifest, state, "a job failed: " + state.failures[-1])
        state.jobs_done += 1

    if dry_run:
        return window_receipt(manifest, state, DRY_RUN_STOP_REASON, dry_run=True)
    return window_receipt(manifest, state, "every job finished")


def receipt_path(root: Path, dry_run: bool, manifest_name, stamp: str) -> Path:
    """Z-460: where a run's receipt goes. A window's stays in ``outputs/receipts/`` beside every judged receipt; a dry run's goes under
    ``Temp/proof/dryrun/`` (gitignored scratch, never read by a gate) and its name says so."""
    if dry_run:
        return Path(root) / "Temp" / "proof" / "dryrun" / f"{stamp}_dryrun_train_{manifest_name}.json"
    return Path(root) / "outputs" / "receipts" / f"{stamp}_train_{manifest_name}.json"


def write_receipt(receipt: dict, *, root: Path, dry_run: bool, stamp: str | None = None) -> Path:
    """Write the receipt (``dry_run`` set on it first, so the file and its directory cannot disagree) and return its path."""
    receipt["dry_run"] = bool(dry_run)
    path = receipt_path(root, dry_run, receipt.get("manifest"), stamp or time.strftime("%Y%m%d-%H%M%S"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return path


def _parse_utc(text: str) -> float:
    """A manifest deadline (ISO 8601 with a Z) as an epoch second."""
    import calendar
    import datetime as dt

    stamp = dt.datetime.strptime(text.replace("Z", ""), "%Y-%m-%dT%H:%M:%S")
    return float(calendar.timegm(stamp.timetuple()))


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Z-372: run a card train from a manifest")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--dry-run", action="store_true",
                    help="walk the manifest without starting anything (no stack, no lease, no job)")
    ap.add_argument("--tree", help="the run tree the stack starts from (a pinned Temp/runtrees/<window>)")
    ap.add_argument("--sha", default="", help="the commit the tree must be at; the window refuses any other")
    ap.add_argument("--port", type=int, default=31100)
    ap.add_argument("--backend", default="hip")
    ap.add_argument("--core-dir", help="folder holding zethus-core.exe and its plugins (default: the tree's Temp/cores/hip-main)")
    args = ap.parse_args(argv)

    def _refuse(*_a, **_k):
        raise SystemExit("run_queue: no --tree given, so there are no live seams - use --dry-run, "
                         "or pass --tree and --sha for a window")

    manifest = load_manifest(Path(args.manifest))
    if args.dry_run or not args.tree:
        receipt = run(manifest, start_stack=_refuse, take_lease=_refuse, submit=_refuse,
                      poll=lambda _id: True, state_of=lambda s: s, dry_run=args.dry_run)
    else:
        if not args.sha:
            raise SystemExit("run_queue: --sha is required with --tree (one window, one SHA)")
        if str(Path(__file__).resolve().parent) not in sys.path:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
        import run_queue_live as live_mod
        live = live_mod.Live(tree=Path(args.tree), sha=args.sha, port=args.port, backend=args.backend,
                             core_dir=Path(args.core_dir) if args.core_dir else None)
        try:
            receipt = run(manifest, start_stack=live.start_stack, take_lease=live.take_lease, submit=live.submit,
                          poll=live.poll, state_of=live.state_of, after_job=live.state_of)
        except SystemExit as exc:                  # a refusal still ends in a receipt and a clean stack stop
            receipt = {"manifest": manifest.get("manifest"), "agent": LEADER, "jobs_done": 0,
                       "jobs_total": len(manifest["jobs"]), "stop_reason": str(exc), "yield_reason": ""}
        receipt = live.finish(receipt)
    path = write_receipt(receipt, root=ROOT, dry_run=bool(args.dry_run))
    print(json.dumps(receipt, indent=2))
    print(f"receipt: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

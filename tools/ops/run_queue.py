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


def should_yield(state: WindowState, now: float | None = None) -> tuple[bool, str]:
    """The owner's claims on the card. Checked FIRST: the runner yields, the owner never waits."""
    now = state.now if now is None else now
    if state.lease_holder == OWNER:
        return True, "owner-studio holds the lease"
    if state.owner_flag:
        return True, "Temp/owner_back.flag exists"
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
    return False, ""


def window_receipt(manifest: dict, state: WindowState, stop_reason: str, yield_reason: str = "") -> dict:
    """One receipt per window: what ran, why it ended, and which rules were in force."""
    return {
        "manifest": manifest.get("manifest"),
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
def run(manifest: dict, *, start_stack, take_lease, submit, poll, state_of, sleep=time.sleep,
        now=time.time, dry_run: bool = False) -> dict:
    """One window. Every effect is a callable the caller owns, so the probe can fake all of them."""
    rules = dict(manifest.get("stop_rules") or {})
    deadline = manifest.get("deadline_utc")
    if deadline:
        rules["deadline_ts"] = _parse_utc(deadline)
    jobs = manifest["jobs"]
    state = WindowState(jobs_total=len(jobs), started=now())
    state = state_of(state)

    if not dry_run:
        start_stack(manifest)
        take_lease(LEADER)

    for job in jobs:
        state.job_id = job["id"]
        state.job_budget_s = float(job.get("budget_s") or rules.get("wall_budget_s_default") or 0)
        state.started = now()
        if dry_run:
            state.jobs_done += 1
            continue
        job_id = submit(job["request"])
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
        if state.failures:
            return window_receipt(manifest, state, "a job failed: " + state.failures[-1])
        state.jobs_done += 1

    return window_receipt(manifest, state, "every job finished")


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
    args = ap.parse_args(argv)

    def _refuse(*_a, **_k):
        raise SystemExit("run_queue: the live seams are not wired in this build yet - use --dry-run, "
                         "or the probe, which fakes them")

    manifest = load_manifest(Path(args.manifest))
    receipt = run(manifest, start_stack=_refuse, take_lease=_refuse, submit=_refuse,
                  poll=lambda _id: True, state_of=lambda s: s, dry_run=args.dry_run)
    print(json.dumps(receipt, indent=2))
    out = ROOT / "outputs" / "receipts"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{time.strftime('%Y%m%d-%H%M%S')}_train_{manifest.get('manifest')}.json"
    path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"receipt: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

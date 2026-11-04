"""Z-372: the runner's decisions, driven with fakes - no card, no stack, no lease.

`run_queue.py` puts every side effect behind a seam (`start_stack`, `take_lease`, `submit`, `poll`,
`state_of`), so this probe runs the **whole loop** with fakes and asserts what it does at each rule:

  A  a clean window runs every job and ends on "every job finished"
  B  the owner taking the lease ends it BEFORE the next job, with the reason (the yield wins)
  C  a judged spill above the bar ends it
  D  a peak above the card's cap ends it
  E  a job's wall budget ends it
  F  a failure ends it
  G  a foreign process needs the full 10 s, not a moment, to claim the card
  H  --dry-run starts nothing: a seam that is called fails the case

Each rule is checked by making it fire, which is what proves the rule exists - a rule that cannot
fire is indistinguishable from a rule that is absent.

    python tools/ops/probe_run_queue.py
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run_queue as R  # noqa: E402

results: list[dict] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return ok


MANIFEST = {
    "manifest": "probe",
    "stop_rules": {"judged_spill_mb_above": 0.0, "peak_dedicated_mb_above": 20876,
                   "wall_budget_s_default": 60},
    "deadline_utc": None,
    "jobs": [
        {"id": "j1", "ticket": "Z-1", "request": {"model_id": "x"}, "budget_s": 60},
        {"id": "j2", "ticket": "Z-2", "request": {"model_id": "x"}, "budget_s": 60},
    ],
}


def fake_runner(state_seq):
    """Seams that replay a sequence of WindowStates, one per `state_of` call."""
    sent: list[dict] = []
    seq = list(state_seq)

    def state_of(state):
        if seq:
            patch = seq.pop(0)
            for key, value in patch.items():
                setattr(state, key, value)
        return state

    def submit(request):
        sent.append(request)
        return f"job_{len(sent)}"

    return {"start_stack": lambda m: None, "take_lease": lambda a: None, "submit": submit,
            "poll": lambda _id: True, "state_of": state_of, "sleep": lambda _s: None,
            "now": lambda: 1000.0}, sent


def main() -> int:
    # A. a clean window
    seams, sent = fake_runner([])
    receipt = R.run(json.loads(json.dumps(MANIFEST)), **seams)
    check("A. a clean window submits every job and ends on 'every job finished'",
          receipt["jobs_done"] == 2 and receipt["stop_reason"] == "every job finished" and len(sent) == 2,
          f"{receipt['jobs_done']}/{receipt['jobs_total']}, {receipt['stop_reason']}")

    # B. the owner takes the lease mid-window
    seams, sent = fake_runner([{}, {"lease_holder": R.OWNER}])
    receipt = R.run(json.loads(json.dumps(MANIFEST)), **seams)
    check("B. the owner holding the lease ends the window, with the reason, before the next job",
          "owner-studio" in receipt["yield_reason"] and len(sent) == 1,
          f"{receipt['yield_reason']!r}, submitted {len(sent)}")

    # C. a judged spill
    seams, _ = fake_runner([{}, {"judged_spill_mb": 12.5}])
    receipt = R.run(json.loads(json.dumps(MANIFEST)), **seams)
    check("C. a judged spill above the bar ends the window",
          "judged spill" in receipt["stop_reason"], receipt["stop_reason"])

    # D. a peak above the cap
    seams, _ = fake_runner([{}, {"peak_dedicated_mb": 21000.0}])
    receipt = R.run(json.loads(json.dumps(MANIFEST)), **seams)
    check("D. a peak above 20,876 MB ends the window", "peak dedicated" in receipt["stop_reason"],
          receipt["stop_reason"])

    # E. the wall budget, tested on the rule itself: the loop resets `started` per job, so a fake
    # that patches it before the tick is testing the fake (which is how this case first read "pass"
    # on the wrong thing). The rule is pure, so it is checked as a pure rule.
    spent = R.WindowState(started=900.0, job_budget_s=60.0)
    stop, why = R.should_stop(spent, MANIFEST["stop_rules"], 1000.0)
    check("E. a spent wall budget ends the window", stop and "wall budget" in why, why)
    unspent = R.WindowState(started=980.0, job_budget_s=60.0)
    check("E2. a budget with time left does not stop it", R.should_stop(unspent, MANIFEST["stop_rules"], 1000.0)[0] is False)

    # F. a failure
    seams, _ = fake_runner([{}, {"failures": ["the gateway refused the job: 422"]}])
    receipt = R.run(json.loads(json.dumps(MANIFEST)), **seams)
    check("F. a failure ends the window and is named", "422" in receipt["stop_reason"],
          receipt["stop_reason"])

    # G. the foreign-process rule needs its full ten seconds
    now = 1000.0
    brief = R.WindowState(foreign_gpu_percent=40.0, foreign_since=now - 2.0)
    held = R.WindowState(foreign_gpu_percent=40.0, foreign_since=now - 11.0)
    moment, _why = R.should_yield(brief, now)
    sustained, why = R.should_yield(held, now)
    check("G. a foreign process must hold the card for 10 s, not a moment",
          moment is False and sustained is True and "10" not in why, f"{moment}/{sustained}: {why}")

    # H. dry-run starts nothing: any seam call fails the case
    def explode(*_a, **_k):
        raise AssertionError("a seam was called during --dry-run")

    receipt = R.run(json.loads(json.dumps(MANIFEST)), start_stack=explode, take_lease=explode,
                    submit=explode, poll=lambda _id: True, state_of=lambda s: s, dry_run=True)
    check("H. --dry-run starts nothing, walks the manifest and says it was a dry run (Z-460: jobs_walked, never jobs_done)",
          receipt["jobs_walked"] == 2 and receipt["jobs_done"] == 0 and receipt["dry_run"] is True
          and receipt["stop_reason"] == R.DRY_RUN_STOP_REASON,
          f"walked {receipt['jobs_walked']}, done {receipt['jobs_done']}")

    # I. the manifest this tree's writer produces is accepted by the runner's loader
    tree_manifest = ROOT / "Temp" / "gpu_manifests" / "train1.json"
    if tree_manifest.is_file():
        try:
            loaded = R.load_manifest(tree_manifest)
            ok = len(loaded["jobs"]) == 3
            detail = f"{len(loaded['jobs'])} jobs"
        except SystemExit as exc:
            ok, detail = False, str(exc)[:120]
        check("I. the runner accepts the manifest its own writer produced", ok, detail)

    failed = [r for r in results if not r["pass"]]
    receipts = ROOT / "outputs" / "receipts"
    receipts.mkdir(parents=True, exist_ok=True)
    receipt = receipts / f"{time.strftime('%Y%m%d-%H%M%S')}_z372_run_queue.json"
    receipt.write_text(json.dumps({"task": "Z-372 the runner's decisions on fakes",
                                   "agent": "ZCode-1: Agent-Bridge",
                                   "verdict": "PASS" if not failed else "FAIL",
                                   "checks": len(results), "failed": len(failed), "results": results},
                                  indent=2), encoding="utf-8")
    print(f"\n{len(results) - len(failed)}/{len(results)} checks PASS -> receipt {receipt.name}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

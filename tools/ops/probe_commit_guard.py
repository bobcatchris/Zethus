"""Probe for the Z-304 shared-checkout commit guard.

AUTHORED 2026-11-01 under the soak window, UNEXECUTED; QA runs it at the close
before install_hooks.ps1 is used. Builds a scratch repository under Temp (rule 2)
and pins the row's three sentences:
  1. a commit in the shared checkout on any branch but main is REFUSED, naming
     the worktree remedy;
  2. a commit on main passes, and a commit on a branch inside a linked
     worktree under Temp/worktrees/ passes (landings untouched);
  3. MUTANT: with the guard removed, the lane-branch commit succeeds - the
     refusal above is the hook's doing, not the fixture's.
Writes a receipt under outputs/receipts/.
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
SCRATCH = ROOT / "Temp" / "probe_commit_guard"
HOOK = ROOT / "tools" / "ops" / "hooks" / "pre-commit"

checks = []
failures = []


def check(name, cond):
    checks.append(name)
    if not cond:
        failures.append(name)
        print(f"  RED  {name}")


def run(cmd, cwd, ok_codes=(0,)):
    res = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True,
                         env={**os.environ, "GIT_CONFIG_NOSYSTEM": "1"})
    return res


def commit(repo, message, expect_ok):
    (repo / "file.txt").write_text(message, encoding="utf-8")
    run(["git", "add", "file.txt"], repo)
    res = run(["git", "commit", "-m", message], repo)
    return res


def main() -> int:
    if SCRATCH.exists():
        shutil.rmtree(SCRATCH)
    repo = SCRATCH / "shared"
    repo.mkdir(parents=True)
    run(["git", "init", "-b", "main", "."], repo)
    run(["git", "config", "user.email", "probe@zethus"], repo)
    run(["git", "config", "user.name", "probe"], repo)
    hooks = repo / ".git" / "hooks"
    shutil.copy(HOOK, hooks / "pre-commit")

    res = commit(repo, "on main", expect_ok=True)
    check("commit on main passes", res.returncode == 0)

    run(["git", "checkout", "-b", "swarm/lane/test"], repo)
    res = commit(repo, "on a lane branch in the shared tree", expect_ok=False)
    check("commit on a lane branch in the shared checkout is refused", res.returncode != 0)
    check("the refusal names the worktree remedy",
          "Temp/worktrees" in (res.stderr + res.stdout))

    lane = repo / "Temp" / "worktrees" / "lane"
    run(["git", "worktree", "add", str(lane), "swarm/lane/test"], repo)
    res = commit(lane, "in the linked worktree", expect_ok=True)
    check("commit on a branch inside Temp/worktrees/ passes", res.returncode == 0)

    (hooks / "pre-commit").unlink()  # the mutant: the guard removed
    run(["git", "checkout", "swarm/lane/test"], repo)
    res = commit(repo, "mutant: no guard", expect_ok=True)
    check("MUTANT guard removed -> the lane-branch commit succeeds", res.returncode == 0)

    ok = not failures
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = ROOT / "outputs" / "receipts" / f"{stamp}_z304_probe_commit_guard_{'pass' if ok else 'fail'}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"schema": "zethus.probe/v1", "probe": "probe_commit_guard",
                               "checks": len(checks), "failures": failures, "ok": ok}, indent=1),
                   encoding="utf-8")
    print(f"[{len(checks) - len(failures)} PASS / {len(failures)} FAIL] probe_commit_guard; receipt {out}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

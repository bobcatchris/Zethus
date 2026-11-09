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
import stat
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



def _clear_readonly(func, path, _exc):
    """git writes its objects read-only on Windows: clear the bit and retry, so a second run can remove the first run's scratch (WinError 5 otherwise)."""
    os.chmod(path, stat.S_IWRITE)
    func(path)

def main() -> int:
    if SCRATCH.exists():
        if sys.version_info >= (3, 12):
            shutil.rmtree(SCRATCH, onexc=_clear_readonly)   # 3.12 renames onerror to onexc; onerror warns from 3.12
        else:
            shutil.rmtree(SCRATCH, onerror=_clear_readonly)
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
    (hooks / "pre-commit").unlink()  # the mutant: the guard removed
    res = commit(repo, "mutant: no guard", expect_ok=True)
    check("MUTANT guard removed -> the lane-branch commit succeeds", res.returncode == 0)

    shutil.copy(HOOK, hooks / "pre-commit")
    run(["git", "checkout", "main"], repo)
    res = run(["git", "worktree", "add", str(lane), "swarm/lane/test"], repo)
    check("the linked worktree is created (the lane branch freed first)",
          res.returncode == 0 and lane.exists())
    if not lane.exists():
        ok = False
        stamp = time.strftime("%Y%m%d-%H%M%S")
        out = ROOT / "outputs" / "receipts" / f"{stamp}_z304_probe_commit_guard_fail.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"schema": "zethus.probe/v1", "probe": "probe_commit_guard",
                                   "checks": len(checks), "failures": failures + ["worktree setup"],
                                   "ok": False}, indent=1), encoding="utf-8")
        print(f"[{len(checks) - len(failures)} PASS / {len(failures) + 1} FAIL] probe_commit_guard; receipt {out}")
        return 1
    # The worktree exemption rests on the path style --git-dir prints here
    # (forward slashes, S:/.../.git/worktrees/<lane>); pin the actual output.
    gd = run(["git", "rev-parse", "--git-dir"], lane).stdout.strip()
    check("the linked worktree's --git-dir names /worktrees/ (forward-slash path style)",
          "/worktrees/" in gd)
    res = commit(lane, "in the linked worktree", expect_ok=True)
    check("commit on a branch inside Temp/worktrees/ passes (GIT_DIR unset)", res.returncode == 0)
    # Named edge, pinned the way it goes: an exported GIT_DIR in backslash form
    # hides the forward-slash /worktrees/ path from the hook's test, so a
    # legitimate worktree commit is REFUSED by the hook (fails closed).
    # Exporting GIT_DIR by hand is outside every lane's flow; the case exists
    # so the refusal is never a surprise at 01:50.
    backslash_dir = str(repo / ".git" / "worktrees" / "lane")  # backslashes on Windows
    env = {**os.environ, "GIT_CONFIG_NOSYSTEM": "1", "GIT_DIR": backslash_dir}
    (lane / "file.txt").write_text("with GIT_DIR set", encoding="utf-8")
    run(["git", "add", "file.txt"], lane)
    res = subprocess.run(["git", "commit", "-m", "with GIT_DIR set"], cwd=str(lane),
                         capture_output=True, text=True, env=env)
    check("with GIT_DIR exported (backslash path) the hook refuses the worktree commit (fail-closed edge)",
          res.returncode != 0 and "Z-304" in res.stderr)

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

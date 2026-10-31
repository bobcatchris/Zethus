#!/usr/bin/env python
"""CPU-only probe for tools/ops/land.py (Z-204): the merge hand's runner, driven through its real CLI.

Every case runs against a throwaway git repository under Temp/qa_scratch/land_probe/, the way the runner is used:
a lane branch offered in the shared repository, a shared checkout on `main` that peers may have left dirty, checks that
judge a detached worktree at the offered head. Nothing here touches the real repository, the card or the network.

Groups
  A  a green slice lands, and only as the author's own head (fast-forward); verify-only moves nothing
  B  a red check, a red CI, a timeout or an empty plan stops the landing and leaves no worktree behind
  C  a branch that does not descend from main comes back as needs-rebase with the overlap named
  D  the shared checkout: a dirty file the slice touches refuses the landing, an unrelated one does not
  E  lane policy: a slice does not carry BOARD.md or the protocol docs unless the gatekeeper offers it
  F  the checks judge the commit, not the shared tree
  G  unknown branch, branch at main, main moving while the checks run, a peer holding index.lock

    python tools/ops/probe_land.py [--keep] [--land-py PATH] [--no-receipt]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
SCRATCH_BASE = ROOT / "Temp" / "qa_scratch" / "land_probe"

CI_STUB = '''\
"""stand-in for tools/ops/ci_check.py in the throwaway repository (it knows --skip-frontend, as the real one does)."""
import pathlib
import sys

here = pathlib.Path(__file__).resolve().parents[2]
print("argv=" + repr(sys.argv[1:]))
print("node_modules=" + str((here / "frontend" / "node_modules" / "marker.txt").exists()))
if (here / "CI_FAIL").exists():
    print("ci stub: CI_FAIL present")
    sys.exit(1)
print("ci stub: green")
'''

SCRIPTS = {
    "ok.py": "print('ok-marker')\n",
    "fail.py": "import sys\nprint('fail-marker')\nsys.exit(1)\n",
    "sees_slice.py": ("import pathlib, sys\nok = pathlib.Path('src/a.txt').read_text() == 'slice\\n'\n"
                      "print('sees_slice', ok)\nsys.exit(0 if ok else 1)\n"),
    "readme_clean.py": ("import pathlib, sys\nok = pathlib.Path('README.md').read_text() == 'readme\\n'\n"
                        "print('readme_clean', ok)\nsys.exit(0 if ok else 1)\n"),
    "leak.py": "import pathlib\npathlib.Path('leak.txt').write_text('leaked')\nprint('leaked into cwd')\n",
    "sleeper.py": ("import pathlib, sys, time\ntime.sleep(8)\npathlib.Path(sys.argv[1]).write_text('survived')\n"
                   "print('sleeper done')\n"),
    "moves_main.py": ("import subprocess, sys\nsubprocess.run(['git', '-C', sys.argv[1], 'commit', '--allow-empty', '-q', '-m', "
                      "'race: main moves while the checks run'], check=True)\nprint('main moved')\n"),
    "hold.py": "import time\ntime.sleep(5)\nprint('held 5 s')\n",
}

results: list[dict] = []
NOTES: list[dict] = []


def check(cid: str, text: str, ok: bool, detail: str = "") -> bool:
    results.append({"id": cid, "text": text, "ok": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {cid} {text}" + (f"  ({detail})" if detail and not ok else ""))
    return bool(ok)


def holds(cid: str, text: str, fn) -> bool:
    """A guard so a mutant (or a bug) that makes a probe step raise is a FAIL, not an aborted probe."""
    try:
        return check(cid, text, bool(fn()))
    except Exception as exc:                                    # noqa: BLE001
        return check(cid, text, False, f"{type(exc).__name__}: {exc}")


# ------------------------------------------------------------------------------------------------- git helpers
def _rm(path: Path) -> None:
    def onerror(func, p, _exc):
        try:
            os.chmod(p, stat.S_IWRITE)
            func(p)
        except OSError:
            pass
    shutil.rmtree(path, onerror=onerror)


def g(repo: Path, *args: str, check_rc: bool = True) -> str:
    proc = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if check_rc and proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {proc.stderr.strip()[:200]}")
    return proc.stdout.strip()


def write(repo: Path, rel: str, text: str) -> None:
    p = repo / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(text.encode("utf-8"))


class Lab:
    def __init__(self, base: Path) -> None:
        self.base = base
        self.count = 0

    def repo(self, tag: str) -> Path:
        self.count += 1
        repo = self.base / f"{self.count:02d}_{tag}"
        repo.mkdir(parents=True)
        g(repo, "init", "-q", "-b", "main")
        for key, value in (("user.email", "qa@example.invalid"), ("user.name", "QA probe"), ("core.autocrlf", "false"),
                           ("core.safecrlf", "false"), ("commit.gpgsign", "false"), ("advice.detachedHead", "false")):
            g(repo, "config", key, value)
        base_files = {"README.md": "readme\n", "src/a.txt": "a0\n", "src/b.txt": "b0\n", "BOARD.md": "board\n",
                      "MAILBOX.md": "mail\n", "native/x.cpp": "x0\n", "frontend/f.ts": "f0\n",
                      "tools/ops/ci_check.py": CI_STUB, ".gitignore": "Temp/\noutputs/\nfrontend/node_modules/\n"}
        for rel, text in base_files.items():
            write(repo, rel, text)
        for name, body in SCRIPTS.items():
            write(repo, f"tools/ops/{name}", body)
        g(repo, "add", "-A")
        g(repo, "commit", "-q", "-m", "base")
        return repo

    def slice(self, repo: Path, branch: str, edits: dict[str, str], base: str = "main", subject: str = "the slice") -> str:
        g(repo, "checkout", "-q", "-b", branch, base)
        for rel, text in edits.items():
            write(repo, rel, text)
        g(repo, "add", "-A")
        g(repo, "commit", "-q", "-m", subject)
        head = g(repo, "rev-parse", "HEAD")
        g(repo, "checkout", "-q", "main")
        return head


def receipts_in(repo: Path) -> set[Path]:
    d = repo / "outputs" / "receipts"
    return set(d.glob("*_land_*.json")) if d.is_dir() else set()


def run_land(land_py: Path, repo: Path, branch: str, *extra: str, ticket: str = "Z-900", lane: str = "lane-x",
             timeout: float = 240.0):
    before = receipts_in(repo)
    cmd = [sys.executable, str(land_py), branch, "--repo", str(repo), "--ticket", ticket, "--lane", lane, *extra]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    fresh = sorted(receipts_in(repo) - before)
    rec = json.loads(fresh[-1].read_text(encoding="utf-8")) if fresh else None
    return proc.returncode, proc.stdout, rec


def tips(repo: Path) -> str:
    return g(repo, "rev-parse", "main")


def worktrees(repo: Path) -> list[str]:
    return [ln for ln in g(repo, "worktree", "list", "--porcelain").splitlines() if ln.startswith("worktree ")]


def only_main_worktree(repo: Path) -> bool:
    return len(worktrees(repo)) == 1


def ok_probe() -> list[str]:
    return ["--probe", "{python} tools/ops/ok.py"]


# ------------------------------------------------------------------------------------------------- the groups
def group_a(lab: Lab, land_py: Path) -> None:
    repo = lab.repo("green")
    base = tips(repo)
    head = lab.slice(repo, "swarm/lane-x/z900", {"src/b.txt": "b1\n"}, subject="the slice: b1")
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", *ok_probe(), "--land")
    holds("A1a", "a green slice lands: exit 0, verdict landed", lambda: code == 0 and rec and rec["verdict"] == "landed")
    holds("A1b", "main is the author's own head (a fast-forward, no merge commit, no rewrite)", lambda: tips(repo) == head)
    holds("A1c", "the receipt names both tips, the files and the commit subjects",
          lambda: rec["main_tip_before"] == base and rec["main_tip_after"] == head and rec["files"] == ["src/b.txt"]
          and rec["commits"] and "the slice: b1" in rec["commits"][0] and rec["schema"] == "zethus.land/1")
    holds("A1d", "the verification worktree is gone", lambda: only_main_worktree(repo) and rec["worktree_removed"] is True)
    holds("A1e", "the receipt carries ticket, lane, branch, mode and a timing",
          lambda: rec["ticket"] == "Z-900" and rec["lane"] == "lane-x" and rec["branch"] == "swarm/lane-x/z900"
          and rec["mode"] == "land" and rec["elapsed_s"] >= 0 and rec["created"])
    holds("A1f", "the shared checkout shows the landed file", lambda: (repo / "src" / "b.txt").read_text() == "b1\n")

    repo = lab.repo("verify_only")
    base = tips(repo)
    lab.slice(repo, "swarm/lane-x/z900", {"src/b.txt": "b1\n"})
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", *ok_probe())
    holds("A2", "without --land a green slice is verified and nothing moves (exit 0, verdict green, main unchanged)",
          lambda: code == 0 and rec["verdict"] == "green" and tips(repo) == base and rec["mode"] == "verify")

    holds("A3", "the default CI ran (check 'ci') and, for a slice with no frontend change, with --skip-frontend",
          lambda: rec["checks"][0]["name"] == "ci" and rec["checks"][0]["exit"] == 0
          and "argv=['--skip-frontend']" in rec["checks"][0]["tail"] and rec.get("ci_stage_1_skipped") is True)

    repo = lab.repo("frontend")
    write(repo, "frontend/node_modules/marker.txt", "shared")                     # ignored by .gitignore, like the real one
    lab.slice(repo, "swarm/lane-x/z900", {"frontend/f.ts": "f1\n"})
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", *ok_probe())
    holds("A4a", "a frontend slice runs all CI stages (no --skip-frontend) with node_modules linked in",
          lambda: code == 0 and "argv=[]" in rec["checks"][0]["tail"] and "node_modules=True" in rec["checks"][0]["tail"]
          and rec.get("node_modules_linked") is True and not rec.get("ci_stage_1_skipped"))
    holds("A4b", "removing the node_modules link left the shared node_modules intact",
          lambda: (repo / "frontend" / "node_modules" / "marker.txt").read_text() == "shared")

    repo = lab.repo("native")
    lab.slice(repo, "swarm/lane-x/z900", {"native/x.cpp": "x1\n"})
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", *ok_probe())
    holds("A5", "a slice touching native/ says a rebuild is due (the daemon's plugin set)",
          lambda: rec["flags"]["touches_native"] is True and rec["flags"]["native_rebuild_due"] is True
          and rec["flags"]["touches_frontend"] is False)

    repo = lab.repo("two_in_order")
    h1 = lab.slice(repo, "swarm/lane-a/z901", {"src/a.txt": "a1\n"}, subject="first")
    lab.slice(repo, "swarm/lane-b/z902", {"src/b.txt": "b1\n"}, subject="second")
    c1, _, r1 = run_land(land_py, repo, "swarm/lane-a/z901", *ok_probe(), "--land", ticket="Z-901")
    c2, _, r2 = run_land(land_py, repo, "swarm/lane-b/z902", *ok_probe(), "--land", ticket="Z-902")
    holds("A6a", "the first slice lands; the second, cut from the old main, comes back needs-rebase (exit 3)",
          lambda: c1 == 0 and tips(repo) == h1 and c2 == 3 and r2["verdict"] == "needs-rebase")
    g(repo, "checkout", "-q", "swarm/lane-b/z902")
    g(repo, "rebase", "-q", "main")
    new_head = g(repo, "rev-parse", "HEAD")
    g(repo, "checkout", "-q", "main")
    c3, _, r3 = run_land(land_py, repo, "swarm/lane-b/z902", *ok_probe(), "--land", ticket="Z-902")
    holds("A6b", "after the author rebases and re-offers, the second lands as the rebased head",
          lambda: c3 == 0 and tips(repo) == new_head and r3["main_tip_before"] == h1)


def group_b(lab: Lab, land_py: Path) -> None:
    repo = lab.repo("red_probe")
    base = tips(repo)
    lab.slice(repo, "swarm/lane-x/z900", {"src/b.txt": "b1\n"})
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", "--probe", "{python} tools/ops/fail.py", "--land")
    holds("B1", "a probe that exits 1 stops the landing: exit 1, verdict red, main unchanged, the failing tail is on the receipt",
          lambda: code == 1 and rec["verdict"] == "red" and tips(repo) == base
          and rec["checks"][1]["exit"] == 1 and "fail-marker" in rec["checks"][1]["tail"] and "probe-1" in rec["reason"])
    holds("B6", "a red slice leaves no worktree behind and no change in the shared checkout",
          lambda: only_main_worktree(repo) and g(repo, "status", "--porcelain") == "" and rec["worktree_removed"] is True)

    repo = lab.repo("red_ci")
    base = tips(repo)
    lab.slice(repo, "swarm/lane-x/z900", {"CI_FAIL": "x\n"})
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", *ok_probe(), "--land")
    holds("B2", "a failing CI stops the landing even when every probe is green (reason names ci)",
          lambda: code == 1 and rec["verdict"] == "red" and tips(repo) == base and "ci" in rec["reason"]
          and rec["checks"][0]["exit"] == 1 and rec["checks"][1]["exit"] == 0)

    repo = lab.repo("empty_plan")
    base = tips(repo)
    lab.slice(repo, "swarm/lane-x/z900", {"src/b.txt": "b1\n"})
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", "--no-ci", "--land")
    holds("B3", "--no-ci with no probe verifies nothing, so it is red and never lands",
          lambda: code == 1 and rec["verdict"] == "red" and tips(repo) == base and rec["checks"] == [])

    repo = lab.repo("timeout")
    base = tips(repo)
    marker = repo.parent / "survived.txt"
    lab.slice(repo, "swarm/lane-x/z900", {"src/b.txt": "b1\n"})
    t0 = time.monotonic()
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", "--no-ci", "--probe",
                              f'{{python}} tools/ops/sleeper.py "{marker}"', "--timeout", "3", "--land")
    took = time.monotonic() - t0
    holds("B4a", "a check that outlives --timeout is red with timed_out set, and the run does not wait for it",
          lambda: code == 1 and rec["checks"][0]["timed_out"] is True and tips(repo) == base and took < 7.5)
    time.sleep(7)
    holds("B4b", "the timed-out check's whole process tree was killed (the sleeper never wrote its marker)",
          lambda: not marker.exists())

    repo = lab.repo("fail_fast")
    lab.slice(repo, "swarm/lane-x/z900", {"src/b.txt": "b1\n"})
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", "--probe", "{python} tools/ops/fail.py", "--probe",
                              "{python} tools/ops/ok.py", "--fail-fast")
    holds("B5", "--fail-fast stops at the first failing check (ci, probe-1 ran; probe-2 did not)",
          lambda: [c["name"] for c in rec["checks"]] == ["ci", "probe-1"] and code == 1)


def group_c(lab: Lab, land_py: Path) -> None:
    repo = lab.repo("moved_elsewhere")
    lab.slice(repo, "swarm/lane-x/z900", {"src/b.txt": "b1\n"})
    write(repo, "src/a.txt", "a-main\n")
    g(repo, "commit", "-q", "-am", "main moves on another file")
    moved = tips(repo)
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", *ok_probe(), "--land")
    holds("C1", "a branch that does not descend from main is needs-rebase (exit 3), main untouched, nothing was checked",
          lambda: code == 3 and rec["verdict"] == "needs-rebase" and tips(repo) == moved and rec["checks"] == []
          and rec["divergence"]["main_commits_since"] == 1 and rec["divergence"]["slice_commits"] == 1
          and rec["divergence"]["paths_both_touched"] == [])

    repo = lab.repo("moved_same_file")
    lab.slice(repo, "swarm/lane-x/z900", {"src/a.txt": "a-slice\n", "src/b.txt": "b1\n"})
    write(repo, "src/a.txt", "a-main\n")
    g(repo, "commit", "-q", "-am", "main touches the same file")
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", *ok_probe(), "--land")
    holds("C2", "the paths both sides touched are named, so the author knows where the conflict will be",
          lambda: code == 3 and rec["divergence"]["paths_both_touched"] == ["src/a.txt"] and "src/a.txt" in rec["reason"])
    holds("C3", "needs-rebase leaves no worktree behind", lambda: only_main_worktree(repo))


def group_d(lab: Lab, land_py: Path) -> None:
    repo = lab.repo("dirty_overlap")
    base = tips(repo)
    lab.slice(repo, "swarm/lane-x/z900", {"src/b.txt": "b1\n"})
    write(repo, "src/b.txt", "peer is editing this\n")
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", *ok_probe(), "--land")
    holds("D1", "an uncommitted change to a file the slice touches refuses the landing (exit 4), the peer's edit is untouched",
          lambda: code == 4 and rec["verdict"] == "refused" and tips(repo) == base
          and (repo / "src" / "b.txt").read_text() == "peer is editing this\n"
          and rec["shared_checkout"]["dirty_overlap"] == ["src/b.txt"])
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", *ok_probe())
    holds("D2", "verify-only does not care about the shared checkout's dirt (it never touches it): exit 0, green",
          lambda: code == 0 and rec["verdict"] == "green")

    repo = lab.repo("dirty_elsewhere")
    head = lab.slice(repo, "swarm/lane-x/z900", {"src/b.txt": "b1\n"})
    write(repo, "README.md", "peer's unrelated edit\n")
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", *ok_probe(), "--land")
    holds("D3", "an unrelated uncommitted file does not block the landing and survives it",
          lambda: code == 0 and tips(repo) == head and (repo / "README.md").read_text() == "peer's unrelated edit\n"
          and g(repo, "status", "--porcelain") == "M README.md")

    repo = lab.repo("untracked_collision")
    base = tips(repo)
    lab.slice(repo, "swarm/lane-x/z900", {"src/new.txt": "from the slice\n"})
    write(repo, "src/new.txt", "an untracked file at the same path\n")
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", *ok_probe(), "--land")
    holds("D4", "an untracked file at a path the slice adds refuses the landing",
          lambda: code == 4 and tips(repo) == base and rec["shared_checkout"]["dirty_overlap"] == ["src/new.txt"])

    repo = lab.repo("wrong_branch")
    base = tips(repo)
    lab.slice(repo, "swarm/lane-x/z900", {"src/b.txt": "b1\n"})
    g(repo, "checkout", "-q", "-b", "scratch-work")
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", *ok_probe(), "--land")
    holds("D5", "a shared checkout that is not on main refuses the landing (a fast-forward would move the wrong branch)",
          lambda: code == 4 and tips(repo) == base and g(repo, "rev-parse", "scratch-work") == base
          and "scratch-work" in rec["reason"])


def group_e(lab: Lab, land_py: Path) -> None:
    repo = lab.repo("board_slice")
    base = tips(repo)
    lab.slice(repo, "swarm/lane-x/z900", {"BOARD.md": "board edited by a lane\n", "src/b.txt": "b1\n"})
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", *ok_probe(), "--land", lane="native-kernels")
    holds("E1", "a lane slice that edits BOARD.md is refused before any worktree is cut (exit 4, main unchanged)",
          lambda: code == 4 and rec["verdict"] == "refused" and tips(repo) == base and "worktree" not in rec
          and "BOARD.md" in rec["reason"])
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", *ok_probe(), "--land", lane="qa")
    holds("E2", "the same slice offered by the gatekeeper lane lands", lambda: code == 0 and rec["verdict"] == "landed")

    repo = lab.repo("protocol_doc")
    base = tips(repo)
    lab.slice(repo, "swarm/lane-x/z900", {"docs/SWARM_PROTOCOL_V2.md": "rewritten\n"})
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", *ok_probe(), "--land", lane="bridge")
    holds("E3", "a protocol-doc edit from a lane is refused too", lambda: code == 4 and tips(repo) == base)

    repo = lab.repo("letter_slice")
    lab.slice(repo, "swarm/lane-x/z900", {"MAILBOX.md": "mail\nlane letter\n", "src/b.txt": "b1\n"})
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", *ok_probe(), "--land")
    holds("E4", "MAILBOX.md in a slice is allowed (letters are open append) and noted",
          lambda: code == 0 and rec["verdict"] == "landed" and any("MAILBOX.md" in n for n in rec["notes"]))


def group_f(lab: Lab, land_py: Path) -> None:
    repo = lab.repo("judges_the_commit")
    lab.slice(repo, "swarm/lane-x/z900", {"src/a.txt": "slice\n"})
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", "--probe", "{python} tools/ops/sees_slice.py")
    holds("F1", "the checks run in a worktree at the offered head: a probe that needs the slice's content passes while the "
                "shared checkout still holds the old content",
          lambda: code == 0 and rec["verdict"] == "green" and (repo / "src" / "a.txt").read_text() == "a0\n")

    repo = lab.repo("judges_clean")
    lab.slice(repo, "swarm/lane-x/z900", {"src/b.txt": "b1\n"})
    write(repo, "README.md", "dirty in the shared checkout\n")
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", "--probe", "{python} tools/ops/readme_clean.py")
    holds("F3", "uncommitted edits in the shared checkout are invisible to the checks", lambda: code == 0 and rec["verdict"] == "green")

    repo = lab.repo("leaks")
    lab.slice(repo, "swarm/lane-x/z900", {"src/b.txt": "b1\n"})
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", "--probe", "{python} tools/ops/leak.py", "--land")
    holds("F2", "a check that writes into its working directory writes into the worktree, not the shared checkout",
          lambda: code == 0 and not (repo / "leak.txt").exists() and g(repo, "status", "--porcelain") == "")


def group_g(lab: Lab, land_py: Path) -> None:
    repo = lab.repo("errors")
    code, out, rec = run_land(land_py, repo, "no/such/branch", *ok_probe(), "--land")
    holds("G1", "an unknown branch is an error (exit 2) with no receipt", lambda: code == 2 and rec is None)
    code, out, rec = run_land(land_py, repo, "main", *ok_probe(), "--land")
    holds("G2", "a branch that is main has nothing to land (exit 2)", lambda: code == 2 and rec is None)

    repo = lab.repo("race")
    lab.slice(repo, "swarm/lane-x/z900", {"src/b.txt": "b1\n"})
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", "--no-ci", "--probe",
                              f'{{python}} tools/ops/moves_main.py "{repo}"', "--land")
    holds("G3", "main moving while the checks run is needs-rebase, not a merge of something that was never checked",
          lambda: code == 3 and rec["verdict"] == "needs-rebase" and rec["main_tip_after"] == tips(repo)
          and (repo / "src" / "b.txt").read_text() == "b0\n")

    repo = lab.repo("index_lock")
    head = lab.slice(repo, "swarm/lane-x/z900", {"src/b.txt": "b1\n"})
    lock = repo / ".git" / "index.lock"
    cmd = [sys.executable, str(LAND_PY), "swarm/lane-x/z900", "--repo", str(repo), "--ticket", "Z-900", "--lane", "lane-x",
           "--no-ci", "--probe", "{python} tools/ops/hold.py", "--land"]
    lock.write_text("a peer is mid-commit")
    before = receipts_in(repo)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    time.sleep(7.5)                                                            # the 5 s check is over, the merge is retrying
    still_locked = lock.exists()
    lock.unlink()
    out, _ = proc.communicate(timeout=60)
    fresh = sorted(receipts_in(repo) - before)
    rec = json.loads(fresh[-1].read_text(encoding="utf-8")) if fresh else None
    holds("G4", "a peer's index.lock delays the merge but is never deleted by the runner, and the slice lands once it clears",
          lambda: still_locked and proc.returncode == 0 and rec["verdict"] == "landed" and tips(repo) == head)


# ------------------------------------------------------------------------------------------------- main
LAND_PY = ROOT / "tools" / "ops" / "land.py"


def main() -> int:
    global LAND_PY
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", action="store_true", help="keep the throwaway repositories")
    ap.add_argument("--land-py", default=None, help="run against this copy of land.py (the mutation harness)")
    ap.add_argument("--no-receipt", action="store_true")
    ap.add_argument("--only", default="", help="run only these groups, e.g. ABC")
    args = ap.parse_args()
    LAND_PY = Path(args.land_py).resolve() if args.land_py else ROOT / "tools" / "ops" / "land.py"
    started = time.monotonic()
    run_dir = SCRATCH_BASE / time.strftime("%Y%m%d-%H%M%S") / f"p{os.getpid()}"
    run_dir.mkdir(parents=True)
    lab = Lab(run_dir)
    only = set(args.only.upper())
    for letter, fn in (("A", group_a), ("B", group_b), ("C", group_c), ("D", group_d), ("E", group_e), ("F", group_f),
                       ("G", group_g)):
        if only and letter not in only:
            continue
        try:
            fn(lab, LAND_PY)
        except Exception as exc:                                  # noqa: BLE001
            check(f"{letter}-setup", f"group {letter} ran to the end", False, f"{type(exc).__name__}: {exc}")
    passed = sum(1 for r in results if r["ok"])
    failed = [r["id"] for r in results if not r["ok"]]
    print(f"\n{passed} PASS / {len(failed)} FAIL  ({time.monotonic() - started:.0f} s)  land.py={LAND_PY}")
    if failed:
        print("failed:", ", ".join(failed))
    if not args.no_receipt:
        out = ROOT / "outputs" / "receipts"
        out.mkdir(parents=True, exist_ok=True)
        try:
            rev = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True).strip()
        except Exception:                                         # noqa: BLE001
            rev = "unknown"
        path = out / f"{time.strftime('%Y%m%d-%H%M%S')}_land_probe.json"
        path.write_text(json.dumps({"probe": "tools/ops/probe_land.py", "task": "Z-204", "tree": rev,
                                    "land_py": str(LAND_PY), "seconds": round(time.monotonic() - started, 1),
                                    "passed": passed, "failed": len(failed), "results": results, "notes": NOTES}, indent=2) + "\n",
                        encoding="utf-8")
        print("receipt:", path)
    if not failed and not args.keep:
        _rm(run_dir)
    else:
        print("scratch kept:", run_dir)
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())

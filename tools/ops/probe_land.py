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
  G  unknown branch, branch at main, main moving while the checks run, a peer holding index.lock, two receipts in one second
  H  main moved only through letters and docs: the runner replays the slice on the new tip itself (before the checks and
     again before the landing), and refuses (with --no-replay-code) when main moved through code, through a path the slice touches, or the
     slice has a merge commit; --no-auto-rebase; a replay that does not apply; a branch already on main
  I  code replay, the default (Z-229, Argon msg-046): main moved through code the slice does not touch (Cursor's finding of
     06:51): the slice is replayed over it and the REPLAYED head is verified; a path both sides touched stays needs-rebase; a move through code
     while the checks run costs one more round (at most --max-rounds), a letter never does
  J  the GPU queue guard (Z-228): a check is held (never started, or frozen mid-run) while a lease or a queued job exists in the
     repository's Temp/, and runs on when both are gone; --timeout counts the seconds it ran, not the seconds it was held (and a check
     past its running budget is still killed); --yield-max-wait ends a stuck queue as an error, not as a red slice; --no-yield and
     --yield-temp; a stale lease holds nothing; no psutil is a refusal that names --no-yield, not an unguarded run; the receipt says
     how often and how long
  K  what a check meets in a fresh land worktree, and under which interpreter (Z-233, the first Z-188 run, 08:18): an empty Temp/ in the
     worktree (and nothing of the shared Temp/ copied in); {python} is --python PATH, the receipt names the interpreter (path, source,
     version, packages) and a check that dies on a missing module or attribute says so in the verdict with the interpreter named, and a
     plain failure does not; native_rebuild_due follows core_freshness.COMPILED_INPUTS, not "anything under native/"; the shared
     frontend/node_modules is linked into every worktree unless --no-link-node-modules

    python tools/ops/probe_land.py [--keep] [--land-py PATH] [--no-receipt]
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import stat
import subprocess
import sys
import time
from importlib import metadata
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
    # argv: <repo> [code|docs|empty]; one commit on main while the checks run, through code, through a letter, or through nothing
    "moves_main.py": ("import pathlib, subprocess, sys\nrepo = sys.argv[1]\nmode = sys.argv[2] if len(sys.argv) > 2 else 'code'\n"
                      "if mode == 'empty':\n    subprocess.run(['git', '-C', repo, 'commit', '--allow-empty', '-q', '-m', 'race: an empty commit'], check=True)\n"
                      "else:\n    p = pathlib.Path(repo, 'MAILBOX.md' if mode == 'docs' else 'src/a.txt')\n"
                      "    p.write_bytes(p.read_bytes() + b'race line\\n')\n"
                      "    subprocess.run(['git', '-C', repo, 'commit', '-q', '-am', f'race: main moves ({mode}) while the checks run'], check=True)\n"
                      "print('main moved', mode)\n"),
    "sees_drift.py": ("import pathlib, sys\nok = (pathlib.Path('src/b.txt').read_text() == 'b1\\n' and 'letter 2' in pathlib.Path('MAILBOX.md').read_text())\n"
                      "print('sees_drift', ok)\nsys.exit(0 if ok else 1)\n"),
    "hold.py": "import time\ntime.sleep(5)\nprint('held 5 s')\n",
    "sees_code_drift.py": ("import pathlib, sys\nok = (pathlib.Path('src/b.txt').read_text() == 'b1\\n' and pathlib.Path('src/a.txt').read_text() == 'a-main\\n')\n"
                           "print('sees_code_drift', ok)\nsys.exit(0 if ok else 1)\n"),
    # argv: <repo> <code|docs> <marker file>; moves main ONCE (the first run), then prints the tree it is judging in every run
    "moves_main_once.py": ("import pathlib, subprocess, sys\nrepo, mode, marker = sys.argv[1], sys.argv[2], pathlib.Path(sys.argv[3])\n"
                           "if not marker.exists():\n    marker.write_text('moved')\n"
                           "    p = pathlib.Path(repo, 'MAILBOX.md' if mode == 'docs' else 'src/a.txt')\n"
                           "    p.write_bytes(p.read_bytes() + b'race line\\n')\n"
                           "    subprocess.run(['git', '-C', repo, 'commit', '-q', '-am', f'race: main moves ({mode}) once while the checks run'], check=True)\n"
                           "print('tree', repr(pathlib.Path('src/a.txt').read_text()))\n"),
    # Z-233: what a check meets in a fresh land worktree, and under which interpreter
    "needs_temp.py": ("import pathlib, sys\nt = pathlib.Path('Temp')\nok = t.is_dir()\nif ok:\n    (t / 'dispatch_routes.json').write_text('{}')\n"
                      "print('temp_dir', ok)\nsys.exit(0 if ok else 1)\n"),
    "which_python.py": "import sys\nprint('interpreter=' + sys.executable)\nprint('prefix=' + sys.prefix)\n",
    "imports_missing.py": "import zz_module_that_is_not_installed\n",
    "module_lacks_attribute.py": "import json\njson.zz_function_json_does_not_have()\n",
    "sees_node_modules.py": "import pathlib\nprint('probe sees node_modules=' + str(pathlib.Path('frontend/node_modules/marker.txt').exists()))\n",
    # Z-228: what a check does while the GPU queue holds it. stamp.py <file> writes the time it first ran an instruction;
    # span.py <dir> <seconds> writes `started`, sleeps, then writes `ended`
    "stamp.py": "import pathlib, sys, time\npathlib.Path(sys.argv[1]).write_text(f'{time.time():.3f}')\nprint('stamped')\n",
    "span.py": ("import pathlib, sys, time\nd = pathlib.Path(sys.argv[1])\n(d / 'started').write_text(f'{time.time():.3f}')\n"
                "time.sleep(float(sys.argv[2]))\n(d / 'ended').write_text(f'{time.time():.3f}')\nprint('ran', sys.argv[2])\n"),
}

results: list[dict] = []
NOTES: list[dict] = []


def check(cid: str, text: str, ok: bool, detail: str = "") -> bool:
    results.append({"id": cid, "text": text, "ok": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {cid} {text}" + (f"  ({detail})" if detail and not ok else ""))
    return bool(ok)


def tail_text(check_result: dict) -> str:
    """A check's output tail as one string (the receipt keeps it as a list of lines, so `x in tail` would be a whole-line match)."""
    tail = check_result.get("tail") or ""
    return tail if isinstance(tail, str) else "\n".join(tail)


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
    if sys.version_info >= (3, 12):                             # `onerror` is deprecated from 3.12 (a warning on every run)
        shutil.rmtree(path, onexc=onerror)
    else:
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

    def slice(self, repo: Path, branch: str, edits: dict[str, str], base: str = "main", subject: str = "the slice",
              name_paths: bool = True) -> str:
        g(repo, "checkout", "-q", "-b", branch, base)
        for rel, text in edits.items():
            write(repo, rel, text)
        g(repo, "add", "-A")
        if name_paths:      # Z-244: a synthetic slice names its paths like an honest lane message - in the body,
            g(repo, "commit", "-q", "-m", subject, "-m", "paths: " + ", ".join(sorted(edits)))   # subjects stay exact
        else:
            g(repo, "commit", "-q", "-m", subject)
        head = g(repo, "rev-parse", "HEAD")
        g(repo, "checkout", "-q", "main")
        return head


def receipts_in(repo: Path) -> set[Path]:
    d = repo / "outputs" / "receipts"
    return set(d.glob("*_land_*.json")) if d.is_dir() else set()


def kill_tree(pid: int) -> None:
    """A runner that hangs, and the checks it started: held by the guard they are suspended, and would outlive the runner."""
    subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)


def run_land(land_py: Path, repo: Path, branch: str, *extra: str, ticket: str = "Z-900", lane: str = "lane-x",
             timeout: float = 120.0):
    before = receipts_in(repo)
    cmd = [sys.executable, str(land_py), branch, "--repo", str(repo), "--ticket", ticket, "--lane", lane, *extra]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    try:
        stdout, _ = proc.communicate(timeout=timeout)
        code = proc.returncode
    except subprocess.TimeoutExpired:
        kill_tree(proc.pid)
        stdout, _ = proc.communicate()
        code = -999                                     # a runner that never ends is a red check of its group, not a crashed group
    fresh = sorted(receipts_in(repo) - before)
    rec = json.loads(fresh[-1].read_text(encoding="utf-8")) if fresh else None
    return code, stdout, rec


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
    holds("A5", "a slice touching a native source says a rebuild is due (the daemon's plugin set); group K pins what does not",
          lambda: rec["flags"]["touches_native"] is True and rec["flags"]["native_rebuild_due"] is True
          and rec["flags"]["touches_frontend"] is False)

    repo = lab.repo("two_in_order")
    h1 = lab.slice(repo, "swarm/lane-a/z901", {"src/a.txt": "a1\n"}, subject="first")
    lab.slice(repo, "swarm/lane-b/z902", {"src/b.txt": "b1\n"}, subject="second")
    c1, _, r1 = run_land(land_py, repo, "swarm/lane-a/z901", *ok_probe(), "--land", ticket="Z-901")
    c2, _, r2 = run_land(land_py, repo, "swarm/lane-b/z902", *ok_probe(), "--land", "--no-replay-code", ticket="Z-902")
    holds("A6a", "the first slice lands; the second, cut from the old main, comes back needs-rebase (exit 3) when code is not replayed (the default replays it: group I)",
          lambda: c1 == 0 and tips(repo) == h1 and c2 == 3 and r2["verdict"] == "needs-rebase")
    g(repo, "checkout", "-q", "swarm/lane-b/z902")
    g(repo, "rebase", "-q", "main")
    new_head = g(repo, "rev-parse", "HEAD")
    g(repo, "checkout", "-q", "main")
    c3, _, r3 = run_land(land_py, repo, "swarm/lane-b/z902", *ok_probe(), "--land", "--no-replay-code", ticket="Z-902")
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
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", *ok_probe(), "--land", "--no-replay-code")
    holds("C1", "a branch that does not descend from main is needs-rebase (exit 3) when code replay is off, main untouched, nothing was checked",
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
                              f'{{python}} tools/ops/moves_main.py "{repo}" code', "--land", "--no-replay-code")
    holds("G3", "with code replay off, main moving through code while the checks run is needs-rebase, not a merge of something that was never checked",
          lambda: code == 3 and rec["verdict"] == "needs-rebase" and rec["main_tip_after"] == tips(repo)
          and (repo / "src" / "b.txt").read_text() == "b0\n" and "main moved through code" in rec["reason"])

    repo = lab.repo("index_lock")
    head = lab.slice(repo, "swarm/lane-x/z900", {"src/b.txt": "b1\n"})
    lock = repo / ".git" / "index.lock"
    cmd = [sys.executable, str(land_py), "swarm/lane-x/z900", "--repo", str(repo), "--ticket", "Z-900", "--lane", "lane-x",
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

    # G5 receipts are evidence. The receipt name is stamped to the second, so two runs of one ticket and head inside a second
    # (a verify-only run right after a refusal, as D1 and D2 do on a fast machine) used to overwrite each other.
    import importlib.util
    import types
    repo = lab.repo("receipt_names")
    spec = importlib.util.spec_from_file_location("land_under_test", land_py)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    real_time, mod.time = mod.time, types.SimpleNamespace(strftime=lambda fmt: "20000101-000000", monotonic=time.monotonic, sleep=time.sleep)
    try:
        first = mod.write_receipt(repo, {"ticket": "Z-900", "head": "abcdef1234", "verdict": "red", "n": 1})
        second = mod.write_receipt(repo, {"ticket": "Z-900", "head": "abcdef1234", "verdict": "green", "n": 2})
    finally:
        mod.time = real_time
    holds("G5", "two receipts for one ticket and head written inside the same second both survive (the first is not overwritten)",
          lambda: first != second and first.is_file() and second.is_file() and json.loads(first.read_text(encoding="utf-8"))["n"] == 1
          and json.loads(second.read_text(encoding="utf-8"))["n"] == 2 and first.name.startswith("20000101-000000_land_Z-900_abcdef1"))


def letter(repo: Path, n: int, rel: str = "MAILBOX.md") -> str:
    """One commit on main that only appends to a coordination file (the way every peer's letter does)."""
    p = repo / rel
    base = p.read_text(encoding="utf-8") if p.exists() else ""
    write(repo, rel, base + f"letter {n}\n")
    g(repo, "add", "-A")
    g(repo, "commit", "-q", "-m", f"MAILBOX: letter {n}")
    return tips(repo)


def group_h(lab: Lab, land_py: Path) -> None:
    """Main moved only through letters and docs (Cursor's finding of 05:27): the runner replays the slice itself."""
    repo = lab.repo("docs_drift")
    head = lab.slice(repo, "swarm/lane-x/z900", {"src/b.txt": "b1\n"}, subject="the slice: b1")
    letter(repo, 1)
    moved = letter(repo, 2)
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", "--probe", "{python} tools/ops/sees_drift.py", "--land")
    landed = tips(repo)
    holds("H1a", "main moved only by two letters: the slice still lands (exit 0, landed), as a NEW head on top of the letters",
          lambda: code == 0 and rec["verdict"] == "landed" and landed not in (head, moved) and g(repo, "rev-parse", "main~1") == moved)
    holds("H1b", "the replayed commit keeps the author's message and identity",
          lambda: g(repo, "log", "-1", "--format=%s", "main") == "the slice: b1"
          and g(repo, "log", "-1", "--format=%an <%ae>", "main") == "QA probe <qa@example.invalid>")
    holds("H1c", "the receipt names the offered head, the replayed one, what it was replayed on and how many commits it absorbed",
          lambda: rec["offered_head"] == head and rec["head"] == landed and rec["main_tip_before"] == moved and len(rec["replays"]) == 1
          and rec["replays"][0]["from"] == head and rec["replays"][0]["onto"] == moved and rec["replays"][0]["to"] == landed
          and rec["replays"][0]["main_commits_absorbed"] == 2 and rec["files"] == ["src/b.txt"])
    holds("H1d", "the replayed head differs from the offered one in the letters and nothing else",
          lambda: g(repo, "diff", "--name-only", head, landed) == "MAILBOX.md"
          and rec["replays"][0]["differs_from_what_was_replayed_only_in"] == ["MAILBOX.md"])
    holds("H1e", "the checks judged the replayed tree (the slice AND the letters together), not the offered one",
          lambda: rec["checks"][1]["exit"] == 0 and "sees_drift True" in rec["checks"][1]["tail"])
    holds("H1f", "no worktree is left behind (the verification one and the throwaway replay one)", lambda: only_main_worktree(repo))
    holds("H1g", "the shared checkout holds the slice and the letters, and the author's branch ref was not moved",
          lambda: (repo / "src" / "b.txt").read_text() == "b1\n" and "letter 2" in (repo / "MAILBOX.md").read_text()
          and g(repo, "rev-parse", "swarm/lane-x/z900") == head and g(repo, "status", "--porcelain") == "")

    repo = lab.repo("board_and_docs")
    head = lab.slice(repo, "swarm/lane-x/z900", {"src/b.txt": "b1\n"})
    write(repo, "BOARD.md", "board\nnew row\n")
    write(repo, "docs/note.md", "a note\n")
    g(repo, "add", "-A")
    g(repo, "commit", "-q", "-m", "BOARD and docs")
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", *ok_probe(), "--land")
    holds("H2", "BOARD.md and docs/ count as documentation too: the slice lands over a commit that touched both",
          lambda: code == 0 and rec["verdict"] == "landed" and tips(repo) != head
          and sorted(rec["replays"][0]["differs_from_what_was_replayed_only_in"]) == ["BOARD.md", "docs/note.md"])

    repo = lab.repo("code_drift")
    head = lab.slice(repo, "swarm/lane-x/z900", {"src/b.txt": "b1\n"})
    write(repo, "src/a.txt", "a-main\n")
    write(repo, "MAILBOX.md", "mail\nletter 1\n")
    g(repo, "commit", "-q", "-am", "a letter AND a code change")
    moved = tips(repo)
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", *ok_probe(), "--land", "--no-replay-code")
    holds("H3", "with code replay off, a main that moved through code as well is needs-rebase (exit 3): the author rebases over code, the runner does not",
          lambda: code == 3 and rec["verdict"] == "needs-rebase" and tips(repo) == moved and rec["checks"] == []
          and "main moved through code (src/a.txt" in rec["reason"] and "replays" not in rec and only_main_worktree(repo))

    repo = lab.repo("same_letter_file")
    lab.slice(repo, "swarm/lane-x/z900", {"MAILBOX.md": "mail\nthe slice's own letter\n", "src/b.txt": "b1\n"})
    moved = letter(repo, 1)
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", *ok_probe(), "--land")
    holds("H4", "letters on main that touch a file the slice also touches are NOT replayed (they could conflict): needs-rebase",
          lambda: code == 3 and rec["verdict"] == "needs-rebase" and tips(repo) == moved
          and "touch paths the slice touches (MAILBOX.md)" in rec["reason"])

    repo = lab.repo("flag_off")
    lab.slice(repo, "swarm/lane-x/z900", {"src/b.txt": "b1\n"})
    moved = letter(repo, 1)
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", *ok_probe(), "--land", "--no-auto-rebase")
    holds("H5", "--no-auto-rebase restores the old rule: any divergence is needs-rebase, even a letter",
          lambda: code == 3 and rec["verdict"] == "needs-rebase" and tips(repo) == moved and "--no-auto-rebase" in rec["reason"])

    repo = lab.repo("verify_only_drift")
    head = lab.slice(repo, "swarm/lane-x/z900", {"src/b.txt": "b1\n"})
    moved = letter(repo, 2)
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", "--probe", "{python} tools/ops/sees_drift.py")
    holds("H6", "verify-only over a letter-only drift verifies the replayed head and moves nothing (exit 0, green)",
          lambda: code == 0 and rec["verdict"] == "green" and tips(repo) == moved and rec["mode"] == "verify"
          and rec["replays"][0]["onto"] == moved and rec["head"] != head and g(repo, "rev-parse", "swarm/lane-x/z900") == head
          and only_main_worktree(repo))

    repo = lab.repo("race_docs")
    head = lab.slice(repo, "swarm/lane-x/z900", {"src/b.txt": "b1\n"})
    before = tips(repo)
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", "--no-ci", "--probe",
                              f'{{python}} tools/ops/moves_main.py "{repo}" docs', "--land")
    holds("H7", "a letter landing on main while the checks run is absorbed: the head is replayed once more and lands",
          lambda: code == 0 and rec["verdict"] == "landed" and tips(repo) == rec["head"] and len(rec["replays"]) == 1
          and rec["replays"][0]["from"] == head and rec["replays"][0]["onto"] != before
          and g(repo, "rev-parse", "main~1") == rec["replays"][0]["onto"]
          and "race line" in (repo / "MAILBOX.md").read_text() and (repo / "src" / "b.txt").read_text() == "b1\n")

    repo = lab.repo("drift_then_race")
    head = lab.slice(repo, "swarm/lane-x/z900", {"src/b.txt": "b1\n"})
    letter(repo, 1)
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", "--no-ci", "--probe",
                              f'{{python}} tools/ops/moves_main.py "{repo}" docs', "--land")
    holds("H8", "a drift before the offer is replayed, and another during the checks is replayed again: two replays, one landing",
          lambda: code == 0 and rec["verdict"] == "landed" and len(rec["replays"]) == 2 and rec["replays"][0]["from"] == head
          and rec["replays"][1]["from"] == rec["replays"][0]["to"] and rec["replays"][1]["to"] == tips(repo)
          and g(repo, "diff", "--name-only", head, tips(repo)) == "MAILBOX.md")

    repo = lab.repo("already_on_main")
    lab.slice(repo, "swarm/lane-x/z900", {"src/b.txt": "b1\n"})
    g(repo, "merge", "-q", "--ff-only", "swarm/lane-x/z900")
    letter(repo, 1)
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", *ok_probe(), "--land")
    holds("H9", "a branch already contained in main is an error (exit 2, no receipt), not an empty replay",
          lambda: code == 2 and rec is None and "already contained" in out)

    repo = lab.repo("merge_commit")
    g(repo, "checkout", "-q", "-b", "swarm/lane-x/z900", "main")
    write(repo, "src/b.txt", "b1\n")
    g(repo, "add", "-A")
    g(repo, "commit", "-q", "-m", "slice commit")
    g(repo, "checkout", "-q", "-b", "side", "main")
    write(repo, "src/a.txt", "a-side\n")
    g(repo, "commit", "-q", "-am", "side commit")
    g(repo, "checkout", "-q", "swarm/lane-x/z900")
    g(repo, "merge", "-q", "--no-ff", "-m", "merge side", "side")
    g(repo, "checkout", "-q", "main")
    moved = letter(repo, 1)
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", *ok_probe(), "--land")
    holds("H10", "a slice that carries a merge commit is never replayed (a replay would flatten it): needs-rebase",
          lambda: code == 3 and rec["verdict"] == "needs-rebase" and tips(repo) == moved and "merge commit" in rec["reason"])

    repo = lab.repo("hook_refuses")
    head = lab.slice(repo, "swarm/lane-x/z900", {"src/b.txt": "b1\n"})
    moved = letter(repo, 1)
    hook = repo / ".git" / "hooks" / "pre-rebase"
    hook.write_bytes(b"#!/bin/sh\nexit 1\n")
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", *ok_probe(), "--land")
    holds("H11", "a replay that does not apply (here a refusing hook) is needs-rebase, nothing moves, and no worktree or rebase is left",
          lambda: code == 3 and rec["verdict"] == "needs-rebase" and tips(repo) == moved and "replaying the slice" in rec["reason"]
          and only_main_worktree(repo) and not (repo / ".git" / "rebase-merge").exists())
    hook.unlink()

    repo = lab.repo("empty_drift")
    head = lab.slice(repo, "swarm/lane-x/z900", {"src/b.txt": "b1\n"})
    g(repo, "commit", "-q", "--allow-empty", "-m", "an empty commit on main")
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", *ok_probe(), "--land")
    holds("H12", "a commit on main that changes no file is no drift: the slice lands",
          lambda: code == 0 and rec["verdict"] == "landed" and rec["replays"][0]["differs_from_what_was_replayed_only_in"] == [])


def commit_on_main(repo: Path, rel: str, text: str, subject: str) -> str:
    """One commit on main that rewrites one file (a peer's tool commit, in the shape Cursor met twice at 06:5x)."""
    write(repo, rel, text)
    g(repo, "add", "-A")
    g(repo, "commit", "-q", "-m", subject)
    return tips(repo)


def group_i(lab: Lab, land_py: Path) -> None:
    """Code replay, the default since Z-229 (Argon msg-046): main moved through code the slice does not touch."""
    repo = lab.repo("code_replay")
    head = lab.slice(repo, "swarm/lane-x/z900", {"src/b.txt": "b1\n"}, subject="the slice: b1")
    moved = commit_on_main(repo, "src/a.txt", "a-main\n", "main moves through src/a.txt")
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", "--probe", "{python} tools/ops/sees_code_drift.py", "--land")
    landed = tips(repo)
    holds("I1a", "main moved through code the slice does not touch: by default the slice lands, as a NEW head on top of that code",
          lambda: code == 0 and rec["verdict"] == "landed" and landed not in (head, moved) and g(repo, "rev-parse", "main~1") == moved)
    holds("I1b", "the checks judged the replayed tree (the slice AND the code main gained, together)",
          lambda: rec["checks"][1]["exit"] == 0 and "sees_code_drift True" in tail_text(rec["checks"][1]))
    holds("I1c", "the receipt names the code the replay went over, and the replayed head differs from the offered one in that code and nothing else",
          lambda: rec["replays"][0]["code_paths_replayed_over"] == ["src/a.txt"] and g(repo, "diff", "--name-only", head, landed) == "src/a.txt"
          and rec["replay_code"] is True and rec["rounds_run"] == 1 and "rounds" not in rec)
    holds("I1d", "no worktree is left behind and the author's branch ref was not moved",
          lambda: only_main_worktree(repo) and g(repo, "rev-parse", "swarm/lane-x/z900") == head)

    repo = lab.repo("code_no_flag")
    lab.slice(repo, "swarm/lane-x/z900", {"src/b.txt": "b1\n"})
    moved = commit_on_main(repo, "src/a.txt", "a-main\n", "main moves through src/a.txt")
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", *ok_probe(), "--land", "--no-replay-code")
    holds("I2", "with --no-replay-code the same drift is needs-rebase (exit 3, nothing checked, nothing moved) and the reason names the flag",
          lambda: code == 3 and rec["verdict"] == "needs-rebase" and tips(repo) == moved and rec["checks"] == []
          and "main moved through code (src/a.txt" in rec["reason"] and "--no-replay-code" in rec["reason"] and "replays" not in rec
          and rec["replay_code"] is False)

    repo = lab.repo("code_overlap")
    lab.slice(repo, "swarm/lane-x/z900", {"src/b.txt": "b1\n"})
    moved = commit_on_main(repo, "src/b.txt", "b-main\n", "main moves through src/b.txt too")
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", *ok_probe(), "--land")
    holds("I3", "a path both sides touched is needs-rebase even with code replay on, named, and nothing moves (the runner never resolves a conflict)",
          lambda: code == 3 and rec["verdict"] == "needs-rebase" and tips(repo) == moved and rec["checks"] == []
          and "touch paths the slice touches (src/b.txt)" in rec["reason"] and only_main_worktree(repo))

    repo = lab.repo("race_code_once")
    head = lab.slice(repo, "swarm/lane-x/z900", {"src/b.txt": "b1\n"})
    marker = lab.base / f"marker_{lab.count}.txt"
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", "--no-ci", "--probe",
                              f'{{python}} tools/ops/moves_main_once.py "{repo}" code "{marker}"', "--land")
    holds("I4a", "main moved through code while the checks ran: the replayed head was verified AGAIN (two rounds) and lands",
          lambda: code == 0 and rec["verdict"] == "landed" and rec["rounds_run"] == 2 and len(rec["rounds"]) == 1 and tips(repo) == rec["head"]
          and rec["rounds"][0]["main_moved_through"] == ["src/a.txt"] and rec["rounds"][0]["replayed_to"] == rec["head"]
          and rec["rounds"][0]["head"] == head)
    holds("I4b", "round 1 judged the offered tree and round 2 the replayed one (the race line is in src/a.txt only in the second)",
          lambda: "race line" not in tail_text(rec["rounds"][0]["checks"][-1]) and "race line" in tail_text(rec["checks"][-1]))
    holds("I4c", "the shared checkout holds the slice and the code main gained, and no worktree is left behind",
          lambda: (repo / "src" / "b.txt").read_text() == "b1\n" and "race line" in (repo / "src" / "a.txt").read_text()
          and only_main_worktree(repo))

    repo = lab.repo("race_code_always")
    head = lab.slice(repo, "swarm/lane-x/z900", {"src/b.txt": "b1\n"})
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", "--no-ci", "--probe", f'{{python}} tools/ops/moves_main.py "{repo}" code',
                              "--land", "--max-rounds", "2")
    holds("I5", "main keeps moving through code: after --max-rounds rounds the runner stops with needs-rebase and lands nothing (the last replayed head was never verified)",
          lambda: code == 3 and rec["verdict"] == "needs-rebase" and rec["rounds_run"] == 2 and len(rec["rounds"]) == 1
          and "--max-rounds" in rec["reason"] and (repo / "src" / "b.txt").read_text() == "b0\n"
          and tips(repo) not in (head, rec["head"]) and only_main_worktree(repo))

    repo = lab.repo("race_code_one_round")
    head = lab.slice(repo, "swarm/lane-x/z900", {"src/b.txt": "b1\n"})
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", "--no-ci", "--probe", f'{{python}} tools/ops/moves_main.py "{repo}" code',
                              "--land", "--max-rounds", "1")
    holds("I6", "--max-rounds 1 allows no second verification: a move through code during the only round is needs-rebase and lands nothing",
          lambda: code == 3 and rec["verdict"] == "needs-rebase" and rec["rounds_run"] == 1 and "rounds" not in rec
          and "--max-rounds" in rec["reason"] and (repo / "src" / "b.txt").read_text() == "b0\n" and only_main_worktree(repo))

    repo = lab.repo("race_docs_flag")
    head = lab.slice(repo, "swarm/lane-x/z900", {"src/b.txt": "b1\n"})
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", "--no-ci", "--probe", f'{{python}} tools/ops/moves_main.py "{repo}" docs',
                              "--land")
    holds("I7", "a letter landing while the checks run is still absorbed in ONE round with code replay on (documentation never costs a second verification)",
          lambda: code == 0 and rec["verdict"] == "landed" and rec["rounds_run"] == 1 and "rounds" not in rec
          and rec["replays"][0]["code_paths_replayed_over"] == [] and tips(repo) == rec["head"])

    repo = lab.repo("race_code_no_flag")
    lab.slice(repo, "swarm/lane-x/z900", {"src/b.txt": "b1\n"})
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", "--no-ci", "--probe", f'{{python}} tools/ops/moves_main.py "{repo}" code',
                              "--land", "--no-replay-code")
    holds("I8", "with --no-replay-code a move through code while the checks ran is needs-rebase, as before, and lands nothing",
          lambda: code == 3 and rec["verdict"] == "needs-rebase" and "while the slice was verified" in rec["reason"]
          and "--no-replay-code" in rec["reason"] and (repo / "src" / "b.txt").read_text() == "b0\n" and only_main_worktree(repo))

    repo = lab.repo("race_overlap")
    lab.slice(repo, "swarm/lane-x/z900", {"src/a.txt": "slice\n"})
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", "--no-ci", "--probe", f'{{python}} tools/ops/moves_main.py "{repo}" code',
                              "--land")
    holds("I9", "a move through a path the slice touches while the checks ran is needs-rebase even with code replay on, and the slice does not land",
          lambda: code == 3 and rec["verdict"] == "needs-rebase" and "touch paths the slice touches (src/a.txt)" in rec["reason"]
          and (repo / "src" / "a.txt").read_text() == "a0\nrace line\n" and only_main_worktree(repo))

    repo = lab.repo("merge_commit_code")
    g(repo, "checkout", "-q", "-b", "swarm/lane-x/z900", "main")
    write(repo, "src/b.txt", "b1\n")
    g(repo, "add", "-A")
    g(repo, "commit", "-q", "-m", "slice commit")
    g(repo, "checkout", "-q", "-b", "side", "main")
    write(repo, "frontend/f.ts", "f-side\n")
    g(repo, "commit", "-q", "-am", "side commit")
    g(repo, "checkout", "-q", "swarm/lane-x/z900")
    g(repo, "merge", "-q", "--no-ff", "-m", "merge side", "side")
    g(repo, "checkout", "-q", "main")
    moved = commit_on_main(repo, "src/a.txt", "a-main\n", "main moves through src/a.txt")
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", *ok_probe(), "--land")
    holds("I10", "a slice that carries a merge commit is never replayed, over code either: needs-rebase",
          lambda: code == 3 and rec["verdict"] == "needs-rebase" and tips(repo) == moved and "merge commit" in rec["reason"])

    repo = lab.repo("flags_conflict")
    lab.slice(repo, "swarm/lane-x/z900", {"src/b.txt": "b1\n"})
    moved = commit_on_main(repo, "src/a.txt", "a-main\n", "main moves through src/a.txt")
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", *ok_probe(), "--land", "--no-auto-rebase")
    holds("I11a", "--no-auto-rebase turns every replay off, code included: every divergence is needs-rebase",
          lambda: code == 3 and rec["verdict"] == "needs-rebase" and tips(repo) == moved and "--no-auto-rebase" in rec["reason"])
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", *ok_probe(), "--land", "--no-replay")
    holds("I11b", "--no-replay is the author's name for the same opt-out",
          lambda: code == 3 and rec["verdict"] == "needs-rebase" and tips(repo) == moved and "--no-auto-rebase" in rec["reason"])
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", *ok_probe(), "--land", "--replay-code")
    holds("I11c", "--replay-code is still accepted (it is the default now): the same drift lands",
          lambda: code == 0 and rec["verdict"] == "landed" and rec["replay_code"] is True)



# ------------------------------------------------------------------------------------------------- L: the naming gate (Z-244)
def group_l(lab: Lab, land_py: Path) -> None:
    repo = lab.repo("d50246a_shape")
    base = tips(repo)
    lab.slice(repo, "swarm/lane-x/z900", {"MAILBOX.md": "mail2\n", "src/a.txt": "a1\n", "src/b.txt": "b1\n"},
              subject="MAILBOX: Z-900 measured things", name_paths=False)
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", *ok_probe(), "--land")
    holds("L1a", "the d50246a shape is refused before any check is cut (exit 4, verdict refused, no checks ran)",
          lambda: code == 4 and rec["verdict"] == "refused" and rec["checks"] == [] and tips(repo) == base)
    holds("L1b", "the refusal names the commit, the unnamed paths and what would pass",
          lambda: "src/a.txt" in rec["reason"] and "src/b.txt" in rec["reason"] and "--allow-unnamed" in rec["reason"]
          and rec["naming"]["unnamed"] and rec["naming"]["unnamed"][0]["paths"] == ["src/a.txt", "src/b.txt"])

    repo = lab.repo("honest_names")
    lab.slice(repo, "swarm/lane-x/z900", {"src/b.txt": "b1\n"}, subject="src/b.txt: the one file", name_paths=False)
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", *ok_probe(), "--land")
    holds("L2", "a message that names the path lands as before", lambda: code == 0 and rec["verdict"] == "landed")

    repo = lab.repo("prefix_and_filename")
    lab.slice(repo, "swarm/lane-x/z900", {"src/a.txt": "a1\n", "src/b.txt": "b1\n"},
              subject="src/: both, and b.txt by name", name_paths=False)
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", *ok_probe(), "--land")
    holds("L3", "a directory prefix and a file name each name their paths",
          lambda: code == 0 and rec["verdict"] == "landed")

    repo = lab.repo("allow_unnamed")
    lab.slice(repo, "swarm/lane-x/z900", {"src/b.txt": "b1\n"}, subject="a topic, no path", name_paths=False)
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", *ok_probe(), "--land", "--allow-unnamed", "src/b.txt")
    holds("L4a", "--allow-unnamed is the way past an unnamed path, and the slice lands",
          lambda: code == 0 and rec["verdict"] == "landed")
    holds("L4b", "the receipt records the excuse (the flag, and the commit/path it excused)",
          lambda: rec["naming"]["allow_unnamed"] == ["src/b.txt"]
          and rec["naming"]["excused"] == [{"commit": rec["naming"]["excused"][0]["commit"], "path": "src/b.txt"}]
          and rec["naming"]["unnamed"] == [])

    repo = lab.repo("big_commit_dirs")
    nine = {"src/a.txt": "a1\n", "src/b.txt": "b1\n", "src/c.txt": "c1\n", "src/d.txt": "d1\n",
            "native/x.cpp": "x1\n", "native/y.cpp": "y1\n", "native/z.cpp": "z1\n",
            "tools/ops/ok.py": "print('ok')\n", "tools/ops/p2.py": "print('p2')\n"}
    lab.slice(repo, "swarm/lane-x/z900", nine, subject="src/ and native/: the big one", name_paths=False)
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", *ok_probe(), "--land")
    holds("L5a", "over eight paths the commit is judged by its directories: an unnamed directory refuses",
          lambda: code == 4 and "tools/ops/ok.py" in rec["reason"] and "tools/ops/p2.py" in rec["reason"])
    repo = lab.repo("big_commit_dirs_named")
    lab.slice(repo, "swarm/lane-x/z900", nine, subject="src/, native/ and tools/ops: the big one", name_paths=False)
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", *ok_probe(), "--land")
    holds("L5b", "the same nine paths land when every directory is named",
          lambda: code == 0 and rec["verdict"] == "landed")

    repo = lab.repo("letter_case")
    lab.slice(repo, "swarm/lane-x/z900", {"MAILBOX.md": "mail2\n", "src/b.txt": "b1\n"},
              subject="mailbox: src/b.txt carried with a letter", name_paths=False)
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", *ok_probe(), "--land")
    holds("L7", "the letter files are named in any case the fleet writes them (mailbox:/board: subjects name MAILBOX.md/BOARD.md)",
          lambda: code == 0 and rec["verdict"] == "landed" and rec["naming"]["unnamed"] == [])

    repo = lab.repo("replay_not_judged")
    lab.slice(repo, "swarm/lane-x/z900", {"src/b.txt": "b1\n"}, subject="src/b.txt: offered", name_paths=False)
    letter(repo, 7)          # a main-side letter commit whose subject names no MAILBOX.md token beyond the stem
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", *ok_probe(), "--land")
    holds("L6", "a replay's commits are not judged and main-side commits are not the slice's: the replayed slice lands",
          lambda: code == 0 and rec["verdict"] == "landed" and rec.get("replays"))


# ------------------------------------------------------------------------------------------------- M: the runner restores (Z-245)
def group_m(lab: Lab, land_py: Path) -> None:
    repo = lab.repo("identical_tracked")
    lab.slice(repo, "swarm/lane-x/z900", {"src/b.txt": "b1\n"})
    write(repo, "src/b.txt", "b1\n")                       # the shared checkout holds the slice's own bytes, uncommitted
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", *ok_probe(), "--land")
    holds("M1a", "an identical tracked copy no longer refuses: the slice lands",
          lambda: code == 0 and rec["verdict"] == "landed" and (repo / "src" / "b.txt").read_text() == "b1\n")
    holds("M1b", "the receipt's restored_identical names the path with both hashes (equal) and the backup under Temp/",
          lambda: len(rec.get("restored_identical") or []) == 1
          and rec["restored_identical"][0]["path"] == "src/b.txt"
          and rec["restored_identical"][0]["checkout_sha256"] == rec["restored_identical"][0]["slice_sha256"]
          and rec["restored_identical"][0]["tracked"] is True
          and (repo / rec["restored_identical"][0]["backup"]).read_bytes() == b"b1\n")
    holds("M1c", "the checkout is clean on the restored path afterwards",
          lambda: g(repo, "status", "--porcelain", "--", "src/b.txt") == "")

    repo = lab.repo("differing_tracked")
    base = tips(repo)
    lab.slice(repo, "swarm/lane-x/z900", {"src/b.txt": "b1\n"})
    write(repo, "src/b.txt", "someone else's bytes\n")
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", *ok_probe(), "--land")
    holds("M2a", "a differing copy still refuses (exit 4) and names the file",
          lambda: code == 4 and rec["verdict"] == "refused" and "src/b.txt" in rec["reason"] and tips(repo) == base)
    holds("M2b", "the differing copy is left byte-for-byte as it was (the runner did not eat it)",
          lambda: (repo / "src" / "b.txt").read_bytes() == b"someone else's bytes\n"
          and not rec.get("restored_identical"))

    repo = lab.repo("identical_untracked")
    lab.slice(repo, "swarm/lane-x/z900", {"src/new.txt": "new1\n"})
    write(repo, "src/new.txt", "new1\n")                   # untracked, and identical to the file the slice adds
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", *ok_probe(), "--land")
    holds("M3a", "an identical untracked copy is restored (removed, backed up) and the slice lands",
          lambda: code == 0 and rec["verdict"] == "landed"
          and rec["restored_identical"][0]["path"] == "src/new.txt"
          and rec["restored_identical"][0]["tracked"] is False
          and (repo / rec["restored_identical"][0]["backup"]).read_bytes() == b"new1\n"
          and (repo / "src" / "new.txt").read_text() == "new1\n")
    holds("M3b", "the landed file is tracked and clean afterwards",
          lambda: g(repo, "status", "--porcelain", "--", "src/new.txt") == "")

    repo = lab.repo("differing_untracked")
    lab.slice(repo, "swarm/lane-x/z900", {"src/new.txt": "new1\n"})
    write(repo, "src/new.txt", "not the slice's\n")
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", *ok_probe(), "--land")
    holds("M4", "an untracked copy whose bytes differ refuses (exit 4), names the file, and is left in place",
          lambda: code == 4 and "src/new.txt" in rec["reason"]
          and (repo / "src" / "new.txt").read_bytes() == b"not the slice's\n")

    repo = lab.repo("verify_ignores_dirty")
    lab.slice(repo, "swarm/lane-x/z900", {"src/b.txt": "b1\n"})
    write(repo, "src/b.txt", "uncommitted peer work\n")
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", *ok_probe())
    holds("M5", "verify-only never touches the checkout: a differing copy is no refusal and nothing is restored",
          lambda: code == 0 and rec["verdict"] == "green" and not rec.get("restored_identical")
          and (repo / "src" / "b.txt").read_bytes() == b"uncommitted peer work\n")


# ------------------------------------------------------------------------------------------------- J: the GPU queue guard (Z-228)
def put_lease(repo: Path, pid: int | None = None, *, ttl_minutes: float = 15, start: str | None = None) -> None:
    """A GPU lease in the throwaway repository's own Temp/ (the queue land.py watches for `--repo repo`)."""
    from datetime import datetime, timezone
    temp = repo / "Temp"
    temp.mkdir(exist_ok=True)
    data: dict = {"agent": "gpu-daemon", "task": "a probe job", "ttl_minutes": ttl_minutes,
                  "start": start or datetime.now(timezone.utc).isoformat(timespec="seconds")}
    if pid is not None:
        data["pid"] = pid
    (temp / "gpu.lock").write_text(json.dumps(data), encoding="utf-8")


def drop_lease(repo: Path) -> None:
    (repo / "Temp" / "gpu.lock").unlink(missing_ok=True)


def queue_job(repo: Path, name: str = "job1") -> None:
    pending = repo / "Temp" / "gpu_jobs" / "pending"
    pending.mkdir(parents=True, exist_ok=True)
    (pending / f"{name}.json").write_text("{}", encoding="utf-8")


def clear_queue(repo: Path) -> None:
    for f in (repo / "Temp" / "gpu_jobs" / "pending").glob("*"):
        f.unlink()


def dead_pid() -> int:
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


def start_land(land_py: Path, repo: Path, branch: str, *extra: str, ticket: str = "Z-900", lane: str = "lane-x", env: dict | None = None):
    """run_land without the wait: the runner is started and the caller moves the queue while it works."""
    before = receipts_in(repo)
    cmd = [sys.executable, str(land_py), branch, "--repo", str(repo), "--ticket", ticket, "--lane", lane, *extra]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", env=env)
    return proc, before


def finish_land(proc: subprocess.Popen, repo: Path, before: set, timeout: float = 120.0):
    try:
        out, _ = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        kill_tree(proc.pid)
        out, _ = proc.communicate()
        return -999, out, None
    fresh = sorted(receipts_in(repo) - before)
    return proc.returncode, out, (json.loads(fresh[-1].read_text(encoding="utf-8")) if fresh else None)


def wait_for(pred, timeout: float = 60.0, step: float = 0.1) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(step)
    return bool(pred())


def group_j(lab: Lab, land_py: Path) -> None:
    fast = ("--yield-poll", "0.2")

    # -- J1: a free queue costs nothing, and the receipt says the guard was on ----------------------------------------------
    repo = lab.repo("yield_free")
    lab.slice(repo, "swarm/lane-x/z900", {"src/b.txt": "b1\n"})
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", "--no-ci", *ok_probe())
    c = (rec or {}).get("checks", [{}])[0]
    holds("J1a", "default on, free queue: green, the receipt's yield block names the guard and the queue it watched (this repository's Temp/)",
          lambda: code == 0 and rec["verdict"] == "green" and rec["yield"]["enabled"] is True and same_path(rec["yield"]["temp"], repo / "Temp")
          and rec["yield"]["pauses"] == 0 and rec["yield"]["paused_s"] == 0 and rec["yield"]["max_wait_s"] == 7200.0
          and "[yield] checks are held while" in out)
    holds("J1b", "...and the check says it was never held: pauses 0, paused_s 0, seconds no more than the wall time",
          lambda: c["pauses"] == 0 and c["paused_s"] == 0 and 0 <= c["seconds"] <= c["wall_s"] and "pause_reasons" not in c)

    # -- J2: a lease at the start holds the check; it runs when the lease is gone --------------------------------------------
    repo = lab.repo("yield_lease")
    lab.slice(repo, "swarm/lane-x/z900", {"src/b.txt": "b1\n"})
    stamp = lab.base / "j2_stamp.txt"
    put_lease(repo, os.getpid())
    proc, before = start_land(land_py, repo, "swarm/lane-x/z900", "--no-ci", "--probe", f'{{python}} tools/ops/stamp.py "{stamp}"', *fast)
    time.sleep(6.0)
    ran_early = stamp.exists()
    t_off = time.time()
    drop_lease(repo)
    code, out, rec = finish_land(proc, repo, before)
    c = (rec or {}).get("checks", [{}])[0]
    holds("J2a", "a live lease at the start: the check does not execute one instruction for 6 s, then runs and the slice is green",
          lambda: not ran_early and code == 0 and rec["verdict"] == "green" and c["exit"] == 0 and stamp.exists()
          and float(stamp.read_text()) >= t_off - 0.3)
    holds("J2b", "the receipt says so: one pause of at least 3 s on the check, the lease named, the same totals in the yield block, the run printed it",
          lambda: c["pauses"] == 1 and c["paused_s"] >= 3.0 and any("lease held by gpu-daemon" in r for r in c["pause_reasons"])
          and rec["yield"]["pauses"] == 1 and rec["yield"]["paused_s"] >= 3.0 and "[yield]" in out and "held" in out)
    holds("J2c", "`seconds` is the running time, not the wait: well under the time it was held",
          lambda: c["seconds"] < c["paused_s"] and c["wall_s"] >= c["paused_s"])

    # -- J3: a job in the queue holds it the same way (a lease is not the only marker) ------------------------------------------
    repo = lab.repo("yield_job")
    lab.slice(repo, "swarm/lane-x/z900", {"src/b.txt": "b1\n"})
    stamp = lab.base / "j3_stamp.txt"
    queue_job(repo, "job_a")
    proc, before = start_land(land_py, repo, "swarm/lane-x/z900", "--no-ci", "--probe", f'{{python}} tools/ops/stamp.py "{stamp}"', *fast)
    time.sleep(5.0)
    ran_early = stamp.exists()
    clear_queue(repo)
    code, out, rec = finish_land(proc, repo, before)
    c = (rec or {}).get("checks", [{}])[0]
    holds("J3", "a queued job holds the check as a lease does (nothing ran for 5 s; then green; the job is named)",
          lambda: not ran_early and code == 0 and stamp.exists() and c["pauses"] == 1 and any("job queued: job_a" in r for r in c["pause_reasons"]))

    # -- J4: a hold in the middle of a run does not use up the timeout ----------------------------------------------------------
    repo = lab.repo("yield_clock")
    lab.slice(repo, "swarm/lane-x/z900", {"src/b.txt": "b1\n"})
    span = lab.base / "j4"
    span.mkdir()
    proc, before = start_land(land_py, repo, "swarm/lane-x/z900", "--no-ci", "--probe", f'{{python}} tools/ops/span.py "{span}" 2.5',
                              "--timeout", "4", *fast)
    started = wait_for(lambda: (span / "started").exists(), timeout=60)
    time.sleep(0.4)
    put_lease(repo, os.getpid())
    time.sleep(6.0)                                                 # longer than the whole 4 s budget, all of it spent held
    drop_lease(repo)
    code, out, rec = finish_land(proc, repo, before)
    c = (rec or {}).get("checks", [{}])[0]
    holds("J4a", "held 6 s in the middle of a run against --timeout 4: the check still finishes, exit 0, not timed out (the hold is not running time)",
          lambda: started and code == 0 and c["exit"] == 0 and c["timed_out"] is False and (span / "ended").exists())
    holds("J4b", "wall time over 6 s, held at least 5 s, ran under 4 s",
          lambda: c["wall_s"] > 6.0 and c["paused_s"] >= 5.0 and c["seconds"] < 4.0)

    # -- J5: a check past its running budget is still killed, and the hold is not counted against it ------------------------
    repo = lab.repo("yield_budget")
    base = tips(repo)
    lab.slice(repo, "swarm/lane-x/z900", {"src/b.txt": "b1\n"})
    span = lab.base / "j5"
    span.mkdir()
    proc, before = start_land(land_py, repo, "swarm/lane-x/z900", "--no-ci", "--probe", f'{{python}} tools/ops/span.py "{span}" 40',
                              "--timeout", "3", "--land", *fast)
    started = wait_for(lambda: (span / "started").exists(), timeout=60)
    time.sleep(0.5)
    put_lease(repo, os.getpid())
    time.sleep(4.0)
    t_released = time.monotonic()
    drop_lease(repo)
    code, out, rec = finish_land(proc, repo, before, timeout=60)
    took_after_release = time.monotonic() - t_released
    c = (rec or {}).get("checks", [{}])[0]
    time.sleep(1.0)
    holds("J5a", "a check that runs past --timeout 3 is killed although it was held 4 s of its wall time: timed_out, red, main unmoved",
          lambda: started and code == 1 and c["timed_out"] is True and rec["verdict"] == "red" and tips(repo) == base and c["paused_s"] >= 3.0)
    holds("J5b", "it was given its 3 running seconds, not 3 wall seconds: ran about 3 s (2.5 to 6), and the hold is the rest of the wall time",
          lambda: 2.5 <= c["seconds"] <= 6.0 and c["wall_s"] - c["seconds"] >= 3.0 and took_after_release < 30)
    holds("J5c", "the killed check's process tree is gone (it never reached its `ended` marker) and no worktree is left",
          lambda: not (span / "ended").exists() and only_main_worktree(repo))

    # -- J6: a queue that never clears ends the run as an error, not as a red slice --------------------------------------------
    repo = lab.repo("yield_stuck")
    base = tips(repo)
    lab.slice(repo, "swarm/lane-x/z900", {"src/b.txt": "b1\n"})
    m1, m2 = lab.base / "j6_one.txt", lab.base / "j6_two.txt"
    put_lease(repo, os.getpid())
    t0 = time.monotonic()
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", "--no-ci", "--probe", f'{{python}} tools/ops/stamp.py "{m1}"',
                              "--probe", f'{{python}} tools/ops/stamp.py "{m2}"', "--yield-max-wait", "2", "--land", *fast, timeout=60.0)
    took = time.monotonic() - t0
    drop_lease(repo)
    holds("J6a", "--yield-max-wait 2 against a lease nobody releases: exit 2, verdict error, nothing landed, nothing ran, within seconds",
          lambda: code == 2 and rec["verdict"] == "error" and tips(repo) == base and not m1.exists() and not m2.exists() and took < 60)
    holds("J6b", "the first check is marked yield_expired (exit 124, held about 2 s) and the second was not run at all",
          lambda: len(rec["checks"]) == 1 and rec["checks"][0].get("yield_expired") is True and rec["checks"][0]["exit"] == 124
          and rec["checks"][0]["paused_s"] >= 1.5)
    holds("J6c", "the verdict says what happened and what to do: names the check and --yield-max-wait, says nothing was verified, run it again; no worktree left",
          lambda: "probe-1" in rec["reason"] and "--yield-max-wait" in rec["reason"] and "nothing was verified" in rec["reason"]
          and "run it again" in rec["reason"] and only_main_worktree(repo))

    # -- J7: --no-yield, --yield-temp, a stale lease ---------------------------------------------------------------------------
    repo = lab.repo("yield_optout")
    lab.slice(repo, "swarm/lane-x/z900", {"src/b.txt": "b1\n"})
    stamp = lab.base / "j7_stamp.txt"
    put_lease(repo, os.getpid())
    t0 = time.monotonic()
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", "--no-ci", "--probe", f'{{python}} tools/ops/stamp.py "{stamp}"', "--no-yield",
                              timeout=60.0)
    took = time.monotonic() - t0
    c = (rec or {}).get("checks", [{}])[0]
    holds("J7a", "--no-yield beside a live lease: the check runs at once, the receipt says enabled False, and the check carries no pause keys",
          lambda: code == 0 and stamp.exists() and took < 30 and rec["yield"] == {"enabled": False} and "pauses" not in c and "paused_s" not in c)
    stamp.unlink()
    elsewhere = lab.base / "j7_other_queue"
    elsewhere.mkdir()
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", "--no-ci", "--probe", f'{{python}} tools/ops/stamp.py "{stamp}"',
                              "--yield-temp", str(elsewhere), timeout=60.0)
    holds("J7b", "--yield-temp names the queue to watch: the lease in the repository's Temp/ is not looked at, the check is not held",
          lambda: code == 0 and stamp.exists() and same_path(rec["yield"]["temp"], elsewhere) and rec["checks"][0]["pauses"] == 0)
    drop_lease(repo)
    stamp.unlink()
    put_lease(repo, dead_pid())
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", "--no-ci", "--probe", f'{{python}} tools/ops/stamp.py "{stamp}"', timeout=60.0)
    holds("J7c", "a stale lease (its holder is gone) is not a job: nothing was held",
          lambda: code == 0 and stamp.exists() and rec["checks"][0]["pauses"] == 0 and rec["yield"]["pauses"] == 0)
    drop_lease(repo)

    # -- J8: without psutil the runner refuses; it does not run unguarded ------------------------------------------------------
    repo = lab.repo("yield_no_psutil")
    base = tips(repo)
    lab.slice(repo, "swarm/lane-x/z900", {"src/b.txt": "b1\n"})
    stub = lab.base / "stub_no_psutil"
    stub.mkdir(exist_ok=True)
    (stub / "psutil.py").write_text("raise ImportError('blocked by the probe')\n", encoding="utf-8")
    env = dict(os.environ, PYTHONPATH=str(stub))
    stamp = lab.base / "j8_stamp.txt"
    proc, before = start_land(land_py, repo, "swarm/lane-x/z900", "--no-ci", "--probe", f'{{python}} tools/ops/stamp.py "{stamp}"', "--land", env=env)
    code, out, rec = finish_land(proc, repo, before)
    holds("J8a", "psutil not importable: exit 2 before anything is cut, the message names psutil and --no-yield, the check did not run, main unmoved",
          lambda: code == 2 and rec is None and "psutil" in out and "--no-yield" in out and not stamp.exists()
          and only_main_worktree(repo) and tips(repo) == base)
    proc, before = start_land(land_py, repo, "swarm/lane-x/z900", "--no-ci", "--probe", f'{{python}} tools/ops/stamp.py "{stamp}"', "--no-yield", env=env)
    code, out, rec = finish_land(proc, repo, before)
    holds("J8b", "...and with --no-yield the same interpreter runs the checks (the guard is the only thing that needs psutil), the receipt says enabled False",
          lambda: code == 0 and stamp.exists() and rec["yield"] == {"enabled": False})


# ------------------------------------------------------------------------------------------------- K: the worktree and the interpreter
def same_path(a, b) -> bool:
    return os.path.normcase(os.path.abspath(str(a))) == os.path.normcase(os.path.abspath(str(b)))


def printed(tail: str, key: str) -> str:
    """The value of a `key=value` line a check printed."""
    return next((ln.split("=", 1)[1] for ln in tail.splitlines() if ln.startswith(key + "=")), "")


def package_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def interpreter_says(py: Path) -> dict:
    """What an interpreter says of itself, asked of that interpreter directly (not through land.py)."""
    code = ("import json, sys\nfrom importlib import metadata\n"
            "def v(n):\n    try:\n        return metadata.version(n)\n    except Exception:\n        return None\n"
            "print(json.dumps({'version': sys.version.split()[0], 'packages': {n: v(n) for n in ('numpy', 'protobuf', 'fastapi')}}))\n")
    proc = subprocess.run([str(py), "-c", code], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)
    return json.loads(proc.stdout.strip().splitlines()[-1])


def group_k(lab: Lab, land_py: Path) -> None:
    # -- the worktree has a Temp/ ---------------------------------------------------------------------------------------
    repo = lab.repo("worktree_temp")
    lab.slice(repo, "swarm/lane-x/z900", {"src/b.txt": "b1\n"})
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", "--no-ci", "--probe", "{python} tools/ops/needs_temp.py")
    holds("K1a", "a check that writes Temp/... runs: the worktree has an empty Temp/ (a fresh checkout has none, it is gitignored)",
          lambda: code == 0 and rec["verdict"] == "green" and rec["checks"][0]["exit"] == 0
          and "temp_dir True" in tail_text(rec["checks"][0]) and rec.get("worktree_temp_made") is True)
    holds("K1b", "what it wrote stayed in the worktree's own Temp/ (the shared Temp/ was not linked in) and the worktree is gone",
          lambda: not (repo / "Temp" / "dispatch_routes.json").exists() and only_main_worktree(repo))

    # -- {python} is --python PATH, and the receipt names the interpreter ---------------------------------------------------
    venv = lab.base / "venv_k"
    made = subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(venv)], capture_output=True, text=True, timeout=240)
    venv_py = venv / ("Scripts" if os.name == "nt" else "bin") / ("python.exe" if os.name == "nt" else "python")
    holds("K2-setup", "a second interpreter exists to name (a venv of this one, no packages)",
          lambda: made.returncode == 0 and venv_py.is_file())
    repo = lab.repo("python_flag")
    base = tips(repo)
    lab.slice(repo, "swarm/lane-x/z900", {"src/b.txt": "b1\n"})
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", "--no-ci", "--probe", "{python} tools/ops/which_python.py",
                              "--python", str(venv_py))
    holds("K2a", "--python PATH is what {python} expands to: the check ran under that interpreter (its sys.prefix is the venv, not the runner's)",
          lambda: code == 0 and same_path(printed(tail_text(rec["checks"][0]), "prefix"), venv)
          and not same_path(printed(tail_text(rec["checks"][0]), "prefix"), sys.prefix))
    named = rec

    def k2b() -> bool:
        says = interpreter_says(venv_py)
        return (named["python"]["source"] == "--python" and same_path(named["python"]["path"], venv_py)
                and named["python"]["version"] == says["version"] and named["python"]["packages"] == says["packages"])
    holds("K2b", "the receipt names it: path, source '--python', its version and its packages as that interpreter itself says them", k2b)
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", "--no-ci", "--probe", "{python} tools/ops/which_python.py")
    holds("K2c", "without --python the receipt names the interpreter that ran the runner (source 'runner'), with the packages its metadata says",
          lambda: code == 0 and rec["python"]["source"] == "runner" and same_path(rec["python"]["path"], sys.executable)
          and rec["python"]["version"] == platform.python_version()
          and rec["python"]["packages"] == {n: package_version(n) for n in ("numpy", "protobuf", "fastapi")}
          and same_path(printed(tail_text(rec["checks"][0]), "interpreter"), sys.executable))
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", "--no-ci", "--probe", "{python} tools/ops/which_python.py",
                              "--python", str(repo / "no_such_python.exe"))
    holds("K2d", "--python at a file that is not there is an error (exit 2) before anything is cut: no receipt, no worktree, main unmoved",
          lambda: code == 2 and rec is None and "no such file" in out and only_main_worktree(repo) and tips(repo) == base)
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", "--no-ci", "--probe", "{python} tools/ops/which_python.py",
                              "--python", str(repo / "README.md"))
    holds("K2e", "--python at a file that does not run (a text file) is an error too, said as such",
          lambda: code == 2 and rec is None and "did not run" in out and only_main_worktree(repo) and tips(repo) == base)

    # -- a check that dies on the interpreter says so ------------------------------------------------------------------------
    repo = lab.repo("interpreter_failure")
    lab.slice(repo, "swarm/lane-x/z900", {"src/b.txt": "b1\n"})
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", "--no-ci", "--probe", "{python} tools/ops/imports_missing.py",
                              "--probe", "{python} tools/ops/module_lacks_attribute.py", "--probe", "{python} tools/ops/fail.py")
    checks = rec["checks"] if rec else []
    holds("K3a", "a check that dies on a module that is not installed carries that line (interpreter_failure)",
          lambda: code == 1 and checks[0].get("interpreter_failure", "").startswith("ModuleNotFoundError")
          and "zz_module_that_is_not_installed" in checks[0]["interpreter_failure"])
    holds("K3b", "so does one that calls what a module lacks (the protobuf 3.20 case: AttributeError: module ... has no attribute ...)",
          lambda: checks[1].get("interpreter_failure", "").startswith("AttributeError: module 'json' has no attribute"))
    holds("K3c", "a plain failure carries no such line", lambda: checks[2]["exit"] == 1 and "interpreter_failure" not in checks[2])
    holds("K3d", "the verdict line names the check, the line and the interpreter, and points at --python",
          lambda: rec["verdict"] == "red" and "died on" in rec["reason"] and "probe-1" in rec["reason"]
          and checks[0]["interpreter_failure"] in rec["reason"] and rec["python"]["path"] in rec["reason"] and "--python" in rec["reason"])
    holds("K3e", "the run prints it as it happens (a [hint] line for the check that died on the interpreter, none for the plain failure)",
          lambda: "[hint] probe-1 died on" in out and "[hint] probe-2 died on" in out and "[hint] probe-3" not in out)
    repo = lab.repo("plain_red")
    lab.slice(repo, "swarm/lane-x/z900", {"src/b.txt": "b1\n"})
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", "--no-ci", "--probe", "{python} tools/ops/fail.py")
    holds("K3f", "a red check that is not an interpreter failure gets no interpreter sentence in the verdict and no hint",
          lambda: code == 1 and "died on" not in rec["reason"] and "--python" not in rec["reason"] and "[hint]" not in out)

    # -- native_rebuild_due follows the compiled inputs -----------------------------------------------------------------------
    repo = lab.repo("native_source")
    lab.slice(repo, "swarm/lane-x/z900", {"native/x.cpp": "x1\n", "native/tools/helper.ps1": "# helper\n"})
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", *ok_probe(), "--land")
    holds("K4a", "a native source says a rebuild is due, and the verdict names that compiled input and not the script beside it",
          lambda: code == 0 and rec["verdict"] == "landed" and rec["flags"]["native_rebuild_due"] is True
          and rec["compiled_inputs_changed"] == ["native/x.cpp"] and "compiled inputs changed (native/x.cpp)" in rec["reason"]
          and "helper.ps1" not in rec["reason"] and "rebuild" in rec["reason"])
    repo = lab.repo("native_not_compiled")
    lab.slice(repo, "swarm/lane-x/z900", {"native/tools/helper.ps1": "# h\n", "native/manifests/m.json": "{}\n", "native/tests/t.cpp": "t\n",
                                          "native/tools/host_tool.cpp": "h\n", "native/README.md": "r\n"})
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", *ok_probe(), "--land")
    holds("K4b", "a script, a manifest, a test, a host-side tool and a note under native/ are not compiled inputs: native touched, "
                 "rebuild not due, none named, no rebuild sentence in the verdict",
          lambda: code == 0 and rec["flags"]["touches_native"] is True and rec["flags"]["native_rebuild_due"] is False
          and rec["compiled_inputs_changed"] == [] and "rebuild" not in rec["reason"])
    repo = lab.repo("kernel_source")
    lab.slice(repo, "swarm/lane-x/z900", {"backend/app/kernels/src/k.hip": "k\n"})
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", *ok_probe(), "--land")
    holds("K4c", "a kernel source outside native/ is one (the plugin set is built from backend/app/kernels/src)",
          lambda: code == 0 and rec["flags"]["touches_native"] is False and rec["flags"]["native_rebuild_due"] is True
          and rec["compiled_inputs_changed"] == ["backend/app/kernels/src/k.hip"] and "rebuild" in rec["reason"])

    # -- the shared node_modules ----------------------------------------------------------------------------------------------
    repo = lab.repo("node_modules_default")
    write(repo, "frontend/node_modules/marker.txt", "shared")                     # ignored by .gitignore, like the real one
    lab.slice(repo, "swarm/lane-x/z900", {"src/b.txt": "b1\n"})
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", "--probe", "{python} tools/ops/sees_node_modules.py")
    holds("K5a", "the shared node_modules is linked in for a slice that touches nothing under frontend/ and every check sees it "
                 "(CI's frontend stage is still skipped), and the shared copy is intact afterwards",
          lambda: code == 0 and rec.get("node_modules_linked") is True and rec.get("ci_stage_1_skipped") is True
          and "node_modules=True" in tail_text(rec["checks"][0]) and "probe sees node_modules=True" in tail_text(rec["checks"][1])
          and (repo / "frontend" / "node_modules" / "marker.txt").read_text() == "shared")
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z900", "--probe", "{python} tools/ops/sees_node_modules.py",
                              "--no-link-node-modules")
    holds("K5b", "--no-link-node-modules restores the old rule: this slice gets no link",
          lambda: code == 0 and not rec.get("node_modules_linked") and "probe sees node_modules=False" in tail_text(rec["checks"][1]))
    lab.slice(repo, "swarm/lane-x/z901", {"frontend/f.ts": "f1\n"})
    code, out, rec = run_land(land_py, repo, "swarm/lane-x/z901", "--probe", "{python} tools/ops/sees_node_modules.py",
                              "--no-link-node-modules", ticket="Z-901")
    holds("K5c", "...but a slice that touches frontend/ is linked either way (CI's frontend stage needs it)",
          lambda: code == 0 and rec.get("node_modules_linked") is True and "probe sees node_modules=True" in tail_text(rec["checks"][1]))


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
    for tag, fn in (("A", group_a), ("B", group_b), ("C", group_c), ("D", group_d), ("E", group_e), ("F", group_f),
                    ("G", group_g), ("H", group_h), ("I", group_i), ("J", group_j), ("K", group_k),
                    ("L", group_l), ("M", group_m)):
        if only and tag not in only:
            continue
        try:
            fn(lab, LAND_PY)
        except Exception as exc:                                  # noqa: BLE001
            check(f"{tag}-setup", f"group {tag} ran to the end", False, f"{type(exc).__name__}: {exc}")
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

"""Z-618: two concurrent posters must both land exactly once; run against main's pre-lock poster, it must go red.

What it does:
  1. builds a scratch git repo (Temp/z618_poster_probe/roundN, N rounds), seeds MAILBOX.md, sets a local identity,
     and copies the poster UNDER TEST (this probe's worktree's tools/ops/post_letter.py by default, or --poster PATH)
     into scratch/tools/ops/post_letter.py so its ROOT resolves to the scratch repo;
  2. launches TWO posts at the same instant (subprocess.Popen, not sequential), distinct subjects, round named;
  3. round is GREEN only if both exits were 0, both letter headers appear in the mailbox EXACTLY once, and the
     scratch carries exactly two commits;
  4. prints its verdict; exit 0 all green, exit 1 any round red.

Against main's poster (before Z-618) the commit race loses one poster's letter: whoever commits second builds
their blob from a HEAD that their own read predates, so the first letter vanishes from the new file version.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRATCH = ROOT / "Temp" / "z618_poster_probe"
DEFAULT_POSTER = ROOT / "tools" / "ops" / "post_letter.py"


def _git(*args: str, cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(cwd), *args], capture_output=True)


def run_round(poster_src: Path, root: Path, idx: int) -> tuple[bool, str]:
    scratch = root / f"round{idx}"
    scratch.mkdir(parents=True)
    mailbox = scratch / "MAILBOX.md"
    mailbox.write_text("# Mailbox (probe scratch)\n", encoding="utf-8")
    done = _git("init", "-q", cwd=scratch)
    done = _git("config", "user.name", f"probe round {idx}", cwd=scratch)
    done = _git("config", "user.email", "probe@example.invalid", cwd=scratch)
    done = _git("add", "MAILBOX.md", cwd=scratch)
    done = _git("commit", "-q", "-m", "scratch seed", cwd=scratch)
    if done.returncode != 0:
        return False, f"scratch repo failed to seed: {(done.stderr or done.stdout).decode('utf-8', 'replace').strip()[:200]}"
    ops = scratch / "tools" / "ops"
    ops.mkdir(parents=True)
    (ops / "post_letter.py").write_bytes(poster_src.read_bytes())

    results: list[tuple[str, int, str, str]] = []
    procs = []
    for lane in ("AAA", "BBB"):
        body = scratch / f"body_{lane}.md"
        body.write_text(f"letter {lane} body, round {idx}: lands once or the probe is red.\n", encoding="utf-8")
        procs.append((lane, subprocess.Popen(
            [sys.executable, str(ops / "post_letter.py"),
             "--from", f"Probe lane {lane}", "--to", "Probe Board",
             "--subject", f"ROUND {idx} POSTER-{lane}", "--body", str(body)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE)))

    for lane, proc in procs:
        out, err = proc.communicate()
        results.append((lane, proc.returncode, out.decode("utf-8", "replace"), err.decode("utf-8", "replace")))

    content = mailbox.read_text(encoding="utf-8")
    lost: list[str] = []
    for lane, rc, out, err in results:
        header = f"### [Probe lane {lane} -> Probe Board] ROUND {idx} POSTER-{lane}"
        hits = content.count(header)
        if rc != 0:
            lost.append(f"poster {lane} exited {rc}: {(err or out).strip()[:160]}")
        elif hits != 1:
            lost.append(f"poster {lane}'s letter landed {hits} times (2 posters, its own letter must be in the box exactly once)")
    commits = _git("log", "--pretty=%s", "-n", "4", cwd=scratch).stdout.decode("utf-8", "replace").splitlines()
    body_commits = [c for c in commits if c.startswith("mailbox: Probe lane ")]
    if len(body_commits) != 2:
        lost.append(f"expected 2 letter commits, git log shows {len(body_commits)}: {body_commits}")
    if not lost:
        return True, f"round {idx}: both letters landed exactly once, 2 commits ({', '.join(body_commits[:2])})"
    return False, f"round {idx}: " + "; ".join(lost)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--poster", type=Path, default=DEFAULT_POSTER, help="the post_letter.py under test")
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--root", type=Path, default=SCRATCH, help="scratch parent; wiped per run")
    args = ap.parse_args()

    poster_src = args.poster.resolve()
    if not poster_src.exists():
        print(f"red: poster under test not found: {poster_src}", file=sys.stderr)
        return 1
    if args.root.exists():
        subprocess.run(["cmd", "/c", "rmdir", "/s", "/q", str(args.root)], capture_output=True)
    args.root.mkdir(parents=True)
    display = sys.executable
    print(f"poster under test: {poster_src}\nrounds: {args.rounds}, scratch: {args.root}, python: {display}", file=sys.stderr)
    rounds_green = 0
    for i in range(args.rounds):
        ok, detail = run_round(poster_src, args.root, i)
        print(f"[{'PASS' if ok else 'FAIL'}] {detail}", file=sys.stderr)
        rounds_green += 1 if ok else 0
    verdict = rounds_green == args.rounds
    print(f"probe_poster_lock: {rounds_green} green of {args.rounds} rounds - {'GREEN:' if verdict else 'RED:'} "
          + ("two concurrent posters both land exactly once" if verdict
             else "concurrent posting lost or duplicated a letter; the race is live"))
    return 0 if verdict else 1


if __name__ == "__main__":
    sys.exit(main())

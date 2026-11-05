"""Z-618b probe: the poster's pre-commit HEAD re-check and its write shield (what Z-618 added on top of Z-564).

Runs the poster UNDER TEST (tools/ops/post_letter.py beside this file, or --poster PATH) as a module against a scratch git
repository under Temp/z618b_recheck/, never the real mailbox. CPU only.

  R1  control: nothing moves, one post -> exit 0, the letter once in HEAD, nothing staged
  R2  another writer moves HEAD:MAILBOX.md between the blob read and the commit (a commit made with plumbing, so the working
      tree is untouched) -> exit 5; nothing of ours was committed; the foreign letter is in HEAD once; the index holds nothing;
      the working tree is as it was before the post; and posting again lands the letter once with the foreign one kept
  R3  a transient OSError on the mailbox write (two failures) -> the shield retries and the post lands once, exit 0
  R4  the mailbox write fails for good -> exit 3 (nothing committed, nothing staged) and the file's bytes are parked in
      Temp/mailbox_rescue_*.md, byte for byte
"""
from __future__ import annotations

import argparse
import importlib.util
import io
import shutil
import stat
import subprocess
import sys
import contextlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
SCRATCH = ROOT / "Temp" / "z618b_recheck"

results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, bool(ok), detail))
    print(("PASS " if ok else "FAIL ") + name + (" | " + detail if detail else ""), flush=True)


def git(cwd: Path, *args: str, stdin: bytes | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, input=stdin)


def _rm(func, path, _exc):
    try:
        Path(path).chmod(stat.S_IWRITE)
        func(path)
    except OSError:
        pass


def fresh_repo(tag: str) -> Path:
    repo = SCRATCH / tag
    if repo.exists():
        shutil.rmtree(repo, onerror=_rm)
    repo.mkdir(parents=True)
    git(repo, "init", "-q")
    git(repo, "config", "user.name", "probe")
    git(repo, "config", "user.email", "probe@example.invalid")
    git(repo, "config", "core.autocrlf", "false")
    (repo / "MAILBOX.md").write_bytes(b"# Mailbox (probe scratch)\n")
    git(repo, "add", "MAILBOX.md")
    git(repo, "commit", "-q", "-m", "seed")
    return repo


def load(poster: Path, repo: Path):
    spec = importlib.util.spec_from_file_location("poster_under_test", poster)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.ROOT = repo
    mod.MAILBOX = repo / "MAILBOX.md"
    mod.time.sleep = lambda _s: None          # the backoff is judged by its tries, not by waiting
    return mod


def post(mod, repo: Path, tag: str) -> tuple[int, str]:
    body = repo / f"body_{tag}.md"
    body.write_text(f"letter {tag}\n", encoding="utf-8")
    saved = sys.argv
    sys.argv = ["post_letter.py", "--from", "Probe", "--to", "Board", "--subject", f"LETTER {tag}", "--body", str(body)]
    err = io.StringIO()
    try:
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            rc = mod.main()
    finally:
        sys.argv = saved
    return rc, err.getvalue()


def head_mailbox(repo: Path) -> bytes:
    return git(repo, "show", "HEAD:MAILBOX.md").stdout


def staged(repo: Path) -> list[str]:
    return [p for p in git(repo, "diff", "--cached", "--name-only").stdout.decode().splitlines() if p.strip()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--poster", type=Path, default=HERE / "post_letter.py")
    args = ap.parse_args()
    SCRATCH.mkdir(parents=True, exist_ok=True)

    # R1 control
    repo = fresh_repo("r1")
    mod = load(args.poster, repo)
    rc, err = post(mod, repo, "A")
    check("R1 control: one post lands once, exit 0, nothing staged",
          rc == 0 and head_mailbox(repo).count(b"] LETTER A") == 1 and not staged(repo), f"rc={rc} {err.strip()[:100]}")

    # R2 another writer moves HEAD between the blob read and the commit
    repo = fresh_repo("r2")
    mod = load(args.poster, repo)
    before_tree = (repo / "MAILBOX.md").read_bytes()
    real_run = subprocess.run
    moved = {"done": False}

    def moving_run(cmd, *a, **k):
        res = real_run(cmd, *a, **k)
        if (not moved["done"] and isinstance(cmd, list) and "update-index" in cmd and res.returncode == 0):
            moved["done"] = True
            head = real_run(["git", "-C", str(repo), "show", "HEAD:MAILBOX.md"], capture_output=True).stdout
            new = head.rstrip(b"\n") + b"\n\n---\n\n### [Other -> Board] FOREIGN LETTER (2026-11-05 00:00)\n\nbody\n"
            blob = real_run(["git", "-C", str(repo), "hash-object", "-w", "--stdin"], input=new, capture_output=True).stdout.decode().strip()
            tree_src = real_run(["git", "-C", str(repo), "ls-tree", "HEAD"], capture_output=True).stdout.decode()
            tree_in = tree_src.replace(
                real_run(["git", "-C", str(repo), "rev-parse", "HEAD:MAILBOX.md"], capture_output=True).stdout.decode().strip(), blob)
            tree = real_run(["git", "-C", str(repo), "mktree"], input=tree_in.encode(), capture_output=True).stdout.decode().strip()
            parent = real_run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True).stdout.decode().strip()
            commit = real_run(["git", "-C", str(repo), "commit-tree", tree, "-p", parent, "-m", "foreign"], capture_output=True).stdout.decode().strip()
            real_run(["git", "-C", str(repo), "update-ref", "HEAD", commit], capture_output=True)
        return res

    mod.subprocess.run = moving_run
    try:
        rc, err = post(mod, repo, "B")
    finally:
        mod.subprocess.run = real_run
    h = head_mailbox(repo)
    reflog = git(repo, "reflog", "--format=%gs").stdout.decode("utf-8", "replace")
    check("R2a HEAD moved before the commit: exit 5, nothing of ours committed, the foreign letter kept once",
          moved["done"] and rc == 5 and h.count(b"] LETTER B") == 0 and h.count(b"FOREIGN LETTER") == 1, f"rc={rc} {err.strip()[:120]}")
    # the re-check refuses BEFORE a commit exists: Z-564's undo (commit, then reset --soft) would leave `commit: mailbox:` and a
    # `reset:` in the reflog, and for a moment a commit that a reader could see
    check("R2a2 ... refused before any commit was made (no commit and no reset of ours in the reflog)",
          "mailbox: Probe" not in reflog and "reset" not in reflog, reflog.strip().replace("\n", " | ")[:140])
    check("R2b ... the index holds nothing and the working tree equals what HEAD now holds (not the stale bytes)",
          not staged(repo) and (repo / "MAILBOX.md").read_bytes() == head_mailbox(repo)
          and (repo / "MAILBOX.md").read_bytes() != before_tree, f"staged={staged(repo)}")
    rc2, err2 = post(mod, repo, "B")
    h = head_mailbox(repo)
    check("R2c ... posting again lands the letter once and keeps the foreign one",
          rc2 == 0 and h.count(b"] LETTER B") == 1 and h.count(b"FOREIGN LETTER") == 1, f"rc={rc2} {err2.strip()[:100]}")

    # R3 transient write errors
    repo = fresh_repo("r3")
    mod = load(args.poster, repo)
    real_write = Path.write_bytes
    fails = {"n": 0}

    def flaky(self, data):
        if self.name == "MAILBOX.md" and fails["n"] < 2:
            fails["n"] += 1
            raise OSError(22, "Invalid argument (simulated)")
        return real_write(self, data)

    Path.write_bytes = flaky
    try:
        rc, err = post(mod, repo, "C")
    finally:
        Path.write_bytes = real_write
    check("R3 two transient write errors are retried: exit 0, the letter once",
          rc == 0 and fails["n"] == 2 and head_mailbox(repo).count(b"] LETTER C") == 1, f"rc={rc} fails={fails['n']} {err.strip()[:100]}")

    # R4 the write fails for good
    repo = fresh_repo("r4")
    mod = load(args.poster, repo)
    original = (repo / "MAILBOX.md").read_bytes()

    def broken(self, data):
        if self.name == "MAILBOX.md":
            raise OSError(22, "Invalid argument (simulated, permanent)")
        return real_write(self, data)

    Path.write_bytes = broken
    try:
        rc, err = post(mod, repo, "D")
    finally:
        Path.write_bytes = real_write
    rescues = sorted((repo / "Temp").glob("mailbox_rescue_*.md")) if (repo / "Temp").exists() else []
    check("R4 a write that fails for good: exit 3, nothing committed or staged, the bytes parked under Temp/",
          rc == 3 and head_mailbox(repo) == original and not staged(repo) and rescues and rescues[0].read_bytes() == original,
          f"rc={rc} rescues={[r.name for r in rescues]} {err.strip()[:100]}")

    fails_ = [r for r in results if not r[1]]
    print(f"probe_poster_recheck: {len(results) - len(fails_)} passed, {len(fails_)} failed - {'GREEN' if not fails_ else 'RED'}")
    return 1 if fails_ else 0


if __name__ == "__main__":
    sys.exit(main())

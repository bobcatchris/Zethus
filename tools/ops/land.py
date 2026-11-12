#!/usr/bin/env python
"""The merge hand's runner (Z-204, Swarm Protocol v2): verify a lane branch in a clean tree, then land it.

    python tools/ops/land.py swarm/native-kernels/z179-device-parity --ticket Z-179 --lane native-kernels \\
        --probe "{python} tools/ops/probe_x.py" [--probe ...] [--land]

What it does, in order, and why each step exists:

1. Resolves the branch and `main`. A branch whose tip already is `main`, or that does not exist, is an error (exit 2).
2. The branch has to descend from `main`. If it does not, the answer is `needs-rebase` (exit 3) with the number of
   commits each side is away, and the paths both sides touched since they diverged. The runner never resolves a
   content conflict for an author; the author rebases in their own worktree and offers the new head.
   One exception, because it is the common case and a loop nobody can win: when `main` moved only through paths the
   slice does not touch, the runner replays the slice on the new tip itself, in a throwaway worktree, and verifies and
   lands THAT head. Every letter committed on `main` moves the tip, so an offer that names its own letter's sha was
   stale by construction; and a peer's tool commit moves it through code (three offers in nine minutes, 06:46 to 06:55).
   The replay is allowed only when the slice has no merge commit, none of the paths `main` gained is a path of the
   slice, and the replayed head differs from the offered one in nothing but the paths `main` brought. The checks judge
   THE REPLAYED HEAD, so they describe the merge and not the offer (Z-229; Argon msg-046: code replay is the default
   rule). The receipt records the offered head, the new one, the paths that differ (`replays`) and, among them, the code
   (`code_paths_replayed_over`). A path both sides touched stays `needs-rebase`: the runner never resolves a content
   conflict. `--no-replay-code` restores the rule that only documentation (`BOARD.md`, `MAILBOX.md`, `docs/`) is replayed;
   `--no-auto-rebase` (alias `--no-replay`, the author's opt-out) turns every replay off.
3. Policy: a lane slice does not edit the board or the protocol docs (Swarm Protocol v2: table edits and protocol docs
   belong to the coordinator and the gatekeeper). Such a slice is `refused` (exit 4). Mailbox letters are open append
   and only produce a note. The slice's own commits are judged the same way (Z-244): every path a commit changes is
   named by its message - as the path, its file name, or a directory prefix of it (`MAILBOX.md`/`BOARD.md` by their
   file names or the fleet's `MAILBOX`/`BOARD` stems); a commit over eight paths is judged by its directories. An
   unnamed path refuses the landing (exit 4) naming the commit, the paths and what would pass; `--allow-unnamed PATH`
   (repeatable) is the one way past, and the receipt records it (`naming`). A replay's commits are not judged: the
   offered ones are, once, before any check is cut.
4. A detached worktree is cut at the exact head under `Temp/worktrees/_land/`, so the checks judge the commit and not
   whatever the shared checkout happens to hold. A fresh checkout has no `Temp/` (it is gitignored) and a probe that
   writes `Temp/<something>` died on it, none of it the slice's fault, so the runner makes the empty directory
   (`worktree_temp_made`; nothing else of the shared `Temp/` is copied in: a build or a stamp that is not in the commit
   is not there). The shared checkout's `frontend/node_modules` is linked in (an install artifact, not source; the node
   probes and the UI probes need it whatever the slice touches), and removed again by unlinking, never by recursing into
   it; `--no-link-node-modules` restores the old rule that only a slice touching `frontend/` gets it (Z-233).
5. CI (`tools/ops/ci_check.py` of that tree; `--skip-frontend` only when the slice touches nothing under `frontend/`
   and that tree's `ci_check.py` knows the flag; the flag skips stage 1, the build, and nothing else: stage 6 always runs, Z-660)
   and every `--probe` command run with that worktree as the working
   directory. Commands run without a shell, so `{python}` expands to the interpreter and a timeout kills the whole
   process tree. The interpreter is `--python PATH` when given, else the one that started the runner, and the receipt
   names it (`python`: path, version, numpy/protobuf/fastapi, and where it came from): the probes are written against
   the project's interpreter, and one started under another (protobuf 3.20 and no numpy) died on `GetMessageClass`
   (Z-233). A check that dies on a missing module, an ImportError or a module without the attribute it calls says so in
   the verdict line, with the interpreter named, so the first reading is the interpreter and not the slice. Host and CPU
   only: device-bound checks belong to the GPU job daemon, not to a landing.
   Every check also runs held back while the GPU queue is busy (Z-228, `gpu_yield.py`): a live lease in `Temp/gpu.lock` or a job
   in `Temp/gpu_jobs/pending/` of the repository's shared checkout freezes the check's whole process tree until both are gone,
   because a measured GPU run is void for level claims when anything else works on the host inside its window (Argon msg-046).
   `--timeout` counts the seconds a check ran, not the seconds it was held. Each check records `pauses` and `paused_s` (and
   `pause_reasons` when it was held), the receipt's `yield` block the totals. `--yield-max-wait SECONDS` (default 7200) bounds
   how long one check may be held in all: past it the check is stopped, the rest are not run and the verdict is `error` (exit 2),
   because nothing was verified; run it again when the lease is released.    `--no-yield` runs unguarded (the receipt says
   `enabled: false`); without psutil the runner refuses (exit 2) and names `--no-yield`, it never goes unguarded silently.
   R4 (Argon msg-122) is a standing refusal of the merge hand, judged at the offer, before any check is cut: a gate
   or probe whose fixture is a hand-typed payload where a producing function exists does not land - the fixture must
   call the function that produces the payload, because a gate that tests a dict nobody produces can pass every
   check against a field that was never wired (the soak's door check read a non-empty dict whose `connected` was a
   constant, and could therefore never say no). The refusal names the fixture and the function; green checks do
   not waive it.
   R6 (Argon msg-124): a slice that moves a memory default (a cap, a budget, a profile figure) names in its offer
   the receipt that read the new value on the hardware it governs. A default that has not been read does not land:
   the 15,273 MB resident-bank default landed ahead of its own A/B gate and was reverted the same day (`f9ec188`)
   when the first judged session at the raised figure showed the model's footprint over the OS budget. The owner's
   approval of a figure is approval to raise it once it qualifies, not a substitute for the reading.
6. With `--land`: `main` has not moved since step 1 (or has moved only through documentation, in which case the head
   is replayed once more on the new tip, the same rule as step 2; a move through code that touches none of the slice's
   paths is replayed too, and then the checks run AGAIN on the replayed head, a new round, at most `--max-rounds` rounds in
   all, because the checks of the last round no longer describe the merge), the shared checkout is on `main`, and it carries
   no uncommitted change to a file the slice touches, then `git merge --ff-only <head>`. The landed commit is the
   author's own head, so the sha the author offered is the sha on `main`, unless step 2 or 6 replayed it: then the
   receipt names both, and the author runs `git rebase main` in their lane (git drops the commits already applied).
   Right before that merge, a shared-checkout copy of a file the slice touches whose bytes are the slice's own is
   put back itself (Z-245): backed up under `Temp/land_restore_backups/`, restored to `HEAD` (an untracked copy is
   removed), and recorded in `restored_identical` with both hashes; a copy whose bytes differ still refuses (exit 4)
   and names the file, at the policy step and again at the merge.
7. A receipt, `outputs/receipts/<stamp>_land_<ticket>_<head7>.json` (schema `zethus.land/1`; never overwritten, a second
   run inside the same second gets `_2`): both tips, the file list, the interpreter (`python`)
   and the flags the daemon needs (`native_rebuild_due`: a path a rebuild of the core and its plugins reads changed, the
   rule of `core_freshness.COMPILED_INPUTS`, Z-230, with the paths in `compiled_inputs_changed`; a tool, a manifest or a
   stamp under `native/` is not one), every command's exit, seconds and output tail, the verdict.

Exit codes: 0 landed (or green when `--land` was not given), 1 red, 2 error, 3 needs-rebase, 4 refused.
Nothing here edits BOARD.md or MAILBOX.md; the row update is the gatekeeper's commit right after the merge.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import stat
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

SCHEMA = "zethus.land/1"
DEFAULT_REPO = Path(__file__).resolve().parent.parent.parent
TAIL_LINES = 25
# What a red check's own words for a failure look like: ci_check's per-stage `[FAIL] <probe>: ...`, its `[VERDICT: RED]`, and a
# python/pytest failure line. Lifted out of the full output into the tail so a trimmed receipt still names the stage (Z-834 follow-up).
FAILURE_LINE = re.compile(r"\[FAIL\b|\bVERDICT: RED\b|^\s*FAILED\b|^\s*AssertionError\b|\bError:\s")
# What a check's interpreter is judged by in the receipt (Z-233): the three packages whose absence or age has failed a landing.
# Read from the installed metadata, so naming them imports nothing (no torch, no numpy).
INTERPRETER_PACKAGES = ("numpy", "protobuf", "fastapi")
# The last line of a traceback that says the interpreter, not the slice, is what failed: a module that is not there, a name that is
# not in it, or a module without the attribute the check calls (protobuf 3.20 has no message_factory.GetMessageClass).
INTERPRETER_FAILURE = re.compile(r"^(?:ModuleNotFoundError|ImportError): .+|^AttributeError: module '.+' has no attribute .+")
GATEKEEPER_LANES = {"qa", "lead", "gatekeeper"}
# a lane slice must not carry these (gatekeeper and coordinator only during the pilot)
RESERVED_PREFIXES = ("BOARD.md", "board/", "docs/SWARM_PROTOCOL_V2.md")
LETTER_FILES = ("MAILBOX.md",)
# Paths whose changes on `main` never invalidate the verification of a code slice: the coordination files and the docs.
# When `main` moved only through these, the runner replays the slice on the new tip itself (steps 2 and 6).
DOC_ONLY_FILES = ("BOARD.md", "MAILBOX.md")
DOC_ONLY_PREFIXES = ("docs/",)


# ------------------------------------------------------------------------------------------------- git
def git(repo: Path, *args: str, check: bool = False) -> subprocess.CompletedProcess:
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0", LC_ALL="C")
    # --no-optional-locks: reading status/diff must never contend with a peer's commit for .git/index.lock
    proc = subprocess.run(["git", "--no-optional-locks", "-C", str(repo), *args], capture_output=True, text=True,
                          encoding="utf-8", errors="replace", env=env)
    if check and proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed ({proc.returncode}): {proc.stderr.strip()[:300]}")
    return proc


def resolve_commit(repo: Path, ref: str) -> str | None:
    proc = git(repo, "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}")
    out = proc.stdout.strip()
    return out if proc.returncode == 0 and out else None


def current_branch(repo: Path) -> str | None:
    proc = git(repo, "symbolic-ref", "--short", "-q", "HEAD")
    return proc.stdout.strip() or None


def is_ancestor(repo: Path, older: str, newer: str) -> bool:
    return git(repo, "merge-base", "--is-ancestor", older, newer).returncode == 0


def merge_base(repo: Path, a: str, b: str) -> str | None:
    proc = git(repo, "merge-base", a, b)
    return proc.stdout.strip() or None if proc.returncode == 0 else None


def count_between(repo: Path, exclude: str, include: str) -> int:
    proc = git(repo, "rev-list", "--count", f"{exclude}..{include}")
    try:
        return int(proc.stdout.strip())
    except ValueError:
        return -1


def changed_files(repo: Path, a: str, b: str) -> list[str]:
    proc = git(repo, "diff", "--name-only", "--no-renames", "-z", a, b)
    return sorted({p for p in proc.stdout.split("\0") if p})


def commit_subjects(repo: Path, exclude: str, include: str, limit: int = 40) -> list[str]:
    proc = git(repo, "log", "--format=%h %s", f"--max-count={limit}", f"{exclude}..{include}")
    return [ln[:160] for ln in proc.stdout.splitlines() if ln]


def commit_paths(repo: Path, sha: str) -> list[str]:
    """The paths one commit changes, against its first parent (a root commit against the empty tree)."""
    parents = git(repo, "rev-list", "--parents", "-n", "1", sha).stdout.split()
    if len(parents) > 1:
        proc = git(repo, "diff", "--name-only", "--no-renames", "-z", parents[1], sha)
    else:
        proc = git(repo, "diff-tree", "--root", "--no-commit-id", "--name-only", "-r", "--no-renames", "-z", sha)
    return sorted({p for p in proc.stdout.split("\0") if p})


def commit_message(repo: Path, sha: str) -> str:
    return git(repo, "log", "-1", "--format=%B", sha).stdout


# The letter files are named by their file names - or by the stems every subject on main uses (`MAILBOX: ...`,
# `MAILBOX+BOARD: ...`): the 200-commit survey on Z-244's row refused 145 of 186 commits on that convention alone.
LETTER_FILE_TOKENS = {"MAILBOX.md": ("MAILBOX.md", "MAILBOX"), "BOARD.md": ("BOARD.md", "BOARD")}


def path_named(path: str, message: str) -> bool:
    """A path is named when the message carries the path, its file name, or a directory prefix of it."""
    if path in message:
        return True
    if path in LETTER_FILE_TOKENS:
        upper = message.upper()
        return any(tok in upper for tok in LETTER_FILE_TOKENS[path])
    if path.rsplit("/", 1)[-1] in message:
        return True
    parts = path.split("/")[:-1]
    for i in range(1, len(parts) + 1):
        prefix = "/".join(parts[:i])
        if prefix + "/" in message or prefix in message:
            return True
    return False


def unnamed_in_commit(paths: list[str], message: str) -> list[str]:
    """The paths of one commit its message never names. Over eight paths the commit is judged by the
    directories it touches: each directory named (a root file still by its own name)."""
    if len(paths) <= 8:
        return [p for p in paths if not path_named(p, message)]
    bad: list[str] = []
    for p in paths:
        directory = p.rsplit("/", 1)[0] if "/" in p else ""
        if not directory:
            if not path_named(p, message):
                bad.append(p)
        elif directory not in message and directory + "/" not in message:
            bad.append(p)
    return bad


def naming_judgement(repo: Path, base: str, head: str, allow_unnamed: list[str]) -> tuple[list[str], list[dict], list[dict]]:
    """Z-244: judge the OFFERED commits `base..head` once. Returns (refusal lines, excused, unnamed detail).
    A replay's commits are the runner's own and are never judged - this runs on the offered head only."""
    allow = set(allow_unnamed)
    refusals: list[str] = []
    excused: list[dict] = []
    unnamed: list[dict] = []
    shas = git(repo, "rev-list", "--reverse", f"{base}..{head}").stdout.split()
    for sha in shas:
        message = commit_message(repo, sha)
        subject = message.strip().splitlines()[0][:110] if message.strip() else ""
        bad = unnamed_in_commit(commit_paths(repo, sha), message)
        for p in bad:
            if p in allow:
                excused.append({"commit": sha[:7], "path": p})
        bad = [p for p in bad if p not in allow]
        if bad:
            unnamed.append({"commit": sha[:7], "subject": subject, "paths": bad})
            refusals.append(f"commit {sha[:7]} \"{subject}\": its message never names {', '.join(bad[:8])}"
                            f"{', ...' if len(bad) > 8 else ''} - name each path, its file name or a directory prefix "
                            "in the commit message, or pass --allow-unnamed <path> (repeatable)")
    return refusals, excused, unnamed


def git_bytes(repo: Path, *args: str) -> bytes | None:
    proc = subprocess.run(["git", "--no-optional-locks", "-C", str(repo), *args], capture_output=True)
    return proc.stdout if proc.returncode == 0 else None


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def partition_dirty_overlap(repo: Path, files: list[str], head: str) -> tuple[list[dict], list[str], list[str]]:
    """Z-245: split the shared checkout's dirty copies of slice files into (identical, differing, missing).
    Identical means the checkout bytes are the slice head's own bytes for that path - the copy the author
    or a peer left behind is the slice itself, and restoring it loses nothing."""
    overlap = sorted(set(files) & set(dirty_paths(repo)))
    identical: list[dict] = []
    differing: list[str] = []
    missing: list[str] = []
    for path in overlap:
        target = repo / path
        if not target.is_file():
            missing.append(path)
            continue
        checkout_bytes = target.read_bytes()
        slice_bytes = git_bytes(repo, "cat-file", "blob", f"{head}:{path}")
        if slice_bytes is not None and sha256_hex(checkout_bytes) == sha256_hex(slice_bytes):
            identical.append({"path": path, "checkout_sha256": sha256_hex(checkout_bytes),
                              "slice_sha256": sha256_hex(slice_bytes)})
        else:
            differing.append(path)
    return identical, differing, missing


def restore_identical(repo: Path, identical: list[dict]) -> list[dict]:
    """Put each identical copy back to HEAD right before the merge: the bytes are backed up under
    `Temp/land_restore_backups/<stamp>/` first, a tracked file is restored from HEAD, an untracked
    copy is removed (the merge writes the slice's own file in its place)."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    restored: list[dict] = []
    for entry in identical:
        path = entry["path"]
        backup = repo / "Temp" / "land_restore_backups" / stamp / path
        backup.parent.mkdir(parents=True, exist_ok=True)
        backup.write_bytes((repo / path).read_bytes())
        tracked = git(repo, "ls-files", "--error-unmatch", "--", path).returncode == 0
        if tracked:
            git(repo, "restore", "--source=HEAD", "--staged", "--worktree", "--", path, check=True)
        else:
            (repo / path).unlink()
        restored.append({**entry, "tracked": tracked,
                         "backup": str(backup.relative_to(repo)).replace(os.sep, "/")})
    return restored


def dirty_paths(repo: Path) -> list[str]:
    """Every path the shared checkout has changed, staged, deleted or left untracked (one entry per file)."""
    proc = git(repo, "status", "--porcelain=v1", "-z", "--untracked-files=all")
    entries = proc.stdout.split("\0")
    paths: list[str] = []
    i = 0
    while i < len(entries):
        entry = entries[i]
        i += 1
        if len(entry) < 4:
            continue
        status, path = entry[:2], entry[3:]
        paths.append(path)
        if "R" in status or "C" in status:       # a rename or copy carries its source as the next token
            if i < len(entries) and entries[i]:
                paths.append(entries[i])
            i += 1
    return sorted(set(paths))


# ------------------------------------------------------------------------------------------------- worktree
def _force_remove(func, path, _exc):
    try:
        os.chmod(path, stat.S_IWRITE)
        func(path)
    except OSError:
        pass


def link_node_modules(repo: Path, worktree: Path) -> bool:
    target = repo / "frontend" / "node_modules"
    link = worktree / "frontend" / "node_modules"
    if not target.is_dir() or not (worktree / "frontend").is_dir() or link.exists():
        return False
    if os.name == "nt":
        proc = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], capture_output=True, text=True)
        return proc.returncode == 0
    os.symlink(target, link, target_is_directory=True)
    return True


def unlink_node_modules(worktree: Path) -> None:
    """Remove the link itself. os.rmdir on a junction removes the junction and never touches its target."""
    link = worktree / "frontend" / "node_modules"
    if link.is_symlink() or (os.name == "nt" and link.exists() and _is_junction(link)):
        try:
            os.rmdir(link)
        except OSError:
            try:
                os.unlink(link)
            except OSError:
                pass


def _is_junction(path: Path) -> bool:
    try:
        return bool(os.stat(path, follow_symlinks=False).st_file_attributes & 0x400)   # FILE_ATTRIBUTE_REPARSE_POINT
    except (AttributeError, OSError):
        return False


def _junctions_under(root: Path, unlisted: list[str] | None = None) -> list[tuple[Path, str]]:
    """Every reparse point under `root`, with the target it points at. `git worktree remove` FOLLOWS a junction
    inside the worktree and deletes what it points at (Git for Windows 2.50.1, incident of 2026-11-01) - a shared
    `Temp\\build` or `node_modules` dies that way - so nothing removes a worktree before its links are unlinked.
    A link is never descended into; the listing that sizes a tree does not see it either. A directory that cannot be
    listed hides whatever link it holds, so its path goes into `unlisted` when the caller passes one (Z-633)."""
    found: list[tuple[Path, str]] = []

    def _unlisted(exc: OSError) -> None:
        if unlisted is not None:
            unlisted.append(str(getattr(exc, "filename", None) or root))

    for dirpath, dirnames, _files in os.walk(root, followlinks=False, onerror=_unlisted):
        base = Path(dirpath)
        for name in list(dirnames):
            path = base / name
            if _is_junction(path) or path.is_symlink():
                try:
                    target = os.readlink(path)
                except OSError:
                    target = ""
                found.append((path, target))
                dirnames.remove(name)
    return found


def unlink_junctions(worktree: Path) -> list[tuple[Path, str]]:
    """Unlink every junction inside `worktree` (removing a link never touches its target) and say which were
    unlinked. The runner's own `frontend/node_modules` link is the known one; a slice's worktree can carry
    others (`Temp\\build` is the shape that bit on 2026-11-01)."""
    unlinked: list[tuple[Path, str]] = []
    for path, target in _junctions_under(worktree):
        try:
            os.rmdir(path)
            unlinked.append((path, target))
        except OSError:
            try:
                os.unlink(path)
                unlinked.append((path, target))
            except OSError:
                pass
    return unlinked


def make_worktree(repo: Path, work_root: Path, name: str, sha: str) -> Path:
    work_root.mkdir(parents=True, exist_ok=True)
    path = work_root / name
    if path.exists():
        refused = drop_worktree(repo, path)
        if refused:
            raise RuntimeError(refused)
    git(repo, "worktree", "add", "--detach", "--force", str(path), sha, check=True)
    return path


def link_refusal(path: Path, remaining: list[tuple[Path, str]], unlisted: list[str]) -> str:
    """The sentence a refused removal prints (Z-633, Z-580c: the 01:11 incident was a removal that ran while the
    worktree's `frontend\\node_modules` link was still there)."""
    parts = []
    if remaining:
        parts.append("it still holds " + ", ".join(f"{p} -> {t or '?'}" for p, t in remaining[:4])
                     + (f" and {len(remaining) - 4} more" if len(remaining) > 4 else ""))
    if unlisted:
        parts.append("a directory in it could not be listed, so a link inside it could not be ruled out: "
                     + ", ".join(unlisted[:3]))
    return (f"refusing to remove the worktree {path}: {'; and '.join(parts)}. `git worktree remove` follows a link and "
            "deletes the link's target (the shared frontend\\node_modules, 2026-11-05 01:11). Nothing was removed. Unlink "
            "each link itself with `cmd /c rmdir <link>` (never `rmdir /s`, never Remove-Item -Recurse), or use "
            "`python tools/ops/worktree_rm.py <name>`, then remove the worktree")


def drop_worktree(repo: Path, path: Path) -> str | None:
    """Remove a worktree, links first. Returns None when it is gone, or the refusal sentence when a reparse point
    survived the unlink (or a directory could not be listed): then neither `git worktree remove` nor the rmtree
    fallback runs, because either one would walk through the link into its target (Z-633)."""
    unlink_junctions(path)   # `git worktree remove` follows junctions and empties their targets: unlink first
    unlisted: list[str] = []
    remaining = _junctions_under(path, unlisted)
    if remaining or unlisted:
        return link_refusal(path, remaining, unlisted)
    git(repo, "worktree", "remove", "--force", str(path))
    if path.exists():
        shutil.rmtree(path, onerror=_force_remove)
    git(repo, "worktree", "prune")
    return None


# ------------------------------------------------------------------------------------------------- replaying a slice
def is_doc_path(path: str) -> bool:
    return path in DOC_ONLY_FILES or path.startswith(DOC_ONLY_PREFIXES)


def drift_problem(repo: Path, base: str | None, onto: str, head: str, *, code_ok: bool = False) -> str | None:
    """Why the slice (`base..head`) cannot simply be replayed on `onto`, or None when `onto` moved only through
    documentation and coordination files that the slice does not touch (so the replay cannot change what was tested).
    With `code_ok` (the default; --no-replay-code turns it off) code that the slice does not touch is replayable too: then the replayed head is what
    the checks judge, and the one thing that stays refused is a path both sides touched."""
    if base is None:
        return "the slice and main share no history"
    theirs = changed_files(repo, base, onto)
    code = [p for p in theirs if not is_doc_path(p)]
    if code and not code_ok:
        return (f"main moved through code ({', '.join(code[:6])}{', ...' if len(code) > 6 else ''}), which the author has to rebase over "
                "(code replay is off: --no-replay-code)")
    both = sorted(set(changed_files(repo, base, head)) & set(theirs))
    if both:
        return f"main's commits touch paths the slice touches ({', '.join(both[:6])})"
    if git(repo, "rev-list", "--merges", "--max-count=1", f"{base}..{head}").stdout.strip():
        return "the slice carries a merge commit, which a replay would flatten"
    return None


def replay_onto(repo: Path, work_root: Path, tag: str, head: str, base: str, onto: str) -> tuple[str | None, str]:
    """Replay `base..head` on `onto` in a throwaway worktree and return (the new head, "") or (None, why). The new commits keep
    the author's name, date and message; nothing is resolved (a replay that does not apply cleanly is refused, never fixed)."""
    try:
        path = make_worktree(repo, work_root, f"_replay-{tag}", head)
    except RuntimeError as exc:
        return None, f"could not cut the replay worktree: {exc}"
    try:
        proc = git(path, "-c", "core.editor=true", "-c", "commit.gpgsign=false", "rebase", "--onto", onto, base)
        if proc.returncode != 0:
            git(path, "rebase", "--abort")
            why = (proc.stderr or proc.stdout).strip().splitlines()
            return None, (why[-1] if why else f"git rebase exited {proc.returncode}")[:240]
        new = git(path, "rev-parse", "HEAD").stdout.strip()
        return (new, "") if new else (None, "the replayed head could not be read")
    finally:
        refused = drop_worktree(repo, path)
        if refused:
            print(f"[warn] {refused}", file=sys.stderr)


# ------------------------------------------------------------------------------------------------- the interpreter (Z-233)
# Run by the interpreter under judgement: its version and the INTERPRETER_PACKAGES' versions from the installed metadata.
PYTHON_PROBE = (
    "import json, sys\n"
    "from importlib import metadata\n"
    "def version(name):\n"
    "    try:\n"
    "        return metadata.version(name)\n"
    "    except Exception:\n"
    "        return None\n"
    "print(json.dumps({'version': sys.version.split()[0], 'packages': {n: version(n) for n in sys.argv[1:]}}))\n")


def choose_python(given: str | None) -> tuple[str | None, str]:
    """The interpreter `{python}` expands to: --python (a file, or a command name found on PATH), else the one that started the
    runner. Returns (path, source) or (None, why). The path is made absolute and never resolved: a venv's python is a symlink
    to the base interpreter on some systems, and the base is not the venv."""
    if not given:
        return sys.executable, "runner"
    path = Path(given).expanduser()
    if path.is_file():
        return os.path.abspath(path), "--python"
    found = shutil.which(given)
    if found:
        return os.path.abspath(found), "--python"
    return None, f"--python {given}: no such file, and no command of that name on PATH"


def describe_python(path: str) -> dict | None:
    """Ask the interpreter what it is: {'version': '3.12.4', 'packages': {'numpy': '2.1.2', 'protobuf': None, ...}} (None = not
    installed), or None when it does not run."""
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
    try:
        proc = subprocess.run([path, "-c", PYTHON_PROBE, *INTERPRETER_PACKAGES], capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=60, env=env)
    except (OSError, subprocess.SubprocessError):
        return None
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    if proc.returncode != 0 or not lines:
        return None
    try:
        info = json.loads(lines[-1])
    except ValueError:
        return None
    return info if isinstance(info, dict) and info.get("version") else None


def python_label(path: str, info: dict | None) -> str:
    """The interpreter as one phrase a person reads: path, version, and the packages ('absent' where not installed)."""
    if not info:
        return path
    packages = ", ".join(f"{name} {version or 'absent'}" for name, version in (info.get("packages") or {}).items())
    return f"{path} (Python {info.get('version')}{'; ' + packages if packages else ''})"


# ------------------------------------------------------------------------------------------------- checks
def expand(cmd: str, python: str | None = None) -> str:
    """`{python}` becomes the interpreter the run was told to use (Z-233), else the one running this script."""
    return cmd.replace("{python}", f'"{python or sys.executable}"')


def kill_tree(pid: int) -> None:
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
    else:
        try:
            os.killpg(pid, 9)
        except OSError:
            pass


def load_gpu_yield():
    """The Z-228 module from this file's own directory: (module, None), or (None, why) when it cannot guard (a copy of this file
    away from tools/ops has no gpu_yield.py; an interpreter without psutil cannot suspend a process tree)."""
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    try:
        import gpu_yield
    except ImportError as exc:
        return None, f"gpu_yield.py cannot be imported ({exc})"
    if gpu_yield.psutil is None:
        return None, "psutil is not installed in this interpreter"
    return gpu_yield, None


def run_check(name: str, cmd: str, cwd: Path, timeout_s: float, env: dict, python: str | None = None, gate: dict | None = None) -> dict:
    """One check. With a `gate` (Z-228: {"module", "temp", "poll", "max_wait", "log"}) the command is held back while the GPU queue is busy and
    `timeout_s` counts the seconds it ran; `seconds` is then the running time and `wall_s`, `pauses`, `paused_s` say the rest."""
    started = time.monotonic()
    expanded = expand(cmd, python)
    argv = expanded if os.name == "nt" else shlex.split(expanded)
    result = {"name": name, "cmd": cmd, "exit": None, "timed_out": False, "seconds": 0.0, "tail": []}
    popen_kw = dict(cwd=str(cwd), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                    creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
    if gate is not None:
        held = gate["module"].run_held(argv, temp=gate["temp"], poll=gate["poll"], max_wait=gate["max_wait"], timeout_s=timeout_s,
                                       log=gate.get("log"), hold_for_core=gate.get("hold_for_core", False), **popen_kw)
        out = held["stdout"]
        result.update(exit=held["exit"], timed_out=held["timed_out"], seconds=held["seconds"], wall_s=held["wall_s"],
                      pauses=held["pauses"], paused_s=held["paused_s"])
        if held["reasons"]:
            result["pause_reasons"] = held["reasons"]
        if held["expired"]:
            result["yield_expired"] = True
        if not held["started"]:
            result["tail"] = [f"could not start: {held['error']}"]
            return result
    else:
        try:
            proc = subprocess.Popen(argv, **popen_kw)
        except OSError as exc:
            result["tail"] = [f"could not start: {exc}"]
            result["seconds"] = round(time.monotonic() - started, 2)
            return result
        try:
            out, _ = proc.communicate(timeout=timeout_s)
            result["exit"] = proc.returncode
        except subprocess.TimeoutExpired:
            kill_tree(proc.pid)
            out, _ = proc.communicate()
            result["timed_out"] = True
        result["seconds"] = round(time.monotonic() - started, 2)
    lines = [ln.rstrip() for ln in (out or "").splitlines() if ln.strip()]
    result["tail"] = lines[-TAIL_LINES:]
    result["output_lines"] = len(lines)
    if not check_ok(result):
        # Z-834 follow-up (Agent 2 11-12): a red check has to name its own stage. `tail` is the LAST TAIL_LINES lines, and
        # on a 16-stage ci run those are stage 15/16 plus the verdict, so the stage that actually failed is cut off - a
        # Z-381 landing went red tonight and its receipt could not say which stage. Keep the whole output in a file and lift
        # the failure lines into the tail so they survive truncation wherever the receipt is read.
        result["log"] = keep_full_log(cwd, name, out or "")
        markers = [ln for ln in lines if FAILURE_LINE.search(ln)]
        if markers:
            result["failure_lines"] = markers[-5:]
            result["tail"] = markers[-5:] + result["tail"]
    if not check_ok(result):
        for line in reversed(result["tail"]):          # the exception line is the last of the traceback, so the newest match is it
            if INTERPRETER_FAILURE.match(line.strip()):
                result["interpreter_failure"] = line.strip()[:200]
                break
    return result


def keep_full_log(cwd: Path, name: str, text: str) -> str:
    """Write a failed check's whole output under the repository's Temp (rule 2: never the system drive) and say where.

    The name is the check's (ci, probe-1, ...) with one file per check, so the newest red run's stage is readable after the
    receipt has been trimmed. A failed write is not allowed to turn a red check into a crash: the path says why."""
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", name)[:40] or "check"
    root = Path(__file__).resolve().parents[2] / "Temp" / "land_checks"
    try:
        root.mkdir(parents=True, exist_ok=True)
        path = root / f"{safe}.log"
        path.write_text(text, encoding="utf-8", errors="replace")
        return str(path)
    except OSError as exc:
        return f"could not write the full log: {exc}"



def check_ok(result: dict) -> bool:
    return result["exit"] == 0 and not result["timed_out"]


# ------------------------------------------------------------------------------------------------- the run
def compiled_inputs_changed(repo: Path, a: str, b: str) -> list[str] | None:
    """The paths between two commits that a rebuild of the native core and its plugins reads: `core_freshness.COMPILED_INPUTS`
    (Z-230), asked of git as pathspecs, so this file does not keep a second copy of the rule. None when the rule cannot be
    loaded (a copy of this file away from tools/ops) or git does not answer; the caller then falls back to 'anything under native/'."""
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    try:
        import core_freshness
    except ImportError:
        return None
    proc = git(repo, "diff", "--name-only", "--no-renames", "-z", a, b, "--", *core_freshness.COMPILED_INPUTS)
    if proc.returncode != 0:
        return None
    return sorted({p for p in proc.stdout.split("\0") if p})


def slice_flags(files: list[str], compiled: list[str] | None = None) -> dict:
    """`native_rebuild_due` follows the compiled inputs (Z-233; it said 'anything under native/' before, so a script, a manifest or a
    stamp announced a rebuild, and a kernel source under backend/app/kernels/src, which the plugin set is built from, did not)."""
    def touches(prefix: str) -> bool:
        return any(f == prefix.rstrip("/") or f.startswith(prefix) for f in files)
    native = touches("native/")
    return {"touches_native": native, "native_rebuild_due": native if compiled is None else bool(compiled),
            "touches_frontend": touches("frontend/"), "touches_backend": touches("backend/"), "touches_tools": touches("tools/")}


def policy_problems(files: list[str], lane: str) -> tuple[list[str], list[str]]:
    refuse: list[str] = []
    notes: list[str] = []
    if lane not in GATEKEEPER_LANES:
        for f in files:
            if any(f == p.rstrip("/") or f.startswith(p) for p in RESERVED_PREFIXES):
                refuse.append(f"{f}: board and protocol edits belong to the coordinator and the gatekeeper during the pilot")
    for f in files:
        if f in LETTER_FILES:
            notes.append(f"{f}: letters are open append and normally land on main directly, not in a slice")
    return refuse, notes


def write_receipt(repo: Path, receipt: dict) -> Path:
    out_dir = repo / "outputs" / "receipts"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    ticket = "".join(c if c.isalnum() or c in "-_" else "_" for c in (receipt.get("ticket") or "noticket"))
    head7 = (receipt.get("head") or "unknown")[:7]
    path = out_dir / f"{stamp}_land_{ticket}_{head7}.json"
    n = 1
    while path.exists():                  # a receipt is evidence: two runs of one slice inside a second keep both
        n += 1
        path = out_dir / f"{stamp}_land_{ticket}_{head7}_{n}.json"
    path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return path


def land(args: argparse.Namespace) -> int:
    t0 = time.monotonic()
    repo = Path(args.repo).resolve()
    main_ref = args.main
    receipt: dict = {"schema": SCHEMA, "created": datetime.now().replace(microsecond=0).isoformat(), "ticket": args.ticket,
                     "lane": args.lane, "branch": args.branch, "main": main_ref, "mode": "land" if args.land else "verify",
                     "verdict": None, "reason": None, "checks": [], "replay_code": bool(args.replay_code)}

    def finish(verdict: str, reason: str, code: int, *, write: bool = True) -> int:
        receipt["verdict"], receipt["reason"] = verdict, reason
        receipt["elapsed_s"] = round(time.monotonic() - t0, 2)
        path = write_receipt(repo, receipt) if write else None
        print(f"[VERDICT: {verdict.upper()}] {reason}")
        if path:
            print(f"receipt: {path}")
        return code

    # the interpreter every `{python}` in the checks expands to, named before anything is cut (Z-233)
    py_path, py_source = choose_python(args.python)
    if py_path is None:
        return finish("error", py_source, 2, write=False)
    py_info = describe_python(py_path)
    if py_info is None and py_source == "--python":
        return finish("error", f"--python {args.python}: {py_path} did not run (python -c failed)", 2, write=False)
    if py_info is None:                                     # the runner's own interpreter always runs; this is a fallback, not a path
        py_info = {"version": sys.version.split()[0], "packages": {}}
    receipt["python"] = {"path": py_path, "source": py_source, "version": py_info["version"],
                         "packages": py_info.get("packages") or {}}
    print(f"[python] {python_label(py_path, py_info)} ({py_source})")

    # the GPU queue guard (Z-228): every check is held back while a lease or a job exists, unless the run opted out
    gate: dict | None = None
    if args.no_yield:
        receipt["yield"] = {"enabled": False}
    else:
        gy, why = load_gpu_yield()
        if gy is None:
            return finish("error", f"the GPU queue guard cannot run: {why}. A landing is CPU-heavy work and the quiet window is enforced "
                                   "for it (Z-228); install psutil for this interpreter, or pass --no-yield to run the checks unguarded "
                                   "(the receipt says so)", 2, write=False)
        queue_temp = Path(args.yield_temp) if args.yield_temp else gy.shared_temp(repo)
        gate = {"module": gy, "temp": queue_temp, "poll": args.yield_poll, "max_wait": args.yield_max_wait, "hold_for_core": True,
                "log": lambda msg: print(f"[yield] {datetime.now().strftime('%H:%M:%S')} {msg}", flush=True)}
        receipt["yield"] = {"enabled": True, "temp": str(queue_temp), "poll_s": args.yield_poll, "max_wait_s": args.yield_max_wait,
                            "pauses": 0, "paused_s": 0.0}
        print(f"[yield] checks are held while {queue_temp} holds a lease or a queued job (--no-yield opts out)")

    head = resolve_commit(repo, args.branch)
    main_tip = resolve_commit(repo, main_ref)
    if head is None:
        return finish("error", f"cannot resolve branch '{args.branch}'", 2, write=False)
    if main_tip is None:
        return finish("error", f"cannot resolve '{main_ref}'", 2, write=False)
    receipt.update(head=head, main_tip_before=main_tip)
    if head == main_tip:
        return finish("error", f"'{args.branch}' is at {main_ref} ({head[:7]}): nothing to land", 2, write=False)

    work_root = Path(args.work_root) if args.work_root else repo / "Temp" / "worktrees" / "_land"
    replays: list[dict] = []

    def replay(onto: str, base: str | None, why_tag: str) -> str | None:
        """Replay the slice on `onto` when main moved only through paths the slice does not touch (documentation, and unless
        --no-replay-code also code); return the problem when it cannot."""
        nonlocal head
        problem = ("auto-replay is off (--no-auto-rebase)" if args.no_auto_rebase
                   else drift_problem(repo, base, onto, head, code_ok=args.replay_code))
        if problem is not None:
            return problem
        new_head, why = replay_onto(repo, work_root, f"{head[:7]}-{why_tag}", head, base, onto)
        if new_head is None:
            return f"replaying the slice on {onto[:7]} failed: {why}"
        moved = changed_files(repo, head, new_head)
        brought = set(changed_files(repo, base, onto))
        stray = [p for p in moved if not is_doc_path(p) and not (args.replay_code and p in brought)]
        if stray:
            return (f"the replayed head would differ from the offered one outside "
                    f"{'what main brought' if args.replay_code else 'documentation'} ({', '.join(stray[:6])})")
        replays.append({"from": head, "onto": onto, "to": new_head, "main_commits_absorbed": count_between(repo, head, onto),
                        "differs_from_what_was_replayed_only_in": moved,
                        "code_paths_replayed_over": [p for p in moved if not is_doc_path(p)]})
        receipt["replays"] = replays
        head = new_head
        receipt["head"] = head
        return None

    # 2. descent
    offered_head = head
    if not is_ancestor(repo, main_tip, head):
        base = merge_base(repo, main_tip, head)
        if base == head:
            return finish("error", f"'{args.branch}' ({head[:7]}) is already contained in {main_ref}: nothing to land", 2, write=False)
        mine = set(changed_files(repo, base, head)) if base else set()
        theirs = set(changed_files(repo, base, main_tip)) if base else set()
        receipt["divergence"] = {"merge_base": base, "slice_commits": count_between(repo, main_tip, head),
                                 "main_commits_since": count_between(repo, head, main_tip),
                                 "paths_both_touched": sorted(mine & theirs)}
        both = receipt["divergence"]["paths_both_touched"]
        problem = replay(main_tip, base, "first")
        if problem is not None:
            return finish("needs-rebase",
                          f"{main_ref} has {receipt['divergence']['main_commits_since']} commit(s) the slice does not; "
                          f"paths both sides touched: {', '.join(both) if both else 'none'}; not replayed: {problem}", 3)
        receipt["offered_head"] = offered_head

    # Z-244: the offered commits are judged once, here, on the offered head - before any replay of the
    # runner's own is made and before any check is cut. A replay's commits are never judged.
    naming_base = merge_base(repo, main_tip, offered_head) or main_tip
    naming_refusals, naming_excused, naming_unnamed = naming_judgement(repo, naming_base, offered_head, args.allow_unnamed)
    receipt["naming"] = {"base": naming_base, "allow_unnamed": list(args.allow_unnamed),
                         "excused": naming_excused, "unnamed": naming_unnamed}

    # 3 to 6 are one round: one verification of one head. A round either ends the run (an exit code) or, only with
    # code replay (the default), finds that main moved through code while the checks ran and that the replay absorbed it: the
    # replayed head is a head the checks have not judged, so the next round judges it (at most --max-rounds in all).
    max_rounds = max(1, args.max_rounds)
    earlier_rounds: list[dict] = []

    def one_round(round_no: int) -> int | None:
        nonlocal head, main_tip
        files = changed_files(repo, main_tip, head)
        compiled = compiled_inputs_changed(repo, main_tip, head)
        receipt.update(files=files, commits=commit_subjects(repo, main_tip, head), flags=slice_flags(files, compiled), checks=[],
                       rounds_run=round_no)
        if compiled is not None:
            receipt["compiled_inputs_changed"] = compiled

        # 3. policy
        refuse, notes = policy_problems(files, args.lane)
        receipt["notes"] = notes
        if refuse:
            receipt["refusals"] = refuse
            return finish("refused", "; ".join(refuse), 4)
        if naming_refusals:
            receipt["refusals"] = list(receipt.get("refusals") or []) + naming_refusals
            return finish("refused", "; ".join(naming_refusals), 4)

        # shared-checkout preconditions that only matter for the landing itself
        shared_branch = current_branch(repo)
        receipt["shared_checkout"] = {"branch": shared_branch}
        if args.land:
            if shared_branch != main_ref:
                return finish("refused", f"the shared checkout is on '{shared_branch}', not '{main_ref}'; a fast-forward would "
                                         "move the wrong branch", 4)
            dirty = dirty_paths(repo)
            receipt["shared_checkout"]["dirty_files"] = len(dirty)
            identical, differing, missing = partition_dirty_overlap(repo, files, head)
            if identical:
                receipt["shared_checkout"]["identical_dirty_overlap"] = [e["path"] for e in identical]
            if differing or missing:
                receipt["shared_checkout"]["dirty_overlap"] = differing + missing
                return finish("refused", "uncommitted change in the shared checkout to file(s) the slice touches "
                                         "whose bytes are not the slice's own: "
                                         + ", ".join((differing + missing)[:8]), 4)

        # 4. clean tree at the exact head
        name = f"{''.join(c if c.isalnum() else '_' for c in (args.ticket or 'slice'))}-{head[:7]}"
        try:
            worktree = make_worktree(repo, work_root, name, head)
        except RuntimeError as exc:
            return finish("error", f"could not cut the verification worktree: {exc}", 2)
        receipt["worktree"] = str(worktree)
        temp_root = Path(args.temp) if args.temp else (repo / "Temp" if (repo / "Temp").is_dir() else Path(os.environ.get("TEMP", ".")))
        env = dict(os.environ, TEMP=str(temp_root), TMP=str(temp_root), TMPDIR=str(temp_root), PYTHONIOENCODING="utf-8",
                   PYTHONDONTWRITEBYTECODE="1")
        try:
            # a fresh checkout has no Temp/ (gitignored) and probes write there (Z-233); the directory is empty, nothing is copied in
            try:
                (worktree / "Temp").mkdir(exist_ok=True)
            except OSError:
                pass
            receipt["worktree_temp_made"] = (worktree / "Temp").is_dir()
            if receipt["flags"]["touches_frontend"] or args.link_node_modules or not args.no_link_node_modules:
                receipt["node_modules_linked"] = link_node_modules(repo, worktree)

            # 5. checks
            plan: list[tuple[str, str]] = []
            if not args.no_ci:
                ci = args.ci
                if ci is None:
                    ci = "{python} tools/ops/ci_check.py"
                    ci_source = worktree / "tools" / "ops" / "ci_check.py"
                    knows_flag = ci_source.is_file() and "--skip-frontend" in ci_source.read_text(encoding="utf-8", errors="replace")
                    if knows_flag and not receipt["flags"]["touches_frontend"]:
                        ci += " --skip-frontend"
                        receipt["ci_stage_1_skipped"] = True
                plan.append(("ci", ci))
            for idx, probe in enumerate(args.probe, 1):
                plan.append((f"probe-{idx}", probe))
            for check_name, cmd in plan:
                print(f"[run] {check_name}: {cmd}")
                result = run_check(check_name, cmd, worktree, args.timeout, env, py_path, gate)
                receipt["checks"].append(result)
                if gate is not None:
                    receipt["yield"]["pauses"] += result.get("pauses", 0)
                    receipt["yield"]["paused_s"] = round(receipt["yield"]["paused_s"] + result.get("paused_s", 0.0), 2)
                held_note = (f" (held {result['paused_s']} s by the GPU queue, {result['pauses']} time(s))" if result.get("pauses") else "")
                print(f"[{'OK' if check_ok(result) else 'FAIL'}] {check_name} exit={result['exit']} "
                      f"{'TIMED OUT ' if result['timed_out'] else ''}{result['seconds']} s{held_note}")
                if result.get("interpreter_failure"):
                    print(f"[hint] {check_name} died on `{result['interpreter_failure']}`: read that as the interpreter "
                          f"({python_label(py_path, py_info)}) before the slice")
                if result.get("yield_expired"):
                    break                                    # the queue is stuck: every later check would be held as long again
                if not check_ok(result) and args.fail_fast:
                    break
        finally:
            if not args.keep:
                refused = drop_worktree(repo, worktree)
                receipt["worktree_removed"] = not worktree.exists()
                if refused:
                    receipt["worktree_removal_refused"] = refused
                    print(f"[warn] {refused}", file=sys.stderr)

        stuck = next((c for c in receipt["checks"] if c.get("yield_expired")), None)
        if stuck is not None:                            # Z-228: held for --yield-max-wait and stopped; nothing was judged, so nothing is red
            return finish("error", f"the GPU queue held {stuck['name']} for {stuck['paused_s']:.0f} s "
                                   f"({'; '.join(stuck.get('pause_reasons') or ['busy'])}) and --yield-max-wait {args.yield_max_wait:.0f} "
                                   "ran out: the check was stopped, the rest were not run, nothing was verified; run it again when "
                                   "the lease is released", 2)
        failed = [c for c in receipt["checks"] if not check_ok(c)]
        if failed:
            names = ", ".join(c["name"] + (" (timed out)" if c["timed_out"] else f" (exit {c['exit']})") for c in failed)
            reason = f"failed: {names}; the slice does not land"
            died = next((c for c in failed if c.get("interpreter_failure")), None)
            if died:                                     # Z-233: the first reading of this failure is the interpreter, not the slice
                reason += (f"; {died['name']} died on `{died['interpreter_failure']}` under {python_label(py_path, py_info)}: "
                           "read that as the interpreter before the slice (--python PATH names the one the probes are written for)")
            return finish("red", reason, 1)
        if not receipt["checks"]:
            return finish("red", "no check ran (--no-ci with no --probe): nothing was verified", 1)

        # 6. landing
        if not args.land:
            return finish("green", f"{len(receipt['checks'])} check(s) passed at {head[:7]}; not landed (no --land)", 0)
        now_tip = resolve_commit(repo, main_ref)
        if now_tip != main_tip:
            receipt["main_tip_after"] = now_tip
            # main moved while the checks ran. Through documentation only (a peer's letter, a board edit) the checks still
            # describe the merge: replay once more on the new tip. Through code they do not until they have
            # run again on the replayed head. Through anything else they do not at all.
            problem = ("main did not move forward" if not now_tip or not is_ancestor(repo, main_tip, now_tip)
                       else replay(now_tip, main_tip, "again"))
            if problem is not None:
                return finish("needs-rebase", f"{main_ref} moved to {now_tip[:7] if now_tip else '?'} while the slice was verified; "
                                              f"the checks no longer describe the merge ({problem})", 3)
            code_over = replays[-1]["code_paths_replayed_over"]
            if code_over:
                shown = ", ".join(code_over[:6]) + (", ..." if len(code_over) > 6 else "")
                if round_no >= max_rounds:
                    return finish("needs-rebase", f"{main_ref} moved through code again ({shown}) while round {round_no} of {max_rounds} "
                                                  f"was verified; the replayed head {head[:7]} has not been verified (--max-rounds)", 3)
                earlier_rounds.append({"round": round_no, "head": replays[-1]["from"], "checks": receipt["checks"],
                                       "main_moved_through": code_over, "replayed_to": head})
                receipt["rounds"] = earlier_rounds
                main_tip = now_tip
                print(f"[round {round_no + 1}] {main_ref} moved through code during the checks ({shown}); "
                      f"verifying the replayed head {head[:7]}")
                return None
            main_tip = now_tip
        identical, differing, missing = partition_dirty_overlap(repo, files, head)
        if differing or missing:
            receipt["shared_checkout"]["dirty_overlap"] = differing + missing
            return finish("refused", "uncommitted change in the shared checkout appeared while the slice was verified "
                                     "whose bytes are not the slice's own: "
                                     + ", ".join((differing + missing)[:8]), 4)
        if identical:
            receipt["restored_identical"] = restore_identical(repo, identical)
        merged = None
        for attempt in range(1, 6):
            merged = git(repo, "merge", "--ff-only", head)
            if merged.returncode == 0 or "index.lock" not in (merged.stderr or ""):
                break
            time.sleep(2)                                    # a peer is mid-commit; never delete the lock
        after = resolve_commit(repo, main_ref)
        receipt["main_tip_after"] = after
        if merged is None or merged.returncode != 0 or after != head:
            why = (merged.stderr or merged.stdout or "").strip().splitlines()[:3] if merged else []
            return finish("refused", f"git merge --ff-only did not land the slice: {' | '.join(why)}", 4)
        replayed = ""
        if replays:
            code_paths = sorted({p for r in replays for p in r["code_paths_replayed_over"]})
            kind = "documentation-only" if not code_paths else f"documentation and code ({', '.join(code_paths[:6])})"
            replayed = (f"; the offered head {offered_head[:7]} was replayed over {sum(r['main_commits_absorbed'] for r in replays)} "
                        f"{kind} commit(s) of {main_ref} (the author runs `git rebase {main_ref}` in their lane: git drops the commits already applied)")
        rebuild = ""
        if receipt["flags"]["native_rebuild_due"]:
            shown = receipt.get("compiled_inputs_changed")
            rebuild = ("; compiled inputs changed"
                       + (f" ({', '.join(shown[:4])}{', ...' if len(shown) > 4 else ''})" if shown else " (anything under native/: core_freshness.py could not be loaded)")
                       + ": the daemon's plugin set and every core built before this commit are due a rebuild")
        return finish("landed", f"{main_ref} fast-forwarded {main_tip[:7]} -> {head[:7]} "
                                f"({len(receipt['commits'])} commit(s), {len(files)} file(s)); next: the BOARD row update naming "
                                f"{head[:7]}" + rebuild + replayed
                      + (f"; verified in {round_no} rounds" if round_no > 1 else ""), 0)

    round_no = 0
    while True:
        round_no += 1
        outcome = one_round(round_no)
        if outcome is not None:
            return outcome

def parse(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("branch", help="the lane branch (or a sha) the author offered")
    ap.add_argument("--ticket", default="", help="the board id, e.g. Z-179 (names the receipt)")
    ap.add_argument("--allow-unnamed", action="append", default=[], metavar="PATH",
                    help="excuse one path from the commit-message naming gate (Z-244), repeatable; the receipt "
                         "records every use. The gate judges the offered commits: every changed path named by its "
                         "message (path, file name, or a directory prefix), or excused here")
    ap.add_argument("--lane", default="", help="the offering lane; qa/lead/gatekeeper may touch BOARD.md and protocol docs")
    ap.add_argument("--probe", action="append", default=[], help="a probe command to run in the clean tree; {python} expands "
                                                                  "to --python (default: the interpreter running this script); repeatable")
    ap.add_argument("--python", default=None, metavar="PATH",
                    help="the interpreter {python} expands to in every check (default: the one running this script); the receipt names "
                         "it. The probes are written against the project's interpreter (numpy, protobuf 7), so start the runner "
                         "with it or name it here (Z-233)")
    ap.add_argument("--ci", default=None, help="override the CI command (default: {python} tools/ops/ci_check.py)")
    ap.add_argument("--no-ci", action="store_true", help="run only the probes")
    ap.add_argument("--land", action="store_true", help="fast-forward main when every check is green (default: verify only)")
    ap.add_argument("--fail-fast", action="store_true", help="stop at the first failing check")
    ap.add_argument("--no-auto-rebase", "--no-replay", dest="no_auto_rebase", action="store_true",
                    help="never replay a slice on a main that moved (even through documentation only): every divergence is needs-rebase "
                         "for the author. --no-replay is the author's name for the same opt-out")
    ap.add_argument("--no-replay-code", dest="replay_code", action="store_false",
                    help="replay a slice over documentation drift only (the rule before Z-229): any drift through code is needs-rebase")
    ap.add_argument("--replay-code", dest="replay_code", action="store_true", help="the default since Z-229 (accepted so older command lines keep working): "
                    "a slice is replayed over code that main gained when that code touches none of the slice's paths; the replayed head "
                    "is the one verified, and verified again (up to --max-rounds) when main moves through code while the checks run")
    ap.add_argument("--max-rounds", type=int, default=2, help="how many times the checks may run on a head because main kept moving through "
                                                                "code (default 2)")
    ap.set_defaults(replay_code=True)
    ap.add_argument("--keep", action="store_true", help="keep the verification worktree")
    ap.add_argument("--link-node-modules", action="store_true", help="accepted so older command lines keep working: the shared "
                                                                      "frontend/node_modules is linked into every verification worktree "
                                                                      "since Z-233")
    ap.add_argument("--no-link-node-modules", action="store_true", help="link frontend/node_modules only when the slice touches "
                                                                         "frontend/ (the rule before Z-233)")
    ap.add_argument("--timeout", type=float, default=900.0, help="seconds per check (default 900); the seconds a check was held back by "
                                                                  "the GPU queue do not count (Z-228)")
    ap.add_argument("--no-yield", action="store_true", help="run the checks without the GPU queue guard (Z-228: by default a live lease or a "
                                                             "queued job freezes the check's process tree until both are gone)")
    ap.add_argument("--yield-max-wait", type=float, default=7200.0, metavar="SECONDS",
                    help="the most seconds one check may be held in all; past it the check is stopped and the verdict is an error (default 7200)")
    ap.add_argument("--yield-poll", type=float, default=1.0, metavar="SECONDS", help="seconds between looks at the lease and the queue (default 1)")
    ap.add_argument("--yield-temp", default=None, help="the directory holding gpu.lock and gpu_jobs/ (default: Temp/ of the checkout --repo "
                                                        "belongs to, or $ZETHUS_GPU_TEMP)")
    ap.add_argument("--main", default="main")
    ap.add_argument("--repo", default=str(DEFAULT_REPO))
    ap.add_argument("--work-root", default=None, help="where verification worktrees are cut (default Temp/worktrees/_land)")
    ap.add_argument("--temp", default=None, help="TEMP/TMP for the checks (default <repo>/Temp)")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    return land(parse(argv))


if __name__ == "__main__":
    sys.exit(main())

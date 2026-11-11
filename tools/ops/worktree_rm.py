#!/usr/bin/env python
"""Remove git worktrees without letting git follow a junction into shared data (Z-285; Argon msg-103 accepted this helper).

    python tools/ops/worktree_rm.py z267-shard1 Temp/worktrees/z285-worktree-rm [--force] [--dry-run] [--json]
    python tools/ops/worktree_rm.py --audit [WORKTREE ...]
    python tools/ops/worktree_rm.py --guard [WORKTREE ...]

Why it exists. Git for Windows 2.50.1 follows a directory junction inside a worktree when it removes the tree, and empties what the
junction points at, with `--force` and without it. The shared `Temp\\build` died that way on 2026-11-01 (03:52): a landed lane
worktree carried `Temp\\build -> S:\\Zethus\\Temp\\build`. A directory symlink is not followed. A junction whose target is gone makes git
stop half way (`error: failed to delete ... Directory not empty`) and leave the tree behind. A recursive listing does not see what a
junction holds, so nothing looks wrong until the target is empty. `land.py` unlinks every junction before it removes a runner worktree
(Z-284); this is the same rule for a hand at a lane worktree.

What it does for each worktree named (a path, or a bare name under `<main worktree>/Temp/worktrees/`). Nothing is changed until every
refusal below has passed:
1. It refuses what is not a worktree registered with the repository (a plain directory is never deleted), the main worktree, a
   locked one, one the calling shell stands in, one that holds the main worktree, one whose root is itself a link, one with a
   directory it cannot list (a link inside could not be found), and one with a reparse point of a kind it does not unlink.
2. It finds every directory link (junction or directory symlink) to any depth, never entering one, and reads where each points
   and what the target holds (the entry names three levels down, at most 5000 of them: a fingerprint).
3. It refuses a tree with uncommitted or untracked changes (`git status`, in its normal mode, which does not enter an untracked
   directory) unless `--force`.
4. `--dry-run` stops here and says what it would do.
5. It unlinks every link (`rmdir` on a junction removes the junction and never its target), looks again, and gives git the tree
   only when no link is left. A link it cannot unlink stops the removal there, and the links already unlinked are listed with the
   `mklink` line that restores each.
6. `git worktree remove` (with `--force` only when asked for). When git stops with `failed to delete`, what is left is what git could
   not remove, and the rest is deleted by a walk that never enters a link (Python before 3.12 follows a junction in `shutil.rmtree`);
   then the registration is dropped. Any other git refusal is reported and nothing more is deleted: the helper does not go round
   git's own checks.
7. It compares every target with what it held before. A target that lost an entry it held, or vanished, is reported as damaged
   and the exit code is 1; a loss is read again for two seconds before it is believed (a build running beside the removal may be
   relinking a file), and an entry that is new, or a file that was rewritten, is not a loss. A target inside the removed worktree
   went with it by design.

`--audit` only reads: every registered worktree (or the ones named) with its branch or head, whether it is locked or its directory is
gone, its uncommitted changes, and every link with where it points. Run it before removing anything by hand. The main worktree is
listed and not scanned (the other worktrees live inside it).

`--guard` is the launch-time refusal on its own (Z-535): it scans and changes nothing. It exits 1 and names every reparse point in
each tree named, with the target it points at and what that target holds, so a caller that is about to delete a tree - a launcher, a
cleanup script, a person - sees the junction BEFORE any removal runs. It exits 0 only for a tree with no reparse point at all, or for a
tree that is not on disk. It never unlinks a link and never removes a tree: unlinking is the removal path's job (see step 5), done one
link at a time with the target's fingerprint compared before and after. Exit 2 as above for a wrong repository or argument.

Exit codes: 0 every worktree named was removed (with `--dry-run`: would be; with `--audit`: every name was a registered worktree), 1 one
was refused or failed or left a target damaged (or a name is not a registered worktree), 2 the repository or the arguments are wrong. `--json` writes one document (schema `zethus.worktree_rm/1`) and nothing
else to stdout.
"""
from __future__ import annotations

import argparse
import json
import os
import stat
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

SCHEMA = "zethus.worktree_rm/1"
DEFAULT_REPO = Path(__file__).resolve().parent.parent.parent
REPARSE_POINT = 0x400                  # FILE_ATTRIBUTE_REPARSE_POINT
DIRECTORY = 0x10                       # FILE_ATTRIBUTE_DIRECTORY
IO_REPARSE_TAG_SYMLINK = getattr(stat, "IO_REPARSE_TAG_SYMLINK", 0xA000000C)
IO_REPARSE_TAG_MOUNT_POINT = getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", 0xA0000003)
FINGERPRINT_DEPTH = 3                  # levels of a target's listing that its fingerprint holds (Temp\build\<tree>\bin\<file> is the third)
FINGERPRINT_CAP = 5000                 # entries; node_modules is past it at the third level, and the levels listed in full are the ones compared
RECHECK_DELAYS = (0.5, 1.5)            # seconds to wait before a loss is read again, twice (a build beside the removal may be relinking)
DIRTY_SHOWN = 8
GIT_REMOVE_PARTIAL = "failed to delete"     # git's own words when it began deleting and could not finish


# ------------------------------------------------------------------------------------------------- git and the registry
def git(repo: Path, *args: str, optional_locks: bool = True) -> subprocess.CompletedProcess:
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0", LC_ALL="C")
    cmd = ["git"] + ([] if optional_locks else ["--no-optional-locks"]) + ["-C", str(repo), *args]
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)


@dataclass
class Worktree:
    path: Path
    head: str = ""
    branch: str = ""
    detached: bool = False
    locked: str | None = None
    prunable: str | None = None
    is_main: bool = False

    @property
    def label(self) -> str:
        if self.branch:
            return self.branch.replace("refs/heads/", "", 1)
        return f"detached {self.head[:7]}" if self.head else "no head"


def list_worktrees(repo: Path) -> list[Worktree]:
    """`git worktree list --porcelain`; the first entry is the main worktree."""
    proc = git(repo, "worktree", "list", "--porcelain", optional_locks=False)
    if proc.returncode != 0:
        raise RuntimeError(f"git worktree list failed ({proc.returncode}): {proc.stderr.strip()[:300]}")
    entries: list[Worktree] = []
    current: Worktree | None = None
    for line in proc.stdout.splitlines() + [""]:
        if not line.strip():
            if current is not None:
                entries.append(current)
                current = None
            continue
        key, _, value = line.partition(" ")
        if key == "worktree":
            current = Worktree(path=Path(value))
        elif current is None:
            continue
        elif key == "HEAD":
            current.head = value
        elif key == "branch":
            current.branch = value
        elif key == "detached":
            current.detached = True
        elif key == "locked":
            current.locked = value                 # "" when git holds no reason
        elif key == "prunable":
            current.prunable = value
    if entries:
        entries[0].is_main = True
    return entries


def norm(path) -> str:
    """A path as it compares: absolute, case-folded on Windows, no link followed."""
    return os.path.normcase(os.path.abspath(str(path)))


def is_within(path, parent) -> bool:
    a, b = norm(path), norm(parent)
    try:
        return os.path.commonpath([a, b]) == b
    except ValueError:                             # another drive
        return False


def resolve_worktree(arg: str, entries: list[Worktree], main: Worktree) -> Worktree | None:
    """`arg` is a path (absolute, or relative to the working directory or to the main worktree) or a bare name under Temp/worktrees/."""
    given = Path(arg)
    candidates = [given] if given.is_absolute() else [Path.cwd() / given, main.path / given]
    if not given.is_absolute() and len(given.parts) == 1:
        candidates.append(main.path / "Temp" / "worktrees" / given)
    for candidate in candidates:
        for entry in entries:
            if norm(candidate) == norm(entry.path):
                return entry
    return None


# ------------------------------------------------------------------------------------------------- links
def dir_link_kind(path, entry: os.DirEntry | None = None) -> str | None:
    """'junction', 'symlink', 'other' (a directory reparse point of another kind) or None, read without following the path."""
    try:
        st = entry.stat(follow_symlinks=False) if entry is not None else os.stat(path, follow_symlinks=False)
    except OSError:
        return None
    attrs = getattr(st, "st_file_attributes", None)
    if attrs is None:                              # not Windows: a symlink is the only link
        return "symlink" if stat.S_ISLNK(st.st_mode) else None
    if not (attrs & REPARSE_POINT and attrs & DIRECTORY):
        return None
    tag = getattr(st, "st_reparse_tag", None)
    if tag == IO_REPARSE_TAG_SYMLINK:
        return "symlink"
    if tag == IO_REPARSE_TAG_MOUNT_POINT or tag is None:
        return "junction"
    return "other"


@dataclass
class Link:
    path: Path
    rel: str
    kind: str
    target: str
    target_present: bool
    before: Fingerprint | None = None
    unlinked: bool = False
    state: str = "not_checked"           # intact | damaged | vanished | inside_worktree | absent_before | not_checked
    state_detail: str = ""


def link_target(path: Path) -> str:
    try:
        raw = os.readlink(path)
    except OSError:
        return ""
    for prefix in ("\\\\?\\UNC\\", "\\\\?\\"):
        if raw.startswith(prefix):
            return ("\\\\" + raw[len(prefix):]) if prefix.endswith("UNC\\") else raw[len(prefix):]
    return raw


def make_link(root: Path, path: Path, kind: str) -> Link:
    target = link_target(path)
    resolved = target if os.path.isabs(target) else os.path.join(os.path.dirname(path), target)
    return Link(path=path, rel=os.path.relpath(path, root), kind=kind, target=target, target_present=bool(target) and os.path.isdir(resolved))


def links_under(root: Path) -> tuple[list[Link], list[str]]:
    """Every directory link under `root`, to any depth, and the directories that could not be listed (a link inside one is unknown).
    A link is recorded and never entered: a walk that follows a junction (os.walk does) lists the shared folder it points at."""
    found: list[Link] = []
    unreadable: list[str] = []
    stack = [str(root)]
    while stack:
        here = stack.pop()
        try:
            with os.scandir(here) as scan:
                entries = sorted(scan, key=lambda e: e.name)
        except OSError as exc:
            unreadable.append(f"{here}: {exc}")
            continue
        for entry in entries:
            kind = dir_link_kind(entry.path, entry)
            if kind is not None:
                found.append(make_link(root, Path(entry.path), kind))
            elif entry.is_dir(follow_symlinks=False):
                stack.append(entry.path)
    return sorted(found, key=lambda link: link.rel), unreadable


@dataclass
class Fingerprint:
    """What a link's target held: the entry names of each level, links shown and never entered."""
    levels: list[list[str]]
    complete: int                        # how many levels are listed in full; the cap can cut the deepest one short

    @property
    def count(self) -> int:
        return sum(len(names) for names in self.levels)


def fingerprint(path) -> Fingerprint | None:
    """What a link's target holds, cheaply: the entry names `FINGERPRINT_DEPTH` levels down, one level at a time, at most
    `FINGERPRINT_CAP` entries (the cap cuts the deepest level it reaches, and `complete` says so). None when `path` is not a directory.
    It is a tripwire for a target that was emptied or lost entries, not a checksum: file sizes are not read, because a build running
    beside the removal rewrites files and adds new ones, and that is not damage."""
    if not os.path.isdir(path):
        return None
    levels: list[list[str]] = []
    frontier = [str(path)]
    total = 0
    complete = FINGERPRINT_DEPTH
    for depth in range(FINGERPRINT_DEPTH):
        names: list[str] = []
        children: list[str] = []
        cut = False
        for directory in frontier:
            try:
                with os.scandir(directory) as scan:
                    entries = sorted(scan, key=lambda e: e.name)
            except OSError:
                names.append(os.path.relpath(directory, path).replace("\\", "/") + "?")
                continue
            for entry in entries:
                if total >= FINGERPRINT_CAP:
                    cut = True
                    break
                rel = os.path.relpath(entry.path, path).replace("\\", "/")
                if dir_link_kind(entry.path, entry) is not None:
                    names.append(rel + "@")
                elif entry.is_dir(follow_symlinks=False):
                    names.append(rel + "/")
                    children.append(entry.path)
                else:
                    names.append(rel)
                total += 1
            if cut:
                break
        levels.append(names)
        if cut:
            complete = depth
            break
        frontier = children
        if not frontier:
            break
    return Fingerprint(levels, complete)


def lost_entries(before: Fingerprint, after: Fingerprint | None) -> list[str] | None:
    """The names the target held and no longer does, over the levels both listings hold in full. None when the target is gone.
    A name that is new, or a file that was rewritten, is not a loss."""
    if after is None:
        return None
    gone: list[str] = []
    for depth in range(min(before.complete, after.complete)):
        now = set(after.levels[depth]) if depth < len(after.levels) else set()
        gone.extend(name for name in (before.levels[depth] if depth < len(before.levels) else []) if name not in now)
    return gone


def reread_target(before: Fingerprint, target: str) -> tuple[str, str]:
    """('intact', '') or ('damaged' | 'vanished', what is missing). A loss is read again after a pause or two before it is believed: a
    build running beside the removal may be relinking a file the target held a moment ago."""
    gone: list[str] | None = []
    for delay in (0.0, *RECHECK_DELAYS):
        if delay:
            time.sleep(delay)
        gone = lost_entries(before, fingerprint(target))
        if gone is not None and not gone:
            return "intact", ""
    if gone is None:
        return "vanished", f"the target is gone (it held {before.count} entr{'y' if before.count == 1 else 'ies'})"
    return "damaged", f"{len(gone)} of {before.count} entries gone ({', '.join(gone[:3])}{', ...' if len(gone) > 3 else ''})"


def unlink_link(path: Path) -> bool:
    """Remove the link itself. `rmdir` on a junction removes the junction and never touches its target; it fails on a directory that
    holds anything, so a path that was misread as a link cannot take a real tree with it."""
    if dir_link_kind(path) is None:
        return False
    try:
        os.rmdir(path)
    except OSError:
        try:
            os.unlink(path)
        except OSError:
            return False
    return not os.path.lexists(path)


def delete_tree_without_following(root: str, stuck: list[str]) -> None:
    """Delete `root` bottom-up. A link met on the way is unlinked and never entered. What cannot be deleted is appended to `stuck`."""
    if dir_link_kind(root) is not None:
        if not unlink_link(Path(root)):
            stuck.append(root)
        return
    try:
        with os.scandir(root) as scan:
            entries = list(scan)
    except OSError:
        stuck.append(root)
        return
    for entry in entries:
        if dir_link_kind(entry.path, entry) is not None or entry.is_dir(follow_symlinks=False):
            delete_tree_without_following(entry.path, stuck)
        else:
            try:
                os.unlink(entry.path)
            except OSError:
                try:
                    os.chmod(entry.path, stat.S_IWRITE)
                    os.unlink(entry.path)
                except OSError:
                    stuck.append(entry.path)
    try:
        os.rmdir(root)
    except OSError:
        if not stuck:
            stuck.append(root)


def recreate_line(link: Link) -> str:
    flag = "/D" if link.kind == "symlink" else "/J"
    return f'cmd /c mklink {flag} "{link.path}" "{link.target}"'


# ------------------------------------------------------------------------------------------------- one worktree
@dataclass
class Result:
    path: str
    label: str
    name: str = ""
    outcome: str = "pending"             # removed | would_remove | refused | failed | damaged
    reason: str = ""
    removed_by: str = ""                 # git | fallback | registration (the directory was already gone)
    links: list[Link] = field(default_factory=list)
    dirty: list[str] = field(default_factory=list)
    recreate: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.outcome in ("removed", "would_remove")

    def as_dict(self) -> dict:
        return {
            "path": self.path, "name": self.name, "label": self.label, "outcome": self.outcome, "reason": self.reason, "removed_by": self.removed_by,
            "links": [{"rel": l.rel, "path": str(l.path), "kind": l.kind, "target": l.target, "target_present": l.target_present,
                       "unlinked": l.unlinked, "target_state": l.state, "target_detail": l.state_detail,
                       "target_entries_before": None if l.before is None else l.before.count} for l in self.links],
            "dirty": self.dirty, "recreate": self.recreate,
        }


def dirty_entries(worktree: Path) -> tuple[list[str], str | None]:
    """Uncommitted and untracked changes as `XY path`, in git's normal mode (an untracked directory is one entry, never entered)."""
    proc = git(worktree, "status", "--porcelain=v1", "-z", "--untracked-files=normal", "--ignore-submodules=none", optional_locks=False)
    if proc.returncode != 0:
        return [], f"git status failed ({proc.returncode}): {proc.stderr.strip()[:200]}"
    tokens = proc.stdout.split("\0")
    out: list[str] = []
    i = 0
    while i < len(tokens):
        token = tokens[i]
        i += 1
        if len(token) < 4:
            continue
        out.append(f"{token[:2]} {token[3:]}")
        if "R" in token[:2] or "C" in token[:2]:      # a rename carries its source as the next token
            i += 1
    return out, None


def git_remove(main: Path, path: Path, force: bool) -> subprocess.CompletedProcess:
    return git(main, "worktree", "remove", *(["--force"] if force else []), str(path))


def refuse(result: Result, reason: str) -> Result:
    result.outcome, result.reason = "refused", reason
    return result


def fail(result: Result, reason: str, unlinked: list[Link]) -> Result:
    result.outcome, result.reason = "failed", reason
    result.recreate = [recreate_line(link) for link in unlinked]
    return result


def remove_one(entry: Worktree, main: Worktree, *, force: bool, dry_run: bool) -> Result:
    result = Result(path=str(entry.path), label=entry.label, name=entry.path.name)
    path = entry.path
    if entry.is_main:
        return refuse(result, "it is the main worktree of this repository")
    if entry.locked is not None:
        return refuse(result, f"it is locked ({entry.locked or 'no reason given'}); `git worktree unlock` it first if it should go")
    if is_within(Path.cwd(), path):
        return refuse(result, "the working directory is inside it; leave it first")
    if is_within(main.path, path):
        return refuse(result, "it holds the main worktree")
    if not path.exists() and dir_link_kind(path) is None:
        if dry_run:
            result.outcome, result.reason = "would_remove", "its directory is already gone; git drops the registration"
            return result
        proc = git_remove(main.path, path, True)
        still = any(norm(e.path) == norm(path) for e in list_worktrees(main.path))
        if proc.returncode != 0 or still:
            return fail(result, f"its directory is gone and git could not drop the registration: {proc.stderr.strip()[:200]}", [])
        result.outcome, result.removed_by, result.reason = "removed", "registration", "its directory was already gone"
        return result
    if dir_link_kind(path) is not None:
        return refuse(result, "its root is itself a link; nothing here removes through one")

    links, unreadable = links_under(path)
    result.links = links
    if unreadable:
        return refuse(result, f"{len(unreadable)} director{'y' if len(unreadable) == 1 else 'ies'} could not be listed, so a link inside could not be found: {unreadable[0]}")
    other = [l for l in links if l.kind == "other"]
    if other:
        return refuse(result, f"{other[0].rel} is a reparse point of a kind this helper does not unlink")
    seen: dict[str, Fingerprint | None] = {}
    for link in links:
        resolved = link.target if os.path.isabs(link.target) else os.path.join(os.path.dirname(link.path), link.target)
        if link.target and is_within(resolved, path):
            link.state, link.state_detail = "inside_worktree", "target inside this worktree, goes with it"
            continue
        if not link.target_present:
            link.state = "absent_before"
            continue
        key = norm(resolved)
        if key not in seen:
            seen[key] = fingerprint(resolved)
        link.before = seen[key]

    if force:
        result.dirty = []
    else:
        dirty, why = dirty_entries(path)
        result.dirty = dirty
        if why:
            return refuse(result, why)
        if dirty:
            shown = ", ".join(f'"{d}"' for d in dirty[:DIRTY_SHOWN]) + (f", and {len(dirty) - DIRTY_SHOWN} more" if len(dirty) > DIRTY_SHOWN else "")
            return refuse(result, f"{len(dirty)} uncommitted or untracked change{'s' if len(dirty) != 1 else ''} ({shown}); --force discards them")

    if dry_run:
        result.outcome = "would_remove"
        result.reason = f"would unlink {len(links)} link{'s' if len(links) != 1 else ''}, then run git worktree remove"
        return result

    unlinked: list[Link] = []
    for link in links:
        if not unlink_link(link.path):
            return fail(result, f"could not unlink {link.rel}; nothing was handed to git", unlinked)
        link.unlinked = True
        unlinked.append(link)
    leftover, unreadable = links_under(path)
    if leftover or unreadable:
        what = leftover[0].rel if leftover else unreadable[0]
        return fail(result, f"a link is still there after unlinking ({what}); nothing was handed to git", unlinked)

    proc = git_remove(main.path, path, force)
    if proc.returncode == 0 and not path.exists():
        result.removed_by = "git"
    elif GIT_REMOVE_PARTIAL in proc.stderr and path.exists():
        again, unreadable = links_under(path)
        if again or unreadable:
            return fail(result, f"git stopped part way and a link is in what is left ({(again[0].rel if again else unreadable[0])}); not deleting further", unlinked)
        stuck: list[str] = []
        delete_tree_without_following(str(path), stuck)
        if stuck or path.exists():
            return fail(result, f"git stopped part way ({proc.stderr.strip()[:160]}) and {len(stuck) or 1} path(s) could not be deleted, e.g. {(stuck or [str(path)])[0]}", unlinked)
        drop = git_remove(main.path, path, True)
        if drop.returncode != 0 or any(norm(e.path) == norm(path) for e in list_worktrees(main.path)):
            return fail(result, f"the directory is gone but git could not drop the registration: {drop.stderr.strip()[:200]}", unlinked)
        result.removed_by = "fallback"
    else:
        return fail(result, f"git worktree remove refused ({proc.returncode}): {proc.stderr.strip()[:300] or 'no message'}", unlinked)

    damaged = []
    for link in links:
        if link.before is None or link.state in ("inside_worktree", "absent_before"):
            continue
        resolved = link.target if os.path.isabs(link.target) else os.path.join(os.path.dirname(link.path), link.target)
        link.state, link.state_detail = reread_target(link.before, resolved)
        if link.state != "intact":
            damaged.append(link)
    if damaged:
        result.outcome = "damaged"
        result.reason = "; ".join(f"{l.rel} -> {l.target}: {l.state_detail}" for l in damaged)
        return result
    result.outcome = "removed"
    return result


# ------------------------------------------------------------------------------------------------- reporting
def result_lines(result: Result) -> list[str]:
    tag = {"removed": "removed", "would_remove": "would remove", "refused": "refused", "failed": "FAILED", "damaged": "TARGET DAMAGED"}[result.outcome]
    head = f"[{tag}] {result.name}" + (f" ({result.label})" if result.label else "")
    if result.outcome == "removed":
        n = sum(1 for l in result.links if l.unlinked)
        kept = sum(1 for l in result.links if l.state == "intact")
        head += f": {n} link{'s' if n != 1 else ''} unlinked" + (f", {kept} target{'s' if kept != 1 else ''} intact" if n else "") + (f", {result.reason}" if result.reason else "") \
            + (" (git left some of it; the rest was deleted without entering a link)" if result.removed_by == "fallback" else "")
    elif result.reason:
        head += f": {result.reason}"
    lines = [head]
    for link in result.links:
        note = {"intact": "target intact", "damaged": "TARGET DAMAGED", "vanished": "TARGET GONE"}.get(link.state, link.state_detail)
        lines.append(f"    {link.rel} -> {link.target or '?'}  ({link.kind}{'' if link.target_present else ', target missing'}{', ' + note if note else ''})")
    if result.recreate:
        lines.append("    to put back a link that was unlinked:")
        lines.extend(f"      {line}" for line in result.recreate)
    return lines


def audit_one(entry: Worktree) -> dict:
    row = {"path": str(entry.path), "label": entry.label, "main": entry.is_main, "locked": entry.locked, "prunable": entry.prunable,
           "directory_present": entry.path.exists(), "links": [], "dirty": None, "scanned": False, "problems": []}
    if entry.is_main or not entry.path.exists():
        return row
    links, unreadable = links_under(entry.path)
    row["scanned"] = True
    row["links"] = [{"rel": l.rel, "kind": l.kind, "target": l.target, "target_present": l.target_present} for l in links]
    row["problems"] = unreadable
    dirty, why = dirty_entries(entry.path)
    row["dirty"] = dirty if not why else None
    if why:
        row["problems"].append(why)
    return row


def guard_one(entry: Worktree) -> dict:
    """The launch-time refusal (Z-535): reads only, unlinks nothing. `refused` is true when the tree holds a reparse point, or a
    directory that could not be listed (a link inside it could not be found), or its root is itself a link."""
    row = {"path": str(entry.path), "label": entry.label, "main": entry.is_main, "directory_present": entry.path.exists(),
           "refused": False, "reason": "", "links": [], "problems": []}
    if entry.is_main:
        return row
    if not entry.path.exists() and dir_link_kind(entry.path) is None:
        return row                                     # its directory is already gone: nothing to walk into
    if dir_link_kind(entry.path) is not None:
        row["refused"], row["reason"] = True, "its root is itself a link; nothing removes through one"
        return row
    links, unreadable = links_under(entry.path)
    row["links"] = [{"rel": l.rel, "kind": l.kind, "target": l.target, "target_present": l.target_present,
                     "target_entries": (fingerprint(link_target_resolved(l)).count if l.target_present else None)} for l in links]
    row["problems"] = unreadable
    if unreadable:
        row["refused"] = True
        row["reason"] = f"{len(unreadable)} director{'y' if len(unreadable) == 1 else 'ies'} could not be listed, so a link inside could not be found: {unreadable[0]}"
    elif links:
        row["refused"] = True
        row["reason"] = f"holds {len(links)} reparse point{'s' if len(links) != 1 else ''}; unlink {'them' if len(links) != 1 else 'it'} one at a time before removing"
    return row


def link_target_resolved(link: Link) -> str:
    target = link.target
    return target if os.path.isabs(target) else os.path.join(os.path.dirname(link.path), target)


def guard_lines(row: dict) -> list[str]:
    name = Path(row["path"]).name
    if not row["directory_present"]:
        return [f"[clear] {name}: not on disk, nothing to walk into"]
    if row["main"]:
        return [f"[clear] {name}: main worktree, not scanned"]
    if not row["refused"]:
        return [f"[clear] {name}: no reparse point"]
    bits = [f"[REFUSED] {name} ({row['label']}): {row['reason']}"]
    for link in row["links"]:
        held = "" if link["target_entries"] is None else f", target holds {link['target_entries']} entries"
        bits.append(f"    {link['rel']} -> {link['target'] or '?'}  ({link['kind']}{'' if link['target_present'] else ', target missing'}{held})")
    bits.extend(f"    problem: {p}" for p in row["problems"])
    return bits


def audit_lines(row: dict) -> list[str]:
    name = Path(row["path"]).name
    bits = [row["label"]]
    if row["main"]:
        bits.append("main worktree, not scanned")
    if row["locked"] is not None:
        bits.append("locked" + (f": {row['locked']}" if row["locked"] else ""))
    if not row["directory_present"]:
        bits.append("DIRECTORY GONE")
    if row["scanned"]:
        bits.append(f"{len(row['links'])} link{'s' if len(row['links']) != 1 else ''}")
        if row["dirty"] is not None:
            bits.append(f"{len(row['dirty'])} change{'s' if len(row['dirty']) != 1 else ''}")
    lines = [f"{name}  ({'; '.join(bits)})  {row['path']}"]
    for link in row["links"]:
        lines.append(f"    {link['rel']} -> {link['target'] or '?'}  ({link['kind']}{'' if link['target_present'] else ', target missing'})")
    lines.extend(f"    problem: {p}" for p in row["problems"])
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Remove git worktrees without letting git follow a junction (Z-285).",
                                     epilog="exit codes: 0 done, 1 something refused, failed or left a target damaged, 2 wrong repository or arguments")
    parser.add_argument("worktrees", nargs="*", help="a worktree path, or a bare name under <main worktree>/Temp/worktrees/")
    parser.add_argument("--repo", default=str(DEFAULT_REPO), help="a worktree of the repository (default: the one this file is in)")
    parser.add_argument("--audit", action="store_true", help="read only: every registered worktree (or the ones named) with its links and changes")
    parser.add_argument("--guard", action="store_true", help="read only, nothing unlinked: exit 1 and name every reparse point in the trees named (the launch-time refusal, Z-535)")
    parser.add_argument("--dry-run", action="store_true", help="say what would be unlinked and removed, change nothing")
    parser.add_argument("--force", action="store_true", help="remove a tree that has uncommitted or untracked changes (git's --force)")
    parser.add_argument("--json", action="store_true", help="one JSON document on stdout, nothing else")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):        # a path the console cannot encode must not end the run after the removal
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")

    def say(text: str = "") -> None:
        if not args.json:
            print(text, flush=True)

    if not args.audit and not args.guard and not args.worktrees:
        print("worktree_rm: name at least one worktree (or use --audit)", file=sys.stderr)
        return 2
    repo = Path(args.repo)
    try:
        entries = list_worktrees(repo)
    except (RuntimeError, OSError) as exc:
        print(f"worktree_rm: {repo} is not a usable git repository: {exc}", file=sys.stderr)
        return 2
    if not entries:
        print(f"worktree_rm: {repo} lists no worktree", file=sys.stderr)
        return 2
    main_entry = entries[0]

    chosen: list[Worktree] = []
    unknown: list[str] = []
    for arg in args.worktrees:
        entry = resolve_worktree(arg, entries, main_entry)
        if entry is None:
            unknown.append(arg)
        elif all(norm(entry.path) != norm(c.path) for c in chosen):
            chosen.append(entry)

    report: dict = {"schema": SCHEMA, "repo": str(repo), "main_worktree": str(main_entry.path), "mode": "guard" if args.guard else ("audit" if args.audit else ("dry-run" if args.dry_run else "remove")),
                    "force": args.force}
    code = 0
    if args.guard:
        rows = [guard_one(e) for e in (chosen if args.worktrees else entries)]
        report["worktrees"] = rows
        report["unknown"] = unknown
        for row in rows:
            for line in guard_lines(row):
                say(line)
        for arg in unknown:
            say(f"[unknown] {arg}: not a worktree registered with {repo}")
        refused = sum(1 for row in rows if row["refused"])
        say(f"worktree_rm guard: {len(rows) - refused} clear, {refused} refused (nothing was unlinked or removed)")
        code = 1 if refused or unknown else 0
    elif args.audit:
        rows = [audit_one(e) for e in (chosen if args.worktrees else entries)]
        report["worktrees"] = rows
        report["unknown"] = unknown
        for row in rows:
            for line in audit_lines(row):
                say(line)
        for arg in unknown:
            say(f"[unknown] {arg}: not a worktree registered with {repo}")
        code = 1 if unknown else 0
    else:
        results: list[Result] = []
        for arg in unknown:
            results.append(Result(path=arg, label="", name=arg, outcome="refused",
                                  reason=f"not a worktree registered with {repo}; a directory git does not know is never deleted"))
        for entry in chosen:
            results.append(remove_one(entry, main_entry, force=args.force, dry_run=args.dry_run))
        for res in results:
            for line in result_lines(res):
                say(line)
        counts: dict[str, int] = {}
        for res in results:
            counts[res.outcome] = counts.get(res.outcome, 0) + 1
        say("worktree_rm: " + (", ".join(f"{n} {name.replace('_', ' ')}" for name, n in sorted(counts.items())) or "nothing named"))
        report["results"] = [r.as_dict() for r in results]
        code = 0 if all(r.ok for r in results) else 1
    report["exit"] = code
    if args.json:
        print(json.dumps(report, indent=2))
    return code


if __name__ == "__main__":
    sys.exit(main())

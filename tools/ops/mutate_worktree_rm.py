#!/usr/bin/env python
"""Mutation harness for tools/ops/worktree_rm.py (Z-285): does tools/ops/probe_worktree_rm.py notice each fault a removal helper can have?

Each mutant is a copy of the helper with one fault written into it (an `old` text that must occur exactly once, replaced by a `new`
one; a fault of two edits lists both). The probe is run against the copy (`--tool`), in a scratch of its own, and the verdict is read off
its output:

  KILLED       the probe exited non-zero and printed at least one [FAIL] row (a hang the probe's own timeouts ended is a FAIL row too)
  SURVIVED     the probe passed: the fault is not noticed
  CRASHED      the probe died without a [FAIL] row (the mutant does not even load, or the probe broke): not counted as killed
  NOT APPLIED  an anchor does not occur exactly once in the helper

The unmutated helper has to pass first (`baseline`), or nothing below means anything. Nothing here touches the real repository: every run
works in a throwaway repository under Temp/qa_scratch/worktree_rm_mut/.

    python tools/ops/mutate_worktree_rm.py [--only NAME,NAME] [--shard K/N] [--list] [--check-anchors] [--no-baseline] [--timeout S]

`--shard K/N` runs every N-th mutant starting at K (one scratch per shard, so shards can run side by side). Exit 0 when every mutant that
ran was killed, 1 otherwise.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
TOOL = ROOT / "tools" / "ops" / "worktree_rm.py"
PROBE = ROOT / "tools" / "ops" / "probe_worktree_rm.py"
BASE = ROOT / "Temp" / "qa_scratch" / "worktree_rm_mut"


def m(name: str, what: str, *edits: tuple[str, str]) -> tuple[str, str, list[tuple[str, str]]]:
    return (name, what, list(edits))


MUTANTS = [
    # ---- the incident itself, and the ways a scan can miss a link
    m("M01-links-never-unlinked", "the unlink loop runs over nothing (the rescan alone stands between git and the links)",
      ("    unlinked: list[Link] = []\n    for link in links:\n        if not unlink_link(link.path):",
       "    unlinked: list[Link] = []\n    for link in []:\n        if not unlink_link(link.path):")),
    m("M02-incident", "no unlink and no rescan: git is handed the tree with its links in it (what happened on 2026-11-01)",
      ("    unlinked: list[Link] = []\n    for link in links:\n        if not unlink_link(link.path):",
       "    unlinked: list[Link] = []\n    for link in []:\n        if not unlink_link(link.path):"),
      ("    if leftover or unreadable:\n        what = leftover[0].rel if leftover else unreadable[0]",
       "    if False:\n        what = leftover[0].rel if leftover else unreadable[0]")),
    m("M03-scan-not-recursive", "the scan lists the top level only: a link in a folder is not seen",
      ("            elif entry.is_dir(follow_symlinks=False):\n                stack.append(entry.path)\n    return sorted(found",
       "            elif False:\n                stack.append(entry.path)\n    return sorted(found")),
    m("M04-scan-enters-links", "the scan walks into every link it finds (what os.walk does with a junction), so a cycle never ends and a target is listed",
      ("                found.append(make_link(root, Path(entry.path), kind))\n            elif entry.is_dir(follow_symlinks=False):",
       "                found.append(make_link(root, Path(entry.path), kind))\n                stack.append(entry.path)\n            elif entry.is_dir(follow_symlinks=False):")),
    m("M05-symlink-not-a-link", "a directory symlink is not recognised as a link",
      ('    if tag == IO_REPARSE_TAG_SYMLINK:\n        return "symlink"',
       '    if tag == IO_REPARSE_TAG_SYMLINK:\n        return None')),
    m("M06-dangling-link-skipped", "a link whose target is gone is not listed (git then stops half way on it)",
      ("            kind = dir_link_kind(entry.path, entry)\n            if kind is not None:",
       "            kind = dir_link_kind(entry.path, entry)\n            if kind is not None and os.path.isdir(entry.path):")),
    m("M07-no-rescan", "after unlinking nothing looks again: a link that did not go (or came back) is handed to git",
      ("    if leftover or unreadable:\n        what = leftover[0].rel if leftover else unreadable[0]",
       "    if False:\n        what = leftover[0].rel if leftover else unreadable[0]")),
    m("M08-unlink-without-kind-check", "unlink_link no longer checks that the path is a link, so an empty real directory is removed by it",
      ("    if dir_link_kind(path) is None:\n        return False\n    try:\n        os.rmdir(path)",
       "    try:\n        os.rmdir(path)")),
    m("M09-unreadable-ignored", "a directory that cannot be listed is not a reason to stop (a link inside it is unknown)",
      ("    if unreadable:\n        return refuse(result, f\"{len(unreadable)} director",
       "    if False:\n        return refuse(result, f\"{len(unreadable)} director")),
    m("M10-other-reparse-unlinked", "a reparse point of a kind the helper knows nothing about is unlinked like a junction",
      ("    if other:\n        return refuse(result,", "    if False:\n        return refuse(result,")),
    # ---- what is refused
    m("M11-dirty-check-skipped", "a tree with uncommitted changes is removed without --force",
      ("    if force:\n        result.dirty = []\n    else:\n        dirty, why = dirty_entries(path)",
       "    if True:\n        result.dirty = []\n    else:\n        dirty, why = dirty_entries(path)")),
    m("M12-links-unlinked-before-dirty-check", "the links are unlinked first and the dirty check refuses afterwards (a refused run has changed the tree)",
      ("    if force:\n        result.dirty = []\n    else:\n        dirty, why = dirty_entries(path)",
       "    for link in links:\n        unlink_link(link.path)\n    if force:\n        result.dirty = []\n    else:\n        dirty, why = dirty_entries(path)")),
    m("M13-untracked-files-not-seen", "git status is asked for tracked changes only",
      ('"--untracked-files=normal"', '"--untracked-files=no"')),
    m("M14-status-failure-ignored", "a git status that fails is not a reason to refuse",
      ("        if why:\n            return refuse(result, why)", "        if False:\n            return refuse(result, why)")),
    m("M15-main-flag-removed", "the main worktree is never flagged as main",
      ("    if entries:\n        entries[0].is_main = True", "    if False:\n        entries[0].is_main = True")),
    m("M16-main-check-removed", "the main-worktree refusal is gone (only the 'holds the main worktree' rule is left)",
      ('    if entry.is_main:\n        return refuse(result, "it is the main worktree of this repository")',
       '    if False:\n        return refuse(result, "it is the main worktree of this repository")')),
    m("M17-holds-main-removed", "a worktree that holds the main one is not refused",
      ('    if is_within(main.path, path):\n        return refuse(result, "it holds the main worktree")',
       '    if False:\n        return refuse(result, "it holds the main worktree")')),
    m("M18-locked-removed", "a locked worktree is removed",
      ("    if entry.locked is not None:\n        return refuse(", "    if False:\n        return refuse(")),
    m("M19-cwd-check-removed", "a shell standing in the tree does not stop the removal",
      ("    if is_within(Path.cwd(), path):\n        return refuse(", "    if False:\n        return refuse(")),
    m("M20-root-link-allowed", "a worktree whose root is a link is not refused",
      ("    if dir_link_kind(path) is not None:\n        return refuse(result, \"its root is itself a link",
       "    if False:\n        return refuse(result, \"its root is itself a link")),
    m("M21-unregistered-removed", "a path git does not know is treated as a worktree and removed",
      ("        if entry is None:\n            unknown.append(arg)",
       "        if entry is None:\n            entry = Worktree(path=Path(arg))\n            chosen.append(entry)")),
    m("M22-unknown-name-accepted", "an unknown name is reported as something that would be removed",
      ('results.append(Result(path=arg, label="", name=arg, outcome="refused",',
       'results.append(Result(path=arg, label="", name=arg, outcome="would_remove",')),
    # ---- how git is called and what happens when it stops
    m("M23-fallback-after-any-refusal", "any git refusal is followed by the walk that deletes what is left (git's own checks are gone round)",
      ("    elif GIT_REMOVE_PARTIAL in proc.stderr and path.exists():", "    elif path.exists():")),
    m("M24-no-rescan-before-fallback", "the clean-up after a partial git removal does not look for a link first",
      ("        if again or unreadable:\n            return fail(", "        if False:\n            return fail(")),
    m("M25-fallback-follows-links", "the clean-up walk enters a link (shutil.rmtree before Python 3.12)",
      ("    if dir_link_kind(root) is not None:\n        if not unlink_link(Path(root)):\n            stuck.append(root)\n        return\n", "")),
    m("M26-fallback-gives-up-on-readonly", "the clean-up walk does not clear a read-only attribute",
      ("                    os.chmod(entry.path, stat.S_IWRITE)\n                    os.unlink(entry.path)\n                except OSError:\n                    stuck.append(entry.path)",
       "                    raise OSError('read-only')\n                except OSError:\n                    stuck.append(entry.path)")),
    m("M27-force-always-given-to-git", "git is always told --force",
      ('    return git(main, "worktree", "remove", *(["--force"] if force else []), str(path))',
       '    return git(main, "worktree", "remove", "--force", str(path))')),
    m("M28-force-never-given-to-git", "git is never told --force, so a forced removal of a dirty tree is refused by git",
      ('    return git(main, "worktree", "remove", *(["--force"] if force else []), str(path))',
       '    return git(main, "worktree", "remove", str(path))')),
    m("M29-force-always-on", "every removal is forced, whatever was asked",
      ("results.append(remove_one(entry, main_entry, force=args.force, dry_run=args.dry_run))",
       "results.append(remove_one(entry, main_entry, force=True, dry_run=args.dry_run))")),
    m("M30-dry-run-acts", "--dry-run unlinks and removes",
      ("    if dry_run:\n        result.outcome = \"would_remove\"\n        result.reason = f\"would unlink",
       "    if False:\n        result.outcome = \"would_remove\"\n        result.reason = f\"would unlink")),
    # ---- the check afterwards
    m("M31-tripwire-off", "a target that lost entries is reported intact",
      ("        link.state, link.state_detail = reread_target(link.before, resolved)",
       "        link.state, link.state_detail = \"intact\", \"\"")),
    m("M32-targets-not-fingerprinted", "nothing is read from a target before the removal, so nothing can be compared after it",
      ("        link.before = seen[key]\n", "        link.before = None\n")),
    m("M33-damaged-reported-removed", "a damaged target is reported as a plain removal",
      ('        result.outcome = "damaged"\n', '        result.outcome = "removed"\n')),
    m("M34-damaged-counts-as-ok", "a damaged target does not move the exit code",
      ('        return self.outcome in ("removed", "would_remove")', '        return self.outcome in ("removed", "would_remove", "damaged")')),
    m("M35-additions-read-as-losses", "an entry that is new in the target (a build running beside the removal) counts as a loss",
      ("        gone.extend(name for name in (before.levels[depth] if depth < len(before.levels) else []) if name not in now)",
       "        gone.extend(set(before.levels[depth] if depth < len(before.levels) else []) ^ now)")),
    m("M36-fingerprint-too-shallow", "the fingerprint stops at the first level",
      ("FINGERPRINT_DEPTH = 3 ", "FINGERPRINT_DEPTH = 1 ")),
    m("M48-cap-ignored-by-the-comparison", "a level the cap cut short is compared as if it were whole (entries pushed past the cap read as lost)",
      ("    for depth in range(min(before.complete, after.complete)):", "    for depth in range(FINGERPRINT_DEPTH):")),
    m("M49-loss-believed-at-first-sight", "a missing entry is believed at the first look, with no second one after a pause",
      ("    for delay in (0.0, *RECHECK_DELAYS):", "    for delay in (0.0,):")),
    m("M50-vanished-target-reads-intact", "a target that is gone altogether reads as nothing lost",
      ("    if after is None:\n        return None\n    gone: list[str] = []", "    if after is None:\n        return []\n    gone: list[str] = []")),
    m("M37-inside-targets-fingerprinted", "a link whose target is inside the worktree is expected to survive it",
      ("        if link.target and is_within(resolved, path):", "        if False:")),
    m("M38-recreate-lines-dropped", "a failed run does not say how to put an unlinked link back",
      ("    result.recreate = [recreate_line(link) for link in unlinked]", "    result.recreate = []")),
    # ---- the batch, the names, the output
    m("M39-batch-stops-at-first-refusal", "the batch ends at the first worktree that is not removed",
      ("            results.append(remove_one(entry, main_entry, force=args.force, dry_run=args.dry_run))\n",
       "            results.append(remove_one(entry, main_entry, force=args.force, dry_run=args.dry_run))\n            if not results[-1].ok:\n                break\n")),
    m("M40-exit-zero-always", "the exit code is 0 whatever happened",
      ("        code = 0 if all(r.ok for r in results) else 1", "        code = 0")),
    m("M41-audit-unknown-ok", "--audit with a name that is no worktree exits 0",
      ("        code = 1 if unknown else 0", "        code = 0")),
    m("M42-same-worktree-twice", "a worktree named twice is processed twice",
      ("        elif all(norm(entry.path) != norm(c.path) for c in chosen):", "        else:")),
    m("M43-paths-case-sensitive", "paths are compared as written, not as Windows reads them",
      ("    return os.path.normcase(os.path.abspath(str(path)))", "    return os.path.abspath(str(path))")),
    m("M44-bare-name-not-looked-up", "a bare name is not looked for under Temp/worktrees/",
      ('        candidates.append(main.path / "Temp" / "worktrees" / given)', "        pass")),
    m("M45-audit-scans-main", "--audit walks the main worktree (and so every worktree inside it)",
      ("    if entry.is_main or not entry.path.exists():\n        return row", "    if not entry.path.exists():\n        return row")),
    m("M46-json-mixed-with-text", "--json also prints the human lines, so stdout is no longer one document",
      ("        if not args.json:\n            print(text, flush=True)", "        print(text, flush=True)")),
    m("M47-summary-without-target-count", "the one-line summary does not count the targets found intact",
      ("        kept = sum(1 for l in result.links if l.state == \"intact\")", "        kept = 0")),
    # ---- the launch-time guard (Z-535)
    m("M48-guard-never-refuses", "the guard reads the links and then says the tree is clear (the refusal is gone)",
      ("    elif links:\n        row[\"refused\"] = True\n        row[\"reason\"] = f\"holds {len(links)} reparse point",
       "    elif False:\n        row[\"refused\"] = True\n        row[\"reason\"] = f\"holds {len(links)} reparse point")),
    m("M49-guard-does-not-name-the-link", "a refused guard drops the link rows, so the junction is not named",
      ("    row[\"links\"] = [{\"rel\": l.rel, \"kind\": l.kind, \"target\": l.target, \"target_present\": l.target_present,",
       "    row[\"links\"] = [] if False else []\n    _ = [{\"rel\": l.rel, \"kind\": l.kind, \"target\": l.target, \"target_present\": l.target_present,")),
    m("M50-guard-unlinks-a-link", "the guard unlinks the link it refuses on (it must read only)",
      ("    links, unreadable = links_under(entry.path)\n    row[\"links\"] = [{\"rel\": l.rel",
       "    links, unreadable = links_under(entry.path)\n    [unlink_link(l.path) for l in links]\n    row[\"links\"] = [{\"rel\": l.rel")),
    m("M51-guard-clear-exit-zero", "a refusing guard still exits 0 (a launcher would go on to remove)",
      ("        code = 1 if refused or unknown else 0", "        code = 0")),
    m("M52-guard-unreadable-ignored", "a directory the guard cannot list is not a refusal",
      ("    if unreadable:\n        row[\"refused\"] = True", "    if False:\n        row[\"refused\"] = True")),
]


def apply(source: str, edits: list[tuple[str, str]]) -> tuple[str | None, str]:
    for old, new in edits:
        count = source.count(old)
        if count != 1:
            return None, f"anchor occurs {count} times: {old[:70]!r}"
        source = source.replace(old, new, 1)
    return source, ""


def run_one(name: str, edits: list[tuple[str, str]], text: str, scratch: Path, timeout: int) -> tuple[str, str, list[str], float]:
    mutated, why = apply(text, edits)
    if mutated is None:
        return "NOT APPLIED", why, [], 0.0
    folder = scratch / "copies" / name
    folder.mkdir(parents=True, exist_ok=True)
    copy = folder / "worktree_rm.py"
    copy.write_text(mutated, encoding="utf-8", newline="\n")
    started = time.time()
    try:
        proc = subprocess.run([sys.executable, str(PROBE), "--tool", str(copy), "--scratch", str(scratch / "run")], capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=timeout)
        out, code = proc.stdout + proc.stderr, proc.returncode
    except subprocess.TimeoutExpired as exc:
        out, code = ((exc.stdout or b"").decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")), -999
    seconds = time.time() - started
    fails = [line.split()[1] for line in out.splitlines() if line.startswith("[FAIL]")]
    if code == 0:
        return "SURVIVED", "", [], seconds
    if fails:
        return "KILLED", f"exit {code}", fails, seconds
    return "CRASHED", f"exit {code}, no [FAIL] row: {out.strip()[-200:]!r}", [], seconds


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default="", help="comma separated mutant names (or prefixes like M07)")
    parser.add_argument("--shard", default="1/1", help="K/N: every N-th mutant from K")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--check-anchors", action="store_true", help="only check that every anchor occurs exactly once")
    parser.add_argument("--no-baseline", action="store_true")
    parser.add_argument("--timeout", type=int, default=600, help="seconds one probe run may take (default 600)")
    args = parser.parse_args()
    names = [mutant[0] for mutant in MUTANTS]
    assert len(set(names)) == len(names), "duplicate mutant names"
    text = TOOL.read_text(encoding="utf-8")                  # universal newlines: the anchors are LF whatever the checkout is
    if args.list:
        for name, what, _ in MUTANTS:
            print(f"{name}  {what}")
        return 0
    if args.check_anchors:
        bad = 0
        for name, _what, edits in MUTANTS:
            mutated, why = apply(text, edits)
            if mutated is None:
                bad += 1
                print(f"[{name}] NOT APPLIED  {why}")
        print(f"anchors: {len(MUTANTS)} mutants checked, {bad} bad")
        return 1 if bad else 0
    k, n = (int(part) for part in args.shard.split("/"))
    chosen = MUTANTS[k - 1::n]
    wanted = [part.strip() for part in args.only.split(",") if part.strip()]
    if wanted:
        chosen = [mutant for mutant in MUTANTS if any(mutant[0] == w or mutant[0].startswith(w + "-") or mutant[0].startswith(w) for w in wanted)]
    scratch = BASE / f"shard{k}"
    scratch.mkdir(parents=True, exist_ok=True)
    print(f"shard {k}/{n}: {len(chosen)} mutants, started {time.strftime('%H:%M:%S')}", flush=True)
    if not args.no_baseline:
        proc = subprocess.run([sys.executable, str(PROBE), "--tool", str(TOOL), "--scratch", str(scratch / "run")], capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=args.timeout)
        print(f"[baseline] {'GREEN' if proc.returncode == 0 else 'RED'} (exit {proc.returncode})  {proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ''}", flush=True)
        if proc.returncode != 0:
            print(proc.stdout[-1500:])
            print("the unmutated helper does not pass its own probe; nothing below would mean anything")
            return 2
    killed = 0
    others: list[str] = []
    for name, what, edits in chosen:
        verdict, detail, fails, seconds = run_one(name, edits, text, scratch, args.timeout)
        shown = f" (exit {detail.split()[1].rstrip(',')}, {seconds:.0f} s; FAIL: {','.join(fails[:8])}{'...' if len(fails) > 8 else ''})" if verdict == "KILLED" else (f" ({detail})" if detail else "")
        print(f"[{name}] {verdict}{shown}  models: {what}", flush=True)
        if verdict == "KILLED":
            killed += 1
        else:
            others.append(name)
    print(f"mutants: {len(chosen)}, killed: {killed}, others: {others}")
    return 0 if not others else 1


if __name__ == "__main__":
    sys.exit(main())

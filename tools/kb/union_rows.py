#!/usr/bin/env python3
"""union_rows -- refresh the rows of OTHER lanes in this branch's BOARD.md from origin/main's BOARD.md, before a Kanboard sync.

Why (B-457): a lane branch is behind main by whole waves.  `kb sync-from-board --move` from a stale BOARD.md puts every card of
another lane back to the state the branch last saw (measured 2026-11-06 23:18: V-041, V-071, V-050 and 7 more cards were
moved back to a state their own lane had already replaced on main).  Main's version of a row of another lane is the newer
one; the branch's version is the newer one only for the lane that owns the branch.

Rules, by row id (a row is one line that starts with `| B-123 |`):
  * a row that only main has                      -> inserted after the row that comes before it on main
  * a row of another lane that differs            -> main's text wins
  * ... unless the branch's row is main's row plus the board keeper's `; finished: ... board keeper ...` line (kept)
  * a row of this lane (ids starting with --mine, default B and P) that differs -> the branch's row stays

`kb sync-from-board` checks the same thing itself (B-458, stale_vs_main): it refuses to run from a BOARD.md that still carries, in the
old text, rows that origin/main changed after the branch left it; this tool is the fix it asks for (`--force-stale` skips the check).

  python3 tools/kb/union_rows.py [dry|apply] [--board BOARD.md] [--main FILE | origin/main] [--mine B,P]
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys

ID = re.compile(r"^\|\s*([A-Z]-\d{3}[a-z]?)\s*\|")
KEEPER_MARK = re.compile(r"; finished: [^|]*board keeper[^|]*?(?= \|)")


def row_id(line: str) -> str | None:
    m = ID.match(line)
    return m.group(1) if m else None


def union(local_text: str, main_text: str, mine: tuple[str, ...] = ("B", "P")) -> tuple[str, dict]:
    """The branch's BOARD.md text with main's newer rows of other lanes; and what was done."""
    lines = local_text.split("\n")
    report: dict[str, list[str]] = {"added": [], "changed": [], "kept_mine": [], "kept_mark": []}
    index = {row_id(x): k for k, x in enumerate(lines) if row_id(x)}
    prev = None
    for line in main_text.split("\n"):
        rid = row_id(line)
        if not rid:
            continue
        if rid not in index:
            if prev in index:
                lines.insert(index[prev] + 1, line)
                index = {row_id(x): k for k, x in enumerate(lines) if row_id(x)}
                report["added"].append(rid)
        else:
            have = lines[index[rid]]
            if have != line:
                if rid[0] in mine:
                    report["kept_mine"].append(rid)
                elif KEEPER_MARK.sub("", have) == line:
                    report["kept_mark"].append(rid)
                else:
                    lines[index[rid]] = line
                    report["changed"].append(rid)
        prev = rid
    return "\n".join(lines), report


def stale_rows(local_text: str, base_text: str, main_text: str) -> list[str]:
    """Ids of rows that main changed after this branch left it, that this branch did not touch, and that it still carries in the old text.

    A sync from such a BOARD.md puts those cards back to the old state (B-458: the class behind the 23:18 incident of B-457,
    for every lane, not only the one that knew about union_rows).  Rows the branch itself changed are not stale (the lane that owns
    them is the newer writer); rows the branch already took over from main are not stale."""
    def rows(text: str) -> dict[str, str]:
        return {row_id(x): x for x in text.split("\n") if row_id(x)}
    local, base, main = rows(local_text), rows(base_text), rows(main_text)
    return [rid for rid, theirs in main.items() if rid in local and rid in base and base[rid] != theirs and local[rid] == base[rid]]


def _git(cwd: str, *args: str, timeout: int = 30) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", cwd, *args], capture_output=True, text=True, timeout=timeout)


def stale_vs_main(board_path: str, fetch: bool = True) -> tuple[list[str], str]:
    """(stale ids, why-not).  why-not is non-empty when git cannot say (no repository, the file is not tracked, no origin/main, the file is not on main): then the list is empty."""
    path = os.path.abspath(board_path)
    where = os.path.dirname(path)
    try:
        top = _git(where, "rev-parse", "--show-toplevel")
        if top.returncode != 0:
            return [], "not inside a git work tree"
        rel = os.path.relpath(path, top.stdout.strip())
        if _git(where, "ls-files", "--error-unmatch", rel).returncode != 0:
            return [], f"{rel} is not tracked in this repository"
        if fetch:
            _git(where, "fetch", "-q", "origin", "main", timeout=40)
        mb = _git(where, "merge-base", "HEAD", "origin/main")
        if mb.returncode != 0:
            return [], "no origin/main to compare with"
        base, main = _git(where, "show", f"{mb.stdout.strip()}:{rel}"), _git(where, "show", f"origin/main:{rel}")
        if base.returncode != 0 or main.returncode != 0:
            return [], f"{rel} is not on origin/main"
        return stale_rows(open(path, encoding="utf-8").read(), base.stdout, main.stdout), ""
    except (OSError, subprocess.TimeoutExpired) as e:
        return [], f"git did not answer ({e.__class__.__name__})"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", nargs="?", default="dry", choices=["dry", "apply"])
    ap.add_argument("--board", default="BOARD.md")
    ap.add_argument("--main", default="origin/main", help="a BOARD.md file, or origin/main (git fetch, then git show origin/main:BOARD.md)")
    ap.add_argument("--mine", default="B,P", help="id letters of this lane's rows (kept as they are)")
    a = ap.parse_args(argv)
    if a.main == "origin/main":
        subprocess.run(["git", "fetch", "-q", "origin", "main"], check=False)
        main_text = subprocess.run(["git", "show", "origin/main:BOARD.md"], capture_output=True, text=True, check=True).stdout
    else:
        main_text = open(a.main, encoding="utf-8").read()
    local = open(a.board, encoding="utf-8").read()
    new, rep = union(local, main_text, tuple(x.strip() for x in a.mine.split(",") if x.strip()))
    print(f"rows added from main {len(rep['added'])} {rep['added']}; other lanes' rows set to main's text {len(rep['changed'])} {rep['changed']}; "
          f"kept (this lane's rows) {len(rep['kept_mine'])}; kept (board keeper's finished: line) {len(rep['kept_mark'])}")
    if a.mode == "apply" and new != local:
        tmp = a.board + ".new"
        open(tmp, "w", encoding="utf-8").write(new)
        os.replace(tmp, a.board)
        print("written")
    return 0


if __name__ == "__main__":
    sys.exit(main())

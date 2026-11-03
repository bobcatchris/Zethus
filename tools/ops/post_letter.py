"""Z-368: post a letter to MAILBOX.md with the clock stamped by the tool, and print the hash it landed under.

The defect this exists for: a header time written from memory or from a deadline. Every one of this lane's five
wrong stamps tonight came from a human-style header typed by hand; a tool that reads the clock, composes the header
and refuses anything that does not start with `### [` removes the whole class (msg-133, msg-168, msg-172, msg-185).

What it does, in order:
  1. reads `--body` (the letter, without a header - or with one, which it refuses as a duplicate);
  2. composes `### [<from> -> <to>] <subject> (<yyyy-mm-dd HH:mm>)` from `datetime.now()`, the machine clock;
  3. **refuses** if the composed text does not start with `### [` or if the body carries its own header;
  4. appends it to `MAILBOX.md` and, unless `--no-commit`, commits the one file with a message that names the hash;
  5. prints the commit's short hash and the sha256 of the letter text, so a reader can check the bytes.

Usage:
  python tools/ops/post_letter.py --to "Argon (Lead Systems Architect)" --subject "..." --body Temp/letter.md
  python tools/ops/post_letter.py --to "..." --subject "..." --body Temp/letter.md --no-commit
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MAILBOX = ROOT / "MAILBOX.md"


def compose(from_who: str, to: str, subject: str, body: str, stamp: str) -> str:
    return f"\n---\n\n### [{from_who} -> {to}] {subject} ({stamp})\n\n{body.strip()}\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--from", dest="from_who", required=True,
                    help="the signing lane, e.g. 'ZCode-2 (Agent-Supervisor)'; required, because a default would sign another lane's letter as its author (a header correction on 2026-11-03 00:55 was exactly that)")
    ap.add_argument("--to", required=True)
    ap.add_argument("--subject", required=True)
    ap.add_argument("--body", required=True, help="the letter body, without a header")
    ap.add_argument("--no-commit", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="print the composed letter and stop")
    args = ap.parse_args()

    body_path = Path(args.body)
    body = body_path.read_text(encoding="utf-8")
    import re as _re
    if _re.search(r"^### \[", body, _re.MULTILINE):
        print("refused: the body already carries a `### [` header; pass only the letter text", file=sys.stderr)
        return 2
    # any `### ` line is a letter delimiter to the board's own index; a body that carries one splits the letter
    # into two entries, which is what happened to the Studio verdict's second read at 23:00
    if _re.search(r"^### ", body, _re.MULTILINE):
        print("refused: the body carries a line starting with `### ` (a board heading); use **bold** for sub-headings", file=sys.stderr)
        return 2
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    letter = compose(args.from_who, args.to, args.subject, body, stamp)
    if not letter.lstrip().startswith("---\n\n### [") and not letter.startswith("\n---\n\n### ["):
        print("refused: the composed letter does not start with a `### [` header", file=sys.stderr)
        return 2
    if args.dry_run:
        print(letter)
        return 0

    original = MAILBOX.read_text(encoding="utf-8")
    MAILBOX.write_text(original.rstrip("\n") + "\n" + letter, encoding="utf-8")
    digest = hashlib.sha256(letter.encode("utf-8")).hexdigest()

    if args.no_commit:
        print(f"[posted, not committed] stamp {stamp} | letter sha256 {digest[:16]}")
        return 0
    commit = subprocess.run(
        ["git", "-C", str(ROOT), "commit", "--only", "MAILBOX.md", "-m",
         f"mailbox: {args.from_who} -> {args.to}: {args.subject[:80]} ({stamp}, sha256 {digest[:16]})"],
        capture_output=True, text=True)
    if commit.returncode != 0:
        # a failed commit must not leave the mailbox changed silently
        MAILBOX.write_text(original, encoding="utf-8")
        print("refused at the commit: " + (commit.stderr or commit.stdout).strip()[:300], file=sys.stderr)
        return 3
    tip = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    print(f"[posted] stamp {stamp} | commit {tip} | letter sha256 {digest[:16]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

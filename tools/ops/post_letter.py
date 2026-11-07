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

    original_bytes = MAILBOX.read_bytes()  # bytes, for the restore paths: a codec must never decide what goes back
    original = original_bytes.decode("utf-8")
    # ---------------------------------------------------------------------------------------------------------------
    # Z-493: commit MY letter and nobody else's.
    #
    # `git commit --only MAILBOX.md` commits the working-tree file, so any other lane's letter sitting uncommitted at that
    # moment rides into this commit under this letter's name. It happened at 18:48 (ZCode-1's 18:52 letter landed inside my
    # commit) and again at 19:49 (the same lane's Z-492 table), and the mailbox is append-only so neither can be undone.
    #
    # So the blob is built rather than taken from the tree: HEAD's content plus this letter, and nothing else. Anyone else's
    # uncommitted lines are left exactly where they were - in the working tree, for their own post to commit.
    # BYTES, never text=True. On Windows `text=True` decodes git's stdout with the locale codec (cp1252 here), so every
    # non-ASCII byte in HEAD (em dash, ellipsis, multiplication sign, middle dot) comes back mangled and the blob that is
    # hashed is mojibake - the same defect that corrupted this file at 19:32, carried into the fix. Argon caught it in
    # a22bd84a at 19:56: a post through that version left 739 mojibake runs in HEAD for one commit. The probe was
    # ASCII-only, so it read 2/0 and missed it; QA's read 2/0 too. So: read bytes, write bytes, and never let a codec
    # decide what the mailbox says.
    head = subprocess.run(["git", "-C", str(ROOT), "show", "HEAD:MAILBOX.md"], capture_output=True)
    if head.returncode != 0:
        print("refused: cannot read HEAD:MAILBOX.md to build the commit blob: " + (head.stderr or b"").decode("utf-8", "replace").strip()[:200], file=sys.stderr)
        return 3
    head_bytes = head.stdout  # raw bytes: what the file will hold is what the blob is hashed from
    # The commit gets HEAD + this letter and nothing else.
    mine_bytes = head_bytes.rstrip(b"\n") + b"\n" + letter.encode("utf-8")
    blob = subprocess.run(["git", "-C", str(ROOT), "hash-object", "-w", "--stdin"], input=mine_bytes, capture_output=True)
    if blob.returncode != 0:
        print("refused: cannot write the blob: " + (blob.stderr or b"").decode("utf-8", "replace").strip()[:200], file=sys.stderr)
        return 3
    blob_sha = blob.stdout.decode("ascii").strip()
    # The WORKING TREE keeps everyone's bytes: HEAD, then this letter, then whatever another lane had already
    # appended and not committed. My first version wrote HEAD + letter alone, which silently deleted another lane's
    # uncommitted letter - the exact harm this change exists to prevent, and the probe caught it (foreign_still_in_tree
    # False) before it could run against the real mailbox.
    foreign_tail = original_bytes[len(head_bytes.rstrip(b"\n")):] if original_bytes.startswith(head_bytes.rstrip(b"\n")) else b""
    MAILBOX.write_bytes(mine_bytes + foreign_tail)
    digest = hashlib.sha256(letter.encode("utf-8")).hexdigest()

    if args.no_commit:
        print(f"[posted, not committed] stamp {stamp} | letter sha256 {digest[:16]}")
        return 0
    # The index guard: this script may stage MAILBOX.md and nothing else. Without it, a caller who had staged a file of
    # their own would have it committed under this letter's message - a quieter version of the same class of defect as
    # the sweep. Anything else in the index is refused before the commit, and the mailbox is put back.
    staged = subprocess.run(["git", "-C", str(ROOT), "diff", "--cached", "--name-only"], capture_output=True)
    others = [p for p in staged.stdout.decode("utf-8", "replace").splitlines() if p.strip() and p.strip() != "MAILBOX.md"]
    if others:
        MAILBOX.write_bytes(original_bytes)
        print("refused: the index already holds files this post must not commit: " + ", ".join(others[:5]), file=sys.stderr)
        return 4
    index = subprocess.run(["git", "-C", str(ROOT), "update-index", "--cacheinfo", f"100644,{blob_sha},MAILBOX.md"],
                           capture_output=True)
    if index.returncode != 0:
        MAILBOX.write_bytes(original_bytes)
        print("refused: cannot stage the letter's blob: " + (index.stderr or index.stdout).decode("utf-8", "replace").strip()[:200], file=sys.stderr)
        return 3
    commit = subprocess.run(
        ["git", "-C", str(ROOT), "commit", "-m",
         f"mailbox: {args.from_who} -> {args.to}: {args.subject[:80]} ({stamp}, sha256 {digest[:16]})"],
        capture_output=True)
    if commit.returncode != 0:
        # a failed commit must not leave the mailbox changed silently
        MAILBOX.write_bytes(original_bytes)
        print("refused at the commit: " + (commit.stderr or commit.stdout).decode("utf-8", "replace").strip()[:300], file=sys.stderr)
        return 3
    tip = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True).stdout.decode("ascii").strip()
    print(f"[posted] stamp {stamp} | commit {tip} | letter sha256 {digest[:16]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

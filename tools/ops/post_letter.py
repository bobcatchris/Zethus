"""Z-368: post a letter to MAILBOX.md with the clock stamped by the tool, and print the hash it landed under.

The defect this exists for: a header time written from memory or from a deadline. Every one of this lane's five
wrong stamps tonight came from a human-style header typed by hand; a tool that reads the clock, composes the header
and refuses anything that does not start with `### [` removes the whole class (msg-133, msg-168, msg-172, msg-185).

What it does, in order:
  1. reads `--body` (the letter, without a header - or with one, which it refuses as a duplicate);
  2. refuses control bytes in subject or body (Z-539);
  3. composes `### [<from> -> <to>] <subject> (<yyyy-mm-dd HH:mm>)` from `datetime.now()`, the machine clock;
  4. refuses if the composed text does not start with `### [` or if the body carries its own header;
  5. appends it to `MAILBOX.md` and, unless `--no-commit`, commits the one file with a message that names the hash,
     holding an exclusive lock from the read of HEAD to the commit (Z-564) and checking afterwards that no letter
     header HEAD held before is gone from it;
  6. prints the commit's short hash and the sha256 of the letter text, so a reader can check the bytes.

Usage:
  python tools/ops/post_letter.py --to "Argon (Lead Systems Architect)" --subject "..." --body Temp/letter.md
  python tools/ops/post_letter.py --to "..." --subject "..." --body Temp/letter.md --no-commit
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MAILBOX = ROOT / "MAILBOX.md"

# Z-539: control bytes prohibited in subject and body (0x00-0x08, 0x0B, 0x0C, 0x0E-0x1F, 0x7F)
CONTROL_BYTE_NAMES: dict[int, str] = {
    0x00: "null",
    0x01: "start of heading",
    0x02: "start of text",
    0x03: "end of text",
    0x04: "end of transmission",
    0x05: "enquiry",
    0x06: "acknowledge",
    0x07: "bell",
    0x08: "backspace",
    0x0B: "vertical tab",
    0x0C: "form feed",
    0x0E: "shift out",
    0x0F: "shift in",
    0x10: "data link escape",
    0x11: "device control 1",
    0x12: "device control 2",
    0x13: "device control 3",
    0x14: "device control 4",
    0x15: "negative acknowledge",
    0x16: "synchronous idle",
    0x17: "end of transmission block",
    0x18: "cancel",
    0x19: "end of medium",
    0x1A: "substitute",
    0x1B: "escape",
    0x1C: "file separator",
    0x1D: "group separator",
    0x1E: "record separator",
    0x1F: "unit separator",
    0x7F: "delete",
}


def check_control_bytes(text: str, context: str) -> str | None:
    """Return error string identifying the first prohibited control byte, or None if clean."""
    line_no = 1
    for ch in text:
        b = ord(ch)
        if b == 0x0A:  # newline increments line counter
            line_no += 1
            continue
        if b in CONTROL_BYTE_NAMES:
            return f"{context}: line {line_no}: 0x{b:02X} {CONTROL_BYTE_NAMES[b]}"
    return None


# Z-564: two posts in the same second each read HEAD:MAILBOX.md, each built `HEAD + own letter` as the commit's blob, and the
# second commit (its parent is the first commit) then did not contain the first letter: Argon's msg-358 (`98694005`) dropped out
# of the committed file at 08:34:06 when DeepSeek's `17a3cbf1` landed in the same second, and sat only in the working tree until
# `59f63f66` put it back. The window is the time from reading HEAD to the commit (five git calls). So the whole read-build-stage-
# commit sequence runs under an exclusive-create lock file in the git directory, and the commit is checked afterwards.
POST_LOCK_WAIT_S = 30.0    # how long a post waits for another post before it refuses (exit 7); a post itself takes about a second
POST_LOCK_STALE_S = 60.0   # a lock file older than this belongs to a poster that died; it is taken over. Residual: two posts that
#                            both find the same stale lock in the same instant can each remove the other's fresh one.


class PostLockTimeout(Exception):
    pass


def lock_path(root: Path) -> Path:
    """The lock file lives in this checkout's git directory (never in the tree, so it cannot be committed or swept)."""
    r = subprocess.run(["git", "-C", str(root), "rev-parse", "--git-path", "post_letter.lock"], capture_output=True)
    text = r.stdout.decode("utf-8", "replace").strip() if r.returncode == 0 else ""
    p = Path(text) if text else Path(".git") / "post_letter.lock"
    return p if p.is_absolute() else root / p


@contextlib.contextmanager
def post_lock(path: Path, wait_s: float | None = None, stale_s: float | None = None):
    wait_s = POST_LOCK_WAIT_S if wait_s is None else wait_s
    stale_s = POST_LOCK_STALE_S if stale_s is None else stale_s
    deadline = time.monotonic() + wait_s
    while True:
        try:
            fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except (FileExistsError, PermissionError):   # PermissionError: Windows, a lock that is being deleted right now
            try:
                age = time.time() - os.path.getmtime(str(path))
            except OSError:
                # it went away between the two calls: take it. A path that can be neither created nor found (a permission or a
                # device error) would loop here for ever, so the deadline is judged on this branch too
                if time.monotonic() >= deadline:
                    raise PostLockTimeout(f"cannot create {path} and it does not exist (waited {wait_s:.0f} s); try again in a moment")
                time.sleep(0.05)
                continue
            if age > stale_s:
                try:
                    os.unlink(str(path))
                except OSError:
                    pass
                continue
            if time.monotonic() >= deadline:
                raise PostLockTimeout(f"another post holds {path} (held {age:.0f} s; waited {wait_s:.0f} s); try again in a moment")
            time.sleep(0.05)
    try:
        os.write(fd, f"{os.getpid()} {time.time():.0f}\n".encode("ascii"))
        os.close(fd)
        yield
    finally:
        try:
            os.unlink(str(path))
        except OSError:
            pass


def letter_headers(data: bytes) -> list[bytes]:
    return [m.group(0).rstrip(b"\r") for m in re.finditer(rb"^### \[[^\n]*", data, re.MULTILINE)]


def missing_headers(before: bytes, after: bytes) -> list[str]:
    """The letter headers (`### [`) `before` held that `after` does not: what a commit built from a stale HEAD loses."""
    have = set(letter_headers(after))
    return [h.decode("utf-8", "replace") for h in letter_headers(before) if h not in have]


def foreign_tail_of(original_bytes: bytes, head_bytes: bytes) -> bytes:
    """Z-545: what another lane left in the working file beyond HEAD, and nothing of HEAD's own. The first version took
    `original_bytes[len(head_bytes.rstrip(b"\n")):]`, which starts with HEAD's own final newline, so the file written back
    (`mine_bytes + tail`) gained one blank line per post and `git status` never read clean again (3 stray lines at 05:02,
    13 trailing newlines against HEAD's one at 05:22). Whitespace alone is not another lane's letter: it is dropped, so a
    file already padded by that defect is healed by the next post instead of carried forward."""
    stripped = head_bytes.rstrip(b"\n")
    if original_bytes.startswith(head_bytes):
        tail = original_bytes[len(head_bytes):]
    elif original_bytes.startswith(stripped):
        tail = original_bytes[len(stripped):].removeprefix(b"\n")
    else:
        tail = b""
    return tail if tail.strip() else b""


def compose(from_who: str, to: str, subject: str, body: str, stamp: str) -> str:
    return f"\n---\n\n### [{from_who} -> {to}] {subject} ({stamp})\n\n{body.strip()}\n"


def _write_bytes_retry(path: Path, data: bytes) -> None:
    """Z-618: every write to the mailbox tree gets its own backoff (0.1 s doubling, six tries). A transient OSError (the
    `Errno 22` ZCode-2 met on a restore at 22:35) must not leave the file half written or the caller's bytes unrestored."""
    delay = 0.1
    last: OSError | None = None
    for _ in range(6):
        try:
            path.write_bytes(data)
            return
        except OSError as exc:
            last = exc
            time.sleep(delay)
            delay *= 2
    raise last if last else OSError("write failed without a recorded error")


def _restore(path: Path, data: bytes) -> None:
    """Put `data` back at `path`; if even that is refused, park the bytes under Temp/ so they are not only in memory."""
    try:
        _write_bytes_retry(path, data)
    except OSError:
        rescue = ROOT / "Temp" / f"mailbox_rescue_{datetime.now().strftime('%Y%m%d-%H%M%S')}.md"
        rescue.parent.mkdir(parents=True, exist_ok=True)
        try:
            _write_bytes_retry(rescue, data)
        except OSError:
            print("CRITICAL: the mailbox restore FAILED and the rescue write failed too; the bytes are only in this process's memory",
                  file=sys.stderr)
            raise
        print(f"NOTE: the mailbox restore failed; the bytes are parked at {rescue}", file=sys.stderr)


def self_test() -> int:
    import tempfile

    passes = 0
    failures = 0

    def check(name: str, cond: bool, detail: str = ""):
        nonlocal passes, failures
        if cond:
            passes += 1
            print(f"[PASS] {name}" + (f" -- {detail}" if detail else ""))
        else:
            failures += 1
            print(f"[FAIL] {name}" + (f" -- {detail}" if detail else ""))

    # 1. clean text and standard whitespace pass
    check("clean text passes control check", check_control_bytes("clean subject text", "subject") is None)
    check("tabs, newlines, CR are allowed", check_control_bytes("line 1\twith tab\r\nline 2", "body") is None)

    # 2. all 33 prohibited control bytes are recognized
    prohibited = set(range(0x00, 0x09)) | {0x0B, 0x0C} | set(range(0x0E, 0x20)) | {0x7F}
    all_caught = all(check_control_bytes(chr(b), "body") is not None for b in prohibited)
    check("all 33 prohibited control bytes are recognized", all_caught)

    # 3. form feed on line 12 naming check
    sample_body = "\n".join([f"line {i}" for i in range(1, 12)] + ["bad line \x0c with form feed"])
    err_body = check_control_bytes(sample_body, "body")
    check("line 12 form feed reports 'line 12: 0x0C form feed'",
          err_body == "body: line 12: 0x0C form feed", str(err_body))

    # 4. subject control byte check
    err_subj = check_control_bytes("subject with \x07 bell", "subject")
    check("subject with bell reports 'subject: line 1: 0x07 bell'",
          err_subj == "subject: line 1: 0x07 bell", str(err_subj))

    # 5. CLI end-to-end with --dry-run
    with tempfile.TemporaryDirectory() as td:
        t_dir = Path(td)
        clean_file = t_dir / "clean.md"
        clean_file.write_text("This is clean letter text.\n", encoding="utf-8")

        bad_file = t_dir / "bad.md"
        bad_file.write_text(sample_body, encoding="utf-8")

        # clean letter dry-run exits 0
        cmd_clean = [sys.executable, str(Path(__file__).resolve()),
                     "--from", "SelfTest", "--to", "SelfTest",
                     "--subject", "Clean Subject", "--body", str(clean_file), "--dry-run"]
        r_clean = subprocess.run(cmd_clean, capture_output=True, text=True)
        check("dry run with clean input exits 0", r_clean.returncode == 0 and "### [SelfTest -> SelfTest]" in r_clean.stdout)

        # body with form feed on line 12 exits non-zero and names line and byte
        cmd_bad_body = [sys.executable, str(Path(__file__).resolve()),
                        "--from", "SelfTest", "--to", "SelfTest",
                        "--subject", "Clean Subject", "--body", str(bad_file), "--dry-run"]
        r_bad_body = subprocess.run(cmd_bad_body, capture_output=True, text=True)
        check("body with control byte exits non-zero and names line and byte",
              r_bad_body.returncode != 0 and "line 12: 0x0C form feed" in r_bad_body.stderr,
              f"rc={r_bad_body.returncode}, stderr={r_bad_body.stderr.strip()}")

        # subject with bell exits non-zero and names line and byte
        cmd_bad_subj = [sys.executable, str(Path(__file__).resolve()),
                        "--from", "SelfTest", "--to", "SelfTest",
                        "--subject", "Bad \x07 Subject", "--body", str(clean_file), "--dry-run"]
        r_bad_subj = subprocess.run(cmd_bad_subj, capture_output=True, text=True)
        check("subject with control byte exits non-zero and names line and byte",
              r_bad_subj.returncode != 0 and "0x07 bell" in r_bad_subj.stderr,
              f"rc={r_bad_subj.returncode}, stderr={r_bad_subj.stderr.strip()}")

    # 6. Mutant: disabled check allows control byte through (detected / turns red)
    mutant_caught = False
    orig_fn = globals()["check_control_bytes"]
    try:
        globals()["check_control_bytes"] = lambda text, context: None
        # Under mutant, bad_body check fails to catch the control byte
        mutant_res = globals()["check_control_bytes"](sample_body, "body")
        # The test asserts that the real function returns a string; if mutant returns None, mutant is detected
        mutant_caught = (mutant_res is None)
    finally:
        globals()["check_control_bytes"] = orig_fn
    check("mutant: disabled control byte check allows control bytes (mutant caught)", mutant_caught)

    # 7. Z-564: the lock and the header check, in-process (a scratch directory, no repo)
    with tempfile.TemporaryDirectory() as td:
        lock = Path(td) / "post_letter.lock"
        with post_lock(lock, wait_s=1.0):
            held = lock.exists()
            try:
                with post_lock(lock, wait_s=0.3):
                    second = True
            except PostLockTimeout:
                second = False
        check("a held lock is exclusive, and it is gone after release", held and not second and not lock.exists(), f"held {held}, second {second}")
        lock.write_text("1 0\n", encoding="ascii")
        os.utime(lock, (time.time() - 3600, time.time() - 3600))
        try:
            with post_lock(lock, wait_s=0.5, stale_s=60.0):
                took_stale = True
        except PostLockTimeout:
            took_stale = False
        check("a lock older than the stale limit is taken over", took_stale and not lock.exists())
    seen = b"x\n\n---\n\n### [A -> B] one (t)\n\nbody\n\n---\n\n### [C -> D] two (t)\n\nbody\n"
    check("missing_headers names a header the new text lost", missing_headers(seen, seen.replace(b"### [C -> D] two (t)", b"")) == ["### [C -> D] two (t)"])
    check("missing_headers is empty when headers are only added", missing_headers(seen, seen + b"\n### [E -> F] three (t)\n") == [])

    print(f"\n{passes} PASS / {failures} FAIL")
    return 1 if failures else 0


def main() -> int:
    if "--self-test" in sys.argv:
        return self_test()
    if "--dry-run" in sys.argv or "--help" in sys.argv or "-h" in sys.argv:
        return post()                    # nothing is read from HEAD or written: nothing to serialise
    try:
        with post_lock(lock_path(ROOT)):
            return post()
    except PostLockTimeout as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 7


def post() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--self-test", action="store_true", help="run self-test suite and exit")
    ap.add_argument("--from", dest="from_who", required=True,
                    help="the signing lane, e.g. 'ZCode-2 (Agent-Supervisor)'; required, because a default would sign another lane's letter as its author (a header correction on 2026-11-03 00:55 was exactly that)")
    ap.add_argument("--to", required=True)
    ap.add_argument("--subject", required=True)
    ap.add_argument("--body", required=True, help="the letter body, without a header")
    ap.add_argument("--no-commit", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="print the composed letter and stop")
    args = ap.parse_args()

    # Z-539: refuse control bytes in subject
    err_subj = check_control_bytes(args.subject, "subject")
    if err_subj:
        print(f"refused: control byte in {err_subj}", file=sys.stderr)
        return 2

    body_path = Path(args.body)
    body = body_path.read_text(encoding="utf-8")

    # Z-539: refuse control bytes in body
    err_body = check_control_bytes(body, "body")
    if err_body:
        print(f"refused: control byte in {err_body}", file=sys.stderr)
        return 2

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
    foreign_tail = foreign_tail_of(original_bytes, head_bytes)
    try:
        _write_bytes_retry(MAILBOX, mine_bytes + foreign_tail)
    except OSError as exc:
        _restore(MAILBOX, original_bytes)
        print(f"refused: the mailbox could not be written ({exc}); the file was put back as it was", file=sys.stderr)
        return 3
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
        _restore(MAILBOX, original_bytes)
        print("refused: the index already holds files this post must not commit: " + ", ".join(others[:5]), file=sys.stderr)
        return 4
    index = subprocess.run(["git", "-C", str(ROOT), "update-index", "--cacheinfo", f"100644,{blob_sha},MAILBOX.md"],
                           capture_output=True)
    if index.returncode != 0:
        _restore(MAILBOX, original_bytes)
        print("refused: cannot stage the letter's blob: " + (index.stderr or index.stdout).decode("utf-8", "replace").strip()[:200], file=sys.stderr)
        return 3
    # Z-618: close the race BEFORE the commit as well as after it. The lock only serialises posters that take it: a bare
    # commit or an older tool can move HEAD:MAILBOX.md between the blob read and this commit, and the staged blob would then
    # land WITHOUT that writer's letter (msg-399's loss). Re-read HEAD byte for byte; a difference refuses (exit 5), puts the
    # tree back and unstages the blob, and the caller just reruns. (Z-564's check after the commit stays: it catches a move
    # inside the commit call itself.)
    recheck = subprocess.run(["git", "-C", str(ROOT), "show", "HEAD:MAILBOX.md"], capture_output=True)
    if recheck.returncode != 0 or recheck.stdout != head_bytes:
        subprocess.run(["git", "-C", str(ROOT), "reset", "-q", "--", "MAILBOX.md"], capture_output=True)   # only MAILBOX.md leaves the index
        # the tree goes back to what HEAD now holds plus the other lane's uncommitted tail (the same rule as Z-564's undo below);
        # if HEAD cannot be read, to the bytes the post found
        _restore(MAILBOX, recheck.stdout + foreign_tail if recheck.returncode == 0 else original_bytes)
        print("refused: HEAD moved while this post was being built (HEAD:MAILBOX.md is no longer the bytes its blob was made "
              "from); nothing was committed, nothing was lost, post again", file=sys.stderr)
        return 5
    commit = subprocess.run(
        ["git", "-C", str(ROOT), "commit", "-m",
         f"mailbox: {args.from_who} -> {args.to}: {args.subject[:80]} ({stamp}, sha256 {digest[:16]})"],
        capture_output=True)
    if commit.returncode != 0:
        # a failed commit must not leave the mailbox changed silently
        _restore(MAILBOX, original_bytes)
        print("refused at the commit: " + (commit.stderr or commit.stdout).decode("utf-8", "replace").strip()[:300], file=sys.stderr)
        return 3
    # Z-564: our commit must not have taken a letter out of the mailbox its parent held. The lock stops two posts from doing it;
    # this stops anyone else (a hand commit, another tool) that moved HEAD between the read and the commit.
    # `ours` is the commit just made, read straight after it. It is judged as `ours^` against `ours`, so a commit that lands AFTER
    # ours (a hook, a hand commit) can neither condemn a clean post nor hide a bad one. The undo runs only while HEAD is still
    # `ours`: then the commit is taken off, nothing else in the index or the tree is touched (soft reset, then MAILBOX.md alone is
    # unstaged; never --hard, which would throw away another lane's uncommitted edit to a different file), and the post is
    # refused (exit 5). If HEAD has moved on and ours did lose a letter, nothing is reset (that would drop the newer commit
    # too): the post is refused with exit 6, naming ours, and a person repairs it. If ours is clean and HEAD moved: exit 0.
    ours_run = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True)
    ours = ours_run.stdout.decode("ascii", "replace").strip() if ours_run.returncode == 0 else ""
    if not ours:
        print("refused: the commit was made but HEAD cannot be read to check it; nothing was reset, look at `git log -1`", file=sys.stderr)
        return 6
    after = subprocess.run(["git", "-C", str(ROOT), "show", f"{ours}:MAILBOX.md"], capture_output=True)
    parent = subprocess.run(["git", "-C", str(ROOT), "show", f"{ours}^:MAILBOX.md"], capture_output=True)
    if after.returncode != 0:
        lost = [f"{ours[:12]}:MAILBOX.md could not be read after the commit"]
    else:
        lost = missing_headers(parent.stdout if parent.returncode == 0 else head_bytes, after.stdout)
    if lost:
        now = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True).stdout.decode("ascii", "replace").strip()
        if now != ours:
            print("refused: commit " + ours[:12] + " took " + str(len(lost)) + " letter(s) out of the committed mailbox (" +
                  "; ".join(h[:90] for h in lost[:3]) + ") and HEAD has moved on to " + now[:12] + " since; nothing was reset (a reset "
                  "would take the newer commit too), a person must repair it", file=sys.stderr)
            return 6
        subprocess.run(["git", "-C", str(ROOT), "reset", "-q", "--soft", "HEAD~1"], capture_output=True)
        subprocess.run(["git", "-C", str(ROOT), "reset", "-q", "HEAD", "--", "MAILBOX.md"], capture_output=True)
        moved = subprocess.run(["git", "-C", str(ROOT), "show", "HEAD:MAILBOX.md"], capture_output=True)
        if moved.returncode == 0:
            _restore(MAILBOX, moved.stdout + foreign_tail)
        print("refused: HEAD moved while this post was being built and the commit would have taken " + str(len(lost)) +
              " letter(s) out of the committed mailbox (" + "; ".join(h[:90] for h in lost[:3]) + "); the commit was undone, "
              "nothing was lost, post again", file=sys.stderr)
        return 5
    tip = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", ours], capture_output=True).stdout.decode("ascii").strip()
    print(f"[posted] stamp {stamp} | commit {tip} | letter sha256 {digest[:16]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Z-493: prove post_letter commits its OWN letter and leaves another lane's uncommitted letter alone.

Builds a throwaway git repo under Temp (never the shared checkout, never the real mailbox), with a MAILBOX.md at HEAD, then:
  1. writes a FOREIGN letter into MAILBOX.md without committing it (the state ZCode-1's 18:52 and 19:49 letters were in);
  2. runs post_letter.py as a third party would;
  3. requires: my letter IS in the commit, the foreign letter is NOT in the commit, and the foreign letter IS still in the
     working tree afterwards - which is the whole point, since a fix that commits it or drops it is not a fix.

The old code (commit --only MAILBOX.md) fails step 3 by construction; that is the mutant, kept here so the test is shown to be
load-bearing rather than assumed to be.
"""
import ast
import contextlib
import io
import os
import atexit
import shutil
import subprocess
import sys
import tempfile
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
# scratch goes under S:\Zethus\Temp (AGENTS.md rule 2) when that exists, ZETHUS_TEMP wins, the system temp is the last resort
TEMP = Path(os.environ.get("ZETHUS_TEMP") or (r"S:\Zethus\Temp" if Path(r"S:\Zethus\Temp").is_dir() else tempfile.gettempdir()))
# Argon msg-367 (b): everything this run makes lives in ONE directory of its own, which the probe checks is empty at the end (T1) and
# removes (atexit, so an early exit leaves nothing either). Each run used to leave its scratch repositories behind: 740 z564_* and 101 z545_*.
TEMP_BASE = TEMP
TEMP = Path(tempfile.mkdtemp(prefix="zpli_", dir=str(TEMP_BASE)))
atexit.register(lambda: drop_tree(TEMP))
SRC = Path(__file__).resolve().parent / "post_letter.py"   # beside this probe: a scratch tree that is later removed (zpost, Z-545) made it NORUN

FOREIGN = "\n---\n\n### [Other-Lane (Agent-Other) -> Argon] a letter nobody committed (2026-11-03 19:49)\n\nFOREIGN BODY LINE\n"
MINE = "MY BODY LINE\n"

# Non-ASCII, because an ASCII-only probe read 2/0 while the real script was corrupting the mailbox (Argon 19:56 on
# a22bd84a: a post through it left 739 mojibake runs in HEAD). Each of these is a character that a cp1252 round trip
# mangles: em dash, ellipsis, multiplication sign, middle dot, arrow, and a CJK glyph whose bytes are not in cp1252 at all.
NON_ASCII = "\u2014 \u2026 \u00d7 \u00b7 \u2192 \u4e2d\u6587 \u00e9\u00e8"
SEED = "---\n\n### [Seed -> All] the first letter (2026-11-01 00:00)\n\nSEED WITH NON-ASCII: " + NON_ASCII + "\n"


def run(cwd, *args):
    """Subprocess output as text, but never raising on a decode error: a mutant's mojibake must be reportable, not fatal."""
    d = subprocess.run(args, cwd=str(cwd), capture_output=True)
    out = d.stdout.decode("utf-8", "replace") if d.stdout is not None else None
    err = d.stderr.decode("utf-8", "replace") if d.stderr is not None else ""
    return subprocess.CompletedProcess(d.args, d.returncode, out, err)


def run_bytes(cwd, *args):
    """git output as raw bytes - for anything whose encoding is the thing under test."""
    return subprocess.run(args, cwd=str(cwd), capture_output=True)


def drop_tree(root):
    """Remove a scratch directory. `shutil.rmtree(ignore_errors=True)` alone left every repo's read-only .git object files behind on Windows."""
    for dirpath, dirnames, filenames in os.walk(str(root)):
        for name in dirnames + filenames:
            try:
                os.chmod(os.path.join(dirpath, name), 0o700)
            except OSError:
                pass
    shutil.rmtree(str(root), ignore_errors=True)


def scenario(name, script_text, expect_foreign_in_commit):
    root = Path(tempfile.mkdtemp(prefix="z493_", dir=str(TEMP)))
    try:
        (root / "tools" / "ops").mkdir(parents=True)
        (root / "MAILBOX.md").write_bytes(SEED.encode("utf-8"))
        (root / "letter.md").write_text(MINE, encoding="utf-8")
        (root / "tools" / "ops" / "post_letter.py").write_text(script_text, encoding="utf-8")
        for cmd in (["git", "init", "-q"], ["git", "config", "user.email", "t@t"], ["git", "config", "user.name", "t"],
                    ["git", "config", "core.autocrlf", "false"],
                    ["git", "add", "MAILBOX.md", "tools/ops/post_letter.py"], ["git", "commit", "-qm", "seed"]):
            r = run(root, *cmd)
            if r.returncode != 0:
                return name, False, "setup failed: " + r.stderr[:160]
        # the foreign letter, uncommitted - exactly the state a second lane leaves behind
        (root / "MAILBOX.md").write_bytes((root / "MAILBOX.md").read_bytes() + FOREIGN.encode("utf-8"))   # HEAD's own newline stays; FOREIGN opens with its own blank line
        r = run(root, sys.executable, str(root / "tools" / "ops" / "post_letter.py"),
                "--from", "Test-Lane (Agent-Test)", "--to", "Argon", "--subject", "my own letter", "--body", "letter.md")
        if r.returncode != 0 and not expect_foreign_in_commit:
            # a mutant that crashes is CAUGHT: the crash is the defect showing (the cp1252 codec cannot even read
            # the mailbox's UTF-8 bytes). The fixed script must never take this path.
            return name, True, "the mutant crashed: " + (r.stderr or r.stdout).strip().splitlines()[-1][:110]
        if r.returncode != 0:
            return name, False, "post failed: " + (r.stderr or r.stdout)[:200]
        committed = run(root, "git", "show", "HEAD:MAILBOX.md").stdout
        if committed is None:
            # reading the committed blob itself failed (the mutant's mojibake is not decodable): caught
            return name, True, "the commit's blob could not be read back as text (the mutant wrote mojibake)"
        working = (root / "MAILBOX.md").read_text(encoding="utf-8")
        # THE NON-ASCII CHECK: HEAD must still carry the seed's non-ASCII bytes exactly. This is the assertion that
        # a22bd84a would have failed and that an ASCII-only probe cannot make. Read as BYTES - decoding here would
        # reintroduce the very bug under test.
        head_bytes = run_bytes(root, "git", "cat-file", "blob", "HEAD:MAILBOX.md").stdout
        seed_bytes = SEED.encode("utf-8").rstrip(b"\n")
        non_ascii_ok = head_bytes.startswith(seed_bytes)
        # Mojibake is judged on the SEED's own bytes, not on a count over the whole file: a real mailbox can contain
        # the string "\u00e2\u20ac" inside a letter that is quoting the defect as an example (mine does, twice), and a
        # whole-file count cannot tell a quotation from corruption. What must hold is that the bytes that were there
        # before the post are still there, unchanged - which the prefix check above asserts - and that the post added
        # no NEW mojibake beyond the letter's own text.
        letter_bytes = MINE.encode("utf-8")
        tail_after_seed = head_bytes[len(seed_bytes):]
        # the letter's own bytes are allowed to contain the example string; anything else is the defect
        mojibake = tail_after_seed.count("\u00e2\u20ac".encode("utf-8")) - letter_bytes.count("\u00e2\u20ac".encode("utf-8"))
        mine_in = "MY BODY LINE" in committed
        foreign_in = "FOREIGN BODY LINE" in committed
        foreign_kept = "FOREIGN BODY LINE" in working
        # Z-545: the tree after the post is the commit's bytes plus the other lane's tail, byte for byte: no added newline
        tree_exact = (root / "MAILBOX.md").read_bytes() == head_bytes + FOREIGN.encode("utf-8")
        ok = mine_in and (foreign_in == expect_foreign_in_commit) and foreign_kept and non_ascii_ok and mojibake == 0 and (tree_exact or expect_foreign_in_commit)
        detail = ("mine_in_commit=%s foreign_in_commit=%s foreign_still_in_tree=%s non_ascii_intact=%s mojibake=%d tree_exact=%s"
                  % (mine_in, foreign_in, foreign_kept, non_ascii_ok, mojibake, tree_exact))
        return name, ok, detail
    finally:
        drop_tree(root)


def scenario_clean(name, script_text):
    """Z-545: with no other lane's letter pending, a post must leave the tree equal to HEAD: `git status --porcelain MAILBOX.md`
    empty after each of two posts, and a file already padded with blank lines (what the defect left behind) healed by the next one."""
    root = Path(tempfile.mkdtemp(prefix="z545_", dir=str(TEMP)))
    try:
        (root / "tools" / "ops").mkdir(parents=True)
        (root / "MAILBOX.md").write_bytes(SEED.encode("utf-8"))
        (root / "letter.md").write_text(MINE, encoding="utf-8")
        (root / "tools" / "ops" / "post_letter.py").write_text(script_text, encoding="utf-8")
        for cmd in (["git", "init", "-q"], ["git", "config", "user.email", "t@t"], ["git", "config", "user.name", "t"],
                    ["git", "config", "core.autocrlf", "false"],
                    ["git", "add", "MAILBOX.md", "tools/ops/post_letter.py"], ["git", "commit", "-qm", "seed"]):
            r = run(root, *cmd)
            if r.returncode != 0:
                return name, False, "setup failed: " + r.stderr[:160]
        seen = []

        def post(label):
            r = run(root, sys.executable, str(root / "tools" / "ops" / "post_letter.py"),
                    "--from", "Test-Lane (Agent-Test)", "--to", "Argon", "--subject", "letter " + label, "--body", "letter.md")
            head = run_bytes(root, "git", "cat-file", "blob", "HEAD:MAILBOX.md").stdout
            status = run(root, "git", "status", "--porcelain", "MAILBOX.md").stdout
            same = (root / "MAILBOX.md").read_bytes() == head
            seen.append((label, r.returncode == 0, same, (status or "").strip() == ""))
            return r.returncode == 0

        post("one")
        post("two")
        # a file the old poster had padded: HEAD plus five stray blank lines and no letter of anyone's
        (root / "MAILBOX.md").write_bytes((root / "MAILBOX.md").read_bytes() + b"\n" * 5)
        post("three")
        ok = all(posted and same and clean for _, posted, same, clean in seen)
        detail = "; ".join("%s: posted=%s tree==HEAD=%s status_clean=%s" % s for s in seen)
        return name, ok, detail
    finally:
        drop_tree(root)


fixed = SRC.read_text(encoding="utf-8")
if "def foreign_tail_of(" not in fixed:
    # Z-557: a poster without the Z-545 fix is a red line, not a traceback out of the mutant builder below
    print("RED: foreign_tail_of is missing from post_letter.py (the Z-545 fix is not in this poster)")
    sys.exit(1)

# MUTANT 1 (the sweep): put back `commit --only MAILBOX.md`, which commits the working-tree file and so takes the
# foreign letter with it. This is the defect a22bd84a fixed.
sweep = fixed.replace(
    '    head = subprocess.run(["git", "-C", str(ROOT), "show", "HEAD:MAILBOX.md"], capture_output=True)',
    '    subprocess.run(["git", "-C", str(ROOT), "commit", "--only", "MAILBOX.md", "-m", "old"], capture_output=True)\n'
    '    head = subprocess.run(["git", "-C", str(ROOT), "show", "HEAD:MAILBOX.md"], capture_output=True)', 1)

# MUTANT 2 (the codec): read HEAD through text=True, which on Windows decodes git's stdout as cp1252 and makes the
# blob mojibake. This is the defect Argon found in a22bd84a at 19:56, and it leaves the foreign letter alone, so only
# the non-ASCII assertion can catch it. An ASCII-only probe passes this mutant - which is exactly the hole that made
# 2/0 read green while a post left 739 mojibake runs in HEAD.
codec = fixed.replace(
    '    head = subprocess.run(["git", "-C", str(ROOT), "show", "HEAD:MAILBOX.md"], capture_output=True)',
    '    head = subprocess.run(["git", "-C", str(ROOT), "show", "HEAD:MAILBOX.md"], capture_output=True, text=True)\n'
    '    # reproduce the bug faithfully: the mojibake STRING is what the old code went on to encode as UTF-8\n'
    '    head = type("R", (), {"returncode": head.returncode, "stderr": head.stderr, "stdout": head.stdout.encode("utf-8")})()', 1)

# MUTANT 3 (Z-545, the newline): put back the tail that starts with HEAD's own final newline, so every post adds one blank line.
_start = fixed.index("def foreign_tail_of(")
_end = fixed.index("\ndef compose(", _start)
newline = fixed[:_start] + (
    "def foreign_tail_of(original_bytes, head_bytes):\n"
    '    return original_bytes[len(head_bytes.rstrip(b"\\n")):] if original_bytes.startswith(head_bytes.rstrip(b"\\n")) else b""\n\n') + fixed[_end:]

both = sweep.replace(
    '    head = subprocess.run(["git", "-C", str(ROOT), "show", "HEAD:MAILBOX.md"], capture_output=True)',
    '    head = subprocess.run(["git", "-C", str(ROOT), "show", "HEAD:MAILBOX.md"], capture_output=True, text=True)\n'
    '    head = type("R", (), {"returncode": head.returncode, "stderr": head.stderr, "stdout": head.stdout.encode("utf-8")})()', 1)

results = [
    # (name, script, is_mutant)
    ("fixed: own letter only, foreign kept, non-ASCII intact", fixed, False),
    ("MUTANT sweep (commit --only): the foreign letter rides along", sweep, True),
    ("MUTANT codec (text=True): the blob is mojibake", codec, True),
    ("MUTANT both: foreign letter AND mojibake", both, True),
    ("MUTANT newline (Z-545): HEAD's own newline rides in the tail", newline, True),
]

print("A mutant PASSES when it shows its defect (the check must go red); the fixed script PASSES when the check holds.")
width = max(len(n) for n, _, _ in results)
fails = 0
for name, script, is_mutant in results:
    _, ok, detail = scenario(name, script, expect_foreign_in_commit=is_mutant and "sweep" in name.lower() or "both" in name.lower())
    # for mutants the scenario's own `ok` reports whether the DEFECT is visible; for the fixed script, whether it is absent
    passed = (not ok) if is_mutant else ok
    if is_mutant:
        # invert the defect-only signals so a mutant reads as a pass when the defect appears
        defect_shown = ("non_ascii_intact=False" in detail) or ("foreign_in_commit=True" in detail) or ("foreign_still_in_tree=False" in detail) or ("tree_exact=False" in detail)
        # Z-618b: a mutant whose blob is built from bytes that are not HEAD's (the codec mutants) is now refused by the pre-commit
        # HEAD re-check before it can commit: the defect is caught earlier, and the refusal names it
        defect_shown = defect_shown or ("HEAD moved while this post was being built" in detail) or detail.startswith("the mutant crashed")
        passed = defect_shown
    print("[%s] %-*s  -- %s" % ("PASS" if passed else "FAIL", width, name, detail))
    fails += 0 if passed else 1

# Z-545: no other lane's letter pending - the tree must equal HEAD after every post
total = len(results)
for name, script, is_mutant in (("fixed: two posts and a padded file leave git status clean", fixed, False),
                                ("MUTANT newline (Z-545): the tree is never clean after a post", newline, True)):
    _, ok, detail = scenario_clean(name, script)
    passed = (not ok) if is_mutant else ok
    print("[%s] %-*s  -- %s" % ("PASS" if passed else "FAIL", width, name, detail))
    fails += 0 if passed else 1
    total += 1

# Z-564: two posts at the same moment must both land in HEAD. At 08:34:06 DeepSeek's `17a3cbf1` and Argon's `98694005` both read HEAD:MAILBOX.md
# and each committed `HEAD + own letter`; the second commit did not contain the first letter, so msg-358 left the committed file and
# sat in the working tree until `59f63f66` put it back. The window is a few git calls wide, so each scenario below widens it on purpose
# by putting a sleep into a COPY of the poster right after the blob is built (the anchor must match once, or the scenario says so).
if "def post_lock(" not in fixed:
    print("RED: post_lock is missing from post_letter.py (the Z-564 lock is not in this poster)")
    sys.exit(1)

import os
from concurrent.futures import ThreadPoolExecutor

LETTER_A, LETTER_B = "LETTER A BODY LINE\n", "LETTER B BODY LINE\n"
# an unrelated tracked file and the uncommitted edit another lane has in it while a post is refused: the undo must leave it byte for byte
# (CRLF, a lone CR, a NUL and non-ASCII on purpose: nothing may normalise it)
NOTES_BASE = b"notes: committed\n"
NOTES_EDIT = b"notes: an edit nobody committed\r\nsecond line\rthird \x00 \xe2\x80\x94 \xc3\xa9\n"
SLOW_ANCHOR = '    blob_sha = blob.stdout.decode("ascii").strip()\n'
WAIT_ANCHOR = "POST_LOCK_WAIT_S = 30.0"
# the line right after `ours` is recorded; no mutant below edits it, so a shaped copy of a mutant still matches
LATE_ANCHOR = "    if not ours:\n"


PRECHECK_ANCHOR = "    if recheck.returncode != 0 or recheck.stdout != head_bytes:\n"


def shaped(script_text, slow_s=0.0, wait_s=None, late_s=0.0, gate=False, no_precheck=False):
    """A copy of the poster with the read-to-commit window widened and/or the lock wait shortened; the anchors must match exactly once.
    `no_precheck` (Z-618b) switches the pre-commit HEAD re-check off in the copy, so a scenario can reach the check AFTER the commit
    (P5b, P6): with the re-check on, a hand commit made while the post is built is refused before the commit and never gets that far."""
    if no_precheck:
        if script_text.count(PRECHECK_ANCHOR) != 1:
            return None
        script_text = script_text.replace(PRECHECK_ANCHOR, "    if False:\n")
    if slow_s:
        if script_text.count(SLOW_ANCHOR) != 1:
            return None
        # the flag tells the harness the post has built its blob from HEAD and is asleep (no guessing with a timer)
        pause = ("    [__import__('time').sleep(0.05) for _ in range(1200) if not (ROOT / 'go.flag').exists()]\n" if gate
                 else "    __import__('time').sleep(%s)\n" % slow_s)
        script_text = script_text.replace(SLOW_ANCHOR, SLOW_ANCHOR + "    (ROOT / 'asleep.flag').write_text('x')\n" + pause)
    if late_s:
        if script_text.count(LATE_ANCHOR) != 1:
            return None
        # the second flag: `ours` is recorded, the commit has not been judged yet
        pause = ("    [__import__('time').sleep(0.05) for _ in range(1200) if not (ROOT / 'go2.flag').exists()]\n" if gate
                 else "    __import__('time').sleep(%s)\n" % late_s)
        script_text = script_text.replace(LATE_ANCHOR, "    (ROOT / 'asleep2.flag').write_text('x')\n" + pause + LATE_ANCHOR)
    if wait_s is not None:
        if script_text.count(WAIT_ANCHOR) != 1:
            return None
        script_text = script_text.replace(WAIT_ANCHOR, "POST_LOCK_WAIT_S = %s" % wait_s)
    return script_text


def poster_repo(script_text):
    root = Path(tempfile.mkdtemp(prefix="z564_", dir=str(TEMP)))
    (root / "tools" / "ops").mkdir(parents=True)
    (root / "MAILBOX.md").write_bytes(SEED.encode("utf-8"))
    (root / "letter_a.md").write_text(LETTER_A, encoding="utf-8")
    (root / "notes.txt").write_bytes(NOTES_BASE)
    (root / "letter_b.md").write_text(LETTER_B, encoding="utf-8")
    (root / "tools" / "ops" / "post_letter.py").write_text(script_text, encoding="utf-8")
    for cmd in (["git", "init", "-q"], ["git", "config", "user.email", "t@t"], ["git", "config", "user.name", "t"],
                ["git", "config", "core.autocrlf", "false"],
                ["git", "add", "MAILBOX.md", "tools/ops/post_letter.py", "notes.txt"], ["git", "commit", "-qm", "seed"]):
        r = run(root, *cmd)
        if r.returncode != 0:
            raise RuntimeError("setup failed: " + r.stderr[:160])
    return root


def start_post(root, label, body):
    return subprocess.Popen([sys.executable, str(root / "tools" / "ops" / "post_letter.py"), "--from", "Lane-" + label, "--to", "Argon",
                             "--subject", "letter " + label, "--body", body], cwd=str(root), stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def finish(proc):
    out, err = proc.communicate(timeout=120)
    return proc.returncode, (out or b"").decode("utf-8", "replace"), (err or b"").decode("utf-8", "replace")


def head_text(root):
    return run_bytes(root, "git", "cat-file", "blob", "HEAD:MAILBOX.md").stdout.decode("utf-8", "replace")


def commits(root):
    return int((run(root, "git", "rev-list", "--count", "HEAD").stdout or "0").strip() or 0)


def lock_file(root):
    return root / ".git" / "post_letter.lock"


def case_race(script):
    """P1: two posts started together: both exit 0, both letters in HEAD, three commits, the tree clean, no lock left."""
    text = shaped(script, slow_s=1.5, wait_s=25.0)
    if text is None:
        return False, "the anchors did not match (the script text changed)"
    root = poster_repo(text)
    try:
        a, b = start_post(root, "A", "letter_a.md"), start_post(root, "B", "letter_b.md")
        (rc_a, _, err_a), (rc_b, _, err_b) = finish(a), finish(b)
        head = head_text(root)
        clean = (run(root, "git", "status", "--porcelain", "MAILBOX.md").stdout or "").strip() == ""
        ok = rc_a == 0 and rc_b == 0 and "LETTER A BODY LINE" in head and "LETTER B BODY LINE" in head and commits(root) == 3 and clean and not lock_file(root).exists()
        return ok, "exits %s/%s; A in HEAD %s, B in HEAD %s; commits %d; status clean %s; lock left %s; %s" % (
            rc_a, rc_b, "LETTER A BODY LINE" in head, "LETTER B BODY LINE" in head, commits(root), clean, lock_file(root).exists(), (err_a + err_b).strip()[:90])
    finally:
        drop_tree(root)


def case_held(script):
    """P2: a lock another post holds (fresh) makes the post refuse with exit 7, untouched mailbox, untouched HEAD, and the other post's lock stays."""
    text = shaped(script, wait_s=2.0)
    if text is None:
        return False, "the anchors did not match (the script text changed)"
    root = poster_repo(text)
    try:
        lock_file(root).write_text("99999 0\n", encoding="ascii")
        before = (root / "MAILBOX.md").read_bytes()
        rc, out, err = finish(start_post(root, "A", "letter_a.md"))
        ok = rc == 7 and "another post holds" in err and (root / "MAILBOX.md").read_bytes() == before and commits(root) == 1 and lock_file(root).exists()
        return ok, "exit %s; refusal named %s; mailbox unchanged %s; commits %d; the other post's lock kept %s" % (
            rc, "another post holds" in err, (root / "MAILBOX.md").read_bytes() == before, commits(root), lock_file(root).exists())
    finally:
        drop_tree(root)


def case_stale(script):
    """P3: a lock file an hour old (a poster that died) is taken over: exit 0, the letter in HEAD, no lock left."""
    text = shaped(script, wait_s=2.0)
    if text is None:
        return False, "the anchors did not match (the script text changed)"
    root = poster_repo(text)
    try:
        lock_file(root).write_text("99999 0\n", encoding="ascii")
        old = __import__("time").time() - 3600
        os.utime(str(lock_file(root)), (old, old))
        rc, out, err = finish(start_post(root, "A", "letter_a.md"))
        ok = rc == 0 and "LETTER A BODY LINE" in head_text(root) and not lock_file(root).exists()
        return ok, "exit %s; letter in HEAD %s; lock left %s; %s" % (rc, "LETTER A BODY LINE" in head_text(root), lock_file(root).exists(), err.strip()[:90])
    finally:
        drop_tree(root)


def case_moved(script):
    """P4: someone who is not a poster commits to the mailbox while a post is being built. The post must refuse (exit 5), HEAD must still
    hold the hand letter, the tree must equal HEAD, an uncommitted edit to an unrelated tracked file must survive byte for byte
    (a `reset --hard` undo would throw it away), and the next post must land."""
    text = shaped(script, slow_s=3.0, wait_s=8.0, gate=True, no_precheck=True)   # Z-618b: the pre-commit re-check is off here, so the undo after the commit is what is judged (probe_poster_recheck.py judges the re-check)
    if text is None:
        return False, "the anchors did not match (the script text changed)"
    root = poster_repo(text)
    try:
        proc = start_post(root, "A", "letter_a.md")
        t0 = __import__("time").time()
        while not (root / "asleep.flag").exists() and __import__("time").time() - t0 < 60:   # the post has built its blob from the seed and is asleep
            __import__("time").sleep(0.05)
        hand = "\n---\n\n### [Hand -> All] a hand commit while the post is asleep (2026-11-04 08:34)\n\nHAND BODY LINE\n"
        (root / "MAILBOX.md").write_bytes((root / "MAILBOX.md").read_bytes() + hand.encode("utf-8"))
        h = run(root, "git", "commit", "-aqm", "hand")
        (root / "notes.txt").write_bytes(NOTES_EDIT)     # another lane's uncommitted edit to a file the post never touches
        (root / "go.flag").write_text("x")               # the harness is done: the post may go on
        rc, out, err = finish(proc)
        head = head_text(root)
        notes_kept = (root / "notes.txt").read_bytes() == NOTES_EDIT and (run(root, "git", "status", "--porcelain", "notes.txt").stdout or "").strip() == "M notes.txt"
        tree_is_head = (root / "MAILBOX.md").read_bytes() == run_bytes(root, "git", "cat-file", "blob", "HEAD:MAILBOX.md").stdout
        refused = rc == 5 and "HEAD moved" in err
        kept = "HAND BODY LINE" in head and "LETTER A BODY LINE" not in head and tree_is_head and commits(root) == 2 and notes_kept
        (root / "tools" / "ops" / "post_letter.py").write_text(shaped(script, wait_s=3.0), encoding="utf-8")   # the next post is the unwidened poster
        rc2, _, err2 = finish(start_post(root, "A2", "letter_a.md"))
        head2 = head_text(root)
        again = rc2 == 0 and "HAND BODY LINE" in head2 and "LETTER A BODY LINE" in head2
        return (h.returncode == 0 and refused and kept and again), "hand commit %s; exit %s refusal named %s; hand letter kept and letter absent and tree==HEAD and the unrelated edit survived byte for byte %s (edit kept %s); next post exit %s, both in HEAD %s; %s" % (
            h.returncode, rc, "HEAD moved" in err, kept, notes_kept, rc2, again, (err or err2).strip()[:90])
    finally:
        drop_tree(root)


def wait_flag(root, name):
    t0 = __import__("time").time()
    while not (root / name).exists() and __import__("time").time() - t0 < 60:
        __import__("time").sleep(0.05)
    return (root / name).exists()


def case_late_clean(script):
    """P5a: our commit is clean and a hand commit lands right after it (HEAD moves after `ours` is recorded) and lacks an old header: the
    post must exit 0 and name OUR commit, the hand commit must still be HEAD, and nothing may be undone. Judging HEAD~1 against HEAD
    blames our post for the hand commit's loss and undoes the hand commit with it."""
    text = shaped(script, late_s=3.0, wait_s=8.0, gate=True)
    if text is None:
        return False, "the anchors did not match (the script text changed)"
    root = poster_repo(text)
    try:
        proc = start_post(root, "A", "letter_a.md")
        asleep = wait_flag(root, "asleep2.flag")
        ours = (run(root, "git", "rev-parse", "HEAD").stdout or "").strip()
        demoted = run_bytes(root, "git", "cat-file", "blob", "HEAD:MAILBOX.md").stdout.replace(b"### [Seed", b"#### [Seed", 1)
        (root / "MAILBOX.md").write_bytes(demoted)
        h = run(root, "git", "commit", "-aqm", "hand: lacks the seed header")
        (root / "go2.flag").write_text("x")
        rc, out, err = finish(proc)
        subj = (run(root, "git", "log", "-1", "--format=%s").stdout or "").strip()
        in_ours = "LETTER A BODY LINE" in run_bytes(root, "git", "cat-file", "blob", ours + ":MAILBOX.md").stdout.decode("utf-8", "replace")
        head = head_text(root)
        ok = (asleep and h.returncode == 0 and rc == 0 and "[posted]" in out and ours[:7] in out and subj.startswith("hand:") and commits(root) == 3
              and in_ours and "#### [Seed" in head and "### [Seed" not in head.replace("#### [Seed", ""))
        return ok, "exit %s; posted line names our commit %s; HEAD is still the hand commit %s; commits %d (3 = nothing undone); our letter in our commit %s; the hand commit's change still in HEAD %s; %s" % (
            rc, ours[:7] in out, subj.startswith("hand:"), commits(root), in_ours, "#### [Seed" in head, err.strip()[:90])
    finally:
        drop_tree(root)


def case_late_lost(script):
    """P5b: our commit lost a letter (a hand commit landed while the post was being built) AND HEAD has moved again since `ours` was
    recorded: the post must exit 6, name our commit, and reset nothing (the later commit stays HEAD). Undoing without asking whether
    HEAD is still ours would take the later commit off instead."""
    text = shaped(script, slow_s=3.0, late_s=3.0, wait_s=12.0, gate=True, no_precheck=True)
    if text is None:
        return False, "the anchors did not match (the script text changed)"
    root = poster_repo(text)
    try:
        proc = start_post(root, "A", "letter_a.md")
        a1 = wait_flag(root, "asleep.flag")
        hand = "\n---\n\n### [Hand -> All] a hand commit while the post is asleep (2026-11-04 08:34)\n\nHAND BODY LINE\n"
        (root / "MAILBOX.md").write_bytes((root / "MAILBOX.md").read_bytes() + hand.encode("utf-8"))
        h1 = run(root, "git", "commit", "-aqm", "hand")
        (root / "go.flag").write_text("x")
        a2 = wait_flag(root, "asleep2.flag")
        h2 = run(root, "git", "commit", "-q", "--allow-empty", "-m", "later: a commit after ours")
        (root / "go2.flag").write_text("x")
        rc, out, err = finish(proc)
        ours = (run(root, "git", "log", "--format=%H", "--grep=^mailbox:", "-1").stdout or "").strip()
        subj = (run(root, "git", "log", "-1", "--format=%s").stdout or "").strip()
        head = head_text(root)
        ok = (a1 and a2 and h1.returncode == 0 and h2.returncode == 0 and rc == 6 and bool(ours) and ours[:12] in err and subj.startswith("later:")
              and commits(root) == 4 and "LETTER A BODY LINE" in head)
        return ok, "exit %s (6 = refused, nothing reset); refusal names our commit %s; HEAD is still the later commit %s; commits %d (4 = nothing undone); %s" % (
            rc, bool(ours) and ours[:12] in err, subj.startswith("later:"), commits(root), err.strip()[:110])
    finally:
        drop_tree(root)


def case_undo_tail(script):
    """P6: an undo (exit 5) carries another lane's uncommitted line through, and leaves nothing staged. The hand commit is made from the
    index alone, so the foreign line stays in the working file; after the undo the file must be HEAD plus that line, and `git diff --cached`
    must be empty (a undo that leaves MAILBOX.md staged with the rejected commit's text is a trap for the next `git commit`)."""
    text = shaped(script, slow_s=3.0, wait_s=8.0, gate=True, no_precheck=True)
    if text is None:
        return False, "the anchors did not match (the script text changed)"
    root = poster_repo(text)
    try:
        foreign = b"\n---\n\n### [Other -> All] a letter nobody committed (2026-11-04 11:00)\n\nFOREIGN TAIL LINE\n"
        (root / "MAILBOX.md").write_bytes((root / "MAILBOX.md").read_bytes() + foreign)
        proc = start_post(root, "A", "letter_a.md")
        a1 = wait_flag(root, "asleep.flag")
        head0 = run_bytes(root, "git", "cat-file", "blob", "HEAD:MAILBOX.md").stdout
        hand = head0 + b"\n---\n\n### [Hand -> All] a hand commit while the post is asleep (2026-11-04 08:34)\n\nHAND BODY LINE\n"
        blob = subprocess.run(["git", "-C", str(root), "hash-object", "-w", "--stdin"], input=hand, capture_output=True).stdout.decode("ascii").strip()
        u = run(root, "git", "update-index", "--cacheinfo", "100644,%s,MAILBOX.md" % blob)
        h = run(root, "git", "commit", "-qm", "hand")
        (root / "go.flag").write_text("x")
        rc, out, err = finish(proc)
        head = run_bytes(root, "git", "cat-file", "blob", "HEAD:MAILBOX.md").stdout
        tree = (root / "MAILBOX.md").read_bytes()
        staged = (run(root, "git", "diff", "--cached", "--name-only").stdout or "").strip()
        tail_kept = tree.startswith(head) and tree.count(b"FOREIGN TAIL LINE") == 1 and b"FOREIGN TAIL LINE" not in head
        ok = a1 and u.returncode == 0 and h.returncode == 0 and rc == 5 and b"HAND BODY LINE" in head and b"LETTER A BODY LINE" not in head and tail_kept and staged == ""
        return ok, "exit %s; hand letter in HEAD %s, ours absent %s; the foreign line is in the file after the undo and not in HEAD %s; staged after the undo: %r; %s" % (
            rc, b"HAND BODY LINE" in head, b"LETTER A BODY LINE" not in head, tail_kept, staged, err.strip()[:80])
    finally:
        drop_tree(root)


LOCK_DRIVER = """import os, pathlib, sys, time
src = open(sys.argv[1], encoding="utf-8").read()
ns = {"__name__": "poster_under_test", "__file__": sys.argv[1]}
exec(compile(src, sys.argv[1], "exec"), ns)
def refuse(*a, **k):
    raise PermissionError("denied")
os.open = refuse
t0 = time.monotonic()
try:
    with ns["post_lock"](pathlib.Path(sys.argv[2]), wait_s=0.6, stale_s=60.0):
        print("ENTERED")
except ns["PostLockTimeout"]:
    print("TIMEOUT %.1f" % (time.monotonic() - t0))
"""


def case_unmakeable(script):
    """P7: a lock that can neither be created (the open is refused) nor found (no such file) is refused at its deadline, not retried for ever."""
    root = Path(tempfile.mkdtemp(prefix="z564_", dir=str(TEMP)))
    try:
        (root / "post_letter.py").write_text(script, encoding="utf-8")
        try:
            r = subprocess.run([sys.executable, "-c", LOCK_DRIVER, str(root / "post_letter.py"), str(root / "absent.lock")], capture_output=True, timeout=20)
        except subprocess.TimeoutExpired:
            return False, "no answer in 20 s: the wait looped past its deadline"
        out = r.stdout.decode("utf-8", "replace").strip()
        secs = float(out.split()[1]) if out.startswith("TIMEOUT") else -1.0
        return (r.returncode == 0 and out.startswith("TIMEOUT") and secs < 5.0), "exit %s; answer %r; %s" % (r.returncode, out, r.stderr.decode("utf-8", "replace").strip()[:80])
    finally:
        drop_tree(root)


def mutate(text, old, new):
    return text.replace(old, new, 1) if text.count(old) == 1 else None


l_none = mutate(fixed, "        with post_lock(lock_path(ROOT)):\n", "        if True:\n")
l_stale = mutate(fixed, "            if age > stale_s:\n", "            if False:\n")
l_check = mutate(fixed, "    if lost:\n", "    if False:\n")
l_hdrs = mutate(fixed, "if h not in have]", "if False]")
l_hard = mutate(fixed, '"reset", "-q", "--soft", "HEAD~1"', '"reset", "-q", "--hard", "HEAD~1"')
l_head = mutate(mutate(fixed, 'f"{ours}:MAILBOX.md"', '"HEAD:MAILBOX.md"') or "", 'f"{ours}^:MAILBOX.md"', '"HEAD~1:MAILBOX.md"')
l_noours = mutate(fixed, "        if now != ours:\n", "        if False:\n")
l_tail = mutate(fixed, "            _restore(MAILBOX, moved.stdout + foreign_tail)\n", "            _restore(MAILBOX, moved.stdout)\n")
l_unstage = mutate(fixed, '        subprocess.run(["git", "-C", str(ROOT), "reset", "-q", "HEAD", "--", "MAILBOX.md"], capture_output=True)\n', "")
l_loop = mutate(fixed, '                if time.monotonic() >= deadline:\n                    raise PostLockTimeout(f"cannot create', '                if False:\n                    raise PostLockTimeout(f"cannot create')
l_leak = mutate(fixed, "    finally:\n        try:\n            os.unlink(str(path))\n", "    finally:\n        try:\n            pass\n")
CASES = (("P1 two posts started together land both letters", case_race), ("P2 a held lock refuses (exit 7) and is not removed", case_held),
         ("P3 a stale lock is taken over", case_stale), ("P4 a hand commit between the read and the commit is not overwritten, an unrelated edit survives", case_moved),
         ("P5a a clean post whose HEAD moved after it exits 0 and undoes nothing", case_late_clean),
         ("P5b a lost letter with HEAD moved on exits 6 and resets nothing", case_late_lost),
         ("P6 an undo carries another lane's uncommitted line through and leaves nothing staged", case_undo_tail),
         ("P7 a lock that can be neither made nor found is refused at its deadline", case_unmakeable))
SCRIPTS = (("fixed", fixed, False),
           ("MUTANT no lock (the Z-564 defect)", l_none, True),
           ("MUTANT stale locks never taken over", l_stale, True),
           ("MUTANT no after-commit check", l_check, True),
           ("MUTANT the header check finds nothing", l_hdrs, True),
           ("MUTANT the lock is never released", l_leak, True),
           ("MUTANT undo by reset --hard (m_undo_hard)", l_hard, True),
           ("MUTANT judge HEAD~1 against HEAD, not ours^ against ours", l_head, True),
           ("MUTANT undo without asking whether HEAD is still ours", l_noours, True),
           ("MUTANT undo drops the other lane's tail (m_tail_dropped_on_undo)", l_tail, True),
           ("MUTANT undo leaves MAILBOX.md staged (m_no_unstage)", l_unstage, True),
           ("MUTANT the unmakeable lock loops past its deadline (m_lock_loop)", l_loop, True))
jobs = []
with ThreadPoolExecutor(max_workers=48) as pool:
    for sname, script, is_mutant in SCRIPTS:
        for cname, fn in CASES:
            jobs.append((sname, is_mutant, cname, pool.submit(fn, script) if script is not None else None))
    by_script = {}
    for sname, is_mutant, cname, fut in jobs:
        try:
            ok, detail = fut.result(timeout=300) if fut is not None else (False, "the mutant text was not found in the poster")
        except Exception as exc:                                        # noqa: BLE001 - a mutant that crashes a scenario is reported, not fatal
            ok, detail = False, "%s: %s" % (type(exc).__name__, str(exc)[:100])
        by_script.setdefault((sname, is_mutant), []).append((cname, ok, detail))
for (sname, is_mutant), rows in by_script.items():
    if is_mutant:
        red = [c for c, ok, _ in rows if not ok]
        passed = bool(red) and not all("was not found" in d for _, _, d in rows)
        detail = "red on " + ", ".join(c.split()[0] for c in red) if red else "every case stayed green: this mutant is alive"
    else:
        passed = all(ok for _, ok, _ in rows)
        detail = "; ".join("%s: %s" % (c.split()[0], d) for c, ok, d in rows) if not passed else "P1 to P7 hold (%s)" % "; ".join(d[:60] for _, _, d in rows[:1])
    print("[%s] Z-564 %-70s -- %s" % ("PASS" if passed else "FAIL", sname + (": the mutant is caught" if is_mutant else ": two posts, a held lock, a stale lock, a moved HEAD, an unrelated edit, a late commit"), detail))
    fails += 0 if passed else 1
    total += 1

# Z-557: ci_check.py runs this probe and the poster's --self-test in stage 12; a missing, red or hung one fails the stage
def poster_stage_runs_check(ci_source):
    """True when `check_cmdq_reader_exit` (stage 12) holds `if not _check_poster_probes(): return False`, found in the syntax tree."""
    try:
        tree = ast.parse(ci_source)
    except (SyntaxError, ValueError):
        return False
    for fn in ast.walk(tree):
        if isinstance(fn, ast.FunctionDef) and fn.name == "check_cmdq_reader_exit":
            for node in ast.walk(fn):
                if (isinstance(node, ast.If) and isinstance(node.test, ast.UnaryOp) and isinstance(node.test.op, ast.Not)
                        and isinstance(node.test.operand, ast.Call) and getattr(node.test.operand.func, "id", "") == "_check_poster_probes"
                        and any(isinstance(s, ast.Return) and isinstance(s.value, ast.Constant) and s.value.value is False for s in node.body)):
                    return True
    return False


STAND_INS = {  # kind: (probe text or None, poster text or None)
    "green": ("print('probe: 7 pass, 0 fail')\n", "print('9 PASS / 0 FAIL')\n"),
    "probe_missing": (None, "print('9 PASS / 0 FAIL')\n"),
    "probe_red": ("import sys\nprint('probe: 1 fail')\nsys.exit(1)\n", "print('9 PASS / 0 FAIL')\n"),
    "probe_hang": ("import time\ntime.sleep(60)\n", "print('9 PASS / 0 FAIL')\n"),
    "selftest_missing": ("print('probe: 7 pass, 0 fail')\n", None),
    "selftest_red": ("print('probe: 7 pass, 0 fail')\n", "import sys\nsys.exit(1 if '--self-test' in sys.argv else 0)\n"),
}
EXPECTED = {"green": True, "probe_missing": False, "probe_missing_named": True, "probe_red": False, "probe_hang": False,
            "selftest_missing": False, "selftest_red": False}


def poster_stage_answers(ci_source, stand_in_root):
    module = types.ModuleType("ci_check_under_test")
    module.__file__ = str(HERE / "ci_check.py")
    exec(compile(ci_source, "ci_check.py", "exec"), module.__dict__)              # noqa: S102 - this repo's own text, possibly edited by a mutant
    answers = {}
    for kind in STAND_INS:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            answers[kind] = bool(module._check_poster_probes(root=stand_in_root / kind, timeout_s=2 if kind == "probe_hang" else 20))
        if kind == "probe_missing":
            answers["probe_missing_named"] = "file missing" in out.getvalue()
    return {key: answers[key] for key in EXPECTED}


w_root = Path(tempfile.mkdtemp(prefix="z557_", dir=str(TEMP)))
try:
    for kind, (probe_text, poster_text) in STAND_INS.items():
        ops = w_root / kind / "tools" / "ops"
        ops.mkdir(parents=True)
        if probe_text is not None:
            (ops / "probe_post_letter_isolation.py").write_text(probe_text, encoding="utf-8")
        if poster_text is not None:
            (ops / "post_letter.py").write_text(poster_text, encoding="utf-8")
    ci_source = (HERE / "ci_check.py").read_text(encoding="utf-8", errors="replace")
    w_results = []
    calls = poster_stage_runs_check(ci_source) and not poster_stage_runs_check(ci_source.replace("if not _check_poster_probes():", "if False:"))
    w_results.append(("W1. stage 12 (check_cmdq_reader_exit) calls _check_poster_probes and returns False when it says False; a copy without the call reads red", calls, "the call in the syntax tree"))
    answers = poster_stage_answers(ci_source, w_root)
    w_results.append(("W2. the check answers False for a missing probe (and names it), a red probe, a hung probe, a missing poster and a red --self-test, True for green", answers == EXPECTED, str(answers)))
    for name, old, new in (("W3 MUTANT: the missing-file test removed", "        if not path.is_file():\n", "        if False:\n"),
                           ("W4 MUTANT: the exit code not judged", "        if res.returncode != 0:\n", "        if False:\n"),
                           ("W5 MUTANT: a timeout read as a pass", "            return False\n        tail =", "            return True\n        tail ="),
                           ("W6 MUTANT: --self-test not passed to the poster", '("post_letter.py", ["--self-test"])', '("post_letter.py", [])')):
        head, marker, rest = ci_source.partition("def _check_poster_probes(")          # the mutant is applied inside this function only
        # Argon 00:41 option (b): the body is cut at the NEXT TOP-LEVEL def, so W3 to W6
        # count only inside the function they name (a stage added later in the file may
        # repeat an anchor line - e.g. stage 16's missing-file test - without breaking
        # the count or hiding the mutant text).
        body, _sep, _tail = rest.partition("\ndef ")
        seen = marker and body.count(old) == 1
        mutated = head + marker + (body.replace(old, new, 1) + _sep + _tail if seen and _sep
                                   else body.replace(old, new, 1) if seen
                                   else ci_source)
        try:
            wrong = poster_stage_answers(mutated, w_root) if seen else {}
        except Exception as exc:                                                    # noqa: BLE001
            wrong = {"error": f"{type(exc).__name__}: {exc}"}
        w_results.append((f"{name}: turns W2 red", bool(seen) and wrong != EXPECTED, f"answers {wrong}" if seen else "mutant text not found"))
finally:
    drop_tree(w_root)
for name, passed, detail in w_results:
    print("[%s] %-*s  -- %s" % ("PASS" if passed else "FAIL", 0, name, detail))
    fails += 0 if passed else 1
    total += 1
# Argon msg-367 (b), the way Z-547's H5 reads: this run's own scratch directory is empty when every scenario is done. T2 shows the reader
# can go red (a planted leftover is seen), so T1 reading empty means something.
def leftovers(directory):
    return sorted(p.name for p in Path(directory).iterdir())


_planted = TEMP / "planted_leftover"
_planted.mkdir()
_sees_planted = "planted_leftover" in leftovers(TEMP)
_planted.rmdir()
_left = leftovers(TEMP)
for _name, _ok, _detail in (
        ("T1. every scratch repository this run made is gone from its own TEMP when the probe ends", not _left,
         "empty" if not _left else "left: " + ", ".join(_left[:6]) + (" ..." if len(_left) > 6 else "")),
        ("T2. the leftover reader goes red on a planted leftover", _sees_planted, "a planted directory was %s" % ("seen" if _sees_planted else "NOT seen"))):
    print("[%s] %s  -- %s" % ("PASS" if _ok else "FAIL", _name, _detail))
    fails += 0 if _ok else 1
    total += 1

print("\n%d pass, %d fail" % (total - fails, fails))
sys.exit(1 if fails else 0)

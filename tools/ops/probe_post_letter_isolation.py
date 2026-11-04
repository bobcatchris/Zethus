"""Z-493: prove post_letter commits its OWN letter and leaves another lane's uncommitted letter alone.

Builds a throwaway git repo under Temp (never the shared checkout, never the real mailbox), with a MAILBOX.md at HEAD, then:
  1. writes a FOREIGN letter into MAILBOX.md without committing it (the state ZCode-1's 18:52 and 19:49 letters were in);
  2. runs post_letter.py as a third party would;
  3. requires: my letter IS in the commit, the foreign letter is NOT in the commit, and the foreign letter IS still in the
     working tree afterwards - which is the whole point, since a fix that commits it or drops it is not a fix.

The old code (commit --only MAILBOX.md) fails step 3 by construction; that is the mutant, kept here so the test is shown to be
load-bearing rather than assumed to be.
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

TEMP = Path(r"S:\Zethus\Temp")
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
        shutil.rmtree(root, ignore_errors=True)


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
        shutil.rmtree(root, ignore_errors=True)


fixed = SRC.read_text(encoding="utf-8")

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
print("\n%d pass, %d fail" % (total - fails, fails))
sys.exit(1 if fails else 0)

"""The two hand-written ledgers carry text, not shell escapes: no control characters in BOARD.md or MAILBOX.md.

Both files are written by agents through shells, and a writer that piped its text through `echo -e`/`printf` left the
expanded form behind: "a9ed4ec" was stored as BEL+"9ed4ec", "backend" as BS+"ackend", "e2fb2649" as ESC+"2fb2649",
"f803251d" as FF+"803251d", "version" as VT+"ersion", and two NULs stood where an "a" belonged. On 2026-11-12 the
board and the mailbox held 116 such characters, and every one of them was inside evidence: commit SHAs on DONE rows.

They were repaired by restoring the letter each escape names (`\\a` a, `\\b` b, `\\v` v, `\\f` f, `\\e` e, and a NUL
before a hex run an a). This probe is what keeps them repaired: a control character outside TAB/CR/LF in either file
fails the gate, and the failure line names the offset and the text around it so the repair is mechanical.

TAB is deliberately not a failure: a real tab separates a timestamp from a path in MAILBOX.md, so a tab is
whitespace here, not corruption. The count is printed so a sudden jump is visible.

CPU only, no card, no gateway, writes nothing. `--mutants` proves each rule can fail by planting the character in a
string in memory rather than in a file.
"""

from __future__ import annotations

import io
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FILES = ("BOARD.md", "MAILBOX.md")

# Everything a shell escape can leave behind, minus TAB (0x09), LF (0x0a) and CR (0x0d).
BAD = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
ESCAPE_OF = {0x07: "\\a", 0x08: "\\b", 0x0B: "\\v", 0x0C: "\\f", 0x1B: "\\e", 0x00: "\\0"}

CHECKS: list[tuple[str, bool, str]] = []


def scan(name: str, text: str, want_tabs: int | None = None) -> list[str]:
    """Return the failure lines for one file's text; empty when it is clean."""
    bad = list(BAD.finditer(text))
    tabs = text.count("\t")
    lines = []
    for match in bad[:10]:
        off = match.start()
        around = text[max(0, off - 50):off + 40].replace("\r", " ").replace("\n", " | ")
        lines.append(f"{name}:{off}: {ESCAPE_OF.get(ord(match.group()), hex(ord(match.group())))} "
                     f"left in the text, it lost its letter ...{around}...")
    if len(bad) > 10:
        lines.append(f"{name}: {len(bad) - 10} further control character(s) after the tenth")
    if want_tabs is not None and tabs != want_tabs:
        lines.append(f"{name}: {tabs} tab(s), the baseline records {want_tabs} (a jump means a writer changed)")
    return lines


def check_files() -> bool:
    CHECKS.clear()
    ok = True
    for name in FILES:
        path = ROOT / name
        if not path.is_file():
            CHECKS.append((name, False, f"{name} is missing: the ledger this gate reads is not there"))
            ok = False
            continue
        text = io.open(path, encoding="utf-8", newline="").read()
        failures = scan(name, text)
        tabs = text.count("\t")
        CHECKS.append((name, not failures, failures[0] if failures else f"clean; {tabs} tab(s) are whitespace"))
        print(f"[{'PASS' if not failures else 'FAIL'}] {name}: {len(text)} chars, {tabs} tab(s), "
              f"{'no control characters' if not failures else failures[0]}")
        for line in failures[1:]:
            print(f"       {line}")
        ok = ok and not failures
    return ok


MUTANTS = (
    ("BEL before a SHA", "landed \x079ed4ec (2 commits)", "BOARD.md"),
    ("BS inside a path", "read from \x08ackend/app/main.py", "MAILBOX.md"),
    ("FF before a SHA", "at cbc9f44d, \x0c803251d, 8936868e", "BOARD.md"),
    ("ESC inside a SHA", "the restack's \x1b2fb2649 plus Z-454", "MAILBOX.md"),
    ("VT inside a word", "a core whose \x0bersion never answers", "MAILBOX.md"),
    ("NUL before a hex run", "resolved onto \x00fe178be because", "MAILBOX.md"),
)


def run_mutants() -> int:
    failures = 0
    for label, text, name in MUTANTS:
        lines = scan(name, text)
        if lines:
            print(f"[PASS] mutant {label}: caught ({lines[0].split(': ')[-1][:60]})")
        else:
            print(f"[FAIL] mutant {label}: NOT caught, the rule does not see this escape")
            failures += 1
    clean = "landed 9ed4ec, a9ed4ec, f803251d and e2fb2649 on main"
    if scan("BOARD.md", clean):
        print("[FAIL] mutant control: a clean line was reported as dirty")
        failures += 1
    else:
        print("[PASS] mutant control: a clean line stays clean")
    if failures:
        print(f"{failures} of {len(MUTANTS) + 1} mutant(s) were not killed")
        return 1
    print(f"{len(MUTANTS) + 1}/{len(MUTANTS) + 1} mutants killed")
    return 0


def main(argv: list[str]) -> int:
    if "--mutants" in argv:
        return run_mutants()
    ok = check_files()
    print()
    if not ok:
        print("the ledgers carry control characters: restore the letter each escape names (see this probe's header)")
        return 1
    print(f"{len(CHECKS)}/{len(CHECKS)} files clean: BOARD.md and MAILBOX.md carry text, not shell escapes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

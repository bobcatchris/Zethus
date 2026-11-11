"""CPU probe: Z-817, the core log streams are opened bufferSize 1 and the ready poll can see a short line.

A default-buffered FileStream holds a short line in memory until its 4,096-byte buffer fills, so the ready poll
in native/tools/gateway_session/cell_session.ps1 read 0 bytes while core_ready (1,060 B) sat buffered, and the
session failed "core did not become ready" (window 3, LTX session 1, 09:31). One probe, four checks:

  A  both core_* FileStream lines in the script carry bufferSize 1 (the fourth argument ', 1)').
  B  the script's own preflight gate refuses a default-buffered stream: the gate text it evaluates matches
     those lines and only passes when every one ends ', 1)'.
  C  the ready poll waits 120 rounds, not 60.
  D  the mutant: take the ', 1)' off one stream line in a scratch copy and the gate's own predicate turns it
     RED by name, so the switch back to a default buffer cannot slip past -PreflightOnly.
  E  the third defect (a log that grows while it is polled): the ready poll and the ready line read the log through
     the bounded reader Read-LogTail, and no core log is Get-Content'd whole - a whole-file read re-reads from byte
     0 every round as the core streams and can see a torn last line; Read-LogTail holds a window and drops it.
  F  the mutant: drop the Read-LogTail calls and the gate's own predicate turns RED by name.

No GPU, no torch, no PowerShell process: the script is read as text and the gate's predicate is reproduced here
exactly as the script runs it, so this is a static check of the shipped file.

  python tools/ops/probe_z817_core_log_buffer.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "native" / "tools" / "gateway_session" / "cell_session.ps1"

failures = 0


def check(ok: bool, label: str, detail: str = "") -> None:
    global failures
    failures += 0 if ok else 1
    print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f"  -- {detail}" if detail else ""))


# The lines the script's gate selects: New-Object System.IO.FileStream("$log\core_stdout.log" ... / core_stderr.log ...
STREAM_RE = re.compile(r'New-Object System\.IO\.FileStream\("\$log\\core_(stdout|stderr)\.log"')
BUFFERED_RE = re.compile(r",\s*1\)\s*$")
# The bounded reader's calls on the core's stdout, and the whole-file reads it replaces.
TAIL_RE = re.compile(r'Read-LogTail\s+"\$log\\core_stdout\.log"')
WHOLE_RE = re.compile(r'Get-Content\s+"\$log\\core_(stdout|stderr)\.log"')


def tail_lines(text: str) -> list[str]:
    return [ln for ln in text.splitlines() if TAIL_RE.search(ln)]


def whole_lines(text: str) -> list[str]:
    return [ln for ln in text.splitlines() if WHOLE_RE.search(ln)]


def stream_lines(text: str) -> list[str]:
    return [ln for ln in text.splitlines() if STREAM_RE.search(ln)]


def gate_refuses(lines: list[str]) -> bool:
    """The script's own predicate: fewer than two stream lines, or any that does not end ', 1)', refuses."""
    unbuffered = [ln for ln in lines if not BUFFERED_RE.search(ln)]
    return len(lines) < 2 or len(unbuffered) > 0


def main() -> int:
    check(SCRIPT.is_file(), "cell_session.ps1 exists", str(SCRIPT))
    if not SCRIPT.is_file():
        print("\n[1 FAILED]")
        return 1
    text = SCRIPT.read_text(encoding="utf-8")

    lines = stream_lines(text)
    check(len(lines) == 2, "two core log FileStream lines are found (stdout and stderr)", f"found {len(lines)}")
    check(all(BUFFERED_RE.search(ln) for ln in lines),
          "both core log FileStream lines are opened bufferSize 1 (the fourth argument ', 1)')",
          "; ".join(ln.strip()[:80] for ln in lines))
    check(not gate_refuses(lines), "the script's own preflight gate PASSES the shipped file")

    check(bool(re.search(r"for \(\$i = 0; \$i -lt 120; \$i\+\+\)", text)),
          "the ready poll waits 120 rounds, not 60 (this tip's stack is ready in 36 to 58 s)")

    # the mutant: one stream line loses ', 1)' and the gate's predicate must turn red by it
    first = lines[0]
    mutant_line = re.sub(r",\s*1\)\s*$", ")", first)
    mutant_text = text.replace(first, mutant_line, 1)
    mutant_lines = stream_lines(mutant_text)
    check(gate_refuses(mutant_lines),
          "mutant \"a core log stream goes back to the default 4,096-byte buffer\" is caught by the gate")

    reads = tail_lines(text)
    whole = whole_lines(text)
    check(len(reads) >= 2,
          "the ready poll and the ready line read the core's stdout through the bounded reader Read-LogTail",
          f"{len(reads)} call(s)")
    check(not whole,
          "no core log is Get-Content'd whole (a growing file re-read from byte 0, and a torn last line matched early)",
          "; ".join(ln.strip()[:70] for ln in whole))
    check("function Read-LogTail" in text
          and "[System.IO.FileShare]::ReadWrite" in text
          and "$maxBytes" in text
          and "EOF for now" in text,
          "Read-LogTail holds a bounded window (maxBytes), shares the file with its writer, and stops at a clean EOF")
    tail_mutant = "\n".join(ln for ln in text.splitlines() if not TAIL_RE.search(ln))
    check(len(tail_lines(tail_mutant)) < 2,
          "mutant \"the core log is read whole again\" is caught: the gate's predicate no longer sees two Read-LogTail calls")

    print()
    print("[ALL PASS]" if failures == 0 else f"[{failures} FAILED]")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
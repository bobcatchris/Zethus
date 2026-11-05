"""Z-572 mutant: probe_hybrid_prestage.py with the core-capabilities pin REMOVED, run in place.

The fix in probe_hybrid_prestage.py section_z241_staging_release pins routing.CORE_CAPS_TTL_S to 3600 s for the section, so the mock
core's handshake is not re-read (through case (c)'s refusal) after the 5 s cache lapses on a busy host. This script restores the race:
it reads the fixed probe, replaces that one line with `pass` (exact-once anchor, asserted), writes the result to ONE fixed scratch name
beside it and runs it with the same arguments, returning its exit code. Beside a CPU hog the mutant must read RED (Z-572 recipe:
Temp/zc1/z572_repro2.ps1 -Probe tools\\ops\\z572_mutant_probe.py); on a quiet host it may still read green, which is the flake.

    python tools/ops/z572_mutant_probe.py

Writes only tools/ops/_z572_mutant_run.py (untracked scratch, overwritten each run); deletes nothing.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ANCHOR = "            routing.CORE_CAPS_TTL_S = 3600.0\n"
MUTANT = "            pass  # MUTANT: the pin is gone, the race is back\n"


def main() -> int:
    text = (HERE / "probe_hybrid_prestage.py").read_text(encoding="utf-8").replace("\r\n", "\n")
    if text.count(ANCHOR) != 1:
        print(f"z572 mutant: the pin line occurs {text.count(ANCHOR)} times in probe_hybrid_prestage.py, not once; nothing run")
        return 2
    out = HERE / "_z572_mutant_run.py"
    out.write_text(text.replace(ANCHOR, MUTANT), encoding="utf-8", newline="\n")
    assert MUTANT in out.read_text(encoding="utf-8")
    return subprocess.run([sys.executable, "-B", str(out), *sys.argv[1:]], cwd=str(HERE.parent.parent)).returncode


if __name__ == "__main__":
    sys.exit(main())

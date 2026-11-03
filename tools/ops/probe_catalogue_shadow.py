"""CPU probe (hygiene only, no GPU, no torch): a shadowed model id is announced once per pair, not on every scan.

Z-396. ``_discover_models`` rebuilds the catalogue on every request. A second file with the same stem used to print
its ``[catalogue] refusing duplicate model id`` line on every one of those rebuilds, so the owner's session log
carried the same two lines hundreds of times. The refusal itself stays (one id, one row, the file closest to the
family's own directory wins); only the repetition goes.

  A  a deeper copy that sorts after the canonical file: ten scans print exactly one line, naming the id, both
     paths and the winner; the list answers the same ids on every scan.
  B  a deeper copy that sorts before the canonical file (it is listed first, then replaced): the same, one line.
  C  two different pairs print one line each (the guard keys on the pair, not on a single global flag).
  D  a clean tree prints nothing, however often it is scanned.
  E  the mutant: with the announced-set emptied before every scan the line comes back on every scan, so the checks
     above are the ones that would turn red.

    python tools/ops/probe_catalogue_shadow.py
"""
from __future__ import annotations

import contextlib
import io
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app import main as gateway                         # noqa: E402

assert "torch" not in sys.modules, "the gateway side must stay torch-free"

failures = 0


def check(ok: bool, label: str, detail: str = "") -> None:
    global failures
    failures += 0 if ok else 1
    print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f"  -- {detail}" if detail else ""))


def touch(root: Path, rel: str) -> None:
    target = root / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"\0" * 16)


def scans(n: int, reset_each: bool = False) -> tuple[list[str], list[list[str]]]:
    lines: list[str] = []
    id_lists: list[list[str]] = []
    for _ in range(n):
        if reset_each:
            gateway._ANNOUNCED_SHADOWS.clear()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            models = gateway._discover_models()
        lines += [ln for ln in buf.getvalue().splitlines() if ln.startswith("[catalogue]")]
        id_lists.append(sorted((m["model_id"], m["relative_path"]) for m in models))
    return lines, id_lists


work = Path(tempfile.mkdtemp(prefix="zethus_probe_shadow_", dir=str(ROOT / "Temp") if (ROOT / "Temp").is_dir() else None))
real_dir = gateway.config.CKPTS_DIR
try:
    gateway.config.CKPTS_DIR = work

    # -- A. the deeper copy sorts after the canonical file ------------------------------------------------
    touch(work, "krea/krea_a.safetensors")
    touch(work, "krea/zz_download/krea_a.safetensors")
    gateway._ANNOUNCED_SHADOWS.clear()
    lines, ids = scans(10)
    check(len(lines) == 1, "A: ten scans, one line for the shadowed pair", f"{len(lines)} line(s)")
    one = lines[0] if lines else ""
    check("krea_a" in one and "krea/krea_a.safetensors" in one and "krea/zz_download/krea_a.safetensors" in one,
          "A: the line names the id and both paths", one)
    check("krea/krea_a.safetensors wins" in one, "A: the line names the winner", one)
    check(all(i == ids[0] for i in ids) and ids[0] == [("krea_a", "krea/krea_a.safetensors")],
          "A: every scan answers the same single row, the canonical path", str(ids[0]))

    # -- B. the deeper copy sorts first and is replaced ---------------------------------------------------
    shutil.rmtree(work / "krea")
    touch(work, "krea/krea_b.safetensors")
    touch(work, "krea/aa_download/deep/krea_b.safetensors")
    gateway._ANNOUNCED_SHADOWS.clear()
    lines, ids = scans(10)
    check(len(lines) == 1, "B: replaced pair, ten scans, one line", f"{len(lines)} line(s)")
    one = lines[0] if lines else ""
    check("krea/krea_b.safetensors wins" in one and "krea/aa_download/deep/krea_b.safetensors" in one,
          "B: the line names the winner and the shadowed path", one)
    check(all(i == ids[0] for i in ids) and ids[0] == [("krea_b", "krea/krea_b.safetensors")],
          "B: every scan answers the same single row, the canonical path", str(ids[0]))

    # -- C. two pairs, one line each ----------------------------------------------------------------------
    touch(work, "krea/krea_c.safetensors")
    touch(work, "krea/zz_download/krea_c.safetensors")
    gateway._ANNOUNCED_SHADOWS.clear()
    lines, ids = scans(10)
    check(len(lines) == 2 and len(set(lines)) == 2, "C: two shadowed pairs, ten scans, two distinct lines",
          f"{len(lines)} line(s)")

    # -- E. the mutant: the set emptied before each scan brings the repetition back ----------------------
    lines_mut, _ = scans(10, reset_each=True)
    check(len(lines_mut) >= 10, "E: mutant (no memory between scans) prints on every scan, so A to C would go red",
          f"{len(lines_mut)} line(s)")

    # -- D. a clean tree prints nothing -------------------------------------------------------------------
    shutil.rmtree(work / "krea")
    touch(work, "krea/krea_d.safetensors")
    touch(work, "krea/krea_e.safetensors")
    gateway._ANNOUNCED_SHADOWS.clear()
    lines, ids = scans(10)
    check(lines == [], "D: a clean tree prints no catalogue line in ten scans", f"{len(lines)} line(s)")
    check(len(ids[0]) == 2, "D: both files listed", str(ids[0]))
finally:
    gateway.config.CKPTS_DIR = real_dir
    shutil.rmtree(work, ignore_errors=True)

print(f"\n{'ALL PASS' if not failures else str(failures) + ' FAILED'}")
sys.exit(1 if failures else 0)

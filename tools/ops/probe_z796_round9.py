"""CPU probe: Z-796 round 9, the deliberate breakages actually run (not just written).

WorkBuddy wrote round 9 (Temp/wb/f1_sample/round9_list.md) as twelve product-line mutants, each naming the
probe that must go red and the check by name. "NOTHING HAS BEEN RUN" is that file's own last word. This runs
them: for each row it replaces that one line in the product source, runs the named probe, asserts the named
check goes RED, then restores the file and checks its blob hash is back. A row whose edit finds no anchor, or
whose probe stays green, or whose check is not the one that goes red, is a finding and fails this probe.

Row 10 is out of scope here: it edits frontend/src/components/stage/Stage.tsx and needs probe_generating_shot.mjs,
neither of which is on main. The eleven rows below are the ones main's tree can run; the probe says so.

No GPU, no torch. Node probes bundle with esbuild and open Chrome through bred_harness; the python-backed
probe_develop.mjs is told which python to use, and prints SKIP if it cannot (that SKIP is not a pass here).

  python tools/ops/probe_z796_round9.py
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OPS = ROOT / "tools" / "ops"
NODE = os.environ.get("ZETHUS_NODE", "node")

failures = 0


def check(ok: bool, label: str, detail: str = "") -> None:
    global failures
    failures += 0 if ok else 1
    print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f"  -- {detail}" if detail else ""))


def blob(path: Path) -> str:
    return hashlib.sha1(b"blob %d\0" % path.stat().st_size + path.read_bytes()).hexdigest()


def run_probe(probe: str) -> tuple[int, str]:
    env = dict(os.environ)
    env.setdefault("ZETHUS_PYTHON", str(ROOT / "backend" / ".venv" / "Scripts" / "python.exe"))
    env.setdefault("TEMP", str(ROOT / "Temp"))
    env.setdefault("TMP", str(ROOT / "Temp"))
    p = subprocess.run([NODE, str(OPS / probe)], cwd=str(ROOT), capture_output=True, text=True, env=env)
    return p.returncode, p.stdout + p.stderr


# probe -> (product file, the one line as it is now, the one line as the mutant has it, the check that must go red)
ROWS = [
    ("probe_use_develop_progress.mjs", "frontend/src/lib/develop.ts",
     "return reading > current.progress ? { jobKey, progress: reading } : current;",
     "return reading !== current.progress ? { jobKey, progress: reading } : current;",
     "the progress holds its high-water mark through a decode step (still 80)"),
    ("probe_develop.mjs", "frontend/src/lib/develop.ts",
     "export const DEVELOP_BLUR_SHARE = 0.035;",
     "export const DEVELOP_BLUR_SHARE = 0.04;",
     "blur at step 0 = 3.5% of the shorter side"),
    ("probe_develop.mjs", "frontend/src/lib/develop.ts",
     "return Number.isFinite(value) ? Math.min(1, Math.max(0, value)) : 0;",
     "return Number.isFinite(value) ? Math.min(1, value) : 0;",
     "blur clamps below zero progress"),
    ("probe_develop.mjs", "frontend/src/lib/develop.ts",
     "return shortSide * DEVELOP_BLUR_SHARE * Math.pow(1 - clamp01(progress), 1.6);",
     "return shortSide * DEVELOP_BLUR_SHARE * Math.pow(1 - clamp01(progress), 2);",
     "still soft halfway (about a third of the blur left)"),
    ("probe_develop.mjs", "frontend/src/lib/develop.ts",
     "return 1 + (blurPx * 2.4) / shortSide;",
     "return 1 + (blurPx * 2) / shortSide;",
     "zoom pushes the blur fringe out of the box (2.4 radii over the side)"),
    ("probe_develop.mjs", "frontend/src/lib/develop.ts",
     'sample !== null && sample.status === "denoising" && sample.totalSteps > 0',
     "sample !== null && sample.totalSteps > 0",
     "Prompt+ tokens do not move the curve (200/768)"),
    ("probe_develop.mjs", "frontend/src/lib/develop.ts",
     "const current = state.jobKey === jobKey ? state : { jobKey, progress: 0 };",
     "const current = state;",
     "a new job restarts from 0"),
    ("probe_develop.mjs", "frontend/src/lib/develop.ts",
     "return next.step * previousTotal >= (previous.step ?? 0) * next.totalSteps;",
     "return next.step * previousTotal > (previous.step ?? 0) * next.totalSteps;",
     "item progress: the same step is applied"),
    ("probe_develop.mjs", "frontend/src/lib/develop.ts",
     'const unit = status === "loading" ? "Loading" : status === "decoding_vae" ? "Decoding" : "Step";',
     'const unit = status === "loading" ? "Load" : status === "decoding_vae" ? "Decoding" : "Step";',
     "counter: loading reads 'Loading 7/24'"),
    ("probe_core_phase_status.mjs", "frontend/src/lib/develop.ts",
     'if (status === "encoding") return "Encoding the prompt";',
     'if (status === "encoding") return "Encoding";',
     "the Stage's counter row exists (live) and names the work"),
    ("probe_core_phase_status.mjs", "frontend/src/lib/develop.ts",
     'if (status === "finalising") return "Finishing";',
     'if (status === "finalising") return "Done";',
     "a phase with no step count never prints a 0/11 fraction"),
]


def red_lines(out: str, name: str) -> list[str]:
    return [ln for ln in out.splitlines() if ln.startswith("FAIL") and name in ln]


ROUND9_ROW = [1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12]   # round 9's own row numbers; row 10 (Stage.tsx) is out of scope


def main() -> int:
    print(f"round 9: {len(ROWS)} of the 12 rows run here (row 10 needs Stage.tsx + probe_generating_shot, absent on main)\n")
    for row_no, (probe, prod, before, after, want_red) in zip(ROUND9_ROW, ROWS):
        path = ROOT / prod
        original = path.read_text(encoding="utf-8")
        blob_before = blob(path)
        n = original.count(before)
        if n != 1:
            check(False, f"round-9 row {row_no} ({probe}): the from-line appears exactly once in {prod}", f"found {n}")
            continue
        try:
            path.write_text(original.replace(before, after, 1), encoding="utf-8")
            rc, out = run_probe(probe)
            reds = red_lines(out, want_red)
            check(bool(reds), f"round-9 row {row_no} ({probe}): the named check goes red under its own line mutant",
                  f"wanted red: {want_red!r}; got {len(reds)} matching FAIL line(s)")
            check(rc != 0, f"round-9 row {row_no} ({probe}): the probe exits nonzero under the mutant", f"exit {rc}")
        finally:
            path.write_text(original, encoding="utf-8")
        check(blob(path) == blob_before, f"round-9 row {row_no} ({probe}): {prod} is restored to its exact bytes",
              "blob differs after restore" if blob(path) != blob_before else "")
    print()
    print("[ALL PASS]" if failures == 0 else f"[{failures} FAILED]")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
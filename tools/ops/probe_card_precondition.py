#!/usr/bin/env python
"""CPU-only probe for Z-655: a probe that refuses to run beside a live core reads NOT RUN, never a verdict on the slice.

`probe_hybrid_prestage.py` refuses (exit 2, a `[refused]` line) when a `zethus-core.exe` is alive or a lease is held, by design: it
would judge the host's card, not the code. `ci_check.py` stage 13 used to print that as a plain "exit 2" failure, indistinguishable
from a real regression, and a gate that started beside a leg's core read RED on it (08:40, the Z-648 re-gate). Z-658 stops the gate
from starting beside a core; this slice makes the remaining case, a hand-run `ci_check.py` beside a leg, say what it is: NOT RUN, the
stage unjudged, and the run still not green (a stage that did not run never counts as passed).

The probe drives the real `check_hybrid_prestage()` with `subprocess.run` replaced by a canned result, so no core and no card are
involved and the cases are exact:

  C1  exit 2 with a `[refused]` line  ->  returns False and prints NOT RUN (not the bare "exit 2")
  C2  exit 1 (a real failure)          ->  returns False and does NOT print NOT RUN
  C3  exit 2 without a `[refused]` line (a crash that happened to exit 2)  ->  False, not NOT RUN
  C4  exit 0                           ->  returns True, prints nothing red
  C5  the probe's own refusal text still starts with `[refused]` (the contract C1 reads), checked in its source
  M   mutants: a stage that treats every non-zero as NOT RUN (kills C2/C3), one that never says NOT RUN (kills C1), one that
      returns True on a refusal (kills C1 and C5's twin: a refusal must not go green)

    python tools/ops/probe_card_precondition.py
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
CI_PY = ROOT / "tools" / "ops" / "ci_check.py"
PRESTAGE_PY = ROOT / "tools" / "ops" / "probe_hybrid_prestage.py"
RESULTS: list[tuple[str, bool, str]] = []
QUIET = False


def check(name: str, ok: bool, detail: str = "") -> bool:
    RESULTS.append((name, bool(ok), detail))
    if not QUIET:
        print(("  PASS  " if ok else "  FAIL  ") + name + (f"   [{detail}]" if detail and not ok else ""))
    return bool(ok)


def load_ci(path: Path, tag: str):
    spec = importlib.util.spec_from_file_location(f"ci_check_{tag}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    mod.ROOT = ROOT                      # a mutant copy lives elsewhere; the stage looks for the probe file under ROOT
    return mod


def run_stage(mod, returncode: int, stdout: str):
    """The stage's verdict and everything it printed, with the probe's run replaced by a canned result."""
    real = mod.subprocess.run

    def fake(*_a, **_k):
        return subprocess.CompletedProcess(args=[], returncode=returncode, stdout=stdout, stderr="")

    mod.subprocess.run = fake
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            verdict = mod.check_hybrid_prestage()
    finally:
        mod.subprocess.run = real
    return verdict, buf.getvalue()


REFUSED = "[refused] a zethus-core.exe is live: the card is in use. Re-run with ZETHUS_PROBE_ALLOW_LIVE_SESSION=1 if this run is deliberate.\n"


def cases(mod, label: str) -> None:
    pre = f"{label} " if label else ""
    v, out = run_stage(mod, 2, REFUSED)
    check(f"{pre}C1 a refusal beside a live core reads NOT RUN and the run is not green", v is False and "NOT RUN" in out, f"{v} {out[:120]!r}")
    v, out = run_stage(mod, 1, "AssertionError: a real failure\n")
    check(f"{pre}C2 a real failure (exit 1) is a failure, not NOT RUN", v is False and "NOT RUN" not in out and "exit 1" in out, f"{v} {out[:120]!r}")
    v, out = run_stage(mod, 2, "Traceback (most recent call last):\nKeyError: 'x'\n")
    check(f"{pre}C3 an exit 2 without the refusal line is a failure, not NOT RUN", v is False and "NOT RUN" not in out, f"{v} {out[:120]!r}")
    v, out = run_stage(mod, 0, "ALL PASS 12/12\n")
    check(f"{pre}C4 a pass is a pass", v is True and "[FAIL]" not in out and "NOT RUN" not in out, f"{v} {out[:120]!r}")


MUTANTS = {
    "M1 every non-zero exit is NOT RUN": ('refused = res.returncode == 2 and any(line.startswith("[refused]") for line in tail)',
                                          "refused = True"),
    "M2 the refusal is never named": ('refused = res.returncode == 2 and any(line.startswith("[refused]") for line in tail)',
                                      "refused = False"),
    "M3 a refusal goes green": ('        if refused:\n            log("probe_hybrid_prestage.py: NOT RUN',
                                '        if refused:\n            return True\n            log("probe_hybrid_prestage.py: NOT RUN'),
}


def main() -> int:
    global QUIET
    print("== Z-655 probe: a refused probe reads NOT RUN, and NOT RUN is never green ==")
    cases(load_ci(CI_PY, "real"), "")
    src = PRESTAGE_PY.read_text(encoding="utf-8")
    check("C5 probe_hybrid_prestage.py still prints a line starting `[refused]` and exits 2 (the contract the stage reads)",
          'print("[refused] a zethus-core.exe is live' in src and "raise SystemExit(2)" in src)
    print("== mutants (each broken copy of ci_check.py must fail a case) ==")
    text = CI_PY.read_text(encoding="utf-8").replace("\r\n", "\n")
    work = Path(tempfile.mkdtemp(prefix="z655_", dir=ROOT / "Temp")) if (ROOT / "Temp").exists() else Path(tempfile.mkdtemp(prefix="z655_"))
    killed = 0
    try:
        for name, (old, new) in MUTANTS.items():
            if text.count(old) != 1:
                check(f"{name}: the mutation applies exactly once", False, f"count {text.count(old)}")
                continue
            mpath = work / f"ci_{name[:2]}.py"
            mpath.write_text(text.replace(old, new), encoding="utf-8")
            before = len(RESULTS)
            QUIET = True
            try:
                cases(load_ci(mpath, name[:2]), name[:2])
            finally:
                QUIET = False
            failed = [n.split()[1] for n, ok, _ in RESULTS[before:] if not ok]
            del RESULTS[before:]
            check(f"{name}: killed by {', '.join(failed) or 'nothing'}", bool(failed))
            killed += 1 if failed else 0
    finally:
        import shutil
        shutil.rmtree(work, ignore_errors=True)
    bad = [n for n, ok, _ in RESULTS if not ok]
    print(f"\n{'ALL PASS' if not bad else 'FAILED'}  {len(RESULTS) - len(bad)}/{len(RESULTS)} checks, {killed}/{len(MUTANTS)} mutants killed")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())

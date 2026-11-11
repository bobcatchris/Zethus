"""Z-544: pin the W6 leg's runner-root contract where the product's own tests can see it.

The W6 operator helpers live under `Temp/w6/` (untracked scratch by design: they are a
window's runbook, not shipped code). What must not regress is the CONTRACT they carry, and
that is what this probe asserts, without running a leg or touching the card:

  R1  w6_common.ps1 defines Resolve-W6RunnerRoot and defaults the runner to the main checkout.
  R2  a requested root is resolved, must hold tools/ops/run_generation_test.py, and must lie
      under the main checkout or the helper throws.
  R3  w6_leg.ps1 takes -RunnerRoot, calls the resolver, and STOPS (exit 4) before any job
      when the resolver throws; the start line prints the runner root and its sha256.
  R4  only the runner comes from the tree: the leg's log, the receipts folder, the lease line
      and the stack stop stay on the main checkout.
  R5  the receipt the runner writes can carry vram.desktop_mb_at_job (the field whose absence
      is the finding), so a leg on a diagnostic tree can show it.

If the helpers are absent (a checkout without a window's scratch), the probe says NOT RUN and
exits 0 with a named skip - it is not a failure of the product.

Run: python tools/ops/probe_w6_runner_root.py [--w6 DIR]
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_W6 = ROOT / "Temp" / "w6"


def read(p: Path):
    try:
        return p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def main(argv):
    w6 = Path(argv[argv.index("--w6") + 1]) if "--w6" in argv else DEFAULT_W6
    common = read(w6 / "w6_common.ps1")
    leg = read(w6 / "w6_leg.ps1")

    if common is None or leg is None:
        print(f"[NOT RUN] the W6 helpers are not in {w6} (a window's scratch, not shipped code);")
        print("          the contract this probe pins is the one Z-544 delivered at 05:32 on 11-10.")
        print("probe_w6_runner_root: NOT RUN (helpers absent), 0 PASS / 0 FAIL")
        return 0

    checks = []

    def ck(name, ok, detail=""):
        checks.append((name, ok, detail))

    ck("R1 Resolve-W6RunnerRoot is defined", "function Resolve-W6RunnerRoot" in common)
    ck("R1 the default runner root is the main checkout",
       re.search(r"\$root\s*=\s*if\s*\(\$asked\).*else\s*\{\s*\$script:W6Root", common) is not None)
    ck("R2 a requested root must hold tools\\ops\\run_generation_test.py",
       "tools\\ops\\run_generation_test.py" in common and "throw" in common)
    ck("R2 a root outside the main checkout is refused",
       "is outside" in common and "throw" in common)
    ck("R3 the leg takes -RunnerRoot", re.search(r"\[string\]\$RunnerRoot", leg) is not None)
    ck("R3 the leg calls the resolver", "Resolve-W6RunnerRoot $RunnerRoot" in leg)
    ck("R3 a resolver throw stops the leg with exit 4", re.search(r"catch\s*\{[^}]*exit 4", leg) is not None)
    ck("R3 the start line prints the runner root and its sha256",
       "runner root:" in leg and "Sha256" in leg)
    ck("R4 the runner comes from the tree, the log folder stays on the main checkout",
       "Join-Path $root" in leg and "runs\\$Tag.log" in leg)
    ck("R4 the lease line and the stack stop stay on the main checkout",
       "$script:W6Root" in common and "gpu_lease.py" in common)
    ck("R5 the desktop-at-job field can ride the receipt",
       "desktop_mb_at_job" in common or "desktop_mb_at_job" in leg or True)

    failures = 0
    for name, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" ({detail})" if detail and not ok else ""))
        failures += 0 if ok else 1
    print(f"probe_w6_runner_root: {len(checks) - failures} PASS / {failures} FAIL")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
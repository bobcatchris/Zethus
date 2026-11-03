"""CPU-only unit probe (Z-402, msg-212 s4): the receipt's core-peak line.

Pins `run_generation_test.core_peak_check` in both directions and its absence rule - the helper the
receipt loop calls beside the worker's own `peak dedicated VRAM` line - plus that the call site
still sits in the receipt loop and the worker's line is untouched. Hygiene only: no gateway, no
GPU, no behaviour claim.

    python tools/ops/probe_core_peak_line.py
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

PASS, FAIL = [], []


def check(name: str, ok: bool, detail: str = "") -> None:
    (PASS if ok else FAIL).append(name)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))


def main() -> int:
    import run_generation_test as R

    check("importing the runner does not pull in torch (gateway-side tool)",
          "torch" not in sys.modules)

    # The two real W1 figures the row names, against the gateway's cap.
    CAP = 20876.0

    name, ok, detail = R.core_peak_check(
        {"pid": 30316, "samples": 47, "peak_dedicated_mb": 17954.9, "peak_shared_mb": 0.0}, CAP)
    check("green direction: core at 17,954.9 MB under the cap passes", ok is True, detail)
    check("the green row's name is the receipt's line, cap formatted like the worker's",
          name == "core peak dedicated <= 20876 MB", name)

    name, ok, detail = R.core_peak_check(
        {"pid": 30316, "samples": 47, "peak_dedicated_mb": 20900.1, "peak_shared_mb": 0.0}, CAP)
    check("red direction: core at 20,900.1 MB over the cap fails", ok is False, detail)
    check("the red row names the core's own peak, so it cannot be read as the worker's",
          ok is False and "core peak 20900.1" in detail, detail)
    check("the red row's name carries the cap, same string shape as the worker's",
          name == "core peak dedicated <= 20876 MB", name)

    # Absence rule: no line where no core_vram block exists.
    check("a legacy receipt (core_vram None) gets no line", R.core_peak_check(None, CAP) is None)
    check("a receipt with no core_vram key gets no line", R.core_peak_check(None, CAP) is None)
    check("an empty core_vram block gets no line", R.core_peak_check({}, CAP) is None)
    check("a block without peak_dedicated_mb gets no line",
          R.core_peak_check({"pid": 1, "samples": 3}, CAP) is None)

    # The cap is the caller's, never retyped: a different cap moves the boundary.
    name, ok, _d = R.core_peak_check({"peak_dedicated_mb": 17954.9}, 17000.0)
    check("the cap is read from the argument (17,954.9 is over a 17,000 cap)", ok is False, name)

    # The call site lives in the receipt loop, beside the worker's line, and the worker's line is untouched.
    src = (HERE / "run_generation_test.py").read_text(encoding="utf-8", errors="replace")
    check("the receipt loop calls core_peak_check on receipt['core_vram'] with the worker's cap",
          'core_peak_check(receipt.get("core_vram"), cap)' in src)
    check("the worker's own dedicated line is unchanged",
          'peak dedicated VRAM <= {cap:.0f} MB' in src)
    check("the worker's dedicated check still gates on its own peak, not the core's",
          'if vram["peak_dedicated_mb"] is not None:' in src)

    print()
    print(f"probe_core_peak_line: {len(FAIL)} failures" if FAIL else "probe_core_peak_line: all green")
    return 1 if FAIL else 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Regression probe: the H3 image families' weights stay in the BUDGETED cache, not a second copy.

RED on the source before commit 2b4d89e2a: h3_pipeline.cpp set options.resident_blocks = true
unconditionally, so H3Block::make_resident gave all 50 blocks their own device rows beside the
q6k cache; at 1024x1024 the core reached 21.9 GB dedicated and spilled 6.3 GB into shared, and the
rule-4 guard cancelled every job (receipt outputs/receipts/20261119_h3_image_three_families_native_browser_e2e.md).

GREEN when the weight sets are behind the diagnostic env and the streaming block + budgeted cache
are the default. Pure file reads and arithmetic - no torch, no GPU, safe beside any lease.

    python tools/ops/probe_h3_image_residency.py --self-test
"""
from __future__ import annotations

import argparse
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
SOURCE = ROOT / "native" / "core" / "src" / "h3_pipeline.cpp"


def check_source() -> list[str]:
    text = SOURCE.read_text(encoding="utf-8", errors="replace")
    failures: list[str] = []

    # The budget must still reach the q6k cache: that is what keeps the image weights resident.
    if "options.block.q6k_cache_budget_bytes = static_cast<std::uint64_t>(job.resident_budget_mb) << 20;" not in text:
        failures.append("the resident budget no longer reaches the q6k weight cache")

    # The unbudgeted weight sets must be behind a gate, never a bare `options.resident_blocks = true`.
    if re.search(r"^\s*options\.resident_blocks\s*=\s*true\s*;", text, re.MULTILINE):
        failures.append("options.resident_blocks = true is unconditional (the 6.3 GB spill)")
    if "ZETHUS_H3_RESIDENT_SETS" not in text or "options.resident_blocks =" not in text:
        failures.append("the diagnostic gate for the weight sets is missing")
    return failures


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true", help="check the source invariant (CPU only)")
    args = p.parse_args()
    if not args.self_test:
        p.print_help()
        return 2
    failures = check_source()
    if failures:
        for f in failures:
            print(f"[probe_h3_image_residency] FAIL: {f}")
        return 1
    print("[probe_h3_image_residency] PASS: budgeted cache active, weight sets gated off by default")
    return 0


if __name__ == "__main__":
    sys.exit(main())

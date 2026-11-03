"""Z-423 (Plan B18): Fixture Runner and Test Harness for Proof Gate Judges.

Usage:
  python tools/ops/probe_proof_gates.py [--gate GATE_ID] [--self-test]

Examples:
  python tools/ops/probe_proof_gates.py --gate G00
  python tools/ops/probe_proof_gates.py --gate all
  python tools/ops/probe_proof_gates.py --self-test
"""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.ops.proof_gates.context import GateContext, make_context
from tools.ops.proof_gates import discover_gate_judges


def run_fixtures_for_module(mod: Any, verbose: bool = True) -> tuple[int, int]:
    """Run all fixtures for a given gate judge module.

    Returns (passed_count, failed_count).
    """
    gate = getattr(mod, "GATE", "UNKNOWN")
    name = getattr(mod, "NAME", "Unnamed Gate")
    priority = getattr(mod, "PRIORITY", "P0")
    judge_fn = getattr(mod, "judge", None)
    fixtures = getattr(mod, "FIXTURES", [])

    if verbose:
        print(f"\n--- Testing Gate [{gate}] {name} ({priority}) ---")

    if not callable(judge_fn):
        if verbose:
            print(f"  [FAIL] Module {mod.__name__} has no callable judge(ctx)")
        return 0, 1

    if not fixtures:
        if verbose:
            print(f"  [FAIL] Module {mod.__name__} defines zero FIXTURES")
        return 0, 1

    passed = 0
    failed = 0

    for idx, fix in enumerate(fixtures, 1):
        fname = fix.get("name", f"fixture_{idx}")
        expected = fix.get("expected_verdict")
        since = fix.get("since", 0.0)
        receipts = fix.get("receipts", [])

        ctx = make_context(
            receipt_items=receipts,
            since=since,
            shared_root=ROOT,
        )

        try:
            res = judge_fn(ctx)
        except Exception as exc:
            if verbose:
                print(f"  [FAIL] {fname}: Raised unhandled exception: {exc}")
            failed += 1
            continue

        actual = res.get("verdict")

        # Validate result structure
        problems = []
        if res.get("gate") != gate:
            problems.append(f"res.gate '{res.get('gate')}' != mod.GATE '{gate}'")
        if not isinstance(res.get("criteria"), list):
            problems.append("res.criteria must be a list")
        elif not res["criteria"]:
            problems.append("res.criteria must not be empty")
        else:
            for c_idx, c in enumerate(res["criteria"]):
                for req_key in ("name", "bar", "value", "verdict"):
                    if req_key not in c:
                        problems.append(f"criterion {c_idx} missing key '{req_key}'")

        if actual != expected:
            problems.append(f"verdict mismatch: got '{actual}', expected '{expected}'")

        if problems:
            if verbose:
                print(f"  [FAIL] {fname}: {'; '.join(problems)}")
            failed += 1
        else:
            if verbose:
                print(f"  [PASS] {fname} -> {actual}")
            passed += 1

    return passed, failed


def run_self_test(verbose: bool = True) -> int:
    """Run self-test asserting teeth: a naive by-name mutant MUST be caught as RED."""
    if verbose:
        print("=== Running probe_proof_gates self-test (Mutant Detection) ===")

    # Seeded mutant: naive judge that matches filenames only and ignores timestamps / failure fields
    class ByNameMutantJudge:
        GATE = "GMUTANT"
        NAME = "Mutant Naive Filename Matcher"
        PRIORITY = "P0"

        @staticmethod
        def judge(ctx: GateContext) -> dict:
            # Naive bug: checks if ANY receipt filename contains 'pass'
            has_pass_name = any("pass" in r.filename for r in ctx.receipts)
            verdict = "GREEN" if has_pass_name else "NO RECEIPT"
            return {
                "gate": "GMUTANT",
                "name": ByNameMutantJudge.NAME,
                "priority": "P0",
                "verdict": verdict,
                "criteria": [{
                    "name": "Filename check",
                    "bar": "'pass' in filename",
                    "value": str(has_pass_name),
                    "verdict": verdict,
                    "receipt": ctx.receipts[0].filename if ctx.receipts else None,
                }],
                "detail": "Naive mutant",
            }

        FIXTURES = [
            # Older than freeze should be NO RECEIPT, but naive mutant marks GREEN because name has 'pass'
            {
                "name": "mutant_older_than_freeze",
                "since": "2026-11-03T07:15:00Z",
                "receipts": [{
                    "filename": "20261103-050000_w2_pass.json",
                    "created": "2026-11-03T05:00:00Z",
                }],
                "expected_verdict": "NO RECEIPT",
            },
            # Failed receipt with 'pass' in name should be RED, but naive mutant marks GREEN
            {
                "name": "mutant_failed_with_passing_name",
                "since": "2026-11-03T07:15:00Z",
                "receipts": [{
                    "filename": "20261103-080000_w4_pass.json",
                    "created": "2026-11-03T08:00:00Z",
                    "outcome": "job_failed",
                }],
                "expected_verdict": "RED",
            },
        ]

    passed, failed = run_fixtures_for_module(ByNameMutantJudge, verbose=False)
    # The mutant MUST fail these fixtures (failed == 2)
    if failed == 2:
        if verbose:
            print("  [PASS] Naive by-name mutant successfully caught as RED (2/2 fixture failures detected)")
            print("\n[self-test] ALL PASSED")
        return 0
    else:
        if verbose:
            print(f"  [FAIL] Harness failed to catch mutant: passed={passed}, failed={failed} (expected 2 failures)")
        return 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Z-423: Proof Gates Fixture Runner")
    parser.add_argument("--gate", default="all", help="Gate ID to test (e.g. G00, G01, G02, or 'all')")
    parser.add_argument("--self-test", action="store_true", help="Run harness teeth self-test against seeded mutants")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test(verbose=True)

    judges = discover_gate_judges()
    if not judges:
        print("ERROR: No proof gate judges discovered in tools/ops/proof_gates/")
        return 1

    target = args.gate.upper()

    modules_to_test = {}
    if target == "ALL":
        # Deduplicate modules that were indexed with both G1 and G01
        seen = set()
        for g_id, mod in sorted(judges.items()):
            if mod.__name__ not in seen:
                seen.add(mod.__name__)
                modules_to_test[getattr(mod, "GATE", g_id)] = mod
    else:
        if target in judges:
            modules_to_test[target] = judges[target]
        else:
            print(f"ERROR: Unknown gate '{args.gate}'. Discovered gates: {', '.join(sorted(judges.keys()))}")
            return 1

    total_passed = 0
    total_failed = 0

    print(f"=== Running Proof Gate Fixtures for {len(modules_to_test)} gate(s) ===")
    for g_id, mod in modules_to_test.items():
        p, f = run_fixtures_for_module(mod, verbose=True)
        total_passed += p
        total_failed += f

    print(f"\nSummary: {total_passed} passed, {total_failed} failed across {len(modules_to_test)} gate(s)")

    # Also run self-test verification
    st_res = run_self_test(verbose=False)
    if st_res != 0:
        print("[FAIL] Harness self-test failed!")
        return 1

    return 0 if total_failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

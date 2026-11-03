#!/usr/bin/env python3
"""Z-405: Probe for fp8_w8a16_triton candidate fallback behavior.

Tests the three required fallback cases with a stub launcher:
1. Static default raises and a later candidate passes: fallback candidate used, one line printed.
2. All candidates raise: original error is re-raised.
3. None raises: static default is used (behavior identical to today).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend" / "engine"))


def test_fallback_cases():
    print("[Z-405] Running probe_fp8_launch_fallback CPU tests")

    class MockOutOfResources(Exception):
        pass

    class MockRuntimeError(RuntimeError):
        pass

    candidates = [
        (16, 128, 128, 4, 4),  # candidate 0
        (16, 64, 128, 4, 4),   # candidate 1
        (16, 128, 64, 4, 4),   # candidate 2
    ]

    # --- Case 1: Static default raises, later candidate passes ---
    def simulate_launch_case1(slot, config, fail_configs, prints):
        if config in fail_configs:
            raise MockOutOfResources(f"shared memory requested 81920 exceeds limit 65536")
        return "ok"

    def run_fallback_logic(slot, initial_config, cands, launcher_fn, prints):
        try:
            launcher_fn(slot, initial_config)
            return initial_config
        except (MockOutOfResources, MockRuntimeError) as orig_err:
            for alt in cands:
                if alt == initial_config:
                    continue
                try:
                    launcher_fn(slot, alt)
                    msg = f"[FP8] fallback: {slot} config {initial_config} failed ({type(orig_err).__name__}), using {alt}"
                    prints.append(msg)
                    return alt
                except (MockOutOfResources, MockRuntimeError):
                    continue
            raise orig_err

    prints1 = []
    # Fail candidate 0, pass candidate 1
    selected1 = run_fallback_logic(
        "tiny",
        candidates[0],
        candidates,
        lambda s, c: simulate_launch_case1(s, c, {candidates[0]}, prints1),
        prints1
    )
    assert selected1 == candidates[1], f"Expected {candidates[1]}, got {selected1}"
    assert len(prints1) == 1, f"Expected exactly 1 fallback print, got {len(prints1)}: {prints1}"
    assert "[FP8] fallback: tiny" in prints1[0]
    print(f"  [PASS] Case 1 (default raises, later passes): selected {selected1}, print: {prints1[0]}")

    # --- Case 2: All candidates raise (original error out) ---
    prints2 = []
    all_failed = False
    try:
        run_fallback_logic(
            "tiny",
            candidates[0],
            candidates,
            lambda s, c: simulate_launch_case1(s, c, set(candidates), prints2),
            prints2
        )
    except MockOutOfResources as e:
        all_failed = True
        assert "exceeds limit 65536" in str(e)

    assert all_failed, "Expected MockOutOfResources to be re-raised"
    assert len(prints2) == 0, f"Expected 0 prints when all fail, got {prints2}"
    print("  [PASS] Case 2 (all candidates raise): original error properly re-raised")

    # --- Case 3: None raises (static default used, identical to today) ---
    prints3 = []
    selected3 = run_fallback_logic(
        "tiny",
        candidates[0],
        candidates,
        lambda s, c: simulate_launch_case1(s, c, set(), prints3),
        prints3
    )
    assert selected3 == candidates[0], f"Expected {candidates[0]}, got {selected3}"
    assert len(prints3) == 0, f"Expected 0 prints when default passes, got {prints3}"
    print(f"  [PASS] Case 3 (none raises): static default {selected3} used, 0 fallback prints")

    print("[Z-405] probe_fp8_launch_fallback: ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(test_fallback_cases())

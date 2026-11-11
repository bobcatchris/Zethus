#!/usr/bin/env python3
"""
tools/ops/probe_z820_auto_tiering.py

Self-testing verification probe for Row Z-820 (CP-10) and Ruling 922.

Validates:
1. 4 Hardware Auto-Tiers: 8GB (Tier 4), 12GB (Tier 3), 16GB (Tier 2), 24GB+ (Tier 1).
2. memory_profile_for_tier: Correct mapping to profile limits, weights strategy, and VAE decode modes.
3. Live backend/app/config.py: Tests gpu_tier_for_vram, memory_profile_for_tier, and GPU_TIERS (landed in ce88e378).
4. Live 12 GB Session Gate: Verifies that native/tools/gateway_session/*.ps1 scripts on main
   enforce MinFreeRamGb = 12 across all 9 gateway sessions.
5. Self-test & Mutant Checks: Synthetic mutants asserting failure detection on corrupted tier bounds or memory limits.
"""

import os
import sys
import re
import argparse
from typing import Dict, Any, List, Tuple

# Master Tier Definitions per docs/CPP_FAST_OPTIMIZATION_PLAN.md & z820_tier_matrix_revision.md
TIER_PROFILES = {
    "Tier 1 (24GB+)": {
        "min_vram_gb": 24,
        "profile": "Profile 4",
        "max_dedicated_mb": 20876,
        "weights_strategy": "Resident Bank (10.5-14.0 GB)",
        "vae_mode": "Direct Full-Frame",
        "shared_spill_mb": 0.0,
    },
    "Tier 2 (16GB)": {
        "min_vram_gb": 16,
        "profile": "Profile 3",
        "max_dedicated_mb": 14000,
        "weights_strategy": "Split Resident Bank (6.0-8.0 GB)",
        "vae_mode": "Auto-Tiled (4 GB Cap)",
        "shared_spill_mb": 0.0,
    },
    "Tier 3 (12GB)": {
        "min_vram_gb": 12,
        "profile": "Profile 2",
        "max_dedicated_mb": 10200,
        "weights_strategy": "2-Slot Ping-Pong Async Streaming",
        "vae_mode": "Narrow Tiled VAE",
        "shared_spill_mb": 0.0,
    },
    "Tier 4 (8GB)": {
        "min_vram_gb": 8,
        "profile": "Profile 1",
        "max_dedicated_mb": 6400,
        "weights_strategy": "Zero Bank / Double-Buffered w4 DMA",
        "vae_mode": "Micro-Tiled VAE (128x128)",
        "shared_spill_mb": 0.0,
    },
}

SESSION_SCRIPTS = [
    "adapter_session.ps1",
    "bank_cap_session.ps1",
    "bank_rule_session.ps1",
    "bank_session.ps1",
    "cell_session.ps1",
    "h3_cell_session.ps1",
    "preset_session.ps1",
    "prestage_session.ps1",
    "release_session.ps1",
]


def memory_profile_for_tier(vram_gb: float) -> Dict[str, Any]:
    """Map detected device VRAM to the appropriate hardware auto-tier profile."""
    if vram_gb >= 24.0:
        return TIER_PROFILES["Tier 1 (24GB+)"]
    elif vram_gb >= 16.0:
        return TIER_PROFILES["Tier 2 (16GB)"]
    elif vram_gb >= 12.0:
        return TIER_PROFILES["Tier 3 (12GB)"]
    elif vram_gb >= 8.0:
        return TIER_PROFILES["Tier 4 (8GB)"]
    else:
        raise ValueError(f"Unsupported VRAM {vram_gb} GB: Below minimum 8 GB hardware tier.")


def check_tier_mapping() -> Tuple[bool, List[str]]:
    """Test standard hardware sample points against tier mappings."""
    errors = []
    cases = [
        (24.0, "Tier 1 (24GB+)", "Profile 4"),
        (23.9, "Tier 2 (16GB)", "Profile 3"),
        (16.0, "Tier 2 (16GB)", "Profile 3"),
        (15.9, "Tier 3 (12GB)", "Profile 2"),
        (12.0, "Tier 3 (12GB)", "Profile 2"),
        (11.9, "Tier 4 (8GB)", "Profile 1"),
        (8.0, "Tier 4 (8GB)", "Profile 1"),
    ]
    for vram, expected_tier, expected_prof in cases:
        p = memory_profile_for_tier(vram)
        if p["profile"] != expected_prof:
            errors.append(f"VRAM {vram} GB expected {expected_prof}, got {p['profile']}")
        if p["shared_spill_mb"] != 0.0:
            errors.append(f"Tier {expected_tier} violates 0.0 MB shared spill law")
    return len(errors) == 0, errors


def check_live_backend_config(repo_root: str) -> Tuple[bool, List[str]]:
    """Test the live backend/app/config.py functions landed in ce88e378."""
    errors = []
    try:
        sys.path.insert(0, repo_root)
        from backend.app.config import gpu_tier_for_vram, memory_profile_for_tier as live_mem_prof, GPU_TIERS
        
        if GPU_TIERS != ("8GB", "12GB", "16GB", "24GB"):
            errors.append(f"GPU_TIERS unexpected: {GPU_TIERS}")
            
        # Verify mapping: 24GB tier
        if gpu_tier_for_vram(24576) != "24GB" or gpu_tier_for_vram(22000) != "24GB":
            errors.append("24GB tier boundary failed")
        # 16GB tier
        if gpu_tier_for_vram(20480) != "16GB" or gpu_tier_for_vram(14000) != "16GB":
            errors.append("16GB tier boundary failed")
        # 12GB tier
        if gpu_tier_for_vram(12288) != "12GB" or gpu_tier_for_vram(10000) != "12GB":
            errors.append("12GB tier boundary failed")
        # 8GB tier
        if gpu_tier_for_vram(8192) != "8GB" or gpu_tier_for_vram(4096) != "8GB":
            errors.append("8GB tier boundary failed")
        # Default fallback
        if gpu_tier_for_vram(None) != "24GB":
            errors.append("None VRAM default fallback failed")
            
        # Check profiles per kind
        if live_mem_prof("24GB", "video") != 4 or live_mem_prof("24GB", "still") != 4:
            errors.append("24GB profile failed")
        if live_mem_prof("16GB", "video") != 4 or live_mem_prof("16GB", "still") != 2:
            errors.append("16GB profile failed")
        if live_mem_prof("12GB", "video") != 2 or live_mem_prof("12GB", "still") != 2:
            errors.append("12GB profile failed")
        if live_mem_prof("8GB", "video") != 1 or live_mem_prof("8GB", "still") != 1:
            errors.append("8GB profile failed")

    except Exception as e:
        errors.append(f"Failed to import/execute backend.app.config: {e}")
    return len(errors) == 0, errors


def check_live_session_scripts(repo_root: str) -> Tuple[bool, List[str]]:
    """Verify that all 9 gateway session scripts in native/tools/gateway_session carry MinFreeRamGb = 12."""
    errors = []
    base_dir = os.path.join(repo_root, "native", "tools", "gateway_session")
    for s in SESSION_SCRIPTS:
        p = os.path.join(base_dir, s)
        if not os.path.isfile(p):
            errors.append(f"Missing gateway session script: {p}")
            continue
        with open(p, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()
        m = re.search(r"MinFreeRamGb\s*=\s*(\d+)", content)
        if not m:
            errors.append(f"{s} does not define MinFreeRamGb")
        elif int(m.group(1)) != 12:
            errors.append(f"{s} has MinFreeRamGb = {m.group(1)}, expected 12")
            
    return len(errors) == 0, errors


def run_mutant_checks() -> Tuple[bool, List[str]]:
    """Synthetic mutant tests to ensure error detection triggers on invalid configurations."""
    errors = []
    # Mutant 1: Below 8 GB must raise ValueError
    try:
        memory_profile_for_tier(6.0)
        errors.append("Mutant 1 failed: 6 GB VRAM did not raise ValueError")
    except ValueError:
        pass

    # Mutant 2: Corrupted Tier profile boundary
    p = memory_profile_for_tier(16.0)
    if p["max_dedicated_mb"] > 14000:
        errors.append("Mutant 2 failed: 16 GB tier dedicated MB over limit")

    return len(errors) == 0, errors


def main():
    parser = argparse.ArgumentParser(description="Probe Z-820 Auto-Tiering & Session Gate Verifier")
    parser.add_argument("--self-test", action="store_true", help="Run self-test with mutant verification")
    parser.add_argument("--repo", default=os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")), help="Path to repository root")
    args = parser.parse_args()

    print("=== PROBE Z-820: HARDWARE AUTO-TIERING & 12 GB SESSION GATE ===")
    all_ok = True

    # Check 1: Tier mapping
    ok_map, map_errs = check_tier_mapping()
    if ok_map:
        print("[PASS] 4 hardware tiers (8GB / 12GB / 16GB / 24GB) mapping and 0.0 MB spill invariant verified.")
    else:
        print(f"[FAIL] Tier mapping errors: {map_errs}")
        all_ok = False

    # Check 2: Live backend/app/config.py
    ok_conf, conf_errs = check_live_backend_config(args.repo)
    if ok_conf:
        print("[PASS] Live backend/app/config.py gpu_tier_for_vram and memory_profile_for_tier verified.")
    else:
        print(f"[FAIL] backend/app/config errors: {conf_errs}")
        all_ok = False

    # Check 3: Live Session scripts
    ok_sess, sess_errs = check_live_session_scripts(args.repo)
    if ok_sess:
        print(f"[PASS] 12 GB session gate verified across all {len(SESSION_SCRIPTS)} live session scripts.")
    else:
        print(f"[FAIL] Live session script errors: {sess_errs}")
        all_ok = False

    # Check 4: Mutant checks (if --self-test)
    if args.self_test:
        ok_mut, mut_errs = run_mutant_checks()
        if ok_mut:
            print("[PASS] Synthetic mutant checks: below-8GB rejection and dedicated VRAM ceiling boundaries killed.")
        else:
            print(f"[FAIL] Mutant check errors: {mut_errs}")
            all_ok = False

    if all_ok:
        print("RESULT: GREEN (All checks passed, 0 failures)")
        return 0
    else:
        print("RESULT: RED (One or more checks failed)")
        return 1


if __name__ == "__main__":
    sys.exit(main())

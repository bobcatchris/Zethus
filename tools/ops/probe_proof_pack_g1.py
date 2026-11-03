"""Probe for proof_pack.py G1 checkpoint_root evaluation (Z-397 / Z-391).

Verifies that proof_pack.py correctly reads checkpoint_root from session receipts or
gateway console core_ready events for G1, asserts foreign-cwd desktop isolation,
and refuses any desktop-relative path.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.ops.proof_pack import evaluate_gates


def test_g1_checkpoint_root():
    print("Testing proof_pack.py G1 checkpoint_root evaluation...")
    mock_facts = {
        "gpu": "test_gpu", "rocm_hip": "7.2.0", "power_plan": "high",
        "c_free_gb": 10.0, "s_free_gb": 10.0,
        "host_ram_total_gb": 64.0, "host_ram_available_gb": 32.0,
    }

    # Case 1: Session receipt with checkpoint_root
    rcpts_session = [{
        "_filename": "20261103-014438_z391_z393_session.json",
        "schema": "zethus.z391-z393-session/1",
        "z391": {
            "checkpoint_root": r"S:\Zethus\ckpts",
            "checkpoint_root_from": r"the repository of S:\Zethus\native\manifests",
        }
    }]
    gates1, _ = evaluate_gates(rcpts_session, mock_facts)
    assert gates1["G1"]["verdict"] == "GREEN", f"Expected GREEN, got {gates1['G1']['verdict']}"
    assert gates1["G1"]["checkpoint_root"] == r"S:\Zethus\ckpts"
    assert "Desktop isolation verified" in gates1["G1"]["detail"]
    print("  [PASS] Session receipt with valid checkpoint_root evaluates to GREEN")

    # Case 2: Desktop leak detection (mutant)
    rcpts_leak = [{
        "_filename": "20261103-014438_z391_z393_session.json",
        "schema": "zethus.z391-z393-session/1",
        "z391": {
            "checkpoint_root": r"C:\Users\Christian\Desktop\ckpts",
            "checkpoint_root_from": r"Desktop working directory",
        }
    }]
    gates2, _ = evaluate_gates(rcpts_leak, mock_facts)
    assert gates2["G1"]["verdict"] == "RED", f"Expected RED on desktop leak, got {gates2['G1']['verdict']}"
    assert "Desktop leak" in gates2["G1"]["detail"]
    print("  [PASS] Desktop leak correctly caught and marked RED")

    # Case 3: Empty receipts -> NO RECEIPT (when no console log matches)
    gates3, _ = evaluate_gates([], mock_facts)
    # If console logs exist in environment, it may find them; otherwise NO RECEIPT
    if gates3["G1"]["verdict"] == "GREEN":
        assert gates3["G1"]["checkpoint_root"] is not None
        assert "desktop" not in gates3["G1"]["checkpoint_root"].lower()
        print("  [PASS] Fallback scan of console logs successfully extracts checkpoint_root")
    else:
        assert gates3["G1"]["verdict"] == "NO RECEIPT"
        print("  [PASS] Clean empty state evaluates to NO RECEIPT")

    print("\nALL PROOF_PACK G1 CHECKPOINT_ROOT PROBE CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(test_g1_checkpoint_root())

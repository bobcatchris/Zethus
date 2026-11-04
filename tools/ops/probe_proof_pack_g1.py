"""Probe for proof_pack.py G1 launch judging (Z-528; rewritten from the Z-397/Z-391 probe).

The landed G1 judge (tools/ops/proof_gates/g01_launch.py) reads zethus.g1-launch/1 launch
receipts: ready_s against the 120 s bar, health at ready, the native core's four families,
an empty product diff against proof_final, a clean five-minute console scan, and a clean
window close with the lease released or stale. The old probe fed it zethus.z391-z393-session
receipts and asserted a checkpoint_root verdict key; that contract is retired and the judge
answers NO RECEIPT to it. This probe feeds synthetic launch receipts through evaluate_gates
and pins the current contract: GREEN on a clean launch, RED on mutants (ready over the bar,
product diff non-empty), NO RECEIPT when there is no launch receipt and when the only one is
older than `since`, and the newest-receipt-wins selection between two launches.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.ops.proof_pack import evaluate_gates

MOCK_FACTS = {
    "gpu": "test_gpu", "rocm_hip": "7.2.0", "power_plan": "high",
    "c_free_gb": 10.0, "s_free_gb": 10.0,
    "host_ram_total_gb": 64.0, "host_ram_available_gb": 32.0,
}

FAMILIES = ["model.h3_fasth3_omni", "model.h3_fl2va",
            "model.ltx25_distilled", "model.ltx25_uncensored"]


def launch_receipt(filename="20261103-075342_w4_g1_launch.json",
                   created="2026-11-03T07:53:42Z", **over):
    """One synthetic zethus.g1-launch/1 receipt, clean unless a field is overridden."""
    receipt = {
        "_filename": filename,
        "schema": "zethus.g1-launch/1",
        "tag": "w4_g1_launch",
        "created": created,
        "ready_s": 40.7,
        "proof_final": "56a6bc96",
        "health_at_ready": {
            "status": "ok",
            "native_core": {"connected": True, "families": list(FAMILIES)},
        },
        "product_diff_vs_proof_final": [],
        "console_scan": {"traceback": 0, "error": 0, "miopen_error": 0},
        "after_close_final": {
            "port_31100_listeners": 0,
            "zethus_core_processes": 0,
            "gateway_or_worker_processes": [],
            "lease_status": "[lease] stale: owner-studio pid 21760 (gone)",
        },
        "lease_status_after_close_verbatim": "[lease] stale: owner-studio pid 21760 (gone)",
        "close_was_simulated": True,
        "close_simulation_note": "Simulated window close",
    }
    receipt.update(over)
    return receipt


def g1(receipts, since=0.0):
    gates, _ = evaluate_gates(receipts, MOCK_FACTS, since=since)
    return gates["G1"]


def test_g1_launch_judging():
    print("Testing proof_pack.py G1 launch-receipt evaluation...")

    # Case 1: a clean launch receipt -> GREEN
    g = g1([launch_receipt()])
    assert g["verdict"] == "GREEN", f"Expected GREEN, got {g['verdict']}: {g['detail']}"
    assert g["detail"].startswith("G1 GREEN"), f"Unexpected detail: {g['detail']}"
    print("  [PASS] Clean launch receipt evaluates to GREEN")

    # Case 2 (mutant): ready over the 120 s bar -> RED
    g = g1([launch_receipt(ready_s=145.2)])
    assert g["verdict"] == "RED", f"Expected RED (ready 145.2 s), got {g['verdict']}"
    print("  [PASS] Mutant ready_s=145.2 correctly marked RED")

    # Case 3 (mutant): product tree differs from proof_final -> RED
    g = g1([launch_receipt(product_diff_vs_proof_final=["backend/app/main.py"])])
    assert g["verdict"] == "RED", f"Expected RED (product diff), got {g['verdict']}"
    print("  [PASS] Mutant product_diff_vs_proof_final non-empty correctly marked RED")

    # Case 4: no receipts at all -> NO RECEIPT
    g = g1([])
    assert g["verdict"] == "NO RECEIPT", f"Expected NO RECEIPT, got {g['verdict']}"
    print("  [PASS] Empty receipt set evaluates to NO RECEIPT")

    # Case 5: the only launch receipt predates `since` -> NO RECEIPT
    stale = launch_receipt(filename="20261103-071000_w4_g1_launch.json",
                           created="2026-11-03T07:10:00Z")
    g = g1([stale], since="2026-11-03T07:15:00Z")
    assert g["verdict"] == "NO RECEIPT", f"Expected NO RECEIPT (stale), got {g['verdict']}"
    print("  [PASS] Launch receipt older than since evaluates to NO RECEIPT")

    # Case 6: two launches - the newest by timestamp is judged (context sorts receipts by
    # timestamp, so the judge's launches[-1] is the newest, whatever the list order)
    green_old = launch_receipt(filename="20261103-080000_w4_g1_launch.json",
                               created="2026-11-03T08:00:00Z")
    red_new = launch_receipt(filename="20261103-083000_w4_g1_launch.json",
                             created="2026-11-03T08:30:00Z", ready_s=145.2)
    for pair in ([green_old, red_new], [red_new, green_old]):
        g = g1(pair)
        assert g["verdict"] == "RED", f"Expected RED (newest wins), got {g['verdict']}"
    red_old = launch_receipt(filename="20261103-080000_w4_g1_launch.json",
                             created="2026-11-03T08:00:00Z", ready_s=145.2)
    green_new = launch_receipt(filename="20261103-083000_w4_g1_launch.json",
                               created="2026-11-03T08:30:00Z")
    for pair in ([red_old, green_new], [green_new, red_old]):
        g = g1(pair)
        assert g["verdict"] == "GREEN", f"Expected GREEN (newest wins), got {g['verdict']}"
    print("  [PASS] Of two launch receipts the newest is judged (both directions, both orders)")

    print("\nALL PROOF_PACK G1 LAUNCH PROBE CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(test_g1_launch_judging())

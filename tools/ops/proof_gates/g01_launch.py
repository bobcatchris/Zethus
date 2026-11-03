"""Z-423 (Plan B18 / B19b / B19e / B19l): G1 Launch from the owner's desktop path judge.

Reads outputs/receipts/<timestamp>_w4_g1_launch.json (schema zethus.g1-launch/1).
Fields read:
  - ready_s <= 120.0 s
  - health_at_ready.status == 'ok'
  - health_at_ready.native_core.connected is True and advertises 4 families
  - product_diff_vs_proof_final == [] (empty list = byte-identical product tree)
  - 5 idle minutes console scan: zero tracebacks, zero errors, zero miopen errors
  - window close: port 31100 clear, zero core processes, zero gateway/worker processes
  - lease status: released or stale (the launcher header's own takeover rule, B19e(22))
  - prints close_was_simulated and close_simulation_note / close_note verbatim
"""

from __future__ import annotations

from typing import Any

from .context import Criterion, GateContext, GateResult, Receipt, compute_gate_verdict

GATE = "G1"
NAME = "Launch from the owner's desktop path"
PRIORITY = "P0"

G1_SCHEMA = "zethus.g1-launch/1"
READY_BAR_S = 120.0
REQUIRED_FAMILIES = {
    "model.h3_fasth3_omni",
    "model.h3_fl2va",
    "model.ltx25_distilled",
    "model.ltx25_uncensored",
}


def _is_g1_launch(r: Receipt) -> bool:
    return r.schema == G1_SCHEMA or r.tag == "w4_g1_launch" or "ready_s" in r.data


def judge(ctx: GateContext) -> dict:
    w4 = ctx.w4_receipts()
    launches = [r for r in w4 if _is_g1_launch(r)]

    if not launches:
        criteria = [
            Criterion("READY inside 120 s from desktop launch", f"ready_s <= {READY_BAR_S} s",
                      None, "NO RECEIPT", None, "No W4 g1-launch receipt found"),
            Criterion("GET /api/v1/system/health is ok", "status == 'ok'",
                      None, "NO RECEIPT", None, "No W4 g1-launch receipt found"),
            Criterion("Native core connected with 4 families", "connected == True and 4 families advertised",
                      None, "NO RECEIPT", None, "No W4 g1-launch receipt found"),
            Criterion("Product tree byte-identical to proof_final", "product_diff_vs_proof_final is empty",
                      None, "NO RECEIPT", None, "No W4 g1-launch receipt found"),
            Criterion("Five idle minutes clean on console", "zero Traceback, ERROR, or MIOpen errors",
                      None, "NO RECEIPT", None, "No W4 g1-launch receipt found"),
            Criterion("Window close cleans stack and releases lease", "listeners 0, core 0, worker 0, lease released/stale",
                      None, "NO RECEIPT", None, "No W4 g1-launch receipt found"),
        ]
        return GateResult(GATE, NAME, PRIORITY, "NO RECEIPT",
                          [c.to_dict() for c in criteria],
                          "G1 NO RECEIPT: No W4 g1-launch receipt at or after freeze", None).to_dict()

    r = launches[-1]
    d = r.data
    criteria: list[Criterion] = []

    # 1. READY within 120 s
    ready_s = d.get("ready_s")
    if isinstance(ready_s, (int, float)):
        ok_ready = ready_s <= READY_BAR_S
        criteria.append(Criterion(
            "READY inside 120 s from desktop launch",
            f"ready_s <= {READY_BAR_S} s",
            f"{ready_s:.1f} s",
            "GREEN" if ok_ready else "RED",
            r.filename,
            f"Launch reached READY in {ready_s:.1f} s"
        ))
    else:
        criteria.append(Criterion(
            "READY inside 120 s from desktop launch",
            f"ready_s <= {READY_BAR_S} s",
            None, "NO RECEIPT", r.filename,
            "ready_s not found or not numeric"
        ))

    # 2. Health at ready ok
    h_ready = d.get("health_at_ready") or {}
    h_status = h_ready.get("status")
    ok_health = h_status == "ok"
    criteria.append(Criterion(
        "GET /api/v1/system/health is ok",
        "status == 'ok'",
        f"status={h_status}",
        "GREEN" if ok_health else "RED",
        r.filename,
        "System health at ready"
    ))

    # 3. Native core connected & 4 families
    n_core = h_ready.get("native_core") or {}
    conn = n_core.get("connected") is True
    fams = set(n_core.get("families") or [])
    has_fams = REQUIRED_FAMILIES.issubset(fams)
    ok_core = conn and has_fams
    criteria.append(Criterion(
        "Native core connected with 4 families",
        "connected == True and 4 families advertised",
        f"connected={conn}, families={len(fams)}",
        "GREEN" if ok_core else "RED",
        r.filename,
        f"Families: {sorted(list(fams))}"
    ))

    # 4. Product diff vs proof_final is empty (B19e(22))
    p_diff = d.get("product_diff_vs_proof_final")
    proof_final = d.get("proof_final")
    if isinstance(p_diff, list):
        ok_diff = len(p_diff) == 0
        diff_str = "empty" if ok_diff else f"{len(p_diff)} files ({', '.join(p_diff[:3])})"
        criteria.append(Criterion(
            "Product tree byte-identical to proof_final",
            "product_diff_vs_proof_final is empty",
            f"proof_final={proof_final}, diff={diff_str}",
            "GREEN" if ok_diff else "RED",
            r.filename,
            "Product tree diff against proof-final"
        ))
    else:
        criteria.append(Criterion(
            "Product tree byte-identical to proof_final",
            "product_diff_vs_proof_final is empty",
            None, "NO RECEIPT", r.filename,
            "product_diff_vs_proof_final not recorded"
        ))

    # 5. Five idle minutes clean
    c_scan = d.get("console_scan") or {}
    tb = c_scan.get("traceback", 0)
    err = c_scan.get("error", 0)
    miopen = c_scan.get("miopen_error", 0)
    ok_scan = (tb == 0 and err == 0 and miopen == 0)
    criteria.append(Criterion(
        "Five idle minutes clean on console",
        "zero Traceback, ERROR, or MIOpen errors",
        f"traceback={tb}, error={err}, miopen={miopen}",
        "GREEN" if ok_scan else "RED",
        r.filename,
        "Console log scan over idle period"
    ))

    # 6. Window close clean & lease released/stale (B19e(22) / B19f(25))
    after_close = d.get("after_close_final") or d.get("after_close") or {}
    p_listeners = after_close.get("port_31100_listeners", -1)
    z_cores = after_close.get("zethus_core_processes", -1)
    g_workers = len(after_close.get("gateway_or_worker_processes", [1]))
    l_status = (d.get("lease_status_after_close_verbatim") or
                after_close.get("lease_status") or "")
    simulated = d.get("close_was_simulated") is True
    sim_note = d.get("close_simulation_note") or d.get("close_note") or ""

    clean_procs = (p_listeners == 0 and z_cores == 0 and g_workers == 0)
    # Stale lease after process kill is released for G1 per B19e(22)
    lease_free = "[lease] free" in l_status.lower() or "[lease] stale" in l_status.lower() or "stale holder" in l_status.lower()

    ok_close = clean_procs and lease_free
    sim_str = " (close_was_simulated: true)" if simulated else ""
    criteria.append(Criterion(
        "Window close cleans stack and releases lease",
        "listeners 0, core 0, worker 0, lease released/stale",
        f"listeners={p_listeners}, core={z_cores}, workers={g_workers}, lease={'free/stale' if lease_free else 'held'}{sim_str}",
        "GREEN" if ok_close else "RED",
        r.filename,
        f"Lease: {l_status[:80]}... | Note: {sim_note[:80]}..."
    ))

    verdict = compute_gate_verdict(criteria)
    reds = [c.name for c in criteria if c.verdict == "RED"]
    nrs = [c.name for c in criteria if c.verdict == "NO RECEIPT"]

    if verdict == "GREEN":
        sim_detail = " | close_was_simulated: true" if simulated else ""
        detail = f"G1 GREEN: Desktop launch ready in {ready_s:.1f} s, clean stack, lease released/stale{sim_detail}"
    elif reds:
        detail = f"G1 RED: failing criteria: {reds}"
    else:
        detail = f"G1 NO RECEIPT: missing criteria: {nrs}"

    return GateResult(GATE, NAME, PRIORITY, verdict, [c.to_dict() for c in criteria], detail, r.filename).to_dict()


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
FREEZE_STAMP = "2026-11-03T07:15:00Z"


def _launch_receipt(
    filename="20261103-075342_w4_g1_launch.json",
    created="2026-11-03T07:53:42Z",
    ready_s=40.7,
    status="ok",
    conn=True,
    p_diff=None,
    tb=0,
    err=0,
    miopen=0,
    listeners=0,
    cores=0,
    workers=0,
    lease="[lease] stale: owner-studio pid 21760 (gone)",
    simulated=True,
):
    return {
        "filename": filename,
        "created": created,
        "schema": G1_SCHEMA,
        "tag": "w4_g1_launch",
        "ready_s": ready_s,
        "proof_final": "56a6bc96",
        "health_at_ready": {
            "status": status,
            "native_core": {
                "connected": conn,
                "families": list(REQUIRED_FAMILIES),
            },
        },
        "product_diff_vs_proof_final": [] if p_diff is None else p_diff,
        "console_scan": {
            "traceback": tb,
            "error": err,
            "miopen_error": miopen,
        },
        "after_close_final": {
            "port_31100_listeners": listeners,
            "zethus_core_processes": cores,
            "gateway_or_worker_processes": [] if workers == 0 else ["dummy"],
            "lease_status": lease,
        },
        "lease_status_after_close_verbatim": lease,
        "close_was_simulated": simulated,
        "close_simulation_note": "Simulated window close",
    }


FIXTURES: list[dict[str, Any]] = [
    {
        "name": "green_valid_w4",
        "since": FREEZE_STAMP,
        "receipts": [_launch_receipt()],
        "expected_verdict": "GREEN",
        "description": "Clean desktop launch, ready at 40.7 s, 4 core families, stale lease released",
    },
    {
        "name": "red_ready_timeout",
        "since": FREEZE_STAMP,
        "receipts": [_launch_receipt(ready_s=145.2)],
        "expected_verdict": "RED",
        "description": "Ready time exceeded 120 s bar",
    },
    {
        "name": "red_product_diff_nonempty",
        "since": FREEZE_STAMP,
        "receipts": [_launch_receipt(p_diff=["backend/app/main.py"])],
        "expected_verdict": "RED",
        "description": "Product diff vs proof_final is non-empty",
    },
    {
        "name": "no_receipt_w4_absent",
        "since": FREEZE_STAMP,
        "receipts": [],
        "expected_verdict": "NO RECEIPT",
        "description": "No W4 g1-launch receipt found",
    },
    {
        "name": "no_receipt_older_than_freeze",
        "since": FREEZE_STAMP,
        "receipts": [_launch_receipt(created="2026-11-03T07:10:00Z")],
        "expected_verdict": "NO RECEIPT",
        "description": "Receipt older than freeze timestamp",
    },
]

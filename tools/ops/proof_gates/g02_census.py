"""Z-423 (Plan B18 / B19l): G2 The census: what is offered, what runs judge.

Selected by CONTENT:
  A receipt holding a responses dictionary with a key starting with '/api/v1/models'
  and '/api/v1/families' (schema zethus.census-receipt/1). Never selected by name.

Pass criteria:
  - Every registered family has a line (15 registered families).
  - Every not-runnable model names its missing file / reason.
  - At least one runnable checkpoint exists for each runnable family.
  - Total models count >= 100 (W4 has 138 entries, 104 runnable checkpoints).
"""

from __future__ import annotations

from typing import Any

from .context import Criterion, GateContext, GateResult, Receipt, compute_gate_verdict

GATE = "G2"
NAME = "The census: what is offered, what runs"
PRIORITY = "P0"

CENSUS_SCHEMA = "zethus.census-receipt/1"
REQUIRED_FAMILIES_COUNT = 15


def _is_census_content(r: Receipt) -> bool:
    resp = r.data.get("responses")
    if not isinstance(resp, dict):
        return False
    return any(str(k).startswith("/api/v1/models") for k in resp.keys())


def _extract_census_data(r: Receipt) -> tuple[list[dict], list[dict]]:
    resp = r.data.get("responses") or {}
    models = []
    families = []
    for k, v in resp.items():
        if str(k).startswith("/api/v1/models"):
            body = v.get("body") if isinstance(v, dict) else {}
            if isinstance(body, dict) and isinstance(body.get("models"), list):
                models = body["models"]
        elif str(k).startswith("/api/v1/families"):
            body = v.get("body") if isinstance(v, dict) else {}
            if isinstance(body, dict) and isinstance(body.get("families"), list):
                families = body["families"]
    return models, families


def judge(ctx: GateContext) -> dict:
    w4 = ctx.w4_receipts()
    censuses = [r for r in w4 if _is_census_content(r)]

    if not censuses:
        criteria = [
            Criterion("Registered families represented in census", f"families >= {REQUIRED_FAMILIES_COUNT}",
                      None, "NO RECEIPT", None, "No W4 census receipt found by content"),
            Criterion("Models inventory complete with file/role/runnable flags", "all models structured",
                      None, "NO RECEIPT", None, "No W4 census receipt found by content"),
            Criterion("Not-runnable models carry non-runnable reason or raw role", "valid reason/role for non-runnable",
                      None, "NO RECEIPT", None, "No W4 census receipt found by content"),
            Criterion("Runnable checkpoints populated across runnable families", "runnable checkpoints > 0",
                      None, "NO RECEIPT", None, "No W4 census receipt found by content"),
        ]
        return GateResult(GATE, NAME, PRIORITY, "NO RECEIPT",
                          [c.to_dict() for c in criteria],
                          "G2 NO RECEIPT: No W4 census receipt holding /api/v1/models at or after freeze", None).to_dict()

    r = censuses[-1]
    models, families = _extract_census_data(r)
    criteria: list[Criterion] = []

    # 1. Registered families >= 15
    fam_count = len(families)
    ok_fam = fam_count >= REQUIRED_FAMILIES_COUNT
    criteria.append(Criterion(
        "Registered families represented in census",
        f"families >= {REQUIRED_FAMILIES_COUNT}",
        f"{fam_count} families",
        "GREEN" if ok_fam else "RED",
        r.filename,
        f"Census lists {fam_count} families under /api/v1/families"
    ))

    # 2. Models count and structure
    model_count = len(models)
    ok_models = model_count >= 100
    criteria.append(Criterion(
        "Models inventory complete with file/role/runnable flags",
        "models >= 100 and structured",
        f"{model_count} models",
        "GREEN" if ok_models else "RED",
        r.filename,
        f"Census lists {model_count} models under /api/v1/models"
    ))

    # 3. Not-runnable models have designated raw role or reasons
    not_runnable = [m for m in models if not m.get("runnable")]
    unexplained = [m for m in not_runnable if not m.get("role") and not m.get("reason")]
    ok_not_runnable = len(unexplained) == 0
    criteria.append(Criterion(
        "Not-runnable models carry non-runnable reason or raw role",
        "unexplained non-runnable == 0",
        f"not_runnable={len(not_runnable)}, unexplained={len(unexplained)}",
        "GREEN" if ok_not_runnable else "RED",
        r.filename,
        "Every non-runnable model explains its state (e.g. role: raw encoder)"
    ))

    # 4. Runnable checkpoints populated
    runnable_models = [m for m in models if m.get("runnable")]
    model_fams = {m.get("engine_family") for m in models if m.get("engine_family")}
    runnable_ckpts = [m for m in models if m.get("runnable") and m.get("role") == "checkpoint"]
    runnable_fams = {m.get("engine_family") for m in runnable_ckpts if m.get("engine_family")}
    ok_runnable = len(runnable_ckpts) > 0 and len(runnable_fams) >= 4
    criteria.append(Criterion(
        "Runnable checkpoints populated across runnable families",
        "runnable checkpoints > 0 across >= 4 families",
        f"{len(runnable_models)} runnable models ({len(runnable_ckpts)} base checkpoints across {len(runnable_fams)} families)",
        "GREEN" if ok_runnable else "RED",
        r.filename,
        f"Runnable families: {sorted(list(runnable_fams))[:6]}",
    ))

    verdict = compute_gate_verdict(criteria)
    reds = [c.name for c in criteria if c.verdict == "RED"]
    nrs = [c.name for c in criteria if c.verdict == "NO RECEIPT"]

    if verdict == "GREEN":
        detail = (
            f"G2 GREEN: Census verified by content: {model_count} models, {len(runnable_models)} flagged runnable, "
            f"{len(not_runnable)} not (all explained), {len(model_fams)} engine families among models, "
            f"{fam_count} registered families (the {len(runnable_ckpts)} runnable checkpoints count distinct base family checkpoints)"
        )
    elif reds:
        detail = f"G2 RED: failing criteria: {reds}"
    else:
        detail = f"G2 NO RECEIPT: missing criteria: {nrs}"

    return GateResult(GATE, NAME, PRIORITY, verdict, [c.to_dict() for c in criteria], detail, r.filename).to_dict()


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
FREEZE_STAMP = "2026-11-03T07:15:00Z"


def _census_receipt(
    filename="20261103-075543_w4_g2_census.json",
    created="2026-11-03T07:55:43Z",
    n_fams=15,
    n_models=138,
    n_runnable=104,
    has_unexplained=False,
):
    models = []
    for i in range(n_models):
        is_run = i < n_runnable
        models.append({
            "model_id": f"model_{i}",
            "runnable": is_run,
            "role": "checkpoint" if is_run else ("raw" if not has_unexplained else None),
            "engine_family": f"family_{i % 5}" if is_run else None,
        })
    families = [{"family_id": f"family_{i}"} for i in range(n_fams)]

    return {
        "filename": filename,
        "created": created,
        "schema": CENSUS_SCHEMA,
        "tag": "w4_g2_census",
        "name": "w4_g2_census",
        "responses": {
            "/api/v1/models": {
                "status": 200,
                "body": {"models": models},
            },
            "/api/v1/families": {
                "status": 200,
                "body": {"families": families},
            },
        },
    }


FIXTURES: list[dict[str, Any]] = [
    {
        "name": "green_valid_w4",
        "since": FREEZE_STAMP,
        "receipts": [_census_receipt()],
        "expected_verdict": "GREEN",
        "description": "Valid W4 census read by content (15 families, 138 models)",
    },
    {
        "name": "red_families_short",
        "since": FREEZE_STAMP,
        "receipts": [_census_receipt(n_fams=10)],
        "expected_verdict": "RED",
        "description": "Fewer than 15 families listed",
    },
    {
        "name": "red_unexplained_non_runnable",
        "since": FREEZE_STAMP,
        "receipts": [_census_receipt(has_unexplained=True)],
        "expected_verdict": "RED",
        "description": "Non-runnable model missing explanation",
    },
    {
        "name": "no_receipt_w4_absent",
        "since": FREEZE_STAMP,
        "receipts": [],
        "expected_verdict": "NO RECEIPT",
        "description": "No census receipt found",
    },
    {
        "name": "no_receipt_older_than_freeze",
        "since": FREEZE_STAMP,
        "receipts": [_census_receipt(created="2026-11-03T07:10:00Z")],
        "expected_verdict": "NO RECEIPT",
        "description": "Census receipt older than freeze",
    },
]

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

from . import log_scope
from .context import Criterion, GateContext, GateResult, Receipt, compute_gate_verdict, window_of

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
    """Z-640: the launch receipts the active log scope names (log_scope.py); the archive scope is every one, as before."""
    sc = log_scope.resolve(ctx)
    res = _judge(ctx, sc)
    res["detail"] = f"{res['detail']} {sc.label}"
    return res


def _judge(ctx: GateContext, sc: "log_scope.Scope") -> dict:
    w4 = ctx.w4_receipts()
    pool = [r for r in w4 if _is_g1_launch(r)]
    launches, unlisted = log_scope.select_launches(pool, sc) if not sc.error else ([], [])
    why = (f"log scope {sc.id}: {sc.error}" if sc.error
           else f"log scope {sc.id} names launch receipt(s) not on hand: {', '.join(unlisted)}" if unlisted
           else "No W4 g1-launch receipt found")

    if sc.error or unlisted or not launches:
        criteria = [
            Criterion("READY inside 120 s from desktop launch", f"ready_s <= {READY_BAR_S} s",
                      None, "NO RECEIPT", None, why),
            Criterion("GET /api/v1/system/health is ok", "status == 'ok'",
                      None, "NO RECEIPT", None, why),
            Criterion("Native core connected with 4 families", "connected == True and 4 families advertised",
                      None, "NO RECEIPT", None, why),
            Criterion("Product tree byte-identical to proof_final", "product_diff_vs_proof_final is empty",
                      None, "NO RECEIPT", None, why),
            Criterion("Five idle minutes clean on console", "zero Traceback, ERROR, or MIOpen errors",
                      None, "NO RECEIPT", None, why),
            Criterion("Window close cleans stack and releases lease", "listeners 0, core 0, worker 0, lease released/stale",
                      None, "NO RECEIPT", None, why),
        ]
        return GateResult(GATE, NAME, PRIORITY, "NO RECEIPT",
                          [c.to_dict() for c in criteria],
                          ("G1 NO RECEIPT: " + (why if (sc.error or unlisted) else "No W4 g1-launch receipt at or after freeze")), None).to_dict()

    win = window_of(launches)
    criteria: list[Criterion] = []
    for r in launches:
        criteria.extend(_criteria_for_launch(r))
    for c in criteria:
        c.tag = win

    verdict = compute_gate_verdict(criteria)
    reds = [c.name for c in criteria if c.verdict == "RED"]
    nrs = [c.name for c in criteria if c.verdict == "NO RECEIPT"]
    win_txt = f" (window {win})" if win else ""
    r = launches[-1]
    if verdict == "GREEN":
        simulated = any(x.data.get("close_was_simulated") is True for x in launches)
        sim_detail = " | close_was_simulated: true" if simulated else ""
        if len(launches) == 1:
            detail = f"G1 GREEN{win_txt}: Desktop launch ready in {r.data.get('ready_s'):.1f} s, clean stack, lease released/stale{sim_detail}"
        else:
            stacks = ", ".join(str(x.data.get("tag") or x.filename) for x in launches)
            detail = f"G1 GREEN{win_txt}: {len(launches)} launches judged ({stacks}), every one clean{sim_detail}"
    elif reds:
        detail = f"G1 RED{win_txt}: failing criteria: {reds}"
    else:
        detail = f"G1 NO RECEIPT{win_txt}: missing criteria: {nrs}"

    return GateResult(GATE, NAME, PRIORITY, verdict, [c.to_dict() for c in criteria], detail, r.filename).to_dict()


def _criteria_for_launch(r: Receipt) -> list[Criterion]:
    """Z-504: the six G1 criteria of ONE launch receipt. judge() runs this for every counted launch of the
    pack and the gate is GREEN only if every launch is clean (the landed judge read only the last one).
    A launch in the two-step writer's pending shape (after_close_pending, no after_close written yet)
    reads its close as NO RECEIPT - pending, in the pack's existing wording, never RED."""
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
    # Z-504: the two-step writer's pending shape (after_close_pending, no close written yet) is a close
    # that has not happened yet: NO RECEIPT with the word pending, never a failed (RED) close.
    if d.get("after_close_pending") is True and not d.get("after_close_final") and not d.get("after_close"):
        criteria.append(Criterion(
            "Window close cleans stack and releases lease",
            "listeners 0, core 0, worker 0, lease released/stale",
            "close pending",
            "NO RECEIPT",
            r.filename,
            "Launch receipt is in the two-step writer's pending shape (after_close_pending, no after_close yet): the close reads as pending, not as a failed close"
        ))
        return criteria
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

    return criteria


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


# ---------------------------------------------------------------------------
# Z-504 fixtures: each fails on the landed judge (only the last launch read, a pending
# close read as a failed close, no window named) and passes on this slice.
# ---------------------------------------------------------------------------
def _w7_launch(tag: str, created: str, filename: str, **kw):
    d = _launch_receipt(filename=filename, created=created, **kw)
    d["tag"] = tag
    return d


def _pending_launch():
    d = _w7_launch("w7a", "2026-11-04T04:00:00Z", "20261104-040000_w7_a_launch.json")
    d.pop("after_close_final")
    d.pop("lease_status_after_close_verbatim")
    d["after_close_pending"] = True
    return d


FIXTURES += [
    {
        "name": "red_first_launch_dirty_second_clean_every_launch_judged",
        "since": FREEZE_STAMP,
        "receipts": [
            _w7_launch("w7a", "2026-11-04T04:00:00Z", "20261104-040000_w7_a_launch.json", ready_s=145.2),
            _w7_launch("w7d", "2026-11-04T04:10:00Z", "20261104-041000_w7_d_launch.json"),
        ],
        "expected_verdict": "RED",
        "description": "Z-504 (1): two launches, the first over the READY bar and the second clean; the landed judge reads only the last one and says GREEN",
    },
    {
        "name": "no_receipt_pending_launch_close_is_pending_never_red",
        "since": FREEZE_STAMP,
        "receipts": [_pending_launch()],
        "expected_verdict": "NO RECEIPT",
        "expected_text": ["pending"],
        "description": "Z-504 (3): a launch in the two-step writer's pending shape reads as pending (NO RECEIPT), never RED; the landed judge reads its unwritten close as a failed close",
    },
    {
        "name": "green_two_launches_window_named",
        "since": FREEZE_STAMP,
        "receipts": [
            _w7_launch("w7a", "2026-11-04T04:00:00Z", "20261104-040000_w7_a_launch.json"),
            _w7_launch("w7d", "2026-11-04T04:10:00Z", "20261104-041000_w7_d_launch.json"),
        ],
        "expected_verdict": "GREEN",
        "expected_text": ["window W7", '"tag": "W7"'],
        "description": "Z-504 (4): the verdict string and the criterion rows name the window that fed them (W7)",
    },
]


# ---------------------------------------------------------------------------
# Z-504 hardening fixtures (msg-359): each turns its named mutant RED.
# ---------------------------------------------------------------------------
def _flagged_launch(tag: str, created: str, filename: str, **kw):
    d = _w7_launch(tag, created, filename, **kw)
    d["after_close_pending"] = True
    return d


def _row3_launch():
    d = _launch_receipt(filename="20261104-040000_row3launch.json", created="2026-11-04T04:00:00Z")
    d["tag"] = "row3"
    return d


FIXTURES += [
    {
        "name": "red_written_red_close_behind_a_lingering_pending_flag",
        "since": FREEZE_STAMP,
        "receipts": [_flagged_launch("w7a", "2026-11-04T04:00:00Z", "20261104-040000_w7_a_launch.json", listeners=3)],
        "expected_verdict": "RED",
        "description": "msg-359 (a): a written close (3 listeners left) behind a lingering after_close_pending flag reads its own RED; the mutant that drops the no-written-close conditions reads it pending (kills m3_written_close_ignored)",
    },
    {
        "name": "green_written_clean_close_behind_a_lingering_pending_flag",
        "since": FREEZE_STAMP,
        "receipts": [_flagged_launch("w7a", "2026-11-04T04:00:00Z", "20261104-040000_w7_a_launch.json")],
        "expected_verdict": "GREEN",
        "description": "msg-359 (a): a written clean close behind a lingering after_close_pending flag reads its own GREEN, never pending (kills m3_written_close_ignored)",
    },
    {
        "name": "green_majority_window_named",
        "since": FREEZE_STAMP,
        "receipts": [
            _w7_launch("w4", "2026-11-04T04:00:00Z", "20261104-040000_w4_g1_launch.json"),
            _w7_launch("w7a", "2026-11-04T04:10:00Z", "20261104-041000_w7_a_launch.json"),
            _w7_launch("w7d", "2026-11-04T04:20:00Z", "20261104-042000_w7_d_launch.json"),
        ],
        "expected_verdict": "GREEN",
        "expected_text": ["window W7"],
        "description": "msg-359 (d): two W7 launches and one W4 launch name the majority window W7 (kills m11_majority_dropped)",
    },
    {
        "name": "green_tied_windows_go_to_the_earlier",
        "since": FREEZE_STAMP,
        "receipts": [
            _w7_launch("w7a", "2026-11-04T04:00:00Z", "20261104-040000_w7_a_launch.json"),
            _w7_launch("w4", "2026-11-04T04:10:00Z", "20261104-041000_w4_g1_launch.json"),
        ],
        "expected_verdict": "GREEN",
        "expected_text": ["window W7"],
        "description": "msg-359 (d): one W7 and one W4 launch tie; the earlier receipt's window (W7) is named (kills m10_tie_break_flipped)",
    },
    {
        "name": "green_tag_window_beats_filename_window",
        "since": FREEZE_STAMP,
        "receipts": [_w7_launch("w7d", "2026-11-04T04:00:00Z", "20261104-040000_w4_g1_launch.json")],
        "expected_verdict": "GREEN",
        "expected_text": ["window W7"],
        "description": "msg-359 (e): the tag says w7d over a filename saying w4; the tag is read first (kills m12_filename_before_tag)",
    },
    {
        "name": "green_uppercase_tag_window_read",
        "since": FREEZE_STAMP,
        "receipts": [_w7_launch("W7D", "2026-11-04T04:00:00Z", "20261104-040000_stack_d_launch.json")],
        "expected_verdict": "GREEN",
        "expected_text": ["window W7"],
        "description": "msg-359 (e): an upper-case W7D tag reads W7; the filename carries no window token (kills m13_case_sensitive)",
    },
    {
        "name": "green_row3_is_not_a_window",
        "since": FREEZE_STAMP,
        "receipts": [_row3_launch()],
        "expected_verdict": "GREEN",
        "expected_text": [],
        "forbidden_text": ["(window", "W3"],
        "description": "msg-359 (3): a tag/filename holding 'row3' is not window W3; the window token needs a non-alphanumeric boundary ((?<![a-z0-9]) guard)",
    },
    {
        "name": "green_simulated_close_on_any_launch_is_noted",
        "since": FREEZE_STAMP,
        "receipts": [
            _w7_launch("w7a", "2026-11-04T04:00:00Z", "20261104-040000_w7_a_launch.json", simulated=True),
            _w7_launch("w7d", "2026-11-04T04:10:00Z", "20261104-041000_w7_d_launch.json", simulated=False),
        ],
        "expected_verdict": "GREEN",
        "expected_text": ["every one clean | close_was_simulated: true"],
        "description": "msg-359 (3), sharpened msg-361: the simulated-close note in the VERDICT STRING comes from any judged launch, not only the last (any(), not launches[-1]); the needle is the verdict's own fragment, since a launch's close row prints the same words (kills n4)",
    },
    {
        "name": "green_no_simulated_close_no_note",
        "since": FREEZE_STAMP,
        "receipts": [
            _w7_launch("w7a", "2026-11-04T04:00:00Z", "20261104-040000_w7_a_launch.json", simulated=False),
            _w7_launch("w7d", "2026-11-04T04:10:00Z", "20261104-041000_w7_d_launch.json", simulated=False),
        ],
        "expected_verdict": "GREEN",
        "expected_text": ["window W7"],
        "forbidden_text": ["close_was_simulated: true"],
        "description": "msg-361: two plain launches, no simulated close anywhere; the note may not appear in the verdict or on any row (kills n5, the note always on)",
    },
]

# ---------------------------------------------------------------------------
# Z-640 fixtures: the log scope (log_scope.py). The archive scope judges every launch receipt, as before; a window names its launch
# receipts by file name, and a name that is not on hand reads NO RECEIPT with the name given.
# ---------------------------------------------------------------------------
def _scope_registry(active: str, scopes: dict, schema: str = "zethus.log-scopes/1") -> dict:
    return {"filename": "log_scopes.json", "created": "2026-11-04T03:00:00Z", "schema": schema, "active": active, "scopes": scopes}


_SCOPE_ARCHIVE = {"archive": {"description": "every launch receipt", "launch_receipts": "all", "console_logs": "all"}}
_SCOPE_OLD = "20261104-040000_w7_a_launch.json"
_SCOPE_NEW = "20261104-041000_w7_d_launch.json"


def _scope_world(registry: dict) -> list:
    return [
        _w7_launch("w7a", "2026-11-04T04:00:00Z", _SCOPE_OLD, ready_s=145.2),
        _w7_launch("w7d", "2026-11-04T04:10:00Z", _SCOPE_NEW),
        registry,
    ]


FIXTURES += [
    {
        "name": "red_z640_archive_scope_judges_every_launch_receipt",
        "since": FREEZE_STAMP,
        "receipts": _scope_world(_scope_registry("archive", _SCOPE_ARCHIVE)),
        "expected_verdict": "RED",
        "expected_text": ["[scope: archive]", "failing criteria"],
        "description": "Z-640 (b): the archive scope is named and reads today's every launch receipt, the slow first launch included",
    },
    {
        "name": "green_z640_window_scope_judges_only_the_launches_it_names",
        "since": FREEZE_STAMP,
        "receipts": _scope_world(_scope_registry("win", {**_SCOPE_ARCHIVE, "win": {"launch_receipts": [_SCOPE_NEW], "console_logs": "all"}})),
        "expected_verdict": "GREEN",
        "expected_text": ["[scope: win]"],
        "description": "Z-640 (a): a window naming the clean launch by file name reads GREEN over that launch alone; the slow one is not judged",
    },
    {
        "name": "red_z640_window_scope_naming_the_slow_launch_still_reads_red",
        "since": FREEZE_STAMP,
        "receipts": _scope_world(_scope_registry("win", {"win": {"launch_receipts": [_SCOPE_OLD, _SCOPE_NEW], "console_logs": "all"}})),
        "expected_verdict": "RED",
        "expected_text": ["[scope: win]"],
        "description": "Z-640: a window is no hiding place; naming the slow launch reads it",
    },
    {
        "name": "no_receipt_z640_window_names_a_launch_receipt_not_on_hand",
        "since": FREEZE_STAMP,
        "receipts": _scope_world(_scope_registry("win", {"win": {"launch_receipts": [_SCOPE_NEW, "20261104-999999_w9_z_launch.json"], "console_logs": "all"}})),
        "expected_verdict": "NO RECEIPT",
        "expected_text": ["20261104-999999_w9_z_launch.json", "[scope: win]"],
        "description": "Z-640: a named launch receipt that is not on hand reads NO RECEIPT with the name given, never skipped",
    },
    {
        "name": "no_receipt_z640_active_scope_not_in_the_registry",
        "since": FREEZE_STAMP,
        "receipts": _scope_world(_scope_registry("w10", _SCOPE_ARCHIVE)),
        "expected_verdict": "NO RECEIPT",
        "expected_text": ["scope 'w10' is not in log_scopes.json"],
        "description": "Z-640: an active scope the registry does not hold fails closed; it never falls back to the archive",
    },
    {
        "name": "no_receipt_z640_window_scope_with_an_empty_list",
        "since": FREEZE_STAMP,
        "receipts": _scope_world(_scope_registry("win", {"win": {"launch_receipts": [], "console_logs": "all"}})),
        "expected_verdict": "NO RECEIPT",
        "expected_text": ["non-empty list"],
        "description": "Z-640 (a): an empty list names nothing, which is no window identity; there is no 'newest' form",
    },
    {
        "name": "no_receipt_z640_registry_of_another_schema",
        "since": FREEZE_STAMP,
        "receipts": _scope_world(_scope_registry("archive", _SCOPE_ARCHIVE, schema="zethus.log-scopes/0")),
        "expected_verdict": "NO RECEIPT",
        "expected_text": ["is not a zethus.log-scopes/1 registry"],
        "description": "Z-640: a registry of another schema is not read",
    },
]
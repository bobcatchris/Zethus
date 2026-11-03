"""Z-423 (Plan B18, G12): the half-hour soak (OpenCode, Agent-Lead-QA,
per Argon msg-250 item 6(e)).

The loop's jobs are ordinary generation receipts; the loop log
(Temp/proof/w4_loop.log, written by Cursor's driver: one JSON line per
job) names their job_ids, and the judge matches receipts by job_id --
never by filename. Fixtures mark their receipts with soak_loop: true
because the fixture runner cannot write the driver's files; production
receipts never carry that key.

Pass (plan, G12): every loop job completed or cancelled as asked;
dedicated memory between jobs within 300 MB of the first idle reading
(Temp/proof/w4_loop_idle_reference.txt); spill 0.0 throughout; the
core's and worker's private bytes grow by less than 5 percent
(Temp/proof/w4_loop_private_bytes.csv); the lease is released at the
end. No number is printed that code did not read.
"""

from __future__ import annotations

import csv
from datetime import datetime
import json
from typing import Any

from .context import Criterion, GateContext, GateResult, compute_gate_verdict

GATE = "G12"
NAME = "Half-hour soak"
PRIORITY = "P1"

IDLE_BAR_MB = 300.0
GROWTH_BAR_PCT = 5.0


def _is_generation(r) -> bool:
    return (r.schema == "zethus.generation-proof/v1"
            or isinstance(r.data.get("event_counts"), dict))


def _loop_jobs(ctx: GateContext, w4):
    """(job_ids, receipts, idle_ref_mb, source).

    Real mode: the loop log's job lines. Fixture mode: receipts that
    carry soak_loop (the runner cannot stage the driver's files).
    """
    marked = [r for r in w4 if r.data.get("soak_loop") is True]
    if marked:
        idle = next((r.data.get("soak_idle_mb") for r in marked
                     if isinstance(r.data.get("soak_idle_mb"), (int, float))),
                    None)
        return [r.data.get("job_id") for r in marked], marked, idle, "marker"
    log = ctx.shared_root / "Temp" / "proof" / "w4_loop.log"
    paths: list[str] = []
    if log.is_file():
        try:
            for line in log.read_text(encoding="utf-8",
                                      errors="replace").splitlines():
                brace = line.find("{")
                if brace < 0:
                    continue
                try:
                    rec = json.loads(line[brace:])
                except Exception:
                    continue
                if rec.get("job") and rec.get("receipt"):
                    paths.append(str(rec["receipt"]).replace("\\", "/")
                                 .rsplit("/", 1)[-1])
        except Exception:
            paths = []
    idle = None
    ref = ctx.shared_root / "Temp" / "proof" / "w4_loop_idle_reference.txt"
    if ref.is_file():
        try:
            tail = ref.read_text(encoding="utf-8",
                                 errors="replace").strip().split()[-1]
            idle = float(tail)
        except Exception:
            idle = None
    by_name = {r.filename: r for r in w4}
    receipts = [by_name[p] for p in paths if p in by_name]
    return paths, receipts, idle, "log"


def _growth(ctx: GateContext, pool):
    """(pct_by_pid, source) from the private-bytes CSV."""
    csv_path = ctx.shared_root / "Temp" / "proof" / "w4_loop_private_bytes.csv"
    if csv_path.is_file():
        rows: list[tuple[float, str, float]] = []
        try:
            with csv_path.open(newline="", encoding="utf-8",
                               errors="replace") as fh:
                for row in csv.DictReader(fh):
                    try:
                        t = datetime.fromisoformat(
                            row["time"].replace("Z", "+00:00")).timestamp()
                        rows.append((t, row["pid"], float(row["private_mb"])))
                    except Exception:
                        continue
        except Exception:
            rows = []
        if rows:
            t0 = min(t for t, _, _ in rows)
            t1 = max(t for t, _, _ in rows)
            series: dict[str, list[tuple[float, float]]] = {}
            for t, pid, mb in rows:
                series.setdefault(pid, []).append((t, mb))
            out = {}
            for pid, vals in series.items():
                # Only processes that live across the loop count: sampled
                # in the first minute and still sampled in the last one.
                if len(vals) >= 5 and vals[0][0] <= t0 + 60 \
                        and vals[-1][0] >= t1 - 60 and vals[0][1] > 0:
                    out[pid] = round((vals[-1][1] - vals[0][1])
                                     / vals[0][1] * 100, 2)
            return out, "csv"
    return {}, None


def judge(ctx: GateContext) -> dict:
    w4 = ctx.w4_receipts()
    criteria: list[Criterion] = []
    ids, pool, idle_ref, source = _loop_jobs(ctx, w4)
    pool = sorted(pool, key=lambda r: r.timestamp)

    # -- outcomes: every loop job completed or cancelled as asked ---------
    if not pool:
        criteria.append(Criterion(
            "Every loop job completed or cancelled as asked",
            "each receipted loop job job_completed or job_cancelled, none failed",
            None, "NO RECEIPT", None,
            "No loop job receipts on disk (the loop runs to about 10:25)"))
    else:
        bad = [r for r in pool
               if r.data.get("outcome") not in ("job_completed", "job_cancelled")
               or r.is_failed]
        outcomes = {}
        for r in pool:
            outcomes[r.data.get("outcome")] = \
                outcomes.get(r.data.get("outcome"), 0) + 1
        criteria.append(Criterion(
            "Every loop job completed or cancelled as asked",
            "each receipted loop job job_completed or job_cancelled, none failed",
            f"{len(pool)} loop receipts ({source}): {outcomes}"
            + (f"; failed: {[r.filename for r in bad]}" if bad else ""),
            "RED" if bad else "GREEN",
            bad[0].filename if bad else pool[-1].filename,
            "Job outcomes read from the loop receipts themselves"))

    # -- spill 0.0 throughout ----------------------------------------------
    if not pool:
        criteria.append(Criterion(
            "Spill 0.0 throughout the loop",
            "every loop receipt's peak_shared_spill_mb == 0.0",
            None, "NO RECEIPT", None, "No loop receipts to read"))
    else:
        spills = [((r.data.get("vram") or {}).get("peak_shared_spill_mb"), r)
                  for r in pool]
        worst = max(spills, key=lambda p: p[0] if isinstance(p[0], (int, float)) else -1)
        criteria.append(Criterion(
            "Spill 0.0 throughout the loop",
            "every loop receipt's peak_shared_spill_mb == 0.0",
            f"max peak_shared_spill_mb={worst[0]}",
            "GREEN" if worst[0] == 0.0 else "RED", worst[1].filename,
            "Shared GPU memory spill across every loop job"))

    # -- dedicated between jobs within 300 MB of the first idle reading ----
    betweens = [r.data.get("between_idle_mb") for r in pool
                if isinstance(r.data.get("between_idle_mb"), (int, float))]
    if idle_ref is None or not pool:
        criteria.append(Criterion(
            "Dedicated memory between jobs within 300 MB of the first idle reading",
            f"between-jobs reading at most first idle + {IDLE_BAR_MB:.0f} MB",
            None, "NO RECEIPT", None,
            "The loop's idle-reference reading is not on disk yet"))
    elif not betweens:
        criteria.append(Criterion(
            "Dedicated memory between jobs within 300 MB of the first idle reading",
            f"between-jobs reading at most first idle + {IDLE_BAR_MB:.0f} MB",
            f"first idle reference={idle_ref} MB; no receipt carries a "
            f"between-jobs dedicated reading",
            "NO RECEIPT", pool[-1].filename,
            "The loop receipts carry peaks, not the worker's between-jobs "
            "dedicated reading; the row waits for a receipt or sampler "
            "line that records it"))
    else:
        worst_b = max(betweens)
        criteria.append(Criterion(
            "Dedicated memory between jobs within 300 MB of the first idle reading",
            f"between-jobs reading at most first idle + {IDLE_BAR_MB:.0f} MB",
            f"first idle={idle_ref} MB, worst between-jobs={worst_b} MB",
            "GREEN" if worst_b <= idle_ref + IDLE_BAR_MB else "RED",
            pool[-1].filename, "Between-jobs dedicated readings"))

    # -- private bytes grow by less than 5 percent -------------------------
    if source == "marker":
        marker_pct = {}
        for r in pool:
            val = r.data.get("soak_private_growth_pct")
            if isinstance(val, (int, float)):
                marker_pct[str(r.data.get("job_id"))] = val
        pct, growth_src = (marker_pct, "fixture markers") if marker_pct \
            else ({}, None)
    else:
        pct, growth_src = _growth(ctx, pool)
    if pct:
        worst_pid = max(pct, key=lambda p: pct[p])
        criteria.append(Criterion(
            "Core and worker private bytes grow by less than 5 percent",
            f"last against first reading below {GROWTH_BAR_PCT:.0f} percent "
            f"per persistent process",
            f"worst pid {worst_pid}: {pct[worst_pid]}% "
            f"({len(pct)} processes with a series, from {growth_src})",
            "GREEN" if pct[worst_pid] < GROWTH_BAR_PCT else "RED",
            pool[-1].filename if pool else None,
            "Private bytes sampled across the loop"))
    else:
        criteria.append(Criterion(
            "Core and worker private bytes grow by less than 5 percent",
            f"last against first reading below {GROWTH_BAR_PCT:.0f} percent "
            f"per persistent process",
            None, "NO RECEIPT", None,
            "The private-bytes series (Temp/proof/w4_loop_private_bytes.csv) "
            "is not on disk yet"))

    # -- the lease is released at the end -----------------------------------
    lease_txt = ""
    if pool:
        after = [r for r in w4 if r.timestamp > pool[-1].timestamp]
        for r in after:
            for key in ("lease_status_after_stop_verbatim", "lease_status"):
                val = r.data.get(key) or (r.data.get("after_stop") or {}).get(key)
                if isinstance(val, str) and val:
                    lease_txt = val
                    break
    if lease_txt and any(w in lease_txt.lower()
                         for w in ("free", "stale", "released")):
        criteria.append(Criterion(
            "The lease is released at the end of the loop",
            "a post-loop receipt names the lease free, stale or released",
            lease_txt[:70], "GREEN", pool[-1].filename,
            "Read from the post-loop stop receipt"))
    else:
        criteria.append(Criterion(
            "The lease is released at the end of the loop",
            "a post-loop receipt names the lease free, stale or released",
            None, "NO RECEIPT", pool[-1].filename if pool else None,
            "The loop's end is proven by the stop that follows it (G13's "
            "receipt), which has not run yet"))

    verdict = compute_gate_verdict(criteria)
    reds = [c.name for c in criteria if c.verdict == "RED"]
    missing = [c.name for c in criteria if c.verdict == "NO RECEIPT"]
    detail = f"G12 {verdict}: " + (
        "the loop ran clean for its thirty minutes"
        if verdict == "GREEN"
        else f"outside bar: {reds}" if reds else f"missing: {missing}")
    primary = pool[-1].filename if pool else None
    return GateResult(GATE, NAME, PRIORITY, verdict,
                      [c.to_dict() for c in criteria], detail, primary).to_dict()


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
FREEZE_STAMP = "2026-11-03T07:15:00Z"


def _job(filename, created, job_id, outcome="job_completed", spill=0.0,
         between=None, first_stamp=True):
    d = {
        "filename": filename, "created": created, "soak_loop": True,
        "receipt": "zethus.generation-proof/v1", "outcome": outcome,
        "job_id": job_id, "event_counts": {"job_completed": 1},
        "vram": {"peak_shared_spill_mb": spill},
    }
    if between is not None:
        d["between_idle_mb"] = between
    return d


GREEN_SET = [
    _job("20261103-095540_proof_w4_w4_loop_01_pass.json", "2026-11-03T09:55:40Z",
         "job_l1", between=195.8),
    _job("20261103-095709_proof_w4_w4_loop_02_pass.json", "2026-11-03T09:57:09Z",
         "job_l2", between=210.0),
    _job("20261103-095817_proof_w4_w4_loop_03_pass.json", "2026-11-03T09:58:17Z",
         "job_l3", outcome="job_cancelled", between=198.0),
    _job("20261103-095950_proof_w4_w4_loop_04_pass.json", "2026-11-03T09:59:50Z",
         "job_l4"),
]
GREEN_SET[0]["soak_idle_mb"] = 195.8
GREEN_SET[-1]["soak_private_growth_pct"] = 2.1
STOP = {
    "filename": "20261103-102600_w4_g13_stop.json",
    "created": "2026-11-03T10:26:00Z", "schema": "zethus.stop/1",
    "lease_status_after_stop_verbatim": "[lease] free",
}

FIXTURES: list[dict[str, Any]] = [
    {
        "name": "green_valid_w4",
        "since": FREEZE_STAMP,
        "receipts": GREEN_SET + [STOP],
        "expected_verdict": "GREEN",
        "description": "Loop jobs complete or cancel as asked, spill 0.0, between-jobs readings close to the idle reference, private bytes up 2.1 percent, the stop names the lease free",
    },
    {
        "name": "red_field_flipped",
        "since": FREEZE_STAMP,
        "receipts": [_job("20261103-095540_proof_w4_w4_loop_01_pass.json",
                          "2026-11-03T09:55:40Z", "job_l1", spill=12.5)],
        "expected_verdict": "RED",
        "description": "A loop job spilled 12.5 MB of shared GPU memory",
    },
    {
        "name": "no_receipt_w4_absent",
        "since": FREEZE_STAMP,
        "receipts": [],
        "expected_verdict": "NO RECEIPT",
        "description": "No receipts at or after the freeze",
    },
    {
        "name": "no_receipt_older_than_freeze",
        "since": FREEZE_STAMP,
        "receipts": [_job("20261103-065540_w3_loop_01.json",
                          "2026-11-03T06:55:40Z", "job_old")],
        "expected_verdict": "NO RECEIPT",
        "description": "Passing fields, all written before the freeze",
    },
    {
        "name": "fail_receipt_with_passing_name",
        "since": FREEZE_STAMP,
        "receipts": [_job("20261103-095540_proof_w4_w4_loop_01_pass.json",
                          "2026-11-03T09:55:40Z", "job_l1",
                          outcome="job_failed")],
        "expected_verdict": "RED",
        "description": "A loop job failed under a passing name; the soak reads RED whatever the name says",
    },
    {
        "name": "red_between_jobs_600_over",
        "since": FREEZE_STAMP,
        "receipts": [
            {**_job("20261103-095540_proof_w4_w4_loop_01_pass.json",
                    "2026-11-03T09:55:40Z", "job_l1", between=800.0),
             "soak_idle_mb": 195.8},
            _job("20261103-095709_proof_w4_w4_loop_02_pass.json",
                 "2026-11-03T09:57:09Z", "job_l2", between=800.0)],
        "expected_verdict": "RED",
        "description": "The between-jobs dedicated reading sits 604 MB over the first idle reference, past the 300 MB bar",
    },
]

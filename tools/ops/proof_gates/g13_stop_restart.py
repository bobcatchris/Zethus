"""Z-423 (Plan B18, G13): Stop, and start again (OpenCode, Agent-Lead-QA,
taken over from ZCode-2 per Argon msg-248 / B19l(41)).

Reads fields from W4 receipts only. After the soak, -Stop, then the
desktop launch a second time. Pass (plan, G13):

  - nothing left running after the stop, port 31100 clear, lease free
    (the stop receipt's own counts);
  - the second launch (a second zethus.g1-launch/1 receipt) reaches
    READY no slower than the first (ready_s compared);
  - the first job after the second launch completes with no timeout
    and no kernel-compile stall beyond the first use of a kernel (no
    later denoise step slower than three times the first step's, the
    step that paid the compile).

No number is printed that code did not read from a receipt.
"""

from __future__ import annotations

from typing import Any

from .context import Criterion, GateContext, GateResult, compute_gate_verdict

GATE = "G13"
NAME = "Stop, and start again"
PRIORITY = "P1"

G1_SCHEMA = "zethus.g1-launch/1"
STALL_FACTOR = 3.0


def _is_launch(r) -> bool:
    return r.schema == G1_SCHEMA or "ready_s" in r.data


def _is_stop(r) -> bool:
    if _is_launch(r):
        return False
    d = r.data
    if "after_stop" in d or "stopped" in d or "stop" in (r.schema or ""):
        return True
    return any(isinstance(d.get(k), dict)
               for k in ("stop_result", "after_stop_final"))


def _stop_counts(d: dict):
    host = d.get("final_stop") or d.get("after_stop_final") \
        or d.get("after_stop") or d.get("stop_result") or d
    listeners = host.get("port_31100_listeners", host.get("listeners"))
    cores = host.get("zethus_core_processes", host.get("core_processes"))
    workers = host.get("gateway_or_worker_processes",
                       host.get("worker_processes"))
    if isinstance(workers, list):
        workers = len(workers)
    lease = str(host.get("lease_status") or d.get("lease_status") or
                d.get("lease_status_after_stop_verbatim") or "")
    return listeners, cores, workers, lease


def _is_generation(r) -> bool:
    return (r.schema == "zethus.generation-proof/v1"
            or isinstance(r.data.get("event_counts"), dict))


def _first_job_rows(ctx: GateContext, after, anchor_filename):
    if not after:
        return [Criterion(
            "First job after the second launch: no timeout, no compile stall",
            "job_completed; no later denoise step slower than 3x the first step",
            None, "NO RECEIPT", anchor_filename,
            "No generation receipt follows the second launch yet")]
    job = after[0]
    timing = job.data.get("timing") or {}
    steps = [t for t in (timing.get("denoise_step_times_s") or [])
             if isinstance(t, (int, float))]
    err = job.data.get("error")
    done = job.data.get("outcome") == "job_completed" \
        and not job.is_failed and err in (None, "", "None")
    stall = None
    if len(steps) >= 2:
        first_step = steps[0]
        later = max(steps[1:]) if first_step > 0 else 0.0
        if later > STALL_FACTOR * first_step:
            stall = (first_step, later)
    ok = done and stall is None
    value = (f"outcome={job.data.get('outcome')}, error={err!r}, "
             f"steps={steps[:5]}")
    return [Criterion(
        "First job after the second launch: no timeout, no compile stall",
        "job_completed; no later denoise step slower than 3x the first step",
        value, "GREEN" if ok else "RED", job.filename,
        "The first job on the relaunched stack, read from its receipt"
        if stall is None else
        f"A later step took {stall[1]} s against a first step of "
        f"{stall[0]} s: a compile stall beyond the first kernel use")]


def judge(ctx: GateContext) -> dict:
    w4 = ctx.w4_receipts()
    criteria: list[Criterion] = []
    launches = sorted((r for r in w4 if _is_launch(r)),
                      key=lambda r: r.timestamp)
    stops = sorted((r for r in w4 if _is_stop(r)), key=lambda r: r.timestamp)
    # Z-486 audit: the NEWEST g13 receipt speaks (the first one on disk was W4's, so a later window's READY times were never read).
    g13 = max((r for r in w4 if r.schema == "zethus.g13/1"), key=lambda r: r.timestamp, default=None)

    # -- the stop leaves nothing running -----------------------------------
    if not stops:
        criteria.append(Criterion(
            "After -Stop: nothing left running, port 31100 clear, lease free",
            "port listeners 0, core processes 0, workers 0, lease free or stale",
            None, "NO RECEIPT", None,
            "No W4 stop receipt at or after the freeze "
            "(the stop runs after the loop, about 10:47)"))
    else:
        s = stops[-1]
        listeners, cores, workers, lease = _stop_counts(s.data)
        lease_free = any(w in lease.lower()
                         for w in ("free", "stale", "released"))
        ok = (listeners == 0 and lease_free
              and cores in (0, None) and workers in (0, None))
        criteria.append(Criterion(
            "After -Stop: nothing left running, port 31100 clear, lease free",
            "port listeners 0, core processes 0, workers 0, lease free or stale",
            f"listeners={listeners}, core={cores}, workers={workers}, "
            f"lease={lease[:60]!r}",
            "GREEN" if ok else "RED", s.filename,
            "Read from the stop receipt's own counts; counts it does "
            "not name are not held against it"))

    # -- the second launch is no slower ------------------------------------
    g13_first = g13.data.get("first_launch_ready_s") if g13 else None
    g13_second = ((g13.data.get("second_launch") or {}).get("ready_s")
                  if g13 else None)
    if isinstance(g13_first, (int, float)) \
            and isinstance(g13_second, (int, float)):
        criteria.append(Criterion(
            "Second launch reaches READY no slower than the first",
            "second ready_s <= the first launch's ready_s (and inside 120 s)",
            f"first ready_s={g13_first}, second ready_s={g13_second} "
            f"(from the G13 receipt itself)",
            "GREEN" if g13_second <= g13_first and g13_second <= 120.0
            else "RED", g13.filename,
            "Both READY times carried on the stop-and-restart receipt"))
    elif len(launches) < 2:
        criteria.append(Criterion(
            "Second launch reaches READY no slower than the first",
            "second ready_s <= the first launch's ready_s (and inside 120 s)",
            None, "NO RECEIPT", launches[-1].filename if launches else None,
            "Only one desktop-launch receipt on disk; the second launch "
            "follows the stop"))
    else:
        first, second = launches[0], launches[-1]
        r1 = first.data.get("ready_s")
        r2 = second.data.get("ready_s")
        if not isinstance(r1, (int, float)) or not isinstance(r2, (int, float)):
            criteria.append(Criterion(
                "Second launch reaches READY no slower than the first",
                "second ready_s <= the first launch's ready_s (and inside 120 s)",
                f"first={r1!r}, second={r2!r}", "NO RECEIPT", second.filename,
                "A launch receipt names no numeric ready_s"))
        else:
            criteria.append(Criterion(
                "Second launch reaches READY no slower than the first",
                "second ready_s <= the first launch's ready_s (and inside 120 s)",
                f"first ready_s={r1}, second ready_s={r2}",
                "GREEN" if r2 <= r1 and r2 <= 120.0 else "RED",
                second.filename, "READY read from the launch receipts"))

    # -- the first job after it runs clean ----------------------------------
    if g13 is not None:
        by_name = {r.filename: r for r in w4}
        pointed = ((g13.data.get("first_job") or {}).get("receipt") or "")
        pointed = str(pointed).replace("\\", "/").rsplit("/", 1)[-1]
        job0 = by_name.get(pointed)
        after = [job0] if job0 is not None else sorted(
            (g for g in w4 if _is_generation(g)
             and g.timestamp > g13.timestamp), key=lambda r: r.timestamp)
        criteria.extend(_first_job_rows(ctx, after, g13.filename))
    elif len(launches) < 2:
        criteria.append(Criterion(
            "First job after the second launch: no timeout, no compile stall",
            "job_completed; no later denoise step slower than 3x the first step",
            None, "NO RECEIPT", None,
            "The second launch has not happened; its first job cannot be read"))
    else:
        second = launches[-1]
        after = sorted((g for g in w4 if _is_generation(g)
                        and g.timestamp > second.timestamp),
                       key=lambda r: r.timestamp)
        criteria.extend(_first_job_rows(ctx, after, second.filename))

    verdict = compute_gate_verdict(criteria)
    reds = [c.name for c in criteria if c.verdict == "RED"]
    missing = [c.name for c in criteria if c.verdict == "NO RECEIPT"]
    detail = f"G13 {verdict}: " + (
        "stop clean, relaunch no slower, first job clean"
        if verdict == "GREEN"
        else f"outside bar: {reds}" if reds else f"missing: {missing}")
    primary = None
    for c in criteria:
        if c.receipt:
            primary = c.receipt
    return GateResult(GATE, NAME, PRIORITY, verdict,
                      [c.to_dict() for c in criteria], detail, primary).to_dict()


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
FREEZE_STAMP = "2026-11-03T07:15:00Z"


def _launch(filename, created, ready_s):
    return {
        "filename": filename, "created": created,
        "schema": "zethus.g1-launch/1", "ready_s": ready_s,
        "health_at_ready": {"status": "ok"},
    }


def _stop(listeners=0, cores=0, workers=0, lease="[lease] free"):
    return {
        "filename": "20261103-104700_w4_g13_stop.json",
        "created": "2026-11-03T10:47:00Z",
        "schema": "zethus.stop/1",
        "after_stop": {"port_31100_listeners": listeners,
                       "zethus_core_processes": cores,
                       "gateway_or_worker_processes": workers,
                       "lease_status": lease},
    }


L1 = _launch("20261103-075342_w4_g1_launch.json", "2026-11-03T07:53:42Z", 40.7)
L2 = _launch("20261103-104800_w4_g13_launch2.json", "2026-11-03T10:48:00Z", 35.0)


def _job(steps=(12.0, 1.0, 1.0), outcome="job_completed"):
    return {
        "filename": "20261103-105000_w4_g13_first_job.json",
        "created": "2026-11-03T10:50:00Z",
        "receipt": "zethus.generation-proof/v1", "outcome": outcome,
        "event_counts": {"job_completed": 1},
        "timing": {"denoise_step_times_s": list(steps)},
    }


FIXTURES: list[dict[str, Any]] = [
    {
        "name": "green_valid_w4",
        "since": FREEZE_STAMP,
        "receipts": [L1, _stop(), L2, _job()],
        "expected_verdict": "GREEN",
        "description": "Stop leaves nothing, second launch 35.0 s against 40.7 s, first job completes with one slow first step only",
    },
    {
        "name": "red_field_flipped",
        "since": FREEZE_STAMP,
        "receipts": [L1, _stop(), _launch(L2["filename"], L2["created"], 55.0), _job()],
        "expected_verdict": "RED",
        "description": "The second launch took 55.0 s against the first's 40.7 s",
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
        "receipts": [_launch("20261103-065342_w3_g1_launch.json",
                             "2026-11-03T06:53:42Z", 40.7)],
        "expected_verdict": "NO RECEIPT",
        "description": "Passing fields, all written before the freeze",
    },
    {
        "name": "fail_receipt_with_passing_name",
        "since": FREEZE_STAMP,
        "receipts": [L1, _stop(), L2, _job(outcome="job_failed")],
        "expected_verdict": "RED",
        "description": "The first job after the relaunch failed under a passing name",
    },
    {
        "name": "red_stop_left_a_core",
        "since": FREEZE_STAMP,
        "receipts": [L1, _stop(cores=1), L2, _job()],
        "expected_verdict": "RED",
        "description": "-Stop left one zethus-core process running",
    },
    {
        "name": "red_compile_stall_second_step",
        "since": FREEZE_STAMP,
        "receipts": [L1, _stop(), L2, _job(steps=(2.0, 40.0, 1.0))],
        "expected_verdict": "RED",
        "description": "The first job's second step took 40 s against a 2 s first step: a stall beyond the first kernel use",
    },
]


# Z-486 audit: two g13 receipts, W4's (second launch slower: RED) and a later window's (faster): the later one speaks.
def _g13(filename, created, first, second, job_name):
    return {"filename": filename, "created": created, "receipt": "zethus.g13/1", "schema": "zethus.g13/1",
            "first_launch_ready_s": first, "second_launch": {"ready_s": second, "ready": True},
            "first_job": {"receipt": job_name, "verdict": "PASS", "outcome": "job_completed"},
            "after_stop": {"port_31100_listeners": 0, "zethus_core_processes": 0, "gateway_or_worker_processes": [], "lease_status": "[lease] free"}}


_G13_OLD = _g13("20261103-102853_w4_g13_stop_restart.json", "2026-11-03T10:28:53Z", 40.7, 90.0, "20261103-105000_w4_g13_first_job.json")
_G13_NEW = _g13("20261103-211500_w6_g13_stop_restart.json", "2026-11-03T21:15:00Z", 41.0, 35.0, "20261103-211000_w6_c_first_job_pass.json")
_JOB_NEW = dict(_job(), filename="20261103-211000_w6_c_first_job_pass.json", created="2026-11-03T21:10:00Z")
FIXTURES.append({
    "name": "green_a_later_g13_receipt_speaks_over_an_older_one",
    "since": FREEZE_STAMP,
    "receipts": [L1, _stop(), _job(), _G13_OLD, _JOB_NEW, _G13_NEW],
    "expected_verdict": "GREEN",
    "expected_text": ["Second launch reaches READY no slower than the first"],
    "description": "Z-486 audit: W4's g13 receipt (second launch 90.0 s against 40.7 s) and a later window's (35.0 s against 41.0 s): the newest speaks",
})

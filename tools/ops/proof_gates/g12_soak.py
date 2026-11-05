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

Owner-word amendment (Z-601, held): the between-jobs row reads the
return by kill-or-release - a job that never came back in band but
whose stack was killed for the next job returned by the kill, and a
job that held while the loop ran on past it is the accepted hold,
named in the row; only a never-back job whose next job failed or
never ran is a hold that reads RED.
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
        return [r.data.get("job_id") for r in marked], marked, idle, "marker", None
    log = ctx.live_root / "Temp" / "proof" / "w4_loop.log"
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
    start = None
    ref = ctx.live_root / "Temp" / "proof" / "w4_loop_idle_reference.txt"
    if ref.is_file():
        try:
            first = ref.read_text(encoding="utf-8",
                                  errors="replace").strip().splitlines()[0]
            stamp, _, mb = first.partition("\t")
            start = datetime.fromisoformat(
                stamp.replace("Z", "+00:00")).timestamp()
            idle = float(mb or first.split()[-1])
        except Exception:
            idle, start = None, None
    by_name = {r.filename: r for r in w4}
    receipts = [by_name[p] for p in paths if p in by_name]
    # A loop receipt can exist with no row in the log (loop_02): during
    # the loop the stack runs nothing else, so generation receipts inside
    # the loop's window join the pool. The stop that ends the window
    # bounds it once that receipt exists.
    if start is not None:
        end = None
        for r in w4:
            if r.schema and ("stop" in r.schema or r.schema == "zethus.g13/1") \
                    and r.timestamp > start:
                end = r.timestamp
                break
        known = {r.filename for r in receipts}
        for r in w4:
            if _is_generation(r) and r.filename not in known \
                    and r.timestamp >= start \
                    and (end is None or r.timestamp <= end):
                receipts.append(r)
    return paths, receipts, idle, "log", start


ADAPTER_LUID = "0x000180C5"


def _stack_launches(ctx: GateContext) -> list[float]:
    """Epochs of stack launches, from the console index lines."""
    path = ctx.live_root / "Temp" / "proof" / "w4_console_path.txt"
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding="utf-8",
                               errors="replace").splitlines():
        stamp = line.split("\t")[0].strip() if "\t" in line \
            else line.split(",", 1)[0].strip()
        try:
            out.append(datetime.fromisoformat(
                stamp.replace("Z", "+00:00")).timestamp())
        except Exception:
            continue
    return sorted(out)


def _driver_rows(ctx: GateContext, loop_start):
    """(job, started epoch, has_restart, receipt basename) from the loop log.

    A row's `restart` entry means the driver killed the stack before
    that row's job; the kill belongs to the previous job's return.
    """
    log = ctx.live_root / "Temp" / "proof" / "w4_loop.log"
    if not log.is_file() or loop_start is None:
        return []
    day = datetime.fromtimestamp(loop_start).date()
    rows = []
    try:
        lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    except Exception:
        return []
    for line in lines:
        brace = line.find("{")
        if brace < 0:
            continue
        try:
            rec = json.loads(line[brace:])
        except Exception:
            continue
        started = rec.get("started")
        if not rec.get("job") or not isinstance(started, str):
            continue
        try:
            hh, mm, ss = (int(x) for x in started.split(":"))
        except Exception:
            continue
        from datetime import time as _time
        epoch = datetime.combine(day, _time(hh, mm, ss)).timestamp()
        secs = rec.get("seconds")
        rows.append((str(rec["job"]),
                     epoch,
                     isinstance(rec.get("restart"), dict),
                     str(rec.get("receipt") or "").replace("\\", "/")
                     .rsplit("/", 1)[-1],
                     float(secs) if isinstance(secs, (int, float))
                     else None))
    return rows


def _typeperf_samples(ctx: GateContext):
    """(epoch, dedicated_mb) for the 7900 XTX adapter, from the PDH CSV."""
    path = ctx.live_root / "Temp" / "proof" / "w4_typeperf.csv"
    if not path.is_file():
        return None
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except Exception:
        return None
    if not lines:
        return None
    header = next(csv.reader([lines[0]]))
    col = next((i for i, name in enumerate(header)
                if ADAPTER_LUID in name and "Dedicated Usage" in name), None)
    if col is None:
        return None
    out = []
    for row in csv.reader(lines[1:]):
        if len(row) <= col:
            continue
        try:
            t = datetime.strptime(row[0].strip(),
                                  "%m/%d/%Y %H:%M:%S.%f").timestamp()
            out.append((t, float(row[col]) / 1_000_000.0))
        except Exception:
            continue
    return out or None


def _growth(ctx: GateContext, pool):
    """(pct_by_pid, source) from the private-bytes CSV."""
    csv_path = ctx.live_root / "Temp" / "proof" / "w4_loop_private_bytes.csv"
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
    ids, pool, idle_ref, source, loop_start = _loop_jobs(ctx, w4)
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
    # The record is Temp/proof/w4_typeperf.csv (Argon 10:18): the 7900 XTX
    # adapter's Dedicated Usage every 5 s. For each loop job's receipt
    # time, the first later sample back within 300 MB of the pre-loop
    # idle sample, and how many seconds that took.
    if source == "marker" and pool and idle_ref is not None:
        betweens = [r.data.get("between_idle_mb") for r in pool
                    if isinstance(r.data.get("between_idle_mb"), (int, float))]
        worst_b = max(betweens) if betweens else None
        def _nm(r):
            return r.filename.split("proof_w4_")[-1].removesuffix(".json") \
                .removeprefix("w4_")
        returned = [r for r in pool if isinstance(
            r.data.get("between_idle_mb"), (int, float))]
        kill = [_nm(r) for r in returned
                if r.data.get("soak_next_restart") is True]
        # Kill-or-release (owner word, Z-601 held amendment): a job whose
        # memory never came back in band but whose stack was killed for
        # the next job returned by kill; a job that held while a later
        # loop job completed is the accepted hold. Neither is a RED hold.
        kill += [_nm(r) for r in pool
                 if r.data.get("soak_never_back") is True
                 and r.data.get("soak_next_restart") is True]
        _later_done = {id(r): any(
            o.timestamp > r.timestamp
            and o.data.get("outcome") in ("job_completed", "job_cancelled")
            for o in pool) for r in pool}
        held_ok = [_nm(r) for r in pool
                   if r.data.get("soak_never_back") is True
                   and r.data.get("soak_next_restart") is not True
                   and _later_done[id(r)]]
        rel = [_nm(r) for r in returned
               if r.data.get("soak_next_restart") is not True]
        inband = [_nm(r) for r in pool
                  if r.data.get("soak_in_band") is True]
        held = [_nm(r) for r in pool
                if r.data.get("soak_never_back") is True
                and r.data.get("soak_next_restart") is not True
                and not _later_done[id(r)]]
        over_held = [r for r in returned
                     if r.data["between_idle_mb"] > idle_ref + IDLE_BAR_MB
                     and r.data.get("soak_next_restart") is not True]
        counts = (f"; kill (the next driver row restarts the stack): "
                  f"{len(kill)} {kill}; release (no restart on the next "
                  f"row): {len(rel)} {rel}; already inside the band at "
                  f"the job's end: {len(inband)} {inband}; held, the "
                  f"loop continued (accepted hold): {len(held_ok)} "
                  f"{held_ok}; never back: "
                  f"{len(held)} {held}")
        criteria.append(Criterion(
            "Dedicated memory between jobs within 300 MB of the first idle reading",
            f"between-jobs reading at most first idle + {IDLE_BAR_MB:.0f} MB, "
            f"or the return made by killing the stack for the next job "
            f"(kill-or-release, owner word Z-601)",
            f"first idle={idle_ref} MB, worst between-jobs={worst_b} MB"
            f"{counts}" if worst_b is not None else None,
            "GREEN" if worst_b is not None
            and not held and not over_held else "RED",
            pool[-1].filename, "Fixture readings carried on the receipts"))
        tp = None
        times = []
    else:
        tp = _typeperf_samples(ctx)
        times = [r.timestamp for r in pool]
    times = [r.timestamp for r in pool]
    if source == "marker":
        pass
    elif not pool or tp is None:
        criteria.append(Criterion(
            "Dedicated memory between jobs within 300 MB of the first idle reading",
            f"first sample after each job back within {IDLE_BAR_MB:.0f} MB "
            f"of the pre-loop idle sample, before the next job",
            None, "NO RECEIPT", None,
            "The typeperf counter log (Temp/proof/w4_typeperf.csv) is not "
            "on disk"))
    else:
        anchor = loop_start if loop_start is not None else times[0] - 1
        idle_idx = max((i for i, (t, _d) in enumerate(tp) if t <= anchor),
                       default=None)
        if idle_idx is None:
            criteria.append(Criterion(
                "Dedicated memory between jobs within 300 MB of the first idle reading",
                f"first sample after each job back within {IDLE_BAR_MB:.0f} MB "
                f"of the pre-loop idle sample, before the next job",
                None, "NO RECEIPT", None,
                "No typeperf sample precedes the first loop job"))
        else:
            idle_mb = tp[idle_idx][1]
            ceiling = idle_mb + IDLE_BAR_MB
            rows = _driver_rows(ctx, loop_start)
            row_by_receipt = {base: (job, st, has_r, secs)
                              for job, st, has_r, base, secs in rows
                              if base}
            # The transition ledger: the pooled receipts, plus driver
            # rows whose job ran but left no counted receipt (the
            # quarantined first loop_04), inserted by their end time.
            pooled_names = {r.filename for r in pool}
            entries = []
            for r in pool:
                entries.append({"end": r.timestamp, "receipt": r,
                                "row": row_by_receipt.get(r.filename)})
            for job, st, has_r, base, secs in rows:
                if base and base not in pooled_names \
                        and st >= (loop_start or 0):
                    end = None
                    try:
                        end = datetime.strptime(base[:15],
                                                "%Y%m%d-%H%M%S").timestamp()
                    except Exception:
                        if secs is not None:
                            end = st + secs
                    if end is not None:
                        entries.append({"end": end, "receipt": None,
                                        "row": (job, st, has_r, secs)})
            entries.sort(key=lambda e: e["end"])
            seg: list[str] = []
            missing = []
            last_open = False
            done: list[float] = []
            kill_made = 0
            kill: list[str] = []
            rel: list[str] = []
            inband: list[str] = []
            held: list[str] = []
            held_ok: list[str] = []
            verdict = "GREEN"
            for n, ent in enumerate(entries):
                if ent["receipt"] is None and n == len(entries) - 1:
                    continue  # a trailing row with no successor has
                    # no transition; it only decided the previous kill
                job_t = ent["end"]
                r = ent["receipt"]
                if r is not None:
                    row = row_by_receipt.get(r.filename)
                    short = (row[0] if row else
                             r.filename.split("proof_w4_")[-1]
                             .removesuffix(".json"))
                    evidence = r.filename
                else:
                    short = ent["row"][0]
                    evidence = pool[-1].filename
                short = short.removeprefix("w4_") \
                    + ("" if r is not None else " (no counted receipt)")
                nxt = entries[n + 1] if n + 1 < len(entries) else None
                gap = None
                if nxt is not None and nxt["receipt"] is not None:
                    e2e = (nxt["receipt"].data.get("timing") or {}) \
                        .get("end_to_end_s")
                    if isinstance(e2e, (int, float)):
                        gap = round(nxt["receipt"].timestamp - e2e - job_t)
                horizon = nxt["receipt"].timestamp \
                    if nxt is not None and nxt["receipt"] is not None \
                    else None
                at_end = None
                for t, ded in tp:
                    if t <= job_t:
                        at_end = ded
                    else:
                        break
                if at_end is not None and at_end <= ceiling:
                    inband.append(short)
                    seg.append(f"{short}: already inside the band at "
                               f"its end ({round(at_end)} MB)")
                    continue
                back = None
                for t, ded in tp:
                    if t <= job_t:
                        continue
                    if horizon is not None and t >= horizon:
                        break
                    if ded <= ceiling:
                        back = round(t - job_t, 1)
                        break
                first_row_after = next(
                    ((st, has_r) for _j, st, has_r, _b, _s
                     in sorted(rows, key=lambda x: x[1])
                     if st >= job_t - 2), None)
                nxt_restart = bool(nxt and nxt["row"] and nxt["row"][2]) \
                    or bool(first_row_after and first_row_after[1])
                if back is not None:
                    done.append(back)
                    if nxt_restart:
                        kill.append(short)
                        seg.append(f"{short}: back in {back} s (kill: "
                                   f"the next driver row restarts)")
                    else:
                        rel.append(short)
                        seg.append(f"{short}: back in {back} s (release)")
                else:
                    if nxt_restart:
                        # Kill-or-release (owner word, Z-601 held
                        # amendment): never in band before the next job,
                        # but the stack was killed for it - the return
                        # was made by the kill, not held.
                        kill.append(short)
                        kill_made += 1
                        seg.append(f"{short}: never in band before the "
                                   f"next job; returned by kill (the "
                                   f"next driver row restarts the stack)")
                    elif nxt is not None and nxt["receipt"] is not None \
                            and nxt["receipt"].data.get("outcome") in (
                            "job_completed", "job_cancelled"):
                        # The accepted hold (owner word, Z-601): the
                        # memory held and the loop ran on past it.
                        held_ok.append(short)
                        seg.append(f"{short}: never back"
                                   + (f" (gap {gap} s to the next job)"
                                      if gap is not None else "")
                                   + " (no restart; held - the loop "
                                   "continued past it, accepted hold)")
                    else:
                        held.append(short)
                        seg.append(f"{short}: never back"
                                   + (f" (gap {gap} s to the next job)"
                                      if gap is not None else "")
                                   + " (no restart; held)")
                        if nxt is not None:
                            missing.append(evidence)
                        else:
                            last_open = True
            if missing:
                verdict = "RED"
            elif last_open:
                verdict = "NO RECEIPT"
            criteria.append(Criterion(
                "Dedicated memory between jobs within 300 MB of the first idle reading",
                f"first sample after each job back within {IDLE_BAR_MB:.0f} MB "
                f"of the pre-loop idle sample, before the next job, or the "
                f"return made by killing the stack for the next job "
                f"(kill-or-release, owner word Z-601)",
                f"pre-loop idle sample={round(idle_mb)} MB (adapter "
                f"dedicated, desktop included); {len(done) + kill_made} "
                f"returns owed and made ({len(done)} back in band, "
                f"{kill_made} by kill), slowest "
                f"{max(done) if done else '-'} s; "
                f"kill (the next driver row restarts the stack): "
                f"{len(kill)} {kill}; release (no restart on the next "
                f"row): {len(rel)} {rel}; already inside the band at "
                f"the job's end: {len(inband)} {inband}; held, the loop "
                f"continued (accepted hold): {len(held_ok)} {held_ok}; "
                f"never back: {len(held)} {held}; transitions: "
                + "; ".join(seg),
                verdict, pool[-1].filename,
                "Read from Temp/proof/w4_typeperf.csv, 5 s samples"))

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
    lease_file = None
    if pool:
        since_pool = pool[0].timestamp
        loop_end = pool[-1].timestamp
        for r in sorted((r for r in w4 if r.timestamp >= since_pool),
                        key=lambda r: r.timestamp):
            # Z-486 D: the lease the row judges is the one the loop ends with; a lease acquired after the loop's last receipt is a new
            # session (Cursor's, the owner's Studio), and a release after it is not the loop's release.
            if r.timestamp > loop_end and (r.data.get("action") == "acquire" or r.data.get("verdict") == "ACQUIRED"):
                break
            text = None
            if r.data.get("verdict") == "RELEASED":
                text = "gpu lease receipt verdict RELEASED"
            for host in (r.data, r.data.get("final_stop") or {},
                         r.data.get("after_stop") or {}):
                val = host.get("lease_status_after_stop_verbatim") \
                    or host.get("lease_status")
                if isinstance(val, str) and val:
                    text = val
                    break
            if text and any(w in text.lower()
                            for w in ("free", "stale", "released")):
                lease_txt, lease_file = text, r.filename
    if lease_txt:
        criteria.append(Criterion(
            "The lease is released at the end of the loop",
            "a post-loop receipt names the lease free, stale or released",
            lease_txt[:70], "GREEN", lease_file,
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
        "name": "red_kill_release_held_from_rows",
        "since": FREEZE_STAMP,
        "receipts": [
            {**_job("20261103-095540_proof_w4_w4_loop_01_pass.json",
                    "2026-11-03T09:55:40Z", "job_l1", between=300.0),
             "soak_idle_mb": 195.8, "soak_next_restart": True},
            _job("20261103-095709_proof_w4_w4_loop_02_pass.json",
                 "2026-11-03T09:57:09Z", "job_l2", between=320.0),
            {**_job("20261103-095800_proof_w4_w4_loop_03_pass.json",
                    "2026-11-03T09:58:00Z", "job_l3"),
             "soak_in_band": True},
            {**_job("20261103-095900_proof_w4_w4_loop_04_pass.json",
                    "2026-11-03T09:59:00Z", "job_l4"),
             "soak_never_back": True, "soak_private_growth_pct": 1.5},
            STOP],
        "expected_verdict": "RED",
        "expected_text": [
            "kill (the next driver row restarts the stack): 1 "
            "['loop_01_pass']",
            "release (no restart on the next row): 1 ['loop_02_pass']",
            "already inside the band at the job's end: 1 "
            "['loop_03_pass']",
            "never back: 1 ['loop_04_pass']"],
        "description": "One restart row between two jobs, none between the others: kill 1, release 1, one already in band, one held; the row stays RED (Argon 10:46, DeepSeek's split)",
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
    {
        "name": "green_never_back_but_returned_by_kill",
        "since": FREEZE_STAMP,
        "receipts": [
            {**_job("20261103-095540_proof_w4_w4_loop_01_pass.json",
                    "2026-11-03T09:55:40Z", "job_l1", between=300.0),
             "soak_idle_mb": 195.8, "soak_next_restart": True},
            _job("20261103-095709_proof_w4_w4_loop_02_pass.json",
                 "2026-11-03T09:57:09Z", "job_l2", between=320.0),
            {**_job("20261103-095800_proof_w4_w4_loop_03_pass.json",
                    "2026-11-03T09:58:00Z", "job_l3"),
             "soak_in_band": True},
            {**_job("20261103-095900_proof_w4_w4_loop_04_pass.json",
                    "2026-11-03T09:59:00Z", "job_l4"),
             "soak_never_back": True, "soak_next_restart": True,
             "soak_private_growth_pct": 1.5},
            STOP],
        "expected_verdict": "GREEN",
        "expected_text": [
            ("kill (the next driver row restarts the stack): 2 "
             "['loop_01_pass', 'loop_04_pass']"),
            "never back: 0 []"],
        "description": "Z-601 (held, owner word): loop_04 never came back in band but the next driver row restarted the stack - the return was made by the kill, so the row reads it as returned (kill-or-release); without the amendment this world reads RED",
    },
    {
        "name": "red_never_back_without_restart_stays_held",
        "since": FREEZE_STAMP,
        "receipts": [
            {**_job("20261103-095540_proof_w4_w4_loop_01_pass.json",
                    "2026-11-03T09:55:40Z", "job_l1", between=300.0),
             "soak_idle_mb": 195.8, "soak_next_restart": True},
            _job("20261103-095709_proof_w4_w4_loop_02_pass.json",
                 "2026-11-03T09:57:09Z", "job_l2", between=320.0),
            {**_job("20261103-095800_proof_w4_w4_loop_03_pass.json",
                    "2026-11-03T09:58:00Z", "job_l3"),
             "soak_in_band": True},
            {**_job("20261103-095900_proof_w4_w4_loop_04_pass.json",
                    "2026-11-03T09:59:00Z", "job_l4"),
             "soak_never_back": True, "soak_private_growth_pct": 1.5},
            STOP],
        "expected_verdict": "RED",
        "expected_text": ["never back: 1 ['loop_04_pass']"],
        "description": "Z-601 mutant: the twin of the kill-return world with only the restart flag removed - never back and no kill is a true hold and stays RED",
    },
    {
        "name": "green_held_and_the_loop_continued_accepted",
        "since": FREEZE_STAMP,
        "receipts": [
            {**_job("20261103-095540_proof_w4_w4_loop_01_pass.json",
                    "2026-11-03T09:55:40Z", "job_l1", between=300.0),
             "soak_idle_mb": 195.8, "soak_next_restart": True},
            {**_job("20261103-095800_proof_w4_w4_loop_03_pass.json",
                    "2026-11-03T09:58:00Z", "job_l3"),
             "soak_never_back": True},
            {**_job("20261103-095900_proof_w4_w4_loop_04_pass.json",
                    "2026-11-03T09:59:00Z", "job_l4", between=210.0),
             "soak_private_growth_pct": 1.5},
            STOP],
        "expected_verdict": "GREEN",
        "expected_text": [("held, the loop continued (accepted hold): 1 "
                           "['loop_03_pass']")],
        "description": "Z-601 (held, owner word): loop_03 never came back and no restart followed, but loop_04 completed after it - the accepted hold is named, not failed (without the amendment this world reads RED)",
    },
    {
        "name": "red_held_and_the_next_job_failed",
        "since": FREEZE_STAMP,
        "receipts": [
            {**_job("20261103-095540_proof_w4_w4_loop_01_pass.json",
                    "2026-11-03T09:55:40Z", "job_l1", between=300.0),
             "soak_idle_mb": 195.8, "soak_next_restart": True},
            {**_job("20261103-095800_proof_w4_w4_loop_03_pass.json",
                    "2026-11-03T09:58:00Z", "job_l3"),
             "soak_never_back": True},
            _job("20261103-095900_proof_w4_w4_loop_04_pass.json",
                 "2026-11-03T09:59:00Z", "job_l4", outcome="job_failed",
                 between=210.0),
            STOP],
        "expected_verdict": "RED",
        "description": "Z-601 mutant: the job after the hold failed - a hold the loop did not survive stays RED",
    },
]

# Z-486 D: a lease acquired after the loop's last receipt is a new session; its release is not the loop's release.
FIXTURES.append({
    "name": "no_receipt_a_later_session_release_is_not_the_loops",
    "since": FREEZE_STAMP,
    "receipts": GREEN_SET + [
        {"filename": "20261103-175638_gpu_lease_acquire.json", "created": "2026-11-03T17:56:38Z", "action": "acquire", "verdict": "ACQUIRED"},
        {"filename": "20261103-175900_gpu_lease_release.json", "created": "2026-11-03T17:59:00Z", "action": "release", "verdict": "RELEASED"},
    ],
    "expected_verdict": "NO RECEIPT",
    "description": "No stop of the loop's own: the only release on disk follows a later acquire (Cursor's or the owner's session), so the loop's lease row has no receipt",
})

# Z-486 (OpenCode's want, 19:06): a lease acquire DURING the loop (a restart between two jobs) must not end the lease scan; the loop's own stop,
# later, still names the lease free.
FIXTURES.append({
    "name": "green_an_acquire_during_the_loop_does_not_hide_the_loops_own_stop",
    "since": FREEZE_STAMP,
    "receipts": GREEN_SET + [
        {"filename": "20261103-095800_gpu_lease_acquire.json", "created": "2026-11-03T09:58:00Z", "action": "acquire", "verdict": "ACQUIRED"},
        STOP],
    "expected_verdict": "GREEN",
    "expected_text": ["The lease is released at the end of the loop"],
    "description": "A lease acquired between loop jobs 2 and 3 (a restart inside the loop) comes before the loop's last receipt, so the scan goes on to the loop's own stop, which names the lease free",
})


"""Z-423 (Plan B18, G8): Cancel and recovery judge (OpenCode, Agent-Lead-QA,
taken over from ZCode-2 per Argon msg-248 / B19l(41)).

Reads fields from W4 receipts only. A cancel row exists per cancel stage:

  - native denoise (`ltx25_distilled`, cancel.requested "denoise:<n>"):
    the terminal event within 250 ms on the socket's own stamp
    (cancel.seconds_to_terminal_event).
  - legacy denoise (the uncensored model_id): within one step plus 3 s
    (one step read from the job's own step times).
  - VAE decode (cancel.requested "vae_decode:<n>"): within 5 s.
  - cold load: the derived zethus.cancel-leg/1 receipt's
    request_to_terminal_s within its bound_s; for latency and memory it
    counts with `derived: true` printed beside the row (B19l(44)); its
    next-job row reads NO RECEIPT until a job completes after it on the
    same gateway session.
  - mux (Z-350, the 721-frame clip): NOT RUN reads NO RECEIPT.

After every cancel: dedicated memory back within 300 MB of idle inside
15 s (zethus.cancel-idle/1, matched on its inner leg name), and the
next job completes (the first generation receipt on the same base that
finishes job_completed after the cancel). No number is printed that
code did not read from a receipt.
"""

from __future__ import annotations

import copy
from typing import Any

from .context import Criterion, GateContext, GateResult, compute_gate_verdict, window_of

GATE = "G8"
NAME = "Cancel and recovery"
PRIORITY = "P0"

NATIVE_TERMINAL_BAR_S = 0.250
LEGACY_STEP_SLACK_S = 3.0
DECODE_TERMINAL_BAR_S = 5.0
COLDLOAD_TERMINAL_BAR_S = 5.0
MUX_TERMINAL_BAR_S = 5.0
IDLE_BAR_MB = 300.0
IDLE_WINDOW_S = 15.0


def _is_generation(r) -> bool:
    return r.schema == "zethus.generation-proof/v1"


def _is_cancel_gen(r) -> bool:
    return _is_generation(r) and isinstance(r.data.get("cancel"), dict)


def _is_derived_leg(r) -> bool:
    return r.schema == "zethus.cancel-leg/1"


def _is_idle(r) -> bool:
    return r.schema == "zethus.cancel-idle/1"


def _model_id(r) -> str:
    return str((r.data.get("request") or {}).get("model_id") or "")


# Z-486 F: the core's own phase names. A file-step cancel is requested as `export:<n>` (receipt 20261103-180730_d1_z480_export_cancel_721_bank3332_pass.json,
# `cancel.requested` "export:0"); the matrix row is the mux row. The judge used to look for the text `mux` only, so no export leg could ever read.
STAGE_ALIASES = {"export": "mux"}


def _stage(r) -> str:
    req = str((r.data.get("cancel") or {}).get("requested") or "")
    stage = req.split(":", 1)[0]
    return STAGE_ALIASES.get(stage, stage)


def _step_bound(r) -> float | None:
    timing = r.data.get("timing") or {}
    times = [t for t in (timing.get("denoise_step_times_s") or [])
             if isinstance(t, (int, float))]
    times += [t for t in (timing.get("step_times_s") or [])
              if isinstance(t, (int, float))]
    return max(times) if times else None


RECOVERY_WINDOW_S = 900.0     # Z-486 C: the next job starts within 15 minutes of the cancel (bridge_support.RECOVERY_WINDOW_S, G10's rule)


def _start_ts(r) -> float:
    """When the job started: its receipt is stamped at the end, `timing.end_to_end_s` earlier."""
    e2e = (r.data.get("timing") or {}).get("end_to_end_s")
    return r.timestamp - (float(e2e) if isinstance(e2e, (int, float)) else 0.0)


def _first_follow(receipts, at: float, base=None):
    """Z-595 (Argon msg-396 item 4): the first generation receipt that STARTED after `at` and within
    RECOVERY_WINDOW_S of it on the cancel's gateway base, whatever its outcome. A follow-up that started
    in time and ended job_failed is a failed recovery and reads RED; only an absent or late follow-up
    stays NO RECEIPT."""
    for r in sorted(receipts, key=lambda x: x.timestamp):
        if "cancel" in r.data:
            continue
        st = _start_ts(r)
        if st > at and st - at <= RECOVERY_WINDOW_S \
                and (base is None or r.data.get("base") in (None, base)):
            return r
    return None


def _rows_for_cancel(ctx, r, kind: str, bar_s: float | None,
                     bar_text: str, gens, idles) -> list[Criterion]:
    rows: list[Criterion] = []
    cancel = r.data.get("cancel") or {}
    term = cancel.get("seconds_to_terminal_event")
    lat_name = f"Cancel during {kind}: terminal event latency"
    if isinstance(term, (int, float)):
        rows.append(Criterion(
            lat_name, bar_text, f"{round(term * 1000)} ms "
            f"(cancel_latency_ms={r.data.get('cancel_latency_ms')})",
            "GREEN" if bar_s is not None and term <= bar_s else "RED",
            r.filename, "Socket-stamped on the receipt"))
    else:
        rows.append(Criterion(lat_name, bar_text, None, "NO RECEIPT",
                              r.filename,
                              "The receipt names no seconds_to_terminal_event"))
    # Memory: the idle receipt whose inner leg names this cancel stage.
    leg_tokens = {"native denoise": ("ltx", "step2"),
                  "legacy denoise": ("unc", "step2"),
                  "VAE decode": ("decode",),
                  "cold load": ("cold",),
                  "mux": ("mux|export",)}      # Z-486 F: a token may name alternatives, `a|b`
    tokens = leg_tokens.get(kind, ())
    # Z-486 audit: the idle receipt of THIS cancel is the first matching one written at or after it. Taking the first matching receipt on disk
    # read W4's 08:46 idle for a W6 cancel (and would never show a W6 idle that read RED).
    idle = next((i for i in sorted(idles, key=lambda x: x.timestamp)
                 if i.timestamp >= r.timestamp
                 and all(any(a in str(i.data.get("leg") or "") for a in t.split("|")) for t in tokens)
                 and tokens), None)
    mem_name = f"After the {kind} cancel: memory back at idle within 15 s"
    if idle is None:
        rows.append(Criterion(mem_name,
                              f"delta at most {IDLE_BAR_MB:.0f} MB",
                              None, "NO RECEIPT", r.filename,
                              "No cancel-idle receipt for this leg"))
    else:
        delta = idle.data.get("delta_mb")
        rows.append(Criterion(
            mem_name, f"delta at most {IDLE_BAR_MB:.0f} MB",
            f"idle_before={idle.data.get('idle_before_mb')}, "
            f"idle_15s_after={idle.data.get('idle_15s_after_cancel_mb')}, "
            f"delta_mb={delta}",
            "GREEN" if isinstance(delta, (int, float)) and delta <= IDLE_BAR_MB
            else "RED",
            idle.filename, "Read from the leg's idle receipt"))
    # Recovery: the next job on the same gateway is the recovery test (Z-595: if that first
    # follow-up started inside the window and ended job_failed, the row reads RED; a later
    # completed job from another leg does not rescue it; absent or late stays NO RECEIPT).
    follow_any = _first_follow(gens, r.timestamp, r.data.get("base"))
    rec_name = f"After the {kind} cancel: the next job completes"
    if follow_any is None:
        rows.append(Criterion(rec_name, "a job_completed receipt after it",
                              None, "NO RECEIPT", r.filename,
                              "No job completes within 15 minutes after this cancel on its base (Z-486 C)"))
    elif follow_any.data.get("outcome") == "job_completed" and not follow_any.is_failed:
        rows.append(Criterion(rec_name, "a job_completed receipt after it",
                              f"{follow_any.filename} (outcome "
                              f"{follow_any.data.get('outcome')}, mode "
                              f"{follow_any.data.get('execution_mode')})",
                              "GREEN", follow_any.filename,
                              "Recovery proven by the follow-up job's receipt"))
    else:
        rows.append(Criterion(rec_name, "a job_completed receipt after it",
                              f"{follow_any.filename} (outcome "
                              f"{follow_any.data.get('outcome')}) started within "
                              f"{RECOVERY_WINDOW_S:.0f} s and did not complete",
                              "RED", follow_any.filename,
                              "A follow-up started inside the window and failed is a failed recovery (Z-595)"))
    return rows


def judge(ctx: GateContext) -> dict:
    w4 = ctx.w4_receipts()
    gens = [r for r in w4 if _is_generation(r)]
    cancels = [r for r in w4 if _is_cancel_gen(r)]
    idles = [r for r in w4 if _is_idle(r)]
    derived = [r for r in w4 if _is_derived_leg(r)]
    criteria: list[Criterion] = []

    native = [r for r in cancels if _stage(r) == "denoise"
              and "uncensored" not in _model_id(r)]
    legacy = [r for r in cancels if _stage(r) == "denoise"
              and "uncensored" in _model_id(r)]
    decode = [r for r in cancels if _stage(r) == "vae_decode"]
    coldload_gen = [r for r in cancels if _stage(r) == "cold_load"]
    mux = [r for r in cancels if _stage(r) == "mux"]

    if native:
        criteria += _rows_for_cancel(
            ctx, native[-1], "native denoise", NATIVE_TERMINAL_BAR_S,
            f"at most {NATIVE_TERMINAL_BAR_S * 1000:.0f} ms (plan G8)",
            gens, idles)
    else:
        for name in ("Cancel during native denoise: terminal event latency",
                     "After the native denoise cancel: memory back at idle within 15 s",
                     "After the native denoise cancel: the next job completes"):
            criteria.append(Criterion(name, "a W4 native cancel receipt",
                                      None, "NO RECEIPT", None,
                                      "No W4 cancel receipt on the native route"))

    if legacy:
        r = legacy[-1]
        step = _step_bound(r)
        bar = (step + LEGACY_STEP_SLACK_S) if step is not None else None
        bar_txt = ("one step plus 3 s" + (f" (step {step} s)" if step else ""))
        criteria += _rows_for_cancel(ctx, r, "legacy denoise", bar, bar_txt,
                                     gens, idles)
    else:
        for name in ("Cancel during legacy denoise: terminal event latency",
                     "After the legacy denoise cancel: memory back at idle within 15 s",
                     "After the legacy denoise cancel: the next job completes"):
            criteria.append(Criterion(name, "a W4 legacy cancel receipt",
                                      None, "NO RECEIPT", None,
                                      "No W4 cancel receipt on the legacy route"))

    if decode:
        criteria += _rows_for_cancel(
            ctx, decode[-1], "VAE decode", DECODE_TERMINAL_BAR_S,
            f"at most {DECODE_TERMINAL_BAR_S:.0f} s (Z-351 bound)",
            gens, idles)
    else:
        for name in ("Cancel during VAE decode: terminal event latency",
                     "After the VAE decode cancel: memory back at idle within 15 s",
                     "After the VAE decode cancel: the next job completes"):
            criteria.append(Criterion(name, "a W4 decode cancel receipt",
                                      None, "NO RECEIPT", None,
                                      "No W4 cancel receipt during VAE decode (Z-351 leg)"))

    # -- cold load: the newest cold-load leg receipt speaks -----------------
    leg_pool = sorted(derived + coldload_gen, key=lambda r: r.timestamp)
    cold = leg_pool[-1] if leg_pool else None
    if cold is None:
        for name in ("Cancel during cold load: terminal event latency",
                     "After the cold load cancel: memory back at idle within 15 s",
                     "After the cold load cancel: the next job completes"):
            criteria.append(Criterion(name, "a W4 cold-load cancel receipt",
                                      None, "NO RECEIPT", None,
                                      "No W4 cancel receipt during cold load (Z-350 leg)"))
    elif _is_derived_leg(cold):
        d = cold.data
        bound = d.get("bound_s")
        term = d.get("request_to_terminal_s")
        is_derived = d.get("derived") is True
        marker = "derived: true; " if is_derived else ""
        criteria.append(Criterion(
            "Cancel during cold load: terminal event latency",
            f"request to terminal at most {bound} s",
            f"{marker}request_to_terminal_s={term}, bound_s={bound}, "
            f"terminal_event={d.get('terminal_event')}",
            "GREEN" if isinstance(term, (int, float))
            and isinstance(bound, (int, float)) and term <= bound else "RED",
            cold.filename,
            "The leg receipt counts for this row (B19l(44))"))
        criteria.append(Criterion(
            "After the cold load cancel: memory back at idle within 15 s",
            f"delta at most {IDLE_BAR_MB:.0f} MB",
            f"{marker}idle_before={d.get('idle_before_mb')}, "
            f"after_15s={d.get('after_15s_mb')}, delta_mb={d.get('delta_mb')}",
            "GREEN" if isinstance(d.get("delta_mb"), (int, float))
            and d["delta_mb"] <= IDLE_BAR_MB else "RED",
            cold.filename, "Worker dedicated memory from the leg"))
        if is_derived:
            criteria.append(Criterion(
                "After the cold load cancel: the next job completes",
                "a job_completed receipt after it on the same gateway session",
                None, "NO RECEIPT", cold.filename,
                "The derived receipt's next-job row stays open until the "
                "redo puts a follow-up job right after it (B19l(44))"))
        else:
            follow = _first_follow(gens, cold.timestamp)
            done = follow is not None and follow.data.get("outcome") == "job_completed" \
                and not follow.is_failed
            criteria.append(Criterion(
                "After the cold load cancel: the next job completes",
                "a job_completed receipt after it on the same gateway session",
                f"{follow.filename} (outcome "
                f"{follow.data.get('outcome')})" if follow else None,
                "GREEN" if done else "RED" if follow else "NO RECEIPT",
                follow.filename if follow else cold.filename,
                "The redo leg's own follow-up job, completed after it" if done
                else "The redo leg's first follow-up started inside the window and did not complete (Z-595)"
                if follow else "No follow-up job after the redo leg"))
    else:
        criteria += _rows_for_cancel(
            ctx, cold, "cold load", COLDLOAD_TERMINAL_BAR_S,
            f"at most {COLDLOAD_TERMINAL_BAR_S:.0f} s (the cold-load leg's bound)",
            gens, idles)

    # -- the 721-frame mux cancel stays NOT RUN (Z-350) -------------------
    if mux:
        criteria += _rows_for_cancel(
            ctx, mux[-1], "mux", MUX_TERMINAL_BAR_S,
            f"at most {MUX_TERMINAL_BAR_S:.0f} s", gens, idles)
    else:
        criteria.append(Criterion(
            "Cancel during mux (721 frames): terminal event latency",
            "a W4 mux cancel receipt", None, "NO RECEIPT", None,
            "NOT RUN: the 721-frame mux cancel stays unrun this window (Z-350)"))

    # Z-504 (4): the rows and the verdict string name the window that fed them, read off the receipts
    # the criteria actually cite (all W4 receipts of the pack as the fallback).
    fed = {c.receipt for c in criteria if c.receipt}
    win = window_of([r for r in ctx.receipts if r.filename in fed]) or window_of(ctx.w4_receipts())
    for c in criteria:
        c.tag = win
    verdict = compute_gate_verdict(criteria)
    reds = [c.name for c in criteria if c.verdict == "RED"]
    missing = [c.name for c in criteria if c.verdict == "NO RECEIPT"]
    win_txt = f" (window {win})" if win else ""
    detail = f"G8 {verdict}{win_txt}: " + (
        "every cancel read inside its bound from W4 receipts"
        if verdict == "GREEN"
        else f"outside bound: {reds}" if reds else f"missing: {missing}")
    primary = None
    for c in criteria:
        if c.receipt:
            primary = c.receipt
    return GateResult(GATE, NAME, PRIORITY, verdict,
                      [c.to_dict() for c in criteria], detail, primary).to_dict()


# ---------------------------------------------------------------------------
# Fixtures (B18 five, plus the derived cold-load mutant)
# ---------------------------------------------------------------------------
FREEZE_STAMP = "2026-11-03T07:15:00Z"
BASE = "http://127.0.0.1:31100"


def _cancel(filename, created, model, stage, term_s, idle_leg, delta=0.0,
            follow=True, frames=17, follow_created="2026-11-03T08:59:00Z"):
    items = [{
        "filename": filename, "created": created,
        "receipt": "zethus.generation-proof/v1", "outcome": "job_cancelled",
        "job_id": "job_cancel", "base": BASE,
        "cancel": {"requested": stage, "seconds_to_terminal_event": term_s},
        "cancel_latency_ms": round(term_s * 1000),
        "request": {"model_id": model, "frames": frames},
        "timing": {"denoise_step_times_s": [1.0, 1.0]},
    }]
    if idle_leg:
        items.append({
            "filename": filename.replace(".json", "_idle.json"),
            "created": created, "receipt": "zethus.cancel-idle/1",
            "leg": idle_leg, "idle_before_mb": 195.8,
            "idle_15s_after_cancel_mb": 195.8 + delta, "delta_mb": delta})
    if follow:
        items.append({
            "filename": filename.replace(".json", "_follow.json"),
            "created": follow_created,
            "receipt": "zethus.generation-proof/v1",
            "outcome": "job_completed", "execution_mode": "hybrid",
            "job_id": "job_follow"})
    return items


def _derived(term=1.472, delta=0.0):
    return [{
        "filename": "20261103-085132_w4_cancel_cold_load_leg.json",
        "created": "2026-11-03T08:51:32Z", "receipt": "zethus.cancel-leg/1",
        "leg": "cold_load", "request_to_terminal_s": term, "bound_s": 5,
        "terminal_event": "job_cancelled", "idle_before_mb": 195.8,
        "after_15s_mb": 195.8 + delta, "delta_mb": delta, "derived": True}]


LTX = "ltx-2.5-22b-distilled_diffusion_model_int8_convrot"
UNC = "ltx25_uncensored_v1.1-Q6_K"

GREEN_SET = (
    _cancel("20261103-084605_w4_cancel_ltx_step2_pass.json",
            "2026-11-03T08:46:05Z", LTX, "denoise:2", 0.067, "cancel_ltx_step2")
    + _cancel("20261103-085008_w4_cancel_unc_step2_pass.json",
              "2026-11-03T08:50:08Z", UNC, "denoise:2", 0.089, "cancel_unc_step2")
    + _cancel("20261103-085121_w4_cancel_decode_121_pass.json",
              "2026-11-03T08:51:21Z", LTX, "vae_decode:0", 0.042,
              "cancel_decode_121", frames=121)
    + _derived()
    + _cancel("20261103-090000_w4_cancel_mux_721.json",
              "2026-11-03T09:00:00Z", LTX, "mux:0", 1.0, "cancel_mux_721",
              frames=721, follow_created="2026-11-03T09:02:00Z"))

FIXTURES: list[dict[str, Any]] = [
    {
        "name": "green_valid_w4",
        "since": FREEZE_STAMP,
        "receipts": [r for r in GREEN_SET if r["filename"] != "20261103-085132_w4_cancel_cold_load_leg.json"]
        + [{
            "filename": "20261103-084900_w4_cancel_cold_gen.json",
            "created": "2026-11-03T08:49:00Z",
            "receipt": "zethus.generation-proof/v1", "outcome": "job_cancelled",
            "job_id": "job_cold", "base": BASE,
            "cancel": {"requested": "cold_load:0",
                       "seconds_to_terminal_event": 1.2},
            "cancel_latency_ms": 1200,
            "request": {"model_id": LTX, "frames": 17},
            "timing": {"denoise_step_times_s": [1.0]},
        },
        {
            "filename": "20261103-084915_w4_cancel_cold_idle.json",
            "created": "2026-11-03T08:49:15Z",
            "receipt": "zethus.cancel-idle/1", "leg": "cancel_cold_load",
            "idle_before_mb": 195.8, "idle_15s_after_cancel_mb": 195.8,
            "delta_mb": 0.0,
        }],
        "expected_verdict": "GREEN",
        "description": "Step-2 native 67 ms, legacy 89 ms, decode 42 ms, cold-load generation receipt, mux present; every idle delta 0.0 and a follow-up completes",
    },
    {
        "name": "red_native_terminal_300ms",
        "since": FREEZE_STAMP,
        "receipts": _cancel("x1.json", "2026-11-03T08:46:05Z", LTX,
                            "denoise:2", 0.300, "cancel_ltx_step2")
        + _cancel("x2.json", "2026-11-03T08:50:08Z", UNC,
                  "denoise:2", 0.089, "cancel_unc_step2")
        + _derived(),
        "expected_verdict": "RED",
        "description": "The native cancel reached its terminal event in 300 ms, over the 250 ms bar",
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
        "receipts": _cancel("20261103-045600_w2_cancel_ltx_step2_pass.json",
                            "2026-11-03T04:56:00Z", LTX, "denoise:2", 0.074,
                            "cancel_ltx_step2"),
        "expected_verdict": "NO RECEIPT",
        "description": "Passing fields, all written before the freeze",
    },
    {
        "name": "fail_receipt_with_passing_name",
        "since": FREEZE_STAMP,
        "receipts": _cancel("20261103-084605_w4_cancel_ltx_step2_pass.json",
                            "2026-11-03T08:46:05Z", LTX, "denoise:2", 0.067,
                            "cancel_ltx_step2", delta=0.0)
        + _cancel("20261103-085008_w4_cancel_unc_step2_pass.json",
                  "2026-11-03T08:50:08Z", UNC, "denoise:2", 4.5,
                  "cancel_unc_step2"),
        "expected_verdict": "RED",
        "description": "A receipt named _pass whose legacy cancel took 4.5 s against a 1.0 s step: over one step plus 3 s, RED whatever the name says",
    },
    {
        "name": "red_idle_delta_400",
        "since": FREEZE_STAMP,
        "receipts": _cancel("y1.json", "2026-11-03T08:46:05Z", LTX,
                            "denoise:2", 0.067, "cancel_ltx_step2", delta=400.0)
        + _cancel("y2.json", "2026-11-03T08:50:08Z", UNC,
                  "denoise:2", 0.089, "cancel_unc_step2"),
        "expected_verdict": "RED",
        "description": "Dedicated memory stayed 400 MB over idle 15 s after the native cancel",
    },
    {
        "name": "no_receipt_derived_cold_next_job_open",
        "since": FREEZE_STAMP,
        "receipts": [r for r in GREEN_SET
                     if "mux" not in r["filename"]],
        "expected_verdict": "NO RECEIPT",
        "description": "The real W4 shape: the derived cold-load receipt counts for latency and memory, its next-job row stays NO RECEIPT, and the mux cancel is absent (NOT RUN)",
    },
    {
        "name": "green_redo_cold_leg_with_followup",
        "since": FREEZE_STAMP,
        "receipts": [r for r in GREEN_SET
                     if r["filename"] != "20261103-085132_w4_cancel_cold_load_leg.json"]
        + [{
            "filename": "20261103-093905_w4_cancel_cold_load_leg.json",
            "created": "2026-11-03T09:39:05Z", "receipt": "zethus.cancel-leg/1",
            "leg": "cold_load", "request_to_terminal_s": 1.438, "bound_s": 5,
            "terminal_event": "job_cancelled", "idle_before_mb": 195.8,
            "after_15s_mb": 195.8, "delta_mb": 0.0,
        }, {
            "filename": "20261103-093939_w4_cancel_cold_followup_pass.json",
            "created": "2026-11-03T09:39:39Z",
            "receipt": "zethus.generation-proof/v1",
            "outcome": "job_completed", "execution_mode": "hybrid",
            "job_id": "job_redo_follow",
        }],
        "expected_verdict": "GREEN",
        "description": "The 09:39 redo shape: a measured (not derived) cold-load leg supersedes the derived one and its follow-up completes",
    },
]

# Z-486 C: a job that finishes 40 minutes after the cancel is no recovery proof.
def _late_followup():
    import copy
    base = next(f for f in FIXTURES if f["name"] == "green_redo_cold_leg_with_followup")
    f = copy.deepcopy(base)
    for r in f["receipts"]:
        if r["filename"] == "20261103-093939_w4_cancel_cold_followup_pass.json":
            r["created"] = "2026-11-03T10:19:39Z"
    f["name"] = "no_receipt_next_job_forty_minutes_after_the_cancel"
    f["expected_verdict"] = "NO RECEIPT"
    f["description"] = "The cold-load cancel's only later completed job is stamped 40 minutes after it: outside the 15-minute window, so its next-job row has no receipt"
    return f


FIXTURES.append(_late_followup())


# Z-486 F: the Z-480 export cancel, in the shape of the real receipt (cancel.requested "export:0", a `trigger` block, request.frames 721, 0.212 s to the
# terminal event), its idle receipt and a follow-up job, under a counted (not d1_) name. The mux row must read it, GREEN.
def _export_cancel_world():
    base = next(f for f in FIXTURES if f["name"] == "green_valid_w4")
    rs = [r for r in base["receipts"] if "mux" not in r["filename"]]
    rs += _cancel("20261103-180730_w4_z480_export_cancel_721_pass.json", "2026-11-03T18:07:30Z", LTX, "export:0", 0.212, "z480_export_cancel_721",
                  frames=721, follow_created="2026-11-03T18:09:00Z")
    rs[-3]["cancel"]["trigger"] = {"status": "export", "step": 11, "total_steps": 11, "phase": "export"}
    return rs


FIXTURES.append({
    "name": "green_the_core_export_cancel_is_the_mux_row",
    "since": FREEZE_STAMP,
    "receipts": _export_cancel_world(),
    "expected_verdict": "GREEN",
    "expected_text": ["Cancel during mux: terminal event latency", "After the mux cancel: memory back at idle within 15 s"],
    "description": "Z-486 F: cancel.requested 'export:0' at 721 frames, 0.212 s to the terminal event, an idle receipt named z480_export_cancel_721: the mux rows read it (NO RECEIPT before the map)",
})


# Z-486 audit: the four W6 cancel legs under the leg ids Temp/gpu_manifests/proof_w6.proposed.json names (judge_rows, G8), each with the runner's own
# `--cancel-at` string (denoise:2, denoise:2, export:0, cold_load:0). The idle receipts are written by hand under those ids, so the idle tokens
# (`ltx`+`step2`, `unc`+`step2`, `mux|export`, `cold`) must find them; one idle row each, and the follow-up job inside the window.
def _w6_world():
    def at(h, m, sec=0):
        return f"2026-11-03T{h:02d}:{m:02d}:{sec:02d}Z"
    rs = []
    rs += _cancel("20261103-200000_w4_w6_cancel_ltx_step2_pass.json", at(20, 0), LTX, "denoise:2", 0.067, "w6_cancel_ltx_step2",
                  follow_created=at(20, 1))
    rs += _cancel("20261103-200300_w4_w6_cancel_unc_step2_pass.json", at(20, 3), UNC, "denoise:2", 0.089, "w6_cancel_unc_step2",
                  follow_created=at(20, 4))
    rs += _cancel("20261103-200600_w4_w6_cancel_decode_121_pass.json", at(20, 6), LTX, "vae_decode:0", 0.042, "cancel_decode_121",
                  frames=121, follow_created=at(20, 7))
    rs += _cancel("20261103-200900_w4_w6_cancel_mux_export_721_pass.json", at(20, 9), LTX, "export:0", 0.212, "w6_cancel_mux_export_721",
                  frames=721, follow_created=at(20, 11))
    rs += _cancel("20261103-201300_w4_w6_z351b_cold_load_pass.json", at(20, 13), LTX, "cold_load:0", 0.137, "w6_z351b_cold_load",
                  follow_created=at(20, 14))
    return rs


FIXTURES.append({
    "name": "green_the_w6_leg_ids_find_their_idle_rows",
    "since": FREEZE_STAMP,
    "receipts": _w6_world(),
    "expected_verdict": "GREEN",
    "expected_text": ["After the native denoise cancel: memory back at idle within 15 s",
                      "After the legacy denoise cancel: memory back at idle within 15 s",
                      "After the mux cancel: memory back at idle within 15 s",
                      "After the cold load cancel: memory back at idle within 15 s"],
    "description": "Z-486 audit: idle receipts under the W6 manifest's leg ids (w6_cancel_ltx_step2, w6_cancel_unc_step2, w6_cancel_mux_export_721, w6_z351b_cold_load) are found by their rows",
})


# Z-486 audit: a W6 native cancel whose idle receipt reads 450 MB over, beside W4's older idle receipt of the same leg shape (delta 0.0): the W6 one speaks.
FIXTURES.append({
    "name": "red_the_cancels_own_idle_receipt_not_an_older_windows",
    "since": FREEZE_STAMP,
    "receipts": GREEN_SET + _cancel("20261103-200000_w4_w6_cancel_ltx_step2_pass.json", "2026-11-03T20:00:00Z", LTX, "denoise:2", 0.067,
                                    "w6_cancel_ltx_step2", delta=450.0, follow_created="2026-11-03T20:01:00Z"),
    "expected_verdict": "RED",
    "expected_text": ["delta_mb=450.0"],
    "description": "Z-486 audit: the W6 native cancel's own idle receipt (450 MB over) is read, not W4's older 08:46 idle receipt for the same leg shape",
})


# Z-504 (4): the verdict string and the criterion rows name the window that fed them.
def _window_named():
    base = next(f for f in FIXTURES if f["name"] == "green_valid_w4")
    f = copy.deepcopy(base)
    f["name"] = "green_window_named_in_the_verdict_string"
    f["expected_text"] = ["window W4", '"tag": "W4"']
    f["description"] = "Z-504 (4): the gate's verdict string and its rows name the window that fed them (W4 here); the landed string says only 'from W4 receipts' (row tags: msg-359 (b), kills m14_rows_untagged_g8)"
    return f


FIXTURES.append(_window_named())


# msg-359 (f): no receipt the criteria cite carries a window; the pack's W4 set still names it.
def _fallback_window():
    base = next(f for f in FIXTURES if f["name"] == "green_valid_w4")
    f = copy.deepcopy(base)
    f["name"] = "green_window_named_from_the_w4_set_when_no_cited_receipt_carries_one"
    for r in f["receipts"]:
        r["filename"] = r["filename"].replace("_w4_", "_zz_")
    f["receipts"].append({
        "filename": "20261103-093000_w4_extra_follow.json",
        "created": "2026-11-03T09:30:00Z",
        "receipt": "zethus.generation-proof/v1", "outcome": "job_completed",
        "execution_mode": "hybrid", "job_id": "job_extra", "base": BASE})
    f["expected_text"] = ["window W4", '"tag": "W4"']
    f["description"] = "msg-359 (f): every cited receipt is windowless (_zz_ names); one uncited W4 receipt in the pack still names the window in the verdict and on the rows (kills m16_g8_no_fallback)"
    return f


FIXTURES.append(_fallback_window())


# Z-595 (Argon msg-396 item 4): a follow-up that started inside the 900 s window and ended
# job_failed is a failed recovery and reads RED on the next-job row; absent or late stays
# NO RECEIPT; a null delta_mb (a silent gateway at the 15 s read) stays RED.
def _failed_follow_world():
    import copy
    rs = copy.deepcopy(GREEN_SET)
    for r in rs:
        if r["filename"].endswith("_follow.json"):
            r["outcome"] = "job_failed"
            r["verdict"] = "FAIL"
            break
    return rs


FIXTURES.append({
    "name": "red_next_job_failed_inside_window",
    "since": FREEZE_STAMP,
    "receipts": _failed_follow_world(),
    "expected_verdict": "RED",
    "expected_text": ["After the native denoise cancel: the next job completes"],
    "description": "Z-595 mutant of green_valid_w4: the first follow-up's outcome flipped to job_failed; the next-job row reads RED, not NO RECEIPT",
})


def _late_failed_world():
    rs = _cancel("20261103-084605_w4_cancel_ltx_step2_pass.json", "2026-11-03T08:46:05Z", LTX, "denoise:2", 0.067, "cancel_ltx_step2",
                 follow_created="2026-11-03T09:26:05Z")
    for r in rs:
        if r["filename"].endswith("_follow.json"):
            r["outcome"] = "job_failed"
    return rs


FIXTURES.append({
    "name": "no_receipt_next_job_failed_after_window",
    "since": FREEZE_STAMP,
    "receipts": _late_failed_world(),
    "expected_verdict": "NO RECEIPT",
    "description": "Z-595: the only follow-up started 40 minutes after the cancel and failed; absent-or-late stays NO RECEIPT",
})


def _null_delta_world():
    rs = _cancel("20261103-084605_w4_cancel_ltx_step2_pass.json", "2026-11-03T08:46:05Z", LTX, "denoise:2", 0.067, "cancel_ltx_step2")
    for r in rs:
        if r.get("receipt") == "zethus.cancel-idle/1":
            r.pop("delta_mb", None)
    return rs


FIXTURES.append({
    "name": "red_idle_delta_null",
    "since": FREEZE_STAMP,
    "receipts": _null_delta_world(),
    "expected_verdict": "RED",
    "expected_text": ["After the native denoise cancel: memory back at idle within 15 s"],
    "description": "Z-595: a cancel-idle receipt whose delta_mb is null (a silent gateway at the 15 s read) stays RED, never NO RECEIPT (Argon msg-396 item 3 ruling)",
})

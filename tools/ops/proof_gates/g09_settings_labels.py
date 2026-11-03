"""Z-423 (Plan B18): G9 Settings and labels judge (OpenCode, Agent-Lead-QA).

Reads fields from W4 receipts only (ctx.w4_receipts()); never matches file
names. Receipt shapes read (all observed on disk in W2/W3 receipts):

  - the attention page probe (data["gate"] == "G9"): `selected.family_kind`
    and its own `checks` list (each entry's `ok` flag). Per Argon's steer
    (07:23) the page side of this judge takes its verdict from the probe's
    own per-check results: it counts them, it does not interpret their
    names and it does not special-case any check.
  - a generation proof receipt (schema "zethus.generation-proof/v1"):
    `request` (what was asked, overrides included) and `result`
    (what actually ran: `memory_profile`, `features`, `kernels`).

Criteria are the plan's G9 text (Z-389, Z-390): overrides take effect at
the next job and the receipt shows the effective values; on an LTX model
the Studio never labels the automatic pick Veda; a Veda or sparse pick
shows the refusal note; the receipt says what actually ran. No number is
printed that code did not read.
"""

from __future__ import annotations

from typing import Any

from .context import Criterion, GateContext, GateResult, compute_gate_verdict

GATE = "G9"
NAME = "Settings and labels"
PRIORITY = "P1"


def _is_page_receipt(r) -> bool:
    return r.data.get("gate") == "G9" and isinstance(r.data.get("chips_after"), list)


def _is_generation_receipt(r) -> bool:
    return r.schema == "zethus.generation-proof/v1" or isinstance(r.data.get("event_counts"), dict)


def _checks_score(r) -> tuple[int, int] | None:
    """(ok, total) counted from the receipt's own checks list, or None."""
    checks = r.data.get("checks")
    if not isinstance(checks, list) or not checks:
        return None
    ok = sum(1 for c in checks if isinstance(c, dict) and c.get("ok") is True)
    return ok, len(checks)


def _requested(req: dict, *keys):
    for key in keys:
        if isinstance(req.get(key), (int, float, str)) and req.get(key) not in (None, ""):
            return req[key]
    return None


def judge(ctx: GateContext) -> dict:
    w4 = ctx.w4_receipts()
    criteria: list[Criterion] = []

    page = [r for r in w4 if _is_page_receipt(r)]
    gens = [r for r in w4 if _is_generation_receipt(r)]
    ltx = [r for r in page if (r.data.get("selected") or {}).get("family_kind") == "ltx"]
    h3 = [r for r in page if (r.data.get("selected") or {}).get("family_kind") not in (None, "ltx")]

    # -- 1+2: the page side takes its verdict from the probe's own checks -
    for group, group_name in ((ltx, "LTX"), (h3, "Veda-declaring")):
        crit_name = f"Attention page probe on an {group_name} family: its own checks all pass"
        bar = "every entry in the receipt's checks list reads ok"
        if not group:
            criteria.append(Criterion(
                crit_name, bar, None, "NO RECEIPT", None,
                f"No W4 attention page receipt on a {group_name} family at or after the freeze"))
            continue
        r = group[-1]
        score = _checks_score(r)
        if score is None:
            criteria.append(Criterion(
                crit_name, bar, None, "NO RECEIPT", r.filename,
                "The receipt carries no checks list to take a verdict from"))
            continue
        ok, total = score
        criteria.append(Criterion(
            crit_name, bar,
            f"{ok} of {total} checks ok",
            "GREEN" if ok == total else "RED",
            r.filename,
            "Verdict taken from the probe's own per-check results, none special-cased"))

    # -- 4: memory-profile override effective, receipt shows it -----------
    prof = None
    for r in gens:
        req = r.data.get("request") or {}
        want = _requested(req, "memory_profile", "profile_override", "memory_profile_override")
        got = (r.data.get("result") or {}).get("memory_profile")
        if want is not None:
            prof = (r, want, got)
    if prof is None:
        criteria.append(Criterion(
            "Memory-profile override takes effect at the next job",
            "result.memory_profile == the requested override",
            None, "NO RECEIPT", None,
            "No W4 generation receipt carries a requested profile override"))
    else:
        r, want, got = prof
        verdict = "RED" if r.is_failed else ("GREEN" if got == want else "RED")
        criteria.append(Criterion(
            "Memory-profile override takes effect at the next job",
            "result.memory_profile == the requested override",
            f"requested={want}, result.memory_profile={got}",
            verdict, r.filename,
            "The receipt shows the effective profile, not the default"))

    # -- 5: attention override effective, receipt says what ran -----------
    att = None
    for r in gens:
        req = r.data.get("request") or {}
        want = _requested(req, "attention", "attention_backend", "attention_override")
        if want is not None:
            att = (r, want)
    if att is None:
        criteria.append(Criterion(
            "Attention override takes effect and the receipt says what ran",
            "result names the effective attention backend, equal to the request",
            None, "NO RECEIPT", None,
            "No W4 generation receipt carries a requested attention override"))
    else:
        r, want = att
        res = r.data.get("result") or {}
        got = res.get("attention") or res.get("attention_backend") or res.get("effective_attention")
        if got is None:
            feats = res.get("features") or {}
            if isinstance(feats, dict):
                got = feats.get("attention") or feats.get("attention_backend")
        if got is None:
            criteria.append(Criterion(
                "Attention override takes effect and the receipt says what ran",
                "result names the effective attention backend, equal to the request",
                f"requested={want}, result names no attention field",
                "NO RECEIPT", r.filename,
                "The receipt does not say what actually ran"))
        else:
            verdict = "RED" if r.is_failed else ("GREEN" if str(got) == str(want) else "RED")
            criteria.append(Criterion(
                "Attention override takes effect and the receipt says what ran",
                "result names the effective attention backend, equal to the request",
                f"requested={want}, effective={got}",
                verdict, r.filename, "What ran is what was picked, and the receipt says so"))

    verdict = compute_gate_verdict(criteria)
    reds = [c.name for c in criteria if c.verdict == "RED"]
    missing = [c.name for c in criteria if c.verdict == "NO RECEIPT"]
    detail = f"G9 {verdict}: " + (
        "every criterion read inside its bar from W4 receipts" if verdict == "GREEN"
        else f"outside bar: {reds}" if reds else f"missing: {missing}")
    primary = None
    for c in criteria:
        if c.receipt:
            primary = c.receipt
    return GateResult(GATE, NAME, PRIORITY, verdict,
                      [c.to_dict() for c in criteria], detail, primary).to_dict()


# ---------------------------------------------------------------------------
# Fixtures (B18: GREEN; one field flipped to RED; W4 receipt absent; a
# receipt older than the freeze; a FAIL receipt with a passing name)
# ---------------------------------------------------------------------------
FREEZE_STAMP = "2026-11-03T07:15:00Z"


def _page(filename, created, family_kind, auto_label, refusal, checks_ok=13, checks_total=13):
    return {
        "filename": filename,
        "created": created,
        "gate": "G9",
        "probe": "tools/ops/probe_attention_page.mjs",
        "selected": {"model_id": "fixture", "family_kind": family_kind},
        "chips_after": [
            {"label": auto_label, "checked": True, "disabled": False},
            {"label": "Veda (Sparse)", "checked": False, "disabled": False},
        ],
        "refusal_under_veda": refusal,
        "checks": [{"name": f"check {i + 1}", "ok": i < checks_ok}
                   for i in range(checks_total)],
    }


def _gen(filename="20261103-081000_w4_g9_override.json",
         created="2026-11-03T08:10:00Z", outcome="job_completed",
         want_profile=2, got_profile=2, want_att="sage", got_att="sage"):
    return {
        "filename": filename,
        "created": created,
        "receipt": "zethus.generation-proof/v1",
        "outcome": outcome,
        "event_counts": {"job_completed": 1},
        "request": {"model_id": "fixture", "memory_profile": want_profile,
                    "attention": want_att},
        "result": {"memory_profile": got_profile, "attention": got_att},
        "vram": {"peak_shared_spill_mb": 0.0},
    }


LTX = _page("20261103-080000_w4_g9_attention_ltx.json", "2026-11-03T08:00:00Z",
            "ltx", "Auto (SDPA here)", "Veda is not available on LTX; SDPA ran instead")
H3 = _page("20261103-080100_w4_g9_attention_h3.json", "2026-11-03T08:01:00Z",
           "h3", "Auto (Veda here)", None)

FIXTURES: list[dict[str, Any]] = [
    {
        "name": "green_valid_w4",
        "since": FREEZE_STAMP,
        "receipts": [LTX, H3, _gen()],
        "expected_verdict": "GREEN",
        "description": "Labels truthful, refusal note only on LTX, both overrides effective",
    },
    {
        "name": "red_field_flipped",
        "since": FREEZE_STAMP,
        "receipts": [_page("20261103-080000_w4_g9_attention_ltx.json", "2026-11-03T08:00:00Z",
                           "ltx", "Auto (SDPA here)", None, checks_ok=11, checks_total=13),
                     H3, _gen()],
        "expected_verdict": "RED",
        "description": "The LTX page probe's own checks read 11 of 13 (the W3 page-phase shape)",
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
        "receipts": [_page("20261103-065238_g9_attention_page.json", "2026-11-03T06:52:38Z",
                           "ltx", "Auto (SDPA here)", "Veda is not available on LTX"),
                     _page("20261103-065335_g9_attention_page.json", "2026-11-03T06:53:35Z",
                           "h3", "Auto (Veda here)", None),
                     _gen(filename="20261103-035000_w2_g9_override.json",
                          created="2026-11-03T03:50:00Z")],
        "expected_verdict": "NO RECEIPT",
        "description": "Passing fields, all written before the freeze",
    },
    {
        "name": "fail_receipt_with_passing_name",
        "since": FREEZE_STAMP,
        "receipts": [LTX, H3, _gen(filename="20261103-081000_w4_g9_override_pass.json",
                                    outcome="job_failed")],
        "expected_verdict": "RED",
        "description": "The override job failed under a passing name; it never supports GREEN",
    },
]

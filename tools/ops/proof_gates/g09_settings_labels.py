"""Z-423 (Plan B18): G9 Settings and labels judge (OpenCode, Agent-Lead-QA).

Reads fields from W4 receipts only (ctx.w4_receipts()); never matches file
names. Revised on Argon's teeth read (07:52) against the real receipts:

  - The override is a settings PUT, so the generation receipt's `request`
    never carries it. The tie is Cursor's settings-put receipt
    (schema "zethus.settings-put/1": {created, put, http_status,
    followed_by_job_id}): the judge finds the generation receipt whose
    `job_id` equals `followed_by_job_id` and compares what ran
    (`result.memory_profile`; `result.attention_resolved`, the key the
    hybrid receipts carry) with what the PUT asked. A legacy receipt
    carries no `attention_resolved`: NO RECEIPT naming Z-426.
  - The page side takes its verdict from the attention probe's own
    `checks` list (counted, no name interpreted, none special-cased),
    with a floor: fewer than 10 checks reads NO RECEIPT 'probe
    incomplete' (the real probe writes 13).

A PUT whose job receipt is missing reads NO RECEIPT; a PUT whose job
failed never supports GREEN. No number is printed that code did not read.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .context import Criterion, GateContext, GateResult, compute_gate_verdict

GATE = "G9"
NAME = "Settings and labels"
PRIORITY = "P1"

MIN_CHECKS = 10

# Z-503: the floor is per family kind. The LTX page probe writes 13 checks; the H3 page probe writes 13 minus the five LTX-only checks plus one
# H3-only check ("an H3 family that declares Veda shows no note") = 9, on every H3 page receipt ever written (065335, 090544, 231451). One floor of
# 10 set from the LTX count made the H3 row read NO RECEIPT on every real receipt. A kind not named here keeps the LTX floor.
MIN_CHECKS_BY_KIND = {"ltx": 10, "h3": 9}
_MUTANT_PAGE_FLOOR = None        # the Z-503 mutant sets one floor for every kind


def _page_floor(kind) -> int:
    if _MUTANT_PAGE_FLOOR is not None:
        return _MUTANT_PAGE_FLOOR
    return MIN_CHECKS_BY_KIND.get(kind, MIN_CHECKS)


def _is_page_receipt(r) -> bool:
    return r.data.get("gate") == "G9" and isinstance(r.data.get("checks"), list)


def _is_generation_receipt(r) -> bool:
    return r.schema == "zethus.generation-proof/v1" or isinstance(r.data.get("event_counts"), dict)


def _is_settings_put(r) -> bool:
    return "settings-put" in (r.schema or "") or isinstance(r.data.get("put"), dict)


def _family_kind(r):
    """Z-486 audit: the real page probe (tools/ops/probe_attention_page.mjs, receipt 20261103-090523_g9_attention_page.json) writes `family_kind`
    at the top of the receipt and `selected` holds only model_id and family_label; the judge read `selected.family_kind` only, so both page
    rows read NO RECEIPT on every real receipt."""
    return r.data.get("family_kind") or (r.data.get("selected") or {}).get("family_kind")


def _checks_score(r) -> tuple[int, int] | None:
    checks = r.data.get("checks")
    if not isinstance(checks, list) or not checks:
        return None
    ok = sum(1 for c in checks if isinstance(c, dict) and c.get("ok") is True)
    return ok, len(checks)


def _core_memory_profile(data: dict) -> int | None:
    res = data.get("result") or {}
    for d in (data, res):
        for k in ("core_memory_profile", "core_profile"):
            v = d.get(k)
            if isinstance(v, int):
                return v
        v = d.get("core_reading")
        if isinstance(v, int):
            return v
        if isinstance(v, dict):
            if "memory_profile" in v and isinstance(v["memory_profile"], int):
                return v["memory_profile"]
            if "profile" in v and isinstance(v["profile"], int):
                return v["profile"]
    return None


_MUTANT_ANY_NATIVE_IS_GREEN = False
_MUTANT_ANY_MISMATCH_IS_REFUSAL = False

MANIFEST_DIR = Path(__file__).resolve().parents[3] / "native" / "manifests"


def _declared_attention_modes(family) -> list[str] | None:
    """The attention modes the family's native manifest declares (`attention_modes`), read from the tree now, or None.

    The family is the receipt's own `result.family`; the manifest is the one whose `family` equals it. A family with no manifest, or a manifest with
    no list, is None: the refusal rule below then does not apply and a mismatch stays RED."""
    if not family:
        return None
    try:
        for path in sorted(MANIFEST_DIR.glob("*.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("family") == family:
                modes = data.get("attention_modes")
                if isinstance(modes, list) and modes and all(isinstance(m, str) for m in modes):
                    return list(modes)
                return None
    except (OSError, ValueError):
        return None
    return None


def _expected_refusal(job, want, got) -> str | None:
    """Z-496 slice (owner decides after the W6 verdict): a PUT of a mode the family does not declare, followed by a job that ran the
    family's declared mode as `engine_bridge.attention_that_ran` computes it, is the refusal the product documents, not a mismatch.

    Returns the sentence naming what was read, or None when the rule does not apply (the row then judges the mismatch as before). All four
    must hold, each read from the receipt or the tree: the family has a declared list; the PUT value is not in it; the result's
    `attention_source` is "manifest" (the one source that names a declared fallback); and the mode that ran is that list's first entry
    (`pick if pick in declared else declared[0]`, with `pick` the PUT value, which is not declared)."""
    if _MUTANT_ANY_MISMATCH_IS_REFUSAL:
        return f"mutant: any mismatch read as a refusal ({want} -> {got})"
    res = job.data.get("result") or {}
    declared = _declared_attention_modes(res.get("family"))
    if not declared or want in declared or want == "auto":
        return None
    if res.get("attention_source") != "manifest" or got != declared[0]:
        return None
    return (f"{want} is not declared by {res.get('family')} (manifest attention_modes {declared}); "
            f"the job ran {got} from the manifest, as the product's refusal rule says")


def _override_criterion(w4, gens, put_key, result_key, name, missing_detail,
                        auto_resolves=False, route_aware=False, newest_per_model=False, refusal_ok=False):
    """One override criterion, tied PUT -> followed_by_job_id -> result.

    With auto_resolves, a PUT of "auto" is satisfied by any concrete
    mode the receipt names (Auto means the engine picks; the row asks
    that the receipt say what ran, so a resolved "auto" fails it).
    With route_aware (Z-436), legacy routes honor the PUT (matching is GREEN,
    differing is RED). Native and hybrid routes do not honor memory_profile:
    running 4 is listed and not counted; reporting the PUT value without
    core reading is uncounted; reporting a value the core cannot run (when
    core reading says 4) is RED. If only uncounted native legs exist after
    PUT, the criterion reads NO RECEIPT ("no leg on a route that honors the setting").
    With newest_per_model (Z-436 row (a), Argon msg-296 7b), only the newest PUT per
    model is read: an older PUT of the same field for the same model is superseded
    (an older tree's RED stops winning over the fixed tree's reading), a later model
    never hides another model's PUT, and a clearing PUT (0) is not an override and
    supersedes nothing.
    """
    bar = (f"result.{result_key} == the settings PUT's {put_key} on routes that honor it; native routes require core reading"
           if route_aware else f"result.{result_key} == the settings PUT's {put_key}")
    puts = sorted((r for r in w4 if _is_settings_put(r)
                   and isinstance((r.data.get("put") or {}).get(put_key),
                                  (int, float, str))),
                  key=lambda r: r.timestamp)
    by_id = {r.data.get("job_id"): r for r in gens}
    parts: list[str] = []
    if newest_per_model:
        keep: dict[Any, Any] = {}
        for r in puts:
            if r.data["put"][put_key] == 0:
                continue
            j = by_id.get(r.data.get("followed_by_job_id"))
            model = ((j.data.get("request") or {}).get("model_id") if j is not None else None) or ("unmatched", r.filename)
            if model in keep:
                parts.append(f"{keep[model].filename} superseded by the newer {r.filename} (same model)")
            keep[model] = r
        puts = sorted(keep.values(), key=lambda r: r.timestamp)
    if not puts:
        return Criterion(name, bar, None, "NO RECEIPT", None,
                         f"No W4 settings-put receipt carries a {put_key} PUT")
    worst = None  # None yet, then NO RECEIPT < GREEN < RED
    first_bad = None
    counted_pass = 0
    refusals = 0      # Z-496 slice: PUTs of a mode the family does not declare that ran the declared mode; listed, never counted as a pass

    for put_r in puts:
        want = put_r.data["put"][put_key]
        job_id = put_r.data.get("followed_by_job_id")
        job = by_id.get(job_id) if job_id is not None else None
        if job is None:
            parts.append(f"put {put_key}={want} -> followed_by_job_id="
                         f"{job_id!r} matches no W4 generation receipt")
            if worst is None:
                worst = "NO RECEIPT"
            continue
        if job.is_failed or job.data.get("outcome") not in (None, "job_completed"):
            parts.append(f"put {put_key}={want} -> job outcome="
                         f"{job.data.get('outcome')!r}")
            worst, first_bad = "RED", first_bad or job.filename
            continue
        got = (job.data.get("result") or {}).get(result_key)
        if got is None:
            parts.append(f"put {put_key}={want} -> result carries no "
                         f"{result_key}")
            if worst in (None, "GREEN"):
                worst = "NO RECEIPT"
            continue

        mode = str((job.data.get("result") or {}).get("execution_mode")
                   or job.data.get("execution_mode") or "legacy")
        comp = ((job.data.get("result") or {}).get("component_routes")
                or job.data.get("component_routes") or {})
        transformer_route = comp.get("transformer")
        is_native_or_hybrid = (mode in ("native", "hybrid") or transformer_route == "native")

        if route_aware and _MUTANT_ANY_NATIVE_IS_GREEN and is_native_or_hybrid:
            parts.append(f"put {put_key}={want} -> native route ({mode}) reports what ran: "
                         f"{result_key}={got}")
            counted_pass += 1
            if worst is None:
                worst = "GREEN"
            continue

        if route_aware and is_native_or_hybrid:
            core_prof = _core_memory_profile(job.data)
            if got != want:
                parts.append(f"put {put_key}={want} -> route does not honor the setting, ran {got}")
                # Listed, counted neither as pass nor as RED
            elif core_prof is None:
                parts.append(f"put {put_key}={want} -> native route ({mode}) reports {result_key}={got} without core reading")
                # Unverified, cannot count as pass; does not fail as RED
            elif core_prof != want:
                worst, first_bad = "RED", first_bad or job.filename
                parts.append(f"put {put_key}={want} -> native reports value the core cannot run (reported {got}, core reading {core_prof})")
            else:
                counted_pass += 1
                parts.append(f"put {put_key}={want} -> native route verified by core: {result_key}={got}")
                if worst is None:
                    worst = "GREEN"
        elif auto_resolves and want == "auto":
            ok = got != "auto"
            parts.append(f"put {put_key}={want} -> result.{result_key}={got}"
                         + ("" if ok else " (not what was set)"))
            if ok:
                counted_pass += 1
                if worst is None:
                    worst = "GREEN"
            else:
                worst, first_bad = "RED", first_bad or job.filename
        else:
            ok = got == want
            refusal = _expected_refusal(job, want, got) if (refusal_ok and not ok) else None
            if refusal:
                refusals += 1
                parts.append(f"put {put_key}={want} -> expected refusal: {refusal}")
                continue
            route_label = f"{mode} route honors setting: " if (ok and mode == "legacy") else ""
            parts.append(f"put {put_key}={want} -> {route_label}result.{result_key}={got}"
                         + ("" if ok else " (not what was set)"))
            if ok:
                counted_pass += 1
                if worst is None:
                    worst = "GREEN"
            else:
                worst, first_bad = "RED", first_bad or job.filename

    if worst != "RED":
        if counted_pass == 0:
            worst = "NO RECEIPT"
            if route_aware and not any("no leg on a route that honors the setting" in p for p in parts):
                parts.append("no leg on a route that honors the setting")

    note = ("Every PUT of this field was followed by the value that ran"
            if worst == "GREEN" else
            "The value that ran is not the value that was set (Z-436)"
            if worst == "RED" else
            ("no leg on a route that honors the setting" if route_aware and counted_pass == 0 else missing_detail))
    if refusals:
        note += (f"; {refusals} PUT(s) of a mode the family does not declare ran the manifest's mode and are listed as expected refusals, "
                 "never counted as a match")
    return Criterion(name, bar, "; ".join(parts), worst or "NO RECEIPT",
                     first_bad or puts[-1].filename, note)


def judge(ctx: GateContext) -> dict:
    w4 = ctx.w4_receipts()
    criteria: list[Criterion] = []

    page = [r for r in w4 if _is_page_receipt(r)]
    gens = [r for r in w4 if _is_generation_receipt(r)]
    ltx = [r for r in page if _family_kind(r) == "ltx"]
    h3 = [r for r in page if _family_kind(r) not in (None, "ltx")]

    # -- the page side: verdict from the probe's own checks, with a floor -
    for group, group_name in ((ltx, "LTX"), (h3, "Veda-declaring")):
        crit_name = f"Attention page probe on an {group_name} family: its own checks all pass"
        bar = "every entry in the receipt's checks list reads ok, at least {floor} checks written"
        if not group:
            criteria.append(Criterion(
                crit_name, bar.format(floor=_page_floor("ltx" if group_name == "LTX" else "h3")), None, "NO RECEIPT", None,
                f"No W4 attention page receipt on a {group_name} family at or after the freeze"))
            continue
        r = group[-1]
        bar = bar.format(floor=_page_floor(_family_kind(r)))
        floor = _page_floor(_family_kind(r))
        score = _checks_score(r)
        if score is None or score[1] < floor:
            criteria.append(Criterion(
                crit_name, bar,
                f"{score[1] if score else 0} checks written",
                "NO RECEIPT", r.filename, "probe incomplete"))
            continue
        ok, total = score
        criteria.append(Criterion(
            crit_name, bar, f"{ok} of {total} checks ok",
            "GREEN" if ok == total else "RED", r.filename,
            "Verdict taken from the probe's own per-check results, none special-cased"))

    # -- the overrides: tied through the settings PUT ---------------------
    criteria.append(_override_criterion(
        w4, gens, "memory_profile", "memory_profile",
        "Memory-profile override takes effect at the next job",
        "The result names no memory_profile",
        route_aware=True, newest_per_model=True))
    criteria.append(_override_criterion(
        w4, gens, "attention", "attention_resolved",
        "Attention override takes effect and the receipt says what ran",
        "No attention_resolved on the receipt (Z-426: the legacy route carries none)",
        auto_resolves=True, refusal_ok=True))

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
# Fixtures (B18 five, plus the settings-PUT tie cases of the 07:52 steer)
# ---------------------------------------------------------------------------
FREEZE_STAMP = "2026-11-03T07:15:00Z"


def _page(filename, created, family_kind, checks_ok=13, checks_total=13):
    return {
        "filename": filename,
        "created": created,
        "gate": "G9",
        "probe": "tools/ops/probe_attention_page.mjs",
        "selected": {"model_id": "fixture", "family_kind": family_kind},
        "chips_after": [{"label": "Auto", "checked": True, "disabled": False}],
        "checks": [{"name": f"check {i + 1}", "ok": i < checks_ok}
                   for i in range(checks_total)],
    }


def _put(filename, created, put, job_id, status=200):
    return {
        "filename": filename,
        "created": created,
        "schema": "zethus.settings-put/1",
        "put": put,
        "http_status": status,
        "followed_by_job_id": job_id,
    }


def _gen(filename, created, job_id, outcome="job_completed", profile=2, att="sage", mode="legacy",
         transformer=None, core_profile=None):
    if transformer is None:
        transformer = "native" if mode in ("native", "hybrid") else "legacy"
    comp = {"transformer": transformer}
    res = {
        "memory_profile": profile,
        "attention_resolved": att,
        "execution_mode": mode,
        "component_routes": comp,
    }
    if core_profile is not None:
        res["core_memory_profile"] = core_profile
    d = {
        "filename": filename,
        "created": created,
        "receipt": "zethus.generation-proof/v1",
        "job_id": job_id,
        "outcome": outcome,
        "event_counts": {"job_completed": 1},
        "request": {"model_id": "fixture"},
        "result": res,
        "execution_mode": mode,
        "component_routes": comp,
        "vram": {"peak_shared_spill_mb": 0.0},
    }
    if core_profile is not None:
        d["core_memory_profile"] = core_profile
    return d


LTX = _page("20261103-080000_w4_g9_attention_ltx.json", "2026-11-03T08:00:00Z", "ltx")
H3 = _page("20261103-080100_w4_g9_attention_h3.json", "2026-11-03T08:01:00Z", "h3")
PUT_P = _put("20261103-080200_w4_settings_put.json", "2026-11-03T08:02:00Z",
             {"memory_profile": 2}, "job_p1")
PUT_A = _put("20261103-080300_w4_settings_put.json", "2026-11-03T08:03:00Z",
             {"attention": "sage"}, "job_a1")
GEN_P = _gen("20261103-080400_w4_g9_override_still.json", "2026-11-03T08:04:00Z", "job_p1")
GEN_A = _gen("20261103-080500_w4_g9_override_att.json", "2026-11-03T08:05:00Z", "job_a1")

FIXTURES: list[dict[str, Any]] = [
    {
        "name": "green_valid_w4",
        "since": FREEZE_STAMP,
        "receipts": [LTX, H3, PUT_P, PUT_A, GEN_P, GEN_A],
        "expected_verdict": "GREEN",
        "description": "Page checks full and green; both PUTs tied to jobs that ran the asked values",
    },
    {
        "name": "red_field_flipped",
        "since": FREEZE_STAMP,
        "receipts": [LTX, H3, PUT_P, PUT_A,
                     _gen("20261103-080400_w4_g9_override_still.json", "2026-11-03T08:04:00Z",
                          "job_p1", profile=1),
                     GEN_A],
        "expected_verdict": "RED",
        "description": "The profile PUT asked 2 and the job ran profile 1",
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
        "receipts": [_page("20261103-065238_g9_attention_page.json", "2026-11-03T06:52:38Z", "ltx"),
                     _page("20261103-065335_g9_attention_page.json", "2026-11-03T06:53:35Z", "h3"),
                     _put("20261103-065400_w3_settings_put.json", "2026-11-03T06:54:00Z",
                          {"memory_profile": 2}, "job_p1"),
                     _gen("20261103-065500_w3_g9_override_still.json", "2026-11-03T06:55:00Z", "job_p1")],
        "expected_verdict": "NO RECEIPT",
        "description": "Passing fields, all written before the freeze",
    },
    {
        "name": "fail_receipt_with_passing_name",
        "since": FREEZE_STAMP,
        "receipts": [LTX, H3, PUT_P, PUT_A,
                     _gen("20261103-080400_w4_g9_override_still_pass.json", "2026-11-03T08:04:00Z",
                          "job_p1", outcome="job_failed"),
                     GEN_A],
        "expected_verdict": "RED",
        "description": "The job after the profile PUT failed under a passing name",
    },
    {
        "name": "no_receipt_wrong_job_id",
        "since": FREEZE_STAMP,
        "receipts": [LTX, H3, PUT_P, PUT_A,
                     _gen("20261103-080400_w4_g9_override_still.json", "2026-11-03T08:04:00Z",
                          "job_someone_else"),
                     GEN_A],
        "expected_verdict": "NO RECEIPT",
        "description": "The PUT's followed_by_job_id matches no generation receipt",
    },
    {
        "name": "no_receipt_probe_incomplete",
        "since": FREEZE_STAMP,
        "receipts": [_page("20261103-080000_w4_g9_attention_ltx.json", "2026-11-03T08:00:00Z",
                           "ltx", checks_ok=1, checks_total=1),
                     H3, PUT_P, PUT_A, GEN_P, GEN_A],
        "expected_verdict": "NO RECEIPT",
        "description": "A page probe that wrote one check cannot read GREEN",
    },
    {
        "name": "green_first_put_contradicted_second_agrees_the_newest_speaks",
        "since": FREEZE_STAMP,
        "receipts": [LTX, H3,
                     _put("20261103-080200_w4_settings_put.json", "2026-11-03T08:02:00Z",
                          {"memory_profile": 2}, "job_p0"),
                     PUT_P, PUT_A,
                     _gen("20261103-080230_w4_g9_profile2_ltx.json", "2026-11-03T08:02:30Z",
                          "job_p0", profile=4),
                     GEN_P, GEN_A],
        "expected_verdict": "GREEN",
        "expected_text": ["superseded by the newer"],
        "description": "Z-436's shape, reversed by Argon msg-296 7b: the first profile PUT's job ran the kind default 4 (the older tree), the newer PUT for the same model ran 2; the row reads the newest PUT and does not pool the worst of old and new (this fixture read RED while the row pooled)",
    },
    {
        "name": "green_put_auto_resolves",
        "since": FREEZE_STAMP,
        "receipts": [LTX, H3, PUT_P,
                     _put("20261103-080300_w4_settings_put.json", "2026-11-03T08:03:00Z",
                          {"attention": "auto"}, "job_a1"),
                     GEN_P,
                     _gen("20261103-080500_w4_g9_override_att.json", "2026-11-03T08:05:00Z",
                          "job_a1", att="flash")],
        "expected_verdict": "GREEN",
        "description": "The 09:01 real shape: the PUT set Auto and the receipt names flash, which is what ran",
    },
    {
        "name": "red_put_flash_resolves_sdpa",
        "since": FREEZE_STAMP,
        "receipts": [LTX, H3, PUT_P,
                     _put("20261103-080300_w4_settings_put.json", "2026-11-03T08:03:00Z",
                          {"attention": "flash"}, "job_a1"),
                     GEN_P,
                     _gen("20261103-080500_w4_g9_override_att.json", "2026-11-03T08:05:00Z",
                          "job_a1", att="sdpa")],
        "expected_verdict": "RED",
        "description": "A concrete mode was set and a different mode ran",
    },
    {
        "name": "red_put_auto_stays_auto",
        "since": FREEZE_STAMP,
        "receipts": [LTX, H3, PUT_P,
                     _put("20261103-080300_w4_settings_put.json", "2026-11-03T08:03:00Z",
                          {"attention": "auto"}, "job_a1"),
                     GEN_P,
                     _gen("20261103-080500_w4_g9_override_att.json", "2026-11-03T08:05:00Z",
                          "job_a1", att="auto")],
        "expected_verdict": "RED",
        "description": "The receipt still says auto: it does not say what ran",
    },
    # -----------------------------------------------------------------------
    # ZCode-1's six fixtures for row (a) memory_profile route-honoring (MAILBOX 14578)
    # -----------------------------------------------------------------------
    {
        "name": "red_legacy_ignores_put",
        "since": FREEZE_STAMP,
        "receipts": [
            LTX, H3,
            PUT_P, PUT_A,
            _gen("20261103-080400_w4_g9_override_still.json", "2026-11-03T08:04:00Z",
                 "job_p1", profile=4, mode="legacy"),
            GEN_A,
        ],
        "expected_verdict": "RED",
        "description": "1. red_legacy_ignores_put: legacy leg, PUT 2, result.memory_profile 4 -> RED",
    },
    {
        "name": "green_legacy_honors_put",
        "since": FREEZE_STAMP,
        "receipts": [
            LTX, H3,
            PUT_P, PUT_A,
            _gen("20261103-080400_w4_g9_override_still.json", "2026-11-03T08:04:00Z",
                 "job_p1", profile=2, mode="legacy"),
            GEN_A,
        ],
        "expected_verdict": "GREEN",
        "expected_text": ["legacy"],
        "description": "2. green_legacy_honors_put: legacy leg, PUT 2, result 2, text names legacy -> GREEN",
    },
    {
        "name": "no_receipt_only_native_legs_after_put",
        "since": FREEZE_STAMP,
        "receipts": [
            LTX, H3,
            _put("20261103-080200_w4_settings_put_1.json", "2026-11-03T08:02:00Z",
                 {"memory_profile": 2}, "job_p_ltx1"),
            _gen("20261103-080230_w4_g9_profile2_ltx.json", "2026-11-03T08:02:30Z",
                 "job_p_ltx1", profile=4, mode="hybrid"),
            _put("20261103-080300_w4_settings_put_2.json", "2026-11-03T08:03:00Z",
                 {"memory_profile": 2}, "job_p_h3"),
            _gen("20261103-080330_w4_g9_profile2_h3.json", "2026-11-03T08:03:30Z",
                 "job_p_h3", profile=2, mode="hybrid"),
            _put("20261103-080400_w4_settings_put_3.json", "2026-11-03T08:04:00Z",
                 {"memory_profile": 2}, "job_p_ltx2"),
            _gen("20261103-080430_w4_g9_clear_then_default.json", "2026-11-03T08:04:30Z",
                 "job_p_ltx2", profile=4, mode="hybrid"),
            PUT_A, GEN_A,
        ],
        "expected_verdict": "NO RECEIPT",
        "expected_text": ["no leg on a route that honors the setting"],
        "description": "3. no_receipt_only_native_legs_after_put: three real hybrid receipts (2 to 4, 2 to 2, 2 to 4) and no legacy leg -> NO RECEIPT",
    },
    {
        "name": "native_leg_listed_not_counted",
        "since": FREEZE_STAMP,
        "receipts": [
            LTX, H3,
            _put("20261103-080200_w4_settings_put.json", "2026-11-03T08:02:00Z",
                 {"memory_profile": 2}, "job_p_native"),
            _gen("20261103-080400_w4_g9_native_ltx.json", "2026-11-03T08:04:00Z",
                 "job_p_native", profile=4, mode="hybrid"),
            PUT_A, GEN_A,
        ],
        "expected_verdict": "NO RECEIPT",
        "expected_text": ["route does not honor the setting, ran 4"],
        "description": "4. native_leg_listed_not_counted: row text on an ltx hybrid leg 'route does not honor the setting, ran 4', counted neither as pass nor as RED",
    },
    {
        "name": "no_receipt_native_reports_value_without_core_reading",
        "since": FREEZE_STAMP,
        "receipts": [
            LTX, H3,
            _put("20261103-080200_w4_settings_put.json", "2026-11-03T08:02:00Z",
                 {"memory_profile": 2}, "job_p_h3"),
            _gen("20261103-080400_w4_g9_profile2_h3.json", "2026-11-03T08:04:00Z",
                 "job_p_h3", profile=2, mode="hybrid"),
            PUT_A, GEN_A,
        ],
        "expected_verdict": "NO RECEIPT",
        "expected_text": ["without core reading"],
        "description": "5. no_receipt_native_reports_value_without_core_reading: hybrid leg with transformer native reporting PUT value without core reading -> NO RECEIPT",
    },
    {
        "name": "red_native_reports_value_the_core_cannot_run",
        "since": FREEZE_STAMP,
        "receipts": [
            LTX, H3,
            _put("20261103-080200_w4_settings_put.json", "2026-11-03T08:02:00Z",
                 {"memory_profile": 2}, "job_p_ltx"),
            _gen("20261103-080400_w4_g9_profile2_ltx.json", "2026-11-03T08:04:00Z",
                 "job_p_ltx", profile=2, mode="hybrid", core_profile=4),
            PUT_A, GEN_A,
        ],
        "expected_verdict": "RED",
        "expected_text": ["native reports value the core cannot run"],
        "description": "6. red_native_reports_value_the_core_cannot_run: ltx25 hybrid reports 2 when core reading says 4 (core runs Profile 4 only) -> RED",
    },
]


# Z-486 audit: the page receipts in the real probe's shape (family_kind at the top, `selected` with model_id and family_label only).
def _real_page(filename, created, kind, model, label):
    d = _page(filename, created, kind)
    d["selected"] = {"model_id": model, "family_label": label}
    d["family_kind"] = kind
    return d


FIXTURES.append({
    "name": "green_the_real_probe_shape_family_kind_at_the_top",
    "since": FREEZE_STAMP,
    "receipts": [_real_page("20261103-210000_w6_page_ltx.json", "2026-11-03T21:00:00Z", "ltx", "ltx-2.5-22b-distilled_diffusion_model_int8_convrot", "LTX-Video 2.5"),
                 _real_page("20261103-210100_w6_page_h3.json", "2026-11-03T21:01:00Z", "h3", "FastH3-Omni-8-Step-V1-pruned_rank8_int8_convrot", "MiniMax H3"),
                 PUT_P, PUT_A, GEN_P, GEN_A],
    "expected_verdict": "GREEN",
    "expected_text": ["Attention page probe on an LTX family: its own checks all pass", "Attention page probe on an Veda-declaring family: its own checks all pass"],
    "description": "Z-486 audit: both page rows read the real probe's receipt shape (family_kind at the top of the receipt, 13 of 13 checks)",
})


def _gen_model(d, model):
    d["request"] = {"model_id": model}
    return d


_PUT_OLD = _put("20261103-080200_w4_settings_put.json", "2026-11-03T08:02:00Z", {"memory_profile": 2}, "job_p_old")
_GEN_OLD_BAD = _gen_model(_gen("20261103-080400_w4_g9_profile2_ltx.json", "2026-11-03T08:04:00Z", "job_p_old", profile=1), "ltx-m")
_PUT_NEW = _put("20261103-210200_w6_settings_put.json", "2026-11-03T21:02:00Z", {"memory_profile": 2}, "job_p_new")
_GEN_NEW_OK = _gen_model(_gen("20261103-210400_w6_g9_profile2_ltx.json", "2026-11-03T21:04:00Z", "job_p_new", profile=2), "ltx-m")
_GEN_NEW_BAD = _gen_model(_gen("20261103-210400_w6_g9_profile2_ltx.json", "2026-11-03T21:04:00Z", "job_p_new", profile=1), "ltx-m")
_GEN_OLD_OK = _gen_model(_gen("20261103-080400_w4_g9_profile2_ltx.json", "2026-11-03T08:04:00Z", "job_p_old", profile=2), "ltx-m")

FIXTURES += [
    {
        "name": "green_newest_memory_profile_put_supersedes_an_older_red",
        "since": FREEZE_STAMP,
        "receipts": [LTX, H3, _PUT_OLD, _GEN_OLD_BAD, _PUT_NEW, _GEN_NEW_OK, PUT_A, GEN_A],
        "expected_verdict": "GREEN",
        "expected_text": ["superseded by the newer"],
        "description": "Z-436 (a): W4's PUT ran profile 1 (RED then); the newer PUT for the same model ran 2: the row reads the newest PUT, not the worst of old and new",
    },
    {
        "name": "red_the_newest_memory_profile_put_is_the_bad_one",
        "since": FREEZE_STAMP,
        "receipts": [LTX, H3, _PUT_OLD, _GEN_OLD_OK, _PUT_NEW, _GEN_NEW_BAD, PUT_A, GEN_A],
        "expected_verdict": "RED",
        "description": "Z-436 (a): the older PUT was fine and the newest ran the wrong profile: newest wins, RED",
    },
    {
        "name": "red_a_newer_put_for_another_model_does_not_hide_this_models_red",
        "since": FREEZE_STAMP,
        "receipts": [LTX, H3, _PUT_OLD, _GEN_OLD_BAD, _PUT_NEW,
                     _gen_model(_gen("20261103-210400_w6_g9_profile2_h3.json", "2026-11-03T21:04:00Z", "job_p_new", profile=2), "h3-m"),
                     PUT_A, GEN_A],
        "expected_verdict": "RED",
        "description": "Z-436 (a): the newest PUT is for another model; this model's own newest PUT still reads RED",
    },
    {
        "name": "green_a_clearing_put_supersedes_nothing",
        "since": FREEZE_STAMP,
        "receipts": [LTX, H3, _PUT_OLD, _GEN_OLD_OK,
                     _put("20261103-210200_w6_settings_put.json", "2026-11-03T21:02:00Z", {"memory_profile": 0}, "job_clear"),
                     _gen_model(_gen("20261103-210400_w6_g9_clear.json", "2026-11-03T21:04:00Z", "job_clear", profile=4), "ltx-m"),
                     PUT_A, GEN_A],
        "expected_verdict": "GREEN",
        "description": "Z-436 (a): PUT memory_profile 0 clears the override (Z-401); it is not an override, so it does not displace the earlier override's reading",
    },
]


def mutant_z436_any_native_value_is_green(ctx: GateContext) -> dict:
    """Mutant for Z-436: Naive route check where any native/hybrid value is GREEN.

    Flips to the naive draft rule: any native/hybrid route is marked GREEN unconditionally.
    This turns fixtures 3 and 5 into GREEN.
    """
    global _MUTANT_ANY_NATIVE_IS_GREEN
    orig = _MUTANT_ANY_NATIVE_IS_GREEN
    _MUTANT_ANY_NATIVE_IS_GREEN = True
    try:
        return judge(ctx)
    finally:
        _MUTANT_ANY_NATIVE_IS_GREEN = orig



# ---------------------------------------------------------------------------
# Z-496 slice (ZCode-1, owner decides after the W6 verdict): a PUT of a mode the family does not declare reads as an expected refusal
# ---------------------------------------------------------------------------
def _gen_att(filename, created, job_id, family, att, source):
    d = _gen(filename, created, job_id, att=att, mode="hybrid")
    d["result"]["family"] = family
    d["result"]["attention_source"] = source
    return d


_PUT_VEDA = _put("20261103-224738_w6_g9_attention_veda_ltx_settings_put.json", "2026-11-03T22:47:38Z", {"attention": "veda"}, "job_v1")
_PUT_SDPA_OK = _put("20261103-224653_w6_g9_attention_sdpa_ltx_settings_put.json", "2026-11-03T22:46:53Z", {"attention": "sdpa"}, "job_s1")
_GEN_SDPA_OK = _gen_att("20261103-224648_w6_g9_attention_sdpa_ltx_pass.json", "2026-11-03T22:46:48Z", "job_s1", "ltx25_distilled", "sdpa", "manifest")
_W6_BASE = [LTX, H3, PUT_P, GEN_P]

FIXTURES += [
    {
        "name": "green_put_of_an_undeclared_mode_reads_as_an_expected_refusal",
        "since": FREEZE_STAMP,
        "receipts": _W6_BASE + [_PUT_SDPA_OK, _GEN_SDPA_OK, _PUT_VEDA,
                                _gen_att("20261103-224734_w6_g9_attention_veda_ltx_pass.json", "2026-11-03T22:47:34Z", "job_v1",
                                         "ltx25_distilled", "sdpa", "manifest")],
        "expected_verdict": "GREEN",
        "expected_text": ["expected refusal", "never counted as a match"],
        "description": "W6's real shape: veda PUT on LTX (manifest declares sdpa only), the job ran sdpa from the manifest; the sdpa PUT beside it matches. Read as a refusal, listed, not counted",
    },
    {
        "name": "red_undeclared_mode_ran_a_different_mode_than_the_manifest_says",
        "since": FREEZE_STAMP,
        "receipts": _W6_BASE + [_PUT_SDPA_OK, _GEN_SDPA_OK, _PUT_VEDA,
                                _gen_att("20261103-224734_w6_g9_attention_veda_ltx_pass.json", "2026-11-03T22:47:34Z", "job_v1",
                                         "ltx25_distilled", "flash", "manifest")],
        "expected_verdict": "RED",
        "description": "veda is not declared by LTX and the job ran flash, which the manifest does not name: a real mismatch, still RED",
    },
    {
        "name": "red_refusal_needs_the_manifest_source",
        "since": FREEZE_STAMP,
        "receipts": _W6_BASE + [_PUT_SDPA_OK, _GEN_SDPA_OK, _PUT_VEDA,
                                _gen_att("20261103-224734_w6_g9_attention_veda_ltx_pass.json", "2026-11-03T22:47:34Z", "job_v1",
                                         "ltx25_distilled", "sdpa", "studio")],
        "expected_verdict": "RED",
        "description": "the mode that ran is sdpa but the receipt does not say the manifest chose it (source studio): not read as a refusal",
    },
    {
        "name": "red_a_declared_mode_that_ran_something_else_is_not_a_refusal",
        "since": FREEZE_STAMP,
        "receipts": _W6_BASE + [_PUT_SDPA_OK, _GEN_SDPA_OK,
                                _put("20261103-224906_w6_g9_attention_flash_h3_settings_put.json", "2026-11-03T22:49:06Z", {"attention": "flash"}, "job_f1"),
                                _gen_att("20261103-224900_w6_g9_attention_flash_h3_pass.json", "2026-11-03T22:49:00Z", "job_f1",
                                         "h3_fl2va", "sdpa", "manifest")],
        "expected_verdict": "RED",
        "description": "h3_fl2va declares flash, so a flash PUT that ran sdpa is a mismatch, not a refusal",
    },
    {
        "name": "red_an_unknown_family_has_no_manifest_to_refuse_by",
        "since": FREEZE_STAMP,
        "receipts": _W6_BASE + [_PUT_SDPA_OK, _GEN_SDPA_OK, _PUT_VEDA,
                                _gen_att("20261103-224734_w6_g9_attention_veda_ltx_pass.json", "2026-11-03T22:47:34Z", "job_v1",
                                         "no_such_family", "sdpa", "manifest")],
        "expected_verdict": "RED",
        "description": "no manifest names the family, so there is no declared list to read a refusal against: RED as before",
    },
    {
        "name": "no_receipt_when_only_refusals_exist",
        "since": FREEZE_STAMP,
        "receipts": _W6_BASE + [_PUT_VEDA,
                                _gen_att("20261103-224734_w6_g9_attention_veda_ltx_pass.json", "2026-11-03T22:47:34Z", "job_v1",
                                         "ltx25_distilled", "sdpa", "manifest")],
        "expected_verdict": "NO RECEIPT",
        "expected_text": ["expected refusal"],
        "description": "a refusal is listed and never counted: with no matching attention leg beside it the row has nothing to read GREEN on",
    },
]


def mutant_z496_any_mismatch_is_a_refusal(ctx: GateContext) -> dict:
    """Mutant for the Z-496 slice: every attention mismatch is read as an expected refusal (the rule's four conditions dropped).

    Must turn the four RED fixtures of the slice (wrong mode ran, not the manifest source, a declared mode, an unknown family) GREEN."""
    global _MUTANT_ANY_MISMATCH_IS_REFUSAL
    orig = _MUTANT_ANY_MISMATCH_IS_REFUSAL
    _MUTANT_ANY_MISMATCH_IS_REFUSAL = True
    try:
        return judge(ctx)
    finally:
        _MUTANT_ANY_MISMATCH_IS_REFUSAL = orig

# ---------------------------------------------------------------------------
# Z-503 slice (ZCode-1, offered 23:48, ordered by Argon msg-320 item 4a): the page floor per family kind
# ---------------------------------------------------------------------------
def _real_page_n(filename, created, kind, ok, total):
    d = _page(filename, created, kind, checks_ok=ok, checks_total=total)
    d["selected"] = {"model_id": "fixture", "family_label": kind}
    d["family_kind"] = kind
    return d


_PAGE_LTX_13 = _real_page_n("20261103-210000_w6_page_ltx.json", "2026-11-03T21:00:00Z", "ltx", 13, 13)
_PAGE_BASE = [PUT_P, PUT_A, GEN_P, GEN_A]

FIXTURES += [
    {
        "name": "green_an_h3_page_of_nine_checks",
        "since": FREEZE_STAMP,
        "receipts": [_PAGE_LTX_13, _real_page_n("20261103-210100_w6_page_h3.json", "2026-11-03T21:01:00Z", "h3", 9, 9)] + _PAGE_BASE,
        "expected_verdict": "GREEN",
        "expected_text": ["9 of 9 checks ok", "at least 9 checks written"],
        "description": "the real H3 probe's shape (9 checks, all ok) reads GREEN at the per-kind floor",
    },
    {
        "name": "no_receipt_an_h3_page_of_five_checks",
        "since": FREEZE_STAMP,
        "receipts": [_PAGE_LTX_13, _real_page_n("20261103-210100_w6_page_h3.json", "2026-11-03T21:01:00Z", "h3", 5, 5)] + _PAGE_BASE,
        "expected_verdict": "NO RECEIPT",
        "expected_text": ["5 checks written", "probe incomplete"],
        "description": "five H3 checks is below the H3 floor: the row has no receipt (never GREEN)",
    },
    {
        "name": "no_receipt_an_h3_page_of_eight_checks",
        "since": FREEZE_STAMP,
        "receipts": [_PAGE_LTX_13, _real_page_n("20261103-210100_w6_page_h3.json", "2026-11-03T21:01:00Z", "h3", 8, 8)] + _PAGE_BASE,
        "expected_verdict": "NO RECEIPT",
        "expected_text": ["8 checks written"],
        "description": "one under the H3 floor (9): no receipt",
    },
    {
        "name": "red_an_h3_page_of_nine_checks_with_one_failing",
        "since": FREEZE_STAMP,
        "receipts": [_PAGE_LTX_13, _real_page_n("20261103-210100_w6_page_h3.json", "2026-11-03T21:01:00Z", "h3", 8, 9)] + _PAGE_BASE,
        "expected_verdict": "RED",
        "expected_text": ["8 of 9 checks ok"],
        "description": "a full H3 page with a failing check is RED: the lower floor does not soften a failed check",
    },
    {
        "name": "no_receipt_an_ltx_page_of_nine_checks_the_ltx_floor_is_unchanged",
        "since": FREEZE_STAMP,
        "receipts": [_real_page_n("20261103-210000_w6_page_ltx.json", "2026-11-03T21:00:00Z", "ltx", 9, 9),
                     _real_page_n("20261103-210100_w6_page_h3.json", "2026-11-03T21:01:00Z", "h3", 9, 9)] + _PAGE_BASE,
        "expected_verdict": "NO RECEIPT",
        "expected_text": ["9 checks written", "at least 10 checks written"],
        "description": "nine LTX checks is still below the LTX floor of 10",
    },
    {
        "name": "green_an_ltx_page_of_ten_checks_the_ltx_floor_boundary",
        "since": FREEZE_STAMP,
        "receipts": [_real_page_n("20261103-210000_w6_page_ltx.json", "2026-11-03T21:00:00Z", "ltx", 10, 10),
                     _real_page_n("20261103-210100_w6_page_h3.json", "2026-11-03T21:01:00Z", "h3", 9, 9)] + _PAGE_BASE,
        "expected_verdict": "GREEN",
        "expected_text": ["10 of 10 checks ok"],
        "description": "ten LTX checks is exactly the floor and reads GREEN",
    },
    {
        "name": "no_receipt_an_unnamed_kind_keeps_the_ltx_floor",
        "since": FREEZE_STAMP,
        "receipts": [_PAGE_LTX_13, _real_page_n("20261103-210100_w6_page_other.json", "2026-11-03T21:01:00Z", "wan", 9, 9)] + _PAGE_BASE,
        "expected_verdict": "NO RECEIPT",
        "expected_text": ["9 checks written"],
        "description": "a kind the table does not name keeps the floor of 10: no new kind is let in by a missing key",
    },
]


def mutant_z503_one_floor_of_nine(ctx: GateContext) -> dict:
    """Mutant: one floor of 9 for every kind. Must turn the LTX nine-check fixture GREEN (and the unnamed-kind one)."""
    global _MUTANT_PAGE_FLOOR
    orig = _MUTANT_PAGE_FLOOR
    _MUTANT_PAGE_FLOOR = 9
    try:
        return judge(ctx)
    finally:
        _MUTANT_PAGE_FLOOR = orig


def mutant_z503_no_floor(ctx: GateContext) -> dict:
    """Mutant: no floor at all. Must turn the H3 five- and eight-check fixtures and the LTX nine-check fixture GREEN."""
    global _MUTANT_PAGE_FLOOR
    orig = _MUTANT_PAGE_FLOOR
    _MUTANT_PAGE_FLOOR = 0
    try:
        return judge(ctx)
    finally:
        _MUTANT_PAGE_FLOOR = orig

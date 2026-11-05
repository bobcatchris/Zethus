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
    with a floor: fewer than 9 checks reads NO RECEIPT 'probe
    incomplete' (the real probe writes 13; the floor was 10 until the
    owner's word, Z-601 held amendment).
  - Owner-word amendment (Z-601, held): putting attention=veda on an
    LTX family resolves to sdpa and the row names sdpa as the resolved
    value for that family (NAMED_RESOLUTIONS); any other resolved value
    there still reads RED, and the naming covers no other family.

A PUT whose job receipt is missing reads NO RECEIPT; a PUT whose job
failed never supports GREEN. No number is printed that code did not read.
"""

from __future__ import annotations

from typing import Any

from .context import Criterion, GateContext, GateResult, compute_gate_verdict

GATE = "G9"
NAME = "Settings and labels"
PRIORITY = "P1"

MIN_CHECKS = 9

# The owner's accepted resolutions (Z-601, held amendment): putting this
# value on a job of this family kind honors the PUT when the job resolved
# to the named value. Keyed (put value) -> {family kind: resolved value}.
NAMED_RESOLUTIONS: dict[str, dict[str, str]] = {"veda": {"ltx": "sdpa"}}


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


def _job_family_kind(job) -> str | None:
    """The job's family kind for the named-resolution table: 'ltx' for any
    LTX family (result.family ltx25_distilled, model ltx-2.5-...), else
    the family string itself."""
    fam = str((job.data.get("result") or {}).get("family")
              or (job.data.get("request") or {}).get("model_id") or "").lower()
    if "ltx" in fam:
        return "ltx"
    return fam or None


def _override_criterion(w4, gens, put_key, result_key, name, missing_detail,
                        auto_resolves=False, route_aware=False, newest_per_model=False,
                        named_resolutions=None):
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
        if not (route_aware and is_native_or_hybrid):
            named = (named_resolutions or {}).get(str(want))
            honored = named.get(_job_family_kind(job)) if named else None
            if honored is not None and got in (want, honored):
                counted_pass += 1
                if got == want:
                    parts.append(f"put {put_key}={want} -> "
                                 f"result.{result_key}={got}")
                else:
                    parts.append(f"put {put_key}={want} -> "
                                 f"{_job_family_kind(job)} family: {got} "
                                 f"is the resolved value this row names "
                                 f"for that family (owner word, Z-601)")
                if worst is None:
                    worst = "GREEN"
            elif honored is not None:
                parts.append(f"put {put_key}={want} -> {_job_family_kind(job)} "
                             f"family resolved {got}; neither the PUT "
                             f"value nor the named {honored}")
                worst, first_bad = "RED", first_bad or job.filename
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
        bar = "every entry in the receipt's checks list reads ok, at least 9 checks written"
        if not group:
            criteria.append(Criterion(
                crit_name, bar, None, "NO RECEIPT", None,
                f"No W4 attention page receipt on a {group_name} family at or after the freeze"))
            continue
        r = group[-1]
        score = _checks_score(r)
        if score is None or score[1] < MIN_CHECKS:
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
        auto_resolves=True, named_resolutions=NAMED_RESOLUTIONS))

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
         transformer=None, core_profile=None, family=None):
    if transformer is None:
        transformer = "native" if mode in ("native", "hybrid") else "legacy"
    comp = {"transformer": transformer}
    res = {
        "memory_profile": profile,
        "attention_resolved": att,
        "execution_mode": mode,
        "component_routes": comp,
    }
    if family is not None:
        res["family"] = family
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

# -- Z-601 held owner-word amendment: sdpa named for Veda-on-LTX, bar 9 --
_PUT_VEDA = _put("20261103-081000_w4_settings_put.json", "2026-11-03T08:10:00Z",
                 {"attention": "veda"}, "job_v1")
FIXTURES += [
    {
        "name": "green_veda_on_ltx_resolves_the_named_sdpa",
        "since": FREEZE_STAMP,
        "receipts": [LTX, H3, PUT_P, PUT_A, GEN_P, GEN_A, _PUT_VEDA,
                     _gen("20261103-081100_w6_g9_attention_veda_ltx.json",
                          "2026-11-03T08:11:00Z", "job_v1", att="sdpa",
                          mode="hybrid", family="ltx25_distilled")],
        "expected_verdict": "GREEN",
        "expected_text": ["the resolved value this row names"],
        "description": "Z-601 (held, owner word): attention=veda PUT on an LTX family job that resolved sdpa reads honored - sdpa is the value the row names for that family (without the amendment this world reads RED)",
    },
    {
        "name": "green_veda_on_ltx_actually_ran_veda",
        "since": FREEZE_STAMP,
        "receipts": [LTX, H3, PUT_P, PUT_A, GEN_P, GEN_A, _PUT_VEDA,
                     _gen("20261103-081100_w6_g9_attention_veda_ltx.json",
                          "2026-11-03T08:11:00Z", "job_v1", att="veda",
                          mode="legacy", family="ltx25_distilled")],
        "expected_verdict": "GREEN",
        "description": "Z-601: an LTX job that actually ran the PUT value veda is honored as set (the W4 08:58 receipt's shape); the named sdpa is an accepted resolution, not the only one",
    },
    {
        "name": "red_veda_on_ltx_resolves_something_else",
        "since": FREEZE_STAMP,
        "receipts": [LTX, H3, PUT_P, PUT_A, GEN_P, GEN_A, _PUT_VEDA,
                     _gen("20261103-081100_w6_g9_attention_veda_ltx.json",
                          "2026-11-03T08:11:00Z", "job_v1", att="flash",
                          mode="hybrid", family="ltx25_distilled")],
        "expected_verdict": "RED",
        "description": "Z-601 mutant: the LTX job under a veda PUT resolved flash, not the named sdpa - the naming honors one value only",
    },
    {
        "name": "red_veda_on_h3_resolves_sdpa_not_named_there",
        "since": FREEZE_STAMP,
        "receipts": [LTX, H3, PUT_P, PUT_A, GEN_P, GEN_A, _PUT_VEDA,
                     _gen("20261103-081100_w6_g9_attention_veda_h3.json",
                          "2026-11-03T08:11:00Z", "job_v1", att="sdpa",
                          mode="hybrid", family="h3_eros")],
        "expected_verdict": "RED",
        "description": "Z-601 mutant: sdpa under a veda PUT on a non-LTX family - the naming covers LTX only, so this stays RED",
    },
    {
        "name": "green_page_probe_nine_checks_all_ok",
        "since": FREEZE_STAMP,
        "receipts": [_page("20261103-080000_w4_g9_attention_ltx.json",
                           "2026-11-03T08:00:00Z", "ltx",
                           checks_ok=9, checks_total=9),
                     H3, PUT_P, PUT_A, GEN_P, GEN_A],
        "expected_verdict": "GREEN",
        "description": "Z-601 (held, owner word): the page-probe floor is 9 checks; a 9-check all-ok probe counts (at the old floor of 10 this world reads NO RECEIPT)",
    },
    {
        "name": "no_receipt_page_probe_eight_checks",
        "since": FREEZE_STAMP,
        "receipts": [_page("20261103-080000_w4_g9_attention_ltx.json",
                           "2026-11-03T08:00:00Z", "ltx",
                           checks_ok=8, checks_total=8),
                     H3, PUT_P, PUT_A, GEN_P, GEN_A],
        "expected_verdict": "NO RECEIPT",
        "description": "Z-601 mutant: 8 checks still reads probe-incomplete - the lowered floor still bites",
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


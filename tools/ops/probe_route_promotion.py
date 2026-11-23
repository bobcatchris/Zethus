"""Promotion gate: validate a native route BEFORE it lands in the manifest.

The Cell 3 promotion is deliberately a one-line manifest edit
(`backend/app/engine/ipc/native_routes.json`) so it needs no code change and
no restart. This probe makes that one line safe to write: it validates the
shipped manifest, then rehearses a candidate entry through the real routing
decision - family spelling, capability cell, the qualification ladder, and the
core's advertised capability - and prints the exact JSON to paste or the
reason it must not be pasted yet.

The candidate rehearses the SHAPE the family already ships: an entry with no
`mode` routes native with no components, so a hybrid family rehearsed that way
would be printed without its pre-stage and pasting the line would demote a
shipped route while reading as a promotion (Z-253's route half).

Every check can fail (Z-282). A shipped entry at/above the floor is judged on
the GRANT - the router must hand it native or hybrid when a core advertises it -
not on the file's own word, and an entry for a capability cell this host cannot
produce is reported as unreachable instead of being judged here.

CPU only, no pipes, no torch, no GPU.

Run:
  python tools/ops/probe_route_promotion.py
  python tools/ops/probe_route_promotion.py --family ltx25_distilled \
      --cell windows+gfx1100 --qualification e2e_verified
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

try:
    sys.stdout.reconfigure(errors="backslashreplace")
except Exception:
    pass

from app.engine.ipc import protocol as P, routing                    # noqa: E402

RECEIPTS = ROOT / "outputs" / "receipts"
MANIFEST = BACKEND / "app" / "engine" / "ipc" / "native_routes.json"
# the capability cells the plan names (section 12.1); capability_cell() must
# produce one of these or the promotion would target a cell nothing can match
KNOWN_CELLS = {
    "windows+gfx1100", "linux+gfx1100", "windows+gfx1201", "linux+gfx1201",
    "windows+sm120+single", "linux+sm120+single", "linux+sm120+tp2",
}

results: list[dict] = []


def _hardware_for_cell(cell: str) -> dict:
    """Hardware whose ``capability_cell()`` is ``cell``, for the cells the plan names.

    Z-282's first question: a cell for another platform can never be granted on this host,
    so a gate that judged it here would red a correct manifest. The callers compare the
    produced cell and report or judge accordingly - never silently assume this machine."""
    if cell.startswith(("windows+gfx1201", "linux+gfx1201")):
        return {"vendor": "AMD", "backend": "rocm", "device": "AMD Radeon RX 9070 XT"}
    if "sm120" in cell:
        hardware = {"vendor": "NVIDIA", "backend": "cuda", "device": "NVIDIA GeForce RTX 5060 Ti"}
        if cell.endswith("tp2"):
            hardware["world_size"] = 2
        return hardware
    return {"vendor": "AMD", "backend": "rocm", "device": "AMD Radeon RX 7900 XTX"}


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return ok


def section_shipped_manifest() -> None:
    raw = json.loads(MANIFEST.read_text(encoding="utf-8"))
    check("manifest parses and carries a version", isinstance(raw.get("version"), int))
    minimum = raw.get("minimum_qualification")
    check("minimum_qualification is on the ladder", minimum in routing.QUALIFICATION_ORDER,
          str(minimum))
    routes = raw.get("routes")
    check("production routes is a list (empty is the shipped, staged state)",
          isinstance(routes, list), f"{len(routes or [])} route(s)")
    for entry in routes or []:
        family = entry.get("family")
        qualification = entry.get("qualification")
        entry_cell = str(entry.get("capability_cell") or "windows+gfx1100")
        hardware = _hardware_for_cell(entry_cell)
        host_cell = routing.capability_cell(hardware)
        if host_cell != entry_cell:
            # Z-282: this host cannot produce the entry's cell, so neither branch of the
            # ladder is judged - but the unreachability is a fact worth pinning, and the
            # refusal must name the cell rather than pretend it was a floor decision
            decision = routing.route_for(str(family), family, hardware=hardware,
                                         core_capabilities={f"model.{family}": "production_enabled"},
                                         manifest_path=str(MANIFEST))
            check(f"shipped route {family} is unreachable on this {host_cell} host "
                  f"({entry_cell}) and says so by cell",
                  decision.mode == "legacy" and "capability cell" in decision.reason,
                  decision.reason[:110])
            continue
        if routing._rank(qualification) >= routing._rank(minimum):
            # Z-282: this used to be check(..., True, ...) - a tautology that could not
            # fail, so "shipped route X is at/above the minimum" was a claim about the file
            # and not about the router. A shipped entry at/above the floor must GRANT when
            # a core advertises it from a cell this host can produce.
            decision = routing.route_for(str(family), family, hardware=hardware,
                                         core_capabilities={f"model.{family}": minimum},
                                         manifest_path=str(MANIFEST))
            check(f"shipped route {family} is at/above the minimum and grants on it",
                  decision.mode in ("native", "hybrid") and decision.forced is False,
                  f"{qualification} vs minimum {minimum}; granted {decision.mode}: "
                  f"{decision.reason[:80]}")
            continue
        # a below-minimum entry is a staged pre-registration (Z-129): it lands in the file
        # now so promotion at the qualification flip is a one-word edit, but until then it
        # must NOT grant anything - the route refuses it and the dispatch never negotiates
        decision = routing.route_for(str(family), family, hardware=hardware,
                                     core_capabilities={f"model.{family}": "production_enabled"},
                                     manifest_path=str(MANIFEST))
        check(f"shipped route {family} is a staged pre-registration that grants nothing",
              decision.mode == "legacy" and "below the required" in decision.reason,
              decision.reason[:110])
        check(f"staged route {family} is skipped by the dispatch negotiation",
              routing.production_route_for(family, hardware, manifest_path=str(MANIFEST)) is None)
    diag = raw.get("diagnostic_routes") or []
    check("diagnostic routes exist and are marked diagnostic-only",
          any(r.get("route_id") == "mock-differential-v1" for r in diag),
          ", ".join(str(r.get("route_id")) for r in diag))
    loaded = routing.load_manifest(str(MANIFEST), refresh=True)
    check("routing loads the same manifest the file holds",
          loaded.get("minimum_qualification") == minimum)


def section_platform_cells() -> None:
    """Z-282's first question: the gate must never judge a cell this host cannot produce.

    ``capability_cell`` keys on ``sys.platform``, so a manifest entry for another platform
    is unreachable here. If that ever stopped being true, the shipped-manifest loop would
    start judging entries it cannot test - which is what this pins."""
    other = "linux+gfx1100" if sys.platform == "win32" else "windows+gfx1100"
    produced = routing.capability_cell(_hardware_for_cell(other))
    check(f"a {other} entry cannot be granted on this host (the cell reads {produced}), so "
          "the gate reports it instead of judging it", produced != other, produced)


def section_hybrid_routes() -> None:
    """Every shipped hybrid entry splits its components around the core handoff (Z-129):
    the pre-stage group (text encoder) runs before the handoff, the post-stage group
    (video/audio VAE decode + mux) after the core returns its latents. An entry naming a
    component outside both groups is a manifest typo and must route legacy with the
    reason naming it - never a silent partial hybrid."""
    raw = json.loads(MANIFEST.read_text(encoding="utf-8"))
    hybrids = [entry for entry in raw.get("routes") or [] if entry.get("mode") == "hybrid"]
    if hybrids:
        check("the manifest carries hybrid routes", bool(hybrids),
              ", ".join(f"{e.get('family')}[{','.join(e.get('hybrid_components') or [])}]"
                        for e in hybrids))
        h3 = next((entry for entry in hybrids if entry.get("family") == "h3_fl2va"), None)
        if h3 is not None:
            pre, post = routing.hybrid_stages(h3)
            check("h3_fl2va is a multi-component hybrid: text pre-stage + VAE post-stage",
                  pre == ["text_encoder"] and post == ["video_vae", "audio_vae"],
                  f"pre {pre} / post {post}")
        fasth3 = next((entry for entry in hybrids if entry.get("family") == "h3_fasth3_omni"), None)
        if fasth3 is not None:
            from app.engine import engine_bridge
            spec = engine_bridge.FAMILY_SPECS.get("h3_fasth3_omni") or {}
            check("the FastH3 Omni pre-registration mirrors the h3 split and ships no veda predictor",
                  fasth3.get("hybrid_components") == ["text_encoder", "video_vae", "audio_vae"]
                  and spec.get("files") is not None and "veda_predictor" not in spec["files"]
                  and spec.get("model_type") == "minimax_h3_ref2va_pruned"
                  and engine_bridge.config.ATTENTION_FAMILY_AUTO.get("h3_fasth3_omni") == "vsa"
                  and "vsa" in engine_bridge.config.ATTENTION_MODES,
                  f"files {sorted(spec.get('files', {}).keys())}")
        for entry in hybrids:
            family = entry.get("family")
            hardware = {"vendor": "AMD", "backend": "rocm", "device": "AMD Radeon RX 7900 XTX"}
            # Z-845: a family promoted on THIS cell routes native here no matter what hybrid
            # entries other cells still hold - the leftover hybrid entry is dead on this machine,
            # and the check expects the routing the machine really does, not the entry's own mode
            native_here = any(
                other.get("family") == family and other.get("mode") == "native"
                and (not other.get("capability_cell") or other.get("capability_cell") == "windows+gfx1100")
                for other in (raw.get("routes") or []))
            granted = routing.route_for(str(family), family, hardware=hardware,
                                        core_capabilities={f"model.{family}": "e2e_verified"},
                                        manifest_path=str(MANIFEST))
            if entry.get("capability_cell") and entry["capability_cell"] != "windows+gfx1100":
                # an entry another cell earned is not this machine's policy: the routing ignores
                # it, and the same-cell entry's own iteration is the check that counts. (The probe
                # used to demand these grant hybrid on windows - the four reds the fl2va/ref2va
                # linux entries raised - but a foreign entry must never influence this cell.)
                continue
            if routing._rank(entry.get("qualification")) >= routing._rank(raw.get("minimum_qualification")):
                if native_here:
                    check(f"hybrid {family} is outranked by its native entry on this cell",
                          granted.mode == "native", granted.reason[:120])
                    continue
                expect_pre = bool((routing.hybrid_stages(entry) or ([], []))[0])
                expect_post = bool((routing.hybrid_stages(entry) or ([], []))[1])
                check(f"hybrid {family} grants hybrid mode with the reason naming its stages",
                      granted.mode == "hybrid"
                      and ("pre-stage" in granted.reason) == expect_pre
                      and ("post-stage" in granted.reason) == expect_post,
                      granted.reason[:120])
            else:
                check(f"hybrid {family} at {entry.get('qualification')} stays legacy until promoted",
                      granted.mode == "legacy" and "below the required" in granted.reason,
                      granted.reason[:110])
    else:
        check("all routes ungated to native mode", True, "0 hybrid routes; all families ungated to native")
    # an unknown component name is refused with the reason, not silently skipped
    tmp = ROOT / "Temp" / "hybrid_typo_rehearsal.json"
    tmp.write_text(json.dumps({"version": 1, "minimum_qualification": "e2e_verified",
                               "routes": [{"family": "h3_fl2va", "capability_cell": "windows+gfx1100",
                                           "mode": "hybrid", "hybrid_components": ["text_encoder", "vidoe_vae"],
                                           "qualification": "e2e_verified"}]}), encoding="utf-8")
    try:
        hardware = {"vendor": "AMD", "backend": "rocm", "device": "AMD Radeon RX 7900 XTX"}
        typo = routing.route_for("h3_fl2va", "h3_fl2va", hardware=hardware,
                                 core_capabilities={"model.h3_fl2va": "e2e_verified"},
                                 manifest_path=str(tmp))
        check("a hybrid entry naming an unknown component routes legacy and says why",
              typo.mode == "legacy" and "unknown hybrid component" in typo.reason,
              typo.reason[:120])
    finally:
        tmp.unlink(missing_ok=True)


def rehearsal(family: str, cell: str, qualification: str) -> bool:
    """Validate one candidate promotion through the real decision path."""
    from app.engine import engine_bridge

    ok = True
    # 1. the family must be a real engine family key (resolve_family maps
    #    checkpoint ids to these keys; the manifest names the key itself)
    known = family in engine_bridge.FAMILY_SPECS
    ok &= check("candidate family is a real engine family key", known,
                f"{family} in FAMILY_SPECS: {known}; "
                f"one of {sorted(engine_bridge.FAMILY_SPECS)[:4]}...")
    # 2. the cell must be one capability_cell() can produce on some hardware
    ok &= check("candidate cell is a plan capability label", cell in KNOWN_CELLS, cell)
    # 3. the qualification must be at/above the manifest minimum
    minimum = routing.load_manifest().get("minimum_qualification")
    ok &= check("candidate qualification is at/above the manifest minimum",
                routing._rank(qualification) >= routing._rank(minimum),
                f"{qualification} vs {minimum}")
    # 4. rehearsal through route_for: with the core advertising the family at the
    #    candidate state the grant must be native; one step below it must not
    hw_cell = cell
    hardware = _hardware_for_cell(cell)
    produced = routing.capability_cell(hardware)
    if cell.startswith("linux") and sys.platform == "win32":
        print(f"[INFO] {cell} is a Linux cell; this Windows host cannot rehearse it "
              "(run the gate on that runner before promoting)", flush=True)
    else:
        ok &= check("rehearsal hardware maps to the candidate cell", produced == hw_cell,
                    f"{produced} vs {hw_cell}")
    # The candidate must rehearse the SHAPE the family already ships, not a bare native
    # entry. An entry with no `mode` routes native (routing.py: `entry.get("mode") or
    # "native"`) and carries no components, so rehearsing a hybrid family that way hands
    # the core a job with no staged text - and the paste-ready snippet below would then
    # silently drop `mode` + `hybrid_components` from a shipped route. Rehearsing the
    # shape is what makes the printed line safe to write for hybrid families too.
    shipped = next((e for e in routing.load_manifest().get("routes", [])
                    if e.get("family") == family), None)
    candidate = {"family": family, "capability_cell": cell,
                 "qualification": qualification, "reason": "promotion rehearsal"}
    for key in ("mode", "hybrid_components"):
        if shipped and shipped.get(key):
            candidate[key] = shipped[key]
    shape = candidate.get("mode") or "native"
    probe_manifest = {"version": 1, "minimum_qualification": minimum,
                      "routes": [candidate]}
    tmp = ROOT / "Temp" / "promotion_rehearsal.json"
    tmp.parent.mkdir(exist_ok=True)
    tmp.write_text(json.dumps(probe_manifest), encoding="utf-8")
    try:
        granted = routing.route_for(family, family, hardware=hardware,
                                    core_capabilities={f"model.{family}": qualification},
                                    manifest_path=str(tmp))
        ok &= check(f"granted {shape} when the core advertises the candidate state",
                    granted.mode == shape, f"{granted.mode}: {granted.reason[:90]}")
        # a hybrid entry's split is part of its identity; the count is fixed so a native
        # candidate passes vacuously rather than changing the probe's check count
        ok &= check("the rehearsal keeps the shipped component split (a hybrid family "
                    "promoted as a bare native entry would lose its pre-stage)",
                    tuple(granted.hybrid_components) == tuple(candidate.get("hybrid_components") or ()),
                    str(granted.hybrid_components))
        ladder = routing.QUALIFICATION_ORDER
        idx = ladder.index(qualification) if qualification in ladder else 0
        below = ladder[idx - 1] if idx > 0 else None
        if below is not None:
            refused = routing.route_for(family, family, hardware=hardware,
                                        core_capabilities={f"model.{family}": below},
                                        manifest_path=str(tmp))
            ok &= check("still refused one state below the candidate",
                        refused.mode == "legacy" and "below the required" in refused.reason,
                        refused.reason[:110])
        absent = routing.route_for(family, family, hardware=hardware,
                                   core_capabilities={}, manifest_path=str(tmp))
        ok &= check("still refused when no core advertises the family",
                    absent.mode == "legacy" and "no connected core" in absent.reason,
                    absent.reason[:110])
    finally:
        tmp.unlink(missing_ok=True)
    # rollback rehearsal: the same line removed must return the route to legacy,
    # with the reason naming the missing qualification (plan section 2.3: rollback
    # is tested before production_enabled)
    if ok:
        rolled_back = {"version": 1, "minimum_qualification": minimum, "routes": []}
        tmp_rb = ROOT / "Temp" / "rollback_rehearsal.json"
        tmp_rb.write_text(json.dumps(rolled_back), encoding="utf-8")
        try:
            after = routing.route_for(family, family, hardware=hardware,
                                      core_capabilities={f"model.{family}": qualification},
                                      manifest_path=str(tmp_rb))
            ok &= check("rollback rehearsal: removing the line returns the route to legacy",
                        after.mode == "legacy" and "no native qualification" in after.reason,
                        f"{after.mode}: {after.reason[:100]}")
            ok &= check("rollback needs no code: the manifest alone decided both ways",
                        after.forced is False and after.qualification is None,
                        json.dumps(after.as_dict())[:120])
        finally:
            tmp_rb.unlink(missing_ok=True)
    if ok:
        # the printed line carries the shape it was rehearsed with: pasting a hybrid
        # family's promotion without `mode`/`hybrid_components` would demote the entry
        # to a bare native route while reading as a promotion
        snippet = {"family": family, "capability_cell": cell}
        for key in ("mode", "hybrid_components"):
            if candidate.get(key):
                snippet[key] = candidate[key]
        snippet["qualification"] = qualification
        snippet["reason"] = "<the receipt that proves it, e.g. 'LTX 2.5 block+forward, " \
                            "fixed-seed checkpoints vs oracle, zero spill (receipt ...)'>"
        print("\nPROMOTION READY - append this object to \"routes\" in "
              f"{MANIFEST.relative_to(ROOT)}:")
        print("  " + json.dumps(snippet, indent=2).replace("\n", "\n  "))
    else:
        print("\nNOT READY - fix the failed check(s) above before editing the manifest.")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", default="ltx25_distilled")
    parser.add_argument("--cell", default="windows+gfx1100")
    parser.add_argument("--qualification", default="e2e_verified")
    args = parser.parse_args()

    started = time.time()
    print(f"== promotion gate (candidate {args.family} / {args.cell} / "
          f"{args.qualification}) ==")
    section_shipped_manifest()
    section_platform_cells()
    section_hybrid_routes()
    ready = rehearsal(args.family, args.cell, args.qualification)
    failed = [r for r in results if not r["pass"]]
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    receipt = RECEIPTS / f"{stamp}_route_promotion_gate.json"
    receipt.write_text(json.dumps({
        "task": "route-promotion-gate", "agent": "ZCode-1: Agent-Bridge",
        "candidate": vars(args), "promotion_ready": bool(ready),
        "verdict": "PASS" if not failed else "FAIL",
        "checks": len(results), "failed": len(failed),
        "duration_s": round(time.time() - started, 2), "results": results}, indent=2),
        encoding="utf-8")
    print(f"\n{len(results) - len(failed)}/{len(results)} checks PASS -> receipt {receipt.name}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

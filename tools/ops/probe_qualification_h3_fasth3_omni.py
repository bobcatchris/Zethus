"""Z-253: the h3_fasth3_omni x int8_convrot x hybrid x windows+gfx1100 cell (VSA attention), judged from the receipts it cites.

Why this exists. The cell's route entry and its claim file both read `e2e_verified`; the row's question is which rung the
receipts on disk actually carry. `backend/app/engine/ipc/routing.py` defines the ladder - build_verified, operator_verified,
graph_verified, e2e_verified, memory_verified, performance_qualified, production_enabled - and there is no state called
`qualified`, so a promotion has to name a rung and be held to it. This file derives that rung from the evidence rather than
asserting it: every claim the note makes is checked against the receipt it names.

What it checks (CPU only: no card, no lease, no core, no process):
  A  the claim: schema, family against its own file name, backend, cell, a state on the ladder, not below the table's floor.
  B  the route entry: present for the family and cell, hybrid, every hybrid_component in the pre- or post-stage group, the
     h3_staged kind, and a `qualification` reading exactly the claim's state - a route and a claim that disagree is the one
     thing the gateway would act on wrongly.
  C  the receipts: every path exists and parses, and each leg has one (the cell check, both completions, the cancel leg, the
     native reference).
  D  what the receipts say: verdict PASS, no failing check, and the native reference's byte-identity flags true.
  E  the memory bar: on every receipt carrying a `vram` block, the 20,876 MB cap, the peak dedicated under it, judged shared
     spill exactly 0.0 MB under pinned accounting, and at least one receipt sampled at least 40 times.
  F  the cancel: `seconds_to_terminal_event` at or under the 250 ms law, with `lag_source` the socket's own events.
  G  the manifest and the baseline's hash of it: the transformer quantisation the cell is named for, VSA as the only
     attention mode, `none` cache, five components with structural digests, and the baseline's pinned manifest sha256 equal
     to the file in the tree.
  H  the baseline's frozen workload and tolerances: 832x480, 175 frames, 8 steps, seed 1234, vsa, Profile 4, 0.0 MB shared,
     and a dedicated ceiling that is not TIGHTER than the runtime cap.

Then four mutants of the claim (temp copies only; the tree is never edited), each of which must be caught:
  M01 the state set to an off-ladder name ("qualified")        -> A
  M02 the route promoted while the claim is not                -> B
  M03 one cited receipt deleted                               -> C
  M04 a receipt's judged spill raised to 12.5 MB              -> E

    python tools/ops/probe_qualification_h3_fasth3_omni.py                 checks, then the mutants
    python tools/ops/probe_qualification_h3_fasth3_omni.py --no-mutants
    python tools/ops/probe_qualification_h3_fasth3_omni.py --state memory_verified   exit 0 only at that rung
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FAMILY = "h3_fasth3_omni"
CLAIM = ROOT / "native" / "qualification" / f"{FAMILY}.json"
ROUTES = ROOT / "backend" / "app" / "engine" / "ipc" / "native_routes.json"
MANIFEST = ROOT / "native" / "manifests" / "h3_fasth3_omni.json"
BASELINE = ROOT / "tools" / "baselines" / "h3_fasth3_omni_short.json"

CAP_MB = 20876.0
SHARED_LIMIT_MB = 0.0
CANCEL_LAW_S = 0.250
CELL = "windows+gfx1100"
LADDER = ("build_verified", "operator_verified", "graph_verified", "e2e_verified", "memory_verified",
          "performance_qualified", "production_enabled")
PRESTAGE = ("text_encoder",)
POSTSTAGE = ("video_vae", "audio_vae")

ROLES = {
    "the cell check on the frozen workload (89 checks)": "z253_h3_cell_check_pass",
    "the c1 completion": "z253_fasth3_c1_merged",
    "the cancel leg at denoise:3": "z253_fasth3_c2",
    "the c3 completion": "z253_fasth3_c3_merged",
    "the native reference (byte identity)": "z253_fasth3_native_reference",
}
IDENTITY_FLAGS = ("latents_byte_identical", "audio_byte_identical", "frames_byte_identical", "mp4_byte_identical")


def rank(state) -> int:
    return LADDER.index(state) if state in LADDER else -1


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def receipt_ok(receipt: dict) -> list[str]:
    problems = []
    verdict = receipt.get("verdict")
    if isinstance(verdict, str) and verdict != "PASS":
        problems.append(f"verdict {verdict!r}")
    if isinstance(verdict, dict):
        if verdict.get("latents_finite") is False:
            problems.append("latents_finite is False")
        present = [f for f in IDENTITY_FLAGS if f in verdict]
        if not present:
            problems.append("the reference verdict carries no byte-identity flag")
        for flag in present:
            if verdict[flag] is not True:
                problems.append(f"{flag} is {verdict[flag]!r}")
    for check in receipt.get("checks") or []:
        if isinstance(check, dict) and check.get("ok") is False:
            problems.append(f"check not ok: {check.get('name') or check.get('check')}")
    return problems


def memory_ok(receipt: dict, min_samples: int) -> list[str]:
    vram = receipt.get("vram")
    if not isinstance(vram, dict):
        return []
    problems = []
    cap, peak, spill = vram.get("cap_mb"), vram.get("peak_dedicated_mb"), vram.get("peak_shared_spill_mb")
    if cap != CAP_MB:
        problems.append(f"cap_mb {cap!r}, not {CAP_MB}")
    if not isinstance(peak, (int, float)) or isinstance(peak, bool):
        problems.append("no peak_dedicated_mb")
    elif peak > CAP_MB:
        problems.append(f"peak dedicated {peak} MB over the {CAP_MB} MB cap")
    if spill is None:
        problems.append("no peak_shared_spill_mb")
    elif spill != SHARED_LIMIT_MB:
        problems.append(f"judged shared spill {spill} MB, not {SHARED_LIMIT_MB}")
    if vram.get("shared_accounting") not in (None, "pinned"):
        problems.append(f"shared_accounting {vram.get('shared_accounting')!r}, not 'pinned'")
    if min_samples and not (isinstance(vram.get("samples"), int) and vram["samples"] >= min_samples):
        problems.append(f"{vram.get('samples')!r} vram samples, fewer than the {min_samples} this cell's readings need")
    return problems


def validate(claim: dict, routes: dict, manifest: dict, baseline: dict, claim_path: Path,
             receipts: dict[str, dict], manifest_sha: str, missing: list[str]) -> list[str]:
    problems: list[str] = []

    # A - the claim
    if claim.get("schema") != "zethus.qualification/1":
        problems.append(f"A schema {claim.get('schema')!r}")
    if claim.get("family") != claim_path.stem:
        problems.append(f"A family {claim.get('family')!r} but the file is {claim_path.name}")
    if claim.get("family") != FAMILY:
        problems.append(f"A family {claim.get('family')!r}, not {FAMILY!r}")
    if claim.get("backend") not in ("hip", "rocm"):
        problems.append(f"A backend {claim.get('backend')!r}")
    if claim.get("cell") != CELL:
        problems.append(f"A cell {claim.get('cell')!r}, not {CELL!r}")
    state = claim.get("state")
    if rank(state) < 0:
        problems.append(f"A state {state!r} is not on the ladder ({', '.join(LADDER)})")
    minimum = routes.get("minimum_qualification")
    if rank(state) >= 0 and rank(minimum) >= 0 and rank(state) < rank(minimum):
        problems.append(f"A state {state!r} is below the table's minimum {minimum!r}")

    # B - the route entry
    entry = next((r for r in routes.get("routes") or []
                  if isinstance(r, dict) and r.get("family") == FAMILY and r.get("capability_cell") == CELL), None)
    if entry is None:
        problems.append(f"B no route entry for {FAMILY} on {CELL}")
    else:
        if entry.get("mode") != "hybrid":
            problems.append(f"B mode {entry.get('mode')!r}, not 'hybrid'")
        comps = entry.get("hybrid_components")
        if not isinstance(comps, list) or not comps:
            problems.append("B no hybrid_components")
        else:
            outside = [c for c in comps if c not in PRESTAGE + POSTSTAGE]
            if outside:
                problems.append(f"B hybrid_component(s) in neither stage group: {outside}")
        if (entry.get("accepts") or {}).get("kind") != "h3_staged":
            problems.append(f"B accepts.kind {(entry.get('accepts') or {}).get('kind')!r}, not 'h3_staged'")
        if entry.get("qualification") != state:
            problems.append(f"B route reads {entry.get('qualification')!r} while the claim reads {state!r}")

    # C - receipts present
    if missing:
        problems.append("C missing receipt(s): " + ", ".join(missing))
    for role, needle in ROLES.items():
        if not any(needle in name for name in receipts):
            problems.append(f"C no receipt for {role} (nothing matching {needle!r})")

    # D and E
    for name, receipt in receipts.items():
        for problem in receipt_ok(receipt):
            problems.append(f"D {name}: {problem}")
        for problem in memory_ok(receipt, 15):
            problems.append(f"E {name}: {problem}")
    dense = [n for n, r in receipts.items()
             if isinstance(r.get("vram"), dict) and isinstance(r["vram"].get("samples"), int) and r["vram"]["samples"] >= 40]
    if not dense:
        problems.append("E no receipt sampled 40 or more times, so the 0.0 MB figure rests on one thin read")

    # F - the cancel law
    seen = False
    for name, receipt in receipts.items():
        cancel = receipt.get("cancel")
        if not isinstance(cancel, dict):
            continue
        lag = cancel.get("seconds_to_terminal_event")
        if isinstance(lag, (int, float)) and not isinstance(lag, bool):
            seen = True
            if lag > CANCEL_LAW_S:
                problems.append(f"F {name}: cancel unwind {lag} s over the {CANCEL_LAW_S} s law")
            source = cancel.get("lag_source")
            if source is not None and source != "ws_event":
                problems.append(f"F {name}: lag_source {source!r}, not 'ws_event'")
    if not seen:
        problems.append("F no cancel figure on any receipt")

    # G - the manifest and the baseline's hash of it
    if manifest.get("family") != FAMILY:
        problems.append(f"G manifest family {manifest.get('family')!r}")
    quant = manifest.get("quant") or {}
    if quant.get("transformer") != "int8_convrot":
        problems.append(f"G transformer quant {quant.get('transformer')!r}, not 'int8_convrot' (the cell is named for it)")
    if manifest.get("attention_modes") != ["vsa"]:
        problems.append(f"G attention_modes {manifest.get('attention_modes')!r}, not ['vsa']")
    if manifest.get("cache_modes") != ["none"]:
        problems.append(f"G cache_modes {manifest.get('cache_modes')!r}, not ['none']")
    components = manifest.get("components") or []
    if len(components) != 5:
        problems.append(f"G {len(components)} manifest component(s), not 5")
    undigested = [c.get("id") for c in components if not c.get("tensor_table_sha256") or not c.get("binding_table_sha256")]
    if undigested:
        problems.append(f"G component(s) without structural digests: {undigested}")
    pin = (baseline.get("manifest") or {})
    if pin.get("sha256") != manifest_sha:
        problems.append(f"G the baseline pins manifest sha256 {pin.get('sha256')!r} but the tree's file hashes to {manifest_sha!r}")
    if pin.get("pending"):
        problems.append("G the baseline still marks its manifest pin pending")

    # H - the frozen workload and the tolerances
    if baseline.get("family") != FAMILY:
        problems.append(f"H baseline family {baseline.get('family')!r}")
    if baseline.get("workload") != "h3-fasth3-omni-short":
        problems.append(f"H baseline workload {baseline.get('workload')!r}, not 'h3-fasth3-omni-short'")
    frozen = baseline.get("frozen") or {}
    for field, want in (("width", 832), ("height", 480), ("frames", 175), ("steps", 8), ("seed", 1234),
                        ("attention", "vsa"), ("memory_profile", 4), ("vram_shared_limit_mb", SHARED_LIMIT_MB)):
        if frozen.get(field) != want:
            problems.append(f"H baseline frozen.{field} {frozen.get(field)!r}, not {want!r}")
    tol = baseline.get("tolerances") or {}
    ceiling = (tol.get("memory") or {}).get("vram_dedicated_peak_mb_max")
    if not isinstance(ceiling, (int, float)) or ceiling < CAP_MB:
        problems.append(f"H baseline dedicated ceiling {ceiling!r} is tighter than the runtime cap {CAP_MB}")
    if (tol.get("cancel") or {}).get("cancel_latency_ms_max") != 250:
        problems.append(f"H baseline cancel tolerance {(tol.get('cancel') or {}).get('cancel_latency_ms_max')!r}, not 250 ms")
    return problems


def read_tree():
    claim = load(CLAIM)
    routes = load(ROUTES)
    manifest = load(MANIFEST)
    baseline = load(BASELINE)
    receipts: dict[str, dict] = {}
    missing: list[str] = []
    for rel in claim.get("receipts") or []:
        path = ROOT / rel
        if not path.is_file():
            missing.append(rel)
            continue
        try:
            receipts[Path(rel).name] = load(path)
        except ValueError as exc:
            missing.append(f"{rel} (unparseable: {exc})")
    return claim, routes, manifest, baseline, receipts, missing, sha256(MANIFEST)


def run_mutants(claim, routes, manifest, baseline, receipts, manifest_sha, missing):
    out: list[tuple[str, bool, str]] = []

    def caught(name: str, claim_edit=None, routes_edit=None, receipts_edit=None) -> None:
        c, r = json.loads(json.dumps(claim)), json.loads(json.dumps(routes))
        rr, miss = dict(receipts), list(missing)
        if claim_edit:
            claim_edit(c)
        if routes_edit:
            routes_edit(r)
        if receipts_edit:
            rr, miss = receipts_edit(rr, miss)
        problems = validate(c, r, manifest, baseline, CLAIM, rr, manifest_sha, miss)
        out.append((name, bool(problems), problems[0] if problems else "no check went red"))

    caught("M01 the state set to an off-ladder name ('qualified')", claim_edit=lambda c: c.__setitem__("state", "qualified"))
    caught("M02 the route promoted while the claim is not",
           routes_edit=lambda r: [e.__setitem__("qualification", "memory_verified")
                                  for e in r.get("routes") or [] if e.get("family") == FAMILY],
           claim_edit=lambda c: c.__setitem__("state", "e2e_verified"))
    caught("M03 one cited receipt deleted",
           receipts_edit=lambda rr, mm: (rr, mm + ["outputs/receipts/20261101-111535_z253_fasth3_native_reference.json"]))

    def spill(rr, mm):
        edited = {}
        for name, receipt in rr.items():
            copy = json.loads(json.dumps(receipt))
            if isinstance(copy.get("vram"), dict):
                copy["vram"]["peak_shared_spill_mb"] = 12.5
            edited[name] = copy
        return edited, mm
    caught("M04 a receipt's judged spill raised to 12.5 MB", receipts_edit=spill)
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Z-253: judge the h3_fasth3_omni cell against the receipts it cites.")
    ap.add_argument("--state", default=None, help="the rung the cell must read")
    ap.add_argument("--no-mutants", action="store_true", help="skip the four claim mutants")
    args = ap.parse_args(argv)

    claim, routes, manifest, baseline, receipts, missing, manifest_sha = read_tree()
    problems = validate(claim, routes, manifest, baseline, CLAIM, receipts, manifest_sha, missing)
    state = claim.get("state")
    route_state = next((r.get("qualification") for r in routes.get("routes") or []
                        if isinstance(r, dict) and r.get("family") == FAMILY), None)
    print(f"claim: {CLAIM.relative_to(ROOT)}  state {state!r} (ladder rank {rank(state)} of {len(LADDER) - 1})")
    print(f"route: {FAMILY} on {CELL} -> {route_state!r}")
    print(f"receipts: {len(receipts)} parsed, {len(missing)} missing/unparseable")
    print(f"manifest sha256: {manifest_sha}")
    for problem in problems:
        print(f"  [FAIL] {problem}")
    print(f"checks A-H: {'PASS' if not problems else 'RED'} ({len(problems)} problem(s))")
    if args.state is not None and state != args.state:
        print(f"  [FAIL] the cell reads {state!r}, not the {args.state!r} the caller requires")
        problems = problems + ["state"]

    mutants = [] if args.no_mutants else run_mutants(claim, routes, manifest, baseline, receipts, manifest_sha, missing)
    failed = bool(problems) + sum(1 for _n, ok, _d in mutants if not ok)
    print()
    for name, ok, detail in mutants:
        print(f"  [{'CAUGHT' if ok else 'SURVIVED'}] {name}: {detail}")
    if mutants:
        caught = sum(1 for _n, ok, _d in mutants if ok)
        print(f"mutants: {len(mutants)}, caught: {caught}, survived: {len(mutants) - caught}")
    print(f"Z-253 qualification self-test: {'GREEN' if not failed else 'RED'} "
          f"({len(problems)} problem(s), {sum(1 for _n, ok, _d in mutants if not ok)} surviving mutant(s))")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

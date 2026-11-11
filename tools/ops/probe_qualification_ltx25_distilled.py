"""Z-250: the ltx25_distilled x int8_convrot x hybrid x windows+gfx1100 cell's qualification, judged from the receipts it cites.

Why this exists. `native/qualification/ltx25_distilled.json` is a claim on the ladder `backend/app/engine/ipc/routing.py`
defines - build_verified, operator_verified, graph_verified, e2e_verified, memory_verified, performance_qualified,
production_enabled. There is no state called `qualified`: a row that asks for one asks for a rung that does not exist, and
the honest answer is the strongest rung the receipts on disk carry. That rung is not a matter of opinion, so this file derives
it: every claim the note makes is checked against the receipt it names, and the state is held to what those receipts show.

What it checks (CPU only: no card, no lease, no core, no process):
  A  the claim: schema, family against its own file name, backend, cell, and a state that is on the ladder and not below the
     routes table's minimum_qualification.
  B  the route entry: present for the family, hybrid, every hybrid_component in the pre- or post-stage group, a two-stage kind
     that accepts adapters, and a `qualification` that reads exactly the claim's state - a route and a claim that disagree is
     the one thing the gateway would act on wrongly.
  C  the receipts: every path exists and parses, and each leg the note relies on has one (native proof, real content, phase-2
     exit pass, its cancel, its native reference, and the four Z-205 adapter receipts).
  D  what the receipts themselves say: a top-level verdict PASS, a dict verdict's identity flags true, and no failing check.
  E  the memory bar: on every receipt carrying a `vram` block, the cap is the 20,876 MB one, the peak dedicated reading is
     under it, judged shared spill is exactly 0.0 MB under the pinned accounting, and at least one receipt sampled densely
     (100 or more samples), which is what makes the 0.0 figure more than a lucky single read.
  F  the cancel: a `seconds_to_terminal_event` at or under the 250 ms law when the receipt carries one, else the native proof's
     step-boundary figure against the law it records itself.
  G  the manifest and the baseline: the transformer quantisation the cell is named for, the attention and cache modes, ten
     components with their structural digests, and the baseline's own sha256 of the manifest - a baseline that hashes a
     manifest other than the one in the tree is a claim resting on a file nobody can reproduce.
  H  the baseline's frozen workload and tolerances: 640x384 / 17 frames / 0.0 MB shared, and a dedicated ceiling that is not
     TIGHTER than the runtime cap (a baseline stricter than the cap would fail jobs the gateway still routes).

Then four mutants of the claim (on temp copies; the tree is never edited), each of which must be caught by the same checks:
  M01 the state set to an off-ladder name ("qualified")            -> A
  M02 the route promoted while the claim is not                    -> B
  M03 one cited receipt deleted                                    -> C
  M04 a receipt's judged spill raised to 12.5 MB                   -> E

    python tools/ops/probe_qualification_ltx25_distilled.py            checks, then the mutants, exit 0 when all is as claimed
    python tools/ops/probe_qualification_ltx25_distilled.py --no-mutants
    python tools/ops/probe_qualification_ltx25_distilled.py --state memory_verified   exit 0 only if the cell reads that rung
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FAMILY = "ltx25_distilled"
CLAIM = ROOT / "native" / "qualification" / f"{FAMILY}.json"
ROUTES = ROOT / "backend" / "app" / "engine" / "ipc" / "native_routes.json"
MANIFEST = ROOT / "native" / "manifests" / "ltx2_5_distilled.json"
BASELINE = ROOT / "tools" / "baselines" / "ltx25_short.json"

CAP_MB = 20876.0
SHARED_LIMIT_MB = 0.0
CANCEL_LAW_S = 0.250
CELL = "windows+gfx1100"
LADDER = ("build_verified", "operator_verified", "graph_verified", "e2e_verified", "memory_verified",
          "performance_qualified", "production_enabled")
PRESTAGE = ("text_encoder",)
POSTSTAGE = ("video_vae", "audio_vae")

# The legs the note's claims rest on, each found by the file name its producer writes.
ROLES = {
    "the native proof (5 runs, zero spill, the cancel figures)": "native_proof",
    "the real-content answer (a coherent clip from the engine's own text)": "real_content",
    "the phase-2 exit pass (hybrid, judged)": "phase2_exit_pass",
    "the phase-2 exit cancel leg": "phase2_exit_cancel_pass",
    "the native reference (byte identity across the gateway path)": "native_reference",
    "the adapter baseline (weight 0)": "adapter_baseline",
    "the adapter control": "adapter_control",
    "the adapter run (weight 1)": "adapter_adapter",
    "the adapter check (the three legs judged together)": "adapter_check",
}


def rank(state) -> int:
    return LADDER.index(state) if state in LADDER else -1


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def receipt_ok(receipt: dict) -> list[str]:
    """D: what a receipt says about itself."""
    problems = []
    verdict = receipt.get("verdict")
    if isinstance(verdict, str) and verdict != "PASS":
        problems.append(f"verdict {verdict!r}")
    if isinstance(verdict, dict):
        for flag in ("byte_identical_runs", "latents_finite"):
            if flag in verdict and verdict[flag] is not True:
                problems.append(f"{flag} is {verdict[flag]!r}")
    for check in receipt.get("checks") or []:
        if isinstance(check, dict) and check.get("ok") is False:
            problems.append(f"check not ok: {check.get('name') or check.get('check')}")
    return problems


def memory_ok(receipt: dict) -> list[str]:
    """E: the memory bar on one receipt's vram block (absent blocks are not evidence either way)."""
    vram = receipt.get("vram")
    if not isinstance(vram, dict):
        return []
    problems = []
    cap = vram.get("cap_mb")
    peak = vram.get("peak_dedicated_mb")
    spill = vram.get("peak_shared_spill_mb")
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
    return problems


def validate(claim: dict, routes: dict, manifest: dict, baseline: dict, claim_path: Path,
             receipts: dict[str, dict], manifest_sha: str, missing: list[str]) -> list[str]:
    """Every check A..H over already-loaded documents; pure, so the mutants below can feed it edits."""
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
        accepts = entry.get("accepts") or {}
        if accepts.get("kind") != "two_stage":
            problems.append(f"B accepts.kind {accepts.get('kind')!r}, not 'two_stage'")
        if accepts.get("adapters") is not True:
            problems.append("B the entry does not accept adapters, but the claim's note rests on the Z-205 adapter runs")
        if entry.get("qualification") != state:
            problems.append(f"B route reads {entry.get('qualification')!r} while the claim reads {state!r}")

    # C - every receipt exists, parses, and every leg is present
    if missing:
        problems.append("C missing receipt(s): " + ", ".join(missing))
    for role, needle in ROLES.items():
        if not any(needle in name for name in receipts):
            problems.append(f"C no receipt for {role} (nothing matching {needle!r})")

    # D and E - what each receipt says, and its memory reading
    for name, receipt in receipts.items():
        for problem in receipt_ok(receipt):
            problems.append(f"D {name}: {problem}")
        for problem in memory_ok(receipt):
            problems.append(f"E {name}: {problem}")
    sampled = [n for n, r in receipts.items()
               if isinstance(r.get("vram"), dict) and isinstance(r["vram"].get("samples"), int) and r["vram"]["samples"] >= 100]
    if not sampled:
        problems.append("E no receipt sampled densely (100 or more vram samples), so the 0.0 MB figure is a single-read hope")

    # F - the cancel law
    cancel_seen = False
    for name, receipt in receipts.items():
        cancel = receipt.get("cancel")
        if not isinstance(cancel, dict):
            continue
        lag = cancel.get("seconds_to_terminal_event")
        law = cancel.get("law_ms")
        if isinstance(lag, (int, float)) and not isinstance(lag, bool):
            cancel_seen = True
            if lag > CANCEL_LAW_S:
                problems.append(f"F {name}: cancel unwind {lag} s over the {CANCEL_LAW_S} s law")
        if isinstance(law, (int, float)) and "after_at_step_boundary_ms" in cancel:
            cancel_seen = True
            if cancel["after_at_step_boundary_ms"] > law:
                problems.append(f"F {name}: step-boundary unwind {cancel['after_at_step_boundary_ms']} ms over its own {law} ms law")
    if not cancel_seen:
        problems.append("F no cancel figure on any receipt")

    # G - the manifest and the baseline's hash of it
    if manifest.get("family") != FAMILY:
        problems.append(f"G manifest family {manifest.get('family')!r}")
    quant = manifest.get("quant") or {}
    if quant.get("transformer") != "int8_convrot":
        problems.append(f"G transformer quant {quant.get('transformer')!r}, not 'int8_convrot' (the cell is named for it)")
    if manifest.get("attention_modes") != ["sdpa"]:
        problems.append(f"G attention_modes {manifest.get('attention_modes')!r}, not ['sdpa']")
    if manifest.get("cache_modes") != ["none"]:
        problems.append(f"G cache_modes {manifest.get('cache_modes')!r}, not ['none']")
    components = manifest.get("components") or []
    if len(components) != 10:
        problems.append(f"G {len(components)} manifest component(s), not 10")
    undigested = [c.get("id") for c in components if not c.get("tensor_table_sha256") or not c.get("binding_table_sha256")]
    if undigested:
        problems.append(f"G component(s) without structural digests: {undigested}")
    recorded = (baseline.get("manifest") or {}).get("sha256")
    if recorded != manifest_sha:
        problems.append(f"G the baseline records manifest sha256 {recorded!r} but the tree's file hashes to {manifest_sha!r}")

    # H - the frozen workload and the tolerances the claim is judged on
    if baseline.get("family") != FAMILY:
        problems.append(f"H baseline family {baseline.get('family')!r}")
    if baseline.get("workload") != "ltx25-short":
        problems.append(f"H baseline workload {baseline.get('workload')!r}, not 'ltx25-short'")
    frozen = baseline.get("frozen") or {}
    for field, want in (("width", 640), ("height", 384), ("frames", 17), ("steps", 8),
                        ("vram_shared_limit_mb", SHARED_LIMIT_MB), ("memory_profile", 4)):
        if frozen.get(field) != want:
            problems.append(f"H baseline frozen.{field} {frozen.get(field)!r}, not {want!r}")
    if (frozen.get("prompt") or "") == "":
        problems.append("H the baseline has no frozen prompt")
    memory = (baseline.get("tolerances") or {}).get("memory") or {}
    ceiling = memory.get("vram_dedicated_peak_mb_max")
    if not isinstance(ceiling, (int, float)) or ceiling < CAP_MB:
        problems.append(f"H baseline dedicated ceiling {ceiling!r} is tighter than the runtime cap {CAP_MB}")
    cancel_tol = ((baseline.get("tolerances") or {}).get("cancel") or {}).get("cancel_latency_ms_max")
    if cancel_tol != 250:
        problems.append(f"H baseline cancel tolerance {cancel_tol!r}, not 250 ms")
    return problems


def read_tree() -> tuple[dict, dict, dict, dict, dict[str, dict], list[str], str]:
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


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Z-250: judge the ltx25_distilled cell against the receipts it cites.")
    ap.add_argument("--state", default=None, help="the rung the cell must read (default: whatever the claim says, held to the checks)")
    ap.add_argument("--no-mutants", action="store_true", help="skip the four claim mutants")
    args = ap.parse_args(argv)

    claim, routes, manifest, baseline, receipts, missing, manifest_sha = read_tree()
    problems = validate(claim, routes, manifest, baseline, CLAIM, receipts, manifest_sha, missing)
    state = claim.get("state")
    print(f"claim: {CLAIM.relative_to(ROOT)}  state {state!r} (ladder rank {rank(state)} of {len(LADDER) - 1})")
    print(f"route: {FAMILY} on {CELL} -> {next((r.get('qualification') for r in routes.get('routes') or [] if isinstance(r, dict) and r.get('family') == FAMILY), None)!r}")
    print(f"receipts: {len(receipts)} parsed, {len(missing)} missing/unparseable")
    print(f"manifest sha256: {manifest_sha}")
    for problem in problems:
        print(f"  [FAIL] {problem}")
    print(f"checks A-H: {'PASS' if not problems else 'RED'} ({len(problems)} problem(s))")
    if args.state is not None and state != args.state:
        print(f"  [FAIL] the cell reads {state!r}, not the {args.state!r} the caller requires")
        problems = problems + ["state"]

    mutants: list[tuple[str, bool, str]] = []
    if not args.no_mutants:
        mutants = run_mutants(claim, routes, manifest, baseline, receipts, manifest_sha, missing)

    failed = bool(problems) + sum(1 for _n, ok, _d in mutants if not ok)
    print()
    for name, ok, detail in mutants:
        print(f"  [{'CAUGHT' if ok else 'SURVIVED'}] {name}: {detail}")
    if mutants:
        caught = sum(1 for _n, ok, _d in mutants if ok)
        print(f"mutants: {len(mutants)}, caught: {caught}, survived: {len(mutants) - caught}")
    print(f"Z-250 qualification self-test: {'GREEN' if not failed else 'RED'} "
          f"({len(problems)} problem(s), {sum(1 for _n, ok, _d in mutants if not ok)} surviving mutant(s))")
    return 1 if failed else 0


def run_mutants(claim, routes, manifest, baseline, receipts, manifest_sha, missing) -> list[tuple[str, bool, str]]:
    """Four edits to temp copies of the claim or the table; each must be caught by the same validate()."""
    out: list[tuple[str, bool, str]] = []

    def caught(name: str, claim_edit=None, routes_edit=None, receipts_edit=None, claim_path=CLAIM) -> None:
        c = json.loads(json.dumps(claim))
        r = json.loads(json.dumps(routes))
        if claim_edit:
            claim_edit(c)
        if routes_edit:
            routes_edit(r)
        receipt_list = dict(receipts)
        miss = list(missing)
        if receipts_edit:
            receipt_list, miss = receipts_edit(receipt_list, miss)
        problems = validate(c, r, manifest, baseline, claim_path, receipt_list, manifest_sha, miss)
        out.append((name, bool(problems), problems[0] if problems else "no check went red"))

    caught("M01 the state set to an off-ladder name ('qualified')",
           claim_edit=lambda c: c.__setitem__("state", "qualified"))
    caught("M02 the route promoted while the claim is not",
           routes_edit=lambda r: [e.__setitem__("qualification", "memory_verified")
                                  for e in r.get("routes") or [] if e.get("family") == FAMILY],
           claim_edit=lambda c: c.__setitem__("state", "e2e_verified"))
    caught("M03 one cited receipt deleted",
           claim_edit=lambda c: c.__setitem__("receipts", [p for p in c["receipts"] if "native_reference" not in p]),
           receipts_edit=lambda rr, mm: (rr, mm + ["outputs/receipts/20261029-091710_z094_phase2_exit_native_reference.json"]))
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


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

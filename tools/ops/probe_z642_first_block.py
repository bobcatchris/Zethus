"""M458 Z-642: the Skip Steps first-block cache's door: the gateway's rule, the catalogue and the route's refusal.

The cache's builder, the consumer that read it in the Python H3 denoising loop and the job record's read-back (the old
sections A, B, F and H here, with their mutants) are deleted with the Python engine (handoff 2026-12-20). No route runs
a first-block cache now: what is pinned is the door a request passes on its way to that answer.

Rulings: Argon msg-459 (1) the Studio's Skip Steps control is Off or First Block for 10Eros (Spectrum is not built on this path,
so it is not offered); (11) the wire name is `first_block`; (6) a new request field carries its routing.job_inputs entry, its
refusal order and a probe showing a native or hybrid decision refusing it. msg-464: Z-642 proceeds as the letter says.

  C  the gateway (torch-free import): first_block on h3_eros is accepted; on h3_fl2va, h3_fasth3_omni and ltx25_distilled it is
     a 422 naming the family; a strength off the list is a 422; a strength without first_block is a 422; the request type
     refuses "spectrum"; none is accepted everywhere
  D  the catalogue: h3_eros publishes step_cache first_block and every other family publishes none
  E  the route: job_inputs carries step_cache; on each shipped route a first_block job is refused with a reason naming the
     step cache and the core dropping it; an off job is not refused
  G  mutants, each must turn a named check red
       G3 the gateway family set takes h3_fl2va
       G4 the gateway strength check removed
       G5 the route order drops step_cache

    python tools/ops/probe_z642_first_block.py
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from pydantic import ValidationError                           # noqa: E402
from app import main as gateway                                # noqa: E402
from app.engine import engine_bridge                           # noqa: E402
from app.engine.ipc import routing                             # noqa: E402

assert "torch" not in sys.modules, "the gateway side must stay torch-free"

MAIN_SRC = (ROOT / "backend" / "app" / "main.py").read_text(encoding="utf-8")
ENGINE_SRC = (ROOT / "backend" / "app" / "engine" / "engine_bridge.py").read_text(encoding="utf-8")
PASSED = 0
FAILED = 0


def check(ok: bool, label: str, detail: str = "") -> None:
    global PASSED, FAILED
    if ok:
        PASSED += 1
    else:
        FAILED += 1
    print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f"  -- {detail}" if detail else ""))


# -- C. the gateway ------------------------------------------------------------------------------------
def gate_cases(fn) -> dict:
    def outcome(family: str, **kw):
        try:
            fn(gateway.GenerateRequest(model_id=family, prompt="p", **kw), {"engine_family": family})
            return None
        except gateway.HTTPException as exc:
            assert exc.status_code == 422, exc.status_code
            return exc.detail
    return {
        "eros_first_block_accepted": outcome("h3_eros", step_cache="first_block") is None,
        "fl2va_refused": isinstance(outcome("h3_fl2va", step_cache="first_block"), str),
        "fasth3_refused": isinstance(outcome("h3_fasth3_omni", step_cache="first_block"), str),
        "distilled_refused": isinstance(outcome("ltx25_distilled", step_cache="first_block"), str),
        "listed_strength_accepted": outcome("h3_eros", step_cache="first_block", step_cache_strength=0.12) is None,
        "unlisted_strength_refused": isinstance(outcome("h3_eros", step_cache="first_block", step_cache_strength=0.5), str),
        "strength_without_first_block_refused": isinstance(outcome("h3_eros", step_cache_strength=0.12), str),
        "none_accepted_everywhere": outcome("h3_eros") is None and outcome("h3_fl2va") is None and outcome("ltx25_distilled") is None,
    }


C = gate_cases(gateway.check_step_cache)
check(C["eros_first_block_accepted"], "C first_block on h3_eros is accepted")
check(C["fl2va_refused"], "C first_block on h3_fl2va is a 422 (the family has no first-block path here)")
check(C["fasth3_refused"], "C first_block on h3_fasth3_omni is a 422")
check(C["distilled_refused"], "C first_block on ltx25_distilled is a 422")
check(C["listed_strength_accepted"], "C a listed strength (0.12) is accepted on h3_eros")
check(C["unlisted_strength_refused"], "C an unlisted strength (0.5) is a 422")
check(C["strength_without_first_block_refused"], "C a strength without first_block is a 422")
check(C["none_accepted_everywhere"], "C step_cache none is accepted on every family")
try:
    gateway.GenerateRequest(model_id="x", prompt="p", step_cache="spectrum")
    check(False, "C the request type refuses step_cache 'spectrum' (not offered on this path)")
except ValidationError:
    check(True, "C the request type refuses step_cache 'spectrum' (not offered on this path)")

# -- D. the catalogue ----------------------------------------------------------------------------------
rows = {row["family"]: row["features"].get("step_cache") for row in engine_bridge.family_catalog()}
check(rows.get("h3_eros") == "first_block", "D the catalogue publishes step_cache first_block for h3_eros")
check(all(v == "none" for k, v in rows.items() if k != "h3_eros") and len(rows) > 1,
      "D every other family publishes step_cache none", str({k: v for k, v in rows.items() if v != "none"}))

# -- E. the route --------------------------------------------------------------------------------------
shipped = json.loads((ROOT / "backend" / "app" / "engine" / "ipc" / "native_routes.json").read_text(encoding="utf-8"))
ENTRIES = list(shipped["routes"])


def route_refusals(job: dict) -> dict:
    inputs = routing.job_inputs(job)
    return {e["family"]: routing._refused_input(e, inputs) for e in ENTRIES}


on = route_refusals({"step_cache": "first_block"})
check(on and all(v is not None and v[0] == "step_cache" and "drop" in v[2] for v in on.values()),
      "E every shipped native route refuses a first_block job, with a reason naming the step cache and the core dropping it",
      str({k: (v[0] if v else None) for k, v in on.items()}))
off = route_refusals({"step_cache": "none"})
check(all(v is None for v in off.values()), "E a step_cache none job is not refused by any shipped route",
      str({k: v for k, v in off.items() if v is not None}))
check(routing.job_inputs({"step_cache": "first_block"})["step_cache"] == "first_block"
      and routing.job_inputs({})["step_cache"] == "none",
      "E job_inputs carries step_cache (first_block as sent, none when absent)")
check(not hasattr(engine_bridge, "step_cache_record") and not hasattr(engine_bridge, "_apply_step_cache"),
      "RECORDED, unqualified: no route runs a first-block cache (the builder, the H3 loop's consumer and the record are deleted)")

# -- G. mutants ----------------------------------------------------------------------------------------
def mutant(label: str, ok_now: bool) -> None:
    check(not ok_now, f"G mutant {label}: caught")


def one(text: str, anchor: str, replacement: str) -> str:
    assert text.count(anchor) == 1, f"anchor not unique: {anchor[:60]!r}"
    return text.replace(anchor, replacement, 1)


# G3 the gateway family set takes h3_fl2va
saved_families = gateway.STEP_CACHE_FIRST_BLOCK_FAMILIES
gateway.STEP_CACHE_FIRST_BLOCK_FAMILIES = frozenset({"h3_eros", "h3_fl2va"})
try:
    g3 = gate_cases(gateway.check_step_cache)
finally:
    gateway.STEP_CACHE_FIRST_BLOCK_FAMILIES = saved_families
mutant("G3 the gateway family set takes h3_fl2va", all(g3.values()))

# G4 the gateway strength check removed (source of the real function, with its anchor)
fn_source = next(ast.get_source_segment(MAIN_SRC, node) for node in ast.parse(MAIN_SRC).body
                 if isinstance(node, ast.FunctionDef) and node.name == "check_step_cache")
g4_source = one(fn_source, "    if req.step_cache_strength is not None and round(req.step_cache_strength, 2) not in STEP_CACHE_STRENGTHS:",
                "    if False:")
g4_ns = {"HTTPException": gateway.HTTPException, "GenerateRequest": gateway.GenerateRequest,
         "STEP_CACHE_FIRST_BLOCK_FAMILIES": gateway.STEP_CACHE_FIRST_BLOCK_FAMILIES,
         "STEP_CACHE_STRENGTHS": gateway.STEP_CACHE_STRENGTHS}
exec(compile(g4_source, "check_step_cache(mutant)", "exec"), g4_ns)
mutant("G4 the gateway strength check removed", all(gate_cases(g4_ns["check_step_cache"]).values()))

# G5 the route order drops step_cache
saved_order = {k: v for k, v in routing.ROUTE_INPUT_ORDER.items()}
for kind in list(routing.ROUTE_INPUT_ORDER):
    routing.ROUTE_INPUT_ORDER[kind] = tuple(n for n in routing.ROUTE_INPUT_ORDER[kind] if n != "step_cache")
try:
    g5_on = route_refusals({"step_cache": "first_block"})
finally:
    routing.ROUTE_INPUT_ORDER.update(saved_order)
mutant("G5 the route order drops step_cache", bool(g5_on) and all(v is not None and v[0] == "step_cache" for v in g5_on.values()))

# the real code is untouched by the mutants
check(all(gate_cases(gateway.check_step_cache).values()), "the real gate is unchanged after the mutants")

print(f"\n{PASSED} of {PASSED + FAILED} hold, {FAILED} failing")
sys.exit(1 if FAILED else 0)

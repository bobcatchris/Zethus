"""M458 Z-642: the Skip Steps first-block cache reaches the H3 denoising loop, and the gateway refuses it where it does not run.

Rulings: Argon msg-459 (1) the Studio's Skip Steps control is Off or First Block for 10Eros (Spectrum is not built on this path,
so it is not offered); (11) the wire name is `first_block`; (6) a new request field carries its routing.job_inputs entry, its
refusal order and a probe showing a native or hybrid decision refusing it. msg-464: Z-642 proceeds as the letter says.

  A  the builder (models/minimax_h3/step_cache.py, pure Python): none gives None; first_block gives the handler's default
     threshold 0.08 and a start step at 25 % of the steps; a listed strength is taken; an unlisted strength, a strength with
     none, and a kind this path does not build are refused
  B  the consumer: the pipeline's own wrapper (first_block_cache.py, torch on CPU) reads the object the builder makes, computes
     before its start step, and skips a repeated signature after it, counted on the object
  C  the gateway (torch-free import): first_block on h3_eros is accepted; on h3_fl2va, h3_fasth3_omni and ltx25_distilled it is
     a 422 naming the family; a strength off the list is a 422; a strength without first_block is a 422; the request type
     refuses "spectrum"; none is accepted everywhere
  D  the catalogue: h3_eros publishes step_cache first_block and every other family publishes none
  E  the route: job_inputs carries step_cache; on each shipped route a first_block job is refused with a reason naming the
     step cache and the core dropping it; an off job is not refused
  F  the bridge and the job record (text pins): the H3 branch sets transformer.cache before its generate; the helper sets it
     from the job; the job record carries step_cache and its strength; generate calls check_step_cache
  G  mutants, each must turn a named check red
       G1 none gives an object            G2 the start step at 50 % not 25 %
       G3 the gateway family set takes h3_fl2va
       G4 the gateway strength check removed
       G5 the route order drops step_cache
       G6 the bridge call removed
       G7 the catalogue publishes first_block for every family

    python tools/ops/probe_z642_first_block.py
"""
from __future__ import annotations

import ast
import importlib.util
import json
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from pydantic import ValidationError                           # noqa: E402
from app import main as gateway                                # noqa: E402
from app.engine import engine_bridge                           # noqa: E402
from app.engine.ipc import routing                             # noqa: E402

assert "torch" not in sys.modules, "the gateway side must stay torch-free"

STEP_PATH = ROOT / "backend" / "engine" / "models" / "minimax_h3" / "step_cache.py"
FBC_PATH = ROOT / "backend" / "engine" / "models" / "minimax_h3" / "first_block_cache.py"
STEP_SRC = STEP_PATH.read_text(encoding="utf-8")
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


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def module_from_text(name: str, text: str):
    module = types.ModuleType(name)
    sys.modules[name] = module
    exec(compile(text, name, "exec"), module.__dict__)
    return module


SC = load_module("z642_step_cache", STEP_PATH)


def refused(fn) -> bool:
    try:
        fn()
        return False
    except ValueError:
        return True


# -- A. the builder -----------------------------------------------------------------------------------
def builder_cases(sc) -> dict:
    out = {}
    out["none_is_none"] = sc.build_step_cache(None, 8) is None and sc.build_step_cache("none", 8) is None
    o = sc.build_step_cache("first_block", 8)
    out["default_threshold_and_start"] = (o is not None and o.cache_type == "first_block" and o.threshold == 0.08
                                          and o.start_step == 2 and o.skipped_steps == 0)
    out["start_is_25_percent"] = sc.build_step_cache("first_block", 30).start_step == 8 and sc.build_step_cache("first_block", 1).start_step == 1
    out["listed_strength_taken"] = sc.build_step_cache("first_block", 8, 0.12).threshold == 0.12
    out["unlisted_strength_refused"] = refused(lambda: sc.build_step_cache("first_block", 8, 0.5))
    out["strength_without_first_block_refused"] = refused(lambda: sc.build_step_cache("none", 8, 0.12))
    out["spectrum_refused"] = refused(lambda: sc.build_step_cache("spectrum", 8))
    return out


A = builder_cases(SC)
check(A["none_is_none"], "A none (and no value) gives no cache object")
check(A["default_threshold_and_start"], "A first_block gives the handler's default threshold 0.08, a start step of 2 for 8 steps, zero skips")
check(A["start_is_25_percent"], "A the start step is 25 % of the steps (8 steps: step 2; 30 steps: step 8; 1 step: step 1)")
check(A["listed_strength_taken"], "A a listed strength (0.12) is taken as the threshold")
check(A["unlisted_strength_refused"], "A an unlisted strength (0.5) is refused, never run as if applied")
check(A["strength_without_first_block_refused"], "A a strength with step_cache none is refused")
check(A["spectrum_refused"], "A a kind this path does not build (spectrum) is refused")

# -- B. the consumer -----------------------------------------------------------------------------------
check("torch" not in sys.modules, "B (before the consumer loads) the gateway import left torch out")
import torch                                                    # noqa: E402  (the consumer is torch code; CPU only here)
FBC = load_module("z642_first_block_cache", FBC_PATH)
obj = SC.build_step_cache("first_block", 8, 0.12)
wrapper = FBC.MiniMaxH3FirstBlockCache(obj)
check(wrapper.threshold == 0.12 and wrapper.start_step == 2,
      "B the pipeline's wrapper reads threshold 0.12 and start step 2 from the object the builder makes")
wrapper.begin_step(0)
sig = torch.ones(4)
check(wrapper.should_compute(sig) is True, "B step 0 computes (before the start step, nothing is skipped)")
head = wrapper.capture_head_output(torch.full((4,), 2.0))
wrapper.store_tail_residual(torch.full((4,), 3.0), head)
wrapper.begin_step(3)
computed = wrapper.should_compute(sig)
check(computed is False and obj.skipped_steps == 1,
      "B a repeated signature after the start step is skipped, and the skip is counted on the object",
      f"computed={computed} skipped={obj.skipped_steps}")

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

# -- F. the bridge and the job record (text pins) -------------------------------------------------------
H3_BRANCH = 'if family in ("h3_eros", "h3_fl2va", "h3_fasth3_omni") or family.startswith("h3_"):'
CALL = "_apply_step_cache(pipeline, job, steps)"
SETTER = 'pipeline.transformer.cache = build_step_cache(job.get("step_cache"), steps, None if strength is None else float(strength))'
CAP = '"features": {"step_cache": "first_block" if key == "h3_eros" else "none"}}'


def pins(engine: str, main: str) -> dict:
    i = engine.find(H3_BRANCH)
    j = engine.find(CALL, i) if i >= 0 else -1
    k = engine.find("result = pipeline.generate(", i) if i >= 0 else -1
    return {
        "the H3 branch sets the cache before its generate": i >= 0 and j > i and k > j and engine.count(CALL) == 1,
        "the helper sets transformer.cache from the job (None when none)": engine.count(SETTER) == 1,
        "the catalogue publishes first_block for h3_eros only": engine.count(CAP) == 1,
        "the job record carries step_cache and its strength": '"step_cache": req.step_cache,' in main
                                                             and '"step_cache_strength": req.step_cache_strength' in main,
        "generate refuses through check_step_cache": main.count("check_step_cache(req, entry)") == 1,
    }


F = pins(ENGINE_SRC, MAIN_SRC)
for label, ok in F.items():
    check(ok, f"F pin: {label}")

# -- H. the read-back (Z-642): what the cache the job ran with reports, from the object, never the request ---
def read_back_pins(engine: str) -> dict:
    return {
        "the H3 branch reads the cache object after its generate":
            engine.count('step_cache_record(getattr(pipeline.transformer, "cache", None))') == 1,
        "the H3 result carries the read-back":
            engine.count('"notes": list(stage.get("notes") or []),\n                    **step_record, **(cont_record or {})})') == 1,
        "feature_outcome copies the read-back keys when a family reports them":
            engine.count("        if key in gen:\n            outcome[key] = gen[key]") == 1,
    }


H_NONE = {"step_cache_applied": "none", "step_cache_threshold": None, "step_cache_skipped_steps": 0}
check(engine_bridge.step_cache_record(None) == H_NONE,
      "H1 a job with no cache object reads none, threshold null and 0 skipped (the request is not the record)")
H_CACHE = SC.build_step_cache("first_block", 8, 0.12)
H_CACHE.skipped_steps = 3
H_REC = engine_bridge.step_cache_record(H_CACHE)
check(H_REC == {"step_cache_applied": "first_block", "step_cache_threshold": 0.12, "step_cache_skipped_steps": 3},
      "H2 a first_block cache reads back its kind, its threshold and the count it skipped")
H_OUT = engine_bridge.feature_outcome("h3_eros", {"step_cache": "first_block", "step_cache_strength": 0.12}, dict(H_REC))
check(all(H_OUT.get(k) == v for k, v in H_REC.items()),
      "H3 feature_outcome carries the read-back into the job's result.features")
H_ABS = engine_bridge.feature_outcome("h3_eros", {"step_cache": "first_block"}, {})
check(not any(k in H_ABS for k in H_REC),
      "H4 a result that reports no read-back gets no step_cache keys (absent stays absent)")
for label, ok in read_back_pins(ENGINE_SRC).items():
    check(ok, f"H pin: {label}")

# -- G. mutants ----------------------------------------------------------------------------------------
def mutant(label: str, ok_now: bool) -> None:
    check(not ok_now, f"G mutant {label}: caught")


def one(text: str, anchor: str, replacement: str) -> str:
    assert text.count(anchor) == 1, f"anchor not unique: {anchor[:60]!r}"
    return text.replace(anchor, replacement, 1)


# G1 none gives an object (builder)
g1_text = one(STEP_SRC, '        return None\n    if kind != "first_block":',
              '        return FirstBlockStepCache(cache_type="first_block", threshold=0.08, start_step=1)\n    if kind != "first_block":')
g1 = module_from_text("z642_step_cache_g1", g1_text)
mutant("G1 none gives an object", all(builder_cases(g1).values()))

# G2 the start step at 50 %
g2_text = one(STEP_SRC, "START_STEP_PERCENT = 25", "START_STEP_PERCENT = 50")
g2 = module_from_text("z642_step_cache_g2", g2_text)
mutant("G2 the start step at 50 % not 25 %", all(builder_cases(g2).values()))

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

# G6 the bridge call removed
mutant("G6 the bridge call removed", all(pins(ENGINE_SRC.replace(CALL, "pass"), MAIN_SRC).values()))

# G7 the catalogue publishes first_block for every family
mutant("G7 the catalogue publishes first_block for every family",
       all(pins(ENGINE_SRC.replace(CAP, '"features": {"step_cache": "first_block"}}'), MAIN_SRC).values()))

# G8 the H3 result drops the read-back
assert ENGINE_SRC.count('\n                    **step_record, **(cont_record or {})})') == 1, "anchor not unique in engine_bridge: the H3 result"
mutant("G8 the H3 result drops the read-back",
       all(read_back_pins(ENGINE_SRC.replace('\n                    **step_record, **(cont_record or {})})', '\n                    **(cont_record or {})})')).values()))

# G9 feature_outcome drops the copy
mutant("G9 feature_outcome drops the read-back copy",
       all(read_back_pins(one(ENGINE_SRC, "            outcome[key] = gen[key]", "            pass")).values()))

# G10 the record answers from the request, not the object: a job with no cache object reads first_block
g10_src = one(ENGINE_SRC, 'return {"step_cache_applied": "none", "step_cache_threshold": None, "step_cache_skipped_steps": 0}',
              'return {"step_cache_applied": "first_block", "step_cache_threshold": 0.08, "step_cache_skipped_steps": 1}')
g10_fn_src = next(ast.get_source_segment(g10_src, node) for node in ast.parse(g10_src).body
                  if isinstance(node, ast.FunctionDef) and node.name == "step_cache_record")
g10_ns = {}
exec(compile(g10_fn_src, "step_cache_record(mutant)", "exec"), g10_ns)
mutant("G10 a job with no cache object reads first_block", g10_ns["step_cache_record"](None) == H_NONE)

# G11 the silent drop: the bridge ignores the job's step_cache, so a field the gateway accepts never reaches the cache
mutant("G11 the bridge ignores the job's step_cache (silent drop)",
       all(pins(ENGINE_SRC.replace(SETTER, 'pipeline.transformer.cache = build_step_cache("none", steps, None)'), MAIN_SRC).values()))

# the real code is untouched by the mutants
check(all(gate_cases(gateway.check_step_cache).values()) and all(builder_cases(SC).values()),
      "the real builder and gate are unchanged after the mutants")

print(f"\n{PASSED} of {PASSED + FAILED} hold, {FAILED} failing")
sys.exit(1 if FAILED else 0)

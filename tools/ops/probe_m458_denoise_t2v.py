"""M458 Z-644: a denoise below 1.0 on text-to-video is refused at the gateway on ltx25_uncensored (CPU, torch-free).

Static and CPU-only: it calls ``gateway.check_denoise`` with entries and never builds a job, a worker or a model.
Rulings: Argon msg-459 (2) "On text-to-video, denoise below 1.0 on this family is refused at the gateway with a 422
naming that denoise needs an input image here"; msg-464 adds ltx23_uncensored (the same ltx2 pipeline, the same
first-frame strength). Narrow scope: the two uncensored LTX families, no other.

  A  ltx25_uncensored, text-to-video, denoise 0.5 -> 422 whose text names the denoise and "needs an input image here"
  A2 ltx23_uncensored, text-to-video, denoise 0.5 -> the same 422 (msg-464)
  B  ltx25_uncensored, text-to-video, denoise 1.0 (the default) -> accepted
  C  the two uncensored families, a start picture (image_b64 or image_path), denoise 0.5 -> accepted
  D  ltx25_uncensored, text-to-video, denoise 0.0 (the boundary) -> 422
  E  the other families take denoise 0.5 on text-to-video -> accepted (narrow scope: the two uncensored LTX families only)
  F  the request type refuses denoise 1.5 and -0.1 (the Studio slider is 0 to 1)
  G  chain pins (text, not an execution): engine_bridge hands the denoise to input_video_strength on the ltx call;
     ltx2 builds the first-frame entry from input_video_strength; the G force resets denoising_strength only
  H  mutants: each must be caught by at least one case or pin
       H1 the family set emptied           H2 the family guard removed
       H3 the picture guard removed        H4 the threshold moved from >= 1.0 to > 1.0
       H5 engine_bridge passes 1.0 to input_video_strength
       H6 the G force also resets input_video_strength

    python tools/ops/probe_m458_denoise_t2v.py
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from pydantic import ValidationError                           # noqa: E402
from app import main as gateway                                # noqa: E402

assert "torch" not in sys.modules, "the gateway side must stay torch-free"

PNG = "data:image/png;base64,AA"
OTHERS = ("ltx25_distilled", "ltx23_distilled", "wan22", "h3_fasth3_omni")
MAIN_SRC = (ROOT / "backend" / "app" / "main.py").read_text(encoding="utf-8")
BRIDGE_SRC = (ROOT / "backend" / "app" / "engine" / "engine_bridge.py").read_text(encoding="utf-8")
LTX2_SRC = (ROOT / "backend" / "engine" / "models" / "ltx2" / "ltx2.py").read_text(encoding="utf-8")

BRIDGE_LTX_CALL = "input_video_strength=(1.0 if cont is not None else denoise_strength_val),   # the prefix is the source: full conditioning\n                denoising_strength=denoise_strength_val, masking_strength=0.0,"
LTX2_FIRST_FRAME = 'entry = (image_start, _to_latent_index(0, latent_stride), input_video_strength, "lanczos")'
LTX2_FORCE = '        if "G" not in video_prompt_type:\n            denoising_strength = 1.0\n'

passed = 0
failed = 0


def check(ok: bool, label: str, detail: str = "") -> None:
    global passed, failed
    if ok:
        passed += 1
    else:
        failed += 1
    print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f"  -- {detail}" if detail else ""))


def req(model_id: str, **kw):
    body = {"model_id": model_id, "prompt": "p"}
    body.update(kw)
    return gateway.GenerateRequest(**body)


def outcome(fn, family: str, **kw):
    """None when the check accepts the request, else the 422's detail text."""
    try:
        fn(req(family, **kw), {"engine_family": family})
        return None
    except gateway.HTTPException as exc:
        assert exc.status_code == 422, exc.status_code
        return exc.detail


def run(fn) -> dict:
    out = {
        "A": outcome(fn, "ltx25_uncensored", denoising_strength=0.5),
        "A2": outcome(fn, "ltx23_uncensored", denoising_strength=0.5),
        "B": outcome(fn, "ltx25_uncensored"),
        "B2": outcome(fn, "ltx25_uncensored", denoising_strength=1.0),
        "C1": outcome(fn, "ltx25_uncensored", denoising_strength=0.5, image_b64=PNG),
        "C2": outcome(fn, "ltx25_uncensored", denoising_strength=0.5, image_path="ltx/start.png"),
        "C3": outcome(fn, "ltx23_uncensored", denoising_strength=0.5, image_b64=PNG),
        "D": outcome(fn, "ltx25_uncensored", denoising_strength=0.0),
    }
    out["E"] = {fam: outcome(fn, fam, denoising_strength=0.5) for fam in OTHERS}
    return out


def verdicts(out: dict) -> dict:
    return {
        "A": isinstance(out["A"], str) and "denoise 0.5 needs an input image here" in out["A"]
             and "ltx25_uncensored" in out["A"],
        "A2": isinstance(out["A2"], str) and "denoise 0.5 needs an input image here" in out["A2"]
              and "ltx23_uncensored" in out["A2"],
        "B": out["B"] is None and out["B2"] is None,
        "C": out["C1"] is None and out["C2"] is None and out["C3"] is None,
        "D": isinstance(out["D"], str) and "denoise 0 needs an input image here" in out["D"],
        "E": all(v is None for v in out["E"].values()),
    }


def chain_pins(bridge_text: str, ltx2_text: str) -> dict:
    return {
        "bridge hands the denoise to input_video_strength on the ltx call": bridge_text.count(BRIDGE_LTX_CALL) == 1,
        "ltx2 builds the first-frame entry from input_video_strength": ltx2_text.count(LTX2_FIRST_FRAME) == 1,
        "the G force resets denoising_strength only; nothing sets input_video_strength to a constant":
            ltx2_text.count(LTX2_FORCE) == 1 and "input_video_strength = 1.0" not in ltx2_text,
    }


def check_denoise_source() -> str:
    for node in ast.parse(MAIN_SRC).body:
        if isinstance(node, ast.FunctionDef) and node.name == "check_denoise":
            return ast.get_source_segment(MAIN_SRC, node)
    raise SystemExit("check_denoise is not in backend/app/main.py")


def compiled(source: str):
    ns = {"HTTPException": gateway.HTTPException, "GenerateRequest": gateway.GenerateRequest,
          "DENOISE_NEEDS_INPUT_IMAGE": gateway.DENOISE_NEEDS_INPUT_IMAGE}
    exec(compile(source, "check_denoise(mutant)", "exec"), ns)
    return ns["check_denoise"]


# -- A through E: the real check ----------------------------------------------------------------------
REAL = run(gateway.check_denoise)
V = verdicts(REAL)
check(V["A"], "A ltx25_uncensored, text-to-video, denoise 0.5 refused with a 422 naming 'needs an input image here'",
      str(REAL["A"]))
check(V["A2"], "A2 ltx23_uncensored, text-to-video, denoise 0.5 refused with the same 422 (msg-464)", str(REAL["A2"]))
check(V["B"], "B ltx25_uncensored, text-to-video, denoise 1.0 and the default accepted", str((REAL["B"], REAL["B2"])))
check(V["C"], "C the uncensored pair with a start picture (image_b64 or image_path), denoise 0.5 accepted",
      str((REAL["C1"], REAL["C2"], REAL["C3"])))
check(V["D"], "D ltx25_uncensored, text-to-video, denoise 0.0 refused (the boundary)", str(REAL["D"]))
check(V["E"], "E the other families take denoise 0.5 on text-to-video (narrow scope: no other family)", str(REAL["E"]))

# -- F. the request type's own range -------------------------------------------------------------------
for bad in (1.5, -0.1):
    try:
        req("ltx25_uncensored", denoising_strength=bad)
        check(False, f"F the request type refuses denoise {bad}")
    except ValidationError:
        check(True, f"F the request type refuses denoise {bad}")

# -- G. chain pins -------------------------------------------------------------------------------------
pins = chain_pins(BRIDGE_SRC, LTX2_SRC)
for label, ok in pins.items():
    check(ok, f"G pin: {label}")

# -- H. mutants ----------------------------------------------------------------------------------------
def mutant(label: str, fn) -> None:
    v = verdicts(run(fn))
    caught = not all(v.values())
    check(caught, f"H mutant {label}: caught", f"verdicts {v}")


ANCHOR_IMAGE = "    if req.image_b64 or req.image_path:\n        return\n"
ANCHOR_FAMILY = "family not in DENOISE_NEEDS_INPUT_IMAGE or "
ANCHOR_THRESHOLD = "req.denoising_strength >= 1.0"
source = check_denoise_source()
for anchor in (ANCHOR_IMAGE, ANCHOR_FAMILY, ANCHOR_THRESHOLD):
    assert source.count(anchor) == 1, f"anchor not unique in check_denoise: {anchor!r}"

saved = gateway.DENOISE_NEEDS_INPUT_IMAGE
gateway.DENOISE_NEEDS_INPUT_IMAGE = frozenset()
try:
    mutant("H1 the family set emptied", gateway.check_denoise)
finally:
    gateway.DENOISE_NEEDS_INPUT_IMAGE = saved
mutant("H2 the family guard removed", compiled(source.replace(ANCHOR_FAMILY, "")))
mutant("H3 the picture guard removed", compiled(source.replace(ANCHOR_IMAGE, "")))
mutant("H4 the threshold moved from >= 1.0 to > 1.0",
       compiled(source.replace(ANCHOR_THRESHOLD, "req.denoising_strength > 1.0")))

assert BRIDGE_SRC.count(BRIDGE_LTX_CALL) == 1, "anchor not unique in engine_bridge: the ltx call"
pins_h5 = chain_pins(BRIDGE_SRC.replace(BRIDGE_LTX_CALL, BRIDGE_LTX_CALL.replace(
    "input_video_strength=(1.0 if cont is not None else denoise_strength_val)", "input_video_strength=1.0")), LTX2_SRC)
check(not all(pins_h5.values()), "H mutant H5 engine_bridge passes 1.0 to input_video_strength: caught",
      str(pins_h5))
pins_h6 = chain_pins(BRIDGE_SRC, LTX2_SRC.replace(LTX2_FORCE, LTX2_FORCE + "            input_video_strength = 1.0\n"))
check(not all(pins_h6.values()), "H mutant H6 the G force also resets input_video_strength: caught", str(pins_h6))

# the real function is untouched by the mutants
check(verdicts(run(gateway.check_denoise)) == V, "the real check is unchanged after the mutants")

print(f"\n{passed} of {passed + failed} hold, {failed} failing")
sys.exit(1 if failed else 0)

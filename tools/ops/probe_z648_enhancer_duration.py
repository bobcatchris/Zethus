"""M458 Z-648: the Prompt+ writer is told the clip's length, the Zethus way, and only a video family is told it.

Rulings: Argon msg-467 (Z-648: enhancer duration and family methodology; fixtures for two families at two durations show
both differences). The methodology is ZCode-2's reference, section 7 (wgp.py:6965-6966): the job's video seconds at two
decimals, trailing zeros stripped, appended as "The video duration is N seconds. Keep the described action within this
duration." when the family template carries no {{duration_seconds}} placeholder (the Zethus family texts carry none).

  A  the sentence: duration_sentence writes the seconds at two decimals with trailing zeros stripped; a missing, zero,
     negative, unreadable, NaN or infinite length writes nothing
  B  the length: prompt_video_seconds gives the snapped frame count over the family's fps for every video family (the grid
     the pipeline renders, 122 is off the grid for some families); a missing frame count takes the family's smallest clip;
     an image family gives None
  C  the wiring (the vendored generate_cinematic_prompt is replaced by a recorder): _write hands the sentence over, and
     rewrite passes the length for a video family and drops it for an image family
  D  the fixture: two families at two durations, run through rewrite and _write with the vendored merge applied to what
     the writer receives: the system prompts differ by family and by duration, the two durations of one family differ only
     in the sentence, and an image family carries no sentence
  E  the endpoint: EnhanceRequest takes duration_seconds (positive, at most 120); the endpoint, the worker and the bridge carry it
  F  mutants, each must turn a named check red

    python tools/ops/probe_z648_enhancer_duration.py
"""
from __future__ import annotations

import ast
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from pydantic import ValidationError                                  # noqa: E402
from app import main as gateway                                       # noqa: E402
from app.engine import engine_bridge                                  # noqa: E402
from app.engine import prompt_plus                                    # noqa: E402

assert "torch" not in sys.modules, "the gateway side must stay torch-free"

sys.path.insert(0, str(ROOT / "backend" / "engine"))
import shared.prompt_enhancer.prompt_enhance_utils as peu             # noqa: E402

PP_PATH = ROOT / "backend" / "app" / "engine" / "prompt_plus.py"
EB_PATH = ROOT / "backend" / "app" / "engine" / "engine_bridge.py"
WK_PATH = ROOT / "backend" / "app" / "engine" / "worker.py"
MN_PATH = ROOT / "backend" / "app" / "main.py"
PP_SRC = PP_PATH.read_text(encoding="utf-8")
EB_SRC = EB_PATH.read_text(encoding="utf-8")
WK_SRC = WK_PATH.read_text(encoding="utf-8")
MN_SRC = MN_PATH.read_text(encoding="utf-8")
PASSED = 0
FAILED = 0


def check(ok: bool, label: str, detail: str = "") -> None:
    global PASSED, FAILED
    if ok:
        PASSED += 1
        print(f"  ok    {label}")
    else:
        FAILED += 1
        print(f"  FAIL  {label}" + (f"  [{detail}]" if detail else ""))


def sentence_for(text: str) -> str:
    return f"\n\nThe video duration is {text} seconds. Keep the described action within this duration."


VIDEO = sorted(f for f, s in engine_bridge.FAMILY_SPECS.items() if s.get("kind") == "video")
IMAGE = sorted(f for f, s in engine_bridge.FAMILY_SPECS.items() if s.get("kind") != "video")


def expected_seconds(family: str, frames) -> float | None:
    """The clip length the render writes: the family's snapped frame count over its fps (None for an image family)."""
    spec = engine_bridge.FAMILY_SPECS[family]
    fps = float(spec.get("fps") or 0.0)
    if spec.get("kind") != "video" or fps <= 0:
        return None
    return round(engine_bridge.snap_frames(family, frames) / fps, 3)


class _Tok:
    """A stand-in language model: the wiring only reads its tokenizer attribute."""
    _prompt_enhancer_tokenizer = None


# -- the probes, as functions that answer True or False, so the mutants can run the same checks ----------------

def sentence_holds(fn) -> bool:
    try:
        return (fn(5) == sentence_for("5")
                and fn(10) == sentence_for("10")
                and fn(2.5) == sentence_for("2.5")
                and fn(5.0416) == sentence_for("5.04")
                and all(fn(v) == "" for v in (None, 0, -3, "x", float("nan"), float("inf"))))
    except Exception:
        return False


def length_holds(fn) -> bool:
    try:
        for fam in VIDEO:
            for frames in (122, 121, None):
                if fn(fam, {"frames": frames}) != expected_seconds(fam, frames):
                    return False
        for fam in IMAGE:
            if fn(fam, {"frames": 122}) is not None or fn(fam, {}) is not None:
                return False
        return True
    except Exception:
        return False


def gate_holds(src: str) -> bool:
    """The kind gate on its own: a family the table calls an image is never given a length, even with a non-zero fps
    (every shipped image family publishes fps 0.0, so the table alone cannot tell the gate from the fps guard)."""
    table = {"img_probe": {"kind": "image", "fps": 24.0}, "vid_probe": {"kind": "video", "fps": 24.0}}
    try:
        fn = function_from(src, "prompt_video_seconds", {"FAMILY_SPECS": table, "snap_frames": lambda fam, f: 121})
        return fn("img_probe", {"frames": 121}) is None and fn("vid_probe", {"frames": 121}) == round(121 / 24.0, 3)
    except Exception:
        return False


def wiring_holds(mod) -> bool:
    obs: dict = {}
    saved_gen = peu.generate_cinematic_prompt

    def recorder(*args, **kwargs):
        obs.setdefault("kwargs", []).append(kwargs)
        return ["A clean prompt for the writer."]

    peu.generate_cinematic_prompt = recorder
    try:
        mod._write(_Tok(), "a cat", 42, "INSTR", video_prompt=True, duration_seconds=5)
        write_five = obs["kwargs"][-1].get("duration_instructions")
        mod._write(_Tok(), "a cat", 42, "INSTR", video_prompt=True)
        write_none = obs["kwargs"][-1].get("duration_instructions")
    except Exception:
        return False
    finally:
        peu.generate_cinematic_prompt = saved_gen

    seen: dict = {}
    saved_load, saved_write = mod._load, mod._write

    def fake_load(with_vision: bool = False):
        return (_Tok(), None, None)

    def fake_write(model, prompt, seed, instruction_text, cancel_flag=None, on_progress=None, video_prompt=False,
                   image_caption_model=None, image=None, duration_seconds=None):
        seen["duration"] = duration_seconds
        return "x"

    mod._load, mod._write = fake_load, fake_write
    try:
        mod.rewrite("a cat", 1, family="h3_fl2va", kind="video", duration_seconds=5)
        rewrite_video = seen.get("duration")
        mod.rewrite("a cat", 1, family="krea2_turbo", kind="image", duration_seconds=5)
        rewrite_image = seen.get("duration", "unset")
    except Exception:
        return False
    finally:
        mod._load, mod._write = saved_load, saved_write
    return (write_five == sentence_for("5") and write_none == ""
            and rewrite_video == 5 and rewrite_image is None)


def load_module(src: str):
    mod = types.ModuleType("prompt_plus_under_test")
    mod.__file__ = str(PP_PATH)
    exec(compile(src, str(PP_PATH), "exec"), mod.__dict__)
    return mod


def function_from(src: str, name: str, namespace: dict):
    tree = ast.parse(src)
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    body = ast.get_source_segment(src, node)
    exec(compile(body, f"{name}(under test)", "exec"), namespace)
    return namespace[name]


def pins_hold(src_eb: str, src_wk: str, src_mn: str) -> bool:
    return ('"duration_seconds": req.duration_seconds,' in src_mn
            and "le=120.0" in src_mn
            and 'duration_seconds=job.get("duration_seconds")' in src_wk
            and "duration_seconds=prompt_video_seconds(family, job))" in src_eb)


def refuses(value) -> bool:
    try:
        gateway.EnhanceRequest(prompt="x", duration_seconds=value)
    except ValidationError:
        return True
    return False


def system_via_rewrite(family: str, frames) -> str:
    """The system prompt the writer receives, built the way the job builds it: the bridge's length, rewrite, _write, and the
    vendored merge applied to the instruction and the sentence the writer is handed (vendored generate_cinematic_prompt
    line 364)."""
    got: dict = {}

    def recorder(*args, **kwargs):
        sentence = kwargs.get("duration_instructions", "") if kwargs.get("inject_duration", True) else ""
        got["system"] = peu._merge_prompt_enhancer_system_prompt(
            _Tok(), kwargs["prompt_enhancer_instructions"], "", False, False, sentence)
        return ["A clean prompt for the writer."]

    saved_gen, saved_load = peu.generate_cinematic_prompt, prompt_plus._load
    peu.generate_cinematic_prompt = recorder
    prompt_plus._load = lambda with_vision=False: (_Tok(), None, None)
    try:
        prompt_plus.rewrite("a cat", 1, family=family, kind=engine_bridge.FAMILY_SPECS[family]["kind"],
                            duration_seconds=engine_bridge.prompt_video_seconds(family, {"frames": frames}))
    finally:
        peu.generate_cinematic_prompt, prompt_plus._load = saved_gen, saved_load
    return got.get("system", "")


# -- A. the sentence -----------------------------------------------------------------------------------------------
print("A  the sentence")
check(prompt_plus.duration_sentence(5) == sentence_for("5"), "A1 five seconds reads 5, not 5.00")
check(prompt_plus.duration_sentence(10) == sentence_for("10"), "A2 ten seconds reads 10 (the zero after 10.00 is not stripped as a decimal)")
check(prompt_plus.duration_sentence(2.5) == sentence_for("2.5"), "A3 two and a half seconds reads 2.5")
check(prompt_plus.duration_sentence(5.0416) == sentence_for("5.04"), "A4 a clip length reads at two decimals")
check(all(prompt_plus.duration_sentence(v) == "" for v in (None, 0, -3, "x", float("nan"), float("inf"))),
      "A5 a missing, zero, negative, unreadable, NaN or infinite length writes nothing")

# -- B. the length the job renders --------------------------------------------------------------------------------
print("B  the length")
off_grid = [f for f in VIDEO if engine_bridge.snap_frames(f, 122) != 122]
check(bool(off_grid), "B1 the probe discriminates: some video family snaps 122 frames to its grid",
      f"families on grid: {VIDEO}")
check(all(engine_bridge.prompt_video_seconds(f, {"frames": 122}) == expected_seconds(f, 122) for f in VIDEO),
      "B2 each video family's length is the snapped frame count over its fps (122 rounded to the grid, not taken raw)")
check(all(engine_bridge.prompt_video_seconds(f, {}) == expected_seconds(f, None) for f in VIDEO),
      "B3 a job with no frame count takes the family's smallest clip")
check(all(engine_bridge.prompt_video_seconds(f, {"frames": 122}) is None for f in IMAGE),
      "B4 an image family gives no clip length")
check(length_holds(engine_bridge.prompt_video_seconds), "B5 the length helper answers the same on every probe frame count")
check(gate_holds(EB_SRC), "B6 the kind gate holds on its own: an image family with a non-zero fps still gets no length")

# -- C. the wiring -------------------------------------------------------------------------------------------------
print("C  the wiring")
check(wiring_holds(prompt_plus), "C1 _write hands the sentence to the writer; rewrite passes the length for video and drops it for image")

# -- D. the fixture: two families at two durations ----------------------------------------------------------------
print("D  the fixture: two families at two durations")
FIXTURE = [("h3_fl2va", 121), ("h3_fl2va", 241), ("ltx25_distilled", 121), ("ltx25_distilled", 241)]
systems = {key: system_via_rewrite(*key) for key in FIXTURE}
image_system = system_via_rewrite("krea2_turbo", 121)
check(len(set(systems.values())) == len(FIXTURE), "D1 the four system prompts are pairwise distinct (family and duration both change them)")
for fam in ("h3_fl2va", "ltx25_distilled"):
    short, long_ = systems[(fam, 121)], systems[(fam, 241)]
    sec_short = prompt_plus.duration_sentence(engine_bridge.prompt_video_seconds(fam, {"frames": 121}))
    sec_long = prompt_plus.duration_sentence(engine_bridge.prompt_video_seconds(fam, {"frames": 241}))
    check(sec_short != sec_long and short.replace(sec_short, "") == long_.replace(sec_long, ""),
          f"D2 {fam}: the two durations differ only in the sentence the writer is told",
          f"{short[-120:]!r} / {long_[-120:]!r}")
    check(short.endswith(sec_short.rstrip()) and long_.endswith(sec_long.rstrip()),
          f"D3 {fam}: each system prompt ends with its own clip length")
h3_text = prompt_plus.instructions(family="h3_fl2va", kind="video")
ltx_text = prompt_plus.instructions(family="ltx25_distilled", kind="video")
check(h3_text != ltx_text and h3_text.rstrip() in systems[("h3_fl2va", 121)]
      and ltx_text.rstrip() in systems[("ltx25_distilled", 121)]
      and h3_text.rstrip() not in systems[("ltx25_distilled", 121)],
      "D4 the two families carry their own methodology text (the H3 text is not the LTX text)")
check("The video duration is" not in image_system, "D5 an image family's system prompt carries no clip length")

# -- E. the endpoint and the carriers ----------------------------------------------------------------------------
print("E  the endpoint")
check(gateway.EnhanceRequest(prompt="x", duration_seconds=5).duration_seconds == 5, "E1 /prompt/enhance takes duration_seconds")
check(gateway.EnhanceRequest(prompt="x").duration_seconds is None, "E2 an omitted duration stays None (no length written)")
check(all(refuses(v) for v in (0, -1, 500)), "E3 a duration of 0, -1 or 500 is refused at the door")
check(pins_hold(EB_SRC, WK_SRC, MN_SRC), "E4 the endpoint, the worker and the bridge carry the length (source pins)")

# -- F. mutants ---------------------------------------------------------------------------------------------------
print("F  mutants")
SURVIVORS = []


def mutant(label: str, broke: bool) -> None:
    """``broke``: the mutated code turned its named check red. A mutant that leaves every check green survives."""
    if broke:
        print(f"  caught    {label}")
    else:
        SURVIVORS.append(label)
        print(f"  SURVIVED  {label}")


def replaced(src: str, old: str, new: str) -> str:
    assert src.count(old) == 1, f"mutant anchor matched {src.count(old)} times: {old[:60]!r}"
    return src.replace(old, new, 1)


def sentence_fn(src: str):
    return function_from(src, "duration_sentence", {})


def length_fn(src: str):
    return function_from(src, "prompt_video_seconds",
                         {"FAMILY_SPECS": engine_bridge.FAMILY_SPECS, "snap_frames": engine_bridge.snap_frames})


mutant("G1 the sentence keeps two decimals (5.00 not 5)",
       sentence_holds(sentence_fn(replaced(PP_SRC, 'text = f"{value:.2f}".rstrip("0").rstrip(".")',
                                           'text = f"{value:.2f}"'))) is False)
mutant("G2 NaN and infinity unguarded",
       sentence_holds(sentence_fn(replaced(PP_SRC, 'if not (0.0 < value < float("inf")):',
                                           'if value <= 0:'))) is False)
mutant("G3 the length counts the request, not the snapped grid",
       length_holds(length_fn(replaced(EB_SRC, 'snap_frames(family, job.get("frames"))',
                                       '(job.get("frames") or 0)'))) is False)
mutant("G4 an image family is told a length (kind gate removed)",
       gate_holds(replaced(EB_SRC, 'if spec.get("kind") != "video" or fps <= 0:',
                           'if fps <= 0:')) is False)
mutant("G5 the writer is not handed the sentence",
       wiring_holds(load_module(replaced(PP_SRC, "        duration_instructions=duration_sentence(duration_seconds),\n",
                                         ""))) is False)
mutant("G6 rewrite tells an image family its length (gate off)",
       wiring_holds(load_module(replaced(PP_SRC, '    if kind != "video":', '    if False:'))) is False)
mutant("G7 rewrite does not pass the length to _write",
       wiring_holds(load_module(replaced(PP_SRC, "image=image, duration_seconds=duration_seconds)",
                                         "image=image)"))) is False)
mutant("G8 the endpoint drops the length",
       pins_hold(EB_SRC, WK_SRC, replaced(MN_SRC, '        "duration_seconds": req.duration_seconds,\n', ""))
       is False)
mutant("G9 the worker drops the length",
       pins_hold(EB_SRC, replaced(WK_SRC, '            duration_seconds=job.get("duration_seconds"),\n', ""), MN_SRC)
       is False)
mutant("G10 the bridge drops the length on the job path",
       pins_hold(replaced(EB_SRC, "image=image,\n                                      duration_seconds=prompt_video_seconds(family, job))",
                          "image=image)"), WK_SRC, MN_SRC) is False)
mutant("G11 the endpoint takes any length (no upper bound)",
       pins_hold(EB_SRC, WK_SRC, replaced(MN_SRC, "Field(None, gt=0, le=120.0)", "Field(None)")) is False)

print()
print(f"probe_z648_enhancer_duration: {PASSED} passed, {FAILED} failed; mutants {11 - len(SURVIVORS)}/11 caught")
if FAILED or SURVIVORS:
    sys.exit(1)

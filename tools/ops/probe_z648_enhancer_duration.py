"""M458 Z-648: the Prompt+ writer is told the clip's length, the Zethus way, and only a video family is told it.

Rulings: Argon msg-467 (Z-648: enhancer duration and family methodology; fixtures for two families at two durations show
both differences). The methodology is ZCode-2's reference, section 7 (wgp.py:6965-6966): the job's video seconds at two
decimals, trailing zeros stripped, appended as "The video duration is N seconds. Keep the described action within this
duration." when the family template carries no {{duration_seconds}} placeholder (the Zethus family texts carry none).

STATE (handoff 2026-12-20) - an unqualified feature. The Python writer this was built for is gone, and the native route does not
carry the feature: the enhance request the client sends has no clip length, the inline Prompt+ branch's job has none, and the
core's enhancer composes no sentence. An enhancer job is told nothing about its clip's length on any route, while
/prompt/enhance still takes duration_seconds. That is recorded here (section C), not papered over: the sentence and the
length stay in the tree as the reference a native port is held to, and section C turns red the day one lands. That is the
signal to re-qualify the fixture this probe used to run through the writer (two families at two durations: the system
prompts differ by family and by duration, the two durations of one family differ only in the sentence, an image family
carries none).

  A  the sentence: duration_sentence writes the seconds at two decimals with trailing zeros stripped; a missing, zero,
     negative, unreadable, NaN or infinite length writes nothing
  B  the length: prompt_video_seconds gives the snapped frame count over the family's fps for every video family (the grid
     the pipeline renders, 122 is off the grid for some families); a missing frame count takes the family's smallest clip;
     an image family gives None
  C  the record: the native route tells the enhancer no clip length (the client's request, the inline branch's job, the
     core's enhancer), and the endpoint's duration_seconds reaches the job and stops there
  E  the endpoint: EnhanceRequest takes duration_seconds (positive, at most 120)
  F  mutants, each must turn a named check red

    python tools/ops/probe_z648_enhancer_duration.py
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from pydantic import ValidationError                                  # noqa: E402
from app import main as gateway                                       # noqa: E402
from app.engine import engine_bridge                                  # noqa: E402
from app.engine import prompt_plus                                    # noqa: E402

assert "torch" not in sys.modules, "the gateway side must stay torch-free"

PP_PATH = ROOT / "backend" / "app" / "engine" / "prompt_plus.py"
EB_PATH = ROOT / "backend" / "app" / "engine" / "engine_bridge.py"
WK_PATH = ROOT / "backend" / "app" / "engine" / "worker.py"
MN_PATH = ROOT / "backend" / "app" / "main.py"
NC_PATH = ROOT / "backend" / "app" / "engine" / "ipc" / "native_client.py"
CORE_PATH = ROOT / "native" / "core" / "src" / "qwen9b_text.cpp"
PP_SRC = PP_PATH.read_text(encoding="utf-8")
EB_SRC = EB_PATH.read_text(encoding="utf-8")
WK_SRC = WK_PATH.read_text(encoding="utf-8")
MN_SRC = MN_PATH.read_text(encoding="utf-8")
NC_SRC = NC_PATH.read_text(encoding="utf-8")
CORE_SRC = CORE_PATH.read_text(encoding="utf-8")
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


def function_from(src: str, name: str, namespace: dict):
    tree = ast.parse(src)
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    body = ast.get_source_segment(src, node)
    exec(compile(body, f"{name}(under test)", "exec"), namespace)      # noqa: S102 - the probe's own tree, a named function
    return namespace[name]


def enhance_request(src_nc: str) -> str:
    """The spec literal the client sends for an enhancer job (native_client.run_enhance_prompt)."""
    return src_nc.split('self._send_command("enhance_prompt", spec, job_id=job_id)')[0].rsplit("spec = {", 1)[1]


def inline_job(src_eb: str) -> str:
    """The enhancer job the inline Prompt+ branch builds (engine_bridge._dispatch_generate), up to the pre-stages."""
    return src_eb.split('if job.get("prompt_enhancer") and decision.mode in ("native", "hybrid"):')[1].split("staged = {}")[0]


def unqualified(src_eb: str, src_wk: str, src_mn: str, src_nc: str, src_core: str) -> bool:
    """Section C on its own: no clip length reaches an enhancer job, and the endpoint's length reaches the job and stops there."""
    return ("duration" not in enhance_request(src_nc).lower() and "duration" not in inline_job(src_eb).lower()
            and "video duration is" not in src_core.lower()
            and '"duration_seconds": req.duration_seconds,' in src_mn and "le=120.0" in src_mn
            and "client.run_enhance_prompt(job" in src_wk)


def refuses(value) -> bool:
    try:
        gateway.EnhanceRequest(prompt="x", duration_seconds=value)
    except ValidationError:
        return True
    return False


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

# -- C. the record: an unqualified feature on the native route ----------------------------------------------------
print("C  the record (an unqualified feature: no route tells the enhancer its clip's length)")
spec, inline = enhance_request(NC_SRC), inline_job(EB_SRC)
check("duration" not in spec.lower(), "C1 the enhancer request the client sends carries no clip length", spec.strip()[-200:])
check("duration" not in inline.lower(), "C2 the inline Prompt+ branch's enhancer job carries no clip length")
check("video duration is" not in CORE_SRC.lower(),
      "C3 the core's enhancer composes no duration sentence (qwen9b_text.cpp): the feature has no native port")
check('"duration_seconds": req.duration_seconds,' in MN_SRC and "client.run_enhance_prompt(job" in WK_SRC,
      "C4 /prompt/enhance's duration_seconds reaches the job, the worker hands the job to the core whole, and the length stops there")

# -- E. the endpoint ----------------------------------------------------------------------------------------------
print("E  the endpoint")
check(gateway.EnhanceRequest(prompt="x", duration_seconds=5).duration_seconds == 5, "E1 /prompt/enhance takes duration_seconds")
check(gateway.EnhanceRequest(prompt="x").duration_seconds is None, "E2 an omitted duration stays None (no length written)")
check(all(refuses(v) for v in (0, -1, 500)), "E3 a duration of 0, -1 or 500 is refused at the door")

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
mutant("G5 the client's enhancer request carries a clip length (a native port landed: re-qualify the fixture)",
       unqualified(EB_SRC, WK_SRC, MN_SRC,
                   replaced(NC_SRC, '"generation_kind": str(job.get("generation_kind") or "image"),',
                            '"generation_kind": str(job.get("generation_kind") or "image"), "duration_seconds": 5,'), CORE_SRC) is False)
mutant("G6 the core's enhancer composes the sentence (a native port landed: re-qualify the fixture)",
       unqualified(EB_SRC, WK_SRC, MN_SRC, NC_SRC, CORE_SRC + "\n// The video duration is N seconds.") is False)
mutant("G7 the endpoint drops the length",
       unqualified(EB_SRC, WK_SRC, replaced(MN_SRC, '        "duration_seconds": req.duration_seconds,\n', ""), NC_SRC,
                   CORE_SRC) is False)
mutant("G8 the endpoint takes any length (no upper bound)",
       unqualified(EB_SRC, WK_SRC, replaced(MN_SRC, "Field(None, gt=0, le=120.0)", "Field(None)"), NC_SRC, CORE_SRC) is False)

print()
print(f"probe_z648_enhancer_duration: {PASSED} passed, {FAILED} failed; mutants {8 - len(SURVIVORS)}/8 caught")
if FAILED or SURVIVORS:
    sys.exit(1)

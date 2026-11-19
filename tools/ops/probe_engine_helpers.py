"""CPU probe: the engine bridge's pure helpers and the family specs. No torch, no GPU.

Every defect fixed while bringing the families up live (a missing upscaler entry, the file locator
pointing at the wrong folder, a black first frame) was visible in the specs or in a pure function,
and each cost a model load to find. This probe keeps them findable in seconds:

  1. ``checkpoint_search_roots``: the workspace weight store first, then the engine's own, no duplicates;
  2. ``fill_conditioning_frame``: the black conditioning frame of a text-only Wan clip is replaced and
     nothing else changes;
  3. the LTX families each name a latent upscaler of their own generation (2.3 vs 2.5);
  4. every file a live-tested family names resolves on disk, and the Wan config the loader hands to the
     engine exists.

    python tools/ops/probe_engine_helpers.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app import config                                  # noqa: E402
from app.engine import engine_bridge as eb              # noqa: E402

assert "torch" not in sys.modules, "the bridge's catalogue half must stay torch-free"

LIVE_TESTED = ("wan22", "ltx25_distilled", "ltx23_distilled", "sulphur")   # families with a passing live receipt
failures = 0


def check(ok: bool, label: str, detail: str = "") -> None:
    global failures
    failures += 0 if ok else 1
    print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f"  -- {detail}" if detail else ""))


# -- 1. search roots --------------------------------------------------------------------------------
roots = eb.checkpoint_search_roots()
check(len(roots) == len(set(roots)), "search roots have no duplicates", str(roots))
check(roots[0] == str(config.CKPTS_DIR), "the workspace weight store comes first", roots[0])
check(str(config.REFERENCE_ENGINE_ROOT / "ckpts") in roots, "the engine's own store is searched too")

saved = config.CKPTS_DIR
try:
    config.CKPTS_DIR = config.REFERENCE_ENGINE_ROOT / "ckpts"
    same = eb.checkpoint_search_roots()
    check(len(same) == 1, "one store listed once when both are the same folder", str(same))
finally:
    config.CKPTS_DIR = saved

# -- 2. the conditioning frame ----------------------------------------------------------------------
frames = [f"f{i}" for i in range(33)]
filled = eb.fill_conditioning_frame(frames)
check(len(filled) == 33, "frame count is unchanged", str(len(filled)))
check(filled[0] == frames[1], "frame 0 is replaced by the first real frame")
check(filled[1:] == frames[1:], "every other frame is untouched")
check(frames[0] == "f0", "the input list is not modified")
check(eb.fill_conditioning_frame([]) == [] and eb.fill_conditioning_frame(["only"]) == ["only"],
      "empty and single-frame clips pass through")

# -- 3. the LTX families name upscalers of their own generation -------------------------------------
expect = {"ltx25_distilled": "2.5", "ltx23_distilled": "2.3", "sulphur": "2.3"}
for family, tag in expect.items():
    files = eb.FAMILY_SPECS[family]["files"]
    for key in ("spatial_upscaler", "temporal_upscaler"):
        name = files.get(key, "")
        check(f"ltx-{tag}-" in name, f"{family}: {key} is an LTX-{tag} file", name or "missing")

# -- 4. files on disk -------------------------------------------------------------------------------
for family in LIVE_TESTED:
    missing = []
    for key, name in eb.FAMILY_SPECS[family]["files"].items():
        try:
            eb._ck(name)
        except FileNotFoundError:
            missing.append(f"{key}={name}")
    check(not missing, f"{family}: every named file resolves", "; ".join(missing))

wan_config = config.REFERENCE_ENGINE_ROOT / "models" / "wan" / "configs" / "i2v_2_2.json"
check(wan_config.is_file(), "the Wan config handed to the engine exists", str(wan_config.name))

others = [k for k in eb.FAMILY_SPECS if k not in LIVE_TESTED]
for family in others:
    absent = []
    for key, name in eb.FAMILY_SPECS[family]["files"].items():
        try:
            eb._ck(name)
        except FileNotFoundError:
            absent.append(name)
    print(f"[NOTE] {family}: not live-tested yet; " + (f"{len(absent)} named file(s) absent: {absent}" if absent else "all named files resolve"))

# -- 5. Qwen Image 2.1: catalogue, RGBA prompt, output planes, feature report ---------------------------
import numpy as np                                      # noqa: E402  (numpy only: the probe stays torch-free)

for model_id, family in (("qwen-image-2.1-turbo-int8-convrot", "qwen21_turbo"),
                         ("qwen_image_21_7B_int8_convrot", "qwen21_base")):
    check(eb.resolve_family(model_id) == family, f"{model_id} resolves to {family}", str(eb.resolve_family(model_id)))
    info = eb.describe_model(model_id, "qwen_2_1")
    check(info["kind"] == "image" and info["runnable"], f"{family}: an image model with a loader",
          f"kind {info['kind']} runnable {info['runnable']}")
    spec = eb.FAMILY_SPECS[family]
    check(spec["size_snap"] == 32 and spec["frame_formula"] is None and spec["fps"] == 0.0,
          f"{family}: 32-pixel grid, no frame grid, a still")
check(eb.FAMILY_SPECS["qwen21_turbo"]["steps"] == 8 and eb.FAMILY_SPECS["qwen21_turbo"]["gen_defaults"]["solver"] == "qwen21_turbo",
      "turbo: 8 steps on the turbo solver")
for fam in ("qwen21_turbo", "qwen21_base"):
    offered = eb.describe_model(eb.FAMILY_SPECS[fam]["matches"][0], "qwen_2_1")
    check(offered["runnable"] and offered["features"] == {"prompt_enhancer": "ready", "rgba": "ready", "inpaint": "ready"},
          f"{fam}: runnable, with Prompt+, RGBA and a masked repaint offered as ready (all verified live)",
          str(offered["features"]))
check(eb.FAMILY_SPECS["qwen21_base"]["steps"] == 40 and eb.FAMILY_SPECS["qwen21_base"]["gen_defaults"]["guide_scale"] == 4.0,
      "base: 40 steps at guidance 4")

wrapped = eb.rgba_prompt("A cartoon dragon sticker")
check(wrapped == "This is an RGBA image with transparency. A cartoon dragon sticker. The image has alpha channel and the background is transparent.",
      "RGBA prompt: lead line, subject with a full stop, closing line", wrapped)
check(eb.rgba_prompt("A cat.") == "This is an RGBA image with transparency. A cat. The image has alpha channel and the background is transparent.",
      "RGBA prompt: no doubled full stop")
check(eb.rgba_prompt(wrapped) == wrapped, "RGBA prompt: a request already in the trained words is left alone (idempotent)")
check(eb.rgba_prompt("") == "This is an RGBA image with transparency. The image has alpha channel and the background is transparent.",
      "RGBA prompt: an empty prompt still asks for transparency")
# a Prompt+ rewrite that says "RGBA", "alpha channel" and "transparent" in its own words is NOT the trained request
# (measured: such a rewrite described a cafe and the picture came out 97 % opaque), so it gets the trained lines
paraphrase = "A fox sits on a rock. The scene is rendered as an RGBA image with a fully transparent alpha channel."
check(eb.rgba_prompt(paraphrase) == f"{eb.RGBA_LEAD} {paraphrase} {eb.RGBA_TAIL}",
      "RGBA prompt: a paraphrase of the request is wrapped in the trained lines, not trusted")
check(eb.rgba_prompt(f"{eb.RGBA_LEAD} A fox.") == f"{eb.RGBA_LEAD} A fox. {eb.RGBA_TAIL}"
      and eb.rgba_prompt(f"A fox. {eb.RGBA_TAIL}") == f"{eb.RGBA_LEAD} A fox. {eb.RGBA_TAIL}",
      "RGBA prompt: a lead or a closing line already there is not doubled")
check(eb.rgba_prompt(eb.rgba_prompt(paraphrase)) == eb.rgba_prompt(paraphrase), "RGBA prompt: wrapping twice changes nothing")

half = np.zeros((10, 10, 4), dtype=np.uint8); half[..., 3] = 255; half[:5, :, 3] = 0
solid = np.full((10, 10, 4), 255, dtype=np.uint8)
speck = np.full((200, 200, 4), 255, dtype=np.uint8); speck[0, :40, 3] = 0           # 40 of 40 000 pixels: 0.1 %
margin = np.full((200, 200, 4), 255, dtype=np.uint8); margin[:2, :, 3] = 0           # 400 of 40 000 pixels: 1 %
check(eb.has_transparency(half) and not eb.has_transparency(solid), "transparency check: half clear passes, solid alpha does not")
check(not eb.has_transparency(speck) and eb.has_transparency(margin),
      "transparency check: a 0.1 % speck is an opaque picture, a 1 % clear margin is a cut-out")
check(not eb.has_transparency(np.zeros((8, 8, 3), dtype=np.uint8)), "transparency check: an RGB picture has none")

rgb_planes = np.arange(3 * 1 * 4 * 5, dtype=np.uint8).reshape(3, 1, 4, 5)
rgb_frames = eb.image_planes_to_frames(rgb_planes)
check(len(rgb_frames) == 1 and rgb_frames[0].shape == (4, 5, 3) and rgb_frames[0].dtype == np.uint8
      and rgb_frames[0][2, 3, 1] == rgb_planes[1, 0, 2, 3], "RGB planes (3, 1, H, W) -> one (H, W, 3) image")
rgba_planes = np.arange(4 * 2 * 4 * 5, dtype=np.uint8).reshape(4, 2, 4, 5)
rgba_frames = eb.image_planes_to_frames(rgba_planes)
check(len(rgba_frames) == 2 and rgba_frames[1].shape == (4, 5, 4) and rgba_frames[1][1, 2, 3] == rgba_planes[3, 1, 1, 2],
      "RGBA planes (4, 2, H, W) -> two (H, W, 4) images, alpha last")
try:
    eb.image_planes_to_frames(np.zeros((5, 1, 2, 2), dtype=np.uint8))
    check(False, "five channels are refused")
except ValueError:
    check(True, "five channels are refused")

outcome = eb.feature_outcome("qwen21_turbo", {"prompt_enhancer": "T", "rgba": True},
                             {"prompt_enhancer_applied": True, "rgba_applied": True, "prompt_used": "a long prompt",
                              "prompt_enhancer_seconds": 12.5, "notes": []})
check(outcome["prompt_enhancer_applied"] and outcome["rgba_applied"] and outcome["prompt_used"] == "a long prompt"
      and outcome["prompt_enhancer_seconds"] == 12.5 and outcome["notes"] == [], "feature report: both applied, prompt echoed")
outcome = eb.feature_outcome("wan22", {"prompt_enhancer": "T", "rgba": True}, {})
check(not outcome["prompt_enhancer_applied"] and not outcome["rgba_applied"] and len(outcome["notes"]) == 2
      and "prompt_used" not in outcome, "feature report: a family without either says so twice and echoes nothing")
outcome = eb.feature_outcome("qwen21_turbo", {"prompt_enhancer": "T"}, {"notes": ["Prompt+ could not run (x); the original prompt was used"]})
check(not outcome["prompt_enhancer_applied"] and len(outcome["notes"]) == 1, "feature report: a failed Prompt+ keeps its own reason, no second note")

# -- 6. latent previews: every family with a channel map projects a latent to colour ---------------
eb.set_environment_defaults()                          # puts the engine on sys.path (its factor tables are plain lists)
for family, channels in (("qwen21_turbo", 64), ("qwen21_base", 64), ("wan22", 16), ("ltx25_distilled", 128), ("krea_noct", 16)):
    factors = eb._preview_factors(family)
    check(factors is not None and factors[0].shape == (channels, 3) and factors[1].shape == (3,),
          f"{family}: a {channels}-channel map to RGB", "none" if factors is None else str(factors[0].shape))
factors = eb._preview_factors("qwen21_turbo")
rng = np.random.default_rng(3)
still = rng.normal(size=(64, 1, 8, 6)).astype(np.float32)               # (C, B=1, h, w) as the Qwen callback hands it over
picture = eb._project_latent(still, factors)
check(picture is not None and picture.shape == (8, 6, 3) and picture.dtype == np.uint8, "a Qwen latent projects to an (h, w, 3) picture")
clip = rng.normal(size=(16, 5, 8, 6)).astype(np.float32)                # (C, T, h, w): the middle latent frame is shown
wan_picture = eb._project_latent(clip, eb._preview_factors("wan22"))
check(wan_picture is not None and wan_picture.shape == (8, 6, 3), "a Wan clip latent projects at its middle frame")
check(eb._project_latent(clip, factors) is None, "a latent whose channel count does not fit the map falls back (None)")
flat = np.zeros((64, 1, 4, 4), dtype=np.float32)
grey = eb._project_latent(flat, factors)
check(grey is not None and float(grey.reshape(-1, 3).std(axis=0).max()) == 0.0, "a constant latent projects to a flat picture (every channel constant)")
check(eb._preview_factors("no_such_family") is None, "an unknown family has no map")

# -- 7. Prompt+ stage: the control flow around the language model (stubbed here; the live runs are the proof) --
from app.engine import prompt_plus                      # noqa: E402  (torch-free to import)


def run_stage(family, job, rewrite, prompt="a teapot", cutout=False):
    sent, real = [], prompt_plus.rewrite
    prompt_plus.rewrite = rewrite
    try:
        return eb._prompt_plus_stage(family, job, prompt, 7, None, sent.append, lambda: (321.0, 0.0), cutout=cutout), sent
    finally:
        prompt_plus.rewrite = real


asked_cutout = []
asked_family = []


def writer(prompt, seed, cancel_flag, on_progress, note, cutout=False, **kwargs):
    asked_cutout.append(cutout)
    asked_family.append((kwargs.get("family"), kwargs.get("kind"), kwargs.get("is_i2v")))
    note("Prompt+: writing the prompt")
    on_progress(40, 768, "Prompt+")
    return {"text": f"a long rewrite of {prompt} (seed {seed})", "seconds": 4.5, "load_s": 1.0}


def unavailable(*_args, **_kwargs):
    raise prompt_plus.PromptPlusUnavailable("the Prompt+ language model could not be loaded")


def cancelled(*_args, **_kwargs):
    raise eb.GenerationCancelled()


job = {"job_id": "jx", "prompt_enhancer": "T"}
out, sent = run_stage("qwen21_turbo", job, writer)
check(out["applied"] and out["prompt"] == "a long rewrite of a teapot (seed 7)" and out["seconds"] == 4.5 and out["notes"] == [],
      "Prompt+ stage: the rewrite replaces the prompt and reports its time")
check(asked_family[-1] == ("qwen21_turbo", "image", False),
      "Prompt+ stage: the writer is told the family and the kind (image)", str(asked_family[-1]))
kinds = [(e["event"], e.get("status")) for e in sent]
check(("model_load", None) in kinds and ("step_progress", "enhancing") in kinds,
      "Prompt+ stage: a load note and an 'enhancing' progress event are emitted", str(kinds))
progress = next(e for e in sent if e["event"] == "step_progress")
check(progress["step"] == 40 and progress["total_steps"] == 768 and progress["vram_dedicated_mb"] == 321.0
      and progress["job_id"] == "jx" and progress["phase"] == "Prompt+", "Prompt+ stage: progress carries token counts, the VRAM sample and the job id")
out, _sent = run_stage("qwen21_turbo", job, unavailable)
check(not out["applied"] and out["prompt"] == "a teapot" and len(out["notes"]) == 1
      and "original prompt was used" in out["notes"][0], "Prompt+ stage: an unavailable language model leaves the prompt alone and says why")
try:
    run_stage("qwen21_turbo", job, cancelled)
    check(False, "Prompt+ stage: a cancel propagates")
except eb.GenerationCancelled:
    check(True, "Prompt+ stage: a cancel propagates")
out, sent = run_stage("wan22", job, writer)
check(out["applied"] and out["prompt"].startswith("a long rewrite") and sent
      and asked_family[-1] == ("wan22", "video", False),
      "Prompt+ stage: a video family runs it too, and the writer is told the family and kind (video)",
      str(asked_family[-1]))
out, sent = run_stage("qwen21_turbo", {"job_id": "jx"}, writer)
check(not out["applied"] and out["prompt"] == "a teapot" and sent == [], "Prompt+ stage: not requested, not run")
asked_cutout.clear()
run_stage("qwen21_turbo", job, writer)
run_stage("qwen21_turbo", job, writer, cutout=True)
check(asked_cutout == [False, True], "Prompt+ stage: a transparent (cut-out) job tells the writer, an opaque one does not", str(asked_cutout))
check("CUT-OUT" in prompt_plus.CUTOUT_TARGET and "no room" in prompt_plus.CUTOUT_TARGET
      and eb.RGBA_LEAD in prompt_plus.CUTOUT_TARGET and eb.RGBA_TAIL in prompt_plus.CUTOUT_TARGET,
      "Prompt+: the cut-out paragraph forbids an invented setting and asks for the trained opening and closing lines")

# -- 7. a cancelled pipeline is a cancelled job (the legacy route) -----------------------------------------------------
# A Cancel on an FL2VA job at step 5 of 20 ended in "TypeError: float() argument must be a string or a real number, not
# 'NoneType'" out of _to_frame_list: the H3 pipeline answers None when it stops at the flag, and only the Wan and Qwen
# branches of _generate_family turned that into GenerationCancelled. The LTX pipeline and Krea answer None the same way.
import ast  # noqa: E402


def raises(exc_type, fn, *args) -> bool:
    try:
        fn(*args)
    except exc_type:
        return True
    except Exception:
        return False
    return False


check(raises(eb.GenerationCancelled, eb.pipeline_output, None), "pipeline_output: a pipeline that answered None is a cancelled job")
check(raises(eb.GenerationCancelled, eb.pipeline_output, None, True), "pipeline_output: ...whether or not the flag is read")
check(eb.pipeline_output({"x": "video", "audio": "sound"}) == ("video", "sound"), "pipeline_output: a dict gives its video and its soundtrack")
check(eb.pipeline_output({"x": "video"}) == ("video", None), "pipeline_output: a dict without a soundtrack gives None for it")
check(eb.pipeline_output("a bare array") == ("a bare array", None), "pipeline_output: an answer that is not a dict is the video itself")
check(raises(eb.GenerationCancelled, eb.pipeline_output, {"x": None, "audio": None}, True),
      "pipeline_output: a dict with no video is a cancel when the cancel flag is set")
check(raises(RuntimeError, eb.pipeline_output, {"x": None}, False),
      "pipeline_output: a dict with no video and no cancel is an error that says so (not a TypeError out of the frame conversion)")
check(not raises(eb.GenerationCancelled, eb.pipeline_output, {"x": 0}, True), "pipeline_output: a video that is falsy but present is not mistaken for a cancel")


def unguarded_generate_calls(source: str) -> tuple[int, list[int]]:
    """(calls of ``pipeline.generate`` in ``_generate_family``, line numbers of those whose answer is used unguarded).

    Guarded: the next statement of the same block is ``if result is None: raise GenerationCancelled()`` or one that calls
    ``pipeline_output`` on it."""
    tree = ast.parse(source)
    func = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_generate_family")
    calls, bad = 0, []

    def is_generate(node: ast.stmt) -> bool:
        return (isinstance(node, ast.Assign) and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute)
                and node.value.func.attr == "generate" and isinstance(node.value.func.value, ast.Name)
                and node.value.func.value.id == "pipeline")

    def guards(stmt: ast.stmt) -> bool:
        if isinstance(stmt, ast.If) and isinstance(stmt.test, ast.Compare) and isinstance(stmt.test.left, ast.Name) \
                and stmt.test.left.id == "result" and isinstance(stmt.test.ops[0], ast.Is) \
                and isinstance(stmt.test.comparators[0], ast.Constant) and stmt.test.comparators[0].value is None:
            return any(isinstance(s, ast.Raise) and "GenerationCancelled" in ast.dump(s) for s in stmt.body)
        return any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "pipeline_output" for n in ast.walk(stmt))

    for block_owner in ast.walk(func):
        for field in ("body", "orelse", "finalbody"):
            block = getattr(block_owner, field, None)
            if not isinstance(block, list):
                continue
            for i, stmt in enumerate(block):
                if is_generate(stmt):
                    calls += 1
                    if not (i + 1 < len(block) and guards(block[i + 1])):
                        bad.append(stmt.lineno)
    return calls, bad


bridge_source = (ROOT / "backend" / "app" / "engine" / "engine_bridge.py").read_text(encoding="utf-8")
calls, bad = unguarded_generate_calls(bridge_source)
check(calls >= 5 and not bad, "_generate_family: every family's pipeline.generate answer goes through a cancel guard",
      f"{calls} calls, unguarded at lines {bad}")
mutant = bridge_source.replace("x, audio = pipeline_output(result, cancel_flag is not None and cancel_flag.is_set())",
                               'x = result.get("x") if isinstance(result, dict) else result\n            audio = None', 1)
m_calls, m_bad = unguarded_generate_calls(mutant)
check(mutant != bridge_source and len(m_bad) == 1, "the guard check catches a family branch that uses the answer unguarded (planted: the H3 branch)",
      str(m_bad))

# -- 8. the attention label names what ran, not the chip that was lit ---------------------------------------------------
saved_mode, saved_platform = config.attention_mode(), config._PLATFORM_ATTENTION
LABELS = [   # (chip, family, what the job runs)
    ("auto", "ltx25_distilled", "sdpa"), ("sage", "ltx25_distilled", "sdpa"), ("veda", "ltx25_distilled", "sdpa"),
    ("vsa", "ltx25_distilled", "sdpa"), ("sdpa", "ltx25_distilled", "sdpa"), ("flash", "ltx25_distilled", "flash"),
    ("auto", "wan22", "sdpa"), ("sage", "wan22", "sdpa"),
    ("auto", "h3_fl2va", "veda"), ("veda", "h3_fl2va", "veda"), ("sage", "h3_fl2va", "sdpa"), ("vsa", "h3_fl2va", "sdpa"),
    ("flash", "h3_fl2va", "flash"), ("sdpa", "h3_fl2va", "sdpa"),
    ("auto", "h3_eros", "veda"), ("sage", "h3_eros", "sdpa"),
    ("auto", "h3_fasth3_omni", "vsa"), ("vsa", "h3_fasth3_omni", "vsa"), ("sage", "h3_fasth3_omni", "vsa"),
    ("flash", "h3_fasth3_omni", "vsa"), ("sdpa", "h3_fasth3_omni", "vsa"), ("veda", "h3_fasth3_omni", "vsa"),
]


def label_table(fn) -> list[str]:
    wrong = []
    try:
        config.set_platform_attention("sdpa")
        for chip, family, want in LABELS:
            config.set_attention_mode(chip)
            got = fn(family)
            if got != want:
                wrong.append(f"{chip}/{family}: {got} (wanted {want})")
    finally:
        config.set_attention_mode(saved_mode)
        config.set_platform_attention(saved_platform)
    return wrong


wrong = label_table(config.attention_ran)
check(not wrong, f"attention_ran: {len(LABELS)} (chip, family) pairs name what runs", "; ".join(wrong[:4]))
check(label_table(config.attention_for) != [], "the old label (the pick itself) is wrong for them: the table has teeth")
check(label_table(lambda family: "sdpa") != [], "a label that always says the platform is caught (Veda and VSA do run on H3)")
check(label_table(lambda family: "vsa" if family == "h3_fasth3_omni" else config.attention_for(family)) != [],
      "a label that only fixes FastH3 Omni is caught (Sage on LTX)")
config.set_platform_attention("sdpa")
config.set_attention_mode("auto")
check(config.attention_ran("h3_fl2va", frames=24) == config.attention_for("h3_fl2va", frames=24),
      "attention_ran keeps the job-time resolution of Auto for an H3 family (the D3 gate is attention_for's)")
config.set_attention_mode(saved_mode)
config.set_platform_attention(saved_platform)

# -- 9. the size a worker-route job is served (the H3 even latent grid) ------------------------------
# The owner's Studio, H3 with a start picture at 1280x720: "shape '[1, 24, 1, 1, 22, 2, 40, 2]' is invalid for input of size 86400". 720 / 16 = 45
# latent rows, and the transformer packs 2x2 patches, so the grid must be even. The worker route floored sizes to the spec's 16 px size_snap and
# 720 passed; the core route rounds the same families UP to 32 (CORE_SIZE_SNAP). One rule now: served_size.
import importlib.util  # noqa: E402
import inspect         # noqa: E402
import math            # noqa: E402
import os              # noqa: E402
import subprocess      # noqa: E402
import textwrap        # noqa: E402

H3_FAMILIES = ("h3_eros", "h3_fl2va", "h3_fasth3_omni", "h3_fl2va_w4a8", "h3_fasth3_omni_w4a8", "h3_ref2va", "h3_ref2va_w4a8")
check(all(eb.FAMILY_SPECS[f].get("size_grid") == 32 for f in H3_FAMILIES), "the seven H3 families declare the 32 px size grid")
check(not [f for f, s in eb.FAMILY_SPECS.items() if "size_grid" in s and f not in H3_FAMILIES],
      "no other family declares one: their served sizes are the old floor to size_snap")
SERVED = {("h3_eros", (1280, 720)): (1280, 736), ("h3_fl2va", (1280, 720)): (1280, 736), ("h3_fasth3_omni", (1280, 720)): (1280, 736),
          ("h3_fl2va", (832, 480)): (832, 480), ("h3_fl2va", (1344, 768)): (1344, 768), ("h3_eros", (480, 832)): (480, 832),
          ("h3_fasth3_omni", (1920, 1080)): (1920, 1088), ("h3_eros", (1000, 700)): (1024, 704), ("h3_eros", (100, 100)): (128, 128),
          ("h3_eros", (16, 16)): (32, 32)}
bad = {k: (eb.served_size(k[0], *k[1]), want) for k, want in SERVED.items() if eb.served_size(k[0], *k[1]) != want}
check(not bad, f"served sizes of {len(SERVED)} H3 requests (1280x720 -> 1280x736, a size already on the grid unchanged, up not down)", str(bad))

def old_floor(spec, w, h):
    return max(spec["size_snap"], w // spec["size_snap"] * spec["size_snap"]), max(spec["size_snap"], h // spec["size_snap"] * spec["size_snap"])

SWEEP = [(w, h) for w in (33, 64, 100, 480, 640, 720, 832, 1000, 1080, 1280, 1344, 1920) for h in (33, 64, 100, 480, 704, 720, 768, 1000, 1080, 1280)]
# The LTX families are the one other rule (Z-433: rounded UP to a multiple of 64 after the floor, probe_ltx_stage_grid); every other family is unmoved.
moved = [(f, size) for f, spec in eb.FAMILY_SPECS.items() if "size_grid" not in spec and f not in eb._LTX_VARIANTS
         for size in SWEEP if eb.served_size(f, *size) != old_floor(spec, *size)]
check(not moved, f"every family that is neither H3 nor LTX serves {len(SWEEP)} sizes exactly as before (the floor to size_snap)", str(moved[:3]))
dense = [(w, h) for w in range(33, 2049, 7) for h in range(33, 2049, 11)]
uneven = [(f, size) for f in H3_FAMILIES for size in dense
          if (lambda w, h: w < size[0] or h < size[1] or math.ceil(w / 16) % 2 or math.ceil(h / 16) % 2)(*eb.served_size(f, *size))]
check(not uneven, f"every H3 served size ({len(dense)} requests x 3 families) has an even latent grid and is no smaller than asked", str(uneven[:3]))
differ = [(f, size) for f in ("h3_fl2va", "h3_fasth3_omni") for size in dense
          if "%dx%d" % eb.served_size(f, *size) != eb.core_geometry("%dx%d" % size, eb.CORE_SIZE_SNAP[f])["served"]]
check(not differ, "the worker route and the core route serve the same H3 request the same size (core_geometry, Z-272)", str(differ[:3]))
old_rule_rows = math.ceil(old_floor(eb.FAMILY_SPECS["h3_eros"], 1280, 720)[1] / 16)
check(old_rule_rows == 45, "the property has teeth: the old rule (no size_grid) serves 1280x720 as 720, which is 45 latent rows")
source = inspect.getsource(eb._generate_family)
check('served_size(handle["family"], width, height)' in source and '_snap(width, spec["size_snap"]' not in source,
      "_generate_family sizes every worker-route job through served_size")

def pack_error(rows: int, cols: int) -> str | None:
    """What packing a 1-frame H3 latent of that grid says (a child process, so this probe stays torch-free): None when it packs."""
    code = textwrap.dedent(f'''
        import importlib.util, sys, torch
        spec = importlib.util.spec_from_file_location("packing", r"{ROOT / 'backend' / 'engine' / 'models' / 'minimax_h3' / 'components' / 'packing.py'}")
        module = importlib.util.module_from_spec(spec)
        sys.modules["packing"] = module
        spec.loader.exec_module(module)
        try:
            module.patchify_video_latents(torch.zeros(1, 24, 1, {rows}, {cols}), (1, 2, 2))
        except RuntimeError as err:
            print("ERR " + str(err))
        else:
            print("OK")
    ''')
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=180, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    return None if done.stdout.strip() == "OK" else done.stdout.strip() + done.stderr.strip()[-200:]

if importlib.util.find_spec("torch") is None:
    check(True, "root cause reproduced on CPU: skipped, this interpreter has no torch (run the probe with the engine's python to see it)")
else:
    unserved = pack_error(math.ceil(720 / 16), math.ceil(1280 / 16))
    check(unserved == "ERR shape '[1, 24, 1, 1, 22, 2, 40, 2]' is invalid for input of size 86400",
          "root cause reproduced on CPU: the 1280x720 start picture's 45 x 80 latent cannot be packed, with the owner's exact message", str(unserved))
    served_w, served_h = eb.served_size("h3_eros", 1280, 720)
    check(pack_error(math.ceil(served_h / 16), math.ceil(served_w / 16)) is None, f"and the served size {served_w}x{served_h} packs")

# -- 10. the two defects behind the LTX latent upscalers (the Studio's post-process), found on the 9070 XT 2026-11-06 ----------------------
# Both stop every upscale job on every card, because the code is shared: (a) _load_ltx_vae_upscalers passed mmgp's load_model_data a `postprocess=` the loader
# does not take (the engine's own call, ltx2.py _load_component, and the picture stage's use `postprocess_sd`); (b) upscale() handed the engine's encode_video a
# uint8 clip with no dtype, and _encoder_input turns a uint8 video into floats with an in-place divide, which on a uint8 tensor is "result type Float can't be
# cast to Byte". Checked on the source (no torch), planted mutants of both, and the cause of (b) on the CPU in a child process.
def call_keywords(source: str, matches) -> list[tuple[int, list[str]]]:
    """(line, keyword names) of every call whose callee ``matches`` says it is the one asked about."""
    return [(n.lineno, [k.arg for k in n.keywords if k.arg]) for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Call) and matches(n.func)]


def is_load_model_data(func) -> bool:
    return isinstance(func, ast.Attribute) and func.attr == "load_model_data"


def is_encode_video_in_modules(func) -> bool:
    return (isinstance(func, ast.Subscript) and isinstance(func.value, ast.Name) and func.value.id == "modules"
            and isinstance(func.slice, ast.Constant) and func.slice.value == "encode_video")


def upscaler_defects(source: str) -> list[str]:
    """What is wrong with the bridge's two calls, in words (empty when both are right)."""
    wrong = [f"line {line}: load_model_data takes no `postprocess` (the engine's keyword is postprocess_sd)"
             for line, names in call_keywords(source, is_load_model_data) if "postprocess" in names]
    encode_calls = call_keywords(source, is_encode_video_in_modules)
    wrong += [f"line {line}: encode_video gets a uint8 clip and no dtype" for line, names in encode_calls if "dtype" not in names]
    if not encode_calls:
        wrong.append("the upscaler's encode_video call was not found (the check needs updating)")
    return wrong


engine_ltx2 = (ROOT / "backend" / "engine" / "models" / "ltx2" / "ltx2.py").read_text(encoding="utf-8")
engine_keywords = {name for _, names in call_keywords(engine_ltx2, is_load_model_data) for name in names if name.startswith("postprocess")}
check(engine_keywords == {"postprocess_sd"}, "the engine's own load_model_data calls (ltx2.py) pass a post-processor as postprocess_sd and as nothing else", str(engine_keywords))
check(not upscaler_defects(bridge_source), "the bridge's load_model_data calls use no `postprocess`, and the upscaler's encode_video call passes a dtype", "; ".join(upscaler_defects(bridge_source)))
planted_keyword = bridge_source.replace('postprocess_sd=_make_vae_postprocess("vae."),   # the engine', 'postprocess=_make_vae_postprocess("vae."),   # the engine', 1)
planted_dtype = bridge_source.replace('device=torch.device("cuda"), dtype=torch.bfloat16)', 'device=torch.device("cuda"))', 1)
check(planted_keyword != bridge_source and any("postprocess" in w for w in upscaler_defects(planted_keyword)), "the check catches the keyword defect planted back (the upscaler's load call)")
check(planted_dtype != bridge_source and any("no dtype" in w for w in upscaler_defects(planted_dtype)), "the check catches the missing dtype planted back (the upscaler's encode call)")


def encoder_input_says(dtype_expr: str) -> str:
    """What the engine's _encoder_input says for a uint8 tile with that dtype (a child process, so this probe stays torch-free): the exception, or OK and the value range."""
    code = textwrap.dedent(f'''
        import ast, torch
        # the function's own source out of the engine file: importing the package asks for a GPU (shared/attention.py reads the device capability at import)
        source = open(r"{ROOT / 'backend' / 'engine' / 'models' / 'ltx2' / 'ltx_core' / 'model' / 'video_vae' / 'video_vae.py'}", encoding="utf-8").read()
        node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "_encoder_input")
        namespace = {{"torch": torch}}
        exec(compile(ast.Module(body=[node], type_ignores=[]), "video_vae.py", "exec"), namespace)
        _encoder_input = namespace["_encoder_input"]
        tile = torch.tensor([0, 255, 128], dtype=torch.uint8).reshape(1, 1, 1, 1, 3)
        try:
            out = _encoder_input(tile, None, {dtype_expr})
        except RuntimeError as err:
            print("ERR " + str(err))
        else:
            print("OK", out.dtype, round(float(out.min()), 3), round(float(out.max()), 3))
    ''')
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300, env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": ""})
    lines = [line for line in done.stdout.splitlines() if line.startswith(("OK", "ERR"))]       # mmgp prints a banner on import: only the child's own line counts
    return lines[-1] if lines else "child failed: " + (done.stderr.strip() or done.stdout.strip())[-200:]


if importlib.util.find_spec("torch") is None:
    check(True, "cause of the dtype defect reproduced on CPU: skipped, this interpreter has no torch (run the probe with the engine's python to see it)")
else:
    said_none, said_bf16 = encoder_input_says("None"), encoder_input_says("torch.bfloat16")
    if said_none.startswith("child failed"):
        check(False, "cause of the dtype defect reproduced on CPU: the child process failed", said_none)
    else:
        check("can't be cast" in said_none, "cause reproduced on CPU: a uint8 tile with dtype=None is the in-place divide that cannot be cast to Byte", said_none)
        check(said_bf16 == "OK torch.bfloat16 -1.0 1.0", "and with dtype=bfloat16 it is a bfloat16 tile in [-1, 1]", said_bf16)

assert "torch" not in sys.modules, "config and the bridge's catalogue half must stay torch-free"

print("\nALL PASS" if failures == 0 else f"\n{failures} FAILED")
sys.exit(1 if failures else 0)

"""CPU probe: the engine bridge's pure helpers and the family specs. No torch, no GPU.

Every defect fixed while bringing the families up live (a missing upscaler entry, the file locator
pointing at the wrong folder, a black first frame) was visible in the specs or in a pure function,
and each cost a model load to find. This probe keeps them findable in seconds:

  1. ``checkpoint_search_roots``: the workspace weight store first, then the engine's own, no duplicates;
  3. the LTX families each name a latent upscaler of their own generation (2.3 vs 2.5);
  4. every file a live-tested family names resolves on disk;
  5. the Qwen Image 2.1 catalogue rows, specs and the feature report;
  7. the Prompt+ cut-out paragraph; 8. the attention label; 9. the served sizes.

The Python engine's own helpers this probe once ran (the conditioning frame, the RGBA prompt and plane helpers,
the latent previews, the cancel guard around ``pipeline.generate``, the loader keyword) are deleted with the
engine (handoff 2026-12-20) and went with their sections.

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

# -- 7. Prompt+ reference text (the rewrite is the core's own: probe_native_only_generate case P drives the inline branch) ------
from app.engine import prompt_plus                      # noqa: E402  (pure Python)

check("CUT-OUT" in prompt_plus.CUTOUT_TARGET and "no room" in prompt_plus.CUTOUT_TARGET,
      "Prompt+: the cut-out paragraph forbids an invented setting")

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
moved = [(f, size) for f, spec in eb.FAMILY_SPECS.items() if "size_grid" not in spec and f not in eb.NATIVE_LTX_FAMILIES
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
source = (ROOT / "backend" / "app" / "engine" / "engine_bridge.py").read_text(encoding="utf-8")
check("width, height = served_size(family, *selected)" in source and "served_width, served_height = served_size(family, width, height)" in source,
      "the native dispatch sizes its jobs through served_size (the picture stage and the LTX branch)")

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

assert "torch" not in sys.modules, "config and the bridge's catalogue half must stay torch-free"

print("\nALL PASS" if failures == 0 else f"\n{failures} FAILED")
sys.exit(1 if failures else 0)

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

print("\nALL PASS" if failures == 0 else f"\n{failures} FAILED")
sys.exit(1 if failures else 0)

"""Z-673: the uncensored LTX pair (ltx25_uncensored, ltx23_uncensored) takes a last frame.

The trace (msg-529) found that the worker's LTX path takes an end frame for the pair and the bridge already sends it
(engine_bridge.py L2301, image_end=end). Only two lists kept the last-frame slot shut: the gateway's
CONDITIONING_IMAGE_END (main.py) and the rack's END_FAMILIES (ConditioningRack.tsx). This probe pins that the three
move together: the pair joins both lists, the rack's START_ONLY_FAMILIES and the Z-667 'not wired' title are gone, and
the gateway list and the rack mirror are the same set.

It also names the one case the trace flagged: with control-video audio (audio letter "2", ltx2.py L1482) the pipeline
takes a frozen control video and skips the guiding images, so the end frame is not used. The Studio cannot reach that
case for the pair today, because the bridge never sends an audio letter; the probe pins that, so a change that starts
sending it goes red here instead of on the card.

Run: backend\\.venv\\Scripts\\python.exe tools\\ops\\probe_ltx_pair_end_frame.py   (exit 0 = ALL PASS)
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAIR = {"ltx25_uncensored", "ltx23_uncensored"}
FAILS: list[str] = []


def check(ok: bool, what: str, detail: str = "") -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {what}" + (f"  ({detail})" if detail and not ok else ""))
    if not ok:
        FAILS.append(what)


def read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def quoted_set(text: str, opener: str) -> set[str] | None:
    """The quoted names inside the first ``opener [...]`` / ``opener {...}`` literal that follows the opener."""
    i = text.find(opener)
    if i < 0:
        return None
    j = text.find("}" if "{" in opener else "]", i)
    return set(re.findall(r'"([a-z0-9_]+)"', text[i:j]))


def main() -> int:
    main_py = read("backend/app/main.py")
    rack = read("frontend/src/components/inspector/ConditioningRack.tsx")
    bridge = read("backend/app/engine/engine_bridge.py")
    ltx2 = read("backend/engine/models/ltx2/ltx2.py")
    distilled = read("backend/engine/models/ltx2/ltx_pipelines/distilled.py")

    print("section A: the gateway list (main.py CONDITIONING_IMAGE_END)")
    gate = quoted_set(main_py, "CONDITIONING_IMAGE_END = {")
    check(gate is not None and PAIR <= gate, "A the pair is in CONDITIONING_IMAGE_END", str(sorted(gate or [])))
    check(gate is not None and {"wan22", "h3_eros", "h3_fl2va", "ltx25_distilled", "ltx23_distilled", "sulphur"} <= gate,
          "A the other families stay in CONDITIONING_IMAGE_END")

    print("section B: the rack (ConditioningRack.tsx)")
    ends = quoted_set(rack, "const END_FAMILIES = new Set([")
    check(ends is not None and PAIR <= ends, "B the pair is in END_FAMILIES", str(sorted(ends or [])))
    check("START_ONLY_FAMILIES" not in rack and "startOnly" not in rack,
          "B START_ONLY_FAMILIES and startOnly are gone (no special case for the pair)")
    check("a last frame is not wired for it yet" not in rack,
          "B the Z-667 'not wired' title is replaced in the same commit")
    check("const takesStart = takesEnd && !imagesRefused" in rack, "B the first-frame gate is the end list's gate")

    print("section C: the two lists are the same set (mirror)")
    check(gate is not None and ends is not None and gate == ends,
          "C CONDITIONING_IMAGE_END == END_FAMILIES", f"gateway-only={sorted((gate or set()) - (ends or set()))} "
          f"rack-only={sorted((ends or set()) - (gate or set()))}")

    print("section D: the control-audio case, named (msg-529 caution)")
    check('audio_from_control_video = "2" in audio_prompt_type' in ltx2,
          "D the control-audio switch is the letter '2' (ltx2.py)")
    check("frozen_video_conditioning is None and guiding_images" in distilled,
          "D with a frozen control video the guiding images (the end frame) are skipped (distilled.py)")
    check("audio_prompt_type" not in bridge,
          "D the bridge never sends an audio letter, so the Studio cannot reach the frozen case for the pair")

    print("section E: the bridge already sends the end frame on the LTX path")
    check("end, control = _conditioning_tensors(end_image, guide_frames, width, height, guide_stride=_guide_clip.LTX_STRIDE)"
          in bridge and "input_prompt=prompt, n_prompt=negative, image_start=start, image_end=end," in bridge,
          "E the LTX generate call carries image_end=end")

    print()
    if FAILS:
        print(f"FAILED: {len(FAILS)} check(s)")
        return 1
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())

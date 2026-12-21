"""Z-673: the uncensored LTX pair (ltx25_uncensored, ltx23_uncensored) takes a last frame.

The trace (msg-529) found that the LTX path takes an end frame for the pair and the gateway already sends it. Only two
lists kept the last-frame slot shut: the gateway's
CONDITIONING_IMAGE_END (main.py) and the rack's END_FAMILIES (ConditioningRack.tsx). This probe pins that the three
move together: the pair joins both lists, the rack's START_ONLY_FAMILIES and the Z-667 'not wired' title are gone, and
the gateway list and the rack mirror are the same set.

Section E names what carries the end frame: the core's request spec (native_client._generate_spec, image_end). Until
2026-12-20 that was the Python LTX pipeline's generate call (engine_bridge, image_end=end), which also owned the one case
the trace flagged: with control-video audio (audio letter "2") it took a frozen control video and skipped the guiding
images, so the end frame was not used. The pipeline is deleted; what stays pinned is that neither the gateway nor the
core's spec builder names an audio letter, so the Studio still cannot reach such a case.

Run:  python tools/ops/probe_ltx_pair_end_frame.py   (exit 0 = ALL PASS)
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

    print("section D: no audio letter leaves the gateway (msg-529 caution)")
    spec_builder = read("backend/app/engine/ipc/native_client.py")
    check("audio_prompt_type" not in bridge and "audio_prompt_type" not in spec_builder,
          "D neither the bridge nor the core's spec builder names an audio letter")

    print("section E: the core's request spec carries the end frame")
    check('spec["image_end"] = {"inline_bytes": _b64_to_bytes(job["image_end_b64"])}' in spec_builder
          and 'spec["image_end"] = {"path": job["image_end_path"]}' in spec_builder,
          "E _generate_spec puts the job's last picture on the spec as image_end (bytes or path)")

    print()
    if FAILS:
        print(f"FAILED: {len(FAILS)} check(s)")
        return 1
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())

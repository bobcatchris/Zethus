"""Z-669: H3 spatial outpainting is always on for the FL2VA-block families with a control clip, and aspect-driven.

Argon msg-528/538: outpainting is declared on h3_eros and h3_fl2va (the FL2VA block), not on FastH3; the aspect of the
selected resolution sets the expansion; an always-on setting must change nothing when the clip already has the target
aspect. The H3 pipeline takes the clip on a canvas of the output size and crops the source's inner box out of it
(pipeline._outpainting_frame_location, _build_outpainting_mask), so the bridge places the clip itself: the margins are
resolve_outpainting_dims, the inner box is get_outpainting_frame_location with the pipeline's quantisation. The
bridge and the pipeline must call that function with the same arguments; a source pin holds them together.

  Section 1 (placement arithmetic, engine_bridge; torch in the bridge's import, no card):
  A  FL2VA with letter V and a 4:3 clip at 1280x720: placement on, the expansion is left and right only, and the inner
     box equals the pipeline's own get_outpainting_frame_location call for the same dims (quantize_margins=32)
  B  a clip that already has the target aspect (1280x720 and 2560x1440 at 1280x720): no placement (the job is unchanged)
  C  the gate: FastH3 never; h3_eros and h3_fl2va with V or VG only; no clip, or the letter "" never
  D  the canvas picture: 127.5 grey around the inner box (0.0 after normalisation), the source in the middle
  E  with no placement, _conditioning_tensors is what it was before Z-669 (stacked, normalised, shape (3, T, H, W))
  F  with a placement, the clip and the last frame are on the canvas (shape (3, T, H, W) and (3, H, W))
  Section 2 (source pins, read as text):
  G  the H3 branch computes the placement once and passes outpainting_dims to its one pipeline.generate call
  H  the bridge's placement uses quantize_margins=32 and block size 1, as the pipeline's helper does
  I  the scope is exactly h3_eros and h3_fl2va, and V and VG; the LTX and wan22 calls take no placement
  J  the pipeline still reads outpainting_dims at its generate signature (no pipeline change is needed for the aspect)

Run: backend\\.venv\\Scripts\\python.exe tools/ops/probe_h3_outpaint_aspect.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "backend" / "engine"))

from PIL import Image                                   # noqa: E402

from app.engine import engine_bridge as eb              # noqa: E402

FAILS: list[str] = []


def check(ok: bool, what: str) -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {what}")
    if not ok:
        FAILS.append(what)


def solid(width: int, height: int, colour=(255, 0, 0)) -> Image.Image:
    return Image.new("RGB", (width, height), colour)


def pipeline_location(height: int, width: int, dims):
    """The pipeline's own call (pipeline._outpainting_frame_location), reproduced with the same arguments."""
    from shared.utils.utils import get_outpainting_frame_location
    return get_outpainting_frame_location(height, width, list(dims), 1, quantize_margins=32)


def main() -> int:
    src = (ROOT / "backend" / "app" / "engine" / "engine_bridge.py").read_text(encoding="utf-8")
    pipe = (ROOT / "backend" / "engine" / "models" / "minimax_h3" / "pipeline.py").read_text(encoding="utf-8")
    W, H = 1280, 720

    print("Z-669 H3 spatial outpainting probe")
    print("section 1: placement arithmetic and the canvas (engine_bridge)")
    place = eb._h3_outpaint_placement([solid(800, 600)], "h3_fl2va", "V", W, H)
    check(place is not None, "A FL2VA with V and a 4:3 clip gets a placement (the aspect differs)")
    if place is not None:
        check(place["dims"][0] == 0.0 and place["dims"][1] == 0.0 and place["dims"][2] > 0 and place["dims"][3] > 0,
              f"A the expansion is left and right only (dims {place['dims']})")
        inner = pipeline_location(H, W, place["dims"])
        check((place["inner"][0], place["inner"][1], place["top"], place["left"]) == tuple(inner),
              f"A the inner box {place['inner']} at ({place['top']}, {place['left']}) equals the pipeline's call {tuple(inner)}")
        check(place["top"] + place["inner"][0] <= H and place["left"] + place["inner"][1] <= W,
              "A the inner box sits inside the canvas")

    check(eb._h3_outpaint_placement([solid(1280, 720)], "h3_fl2va", "V", W, H) is None,
          "B a 1280x720 clip at 1280x720 gets no placement (a no-op)")
    check(eb._h3_outpaint_placement([solid(2560, 1440)], "h3_fl2va", "V", W, H) is None,
          "B a 2560x1440 clip at 1280x720 (same aspect) gets no placement")

    check(eb._h3_outpaint_placement([solid(800, 600)], "h3_fasth3_omni", "V", W, H) is None,
          "C FastH3 never gets a placement (not declared)")
    check(eb._h3_outpaint_placement([solid(800, 600)], "h3_eros", "", W, H) is None,
          "C the letter '' (no control) never gets a placement")
    check(eb._h3_outpaint_placement([], "h3_eros", "VG", W, H) is None,
          "C no clip gets no placement")
    check(eb._h3_outpaint_placement([solid(800, 600)], "h3_eros", "VG", W, H) is not None,
          "C h3_eros with VG and a mismatched clip gets a placement")
    check(eb._h3_outpaint_placement([solid(800, 600)], "wan22", "V", W, H) is None,
          "C wan22 never gets a placement")

    if place is not None:
        canvas = eb._h3_canvas_tensor(solid(800, 600, (255, 0, 0)), W, H, place)
        check(tuple(canvas.shape) == (3, H, W), f"D the canvas is (3, {H}, {W}) (got {tuple(canvas.shape)})")
        check(float(canvas[0, 0, 0]) == 0.0 and float(canvas[1, 0, 0]) == 0.0 and float(canvas[2, 0, 0]) == 0.0,
              "D the border is grey (0.0 after normalisation)")
        cy = place["top"] + place["inner"][0] // 2
        cx = place["left"] + place["inner"][1] // 2
        red = [float(canvas[c, cy, cx]) for c in range(3)]
        check(red == [1.0, -1.0, -1.0], f"D the source sits in the inner box, red (got {red})")

    place_none = None
    guide = [solid(800, 600, (10, 20, 30)), solid(800, 600, (40, 50, 60))]
    plain = eb._conditioning_tensors(None, guide, W, H, placement=place_none)
    old = eb._conditioning_tensors(None, guide, W, H)
    check(tuple(plain[1].shape) == (3, 2, H, W),
          f"E with no placement the clip stacks to (3, 2, {H}, {W}) (got {tuple(plain[1].shape)})")
    import torch
    check(torch.equal(plain[1], old[1]), "E with no placement the clip is what the call gave before Z-669")

    if place is not None:
        end, clip = eb._conditioning_tensors(solid(800, 600), guide, W, H, placement=place)
        check(tuple(clip.shape) == (3, 2, H, W) and tuple(end.shape) == (3, H, W),
              f"F with a placement the clip is (3, 2, {H}, {W}) and the last frame (3, {H}, {W})")

    print("section 2: source pins (text)")
    h3_start = src.index('family in ("h3_eros", "h3_fl2va", "h3_fasth3_omni") or family.startswith("h3_")')
    h3_block = src[h3_start:h3_start + 4000]
    check(h3_block.count("_h3_outpaint_placement(") == 1, "G the H3 branch computes the placement once")
    check(h3_block.count("outpainting_dims=placement[") == 1,
          "G the H3 pipeline.generate call passes outpainting_dims once, from the placement")
    check(src.count("_h3_outpaint_placement(") == 2 and "def _h3_outpaint_placement(" in src,
          "G the placement helper is defined once and called only from the H3 branch")
    check("quantize_margins=32" in src[src.index("def _h3_outpaint_placement("):src.index("def _h3_canvas_tensor(")],
          "H the bridge's placement quantises like the pipeline (quantize_margins=32, block size 1)")
    check("get_outpainting_frame_location(height, width, dims, 1, quantize_margins=32)" in pipe,
          "H the pipeline's own helper uses the same call (block size 1, quantize_margins=32)")
    check('H3_OUTPAINT_FAMILIES = frozenset({"h3_eros", "h3_fl2va"})' in src
          and 'H3_OUTPAINT_GUIDE_MODES = frozenset({"V", "VG"})' in src,
          "I the scope is h3_eros and h3_fl2va, letters V and VG")
    # Z-670 (msg-542) gives the four LTX families their own placement (probe_ltx_outpaint.py); the scope pin moves with it
    check("guide_stride=_guide_clip.LTX_STRIDE, placement=placement)" in src,
          "I the LTX branch's _conditioning_tensors call takes the LTX placement (Z-670)")
    check(src.count("placement=placement)") == 2, "I only the H3 and LTX branches' _conditioning_tensors calls take a placement")
    check("def generate(" in pipe and "outpainting_dims=None" in pipe[pipe.index("def generate("):pipe.index("def generate(") + 4000],
          "J the H3 pipeline.generate still takes outpainting_dims (no pipeline change)")

    print("section 3: the Studio note (source pins)")
    rack = (ROOT / "frontend" / "src" / "components" / "inspector" / "ConditioningRack.tsx").read_text(encoding="utf-8")
    check('(family === "h3_fasth3_omni" || family === "h3_fasth3_omni_w4a8") && guideFrames.length > 0' in rack and "data-rack-h3-outpaint" in rack,
          "K the FastH3 note shows only for FastH3 with a control clip attached")
    check("FastH3 Omni has no spatial outpainting: a control clip of another shape is stretched to the selected resolution."
          in rack, "K the note names the true reason: no spatial outpainting, the clip is stretched")
    check(rack.count("data-rack-h3-outpaint") == 1, "K the note is rendered once")

    print()
    if FAILS:
        print(f"{len(FAILS)} FAILED:")
        for name in FAILS:
            print("  -", name)
        return 1
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())

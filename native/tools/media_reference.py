#!/usr/bin/env python3
"""The Python reference side of the native media library's parity goldens: torch-free, no card.

native/media is held to committed goldens, each written from this module and replayed here:

  * native/tests/data/outpaint_parity.json (native/tests/core/outpaint_test.cpp), written by tools/ops/gen_outpaint_parity.py:
    the outward spatial-outpainting placement, which ``media::outpaint_placement`` reproduces bit-for-bit (the same expanded
    canvas, inner box and top/left margins, or the same no-op). ``_outpaint_placement`` is the arithmetic and the five functions
    above it are its helper chain, the reference package's backend/engine/shared/utils/utils.py text, function for function (that
    module imports torchvision at its top, so they are copied here, never imported from there).
  * native/tests/data/media_image_parity.json and media_geometry_parity.json (media_image_test.cpp; gen_media_image_parity.py
    and gen_media_geometry_parity.py): the Qwen Image 2.1 reference-picture alignment ``_qwen21_ref_image`` and one outpaint canvas.

Until the Python generator was deleted (handoff 2026-12-20) these were engine_bridge functions on the gateway's job path; the
owner ruled the same day that the video models need no spatial outpainting. They are oracles now and live with the tools, not
on a production import path: the gateway has no outpaint code, and the one outpaint a job has is the core's own, for a Wan 2.2
first or last picture. The family wrappers keep the two facts they read off the gateway's tables beside them (H3_SIZE_SNAP,
LTX_STAGE_GRID); the placement's one import line, of the helper chain from the reference package, is gone because the chain is
here. Python's banker's round() and int() truncation are the parity-critical details; the golden pins them.

  python native/tools/media_reference.py     # replays outpaint_parity.json: every case, every field, exactly
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]

# engine_bridge's constants (492c6142b)
H3_OUTPAINT_FAMILIES = frozenset({"h3_eros", "h3_fl2va"})    # Z-669: FastH3 is not declared (msg-528)
H3_OUTPAINT_GUIDE_MODES = frozenset({"V", "VG"})             # the control letters the Studio sends with a clip (H3 and LTX)
LTX_OUTPAINT_FAMILIES = frozenset({"ltx25_distilled", "ltx23_distilled", "ltx25_uncensored", "ltx23_uncensored", "sulphur"})   # Z-670 (msg-542, amended msg-546): the four LTX families and sulphur (V on the gateway list)
QWEN21_OUTPAINT_FAMILIES = frozenset({"qwen21_turbo", "qwen21_base", "qwen21_noctq"})
OUTPAINT_MAX_EDGE = 1920
OUTPAINT_MAX_AREA = 1920 * 1088  # ~1080p pixel budget ceiling for GPU safety
QWEN21_OUTPAINT_MAX_EDGE = 2560
QWEN21_OUTPAINT_MAX_AREA = 2048 * 2048
OUTPAINT_ASPECT_TOLERANCE = 0.03
# the wrappers read these two facts off the gateway's tables: FAMILY_SPECS[family]["size_snap"] and LTX_STAGE_GRID
H3_SIZE_SNAP = {"h3_eros": 16, "h3_fl2va": 16}
LTX_STAGE_GRID = 64


# ---- the helper chain: the reference package's shared/utils/utils.py, verbatim --------------------------------

def parse_outpainting_ratio(outpainting_ratio):
    ratio = "" if outpainting_ratio is None else str(outpainting_ratio).strip()
    if len(ratio) == 0:
        return None
    ratio = ratio.split(":")
    if len(ratio) != 2:
        return None
    try:
        width_ratio, height_ratio = float(ratio[0]), float(ratio[1])
    except (TypeError, ValueError):
        return None
    return None if width_ratio <= 0 or height_ratio <= 0 else width_ratio / height_ratio


def _split_outpainting_padding(total_padding, before_weight, after_weight):
    total_padding = max(0, int(total_padding))
    if total_padding == 0:
        return 0, 0
    before_weight = max(0.0, float(before_weight))
    after_weight = max(0.0, float(after_weight))
    if before_weight == after_weight:
        before_padding = total_padding // 2
    elif before_weight == 0:
        before_padding = 0
    elif after_weight == 0:
        before_padding = total_padding
    else:
        before_padding = round(total_padding * before_weight / (before_weight + after_weight))
    before_padding = max(0, min(total_padding, int(before_padding)))
    return before_padding, total_padding - before_padding


def resolve_outpainting_dims(frame_height, frame_width, outpainting_dims, outpainting_ratio = ""):
    target_ratio = parse_outpainting_ratio(outpainting_ratio)
    if outpainting_dims is None:
        return None if target_ratio is None else [0.0, 0.0, 0.0, 0.0]
    outpainting_top, outpainting_bottom, outpainting_left, outpainting_right = [max(0.0, float(v)) for v in outpainting_dims]
    if target_ratio is None or frame_height <= 0 or frame_width <= 0:
        return [outpainting_top, outpainting_bottom, outpainting_left, outpainting_right]

    source_ratio = frame_width / frame_height
    if source_ratio < target_ratio:
        total_padding = max(0, round(frame_height * target_ratio - frame_width))
        left_padding, right_padding = _split_outpainting_padding(total_padding, outpainting_left, outpainting_right)
        return [0.0, 0.0, 100.0 * left_padding / frame_width, 100.0 * right_padding / frame_width]
    if source_ratio > target_ratio:
        total_padding = max(0, round(frame_width / target_ratio - frame_height))
        top_padding, bottom_padding = _split_outpainting_padding(total_padding, outpainting_top, outpainting_bottom)
        return [100.0 * top_padding / frame_height, 100.0 * bottom_padding / frame_height, 0.0, 0.0]
    return [0.0, 0.0, 0.0, 0.0]


def _quantize_outpainting_axis(before, inner, total, quantum):
    quantum = int(quantum or 0)
    if quantum <= 1:
        return inner, before
    after = total - before - inner
    before = max(0, int(round(before / quantum) * quantum))
    after = max(0, int(round(after / quantum) * quantum))
    min_inner = quantum if total >= quantum else 1
    overflow = before + after + min_inner - total
    if overflow > 0:
        if after >= before:
            after = max(0, after - int(math.ceil(overflow / quantum) * quantum))
        else:
            before = max(0, before - int(math.ceil(overflow / quantum) * quantum))
    inner = total - before - after
    return inner, before


def  get_outpainting_frame_location(final_height, final_width,  outpainting_dims, block_size = 8, outpainting_ratio = "", source_height = None, source_width = None, quantize_margins = 0):
    if source_height is not None and source_width is not None:
        outpainting_dims = resolve_outpainting_dims(source_height, source_width, outpainting_dims, outpainting_ratio)
    outpainting_top, outpainting_bottom, outpainting_left, outpainting_right= outpainting_dims
    raw_height = int(final_height / ((100 + outpainting_top + outpainting_bottom) / 100))
    height = int(raw_height / block_size) * block_size
    extra_height = raw_height - height
          
    raw_width = int(final_width / ((100 + outpainting_left + outpainting_right) / 100)) 
    width = int(raw_width / block_size) * block_size
    extra_width = raw_width - width  
    margin_top = int(outpainting_top/(100 + outpainting_top + outpainting_bottom) * final_height)
    if extra_height != 0 and (outpainting_top + outpainting_bottom) != 0:
        margin_top += int(outpainting_top / (outpainting_top + outpainting_bottom) * extra_height)
    if (margin_top + height) > final_height or outpainting_bottom == 0: margin_top = final_height - height
    margin_left = int(outpainting_left/(100 + outpainting_left + outpainting_right) * final_width)
    if extra_width != 0 and (outpainting_left + outpainting_right) != 0:
        margin_left += int(outpainting_left / (outpainting_left + outpainting_right) * extra_width)
    if (margin_left + width) > final_width or outpainting_right == 0: margin_left = final_width - width
    if quantize_margins:
        height, margin_top = _quantize_outpainting_axis(margin_top, height, final_height, quantize_margins)
        width, margin_left = _quantize_outpainting_axis(margin_left, width, final_width, quantize_margins)
    return height, width, margin_top, margin_left


# ---- the alignment and the placement: engine_bridge's, verbatim -------------------------------------------------
def _qwen21_ref_image(image, width: int, height: int):
    """Align a Qwen Image 2.1 reference image to its 32-pixel patch/VAE grid.

    Qwen3-VL's processor requires both dimensions to be multiples of
    ``patch_size * merge_size`` (32 px), and Qwen Image 2.1's VAE requires
    multiples of 16 px. Matches the reference ``fit_into_canvas=0, block_size=32``
    pixel-budget scaling: preserves the image's aspect ratio at roughly the target
    canvas pixel area, snapped to multiples of 32 (minimum 32 px).
    """
    import math
    from PIL import Image
    src_w, src_h = image.size
    if src_w <= 0 or src_h <= 0:
        return image
    target_area = max(32, int(width)) * max(32, int(height))
    scale = math.sqrt(target_area / (src_w * src_h))
    new_w = max(32, round(src_w * scale / 32) * 32)
    new_h = max(32, round(src_h * scale / 32) * 32)
    if (new_w, new_h) == (src_w, src_h):
        return image
    return image.resize((new_w, new_h), resample=Image.Resampling.LANCZOS)


def _round_half_up_grid(value: float, grid: int, minimum: int) -> int:
    import math
    snapped = int(math.floor(value / grid + 0.5)) * grid
    return max(minimum, snapped)


def _h3_outpaint_placement(
    guide_frames,
    family: str,
    guide_mode: str,
    width: int,
    height: int,
    *,
    outpaint_enabled: bool | None = None,
    outpaint_fit_aspect: bool | None = None,
    outpaint_margins=None,
    expand_outward: bool = False,
):
    """Z-669: where a control clip sits on the spatial-outpainting canvas, or None when nothing is expanded.

    Uses ``quantize_margins=32`` to match H3's ``pipeline._outpainting_frame_location`` pixel-for-pixel.
    When called from generation dispatch (``expand_outward=True`` or explicit outpaint options), expands the
    canvas outward around the control clip/image instead of shrinking the control image down."""
    if family not in H3_OUTPAINT_FAMILIES:
        return None
    return _outpaint_placement(
        guide_frames,
        guide_mode,
        width,
        height,
        quantize_margins=32,
        grid_snap=H3_SIZE_SNAP[family],
        outpaint_enabled=outpaint_enabled,
        outpaint_fit_aspect=outpaint_fit_aspect,
        outpaint_margins=outpaint_margins,
        expand_outward=expand_outward,
    )


def _ltx_outpaint_placement(
    guide_frames,
    family: str,
    guide_mode: str,
    width: int,
    height: int,
    selected=None,
    *,
    outpaint_enabled: bool | None = None,
    outpaint_fit_aspect: bool | None = None,
    outpaint_margins=None,
    expand_outward: bool = False,
):
    """Z-670: where an LTX control clip sits on the outpainting canvas, or None. Quantises at 0 to match
    ``inpainting._get_outpainting_inner_rect``."""
    if family not in LTX_OUTPAINT_FAMILIES:
        return None
    return _outpaint_placement(
        guide_frames,
        guide_mode,
        width,
        height,
        quantize_margins=0,
        selected=selected,
        grid_snap=LTX_STAGE_GRID,
        outpaint_enabled=outpaint_enabled,
        outpaint_fit_aspect=outpaint_fit_aspect,
        outpaint_margins=outpaint_margins,
        expand_outward=expand_outward,
    )


def _qwen21_outpaint_placement(
    image,
    family: str,
    width: int,
    height: int,
    selected=None,
    *,
    outpaint_enabled: bool | None = None,
    outpaint_fit_aspect: bool | None = None,
    outpaint_margins=None,
    repaint=None,
):
    """Spatial outpainting placement for Qwen Image 2.1 (Red Canvas pipeline).

    Uses ``quantize_margins=32`` and ``grid_snap=32`` to match
    ``models.qwen21.pipeline.crop_outpainting_source`` (``OUTPAINTING_ALIGNMENT = 32``)."""
    if family not in QWEN21_OUTPAINT_FAMILIES or image is None or repaint is not None:
        return None
    placement = _outpaint_placement(
        [image],
        "V",
        width,
        height,
        quantize_margins=32,
        selected=selected,
        grid_snap=32,
        max_edge=QWEN21_OUTPAINT_MAX_EDGE,
        max_area=QWEN21_OUTPAINT_MAX_AREA,
        outpaint_enabled=outpaint_enabled,
        outpaint_fit_aspect=outpaint_fit_aspect,
        outpaint_margins=outpaint_margins,
        expand_outward=True,
    )
    if placement is None:
        return None
    inner_h, inner_w = placement["inner"]
    if min(inner_h, inner_w) < 32:
        return None
    return placement


def _outpaint_placement(
    guide_frames,
    guide_mode: str,
    width: int,
    height: int,
    quantize_margins: int,
    selected=None,
    *,
    grid_snap: int = 16,
    max_edge: int = OUTPAINT_MAX_EDGE,
    max_area: int = OUTPAINT_MAX_AREA,
    outpaint_enabled: bool | None = None,
    outpaint_fit_aspect: bool | None = None,
    outpaint_margins=None,
    expand_outward: bool = False,
):
    """Compute spatial outpainting margins, expanded canvas size, and inner box."""
    import math
    if outpaint_enabled is False:
        return None
    if guide_mode not in H3_OUTPAINT_GUIDE_MODES or not guide_frames:
        return None
    source_width, source_height = guide_frames[0].size
    if source_width <= 0 or source_height <= 0:
        return None

    raw_margins = [min(200.0, max(0.0, float(v))) for v in (outpaint_margins or (0.0, 0.0, 0.0, 0.0))]
    if len(raw_margins) != 4:
        raw_margins = [0.0, 0.0, 0.0, 0.0]

    use_outward = bool(
        expand_outward
        or outpaint_enabled is not None
        or outpaint_fit_aspect is not None
        or outpaint_margins is not None
    )
    if not use_outward:
        if selected is not None and not any(resolve_outpainting_dims(source_height, source_width, [0.0, 0.0, 0.0, 0.0], f"{selected[0]}:{selected[1]}")):
            return None
        dims = [float(v) for v in resolve_outpainting_dims(source_height, source_width, [0.0, 0.0, 0.0, 0.0], f"{width}:{height}")]
        if not any(dims):
            return None
        inner_height, inner_width, top, left = get_outpainting_frame_location(height, width, dims, 1, quantize_margins=quantize_margins)
        return {"dims": dims, "inner": (inner_height, inner_width), "top": top, "left": left, "width": width, "height": height}

    fit_aspect = True if outpaint_fit_aspect is None else bool(outpaint_fit_aspect)
    if fit_aspect:
        aspect_ref = selected if selected is not None else (width, height)
        if not any(raw_margins) and aspect_ref[0] > 0 and aspect_ref[1] > 0:
            src_ratio = source_width / source_height
            tgt_ratio = aspect_ref[0] / aspect_ref[1]
            if abs(src_ratio - tgt_ratio) / tgt_ratio <= OUTPAINT_ASPECT_TOLERANCE:
                return None
        dims = [float(v) for v in resolve_outpainting_dims(source_height, source_width, raw_margins, f"{aspect_ref[0]}:{aspect_ref[1]}")]
    else:
        dims = raw_margins
    if not any(v > 0.0 for v in dims):
        return None

    raw_h = source_height * (100.0 + dims[0] + dims[1]) / 100.0
    raw_w = source_width * (100.0 + dims[2] + dims[3]) / 100.0
    raw_area = raw_w * raw_h
    if raw_area <= 0.0:
        return None
    target_area = max(1, int(width) * int(height))
    edge_limit = max(int(max_edge), int(width), int(height))
    area_limit = max(target_area, int(max_area))
    scale = 1.0
    if raw_area < target_area:
        scale = math.sqrt(target_area / raw_area)
    if max(raw_w * scale, raw_h * scale) > edge_limit or (raw_area * scale * scale) > area_limit:
        scale = min(
            scale if raw_area < target_area else 1.0,
            edge_limit / max(raw_w, raw_h),
            math.sqrt(area_limit / raw_area),
        )
    snap = max(16, int(grid_snap))
    min_side = max(64, snap)
    out_w = min(edge_limit, _round_half_up_grid(raw_w * scale, snap, min_side))
    out_h = min(edge_limit, _round_half_up_grid(raw_h * scale, snap, min_side))
    while out_w * out_h > area_limit and (out_w > min_side or out_h > min_side):
        if out_w >= out_h and out_w > min_side:
            out_w -= snap
        else:
            out_h -= snap

    inner_height, inner_width, top, left = get_outpainting_frame_location(out_h, out_w, dims, 1, quantize_margins=quantize_margins)
    if inner_height >= out_h and inner_width >= out_w:
        return None
    return {"dims": dims, "inner": (inner_height, inner_width), "top": top, "left": left, "width": out_w, "height": out_h}


def placement(inp: dict):
    """The placement (or None) for one golden case: the same call gen_outpaint_parity.py makes when it writes the golden."""
    img = Image.new("RGB", (max(0, inp["source_width"]), max(0, inp["source_height"])))
    sel = inp["selected"]
    return _outpaint_placement(
        [img],
        inp["guide_mode"],
        inp["width"],
        inp["height"],
        inp["quantize_margins"],
        tuple(sel) if sel is not None else None,
        grid_snap=inp["grid_snap"],
        max_edge=inp["max_edge"],
        max_area=inp["max_area"],
        outpaint_enabled=inp["outpaint_enabled"],
        outpaint_fit_aspect=inp["outpaint_fit_aspect"],
        outpaint_margins=inp["outpaint_margins"],
        expand_outward=inp["expand_outward"],
    )


def replay(golden: Path) -> tuple[int, int, list[str]]:
    """(cases, matched, the first mismatches) of the committed golden against this module's arithmetic."""
    cases = json.loads(golden.read_text(encoding="utf-8"))["cases"]
    bad = []
    for index, case in enumerate(cases):
        res = placement(case["input"])
        mine = None if res is None else {"dims": list(res["dims"]), "inner": list(res["inner"]), "top": res["top"], "left": res["left"],
                                         "width": res["width"], "height": res["height"]}
        if mine != case["result"]:
            bad.append(f"case {index}: golden {case['result']} vs reference {mine}")
    return len(cases), len(cases) - len(bad), bad[:5]


def main() -> int:
    total, matched, bad = replay(ROOT / "native" / "tests" / "data" / "outpaint_parity.json")
    for line in bad:
        print("[FAIL]", line)
    print(f"[{'PASS' if matched == total else 'FAIL'}] outpaint_parity: {matched} of {total} cases match the committed golden")
    return 0 if matched == total and total > 0 else 1


if __name__ == "__main__":
    sys.exit(main())

"""Z-670: LTX spatial outpainting on the control clip, aspect-driven and automatic (Argon msg-542).

The owner (04:48) asked for Enable Spatial Outpainting on the control video at the selected aspect, automatically, with no
options. Argon's msg-542 confirmed the outpaint-only slice: the four LTX families and sulphur (msg-546), a control clip with a V letter (VG on the
uncensored pair), the placement at the LTX quantisation (0), outpainting_dims on the generate call, a matching aspect untouched,
and the outpaint IC-LoRA attached exactly when the expansion is. Inject frames (the F letter) is NOT in this slice: the vendored
handler's refusal stands until the owner's explicit word.

The LTX grid serves a selected 1280x720 on a 64 grid (served_size: 1280x704 today), so the expansion is decided against the
selected size and the canvas is the served size. The LTX pipeline reads its inner rect with get_outpainting_frame_location and no quantisation
(inpainting._get_outpainting_inner_rect); the bridge must match it, and the H3 quantisation of 32 would not.

    Section 1  placement arithmetic (engine_bridge; CPU, no card)
  A  distilled with V, a 4:3 clip at the selected 1280x720 (served on the 64 grid): the expansion is left and right only, and the
     inner rect equals the LTX pipeline's own _get_outpainting_inner_rect for the same dims
  B  the clip has the selected aspect (1920x1080 at 1280x720): no placement, though the served canvas is 1280x768
  B2 the served canvas already has the clip's aspect (1280x768 clip): no placement
  C  the four LTX families and sulphur take V (distilled and sulphur) and VG (uncensored); FastH3 and the H3 families never; the letter ""
     and F never; no clip never
  D  quantisation: the trap is live (quantise 32 moves the inner box for this clip) and the LTX placement is the quantise-0 rect
  E  the canvas: the clip and the start picture sit on the canvas; the border is grey (0.0 after normalisation)
  F  with no placement the LTX conditioning is what it was before Z-670 (stacked, normalised)
    Section 2  the adapter (engine_bridge; CPU, the file must be on disk)
  G  the outpaint IC-LoRA entry is returned exactly when the expansion applies (none for a matching aspect, "", F,
     FastH3, or no clip)
  H  the entry resolves to the file on disk; the LTX adapter steering passes it as an IC-LoRA with the Z-665 phase-2 rule, and
     its downscale factor is 1 (no ref ratio in its name)
    Section 3  source pins (text)
  I  the LTX branch computes the placement from the selected size, starts the picture on the canvas only with a placement, and
     passes outpainting_dims only when there is one
  J  dispatch merges the adapter into the set the profile loads
  K  the scope is exactly the four LTX families, and the adapter name is the handler's outpaint IC-LoRA

Run: backend\\.venv\\Scripts\\python.exe tools/ops/probe_ltx_outpaint.py
"""
from __future__ import annotations

import base64
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "backend" / "engine"))

from PIL import Image                                   # noqa: E402

from app.engine import engine_bridge as eb              # noqa: E402

FAILS: list[str] = []
DIST = "ltx25_distilled"
UNCEN = "ltx25_uncensored"
SELECTED = (1280, 720)


def check(ok: bool, what: str) -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {what}")
    if not ok:
        FAILS.append(what)


def solid(width: int, height: int, colour=(255, 0, 0)) -> Image.Image:
    return Image.new("RGB", (width, height), colour)


def b64(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def job_for(guides, mode: str, resolution: str = "1280x720") -> dict:
    return {"guide_frames": [b64(g) for g in guides], "guide_mode": mode, "resolution": resolution}


def main() -> int:
    from models.ltx2.inpainting import _get_outpainting_inner_rect
    from shared.utils.utils import get_outpainting_frame_location, resolve_outpainting_dims

    src = (ROOT / "backend" / "app" / "engine" / "engine_bridge.py").read_text(encoding="utf-8")
    handler = (ROOT / "backend" / "engine" / "models" / "ltx2" / "ltx2_handler.py").read_text(encoding="utf-8")
    W, H = eb.served_size(DIST, *SELECTED)
    NO_TOP = [0.0, 0.0, 0.0, 0.0]

    print("Z-670 LTX spatial outpainting probe")
    print("section 1: placement arithmetic and the canvas (engine_bridge)")
    check(W == 1280 and H % 64 == 0 and H != SELECTED[1],
          f"setup: the LTX grid serves the selected 1280x720 as {W}x{H} (a 64 multiple, not the selection): the canvas differs")
    place = eb._ltx_outpaint_placement([solid(800, 600)], DIST, "V", W, H, SELECTED)
    check(place is not None, "A distilled with V and a 4:3 clip at the selected 1280x720 gets a placement")
    if place is not None:
        dims = place["dims"]
        check(dims[0] == 0 and dims[1] == 0 and dims[2] > 0 and dims[3] > 0,
              f"A the expansion is left and right only (dims {dims})")
        rect = _get_outpainting_inner_rect(H, W, dims)
        mine = (place["top"], place["top"] + place["inner"][0], place["left"], place["left"] + place["inner"][1])
        check(rect == mine,
              f"A the inner rect {mine} equals the LTX pipeline's own _get_outpainting_inner_rect {rect}")

    check(eb._ltx_outpaint_placement([solid(1920, 1080)], DIST, "V", W, H, SELECTED) is None,
          f"B a 16:9 clip at the selected 1280x720 gets no placement (the served {W}x{H} is only the render grid)")
    check(eb._ltx_outpaint_placement([solid(W, H)], DIST, "V", W, H, SELECTED) is None,
          f"B2 a {W}x{H} clip on the served canvas gets no placement")

    for family in sorted(eb.LTX_OUTPAINT_FAMILIES):
        mode = "VG" if "uncensored" in family else "V"
        check(eb._ltx_outpaint_placement([solid(800, 600)], family, mode, W, H, SELECTED) is not None,
              f"C {family} with {mode} gets a placement")
    check(eb._ltx_outpaint_placement([solid(800, 600)], "sulphur", "V", W, H, SELECTED) is not None,
          "C sulphur with V gets a placement (one of the five families, msg-546)")
    check(eb._ltx_outpaint_placement([solid(800, 600)], "h3_fasth3_omni", "V", W, H, SELECTED) is None,
          "C an H3 family never gets an LTX placement")
    check(eb._ltx_outpaint_placement([solid(800, 600)], DIST, "", W, H, SELECTED) is None,
          "C the letter '' never gets a placement")
    check(eb._ltx_outpaint_placement([solid(800, 600)], DIST, "F", W, H, SELECTED) is None,
          "C the letter F (inject frames) never gets a placement: it is not in this slice")
    check(eb._ltx_outpaint_placement([], DIST, "V", W, H, SELECTED) is None,
          "C no clip gets no placement")

    trap = solid(880, 800)
    dims_trap = resolve_outpainting_dims(800, 880, NO_TOP, f"{W}:{H}")
    q0 = get_outpainting_frame_location(H, W, dims_trap, 1)
    q32 = get_outpainting_frame_location(H, W, dims_trap, 1, quantize_margins=32)
    check(tuple(q0) != tuple(q32), f"D the trap is live: quantise 32 moves the inner box ({tuple(q0)} vs {tuple(q32)})")
    trap_place = eb._ltx_outpaint_placement([trap], DIST, "V", W, H, SELECTED)
    check(trap_place is not None and (trap_place["inner"][0], trap_place["inner"][1], trap_place["top"], trap_place["left"]) == tuple(q0),
          "D the LTX placement is the pipeline's quantise-0 rect, not the quantise-32 one")

    if place is not None:
        guide = [solid(800, 600, (10, 20, 30)), solid(800, 600, (40, 50, 60))]
        end, clip = eb._conditioning_tensors(solid(800, 600), guide, W, H, placement=place)
        check(tuple(clip.shape) == (3, 2, H, W) and tuple(end.shape) == (3, H, W),
              f"E the clip is (3, 2, {H}, {W}) and the start picture (3, {H}, {W}) on the canvas")
        start = eb._h3_canvas_tensor(solid(800, 600), W, H, place)
        check(float(start[0, 0, 0]) == 0.0 and float(start[1, 0, 0]) == 0.0 and float(start[2, 0, 0]) == 0.0,
              "E the border of the start picture is grey (0.0 after normalisation)")
    plain = eb._conditioning_tensors(None, [solid(800, 600, (10, 20, 30)), solid(800, 600, (40, 50, 60))], W, H)
    check(tuple(plain[1].shape) == (3, 2, H, W), f"F with no placement the clip stacks to (3, 2, {H}, {W}) (got {tuple(plain[1].shape)})")

    print("section 2: the outpaint IC-LoRA entry (engine_bridge)")
    entry = eb._ltx_outpaint_adapter(job_for([solid(800, 600)], "V"), DIST)
    check(entry == [{"name": eb.LTX_OUTPAINT_ADAPTER, "strength": 1.0}],
          f"G a distilled V clip at a different aspect attaches the outpaint IC-LoRA (got {entry})")
    check(eb._ltx_outpaint_adapter(job_for([solid(1920, 1080)], "V"), DIST) == [],
          "G a clip at the selected aspect attaches nothing")
    check(eb._ltx_outpaint_adapter(job_for([solid(800, 600)], ""), DIST) == [], "G the letter '' attaches nothing")
    check(eb._ltx_outpaint_adapter(job_for([solid(800, 600)], "F"), DIST) == [], "G the letter F attaches nothing")
    check(eb._ltx_outpaint_adapter(job_for([solid(800, 600)], "V"), "sulphur") == [{"name": eb.LTX_OUTPAINT_ADAPTER, "strength": 1.0}], "G sulphur with V attaches the outpaint IC-LoRA (msg-546)")
    check(eb._ltx_outpaint_adapter(job_for([solid(800, 600)], "V"), "h3_fasth3_omni") == [], "G FastH3 attaches nothing")
    check(eb._ltx_outpaint_adapter({"guide_frames": [], "guide_mode": "V", "resolution": "1280x720"}, DIST) == [],
          "G no clip attaches nothing")
    uncen = eb._ltx_outpaint_adapter(job_for([solid(800, 600)], "VG"), UNCEN)
    check(uncen == [{"name": eb.LTX_OUTPAINT_ADAPTER, "strength": 1.0}],
          "G the uncensored pair with VG attaches the outpaint IC-LoRA too")

    try:
        resolved = eb.resolve_loras(entry)
    except eb.LoraRefused as exc:
        # a missing store is one named FAIL line, not a crash: the gate's log says which file and where it looked
        check(False, f"H the outpaint IC-LoRA is on disk in the LoRA store (ckpts/loras): named refusal: {exc}")
        resolved = []
    else:
        check(len(resolved) == 1 and Path(resolved[0]["path"]).is_file(),
              "H the outpaint IC-LoRA is on disk in the LoRA store (ckpts/loras)")
    if resolved:
        paths, slists, record = eb.ltx_adapter_steering(resolved)
        check(paths == [resolved[0]["path"]], "H the adapter steering passes the outpaint IC-LoRA as the one adapter")
        check(record["loras_passed"] == [eb.LTX_OUTPAINT_ADAPTER]
              and record["ic_lora_phase2_multiplier"] == eb.IC_LORA_PHASE2_MULTIPLIER,
              f"H the record names it and takes the Z-665 IC phase-2 multiplier ({record['ic_lora_phase2_multiplier']})")
        check(eb._ltx_ic_factor(paths) == 1, "H the downscale factor is 1 (no ref ratio in the adapter's name)")

    print("section 3: source pins (text)")
    ltx_start = src.index("if family.startswith(\"ltx\") or family == \"sulphur\":")
    ltx_end = src.index("if family in (\"krea_noct\",", ltx_start)
    ltx_block = src[ltx_start:ltx_end]
    ltx_compact = " ".join(ltx_block.split())
    check("placement = _ltx_outpaint_placement( guide_frames, family, guide_mode, width, height, selected_size," in ltx_compact,
          "I the LTX branch computes the placement from the selected size")
    check(ltx_block.index("placement = _ltx_outpaint_placement(") < ltx_block.index("start = _h3_canvas_tensor(image, width, height, placement)"),
          "I the placement comes before the start picture that uses it")
    check("guide_stride=_guide_clip.LTX_STRIDE, placement=placement)" in ltx_block,
          "I the LTX _conditioning_tensors call takes the placement")
    check('**({"outpainting_dims": placement["dims"]} if placement is not None else {})' in ltx_block,
          "I outpainting_dims reaches the LTX generate only when there is a placement")
    gen_start = src.index("def _generate_family(")
    selected_at = src.index("selected_size = (width, height)", gen_start)
    served_at = src.index("width, height = served_size(handle[\"family\"], width, height)", gen_start)
    check(selected_at < served_at, "I the selected size is captured before the family's grid snap")
    check(src.count("_ltx_outpaint_placement(") == 3,
          "I the LTX placement is defined once and called from the LTX branch and the adapter decision only")
    check("merged_loras = preset_loras + list(job.get(\"loras\") or []) + _ltx_outpaint_adapter(job, family)" in src,
          "J dispatch merges the outpaint IC-LoRA into the set the profile loads")
    check('LTX_OUTPAINT_FAMILIES = frozenset({"ltx25_distilled", "ltx23_distilled", "ltx25_uncensored", "ltx23_uncensored", "sulphur"})' in src,
          "K the scope is exactly the four LTX families and sulphur")
    check('"outpaint_lora": "ltx-2.3-22b-ic-lora-outpaint.safetensors"' in handler,
          "K the adapter name is the handler's outpaint IC-LoRA")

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

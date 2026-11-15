"""Generate the committed outward-outpaint placement parity golden (Z-841 Step 1c).

The native media library (native/media) must reproduce the reference outward spatial-outpainting
placement bit-for-bit: the same expanded canvas size, inner box, and top/left margins, or the same
no-op (None). This script is the reference side: it calls engine_bridge._outpaint_placement (the
authority the Studio dispatch uses) across a broad, deterministic case matrix and captures the
placement dict (or null). The host ctest reads the committed golden, computes the placement natively,
and compares every field exactly.

The core arithmetic chain ported is: parse_outpainting_ratio, _split_outpainting_padding,
resolve_outpainting_dims, _quantize_outpainting_axis, get_outpainting_frame_location,
_round_half_up_grid, and _outpaint_placement. Python's banker's round() (round-half-to-even) and
int() truncation-toward-zero are the parity-critical details; the golden pins them.

CPU-only: imports engine_bridge but loads no GPU weights and starts no server.
The golden is committed; refresh by hand when the case matrix changes.

Run:  backend/.venv/Scripts/python.exe tools/ops/gen_outpaint_parity.py
"""
from __future__ import annotations

import itertools
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "backend" / "engine"))

OUT = ROOT / "native" / "tests" / "data" / "outpaint_parity.json"

from PIL import Image                                   # noqa: E402
from app.engine import engine_bridge as eb              # noqa: E402

DEF_EDGE = eb.OUTPAINT_MAX_EDGE
DEF_AREA = eb.OUTPAINT_MAX_AREA
Q21_EDGE = eb.QWEN21_OUTPAINT_MAX_EDGE
Q21_AREA = eb.QWEN21_OUTPAINT_MAX_AREA


def placement(inp: dict):
    img = Image.new("RGB", (max(0, inp["source_width"]), max(0, inp["source_height"])))
    sel = inp["selected"]
    return eb._outpaint_placement(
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


def case(source_width, source_height, width, height, *, guide_mode="V", quantize_margins=32,
         selected=None, grid_snap=16, max_edge=DEF_EDGE, max_area=DEF_AREA,
         outpaint_enabled=True, outpaint_fit_aspect=None, outpaint_margins=None, expand_outward=True):
    return {
        "source_width": source_width, "source_height": source_height,
        "guide_mode": guide_mode, "width": width, "height": height,
        "quantize_margins": quantize_margins,
        "selected": list(selected) if selected is not None else None,
        "grid_snap": grid_snap, "max_edge": max_edge, "max_area": max_area,
        "outpaint_enabled": outpaint_enabled, "outpaint_fit_aspect": outpaint_fit_aspect,
        "outpaint_margins": list(outpaint_margins) if outpaint_margins is not None else None,
        "expand_outward": expand_outward,
    }


def explicit_cases() -> list[dict]:
    # The probe's named scenarios (A1/A2/B/C/D/E/F/G/G2) expressed against the core, plus edges.
    return [
        case(768, 1024, 832, 480, outpaint_fit_aspect=True, outpaint_margins=[0, 0, 0, 0]),   # A1 H3
        case(768, 1024, 1280, 704, quantize_margins=32, grid_snap=64, selected=(1280, 720),
             outpaint_fit_aspect=True, outpaint_margins=[0, 0, 0, 0]),                        # A2 LTX
        case(1024, 1024, 832, 480),                                                          # B square
        case(1920, 1080, 832, 480),                                                          # C no-op H3
        case(1920, 1080, 1280, 704, grid_snap=64, selected=(1280, 720)),                     # C no-op LTX
        case(240, 320, 832, 480),                                                            # D upscale
        case(4000, 3000, 832, 480),                                                          # E huge clamp
        case(1280, 720, 1280, 704, grid_snap=64, selected=(1280, 720),
             outpaint_fit_aspect=False, outpaint_margins=[200, 200, 200, 200]),              # E extreme
        case(1280, 720, 1280, 704, grid_snap=64, selected=(1280, 720),
             outpaint_fit_aspect=False, outpaint_margins=[0, 0, 25, 25]),                    # F manual
        case(768, 1024, 832, 480, outpaint_enabled=False),                                   # G disabled
        case(768, 1024, 1376, 768, quantize_margins=32, grid_snap=32, max_edge=Q21_EDGE,
             max_area=Q21_AREA, selected=(1376, 768), outpaint_fit_aspect=True,
             outpaint_margins=[0, 0, 0, 0]),                                                # G2 qwen21
        case(1024, 1024, 1024, 1024, quantize_margins=32, grid_snap=32, max_edge=Q21_EDGE,
             max_area=Q21_AREA, selected=(1024, 1024), outpaint_fit_aspect=False,
             outpaint_margins=[0, 0, 25, 25]),                                              # G2 qwen21 manual
        # Edges: invalid source, bad guide mode, empty guides handled by caller, zero target.
        case(0, 100, 832, 480),
        case(100, 0, 832, 480),
        case(0, 0, 832, 480),
        case(768, 1024, 832, 480, guide_mode=""),
        case(768, 1024, 832, 480, guide_mode="X"),
        case(768, 1024, 832, 480, guide_mode="VG"),
        case(768, 1024, 0, 0),
        case(1, 1, 832, 480),
        case(64, 64, 832, 480),
        case(100, 100, 832, 480),
        # enabled=None / fit=None / margins=None legacy path (use_outward depends on expand_outward).
        case(768, 1024, 832, 480, outpaint_enabled=None, outpaint_fit_aspect=None,
             outpaint_margins=None, expand_outward=False),
        case(768, 1024, 832, 480, outpaint_enabled=None, expand_outward=False, selected=(832, 480)),
        case(1920, 1080, 832, 480, outpaint_enabled=None, expand_outward=False),
        case(768, 1024, 832, 480, outpaint_enabled=True, outpaint_fit_aspect=None, outpaint_margins=None),
        # Quantize overflow / min_side / grid variants.
        case(768, 1024, 832, 480, quantize_margins=0),
        case(768, 1024, 832, 480, quantize_margins=16),
        case(768, 1024, 832, 480, quantize_margins=64, grid_snap=64),
        case(300, 200, 832, 480, grid_snap=16, outpaint_fit_aspect=False, outpaint_margins=[5, 5, 5, 5]),
        case(300, 200, 832, 480, grid_snap=32, outpaint_fit_aspect=False, outpaint_margins=[5, 5, 5, 5]),
        case(2000, 500, 832, 480, outpaint_fit_aspect=False, outpaint_margins=[0, 0, 100, 100]),
        case(500, 2000, 832, 480, outpaint_fit_aspect=False, outpaint_margins=[100, 100, 0, 0]),
    ]


def grid_cases() -> list[dict]:
    sources = [(768, 1024), (1024, 1024), (1920, 1080), (1280, 720), (1080, 1920), (512, 512), (240, 320)]
    targets = [(832, 480), (1280, 720), (1024, 1024), (1376, 768), (720, 1280)]
    fits = [None, True, False]
    margins = [None, [0, 0, 0, 0], [0, 0, 25, 25], [10, 20, 30, 40]]
    quant = [0, 32]
    out = []
    for (sw, sh), (w, h), fit, mg, q in itertools.product(sources, targets, fits, margins, quant):
        out.append(case(sw, sh, w, h, quantize_margins=q, outpaint_fit_aspect=fit, outpaint_margins=mg))
    return out


def random_cases(n: int = 300, seed: int = 841) -> list[dict]:
    rng = random.Random(seed)
    sources = [(768, 1024), (1024, 1024), (1920, 1080), (1280, 720), (1080, 1920), (512, 512),
               (240, 320), (4000, 3000), (320, 240), (2048, 2048), (100, 100), (64, 64), (1, 1),
               (1376, 768), (2560, 1440), (300, 200), (2000, 500)]
    targets = [(832, 480), (1280, 720), (1024, 1024), (1376, 768), (1920, 1080), (720, 1280),
               (480, 832), (2560, 1440), (0, 0), (640, 640)]
    out = []
    for _ in range(n):
        sw, sh = rng.choice(sources)
        w, h = rng.choice(targets)
        sel = rng.choice([None, (w, h), (1280, 720), (1024, 1024), (1376, 768)])
        mg = rng.choice([None, [0, 0, 0, 0], [0, 0, 25, 25], [25, 25, 0, 0], [10, 20, 30, 40],
                         [200, 200, 200, 200], [0, 0, 0, 50], [5, 5, 5, 5], [100, 100, 0, 0]])
        edge, area = rng.choice([(DEF_EDGE, DEF_AREA), (Q21_EDGE, Q21_AREA)])
        out.append(case(
            sw, sh, w, h,
            guide_mode=rng.choice(["V", "VG", "V", "V"]),
            quantize_margins=rng.choice([0, 16, 32, 64]),
            selected=sel,
            grid_snap=rng.choice([16, 32, 64]),
            max_edge=edge, max_area=area,
            outpaint_enabled=rng.choice([None, True, True, False]),
            outpaint_fit_aspect=rng.choice([None, True, False]),
            outpaint_margins=mg,
            expand_outward=rng.choice([True, True, False]),
        ))
    return out


def main() -> int:
    inputs = explicit_cases() + grid_cases() + random_cases()
    cases = []
    n_none = 0
    for inp in inputs:
        res = placement(inp)
        if res is None:
            n_none += 1
            result = None
        else:
            result = {"dims": list(res["dims"]), "inner": list(res["inner"]),
                      "top": res["top"], "left": res["left"],
                      "width": res["width"], "height": res["height"]}
        cases.append({"input": inp, "result": result})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"cases": cases}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(cases)} cases, {n_none} no-ops, {len(cases) - n_none} placements)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
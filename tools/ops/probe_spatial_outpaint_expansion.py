"""Regression probe for outward spatial outpainting (backend + frontend parity + border non-lock).

Verifies that spatial outpainting expands the canvas *outward* around the source control image/clip
instead of shrinking the source into a small target preset, while clamping to safe VRAM ceilings,
matching TS <-> Python placement arithmetic pixel-for-pixel, and keeping Frame-0 borders unlocked
on both MiniMax H3 and LTX2/Sulphur.

CPU-only: runs in seconds without loading any GPU weights or starting a server.
Run: backend\\.venv\\Scripts\\python.exe tools/ops/probe_spatial_outpaint_expansion.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "backend" / "engine"))

from pydantic import ValidationError                         # noqa: E402
from PIL import Image                                      # noqa: E402

from app import main as app_main                           # noqa: E402
from app.engine import engine_bridge as eb                 # noqa: E402

FAILS: list[str] = []


def check(ok: bool, what: str) -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {what}")
    if not ok:
        FAILS.append(what)


def solid(width: int, height: int, colour=(20, 140, 220)) -> Image.Image:
    return Image.new("RGB", (width, height), colour)


def main() -> int:
    print("Spatial outpainting outward expansion probe")
    print("section 1: outward expansion, upscaling & ceiling (engine_bridge)")

    # A1: Portrait 768x1024 on H3 with 832x480 target -> expands horizontally around 768x1024
    p_h3 = eb._h3_outpaint_placement(
        [solid(768, 1024)],
        "h3_fl2va",
        "V",
        832,
        480,
        outpaint_enabled=True,
        outpaint_fit_aspect=True,
        outpaint_margins=[0.0, 0.0, 0.0, 0.0],
        expand_outward=True,
    )
    check(p_h3 is not None, "A1 H3 portrait 768x1024 at 832x480 returns placement")
    if p_h3 is not None:
        check(p_h3["height"] >= 1024 and p_h3["width"] > 1700,
              f"A1 H3 expands outward instead of shrinking to 832x480 (got {p_h3['width']}x{p_h3['height']})")
        check(p_h3["inner"][1] >= 736 and p_h3["inner"][0] == 1024,
              f"A1 H3 preserves source scale in inner box (got inner HxW={p_h3['inner']})")
        check(p_h3["dims"][0] == 0.0 and p_h3["dims"][1] == 0.0 and p_h3["dims"][2] > 60 and p_h3["dims"][3] > 60,
              f"A1 H3 expansion is horizontal only (dims={p_h3['dims']})")

    # A2: Portrait 768x1024 on LTX with selected 1280x720 (served 1280x704) -> expands horizontally on 64-grid
    selected_1280 = (1280, 720)
    w_ltx, h_ltx = eb.served_size("ltx25_distilled", *selected_1280)
    p_ltx = eb._ltx_outpaint_placement(
        [solid(768, 1024)],
        "ltx25_distilled",
        "V",
        w_ltx,
        h_ltx,
        selected_1280,
        outpaint_enabled=True,
        outpaint_fit_aspect=True,
        outpaint_margins=[0.0, 0.0, 0.0, 0.0],
        expand_outward=True,
    )
    check(p_ltx is not None, "A2 LTX portrait 768x1024 at 1280x720 returns placement")
    if p_ltx is not None:
        check(p_ltx["width"] % 64 == 0 and p_ltx["height"] % 64 == 0,
              f"A2 LTX output aligns to 64-grid (got {p_ltx['width']}x{p_ltx['height']})")
        check(p_ltx["height"] >= 1024 and p_ltx["width"] >= 1728,
              f"A2 LTX expands outward around 768x1024 (got {p_ltx['width']}x{p_ltx['height']})")
        check(p_ltx["inner"][1] >= 740 and p_ltx["inner"][0] == p_ltx["height"],
              f"A2 LTX inner box preserves source width/height (got inner={p_ltx['inner']})")

    # B: Square 1024x1024 against 16:9 832x480 -> expands horizontally
    p_sq = eb._h3_outpaint_placement(
        [solid(1024, 1024)],
        "h3_eros",
        "V",
        832,
        480,
        expand_outward=True,
    )
    check(p_sq is not None and p_sq["height"] == 1024 and p_sq["width"] >= 1760 and p_sq["inner"][0] == 1024,
          f"B H3 square 1024x1024 at 832x480 expands horizontally (got {p_sq})")

    # C: Matching aspect within 3% tolerance -> None (no-op) and no LTX outpaint LoRA
    p_match_h3 = eb._h3_outpaint_placement([solid(1920, 1080)], "h3_fl2va", "V", 832, 480, expand_outward=True)
    p_match_ltx = eb._ltx_outpaint_placement([solid(1920, 1080)], "ltx25_distilled", "V", w_ltx, h_ltx, selected_1280, expand_outward=True)
    check(p_match_h3 is None and p_match_ltx is None,
          "C 1920x1080 (16:9) with 16:9 preset and 0 margins is a no-op on both H3 and LTX")

    # D: Small 240x320 clip upscales to meet target_area of 832x480 (399,360 px)
    p_small = eb._h3_outpaint_placement([solid(240, 320)], "h3_fl2va", "V", 832, 480, expand_outward=True)
    check(p_small is not None and (p_small["width"] * p_small["height"]) >= int(832 * 480 * 0.9),
          f"D small 240x320 clip upscales to target area (got {p_small['width']}x{p_small['height']})" if p_small else "D failed")

    # E: Huge 4000x3000 clip and extreme 200% manual margins clamp safely to OUTPAINT_MAX_EDGE / OUTPAINT_MAX_AREA
    p_huge = eb._h3_outpaint_placement([solid(4000, 3000)], "h3_fl2va", "V", 832, 480, expand_outward=True)
    check(
        p_huge is not None
        and max(p_huge["width"], p_huge["height"]) <= eb.OUTPAINT_MAX_EDGE
        and (p_huge["width"] * p_huge["height"]) <= eb.OUTPAINT_MAX_AREA,
        f"E huge 4000x3000 clamps within MAX_EDGE/MAX_AREA (got {p_huge['width']}x{p_huge['height']})" if p_huge else "E huge failed",
    )
    p_extreme = eb._ltx_outpaint_placement(
        [solid(1280, 720)],
        "ltx25_distilled",
        "V",
        w_ltx,
        h_ltx,
        selected_1280,
        outpaint_enabled=True,
        outpaint_fit_aspect=False,
        outpaint_margins=[200.0, 200.0, 200.0, 200.0],
        expand_outward=True,
    )
    check(
        p_extreme is not None
        and max(p_extreme["width"], p_extreme["height"]) <= eb.OUTPAINT_MAX_EDGE
        and (p_extreme["width"] * p_extreme["height"]) <= eb.OUTPAINT_MAX_AREA
        and p_extreme["inner"][0] < p_extreme["height"]
        and p_extreme["inner"][1] < p_extreme["width"],
        f"E extreme 200% margins stay bounded within VRAM ceiling (got {p_extreme})" if p_extreme else "E extreme failed",
    )

    # F: Manual (%) mode on matching aspect expands exact margins and attaches LTX IC-LoRA
    p_manual = eb._ltx_outpaint_placement(
        [solid(1280, 720)],
        "ltx25_distilled",
        "V",
        w_ltx,
        h_ltx,
        selected_1280,
        outpaint_enabled=True,
        outpaint_fit_aspect=False,
        outpaint_margins=[0.0, 0.0, 25.0, 25.0],
        expand_outward=True,
    )
    check(
        p_manual is not None
        and p_manual["dims"] == [0.0, 0.0, 25.0, 25.0]
        and p_manual["width"] == 1920
        and p_manual["inner"][1] == 1280
        and p_manual["left"] == 320,
        f"F LTX manual [0,0,25,25] on 1280x720 expands to 1920px wide with centered 1280 inner (got {p_manual})",
    )
    import base64
    import io
    buf = io.BytesIO()
    solid(1280, 720).save(buf, format="PNG")
    b64_1280 = base64.b64encode(buf.getvalue()).decode("ascii")
    check(
        eb._ltx_outpaint_adapter(
            {
                "guide_frames": [b64_1280],
                "guide_mode": "V",
                "resolution": "1280x720",
                "outpaint_enabled": True,
                "outpaint_fit_aspect": False,
                "outpaint_margins": [0.0, 0.0, 25.0, 25.0],
            },
            "ltx25_distilled",
        ) == [{"name": eb.LTX_OUTPAINT_ADAPTER, "strength": 1.0}],
        "F manual [0,0,25,25] on matching-aspect clip attaches LTX outpaint IC-LoRA",
    )
    check(
        eb._ltx_outpaint_adapter(
            {
                "guide_frames": [b64_1280],
                "guide_mode": "V",
                "resolution": "1280x720",
                "outpaint_enabled": True,
                "outpaint_fit_aspect": False,
                "outpaint_margins": [0.0, 0.0, 0.0, 0.0],
            },
            "ltx25_distilled",
        ) == [],
        "F manual [0,0,0,0] on matching-aspect clip attaches nothing",
    )

    # G: outpaint_enabled=False disables placement and IC-LoRA even on mismatched portrait clip
    buf2 = io.BytesIO()
    solid(768, 1024).save(buf2, format="PNG")
    b64_port = base64.b64encode(buf2.getvalue()).decode("ascii")
    check(
        eb._h3_outpaint_placement([solid(768, 1024)], "h3_fl2va", "V", 832, 480, outpaint_enabled=False, expand_outward=True) is None
        and eb._ltx_outpaint_placement([solid(768, 1024)], "ltx25_distilled", "V", w_ltx, h_ltx, selected_1280, outpaint_enabled=False, expand_outward=True) is None
        and eb._ltx_outpaint_adapter(
            {"guide_frames": [b64_port], "guide_mode": "V", "resolution": "1280x720", "outpaint_enabled": False},
            "ltx25_distilled",
        ) == [],
        "G outpaint_enabled=False disables H3 placement, LTX placement, and LTX outpaint IC-LoRA",
    )

    # G2: Qwen Image 2.1 (qwen21_turbo, qwen21_base, qwen21_noctq) outward spatial outpainting & Red Canvas compatibility
    from models.qwen21.pipeline import crop_outpainting_source, red_outpainting_canvas

    w_q21_169, h_q21_169 = eb.served_size("qwen21_turbo", 1376, 768)
    p_q21_turbo = eb._qwen21_outpaint_placement(
        solid(768, 1024),
        "qwen21_turbo",
        w_q21_169,
        h_q21_169,
        selected=(1376, 768),
        outpaint_enabled=True,
        outpaint_fit_aspect=True,
        outpaint_margins=[0.0, 0.0, 0.0, 0.0],
    )
    check(
        p_q21_turbo is not None
        and p_q21_turbo["width"] % 32 == 0
        and p_q21_turbo["height"] % 32 == 0
        and p_q21_turbo["height"] >= 1024
        and p_q21_turbo["width"] >= 1792
        and all(v % 32 == 0 for v in (*p_q21_turbo["inner"], p_q21_turbo["top"], p_q21_turbo["left"])),
        f"G2 Qwen21 turbo portrait 768x1024 at 1376x768 expands outward on 32-grid (got {p_q21_turbo})",
    )
    if p_q21_turbo is not None:
        q21_canvas = eb._qwen21_outpaint_canvas(solid(768, 1024), p_q21_turbo["width"], p_q21_turbo["height"], p_q21_turbo)
        cropped, loc = crop_outpainting_source([q21_canvas], p_q21_turbo["width"], p_q21_turbo["height"], p_q21_turbo["dims"])
        red = red_outpainting_canvas(cropped[0], p_q21_turbo["width"], p_q21_turbo["height"], loc)
        check(
            loc == (*p_q21_turbo["inner"], p_q21_turbo["top"], p_q21_turbo["left"])
            and cropped[0].size == (p_q21_turbo["inner"][1], p_q21_turbo["inner"][0])
            and red.size == (p_q21_turbo["width"], p_q21_turbo["height"])
            and red.getpixel((0, 0)) == (255, 0, 0, 255),
            f"G2 Qwen21 canvas + crop_outpainting_source + red_outpainting_canvas round-trip matches placement (loc={loc})",
        )

    p_q21_base = eb._qwen21_outpaint_placement(
        solid(1024, 1024),
        "qwen21_base",
        1024,
        1024,
        selected=(1024, 1024),
        outpaint_enabled=True,
        outpaint_fit_aspect=False,
        outpaint_margins=[0.0, 0.0, 25.0, 25.0],
    )
    p_q21_noctq = eb._qwen21_outpaint_placement(
        solid(1024, 1024),
        "qwen21_noctq",
        1024,
        1024,
        selected=(1024, 1024),
        outpaint_enabled=True,
        outpaint_fit_aspect=False,
        outpaint_margins=[0.0, 0.0, 25.0, 25.0],
    )
    check(
        p_q21_base is not None
        and p_q21_base == p_q21_noctq
        and p_q21_base["width"] == 1536
        and p_q21_base["height"] == 1024
        and p_q21_base["inner"] == (1024, 1024)
        and p_q21_base["left"] == 256,
        f"G2 Qwen21 base/noctq manual [0,0,25,25] on 1024x1024 expands to 1536x1024 with centered 1024x1024 inner (got {p_q21_base})",
    )
    check(
        eb._qwen21_outpaint_placement(solid(768, 1024), "qwen21_turbo", 1376, 768, outpaint_enabled=False) is None
        and eb._qwen21_outpaint_placement(solid(768, 1024), "qwen21_turbo", 1376, 768, repaint=object()) is None
        and eb._qwen21_outpaint_placement(solid(768, 1024), "krea2_turbo", 1376, 768) is None,
        "G2 Qwen21 disabled, masked repaint, and non-Qwen21 image family all return None",
    )

    print("section 2: backend schema validation & pipeline border non-lock")
    valid_req = app_main.GenerateRequest(
        model_id="h3_fl2va",
        prompt="test",
        resolution="832x480",
        outpaint_enabled=True,
        outpaint_fit_aspect=False,
        outpaint_margins=[0.0, 10.0, 25.0, 25.0],
    )
    check(valid_req.outpaint_margins == [0.0, 10.0, 25.0, 25.0], "H GenerateRequest accepts valid outpaint_margins [0..200]")

    for bad_name, bad_margins in [
        ("len-3", [0.0, 0.0, 25.0]),
        ("negative", [-1.0, 0.0, 0.0, 0.0]),
        ("over-200", [0.0, 0.0, 200.5, 0.0]),
    ]:
        raised = False
        try:
            app_main.GenerateRequest(model_id="h3_fl2va", prompt="test", outpaint_margins=bad_margins)
        except ValidationError:
            raised = True
        check(raised, f"H GenerateRequest rejects {bad_name} outpaint_margins with ValidationError")

    bridge_src = (ROOT / "backend" / "app" / "engine" / "engine_bridge.py").read_text(encoding="utf-8")
    worker_src = (ROOT / "backend" / "app" / "engine" / "worker.py").read_text(encoding="utf-8")
    check(
        bridge_src.count('width, height = placement["width"], placement["height"]') == 3
        and bridge_src.count('"outpaint_applied": placement is not None') == 3
        and '"outpaint_applied": bool(gen.get("outpaint_applied"))' in worker_src,
        "I H3, LTX/Sulphur, and Qwen21 branches update width/height, return outpaint_applied, and worker.py forwards it",
    )

    h3_pipe = (ROOT / "backend" / "engine" / "models" / "minimax_h3" / "pipeline.py").read_text(encoding="utf-8")
    check(
        "outpainting_mask is None" in h3_pipe and "injected_start is not None and outpainting_mask is None" in h3_pipe,
        "J MiniMax H3 skips full-frame image_start lock when outpainting_mask is active",
    )

    ltx_pipe = (ROOT / "backend" / "engine" / "models" / "ltx2" / "ltx2.py").read_text(encoding="utf-8")
    check(
        "skip_start_latent_outpaint = bool(any_outpainting and (input_frames is not None or input_frames2 is not None) and not alpha_gen)" in ltx_pipe
        and "if image_start is None or skip_start_latent_outpaint:" in ltx_pipe,
        "K LTX2/Sulphur skips Frame-0 full-frame VideoConditionByLatentIndex lock during outpainting",
    )
    check(
        "_get_outpainting_inner_rect" in ltx_pipe and "_border_val = 0 if _ctrl_tensor.dtype == torch.uint8 else -1.0" in ltx_pipe,
        "K LTX2/Sulphur fills borders outside inner rect with black (0 / -1.0) in method-1 outpainting",
    )

    print("section 3: TS <-> Python computeOutpaintPreview exact parity")
    cases = [
        {"family": "h3_fl2va", "mode": "V", "src": (768, 1024), "sel": (832, 480), "enabled": True, "fitAspect": True, "margins": [0, 0, 0, 0]},
        {"family": "h3_eros", "mode": "V", "src": (1024, 1024), "sel": (832, 480), "enabled": True, "fitAspect": True, "margins": [0, 0, 0, 0]},
        {"family": "h3_fl2va", "mode": "V", "src": (1920, 1080), "sel": (832, 480), "enabled": True, "fitAspect": True, "margins": [0, 0, 0, 0]},
        {"family": "h3_fl2va", "mode": "V", "src": (240, 320), "sel": (832, 480), "enabled": True, "fitAspect": True, "margins": [0, 0, 0, 0]},
        {"family": "h3_fl2va", "mode": "V", "src": (4000, 3000), "sel": (832, 480), "enabled": True, "fitAspect": True, "margins": [0, 0, 0, 0]},
        {"family": "h3_fl2va", "mode": "V", "src": (1280, 720), "sel": (1280, 720), "enabled": True, "fitAspect": False, "margins": [0, 0, 25, 25]},
        {"family": "h3_fl2va", "mode": "V", "src": (800, 600), "sel": (1280, 720), "enabled": True, "fitAspect": True, "margins": [10, 10, 0, 0]},
        {"family": "ltx25_distilled", "mode": "V", "src": (768, 1024), "sel": (1280, 720), "enabled": True, "fitAspect": True, "margins": [0, 0, 0, 0]},
        {"family": "ltx23_uncensored", "mode": "VG", "src": (1280, 720), "sel": (1280, 720), "enabled": True, "fitAspect": False, "margins": [0, 0, 25, 25]},
        {"family": "sulphur", "mode": "V", "src": (800, 600), "sel": (1280, 720), "enabled": True, "fitAspect": True, "margins": [0, 0, 0, 0]},
        {"family": "ltx25_distilled", "mode": "V", "src": (1280, 720), "sel": (1280, 720), "enabled": True, "fitAspect": False, "margins": [200, 200, 200, 200]},
        {"family": "ltx25_distilled", "mode": "V", "src": (768, 1024), "sel": (1280, 720), "enabled": False, "fitAspect": True, "margins": [25, 25, 25, 25]},
        {"family": "qwen21_turbo", "mode": "", "src": (768, 1024), "sel": (1376, 768), "enabled": True, "fitAspect": True, "margins": [0, 0, 0, 0]},
        {"family": "qwen21_base", "mode": "", "src": (1024, 1024), "sel": (1024, 1024), "enabled": True, "fitAspect": False, "margins": [0, 0, 25, 25]},
        {"family": "qwen21_noctq", "mode": "", "src": (800, 600), "sel": (1280, 720), "enabled": True, "fitAspect": True, "margins": [0, 0, 0, 0]},
        {"family": "qwen21_turbo", "mode": "", "src": (1024, 1024), "sel": (2048, 2048), "enabled": True, "fitAspect": True, "margins": [0, 0, 0, 0]},
        {"family": "qwen21_turbo", "mode": "", "src": (4000, 3000), "sel": (1376, 768), "enabled": True, "fitAspect": True, "margins": [0, 0, 0, 0]},
        {"family": "qwen21_turbo", "mode": "", "src": (1280, 720), "sel": (1280, 720), "enabled": True, "fitAspect": False, "margins": [200, 200, 200, 200]},
        {"family": "qwen21_turbo", "mode": "", "src": (768, 1024), "sel": (1376, 768), "enabled": False, "fitAspect": True, "margins": [25, 25, 25, 25]},
        {"family": "h3_fasth3_omni", "mode": "V", "src": (768, 1024), "sel": (1280, 720), "enabled": True, "fitAspect": True, "margins": [0, 0, 0, 0]},
        {"family": "wan22", "mode": "V", "src": (768, 1024), "sel": (832, 480), "enabled": True, "fitAspect": True, "margins": [0, 0, 0, 0]},
    ]

    esbuild = ROOT / "frontend" / "node_modules" / ".bin" / ("esbuild.cmd" if sys.platform == "win32" else "esbuild")
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        bundle = tmp / "cond.mjs"
        subprocess.run(
            [str(esbuild), str(ROOT / "frontend" / "src" / "lib" / "conditioning.ts"), "--bundle", "--format=esm", f"--outfile={bundle}"],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        runner = tmp / "run.mjs"
        runner.write_text(
            f"""
import {{ computeOutpaintPreview }} from {json.dumps(bundle.as_uri())};
const cases = {json.dumps(cases)};
const out = cases.map((c) => computeOutpaintPreview({{
  family: c.family,
  guideMode: c.mode,
  sourceSize: c.src,
  selectedWidth: c.sel[0],
  selectedHeight: c.sel[1],
  enabled: c.enabled,
  fitAspect: c.fitAspect,
  margins: c.margins,
}}));
console.log(JSON.stringify(out));
""",
            encoding="utf-8",
        )
        res = subprocess.run(["node", str(runner)], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        ts_results = json.loads(res.stdout)

    for idx, (c, ts) in enumerate(zip(cases, ts_results)):
        fam = c["family"]
        mode = c["mode"]
        sw, sh = c["src"]
        tw, th = c["sel"]
        w_served, h_served = eb.served_size(fam, tw, th)
        if fam in eb.H3_OUTPAINT_FAMILIES:
            py = eb._h3_outpaint_placement(
                [solid(sw, sh)],
                fam,
                mode,
                w_served,
                h_served,
                outpaint_enabled=c["enabled"],
                outpaint_fit_aspect=c["fitAspect"],
                outpaint_margins=c["margins"],
                expand_outward=True,
            )
        elif fam in eb.LTX_OUTPAINT_FAMILIES:
            py = eb._ltx_outpaint_placement(
                [solid(sw, sh)],
                fam,
                mode,
                w_served,
                h_served,
                (tw, th),
                outpaint_enabled=c["enabled"],
                outpaint_fit_aspect=c["fitAspect"],
                outpaint_margins=c["margins"],
                expand_outward=True,
            )
        elif fam in eb.QWEN21_OUTPAINT_FAMILIES:
            py = eb._qwen21_outpaint_placement(
                solid(sw, sh),
                fam,
                w_served,
                h_served,
                selected=(tw, th),
                outpaint_enabled=c["enabled"],
                outpaint_fit_aspect=c["fitAspect"],
                outpaint_margins=c["margins"],
            )
        else:
            py = None

        if py is None:
            match = ts is None or (ts["applied"] is False and ts["outputWidth"] == w_served and ts["outputHeight"] == h_served)
            ts_label = "None" if ts is None else f"{ts['outputWidth']}x{ts['outputHeight']}"
        else:
            dims_ok = ts is not None and all(abs(a - b) < 1e-6 for a, b in zip(ts["dims"], py["dims"]))
            match = (
                ts is not None
                and ts["applied"] is True
                and ts["outputWidth"] == py["width"]
                and ts["outputHeight"] == py["height"]
                and ts["innerHeight"] == py["inner"][0]
                and ts["innerWidth"] == py["inner"][1]
                and ts["top"] == py["top"]
                and ts["left"] == py["left"]
                and dims_ok
            )
            ts_label = "None" if ts is None else f"{ts['outputWidth']}x{ts['outputHeight']}"
        check(match, f"L parity #{idx + 1} ({fam} {sw}x{sh} -> {tw}x{th}, fit={c['fitAspect']}, m={c['margins']}): TS={ts_label} vs PY={py}")

    print("section 4: frontend store, gateway & rack UI pins")
    zethus_store = (ROOT / "frontend" / "src" / "store" / "useZethusStore.ts").read_text(encoding="utf-8")
    gateway = (ROOT / "frontend" / "src" / "lib" / "gateway.ts").read_text(encoding="utf-8")
    panel = (ROOT / "frontend" / "src" / "components" / "inspector" / "SpatialOutpaintPanel.tsx").read_text(encoding="utf-8")
    rack = (ROOT / "frontend" / "src" / "components" / "inspector" / "ConditioningRack.tsx").read_text(encoding="utf-8")
    deck = (ROOT / "frontend" / "src" / "components" / "inspector" / "InspectorDeck.tsx").read_text(encoding="utf-8")

    check("result.outpaint_applied === true" in zethus_store, "M useZethusStore adopts resultSize when outpaint_applied is true")
    check(
        "outpaint_enabled" in gateway and "outpaint_fit_aspect" in gateway and "outpaint_margins" in gateway,
        "M gateway serializes outpaint_enabled, outpaint_fit_aspect, outpaint_margins",
    )
    check(
        "data-outpaint-panel" in panel and "data-outpaint-toggle" in panel and "Fit to Aspect" in panel and "Manual (%)" in panel and "+25% Sides" in panel,
        "M SpatialOutpaintPanel renders spatial outpainting toggle, mode buttons, margins & presets",
    )
    check(
        "<SpatialOutpaintPanel" in rack and "<SpatialOutpaintPanel" in deck and "imageOutpaint?.applied" in deck,
        "M ConditioningRack & InspectorDeck mount SpatialOutpaintPanel for video guides and Qwen 2.1 image mode",
    )
    check(
        "outpaintPreview?.applied" in deck and "runOutpaintPreview.outputWidth" in deck,
        "M InspectorDeck displays outpaint preview size and stamps expanded StudioItem dimensions",
    )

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

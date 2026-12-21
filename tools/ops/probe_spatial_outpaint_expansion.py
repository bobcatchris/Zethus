"""Spatial outpainting: what is left of it on a native-only build (gateway + Studio, CPU-only).

The video models have no spatial outpainting (owner, 2026-12-20). It only ever ran in the Python generator, which is deleted;
a core route never expanded an H3 or LTX canvas, and the LTX outpaint IC-LoRA the dispatch attached for it was read by nothing.
So the gateway has no outpaint code now, the Studio offers the control for Qwen Image 2.1 alone, and the placement arithmetic
lives on as an oracle (native/tools/media_reference.py: the reference the native media library is ported from and replayed
against). This probe was the H3 / LTX / Qwen 2.1 placement, canvas and pipeline regression probe (Z-669, Z-670, the Qwen Red
Canvas round-trip and the Python pipelines' Frame-0 border checks); those sections are gone with their subject. What stays:

  A  the request schema: GenerateRequest takes four margins in 0..200 and refuses three entries, a negative and an over-200 one
  B  the gateway: engine_bridge has no outpaint code left (no name, no token); the dispatch attaches no adapter for an LTX job
     that asks for outpaint with a guide clip (that job's path is also under the MMGP-free gate's blocker, probe_mmgp_free B4)
  C  the Studio gate: computeOutpaintPreview answers null for every video family, whatever the clip and the options, and for a
     family it does not know; the gate reads the Qwen 2.1 set alone
  D  the Qwen 2.1 preview against the oracle, case for case: the expanded canvas, inner box, margins and offsets, or the same no-op
  E  the frontend wiring: the store adopts the result size when a result says outpaint_applied, the gateway client serializes the
     three keys, the panel renders its controls, and the deck mounts the panel in image mode for a family that takes outpaint

RECORDED, unqualified: Qwen 2.1 image outpaint is not applied on the core route either (the core's only outpaint is its own, for
a Wan 2.2 first or last picture); the owner's ruling was about the video models, so the Qwen 2.1 control is left as it was.

CPU-only: seconds, no GPU weights, no server. Section C-E bundle the Studio's conditioning.ts with the frontend's esbuild, so
frontend/node_modules has to be present.

    python tools/ops/probe_spatial_outpaint_expansion.py

Exit 0 when every check passes, 1 otherwise.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "native" / "tools"))

from pydantic import ValidationError                         # noqa: E402
from PIL import Image                                      # noqa: E402

from app import main as app_main                           # noqa: E402
from app.engine import engine_bridge as eb                 # noqa: E402
import media_reference as oracle                           # noqa: E402

assert "torch" not in sys.modules, "this probe reads no tensor: the gateway side must stay torch-free"

FAILS: list[str] = []


def check(ok: bool, what: str) -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {what}")
    if not ok:
        FAILS.append(what)


def solid(width: int, height: int, colour=(20, 140, 220)) -> Image.Image:
    return Image.new("RGB", (width, height), colour)


VIDEO_FAMILIES = ("h3_eros", "h3_fl2va", "h3_fasth3_omni", "ltx25_distilled", "ltx23_uncensored", "sulphur", "wan22")

# the Qwen 2.1 cases the probe always compared (fit, manual, clamp, disabled)
QWEN_CASES = [
    {"family": "qwen21_turbo", "src": (768, 1024), "sel": (1376, 768), "enabled": True, "fitAspect": True, "margins": [0, 0, 0, 0]},
    {"family": "qwen21_base", "src": (1024, 1024), "sel": (1024, 1024), "enabled": True, "fitAspect": False, "margins": [0, 0, 25, 25]},
    {"family": "qwen21_noctq", "src": (800, 600), "sel": (1280, 720), "enabled": True, "fitAspect": True, "margins": [0, 0, 0, 0]},
    {"family": "qwen21_turbo", "src": (1024, 1024), "sel": (2048, 2048), "enabled": True, "fitAspect": True, "margins": [0, 0, 0, 0]},
    {"family": "qwen21_turbo", "src": (4000, 3000), "sel": (1376, 768), "enabled": True, "fitAspect": True, "margins": [0, 0, 0, 0]},
    {"family": "qwen21_turbo", "src": (1280, 720), "sel": (1280, 720), "enabled": True, "fitAspect": False, "margins": [200, 200, 200, 200]},
    {"family": "qwen21_turbo", "src": (768, 1024), "sel": (1376, 768), "enabled": False, "fitAspect": True, "margins": [25, 25, 25, 25]},
]


def studio_previews(cases: list[dict]) -> list:
    """computeOutpaintPreview's answer for each case, from the Studio's own conditioning.ts (bundled with esbuild, run by node)."""
    esbuild = ROOT / "frontend" / "node_modules" / ".bin" / ("esbuild.cmd" if sys.platform == "win32" else "esbuild")
    if not esbuild.exists():
        print(f"  [FAIL] frontend/node_modules is absent ({esbuild}): the Studio's preview cannot be bundled")
        FAILS.append("frontend/node_modules present")
        return [None] * len(cases)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        bundle = tmp / "cond.mjs"
        subprocess.run(
            [str(esbuild), str(ROOT / "frontend" / "src" / "lib" / "conditioning.ts"), "--bundle", "--format=esm", f"--outfile={bundle}"],
            check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        runner = tmp / "run.mjs"
        runner.write_text(
            f"""
import {{ computeOutpaintPreview, takesOutpaint }} from {json.dumps(bundle.as_uri())};
const cases = {json.dumps(cases)};
const out = cases.map((c) => [takesOutpaint(c.family), computeOutpaintPreview({{
  family: c.family,
  guideMode: "V",
  sourceSize: c.src,
  selectedWidth: c.sel[0],
  selectedHeight: c.sel[1],
  enabled: c.enabled,
  fitAspect: c.fitAspect,
  margins: c.margins,
}})]);
console.log(JSON.stringify(out));
""",
            encoding="utf-8",
        )
        res = subprocess.run(["node", str(runner)], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        return [tuple(row) for row in json.loads(res.stdout)]


def main() -> int:
    print("Spatial outpainting probe (native-only build)")
    print("section A: the request schema")
    valid = app_main.GenerateRequest(model_id="qwen21_turbo", prompt="test", resolution="1024x1024",
                                     outpaint_enabled=True, outpaint_fit_aspect=False, outpaint_margins=[0.0, 10.0, 25.0, 25.0])
    check(valid.outpaint_margins == [0.0, 10.0, 25.0, 25.0], "A GenerateRequest accepts four outpaint_margins in 0..200")
    for bad_name, bad_margins in (("len-3", [0.0, 0.0, 25.0]), ("negative", [-1.0, 0.0, 0.0, 0.0]), ("over-200", [0.0, 0.0, 200.5, 0.0])):
        raised = False
        try:
            app_main.GenerateRequest(model_id="qwen21_turbo", prompt="test", outpaint_margins=bad_margins)
        except ValidationError:
            raised = True
        check(raised, f"A GenerateRequest rejects {bad_name} outpaint_margins with ValidationError")

    print("section B: the gateway has no outpaint code")
    bridge_src = (ROOT / "backend" / "app" / "engine" / "engine_bridge.py").read_text(encoding="utf-8")
    check("outpaint" not in bridge_src.lower() and not [n for n in dir(eb) if "outpaint" in n.lower()],
          "B engine_bridge defines no outpaint name and its source does not mention outpaint")
    check("outpaint" not in (ROOT / "backend" / "app" / "engine" / "ipc" / "native_client.py").read_text(encoding="utf-8").lower(),
          "B the core's request spec builder does not mention outpaint (the keys never leave the gateway)")

    print("section C: the Studio gate")
    video_cases = [{"family": fam, "src": (768, 1024), "sel": (1280, 720), "enabled": True, "fitAspect": True, "margins": [0, 0, 0, 0]}
                   for fam in VIDEO_FAMILIES]
    unknown = {"family": "krea2_turbo", "src": (768, 1024), "sel": (1280, 720), "enabled": True, "fitAspect": True, "margins": [0, 0, 0, 0]}
    video_cases.append(unknown)
    video = studio_previews(video_cases)
    check(all(row is not None and row == (False, None) for row in video),
          f"C computeOutpaintPreview is null and takesOutpaint false for the {len(VIDEO_FAMILIES)} video families and for an unknown family")
    cond_src = (ROOT / "frontend" / "src" / "lib" / "conditioning.ts").read_text(encoding="utf-8")
    check("export function takesOutpaint(family: string | null | undefined): boolean {\n  if (!family) return false;\n  return QWEN21_OUTPAINT_FAMILIES.has(family);\n}"
          in cond_src.replace("\r\n", "\n") and "H3_OUTPAINT_FAMILIES" not in cond_src,
          "C takesOutpaint reads the Qwen 2.1 set alone (no H3 outpaint set in the Studio any more)")

    print("section D: the Qwen 2.1 preview against the oracle")
    ts_rows = studio_previews(QWEN_CASES)
    for idx, (c, row) in enumerate(zip(QWEN_CASES, ts_rows)):
        fam, (sw, sh), (tw, th) = c["family"], c["src"], c["sel"]
        takes, ts = row if row is not None else (False, None)
        w_served, h_served = eb.served_size(fam, tw, th)
        py = oracle._qwen21_outpaint_placement(
            solid(sw, sh), fam, w_served, h_served, selected=(tw, th),
            outpaint_enabled=c["enabled"], outpaint_fit_aspect=c["fitAspect"], outpaint_margins=c["margins"])
        if py is None:
            match = takes and (ts is None or (ts["applied"] is False and ts["outputWidth"] == w_served and ts["outputHeight"] == h_served))
        else:
            match = (
                takes and ts is not None and ts["applied"] is True
                and ts["outputWidth"] == py["width"] and ts["outputHeight"] == py["height"]
                and ts["innerHeight"] == py["inner"][0] and ts["innerWidth"] == py["inner"][1]
                and ts["top"] == py["top"] and ts["left"] == py["left"]
                and all(abs(a - b) < 1e-6 for a, b in zip(ts["dims"], py["dims"]))
            )
        ts_label = "None" if ts is None else f"{ts['outputWidth']}x{ts['outputHeight']} applied={ts['applied']}"
        py_label = "None" if py is None else f"{py['width']}x{py['height']}"
        check(match, f"D parity #{idx + 1} ({fam} {sw}x{sh} -> {tw}x{th}, fit={c['fitAspect']}, m={c['margins']}, enabled={c['enabled']}): "
                     f"TS={ts_label} vs oracle={py_label}")
    print("  [RECORDED] Qwen 2.1 image outpaint is not applied on the core route (unqualified; the ruling covered the video models)")

    print("section E: the frontend wiring")
    zethus_store = (ROOT / "frontend" / "src" / "store" / "useZethusStore.ts").read_text(encoding="utf-8")
    gateway = (ROOT / "frontend" / "src" / "lib" / "gateway.ts").read_text(encoding="utf-8")
    panel = (ROOT / "frontend" / "src" / "components" / "inspector" / "SpatialOutpaintPanel.tsx").read_text(encoding="utf-8")
    rack = (ROOT / "frontend" / "src" / "components" / "inspector" / "ConditioningRack.tsx").read_text(encoding="utf-8")
    deck = (ROOT / "frontend" / "src" / "components" / "inspector" / "InspectorDeck.tsx").read_text(encoding="utf-8")

    check("result.outpaint_applied === true" in zethus_store, "E useZethusStore adopts resultSize when outpaint_applied is true")
    check("outpaint_enabled" in gateway and "outpaint_fit_aspect" in gateway and "outpaint_margins" in gateway,
          "E the gateway client serializes outpaint_enabled, outpaint_fit_aspect, outpaint_margins")
    check("data-outpaint-panel" in panel and "data-outpaint-toggle" in panel and "Fit to Aspect" in panel and "Manual (%)" in panel
          and "+25% Sides" in panel, "E SpatialOutpaintPanel renders the toggle, mode buttons, margins & presets")
    check("const outpaintSupported = takesOutpaint(family) && guideFrames.length > 0" in rack and "{outpaintSupported && (" in rack,
          "E the rack mounts the panel behind takesOutpaint, so no video family reaches it")
    check("imageMode && takesOutpaint(family) && imageConditioningUrl" in deck and "imageOutpaint?.applied" in deck,
          "E the deck mounts the panel in image mode for a family that takes outpaint")
    check("outpaintPreview?.applied" in deck and "runOutpaintPreview.outputWidth" in deck,
          "E the deck displays the preview size and stamps the expanded StudioItem dimensions")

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

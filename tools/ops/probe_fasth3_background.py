"""Z-671: FastH3 reference pictures have the background removed and filled white, automatically (Argon msg-542).

Argon's ruling (msg-542): FastH3 now (the only family whose reference reaches the worker, the Z-668 path); white fill (the
vendored default); automatic, on whenever a reference is used, with no toggle. The u2net asset is on disk
(``ckpts/support/rembg/u2net.onnx``), so no fetch is owed. The removal is the vendored call (rembg u2net on the CPU, alpha
matting, erode 1, bgcolor white with alpha 0, then RGB), built from the file on disk: the vendored ``new_rembg_session``
imports a ``preprocessing`` module this tree does not carry and fetches the asset when it is missing.

    Section 1  engine_bridge (CPU, the real u2net session, no card)
  A  the session builds from the on-disk asset on the CPU provider; a missing asset is a named refusal, never a download
  B  a synthetic picture (blue background, red subject) keeps its size and mode, its background is white, its subject is kept
  C  _h3_reference_inputs for FastH3 returns the removed picture, the same size, a white background; the rescale default stays 100
  D  the other families get (None, 100) and the removal does not run (a stub that raises proves it)
  E  no reference gets (None, 100) and no removal
  F  the call is the vendored one: alpha matting on, erode 1, bgcolor white with alpha 0 (a recording stub)
  G  one session per job, however many pictures
    Section 2  source pins (text)
  H  the removal sits behind the FastH3 gate and the non-empty guard, once; the H3 call still takes the references
  I  the bridge does not call the vendored new_rembg_session; the fill is white
  J  the picker's note names the removal and the white fill (frontend/src/components/inspector/ReferencePicker.tsx)

Run: backend\\.venv\\Scripts\\python.exe tools/ops/probe_fasth3_background.py
"""
from __future__ import annotations

import base64
import io
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "backend" / "engine"))

from PIL import Image, ImageDraw                        # noqa: E402

from app import config                                   # noqa: E402
from app.engine import engine_bridge as eb               # noqa: E402

FAILS: list[str] = []
WHITE = (255, 255, 255)


def check(ok: bool, what: str) -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {what}")
    if not ok:
        FAILS.append(what)


def picture() -> Image.Image:
    img = Image.new("RGB", (400, 300), (30, 90, 200))
    ImageDraw.Draw(img).ellipse((120, 60, 280, 260), fill=(220, 40, 40))
    return img


def b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def near(a, b, tol: int) -> bool:
    return all(abs(x - y) <= tol for x, y in zip(a, b))


def main() -> int:
    import shared.utils.utils as utils                   # the vendored utils: the deferred rembg shim lives here
    bridge_src = (ROOT / "backend" / "app" / "engine" / "engine_bridge.py").read_text(encoding="utf-8")
    note_src = (ROOT / "frontend" / "src" / "components" / "inspector" / "ReferencePicker.tsx").read_text(encoding="utf-8")
    real_remove = utils.remove
    real_session = eb._reference_rembg_session
    real_removal = eb._remove_reference_backgrounds

    print("Z-671 FastH3 reference background removal probe")
    print("section 1: engine_bridge (CPU)")
    session = eb._reference_rembg_session()
    check(session.inner_session.get_providers() == ["CPUExecutionProvider"],
          f"A the session builds from the on-disk asset on the CPU provider ({session.inner_session.get_providers()})")
    saved = config.CKPTS_DIR
    with tempfile.TemporaryDirectory() as tmp:
        config.CKPTS_DIR = Path(tmp)
        try:
            eb._reference_rembg_session()
            refused = False
        except RuntimeError as exc:
            refused = "not fetched silently" in str(exc)
        finally:
            config.CKPTS_DIR = saved
    check(refused, "A a missing asset is a named refusal (no download)")

    src_img = picture()
    removed = eb._remove_reference_backgrounds([src_img])[0]
    check(removed.size == src_img.size and removed.mode == "RGB",
          f"B the picture keeps its size and mode ({removed.size}, {removed.mode})")
    corners = [(5, 5), (394, 5), (5, 294), (394, 294)]
    check(all(near(removed.getpixel(p), WHITE, 2) for p in corners),
          f"B the background is white at the corners ({[removed.getpixel(p) for p in corners]})")
    check(near(removed.getpixel((200, 150)), (220, 40, 40), 40), f"B the subject is kept ({removed.getpixel((200, 150))})")

    job = {"image_refs": [b64(src_img)]}
    pictures, size = eb._h3_reference_inputs(job, "h3_fasth3_omni")
    check(pictures is not None and len(pictures) == 1 and pictures[0].size == src_img.size,
          "C FastH3 gets one reference, the same size")
    check(bool(pictures) and near(pictures[0].getpixel((5, 5)), WHITE, 2), "C the FastH3 reference has a white background")
    check(size == 100, f"C the rescale default stays 100 (got {size})")

    def boom(*args, **kwargs):
        raise AssertionError("the removal ran")
    eb._remove_reference_backgrounds = boom
    try:
        for family in ("h3_eros", "h3_fl2va", "ltx25_distilled"):
            try:
                got = eb._h3_reference_inputs(job, family)
            except AssertionError as exc:
                check(False, f"D {family}: {exc}")
                continue
            check(got == (None, 100), f"D {family} gets (None, 100) and no removal (got {got})")
        try:
            got = eb._h3_reference_inputs({}, "h3_fasth3_omni")
        except AssertionError as exc:
            check(False, f"E no reference: {exc}")
        else:
            check(got == (None, 100), f"E no reference gets (None, 100) and no removal (got {got})")
    finally:
        eb._remove_reference_backgrounds = real_removal

    calls: list[dict] = []

    def recorder(img, **kwargs):
        calls.append(kwargs)
        return img
    utils.remove = recorder
    try:
        eb._remove_reference_backgrounds([src_img, src_img])
    finally:
        utils.remove = real_remove
    fine = len(calls) == 2 and all(
        c.get("alpha_matting") is True and c.get("alpha_matting_erode_size") == 1
        and c.get("bgcolor") == [255, 255, 255, 0] and c.get("session") is not None for c in calls)
    check(fine, f"F the vendored call: alpha matting, erode 1, white with alpha 0 ({calls[0] if calls else None})")

    counter = {"n": 0}

    def counting():
        counter["n"] += 1
        return real_session()
    eb._reference_rembg_session = counting
    try:
        three, _ = eb._h3_reference_inputs({"image_refs": [b64(src_img)] * 3}, "h3_fasth3_omni")
    finally:
        eb._reference_rembg_session = real_session
    check(counter["n"] == 1 and len(three) == 3, f"G one session per job for three pictures (sessions {counter['n']})")

    print("section 2: source pins (text)")
    start = bridge_src.index("def _h3_reference_inputs(")
    body = bridge_src[start:bridge_src.index("H3_REFERENCE_BACKGROUND_FILL = ")]
    check(body.count("_remove_reference_backgrounds(") == 1 and "if pictures:" in body
          and body.index('if family != "h3_fasth3_omni":') < body.index("_remove_reference_backgrounds("),
          "H the removal sits behind the FastH3 gate and the non-empty guard, once")
    check("input_ref_images=ref_images, image_refs_relative_size=ref_size" in bridge_src,
          "H the H3 call still takes the references (Z-668, unchanged)")
    check(bridge_src.count("new_rembg_session(") == 0, "I the bridge does not call the vendored new_rembg_session")
    check("H3_REFERENCE_BACKGROUND_FILL = (255, 255, 255)" in bridge_src, "I the fill is white, the vendored default")
    check("The background behind people or objects is removed from each one, filled white, before the render." in note_src,
          "J the picker's note names the removal and the white fill")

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

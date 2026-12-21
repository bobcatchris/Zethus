"""Generate the committed media-geometry parity golden (Z-841 Step 1c.2 increment 1).

The native media library (native/media) must reproduce two pieces of the reference image
preprocessing bit-for-bit:

  * EXIF orientation — PIL ImageOps.exif_transpose's eight transforms (the orientation tag 1-8
    mapping to FLIP_LEFT_RIGHT / ROTATE_180 / FLIP_TOP_BOTTOM / TRANSPOSE / ROTATE_270 /
    TRANSVERSE / ROTATE_90; 1 or an unknown tag is a plain copy). The native side operates on a
    decoded RGBA buffer plus the orientation integer; this golden pins the exact pixel permutation
    and the output dimensions for each tag, including the alpha channel.

  * Qwen Image 2.1 grid alignment — media_reference._qwen21_ref_image's 32-pixel patch/VAE grid
    dimension arithmetic (target-area scaling, banker's round() to multiples of 32, minimum 32).
    The native side returns the (new_w, new_h) the reference's resized image would have; this
    golden pins those integers across a source x target matrix.

These are the pure, bit-exact-portable parts of media preprocessing. The stb decode/resize/write
path (which cannot be bit-identical to PIL for lossy formats) is increment 2 with a tolerance gate.

CPU-only: the arithmetic is native/tools/media_reference.py (the reference's _qwen21_ref_image, an oracle); no torch, no GPU
weights, no server.
The golden is committed; refresh by hand when the case matrix changes.

Run:  python tools/ops/gen_media_geometry_parity.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "native" / "tools"))

OUT = ROOT / "native" / "tests" / "data" / "media_geometry_parity.json"

from PIL import Image, ImageOps                          # noqa: E402
import media_reference as media_ref                          # noqa: E402

ORIENTATION_TAG = 0x0112


def fill_rgba(w: int, h: int) -> Image.Image:
    """A deterministic RGBA image with varied, non-symmetric pixels so every transform is observable."""
    im = Image.new("RGBA", (w, h))
    px = im.load()
    for y in range(h):
        for x in range(w):
            i = y * w + x
            px[x, y] = ((i * 5 + 1) % 256, (i * 13 + 2) % 256, (i * 29 + 3) % 256, (i * 17 + 4) % 256)
    return im


def flat(im: Image.Image) -> list[int]:
    return [c for pixel in im.getdata() for c in pixel]


def orient_cases() -> list[dict]:
    sizes = [(1, 1), (1, 5), (5, 1), (3, 2), (4, 4), (7, 5), (8, 8), (2, 9), (12, 7)]
    # 1-8 are the real tags; 0 and 9 are unknown values that must fall back to a plain copy.
    orientations = [1, 2, 3, 4, 5, 6, 7, 8, 0, 9]
    cases = []
    for (w, h) in sizes:
        src = fill_rgba(w, h)
        for ori in orientations:
            tagged = src.copy()
            exif = tagged.getexif()
            exif[ORIENTATION_TAG] = ori
            out = ImageOps.exif_transpose(tagged)
            ow, oh = out.size
            cases.append({
                "w": w, "h": h, "orientation": ori,
                "src": flat(src),
                "out_w": ow, "out_h": oh, "out": flat(out),
            })
    return cases


def grid_cases() -> list[dict]:
    sources = [(64, 64), (100, 100), (320, 240), (1920, 1080), (1080, 1920),
               (7, 13), (32, 32), (96, 64), (500, 333), (1024, 768), (31, 33), (2560, 1440)]
    targets = [(512, 512), (832, 480), (1024, 1024), (32, 32), (256, 256), (640, 384)]
    cache: dict[tuple[int, int], Image.Image] = {}
    cases = []
    for (sw, sh) in sources:
        if (sw, sh) not in cache:
            cache[(sw, sh)] = Image.new("RGB", (sw, sh))
        src = cache[(sw, sh)]
        for (tw, th) in targets:
            aligned = media_ref._qwen21_ref_image(src, tw, th)
            nw, nh = aligned.size
            cases.append({"src_w": sw, "src_h": sh, "width": tw, "height": th,
                          "new_w": nw, "new_h": nh})
    return cases


def main() -> None:
    orient = orient_cases()
    grid = grid_cases()
    payload = {"orient_cases": orient, "grid_cases": grid}
    OUT.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"{len(orient)} orientation cases, {len(grid)} grid cases -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
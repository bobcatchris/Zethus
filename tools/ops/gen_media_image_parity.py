"""Generate the committed media-codec & resize parity golden (Z-841 Step 1c.2 increment 2).

Generates compact, real PIL-encoded PNG / JPEG / WebP fixtures (with EXIF orientation, RGBA / LA /
palette tRNS transparency, base64 data URLs, lossy decode, resize filters, Qwen2.1 ref alignment,
and outpaint canvas composition) under native/tests/data/media_image_parity.json.

Host CTest `media_image_test` decodes and processes every case natively via zethus_media:
  * dimensions, container format, EXIF orientation tag, and alpha detection are exact;
  * lossless PNG / WebP decode, EXIF transpose after decode, and fill borders match bit-for-bit;
  * lossy JPEG/WebP decode and resize (Bilinear / Bicubic / Lanczos) hold tight MAE/max bounds vs PIL.

CPU-only: the alignment and the placement are native/tools/media_reference.py (the reference arithmetic, an oracle); the
data-URL decode is the gateway's own ``engine_bridge._load_image_bytes`` (what the native pre-stages call). No GPU work.
Run:  python tools/ops/gen_media_image_parity.py
"""
from __future__ import annotations

import base64
import io
import json
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "native" / "tools"))

OUT = ROOT / "native" / "tests" / "data" / "media_image_parity.json"

import numpy as np                                      # noqa: E402
from PIL import Image, ImageOps                         # noqa: E402
import media_reference as media_ref                  # noqa: E402
from app.engine import engine_bridge as eb              # noqa: E402

ORIENTATION_TAG = 0x0112


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def make_smooth_rgb(w: int, h: int) -> Image.Image:
    ys, xs = np.mgrid[0:h, 0:w]
    r = ((xs * 255) // max(1, w - 1)).astype(np.uint8)
    g = ((ys * 255) // max(1, h - 1)).astype(np.uint8)
    b = (((xs + ys) * 127) // max(1, w + h - 2)).astype(np.uint8)
    return Image.fromarray(np.stack([r, g, b], axis=-1))


def make_rgba_alpha(w: int, h: int) -> Image.Image:
    ys, xs = np.mgrid[0:h, 0:w]
    r = ((xs * 19 + 17) % 256).astype(np.uint8)
    g = ((ys * 29 + 43) % 256).astype(np.uint8)
    b = (((xs * 3 + ys * 7) * 11) % 256).astype(np.uint8)
    a = (((xs + ys) * 255) // max(1, w + h - 2)).astype(np.uint8)
    return Image.fromarray(np.stack([r, g, b, a], axis=-1))


def encode_pil(im: Image.Image, fmt: str, **kwargs) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format=fmt, **kwargs)
    return buf.getvalue()


def make_tiff_orientation_bytes(ori: int, little_endian: bool = True) -> bytes:
    # Minimal valid TIFF IFD0 containing tag 0x0112 (Orientation, SHORT=3, count=1, value=ori).
    endian = "<" if little_endian else ">"
    hdr = b"II\x2a\x00" if little_endian else b"MM\x00\x2a"
    ifd0_offset = struct.pack(endian + "I", 8)
    num_entries = struct.pack(endian + "H", 1)
    # Tag=0x0112, Type=3 (SHORT), Count=1, Value=ori in low 2 bytes of 4-byte field.
    if little_endian:
        val_field = struct.pack("<HH", ori, 0)
    else:
        val_field = struct.pack(">HH", ori, 0)
    entry = struct.pack(endian + "HHI", ORIENTATION_TAG, 3, 1) + val_field
    next_ifd = struct.pack(endian + "I", 0)
    return hdr + ifd0_offset + num_entries + entry + next_ifd


def inject_png_exif(png_bytes: bytes, tiff_bytes: bytes) -> bytes:
    import zlib
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    chunk_type = b"eXIf"
    crc = zlib.crc32(chunk_type + tiff_bytes) & 0xFFFFFFFF
    exif_chunk = struct.pack(">I", len(tiff_bytes)) + chunk_type + tiff_bytes + struct.pack(">I", crc)
    # Insert after IHDR (8 + 4 + 4 + 13 + 4 = 33 bytes).
    return png_bytes[:33] + exif_chunk + png_bytes[33:]


def flat_rgba(im: Image.Image) -> list[int]:
    return [c for px in im.convert("RGBA").getdata() for c in px]


def decode_cases() -> list[dict]:
    cases = []
    rgb = make_smooth_rgb(19, 13)
    rgba = make_rgba_alpha(17, 11)

    # 1. Lossless PNG (RGB and RGBA, keep_alpha false & true)
    png_rgb = encode_pil(rgb, "PNG")
    png_rgba = encode_pil(rgba, "PNG")
    # Palette PNG with tRNS transparency
    pal = Image.new("P", (8, 6))
    pal.putpalette([0, 0, 0, 255, 10, 20, 40, 200, 80] + [0] * (256 - 3) * 3)
    pal_pixels = [(x + y) % 3 for y in range(6) for x in range(8)]
    pal.putdata(pal_pixels)
    png_pal_trns = encode_pil(pal, "PNG", transparency=0)

    # Gray + Alpha PNG
    la = Image.new("LA", (9, 7))
    la.putdata([((x * 29 + y * 13) % 256, (x * 37) % 256) for y in range(7) for x in range(9)])
    png_la = encode_pil(la, "PNG")

    # Lossless WebP (RGB and RGBA)
    webp_rgb_lossless = encode_pil(rgb, "WEBP", lossless=True)
    webp_rgba_lossless = encode_pil(rgba, "WEBP", lossless=True)

    lossless_specs = [
        ("png_rgb_noalpha", "png", png_rgb, False, False, 1),
        ("png_rgba_keepalpha", "png", png_rgba, True, True, 1),
        ("png_rgba_dropalpha", "png", png_rgba, False, False, 1),
        ("png_pal_trns_keepalpha", "png", png_pal_trns, True, True, 1),
        ("png_la_keepalpha", "png", png_la, True, True, 1),
        ("webp_rgb_lossless", "webp", webp_rgb_lossless, False, False, 1),
        ("webp_rgba_lossless", "webp", webp_rgba_lossless, True, True, 1),
    ]
    for name, fmt, raw, keep_alpha, exp_alpha, exp_ori in lossless_specs:
        ref = eb._load_image_bytes(b64(raw), None, keep_alpha=keep_alpha)
        ref_rgba = ref.convert("RGBA")
        cases.append({
            "name": name,
            "format": fmt,
            "lossless": True,
            "keep_alpha": keep_alpha,
            "data_b64": b64(raw),
            "expected_w": ref_rgba.size[0],
            "expected_h": ref_rgba.size[1],
            "expected_has_alpha": exp_alpha,
            "expected_ori": exp_ori,
            "expected_rgba_b64": b64(ref_rgba.tobytes()),
        })

    # 2. EXIF orientation across JPEG (1..8, incl big-endian), WebP EXIF, and PNG eXIf
    base_orient = Image.new("RGBA", (12, 8))
    px = base_orient.load()
    for y in range(8):
        for x in range(12):
            px[x, y] = ((x * 21) % 256, (y * 31) % 256, ((x * 7 + y * 13) * 5) % 256, 255)

    for ori in range(1, 9):
        # PNG eXIf (bit-exact!)
        raw_png = inject_png_exif(encode_pil(base_orient.convert("RGB"), "PNG"),
                                  make_tiff_orientation_bytes(ori, little_endian=(ori % 2 == 1)))
        ref = ImageOps.exif_transpose(Image.open(io.BytesIO(raw_png))).convert("RGBA")
        cases.append({
            "name": f"png_exif_ori_{ori}",
            "format": "png",
            "lossless": True,
            "keep_alpha": False,
            "data_b64": b64(raw_png),
            "expected_w": ref.size[0],
            "expected_h": ref.size[1],
            "expected_has_alpha": False,
            "expected_ori": ori,
            "expected_rgba_b64": b64(ref.tobytes()),
        })

        # JPEG EXIF
        jpg_im = base_orient.convert("RGB")
        exif = jpg_im.getexif()
        exif[ORIENTATION_TAG] = ori
        raw_jpg = encode_pil(jpg_im, "JPEG", quality=98, exif=exif.tobytes())
        ref_jpg = ImageOps.exif_transpose(Image.open(io.BytesIO(raw_jpg))).convert("RGBA")
        cases.append({
            "name": f"jpeg_exif_ori_{ori}",
            "format": "jpeg",
            "lossless": False,
            "keep_alpha": False,
            "data_b64": b64(raw_jpg),
            "expected_w": ref_jpg.size[0],
            "expected_h": ref_jpg.size[1],
            "expected_has_alpha": False,
            "expected_ori": ori,
            "expected_rgba_b64": b64(ref_jpg.tobytes()),
        })

    # WebP EXIF (orientation 6 rotate 270)
    webp_im = base_orient.convert("RGB")
    exif_w = webp_im.getexif()
    exif_w[ORIENTATION_TAG] = 6
    raw_webp_exif = encode_pil(webp_im, "WEBP", lossless=True, exif=exif_w.tobytes())
    ref_webp_exif = ImageOps.exif_transpose(Image.open(io.BytesIO(raw_webp_exif))).convert("RGBA")
    cases.append({
        "name": "webp_exif_ori_6_lossless",
        "format": "webp",
        "lossless": True,
        "keep_alpha": False,
        "data_b64": b64(raw_webp_exif),
        "expected_w": ref_webp_exif.size[0],
        "expected_h": ref_webp_exif.size[1],
        "expected_has_alpha": False,
        "expected_ori": 6,
        "expected_rgba_b64": b64(ref_webp_exif.tobytes()),
    })

    # 3. Lossy WebP & JPEG decode (tolerance check)
    raw_lossy_webp = encode_pil(rgb, "WEBP", quality=90)
    ref_lossy_webp = Image.open(io.BytesIO(raw_lossy_webp)).convert("RGBA")
    cases.append({
        "name": "webp_lossy_q90",
        "format": "webp",
        "lossless": False,
        "keep_alpha": False,
        "data_b64": b64(raw_lossy_webp),
        "expected_w": ref_lossy_webp.size[0],
        "expected_h": ref_lossy_webp.size[1],
        "expected_has_alpha": False,
        "expected_ori": 1,
        "expected_rgba_b64": b64(ref_lossy_webp.tobytes()),
    })
    return cases


def resize_cases() -> list[dict]:
    cases = []
    src = make_smooth_rgb(48, 32)
    src_rgba = src.convert("RGBA")
    configs = [
        ("bilinear_up", (72, 48), "bilinear", Image.Resampling.BILINEAR),
        ("bilinear_down", (24, 16), "bilinear", Image.Resampling.BILINEAR),
        ("bicubic_up", (64, 48), "bicubic", Image.Resampling.BICUBIC),
        ("bicubic_down", (24, 16), "bicubic", Image.Resampling.BICUBIC),
        ("lanczos_up", (96, 64), "lanczos", Image.Resampling.LANCZOS),
        ("lanczos_down", (32, 24), "lanczos", Image.Resampling.LANCZOS),
        ("qwen21_ref_832x480", None, "qwen21_ref", Image.Resampling.LANCZOS),
    ]
    for name, dst_size, filter_name, pil_filter in configs:
        if filter_name == "qwen21_ref":
            ref = media_ref._qwen21_ref_image(src, 64, 64)
            tw, th = ref.size
        else:
            tw, th = dst_size
            ref = src.resize((tw, th), resample=pil_filter)
        ref_rgba = ref.convert("RGBA")
        cases.append({
            "name": name,
            "filter": filter_name,
            "src_w": src_rgba.size[0],
            "src_h": src_rgba.size[1],
            "src_rgba_b64": b64(src_rgba.tobytes()),
            "target_w": 64 if filter_name == "qwen21_ref" else tw,
            "target_h": 64 if filter_name == "qwen21_ref" else th,
            "expected_w": ref_rgba.size[0],
            "expected_h": ref_rgba.size[1],
            "expected_rgba_b64": b64(ref_rgba.tobytes()),
        })
    return cases


def outpaint_canvas_case() -> dict:
    src = make_smooth_rgb(64, 64)
    placement = media_ref._h3_outpaint_placement(
        [src], "h3_fl2va", "V", 128, 64,
        outpaint_enabled=True, outpaint_margins=(20.0, 20.0, 20.0, 20.0), expand_outward=True,
    )
    assert placement is not None
    # PIL uint8 canvas matching _h3_canvas_tensor geometry
    ih, iw = placement["inner"]
    top, left = placement["top"], placement["left"]
    cw, ch = placement["width"], placement["height"]
    pil_canvas = Image.new("RGBA", (cw, ch), (127, 127, 127, 255))
    inner = src.convert("RGBA").resize((iw, ih), resample=Image.Resampling.LANCZOS)
    pil_canvas.paste(inner, (left, top))
    return {
        "src_w": src.size[0],
        "src_h": src.size[1],
        "src_rgba_b64": b64(src.convert("RGBA").tobytes()),
        "placement": {
            "width": cw,
            "height": ch,
            "inner_width": iw,
            "inner_height": ih,
            "left": left,
            "top": top,
        },
        "expected_rgba_b64": b64(pil_canvas.tobytes()),
    }


def main() -> None:
    payload = {
        "decode_cases": decode_cases(),
        "resize_cases": resize_cases(),
        "outpaint_canvas_case": outpaint_canvas_case(),
    }
    OUT.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(
        f"{len(payload['decode_cases'])} decode cases, "
        f"{len(payload['resize_cases'])} resize cases -> {OUT.relative_to(ROOT)}"
    )


if __name__ == "__main__":
    main()

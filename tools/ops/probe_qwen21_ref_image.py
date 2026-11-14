"""CPU probe: Qwen Image 2.1 conditioning images align to the 32-pixel patch/VAE grid.

Verifies:
  A  _qwen21_ref_image snaps arbitrary dimensions (1920x1080, 720x1280, 1000x750,
     101x101, 4096x64, 3024x4032, 832x1248) to multiples of 32 >= 32, preserves
     aspect ratio and RGBA mode, and returns exact-grid matches untouched.
  B  _load_image_bytes preserves alpha when keep_alpha=True on transparent PNGs and
     flattens to RGB when opaque.
  C  Qwen21Processor rejects raw unaligned images with
     'Reference image dimensions must be multiples of 32.' and accepts the
     aligned output of _qwen21_ref_image.
  D  _generate_family across qwen21_turbo, qwen21_noctq, and qwen21_base aligns
     unaligned image_b64 inputs before calling pipeline.generate(input_ref_images=...).

    python tools/ops/probe_qwen21_ref_image.py
"""
from __future__ import annotations

import base64
import io
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.engine import engine_bridge as eb  # noqa: E402

failures = 0


def check(ok: bool, label: str, detail: str = "") -> None:
    global failures
    failures += 0 if ok else 1
    print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f"  -- {detail}" if detail else ""))


def png_b64(w: int, h: int, mode: str = "RGB") -> str:
    color = (40, 120, 200, 128) if mode == "RGBA" else (40, 120, 200)
    img = Image.new(mode, (w, h), color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def main() -> int:
    # A. Grid alignment across common and extreme input sizes
    cases = [
        (1920, 1080, 1024, 1024),
        (720, 1280, 1024, 1024),
        (1000, 750, 832, 1248),
        (101, 101, 1024, 1024),
        (4096, 64, 512, 512),
        (10000, 10, 512, 512),
        (3024, 4032, 1024, 1024),
        (832, 1248, 832, 1248),
    ]
    for sw, sh, tw, th in cases:
        src = Image.new("RGB", (sw, sh), (10, 20, 30))
        out = eb._qwen21_ref_image(src, tw, th)
        ow, oh = out.size
        aligned = ow >= 32 and oh >= 32 and ow % 32 == 0 and oh % 32 == 0
        check(aligned, f"A {sw}x{sh} -> {ow}x{oh} for target {tw}x{th}",
              f"mod32=({ow % 32}, {oh % 32})")
        if sw >= 32 and sh >= 32 and (sw / sh) < 10 and (sh / sw) < 10:
            ratio_drift = abs((ow / oh) / (sw / sh) - 1.0)
            check(ratio_drift < 0.05, f"A aspect preserved {sw}x{sh} -> {ow}x{oh}",
                  f"drift={ratio_drift:.3%}")

    exact = Image.new("RGB", (832, 1248), (1, 2, 3))
    check(eb._qwen21_ref_image(exact, 832, 1248) is exact,
          "A exact-grid reference image returned untouched")

    # B. Alpha handling
    rgba_src = Image.new("RGBA", (721, 961), (255, 0, 0, 64))
    rgba_aligned = eb._qwen21_ref_image(rgba_src, 1024, 1024)
    check(rgba_aligned.mode == "RGBA" and rgba_aligned.size[0] % 32 == 0 and rgba_aligned.size[1] % 32 == 0,
          "A/B RGBA mode preserved across 32px alignment", f"{rgba_aligned.mode} {rgba_aligned.size}")
    loaded_rgba = eb._load_image_bytes(png_b64(721, 961, "RGBA"), None, keep_alpha=True)
    loaded_rgb = eb._load_image_bytes(png_b64(721, 961, "RGB"), None, keep_alpha=True)
    check(loaded_rgba.mode == "RGBA" and loaded_rgb.mode == "RGB",
          "B _load_image_bytes keep_alpha keeps RGBA for transparent and RGB for opaque")

    # C. Real Qwen21Processor contract if encoder assets are on disk
    enc_dir = ROOT / "ckpts" / "encoders" / "Qwen3-VL-8B-Instruct"
    tok = enc_dir / "tokenizer_legacy.json"
    tok_cfg = enc_dir / "tokenizer_config_legacy.json"
    pre_cfg = enc_dir / "preprocessor_config.json"
    if tok.is_file() and tok_cfg.is_file() and pre_cfg.is_file():
        sys.path.insert(0, str(ROOT / "backend" / "engine"))
        import torch  # noqa: E402
        from models.qwen21.processor import Qwen21Processor  # noqa: E402

        proc = Qwen21Processor(str(enc_dir), str(pre_cfg), tokenizer_path=str(tok), tokenizer_config_path=str(tok_cfg))
        raw = Image.new("RGB", (1920, 1080), (50, 60, 70))
        threw = False
        try:
            proc(text=["<|image_pad|> edit"], images=[raw])
        except ValueError as exc:
            threw = "multiples of 32" in str(exc)
        check(threw, "C raw 1920x1080 triggers Qwen21Processor ValueError")

        fixed = eb._qwen21_ref_image(raw, 1024, 1024)
        encoded = proc(text=["<|image_pad|> edit"], images=[fixed])
        check("pixel_values" in encoded and "image_grid_thw" in encoded,
              "C aligned reference passes Qwen21Processor",
              f"size={fixed.size}, grid={encoded['image_grid_thw'].tolist()}")
    else:
        check(True, "C Qwen3-VL-8B-Instruct assets absent on disk; processor replay skipped")

    # D. _generate_family end-to-end mock across all 3 qwen21 families
    import numpy as np  # noqa: E402
    import torch  # noqa: E402

    seen_calls = []

    class FakePipeline:
        _interrupt = False

        def generate(self, **kwargs):
            seen_calls.append(kwargs)
            w, h = kwargs["width"], kwargs["height"]
            return torch.zeros((3, 1, h, w), dtype=torch.uint8)

    unaligned_b64 = png_b64(1920, 1080, "RGBA")
    for fam in ("qwen21_turbo", "qwen21_noctq", "qwen21_base"):
        seen_calls.clear()
        handle = {"family": fam, "pipeline": FakePipeline(), "pipe": {}, "offloadobj": None}
        job = {
            "job_id": f"probe_{fam}",
            "model_id": fam,
            "prompt": "Make the jacket red",
            "resolution": "1024x1024",
            "steps": 8,
            "seed": 42,
            "image_b64": unaligned_b64,
        }
        res = eb.generate(handle, job, None, lambda _e: None, lambda: (0.0, 0.0))
        refs = seen_calls[0].get("input_ref_images") or []
        ok = (
            len(refs) == 1
            and refs[0].size[0] % 32 == 0
            and refs[0].size[1] % 32 == 0
            and refs[0].mode == "RGBA"
            and res["width"] == 1024
            and res["height"] == 1024
        )
        check(ok, f"D _generate_family({fam}) aligns 1920x1080 ref before pipeline.generate",
              f"ref={refs[0].size if refs else None} mode={refs[0].mode if refs else None}")

    print(f"\n{'ALL PASSED' if not failures else str(failures) + ' FAILED'}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

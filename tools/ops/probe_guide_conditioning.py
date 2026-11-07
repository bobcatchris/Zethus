"""Z-438: a guide clip reaches the pipelines as (3, T, H, W), the layout their video reader takes.

Static and CPU-only (no card, no weights, no worker). ``engine_bridge._conditioning_tensors`` builds the guide clip from the request's
guide pictures; ``w4_guide_clip`` (20261103-094008) died in the loading phase with
``ValueError: Unsupported video tensor shape: (3, 9, 1, 384, 640)`` because each picture was already (3, 1, H, W) and the stack on
dimension 1 made a fifth dimension. The Wan (``input_frames`` at engine_bridge line 2002), H3 (2033) and LTX/Sulphur (2053) calls share
the helper; LTX reads the clip as C, T, H, W (``input_frames.shape[1]`` frames, ``shape[-2:]`` size: ltx2.py lines 827, 1452, 1455).

  A  T = 1, 3, 9, 17 pictures at 640x384 and at 832x480: the guide is (3, T, H, W), float32, inside [-1, 1]; no guide gives None
  B  the pictures keep their order: frame t of the guide is picture t (pictures of constant, distinct colours)
  C  the pipelines' own ``_normalize_video_tensor`` takes the guide and returns (T, H, W, 3); the OLD five-dimension shape is refused
     by it (the probe sees the defect)
  D  the end picture is (3, H, W) as before
  E  mutant: the old construction (frame=True pictures stacked on dimension 1) fails A and C

Run: backend\\.venv\\Scripts\\python.exe tools/ops/probe_guide_conditioning.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "backend" / "engine"))

import torch                                                                   # noqa: E402
from PIL import Image                                                          # noqa: E402

from app.engine import engine_bridge as eb                                     # noqa: E402
from models.ltx2.ltx_pipelines.utils.media_io import _normalize_video_tensor               # noqa: E402

FAILS: list[str] = []


def check(ok: bool, what: str) -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {what}")
    if not ok:
        FAILS.append(what)


def pictures(n: int, size=(640, 384)) -> list:
    return [Image.new("RGB", size, ((37 * i) % 256, (91 * i + 20) % 256, (53 * i + 70) % 256)) for i in range(n)]


def old_guide(frames, w, h):
    return torch.stack([eb._image_tensor(f, w, h, frame=True) for f in frames], dim=1)


def main() -> int:
    print("A. the guide's shape")
    for (w, h) in ((640, 384), (832, 480)):
        for t in (1, 3, 9, 17):
            end, guide = eb._conditioning_tensors(None, pictures(t), w, h)
            ok = end is None and tuple(guide.shape) == (3, t, h, w) and guide.dtype == torch.float32 \
                and float(guide.min()) >= -1.0 and float(guide.max()) <= 1.0
            check(ok, f"T={t} at {w}x{h}: {tuple(guide.shape)} {guide.dtype}")
    end, guide = eb._conditioning_tensors(None, None, 640, 384)
    check(end is None and guide is None, "no end picture and no guide pictures: (None, None)")
    end, guide = eb._conditioning_tensors(None, [], 640, 384)
    check(guide is None, "an empty guide list: None")

    print("B. the order of the pictures")
    pics = pictures(9)
    _, guide = eb._conditioning_tensors(None, pics, 640, 384)
    for t, pic in enumerate(pics):
        want = eb._image_tensor(pic, 640, 384, frame=False)
        if not torch.equal(guide[:, t], want):
            check(False, f"frame {t} is not picture {t}")
            break
    else:
        check(True, "frame t of the guide is picture t, for t = 0..8")

    print("C. the pipelines' video reader")
    for t in (1, 9, 17):
        _, guide = eb._conditioning_tensors(None, pictures(t), 640, 384)
        got = _normalize_video_tensor(guide)
        check(tuple(got.shape) == (t, 384, 640, 3), f"_normalize_video_tensor takes the T={t} guide: {tuple(got.shape)}")
    bad = old_guide(pictures(9), 640, 384)
    try:
        _normalize_video_tensor(bad)
        check(False, f"the old shape {tuple(bad.shape)} was refused")
    except ValueError as exc:
        check("Unsupported video tensor shape" in str(exc) and tuple(bad.shape) == (3, 9, 1, 384, 640),
              f"the old shape {tuple(bad.shape)} is refused: {exc}")

    print("D. the end picture")
    end, _ = eb._conditioning_tensors(pictures(1)[0], None, 640, 384)
    check(tuple(end.shape) == (3, 384, 640), f"end picture: {tuple(end.shape)}")

    print("E. mutant: the old construction")
    mutant = old_guide(pictures(9), 640, 384)
    check(tuple(mutant.shape) != (3, 9, 384, 640), f"the old construction gives {tuple(mutant.shape)}, not (3, 9, 384, 640): the probe sees the defect")

    print()
    if FAILS:
        print(f"FAIL {len(FAILS)}: " + "; ".join(FAILS))
        return 1
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())


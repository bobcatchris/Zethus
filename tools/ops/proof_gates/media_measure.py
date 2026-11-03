"""Z-423 (ZCode-1): the measurements a judge makes on a finished clip, read from the file and nothing else.

A receipt records that a clip exists and what the muxer says about it; it does not record whether the picture is
blank or whether the first frame is the conditioning image. These functions read the file the receipt names:

  clip_frames(path, which)          decoded RGB frames (uint8, HxWx3) at the requested positions
  luma_variance(frame)              variance of the 0..255 luma plane (a blank or flat frame reads ~0)
  clip_content(path)                frames decoded, the variance of up to SAMPLES evenly spaced frames, and whether the
                                    clip is blank (every sampled frame under BLANK_VARIANCE_FLOOR)
  similarity(a, b)                  SSIM (global, the measure ZCode-2 used for the G4 threshold), cosine similarity and
                                    PSNR of two RGB frames, resized to the smaller one when sizes differ
  file_sha256_prefix(path, n)       the sha256 prefix a receipt prints for the conditioning image

BLANK_VARIANCE_FLOOR is the judge's frame-variance floor of plan G3: it sits far below every real clip measured on
2026-11-03 (see Temp/zc1/g_calibrate.py, printed by the self-test) and far above a flat frame.

Imports of av, numpy and PIL are lazy so a probe that never reads a clip does not need them.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

SAMPLES = 5
BLANK_VARIANCE_FLOOR = 4.0     # luma variance on the 0..255 scale; a flat frame is 0.0, a dim real scene is in the hundreds


def _np():
    import numpy as np
    return np


def clip_frames(path, positions):
    """Decode the clip at ``path`` and return {position: HxWx3 uint8} for each position ('first', 'last' or an int)."""
    import av
    container = av.open(str(path))
    try:
        stream = container.streams.video[0]
        frames = [f.to_ndarray(format="rgb24") for f in container.decode(stream)]
    finally:
        container.close()
    out = {}
    for p in positions:
        if not frames:
            out[p] = None
        elif p == "first":
            out[p] = frames[0]
        elif p == "last":
            out[p] = frames[-1]
        else:
            out[p] = frames[min(max(int(p), 0), len(frames) - 1)]
    out["_count"] = len(frames)
    return out


def luma_variance(frame) -> float:
    np = _np()
    f = frame.astype("float64")
    luma = 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]
    return float(np.var(luma))


def clip_content(path) -> dict:
    """Decode every frame, return the count and the luma variance of SAMPLES evenly spaced frames."""
    import av
    np = _np()
    container = av.open(str(path))
    try:
        stream = container.streams.video[0]
        frames = [f.to_ndarray(format="rgb24") for f in container.decode(stream)]
    finally:
        container.close()
    n = len(frames)
    if n == 0:
        return {"frames_decoded": 0, "variances": [], "blank": True, "max_variance": 0.0}
    idx = sorted({int(round(i * (n - 1) / max(SAMPLES - 1, 1))) for i in range(SAMPLES)})
    variances = [luma_variance(frames[i]) for i in idx]
    return {"frames_decoded": n, "sampled": idx, "variances": variances, "max_variance": max(variances),
            "blank": max(variances) < BLANK_VARIANCE_FLOOR}


def _match(a, b):
    np = _np()
    if a.shape == b.shape:
        return a.astype("float64"), b.astype("float64")
    from PIL import Image
    h, w = min(a.shape[0], b.shape[0]), min(a.shape[1], b.shape[1])
    ra = np.asarray(Image.fromarray(a).resize((w, h), Image.LANCZOS)).astype("float64")
    rb = np.asarray(Image.fromarray(b).resize((w, h), Image.LANCZOS)).astype("float64")
    return ra, rb


def similarity(a, b) -> dict:
    """SSIM (global, 0..255 scale, on luma), cosine similarity of the flattened RGB vectors, and PSNR in dB."""
    np = _np()
    x, y = _match(a, b)
    mse = float(np.mean((x - y) ** 2))
    psnr = float("inf") if mse == 0.0 else float(10.0 * np.log10(255.0 ** 2 / mse))
    xv, yv = x.reshape(-1), y.reshape(-1)
    denom = float(np.linalg.norm(xv) * np.linalg.norm(yv))
    cosine = float(np.dot(xv, yv) / denom) if denom else 0.0
    lx = 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]
    ly = 0.299 * y[..., 0] + 0.587 * y[..., 1] + 0.114 * y[..., 2]
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mx, my = float(lx.mean()), float(ly.mean())
    vx, vy = float(lx.var()), float(ly.var())
    cov = float(((lx - mx) * (ly - my)).mean())
    ssim = ((2 * mx * my + c1) * (2 * cov + c2)) / ((mx ** 2 + my ** 2 + c1) * (vx + vy + c2))
    return {"ssim": float(ssim), "cosine": cosine, "psnr_db": psnr}


def file_sha256_prefix(path, n: int = 12) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def read_image(path):
    from PIL import Image
    return _np().asarray(Image.open(str(path)).convert("RGB"))

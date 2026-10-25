"""Latent preview encoding — torch-free and FastAPI-free on purpose.

The engine worker imports this module to turn intermediate latents/activations
into 256x256 WebP frames (10 fps relay, PRD 4.1 / 6.2); the WebSocket hub
re-exports the same helpers so both sides share one framing definition:

    [0..3] job_id hash (uint32 LE, CRC32) | [4..5] step (uint16 LE)
    | [6..7] frame index (uint16 LE) | WebP payload
"""
from __future__ import annotations

import binascii
import io
import struct
import zlib

import numpy as np

from .. import config

_FRAME_HEADER = struct.Struct("<IHH")


def encode_latent_webp(tensor, size: int = config.LATENT_PREVIEW_SIZE, quality: int = config.LATENT_PREVIEW_QUALITY) -> bytes:
    """Render a latent/activation tensor (anything with ``.numpy()``, or an ndarray-like) as a
    256x256 WebP preview: min-max normalised, mean-reduced to one channel, bilinear upscale.
    Decode latency on the Studio side stays < 8 ms."""
    from PIL import Image
    arr = tensor.numpy() if hasattr(tensor, "numpy") else np.asarray(tensor)
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim > 2:                       # (rows, k, n) activations -> mean over rows/k; latents vary in layout
        arr = arr.reshape(-1, arr.shape[-1]).mean(axis=1)
    flat = arr.ravel()
    lo, hi = float(flat.min()), float(flat.max())
    img8 = np.empty(flat.size, dtype=np.uint8)
    if hi > lo:
        np.divide(flat - lo, hi - lo, out=img8, casting="unsafe")
        img8 *= 255
    else:
        img8.fill(128)
    side = int(np.sqrt(flat.size)) or 1
    img8 = img8[: side * side].reshape(side, side)
    image = Image.fromarray(img8, mode="L").resize((size, size), Image.BILINEAR)
    buf = io.BytesIO()
    image.save(buf, format="WEBP", quality=quality, method=4)
    return buf.getvalue()


def job_id_hash(job_id: str) -> int:
    return binascii.crc32(job_id.encode()) & 0xFFFFFFFF


def frame_packet(job_id: str, step: int, frame_idx: int, webp: bytes) -> bytes:
    """The 8-byte-header binary packet pushed over /ws/live."""
    return _FRAME_HEADER.pack(job_id_hash(job_id), step & 0xFFFF, frame_idx & 0xFFFF) + webp

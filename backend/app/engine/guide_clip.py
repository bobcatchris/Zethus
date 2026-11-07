"""Z-665: the frame count of a control clip, as the LTX video encoder takes it (torch-free).

The LTX video VAE encodes a clip only when its frame count is 1 + 8k
(``ltx_core/model/video_vae/video_vae.py``, "Invalid number of frames: Encode input must have 1 + 8 * x frames").
The Studio samples a control clip to one picture per frame and caps the count at 64 (``frontend/src/lib/conditioning.ts``),
so a clip arrives as 64 or as its own count, and 64 is not legal. The proof's control-clip jobs died there (receipts
20261107-034948 and 20261107-035115).

``snap_guide_count`` gives the largest legal count not above the sent one: a clip is never padded and never grows.
``guide_indices`` picks that many of the sent pictures evenly, always the first and the last, in order.
Pure integer arithmetic: this module imports nothing, so the gateway and the probes can read it without torch.
"""
from __future__ import annotations

LTX_STRIDE = 8


def snap_guide_count(sent: int, stride: int = LTX_STRIDE) -> int:
    """The largest count 1 + stride*k that is not above ``sent`` (1 for 1 to stride pictures)."""
    if sent < 1:
        raise ValueError("a guide clip has at least one picture")
    return ((sent - 1) // stride) * stride + 1


def guide_indices(sent: int, keep: int) -> list[int]:
    """``keep`` indices into ``sent`` pictures, evenly spread, first and last included, strictly increasing.

    One kept picture is the first one. With keep >= 2 the spacing is (sent - 1) / (keep - 1), at least one, so no picture
    repeats and the floor of each step keeps the order.
    """
    if not 1 <= keep <= sent:
        raise ValueError(f"keep {keep} must be between 1 and the {sent} sent pictures")
    if keep == 1:
        return [0]
    return [(i * (sent - 1)) // (keep - 1) for i in range(keep)]


def guide_plan(sent: int, stride: int = LTX_STRIDE) -> dict:
    """The record a job carries: what the Studio sent, what reached the encoder, and which pictures were kept."""
    keep = snap_guide_count(sent, stride)
    return {"guide_frames_sent": sent, "guide_frames_used": keep, "guide_indices": guide_indices(sent, keep)}

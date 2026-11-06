"""M458 Z-646: Continue Video and Continue Last Video - which source frames the continuation prefix carries.

Torch-free (the gateway imports it; the bridge turns the frames into the tensor). Rules, from ZCode-2's reference
(sections 2, 3 and 6, wgp.py) and Argon's msg-459 field names:

- the source is one of three: an upload (``continue_video_b64``), a file under the outputs tree (``continue_video_path``),
  or the newest video in the outputs videos directory (``continue_last_video``, resolved when the request arrives);
- ``continue_truncate``: N above 0 keeps the first N frames of the source, N below 0 drops the last |N| frames, 0 keeps all
  (wgp: "negative truncates from End");
- the anchor is the last frame of the truncated source. The prefix is its last ``PREFIX_FRAMES`` frames (one H3 overlap
  window). Both the H3 and the LTX engines read the FIRST frames of the ``input_video`` they are given, so the bridge
  hands them this tail, not the head of the source;
- frames are resampled by nearest index from the source's fps to the family's fps before the tail is taken.
"""
from __future__ import annotations

from pathlib import Path

PREFIX_FRAMES = 17                      # one H3 overlap window (the H3 pipeline normalises the prefix to its 17-frame grid)
VIDEO_SUFFIXES = (".mp4", ".mov", ".mkv")


def resolve_newest_video(directory: Path) -> Path | None:
    """The newest mp4, mov or mkv in ``directory`` by modification time (wgp's fallback; Zethus keeps no per-session queue)."""
    if not directory.is_dir():
        return None
    files = [p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES]
    return max(files, key=lambda p: p.stat().st_mtime, default=None)


def truncated_span(count: int, truncate: int) -> tuple[int, int]:
    """(start, stop) of the source frames kept: N above 0 keeps the first N, N below 0 drops the last |N|, 0 keeps all."""
    count = max(0, int(count))
    truncate = int(truncate or 0)
    if truncate > 0:
        return 0, min(count, truncate)
    if truncate < 0:
        return 0, max(0, count + truncate)
    return 0, count


def prefix_indices(count: int, truncate: int, src_fps: float | None, dst_fps: float,
                   prefix: int = PREFIX_FRAMES) -> list[int]:
    """The source frame indices the prefix carries, in order: the last ``prefix`` frames of the truncated span, after
    nearest-index resampling from ``src_fps`` to ``dst_fps``. An empty list when the truncation leaves no frames."""
    start, stop = truncated_span(count, truncate)
    span = stop - start
    if span <= 0:
        return []
    if src_fps and dst_fps and abs(float(src_fps) - float(dst_fps)) > 1e-6:
        rate = float(dst_fps) / float(src_fps)
        out_count = max(1, int(span * rate))
        indices = [start + min(span - 1, int(round(i / rate))) for i in range(out_count)]
    else:
        indices = list(range(start, stop))
    return indices[-int(prefix):] if int(prefix) > 0 else []


def outputs_relative(path: Path, root: Path) -> bool:
    """True when ``path`` (already resolved) lies under ``root`` (already resolved)."""
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True

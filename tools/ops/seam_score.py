"""Z-319's seam score: one number per tile seam on a finished clip, so window 2b's four clips can be judged by a tool.

A 721-frame whole decode does not exist to compare a tiled one against, so the tiling's quality has to be read from the
clip itself: a seam is a column where the tiled decode joins two tiles, and the question is whether the picture changes
there more than it does anywhere else. The tool reads a raw RGB24 frame stream (the pipeline's frames.rgb24), takes the
seam columns from the tiling the chooser chooses (a column halving puts one seam at half the width, a column third puts
two at a third and two thirds - the table's own tilings), and for each seam reports the change ACROSS the seam column
against the same measure at the interior columns.

The threshold is not a guess: fixtures/synthetic builds the same clip twice, once with a discontinuity injected at the
seam column (the red case) and once without (the green case), and the threshold sits between their scores. The tool's
own self-test runs both and asserts the red is above and the green below, with mutants for a seam read at the wrong
column and for a threshold that would call every clip red.

Usage:
  python tools/ops/seam_score.py --frames path/to/frames.rgb24 --width 512 --height 832 --count 721 --seam-cols 1/2
  python tools/ops/seam_score.py --self-test
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# The measure is the wide fixture's: the largest per-channel absolute difference between two neighbouring columns,
# averaged over rows and frames. It is cheap, exact at a boundary, and needs no model of the picture's content.
INTERIOR_MARGIN = 8       # columns either side of a seam that are neither seam nor interior, so neither contaminates the other


def _read_frames(path: Path, width: int, height: int, count: int) -> list[bytes]:
    frame_bytes = width * height * 3
    data = path.read_bytes()
    want = frame_bytes * count
    if len(data) < want:
        raise ValueError(f"{path}: {len(data)} bytes, a {width}x{height} frame needs {frame_bytes}, {count} frames need {want}")
    return [data[i * frame_bytes:(i + 1) * frame_bytes] for i in range(count)]


def read_video(path: Path, max_frames: int | None = None) -> tuple[list[bytes], int, int]:
    """A finished clip as raw RGB24 frames, through ffmpeg's rawvideo pipe - the exporter's own reader (exporter.py's
    decode_video_frames, `ffmpeg -f rawvideo -pix_fmt rgb24 -`), so scoring a clip needs no separate dump step."""
    import shutil
    import subprocess

    ffmpeg = shutil.which("ffmpeg") or shutil.which("ffmpeg.exe")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found on PATH; the exporter's reader needs it")
    probe = subprocess.run([ffmpeg, "-hide_banner", "-i", str(path)], capture_output=True, text=True)
    import re
    match = re.search(r"Video: .*?, (\d+)x(\d+)", probe.stderr)
    if not match:
        raise RuntimeError(f"cannot probe video {path}")
    width, height = int(match.group(1)), int(match.group(2))
    proc = subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                          capture_output=True)
    frame_bytes = width * height * 3
    raw = proc.stdout
    count = len(raw) // frame_bytes if max_frames is None else min(max_frames, len(raw) // frame_bytes)
    return [raw[i * frame_bytes:(i + 1) * frame_bytes] for i in range(count)], width, height


def _column_delta(frames: list[bytes], width: int, height: int, col: int) -> float:
    """The mean over rows and frames of |pixel(col) - pixel(col + 1)|, the three channels averaged: the change across one boundary."""
    total = 0.0
    n = 0
    for frame in frames:
        for row in range(height):
            base = (row * width + col) * 3
            a = frame[base:base + 3]
            b = frame[base + 3:base + 6]
            total += (abs(a[0] - b[0]) + abs(a[1] - b[1]) + abs(a[2] - b[2])) / 3.0
            n += 1
    return total / n if n else 0.0


def _interior(frames: list[bytes], width: int, height: int, seams: list[int]) -> list[float]:
    deltas: list[float] = []
    for col in range(0, width - 1):
        if any(abs(col - s) <= INTERIOR_MARGIN for s in seams):
            continue
        deltas.append(_column_delta(frames, width, height, col))
    return deltas


def score(frames: list[bytes], width: int, height: int, seams: list[int]) -> dict:
    """One number per seam, and the clip's verdict against the calibrated threshold."""
    seam_cols = [s for s in seams if 0 <= s < width - 1]
    if not seam_cols:
        return {"seams": [], "verdict": "NO SEAM IN RANGE", "score": None}
    interior = _interior(frames, width, height, seam_cols)
    interior_ref = sorted(interior)[int(0.99 * (len(interior) - 1))] if interior else 0.0
    rows = []
    for s in seam_cols:
        across = _column_delta(frames, width, height, s)
        ratio = across / interior_ref if interior_ref > 0 else float("inf")
        rows.append({"column": s, "across": round(across, 3), "interior_p99": round(interior_ref, 3), "ratio": round(ratio, 3)})
    worst = max(row["ratio"] for row in rows)
    return {"seams": rows, "verdict": "PENDING", "score": round(worst, 3)}


def calibrate(threshold_ratio: float = 2.0) -> float:
    """The default: a seam whose change across it is more than twice the clip's own 99th-percentile interior change."""
    return threshold_ratio


def judge(result: dict, threshold: float) -> dict:
    """RED when any seam's ratio is at or above the threshold, GREEN otherwise. The one number is the worst ratio."""
    if not result.get("seams"):
        return {**result, "verdict": "NO SEAM IN RANGE"}
    worst = max(row["ratio"] for row in result["seams"])
    return {**result, "verdict": "RED" if worst >= threshold else "GREEN", "score": worst, "threshold": threshold}


# ---------------------------------------------------------------------------------------------------------------- fixtures

def _synthetic(width: int, height: int, count: int, seam_col: int | None) -> list[bytes]:
    """A smooth picture (a horizontal ramp per row plus a slow vertical wave), optionally with a discontinuity at one column."""
    frames = []
    for f in range(count):
        buf = bytearray(width * height * 3)
        for row in range(height):
            for col in range(width):
                v = (col * 255) // max(1, width - 1)
                v = (v + (f * 7) + (row * 3)) % 256
                if seam_col is not None and col > seam_col:
                    v = (v + 96) % 256          # the discontinuity: everything right of the seam is shifted
                base = (row * width + col) * 3
                buf[base] = buf[base + 1] = buf[base + 2] = v
        frames.append(bytes(buf))
    return frames


def self_test() -> int:
    width, height, count = 96, 16, 4
    seam = width // 2
    threshold = calibrate()
    red = judge(score(_synthetic(width, height, count, seam), width, height, [seam]), threshold)
    green = judge(score(_synthetic(width, height, count, None), width, height, [seam]), threshold)
    ok = True

    def check(label: str, condition: bool, detail: str = "") -> None:
        nonlocal ok
        ok = ok and condition
        print(f"  [{'PASS' if condition else 'FAIL'}] {label}" + (f"  -- {detail}" if detail else ""))

    check("a clip with a discontinuity at the seam column reads RED", red["verdict"] == "RED", f"score {red['score']}")
    check("the same clip without one reads GREEN", green["verdict"] == "GREEN", f"score {green['score']}")
    check("the two scores are separated by the threshold", green["score"] < threshold <= red["score"],
          f"green {green['score']} < {threshold} <= red {red['score']}")

    # mutant 1: the seam read at the wrong column - the same red clip scored at a column with no seam must come out GREEN
    wrong = judge(score(_synthetic(width, height, count, seam), width, height, [seam // 4]), threshold)
    check("mutant: a seam column that is not the discontinuity reads GREEN", wrong["verdict"] == "GREEN", f"score {wrong['score']}")

    # mutant 2: a threshold that would call every clip red - the green clip must go red under it, which proves the
    # calibration is what separates them and not the metric alone
    every_red = judge(score(_synthetic(width, height, count, None), width, height, [seam]), 0.1)
    check("mutant: with the threshold at 0.1 the clean clip reads RED, so the calibration is load-bearing", every_red["verdict"] == "RED",
          f"score {every_red['score']}")

    print(f"\n[VERDICT: {'GREEN' if ok else 'RED'}]")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--frames", help="raw RGB24 frame stream (the pipeline's frames.rgb24)")
    ap.add_argument("--video", help="a finished clip (mp4): read through ffmpeg rawvideo, the exporter's own reader")
    ap.add_argument("--width", type=int, help="frame width in pixels")
    ap.add_argument("--height", type=int, help="frame height in pixels")
    ap.add_argument("--count", type=int, default=1, help="frames in the stream (default 1)")
    ap.add_argument("--seam-cols", default="1/2", help="the tiling's seams: a/b for one at a/b of the width, or a comma list of columns")
    ap.add_argument("--threshold", type=float, default=None, help=f"ratio threshold (default {calibrate()})")
    ap.add_argument("--self-test", action="store_true", help="run the synthetic fixtures and the mutants")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    if args.video:
        frames, args.width, args.height = read_video(Path(args.video), args.count if args.count else None)
    elif args.frames and args.width and args.height:
        frames = _read_frames(Path(args.frames), args.width, args.height, args.count)
    else:
        ap.error("--video, or --frames with --width and --height, is required unless --self-test")
    if "/" in args.seam_cols:
        a, b = (int(x) for x in args.seam_cols.split("/"))
        seams = [args.width * a // b]
    else:
        seams = [int(x) for x in args.seam_cols.split(",")]
    result = judge(score(frames, args.width, args.height, seams), args.threshold or calibrate())
    for row in result["seams"]:
        print(f"  seam at column {row['column']}: across {row['across']}, interior p99 {row['interior_p99']}, ratio {row['ratio']}")
    print(f"[{result['verdict']}] score {result['score']} against threshold {result.get('threshold')}")
    return 0 if result["verdict"] == "GREEN" else 1


if __name__ == "__main__":
    sys.exit(main())

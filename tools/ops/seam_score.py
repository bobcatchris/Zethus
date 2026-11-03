"""Z-319's seam score: one number per tile seam on a finished clip, so window 2b's four clips can be judged by a tool.

A 721-frame whole decode does not exist to compare a tiled one against, so the tiling's quality has to be read from the
clip itself: a seam is a boundary where the tiled decode joins two tiles (spatial columns/rows, or temporal frames),
and the question is whether the picture changes there more than it does anywhere else.

Supports both spatial column/row seams and temporal frame seams.

Usage:
  python tools/ops/seam_score.py --frames path/to/frames.rgb24 --width 512 --height 832 --count 721 --seam-cols 1/2
  python tools/ops/seam_score.py --video path/to/clip.mp4 --axis frames --seams 337,689
  python tools/ops/seam_score.py --self-test
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

INTERIOR_MARGIN = 8       # columns either side of a seam that are neither seam nor interior
FRAME_INTERIOR_MARGIN = 4 # frames either side of a temporal seam excluded from interior reference


def _read_frames(path: Path, width: int, height: int, count: int) -> list[bytes]:
    frame_bytes = width * height * 3
    data = path.read_bytes()
    want = frame_bytes * count
    if len(data) < want:
        raise ValueError(f"{path}: {len(data)} bytes, a {width}x{height} frame needs {frame_bytes}, {count} frames need {want}")
    return [data[i * frame_bytes:(i + 1) * frame_bytes] for i in range(count)]


def read_video(path: Path, max_frames: int | None = None) -> tuple[list[bytes], int, int]:
    """A finished clip as raw RGB24 frames, through ffmpeg's rawvideo pipe."""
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


# --------------------------------------------------------------------------------------------------- spatial scoring

def _column_delta(frames: list[bytes], width: int, height: int, col: int) -> float:
    """The mean over rows and frames of |pixel(col) - pixel(col + 1)|, the three channels averaged."""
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


def _interior_columns(frames: list[bytes], width: int, height: int, seams: list[int]) -> list[float]:
    deltas: list[float] = []
    for col in range(0, width - 1):
        if any(abs(col - s) <= INTERIOR_MARGIN for s in seams):
            continue
        deltas.append(_column_delta(frames, width, height, col))
    return deltas


def score(frames: list[bytes], width: int, height: int, seams: list[int]) -> dict:
    """One number per column seam, and the clip's verdict against the calibrated threshold."""
    seam_cols = [s for s in seams if 0 <= s < width - 1]
    if not seam_cols:
        return {"axis": "width", "seams": [], "verdict": "NO SEAM IN RANGE", "score": None}
    interior = _interior_columns(frames, width, height, seam_cols)
    interior_ref = sorted(interior)[int(0.99 * (len(interior) - 1))] if interior else 0.0
    rows = []
    for s in seam_cols:
        across = _column_delta(frames, width, height, s)
        ratio = across / interior_ref if interior_ref > 0 else float("inf")
        rows.append({"column": s, "across": round(across, 3), "interior_p99": round(interior_ref, 3), "ratio": round(ratio, 3)})
    worst = max(row["ratio"] for row in rows)
    return {"axis": "width", "seams": rows, "verdict": "PENDING", "score": round(worst, 3)}


# -------------------------------------------------------------------------------------------------- temporal scoring

def _frame_delta(f1: bytes, f2: bytes) -> float:
    """Mean absolute difference between all pixels of two frames across RGB channels."""
    diff = sum(abs(a - b) for a, b in zip(f1, f2))
    return diff / len(f1) if len(f1) else 0.0


def score_temporal(frames: list[bytes], width: int, height: int, seams: list[int]) -> dict:
    """Score temporal frame seams: mean frame difference across seam boundaries vs interior p99."""
    num_frames = len(frames)
    valid_seams = [s for s in seams if 1 <= s < num_frames - 1]
    if not valid_seams:
        return {"axis": "frames", "seams": [], "verdict": "NO SEAM IN RANGE", "score": None}

    # Consecutive frame deltas across whole clip
    deltas = [_frame_delta(frames[i], frames[i + 1]) for i in range(num_frames - 1)]

    # Interior reference excludes vicinity of seams
    interior = [
        d for i, d in enumerate(deltas)
        if not any(abs(i - s) <= FRAME_INTERIOR_MARGIN for s in valid_seams)
    ]
    interior_p99 = sorted(interior)[int(0.99 * (len(interior) - 1))] if interior else 0.0

    rows = []
    for s in valid_seams:
        # Check transition at seam frame
        d_prev = deltas[s - 1] if s - 1 < len(deltas) else 0.0
        d_curr = deltas[s] if s < len(deltas) else 0.0
        across = max(d_prev, d_curr)
        ratio = across / interior_p99 if interior_p99 > 0 else float("inf")
        rows.append({
            "frame": s,
            "across_prev": round(d_prev, 3),
            "across_curr": round(d_curr, 3),
            "across": round(across, 3),
            "interior_p99": round(interior_p99, 3),
            "ratio": round(ratio, 3)
        })
    worst = max(row["ratio"] for row in rows)
    return {"axis": "frames", "seams": rows, "verdict": "PENDING", "score": round(worst, 3), "_deltas": deltas}


def whole_clip_scan(frames: list[bytes], deltas: list[float] | None = None) -> dict:
    """Scan all consecutive frame deltas to find the largest change anywhere."""
    if deltas is None:
        if len(frames) < 2:
            return {"max_delta": 0.0, "max_frame": 0, "mean_delta": 0.0}
        deltas = [_frame_delta(frames[i], frames[i + 1]) for i in range(len(frames) - 1)]
    if not deltas:
        return {"max_delta": 0.0, "max_frame": 0, "mean_delta": 0.0}
    max_idx = max(range(len(deltas)), key=lambda i: deltas[i])
    return {
        "max_delta": round(deltas[max_idx], 3),
        "max_frame": max_idx,
        "mean_delta": round(sum(deltas) / len(deltas), 3),
        "total_deltas": len(deltas)
    }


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


def _synthetic_temporal(width: int, height: int, count: int, seam_frame: int | None) -> list[bytes]:
    """A video with gentle temporal progression, optionally with a major discontinuity step at seam_frame."""
    frames = []
    for f in range(count):
        buf = bytearray(width * height * 3)
        # Slow smooth temporal shift
        base_val = (f * 2) % 256
        if seam_frame is not None and f >= seam_frame:
            base_val = (base_val + 100) % 256 # sharp jump across seam
        for row in range(height):
            for col in range(width):
                val = (base_val + col + row) % 256
                idx = (row * width + col) * 3
                buf[idx] = buf[idx + 1] = buf[idx + 2] = val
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

    # Spatial checks
    check("spatial: a clip with a discontinuity at the seam column reads RED", red["verdict"] == "RED", f"score {red['score']}")
    check("spatial: the same clip without one reads GREEN", green["verdict"] == "GREEN", f"score {green['score']}")
    check("spatial: the two scores are separated by the threshold", green["score"] < threshold <= red["score"],
          f"green {green['score']} < {threshold} <= red {red['score']}")

    # Spatial mutants
    wrong = judge(score(_synthetic(width, height, count, seam), width, height, [seam // 4]), threshold)
    check("spatial mutant: a seam column that is not the discontinuity reads GREEN", wrong["verdict"] == "GREEN", f"score {wrong['score']}")

    every_red = judge(score(_synthetic(width, height, count, None), width, height, [seam]), 0.1)
    check("spatial mutant: threshold 0.1 turns clean clip RED", every_red["verdict"] == "RED", f"score {every_red['score']}")

    # Temporal checks
    t_count = 20
    t_seam = 10
    t_red = judge(score_temporal(_synthetic_temporal(32, 32, t_count, t_seam), 32, 32, [t_seam]), threshold)
    t_green = judge(score_temporal(_synthetic_temporal(32, 32, t_count, None), 32, 32, [t_seam]), threshold)

    check("temporal: a clip with a frame step at seam frame reads RED", t_red["verdict"] == "RED", f"score {t_red['score']}")
    check("temporal: a smooth clip reads GREEN", t_green["verdict"] == "GREEN", f"score {t_green['score']}")
    check("temporal: scores separated by threshold", t_green["score"] < threshold <= t_red["score"],
          f"green {t_green['score']} < {threshold} <= red {t_red['score']}")

    # Temporal mutant: test red clip at a non-seam frame (e.g. frame 4)
    t_wrong = judge(score_temporal(_synthetic_temporal(32, 32, t_count, t_seam), 32, 32, [4]), threshold)
    check("temporal mutant: scoring non-seam frame on stepped clip reads GREEN", t_wrong["verdict"] == "GREEN", f"score {t_wrong['score']}")

    print(f"\n[VERDICT: {'GREEN' if ok else 'RED'}]")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--frames", help="raw RGB24 frame stream (the pipeline's frames.rgb24)")
    ap.add_argument("--video", help="a finished clip (mp4): read through ffmpeg rawvideo, the exporter's own reader")
    ap.add_argument("--width", type=int, help="frame width in pixels")
    ap.add_argument("--height", type=int, help="frame height in pixels")
    ap.add_argument("--count", type=int, default=1, help="frames in the stream (default 1)")
    ap.add_argument("--axis", default="width", choices=["width", "height", "frames"], help="tiling axis (width, height, or frames)")
    ap.add_argument("--seams", help="comma-separated seam columns/frames, or a/b fraction for spatial")
    ap.add_argument("--threshold", type=float, default=None, help=f"ratio threshold (default {calibrate()})")
    ap.add_argument("--scan", action="store_true", help="run whole-clip frame delta scan")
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

    if args.scan:
        scan_res = whole_clip_scan(frames)
        print(f"Whole-clip scan: {len(frames)} frames, max delta {scan_res['max_delta']} at frame {scan_res['max_frame']} -> {scan_res['max_frame']+1}, mean delta {scan_res['mean_delta']}")

    if not args.seams:
        if args.scan:
            return 0
        ap.error("--seams is required for seam scoring")

    threshold = args.threshold or calibrate()

    if args.axis == "frames":
        seam_frames = [int(x.strip()) for x in args.seams.split(",")]
        res = judge(score_temporal(frames, args.width, args.height, seam_frames), threshold)
        for row in res.get("seams", []):
            print(f"  seam at frame {row['frame']}: across={row['across']} (prev={row['across_prev']}, curr={row['across_curr']}), interior p99={row['interior_p99']}, ratio={row['ratio']}")
    else:
        if "/" in args.seams:
            a, b = (int(x) for x in args.seams.split("/"))
            seams = [args.width * a // b]
        else:
            seams = [int(x) for x in args.seams.split(",")]
        res = judge(score(frames, args.width, args.height, seams), threshold)
        for row in res.get("seams", []):
            print(f"  seam at column {row['column']}: across {row['across']}, interior p99 {row['interior_p99']}, ratio {row['ratio']}")

    print(f"[{res['verdict']}] axis={res.get('axis')} score {res['score']} against threshold {threshold}")
    return 0 if res["verdict"] == "GREEN" else 1


if __name__ == "__main__":
    sys.exit(main())

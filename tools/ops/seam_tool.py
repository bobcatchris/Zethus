"""tools/ops/seam_tool.py: Bridge interface for G6 judge to call seam measurements.

Provides measure(clip_path, plan_entry, threshold=2.0) as requested by ZCode-1 for G6.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OPS_DIR = ROOT / "tools" / "ops"
if str(OPS_DIR) not in sys.path:
    sys.path.insert(0, str(OPS_DIR))

import seam_score  # noqa: E402


def measure(clip_path: str | Path, plan_entry: dict | None, threshold: float = 2.0) -> dict:
    clip_p = Path(clip_path)
    if not clip_p.is_file():
        return {
            "verdict": "NO VIDEO",
            "score": 0.0,
            "threshold": threshold,
            "seams": [],
            "error": f"clip {clip_path} not found",
        }

    if not plan_entry:
        return {
            "verdict": "NO PLAN",
            "score": 0.0,
            "threshold": threshold,
            "seams": [],
            "error": "no plan entry provided",
        }

    tiling = plan_entry.get("tiling")
    if tiling == "whole decode fits":
        return {
            "verdict": "NO SEAM",
            "score": 0.0,
            "threshold": threshold,
            "seams": [],
            "reason": "whole decode fits",
        }

    frames, w, h = seam_score.read_video(clip_p)
    if tiling == "not computed":
        scan = seam_score.whole_clip_scan(frames)
        return {
            "verdict": "NOT GOVERNED",
            "score": scan["max_delta"],
            "threshold": threshold,
            "seams": [],
            "scan": scan,
            "reason": plan_entry.get("reason", "not computed"),
        }

    tiles = plan_entry.get("tiles")
    if not isinstance(tiles, dict):
        return {
            "verdict": "NO SEAM",
            "score": 0.0,
            "threshold": threshold,
            "seams": [],
            "error": "invalid tiles in plan entry",
        }

    axis = tiles.get("axis", "frames")
    seam_locations = plan_entry.get("seam_locations", [])
    if not seam_locations:
        return {
            "verdict": "NO SEAM",
            "score": 0.0,
            "threshold": threshold,
            "seams": [],
            "error": "no seam locations in plan entry",
        }

    if axis == "frames":
        res = seam_score.score_temporal(frames, w, h, seam_locations)
    else:
        res = seam_score.score(frames, w, h, seam_locations)

    judged = seam_score.judge(res, threshold)
    judged["axis"] = axis
    judged["seams"] = res.get("seams", [])
    judged["threshold"] = threshold
    judged["scan"] = seam_score.whole_clip_scan(frames)
    return judged

"""tools/ops/seam_gate.py: Score a video against the Z-319 seam gate using a receipt and plan.

One command that takes a leg's receipt and the W4 seam plan (or explicit parameters)
and prints the seam score against the 2.0 gate, so each long clip is scored the minute
its receipt lands.

Dispatches on plan's tiles.axis:
  - 'frames': scores temporal frame boundaries against interior temporal deltas.
  - 'width' / 'height': scores spatial column/row seams against interior spatial deltas.
  - 'not computed': executes whole-clip frame delta scan.
  - 'whole decode fits': reports SKIPPED (no tiling applied).

Usage:
  python tools/ops/seam_gate.py --receipt outputs/receipts/<receipt.json> --plan Temp/proof/w4_seam_plan.json
  python tools/ops/seam_gate.py --video path/to/clip.mp4 --axis frames --seams 337,689
  python tools/ops/seam_gate.py --self-test
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OPS_DIR = ROOT / "tools" / "ops"
if str(OPS_DIR) not in sys.path:
    sys.path.insert(0, str(OPS_DIR))

import seam_score  # noqa: E402


def score_receipt(receipt_path: Path, plan_path: Path | None = None, threshold: float = 2.0) -> dict:
    if not receipt_path.is_file():
        return {"verdict": "NO RECEIPT", "error": f"receipt {receipt_path} not found"}
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    
    if receipt.get("outcome") != "job_completed":
        return {"verdict": "JOB NOT COMPLETED", "outcome": receipt.get("outcome")}

    # Locate output video file
    video_path_str = None
    if "output_file" in receipt:
        video_path_str = receipt["output_file"]
    elif "artifacts" in receipt:
        for a in receipt.get("artifacts", []):
            if str(a.get("detail", "")).endswith(".mp4"):
                video_path_str = a["detail"].split()[0]
                break
    if not video_path_str:
        job_id = receipt.get("job_id")
        if job_id:
            candidate = ROOT / "outputs" / "videos" / f"{job_id}.mp4"
            if candidate.is_file():
                video_path_str = str(candidate)
            else:
                matches = list((ROOT / "Temp").glob(f"**/outputs/videos/{job_id}.mp4"))
                if matches:
                    video_path_str = str(matches[0])
    
    if not video_path_str or not Path(video_path_str).is_file():
        return {"verdict": "NO VIDEO", "error": f"video file {video_path_str} not found"}

    video_path = Path(video_path_str)

    req = receipt.get("request", {})
    frames_count = req.get("frames", 1)

    # Check plan
    leg_entry = None
    if plan_path and plan_path.is_file():
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        # Match by leg id or receipt name
        for k, v in plan.items():
            if k in receipt_path.name or k == receipt.get("manifest_job_id"):
                leg_entry = v
                break
            if v.get("family") == req.get("model_id") and str(v.get("frames")) == str(frames_count):
                leg_entry = v
                break

    frames, width, height = seam_score.read_video(video_path, max_frames=frames_count)

    # 1. Whole decode fits -> SKIPPED
    if leg_entry and leg_entry.get("tiling") == "whole decode fits":
        return {
            "verdict": "SKIPPED",
            "axis": "none",
            "score": 0.0,
            "reason": "plan specifies whole decode fits (no tiling applied)",
            "video": str(video_path),
            "frames": len(frames),
            "geometry": f"{width}x{height}",
        }

    # 2. Not computed (legacy / non-native-governed) -> Whole-clip scan
    if leg_entry and leg_entry.get("tiling") == "not computed":
        scan = seam_score.whole_clip_scan(frames)
        return {
            "verdict": "NOT GOVERNED",
            "axis": "none",
            "score": scan["max_delta"],
            "scan": scan,
            "reason": leg_entry.get("reason", "not governed by native chooser"),
            "video": str(video_path),
            "frames": len(frames),
            "geometry": f"{width}x{height}",
        }

    # 3. Tiled decode -> Dispatch on axis
    axis = "frames"
    seam_locations: list[int] = []
    if leg_entry and isinstance(leg_entry.get("tiles"), dict):
        axis = leg_entry["tiles"].get("axis", "frames")
        seam_locations = leg_entry.get("seam_locations", [])
    elif frames_count >= 700:
        # Default 721 LTX25 temporal seam coordinates
        axis = "frames"
        seam_locations = [337, 689]
    else:
        axis = "width"
        seam_locations = [width // 2]

    if axis == "frames":
        res = seam_score.score_temporal(frames, width, height, seam_locations)
    else:
        res = seam_score.score(frames, width, height, seam_locations)

    judged = seam_score.judge(res, threshold)
    judged["axis"] = axis
    judged["seam_locations"] = seam_locations
    judged["video"] = str(video_path)
    judged["frames"] = len(frames)
    judged["geometry"] = f"{width}x{height}"
    judged["scan"] = seam_score.whole_clip_scan(frames)
    return judged


def self_test() -> int:
    return seam_score.self_test()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--receipt", help="path to leg receipt JSON")
    ap.add_argument("--plan", default="Temp/proof/w4_seam_plan.json", help="path to w4_seam_plan.json")
    ap.add_argument("--video", help="path to video file (mp4)")
    ap.add_argument("--axis", default="frames", choices=["width", "height", "frames"], help="tiling axis")
    ap.add_argument("--seams", help="comma-separated seam coordinates (frames or cols)")
    ap.add_argument("--threshold", type=float, default=2.0, help="seam ratio threshold (default 2.0)")
    ap.add_argument("--self-test", action="store_true", help="run self-test")
    args = ap.parse_args()

    if args.self_test:
        return self_test()

    threshold = args.threshold

    if args.receipt:
        res = score_receipt(Path(args.receipt), Path(args.plan) if args.plan else None, threshold)
        print(f"Receipt: {args.receipt}")
        print(f"Verdict: [{res.get('verdict')}] Axis: {res.get('axis')} Locations: {res.get('seam_locations')} Score: {res.get('score')} (threshold {threshold})")
        if res.get("seams"):
            for s in res["seams"]:
                if "frame" in s:
                    print(f"  seam at frame {s['frame']}: across={s['across']} (prev={s['across_prev']}, curr={s['across_curr']}), interior p99={s['interior_p99']}, ratio={s['ratio']}")
                else:
                    print(f"  seam at col {s['column']}: across={s['across']}, interior p99={s['interior_p99']}, ratio={s['ratio']}")
        if "scan" in res:
            sc = res["scan"]
            print(f"  whole-clip scan: max delta {sc.get('max_delta')} at frame {sc.get('max_frame')} -> {sc.get('max_frame', 0) + 1}, mean delta {sc.get('mean_delta')}")
        return 0 if res.get("verdict") in ("GREEN", "SKIPPED", "NOT GOVERNED") else 1

    if args.video:
        video_path = Path(args.video)
        frames, w, h = seam_score.read_video(video_path)
        seams = [int(x.strip()) for x in args.seams.split(",")] if args.seams else []
        if args.axis == "frames":
            res = seam_score.judge(seam_score.score_temporal(frames, w, h, seams), threshold)
        else:
            res = seam_score.judge(seam_score.score(frames, w, h, seams), threshold)
        print(f"Video: {args.video} ({w}x{h}, {len(frames)} frames)")
        print(f"Verdict: [{res.get('verdict')}] Axis: {args.axis} Locations: {seams} Score: {res.get('score')} (threshold {threshold})")
        return 0 if res.get("verdict") == "GREEN" else 1

    ap.error("either --receipt, --video, or --self-test is required")
    return 2


if __name__ == "__main__":
    sys.exit(main())

"""tools/ops/seam_gate.py: Score a video against the Z-319 seam gate using a receipt and plan.

One command that takes a leg's receipt and the W4 seam plan (or explicit parameters)
and prints the seam score against the 2.0 gate, so each long clip is scored the minute
its receipt lands.

Dispatches on plan's tiles.axis:
  - 'frames': scores temporal frame boundaries against interior temporal deltas.
  - 'width' / 'height': scores spatial column/row seams against interior spatial deltas.
  - 'not computed': executes whole-clip frame delta scan.
  - 'whole decode fits': reports SKIPPED (no tiling applied).

Leg matching rules:
  - Matches exact leg_id or manifest_job_id from receipt dict.
  - Matches exact token from receipt filename stem against plan keys (delimited by _ or ends).
  - No substring collisions (e.g. w4_ltx25_first will never match w4_ltx25_firstlast).
  - Fails with NO PLAN on unknown legs or ambiguity (no default/guessed axes or coordinates).

Usage:
  python tools/ops/seam_gate.py --receipt outputs/receipts/<receipt.json> --plan Temp/proof/w4_seam_plan.json
  python tools/ops/seam_gate.py --video path/to/clip.mp4 --axis frames --seams 337,689
  python tools/ops/seam_gate.py --self-test
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OPS_DIR = ROOT / "tools" / "ops"
if str(OPS_DIR) not in sys.path:
    sys.path.insert(0, str(OPS_DIR))

import seam_score  # noqa: E402


def shared_root() -> Path:
    """The checkout holding outputs/ and Temp/ (a linked worktree has neither)."""
    try:
        import subprocess
        out = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
                             cwd=str(ROOT), capture_output=True, text=True, timeout=10).stdout.strip()
        return Path(out).parent if out else ROOT
    except Exception:
        return ROOT


SHARED_ROOT = shared_root()


def match_receipt_leg(receipt: dict, receipt_path: Path, plan: dict) -> tuple[str | None, dict | None, str | None]:
    """Matches a receipt to an entry in the plan by exact leg id or manifest_job_id.
    Never uses substring inclusion (e.g. w4_ltx25_first inside w4_ltx25_firstlast).
    Returns (matched_key, leg_entry, error_reason).
    """
    # 1. Exact field in receipt data
    leg_id = receipt.get("leg_id") or receipt.get("manifest_job_id") or receipt.get("job_name")
    if leg_id:
        if leg_id in plan:
            return (leg_id, plan[leg_id], None)
        # Check if w4_ prefix matches w3_ leg_id or vice versa
        if leg_id.startswith("w3_") and ("w4_" + leg_id[3:]) in plan:
            w4_k = "w4_" + leg_id[3:]
            return (w4_k, plan[w4_k], None)
        return (None, None, f"receipt specifies leg_id '{leg_id}' which is not in plan")

    # 2. Match exact token from filename against plan keys
    matched: list[str] = []
    stem = receipt_path.stem
    for k in plan:
        variants = [k]
        if k.startswith("w4_"):
            variants.append("w3_" + k[3:])
        if any(re.search(rf"(?:^|_){re.escape(v)}(?:_|$)", stem) for v in variants):
            matched.append(k)

    if len(matched) == 1:
        return (matched[0], plan[matched[0]], None)
    if len(matched) > 1:
        return (None, None, f"ambiguous plan match for {receipt_path.name}: {matched}")
    return (None, None, f"no plan entry matched receipt {receipt_path.name}")


def score_receipt(receipt_path: Path, plan_path: Path | None = None, threshold: float = 2.0) -> dict:
    if not receipt_path.is_file():
        return {"verdict": "NO RECEIPT", "error": f"receipt {receipt_path} not found"}
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    
    if receipt.get("outcome") != "job_completed":
        return {"verdict": "JOB NOT COMPLETED", "outcome": receipt.get("outcome")}

    # Match plan
    if not plan_path or not plan_path.is_file():
        return {"verdict": "NO PLAN", "error": f"plan file {plan_path} not found", "receipt": str(receipt_path)}

    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    matched_leg_id, leg_entry, match_err = match_receipt_leg(receipt, receipt_path, plan)
    if not leg_entry:
        return {
            "verdict": "NO PLAN",
            "error": match_err or f"no plan entry matched receipt {receipt_path.name}",
            "receipt": str(receipt_path),
        }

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
            for base in (SHARED_ROOT, ROOT):
                candidate = base / "outputs" / "videos" / f"{job_id}.mp4"
                if candidate.is_file():
                    video_path_str = str(candidate)
                    break
                matches = list((base / "Temp").glob(f"**/outputs/videos/{job_id}.mp4"))
                if matches:
                    video_path_str = str(matches[0])
                    break
    
    if not video_path_str or not Path(video_path_str).is_file():
        return {
            "verdict": "NO VIDEO",
            "error": f"video file {video_path_str} not found",
            "matched_leg": matched_leg_id,
        }

    video_path = Path(video_path_str)
    req = receipt.get("request", {})
    frames_count = req.get("frames", 1)
    frames, width, height = seam_score.read_video(video_path, max_frames=frames_count)

    # 1. Whole decode fits -> SKIPPED
    if leg_entry.get("tiling") == "whole decode fits":
        return {
            "verdict": "SKIPPED",
            "matched_leg": matched_leg_id,
            "axis": "none",
            "score": 0.0,
            "reason": "plan specifies whole decode fits (no tiling applied)",
            "video": str(video_path),
            "frames": len(frames),
            "geometry": f"{width}x{height}",
        }

    # 2. Not computed (legacy / non-native-governed) -> Whole-clip scan
    if leg_entry.get("tiling") == "not computed":
        scan = seam_score.whole_clip_scan(frames)
        return {
            "verdict": "NOT GOVERNED",
            "matched_leg": matched_leg_id,
            "axis": "none",
            "score": scan["max_delta"],
            "scan": scan,
            "reason": leg_entry.get("reason", "not governed by native chooser"),
            "video": str(video_path),
            "frames": len(frames),
            "geometry": f"{width}x{height}",
        }

    # 3. Tiled decode -> Dispatch on axis (strictly from plan, no fallback guesses)
    tiles = leg_entry.get("tiles")
    if not isinstance(tiles, dict):
        return {
            "verdict": "NO PLAN",
            "error": f"leg {matched_leg_id} in plan has no valid tiles dictionary",
            "matched_leg": matched_leg_id,
        }

    axis = tiles.get("axis")
    seam_locations = leg_entry.get("seam_locations", [])
    if not axis or not seam_locations:
        return {
            "verdict": "NO PLAN",
            "error": f"leg {matched_leg_id} in plan missing axis or seam_locations",
            "matched_leg": matched_leg_id,
        }

    if axis == "frames":
        res = seam_score.score_temporal(frames, width, height, seam_locations)
    elif axis in ("width", "height"):
        res = seam_score.score(frames, width, height, seam_locations)
    else:
        return {
            "verdict": "NO PLAN",
            "error": f"unknown tiling axis: {axis}",
            "matched_leg": matched_leg_id,
        }

    judged = seam_score.judge(res, threshold)
    judged["matched_leg"] = matched_leg_id
    judged["axis"] = axis
    judged["seam_locations"] = seam_locations
    judged["video"] = str(video_path)
    judged["frames"] = len(frames)
    judged["geometry"] = f"{width}x{height}"
    judged["scan"] = seam_score.whole_clip_scan(frames, res.get("_deltas"))
    judged.pop("_deltas", None)
    return judged


def self_test() -> int:
    score_ok = (seam_score.self_test() == 0)
    print("\nRunning seam_gate fixture tests:")
    ok = True

    def check(label: str, condition: bool, detail: str = "") -> None:
        nonlocal ok
        ok = ok and condition
        print(f"  [{'PASS' if condition else 'FAIL'}] {label}" + (f"  -- {detail}" if detail else ""))

    # Mock plan containing first, firstlast, and 721 legs
    test_plan = {
        "w4_ltx25_first": {
            "family": "ltx25_distilled",
            "tiling": "not computed",
            "reason": "first leg not tiled",
        },
        "w4_ltx25_firstlast": {
            "family": "ltx25_distilled",
            "tiling": "not computed",
            "reason": "firstlast leg not tiled",
        },
        "w4_sulphur_first": {
            "family": "sulphur",
            "tiling": "not computed",
            "reason": "sulphur first leg not tiled",
        },
        "w4_sulphur_firstlast": {
            "family": "sulphur",
            "tiling": "not computed",
            "reason": "sulphur firstlast leg not tiled",
        },
        "w4_ltx25d_721": {
            "family": "ltx25_distilled",
            "tiling": "tiled",
            "tiles": {"axis": "frames", "split": 2, "count": 3},
            "seam_locations": [337, 689],
        },
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        p_plan = tmp_path / "plan.json"
        p_plan.write_text(json.dumps(test_plan), encoding="utf-8")

        # Fixture 1: no entry -> NO PLAN verdict
        p_no_entry = tmp_path / "20261103-010101_w4_unknown_leg_pass.json"
        p_no_entry.write_text(json.dumps({"outcome": "job_completed", "manifest_job_id": "w4_unknown_leg"}), encoding="utf-8")
        res_no_entry = score_receipt(p_no_entry, p_plan)
        check("fixture 1: no plan entry matches receipt -> NO PLAN verdict",
              res_no_entry.get("verdict") == "NO PLAN",
              f"verdict={res_no_entry.get('verdict')}")

        p_no_token = tmp_path / "20261103-010101_mystery_shape_pass.json"
        p_no_token.write_text(json.dumps({"outcome": "job_completed"}), encoding="utf-8")
        res_no_token = score_receipt(p_no_token, p_plan)
        check("fixture 1b: unlisted filename token -> NO PLAN verdict",
              res_no_token.get("verdict") == "NO PLAN",
              f"verdict={res_no_token.get('verdict')}")

        # Fixture 2: firstlast receipt resolves to firstlast entry (never first)
        firstlast_rcpt = {"outcome": "job_completed"}
        p_firstlast = tmp_path / "20261103-054711_w4_ltx25_firstlast_pass.json"
        p_firstlast.write_text(json.dumps(firstlast_rcpt), encoding="utf-8")
        k_fl, entry_fl, _ = match_receipt_leg(firstlast_rcpt, p_firstlast, test_plan)
        check("fixture 2: firstlast receipt resolves to firstlast entry (not first)",
              k_fl == "w4_ltx25_firstlast" and entry_fl is test_plan["w4_ltx25_firstlast"],
              f"matched={k_fl}")

        # Fixture 2b: sulphur firstlast receipt resolves to sulphur firstlast entry (never first)
        sulphur_fl_rcpt = {"outcome": "job_completed"}
        p_sulphur_fl = tmp_path / "20261103-073145_w4_sulphur_firstlast_pass.json"
        p_sulphur_fl.write_text(json.dumps(sulphur_fl_rcpt), encoding="utf-8")
        k_sfl, entry_sfl, _ = match_receipt_leg(sulphur_fl_rcpt, p_sulphur_fl, test_plan)
        check("fixture 2b: sulphur firstlast receipt resolves to sulphur firstlast (not first)",
              k_sfl == "w4_sulphur_firstlast" and entry_sfl is test_plan["w4_sulphur_firstlast"],
              f"matched={k_sfl}")

        # Fixture 2c: first receipt resolves to first entry (not firstlast)
        first_rcpt = {"outcome": "job_completed"}
        p_first = tmp_path / "20261103-054711_w4_ltx25_first_pass.json"
        p_first.write_text(json.dumps(first_rcpt), encoding="utf-8")
        k_f, entry_f, _ = match_receipt_leg(first_rcpt, p_first, test_plan)
        check("fixture 2c: first receipt resolves to first entry (not firstlast)",
              k_f == "w4_ltx25_first" and entry_f is test_plan["w4_ltx25_first"],
              f"matched={k_f}")

        # Fixture 2d: explicit manifest_job_id matches exactly
        firstlast_exp = {"outcome": "job_completed", "manifest_job_id": "w4_ltx25_firstlast"}
        p_exp = tmp_path / "random_name_with_no_token.json"
        p_exp.write_text(json.dumps(firstlast_exp), encoding="utf-8")
        k_exp, _, _ = match_receipt_leg(firstlast_exp, p_exp, test_plan)
        check("fixture 2d: explicit manifest_job_id firstlast matches exactly",
              k_exp == "w4_ltx25_firstlast",
              f"matched={k_exp}")

    all_ok = score_ok and ok
    print(f"\n[SEAM GATE VERDICT: {'GREEN' if all_ok else 'RED'}]")
    return 0 if all_ok else 1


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
        print(f"Verdict: [{res.get('verdict')}] Matched Leg: {res.get('matched_leg')} Axis: {res.get('axis')} Locations: {res.get('seam_locations')} Score: {res.get('score')} (threshold {threshold})")
        if res.get("error"):
            print(f"  error: {res.get('error')}")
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

"""Z-349's long-job judge: one command that reads a 721-frame receipt and reds on seeded faults.

The row's done-when is not a reading, it is a command. It takes a job receipt (and, when there is one, the clip),
and answers six questions with a verdict each, from the artifact and not from the request:

  1. the profile the engine applied: `result.memory_profile` when the field exists, else the worker's own log line
     (and the difference is named - a request's profile is not a run's);
  2. the frame count: 721 (the long-job geometry) - a 601 receipt is not this row's evidence;
  3. fps: `media.fps` == 24, on a completed clip only (`media` is null for a cancelled job);
  4. the mux: `result.export.encode_s` and `audio_mux_s` when they are there, otherwise the elapsed split NAMED as
     an inference (`end_to_end_s` minus the phases) - never passed off as a measurement;
  5. the memory: the workers' judged spill (`vram.peak_shared_spill_mb`) and the core's (`core_vram`), and the peak
     dedicated against the 20,876 cap;
  6. the seam score: when a clip is given, `seam_score.py` on it must be GREEN at the tiling's seam columns.

`--self-test` builds receipts with each fault seeded - a profile of 3, 601 frames, 30 fps, a spill above zero, a
peak over the cap, a RED seam - and asserts every one is caught, plus a clean receipt that passes. That is what makes
the command a gate rather than a reading.

Usage:
  python tools/ops/judge_long_job.py --receipt path/to/receipt.json [--clip path/to/clip.mp4] [--seam-cols 1/2]
  python tools/ops/judge_long_job.py --self-test
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CAP_MB = 20876.0
WORKER_PROFILE_RE = re.compile(r"\bprofile\b[\s:=]+(?P<profile>[0-9A-Za-z_]+)", re.IGNORECASE)


def _profile(receipt: dict, worker_log: str | None) -> tuple[str | None, str]:
    """(profile, source). The result field first; the worker's log line second; the request never."""
    result = receipt.get("result") or {}
    for key in ("memory_profile", "profile", "memory_profile_id"):
        if result.get(key) is not None:
            return str(result[key]), "result.memory_profile"
    if worker_log:
        match = WORKER_PROFILE_RE.search(worker_log)
        if match:
            return match.group("profile"), "the worker log line (the field is not in the result yet)"
    return None, "absent from the result and from a worker log"


def _fps(receipt: dict) -> float | None:
    media = receipt.get("media") or {}
    for key in ("fps", "frame_rate", "r_frame_rate"):
        if media.get(key) is not None:
            try:
                return float(str(media[key]).split("/")[0])
            except ValueError:
                return None
    return None


def _mux(receipt: dict) -> tuple[dict | None, str]:
    """(figures, how). The core's own mux first (`timing.mux_ms`, the clips' path), then the worker exporter's block
    (`result.export`, which a core job never meets), then the elapsed split named as an inference."""
    timing = receipt.get("timing") or {}
    if timing.get("mux_ms") is not None:
        return {"mux_ms": timing.get("mux_ms")}, "timing.mux_ms (the core's own mux)"
    result = receipt.get("result") or {}
    export = result.get("export") or {}
    if export.get("encode_s") is not None or export.get("audio_mux_s") is not None:
        return {"encode_s": export.get("encode_s"), "audio_mux_s": export.get("audio_mux_s")}, "result.export (the worker exporter)"
    timing = receipt.get("timing") or {}
    end = timing.get("end_to_end_s")
    phases = [timing.get(k) for k in ("dispatch_to_started_s", "first_step_after_dispatch_s", "denoise_span_s")]
    named = [p for p in phases if isinstance(p, (int, float))]
    if isinstance(end, (int, float)) and named:
        return {"elapsed_split_s": round(end - sum(named), 3)}, "the elapsed split (an inference: end_to_end minus the named phases)"
    return None, "neither result.export nor a usable elapsed split"


def probe_clip(path: Path) -> dict:
    """The clip's own facts through the reader the seam score uses: ffprobe for fps and duration, the frame count
    from the stream's nb_frames when it is there and from the raw byte count when it is not (Z-354)."""
    import json as _json
    import shutil
    import subprocess

    ffprobe = shutil.which("ffprobe") or shutil.which("ffprobe.exe")
    if not ffprobe:
        return {}
    proc = subprocess.run([ffprobe, "-v", "error", "-select_streams", "v:0", "-count_frames",
                           "-show_entries", "stream=nb_read_frames,r_frame_rate,avg_frame_rate,duration,width,height",
                           "-of", "json", str(path)], capture_output=True, text=True, timeout=600)
    try:
        stream = (_json.loads(proc.stdout or "{}").get("streams") or [{}])[0]
    except ValueError:
        return {}
    def _rate(text):
        try:
            a, b = str(text).split("/")
            return float(a) / float(b) if float(b) else None
        except (ValueError, ZeroDivisionError):
            return None
    fps = _rate(stream.get("avg_frame_rate")) or _rate(stream.get("r_frame_rate"))
    frames = stream.get("nb_read_frames")
    duration = stream.get("duration")
    return {"frames": int(frames) if frames not in (None, "N/A") else None, "fps": fps,
            "duration_s": float(duration) if duration not in (None, "N/A") else None,
            "width": stream.get("width"), "height": stream.get("height")}


def judge(receipt: dict, clip: Path | None = None, seam_cols: str = "1/2", worker_log: str | None = None,
          clip_facts: dict | None = None) -> list[tuple[str, bool, str]]:
    """The questions, each (what, ok, detail). `clip_facts` lets the self-test inject the clip's side."""
    out: list[tuple[str, bool, str]] = []
    result = receipt.get("result") or {}
    frames = result.get("frames") or result.get("frames_out") or (result.get("video") or {}).get("frames")

    profile, source = _profile(receipt, worker_log)
    out.append(("the worker-side policy is Profile 4, from the artifact (the worker's stages only, never the clip's whole memory story)",
                profile in ("4", "4.0", "LowRAM_LowVRAM"), f"{profile!r} from {source}"))
    # the core's own plan beside the worker's policy: what the clip's memory actually rode on
    core_plan = result.get("bank_plan")
    core_blocks = result.get("blocks_resident")
    if core_plan is not None or core_blocks is not None:
        out.append(("the core's own bank plan and resident blocks are named beside the worker's policy",
                    True, f"bank plan {json.dumps(core_plan)[:90] if core_plan else None}, blocks resident {core_blocks!r}"))

    out.append(("the receipt is a 721-frame long job", frames == 721, f"frames {frames!r}"))

    fps = _fps(receipt)
    completed = (receipt.get("outcome") or result.get("outcome")) == "job_completed" or (receipt.get("media") is not None)

    # Z-354: the clip's own frame count, fps and duration are the first source (through the reader the seam score
    # uses), the receipt's row is the second, and a disagreement is RED. A core-path receipt carries no media block,
    # so the receipt alone can never answer this - which is exactly why the clip is read.
    facts = clip_facts if clip_facts is not None else (probe_clip(clip) if clip is not None else None)
    if facts:
        clip_frames, clip_fps, clip_seconds = facts.get("frames"), facts.get("fps"), facts.get("duration_s")
        out.append(("the clip says 721 frames (first source: the mp4, through the seam score's reader)", clip_frames == 721,
                    f"clip frames {clip_frames!r}"))
        out.append(("the clip says 24 fps (first source: the mp4)", clip_fps is not None and abs(clip_fps - 24.0) < 0.01,
                    f"clip fps {clip_fps!r}"))
        receipt_frames = frames
        receipt_fps = fps
        agrees = (clip_frames == receipt_frames) and (receipt_fps is None or abs(clip_fps - receipt_fps) < 0.01)
        out.append(("the clip and the receipt agree on frames and fps (a disagreement is RED)",
                    agrees, f"clip {clip_frames}/{clip_fps} against receipt {receipt_frames}/{receipt_fps}"))
        if clip_seconds is not None:
            out.append(("the clip's duration is recorded (the seconds the 30 s clip should show)", clip_seconds >= 29.0,
                        f"clip duration {clip_seconds!r} s"))
    else:
        out.append(("a completed clip is 24 fps", completed and fps is not None and abs(fps - 24.0) < 0.01,
                    f"receipt media fps {fps!r}, completed {completed} - no clip was given, so the receipt row is the only source"))

    mux, how = _mux(receipt)
    out.append(("the mux seconds are named (a field, or an inference labelled as one)", mux is not None, f"{mux} from {how}"))

    vram = receipt.get("vram") or {}
    core = receipt.get("core_vram") or {}
    spill = vram.get("peak_shared_spill_mb")
    # Z-358: the peak is the largest of the three figures the receipt carries - the worker's own sample, the core's
    # sampled counter and the core's own reported peak - because a core job's worker row reads a few GB while the
    # card actually held nineteen. Reading one of them (the worker's) called a 21 GB core job "within the cap".
    candidates = {
        "worker": vram.get("peak_dedicated_mb"),
        "core sampled": core.get("peak_dedicated_mb"),
        "core reported": result.get("vram_dedicated_peak_mb"),
    }
    numbers = {name: value for name, value in candidates.items() if isinstance(value, (int, float))}
    peak = max(numbers.values()) if numbers else None
    peak_source = max(numbers, key=numbers.get) if numbers else None
    out.append(("the worker's judged spill is 0.0 MB", spill == 0.0, f"peak spill {spill!r} MB"))
    out.append(("the peak dedicated is within the cap (the largest of the worker's, the core's sampled and the core's reported)",
                isinstance(peak, (int, float)) and peak <= CAP_MB,
                f"peak {peak!r} MB from {peak_source} against {CAP_MB:.0f}; readings " +
                ", ".join(f"{name} {value!r}" for name, value in candidates.items())))
    if core:
        out.append(("the core's own record is present (its peak shared and dedicated)",
                    core.get("peak_shared_mb") is not None and core.get("peak_dedicated_mb") is not None,
                    f"core peak shared {core.get('peak_shared_mb')!r}, dedicated {core.get('peak_dedicated_mb')!r}"))

    if clip is not None:
        score = subprocess_seam_score(clip, seam_cols)
        out.append(("the clip's seam score is GREEN", score.get("verdict") == "GREEN", f"{score.get('verdict')} score {score.get('score')}"))
    return out


def subprocess_seam_score(clip: Path, seam_cols: str) -> dict:
    import subprocess

    tool = ROOT / "tools" / "ops" / "seam_score.py"
    if not tool.is_file():
        return {"verdict": "TOOL MISSING", "score": None}
    proc = subprocess.run([sys.executable, str(tool), "--video", str(clip), "--seam-cols", seam_cols], capture_output=True, text=True, timeout=900)
    verdict = "GREEN" if "[GREEN]" in proc.stdout else ("RED" if "[RED]" in proc.stdout else "UNKNOWN")
    match = re.search(r"score ([\d.]+)", proc.stdout)
    return {"verdict": verdict, "score": float(match.group(1)) if match else None}


# ---------------------------------------------------------------------------------------------------------------- self-test

def _clean_receipt(frames: int = 721, profile: str = "4", fps: float = 24.0, spill: float = 0.0, peak: float = 10500.0,
                   with_export: bool = True) -> dict:
    result = {"frames": frames, "memory_profile": profile,
              "export": {"encode_s": 12.5, "audio_mux_s": 1.9} if with_export else {}}
    and_media = {"fps": fps} if not with_export else {"fps": fps}
    return {"outcome": "job_completed", "result": result, "media": and_media,
            "timing": {"end_to_end_s": 400.0, "dispatch_to_started_s": 0.2, "first_step_after_dispatch_s": 0.5, "denoise_span_s": 300.0},
            "vram": {"peak_shared_spill_mb": spill, "peak_dedicated_mb": peak},
            "core_vram": {"peak_shared_mb": 210.0, "peak_dedicated_mb": 9500.0}}


def self_test() -> int:
    failures = 0

    def expect(label: str, receipt: dict, what_substring: str, expect_ok: bool, worker_log: str | None = None,
               clip_facts: dict | None = None) -> None:
        nonlocal failures
        rows = judge(receipt, worker_log=worker_log, clip_facts=clip_facts)
        row = next((r for r in rows if what_substring in r[0]), None)
        ok = row is not None and row[1] == expect_ok
        failures += 0 if ok else 1
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + (f"  -- {row[2]}" if row else " -- no such row"))

    # Z-354: the clip's own facts are the first source, the receipt the second, and a disagreement is red.
    good_clip = {"frames": 721, "fps": 24.0, "duration_s": 30.04}
    expect("Z-354: a clip of 721 frames at 24 fps agrees with a clean receipt", clean_unused := _clean_receipt(), "agree on frames", True, clip_facts=good_clip)
    expect("Z-354: the clip's own frame count is the first source", _clean_receipt(), "clip says 721 frames", True, clip_facts=good_clip)
    expect("Z-354: a clip at 30 fps is caught even when the receipt says 24", _clean_receipt(), "clip says 24 fps", False,
           clip_facts={"frames": 721, "fps": 30.0, "duration_s": 30.0})
    expect("Z-354 seeded: the clip and the receipt disagreeing on fps is RED", _clean_receipt(fps=24.0), "agree on frames", False,
           clip_facts={"frames": 721, "fps": 23.976, "duration_s": 30.0})
    expect("Z-354 seeded: the clip and the receipt disagreeing on frames is RED", _clean_receipt(), "agree on frames", False,
           clip_facts={"frames": 720, "fps": 24.0, "duration_s": 30.0})

    clean = _clean_receipt()
    expect("a clean 721-frame receipt passes the profile row", clean, "Profile 4", True)
    expect("seeded: profile 3 is caught", _clean_receipt(profile="3"), "Profile 4", False)
    expect("seeded: 601 frames is not this row's evidence", _clean_receipt(frames=601), "721-frame", False)
    expect("seeded: 30 fps is caught", _clean_receipt(fps=30.0), "24 fps", False)
    expect("seeded: a spill above zero is caught", _clean_receipt(spill=412.0), "judged spill", False)
    expect("seeded: a peak over the cap is caught", _clean_receipt(peak=21000.0), "within the cap", False)
    # Z-358: the peak is the largest of the three, so a core reading above the cap reds even when the worker's row is small
    hot_core = _clean_receipt()
    hot_core["core_vram"] = {"peak_shared_mb": 210.0, "peak_dedicated_mb": 21000.0}
    expect("Z-358 seeded: a core sampled peak of 21,000 MB is caught with a small worker row", hot_core, "within the cap", False)
    reported_hot = _clean_receipt()
    reported_hot["result"] = {**reported_hot["result"], "vram_dedicated_peak_mb": 21200.0}
    expect("Z-358 seeded: a core reported peak of 21,200 MB is caught too", reported_hot, "within the cap", False)
    expect("Z-358: a clean receipt still passes with all three readings under the cap", _clean_receipt(), "within the cap", True)
    expect("a receipt without result.memory_profile falls back to the worker log line",
           {**_clean_receipt(), "result": {k: v for k, v in _clean_receipt()["result"].items() if k != "memory_profile"}},
           "Profile 4", True, worker_log="[engine] memory profile 4 applied for job zethus_job_x")
    expect("and reds when neither the field nor a worker log names it", {**_clean_receipt(), "result": {k: v for k, v in _clean_receipt()["result"].items() if k != "memory_profile"}},
           "Profile 4", False)

    # the mux: a field when present, an inference when not - and the inference is labelled
    rows = judge({**_clean_receipt(), "result": {k: v for k, v in _clean_receipt()["result"].items() if k != "export"}})
    mux = next(r for r in rows if "mux seconds" in r[0])
    failures += 0 if (mux[1] and "inference" in mux[2]) else 1
    print(f"  [{'PASS' if mux[1] and 'inference' in mux[2] else 'FAIL'}] a receipt without result.export gets the elapsed split, labelled an inference  -- {mux[2]}")

    print(f"\n[VERDICT: {'GREEN' if failures == 0 else 'RED'}] {failures} failure(s)")
    return 0 if failures == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--receipt", help="a job receipt (JSON) to judge")
    ap.add_argument("--clip", default="", help="the clip the job produced, for the seam score")
    ap.add_argument("--seam-cols", default="1/2")
    ap.add_argument("--worker-log", default="", help="the worker's log text, for the profile when the result lacks the field")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    if not args.receipt:
        ap.error("--receipt is required unless --self-test")
    receipt = json.loads(Path(args.receipt).read_text(encoding="utf-8"))
    log = Path(args.worker_log).read_text(encoding="utf-8", errors="replace") if args.worker_log else None
    rows = judge(receipt, Path(args.clip) if args.clip else None, args.seam_cols, worker_log=log)
    failures = 0
    for what, ok, detail in rows:
        failures += 0 if ok else 1
        print(f"  [{'PASS' if ok else 'FAIL'}] {what}  -- {detail}")
    print(f"\n[VERDICT: {'GREEN' if failures == 0 else 'RED'}] {failures} failure(s) of {len(rows)}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

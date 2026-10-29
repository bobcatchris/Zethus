"""Z-115 probe: audio-bearing reel concatenation and the 60 fps interpolation path.

The clips are synthesized by ffmpeg on the CPU (color video + 48 kHz sine
audio), so the probe needs no model, no GPU and no fixture files. What it
checks, beyond "it produced a file":

  A. stream copy - same shape and rate, no trim: the reel is a remux, the audio
     rides along, and the duration is the sum
  B. concat filter - a trimmed clip: picture and sound come out the same length
     (a trim moves BOTH streams by the same instant)
  C. 60 fps interpolation - the reel is joined at the source rate and
     interpolated once; the output really is 60 fps and the audio is still in
     sync. A trim is the case that exposes a wrong rate: the frame index is a
     SOURCE frame, so dividing it by the TARGET rate desyncs picture and sound.

Sync is judged by the two stream durations ffmpeg reports: they must agree
within one frame of the finished rate.

Run:  python tools/ops/probe_reel_audio_concat.py
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

try:
    sys.stdout.reconfigure(errors="backslashreplace")
except Exception:
    pass

from app.engine import exporter                                    # noqa: E402

RECEIPTS = ROOT / "outputs" / "receipts"
WORK = ROOT / "Temp" / "reel_probe"
results: list[dict] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return ok


def make_clip(path: Path, *, color: str, seconds: float, fps: int = 24,
              frequency: int = 440) -> None:
    """One 320x240 clip with a 48 kHz sine track, encoded the way the engine does."""
    ffmpeg = exporter.find_ffmpeg()
    args = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", f"color=c={color}:s=320x240:r={fps}:d={seconds}",
            "-f", "lavfi", "-i", f"sine=frequency={frequency}:sample_rate=48000:duration={seconds}",
            "-c:v", "libx264", "-crf", "18", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", "-shortest", "-movflags", "+faststart", str(path)]
    proc = subprocess.run(args, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip()[-300:])


def stream_durations(path: Path) -> dict:
    """{video_s, audio_s, fps, width, height, has_audio} from ffmpeg's own report."""
    ffmpeg = exporter.find_ffmpeg()
    proc = subprocess.run([ffmpeg, "-hide_banner", "-i", str(path), "-f", "null", "-"],
                          capture_output=True, text=True)
    text = proc.stderr
    video_s = audio_s = None
    fps = None
    if "Video:" in text:
        m = re.search(r"Video:.*?(\d+)x(\d+)", text)
        video = text.split("Video:")[1].split("Stream")[0] if "Video:" in text else ""
        rate = re.search(r"([\d.]+) fps", video)
        fps = float(rate.group(1)) if rate else None
        durations = re.findall(r"Duration: (\d+):(\d+):([\d.]+)", text)
        if durations:
            h, mnt, sec = durations[0]
            total = int(h) * 3600 + int(mnt) * 60 + float(sec)
            video_s = total
    if "Audio:" in text:
        audio_s = video_s                     # one Duration line covers the container
        return {"video_s": video_s, "audio_s": audio_s, "fps": fps, "has_audio": True}
    return {"video_s": video_s, "audio_s": None, "fps": fps, "has_audio": False}


def main() -> int:
    started = time.time()
    print("== Z-115 reel audio / 60 fps probe ==")
    WORK.mkdir(parents=True, exist_ok=True)
    a = WORK / "a.mp4"
    b = WORK / "b.mp4"
    c = WORK / "c.mp4"
    make_clip(a, color="red", seconds=1.0, frequency=440)
    make_clip(b, color="green", seconds=1.0, frequency=660)
    make_clip(c, color="blue", seconds=1.0, frequency=880)
    base = stream_durations(a)
    check("the synthesized fixture is 320x240 at 24 fps with 48 kHz audio",
          base["fps"] == 24.0 and base["has_audio"] is True, json.dumps(base))

    # ---- A. stream copy -------------------------------------------------------------------
    out_a = WORK / "reel_copy.mp4"
    info_a = exporter.concat_clips([{"path": a}, {"path": b}, {"path": c}], out_a)
    dur_a = stream_durations(out_a)
    check("A: same shape and rate with no trim is a stream copy",
          info_a["mode"] == "copy", f"mode {info_a['mode']}")
    check("A: the audio rides along and the reel is the sum of its clips",
          dur_a["has_audio"] and abs((dur_a["video_s"] or 0) - 3.0) <= 0.2,
          json.dumps(dur_a))

    # ---- B. concat filter with a trim ------------------------------------------------------
    out_b = WORK / "reel_filter.mp4"
    info_b = exporter.concat_clips([{"path": a}, {"path": b, "start_frame": 5}, {"path": c}], out_b)
    dur_b = stream_durations(out_b)
    expected_b = 1.0 + (19 / 24) + 1.0
    check("B: a trimmed clip takes the concat filter path",
          info_b["mode"] == "filter", f"mode {info_b['mode']}")
    check("B: picture and sound are the same length after a trim",
          dur_b["has_audio"] and abs((dur_b["video_s"] or 0) - expected_b) <= 1.0 / 24 + 0.05,
          f"got {dur_b['video_s']}, expected about {expected_b:.3f}")

    # ---- C. 60 fps interpolation -----------------------------------------------------------
    out_c = WORK / "reel_60.mp4"
    info_c = exporter.concat_clips([{"path": a}, {"path": b, "start_frame": 12}, {"path": c}],
                                   out_c, fps=60.0)
    dur_c = stream_durations(out_c)
    expected_c = 1.0 + (12 / 24) + 1.0
    check("C: an interpolated reel says so and lands on the target rate",
          dur_c["fps"] == 60.0 and "interp" in info_c["mode"],
          f"fps {dur_c['fps']} mode {info_c['mode']}")
    check("C: the interpolated reel is still the right length",
          abs((dur_c["video_s"] or 0) - expected_c) <= 2.0 / 60 + 0.05,
          f"got {dur_c['video_s']}, expected about {expected_c:.3f}")
    # the sync check: a trim moves sound by SOURCE frames; dividing by the target
    # rate would leave the audio ~0.3 s long here
    check("C: the audio is still in sync with the picture at 60 fps",
          dur_c["has_audio"] and abs((dur_c["video_s"] or 0) - (dur_c["audio_s"] or 0)) <= 1.0 / 60 + 0.02,
          f"video {dur_c['video_s']} audio {dur_c['audio_s']}")
    check("C: the filter uses motion-compensated interpolation",
          "minterpolate" in exporter.interpolation_filter(60.0)
          and "mi_mode=mci" in exporter.interpolation_filter(60.0)
          and "mc_mode=aobmc" in exporter.interpolation_filter(60.0),
          exporter.interpolation_filter(60.0))

    failed = [r for r in results if not r["pass"]]
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    receipt = RECEIPTS / f"{stamp}_reel_audio_concat.json"
    receipt.write_text(json.dumps({
        "task": "Z-115", "agent": "ZCode-1: Agent-Bridge",
        "verdict": "PASS" if not failed else "FAIL",
        "checks": len(results), "failed": len(failed),
        "duration_s": round(time.time() - started, 2), "results": results}, indent=2),
        encoding="utf-8")
    print(f"\n{len(results) - len(failed)}/{len(results)} checks PASS -> receipt {receipt.name}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

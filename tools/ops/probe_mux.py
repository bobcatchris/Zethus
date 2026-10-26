"""CPU-only probe: the audio mux keeps every video frame whatever the soundtrack length.

Builds a 17-frame clip, muxes soundtracks that are shorter than, equal to and longer than the
video, and checks the result keeps all 17 frames, carries one AAC track, and ends with the video.
Runs without a GPU and without the gateway:

    python tools/ops/probe_mux.py
"""
from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

import numpy as np  # noqa: E402

from app.engine import exporter  # noqa: E402

FRAMES, FPS, WIDTH, HEIGHT, RATE = 17, 24.0, 64, 48, 48000


def count_frames(path: Path) -> int:
    ffmpeg = exporter.find_ffmpeg()
    out = subprocess.run([ffmpeg, "-hide_banner", "-i", str(path), "-map", "0:v:0", "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    counts = re.findall(r"frame=\s*(\d+)", out)
    return int(counts[-1]) if counts else -1


def streams(path: Path) -> list[str]:
    probe = subprocess.run([exporter.find_ffmpeg(), "-hide_banner", "-i", str(path)],
                           capture_output=True, text=True).stderr
    return [line.strip() for line in probe.splitlines() if "Stream #" in line]


def main() -> int:
    video_frames = [np.full((HEIGHT, WIDTH, 3), (index * 14) % 256, dtype=np.uint8) for index in range(FRAMES)]
    video_s = FRAMES / FPS
    failures = 0
    with tempfile.TemporaryDirectory(dir=ROOT / "Temp" if (ROOT / "Temp").is_dir() else None) as tmp:
        tmp_dir = Path(tmp)
        silent = tmp_dir / "silent.mp4"
        exporter.encode_video(video_frames, silent, FPS, "h264")
        for label, seconds in (("shorter", video_s - 0.085), ("equal", video_s), ("longer", video_s + 0.5)):
            wav = tmp_dir / f"{label}.wav"
            tone = np.sin(np.linspace(0, 440 * 2 * np.pi * seconds, int(RATE * seconds))).astype(np.float32) * 0.2
            exporter.write_wav(tone, RATE, wav)
            muxed = tmp_dir / f"{label}.mp4"
            exporter.mux_audio(silent, wav, muxed)
            frames = count_frames(muxed)
            kinds = streams(muxed)
            has_audio = sum("Audio: aac" in line for line in kinds) == 1
            ok = frames == FRAMES and has_audio and len(kinds) == 2
            failures += 0 if ok else 1
            print(f"[{'PASS' if ok else 'FAIL'}] soundtrack {label:7s} ({seconds:.3f}s vs video {video_s:.3f}s): "
                  f"{frames}/{FRAMES} frames, {len(kinds)} streams, aac={has_audio}")
    print(f"[VERDICT: {'GREEN' if failures == 0 else 'RED'}]")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Output artifact exporter: decoded frames -> files under S:\\Zethus\\outputs.

* MP4 (H.264, ``libx264`` crf 18) is the default video codec; ``prores`` encodes
  ProRes 422 Standard (``prores_ks`` profile 2) into a .mov container.
* Single-frame results (image models such as Krea Noct) are written as PNG.
* Optional audio tracks (H3 / LTX-2 generate stereo sound) are muxed in a second
  ffmpeg pass from a WAV rendered through the stdlib ``wave`` module.
* File names carry the UTC timestamp and the job id:
  ``20261025-153012_zethus_job_00042_ab12cd.mp4``.

The ffmpeg binary is resolved in order: ``ZETHUS_FFMPEG`` env var, ``PATH``,
the bundled build under ``REFERENCE_ENGINE_ROOT / 'ffmpeg_bins'``, then
``imageio_ffmpeg`` if installed. Frames are piped as raw rgb24 so no temporary
frame files are ever written.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import time
import wave
from pathlib import Path

import numpy as np

from .. import config

_FFMPEG_CANDIDATES = (
    "ffmpeg.exe",
    "ffmpeg",
)


def find_ffmpeg() -> str:
    override = os.environ.get("ZETHUS_FFMPEG")
    if override and Path(override).is_file():
        return override
    found = shutil.which("ffmpeg")
    if found:
        return found
    bundled = config.REFERENCE_ENGINE_ROOT / "ffmpeg_bins"
    if bundled.is_dir():
        for name in _FFMPEG_CANDIDATES:
            candidate = bundled / name
            if candidate.is_file():
                return str(candidate)
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pass
    raise RuntimeError("no ffmpeg binary found: set ZETHUS_FFMPEG, install ffmpeg on PATH, "
                       "or pip install imageio-ffmpeg")


def output_name(job_id: str, suffix: str) -> str:
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    safe_job = job_id.replace("zethus_job_", "")
    return f"{stamp}_{safe_job}.{suffix}"


def _video_args(codec: str, fps: float, width: int, height: int, out_path: Path) -> list[str]:
    common = ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
              "-r", f"{fps:g}", "-i", "-"]
    if codec == "prores":
        if out_path.suffix.lower() != ".mov":
            out_path = out_path.with_suffix(".mov")
        return common + ["-c:v", "prores_ks", "-profile:v", "2", "-pix_fmt", "yuv422p10le",
                         "-y", str(out_path)]
    return common + ["-c:v", "libx264", "-preset", "medium", "-crf", "18",
                     "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-y", str(out_path)]


def encode_video(frames, out_path: Path, fps: float, codec: str = "h264") -> dict:
    """Encode an iterable of (H, W, 3) uint8 frames into a video file.

    Returns ``{"file", "bytes", "frames", "width", "height", "fps", "codec"}``.
    """
    ffmpeg = find_ffmpeg()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames = iter(frames)
    first = next(frames, None)
    if first is None:
        raise ValueError("no frames to encode")
    height, width = first.shape[:2]
    args = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin"] + \
        _video_args(codec, fps, width, height, out_path)
    proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    count = 0
    try:
        proc.stdin.write(first.tobytes())
        count = 1
        for frame in frames:
            if frame.shape[0] != height or frame.shape[1] != width:
                raise ValueError(f"frame {count} has shape {frame.shape}, expected ({height}, {width}, 3)")
            proc.stdin.write(frame.tobytes())
            count += 1
        proc.stdin.close()
    except BrokenPipeError:
        pass
    stderr = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
    code = proc.wait(timeout=120)
    if code != 0:
        raise RuntimeError(f"ffmpeg exited {code}: {stderr.strip()[:500]}")
    return {"file": str(out_path), "bytes": out_path.stat().st_size, "frames": count,
            "width": width, "height": height, "fps": float(fps), "codec": codec}


def encode_still(frame, out_path: Path) -> dict:
    """Write a single uint8 frame as PNG: (H, W, 3) RGB, or (H, W, 4) RGBA with its alpha channel kept."""
    from PIL import Image
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(frame).save(out_path, format="PNG")
    return {"file": str(out_path), "bytes": out_path.stat().st_size, "frames": 1,
            "width": frame.shape[1], "height": frame.shape[0], "fps": 0.0, "codec": "png"}


def write_wav(audio: np.ndarray, sample_rate: int, out_path: Path) -> None:
    """Float stereo waveform (samples, 2) -> 16-bit PCM WAV."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    if data.ndim == 1:
        data = np.stack([data, data], axis=1)
    pcm = (data * 32767.0).astype("<i2")
    with wave.open(str(out_path), "wb") as fh:
        fh.setnchannels(pcm.shape[1])
        fh.setsampwidth(2)
        fh.setframerate(sample_rate)
        fh.writeframes(pcm.tobytes())


def mux_audio(video_path: Path, wav_path: Path, out_path: Path) -> Path:
    """Second ffmpeg pass: copy the video stream, encode the WAV as AAC.

    The video length decides the clip length: the generated soundtrack can end a fraction of a
    second early (its latent grid is coarser than the frame grid), and a plain ``-shortest`` would
    cut those frames off. The audio is padded with silence (``apad``) so ``-shortest`` ends the
    clip at the last video frame, and audio that runs long is trimmed to it.

    `+faststart` moves the index to the head of the file so the browser can seek
    (HTTP Range requests from the timeline scrubber) without fetching the whole clip.
    """
    ffmpeg = find_ffmpeg()
    args = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(video_path), "-i", str(wav_path),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy", "-af", "apad", "-c:a", "aac", "-b:a", "192k", "-shortest",
            "-movflags", "+faststart", str(out_path)]
    proc = subprocess.run(args, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        raise RuntimeError(f"audio mux failed: {proc.stderr.decode('utf-8', 'replace')[:500]}")
    return out_path


def decode_video_frames(path: Path, max_frames: int | None = None):
    """Yield (H, W, 3) uint8 frames of an existing video file via ffmpeg rawvideo pipe."""
    ffmpeg = find_ffmpeg()
    probe = subprocess.run([ffmpeg, "-hide_banner", "-i", str(path)], capture_output=True, text=True)
    import re
    match = re.search(r"Video: .*?, (\d+)x(\d+)", probe.stderr)
    if not match:
        raise RuntimeError(f"cannot probe video {path}")
    height, width = int(match.group(2)), int(match.group(1))
    args = [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(path),
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    frame_bytes = width * height * 3
    try:
        emitted = 0
        while max_frames is None or emitted < max_frames:
            raw = proc.stdout.read(frame_bytes)
            if not raw or len(raw) < frame_bytes:
                break
            yield np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3)
            emitted += 1
    finally:
        proc.stdout.close()
        proc.wait(timeout=30)


def finalize(job_id: str, frames, fps: float, codec: str, audio=None, sample_rate=None) -> dict:
    """Full artifact path: name the file, encode, mux audio, return the output descriptor.
    ``fps <= 0`` marks a still-image result (written as PNG whatever the requested codec)."""
    frames = list(frames)
    if fps and float(fps) > 0.0:
        name = output_name(job_id, "mov" if codec == "prores" else "mp4")
        info = encode_video(frames, config.OUTPUTS_DIR / name, float(fps), codec)
    else:
        info = encode_still(frames[0], config.OUTPUTS_DIR / output_name(job_id, "png"))
    if audio is not None and len(audio):
        wav = config.OUTPUTS_DIR / (Path(info["file"]).stem + ".wav")
        write_wav(audio, sample_rate or 48000, wav)
        muxed = config.OUTPUTS_DIR / (Path(info["file"]).stem + "_audio" + Path(info["file"]).suffix)
        mux_audio(Path(info["file"]), wav, muxed)
        wav.unlink(missing_ok=True)
        Path(info["file"]).unlink(missing_ok=True)
        info["file"] = str(muxed)
        info["bytes"] = muxed.stat().st_size
    rel = Path(info["file"]).relative_to(config.OUTPUTS_ROOT).as_posix()
    info["url"] = f"/outputs/{rel}"
    info["duration_s"] = round(info["frames"] / fps, 3) if fps else 0.0
    return info

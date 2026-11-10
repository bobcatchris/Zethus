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


# PNG level for results that are tens of megapixels (the 4x upscaler). Measured on an 8192 x 8192 result:
# level 1 = 163 MB in 2.4 s, level 3 = 116 MB in 3.7 s, level 6 (the library default) = 116 MB in 4.4 s,
# level 9 = 114 MB in 16.4 s. Level 3 keeps almost all of the size win of the default at 84 % of its time.
QUICK_PNG_LEVEL = 3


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


def _video_args(codec: str, fps: float, width: int, height: int, out_path: Path, comment: str | None = None) -> list[str]:
    common = ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
              "-r", f"{fps:g}", "-i", "-"]
    tag = ["-metadata", f"comment={comment}"] if comment else []
    if codec == "prores":
        if out_path.suffix.lower() != ".mov":
            out_path = out_path.with_suffix(".mov")
        return common + ["-c:v", "prores_ks", "-profile:v", "2", "-pix_fmt", "yuv422p10le"] + tag + \
            ["-y", str(out_path)]
    return common + ["-c:v", "libx264", "-preset", "medium", "-crf", "18",
                     "-pix_fmt", "yuv420p", "-movflags", "+faststart"] + tag + ["-y", str(out_path)]


def encode_video(frames, out_path: Path, fps: float, codec: str = "h264", comment: str | None = None) -> dict:
    """Encode an iterable of (H, W, 3) uint8 frames into a video file.

    The frames are consumed one at a time, so a generator keeps only one frame in memory. If the
    source raises part-way (a cancelled job), the encoder is stopped and no half-written file is left.
    ``comment`` is stored in the container's comment tag.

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
        _video_args(codec, fps, width, height, out_path, comment)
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
    except BaseException:
        proc.kill()
        proc.wait(timeout=30)
        (out_path.with_suffix(".mov") if codec == "prores" else out_path).unlink(missing_ok=True)
        raise
    stderr = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
    code = proc.wait(timeout=120)
    if code != 0:
        raise RuntimeError(f"ffmpeg exited {code}: {stderr.strip()[:500]}")
    return {"file": str(out_path), "bytes": out_path.stat().st_size, "frames": count,
            "width": width, "height": height, "fps": float(fps), "codec": codec}


def encode_still(frame, out_path: Path, *, compress_level: int | None = None, text: dict | None = None) -> dict:
    """Write a single uint8 frame as PNG: (H, W, 3) RGB, or (H, W, 4) RGBA with its alpha channel kept.

    ``compress_level`` (zlib 0-9, the library default when None) trades file size for write time: a 4x
    upscale is tens of megapixels, where the default level costs seconds. ``text`` becomes PNG text
    chunks (provenance and credits)."""
    from PIL import Image, PngImagePlugin
    out_path.parent.mkdir(parents=True, exist_ok=True)
    options: dict = {}
    if compress_level is not None:
        options["compress_level"] = int(compress_level)
    if text:
        chunks = PngImagePlugin.PngInfo()
        for key, value in text.items():
            chunks.add_text(key, value)
        options["pnginfo"] = chunks
    Image.fromarray(frame).save(out_path, format="PNG", **options)
    return {"file": str(out_path), "bytes": out_path.stat().st_size, "frames": 1,
            "width": frame.shape[1], "height": frame.shape[0], "fps": 0.0, "codec": "png"}


def resize_frame(frame, width: int, height: int):
    """Resample an (H, W, 3|4) uint8 frame to ``width`` x ``height`` with Lanczos (sharp when reducing)."""
    from PIL import Image
    if frame.shape[1] == width and frame.shape[0] == height:
        return frame
    return np.asarray(Image.fromarray(frame).resize((width, height), Image.LANCZOS))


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


def transcode_clip(src: Path, codec: str = "prores") -> dict:
    """Make another export format from a finished clip (card M1-051): the native core writes H.264 (mp4) only, so a request for ProRes is
    answered here, from that file, whatever model made it.

    The video is re-encoded as ProRes 422 Standard (``prores_ks`` profile 2, 10-bit 4:2:2) into a .mov beside the source; the audio
    stream, if the clip has one, is copied as it is (AAC) and the container's tags are kept. The clip is the H.264 clip's pictures, so
    the ProRes file carries the H.264 encode's own loss: it is a different container and an editing-friendly codec, not a better picture.

    On success the source mp4 is removed (a ProRes job leaves one file, as the old worker's did); on failure nothing is left half written
    and the source stays where it was. Returns ``{"file", "bytes", "codec", "source", "encode_s"}``."""
    if codec != "prores":
        raise ValueError(f"the gateway makes ProRes from a clip, not {codec!r}")
    src = Path(src)
    if not src.is_file():
        raise FileNotFoundError(f"the clip to convert is not there: {src}")
    dst = src.with_suffix(".mov")
    args = [find_ffmpeg(), "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i", str(src),
            "-map", "0:v:0", "-map", "0:a?", "-map_metadata", "0",
            "-c:v", "prores_ks", "-profile:v", "2", "-pix_fmt", "yuv422p10le", "-c:a", "copy", str(dst)]
    started = time.perf_counter()
    proc = subprocess.run(args, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        dst.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg exited {proc.returncode} while making ProRes from {src.name}: "
                           f"{proc.stderr.decode('utf-8', 'replace').strip()[:500]}")
    encode_s = round(time.perf_counter() - started, 3)
    src.unlink(missing_ok=True)
    return {"file": str(dst), "bytes": dst.stat().st_size, "codec": codec, "source": str(src), "encode_s": encode_s}


def probe_video(path: Path) -> dict:
    """``{"width", "height", "fps"}`` of an existing video file (fps is None when the container does not say)."""
    import re
    probe = subprocess.run([find_ffmpeg(), "-hide_banner", "-i", str(path)], capture_output=True, text=True)
    match = re.search(r"Video: .*?, (\d+)x(\d+)", probe.stderr)
    if not match:
        raise RuntimeError(f"cannot probe video {path}")
    rate = re.search(r"([\d.]+) fps", probe.stderr)
    return {"width": int(match.group(1)), "height": int(match.group(2)), "fps": float(rate.group(1)) if rate else None}


def decode_video_frames(path: Path, max_frames: int | None = None):
    """Yield (H, W, 3) uint8 frames of an existing video file via ffmpeg rawvideo pipe."""
    ffmpeg = find_ffmpeg()
    shape = probe_video(path)
    height, width = shape["height"], shape["width"]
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


def _probe_streams(path: Path) -> dict:
    """``{"width", "height", "fps", "has_audio"}`` of a file, read from ffmpeg's own report (no ffprobe needed)."""
    import re
    probe = subprocess.run([find_ffmpeg(), "-hide_banner", "-i", str(path)], capture_output=True, text=True)
    match = re.search(r"Video: .*?, (\d+)x(\d+)", probe.stderr)
    if not match:
        raise RuntimeError(f"cannot probe video {path}")
    rate = re.search(r"([\d.]+) fps", probe.stderr)
    clock = re.search(r"Duration: (\d+):(\d+):([\d.]+)", probe.stderr)
    duration = (
        int(clock.group(1)) * 3600 + int(clock.group(2)) * 60 + float(clock.group(3)) if clock else None
    )
    return {
        "width": int(match.group(1)),
        "height": int(match.group(2)),
        "fps": float(rate.group(1)) if rate else None,
        "duration": duration,
        "has_audio": "Audio:" in probe.stderr,
    }


def interpolation_filter(fps: float) -> str:
    """The ffmpeg filter that invents the frames between the ones a clip has (studio Z-033).

    ``minterpolate`` with motion-compensated interpolation (``mi_mode=mci``) over bidirectional motion vectors
    (``mc_mode=aobmc``): the standard CPU way to reach 60 fps from 24, and the reason a 60 fps export takes longer
    than a copy. It runs on the CPU, so it needs no engine worker and no GPU lease.
    """
    rate = int(round(fps))
    return f"minterpolate=fps={rate}:mi_mode=mci:mc_mode=aobmc"


def concat_clips(sources: list[dict], out_path: Path, *, fps: float | None = None,
                 interpolate: bool = False) -> dict:
    """Join clips into one MP4 (studio Z-029, the reel sequencer).

    ``sources`` is one entry per clip: ``{"path": Path, "start_frame": int|None, "end_frame": int|None}``, where a
    missing bound means the clip's own start or end. Two ways to join, picked by what the clips are:

    * **stream copy** when every clip has the same picture shape and rate and none is trimmed - the concat demuxer
      with ``-c copy``, which is a remux: no decode, no re-encode, no generation loss, seconds not minutes;
    * **concat filter** otherwise - each clip is trimmed by frame (``trim=start_frame``), brought to one shape and
      rate (``scale``/``fps``), and the results are joined and encoded once with libx264.

    Both end with ``-movflags +faststart`` so the file plays from a phone without seeking the whole thing first.
    Audio rides along when every clip has it (copy in the first case, ``atrim``/``concat`` in the second); a reel
    that mixes clips with and without sound is joined picture-only rather than given a silent track that pretends
    to be sound.

    Returns ``{"path", "frames", "seconds", "fps", "mode", "bytes"}``.
    """
    if not sources:
        raise ValueError("nothing to join")
    probed = []
    for source in sources:
        path = Path(source["path"])
        if not path.is_file():
            raise FileNotFoundError(f"no such clip: {path}")
        info = _probe_streams(path)
        start = source.get("start_frame")
        end = source.get("end_frame")
        probed.append({"path": path, "info": info, "start": start, "end": end})

    target_fps = float(fps or probed[0]["info"]["fps"] or 24.0)
    source_fps = float(probed[0]["info"]["fps"] or target_fps)
    # 60 fps (or an explicit `interpolate`) means "invent the frames between": the clips are joined at their own
    # rate and the whole reel is interpolated once, rather than each clip being resampled up first.
    interpolate = bool(interpolate) or target_fps > 30
    trimmed = any(p["start"] not in (None, 0) or p["end"] is not None for p in probed)
    shapes = {(p["info"]["width"], p["info"]["height"], round(p["info"]["fps"] or target_fps, 3)) for p in probed}
    every_audio = all(p["info"]["has_audio"] for p in probed)
    any_audio = any(p["info"]["has_audio"] for p in probed)

    # Frames, not seconds: a trimmed clip is exactly end-start, and an untrimmed one is its own length, which
    # the container states only as a duration - so it is rounded to the nearest frame.
    total_frames = 0
    for entry in probed:
        end = entry["end"]
        start = int(entry["start"] or 0)
        if end is not None:
            total_frames += max(0, int(end) - start)
        else:
            length = entry["info"].get("duration")
            if length:
                total_frames += max(0, int(round(length * (entry["info"]["fps"] or target_fps))) - start)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = find_ffmpeg()
    mode = "copy"
    # A stream copy cannot change the rate: it is only the answer when the reel is already at the rate asked for.
    same_rate = fps is None or abs(target_fps - source_fps) < 0.01
    if not trimmed and len(shapes) == 1 and not interpolate and same_rate:
        list_path = out_path.with_suffix(".concat.txt")
        list_path.write_text(
            "".join(f"file '{p['path'].as_posix()}'\n" for p in probed), encoding="utf-8"
        )
        try:
            args = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0",
                    "-i", str(list_path), "-c", "copy", "-movflags", "+faststart", str(out_path)]
            proc = subprocess.run(args, capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(proc.stderr.strip()[-400:] or "ffmpeg concat failed")
        finally:
            list_path.unlink(missing_ok=True)
    else:
        mode = "filter"
        width, height = probed[0]["info"]["width"], probed[0]["info"]["height"]
        parts, joins = [], []
        for index, entry in enumerate(probed):
            info = entry["info"]
            start = int(entry["start"] or 0)
            end = entry["end"]
            trim = f"trim=start_frame={start}" + (f":end_frame={int(end)}" if end is not None else "")
            parts.append(
                f"[{index}:v]{trim},setpts=PTS-STARTPTS,"
                f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
                f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1,"
                f"fps={source_fps if interpolate else target_fps}[v{index}]"
            )
            joins.append(f"[v{index}]")
            if every_audio:
                # `start`/`end` are SOURCE frame indices: dividing by the target rate (60)
                # instead of the source rate (24) would leave the sound long by 1.5x the
                # offset and desync the reel (Z-115)
                a_start = start / source_fps
                a_end = (f":end={int(end) / source_fps}" if end is not None else "")
                parts.append(
                    f"[{index}:a]atrim=start={a_start}{a_end},asetpts=PTS-STARTPTS,"
                    f"aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo[a{index}]"
                )
                joins.append(f"[a{index}]")
        # concat emits [video][audio] in that order, so BOTH labels belong on the concat
        # filter itself: appending the audio label later would hang it on whatever filter
        # came last (minterpolate then reports more output labels than it has outputs)
        graph = (";".join(parts) + ";" + "".join(joins)
                 + f"concat=n={len(probed)}:v=1:a={1 if every_audio else 0}[vcat]"
                 + ("[acat]" if every_audio else ""))
        if interpolate:
            graph += ";" + f"[vcat]{interpolation_filter(target_fps)}[vout]"
        else:
            graph += ";[vcat]null[vout]"
        if every_audio:
            graph += ";[acat]anull[aout]"
        args = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y"]
        for entry in probed:
            args += ["-i", str(entry["path"])]
        args += ["-filter_complex", graph, "-map", "[vout]"]
        if every_audio:
            args += ["-map", "[aout]", "-c:a", "aac", "-b:a", "192k"]
        args += ["-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p",
                 "-movflags", "+faststart", str(out_path)]
        proc = subprocess.run(args, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr.strip()[-400:] or "ffmpeg concat failed")
        if any_audio and not every_audio:
            mode = "filter-silent"

    seconds = total_frames / source_fps if total_frames > 0 else None
    # the file really has `seconds * target` frames once the exporter has invented the ones between
    written_frames = int(round(seconds * target_fps)) if seconds else total_frames
    return {
        "path": out_path,
        "frames": written_frames,
        "seconds": seconds,
        "fps": target_fps,
        "interpolated": bool(interpolate),
        "mode": f"{mode}+interp" if interpolate else mode,
        "bytes": out_path.stat().st_size,
    }


def finalize(job_id: str, frames, fps: float, codec: str, audio=None, sample_rate=None, *,
            png_level: int | None = None, note: str | None = None) -> dict:
    """Full artifact path: name the file, encode, mux audio, return the output descriptor.
    ``fps <= 0`` marks a still-image result (written as PNG whatever the requested codec).

    ``frames`` may be a generator: a clip is encoded frame by frame without being held in memory.
    ``png_level`` is the PNG compression level of a still; ``note`` is credit/provenance text stored in
    the file (PNG text chunk, video comment tag)."""
    if fps and float(fps) > 0.0:
        name = output_name(job_id, "mov" if codec == "prores" else "mp4")
        # Z-347: how long the encoder/muxer took, on the job's finished event. The waits around the
        # ffmpeg calls are 30 s and 120 s; nobody has measured a 721-frame mux against them, and a
        # number only exists if the export reports one.
        _t_mux = time.perf_counter()
        info = encode_video(frames, config.OUTPUTS_DIR / name, float(fps), codec, comment=note)
        info["encode_s"] = round(time.perf_counter() - _t_mux, 3)
    else:
        first = next(iter(frames), None)
        if first is None:
            raise ValueError("no frames to encode")
        info = encode_still(first, config.OUTPUTS_DIR / output_name(job_id, "png"), compress_level=png_level,
                            text={"Software": "Zethus", "Comment": note} if note else None)
    if audio is not None and len(audio):
        wav = config.OUTPUTS_DIR / (Path(info["file"]).stem + ".wav")
        write_wav(audio, sample_rate or 48000, wav)
        muxed = config.OUTPUTS_DIR / (Path(info["file"]).stem + "_audio" + Path(info["file"]).suffix)
        _t_audio = time.perf_counter()
        mux_audio(Path(info["file"]), wav, muxed)
        info["audio_mux_s"] = round(time.perf_counter() - _t_audio, 3)
        wav.unlink(missing_ok=True)
        Path(info["file"]).unlink(missing_ok=True)
        info["file"] = str(muxed)
        info["bytes"] = muxed.stat().st_size
    rel = Path(info["file"]).relative_to(config.OUTPUTS_ROOT).as_posix()
    info["url"] = f"/outputs/{rel}"
    info["duration_s"] = round(info["frames"] / fps, 3) if fps else 0.0
    return info

#!/usr/bin/env python
"""Option (N) determinism reference for the h3-short hybrid job: what the same frozen job leaves, byte for byte, across sessions.

`tools/ops/probe_phase3_gate.py --native-reference` reads a `zethus.native-reference/1` file: two or more drive paths of one job,
each with the digests of its output latents, decoded frames, decoded audio and MP4, and the verdict that they agree. Phase 2 built
that file from the job directories the native core leaves (`native_reference.py`). The h3 hybrid job leaves something else: the
core's two output latents (staged by the gateway under Temp/ipc_staging/<job_id> when ZETHUS_KEEP_H3_STAGING is set) and the clip the
Python post-stage decodes from them (outputs/videos/<...>_audio.mp4). This tool reads those and writes the same file.

It does not decide anything the gate does not: it measures and records. What it says about authorship is part of the record:

  output_video_latent / output_audio_latent   written by the native core: the Option (N) claim is made on these
  audio                                       decoded by the Python audio VAE (fp32) and AAC-encoded: deterministic where measured
  video / mp4                                 decoded by the Python video VAE on the card: when the frames differ between two jobs
                                              that left the same latents, the decode is not bit-reproducible, and `verdict` says so
                                              with the PSNR between the decodes, so the gate's reader sees a decode difference and
                                              not a native one

A job is named and given by its runner receipt (`outputs/receipts/<stamp>_<tag>_pass.json`, the shape `run_generation_test.py` writes)
or by a session receipt (`h3_gateway_check.py`, the in-process gateway functions), whichever the run left:

  python native/tools/h3_native_reference.py --job gateway=outputs/receipts/<stamp>_z147_h3_short_exit_pass.json \\
      --job repeat=outputs/receipts/<stamp>_z147_h3_repeat_pass.json --tag z147_h3_native_reference
  python native/tools/h3_native_reference.py --self-test

Everything is CPU work (hashes, and ffmpeg decoding of two short clips); it never touches a GPU, a gateway or a core.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

SCHEMA = "zethus.native-reference/1"
REPO = Path(__file__).resolve().parents[2]
(REPO / "Temp").mkdir(parents=True, exist_ok=True)   # rule 2: scratch never goes to the system drive


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_ffmpeg(explicit: str | None) -> str:
    if explicit:
        return explicit
    found = shutil.which("ffmpeg")
    if found:
        return found
    sys.path.insert(0, str(REPO / "backend"))
    try:
        from app.engine.exporter import find_ffmpeg as engine_find  # the resolver the engine and the runner use
        found = engine_find()
    except Exception:  # noqa: BLE001 - the message below is the point
        found = None
    if not found:
        sys.exit("h3_native_reference.py needs ffmpeg (on PATH, --ffmpeg, or the engine's own resolver)")
    return found


def latent_info(path: Path) -> dict:
    """The file digest, the tensor's shape and whether every value is finite (float32 safetensors with one tensor)."""
    raw = path.read_bytes()
    (header_len,) = struct.unpack("<Q", raw[:8])
    header = json.loads(raw[8:8 + header_len])
    entries = {k: v for k, v in header.items() if k != "__metadata__"}
    if len(entries) != 1:
        raise ValueError(f"{path.name}: expected one tensor, found {sorted(entries)}")
    (name, info), = entries.items()
    if info["dtype"] != "F32":
        raise ValueError(f"{path.name}: tensor '{name}' is {info['dtype']}, expected F32")
    begin, end = info["data_offsets"]
    data = raw[8 + header_len + begin: 8 + header_len + end]
    values = struct.unpack(f"<{len(data) // 4}f", data)
    return {"file_sha256": hashlib.sha256(raw).hexdigest(), "tensor": name, "shape": info["shape"],
            "data_sha256": hashlib.sha256(data).hexdigest(), "finite": all(math.isfinite(v) for v in values)}


def decoded_digest(ffmpeg: str, clip: Path, stream: str, fmt: list[str]) -> tuple[str, int]:
    """sha256 and byte count of one stream of the clip, decoded to raw samples."""
    cmd = [ffmpeg, "-hide_banner", "-nostdin", "-v", "error", "-i", str(clip), "-map", stream, *fmt, "-"]
    h, total = hashlib.sha256(), 0
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
        assert proc.stdout is not None
        for chunk in iter(lambda: proc.stdout.read(1 << 20), b""):
            h.update(chunk)
            total += len(chunk)
        err = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
        if proc.wait() != 0 or err.strip():
            raise RuntimeError(f"ffmpeg could not decode {stream} of {clip.name}: {err.strip()[:300]}")
    return h.hexdigest(), total


def clip_info(ffmpeg: str, clip: Path) -> dict:
    text = subprocess.run([ffmpeg, "-hide_banner", "-nostdin", "-i", str(clip)], capture_output=True).stderr.decode("utf-8", "replace")
    video = re.search(r"Video: (\w+).*?, (\d+)x(\d+).*?, ([\d.]+) fps", text)
    audio = re.search(r"Audio: (\w+).*?, (\d+) Hz, (\w+)", text)
    if not video or not audio:
        raise RuntimeError(f"{clip.name}: no video and audio stream found")
    width, height = int(video.group(2)), int(video.group(3))
    frames_digest, frame_bytes = decoded_digest(ffmpeg, clip, "0:v", ["-pix_fmt", "rgb24", "-f", "rawvideo"])
    audio_digest, audio_bytes = decoded_digest(ffmpeg, clip, "0:a", ["-f", "s16le"])
    return {
        "mp4": {"sha256": sha256_file(clip), "bytes": clip.stat().st_size},
        "video": {"file_sha256": frames_digest, "width": width, "height": height, "frames": frame_bytes // (width * height * 3),
                  "codec": video.group(1), "fps": float(video.group(4))},
        "audio": {"file_sha256": audio_digest, "sample_rate": int(audio.group(2)), "codec": audio.group(1), "layout": audio.group(3),
                  "pcm_bytes": audio_bytes},
    }


def job_sources(receipt: dict) -> tuple[Path, Path]:
    """(the staging directory with the two latents, the clip) of a runner receipt or a session receipt."""
    result = receipt.get("result") or {}
    post = receipt.get("poststage") or {}
    retained = result.get("staging_retained") or post.get("staging_retained") or {}
    clip = result.get("output_file") or post.get("output_file")
    if not retained.get("dir") or not clip:
        raise ValueError("the receipt names no retained staging directory and clip (was ZETHUS_KEEP_H3_STAGING set for the run?)")
    return Path(retained["dir"]), Path(clip)


def describe_job(ffmpeg: str, name: str, receipt_path: Path) -> dict:
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    staging, clip = job_sources(receipt)
    job = {
        "source": {"receipt": str(receipt_path), "job_id": receipt.get("job_id"), "staging": str(staging), "clip": str(clip)},
        "output_video_latent": latent_info(staging / "video_latent.safetensors"),
        "output_audio_latent": latent_info(staging / "audio_latent.safetensors"),
    }
    job.update(clip_info(ffmpeg, clip))
    return job


def psnr_db(ffmpeg: str, a: Path, b: Path) -> float | None:
    text = subprocess.run([ffmpeg, "-hide_banner", "-nostdin", "-i", str(a), "-i", str(b), "-lavfi", "[0:v][1:v]psnr", "-f", "null", "-"],
                          capture_output=True).stderr.decode("utf-8", "replace")
    found = re.search(r"PSNR .*average:(inf|[\d.]+)", text)
    if not found:
        return None
    return math.inf if found.group(1) == "inf" else float(found.group(1))


def verdict_of(ffmpeg: str | None, jobs: dict) -> dict:
    names = sorted(jobs)

    def same(block: str, field: str) -> bool:
        return len({(jobs[n].get(block) or {}).get(field) for n in names}) == 1

    latents_same = same("output_video_latent", "file_sha256") and same("output_audio_latent", "file_sha256")
    audio_same = same("audio", "file_sha256")
    frames_same = same("video", "file_sha256")
    mp4_same = same("mp4", "sha256")
    out = {
        "latents_finite": all((jobs[n][b] or {}).get("finite") is True for n in names for b in ("output_video_latent", "output_audio_latent")),
        "latents_byte_identical": latents_same,
        "audio_byte_identical": audio_same,
        "frames_byte_identical": frames_same,
        "mp4_byte_identical": mp4_same,
        "byte_identical_runs": bool(latents_same and audio_same and frames_same and mp4_same),
        "authorship": {"output_latents": "native core", "audio": "python audio VAE (fp32) + AAC", "video_frames": "python video VAE on the card",
                       "mp4": "python post-stage (libx264 over the decoded frames)"},
    }
    if latents_same and not frames_same and ffmpeg and len(names) >= 2:
        base = Path(jobs[names[0]]["source"]["clip"])
        out["frame_psnr_db_between_decodes"] = {
            f"{names[0]}_vs_{other}": psnr_db(ffmpeg, base, Path(jobs[other]["source"]["clip"])) for other in names[1:]}
        out["note"] = ("the output latents are byte-identical, so the frames differ because the Python video VAE decode is not "
                       "bit-reproducible across these jobs; it is not a native difference")
    return out


def self_test() -> int:
    def job(vlat="a", alat="b", video="c", audio="d", mp4="e"):
        return {"output_video_latent": {"file_sha256": vlat, "finite": True}, "output_audio_latent": {"file_sha256": alat, "finite": True},
                "video": {"file_sha256": video}, "audio": {"file_sha256": audio}, "mp4": {"sha256": mp4}}

    ok = True
    good = verdict_of(None, {"x": job(), "y": job()})
    ok &= good["byte_identical_runs"] is True and good["latents_finite"] is True
    frames_differ = verdict_of(None, {"x": job(), "y": job(video="z", mp4="w")})
    ok &= frames_differ["latents_byte_identical"] is True and frames_differ["frames_byte_identical"] is False \
        and frames_differ["byte_identical_runs"] is False and frames_differ["audio_byte_identical"] is True
    latents_differ = verdict_of(None, {"x": job(), "y": job(vlat="q")})
    ok &= latents_differ["latents_byte_identical"] is False and latents_differ["byte_identical_runs"] is False
    unfinite = {"x": job(), "y": job()}
    unfinite["y"]["output_audio_latent"]["finite"] = False
    ok &= verdict_of(None, unfinite)["latents_finite"] is False
    with tempfile.TemporaryDirectory(dir=str(REPO / "Temp")) as tmp:
        path = Path(tmp) / "t.safetensors"
        header = json.dumps({"t": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}).encode()
        path.write_bytes(struct.pack("<Q", len(header)) + header + struct.pack("<2f", 1.0, 2.0))
        info = latent_info(path)
        ok &= info["finite"] is True and info["shape"] == [2]
        path.write_bytes(struct.pack("<Q", len(header)) + header + struct.pack("<2f", 1.0, float("nan")))
        ok &= latent_info(path)["finite"] is False
    print("self-test:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--job", action="append", default=[], metavar="NAME=RECEIPT", help="a drive path of the job: its name and its receipt (two or more)")
    parser.add_argument("--tag", default="z147_h3_native_reference")
    parser.add_argument("--out", help="where to write the reference (default outputs/receipts/<stamp>_<tag>.json)")
    parser.add_argument("--ffmpeg", help="the ffmpeg binary (default: PATH, then the engine's own resolver)")
    parser.add_argument("--self-test", action="store_true")
    options = parser.parse_args()
    if options.self_test:
        return self_test()
    if len(options.job) < 2:
        parser.error("give at least two --job NAME=RECEIPT (a reference compares drive paths)")
    ffmpeg = find_ffmpeg(options.ffmpeg)
    jobs: dict[str, dict] = {}
    for spec in options.job:
        name, _, path = spec.partition("=")
        if not name or not path or name in jobs:
            parser.error(f"--job wants NAME=RECEIPT with distinct names, got {spec!r}")
        jobs[name] = describe_job(ffmpeg, name, Path(path))
        print(f"{name}: latents {jobs[name]['output_video_latent']['file_sha256'][:12]} / {jobs[name]['output_audio_latent']['file_sha256'][:12]}, "
              f"frames {jobs[name]['video']['file_sha256'][:12]}, audio {jobs[name]['audio']['file_sha256'][:12]}, mp4 {jobs[name]['mp4']['sha256'][:12]}")
    verdict = verdict_of(ffmpeg, jobs)
    record = {
        "receipt": SCHEMA,
        "created": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "workload": "h3-short",
        "note": "the same frozen job through separate gateway sessions; the output latents are the native core's, the frames, audio and MP4 are the "
                "Python post-stage's (see verdict.authorship)",
        "jobs": jobs,
        "verdict": verdict,
    }
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out = Path(options.out) if options.out else REPO / "outputs" / "receipts" / f"{stamp}_{options.tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in verdict.items() if k != "authorship"}, indent=1))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

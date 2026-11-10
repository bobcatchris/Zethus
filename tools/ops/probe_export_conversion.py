"""CPU probe (no GPU, no torch): the export format is the gateway's job, so a ProRes request no longer decides the route (card M1-051).

The native core writes H.264 (mp4) and refuses every other format; the route table says so ("the core would refuse it"), so a request for ProRes sent every
native family back to the old worker, which cannot read the 4-bit files at all. The gateway now asks the core for H.264 whatever the format and makes the other
one from the clip afterwards (``exporter.transcode_clip``, ``engine_bridge.convert_export``), so the format is the same job to the route and the core.

  A  ``transcode_clip`` on a real H.264+AAC clip (ffmpeg makes one here): one ProRes .mov beside it, the mp4 gone, 10-bit 4:2:2 ProRes, the same frame
     count and picture size, the audio kept, the answer names the file and the bytes.
  B  a clip with no sound converts too and has no audio stream; a source that is not a video leaves no half-written file and keeps the source; the
     function refuses a codec it does not make and a source that is not there.
  C  ``export_format``: ProRes (any case) is H.264 to the core when ffmpeg is there; any other word, and ProRes with no ffmpeg, goes through as asked.
  D  the route decision: for every native family (LTX two-stage and H3 staged) a ProRes request gets the decision an H.264 request gets; with no ffmpeg it is the
     old refusal (legacy, the core would refuse it); a format nobody makes (webm) is refused as before.
  E  the core's spec carries ``h264`` for a ProRes request and the request's own word otherwise.
  F  ``convert_export``: the result of a native ProRes job leaves as a .mov (output_file, video_url, codec, size) with the conversion on its receipt; an H.264 job, a
     result already in the wanted container (the H3 post-stage muxes the job's own format) and a job with no file come back untouched; a conversion that
     fails ends the job by name, with the finished clip's path in the message and the clip still on disk.
  G  the dispatch calls it once, after the clip's URL is known, and nothing rewrites the job's own ``format`` (the old worker still gets the word ProRes).

    python tools/ops/probe_export_conversion.py
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.engine import engine_bridge as eb                  # noqa: E402
from app.engine import exporter                             # noqa: E402
from app.engine.ipc import export_format, native_client, routing   # noqa: E402

assert "torch" not in sys.modules, "the gateway side must stay torch-free"

failures = 0


def check(ok: bool, label: str, detail: str = "") -> None:
    global failures
    failures += 0 if ok else 1
    print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f"  -- {detail}" if detail else ""))


try:
    FFMPEG = exporter.find_ffmpeg()
except RuntimeError:
    print("[SKIP] no ffmpeg on this machine: the conversion cannot be exercised here")
    sys.exit(0)

TMP = tempfile.TemporaryDirectory(prefix="export_conversion_")
WORK = Path(TMP.name)
FRAMES, FPS, WIDTH, HEIGHT = 48, 24, 320, 192


def make_clip(path: Path, *, audio: bool) -> Path:
    """A real H.264 clip as the core writes one: yuv420p, faststart, and AAC sound when asked."""
    args = [FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-f", "lavfi", "-i", f"testsrc=size={WIDTH}x{HEIGHT}:rate={FPS}:duration={FRAMES // FPS}"]
    if audio:
        args += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={FRAMES // FPS}"]
    args += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
    if audio:
        args += ["-c:a", "aac", "-b:a", "128k", "-shortest"]
    subprocess.run(args + [str(path)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return path


def describe(path: Path) -> str:
    """ffmpeg's own words about the file (the stream lines)."""
    return subprocess.run([FFMPEG, "-hide_banner", "-i", str(path)], capture_output=True, text=True).stderr


def frame_count(path: Path) -> int:
    """Frames the first video stream holds, counted by decoding it."""
    out = subprocess.run([FFMPEG, "-hide_banner", "-nostdin", "-i", str(path), "-map", "0:v:0", "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    counts = re.findall(r"frame=\s*(\d+)", out)
    return int(counts[-1]) if counts else -1


# -- A. a real clip becomes one ProRes file ---------------------------------------------------------------------------------------
src = make_clip(WORK / "with_sound.mp4", audio=True)
source_frames = frame_count(src)
check(source_frames == FRAMES, "the test clip is what it says (a real H.264 clip, 48 frames)", f"{source_frames} frames")
got = exporter.transcode_clip(src, "prores")
mov = Path(got["file"])
words = describe(mov)
check(mov == WORK / "with_sound.mov" and mov.is_file() and not src.exists(), "one .mov beside the source, and the mp4 is gone", f"{sorted(p.name for p in WORK.iterdir())}")
check("Video: prores" in words and "yuv422p10le" in words, "the video is ProRes in 10-bit 4:2:2", next((l.strip() for l in words.splitlines() if "Video:" in l), words)[:150])
check(frame_count(mov) == source_frames, "the same number of frames", f"{frame_count(mov)} against {source_frames}")
size = exporter.probe_video(mov)
check((size["width"], size["height"]) == (WIDTH, HEIGHT) and abs((size["fps"] or 0) - FPS) < 0.01, "the same picture size and rate", json.dumps(size))
check("Audio: aac" in words, "the sound is kept as it was (AAC)", next((l.strip() for l in words.splitlines() if "Audio:" in l), "no audio line")[:120])
check(got["codec"] == "prores" and got["bytes"] == mov.stat().st_size and got["source"].endswith("with_sound.mp4") and got["encode_s"] >= 0.0,
      "the answer names the file, its bytes, the source and the encode seconds", json.dumps(got)[:200])

# -- B. no sound, a bad source, a codec nobody makes -----------------------------------------------------------------------------
silent = make_clip(WORK / "silent.mp4", audio=False)
got = exporter.transcode_clip(silent, "prores")
words = describe(Path(got["file"]))
check(Path(got["file"]).is_file() and "Video: prores" in words and "Audio:" not in words, "a clip with no sound converts and has no audio stream")
bad = WORK / "not_a_video.mp4"
bad.write_bytes(b"this is not a clip at all" * 40)
try:
    exporter.transcode_clip(bad, "prores")
    raised = None
except RuntimeError as exc:
    raised = str(exc)
check(raised is not None and "not_a_video.mp4" in raised and bad.exists() and not (WORK / "not_a_video.mov").exists(),
      "a source that is not a video: it raises by name, keeps the source and leaves no half-written file", (raised or "no error")[:140])
for call, kind, label in ((lambda: exporter.transcode_clip(WORK / "x.mp4", "webm"), ValueError, "a codec the gateway does not make"),
                          (lambda: exporter.transcode_clip(WORK / "missing.mp4", "prores"), FileNotFoundError, "a source that is not there")):
    try:
        call()
        ok = False
    except kind:
        ok = True
    except Exception:
        ok = False
    check(ok, f"{label} is refused with {kind.__name__}")

# -- C. what the core is asked for -----------------------------------------------------------------------------------------------
check(export_format.core_format({"format": "prores"}) == "h264" and export_format.core_format({"format": "ProRes"}) == "h264"
      and export_format.core_format({"format": " PRORES "}) == "h264", "ProRes, in any case, is H.264 to the core")
check(export_format.core_format({}) == "h264" and export_format.core_format(None) == "h264" and export_format.core_format({"format": "h264"}) == "h264"
      and export_format.core_format({"format": ""}) == "h264", "no format and H.264 are H.264")
check(export_format.core_format({"format": "webm"}) == "webm", "a format nobody makes goes through as asked, so the core and the route name it")
real_find = exporter.find_ffmpeg


def no_ffmpeg() -> str:
    raise RuntimeError("no ffmpeg binary found")


exporter.find_ffmpeg = no_ffmpeg
try:
    check(export_format.core_format({"format": "prores"}) == "prores" and not export_format.gateway_can_make("prores"),
          "with no ffmpeg on the machine ProRes goes through as asked (the old refusal stays honest)")
finally:
    exporter.find_ffmpeg = real_find

# -- D. the route decision does not depend on the format --------------------------------------------------------------------------
H3_PARTS = ["text_encoder", "video_vae", "audio_vae"]
FAMILIES = {"ltx25_distilled": ("two_stage", ["text_encoder"]), "ltx25_uncensored": ("two_stage", ["text_encoder"]),
            "h3_eros": ("h3_staged", H3_PARTS), "h3_fl2va_w4a8": ("h3_staged", H3_PARTS), "h3_ref2va_w4a8": ("h3_staged", H3_PARTS),
            "h3_fasth3_omni_w4a8": ("h3_staged", H3_PARTS), "h3_fasth3_omni": ("h3_staged", H3_PARTS)}
HW = {"backend": "cuda", "device": "NVIDIA GeForce RTX 5070 Ti", "arch": "sm_120", "vram_cap_mb": 13458, "total_vram_mb": 16303, "world_size": 1}
cell = routing.capability_cell(HW)
manifest = WORK / "routes.json"
manifest.write_text(json.dumps({"version": 1, "minimum_qualification": "e2e_verified", "routes": [
    {"family": family, "capability_cell": cell, "mode": "hybrid", "hybrid_components": parts,
     "accepts": {"kind": kind, "adapters": False}, "qualification": "e2e_verified", "reason": f"{family} probe entry"}
    for family, (kind, parts) in FAMILIES.items()]}), encoding="utf-8")
caps = {f"model.{family}": "e2e_verified" for family in FAMILIES}


def decide(family: str, fmt: str):
    # the inputs are what the dispatch builds from the job, so the format goes through the same door the job's does
    inputs = routing.job_inputs({"family": family, "format": fmt, "model_id": family})
    return routing.route_for(family, family, hardware=HW, core_capabilities=caps, manifest_path=str(manifest), inputs=inputs)


for family in FAMILIES:
    plain, pro = decide(family, "h264"), decide(family, "prores")
    check(plain.mode != "legacy" and (pro.mode, list(pro.hybrid_components)) == (plain.mode, list(plain.hybrid_components)),
          f"{family}: a ProRes request gets the decision an H.264 request gets", f"{pro.mode} / {plain.mode}  {pro.reason[:90] if pro.mode == 'legacy' else ''}")
exporter.find_ffmpeg = no_ffmpeg
try:
    for family in ("ltx25_distilled", "h3_fl2va_w4a8"):
        refused = decide(family, "prores")
        check(refused.mode == "legacy" and "export format 'prores'" in refused.reason, f"{family}: no ffmpeg, the old refusal stands (legacy)", refused.reason[:110])
finally:
    exporter.find_ffmpeg = real_find
for family in ("ltx25_distilled", "h3_fl2va_w4a8"):
    refused = decide(family, "webm")
    check(refused.mode == "legacy" and "export format 'webm'" in refused.reason, f"{family}: a format nobody makes is refused as before (legacy)", refused.reason[:110])

# -- E. the core's spec -------------------------------------------------------------------------------------------------------
client = native_client.ZethusCoreClient.__new__(native_client.ZethusCoreClient)
check(client._generate_spec({"model_id": "x", "format": "prores"})["format"] == "h264", "the core is asked for H.264 when ProRes is wanted")
check(client._generate_spec({"model_id": "x"})["format"] == "h264" and client._generate_spec({"model_id": "x", "format": "webm"})["format"] == "webm",
      "no format is H.264, and a format nobody makes goes through as asked")

# -- F. the result of a native job ----------------------------------------------------------------------------------------------
videos = WORK / "videos"
videos.mkdir()
clip = make_clip(videos / "20261109-120000_job.mp4", audio=True)
result = {"output_file": str(clip), "video_url": f"/outputs/videos/{clip.name}", "codec": "h264", "file_size_bytes": clip.stat().st_size, "frames": FRAMES}
done = eb.convert_export({"format": "prores"}, dict(result))
moved = Path(done["output_file"])
check(moved.suffix == ".mov" and moved.is_file() and not clip.exists() and done["video_url"] == "/outputs/videos/20261109-120000_job.mov"
      and done["codec"] == "prores" and done["file_size_bytes"] == moved.stat().st_size and done["frames"] == FRAMES,
      "a ProRes job leaves as one .mov: file, URL, codec and size say so", json.dumps({k: done[k] for k in ("output_file", "video_url", "codec", "file_size_bytes")})[-190:])
conv = done.get("export_conversion") or {}
check(conv.get("from") == "h264" and conv.get("to") == "prores" and conv.get("by") == "gateway" and conv.get("encode_s") >= 0 and conv.get("wall_s") >= 0,
      "the receipt says the engine wrote H.264 and the gateway made the ProRes", json.dumps(conv))
clip2 = make_clip(videos / "20261109-120001_job.mp4", audio=False)
same = {"output_file": str(clip2), "video_url": f"/outputs/videos/{clip2.name}", "codec": "h264"}
check(eb.convert_export({"format": "h264"}, dict(same)) == same and eb.convert_export({}, dict(same)) == same and clip2.is_file(),
      "an H.264 job, or a job that names no format, comes back untouched")
already = {"output_file": str(moved), "video_url": done["video_url"], "codec": "prores"}
check(eb.convert_export({"format": "prores"}, dict(already)) == already and moved.is_file(),
      "a result already in the wanted container (the H3 post-stage muxes the job's own format) comes back untouched")
check(eb.convert_export({"format": "prores"}, {"video_url": "/outputs/images/a.png"}) == {"video_url": "/outputs/images/a.png"} and eb.convert_export({"format": "prores"}, None) is None
      and eb.convert_export({"format": "prores"}, {}) == {}, "a result with no clip file (a still) or no result at all comes back untouched")
# a core started with a relative output directory names its clip relative to the workspace (the early receipts show it): the clip is found
from app import config as app_config                      # noqa: E402
(WORK / "outputs" / "videos").mkdir(parents=True)
rel_clip = make_clip(WORK / "outputs" / "videos" / "zethus_job_rel.mp4", audio=False)
saved = (app_config.WORKSPACE_ROOT, app_config.OUTPUTS_DIR)
app_config.WORKSPACE_ROOT, app_config.OUTPUTS_DIR = WORK, WORK / "outputs" / "videos"
try:
    rel = eb.convert_export({"format": "prores"}, {"output_file": "outputs/videos/zethus_job_rel.mp4", "video_url": "/outputs/videos/zethus_job_rel.mp4"})
    by_name = make_clip(WORK / "outputs" / "videos" / "zethus_job_name.mp4", audio=False)
    named = eb.convert_export({"format": "prores"}, {"output_file": "elsewhere/zethus_job_name.mp4", "video_url": "/outputs/videos/zethus_job_name.mp4"})
finally:
    app_config.WORKSPACE_ROOT, app_config.OUTPUTS_DIR = saved
check(rel["output_file"] == str(WORK / "outputs" / "videos" / "zethus_job_rel.mov") and rel["video_url"] == "/outputs/videos/zethus_job_rel.mov" and not rel_clip.exists(),
      "a clip the core names relative to the workspace is found and converted", rel["output_file"][-60:])
check(named["output_file"] == str(WORK / "outputs" / "videos" / "zethus_job_name.mov") and not by_name.exists(),
      "a clip the core names with a path that is not here is found by its name in the videos folder", named["output_file"][-60:])
damaged = videos / "20261109-120002_job.mp4"
damaged.write_bytes(b"cut off in the middle" * 30)
try:
    eb.convert_export({"format": "prores"}, {"output_file": str(damaged), "video_url": f"/outputs/videos/{damaged.name}"})
    message = None
except RuntimeError as exc:
    message = str(exc)
check(message is not None and str(damaged) in message and "prores" in message and damaged.is_file() and not damaged.with_suffix(".mov").exists(),
      "a conversion that fails ends the job by name: the clip's path is in the message, the clip is still there, nothing half written", (message or "no error")[:170])
exporter.find_ffmpeg = no_ffmpeg
try:
    try:
        eb.convert_export({"format": "prores"}, {"output_file": str(clip2), "video_url": "x"})
        message = None
    except RuntimeError as exc:
        message = str(exc)
finally:
    exporter.find_ffmpeg = real_find
check(message is not None and "no ffmpeg" in message and clip2.is_file(), "with no ffmpeg the job ends by name too (the route would not have sent it here), and the clip stays", (message or "no error")[:150])

# -- G. the dispatch and the rest of the code read the job the way this probe assumes ---------------------------------------------
bridge = (ROOT / "backend" / "app" / "engine" / "engine_bridge.py").read_text(encoding="utf-8")
url_at = bridge.find('result["video_url"] = f"/outputs/{out.parent.name}/{out.name}"')
calls = [m.start() for m in re.finditer(r"result = convert_export\(job, result\)", bridge)]
check(len(calls) == 1 and url_at != -1 and calls[0] > url_at and calls[0] - url_at < 400,
      "the dispatch calls convert_export once, right after the clip's URL is known", f"calls at {calls}, url at {url_at}")
rewrites = [f"{p.name}:{n}" for p in (ROOT / "backend" / "app" / "engine").rglob("*.py") for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1)
            if re.search(r"""\b(job|spec)\[["']format["']\]\s*=[^=]""", line) or re.search(r"""\{\s*\*\*job,\s*["']format["']\s*:""", line)]
check(not rewrites, "nothing rewrites the job's own format (the old worker and the H3 post-stage still get the word the request used)", ", ".join(rewrites))
h3 = (ROOT / "backend" / "app" / "engine" / "h3_hybrid.py").read_text(encoding="utf-8")
check(re.search(r"""job\.get\(["']format["']\)""", h3) is not None, "the H3 post-stage still reads the job's own format for its mux")

TMP.cleanup()
print(f"\n{'ALL PASS' if not failures else str(failures) + ' FAILED'}")
sys.exit(1 if failures else 0)

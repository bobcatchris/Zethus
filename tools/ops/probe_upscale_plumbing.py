"""CPU probe: everything around the fast upscaler that is not the network. No GPU is touched.

  A  the gateway's request planning (``plan_upscale``): the one mode (fast4x; the Python spatial, temporal and
     image2x routes are refused by name), scale limits, which input is a still and which is a clip, the answers
     for missing input. The gateway side stays torch-free.
  B  the exporter: PNG level and text chunks, Lanczos resize, a clip encoded from a generator frame by
     frame with the credit in its comment tag, and no half-written file (and no encoder left running)
     when the source stops part-way, as a cancelled job does.
  C  picture decoding: plain base64, the browser's ``data:`` URL, transparency kept on request.
  D  the Python fast-upscale network (``_upscale_fast``) on the CPU with a real copy of the weights: a still at
     4x and at 2x, transparency, the size limit (and the factor the credit line reports when the limit cut it
     short), cancellation, progress events, a clip. No job reaches it (handoff 2026-12-20: the worker's upscale is
     the core's ``upscale`` command or a named failure, pinned here); the cases stay until the Python upscale is
     deleted. The memory-profile load (GPU) is covered by ``probe_mosr.py gpu``.
  E  the Stage's 2x / 4x menu: the sizes it promises (frontend/src/lib/upscaleChoice.ts, run under node)
     against the engine's ``fit_scale`` for about 2,500 (shape, factor) pairs.

    python tools/ops/probe_upscale_plumbing.py
"""
from __future__ import annotations

import base64
import io
import json
import re
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from fastapi import HTTPException                       # noqa: E402
from PIL import Image                                   # noqa: E402

from app import config                                  # noqa: E402
from app import main as gateway                         # noqa: E402

assert "torch" not in sys.modules, "the gateway side must stay torch-free"

failures = 0


def check(ok: bool, label: str, detail: str = "") -> None:
    global failures
    failures += 0 if ok else 1
    print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f"  -- {detail}" if detail else ""))


WORK = ROOT / "Temp" / "probe_upscale"
shutil.rmtree(WORK, ignore_errors=True)
(WORK / "outputs" / "videos").mkdir(parents=True)
config.OUTPUTS_ROOT = WORK / "outputs"                  # nothing below may land in the real outputs folder
config.OUTPUTS_DIR = WORK / "outputs" / "videos"

picture = WORK / "pic.png"
Image.fromarray((np.random.default_rng(1).random((24, 32, 3)) * 255).astype(np.uint8)).save(picture)
clip = WORK / "clip.mp4"
ffmpeg = None


def refused(call, status: int) -> bool:
    try:
        call()
    except HTTPException as exc:
        return exc.status_code == status
    return False


# -- A. request planning --------------------------------------------------------------------------
print("== A: gateway request planning ==")
from app.engine import exporter                         # noqa: E402  (torch-free)
ffmpeg = exporter.find_ffmpeg()
subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=64x48:rate=12", "-t", "1",
                "-pix_fmt", "yuv420p", str(clip)], check=True)

Req = gateway.UpscaleRequest
plan = gateway.plan_upscale


def refusal(call) -> str:
    """The 422's own words; empty when the request was not refused."""
    try:
        call()
    except HTTPException as exc:
        return str(exc.detail)
    return ""


# the core has one upscale: the Python spatial, temporal and image2x routes are gone (handoff 2026-12-20), and a request for one - or for a mode
# nobody has - is refused by name whatever else it carries
for gone in ("spatial", "temporal", "image2x", "sharpen"):
    words = refusal(lambda g=gone: plan(Req(mode=g, image_b64="x", input_url=str(clip))))
    check("must be fast4x" in words, f"{gone} is a 422 that names fast4x as the one upscale", words)
check(Req().mode == "fast4x", "a request that names no mode asks for fast4x")
for bad in (0.5, 1.0, 4.5):
    check(refused(lambda b=bad: plan(Req(mode="fast4x", image_b64="x", scale=b)), 422), f"fast4x scale {bad} is a 422")
for good in (None, 1.5, 2, 4):
    try:
        plan(Req(mode="fast4x", image_b64="x", scale=good))
        check(True, f"fast4x scale {good} is accepted")
    except HTTPException as exc:
        check(False, f"fast4x scale {good} is accepted", str(exc.detail))
check(plan(Req(mode="fast4x", image_b64="abc")) == (None, None), "inline picture: nothing to resolve")
check(plan(Req(mode="fast4x", image_path="/outputs/videos/a.png")) == (None, str(config.OUTPUTS_ROOT / "videos" / "a.png")),
      "a picture path resolves /outputs/... to a disk path (the core opens it verbatim; T5 live)")
check(plan(Req(mode="fast4x", input_url=str(picture))) == (None, str(picture)), "an input_url naming a picture is a still")
check(plan(Req(mode="fast4x", input_url=str(clip))) == (str(clip), None), "an input_url naming a video is a clip")
check(plan(Req(mode="fast4x", job_id="j1"), {"result": {"video_url": str(picture)}}) == (None, str(picture)),
      "a finished job's picture is a still")
check(refused(lambda: plan(Req(mode="fast4x", job_id="j1"), {"result": {}}), 404), "a job with no output yet is a 404")
check(refused(lambda: plan(Req(mode="fast4x", job_id="j1"), None), 404), "an unknown job is a 404")
check(refused(lambda: plan(Req(mode="fast4x", input_url=str(WORK / "nope.mp4"))), 404), "a missing file is a 404")
check(refused(lambda: plan(Req(mode="fast4x")), 422), "fast4x with no input is a 422")
check(Req().fps is None and Req().scale is None, "fps and scale default to 'not given'")
check(config.FAST_UPSCALE_MAX_SCALE == 4.0, "the gateway's scale ceiling is 4")

# -- B. exporter ----------------------------------------------------------------------------------
print("== B: exporter ==")
noise = (np.random.default_rng(2).random((96, 128, 4)) * 255).astype(np.uint8)
smooth = np.dstack([np.tile(np.linspace(0, 255, 256, dtype=np.uint8), (256, 1))] * 3)
fast = exporter.encode_still(smooth, WORK / "fast.png", compress_level=1)
slow = exporter.encode_still(smooth, WORK / "slow.png", compress_level=9)
check(fast["bytes"] >= slow["bytes"], "PNG level 1 never writes a smaller file than level 9", f"{fast['bytes']} vs {slow['bytes']} bytes")
exporter.encode_still(noise, WORK / "rgba.png", text={"Comment": "credit line", "Software": "Zethus"})
written = Image.open(WORK / "rgba.png")
check(written.mode == "RGBA" and np.array_equal(np.asarray(written), noise), "RGBA is written losslessly with its alpha")
check(written.text.get("Comment") == "credit line" and written.text.get("Software") == "Zethus", "text chunks carry the credit")
check(exporter.resize_frame(smooth, 256, 256) is smooth, "resize to the same size returns the frame untouched")
check(exporter.resize_frame(smooth, 100, 60).shape == (60, 100, 3) and exporter.resize_frame(noise, 64, 48).shape == (48, 64, 4),
      "resize keeps the channels and gives the asked size")
check(1 <= exporter.QUICK_PNG_LEVEL <= 9, "the quick PNG level is a valid zlib level", exporter.QUICK_PNG_LEVEL)
info = exporter.finalize("zethus_job_probe1", [smooth], 0.0, "h264", png_level=exporter.QUICK_PNG_LEVEL, note="Upscaled 4x with X")
check(info["codec"] == "png" and info["url"].startswith("/outputs/") and Image.open(info["file"]).text.get("Comment") == "Upscaled 4x with X",
      "a still goes out as PNG with the note", info["url"])

frames_made = []


def six_frames():
    for i in range(6):
        frames_made.append(i)
        yield np.full((48, 64, 3), 40 * i, dtype=np.uint8)


info = exporter.finalize("zethus_job_probe2", six_frames(), 12.0, "h264", note="Upscaled 4x with X")
shape = exporter.probe_video(Path(info["file"]))
check(info["frames"] == 6 and (shape["width"], shape["height"], shape["fps"]) == (64, 48, 12.0),
      "a generator is encoded frame by frame into a clip", f"{info['frames']} frames, {shape}")
tags = subprocess.run([ffmpeg, "-hide_banner", "-i", info["file"]], capture_output=True, text=True).stderr
check("Upscaled 4x with X" in tags, "the note is in the clip's comment tag")
check(len(list(exporter.decode_video_frames(Path(info["file"])))) == 6, "the clip decodes to 6 frames")

before = {p.name for p in config.OUTPUTS_DIR.iterdir()}


def stops_after_three():
    for i in range(3):
        yield np.full((48, 64, 3), 99, dtype=np.uint8)
    raise RuntimeError("source stopped")


try:
    exporter.finalize("zethus_job_probe3", stops_after_three(), 12.0, "h264")
    check(False, "a source that stops part-way raises")
except RuntimeError as exc:
    check(str(exc) == "source stopped", "a source that stops part-way raises its own error")
check({p.name for p in config.OUTPUTS_DIR.iterdir()} == before, "no half-written clip is left behind")
alive = subprocess.run(["powershell", "-NoProfile", "-Command",
                        "(Get-CimInstance Win32_Process -Filter \"Name='ffmpeg.exe'\" | Where-Object { $_.CommandLine -match 'probe3' }"
                        " | Measure-Object).Count"], capture_output=True, text=True).stdout.strip()
check(alive == "0", "no encoder process is left running", f"{alive} running")

# -- C. picture decoding --------------------------------------------------------------------------
print("== C: picture decoding ==")
from app.engine import engine_bridge as eb             # noqa: E402  (torch-free)

buf = io.BytesIO()
Image.fromarray(noise).save(buf, format="PNG")
plain = base64.b64encode(buf.getvalue()).decode()
check(eb._load_image_bytes(plain, None).mode == "RGB", "plain base64 decodes to RGB")
check(eb._load_image_bytes("data:image/png;base64," + plain, None).mode == "RGB", "a data: URL decodes (what the browser sends)")
check(eb._load_image_bytes(plain, None, keep_alpha=True).mode == "RGBA", "an RGBA picture keeps its alpha on request")
Image.fromarray(noise[..., :3]).save(WORK / "outputs" / "videos" / "opaque.png")
check(eb._load_image_bytes(None, "/outputs/videos/opaque.png", keep_alpha=True).mode == "RGB", "/outputs/ URLs resolve; a picture without alpha stays RGB")
palette = Image.new("P", (8, 8), 0)
palette.info["transparency"] = 0
palette.save(WORK / "palette.png", transparency=0)
check(eb._load_image_bytes(None, str(WORK / "palette.png"), keep_alpha=True).mode == "RGBA", "a palette picture with transparency becomes RGBA")
check(eb._load_image_bytes(None, None) is None, "nothing given, nothing decoded")

# a phone stores a portrait shot sideways plus an orientation tag; the browser shows it upright, so the engine must too
sideways = np.zeros((20, 40, 3), dtype=np.uint8)            # stored 40 wide x 20 high
sideways[:8, :8] = (255, 0, 0)                              # a red block in the stored top-left corner
for orientation, expected_size, red_at in ((1, (40, 20), (2, 2)), (6, (20, 40), (17, 2)), (8, (20, 40), (2, 37)), (3, (40, 20), (37, 17))):
    exif = Image.Exif()
    exif[0x0112] = orientation
    jpeg = io.BytesIO()
    Image.fromarray(sideways).save(jpeg, format="JPEG", quality=95, exif=exif)
    upright = eb._load_image_bytes("data:image/jpeg;base64," + base64.b64encode(jpeg.getvalue()).decode(), None)
    px = upright.getpixel(red_at)
    check(upright.size == expected_size and px[0] > 200 and px[1] < 60 and px[2] < 60,
          f"EXIF orientation {orientation} is applied (the engine sees what the browser shows)", f"{upright.size}, marker pixel {px}")

# -- D. the engine's fast-upscale job on the CPU ----------------------------------------------------
print("== D: _upscale_fast on the CPU (real weights, fp32) ==")
import torch                                            # noqa: E402

from app.engine import mosr                             # noqa: E402

check(config.FAST_UPSCALE_MAX_SCALE == float(mosr.SCALE), "the gateway's scale ceiling equals the network's factor")
shell_source = (ROOT / "frontend" / "src" / "lib" / "gateway.ts").read_text(encoding="utf-8")
pair = lambda name: re.search(name + r"\s*=\s*\{\s*image:\s*(\d+),\s*video:\s*(\d+)\s*\}", shell_source)   # noqa: E731
edge, factor = pair("FAST_UPSCALE_EDGE"), pair("FAST_UPSCALE_SCALE")
check(bool(edge) and (int(edge[1]), int(edge[2])) == (mosr.MAX_OUTPUT_EDGE, mosr.MAX_VIDEO_EDGE),
      "the shell's size limits (gateway.ts) equal the engine's", str(edge and edge.group(0)))
check(bool(factor) and int(factor[1]) == mosr.SCALE and 1 < int(factor[2]) <= mosr.SCALE,
      "the shell's upscale factors (gateway.ts) are within what the network makes", str(factor and factor.group(0)))
worker_source = (ROOT / "backend" / "app" / "engine" / "worker.py").read_text(encoding="utf-8")
check('client = self._connect_for("Fast4x", "upscales", "upscale")' in worker_source
      and "res = client.run_upscale(native_job, emit=self._relay_emit(), cancel_flag=flag)" in worker_source
      and "engine_bridge.upscale(" not in worker_source and "_upscale_fast(" not in worker_source,
      "the worker's upscale is the core's upscale command or a named failure; the Python upscale is not called from the worker")
# T5 live (2026-12-12): a still's web-relative /outputs/... input_path reached the core
# verbatim and the core failed to open it. The resolve must run for stills too.
check("if input_path:" in worker_source and "resolved_in = _resolve_outputs_path(input_path)" in worker_source
      and "if not is_still:" in worker_source.split("resolved_in = _resolve_outputs_path(input_path)")[1].split("client.run_upscale")[0],
      "the worker resolves a still's /outputs path to a disk path before the core sees it")
model = mosr.load_weights(mosr.build_network(), str(config.CKPTS_DIR / "upscalers" / mosr.WEIGHTS_FILE))
eb._UPSCALE_CACHE["handle"] = {"pipe": {"mosr": model}, "device": "cpu"}
events: list[dict] = []
flag = threading.Event()
rng = np.random.default_rng(3)
rgb = (rng.random((36, 44, 3)) * 255).astype(np.uint8)


def run(job: dict, frames=None):
    events.clear()
    return eb._upscale_fast({"job_id": "zethus_job_t", **job}, flag, events.append, lambda: (0.0, 0.0), frames or (lambda: iter(())))


def png_b64(arr: np.ndarray) -> str:
    out = io.BytesIO()
    Image.fromarray(arr).save(out, format="PNG")
    return base64.b64encode(out.getvalue()).decode()


reference4 = mosr.upscale_array(model, rgb, device="cpu", dtype=torch.float32)
gen = run({"mode": "fast4x", "image_b64": png_b64(rgb)})
check(gen["fps"] == 0.0 and len(gen["frames"]) == 1 and gen["frames"][0].shape == (144, 176, 3), "a still comes back as one 4x frame, fps 0",
      str(gen["frames"][0].shape))
check(np.array_equal(gen["frames"][0], reference4), "the frame is exactly what the network makes")
check("4xNomos2_hq_mosr" in gen["note"] and "Philip Hofmann" in gen["note"] and "CC BY 4.0" in gen["note"], "the credit names weights, author and licence",
      gen["note"])
steps = [e for e in events if e["event"] == "step_progress"]
check([(e["step"], e["total_steps"]) for e in steps] == [(1, 1)], "one tile: one step_progress, 1 of 1", str([(e["step"], e["total_steps"]) for e in steps]))
check(all(k in steps[0] for k in ("step_time_s", "eta_seconds", "vram_dedicated_mb", "vram_shared_mb")), "progress carries timing and VRAM fields")

gen = run({"mode": "fast4x", "image_b64": "data:image/png;base64," + png_b64(rgb), "scale": 2})
expect2 = exporter.resize_frame(reference4, 88, 72)
check(gen["frames"][0].shape == (72, 88, 3) and np.array_equal(gen["frames"][0], expect2), "scale 2 is the 4x result reduced with Lanczos",
      str(gen["frames"][0].shape))
check(gen["width"] == 88 and gen["height"] == 72 and gen["scale"] == 2.0, "the descriptor reports the real size and scale")
check(gen["note"].startswith("Upscaled 2x with "), "the credit says 2x when 2x was made", gen["note"])

alpha = (np.linspace(0, 255, 36 * 44).reshape(36, 44)).astype(np.uint8)
gen = run({"mode": "fast4x", "image_b64": png_b64(np.dstack([rgb, alpha]))})
out = gen["frames"][0]
check(out.shape == (144, 176, 4) and np.array_equal(out[..., :3], reference4), "transparency: colour planes by the network", str(out.shape))
check(np.array_equal(out[..., 3], exporter.resize_frame(alpha, 176, 144)), "transparency: the alpha plane by Lanczos")
gen = run({"mode": "fast4x", "image_b64": png_b64(np.dstack([rgb, np.full((36, 44), 255, np.uint8)]))})
check(gen["frames"][0].shape == (144, 176, 3), "a solid alpha plane is dropped")

wide = (rng.random((10, 2100, 3)) * 255).astype(np.uint8)
gen = run({"mode": "fast4x", "image_b64": png_b64(wide)})
check(gen["frames"][0].shape[1] == 8192 and gen["width"] == 8192 and gen["frames"][0].shape[0] == gen["height"],
      "a 4x request is held to 8192 px on the longest edge", f"{gen['width']}x{gen['height']}")
check(gen["scale"] == 3.9 and gen["note"].startswith("Upscaled 3.9x with "),
      "and the descriptor and the credit line say the factor that was made (3.9x), not the 4x asked for", f"{gen['scale']}  {gen['note'][:40]}")
steps = [(e["step"], e["total_steps"]) for e in events if e["event"] == "step_progress"]
check(len(steps) == mosr.tile_count(2100, 10) and steps[-1][0] == steps[-1][1], "a wide still reports each tile", f"{len(steps)} tiles")
try:
    run({"mode": "fast4x", "image_b64": png_b64(np.zeros((8, 9000, 3), np.uint8)), "scale": 2})
    check(False, "a picture past the limit is refused")
except ValueError as exc:
    check("size limit" in str(exc), "a picture past the limit is refused with the reason", str(exc))
try:
    run({"mode": "fast4x"})
    check(False, "no input is refused")
except ValueError as exc:
    check("no input frames" in str(exc), "no picture and no frames is refused", str(exc))

flag.set()
try:
    run({"mode": "fast4x", "image_b64": png_b64(rgb)})
    check(False, "a cancelled still stops")
except eb.GenerationCancelled:
    check(True, "a set cancel flag stops a still before its first tile")
flag.clear()

# a clip: 12 frames of 64 x 48 from the encoder, upscaled lazily, encoded by the exporter
job = {"mode": "fast4x", "fps": 12.0, "scale": 2}
gen = run(job, lambda: exporter.decode_video_frames(clip))
check(not isinstance(gen["frames"], list) and gen["fps"] == 12.0, "a clip comes back as a generator at its frame rate")
check([e for e in events if e["event"] == "step_progress"] == [], "nothing runs until the exporter pulls the frames")
info = exporter.finalize("zethus_job_probe4", gen["frames"], gen["fps"], "h264", note=gen["note"])
shape = exporter.probe_video(Path(info["file"]))
progress = [(e["step"], e["total_steps"]) for e in events if e["event"] == "step_progress"]
check(info["frames"] == 12 and (shape["width"], shape["height"]) == (128, 96) and gen["width"] == 128,
      "the clip is upscaled 2x frame by frame", f"{info['frames']} frames {shape['width']}x{shape['height']}")
check(progress == [(i, 12) for i in range(1, 13)], "a clip reports once per frame, 12 of 12", str(progress[-2:]))

counter = {"n": 0}


def cancel_after_five(*_args):
    counter["n"] += 1
    if counter["n"] > 5:
        flag.set()


events.clear()
gen = eb._upscale_fast({"job_id": "zethus_job_t", **job}, flag, lambda e: cancel_after_five() if e["event"] == "step_progress" else None,
                       lambda: (0.0, 0.0), lambda: exporter.decode_video_frames(clip))
before = {p.name for p in config.OUTPUTS_DIR.iterdir()}
try:
    exporter.finalize("zethus_job_probe5", gen["frames"], gen["fps"], "h264")
    check(False, "a clip cancelled part-way stops")
except eb.GenerationCancelled:
    check(True, "a clip cancelled part-way stops")
check({p.name for p in config.OUTPUTS_DIR.iterdir()} == before, "and leaves no half-written file")
flag.clear()

# -- E. the studio's size preview against the engine ----------------------------------------------------
print("== E: the Stage's sizes (frontend/src/lib/upscaleChoice.ts) against fit_scale ==")
node = shutil.which("node")
if node is None:
    check(False, "node is available to run the studio's size table")
else:
    table = subprocess.run([node, str(ROOT / "tools" / "ops" / "probe_upscale_choice.mjs"), "--table"], capture_output=True, text=True,
                           encoding="utf-8", cwd=str(ROOT))
    check(table.returncode == 0, "the studio's size table builds", table.stderr.strip()[-300:])
    rows = json.loads(table.stdout) if table.returncode == 0 else []
    wrong, refused_rows, grown = [], 0, 0
    for width, height, scale, out_w, out_h in rows:
        try:
            engine = mosr.fit_scale(width, height, scale, mosr.MAX_OUTPUT_EDGE)
        except ValueError:
            engine = None
        if engine is None:
            refused_rows += 1
        else:
            grown += 1
        if (None if engine is None else list(engine)) != (None if out_w is None else [out_w, out_h]):
            wrong.append((width, height, scale, engine, (out_w, out_h)))
    check(len(rows) > 2000 and not wrong, f"the studio's size is the engine's size for all {len(rows)} (shape, factor) pairs",
          str(wrong[:3]))
    check(refused_rows > 50 and grown > 1000, "the table holds both kinds: pictures that grow and pictures at the limit",
          f"{grown} grow, {refused_rows} at the limit")

shutil.rmtree(WORK, ignore_errors=True)
print(f"\n{'ALL PASS' if failures == 0 else str(failures) + ' FAILED'}")
sys.exit(1 if failures else 0)

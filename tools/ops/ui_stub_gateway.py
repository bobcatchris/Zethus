"""UI stub gateway: exercise the Studio UI with no GPU, no worker and no torch.

It stands in for the gateway on port 31100 (where the Vite dev server proxies):

* GET  /api/v1/models      the real catalogue (same code as the gateway), so kinds, capabilities and
                           "no pipeline yet" flags are exactly what the UI will see in production, plus
                           one synthetic image checkpoint (demo_image_ready, Prompt+ and RGBA "ready")
                           so the enabled paths can be tried (--no-demo hides it)
* GET  /api/v1/families    the gateway's own family census (steps, guidance, solver, modes), over the same catalogue
* POST /api/v1/generate    validated with the gateway's own GenerateRequest and its 501 refusal for
                           checkpoints without a pipeline; answers {"job_id", "status": "queued"}.
                           A repaint (mask_png + base_image_url) goes through the gateway's own check_inpaint
                           (422 / 501 refusals) and is answered with the picture at its own size, the painted
                           area filled by a flat teal patch put back through the real compositing (app.inpaint)
* WS   /ws/live            scripted job: job_started -> loading layers (24, status "loading") -> latent
                           frames (binary, the real 8-byte header + WebP, 10 fps, blocky and noisy early,
                           clean late; --no-latents withholds them, --load-ms delays the start)
                           interleaved with step_progress x steps, in --passes passes (default 2: the
                           second restarts its counter) -> VAE tiles (9, status "decoding_vae")
                           -> job_completed. --no-phases drops everything but the denoising steps.
                           A still job that asks for Prompt+ writes first (status "enhancing", tokens against
                           the 768 limit) and reports the rewrite in result.features; --prompt-plus-fails
                           reports the engine's "could not run" note instead.
* POST /api/v1/upscale     the gateway's own request planning (mode, scale, input checks); fast4x is answered
                           with step_progress (tiles of a still, frames of a clip) and a Lanczos-resized PNG
                           or mp4 at the asked size (the real size limits apply)
* GET  /api/v1/system/health  the gateway's health shape without a worker; with --card NAME it names an NVIDIA card of that
                           name and answers the top bar's `?card=1` read with a STAND-IN reading (the numbers below, no driver is
                           asked), so the "5070 Ti - 13.8 GB free" label can be seen on a page with no GPU
* --core                   (with --card) answers as a gateway with a core connected on the CUDA card: each family's route is the route
                           table's decision for that card, read against the capabilities the committed qualification files declare
                           (native / hybrid / legacy badges, what a route takes), so the page can be looked at in the state a
                           5070 Ti Studio shows
* POST /api/v1/cancel      the studio's Stop: 404 for an unknown job id (as the gateway answers), otherwise the
                           running job stops at its next step and reports job_cancelled
* GET  /outputs/stub/...   the fabricated result: a PNG at the requested WxH for image checkpoints
                           (RGBA with a transparent background when rgba is requested), a short test
                           clip for video checkpoints
* GET  /__stub/requests    every generate body the UI sent, as the gateway parsed it

Nothing here touches the GPU: the process never imports torch (asserted at start-up) and the media is
drawn with Pillow / encoded by ffmpeg on the CPU.

    python tools/ops/ui_stub_gateway.py [--port 31100] [--step-ms 300]
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

import numpy as np                                    # noqa: E402
import uvicorn                                        # noqa: E402
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect   # noqa: E402
from fastapi.responses import FileResponse            # noqa: E402
from PIL import Image, ImageDraw, ImageFont           # noqa: E402

from app import config                                # noqa: E402
from app import inpaint                               # noqa: E402  the real repaint planning and compositing (torch-free)
from app import main as gateway                       # noqa: E402  real request model + catalogue
from app.engine import exporter                       # noqa: E402  clip probing/decoding (torch-free)
from app.engine.preview import frame_packet           # noqa: E402  the real 8-byte-header framing

assert "torch" not in sys.modules, "the stub must stay GPU-free"

OUT_DIR = ROOT / "Temp" / "stub_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FFMPEG = shutil.which("ffmpeg")

app = FastAPI(title="Zethus UI stub gateway")
clients: set[WebSocket] = set()
recorded: list[dict] = []
active: dict = {"job": None, "cancel": None}
settings = {"step_s": 0.3, "demo": True, "latents": True, "load_s": 0.0, "passes": 2, "phases": True,
            "prompt_plus_fails": False, "card": None}

# The stand-in card reading of --card: a 16 GB card with the desktop's share in use, as the gateway's `card` block words it
# (`card_memory.describe`). Not a measurement; it exists so the top bar's label can be looked at without a GPU.
STUB_CARD_TOTAL_MB, STUB_CARD_USED_MB, STUB_CARD_HEADROOM_MB = 16303, 2216, 512


def connect_stub_core(device: str) -> int:
    """--core: answer the catalogue as a gateway whose worker names `device` and whose core is connected on the CUDA card. The capability map
    is what the committed qualification files declare for the CUDA cell (`model.<family>` for a family, the stage's own name for a stage),
    the map a real core's handshake carries; the route of each family is then the route table's own decision (`engine_bridge._route_summary`).
    Returns how many capabilities were declared."""
    import time
    from app.engine.ipc import routing
    caps: dict[str, str] = {}
    for path in sorted((ROOT / "native" / "qualification").rglob("*.json")):
        try:
            item = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        family, state = item.get("family"), item.get("state")
        if item.get("backend") != "cuda" or not family or not state:
            continue
        caps[family if "." in family else f"model.{family}"] = state
    routing._core_caps_cache = {"at": time.monotonic() + 10 ** 9, "capabilities": caps}      # a core that never goes away
    gateway.state.hub.state["worker"] = {"gpu": device, "device": device, "backend": "cuda", "vendor": "NVIDIA", "hip": False}
    return len(caps)

# The unit counts the real engine reports around the denoising steps: the text encoder streams in as
# 24 layers, the VAE decodes the clip in 9 tiles. Both count from 1 and must not move the develop curve.
# Prompt+ (when asked for) writes first, counting tokens against its 768-token limit (status "enhancing").
LOAD_LAYERS, LOAD_LAYER_S = 24, 0.04
DECODE_TILES, DECODE_TILE_S = 9, 0.06
PROMPT_TOKEN_LIMIT, PROMPT_TOKENS_WRITTEN, PROMPT_TOKEN_S = 768, 190, 0.012
PROMPT_PLUS_UNAVAILABLE = ("Prompt+ could not run (the Prompt+ language model could not be loaded); "
                           "the original prompt was used")

# Synthetic checkpoint (never on disk) so the enabled Prompt+ and RGBA paths can be exercised on a machine
# with no image model installed.
DEMO_MODELS = [{
    "model_id": "demo_image_ready", "file": "demo_image_ready.safetensors",
    "relative_path": "demo_img/demo_image_ready.safetensors", "family": "demo_img",
    "quant": "int8_convrot", "size_gb": 1.0, "kind": "image", "engine_family": "demo", "runnable": True,
    "role": "checkpoint", "features": {"prompt_enhancer": "ready", "rgba": "ready", "inpaint": "ready"},
}]


def catalogue() -> list[dict]:
    return gateway._discover_models() + (DEMO_MODELS if settings["demo"] else [])


async def broadcast(event: dict) -> None:
    for ws in list(clients):
        try:
            await ws.send_text(json.dumps(event))
        except Exception:
            clients.discard(ws)


async def broadcast_bytes(payload: bytes) -> None:
    for ws in list(clients):
        try:
            await ws.send_bytes(payload)
        except Exception:
            clients.discard(ws)


PREVIEW_SIZE = config.LATENT_PREVIEW_SIZE          # the engine squashes every preview to a square


def preview_scene(width: int, height: int) -> np.ndarray:
    """The picture the stand-in previews converge on: a sunset-ish gradient with a round disc in a
    width x height shot, squashed into the square the engine sends (so the disc is a tall ellipse
    here, and round again once the stage stretches it back to the shot's box)."""
    n = PREVIEW_SIZE
    y = np.linspace(0.0, 1.0, n)[:, None]
    x = np.linspace(0.0, 1.0, n)[None, :]
    scene = np.stack([40 + 120 * y + 0 * x, 50 + 70 * y + 30 * x, 90 + 40 * (1 - y) + 0 * x], axis=-1)
    yy, xx = np.mgrid[0:n, 0:n]
    ry = n * 0.27
    rx = ry * height / max(1, width)
    scene[((xx - n * 0.5) / rx) ** 2 + ((yy - n * 0.45) / ry) ** 2 < 1.0] = (240, 150, 70)
    scene[: int(n * 0.12)] *= 0.8                  # a darker band, so the stretch is visible
    return scene.clip(0, 255).astype(np.uint8)


def preview_webp(scene: np.ndarray, progress: float, rng: np.random.Generator) -> bytes:
    """A stand-in for a latent decode: blocky and noisy early, clean late."""
    n = PREVIEW_SIZE
    coarse = max(6, int(n * (0.04 + 0.96 * progress ** 1.2)))
    image = Image.fromarray(scene).resize((coarse, coarse), Image.BILINEAR).resize((n, n), Image.BILINEAR)
    noisy = np.asarray(image, dtype=np.float32) + rng.normal(0.0, 70.0 * (1.0 - progress) ** 1.5, (n, n, 3))
    buf = io.BytesIO()
    Image.fromarray(noisy.clip(0, 255).astype(np.uint8)).save(buf, format="WEBP", quality=config.LATENT_PREVIEW_QUALITY)
    return buf.getvalue()


def parse_resolution(text: str) -> tuple[int, int]:
    try:
        w, h = (int(v) for v in text.lower().split("x", 1))
        return max(64, min(w, 4096)), max(64, min(h, 4096))
    except ValueError:
        return 640, 360


def fabricate_image(job_id: str, width: int, height: int, label: str, rgba: bool) -> str:
    mode = "RGBA" if rgba else "RGB"
    image = Image.new(mode, (width, height), (0, 0, 0, 0) if rgba else (24, 30, 44))
    draw = ImageDraw.Draw(image)
    if not rgba:
        for y in range(height):                       # vertical gradient so the framing is visible
            shade = int(30 + 90 * y / height)
            draw.line([(0, y), (width, y)], fill=(shade, shade + 14, shade + 40))
    r = min(width, height) // 3
    cx, cy = width // 2, height // 2
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(235, 130, 70, 255) if rgba else (235, 130, 70))
    font = ImageFont.load_default(size=max(14, min(width, height) // 24))
    draw.text((16, 12), f"STUB {width}x{height}", fill=(255, 255, 255, 255) if not rgba else (20, 20, 20, 255), font=font)
    draw.text((16, 12 + max(16, min(width, height) // 20)), label[:60],
              fill=(210, 220, 240, 255) if not rgba else (20, 20, 20, 255), font=font)
    name = f"{job_id}.png"
    image.save(OUT_DIR / name, "PNG")
    return name


def fabricate_clip(job_id: str, width: int, height: int) -> str | None:
    if FFMPEG is None:
        return None
    w, h = min(width, 640) // 2 * 2, min(height, 640) // 2 * 2
    name = f"{job_id}.mp4"
    cmd = [FFMPEG, "-y", "-loglevel", "error", "-f", "lavfi", "-i", f"testsrc2=size={w}x{h}:rate=12",
           "-t", "1.5", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(OUT_DIR / name)]
    return name if subprocess.run(cmd, capture_output=True).returncode == 0 else None


def prompt_plus_wrote(prompt: str) -> str:
    """The stub's stand-in for a Prompt+ rewrite: the prompt, dressed up at length."""
    return (f"The image shows {prompt.strip().rstrip('.') or 'a quiet scene'}. It is captured in a realistic, "
            "cinematic style with soft, moody lighting. The composition is balanced, with a clear subject in the "
            "foreground, gentle depth of field and a muted palette of warm amber and cool slate tones.")


def fabricate_repaint(job_id: str, req) -> dict:
    """A repaint the way the engine answers one: the picture's own size, only the painted area redrawn (here a
    flat teal patch carrying the prompt), put back through the real compositing, so the rest stays byte-identical."""
    plan = inpaint.plan(req.base_image_url, req.mask_png, 32)
    work_w, work_h = plan.work
    drawn = Image.new("RGB", (work_w, work_h), (40, 170, 160))        # teal: stands out from the pictures it repaints
    ImageDraw.Draw(drawn).text((work_w // 2, work_h // 2), f"REPAINT: {req.prompt[:40]}", fill=(255, 255, 255),
                               anchor="mm", font=ImageFont.load_default(size=max(14, min(work_w, work_h) // 22)))
    frame = inpaint.paste_back(plan, np.asarray(drawn))
    name = f"{job_id}.png"
    Image.fromarray(frame).save(OUT_DIR / name, "PNG")
    width, height = plan.size
    return {"image_url": f"/outputs/stub/{name}", "codec": "png", "frames": 1, "width": width, "height": height,
            "features": {"prompt_enhancer_applied": False, "rgba_applied": False, "inpaint_applied": True,
                         "notes": [inpaint.describe(plan)]}}


def fabricate(job_id: str, kind: str | None, req) -> dict:
    if kind == "image" and req.mask_png and req.base_image_url:
        return fabricate_repaint(job_id, req)
    width, height = parse_resolution(req.resolution)
    if kind == "image":
        name = fabricate_image(job_id, width, height, req.prompt, req.rgba)
        features = {"prompt_enhancer_applied": False, "rgba_applied": req.rgba, "notes": []}
        if req.prompt_enhancer:
            if settings["prompt_plus_fails"]:
                features["notes"] = [PROMPT_PLUS_UNAVAILABLE]
            else:
                features.update(prompt_enhancer_applied=True, prompt_used=prompt_plus_wrote(req.prompt),
                                prompt_enhancer_seconds=round(PROMPT_TOKENS_WRITTEN * PROMPT_TOKEN_S, 2))
        return {"image_url": f"/outputs/stub/{name}", "codec": "png", "frames": 1, "width": width, "height": height,
                "features": features}
    name = fabricate_clip(job_id, width, height)
    return {"video_url": f"/outputs/stub/{name}" if name else None, "codec": "h264", "frames": 18, "fps": 12,
            "width": width, "height": height}


def recipe_steps(req) -> int:
    """The step count a request that names none runs with, as the engine reports it: the family's own count from the gateway's census
    (`family_catalog`), or the Fast recipe's when the request asks for Fast. 8 for a checkpoint the census does not know."""
    from app.engine import engine_bridge
    entry = next((m for m in catalogue() if m.get("model_id") == req.model_id), None)
    row = next((r for r in engine_bridge.family_catalog() if r["family"] == (entry or {}).get("engine_family")), None)
    if row is None:
        return 8
    if (getattr(req, "preset", None) or "") == "fast" and row.get("fast_steps"):
        return int(row["fast_steps"])
    return int(row.get("steps") or 8)


async def emit_progress(job_id: str, step: int, total: int, status: str, phase: str, pass_no: int,
                        step_s: float) -> None:
    """One step_progress event, shaped like the engine bridge's (status names what the counter counts)."""
    await broadcast({"event": "step_progress", "job_id": job_id, "step": step, "total_steps": total,
                     "step_time_s": step_s, "eta_seconds": round((total - step) * step_s, 2),
                     "tflops_sustained": 0.0, "vram_dedicated_mb": 0.0, "vram_shared_mb": 0.0,
                     "status": status, "phase": phase, "pass_no": pass_no})


class JobCancelled(Exception):
    """The studio asked for the job to stop (POST /api/v1/cancel), as the worker's own flag does."""


def check_cancel() -> None:
    flag = active.get("cancel")
    if flag is not None and flag.is_set():
        raise JobCancelled()


async def run_job(job_id: str, req, kind: str | None) -> None:
    try:
        await asyncio.sleep(0.2 + settings["load_s"])           # --load-ms: a slow model load, no frames yet
        await broadcast({"event": "job_started", "job_id": job_id, "kind": "generate"})
        step_s = settings["step_s"]
        if kind == "image" and req.prompt_enhancer and not settings["prompt_plus_fails"] and settings["phases"]:
            # Prompt+ writes first: its tokens are counted against the 768-token limit and stop well short of it.
            for tokens in range(10, PROMPT_TOKENS_WRITTEN + 1, 10):
                await asyncio.sleep(PROMPT_TOKEN_S * 10)
                check_cancel()
                await emit_progress(job_id, tokens, PROMPT_TOKEN_LIMIT, "enhancing", "Prompt+", 0, 0.0)
        if settings["phases"]:
            # What the real engine reports before the first step: the text encoder streams in layer by layer.
            for layer in range(1, LOAD_LAYERS + 1):
                await asyncio.sleep(LOAD_LAYER_S)
                check_cancel()
                await emit_progress(job_id, layer, LOAD_LAYERS, "loading", "Text encoder layers", -1, LOAD_LAYER_S)
        base_total = max(1, req.steps or recipe_steps(req))
        scene, rng, frame_idx = preview_scene(*parse_resolution(req.resolution)), np.random.default_rng(7), 0
        for pass_no in range(settings["passes"]):
            # A second pass (two-stage models) refines the same picture and counts its own steps from 1.
            total = base_total if pass_no == 0 else max(2, base_total // 3)
            for step in range(1, total + 1):
                check_cancel()
                # latent frames at the relay's 10 fps inside each step, converging on the scene
                subs = max(1, round(step_s * config.LATENT_PREVIEW_FPS)) if settings["latents"] else 1
                for i in range(subs):
                    await asyncio.sleep(step_s / subs)
                    check_cancel()
                    if settings["latents"]:
                        share = ((step - 1) + (i + 1) / subs) / total
                        progress = share if pass_no == 0 else 0.9 + 0.1 * share
                        webp = await asyncio.to_thread(preview_webp, scene, progress, rng)
                        await broadcast_bytes(frame_packet(job_id, step, frame_idx, webp))
                        frame_idx += 1
                await emit_progress(job_id, step, total, "denoising", "Denoising", pass_no, step_s)
        if settings["phases"]:
            # then the VAE decodes tile by tile, counting from 1 again
            for tile in range(1, DECODE_TILES + 1):
                await asyncio.sleep(DECODE_TILE_S)
                check_cancel()
                await emit_progress(job_id, tile, DECODE_TILES, "decoding_vae", "VAE tiles", -1, DECODE_TILE_S)
        result = await asyncio.to_thread(fabricate, job_id, kind, req)
        await broadcast({"event": "job_completed", "job_id": job_id, "result": result})
    except JobCancelled:
        await broadcast({"event": "job_cancelled", "job_id": job_id, "cancel_latency_ms": 1.0,
                         "status": "cancelled"})
    except Exception as exc:                           # a stub failure must still release the lock
        await broadcast({"event": "job_failed", "job_id": job_id, "error": f"{type(exc).__name__}: {exc}"})
    finally:
        active["job"] = None
        active["cancel"] = None


@app.post("/api/v1/cancel")
async def cancel(req: gateway.CancelRequest):
    """The studio's Stop: the same shape as the gateway's answer, without a worker to flag."""
    if active["job"] is None or (req.job_id and req.job_id != active["job"]):
        raise HTTPException(status_code=404, detail=f"unknown job_id {req.job_id}")
    flag = active.get("cancel") or asyncio.Event()
    active["cancel"] = flag
    flag.set()
    await broadcast({"event": "cancel_ack", "job_id": active["job"], "flag_set_ms": 1.0})
    return {"status": "cancelled", "job_id": active["job"], "latency_ms": 1.0, "flag_set_ms": 1.0}


@app.get("/api/v1/families")
async def list_families():
    """The gateway's own census of families (each one's steps, guidance, solver, modes), answered by the gateway's function over the stub's
    catalogue: the page reads a family's own recipe from it (the Steps row, the Mode row, what a control may offer)."""
    return await gateway.list_families()


@app.get("/api/v1/models")
async def list_models():
    return {"models": catalogue(), "ckpts_dir": str(config.CKPTS_DIR)}


@app.get("/api/v1/system/health")
async def system_health(card: bool = False):
    """The same shape as the gateway's health, without a worker: the studio polls this every few seconds
    and previously logged a 404 each time, which drowned the console on stub runs. `?card=1` is the top bar's read of the
    card; it is answered only when the stub was started with --card, and then with a stand-in reading."""
    named = settings["card"]
    health = {
        "status": "ok",
        "backend_uptime_s": round(0.0, 1),
        "gpu": "stub",
        "engine_kind": "python_worker",
        "vram_dedicated_used_mb": 0,
        "vram_shared_mb": 0,
        "hardware_lock": "free",
        "worker_pid": None,
        "active_job_id": active["job"],
        "hardware": ({"vendor": "NVIDIA", "backend": "cuda", "device": named,
                      "total_vram_mb": STUB_CARD_TOTAL_MB, "vram_cap_mb": STUB_CARD_TOTAL_MB,
                      "attention_modes": ["auto", "veda", "flash", "sage", "sdpa"]} if named else
                     {"vendor": "AMD", "backend": "rocm", "device": "AMD Radeon RX 7900 XTX",
                      "total_vram_mb": config.VRAM_DEDICATED_CAP_MB,
                      "vram_cap_mb": config.VRAM_DEDICATED_CAP_MB,
                      "attention_modes": ["auto", "veda", "flash", "sage", "sdpa"]}),
        "limits": {"vram_dedicated_cap_mb": config.VRAM_DEDICATED_CAP_MB,
                   "vram_shared_limit_mb": config.VRAM_SHARED_LIMIT_MB,
                   "vram_shared_floor_mb": config.VRAM_SHARED_FLOOR_MB,
                   "vram_shared_accounting": "pinned",
                   "vram_shared_allowance_mb": config.VRAM_SHARED_RUNTIME_ALLOWANCE_MB,
                   "memory_profile": config.MEMORY_PROFILE,
                   "memory_profiles": list(config.MEMORY_PROFILES),
                   "attention": config.attention_mode(),
                   "attention_modes": list(config.ATTENTION_MODES),
                   "cancel_latency_budget_ms": config.CANCEL_LATENCY_BUDGET_MS},
    }
    if card and named:
        free = STUB_CARD_TOTAL_MB - STUB_CARD_USED_MB
        health["card"] = {"source": "stub (stand-in, no driver asked)", "total_mb": STUB_CARD_TOTAL_MB, "used_mb": STUB_CARD_USED_MB,
                          "free_mb": free, "engine_mb": 0, "worker_mb": None, "reclaimable_mb": 0, "others_mb": STUB_CARD_USED_MB,
                          "headroom_mb": STUB_CARD_HEADROOM_MB, "budget_mb": free - STUB_CARD_HEADROOM_MB}
    return health


STUB_MARKER = "/outputs/stub/"


def stub_picture(ref: str) -> str:
    """The stub serves what it fabricated from Temp/stub_outputs at /outputs/stub/, while the real gateway only
    reads /outputs/ from its own outputs folder: hand the real checks such a picture as the picture itself."""
    path = ref.split("?", 1)[0]
    if STUB_MARKER in path and (path.startswith("/") or path.lower().startswith("http")):
        file = (OUT_DIR / path.split(STUB_MARKER, 1)[1]).resolve()
        if file.parent == OUT_DIR.resolve() and file.is_file():
            return "data:image/png;base64," + base64.b64encode(file.read_bytes()).decode()
    return ref


@app.post("/api/v1/generate")
async def generate(req: gateway.GenerateRequest):
    demo = next((m for m in DEMO_MODELS if settings["demo"] and m["model_id"] == req.model_id), None)
    entry = demo or gateway._runnable_entry(req.model_id)      # the gateway's own 501 refusal
    if req.mask_png or req.base_image_url:
        req.base_image_url = stub_picture(req.base_image_url or "") or None
        await asyncio.to_thread(gateway.check_inpaint, req, entry)     # the gateway's own 422 / 501 refusals
    if active["job"] is not None:
        raise HTTPException(status_code=409, detail=f"a job is already running ({active['job']})")
    job_id = "stub_" + uuid.uuid4().hex[:8]
    active["job"] = job_id
    recorded.append({"job_id": job_id, **req.model_dump()})
    asyncio.create_task(run_job(job_id, req, entry["kind"] if entry else None))
    return {"job_id": job_id, "status": "queued"}


UPSCALE_TILE_CORE = 576          # the real fast upscaler's tile (640) minus its two 32 px margins
UPSCALE_TILE_S = 0.15
UPSCALE_FRAME_S = 0.05
finished: dict[str, dict] = {}


def load_upscale_input(req, image_path: str | None) -> Image.Image:
    """The picture a fast4x request names: inline (base64 or data URL), a stub output, or a file under outputs/."""
    if req.image_b64:
        payload = req.image_b64.split(",", 1)[1] if req.image_b64.startswith("data:") else req.image_b64
        return Image.open(io.BytesIO(base64.b64decode(payload)))
    source = image_path or ""
    if source.startswith("/outputs/stub/"):
        return Image.open(OUT_DIR / source[len("/outputs/stub/"):])
    if source.startswith("/outputs/"):
        return Image.open(config.OUTPUTS_ROOT / source[len("/outputs/"):])
    return Image.open(source)


def stub_clip_path(url: str | None) -> str | None:
    """The stub keeps its clips in its own folder, which the gateway's planning does not look in: give it a path."""
    if url and url.startswith("/outputs/stub/"):
        path = (OUT_DIR / url[len("/outputs/stub/"):]).resolve()
        if OUT_DIR.resolve() in path.parents and path.is_file():
            return str(path)
    return None


def upscale_clip(source: str, out_path: Path, scale: float) -> tuple[int, int, int, float]:
    """Resize a stub clip with ffmpeg (Lanczos stands in for the network): ``(width, height, frames, fps)`` of the result."""
    shape = exporter.probe_video(Path(source))
    frames = sum(1 for _ in exporter.decode_video_frames(Path(source)))
    scale = min(scale, 4096 / max(shape["width"], shape["height"]))   # engine/mosr.MAX_VIDEO_EDGE
    if scale <= 1.0:
        raise ValueError("the picture is already at the size limit (4096 px on the longest edge)")
    out_w, out_h = max(2, round(shape["width"] * scale) // 2 * 2), max(2, round(shape["height"] * scale) // 2 * 2)
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", source, "-vf", f"scale={out_w}:{out_h}:flags=lanczos",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_path)], check=True, capture_output=True)
    return out_w, out_h, frames, shape["fps"] or 12.0


async def run_upscale(job_id: str, req, image_path: str | None, clip_path: str | None = None) -> None:
    """A fast4x job as the worker reports it: tiles (a still) or frames (a clip) counted as steps, then a PNG or an
    mp4 at the asked size (Lanczos stands in for the network; the size rules, progress and result shape are the real ones)."""
    try:
        await asyncio.sleep(0.2 + settings["load_s"])
        await broadcast({"event": "job_started", "job_id": job_id, "kind": "upscale"})
        if clip_path is not None:
            name = f"{job_id}.mp4"
            out_w, out_h, frames, fps = await asyncio.to_thread(upscale_clip, clip_path, OUT_DIR / name, req.scale or 4.0)
            for frame in range(1, frames + 1):
                await asyncio.sleep(UPSCALE_FRAME_S)
                await emit_progress(job_id, frame, frames, "denoising", "Upscaling", 0, UPSCALE_FRAME_S)
            result = {"video_url": f"/outputs/stub/{name}", "codec": "h264", "frames": frames, "fps": fps,
                      "width": out_w, "height": out_h, "mode": "fast4x", "scale": req.scale or 4.0, "family": "fast_4x_upscale"}
            finished[job_id] = {"result": result}
            await broadcast({"event": "job_completed", "job_id": job_id, "result": result})
            return
        image = await asyncio.to_thread(load_upscale_input, req, image_path)
        width, height = image.size
        scale = min(req.scale or 4.0, 8192 / max(width, height))      # engine/mosr.fit_scale
        if scale <= 1.0:
            raise ValueError("the picture is already at the size limit (8192 px on the longest edge)")
        out_w, out_h = max(1, round(width * scale)), max(1, round(height * scale))
        tiles = -(-width // UPSCALE_TILE_CORE) * -(-height // UPSCALE_TILE_CORE)
        for tile in range(1, tiles + 1):
            await asyncio.sleep(UPSCALE_TILE_S)
            await emit_progress(job_id, tile, tiles, "denoising", "Upscaling", 0, UPSCALE_TILE_S)
        name = f"{job_id}.png"
        await asyncio.to_thread(lambda: image.convert("RGBA" if "A" in image.getbands() else "RGB")
                                .resize((out_w, out_h), Image.LANCZOS).save(OUT_DIR / name, "PNG", compress_level=1))
        result = {"image_url": f"/outputs/stub/{name}", "video_url": f"/outputs/stub/{name}", "codec": "png", "frames": 1,
                  "fps": 0.0, "width": out_w, "height": out_h, "mode": "fast4x", "scale": req.scale or 4.0,
                  "family": "fast_4x_upscale"}
        finished[job_id] = {"result": result}
        await broadcast({"event": "job_completed", "job_id": job_id, "result": result})
    except Exception as exc:                           # a stub failure must still release the lock
        await broadcast({"event": "job_failed", "job_id": job_id, "error": f"{type(exc).__name__}: {exc}"})
    finally:
        active["job"] = None


@app.post("/api/v1/upscale")
async def upscale(req: gateway.UpscaleRequest):
    """The gateway's own request model and planning (422/404 answers included); fast4x stills and mp4 clips only."""
    local = stub_clip_path(req.input_url)
    if local:
        req = req.model_copy(update={"input_url": local})
    input_path, image_path = gateway.plan_upscale(req, finished.get(req.job_id) if req.job_id else None)
    if req.mode != "fast4x" or (input_path is not None and (FFMPEG is None or not input_path.lower().endswith(".mp4"))):
        raise HTTPException(status_code=501, detail="the stub fabricates fast4x stills and mp4 clips only")
    if active["job"] is not None:
        raise HTTPException(status_code=409, detail=f"a job is already running ({active['job']})")
    job_id = "stub_up_" + uuid.uuid4().hex[:8]
    active["job"] = job_id
    shown = req.model_dump()
    if shown.get("image_b64"):
        shown["image_b64"] = f"<{len(shown['image_b64'])} chars>"
    shown["source_job_id"] = shown.pop("job_id")               # the request's own job_id names the job it enlarges
    recorded.append({"job_id": job_id, "endpoint": "upscale", **shown, "image_path": image_path})
    asyncio.create_task(run_upscale(job_id, req, image_path, input_path))
    return {"job_id": job_id, "status": "queued", "mode": req.mode}


@app.get("/__stub/requests")
async def stub_requests():
    return recorded


@app.get("/outputs/stub/{name}")
async def stub_output(name: str):
    path = (OUT_DIR / name).resolve()
    if OUT_DIR.resolve() not in path.parents or not path.is_file():
        raise HTTPException(status_code=404, detail="not found")
    return FileResponse(path)


@app.websocket("/ws/live")
async def ws_live(ws: WebSocket):
    await ws.accept()
    clients.add(ws)
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        clients.discard(ws)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=31100)
    parser.add_argument("--step-ms", type=int, default=300, help="delay per scripted step")
    parser.add_argument("--no-demo", action="store_true", help="list only the real catalogue (no demo_* checkpoint)")
    parser.add_argument("--no-latents", action="store_true", help="send no latent preview frames (placeholder path)")
    parser.add_argument("--load-ms", type=int, default=0, help="extra delay before the first step (model load)")
    parser.add_argument("--passes", type=int, default=2,
                        help="denoising passes (2 = a two-stage model whose second pass counts its steps again from 1)")
    parser.add_argument("--no-phases", action="store_true",
                        help="report denoising steps only (no loading layers, no VAE tiles)")
    parser.add_argument("--prompt-plus-fails", action="store_true",
                        help="Prompt+ cannot run: the job renders with the original prompt and reports why")
    parser.add_argument("--core", action="store_true",
                        help="route as a gateway with a core connected on the CUDA card (needs --card for the card's name)")
    parser.add_argument("--card", default=None, metavar="NAME",
                        help='name an NVIDIA card (for example "NVIDIA GeForce RTX 5070 Ti") and answer the top bar\'s ?card=1 read '
                             "with a stand-in reading, so the free-memory label can be looked at without a GPU")
    args = parser.parse_args()
    settings["step_s"] = args.step_ms / 1000.0
    settings["demo"] = not args.no_demo
    settings["latents"] = not args.no_latents
    settings["load_s"] = args.load_ms / 1000.0
    settings["passes"] = max(1, args.passes)
    settings["phases"] = not args.no_phases
    settings["prompt_plus_fails"] = args.prompt_plus_fails
    settings["card"] = args.card
    if args.core:
        if not args.card:
            parser.error("--core needs --card NAME: the routes are read for that card")
        print(f"core connected on {args.card}: {connect_stub_core(args.card)} capabilities declared", flush=True)
    print(f"UI stub gateway on http://127.0.0.1:{args.port}  (no GPU, no worker, no torch)", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()

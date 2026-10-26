"""UI stub gateway: exercise the Studio UI with no GPU, no worker and no torch.

It stands in for the gateway on port 31100 (where the Vite dev server proxies):

* GET  /api/v1/models      the real catalogue (same code as the gateway), so kinds, capabilities and
                           "no pipeline yet" flags are exactly what the UI will see in production, plus
                           one synthetic image checkpoint (demo_image_ready, Prompt+ and RGBA "ready")
                           so the enabled paths can be tried (--no-demo hides it)
* POST /api/v1/generate    validated with the gateway's own GenerateRequest and its 501 refusal for
                           checkpoints without a pipeline; answers {"job_id", "status": "queued"}
* WS   /ws/live            scripted job: job_started -> step_progress x steps -> job_completed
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
import json
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

import uvicorn                                        # noqa: E402
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect   # noqa: E402
from fastapi.responses import FileResponse            # noqa: E402
from PIL import Image, ImageDraw, ImageFont           # noqa: E402

from app import config                                # noqa: E402
from app import main as gateway                       # noqa: E402  real request model + catalogue

assert "torch" not in sys.modules, "the stub must stay GPU-free"

OUT_DIR = ROOT / "Temp" / "stub_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FFMPEG = shutil.which("ffmpeg")

app = FastAPI(title="Zethus UI stub gateway")
clients: set[WebSocket] = set()
recorded: list[dict] = []
active: dict = {"job": None}
settings = {"step_s": 0.3, "demo": True}

# Synthetic checkpoints (never on disk) so the enabled paths can be exercised: every real image
# checkpoint is still "pending", so Prompt+ and RGBA would otherwise only ever show disabled.
DEMO_MODELS = [{
    "model_id": "demo_image_ready", "file": "demo_image_ready.safetensors",
    "relative_path": "demo_img/demo_image_ready.safetensors", "family": "demo_img",
    "quant": "int8_convrot", "size_gb": 1.0, "kind": "image", "engine_family": "demo", "runnable": True,
    "features": {"prompt_enhancer": "ready", "rgba": "ready"},
}]


def catalogue() -> list[dict]:
    return gateway._discover_models() + (DEMO_MODELS if settings["demo"] else [])


async def broadcast(event: dict) -> None:
    for ws in list(clients):
        try:
            await ws.send_text(json.dumps(event))
        except Exception:
            clients.discard(ws)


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


def fabricate(job_id: str, kind: str | None, req) -> dict:
    width, height = parse_resolution(req.resolution)
    if kind == "image":
        name = fabricate_image(job_id, width, height, req.prompt, req.rgba)
        return {"image_url": f"/outputs/stub/{name}", "codec": "png", "frames": 1, "width": width, "height": height,
                "features": {"prompt_enhancer_applied": False, "rgba_applied": req.rgba, "notes": []}}
    name = fabricate_clip(job_id, width, height)
    return {"video_url": f"/outputs/stub/{name}" if name else None, "codec": "h264", "frames": 18, "fps": 12,
            "width": width, "height": height}


async def run_job(job_id: str, req, kind: str | None) -> None:
    try:
        await asyncio.sleep(0.2)
        await broadcast({"event": "job_started", "job_id": job_id, "kind": "generate"})
        total = max(1, req.steps)
        step_s = settings["step_s"]
        for step in range(1, total + 1):
            await asyncio.sleep(step_s)
            await broadcast({"event": "step_progress", "job_id": job_id, "step": step, "total_steps": total,
                             "step_time_s": step_s, "eta_seconds": round((total - step) * step_s, 2),
                             "tflops_sustained": 0.0, "vram_dedicated_mb": 0.0, "vram_shared_mb": 0.0})
        result = await asyncio.to_thread(fabricate, job_id, kind, req)
        await broadcast({"event": "job_completed", "job_id": job_id, "result": result})
    except Exception as exc:                           # a stub failure must still release the lock
        await broadcast({"event": "job_failed", "job_id": job_id, "error": f"{type(exc).__name__}: {exc}"})
    finally:
        active["job"] = None


@app.get("/api/v1/models")
async def list_models():
    return {"models": catalogue(), "ckpts_dir": str(config.CKPTS_DIR)}


@app.post("/api/v1/generate")
async def generate(req: gateway.GenerateRequest):
    demo = next((m for m in DEMO_MODELS if settings["demo"] and m["model_id"] == req.model_id), None)
    entry = demo or gateway._runnable_entry(req.model_id)      # the gateway's own 501 refusal
    if active["job"] is not None:
        raise HTTPException(status_code=409, detail=f"a job is already running ({active['job']})")
    job_id = "stub_" + uuid.uuid4().hex[:8]
    active["job"] = job_id
    recorded.append({"job_id": job_id, **req.model_dump()})
    asyncio.create_task(run_job(job_id, req, entry["kind"] if entry else None))
    return {"job_id": job_id, "status": "queued"}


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
    args = parser.parse_args()
    settings["step_s"] = args.step_ms / 1000.0
    settings["demo"] = not args.no_demo
    print(f"UI stub gateway on http://127.0.0.1:{args.port}  (no GPU, no worker, no torch)", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()

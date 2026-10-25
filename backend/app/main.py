"""Zethus API Gateway — FastAPI application entry point.

Responsibilities (ZETHUS_ARCHITECTURE_SPEC section 1):

* REST routing: ``/api/v1/system/health``, ``/api/v1/models``, ``/api/v1/presets``,
  ``/api/v1/generate``, ``/api/v1/cancel``
* WebSocket hub at ``/ws/live`` (JSON telemetry + 10 fps binary latent frames)
* Concurrency gatekeeping: exactly one engine worker subprocess, one active job
  (AGENTS.md Rule 1), orphan watchdog at startup

This process never imports torch: all silicon work happens in the spawned
``app.engine.worker`` process, which is why heavy imports there are deferred and
why the gateway reads GPU state from the worker's telemetry, not from CUDA.

Run (from ``backend/``):  ``uvicorn app.main:app --host 127.0.0.1 --port 31100``
or ``run-backend.bat``. The port default lives in ``app.config`` (ZETHUS_PORT to override).
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import multiprocessing as mp
import os
import sys
import time
import uuid

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import config
from .engine.worker import ZethusHardwareLock, entry as worker_entry, kill_orphan_workers
from .ws.telemetry import TelemetryHub

# the spawn context re-imports `app...` in the child: make the backend root importable
# no matter which directory the server was started from.
_BACKEND_ROOT = str(config.BACKEND_ROOT)
if _BACKEND_ROOT not in sys.path:
    sys.path.insert(0, _BACKEND_ROOT)

# checkpoints that are auxiliary assets rather than generative models
_AUX_MARKERS = ("vae", "wav2vec", "upscale", "align", "clip", "tokenizer", "embeddings", "depth", "det_")

_QUANT_PATTERNS = (
    ("NVFP4-HQ", ("nvfp4",)),
    ("int8_convrot", ("int8_convrot", "convrot")),
    ("Q6_K", ("q6_k",)),
    ("Q8_0", ("q8_0",)),
    ("Q4_K_M", ("q4_k_m",)),
    ("bf16", ("bf16",)),
)


def _quant_of(name: str) -> str:
    low = name.lower()
    for quant, markers in _QUANT_PATTERNS:
        if any(m in low for m in markers):
            return quant
    return "bf16"


def _discover_models() -> list[dict]:
    root = config.CKPTS_DIR
    models = []
    if not root.is_dir():
        return models
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        low = path.name.lower()
        if path.suffix.lower() not in (".safetensors", ".gguf") or any(m in low for m in _AUX_MARKERS):
            continue
        try:
            rel_parent = str(path.parent.relative_to(root)).replace("\\", "/")
            family = rel_parent.split("/")[0] if rel_parent != "." else "general"
        except ValueError:
            family = "general"
        models.append({
            "model_id": path.stem,
            "file": path.name,
            "relative_path": str(path.relative_to(root)).replace("\\", "/"),
            "family": family,
            "quant": _quant_of(path.name),
            "size_gb": round(path.stat().st_size / (1024 ** 3), 2),
        })
    return models


def _discover_presets() -> list[dict]:
    presets = []
    for path in sorted((config.APP_ROOT / "presets").glob("*.json")):
        entry = {"preset_id": path.stem, "file": path.name}
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            entry["model_type"] = data.get("model_type") or data.get("model") or data.get("architecture")
            entry["title"] = data.get("title") or path.stem
            entry["defaults"] = {k: data[k] for k in ("num_frames", "frames", "steps", "width", "height", "tea_cache", "attention_mode")
                                 if k in data}
        except (OSError, ValueError):
            entry["error"] = "unreadable"
        presets.append(entry)
    return presets


# -----------------------------------------------------------------------------------------------
class GenerateRequest(BaseModel):
    model_id: str = Field(..., description="checkpoint id from GET /api/v1/models")
    prompt: str = ""
    negative_prompt: str = ""
    steps: int = 8
    resolution: str = "1280x720"
    seed: int | None = 42
    cfg: float = 0.0
    teacache: bool = False
    scratch_mb: int = 512      # step-0 scratchpad size for the engine (internal knob)


class CancelRequest(BaseModel):
    job_id: str


class GatewayState:
    """Everything the endpoints need: worker plumbing, hub, single-job bookkeeping."""

    def __init__(self):
        self.ctx = mp.get_context("spawn")
        self.cmd_q = self.ctx.Queue()
        self.evt_q = self.ctx.Queue()
        self.proc = None
        self.hub = TelemetryHub()
        self.lock = ZethusHardwareLock()
        self.active_job_id: str | None = None
        self.pump_task: asyncio.Task | None = None
        self.watch_task: asyncio.Task | None = None
        self.started_at = time.time()

    # ---- job bookkeeping (single active job, AGENTS.md Rule 1) --------------
    def on_event(self, evt: dict):
        kind = evt.get("event")
        job_id = evt.get("job_id")
        if job_id and job_id == self.active_job_id and kind in ("job_completed", "job_failed", "job_cancelled", "job_rejected", "job_released"):
            self.active_job_id = None

    def worker_alive(self) -> bool:
        return self.proc is not None and self.proc.is_alive()

    async def ensure_worker(self):
        """(Re)spawn the engine worker if it died, so the gateway self-heals."""
        if self.worker_alive():
            return True
        if self.proc is not None:
            with contextlib.suppress(Exception):
                self.proc.join(timeout=2)
        kill_orphan_workers()
        self.proc = self.ctx.Process(target=worker_entry, args=(self.cmd_q, self.evt_q), daemon=True)
        self.proc.start()
        return self.proc.is_alive()

    async def watch_worker(self):
        """Clear the active job when the worker dies unexpectedly (crash => job failed)."""
        while True:
            await asyncio.sleep(1.0)
            if self.proc is not None and not self.proc.is_alive() and self.active_job_id:
                job_id, self.active_job_id = self.active_job_id, None
                await self.hub.broadcast_json({"event": "job_failed", "job_id": job_id,
                                               "error": "engine worker process exited", "ts": time.time()})


state = GatewayState()
state.hub.event_tap = state.on_event


# -----------------------------------------------------------------------------------------------
@contextlib.asynccontextmanager
async def lifespan(app: FastAPI):
    killed = kill_orphan_workers()                       # PRD 5.3: orphan watchdog at startup
    await state.ensure_worker()
    state.pump_task = asyncio.create_task(state.hub.pump(state.evt_q))
    state.watch_task = asyncio.create_task(state.watch_worker())
    if killed:
        await state.hub.broadcast_json({"event": "orphans_killed", "pids": killed})
    yield
    for task in (state.pump_task, state.watch_task):
        if task is not None:
            task.cancel()
    if state.worker_alive():
        state.cmd_q.put({"cmd": "shutdown"})
        state.proc.join(timeout=10)
        if state.proc.is_alive():
            state.proc.terminate()
    state.lock.release()


app = FastAPI(title="Zethus Core Engine", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/v1/system/health")
async def system_health():
    worker_info = state.hub.state.get("worker") or {}
    vram = state.hub.state.get("last_vram") or {}
    return {
        "status": "ok" if state.worker_alive() else "degraded",
        "backend_uptime_s": round(time.time() - state.started_at, 1),
        "gpu": worker_info.get("gpu", "unknown"),
        "rocm_hip": worker_info.get("hip"),
        "torch": worker_info.get("torch"),
        "vram_dedicated_used_mb": vram.get("vram_dedicated_mb"),
        "vram_shared_mb": vram.get("vram_shared_mb"),
        "hardware_lock": state.lock.status(),
        "worker_pid": state.proc.pid if state.proc is not None else None,
        "active_job_id": state.active_job_id,
        "limits": {"vram_dedicated_cap_mb": config.VRAM_DEDICATED_CAP_MB,
                   "vram_shared_limit_mb": config.VRAM_SHARED_LIMIT_MB,
                   "cancel_latency_budget_ms": config.CANCEL_LATENCY_BUDGET_MS},
    }


@app.get("/api/v1/models")
async def list_models():
    return {"models": _discover_models(), "ckpts_dir": str(config.CKPTS_DIR)}


@app.get("/api/v1/presets")
async def list_presets():
    return {"presets": _discover_presets()}


# --- Output gallery (frontend Output Gallery modal) ----------------------------------------------
_MEDIA_SUFFIXES = {
    ".mp4": "video", ".webm": "video", ".mov": "video", ".mkv": "video", ".avi": "video",
    ".png": "image", ".jpg": "image", ".jpeg": "image", ".webp": "image", ".gif": "image",
}


def _discover_outputs() -> list[dict]:
    root = config.OUTPUTS_DIR
    outputs = []
    if not root.is_dir():
        return outputs
    for path in sorted(root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not path.is_file():
            continue
        media_type = _MEDIA_SUFFIXES.get(path.suffix.lower())
        if media_type is None:
            continue
        stat = path.stat()
        outputs.append({
            "name": path.name,
            "type": media_type,
            "size_mb": round(stat.st_size / (1024 ** 2), 2),
            "modified_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(stat.st_mtime)),
            "url": f"/api/v1/outputs/file/{path.name}",
        })
    return outputs


@app.get("/api/v1/outputs")
async def list_outputs():
    return {"outputs": _discover_outputs(), "dir": str(config.OUTPUTS_DIR)}


@app.get("/api/v1/outputs/file/{name}")
async def output_file(name: str):
    # Flat, listing-only serving: names come from _discover_outputs and must stay
    # direct children of the outputs dir (no traversal, no subfolders).
    root = config.OUTPUTS_DIR.resolve()
    path = (root / name).resolve()
    if path.parent != root or not path.is_file() or path.suffix.lower() not in _MEDIA_SUFFIXES:
        raise HTTPException(status_code=404, detail="unknown output file")
    # No filename= argument: that would set Content-Disposition: attachment and
    # break inline playback in the gallery's <video>/<img> elements. Downloads
    # use the anchor `download` attribute instead.
    return FileResponse(path)


@app.post("/api/v1/outputs/open")
async def open_outputs_folder():
    """Open the outputs directory in the host file explorer (gallery shortcut)."""
    import subprocess  # noqa: PLC0415 - OS dispatch stays local to this endpoint
    folder = config.OUTPUTS_DIR
    folder.mkdir(parents=True, exist_ok=True)
    try:
        if sys.platform == "win32":
            os.startfile(str(folder))  # noqa: S606 - trusted local path from config
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(folder)])
        else:
            subprocess.Popen(["xdg-open", str(folder)])
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"could not open folder: {exc}")
    return {"status": "opened", "dir": str(folder)}


@app.post("/api/v1/generate")
async def generate(req: GenerateRequest):
    if not await state.ensure_worker():
        raise HTTPException(status_code=503, detail="engine worker unavailable")
    if state.active_job_id is not None:
        raise HTTPException(status_code=409, detail=f"a job is already running ({state.active_job_id}); "
                                                    "ZethusHardwareLock allows strictly one run at a time")
    job_id = config.JOB_ID_PREFIX + f"{int(time.time() * 1000) % 100000:05d}" + uuid.uuid4().hex[:6]
    state.active_job_id = job_id
    state.cmd_q.put({"cmd": "generate", "sent_at": time.perf_counter(), "job_id": job_id,
                     "model_id": req.model_id, "prompt": req.prompt, "negative_prompt": req.negative_prompt,
                     "steps": req.steps, "resolution": req.resolution, "seed": req.seed, "cfg": req.cfg,
                     "teacache": req.teacache, "scratch_mb": req.scratch_mb})
    return {"job_id": job_id, "status": "queued"}


@app.post("/api/v1/cancel")
async def cancel(req: CancelRequest):
    t0 = time.perf_counter()
    if not state.worker_alive():
        raise HTTPException(status_code=503, detail="engine worker unavailable")
    job = state.hub.job_status.get(req.job_id)
    if job is None and req.job_id != state.active_job_id:
        # hub state fills from worker events, which may not have landed yet for a just-queued
        # job (the worker can spend ~40 s importing torch on a cold ROCm start): the gateway's
        # own active-job record is authoritative until then.
        raise HTTPException(status_code=404, detail=f"unknown job_id {req.job_id}")
    ack_fut = state.hub.prepare_cancel_ack(req.job_id)          # registered before the command is sent
    state.cmd_q.put({"cmd": "cancel", "job_id": req.job_id})
    ack = await state.hub.await_cancel_ack(ack_fut, timeout=1.0)
    latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    if ack is None:
        return {"status": "cancel_sent", "job_id": req.job_id, "latency_ms": latency_ms}
    return {"status": "cancelled", "job_id": req.job_id, "latency_ms": latency_ms,
            "flag_set_ms": ack.get("flag_set_ms")}


@app.get("/api/v1/jobs/{job_id}")
async def job_detail(job_id: str):
    job = state.hub.job_status.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"unknown job_id {job_id}")
    return job


@app.websocket(config.WS_PATH)
async def ws_live(ws: WebSocket):
    q = await state.hub.connect(ws)
    pump_forward = asyncio.create_task(state.hub.client_loop(ws, q))
    try:
        while True:
            msg = await ws.receive()                            # client -> engine commands (e.g. cancel)
            if msg.get("type") == "websocket.disconnect":
                break
            if msg.get("text"):
                with contextlib.suppress(ValueError):
                    data = json.loads(msg["text"])
                    if data.get("cmd") == "cancel" and data.get("job_id"):
                        state.cmd_q.put({"cmd": "cancel", "job_id": data["job_id"]})
                    elif data.get("cmd") == "ping":
                        await state.hub.broadcast_json({"event": "pong", "nonce": data.get("nonce")})
    except WebSocketDisconnect:
        pass
    finally:
        pump_forward.cancel()
        state.hub.disconnect(ws)

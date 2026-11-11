"""Zethus WebSocket hub: JSON telemetry broadcast + 10 fps binary latent relay.

Two packet classes flow over ``/ws/live`` (PRD 6.2):

* **Text frames** — JSON telemetry: ``step_progress`` packets (step timing, ETA,
  TFLOP/s, VRAM), job lifecycle events (``job_started`` / ``job_cancelled`` /
  ``job_completed`` / ``job_failed``), VRAM guard samples and benchmark
  progress.
* **Binary frames** — latent preview images with the 8-byte header:
  ``[0..3]`` job_id hash (uint32 LE, CRC32), ``[4..5]`` step (uint16 LE),
  ``[6..7]`` frame index within the video sequence (uint16 LE), followed by
  256x256 WebP (quality 75) bytes.

The hub is fed by the engine worker's multiprocessing event queue (see
``app.engine.worker``); ``TelemetryHub.pump`` bridges that blocking queue into
per-client asyncio queues. Per-client queues are bounded and drop-oldest, so a
stalled Studio tab can never back-pressure the GPU side.

Torch-free: the worker hands over detached CPU tensors / bytes only.
"""
from __future__ import annotations

import asyncio
import json
import logging
import queue as _queue
import re
import time

from fastapi import WebSocket

from .. import config
from ..engine.preview import encode_latent_webp, frame_packet, job_id_hash   # shared framing, torch/fastapi-free

logger = logging.getLogger(__name__)   # Z-306: the pump's except used an undefined name, so one failed ingest ended the pump

__all__ = ["TelemetryHub", "encode_latent_webp", "frame_packet", "job_id_hash"]

_TIMEOUT = object()          # queue.get timeout: keep pumping, the worker is just quiet

# Progress-relevant events are forwarded verbatim to Studio; this is also the
# allow-list for what a client may see before any job starts.
# ``model_loaded`` is the one event that is stamped after the pipeline's memory manager exists
# (worker.py: ``memory_manager`` = the per-model budgets it applied), so it is the stamp a receipt
# has to lift (run_generation_test.py prefers it over ``job_started``'s, which on a cold worker is
# read before any manager exists: ``budgets_by_model = {}``), and it is the event the HUD's model
# badge reads (frontend useEngineStore.readModelState). It was missing from this list since the
# first commit, so neither ever saw it (Z-186 section 2.7, the 10:30 cold-worker receipt).
# Z-375: the codes the gateway publishes beside the worker's words, so a banner need not match prose. The core-disconnect
# patterns are the narrow ones (a lost channel, an unreachable core), not the Studio's wider `coreDisconnect.ts` list: a
# refusal that merely names "native core" (an over-ceiling decode) is not a disconnect and must not be coded as one.
CORE_DISCONNECT_CODE = "NATIVE_CORE_DISCONNECTED"
HARDWARE_LOCK_CODE = "HARDWARE_LOCK_HELD"
_CORE_DISCONNECT_WORDS = re.compile(
    r"peer closed the channel|NativeCoreUnavailable|core (?:disconnected|unavailable|not connected|is down)", re.I)
_LOCK_HELD_WORDS = re.compile(r"hardware lock held", re.I)


def failure_code(evt: dict) -> str | None:
    """The code for a terminal failure the gateway can name, or None. An event that already carries a code keeps it."""
    kind = evt.get("event")
    if kind == "job_failed" and _CORE_DISCONNECT_WORDS.search(str(evt.get("error") or "")):
        return CORE_DISCONNECT_CODE
    if kind == "job_rejected" and _LOCK_HELD_WORDS.search(str(evt.get("reason") or evt.get("error") or "")):
        return HARDWARE_LOCK_CODE
    return None


STAGES_KEPT = 8                                         # Z-463: a Prompt+ call names three or four; a cap keeps a chatty job from growing it
_BEAT_SUFFIX = re.compile(r"\s*\(still working, \d+ s\)\s*$")

_TELEMETRY_EVENTS = frozenset({
    "worker_ready", "settings_queued", "settings_applied",
    "worker_stopping", "worker_stopped", "worker_error",
    "model_loaded", "idle_unload", "worker_idle_exit", "manual_unload",
    "job_started", "job_completed", "job_failed", "job_cancelled", "job_rejected", "job_released",
    # Z-728: the dispatch's own route decision reaches the socket live (the engine emits it before the
    # core handoff), so the Studio and agents see which route a job took without reading receipts.
    "route_selected",
    "step_progress", "vram", "vram_violation", "bench_progress", "pong", "orphans_killed", "cancel_ack",
    # Z-463: a Prompt+ call's own words reach the socket: the id announcement (`enhance_started`) and every stage the worker names, the
    # heartbeat's beats included (`stage_changed`). Live only: the hub keeps no copy for a client that connects later (the snapshot
    # carries job records, not stages), so a late socket is never shown a stale stage.
    "stage_changed", "enhance_started",
})


class TelemetryHub:
    """Fan-out of worker events to every connected Studio WebSocket."""

    # Z-387: the last thing each job told us, so a caller can wait for PROGRESS instead of counting
    # seconds at the job. The enhancer's first stage is a Triton compile that took about six minutes
    # on the owner's first click while the gateway gave up at 120 s - a job that keeps reporting is a
    # job that is still answering.
    _PROGRESS_KEEP = 32

    def job_stages(self, job_id: str) -> list[str]:
        """Z-463: the distinct stages the job named, in the order it named them (at most STAGES_KEPT), or []."""
        return list(self._job_stages.get(job_id) or [])

    def job_progress(self, job_id: str) -> dict:
        """{"at": monotonic when the last event arrived, "stage": the last stage text} or {}."""
        return dict(self._job_progress.get(job_id) or {})

    def _note_progress(self, evt: dict) -> None:
        job_id = evt.get("job_id") if isinstance(evt, dict) else None
        if not job_id:
            return
        stage = evt.get("stage") or evt.get("title") or evt.get("event") or ""
        named = evt.get("stage") or evt.get("title")
        if named:                                      # an event with no stage text (a vram reading) names no stage
            trail = self._job_stages.setdefault(job_id, [])
            words = _BEAT_SUFFIX.sub("", str(named))[:200]   # a heartbeat repeats the stage with "(still working, N s)": the same stage
            if words and words not in trail and len(trail) < STAGES_KEPT:
                trail.append(words)
            while len(self._job_stages) > self._PROGRESS_KEEP:
                self._job_stages.pop(next(iter(self._job_stages)))
        self._job_progress[job_id] = {"at": time.monotonic(), "stage": str(stage)[:200],
                                      "event": str(evt.get("event") or "")}
        while len(self._job_progress) > self._PROGRESS_KEEP:
            self._job_progress.pop(next(iter(self._job_progress)))
        # the wait polls once a second, so an event needs no signal to wake it - only a fresh `at`

    async def await_progress(self, job_id: str, fut, idle_s: float = 90.0,
                             ceiling_s: float = 900.0) -> dict:
        """Await a result future, refreshing an idle clock on every event for this job.

        Three ways this ends, and only one of them is a timeout:
        the result arrives (returned), the job goes silent for `idle_s` (RuntimeError with the last
        stage), or the whole call passes `ceiling_s` (RuntimeError at the ceiling)."""
        started = time.monotonic()
        deadline = started + ceiling_s
        while True:
            try:
                return await asyncio.wait_for(asyncio.shield(fut), timeout=1.0)
            except asyncio.TimeoutError:
                pass
            now = time.monotonic()
            last = float((self._job_progress.get(job_id) or {}).get("at") or started)
            stage = (self._job_progress.get(job_id) or {}).get("stage") or "no stage yet"
            if now - last >= idle_s:
                raise RuntimeError(f"no progress for {idle_s:.0f} s; last stage: {stage}")
            if now >= deadline:
                raise RuntimeError(f"still running after {ceiling_s:.0f} s; last stage: {stage}")

    def __init__(self, max_queue: int = 128):
        # Z-387: the last thing each job told us, so a caller can wait for progress rather than seconds
        self._job_progress: dict[str, dict] = {}
        self._job_stages: dict[str, list[str]] = {}    # Z-463: the stages a job named, first STAGES_KEPT distinct ones, in order
        self._clients: dict[WebSocket, asyncio.Queue] = {}
        self._max_queue = max_queue
        self.state: dict = {"worker": None, "last_vram": None, "last_job": None}
        self.job_status: dict[str, dict] = {}          # job_id -> latest lifecycle record
        self._pending_cancel_acks: dict[str, asyncio.Future] = {}
        self._pending_unload_acks: list[asyncio.Future] = []
        self.event_tap = None                          # optional callback(evt) invoked on every worker event

    # ---- client registry ---------------------------------------------------
    async def connect(self, ws: WebSocket):
        await ws.accept()
        q: asyncio.Queue = asyncio.Queue(maxsize=self._max_queue)
        self._clients[ws] = q
        # bring the new client up to date with the cached snapshot
        now = time.time()
        jobs = []
        for rec in list(self.job_status.values())[-8:]:
            rec = dict(rec)                               # Z-375: a running job says how long it has run (the step is on the record)
            if rec.get("status") == "running" and rec.get("started_ts"):
                rec["elapsed_s"] = round(max(0.0, now - float(rec["started_ts"])), 1)
            jobs.append(rec)
        snapshot = {"event": "snapshot", "worker": self.state["worker"], "vram": self.state["last_vram"], "jobs": jobs}
        await self._send_json(ws, snapshot)
        return q

    def disconnect(self, ws: WebSocket):
        self._clients.pop(ws, None)

    # ---- outbound ----------------------------------------------------------
    async def _send_json(self, ws: WebSocket, payload: dict):
        try:
            await ws.send_text(json.dumps(payload, default=str))
        except Exception:
            self.disconnect(ws)

    def _enqueue(self, ws: WebSocket, item):
        q = self._clients.get(ws)
        if q is None:
            return
        try:
            q.put_nowait(item)
        except asyncio.QueueFull:                       # slow client: drop the oldest, keep the freshest
            try:
                q.get_nowait()
                q.put_nowait(item)
            except (asyncio.QueueEmpty, asyncio.QueueFull):
                pass

    async def broadcast_json(self, payload: dict):
        for ws in list(self._clients):
            self._enqueue(ws, ("text", payload))

    async def broadcast_frame(self, job_id: str, step: int, frame_idx: int, webp: bytes):
        packet = frame_packet(job_id, step, frame_idx, webp)
        for ws in list(self._clients):
            self._enqueue(ws, ("bytes", packet))

    async def client_loop(self, ws: WebSocket, q: asyncio.Queue):
        """Drain one client's outbound queue onto its socket."""
        while True:
            kind, payload = await q.get()
            if kind == "text":
                await self._send_json(ws, payload)
            else:
                try:
                    await ws.send_bytes(payload)
                except Exception:
                    self.disconnect(ws)
                    return

    # ---- worker event bridge ----------------------------------------------
    def _record(self, evt: dict):
        """Maintain the hub's cached state from worker lifecycle events."""
        kind = evt.get("event")
        if kind == "worker_ready":
            self.state["worker"] = evt
        elif kind == "job_started":
            # job_started carries the same describe_gpu block as worker_ready, plus the
            # settings the job starts under: refreshing here keeps health and the settings
            # endpoint honest instead of serving the boot-time snapshot forever (Z-082)
            worker = dict(self.state.get("worker") or {})
            worker.update({k: v for k, v in evt.items()
                           if k not in ("event", "job_id", "dispatch_ms", "kind", "ts")})
            self.state["worker"] = worker
        elif kind == "settings_applied":
            worker = dict(self.state.get("worker") or {})
            worker["settings"] = evt.get("settings") or worker.get("settings")
            self.state["worker"] = worker
        elif kind in ("vram", "step_progress") and "vram_dedicated_mb" in evt:
            # two honest figures (Z-089): the runtime's own view and the OS commit the
            # lease reads; the effective one is the larger, which is what the guard judges
            runtime_mb = evt.get("vram_dedicated_mb")
            os_mb = evt.get("vram_dedicated_os_mb")
            if evt.get("vram_dedicated_os_sampled") is False:
                os_mb = None            # a 0.0 the counter never produced is not a reading
            previous = self.state.get("last_vram") or {}
            if os_mb is not None:
                source, age = "live", 0.0
            elif previous.get("vram_dedicated_os_mb") is not None:
                # never silently revert to the optimistic runtime view (QA 6c67ec1):
                # carry the last OS reading forward, named and aged
                os_mb = previous.get("vram_dedicated_os_mb")
                source = "last_sample"
                age = max(0.0, float(evt.get("ts") or 0.0) - float(previous.get("ts") or 0.0))
            else:
                source, age = "unavailable", None
            effective = max(v for v in (runtime_mb, os_mb) if v is not None) \
                if (runtime_mb is not None or os_mb is not None) else None
            self.state["last_vram"] = {"vram_dedicated_mb": runtime_mb,
                                       "vram_dedicated_os_mb": os_mb,
                                       "vram_dedicated_os_source": source,
                                       "vram_dedicated_os_age_s": (round(age, 1)
                                                                   if age is not None else None),
                                       "vram_dedicated_effective_mb": effective,
                                       "vram_shared_mb": evt.get("vram_shared_mb"), "ts": evt.get("ts")}
        if "job_id" in evt:
            job_id = evt["job_id"]
            record = self.job_status.setdefault(job_id, {"job_id": job_id})
            if kind in ("job_started", "step_progress", "job_completed", "job_cancelled", "job_failed", "job_rejected"):
                record.update({"status": {"job_started": "running", "step_progress": "running",
                                          "job_completed": "completed", "job_cancelled": "cancelled",
                                          "job_failed": "failed", "job_rejected": "rejected"}[kind],
                               "event": kind, "ts": evt.get("ts")})
                if kind == "job_started":                 # Z-375: when it began, and a marker a restart can read
                    record["started_ts"] = evt.get("ts") or time.time()
                    from .. import job_records
                    job_records.record_started(record)
                if kind == "step_progress":               # Z-375: where it stands, so a snapshot says 'step n of m'
                    for field in ("step", "total_steps"):
                        if evt.get(field) is not None:
                            record[field] = evt[field]
                    if evt.get("stage"):
                        record["stage"] = evt["stage"]
                if kind == "job_completed":
                    result = evt.get("result") or {}
                    record["result"] = result
                    for field in ("video_url", "image_url", "output_file", "file_size_bytes",
                                  "frames", "fps", "codec", "duration_s", "family"):
                        if field in result:
                            record[field] = result[field]
                if kind in ("job_failed", "job_rejected"):
                    record["error"] = evt.get("error") or evt.get("reason")
                    if evt.get("code"):
                        record["code"] = evt["code"]
                if kind == "job_cancelled":
                    record["cancel_latency_ms"] = evt.get("cancel_latency_ms")
                self.state["last_job"] = record
                if kind in ("job_completed", "job_cancelled", "job_failed", "job_rejected"):
                    from .. import job_records        # Z-305: the record a restart does not lose
                    job_records.record_terminal(record)
        ack = self._pending_cancel_acks.pop(evt.get("job_id"), None) if kind == "cancel_ack" else None
        if ack is not None and not ack.done():
            ack.set_result(evt)
        if kind == "manual_unload":
            for unload_fut in list(self._pending_unload_acks):
                if not unload_fut.done():
                    unload_fut.set_result(evt)
            self._pending_unload_acks.clear()
    async def ingest(self, evt: dict):
        if not evt.get("code"):                               # Z-375: a code beside the words, on the event and so on the record
            code = failure_code(evt)
            if code:
                evt["code"] = code
        self._note_progress(evt)
        """One worker event -> state cache + fan-out (JSON telemetry or binary latent frame)."""
        if self.event_tap is not None:
            try:
                self.event_tap(evt)
            except Exception:
                pass                                    # a gateway-side tap must never stall the GPU event stream
        self._record(evt)
        kind = evt.get("event")
        if kind == "latent_frame":
            webp = evt.get("webp")
            if webp is not None:
                await self.broadcast_frame(evt.get("job_id", ""), evt.get("step", 0), evt.get("frame_idx", 0), webp)
            return
        if kind in _TELEMETRY_EVENTS:
            await self.broadcast_json(evt)

    async def pump(self, mp_evt_q, loop: asyncio.AbstractEventLoop | None = None, retire=None):
        """Bridge the worker's blocking multiprocessing queue into the asyncio hub.

        Runs for the lifetime of the backend; a dead worker process ends the
        pump with a terminal ``worker_gone`` telemetry event. ``retire`` (a threading.Event, Z-425): the gateway gives every
        worker spawn its own queues, so the pump of the queue it replaced is retired: it delivers what that worker had already
        sent and returns, quietly, the first time the queue is idle after the event is set.
        """
        loop = loop or asyncio.get_running_loop()
        while True:
            evt = await loop.run_in_executor(None, self._q_get, mp_evt_q)
            if evt is None:
                await self.broadcast_json({"event": "worker_gone", "ts": time.time()})
                return
            if evt is _TIMEOUT:
                if retire is not None and retire.is_set():
                    return
                continue
            try:
                await self.ingest(evt)
            except Exception as exc:
                logger.warning("telemetry ingest failed for event %s: %s", (evt.get("event") if isinstance(evt, dict) else evt), exc)

    @staticmethod
    def _q_get(q, timeout: float = 1.0):
        try:
            return q.get(timeout=timeout)
        except _queue.Empty:
            return _TIMEOUT                            # worker quiet: keep pumping
        except Exception:
            return None                                # queue broken / interpreter shutting down

    # ---- request/response helpers -------------------------------------------
    def prepare_cancel_ack(self, job_id: str) -> asyncio.Future:
        """Register the waiter for a job's ``cancel_ack`` *before* the cancel command is sent (the
        pump can deliver the ack the moment the command leaves)."""
        fut = asyncio.get_running_loop().create_future()
        self._pending_cancel_acks[job_id] = fut
        return fut

    async def await_cancel_ack(self, fut: asyncio.Future, timeout: float = 1.0) -> dict | None:
        try:
            return await asyncio.wait_for(fut, timeout)
        except asyncio.TimeoutError:
            return None

    async def wait_cancel_ack(self, job_id: str, timeout: float = 1.0) -> dict | None:
        fut = self.prepare_cancel_ack(job_id)
        return await self.await_cancel_ack(fut, timeout)

    def prepare_unload_ack(self) -> asyncio.Future:
        """Register the waiter for a worker ``manual_unload`` event before sending the unload command."""
        fut = asyncio.get_running_loop().create_future()
        self._pending_unload_acks.append(fut)
        return fut

    async def await_unload_ack(self, fut: asyncio.Future, timeout: float = 5.0) -> dict | None:
        try:
            return await asyncio.wait_for(fut, timeout)
        except asyncio.TimeoutError:
            return None
        finally:
            if fut in self._pending_unload_acks:
                self._pending_unload_acks.remove(fut)

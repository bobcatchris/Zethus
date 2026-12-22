"""A conformance mock of ``zethus-core`` speaking the full envelope protocol.

Purpose, in order:

1. the proof bench for the gateway side (``tools/ops/probe_ipc_protocol.py``
   runs a complete generate/cancel/settings/ping session over real pipes with
   zero GPU and zero torch), and
2. the executable reference for Agent-Native-Core: whatever the mock accepts,
   answers and emits *is* the version-1.0 contract — the preserved event
   names and shapes of plan section 4.3, envelope validation per section 4.1,
   and cancel never queued behind bulk traffic.

It hosts one control and one event endpoint, handshakes Hello/HelloOk,
enforces sequence monotonicity, payload CRC and the protocol major, REJECTs
bad frames before allocation, and drives a paced fake generation that relays
the same event stream the Python worker emits today.
"""
from __future__ import annotations

import threading
import time
import zlib

from . import framing, messages, protocol as P, transport, wire


class MockZethusCore:
    def __init__(self, control_endpoint: str, event_endpoint: str, *,
                 capabilities: dict[str, str] | None = None,
                 auth_token: str = "",
                 hardware: dict | None = None,
                 steps: int = 4,
                 outcome: str = "ok",                 # ok | fail
                 step_seconds: float = 0.05,
                 decode_outputs: bool = False,        # answer an H3 job as a core that advertises decode.h3 does: the clip as two files (IPC 1.5)
                 decoded_dir: str | None = None,     # where those files go (the temp dir when not given)
                 enhance: str = "ok"):                # the core's enhancer (enhance_prompt): "ok" = a plain rewrite; "fail" = the job fails by
                                                       # name; "hang" = nothing until the job is cancelled; "unchanged" = the prompt as it came
                                                       # with `rewritten` false (handoff Section 5); any other text = the rewrite it returns
        self.control_endpoint = control_endpoint
        self.event_endpoint = event_endpoint
        self.capabilities = dict(capabilities or {})
        self.capabilities.setdefault("implementation", P.CORE_IMPLEMENTATION)
        self.capabilities.setdefault("protocol", f"{P.PROTOCOL_MAJOR}.{P.PROTOCOL_MINOR}")
        self.auth_token = auth_token
        self.hardware = hardware or {"gpu": "Mock Core (conformance)", "vendor": "mock",
                                     "backend": "mock", "total_vram_mb": 0.0}
        self.steps = steps
        self.outcome = outcome
        self.step_seconds = step_seconds
        self.decode_outputs = decode_outputs
        self.decoded_dir = decoded_dir
        self.enhance = enhance

        self._stopped = threading.Event()
        self._threads: list[threading.Thread] = []
        self._evt_lock = threading.Lock()
        self._events_stream: transport._Stream | None = None
        self._evt_seq = 0
        self._cancel = threading.Event()
        self._active_job: str | None = None

        # observable state for probes
        self.received_commands: list[dict] = []
        self.received_specs: list[dict] = []
        self.received_settings: list[dict] = []       # each settings command's body, as the core decoded it (Z-188)
        self.received_enhance_specs: list[dict] = []  # each enhance_prompt command's spec, as the core decoded it
        self.rejections: list[dict] = []
        # what the next job start takes (the real core's JobEngine::pending_): queued by settings, taken and cleared by the
        # generate that follows, so a sender that wants a setting for every job sends it before every job
        self._pending_settings: dict = {}

    # ---- lifecycle -----------------------------------------------------------
    def start(self):
        for endpoint, role in ((self.control_endpoint, "control"), (self.event_endpoint, "events")):
            thread = threading.Thread(target=self._serve_channel, args=(endpoint, role),
                                      name=f"mock-core-{role}", daemon=True)
            thread.start()
            self._threads.append(thread)

    def stop(self):
        self._stopped.set()
        self._wake(self.control_endpoint)
        self._wake(self.event_endpoint)
        for thread in self._threads:
            thread.join(timeout=3.0)

    def _wake(self, endpoint: str):
        """Unblock a waiting server accept so it can observe the stop."""
        try:
            stream = transport.connect(endpoint, timeout_s=2.0)
        except Exception:
            return
        try:
            stream.close()
        except Exception:
            pass

    # ---- channel loops ---------------------------------------------------------
    def _serve_channel(self, endpoint: str, role: str):
        while not self._stopped.is_set():
            for stream in transport.serve(endpoint, lambda: not self._stopped.is_set()):
                if self._stopped.is_set():
                    stream.close()
                    return
                try:
                    if role == "control":
                        self._control_session(stream)
                    else:
                        self._events_session(stream)
                except (framing.ConnectionClosed, OSError, ValueError, P.ProtocolError):
                    pass                       # client went away or misbehaved: next client
                finally:
                    stream.close()

    def _handshake_server(self, stream: transport._Stream, seq_state: dict) -> dict | None:
        """Read Hello, answer HelloOk (or REJECT); returns the peer's Hello."""
        env = self._read_envelope(stream, seq_state)
        if env is None or env.get("kind") != P.MESSAGE_KIND_HELLO:
            return None
        hello = wire.decode_message(messages.REGISTRY, "Hello", env.get("payload", b""))
        if hello.get("major") != P.PROTOCOL_MAJOR:
            self._reject(stream, seq_state, P.REJECT_CODE_PROTOCOL_MAJOR_MISMATCH,
                         f"protocol major {hello.get('major')} != {P.PROTOCOL_MAJOR}", env.get("sequence", 0))
            return None
        if self.auth_token and hello.get("auth_token") != self.auth_token:
            self._reject(stream, seq_state, P.REJECT_CODE_CAPABILITY_MISSING, "auth token rejected",
                         env.get("sequence", 0))
            return None
        ok = wire.encode_message(messages.REGISTRY, "HelloOk", {
            "major": P.PROTOCOL_MAJOR, "minor": P.PROTOCOL_MINOR,
            "capability_epoch": 1,
            "capabilities": messages.capabilities_list(self.capabilities)})
        framing.write_frame(stream.write_all, messages.encode_envelope(
            kind=P.MESSAGE_KIND_HELLO_OK, payload=ok, sequence=seq_state["out"]()))
        return hello

    @staticmethod
    def _read_envelope(stream: transport._Stream, seq_state: dict) -> dict | None:
        frame = framing.read_frame(stream.read_some)
        env = messages.decode_envelope(frame)
        if env.get("protocol_major") != P.PROTOCOL_MAJOR:
            raise P.ProtocolError("handshake major mismatch")
        seq = env.get("sequence", 0)
        if seq <= seq_state.get("in", 0):
            raise P.FrameRejected(P.REJECT_CODE_SEQUENCE_REPLAYED,
                                  f"sequence {seq} replays {seq_state.get('in')}")
        seq_state["in"] = seq
        return env

    def _reject(self, stream: transport._Stream, seq_state: dict, code: int, detail: str,
                offending: int):
        self.rejections.append({"code": code, "detail": detail})
        payload = wire.encode_message(messages.REGISTRY, "Reject", {
            "code": code, "detail": detail, "offending_sequence": offending})
        framing.write_frame(stream.write_all, messages.encode_envelope(
            kind=P.MESSAGE_KIND_REJECT, payload=payload, sequence=seq_state["out"]()))

    # ---- events ------------------------------------------------------------------
    def _emit_event(self, event: dict):
        """One gateway-style event dict onto the event channel, envelope rules
        applied (mode=native on every event, per the receipt requirement)."""
        stream = self._events_stream
        if stream is None:
            return
        msg = messages.dict_to_event(event, mode="native")
        payload = wire.encode_message(messages.REGISTRY, "Event", msg)
        with self._evt_lock:
            self._evt_seq += 1
            env = messages.encode_envelope(kind=P.MESSAGE_KIND_EVENT, payload=payload,
                                           sequence=self._evt_seq, job_id=event.get("job_id", ""))
            try:
                framing.write_frame(stream.write_all, env)
            except (OSError, ValueError):
                pass                                    # client gone; the fake run keeps its state

    # ---- event channel session -----------------------------------------------------
    def _events_session(self, stream: transport._Stream):
        seq_state = {"out": self._next_evt_seq, "in": 0}
        if self._handshake_server(stream, seq_state) is None:
            return
        with self._evt_lock:
            self._events_stream = stream
        try:
            while not self._stopped.is_set():
                # the event channel reads only to notice a closed peer (the
                # gateway never writes events); any complete frame is a mistake
                frame = framing.read_frame(stream.read_some)
                env = messages.decode_envelope(frame)   # raises on garbage
                self._reject(stream, {"out": self._next_evt_seq, "in": env.get("sequence", 0)},
                             P.REJECT_CODE_SCHEMA_UNKNOWN, "the event channel is core -> gateway only",
                             env.get("sequence", 0))
        except (framing.ConnectionClosed, OSError, ValueError, P.ProtocolError):
            pass
        finally:
            with self._evt_lock:
                if self._events_stream is stream:
                    self._events_stream = None

    def _next_evt_seq(self) -> int:
        self._evt_seq += 1
        return self._evt_seq

    # ---- control channel session -----------------------------------------------------
    def _control_session(self, stream: transport._Stream):
        seq_state = {"out": self._next_ctl_seq, "in": 0}
        if self._handshake_server(stream, seq_state) is None:
            return
        while not self._stopped.is_set():
            # a replayed / out-of-window sequence is refused with a REJECT frame and the
            # session continues: the stream is still aligned, only the numbering is wrong
            try:
                env = self._read_envelope(stream, seq_state)
            except framing.ConnectionClosed:
                return                                     # peer went away
            except P.FrameRejected as rej:
                # a frame-level violation (replayed sequence, bad CRC, bad length):
                # the stream is still aligned, so REJECT and keep the session
                self._reject(stream, seq_state, rej.code, rej.detail, seq_state.get("in", 0))
                continue
            if env is None:
                return
            if env.get("kind") != P.MESSAGE_KIND_COMMAND:
                self._reject(stream, seq_state, P.REJECT_CODE_SCHEMA_UNKNOWN,
                             f"kind {env.get('kind')} is not a command", env.get("sequence", 0))
                continue
            try:
                cmd = wire.decode_message(messages.REGISTRY, "Command", env.get("payload", b""))
            except ValueError as exc:
                self._reject(stream, seq_state, P.REJECT_CODE_SCHEMA_UNKNOWN, str(exc),
                             env.get("sequence", 0))
                continue
            body_field = next((k for k in ("generate", "cancel", "settings", "upscale",
                                           "enhance_prompt", "benchmark", "shutdown", "ping")
                               if k in cmd), None)
            if body_field is None:
                self._reject(stream, seq_state, P.REJECT_CODE_SCHEMA_UNKNOWN, "empty command",
                             env.get("sequence", 0))
                continue
            self.received_commands.append({"cmd": body_field, "job_id": env.get("job_id", "")})
            handler = getattr(self, f"_on_{body_field}")
            handler(cmd[body_field], env)

    def _next_ctl_seq(self) -> int:
        self._ctl_seq += 1
        return self._ctl_seq

    _ctl_seq = 0

    # ---- command handlers (the preserved command semantics) -----------------------------
    def _on_ping(self, body: dict, env: dict):
        self._emit_event({"event": "pong", "nonce": body.get("nonce", 0)})

    def _on_settings(self, body: dict, env: dict):
        wanted = {k: body[k] for k in ("memory_profile", "attention", "resident_budget_mb") if k in body}
        self.received_settings.append(dict(wanted))
        # a field left out is "not given" and changes nothing; the answer is everything pending, as the real core's is
        self._pending_settings.update(wanted)
        self._emit_event({"event": "settings_queued", "settings": dict(self._pending_settings),
                          "applied_at": "next job start"})

    def _on_shutdown(self, body: dict, env: dict):
        self._emit_event({"event": "worker_stopped"})
        self._stopped.set()

    def _on_generate(self, spec: dict, env: dict):
        job_id = env.get("job_id") or messages.new_request_id()
        self.received_specs.append(spec)
        self._active_job = job_id
        self._cancel.clear()
        # the job takes what was queued before it (here, on the control thread, so a settings command sent ahead of this generate
        # is always the one it gets) and the next job starts from nothing
        applied, self._pending_settings = self._pending_settings, {}
        threading.Thread(target=self._run_scenario, args=(job_id, spec, applied), daemon=True).start()

    def _on_cancel(self, body: dict, env: dict):
        job_id = body.get("job_id", "")
        t0 = time.perf_counter()
        self._cancel.set()
        self._emit_event({"event": "cancel_ack", "job_id": job_id,
                          "flag_set_ms": round((time.perf_counter() - t0) * 1000, 2)})

    def _on_enhance_prompt(self, spec: dict, env: dict):
        job_id = env.get("job_id") or messages.new_request_id()
        self.received_enhance_specs.append(spec)
        self._active_job = job_id
        self._cancel.clear()
        threading.Thread(target=self._run_enhance, args=(job_id, spec), daemon=True).start()

    # ---- the fake rewrite: the events ipc_engine.cpp's enhance path publishes ---------------------------------
    def _run_enhance(self, job_id: str, spec: dict):
        emit = self._emit_event
        emit({"event": "job_started", "job_id": job_id, "dispatch_ms": 0.2,
              "kind": "enhance_prompt", "execution_mode": "native", "engine": "zethus-core",
              "backend": self.hardware.get("backend", "mock"), **self.hardware})
        scenario = self.enhance
        if scenario == "hang":
            deadline = time.monotonic() + 60.0
            while not self._cancel.is_set() and not self._stopped.is_set() and time.monotonic() < deadline:
                time.sleep(0.01)
            emit({"event": "job_cancelled", "job_id": job_id, "cancel_latency_ms": 8.0, "wall_s": 0.2})
        elif scenario == "fail":
            emit({"event": "job_failed", "job_id": job_id, "error": "mock: the enhancer's weights could not be read",
                  "wall_s": 0.1})
        elif scenario == "unchanged":
            # what a core that rewrote nothing answers (handoff Section 5): the prompt as it came, `rewritten` false, and the counts
            emit({"event": "job_completed", "job_id": job_id, "wall_s": 0.3,
                  "result": {"text": str(spec.get("prompt") or ""), "seconds": 0.3, "load_seconds": 0.1, "tokens_generated": 0,
                             "rewritten": False, "thinking_tokens": 0, "answer_tokens": 0, "thinking_end": "none",
                             "decoder": "scalar", "execution_mode": "native", "engine": "zethus-core"}})
        else:
            text = "a plain rewrite of the prompt (mock core)" if scenario == "ok" else str(scenario)
            emit({"event": "job_completed", "job_id": job_id, "wall_s": 0.3,
                  "result": {"text": text, "seconds": 0.3, "load_seconds": 0.1, "tokens_generated": 12,
                             "rewritten": True, "thinking_tokens": 17, "answer_tokens": 12, "thinking_end": "capped",
                             "decoder": "device", "execution_mode": "native", "engine": "zethus-core"}})
        emit({"event": "job_released", "job_id": job_id, "lock_released": True})
        self._active_job = None

    # ---- the fake generation --------------------------------------------------------------
    def _run_scenario(self, job_id: str, spec: dict, applied: dict | None = None):
        applied = applied or {}
        emit = self._emit_event
        emit({"event": "job_started", "job_id": job_id, "dispatch_ms": 0.4,
              "kind": "generate", "execution_mode": "native", **self.hardware,
              **({"settings_applied": dict(applied)} if applied else {})})
        if self.outcome == "fail":
            emit({"event": "job_failed", "job_id": job_id,
                  "error": "mock: injected transformer fault", "wall_s": 0.1})
            emit({"event": "job_released", "job_id": job_id, "lock_released": True})
            self._active_job = None
            return
        total = self.steps
        for step in range(1, total + 1):
            if self._cancel.is_set():
                emit({"event": "job_cancelled", "job_id": job_id, "cancel_latency_ms": 12.0,
                      "wall_s": round(step * self.step_seconds, 3)})
                emit({"event": "job_released", "job_id": job_id, "lock_released": True})
                self._active_job = None
                return
            time.sleep(self.step_seconds)
            emit({"event": "step_progress", "job_id": job_id, "step": step, "total_steps": total,
                  "step_time_s": self.step_seconds,
                  "eta_seconds": round(self.step_seconds * (total - step), 2),
                  "tflops_sustained": 91.9,
                  "vram_dedicated_mb": 4096.0 + step, "vram_shared_mb": 0.0})
            if step == 1:
                emit({"event": "vram", "job_id": job_id, "vram_dedicated_mb": 4100.0,
                      "vram_shared_mb": 0.0, "vram_shared_process_mb": 640.0,
                      "vram_shared_system_mb": 603.0, "vram_pinned_registered_mb": 0.0,
                      "vram_pinned_allocator_mb": 576.0, "vram_shared_allowance_mb": 1024.0})
            if step == 2:
                # a real WebP-shaped preview: the 8-byte WS header stays the WS layer's job,
                # exactly as the Python worker's bare webp bytes are today
                emit({"event": "latent_frame", "job_id": job_id, "step": step, "frame_idx": step - 1,
                      "webp": b"RIFF\x00\x00\x00\x00WEBPVP8 mock-preview-bytes"})
        if self._cancel.is_set():
            emit({"event": "job_cancelled", "job_id": job_id, "cancel_latency_ms": 12.0,
                  "wall_s": round(total * self.step_seconds, 3)})
        else:
            model_id = spec.get("model_id", "")
            adapters = self._adapter_receipt(spec)
            result = {"family": model_id or "mock", "seed": 1234 if spec.get("seed", -1) < 0 else spec.get("seed"),
                             "steps": spec.get("steps", total), "frames": spec.get("frames", 17),
                             "width": spec.get("width", 640), "height": spec.get("height", 384),
                             "codec": "h264", "duration_s": 0.7, "load_s": 0.0,
                             "output_file": "mock.mp4", "video_url": "/outputs/videos/mock.mp4",
                             "image_url": None, "file_size_bytes": 4096,
                             "adapters": adapters,
                             "features": {"prompt_enhancer_applied": False, "rgba_applied": False,
                                          "inpaint_applied": False, "loras_applied": [],
                                          "notes": self._adapter_notes(adapters)},
                             "kernels": {"int8": "mock-backend"},
                             "execution_mode": "native",
                             "component_routes": {"text_encode": "native", "denoise": "native",
                                                  "vae": "native"},
                             "kernel_ids": ["mock.gemm.v1"],
                             "transformed_weights": "mock-convrot-v1",
                             # Z-188: the budget the job ran with (0 = none) and what the bank held; the mock has no card, so it
                             # keeps no bank, which is also what a real core reports for a model it cannot bank
                             "resident_budget_mb": int(applied.get("resident_budget_mb", 0)),
                             "blocks_resident": 0, "vram_resident_blocks_mb": 0.0}
            if self.decode_outputs:
                result.update(self._decoded_outputs(job_id, spec))
            emit({"event": "job_completed", "job_id": job_id, "wall_s": round(total * self.step_seconds, 3),
                  "result": result})
        emit({"event": "job_released", "job_id": job_id, "lock_released": True})
        self._active_job = None

    def _decoded_outputs(self, job_id: str, spec: dict) -> dict:
        """What a core that advertises ``decode.h3`` puts on its answer (IPC 1.5): the clip as two files beside the receipt - raw RGB24 frames and a
        float32 stereo wave - named as the gateway's post-stage reads them (``output_video_frames``, ``output_audio_wave``). Written under
        ``decoded_dir``; the frame count, height and width are the spec's own."""
        import tempfile
        from pathlib import Path

        import numpy as np

        frames, height, width = (int(spec.get(key) or default) for key, default in (("frames", 22), ("height", 480), ("width", 832)))
        samples = round(frames / 24.0 * 32000) + 4000                 # the clip's span at 32 kHz, plus the tail the decoder needs
        directory = Path(self.decoded_dir or tempfile.gettempdir())
        directory.mkdir(parents=True, exist_ok=True)
        frames_path, wave_path = directory / f"{job_id}_frames.rgb", directory / f"{job_id}_wave.f32"
        rng = np.random.default_rng(1234)
        rng.integers(0, 256, size=frames * height * width * 3, dtype=np.uint8).tofile(frames_path)
        ((rng.standard_normal((samples, 2)) * 0.1).astype("<f4")).tofile(wave_path)
        return {"output_video_frames": {"path": str(frames_path), "frames": frames, "height": height, "width": width},
                "output_audio_wave": {"path": str(wave_path), "samples": samples, "sample_rate": 32000, "channels": 2},
                "core_decode": {"video_decode_ms": 1.0, "audio_decode_ms": 1.0}}

    # ---- adapters (IPC 1.3, Z-175) ----------------------------------------------------------
    @staticmethod
    def _adapter_receipt(spec: dict) -> list[dict]:
        """Every adapter descriptor the job named, field for field and in the order it came, none applied.

        This is the answer the native conformance workload gives (``zethus-core``): a core that is handed
        ``GenerateSpec.loras`` acknowledges each descriptor and drops no field, and it says plainly that it
        merged none of them. A 1.1/1.2 peer sends only ``name`` and ``strength``; an absent field reads as its
        proto3 default (``path`` "", ``rank`` 0, ``alpha`` 0.0 are the protocol's "not declared"), echoed as it
        arrived. The native core also judges each descriptor against the family's declaration
        (``native/manifests/adapters``); this mock accepts them, as it accepts every other request.
        """
        return [{"name": lora.get("name", ""),
                 "strength": float(lora.get("strength", 0.0)),
                 "path": lora.get("path", ""),
                 "rank": int(lora.get("rank", 0)),
                 "alpha": float(lora.get("alpha", 0.0)),
                 "applied": False}
                for lora in spec.get("loras") or []]

    @staticmethod
    def _adapter_notes(adapters: list[dict]) -> list[str]:
        if not adapters:
            return []
        count = len(adapters)
        return [f"{count} adapter descriptor{'' if count == 1 else 's'} received and not applied: "
                "the conformance workload has no weights to merge them into"]


def crc32_of(data: bytes) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF

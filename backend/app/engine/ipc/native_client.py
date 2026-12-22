"""``ZethusCoreClient``: the gateway-side RPC client for the native core.

Speaks the versioned envelope protocol over one control and one event channel
(plan sections 3.1 and 4). A native-routed job runs like this:

    client = ZethusCoreClient.connect()
    result = client.run_generate(job, emit=worker_emit, cancel_flag=flag)

``run_generate`` relays every core event through ``emit`` as the exact event
dict the telemetry hub consumes today (same names, same shapes — plan section
3.1 requires no coordinated frontend migration), returns the
``job_completed`` result, and propagates failure/cancellation as exceptions
the caller maps to the same events the Python worker would have emitted.

There is no fallback here: if the route says native and the core does not
answer, the error is raised and the job fails explicitly (plan section 1.1).
Everything in this module is torch-free.
"""
from __future__ import annotations

import logging
import queue as _queue
import struct
import threading
import time
from typing import Callable

from . import export_format, framing, messages, protocol as P, transport, wire

logger = logging.getLogger(__name__)


# Z-810: the core's exit statuses the gateway can name, and the words for each. A dead core used to leave
# a bare number behind ("native core event channel closed (core exit code 3221226505)"); this table is
# what the number means when the core is ended outside its own error paths:
#   3           the C runtime's abort() status
#   0xC0000409  Windows' fast-fail (STATUS_STACK_BUFFER_OVERRUN) - what an uncaught C++ exception ends
#               with under /EHsc, or a failed stack check
#   70          the terminate path's declared exit (cli.hpp's kExitTerminate)
CORE_TERMINATE_EXIT_CODE = 70
CORE_EXIT_WORDS: dict[int, str] = {
    3: "the runtime's abort ended the core",
    0xC0000409: "the runtime's fast-fail ended the core (an exception nothing caught, abort, or a failed stack check)",
    CORE_TERMINATE_EXIT_CODE: "the core ended through std::terminate or abort() (an exception nothing caught, or an abort call)",
}


def core_exit_words(code: int) -> str:
    """The words for a core exit code ('' when the table holds none); the signed and the unsigned spelling of a code give the same words."""
    return CORE_EXIT_WORDS.get(int(code) & 0xFFFFFFFF, "")


def _b64_to_bytes(value: str | None) -> bytes:
    """A conditioning image field of the gateway request (plain base64 or a
    ``data:...;base64,`` URL) as raw bytes; empty when absent."""
    import base64
    if not value:
        return b""
    payload = value.split(",", 1)[1] if value.startswith("data:") else value
    try:
        return base64.b64decode(payload)
    except (ValueError, TypeError):
        return b""


class _Channel:
    """One handshaken channel with its own outbound sequence counter."""

    def __init__(self, stream: transport._Stream, role: str):
        self.stream = stream
        self.role = role
        self.seq = 0
        self.lock = threading.Lock()
        self.peer_capabilities: dict[str, str] = {}
        self.capability_epoch = 0

    def next_seq(self) -> int:
        with self.lock:
            self.seq += 1
            return self.seq

    def send_envelope(self, *, kind: int, payload: bytes, job_id: str = "",
                      request_id: str = "", capability_epoch: int = 0) -> int:
        seq = self.next_seq()
        env = messages.encode_envelope(kind=kind, payload=payload, sequence=seq,
                                       request_id=request_id, job_id=job_id,
                                       capability_epoch=capability_epoch)
        framing.write_frame(self.stream.write_all, env)
        return seq

    def read_envelope(self) -> dict:
        frame = framing.read_frame(self.stream.read_some)
        env = messages.decode_envelope(frame)
        if env.get("protocol_major") != P.PROTOCOL_MAJOR:
            raise P.ProtocolError(
                f"{self.role}: peer speaks protocol major {env.get('protocol_major')}, "
                f"this build speaks {P.PROTOCOL_MAJOR}")
        seq = env.get("sequence", 0)
        if seq <= getattr(self, "_last_seen", 0):
            raise P.ProtocolError(
                f"{self.role}: sequence {seq} replays or precedes {getattr(self, '_last_seen', 0)}")
        self._last_seen = seq
        return env

    def close(self):
        self.stream.close()


class ZethusCoreClient:
    """One connected core session (one control channel + one event channel)."""

    # Z808-2c: how many events of another job this session's job pumps have dropped instead of relaying (a late cancel_ack of a job
    # that had already ended). A class-level default, so a subclass that skips __init__ (probe_resident_budget's scripted client)
    # still reads 0.
    dropped_foreign_events: int = 0
    # Z-810: how the core's exit code is read once a channel dies - a callable returning the code, or
    # None when nobody here can read one (the death words then stay exactly as they are). A class-level
    # default, so a subclass that skips __init__ (a scripted client) still reads None.
    _exit_code: Callable[[], int] | None = None
    def __init__(self, control: _Channel, events: _Channel, exit_code: Callable[[], int] | None = None):
        self.control = control
        self.events_ch = events
        self.capabilities: dict[str, str] = dict(events.peer_capabilities or {})
        self.capability_epoch = events.capability_epoch
        self.peer = ""
        self._events: _queue.Queue = _queue.Queue(maxsize=4096)
        self._closed = threading.Event()
        self._pump: threading.Thread | None = None
        self._control_error: BaseException | None = None
        # Z-810: the exit-code reader this session was built with (None keeps the death words unchanged)
        self._exit_code = exit_code

    # ---- connect / lifecycle ------------------------------------------------
    @classmethod
    def connect(cls, *, control_endpoint: str | None = None, event_endpoint: str | None = None,
                timeout_s: float = 10.0, capabilities: dict[str, str] | None = None,
                request_capabilities: list[str] | None = None,
                exit_code: Callable[[], int] | None = None) -> "ZethusCoreClient":
        """Handshake both channels. Raises ``NativeCoreUnavailable`` when
        nothing answers, ``ProtocolError`` when the peer refuses or speaks the
        wrong major version, or when a required capability is missing.

        ``exit_code`` (Z-810) is how this session reads the core's exit code once a
        channel dies: a callable returning the code (or None). The death words then
        carry what the code says; the default None leaves the wording unchanged."""
        ctl_addr = control_endpoint or P.control_endpoint()
        evt_addr = event_endpoint or P.event_endpoint()
        try:
            control = cls._handshake(transport.connect(ctl_addr, timeout_s), "control",
                                     capabilities, request_capabilities)
        except (FileNotFoundError, ConnectionRefusedError, OSError) as exc:
            raise P.NativeCoreUnavailable(f"no native core on {ctl_addr}: {exc}") from exc
        try:
            events = cls._handshake(transport.connect(evt_addr, timeout_s), "events",
                                    capabilities, request_capabilities)
        except (FileNotFoundError, ConnectionRefusedError, OSError) as exc:
            control.close()
            raise P.NativeCoreUnavailable(f"no native core event channel on {evt_addr}: {exc}") from exc
        client = cls(control, events, exit_code=exit_code)
        # the core may name itself with either key (CONFORMANCE.md section 6)
        client.peer = (client.capabilities.get("implementation")
                       or client.capabilities.get("engine_kind") or "zethus-core")
        client._start_pumps()
        return client

    @staticmethod
    def _handshake(stream: transport._Stream, role: str,
                   capabilities: dict[str, str] | None,
                   request_capabilities: list[str] | None) -> _Channel:
        channel = _Channel(stream, role)
        hello = wire.encode_message(messages.REGISTRY, "Hello", {
            "implementation": P.GATEWAY_IMPLEMENTATION,
            "major": P.PROTOCOL_MAJOR,
            "minor": P.PROTOCOL_MINOR,
            "capabilities": messages.capabilities_list(capabilities or {}),
            "auth_token": P.auth_token(),
        })
        channel.send_envelope(kind=P.MESSAGE_KIND_HELLO, payload=hello)
        env = channel.read_envelope()
        kind = env.get("kind")
        if kind == P.MESSAGE_KIND_REJECT:
            payload = wire.decode_message(messages.REGISTRY, "Reject", env.get("payload", b""))
            raise P.ProtocolError(f"{role} handshake rejected: "
                                  f"{P.REJECT_NAMES.get(payload.get('code', 0), 'unknown')}: "
                                  f"{payload.get('detail', '')}")
        if kind != P.MESSAGE_KIND_HELLO_OK:
            raise P.ProtocolError(f"{role}: expected hello_ok, got kind {kind}")
        ok = wire.decode_message(messages.REGISTRY, "HelloOk", env.get("payload", b""))
        if ok.get("major") != P.PROTOCOL_MAJOR:
            raise P.ProtocolError(f"{role}: peer protocol major {ok.get('major')} != {P.PROTOCOL_MAJOR}")
        channel.peer_capabilities = messages.capabilities_dict(ok.get("capabilities"))
        channel.capability_epoch = ok.get("capability_epoch", 0)
        peer_impl = ""
        missing: list[str] = []
        for need in request_capabilities or []:
            if need not in channel.peer_capabilities:
                missing.append(need)
        if missing:
            channel.close()
            raise P.ProtocolError(f"{role}: peer lacks required capabilities: {', '.join(missing)}")
        return channel

    def _start_pumps(self):
        self._pump = threading.Thread(target=self._event_pump, name="zethus-core-events", daemon=True)
        self._pump.start()
        threading.Thread(target=self._control_pump, name="zethus-core-control", daemon=True).start()

    def _event_pump(self):
        """Event channel -> queue (drop-oldest: a stalled consumer must never
        back-pressure the core's GPU loop, mirroring the hub's own policy)."""
        while not self._closed.is_set():
            try:
                env = self.events_ch.read_envelope()
            except P.ProtocolError as exc:
                self._push_event({"event": "worker_error", "error": f"native core protocol: {exc}"})
                return
            except (framing.ConnectionClosed, OSError):
                if not self._closed.is_set():
                    # Z-810: the death words carry what the exit code says (a mapped status names the
                    # death; no reader, or an unreadable code, leaves the sentence as it was)
                    self._push_event({"event": "worker_error",
                                      "error": self._with_exit_code("native core event channel closed")})
                return
            if env.get("kind") != P.MESSAGE_KIND_EVENT:
                continue
            try:
                event_msg = wire.decode_message(messages.REGISTRY, "Event", env.get("payload", b""))
            except ValueError as exc:
                self._push_event({"event": "worker_error", "error": f"native core event undecodable: {exc}"})
                continue
            self._push_event(messages.event_to_dict(event_msg))

    def _control_pump(self):
        """Validate inbound control frames (the core only REJECTs there)."""
        while not self._closed.is_set():
            try:
                env = self.control.read_envelope()
            except (P.ProtocolError, framing.ConnectionClosed, OSError):
                return
            if env.get("kind") == P.MESSAGE_KIND_REJECT:
                try:
                    rej = wire.decode_message(messages.REGISTRY, "Reject", env.get("payload", b""))
                except ValueError:
                    rej = {"detail": "undecodable"}
                self._control_error = P.ProtocolError(
                    f"core rejected a control frame: "
                    f"{P.REJECT_NAMES.get(rej.get('code', 0), 'unknown')}: {rej.get('detail', '')}")

    def _push_event(self, event: dict):
        try:
            self._events.put_nowait(event)
        except _queue.Full:
            try:
                self._events.get_nowait()
                self._events.put_nowait(event)
            except (_queue.Empty, _queue.Full):
                pass

    # ---- the words for a dead core (Z-810) -----------------------------------
    def _with_exit_code(self, words: str) -> str:
        """``words`` plus what the core's exit code says. No reader at all leaves
        the words standing; a reader that cannot produce a code says so, and a
        code the table knows appends its words."""
        if self._exit_code is None:
            return words
        try:
            code = self._exit_code()
        except Exception:
            code = None
        if code is None:
            return f"{words} (core exit code not available)"
        said = core_exit_words(code)
        return f"{words} (core exit code {int(code)}{': ' + said if said else ''})"

    # ---- commands -----------------------------------------------------------
    def _send_command(self, body_field: str, body: dict, job_id: str = "") -> None:
        payload = wire.encode_message(messages.REGISTRY, "Command", {body_field: body})
        if self._control_error is not None:
            raise self._control_error
        self.control.send_envelope(kind=P.MESSAGE_KIND_COMMAND, payload=payload,
                                   job_id=job_id, capability_epoch=self.capability_epoch)

    def request_cancel(self, job_id: str, reason: str = "gateway cancel") -> None:
        """Straight onto the idle control channel: never queued behind
        previews or telemetry (plan section 4.1/4.4)."""
        self._send_command("cancel", {"job_id": job_id, "reason": reason}, job_id=job_id)

    def send_settings(self, memory_profile: int | None = None, attention: str | None = None,
                      resident_budget_mb: int | None = None, gpu_tier: str | None = None,
                      byte_reduction: str | None = None) -> None:
        """Queue session settings for the core's next job start (the core applies them there and then forgets them,
        so a sender repeats them for every job). Whatever is left None, or 0 for the budget, is not given."""
        body: dict = {}
        if memory_profile is not None:
            body["memory_profile"] = int(memory_profile)
        if attention:
            body["attention"] = attention
        if resident_budget_mb:
            # Z-188: the MB the next job may keep resident on the card between its passes (the block bank); uint32 on the wire
            budget = int(resident_budget_mb)
            if not 0 < budget <= 0xFFFFFFFF:
                raise ValueError(f"resident_budget_mb must be a whole number of MB from 1 to {0xFFFFFFFF}, got {resident_budget_mb!r}")
            body["resident_budget_mb"] = budget
        if gpu_tier:
            body["gpu_tier"] = str(gpu_tier)
        if byte_reduction and byte_reduction != "off":
            body["byte_reduction"] = str(byte_reduction)
        self._send_command("settings", body)

    def send_ping(self, nonce: int, emit=None, timeout_s: float = 10.0) -> dict:
        self._send_command("ping", {"nonce": int(nonce)})
        return self.pump_until(lambda evt: evt.get("event") == "pong" and evt.get("nonce") == nonce,
                               emit=emit, timeout_s=timeout_s,
                               timeout_message=f"core pong for nonce {nonce}")

    def request_shutdown(self) -> None:
        self._send_command("shutdown", {"graceful": True})

    # ---- the generate flow ---------------------------------------------------
    def run_generate(self, job: dict, *, emit=None, cancel_flag=None,
                     timeout_s: float | None = None, resident_budget_mb: int | None = None) -> dict:
        """Send ``generate`` and relay events until the job terminates.

        ``job`` is the gateway's request dict (``resolution`` as ``WxH``,
        images as base64/data URLs). Returns the ``job_completed`` result
        dict. Raises :class:`JobFailed` / :class:`JobCancelled` / :class:`JobRejected`
        mirroring what the Python worker would have emitted. ``cancel_flag``
        is a ``threading.Event``; when it sets, the cancel command leaves
        immediately on the control channel.

        ``resident_budget_mb`` (Z-188) is the device memory the core's transformer may keep
        resident between the passes of this job. The core applies a setting to the next job
        start only, so a nonzero budget goes out as a settings command right before the
        ``generate``, on the same control channel and so in that order; None or 0 sends nothing
        and the core streams every block of every pass."""
        spec = self._generate_spec(job)
        job_id = job.get("job_id") or messages.new_request_id()
        if resident_budget_mb or job.get("gpu_tier") or job.get("byte_reduction"):
            self.send_settings(resident_budget_mb=resident_budget_mb,
                               gpu_tier=job.get("gpu_tier"),
                               byte_reduction=job.get("byte_reduction"))
        self._send_command("generate", spec, job_id=job_id)
        watcher = None
        if cancel_flag is not None:
            watcher = threading.Thread(target=self._cancel_watcher,
                                       args=(job_id, cancel_flag), daemon=True)
            watcher.start()

        outcome: dict = {}

        def relay(evt: dict) -> None:
            # Z808-2c: the event queue belongs to the client, not to the job. A late event of a job that has already ended (the core's
            # cancel_ack for a cancel that lost the race with the job's end comes AFTER job_released, so that job's leg never saw it)
            # is first in line when the next job pumps. It names another job, so it is not this job's to relay: count it, log it, drop
            # it. An event that names no job (pong, worker_error) is not touched.
            other = evt.get("job_id")
            if other and other != job_id:
                self.dropped_foreign_events += 1
                logger.warning("native core: dropped a late %s of job %s while pumping job %s", evt.get("event"), other, job_id)
                return
            if emit is not None:
                emit(evt)

        def terminal(evt: dict) -> bool:
            # job_released is the true end state (plan section 4.4: a cancel is
            # only done when scratch is released and job_released is emitted);
            # the lifecycle event that preceded it carries the result
            if evt.get("job_id") == job_id and evt.get("event") in (
                    "job_completed", "job_failed", "job_cancelled", "job_rejected"):
                outcome.update(evt)
            return evt.get("job_id") == job_id and evt.get("event") == "job_released"

        self.pump_until(terminal, emit=relay, timeout_s=timeout_s or 3600.0 * 6,
                        timeout_message=f"core job {job_id}")
        last = outcome or {"event": "job_failed", "job_id": job_id,
                           "error": "core released the job without a terminal event"}
        kind = last.get("event")
        if kind == "job_completed":
            return dict(last.get("result") or {})
        if kind == "job_cancelled":
            raise JobCancelled(job_id, last.get("cancel_latency_ms"))
        if kind == "job_rejected":
            raise JobRejected(job_id, last.get("reason") or last.get("error") or "rejected by core")
        raise JobFailed(job_id, last.get("error") or "generation failed on the native core")

    def run_enhance_prompt(self, job: dict, *, emit=None, cancel_flag=None,
                           timeout_s: float | None = None) -> dict:
        """Send ``enhance_prompt`` and relay events until the job terminates.

        The default window is an hour (Z-845 item 5): the core's host-scalar Qwen 9B decoder
        runs a few seconds per token, so a full-budget rewrite takes minutes - not the 15
        minutes a generate job gets. The job's heartbeat keeps the websocket live meanwhile.
        """
        job_id = job.get("job_id") or messages.new_request_id()
        # The attached picture rides the wire as a PayloadRef (inline bytes for a data URL,
        # a path otherwise). Forwarding it - rather than a hardcoded None - lets the core's
        # vision path read it (the enhancer reads the picture since the native vision tower
        # landed) and keeps an image-only rewrite possible: the prompt may be empty when the
        # user put a picture on stage and pressed Generate (Text + Image).
        image_ref = None
        image_value = job.get("image")
        if isinstance(image_value, str) and image_value:
            if image_value.startswith("data:"):
                raw = _b64_to_bytes(image_value)
                if raw:
                    image_ref = {"inline_bytes": raw}
            else:
                image_ref = {"path": image_value}
        spec = {
            "prompt": str(job.get("prompt") or ""),
            "mode": str(job.get("mode") or "cinematic"),
            "image": image_ref,
            # 0 is a seed (the core's sampler takes it): only a job without one gets 42.
            "seed": 42 if job.get("seed") is None else int(job["seed"]),
            "family": str(job.get("family") or "qwen21_turbo"),
            "generation_kind": str(job.get("generation_kind") or "image"),
        }
        # The thinking allowance (handoff Section 5) is presence-aware: omitted asks for the family's own, 0 asks for none and must
        # survive this hop (an `or` would read it as omitted). It goes on the wire only when the job names one, so a job that names
        # none is the bytes it always was. A core that never heard of the field is not handed one in silence: the capability it
        # advertises (prompt.enhancer.thinking: the most it takes) is read first, and a choice it cannot take is refused by name.
        thinking = job.get("thinking_tokens")
        if thinking is not None:
            thinking = int(thinking)
            most = str(self.capabilities.get("prompt.enhancer.thinking") or "")
            if not most.isdigit():
                raise JobRejected(job_id, "this core does not take a thinking allowance for Prompt+ (it was built before the "
                                          "field): the choice was not sent")
            if thinking < 0 or thinking > int(most):
                raise JobRejected(job_id, f"the thinking allowance {thinking} is outside what this core takes (0 to {most})")
            spec["thinking_tokens"] = thinking
        self._send_command("enhance_prompt", spec, job_id=job_id)
        watcher = None
        if cancel_flag is not None:
            watcher = threading.Thread(target=self._cancel_watcher,
                                       args=(job_id, cancel_flag), daemon=True)
            watcher.start()

        outcome: dict = {}

        def relay(evt: dict) -> None:
            other = evt.get("job_id")
            if other and other != job_id:
                self.dropped_foreign_events += 1
                return
            if emit is not None:
                emit(evt)

        def terminal(evt: dict) -> bool:
            if evt.get("job_id") == job_id and evt.get("event") in (
                    "job_completed", "job_failed", "job_cancelled", "job_rejected"):
                outcome.update(evt)
            return evt.get("job_id") == job_id and evt.get("event") == "job_released"

        self.pump_until(terminal, emit=relay, timeout_s=timeout_s or 3600.0,
                        timeout_message=f"core enhance_prompt job {job_id}")
        last = outcome or {"event": "job_failed", "job_id": job_id,
                           "error": "core released the job without a terminal event"}
        kind = last.get("event")
        if kind == "job_completed":
            payload = dict(last.get("result") or {})
            # Z-845: a completion the core sent without its text is a lost answer (an undecodable
            # result_json arrives this way). Returning it as an empty success made the gateway echo
            # the caller's own prompt back as the enhancement, with seconds 0 and tokens 0.
            if "text" not in payload:
                raise JobFailed(job_id, "core completed enhance_prompt without a text payload")
            return payload
        if kind == "job_cancelled":
            raise JobCancelled(job_id, last.get("cancel_latency_ms"))
        if kind == "job_rejected":
            raise JobRejected(job_id, last.get("reason") or last.get("error") or "rejected by core")
        raise JobFailed(job_id, last.get("error") or "enhance_prompt failed on the native core")

    def run_upscale(self, job: dict, *, emit=None, cancel_flag=None,
                    timeout_s: float | None = None) -> dict:
        """Send ``upscale`` to the native core and relay events until released."""
        job_id = str(job.get("job_id") or f"zethus_up_{int(time.time() * 1000)}")
        input_ref = None
        if job.get("image_b64"):
            raw = _b64_to_bytes(job["image_b64"])
            if raw:
                input_ref = {"inline_bytes": raw}
        elif job.get("image_path"):
            input_ref = {"path": str(job["image_path"])}
        spec: dict = {
            "mode": str(job.get("mode") or "fast4x"),
            "input_path": str(job.get("input_path") or ""),
            "fps": float(job.get("fps") or 0.0),
            "format": str(job.get("format") or "png"),
            "scale": float(job.get("scale") or 4.0),
        }
        if input_ref is not None:
            spec["input"] = input_ref
        self._send_command("upscale", spec, job_id=job_id)
        watcher = None
        if cancel_flag is not None:
            watcher = threading.Thread(target=self._cancel_watcher,
                                       args=(job_id, cancel_flag), daemon=True)
            watcher.start()

        outcome: dict = {}

        def relay(evt: dict):
            if emit is not None:
                emit(evt)

        def terminal(evt: dict) -> bool:
            if evt.get("job_id") == job_id and evt.get("event") in (
                    "job_completed", "job_failed", "job_cancelled", "job_rejected"):
                outcome.update(evt)
            return evt.get("job_id") == job_id and evt.get("event") == "job_released"

        self.pump_until(terminal, emit=relay, timeout_s=timeout_s or 1800.0,
                        timeout_message=f"core upscale job {job_id}")
        last = outcome or {"event": "job_failed", "job_id": job_id,
                           "error": "core released the job without a terminal event"}
        kind = last.get("event")
        if kind == "job_completed":
            payload = dict(last.get("result") or {})
            if not payload.get("output_file"):
                raise JobFailed(job_id, "core completed upscale without output_file")
            return payload
        if kind == "job_cancelled":
            raise JobCancelled(job_id, last.get("cancel_latency_ms"))
        if kind == "job_rejected":
            raise JobRejected(job_id, last.get("reason") or last.get("error") or "rejected by core")
        raise JobFailed(job_id, last.get("error") or "upscale failed on the native core")

    def _cancel_watcher(self, job_id: str, cancel_flag: threading.Event):
        """Wake when the gateway's cancel plumbing sets the flag, and put the
        cancel command straight onto the idle control channel (the pump keeps
        relaying; the core answers cancel_ack then the terminal event)."""
        cancel_flag.wait()
        if self._closed.is_set():
            return
        try:
            self.request_cancel(job_id)
        except (P.ProtocolError, OSError):
            pass

    def _generate_spec(self, job: dict) -> dict:
        spec: dict = {
            "model_id": job.get("model_id", ""),
            "prompt": job.get("prompt", ""),
            "negative_prompt": job.get("negative_prompt", ""),
            "steps": int(job.get("steps") or 0),
            "seed": int(job.get("seed") if job.get("seed") is not None else -1),
            "format": export_format.core_format(job),     # M1-051: the core writes H.264; the gateway makes any other format from that clip
            "teacache": bool(job.get("teacache")),
            "prompt_enhancer": job.get("prompt_enhancer") or "",
            "rgba": bool(job.get("rgba")),
            "guide_mode": job.get("guide_mode") or "",
        }
        resolution = job.get("resolution") or ""
        if "x" in resolution.lower():
            width, _, height = resolution.lower().partition("x")
            try:
                spec["width"], spec["height"] = int(width), int(height)
            except ValueError:
                pass
        if job.get("cfg"):
            spec["cfg"] = float(job["cfg"])
        if job.get("denoising_strength") is not None:
            spec["denoising_strength"] = float(job["denoising_strength"])
        if job.get("frames"):
            spec["frames"] = int(job["frames"])
        # conditioning payloads: bytes inline when the request carries them, a store path
        # (or /outputs URL) reference when the core can read the file itself
        if job.get("image_start_path"):
            spec["image_start"] = {"path": job["image_start_path"]}
        elif job.get("image_b64"):
            spec["image_start"] = {"inline_bytes": _b64_to_bytes(job["image_b64"])}
        elif job.get("image_path"):
            spec["image_start"] = {"path": job["image_path"]}
        # Krea conditioning pictures (dit2d prestage): ordered inline bytes, pose first.
        cond_pictures = job.get("cond_picture_b64") or []
        if cond_pictures:
            spec["image_refs"] = [{"inline_bytes": _b64_to_bytes(p)} for p in cond_pictures if p]
        if job.get("mask_png"):
            spec["mask"] = {"inline_bytes": _b64_to_bytes(job["mask_png"])}
        if job.get("base_image_url"):
            if job["base_image_url"].startswith("data:"):
                spec["base_image"] = {"inline_bytes": _b64_to_bytes(job["base_image_url"])}
            else:
                spec["base_image"] = {"path": job["base_image_url"]}
        if job.get("image_end_b64"):
            spec["image_end"] = {"inline_bytes": _b64_to_bytes(job["image_end_b64"])}
        elif job.get("image_end_path"):
            spec["image_end"] = {"path": job["image_end_path"]}
        if job.get("first_picture_rgb_path") or job.get("last_picture_rgb_path"):
            # IPC 1.6: the pictures as raw pixels at the job's size, for a core that advertises pictures.h3 (it encodes them itself). The pictures' originals still
            # ride as image_start / image_end records (here the same raw files: the core reads the pixels, not the records, and needs the records to see which
            # pictures the job has), so the originals' bytes are not sent a second time.
            if job.get("first_picture_rgb_path"):
                spec["first_picture_rgb"] = {"path": job["first_picture_rgb_path"]}
                spec["image_start"] = {"path": job["first_picture_rgb_path"]}
            if job.get("last_picture_rgb_path"):
                spec["last_picture_rgb"] = {"path": job["last_picture_rgb_path"]}
                spec["image_end"] = {"path": job["last_picture_rgb_path"]}
        if job.get("guide_frames"):
            spec["guide_frames"] = [{"inline_bytes": _b64_to_bytes(frame)}
                                    for frame in job["guide_frames"]]
        # v1.1 (Z-110): staged hybrid states, the camera preset and the LoRA stack. The
        # staged tensors travel as store paths - the core reads them itself.
        if job.get("text_hidden_states_path"):
            spec["text_hidden_states"] = {"path": job["text_hidden_states_path"]}
        if job.get("negative_text_hidden_states_path"):
            spec["negative_text_hidden_states"] = {"path": job["negative_text_hidden_states_path"]}
        if job.get("text_token_ids"):
            # IPC 1.4: the prompt's token ids for a core that runs the text encoder itself, inline as int32 little endian
            ids = [int(i) for i in job["text_token_ids"]]
            spec["text_token_ids"] = {"inline_bytes": struct.pack(f"<{len(ids)}i", *ids)}
        if job.get("negative_token_ids"):
            # IPC 1.7: the negative prompt's token ids, same inline form, for routes with a CFG leg
            nids = [int(i) for i in job["negative_token_ids"]]
            spec["negative_token_ids"] = {"inline_bytes": struct.pack(f"<{len(nids)}i", *nids)}
        if job.get("decode_outputs"):
            # IPC 1.5: the core decodes the H3 clip itself (capability decode.h3) and answers with its frames and waveform as files
            spec["decode_outputs"] = True
        if job.get("camera_motion"):
            # M1-060: when text hidden states are staged, the prompt has already folded the move tokens;
            # the core expects "static" (or empty) so validate_h3_job / validate_two_stage_job accepts the spec.
            from ..engine_bridge import resolve_family
            if job.get("text_hidden_states_path") and resolve_family(job.get("model_id") or "") != "wan22":
                spec["camera_motion"] = "static"
            else:
                spec["camera_motion"] = str(job["camera_motion"])
        if job.get("loras"):
            # v1.3 (Z-175): the descriptor carries the absolute file resolve_loras
            # picked, so the core inspects the file the gateway validated instead of
            # re-guessing the store. dispatch_generate has already validated the set
            # through set_pending_loras with the same resolver, so this resolve only
            # hands back the accepted paths. rank and alpha stay 0 = "not declared"
            # (Z-179 ruling): the adapter file's own tensors decide them - the gateway
            # does not copy metadata alpha, which can contradict the file.
            from ..engine_bridge import resolve_loras
            spec["loras"] = [{"name": entry["name"], "strength": entry["strength"],
                              "path": entry["path"], "rank": 0, "alpha": 0}
                             for entry in resolve_loras(job["loras"])]
        # v1.2 (Z-141/Z-128): the H3 hybrid handoff. The staged token tags and the
        # deterministic CPU noise tape travel as store paths (the core reads them
        # itself); the attention contract and the conditioning latents complete the spec.
        if job.get("text_token_tags_path"):
            spec["text_token_tags"] = {"path": job["text_token_tags_path"]}
        if job.get("initial_video_noise_path"):
            spec["initial_video_noise"] = {"path": job["initial_video_noise_path"]}
        if job.get("initial_audio_noise_path"):
            spec["initial_audio_noise"] = {"path": job["initial_audio_noise_path"]}
        if job.get("first_frame_latent_path"):
            spec["first_frame_latent"] = {"path": job["first_frame_latent_path"]}
        if job.get("end_frame_latent_path"):
            spec["end_frame_latent"] = {"path": job["end_frame_latent_path"]}
        # Z-831: FastH3 Omni multi-reference image conditioning (up to 9 reference images)
        ref_paths = job.get("image_ref_latent_paths") or [
            job[f"reference_image_{i}_latent_path"]
            for i in range(10)
            if job.get(f"reference_image_{i}_latent_path")
        ]
        if ref_paths:
            spec["image_refs"] = [{"path": p} for p in ref_paths]

        # v1.5: the core's own picture stage: the pictures as files of prepared pixels (a core that advertised ltx.picture_encode encodes them itself);
        # a picture goes either as these or as its staged latent above, not both
        if job.get("first_frame_pixels_path"):
            spec["first_frame_pixels"] = {"path": job["first_frame_pixels_path"]}
        if job.get("end_frame_pixels_path"):
            spec["end_frame_pixels"] = {"path": job["end_frame_pixels_path"]}
        if job.get("attention_mode"):
            spec["attention_mode"] = str(job["attention_mode"])
        if job.get("attention_sparsity") is not None:
            spec["attention_sparsity"] = float(job["attention_sparsity"])
        # Z-278 / Z-820: fast byte reduction and dynamic GPU tier
        if job.get("byte_reduction") and job.get("byte_reduction") != "off":
            spec["byte_reduction"] = str(job["byte_reduction"])
        if job.get("gpu_tier"):
            spec["gpu_tier"] = str(job["gpu_tier"])
        return spec

    # ---- event consumption ----------------------------------------------------
    def pump_until(self, predicate, *, emit=None, timeout_s: float,
                   timeout_message: str) -> dict:
        """Relay queued events through ``emit`` until ``predicate(event)`` is
        true; return that event. Surfaces worker_error events from a dead
        channel as :class:`P.ProtocolError` so a caller never waits silently."""
        deadline = time.monotonic() + timeout_s
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise P.ProtocolError(f"timed out waiting for {timeout_message}")
            try:
                event = self._events.get(timeout=remaining)
            except _queue.Empty:
                continue
            if event.get("event") == "worker_error" and "native core" in str(event.get("error", "")):
                raise P.ProtocolError(str(event.get("error")))
            if emit is not None:
                try:
                    emit(event)
                except Exception:
                    pass                                   # a slow consumer never stalls the pump
            if predicate(event):
                return event

    # ---- shared-memory payloads ------------------------------------------------
    def attach_region(self, region: dict) -> bytes:
        """Read one shared-memory window named by a PayloadRef descriptor
        (plan section 4.1). The range is validated before any read; a window
        outside its object raises RegionOutOfRange."""
        return read_shared_region(region)

    # ---- teardown ----------------------------------------------------------------
    def healthy(self) -> bool:
        return not self._closed.is_set() and self._control_error is None

    def close(self):
        if self._closed.is_set():
            return
        self._closed.set()
        self.control.close()
        self.events_ch.close()


class JobFailed(Exception):
    def __init__(self, job_id: str, error: str):
        super().__init__(f"native job {job_id} failed: {error}")
        self.job_id = job_id
        self.error = error


class JobCancelled(Exception):
    def __init__(self, job_id: str, cancel_latency_ms: float | None):
        super().__init__(f"native job {job_id} cancelled")
        self.job_id = job_id
        self.cancel_latency_ms = cancel_latency_ms


class JobRejected(Exception):
    def __init__(self, job_id: str, reason: str):
        super().__init__(f"native job {job_id} rejected: {reason}")
        self.job_id = job_id
        self.reason = reason


def read_shared_region(region: dict) -> bytes:
    """Attach to a named shared-memory window and copy out its bytes.

    Windows attaches through the stdlib's named file-mapping wrapper; POSIX
    mmaps the segment under /dev/shm directly (no resource-tracker coupling:
    the window's lifetime belongs to the core, never to this reader)."""
    region_id = region.get("region_id") or ""
    if not region_id:
        raise P.ProtocolError("shared region descriptor names no region")
    offset = int(region.get("offset") or 0)
    length = int(region.get("length") or 0)
    if length <= 0:
        raise P.ProtocolError(f"shared region {region_id}: non-positive length {length}")
    data = _read_window(region_id, offset, length)
    crc = region.get("crc32") or 0
    if crc:
        import zlib
        actual = zlib.crc32(data) & 0xFFFFFFFF
        if actual != int(crc):
            raise P.ProtocolError(f"shared region {region_id}: crc mismatch "
                                  f"(header {int(crc):#x}, actual {actual:#x})")
    return data


def _read_window(region_id: str, offset: int, length: int) -> bytes:
    import sys
    if sys.platform == "win32":
        from multiprocessing.shared_memory import SharedMemory
        try:
            shm = SharedMemory(name=region_id)
        except (FileNotFoundError, OSError) as exc:
            raise P.ProtocolError(f"shared region {region_id} is not mapped: {exc}") from exc
        try:
            size = shm.size
            if offset > size or length > size - offset:
                raise RegionOutOfRange(region_id, offset, length, size)
            return bytes(shm.buf[offset:offset + length])
        finally:
            shm.close()          # attach only: this reader never unlinks the core's window
    import mmap
    path = f"/dev/shm/{region_id}"
    try:
        with open(path, "rb") as fh:
            with mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as view:
                size = view.size()
                if offset > size or length > size - offset:
                    raise RegionOutOfRange(region_id, offset, length, size)
                return view[offset:offset + length]
    except FileNotFoundError as exc:
        raise P.ProtocolError(f"shared region {region_id} is not mapped: {exc}") from exc


class RegionOutOfRange(P.ProtocolError):
    def __init__(self, region_id: str, offset: int, length: int, size: int):
        super().__init__(
            f"shared region {region_id}: window offset {offset} + length {length} leaves the "
            f"{size} byte object")
        self.region_id = region_id

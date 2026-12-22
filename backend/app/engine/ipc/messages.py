"""Protocol messages: the Python mirror of ``ipc/proto/zethus_ipc.proto``.

Field numbers here ARE the wire contract — they must match the .proto exactly.
The registry-driven codec (``wire.py``) encodes/decodes plain dicts against
these tables. High-rate events (step_progress, vram) and the large-payload
latent frames are typed; the long tail of lifecycle events travels as its
exact JSON so event semantics are preserved byte for byte (plan section 4.3).
"""
from __future__ import annotations

import json
import time
import uuid
import zlib

from . import protocol as P
from . import wire

REGISTRY: dict[str, dict[int, tuple[str, str]]] = {
    "Envelope": {
        1: ("protocol_major", "v"),
        2: ("protocol_minor", "v"),
        3: ("kind", "v"),
        4: ("schema_revision", "v"),
        5: ("request_id", "s"),
        6: ("job_id", "s"),
        7: ("sequence", "v"),
        8: ("monotonic_ns", "v"),
        9: ("capability_epoch", "v"),
        10: ("payload_length", "v"),
        11: ("payload_crc32", "v"),
        12: ("trace_id", "s"),
        13: ("parent_span_id", "s"),
        14: ("payload", "b"),
    },
    "Capability": {
        1: ("key", "s"),
        2: ("value", "s"),
    },
    "Hello": {
        1: ("implementation", "s"),
        2: ("major", "v"),
        3: ("minor", "v"),
        4: ("capabilities", "*m:Capability"),
        5: ("auth_token", "s"),
    },
    "HelloOk": {
        1: ("major", "v"),
        2: ("minor", "v"),
        3: ("capability_epoch", "v"),
        4: ("capabilities", "*m:Capability"),
    },
    "Reject": {
        1: ("code", "v"),
        2: ("detail", "s"),
        3: ("offending_sequence", "v"),
    },
    # --- commands (plan section 4.3: the eight preserved worker commands) ---
    "Command": {
        1: ("generate", "m:GenerateSpec"),
        2: ("cancel", "m:CancelCmd"),
        3: ("settings", "m:SettingsCmd"),
        4: ("upscale", "m:UpscaleSpec"),
        5: ("enhance_prompt", "m:EnhancePromptSpec"),
        6: ("benchmark", "m:BenchmarkCmd"),
        7: ("shutdown", "m:ShutdownCmd"),
        8: ("ping", "m:PingCmd"),
    },
    "GenerateSpec": {
        1: ("model_id", "s"),
        2: ("prompt", "s"),
        3: ("negative_prompt", "s"),
        4: ("steps", "v"),
        5: ("width", "v"),
        6: ("height", "v"),
        7: ("seed", "i"),                     # int64; negative = the engine picks one
        8: ("cfg", "d"),
        9: ("denoising_strength", "d"),
        10: ("frames", "v"),
        11: ("format", "s"),
        12: ("teacache", "B"),
        13: ("image_start", "m:PayloadRef"),
        14: ("image_end", "m:PayloadRef"),
        15: ("guide_frames", "*m:PayloadRef"),
        16: ("guide_mode", "s"),
        17: ("mask", "m:PayloadRef"),
        18: ("base_image", "m:PayloadRef"),
        19: ("prompt_enhancer", "s"),
        20: ("rgba", "B"),
        # v1.1 (Z-110): the hybrid text pre-stage and the Studio's camera/LoRA conditioning
        21: ("text_hidden_states", "m:PayloadRef"),
        22: ("negative_text_hidden_states", "m:PayloadRef"),
        23: ("camera_motion", "s"),
        24: ("loras", "*m:LoraSpec"),
        # v1.2 (Z-131): the H3 hybrid handoff - the encoder's per-token tags, the deterministic
        # CPU noise tape, the attention contract and the first/end frame conditioning latents
        25: ("text_token_tags", "m:PayloadRef"),
        26: ("initial_video_noise", "m:PayloadRef"),
        27: ("initial_audio_noise", "m:PayloadRef"),
        28: ("attention_mode", "s"),
        # the .proto spells this float (fixed32). wire.py decodes a fixed32 frame natively for
        # any float kind; the Python encoder writes a double, which a float-spelled peer skips
        # as an unknown field - safe for the default 0.0 (absent under proto3), and a nonzero
        # override only travels once wire.py grows a fixed32 kind
        29: ("attention_sparsity", "d"),
        30: ("first_frame_latent", "m:PayloadRef"),
        31: ("end_frame_latent", "m:PayloadRef"),
        32: ("image_refs", "*m:PayloadRef"),
        # v1.4: the core's own text stage: <bos> and the prompt's token ids as inline int32 little endian (inline_bytes)
        33: ("text_token_ids", "m:PayloadRef"),
        # v1.5: the core decodes the clip itself (H3 families, capability decode.h3): frames and waveform files beside the latents
        34: ("decode_outputs", "B"),
        # v1.8: the dit2d stills' CFG leg: the negative prompt's token ids, same inline form as tag 33
        35: ("negative_token_ids", "m:PayloadRef"),
        # v1.6: the core's picture stage (H3 families, capability pictures.h3): the job's first and last pictures as raw 8-bit RGB files at the job's size
        36: ("first_picture_rgb", "m:PayloadRef"),
        37: ("last_picture_rgb", "m:PayloadRef"),
        # v1.7: the LTX core's own picture stage (capability ltx.picture_encode): the start and the end picture as the path of a file of prepared float32
        # pixels (both stages' sizes)
        38: ("first_frame_pixels", "m:PayloadRef"),
        39: ("end_frame_pixels", "m:PayloadRef"),
    },
    "LoraSpec": {
        1: ("name", "s"),
        2: ("strength", "D"),
        # v1.3 (Z-175): what the core needs to take the adapter in; all three optional on the wire
        3: ("path", "s"),                      # the absolute file the gateway resolved `name` to
        4: ("rank", "v"),                      # the adapter's rank as the gateway read it; 0 = not declared, else 1..512
        5: ("alpha", "d"),                     # lora_alpha; 0 = not declared (the file's own alpha, else alpha = r), else <= 1024
    },
    "CancelCmd": {
        1: ("job_id", "s"),
        2: ("reason", "s"),
    },
    "SettingsCmd": {
        1: ("memory_profile", "v"),
        2: ("attention", "s"),
        3: ("resident_budget_mb", "v"),        # Z-188: MB the next job may keep resident (the block bank); 0 = not given (no bank)
    },
    "UpscaleSpec": {
        1: ("mode", "s"),
        2: ("input_path", "s"),
        3: ("input", "m:PayloadRef"),          # a still for fast4x / image2x
        4: ("fps", "d"),
        5: ("format", "s"),
        6: ("scale", "d"),
    },
    "EnhancePromptSpec": {
        1: ("prompt", "s"),
        2: ("mode", "s"),
        3: ("image", "m:PayloadRef"),
        4: ("seed", "i"),
        5: ("family", "s"),
        6: ("generation_kind", "s"),
        # the reasoning allowance a request names (handoff Section 5): absent = the family's own, 0 = none. It is written with
        # explicit presence ("I"), so a named 0 reaches the wire instead of being left out like a default. Only a request that
        # names one carries the field; a core built before it does not advertise `prompt.enhancer.thinking` and is not sent one
        7: ("thinking_tokens", "I"),
    },
    "BenchmarkCmd": {
        1: ("iterations", "v"),
    },
    "ShutdownCmd": {
        1: ("graceful", "B"),
    },
    "PingCmd": {
        1: ("nonce", "v"),
    },
    # --- payloads -----------------------------------------------------------
    "PayloadRef": {
        1: ("inline_bytes", "b"),              # small payloads travel here
        2: ("region", "m:SharedRegion"),       # large payloads: named shared-memory window
        3: ("path", "s"),                      # a store path / /outputs URL the core reads itself
    },
    "SharedRegion": {
        1: ("region_id", "s"),
        2: ("offset", "v"),
        3: ("length", "v"),
        4: ("media_type", "s"),
        5: ("generation", "v"),                # allocator generation the window belongs to
        6: ("crc32", "v"),
    },
    # --- events -------------------------------------------------------------
    "Event": {
        1: ("name", "s"),
        2: ("job_id", "s"),
        3: ("ts_unix_ns", "v"),
        4: ("mode", "s"),                      # execution mode that produced it: native | legacy
        5: ("reason", "s"),                    # route/failure reason where one exists
        10: ("step_progress", "m:StepProgress"),
        11: ("vram", "m:VramSample"),
        12: ("latent_frame", "m:LatentFrame"),
        13: ("outcome", "m:JobOutcome"),
        14: ("generic", "m:GenericEvent"),
    },
    "StepProgress": {
        1: ("step", "v"),
        2: ("total_steps", "v"),
        3: ("step_time_s", "D"),
        4: ("eta_seconds", "D"),
        5: ("tflops_sustained", "D"),
        6: ("vram_dedicated_mb", "D"),
        7: ("vram_shared_mb", "D"),       # the spill reading the guard judges; 0.0 is the acceptance signal
        8: ("status", "s"),
        9: ("phase", "s"),
        10: ("pass_no", "v"),
    },
    "VramSample": {
        1: ("vram_dedicated_mb", "D"),
        2: ("vram_shared_mb", "D"),
        3: ("vram_shared_process_mb", "D"),
        4: ("vram_shared_system_mb", "D"),
        5: ("vram_pinned_registered_mb", "D"),
        6: ("vram_pinned_allocator_mb", "D"),
        7: ("vram_shared_allowance_mb", "D"),
    },
    "LatentFrame": {
        1: ("step", "v"),
        2: ("frame_idx", "v"),
        3: ("payload", "m:PayloadRef"),        # webp; the WS binary keeps its 8-byte little-endian header
    },
    "JobOutcome": {
        1: ("status", "s"),                    # job_started | job_completed | job_failed | job_cancelled |
                                               # job_rejected | job_released | cancel_ack | worker_ready | ...
        2: ("result_json", "b"),               # the event's remaining fields, compact JSON (UTF-8)
        3: ("error", "s"),
        4: ("cancel_latency_ms", "d"),
        5: ("flag_set_ms", "d"),
        6: ("wall_s", "d"),
        # v1.2 (Z-131): the core's final denoised latents as staged safetensors refs, which the
        # Python post-stage decodes. They travel typed, NOT inside result_json, so a 1.1 gateway
        # finds result_json without them (it has no post-stage to run anyway)
        7: ("output_video_latent", "m:PayloadRef"),
        8: ("output_audio_latent", "m:PayloadRef"),
    },
    "GenericEvent": {
        1: ("json", "b"),                      # the whole original event dict minus event/job_id/ts
    },
}


# --- envelope helpers -------------------------------------------------------------------
def new_request_id() -> str:
    return uuid.uuid4().hex


def encode_envelope(*, kind: int, payload: bytes, sequence: int, request_id: str = "",
                    job_id: str = "", capability_epoch: int = 0, trace_id: str = "",
                    parent_span_id: str = "", monotonic_ns: int | None = None,
                    major: int = P.PROTOCOL_MAJOR, minor: int = P.PROTOCOL_MINOR) -> bytes:
    return wire.encode_message(REGISTRY, "Envelope", {
        "protocol_major": major,
        "protocol_minor": minor,
        "kind": kind,
        "schema_revision": P.SCHEMA_REVISION,
        "request_id": request_id,
        "job_id": job_id,
        "sequence": sequence,
        "monotonic_ns": monotonic_ns if monotonic_ns is not None else time.perf_counter_ns(),
        "capability_epoch": capability_epoch,
        "payload_length": len(payload),
        "payload_crc32": zlib.crc32(payload) & 0xFFFFFFFF,
        "trace_id": trace_id,
        "parent_span_id": parent_span_id,
        "payload": payload,
    })


def decode_envelope(buf: bytes) -> dict:
    env = wire.decode_message(REGISTRY, "Envelope", buf)
    # structural validation before anyone trusts the payload (plan section 4.1);
    # FrameRejected carries the REJECT code the peer is answered with
    if env.get("payload_length", 0) != len(env.get("payload", b"")):
        raise P.FrameRejected(
            P.REJECT_CODE_FRAME_TOO_LARGE,
            f"envelope payload_length {env.get('payload_length')} does not match the "
            f"{len(env.get('payload', b''))} bytes carried")
    crc = zlib.crc32(env.get("payload", b"")) & 0xFFFFFFFF
    if env.get("payload_crc32", 0) != crc:
        raise P.FrameRejected(
            P.REJECT_CODE_PAYLOAD_CRC_MISMATCH,
            f"payload crc mismatch: header {env.get('payload_crc32'):#x}, actual {crc:#x}")
    return env


def capabilities_dict(caps: list[dict]) -> dict[str, str]:
    return {c["key"]: c.get("value", "") for c in caps or []}


def capabilities_list(d: dict[str, str]) -> list[dict]:
    return [{"key": k, "value": v} for k, v in (d or {}).items()]


def event_to_dict(evt: dict) -> dict:
    """A decoded Event message -> the exact event dict the gateway's telemetry
    hub consumes today (same names, same fields, same shapes)."""
    out: dict = {"event": evt.get("name", "")}
    if evt.get("job_id"):
        out["job_id"] = evt["job_id"]
    if evt.get("ts_unix_ns"):
        out["ts"] = evt["ts_unix_ns"] / 1e9
    if evt.get("mode"):
        out["execution_mode"] = evt["mode"]
    if evt.get("reason"):
        out["reason"] = evt["reason"]
    if evt.get("step_progress") is not None:
        out.update(_step_progress_dict(evt["step_progress"]))
    elif evt.get("vram") is not None:
        out.update({k: v for k, v in evt["vram"].items()})
    elif evt.get("latent_frame") is not None:
        frame = evt["latent_frame"]
        out.update({"step": frame.get("step", 0), "frame_idx": frame.get("frame_idx", 0)})
        payload = frame.get("payload") or {}
        if payload.get("inline_bytes"):
            out["webp"] = payload["inline_bytes"]
        elif payload.get("region"):
            out["region"] = payload["region"]   # the consumer attaches and reads the window itself
    elif evt.get("outcome") is not None:
        out.update(_outcome_dict(evt["outcome"]))
    elif evt.get("generic") is not None:
        try:
            extra = json.loads(bytes(evt["generic"].get("json", b"")) or b"{}")
        except ValueError:
            extra = {}
        if isinstance(extra, dict):
            out.update(extra)
    return out


def _step_progress_dict(sp: dict) -> dict:
    out = {"step": sp.get("step", 0), "total_steps": sp.get("total_steps", 0)}
    for src, dst in (("step_time_s", "step_time_s"), ("eta_seconds", "eta_seconds"),
                     ("tflops_sustained", "tflops_sustained"),
                     ("vram_dedicated_mb", "vram_dedicated_mb"), ("vram_shared_mb", "vram_shared_mb"),
                     ("status", "status"), ("phase", "phase"), ("pass_no", "pass_no")):
        if src in sp:
            out[dst] = sp[src]
    return out


def _outcome_dict(oc: dict) -> dict:
    out: dict = {"event": oc.get("status", "")}
    try:
        extra = json.loads(bytes(oc.get("result_json", b"")) or b"{}")
    except ValueError:
        extra = {}
    if isinstance(extra, dict):
        out.update(extra)
    if oc.get("error"):
        out["error"] = oc["error"]
    for src in ("cancel_latency_ms", "flag_set_ms", "wall_s"):
        if src in oc:
            out[src] = oc[src]
    # v1.2 typed latent refs (Z-131): a 1.2 core sets them here instead of inside result_json;
    # a hand-built frame that carries both is resolved in favour of the typed field
    for name in ("output_video_latent", "output_audio_latent"):
        if oc.get(name) is not None:
            out[name] = oc[name]
    return out


def dict_to_event(event: dict, *, mode: str = "native", reason: str = "") -> dict:
    """The inverse for the core side (and the mock): a gateway-style event dict
    -> an Event message dict ready for ``wire.encode_message``."""
    name = event.get("event", "")
    msg: dict = {
        "name": name,
        "job_id": event.get("job_id", ""),
        "ts_unix_ns": int((event.get("ts") or time.time()) * 1e9),
        "mode": mode,
        "reason": reason,
    }
    if name == "step_progress":
        msg["step_progress"] = {k: event[k] for k in
                                ("step", "total_steps", "step_time_s", "eta_seconds", "tflops_sustained",
                                 "vram_dedicated_mb", "vram_shared_mb", "status", "phase", "pass_no")
                                if k in event}
    elif name == "vram":
        msg["vram"] = {k: event[k] for k in
                       ("vram_dedicated_mb", "vram_shared_mb", "vram_shared_process_mb",
                        "vram_shared_system_mb", "vram_pinned_registered_mb",
                        "vram_pinned_allocator_mb", "vram_shared_allowance_mb")
                       if k in event}
    elif name == "latent_frame":
        msg["latent_frame"] = {
            "step": event.get("step", 0), "frame_idx": event.get("frame_idx", 0),
            "payload": {"inline_bytes": event.get("webp", b"")}}
    elif name in ("job_started", "job_completed", "job_failed", "job_cancelled",
                  "job_rejected", "job_released", "cancel_ack", "worker_ready",
                  "worker_stopped", "settings_queued"):
        oc: dict = {"status": name}
        rest = {k: v for k, v in event.items() if k not in ("event", "job_id", "ts")}
        # v1.2 (Z-131): the two latent refs leave result_json and travel typed - a 1.1
        # gateway must find result_json without them (it has no post-stage to run)
        for latent_field in ("output_video_latent", "output_audio_latent"):
            if isinstance(rest.get(latent_field), dict):
                oc[latent_field] = rest.pop(latent_field)
        oc["result_json"] = json.dumps(rest, separators=(",", ":")).encode("utf-8")
        if "error" in event:
            oc["error"] = str(event["error"])
        for src in ("cancel_latency_ms", "flag_set_ms", "wall_s"):
            if src in event:
                oc[src] = float(event[src])
        msg["outcome"] = oc
    else:
        rest = {k: v for k, v in event.items() if k not in ("event", "job_id", "ts")}
        msg["generic"] = {"json": json.dumps(rest, separators=(",", ":")).encode("utf-8")}
    return msg

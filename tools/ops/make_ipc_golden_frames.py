"""Generate the canonical IPC wire vectors Cursor implements against.

Writes ``backend/app/engine/ipc/proto/golden_frames.json``: complete frames
(length prefix + envelope bytes, hex) for every message shape a zethus-core
must produce or parse, encoded BY the gateway's own codec so the vectors are
provably what the Python side emits and accepts. Regenerate after any
protocol change and commit both:

    python tools/ops/make_ipc_golden_frames.py

The C++ side should decode these byte-for-byte (see
``backend/app/engine/ipc/CONFORMANCE.md`` and ``tools/ops/probe_core_live.py``).
"""
from __future__ import annotations

import json
import struct
import sys
import zlib
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[2] / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from app.engine.ipc import messages, wire                  # noqa: E402
from app.engine.ipc import protocol as P                   # noqa: E402

OUT = BACKEND / "app" / "engine" / "ipc" / "proto" / "golden_frames.json"


def frame(kind: int, payload_msg: str, payload_values: dict, *, sequence: int,
          job_id: str = "", request_id: str = "", capability_epoch: int = 0,
          major: int = P.PROTOCOL_MAJOR, minor: int = P.PROTOCOL_MINOR) -> dict:
    payload = wire.encode_message(messages.REGISTRY, payload_msg, payload_values)
    envelope = messages.encode_envelope(kind=kind, payload=payload, sequence=sequence,
                                        job_id=job_id, request_id=request_id,
                                        capability_epoch=capability_epoch,
                                        major=major, minor=minor)
    decoded_env = wire.decode_message(messages.REGISTRY, "Envelope", envelope)
    decoded_payload = wire.decode_message(messages.REGISTRY, payload_msg, payload)
    return {
        "kind": P.KIND_NAMES.get(kind, str(kind)),
        "payload_message": payload_msg,
        "payload_fields": _plain(decoded_payload),
        "envelope_fields": {
            "protocol_major": decoded_env.get("protocol_major", 0),
            "protocol_minor": decoded_env.get("protocol_minor", 0),
            "kind": decoded_env.get("kind", 0),
            "schema_revision": decoded_env.get("schema_revision", 0),
            "request_id": decoded_env.get("request_id", ""),
            "job_id": decoded_env.get("job_id", ""),
            "sequence": decoded_env.get("sequence", 0),
            "capability_epoch": decoded_env.get("capability_epoch", 0),
            "payload_length": decoded_env.get("payload_length", 0),
            "payload_crc32": f"{decoded_env.get('payload_crc32', 0):#010x}",
        },
        "prefix_hex": envelope[:4].hex(),
        "envelope_hex": envelope.hex(),
        "frame_hex": struct.pack("<I", len(envelope)).hex() + envelope.hex(),
        "payload_hex": payload.hex(),
        "payload_crc32": f"{zlib.crc32(payload) & 0xFFFFFFFF:#010x}",
    }


def _plain(value):
    """JSON-safe view of decoded message dicts (bytes -> hex with a marker)."""
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_plain(v) for v in value]
    if isinstance(value, bytes):
        return {"hex": value.hex()}
    return value


def main() -> int:
    vectors = {
        "_meta": {
            "protocol": f"{P.PROTOCOL_MAJOR}.{P.PROTOCOL_MINOR}",
            "generated_by": "tools/ops/make_ipc_golden_frames.py",
            "regenerate": "python tools/ops/make_ipc_golden_frames.py",
            "notes": [
                "frame = 4-byte little-endian unsigned length prefix + exactly that many "
                "envelope bytes (frame_hex = prefix_hex + envelope_hex).",
                "payload_crc32 is CRC-32/ISO-HDLC (zlib, boost::crc, most libc 'crc32'): "
                "poly reflected 0xEDB88320, init 0xFFFFFFFF, final xor 0xFFFFFFFF.",
                "sequence is per sender per channel, strictly increasing; the handshake "
                "frames are sequence 1 on their channel.",
                "vram fields are proto3 'optional' (explicit presence): a spill of 0.0 "
                "MUST reach the wire - see event_step_progress.",
            ],
        },
        # --- gateway -> core: the HELLO the gateway sends on both channels ------
        "hello_gateway": frame(P.MESSAGE_KIND_HELLO, "Hello", {
            "implementation": P.GATEWAY_IMPLEMENTATION,
            "major": P.PROTOCOL_MAJOR, "minor": P.PROTOCOL_MINOR,
            "capabilities": [{"key": "protocol", "value": "1.0"}],
            "auth_token": "",
        }, sequence=1),
        # --- core -> gateway: the HELLO_OK answering each channel ---------------
        "hello_ok_core": frame(P.MESSAGE_KIND_HELLO_OK, "HelloOk", {
            "major": P.PROTOCOL_MAJOR, "minor": P.PROTOCOL_MINOR,
            "capability_epoch": 1,
            "capabilities": [
                {"key": "implementation", "value": "zethus-core"},
                {"key": "protocol", "value": "1.0"},
                {"key": "model.ltx25_distilled", "value": "e2e_verified"},
            ],
        }, sequence=1),
        # --- gateway -> core: ping command (control channel) --------------------
        "command_ping": frame(P.MESSAGE_KIND_COMMAND, "Command", {
            "ping": {"nonce": 7},
        }, sequence=2),
        # --- core -> gateway: pong event (event channel; nonce via generic json) -
        "event_pong": frame(P.MESSAGE_KIND_EVENT, "Event", {
            "name": "pong",
            "job_id": "",
            "ts_unix_ns": 0,
            "mode": "native",
            "generic": {"json": b'{"nonce":7}'},
        }, sequence=2),
        # --- core -> gateway: step_progress with the zero-spill value on wire ---
        "event_step_progress": frame(P.MESSAGE_KIND_EVENT, "Event", {
            "name": "step_progress",
            "job_id": "zethus_job_example",
            "ts_unix_ns": 1735689600_000000000,
            "mode": "native",
            "step_progress": {"step": 1, "total_steps": 8, "step_time_s": 0.25,
                              "eta_seconds": 1.75, "tflops_sustained": 91.9,
                              "vram_dedicated_mb": 4096.0, "vram_shared_mb": 0.0},
        }, sequence=3, job_id="zethus_job_example"),
        # --- v1.1 (Z-110): a hybrid generate with staged text states ----------------
        "command_generate_hybrid": frame(P.MESSAGE_KIND_COMMAND, "Command", {
            "generate": {"model_id": "ltx25_distilled", "prompt": "a lighthouse in fog",
                         "steps": 8, "width": 640, "height": 384, "seed": 1234,
                         "text_hidden_states": {"path": "S:/Zethus/Temp/ipc_staging/job/text_hidden_states.safetensors"},
                         "negative_text_hidden_states": {"path": "S:/Zethus/Temp/ipc_staging/job/negative_text_hidden_states.safetensors"},
                         "camera_motion": "zoomin",
                         "loras": [{"name": "style.safetensors", "strength": 0.8}]},
        }, sequence=2, job_id="zethus_job_hybrid_example"),
        # --- v1.3 (Z-175): the adapter descriptor with its resolved file, rank and alpha, beside a
        #     1.2-shaped entry (name and strength only) that a 1.2 gateway would send ---------------
        "command_generate_adapters": frame(P.MESSAGE_KIND_COMMAND, "Command", {
            "generate": {"model_id": "conformance", "prompt": "a lighthouse in fog",
                         "steps": 2, "width": 64, "height": 64, "seed": 7,
                         "loras": [{"name": "style.safetensors", "strength": 0.8,
                                    "path": "S:/Zethus/ckpts/loras/ltx2/style.safetensors",
                                    "rank": 32, "alpha": 16.0},
                                   {"name": "plain.safetensors", "strength": -0.25}]},
        }, sequence=2, job_id="zethus_job_adapters_example"),
        # --- v1.4: the core's own text stage: the prompt's token ids (<bos> = 2, then the prompt's) as inline
        #     int32 little endian instead of staged hidden states ------------------------------------------
        "command_generate_core_text": frame(P.MESSAGE_KIND_COMMAND, "Command", {
            "generate": {"model_id": "ltx25_distilled", "prompt": "a lighthouse in fog",
                         "steps": 8, "width": 640, "height": 384, "seed": 1234,
                         "text_token_ids": {"inline_bytes": struct.pack("<4i", 2, 1000, 258884, 7)}},
        }, sequence=2, job_id="zethus_job_core_text_example"),
        # --- v1.5: the core decodes an H3 clip itself: GenerateSpec.decode_outputs (tag 34), beside the staged noise tape ---
        "command_generate_core_decode": frame(P.MESSAGE_KIND_COMMAND, "Command", {
            "generate": {"model_id": "h3_eros", "prompt": "a calm beach at sunrise",
                         "steps": 20, "width": 832, "height": 480, "seed": 1234, "frames": 22,
                         "initial_video_noise": {"path": "S:/Temp/ipc_staging/zethus_job_core_decode_example/video_noise.safetensors"},
                         "initial_audio_noise": {"path": "S:/Temp/ipc_staging/zethus_job_core_decode_example/audio_noise.safetensors"},
                         "text_token_ids": {"inline_bytes": struct.pack("<4i", 32, 19300, 11321, 518)},
                         "decode_outputs": True},
        }, sequence=2, job_id="zethus_job_core_decode_example"),
        # --- v1.6: the core's picture stage: the first and last pictures as raw 8-bit RGB files (tags 36 and 37), beside the prompt's ids and the pictures'
        #     records (image_start / image_end); no noise tape, no keyframe latent, no staged text ----------------------------------------------------------
        "command_generate_core_pictures": frame(P.MESSAGE_KIND_COMMAND, "Command", {
            "generate": {"model_id": "h3_eros", "prompt": "a calm beach at sunrise",
                         "steps": 20, "width": 832, "height": 480, "seed": 1234, "frames": 22,
                         "image_start": {"path": "S:/Temp/ipc_staging/zethus_job_core_pictures_example/first_picture.rgb"},
                         "image_end": {"path": "S:/Temp/ipc_staging/zethus_job_core_pictures_example/last_picture.rgb"},
                         "text_token_ids": {"inline_bytes": struct.pack("<8i", 27, 28, 151652, 151655, 151653, 32, 19300, 11321)},
                         "decode_outputs": True,
                         "first_picture_rgb": {"path": "S:/Temp/ipc_staging/zethus_job_core_pictures_example/first_picture.rgb"},
                         "last_picture_rgb": {"path": "S:/Temp/ipc_staging/zethus_job_core_pictures_example/last_picture.rgb"}},
        }, sequence=2, job_id="zethus_job_core_pictures_example"),
        # --- v1.7: the LTX core's own picture stage: the start and the end picture (image_start, image_end) as the
        #     path of a file of prepared float32 pixels each (tags 38 and 39), instead of the encoder's staged latents ------------
        "command_generate_core_ltx_pictures": frame(P.MESSAGE_KIND_COMMAND, "Command", {
            "generate": {"model_id": "ltx25_distilled", "prompt": "a lighthouse in fog",
                         "steps": 8, "width": 640, "height": 384, "seed": 1234, "denoising_strength": 0.75,
                         "image_start": {"path": "/outputs/lighthouse_start.png"},
                         "image_end": {"path": "/outputs/lighthouse_end.png"},
                         "first_frame_pixels": {"path": "S:/Zethus/Temp/ipc_staging/job/first_frame_pixels.safetensors"},
                         "end_frame_pixels": {"path": "S:/Zethus/Temp/ipc_staging/job/end_frame_pixels.safetensors"}},
        }, sequence=2, job_id="zethus_job_core_ltx_pictures_example"),
        # --- either side: REJECT of a replayed sequence --------------------------
        "reject_sequence_replayed": frame(P.MESSAGE_KIND_REJECT, "Reject", {
            "code": P.REJECT_CODE_SEQUENCE_REPLAYED,
            "detail": "sequence 1 replays 1",
            "offending_sequence": 1,
        }, sequence=9),
    }
    OUT.write_text(json.dumps(vectors, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(vectors) - 1} vectors)")
    for name, vec in vectors.items():
        if name.startswith("_"):
            continue
        print(f"  {name:28s} frame {len(vec['frame_hex']) // 2:3d} B  "
              f"crc {vec['payload_crc32']}  seq {vec['envelope_fields']['sequence']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Wire constants of the gateway <-> native-core protocol (version 1.0).

The contract lives in ``ipc/proto/zethus_ipc.proto``; this module carries the
numbers and names both the Python side and the C++ side must agree on, so the
wire never depends on a generated file. Everything here is torch-free, stdlib
only, and safe to import from the FastAPI gateway (AGENTS.md rule 3).

See ``docs/NATIVE_BACKEND_ARCHITECTURE_PLAN.md`` sections 3 and 4: length
prefixed protobuf envelopes over two channels (control + events), with large
payloads named by shared-memory descriptors instead of travelling inline.
"""
from __future__ import annotations

import os
import sys

PROTOCOL_MAJOR = 1
PROTOCOL_MINOR = 9                 # 1.1: hybrid staging fields on GenerateSpec (Z-110)
                                  # 1.2: H3 hybrid tape fields (Z-131): GenerateSpec tags 25..31
                                  #      (token tags, initial video/audio noise, attention mode
                                  #      and sparsity, first/end frame latents) and JobOutcome's
                                  #      typed output_video_latent / output_audio_latent refs
                                  # 1.3: the adapter descriptor (Z-175): LoraSpec tags 3..5
                                  #      (path, rank, alpha); GenerateSpec.loras stays tag 24
                                  # 1.4: the core's own text stage: GenerateSpec tag 33 (text_token_ids,
                                  #      inline int32 ids); sent only to a core that advertises the
                                  #      capability text.gemma4 (LTX 2.5) or text.qwen3vl (H3)
                                  #      (the first-frame stage, capability ltx.first_frame, adds no field:
                                  #      the staged picture rides first_frame_latent, which is 1.2's; nor does
                                  #      the last-frame stage, capability ltx.last_frame: end_frame_latent)
                                  # 1.5: the core decodes an H3 clip itself: GenerateSpec tag 34 (decode_outputs);
                                  #      sent only to a core that advertises the capability decode.h3
                                  # 1.6: the core takes an H3 job's first and last pictures itself: GenerateSpec tags 36 and 37
                                  #      (first_picture_rgb, last_picture_rgb: raw 8-bit RGB files at the job's size);
                                  #      sent only to a core that advertises the capability pictures.h3
                                  # 1.7: the LTX core's own picture stage: GenerateSpec tags 38 and 39
                                  #      (first_frame_pixels, end_frame_pixels: the path of a file of prepared
                                  #      float32 pixels); sent only to a core that advertises the capability
                                  #      ltx.picture_encode, and never beside the staged latent of the same picture
                                  # 1.8: the dit2d stills' CFG leg: GenerateSpec tag 35 (negative_token_ids,
                                  #      inline int32 ids, same grounding splice as tag 33); a 1.7 core ignores it
                                  # 1.9: a Prompt+ rewrite's reasoning allowance: EnhancePromptSpec tag 7 (thinking_tokens,
                                  #      explicit presence: 0 is "no thinking", not "not named"); sent only when a request
                                  #      names one, and only to a core that advertises prompt.enhancer.thinking (the most it takes)
SCHEMA_REVISION = 1

# Envelope.kind — every frame on either channel carries exactly one of these.
MESSAGE_KIND_UNSPECIFIED = 0
MESSAGE_KIND_HELLO = 1        # either side -> peer, once per channel, before anything else
MESSAGE_KIND_HELLO_OK = 2     # peer accepted the handshake; carries its capabilities
MESSAGE_KIND_COMMAND = 3      # gateway -> core, control channel only
MESSAGE_KIND_EVENT = 4        # core -> gateway, event channel only
MESSAGE_KIND_REJECT = 5       # receiver refused a frame before allocation (plan section 4.1)

KIND_NAMES = {v: k.removeprefix("MESSAGE_KIND_").lower() for k, v in
              {k: v for k, v in globals().items() if k.startswith("MESSAGE_KIND_")}.items()}

# Envelope payload rejection codes (Reject.code).
REJECT_CODE_UNSPECIFIED = 0
REJECT_CODE_PROTOCOL_MAJOR_MISMATCH = 1
REJECT_CODE_FRAME_TOO_LARGE = 2
REJECT_CODE_SEQUENCE_REPLAYED = 3
REJECT_CODE_PAYLOAD_CRC_MISMATCH = 4
REJECT_CODE_CAPABILITY_MISSING = 5
REJECT_CODE_REGION_OUT_OF_RANGE = 6
REJECT_CODE_SCHEMA_UNKNOWN = 7

REJECT_NAMES = {v: k.removeprefix("REJECT_CODE_").lower() for k, v in
                {k: v for k, v in globals().items() if k.startswith("REJECT_CODE_")}.items()}

# Command bodies (plan section 4.3 preserves these eight command semantics).
COMMAND_GENERATE = 1
COMMAND_CANCEL = 2
COMMAND_SETTINGS = 3
COMMAND_UPSCALE = 4
COMMAND_ENHANCE_PROMPT = 5
COMMAND_BENCHMARK = 6
COMMAND_SHUTDOWN = 7
COMMAND_PING = 8

# The preserved event names (plan section 4.3). The core may only emit these
# names, plus process-level ones the gateway already consumes (worker_ready,
# model_load, ...); the telemetry allow-list decides what reaches the studio.
PRESERVED_EVENTS = (
    "worker_ready", "job_started", "step_progress", "vram", "vram_violation",
    "latent_frame", "job_completed", "job_failed", "job_cancelled",
    "cancel_ack", "job_released",
)

# A frame whose envelope is larger than this is refused before any allocation
# (plan section 4.1). Previews are tens of kilobytes; a full guide clip of 64
# inline stills stays well under this.
DEFAULT_MAX_FRAME_BYTES = 64 * 1024 * 1024


def max_frame_bytes() -> int:
    env = os.environ.get("ZETHUS_CORE_MAX_FRAME_MB")
    if env and env.isdigit() and int(env) > 0:
        return int(env) * 1024 * 1024
    return DEFAULT_MAX_FRAME_BYTES


# --- endpoints ------------------------------------------------------------------------
# Windows: two named byte-mode pipes. POSIX: two unix-domain sockets in the
# temp directory. One endpoint per channel: control (gateway -> core commands,
# never back-pressured by bulk traffic) and events (core -> gateway).
PIPE_BASE = os.environ.get("ZETHUS_CORE_PIPE_BASE", "zethus-core")
SOCK_DIR = os.environ.get("ZETHUS_CORE_SOCK_DIR", "")


def control_endpoint() -> str:
    if sys.platform == "win32":
        return rf"\\.\pipe\{PIPE_BASE}-control"
    import tempfile
    directory = SOCK_DIR or tempfile.gettempdir()
    return os.path.join(directory, f"{PIPE_BASE}-control.sock")


def event_endpoint() -> str:
    if sys.platform == "win32":
        return rf"\\.\pipe\{PIPE_BASE}-events"
    import tempfile
    directory = SOCK_DIR or tempfile.gettempdir()
    return os.path.join(directory, f"{PIPE_BASE}-events.sock")


GATEWAY_IMPLEMENTATION = "zethus-gateway"
CORE_IMPLEMENTATION = "zethus-core"


def auth_token() -> str:
    """Optional shared secret carried in Hello. The pipe ACL is the primary
    control on Windows; the token guards a UDS endpoint in a shared temp dir."""
    return os.environ.get("ZETHUS_CORE_TOKEN", "")


class ProtocolError(Exception):
    """The peer spoke a protocol this client refuses (major mismatch, bad
    frame, replayed sequence, missing capability). The route fails explicitly —
    the gateway never falls back silently (plan section 1.1)."""


class FrameRejected(ProtocolError):
    """A received frame violated the envelope rules (plan section 4.1). The
    receiver answers with a REJECT of the same code; the stream stays aligned
    (framing is length-prefixed), so the session may continue."""

    def __init__(self, code: int, detail: str):
        super().__init__(f"{REJECT_NAMES.get(code, 'unknown')}: {detail}")
        self.code = code
        self.detail = detail


class NativeCoreUnavailable(ProtocolError):
    """No core answered on the endpoint: nothing is listening, or the
    handshake was refused. A native-routed job reports this as a failure
    naming the endpoint; it is never downgraded to the legacy worker."""

"""Model qualification routing: native core vs the supervised Python worker.

Policy lives in a manifest, not in code, so native promotion is reversible by
editing one file (plan section 3.4). A route entry qualifies one engine family
on one capability cell (plan section 12.1 labels) at one qualification state
(plan section 2.3 states, ordered). A family runs natively only when *all*
agree:

* the manifest names the family + this machine's cell, at a state at or above
  the minimum, and
* a connected core advertises the same family (capability ``model.<family>``
  at the same or better state) during handshake.

Anything else routes to the legacy Python worker **with an explicit reason**
that lands in the model catalogue and the job receipt. A route that says
native but finds no core fails the job — it never silently becomes a legacy
run (plan section 1.1).

Torch-free: the manifest read and the decision are plain file + dict work.
"""
from __future__ import annotations

import json
import math
import os
import sys
import threading
import time
from dataclasses import dataclass, field

from . import export_format

MANIFEST_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "native_routes.json")

# plan section 2.3: passing one state does not imply a later one; ordering is
# only about which of two cells is the stronger claim in the manifest.
QUALIFICATION_ORDER = (
    "build_verified", "operator_verified", "graph_verified", "e2e_verified",
    "memory_verified", "performance_qualified", "production_enabled",
)
DEFAULT_MINIMUM_QUALIFICATION = "e2e_verified"

# Hybrid routes split their components around the core handoff (Z-129): the pre-stage
# group runs in the Python worker BEFORE the job is handed over (the text encoder whose
# output crosses as staged safetensors), the post-stage group runs AFTER the core returns
# (the VAE decode + mux of the latents the core writes back). Every component a hybrid
# entry names must belong to one of the two groups - a name outside both is a manifest
# typo the worker would otherwise silently skip, so the route refuses it loudly.
HYBRID_PRESTAGE_COMPONENTS = ("text_encoder",)
HYBRID_POSTSTAGE_COMPONENTS = ("video_vae", "audio_vae")


def stage2_tokens(width: int, height: int, frames: int, guides: int = 0) -> int:
    """The LTX 2.5 core's stage-2 token count for a clip (Z-251): one latent frame per 8 pixel frames
    plus the first, one latent cell per 32 pixels with each side rounded up to a multiple of 64
    (``ltx25_pipeline.cpp`` kTimeScale 8, kSpaceScale 32, round_up_64). 832x512 at 145 frames is 19 x 26 x 16 =
    7,904 tokens; at 241 frames 12,896. A route entry that names ``max_stage2_tokens`` sends a bigger clip
    to the Python worker, with the number in the reason.

    ``guides`` is the number of pictures the core appends to the video stream as guides (the last frame, ``ltx.last_frame``): each one adds
    one latent frame's tokens after the clip's own, in both stages, so the joint pass carries that many more. The first frame replaces a
    frame of the clip and adds none."""
    def cells(pixels: int) -> int:
        return ((int(pixels) + 63) // 64 * 64) // 32
    return (((int(frames) - 1) // 8 + 1) + int(guides)) * cells(width) * cells(height)


def h3_tokens(width: int, height: int, frames: int, fps: float = 24.0) -> int:
    """The H3 core's token count for a clip, the part of it that grows with the clip: the video latent grid packed in 2x2 patches plus the audio
    latents the transformer carries twice. The prompt's own tokens (30 for the frozen workload, up to a few hundred for a long one) are not known
    until the text pre-stage has run and are not in it. 832x480 at 175 frames is 52 x 15 x 26 + 2 x 297 = 20,874 (the core's staged ``packed_tokens``
    for that job is 20,904, the 30 being the prompt). The geometry is the staged tape's own (``h3_hybrid.latent_geometry``), so this count and the
    tape the gateway stages cannot differ. A route entry that names ``max_h3_tokens`` sends a bigger clip to the Python worker, with the number in
    the reason."""
    from ..h3_hybrid import latent_geometry
    geometry = latent_geometry(int(frames), int(height), int(width), fps)
    return (geometry["latent_t"] * -(-geometry["latent_h"] // 2) * -(-geometry["latent_w"] // 2)
            + 2 * geometry["audio_t"])


# ---------------------------------------------------------------------------
# What the card can hold (every 5000-series part, owner msg-002)
# ---------------------------------------------------------------------------
# A token ceiling is the range one card's receipts qualify. The H3 core has no resident block bank to shrink on a smaller card: what its
# activations need is what the clip needs, and a 12 or 8 GB part has a smaller cap than the 16 GB board the ceiling was measured on
# (``config.vram_cap_for``: 2 GB left to the desktop, never above 85 % of what is installed). A clip inside the ceiling can therefore be
# more than a smaller card holds, and the core would meet that as an out-of-memory error in the middle of the job. An entry that carries a
# ``memory_model`` says what the core's own peak counters read at the token counts it was measured at, and ``route_for`` sends a clip whose
# expected peak is over THIS card's cap to the Python worker (which streams its weights), with both numbers in the reason, before anything
# runs. A call that names no shape, or hardware that names no cap, is granted as before.
def live_budget_mb(hardware: dict | None) -> float | None:
    """What the card has free for the core's run, in MB, when the caller read the card (``engine_bridge.with_live_card`` lays the reading on
    the hardware block as ``vram_budget_mb``: the free memory, which has what the desktop holds out of it, plus what the core already holds, less the
    headroom an operator may ask for (0 unless set)).
    None when the block carries no reading, which is every Windows block, a hand-pinned cap, and a card that could not be read."""
    if not hardware:
        return None
    try:
        budget = float(hardware.get("vram_budget_mb"))
    except (TypeError, ValueError):
        return None
    return budget if budget >= 0.0 else None


def card_cap_mb(hardware: dict | None) -> float | None:
    """What a run may use of the card, in MB: the live budget when the hardware block carries one (:func:`live_budget_mb`, owner msg-55: the memory
    the card has free at this minute, not an assumed cap), else the cap as the worker reports it: ``vram_cap_mb`` (which ``ZETHUS_VRAM_CAP_MB``
    pins), else the rule applied to the installed memory (``total_vram_mb``). None when the hardware block names none of them (no worker
    connected yet)."""
    if not hardware:
        return None

    def number(key: str) -> float:
        try:
            return float(hardware.get(key) or 0.0)
        except (TypeError, ValueError):
            return 0.0

    live = live_budget_mb(hardware)
    if live is not None:
        return live
    if number("vram_cap_mb") > 0.0:
        return number("vram_cap_mb")
    if number("total_vram_mb") > 0.0:
        from ... import config
        return float(config.vram_cap_for(number("total_vram_mb")))
    return None


def cap_source(hardware: dict | None) -> str | None:
    """Where :func:`card_cap_mb` got its figure: ``"live"`` (the card's free memory), ``"rule"`` (the worker's cap or the rule applied to the
    installed memory) or None (no figure)."""
    if live_budget_mb(hardware) is not None:
        return "live"
    return "rule" if card_cap_mb(hardware) is not None else None


def ceiling_is_advisory(entry: dict, hardware: dict | None) -> bool:
    """True when an entry's H3 token ceiling (``max_h3_tokens``) is a record of how far its receipts reach and not a refusal: the entry carries a
    measured ``memory_model`` and the card has been read, so the estimate against what is free decides (owner msg-55). Without a reading, or
    without a curve, the ceiling still refuses exactly as before. A model that says ``"ceiling_advisory": false`` keeps the ceiling a ceiling on a read card
    too (M1-044: the LTX entries' curves are floors that refuse what a busy card cannot hold, and the judged 20 s length stays the longest clip they take)."""
    model = entry.get("memory_model")
    return bool(model) and model.get("ceiling_advisory", True) is not False and live_budget_mb(hardware) is not None


def adapter_allowance_mb(model: dict, adapters: bool) -> float:
    """What a job's LoRAs add to the core's peak on top of the curve, from an entry's ``memory_model``: ``adapter_mb`` is a flat figure in MB
    (the difference the core's own peak counters read between a clip with an adapter and the same clip without, at the largest of the measured
    lengths, rounded up) and applies only to a job that carries a LoRA. 0 when the job has none, when the model names no figure, or when the
    figure is not a number (a manifest typo reads as no allowance: ``probe_route_shape`` pins the shipped figures)."""
    if not adapters:
        return 0.0
    try:
        return max(float(model.get("adapter_mb") or 0.0), 0.0)
    except (TypeError, ValueError):
        return 0.0


def desktop_share_mb(model: dict) -> float:
    """What the points of an entry's ``memory_model`` carry of the desktop, MB: ``desktop_mb`` (0 when the model names none, or a figure that is not a
    number). The NVIDIA cells' points are the board's total at the peak, so each includes what the desktop and the worker's context held on the card
    when it was measured (the model's ``measured`` note says how much); the AMD cells' points are the core process's own counter and carry none."""
    try:
        return max(float(model.get("desktop_mb") or 0.0), 0.0)
    except (TypeError, ValueError):
        return 0.0


def core_peak_mb(model: dict, tokens: int, adapters: bool = False, own_only: bool = False) -> float | None:
    """What the core is expected to hold at ``tokens``, from an entry's ``memory_model``: ``core_peak_mb`` is a list of ``[tokens, MB]`` points
    the core's own peak counters measured, read as a piecewise-linear curve that is flat below the first point and continues past the last
    with the slope of the last segment (a clip over the measured range is never read as cheaper than the last measurement), plus the entry's
    ``adapter_mb`` when the job carries a LoRA (:func:`adapter_allowance_mb`), times ``margin`` (default 1.0). A job with a LoRA reads the entry's
    own ``core_peak_mb_adapters`` curve (the same shape, measured with a LoRA) instead of that sum when the entry has one. None when the model is
    not a usable curve (a manifest typo reads as no rule, and ``probe_route_shape`` pins the shipped one)."""
    # a LoRA job has its own measured curve when the entry carries one (``core_peak_mb_adapters``, measured with the entry's own adapter): the allowance
    # is a flat figure and a LoRA's cost is not flat (it grows with the length where the resident bank gives way), so the curve replaces curve plus allowance
    own = bool(adapters and model.get("core_peak_mb_adapters"))
    try:
        points = sorted((int(t), float(mb)) for t, mb in model["core_peak_mb_adapters" if own else "core_peak_mb"])
        margin = float(model.get("margin", 1.0))
    except (KeyError, TypeError, ValueError):
        return None
    if not points or margin <= 0.0:
        return None
    extra = 0.0 if own else adapter_allowance_mb(model, adapters)
    # ``own_only`` reads the curve as the core's OWN footprint: the desktop's share the points carry (``desktop_mb``) is taken out. It is for a run judged
    # by the card's free memory (owner msg-55), where the desktop is already out of the free figure: counting it again in the estimate would take it twice.
    # The fixed rule's cap was judged with the share in, and keeps reading the points as they are.
    share = desktop_share_mb(model) if own_only else 0.0
    if tokens <= points[0][0]:
        return (max(points[0][1] - share, 0.0) + extra) * margin
    for (t0, mb0), (t1, mb1) in zip(points, points[1:]):
        if tokens <= t1 and t1 > t0:
            return (max(mb0 + (mb1 - mb0) * (tokens - t0) / (t1 - t0) - share, 0.0) + extra) * margin
    if len(points) == 1:
        return (max(points[0][1] - share, 0.0) + extra) * margin
    (t0, mb0), (t1, mb1) = points[-2], points[-1]
    slope = (mb1 - mb0) / (t1 - t0) if t1 > t0 else 0.0
    return (max(mb1 + max(slope, 0.0) * (tokens - t1) - share, 0.0) + extra) * margin


# ---------------------------------------------------------------------------
# What a native route accepts (Z-411)
# ---------------------------------------------------------------------------
# The core refuses, AFTER routing, any request input its route does not define (native/core/src/ipc_engine.cpp,
# validate_two_stage_job and validate_h3_job): a job the gateway sent native with a first frame died as a
# JobRejected, on the default distilled route, after the text pre-stage had been paid. A route entry therefore
# declares what the native route takes (``accepts``: its ``kind`` and, for the two-stage kind, whether the family
# applies adapters) and ``route_for`` sends a job carrying anything else to the Python worker WITH the reason,
# naming the first input the core would refuse (in the core's own order). A job the route does accept is untouched:
# a native route still never silently downgrades.
#
# ``job_inputs`` reads the request exactly where ``ZethusCoreClient._generate_spec`` reads it, so "the request carries
# it" and "the core is sent it" are one test. tools/ops/probe_route_inputs.py pins the tables below against the
# core's source text. A field the core decodes and never reads (GATEWAY_ONLY_INPUTS: teacache, and each continuation
# field when it lands) is refused on the same terms: the core would drop it without a trace, so the route refuses it here.
INPUT_LABELS = {
    "image_start": "a first frame (image_start)",
    "image_end": "a last frame (image_end)",
    "mask": "a mask",
    "base_image": "a base image",
    "guide_frames": "guide frames",
    "image_refs": "reference pictures (image_refs)",
    "krea_conditioning": "Krea conditioning (edit/style/pose)",
    "loras": "LoRAs",
    "negative": "a negative conditioning (negative_prompt)",
    "prompt_enhancer": "Prompt+ (prompt_enhancer)",
    "cfg": "a cfg",
    "denoising_strength": "a denoising strength",
    "camera_motion": "a camera move",
    "format": "an export format",
    "teacache": "a step cache (teacache)",
    "step_cache": "a first-block step cache (step_cache)",
    "continue_video": "a continuation video (continue_video)",
    "continue_truncate": "a continuation truncation (continue_truncate)",
}
# The first-refused order per route kind is the order the core checks them in. ``teacache`` is gateway-only
# (GATEWAY_ONLY_INPUTS): the core decodes it into the job spec (ipc_messages.cpp) and no validator or pipeline reads it,
# so it is named last, after every input the core does check, and its reason says the core would drop it, not refuse it.
ROUTE_INPUT_ORDER = {
    "two_stage": ("cfg", "denoising_strength", "image_start", "image_end", "mask", "base_image", "guide_frames", "loras",
                  "camera_motion", "format", "teacache", "step_cache", "continue_video", "continue_truncate"),
    "h3_staged": ("negative", "mask", "base_image", "guide_frames", "loras", "cfg", "denoising_strength", "camera_motion", "format",
                  "teacache", "step_cache", "continue_video", "continue_truncate"),
    "wan22": ("image_end", "mask", "base_image", "guide_frames", "loras", "denoising_strength", "camera_motion", "format",
              "teacache", "step_cache", "continue_video", "continue_truncate"),
    "dit2d": ("image_start", "image_end", "mask", "base_image", "guide_frames", "loras", "denoising_strength", "camera_motion",
              "format", "teacache", "step_cache", "continue_video", "continue_truncate"),
    "ph3_image": ("negative", "image_start", "image_end", "mask", "base_image", "guide_frames", "loras", "cfg",
                  "denoising_strength", "camera_motion", "format", "teacache", "step_cache", "continue_video", "continue_truncate"),
}
# M458 Z-642: step_cache is not in the core's wire message at all (a first-block cache runs on the legacy H3 path only),
# so a native or hybrid route would send nothing and drop it without a trace; the route refuses it.
GATEWAY_ONLY_INPUTS = frozenset({"teacache", "step_cache", "continue_video", "continue_truncate", "image_refs"})
# The accepts.kind values whose route takes a start image with a denoise fraction (native img2img).
# dit2d joined when its pipeline learned the in-core VAE encode + ladder tail (the PH3 shape);
# the Krea reference slots ride image_start the same way (prestage maps the first ref).
IMAGE_IMG2IMG_KINDS = frozenset({"ph3_image", "minimax_h3_image", "minimax_h3_image_hybrid", "dit2d"})
# Argon msg-602 (b): the core takes Prompt+ on the wire and runs none of it on the hybrid route; its result reports
# prompt_enhancer_applied false with no note. So the route names it as skipped, not as dropped or refused.
SILENT_SKIP_INPUTS = frozenset({"prompt_enhancer"})
# H3 conditions on the first and last frame through the latents the gateway stages after the route is decided
# (hybrid_prestage), so those two inputs are the route's own and it never refuses them.
_CONDITIONING = ("image_start", "image_end", "mask", "base_image", "guide_frames", "loras")


def job_inputs(job: dict | None) -> dict | None:
    """The request inputs the core would be sent, normalised for the route decision, or None when there is no job.

    Mirrors ``native_client.ZethusCoreClient._generate_spec`` field for field."""
    if not isinstance(job, dict):
        return None

    def number(key):
        value = job.get(key)
        try:
            return None if value is None else float(value)
        except (TypeError, ValueError):
            return float("nan")

    return {
        "image_start": bool(job.get("image_b64") or job.get("image_path")),
        "image_end": bool(job.get("image_end_b64") or job.get("image_end_path")),
        "mask": bool(job.get("mask_png")),
        "base_image": bool(job.get("base_image_url")),
        "guide_frames": bool(job.get("guide_frames")),
        # Z-668: the FastH3 reference pictures are not a core field (see _refused_input)
        "image_refs": bool(job.get("image_refs")),
        "krea_conditioning": bool(
            job.get("krea_ref_images") or job.get("krea_ref_mode")
            or job.get("krea_pose_image") or job.get("krea_pose_mode")
        ),
        "loras": bool(job.get("loras")),
        # Z-665 (msg-512): the H3 validator refuses any non-empty negative (ipc_engine.cpp:541); the pre-stage encodes it
        # as negative_text_hidden_states whenever negative_prompt is non-empty (engine_bridge.py, the negative_pair path).
        "negative": bool(job.get("negative_prompt")),
        "cfg": number("cfg") if job.get("cfg") else None,
        "denoising_strength": number("denoising_strength"),
        "camera_motion": str(job.get("camera_motion") or ""),
        # M1-051: a format the gateway makes itself from the core's H.264 clip is, to the route, the core's own format
        "format": export_format.core_format(job),
        "teacache": bool(job.get("teacache")),
        "step_cache": str(job.get("step_cache") or "none"),
        "continue_video": bool(job.get("continue_source")),
    }


# A core that holds the first frame of an LTX clip at a picture the gateway's encoder staged says so in its handshake
# (``ltx.first_frame``, claimed at its own state the way ``text.gemma4`` is). A route entry that declares ``"first_frame": true`` in its
# ``accepts`` takes a job's first frame (``image_start``) when the connected core advertises it at the manifest's minimum state, or
# whatever state it claims when the owner asks for it by name (``ZETHUS_FIRST_FRAME_CORE=1``): a judged stage is the default, an unjudged
# one stays opt-in, as the core's own Gemma 4 text stage does (``engine_bridge.core_text_wanted``). A mask, a base image
# and guide frames are still not defined, so a job that carries one runs on the worker with the reason.
FIRST_FRAME_CAPABILITY = "ltx.first_frame"
# The last frame is a stage of its own (``ltx.last_frame``), judged and claimed apart from the first: the core does not replace a frame of the clip with
# it but appends it to the video stream as a guide (one more latent frame of tokens, after the clip's own, in both stages). A route entry that declares
# ``"last_frame": true`` takes a job's last frame (``image_end``) on the same terms as the first frame above, with ``ZETHUS_LAST_FRAME_CORE`` as the
# owner's word and the same default: a judged stage is taken, an unjudged one stays opt-in.
LAST_FRAME_CAPABILITY = "ltx.last_frame"
# IPC 1.7: the core can also encode the pictures itself (``ltx.picture_encode``): the gateway sends the pictures as prepared pixels
# (``picture_pixels.py``, image work and no model) and the core runs the video VAE encoder on them, so no encoder child is started and no
# latents are staged. It is one stage for both pictures of a job (the core encodes every picture of a job or none), claimed at its own state.
# A route entry that takes first and last frames takes them through this stage too when the core's state reaches the manifest's minimum
# or the owner asks for it by name (``ZETHUS_PICTURE_CORE=1``): a judged stage is the default, an unjudged one stays opt-in, as for the
# staged-latent stages above. When it is taken the pictures travel as pixels; when it is not, they travel as they did.
PICTURE_ENCODE_CAPABILITY = "ltx.picture_encode"


def _core_setting(variable: str) -> str | None:
    """The owner's word in an environment variable that opts a core stage in or out: ``"on"`` (1, true, yes, on), ``"off"`` (0, false, no, off),
    or None when it says nothing and the core's own claim decides."""
    raw = os.environ.get(variable, "").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return "on"
    if raw in ("0", "false", "no", "off"):
        return "off"
    return None


def first_frame_core_setting() -> str | None:
    """The owner's word in ``ZETHUS_FIRST_FRAME_CORE``: ``"on"`` (1, true, yes, on), ``"off"`` (0, false, no, off), or None when it says
    nothing and the core's own claim decides (see :func:`first_frame_stage`)."""
    return _core_setting("ZETHUS_FIRST_FRAME_CORE")


def last_frame_core_setting() -> str | None:
    """The owner's word in ``ZETHUS_LAST_FRAME_CORE``, read as :func:`first_frame_core_setting` reads its own (see :func:`last_frame_stage`)."""
    return _core_setting("ZETHUS_LAST_FRAME_CORE")


def picture_encode_core_setting() -> str | None:
    """The owner's word in ``ZETHUS_PICTURE_CORE``, read as :func:`first_frame_core_setting` reads its own (see :func:`picture_encode_stage`)."""
    return _core_setting("ZETHUS_PICTURE_CORE")


def picture_encode_stage(core_capabilities: dict | None, minimum: str | None = None) -> tuple[bool, str]:
    """``(taken, why not)``: whether the pictures of a job go to the core as prepared pixels, for the core's own video VAE encoder (``ltx.picture_encode``, IPC 1.7).

    Needs all of: ``ZETHUS_PICTURE_CORE`` is not ``0``; the connected core advertises ``ltx.picture_encode``; and the state it advertises reaches ``minimum`` (the manifest's
    own when none is given) unless the owner asked for the stage by name (``ZETHUS_PICTURE_CORE=1``). A core that does not advertise the stage says nothing here (the reason
    is empty), so the staged-latent stages' own reasons stand as they always read. Whether a route entry takes a picture at all is :func:`first_frame_stage`'s and
    :func:`last_frame_stage`'s to say; they ask this when their own stage is not the one taken."""
    state = (core_capabilities or {}).get(PICTURE_ENCODE_CAPABILITY)
    if not state:
        return False, ""
    if picture_encode_core_setting() == "off":
        return False, "ZETHUS_PICTURE_CORE=0 keeps the pictures' encode on the worker"
    if picture_encode_core_setting() == "on":
        return True, ""
    if minimum is None:
        minimum = load_manifest().get("minimum_qualification", DEFAULT_MINIMUM_QUALIFICATION)
    if _rank(state) >= 0 and _rank(state) >= _rank(minimum):
        return True, ""
    return False, (f"the connected core's {PICTURE_ENCODE_CAPABILITY} is {state}, below the required {minimum}; "
                   f"ZETHUS_PICTURE_CORE=1 takes it anyway")


def _picture_stage(entry: dict | None, core_capabilities: dict | None, minimum: str | None, *, flag: str, capability: str,
                   setting: str | None, variable: str, plural: str) -> tuple[bool, str]:
    """The decision both picture stages share: ``(taken, why not)`` for the stage a route entry declares as ``accepts.<flag>``. The stage is taken through the core's staged-latent
    stage (``capability``) or through its own picture encode (``ltx.picture_encode``, :func:`picture_encode_stage`): either one holds the picture, and the dispatch sends it the
    way the one that is taken takes it. The owner's word for this picture's stage (``variable``) comes first: ``0`` keeps the picture on the worker whichever core it meets."""
    if not ((entry or {}).get("accepts") or {}).get(flag):
        return False, ""
    if setting == "off":
        return False, f"{variable}=0 keeps {plural} on the worker"
    pixels, pixels_why = picture_encode_stage(core_capabilities, minimum)
    if pixels:
        return True, ""
    also = f"; {pixels_why}" if pixels_why else ""
    state = (core_capabilities or {}).get(capability)
    if not state:
        return False, f"the connected core does not advertise {capability}{also}"
    if setting == "on":
        return True, ""
    if minimum is None:
        minimum = load_manifest().get("minimum_qualification", DEFAULT_MINIMUM_QUALIFICATION)
    if _rank(state) >= 0 and _rank(state) >= _rank(minimum):
        return True, ""
    return False, (f"the connected core's {capability} is {state}, below the required {minimum}; "
                   f"{variable}=1 takes it anyway{also}")


def first_frame_stage(entry: dict | None, core_capabilities: dict | None, minimum: str | None = None) -> tuple[bool, str]:
    """``(taken, why not)``: whether this route takes a job's first frame through the core's staged-latent stage, and when it does not,
    the sentence that says why (empty when the entry never declared the stage, so the refusal reads as it always did).

    Needs all of: the entry declares ``accepts.first_frame``; ``ZETHUS_FIRST_FRAME_CORE`` is not ``0``; the connected core advertises
    ``ltx.first_frame``; and the state it advertises reaches ``minimum`` (the manifest's own when none is given) unless the owner asked for
    the stage by name (``ZETHUS_FIRST_FRAME_CORE=1``)."""
    return _picture_stage(entry, core_capabilities, minimum, flag="first_frame", capability=FIRST_FRAME_CAPABILITY,
                          setting=first_frame_core_setting(), variable="ZETHUS_FIRST_FRAME_CORE", plural="first frames")


def last_frame_stage(entry: dict | None, core_capabilities: dict | None, minimum: str | None = None) -> tuple[bool, str]:
    """``(taken, why not)``: whether this route takes a job's last frame through the core's staged-latent stage, on the terms of
    :func:`first_frame_stage` with the entry's ``accepts.last_frame``, the core's ``ltx.last_frame`` and the owner's ``ZETHUS_LAST_FRAME_CORE``."""
    return _picture_stage(entry, core_capabilities, minimum, flag="last_frame", capability=LAST_FRAME_CAPABILITY,
                          setting=last_frame_core_setting(), variable="ZETHUS_LAST_FRAME_CORE", plural="last frames")


def _refused_input(entry: dict, inputs: dict, first_frame: bool = False, last_frame: bool = False) -> tuple[str, str, str] | None:
    """(input, what it carries, what the core says) for the first input this route entry does not take, or None.

    An entry with no ``accepts`` declaration takes none of the inputs: a job that carries one runs on the worker.
    ``first_frame`` is :func:`first_frame_stage`'s answer: the route takes ``image_start`` through the core's staged-latent stage, and (as the core
    does) a partial ``denoising_strength`` is then the strength the picture is held at, not a start from an input clip. ``last_frame`` is
    :func:`last_frame_stage`'s, for ``image_end``, and the partial strength is then also the strength the guide is held at."""
    accepts = entry.get("accepts") or {}
    # Z-668 / Z-831: reference pictures (image_refs) are accepted by FastH3 Omni routes declaring accepts.image_refs.
    # When not accepted by the route, refuse so the job runs on worker instead.
    # dit2d takes them too: on the Krea families they are the conditioning pictures
    # (edit/style/pose) the core encodes itself and prepends as tokens.
    if inputs.get("image_refs") and not accepts.get("image_refs") and accepts.get("kind") != "dit2d":
        return "image_refs", INPUT_LABELS["image_refs"], "reference pictures (image_refs) are not defined by this route"
    if inputs.get("krea_conditioning") and not accepts.get("krea_conditioning") and accepts.get("kind") != "dit2d":
        return (
            "krea_conditioning",
            INPUT_LABELS["krea_conditioning"],
            "Krea Edit/Style/Pose conditioning is not defined by this route",
        )
    kind = accepts.get("kind")
    order = ROUTE_INPUT_ORDER.get(kind) or ROUTE_INPUT_ORDER["two_stage"]
    adapters = bool(accepts.get("adapters"))
    staged_frames = kind == "h3_staged"
    family = entry.get("family", "")
    takes_cfg = accepts.get("cfg") or family == "sulphur" or kind in ("wan22", "dit2d")
    takes_negative = accepts.get("negative") or family == "sulphur" or kind in ("wan22", "dit2d")
    takes_base_image = bool(accepts.get("base_image")) or kind in ("two_stage", "h3_staged", "dit2d", "wan22")
    takes_denoise = bool(accepts.get("denoising_strength")) or kind in ("two_stage", "h3_staged", "dit2d", "wan22")
    held_first_frame = bool(first_frame and inputs.get("image_start") and not staged_frames)
    held_last_frame = bool(last_frame and inputs.get("image_end") and not staged_frames)
    for name in order:
        if name in ("image_start", "image_end") and staged_frames:
            continue
        if name == "image_start" and held_first_frame:
            continue
        if name == "image_end" and held_last_frame:
            continue
        if name == "loras" and adapters:
            if inputs.get("loras") and (held_first_frame or held_last_frame):
                # each is proven alone: a LoRA with a held picture is not part of any receipt of this route, so it goes where it works (the worker)
                return name, INPUT_LABELS[name], "a LoRA together with a first or last picture is not defined by this route (each is qualified alone)"
            continue
        # M1-060: H3 families accept camera motion when folded into prompt text prior to text encoding
        if name == "camera_motion" and (staged_frames or kind in ("h3_staged", "h3_direct")):
            continue
        value = inputs.get(name)
        if name in _CONDITIONING:
            if not value:
                continue
            # img2img: the native still-image routes take a start image (the core encodes it with its own VAE
            # and runs the ladder's tail); every other conditioning input stays refused.
            if name == "image_start" and kind in IMAGE_IMG2IMG_KINDS:
                continue
            if name == "base_image" and takes_base_image:
                continue
            core = ("conditioning inputs (guides, mask, base image, LoRAs) are not defined by this route" if kind == "h3_staged"
                    else "conditioning inputs (images, guides, mask) are not defined by this route" if adapters
                    else "conditioning inputs (images, guides, mask, LoRAs) are not defined by this route")
            return name, INPUT_LABELS[name], core
        if name == "negative":
            # the H3 validator's own sentence (ipc_engine.cpp:542); the two-stage order does not carry this name at all
            if value and not takes_negative and kind == "h3_staged":
                return name, INPUT_LABELS[name], "negative conditioning is not defined by this route (its guide is fixed at 1.0: one model call per step)"
        if name == "cfg":
            if not takes_cfg:
                if value is not None and abs(value - 1.0) > 1e-9:
                    core = ("cfg must be 1.0 for this route" if staged_frames else "cfg must be 1.0 for the distilled route")
                    return name, f"a cfg of {value:g}", core
            elif value is not None and value < 0.0:
                return name, f"a cfg of {value:g}", "cfg cannot be negative"
        elif name == "denoising_strength":
            if held_first_frame or held_last_frame:
                continue
            # img2img: the native still-image routes take a strength in (0, 1] when the job carries a start
            # image (the fraction of the ladder to run); without one, only 0 (unset) or 1 (the full ladder).
            image_img2img = kind in IMAGE_IMG2IMG_KINDS and inputs.get("image_start")
            # still-image routes: a partial strength with no start image is refused by the core validator
            # (validate_dit2d_job / validate_ph3 family) before any model is read, so name it here instead
            # of dispatching a job the core will refuse at the door. takes_denoise covers the video routes.
            # Krea conditioning pictures (refs, no start mix) also carry a partial strength: the core
            # shortens the ladder tail from noise, as the reference does.
            if kind in IMAGE_IMG2IMG_KINDS and not inputs.get("image_start") and not inputs.get("image_refs") \
                    and value is not None and value != 0.0 and abs(value - 1.0) > 1e-9:
                return name, f"a denoising strength of {value:g}", \
                    "denoising_strength must be 0 (unset) or 1 on this route (a denoise below 1 needs a start image)"
            if not takes_denoise and not image_img2img:
                if value is not None and value != 0.0 and abs(value - 1.0) > 1e-9:
                    core = ("denoising_strength is not defined by this route" if staged_frames
                            else "denoising_strength is not defined by the text-to-video route")
                    return name, f"a denoising strength of {value:g}", core
            elif value is not None and (value < 0.0 or value > 1.0 or not math.isfinite(value)):
                return name, f"a denoising strength of {value:g}", "denoising_strength must be a number from 0 to 1"
        elif name == "camera_motion":
            move = value.strip().lower()
            # a route that declares ``accepts.camera_motion`` takes the move as words: the dispatch folds them into the prompt every text stage reads and the core is
            # never told of it (engine_bridge.fold_camera_move), so there is nothing here for the core to refuse
            if move and move != "static" and not accepts.get("camera_motion"):
                return name, f"the camera move '{move}'", f"the camera move '{move}' is not defined by this route"
        elif name == "format":
            allowed = ("png", "rgba") if kind in ("dit2d", "ph3_image", "minimax_h3_image", "minimax_h3_image_hybrid") else ("mp4", "h264")
            if value and value not in allowed:
                return name, f"the export format '{value}'", f"the route produces {allowed[0]} only, not '{value}'"
        elif name == "teacache":
            if value:
                return name, INPUT_LABELS[name], "the native core decodes teacache into its job spec and no path reads it"
        elif name == "step_cache":
            if value not in (None, "", "none"):
                return name, INPUT_LABELS[name], "the native core has no step cache field, so it would drop the first-block cache"
        elif name == "continue_video":
            if value:
                return name, INPUT_LABELS[name], "the native core has no continuation field, so it would drop the source video"
        elif name == "continue_truncate":
            if value:
                return name, INPUT_LABELS[name], "the native core has no continuation field, so it would drop the truncation"
    # Argon msg-602 (b): after every input the core checks, Prompt+ is the one it accepts and does not run. The hybrid run
    # encodes the raw prompt and reports prompt_enhancer_applied false with no note, so a job that asked for Prompt+ would be
    # served without it and say nothing. The worker runs Prompt+ on every family (engine_bridge PROMPT_PLUS_FAMILIES).
    if inputs.get("prompt_enhancer") and kind == "h3_staged":
        return ("prompt_enhancer", INPUT_LABELS["prompt_enhancer"],
                "the hybrid run encodes the raw prompt and runs no Prompt+; it reports it not applied")
    return None


def hybrid_stages(entry: dict | None) -> tuple[list[str], list[str]]:
    """(pre-stage, post-stage) component lists of one hybrid route entry, in manifest order.

    Raises ``ValueError`` naming the first component that belongs to neither group; the
    caller turns that into a legacy-with-reason decision, never a silent partial hybrid."""
    pre: list[str] = []
    post: list[str] = []
    for component in (entry or {}).get("hybrid_components") or ["text_encoder"]:
        if component in HYBRID_PRESTAGE_COMPONENTS:
            pre.append(component)
        elif component in HYBRID_POSTSTAGE_COMPONENTS:
            post.append(component)
        else:
            raise ValueError(f"unknown hybrid component {component!r} (known: "
                             f"{', '.join(HYBRID_PRESTAGE_COMPONENTS + HYBRID_POSTSTAGE_COMPONENTS)})")
    return pre, post

# ZETHUS_FORCE_ROUTE is a diagnostic override, never a setting: a forced route
# names its reason in every receipt, and benchmark runs must refuse it. Read
# lazily so a running process honours the env at dispatch time and tests can
# flip it in-process.
def force_route() -> str | None:
    value = os.environ.get("ZETHUS_FORCE_ROUTE", "").strip().lower()
    return value if value in ("native", "legacy") else None

_lock = threading.Lock()
_cache: dict = {"path": None, "mtime": None, "manifest": None}


@dataclass
class RouteDecision:
    mode: str                     # "native" | "hybrid" | "legacy"
    reason: str                   # why; travels to the catalogue, health and the job receipt
    family: str | None = None
    cell: str | None = None
    qualification: str | None = None
    manifest_path: str = field(default="")
    # the same file's identity WITHOUT its location (Z-253): a session record copied out of
    # its own directory must still be re-judgeable, and the judge today requires the recorded
    # path to sit inside the session dir (h3_cell_check.py:335-342). ``manifest_name`` is the
    # basename and ``manifest_sha256`` the digest of the bytes that decided, so a copy can be
    # verified by identity instead of by where it used to live.
    manifest_name: str = ""
    manifest_sha256: str = ""
    forced: bool = False          # ZETHUS_FORCE_ROUTE decided this, not the manifest
    # a hybrid grant carries the route's own component split (Z-129/Cursor 17:50):
    # the single source of truth for what stays on the Python worker, consumed by
    # the dispatch's pre-stage and post-stage hooks
    hybrid_components: tuple[str, ...] = ()
    # the core holds this family's first frame itself on this route (first_frame_stage): a request's start picture does not move the job to the worker. The
    # page reads it to say so; it is published only when true, so a route that does not take the stage reads exactly as it always did.
    first_frame: bool = False
    # the same for the last frame (last_frame_stage): the core guides the clip with it, and the request's end picture does not move the job to the worker
    last_frame: bool = False
    # the route takes a camera move (the entry's ``accepts.camera_motion``, M1-048): the gateway puts the move's words into the prompt the text stage encodes, as the old
    # worker does, and the core is not sent the move. The page reads it to draw the Director's row; published only when true, so every other route reads as it always did.
    camera_motion: bool = False

    def as_dict(self) -> dict:
        out = {"mode": self.mode, "reason": self.reason, "forced": self.forced}
        for name in ("family", "cell", "qualification"):
            if getattr(self, name):
                out[name] = getattr(self, name)
        # Z-253 precondition: the file that decided, not only the state it granted.
        # ``route_selected`` and the job receipt carry this block, so a grant made
        # through a session manifest says so from the record.
        if self.manifest_path:
            out["manifest_path"] = self.manifest_path
        if self.manifest_name:
            out["manifest_name"] = self.manifest_name
        if self.manifest_sha256:
            out["manifest_sha256"] = self.manifest_sha256
        if self.hybrid_components:
            out["hybrid_components"] = list(self.hybrid_components)
        if self.first_frame:
            out["first_frame"] = True
        if self.last_frame:
            out["last_frame"] = True
        if self.camera_motion:
            out["camera_motion"] = True
        return out


def capability_cell(hardware: dict | None) -> str:
    """This machine's capability label (plan section 12.1) from the hardware
    block the worker reports. Unknown hardware says so instead of guessing."""
    if not hardware:
        return "unknown"
    platform = "windows" if sys.platform == "win32" else ("linux" if sys.platform.startswith("linux") else "other")
    backend = (hardware.get("backend") or "").lower()
    device = f"{hardware.get('device') or ''} {hardware.get('gpu') or ''}".lower()
    arch = hardware.get("arch") or ""
    if backend == "rocm" or "amd" in device:
        if "gfx1201" in device or "gfx1201" in arch or "9070" in device:
            gpu = "gfx1201"
        elif "gfx1100" in device or "gfx1100" in arch or "7900" in device:
            gpu = "gfx1100"
        else:
            gpu = ""
        return f"{platform}+{gpu}" if gpu else f"{platform}+amd-unknown"
    if backend == "cuda" or "nvidia" in device:
        tp = "tp2" if int(hardware.get("world_size") or 1) >= 2 else "single"
        return f"{platform}+sm120+{tp}"
    return f"{platform}+unknown"


def manifest_target(path: str | None = None) -> str:
    """The manifest file a decision is read from: an explicit path, else the
    ``ZETHUS_NATIVE_ROUTES`` override, else the canonical file.

    One place, because the decision must publish the file it was actually read from
    (Z-253 precondition, Argon msg-099 section 3). A session that raises a family's
    entry for one window points the gateway at its own manifest through that env var;
    without this the receipt records the qualification it was granted but not the file
    that granted it, and the provenance lives in a letter instead of the record."""
    return path or os.environ.get("ZETHUS_NATIVE_ROUTES", MANIFEST_PATH)


_identity_cache: dict = {"path": None, "mtime": None, "sha256": ""}


def manifest_identity(path: str) -> tuple[str, str]:
    """``(basename, sha256)`` of a manifest file: the path-independent half of provenance.

    ``manifest_path`` says where the deciding file was; these say *which* file it was. A session
    record copied out of its directory - the judge's own re-judge case, where the recorded path
    must sit inside the session dir (`h3_cell_check.py:335-342`) - can then be verified by name
    and digest without the original path needing to still exist or still be the same place.

    Cached on ``(path, mtime)`` exactly like :func:`load_manifest`, so the dispatch does not
    re-hash the table on every job; an unreadable file yields an empty digest rather than an
    exception, because provenance must never be the reason a job fails."""
    import hashlib
    target = str(path)
    name = os.path.basename(target)
    try:
        mtime = os.path.getmtime(target)
    except OSError:
        return name, ""
    with _lock:
        if (_identity_cache["path"] == target and _identity_cache["mtime"] == mtime
                and _identity_cache["sha256"]):
            return name, _identity_cache["sha256"]
    digest = ""
    try:
        with open(target, "rb") as fh:
            digest = hashlib.sha256(fh.read()).hexdigest()
    except OSError:
        digest = ""
    with _lock:
        _identity_cache.update(path=target, mtime=mtime, sha256=digest)
    return name, digest


def load_manifest(path: str | None = None, refresh: bool = False) -> dict:
    """The routing manifest, re-read when its mtime moves (promotion is a file
    edit; no process restart, no code change)."""
    target = manifest_target(path)
    with _lock:
        try:
            mtime = os.path.getmtime(target)
        except OSError:
            return {"version": 0, "routes": [], "minimum_qualification": DEFAULT_MINIMUM_QUALIFICATION}
        if (not refresh and _cache["manifest"] is not None and _cache["path"] == target
                and _cache["mtime"] == mtime):
            return _cache["manifest"]
        try:
            with open(target, "r", encoding="utf-8") as fh:
                manifest = json.load(fh)
        except (OSError, ValueError):
            manifest = {"version": 0, "routes": [], "minimum_qualification": DEFAULT_MINIMUM_QUALIFICATION}
        manifest.setdefault("routes", [])
        manifest.setdefault("diagnostic_routes", [])
        manifest.setdefault("minimum_qualification", DEFAULT_MINIMUM_QUALIFICATION)
        _cache["path"] = target
        _cache["mtime"] = mtime
        _cache["manifest"] = manifest
        return manifest


def _rank(qualification: str | None) -> int:
    try:
        return QUALIFICATION_ORDER.index(qualification or "")
    except ValueError:
        return -1


def qualification_at_least(state: str | None, minimum: str | None = None) -> bool:
    """Whether ``state`` is a known qualification state at or above ``minimum`` (the manifest's own, ``e2e_verified`` when it names none). An unknown or
    empty state is below everything."""
    if minimum is None:
        minimum = load_manifest().get("minimum_qualification", DEFAULT_MINIMUM_QUALIFICATION)
    return _rank(state) >= 0 and _rank(state) >= _rank(minimum)


def _diagnostic_route(manifest: dict, family: str | None) -> dict | None:
    """The diagnostic route matching this family, if the manifest carries one.

    ``diagnostic_routes`` entries are consulted ONLY while ZETHUS_FORCE_ROUTE
    is set — they exist so a forced A/B against the mock core carries its own
    named route (id, qualification, reason) in every receipt instead of a bare
    "forced" flag. Without the env they are ignored entirely; a diagnostic
    entry can never promote a family for production traffic.
    """
    for entry in manifest.get("diagnostic_routes", []):
        if entry.get("family") in (None, "*", family):
            return entry
    return None


# --- production dispatch support (Z-102) ------------------------------------------------
# The negotiation is cached so a legacy job never pays a pipe connect per dispatch,
# while a health poll (every ~10 s) still sees a state at most CORE_CAPS_TTL_S old.
CORE_CAPS_TTL_S = 5.0
# Z-202: a FAILED read is served for the same window. Before, only a successful read
# was cached, so every family summary in a catalogue scan (15 families, one synchronous
# connect each, ~264 ms of named-pipe wait here) paid the full pipe wait again - 4.0 s
# of event loop per GET /api/v1/models with no core running. One failed read now
# serves the whole scan.
CORE_CAPS_NEG_TTL_S = 5.0
_core_caps_cache: dict = {"at": 0.0, "capabilities": None}


def production_route_for(family: str | None, hardware: dict | None = None,
                         manifest_path: str | None = None) -> dict | None:
    """The manifest's production entry for this family on this machine, or None.

    A cheap predicate for the dispatch seam: only when one exists is it worth
    negotiating with a core at all."""
    if family is None:
        return None
    manifest = load_manifest(manifest_path)
    cell = capability_cell(hardware)
    minimum = manifest.get("minimum_qualification", DEFAULT_MINIMUM_QUALIFICATION)
    for entry in manifest.get("routes", []):
        if entry.get("family") != family:
            continue
        if entry.get("capability_cell") and entry["capability_cell"] != cell:
            continue
        if _rank(entry.get("qualification")) < _rank(minimum):
            continue
        return entry
    return None


def connected_core_capabilities(timeout_s: float = 0.5, *, refresh: bool = False,
                                ttl_s: float | None = None) -> dict[str, str] | None:
    """The connected core's advertised capabilities, or None when nothing answers.

    TTL-cached (default CORE_CAPS_TTL_S): the dispatch seam calls it per job and
    health per poll, and neither should open a pipe connection every time. A failed
    read (no core answering) is cached for CORE_CAPS_NEG_TTL_S under the same rule -
    "no core" is an answer, and re-asking it 15 times per catalogue read was the
    event-loop stall of Z-202."""
    global _core_caps_cache
    now = time.monotonic()
    ttl = CORE_CAPS_TTL_S if ttl_s is None else ttl_s
    age = now - _core_caps_cache["at"]
    if not refresh and _core_caps_cache["at"] > 0:
        cached = _core_caps_cache["capabilities"]
        if cached is not None and age < ttl:
            return cached
        if cached is None and age < CORE_CAPS_NEG_TTL_S:
            return None
    capabilities = None
    try:
        from .native_client import ZethusCoreClient
        client = ZethusCoreClient.connect(timeout_s=timeout_s)
        try:
            capabilities = dict(client.capabilities)
        finally:
            client.close()
    except Exception:
        capabilities = None
    _core_caps_cache = {"at": now, "capabilities": capabilities}
    return capabilities


def reset_core_caps_cache() -> None:
    """Forget what the last read said - a cached 'no core' included - so the next read asks the pipe.

    For whatever starts or stops a core and then needs the route to see it (a probe, a session tool).
    Clearing only ["capabilities"] stopped being a reset when Z-202 made a failed read an answer: a None
    with a recent timestamp is a cached 'no core' for CORE_CAPS_NEG_TTL_S (Z-232)."""
    global _core_caps_cache
    _core_caps_cache = {"at": 0.0, "capabilities": None}


def shape_refusal_detail(family: str, entry: dict, hardware: dict | None, shape: dict | None, *, guides: int = 0,
                         adapters: bool = False) -> tuple[str, str] | None:
    """Why an entry's route does not take a clip of this shape on this card, as ``(kind, sentence)``, or None when it takes it.

    The three limits a route entry can carry, in the order ``route_for`` has always applied them: ``max_stage2_tokens`` (kind ``"ceiling"``, the
    LTX two-stage count), ``max_h3_tokens`` (kind ``"ceiling"``, the H3 video and audio count) and the ``memory_model`` read against this card's
    cap (kind ``"card"``: the core's measured peak at the clip's tokens, plus the entry's ``adapter_mb`` when the job carries a LoRA, times the
    margin, over :func:`card_cap_mb`). A call with no shape is granted. ``route_for`` puts the sentence on its decision and
    :func:`native_clip_limit` asks the same function for every frame count of the family's grid, so the readout of a limit and the refusal of
    a job are one rule and cannot disagree.

    When the card has been read (:func:`live_budget_mb`) an entry that carries a ``memory_model`` is judged by that estimate against what the card
    has free, and its token ceilings stop refusing (:func:`ceiling_is_advisory`: they record how far the receipts reach, owner msg-55); an entry
    without a curve keeps its ceilings, and so does every entry on a block that carries no reading."""
    if not shape:
        return None
    with_guides = " and a last frame (one more latent frame in the stream)" if guides else ""
    advisory = ceiling_is_advisory(entry, hardware)
    cap = None if advisory else entry.get("max_stage2_tokens")
    if cap is not None:
        try:
            tokens = stage2_tokens(shape["width"], shape["height"], shape["frames"], guides)
        except (KeyError, TypeError, ValueError):
            tokens = None
        if tokens is not None and tokens > int(cap):
            return "ceiling", (f"{family}: {shape['width']}x{shape['height']} at {shape['frames']} frames{with_guides} is "
                               f"{tokens:,} stage-2 tokens, over this route's ceiling of {int(cap):,} "
                               f"({entry.get('ceiling_reason') or 'the default-settings receipts stop there'}); "
                               "the supervised Python worker runs it")
    h3_cap = None if advisory else entry.get("max_h3_tokens")
    if h3_cap is not None:
        try:
            h3_count = h3_tokens(shape["width"], shape["height"], shape["frames"])
        except (KeyError, TypeError, ValueError):
            h3_count = None
        if h3_count is not None and h3_count > int(h3_cap):
            why = entry.get("ceiling_reason") or "the receipts of this cell stop there"
            return "ceiling", (f"{family}: {shape['width']}x{shape['height']} at {shape['frames']} frames is "
                               f"{h3_count:,} H3 video and audio tokens, over this route's ceiling of {int(h3_cap):,} "
                               f"({why}); the supervised Python worker runs it")
    memory_model = entry.get("memory_model")
    if memory_model:
        cap_mb = card_cap_mb(hardware)
        measure = {"h3_tokens": h3_tokens,
                   "stage2_tokens": lambda width, height, frames: stage2_tokens(width, height, frames, guides)}.get(str(memory_model.get("tokens")))
        if cap_mb is not None and measure is not None:
            try:
                count = measure(shape["width"], shape["height"], shape["frames"])
            except (KeyError, TypeError, ValueError):
                count = None
            live = cap_source(hardware) == "live"
            need = core_peak_mb(memory_model, count, adapters, own_only=live) if count is not None else None
            if need is not None and need > cap_mb:
                margin = float(memory_model.get("margin") or 1.0)
                extra = adapter_allowance_mb(memory_model, adapters)
                lora = f" plus {extra:,.0f} MB for the job's LoRA" if extra > 0.0 else ""
                share = desktop_share_mb(memory_model) if live else 0.0
                less = f", less the {share:,.0f} MB of desktop in them" if share > 0.0 else ""
                return "card", (f"{family}: {shape['width']}x{shape['height']} at {shape['frames']} frames{with_guides} is {count:,} tokens, which the core "
                                f"is expected to hold {need:,.0f} MB for (its measured peaks{less}{lora}, {(margin - 1.0) * 100:.0f} % margin), over "
                                f"{_cap_words(hardware, cap_mb)}; the supervised Python worker, which streams its weights, runs it")
    return None


def _cap_words(hardware: dict | None, cap_mb: float) -> str:
    """The limit a card refusal names: "this card's 13,458 MB cap" under the rule, and under a live reading what the card has free right now,
    with what the desktop and other programs hold, and the headroom an operator asked to keep when there is one (the figures
    :func:`card_memory.describe` laid on the block). Nothing is said of a headroom of 0: nothing is set aside for the desktop (owner msg-57)."""
    if cap_source(hardware) != "live":
        return f"this card's {cap_mb:,.0f} MB cap"
    live = (hardware or {}).get("vram_live") or {}
    held = live.get("others_mb")
    kept = live.get("headroom_mb")
    detail = ""
    if isinstance(held, (int, float)):
        reserve = f", {kept:,.0f} MB is kept free for the desktop" if isinstance(kept, (int, float)) and kept > 0 else ""
        detail = f" ({held:,.0f} MB is held by the desktop and other programs{reserve})"
    return f"the {cap_mb:,.0f} MB this card has free for the core right now{detail}"


def shape_refusal(family: str, entry: dict, hardware: dict | None, shape: dict | None, *, guides: int = 0, adapters: bool = False) -> str | None:
    """The sentence of :func:`shape_refusal_detail`, or None when the route takes the clip."""
    detail = shape_refusal_detail(family, entry, hardware, shape, guides=guides, adapters=adapters)
    return detail[1] if detail else None


def _ceiling_frames(entry: dict, width: int, height: int, grid: tuple[int, int, int], guides: int, upper_frames: int) -> int | None:
    """The longest frame count of the family's grid (``first``, ``offset``, ``step``) that is inside the entry's token ceilings alone, or None when
    even the shortest is over one: how far the entry's receipts reach, whatever the card has free."""
    first, offset, step = grid
    frames = max(first, offset + step * max(0, -(-(first - offset) // step)))
    best = None
    while frames <= upper_frames:
        try:
            over = ((entry.get("max_stage2_tokens") is not None and stage2_tokens(width, height, frames, guides) > int(entry["max_stage2_tokens"]))
                    or (entry.get("max_h3_tokens") is not None and h3_tokens(width, height, frames) > int(entry["max_h3_tokens"])))
        except (KeyError, TypeError, ValueError):
            return None
        if over:
            break
        best = frames
        frames += step
    return best


def native_clip_limit(family: str, hardware: dict | None, width: int, height: int, clip: dict | None, *, adapters: bool = False,
                      last_frame: bool = False, manifest_path: str | None = None, upper_frames: int = 2000) -> dict | None:
    """The longest clip the core takes for ``family`` at ``width`` x ``height`` on this card, worked out the way ``route_for`` decides a job.

    ``clip`` is the family's grid (``engine_bridge.clip_spec``: ``frame_offset``, ``frame_step``, ``min_frames``, ``fps``). Every frame count of the
    grid from the shortest up is put to :func:`shape_refusal_detail` (the same function ``route_for`` calls, with the job's ``adapters`` and a last
    frame's guide), and the answer is the last one it takes. ``limited_by`` says what stopped the next one: ``"ceiling"`` (the entry's token
    ceiling, the range the receipts qualify), ``"card"`` (the memory rule: this card's cap against the measured peaks, a LoRA's allowance
    included), ``"adapters"`` (the route takes no clip at all with this LoRA: the entry does not accept adapters, or the job pairs a LoRA with a
    last picture; ``max_frames`` is then None) or ``"none"`` (the entry carries no limit; ``max_frames`` is then the ``upper_frames`` the search
    stopped at, not a limit). Returns None when there is no clip grid, or when the manifest has no entry for this family on this machine's cell at the table's minimum (nothing
    native to measure: the worker's limits are the page's rating). A cell is not a connected core: the answer is what the route would take,
    ``route_for`` still needs a core that advertises the family."""
    if not clip:
        return None
    manifest_path = manifest_target(manifest_path)
    manifest = load_manifest(manifest_path)
    cell = capability_cell(hardware)
    entry = next((r for r in manifest["routes"]
                  if r.get("family") == family and (not r.get("capability_cell") or r["capability_cell"] == cell)), None)
    minimum = manifest.get("minimum_qualification", DEFAULT_MINIMUM_QUALIFICATION)
    if entry is None or _rank(entry.get("qualification")) < _rank(minimum):
        return None
    accepts = entry.get("accepts") or {}
    refused_inputs = None
    if adapters and not accepts.get("adapters"):
        refused_inputs = "the engine does not take a LoRA on this family, so a job with one runs on the old route"
    elif adapters and last_frame and accepts.get("last_frame"):
        refused_inputs = ("a LoRA together with a first or last picture is not defined by this route (each is qualified alone), "
                          "so a job with both runs on the old route")
    if refused_inputs is not None:
        return {"family": family, "cell": cell, "adapters": True, "last_frame": bool(last_frame and accepts.get("last_frame")),
                "max_frames": None, "limited_by": "adapters", "next_refusal": refused_inputs, "cap_mb": card_cap_mb(hardware), "max_seconds": None}
    step, offset, first = int(clip["frame_step"]), int(clip["frame_offset"]), int(clip["min_frames"])
    guides = 1 if (last_frame and accepts.get("last_frame")) else 0
    frames = max(first, offset + step * max(0, -(-(first - offset) // step)))
    best: dict | None = None
    stopped: tuple[str, str] | None = None
    while frames <= int(upper_frames):
        shape = {"width": int(width), "height": int(height), "frames": frames}
        refusal = shape_refusal_detail(family, entry, hardware, shape, guides=guides, adapters=adapters)
        if refusal is not None:
            stopped = refusal
            break
        best = {"frames": frames}
        frames += step
    out: dict = {"family": family, "cell": cell, "adapters": bool(adapters), "last_frame": bool(guides),
                 "max_frames": best["frames"] if best else None, "limited_by": stopped[0] if stopped else "none",
                 "next_refusal": stopped[1] if stopped else None, "cap_mb": card_cap_mb(hardware)}
    fps = float(clip.get("fps") or 0.0)
    out["max_seconds"] = round(out["max_frames"] / fps, 2) if (out["max_frames"] and fps > 0.0) else None
    out["cap_source"] = cap_source(hardware)
    if out["cap_source"] == "live" and isinstance((hardware or {}).get("vram_live"), dict):
        out["live"] = dict(hardware["vram_live"])
    if ceiling_is_advisory(entry, hardware):
        # the token ceiling no longer refuses (owner msg-55): say how far the receipts reach, so a length past it is named an estimate
        judged = _ceiling_frames(entry, int(width), int(height), (first, offset, step), guides, int(upper_frames))
        out["judged_frames"] = judged
        out["judged_seconds"] = round(judged / fps, 2) if (judged and fps > 0.0) else None
    memory_model = entry.get("memory_model") or {}
    if out["max_frames"] and memory_model:
        measure = {"h3_tokens": h3_tokens, "stage2_tokens": lambda w, h, f: stage2_tokens(w, h, f, guides)}.get(str(memory_model.get("tokens")))
        if measure is not None:
            tokens = measure(int(width), int(height), out["max_frames"])
            out["tokens"] = tokens
            out["expected_peak_mb"] = core_peak_mb(memory_model, tokens, adapters, own_only=(out["cap_source"] == "live"))
    return out


def route_for(model_id: str, family: str | None, hardware: dict | None = None,
              core_capabilities: dict[str, str] | None = None,
              manifest_path: str | None = None, shape: dict | None = None,
              inputs: dict | None = None) -> RouteDecision:
    """Where one generation request runs, with the reason it runs there.

    ``core_capabilities`` is the connected core's handshake capability map;
    ``None`` (nothing connected) can only ever route legacy-with-reason or
    raise-and-fail later at the dispatch, never silently.

    The decision names the manifest it was read from (``manifest_target``), so a grant
    made through ``ZETHUS_NATIVE_ROUTES`` carries its file on the record.

    ``shape`` is the request's ``{"width", "height", "frames"}`` when the caller knows it (Z-251). An entry
    may carry ``max_stage2_tokens``: a clip whose :func:`stage2_tokens` is larger runs on the Python worker
    with the reason naming both numbers, and a call that passes no shape is granted as before (the catalogue
    and health ask about a family, not a clip).

    ``inputs`` is :func:`job_inputs` of the request when the caller has one (Z-411). An input the entry's
    ``accepts`` declaration does not take sends the job to the Python worker, with the reason naming the first
    input the core would refuse; a call that passes none is granted as before.

    An entry may also carry a ``memory_model`` (see :func:`core_peak_mb`): with a shape and a ``hardware`` block that
    names the card's cap (:func:`card_cap_mb`), a clip the core is expected to need more than that cap for runs on the
    Python worker, with both numbers in the reason. It only ever adds a refusal on a card smaller than the one the
    entry's ceiling was measured on.
    """
    manifest_path = manifest_target(manifest_path)
    manifest = load_manifest(manifest_path)
    cell = capability_cell(hardware)
    manifest_name, manifest_sha256 = manifest_identity(manifest_path)
    base = RouteDecision(mode="legacy", family=family, cell=cell, manifest_path=manifest_path,
                         manifest_name=manifest_name, manifest_sha256=manifest_sha256,
                         reason="")
    forced = force_route()
    if forced == "native":
        # diagnostic override: route through the IPC bridge even though no
        # production qualification exists. A connected core still has to take
        # the job (the dispatch raises NativeCoreUnavailable otherwise) — the
        # force never fabricates a capability the core did not advertise.
        diag = _diagnostic_route(manifest, family)
        return RouteDecision(mode="native", family=family, cell=cell,
                             qualification=(diag or {}).get("qualification"),
                             manifest_path=manifest_path,
                             manifest_name=manifest_name, manifest_sha256=manifest_sha256,
                             forced=True,
                             reason=(diag or {}).get("reason")
                             or "forced by ZETHUS_FORCE_ROUTE (diagnostic override, not a setting)")
    if forced == "legacy":
        base.forced = True
        base.reason = "forced by ZETHUS_FORCE_ROUTE (diagnostic override, not a setting)"
        return base
    if family is None:
        base.reason = f"{model_id}: no engine family; the legacy worker owns every unknown checkpoint"
        return base
    minimum = manifest.get("minimum_qualification", DEFAULT_MINIMUM_QUALIFICATION)
    entry = next((r for r in manifest["routes"]
                  if r.get("family") == family and (not r.get("capability_cell") or r["capability_cell"] == cell)),
                 None)
    if entry is None:
        base.reason = (f"{family}: no native qualification for capability cell {cell}; "
                       "the supervised Python worker runs it")
        return base
    qualification = entry.get("qualification")
    if _rank(qualification) < _rank(minimum):
        base.reason = (f"{family}: native qualification {qualification} is below the required "
                       f"{minimum}; the supervised Python worker runs it")
        return base
    core_state, spelling = _core_family_state(core_capabilities or {}, family)
    if core_state is None:
        base.reason = (f"{family}: manifest qualifies it natively on {cell}, but no connected core "
                       "advertises it; the supervised Python worker runs it")
        return base
    if _rank(core_state) < _rank(minimum):
        base.reason = (f"{family}: the connected core reports {core_state}, below the required "
                       f"{minimum}; the supervised Python worker runs it")
        return base
    first_frame, first_frame_why = first_frame_stage(entry, core_capabilities, minimum)
    last_frame, last_frame_why = last_frame_stage(entry, core_capabilities, minimum)
    if inputs:
        refused = _refused_input(entry, inputs, first_frame=first_frame, last_frame=last_frame)
        if refused is not None:
            name, carries, core_says = refused
            why_not = {"image_start": first_frame_why, "image_end": last_frame_why}.get(name)
            hint = f"; {why_not}" if why_not else ""
            verb = ("would drop it without a trace" if name in GATEWAY_ONLY_INPUTS
                    else "would skip it without a note" if name in SILENT_SKIP_INPUTS else "would refuse it")
            base.reason = (f"{family}: the request carries {carries}, which the native route does not define "
                            f"(the core {verb}: {core_says}{hint}); the supervised Python worker runs it")
            return base
    # the last frame the core guides the clip with adds one latent frame to the stream (stage2_tokens' ``guides``): the ceiling and the memory curve are
    # read at the length the core will actually run, not at the clip's own. A job that carries a LoRA is read with the entry's adapter allowance.
    guides = 1 if (last_frame and inputs and inputs.get("image_end")) else 0
    refusal = shape_refusal_detail(family, entry, hardware, shape, guides=guides, adapters=bool(inputs and inputs.get("loras")))
    if refusal is not None:
        base.reason = refusal[1]
        return base
    mode = str(entry.get("mode") or "native")
    if mode not in ("native", "hybrid"):
        base.reason = f"{family}: manifest names an unknown route mode {mode!r}"
        return base
    reason = entry.get("reason") or f"{family} is {qualification} on {cell}"
    if spelling != family:
        reason = f"{reason} (core advertises it as {spelling})"
    if mode == "hybrid":
        try:
            pre, post = hybrid_stages(entry)
        except ValueError as exc:
            base.reason = f"{family}: {exc}; fix the manifest entry before routing traffic to it"
            return base
        components = tuple(pre + post)
        stayed = ", ".join([*(f"{c} (pre-stage)" for c in pre), *(f"{c} (post-stage)" for c in post)])
        reason = f"{reason} (hybrid: {stayed or 'text_encoder (pre-stage)'} stays on the Python worker)"
    else:
        components = ()
    return RouteDecision(mode=mode, reason=reason,
                         family=family, cell=cell, qualification=qualification,
                         manifest_path=manifest_path, hybrid_components=components,
                         first_frame=first_frame, last_frame=last_frame,
                         camera_motion=bool((entry.get("accepts") or {}).get("camera_motion")))


# The core may spell a family with the hyphen form until its canonical alias
# lands (msg-016 names ltx25_distilled canonical; the core shipped
# model.ltx2_5_distilled first). Accepting either for this one pair keeps a
# Cell 3 promotion from silently falling back to legacy over a spelling, and
# the granting reason always names the spelling the core actually used.
_FAMILY_ALIASES = {
    "ltx25_distilled": ("ltx2_5_distilled",),
    "ltx23_distilled": ("ltx2_3_distilled",),
}


def _core_family_state(capabilities: dict[str, str], family: str) -> tuple[str | None, str]:
    """(qualification state, the family spelling the core used, or the canonical
    name when nothing was advertised)."""
    for spelling in (family, *_FAMILY_ALIASES.get(family, ())):
        state = capabilities.get(f"model.{spelling}")
        if state is not None:
            return state, spelling
    return None, family

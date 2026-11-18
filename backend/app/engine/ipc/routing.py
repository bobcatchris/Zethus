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


def stage2_tokens(width: int, height: int, frames: int) -> int:
    """The LTX 2.5 core's stage-2 token count for a clip (Z-251): one latent frame per 8 pixel frames
    plus the first, one latent cell per 32 pixels with each side rounded up to a multiple of 64
    (``ltx25_pipeline.cpp`` kTimeScale 8, kSpaceScale 32, round_up_64). 832x512 at 145 frames is 19 x 26 x 16 =
    7,904 tokens; at 241 frames 12,896. A route entry that names ``max_stage2_tokens`` sends a bigger clip
    to the Python worker, with the number in the reason."""
    def cells(pixels: int) -> int:
        return ((int(pixels) + 63) // 64 * 64) // 32
    return ((int(frames) - 1) // 8 + 1) * cells(width) * cells(height)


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
IMAGE_IMG2IMG_KINDS = frozenset({"ph3_image", "minimax_h3_image", "minimax_h3_image_hybrid"})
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
        "format": str(job.get("format") or "h264"),
        "teacache": bool(job.get("teacache")),
        "step_cache": str(job.get("step_cache") or "none"),
        "continue_video": bool(job.get("continue_source")),
        "continue_truncate": int(job.get("continue_truncate") or 0),
        # Argon msg-602 (b): Prompt+ rides the wire (native_client sends prompt_enhancer); the hybrid route runs none of it
        "prompt_enhancer": bool(job.get("prompt_enhancer")),
    }


def _refused_input(entry: dict, inputs: dict) -> tuple[str, str, str] | None:
    """(input, what it carries, what the core says) for the first input this route entry does not take, or None.

    An entry with no ``accepts`` declaration takes none of the inputs: a job that carries one runs on the worker."""
    accepts = entry.get("accepts") or {}
    # Z-668 / Z-831: reference pictures (image_refs) are accepted by FastH3 Omni routes declaring accepts.image_refs.
    # When not accepted by the route, refuse so the job runs on worker instead.
    if inputs.get("image_refs") and not accepts.get("image_refs"):
        return "image_refs", INPUT_LABELS["image_refs"], "reference pictures (image_refs) are not defined by this route"
    if inputs.get("krea_conditioning") and not accepts.get("krea_conditioning"):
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
    for name in order:
        if name in ("image_start", "image_end") and staged_frames:
            continue
        if name == "loras" and adapters:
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
            # img2img: the native still-image routes take a strength in (0, 1] when the job carries a start
            # image (the fraction of the ladder to run); without one, only 0 (unset) or 1 (the full ladder).
            image_img2img = kind in IMAGE_IMG2IMG_KINDS and inputs.get("image_start")
            if not takes_denoise and not image_img2img:
                if value is not None and value != 0.0 and abs(value - 1.0) > 1e-9:
                    core = ("denoising_strength is not defined by this route" if staged_frames
                            else "denoising_strength is not defined by the text-to-video route")
                    return name, f"a denoising strength of {value:g}", core
            elif value is not None and (value < 0.0 or value > 1.0 or not math.isfinite(value)):
                return name, f"a denoising strength of {value:g}", "denoising_strength must be a number from 0 to 1"
        elif name == "camera_motion":
            move = (value or "").strip().lower()
            if move and move != "static":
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
    if inputs:
        refused = _refused_input(entry, inputs)
        if refused is not None:
            name, carries, core_says = refused
            verb = ("would drop it without a trace" if name in GATEWAY_ONLY_INPUTS
                    else "would skip it without a note" if name in SILENT_SKIP_INPUTS else "would refuse it")
            base.reason = (f"{family}: the request carries {carries}, which the native route does not define "
                           f"(the core {verb}: {core_says}); the supervised Python worker runs it")
            return base
    cap = entry.get("max_stage2_tokens")
    if cap is not None and shape:
        try:
            tokens = stage2_tokens(shape["width"], shape["height"], shape["frames"])
        except (KeyError, TypeError, ValueError):
            tokens = None
        if tokens is not None and tokens > int(cap):
            base.reason = (f"{family}: {shape['width']}x{shape['height']} at {shape['frames']} frames is "
                           f"{tokens:,} stage-2 tokens, over this route's ceiling of {int(cap):,} "
                           f"({entry.get('ceiling_reason') or 'the default-settings receipts stop there'}); "
                           "the supervised Python worker runs it")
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
                         manifest_path=manifest_path, hybrid_components=components)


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

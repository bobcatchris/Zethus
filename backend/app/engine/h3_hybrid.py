"""The MiniMax H3 FL2VA hybrid handoff (Z-141 / Z-142 / Z-128).

The ``h3_fl2va`` route splits its components around the native core
(``native_routes.json``, Z-129): the Python worker keeps the Qwen3-VL-32B text
encoder (pre-stage) and the two VAEs (post-stage), the core runs the 50-block
DiT. Three moments, in order:

  pre-stage   ``h3_prestage`` - encode the prompt with the standalone
              Qwen3-VL (or the resident pipeline's own encoder), draw the
              deterministic CPU noise tape, stage everything as safetensors
              under ``Temp/ipc_staging/<job_id>/``, then flush VRAM
              (``PipelineCache.release_all`` -> ``gc.collect`` ->
              ``torch.cuda.empty_cache``) BEFORE the core takes the job.
  core        the DiT denoises from the staged tape and writes the final
              video/audio latents back into the same staging directory,
              returning ``output_video_latent`` / ``output_audio_latent``
              ``PayloadRef``\\ s on the v1.2 ``JobOutcome``.
  post-stage  ``h3_poststage`` - load the standalone video VAE (bf16,
              ``"truncate"`` uint8 rounding) and audio VAE (fp32) under
              Profile 4, decode, trim the audio to the 32 kHz target + tail,
              mux a ``+faststart`` MP4 via ``exporter.py``, merge the phase
              timings and component routes, and clean the staging directory.

Every geometry and noise formula here mirrors the reference engine
(``models/minimax_h3/pipeline.py`` L1166-L1186 and L71-75) so the native core
matches PyTorch tensor-for-tensor on the staged tape; the probe cross-checks
the formulas against the vendored engine's own functions.

Torch-free at module scope: the gateway may import this module for its
constants; torch (and the reference engine) load only inside the functions
that run in the worker process.
"""
from __future__ import annotations

import gc
import json
import math
import shutil
import time

H3_FAMILY = "h3_fl2va"

# --- the reference engine's constants (models/minimax_h3/pipeline.py L36-L44) -----------
AUDIO_SAMPLE_RATE = 32000
AUDIO_LATENT_FPS = 40.0
H3_AUDIO_TAIL_LATENTS = 5
# the blend weight of a keyframe latent against its noise aug
# (components/packing.py MINIMAX_H3_KEYFRAME_NOISE_AUG; transformer.VISUAL_COND_TIMESTEP)
VISUAL_COND_TIMESTEP = 0.999

# the family's frame ladder: valid clip lengths are FRAME_OFFSET + FRAME_STEP * k
# (FAMILY_SPECS frame_formula (17, 5); the reference's normalize_frame_count(., 5, 17, 5))
FRAME_OFFSET = 5
FRAME_STEP = 17
SIZE_SNAP = 16


# --- latent geometry (torch-free; mirrors pipeline.py L71-75 and L1166-L1168) ------------
def align_frames(frames) -> int:
    """Snap a requested frame count onto the family's 5 + 17k ladder (ceil)."""
    count = int(frames or 0) or FRAME_OFFSET
    count = max(FRAME_OFFSET, count)
    return math.ceil(max(0, count - FRAME_OFFSET) / FRAME_STEP) * FRAME_STEP + FRAME_OFFSET


def video_latent_frames(frames) -> int:
    """The video latent frame count of a target clip (pipeline.py L71-75)."""
    if int(frames or 1) == 1:
        return 1
    aligned = align_frames(frames)
    return 2 + ((aligned - FRAME_OFFSET) // FRAME_STEP) * 5


def latent_grid(height: int, width: int) -> tuple[int, int]:
    """(latent_h, latent_w) of a target resolution: ceil(pixel / 16)."""
    return math.ceil(int(height) / SIZE_SNAP), math.ceil(int(width) / SIZE_SNAP)


def audio_latent_frames(frames, fps: float = 24.0) -> int:
    """Audio latent columns of a T2V clip: the target span at AUDIO_LATENT_FPS plus the tail
    the decoder needs so the audio under the last frame is complete (pipeline.py L1168)."""
    return round(align_frames(frames) / float(fps) * AUDIO_LATENT_FPS) + H3_AUDIO_TAIL_LATENTS


def latent_geometry(frames, height: int, width: int, fps: float = 24.0) -> dict:
    """The full staged-tape geometry of one job, as the reference computes it."""
    aligned = 1 if int(frames or 1) == 1 else align_frames(frames)
    latent_h, latent_w = latent_grid(height, width)
    return {"frames": aligned, "fps": float(fps),
            "latent_t": video_latent_frames(frames),
            "latent_h": latent_h, "latent_w": latent_w,
            "audio_t": audio_latent_frames(frames, fps),
            "audio_sample_rate": AUDIO_SAMPLE_RATE}


def resolution_of(job: dict, spec: dict) -> tuple[int, int]:
    """(width, height) of a job: its ``resolution`` "WxH", else the spec default."""
    width, height = 0, 0
    resolution = str(job.get("resolution") or "")
    if "x" in resolution.lower():
        left, _, right = resolution.lower().partition("x")
        try:
            width, height = int(left), int(right)
        except ValueError:
            width, height = 0, 0
    return (width, height) if width and height else (int(spec.get("width") or 832),
                                                     int(spec.get("height") or 480))


def wire_attention_mode(family: str, requested) -> str:
    """The attention mode an H3 job puts on the wire, from what was asked for (Z-290).

    Two rules, both about not asking the core for something it refuses by name:

    * **Z-290 - a mode the family does not declare is clamped to ``auto``.** The H3 validator
      checks the family's manifest ``attention_modes`` and refuses anything outside it
      (``ipc_engine.cpp:558-566``). FastH3 Omni declares only ``vsa``, so a Studio choice of
      Flash or SDPA used to pass through here untouched and every such job was refused; FL2VA
      declares ``sdpa``/``flash``/``veda`` and keeps a dense choice.
    * **veda/vsa ride as ``auto``** because this core carries no sparse module for them yet.
      That is not a silent fallback: the receipt keeps ``attention_requested`` as it was asked.

    Returns one of ``auto`` / ``flash`` / ``sdpa``. ``auto`` resolves to the family's own mode."""
    from .. import config
    mode = str(requested or "").strip().lower()
    if mode not in config.ATTENTION_MODES:
        mode = "auto"
    declared = tuple(config.ATTENTION_FAMILY_MODES.get(family) or ())
    if declared and mode != "auto" and mode not in declared:
        mode = "auto"
    if mode in ("veda", "vsa"):
        mode = "auto"
    return mode


# --- the deterministic CPU noise tape (pipeline.py L1169-1186) ---------------------------
def unpack_audio_rows(rows):
    """The packed ``(audio_t * 2, 32)`` draw -> the latent the DiT denoises and the
    audio VAE decodes: ``[1, 32, 2, audio_t]`` (channels, stereo, frames) - the full
    ``transformer.unpack_audio`` chain over ``packing.unpack_audio_tokens``, which
    permutes twice."""
    import numpy as np
    array = np.ascontiguousarray(rows, dtype="<f4")
    audio_t = array.shape[0] // 2
    return array.reshape(2, audio_t, array.shape[-1]).transpose(0, 2, 1).transpose(1, 0, 2)[None]


def draw_initial_noise(seed: int, geometry: dict, condition_shapes: list[tuple] | None = None) -> dict:
    """The exact initial-noise tape the reference pipeline draws, on the CPU, in order:

    1. one ``randn`` per conditioning latent, in presentation order (first frame,
       then end frame - ``_prepare_condition_rows``, pipeline.py L1170-1175);
    2. the video noise ``[1, 24, latent_t, latent_h, latent_w]`` (L1172);
    3. the audio noise, drawn packed then ``unpack_audio``\\ d (L1186).

    Drawing the conditioning noise keeps the tape aligned with the reference when
    first/end frame conditioning is staged (Z-128) - the core consumes the staged
    values, never its own RNG. Torch loads lazily; a CPU generator needs no GPU."""
    import torch

    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    cond_noises = []
    for shape in condition_shapes or ():
        cond_noises.append(torch.randn(tuple(shape), generator=generator,
                                       dtype=torch.float32, device="cpu").numpy())
    video = torch.randn((1, 24, int(geometry["latent_t"]), int(geometry["latent_h"]),
                         int(geometry["latent_w"])), generator=generator,
                        dtype=torch.float32, device="cpu").numpy()
    packed = torch.randn((int(geometry["audio_t"]) * 2, 32), generator=generator,
                         dtype=torch.float32, device="cpu").numpy()
    return {"video_noise": video, "audio_noise": unpack_audio_rows(packed),
            "condition_noises": cond_noises}


def _encoder_items(items) -> list:
    """The presentation items in the form ``encoder.encode`` takes (Z-392: the failure behind the sparse_coo one).

    The first/last-frame conditions stage ``presentation`` as numpy (``encode_conditioning_latents`` returns
    arrays so they can ride the tape), but the prompt encoder is the reference's, and the reference hands it the
    TENSOR ``_qwen_frames`` returns: ``encode`` calls ``frames.to(device=...)``, which a numpy array does not have
    (the first card run of the Z-392 fix raised ``AttributeError: 'numpy.ndarray' object has no attribute 'to'``
    here). An array becomes a tensor again, sharing its memory; anything else passes through unchanged."""
    import numpy as np
    import torch

    prepared = []
    for item in items or ():
        frames = item.get("frames") if hasattr(item, "get") else None
        if isinstance(frames, np.ndarray):
            item = {**item, "frames": torch.from_numpy(np.ascontiguousarray(frames))}
        prepared.append(item)
    return prepared


# --- prompt encode (the pre-stage's text half) --------------------------------------------
def encode_prompt_standalone(prompt: str, items=(), note=None, family: str = H3_FAMILY) -> dict:
    """Standalone Qwen3-VL-32B encode for the hybrid pre-stage on a fresh worker.

    Loads only the text encoder (``nvfp4_awq``, the Eros pairing both H3 variants
    share) from the family's spec, runs the same ``encode(prompt, items, device,
    dtype)`` the pipeline's ``_encode_prompt`` runs (pipeline.py L525-533), and
    returns the hidden state and per-token tags exactly as the token refiner
    consumes them. Mirrors the Z-136 standalone Gemma pattern. ``ph3_image`` names
    its own 4B encoder and folds the connector into the returned context."""
    import torch

    from .. import config
    from . import engine_bridge

    note = note or (lambda _message: None)
    family = family if family in engine_bridge.FAMILY_SPECS else H3_FAMILY
    spec = engine_bridge.FAMILY_SPECS[family]
    qwen_file = engine_bridge._ck(spec["files"]["text_encoder"])
    ph3_image = family == "ph3_image"
    # the load-vs-run split the prestage breakdown names (Z-112 item 4): on a fresh
    # worker the encoder load is the cost, on a warm one the encode is
    load_started = time.perf_counter()
    engine_bridge.prepare_environment()
    config.set_profile_for_kind(spec.get("kind", "video"), family)
    from models.minimax_h3.minimax_h3_main import _load_text_encoder  # noqa: PLC0415

    note(f"{family}: Qwen3-VL text encoder (standalone load)")
    previous_device = torch.get_default_device()
    torch.set_default_device(None)
    try:
        if ph3_image:
            encoder = _load_text_encoder(qwen_file, torch.bfloat16,
                                         config_folder=engine_bridge.QWEN3_VL_4B_FOLDER, ph3_image=True)
        else:
            encoder = _load_text_encoder(qwen_file, torch.bfloat16)
    finally:
        torch.set_default_device(previous_device)
    encoder.eval().requires_grad_(False)
    offload = engine_bridge._profile_pipe({"text_encoder": encoder}, None)
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    encoder_load_ms = round((time.perf_counter() - load_started) * 1000.0, 1)
    try:
        with torch.no_grad():
            context, tags = encoder.encode(prompt, _encoder_items(items), device, torch.bfloat16)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return {"context": context.detach().to("cpu"), "token_tags": tags.detach().to("cpu"),
                "prompt": prompt, "family": family, "encoder_load_ms": encoder_load_ms}
    finally:
        try:
            offload.release()
        except Exception:
            pass
        del encoder
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _run_h3_child(request: dict, *, job_id: str | None, note=None, prefix: str, timeout_s: float = 300.0,
                  work_dir=None) -> dict:
    """Run an H3 pre-stage step in a short-lived child process so ROCm/HIP segments die with it."""
    import os as _os
    import sys as _sys
    import tempfile as _tempfile
    from pathlib import Path
    from . import encode_child as _child
    from . import engine_bridge

    work = Path(work_dir) if work_dir is not None else Path(_tempfile.mkdtemp(prefix=prefix))
    try:
        result = _child.run_child(
            request, python=_sys.executable, cwd=Path(__file__).resolve().parents[2],
            env=dict(_os.environ), request_path=work / "request.json",
            result_path=work / "result.json", log_path=work / "child.log",
            timeout_s=timeout_s)
    except _child.EncodeChildFailed as exc:
        if job_id and getattr(exc, "spill", None):
            _child.merge_child_spill(job_id, exc.spill)
        raise engine_bridge.HybridStagingRefused(str(exc)) from exc
    engine_bridge._record_child_exit(job_id)
    spill = result.get("spill") or {}
    if job_id:
        _child.merge_child_spill(job_id, spill)
    if note is not None:
        if spill.get("samples"):
            note(f"hybrid: cold {prefix.strip('_')} in a child, peak shared {spill.get('peak_shared_process_mb')} MB "
                 f"over {spill.get('samples')} samples (source {spill.get('source')})")
        else:
            note("hybrid: cold encode in a child reported NO spill samples - the guard cannot see this encode")
    shutil.rmtree(work, ignore_errors=True)
    return result


def _encode_prompt_via_child(prompt: str, items=(), note=None, *, job_id: str | None = None,
                             family: str = H3_FAMILY) -> dict:
    import tempfile as _tempfile
    from pathlib import Path
    import numpy as np

    work = Path(_tempfile.mkdtemp(prefix="z343_h3_prompt_"))
    serialized_items = []
    for idx, item in enumerate(items or ()):
        frames = item.get("frames") if hasattr(item, "get") else None
        if frames is not None:
            if hasattr(frames, "detach"):
                arr = frames.detach().to("cpu").numpy()
            else:
                arr = np.asarray(frames)
            frames_path = work / f"item_{idx}.npy"
            np.save(frames_path, arr, allow_pickle=False)
            serialized_items.append({"type": item.get("type", "image"), "frames_path": str(frames_path)})
        else:
            serialized_items.append(item)
    request = {"kind": "h3_prompt", "family": family, "prompt": prompt, "items": serialized_items}
    return _run_h3_child(request, job_id=job_id, note=note, prefix="z343_h3_prompt_",
                         timeout_s=300.0, work_dir=work)


def _has_image_conditioning(job: dict) -> bool:
    return bool(
        job.get("image_b64") is not None
        or job.get("image_path") is not None
        or job.get("image_end_b64") is not None
        or job.get("image_end_path") is not None
        or (job.get("image_refs") or [])
    )


def _serialize_image_ref(item) -> str:
    import base64
    import io
    if isinstance(item, str):
        return item
    if isinstance(item, bytes):
        return "data:image/png;base64," + base64.b64encode(item).decode("ascii")
    buf = io.BytesIO()
    _to_pil(item).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _encode_conditioning_via_child(job: dict, *, height: int, width: int, note=None,
                                   family: str = H3_FAMILY) -> list[dict]:
    if not _has_image_conditioning(job):
        return []
    safe_job = {
        "image_b64": job.get("image_b64"),
        "image_path": job.get("image_path"),
        "image_end_b64": job.get("image_end_b64"),
        "image_end_path": job.get("image_end_path"),
        "image_refs_relative_size": job.get("image_refs_relative_size"),
        "image_refs": [_serialize_image_ref(r) for r in (job.get("image_refs") or [])[:9]],
    }
    request = {"kind": "h3_conditioning", "family": family, "height": int(height),
               "width": int(width), "job": safe_job}
    result = _run_h3_child(request, job_id=job.get("job_id"), note=note, prefix="z343_h3_cond_",
                           timeout_s=180.0)
    conditions = []
    for item in result.get("items") or ():
        conditions.append({
            "anchor": item["anchor"],
            "latent": result[item["latent_key"]],
            "shape": tuple(item["shape"]),
            "timestep": item["timestep"],
            "presentation": result[item["presentation_key"]],
        })
    return conditions


def _job_family(job: dict) -> str:
    """The family a job runs as: its own resolved family when it is an H3 one, else FL2VA."""
    from . import engine_bridge

    family = engine_bridge.resolve_family(job.get("model_id") or "") or H3_FAMILY
    if family != "ph3_image" and not (family in (H3_FAMILY, "h3_fasth3_omni", "h3_fasth3_omni_w4a8", "h3_eros")
                                      or family.startswith("h3_")):
        family = H3_FAMILY
    return family


def _encode_prompt_worker(job: dict, note=None, items=()) -> dict:
    """The real encoder path: reuse the resident pipeline's own Qwen3-VL when one is
    loaded (either H3 family - the encoder checkpoint is the same file), else run in a
    short-lived child process so ROCm/HIP segments die with the child."""
    from . import engine_bridge

    prompt = engine_bridge.camera_motion_prompt(job.get("prompt") or "", job.get("camera_motion"))
    # every H3 family shares the 32B encoder, so a resident one is reusable - except for
    # ph3_image, whose 4B encoder and connector are its own
    cache = None if _job_family(job) == "ph3_image" else next(
        (c for c in engine_bridge.PipelineCache._instances
         if c.handle and c.key and (c.key in (H3_FAMILY, "h3_fasth3_omni", "h3_fasth3_omni_w4a8", "h3_eros") or c.key.startswith("h3_"))), None)
    if cache is not None:
        import torch
        handle = cache.ensure(cache.key, note)
        pipeline = handle.get("pipeline") or {}
        encoder = getattr(pipeline, "text_encoder", None)
        if encoder is None or not hasattr(encoder, "encode"):
            raise RuntimeError(f"{cache.key}: no Qwen3-VL encoder on the resident pipeline, "
                               "so the hybrid pre-stage cannot reproduce the pipeline's material")
        with torch.no_grad():
            context, tags = encoder.encode(prompt, _encoder_items(items),
                                           pipeline.device, pipeline.dtype)
        # the encoder is already resident here, so its load share is zero
        return {"context": context.detach().to("cpu"), "token_tags": tags.detach().to("cpu"),
                "prompt": prompt, "family": cache.key, "encoder_load_ms": 0.0}
    return _encode_prompt_via_child(prompt, items, note, job_id=job.get("job_id"),
                                    family=_job_family(job))


# --- first / last frame conditioning (Z-128) ----------------------------------------------
def _frames_view(video):
    """The CONDITIONING video in the 4-D (C, T, H, W) form the frame formatter expects (Z-392).

    The VAE wants a 5-D (1, C, T, H, W) batch - that is what `video` is when it is built two lines
    above - while `_qwen_frames` -> `guide_to_float(...).permute(1, 2, 3, 0)` is a FOUR-dimensional
    permute, so the batch dimension has to come off. A sparse tensor is densified first: `permute` on
    sparse_coo raises the same shape sentence for a different reason, and the frame formatter cannot
    use a sparse one either way. Four identical tracebacks named this site tonight.
    """
    # densify FIRST: a sparse_coo tensor does not support squeeze, so squeezing before densifying
    # raises the same sentence this function exists to remove (the probe's case C caught that order)
    if getattr(video, "is_sparse", False):
        video = video.to_dense()
    return video.squeeze(0) if getattr(video, "dim", lambda: 0)() == 5 else video


def _resolve_canvas(width, height, short_edge, max_pixels=None):
    ratio = width / height
    if ratio >= 1.0:
        target_w, target_h = short_edge * ratio, float(short_edge)
    else:
        target_w, target_h = float(short_edge), short_edge / ratio
    if max_pixels is not None and target_w * target_h > max_pixels:
        scale = math.sqrt(max_pixels / (target_w * target_h))
        target_w, target_h = target_w * scale, target_h * scale
    return max(32, round(target_h / 32) * 32), max(32, round(target_w / 32) * 32)


def _to_pil(frame):
    from PIL import Image
    import numpy as np
    import torch
    if isinstance(frame, Image.Image):
        return frame.convert("RGB")
    if torch.is_tensor(frame):
        if frame.ndim == 4:
            frame = frame[:, 0]
        array = frame.permute(1, 2, 0).add(1.0).mul_(127.5).round_().clamp_(0, 255).byte().cpu().numpy()
        return Image.fromarray(array)
    return Image.fromarray(np.asarray(frame).astype(np.uint8)).convert("RGB")


def _pil_to_video(image):
    import numpy as np
    import torch
    return torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float().div_(127.5).sub_(1.0).unsqueeze(1)


def _prepare_image_reference(image, target_width: int, target_height: int, image_refs_relative_size: float = 100.0):
    """Z-831: Prepare reference image by resizing to match pixel budget under image_refs_relative_size."""
    if image is None:
        return None
    from PIL import Image
    image = _to_pil(image)
    ratio = image.width / image.height
    pixel_budget = target_width * target_height * image_refs_relative_size / 100.0
    target_h, target_w = _resolve_canvas(*image.size, math.sqrt(pixel_budget / max(ratio, 1.0 / ratio)))
    if image.size != (target_w, target_h):
        image = image.resize((target_w, target_h), Image.Resampling.LANCZOS)
    return _pil_to_video(image)


def encode_conditioning_latents(job: dict, *, height: int, width: int, note=None,
                                family: str = H3_FAMILY) -> list[dict]:
    """The rack's ``image_start`` / ``image_end`` and ``image_refs`` as the reference conditions them.

    Mirrors ``_add_image_condition`` (pipeline.py L602-615): the picture is resized
    to the target grid, encoded with the video VAE's ``encode_condition`` (the
    normalized latent, ``[1, 24, 1, latent_h, latent_w]`` fp32), and shown to the
    prompt encoder as a presentation item. The noise-aug draw itself happens in
    :func:`draw_initial_noise` - the shapes returned here lead the tape, in the
    reference's order (first frame, then end frame, followed by reference images).

    Only callable inside the worker (torch + the VAE); returns [] for a T2V job."""
    import torch

    from . import engine_bridge

    image_refs = job.get("image_refs") or []
    if job.get("image_b64") is None and job.get("image_path") is None \
            and job.get("image_end_b64") is None and job.get("image_end_path") is None \
            and not image_refs:
        return []
    note = note or (lambda _message: None)
    engine_bridge.prepare_environment()
    vaes = load_standalone_vaes(note, family=family)
    from models.minimax_h3.pipeline import _qwen_frames  # noqa: PLC0415

    conditions: list[dict] = []
    try:
        for anchor, b64_key, path_key in (("first", "image_b64", "image_path"),
                                          ("end", "image_end_b64", "image_end_path")):
            if job.get(b64_key) is None and job.get(path_key) is None:
                continue
            image = engine_bridge._load_image_bytes(job.get(b64_key), job.get(path_key))
            if image is None:
                continue
            frame = engine_bridge._image_tensor(image, width, height, frame=False)  # (3, H, W)
            video = frame.unsqueeze(1).unsqueeze(0)                                # (1, 3, 1, H, W)
            with torch.no_grad():
                latent = vaes["video_vae"].encode_condition(video, vaes["encode_device"]).cpu()
            conditions.append({"anchor": anchor,
                               "latent": latent.detach().to(torch.float32).numpy(),
                               "shape": tuple(latent.shape),
                               "timestep": VISUAL_COND_TIMESTEP,
                               "presentation": _qwen_frames(_frames_view(video).clone()).numpy()})
        # Z-831: FastH3 Omni multi-reference images (up to 9 reference images)
        if image_refs:
            rel_size = float(job.get("image_refs_relative_size") or 100.0)
            for idx, ref_item in enumerate(image_refs[:9]):
                image = engine_bridge._load_image_bytes(ref_item, None) if isinstance(ref_item, (str, bytes)) else ref_item
                if image is None:
                    continue
                video = _prepare_image_reference(image, width, height, rel_size)
                if video is None:
                    continue
                video = video.unsqueeze(0)  # (1, 3, 1, H, W)
                with torch.no_grad():
                    latent = vaes["video_vae"].encode_condition(video, vaes["encode_device"]).cpu()
                conditions.append({
                    "anchor": f"ref_{idx}",
                    "latent": latent.detach().to(torch.float32).numpy(),
                    "shape": tuple(latent.shape),
                    "timestep": VISUAL_COND_TIMESTEP,
                    "presentation": _qwen_frames(_frames_view(video).clone()).numpy(),
                })
    finally:
        vaes["release"]()
    return conditions


# --- the pre-stage -------------------------------------------------------------------------
def h3_prestage(job: dict, *, emit, encode=None, draw=None, flush=None,
                conditions=None, staging_root=None, hybrid_components=None,
                flush_policy: str = "full") -> dict:
    """The explicit H3 hybrid pre-stage (Z-141 + Z-128).

    1. encode the first/last frame conditioning latents when the job carries them
       (they need the Python-side video VAE, and their noise draws lead the tape);
    2. encode the prompt with the family's Qwen3-VL (the presentation includes the
       conditioning frames, exactly as the pipeline would show them);
    3. draw the deterministic CPU noise tape with the job's seed;
    4. stage context, token tags, both noise tensors and the conditioning latents
       as safetensors under ``Temp/ipc_staging/<job>/`` with a manifest;
    5. release the resident pipeline and flush VRAM, in that order, BEFORE the
       handoff (same contract as the Z-110 text pre-stage).

    ``hybrid_components`` is the route decision's own split (Cursor 17:50 item A):
    the staged list must be the manifest entry's - the dispatch runs the post-stage
    only for the components the route names, so a hardcoded subset here would leave
    the core's latents undecoded. ``encode`` (``(job, note, items) -> states``),
    ``draw``, ``conditions`` and ``flush`` are injectable so the CPU probe runs the
    whole flow with no torch model. A benchmark/strict job is refused here, not
    silently hybridised.
    """
    from pathlib import Path

    import numpy as np

    from .. import config
    from . import engine_bridge
    from .ipc import staging

    job_id = job.get("job_id") or "unnamed"
    if job.get("benchmark") or job.get("strict_backend"):
        raise engine_bridge.HybridStagingRefused(
            "a benchmark/strict run refuses the hybrid route: its text stage would run on a "
            "different backend than the part being measured")
    root = staging_root if staging_root is not None else config.WORKSPACE_ROOT
    directory = staging.stage_dir(root, job_id)
    note = None if emit is None else (lambda message: emit({"event": "model_load",
                                                            "job_id": job_id, "phase": message}))
    # the job's own family (h3_fl2va or h3_fasth3_omni): it decides the attention
    # default and the manifest's family field; the staged components themselves are
    # the same checkpoints for both (Qwen3-VL encoder, the two VAEs), so the fl2va
    # spec's file names serve both
    family = _job_family(job)
    spec = engine_bridge.FAMILY_SPECS.get(family) or engine_bridge.FAMILY_SPECS[H3_FAMILY]
    width, height = resolution_of(job, spec)
    fps = float(spec.get("fps") or 24.0)
    geometry = latent_geometry(job.get("frames"), height, width, fps)
    seed = int(job.get("seed") if job.get("seed") is not None else 0)

    clock = engine_bridge._PrestageClock()
    if conditions is not None:
        staged_conditions = conditions
    else:
        with clock.span("conditioning"):
            staged_conditions = _encode_conditioning_via_child(
                job, height=height, width=width, note=note, family=family)
    expected_cond = (1, 24, 1, *latent_grid(height, width))
    for entry in staged_conditions:
        if entry.get("anchor") in ("first", "end"):
            if tuple(entry["latent"].shape) != expected_cond:
                raise RuntimeError(f"{H3_FAMILY}: a conditioning latent has shape "
                                   f"{entry['latent'].shape}, expected {expected_cond}")
        else:
            if tuple(entry["latent"].shape[:3]) != (1, 24, 1):
                raise RuntimeError(f"{H3_FAMILY}: a reference image latent has shape "
                                   f"{entry['latent'].shape}, expected (1, 24, 1, ...)")

    # the prompt-hash staged-text cache (Z-185 commit 2): the context and the token tags
    # depend on the prompt and the conditioning presentation shown to the encoder - never
    # on the seed, steps or resolution - so a seed sweep over one prompt skips the
    # encoder entirely. The noise tapes are drawn per seed as before; only this pair caches.
    cache_on = engine_bridge._text_cache_enabled()
    cache_key = engine_bridge._text_cache_key(
        family, job.get("prompt") or "", "",
        camera_motion=job.get("camera_motion") or "",
        presentations=[entry["presentation"] for entry in staged_conditions])
    cache_dir = engine_bridge._text_cache_dir(staging_root if staging_root is not None
                                              else config.WORKSPACE_ROOT, family, cache_key)
    cached = (engine_bridge._text_cache_load(cache_dir, directory,
                                             ("text_hidden_states", "text_token_tags"))
              if cache_on else None)
    if cached is not None:
        if note is not None:
            note(f"{family}: staged text cache HIT {cache_key} (encoder skipped)")
        states = None                               # no encode ran; prompt rides the job
        context_bits = tags_array = None            # read back from the staged copies below
    else:
        with clock.span("encode"):
            states = _checked_states((encode or _encode_prompt_worker)(
                job, note,
                [{"type": "image", "frames": entry["presentation"]} for entry in staged_conditions]))
        # the encoder's own load share, when the real path reported one (an injected probe
        # encoder does not; the span above still names the whole encode wall)
        reported_load = states.pop("encoder_load_ms", None)
        if reported_load is not None:
            clock.subshare("encoder_load_ms", reported_load)
        context = states["context"]
        tags = states["token_tags"]
        if hasattr(context, "detach") or hasattr(tags, "detach"):
            import torch
            context = context.detach().to("cpu")
            tags = tags.detach().to("cpu")
            # bf16 travels as its raw uint16 bits; the safetensors header says BF16
            context_bits = (context.view(torch.uint16).numpy() if context.dtype == torch.bfloat16
                            else context.float().numpy())
            tags_array = tags.long().numpy()
        else:
            # a numpy encoder result: uint16 IS the bf16-bit payload (staged as BF16), anything
            # else lands as F32
            context_arr = np.asarray(context)
            context_bits = (context_arr if context_arr.dtype == np.dtype("<u2")
                            else context_arr.astype("<f4"))
            tags_array = np.asarray(tags)
        if tags_array.ndim == 1:
            tags_array = tags_array[None, :]
        if tags_array.shape[-1] != context_bits.shape[-2]:
            raise RuntimeError(f"{H3_FAMILY}: {tags_array.shape[-1]} token tags for "
                               f"{context_bits.shape[-2]} context tokens; the tape is misaligned")

    with clock.span("noise_draw"):
        noises = (draw or draw_initial_noise)(seed, geometry,
                                              [tuple(entry["shape"]) for entry in staged_conditions])
    expected_video = (1, 24, geometry["latent_t"], geometry["latent_h"], geometry["latent_w"])
    if tuple(noises["video_noise"].shape) != expected_video:
        raise RuntimeError(f"{H3_FAMILY}: the drawn video noise has shape "
                           f"{noises['video_noise'].shape}, the geometry says {expected_video}")

    # what the job (or the family default) asks for, recorded for the receipt...
    attention_requested = str(job.get("attention") or config.attention_for(family))
    # ...and what goes on the wire (see wire_attention_mode for both rules)
    attention_mode = wire_attention_mode(family, attention_requested)

    stage_started = time.perf_counter()
    staged: dict = {"staging": {"dir": str(directory),
                                "prompt": (states.get("prompt") if states is not None
                                           else job.get("prompt")),
                                "family": family, "seed": seed, "geometry": geometry,
                                "attention_mode": attention_mode,
                                "attention_requested": attention_requested,
                                "text_cache": {"hit": cached is not None, "key": cache_key}}}
    # top-level: the dispatch merges staged into the job, and the spec builder reads
    # attention_mode from there; the manifest copies ride for the receipt
    staged["attention_mode"] = attention_mode
    staged["attention_requested"] = attention_requested
    if cached is not None:
        # Z-185 commit 2: the pair is already linked into the staging dir with its
        # recorded receipts - no encoder, no write
        staged["text_hidden_states_path"] = cached["text_hidden_states"]["path"]
        staged["staging"]["text_hidden_states"] = cached["text_hidden_states"]
        staged["text_token_tags_path"] = cached["text_token_tags"]["path"]
        staged["staging"]["text_token_tags"] = cached["text_token_tags"]
    else:
        write = staging.write_safetensors(directory / "text_hidden_states.safetensors",
                                          {"hidden_states": context_bits},
                                          dtype="BF16" if context_bits.dtype.itemsize == 2 else "F32")
        staged["text_hidden_states_path"] = write["path"]
        staged["staging"]["text_hidden_states"] = {"shape": list(context_bits.shape),
                                                   "sha256": write["sha256"], "bytes": write["bytes"]}
        write = staging.write_safetensors(directory / "text_token_tags.safetensors",
                                          {"token_tags": np.ascontiguousarray(tags_array, dtype="<i4")},
                                          dtype="I32")
        staged["text_token_tags_path"] = write["path"]
        staged["staging"]["text_token_tags"] = {"shape": list(tags_array.shape),
                                                "sha256": write["sha256"], "bytes": write["bytes"]}
    for key, name in (("initial_video_noise_path", "video_noise"),
                      ("initial_audio_noise_path", "audio_noise")):
        write = staging.write_safetensors(directory / f"{name}.safetensors",
                                          {name: np.ascontiguousarray(noises[name], dtype="<f4")})
        staged[key] = write["path"]
        staged["staging"][name] = {"shape": list(noises[name].shape), "sha256": write["sha256"],
                                   "bytes": write["bytes"]}
    if staged_conditions:
        # each staged conditioning file carries the latent AND its reference noise-aug draw,
        # so the core builds the condition rows with no RNG of its own; the timestep and
        # anchor ride in the manifest (both default to the VISUAL_COND_TIMESTEP weight)
        drawn = noises.get("condition_noises") or []
        ref_paths = []
        for index, entry in enumerate(staged_conditions):
            tensors = {"latent": np.ascontiguousarray(entry["latent"], dtype="<f4")}
            if index < len(drawn):
                tensors["cond_noise"] = np.ascontiguousarray(drawn[index], dtype="<f4")
            if entry["anchor"] == "first":
                field = "first_frame_latent_path"
                name = "first_frame_latent"
            elif entry["anchor"] == "end":
                field = "end_frame_latent_path"
                name = "end_frame_latent"
            else:
                field = f"reference_image_{index}_latent_path"
                name = f"reference_image_{index}_latent"
            write = staging.write_safetensors(
                directory / f"{name}.safetensors", tensors)
            staged[field] = write["path"]
            if entry["anchor"].startswith("ref_"):
                ref_paths.append(write["path"])
            staged["staging"][name] = {
                "anchor": entry["anchor"], "timestep": entry.get("timestep", VISUAL_COND_TIMESTEP),
                "shape": list(entry["latent"].shape), "sha256": write["sha256"],
                "bytes": write["bytes"]}
        if ref_paths:
            staged["image_ref_latent_paths"] = ref_paths
    (directory / "manifest.json").write_text(json.dumps(
        {"job_id": job_id, **staged["staging"]}, indent=2), encoding="utf-8")
    clock.measured("stage_write", (time.perf_counter() - stage_started) * 1000.0)
    # the entry is complete: link the staged text pair into the cache (best effort,
    # Z-185 commit 2) - the noise tapes and conditioning latents are per-job, never cached
    if cache_on and cached is None:
        staged["staging"]["text_cache"].update(engine_bridge._text_cache_receipt(
            engine_bridge._text_cache_commit(cache_dir, directory,
                                             {"text_hidden_states": staged["staging"]["text_hidden_states"],
                                              "text_token_tags": staged["staging"]["text_token_tags"]})))
    # the route's own split, not a hardcoded subset (Cursor 17:50 item A): the
    # dispatch runs the VAE post-stage only for the components this list names
    staged["hybrid_components"] = (list(hybrid_components) if hybrid_components
                                   else ["text_encoder"])
    staged["geometry"] = geometry
    # stage first, then free: the core is handed the job only after the VRAM is back.
    # policy comes from the dispatch's decision (Z-185 commit 1); an injected flush
    # (the probes) keeps its own signature and takes no policy
    with clock.span("flush"):
        if flush is not None:
            staged["flush"] = flush(note)
        else:
            staged["flush"] = engine_bridge._flush_worker_vram(note, policy=flush_policy)
    # Z-112 item 4 (Cursor 19:38): the prestage's wall is named per phase, not lost
    # between route_selected and the core handoff; the dispatch adds core_connect_ms
    staged["prestage_breakdown"] = clock.breakdown()
    if note is not None:
        phases = staged["prestage_breakdown"]["phases_ms"]
        note("prestage breakdown: " + ", ".join(f"{name} {value:g} ms"
                                                for name, value in phases.items())
             + f" (total {staged['prestage_breakdown']['total_ms']:g} ms)")
    return staged


def _checked_states(states: dict) -> dict:
    """The pre-stage encode result contract: a ``context`` hidden state and per-token
    ``token_tags`` (the probe's mocks return the same two keys)."""
    if "context" not in states or "token_tags" not in states:
        raise RuntimeError(f"{H3_FAMILY}: the prompt encode returned {sorted(states)}; the "
                           "pre-stage needs 'context' and 'token_tags'")
    return states


# --- the standalone VAEs (post-stage) ------------------------------------------------------
def load_standalone_vaes(note=None, family: str = H3_FAMILY):
    """The H3 video VAE (bf16 compute, int8 ConvRot checkpoint) and audio VAE (fp32)
    loaded standalone under the video profile (Profile 4 split default, rule 6) -
    only these two models, never the 34 GB transformer. Returns them with a
    ``release()`` that lets the memory manager go and flushes VRAM. ``ph3_image``
    loads its single-frame video VAE (no temporal compression)."""
    import torch

    from .. import config
    from . import engine_bridge

    note = note or (lambda _message: None)
    family = family if family in engine_bridge.FAMILY_SPECS else H3_FAMILY
    spec = engine_bridge.FAMILY_SPECS[family]
    engine_bridge.prepare_environment()
    config.set_profile_for_kind(spec.get("kind", "video"), family)
    from models.minimax_h3 import minimax_h3_main  # noqa: PLC0415

    video_name = spec["files"]["video_vae"]
    split_candidates = (minimax_h3_main.VIDEO_VAE_FILE, minimax_h3_main.VIDEO_VAE_LIGHT_FILE,
                        minimax_h3_main.X2_VAE_FILE)
    if getattr(minimax_h3_main, "VIDEO_VAE_SPLIT_INT8", False):
        split_candidates += (minimax_h3_main.VIDEO_VAE_INT8_FILE,
                             minimax_h3_main.VIDEO_VAE_LIGHT_INT8_FILE,
                             minimax_h3_main.X2_VAE_INT8_FILE)
    note(f"{family}: standalone video VAE + audio VAE (post-stage, "
         f"profile {config.MEMORY_PROFILE_VIDEO_DEFAULT})")
    video_vae = minimax_h3_main._load_video_vae(engine_bridge._ck(video_name),
                                                video_name in split_candidates,
                                                ph3_image=family == "ph3_image")
    audio_vae = minimax_h3_main._load_audio_vae(engine_bridge._ck(spec["files"]["audio_vae"]))
    offload = engine_bridge._profile_pipe({"video_vae": video_vae, "audio_vae": audio_vae}, None)

    def release():
        try:
            offload.release()
        except Exception:
            pass
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    return {"video_vae": video_vae, "audio_vae": audio_vae, "encode_device": device,
            "release": release}


def _read_latent(path: str, names: tuple[str, ...]):
    """One tensor out of a staged safetensors file: the first of ``names`` the file
    carries, else its single tensor (the staging reader validates the file shape
    before anything is decoded from it)."""
    from pathlib import Path

    from .ipc import staging

    arrays = staging.read_safetensors(path)
    for name in names:
        if name in arrays:
            return arrays[name]
    if len(arrays) == 1:
        return next(iter(arrays.values()))
    raise RuntimeError(f"staged latent {Path(str(path)).name} carries {sorted(arrays)}; "
                       f"expected one of {names}")


def _latent_digest_block(array, source_path: str) -> dict:
    """The receipt block the Z-147 gate reads against the Z-143 anchor: sha256 over the
    staged tensor's raw contiguous bytes (the same serialization the legacy dump hook's
    digests use, so byte-identical latents give byte-identical digests), plus the shape,
    dtype and stats the anchor receipt carries. A non-finite latent is recorded as such -
    the gate refuses it, the receipt never hides it."""
    import hashlib

    import numpy as np

    data = np.ascontiguousarray(array)
    finite = bool(np.isfinite(data).all())
    stats: dict = {"finite": finite}
    if data.size and finite:
        stats.update({"abs_max": round(float(np.abs(data.astype("<f4")).max()), 6),
                      "mean": round(float(data.astype("<f4", copy=False).mean()), 6),
                      "std": round(float(data.astype("<f4", copy=False).std()), 6)})
    return {"sha256": hashlib.sha256(data.tobytes()).hexdigest(),
            "shape": list(data.shape),
            "dtype": "F32" if data.dtype == np.dtype("<f4") else str(data.dtype),
            "source": str(source_path),
            **stats}


def _geometry_of(job: dict, result: dict, spec: dict) -> dict:
    """The job's staged geometry: the pre-stage's record when present, else recomputed
    from the request (identical formula, so a hand-built job still decodes)."""
    for source in (job, result):
        geometry = source.get("geometry") if isinstance(source, dict) else None
        if isinstance(geometry, dict) and "latent_t" in geometry:
            return geometry
    width, height = resolution_of(job, spec)
    return latent_geometry(job.get("frames"), height, width,
                           float(spec.get("fps") or 24.0))


def _flush_device_after_poststage() -> None:
    """Z-444 / Z-819 (Ruling 921): post-stage teardown. gc.collect() -> empty_cache() -> close_all() -> EmptyWorkingSet.
    Enforces strict per-stage host RAM unloading: VAE mmap views and working-set pages are freed immediately."""
    import gc
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    try:
        from engine.mmgp import safetensors2
        if hasattr(safetensors2, "close_all"):
            safetensors2.close_all()
    except Exception:
        pass

    try:
        import ctypes
        h_proc = ctypes.windll.kernel32.GetCurrentProcess()
        ctypes.windll.psapi.EmptyWorkingSet(h_proc)
    except Exception:
        pass


def h3_poststage(job: dict, result: dict, *, emit=None, load_vaes=None, finalize=None,
                 staging_root=None) -> dict:
    """The H3 hybrid post-stage (Z-142): decode the core's final latents and mux the clip.

    1. validate the ``output_video_latent`` / ``output_audio_latent`` refs and load both
       safetensors (the staging reader validates each file before it is trusted);
    2. load the standalone video VAE + audio VAE under Profile 4, decode the video with
       the pipeline's ``"truncate"`` uint8 rounding and the audio in fp32, trimmed to
       the 32 kHz target + tail exactly as the pipeline does (pipeline.py L1767-1787);
    3. mux a ``+faststart`` MP4 via ``exporter.py`` and set ``video_url`` to the served
       ``/outputs/videos/<name>`` path;
    4. merge ``vae_decode_ms`` / ``audio_vae_ms`` / ``mux_ms`` and the post-stage
       component routes into the receipt, and clean ``Temp/ipc_staging/<job_id>/``.

    ``load_vaes`` and ``finalize`` are injectable so the CPU probe runs the flow
    with mock decoders and a real ffmpeg mux. The staging directory is only
    removed after the artifact exists; a failed decode leaves it for the receipt.
    ZETHUS_KEEP_H3_STAGING (diagnostic, opt-in) retains it instead so the offline
    latent comparison against the Z-143 anchor can run after the job."""
    from pathlib import Path

    import numpy as np
    import torch

    from .. import config
    from . import engine_bridge, exporter
    from .ipc import staging

    job_id = job.get("job_id") or result.get("job_id") or "unnamed"
    family = _job_family(job)
    spec = engine_bridge.FAMILY_SPECS[family]
    image_family = spec.get("kind") == "image"
    video_ref = result.get("output_video_latent") or {}
    audio_ref = result.get("output_audio_latent") or {}
    video_path, audio_path = video_ref.get("path"), audio_ref.get("path")
    if not (video_path and (audio_path or image_family)):
        raise RuntimeError(f"{family}: the hybrid route promises a VAE post-stage but the core "
                           f"returned output_video_latent={video_ref} output_audio_latent={audio_ref}")
    note = None if emit is None else (lambda message: emit({"event": "model_load",
                                                            "job_id": job_id, "phase": message}))
    geometry = _geometry_of(job, result, spec)
    frames = int(geometry["frames"])
    video = _read_latent(video_path, ("video_latent", "latent", "video"))
    audio = None if image_family else _read_latent(audio_path, ("audio_latent", "latent", "audio"))
    expected_video = (1, 24, int(geometry["latent_t"]), int(geometry["latent_h"]),
                      int(geometry["latent_w"]))
    expected_audio = (1, 32, 2, int(geometry["audio_t"]))
    if tuple(video.shape) != expected_video:
        raise RuntimeError(f"{family}: the core's video latent has shape {tuple(video.shape)}, "
                           f"the staged geometry says {expected_video}")
    if audio is not None and (tuple(audio.shape)[-1] != expected_audio[-1]
                              or audio.size != math.prod(expected_audio)):
        raise RuntimeError(f"{family}: the core's audio latent has shape {tuple(audio.shape)}, "
                           f"the staged geometry says {expected_audio}")

    vaes = (load_vaes(note) if load_vaes is not None else load_standalone_vaes(note, family=family))
    try:
        started = time.perf_counter()
        decoded_video = vaes["video_vae"].decode(
            torch.from_numpy(np.array(video)).to(vaes["video_vae"]._model_dtype),
            "truncate")[0, :, :frames]
        vae_decode_ms = round((time.perf_counter() - started) * 1000.0, 1)
        decoded_audio = None
        audio_vae_ms = None
        if audio is not None:
            started = time.perf_counter()
            decoded_audio = vaes["audio_vae"].decode(torch.from_numpy(np.array(audio)))[0]  # (2, samples)
            audio_vae_ms = round((time.perf_counter() - started) * 1000.0, 1)
    finally:
        vaes["release"]()
    if decoded_audio is not None:
        # the pipeline's audio trim: the decoder's target span plus the tail the AAC end
        # needs (pipeline.py L1785-1787, L1804-1805), then sample-major for the exporter
        tail_samples = round(H3_AUDIO_TAIL_LATENTS * AUDIO_SAMPLE_RATE / AUDIO_LATENT_FPS)
        target_samples = round(frames / float(geometry["fps"]) * AUDIO_SAMPLE_RATE)
        decoded_audio = decoded_audio[..., :target_samples + tail_samples]
        audio_np = decoded_audio[:, :target_samples + tail_samples].transpose(0, 1).float().cpu().numpy()
    else:
        audio_np = None

    started = time.perf_counter()
    frames_list = engine_bridge._to_frame_list(decoded_video)
    # Z-444: the VAEs were released above while this frame still held them and both decoded tensors, so the manager's gc.collect() and
    # empty_cache() could not return their blocks (the worker held 3,512.9 MB flat for 120 s after the job, Temp/proof/z444_diag_read.md).
    # The decoded video is now frames_list and the audio is audio_np: drop the device references, then flush once more, gc before empty_cache.
    decoded_video = decoded_audio = vaes = None
    _flush_device_after_poststage()
    finalize_fn = finalize or exporter.finalize
    if image_family:
        info = finalize_fn(job_id, frames_list, 0.0, "png")
    else:
        codec = job.get("format") if job.get("format") in ("h264", "prores") else "h264"
        info = finalize_fn(job_id, frames_list, float(geometry["fps"]), codec,
                           audio=audio_np, sample_rate=AUDIO_SAMPLE_RATE)
    mux_ms = round((time.perf_counter() - started) * 1000.0, 1)

    out = {**result}
    # the Z-147 anchor comparison reads these AFTER the refs are popped (OpenCode,
    # 2026-10-29 10:55): the digests hash the staged F32 bytes exactly as the Z-143
    # dump hashes its tensors (sha256 over the raw contiguous little-endian data),
    # so a byte-identical native run lands on the pinned anchor digest and one
    # reader serves both shapes (latents.video.sha256)
    out["latents"] = {"video": _latent_digest_block(video, video_path)}
    if audio is not None:
        out["latents"]["audio"] = _latent_digest_block(audio, audio_path)
    out.pop("output_video_latent", None)
    out.pop("output_audio_latent", None)
    routes = dict(out.get("component_routes") or {})
    routes["video_vae"] = "python_compatibility"
    if audio is not None:
        routes["audio_vae"] = "python_compatibility"
    if image_family:
        out.update({"image_url": info["url"], "output_file": info["file"],
                    "file_size_bytes": info["bytes"], "frames": info["frames"],
                    "duration_s": 0.0, "codec": info.get("codec", "png"),
                    "vae_decode_ms": vae_decode_ms, "mux_ms": mux_ms,
                    "component_routes": routes,
                    "poststage": {"frames_decoded": info["frames"],
                                  "audio_samples": 0, "audio_sample_rate": None}})
        out.pop("video_url", None)
    else:
        out.update({"video_url": info["url"], "output_file": info["file"],
                    "file_size_bytes": info["bytes"], "frames": info["frames"],
                    "duration_s": info["duration_s"], "codec": info.get("codec", codec),
                    "vae_decode_ms": vae_decode_ms, "audio_vae_ms": audio_vae_ms,
                    "mux_ms": mux_ms, "component_routes": routes,
                    "poststage": {"frames_decoded": info["frames"],
                                  "audio_samples": int(audio_np.shape[0]),
                                  "audio_sample_rate": AUDIO_SAMPLE_RATE}})
    root = staging_root if staging_root is not None else config.WORKSPACE_ROOT
    directory = staging.stage_dir(root, job_id)
    if Path(str(video_path)).resolve().parent == directory.resolve():
        # Default: clean the job staging once the artifact exists (the Z-142 row's
        # acceptance). ZETHUS_KEEP_H3_STAGING is a diagnostic override, not a setting:
        # it retains the core's staged output latents so an offline comparison
        # (native/tools/h3_latent_compare.py vs the Z-143 dump, proposed 2026-10-29
        # 12:10) can measure the cosine after the run. The retention is named in the
        # receipt and the paths stay on latents.video.source / latents.audio.source.
        if staging.keep_requested():
            out["staging_retained"] = {"reason": "ZETHUS_KEEP_H3_STAGING",
                                       "dir": str(directory)}
        else:
            shutil.rmtree(directory, ignore_errors=True)
            out["staging_cleaned"] = True
    return out

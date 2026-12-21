"""The MiniMax H3 handoff to the native core (Z-141 / Z-142 / Z-128): this side stages a job's inputs, and the core runs every model stage.

The route rows of the Linux cells still say ``hybrid`` (``native_routes.json``, Z-129), a label from before the core carried the stages. Two
moments, in order:

  pre-stage   ``h3_prestage`` - the prompt as its token ids, the job's pictures as raw pixels and the deterministic CPU noise tape of a job with no
              picture, staged under ``Temp/ipc_staging/<job_id>/`` with a manifest, then the VRAM flush before the core takes the job. No model is
              loaded: the core runs the Qwen3-VL encoder (IPC 1.4), the picture stage (IPC 1.6) and the two VAEs (IPC 1.5), and a stage the connected
              core does not take ends the job by name.
  post-stage  ``h3_poststage_core`` - read the clip the core decoded (raw frames and a waveform) and mux a ``+faststart`` MP4 via ``exporter.py``.

The Python worker's Qwen3-VL encode, its conditioning latents, the token tags and hidden states it staged, the text cache and its two VAEs are
gone: nothing here encodes or decodes with a model.

Every geometry and noise formula here mirrors the reference engine (``models/minimax_h3/pipeline.py`` L1166-L1186 and L71-75) so the native core
matches PyTorch tensor-for-tensor on the staged tape; the probe cross-checks the formulas against the vendored engine's own functions.

Torch-free at module scope: the gateway may import this module for its constants; torch loads only inside :func:`draw_initial_noise`, the CPU
noise draw.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import time

H3_FAMILY = "h3_fl2va"
# the families whose pre-stage this module stages: FL2VA, the 10Eros NVFP4 export of it, the FastH3 Omni student and the W4A8 exports of FL2VA, FastH3 and Ref2VA
# (engine_bridge.H3_HYBRID_STAGE_FAMILIES says the same: this module is imported by engine_bridge, so it cannot read it at import time)
H3_HYBRID_FAMILIES = (H3_FAMILY, "h3_eros", "h3_fasth3_omni", "h3_fl2va_w4a8", "h3_fasth3_omni_w4a8", "h3_ref2va_w4a8")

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

    Only a job with no picture takes this tape (``condition_shapes`` empty): the core consumes the staged values, never its own RNG, and a job
    with a picture has its tape drawn by the core's picture stage (IPC 1.6). Torch loads lazily; a CPU generator needs no GPU."""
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


def picture_pixels(image_b64, image_path, *, width: int, height: int, resample=None):
    """A conditioning picture as the engine hands it to the video VAE's encoder and to the prompt encoder, with no torch: loaded upright and as RGB
    (:func:`engine_bridge._load_image_bytes`, the EXIF turn included) and resized to the job's size with PIL's ``resize((width, height))`` (the engine's
    the Python engine's ``_image_tensor`` did the same call before it made the tensor). Returns the raw 8-bit RGB bytes, rows from the top, ``height * width * 3`` of them,
    or None when the job has no such picture. The core (IPC 1.6) reads exactly these bytes."""
    from . import engine_bridge
    from PIL import Image

    image = engine_bridge._load_image_bytes(image_b64, image_path)
    if image is None:
        return None
    return image.resize((int(width), int(height)), resample or Image.Resampling.BICUBIC).tobytes()


# --- the pre-stage -------------------------------------------------------------------------
def _job_family(job: dict) -> str:
    """The family a job runs as: its own resolved family when it is an H3 one, else FL2VA."""
    from . import engine_bridge

    family = engine_bridge.resolve_family(job.get("model_id") or "") or H3_FAMILY
    return family if family in H3_HYBRID_FAMILIES else H3_FAMILY


def h3_prestage(job: dict, *, emit, draw=None, flush=None, staging_root=None, encoder_file=None,
                core_capabilities: dict | None = None) -> dict:
    """The H3 pre-stage: this side stages a job's inputs, and the core runs every model stage.

    1. the prompt as its token ids (:mod:`app.engine.qwen_tokens`, no torch): the core runs the Qwen3-VL encoder itself
       (IPC 1.4, ``text.qwen3vl``) - a prompt with no picture as it is, one with pictures with one placeholder per
       picture, which the core repeats for the rows its picture takes;
    2. the pictures as the engine shows and encodes them (upright, RGB, resized), as raw 8-bit pixels - the job's first
       and last picture at the job's size, each reference on a canvas of its own (IPC 1.6 and 1.9, ``pictures.h3``). The
       core draws a pictured job's tape, encodes the pictures into the keyframe latents and shows them to its own encoder;
    3. the deterministic noise tape of a job with no picture, drawn on the CPU with the job's seed exactly as the reference
       pipeline draws it - unless the core draws it (IPC 1.8, ``tape.h3``), and then the two files are not staged;
    4. a manifest of the above under ``Temp/ipc_staging/<job>/``, and the VRAM flush before the handoff.

    The job asks the core to decode the clip (``decode_outputs``, IPC 1.5, ``decode.h3``): this side keeps no component,
    and the post-stage is :func:`h3_poststage_core`, which muxes the two files the core writes.

    Nothing here loads a model. A stage the connected core does not take ends the job by name
    (:func:`engine_bridge.admit_core_stage`): nothing on this side encodes text, makes a job's pictures or decodes a clip.
    So does a picture job whose size is not a multiple of 16, and a prompt that does not fit the core's window once its
    pictures are shown (``qwen_tokens.MAX_TOKENS``). A camera move is folded into the prompt the ids are made from
    (:func:`engine_bridge.fold_camera_move`): the core takes no move but the still camera, and reads it out of the prompt.

    ``draw``, ``flush`` and ``encoder_file`` are injectable so the CPU probe runs the whole flow with no torch model and no
    checkpoint. A benchmark/strict job is refused here, not silently hybridised."""
    from pathlib import Path

    import numpy as np

    from .. import config
    from . import engine_bridge, qwen_tokens
    from .ipc import staging

    job_id = job.get("job_id") or "unnamed"
    if job.get("benchmark") or job.get("strict_backend"):
        raise engine_bridge.HybridStagingRefused(
            "a benchmark/strict run refuses the hybrid route: its text stage would run on a "
            "different backend than the part being measured")
    root = staging_root if staging_root is not None else config.WORKSPACE_ROOT
    note = None if emit is None else (lambda message: emit({"event": "model_load",
                                                            "job_id": job_id, "phase": message}))
    # a camera move is conditioning the encoder reads out of the prompt (M1-060), and every core validator refuses a move but static: its words go into the
    # prompt the ids are made from - as the worker's encoder had them - and the core is not told of it. fold_camera_move is the one place that does it (the
    # dispatch calls it for a route that declares the move); the folded job's cleared field and its record ride the staged dict, so the spec and the receipt
    # read the same fold
    job = engine_bridge.fold_camera_move(job)
    # the job's own family (any of H3_HYBRID_FAMILIES): it decides the attention default and the manifest's family field;
    # the fl2va spec's file names serve a family that has no spec of its own
    family = _job_family(job)
    spec = engine_bridge.FAMILY_SPECS.get(family) or engine_bridge.FAMILY_SPECS[H3_FAMILY]
    width, height = resolution_of(job, spec)
    fps = float(spec.get("fps") or 24.0)
    geometry = latent_geometry(job.get("frames"), height, width, fps)
    seed = int(job.get("seed") if job.get("seed") is not None else 0)
    clock = engine_bridge._PrestageClock()

    has_picture = any(job.get(key) is not None for key in ("image_b64", "image_path", "image_end_b64", "image_end_path"))
    refs = list((job.get("image_refs") or [])[:9])                # FastH3 Omni's ordered references
    pictured = has_picture or bool(refs)
    # the job's pictures as the core's picture stage takes them (IPC 1.6, 1.9): the first and the last at the job's size, then
    # each reference on a canvas of its own - the engine's own: a 32-snapped canvas whose area is image_refs_relative_size
    # percent of the target's (Z-831, the reference's _prepare_image_reference)
    pictures: list[tuple] = [(anchor, b64_key, path_key) for anchor, b64_key, path_key in
                             (("first", "image_b64", "image_path"), ("end", "image_end_b64", "image_end_path"))
                             if job.get(b64_key) is not None or job.get(path_key) is not None]
    if refs:
        budget = width * height * float(job.get("image_refs_relative_size") or 100.0) / 100.0
        for index, ref in enumerate(refs):
            data = ref if isinstance(ref, str) else ((ref.get("image") or ref.get("url") or "") if hasattr(ref, "get") else "")
            src_b64 = data if data.startswith("data:") else None
            unreadable = f"{family}: reference picture {index + 1} could not be read; the core's picture stage takes the references of a job in the " \
                         "order they were given, or none"
            try:
                image = engine_bridge._load_image_bytes(src_b64, None if src_b64 else data)
            except (OSError, ValueError) as exc:                  # a path that cannot be opened, bytes that are not a picture
                raise engine_bridge.HybridStagingRefused(unreadable) from exc
            if image is None:
                raise engine_bridge.HybridStagingRefused(unreadable)
            ratio = image.width / image.height
            short_edge = math.sqrt(budget / max(ratio, 1.0 / ratio))
            # _resolve_canvas answers (height, width), as _prepare_image_reference reads it: a landscape reference keeps a landscape canvas
            rh, rw = _resolve_canvas(image.width, image.height, short_edge)
            pictures.append((f"ref{index}", src_b64 or data, None if src_b64 else data, rw, rh))
    if pictured and (width % 16 or height % 16):
        raise engine_bridge.HybridStagingRefused(
            f"{family}: the core's picture stage takes a size that is a multiple of 16 ({width}x{height} is not), and nothing "
            "on this side makes a job's pictures")
    # every model stage is the core's: one it does not take ends the job here, by name, before anything is read or staged
    engine_bridge.admit_core_stage(family, "pictures" if pictured else "text", job, core_capabilities)
    engine_bridge.admit_core_stage(family, "decode", job, core_capabilities)

    # the prompt as its token ids, with one placeholder per picture for the core's picture stage to repeat
    with clock.span("tokenize"):
        if encoder_file is None:
            named = (spec.get("files") or {}).get("text_encoder")
            if not named:
                raise engine_bridge.HybridStagingRefused(
                    f"no text encoder is known for the model {job.get('model_id')!r}: the core's own text stage has nothing to tokenise for")
            encoder_file = engine_bridge._ck(named)
        prompt = job.get("prompt") or ""
        if pictured:
            ids = qwen_tokens.prompt_token_ids_with_pictures(encoder_file, prompt, len(pictures))
            # each placeholder expands to its own picture's rows, not the job's for all of them
            tokens = len(ids) - len(pictures) + sum(qwen_tokens.picture_rows(item[4], item[3]) if len(item) == 5
                                                    else qwen_tokens.picture_rows(height, width) for item in pictures)
        else:
            ids = qwen_tokens.prompt_token_ids(encoder_file, prompt)
            tokens = len(ids)
        if tokens > qwen_tokens.MAX_TOKENS:
            raise engine_bridge.HybridStagingRefused(
                f"{family}: the prompt{' with its pictures' if pictured else ''} is {tokens} tokens, more than the core's window "
                f"({qwen_tokens.MAX_TOKENS}); nothing on this side {'makes this job' + chr(39) + 's pictures' if pictured else 'encodes text'}")

    # the noise tape of a job with no picture: the reference's own draw, on the CPU, from the job's seed - unless the core
    # draws it (IPC 1.8, tape.h3). The core's picture stage draws a pictured job's tape itself.
    directory = staging.stage_dir(root, job_id)
    core_tape = not pictured and engine_bridge.core_h3_tape_wanted(family, job, core_capabilities)
    noises = None
    if not pictured and not core_tape:
        with clock.span("noise_draw"):
            noises = (draw or draw_initial_noise)(seed, geometry, [])
        expected_video = (1, 24, geometry["latent_t"], geometry["latent_h"], geometry["latent_w"])
        if tuple(noises["video_noise"].shape) != expected_video:
            raise RuntimeError(f"{H3_FAMILY}: the drawn video noise has shape "
                               f"{noises['video_noise'].shape}, the geometry says {expected_video}")
    if core_tape and note is not None:
        note("the core draws this job's noise tape (tape.h3)")

    # what the job (or the family default) asks for, recorded for the receipt...
    attention_requested = str(job.get("attention") or config.attention_for(family))
    # ...and what goes on the wire (see wire_attention_mode for both rules)
    attention_mode = wire_attention_mode(family, attention_requested)

    stage_started = time.perf_counter()
    staged: dict = {"staging": {"dir": str(directory),
                                "prompt": prompt, "family": family, "seed": seed, "geometry": geometry,
                                "attention_mode": attention_mode, "attention_requested": attention_requested,
                                "text_stage": "core_qwen3vl", "tokens": tokens,
                                "token_ids_sha256": engine_bridge.text_token_ids_digest(ids),
                                "encoder_checkpoint": os.path.basename(str(encoder_file)),
                                "decode_stage": "core"}}
    if core_tape:
        staged["staging"]["noise_tape"] = "core"          # the two noise files are not staged: the core draws the tape (the receipt names it)
    # top-level: the dispatch merges staged into the job, and the spec builder reads
    # attention_mode from there; the manifest copies ride for the receipt
    staged["attention_mode"] = attention_mode
    staged["attention_requested"] = attention_requested
    staged["text_token_ids"] = ids
    directory.mkdir(parents=True, exist_ok=True)
    if pictured:
        # IPC 1.6, 1.9: the pictures as the engine shows and encodes them (upright, RGB, resized), as raw 8-bit pixels in the job's directory; the
        # core draws the tape, encodes the pictures and shows them to its encoder, and writes the job's decoded clip beside these files
        import hashlib
        from PIL import Image

        staged["staging"]["picture_stage"] = "core"
        staged["staging"]["pictures"] = []
        ref_paths = []
        with clock.span("pictures"):
            for item in pictures:
                anchor, b64_key, path_key = item[0], item[1], item[2]
                is_ref = len(item) == 5
                pw, ph = (item[3], item[4]) if is_ref else (width, height)
                src_b64 = b64_key if isinstance(b64_key, str) and b64_key.startswith("data:") else job.get(b64_key)
                src_path = path_key if is_ref else job.get(path_key)
                pixels = picture_pixels(src_b64, src_path, width=pw, height=ph,
                                        resample=Image.Resampling.LANCZOS if is_ref else None)
                if pixels is None:
                    raise engine_bridge.HybridStagingRefused(f"{family}: the {anchor} picture could not be read")
                # a reference's file is named as the core reads it (native/core/src/ipc_engine.cpp, read_raw_reference_name):
                # reference_<index>_<width>x<height>.rgb
                name = f"reference_{anchor[3:]}_{pw}x{ph}.rgb" if is_ref else ("first_picture.rgb" if anchor == "first" else "last_picture.rgb")
                (directory / name).write_bytes(pixels)
                if is_ref:
                    ref_paths.append(str(directory / name))
                else:
                    staged["first_picture_rgb_path" if anchor == "first" else "last_picture_rgb_path"] = str(directory / name)
                staged["staging"]["pictures"].append({"anchor": anchor, "file": name, "width": pw, "height": ph,
                                                      "bytes": len(pixels), "sha256": hashlib.sha256(pixels).hexdigest()})
        if ref_paths:
            # the client sends these paths in GenerateSpec.image_refs; the core reads raw RGB
            staged["image_ref_latent_paths"] = ref_paths
    for key, name in (("initial_video_noise_path", "video_noise"), ("initial_audio_noise_path", "audio_noise")) if noises is not None else ():
        write = staging.write_safetensors(directory / f"{name}.safetensors",
                                          {name: np.ascontiguousarray(noises[name], dtype="<f4")})
        staged[key] = write["path"]
        staged["staging"][name] = {"shape": list(noises[name].shape), "sha256": write["sha256"], "bytes": write["bytes"]}
    (directory / "manifest.json").write_text(json.dumps(
        {"job_id": job_id, **staged["staging"]}, indent=2), encoding="utf-8")
    clock.measured("stage_write", (time.perf_counter() - stage_started) * 1000.0)
    # nothing of this job runs on this side: the core encodes the text, makes the pictures and decodes the clip (decode_outputs, IPC 1.5), and the
    # post-stage only muxes (h3_poststage_core)
    staged["hybrid_components"] = []
    staged["decode_outputs"] = True
    staged["geometry"] = geometry
    if "_camera_record" in job:                                  # a move was folded: the words are in the ids, so the spec carries no move for the core to refuse
        staged["camera_motion"] = job["camera_motion"]
        staged["_camera_record"] = job["_camera_record"]
    # stage first, then free: the core is handed the job only after the VRAM is back. An injected flush (the probes) keeps its own signature
    with clock.span("flush"):
        staged["flush"] = flush(note) if flush is not None else engine_bridge._flush_worker_vram(note, policy="full")
    # Z-112 item 4 (Cursor 19:38): the prestage's wall is named per phase, not lost between route_selected and the core handoff; the dispatch adds core_connect_ms
    staged["prestage_breakdown"] = clock.breakdown()
    if note is not None:
        phases = staged["prestage_breakdown"]["phases_ms"]
        note("prestage breakdown: " + ", ".join(f"{name} {value:g} ms" for name, value in phases.items())
             + f" (total {staged['prestage_breakdown']['total_ms']:g} ms)")
    return staged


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


def _clean_job_staging(out: dict, job_id: str, video_path, staging_root) -> None:
    """Default: clean the job staging once the artifact exists (the Z-142 row's
    acceptance). ZETHUS_KEEP_H3_STAGING is a diagnostic override, not a setting:
    it retains the core's staged output latents so an offline comparison
    (native/tools/h3_latent_compare.py vs the Z-143 dump, proposed 2026-10-29
    12:10) can measure the cosine after the run. The retention is named in the
    receipt and the paths stay on latents.video.source / latents.audio.source."""
    from pathlib import Path

    from .. import config
    from .ipc import staging

    root = staging_root if staging_root is not None else config.WORKSPACE_ROOT
    directory = staging.stage_dir(root, job_id)
    if Path(str(video_path)).resolve().parent == directory.resolve():
        if staging.keep_requested():
            out["staging_retained"] = {"reason": "ZETHUS_KEEP_H3_STAGING",
                                       "dir": str(directory)}
        else:
            shutil.rmtree(directory, ignore_errors=True)
            out["staging_cleaned"] = True


def h3_poststage_core(job: dict, result: dict, *, emit=None, finalize=None, staging_root=None) -> dict:
    """The H3 post-stage of a job whose clip the core decoded itself (IPC 1.5, ``decode.h3``): read the
    two files the core wrote and mux the clip. Nothing is decoded here and no torch model is loaded.

    The receipt names ``output_video_frames`` (raw RGB24, ``frames`` x ``height`` x ``width`` x 3 bytes) and
    ``output_audio_wave`` (float32 little endian, interleaved stereo, ``samples`` per channel at ``sample_rate``);
    each is checked against the file on disk and against the geometry the job staged, so a short or foreign
    file fails the job here instead of reaching the mux. The two latents stay in the staging directory for the
    receipt's digests. ``finalize`` is injectable for the probe."""
    from pathlib import Path

    import numpy as np

    from . import engine_bridge, exporter

    job_id = job.get("job_id") or result.get("job_id") or "unnamed"
    frames_ref = result.get("output_video_frames") or {}
    wave_ref = result.get("output_audio_wave") or {}
    video_ref = result.get("output_video_latent") or {}
    audio_ref = result.get("output_audio_latent") or {}
    if not (frames_ref.get("path") and wave_ref.get("path")):
        raise RuntimeError(f"{H3_FAMILY}: the job asked the core to decode the clip but the core returned "
                           f"output_video_frames={frames_ref} output_audio_wave={wave_ref}")
    spec = engine_bridge.FAMILY_SPECS[H3_FAMILY]
    geometry = _geometry_of(job, result, spec)
    frames = int(geometry["frames"])
    fps = float(geometry["fps"])
    count, height, width = (int(frames_ref.get(key) or 0) for key in ("frames", "height", "width"))
    # The core cuts the clip at the frame count the job asked for; the staged tape is cut on the 5 + 17k ladder (``geometry["frames"]``,
    # the count the worker's own decode writes). A count off the ladder (65 asks for 73 tape frames) is a clip of exactly what was
    # asked for, so the file is judged against the asked count when it lies within the ladder step, and against the ladder otherwise.
    asked = int(job.get("frames") or 0)
    expected = asked if 0 < asked <= frames else frames
    if count != expected or height <= 0 or width <= 0:
        raise RuntimeError(f"{H3_FAMILY}: the core decoded {count} frames of {width}x{height}; the job asked for {expected}")
    frames_path = Path(str(frames_ref["path"]))
    try:
        size = frames_path.stat().st_size
    except OSError:
        size = -1
    if size != count * height * width * 3:
        raise RuntimeError(f"{H3_FAMILY}: the core's frame file is {size} bytes; {count} frames of {width}x{height} are "
                           f"{count * height * width * 3}")
    samples = int(wave_ref.get("samples") or 0)
    rate = int(wave_ref.get("sample_rate") or 0)
    wave_path = Path(str(wave_ref["path"]))
    try:
        wave_size = wave_path.stat().st_size
    except OSError:
        wave_size = -1
    if samples <= 0 or rate != AUDIO_SAMPLE_RATE or int(wave_ref.get("channels") or 0) != 2 or wave_size != samples * 2 * 4:
        raise RuntimeError(f"{H3_FAMILY}: the core's waveform file is {wave_size} bytes for {samples} samples of "
                           f"{wave_ref.get('channels')} channels at {rate} Hz; expected {samples * 8} bytes of stereo at {AUDIO_SAMPLE_RATE}")
    started = time.perf_counter()
    array = np.fromfile(frames_path, dtype=np.uint8).reshape(count, height, width, 3)
    frames_list = [array[index] for index in range(count)]
    audio_np = np.fromfile(wave_path, dtype="<f4").reshape(samples, 2)
    read_ms = round((time.perf_counter() - started) * 1000.0, 1)

    started = time.perf_counter()
    codec = job.get("format") if job.get("format") in ("h264", "prores") else "h264"
    info = (finalize or exporter.finalize)(job_id, frames_list, fps, codec, audio=audio_np, sample_rate=AUDIO_SAMPLE_RATE)
    mux_ms = round((time.perf_counter() - started) * 1000.0, 1)

    out = {**result}
    video_path, audio_path = video_ref.get("path"), audio_ref.get("path")
    if video_path and audio_path:
        out["latents"] = {"video": _latent_digest_block(_read_latent(video_path, ("video_latent", "latent", "video")), video_path),
                          "audio": _latent_digest_block(_read_latent(audio_path, ("audio_latent", "latent", "audio")), audio_path)}
    for key in ("output_video_latent", "output_audio_latent", "output_video_frames", "output_audio_wave"):
        out.pop(key, None)
    decode = result.get("core_decode") or {}
    routes = dict(out.get("component_routes") or {})
    routes["video_vae"] = "native"
    routes["audio_vae"] = "native"
    out.update({"video_url": info["url"], "output_file": info["file"],
                "file_size_bytes": info["bytes"], "frames": info["frames"],
                "duration_s": info["duration_s"], "codec": info.get("codec", codec),
                "vae_decode_ms": decode.get("video_decode_ms"), "audio_vae_ms": decode.get("audio_decode_ms"),
                "mux_ms": mux_ms, "component_routes": routes,
                "poststage": {"source": "core", "frames_decoded": info["frames"], "audio_samples": samples,
                              "audio_sample_rate": rate, "read_ms": read_ms}})
    if emit is not None:
        emit({"event": "model_load", "job_id": job_id,
              "phase": f"{H3_FAMILY}: the core decoded the clip; muxed in {mux_ms / 1000.0:.1f} s"})
    _clean_job_staging(out, job_id, video_path or frames_path, staging_root)
    return out

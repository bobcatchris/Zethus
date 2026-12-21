"""A job's pictures as the core's picture stage takes them (IPC 1.7, capability ``ltx.picture_encode``): prepared pixels, torch-free.

The worker route conditions an LTX clip on a picture by encoding it with the video VAE encoder at each of the two stages' sizes. Of that, the model work (the encode) is
the core's own now (``ltx25_picture_stage.hpp``); what stays here is the image work that comes before the encoder, which is plain picture handling, not a model:

  1. the picture upright by its orientation tag and in RGB (``engine_bridge._decode_start_picture``);
  2. resized to the clip's served size with the library's default filter (``served_picture``: the Python engine's ``_image_tensor`` arithmetic) and scaled to [-1, 1] as float32;
  3. for each stage, the engine's ``load_image_conditioning``: back to the 0..255 scale (``_scale_to_255``: the picture's values are inside [-1, 1], so this branch is
     always the one taken), resized and centre-cropped to the stage's size (``resize_and_center_crop``) and normalised again (``normalize_latent``: ``v / 127.5 - 1``).

The picture is already at the served size when step 3 runs, so the crop never crops: stage 2 (the full size) is the picture as it is, and stage 1 (half the size) is its
half-size resize. The two pictures of a clip do not share that resize, because the engine does not ask for the same one: a start picture names ``"lanczos"`` (the values are
cut to 8 bits, Pillow's Lanczos filter resizes them, and what comes back is whole 8-bit values again), and an end picture, a guide's three-tuple, names none (torch's bilinear
interpolation, which at exactly half the size is the mean of each 2 x 2 block, in float32 and in that order).

What is written is what the encoder takes (channels last, RGB, rows top to bottom), as float32 [1, h, w, 3] under the names ``stage_1`` and ``stage_2``; the core rounds the
values to its activation type as the engine's bfloat16 tensor holds them. Nothing here loads a model, touches a card or starts a process: a picture costs the decode and two
resizes (tens of milliseconds), and there is nothing worth caching.

Parity. ``tools/ops/probe_core_pictures.py`` runs the engine's own functions beside this module: the start picture's stages are equal element for element; the end picture's
half-size stage is the same arithmetic as torch's, which depends on the build and its thread count in the last bit or two of the float32 (at most two ulp, and after the
bfloat16 rounding the encoder applies a handful of values in a hundred thousand are one bfloat16 step apart). On a card the engine's divide by 127.5 is a multiply by the
reciprocal, which moves exactly one of the 256 pixel values one bfloat16 step; the probe counts it rather than hiding it. None of this is decided by the picture: the checkpoint's
own padding in the core's encoder moves the latents far more than that (``docs/AMD_LINUX_CELL.md`` section 2.8).

Torch-free: numpy and Pillow only, and only inside the functions that need them.
"""
from __future__ import annotations

import io
import time
from pathlib import Path

RECIPE_VERSION = 1                                  # the preparation above; a change to any step is a new version
FIRST_FRAME_PIXELS_FILE = "first_frame_pixels.safetensors"
END_FRAME_PIXELS_FILE = "end_frame_pixels.safetensors"
STAGES = ("stage_1", "stage_2")
SIZE_MULTIPLE = 64                                  # the served size the core renders: a multiple of 64 on both sides (the half-size stage is then a multiple of 32)


def stage_sizes(width: int, height: int) -> dict:
    """Each stage's pixel size as ``[width, height]``: stage 1 is half the served size, stage 2 the whole of it."""
    return {"stage_1": [width // 2, height // 2], "stage_2": [width, height]}


def decode_picture(data: bytes):
    """The picture as the worker's route hands it to the pipeline: upright by its orientation tag, RGB (alpha, palette and grey pictures included)."""
    from PIL import Image, ImageOps                                  # noqa: PLC0415
    image = ImageOps.exif_transpose(Image.open(io.BytesIO(data)))
    return image.convert("RGB")


def served_picture(picture, width: int, height: int):
    """The picture at the served size on the 0..255 scale, float32 [height, width, 3]: the Python engine's ``_image_tensor`` arithmetic, kept here (resize with the library's
    default filter, ``v / 127.5 - 1``) followed
    by the first half of ``load_image_conditioning`` (``_scale_to_255``). The values are the 8-bit ones to within a few millionths, which is why the stage that is not resized
    holds the picture's own values and the stage that is resized cuts them to 8 bits first."""
    import numpy as np                                               # noqa: PLC0415
    f32 = np.float32
    rgb = np.asarray(picture.resize((width, height)))
    x = rgb.astype(f32) / f32(127.5) - f32(1.0)
    return (x + f32(1.0)) * f32(127.5)


def normalised(values):
    """``normalize_latent``: float32 values on the 0..255 scale to [-1, 1] (``v / 127.5 - 1``), float32. Not yet rounded to the activation type: the core does that."""
    import numpy as np                                               # noqa: PLC0415
    f32 = np.float32
    return values.astype(f32, copy=False) / f32(127.5) - f32(1.0)


def lanczos_half(values):
    """The start picture's half-size stage: the engine's ``_resize_and_center_crop_lanczos`` at exactly half the size. The values are cut to 8 bits (``np.clip(0, 255)`` then
    ``astype(uint8)``, which truncates), resized by Pillow's Lanczos filter, and come back as whole numbers in float32."""
    import numpy as np                                               # noqa: PLC0415
    from PIL import Image                                            # noqa: PLC0415
    height, width = values.shape[0], values.shape[1]
    lanczos = getattr(Image, "Resampling", Image).LANCZOS
    cut = np.clip(values, 0, 255).astype(np.uint8)
    half = Image.fromarray(cut).resize((width // 2, height // 2), resample=lanczos)
    return np.array(half).astype(np.float32)


def bilinear_half(values):
    """The end picture's half-size stage: torch's ``interpolate(mode="bilinear", align_corners=False)`` at exactly half the size, which weighs the two source pixels of
    each axis by one half. Float32 throughout, the pair along a row first and then the pair down a column (the order torch's kernels take; scaling by a half is exact, so
    this is a sum of two sums, each rounded once)."""
    import numpy as np                                               # noqa: PLC0415
    f32 = np.float32
    half = f32(0.5)
    across = half * values[:, 0::2] + half * values[:, 1::2]
    return half * across[0::2] + half * across[1::2]


def prepare_picture_pixels(data: bytes, width: int, height: int, *, last: bool = False) -> dict:
    """One picture's two stages, ready for the file: ``{"stage_1": float32 [1, h/2, w/2, 3], "stage_2": float32 [1, h, w, 3], "picture_size": [w, h],
    "prepare_ms": {...}}``. ``last`` is the end picture, whose half-size resize is the engine's guide resize and not the start picture's Lanczos.

    ``width`` x ``height`` is the served size, a multiple of 64 on both sides (the size the core renders; ValueError otherwise). The picture's own size is anything Pillow opens."""
    import numpy as np                                               # noqa: PLC0415
    if width <= 0 or height <= 0 or width % SIZE_MULTIPLE or height % SIZE_MULTIPLE:
        raise ValueError(f"the picture stage takes the served size, a multiple of {SIZE_MULTIPLE} on both sides; got {width}x{height}")
    clock: dict[str, float] = {}
    began = time.perf_counter()
    picture = decode_picture(data)
    clock["decode"] = time.perf_counter() - began
    began = time.perf_counter()
    served = served_picture(picture, width, height)
    clock["served"] = time.perf_counter() - began
    began = time.perf_counter()
    half = bilinear_half(served) if last else lanczos_half(served)
    clock["stage_1"] = time.perf_counter() - began
    began = time.perf_counter()
    stage_2 = normalised(served)
    stage_1 = normalised(half)
    clock["normalise"] = time.perf_counter() - began
    return {"stage_1": np.ascontiguousarray(stage_1[None], dtype=np.float32), "stage_2": np.ascontiguousarray(stage_2[None], dtype=np.float32),
            "picture_size": [picture.size[0], picture.size[1]],
            "prepare_ms": {name: round(seconds * 1000.0, 1) for name, seconds in clock.items()}}


def write_picture_pixels(path: str | Path, pixels: dict) -> dict:
    """Stage one picture's pixels as the core reads them: one safetensors file, float32, ``stage_1`` and ``stage_2`` (see :func:`prepare_picture_pixels`). Returns the header
    the file wrote (``staging.write_safetensors``'s: path, header, bytes, sha256)."""
    from .ipc import staging                                         # noqa: PLC0415
    return staging.write_safetensors(path, {name: pixels[name] for name in STAGES})

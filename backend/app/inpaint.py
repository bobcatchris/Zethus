"""Masked repaint of a picture (inpaint): reading what travels with the request, sizing the job to the
picture, and putting the repainted area back.

The studio's mask editor sends two pictures with a job: the picture to repaint (``base_image_url``) and an
opaque grey mask over it (``mask_png``: white = repaint, black = keep, grey where the brush was soft). A
still-image pipeline that can repaint takes both at its own working size. Everything around that lives here,
so one module serves both ends: the gateway refuses a request that cannot run before a worker or a job exists
(``check``), and the engine runs one that can (``plan``, then ``paste_back``).

* The job is sized to the picture: its proportions, on the pipeline's size grid, at most
  ``config.INPAINT_MAX_PIXELS`` (``work_size``). The request's own ``resolution`` plays no part.
* The pipeline decides what to repaint per 16 x 16 pixel latent cell. The cells are chosen so that every pixel
  the mask touches is repainted (``repaint_cells``), and the same cells are painted red in the picture the
  model is shown: that red is how the model is told which part to replace.
* The result goes back at the picture's own size through the soft mask (``paste_back``), so the pixels outside
  the mask are the picture's own bytes, and the brush's soft edge becomes the blend.

Torch-free on purpose (Pillow and numpy only, imported when used): the gateway imports this module.
"""
from __future__ import annotations

import base64
import io
import math
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlparse

from . import config

CELL = 16                  # the pipelines' latent grid: one cell covers 16 x 16 pixels
TOUCHED_LEVEL = 24         # mask level (of 255) from which a pixel counts as painted
GUIDE_FILL = (255, 0, 0)   # colour of the area to replace in the picture the model is shown
ASPECT_TOLERANCE = 0.02    # how far the mask's proportions may differ from the picture's
CELL_SAMPLES = 4           # samples per cell side when deciding whether the mask touches a cell


class InpaintError(ValueError):
    """A request that cannot be repainted. The message is written for the person who sent it."""


def _outputs_file(path: str, what: str) -> Path:
    """The picture an /outputs/... URL names, never one outside the outputs folder."""
    root = config.OUTPUTS_ROOT.resolve()
    target = (root / unquote(path)[len("/outputs/"):]).resolve()
    try:
        target.relative_to(root)
    except ValueError:
        raise InpaintError(f"{what}: that path leaves the outputs folder") from None
    if not target.is_file() or target.suffix.lower() not in config.PICTURE_SUFFIXES:
        raise InpaintError(f"{what}: there is no such picture among the outputs")
    return target


def _open(ref: str, what: str):
    """Pillow image of a data URL, or of a picture this studio rendered (its /outputs/... URL, with or
    without the host in front). Nothing is ever fetched from the network."""
    from PIL import Image, ImageOps
    ref = (ref or "").strip()
    try:
        if ref.startswith("data:"):
            head, _, payload = ref.partition(",")
            if ";base64" not in head:
                raise InpaintError(f"{what}: a data URL has to be base64")
            source = io.BytesIO(base64.b64decode(payload))
        else:
            path = urlparse(ref).path if ref.lower().startswith(("http://", "https://")) else ref
            if not path.startswith("/outputs/"):
                raise InpaintError(f"{what}: send a data URL, or the /outputs/... URL of a picture this studio rendered")
            source = _outputs_file(path, what)
        image = Image.open(source)
        if image.width * image.height > config.INPAINT_MAX_BASE_PIXELS:
            raise InpaintError(f"{what}: the picture is larger than {config.INPAINT_MAX_BASE_PIXELS // 1_000_000} megapixels")
        image.load()
        return ImageOps.exif_transpose(image)         # upright, as the browser showed it when the mask was painted
    except InpaintError:
        raise
    except Exception as exc:                        # an undecodable or truncated picture, bad base64, a bomb guard
        raise InpaintError(f"{what}: the picture could not be read ({type(exc).__name__})") from None


def _read_pair(base_ref: str, mask_ref: str):
    """(base picture RGB, mask L) with the pair checked: it must match, and the mask must paint something."""
    import numpy as np
    base = _open(base_ref, "base picture").convert("RGB")
    mask = _open(mask_ref, "mask").convert("L")
    base_ratio, mask_ratio = base.width / base.height, mask.width / mask.height
    if abs(mask_ratio - base_ratio) > ASPECT_TOLERANCE * base_ratio:
        raise InpaintError(f"the mask ({mask.width}x{mask.height}) does not have the proportions of the picture "
                           f"({base.width}x{base.height})")
    if int(np.asarray(mask).max()) <= TOUCHED_LEVEL:
        raise InpaintError("the mask is empty: paint the area to repaint")
    return base, mask


def output_size(width: int, height: int) -> tuple[int, int]:
    """Size of the result: the picture's own, brought down to ``config.INPAINT_MAX_OUTPUT_EDGE`` when longer."""
    scale = min(1.0, config.INPAINT_MAX_OUTPUT_EDGE / max(width, height))
    return max(1, round(width * scale)), max(1, round(height * scale))


def work_size(width: int, height: int, multiple: int) -> tuple[int, int]:
    """Size the pipeline renders at: about the picture's own size on a grid of ``multiple`` pixels, no more
    than ``config.INPAINT_MAX_PIXELS`` pixels, no side under ``config.INPAINT_MIN_SIDE``, and the picture's
    proportions as closely as the grid allows.

    The grid cannot hold most proportions exactly (720 is not a multiple of 32), and the repainted area is
    stretched back to the picture's size afterwards, so of the grid sizes around the picture's own the one with
    the least stretch wins; among equals, the one nearest the picture's own area."""
    budget, floor = config.INPAINT_MAX_PIXELS, config.INPAINT_MIN_SIDE
    scale = min(math.sqrt(budget / (width * height)), max(1.0, floor / min(width, height)))
    ratio, area = width / height, scale * scale * width * height

    def around(value: float) -> list[int]:
        return [(int(value // multiple) + k) * multiple for k in (-1, 0, 1, 2)]

    best = None
    for w in around(width * scale):
        for h in around(height * scale):
            if min(w, h) < floor or w * h > budget:
                continue
            key = (abs((w / h) / ratio - 1.0), abs(w * h - area))
            if best is None or key < best[0]:
                best = (key, (w, h))
    if best is not None:
        return best[1]
    w, h = (max(floor, int(round(value * scale / multiple)) * multiple) for value in (width, height))
    while w * h > budget and max(w, h) > floor:           # a shape too extreme for the window: shrink the long side
        if w >= h:
            w -= multiple
        else:
            h -= multiple
    return w, h


def repaint_cells(mask, work: tuple[int, int]):
    """(h, w) uint8 array at the working size: 255 over every cell the painted area touches, 0 elsewhere.

    The pipeline takes the mask per latent cell, so a cell is repainted as soon as any painted pixel falls in it
    (a stroke narrower than a cell still counts), and the repainted area always contains the whole mask."""
    import numpy as np
    from PIL import Image
    cells_w, cells_h = work[0] // CELL, work[1] // CELL
    probe = mask.resize((cells_w * CELL_SAMPLES, cells_h * CELL_SAMPLES), Image.Resampling.BILINEAR)
    level = np.asarray(probe).reshape(cells_h, CELL_SAMPLES, cells_w, CELL_SAMPLES).max(axis=(1, 3))
    return np.kron((level > TOUCHED_LEVEL).astype(np.uint8) * 255, np.ones((CELL, CELL), dtype=np.uint8))


@dataclass
class Repaint:
    """A masked repaint, ready for a pipeline."""
    base: object        # (H, W, 3) uint8: the picture at the size the result goes back at
    mask: object        # (H, W) float32, 0..1: the soft mask at that size
    size: tuple         # (width, height) of the result
    work: tuple         # (width, height) the pipeline renders at
    guide: object       # (h, w, 3) uint8: the picture at the working size, the area to replace painted GUIDE_FILL
    cells: object       # (h, w) uint8, 0 / 255: what the pipeline is told to repaint
    coverage: float     # share of the picture the mask covers, 0..1 (the soft edge counts in proportion)


def check(base_ref: str, mask_ref: str) -> dict:
    """Read the pair the way the engine will and report what it found: ``{"size", "coverage"}``.
    Raises ``InpaintError`` for a pair that cannot be repainted."""
    import numpy as np
    base, mask = _read_pair(base_ref, mask_ref)
    return {"size": output_size(*base.size), "coverage": float(np.asarray(mask).mean()) / 255.0}


def plan(base_ref: str, mask_ref: str, multiple: int) -> Repaint:
    """Everything a pipeline that repaints needs, from the two pictures of a request.

    ``multiple`` is the pipeline's size grid (a family's ``size_snap``)."""
    import numpy as np
    from PIL import Image
    base, mask = _read_pair(base_ref, mask_ref)
    size = output_size(*base.size)
    work = work_size(*size, multiple)
    cells = repaint_cells(mask, work)
    if size != base.size:
        base = base.resize(size, Image.Resampling.LANCZOS)
    guide = np.array(base.resize(work, Image.Resampling.LANCZOS))
    guide[cells > 0] = GUIDE_FILL
    soft = np.asarray(mask.resize(size, Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    return Repaint(base=np.asarray(base), mask=soft, size=size, work=work, guide=guide, cells=cells,
                   coverage=float(soft.mean()))


def paste_back(repaint: Repaint, generated):
    """The repainted picture: ``generated`` ((h, w, 3) uint8, what the pipeline drew at the working size) put
    into the base picture through the soft mask. Where the mask is 0 the result is the base picture itself, byte
    for byte; where it is 1 it is the generated picture; the brush's soft edge is the blend in between."""
    import numpy as np
    from PIL import Image
    width, height = repaint.size
    if (generated.shape[1], generated.shape[0]) != (width, height):
        generated = np.asarray(Image.fromarray(generated).resize((width, height), Image.Resampling.LANCZOS))
    result = repaint.base.copy()
    touched = repaint.mask > 0
    weight = repaint.mask[touched][:, None]
    blended = repaint.base[touched].astype(np.float32) * (1.0 - weight) + generated[touched].astype(np.float32) * weight
    result[touched] = np.rint(blended).astype(np.uint8)
    return result


def describe(repaint: Repaint) -> str:
    """One line for the job's notes: what was repainted, and at what size."""
    share = "under 1%" if repaint.coverage < 0.01 else f"{round(repaint.coverage * 100)}%"
    return (f"Inpaint: repainted {share} of the picture at {repaint.work[0]}x{repaint.work[1]} "
            f"and pasted it back at {repaint.size[0]}x{repaint.size[1]}; the rest of the picture is untouched")

"""Fast 4x upscaler for stills and video frames: the 4xNomos2_hq_mosr network.

A 24-block gated-convolution super-resolution network (4.29 M parameters, 17 MB of weights) trained on
clean photography. It keeps skin texture and small type sharp where a generative upscaler redraws them,
and it upscales a megapixel in a fraction of a second.

This module is the network and the tile loop, nothing else: it takes a loaded network and uint8 arrays.
No job runs it: the upscale is the native core's own (``native/core/src/mosr_upscaler.cpp``, the
``upscale`` command), and the Python fallback that called this network is gone (handoff 2026-12-20).
What still reads this module is ``tools/ops/fetch_mosr.py`` (it needs the layer definition to turn the
author's ``.pth`` into the safetensors the core reads) and the limits below, which the gateway and the
Studio's size table mirror. It imports torch, so the gateway never imports the network half.

Network: MoSR (umzi2/MoSR, neosr architecture option ``mosr``, Apache-2.0), reimplemented here for
inference only. Weights: 4xNomos2_hq_mosr by Philip Hofmann, licensed CC BY 4.0
(https://github.com/Phhofm/models/releases/tag/4xNomos2_hq_mosr). ``tools/ops/fetch_mosr.py`` downloads the
published file, checks its SHA-256 and stores it in the weight store as safetensors.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import torch
from torch import nn

SCALE = 4
WEIGHTS_FILE = "4xNomos2_hq_mosr.safetensors"
MODEL_NAME = "4xNomos2_hq_mosr"
MODEL_AUTHOR = "Philip Hofmann"
MODEL_LICENSE = "CC BY 4.0"

DIM = 64
BLOCKS = 24
KERNEL = 7
EXPANSION = 1.5

MAX_OUTPUT_EDGE = 8192          # longest edge of a still result, px: a 4x of a 2K picture is already 8K
MAX_VIDEO_EDGE = 4096           # the same for a clip: the largest frame a H.264 player is expected to decode
TILE = 640                      # input pixels per tile edge, context included
MARGIN = 32                     # input pixels of context kept on each side where a neighbouring tile exists


class _LayerNorm(nn.Module):
    """Normalises every pixel over its channels (the channel axis of an NCHW tensor)."""

    upcast = False          # compute the statistics in float32 when the activations are half precision

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        if self.upcast and dtype != torch.float32:
            x = x.float()
        mean = x.mean(1, keepdim=True)
        var = (x - mean).pow(2).mean(1, keepdim=True)
        x = (x - mean) / torch.sqrt(var + self.eps)
        x = self.weight[:, None, None].to(x.dtype) * x + self.bias[:, None, None].to(x.dtype)
        return x.to(dtype)


class _Block(nn.Module):
    """Gated convolution block: a gate branch multiplies a pass-through slice and a depthwise-convolved slice."""

    def __init__(self, dim: int = DIM, expansion: float = EXPANSION, kernel: int = KERNEL):
        super().__init__()
        hidden = int(expansion * dim)
        self.norm = _LayerNorm(dim)
        self.fc1 = nn.Conv2d(dim, hidden * 2, 3, 1, 1)
        self.act = nn.Mish()
        self.split = [hidden, hidden - dim, dim]
        self.conv = nn.Conv2d(dim, dim, kernel, 1, kernel // 2, groups=dim)
        self.fc2 = nn.Conv2d(hidden, dim, 3, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, through, conv = torch.split(self.fc1(self.norm(x)), self.split, dim=1)
        conv = self.conv(conv)
        y = self.act(self.fc2(self.act(gate) * torch.cat((through, conv), dim=1)))
        return y + (x - 0.5)


class _ConvBlock(nn.Module):
    """The skip path from the input picture to the feature width."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, 1, 1), nn.Mish(),
            nn.Conv2d(out_ch, out_ch, 3, 1, 1), nn.Mish(),
        )
        self.conv11 = nn.Conv2d(in_ch, out_ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x) + self.conv11(x)


class MoSR(nn.Module):
    """RGB in [0, 1], (N, 3, H, W) -> RGB (N, 3, 4H, 4W). Layer names match the published weights."""

    def __init__(self, in_ch: int = 3, dim: int = DIM, blocks: int = BLOCKS, scale: int = SCALE):
        super().__init__()
        self.gblocks = nn.Sequential(
            nn.Conv2d(in_ch, dim, 3, 1, 1),
            *[_Block(dim) for _ in range(blocks)],
            nn.Conv2d(dim, dim * 2, 3, 1, 1), nn.Mish(),
            nn.Conv2d(dim * 2, dim, 3, 1, 1), nn.Mish(),
            nn.Conv2d(dim, dim, 1, 1),
        )
        self.shortcut = _ConvBlock(in_ch, dim)
        self.upsampler = nn.Sequential(nn.Conv2d(dim, in_ch * scale ** 2, 3, 1, 1), nn.PixelShuffle(scale))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.upsampler(self.gblocks(x) + (self.shortcut(x) - 0.5))


def build_network() -> MoSR:
    """The network with random weights, in eval mode. ``load_weights`` fills it."""
    return MoSR().eval().requires_grad_(False)


def load_weights(model: MoSR, path: str) -> MoSR:
    """Read the safetensors file into the network. Strict: a missing or surplus tensor is an error."""
    from safetensors.torch import load_file
    model.load_state_dict(load_file(path), strict=True)
    return model.eval().requires_grad_(False)


def tile_spans(length: int, tile: int = TILE, margin: int = MARGIN) -> list[tuple[int, int, int, int]]:
    """Cut one axis of ``length`` input pixels into overlapping tiles.

    Returns ``(start, end, keep_start, keep_end)`` per tile: the tile reads ``start:end`` (its own part
    plus ``margin`` pixels of context wherever a neighbour exists) and contributes ``keep_start:keep_end``
    to the result. The kept parts are disjoint, cover the axis exactly, and are as equal as the length
    allows, so a picture is cut into tiles of only a few distinct shapes.
    """
    if length <= 0:
        raise ValueError("the axis has no pixels")
    if length <= tile:
        return [(0, length, 0, length)]
    core = tile - 2 * margin
    if core < 1:
        raise ValueError("the tile is too small for its margins")
    count = -(-length // core)
    spans = []
    for index in range(count):
        keep_start, keep_end = index * length // count, (index + 1) * length // count
        spans.append((max(0, keep_start - margin), min(length, keep_end + margin), keep_start, keep_end))
    return spans


def tile_count(width: int, height: int, tile: int = TILE, margin: int = MARGIN) -> int:
    return len(tile_spans(width, tile, margin)) * len(tile_spans(height, tile, margin))


def upscale_array(model: nn.Module, image: np.ndarray, *, device, dtype,
                  tile: int = TILE, margin: int = MARGIN,
                  check: Callable[[], None] | None = None,
                  progress: Callable[[int, int], None] | None = None) -> np.ndarray:
    """(H, W, 3) uint8 RGB -> (4H, 4W, 3) uint8 RGB, one tile at a time.

    ``check`` runs before every tile and raises to stop the job; ``progress(done, total)`` runs after.
    The caller owns the model's placement: under the memory manager the weights come to ``device`` by
    themselves when the network runs.
    """
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("expected an (H, W, 3) uint8 RGB image")
    height, width = image.shape[:2]
    result = np.empty((height * SCALE, width * SCALE, 3), dtype=np.uint8)
    rows, cols = tile_spans(height, tile, margin), tile_spans(width, tile, margin)
    total, done = len(rows) * len(cols), 0
    with torch.inference_mode():
        for y0, y1, ky0, ky1 in rows:
            for x0, x1, kx0, kx1 in cols:
                if check is not None:
                    check()
                patch = torch.from_numpy(np.array(image[y0:y1, x0:x1], order="C")).to(device)     # a copy: the source may be read-only
                x = patch.permute(2, 0, 1).unsqueeze(0).to(dtype).div_(255.0)
                y = model(x).float().clamp_(0.0, 1.0).mul_(255.0).add_(0.5).to(torch.uint8)[0]
                y = y[:, (ky0 - y0) * SCALE:(ky1 - y0) * SCALE, (kx0 - x0) * SCALE:(kx1 - x0) * SCALE]
                result[ky0 * SCALE:ky1 * SCALE, kx0 * SCALE:kx1 * SCALE] = y.permute(1, 2, 0).cpu().numpy()
                done += 1
                if progress is not None:
                    progress(done, total)
    return result


def fit_scale(width: int, height: int, scale: float, limit: int = MAX_OUTPUT_EDGE) -> tuple[int, int]:
    """Result size for a requested ``scale``, held to ``limit`` px on the longest edge. The network
    always runs at 4x; a smaller scale is the 4x picture reduced with Lanczos, which is sharper than
    stopping early. A picture already at the limit is refused rather than returned unchanged."""
    if not 1.0 < scale <= SCALE:
        raise ValueError(f"scale must be above 1 and at most {SCALE}")
    longest = max(width, height)
    scale = min(scale, limit / longest)
    if scale <= 1.0:
        raise ValueError(f"the picture is already at the size limit ({limit} px on the longest edge)")
    return max(1, round(width * scale)), max(1, round(height * scale))


def credit(scale: float) -> str:
    """The line stored in an upscaled file: what was done, with which weights, under which licence."""
    return f"Upscaled {scale:g}x with {MODEL_NAME} by {MODEL_AUTHOR} ({MODEL_LICENSE})"

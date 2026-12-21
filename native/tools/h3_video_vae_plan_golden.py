#!/usr/bin/env python3
# Regenerating this golden needs the reference models under backend/engine, and those import the Python memory manager: the package
# left the tree on 2026-12-20 (handoff Section 2), so this generator runs only from a checkout that still carries it. The golden it
# wrote is committed, and the native tests hold to it.
"""Golden numbers for the geometry of the MiniMax H3 video VAE's decode, taken from the engine's own code.

The native decode (native/core/src/h3_video_vae_plan.cpp) has to put the right latent frames into the right windows, tile and stitch the
decoded pixels the way the engine does, and cross-fade windows into the clip frame for frame. None of that depends on the weights, so it
is checked here against the engine's own run on stand-ins, with no checkpoint:

  * `_split_tiles`: the tile layout of a set of lengths (single tile, exact fits, slack dealt round-robin, long axes),
  * `_decode`'s chunking: the REAL `AutoencoderKLMiniMaxH3._decode` driven with a fake `_decode_clip` whose pixel frame p of a window holds the
    value of the latent frame p // 4 of that window plus (p % 4) / 8, so every output pixel says which latent frame and which of its four
    pixel frames it came from;
    the windows it asks for, the frames it keeps and the cross-fades it makes are read from that run, for the release's clip length and token drop
    and for a few others (no drop, a clip that is a whole number of frames, a longer clip),
  * `_decode_clip`'s tile tails: the REAL `_decode_clip` with a fake decoder that paints tile k with a known function of (k, channel, frame, y, x);
    the stitched canvas is recorded by its sum and at sampled points, tile corners and edges included,
  * the ViT decoder's RoPE angles, from the engine's own `MiniMaxH3VideoRotaryPosEmbed` over the decoder's own position grid,
  * `group_qkv_rows`: the row permutation of the fused to_qkv projections.

Run it with the reference engine's interpreter (it needs torch and the engine's own imports), for example:

    <reference python> native/tools/h3_video_vae_plan_golden.py

It writes native/tests/data/h3_video_vae_plan_golden.json (committed): the test needs no checkpoint and no torch. No GPU is touched.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import h3_block_golden as bg  # noqa: E402  (the engine loader and the CPU-only environment)

SCHEMA = "zethus.native.h3_video_vae_plan_golden/1"

# the four lines of the engine's __init__ that derive the temporal plan's constants from the config; the stand-in below repeats them, so a
# change in the engine makes this golden stale on purpose
INIT_LINES = (
    "self.frame_pre_padding = (-clip_length) % self.temporal_compression_ratio",
    "self.tokens_chunk_size = math.ceil(clip_length / self.temporal_compression_ratio)",
    "self.token_overlap = (-token_drop) % self.tokens_chunk_size",
    "self.frame_overlap = max(self.token_overlap * self.temporal_compression_ratio - self.frame_pre_padding, 0)",
)

# (length in pixels, tile, least overlap)
TILE_CASES = [(256, 256, 64), (240, 256, 64), (480, 256, 64), (832, 256, 64), (720, 256, 64), (1280, 256, 64), (1088, 256, 64), (512, 256, 64),
              (257, 256, 64), (304, 256, 64), (960, 256, 96), (1920, 256, 64), (16, 256, 64), (4096, 256, 64), (300, 128, 32)]

# (clip_length, token_drop): the release (17, 3), no drop, a clip of a whole number of temporal patches, a longer clip with a two-frame drop
CLIP_CONFIGS = [(17, 3), (17, 0), (16, 3), (21, 2), (13, 1)]
LATENTS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 17, 24, 30, 31, 52, 53, 61]

# (height, width) in pixels of the stitched canvases (latent frames per window: 2)
STITCH_CASES = [(256, 256), (240, 304), (304, 304), (480, 832), (576, 320), (240, 832), (320, 1024)]

# (frames, rows, cols) of the decoder's latent grid
ROPE_CASES = [(7, 16, 16), (3, 2, 5), (52, 15, 26), (1, 1, 1), (2, 30, 52)]


def f32(value) -> float:
    return float(value)


class _Progress:
    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def track(self, *args, **kwargs):
        return contextlib.nullcontext()


def load_engine():
    bg.prepare_cpu_environment()
    engine = bg.Engine()
    from models.minimax_h3.components import video_autoencoder as va

    va.PhaseProgress = _Progress
    source = Path(va.__file__).read_text(encoding="utf-8")
    for line in INIT_LINES:
        if line not in source:
            raise SystemExit(f"the engine's video_autoencoder.py no longer contains `{line}`; update this tool")
    return engine, va


def make_stand_in(va, clip_length=17, token_drop=3, ratio=4, spatial=16):
    cls = va.AutoencoderKLMiniMaxH3
    fake = types.SimpleNamespace()
    fake.config = types.SimpleNamespace(clip_length=clip_length, token_drop=token_drop)
    fake.temporal_compression_ratio = ratio
    fake.spatial_compression_ratio = spatial
    fake.frame_pre_padding = (-clip_length) % ratio
    fake.tokens_chunk_size = math.ceil(clip_length / ratio)
    fake.token_overlap = (-token_drop) % fake.tokens_chunk_size
    fake.frame_overlap = max(fake.token_overlap * ratio - fake.frame_pre_padding, 0)
    fake.use_tiling = True
    fake.decoder = object()  # `_decode` only hands it to the progress tracker
    fake.tile_sample_min_height = fake.tile_sample_min_width = 256
    fake.tile_sample_min_overlap_height = fake.tile_sample_min_overlap_width = 64
    fake._split_tiles = lambda length, tile, overlap: cls._split_tiles(fake, length, tile, overlap)
    fake._blend = lambda a, b, extent, dim: cls._blend(fake, a, b, extent, dim)
    fake._prepare_decoded_chunk = lambda chunk, rounding=None: chunk
    return cls, fake


def tile_case(va, length, tile, overlap):
    cls, fake = make_stand_in(va)
    starts, sizes, overlaps = cls._split_tiles(fake, length, tile, overlap)
    return {"length": length, "tile": tile, "overlap": overlap, "starts": starts, "sizes": sizes, "overlaps": overlaps}


def temporal_case(torch, va, clip_length, token_drop, latents):
    """The engine's `_decode` over a latent video whose frame f holds the value f, with a decoder that paints pixel frame p of a window
    s + p / 8: the clips it asked for and the frames it wrote say what the plan has to be."""
    cls, fake = make_stand_in(va, clip_length, token_drop)
    windows = []

    def decode_clip(z):
        starts = [float(v) for v in z[0, 0, :, 0, 0]]
        windows.append(starts)
        frames = z.shape[2] * fake.temporal_compression_ratio
        out = torch.zeros(1, 3, frames, 1, 1)
        for p in range(frames):
            out[0, :, p] = starts[p // fake.temporal_compression_ratio] + (p % fake.temporal_compression_ratio) / 8.0
        return out

    fake._decode_clip = decode_clip
    z = torch.zeros(1, 1, latents, 1, 1)
    for f in range(latents):
        z[0, 0, f] = float(f)
    out = cls._decode(fake, z)
    values = [f32(v) for v in out[0, 0, :, 0, 0]]
    return {
        "clip_length": clip_length, "token_drop": token_drop, "latents": latents,
        "frame_pre_padding": fake.frame_pre_padding, "tokens_chunk_size": fake.tokens_chunk_size,
        "token_overlap": fake.token_overlap, "frame_overlap": fake.frame_overlap,
        "windows": windows, "output_frames": len(values), "frames": values,
    }


def stitch_case(torch, va, height, width, frames_latent):
    """The engine's `_decode_clip` over a window of `frames_latent` latent frames and height x width pixels, tile k painted
    k * 100 + c * 10 + f * 0.5 + y * 0.01 + x * 0.0001 (a function a blend of two tiles cannot be mistaken for)."""
    cls, fake = make_stand_in(va)
    ratio = fake.spatial_compression_ratio

    class Decoder:
        out_channels = 3
        patch_size_t = 4
        patch_size = 16

        def __call__(self, hidden, tokens=True):
            return torch.arange(hidden.shape[0], dtype=torch.float32).reshape(-1, 1)

        def proj_out(self, x):
            return x

        def unpatchify(self, x, frames, h, w):
            k = float(x[0, 0])
            out = torch.zeros(1, 3, frames * 4, h * ratio, w * ratio)
            f = torch.arange(frames * 4, dtype=torch.float32).reshape(-1, 1, 1)
            y = torch.arange(h * ratio, dtype=torch.float32).reshape(1, -1, 1)
            xs = torch.arange(w * ratio, dtype=torch.float32).reshape(1, 1, -1)
            for c in range(3):
                out[0, c] = k * 100.0 + c * 10.0 + f * 0.5 + y * 0.01 + xs * 0.0001
            return out

    fake.decoder = Decoder()
    fake.post_quant_conv = lambda t: t
    z = torch.zeros(1, 24, frames_latent, height // ratio, width // ratio)
    canvas = cls._decode_clip(fake, z)  # [1, 3, F, H, W]
    if tuple(canvas.shape[-2:]) != (height, width):
        raise SystemExit(f"the engine stitched a {tuple(canvas.shape)} canvas for {height}x{width}")
    frames = canvas.shape[2]
    rows, _, _ = cls._split_tiles(fake, height, 256, 64)
    cols, _, _ = cls._split_tiles(fake, width, 256, 64)
    # sample points: the corners, the middle, and the boundaries and their neighbours of every tile edge, over the first and last frame
    ys = sorted({0, height - 1, height // 2} | {min(max(v + d, 0), height - 1) for v in rows for d in (-1, 0, 1, 63, 64, 65)})
    xs = sorted({0, width - 1, width // 2} | {min(max(v + d, 0), width - 1) for v in cols for d in (-1, 0, 1, 63, 64, 65)})
    samples = []
    for f in (0, frames - 1):
        for y in ys[:: max(1, len(ys) // 9)]:
            for x in xs[:: max(1, len(xs) // 9)]:
                for c in (0, 2):
                    samples.append([f, y, x, c, f32(canvas[0, c, f, y, x])])
    total = float(canvas.double().sum())
    return {"height": height, "width": width, "latent_frames": frames_latent, "frames": frames, "sum": total, "samples": samples}


def rope_case(torch, va, frames, rows, cols):
    rope = va.MiniMaxH3VideoRotaryPosEmbed(48, theta=100.0)
    grids = [2.0 * (torch.arange(0.5, size, dtype=torch.float32) / size) - 1.0 for size in (frames, rows, cols)]
    position = torch.stack(torch.meshgrid(*grids, indexing="ij"), dim=-1).flatten(0, 2)
    position = torch.cat([position, position.new_zeros((5, 3))], dim=0).unsqueeze(0)
    cos, sin = rope(position)  # [1, tokens, 1, 48]: the 24 angles tiled twice
    cos, sin = cos[0, :, 0, :24], sin[0, :, 0, :24]
    tokens = cos.shape[0]
    if not (torch.equal(rope(position)[0][0, :, 0, 24:], cos)):
        raise SystemExit("the engine's RoPE table is not its 24 angles tiled twice")
    pick = sorted({0, 1, 2, tokens // 3, tokens // 2, tokens - 7, tokens - 6, tokens - 5, tokens - 1})
    pick = [i for i in pick if 0 <= i < tokens]
    return {"frames": frames, "rows": rows, "cols": cols, "tokens": tokens, "inv_freq": [f32(v) for v in rope.inv_freq],
            "picked": pick, "cos": [f32(v) for i in pick for v in cos[i]], "sin": [f32(v) for i in pick for v in sin[i]]}


def qkv_case(torch, va, heads, head_dim):
    rows = 3 * heads * head_dim
    weight = torch.arange(rows, dtype=torch.float32).reshape(rows, 1).repeat(1, 2)
    state = {"blocks.0.attn.to_qkv.weight": weight, "blocks.0.attn.to_qkv.weight_scale": torch.arange(rows, dtype=torch.float32).reshape(rows, 1),
             "blocks.0.attn.to_qkv.bias": torch.arange(rows, dtype=torch.float32)}
    out = va.group_qkv_rows(state, heads, head_dim)
    source = [int(v) for v in out["blocks.0.attn.to_qkv.weight"][:, 0]]
    for key in ("blocks.0.attn.to_qkv.weight_scale", "blocks.0.attn.to_qkv.bias"):
        again = [int(v) for v in out[key].reshape(-1)]
        if again != source:
            raise SystemExit(f"{key} was regrouped differently from the weight")
    return {"heads": heads, "head_dim": head_dim, "source": source}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(bg.REPO / "native" / "tests" / "data" / "h3_video_vae_plan_golden.json"))
    options = parser.parse_args()

    engine, va = load_engine()
    torch = engine.torch
    import numpy

    record = {
        "schema": SCHEMA,
        "what": ("The engine's own geometry of the H3 video VAE decode on stand-ins, with no weights: the tile layouts, the windows and the frames "
                 "`_decode` keeps and cross-fades, the stitched tiles of `_decode_clip`, the ViT decoder's RoPE angles and the qkv row regrouping. "
                 "native/tests/models/h3_video_vae_plan_test.cpp judges the native plan against it."),
        "environment": {"python": sys.version.split()[0], "numpy": numpy.__version__, "torch": torch.__version__},
        "engine_sources": {"models/minimax_h3/components/video_autoencoder.py": bg.sha256_of(bg.ENGINE / "models" / "minimax_h3" / "components" / "video_autoencoder.py")},
        "tiles": [tile_case(va, *case) for case in TILE_CASES],
        "temporal": [temporal_case(torch, va, clip, drop, latents) for clip, drop in CLIP_CONFIGS for latents in LATENTS],
        "stitch": [stitch_case(torch, va, h, w, 2) for h, w in STITCH_CASES],
        "rope": [rope_case(torch, va, *case) for case in ROPE_CASES],
        "qkv": [qkv_case(torch, va, 3, 4), qkv_case(torch, va, 2, 8), qkv_case(torch, va, 32, 64)],
    }
    for case in record["temporal"]:
        if case["clip_length"] == 17 and case["token_drop"] == 3 and case["latents"] in (1, 2, 3, 8, 52):
            print(f"[vae plan] 17/3 latents {case['latents']:3d}: {len(case['windows'])} windows, {case['output_frames']} frames")
    out = Path(options.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(record), encoding="utf-8")
    print(f"[vae plan] wrote {out} ({out.stat().st_size} bytes)")
    return 0


def render(record: dict) -> str:
    """One key per line and one case per line: the number lists are long, and a line per number would make the file ten times larger."""
    def compact(value) -> str:
        return json.dumps(value, separators=(",", ":"))

    lines = ["{"]
    keys = list(record)
    for index, key in enumerate(keys):
        value = record[key]
        tail = "," if index + 1 < len(keys) else ""
        if isinstance(value, list) and value and isinstance(value[0], dict):
            lines.append(f" {json.dumps(key)}: [")
            lines.extend(f"  {compact(item)}{',' if n + 1 < len(value) else ''}" for n, item in enumerate(value))
            lines.append(f" ]{tail}")
        else:
            lines.append(f" {json.dumps(key)}: {compact(value)}{tail}")
    lines.append("}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())

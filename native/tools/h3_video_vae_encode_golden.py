#!/usr/bin/env python3
# Regenerating this golden needs the reference models under backend/engine, and those import the Python memory manager: the package
# left the tree on 2026-12-20 (handoff Section 2), so this generator runs only from a checkout that still carries it. The golden it
# wrote is committed, and the native tests hold to it.
"""Golden numbers for the MiniMax H3 video VAE's ENCODE of a picture on the REAL checkpoint, taken from the engine's own modules on the CPU.

native/core/src/h3_video_vae_encoder.cpp encodes a first or last picture to the latent the denoiser holds clean, the way the engine's worker does
(models/minimax_h3/video_vae.py `encode_condition` for a single frame: `_encode_clip`, then the posterior sampled under a fixed generator). This is the
number that ties the whole of it to the engine on the checkpoint a user runs. Each of these is recorded from the engine's own code:

  * `tile`: one tile of normalized pixels through the engine's `MiniMaxH3VideoEncoder3d` and the checkpoint's `quant_conv`, with the real weights (the
    convolutions are stored as float16, the biases and the norms as float32; the run is float32 on the widened weights, so this is the engine's definition and not
    its float16 GPU number, about 1e-3 from it). The pixels are a seeded smooth picture with a little noise (a seeded normal tensor would give the group norms
    statistics no picture has). Summaries of the stream after `conv_in`, after each of the six levels and after `conv_out` say where a mismatch begins.
  * `picture`: a picture larger than the tile through the engine's own `_split_tiles`, `_encode_clip` and `_stitch_tiles` (with a small tile so that it is cheap:
    the geometry is the same code, only `tile_sample_min_*` differ), as the worker would encode it.
  * `stitch`: the engine's `_stitch_tiles` over synthetic latent tiles with the overlaps its `_split_tiles` gives a 96 x 112 picture cut by 64 pixel tiles
    (rows overlapping by 2 cells; columns by 3 and 2), so the blend is held against the engine's without a network in the way.
  * `posterior`: `encode_condition`'s tail over given moments: mean and log-variance halves, `std = exp(0.5 * clamp(logvar, -30, 20))`, the noise of
    `torch.randn(mean.shape, generator=Generator().manual_seed(42), dtype=float32)` (the exact values, because the core draws them itself), the sample rounded to
    float16 and back, and the normalization by the checkpoint's `latents_mean` / `latents_std`. `rng` holds that generator's first values for a few lengths
    (a multiple of sixteen and not, the engine's normal_fill takes the last sixteen again), and `rng.sequences` consecutive draws from one generator (a length that is
    not a multiple of sixteen takes sixteen more values from the stream, so every later draw moves).
  * `tape`: the engine's own `draw_initial_noise` (backend/app/engine/h3_hybrid.py) over small geometries with two, one and no conditioning pictures: the conditioning
    noises first, then the video noise, then the audio noise drawn packed and unpacked.
  * `pixels8`: a picture from 8-bit RGB through the Python engine's `_image_tensor` arithmetic and the encoder's `_pixels` (`v / 127.5 - 1`, then the ImageNet mean and std).

No GPU is touched. Run it with the reference engine's interpreter (it needs torch and the engine's own imports):

    <reference python> native/tools/h3_video_vae_encode_golden.py [--seed 11]

It writes native/tests/data/h3_video_vae_encode_golden.json (committed). Needs the checkpoint under ZETHUS_CKPTS_DIR (or --ckpts, or the repository's ckpts).
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
import time
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import h3_block_golden as bg  # noqa: E402  (the engine loader, the CPU-only environment, the checkpoint reader)
import h3_video_vae_decode_golden as dg  # noqa: E402  (the checkpoint finder, the encoders of a tensor)

SCHEMA = "zethus.native.h3_video_vae_encode_golden/1"
REPO = bg.REPO

REFERENCE_SOURCES = (
    "models/minimax_h3/components/video_autoencoder.py",
    "models/minimax_h3/video_vae.py",
    "shared/kernels/vae_ops.py",
)

LATENT_CHANNELS = 24
MOMENT_CHANNELS = 48
RATIO = 16
RNG_SEED = 42  # video_vae.py: torch.Generator().manual_seed(42)
RNG_LENGTHS = (16, 17, 40, 360, 384, 1000)


def b64(tensor) -> str:
    return dg.b64(tensor)


def stage_summary(tensor) -> dict:
    return dg.summary(tensor)


def build_encoder(engine, va, checkpoint):
    """The engine's encoder (its defaults are the released checkpoint's configuration) and `quant_conv`, with the real weights widened to float32."""
    torch = engine.torch
    encoder = va.MiniMaxH3VideoEncoder3d()
    state = {k[len("encoder."):]: checkpoint.get(k).float() for k in sorted(checkpoint._table) if k.startswith("encoder.")}
    encoder.load_state_dict(state, strict=True)
    quant = torch.nn.Conv3d(MOMENT_CHANNELS, MOMENT_CHANNELS, kernel_size=1)
    quant.weight = torch.nn.Parameter(checkpoint.get("quant_conv.weight").float(), requires_grad=False)
    quant.bias = torch.nn.Parameter(checkpoint.get("quant_conv.bias").float(), requires_grad=False)
    return encoder.eval(), quant.eval()


def smooth_picture(torch, height: int, width: int, seed: int):
    """[1, 3, 1, H, W], a few seeded low-frequency blobs and a little noise, the range of ImageNet-normalized pixels."""
    generator = torch.Generator().manual_seed(seed)
    coarse = torch.randn((1, 3, max(2, height // 8), max(2, width // 8)), generator=generator)
    smooth = torch.nn.functional.interpolate(coarse, size=(height, width), mode="bilinear", align_corners=False)
    noise = torch.randn((1, 3, height, width), generator=generator) * 0.15
    return (smooth * 0.9 + noise).clamp(-2.2, 2.7).unsqueeze(2).contiguous()


class TilingStub:
    """The attributes the autoencoder's tiling methods read, and those methods themselves (called on this object, not on a model with a 36-block decoder)."""

    def __init__(self, va, encoder, quant, tile, overlap):
        self.spatial_compression_ratio = RATIO
        self.use_tiling = True
        self.tile_sample_min_height = self.tile_sample_min_width = tile
        self.tile_sample_min_overlap_height = self.tile_sample_min_overlap_width = overlap
        self.encoder = encoder
        self.quant_conv = quant
        cls = va.AutoencoderKLMiniMaxH3
        self._split_tiles = types.MethodType(cls._split_tiles, self)
        self._blend = types.MethodType(cls._blend, self)
        self._stitch_tiles = types.MethodType(cls._stitch_tiles, self)
        self._encode_clip = types.MethodType(cls._encode_clip, self)

    def _prepare_encoder_clip(self, clip, device):
        return clip


def cells(tensor):
    """[1, C, 1, h, w] -> [h][w][C]."""
    return tensor[0, :, 0].permute(1, 2, 0).contiguous()


def run_tile(engine, va, checkpoint, args):
    torch = engine.torch
    encoder, quant = build_encoder(engine, va, checkpoint)
    height, width = args.tile_height, args.tile_width
    x = smooth_picture(torch, height, width, args.seed)
    stages = {}
    hooks = [encoder.conv_in.register_forward_hook(lambda m, i, o: stages.__setitem__("conv_in", stage_summary(o)))]
    for level, block in enumerate(encoder.down):
        hooks.append(block.register_forward_hook(lambda m, i, o, level=level: stages.__setitem__(f"down_{level}", stage_summary(o))))
    started = time.time()
    with torch.no_grad():
        features = encoder(x)
        moments = quant(features)
    for hook in hooks:
        hook.remove()
    stages["conv_out"] = stage_summary(features)
    print(f"  tile {height}x{width}: moments {tuple(moments.shape)} in {time.time() - started:.1f} s", flush=True)
    return {
        "pixel_shape": [height, width, 3],
        "pixels": b64(x[0, :, 0].permute(1, 2, 0)),
        "moment_shape": [moments.shape[3], moments.shape[4], MOMENT_CHANNELS],
        "moments": b64(cells(moments)),
        "moments_summary": stage_summary(moments),
        "stages": stages,
    }


def run_picture(engine, va, checkpoint, args):
    torch = engine.torch
    encoder, quant = build_encoder(engine, va, checkpoint)
    height, width = args.picture_height, args.picture_width
    x = smooth_picture(torch, height, width, args.seed + 1)
    stub = TilingStub(va, encoder, quant, args.picture_tile, args.picture_overlap)
    rows = stub._split_tiles(height, args.picture_tile, args.picture_overlap)
    cols = stub._split_tiles(width, args.picture_tile, args.picture_overlap)
    started = time.time()
    with torch.no_grad():
        moments = stub._encode_clip(x, None)
    print(f"  picture {height}x{width} in {len(rows[0])}x{len(cols[0])} tiles: moments {tuple(moments.shape)} in {time.time() - started:.1f} s", flush=True)
    return {
        "pixel_shape": [height, width, 3],
        "pixels": b64(x[0, :, 0].permute(1, 2, 0)),
        "tile": args.picture_tile,
        "overlap": args.picture_overlap,
        "row_starts": rows[0], "row_overlaps": rows[2], "col_starts": cols[0], "col_overlaps": cols[2],
        "moment_shape": [moments.shape[3], moments.shape[4], MOMENT_CHANNELS],
        "moments": b64(cells(moments)),
        "moments_summary": stage_summary(moments),
    }


def run_stitch(engine, va, args):
    """The engine's _stitch_tiles over synthetic latent tiles (cells x 48 channels), cut the way a 96 x 112 picture is by 64 pixel tiles."""
    torch = engine.torch
    stub = TilingStub(va, None, None, 64, 32)
    height, width = 96, 112
    y_starts, y_lengths, y_overlaps = stub._split_tiles(height, 64, 32)
    x_starts, x_lengths, x_overlaps = stub._split_tiles(width, 64, 32)
    generator = torch.Generator().manual_seed(args.seed + 2)
    tile_cells = 64 // RATIO
    tiles = [[torch.randn((1, MOMENT_CHANNELS, 1, tile_cells, tile_cells), generator=generator) for _ in x_starts] for _ in y_starts]
    latent_y = [o // RATIO for o in y_overlaps]
    latent_x = [o // RATIO for o in x_overlaps]
    stitched = stub._stitch_tiles(tiles, latent_y, latent_x)
    print(f"  stitch: {len(y_starts)}x{len(x_starts)} tiles of {tile_cells}x{tile_cells} cells, overlaps {latent_y} / {latent_x}, canvas {tuple(stitched.shape)}", flush=True)
    return {
        "rows": len(y_starts), "cols": len(x_starts),
        "tile_cells": tile_cells,
        "row_overlap_cells": latent_y, "col_overlap_cells": latent_x,
        "tiles": [[b64(cells(t)) for t in row] for row in tiles],
        "stitched_shape": [stitched.shape[3], stitched.shape[4], MOMENT_CHANNELS],
        "stitched": b64(cells(stitched)),
    }


def run_posterior(engine, checkpoint, args):
    """`encode_condition`'s tail (video_vae.py) over given moments, line for line."""
    torch = engine.torch
    mean_c = checkpoint.get("latents_mean").float()
    std_c = checkpoint.get("latents_std").float()
    cases = []
    for rows, cols, seed in ((3, 5, args.seed + 3), (2, 8, args.seed + 4)):
        generator = torch.Generator().manual_seed(seed)
        mean0 = torch.randn((1, LATENT_CHANNELS, 1, rows, cols), generator=generator)
        logvar0 = torch.randn((1, LATENT_CHANNELS, 1, rows, cols), generator=generator) * 1.5 - 3.0
        logvar0[0, 0, 0, 0, 0] = -45.0  # the lower clamp
        logvar0[0, 1, 0, 0, 1] = 30.0   # the upper clamp
        moments = torch.cat([mean0, logvar0], dim=1)
        mean, logvar = moments.float().chunk(2, dim=1)
        std = torch.exp(0.5 * logvar.clamp(-30.0, 20.0))
        noise = torch.randn(mean.shape, generator=torch.Generator().manual_seed(RNG_SEED), dtype=torch.float32, device="cpu")
        sample = (mean + std * noise.to(mean.device)).to(torch.float16).float()
        normalized = (sample - mean_c.view(1, -1, 1, 1, 1)) / std_c.view(1, -1, 1, 1, 1)
        cases.append({
            "rows": rows, "cols": cols,
            "moments": b64(cells(moments)),
            "noise": b64(cells(noise)),
            "latents": b64(cells(normalized)),
        })
    return {"latents_mean": [float(v) for v in mean_c], "latents_std": [float(v) for v in std_c], "cases": cases}


def run_rng(engine):
    torch = engine.torch
    out = []
    for seed in (RNG_SEED, 7):
        for n in RNG_LENGTHS:
            values = torch.randn((n,), generator=torch.Generator().manual_seed(seed), dtype=torch.float32, device="cpu")
            out.append({"seed": seed, "count": n, "values": b64(values)})
    return out


def run_sequence(engine):
    """Consecutive draws from ONE generator, as `draw_initial_noise` makes them: a length that is not a multiple of 16 takes sixteen more values from the stream for the
    tail it redraws, so what follows depends on every length before it."""
    torch = engine.torch
    out = []
    for seed, counts in ((11, (144, 17, 100, 360, 24, 1000)), (5, (16, 31, 32, 48, 50))):
        generator = torch.Generator().manual_seed(seed)
        draws = [torch.randn((n,), generator=generator, dtype=torch.float32, device="cpu") for n in counts]
        out.append({"seed": seed, "counts": list(counts), "draws": [b64(d) for d in draws]})
    return out


def run_tape(engine):
    """The engine's own `draw_initial_noise` (backend/app/engine/h3_hybrid.py, torch-free until it draws) over small geometries: the conditioning noises first, in
    presentation order, then the video noise, then the audio noise drawn packed and unpacked. Arrays are flat float32 in the engine's own layout: a condition is
    [24][1][h][w], the video [24][t][h][w], the audio [32][2][audio_t] (all with the leading axis of 1 left out)."""
    sys.path.insert(0, str(REPO / "backend"))
    from app.engine import h3_hybrid  # noqa: PLC0415  (imports torch only when it draws)

    cases = []
    for seed, latent_t, latent_h, latent_w, audio_t, conditions in ((123, 3, 4, 6, 9, 2), (2024, 2, 2, 4, 21, 1), (9, 7, 6, 8, 12, 0)):
        geometry = {"latent_t": latent_t, "latent_h": latent_h, "latent_w": latent_w, "audio_t": audio_t}
        shapes = [(1, 24, 1, latent_h, latent_w)] * conditions
        tape = h3_hybrid.draw_initial_noise(seed, geometry, shapes)
        assert tape["video_noise"].shape == (1, 24, latent_t, latent_h, latent_w)
        assert tape["audio_noise"].shape == (1, 32, 2, audio_t)
        cases.append({
            "seed": seed, "latent_t": latent_t, "latent_h": latent_h, "latent_w": latent_w, "audio_t": audio_t, "conditions": conditions,
            "condition_noises": [b64(engine.torch.from_numpy(c)) for c in tape["condition_noises"]],
            "video": b64(engine.torch.from_numpy(tape["video_noise"])),
            "audio": b64(engine.torch.from_numpy(tape["audio_noise"].copy())),
        })
    return cases


def run_pixels8(engine, args):
    """A picture as the worker gets it from an 8-bit RGB file: the Python engine's `_image_tensor` arithmetic makes (v / 127.5 - 1) as (3, H, W), the encoder's `_pixels` turns that into
    ((v / 255) - mean) / std. The values are random 8-bit pixels with the extremes in the corner."""
    import numpy as np  # noqa: PLC0415
    torch = engine.torch
    from models.minimax_h3 import video_vae as vv  # noqa: PLC0415

    height, width = 20, 28
    rgb = np.random.RandomState(args.seed).randint(0, 256, size=(height, width, 3), dtype=np.uint8)
    rgb[0, 0] = (0, 0, 0)
    rgb[0, 1] = (255, 255, 255)
    rgb[1, 0] = (128, 127, 1)
    frame = (torch.from_numpy(rgb).float() / 127.5 - 1.0).permute(2, 0, 1)
    video = frame.unsqueeze(1).unsqueeze(0)  # (1, 3, 1, H, W), as encode_conditioning_latents makes it
    stub = types.SimpleNamespace(pixel_mean=torch.tensor(vv.IMAGENET_MEAN, device="cpu").view(1, 3, 1, 1, 1),
                                 pixel_std=torch.tensor(vv.IMAGENET_STD, device="cpu").view(1, 3, 1, 1, 1), _model_dtype=torch.float32)
    pixels = vv.MiniMaxH3VideoVAE._pixels(stub, video, torch.device("cpu"))
    return {"shape": [height, width, 3], "rgb8": base64.b64encode(rgb.tobytes()).decode("ascii"), "pixels": b64(pixels[0, :, 0].permute(1, 2, 0))}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--ckpts", help="the checkpoints directory (default: ZETHUS_CKPTS_DIR, then the repository's ckpts)")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--tile-height", type=int, default=32)
    parser.add_argument("--tile-width", type=int, default=48)
    parser.add_argument("--picture-height", type=int, default=48)
    parser.add_argument("--picture-width", type=int, default=64)
    parser.add_argument("--picture-tile", type=int, default=32)
    parser.add_argument("--picture-overlap", type=int, default=16)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--out", default=str(REPO / "native" / "tests" / "data" / "h3_video_vae_encode_golden.json"))
    args = parser.parse_args()

    path = dg.find_vae_checkpoint(args.ckpts)
    bg.prepare_cpu_environment()
    engine = bg.Engine()
    torch = engine.torch
    torch.set_num_threads(args.threads)
    from models.minimax_h3.components import video_autoencoder as va

    started = time.time()
    checkpoint = bg.Checkpoint(path, torch)
    manifest = json.loads((REPO / "native" / "manifests" / "h3_fl2va.json").read_text(encoding="utf-8"))
    record = next(c for c in manifest["components"] if c["id"] == "video_vae")
    golden = {
        "schema": SCHEMA,
        "seed": args.seed,
        "dtype": "float32",
        "checkpoint": {k: record[k] for k in ("path", "file_size", "tensor_count", "tensor_table_sha256") if k in record},
        "engine_sources": {rel: bg.sha256_of(bg.ENGINE / rel) for rel in REFERENCE_SOURCES},
        "note": "pixels are [height][width][3] (normalized: (x - mean) / std of ImageNet, what the encoder is given); moments, tiles and latents are [rows][cols][channels] "
                "(cell-major); everything is little-endian float32, base64. The convolutions of the checkpoint are float16 and are run widened to float32.",
        "tile": run_tile(engine, va, checkpoint, args),
        "picture": run_picture(engine, va, checkpoint, args),
        "stitch": run_stitch(engine, va, args),
        "posterior": run_posterior(engine, checkpoint, args),
        "rng": {"seed": RNG_SEED, "streams": run_rng(engine), "sequences": run_sequence(engine)},
        "tape": run_tape(engine),
        "pixels8": run_pixels8(engine, args),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(golden, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size} bytes) in {time.time() - started:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())

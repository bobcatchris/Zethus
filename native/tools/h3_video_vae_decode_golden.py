#!/usr/bin/env python3
# Regenerating this golden needs the reference models under backend/engine, and those import the Python memory manager: the package
# left the tree on 2026-12-20 (handoff Section 2), so this generator runs only from a checkout that still carries it. The golden it
# wrote is committed, and the native tests hold to it.
"""Golden numbers for the MiniMax H3 video VAE's decode on the REAL checkpoint, taken from the engine's own modules on the CPU.

native/core/src/h3_video_vae_decoder.cpp decodes a window of latents with the core's H3 block. Its pieces are held against a float64 definition
on synthetic weights (h3_video_vae_decoder_test) and its geometry against the engine's own run (h3_video_vae_plan_test); this is the number that
ties the whole of it to the engine on the checkpoint a user runs: one window of seeded latents through the engine's `MiniMaxH3VideoTransformerBlock`
(its own `_forward_reference`, the attention, the per-head RMS norms, the split-half RoPE, the SwiGLU and the gated residuals), the engine's own
embedder, register tokens, rotary table, final LayerNorm, head and `unpatchify`, with the real int8 ConvRot weights of
minimax_h3_video_vae_int8_convrot.safetensors:

  * the latents are a seeded normal tensor in the denoiser's (normalized) domain; the wrapper's denormalization (`latents * std + mean`) and the
    1 x 1 x 1 `post_quant_conv` are applied here as `MiniMaxH3VideoVAE.decode` and the autoencoder do, from the checkpoint's own tensors;
  * the fused to_qkv rows are used as the checkpoint stores them (head-interleaved: the engine's fused-projection branch views them as
    (heads, 3, head_dim)), so the native regrouping is judged against the layout the engine reads, not against a copy of it;
  * a quantised layer is the engine's generic ConvRot path (the weight dequantised as (int8 * float32 row scale), the input rotated by the engine's own
    `_rotate_activation`, a plain linear); every GPU-only fast path is off (no device is visible; with compute capability (0, 0) the engine takes
    its plain PyTorch paths);
  * the run is float32. The engine's attention still casts q, k and v to float16 for float32 activations (`MiniMaxH3VideoAttnProcessor`), so the
    golden is the engine's own number, about 1e-3 from the exact float32 one; the C++ test's tolerance says so;
  * one block at a time is built from the checkpoint and dropped, so the run holds about one block (270 MB) and not the 36.

Run it with the reference engine's interpreter (it needs torch and the engine's own imports):

    <reference python> native/tools/h3_video_vae_decode_golden.py [--grid 2 2 2] [--seed 7] [--layers 36]

It writes native/tests/data/h3_video_vae_decode_golden.json (committed, a few hundred kilobytes: the latents, the pixels and, for localizing a
mismatch, summaries of the stream after the embedder, after chosen blocks and after the final norm). No GPU is touched. Needs the checkpoint under
ZETHUS_CKPTS_DIR (or --ckpts, or the repository's ckpts directory).
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import h3_block_golden as bg  # noqa: E402  (the engine loader, the CPU-only environment, the checkpoint reader)

SCHEMA = "zethus.native.h3_video_vae_decode_golden/1"
REPO = bg.REPO

# What the decoder is made of (the engine's defaults for MiniMaxH3VideoViTDecoder3d: 32 heads of 64, a feed-forward of 4 x 2048 in two halves).
HEADS, HEAD_DIM, FFN_MULT, EPS = 32, 64, 4, 1e-5
THETA = 100.0
PATCH_T, PATCH, OUT_CHANNELS, REGISTERS = 4, 16, 3, 4

# The engine files whose content defines "the reference" here.
REFERENCE_SOURCES = (
    "models/minimax_h3/components/video_autoencoder.py",
    "models/minimax_h3/video_vae.py",
    "shared/kernels/vae_ops.py",
    "shared/qtypes/int8_convrot.py",
)


def find_vae_checkpoint(explicit: str | None) -> Path:
    manifest = json.loads((REPO / "native" / "manifests" / "h3_fl2va.json").read_text(encoding="utf-8"))
    component = next(c for c in manifest["components"] if c["id"] == "video_vae")
    root = Path(explicit or os.environ.get("ZETHUS_CKPTS_DIR") or (REPO / "ckpts"))
    for candidate in (root / component["path"], root / Path(component["path"]).name):
        if candidate.is_file():
            return candidate
    raise SystemExit(f"the video VAE checkpoint '{component['path']}' is not under {root} (set ZETHUS_CKPTS_DIR or --ckpts)")


def b64(tensor) -> str:
    return base64.b64encode(tensor.contiguous().float().numpy().tobytes()).decode("ascii")


def summary(tensor) -> dict:
    flat = tensor.reshape(-1).double()
    step = max(1, flat.numel() // 24)
    return {
        "shape": list(tensor.shape),
        "l2": float(flat.pow(2).sum().sqrt()),
        "mean": float(flat.mean()),
        "abs_max": float(flat.abs().max()),
        "sample_step": step,
        "samples": [float(v) for v in flat[::step][:24]],
    }


def build_block(engine, va, checkpoint, index: int, dim: int, dtype):
    """The engine's transformer block with the real weights of decoder block `index`."""
    torch = engine.torch
    with torch.device("meta"):
        block = va.MiniMaxH3VideoTransformerBlock(dim=dim, heads=HEADS, dim_head=HEAD_DIM, ffn_mult=FFN_MULT, eps=EPS)
    prefix = f"decoder.transformer_blocks.{index}."
    convrot_linear = bg.make_convrot_linear_class(engine)
    for path, module in list(block.named_modules()):
        if not isinstance(module, torch.nn.Linear):
            continue
        base = prefix + path
        weight = checkpoint.get(base + ".weight")
        bias = checkpoint.get(base + ".bias") if checkpoint.has(base + ".bias") else None
        if not checkpoint.has(base + ".comfy_quant"):
            raise SystemExit(f"{base}: expected a quantised layer (no comfy_quant record)")
        quant = bg.decode_quant_config(checkpoint.get(base + ".comfy_quant"))
        expected = engine.convrot.convrot_group_size(weight.shape[1])
        if quant.get("format") != "int8_tensorwise" or not quant.get("convrot") or int(quant.get("convrot_groupsize", 0)) != expected or weight.dtype != torch.int8:
            raise SystemExit(f"{base}: a quantisation record this tool does not know: {quant}, weight {weight.dtype}")
        scale = checkpoint.get(base + ".weight_scale")
        if scale.shape != (weight.shape[0], 1) or scale.dtype != torch.float32:
            raise SystemExit(f"{base}.weight_scale is {tuple(scale.shape)} {scale.dtype}, expected ({weight.shape[0]}, 1) float32")
        parent_path, _, name = path.rpartition(".")
        parent = block.get_submodule(parent_path) if parent_path else block
        setattr(parent, name, convrot_linear(weight, scale, bias, expected, dtype))
    for name, parameter in list(block.named_parameters()):
        if parameter.is_meta:
            tensor = checkpoint.get(prefix + name)
            parent_path, _, leaf = name.rpartition(".")
            parent = block.get_submodule(parent_path) if parent_path else block
            setattr(parent, leaf, torch.nn.Parameter(tensor.to(dtype), requires_grad=False))
    left = [name for name, p in block.named_parameters() if p.is_meta]
    if left:
        raise SystemExit(f"parameters left without weights: {left}")
    return block.eval()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--ckpts", help="the checkpoints directory (default: ZETHUS_CKPTS_DIR, then the repository's ckpts)")
    parser.add_argument("--grid", type=int, nargs=3, default=[2, 2, 2], metavar=("FRAMES", "ROWS", "COLS"), help="latent cells of the window")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--layers", type=int, default=36, help="blocks to run (a shorter decode is for finding where a mismatch begins; not committed)")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--out", default=str(REPO / "native" / "tests" / "data" / "h3_video_vae_decode_golden.json"))
    args = parser.parse_args()

    path = find_vae_checkpoint(args.ckpts)
    bg.prepare_cpu_environment()
    engine = bg.Engine()
    torch = engine.torch
    torch.set_num_threads(args.threads)
    from models.minimax_h3.components import video_autoencoder as va

    F, R, C = args.grid
    dtype = torch.float32
    checkpoint = bg.Checkpoint(path, torch)
    dim = HEADS * HEAD_DIM
    started = time.time()

    # the latents, the denormalization and the post_quant_conv, as MiniMaxH3VideoVAE.decode and the autoencoder apply them
    generator = torch.Generator().manual_seed(args.seed)
    latents = torch.randn((1, 24, F, R, C), generator=generator, dtype=torch.float32)
    mean = checkpoint.get("latents_mean").float().view(1, -1, 1, 1, 1)
    std = checkpoint.get("latents_std").float().view(1, -1, 1, 1, 1)
    denormalized = latents * std + mean
    post_w = checkpoint.get("post_quant_conv.weight").float()
    post_b = checkpoint.get("post_quant_conv.bias").float()
    convolved = torch.nn.functional.conv3d(denormalized, post_w, post_b)

    # the decoder's forward, line for line (components/video_autoencoder.py, MiniMaxH3VideoViTDecoder3d.forward), one block at a time
    decoder = va.MiniMaxH3VideoViTDecoder3d.__new__(va.MiniMaxH3VideoViTDecoder3d)
    torch.nn.Module.__init__(decoder)
    decoder.patch_size, decoder.patch_size_t, decoder.out_channels, decoder.num_register_tokens = PATCH, PATCH_T, OUT_CHANNELS, REGISTERS
    decoder.rope = va.MiniMaxH3VideoRotaryPosEmbed(int(HEAD_DIM * 0.75), theta=THETA)
    hidden_states = convolved.permute(0, 2, 3, 4, 1).reshape(1, F * R * C, 24)
    embedder_w = checkpoint.get("decoder.x_embedder.weight").float()
    embedder_b = checkpoint.get("decoder.x_embedder.bias").float()
    hidden_states = torch.nn.functional.linear(hidden_states, embedder_w, embedder_b)
    num_patches = hidden_states.shape[1]
    register_tokens = checkpoint.get("decoder.register_tokens").float().expand(1, -1, -1)
    cls_token = torch.zeros_like(hidden_states[:, :1, :])
    hidden_states = torch.cat([hidden_states, register_tokens, cls_token], dim=1)

    grids = [2.0 * (torch.arange(0.5, size, dtype=torch.float32) / size) - 1.0 for size in (F, R, C)]
    position_ids = torch.stack(torch.meshgrid(*grids, indexing="ij"), dim=-1).flatten(0, 2)
    position_ids = position_ids.unsqueeze(0).expand(1, -1, -1)
    suffix_ids = position_ids.new_zeros((1, REGISTERS + 1, 3))
    position_ids = torch.cat([position_ids, suffix_ids], dim=1)
    rotary_emb = decoder.rope(position_ids)

    stages = {"embed": summary(hidden_states[:, :num_patches]), "extras": summary(hidden_states[:, num_patches:])}
    keep = sorted({0, args.layers // 2, args.layers - 1})
    with torch.no_grad():
        for index in range(args.layers):
            block = build_block(engine, va, checkpoint, index, dim, dtype)
            hidden_states = block([hidden_states], rotary_emb)
            del block
            if index in keep:
                stages[f"after_block_{index}"] = summary(hidden_states[:, :num_patches])
            if index % 6 == 5:
                print(f"  block {index} done ({time.time() - started:.0f} s)", flush=True)
        norm_w = checkpoint.get("decoder.norm_out.weight").float()
        norm_b = checkpoint.get("decoder.norm_out.bias").float()
        normed = torch.nn.functional.layer_norm(hidden_states, (dim,), norm_w, norm_b, EPS)
        stages["norm_out"] = summary(normed[:, :num_patches])
        proj_w = checkpoint.get("decoder.proj_out.weight").float()
        proj_b = checkpoint.get("decoder.proj_out.bias").float()
        tokens = torch.nn.functional.linear(normed, proj_w, proj_b)[:, :num_patches, :]
        pixels = decoder.unpatchify(tokens, F, R, C)  # [1, 3, 4F, 16R, 16C]

    manifest = json.loads((REPO / "native" / "manifests" / "h3_fl2va.json").read_text(encoding="utf-8"))
    record = next(c for c in manifest["components"] if c["id"] == "video_vae")
    golden = {
        "schema": SCHEMA,
        "grid": [F, R, C],
        "seed": args.seed,
        "layers": args.layers,
        "dtype": "float32",
        "checkpoint": {k: record[k] for k in ("path", "file_size", "tensor_count", "tensor_table_sha256") if k in record},
        "engine_sources": {rel: bg.sha256_of(bg.ENGINE / rel) for rel in REFERENCE_SOURCES},
        "note": "latents are [frames][rows][cols][24] (cell-major, the denoiser's normalized values); pixels are [frames][height][width][3] as the "
                "decoder leaves them, before the 8-bit conversion; both little-endian float32, base64",
        "latents": b64(latents[0].permute(1, 2, 3, 0)),
        "pixels": b64(pixels[0].permute(1, 2, 3, 0)),
        "pixel_shape": [pixels.shape[2], pixels.shape[3], pixels.shape[4], 3],
        "pixel_summary": summary(pixels),
        "stages": stages,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(golden, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size} bytes) in {time.time() - started:.0f} s; pixels {tuple(pixels.shape)} l2 {golden['pixel_summary']['l2']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

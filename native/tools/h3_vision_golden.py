#!/usr/bin/env python3
# Regenerating this golden needs the reference models under backend/engine, and those import the Python memory manager: the package
# left the tree on 2026-12-20 (handoff Section 2), so this generator runs only from a checkout that still carries it. The golden it
# wrote is committed, and the native tests hold to it.
"""Golden numbers for the Qwen3-VL vision tower of the MiniMax H3 text encoder, taken from the engine's own modules on the CPU.

native/core/src/h3_vision.cpp turns a picture into what the language model is shown of it: the merged visual tokens and the three deep-stack feature maps. The
engine does that in backend/engine/models/minimax_h3/text_encoder.py (`_visual_patches`, then `Qwen3VLVisionModel.forward`) and, around it, `_mrope_positions`
and the token tags. Every piece of the port is held against the engine's own run:

  * `geometry`: the size `_visual_patches` resizes a picture to (a multiple of 32, never under 65536 or over 16777216 pixels) and the patch grid, for a table of sizes.
  * `resize`: `F.interpolate(mode="bicubic", antialias=True)` over small planes, which is what `_visual_patches` resizes with.
  * `patchify`: the reshape and permute that turns two frames into the [patches, 1536] rows the patch embedding reads (merge-block order).
  * `pictures`: a picture from 8-bit RGB (a formula, so the test makes the same one: `procedural_picture`) through the engine's presentation path
    (the Python engine's `_image_tensor` arithmetic, `_qwen_frames`) and `_visual_patches`; recorded as a summary (the sum, the sum of magnitudes, a stride of samples).
  * `pos`, `rope`: the engine's `fast_pos_embed_interpolate` and `rot_pos_emb` over the tiny tower, for several grids.
  * `model`: a TINY tower (4 blocks of width 32, the engine's own `Qwen3VLVisionModel` with seeded bfloat16 weights widened to float32; the file
    `h3_vision_tiny_weights.safetensors` holds those weights in the checkpoint's own key names) over seeded patches: the stream after the patch embedding
    and the position embedding, after the first and the last block, the merged tokens and the deep-stack maps.
  * `mrope`: `_mrope_positions` and the token tags for prompts with no picture, one and two.

No GPU is touched. Run it with the reference engine's interpreter (it needs torch and the engine's own imports):

    <reference python> native/tools/h3_vision_golden.py                       # the committed goldens (tiny tower)
    <reference python> native/tools/h3_vision_golden.py --real OUT.safetensors [--size 480 832] [--dtype float32]   # the REAL tower on a picture (not committed)

The committed pair is native/tests/data/h3_vision_golden.json and native/tests/data/h3_vision_tiny_weights.safetensors. The --real golden needs the checkpoint under
ZETHUS_CKPTS_DIR (or --ckpts) and holds float32 tensors for the card test, which reads it through ZETHUS_VISION_GOLDEN.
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

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import h3_block_golden as bg  # noqa: E402  (the engine loader, the CPU-only environment, the checkpoint reader)

SCHEMA = "zethus.native.h3_vision_golden/1"
REPO = bg.REPO

REFERENCE_SOURCES = (
    "models/minimax_h3/text_encoder.py",
    "models/ideogram4/qwen3_vl_transformers.py",
    "models/ideogram4/qwen3_vl_configuration.py",
)

# The tiny tower: the released tower's structure at a size a repository can hold (the patch is the released 16 x 16 x 2 x 3 = 1536 values).
TINY = dict(depth=4, hidden_size=32, intermediate_size=48, num_heads=2, out_hidden_size=48, num_position_embeddings=144,
            deepstack_visual_indexes=[0, 2, 3], patch_size=16, spatial_merge_size=2, temporal_patch_size=2, in_channels=3, hidden_act="gelu_pytorch_tanh")
PATCH_VALUES = 3 * 2 * 16 * 16

GEOMETRY_SIZES = [(16, 16), (31, 33), (64, 64), (100, 80), (200, 300), (255, 257), (256, 256), (360, 520), (432, 768), (480, 832), (481, 833), (576, 1024),
                  (720, 1280), (1080, 1920), (2000, 3000), (4000, 4000), (5000, 5000), (8192, 64), (64, 8192)]
PICTURE_SIZES = [(256, 256), (200, 300), (360, 520), (432, 768), (480, 832), (720, 1280)]
RESIZE_CASES = [((20, 28), (16, 40)), ((33, 31), (32, 64)), ((50, 40), (32, 48)), ((24, 24), (48, 40)), ((32, 32), (32, 32)), ((70, 45), (35, 90))]
GRIDS = [(2, 4), (4, 6), (6, 2), (14, 10), (12, 12)]
MODEL_GRIDS = [(2, 4), (4, 6)]


def b64(array) -> str:
    return base64.b64encode(np.ascontiguousarray(array, dtype="<f4").tobytes()).decode("ascii")


def procedural_picture(height: int, width: int) -> np.ndarray:
    """An 8-bit RGB picture from integer arithmetic alone, so that the C++ test builds the same one: [height, width, 3]."""
    y = np.arange(height, dtype=np.int64)[:, None, None]
    x = np.arange(width, dtype=np.int64)[None, :, None]
    c = np.arange(3, dtype=np.int64)[None, None, :]
    value = (y * 3 + x * 5 + c * 61 + ((y * x + c * 7) % 23) * 4 + ((y ^ x) & 15) * 5) & 255
    return value.astype(np.uint8)


def sha256_of(path: Path) -> str:
    return bg.sha256_of(path)


def target_size(height: int, width: int, video: bool = False, factor: int = 32):
    """The sizing of `_visual_patches`, as written there (the test of the pictures below holds this copy to the engine's own function)."""
    min_pixels, max_pixels = ((4096, 25165824) if video else (65536, 16777216))
    target_h = max(factor, round(height / factor) * factor)
    target_w = max(factor, round(width / factor) * factor)
    if target_h * target_w > max_pixels:
        scale = math.sqrt((height * width) / max_pixels)
        target_h = max(factor, math.floor(height / scale / factor) * factor)
        target_w = max(factor, math.floor(width / scale / factor) * factor)
    elif target_h * target_w < min_pixels:
        scale = math.sqrt(min_pixels / (height * width))
        target_h = math.ceil(height * scale / factor) * factor
        target_w = math.ceil(width * scale / factor) * factor
    return target_h, target_w


def presentation_frames(torch, rgb8: np.ndarray):
    """The conditioning picture as the engine shows it to the prompt encoder: the Python engine's `_image_tensor` arithmetic (the picture is already the job's size, so the PIL
    resize returns it unchanged), then `pipeline._qwen_frames` over the (3, 1, H, W) video that `encode_conditioning_latents` builds. [1, H, W, 3] in [0, 1]."""
    arr = (torch.from_numpy(rgb8.copy()).float() / 127.5 - 1.0).permute(2, 0, 1)  # (3, H, W)
    video = arr.unsqueeze(1).unsqueeze(0)                                        # (1, 3, 1, H, W)
    four = video.squeeze(0)                                                      # (3, 1, H, W): h3_hybrid._frames_view
    return four.permute(1, 2, 3, 0).add(1.0).mul_(0.5).clamp_(0.0, 1.0)


def stride_summary(tensor, samples: int = 96) -> dict:
    flat = tensor.reshape(-1).double()
    step = max(1, flat.numel() // samples)
    picked = list(range(0, flat.numel(), step))[:samples]
    return {
        "count": int(flat.numel()),
        "sum": float(flat.sum()),
        "abs_sum": float(flat.abs().sum()),
        "sample_step": step,
        "samples": [float(flat[i]) for i in picked],
    }


def run_geometry() -> list:
    out = []
    for height, width in GEOMETRY_SIZES:
        th, tw = target_size(height, width)
        out.append({"height": height, "width": width, "target_h": th, "target_w": tw, "grid_h": th // 16, "grid_w": tw // 16})
    return out


def run_resize(torch) -> list:
    import torch.nn.functional as F

    out = []
    generator = torch.Generator().manual_seed(21)
    for (in_h, in_w), (out_h, out_w) in RESIZE_CASES:
        plane = torch.rand((1, in_h, in_w), generator=generator, dtype=torch.float32)  # one plane: every channel is resized alone
        result = F.interpolate(plane.unsqueeze(0), size=(out_h, out_w), mode="bicubic", align_corners=False, antialias=True)[0]
        out.append({"in": [in_h, in_w], "out": [out_h, out_w], "src": b64(plane.numpy()), "dst": b64(result.numpy())})
    return out


def run_patchify(torch) -> dict:
    gh, gw, merge, patch, temporal = 2, 4, 2, 16, 2
    generator = torch.Generator().manual_seed(33)
    frame = torch.rand((3, gh * patch, gw * patch), generator=generator, dtype=torch.float32)
    images = frame.unsqueeze(0).repeat(2, 1, 1, 1).mul(2.0).sub_(1.0)  # (T, 3, H, W), the repeated frame, scaled as `_visual_patches` does
    patches = images.reshape(1, temporal, 3, gh // merge, merge, patch, gw // merge, merge, patch)
    patches = patches.permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
    flattened = patches.reshape(gh * gw, 3 * temporal * patch * patch)
    return {"grid": [gh, gw], "frame": b64(frame.numpy()), "patches": b64(flattened.numpy())}


def run_pictures(torch, te) -> list:
    out = []
    for height, width in PICTURE_SIZES:
        rgb8 = procedural_picture(height, width)
        frames = presentation_frames(torch, rgb8)
        flattened, grid = te._visual_patches(frames, video=False)
        gh, gw = int(grid[0, 1]), int(grid[0, 2])
        th, tw = target_size(height, width)
        if (gh * 16, gw * 16) != (th, tw):
            raise SystemExit(f"the mirror of the engine's sizing says {th} x {tw} for {height} x {width}; the engine's grid is {gh} x {gw}")
        entry = {"height": height, "width": width, "target_h": th, "target_w": tw, "grid_h": gh, "grid_w": gw}
        entry.update(stride_summary(flattened))
        out.append(entry)
    return out


def build_tiny(engine, seed: int = 5):
    """The engine's `Qwen3VLVisionModel` at the tiny size, with seeded weights that are exactly representable in bfloat16 (so the committed file and this model hold the
    same numbers)."""
    torch = engine.torch
    from models.ideogram4.qwen3_vl_configuration import Qwen3VLVisionConfig
    from models.ideogram4.qwen3_vl_transformers import Qwen3VLVisionModel

    config = Qwen3VLVisionConfig(**TINY)
    model = Qwen3VLVisionModel(config).float().eval()
    generator = torch.Generator().manual_seed(seed)
    for name, parameter in model.named_parameters():
        if name.endswith("norm1.weight") or name.endswith("norm2.weight") or name.endswith("norm.weight"):
            value = 1.0 + 0.1 * torch.randn(parameter.shape, generator=generator)
        elif name.endswith(".bias"):
            value = 0.05 * torch.randn(parameter.shape, generator=generator)
        elif name.endswith("pos_embed.weight"):
            value = 0.5 * torch.randn(parameter.shape, generator=generator)
        elif name.endswith("patch_embed.proj.weight"):
            value = 0.05 * torch.randn(parameter.shape, generator=generator)
        else:
            value = 0.12 * torch.randn(parameter.shape, generator=generator)
        parameter.data = value.bfloat16().float()
    return config, model


def tiny_state(model) -> dict:
    return {"visual." + name: parameter.detach().clone() for name, parameter in model.named_parameters()}


def run_forward_with_taps(torch, model, patches, grid):
    taps = {}
    handles = []

    def first_input(module, args, kwargs):
        taps["embed"] = args[0][0].detach().clone()

    def block_output(index):
        def hook(module, args, kwargs, output):
            taps[f"block{index}"] = output.detach().clone()
        return hook

    handles.append(model.blocks[0].register_forward_pre_hook(first_input, with_kwargs=True))
    for index in (0, len(model.blocks) - 1):
        handles.append(model.blocks[index].register_forward_hook(block_output(index), with_kwargs=True))
    try:
        with torch.no_grad():
            merged, deep = model(patches, grid)
    finally:
        for handle in handles:
            handle.remove()
    taps["merged"] = merged.detach().clone()
    for i, feature in enumerate(deep):
        taps[f"deepstack{i}"] = feature.detach().clone()
    return taps


def run_model(engine, model) -> list:
    torch = engine.torch
    generator = torch.Generator().manual_seed(77)
    out = []
    for gh, gw in MODEL_GRIDS:
        patches = torch.randn((gh * gw, PATCH_VALUES), generator=generator, dtype=torch.float32)
        grid = torch.tensor([[1, gh, gw]], dtype=torch.long)
        taps = run_forward_with_taps(torch, model, patches.clone(), grid)
        entry = {"grid": [gh, gw], "patches": b64(patches.numpy())}
        last = len(model.blocks) - 1
        for key in ("embed", "block0", f"block{last}", "merged", "deepstack0", "deepstack1", "deepstack2"):
            entry[key] = b64(taps[key].numpy())
        out.append(entry)
    return out


def run_pos_rope(torch, model) -> tuple[list, list]:
    pos, rope = [], []
    for gh, gw in GRIDS:
        grid = torch.tensor([[1, gh, gw]], dtype=torch.long)
        with torch.no_grad():
            embeds = model.fast_pos_embed_interpolate(grid)
            angles = model.rot_pos_emb(grid)
        pos.append({"grid": [gh, gw], "embeds": b64(embeds.numpy())})
        rope.append({"grid": [gh, gw], "angles": b64(angles.numpy())})
    return pos, rope


def run_mrope(torch, te) -> list:
    layouts = [
        {"seq": 9, "visuals": []},
        {"seq": 52, "visuals": [{"index": 6, "grid": (10, 14)}]},                       # 35 visual tokens, 11 text tokens after
        {"seq": 40, "visuals": [{"index": 3, "grid": (4, 6)}, {"index": 20, "grid": (8, 4)}]},  # 6 + 8 tokens
        {"seq": 20, "visuals": [{"index": 1, "grid": (6, 4)}]},                         # 6 tokens, then text
        {"seq": 7, "visuals": [{"index": 1, "grid": (2, 4)}]},                          # 2 tokens: ends the sequence 4 tokens after
        {"seq": 80, "visuals": [{"index": 2, "grid": (30, 52)}]},                       # 390 tokens do not fit: the layout is its own (sequence = 2 + 390 + 8)
    ]
    out = []
    for layout in layouts:
        visuals = []
        seq = layout["seq"]
        for v in layout["visuals"]:
            rows, cols = v["grid"][0] // 2, v["grid"][1] // 2
            visuals.append({"index": v["index"], "size": rows * cols,
                            "grid": torch.tensor([[1, v["grid"][0], v["grid"][1]]], dtype=torch.long)})
        if visuals:
            seq = max(seq, visuals[-1]["index"] + visuals[-1]["size"] + 4)
        positions = te._mrope_positions(visuals, seq, "cpu")
        tags = [1] * seq
        for v in visuals:
            start, end = v["index"], v["index"] + v["size"]
            for i in range(max(0, start - 1), min(seq, end + 1)):
                tags[i] = 0
        entry = {"seq": seq, "visuals": [{"index": v["index"], "rows": v["grid"][0, 1].item() // 2, "cols": v["grid"][0, 2].item() // 2} for v in visuals],
                 "tags": tags}
        if positions is None:
            entry["positions"] = [list(range(seq))] * 3
        else:
            entry["positions"] = [[int(p) for p in positions[axis, 0]] for axis in range(3)]
        out.append(entry)
    return out


def write_tiny(engine, out_dir: Path, args) -> dict:
    from safetensors.torch import save_file

    torch = engine.torch
    config, model = build_tiny(engine)
    state = {k: v.bfloat16().contiguous() for k, v in tiny_state(model).items()}
    config_json = json.dumps({"vision_config": {**{k: v for k, v in TINY.items()}, "model_type": "qwen3_vl"}, "text_config": {"hidden_size": TINY["out_hidden_size"]}})
    weights_path = out_dir / "h3_vision_tiny_weights.safetensors"
    save_file(state, str(weights_path), metadata={"config_json": config_json, "schema": SCHEMA})
    print(f"wrote {weights_path} ({weights_path.stat().st_size} bytes)")

    # a check that the widened bfloat16 file and the model agree (they must: the values were rounded before they were used)
    for name, value in state.items():
        assert torch.equal(value.float(), tiny_state(model)[name]), name

    te = __import__("models.minimax_h3.text_encoder", fromlist=["_visual_patches"])
    pos, rope = run_pos_rope(torch, model)
    golden = {
        "schema": SCHEMA,
        "engine_sources": {rel: sha256_of(bg.ENGINE / rel) for rel in REFERENCE_SOURCES},
        "config_json": config_json,
        "note": "floats are little-endian float32, base64; patches are [grid_h * grid_w, 1536] in merge-block order; the tiny tower is run in float32 on weights that are "
                "exactly bfloat16 values",
        "geometry": run_geometry(),
        "resize": run_resize(torch),
        "patchify": run_patchify(torch),
        "pictures": run_pictures(torch, te),
        "pos": pos,
        "rope": rope,
        "model": run_model(engine, model),
        "mrope": run_mrope(torch, te),
    }
    path = out_dir / "h3_vision_golden.json"
    path.write_text(json.dumps(golden, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {path} ({path.stat().st_size} bytes)")
    return golden


def write_real(engine, args) -> None:
    from safetensors.torch import save_file

    torch = engine.torch
    from models.ideogram4.qwen3_vl_configuration import Qwen3VLVisionConfig
    from models.ideogram4.qwen3_vl_transformers import Qwen3VLVisionModel

    root = Path(args.ckpts or os.environ.get("ZETHUS_CKPTS_DIR") or Path.home() / "zethus-ckpts")
    checkpoint_path = root / "encoders" / "Qwen3-VL-32B-Instruct" / "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
    config_path = checkpoint_path.parent / "config.json"
    raw = json.loads(config_path.read_text(encoding="utf-8"))["vision_config"]
    raw["out_hidden_size"] = json.loads(config_path.read_text(encoding="utf-8"))["text_config"]["hidden_size"]
    config = Qwen3VLVisionConfig(**{k: v for k, v in raw.items() if k != "model_type"})
    started = time.time()
    model = Qwen3VLVisionModel(config)
    checkpoint = bg.Checkpoint(checkpoint_path, torch)
    dtype = getattr(torch, args.dtype)
    state = {}
    for name in model.state_dict():
        state[name] = checkpoint.get("visual." + name).to(dtype)
    model.load_state_dict(state, strict=True)
    model = model.to(dtype).eval()
    print(f"the real tower loaded in {time.time() - started:.1f} s ({args.dtype})")

    height, width = args.size
    te = __import__("models.minimax_h3.text_encoder", fromlist=["_visual_patches"])
    rgb8 = procedural_picture(height, width)
    frames = presentation_frames(torch, rgb8)
    patches, grid = te._visual_patches(frames, video=False)
    gh, gw = int(grid[0, 1]), int(grid[0, 2])
    print(f"picture {height} x {width} -> patch grid {gh} x {gw} ({gh * gw} patches, {gh * gw // 4} merged tokens)")
    started = time.time()
    taps = run_forward_with_taps(torch, model, patches.to(torch.float32), grid)
    print(f"the engine's tower ran in {time.time() - started:.1f} s")
    tensors = {"patches": patches.float().contiguous()}
    for key, value in taps.items():
        tensors[key] = value.float().contiguous()
    meta = {"schema": SCHEMA + "/real", "height": height, "width": width, "grid_h": gh, "grid_w": gw, "dtype": args.dtype, "checkpoint": checkpoint_path.name,
            "deepstack_visual_indexes": config.deepstack_visual_indexes, "depth": config.depth}
    out = Path(args.real)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out), metadata={k: json.dumps(v) if not isinstance(v, str) else v for k, v in meta.items()})
    print(f"wrote {out} ({out.stat().st_size} bytes)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--ckpts", help="the checkpoints directory (default: ZETHUS_CKPTS_DIR, then ~/zethus-ckpts)")
    parser.add_argument("--real", metavar="OUT", help="write the REAL tower's golden for a picture to this safetensors file instead of the committed pair")
    parser.add_argument("--size", type=int, nargs=2, default=[480, 832], metavar=("H", "W"))
    parser.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--out-dir", default=str(REPO / "native" / "tests" / "data"))
    args = parser.parse_args()

    bg.prepare_cpu_environment()
    engine = bg.Engine()
    engine.torch.set_num_threads(args.threads)
    started = time.time()
    if args.real:
        write_real(engine, args)
    else:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        write_tiny(engine, out_dir, args)
    print(f"done in {time.time() - started:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())

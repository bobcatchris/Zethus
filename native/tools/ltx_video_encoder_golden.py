#!/usr/bin/env python3
"""Golden tensors for the LTX 2.5 video VAE encoder (pixels to latent), as the engine runs it.

What the encoder is (read from backend/engine/models/ltx2/ltx_core/model/video_vae: video_vae.py, sampling.py, resnet.py,
convolution.py, ops.py, normalization.py, model_configurator.py; the checkpoint's own config says which variant)
  * A causal encoder without timestep conditioning (config: spatial_padding_mode zeros, norm_layer pixel_norm, patch_size 4,
    latent_channels 128, latent_log_var uniform).
  * patchify (a 4 x 4 pixel patch moves into the channels: 3 -> 48), conv_in (48 -> 128), nine down blocks, PixelNorm, SiLU, conv_out
    (1024 -> 129: 128 means and one shared log-variance, which is dropped), then the means are normalised per channel
    ((x - mean-of-means) / std-of-means).
  * Down blocks, in the order they run: res_x(4) at 128 channels; compress_space_res (a 3x3x3 convolution 128 -> 64, the space-to-depth
    (1, 2, 2) of its result: 256 channels, plus the skip connection: the space-to-depth of the input averaged over groups of 2 channels);
    res_x(6); compress_time_res (256 -> 256, space-to-depth (2, 1, 1): 512); res_x(4); compress_all_res (512 -> 128, space-to-depth
    (2, 2, 2): 1024); res_x(2); compress_all_res with multiplier 1 (1024 -> 128, space-to-depth (2, 2, 2): 1024); res_x(2). A res_x block
    is n of: PixelNorm, SiLU, conv, PixelNorm, SiLU, conv, plus the block's input.
  * Every convolution is 3x3x3 with a bias; the temporal axis is causal (padded by repeating the first frame twice, nothing after), and a
    block that halves the frames repeats its first frame once more first; the two spatial axes are padded with zeros.
    F = 8 k + 1 frames, H and W multiples of 32; the latent is (1 + (F - 1) / 8) x H / 32 x W / 32 x 128.

What is the engine's and what is this tool's
  * The encoder, its blocks, the convolutions, PixelNorm, the space-to-depth downsamples, the statistics and patchify are the engine's
    own modules, built from the checkpoint's own config and filled with the checkpoint's own weights. The recorded stage tensors are what
    they produced, taken with forward hooks.
  * The engine's GPU-only fast paths are not used (no device is visible to this process).
  * The input is SEEDED: a smooth random field with seeded noise on it, in [-1, 1] (a labelled test input, not a picture). Tensors are
    stored in the native layout, channels last, one sample: pixels are [frames, height, width, 3], a stage is
    [frames, height, width, channels] and the latent [frames, height, width, 128].
  * The padding is the checkpoint's own (zeros). The engine's worker route builds this encoder with reflect padding instead; the native
    encoder follows the checkpoint, and docs/AMD_LINUX_CELL.md section 2.8 has the measurement of what the difference costs.

Outputs
  --out-dir  where the golden file goes (safetensors), by default Temp/golden/ (not committed)
  --summary  a JSON record that is committed, default native/tests/data/ltx25_video_encoder_golden.json: hashes of the golden file and of
             the weight file's table, tensor statistics, run parameters, digests of the engine sources, the engine's bfloat16-against-
             float32 deviation per stage, and the engine's float32-against-float64 deviation per stage (the noise of the engine's own
             float32 arithmetic, which the float32 bounds of the native tests are built on).

Run this tool with the reference engine's interpreter (it needs torch and the engine's own imports), for example:

    <reference python> native/tools/ltx_video_encoder_golden.py [--frames 9 --height 64 --width 64]
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ltx_block_golden as blk  # noqa: E402  (the engine bring-up and the checkpoint reader this tool shares)

SCHEMA = "zethus.native.ltx_video_encoder_golden/1"
REPO = blk.REPO
ENGINE = blk.ENGINE
SUMMARY_FILE = REPO / "native" / "tests" / "data" / "ltx25_video_encoder_golden.json"
VAE = "models.ltx2.ltx_core.model.video_vae"
COMPONENT = "video_vae"

REFERENCE_SOURCES = (
    "models/ltx2/ltx_core/model/video_vae/video_vae.py",
    "models/ltx2/ltx_core/model/video_vae/sampling.py",
    "models/ltx2/ltx_core/model/video_vae/resnet.py",
    "models/ltx2/ltx_core/model/video_vae/convolution.py",
    "models/ltx2/ltx_core/model/video_vae/ops.py",
    "models/ltx2/ltx_core/model/video_vae/normalization.py",
    "models/ltx2/ltx_core/model/video_vae/model_configurator.py",
    "models/ltx2/ltx_core/model/common/normalization.py",
)

DOWN_BLOCKS = 9
# The tensors the golden carries after the pixels, in the order an encode meets them. Every one is stored as float32, channels last.
STAGES = ("patchify", "conv_in") + tuple(f"d{i}" for i in range(DOWN_BLOCKS)) + ("act", "conv_out", "latent")


def manifest_component() -> dict:
    manifest = json.loads((REPO / "native" / "manifests" / "ltx2_5_distilled.json").read_text(encoding="utf-8"))
    return next(c for c in manifest["components"] if c["id"] == COMPONENT)


def find_component(explicit: str | None) -> Path:
    component = manifest_component()
    root = Path(explicit or os.environ.get("ZETHUS_CKPTS_DIR") or (REPO / "ckpts"))
    for candidate in (root / component["path"], root / Path(component["path"]).name):
        if candidate.is_file():
            return candidate
    raise SystemExit(f"the component '{COMPONENT}' ({component['path']}) is not under {root} (set ZETHUS_CKPTS_DIR or --ckpts)")


def manifest_record() -> dict:
    component = manifest_component()
    keys = ("path", "file_size", "tensor_count", "tensor_table_sha256", "binding_table_sha256", "config_sha256")
    return {key: component[key] for key in keys if key in component}


def engine_digests() -> dict:
    return {rel: blk.sha256_of(ENGINE / rel) for rel in REFERENCE_SOURCES}


# ------------------------------------------------------------------------------------------------------------------ the encoder
def build_encoder(engine, checkpoint, dtype):
    """The engine's VideoEncoder from the checkpoint's own config, with the checkpoint's own weights in `dtype`."""
    torch = engine.torch
    configurator = importlib.import_module(VAE + ".model_configurator")
    config = json.loads(checkpoint.metadata["config"])
    encoder = configurator.VideoEncoderConfigurator.from_config(config)
    state = {}
    for name in encoder.state_dict().keys():
        key = name if name.startswith("per_channel_statistics.") else "encoder." + name
        state[name] = checkpoint.get(key).to(torch.float32)
    encoder.load_state_dict(state, strict=True)
    encoder.requires_grad_(False)
    return encoder.to(dtype).eval(), config["vae"]


def native_layout(tensor):
    """[1, C, F, H, W] -> [F, H, W, C], contiguous: the layout of the native tensors."""
    return tensor.detach()[0].permute(1, 2, 3, 0).contiguous()


class Recorder:
    """Forward hooks on the encoder: the input of conv_in (the patchified pixels), conv_in, every down block, the activation before
    conv_out, conv_out; the encoder's result is added by the caller as "latent"."""

    def __init__(self, encoder, store: dict) -> None:
        self.store, self.handles = store, []
        self.handles.append(encoder.conv_in.register_forward_pre_hook(lambda m, args: store.__setitem__("patchify", native_layout(args[0]))))
        self.handles.append(encoder.conv_in.register_forward_hook(lambda m, args, out: store.__setitem__("conv_in", native_layout(out))))
        for i, block in enumerate(encoder.down_blocks):
            self.handles.append(block.register_forward_hook(lambda m, args, out, i=i: store.__setitem__(f"d{i}", native_layout(out))))
        self.handles.append(encoder.conv_act.register_forward_hook(lambda m, args, out: store.__setitem__("act", native_layout(out))))
        self.handles.append(encoder.conv_out.register_forward_hook(lambda m, args, out: store.__setitem__("conv_out", native_layout(out))))

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()


def run_encoder(engine, encoder, pixels, store: dict) -> None:
    """One encode of `pixels` ([1, 3, F, H, W] in the encoder's dtype), every stage kept in `store`."""
    torch = engine.torch
    recorder = Recorder(encoder, store)
    try:
        with torch.no_grad():
            latent = encoder(pixels)
    finally:
        recorder.close()
    store["latent"] = native_layout(latent)
    missing = [name for name in STAGES if name not in store]
    if missing:
        raise SystemExit(f"the encoder did not report the stages {missing}")


def distances(torch, got: dict, want: dict) -> dict:
    return {name: blk.distance(got[name].to(torch.float64), want[name].to(torch.float64)) for name in STAGES}


def test_pixels(torch, frames: int, height: int, width: int, seed: int):
    """The labelled test input: a seeded smooth random field (a coarse normal grid, trilinearly resampled) with seeded noise on it,
    scaled into [-1, 1]. [1, 3, F, H, W] in float32."""
    generator = torch.Generator().manual_seed(seed)
    coarse = torch.randn((1, 3, max(1, (frames + 3) // 4), max(2, height // 16), max(2, width // 16)), generator=generator, dtype=torch.float32)
    smooth = torch.nn.functional.interpolate(coarse, size=(frames, height, width), mode="trilinear", align_corners=False)
    noise = torch.randn((1, 3, frames, height, width), generator=generator, dtype=torch.float32)
    return (0.6 * smooth + 0.15 * noise).clamp(-1.0, 1.0).contiguous()


# ------------------------------------------------------------------------------------------------------------------------- main
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frames", type=int, default=9, help="frames F (1 + 8 k; default 9: two latent frames)")
    parser.add_argument("--height", type=int, default=64, help="height H in pixels (a multiple of 32; default 64)")
    parser.add_argument("--width", type=int, default=64, help="width W in pixels (a multiple of 32; default 64)")
    parser.add_argument("--seed", type=int, default=20261105)
    parser.add_argument("--skip-bf16", action="store_true", help="skip the engine's bfloat16 pass (and the noise floors it measures)")
    parser.add_argument("--skip-f64", action="store_true", help="skip the float64 pass (and the float32 noise it measures)")
    parser.add_argument("--ckpts", default=None, help="checkpoint root (default ZETHUS_CKPTS_DIR or <repo>/ckpts)")
    parser.add_argument("--out-dir", default=str(REPO / "Temp" / "golden"), help="where the golden file is written")
    parser.add_argument("--summary", default=str(SUMMARY_FILE))
    parser.add_argument("--threads", type=int, default=0, help="CPU threads (0: the interpreter's default)")
    options = parser.parse_args()
    if (options.frames - 1) % 8 != 0 or options.frames < 1 or options.height % 32 != 0 or options.width % 32 != 0 \
            or min(options.height, options.width) < 32:
        raise SystemExit("the video must have 1 + 8 k frames and a height and width that are multiples of 32")

    started = time.time()
    blk.prepare_cpu_environment()
    engine = blk.Engine()
    torch = engine.torch
    if options.threads > 0:
        torch.set_num_threads(options.threads)
    path = find_component(options.ckpts)
    checkpoint = blk.Checkpoint(path, torch)
    full_run = not options.skip_bf16 and not options.skip_f64
    f_, h_, w_ = options.frames, options.height, options.width
    latent_frames = 1 + (f_ - 1) // 8
    print(f"[video encoder golden] pixels {f_} x {h_} x {w_} (x 3 channels) -> latent {latent_frames} x {h_ // 32} x {w_ // 32} (x 128); "
          f"weights {path.name}; threads {torch.get_num_threads()}", flush=True)

    pixels32 = test_pixels(torch, f_, h_, w_, options.seed)

    # ----------------------------------------------------------------------------------------------------- float32
    t0 = time.time()
    encoder, vae_config = build_encoder(engine, checkpoint, torch.float32)
    built = time.time() - t0
    store: dict = {}
    t0 = time.time()
    run_encoder(engine, encoder, pixels32, store)
    print(f"[video encoder golden] float32 encoder: built {built:.1f}s, ran {time.time() - t0:.1f}s; "
          f"latent {tuple(store['latent'].shape)} |x| mean {float(store['latent'].abs().mean()):.4f} max {float(store['latent'].abs().max()):.3f}",
          flush=True)

    # ----------------------------------------------------------------------------------------------------- float64
    f64_noise: dict = {}
    if not options.skip_f64:
        t0 = time.time()
        encoder = encoder.to(torch.float64)
        store64: dict = {}
        run_encoder(engine, encoder, pixels32.to(torch.float64), store64)
        f64_noise = distances(torch, store, store64)
        print(f"[video encoder golden] float64 encoder {time.time() - t0:.1f}s; engine float32 vs float64: latent rel_l2 "
              f"{f64_noise['latent']['rel_l2']:.3e}, worst stage rel_l2 {max(v['rel_l2'] for v in f64_noise.values()):.3e}", flush=True)
        del store64

    # ---------------------------------------------------------------------------------------------------- bfloat16
    floors: dict = {}
    store16: dict = {}
    if not options.skip_bf16:
        t0 = time.time()
        encoder = encoder.to(torch.bfloat16)
        run_encoder(engine, encoder, pixels32.to(torch.bfloat16), store16)
        floors = distances(torch, store16, store)
        print(f"[video encoder golden] bfloat16 encoder {time.time() - t0:.1f}s; engine bf16 vs f32: latent rel_l2 "
              f"{floors['latent']['rel_l2']:.3e}, worst stage rel_l2 {max(v['rel_l2'] for v in floors.values()):.3e}", flush=True)
    del encoder

    # ---------------------------------------------------------------------------------------------------- the golden file
    tensors = {"pixels": pixels32[0].permute(1, 2, 3, 0).contiguous()}
    for name in STAGES:
        tensors[name] = store[name].to(torch.float32).contiguous()
    if store16:
        tensors["latent_bf16"] = store16["latent"].to(torch.bfloat16).contiguous()
    name = f"ltx25_video_encoder_f{f_}_h{h_}_w{w_}"
    out_path = Path(options.out_dir) / (name + ".safetensors")
    from safetensors.torch import save_file

    out_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {"schema": SCHEMA, "frames": str(f_), "height": str(h_), "width": str(w_), "seed": str(options.seed),
                "weights": "bfloat16 checkpoint, encoded in float32", "layout": "channels last, one sample"}
    save_file(tensors, str(out_path), metadata=metadata)
    print(f"[video encoder golden] wrote {out_path} ({out_path.stat().st_size / 1e6:.1f} MB, {len(tensors)} tensors)", flush=True)

    summary = {
        "golden_file": {"name": out_path.name, "bytes": out_path.stat().st_size, "sha256": blk.sha256_of(out_path)},
        "params": {"frames": f_, "height": h_, "width": w_, "latent_frames": latent_frames, "latent_height": h_ // 32,
                   "latent_width": w_ // 32, "latent_channels": 128, "seed": options.seed, "threads": torch.get_num_threads(),
                   "input": "seeded smooth random field with seeded noise, in [-1, 1] (a labelled test input, not a picture)",
                   "stages": list(STAGES), "encoder_blocks": vae_config.get("encoder_blocks"),
                   "spatial_padding_mode": vae_config.get("spatial_padding_mode"), "latent_log_var": vae_config.get("latent_log_var"),
                   "patch_size": vae_config.get("patch_size"), "norm_layer": vae_config.get("norm_layer")},
        "tensors": {key: blk.stats(value) for key, value in tensors.items() if not key.endswith("_bf16")},
        "engine_bf16_vs_f32": floors,
        "engine_f32_vs_f64": f64_noise,
        "seconds_last_run": round(time.time() - started, 1),
    }
    if full_run or options.summary != str(SUMMARY_FILE):
        reference = {"engine_sources": engine_digests(), "manifest": manifest_record()}
        out = Path(options.summary)
        out.parent.mkdir(parents=True, exist_ok=True)
        existing = {}
        if out.is_file():
            try:
                existing = json.loads(out.read_text(encoding="utf-8")).get("goldens", {})
            except json.JSONDecodeError:
                existing = {}
        existing[name] = summary  # several sizes can share one summary
        out.write_text(json.dumps({"schema": SCHEMA, "reference": reference, "goldens": existing}, indent=2) + "\n", encoding="utf-8")
        print(f"[video encoder golden] wrote {out}", flush=True)
    else:
        print("[video encoder golden] smoke run: no summary written", flush=True)
    print(f"[video encoder golden] done in {time.time() - started:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

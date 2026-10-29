#!/usr/bin/env python3
"""Golden tensors for the LTX 2.5 video VAE decoder (latent to pixels), as the engine runs it.

What the decoder is (read from backend/engine/models/ltx2/ltx_core/model/video_vae: video_vae.py, sampling.py, resnet.py,
convolution.py, ops.py, normalization.py, model_configurator.py; the checkpoint's own config says which variant)
  * A non-causal decoder without timestep conditioning or noise injection (config: causal_decoder false, timestep_conditioning
    false, spatial_padding_mode zeros, norm_layer pixel_norm, patch_size 4, decoder_base_channels 128, latent_channels 128).
  * un_normalize (x * std-of-means + mean-of-means per channel), conv_in (128 -> 1024), nine up blocks, PixelNorm, SiLU, conv_out
    (128 -> 48), then unpatchify (48 = 3 x 4 x 4 channels back into a 4 x 4 pixel patch).
  * Up blocks, in the order they run: res_x(2) at 1024 channels; compress_all (a 3x3x3 convolution 1024 -> 4096, then the pixel
    shuffle (2, 2, 2) with the first frame dropped: 512 channels); res_x(2); compress_all with multiplier 1 (512 -> 4096 -> 512);
    res_x(4); compress_time (512 -> 512, shuffle (2, 1, 1), first frame dropped: 256); res_x(6); compress_space (256 -> 512, shuffle
    (1, 2, 2): 128); res_x(4). A res_x block is n of: PixelNorm, SiLU, conv, PixelNorm, SiLU, conv, plus the block's input.
  * Every convolution is 3x3x3 with a bias; the temporal axis is padded by repeating the first and the last frame (non-causal), the two
    spatial axes with zeros. F = 8 (F' - 1) + 1 frames, 32 x the latent's height and width in pixels.

What is the engine's and what is this tool's
  * The decoder, its blocks, the convolutions, PixelNorm, the pixel shuffles, the statistics and unpatchify are the engine's own modules,
    built from the checkpoint's own config and filled with the checkpoint's own weights. The recorded stage tensors are what they
    produced, taken with forward hooks.
  * The engine's GPU-only fast paths are not used (no device is visible to this process).
  * The input is a SEEDED latent (normal, standard deviation 1, which is what the per-channel statistics of the checkpoint expect): a
    labelled test input, not the result of a sampler run. Tensors are stored in the native layout, channels last, one sample: a stage is
    [frames, height, width, channels] and the latent [frames, height, width, 128].

Outputs
  --out-dir  where the golden file goes (safetensors), by default Temp/golden/ (not committed)
  --summary  a JSON record that is committed, default native/tests/data/ltx25_video_vae_golden.json: hashes of the golden file and of
             the weight file's table, tensor statistics, run parameters, digests of the engine sources, the engine's bfloat16-against-
             float32 deviation per stage, and the engine's float32-against-float64 deviation per stage (the noise of the engine's own
             float32 arithmetic, which the float32 bounds of the native tests are built on).

Run this tool with the reference engine's interpreter (it needs torch and the engine's own imports), for example:

    <reference python> native/tools/ltx_video_vae_golden.py [--frames 2 --height 2 --width 2]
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

SCHEMA = "zethus.native.ltx_video_vae_golden/1"
REPO = blk.REPO
ENGINE = blk.ENGINE
SUMMARY_FILE = REPO / "native" / "tests" / "data" / "ltx25_video_vae_golden.json"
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

UP_BLOCKS = 9
# The tensors the golden carries after the latent, in the order a decode meets them. Every one is stored as float32, channels last.
STAGES = ("unnorm", "conv_in") + tuple(f"u{i}" for i in range(UP_BLOCKS)) + ("act", "conv_out", "final")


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


# ------------------------------------------------------------------------------------------------------------------ the decoder
def build_decoder(engine, checkpoint, dtype):
    """The engine's VideoDecoder from the checkpoint's own config, with the checkpoint's own weights in `dtype`."""
    torch = engine.torch
    configurator = importlib.import_module(VAE + ".model_configurator")
    config = json.loads(checkpoint.metadata["config"])
    decoder = configurator.VideoDecoderConfigurator.from_config(config)
    state = {}
    for name in decoder.state_dict().keys():
        key = name if name.startswith("per_channel_statistics.") else "decoder." + name
        state[name] = checkpoint.get(key).to(torch.float32)
    decoder.load_state_dict(state, strict=True)
    decoder.requires_grad_(False)
    return decoder.to(dtype).eval(), config["vae"]


def native_layout(tensor):
    """[1, C, F, H, W] -> [F, H, W, C], contiguous: the layout of the native tensors."""
    return tensor.detach()[0].permute(1, 2, 3, 0).contiguous()


class Recorder:
    """Forward hooks on the decoder: the input of conv_in (the un-normalised latent), conv_in, every up block, the activation before
    conv_out, conv_out; the decoder's result is added by the caller as "final"."""

    def __init__(self, decoder, store: dict) -> None:
        self.store, self.handles = store, []
        self.handles.append(decoder.conv_in.register_forward_pre_hook(lambda m, args: store.__setitem__("unnorm", native_layout(args[0]))))
        self.handles.append(decoder.conv_in.register_forward_hook(lambda m, args, out: store.__setitem__("conv_in", native_layout(out))))
        for i, block in enumerate(decoder.up_blocks):
            self.handles.append(block.register_forward_hook(lambda m, args, out, i=i: store.__setitem__(f"u{i}", native_layout(out))))
        self.handles.append(decoder.conv_act.register_forward_hook(lambda m, args, out: store.__setitem__("act", native_layout(out))))
        self.handles.append(decoder.conv_out.register_forward_hook(lambda m, args, out: store.__setitem__("conv_out", native_layout(out))))

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()


def run_decoder(engine, decoder, latent, store: dict) -> None:
    """One decode of `latent` ([1, 128, F', H', W'] in the decoder's dtype), every stage kept in `store`."""
    torch = engine.torch
    recorder = Recorder(decoder, store)
    try:
        with torch.no_grad():
            final = decoder(latent)
    finally:
        recorder.close()
    store["final"] = native_layout(final)
    missing = [name for name in STAGES if name not in store]
    if missing:
        raise SystemExit(f"the decoder did not report the stages {missing}")


def distances(torch, got: dict, want: dict) -> dict:
    return {name: blk.distance(got[name].to(torch.float64), want[name].to(torch.float64)) for name in STAGES}


# ------------------------------------------------------------------------------------------------------------------------- main
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frames", type=int, default=2, help="latent frames F' (default 2: 9 frames of video)")
    parser.add_argument("--height", type=int, default=2, help="latent height H' (default 2: 64 pixels)")
    parser.add_argument("--width", type=int, default=2, help="latent width W' (default 2: 64 pixels)")
    parser.add_argument("--seed", type=int, default=20261028)
    parser.add_argument("--skip-bf16", action="store_true", help="skip the engine's bfloat16 pass (and the noise floors it measures)")
    parser.add_argument("--skip-f64", action="store_true", help="skip the float64 pass (and the float32 noise it measures)")
    parser.add_argument("--ckpts", default=None, help="checkpoint root (default ZETHUS_CKPTS_DIR or <repo>/ckpts)")
    parser.add_argument("--out-dir", default=str(REPO / "Temp" / "golden"), help="where the golden file is written")
    parser.add_argument("--summary", default=str(SUMMARY_FILE))
    parser.add_argument("--threads", type=int, default=0, help="CPU threads (0: the interpreter's default)")
    options = parser.parse_args()
    if min(options.frames, options.height, options.width) < 1:
        raise SystemExit("the latent's extents must be at least 1")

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
    print(f"[video vae golden] latent {f_} x {h_} x {w_} (x 128 channels) -> {8 * (f_ - 1) + 1} x {32 * h_} x {32 * w_} pixels; "
          f"weights {path.name}; threads {torch.get_num_threads()}", flush=True)

    generator = torch.Generator().manual_seed(options.seed)
    latent32 = torch.randn((1, 128, f_, h_, w_), generator=generator, dtype=torch.float32)

    # ----------------------------------------------------------------------------------------------------- float32
    t0 = time.time()
    decoder, vae_config = build_decoder(engine, checkpoint, torch.float32)
    built = time.time() - t0
    store: dict = {}
    t0 = time.time()
    run_decoder(engine, decoder, latent32, store)
    print(f"[video vae golden] float32 decoder: built {built:.1f}s, ran {time.time() - t0:.1f}s; "
          f"final {tuple(store['final'].shape)} |x| mean {float(store['final'].abs().mean()):.4f} max {float(store['final'].abs().max()):.3f}",
          flush=True)

    # ----------------------------------------------------------------------------------------------------- float64
    f64_noise: dict = {}
    if not options.skip_f64:
        t0 = time.time()
        decoder = decoder.to(torch.float64)
        store64: dict = {}
        run_decoder(engine, decoder, latent32.to(torch.float64), store64)
        f64_noise = distances(torch, store, store64)
        print(f"[video vae golden] float64 decoder {time.time() - t0:.1f}s; engine float32 vs float64: final rel_l2 "
              f"{f64_noise['final']['rel_l2']:.3e}, worst stage rel_l2 {max(v['rel_l2'] for v in f64_noise.values()):.3e}", flush=True)
        del store64

    # ---------------------------------------------------------------------------------------------------- bfloat16
    floors: dict = {}
    store16: dict = {}
    if not options.skip_bf16:
        t0 = time.time()
        decoder = decoder.to(torch.bfloat16)
        run_decoder(engine, decoder, latent32.to(torch.bfloat16), store16)
        floors = distances(torch, store16, store)
        print(f"[video vae golden] bfloat16 decoder {time.time() - t0:.1f}s; engine bf16 vs f32: final rel_l2 "
              f"{floors['final']['rel_l2']:.3e}, worst stage rel_l2 {max(v['rel_l2'] for v in floors.values()):.3e}", flush=True)
    del decoder

    # ---------------------------------------------------------------------------------------------------- the golden file
    tensors = {"latent": latent32[0].permute(1, 2, 3, 0).contiguous()}
    for name in STAGES:
        tensors[name] = store[name].to(torch.float32).contiguous()
    if store16:
        tensors["final_bf16"] = store16["final"].to(torch.bfloat16).contiguous()
    name = f"ltx25_video_vae_f{f_}_h{h_}_w{w_}"
    out_path = Path(options.out_dir) / (name + ".safetensors")
    from safetensors.torch import save_file

    out_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {"schema": SCHEMA, "latent_frames": str(f_), "latent_height": str(h_), "latent_width": str(w_), "seed": str(options.seed),
                "weights": "bfloat16 checkpoint, decoded to float32", "layout": "channels last, one sample"}
    save_file(tensors, str(out_path), metadata=metadata)
    print(f"[video vae golden] wrote {out_path} ({out_path.stat().st_size / 1e6:.1f} MB, {len(tensors)} tensors)", flush=True)

    summary = {
        "golden_file": {"name": out_path.name, "bytes": out_path.stat().st_size, "sha256": blk.sha256_of(out_path)},
        "params": {"latent_frames": f_, "latent_height": h_, "latent_width": w_, "latent_channels": 128, "seed": options.seed,
                   "frames": 8 * (f_ - 1) + 1, "height": 32 * h_, "width": 32 * w_, "threads": torch.get_num_threads(),
                   "input": "seeded normal latent, standard deviation 1 (a labelled test input, not a sampler result)",
                   "stages": list(STAGES), "decoder_blocks": vae_config["decoder_blocks"],
                   "spatial_padding_mode": vae_config.get("spatial_padding_mode"), "causal_decoder": vae_config.get("causal_decoder"),
                   "timestep_conditioning": vae_config.get("timestep_conditioning"), "patch_size": vae_config.get("patch_size"),
                   "norm_layer": vae_config.get("norm_layer"), "decoder_base_channels": vae_config.get("decoder_base_channels")},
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
        existing[name] = summary  # several latent sizes can share one summary
        out.write_text(json.dumps({"schema": SCHEMA, "reference": reference, "goldens": existing}, indent=2) + "\n", encoding="utf-8")
        print(f"[video vae golden] wrote {out}", flush=True)
    else:
        print("[video vae golden] smoke run: no summary written", flush=True)
    print(f"[video vae golden] done in {time.time() - started:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

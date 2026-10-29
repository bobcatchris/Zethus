#!/usr/bin/env python3
"""Golden tensors for the LTX 2.5 audio VAE decoder (latent to mel spectrogram), as the engine runs it.

What the decoder is (read from backend/engine/models/ltx2/ltx_core/model/audio_vae: audio_vae.py, causal_conv_2d.py, resnet.py,
upsample.py, ops.py, causality_axis.py, model_configurator.py, and ltx_core/components/patchifiers.py; the checkpoint's own config says
which variant)
  * A causal 2D convolutional decoder over (time, mel bins) without attention or timestep conditioning (ddconfig: z_channels 8, ch 128,
    ch_mult 1/2/4, num_res_blocks 2, norm_type pixel, causality_axis height, mid_block_add_attention false, attn_resolutions empty).
  * The latent is [1, 8, F', 16] (channels, time, mel positions). It is patchified to F' tokens of 128 values (token index c * 16 + f),
    un-normalised (x * std-of-means + mean-of-means per token channel), and put back to [1, 8, F', 16]. Then conv_in (8 -> 512), two
    residual blocks (the middle), three levels from the widest (512, 256, 128 channels) of three residual blocks each (the first of a level
    carries a 1x1 shortcut when the channel count changes) with an upsample after the first two levels (nearest-neighbour x2 on time and
    mel, a 3x3 convolution, the first time row dropped), PixelNorm, SiLU, conv_out (128 -> 2). The result is cropped, then zero padded, to
    max(4 F' - 3, 1) rows of 64 mel bins.
  * Every convolution is causal along time (a 3x3 kernel pads two rows of zeros on the past side and none on the other, one zero on each
    side of the mel axis); a 1x1 convolution pads nothing. A residual block is shortcut(x) + conv2(silu(norm(conv1(silu(norm(x)))))).

What is the engine's and what is this tool's
  * The decoder, its blocks, the convolutions, PixelNorm, the upsample, the statistics and the patchifier are the engine's own modules,
    built from the checkpoint's own config and filled with the checkpoint's own weights. The recorded stage tensors are what they
    produced, taken with forward hooks.
  * The engine's GPU-only fast paths are not used (no device is visible to this process).
  * The input is a SEEDED latent (normal, standard deviation 1, which is what the per-channel statistics of the checkpoint expect): a
    labelled test input, not the result of a sampler run. Tensors are stored in the native layout, channels last, one sample: a stage is
    [time, mel, channels]; the latent is stored as the F' tokens the native decoder takes, [F', 128], token index c * 16 + f.

Outputs
  --out-dir  where the golden file goes (safetensors), by default Temp/golden/ (not committed)
  --summary  a JSON record that is committed, default native/tests/data/ltx25_audio_vae_golden.json: hashes of the golden file and of
             the weight file's table, tensor statistics, run parameters, digests of the engine sources, the engine's bfloat16-against-
             float32 deviation per stage, and the engine's float32-against-float64 deviation per stage (the noise of the engine's own
             float32 arithmetic, which the float32 bounds of the native tests are built on).

Run this tool with the reference engine's interpreter (it needs torch and the engine's own imports), for example:

    <reference python> native/tools/ltx_audio_vae_golden.py [--frames 6]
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

SCHEMA = "zethus.native.ltx_audio_vae_golden/1"
REPO = blk.REPO
ENGINE = blk.ENGINE
SUMMARY_FILE = REPO / "native" / "tests" / "data" / "ltx25_audio_vae_golden.json"
VAE = "models.ltx2.ltx_core.model.audio_vae"
COMPONENT = "audio_vae"

REFERENCE_SOURCES = (
    "models/ltx2/ltx_core/model/audio_vae/audio_vae.py",
    "models/ltx2/ltx_core/model/audio_vae/causal_conv_2d.py",
    "models/ltx2/ltx_core/model/audio_vae/resnet.py",
    "models/ltx2/ltx_core/model/audio_vae/upsample.py",
    "models/ltx2/ltx_core/model/audio_vae/ops.py",
    "models/ltx2/ltx_core/model/audio_vae/causality_axis.py",
    "models/ltx2/ltx_core/model/audio_vae/model_configurator.py",
    "models/ltx2/ltx_core/model/common/normalization.py",
    "models/ltx2/ltx_core/components/patchifiers.py",
)

# The keys of the checkpoint's decoder configuration this tool records (the rest of the config is not copied into the summary).
DDCONFIG_KEYS = ("ch", "out_ch", "ch_mult", "num_res_blocks", "z_channels", "resolution", "norm_type", "causality_axis",
                 "mid_block_add_attention", "attn_resolutions", "mel_bins", "dropout")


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
    """The engine's AudioDecoder from the checkpoint's own config, with the checkpoint's own weights in `dtype`."""
    torch = engine.torch
    configurator = importlib.import_module(VAE + ".model_configurator")
    config = json.loads(checkpoint.metadata["config"])
    decoder = configurator.AudioDecoderConfigurator.from_config(config)
    state = {}
    for name in decoder.state_dict().keys():
        key = "audio_vae." + (name if name.startswith("per_channel_statistics.") else "decoder." + name)
        state[name] = checkpoint.get(key).to(torch.float32)
    decoder.load_state_dict(state, strict=True)
    decoder.requires_grad_(False)
    ddconfig = config["audio_vae"]["model"]["params"]["ddconfig"]
    return decoder.to(dtype).eval(), {key: ddconfig[key] for key in DDCONFIG_KEYS if key in ddconfig}


def stage_names(decoder) -> tuple:
    """The tensors the golden carries after the latent, in the order a decode meets them (every one float32, channels last)."""
    names = ["unnorm", "conv_in", "mid_1", "mid_2"]
    for level in reversed(range(decoder.num_resolutions)):
        names += [f"up{level}_{i}" for i in range(len(decoder.up[level].block))]
        if level != 0 and hasattr(decoder.up[level], "upsample"):
            names.append(f"up{level}_up")
    names += ["act", "conv_out", "final"]
    return tuple(names)


def native_layout(tensor):
    """[1, C, T, F] -> [T, F, C], contiguous: the layout of the native tensors."""
    return tensor.detach()[0].permute(1, 2, 0).contiguous()


class Recorder:
    """Forward hooks on the decoder: the input of conv_in (the un-normalised latent), conv_in, the two middle blocks, every residual block
    and upsample of every level, the activation before conv_out, conv_out; the decoder's result is added by the caller as "final"."""

    def __init__(self, decoder, store: dict) -> None:
        self.handles = []

        def keep(name):
            return lambda module, args, out: store.__setitem__(name, native_layout(out))

        self.handles.append(decoder.conv_in.register_forward_pre_hook(lambda module, args: store.__setitem__("unnorm", native_layout(args[0]))))
        self.handles.append(decoder.conv_in.register_forward_hook(keep("conv_in")))
        self.handles.append(decoder.mid.block_1.register_forward_hook(keep("mid_1")))
        self.handles.append(decoder.mid.block_2.register_forward_hook(keep("mid_2")))
        for level in reversed(range(decoder.num_resolutions)):
            stage = decoder.up[level]
            for i, block in enumerate(stage.block):
                self.handles.append(block.register_forward_hook(keep(f"up{level}_{i}")))
            if level != 0 and hasattr(stage, "upsample"):
                self.handles.append(stage.upsample.register_forward_hook(keep(f"up{level}_up")))
        self.handles.append(decoder.non_linearity.register_forward_hook(keep("act")))
        self.handles.append(decoder.conv_out.register_forward_hook(keep("conv_out")))

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()


def run_decoder(engine, decoder, latent, store: dict, stages: tuple) -> None:
    """One decode of `latent` ([1, 8, F', 16] in the decoder's dtype), every stage kept in `store`."""
    torch = engine.torch
    recorder = Recorder(decoder, store)
    try:
        with torch.no_grad():
            final = decoder(latent)
    finally:
        recorder.close()
    store["final"] = native_layout(final)
    missing = [name for name in stages if name not in store]
    if missing:
        raise SystemExit(f"the decoder did not report the stages {missing}")


def distances(torch, got: dict, want: dict, stages: tuple) -> dict:
    return {name: blk.distance(got[name].to(torch.float64), want[name].to(torch.float64)) for name in stages}


# ------------------------------------------------------------------------------------------------------------------------- main
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frames", type=int, default=6, help="latent frames F' (default 6: 21 spectrogram rows)")
    parser.add_argument("--seed", type=int, default=20261028)
    parser.add_argument("--skip-bf16", action="store_true", help="skip the engine's bfloat16 pass (and the noise floors it measures)")
    parser.add_argument("--skip-f64", action="store_true", help="skip the float64 pass (and the float32 noise it measures)")
    parser.add_argument("--ckpts", default=None, help="checkpoint root (default ZETHUS_CKPTS_DIR or <repo>/ckpts)")
    parser.add_argument("--out-dir", default=str(REPO / "Temp" / "golden"), help="where the golden file is written")
    parser.add_argument("--summary", default=str(SUMMARY_FILE))
    parser.add_argument("--threads", type=int, default=0, help="CPU threads (0: the interpreter's default)")
    options = parser.parse_args()
    if options.frames < 1:
        raise SystemExit("the latent needs at least one frame")

    started = time.time()
    blk.prepare_cpu_environment()
    engine = blk.Engine()
    torch = engine.torch
    if options.threads > 0:
        torch.set_num_threads(options.threads)
    path = find_component(options.ckpts)
    checkpoint = blk.Checkpoint(path, torch)
    full_run = not options.skip_bf16 and not options.skip_f64
    frames = options.frames

    # ----------------------------------------------------------------------------------------------------- float32
    t0 = time.time()
    decoder, ddconfig = build_decoder(engine, checkpoint, torch.float32)
    built = time.time() - t0
    stages = stage_names(decoder)
    channels = int(ddconfig.get("z_channels", 8))
    token_width = int(decoder.per_channel_statistics.get_buffer("std-of-means").numel())
    bins = token_width // channels
    rows = max(4 * frames - 3, 1)
    mel_bins = int(ddconfig.get("mel_bins", 64))
    print(f"[audio vae golden] latent {frames} frames x {bins} mel positions x {channels} channels ({token_width} per token) -> "
          f"{rows} rows x {mel_bins} mel bins; weights {path.name}; threads {torch.get_num_threads()}; {len(stages)} stages", flush=True)

    generator = torch.Generator().manual_seed(options.seed)
    latent32 = torch.randn((1, channels, frames, bins), generator=generator, dtype=torch.float32)

    store: dict = {}
    t0 = time.time()
    run_decoder(engine, decoder, latent32, store, stages)
    print(f"[audio vae golden] float32 decoder: built {built:.1f}s, ran {time.time() - t0:.1f}s; "
          f"final {tuple(store['final'].shape)} |x| mean {float(store['final'].abs().mean()):.4f} max {float(store['final'].abs().max()):.3f}",
          flush=True)

    # ----------------------------------------------------------------------------------------------------- float64
    f64_noise: dict = {}
    if not options.skip_f64:
        t0 = time.time()
        decoder = decoder.to(torch.float64)
        store64: dict = {}
        run_decoder(engine, decoder, latent32.to(torch.float64), store64, stages)
        f64_noise = distances(torch, store, store64, stages)
        print(f"[audio vae golden] float64 decoder {time.time() - t0:.1f}s; engine float32 vs float64: final rel_l2 "
              f"{f64_noise['final']['rel_l2']:.3e}, worst stage rel_l2 {max(v['rel_l2'] for v in f64_noise.values()):.3e}", flush=True)
        del store64

    # ---------------------------------------------------------------------------------------------------- bfloat16
    floors: dict = {}
    store16: dict = {}
    if not options.skip_bf16:
        t0 = time.time()
        decoder = decoder.to(torch.bfloat16)
        run_decoder(engine, decoder, latent32.to(torch.bfloat16), store16, stages)
        floors = distances(torch, store16, store, stages)
        print(f"[audio vae golden] bfloat16 decoder {time.time() - t0:.1f}s; engine bf16 vs f32: final rel_l2 "
              f"{floors['final']['rel_l2']:.3e}, worst stage rel_l2 {max(v['rel_l2'] for v in floors.values()):.3e}", flush=True)
    del decoder

    # ---------------------------------------------------------------------------------------------------- the golden file
    # the tokens the native decoder takes: "b c t f -> b t (c f)"
    tokens = latent32[0].permute(1, 0, 2).reshape(frames, channels * bins).contiguous()
    tensors = {"latent": tokens}
    for name in stages:
        tensors[name] = store[name].to(torch.float32).contiguous()
    if store16:
        tensors["final_bf16"] = store16["final"].to(torch.bfloat16).contiguous()
    name = f"ltx25_audio_vae_t{frames}"
    out_path = Path(options.out_dir) / (name + ".safetensors")
    from safetensors.torch import save_file

    out_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {"schema": SCHEMA, "latent_frames": str(frames), "latent_channels": str(channels), "latent_bins": str(bins),
                "seed": str(options.seed), "weights": "bfloat16 checkpoint, decoded to float32",
                "layout": "channels last, one sample; the latent is [frames, channels * bins] tokens, token index c * bins + f"}
    save_file(tensors, str(out_path), metadata=metadata)
    print(f"[audio vae golden] wrote {out_path} ({out_path.stat().st_size / 1e6:.2f} MB, {len(tensors)} tensors)", flush=True)

    summary = {
        "golden_file": {"name": out_path.name, "bytes": out_path.stat().st_size, "sha256": blk.sha256_of(out_path)},
        "params": {"latent_frames": frames, "latent_channels": channels, "latent_bins": bins, "token_width": token_width,
                   "seed": options.seed, "rows": rows, "mel_bins": mel_bins, "threads": torch.get_num_threads(),
                   "input": "seeded normal latent, standard deviation 1 (a labelled test input, not a sampler result)",
                   "stages": list(stages), "ddconfig": ddconfig},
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
        existing[name] = summary  # several latent lengths can share one summary
        out.write_text(json.dumps({"schema": SCHEMA, "reference": reference, "goldens": existing}, indent=2) + "\n", encoding="utf-8")
        print(f"[audio vae golden] wrote {out}", flush=True)
    else:
        print("[audio vae golden] smoke run: no summary written", flush=True)
    print(f"[audio vae golden] done in {time.time() - started:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

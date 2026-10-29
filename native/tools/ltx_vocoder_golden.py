#!/usr/bin/env python3
"""Golden tensors for the LTX 2.5 vocoder (mel spectrogram to 48 kHz stereo waveform), as the engine runs it.

What the vocoder is (read from backend/engine/models/ltx2/ltx_core/model/audio_vae: vocoder.py and
model_configurator.py; the checkpoint's own embedded config says which variant)
  * VocoderWithBWE: a BigVGAN generator turns the mel (stereo, [1, 2, T, 64]; channels rearranged to
    channel = channel * bins + bin, 128 in) into a 16 kHz waveform, a causal mel STFT of that waveform
    (512-tap DFT x hann bases, hop 80, left pad 432, the checkpoint's mel basis, log of the clamped
    projection) feeds a second BigVGAN that predicts a residual at 48 kHz, and a hann-windowed sinc
    resampler (x3, computed at construction, not stored) carries the base waveform as the skip
    connection. The output is clamp(residual + skip, -1, 1) trimmed to three times the base length.
  * A BigVGAN stage is a transposed convolution (padding (kernel - stride) / 2, channels halved) followed
    by three AMP residual blocks in parallel (kernels 3, 7, 11; each block is three pairs of
    Activation1d -> dilated convolution -> Activation1d -> convolution with a residual per pair) whose
    outputs are averaged; then one more Activation1d and a 7-tap convolution to 2 channels, clamped.
    Activation1d is UpSample1d (replicate pad, transposed convolution, crop) -> SnakeBeta -> DownSample1d
    (a replicate-padded low-pass convolution at stride 2), all with the filters the checkpoint stores.
  * The base generator is 1536 channels wide with rates [5, 2, 2, 2, 2, 2] (x160); the bandwidth
    extension generator is 512 wide with rates [6, 5, 2, 2, 2] (x240) and no final activation.

What is the engine's and what is this tool's
  * The vocoder, its generators, the STFT and the resampler are the engine's own modules, built from the
    checkpoint's own config and filled with the checkpoint's own weights. The recorded tensors are what
    they produced, taken with forward hooks.
  * The engine's GPU-only fast paths are not used (no device is visible to this process).
  * The input is a SEEDED mel (normal, standard deviation 1): a labelled test input, not a decoder result.
    Tensors are stored in the native layout, channels last, one sample: the mel is [T, 64, 2], the base
    waveform [samples, 2], the log-mel the second generator consumes is [frames, 128] with
    channel = channel * 64 + bin, the final waveform [samples, 2].

Outputs
  --out-dir  where the golden file goes (safetensors), by default Temp/golden/ (not committed)
  --summary  a JSON record that is committed, default native/tests/data/ltx25_vocoder_golden.json: hashes
             of the golden file and of the weight file's table, tensor statistics, run parameters, digests
             of the engine sources, the engine's bfloat16-against-float32 deviation per stage and the
             engine's float32-against-float64 deviation per stage (the noise of the engine's own float32
             arithmetic, which the float32 bounds of the native tests are built on).

Run this tool with the reference engine's interpreter (it needs torch and the engine's own imports), for
example:

    <reference python> native/tools/ltx_vocoder_golden.py [--frames 9]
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

SCHEMA = "zethus.native.ltx_vocoder_golden/1"
REPO = blk.REPO
ENGINE = blk.ENGINE
SUMMARY_FILE = REPO / "native" / "tests" / "data" / "ltx25_vocoder_golden.json"
VAE = "models.ltx2.ltx_core.model.audio_vae"
COMPONENT = "vocoder"
STAGES = ("base", "log_mel", "final")

REFERENCE_SOURCES = (
    "models/ltx2/ltx_core/model/audio_vae/vocoder.py",
    "models/ltx2/ltx_core/model/audio_vae/model_configurator.py",
)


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


# ------------------------------------------------------------------------------------------------------------------ the vocoder

def build_vocoder(engine, checkpoint, dtype):
    """The engine's VocoderWithBWE from the checkpoint's own config, with the checkpoint's own weights in `dtype`."""
    torch = engine.torch
    configurator = importlib.import_module(VAE + ".model_configurator")
    config = json.loads(checkpoint.metadata["config"])
    model = configurator.VocoderConfigurator.from_config(config)
    state = {name: checkpoint.get("vocoder." + name).to(torch.float32) for name in model.state_dict().keys()}
    model.load_state_dict(state, strict=True)
    model.requires_grad_(False)
    return model.to(dtype).eval(), config["vocoder"]


class Recorder:
    """Forward hooks: the base generator's waveform, the log-mel the second generator consumes, the result."""

    def __init__(self, model, store: dict) -> None:
        self.handles = []
        # [1, 2, L] -> [L, 2]
        self.handles.append(model.vocoder.register_forward_hook(
            lambda module, args, out: store.__setitem__("base", out.detach()[0].permute(1, 0).contiguous())))
        # the second generator's input (1, 2, frames, 64) -> [frames, 128], channel = channel * 64 + bin
        self.handles.append(model.bwe_generator.register_forward_pre_hook(
            lambda module, args: store.__setitem__(
                "log_mel", args[0].detach()[0].permute(1, 2, 0).reshape(args[0].shape[2], -1).contiguous())))

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()


def run_vocoder(model, mel, store: dict) -> None:
    """One vocoder run of `mel` ([1, 2, T, 64] in the model's dtype); the stages land in `store`."""
    import torch

    recorder = Recorder(model, store)
    try:
        with torch.no_grad():
            final = model(mel)
    finally:
        recorder.close()
    store["final"] = final.detach()[0].permute(1, 0).contiguous()  # [samples, 2]
    missing = [name for name in STAGES if name not in store]
    if missing:
        raise SystemExit(f"the vocoder did not report the stages {missing}")


def distances(torch, got: dict, want: dict) -> dict:
    return {name: blk.distance(got[name].to(torch.float64), want[name].to(torch.float64)) for name in STAGES}


# ------------------------------------------------------------------------------------------------------------------------- main

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frames", type=int, default=9, help="mel frames T (default 9: 1440 base samples, 4320 out)")
    parser.add_argument("--seed", type=int, default=20261029)
    parser.add_argument("--skip-bf16", action="store_true", help="skip the engine's bfloat16 pass (and the noise floors it measures)")
    parser.add_argument("--skip-f64", action="store_true", help="skip the float64 pass (and the float32 noise it measures)")
    parser.add_argument("--ckpts", default=None, help="checkpoint root (default ZETHUS_CKPTS_DIR or <repo>/ckpts)")
    parser.add_argument("--out-dir", default=str(REPO / "Temp" / "golden"), help="where the golden file is written")
    parser.add_argument("--summary", default=str(SUMMARY_FILE))
    parser.add_argument("--threads", type=int, default=0, help="CPU threads (0: the interpreter's default)")
    options = parser.parse_args()
    if options.frames < 1:
        raise SystemExit("the mel needs at least one frame")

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
    model, vocoder_cfg = build_vocoder(engine, checkpoint, torch.float32)
    built = time.time() - t0
    print(f"[vocoder golden] mel {frames} frames x 64 bins x 2 channels -> {frames * 160} base samples -> "
          f"{frames * 480} samples at 48 kHz; weights {path.name}; threads {torch.get_num_threads()}", flush=True)

    generator = torch.Generator().manual_seed(options.seed)
    mel32 = torch.randn((1, 2, frames, 64), generator=generator, dtype=torch.float32)

    store: dict = {}
    t0 = time.time()
    run_vocoder(model, mel32, store)
    print(f"[vocoder golden] float32 vocoder: built {built:.1f}s, ran {time.time() - t0:.1f}s; "
          f"final {tuple(store['final'].shape)} |x| mean {float(store['final'].abs().mean()):.4f} max {float(store['final'].abs().max()):.3f}",
          flush=True)

    # ----------------------------------------------------------------------------------------------------- float64
    f64_noise: dict = {}
    if not options.skip_f64:
        t0 = time.time()
        model = model.to(torch.float64)
        store64: dict = {}
        run_vocoder(model, mel32.to(torch.float64), store64)
        f64_noise = distances(torch, store, store64)
        print(f"[vocoder golden] float64 vocoder {time.time() - t0:.1f}s; engine float32 vs float64: final rel_l2 "
              f"{f64_noise['final']['rel_l2']:.3e}, worst stage rel_l2 {max(v['rel_l2'] for v in f64_noise.values()):.3e}", flush=True)
        del store64

    # ---------------------------------------------------------------------------------------------------- bfloat16
    floors: dict = {}
    store16: dict = {}
    if not options.skip_bf16:
        t0 = time.time()
        model = model.to(torch.bfloat16)
        run_vocoder(model, mel32.to(torch.bfloat16), store16)
        floors = distances(torch, store16, store)
        print(f"[vocoder golden] bfloat16 vocoder {time.time() - t0:.1f}s; engine bf16 vs f32: final rel_l2 "
              f"{floors['final']['rel_l2']:.3e}, worst stage rel_l2 {max(v['rel_l2'] for v in floors.values()):.3e}", flush=True)
    del model

    # ---------------------------------------------------------------------------------------------------- the golden file
    tensors = {"mel": mel32[0].permute(1, 2, 0).contiguous()}  # [T, 64, 2]
    for name in STAGES:
        tensors[name] = store[name].to(torch.float32).contiguous()
    if store16:
        tensors["base_bf16"] = store16["base"].to(torch.bfloat16).contiguous()
        tensors["final_bf16"] = store16["final"].to(torch.bfloat16).contiguous()
    name = f"ltx25_vocoder_t{frames}"
    out_path = Path(options.out_dir) / (name + ".safetensors")
    from safetensors.torch import save_file

    out_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {"schema": SCHEMA, "mel_frames": str(frames), "mel_bins": "64", "seed": str(options.seed),
                "weights": "bfloat16 checkpoint, decoded to float32",
                "layout": "channels last, one sample; mel [T, 64, 2], base [samples, 2], log_mel [frames, 128] "
                          "with channel = channel * 64 + bin, final [samples, 2]"}
    save_file(tensors, str(out_path), metadata=metadata)
    print(f"[vocoder golden] wrote {out_path} ({out_path.stat().st_size / 1e6:.2f} MB, {len(tensors)} tensors)", flush=True)

    summary = {
        "golden_file": {"name": out_path.name, "bytes": out_path.stat().st_size, "sha256": blk.sha256_of(out_path)},
        "params": {"mel_frames": frames, "mel_bins": 64, "seed": options.seed, "threads": torch.get_num_threads(),
                   "input": "seeded normal mel, standard deviation 1 (a labelled test input, not a decoder result)",
                   "stages": list(STAGES),
                   "vocoder_config": {key: vocoder_cfg[key] for key in ("vocoder", "bwe") if key in vocoder_cfg}},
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
        existing[name] = summary  # several mel lengths can share one summary
        out.write_text(json.dumps({"schema": SCHEMA, "reference": reference, "goldens": existing}, indent=2) + "\n", encoding="utf-8")
        print(f"[vocoder golden] wrote {out}", flush=True)
    else:
        print("[vocoder golden] smoke run: no summary written", flush=True)
    print(f"[vocoder golden] done in {time.time() - started:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

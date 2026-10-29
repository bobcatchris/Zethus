#!/usr/bin/env python3
"""Golden tensors for the LTX 2.5 latent upscalers (spatial and temporal), as the engine runs them.

What an upscaler is (read from backend/engine/models/ltx2/ltx_core/model/upsampler: model.py, res_block.py,
pixel_shuffle.py, model_configurator.py; each checkpoint's own embedded config says which variant)
  * A LatentUpsampler over the video latent [1, 128, F, H, W]: a 3x3x3 convolution to the mid channels,
    GroupNorm (32 groups, eps 1e-5) and SiLU, four residual blocks (convolution, GroupNorm, SiLU, convolution,
    GroupNorm, then SiLU over the residual sum), the upsampling convolution and pixel shuffle, four more
    residual blocks, and a 3x3x3 convolution back to 128 channels. All convolutions pad one zero (the spatial
    upsampling convolution is a per-frame 3x3 with one zero of padding on height and width).
  * The spatial checkpoint (1024 mid channels) upsamples with a per-frame convolution to 4 * mid channels and
    PixelShuffleND(2): (F, H, W) -> (F, 2H, 2W). The temporal checkpoint (512 mid channels) upsamples with a
    3D convolution to 2 * mid channels and PixelShuffleND(1), then drops the first frame (it encodes one pixel
    frame): (F, H, W) -> (2F - 1, H, W).
  * The pipeline wraps the spatial model in the video encoder's per-channel-statistics normalisation
    (upsample_video); that wrapper is the caller's step and is not part of this golden, which judges the
    upsampler itself.

What is the engine's and what is this tool's
  * The upscalers are the engine's own modules, built from the checkpoints' own configs and filled with the
    checkpoints' own weights. The recorded tensors are what they produced.
  * The engine's GPU-only fast paths are not used (no device is visible to this process).
  * The input is a SEEDED latent (normal, standard deviation 1): a labelled test input, not a stage-one
    result. Tensors are stored in the native layout, channels last, one sample: [F, H, W, 128].

Outputs
  --out-dir  where the golden files go (safetensors), by default Temp/golden/ (not committed)
  --summary  a JSON record that is committed, default native/tests/data/ltx25_upscaler_golden.json: hashes of
             the golden files and of the weight files' tables, tensor statistics, run parameters, digests of
             the engine sources, the engine's bfloat16-against-float32 deviation and the engine's
             float32-against-float64 deviation (the noise of the engine's own float32 arithmetic, which the
             float32 bounds of the native tests are built on).

Run this tool with the reference engine's interpreter (it needs torch and the engine's own imports), for
example:

    <reference python> native/tools/ltx_upscaler_golden.py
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

SCHEMA = "zethus.native.ltx_upscaler_golden/1"
REPO = blk.REPO
ENGINE = blk.ENGINE
SUMMARY_FILE = REPO / "native" / "tests" / "data" / "ltx25_upscaler_golden.json"
UPSAMPLER = "models.ltx2.ltx_core.model.upsampler"
COMPONENTS = ("spatial_upscaler", "temporal_upscaler")

REFERENCE_SOURCES = (
    "models/ltx2/ltx_core/model/upsampler/model.py",
    "models/ltx2/ltx_core/model/upsampler/res_block.py",
    "models/ltx2/ltx_core/model/upsampler/pixel_shuffle.py",
    "models/ltx2/ltx_core/model/upsampler/model_configurator.py",
    "models/ltx2/ltx_core/model/upsampler/spatial_rational_resampler.py",
)


def manifest_components() -> dict:
    manifest = json.loads((REPO / "native" / "manifests" / "ltx2_5_distilled.json").read_text(encoding="utf-8"))
    return {c["id"]: c for c in manifest["components"]}


def find_component(component_id: str, explicit: str | None) -> Path:
    component = manifest_components()[component_id]
    root = Path(explicit or os.environ.get("ZETHUS_CKPTS_DIR") or (REPO / "ckpts"))
    for candidate in (root / component["path"], root / Path(component["path"]).name):
        if candidate.is_file():
            return candidate
    raise SystemExit(f"the component '{component_id}' ({component['path']}) is not under {root} (set ZETHUS_CKPTS_DIR or --ckpts)")


def manifest_record(component_id: str) -> dict:
    component = manifest_components()[component_id]
    keys = ("path", "file_size", "tensor_count", "tensor_table_sha256", "binding_table_sha256", "config_sha256")
    return {key: component[key] for key in keys if key in component}


def engine_digests() -> dict:
    return {rel: blk.sha256_of(ENGINE / rel) for rel in REFERENCE_SOURCES}


# ---------------------------------------------------------------------------------------------------------------- the upscaler

def build_upscaler(engine, checkpoint, dtype):
    """The engine's LatentUpsampler from the checkpoint's own config, with the checkpoint's own weights in `dtype`."""
    torch = engine.torch
    configurator = importlib.import_module(UPSAMPLER + ".model_configurator")
    config = json.loads(checkpoint.metadata["config"])
    model = configurator.LatentUpsamplerConfigurator.from_config(config)
    state = {name: checkpoint.get(name).to(torch.float32) for name in model.state_dict().keys()}
    model.load_state_dict(state, strict=True)
    model.requires_grad_(False)
    return model.to(dtype).eval(), config


def native_layout(tensor):
    """[1, C, F, H, W] -> [F, H, W, C], contiguous: the layout of the native tensors."""
    return tensor.detach()[0].permute(1, 2, 3, 0).contiguous()


def run_upscaler(model, latent):
    import torch

    with torch.no_grad():
        return native_layout(model(latent))


# ------------------------------------------------------------------------------------------------------------------------- main

def one_upscaler(engine, component_id: str, options, started: float) -> tuple[str, dict, dict]:
    torch = engine.torch
    path = find_component(component_id, options.ckpts)
    checkpoint = blk.Checkpoint(path, torch)
    frames, height, width = options.frames, options.height, options.width

    t0 = time.time()
    model, config = build_upscaler(engine, checkpoint, torch.float32)
    built = time.time() - t0
    kind = "temporal" if config.get("temporal_upsample") else "spatial"
    out_frames = 2 * frames - 1 if kind == "temporal" else frames
    out_height = height if kind == "temporal" else 2 * height
    out_width = width if kind == "temporal" else 2 * width
    print(f"[upscaler golden] {component_id}: latent {frames}x{height}x{width} x {config['in_channels']} -> "
          f"{out_frames}x{out_height}x{out_width}; mid {config['mid_channels']}; weights {path.name}", flush=True)

    generator = torch.Generator().manual_seed(options.seed)
    latent32 = torch.randn((1, config["in_channels"], frames, height, width), generator=generator, dtype=torch.float32)

    t0 = time.time()
    final32 = run_upscaler(model, latent32)
    print(f"[upscaler golden] {component_id} float32: built {built:.1f}s, ran {time.time() - t0:.1f}s; "
          f"final {tuple(final32.shape)} |x| mean {float(final32.abs().mean()):.4f} max {float(final32.abs().max()):.3f}", flush=True)

    f64_noise: dict = {}
    if not options.skip_f64:
        t0 = time.time()
        model = model.to(torch.float64)
        final64 = run_upscaler(model, latent32.to(torch.float64))
        f64_noise = {"final": blk.distance(final32.to(torch.float64), final64)}
        print(f"[upscaler golden] {component_id} float64 {time.time() - t0:.1f}s; engine float32 vs float64: "
              f"final rel_l2 {f64_noise['final']['rel_l2']:.3e}", flush=True)

    floors: dict = {}
    final16 = None
    if not options.skip_bf16:
        t0 = time.time()
        model = model.to(torch.bfloat16)
        final16 = run_upscaler(model, latent32.to(torch.bfloat16))
        floors = {"final": blk.distance(final16.to(torch.float64), final32.to(torch.float64))}
        print(f"[upscaler golden] {component_id} bfloat16 {time.time() - t0:.1f}s; engine bf16 vs f32: "
              f"final rel_l2 {floors['final']['rel_l2']:.3e}", flush=True)
    del model

    tensors = {"latent": native_layout(latent32), "final": final32.contiguous()}
    if final16 is not None:
        tensors["final_bf16"] = final16.to(torch.bfloat16).contiguous()
    name = f"ltx25_{kind}_upscaler_f{frames}"
    out_path = Path(options.out_dir) / (name + ".safetensors")
    from safetensors.torch import save_file

    out_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {"schema": SCHEMA, "component": component_id, "frames": str(frames), "height": str(height),
                "width": str(width), "seed": str(options.seed),
                "weights": "bfloat16 checkpoint, decoded to float32",
                "layout": "channels last, one sample: [F, H, W, C]"}
    save_file(tensors, str(out_path), metadata=metadata)
    print(f"[upscaler golden] wrote {out_path} ({out_path.stat().st_size / 1e6:.2f} MB, {len(tensors)} tensors)", flush=True)

    summary = {
        "golden_file": {"name": out_path.name, "bytes": out_path.stat().st_size, "sha256": blk.sha256_of(out_path)},
        "params": {"component": component_id, "frames": frames, "height": height, "width": width,
                   "out_frames": out_frames, "out_height": out_height, "out_width": out_width,
                   "seed": options.seed, "threads": torch.get_num_threads(),
                   "input": "seeded normal latent, standard deviation 1 (a labelled test input, not a stage-one result)",
                   "config": {key: config[key] for key in ("in_channels", "mid_channels", "num_blocks_per_stage", "dims",
                                                            "spatial_upsample", "temporal_upsample", "spatial_scale",
                                                            "rational_resampler") if key in config}},
        "tensors": {key: blk.stats(value) for key, value in tensors.items() if not key.endswith("_bf16")},
        "engine_bf16_vs_f32": floors,
        "engine_f32_vs_f64": f64_noise,
        "seconds_last_run": round(time.time() - started, 1),
    }
    return name, summary, manifest_record(component_id)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frames", type=int, default=3, help="latent frames F (default 3)")
    parser.add_argument("--height", type=int, default=4, help="latent height (default 4)")
    parser.add_argument("--width", type=int, default=5, help="latent width (default 5)")
    parser.add_argument("--seed", type=int, default=20261029)
    parser.add_argument("--skip-bf16", action="store_true", help="skip the engine's bfloat16 pass (and the noise floors it measures)")
    parser.add_argument("--skip-f64", action="store_true", help="skip the float64 pass (and the float32 noise it measures)")
    parser.add_argument("--ckpts", default=None, help="checkpoint root (default ZETHUS_CKPTS_DIR or <repo>/ckpts)")
    parser.add_argument("--out-dir", default=str(REPO / "Temp" / "golden"), help="where the golden files are written")
    parser.add_argument("--summary", default=str(SUMMARY_FILE))
    parser.add_argument("--threads", type=int, default=0, help="CPU threads (0: the interpreter's default)")
    options = parser.parse_args()
    if options.frames < 2:
        raise SystemExit("the latent needs at least two frames (the temporal upscaler drops the first)")

    started = time.time()
    blk.prepare_cpu_environment()
    engine = blk.Engine()
    torch = engine.torch
    if options.threads > 0:
        torch.set_num_threads(options.threads)
    full_run = not options.skip_bf16 and not options.skip_f64

    goldens: dict = {}
    records: dict = {}
    for component_id in COMPONENTS:
        name, summary, record = one_upscaler(engine, component_id, options, started)
        goldens[name] = summary
        records[component_id] = record

    if full_run or options.summary != str(SUMMARY_FILE):
        reference = {"engine_sources": engine_digests(), "manifest": records}
        out = Path(options.summary)
        out.parent.mkdir(parents=True, exist_ok=True)
        existing = {}
        if out.is_file():
            try:
                existing = json.loads(out.read_text(encoding="utf-8")).get("goldens", {})
            except json.JSONDecodeError:
                existing = {}
        existing.update(goldens)
        out.write_text(json.dumps({"schema": SCHEMA, "reference": reference, "goldens": existing}, indent=2) + "\n", encoding="utf-8")
        print(f"[upscaler golden] wrote {out}", flush=True)
    else:
        print("[upscaler golden] smoke run: no summary written", flush=True)
    print(f"[upscaler golden] done in {time.time() - started:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

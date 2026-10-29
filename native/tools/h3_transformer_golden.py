#!/usr/bin/env python3
"""Golden tensors for one whole MiniMax H3 model call, taken from the engine's own forward.

The native transformer (native/core/src/h3_transformer.cpp) has to be judged against the engine, not against a re-derivation
of it. This tool is the engine's side of that comparison for the whole call: it runs MiniMaxH3Model.forward itself, on the
CPU, over a real packed first/last-frame layout with the real checkpoint's weights, and records every tensor a native run is
checked against (the time embedding, the refined text, the patch embeddings, the assembled sequence, the output of every one
of the 50 blocks, the two head outputs and the two latents the call returns).

What is the engine's and what is this script's
  * The model is the engine's MiniMaxH3Model, constructed with its own defaults (the checkpoint carries no configuration; every
    dimension is checked against the file's tensor shapes by h3_block_golden.model_config) and called as the sampler calls it:
    forward(video_x, audio_x, sigma_video, sigma_audio, context, payload). The text refinement (condition_proj and the token
    refiner), the layout, the row timesteps, the segments, the RoPE table, the patch projections, the assembly of the
    sequence, the blocks and the final layer are all that forward's own code. Nothing of it is copied here.
  * The only change to the model is where its 50 blocks live. They are 129 GB in float32, so `model.blocks` is replaced by
    LazyBlocks, which builds the engine's DiTBlock for an index from the checkpoint the first time the forward asks for it
    (h3_block_golden.build_block: the int8 ConvRot weights dequantised the way the engine's weight tensor does it) and keeps
    only the last one. The forward loops over len(model.blocks) and calls model.blocks[i], and that is all it asks.
  * The recorded tensors are forward hooks on the engine's own modules (the time embedder, the token refiner, the two patch
    projections, the two head linears, each block); nothing is recomputed.
  * No GPU is touched: the HIP and CUDA runtimes are told they have no devices before torch is imported, and the CUDA queries
    the engine makes while it sizes chunks are answered with a CPU stand-in (they choose chunk sizes and which kernel family is
    eligible, never the arithmetic). Attention is PyTorch's scaled-dot-product attention over the whole packed sequence, the
    dense definition both sparse variants approximate; Veda and Sol are GPU paths and are off.
  * The inputs are seeded random tensors; the text tags are a synthetic pattern that uses all three modality tags (the real
    ones come from the prompt encoder). The keyframe rows are random patch tokens (the pipeline's noise mixing is not part of
    the model call). They are realistic in structure and scale, not traced from a clip.

The chain's own sensitivity (--drift-seeds)
  Fifty blocks amplify differences: two correct float32 implementations agree to about 1e-6 in every block they are given the
  same input, yet their free-running chains drift apart further, because the stream carries activations tens of thousands of
  times its typical size. That is a property of the network, so the bound for a free-running float32 chain cannot be a fixed
  number chosen in advance. It is measured here, on the engine's own chain, the way the LTX transformer golden does it: the
  chain is run again with noise injected into the stream after every block (each element multiplied by 1 + e, e uniform in
  +/- --noise-amplitude, a relative RMS equal to the largest local float32 error the native block showed against the engine in
  the block golden) and the drift at a tensor is the largest relative L2 distance, over the seeds, between a noisy chain and
  the clean one. The native test then accepts a free-running float32 chain tensor at max(2e-5, 3 x its drift); the tensors
  that do not depend on the chain keep the strict rule.

Outputs
  --out-dir  where the golden file goes (safetensors, float32, plus the int64 tag/index tensors), by default Temp/golden/
  --summary  a JSON record that is committed: hash of the golden file, tensor statistics, run parameters, the layout, the
             digests of the engine sources, the engine's own bfloat16-vs-float32 distance per tensor (--bf16) and the chain
             drift per tensor (--drift-seeds). Default native/tests/data/h3_transformer_golden.json

The golden file is not committed. Run this tool with the reference engine's interpreter (it needs torch and the engine's own
imports), for example:

    <reference python> native/tools/h3_transformer_golden.py [--grid 4 6 8] [--text 20] [--audio 6] [--bf16] [--drift-seeds 3]

A float32 pass takes about five minutes: every block is dequantised from int8 and run once. --layers N keeps the first N
blocks only (to try the tool; the file it writes is named for it and is not what the native tests read).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import h3_block_golden as bg  # noqa: E402  (the block golden's engine bring-up, checkpoint reader and block builder)

REPO = bg.REPO
SCHEMA = "zethus.native.h3_transformer_golden/1"

# The engine files whose content defines "the reference" here; their digests are recorded so a stale golden is detectable.
REFERENCE_SOURCES = bg.REFERENCE_SOURCES + (
    "models/minimax_h3/pipeline.py",
    "models/minimax_h3/sol_attention.py",
)

# The largest local float32 error of a native block against the engine in the block golden (block 24, `out`: 1.401e-6, as a
# relative L2 distance), as the amplitude of a uniform perturbation: a uniform variable on +/- A has relative RMS A / sqrt(3).
DEFAULT_NOISE_AMPLITUDE = 2.43e-6


def engine_digests() -> dict:
    return {rel: bg.sha256_of(bg.ENGINE / rel) for rel in REFERENCE_SOURCES}


class ChainNoise:
    """Multiplies the stream by (1 + e), e uniform in +/- amplitude, drawn from a seeded generator."""

    def __init__(self, torch, seed: int, amplitude: float) -> None:
        self._torch = torch
        self._generator = torch.Generator().manual_seed(seed)
        self.amplitude = amplitude

    def apply(self, tensor) -> None:
        uniform = self._torch.rand(tensor.shape, generator=self._generator, dtype=self._torch.float32) * 2.0 - 1.0
        tensor.mul_(1.0 + self.amplitude * uniform)


def make_lazy_blocks(engine, checkpoint, cfg: dict, dtype, records: dict, count: int, noise: "ChainNoise | None" = None):
    """A stand-in for model.blocks that builds each block when it is asked for and keeps the last one."""
    torch = engine.torch

    def after_block(index: int, out) -> None:
        if noise is not None:
            noise.apply(out)  # in place: the next block reads this very tensor
        records[f"block.{index}"] = out.detach().to(torch.float32).clone()

    class LazyBlocks(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self._count = count
            self._built = None  # (index, block); plain attributes, never registered as submodules

        def __len__(self) -> int:
            return self._count

        def __iter__(self):
            return (self[i] for i in range(self._count))

        def __getitem__(self, index: int):
            if index < 0:
                index += self._count
            if not 0 <= index < self._count:
                raise IndexError(index)
            if self._built is not None and self._built[0] == index:
                return self._built[1]
            self._built = None  # the previous block is released before the next one is built
            started = time.time()
            block, _ = bg.build_block(engine, checkpoint, cfg, index, dtype)
            if index == 0:
                block.register_forward_pre_hook(lambda m, args: records.__setitem__("hidden", args[0][0].detach().to(torch.float32).clone()))
            block.register_forward_hook(lambda m, args, out, i=index: after_block(i, out))
            print(f"[golden] block {index} built in {time.time() - started:.1f}s", flush=True)
            self._built = (index, block)
            return block

    return LazyBlocks()


def build_model(engine, checkpoint, cfg: dict, dtype, layers: int):
    """The engine's MiniMaxH3Model with the checkpoint's weights for everything outside the blocks."""
    torch = engine.torch
    with torch.device("meta"):
        model = engine.transformer.MiniMaxH3Model(num_layers=layers, dtype=dtype)
    parameters = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    state = {}
    for key in checkpoint._table:
        if key.startswith("blocks.") or key.endswith(".comfy_quant") or key.endswith(".weight_scale"):
            continue
        target = parameters.get(key, buffers.get(key))
        if target is None:
            raise SystemExit(f"the file has a tensor '{key}' that the engine's model has no parameter for")
        state[key] = checkpoint.get(key).to(target.dtype)
    result = model.load_state_dict(state, strict=False, assign=True)
    stray = [key for key in result.missing_keys if not key.startswith("blocks.")]
    if stray or result.unexpected_keys:
        raise SystemExit(f"the model and the file disagree outside the blocks: missing {stray}, unexpected {result.unexpected_keys}")
    left = [name for name, p in model.named_parameters() if p.is_meta and not name.startswith("blocks.")]
    if left:
        raise SystemExit(f"parameters outside the blocks left without weights: {left}")
    return model.eval()


def hook_model(engine, model, records: dict) -> list:
    """Forward hooks on the engine's own modules; each stores a float32 clone of what the module returned."""
    torch = engine.torch
    keep = lambda name: (lambda m, args, out: records.__setitem__(name, out.detach().to(torch.float32).clone()))
    return [
        model.time_embedder.register_forward_hook(keep("time_embedding")),
        model.time_embedder.register_forward_pre_hook(lambda m, args: records.__setitem__("timestep", args[0].detach().to(torch.float32).clone())),
        model.token_refiner.register_forward_hook(keep("text_embeds")),
        model.video_patch_proj.register_forward_hook(keep("video_patch_out")),
        model.audio_patch_proj.register_forward_hook(keep("audio_embeds")),
        model.final_layer.video_out.register_forward_hook(keep("video_rows")),
        model.final_layer.audio_out.register_forward_hook(keep("audio_rows")),
    ]


def run_chain(engine, checkpoint, cfg: dict, dtype, layers: int, inputs: dict, payload: dict, cond_rows: int, label: str,
              noise: "ChainNoise | None" = None) -> dict:
    """One engine forward; returns every recorded tensor (float32) including the call's own two outputs."""
    torch = engine.torch
    records: dict = {}
    model = build_model(engine, checkpoint, cfg, dtype, layers)
    model.blocks = make_lazy_blocks(engine, checkpoint, cfg, dtype, records, layers, noise)
    handles = hook_model(engine, model, records)
    # The forward keeps its layout and RoPE table in the payload (the RoPE table in the model's dtype): every run gets its own.
    run_payload = {key: value for key, value in payload.items() if key not in ("rope", "layout", "layout_signature")}
    started = time.time()
    try:
        with torch.no_grad():
            # the text states arrive in the model's dtype (the sampler hands over the encoder's output cast to it); the latents
            # and the keyframe rows stay float32, as the forward expects
            video, audio = model(inputs["video_x"].clone(), inputs["audio_x"].clone(), inputs["sigma_video"], inputs["sigma_audio"],
                                 inputs["context"].to(dtype).clone(), run_payload)
    finally:
        for handle in handles:
            handle.remove()
    print(f"[golden] {label} forward {time.time() - started:.1f}s; video {tuple(video.shape)}, audio {tuple(audio.shape)}", flush=True)
    patch_out = records.pop("video_patch_out")  # the keyframe rows then the target rows, one product
    records["cond_embeds"] = patch_out[:cond_rows].clone()
    records["video_embeds"] = patch_out[cond_rows:].clone()
    records["video_out"] = video.detach().to(torch.float32)[0].clone()  # [latent channels, frames, height, width]
    records["audio_out"] = audio.detach().to(torch.float32)[0].clone()  # [audio channels, 2, audio latents]
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--grid", type=int, nargs=3, default=(4, 6, 8), metavar=("F", "H", "W"),
                        help="target latent grid before patching, frames x height x width (default 4 6 8)")
    parser.add_argument("--text", type=int, default=20, help="text tokens (default 20)")
    parser.add_argument("--audio", type=int, default=6, help="target audio latents, two rows each (default 6)")
    parser.add_argument("--fps", type=float, default=24.0)
    parser.add_argument("--seed", type=int, default=20261029)
    parser.add_argument("--sigma-video", type=float, default=0.8, help="video noise level (default 0.8)")
    parser.add_argument("--sigma-audio", type=float, default=0.7, help="audio noise level (default 0.7)")
    parser.add_argument("--layers", type=int, default=0, help="keep the first N blocks only (default: all of the checkpoint's)")
    parser.add_argument("--bf16", action="store_true", help="also run the engine in bfloat16 and record its distance from float32")
    parser.add_argument("--drift-seeds", type=int, default=0, help="engine chains run with noise injected, to measure the chain's sensitivity")
    parser.add_argument("--noise-amplitude", type=float, default=DEFAULT_NOISE_AMPLITUDE,
                        help=f"amplitude of the injected noise (default {DEFAULT_NOISE_AMPLITUDE:g}: see the notes above)")
    parser.add_argument("--ckpts", default=None, help="checkpoint root (default ZETHUS_CKPTS_DIR or <repo>/ckpts)")
    parser.add_argument("--out-dir", default=str(REPO / "Temp" / "golden"), help="where the golden file is written")
    parser.add_argument("--summary", default=str(REPO / "native" / "tests" / "data" / "h3_transformer_golden.json"))
    parser.add_argument("--threads", type=int, default=0, help="CPU threads (0: the interpreter's default)")
    options = parser.parse_args()

    started = time.time()
    bg.prepare_cpu_environment()
    engine = bg.Engine()
    torch = engine.torch
    if options.threads > 0:
        torch.set_num_threads(options.threads)
    checkpoint_path = bg.find_checkpoint(options.ckpts)
    checkpoint = bg.Checkpoint(checkpoint_path, torch)
    cfg = bg.model_config(engine, checkpoint)
    engine.patch_size = cfg["patch_size"]
    layers = options.layers or cfg["layers"]
    if not 1 <= layers <= cfg["layers"]:
        raise SystemExit(f"--layers {layers}: the checkpoint has {cfg['layers']} blocks")
    print(f"[golden] checkpoint {checkpoint_path.name}; {layers} of {cfg['layers']} blocks; hidden {cfg['hidden']}, "
          f"{cfg['heads']} heads x {cfg['head_dim']}, ffn {cfg['ffn']}; threads {torch.get_num_threads()}")

    # ------------------------------------------------------------------------------------- layout and inputs
    shared = bg.build_layout(engine, options)  # the layout the model will build for itself, kept for the summary and a cross-check
    layout = shared["layout"]
    frames, height, width = options.grid
    patch = cfg["patch_size"]
    text_rows = int(layout.text_indices.numel())
    cond_rows = int(layout.num_condition_video_rows)
    audio_rows = int(layout.audio_indices.numel())
    video_rows = int(layout.video_indices.numel()) - cond_rows
    tokens = layout.sequence_length
    description = bg.describe_layout(shared, engine)
    print(f"[golden] layout: {tokens} rows = {text_rows} text + {cond_rows} keyframe video + {audio_rows} audio + "
          f"{video_rows} target video; timesteps {description['unique_timesteps']}; {len(shared['segments'])} segments")

    seeds = {name: options.seed + offset for offset, name in enumerate(("text", "cond", "video", "audio"))}
    patch_volume = patch[0] * patch[1] * patch[2]
    text_states = bg.seeded_normal(torch, (text_rows, 5120), seeds["text"])
    condition_rows = bg.seeded_normal(torch, (cond_rows, cfg["latents"] * patch_volume), seeds["cond"])
    video_latent = bg.seeded_normal(torch, (1, cfg["latents"], frames, height, width), seeds["video"])
    audio_latent = bg.seeded_normal(torch, (1, cfg["audio_latents"], 2, options.audio), seeds["audio"])
    inputs = {"video_x": video_latent, "audio_x": audio_latent, "sigma_video": shared["sigma_video"], "sigma_audio": shared["sigma_audio"],
              "context": text_states.unsqueeze(0)}
    payload = {"text_token_tags": shared["text_tags"], "fps": options.fps, "keyframes": shared["keyframes"], "attention_sparsity": 1.0,
               "cond_video_rows": condition_rows}

    # ----------------------------------------------------------------------------------- the engine's float32 call
    records = run_chain(engine, checkpoint, cfg, torch.float32, layers, inputs, payload, cond_rows, "float32")
    # the time embedder's input must be the unique timesteps this tool's layout computed (the engine built them itself)
    timestep_check = bg.distance(records.pop("timestep"), shared["timestep"].to(torch.float32))
    if timestep_check["max_abs"] != 0.0:
        raise SystemExit(f"the model's timesteps differ from the layout's: {timestep_check}")

    chain_names = [*[f"block.{i}" for i in range(layers)], "video_rows", "audio_rows", "video_out", "audio_out"]

    # ------------------------------------------------------------------------------------- the bfloat16 call
    noise_floor = {}
    bf16_outputs = {}
    if options.bf16:
        records16 = run_chain(engine, checkpoint, cfg, torch.bfloat16, layers, inputs, payload, cond_rows, "bfloat16")
        records16.pop("timestep")
        for name in sorted(records16):
            if name in records:
                noise_floor[name] = bg.distance(records16[name], records[name])
        bf16_outputs = {"video_out_bf16": records16["video_out"].clone(), "audio_out_bf16": records16["audio_out"].clone()}
        worst = max(noise_floor.values(), key=lambda d: d["rel_l2"])
        print(f"[golden] engine bf16 vs f32: video_out rel_l2 {noise_floor['video_out']['rel_l2']:.3e}, audio_out "
              f"rel_l2 {noise_floor['audio_out']['rel_l2']:.3e}, worst tensor rel_l2 {worst['rel_l2']:.3e}")
        del records16

    # ----------------------------------------------------------------------- the chain's sensitivity to noise
    drift = {}
    if options.drift_seeds > 0:
        for seed in range(options.drift_seeds):
            noisy = run_chain(engine, checkpoint, cfg, torch.float32, layers, inputs, payload, cond_rows, f"float32 + noise (seed {seed})",
                              ChainNoise(torch, 101 + seed, options.noise_amplitude))
            noisy.pop("timestep")
            for name in chain_names:
                distance = bg.distance(noisy[name], records[name])["rel_l2"]
                drift[name] = max(drift.get(name, 0.0), distance)
            del noisy
        print(f"[golden] chain drift ({options.drift_seeds} seeds, amplitude {options.noise_amplitude:g}): "
              f"block.0 {drift['block.0']:.3e}, block.{layers - 1} {drift[f'block.{layers - 1}']:.3e}, "
              f"video_out {drift['video_out']:.3e}, audio_out {drift['audio_out']:.3e}")

    # ------------------------------------------------------------------------------------------- the file
    name = f"h3_transformer_s{tokens}" + ("" if layers == cfg["layers"] else f"_L{layers}")
    out_path = Path(options.out_dir) / (name + ".safetensors")
    tensors = {
        "text_states": text_states, "condition_rows": condition_rows, "video_latent": video_latent.reshape(cfg["latents"], frames, height, width),
        "audio_latent": audio_latent.reshape(cfg["audio_latents"], 2, options.audio),
        "sigma": torch.tensor([options.sigma_video, options.sigma_audio], dtype=torch.float32),
        "text_tags": shared["text_tags"].to(torch.long),
        "timestep": shared["timestep"].to(torch.float32), "timestep_indices": shared["timestep_indices"].to(torch.long),
        "segments": torch.tensor(shared["segments"], dtype=torch.long),
    }
    order = ["time_embedding", "text_embeds", "cond_embeds", "video_embeds", "audio_embeds", "hidden", *chain_names]
    missing = [key for key in order if key not in records]
    if missing:
        raise SystemExit(f"the run did not produce: {missing}")
    for key in order:
        tensors[key] = records[key]
    tensors.update(bf16_outputs)
    from safetensors.torch import save_file

    out_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {"zethus": json.dumps({
        "schema": SCHEMA, "tokens": tokens, "layers": layers, "text": options.text, "audio_latents": options.audio, "seed": options.seed,
        "grid": list(options.grid), "sigma_video": options.sigma_video, "sigma_audio": options.sigma_audio, "fps": options.fps,
        "keyframes": shared["keyframes"], "bf16": bool(options.bf16)}, sort_keys=True)}
    save_file({key: value.contiguous() for key, value in tensors.items()}, str(out_path), metadata=metadata)
    print(f"[golden] wrote {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")

    listed = ["text_states", "condition_rows", "video_latent", "audio_latent", *order, *bf16_outputs]
    entry = {
        "golden_file": {"name": out_path.name, "bytes": out_path.stat().st_size, "sha256": bg.sha256_of(out_path)},
        "layers": layers,
        "tensors": {key: bg.stats(tensors[key]) for key in listed},
        "engine_bf16_vs_f32": noise_floor,
        "chain_drift": {"seeds": options.drift_seeds, "noise_amplitude": options.noise_amplitude, "rel_l2": drift},
    }
    reference = {
        "what": ("The engine's own MiniMaxH3Model.forward run on the CPU with the real checkpoint (its 50 blocks built one at a time) "
                 "over a real packed first/last-frame layout and seeded inputs; the tensors the native transformer is checked "
                 "against, stage by stage. The golden file is regenerated by native/tools/h3_transformer_golden.py and is not "
                 "committed."),
        "parameters": {
            "grid_frames_height_width": list(options.grid), "patch_size": list(patch), "text_tokens": options.text,
            "audio_latents": options.audio, "fps": options.fps, "seed": options.seed, "sigma_video": options.sigma_video,
            "sigma_audio": options.sigma_audio, "tokens": tokens, "layers": layers, "attention_sparsity": 1.0,
            "inputs": ("text_states [text, 5120] and condition_rows [keyframe rows, 96] and the two latents are seeded standard "
                       "normals; sigma_video/sigma_audio are the noise levels of the call (rows run at 1 - sigma)"),
        },
        "layout": description,
        "checkpoint": bg.manifest_record(),
        "engine_sources_sha256": engine_digests(),
        "torch": torch.__version__,
    }
    summary_path = Path(options.summary)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    goldens = {}
    if summary_path.is_file():
        try:
            previous = json.loads(summary_path.read_text(encoding="utf-8"))
            if previous.get("schema") == SCHEMA and previous.get("reference") == reference:
                goldens = previous.get("goldens", {})
        except ValueError:
            goldens = {}
    goldens[name] = entry
    summary = {"schema": SCHEMA, "reference": reference, "goldens": dict(sorted(goldens.items())),
               "seconds_last_run": round(time.time() - started, 1)}
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[golden] wrote {summary_path} ({len(summary['goldens'])} golden(s): {', '.join(summary['goldens'])})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

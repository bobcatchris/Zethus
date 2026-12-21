#!/usr/bin/env python3
# Regenerating this golden needs the reference models under backend/engine, and those import the Python memory manager: the package
# left the tree on 2026-12-20 (handoff Section 2), so this generator runs only from a checkout that still carries it. The golden it
# wrote is committed, and the native tests hold to it.
"""Golden tensors for the LTX 2.5 Distilled video transformer forward, taken from the engine's own model code.

The native core runs the whole video transformer of LTX 2.5 Distilled (the input projection, the timestep conditioning,
the 48 blocks and the output head) and has to be judged against the engine, not against a re-derivation of it. This tool
is the engine's side of that comparison, one level above ltx_block_golden.py (which records the inside of single blocks).

It builds the engine's own LTXModel for the video stream (the configurator's video-only form, with the blocks left out),
fills its input and output parts with the real checkpoint's weights, then streams the 48 blocks through the CPU one at a
time (a 22B model does not fit in host memory at once) and records what the engine produced at every point a native run
can be checked: the input projection, the timestep sinusoid and both embedder stages, the modulation vectors, the RoPE
tables, the hidden state after each of the 48 blocks, the output head's shift and scale, the modulated norm and the
final velocity.

What is the engine's and what is this script's
  * The model, its preprocessor (patchify projection, timestep embedding, the AdaLN linears, RoPE cache), the 48 blocks and
    the output head are the engine's own code, imported as they are. The recorded tensors are what those produced.
  * The blocks are built the way ltx_block_golden.py builds them: the int8 ConvRot linears dequantised the engine's way and
    run through the engine's own activation rotation. That tool documents the details.
  * The inputs are seeded random tensors and a position grid, realistic in structure, not traced from a clip. The audio
    stream is not run: the checkpoint is an audio/video model and the engine's model accepts a video-only call.
  * No device is visible to this process (the HIP and CUDA runtimes are told so before torch is imported).

The two RoPE paths
  The engine can feed the blocks two RoPE representations. precompute_freqs_cis builds the reference tables; the model's
    own preprocessor builds a cache (build_rope_cache) that, for split RoPE with three axes and 32 heads of 128, does not
    reproduce them (see RopeCacheFinding in ltx_block_golden.py). The golden follows the reference tables, which are what the
    model was trained with, and this tool also runs the chain with the preprocessor's own cache and records how far the
    final velocity is from the reference one, so the size of that difference at the output is on record.

What is recorded about the engine itself
  * The engine's own bfloat16 chain against its float32 chain, stage by stage: the noise floor a bfloat16 implementation
    sits on at every depth.
  * The preprocessor's outputs against the same quantities computed module by module (they must be identical), and the
    output head's function against the stage-wise recomputation recorded here (they must be identical).

Outputs
  --out-dir  where the golden file goes (safetensors, float32 tensors), by default Temp/golden/
  --summary  a JSON record that is committed: hash of the golden file, tensor statistics, run parameters, digests of the
             engine sources, the noise floor, the RoPE-path measurement. Default native/tests/data/ltx25_transformer_golden.json

The golden file is not committed. Run this tool with the reference engine's interpreter (it needs torch and the engine's
own imports), for example:

    <reference python> native/tools/ltx_transformer_golden.py [--grid 2 4 8] [--context 32]
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ltx_block_golden as blk  # noqa: E402  (the engine bring-up, checkpoint reader and block builder this tool shares)

SCHEMA = "zethus.native.ltx_transformer_golden/1"
REPO = blk.REPO

REFERENCE_SOURCES = blk.REFERENCE_SOURCES + (
    "models/ltx2/ltx_core/model/transformer/model.py",
    "models/ltx2/ltx_core/model/transformer/model_configurator.py",
    "models/ltx2/ltx_core/model/transformer/modality.py",
    "models/ltx2/ltx_core/model/transformer/transformer_args.py",
    "shared/kernels/ops.py",
)

# The stages of one forward in the order a native run meets them. Every tensor is stored as float32.
INPUTS = ("latent", "context", "positions", "sigma")
CONDITIONING = ("x0", "t_proj", "t_h1", "t_emb", "mod", "p_h1", "p_emb", "prompt_mod", "cos", "sin")
OUTPUT_HEAD = ("out_shift", "out_scale", "out_norm", "velocity")


def block_stage(index: int) -> str:
    return f"x_block{index:02d}"


def stage_order(layers: int) -> list[str]:
    return [*CONDITIONING, *(block_stage(i) for i in range(layers)), *OUTPUT_HEAD]


# ------------------------------------------------------------------------------------------------ engine parts
class Parts:
    """The engine's model-level modules, imported once, on top of the block tool's bring-up."""

    def __init__(self, engine: blk.Engine) -> None:
        from models.ltx2.ltx_core.model.transformer import model as model_mod
        from models.ltx2.ltx_core.model.transformer import model_configurator as configurator_mod
        from models.ltx2.ltx_core.model.transformer import modality as modality_mod
        from shared.kernels import ops as kernels

        self.model = model_mod
        self.configurator = configurator_mod
        self.modality = modality_mod
        self.kernels = kernels


def build_head(engine: blk.Engine, parts: Parts, checkpoint: blk.Checkpoint, cfg: dict, dtype):
    """The engine's video LTXModel without any block (num_layers 0), its own input and output parts filled with the real
    weights: patchify_proj, adaln_single, prompt_adaln_single, scale_shift_table, proj_out, keyframes_abs_pos_embedding."""
    torch = engine.torch
    with torch.device("meta"):
        model = parts.configurator.LTXVideoOnlyModelConfigurator.from_config({"transformer": {**cfg, "num_layers": 0}})
    state = {}
    for name, parameter in model.named_parameters():
        tensor = checkpoint.get(blk.KEY_PREFIX + name)
        if tuple(tensor.shape) != tuple(parameter.shape):
            raise SystemExit(f"{name}: the checkpoint holds {tuple(tensor.shape)}, the engine's module expects {tuple(parameter.shape)}")
        keep_float32 = name.endswith("scale_shift_table")  # the engine casts the table itself, per call
        state[name] = tensor.to(torch.float32 if keep_float32 else dtype)
    model.load_state_dict(state, strict=True, assign=True)
    left = [name for name, p in model.named_parameters() if p.is_meta]
    if left:
        raise SystemExit(f"parameters left without weights: {left}")
    if len(model.transformer_blocks) != 0:
        raise SystemExit("the head model must not own blocks")
    return model.eval()


def make_modality(engine: blk.Engine, parts: Parts, inputs: dict, dtype):
    torch = engine.torch
    sigma = inputs["sigma"]  # (1,), float32: the schedule is float32 whatever the compute dtype
    return parts.modality.Modality(
        latent=inputs["latent"].to(dtype), sigma=sigma.clone(), timesteps=sigma.view(1, 1).clone(),
        positions=inputs["positions"], context=inputs["context"].to(dtype))


def conditioning_by_module(engine: blk.Engine, model, dtype, sigma, scale_multiplier: float) -> dict:
    """The sinusoid, both embedder stages and the modulation vector of the main and the prompt AdaLN, module by module.
    The modules' own forward is what the preprocessor's functional path computes; this is the check on that."""
    torch = engine.torch
    timestep = sigma * scale_multiplier  # what the preprocessor forms: base timestep (1.0) * sigma * multiplier
    out = {}
    for tag, adaln in (("t", model.adaln_single), ("p", model.prompt_adaln_single)):
        projection = adaln.emb.time_proj(timestep)  # (1, 256) float32: the engine forms the sinusoid in float32
        embedder = adaln.emb.timestep_embedder
        h1 = embedder.linear_1(projection.to(dtype))
        emb = embedder.linear_2(embedder.act(h1))
        modulation = adaln.linear(adaln.silu(emb))
        if tag == "t":
            out["t_proj"] = projection
        out[f"{tag}_h1"], out[f"{tag}_emb"] = h1, emb
        out["mod" if tag == "t" else "prompt_mod"] = modulation.view(1, 1, -1)
    return out


def output_head(engine: blk.Engine, parts: Parts, model, x, embedded_timestep, eps: float):
    """The engine's output head, stage by stage: shift and scale from the table and the embedded timestep, the modulated
    LayerNorm (the engine's own function), then the output projection."""
    table = model.scale_shift_table[None, None].to(device=x.device, dtype=x.dtype)
    values = table + embedded_timestep[:, :, None]
    shift, scale = values[:, :, 0], values[:, :, 1]
    normed = parts.kernels.layer_norm_modulate([x.clone()], shift, scale, eps, frames=True)
    velocity = model.proj_out(normed)
    return shift, scale, normed, velocity


# ------------------------------------------------------------------------------------------------- one forward
def forward(engine: blk.Engine, parts: Parts, checkpoint: blk.Checkpoint, cfg: dict, model, inputs: dict, dtype, layers: int,
            tables, with_cache_path: bool, label: str) -> dict:
    """The engine's video forward on the CPU. Returns the preprocessor's output, the hidden state after the input
    projection, after every block, the output head's stages, and (when asked) the same chain with the preprocessor's own
    RoPE cache instead of the reference tables."""
    torch = engine.torch
    scale_multiplier = float(cfg["timestep_scale_multiplier"])
    eps = cfg["norm_eps"]
    with torch.no_grad():
        prepared = model.video_args_preprocessor.prepare(make_modality(engine, parts, inputs, dtype))
        by_module = conditioning_by_module(engine, model, dtype, inputs["sigma"], scale_multiplier)

        # the preprocessor's outputs are the same quantities as the module-by-module ones, bit for bit
        agreement = {
            "mod": blk.distance(prepared.timesteps, by_module["mod"]),
            "t_emb": blk.distance(prepared.embedded_timestep.reshape(1, -1), by_module["t_emb"]),
            "prompt_mod": blk.distance(prepared.prompt_timestep, by_module["prompt_mod"]),
        }
        if any(entry["max_abs"] != 0.0 for entry in agreement.values()):
            raise SystemExit(f"[{label}] the preprocessor and the module-by-module path disagree: {agreement}")
        if prepared.timesteps.shape != (1, 1, 9 * cfg["num_attention_heads"] * cfg["attention_head_dim"]):
            raise SystemExit(f"[{label}] unexpected modulation shape {tuple(prepared.timesteps.shape)}")

        states = {"reference": dataclasses.replace(prepared, x=prepared.x.clone(), positional_embeddings=tables)}
        if with_cache_path:
            states["cache"] = dataclasses.replace(prepared, x=prepared.x.clone())  # the preprocessor's own RoPE cache
        outputs = {name: [] for name in states}
        for index in range(layers):
            t0 = time.time()
            block, _ = blk.build_block(engine, checkpoint, index, dtype)
            built = time.time() - t0
            t0 = time.time()
            for name in states:
                video, _ = block(states[name], None)
                states[name] = video
                outputs[name].append(video.x.detach().to(torch.float32).clone())
            del block
            print(f"[{label} block {index:02d}] built {built:.1f}s, run {time.time() - t0:.1f}s; "
                  f"|x| mean {float(outputs['reference'][-1].abs().mean()):.3f}, max {float(outputs['reference'][-1].abs().max()):.1f}",
                  flush=True)

        heads = {}
        for name, state in states.items():
            shift, scale, normed, velocity = output_head(engine, parts, model, state.x, prepared.embedded_timestep, eps)
            engine_velocity = model._process_output(model.scale_shift_table, model.norm_out, model.proj_out, state.x.clone(),
                                                    prepared.embedded_timestep)
            same = blk.distance(velocity, engine_velocity)
            if same["max_abs"] != 0.0:
                raise SystemExit(f"[{label}] the engine's output head and the stage-wise recomputation disagree ({name}): {same}")
            heads[name] = {"out_shift": shift, "out_scale": scale, "out_norm": normed, "velocity": velocity}
    return {"prepared": prepared, "by_module": by_module, "agreement": agreement, "x0": prepared.x.detach().to(torch.float32).clone(),
            "blocks": outputs, "heads": heads}


def f32(tensor):
    import torch
    return tensor.detach().to(torch.float32).contiguous().clone()


def stats_of(tensor) -> dict:
    """The block tool's statistics; a one-element tensor has no sample deviation, so it records 0.0 rather than NaN (which is
    not valid JSON)."""
    if tensor.numel() > 1:
        return blk.stats(tensor)
    import hashlib
    import torch
    value = tensor.reshape(-1).to(torch.float64)
    return {"shape": list(tensor.shape), "l2": float(value.abs()), "absmax": float(value.abs()), "mean": float(value), "std": 0.0,
            "sha256_f32": hashlib.sha256(tensor.to(torch.float32).contiguous().numpy().tobytes()).hexdigest()}


# ------------------------------------------------------------------------------------------------------- main
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--grid", type=int, nargs=3, default=(2, 4, 8), metavar=("F", "H", "W"),
                        help="latent grid of video tokens, frames x height x width (default 2 4 8 = 64 tokens)")
    parser.add_argument("--context", type=int, default=32, help="text context tokens (default 32)")
    parser.add_argument("--seed", type=int, default=20261028)
    parser.add_argument("--sigma", type=float, default=0.9, help="noise level the modulation is computed for (default 0.9)")
    parser.add_argument("--layers", type=int, default=0, help="blocks to run (default: all of the checkpoint's; fewer is a smoke run)")
    parser.add_argument("--ckpts", default=None, help="checkpoint root (default ZETHUS_CKPTS_DIR or <repo>/ckpts)")
    parser.add_argument("--out-dir", default=str(REPO / "Temp" / "golden"), help="where the golden file is written")
    parser.add_argument("--summary", default=None, help="summary JSON (default native/tests/data/ltx25_transformer_golden.json; "
                                                         "a run with fewer layers than the checkpoint writes none unless asked)")
    parser.add_argument("--threads", type=int, default=0, help="CPU threads (0: the interpreter's default)")
    parser.add_argument("--skip-bf16", action="store_true", help="skip the bfloat16 chain (and the noise floor it measures)")
    parser.add_argument("--skip-cache-path", action="store_true", help="skip the chain with the preprocessor's own RoPE cache")
    options = parser.parse_args()

    started = time.time()
    blk.prepare_cpu_environment()
    engine = blk.Engine()
    torch = engine.torch
    if options.threads > 0:
        torch.set_num_threads(options.threads)
    parts = Parts(engine)
    checkpoint_path = blk.find_checkpoint(options.ckpts)
    checkpoint = blk.Checkpoint(checkpoint_path, torch)
    cfg = checkpoint.transformer_config()
    heads, head_dim = cfg["num_attention_heads"], cfg["attention_head_dim"]
    dim = heads * head_dim
    total_layers = cfg["num_layers"]
    layers = options.layers or total_layers
    if layers > total_layers:
        raise SystemExit(f"--layers {layers} is more than the checkpoint's {total_layers} blocks")
    full = layers == total_layers
    tokens = options.grid[0] * options.grid[1] * options.grid[2]
    name = f"ltx25_transformer_t{tokens}_s{options.context}" + ("" if full else f"_L{layers}")
    print(f"[golden] checkpoint {checkpoint_path.name}; {layers} of {total_layers} blocks; {tokens} tokens "
          f"({'x'.join(map(str, options.grid))}), {options.context} context tokens; dim {dim}, {heads} heads; rope {cfg['rope_type']}; "
          f"threads {torch.get_num_threads()}", flush=True)

    # ------------------------------------------------------------------------------- inputs (all float32)
    rope_type = engine.rope.LTXRopeType(cfg["rope_type"])
    positions = blk.make_positions(torch, options.grid)
    grid_generator = (engine.rope.generate_freq_grid_np if cfg.get("frequencies_precision") == "float64"
                      else engine.rope.generate_freq_grid_pytorch)
    max_pos = list(cfg["positional_embedding_max_pos"])
    cos, sin = engine.rope.precompute_freqs_cis(
        positions, dim=dim, out_dtype=torch.float32, theta=cfg["positional_embedding_theta"], max_pos=max_pos,
        use_middle_indices_grid=cfg["use_middle_indices_grid"], num_attention_heads=heads, rope_type=rope_type,
        freq_grid_generator=grid_generator)
    exact_cos, exact_sin = blk.rope_tables_from_definition(torch, positions, dim, heads, cfg["positional_embedding_theta"], max_pos)
    rope_tables = {"cos_vs_float64_definition": blk.distance(cos, exact_cos), "sin_vs_float64_definition": blk.distance(sin, exact_sin)}
    print(f"[golden] RoPE tables vs their float64 definition: cos {rope_tables['cos_vs_float64_definition']}, "
          f"sin {rope_tables['sin_vs_float64_definition']}", flush=True)
    tables = (cos, sin)
    inputs = {
        "latent": blk.seeded_normal(torch, (1, tokens, cfg["in_channels"]), options.seed),
        "context": blk.seeded_normal(torch, (1, options.context, cfg["cross_attention_dim"]), options.seed + 1),
        "positions": positions,
        "sigma": torch.tensor([options.sigma], dtype=torch.float32),
    }

    # ------------------------------------------------------------------------------------ float32 forward
    t0 = time.time()
    model32 = build_head(engine, parts, checkpoint, cfg, torch.float32)
    print(f"[golden] float32 head built in {time.time() - t0:.1f}s", flush=True)
    run32 = forward(engine, parts, checkpoint, cfg, model32, inputs, torch.float32, layers, tables,
                    with_cache_path=not options.skip_cache_path, label="f32")
    reference_head = run32["heads"]["reference"]
    print(f"[golden] float32 forward done; velocity |mean| {float(reference_head['velocity'].abs().mean()):.4f}, "
          f"max {float(reference_head['velocity'].abs().max()):.3f}", flush=True)

    # ---------------------------------------------------------------- the preprocessor's own RoPE cache
    cache_path = None
    if "cache" in run32["blocks"]:
        per_block = [blk.distance(run32["blocks"]["cache"][i], run32["blocks"]["reference"][i]) for i in range(layers)]
        cache_path = {
            "per_block_vs_reference": per_block,
            "velocity_vs_reference": blk.distance(run32["heads"]["cache"]["velocity"], reference_head["velocity"]),
            "out_norm_vs_reference": blk.distance(run32["heads"]["cache"]["out_norm"], reference_head["out_norm"]),
        }
        print(f"[golden] engine RoPE cache path vs reference tables: velocity {cache_path['velocity_vs_reference']}", flush=True)

    # --------------------------------------------------------------------------- the engine's bfloat16 chain
    noise_floor = {}
    velocity_bf16 = None
    if not options.skip_bf16:
        t0 = time.time()
        model16 = build_head(engine, parts, checkpoint, cfg, torch.bfloat16)
        run16 = forward(engine, parts, checkpoint, cfg, model16, inputs, torch.bfloat16, layers, tables, with_cache_path=False,
                        label="bf16")
        by32, by16 = run32["by_module"], run16["by_module"]
        for stage in ("t_proj", "t_h1", "t_emb", "mod", "p_h1", "p_emb", "prompt_mod"):
            noise_floor[stage] = blk.distance(by16[stage], by32[stage])
        noise_floor["x0"] = blk.distance(run16["x0"], run32["x0"])
        for i in range(layers):
            noise_floor[block_stage(i)] = blk.distance(run16["blocks"]["reference"][i], run32["blocks"]["reference"][i])
        for stage in OUTPUT_HEAD:
            noise_floor[stage] = blk.distance(run16["heads"]["reference"][stage], reference_head[stage])
        velocity_bf16 = f32(run16["heads"]["reference"]["velocity"])
        print(f"[golden] bfloat16 chain {time.time() - t0:.1f}s; engine bf16 vs f32: velocity rel_l2 {noise_floor['velocity']['rel_l2']:.3e}, "
              f"last block rel_l2 {noise_floor[block_stage(layers - 1)]['rel_l2']:.3e}", flush=True)
        del model16, run16

    # ------------------------------------------------------------------------------------- the golden file
    tensors = {key: inputs[key].contiguous() for key in INPUTS}
    tensors["x0"] = run32["x0"]
    for stage in ("t_proj", "t_h1", "t_emb", "mod", "p_h1", "p_emb", "prompt_mod"):
        tensors[stage] = f32(run32["by_module"][stage])
    tensors["cos"], tensors["sin"] = cos.contiguous(), sin.contiguous()
    for i in range(layers):
        tensors[block_stage(i)] = run32["blocks"]["reference"][i]
    for stage in OUTPUT_HEAD:
        tensors[stage] = f32(reference_head[stage])
    if velocity_bf16 is not None:
        tensors["velocity_bf16"] = velocity_bf16
    order = stage_order(layers)
    missing = [stage for stage in order if stage not in tensors]
    if missing:
        raise SystemExit(f"the run did not produce: {missing}")

    from safetensors.torch import save_file
    out_path = Path(options.out_dir) / (name + ".safetensors")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {"schema": SCHEMA, "layers": str(layers), "tokens": str(tokens), "context": str(options.context),
                "seed": str(options.seed), "sigma": str(options.sigma), "grid": "x".join(map(str, options.grid))}
    save_file({key: value.contiguous() for key, value in tensors.items()}, str(out_path), metadata=metadata)
    print(f"[golden] wrote {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)", flush=True)

    # ------------------------------------------------------------------------------------- the summary file
    summary_path = Path(options.summary) if options.summary else (REPO / "native" / "tests" / "data" / "ltx25_transformer_golden.json" if full else None)
    if summary_path is None:
        print("[golden] a run with fewer layers than the checkpoint writes no summary (use --summary to ask for one)")
        return 0
    entry = {
        "golden_file": {"name": out_path.name, "bytes": out_path.stat().st_size, "sha256": blk.sha256_of(out_path)},
        "stage_order": order,
        "tensors": {key: stats_of(tensors[key]) for key in (*INPUTS, *order, *(["velocity_bf16"] if velocity_bf16 is not None else []))},
        "preprocessor_vs_module_path": run32["agreement"],
        "engine_bf16_vs_f32": noise_floor,
        "engine_rope_cache_path_vs_reference": cache_path,
    }
    summary = {
        "schema": SCHEMA,
        "reference": {
            "what": ("The engine's own LTX 2.5 Distilled video transformer (its video-only LTXModel with the real checkpoint "
                     "weights) run on the CPU on seeded inputs, the 48 blocks streamed one at a time; every stage recorded for "
                     "native comparison. The golden file is regenerated by native/tools/ltx_transformer_golden.py and is not "
                     "committed. The audio stream is not run."),
            "parameters": {"grid_frames_height_width": list(options.grid), "tokens": tokens, "context_tokens": options.context,
                           "seed": options.seed, "sigma": options.sigma, "timestep_scale_multiplier": cfg["timestep_scale_multiplier"],
                           "layers": layers, "dim": dim, "heads": heads, "head_dim": head_dim, "ffn_dim": 4 * dim,
                           "in_channels": cfg["in_channels"], "out_channels": cfg["out_channels"], "rope_type": cfg["rope_type"],
                           "norm_eps": cfg["norm_eps"], "frequencies_precision": cfg.get("frequencies_precision"),
                           "positional_embedding_theta": cfg["positional_embedding_theta"], "max_pos": max_pos,
                           "use_middle_indices_grid": cfg["use_middle_indices_grid"],
                           "timestep": "one modulation row for every token (uniform noise level), both AdaLN heads fed 1000 * sigma",
                           "rope": "the reference tables (precompute_freqs_cis), not the preprocessor's cache",
                           "keyframes": "none: no keyframe mask, so the absolute keyframe embedding is not applied",
                           "context": "already at the transformer's width (the text projection runs before the connector)"},
            "checkpoint": blk.manifest_record(),
            "engine_sources_sha256": {rel: blk.sha256_of(blk.ENGINE / rel) for rel in REFERENCE_SOURCES},
            "torch": torch.__version__,
            "rope_tables": rope_tables,
        },
        "golden": {name: entry},
        "seconds_last_run": round(time.time() - started, 1),
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[golden] wrote {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
# Regenerating this golden needs the reference models under backend/engine, and those import the Python memory manager: the package
# left the tree on 2026-12-20 (handoff Section 2), so this generator runs only from a checkout that still carries it. The golden it
# wrote is committed, and the native tests hold to it.
"""Golden tensors for the LTX 2.5 Distilled audio transformer stream, taken from the engine's own model code.

The native core runs the audio stream of LTX 2.5 Distilled on its own: the audio input projection, the audio timestep and
prompt conditioning, the one-axis RoPE, the 48 audio blocks (width 2048, 32 heads of 64, int8 ConvRot weights) and the audio
output head. It has to be judged against the engine, not against a re-derivation of it. This tool is the engine's side of
that comparison, the audio counterpart of ltx_transformer_golden.py (one forward, every stage recorded) and of
ltx_sampler_golden.py (the eight-step stage-one chain around that forward).

The engine supports this call. Its audio-only generator (models/ltx2/ltx_audio_tts.py) builds the model with
LTXAudioOnlyModelConfigurator and calls it as model(video=None, audio=...). In the joint audio/video model the audio blocks
also take part in the audio/video cross attention; that is the next step of the native work and is not in these goldens.

What is the engine's and what is this script's
  * The model (LTXAudioOnlyModelConfigurator, with the blocks left out), its audio preprocessor (patchify projection, timestep
    embedding, both AdaLN heads, RoPE), the 48 audio blocks (BasicAVTransformerBlock with the video stream switched off) and
    the audio output head are the engine's own code, imported as they are. The recorded tensors are what those produced.
  * The blocks are built the way ltx_block_golden.py builds them (stream="audio"): the int8 ConvRot linears dequantised the
    engine's way and run through the engine's own activation rotation. The audio feed-forward has biases, the video one has not.
  * The positions are the engine's own: AudioPatchifier(patch_size=1).get_patch_grid_bounds, the defaults the pipelines use
    (16 kHz, hop 160, downsampling 4, causal): (1, 1, tokens, 2) seconds, start and end of each latent frame.
  * The inputs are seeded random tensors and those positions, realistic in structure, not traced from a clip. The text
    context is a seeded tensor at the audio stream's context width (2048): the audio text connector is not run.
  * The chain runs the engine's own euler_denoising_loop with the audio latent in the loop's single state, with its ancestral
    Euler step, noiser, to_denoised and post_process_latent. In a joint run the ancestral noise generator is shared and draws the
    video tensor and then the audio tensor at every step; here the audio is the only tensor, so its draw of step i is the i-th
    draw of a generator seeded seed + 10000. That is this golden's convention, not a trace of a joint run.
  * No device is visible to this process (the HIP and CUDA runtimes are told so before torch is imported).

The two RoPE paths
  precompute_freqs_cis builds the reference tables; the model's own preprocessor builds a cache (build_rope_cache). For the
  video stream the two disagree (see RopeCacheFinding in ltx_block_golden.py). The golden follows the reference tables, which
  are what the model was trained with, and this tool also runs the forward with the preprocessor's own cache and records how
  far the final velocity is from the reference one, so the audio stream's figure is on record as well.

What is recorded about the engine itself
  * The engine's own bfloat16 forward against its float32 forward, stage by stage, and its bfloat16 chain against its float32
    chain per step: the noise floor a bfloat16 implementation sits on at every depth.
  * The preprocessor's outputs against the same quantities computed module by module (they must be identical), and the output
    head's function against the stage-wise recomputation recorded here (they must be identical).

Outputs
  --what     forward, chain or both (default both)
  --out-dir  where the golden files go (safetensors, float32 tensors), by default Temp/golden/ (not committed)
  --summary  a JSON record that is committed, default native/tests/data/ltx25_audio_golden.json: hashes of the golden files,
             tensor statistics, run parameters, digests of the engine sources, the noise floor, the RoPE-path measurement.
             A run of one part updates that part and keeps the other. A smoke run (fewer layers or steps than the full pass)
             writes no summary unless one is asked for.

Run this tool with the reference engine's interpreter (it needs torch and the engine's own imports), for example:

    <reference python> native/tools/ltx_audio_golden.py [--what forward|chain|both] [--tokens 125] [--context 32]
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
import ltx_sampler_golden as smp  # noqa: E402  (the engine's sampler pieces)
import ltx_transformer_golden as xf  # noqa: E402  (the stage names, statistics and the engine's model parts)

SCHEMA = "zethus.native.ltx_audio_golden/1"
REPO = blk.REPO
SUMMARY_FILE = REPO / "native" / "tests" / "data" / "ltx25_audio_golden.json"

REFERENCE_SOURCES = tuple(dict.fromkeys(xf.REFERENCE_SOURCES + smp.REFERENCE_SOURCES + (
    "models/ltx2/ltx_core/components/patchifiers.py",
    "models/ltx2/ltx_audio_tts.py",
)))

INPUTS = xf.INPUTS
CONDITIONING = xf.CONDITIONING
OUTPUT_HEAD = xf.OUTPUT_HEAD
block_stage = xf.block_stage
stage_order = xf.stage_order
CONDITIONING_STAGES = smp.CONDITIONING_STAGES

# The audio latent grid the engine's pipelines use: 16 kHz audio, hop 160, 4 spectrogram frames per latent frame.
LATENTS_PER_SECOND = 25
AUDIO_LATENT_CHANNELS = 8
AUDIO_MEL_BINS = 16
DEFAULT_TOKENS = 125  # five seconds of audio


@dataclasses.dataclass(frozen=True)
class AudioDims:
    """The audio stream's shape, from the audio_* entries of the checkpoint's config."""
    heads: int
    head_dim: int
    context_dim: int
    in_channels: int
    out_channels: int
    max_pos: tuple
    ff_bias: bool

    @property
    def dim(self) -> int:
        return self.heads * self.head_dim

    @staticmethod
    def from_config(cfg: dict) -> "AudioDims":
        return AudioDims(heads=cfg["audio_num_attention_heads"], head_dim=cfg["audio_attention_head_dim"],
                         context_dim=cfg["audio_cross_attention_dim"], in_channels=cfg.get("audio_in_channels", 128),
                         out_channels=cfg.get("audio_out_channels", 128),
                         max_pos=tuple(cfg.get("audio_positional_embedding_max_pos", [20])),
                         ff_bias=cfg.get("audio_ff_bias", True))


def audio_positions(torch, tokens: int):
    """(1, 1, tokens, 2) start and end seconds of the audio latent frames, from the engine's own patchifier with the defaults
    its pipelines use."""
    from models.ltx2.ltx_core.components.patchifiers import AudioPatchifier
    from models.ltx2.ltx_core.types import AudioLatentShape
    shape = AudioLatentShape(batch=1, channels=AUDIO_LATENT_CHANNELS, frames=tokens, mel_bins=AUDIO_MEL_BINS)
    positions = AudioPatchifier(patch_size=1).get_patch_grid_bounds(shape)
    if tuple(positions.shape) != (1, 1, tokens, 2):
        raise SystemExit(f"the engine's audio patchifier returned positions of shape {tuple(positions.shape)}, expected (1, 1, {tokens}, 2)")
    return positions.to(torch.float32).contiguous()


# --------------------------------------------------------------------------------------------- the engine's model
def build_audio_head(engine: blk.Engine, parts: xf.Parts, checkpoint: blk.Checkpoint, cfg: dict, dtype):
    """The engine's audio-only LTXModel without any block (num_layers 0), its own input and output parts filled with the real
    weights: audio_patchify_proj, audio_adaln_single, audio_prompt_adaln_single, audio_scale_shift_table, audio_proj_out."""
    torch = engine.torch
    with torch.device("meta"):
        model = parts.configurator.LTXAudioOnlyModelConfigurator.from_config({"transformer": {**cfg, "num_layers": 0}})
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
    if not hasattr(model, "audio_args_preprocessor"):
        raise SystemExit("the engine's audio-only model has no audio_args_preprocessor")
    return model.eval()


def conditioning_by_module(engine: blk.Engine, model, dtype, sigma, scale_multiplier: float) -> dict:
    """The sinusoid, both embedder stages and the modulation vector of the audio and the audio prompt AdaLN, module by module.
    The modules' own forward is what the preprocessor's functional path computes; this is the check on that."""
    timestep = sigma * scale_multiplier  # what the preprocessor forms: base timestep (1.0) * sigma * multiplier
    out = {}
    for tag, adaln in (("t", model.audio_adaln_single), ("p", model.audio_prompt_adaln_single)):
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


def output_head(engine: blk.Engine, parts: xf.Parts, model, x, embedded_timestep, eps: float):
    """The engine's audio output head, stage by stage: shift and scale from the table and the embedded timestep, the modulated
    LayerNorm (the engine's own function), then the output projection."""
    table = model.audio_scale_shift_table[None, None].to(device=x.device, dtype=x.dtype)
    values = table + embedded_timestep[:, :, None]
    shift, scale = values[:, :, 0], values[:, :, 1]
    normed = parts.kernels.layer_norm_modulate([x.clone()], shift, scale, eps, frames=True)
    velocity = model.audio_proj_out(normed)
    return shift, scale, normed, velocity


def forward(engine: blk.Engine, parts: xf.Parts, checkpoint: blk.Checkpoint, cfg: dict, dims: AudioDims, model, inputs: dict, dtype,
            layers: int, tables, with_cache_path: bool, label: str) -> dict:
    """The engine's audio-only forward on the CPU. Returns the preprocessor's output, the hidden state after the input
    projection, after every block, the output head's stages, and (when asked) the same chain with the preprocessor's own RoPE
    cache instead of the reference tables."""
    torch = engine.torch
    scale_multiplier = float(cfg["timestep_scale_multiplier"])
    eps = cfg["norm_eps"]
    with torch.no_grad():
        prepared = model.audio_args_preprocessor.prepare(xf.make_modality(engine, parts, inputs, dtype))
        by_module = conditioning_by_module(engine, model, dtype, inputs["sigma"], scale_multiplier)

        # the preprocessor's outputs are the same quantities as the module-by-module ones, bit for bit
        agreement = {
            "mod": blk.distance(prepared.timesteps, by_module["mod"]),
            "t_emb": blk.distance(prepared.embedded_timestep.reshape(1, -1), by_module["t_emb"]),
            "prompt_mod": blk.distance(prepared.prompt_timestep, by_module["prompt_mod"]),
        }
        if any(entry["max_abs"] != 0.0 for entry in agreement.values()):
            raise SystemExit(f"[{label}] the preprocessor and the module-by-module path disagree: {agreement}")
        if prepared.timesteps.shape != (1, 1, 9 * dims.dim):
            raise SystemExit(f"[{label}] unexpected modulation shape {tuple(prepared.timesteps.shape)}")
        if prepared.x.shape != (1, inputs["latent"].shape[1], dims.dim):
            raise SystemExit(f"[{label}] unexpected projected input shape {tuple(prepared.x.shape)}")

        states = {"reference": dataclasses.replace(prepared, x=prepared.x.clone(), positional_embeddings=tables)}
        if with_cache_path:
            states["cache"] = dataclasses.replace(prepared, x=prepared.x.clone())  # the preprocessor's own RoPE cache
        outputs = {name: [] for name in states}
        for index in range(layers):
            t0 = time.time()
            block, _ = blk.build_block(engine, checkpoint, index, dtype, stream="audio")
            built = time.time() - t0
            t0 = time.time()
            for name in states:
                video, audio = block(None, states[name])
                if video is not None:
                    raise SystemExit(f"[{label}] block {index}: the audio-only call returned a video state")
                states[name] = audio
                outputs[name].append(audio.x.detach().to(torch.float32).clone())
            del block
            print(f"[{label} block {index:02d}] built {built:.1f}s, run {time.time() - t0:.1f}s; "
                  f"|x| mean {float(outputs['reference'][-1].abs().mean()):.3f}, max {float(outputs['reference'][-1].abs().max()):.1f}",
                  flush=True)

        heads = {}
        for name, state in states.items():
            shift, scale, normed, velocity = output_head(engine, parts, model, state.x, prepared.embedded_timestep, eps)
            engine_velocity = model._process_output(model.audio_scale_shift_table, model.audio_norm_out, model.audio_proj_out,
                                                    state.x.clone(), prepared.embedded_timestep)
            same = blk.distance(velocity, engine_velocity)
            if same["max_abs"] != 0.0:
                raise SystemExit(f"[{label}] the engine's output head and the stage-wise recomputation disagree ({name}): {same}")
            heads[name] = {"out_shift": shift, "out_scale": scale, "out_norm": normed, "velocity": velocity}
    return {"prepared": prepared, "by_module": by_module, "agreement": agreement, "x0": prepared.x.detach().to(torch.float32).clone(),
            "blocks": outputs, "heads": heads}


def velocity_function(engine, parts, checkpoint, cfg, dims, model, dtype, layers, tables, positions, context, label, sink=None):
    """The engine's audio transformer as the sampler's velocity. `sink`, when given, receives per step the tensors that depend
    on the step's noise level and latent but not on the blocks: the input projection and the conditioning vectors."""
    torch = engine.torch

    def velocity_for(latent, sigma, step):
        inputs = {"latent": latent.to(torch.float32), "context": context, "positions": positions,
                  "sigma": sigma.reshape(1).to(torch.float32)}
        run = forward(engine, parts, checkpoint, cfg, dims, model, inputs, dtype, layers, tables, with_cache_path=False,
                      label=f"{label} step {step}")
        if sink is not None:
            sink[step] = {"x0": xf.f32(run["x0"]).reshape(latent.shape[-2], -1),
                          **{name: xf.f32(run["by_module"][name]).reshape(-1) for name in CONDITIONING_STAGES}}
        return run["heads"]["reference"]["velocity"]
    return velocity_for


def reference_tables(engine, cfg: dict, dims: AudioDims, positions):
    """cos/sin from the engine's own precompute_freqs_cis (float32 out, float64 frequencies as the config asks)."""
    torch = engine.torch
    rope_type = engine.rope.LTXRopeType(cfg["rope_type"])
    grid_generator = (engine.rope.generate_freq_grid_np if cfg.get("frequencies_precision") == "float64"
                      else engine.rope.generate_freq_grid_pytorch)
    return engine.rope.precompute_freqs_cis(
        positions, dim=dims.dim, out_dtype=torch.float32, theta=cfg["positional_embedding_theta"], max_pos=list(dims.max_pos),
        use_middle_indices_grid=cfg["use_middle_indices_grid"], num_attention_heads=dims.heads, rope_type=rope_type,
        freq_grid_generator=grid_generator)


def merge_summary(path: Path, section: str, value: dict, reference: dict, name: str | None = None) -> None:
    """Writes `value` as summary[section] (or summary[section][name]) and keeps the other parts of the file. The layout is the
    transformer golden's: forward goldens under "golden", the chain under "chain"."""
    summary = {}
    if path.exists():
        summary = json.loads(path.read_text(encoding="utf-8"))
    summary["schema"] = SCHEMA
    summary["reference"] = reference
    if name is None:
        summary[section] = value
    else:
        summary.setdefault(section, {})[name] = value
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[audio golden] wrote {path} ({section}{'.' + name if name else ''})", flush=True)


# ------------------------------------------------------------------------------------------------------- main
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--what", choices=("forward", "chain", "both"), default="both")
    parser.add_argument("--tokens", type=int, default=DEFAULT_TOKENS,
                        help=f"audio latent frames (default {DEFAULT_TOKENS}: five seconds at {LATENTS_PER_SECOND} per second)")
    parser.add_argument("--context", type=int, default=32, help="text context tokens (default 32)")
    parser.add_argument("--seed", type=int, default=20261028)
    parser.add_argument("--sigma", type=float, default=0.9, help="noise level the forward golden's modulation is computed for (default 0.9)")
    parser.add_argument("--layers", type=int, default=0, help="blocks to run (default: all of the checkpoint's; fewer is a smoke run)")
    parser.add_argument("--steps", type=int, default=0, help="chain steps to run (default: all 8 of stage one; fewer is a smoke run)")
    parser.add_argument("--ckpts", default=None, help="checkpoint root (default ZETHUS_CKPTS_DIR or <repo>/ckpts)")
    parser.add_argument("--out-dir", default=str(REPO / "Temp" / "golden"), help="where the golden files are written")
    parser.add_argument("--summary", default=str(SUMMARY_FILE))
    parser.add_argument("--threads", type=int, default=0, help="CPU threads (0: the interpreter's default)")
    parser.add_argument("--skip-bf16", action="store_true", help="skip the bfloat16 forward and chain (and the noise floor they measure)")
    parser.add_argument("--skip-cache-path", action="store_true", help="skip the forward with the preprocessor's own RoPE cache")
    options = parser.parse_args()

    started = time.time()
    blk.prepare_cpu_environment()
    engine = blk.Engine()
    torch = engine.torch
    if options.threads > 0:
        torch.set_num_threads(options.threads)
    parts = xf.Parts(engine)
    P = smp.Pieces(engine)
    from safetensors.torch import save_file

    checkpoint_path = blk.find_checkpoint(options.ckpts)
    checkpoint = blk.Checkpoint(checkpoint_path, torch)
    cfg = checkpoint.transformer_config()
    dims = AudioDims.from_config(cfg)
    total_layers = cfg["num_layers"]
    layers = options.layers or total_layers
    if layers > total_layers:
        raise SystemExit(f"--layers {layers} is more than the checkpoint's {total_layers} blocks")
    tokens = options.tokens
    summary_path = Path(options.summary)
    default_summary = summary_path == SUMMARY_FILE

    positions = audio_positions(torch, tokens)
    cos, sin = reference_tables(engine, cfg, dims, positions)
    exact_cos, exact_sin = blk.rope_tables_from_definition(torch, positions, dims.dim, dims.heads, cfg["positional_embedding_theta"],
                                                           list(dims.max_pos))
    rope_tables = {"cos_vs_float64_definition": blk.distance(cos, exact_cos), "sin_vs_float64_definition": blk.distance(sin, exact_sin)}
    print(f"[audio golden] checkpoint {checkpoint_path.name}; {layers} of {total_layers} blocks; {tokens} tokens, "
          f"{options.context} context tokens; dim {dims.dim}, {dims.heads} heads of {dims.head_dim}; rope {cfg['rope_type']}, "
          f"one axis, max_pos {list(dims.max_pos)}; threads {torch.get_num_threads()}", flush=True)
    print(f"[audio golden] RoPE tables vs their float64 definition: cos {rope_tables['cos_vs_float64_definition']}, "
          f"sin {rope_tables['sin_vs_float64_definition']}", flush=True)
    tables = (cos, sin)
    context = blk.seeded_normal(torch, (1, options.context, dims.context_dim), options.seed + 1)

    reference = {
        "what": ("The engine's own LTX 2.5 Distilled audio transformer stream (its audio-only LTXModel with the real checkpoint "
                 "weights, called with video=None) run on the CPU on seeded inputs and the engine's own audio positions, the 48 "
                 "blocks streamed one at a time; every stage recorded for native comparison, and the engine's own stage-one "
                 "sampling loop around it. The golden files are regenerated by native/tools/ltx_audio_golden.py and are not "
                 "committed. The audio/video cross attention is not run."),
        "checkpoint": blk.manifest_record(),
        "engine_sources_sha256": {rel: blk.sha256_of(blk.ENGINE / rel) for rel in REFERENCE_SOURCES},
        "torch": torch.__version__,
        "dims": {"dim": dims.dim, "heads": dims.heads, "head_dim": dims.head_dim, "context_dim": dims.context_dim,
                 "ffn_dim": 4 * dims.dim, "in_channels": dims.in_channels, "out_channels": dims.out_channels,
                 "max_pos": list(dims.max_pos), "ff_bias": dims.ff_bias, "layers": total_layers},
        "rope": {"rope_type": cfg["rope_type"], "frequencies_precision": cfg.get("frequencies_precision"),
                 "positional_embedding_theta": cfg["positional_embedding_theta"], "axes": 1,
                 "use_middle_indices_grid": cfg["use_middle_indices_grid"], "tables_vs_definition": rope_tables},
        "positions": {"source": "AudioPatchifier(patch_size=1).get_patch_grid_bounds, the pipelines' defaults",
                      "latents_per_second": LATENTS_PER_SECOND, "causal": True,
                      "first_frames_start_end_seconds": [[round(float(a), 6), round(float(b), 6)] for a, b in positions[0, 0, :4].tolist()]},
        "timestep_scale_multiplier": cfg["timestep_scale_multiplier"],
        "norm_eps": cfg["norm_eps"],
    }

    # =================================================================================================== forward golden
    if options.what in ("forward", "both"):
        full = layers == total_layers
        name = f"ltx25_audio_t{tokens}_s{options.context}" + ("" if full else f"_L{layers}")
        inputs = {"latent": blk.seeded_normal(torch, (1, tokens, dims.in_channels), options.seed),
                  "context": context, "positions": positions, "sigma": torch.tensor([options.sigma], dtype=torch.float32)}

        t0 = time.time()
        model32 = build_audio_head(engine, parts, checkpoint, cfg, torch.float32)
        print(f"[forward] float32 head built in {time.time() - t0:.1f}s", flush=True)
        head_parameters = {n: list(p.shape) for n, p in model32.named_parameters()}
        run32 = forward(engine, parts, checkpoint, cfg, dims, model32, inputs, torch.float32, layers, tables,
                        with_cache_path=not options.skip_cache_path, label="f32")
        reference_head = run32["heads"]["reference"]
        print(f"[forward] float32 forward done; velocity |mean| {float(reference_head['velocity'].abs().mean()):.4f}, "
              f"max {float(reference_head['velocity'].abs().max()):.3f}", flush=True)

        cache_path = None
        if "cache" in run32["blocks"]:
            per_block = [blk.distance(run32["blocks"]["cache"][i], run32["blocks"]["reference"][i]) for i in range(layers)]
            cache_path = {
                "per_block_vs_reference": per_block,
                "velocity_vs_reference": blk.distance(run32["heads"]["cache"]["velocity"], reference_head["velocity"]),
                "out_norm_vs_reference": blk.distance(run32["heads"]["cache"]["out_norm"], reference_head["out_norm"]),
            }
            print(f"[forward] engine RoPE cache path vs reference tables: velocity {cache_path['velocity_vs_reference']}", flush=True)

        noise_floor = {}
        velocity_bf16 = None
        if not options.skip_bf16:
            t0 = time.time()
            model16 = build_audio_head(engine, parts, checkpoint, cfg, torch.bfloat16)
            run16 = forward(engine, parts, checkpoint, cfg, dims, model16, inputs, torch.bfloat16, layers, tables,
                            with_cache_path=False, label="bf16")
            by32, by16 = run32["by_module"], run16["by_module"]
            for stage in ("t_proj", "t_h1", "t_emb", "mod", "p_h1", "p_emb", "prompt_mod"):
                noise_floor[stage] = blk.distance(by16[stage], by32[stage])
            noise_floor["x0"] = blk.distance(run16["x0"], run32["x0"])
            for i in range(layers):
                noise_floor[block_stage(i)] = blk.distance(run16["blocks"]["reference"][i], run32["blocks"]["reference"][i])
            for stage in OUTPUT_HEAD:
                noise_floor[stage] = blk.distance(run16["heads"]["reference"][stage], reference_head[stage])
            velocity_bf16 = xf.f32(run16["heads"]["reference"]["velocity"])
            print(f"[forward] bfloat16 forward {time.time() - t0:.1f}s; engine bf16 vs f32: velocity rel_l2 "
                  f"{noise_floor['velocity']['rel_l2']:.3e}, last block rel_l2 {noise_floor[block_stage(layers - 1)]['rel_l2']:.3e}",
                  flush=True)
            del model16, run16

        tensors = {key: inputs[key].contiguous() for key in INPUTS}
        tensors["x0"] = run32["x0"]
        for stage in ("t_proj", "t_h1", "t_emb", "mod", "p_h1", "p_emb", "prompt_mod"):
            tensors[stage] = xf.f32(run32["by_module"][stage])
        tensors["cos"], tensors["sin"] = cos.contiguous(), sin.contiguous()
        for i in range(layers):
            tensors[block_stage(i)] = run32["blocks"]["reference"][i]
        for stage in OUTPUT_HEAD:
            tensors[stage] = xf.f32(reference_head[stage])
        if velocity_bf16 is not None:
            tensors["velocity_bf16"] = velocity_bf16
        order = stage_order(layers)
        missing = [stage for stage in order if stage not in tensors]
        if missing:
            raise SystemExit(f"the run did not produce: {missing}")

        out_path = Path(options.out_dir) / (name + ".safetensors")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        metadata = {"schema": SCHEMA, "part": "forward", "layers": str(layers), "tokens": str(tokens), "context": str(options.context),
                    "seed": str(options.seed), "sigma": str(options.sigma)}
        save_file({key: value.contiguous() for key, value in tensors.items()}, str(out_path), metadata=metadata)
        print(f"[forward] wrote {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)", flush=True)

        if full or not default_summary:
            entry = {
                "golden_file": {"name": out_path.name, "bytes": out_path.stat().st_size, "sha256": blk.sha256_of(out_path)},
                "parameters": {"tokens": tokens, "context_tokens": options.context, "seed": options.seed, "sigma": options.sigma,
                               "layers": layers,
                               "timestep": "one modulation row for every token (uniform noise level), both AdaLN heads fed 1000 * sigma",
                               "rope": "the reference tables (precompute_freqs_cis), not the preprocessor's cache",
                               "context": "already at the audio stream's width (2048); the audio text connector is not run",
                               "layout": "latent [1, T, 128], context [1, S, 2048], positions [1, 1, T, 2], sigma [1]; then x0 [1, T, 2048], "
                                         "t_proj [1, 256], t_h1/t_emb [1, 2048], mod [1, 1, 18432], p_h1/p_emb, prompt_mod [1, 1, 4096], cos/sin "
                                         "[1, 32, T, 32], x_block00..47 [1, T, 2048], out_shift/out_scale [1, 1, 2048], out_norm [1, T, 2048], "
                                         "velocity [1, T, 128]"},
                "head_parameters": head_parameters,
                "stage_order": order,
                "tensors": {key: xf.stats_of(tensors[key]) for key in (*INPUTS, *order, *(["velocity_bf16"] if velocity_bf16 is not None else []))},
                "preprocessor_vs_module_path": run32["agreement"],
                "engine_bf16_vs_f32": noise_floor,
                "engine_rope_cache_path_vs_reference": cache_path,
                "seconds_last_run": round(time.time() - started, 1),
            }
            merge_summary(summary_path, "golden", entry, reference, name=name)
        else:
            print("[forward] a smoke run (fewer layers than the checkpoint) writes no summary (use --summary to ask for one)")
        del model32, run32

    # ===================================================================================================== chain golden
    if options.what in ("chain", "both"):
        sigmas_all = P.schedule("DISTILLED_SIGMA_VALUES")
        steps = options.steps or (len(sigmas_all) - 1)
        if steps > len(sigmas_all) - 1:
            raise SystemExit(f"--steps {steps} is more than stage one's {len(sigmas_all) - 1}")
        full = layers == total_layers and steps == len(sigmas_all) - 1
        sigmas = sigmas_all[: steps + 1].clone()
        if steps < len(sigmas_all) - 1:
            sigmas[-1] = 0.0  # a smoke run ends at the clean sample
        name = f"ltx25_audio_chain_t{tokens}_s{options.context}" + ("" if full else f"_L{layers}_N{steps}")
        shape = (1, tokens, dims.in_channels)
        mask = torch.ones(1, tokens, 1, dtype=torch.float32)
        print(f"[chain] {layers} of {total_layers} blocks; {steps} steps; {tokens} tokens, {options.context} context tokens", flush=True)

        # the initial state: pure noise at noise scale 1.0, through the engine's noiser
        state0 = P.noised(P.state(torch.zeros(shape), mask, positions), torch.Generator().manual_seed(options.seed), 1.0)
        latent_init = state0.latent.clone()
        noises = P.replay_noise(shape, torch.float32, options.seed + 10000, steps)

        t0 = time.time()
        model32 = build_audio_head(engine, parts, checkpoint, cfg, torch.float32)
        print(f"[chain] float32 head built in {time.time() - t0:.1f}s", flush=True)
        conditioning = {}
        velocity32 = velocity_function(engine, parts, checkpoint, cfg, dims, model32, torch.float32, layers, tables, positions, context,
                                       "f32", sink=conditioning)
        t0 = time.time()
        stepper = P.stepper("ancestral")
        final32, records32 = P.run_loop(sigmas, state0, stepper, velocity32, options.seed + 10000)
        print(f"[chain] float32 chain: {steps} steps in {time.time() - t0:.1f}s", flush=True)
        smp.check_against_loop(P, "chain f32", sigmas, stepper, noises, records32, final32, mask, positions, state0.clean_latent)

        tensors = {"sigmas": sigmas.clone(), "context": context.reshape(options.context, -1).contiguous(),
                   "positions": positions.reshape(1, tokens, 2).contiguous(), "latent_init": smp.rows(latent_init)}
        for i in range(steps):
            tensors[f"step{i:02d}_latent"] = smp.rows(records32[i][0])
            tensors[f"step{i:02d}_velocity"] = smp.rows(records32[i][1])
            tensors[f"step{i:02d}_denoised"] = smp.rows(records32[i][2])
            tensors[f"step{i:02d}_noise"] = smp.rows(noises[i])
            tensors[f"step{i:02d}_next"] = smp.rows(records32[i + 1][0] if i + 1 < steps else final32.latent)
            for stage, value in conditioning[i].items():
                tensors[f"step{i:02d}_{stage}"] = value

        engine_bf16 = None
        if not options.skip_bf16:
            t0 = time.time()
            model16 = build_audio_head(engine, parts, checkpoint, cfg, torch.bfloat16)
            velocity16 = velocity_function(engine, parts, checkpoint, cfg, dims, model16, torch.bfloat16, layers, tables, positions,
                                           context, "bf16")
            final16, records16 = smp.manual_chain(P, velocity16, sigmas, latent_init, mask, positions, noises, torch.bfloat16)
            print(f"[chain] bfloat16 chain: {steps} steps in {time.time() - t0:.1f}s", flush=True)
            engine_bf16 = {"latent_after_step": [], "velocity": [], "denoised": []}
            for i in range(steps):
                nxt16 = records16[i + 1][0] if i + 1 < steps else final16.latent
                nxt32 = records32[i + 1][0] if i + 1 < steps else final32.latent
                engine_bf16["latent_after_step"].append(blk.distance(nxt16.to(torch.float32), nxt32))
                engine_bf16["velocity"].append(blk.distance(records16[i][1].to(torch.float32), records32[i][1]))
                engine_bf16["denoised"].append(blk.distance(records16[i][2].to(torch.float32), records32[i][2]))
                tensors[f"bf16_step{i:02d}_latent"] = smp.rows(records16[i][0])
                tensors[f"bf16_step{i:02d}_velocity"] = smp.rows(records16[i][1])
                tensors[f"bf16_step{i:02d}_next"] = smp.rows(nxt16)
            print("[chain] engine bf16 vs f32, latent after each step (rel_l2): "
                  + ", ".join(f"{d['rel_l2']:.2e}" for d in engine_bf16["latent_after_step"]), flush=True)
            del model16

        out_path = Path(options.out_dir) / (name + ".safetensors")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        metadata = {"schema": SCHEMA, "part": "chain", "layers": str(layers), "steps": str(steps), "tokens": str(tokens),
                    "context": str(options.context), "seed": str(options.seed)}
        save_file({key: value.contiguous() for key, value in tensors.items()}, str(out_path), metadata=metadata)
        print(f"[chain] wrote {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)", flush=True)

        if not full and default_summary:
            print("[chain] a smoke run (fewer layers or steps than the full pass) writes no summary (use --summary to ask for one)")
            return 0
        merge_summary(summary_path, "chain", {
            "golden_file": {"name": out_path.name, "bytes": out_path.stat().st_size, "sha256": blk.sha256_of(out_path)},
            "parameters": {"tokens": tokens, "context_tokens": options.context, "seed": options.seed,
                           "ancestral_noise_seed": options.seed + 10000, "steps": steps, "layers": layers,
                           "schedule": "DISTILLED_SIGMA_VALUES (stage one)", "rule": "ancestral Euler (eta 1, s_noise 1)",
                           "noise_scale": 1.0, "mask": "ones (no conditioning)", "guidance": "none: one transformer call per step",
                           "velocity": "the engine's float32 audio transformer on the CPU (this tool's forward), reference RoPE tables",
                           "noise": "the audio tensor is the loop's only state, so its draw of step i is the i-th draw of a generator "
                                    "seeded seed + 10000 (a joint run draws the video tensor first, then the audio one)",
                           "inputs": "latent: the engine's noiser on a zero state; context seeded at seed + 1; positions from the engine's "
                                     "audio patchifier",
                           "layout": "sigmas, context [S, 2048], positions [1, T, 2], latent_init [T, 128], per step step<ii>_latent "
                                     "(entering), _velocity, _denoised (after the blend), _noise, _next, and the float32 forward's _x0 [T, 2048], "
                                     "_t_proj, _t_h1, _t_emb, _mod, _p_h1, _p_emb, _prompt_mod (1-D); bf16_step<ii>_latent, _velocity, _next"},
            "engine_manual_composition_matches_loop": True,
            "engine_bf16_vs_f32": engine_bf16,
            "tensors": {key: xf.stats_of(value) for key, value in tensors.items()
                        if not key.startswith(("step", "bf16_step")) or key.endswith(("_velocity", "_next"))},
            "seconds_last_run": round(time.time() - started, 1),
        }, reference)
    return 0


if __name__ == "__main__":
    sys.exit(main())

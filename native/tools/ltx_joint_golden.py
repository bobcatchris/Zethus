#!/usr/bin/env python3
"""Golden tensors for the LTX 2.5 Distilled joint audio/video transformer forward, taken from the engine's own model code.

The native core runs the video stream (ltx_transformer_golden.py) and the audio stream (ltx_audio_golden.py) of LTX 2.5
Distilled on their own. The model the engine runs in production is the two of them together: in every one of the 48 blocks the
streams meet in the audio/video cross attention, two attentions that take their queries from one stream and their keys and values
from the other, each with its own modulation (one AdaLN pair per direction and stream), its own rotary embedding (one axis, the
time axis, 2048 wide) and its own gate. This tool is the engine's side of the comparison for that joint forward, with both
streams present, one level above the two single-stream goldens.

It builds the engine's own LTXModel in its audio/video form (LTXModelConfigurator, with the blocks left out), fills the input and
output parts of both streams and the four cross AdaLN singles with the real checkpoint's weights, then streams the 48
BasicAVTransformerBlocks through the CPU one at a time (stream="both" of ltx_block_golden.build_block) and records, for both
streams, what the engine produced at every point a native run can be checked.

What is the engine's and what is this script's
  * The model (its two preprocessors with their patchify projections, timestep embeddings, both AdaLN heads per stream, the
    cross AdaLN heads and the cross RoPE caches), the 48 joint blocks and both output heads are the engine's own code, imported
    as they are. The recorded tensors are what those produced.
  * The blocks are built the way ltx_block_golden.py builds them (int8 ConvRot linears dequantised the engine's way and run
    through the engine's own activation rotation); the five-row cross tables stay float32 like every other table.
  * The inputs are seeded random tensors and the engine's own positions (the video patch grid and AudioPatchifier's seconds).
    The text context of each stream is a seeded tensor at that stream's context width (4096 and 2048): the text connectors are
    not run. The two streams get different noise levels, so a stream that took the other one's timestep could not hide.
  * Where the engine does not expose a tensor, the tool records it by wrapping the engine's own method without changing what
    it computes: the state of each stream before the text cross attention and before the feed-forward (the boundaries of the
    audio/video phase) and each direction's attention output. The cross conditioning vectors are also computed module by module
    from the engine's own AdaLN modules and compared with the preprocessor's (bit for bit); the output heads likewise.
  * No device is visible to this process (the HIP and CUDA runtimes are told so before torch is imported).

What a block does, as the engine does it (and what the golden records)
  1. each stream: self attention (modulated, gated), then the text cross attention; the recorded pre_cross state is the result,
     what enters step 2.
  2. the audio/video cross attention: both directions read the states after step 1. v2a (audio queries, video keys and values)
     is computed first and held back, a2v (video queries, audio keys and values) is added to the video state with its gate, then
     the held v2a result is added to the audio state. The recorded post_cross state is the state after this step.
  3. each stream: feed-forward (modulated, gated).
  The a2v_out / v2a_out tensors are the attention modules' outputs (before the gate).

The two RoPE paths
  precompute_freqs_cis builds the reference tables; the preprocessors build a cache (build_rope_cache). The golden follows the
  reference tables (what the model was trained with) for the self attentions and for the cross attentions, and this tool also
  runs the forward with the preprocessors' own caches and records how far the final velocities are from the reference ones.

What is recorded about the engine itself
  * The engine's own bfloat16 forward against its float32 forward, stage by stage: the noise floor a bfloat16 implementation sits
    on at every depth, for both streams and for the cross phase. One bfloat16 chain is one draw of that noise, and at some stages
    (the cross attention outputs of the deep blocks, where a few tokens attend sharply) the draws differ by a factor of three. So
    the figure kept per stage is the largest over several draws: the chain on the golden's inputs and --noise-realizations more
    chains, each on inputs whose latents are perturbed by --noise-perturbation (relative), every bfloat16 chain measured against
    the float32 chain of its own inputs. Each realisation's figure is recorded as well.
  * The preprocessors' outputs against the same quantities computed module by module, and the output heads' function against the
    stage-wise recomputation recorded here (they must be identical; the tool stops if they are not).

Outputs
  --out-dir  where the golden file goes (safetensors, float32 tensors), by default Temp/golden/ (not committed)
  --summary  a JSON record that is committed, default native/tests/data/ltx25_joint_golden.json: hash of the golden file, tensor
             statistics, run parameters, digests of the engine sources, the noise floor, the RoPE-path measurement. A smoke run
             (fewer layers than the checkpoint) writes no summary unless one is asked for.

Run this tool with the reference engine's interpreter (it needs torch and the engine's own imports), for example:

    <reference python> native/tools/ltx_joint_golden.py [--grid 8 2 4] [--audio-tokens 67] [--context 32]
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ltx_audio_golden as aud  # noqa: E402  (the audio dims, positions and reference tables)
import ltx_block_golden as blk  # noqa: E402  (the engine bring-up, checkpoint reader and block builder this tool shares)
import ltx_transformer_golden as xf  # noqa: E402  (the stage statistics, the engine's model parts and the video output head)

SCHEMA = "zethus.native.ltx_joint_golden/1"
REPO = blk.REPO
SUMMARY_FILE = REPO / "native" / "tests" / "data" / "ltx25_joint_golden.json"

REFERENCE_SOURCES = tuple(dict.fromkeys(xf.REFERENCE_SOURCES + (
    "models/ltx2/ltx_core/components/patchifiers.py",
)))

STREAMS = ("v", "a")
STREAM_NAMES = {"v": "video", "a": "audio"}

# The stages of one forward in the order a native run meets them. Every tensor is stored as float32.
INPUTS = tuple(f"{p}_{key}" for p in STREAMS for key in ("latent", "context", "positions", "sigma"))
# per stream: the input projection, the main AdaLN (sinusoid, embedder stages, modulation), the prompt AdaLN, the self RoPE tables
# and the two cross AdaLN heads (scale/shift "cs", gate "cg") with the cross RoPE tables
CONDITIONING = ("x0", "t_proj", "t_h1", "t_emb", "mod", "p_h1", "p_emb", "prompt_mod", "cos", "sin",
                "cs_proj", "cs_h1", "cs_emb", "cs_mod", "cg_proj", "cg_h1", "cg_emb", "cg_mod", "cross_cos", "cross_sin")
OUTPUT_HEAD = ("out_shift", "out_scale", "out_norm", "velocity")
# per block, in the order a native run meets them
BLOCK_STAGES = ("v_pre_cross", "a_pre_cross", "a2v_out", "v2a_out", "v_post_cross", "a_post_cross", "v_block", "a_block")


def block_stage(name: str, index: int) -> str:
    return f"{name}{index:02d}"


def stage_order(layers: int) -> list[str]:
    order = [f"{p}_{stage}" for p in STREAMS for stage in CONDITIONING]
    for index in range(layers):
        order.extend(block_stage(stage, index) for stage in BLOCK_STAGES)
    order.extend(f"{p}_{stage}" for p in STREAMS for stage in OUTPUT_HEAD)
    return order


def make_modality(engine: blk.Engine, parts: xf.Parts, inputs: dict, dtype, p: str):
    return xf.make_modality(engine, parts, {key: inputs[f"{p}_{key}"] for key in ("latent", "context", "positions", "sigma")}, dtype)


# ------------------------------------------------------------------------------------------------ engine parts
def build_joint_head(engine: blk.Engine, parts: xf.Parts, checkpoint: blk.Checkpoint, cfg: dict, dtype):
    """The engine's audio/video LTXModel without any block (num_layers 0), its own input and output parts for both streams and
    the four cross AdaLN singles filled with the real weights."""
    torch = engine.torch
    with torch.device("meta"):
        model = parts.configurator.LTXModelConfigurator.from_config({"transformer": {**cfg, "num_layers": 0}})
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
    for attr in ("video_args_preprocessor", "audio_args_preprocessor"):
        if type(getattr(model, attr)).__name__ != "MultiModalTransformerArgsPreprocessor":
            raise SystemExit(f"the engine's audio/video model has a {type(getattr(model, attr)).__name__} as its {attr}, "
                             "not the multimodal one (it would not produce the cross conditioning)")
    return model.eval()


def conditioning_by_module(engine: blk.Engine, model, dtype, sigma, scale_multiplier: float, gate_multiplier: float, p: str) -> dict:
    """The sinusoid, both embedder stages and the modulation vector of the main AdaLN, the prompt AdaLN and the two cross AdaLN
    heads (scale/shift and gate) of one stream, module by module. The modules' own forward is what the preprocessor's functional
    path computes; this is the check on that. Each stream's cross vectors are formed from its own noise level."""
    names = {"v": ("adaln_single", "prompt_adaln_single", "av_ca_video_scale_shift_adaln_single", "av_ca_a2v_gate_adaln_single"),
             "a": ("audio_adaln_single", "audio_prompt_adaln_single", "av_ca_audio_scale_shift_adaln_single", "av_ca_v2a_gate_adaln_single")}[p]
    heads = (("t", names[0], scale_multiplier, "mod"), ("p", names[1], scale_multiplier, "prompt_mod"),
             ("cs", names[2], scale_multiplier, "cs_mod"), ("cg", names[3], gate_multiplier, "cg_mod"))
    out = {}
    for tag, attribute, multiplier, modulation_name in heads:
        adaln = getattr(model, attribute)
        projection = adaln.emb.time_proj(sigma * multiplier)  # (1, 256) float32: the engine forms the sinusoid in float32
        embedder = adaln.emb.timestep_embedder
        h1 = embedder.linear_1(projection.to(dtype))
        emb = embedder.linear_2(embedder.act(h1))
        modulation = adaln.linear(adaln.silu(emb))
        if tag != "p":  # the prompt head's sinusoid is the main one's
            out[f"{tag}_proj"] = projection
        out[f"{tag}_h1"], out[f"{tag}_emb"] = h1, emb
        out[modulation_name] = modulation.view(1, 1, -1)
    return out


def output_head(engine: blk.Engine, parts: xf.Parts, model, p: str, x, embedded_timestep, eps: float):
    """One stream's output head, stage by stage (the single-stream goldens' functions)."""
    if p == "v":
        return xf.output_head(engine, parts, model, x, embedded_timestep, eps)
    return aud.output_head(engine, parts, model, x, embedded_timestep, eps)


def engine_output(model, p: str, x, embedded_timestep):
    if p == "v":
        return model._process_output(model.scale_shift_table, model.norm_out, model.proj_out, x, embedded_timestep)
    return model._process_output(model.audio_scale_shift_table, model.audio_norm_out, model.audio_proj_out, x, embedded_timestep)


class JointSpy:
    """Records, for one joint block, the tensors the engine does not return: each stream's state as it enters the audio/video
    cross attention, that is after its self attention and its text cross attention (v_pre_cross, a_pre_cross), and as it enters
    the feed-forward, that is after the audio/video cross attention (v_post_cross, a_post_cross), and the outputs of the two
    audio/video cross attentions (a2v_out, v2a_out). It wraps the engine's own methods and forwards to them unchanged; the order
    of the engine's calls (video then audio) is what tells the streams apart."""

    def __init__(self, torch, block) -> None:
        self.torch = torch
        self.block = block
        self.records: dict = {}
        self._handles: list = []
        self._text_calls = 0
        self._ffn_calls = 0

    def _keep(self, name: str, tensor) -> None:
        if name in self.records:
            raise SystemExit(f"the block recorded {name} twice")
        self.records[name] = tensor.detach().to(self.torch.float32).clone()

    def attach(self) -> None:
        block = self.block
        original_text = block._apply_text_cross_attention
        original_ffn = block._gated_ffn

        def text_cross_attention(*args, **kwargs):
            if self._text_calls > 1:
                raise SystemExit("the block ran the text cross attention more than twice")
            name = ("v_pre_cross", "a_pre_cross")[self._text_calls]
            self._text_calls += 1
            result = original_text(*args, **kwargs)  # adds the text cross attention to its first argument, in place
            self._keep(name, args[0])
            return result

        def gated_ffn(ffn, x_list, gate, residual):
            if self._ffn_calls > 1:
                raise SystemExit("the block ran the feed-forward more than twice")
            name = ("v_post_cross", "a_post_cross")[self._ffn_calls]
            self._ffn_calls += 1
            self._keep(name, residual)  # the feed-forward adds to its residual in place, after this
            return original_ffn(ffn, x_list, gate, residual)

        block._apply_text_cross_attention = text_cross_attention
        block._gated_ffn = gated_ffn
        for module, name in ((block.audio_to_video_attn, "a2v_out"), (block.video_to_audio_attn, "v2a_out")):
            self._handles.append(module.register_forward_hook(lambda m, a, kw, output, name=name: self._keep(name, output), with_kwargs=True))

    def detach(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        for attribute in ("_apply_text_cross_attention", "_gated_ffn"):
            if attribute in self.block.__dict__:
                delattr(self.block, attribute)
        if self._text_calls != 2 or self._ffn_calls != 2:
            raise SystemExit(f"the joint block made {self._text_calls} text cross attention and {self._ffn_calls} feed-forward calls, "
                             "not one per stream")
        missing = [name for name in ("v_pre_cross", "a_pre_cross", "v_post_cross", "a_post_cross", "a2v_out", "v2a_out")
                   if name not in self.records]
        if missing:
            raise SystemExit(f"the joint block did not produce: {missing}")


# ------------------------------------------------------------------------------------------------- one forward
def forward(engine: blk.Engine, parts: xf.Parts, checkpoint: blk.Checkpoint, cfg: dict, model, inputs: dict, dtype, layers: int,
            tables: dict, cross_tables: dict, with_cache_path: bool, label: str) -> dict:
    """The engine's joint forward on the CPU. Returns the preprocessors' outputs, the hidden state of both streams after the
    input projection, after every block (with the recorded cross-phase boundaries), the output heads' stages, and (when asked)
    the same chain with the preprocessors' own RoPE caches instead of the reference tables."""
    torch = engine.torch
    scale_multiplier = float(cfg["timestep_scale_multiplier"])
    gate_multiplier = float(model.av_ca_timestep_scale_multiplier)
    eps = cfg["norm_eps"]
    preprocessors = {"v": model.video_args_preprocessor, "a": model.audio_args_preprocessor}
    dims = {"v": cfg["num_attention_heads"] * cfg["attention_head_dim"], "a": aud.AudioDims.from_config(cfg).dim}
    with torch.no_grad():
        prepared, by_module, agreement = {}, {}, {}
        for p in STREAMS:
            prepared[p] = preprocessors[p].prepare(make_modality(engine, parts, inputs, dtype, p))
            by_module[p] = conditioning_by_module(engine, model, dtype, inputs[f"{p}_sigma"], scale_multiplier, gate_multiplier, p)
            args, modules = prepared[p], by_module[p]
            # the preprocessor's outputs are the same quantities as the module-by-module ones, bit for bit
            agreement[p] = {
                "mod": blk.distance(args.timesteps, modules["mod"]),
                "t_emb": blk.distance(args.embedded_timestep.reshape(1, -1), modules["t_emb"]),
                "prompt_mod": blk.distance(args.prompt_timestep, modules["prompt_mod"]),
                "cs_mod": blk.distance(args.cross_scale_shift_timestep.reshape(1, 1, -1), modules["cs_mod"]),
                "cg_mod": blk.distance(args.cross_gate_timestep.reshape(1, 1, -1), modules["cg_mod"]),
            }
            if any(entry["max_abs"] != 0.0 for entry in agreement[p].values()):
                raise SystemExit(f"[{label}] the {STREAM_NAMES[p]} preprocessor and the module-by-module path disagree: {agreement[p]}")
            if args.timesteps.shape != (1, 1, 9 * dims[p]):
                raise SystemExit(f"[{label}] unexpected {STREAM_NAMES[p]} modulation shape {tuple(args.timesteps.shape)}")
            if args.cross_scale_shift_timestep.numel() != 4 * dims[p] or args.cross_gate_timestep.numel() != dims[p]:
                raise SystemExit(f"[{label}] unexpected {STREAM_NAMES[p]} cross modulation shapes "
                                 f"{tuple(args.cross_scale_shift_timestep.shape)}, {tuple(args.cross_gate_timestep.shape)}")
            if args.x.shape != (1, inputs[f"{p}_latent"].shape[1], dims[p]):
                raise SystemExit(f"[{label}] unexpected {STREAM_NAMES[p]} projected input shape {tuple(args.x.shape)}")

        def state_of(p: str, reference: bool):
            args = prepared[p]
            if reference:
                return dataclasses.replace(args, x=args.x.clone(), positional_embeddings=tables[p], cross_positional_embeddings=cross_tables[p])
            return dataclasses.replace(args, x=args.x.clone())  # the preprocessor's own RoPE caches

        states = {"reference": {p: state_of(p, True) for p in STREAMS}}
        if with_cache_path:
            states["cache"] = {p: state_of(p, False) for p in STREAMS}
        outputs = {name: {p: [] for p in STREAMS} for name in states}
        records: list[dict] = []
        for index in range(layers):
            t0 = time.time()
            block, _ = blk.build_block(engine, checkpoint, index, dtype, stream="both")
            built = time.time() - t0
            t0 = time.time()
            for name in states:
                spy = JointSpy(torch, block) if name == "reference" else None
                if spy is not None:
                    spy.attach()
                try:
                    video, audio = block(states[name]["v"], states[name]["a"])
                finally:
                    if spy is not None:
                        spy.detach()
                if video is None or audio is None:
                    raise SystemExit(f"[{label}] block {index}: the joint call dropped a stream")
                states[name] = {"v": video, "a": audio}
                for p in STREAMS:
                    outputs[name][p].append(states[name][p].x.detach().to(torch.float32).clone())
                if spy is not None:
                    records.append(spy.records)
            del block
            last = {p: outputs["reference"][p][-1] for p in STREAMS}
            print(f"[{label} block {index:02d}] built {built:.1f}s, run {time.time() - t0:.1f}s; "
                  f"video |x| mean {float(last['v'].abs().mean()):.3f} max {float(last['v'].abs().max()):.1f}; "
                  f"audio |x| mean {float(last['a'].abs().mean()):.3f} max {float(last['a'].abs().max()):.1f}", flush=True)

        heads = {}
        for name, state in states.items():
            heads[name] = {}
            for p in STREAMS:
                shift, scale, normed, velocity = output_head(engine, parts, model, p, state[p].x, prepared[p].embedded_timestep, eps)
                same = blk.distance(velocity, engine_output(model, p, state[p].x.clone(), prepared[p].embedded_timestep))
                if same["max_abs"] != 0.0:
                    raise SystemExit(f"[{label}] the engine's {STREAM_NAMES[p]} output head and the stage-wise recomputation "
                                     f"disagree ({name}): {same}")
                heads[name][p] = {"out_shift": shift, "out_scale": scale, "out_norm": normed, "velocity": velocity}
    return {"prepared": prepared, "by_module": by_module, "agreement": agreement,
            "x0": {p: prepared[p].x.detach().to(torch.float32).clone() for p in STREAMS},
            "blocks": outputs, "records": records, "heads": heads}


def cross_cache_finding(engine: blk.Engine, prepared: dict, cross_tables: dict, cfg: dict, cross_dim: int) -> dict:
    """The preprocessors build a cache for the cross RoPE too (build_rope_cache, one axis). Its application to a plain tensor
    against the reference tables' (what the golden follows), per stream; the same measurement the block tool makes for the
    three-axis self tables, where the two disagree."""
    torch = engine.torch
    rope_type = engine.rope.LTXRopeType(cfg["rope_type"])
    out = {}
    for p in STREAMS:
        try:
            tokens = cross_tables[p][0].shape[2]
            plain = blk.seeded_normal(torch, (1, tokens, cross_dim), 7)
            reference = plain.clone()
            engine.rope.apply_rotary_emb_inplace(reference, cross_tables[p], rope_type)
            cached = plain.clone()
            engine.rope.apply_rope_cache_inplace(cached, prepared[p].cross_positional_embeddings)
            out[STREAM_NAMES[p]] = blk.distance(cached, reference)
        except Exception as error:  # the cache path leans on engine helpers; record why it could not be measured
            out[STREAM_NAMES[p]] = {"unavailable": f"{type(error).__name__}: {str(error)[:200]}"}
    return out


def block_tensors(run: dict, layers: int) -> dict:
    """The per-block stages of a run's reference chain by name."""
    tensors = {}
    for index in range(layers):
        for stage, value in run["records"][index].items():
            tensors[block_stage(stage, index)] = value
        for p in STREAMS:
            tensors[block_stage(f"{p}_block", index)] = run["blocks"]["reference"][p][index]
    return tensors


def run_stages(run: dict, layers: int, cross: dict) -> dict:
    """Every recorded stage of a run (reference chain) by name, float32."""
    stages = {}
    for p in STREAMS:
        stages[f"{p}_x0"] = run["x0"][p]
        for stage, value in run["by_module"][p].items():
            stages[f"{p}_{stage}"] = xf.f32(value)
        stages[f"{p}_cross_cos"], stages[f"{p}_cross_sin"] = cross[p]
        for stage, value in run["heads"]["reference"][p].items():
            stages[f"{p}_{stage}"] = xf.f32(value)
    stages.update(block_tensors(run, layers))
    return stages


def reference_tables(engine: blk.Engine, cfg: dict, dim: int, heads: int, max_pos, positions, use_middle_indices_grid: bool):
    """cos/sin from the engine's own precompute_freqs_cis (float32 out, float64 frequencies as the config asks). The video
    stream's own tables follow the config's use_middle_indices_grid; the cross tables are always built on the bounds' middles."""
    torch = engine.torch
    rope_type = engine.rope.LTXRopeType(cfg["rope_type"])
    grid_generator = (engine.rope.generate_freq_grid_np if cfg.get("frequencies_precision") == "float64"
                      else engine.rope.generate_freq_grid_pytorch)
    return engine.rope.precompute_freqs_cis(
        positions, dim=dim, out_dtype=torch.float32, theta=cfg["positional_embedding_theta"], max_pos=list(max_pos),
        use_middle_indices_grid=use_middle_indices_grid, num_attention_heads=heads, rope_type=rope_type,
        freq_grid_generator=grid_generator)


# ------------------------------------------------------------------------------------------------------- main
def is_table(stage: str) -> bool:
    """The position tables are formed in float32 in every run: there is no bfloat16 version of them to compare."""
    return stage.endswith(("_cross_cos", "_cross_sin", "_cos", "_sin"))


def perturbed_inputs(torch, inputs: dict, relative: float, seed: int) -> dict:
    """The inputs with each stream's latent scaled elementwise by 1 + relative * N(0, 1): the same problem, with the roundings of a
    reduced-precision chain landing differently."""
    generator = torch.Generator().manual_seed(seed)
    moved = dict(inputs)
    for key in ("v_latent", "a_latent"):
        draw = torch.randn(inputs[key].shape, generator=generator, dtype=torch.float32)
        moved[key] = inputs[key] * (1.0 + relative * draw)
    return moved


def merge_noise(realizations: list) -> dict:
    """Per stage, the realisation with the largest relative L2 error (its figures as they were measured) and the relative L2 error of
    every realisation, in order (the first is the chain on the golden's own inputs)."""
    merged = {}
    for stage in realizations[0]:
        values = [realization[stage]["rel_l2"] for realization in realizations]
        worst = max(range(len(values)), key=values.__getitem__)
        merged[stage] = {**realizations[worst][stage], "rel_l2_by_realization": values}
    return merged


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--grid", type=int, nargs=3, default=(8, 2, 4), metavar=("F", "H", "W"),
                        help="latent grid of video tokens, frames x height x width (default 8 2 4 = 64 tokens)")
    parser.add_argument("--audio-tokens", type=int, default=67,
                        help="audio latent frames (default 67: as long as eight video latent frames, 2.68 s at 25 per second)")
    parser.add_argument("--context", type=int, default=32, help="text context tokens of each stream (default 32)")
    parser.add_argument("--seed", type=int, default=20261028)
    parser.add_argument("--sigma-video", type=float, default=0.9, help="the video stream's noise level (default 0.9)")
    parser.add_argument("--sigma-audio", type=float, default=0.6, help="the audio stream's noise level (default 0.6)")
    parser.add_argument("--layers", type=int, default=0, help="blocks to run (default: all of the checkpoint's; fewer is a smoke run)")
    parser.add_argument("--ckpts", default=None, help="checkpoint root (default ZETHUS_CKPTS_DIR or <repo>/ckpts)")
    parser.add_argument("--out-dir", default=str(REPO / "Temp" / "golden"), help="where the golden file is written")
    parser.add_argument("--summary", default=None, help="summary JSON (default native/tests/data/ltx25_joint_golden.json; "
                                                         "a run with fewer layers than the checkpoint writes none unless asked)")
    parser.add_argument("--threads", type=int, default=0, help="CPU threads (0: the interpreter's default)")
    parser.add_argument("--skip-bf16", action="store_true", help="skip the bfloat16 forward (and the noise floor it measures)")
    parser.add_argument("--noise-realizations", type=int, default=3,
                        help="more bfloat16-vs-float32 chains, each on inputs with perturbed latents, whose largest figure per stage is the "
                             "noise floor kept (default 3; 0: the golden's own chain only)")
    parser.add_argument("--noise-perturbation", type=float, default=2e-4,
                        help="relative size of the latent perturbation of those chains (default 2e-4)")
    parser.add_argument("--skip-cache-path", action="store_true", help="skip the forward with the preprocessors' own RoPE caches")
    options = parser.parse_args()

    started = time.time()
    blk.prepare_cpu_environment()
    engine = blk.Engine()
    torch = engine.torch
    if options.threads > 0:
        torch.set_num_threads(options.threads)
    parts = xf.Parts(engine)
    checkpoint_path = blk.find_checkpoint(options.ckpts)
    checkpoint = blk.Checkpoint(checkpoint_path, torch)
    cfg = checkpoint.transformer_config()
    adims = aud.AudioDims.from_config(cfg)
    heads, head_dim = cfg["num_attention_heads"], cfg["attention_head_dim"]
    dim = heads * head_dim
    if heads != adims.heads:
        raise SystemExit(f"the video stream has {heads} heads and the audio stream {adims.heads}: the engine builds the cross RoPE "
                         "tables of both streams with the video head count, which this tool does not model")
    cross_dim = cfg["audio_cross_attention_dim"]
    cross_max_pos = max(list(cfg["positional_embedding_max_pos"])[0], list(adims.max_pos)[0])
    total_layers = cfg["num_layers"]
    layers = options.layers or total_layers
    if layers > total_layers:
        raise SystemExit(f"--layers {layers} is more than the checkpoint's {total_layers} blocks")
    full = layers == total_layers
    video_tokens = options.grid[0] * options.grid[1] * options.grid[2]
    audio_tokens = options.audio_tokens
    name = f"ltx25_joint_v{video_tokens}_a{audio_tokens}_s{options.context}" + ("" if full else f"_L{layers}")
    print(f"[joint golden] checkpoint {checkpoint_path.name}; {layers} of {total_layers} blocks; video {video_tokens} tokens "
          f"({'x'.join(map(str, options.grid))}, dim {dim}), audio {audio_tokens} tokens (dim {adims.dim}), {options.context} context "
          f"tokens each; heads {heads}; cross dim {cross_dim}, cross max_pos {cross_max_pos}; rope {cfg['rope_type']}; "
          f"threads {torch.get_num_threads()}", flush=True)

    # ------------------------------------------------------------------------------- inputs (all float32)
    v_positions = blk.make_positions(torch, options.grid)
    a_positions = aud.audio_positions(torch, audio_tokens)
    max_pos = list(cfg["positional_embedding_max_pos"])
    theta = cfg["positional_embedding_theta"]
    v_cos, v_sin = reference_tables(engine, cfg, dim, heads, max_pos, v_positions, cfg["use_middle_indices_grid"])
    a_cos, a_sin = aud.reference_tables(engine, cfg, adims, a_positions)
    # the cross tables: one axis (the time axis of each stream), the cross width, the larger of the two time ranges
    v_cross = reference_tables(engine, cfg, cross_dim, heads, [cross_max_pos], v_positions[:, 0:1], True)
    a_cross = reference_tables(engine, cfg, cross_dim, heads, [cross_max_pos], a_positions[:, 0:1], True)
    exact = {
        "v_cos": blk.rope_tables_from_definition(torch, v_positions, dim, heads, theta, max_pos),
        "a_cos": blk.rope_tables_from_definition(torch, a_positions, adims.dim, adims.heads, theta, list(adims.max_pos)),
        "v_cross": blk.rope_tables_from_definition(torch, v_positions[:, 0:1], cross_dim, heads, theta, [cross_max_pos]),
        "a_cross": blk.rope_tables_from_definition(torch, a_positions[:, 0:1], cross_dim, heads, theta, [cross_max_pos]),
    }
    given = {"v_cos": (v_cos, v_sin), "a_cos": (a_cos, a_sin), "v_cross": v_cross, "a_cross": a_cross}
    rope_tables = {}
    for key in exact:
        rope_tables[key] = {"cos_vs_float64_definition": blk.distance(given[key][0], exact[key][0]),
                            "sin_vs_float64_definition": blk.distance(given[key][1], exact[key][1])}
        print(f"[joint golden] RoPE tables {key} vs their float64 definition: cos {rope_tables[key]['cos_vs_float64_definition']}, "
              f"sin {rope_tables[key]['sin_vs_float64_definition']}", flush=True)
    tables = {"v": (v_cos, v_sin), "a": (a_cos, a_sin)}
    cross_tables = {"v": v_cross, "a": a_cross}

    inputs = {
        "v_latent": blk.seeded_normal(torch, (1, video_tokens, cfg["in_channels"]), options.seed),
        "v_context": blk.seeded_normal(torch, (1, options.context, cfg["cross_attention_dim"]), options.seed + 1),
        "v_positions": v_positions,
        "v_sigma": torch.tensor([options.sigma_video], dtype=torch.float32),
        "a_latent": blk.seeded_normal(torch, (1, audio_tokens, adims.in_channels), options.seed + 2),
        "a_context": blk.seeded_normal(torch, (1, options.context, adims.context_dim), options.seed + 3),
        "a_positions": a_positions,
        "a_sigma": torch.tensor([options.sigma_audio], dtype=torch.float32),
    }

    # ------------------------------------------------------------------------------------ float32 forward
    t0 = time.time()
    model32 = build_joint_head(engine, parts, checkpoint, cfg, torch.float32)
    print(f"[joint golden] float32 head built in {time.time() - t0:.1f}s; av_ca_timestep_scale_multiplier "
          f"{model32.av_ca_timestep_scale_multiplier}, timestep_scale_multiplier {cfg['timestep_scale_multiplier']}", flush=True)
    run32 = forward(engine, parts, checkpoint, cfg, model32, inputs, torch.float32, layers, tables, cross_tables,
                    with_cache_path=not options.skip_cache_path, label="f32")
    reference_heads = run32["heads"]["reference"]
    print("[joint golden] float32 forward done; velocity |mean|/max: " + ", ".join(
        f"{STREAM_NAMES[p]} {float(reference_heads[p]['velocity'].abs().mean()):.4f}/{float(reference_heads[p]['velocity'].abs().max()):.3f}"
        for p in STREAMS), flush=True)

    # ---------------------------------------------------------------- the preprocessors' own RoPE caches
    cache_path = None
    if "cache" in run32["blocks"]:
        cache_path = {
            "per_block_vs_reference": {STREAM_NAMES[p]: [blk.distance(run32["blocks"]["cache"][p][i], run32["blocks"]["reference"][p][i])
                                                         for i in range(layers)] for p in STREAMS},
            "velocity_vs_reference": {STREAM_NAMES[p]: blk.distance(run32["heads"]["cache"][p]["velocity"], reference_heads[p]["velocity"])
                                      for p in STREAMS},
            "out_norm_vs_reference": {STREAM_NAMES[p]: blk.distance(run32["heads"]["cache"][p]["out_norm"], reference_heads[p]["out_norm"])
                                      for p in STREAMS},
        }
        print(f"[joint golden] engine RoPE cache path vs reference tables: velocity {cache_path['velocity_vs_reference']}", flush=True)
    cross_cache = cross_cache_finding(engine, run32["prepared"], cross_tables, cfg, cross_dim)
    print(f"[joint golden] engine cross RoPE cache vs reference tables on a plain tensor: {cross_cache}", flush=True)

    # ------------------------------------------------------------------------------- the engine's bfloat16 forward
    stages32 = run_stages(run32, layers, cross_tables)
    noise_floor = {}
    velocity_bf16 = {}
    if not options.skip_bf16:
        t0 = time.time()
        model16 = build_joint_head(engine, parts, checkpoint, cfg, torch.bfloat16)
        run16 = forward(engine, parts, checkpoint, cfg, model16, inputs, torch.bfloat16, layers, tables, cross_tables,
                        with_cache_path=False, label="bf16")
        stages16 = run_stages(run16, layers, cross_tables)
        for stage, value in stages32.items():
            if is_table(stage):
                continue  # the tables are the same float32 tensors in both runs
            noise_floor[stage] = blk.distance(stages16[stage], value)
        for p in STREAMS:
            velocity_bf16[f"{p}_velocity_bf16"] = xf.f32(run16["heads"]["reference"][p]["velocity"])
        print(f"[joint golden] bfloat16 forward {time.time() - t0:.1f}s; engine bf16 vs f32 velocity rel_l2: "
              f"video {noise_floor['v_velocity']['rel_l2']:.3e}, audio {noise_floor['a_velocity']['rel_l2']:.3e}; "
              f"last block: video {noise_floor[block_stage('v_block', layers - 1)]['rel_l2']:.3e}, "
              f"audio {noise_floor[block_stage('a_block', layers - 1)]['rel_l2']:.3e}", flush=True)
        del model16, run16, stages16

        # more draws of the same noise: chains on inputs whose latents are perturbed a little, each against its own float32 chain
        realizations = [noise_floor]
        for r in range(options.noise_realizations):
            t0 = time.time()
            moved = perturbed_inputs(torch, inputs, options.noise_perturbation, options.seed + 1000 + r)
            head32 = build_joint_head(engine, parts, checkpoint, cfg, torch.float32)
            moved32 = run_stages(forward(engine, parts, checkpoint, cfg, head32, moved, torch.float32, layers, tables, cross_tables,
                                         with_cache_path=False, label=f"f32 realisation {r + 1}"), layers, cross_tables)
            del head32
            head16 = build_joint_head(engine, parts, checkpoint, cfg, torch.bfloat16)
            moved16 = run_stages(forward(engine, parts, checkpoint, cfg, head16, moved, torch.bfloat16, layers, tables, cross_tables,
                                         with_cache_path=False, label=f"bf16 realisation {r + 1}"), layers, cross_tables)
            del head16
            realizations.append({stage: blk.distance(moved16[stage], value) for stage, value in moved32.items() if not is_table(stage)})
            print(f"[joint golden] noise realisation {r + 1} of {options.noise_realizations} "
                  f"(latents perturbed by {options.noise_perturbation:g}, seed {options.seed + 1000 + r}) {time.time() - t0:.1f}s; "
                  f"velocity rel_l2: video {realizations[-1]['v_velocity']['rel_l2']:.3e}, audio {realizations[-1]['a_velocity']['rel_l2']:.3e}",
                  flush=True)
            del moved, moved32, moved16
        noise_floor = merge_noise(realizations)
        print("[joint golden] engine noise kept as the largest of " f"{len(realizations)} realisations; velocity rel_l2 by realisation: "
              f"video {noise_floor['v_velocity']['rel_l2_by_realization']}, audio {noise_floor['a_velocity']['rel_l2_by_realization']}", flush=True)

    # ------------------------------------------------------------------------------------- the golden file
    tensors = {key: inputs[key].contiguous() for key in INPUTS}
    tensors.update(stages32)
    tensors.update(velocity_bf16)
    for p in STREAMS:  # the self tables, recorded the way the single-stream goldens do (cos, sin), per stream
        tensors[f"{p}_cos"], tensors[f"{p}_sin"] = tables[p][0].contiguous(), tables[p][1].contiguous()
    order = stage_order(layers)
    missing = [stage for stage in order if stage not in tensors]
    if missing:
        raise SystemExit(f"the run did not produce: {missing}")

    from safetensors.torch import save_file
    out_path = Path(options.out_dir) / (name + ".safetensors")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {"schema": SCHEMA, "layers": str(layers), "video_tokens": str(video_tokens), "audio_tokens": str(audio_tokens),
                "context": str(options.context), "seed": str(options.seed), "sigma_video": str(options.sigma_video),
                "sigma_audio": str(options.sigma_audio), "grid": "x".join(map(str, options.grid))}
    save_file({key: value.detach().clone().contiguous() for key, value in tensors.items()}, str(out_path), metadata=metadata)
    print(f"[joint golden] wrote {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)", flush=True)

    # ------------------------------------------------------------------------------------- the summary file
    summary_path = Path(options.summary) if options.summary else (SUMMARY_FILE if full else None)
    if summary_path is None:
        print("[joint golden] a run with fewer layers than the checkpoint writes no summary (use --summary to ask for one)")
        return 0
    entry = {
        "golden_file": {"name": out_path.name, "bytes": out_path.stat().st_size, "sha256": blk.sha256_of(out_path)},
        "stage_order": order,
        "tensors": {key: xf.stats_of(tensors[key]) for key in (*INPUTS, *order, *velocity_bf16)},
        "preprocessor_vs_module_path": {STREAM_NAMES[p]: run32["agreement"][p] for p in STREAMS},
        "engine_bf16_vs_f32": noise_floor,
        "engine_rope_cache_path_vs_reference": cache_path,
        "engine_cross_rope_cache_vs_reference_plain_tensor": cross_cache,
    }
    summary = {
        "schema": SCHEMA,
        "reference": {
            "what": ("The engine's own LTX 2.5 Distilled audio/video transformer (its LTXModel in the audio/video form, with the "
                     "real checkpoint weights) run on the CPU on seeded inputs, the 48 joint blocks streamed one at a time; both "
                     "streams, the audio/video cross attention and every stage recorded for native comparison. The golden file "
                     "is regenerated by native/tools/ltx_joint_golden.py and is not committed."),
            "parameters": {
                "video_grid_frames_height_width": list(options.grid), "video_tokens": video_tokens, "audio_tokens": audio_tokens,
                "context_tokens": options.context, "seed": options.seed,
                "sigma_video": options.sigma_video, "sigma_audio": options.sigma_audio,
                "timestep_scale_multiplier": cfg["timestep_scale_multiplier"],
                "av_ca_timestep_scale_multiplier": float(model32.av_ca_timestep_scale_multiplier),
                "layers": layers, "video_dim": dim, "audio_dim": adims.dim, "heads": heads, "video_head_dim": head_dim,
                "audio_head_dim": adims.head_dim, "cross_dim": cross_dim, "cross_heads": heads, "cross_head_dim": cross_dim // heads,
                "cross_max_pos": [cross_max_pos], "cross_rope_axes": "the time axis (axis 0) of each stream's positions, bounds averaged",
                "video_ffn_dim": 4 * dim, "audio_ffn_dim": 4 * adims.dim,
                "in_channels": cfg["in_channels"], "out_channels": cfg["out_channels"],
                "audio_in_channels": adims.in_channels, "audio_out_channels": adims.out_channels,
                "rope_type": cfg["rope_type"], "norm_eps": cfg["norm_eps"], "frequencies_precision": cfg.get("frequencies_precision"),
                "positional_embedding_theta": theta, "video_max_pos": max_pos, "audio_max_pos": list(adims.max_pos),
                "use_middle_indices_grid": cfg["use_middle_indices_grid"],
                "timestep": ("one modulation row for every token (uniform noise level per stream); every AdaLN head of a stream is "
                             "fed its own stream's noise level times its multiplier (1000 for the main, prompt and cross scale/shift "
                             "heads, av_ca_timestep_scale_multiplier for the two gate heads)"),
                "cross_phase": ("v2a (audio queries, video keys and values) and a2v (video queries, audio keys and values) both read "
                                "the states after the text cross attention; a2v is added to the video state with its gate, then v2a "
                                "(gated) is added to the audio state"),
                "bf16_noise": ({"realizations": options.noise_realizations + 1,
                                "rule": ("engine_bf16_vs_f32 holds, per stage, the realisation with the largest relative L2 error among "
                                         "the chain on the golden's own inputs and the perturbed ones; rel_l2_by_realization lists them all, "
                                         "the first being the golden's own"),
                                "perturbation": ("each stream's latent scaled elementwise by 1 + relative * N(0, 1); every bfloat16 chain "
                                                 "measured against the float32 chain of the same perturbed inputs"),
                                "perturbation_relative": options.noise_perturbation,
                                "perturbation_seeds": [options.seed + 1000 + r for r in range(options.noise_realizations)]}
                               if not options.skip_bf16 else None),
                "rope": "the reference tables (precompute_freqs_cis), not the preprocessors' caches",
                "keyframes": "none: no keyframe mask, so the absolute keyframe embedding is not applied",
                "context": "already at each stream's width (the text projections run before the connectors)",
            },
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
    print(f"[joint golden] wrote {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

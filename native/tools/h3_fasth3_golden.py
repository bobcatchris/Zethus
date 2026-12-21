#!/usr/bin/env python3
# Regenerating this golden needs the reference models under backend/engine, and those import the Python memory manager: the package
# left the tree on 2026-12-20 (handoff Section 2), so this generator runs only from a checkout that still carries it. The golden it
# wrote is committed, and the native tests hold to it.
"""Golden tensors for one whole FastH3 model call (AdaLN curves + PDD heads), of a small model, from the engine's own forward.

FastH3 Omni differs from the FL2VA transformer in four places the native core has to reproduce, and this tool is the engine's side of the
comparison for all of them at once: it builds the engine's own MiniMaxH3Model in FastH3's configuration (adaln_curve_grid, rank-8 AdaLN
curves, pdd_num_steps = 32 heads of block size 4, no time embedder), at a small size so that the weights and the golden can be committed
and the native test needs no checkpoint, fills it with seeded weights, runs its forward on the CPU over a real packed first/last-frame
layout with a PDD plan set the way the pipeline sets it, and records every tensor a native run is checked against.

  * the time embedding is not a sinusoid and two Linears: it is the interpolation of a table (adaln_t_table, grid x rank) at 1 - sigma,
    and every block's AdaLN is a float32 Linear of that embedding with no SiLU in front of it (rank 8 -> 3 x 6 x hidden);
  * the final layer's AdaLN is the same kind of Linear (rank 8 -> 2 x hidden), its norm-and-modulate runs in float32 after the norm is
    rounded to the activation type, and its two output heads are one head per fine interval of the PDD grid, fused by the plan of the step;
  * the checkpoint stores the 32 heads stacked, absolute (pdd_heads.video_out.weight [32, 96, hidden]); the engine turns them into a base
    Linear and 31 deltas against it when it loads;
  * the schedule is scaled by grid_max_t, and so is the initial noise: the plans of the two steps above are the schedule's own, and the
    sampler golden below runs the whole thing (the schedule, the scaled noise, the plans, eight Euler steps) on the engine's model.

What is the engine's and what is this script's
  * The model is the engine's MiniMaxH3Model, constructed through its own constructor with FastH3's arguments (only the sizes are small:
    hidden 32, 2 heads of 16, ffn 24, 3 blocks, 2 refiner blocks, 6 RoPE pairs) and called as the sampler calls it:
    forward(video_x, audio_x, sigma_video, sigma_audio, context, payload) after final_layer.video_out/audio_out.set_plan(plan). The text
    refinement, the layout, the row timesteps, the segments, the RoPE table, the patch projections, the sequence assembly, the blocks and
    the final layer are that forward's own code. Nothing of it is copied here.
  * The weights are seeded random tensors (this script's), written under the checkpoint's own tensor names; the stacked PDD heads are
    generated absolute and split by the engine loader's own two lines (base = stacked[0], delta = stacked[1:] - base, float32).
  * The recorded tensors are forward hooks on the engine's own modules (and a wrapper on its _time_embedding); nothing is recomputed.
  * No GPU is touched: the HIP and CUDA runtimes are told they have no devices before torch is imported. Attention is PyTorch's
    scaled-dot-product attention over the whole packed sequence, the dense definition both sparse variants approximate.

Run it with the reference engine's interpreter (it needs torch and the engine's own imports), for example:

    <reference python> native/tools/h3_fasth3_golden.py

It writes native/tests/data/h3_fasth3_tiny_weights.safetensors (the weights, under checkpoint names), h3_fasth3_tiny_golden.safetensors
(the inputs and every recorded tensor, per step), h3_fasth3_sampler_golden.safetensors (the whole eight-step Euler run on the same weights:
the job as the gateway's pre-stage leaves it, and the latents after every step) and h3_fasth3_tiny_golden.json (the run's parameters and
statistics), all committed.

The sampler golden runs the engine's own model call at each step and the lines of MiniMaxH3Pipeline.generate around it: the keyframe rows of
_prepare_condition_rows, the initial noise scaled by grid_max_t, the PDD plans of the scaled schedule set on the heads, and the "euler"
update. MiniMaxH3Pipeline itself cannot be called (it needs the text encoder and the VAEs); those lines are copied, with their line numbers.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import h3_block_golden as bg  # noqa: E402  (the engine loader, the CPU-only environment and the layout of a first/last-frame job)

SCHEMA = "zethus.native.h3_fasth3_golden/1"
SAMPLER_SCHEMA = "zethus.native.h3_fasth3_sampler_golden/1"

# The engine files whose content defines "the reference" here; their digests are recorded so a stale golden is detectable.
REFERENCE_SOURCES = bg.REFERENCE_SOURCES + ("models/minimax_h3/pdd.py", "models/minimax_h3/pipeline.py", "models/minimax_h3/minimax_h3_main.py")

# The small model: FastH3's structure at a size that commits (hidden 32 = 2 heads x 16, 6 RoPE pairs = 3 axes x 2 frequencies).
MODEL = dict(hidden_size=32, num_layers=3, token_refiner_num_layers=2, num_attention_heads=2, attention_head_dim=16, ffn_hidden_size=24,
             text_dim=20, rope_inv_freq_len=2, adaln_curve_grid=17, time_embed_dim=8, pdd_num_steps=32, pdd_block_size=4)
PDD_STEPS, GRID_MAX_T, VIDEO_SHIFT, AUDIO_SHIFT, SAMPLER_STEPS = 32, 0.999, 12.0, 3.0, 8

# the two sampler steps the golden holds: the first (sigma near 1) and a middle one, each with its own plans
STEPS = (0, 5)
GRID, TEXT, AUDIO, FPS, SEED = (3, 4, 6), 12, 4, 24.0, 20261029


def seeded(torch, shape, seed, std=1.0):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=generator, dtype=torch.float32) * std


def initialise(torch, model, seed: int) -> dict:
    """Seeded weights for every parameter and buffer of the model; returns the stacked absolute PDD heads (the checkpoint's form)."""
    counter = [seed]

    def draw(shape, std):
        counter[0] += 1
        return seeded(torch, shape, counter[0], std)

    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.startswith("final_layer.video_out.") or name.startswith("final_layer.audio_out."):
                continue  # the heads are set below from the stacked form
            if parameter.ndim == 1 and name.endswith(".weight"):  # every RMSNorm weight (norm1, norm2, q_norm, k_norm, final norms)
                parameter.copy_(1.0 + draw(parameter.shape, 0.1))
            elif name.endswith("adaln_proj.linear.weight"):
                parameter.copy_(draw(parameter.shape, 0.35))
            elif name.endswith("adaln_proj.linear.bias"):
                parameter.copy_(draw(parameter.shape, 0.3))
            elif name.endswith(".bias"):
                parameter.copy_(draw(parameter.shape, 0.1))
            else:
                parameter.copy_(draw(parameter.shape, 1.0 / math.sqrt(parameter.shape[-1])))
        model.adaln_t_table.copy_(draw(model.adaln_t_table.shape, 0.6))

        # the stacked heads as the checkpoint holds them, and the engine loader's split (minimax_h3_main._strip_wrappers)
        stacked = {}
        for head, out_features in (("video_out", 96), ("audio_out", 32)):
            module = getattr(model.final_layer, head)
            hidden = module.in_features
            weight = draw((PDD_STEPS, out_features, hidden), 1.0 / math.sqrt(hidden))
            bias = draw((PDD_STEPS, out_features), 0.1)
            for suffix, tensor, slot, delta in (("weight", weight, module.linear.weight, module.heads), ("bias", bias, module.linear.bias, module.head_biases)):
                base = tensor[0].float()
                slot.copy_(base)
                delta.copy_(tensor[1:].float() - base)
            stacked[f"pdd_heads.{head}.weight"], stacked[f"pdd_heads.{head}.bias"] = weight, bias
    return stacked


def checkpoint_tensors(torch, model, stacked: dict) -> dict:
    """The model's tensors under the names of a FastH3 checkpoint: the engine's own names, the stacked PDD heads in place of its heads."""
    tensors = {}
    for key, value in model.state_dict().items():
        if key.startswith("final_layer.video_out.") or key.startswith("final_layer.audio_out."):
            continue
        tensors[key] = value.detach().to(torch.float32).contiguous().clone()
    tensors.update({key: value.contiguous() for key, value in stacked.items()})
    return tensors


def sampler_schedule(torch, pdd):
    """The lines of MiniMaxH3Pipeline.generate that make a FastH3 student's sigmas and plans (pipeline.py around L1210 and L1256)."""
    base = torch.linspace(1.0, 0.0, SAMPLER_STEPS + 1, dtype=torch.float32)
    video = torch.unique_consecutive(VIDEO_SHIFT * base / (1.0 + (VIDEO_SHIFT - 1.0) * base)) * GRID_MAX_T
    audio = torch.unique_consecutive(AUDIO_SHIFT * base / (1.0 + (AUDIO_SHIFT - 1.0) * base)) * GRID_MAX_T
    return video, audio, pdd.pdd_sampling_plans_for_sigmas(video, VIDEO_SHIFT, PDD_STEPS, GRID_MAX_T), \
        pdd.pdd_sampling_plans_for_sigmas(audio, AUDIO_SHIFT, PDD_STEPS, GRID_MAX_T)


def run_step(engine, model, inputs: dict, payload: dict, cond_rows: int, step: int, sigmas, plans) -> dict:
    """One engine forward at sampler step `step`; every recorded tensor (float32) including the call's own two outputs."""
    torch = engine.torch
    records: dict = {}
    keep = lambda name: (lambda m, args, out: records.__setitem__(name, out.detach().to(torch.float32).clone()))
    handles = [
        model.token_refiner.register_forward_hook(keep("text_embeds")),
        model.video_patch_proj.register_forward_hook(keep("video_patch_out")),
        model.audio_patch_proj.register_forward_hook(keep("audio_embeds")),
        model.final_layer.video_out.register_forward_hook(keep("video_rows")),
        model.final_layer.audio_out.register_forward_hook(keep("audio_rows")),
    ]
    for index, block in enumerate(model.blocks):
        handles.append(block.register_forward_hook(lambda m, args, out, i=index: records.__setitem__(f"block.{i}", out.detach().to(torch.float32).clone())))
    handles.append(model.blocks[0].register_forward_pre_hook(lambda m, args: records.__setitem__("hidden", args[0][0].detach().to(torch.float32).clone())))

    original = model._time_embedding

    def recording(timesteps, table=None):
        out = original(timesteps, table)
        records["timestep"] = timesteps.detach().to(torch.float32).clone()
        records["time_embedding"] = out.detach().to(torch.float32).clone()
        return out

    model._time_embedding = recording
    video_sigmas, audio_sigmas = sigmas
    video_plans, audio_plans = plans
    model.final_layer.video_out.set_plan(video_plans[step:step + 1])
    model.final_layer.audio_out.set_plan(audio_plans[step:step + 1])
    run_payload = {key: value for key, value in payload.items() if key not in ("rope", "layout", "layout_signature")}
    try:
        with torch.no_grad():
            video, audio = model(inputs["video_x"].clone(), inputs["audio_x"].clone(),
                                 video_sigmas[step:step + 1].clone(), audio_sigmas[step:step + 1].clone(),
                                 inputs["context"].to(torch.float32).clone(), run_payload)
    finally:
        for handle in handles:
            handle.remove()
        del model._time_embedding
    patch_out = records.pop("video_patch_out")  # the keyframe rows then the target rows, one product
    records["cond_embeds"] = patch_out[:cond_rows].clone()
    records["video_embeds"] = patch_out[cond_rows:].clone()
    records["video_out"] = video.detach().to(torch.float32)[0].clone()  # [latent channels, frames, height, width]
    records["audio_out"] = audio.detach().to(torch.float32)[0].clone()  # [audio channels, 2, audio latents]
    return records


def keyframe_mix(engine, latent, noise):
    """MiniMaxH3Pipeline._prepare_condition_rows for one keyframe (pipeline.py L769-L775): the engine's own lines, which the pipeline
    cannot be called for without its text encoder: patchify the latent and its noise draw, mix at the keyframe timestep."""
    transformer = engine.transformer
    rows = transformer.patchify_video(latent.float(), engine.patch_size)
    noise_rows = transformer.patchify_video(noise, engine.patch_size)
    timestep = transformer.VISUAL_COND_TIMESTEP
    return rows.mul(timestep).add_(noise_rows, alpha=1.0 - timestep)


def run_sampler(engine, model, pdd, inputs: dict, payload: dict) -> dict:
    """The whole FastH3 sampler on the engine's own model: the lines of MiniMaxH3Pipeline.generate that scale the initial noise (L1221-L1224)
    and run the Euler solver over a PDD student's schedule (L1297-L1362), around the model's own forward. Returns the video and audio latents
    after every step ("x.video.k", "x.audio.k"; k = 8 is the finished clip)."""
    torch = engine.torch
    video_sigmas, audio_sigmas, video_plans, audio_plans = sampler_schedule(torch, pdd)
    video = inputs["video_x"].clone().mul_(GRID_MAX_T)  # the first noise level is grid_max_t, so is the initial noise
    audio = inputs["audio_x"].clone().mul_(GRID_MAX_T)
    context = inputs["context"].to(torch.float32).clone()
    run_payload = {key: value for key, value in payload.items() if key not in ("rope", "layout", "layout_signature")}
    trace = {}
    for step in range(len(video_sigmas) - 1):
        model.final_layer.video_out.set_plan(video_plans[step:step + 1])
        model.final_layer.audio_out.set_plan(audio_plans[step:step + 1])
        sigma_video, sigma_video_next = video_sigmas[step], video_sigmas[step + 1]
        with torch.no_grad():
            video_velocity, audio_velocity = model(video, audio, sigma_video.flatten(), audio_sigmas[step:step + 1], context, run_payload)
        # the "euler" branch, a job with no target conditioning (the whole audio latent is the tail)
        video_ratio = sigma_video_next / sigma_video
        video_denoised = video_velocity.mul_(sigma_video).add_(video)
        video.mul_(video_ratio).add_(video_denoised, alpha=1.0 - video_ratio)
        audio_ratio = audio_sigmas[step + 1] / audio_sigmas[step]
        audio_velocity.mul_(audio_sigmas[step]).add_(audio)
        audio.mul_(audio_ratio).add_(audio_velocity, alpha=1.0 - audio_ratio)
        trace[f"x.video.{step + 1}"] = video[0].detach().to(torch.float32).clone()
        trace[f"x.audio.{step + 1}"] = audio[0].detach().to(torch.float32).clone()
    return trace


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    data = bg.REPO / "native" / "tests" / "data"
    parser.add_argument("--weights", default=str(data / "h3_fasth3_tiny_weights.safetensors"))
    parser.add_argument("--golden", default=str(data / "h3_fasth3_tiny_golden.safetensors"))
    parser.add_argument("--summary", default=str(data / "h3_fasth3_tiny_golden.json"))
    parser.add_argument("--sampler", default=str(data / "h3_fasth3_sampler_golden.safetensors"))
    options = parser.parse_args()

    bg.prepare_cpu_environment()
    engine = bg.Engine()
    torch = engine.torch
    engine.patch_size = (1, 2, 2)
    from models.minimax_h3 import pdd

    with torch.device("cpu"):
        model = engine.transformer.MiniMaxH3Model(dtype=torch.float32, **MODEL)
    model.eval().requires_grad_(False)
    stacked = initialise(torch, model, SEED)
    assert model.use_adaln_curves and model.pdd_num_steps == PDD_STEPS and not hasattr(model, "time_embedder")

    # ------------------------------------------------------------------------- layout, inputs and the sampler's schedule
    shared = bg.build_layout(engine, SimpleNamespace(grid=GRID, text=TEXT, audio=AUDIO, fps=FPS, sigma_video=0.8, sigma_audio=0.7))
    layout = shared["layout"]
    frames, height, width = GRID
    text_rows, cond_rows = int(layout.text_indices.numel()), int(layout.num_condition_video_rows)
    audio_rows = int(layout.audio_indices.numel())
    tokens = layout.sequence_length
    description = bg.describe_layout(shared, engine)
    print(f"[fasth3] layout: {tokens} rows = {text_rows} text + {cond_rows} keyframe video + {audio_rows} audio + "
          f"{tokens - text_rows - cond_rows - audio_rows} target video")

    latents = 24
    text_states = bg.seeded_normal(torch, (text_rows, MODEL["text_dim"]), SEED + 1000)
    condition_rows = bg.seeded_normal(torch, (cond_rows, latents * 4), SEED + 1001)
    video_latent = bg.seeded_normal(torch, (1, latents, frames, height, width), SEED + 1002)
    audio_latent = bg.seeded_normal(torch, (1, 32, 2, AUDIO), SEED + 1003)
    inputs = {"video_x": video_latent, "audio_x": audio_latent, "context": text_states.unsqueeze(0)}
    payload = {"text_token_tags": shared["text_tags"], "fps": FPS, "keyframes": shared["keyframes"], "attention_sparsity": 1.0,
               "cond_video_rows": condition_rows}
    video_sigmas, audio_sigmas, video_plans, audio_plans = sampler_schedule(torch, pdd)

    # --------------------------------------------------------------------------------------- the engine's calls, per step
    per_step = {}
    for step in STEPS:
        records = run_step(engine, model, inputs, payload, cond_rows, step, (video_sigmas, audio_sigmas), (video_plans, audio_plans))
        timestep = records.pop("timestep")
        print(f"[fasth3] step {step}: sigma video {float(video_sigmas[step]):.6f} audio {float(audio_sigmas[step]):.6f}; timesteps "
              f"{[round(float(t), 6) for t in timestep]}; video_out |max| {float(records['video_out'].abs().max()):.3f}")
        per_step[step] = (timestep, records)

    # -------------------------------------------------- the whole sampler: eight Euler steps from the unscaled noise, keyframes mixed
    keyframe_tensors, mixed = {}, []
    for index, _ in enumerate(shared["keyframes"]):
        keyframe_latent = bg.seeded_normal(torch, (1, latents, 1, height, width), SEED + 2000 + 2 * index)
        keyframe_noise = bg.seeded_normal(torch, (1, latents, 1, height, width), SEED + 2001 + 2 * index)
        keyframe_tensors[f"keyframe.{index}.latent"], keyframe_tensors[f"keyframe.{index}.noise"] = keyframe_latent, keyframe_noise
        mixed.append(keyframe_mix(engine, keyframe_latent, keyframe_noise))
    sampler_condition = torch.cat(mixed)
    assert sampler_condition.shape == condition_rows.shape
    trace = run_sampler(engine, model, pdd, inputs, dict(payload, cond_video_rows=sampler_condition))
    print(f"[fasth3] sampler: {SAMPLER_STEPS} Euler steps; final video |max| {float(trace[f'x.video.{SAMPLER_STEPS}'].abs().max()):.4f}, "
          f"audio |max| {float(trace[f'x.audio.{SAMPLER_STEPS}'].abs().max()):.4f}")

    # ----------------------------------------------------------------------------------------------------------- files
    from safetensors.torch import save_file

    weights = checkpoint_tensors(torch, model, stacked)
    metadata = {"zethus": json.dumps({"schema": SCHEMA, "model": MODEL, "seed": SEED, "note": "seeded weights of a small FastH3-shaped model"}, sort_keys=True)}
    Path(options.weights).parent.mkdir(parents=True, exist_ok=True)
    save_file(weights, options.weights, metadata=metadata)

    golden = {
        "text_states": text_states, "condition_rows": condition_rows,
        "video_latent": video_latent.reshape(latents, frames, height, width), "audio_latent": audio_latent.reshape(32, 2, AUDIO),
        "text_tags": shared["text_tags"].to(torch.long),
        "sigmas_video": video_sigmas.to(torch.float32), "sigmas_audio": audio_sigmas.to(torch.float32),
    }
    stats = {}
    for step, (timestep, records) in per_step.items():
        golden[f"s{step}.timestep"] = timestep
        for key in ("time_embedding", "text_embeds", "cond_embeds", "video_embeds", "audio_embeds", "hidden",
                    *[f"block.{i}" for i in range(MODEL["num_layers"])], "video_rows", "audio_rows", "video_out", "audio_out"):
            golden[f"s{step}.{key}"] = records[key].contiguous()
            stats[f"s{step}.{key}"] = bg.stats(records[key])
        golden[f"s{step}.plan_video"] = video_plans[step].to(torch.float64).contiguous()
        golden[f"s{step}.plan_audio"] = audio_plans[step].to(torch.float64).contiguous()
    golden_meta = {"zethus": json.dumps({"schema": SCHEMA, "steps": list(STEPS), "grid_frames_height_width": list(GRID), "text_tokens": TEXT,
                                         "audio_latents": AUDIO, "fps": FPS, "grid_max_t": GRID_MAX_T, "video_shift": VIDEO_SHIFT,
                                         "audio_shift": AUDIO_SHIFT, "sampler_steps": SAMPLER_STEPS, "model": MODEL,
                                         "keyframes": shared["keyframes"]}, sort_keys=True)}
    Path(options.golden).parent.mkdir(parents=True, exist_ok=True)
    save_file({key: value.contiguous() for key, value in golden.items()}, options.golden, metadata=golden_meta)

    # the sampler golden: what a gateway pre-stage leaves for the job (the unscaled noise tape, the text and its tags, each keyframe's latent
    # and noise draw) and the engine's latents after every Euler step
    sampler_golden = {
        "text_states": text_states, "text_tags": shared["text_tags"].to(torch.long),
        "video_noise": video_latent, "audio_noise": audio_latent, "condition_rows": sampler_condition,
        **keyframe_tensors, **trace,
    }
    sampler_meta = {"zethus": json.dumps({"schema": SAMPLER_SCHEMA, "grid_frames_height_width": list(GRID), "text_tokens": TEXT,
                                          "audio_latents": AUDIO, "fps": FPS, "grid_max_t": GRID_MAX_T, "video_shift": VIDEO_SHIFT,
                                          "audio_shift": AUDIO_SHIFT, "sampler_steps": SAMPLER_STEPS, "keyframes": shared["keyframes"],
                                          "weights": Path(options.weights).name}, sort_keys=True)}
    Path(options.sampler).parent.mkdir(parents=True, exist_ok=True)
    save_file({key: value.contiguous() for key, value in sampler_golden.items()}, options.sampler, metadata=sampler_meta)

    import numpy

    summary = {
        "schema": SCHEMA,
        "what": ("The engine's own MiniMaxH3Model.forward (FastH3's configuration: AdaLN curves, PDD heads) on the CPU, at a small size with "
                 "seeded weights, over a real packed first/last-frame layout, for two sampler steps with their PDD plans. "
                 "native/tests/models/h3_fasth3_golden_test.cpp judges the native transformer against it."),
        "files": {"weights": {"name": Path(options.weights).name, "bytes": Path(options.weights).stat().st_size, "sha256": bg.sha256_of(Path(options.weights))},
                  "golden": {"name": Path(options.golden).name, "bytes": Path(options.golden).stat().st_size, "sha256": bg.sha256_of(Path(options.golden))},
                  "sampler": {"name": Path(options.sampler).name, "bytes": Path(options.sampler).stat().st_size, "sha256": bg.sha256_of(Path(options.sampler))}},
        "model": MODEL,
        "parameters": {"grid_frames_height_width": list(GRID), "text_tokens": TEXT, "audio_latents": AUDIO, "fps": FPS, "seed": SEED,
                       "steps": list(STEPS), "grid_max_t": GRID_MAX_T, "video_shift": VIDEO_SHIFT, "audio_shift": AUDIO_SHIFT,
                       "sampler_steps": SAMPLER_STEPS, "sigmas_video": [float(v) for v in video_sigmas], "sigmas_audio": [float(v) for v in audio_sigmas]},
        "layout": description,
        "tensors": stats,
        "sampler_tensors": {key: bg.stats(value) for key, value in trace.items()},
        "environment": {"python": sys.version.split()[0], "numpy": numpy.__version__, "torch": torch.__version__},
        "engine_sources_sha256": {rel: bg.sha256_of(bg.ENGINE / rel) for rel in REFERENCE_SOURCES},
    }
    Path(options.summary).write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(f"[fasth3] wrote {options.weights} ({Path(options.weights).stat().st_size} bytes), {options.golden} ({Path(options.golden).stat().st_size} bytes), "
          f"{options.summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

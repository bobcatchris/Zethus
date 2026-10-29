#!/usr/bin/env python3
"""Golden tensors for the SECOND pass of the LTX 2.5 Distilled route with both modalities: the joint stage two, as the engine runs it.

ltx_joint_chain_golden.py records stage one of an audio plus video job: both latents from pure noise, eight ancestral steps, one joint
transformer forward per step. The route then upsamples the video latent, noises both stage-one results by the first sigma of the
stage-two schedule and refines them in a second loop over a larger video grid. This tool is the engine's side of the comparison for
that second loop.

What the engine does (read from backend/engine/models/ltx2: ltx_pipelines/distilled.py, ltx_pipelines/utils/helpers.py,
ltx_core/components/diffusion_steps.py, ltx_core/components/noisers.py)
  * After stage one the video latent goes through the spatial upsampler; the audio latent is kept as it is. denoise_audio_video is
    called again with initial_video_latent = the upsampled latent and initial_audio_latent = stage one's audio latent. Each state is
    created from its initial latent (the clean latent is that same latent, the denoise mask ones when nothing is conditioned) and
    noised by the same noiser: noise * (mask * scale) + latent * (1 - mask * scale), the video state first and then the audio
    state. The scale is stage_2_sigmas[0] for both (audio_noise_scale is that value unless the route freezes the audio).
  * The schedule for the 22B class is DISTILLED_8_STEPS_STAGE_2_SIGMA_VALUES = [0.85, 0.725, 0.4219, 0.0] (three steps) and the step
    rule is the plain Euler step, which draws no noise.
  * Every step is one joint transformer call, the same sigma going to both streams, and each stream's velocity becomes a denoised
    estimate with its own per-token timesteps (mask times sigma), exactly as in stage one. A stream is advanced from the state that
    entered the step.

What is the engine's and what is this script's
  * The loop, the Euler step, the noiser, to_denoised, post_process_latent, every block and both output heads are the engine's own code
    (the machinery of ltx_joint_chain_golden.py and ltx_joint_golden.py, imported as it is). The recorded tensors are what they
    produced.
  * The stage-two input of the video stream is the engine's stage-one result (the golden of ltx_joint_chain_golden.py) enlarged by
    nearest-neighbour 2x in height and width: the real upsampler is a learned network that the native core does not have, so this
    tensor is a labelled test input, not what the pipeline's upsampler would give. The audio input is the engine's stage-one audio
    result as it is.
  * The noise is drawn on the CPU by torch's CPU generator (the first two draws of a generator seeded --seed + 22: the video tensor,
    then the audio tensor); the native core takes the clean latents, the noise and the scale as inputs and forms the starting states
    itself. The noise tensors are recorded.
  * The text contexts are the seeded tensors of the stage-one golden (the connectors are not run).
  * No device is visible to this process (the HIP and CUDA runtimes are told so before torch is imported).

Outputs
  --out-dir  where the golden file goes (safetensors, float32 tensors), by default Temp/golden/ (not committed)
  --summary  a JSON record that is committed, default native/tests/data/ltx25_joint_pass_golden.json: hashes of the golden file and
             of the stage-one file it started from, tensor statistics, run parameters, digests of the engine sources, the engine's
             bfloat16-against-float32 deviation per step and stream. A run with fewer blocks or steps than the whole pass is a smoke
             run and writes no summary unless --summary names another file.

Run this tool with the reference engine's interpreter (it needs torch and the engine's own imports), after the stage-one golden
exists (ltx_joint_chain_golden.py --what chain --bf16), for example:

    <reference python> native/tools/ltx_joint_pass_golden.py [--bf16] [--grid 8 4 8] [--audio-tokens 67]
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
import ltx_joint_chain_golden as jc  # noqa: E402  (the two-state loop, the joint velocity and the summary helpers of stage one)
import ltx_joint_golden as jg  # noqa: E402  (the engine's joint forward on the CPU)
import ltx_transformer_golden as xf  # noqa: E402  (the stage statistics and the engine's model parts)

SCHEMA = "zethus.native.ltx_joint_pass_golden/1"
REPO = blk.REPO
SUMMARY_FILE = REPO / "native" / "tests" / "data" / "ltx25_joint_pass_golden.json"
STAGE1_GOLDEN = REPO / "Temp" / "golden" / "ltx25_joint_chain_v64_a67_s32.safetensors"
STAGE1_GRID = (8, 2, 4)
STAGE1_AUDIO_TOKENS = 67
SCHEDULE = "DISTILLED_8_STEPS_STAGE_2_SIGMA_VALUES"
NOISE_SEED_OFFSET = 22  # the starting noise: the first two draws of a generator seeded seed + 22

STREAMS = jc.STREAMS
STREAM_NAMES = jc.STREAM_NAMES
CHAIN_STAGES = jc.CHAIN_STAGES
rows = jc.rows


def manual_joint_pass(P, velocity_for, sigmas, latent_inits, cleans, masks, positions, dtype):
    """The pass written out with the engine's own pieces for both streams, each latent state held in `dtype` as the engine holds it
    (the plain Euler rule draws no noise). Used for the bfloat16 pass, the noise reference of the native bfloat16 run."""
    states = {p: P.types.LatentState(latent=latent_inits[p].clone().to(dtype), denoise_mask=masks[p], positions=positions[p],
                                     clean_latent=cleans[p].clone().to(dtype)) for p in STREAMS}
    stepper = P.stepper("euler")
    records = []
    for i in range(len(sigmas) - 1):
        v_velocity, a_velocity = velocity_for(states["v"].latent, states["a"].latent, sigmas[i], i)
        velocities = {"v": v_velocity, "a": a_velocity}
        denoised = {p: P.denoised_of(states[p], velocities[p], sigmas[i]) for p in STREAMS}
        records.append({p: (states[p].latent.clone(), velocities[p].detach().clone(), denoised[p].detach().clone()) for p in STREAMS})
        latents = {p: P.manual_step(states[p], denoised[p], sigmas, i, stepper, None) for p in STREAMS}
        states = {p: dataclasses.replace(states[p], latent=latents[p]) for p in STREAMS}
    return states, records


def upsampled_video(torch, stage1_final, grid_in, grid_out):
    """The stage-one video latent [T, C] enlarged by nearest-neighbour 2x in height and width: [1, T', C]."""
    frames, height, width = grid_in
    if tuple(grid_out) != (frames, height * 2, width * 2):
        raise SystemExit(f"the stage-two grid {tuple(grid_out)} is not the stage-one grid {tuple(grid_in)} enlarged 2x in height and width")
    channels = stage1_final.shape[-1]
    grid = stage1_final.reshape(frames, height, width, channels)
    grid = grid.repeat_interleave(2, dim=1).repeat_interleave(2, dim=2)
    return grid.reshape(1, -1, channels).contiguous()


def merge_summary(path: Path, value: dict, reference: dict) -> None:
    summary = {}
    if path.exists():
        summary = json.loads(path.read_text(encoding="utf-8"))
    summary["schema"] = SCHEMA
    summary["reference"] = reference
    summary["pass"] = value
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[joint pass golden] wrote {path}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--grid", type=int, nargs=3, default=(8, 4, 8), metavar=("F", "H", "W"),
                        help="latent grid of the stage-two video tokens, frames x height x width (default 8 4 8 = 256 tokens: the "
                             "stage-one grid 8 2 4 enlarged 2x)")
    parser.add_argument("--audio-tokens", type=int, default=STAGE1_AUDIO_TOKENS, help="audio latent frames (the stage-one golden's)")
    parser.add_argument("--context", type=int, default=32, help="text context tokens of each stream (default 32)")
    parser.add_argument("--seed", type=int, default=20261028, help="the stage-one golden's seed (the contexts are seeded from it)")
    parser.add_argument("--layers", type=int, default=0, help="blocks to run (default: all of the checkpoint's; fewer is a smoke run)")
    parser.add_argument("--steps", type=int, default=0, help="steps to run (default: all 3 of stage two; fewer is a smoke run)")
    parser.add_argument("--bf16", action="store_true", help="also run the engine's bfloat16 pass (each latent state rounded to bfloat16)")
    parser.add_argument("--stage1", default=str(STAGE1_GOLDEN), help="the stage-one golden file whose final states are the input")
    parser.add_argument("--ckpts", default=None, help="checkpoint root (default ZETHUS_CKPTS_DIR or <repo>/ckpts)")
    parser.add_argument("--out-dir", default=str(REPO / "Temp" / "golden"), help="where the golden file is written")
    parser.add_argument("--summary", default=str(SUMMARY_FILE))
    parser.add_argument("--threads", type=int, default=0, help="CPU threads (0: the interpreter's default)")
    options = parser.parse_args()

    started = time.time()
    stage1_path = Path(options.stage1)
    if not stage1_path.is_file():
        raise SystemExit(f"{stage1_path} is absent; run native/tools/ltx_joint_chain_golden.py --what chain --bf16 first")
    blk.prepare_cpu_environment()
    engine = blk.Engine()
    torch = engine.torch
    if options.threads > 0:
        torch.set_num_threads(options.threads)
    P = jc.JointPieces(engine)
    from safetensors.torch import load_file, save_file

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
    tokens = {"v": options.grid[0] * options.grid[1] * options.grid[2], "a": options.audio_tokens}
    if tokens["a"] != STAGE1_AUDIO_TOKENS:
        raise SystemExit(f"the audio stream keeps its stage-one length of {STAGE1_AUDIO_TOKENS} tokens (got {tokens['a']})")
    sigmas_all = P.schedule(SCHEDULE)
    steps = options.steps or (len(sigmas_all) - 1)
    if steps > len(sigmas_all) - 1:
        raise SystemExit(f"--steps {steps} is more than stage two's {len(sigmas_all) - 1}")
    full = layers == total_layers and steps == len(sigmas_all) - 1
    sigmas = sigmas_all[: steps + 1].clone()
    if steps < len(sigmas_all) - 1:
        sigmas[-1] = 0.0  # a smoke run ends at the clean sample
    name = f"ltx25_joint_pass_stage2_v{tokens['v']}_a{tokens['a']}_s{options.context}" + ("" if full else f"_L{layers}_N{steps}")
    print(f"[pass] checkpoint {checkpoint_path.name}; {layers} of {total_layers} blocks; {steps} steps; video {tokens['v']} tokens "
          f"({'x'.join(map(str, options.grid))}), audio {tokens['a']} tokens, {options.context} context tokens each; "
          f"threads {torch.get_num_threads()}", flush=True)

    # the stage-one result: the engine's own final states of the joint chain
    stage1 = load_file(str(stage1_path))
    channels = {"v": cfg["in_channels"], "a": adims.in_channels}
    final1 = {"v": stage1["step07_v_next"], "a": stage1["step07_a_next"]}
    cleans = {"v": upsampled_video(torch, final1["v"], STAGE1_GRID, options.grid),
              "a": final1["a"].reshape(1, tokens["a"], channels["a"]).contiguous()}

    # inputs that do not change between steps: the contexts, the positions and the RoPE tables (all float32)
    v_positions = blk.make_positions(torch, options.grid)
    a_positions = aud.audio_positions(torch, tokens["a"])
    max_pos = list(cfg["positional_embedding_max_pos"])
    v_cos, v_sin = jg.reference_tables(engine, cfg, dim, heads, max_pos, v_positions, cfg["use_middle_indices_grid"])
    a_cos, a_sin = aud.reference_tables(engine, cfg, adims, a_positions)
    v_cross = jg.reference_tables(engine, cfg, cross_dim, heads, [cross_max_pos], v_positions[:, 0:1], True)
    a_cross = jg.reference_tables(engine, cfg, cross_dim, heads, [cross_max_pos], a_positions[:, 0:1], True)
    tables = {"v": (v_cos, v_sin), "a": (a_cos, a_sin)}
    cross_tables = {"v": v_cross, "a": a_cross}
    v_context = blk.seeded_normal(torch, (1, options.context, cfg["cross_attention_dim"]), options.seed + 1)
    a_context = blk.seeded_normal(torch, (1, options.context, adims.context_dim), options.seed + 3)
    for key, value in (("v_context", v_context), ("a_context", a_context)):
        if key in stage1 and not torch.equal(stage1[key].reshape(value.shape), value):
            raise SystemExit(f"the {key} of the stage-one golden is not the tensor --seed {options.seed} gives: pass the seed it was made with")
    fixed = {"v_context": v_context, "v_positions": v_positions, "a_context": a_context, "a_positions": a_positions}
    positions = {"v": v_positions, "a": a_positions}
    shapes = {p: (1, tokens[p], channels[p]) for p in STREAMS}
    masks = {p: torch.ones(1, tokens[p], 1, dtype=torch.float32) for p in STREAMS}

    # the starting states: the stage-one results noised by the first sigma through one noiser (the video state first, then the audio
    # state), written out again from the recorded draws as the check that the draws are the noiser's
    noise_scale = sigmas_all[0]  # a float32 element, as the pipeline passes stage_2_sigmas[0]
    noise_seed = options.seed + NOISE_SEED_OFFSET
    initial = {p: P.state(cleans[p], masks[p], positions[p]) for p in STREAMS}
    state0 = P.noised_pair(initial, noise_seed, noise_scale)
    noise_init = P.initial_noise(shapes, noise_seed)
    for p in STREAMS:
        scaled = masks[p] * noise_scale
        if not torch.equal(state0[p].latent, noise_init[p] * scaled + initial[p].clean_latent * (1 - scaled)):
            raise SystemExit(f"the {STREAM_NAMES[p]} starting state is not noise * scaled_mask + clean * (1 - scaled_mask) of the "
                             "recorded draw (the noiser did not draw the video tensor and then the audio tensor)")
    latent_init = {p: state0[p].latent.clone() for p in STREAMS}

    t0 = time.time()
    model32 = jg.build_joint_head(engine, parts, checkpoint, cfg, torch.float32)
    print(f"[pass] float32 head built in {time.time() - t0:.1f}s", flush=True)
    conditioning = {}
    velocity32 = jc.joint_velocity_function(engine, parts, checkpoint, cfg, model32, torch.float32, layers, tables, cross_tables, fixed,
                                            "f32", tokens, sink=conditioning)
    t0 = time.time()
    stepper = P.stepper("euler")
    final32, records32 = P.run_joint_loop(sigmas, state0["v"], state0["a"], stepper, velocity32, None)
    print(f"[pass] float32 pass: {steps} steps in {time.time() - t0:.1f}s", flush=True)
    jc.check_joint_against_loop(P, "pass f32", sigmas, stepper, None, records32, final32, masks, positions,
                                {p: state0[p].clean_latent for p in STREAMS})

    tensors = {"sigmas": sigmas.clone(), "noise_scale": noise_scale.reshape(1).clone(),
               "v_context": v_context.reshape(options.context, -1).contiguous(),
               "a_context": a_context.reshape(options.context, -1).contiguous(),
               "v_positions": v_positions.reshape(3, tokens["v"], 2).contiguous(),
               "a_positions": a_positions.reshape(1, tokens["a"], 2).contiguous()}
    for p in STREAMS:
        tensors[f"{p}_clean"] = rows(cleans[p])
        tensors[f"{p}_noise_init"] = rows(noise_init[p])
        tensors[f"{p}_latent_init"] = rows(latent_init[p])
    for i in range(steps):
        for p in STREAMS:
            tensors[f"step{i:02d}_{p}_latent"] = rows(records32[i][p][0])
            tensors[f"step{i:02d}_{p}_velocity"] = rows(records32[i][p][1])
            tensors[f"step{i:02d}_{p}_denoised"] = rows(records32[i][p][2])
            tensors[f"step{i:02d}_{p}_next"] = rows(records32[i + 1][p][0] if i + 1 < steps else final32[p].latent)
            for stage, value in conditioning[i][p].items():
                tensors[f"step{i:02d}_{p}_{stage}"] = value

    engine_bf16 = None
    if options.bf16:
        t0 = time.time()
        model16 = jg.build_joint_head(engine, parts, checkpoint, cfg, torch.bfloat16)
        velocity16 = jc.joint_velocity_function(engine, parts, checkpoint, cfg, model16, torch.bfloat16, layers, tables, cross_tables,
                                                fixed, "bf16", tokens)
        final16, records16 = manual_joint_pass(P, velocity16, sigmas, latent_init, cleans, masks, positions, torch.bfloat16)
        print(f"[pass] bfloat16 pass: {steps} steps in {time.time() - t0:.1f}s", flush=True)
        engine_bf16 = {STREAM_NAMES[p]: {"latent_after_step": [], "velocity": [], "denoised": []} for p in STREAMS}
        for i in range(steps):
            for p in STREAMS:
                nxt16 = records16[i + 1][p][0] if i + 1 < steps else final16[p].latent
                nxt32 = records32[i + 1][p][0] if i + 1 < steps else final32[p].latent
                entry = engine_bf16[STREAM_NAMES[p]]
                entry["latent_after_step"].append(blk.distance(nxt16.to(torch.float32), nxt32))
                entry["velocity"].append(blk.distance(records16[i][p][1].to(torch.float32), records32[i][p][1]))
                entry["denoised"].append(blk.distance(records16[i][p][2].to(torch.float32), records32[i][p][2]))
                tensors[f"bf16_step{i:02d}_{p}_latent"] = rows(records16[i][p][0])
                tensors[f"bf16_step{i:02d}_{p}_velocity"] = rows(records16[i][p][1])
                tensors[f"bf16_step{i:02d}_{p}_next"] = rows(nxt16)
        for p in STREAMS:
            print(f"[pass] engine bf16 vs f32, {STREAM_NAMES[p]} latent after each step (rel_l2): "
                  + ", ".join(f"{d['rel_l2']:.2e}" for d in engine_bf16[STREAM_NAMES[p]]["latent_after_step"]), flush=True)
        del model16

    out_path = Path(options.out_dir) / (name + ".safetensors")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {"schema": SCHEMA, "layers": str(layers), "steps": str(steps), "video_tokens": str(tokens["v"]),
                "audio_tokens": str(tokens["a"]), "context": str(options.context), "seed": str(options.seed),
                "grid": "x".join(map(str, options.grid)), "stage1": stage1_path.name}
    save_file({key: value.contiguous() for key, value in tensors.items()}, str(out_path), metadata=metadata)
    print(f"[pass] wrote {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)", flush=True)

    if not full and options.summary == str(SUMMARY_FILE):
        print("[pass] a smoke run (fewer layers or steps than the whole pass) writes no summary (use --summary to ask for one)")
        return 0
    reference = {
        "what": ("The engine's own distilled sampling loop (euler_denoising_loop with its plain Euler step, noiser, to_denoised and "
                 "post_process_latent) run on the CPU with both modalities, started from the engine's stage-one joint result "
                 "(video enlarged 2x in height and width) noised by the first sigma of the stage-two schedule, one joint transformer "
                 "call per step. The golden file is regenerated by native/tools/ltx_joint_pass_golden.py and is not committed."),
        "engine_sources_sha256": {rel: blk.sha256_of(blk.ENGINE / rel) for rel in jc.REFERENCE_SOURCES},
        "torch": torch.__version__,
        "schedules": {SCHEDULE: list(getattr(P.constants, SCHEDULE))},
    }
    merge_summary(Path(options.summary), {
        "golden_file": {"name": out_path.name, "bytes": out_path.stat().st_size, "sha256": blk.sha256_of(out_path)},
        "stage1_file": {"name": stage1_path.name, "sha256": blk.sha256_of(stage1_path)},
        "parameters": {"grid_frames_height_width": list(options.grid), "stage1_grid_frames_height_width": list(STAGE1_GRID),
                       "video_tokens": tokens["v"], "audio_tokens": tokens["a"], "context_tokens": options.context, "seed": options.seed,
                       "noise_seed": noise_seed, "steps": steps, "layers": layers, "schedule": SCHEDULE + " (stage two, 22B class)",
                       "rule": "Euler (no noise)", "noise_scale": float(noise_scale), "mask": "ones in both streams (no conditioning)",
                       "guidance": "none: one joint transformer call per step",
                       "sigma": "the same sigma goes to both streams at every step",
                       "velocity": "the engine's float32 joint transformer on the CPU (ltx_joint_golden.py), reference RoPE tables",
                       "inputs": ("clean latents: the engine's stage-one joint result (video enlarged 2x in height and width by "
                                  "nearest neighbour, audio as it is); starting states: noise * scale + clean * (1 - scale) of the "
                                  "recorded draws, the video tensor first and then the audio tensor; contexts: the stage-one golden's "
                                  "seeded tensors; positions as in the joint golden"),
                       "layout": ("sigmas, noise_scale [1], v_context [S, 4096], a_context [S, 2048], v_positions [3, Tv, 2], "
                                  "a_positions [1, Ta, 2], per stream p (v, a) p_clean, p_noise_init, p_latent_init [T, 128], per "
                                  "step and stream step<ii>_p_latent (entering), _velocity, _denoised (after the blend), _next, and "
                                  "the float32 forward's _x0 [T, width] and the conditioning vectors " + ", ".join(CHAIN_STAGES) +
                                  " (1-D); bf16_step<ii>_p_latent, _velocity, _next with --bf16")},
        "engine_manual_composition_matches_loop": True,
        "engine_bf16_vs_f32": engine_bf16,
        "tensors": {key: xf.stats_of(value) for key, value in tensors.items()
                    if not key.startswith(("step", "bf16_step")) or key.endswith(("_velocity", "_next"))},
        "seconds_last_run": round(time.time() - started, 1),
    }, reference)
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Golden tensors for the LTX 2.5 distilled passes that carry conditioning or start from an upsampled latent.

ltx_sampler_golden.py records the first stage of the route as the engine runs it with nothing held: a state of pure noise,
one noise level for every token. Two things the native sampler and transformer must also do are not in it:

  * image conditioning. A frame of the latent can be held at an image's latent (the denoise mask of its tokens is 1 - strength,
    zero for a full hold). The engine then hands the transformer one timestep per token (the mask times sigma), so the held
    tokens get a different AdaLN modulation from the free ones, in every block and in the output head, while the text
    cross-attention's AdaLN stays at the pass's sigma.
  * the second pass. The state starts from the upsampled stage-one latent noised by the first sigma of the stage-two schedule,
    the grid is larger, and the step is the plain Euler rule.

This tool runs the engine's own code for both on the CPU, video only, and records what the native core is judged against.

What the engine does (read from backend/engine/models/ltx2: ltx_core/conditioning/types/latent_cond.py, ltx_core/types.py,
ltx_core/model/transformer/transformer_args.py and model.py, ltx_pipelines/utils/helpers.py)
  * VideoConditionByLatentIndex replaces the tokens of a latent frame with the image's tokens in the latent AND in the clean
    latent, and sets their denoise mask to 1 - strength. The noiser then forms latent = noise * (mask * scale) + latent * (1 -
    mask * scale), so a held token stays at its image latent and a token at strength s enters at a blend of the two.
  * The timesteps are formed once per pass into a compression plan (build_timestep_compression_plan: one group per latent
    frame when the mask is constant within each frame) and per step as plan.frame_mask * sigma. The preprocessor turns them into
    a base timestep, timesteps / sigma, ONCE per pass (it is cached in the state's runtime cache, so the sigma it divides by is the
    pass's first), and per step embeds (base * sigma) * 1000 in float32. For a mask of 0 or 1 that is exact whatever the
    first sigma is; for a fractional mask it matters only when the first sigma is not 1.0. The prompt AdaLN is embedded from
    the pass's sigma alone.
  * The main AdaLN output and the embedded timestep then exist once per group; the blocks and the output head broadcast them
    over the group's tokens.
  * The denoised estimate and the step rule are the ones of ltx_sampler_golden.py (per-token timesteps mask * sigma, the blend
    with the clean latent after the estimate and after an ancestral update).

What is the engine's and what is this script's
  * The loop, both step rules, the noiser, the conditioning item's arithmetic, the timestep plan, the preprocessor, every block and
    the output head are the engine's own code. The recorded tensors are what they produced.
  * The held latents are fixed random tensors (a stand-in for an encoded image). The stage-two input is the engine's stage-one
    final latent (the golden of ltx_sampler_golden.py) enlarged by nearest-neighbour 2x in height and width: the real upsampler
    is a learned network that the native core does not have, so this tensor is a labelled test input, not what the pipeline's
    upsampler would give.
  * The noise is drawn on the CPU by torch's CPU generator; the native sampler takes noise as an input.
  * The audio stream is not run (the same simplification as the transformer golden).
  * No device is visible to this process.

Cases (grid is frames x height x width of latent tokens, 128 channels; context is the 32-token golden context)
  cond1        stage one, 3 x 4 x 4 = 48 tokens, ancestral, frame masks (0.0, 0.4, 1.0): frame 0 held at its image latent, frame 1
               at strength 0.6, frame 2 free; the block-by-block forward of step 5 is recorded as well
  stage2       stage two for the 22B class, 2 x 8 x 16 = 256 tokens, Euler, from the upsampled latent noised by 0.85
  stage2_cond  stage two with frame 0 held (masks 1.0 on frame 1)

Scale probes (--scale-probes, about a minute, no case is run)
  An image strength below one at a first sigma other than 1.0 is the one place where the engine's cached base timestep is not the
  denoise mask bit for bit, and none of the cases reaches it. The probes run the engine's plan and preprocessor for eight latent
  frames of distinct masks at each first sigma of the routes (1.0, 0.85, 0.909375) and record the base timestep as float32 bit
  patterns in the summary, where a test that needs no checkpoint compares the native formula with it.

Outputs
  --out-dir  one safetensors file per case, by default Temp/golden/ (not committed)
  --summary  a JSON record that is committed, by default native/tests/data/ltx25_pass_golden.json: hashes, run parameters,
             tensor statistics, digests of the engine sources, the engine's bfloat16-against-float32 deviation per step

Run it with the reference engine's interpreter (it needs torch and the engine's own imports):

    <reference python> native/tools/ltx_pass_golden.py [--case cond1|stage2|stage2_cond|all] [--no-bf16]
    <reference python> native/tools/ltx_pass_golden.py --scale-probes
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ltx_block_golden as blk  # noqa: E402
import ltx_sampler_golden as smp  # noqa: E402
import ltx_transformer_golden as xf  # noqa: E402

SCHEMA = "zethus.native.ltx_pass_golden/1"
REPO = blk.REPO
SUMMARY_FILE = REPO / "native" / "tests" / "data" / "ltx25_pass_golden.json"
STAGE1_GOLDEN = REPO / "Temp" / "golden" / "ltx25_sampler_t64_s32.safetensors"
STAGE1_GRID = (2, 4, 8)

REFERENCE_SOURCES = smp.REFERENCE_SOURCES + (
    "models/ltx2/ltx_core/conditioning/types/latent_cond.py",
    "models/ltx2/ltx_core/model/transformer/transformer_args.py",
    "models/ltx2/ltx_core/model/transformer/modality.py",
    "models/ltx2/ltx_core/model/transformer/model.py",
    "models/ltx2/ltx_core/model/transformer/transformer.py",
)


@dataclasses.dataclass(frozen=True)
class CaseSpec:
    name: str
    what: str
    grid: tuple                  # frames, height, width of the pass
    schedule: str                # attribute of the engine's constants module
    rule: str                    # "ancestral" | "euler"
    frame_masks: tuple           # the denoise mask of every token of each latent frame (1.0 free, 0.0 held)
    from_upsampled: bool         # the state starts from the upsampled stage-one latent and is noised by the first sigma
    seed_offset: int             # the initial noise draw is seeded seed + seed_offset
    forward_step: int | None     # record the block-by-block forward of this step (small grids only)


CASES = (
    CaseSpec("cond1", "stage one with frame 0 held at an image latent and frame 1 at strength 0.6", (3, 4, 4),
             "DISTILLED_SIGMA_VALUES", "ancestral", (0.0, 0.4, 1.0), False, 21, 5),
    CaseSpec("stage2", "stage two for the 22B class from the upsampled stage-one latent", (2, 8, 16),
             "DISTILLED_8_STEPS_STAGE_2_SIGMA_VALUES", "euler", (1.0, 1.0), True, 22, None),
    CaseSpec("stage2_cond", "stage two with frame 0 held at an image latent", (2, 8, 16),
             "DISTILLED_8_STEPS_STAGE_2_SIGMA_VALUES", "euler", (0.0, 1.0), True, 23, None),
)

IMAGE_SEED_OFFSET = 31          # the held latents: a normal tensor seeded seed + 31
CONDITIONING_PER_RUN = ("t_proj", "t_h1", "t_emb", "mod")      # one row per run of equal mask
CONDITIONING_SHARED = ("p_h1", "p_emb", "prompt_mod")          # from the pass's sigma alone


def f32(tensor):
    return xf.f32(tensor)


# --------------------------------------------------------------------------------------------------------- the runs
def token_mask(torch, spec: CaseSpec):
    frames, height, width = spec.grid
    if len(spec.frame_masks) != frames:
        raise SystemExit(f"[{spec.name}] {len(spec.frame_masks)} frame masks for {frames} frames")
    per_frame = torch.tensor(spec.frame_masks, dtype=torch.float32)
    return per_frame.view(frames, 1).expand(frames, height * width).reshape(1, -1, 1).contiguous()


def runs_of_mask(torch, mask):
    """Contiguous runs of tokens with exactly equal float32 mask values: [(first_token, tokens, value)]."""
    values = mask.reshape(-1)
    runs, start = [], 0
    for index in range(1, values.shape[0] + 1):
        if index == values.shape[0] or not torch.equal(values[index], values[start]):
            runs.append((start, index - start, float(values[start])))
            start = index
    return runs


def upsampled_stage1_latent(engine, spec: CaseSpec):
    """The engine's stage-one final latent (the golden of ltx_sampler_golden.py), nearest-neighbour 2x in height and width."""
    torch = engine.torch
    from safetensors.torch import load_file
    if not STAGE1_GOLDEN.is_file():
        raise SystemExit(f"{STAGE1_GOLDEN} is absent; run native/tools/ltx_sampler_golden.py --what chain --bf16 first")
    tensors = load_file(str(STAGE1_GOLDEN))
    final = tensors["step07_next"]
    frames, height, width = STAGE1_GRID
    if tuple(spec.grid) != (frames, height * 2, width * 2):
        raise SystemExit(f"[{spec.name}] the grid {spec.grid} is not the stage-one grid {STAGE1_GRID} enlarged 2x")
    channels = final.shape[-1]
    grid = final.reshape(frames, height, width, channels)
    grid = grid.repeat_interleave(2, dim=1).repeat_interleave(2, dim=2)
    return grid.reshape(1, -1, channels).contiguous()


def initial_state(P: smp.Pieces, engine, spec: CaseSpec, seed: int, sigmas, positions, channels: int):
    """The state the engine's pipeline hands the loop: the clean latent with the image tokens in place, then noised."""
    torch = engine.torch
    tokens = spec.grid[0] * spec.grid[1] * spec.grid[2]
    shape = (1, tokens, channels)
    mask = token_mask(torch, spec)
    image = blk.seeded_normal(torch, shape, seed + IMAGE_SEED_OFFSET)
    base = upsampled_stage1_latent(engine, spec) if spec.from_upsampled else torch.zeros(shape)
    clean = torch.where(mask < 1.0, image, base)
    state = P.state(clean, mask, positions)
    noise_scale = sigmas[0] if spec.from_upsampled else 1.0   # a float32 tensor for stage two, the default 1.0 for stage one
    noise_seed = seed + spec.seed_offset
    noised = P.noised(state, torch.Generator().manual_seed(noise_seed), noise_scale)
    noise_init = torch.randn(shape, generator=torch.Generator().manual_seed(noise_seed), dtype=torch.float32)
    scaled = mask * noise_scale
    if not torch.equal(noised.latent, noise_init * scaled + state.clean_latent * (1 - scaled)):
        raise SystemExit(f"[{spec.name}] the noiser's state is not noise * scaled_mask + clean * (1 - scaled_mask) of the recorded draw")
    return noised, noise_init, noise_scale, noise_seed


# ------------------------------------------------------------------------------------------------------ the forward
def per_run_rows(torch, rows, frame_runs, label):
    """`rows` holds one vector per latent frame (or one per token); keep the first of each run, after checking that the rows
    of a run are bit-identical (they were formed from the same timestep)."""
    out = []
    for first_frame, frame_count in frame_runs:
        block = rows[first_frame:first_frame + frame_count]
        if not all(torch.equal(block[0], r) for r in block[1:]):
            raise SystemExit(f"[{label}] the rows of one run of equal mask are not bit-identical")
        out.append(block[0])
    return torch.stack(out)


def forward_masked(engine, parts, checkpoint, cfg, model, dtype, layers, tables, latent, context, positions, timesteps, frame_indices,
                   sigma, cache, frame_runs, label, record_blocks):
    """The engine's video forward on the CPU for a state with a denoise mask: the Modality carries the engine's per-frame
    timesteps and frame indices and the pass's runtime cache. Returns the stages the native model reports, per run where the
    stage differs between runs."""
    torch = engine.torch
    eps = cfg["norm_eps"]
    scale_multiplier = float(cfg["timestep_scale_multiplier"])
    with torch.no_grad():
        modality = parts.modality.Modality(
            latent=latent.to(dtype), sigma=sigma.reshape(1).to(torch.float32), timesteps=timesteps, positions=positions,
            context=context.to(dtype), frame_indices=frame_indices, runtime_cache=cache)
        prepared = model.video_args_preprocessor.prepare(modality)
        frames = timesteps.shape[1]
        if prepared.timesteps.shape[1] != frames or prepared.embedded_timestep.shape[1] != frames:
            raise SystemExit(f"[{label}] the preprocessor returned {tuple(prepared.timesteps.shape)} for {frames} timestep groups")

        # the main AdaLN module by module, from the base timestep the engine cached on its first call of the pass
        adaln = model.adaln_single
        base = cache.base_timestep
        if base is None:
            raise SystemExit(f"[{label}] the preprocessor cached no base timestep")
        step_timestep = base * sigma.reshape(1, 1).to(torch.float32) * scale_multiplier
        projection = adaln.emb.time_proj(step_timestep.flatten())
        h1 = adaln.emb.timestep_embedder.linear_1(projection.to(dtype))
        emb = adaln.emb.timestep_embedder.linear_2(adaln.emb.timestep_embedder.act(h1))
        modulation = adaln.linear(adaln.silu(emb))
        agreement = {
            "mod": blk.distance(prepared.timesteps.reshape(frames, -1), modulation.reshape(frames, -1)),
            "t_emb": blk.distance(prepared.embedded_timestep.reshape(frames, -1), emb.reshape(frames, -1)),
        }
        if any(entry["max_abs"] != 0.0 for entry in agreement.values()):
            raise SystemExit(f"[{label}] the preprocessor and the module-by-module path disagree: {agreement}")
        shared = xf.conditioning_by_module(engine, model, dtype, sigma.reshape(1).to(torch.float32), scale_multiplier)
        prompt_check = blk.distance(prepared.prompt_timestep, shared["prompt_mod"])
        if prompt_check["max_abs"] != 0.0:
            raise SystemExit(f"[{label}] the prompt AdaLN differs from its module-by-module value: {prompt_check}")

        cond = {
            "t_proj": per_run_rows(torch, f32(projection), frame_runs, label),
            "t_h1": per_run_rows(torch, f32(h1), frame_runs, label),
            "t_emb": per_run_rows(torch, f32(emb), frame_runs, label),
            "mod": per_run_rows(torch, f32(modulation), frame_runs, label),
            "p_h1": f32(shared["p_h1"]).reshape(-1), "p_emb": f32(shared["p_emb"]).reshape(-1),
            "prompt_mod": f32(shared["prompt_mod"]).reshape(-1),
        }
        state = dataclasses.replace(prepared, x=prepared.x.clone(), positional_embeddings=tables)
        blocks = []
        for index in range(layers):
            t0 = time.time()
            block, _ = blk.build_block(engine, checkpoint, index, dtype)
            built = time.time() - t0
            t0 = time.time()
            video, _ = block(state, None)
            state = video
            if record_blocks:
                blocks.append(f32(video.x))
            del block
            print(f"[{label} block {index:02d}] built {built:.1f}s, run {time.time() - t0:.1f}s", flush=True)
        shift, scale, normed, velocity = xf.output_head(engine, parts, model, state.x, prepared.embedded_timestep, eps)
        engine_velocity = model._process_output(model.scale_shift_table, model.norm_out, model.proj_out, state.x.clone(),
                                                prepared.embedded_timestep)
        same = blk.distance(velocity, engine_velocity)
        if same["max_abs"] != 0.0:
            raise SystemExit(f"[{label}] the engine's output head and the stage-wise recomputation disagree: {same}")
        head = {"out_shift": per_run_rows(torch, f32(shift).reshape(frames, -1), frame_runs, label),
                "out_scale": per_run_rows(torch, f32(scale).reshape(frames, -1), frame_runs, label),
                "out_norm": f32(normed)}
    return {"x0": f32(prepared.x), "cond": cond, "blocks": blocks, "head": head, "velocity": velocity}


def frame_runs_of(masks):
    """Runs of latent frames with equal mask: [(first_frame, frames)]."""
    runs, start = [], 0
    for index in range(1, len(masks) + 1):
        if index == len(masks) or masks[index] != masks[start]:
            runs.append((start, index - start))
            start = index
    return runs


def velocity_function(P, engine, parts, checkpoint, cfg, model, dtype, layers, tables, positions, context, mask, label, sink, forward_step):
    """The engine's transformer as the pass's velocity. The timesteps come from the engine's own plan; the runtime cache is
    shared by the pass's steps, as the pipeline's state shares it."""
    torch = engine.torch
    cache = P.types.LatentStateRuntimeCache()
    plan = P.helpers.build_timestep_compression_plan(mask, positions)
    if plan.frame_mask is None:
        raise SystemExit(f"[{label}] the engine built no timestep compression plan for this mask")
    frame_masks = [float(v) for v in plan.frame_mask[0]]
    frame_runs = frame_runs_of(frame_masks)

    def velocity_for(latent, sigma, step):
        timesteps, frame_indices = P.helpers.timesteps_from_mask(mask, sigma, plan=plan)
        record = step == forward_step
        run = forward_masked(engine, parts, checkpoint, cfg, model, dtype, layers, tables, latent.to(torch.float32), context, positions,
                             timesteps, frame_indices, sigma, cache, frame_runs, f"{label} step {step}", record)
        if sink is not None:
            sink[step] = {"x0": run["x0"].reshape(latent.shape[-2], -1), **run["cond"], "head": run["head"], "blocks": run["blocks"]}
        return run["velocity"]
    return velocity_for, frame_runs, cache


def manual_chain_state(P, velocity_for, sigmas, state32, stepper, noises, dtype):
    """The same pass written out with the engine's own pieces, the latent state held in `dtype` as the engine holds it."""
    state = dataclasses.replace(state32, latent=state32.latent.to(dtype), clean_latent=state32.clean_latent.to(dtype))
    records = []
    for i in range(len(sigmas) - 1):
        velocity = velocity_for(state.latent, sigmas[i], i)
        denoised = P.denoised_of(state, velocity, sigmas[i])
        records.append((state.latent.clone(), velocity.detach().clone(), denoised.detach().clone()))
        latent = P.manual_step(state, denoised, sigmas, i, stepper, None if noises is None else noises[i].to(dtype))
        state = dataclasses.replace(state, latent=latent)
    return state, records


# ------------------------------------------------------------------------------------------------------------ a case
def run_case(P, engine, parts, checkpoint, cfg, spec: CaseSpec, options, tables_for, model32, model16):
    torch = engine.torch
    heads, head_dim = cfg["num_attention_heads"], cfg["attention_head_dim"]
    channels = cfg["in_channels"]
    layers = options.layers or cfg["num_layers"]
    sigmas_all = P.schedule(spec.schedule)
    steps = options.steps or (len(sigmas_all) - 1)
    if steps > len(sigmas_all) - 1:
        raise SystemExit(f"--steps {steps} is more than the schedule's {len(sigmas_all) - 1}")
    full = layers == cfg["num_layers"] and steps == len(sigmas_all) - 1
    sigmas = sigmas_all[: steps + 1].clone()
    if steps < len(sigmas_all) - 1:
        sigmas[-1] = 0.0
    tokens = spec.grid[0] * spec.grid[1] * spec.grid[2]
    ancestral = spec.rule == "ancestral"
    print(f"[{spec.name}] {spec.what}: {layers} blocks, {steps} steps, {tokens} tokens ({'x'.join(map(str, spec.grid))}), "
          f"{options.context} context tokens", flush=True)

    positions = blk.make_positions(torch, spec.grid)
    tables = tables_for(positions)
    context = blk.seeded_normal(torch, (1, options.context, cfg["cross_attention_dim"]), options.seed + 1)
    state0, noise_init, noise_scale, noise_seed = initial_state(P, engine, spec, options.seed, sigmas_all, positions, channels)
    mask = state0.denoise_mask
    runs = runs_of_mask(torch, mask)
    shape = (1, tokens, channels)
    stepper = P.stepper(spec.rule)
    noises = P.replay_noise(shape, torch.float32, noise_seed + 10000, steps) if ancestral else None

    sink = {}
    velocity32, frame_runs, cache32 = velocity_function(P, engine, parts, checkpoint, cfg, model32, torch.float32, layers, tables,
                                                        positions, context, mask, f"{spec.name} f32", sink, spec.forward_step)
    token_runs = [(first * spec.grid[1] * spec.grid[2], count * spec.grid[1] * spec.grid[2]) for first, count in frame_runs]
    if [(s, n) for s, n, _ in runs] != token_runs:
        raise SystemExit(f"[{spec.name}] the token runs {runs} are not the frame runs {frame_runs}")
    t0 = time.time()
    final32, records32 = P.run_loop(sigmas, state0, stepper, velocity32, noise_seed + 10000 if ancestral else None)
    print(f"[{spec.name}] float32 chain: {steps} steps in {time.time() - t0:.1f}s", flush=True)
    smp.check_against_loop(P, f"{spec.name} f32", sigmas, stepper, noises, records32, final32, mask, positions, state0.clean_latent)

    # The timestep scale of every token: the base timestep the engine cached on the pass's first call (the compression plan's
    # per-frame timesteps divided by the first sigma), the value its per-step timesteps are (base * sigma) * 1000 of.
    base = cache32.base_timestep
    if base is None or base.dtype != torch.float32 or tuple(base.shape) != (1, spec.grid[0]):
        found = None if base is None else (base.dtype, tuple(base.shape))
        raise SystemExit(f"[{spec.name}] the engine's cached base timestep is {found}, expected float32 of shape (1, {spec.grid[0]})")
    token_scale = base.reshape(spec.grid[0]).repeat_interleave(spec.grid[1] * spec.grid[2]).contiguous().clone()
    token_scale_is_mask = bool(torch.equal(token_scale, mask.reshape(tokens)))
    print(f"[{spec.name}] the cached base timestep per token {'equals' if token_scale_is_mask else 'differs from'} the denoise mask "
          f"(bit for bit); values {sorted(set(float(v) for v in token_scale))}", flush=True)

    tensors = {"sigmas": sigmas.clone(), "context": context.reshape(options.context, -1).contiguous(),
               "positions": positions.reshape(3, tokens, 2).contiguous(), "latent_init": smp.rows(state0.latent),
               "clean": smp.rows(state0.clean_latent), "mask": mask.reshape(tokens).contiguous().clone(),
               "token_scale": token_scale,
               "noise_init": smp.rows(noise_init), "noise_scale": torch.tensor([float(noise_scale)], dtype=torch.float32),
               "cos": f32(tables[0]), "sin": f32(tables[1])}
    forward_record = None
    for i in range(steps):
        tensors[f"step{i:02d}_latent"] = smp.rows(records32[i][0])
        tensors[f"step{i:02d}_velocity"] = smp.rows(records32[i][1])
        tensors[f"step{i:02d}_denoised"] = smp.rows(records32[i][2])
        if ancestral:
            tensors[f"step{i:02d}_noise"] = smp.rows(noises[i])
        tensors[f"step{i:02d}_next"] = smp.rows(records32[i + 1][0] if i + 1 < steps else final32.latent)
        kept = sink[i]
        tensors[f"step{i:02d}_x0"] = kept["x0"]
        for name in (*CONDITIONING_PER_RUN, *CONDITIONING_SHARED):
            tensors[f"step{i:02d}_{name}"] = kept[name].contiguous()
        if kept["blocks"]:
            forward_record = i
            tensors["fwd_x0"] = kept["x0"].clone()   # its own storage: safetensors refuses two names for one tensor
            for index, value in enumerate(kept["blocks"]):
                tensors[xf.block_stage(index)] = value
            for name, value in kept["head"].items():
                tensors[f"fwd_{name}"] = value.contiguous()
        sink[i] = None

    engine_bf16 = None
    if not options.no_bf16:
        t0 = time.time()
        sink16 = {}
        velocity16, _, _ = velocity_function(P, engine, parts, checkpoint, cfg, model16, torch.bfloat16, layers, tables, positions,
                                             context, mask, f"{spec.name} bf16", sink16, None)
        final16, records16 = manual_chain_state(P, velocity16, sigmas, state0, stepper, noises, torch.bfloat16)
        print(f"[{spec.name}] bfloat16 chain: {steps} steps in {time.time() - t0:.1f}s", flush=True)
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
        print(f"[{spec.name}] engine bf16 vs f32, latent after each step (rel_l2): "
              + ", ".join(f"{d['rel_l2']:.2e}" for d in engine_bf16["latent_after_step"]), flush=True)

    name = f"ltx25_pass_{spec.name}" + ("" if full else f"_L{layers}_N{steps}")
    out_path = Path(options.out_dir) / (name + ".safetensors")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {"schema": SCHEMA, "case": spec.name, "layers": str(layers), "steps": str(steps), "tokens": str(tokens),
                "context": str(options.context), "seed": str(options.seed), "grid": "x".join(map(str, spec.grid)),
                "rule": spec.rule, "schedule": spec.schedule, "runs": str(len(runs)),
                "forward_step": "" if forward_record is None else str(forward_record)}
    from safetensors.torch import save_file
    save_file({key: value.detach().clone().contiguous() for key, value in tensors.items()}, str(out_path), metadata=metadata)
    print(f"[{spec.name}] wrote {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)", flush=True)
    if not full:
        return None
    return {
        "golden_file": {"name": out_path.name, "bytes": out_path.stat().st_size, "sha256": blk.sha256_of(out_path)},
        "parameters": {
            "what": spec.what, "grid_frames_height_width": list(spec.grid), "tokens": tokens, "context_tokens": options.context,
            "seed": options.seed, "steps": steps, "layers": layers, "schedule": spec.schedule,
            "sigmas": [float(v) for v in sigmas_all], "rule": "ancestral Euler (eta 1, s_noise 1)" if ancestral else "Euler",
            "initial_noise_seed": noise_seed, "step_noise_seed": noise_seed + 10000 if ancestral else None,
            "noise_scale": ("the first sigma of the schedule (a float32 tensor)" if spec.from_upsampled else "1.0"),
            "frame_masks": list(spec.frame_masks), "runs_first_token_tokens_mask": [list(r) for r in runs],
            "held_latent": f"a normal tensor seeded seed + {IMAGE_SEED_OFFSET}, in the clean latent where the mask is below one",
            "start": ("the engine's stage-one final latent (ltx_sampler_golden.py, 2 x 4 x 8) enlarged 2x in height and width by "
                      "nearest neighbour: a labelled test input, not the learned upsampler's output") if spec.from_upsampled
                     else "zeros (pure noise where the mask is one)",
            "guidance": "none: one transformer call per step",
            "velocity": "the engine's float32 video transformer on the CPU, per-frame timesteps and frame indices from the engine's "
                        "compression plan, the pass's runtime cache, reference RoPE tables",
            "rope": "the reference tables (precompute_freqs_cis), not the preprocessor's cache",
            "layout": "sigmas, context [S, 4096], positions [3, T, 2], latent_init (the noised state) [T, 128], clean [T, 128], mask [T], "
                      "token_scale [T], noise_init [T, 128], noise_scale [1], cos and sin [heads, T, head_dim / 2], "
                      "per step step<ii>_latent (entering), "
                      "_velocity, _denoised (after the blend), _noise (ancestral only), _next, _x0 [T, 4096], and the conditioning: "
                      "_t_proj, _t_h1, _t_emb, _mod with one row per run of equal mask ([runs, width], one row when there is one run), "
                      "_p_h1, _p_emb, _prompt_mod (1-D); bf16_step<ii>_latent, _velocity, _next; with a forward step: fwd_x0, "
                      "x_block00 .. x_block47 [T, 4096], fwd_out_shift and fwd_out_scale [runs, 4096], fwd_out_norm [T, 4096]",
        },
        "forward": None if forward_record is None else {
            "step": forward_record, "sigma": float(sigmas[forward_record]),
            "stages": ["fwd_x0", *(xf.block_stage(i) for i in range(layers)), "fwd_out_shift", "fwd_out_scale", "fwd_out_norm"]},
        "engine_manual_composition_matches_loop": True,
        "token_scale": {
            "what": ("the engine's cached base timestep (the compression plan's per-frame timesteps over the pass's first sigma), "
                     "expanded to the tokens; the engine embeds (token_scale * sigma) * timestep_scale for each token's AdaLN"),
            "equals_denoise_mask_bit_for_bit": token_scale_is_mask,
            "distinct_values": sorted(set(float(v) for v in token_scale)),
        },
        "engine_bf16_vs_f32": engine_bf16,
        "tensors": {key: xf.stats_of(value) for key, value in tensors.items()
                    if key in ("sigmas", "latent_init", "clean", "mask", "noise_scale") or key.endswith(("_velocity", "_next")) and key.startswith("step")},
    }


# ---------------------------------------------------------------------------------------------------------------- main
def merge_summary(path: Path, name: str, value: dict, reference: dict) -> None:
    summary = {}
    if path.exists():
        summary = json.loads(path.read_text(encoding="utf-8"))
    summary["schema"] = SCHEMA
    summary["reference"] = reference
    summary.setdefault("cases", {})[name] = value
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[pass golden] wrote {path} ({name})", flush=True)


# --------------------------------------------------------------------------------------------------------- scale probes
# An image strength below one at a first sigma other than 1.0 is the one place where the engine's cached base timestep (the plan's
# per-frame timesteps divided by the pass's first sigma) is not the denoise mask bit for bit. The cases above never reach it (their
# masks are 0 or 1, or their first sigma is 1.0), so it is probed on its own, cheaply: eight latent frames of distinct masks, each of
# the three first sigmas of the routes, the engine's own plan and preprocessor with the checkpoint's AdaLN weights and no blocks
# (the base timestep does not depend on them). The committed summary carries the engine's values as float32 bit patterns; a test
# that needs no checkpoint compares the native formula against them.
PROBE_FRAME_MASKS = (0.0, 0.4, 1.0, 0.6, 0.25, 0.9, 0.123, 0.5)
PROBE_GRID = (len(PROBE_FRAME_MASKS), 2, 2)
SCALE_PROBES = (
    ("DISTILLED_SIGMA_VALUES", "stage one: the first sigma is 1.0"),
    ("DISTILLED_8_STEPS_STAGE_2_SIGMA_VALUES", "stage two for the 22B class: the first sigma is 0.85"),
    ("STAGE_2_DISTILLED_SIGMA_VALUES", "stage two, compact schedule: the first sigma is 0.909375"),
)


def float32_bits(torch, tensor):
    flat = tensor.detach().to(torch.float32).contiguous().reshape(-1)
    return [int(v) & 0xFFFFFFFF for v in flat.view(torch.int32).tolist()]


def run_scale_probes(P, engine, parts, checkpoint, cfg, options, tables_for, model32):
    torch = engine.torch
    positions = blk.make_positions(torch, PROBE_GRID)
    tables = tables_for(positions)
    tokens = PROBE_GRID[0] * PROBE_GRID[1] * PROBE_GRID[2]
    context = blk.seeded_normal(torch, (1, 4, cfg["cross_attention_dim"]), options.seed + 1)
    latent = blk.seeded_normal(torch, (1, tokens, cfg["in_channels"]), options.seed + 2)
    probes = []
    for schedule, what in SCALE_PROBES:
        spec = CaseSpec(f"probe {schedule}", what, PROBE_GRID, schedule, "euler", PROBE_FRAME_MASKS, False, 0, None)
        sigmas = P.schedule(schedule)
        mask = token_mask(torch, spec)
        velocity_for, _, cache = velocity_function(P, engine, parts, checkpoint, cfg, model32, torch.float32, 0, tables, positions, context,
                                                   mask, spec.name, None, None)
        velocity_for(latent, sigmas[0], 0)
        base = cache.base_timestep
        if base is None or base.dtype != torch.float32 or tuple(base.shape) != (1, PROBE_GRID[0]):
            found = None if base is None else (base.dtype, tuple(base.shape))
            raise SystemExit(f"[{spec.name}] the engine's cached base timestep is {found}, expected float32 of shape (1, {PROBE_GRID[0]})")
        frame_masks = mask.reshape(tokens)[:: PROBE_GRID[1] * PROBE_GRID[2]]
        frame_base = base.reshape(-1)
        differs = [index for index in range(PROBE_GRID[0]) if not torch.equal(frame_base[index], frame_masks[index])]
        print(f"[{spec.name}] first sigma {float(sigmas[0])!r}: the base timestep differs from the mask in {len(differs)} of "
              f"{PROBE_GRID[0]} frames {differs}", flush=True)
        probes.append({
            "what": what, "schedule": schedule, "first_sigma": float(sigmas[0]), "first_sigma_bits": float32_bits(torch, sigmas[:1])[0],
            "grid_frames_height_width": list(PROBE_GRID),
            "frame_mask_bits": float32_bits(torch, frame_masks), "base_timestep_bits": float32_bits(torch, frame_base),
            "frame_masks": [float(v) for v in frame_masks], "base_timestep": [float(v) for v in frame_base],
            "frames_where_base_differs_from_mask": differs,
        })
    return probes


def merge_probes(path: Path, probes: list, reference: dict) -> None:
    summary = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    summary["schema"] = SCHEMA
    summary.setdefault("reference", reference)
    summary["scale_probes"] = {
        "what": ("The engine's cached base timestep (the compression plan's per-frame timesteps divided by the first sigma of the pass, "
                 "float32) for frames of distinct denoise masks at each first sigma of the routes, from the engine's own plan and "
                 "preprocessor; values are float32 bit patterns. A mask of 0 or 1 comes back exactly; a fractional mask need not when "
                 "the first sigma is not 1.0."),
        "probes": probes,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[pass golden] wrote {path} (scale probes)", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case", choices=("all", *(c.name for c in CASES)), default="all")
    parser.add_argument("--context", type=int, default=32, help="text context tokens (default 32)")
    parser.add_argument("--seed", type=int, default=20261028)
    parser.add_argument("--layers", type=int, default=0, help="blocks to run (default: all of the checkpoint's; fewer is a smoke run)")
    parser.add_argument("--steps", type=int, default=0, help="steps to run (default: the whole schedule; fewer is a smoke run)")
    parser.add_argument("--no-bf16", action="store_true", help="skip the engine's bfloat16 chain")
    parser.add_argument("--scale-probes", action="store_true",
                        help="run only the base-timestep probes (about a minute) and merge them into the summary; no case is run")
    parser.add_argument("--ckpts", default=None, help="checkpoint root (default ZETHUS_CKPTS_DIR or <repo>/ckpts)")
    parser.add_argument("--out-dir", default=str(REPO / "Temp" / "golden"))
    parser.add_argument("--summary", default=str(SUMMARY_FILE))
    parser.add_argument("--threads", type=int, default=0, help="CPU threads (0: the interpreter's default)")
    options = parser.parse_args()

    started = time.time()
    blk.prepare_cpu_environment()
    engine = blk.Engine()
    torch = engine.torch
    if options.threads > 0:
        torch.set_num_threads(options.threads)
    P = smp.Pieces(engine)
    parts = xf.Parts(engine)
    checkpoint = blk.Checkpoint(blk.find_checkpoint(options.ckpts), torch)
    cfg = checkpoint.transformer_config()
    heads, head_dim = cfg["num_attention_heads"], cfg["attention_head_dim"]
    dim = heads * head_dim
    if options.layers > cfg["num_layers"]:
        raise SystemExit(f"--layers {options.layers} is more than the checkpoint's {cfg['num_layers']} blocks")
    rope_type = engine.rope.LTXRopeType(cfg["rope_type"])
    grid_generator = (engine.rope.generate_freq_grid_np if cfg.get("frequencies_precision") == "float64"
                      else engine.rope.generate_freq_grid_pytorch)

    def tables_for(positions):
        return engine.rope.precompute_freqs_cis(
            positions, dim=dim, out_dtype=torch.float32, theta=cfg["positional_embedding_theta"],
            max_pos=list(cfg["positional_embedding_max_pos"]), use_middle_indices_grid=cfg["use_middle_indices_grid"],
            num_attention_heads=heads, rope_type=rope_type, freq_grid_generator=grid_generator)

    reference = {
        "what": ("The engine's own distilled sampling loop, conditioning item, noiser, timestep compression plan, argument preprocessor, "
                 "blocks and output head, run on the CPU, video only, for passes with held tokens and for the second pass. The golden "
                 "files are regenerated by native/tools/ltx_pass_golden.py and are not committed; this summary is."),
        "engine_sources_sha256": {rel: blk.sha256_of(blk.ENGINE / rel) for rel in REFERENCE_SOURCES},
        "torch": torch.__version__,
        "schedules": {
            "DISTILLED_SIGMA_VALUES": list(P.constants.DISTILLED_SIGMA_VALUES),
            "DISTILLED_8_STEPS_STAGE_2_SIGMA_VALUES": list(P.constants.DISTILLED_8_STEPS_STAGE_2_SIGMA_VALUES),
        },
        "timestep_scale_multiplier": cfg["timestep_scale_multiplier"],
    }

    model32 = xf.build_head(engine, parts, checkpoint, cfg, torch.float32)
    summary_path = Path(options.summary)
    if options.scale_probes:
        probes = run_scale_probes(P, engine, parts, checkpoint, cfg, options, tables_for, model32)
        merge_probes(summary_path, probes, reference)
        return 0
    model16 = None if options.no_bf16 else xf.build_head(engine, parts, checkpoint, cfg, torch.bfloat16)
    for spec in CASES:
        if options.case not in ("all", spec.name):
            continue
        record = run_case(P, engine, parts, checkpoint, cfg, spec, options, tables_for, model32, model16)
        if record is None:
            print(f"[{spec.name}] a smoke run (fewer layers or steps than the full pass) writes no summary")
            continue
        record["seconds_last_run"] = round(time.time() - started, 1)
        merge_summary(summary_path, spec.name, record, reference)
    return 0


if __name__ == "__main__":
    sys.exit(main())

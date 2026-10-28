#!/usr/bin/env python3
"""Golden tensors for the LTX 2.5 Distilled JOINT sampler chain: both modalities denoised together, as the engine does it.

The native core runs the joint audio/video transformer forward (ltx_joint_golden.py) and, for each stream alone, the distilled
sampler around it (ltx_sampler_golden.py for the video stream, ltx_audio_golden.py for the audio stream). What the engine runs for
an audio plus video job is the two of them in one loop: euler_denoising_loop carries a video state and an audio state, one joint
forward per step returns a velocity for each, and each state is advanced by the step rule along the same sigma schedule. This tool
is the engine's side of the comparison for that loop.

What the engine does (read from backend/engine/models/ltx2: ltx_pipelines/distilled.py, ltx_pipelines/utils/helpers.py,
ltx_core/components/diffusion_steps.py, ltx_core/components/noisers.py, ltx_core/utils.py, ltx_core/model/transformer/model.py)
  * denoise_audio_video builds the two states with ONE noiser: the video state is created and noised first, then the audio state,
    both at noise scale 1.0 from clean latents of zero (no conditioning), so the noiser's generator hands out the video tensor and
    then the audio tensor.
  * Stage one runs the eight steps of DISTILLED_SIGMA_VALUES with the ancestral Euler rule (eta 1, s_noise 1). The ancestral noise
    generator is one generator seeded seed + 10000; in every iteration the loop advances the video state first and then the audio
    state, each drawing one tensor of its own shape, so step i draws the video tensor and then the audio tensor, and the last step's
    two draws are not used (that step returns the denoised estimate).
  * Every step is one joint transformer call (the distilled route uses no guidance): the same sigma goes to both streams, and each
    stream's velocity becomes a denoised estimate with its own per-token timesteps (its denoise mask times sigma); post_process_latent
    then blends each estimate with that stream's clean latent where its mask is below one (an identity for a mask of ones).
  * A stream's state is advanced from the state entering the step: the video update does not reach the audio stream's step.

What is the engine's and what is this script's
  * The loop (euler_denoising_loop), both step rules, the noiser, to_denoised and post_process_latent are the engine's own code,
    imported as they are. The recorded tensors are what they produced.
  * Two kinds of velocity feed the loop. The "math" golden uses seeded random tensors for both streams: it is about the arithmetic of
    the two-state loop only (the order of the draws, the independence of the streams within a step, the masks), is small and is
    committed (native/tests/data/ltx25_joint_chain_math.safetensors), so the sampler's tests run without the checkpoint. The "chain"
    golden uses the engine's own float32 joint transformer (the machinery of ltx_joint_golden.py) on the CPU: eight forwards, each
    with the 48 blocks streamed from the checkpoint, recording per step, for each stream, the latent entering, the velocity, the
    denoised estimate, the noise draw and the latent after the step, and the conditioning vectors of the step; the engine's bfloat16
    chain, with each latent state rounded to bfloat16 after every step as the engine's is, is recorded next to it when asked.
  * The noise is drawn on the CPU by torch's CPU generator. The engine draws on its device (a different stream); the native sampler
    takes the noise as an input and is judged on what it does with it. The noise tensors are recorded.
  * The text contexts are seeded tensors at each stream's width (the connectors are not run), as in ltx_joint_golden.py.
  * No device is visible to this process (the HIP and CUDA runtimes are told so before torch is imported).

Outputs
  --what     math, chain or both (default both)
  --out-dir  where the chain golden file goes (safetensors, float32 tensors), by default Temp/golden/ (not committed)
  --summary  a JSON record that is committed, default native/tests/data/ltx25_joint_chain_golden.json: hashes of the golden files,
             tensor statistics, run parameters, digests of the engine sources, the engine's bfloat16-against-float32 deviation
             per step and stream. A run of one part updates that part and keeps the other.

Run this tool with the reference engine's interpreter (it needs torch and the engine's own imports), for example:

    <reference python> native/tools/ltx_joint_chain_golden.py [--what math|chain|both] [--bf16] [--grid 8 2 4] [--audio-tokens 67]
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ltx_audio_golden as aud  # noqa: E402  (the audio dims, positions and reference tables)
import ltx_block_golden as blk  # noqa: E402  (the engine bring-up, checkpoint reader and block builder this tool shares)
import ltx_joint_golden as jg  # noqa: E402  (the engine's joint forward on the CPU)
import ltx_sampler_golden as sg  # noqa: E402  (the engine's sampler modules and the helpers of the single-stream chain)
import ltx_transformer_golden as xf  # noqa: E402  (the stage statistics and the engine's model parts)

SCHEMA = "zethus.native.ltx_joint_chain_golden/1"
REPO = blk.REPO
DATA_DIR = REPO / "native" / "tests" / "data"
MATH_FILE = DATA_DIR / "ltx25_joint_chain_math.safetensors"
SUMMARY_FILE = DATA_DIR / "ltx25_joint_chain_golden.json"

REFERENCE_SOURCES = tuple(dict.fromkeys(sg.REFERENCE_SOURCES + jg.REFERENCE_SOURCES + (
    "models/ltx2/ltx_core/model/transformer/model.py",
)))

STREAMS = jg.STREAMS  # ("v", "a"): the video stream first, as the engine's loop and noiser order them
STREAM_NAMES = jg.STREAM_NAMES

MATH_VIDEO_TOKENS = 8
MATH_AUDIO_TOKENS = 6
MATH_CHANNELS = 128

# What a step's forward reports about the stream before the blocks run: the input projection and the conditioning vectors of the
# step. They depend on the step's sigma and the weights, not on the latent (x0 does depend on it).
CHAIN_STAGES = ("t_proj", "t_h1", "t_emb", "mod", "p_h1", "p_emb", "prompt_mod",
                "cs_proj", "cs_h1", "cs_emb", "cs_mod", "cg_proj", "cg_h1", "cg_emb", "cg_mod")


def rows(tensor):
    return sg.rows(tensor)


# ------------------------------------------------------------------------------------------------- engine parts
class JointPieces(sg.Pieces):
    """The single-stream tool's engine pieces plus the two-state loop."""

    def run_joint_loop(self, sigmas, video_state, audio_state, stepper, velocity_for, ancestral_seed):
        """The engine's own euler_denoising_loop with both states. `velocity_for(video_latent, audio_latent, sigma_tensor, step)`
        stands in for the joint transformer and returns (video velocity, audio velocity). Returns the final states and, per step,
        {stream: (latent entering, velocity, denoised after the blend)}."""
        torch = self.torch
        records = []

        def denoise_fn(video, audio, schedule, step_index):
            sigma = schedule[step_index]
            v_velocity, a_velocity = velocity_for(video.latent, audio.latent, sigma, step_index)
            x0 = {"v": self.x0_of(video, v_velocity, sigma), "a": self.x0_of(audio, a_velocity, sigma)}  # the loop blends them itself, once
            velocities = {"v": v_velocity, "a": a_velocity}
            states = {"v": video, "a": audio}
            records.append({p: (states[p].latent.clone(), velocities[p].detach().clone(), self.blend(states[p], x0[p]).detach().clone())
                            for p in STREAMS})
            return x0["v"], x0["a"]

        generator = torch.Generator().manual_seed(ancestral_seed) if ancestral_seed is not None else None
        final_video, final_audio = self.helpers.euler_denoising_loop(
            sigmas=sigmas, video_state=video_state, audio_state=audio_state, stepper=stepper, denoise_fn=denoise_fn,
            transformer=types.SimpleNamespace(), ancestral_noise_generator=generator)
        return {"v": final_video, "a": final_audio}, records

    def replay_joint_noise(self, shapes, dtype, seed, count):
        """The tensors the loop's ancestral generator drew, one pair per step (video, then audio), drawn again in the same order."""
        torch = self.torch
        generator = torch.Generator().manual_seed(seed)
        draws = []
        for _ in range(count):
            draws.append({p: torch.randn(shapes[p], generator=generator, dtype=dtype) for p in STREAMS})
        return draws

    def noised_pair(self, states, seed, noise_scale):
        """The two states noised by one noiser, the video state first, as denoise_audio_video does."""
        noiser = self.noisers.GaussianNoiser(self.torch.Generator().manual_seed(seed))
        video = noiser(states["v"], noise_scale)
        audio = noiser(states["a"], noise_scale)
        return {"v": video, "a": audio}

    def initial_noise(self, shapes, seed):
        """The two tensors the noiser draws for the initial states: the first two draws of a generator seeded `seed`."""
        torch = self.torch
        generator = torch.Generator().manual_seed(seed)
        return {p: torch.randn(shapes[p], generator=generator, dtype=torch.float32) for p in STREAMS}


def check_joint_against_loop(P: JointPieces, label, sigmas, stepper, noises, records, finals, masks, positions, cleans):
    """The noise replay and the manual composition of one iteration, per stream, must reproduce the loop's own states bit for bit;
    if they did not, the recorded noise would not be what the loop used. `noises` is None for the plain Euler rule."""
    torch = P.torch
    steps = len(sigmas) - 1
    for i in range(steps):
        for p in STREAMS:
            latent_in, _velocity, denoised = records[i][p]
            entering = P.types.LatentState(latent=latent_in, denoise_mask=masks[p], positions=positions[p], clean_latent=cleans[p])
            nxt = P.manual_step(entering, denoised, sigmas, i, stepper, None if noises is None else noises[i][p])
            expected = records[i + 1][p][0] if i + 1 < steps else finals[p].latent
            if not torch.equal(nxt, expected):
                raise SystemExit(f"[{label}] step {i}, {STREAM_NAMES[p]}: the manual composition of the engine's pieces differs from the "
                                 f"loop's own state ({blk.distance(nxt, expected)}); the recorded noise would not be the loop's")


# -------------------------------------------------------------------------------------------------- math golden
@dataclasses.dataclass(frozen=True)
class JointPassSpec:
    name: str
    schedule: str               # attribute of the engine's constants module
    rule: str                   # "ancestral" | "euler"
    video_mask: tuple | None    # per-token denoise mask of the video state (conditioned tokens below one), or None for all ones
    audio_mask: tuple | None
    what: str


JOINT_PASSES = (
    JointPassSpec("stage1", "DISTILLED_SIGMA_VALUES", "ancestral", None, None,
                  "stage one of the LTX 2.5 route for both streams: 8 steps from pure noise, ancestral Euler, no conditioning"),
    JointPassSpec("stage1_euler", "DISTILLED_SIGMA_VALUES", "euler", None, None,
                  "the same schedule with the plain Euler rule (the engine's choice when the route is not LTX 2.5)"),
    JointPassSpec("stage1_conditioned", "DISTILLED_SIGMA_VALUES", "ancestral", (0.0, 0.0, 0.4, 1.0, 1.0, 1.0, 1.0, 1.0),
                  (0.0, 0.7, 1.0, 1.0, 1.0, 1.0),
                  "stage one with conditioned tokens in both streams: two video tokens held at their clean latent and one at strength "
                  "0.6, one audio token held and one at strength 0.3"),
)


def run_math_pass(P: JointPieces, spec: JointPassSpec, seed: int) -> dict:
    torch = P.torch
    sigmas = P.schedule(spec.schedule)
    steps = len(sigmas) - 1
    ancestral = spec.rule == "ancestral"
    tokens = {"v": MATH_VIDEO_TOKENS, "a": MATH_AUDIO_TOKENS}
    shapes = {p: (1, tokens[p], MATH_CHANNELS) for p in STREAMS}
    given = {"v": spec.video_mask, "a": spec.audio_mask}
    masks, cleans, positions = {}, {}, {}
    for p, offset in (("v", 8), ("a", 9)):
        masks[p] = (torch.ones(1, tokens[p], 1, dtype=torch.float32) if given[p] is None
                    else torch.tensor(given[p], dtype=torch.float32).view(1, tokens[p], 1))
        clean = torch.zeros(shapes[p])
        if given[p] is not None:
            conditioning = blk.seeded_normal(torch, shapes[p], seed + offset)
            clean = torch.where(masks[p] < 1.0, conditioning, clean)
        cleans[p] = clean
        positions[p] = torch.zeros(1, 3 if p == "v" else 1, tokens[p], 2)
    initial = {p: P.state(cleans[p], masks[p], positions[p]) for p in STREAMS}
    states = P.noised_pair(initial, seed, 1.0)
    # the noiser's formula written out on the recorded draws must give the states the engine's noiser made
    noise_init = P.initial_noise(shapes, seed)
    for p in STREAMS:
        scaled = masks[p] * 1.0
        if not torch.equal(states[p].latent, noise_init[p] * scaled + states[p].clean_latent * (1 - scaled)):
            raise SystemExit(f"[{spec.name}] the {STREAM_NAMES[p]} state is not noise * scaled_mask + clean * (1 - scaled_mask) of the "
                             "recorded draw (the noiser did not draw the video tensor and then the audio tensor)")
    velocities = {p: [blk.seeded_normal(torch, shapes[p], seed + (100 if p == "v" else 200) + i) for i in range(steps)] for p in STREAMS}
    stepper = P.stepper(spec.rule)
    finals, records = P.run_joint_loop(sigmas, states["v"], states["a"], stepper,
                                       lambda v_latent, a_latent, sigma, i: (velocities["v"][i], velocities["a"][i]),
                                       seed + 10000 if ancestral else None)
    if len(records) != steps:
        raise SystemExit(f"[{spec.name}] the loop made {len(records)} calls for {steps} steps")
    noises = P.replay_joint_noise(shapes, torch.float32, seed + 10000, steps) if ancestral else None
    check_joint_against_loop(P, spec.name, sigmas, stepper, noises, records, finals, masks, positions,
                             {p: states[p].clean_latent for p in STREAMS})

    out = {f"{spec.name}.sigmas": sigmas.clone()}
    for p in STREAMS:
        out[f"{spec.name}.{p}.clean"] = rows(states[p].clean_latent)
        out[f"{spec.name}.{p}.latent_init"] = rows(records[0][p][0])
        out[f"{spec.name}.{p}.noise_init"] = rows(noise_init[p])
        if given[p] is not None:
            out[f"{spec.name}.{p}.mask"] = masks[p].reshape(tokens[p]).contiguous().clone()
    for i in range(steps):
        for p in STREAMS:
            latent_in, velocity, denoised = records[i][p]
            out[f"{spec.name}.s{i}.{p}.velocity"] = rows(velocity)
            if ancestral:
                out[f"{spec.name}.s{i}.{p}.noise"] = rows(noises[i][p])
            out[f"{spec.name}.s{i}.{p}.denoised"] = rows(denoised)
            out[f"{spec.name}.s{i}.{p}.next"] = rows(records[i + 1][p][0] if i + 1 < steps else finals[p].latent)
    return out


# ------------------------------------------------------------------------------------------------- chain golden
def manual_joint_chain(P: JointPieces, velocity_for, sigmas, latent_inits, masks, positions, noises, dtype):
    """The same pass written out with the engine's own pieces for both streams, each latent state held in `dtype` as the engine holds
    it. Used for the bfloat16 chain, whose noise must be the float32 draws rounded, which the loop's own generator cannot be asked
    to give."""
    torch = P.torch
    states = {p: P.types.LatentState(latent=latent_inits[p].clone().to(dtype), denoise_mask=masks[p], positions=positions[p],
                                     clean_latent=torch.zeros_like(latent_inits[p]).to(dtype)) for p in STREAMS}
    stepper = P.stepper("ancestral")
    records = []
    for i in range(len(sigmas) - 1):
        v_velocity, a_velocity = velocity_for(states["v"].latent, states["a"].latent, sigmas[i], i)
        velocities = {"v": v_velocity, "a": a_velocity}
        denoised = {p: P.denoised_of(states[p], velocities[p], sigmas[i]) for p in STREAMS}
        records.append({p: (states[p].latent.clone(), velocities[p].detach().clone(), denoised[p].detach().clone()) for p in STREAMS})
        latents = {p: P.manual_step(states[p], denoised[p], sigmas, i, stepper, noises[i][p].to(dtype)) for p in STREAMS}
        states = {p: dataclasses.replace(states[p], latent=latents[p]) for p in STREAMS}
    return states, records


def joint_velocity_function(engine, parts, checkpoint, cfg, model, dtype, layers, tables, cross_tables, fixed, label, tokens, sink=None):
    """The engine's joint transformer as the sampler's velocity. `fixed` holds what does not change between steps (the contexts and
    the positions). `sink`, when given, receives per step and stream the tensors that depend on the step's noise level and latent but
    not on the blocks: the projected input and the conditioning vectors."""
    torch = engine.torch

    def velocity_for(video_latent, audio_latent, sigma, step):
        sigma_tensor = sigma.reshape(1).to(torch.float32)
        inputs = dict(fixed)
        inputs.update({"v_latent": video_latent.to(torch.float32), "a_latent": audio_latent.to(torch.float32),
                       "v_sigma": sigma_tensor, "a_sigma": sigma_tensor})
        run = jg.forward(engine, parts, checkpoint, cfg, model, inputs, dtype, layers, tables, cross_tables, with_cache_path=False,
                         label=f"{label} step {step}")
        if sink is not None:
            sink[step] = {p: {"x0": xf.f32(run["x0"][p]).reshape(tokens[p], -1),
                              **{name: xf.f32(run["by_module"][p][name]).reshape(-1) for name in CHAIN_STAGES}} for p in STREAMS}
        heads = run["heads"]["reference"]
        return heads["v"]["velocity"], heads["a"]["velocity"]
    return velocity_for


# ------------------------------------------------------------------------------------------------------- main
def merge_summary(path: Path, section: str, value: dict, reference: dict) -> None:
    summary = {}
    if path.exists():
        summary = json.loads(path.read_text(encoding="utf-8"))
    summary["schema"] = SCHEMA
    summary["reference"] = reference
    summary[section] = value
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[joint chain golden] wrote {path} ({section})", flush=True)


def rule_name(spec: JointPassSpec) -> str:
    return "ancestral Euler" if spec.rule == "ancestral" else "Euler"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--what", choices=("math", "chain", "both"), default="both")
    parser.add_argument("--grid", type=int, nargs=3, default=(8, 2, 4), metavar=("F", "H", "W"),
                        help="latent grid of the video tokens, frames x height x width (default 8 2 4 = 64 tokens)")
    parser.add_argument("--audio-tokens", type=int, default=67,
                        help="audio latent frames (default 67: as long as eight video latent frames, 2.68 s at 25 per second)")
    parser.add_argument("--context", type=int, default=32, help="text context tokens of each stream (default 32)")
    parser.add_argument("--seed", type=int, default=20261028)
    parser.add_argument("--layers", type=int, default=0, help="blocks to run (default: all of the checkpoint's; fewer is a smoke run)")
    parser.add_argument("--steps", type=int, default=0, help="chain steps to run (default: all 8 of stage one; fewer is a smoke run)")
    parser.add_argument("--bf16", action="store_true", help="also run the engine's bfloat16 chain (each latent state rounded to bfloat16)")
    parser.add_argument("--ckpts", default=None, help="checkpoint root (default ZETHUS_CKPTS_DIR or <repo>/ckpts)")
    parser.add_argument("--out-dir", default=str(REPO / "Temp" / "golden"), help="where the chain golden file is written")
    parser.add_argument("--summary", default=str(SUMMARY_FILE))
    parser.add_argument("--threads", type=int, default=0, help="CPU threads (0: the interpreter's default)")
    options = parser.parse_args()

    started = time.time()
    blk.prepare_cpu_environment()
    engine = blk.Engine()
    torch = engine.torch
    if options.threads > 0:
        torch.set_num_threads(options.threads)
    P = JointPieces(engine)
    from safetensors.torch import save_file

    reference = {
        "what": ("The engine's own distilled sampling loop (euler_denoising_loop with its step rules, noiser, to_denoised and "
                 "post_process_latent) run on the CPU with both modalities, a video state and an audio state, one joint transformer "
                 "call per step. The chain golden file is regenerated by native/tools/ltx_joint_chain_golden.py and is not "
                 "committed; the math golden file is."),
        "engine_sources_sha256": {rel: blk.sha256_of(blk.ENGINE / rel) for rel in REFERENCE_SOURCES},
        "torch": torch.__version__,
        "schedules": {"DISTILLED_SIGMA_VALUES": list(P.constants.DISTILLED_SIGMA_VALUES)},
    }
    summary_path = Path(options.summary)

    # ----------------------------------------------------------------------------------------------- math golden
    if options.what in ("math", "both"):
        tensors = {}
        passes = {}
        for spec in JOINT_PASSES:
            t0 = time.time()
            out = run_math_pass(P, spec, options.seed)
            tensors.update(out)
            passes[spec.name] = {"what": spec.what, "schedule": spec.schedule, "rule": spec.rule,
                                 "steps": len(P.schedule(spec.schedule)) - 1, "noise_scale": "1.0",
                                 "video_mask": None if spec.video_mask is None else list(spec.video_mask),
                                 "audio_mask": None if spec.audio_mask is None else list(spec.audio_mask)}
            print(f"[math] {spec.name}: {passes[spec.name]['steps']} steps, {rule_name(spec)}, {time.time() - t0:.2f}s", flush=True)
        metadata = {"schema": SCHEMA, "seed": str(options.seed), "video_tokens": str(MATH_VIDEO_TOKENS),
                    "audio_tokens": str(MATH_AUDIO_TOKENS), "channels": str(MATH_CHANNELS),
                    "passes": ",".join(spec.name for spec in JOINT_PASSES)}
        MATH_FILE.parent.mkdir(parents=True, exist_ok=True)
        save_file({key: value.contiguous() for key, value in sorted(tensors.items())}, str(MATH_FILE), metadata=metadata)
        print(f"[math] wrote {MATH_FILE} ({MATH_FILE.stat().st_size / 1e3:.0f} kB)", flush=True)
        merge_summary(summary_path, "math", {
            "golden_file": {"path": MATH_FILE.relative_to(REPO).as_posix(), "bytes": MATH_FILE.stat().st_size, "sha256": blk.sha256_of(MATH_FILE)},
            "parameters": {"seed": options.seed, "video_tokens": MATH_VIDEO_TOKENS, "audio_tokens": MATH_AUDIO_TOKENS,
                           "channels": MATH_CHANNELS,
                           "velocity": "seeded random normal tensors (seed + 100 + step for the video stream, seed + 200 + step for the "
                                       "audio stream): the arithmetic of the two-state loop, not a model",
                           "noise": "initial states: the first two draws of a generator seeded `seed` (the video tensor, then the audio "
                                    "tensor); ancestral steps: draws of a generator seeded seed + 10000, the video tensor and then the "
                                    "audio tensor of every step; clean latents seeded seed + 8 (video) and seed + 9 (audio)",
                           "layout": "per pass: <pass>.sigmas, then per stream p (v, a) <pass>.p.clean, .latent_init, .noise_init, "
                                     "optionally .mask, then per step <pass>.s<i>.p.velocity, .noise (ancestral only), .denoised (after "
                                     "the blend), .next; each [tokens, channels]"},
            "passes": passes,
            "tensors": {key: xf.stats_of(value) for key, value in sorted(tensors.items())
                        if key.endswith((".sigmas", ".v.latent_init", ".a.latent_init", ".s0.v.next", ".s0.a.next"))},
        }, reference)

    # ---------------------------------------------------------------------------------------------- chain golden
    if options.what in ("chain", "both"):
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
        sigmas_all = P.schedule("DISTILLED_SIGMA_VALUES")
        steps = options.steps or (len(sigmas_all) - 1)
        if steps > len(sigmas_all) - 1:
            raise SystemExit(f"--steps {steps} is more than stage one's {len(sigmas_all) - 1}")
        full = layers == total_layers and steps == len(sigmas_all) - 1
        sigmas = sigmas_all[: steps + 1].clone()
        if steps < len(sigmas_all) - 1:
            sigmas[-1] = 0.0  # a smoke run ends at the clean sample
        name = f"ltx25_joint_chain_v{tokens['v']}_a{tokens['a']}_s{options.context}" + ("" if full else f"_L{layers}_N{steps}")
        print(f"[chain] checkpoint {checkpoint_path.name}; {layers} of {total_layers} blocks; {steps} steps; video {tokens['v']} tokens "
              f"({'x'.join(map(str, options.grid))}), audio {tokens['a']} tokens, {options.context} context tokens each; "
              f"threads {torch.get_num_threads()}", flush=True)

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
        fixed = {"v_context": v_context, "v_positions": v_positions, "a_context": a_context, "a_positions": a_positions}
        positions = {"v": v_positions, "a": a_positions}
        channels = {"v": cfg["in_channels"], "a": adims.in_channels}
        shapes = {p: (1, tokens[p], channels[p]) for p in STREAMS}
        masks = {p: torch.ones(1, tokens[p], 1, dtype=torch.float32) for p in STREAMS}

        # the initial states: pure noise at noise scale 1.0, through the engine's noiser (the video state first, then the audio state)
        state0 = P.noised_pair({p: P.state(torch.zeros(shapes[p]), masks[p], positions[p]) for p in STREAMS}, options.seed, 1.0)
        latent_init = {p: state0[p].latent.clone() for p in STREAMS}
        noises = P.replay_joint_noise(shapes, torch.float32, options.seed + 10000, steps)

        t0 = time.time()
        model32 = jg.build_joint_head(engine, parts, checkpoint, cfg, torch.float32)
        print(f"[chain] float32 head built in {time.time() - t0:.1f}s", flush=True)
        conditioning = {}
        velocity32 = joint_velocity_function(engine, parts, checkpoint, cfg, model32, torch.float32, layers, tables, cross_tables, fixed,
                                             "f32", tokens, sink=conditioning)
        t0 = time.time()
        stepper = P.stepper("ancestral")
        final32, records32 = P.run_joint_loop(sigmas, state0["v"], state0["a"], stepper, velocity32, options.seed + 10000)
        print(f"[chain] float32 chain: {steps} steps in {time.time() - t0:.1f}s", flush=True)
        check_joint_against_loop(P, "chain f32", sigmas, stepper, noises, records32, final32, masks, positions,
                                 {p: state0[p].clean_latent for p in STREAMS})

        tensors = {"sigmas": sigmas.clone(), "v_context": v_context.reshape(options.context, -1).contiguous(),
                   "a_context": a_context.reshape(options.context, -1).contiguous(),
                   "v_positions": v_positions.reshape(3, tokens["v"], 2).contiguous(),
                   "a_positions": a_positions.reshape(1, tokens["a"], 2).contiguous()}
        for p in STREAMS:
            tensors[f"{p}_latent_init"] = rows(latent_init[p])
        for i in range(steps):
            for p in STREAMS:
                tensors[f"step{i:02d}_{p}_latent"] = rows(records32[i][p][0])
                tensors[f"step{i:02d}_{p}_velocity"] = rows(records32[i][p][1])
                tensors[f"step{i:02d}_{p}_denoised"] = rows(records32[i][p][2])
                tensors[f"step{i:02d}_{p}_noise"] = rows(noises[i][p])
                tensors[f"step{i:02d}_{p}_next"] = rows(records32[i + 1][p][0] if i + 1 < steps else final32[p].latent)
                for stage, value in conditioning[i][p].items():
                    tensors[f"step{i:02d}_{p}_{stage}"] = value

        engine_bf16 = None
        if options.bf16:
            t0 = time.time()
            model16 = jg.build_joint_head(engine, parts, checkpoint, cfg, torch.bfloat16)
            velocity16 = joint_velocity_function(engine, parts, checkpoint, cfg, model16, torch.bfloat16, layers, tables, cross_tables, fixed,
                                                 "bf16", tokens)
            final16, records16 = manual_joint_chain(P, velocity16, sigmas, latent_init, masks, positions, noises, torch.bfloat16)
            print(f"[chain] bfloat16 chain: {steps} steps in {time.time() - t0:.1f}s", flush=True)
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
                print(f"[chain] engine bf16 vs f32, {STREAM_NAMES[p]} latent after each step (rel_l2): "
                      + ", ".join(f"{d['rel_l2']:.2e}" for d in engine_bf16[STREAM_NAMES[p]]["latent_after_step"]), flush=True)
            del model16

        out_path = Path(options.out_dir) / (name + ".safetensors")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        metadata = {"schema": SCHEMA, "layers": str(layers), "steps": str(steps), "video_tokens": str(tokens["v"]),
                    "audio_tokens": str(tokens["a"]), "context": str(options.context), "seed": str(options.seed),
                    "grid": "x".join(map(str, options.grid))}
        save_file({key: value.contiguous() for key, value in tensors.items()}, str(out_path), metadata=metadata)
        print(f"[chain] wrote {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)", flush=True)

        if not full and options.summary == str(SUMMARY_FILE):
            print("[chain] a smoke run (fewer layers or steps than the full pass) writes no summary (use --summary to ask for one)")
            return 0
        merge_summary(summary_path, "chain", {
            "golden_file": {"name": out_path.name, "bytes": out_path.stat().st_size, "sha256": blk.sha256_of(out_path)},
            "parameters": {"grid_frames_height_width": list(options.grid), "video_tokens": tokens["v"], "audio_tokens": tokens["a"],
                           "context_tokens": options.context, "seed": options.seed, "ancestral_noise_seed": options.seed + 10000,
                           "steps": steps, "layers": layers, "schedule": "DISTILLED_SIGMA_VALUES (stage one)",
                           "rule": "ancestral Euler (eta 1, s_noise 1)", "noise_scale": 1.0,
                           "mask": "ones in both streams (no conditioning)", "guidance": "none: one joint transformer call per step",
                           "sigma": "the same sigma goes to both streams at every step",
                           "velocity": "the engine's float32 joint transformer on the CPU (ltx_joint_golden.py), reference RoPE tables",
                           "rope": "the reference tables (precompute_freqs_cis), not the preprocessors' caches",
                           "inputs": ("latents: the engine's noiser on zero states, the video state first and then the audio state; "
                                      "contexts: seeded tensors at each stream's width (seed + 1 and seed + 3), positions as in the "
                                      "joint golden"),
                           "noise_order": "per step, the video tensor first and then the audio tensor, from one generator",
                           "layout": ("sigmas, v_context [S, 4096], a_context [S, 2048], v_positions [3, Tv, 2], a_positions [1, Ta, 2], "
                                      "v_latent_init [Tv, 128], a_latent_init [Ta, 128], per step and stream p (v, a) "
                                      "step<ii>_p_latent (entering), _velocity, _denoised (after the blend), _noise, _next, and the "
                                      "float32 forward's _x0 [T, width] and the conditioning vectors " + ", ".join(CHAIN_STAGES) +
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

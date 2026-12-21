#!/usr/bin/env python3
# Regenerating this golden needs the reference models under backend/engine, and those import the Python memory manager: the package
# left the tree on 2026-12-20 (handoff Section 2), so this generator runs only from a checkout that still carries it. The golden it
# wrote is committed, and the native tests hold to it.
"""Golden tensors for the LTX 2.5 Distilled sampler, recorded from the engine's own denoising loop.

The native core runs the distilled sampler: the sigma schedule, the conversion of the transformer's velocity into a denoised
estimate, and the update step that moves the latent from one noise level to the next. It has to be judged against the
engine, not against a re-derivation of it. This tool is the engine's side of that comparison.

What the engine does (read from backend/engine/models/ltx2: ltx_pipelines/distilled.py, ltx_pipelines/utils/helpers.py,
ltx_core/components/diffusion_steps.py, ltx_core/components/noisers.py, ltx_core/utils.py)
  * Stage one runs the eight steps of DISTILLED_SIGMA_VALUES = [1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725,
    0.421875, 0.0] from pure noise (noise scale 1.0, the state's clean latent zero). The LTX 2.5 route steps with the
    ancestral Euler rule (eta 1, s_noise 1) and a noise generator of its own seeded seed + 10000; every step draws one tensor
    from it, the last step's draw is not used (that step returns the denoised estimate).
  * Stage two refines the upsampled latent with the plain Euler rule: the state starts from the upsampled latent and is
    noised by the first sigma of the schedule, [0.85, 0.725, 0.4219, 0.0] for the 22B class (DISTILLED_8_STEPS_STAGE_2_SIGMA_VALUES).
  * Every step: the transformer's velocity becomes a denoised estimate, denoised = latent - velocity * (mask * sigma), in
    float32; post_process_latent then blends the estimate with the clean latent where the per-token denoise mask is below one;
    the ancestral rule is followed by the same blend. A state without conditioning has a mask of ones, which makes the blend
    the identity.
  * The distilled route does not use guidance: one transformer call per step.

What is the engine's and what is this script's
  * The loop (euler_denoising_loop), both step rules, the noiser, to_denoised and post_process_latent are the engine's own
    code, imported as they are. The recorded tensors are what they produced.
  * Two kinds of velocity feed the loop. The "math" golden uses seeded random tensors: it is about the arithmetic of the
    sampler only, is small and is committed (native/tests/data/ltx25_sampler_math.safetensors), so the sampler's tests run
    without the checkpoint. The "chain" golden uses the engine's own float32 transformer (the machinery of
    ltx_transformer_golden.py) on the CPU: eight forwards, each with the 48 blocks streamed from the checkpoint; the
    engine's bfloat16 chain, with the latent state rounded to bfloat16 after every step as the engine's does, is recorded next to it
    when asked (--bf16).
  * The noise is drawn on the CPU by torch's CPU generator. The engine draws on its device (a different stream); the native
    sampler takes the noise as an input and is judged on what it does with it. The noise tensors are recorded.
  * The audio stream is not run. In a joint audio/video run the ancestral noise generator is shared and draws the video
    tensor and then the audio tensor at every step, so the video draw of step i is then the 2i-th draw, not the i-th.
  * No device is visible to this process (the HIP and CUDA runtimes are told so before torch is imported).

Outputs
  --what     math, chain or both (default both)
  --out-dir  where the chain golden file goes (safetensors, float32 tensors), by default Temp/golden/ (not committed)
  --summary  a JSON record that is committed, default native/tests/data/ltx25_sampler_golden.json: hashes of the golden files,
             tensor statistics, run parameters, digests of the engine sources, the engine's bfloat16-against-float32
             deviation per step. A run of one part updates that part and keeps the other.

Run this tool with the reference engine's interpreter (it needs torch and the engine's own imports), for example:

    <reference python> native/tools/ltx_sampler_golden.py [--what math|chain|both] [--bf16] [--grid 2 4 8] [--context 32]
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
import ltx_block_golden as blk  # noqa: E402  (the engine bring-up, checkpoint reader and block builder this tool shares)
import ltx_transformer_golden as xf  # noqa: E402  (the engine's video forward on the CPU)

SCHEMA = "zethus.native.ltx_sampler_golden/1"
REPO = blk.REPO
DATA_DIR = REPO / "native" / "tests" / "data"
MATH_FILE = DATA_DIR / "ltx25_sampler_math.safetensors"
SUMMARY_FILE = DATA_DIR / "ltx25_sampler_golden.json"

REFERENCE_SOURCES = (
    "models/ltx2/ltx_core/components/diffusion_steps.py",
    "models/ltx2/ltx_core/components/noisers.py",
    "models/ltx2/ltx_core/utils.py",
    "models/ltx2/ltx_core/types.py",
    "models/ltx2/ltx_pipelines/utils/constants.py",
    "models/ltx2/ltx_pipelines/utils/helpers.py",
    "models/ltx2/ltx_pipelines/distilled.py",
)

MATH_TOKENS = 8
MATH_CHANNELS = 128


# ------------------------------------------------------------------------------------------------- engine parts
class Pieces:
    """The engine's sampler modules, imported once, on top of the block tool's bring-up."""

    def __init__(self, engine: blk.Engine) -> None:
        self.torch = engine.torch
        from models.ltx2.ltx_core.components import diffusion_steps, noisers
        from models.ltx2.ltx_core import types as core_types
        from models.ltx2.ltx_core import utils as core_utils
        from models.ltx2.ltx_pipelines.utils import constants, helpers

        self.steps = diffusion_steps
        self.noisers = noisers
        self.types = core_types
        self.utils = core_utils
        self.constants = constants
        self.helpers = helpers

    def schedule(self, attribute: str):
        """The schedule the way the pipeline forms it: torch.Tensor(list), float32."""
        return self.torch.Tensor(getattr(self.constants, attribute)).to(self.torch.float32)

    def stepper(self, rule: str):
        return self.steps.EulerAncestralDiffusionStep() if rule == "ancestral" else self.steps.EulerDiffusionStep()

    def state(self, latent, mask, positions):
        """A LatentState the way create_initial_state forms it: the latent and its clean copy are the same tensor values."""
        return self.types.LatentState(latent=latent.clone(), denoise_mask=mask, positions=positions, clean_latent=latent.clone())

    def noised(self, state, generator, noise_scale):
        return self.noisers.GaussianNoiser(generator)(state, noise_scale)

    def x0_of(self, state, velocity, sigma):
        """What the engine's X0 model returns: the velocity converted with per-token timesteps (the mask times sigma). The
        blend with the clean latent is not part of it; the loop applies that once, afterwards."""
        timesteps = state.denoise_mask * sigma
        return self.utils.to_denoised(state.latent, velocity, timesteps)

    def blend(self, state, denoised):
        return self.helpers.post_process_latent(denoised, state.denoise_mask, state.clean_latent)

    def denoised_of(self, state, velocity, sigma):
        """The X0 model's conversion followed by the loop's blend with the clean latent: the estimate the step rule gets."""
        return self.blend(state, self.x0_of(state, velocity, sigma))

    def manual_step(self, state, denoised, sigmas, index, stepper, noise):
        """What one iteration of euler_denoising_loop does after the transformer, written out with the engine's own pieces.
        With an ancestral generator the step takes the draw and is followed by the blend; without one it is the bare step."""
        if noise is None:
            return stepper.step(state.latent, denoised, sigmas, index)
        latent = stepper.step(state.latent, denoised, sigmas, index, noise=noise)
        return self.helpers.post_process_latent(latent, state.denoise_mask, state.clean_latent)

    def run_loop(self, sigmas, state, stepper, velocity_for, ancestral_seed):
        """The engine's own euler_denoising_loop, video only. `velocity_for(latent, sigma_tensor)` stands in for the
        transformer. Returns the final state and, per step, (latent entering, velocity, denoised after the blend)."""
        torch = self.torch
        records = []

        def denoise_fn(video_state, audio_state, schedule, step_index):
            velocity = velocity_for(video_state.latent, schedule[step_index], step_index)
            x0 = self.x0_of(video_state, velocity, schedule[step_index])  # the loop blends it itself, once
            records.append((video_state.latent.clone(), velocity.detach().clone(), self.blend(video_state, x0).detach().clone()))
            return x0, None

        generator = torch.Generator().manual_seed(ancestral_seed) if ancestral_seed is not None else None
        final, _ = self.helpers.euler_denoising_loop(
            sigmas=sigmas, video_state=state, audio_state=None, stepper=stepper, denoise_fn=denoise_fn,
            transformer=types.SimpleNamespace(), ancestral_noise_generator=generator)
        return final, records

    def replay_noise(self, shape, dtype, seed, count):
        """The tensors the loop's ancestral generator drew, one per step, drawn again in the same order."""
        torch = self.torch
        generator = torch.Generator().manual_seed(seed)
        return [torch.randn(shape, generator=generator, dtype=dtype) for _ in range(count)]


def rows(tensor):
    """[1, T, C] -> [T, C] float32."""
    import torch
    return tensor.detach().to(torch.float32).reshape(tensor.shape[-2], tensor.shape[-1]).contiguous().clone()


def check_against_loop(P: Pieces, label, sigmas, stepper, noises, records, final, mask, positions, clean):
    """The noise replay and the manual composition of one iteration must reproduce the loop's own states bit for bit; if
    they did not, the recorded noise would not be what the loop used. `noises` is None for the plain Euler rule."""
    torch = P.torch
    steps = len(sigmas) - 1
    for i in range(steps):
        latent_in, _velocity, denoised = records[i]
        entering = P.types.LatentState(latent=latent_in, denoise_mask=mask, positions=positions, clean_latent=clean)
        nxt = P.manual_step(entering, denoised, sigmas, i, stepper, None if noises is None else noises[i])
        expected = records[i + 1][0] if i + 1 < steps else final.latent
        if not torch.equal(nxt, expected):
            raise SystemExit(f"[{label}] step {i}: the manual composition of the engine's pieces differs from the loop's own state "
                             f"({blk.distance(nxt, expected)}); the recorded noise would not be the loop's")


# -------------------------------------------------------------------------------------------------- math golden
@dataclasses.dataclass(frozen=True)
class PassSpec:
    name: str
    schedule: str               # attribute of the engine's constants module
    rule: str                   # "ancestral" | "euler"
    from_clean: bool            # stage two: the state starts from an upsampled latent and is noised by the first sigma
    mask: tuple | None          # per-token denoise mask (conditioned tokens below one), or None for all ones
    what: str


PASSES = (
    PassSpec("stage1", "DISTILLED_SIGMA_VALUES", "ancestral", False, None,
             "stage one of the LTX 2.5 route: 8 steps from pure noise, ancestral Euler"),
    PassSpec("stage1_euler", "DISTILLED_SIGMA_VALUES", "euler", False, None,
             "the same schedule with the plain Euler rule (the engine's choice when the route is not LTX 2.5)"),
    PassSpec("stage1_conditioned", "DISTILLED_SIGMA_VALUES", "ancestral", False, (0.0, 0.0, 0.4, 1.0, 1.0, 1.0, 1.0, 1.0),
             "stage one with conditioned tokens: two held at their clean latent, one at strength 0.6 (mask 0.4)"),
    PassSpec("stage2", "DISTILLED_8_STEPS_STAGE_2_SIGMA_VALUES", "euler", True, None,
             "stage two for the 22B class: 3 steps, plain Euler, from an upsampled latent noised by 0.85"),
    PassSpec("stage2_compact", "STAGE_2_DISTILLED_SIGMA_VALUES", "euler", True, None,
             "the compact stage-two schedule [0.909375, 0.725, 0.421875, 0.0], plain Euler"),
)


def run_math_pass(P: Pieces, spec: PassSpec, seed: int, tokens: int, channels: int) -> dict:
    torch = P.torch
    sigmas = P.schedule(spec.schedule)
    steps = len(sigmas) - 1
    ancestral = spec.rule == "ancestral"
    shape = (1, tokens, channels)
    mask = torch.ones(1, tokens, 1, dtype=torch.float32) if spec.mask is None else torch.tensor(spec.mask, dtype=torch.float32).view(1, tokens, 1)
    positions = torch.zeros(1, 3, tokens, 2)
    if spec.from_clean:
        clean = blk.seeded_normal(torch, shape, seed + 7)
    else:
        clean = torch.zeros(shape)
        if spec.mask is not None:
            conditioning = blk.seeded_normal(torch, shape, seed + 8)
            clean = torch.where(mask < 1.0, conditioning, clean)
    state = P.state(clean, mask, positions)
    noise_scale = sigmas[0] if spec.from_clean else 1.0  # a tensor for stage two, the default 1.0 for stage one: as the pipeline passes them
    state = P.noised(state, torch.Generator().manual_seed(seed), noise_scale)
    # the noiser's formula written out on the recorded noise must give the state the engine's noiser made
    noise_init = _initial_noise(torch, shape, seed)
    scaled = mask * noise_scale
    if not torch.equal(state.latent, noise_init * scaled + state.clean_latent * (1 - scaled)):
        raise SystemExit(f"[{spec.name}] the noiser's state is not noise * scaled_mask + clean * (1 - scaled_mask) of the recorded draw")
    velocities = [blk.seeded_normal(torch, shape, seed + 100 + i) for i in range(steps)]
    stepper = P.stepper(spec.rule)
    final, records = P.run_loop(sigmas, state, stepper, lambda latent, sigma, i: velocities[i], seed + 10000 if ancestral else None)
    if len(records) != steps:
        raise SystemExit(f"[{spec.name}] the loop made {len(records)} calls for {steps} steps")
    noises = P.replay_noise(shape, torch.float32, seed + 10000, steps) if ancestral else None
    check_against_loop(P, spec.name, sigmas, stepper, noises, records, final, mask, positions, state.clean_latent)

    out = {f"{spec.name}.sigmas": sigmas.clone(), f"{spec.name}.clean": rows(state.clean_latent),
           f"{spec.name}.latent_init": rows(records[0][0]), f"{spec.name}.noise_init": rows(noise_init)}
    if spec.mask is not None:
        out[f"{spec.name}.mask"] = mask.reshape(tokens).contiguous().clone()
    for i in range(steps):
        latent_in, velocity, denoised = records[i]
        out[f"{spec.name}.s{i}.velocity"] = rows(velocity)
        if ancestral:
            out[f"{spec.name}.s{i}.noise"] = rows(noises[i])
        out[f"{spec.name}.s{i}.denoised"] = rows(denoised)
        out[f"{spec.name}.s{i}.next"] = rows(records[i + 1][0] if i + 1 < steps else final.latent)
    return out


def _initial_noise(torch, shape, seed):
    """The tensor the noiser draws for the initial state: the first draw of a generator seeded `seed`."""
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float32)


# ------------------------------------------------------------------------------------------------- chain golden
def manual_chain(P: Pieces, velocity_for, sigmas, latent_init, mask, positions, noises, dtype):
    """The same pass written out with the engine's own pieces, the latent state held in `dtype` as the engine holds it. Used for
    the bfloat16 chain, whose noise must be the float32 draws rounded, which the loop's own generator cannot be asked to give."""
    torch = P.torch
    clean = torch.zeros_like(latent_init).to(dtype)
    state = P.types.LatentState(latent=latent_init.clone().to(dtype), denoise_mask=mask, positions=positions, clean_latent=clean)
    stepper = P.stepper("ancestral")
    records = []
    for i in range(len(sigmas) - 1):
        velocity = velocity_for(state.latent, sigmas[i], i)
        denoised = P.denoised_of(state, velocity, sigmas[i])
        records.append((state.latent.clone(), velocity.detach().clone(), denoised.detach().clone()))
        latent = P.manual_step(state, denoised, sigmas, i, stepper, noises[i].to(dtype))
        state = dataclasses.replace(state, latent=latent)
    return state, records


CONDITIONING_STAGES = ("t_proj", "t_h1", "t_emb", "mod", "p_h1", "p_emb", "prompt_mod")


def velocity_function(engine, parts, checkpoint, cfg, model, dtype, layers, tables, positions, context, label, sink=None):
    """The engine's transformer as the sampler's velocity. `sink`, when given, receives per step the tensors that depend on
    the step's noise level and latent but not on the blocks: the input projection and the conditioning vectors."""
    torch = engine.torch

    def velocity_for(latent, sigma, step):
        inputs = {"latent": latent.to(torch.float32), "context": context, "positions": positions,
                  "sigma": sigma.reshape(1).to(torch.float32)}
        run = xf.forward(engine, parts, checkpoint, cfg, model, inputs, dtype, layers, tables, with_cache_path=False,
                         label=f"{label} step {step}")
        if sink is not None:
            sink[step] = {"x0": xf.f32(run["x0"]).reshape(latent.shape[-2], -1),
                          **{name: xf.f32(run["by_module"][name]).reshape(-1) for name in CONDITIONING_STAGES}}
        return run["heads"]["reference"]["velocity"]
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
    print(f"[sampler golden] wrote {path} ({section})", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--what", choices=("math", "chain", "both"), default="both")
    parser.add_argument("--grid", type=int, nargs=3, default=(2, 4, 8), metavar=("F", "H", "W"),
                        help="latent grid of the chain golden, frames x height x width (default 2 4 8 = 64 tokens)")
    parser.add_argument("--context", type=int, default=32, help="text context tokens of the chain golden (default 32)")
    parser.add_argument("--seed", type=int, default=20261028)
    parser.add_argument("--layers", type=int, default=0, help="blocks to run (default: all of the checkpoint's; fewer is a smoke run)")
    parser.add_argument("--steps", type=int, default=0, help="chain steps to run (default: all 8 of stage one; fewer is a smoke run)")
    parser.add_argument("--bf16", action="store_true", help="also run the engine's bfloat16 chain (the latent state rounded to bfloat16)")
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
    P = Pieces(engine)
    from safetensors.torch import save_file

    reference = {
        "what": ("The engine's own distilled sampling loop (euler_denoising_loop with its step rules, noiser, to_denoised and "
                 "post_process_latent) run on the CPU, video only. The chain golden file is regenerated by "
                 "native/tools/ltx_sampler_golden.py and is not committed; the math golden file is."),
        "engine_sources_sha256": {rel: blk.sha256_of(blk.ENGINE / rel) for rel in REFERENCE_SOURCES},
        "torch": torch.__version__,
        "schedules": {
            "DISTILLED_SIGMA_VALUES": list(P.constants.DISTILLED_SIGMA_VALUES),
            "DISTILLED_8_STEPS_STAGE_2_SIGMA_VALUES": list(P.constants.DISTILLED_8_STEPS_STAGE_2_SIGMA_VALUES),
            "STAGE_2_DISTILLED_SIGMA_VALUES": list(P.constants.STAGE_2_DISTILLED_SIGMA_VALUES),
        },
    }
    summary_path = Path(options.summary)

    # ----------------------------------------------------------------------------------------------- math golden
    if options.what in ("math", "both"):
        tensors = {}
        passes = {}
        for spec in PASSES:
            t0 = time.time()
            out = run_math_pass(P, spec, options.seed, MATH_TOKENS, MATH_CHANNELS)
            tensors.update(out)
            passes[spec.name] = {"what": spec.what, "schedule": spec.schedule, "rule": spec.rule,
                                 "steps": len(P.schedule(spec.schedule)) - 1,
                                 "noise_scale": ("the first sigma of the schedule (a float32 tensor)" if spec.from_clean else "1.0"),
                                 "mask": None if spec.mask is None else list(spec.mask)}
            print(f"[math] {spec.name}: {passes[spec.name]['steps']} steps, {rule_name(spec)}, {time.time() - t0:.2f}s", flush=True)
        metadata = {"schema": SCHEMA, "seed": str(options.seed), "tokens": str(MATH_TOKENS), "channels": str(MATH_CHANNELS),
                    "passes": ",".join(spec.name for spec in PASSES)}
        MATH_FILE.parent.mkdir(parents=True, exist_ok=True)
        save_file({key: value.contiguous() for key, value in sorted(tensors.items())}, str(MATH_FILE), metadata=metadata)
        print(f"[math] wrote {MATH_FILE} ({MATH_FILE.stat().st_size / 1e3:.0f} kB)", flush=True)
        merge_summary(summary_path, "math", {
            "golden_file": {"path": MATH_FILE.relative_to(REPO).as_posix(), "bytes": MATH_FILE.stat().st_size, "sha256": blk.sha256_of(MATH_FILE)},
            "parameters": {"seed": options.seed, "tokens": MATH_TOKENS, "channels": MATH_CHANNELS,
                           "velocity": "seeded random normal tensors (seed + 100 + step): the arithmetic of the sampler, not a model",
                           "noise": "initial state: the first draw of a generator seeded `seed`; ancestral steps: draws of a generator "
                                    "seeded seed + 10000, one per step; clean latents seeded seed + 7 (stage two) and seed + 8 (conditioning)",
                           "layout": "per pass: <pass>.sigmas, .clean, .latent_init, .noise_init, optionally .mask, then per step "
                                     "<pass>.s<i>.velocity, .noise (ancestral only), .denoised (after the blend), .next; each [tokens, channels]"},
            "passes": passes,
            "tensors": {key: xf.stats_of(value) for key, value in sorted(tensors.items()) if key.endswith((".sigmas", ".latent_init", ".s0.next"))},
        }, reference)

    # ---------------------------------------------------------------------------------------------- chain golden
    if options.what in ("chain", "both"):
        parts = xf.Parts(engine)
        checkpoint_path = blk.find_checkpoint(options.ckpts)
        checkpoint = blk.Checkpoint(checkpoint_path, torch)
        cfg = checkpoint.transformer_config()
        heads, head_dim = cfg["num_attention_heads"], cfg["attention_head_dim"]
        dim = heads * head_dim
        total_layers = cfg["num_layers"]
        layers = options.layers or total_layers
        if layers > total_layers:
            raise SystemExit(f"--layers {layers} is more than the checkpoint's {total_layers} blocks")
        tokens = options.grid[0] * options.grid[1] * options.grid[2]
        sigmas_all = P.schedule("DISTILLED_SIGMA_VALUES")
        steps = options.steps or (len(sigmas_all) - 1)
        if steps > len(sigmas_all) - 1:
            raise SystemExit(f"--steps {steps} is more than stage one's {len(sigmas_all) - 1}")
        full = layers == total_layers and steps == len(sigmas_all) - 1
        sigmas = sigmas_all[: steps + 1].clone()
        if steps < len(sigmas_all) - 1:
            sigmas[-1] = 0.0  # a smoke run ends at the clean sample
        name = f"ltx25_sampler_t{tokens}_s{options.context}" + ("" if full else f"_L{layers}_N{steps}")
        print(f"[chain] checkpoint {checkpoint_path.name}; {layers} of {total_layers} blocks; {steps} steps; {tokens} tokens "
              f"({'x'.join(map(str, options.grid))}), {options.context} context tokens; threads {torch.get_num_threads()}", flush=True)

        rope_type = engine.rope.LTXRopeType(cfg["rope_type"])
        positions = blk.make_positions(torch, options.grid)
        grid_generator = (engine.rope.generate_freq_grid_np if cfg.get("frequencies_precision") == "float64"
                          else engine.rope.generate_freq_grid_pytorch)
        cos, sin = engine.rope.precompute_freqs_cis(
            positions, dim=dim, out_dtype=torch.float32, theta=cfg["positional_embedding_theta"],
            max_pos=list(cfg["positional_embedding_max_pos"]), use_middle_indices_grid=cfg["use_middle_indices_grid"],
            num_attention_heads=heads, rope_type=rope_type, freq_grid_generator=grid_generator)
        tables = (cos, sin)
        context = blk.seeded_normal(torch, (1, options.context, cfg["cross_attention_dim"]), options.seed + 1)
        channels = cfg["in_channels"]
        shape = (1, tokens, channels)
        mask = torch.ones(1, tokens, 1, dtype=torch.float32)

        # the initial state: pure noise at noise scale 1.0, through the engine's noiser
        state0 = P.noised(P.state(torch.zeros(shape), mask, positions), torch.Generator().manual_seed(options.seed), 1.0)
        latent_init = state0.latent.clone()
        noises = P.replay_noise(shape, torch.float32, options.seed + 10000, steps)

        t0 = time.time()
        model32 = xf.build_head(engine, parts, checkpoint, cfg, torch.float32)
        print(f"[chain] float32 head built in {time.time() - t0:.1f}s", flush=True)
        conditioning = {}
        velocity32 = velocity_function(engine, parts, checkpoint, cfg, model32, torch.float32, layers, tables, positions, context, "f32",
                                       sink=conditioning)
        t0 = time.time()
        stepper = P.stepper("ancestral")
        final32, records32 = P.run_loop(sigmas, state0, stepper, velocity32, options.seed + 10000)
        print(f"[chain] float32 chain: {steps} steps in {time.time() - t0:.1f}s", flush=True)
        check_against_loop(P, "chain f32", sigmas, stepper, noises, records32, final32, mask, positions, state0.clean_latent)

        tensors = {"sigmas": sigmas.clone(), "context": context.reshape(options.context, -1).contiguous(),
                   "positions": positions.reshape(3, tokens, 2).contiguous(), "latent_init": rows(latent_init)}
        for i in range(steps):
            tensors[f"step{i:02d}_latent"] = rows(records32[i][0])
            tensors[f"step{i:02d}_velocity"] = rows(records32[i][1])
            tensors[f"step{i:02d}_denoised"] = rows(records32[i][2])
            tensors[f"step{i:02d}_noise"] = rows(noises[i])
            tensors[f"step{i:02d}_next"] = rows(records32[i + 1][0] if i + 1 < steps else final32.latent)
            for stage, value in conditioning[i].items():
                tensors[f"step{i:02d}_{stage}"] = value

        engine_bf16 = None
        if options.bf16:
            t0 = time.time()
            model16 = xf.build_head(engine, parts, checkpoint, cfg, torch.bfloat16)
            velocity16 = velocity_function(engine, parts, checkpoint, cfg, model16, torch.bfloat16, layers, tables, positions, context, "bf16")
            final16, records16 = manual_chain(P, velocity16, sigmas, latent_init, mask, positions, noises, torch.bfloat16)
            print(f"[chain] bfloat16 chain: {steps} steps in {time.time() - t0:.1f}s", flush=True)
            engine_bf16 = {"latent_after_step": [], "velocity": [], "denoised": []}
            for i in range(steps):
                nxt16 = records16[i + 1][0] if i + 1 < steps else final16.latent
                nxt32 = records32[i + 1][0] if i + 1 < steps else final32.latent
                engine_bf16["latent_after_step"].append(blk.distance(nxt16.to(torch.float32), nxt32))
                engine_bf16["velocity"].append(blk.distance(records16[i][1].to(torch.float32), records32[i][1]))
                engine_bf16["denoised"].append(blk.distance(records16[i][2].to(torch.float32), records32[i][2]))
                tensors[f"bf16_step{i:02d}_latent"] = rows(records16[i][0])
                tensors[f"bf16_step{i:02d}_velocity"] = rows(records16[i][1])
                tensors[f"bf16_step{i:02d}_next"] = rows(nxt16)
            print("[chain] engine bf16 vs f32, latent after each step (rel_l2): "
                  + ", ".join(f"{d['rel_l2']:.2e}" for d in engine_bf16["latent_after_step"]), flush=True)
            del model16

        out_path = Path(options.out_dir) / (name + ".safetensors")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        metadata = {"schema": SCHEMA, "layers": str(layers), "steps": str(steps), "tokens": str(tokens), "context": str(options.context),
                    "seed": str(options.seed), "grid": "x".join(map(str, options.grid))}
        save_file({key: value.contiguous() for key, value in tensors.items()}, str(out_path), metadata=metadata)
        print(f"[chain] wrote {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)", flush=True)

        if not full and options.summary == str(SUMMARY_FILE):
            print("[chain] a smoke run (fewer layers or steps than the full pass) writes no summary (use --summary to ask for one)")
            return 0
        merge_summary(summary_path, "chain", {
            "golden_file": {"name": out_path.name, "bytes": out_path.stat().st_size, "sha256": blk.sha256_of(out_path)},
            "parameters": {"grid_frames_height_width": list(options.grid), "tokens": tokens, "context_tokens": options.context,
                           "seed": options.seed, "ancestral_noise_seed": options.seed + 10000, "steps": steps, "layers": layers,
                           "schedule": "DISTILLED_SIGMA_VALUES (stage one)", "rule": "ancestral Euler (eta 1, s_noise 1)",
                           "noise_scale": 1.0, "mask": "ones (no conditioning)", "guidance": "none: one transformer call per step",
                           "velocity": "the engine's float32 video transformer on the CPU (ltx_transformer_golden.py), reference RoPE tables",
                           "rope": "the reference tables (precompute_freqs_cis), not the preprocessor's cache",
                           "inputs": "latent: the engine's noiser on a zero state; context and positions as in the transformer golden",
                           "layout": "sigmas, context [S, 4096], positions [3, T, 2], latent_init [T, 128], per step "
                                     "step<ii>_latent (entering), _velocity, _denoised (after the blend), _noise, _next, and the "
                                     "float32 forward's _x0 [T, 4096], _t_proj, _t_h1, _t_emb, _mod, _p_h1, _p_emb, _prompt_mod "
                                     "(1-D); bf16_step<ii>_latent, _velocity, _next with --bf16"},
            "engine_manual_composition_matches_loop": True,
            "engine_bf16_vs_f32": engine_bf16,
            "tensors": {key: xf.stats_of(value) for key, value in tensors.items() if not key.startswith(("step", "bf16_step")) or key.endswith(("_velocity", "_next"))},
            "seconds_last_run": round(time.time() - started, 1),
        }, reference)
    return 0


def rule_name(spec: PassSpec) -> str:
    return "ancestral Euler" if spec.rule == "ancestral" else "Euler"


if __name__ == "__main__":
    sys.exit(main())

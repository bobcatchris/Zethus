#!/usr/bin/env python3
"""Golden sampler numbers for the native MiniMax H3 pipeline, taken from the engine's own arithmetic.

The native pipeline (native/core/src/h3_pipeline.cpp) runs the Euler branch of the engine's denoising loop on the host, in float32, one
rounding per operation, in the order of the engine's tensor arithmetic (backend/engine/models/minimax_h3/pipeline.py, generate() and
run_denoising()). This tool runs those same lines in torch on the CPU and records what they produce:

  * the shifted flow schedules of the video and audio streams (torch.linspace, the shift formula, torch.unique_consecutive) for a set of
    step counts and shifts, including a shift so large that the schedule collapses and one that collapses the two streams differently,
  * the Euler update of a latent for a set of sigma pairs (the first step, a middle one, the last one that lands on 0): the inputs, the
    ratio and alpha the engine computes, the denoised estimate and the updated latent,
  * the keyframe rows of _prepare_condition_rows (patchify, mul by the keyframe timestep, add the patchified noise with alpha 1 - t),
  * the Veda tau of a step, from the engine's formula in python floats.

Run it with the reference engine's interpreter (it needs torch and the engine's own imports), for example:

    <reference python> native/tools/h3_sampler_golden.py

It writes native/tests/data/h3_sampler_golden.json (committed): the test that checks the port needs no checkpoint and no torch. No GPU is
touched. The tolerance of the update and the rows is a few float32 ulps (torch's vectorised add with alpha may fuse the multiply-add where
the host port rounds each operation), and the schedules are compared exactly.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import h3_block_golden as bg  # noqa: E402  (the engine loader and the CPU-only environment)

SCHEMA = "zethus.native.h3_sampler_golden/1"

SOL_ATTN_TAU_END = 0.8  # pipeline.py L44; read back from the engine below and compared

# (steps, video shift, audio shift)
SCHEDULES = [
    (1, 12.0, 3.0),
    (2, 12.0, 3.0),
    (3, 12.0, 3.0),
    (8, 12.0, 3.0),
    (20, 12.0, 3.0),
    (30, 12.0, 3.0),
    (50, 12.0, 3.0),
    (8, 5.0, 3.0),
    (8, 1.0, 3.0),
    (7, 12.0, 1.0),
    (8, 1e30, 1e30),  # every interior point rounds to 1.0 in both streams: the same number collapse
    (8, 1e30, 3.0),   # the video collapses and the audio does not: the engine refuses the job
]

# (sigma, sigma_next): the first step of the 20-step schedule, a middle step, the step before the end and the one that lands on 0
EULER_PAIRS = [(1.0, 0.9956331877729258), (0.8, 0.75), (0.5714285714285715, 0.38709677419354843), (0.38709677419354843, 0.0),
               (0.0005, 0.0002), (0.3, 0.3)]
EULER_SIZES = [1, 33, 129]

# the latent grid (height, width) of the keyframes
KEYFRAME_GRIDS = [(2, 2), (4, 6), (6, 4), (8, 10)]

TAU_CASES = [(1.0, 0, 8), (1.0, 3, 8), (1.0, 7, 8), (1.0, 0, 1), (1.0, 0, 2), (1.0, 1, 2), (0.5, 4, 20), (0.0, 5, 6), (0.8, 2, 3), (0.95, 19, 20)]


def f32(value) -> float:
    return float(value)  # a float32 tensor element is exactly a double; JSON keeps it exactly


def floats(tensor) -> list:
    return [float(v) for v in tensor.flatten().tolist()]


def schedule_case(torch, steps: int, shift: float, audio_shift: float) -> dict:
    # pipeline.py: base_sigmas = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float32) and, for the two streams,
    #   sigmas_video = unique_consecutive(float(shift) * base / (1.0 + (float(shift) - 1.0) * base))
    #   sigmas_audio = unique_consecutive(3.0 * base / (1.0 + 2.0 * base))
    # The audio constants are the engine's own 3.0 and 2.0; a case with another audio shift writes the same expression with its numbers.
    base = torch.linspace(1.0, 0.0, int(steps) + 1, dtype=torch.float32)
    video = torch.unique_consecutive(float(shift) * base / (1.0 + (float(shift) - 1.0) * base))
    audio = torch.unique_consecutive(float(audio_shift) * base / (1.0 + (float(audio_shift) - 1.0) * base))
    entry = {"steps": steps, "shift": shift, "audio_shift": audio_shift, "base": floats(base), "video": floats(video), "audio": floats(audio)}
    if video.shape != audio.shape:
        entry["refused"] = "The selected H3 flow shift collapses a different number of video and audio schedule points"
    return entry


def euler_case(torch, size: int, pair: tuple, seed: int) -> dict:
    sigma, sigma_next = pair
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(size, generator=generator, dtype=torch.float32)
    velocity = torch.randn(size, generator=generator, dtype=torch.float32)
    sigma_t = torch.tensor(sigma, dtype=torch.float32)
    sigma_next_t = torch.tensor(sigma_next, dtype=torch.float32)
    # pipeline.py, the euler branch: video_ratio = sigma_video_next / sigma_video; video_denoised = video_velocity.mul_(sigma_video).add_(video);
    # video.mul_(video_ratio).add_(video_denoised, alpha=1.0 - video_ratio)
    ratio = sigma_next_t / sigma_t
    work_x, work_velocity = x.clone(), velocity.clone()
    denoised = work_velocity.mul_(sigma_t).add_(work_x)
    alpha = 1.0 - ratio
    work_x.mul_(ratio).add_(denoised, alpha=alpha)
    return {
        "size": size, "sigma": f32(sigma_t), "sigma_next": f32(sigma_next_t), "ratio": f32(ratio), "alpha": f32(alpha),
        "x": floats(x), "velocity": floats(velocity), "denoised": floats(denoised), "x_next": floats(work_x),
    }


def keyframe_case(engine, height: int, width: int, seed: int) -> dict:
    torch, transformer = engine.torch, engine.transformer
    generator = torch.Generator().manual_seed(seed)
    latent = torch.randn((1, 24, 1, height, width), generator=generator, dtype=torch.float32)
    noise = torch.randn((1, 24, 1, height, width), generator=generator, dtype=torch.float32)
    patch = (1, 2, 2)
    # pipeline.py _prepare_condition_rows: rows = patchify_video(latent.float(), patch); noise = patchify_video(randn, patch);
    # timestep = VISUAL_COND_TIMESTEP; rows.mul(timestep).add_(noise, alpha=1.0 - timestep)
    rows = transformer.patchify_video(latent.float(), patch)
    noise_rows = transformer.patchify_video(noise, patch)
    timestep = transformer.VISUAL_COND_TIMESTEP
    mixed = rows.mul(timestep).add_(noise_rows, alpha=1.0 - timestep)
    return {
        "height": height, "width": width, "timestep": float(timestep), "rows_shape": list(mixed.shape),
        "latent": floats(latent), "noise": floats(noise), "rows": floats(mixed),
    }


def tau_case(tau_start: float, step: int, steps: int) -> dict:
    denominator = max(1, steps - 1)
    return {"tau_start": tau_start, "step": step, "steps": steps, "tau": tau_start + (SOL_ATTN_TAU_END - tau_start) * step / denominator}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(bg.REPO / "native" / "tests" / "data" / "h3_sampler_golden.json"))
    options = parser.parse_args()

    bg.prepare_cpu_environment()
    engine = bg.Engine()
    torch = engine.torch

    # the engine's own constant, read from its source: a change of it makes this golden stale on purpose
    source = (bg.ENGINE / "models" / "minimax_h3" / "pipeline.py").read_text(encoding="utf-8")
    marker = "SOL_ATTN_TAU_END = "
    start = source.index(marker) + len(marker)
    engine_tau_end = float(source[start:source.index("\n", start)].split("#")[0].strip())
    if engine_tau_end != SOL_ATTN_TAU_END:
        raise SystemExit(f"the engine's SOL_ATTN_TAU_END is {engine_tau_end}, this tool recorded {SOL_ATTN_TAU_END}")

    import numpy

    record = {
        "schema": SCHEMA,
        "what": ("The engine's own sampler arithmetic, run on the CPU in float32: the shifted flow schedules, the Euler update, the "
                 "keyframe rows and the Veda tau. native/tests/core/h3_pipeline_test.cpp judges the native port against it."),
        "environment": {"python": sys.version.split()[0], "numpy": numpy.__version__, "torch": torch.__version__},
        "engine_sources": bg.engine_digests(),
        "keyframe_timestep": float(engine.transformer.VISUAL_COND_TIMESTEP),
        "tau_end": engine_tau_end,
        "schedules": [schedule_case(torch, *case) for case in SCHEDULES],
        "euler": [euler_case(torch, size, pair, 1000 + index) for index, (size, pair) in enumerate(
            (size, pair) for size in EULER_SIZES for pair in EULER_PAIRS)],
        "keyframes": [keyframe_case(engine, height, width, 7 + index) for index, (height, width) in enumerate(KEYFRAME_GRIDS)],
        "tau": [tau_case(*case) for case in TAU_CASES],
    }
    for case in record["schedules"]:
        print(f"[sampler] schedule steps {case['steps']:3d} shift {case['shift']:g}/{case['audio_shift']:g}: "
              f"{len(case['video']) - 1} video steps, {len(case['audio']) - 1} audio steps" + ("  (refused)" if "refused" in case else ""))
    out = Path(options.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(record), encoding="utf-8")
    print(f"[sampler] wrote {out} ({out.stat().st_size} bytes)")
    return 0


def render(record: dict) -> str:
    """One key per line and one case per line: the number lists are long, and a line per number would make the file ten times larger."""
    def compact(value) -> str:
        return json.dumps(value, separators=(",", ":"))

    lines = ["{"]
    keys = list(record)
    for index, key in enumerate(keys):
        value = record[key]
        tail = "," if index + 1 < len(keys) else ""
        if isinstance(value, list) and value and isinstance(value[0], dict):
            lines.append(f" {json.dumps(key)}: [")
            lines.extend(f"  {compact(item)}{',' if n + 1 < len(value) else ''}" for n, item in enumerate(value))
            lines.append(f" ]{tail}")
        else:
            lines.append(f" {json.dumps(key)}: {compact(value)}{tail}")
    lines.append("}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())

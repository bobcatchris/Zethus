#!/usr/bin/env python3
# Regenerating this golden needs the reference models under backend/engine, and those import the Python memory manager: the package
# left the tree on 2026-12-20 (handoff Section 2), so this generator runs only from a checkout that still carries it. The golden it
# wrote is committed, and the native tests hold to it.
"""Golden PDD grids, sampling plans, schedules and fused heads for the native FastH3 port, taken from the engine's own code.

FastH3 Omni is a student distilled onto a fine time grid (32 intervals, scaled to [0, 0.999]); its final layer holds one output head per fine
interval and a sampler step uses the blend of the heads the step spans. The native core ports that arithmetic (native/core/src/h3_pdd.cpp and
the grid_max_t lines of h3_pipeline.cpp's make_schedule), and it is judged against the engine's own numbers, bit for bit where the engine's
arithmetic is float64 or elementwise float32 and to float32 rounding where it is a reduction. This tool runs, on the CPU,

  * models.minimax_h3.pdd.pdd_time_grid for a table of (shift, steps, max_t),
  * pdd_sampling_plans_for_sigmas over the sigma schedules the FastH3 pipeline builds (video shift 12 and audio shift 3 from float32
    linspace(1, 0, steps + 1), scaled by grid_max_t in float32) and over schedules with boundaries that fall inside a fine interval, and the
    refusals (a boundary that does not descend, an interval outside the grid),
  * the sigma schedules themselves and the initial-noise scaling (float32 multiplication by grid_max_t),
  * MiniMaxH3ParallelHead on a random head stack: the stacked heads become a base Linear and deltas the way the engine's loader makes them,
    a plan is set and the head is run, and the plan-weighted weight and bias the engine's einsum forms are recorded as well.

Run it with the reference engine's interpreter (it needs torch and the engine's own imports), for example:

    <reference python> native/tools/h3_pdd_golden.py

It writes native/tests/data/h3_pdd_golden.json (committed): the test needs no checkpoint and no torch. No GPU is touched.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import h3_block_golden as bg  # noqa: E402  (the engine loader and the CPU-only environment)

SCHEMA = "zethus.native.h3_pdd_golden/1"

# The engine files whose content defines "the reference" here; their digests are recorded so a stale golden is detectable.
REFERENCE_SOURCES = ("models/minimax_h3/pdd.py", "models/minimax_h3/pipeline.py")

# (shift, num_steps, max_t): the grids FastH3 uses (video 12 and audio 3 on 32 intervals at 0.999) and others that exercise the formula
GRIDS = [
    (12.0, 32, 0.999), (3.0, 32, 0.999), (12.0, 32, 1.0), (3.0, 32, 1.0), (1.0, 32, 1.0), (1.0, 4, 1.0), (2.5, 16, 0.75),
    (12.0, 8, 0.999), (5.0, 64, 0.9), (0.5, 32, 1.0),
]

# (steps, video shift, audio shift, grid_max_t): the sampler schedules (8 is FastH3's, the rest are for the unique_consecutive and the scaling)
SCHEDULES = [(8, 12.0, 3.0, 0.999), (4, 12.0, 3.0, 0.999), (8, 12.0, 3.0, 1.0), (16, 12.0, 3.0, 0.999), (2, 12.0, 3.0, 0.999)]

# hand-picked sigma lists on the grid scaled to max_t: boundaries on grid nodes and inside fine intervals
IRREGULAR = [
    ("inside_fine_intervals", 12.0, 32, 0.999, [0.999, 0.9, 0.6, 0.3, 0.05, 0.0]),
    ("two_boundaries_only", 12.0, 32, 0.999, [0.999, 0.0]),
    ("audio_shift_irregular", 3.0, 32, 0.999, [0.999, 0.8, 0.41, 0.2, 0.0]),
    ("unit_grid", 1.0, 4, 1.0, [1.0, 0.5, 0.0]),
]

# the refusals: the engine raises, and so must the port
ERRORS = [
    ("not_descending", 12.0, 32, 0.999, [0.5, 0.7, 0.0], "strictly descending"),
    ("repeated_boundary", 12.0, 32, 0.999, [0.999, 0.5, 0.5, 0.0], "strictly descending"),
    ("starts_before_the_grid", 12.0, 32, 0.999, [1.0, 0.5, 0.0], "outside its trained grid"),
    ("ends_after_the_grid", 12.0, 32, 0.999, [0.999, 0.5, -0.1], "outside its trained grid"),
]

HEAD = {"out": 6, "in": 16, "steps": 32, "seed": 7, "rows": 5}


def floats(values) -> list:
    return [float(v) for v in values]


def grid_entry(pdd, shift, num_steps, max_t) -> dict:
    grid = pdd.pdd_time_grid(shift, num_steps, max_t)
    return {"shift": shift, "num_steps": num_steps, "max_t": max_t, "times": floats(grid.tolist())}


def plan_entry(pdd, torch, name, shift, num_steps, max_t, sigmas) -> dict:
    sigmas32 = torch.tensor(sigmas, dtype=torch.float32)
    plans = pdd.pdd_sampling_plans_for_sigmas(sigmas32, shift, num_steps, max_t)
    return {"name": name, "shift": shift, "num_steps": num_steps, "max_t": max_t, "sigmas": floats(sigmas32.tolist()),
            "plans": [floats(row.tolist()) for row in plans]}


def error_entry(pdd, torch, name, shift, num_steps, max_t, sigmas, needle) -> dict:
    sigmas32 = torch.tensor(sigmas, dtype=torch.float32)
    try:
        pdd.pdd_sampling_plans_for_sigmas(sigmas32, shift, num_steps, max_t)
    except ValueError as error:
        message = str(error)
    else:
        raise SystemExit(f"{name}: the engine accepted sigmas the port must refuse")
    if needle not in message:
        raise SystemExit(f"{name}: the engine's message '{message}' does not carry '{needle}'")
    return {"name": name, "shift": shift, "num_steps": num_steps, "max_t": max_t, "sigmas": floats(sigmas32.tolist()), "engine_message": message}


def schedule_entry(pdd, torch, steps, shift, audio_shift, grid_max_t) -> dict:
    """The lines of MiniMaxH3Pipeline.generate that build the sampler's sigmas for a PDD student (pipeline.py around L1210)."""
    base = torch.linspace(1.0, 0.0, int(steps) + 1, dtype=torch.float32)
    video = torch.unique_consecutive(float(shift) * base / (1.0 + (float(shift) - 1.0) * base))
    audio = torch.unique_consecutive(float(audio_shift) * base / (1.0 + (float(audio_shift) - 1.0) * base))
    if grid_max_t != 1.0:
        video, audio = video * grid_max_t, audio * grid_max_t
    plans_video = pdd.pdd_sampling_plans_for_sigmas(video, shift, 32, grid_max_t)
    plans_audio = pdd.pdd_sampling_plans_for_sigmas(audio, audio_shift, 32, grid_max_t)
    return {"steps": steps, "shift": shift, "audio_shift": audio_shift, "grid_max_t": grid_max_t,
            "video": floats(video.tolist()), "audio": floats(audio.tolist()),
            "plans_video": [floats(r.tolist()) for r in plans_video], "plans_audio": [floats(r.tolist()) for r in plans_audio]}


def noise_entry(torch, grid_max_t) -> dict:
    generator = torch.Generator().manual_seed(11)
    noise = torch.randn(64, generator=generator, dtype=torch.float32)
    scaled = noise.clone().mul_(grid_max_t)
    return {"grid_max_t": grid_max_t, "noise": floats(noise.tolist()), "scaled": floats(scaled.tolist())}


def head_entry(pdd, torch) -> dict:
    """A random head stack through the engine's own conversion (a base Linear and the deltas against it) and forward."""
    out, inn, n, rows = HEAD["out"], HEAD["in"], HEAD["steps"], HEAD["rows"]
    generator = torch.Generator().manual_seed(HEAD["seed"])
    stacked_weight = torch.randn(n, out, inn, generator=generator, dtype=torch.float32)
    stacked_bias = torch.randn(n, out, generator=generator, dtype=torch.float32)
    hidden = torch.randn(rows, inn, generator=generator, dtype=torch.float32)

    base = pdd.MiniMaxH3ParallelHead(inn, out, n)
    with torch.no_grad():  # what the engine's loader does with the checkpoint's stacked heads
        base.linear.weight.copy_(stacked_weight[0])
        base.linear.bias.copy_(stacked_bias[0])
        base.heads.copy_(stacked_weight[1:].float() - stacked_weight[0].float())
        base.head_biases.copy_(stacked_bias[1:].float() - stacked_bias[0].float())

    sigmas = torch.linspace(1.0, 0.0, 9, dtype=torch.float32)
    sigmas = (12.0 * sigmas / (1.0 + 11.0 * sigmas)) * 0.999
    plans = pdd.pdd_sampling_plans_for_sigmas(sigmas, 12.0, n, 0.999)
    steps = []
    for step in (0, 3, 7):
        plan = plans[step:step + 1]
        base.set_plan(plan)
        with torch.no_grad():
            y = base(hidden)
            plan32 = plan.to(dtype=base.heads.dtype)[0, 1:]
            weight = torch.einsum("n,noi->oi", plan32, base.heads)
            bias = torch.einsum("n,no->o", plan32, base.head_biases)
        steps.append({"step": step, "plan": floats(plan[0].tolist()), "output": floats(y.reshape(-1).tolist()),
                      "fused_weight": floats(weight.reshape(-1).tolist()), "fused_bias": floats(bias.tolist())})
    return {"out": out, "in": inn, "num_steps": n, "rows": rows, "stacked_weight": floats(stacked_weight.reshape(-1).tolist()),
            "stacked_bias": floats(stacked_bias.reshape(-1).tolist()), "hidden": floats(hidden.reshape(-1).tolist()), "steps": steps}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(bg.REPO / "native" / "tests" / "data" / "h3_pdd_golden.json"))
    options = parser.parse_args()

    bg.prepare_cpu_environment()
    engine = bg.Engine()
    torch = engine.torch
    from models.minimax_h3 import pdd

    grids = [grid_entry(pdd, *g) for g in GRIDS]
    schedules = [schedule_entry(pdd, torch, *s) for s in SCHEDULES]
    plans = [plan_entry(pdd, torch, f"schedule_{s['steps']}_shift{s['shift']:g}_max{s['grid_max_t']:g}_video", s["shift"], 32, s["grid_max_t"], s["video"])
             for s in schedules]
    plans += [plan_entry(pdd, torch, f"schedule_{s['steps']}_shift{s['audio_shift']:g}_max{s['grid_max_t']:g}_audio", s["audio_shift"], 32, s["grid_max_t"],
                         s["audio"]) for s in schedules]
    plans += [plan_entry(pdd, torch, *irregular) for irregular in IRREGULAR]
    errors = [error_entry(pdd, torch, *e) for e in ERRORS]
    noise = [noise_entry(torch, 0.999), noise_entry(torch, 0.5)]
    head = head_entry(pdd, torch)

    for g in grids:
        print(f"[pdd] grid shift {g['shift']:5g} steps {g['num_steps']:3d} max_t {g['max_t']:5g}: {g['times'][0]:.9f} .. {g['times'][-1]:.9f}")
    for s in schedules:
        print(f"[pdd] schedule steps {s['steps']:2d} max_t {s['grid_max_t']:g}: video {s['video'][0]:.9g} .. {s['video'][-2]:.9g}, {len(s['video'])} points")
    print(f"[pdd] {len(plans)} plan sets, {len(errors)} refusals, a head of {head['num_steps']} x {head['out']} x {head['in']} at {len(head['steps'])} plans")

    import numpy

    record = {
        "schema": SCHEMA,
        "what": ("The engine's own models.minimax_h3.pdd (time grids, sampling plans, the parallel head) and the sigma lines of the FastH3 "
                 "pipeline, on the CPU. native/tests/models/h3_pdd_test.cpp judges the native port against it."),
        "environment": {"python": sys.version.split()[0], "numpy": numpy.__version__, "torch": torch.__version__},
        "engine_sources": {rel: bg.sha256_of(bg.ENGINE / rel) for rel in REFERENCE_SOURCES},
        "grids": grids,
        "plans": plans,
        "errors": errors,
        "schedules": schedules,
        "noise": noise,
        "head": head,
    }
    out = Path(options.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print(f"[pdd] wrote {out} ({out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

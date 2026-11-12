import argparse
import hashlib
import importlib.util
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "backend/engine/shared/utils/fm_solvers_unipc.py"


def velocity(x, sigma, low, negative):
    offsets = torch.arange(x.numel(), dtype=torch.float32).reshape(x.shape) * 0.007
    return x * (0.15 if low else 0.1) + sigma * 0.03 + offsets + (-0.07 if negative else 0.11)


def generate():
    torch.set_num_threads(1)
    spec = importlib.util.spec_from_file_location("wan_unipc_reference", SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cases = []
    for count, shift, high, low in [(16, 5.0, 3.5, 2.0), (3, 5.0, 1.0, 1.0), (1, 5.0, 3.5, 2.0), (8, 1.0, 2.5, 1.0)]:
        scheduler = module.FlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=1, use_dynamic_shifting=False)
        scheduler.set_timesteps(count, device="cpu", shift=shift)
        x = torch.tensor([0.2, -0.3, 0.7, 1.1, -0.8, 0.05, -0.11], dtype=torch.float32).reshape(1, 1, 7)
        initial = x.flatten().tolist()
        trace = []
        for i, timestep in enumerate(scheduler.timesteps):
            is_low = int(timestep) <= 900
            guidance = low if is_low else high
            positive = velocity(x, scheduler.sigmas[i], is_low, False)
            if guidance != 1.0:
                negative = velocity(x, scheduler.sigmas[i], is_low, True)
                positive = negative + guidance * (positive - negative)
            x = scheduler.step(positive, timestep, x, return_dict=False)[0]
            if not bool(torch.isfinite(x).all()):
                raise RuntimeError("non-finite vendored UniPC output")
            trace.append(x.flatten().tolist())
        cases.append((count, shift, high, low, initial, scheduler.sigmas.tolist(), scheduler.timesteps.tolist(), trace))
    return cases


def floats(values):
    return "{" + ", ".join(f"{value:.9e}f" for value in values) + "}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "native/tests/models/wan22_sampler_golden.hpp")
    args = parser.parse_args()
    lines = ["#pragma once", "#include <vector>", '#include "zethus/models/wan22_sampler.hpp"',
             "namespace wan22_sampler_golden {",
             "// Vendored CPU torch scheduler SHA256: " + hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
             "struct Case {", "  zethus::models::wan22::SamplerConfig config;", "  std::vector<float> initial, sigmas;",
             "  std::vector<std::int64_t> timesteps;", "  std::vector<std::vector<float>> trace;", "};",
             "inline const std::vector<Case> cases = {"]
    for count, shift, high, low, initial, sigmas, timesteps, trace in generate():
        lines.extend(["  {", f"    {{{count}, {shift}, 900, {high}f, {low}f}},", "    " + floats(initial) + ",",
                      "    " + floats(sigmas) + ",", "    {" + ", ".join(map(str, timesteps)) + "},", "    {"])
        lines.extend("      " + floats(row) + "," for row in trace)
        lines.extend(["    }", "  },"])
    lines.extend(["};", "}  // namespace wan22_sampler_golden", ""])
    args.output.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {args.output} from vendored CPU torch {torch.__version__}")


if __name__ == "__main__":
    main()

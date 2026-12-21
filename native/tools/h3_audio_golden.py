#!/usr/bin/env python3
# Regenerating this golden needs the reference models under backend/engine, and those import the Python memory manager: the package
# left the tree on 2026-12-20 (handoff Section 2), so this generator runs only from a checkout that still carries it. The golden it
# wrote is committed, and the native tests hold to it.
"""Golden file for the core's MiniMax H3 audio VAE decoder (native/core/include/zethus/core/h3_audio_vae.hpp).

The golden is what the ENGINE's own audio VAE (backend/engine/models/minimax_h3/audio_vae.py, MiniMaxH3AudioVAE.decode: dec_in_proj, the BigVGAN decoder
with its alias-free SnakeBeta activations and the weight-normed convolutions, the final clamp) makes of a seeded latent on the real checkpoint, in
float32 on the CPU (no device is touched). The core's decoder is judged against it by native/tests/models/cuda_h3_audio_test.cpp. Written to Temp/golden/
(never committed):

    h3_audio_<name>.safetensors    latent    F32 [1, 32, 2, T]   the denoiser's (normalized) audio latent, as the pipeline hands it to decode()
                                   waveform  F32 [2, T * 800]    the engine's decode: two mono channels at 32 kHz, clamped to [-1, 1]

Run it with the reference engine's interpreter (it needs torch and the engine's imports):

    venv-cuda/bin/python native/tools/h3_audio_golden.py beach --frames 42 --seed 7
    venv-cuda/bin/python native/tools/h3_audio_golden.py quiet --frames 42 --seed 8 --scale 0.25     # a second one that stays off the clamp
"""
import argparse
import os
import sys
from pathlib import Path

AUDIO_VAE = "minimax_h3/MiniMax-H3-audio_vae_fp32.safetensors"


def checkpoint_root() -> Path:
    env = os.environ.get("ZETHUS_CKPTS_DIR")
    return Path(env) if env else Path.home() / "zethus-ckpts"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name")
    parser.add_argument("--frames", type=int, default=42, help="latent frames (T); a 22-frame video clip has 42")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--scale", type=float, default=1.0, help="multiplies the seeded normal latent (a quiet latent keeps the decode off the clamp)")
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    repo = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import h3_block_golden as bg  # noqa: PLC0415  (the engine's CPU-only environment: no device may be visible to this process)

    bg.prepare_cpu_environment()
    engine = bg.Engine()
    torch = engine.torch
    from safetensors.torch import load_file, save_file  # noqa: PLC0415
    from models.minimax_h3.audio_vae import MiniMaxH3AudioVAE  # noqa: PLC0415

    path = checkpoint_root() / AUDIO_VAE
    if not path.is_file():
        print(f"no audio VAE at {path} (set ZETHUS_CKPTS_DIR)", file=sys.stderr)
        return 2
    vae = MiniMaxH3AudioVAE()
    state = load_file(str(path))
    state.pop("latents_mean", None)
    state.pop("latents_std", None)
    for key in list(state):
        if key.endswith(".weight_g"):
            state[key.removesuffix("weight_g") + "parametrizations.weight.original0"] = state.pop(key)
        elif key.endswith(".weight_v"):
            state[key.removesuffix("weight_v") + "parametrizations.weight.original1"] = state.pop(key)
    missing, unexpected = vae.load_state_dict(state, strict=False)
    missing = [k for k in missing if not k.startswith("_latents")]
    if missing or unexpected:
        print(f"state dict mismatch: missing {missing[:5]} unexpected {unexpected[:5]}", file=sys.stderr)
        return 2
    vae.eval().requires_grad_(False)

    generator = torch.Generator().manual_seed(args.seed)
    latent = torch.randn(1, 32, 2, args.frames, generator=generator, dtype=torch.float32) * args.scale
    with torch.no_grad():
        waveform = vae.decode(latent)[0].contiguous()  # [1, 2, samples] -> [2, samples], the way the pipeline's post-stage takes it
    clamped = float((waveform.abs() >= 1.0).float().mean())
    print(f"waveform {tuple(waveform.shape)} rms {waveform.pow(2).mean().sqrt():.4f} peak {waveform.abs().max():.4f} clamped {clamped:.4%}")
    out_dir = Path(args.out_dir or os.environ.get("ZETHUS_GOLDEN_DIR") or repo / "Temp" / "golden")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"h3_audio_{args.name}.safetensors"
    save_file({"latent": latent, "waveform": waveform.float()}, str(out))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

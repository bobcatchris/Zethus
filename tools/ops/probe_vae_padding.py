#!/usr/bin/env python3
"""Which padding does the LTX 2.5 video VAE want on its spatial axes: the checkpoint's own (zeros) or the one the worker's route forces (reflect)?

The checkpoint's config says ``spatial_padding_mode: zeros``. The engine's worker route builds its encoder and its decoder with ``reflect`` instead (``_encode_picture_only``
in engine_bridge.py and ltx2.py's own load), and the core's decoder pads with zeros (the CONV operation's zero padding), so a picture staged by the worker's child was
encoded by one network and is decoded by another. This probe measures what that costs, on the real weights, on the CPU, in float32: each of the two baseline pictures
(tools/baselines/pictures, 832x512, the stage-2 size) is encoded with reflect and with zeros, each latent is decoded with reflect and with zeros, and the round trip is read
as the PSNR against the encoder's own input, over the whole picture and over its 16 pixel border ring:

  reflect -> reflect   what the worker's route does end to end (no core in it)
  reflect -> zeros     what ships today on a claimed route: the worker's child encodes, the core decodes
  zeros   -> zeros     the checkpoint's own padding, which is what the core's own encoder (ltx25::VideoEncoder) does

and states what must hold for the core's encoder to be the right port: zeros -> zeros reads at least 2 dB over reflect -> zeros (measured 3.5 dB), at least 1 dB over
reflect -> reflect (measured 1.7 and 2.0 dB), is at least 6 dB better on the border ring than reflect -> zeros (measured 12 to 13 dB), and the two encoders' latents differ
at the border by far more than inside (measured 10 times). The bounds sit well under the measurements; they are what a reader may rely on, not what the run happened to read.

It needs torch with the engine's dependencies (the venv-cuda interpreter works with no card visible), the LTX 2.5 video VAE file and the two pictures; without either it says
so and exits 0. About 3 GB of RAM and 1 to 2 minutes of three threads. Not part of ci_check (it loads weights).

Run:  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=3 ZETHUS_CKPTS_DIR=/home/chris/zethus-ckpts python tools/ops/probe_vae_padding.py
Exit: 0 every check passed (or skipped for a missing dependency), 1 one failed.
"""
from __future__ import annotations

import math
import os
import sys
import types
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "3")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "backend" / "engine"))
os.environ["ZETHUS_CORE_PIPE_BASE"] = f"zethus-vaepad-{os.getpid()}"

CHECKS = {"pass": 0, "fail": 0}
WIDTH, HEIGHT = 832, 512
RING = 16                                  # pixels
MIN_GAIN_OVER_SHIPPED_DB = 2.0             # zeros -> zeros over reflect -> zeros (measured 3.46 and 3.45)
MIN_GAIN_OVER_REFLECT_DB = 1.0             # zeros -> zeros over reflect -> reflect (measured 1.67 and 1.95)
MIN_RING_GAIN_DB = 6.0                     # on the border ring, zeros -> zeros over reflect -> zeros (measured 13.1 and 11.7)
MIN_RING_TO_INTERIOR = 4.0                 # the latents differ at their border ring this many times more than inside (measured about 10)


def check(name: str, ok: bool, detail: str = "") -> None:
    CHECKS["pass" if ok else "fail"] += 1
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail and not ok else ""))


def skip(why: str) -> int:
    print(f"[SKIP] {why}")
    return 0


def psnr_of(mse: float) -> float:
    return 99.0 if mse <= 0.0 else 10.0 * math.log10(255.0 ** 2 / mse)


def main() -> int:
    try:
        import numpy as np
        import torch
        from PIL import Image
    except ImportError as exc:
        return skip(f"torch, numpy and PIL are needed ({exc}); run it with the CUDA venv's interpreter and no card visible")
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    # the engine probes the card when it is imported; answer as the 5070 Ti (cc 12.0) would, so the modules import on a CPU-only run
    torch.cuda.get_device_capability = lambda *a, **k: (12, 0)
    props = types.SimpleNamespace(name="NVIDIA GeForce RTX 5070 Ti", major=12, minor=0, total_memory=16303 * 2 ** 20, multi_processor_count=70)
    torch.cuda.get_device_properties = lambda *a, **k: props
    try:
        from accelerate import init_empty_weights
        from mmgp import offload as mmgp_offload
        from app.engine import engine_bridge as bridge
        from models.ltx2.ltx2 import _VAEContainer, _load_config_from_checkpoint, _make_vae_postprocess
        from models.ltx2.ltx_core.model.video_vae import VideoDecoderConfigurator, VideoEncoderConfigurator
        from models.ltx2.ltx_pipelines.utils.media_io import load_image_conditioning
    except ImportError as exc:
        return skip(f"the engine's dependencies are not importable here ({exc})")
    family = "ltx25_distilled"
    spec = bridge.FAMILY_SPECS[family]
    vae_file = spec["files"]["video_vae"]
    try:
        vae_path = bridge._ck(vae_file)
    except FileNotFoundError:
        return skip(f"{vae_file} is not in the weight store (ZETHUS_CKPTS_DIR); nothing to encode with")
    pictures = sorted((ROOT / "tools" / "baselines" / "pictures").glob("*.jpg"))
    if len(pictures) < 2:
        return skip("the baseline pictures are not under tools/baselines/pictures")
    print(f"video VAE: {Path(vae_path).name}, threads {torch.get_num_threads()}, pictures {[p.name for p in pictures]}")

    # the engine's VAE, built the way ltx2.py's _load_component builds the worker's (padding is switched per convolution below), in float32 so that the padding is all
    # that differs between two runs
    config = dict(_load_config_from_checkpoint(vae_path, fallback_config_path=bridge._ltx_fallback_config("ltx2_25_22B")))
    check("the checkpoint's own config says zeros", str(config.get("vae", {}).get("spatial_padding_mode", "zeros")) == "zeros",
          str(config.get("vae", {}).get("spatial_padding_mode")))
    for key in ("spatial_padding_mode", "encoder_spatial_padding_mode", "decoder_spatial_padding_mode"):
        config.setdefault("vae", {})[key] = "reflect"
    with init_empty_weights():
        container = _VAEContainer(VideoEncoderConfigurator.from_config(config), VideoDecoderConfigurator.from_config(config))
    mmgp_offload.load_model_data(container, vae_path, postprocess_sd=_make_vae_postprocess("vae."), default_dtype=torch.bfloat16, writable_tensors=False,
                                 ignore_missing_keys=False, ignore_unused_weights=True)
    container.eval().requires_grad_(False)
    container = container.float()
    encoder, decoder = container.encoder, container.decoder

    def set_padding(module, mode: str) -> int:
        count = 0
        for sub in module.modules():
            if isinstance(sub, torch.nn.Conv3d):
                sub.padding_mode = mode
                count += 1
        return count

    def ring_mask(h: int, w: int, ring: int):
        mask = torch.zeros(h, w, dtype=torch.bool)
        mask[:ring, :] = True
        mask[-ring:, :] = True
        mask[:, :ring] = True
        mask[:, -ring:] = True
        return mask

    convolutions = {mode: (set_padding(encoder, mode), set_padding(decoder, mode)) for mode in ("zeros", "reflect")}
    print(f"convolutions switched: encoder {convolutions['zeros'][0]}, decoder {convolutions['zeros'][1]}")
    check("every convolution of the encoder and of the decoder can be switched between the two paddings", convolutions["zeros"] == convolutions["reflect"]
          and convolutions["zeros"][0] > 0 and convolutions["zeros"][1] > 0, str(convolutions))

    for path in pictures:
        pil = Image.open(path).convert("RGB")
        start = bridge._image_tensor(pil, WIDTH, HEIGHT, frame=False)
        x = load_image_conditioning(start, HEIGHT, WIDTH, dtype=torch.float32, device=torch.device("cpu"), resample="lanczos")
        latents = {}
        for mode in ("reflect", "zeros"):
            set_padding(encoder, mode)
            with torch.no_grad():
                latents[mode] = encoder(x)
        diff = (latents["reflect"] - latents["zeros"]).float()
        ring = ring_mask(diff.shape[3], diff.shape[4], 1)
        d2 = (diff ** 2).sum(dim=1)[0, 0]
        ref2 = (latents["reflect"].float() ** 2).sum(dim=1)[0, 0]
        rel_ring = float(d2[ring].sum().sqrt() / ref2[ring].sum().sqrt())
        rel_inner = float(d2[~ring].sum().sqrt() / ref2[~ring].sum().sqrt())
        print(f"{path.name}: latent {tuple(latents['zeros'].shape)}; reflect against zeros, relative L2: border ring {rel_ring:.3f}, interior {rel_inner:.3f}")
        pmask = ring_mask(HEIGHT, WIDTH, RING)
        trips = {}
        for enc_mode, dec_mode in (("reflect", "reflect"), ("reflect", "zeros"), ("zeros", "zeros")):
            set_padding(decoder, dec_mode)
            with torch.no_grad():
                y = decoder(latents[enc_mode])
            ya = ((y.clamp(-1, 1) + 1) * 127.5)[0, :, 0]
            xa = ((x.clamp(-1, 1) + 1) * 127.5)[0, :, 0]
            e2 = ((ya - xa) ** 2).mean(dim=0)
            trips[(enc_mode, dec_mode)] = {"all": psnr_of(float(e2.mean())), "ring": psnr_of(float(e2[pmask].mean())), "inside": psnr_of(float(e2[~pmask].mean()))}
            t = trips[(enc_mode, dec_mode)]
            print(f"{path.name}: encode {enc_mode}, decode {dec_mode}: PSNR {t['all']:.2f} dB (border ring {t['ring']:.2f}, inside {t['inside']:.2f})")
        native, shipped, worker = trips[("zeros", "zeros")], trips[("reflect", "zeros")], trips[("reflect", "reflect")]
        check(f"{path.name}: the checkpoint's own padding round-trips the picture at {MIN_GAIN_OVER_SHIPPED_DB:g} dB or more over what ships (reflect then zeros)",
              native["all"] >= shipped["all"] + MIN_GAIN_OVER_SHIPPED_DB, f"{native['all']:.2f} against {shipped['all']:.2f}")
        check(f"{path.name}: ... and {MIN_GAIN_OVER_REFLECT_DB:g} dB or more over reflect at both ends",
              native["all"] >= worker["all"] + MIN_GAIN_OVER_REFLECT_DB, f"{native['all']:.2f} against {worker['all']:.2f}")
        check(f"{path.name}: ... and {MIN_RING_GAIN_DB:g} dB or more better on the {RING} pixel border ring than what ships",
              native["ring"] >= shipped["ring"] + MIN_RING_GAIN_DB, f"{native['ring']:.2f} against {shipped['ring']:.2f}")
        check(f"{path.name}: the two encoders' latents differ at the border ring {MIN_RING_TO_INTERIOR:g} times more than inside (padding is a border effect)",
              rel_ring >= MIN_RING_TO_INTERIOR * rel_inner, f"ring {rel_ring:.3f}, interior {rel_inner:.3f}")
        check(f"{path.name}: the checkpoint's own padding reads at least 36 dB over the picture and 36 dB inside it",
              native["all"] >= 36.0 and native["inside"] >= 36.0, f"{native['all']:.2f} dB, inside {native['inside']:.2f} dB")

    print(f"\n{CHECKS['pass']} passed, {CHECKS['fail']} failed")
    return 1 if CHECKS["fail"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

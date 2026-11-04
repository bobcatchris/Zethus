#!/usr/bin/env python3
"""The last-frame child's encode against the engine's own guide conditioning function, with the real LTX 2.5 video VAE, on the CPU.

No card is touched (CUDA_VISIBLE_DEVICES is forced empty; the engine's import-time card probes are answered as the RTX 5070 Ti would answer them). The body that
runs is the child's own, ``engine_bridge._encode_last_frame_only``, with ``device="cpu"`` (only the memory manager's placement and the CUDA calls are left out),
and the reference is the engine's ``image_conditionings_by_adding_guiding_latent`` over the picture the worker's own LTX route hands it as the clip's end picture
(``_load_image_bytes`` -> ``_conditioning_tensors`` -> ``_image_tensor``) in the three-tuple the engine's ``generate`` builds for ``image_end`` (no resample named),
through an encoder built the way ``ltx2.py`` builds it. The staged latents must be the engine's keyframe latents, element for element:

  1. a picture and a phone's rotated picture at two served sizes: stage 1 (half) and stage 2 (full) equal the engine's guide latent, shape [1, 128, 1, h/32, w/32],
     float32;
  2. the recipe is the last frame's own: stage 1 is NOT the first frame's for the same picture (the engine resamples a guide bilinearly, a start picture by
     lanczos), stage 2 is the same (the picture is already at that size); and the first-frame encode still equals the engine's replacing-latent conditioning;
  3. the pre-stage's file (last_frame_latent.safetensors, written by ``last_frame_prestage`` around the same body) reads back to the same arrays through the staging
     reader the core's contract is written against, and its cache serves the same bytes again without the encoder; the same picture as a first frame is the
     first frame's own entry.

It needs torch with the engine's dependencies (the venv-cuda interpreter works with no card visible) and the LTX 2.5 video VAE file; without either it says so and
exits 0. About 2 GB of RAM and half a minute of three threads. Not part of ci_check (it loads weights).

Run:  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=3 ZETHUS_CKPTS_DIR=/home/chris/zethus-ckpts python tools/ops/probe_last_frame_encode.py
Exit: 0 every check passed (or skipped for a missing dependency), 1 one failed.
"""
from __future__ import annotations

import base64
import os
import sys
import tempfile
import types
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "3")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "backend" / "engine"))
os.environ["ZETHUS_CORE_PIPE_BASE"] = f"zethus-lastframe-enc-{os.getpid()}"

CHECKS = {"pass": 0, "fail": 0}


def check(name: str, ok: bool, detail: str = "") -> None:
    CHECKS["pass" if ok else "fail"] += 1
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail and not ok else ""))


def skip(why: str) -> int:
    print(f"[SKIP] {why}")
    return 0


def picture(width: int, height: int):
    """A picture with edges, gradients and noise: structure the encoder has something to say about (and a resampling filter something to change)."""
    import numpy as np
    from PIL import Image, ImageDraw
    rng = np.random.default_rng(11)
    ys, xs = np.mgrid[0:height, 0:width]
    base = np.stack([((xs + 2 * ys) / (width + 2 * height)) * 255, (xs / width) * 255, (ys / height) * 255], axis=-1)
    base += rng.normal(0, 14, base.shape)
    image = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(image)
    draw.ellipse((width // 3, height // 5, width * 4 // 5, height * 3 // 4), outline=(20, 250, 120), width=3)
    draw.rectangle((width // 12, height // 2, width // 3, height * 9 // 10), fill=(230, 40, 60))
    draw.line((0, 0, width - 1, height - 1), fill=(255, 255, 255), width=2)
    return image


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
        from app.engine.ipc import staging
        from models.ltx2.ltx2 import _VAEContainer, _build_tiling_config, _load_config_from_checkpoint, _make_vae_postprocess
        from models.ltx2.ltx_core.model.video_vae import VideoDecoderConfigurator, VideoEncoderConfigurator
        from models.ltx2.ltx_pipelines.utils.helpers import image_conditionings_by_adding_guiding_latent, image_conditionings_by_replacing_latent
    except ImportError as exc:
        return skip(f"the engine's dependencies are not importable here ({exc})")
    family = "ltx25_distilled"
    spec = bridge.FAMILY_SPECS[family]
    vae_file = spec["files"]["video_vae"]
    try:
        vae_path = bridge._ck(vae_file)
    except FileNotFoundError:
        return skip(f"{vae_file} is not in the weight store (ZETHUS_CKPTS_DIR); nothing to encode with")
    print(f"video VAE: {Path(vae_path).name}, threads {torch.get_num_threads()}")

    # the reference encoder, built the way ltx2.py's _load_component builds the worker's (this is the engine's flow, not the child's)
    reference_config = dict(_load_config_from_checkpoint(vae_path, fallback_config_path=bridge._ltx_fallback_config("ltx2_25_22B")))
    for key in ("spatial_padding_mode", "encoder_spatial_padding_mode", "decoder_spatial_padding_mode"):
        reference_config.setdefault("vae", {})[key] = "reflect"
    with init_empty_weights():
        container = _VAEContainer(VideoEncoderConfigurator.from_config(reference_config), VideoDecoderConfigurator.from_config(reference_config))
    mmgp_offload.load_model_data(container, vae_path, postprocess_sd=_make_vae_postprocess("vae."), default_dtype=torch.bfloat16, writable_tensors=False,
                                 ignore_missing_keys=False, ignore_unused_weights=True)
    container.eval().requires_grad_(False)
    reference_encoder = container.encoder
    tiling = _build_tiling_config(None, spec["fps"])           # the config the worker's generate() builds for its LTX call (no tile size, the job's fps)

    # the child's own prelude does work the CPU run has no use for (kernel aliases, allocator settings): the engine's module path is already on sys.path
    bridge.prepare_environment = lambda: {}

    def engine_guide_latents(pil, width, height, frames=121):
        """The engine's own answer for the end picture the worker's route hands it: its stage-1 and stage-2 guide (keyframe) latents, from the three-tuple
        ``generate`` builds for image_end (the picture as _image_tensor makes it, the last pixel frame, the job's strength, no resample)."""
        end, _control = bridge._conditioning_tensors(pil, [], width, height)
        out = {}
        for stage, (h, w) in (("stage_1", (height // 2, width // 2)), ("stage_2", (height, width))):
            with torch.no_grad():
                item = image_conditionings_by_adding_guiding_latent([(end, frames - 1, 1.0)], h, w, reference_encoder, torch.bfloat16, torch.device("cpu"), tiling)[0]
            out[stage] = item.keyframes.detach().float().cpu().numpy()
        return out

    def engine_first_latents(pil, width, height):
        """The same picture as the engine's FIRST frame (replacing conditioning, lanczos), for the comparison between the two recipes."""
        start = bridge._image_tensor(pil, width, height, frame=False)
        out = {}
        for stage, (h, w) in (("stage_1", (height // 2, width // 2)), ("stage_2", (height, width))):
            with torch.no_grad():
                item = image_conditionings_by_replacing_latent([(start, 0, 1.0, "lanczos")], h, w, reference_encoder, torch.bfloat16, torch.device("cpu"), tiling)[0]
            out[stage] = item.latent.detach().float().cpu().numpy()
        return out

    work = Path(tempfile.mkdtemp(prefix="zethus-lfenc-", dir=os.environ.get("TMPDIR") or None))
    try:
        cases = (("a landscape picture at 512x320", 512, 320, picture(768, 480), None),
                 ("a portrait picture at 320x512 whose shape is not the served shape", 320, 512, picture(500, 700), None))
        exif = Image.Exif()
        exif[0x0112] = 6                                                  # a phone's portrait shot: stored sideways, tagged to be turned
        rotated_file = work / "phone.jpg"
        picture(640, 360).save(rotated_file, "JPEG", exif=exif, quality=95)
        for label, width, height, pil, _ in cases:
            path = work / f"{width}x{height}.png"
            pil.save(path, "PNG")
            worker_view = bridge._load_image_bytes(base64.b64encode(path.read_bytes()).decode(), None)
            want = engine_guide_latents(worker_view, width, height)
            got = bridge._encode_last_frame_only({"family": family, "width": width, "height": height, "picture_file": str(path), "device": "cpu"})
            for stage, grid in (("stage_1", (height // 2 // 32, width // 2 // 32)), ("stage_2", (height // 32, width // 32))):
                check(f"{label}: {stage} has the core's shape [1, 128, 1, {grid[0]}, {grid[1]}] as float32",
                      got[stage].shape == (1, 128, 1, *grid) and got[stage].dtype == np.float32, f"{got[stage].shape} {got[stage].dtype}")
                same = np.array_equal(got[stage], want[stage])
                check(f"{label}: {stage} is the engine's guide latent, element for element", same,
                      f"max|d| {float(np.abs(got[stage] - want[stage]).max()):.3e}, std {float(want[stage].std()):.4f}")
            check(f"{label}: the receipt's facts name the encoder file, the sizes and bfloat16",
                  got["video_vae"] == vae_file and got["served_size"] == [width, height] and got["dtype"] == "bfloat16" and set(got["encode_ms"]) == {"stage_1", "stage_2"})

            # the two recipes: the guide's stage 1 is a bilinear halving, the start picture's a lanczos one; stage 2 is the picture at its own size for both
            first_want = engine_first_latents(worker_view, width, height)
            first_got = bridge._encode_first_frame_only({"family": family, "width": width, "height": height, "picture_file": str(path), "device": "cpu"})
            check(f"{label}: the first-frame encode is still the engine's replacing-latent conditioning, element for element (the shared body took the role)",
                  all(np.array_equal(first_got[stage], first_want[stage]) for stage in ("stage_1", "stage_2")))
            check(f"{label}: stage 1 of the last frame is NOT the first frame's for this picture (bilinear against lanczos), and stage 2 is the same (no resize at that size)",
                  not np.array_equal(got["stage_1"], first_got["stage_1"]) and np.array_equal(got["stage_2"], first_got["stage_2"]),
                  f"stage 1 max|d| {float(np.abs(got['stage_1'] - first_got['stage_1']).max()):.3e}")

        # the phone's rotated picture comes out upright, as on the worker
        turned_want = engine_guide_latents(bridge._load_image_bytes(base64.b64encode(rotated_file.read_bytes()).decode(), None), 512, 320)
        turned = bridge._encode_last_frame_only({"family": family, "width": 512, "height": 320, "picture_file": str(rotated_file), "device": "cpu"})
        check("a picture with an orientation tag is encoded upright, element for element as the worker's route holds it",
              all(np.array_equal(turned[stage], turned_want[stage]) for stage in ("stage_1", "stage_2")))
        sideways = engine_guide_latents(Image.open(rotated_file).convert("RGB"), 512, 320)
        check("... and that is not the sideways picture's latents", not np.array_equal(turned["stage_2"], sideways["stage_2"]))

        # the engine's keyframe latent does not depend on the clip's length (the pixel frame is a position, not a recipe): the same picture, another clip
        want_short = engine_guide_latents(bridge._load_image_bytes(base64.b64encode((work / "512x320.png").read_bytes()).decode(), None), 512, 320, frames=25)
        want_long = engine_guide_latents(bridge._load_image_bytes(base64.b64encode((work / "512x320.png").read_bytes()).decode(), None), 512, 320, frames=241)
        check("the engine's guide latent is the same for a 25-frame clip and a 241-frame one (the last pixel frame is a position, so the staged file need not know the clip's length)",
              all(np.array_equal(want_short[stage], want_long[stage]) for stage in ("stage_1", "stage_2")))

        # the pre-stage around the same body: the file the core reads, and the cache that serves it again
        picture_path = work / "512x320.png"
        job = {"job_id": "lfenc-probe", "model_id": "ltx-2.5-22b-distilled_diffusion_model_int8_convrot", "resolution": "512x320",
               "image_end_b64": base64.b64encode(picture_path.read_bytes()).decode()}
        calls = {"n": 0}

        def cpu_encode(request, work_dir, note=None):
            calls["n"] += 1
            return bridge._encode_last_frame_only({**request, "device": "cpu"}, note)

        staging_root = work / "staging"
        os.environ["ZETHUS_TEXT_CACHE"] = "on"
        last = bridge.last_frame_prestage(job, emit=lambda *_a, **_k: None, encode=cpu_encode, staging_root=staging_root)
        header, _data_start = staging.read_safetensors_header(Path(last["last_frame_latent_path"]))
        arrays = staging.read_safetensors(Path(last["last_frame_latent_path"]))
        want = engine_guide_latents(bridge._load_image_bytes(job["image_end_b64"], None), 512, 320)
        check("the staged file holds the two stages' engine guide latents as float32 [1, 128, 1, h/32, w/32] under the names the core reads",
              set(arrays) == {"stage_1", "stage_2"} and all(np.array_equal(arrays[stage], want[stage]) for stage in want)
              and all(header[stage]["dtype"] == "F32" for stage in ("stage_1", "stage_2")) and Path(last["last_frame_latent_path"]).name == "last_frame_latent.safetensors")
        again = bridge.last_frame_prestage({**job, "job_id": "lfenc-probe-2"}, emit=lambda *_a, **_k: None, encode=cpu_encode, staging_root=staging_root)
        arrays_again = staging.read_safetensors(Path(again["last_frame_latent_path"]))
        check("the same picture at the same size is served from the cache with the encoder not run again, byte for byte",
              calls["n"] == 1 and again["last_frame"]["cache"]["hit"] is True and all(np.array_equal(arrays_again[stage], want[stage]) for stage in want),
              f"encodes {calls['n']} cache {again['last_frame']['cache']}")
        as_first = bridge.first_frame_prestage({**job, "job_id": "lfenc-probe-3", "image_b64": job["image_end_b64"]}, emit=lambda *_a, **_k: None,
                                               encode=lambda request, work_dir, note=None: bridge._encode_first_frame_only({**request, "device": "cpu"}, note), staging_root=staging_root)
        first_arrays = staging.read_safetensors(Path(as_first["first_frame_latent_path"]))
        first_want = engine_first_latents(bridge._load_image_bytes(job["image_end_b64"], None), 512, 320)
        check("the same picture as a FIRST frame is its own entry (not the cache's last-frame hit) and holds the engine's replacing-latent latents",
              as_first["first_frame"]["cache"]["hit"] is False and as_first["first_frame"]["cache"]["key"] != last["last_frame"]["cache"]["key"]
              and all(np.array_equal(first_arrays[stage], first_want[stage]) for stage in first_want))
    finally:
        import shutil
        shutil.rmtree(work, ignore_errors=True)
    print(f"\n{CHECKS['pass']} passed, {CHECKS['fail']} failed")
    return 1 if CHECKS["fail"] else 0


if __name__ == "__main__":
    sys.exit(main())

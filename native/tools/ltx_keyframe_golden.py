#!/usr/bin/env python3
# Regenerating this golden needs the reference models under backend/engine, and those import the Python memory manager: the package
# left the tree on 2026-12-20 (handoff Section 2), so this generator runs only from a checkout that still carries it. The golden it
# wrote is committed, and the native tests hold to it.
"""Golden video-stream states for LTX 2.5 jobs with a picture held at the first frame and/or guides (keyframes), recorded from the engine's own conditioning items.

The native core holds the clip's first latent frame at a picture (FrameCondition: the engine's VideoConditionByLatentIndex) and gives the clip's last picture as a
GUIDE (KeyframeCondition: the engine's VideoConditionByKeyframeIndex): extra tokens appended after the clip's own, with their own rope positions and a denoise
mask of 1 - strength, cut away when the stage is done. What the core has to get exactly right is the video stream's state before the first step: its length, the
positions of every token, the mask, and the clean latent. This tool records them from the engine's own code, for the stage-1 and the stage-2 form of a job
(the stage-2 state starts from an upsampled latent, the stage-1 state from zeros), so that the native test (ltx25_pipeline_test) judges the core against the
engine and not against a re-derivation.

What is the engine's and what is this script's
  * VideoLatentTools.create_initial_state, VideoConditionByLatentIndex, VideoConditionByKeyframeIndex, the patchifier and get_pixel_coords are the engine's own
    code, imported as they are. The recorded tensors are what they produced: positions [3, tokens, 2] (seconds on the time axis), denoise_mask [tokens],
    clean_latent [tokens, channels].
  * The pictures are this script's: seeded random latents rounded to bfloat16 (the dtype the pipeline's encoder and state have), so that what the core is given
    is exactly what the engine's state holds. They are patchified by the engine's own patchifier; the "values" of a picture are its tokens, token-major.
  * The mask of a guide is the engine's: torch.full(..., 1.0 - strength, dtype=keyframes.dtype), that is bfloat16, widened to float32 by torch.cat; a replaced
    frame's mask is a float32 assignment. The two differ for a strength such as 0.8, and the core reproduces the difference.
  * The noise is not recorded: the engine draws it on its device and the core has a source of its own; both noise the state by the same formula (judged in
    the sampler goldens).
  * No device is visible to this process.

Run it with the reference engine's interpreter (it needs torch and the engine's own imports), for example:

    <reference python> native/tools/ltx_keyframe_golden.py

It writes native/tests/data/ltx25_keyframe_golden.json (committed): the test needs no checkpoint and no torch.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ltx_block_golden as blk  # noqa: E402  (the CPU-only environment and the engine's import path)

SCHEMA = "zethus.native.ltx_keyframe_golden/1"
OUT = blk.REPO / "native" / "tests" / "data" / "ltx25_keyframe_golden.json"

REFERENCE_SOURCES = (
    "models/ltx2/ltx_core/tools.py",
    "models/ltx2/ltx_core/types.py",
    "models/ltx2/ltx_core/components/patchifiers.py",
    "models/ltx2/ltx_core/conditioning/types/keyframe_cond.py",
    "models/ltx2/ltx_core/conditioning/types/latent_cond.py",
)

# name, latent frames, grid height, grid width, channels, fps, stage (1 or 2), replaced pictures [(latent frame, strength)], guides [(pixel frame, strength)]
CASES = [
    ("plain_stage_1", 3, 2, 3, 4, 24.0, 1, [], []),
    ("last_frame_stage_1", 3, 2, 3, 4, 24.0, 1, [], [(16, 1.0)]),
    ("first_and_last_stage_2", 3, 2, 3, 4, 24.0, 2, [(0, 1.0)], [(16, 1.0)]),
    ("strength_eight_tenths", 3, 2, 3, 4, 24.0, 2, [(0, 0.8)], [(16, 0.8)]),
    ("strength_quarter", 3, 3, 2, 4, 25.0, 1, [(0, 0.25)], [(16, 0.25)]),
    ("two_guides_ntsc_rate", 5, 3, 2, 4, 23.976, 2, [(0, 1.0)], [(8, 1.0), (32, 0.9)]),
    ("guide_at_the_first_frame", 3, 2, 3, 4, 24.0, 1, [], [(0, 1.0)]),
    ("guide_strength_zero", 3, 2, 3, 4, 24.0, 1, [], [(16, 0.0)]),
    ("wide_grid_long_clip", 6, 2, 5, 4, 24.0, 2, [], [(40, 0.6)]),
    ("picture_at_a_later_frame_and_a_guide", 4, 2, 2, 4, 30.0, 1, [(2, 0.5)], [(24, 1.0)]),
]


def bf16_values(torch, tensor):
    return tensor.to(torch.bfloat16)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()

    blk.prepare_cpu_environment()
    engine = blk.Engine()
    torch = engine.torch
    from models.ltx2.ltx_core.components.patchifiers import VideoLatentPatchifier
    from models.ltx2.ltx_core.conditioning.types.keyframe_cond import VideoConditionByKeyframeIndex
    from models.ltx2.ltx_core.conditioning.types.latent_cond import VideoConditionByLatentIndex
    from models.ltx2.ltx_core.tools import VideoLatentTools
    from models.ltx2.ltx_core.types import VideoLatentShape

    patchifier = VideoLatentPatchifier(patch_size=1)
    cases = []
    for index, (name, frames, height, width, channels, fps, stage, replaced, guides) in enumerate(CASES):
        gen = torch.Generator().manual_seed(1000 + index)
        shape = VideoLatentShape(batch=1, channels=channels, frames=frames, height=height, width=width)
        tools = VideoLatentTools(patchifier, shape, fps)

        def picture():
            return bf16_values(torch, torch.randn(1, channels, 1, height, width, generator=gen))

        base = None
        initial = None
        if stage == 2:
            initial = bf16_values(torch, torch.randn(*shape.to_torch_shape(), generator=gen))
            base = patchifier.patchify(initial)
        state = tools.create_initial_state("cpu", torch.bfloat16, initial)
        pictures_out, guides_out = [], []
        # the engine's order: the replacements first, then the guides (distilled.py: image_conditionings_by_replacing_latent, then by_adding_guiding_latent)
        for latent_frame, strength in replaced:
            latent = picture()
            state = VideoConditionByLatentIndex(latent=latent, strength=strength, latent_idx=latent_frame).apply_to(state, tools)
            pictures_out.append({"latent_frame": latent_frame, "strength": strength, "values": patchifier.patchify(latent)[0].float().reshape(-1).tolist()})
        for pixel_frame, strength in guides:
            latent = picture()
            state = VideoConditionByKeyframeIndex(keyframes=latent, frame_idx=pixel_frame, strength=strength).apply_to(state, tools)
            guides_out.append({"pixel_frame": pixel_frame, "strength": strength, "values": patchifier.patchify(latent)[0].float().reshape(-1).tolist()})
        tokens = state.latent.shape[1]
        own = frames * height * width
        assert tokens == own + len(guides) * height * width, (name, tokens)
        assert state.positions.shape == (1, 3, tokens, 2), (name, tuple(state.positions.shape))
        assert state.denoise_mask.dtype == torch.float32, (name, state.denoise_mask.dtype)
        cases.append({
            "name": name, "frames": frames, "height": height, "width": width, "channels": channels, "fps": fps, "second_stage": stage == 2,
            "base": None if base is None else base[0].float().reshape(-1).tolist(),
            "pictures": pictures_out, "guides": guides_out,
            "tokens": tokens, "own_tokens": own,
            "positions": state.positions[0].float().reshape(-1).tolist(),
            "mask": state.denoise_mask[0, :, 0].float().tolist(),
            "clean": state.clean_latent[0].float().reshape(-1).tolist(),
            "latent": state.latent[0].float().reshape(-1).tolist(),
        })

    record = {
        "schema": SCHEMA,
        "what": "the engine's video stream state (VideoLatentTools.create_initial_state, then VideoConditionByLatentIndex and VideoConditionByKeyframeIndex items) "
                "before the noiser: positions [3, tokens, 2], denoise_mask [tokens], clean_latent and latent [tokens, channels]; pictures and guides are bfloat16 latents "
                "as token-major values",
        "engine_sources_sha256": {rel: blk.sha256_of(blk.ENGINE / rel) for rel in REFERENCE_SOURCES},
        "torch": torch.__version__,
        "cases": cases,
    }
    Path(args.out).write_text(json.dumps(record, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"wrote {args.out}: {len(cases)} cases, {Path(args.out).stat().st_size} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())

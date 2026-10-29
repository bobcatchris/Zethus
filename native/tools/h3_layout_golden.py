#!/usr/bin/env python3
"""Golden layouts for the native MiniMax H3 packing port, taken from the engine's own packing code.

The native core builds the packed sequence of an FL2VA job itself (native/core/src/h3_layout.cpp): the position of every row, the
modality tag, the timestep of every row, the segments of equal modulation and the RoPE angles. That is a port of
backend/engine/models/minimax_h3/components/packing.py, whose positions are float64 numbers made with numpy's linspace, torch's
cumsum and numpy's pairwise sum, so the port is judged bit for bit: this tool runs the engine's own build_packed_sequence and
build_row_timesteps over a set of jobs and records

  * a SHA-256 of the float64 position ids ([tokens, 3], C order) and of the token tags (int64),
  * the engine's row timesteps and AdaLN segments for several noise levels,
  * the spans the Veda sparse attention tiles (the keyframes, then the target), derived as VedaPolicy.begin_forward derives them,
  * a sample of the engine's RoPE table (cos and sin in float32) at rows and columns spread over the sequence.

The cases cover what could make a float64 position differ in its last bit: frame counts on both sides of numpy's pairwise-sum
blocks (1 to 8: a plain loop, 9 to 128: eight running sums, above: the recursion), a time scale that is not 1 (fps other than 24),
canvases that are not square or a power of two, the three anchors, a softened keyframe and an audio time offset.

Run it with the reference engine's interpreter (it needs torch and the engine's own imports), for example:

    <reference python> native/tools/h3_layout_golden.py

It writes native/tests/data/h3_layout_golden.json (committed): the test that checks the port needs no checkpoint and no torch.
No GPU is touched.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import h3_block_golden as bg  # noqa: E402  (the engine loader and the CPU-only environment)

SCHEMA = "zethus.native.h3_layout_golden/1"

# name, grid (frames, height, width), text runs (tag, count), audio latents, fps, audio time offset, keyframes
# keyframe: (anchor, latent frames, frame index or None, softened timestep or None)
FIRST_LAST = [("first", 1, None, None), ("last", 1, None, None)]
CASES = [
    ("block_golden_104", (4, 6, 8), [(1, 12), (0, 4), (2, 4)], 6, 24.0, 0.0, FIRST_LAST),
    ("one_frame_first_only", (1, 6, 8), [(1, 5)], 1, 24.0, 0.0, [("first", 1, None, None)]),
    ("frames_8_plain_loop_edge", (8, 10, 14), [(1, 9), (0, 3)], 3, 24.0, 0.0, FIRST_LAST),
    ("frames_9_fps_25", (9, 10, 14), [(1, 7), (0, 2), (2, 2)], 5, 25.0, 0.0, FIRST_LAST),
    ("frames_13_fps_16_odd_canvas", (13, 14, 26), [(1, 20), (0, 4), (2, 4)], 7, 16.0, 0.0, FIRST_LAST),
    ("frames_17_two_first_frames", (17, 8, 12), [(1, 11)], 4, 24.0, 0.0, [("first", 2, None, None), ("last", 1, None, None)]),
    ("frames_150_recursive_sum", (150, 4, 6), [(1, 3), (0, 1), (2, 1)], 2, 30.0, 0.0, FIRST_LAST),
    ("frame_anchor_audio_offset", (6, 12, 20), [(1, 15), (0, 5), (2, 5)], 9, 30.0, 0.5,
     [("first", 1, None, None), ("frame", 1, 3, None), ("last", 1, None, None)]),
    ("softened_last_keyframe", (5, 16, 16), [(1, 9), (0, 3)], 3, 24.0, 0.0,
     [("first", 1, None, None), ("last", 1, None, 0.7)]),
    ("h3_short_geometry", (7, 30, 52), [(1, 100), (0, 14), (2, 14)], 42, 24.0, 0.0, FIRST_LAST),
]

# (sigma_video, sigma_audio) the model call is made with: the first of a sampler's run, a middle step, the next to last, the last,
# and a video level so close to 0 that the keyframe floor (0.999) no longer binds
SIGMAS = [(1.0, 1.0), (0.8, 0.7), (0.35, 0.25), (0.05, 0.04), (0.0, 0.0), (0.0005, 0.3)]


def tag_array(torch, runs):
    return torch.cat([torch.full((count,), tag, dtype=torch.long) for tag, count in runs])


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def run_case(engine, inv_freq, case):
    torch, packing, transformer = engine.torch, engine.packing, engine.transformer
    name, (frames, height, width), runs, audio, fps, offset, keyframes = case
    patch = (1, 2, 2)
    tags = tag_array(torch, runs)
    anchors = tuple((anchor, count, index) for anchor, count, index, _ in keyframes)
    layout = packing.build_packed_sequence(
        tags, frames, height, width, audio, patch, anchors, 24.0 / fps,
        audio_condition_anchors=(), target_condition_audio_latents=0, target_condition_video_frames=0,
        target_spatial_context=None, audio_time_offset=offset)
    rows_per_frame = (height // 2) * (width // 2)
    keyframe_dicts = []
    for anchor, count, index, timestep in keyframes:
        entry = {"anchor": anchor, "latent_frame_count": count}
        if index is not None:
            entry["frame_index"] = index
        if timestep is not None:
            entry["timestep"] = timestep
        keyframe_dicts.append(entry)
    spans = transformer._keyframe_timesteps(keyframe_dicts, rows_per_frame)

    positions = layout.position_ids.to(torch.float64).contiguous()
    tokens = layout.sequence_length
    steps = []
    for sigma_video, sigma_audio in SIGMAS:
        sv = torch.tensor([sigma_video], dtype=torch.float32)
        sa = torch.tensor([sigma_audio], dtype=torch.float32)
        video_t = float(1.0 - sv[0])
        audio_t = float(1.0 - sa.flatten()[0])
        timestep, indices = packing.build_row_timesteps(
            layout, video_t, audio_t, max(video_t, transformer.VISUAL_COND_TIMESTEP), transformer.AUDIO_COND_TIMESTEP,
            keyframe_timesteps=spans)
        adaln = indices * 3 + layout.token_tags.clamp_min(0)
        changes = torch.cat((torch.ones(1, dtype=torch.bool), adaln[1:] != adaln[:-1], torch.ones(1, dtype=torch.bool))).nonzero().flatten()
        segments = [[int(changes[i]), int(changes[i + 1]), int(adaln[changes[i]])] for i in range(changes.numel() - 1)]
        steps.append({
            "sigma_video": float(sv[0]), "sigma_audio": float(sa[0]),
            "values": [float(t) for t in timestep],
            "segments": segments,
        })

    # the RoPE table as the engine builds it, sampled
    angles = torch.cat((positions.to(torch.float32).unsqueeze(-1) * inv_freq.view(1, 1, -1)).unbind(dim=1), dim=-1)
    table = transformer._rope_table(angles, torch.float32)  # [1, T, 1, pairs, 2]
    pairs = angles.shape[-1]
    samples = []
    stride_t = max(1, tokens // 24)
    for t in list(range(0, tokens, stride_t)) + [tokens - 1]:
        for column in (0, 7, 15, 16, 31, 32, 47):
            samples.append([t, column, float(table[0, t, 0, column, 0]), float(table[0, t, 0, column, 1])])

    # the spans the Veda sparse attention tiles, derived the way VedaPolicy.begin_forward does (veda/attention.py): a reference span per
    # keyframe on the target's token grid at the row of its first condition row, then the target at the end of the sequence
    grid = (frames, height // 2, width // 2)
    cursor, references = 0, []
    for kf in keyframe_dicts:
        ref_grid = (kf["latent_frame_count"], grid[1], grid[2])
        references.append([int(layout.video_indices[cursor]), *ref_grid])
        cursor += math.prod(ref_grid)
    if cursor != layout.num_condition_video_rows:
        raise SystemExit(f"{name}: the keyframe grids cover {cursor} rows, the layout has {layout.num_condition_video_rows} condition rows")
    veda = {"sequence_length": tokens, "references": references, "target": [tokens - math.prod(grid), *grid]}

    head = positions[:6].tolist()
    tail = positions[-3:].tolist()
    return {
        "name": name,
        "params": {
            "grid_frames_height_width": [frames, height, width],
            "text_tag_runs": [[tag, count] for tag, count in runs],
            "audio_latents": audio, "fps": fps, "audio_time_offset": offset,
            "keyframes": [{"anchor": a, "latent_frames": c, "frame_index": i, "timestep": t} for a, c, i, t in keyframes],
        },
        "layout": {
            "tokens": tokens,
            "text_rows": int(tags.numel()),
            "condition_video_rows": layout.num_condition_video_rows,
            "audio_rows": int(layout.audio_indices.numel()),
            "target_video_rows": frames * rows_per_frame,
            "rows_per_frame": rows_per_frame,
            "position_ids_sha256": sha256_bytes(positions.numpy().tobytes()),
            "token_tags_sha256": sha256_bytes(layout.token_tags.to(torch.long).numpy().tobytes()),
            "position_ids_head": head,
            "position_ids_tail": tail,
        },
        "timesteps": steps,
        "veda": veda,
        "rope_pairs": pairs,
        "rope_samples": samples,
    }


def patch_cases(engine):
    """The engine's patchify / pack_audio of an arange latent (every value distinct and exact in float32), as digests of the rows."""
    torch, transformer = engine.torch, engine.transformer
    frames, height, width = 2, 4, 6
    latent = torch.arange(24 * frames * height * width, dtype=torch.float32).reshape(1, 24, frames, height, width)
    rows = transformer.patchify_video(latent)
    back = transformer.unpatchify_video(rows, frames, height // 2, width // 2)
    if not torch.equal(back, latent):
        raise SystemExit("the engine's unpatchify does not invert its patchify; the golden cannot be written")
    latents = 5
    audio = torch.arange(32 * 2 * latents, dtype=torch.float32).reshape(1, 32, 2, latents)
    packed = transformer.pack_audio(audio)
    if not torch.equal(transformer.unpack_audio(packed), audio):
        raise SystemExit("the engine's unpack_audio does not invert its pack_audio; the golden cannot be written")
    return {
        "video": {"frames": frames, "height": height, "width": width, "rows_shape": list(rows.shape),
                  "rows_sha256": sha256_bytes(rows.contiguous().numpy().tobytes())},
        "audio": {"latents": latents, "rows_shape": list(packed.shape),
                  "rows_sha256": sha256_bytes(packed.contiguous().numpy().tobytes())},
        "doc": "the latent holds 0, 1, 2, ... in memory order; the digests are of the float32 token rows",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpts", default=None, help="checkpoint root (default ZETHUS_CKPTS_DIR or <repo>/ckpts): only rope.inv_freq is read")
    parser.add_argument("--out", default=str(bg.REPO / "native" / "tests" / "data" / "h3_layout_golden.json"))
    options = parser.parse_args()

    bg.prepare_cpu_environment()
    engine = bg.Engine()
    torch = engine.torch
    checkpoint = bg.Checkpoint(bg.find_checkpoint(options.ckpts), torch)
    inv_freq = checkpoint.get("rope.inv_freq").to(torch.float32)

    import numpy

    cases = []
    for case in CASES:
        entry = run_case(engine, inv_freq, case)
        cases.append(entry)
        print(f"[layout] {entry['name']:34s} tokens {entry['layout']['tokens']:6d}  positions {entry['layout']['position_ids_sha256'][:16]}…")

    record = {
        "schema": SCHEMA,
        "what": ("The engine's own build_packed_sequence / build_row_timesteps over a set of FL2VA jobs, recorded as digests of the "
                 "float64 positions and tags, the row timesteps and segments per noise level, and a sample of the float32 RoPE "
                 "table. native/tests/models/h3_layout_test.cpp judges the native port against it (positions bit for bit)."),
        "environment": {"python": sys.version.split()[0], "numpy": numpy.__version__, "torch": torch.__version__},
        "engine_sources": bg.engine_digests(),
        "inv_freq": [float(v) for v in inv_freq],
        "inv_freq_doc": "the checkpoint's rope.inv_freq (float32), the frequencies of the RoPE angles of every axis",
        "keyframe_timestep_floor": float(engine.transformer.VISUAL_COND_TIMESTEP),
        "audio_condition_timestep": float(engine.transformer.AUDIO_COND_TIMESTEP),
        "patches": patch_cases(engine),
        "cases": cases,
    }
    out = Path(options.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print(f"[layout] wrote {out} ({out.stat().st_size} bytes, {len(cases)} cases)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

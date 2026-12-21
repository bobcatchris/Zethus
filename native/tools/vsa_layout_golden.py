#!/usr/bin/env python3
# Regenerating this golden needs the reference models under backend/engine, and those import the Python memory manager: the package
# left the tree on 2026-12-20 (handoff Section 2), so this generator runs only from a checkout that still carries it. The golden it
# wrote is committed, and the native tests hold to it.
"""Golden VSA tile layouts for the native FastH3 port, taken from the engine's own tiling code.

The native core builds the tile layout of FastH3's VSA attention itself (native/core/src/vsa_layout.cpp): the permutation of the packed
rows into tiles, the real rows of every tile and kernel block, and the tiles each video query tile keeps. That is a port of
backend/engine/models/minimax_h3/vsa/tiling.py, and it is judged bit for bit: this tool runs the engine's own build_tile_layout (on the
CPU, it is plain torch indexing) over

  * a set of synthetic sequences (dense spans and video regions of every shape that matters: grids that are and are not multiples of
    the tile's box, one-token grids, several regions with their own budgets, both tile sizes) and records the permutation as a SHA-256
    of the int32 slots, the same for the tile and block counts, the regions and the budgets (the small cases carry the arrays too),
  * the keep counts of a table of sparsities and tile counts (the float64 ceil),
  * the refusals (a region past the end of the sequence, rows left out, a tile size with no box),
  * the jobs of native/tools/h3_layout_golden.py: for each of its first/last-frame jobs, the engine's packed sequence gives the dense
    spans and the target grid exactly as VsaPolicy.begin_forward reads them (vsa/attention.py), and the layout is built from those.
    The native test makes the same packed sequence itself, derives the spans with vsa::job_spans and has to land on the same layout.

Run it with the reference engine's interpreter (it needs torch and the engine's own imports), for example:

    <reference python> native/tools/vsa_layout_golden.py

It writes native/tests/data/vsa_layout_golden.json (committed): the test needs no checkpoint and no torch. No GPU is touched.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import h3_block_golden as bg  # noqa: E402  (the engine loader and the CPU-only environment)
import h3_layout_golden as lg  # noqa: E402  (the jobs)

SCHEMA = "zethus.native.vsa_layout_golden/1"

# The engine files whose content defines "the reference" here; their digests are recorded so a stale golden is detectable.
REFERENCE_SOURCES = ("models/minimax_h3/vsa/tiling.py", "models/minimax_h3/components/packing.py")

# FastH3 Omni's contract (the checkpoint's fasth3_inference): 128-row tiles, 90% sparse, a reference keeps a tenth.
TILE, SPARSITY, REF_KEEP = 128, 0.9, 0.1

# name, sequence length, dense spans, video regions (start, (frames, height, width)), tile, sparsity, reference keep rate
CASES = [
    ("t2v_edge_boxes", 615, [(0, 77), (77, 95)], [(95, (5, 8, 13))], 128, 0.9, 0.1),
    ("keyframes_and_audio", 160 + 6 * 8 * 13, [(0, 40), (40, 144), (144, 160)], [(160, (6, 8, 13))], 128, 0.9, 0.1),
    ("tile64_edge_boxes", 615, [(0, 77), (77, 95)], [(95, (5, 8, 13))], 64, 0.9, 0.1),
    ("exact_multiples", 8 * 8 * 16 + 130, [(0, 130)], [(130, (8, 8, 16))], 128, 0.9, 0.1),
    ("one_token_grid", 9, [(0, 8)], [(8, (1, 1, 1))], 128, 0.9, 0.1),
    ("one_frame", 64 + 12 * 18, [(0, 64)], [(64, (1, 12, 18))], 128, 0.5, 0.1),
    ("dense_span_of_exactly_one_tile", 128 + 4 * 4 * 8, [(0, 128)], [(128, (4, 4, 8))], 128, 0.9, 0.1),
    ("two_regions_reference_then_target", 50 + 3 * 4 * 8 + 6 * 8 * 8, [(0, 30), (30, 50)],
     [(50, (3, 4, 8)), (50 + 3 * 4 * 8, (6, 8, 8))], 128, 0.9, 0.25),
    ("two_regions_tile64", 50 + 3 * 4 * 8 + 6 * 8 * 8, [(0, 30), (30, 50)],
     [(50, (3, 4, 8)), (50 + 3 * 4 * 8, (6, 8, 8))], 64, 0.75, 0.3),
    ("no_dense_rows", 7 * 5 * 9, [], [(0, (7, 5, 9))], 128, 0.9, 0.1),
    ("keep_everything", 10 + 4 * 6 * 10, [(0, 10)], [(10, (4, 6, 10))], 128, 0.0, 0.1),
    ("realistic_h3_short", 100 + 14 + 84 + 7 * 15 * 26, [(0, 100), (100, 114), (114, 198)], [(198, (7, 15, 26))], 128, 0.9, 0.1),
    ("realistic_long_clip", 150 + 2 * 60 + 37 * 8 * 14, [(0, 150), (150, 270)], [(270, (37, 8, 14))], 128, 0.9, 0.1),
]

# the refusals: the engine raises, and so must the port
ERRORS = [
    ("region_past_the_end", 50, [(0, 20)], [(30, (2, 4, 4))], 128, 0.9, 0.1, "exceeds"),
    ("rows_left_uncovered", 200, [(0, 40)], [(100, (2, 4, 4))], 128, 0.9, 0.1, "cover every packed row"),
    ("tile_without_a_box", 100, [(0, 20)], [(20, (2, 4, 10))], 96, 0.9, 0.1, "96"),
]

SPARSITIES = [0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0]
SMALL = 4096  # slots up to which a case carries its arrays as well as their digests


def digest(tensor) -> str:
    return hashlib.sha256(tensor.to(dtype=__import__("torch").int32).contiguous().numpy().tobytes()).hexdigest()


def describe(layout, with_arrays: bool) -> dict:
    out = {
        "n_prefix_tiles": layout.n_prefix_tiles,
        "n_tiles": layout.n_tiles,
        "n_blocks": layout.n_blocks,
        "num_slots": layout.num_slots,
        "keep_total": layout.keep_total,
        "regions": [{"start": r.start, "stop": r.stop, "keep": r.keep} for r in layout.regions],
        "perm_sha256": digest(layout.perm),
        "valid_count_sha256": digest(layout.valid_count),
        "block_valid_sha256": digest(layout.block_valid),
    }
    if with_arrays:
        out["perm"] = [int(v) for v in layout.perm]
        out["valid_count"] = [int(v) for v in layout.valid_count]
        out["block_valid"] = [int(v) for v in layout.block_valid]
    return out


def region_args(regions):
    return [(start, tuple(grid)) for start, grid in regions]


def case_entry(tiling, name, seq_len, dense, regions, tile, sparsity, ref_keep):
    layout = tiling.build_tile_layout(seq_len, dense, region_args(regions), tile, sparsity, ref_keep, "cpu")
    return {
        "name": name, "seq_len": seq_len, "dense_spans": [list(span) for span in dense],
        "regions": [{"start": start, "grid": list(grid)} for start, grid in regions],
        "tile": tile, "sparsity": sparsity, "ref_keep_rate": ref_keep,
        "expect": describe(layout, layout.num_slots <= SMALL),
    }


def error_entry(tiling, name, seq_len, dense, regions, tile, sparsity, ref_keep, needle):
    try:
        tiling.build_tile_layout(seq_len, dense, region_args(regions), tile, sparsity, ref_keep, "cpu")
    except (ValueError, KeyError) as error:
        message = str(error)
        kind = type(error).__name__
    else:
        raise SystemExit(f"{name}: the engine accepted a layout the port must refuse")
    if needle not in message:
        raise SystemExit(f"{name}: the engine's message '{message}' does not carry '{needle}'")
    return {
        "name": name, "seq_len": seq_len, "dense_spans": [list(span) for span in dense],
        "regions": [{"start": start, "grid": list(grid)} for start, grid in regions],
        "tile": tile, "sparsity": sparsity, "ref_keep_rate": ref_keep, "engine_error": kind, "engine_message": message,
    }


def job_params(case) -> dict:
    name, (frames, height, width), runs, audio, fps, offset, keyframes = case
    return {
        "grid_frames_height_width": [frames, height, width],
        "text_tag_runs": [[tag, count] for tag, count in runs],
        "audio_latents": audio, "fps": fps, "audio_time_offset": offset,
        "keyframes": [{"anchor": a, "latent_frames": c, "frame_index": i, "timestep": t} for a, c, i, t in keyframes],
    }


def job_entries(engine, tiling, tile, sparsity, ref_keep, wanted=None):
    """The engine's packed sequence of every first/last-frame job, and the layout VsaPolicy.begin_forward makes of it."""
    torch, packing = engine.torch, engine.packing
    entries = []
    for case in lg.CASES:
        name, (frames, height, width), runs, audio, fps, offset, keyframes = case
        if wanted is not None and name not in wanted:
            continue
        layout = packing.build_packed_sequence(
            lg.tag_array(torch, runs), frames, height, width, audio, (1, 2, 2),
            tuple((anchor, count, index) for anchor, count, index, _ in keyframes), 24.0 / fps,
            audio_condition_anchors=(), target_condition_audio_latents=0, target_condition_video_frames=0,
            target_spatial_context=None, audio_time_offset=offset)
        if layout.reference_video_spans:
            raise SystemExit(f"{name}: a first/last-frame job has no reference video spans")
        grid = (frames, height // 2, width // 2)
        regions = [(layout.sequence_length - math.prod(grid), grid)]
        tiled = tiling.build_tile_layout(layout.sequence_length, layout.dense_spans, regions, tile, sparsity, ref_keep, "cpu")
        entries.append({
            "name": name, "params": job_params(case), "tile": tile, "sparsity": sparsity, "ref_keep_rate": ref_keep,
            "engine": {
                "sequence_length": layout.sequence_length,
                "dense_spans": [[int(a), int(b)] for a, b in layout.dense_spans],
                "target": [regions[0][0], *grid],
            },
            "expect": describe(tiled, False),
        })
    return entries


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(bg.REPO / "native" / "tests" / "data" / "vsa_layout_golden.json"))
    options = parser.parse_args()

    bg.prepare_cpu_environment()
    engine = bg.Engine()
    from models.minimax_h3.vsa import tiling

    cases = [case_entry(tiling, *case) for case in CASES]
    for entry in cases:
        e = entry["expect"]
        print(f"[vsa] {entry['name']:36s} tiles {e['n_tiles']:5d} (prefix {e['n_prefix_tiles']:3d})  keep {e['keep_total']:4d}  perm {e['perm_sha256'][:16]}.")
    errors = [error_entry(tiling, *case) for case in ERRORS]

    keep_counts = [{"sparsity": s, "counts": [tiling.keep_count(s, n) for n in range(1, 65)]} for s in SPARSITIES]

    jobs = job_entries(engine, tiling, TILE, SPARSITY, REF_KEEP)
    jobs += job_entries(engine, tiling, 64, 0.5, REF_KEEP, wanted={"block_golden_104", "frames_9_fps_25", "h3_short_geometry"})
    for job in jobs:
        e = job["expect"]
        print(f"[vsa] job {job['name']:30s} tile {job['tile']:3d} tiles {e['n_tiles']:5d} keep {e['keep_total']:4d}  perm {e['perm_sha256'][:16]}.")

    import numpy

    record = {
        "schema": SCHEMA,
        "what": ("The engine's own vsa/tiling.build_tile_layout over synthetic sequences, a table of keep counts, the refusals, and the "
                 "packed sequences of the h3_layout jobs read as VsaPolicy.begin_forward reads them. "
                 "native/tests/models/vsa_layout_test.cpp judges the native port against it (the permutation bit for bit)."),
        "environment": {"python": sys.version.split()[0], "numpy": numpy.__version__, "torch": engine.torch.__version__},
        "engine_sources": {rel: bg.sha256_of(bg.ENGINE / rel) for rel in REFERENCE_SOURCES},
        "digest_doc": "SHA-256 of the int32 little-endian slots (perm) or counts (valid_count, block_valid), C order",
        "keep_counts": keep_counts,
        "cases": cases,
        "errors": errors,
        "jobs": jobs,
    }
    out = Path(options.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print(f"[vsa] wrote {out} ({out.stat().st_size} bytes, {len(cases)} cases, {len(errors)} refusals, {len(jobs)} jobs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

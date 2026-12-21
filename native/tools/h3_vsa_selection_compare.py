#!/usr/bin/env python3
"""The tiles the native VSA kept at step 0, set beside the engine's own (Z-148).

The Python engine's step-0 probe (native/tools/h3_legacy_probe.py, retired with that engine on 2026-12-20) recorded, for some blocks, the key tiles each video query tile
attends: `vsa_top.<block>.<first head>`, int16 [heads, video tiles, kept], absolute tile ids (the prefix tiles come first), in score order. The
native core writes its own at step 0 when ZETHUS_VSA_TAP_DIR (and ZETHUS_VSA_TAP_LAYERS) are set (native/core/src/h3_vsa.cpp, the selection tap):
`vsa.<layer>.<first head>.{scores.f32,index.i32,count.i32,json}`. This tool compares the two as sets, row by row, for every layer both have.

What it answers: whether the latents' drift against the engine is a defect in the selection or the selection's sensitivity. A row is one
(head, video query tile); it agrees when both name the same kept tiles. Agreement that falls with depth, in step with the activations' own
drift (h3_step0_compare.py), and rows that differ where the native scores leave the least margin between the last tile kept and the first
dropped, are the signature of a selection that flips on borderline tiles; a layer-0 disagreement, or disagreement at large margins, is a defect.

  python native/tools/h3_vsa_selection_compare.py --legacy Temp/golden/h3_fasth3_step0_legacy.safetensors --native Temp/golden/vsa_native_step0
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
from safetensors import safe_open


def load_native(directory, layer):
    """The native tap of one layer: kept tiles [heads, video, kept] (absolute ids), scores [heads, video, video], the layout's numbers."""
    parts = []
    for path in glob.glob(os.path.join(directory, f"vsa.{layer}.*.json")):
        m = re.fullmatch(rf"vsa\.{layer}\.(\d+)\.json", os.path.basename(path))
        if m:
            parts.append((int(m.group(1)), path[: -len(".json")]))
    if not parts:
        return None
    kept, scores, layout = [], [], None
    for first, stem in sorted(parts):
        with open(stem + ".json", encoding="utf-8") as f:
            meta = json.load(f)
        tiles, prefix, keep, heads = meta["tiles"], meta["prefix_tiles"], meta["keep_total"], meta["heads"]
        index = np.fromfile(stem + ".index.i32", dtype=np.int32)
        sc = np.fromfile(stem + ".scores.f32", dtype=np.float32)
        if index.size != heads * tiles * tiles or sc.size != heads * tiles * tiles:
            raise SystemExit(f"{stem}: the files do not hold {heads} heads of {tiles} tiles")
        index = index.reshape(heads, tiles, tiles)
        sc = sc.reshape(heads, tiles, tiles)
        kept.append(index[:, prefix:, prefix : prefix + keep])
        scores.append(sc[:, prefix:, prefix:])
        layout = meta
    return np.concatenate(kept), np.concatenate(scores), layout


def load_legacy(path, layer):
    with safe_open(path, framework="np") as f:
        names = sorted((n for n in f.keys() if n.startswith(f"vsa_top.{layer}.")), key=lambda n: int(n.rsplit(".", 1)[1]))
        if not names:
            return None
        return np.concatenate([f.get_tensor(n).astype(np.int64) for n in names])


def membership(ids, prefix, video):
    mem = np.zeros(ids.shape[:-1] + (video,), dtype=bool)
    np.put_along_axis(mem, ids - prefix, True, axis=-1)
    return mem


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--legacy", required=True, help="the engine's step-0 probe file (safetensors with vsa_top.* tensors)")
    ap.add_argument("--native", required=True, help="the directory the native core's selection tap wrote")
    ap.add_argument("--layers", type=int, nargs="*", default=None, help="default: every layer both sides have")
    ap.add_argument("--out", default="", help="write the numbers as JSON")
    args = ap.parse_args()

    with safe_open(args.legacy, framework="np") as f:
        have = sorted({int(n.split(".")[1]) for n in f.keys() if n.startswith("vsa_top.")})
    layers = args.layers if args.layers else have
    print(f"{'layer':>5} {'rows':>8} {'same set':>9} {'overlap':>8} {'mean diff':>9} {'>=3 diff':>9} {'>=6 diff':>9}   margin (last kept - first dropped, share of the row's spread)")
    print(f"{'':>5} {'':>8} {'':>9} {'':>8} {'tiles/row':>9} {'rows':>9} {'rows':>9}   {'all rows':>10} {'rows that differ':>18} {'differ below p10':>17}")
    results = []
    for layer in layers:
        native = load_native(args.native, layer)
        legacy = load_legacy(args.legacy, layer)
        if native is None or legacy is None:
            print(f"{layer:>5}  (not recorded by both: native {'yes' if native is not None else 'no'}, engine {'yes' if legacy is not None else 'no'})")
            continue
        kept, scores, meta = native
        prefix, video, keep = meta["prefix_tiles"], meta["video_tiles"], meta["keep_total"]
        if legacy.shape != kept.shape:
            raise SystemExit(f"layer {layer}: the engine's selection is {legacy.shape}, the native one {kept.shape}")
        a, b = membership(legacy, prefix, video), membership(kept, prefix, video)
        inter = (a & b).sum(-1)
        differ = keep - inter  # tiles a row has that the other does not
        rows = inter.size
        same = float((differ == 0).mean())
        overlap = float(inter.mean() / keep)
        # the margin the native scores leave at the cut, as a share of the row's spread (only meaningful when one region keeps the budget)
        srt = -np.sort(-scores, axis=-1)
        spread = np.maximum(srt[..., 0] - srt[..., -1], 1e-30)
        margin = (srt[..., keep - 1] - srt[..., keep]) / spread if keep < video else np.full(inter.shape, np.nan)
        p10 = float(np.nanpercentile(margin, 10))
        differing = differ > 0
        m_all = float(np.nanmedian(margin))
        m_diff = float(np.nanmedian(margin[differing])) if differing.any() else float("nan")
        low = float((margin[differing] <= p10).mean()) if differing.any() else float("nan")
        print(f"{layer:>5} {rows:>8} {same:>9.4f} {overlap:>8.4f} {float(differ.mean()):>9.3f} {float((differ >= 3).mean()):>9.4f} {float((differ >= 6).mean()):>9.4f}   "
              f"{m_all:>10.5f} {m_diff:>18.5f} {low:>17.3f}")
        results.append({"layer": layer, "rows": int(rows), "same_set": same, "overlap": overlap, "mean_differing_tiles": float(differ.mean()),
                        "rows_3_or_more_differ": float((differ >= 3).mean()), "rows_6_or_more_differ": float((differ >= 6).mean()),
                        "margin_median_all": m_all, "margin_median_differing": m_diff, "differing_rows_below_p10_margin": low})
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"legacy": args.legacy, "native": args.native, "layers": results}, f, indent=1)
        print(f"wrote {args.out}")
    return 0 if results else 1


if __name__ == "__main__":
    sys.exit(main())

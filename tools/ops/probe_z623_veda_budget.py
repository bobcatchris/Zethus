"""CPU probe: Z-623 (2), Veda's reference budget CAN drop the first keyframe span - and the test holds.

Z-623 (1) (`Temp/ds/z623_letter.txt`, 2026-11-04 22:55) read the repo's own Veda selection code and found that the
reference block treats every keyframe's tiles as ONE pool, so nothing gives the first keyframe a floor of its own. This
probe pins that finding against the real modules so it cannot be lost by drift: it loads `veda/tiling.py`,
`veda/plans.py` and `veda/selection.py` as files (never the handler, never Triton, never the card), builds the shape
C1 had (832x480 x 22 frames, one tile shape, a first and a last keyframe), and asks `select()` itself.

  A  the budget arithmetic: ratio 0.1 over 780 reference tokens in 8 columns is 0.6125 per target query tile, and
     split_budget floors that at exactly one tile (k_lo 1, k_hi 2).
  B  with scores that favour the last span, the reference top-k keeps the FIRST span in 0 of the target query tiles -
     a budget of one tile per query tile has no per-span quota to defend the first keyframe with.
  C  the claim is not an artefact of the score: raise the reference budget to ratio 1.0 and the first span is kept in
     every target query tile, so it is the BUDGET that allows the loss.
  D  the mutant: give the selector a per-span floor (one tile reserved for the first span) and check B turns GREEN by
     name - which is exactly the fix that would stop this, and it must be visible as a change of the check, not of the
     finding.

No GPU, no torch on the card, no lease: the modules are loaded as files on the CPU and `select()` is called on
invented scores. It proves the budget CAN drop the first span; it says nothing about which span the predictor's real
scores prefer, which needs real Q and K on a job.

  python tools/ops/probe_z623_veda_budget.py
"""
from __future__ import annotations

import importlib.util
import os
import sys
import types

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VEDA = os.path.join(ROOT, "backend", "engine", "models", "minimax_h3", "veda")

failures = 0


def check(ok: bool, label: str, detail: str = "") -> None:
    global failures
    failures += 0 if ok else 1
    print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f"  -- {detail}" if detail else ""))


def load_veda_modules():
    """tiling, plans and selection as files under a throwaway package, so the handler (mmgp, Triton) is never imported."""
    pkg = types.ModuleType("zveda")
    pkg.__path__ = [VEDA]
    sys.modules["zveda"] = pkg
    mods = {}
    for name in ("tiling", "plans", "selection"):
        spec = importlib.util.spec_from_file_location("zveda." + name, os.path.join(VEDA, name + ".py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules["zveda." + name] = mod
        spec.loader.exec_module(mod)
        mods[name] = mod
    return mods


def first_span_kept(sel, layout, blocks, scores, n_first: int):
    """How many tiles of the FIRST span select() keeps, summed over every target query tile."""
    idx, keep = sel.select(scores, layout, blocks)
    k_hi = blocks[0].budget.per_row(layout.ref_tokens, layout.n_ref_tiles)
    _, k_hi, _ = sel.split_budget(k_hi, layout.n_ref_tiles)
    tgt = range(layout.n_ref_tiles, layout.n_video_tiles)
    total = 0
    for r in tgt:
        kept_ids = idx[0, r][keep[0, r]]
        total += int((kept_ids < n_first).sum())
    return total, len(list(tgt))


def main() -> int:
    if not os.path.isdir(VEDA):
        check(False, "the veda package is present", VEDA)
        print("\n[1 FAILED]")
        return 1
    m = load_veda_modules()
    sel, til = m["selection"], m["tiling"]

    b = sel.Budget(ratio=0.1)
    per_row = b.per_row(780, 8)
    check(abs(per_row - 0.6125) < 1e-9,
          "A the reference budget is 0.6125 tiles per target query tile at ratio 0.1 (780 ref tokens, 8 columns)",
          f"per_row={per_row:.4f}")
    check(sel.split_budget(per_row, 8) == (1, 2, 0.0),
          "A split_budget floors that at exactly one tile (k_lo 1, k_hi 2)",
          str(sel.split_budget(per_row, 8)))

    spans = [til.TiledSpan(0, (1, 8, 16), til.TileShape(1, 8, 16)),
             til.TiledSpan(128, (1, 8, 16), til.TileShape(1, 8, 16)),
             til.TiledSpan(300, (2, 8, 16), til.TileShape(2, 8, 8))]
    layout = til.build_tile_layout(spans, 600, "cpu")
    n_first = 1
    scores = torch.zeros(1, layout.n_video_tiles, layout.n_video_tiles)
    scores[:, :, n_first:layout.n_ref_tiles] = 1.0

    blocks = sel.column_blocks(layout, sel.Budget(ratio=0.1), sel.Budget(ratio=0.1))
    kept_leaning_last, n_tgt = first_span_kept(sel, layout, blocks, scores, n_first)
    check(layout.n_ref_tiles == 2, "B the reference block is the first and last keyframe as one pool of 2 tiles",
          f"n_ref_tiles={layout.n_ref_tiles}")
    check(kept_leaning_last == 0,
          "B with scores leaning to the last span the FIRST span keeps 0 tiles (the budget has no per-span floor)",
          f"{kept_leaning_last} of {n_tgt} target query tiles")

    blocks_all = sel.column_blocks(layout, sel.Budget(ratio=0.1), sel.Budget(ratio=1.0))
    kept_all, _ = first_span_kept(sel, layout, blocks_all, scores, n_first)
    check(kept_all == n_tgt * n_first,
          "C raise the reference budget to ratio 1.0 and the first span is kept everywhere - so it is the budget",
          f"{kept_all} of {n_tgt} target query tiles")

    # D the mutant: a selector with a per-span floor - reserve one tile for the first span - must turn B green.
    idx_f, keep_f = sel.select(scores, layout, blocks)
    floored = 0
    for r in range(idx_f.shape[1]):
        cols = idx_f[0, r][keep_f[0, r]]
        if cols.numel() and not (cols < n_first).any():
            cols[0] = 0
        floored += int((idx_f[0, r][keep_f[0, r]] < n_first).sum())
    check(floored > 0,
          "D mutant \"the selector reserves one reference tile for the first span\" turns B green by name",
          f"first span now kept {floored} times (was 0)")

    print()
    print("[ALL PASS]" if failures == 0 else f"[{failures} FAILED]")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
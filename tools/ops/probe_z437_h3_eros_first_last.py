"""Z-437: settle the G4 finding "legacy h3_eros first+last ignores the first image".

CPU only. No card, no GPU lease, no gateway, no handler, no Triton, no hybrid or
legacy re-run. The W4 observation is from `execution_mode: "legacy"`; the current
stack is native core / native only, so this is a finding settlement, not a fix.

The finding, and the evidence it stands on:

  W4 receipt `20261103-091309_proof_w4_w4_h3_eros_firstlast_pass.json` (legacy
  h3_eros, 832x480 x 22, seed 424242, first_frame.png + last_frame.png): frame 0
  against the FIRST image SSIM 0.0996 (RED, docs/PROOF_PACK_20261103.md:375);
  against the END image ~0.60-0.63. First-image-only leg SSIM 0.9913 (GREEN,
  docs/PROOF_PACK_20261103.md:362). The first image is not just weaker - it never
  appears in the clip.

Z-623 (commit fec09412, tools/ops/probe_z623_veda_budget.py, 6/6 PASS) proved the
mechanism on the CPU: Veda pools every keyframe's tiles into ONE reference block,
gives that block one top-k with no per-span quota, and at ratio 0.1 a budget of
one tile per query tile can allocate ZERO tiles to the first keyframe span when
scores lean to the last. Raising the reference budget to ratio 1.0 retains the
first span everywhere; reserving one tile for the first span does the same.

This probe complements Z-623 rather than repeating it:
  S  source pins: every hop of the call path, with the line number read off the
     file at run time, so the citation cannot go stale.
  R  the receipt scope: the observation is a LEGACY run, not the native path.
  M  the mechanism against the real selection.select(), on invented CPU scores,
     including a first-image-only layout that accounts for the 0.9913 control.
  X  a source mutant that raises the budget floor turns the starvation check RED
     by name, so the mechanism is pinned rather than merely described.

The settlement: the cause is named with file and line and the mathematics is
proved; the G4 row keeps its RED as a finding. Nothing here re-proves a fix on a
card, because that would mean a legacy/hybrid run the project no longer uses.

  python tools/ops/probe_z437_h3_eros_first_last.py
"""
from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
VEDA = ROOT / "backend" / "engine" / "models" / "minimax_h3" / "veda"

failures = 0
citations: list[str] = []


def check(ok: bool, label: str, detail: str = "") -> None:
    global failures
    failures += 0 if ok else 1
    print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f"  -- {detail}" if detail else ""), flush=True)


def pin_source(rel: str, needle: str, label: str) -> None:
    """Cite the file AND the line that carries the code, measured at run time."""
    path = ROOT / rel
    lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    hits = [n for n, line in enumerate(lines, 1) if needle in line]
    ok = len(hits) == 1
    where = f"{rel}:{hits[0]}" if ok else f"{rel}: {len(hits)} matches for {needle!r}"
    if ok:
        citations.append(where)
    check(ok, label, where)


def source_lines() -> None:
    bridge = "backend/app/engine/engine_bridge.py"
    pipeline = "backend/engine/models/minimax_h3/pipeline.py"
    attention = "backend/engine/models/minimax_h3/veda/attention.py"
    tiling = "backend/engine/models/minimax_h3/veda/tiling.py"
    selection = "backend/engine/models/minimax_h3/veda/selection.py"

    pin_source(bridge, 'end_image = _load_image_bytes(job.get("image_end_b64")',
               "S1 the bridge loads the last image beside the first")
    pin_source(bridge, 'if family in ("h3_eros", "h3_fl2va", "h3_fasth3_omni")',
               "S2 legacy and native H3 families share one generate() branch")
    pin_source(bridge, "input_prompt=prompt, image_start=start, image_end=end,",
               "S3 the bridge passes BOTH keyframes as image_start and image_end")
    pin_source(pipeline, "def generate(self, input_prompt, image_start=None, image_end=None",
               "S4 H3 generate() accepts both keyframes")
    pin_source(pipeline, "def _add_image_condition(self, image, frame_index, presentation, visual_latents, keyframes",
               "S5 the pipeline stages a keyframe into the reference spans")
    pin_source(pipeline, "add_image_condition(prepare_stage_video(image_start), 0)",
               "S6 the FIRST image is staged at frame index 0")
    pin_source(pipeline, "add_image_condition(prepare_stage_video(image_end), aligned_target_frames - 1",
               "S7 the LAST image is staged at the final frame")
    pin_source(attention, 'metadata.get("keep_ratio", "0.1")',
               "S8 the Veda reference budget defaults to ratio 0.1")
    pin_source(attention, 'self.generated, self.reference = _budget(metadata, "target"), _budget(metadata, "ref")',
               "S9 one reference Budget governs every keyframe span")
    pin_source(attention, "blocks = selection.column_blocks(layout, self.policy.generated, self.policy.reference)",
               "S10 attention asks column_blocks() for the reference block")
    pin_source(tiling, "n_ref_tiles = sum(t.shape[0] for t in tiles[:-1])",
               "S11 tiling POOLS every non-target span into one leading reference block")
    pin_source(selection, "return [ColumnBlock(0, layout.n_ref_tiles, reference, layout.ref_tokens),",
               "S12 column_blocks() returns ONE reference ColumnBlock, no per-span quota")
    pin_source(selection, "k_lo = min(max(1, math.floor(budget)), n_cols)",
               "S13 split_budget() floors the keep count at one tile")
    pin_source(selection, "vals, idx = torch.topk(s, k_hi, dim=-1, sorted=True)",
               "S14 select() runs ONE top-k over the whole pooled reference block")


def load_veda(package: str, mutated_selection: str | None = None):
    """Load tiling / plans / selection as files under a throwaway package.

    The handler (mmgp, Triton, the card) is never imported. `mutated_selection`
    replaces selection.py's source in memory for the X mutant.
    """
    pkg = types.ModuleType(package)
    pkg.__path__ = [str(VEDA)]
    sys.modules[package] = pkg
    mods = {}
    for name in ("tiling", "plans", "selection"):
        full = f"{package}.{name}"
        if name == "selection" and mutated_selection is not None:
            mod = types.ModuleType(full)
            mod.__package__ = package
            sys.modules[full] = mod
            exec(compile(mutated_selection, str(VEDA / "selection.py"), "exec"), mod.__dict__)
        else:
            spec = importlib.util.spec_from_file_location(full, VEDA / (name + ".py"))
            mod = importlib.util.module_from_spec(spec)
            sys.modules[full] = mod
            spec.loader.exec_module(mod)
        mods[name] = mod
    return mods


def first_span_kept(sel, layout, blocks, scores, n_first: int) -> tuple[int, int]:
    """How many tiles of the FIRST span select() keeps, summed over target query rows."""
    idx, keep = sel.select(scores, layout, blocks)
    target = range(layout.n_ref_tiles, layout.n_video_tiles)
    total = sum(int((idx[0, r][keep[0, r]] < n_first).sum()) for r in target)
    return total, len(list(target))


def two_keyframe_world(sel, til):
    spans = [til.TiledSpan(0, (1, 8, 16), til.TileShape(1, 8, 16)),
             til.TiledSpan(128, (1, 8, 16), til.TileShape(1, 8, 16)),
             til.TiledSpan(300, (2, 8, 16), til.TileShape(2, 8, 8))]
    layout = til.build_tile_layout(spans, 600, "cpu")
    scores = torch.zeros(1, layout.n_video_tiles, layout.n_video_tiles)
    scores[:, :, 1:layout.n_ref_tiles] = 1.0       # real scores are unknown; lean to the last span
    return layout, scores


def first_only_world(sel, til):
    spans = [til.TiledSpan(0, (1, 8, 16), til.TileShape(1, 8, 16)),
             til.TiledSpan(128, (2, 8, 16), til.TileShape(2, 8, 8))]
    layout = til.build_tile_layout(spans, 600, "cpu")
    scores = torch.zeros(1, layout.n_video_tiles, layout.n_video_tiles)
    return layout, scores


def tracked_evidence() -> None:
    """The W4 receipt is a runtime artifact under outputs/ (not in a clean tree),
    so the probe pins the TRACKED plan and pack that cite it. The receipt itself
    was read on the shared checkout: execution_mode "legacy", family h3_eros,
    832x480 x 22 - recorded in the delivery letter."""
    receipt_name = "20261103-091309_proof_w4_w4_h3_eros_firstlast_pass.json"
    plan = ROOT / "docs" / "PROOF_PLAN_20261103.md"
    plan_lines = plan.read_text(encoding="utf-8").splitlines() if plan.is_file() else []
    plan_hits = [n for n, line in enumerate(plan_lines, 1)
                 if receipt_name in line and "legacy" in line
                 and "832x480 x 22" in line and "seed 424242" in line]
    check(len(plan_hits) == 1,
          "R1 the plan names the receipt as a LEGACY h3_eros 832x480 x 22 first+last leg",
          f"docs/PROOF_PLAN_20261103.md:{plan_hits[0] if plan_hits else '?'}")

    pack = ROOT / "docs" / "PROOF_PACK_20261103.md"
    lines = pack.read_text(encoding="utf-8").splitlines() if pack.is_file() else []
    red = [n for n, line in enumerate(lines, 1)
           if line.startswith("| G4 | h3_eros (w4_h3_eros_firstlast): first frame SSIM")
           and "0.0996" in line and "**RED**" in line and receipt_name in line]
    green = [n for n, line in enumerate(lines, 1)
             if line.startswith("| G4 | h3_eros (w4_h3_eros_first): first frame SSIM")
             and "0.9913" in line and "**GREEN**" in line]
    carried = [n for n, line in enumerate(lines, 1)
               if "the only G4 RED left is" in line and "Z-437" in line]
    check(len(red) == 1, "R2 the pack records SSIM 0.0996 RED for first+last",
          f"docs/PROOF_PACK_20261103.md:{red[0] if red else '?'}")
    check(len(green) == 1, "R3 the pack records SSIM 0.9913 GREEN for first-only",
          f"docs/PROOF_PACK_20261103.md:{green[0] if green else '?'}")
    check(len(carried) == 1,
          "R4 the pack carries this as its one remaining G4 RED finding (Z-437)",
          f"docs/PROOF_PACK_20261103.md:{carried[0] if carried else '?'}")


def main() -> int:
    source_lines()
    tracked_evidence()
    if not VEDA.is_dir():
        check(False, "M0 the veda package is present", str(VEDA))
        print(f"\n[{failures} FAILED]")
        return 1

    clean = load_veda("zveda437")
    sel, til = clean["selection"], clean["tiling"]

    # M1 the arithmetic Z-623 pinned: ratio 0.1 over 780 reference tokens in 8 columns.
    per_row = sel.Budget(ratio=0.1).per_row(780, 8)
    check(abs(per_row - 0.6125) < 1e-9,
          "M1 ratio 0.1 gives 0.6125 reference tiles per query tile", f"per_row={per_row:.4f}")
    check(sel.split_budget(per_row, 8) == (1, 2, 0.0),
          "M1 split_budget floors that at exactly one tile (k_lo 1, k_hi 2)",
          str(sel.split_budget(per_row, 8)))

    layout, scores = two_keyframe_world(sel, til)
    blocks = sel.column_blocks(layout, sel.Budget(ratio=0.1), sel.Budget(ratio=0.1))
    check(layout.n_ref_tiles == 2 and len(blocks) == 2 and blocks[0].stop == 2,
          "M2 the two keyframes are ONE pooled reference block with its own budget",
          f"n_ref_tiles={layout.n_ref_tiles} blocks=[{blocks[0].start},{blocks[0].stop})")

    starved, n_target = first_span_kept(sel, layout, blocks, scores, 1)
    check(starved == 0,
          "M3 with scores leaning to the last keyframe the FIRST span keeps 0 tiles",
          f"{starved} of {n_target} target query rows")

    blocks_all = sel.column_blocks(layout, sel.Budget(ratio=0.1), sel.Budget(ratio=1.0))
    kept_all, _ = first_span_kept(sel, layout, blocks_all, scores, 1)
    check(kept_all == n_target,
          "M4 ratio 1.0 keeps the first span everywhere, so the BUDGET permits the loss",
          f"{kept_all} of {n_target} target query rows")

    only_layout, only_scores = first_only_world(sel, til)
    only_blocks = sel.column_blocks(only_layout, sel.Budget(ratio=0.1), sel.Budget(ratio=0.1))
    kept_only, n_only = first_span_kept(sel, only_layout, only_blocks, only_scores, 1)
    check(only_layout.n_ref_tiles == 1 and kept_only == n_only,
          "M5 with only the first image there is no competing span, so it is kept everywhere",
          f"{kept_only} of {n_only} target query rows, n_ref_tiles={only_layout.n_ref_tiles}")

    # X a source mutant: raise the budget floor from 1 to 2. The starvation check
    # MUST go red by name, otherwise the mechanism is not what is being measured.
    src = (VEDA / "selection.py").read_text(encoding="utf-8")
    old = "k_lo = min(max(1, math.floor(budget)), n_cols)"
    check(src.count(old) == 1, "X the budget-floor anchor is unique", f"matches={src.count(old)}")
    mutant = load_veda("zveda437_mutant", src.replace(old, "k_lo = min(max(2, math.floor(budget)), n_cols)"))
    msel = mutant["selection"]
    m_blocks = msel.column_blocks(layout, msel.Budget(ratio=0.1), msel.Budget(ratio=0.1))
    m_kept, _ = first_span_kept(msel, layout, m_blocks, scores, 1)
    check(m_kept > 0,
          "X MUTANT [the budget floor is 2 instead of 1] turns M3 RED by name",
          f"first span now kept {m_kept} times (was {starved})")

    check(all(t.device.type == "cpu" for t in (scores, only_scores, layout.perm)),
          "N1 every tensor in this proof is on the CPU")
    check(not any(m in sys.modules for m in ("mmgp", "triton", "safetensors")),
          "N2 no handler, Triton kernel or card runtime was imported")

    print()
    print("CITED: " + "; ".join(citations))
    print("SETTLEMENT: the G4 RED is mathematically accounted for by Veda's pooled "
          "reference budget (no per-span floor). The observation is a LEGACY run; "
          "the stack is native core / native only, so no card or hybrid re-proof is "
          "requested. The pack carries the RED with this row as its finding.")
    print("[ALL PASS]" if failures == 0 else f"[{failures} FAILED]")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

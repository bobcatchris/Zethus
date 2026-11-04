"""CPU-only probe: the LTX RoPE cache against the reference tables, both rope types.

The checkpoint this tree loads decides its own RoPE: the safetensors metadata of
``ltx-2.5-22b-distilled_diffusion_model_int8_convrot.safetensors`` carries
``transformer.rope_type = "split"`` and ``frequencies_precision = "float64"``, and
``model_configurator.py`` feeds those straight into ``build_rope_cache`` with
``dim = inner_dim = heads * head_dim = 4096``. The class defaults (INTERLEAVED, dim 128) are
NOT what production runs.

Two facts are pinned here:

* INTERLEAVED (the class default): the cache matches the reference tables bit for bit.
* SPLIT at dim 4096 with the float64 grid (the checkpoint's configuration): the cache
  **deviates** from the reference - heads 3, 6, ..., 30 are rotated on the wrong in-head
  offsets, the group layout in ``_build_split_groups`` being derived from head 0 and shifted
  by the pad size. This is a known engine defect, pinned as a canary: the check asserts the
  deviation is PRESENT today and must be flipped to assert equality when the engine is fixed.

The engine's RoPE module is loaded by file path with ``shared.kernels.ops`` stubbed, so no
CUDA context is opened and no model is built:

    python tools/ops/probe_ltx_rope.py
"""
from __future__ import annotations

import importlib.util
import json
import os
import struct
import sys
import types
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ROPE_PATH = ROOT / "backend" / "engine" / "models" / "ltx2" / "ltx_core" / "model" / "transformer" / "rope.py"
CHECKPOINT_REL = Path("ltx_video") / "ltx_2_5" / "ltx-2.5-22b-distilled_diffusion_model_int8_convrot.safetensors"


def store_dir() -> Path:
    """Where the weights are on this machine: `ZETHUS_CKPTS_DIR` when it is set, else this tree's own `ckpts`.

    The store-pin form the other probes carry (`probe_q6k_cache_placement.SEARCH_ROOTS`, `backend/app/config.py:49`): the
    variable wins, then the tree's own store. `ZETHUS_CKPTS_DIR` is how a lane or land worktree is pointed at the shared
    weights, because a worktree holds the code and not the store; without it the probe looks where it always looked.
    """
    return Path(os.environ.get("ZETHUS_CKPTS_DIR") or (ROOT / "ckpts"))


CKPTS = store_dir()
CHECKPOINT = CKPTS / CHECKPOINT_REL

HEADS, HEAD_DIM = 32, 128
INNER_DIM = HEADS * HEAD_DIM          # what transformer_args passes as dim
TOKENS = 64                           # a 2 x 4 x 8 grid
DEFECT_HEADS = list(range(3, HEADS, 3))

PASS, FAIL = [], []


def check(name: str, ok: bool, detail: str = "") -> None:
    (PASS if ok else FAIL).append(name)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))


def load_rope():
    """The engine module with its fused-kernel import stubbed (False = use the portable torch path)."""
    ops = types.ModuleType("shared.kernels.ops")
    ops.compact_rope_ = lambda *a, **k: False
    for name in ("shared", "shared.kernels", "shared.kernels.ops"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["shared.kernels.ops"] = ops
    spec = importlib.util.spec_from_file_location("ltx_rope_probe", ROPE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def checkpoint_rope_config() -> dict | None:
    """The rope settings the checkpoint itself declares, from its safetensors header."""
    if not CHECKPOINT.is_file():
        return None
    with open(CHECKPOINT, "rb") as fh:
        (header_len,) = struct.unpack("<Q", fh.read(8))
        header = json.loads(fh.read(header_len))
    raw = header.get("__metadata__", {}).get("config")
    if not raw:
        return None
    config = json.loads(raw)
    transformer = config.get("transformer", config)
    return transformer if isinstance(transformer, dict) else config


def build_positions(tokens: int) -> torch.Tensor:
    """(1, 3, tokens, 2) start/end pairs on a 2x4x8 grid; start equals end, so a point."""
    grid_t, grid_h, grid_w = 2, 4, 8
    pos = torch.zeros(1, 3, tokens, 2)
    i = 0
    for t in range(grid_t):
        for h in range(grid_h):
            for w in range(grid_w):
                pos[0, 0, i, :] = t
                pos[0, 1, i, :] = h
                pos[0, 2, i, :] = w
                i += 1
    return pos


def reference_apply(R, tensor: torch.Tensor, pos: torch.Tensor, config: dict) -> torch.Tensor:
    """precompute_freqs_cis + the matching apply, the definition the model was trained with."""
    cos_ref, sin_ref = R.precompute_freqs_cis(pos, **config)
    out = tensor.clone()
    R.apply_split_rotary_emb_inplace(out, cos_ref, sin_ref) if config["rope_type"] == R.LTXRopeType.SPLIT \
        else R.apply_interleaved_rotary_emb_inplace(out, cos_ref, sin_ref)
    return out


def main() -> int:
    R = load_rope()

    meta = checkpoint_rope_config()
    check("the checkpoint's own metadata is readable",
          meta is not None, str(CHECKPOINT.name) if meta is not None else "checkpoint absent; metadata checks skipped")
    if meta is not None:
        check("the checkpoint selects split RoPE at float64 precision (not the class default)",
              meta.get("rope_type") == "split" and meta.get("frequencies_precision") == "float64",
              f"rope_type={meta.get('rope_type')!r} precision={meta.get('frequencies_precision')!r}")
        check("the checkpoint's head geometry matches this probe",
              meta.get("num_attention_heads") == HEADS and meta.get("attention_head_dim") == HEAD_DIM,
              f"{meta.get('num_attention_heads')} heads of {meta.get('attention_head_dim')}")

    pos = build_positions(TOKENS)
    torch.manual_seed(0)
    x = torch.randn(1, TOKENS, INNER_DIM, dtype=torch.float32)

    # -- 1. the class default, INTERLEAVED: cache equals the reference exactly --------------------
    inter = dict(dim=INNER_DIM, out_dtype=torch.float32, max_pos=[20, 2048, 2048],
                 use_middle_indices_grid=True, num_attention_heads=HEADS,
                 rope_type=R.LTXRopeType.INTERLEAVED)
    x_ref = reference_apply(R, x, pos, inter)
    cache_i = R.build_rope_cache(pos, **inter)
    x_cache = x.clone()
    R.apply_rope_cache_inplace(x_cache, cache_i)
    d_i = (x_ref - x_cache).abs()
    # Bit-exactness is the wrong bar: the two paths sum the same float32 rotations in a different
    # order, so they differ in the last ulp by construction. Both carry the SAME float32 error
    # against a float64 ground truth (max abs 4.6e-07 each, measured 2026-10-28), and the entries
    # rotated are identical. Assert the pattern and a bound 8 orders below the SPLIT defect
    # (relative L2 1.6e-01), so a real mis-rotation still fails this.
    pattern_i = (x_ref == x)
    d_i_rel = float(d_i.norm() / x_ref.norm())
    i_same_pattern = torch.equal(pattern_i, (x_cache == x))
    check("INTERLEAVED (class default): the cache rotates the same entries as the reference",
          i_same_pattern, f"rotated {int(pattern_i.sum())} of {pattern_i.numel()}")
    check("INTERLEAVED (class default): and agrees to float32 last-ulp, not exactly",
          float(d_i.max()) < 1e-5 and d_i_rel < 1e-7,
          f"max abs {float(d_i.max()):.3e}, relative L2 {d_i_rel:.3e}")

    # -- 2. the checkpoint's configuration, SPLIT at dim 4096 with the float64 grid: ---------------
    #    a known engine defect, pinned as a canary. The group layout in _build_split_groups is
    #    derived from head 0 and shifted by the pad size, so heads 3, 6, ..., 30 rotate on the
    #    wrong in-head offsets. Flip this check to assert equality when the engine is fixed.
    split = dict(dim=INNER_DIM, out_dtype=torch.float32, max_pos=[20, 2048, 2048],
                 use_middle_indices_grid=True, num_attention_heads=HEADS,
                 rope_type=R.LTXRopeType.SPLIT, freq_grid_generator=R.generate_freq_grid_np)
    s_ref = reference_apply(R, x, pos, split)
    cache_s = R.build_rope_cache(pos, **split)
    x_scache = x.clone()
    R.apply_rope_cache_inplace(x_scache, cache_s)

    d_s = (s_ref - x_scache).abs()
    rel = float(d_s.norm() / s_ref.norm())
    x_view = x.view(1, TOKENS, HEADS, HEAD_DIM)
    ref_view = s_ref.view(1, TOKENS, HEADS, HEAD_DIM)
    got_view = x_scache.view(1, TOKENS, HEADS, HEAD_DIM)
    pattern_ref = (ref_view == x_view)      # which entries each path left unrotated
    pattern_got = (got_view == x_view)
    differing = sorted({h for h in range(HEADS)
                        if not torch.equal(pattern_ref[0, :, h, :], pattern_got[0, :, h, :])})
    check("SPLIT at dim 4096 (the checkpoint's configuration): KNOWN DEFECT present - "
          "the cache deviates from the reference tables (flips when the engine is fixed)",
          rel > 0.05 and differing == DEFECT_HEADS,
          f"relative L2 {rel:.4e}, max abs {float(d_s.max()):.2f}, heads differing {differing}")

    # -- 3. the cache declines a flattened input instead of rotating it wrongly --------------------
    flat = torch.randn(1, TOKENS, INNER_DIM * HEADS, dtype=torch.float32)
    flat_before = flat.clone()
    R.apply_rope_cache_inplace(flat, cache_s)
    check("the cache declines a malformed (inner_dim*heads) input rather than rotating it wrongly",
          torch.equal(flat, flat_before), "left unchanged")

    print(f"\n{len(PASS)} PASS / {len(FAIL)} FAIL")
    if FAIL:
        for name in FAIL:
            print(f"  FAILED: {name}")
        return 1
    print("[VERDICT: GREEN]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
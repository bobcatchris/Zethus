"""CPU-only probe: the cached LTX RoPE path reproduces the reference tables on the production configuration.

This probe exists because a live-run report (Cursor, msg-016) claimed the cached path leaves head entries
unrotated in heads 3, 6, ..., 30 and deviates by 14.4% relative L2. That claim concerns a *split* RoPE
comparison. The LTX transformer default, and the only configuration this tree loads, is INTERLEAVED
(``LTXModel`` defaults: rope_type=INTERLEAVED, double_precision_rope=False, use_middle_indices_grid=True),
and on that path the cache matches the reference table exactly. This probe pins that equality so a future
change to either path is caught.

The engine's RoPE module is loaded by file path with ``shared.kernels.ops`` stubbed, so no CUDA context is
opened and no model is built:

    python tools/ops/probe_ltx_rope.py
"""
from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ROPE_PATH = ROOT / "backend" / "engine" / "models" / "ltx2" / "ltx_core" / "model" / "transformer" / "rope.py"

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


def build_positions(tokens: int) -> torch.Tensor:
    """(1, 3, tokens, 2) start/end pairs on a 2x4x8 grid; start equals end, so a point."""
    grid_t, grid_h, grid_w = 2, 4, 8
    assert grid_t * grid_h * grid_w == tokens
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


def main() -> int:
    R = load_rope()
    tokens, heads, dim = 64, 32, 128

    check("the engine exposes the interleaved rope type (the path this tree loads)",
          R.LTXRopeType.INTERLEAVED is not None)

    pos = build_positions(tokens)
    config = dict(dim=dim, out_dtype=torch.float32, max_pos=[20, 2048, 2048],
                  use_middle_indices_grid=True, num_attention_heads=heads,
                  rope_type=R.LTXRopeType.INTERLEAVED)

    cos_ref, sin_ref = R.precompute_freqs_cis(pos, **config)
    cache = R.build_rope_cache(pos, **config)

    check("the cache reports the expected padding for this grid", cache.pad_size == 2, f"pad_size={cache.pad_size}")
    check("the cache covers every token and all three axes",
          cache.token_count == tokens and tuple(cache.rope_axes) == (0, 1, 2),
          f"tokens={cache.token_count} axes={tuple(cache.rope_axes)}")

    torch.manual_seed(0)
    x = torch.randn(heads, tokens, dim, dtype=torch.float32)

    x_ref = x.clone()                       # reference rotates one head slice at a time, batch of one
    for h in range(heads):
        one = x_ref[h].unsqueeze(0)
        R.apply_interleaved_rotary_emb_inplace(one, cos_ref, sin_ref)
        x_ref[h] = one[0]

    x_cache = x.clone()                     # cache takes the heads as its batch dimension
    R.apply_rope_cache_inplace(x_cache, cache)

    delta = (x_ref - x_cache).abs()
    rel = float(delta.norm() / x_ref.norm())
    check("cached RoPE equals the reference tables exactly (production configuration)",
          float(delta.max()) == 0.0 and rel == 0.0,
          f"max abs {float(delta.max()):.3e}, relative L2 {rel:.3e}")

    rotated_ref = int((x_ref != x).sum())
    rotated_cache = int((x_cache != x).sum())
    check("both paths rotate the same entries, so no head is skipped",
          rotated_ref == rotated_cache and rotated_ref > 0,
          f"reference {rotated_ref}, cache {rotated_cache} of {x.numel()}")
    unchanged_ref = (x_ref == x)
    unchanged_cache = (x_cache == x)
    check("the unrotated entries are the same set in both paths (padding, plus any token at an origin)",
          torch.equal(unchanged_ref, unchanged_cache),
          f"{int(unchanged_ref.sum())} unrotated of {x.numel()} in each")
    check("rotation covers the bulk of the tensor (only padding and origin tokens stay put)",
          rotated_ref / x.numel() > 0.95, f"{100.0 * rotated_ref / x.numel():.2f}% rotated")

    flat = torch.randn(1, tokens, heads * dim, dtype=torch.float32)
    flat_before = flat.clone()
    R.apply_rope_cache_inplace(flat, cache)
    check("the cache declines a flattened (heads*dim) input rather than rotating it wrongly",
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
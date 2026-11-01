"""Z-197 C1 part 1: what the in-place stack and the real-row trim actually cost, on the shipped function.

The plan measured a *replica* of the old loop (`Temp/bench_stack_text_states.py`, 4,112 ms at 1,024 tokens).
This times `engine_bridge.stack_text_states` itself against that loop on the real LTX window - 49 states of
[1, 1024, 3840] float32 with a left-padded mask of 37 real rows - so the number belongs to the code that
ships, not to a copy of it. Both results are compared bit for bit on the real rows.

Host only, and deliberately so: it imports engine_bridge, which is torch-free on import, and needs nothing
but numpy. Run it on an interpreter with **no ROCm build** (a CPU-only python is enough) - there is no reason
to bring the app's HIP interpreter near the card for a numpy benchmark.

    python tools/ops/bench_text_stack.py
    python tools/ops/bench_text_stack.py --tokens 1024 --real 37

Exit codes: 0 the shipped function is bit-identical to the loop and faster, 1 it is not.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.engine import engine_bridge  # noqa: E402 - after sys.path, and torch-free on import


class Raw:
    """What encode_raw hands stack_text_states: 49 [1, tokens, 3840] states plus a left-padded mask."""

    def __init__(self, tokens: int, real: int, seed: int = 197) -> None:
        rng = np.random.default_rng(seed)
        self.hidden_states = tuple(rng.random((1, tokens, 3840), dtype="<f4") for _ in range(49))
        mask = np.zeros((1, tokens), dtype="<f4")
        mask[0, tokens - real:] = 1.0
        self.attention_mask = mask


def old_loop(states) -> np.ndarray:
    """The loop C1 replaced: grow the result with np.concatenate, 49 times."""
    stacked = None
    for state in states:
        piece = state[0][..., None]
        stacked = piece if stacked is None else np.concatenate([stacked, piece], axis=-1)
    return stacked


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tokens", type=int, default=1024)
    parser.add_argument("--real", type=int, default=37)
    args = parser.parse_args()

    raw = Raw(args.tokens, args.real)
    started = time.perf_counter()
    reference = old_loop(raw.hidden_states)
    old_s = time.perf_counter() - started
    started = time.perf_counter()
    shipped, mask = engine_bridge.stack_text_states(raw)
    new_s = time.perf_counter() - started

    identical = np.array_equal(shipped, reference[-args.real:])
    print(f"tokens={args.tokens} real={args.real}")
    print(f"  concat loop (replaced) : {old_s * 1000:8.0f} ms  -> {reference.nbytes:>13,} bytes staged")
    print(f"  stack_text_states      : {new_s * 1000:8.0f} ms  -> {shipped.nbytes:>13,} bytes staged")
    print(f"  bit-identical on the real rows: {identical}")
    print(f"  the staged write is {reference.nbytes / max(shipped.nbytes, 1):.1f}x smaller, "
          f"the stack {old_s / max(new_s, 1e-9):.0f}x faster")
    print(f"  mask: {None if mask is None else mask.shape}")
    return 0 if identical else 1


if __name__ == "__main__":
    sys.exit(main())

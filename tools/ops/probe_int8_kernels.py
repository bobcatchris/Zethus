"""GPU probe: the engine's int8 backend is selected and an int8 ConvRot linear behaves.

Why it exists: the int8 checkpoints (LTX-2.5 transformer, text encoder, connectors) store their
scales as fp32. Without a selected kernel backend the engine falls back to a portable path that
multiplies in fp32 and returns fp32, which surfaced as a dtype mismatch in the LTX connector and
would be several times slower on the transformer. This probe fails loudly if that ever returns.

Checks, on the real device:
  1. backend resolved by ``engine_bridge`` is not the portable fallback;
  2. bf16 activations through an int8 ConvRot weight with fp32 scales return bf16;
  3. the output matches the dequantized reference (relative error) for 1, 32 and 256 rows;
  4. a 4096^3 GEMM clears a throughput floor (the fallback is an order of magnitude below it).

One GPU process at a time: stop the gateway first (``tools/ops/start_backend.ps1`` restarts it
afterwards). Run with the engine's interpreter:

    python tools/ops/probe_int8_kernels.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

MAX_REL_ERROR = 0.05     # dynamic int8 activation quantization on gaussian rows lands near 1 to 2 %
MIN_TOPS = 20.0          # the fast path measures 60+ on gfx1100; the fallback stays far below this

results: list[tuple[bool, str]] = []


def check(ok: bool, label: str, detail: str = "") -> None:
    results.append((ok, label))
    print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f"  -- {detail}" if detail else ""))


def main() -> int:
    import torch
    from app.engine import engine_bridge

    engine_bridge.prepare_environment()
    from shared.kernels import int8_backend
    from shared.qtypes import int8_convrot as convrot

    device = torch.device("cuda")
    print(f"device: {torch.cuda.get_device_name(0)} | kernels: {engine_bridge.kernels_in_use}")
    check(int8_backend._backend != "pytorch", "int8 backend is not the portable fallback",
          f"resolved '{int8_backend._backend}'")

    def make_weight(n: int, k: int):
        data = torch.randint(-127, 128, (n, k), dtype=torch.int8, device=device)
        scale = torch.rand(n, 1, dtype=torch.float32, device=device) * 0.02 + 0.005   # fp32, as stored
        weight = convrot.Int8ConvRotWeightTensor.create(
            convrot._QINT8_CONVROT_QTYPE, 0, data.size(), data.stride(), data, scale, None, False, torch.bfloat16)
        return weight, data, scale

    with torch.inference_mode():
        weight, data, scale = make_weight(512, 1024)
        dequantized = data.to(torch.float32) * scale
        for rows in (1, 32, 256):
            x = torch.randn(rows, 1024, dtype=torch.bfloat16, device=device)
            out = int8_backend.kitchen_linear(x, weight, None, convrot=True)
            reference = convrot._rotate_activation(x, 256).to(torch.float32) @ dequantized.T
            error = ((out.to(torch.float32) - reference).norm() / reference.norm()).item()
            check(out.dtype == torch.bfloat16, f"{rows:>3} rows: output dtype is bf16", str(out.dtype))
            check(error < MAX_REL_ERROR, f"{rows:>3} rows: matches the dequantized reference",
                  f"relative error {error:.4f}")

        big, _, _ = make_weight(4096, 4096)
        x = torch.randn(4096, 4096, dtype=torch.bfloat16, device=device)
        for _ in range(3):
            int8_backend.kitchen_linear(x, big, None, convrot=True)
        torch.cuda.synchronize()
        runs = 10
        start = time.perf_counter()
        for _ in range(runs):
            int8_backend.kitchen_linear(x, big, None, convrot=True)
        torch.cuda.synchronize()
        seconds = (time.perf_counter() - start) / runs
        tops = 2 * 4096 ** 3 / seconds / 1e12
        check(tops >= MIN_TOPS, f"4096^3 int8 GEMM throughput >= {MIN_TOPS:g} TOPS",
              f"{tops:.1f} TOPS ({seconds * 1000:.2f} ms)")

    failed = sum(1 for ok, _ in results if not ok)
    print(f"[VERDICT: {'GREEN' if failed == 0 else 'RED'}]")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

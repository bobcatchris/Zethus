#!/usr/bin/env python3
"""What the engine's int8 linear does to an activation, recorded on the card as the product runs it (Z-148, W8A8).

The legacy engine computes every FastH3 linear as W8A8, not as the bfloat16 product of a dequantized weight: the activation is rotated by the
ConvRot Hadamard of group 256 and quantized to int8 with one scale per row (Comfy Kitchen's fused `_rotate_quant_int8`), the int8 product is
accumulated exactly in int32 (the Argon v2 WMMA kernel of backend/app/kernels/src/gemm_argon_v2.hip), and the epilogue is
bf16((float(acc) * row_scale) * column_scale). This script runs exactly those two product functions on fixed inputs and writes what they
returned, so the native operations that replace them (ROTATE_QUANT_INT8 and DEQUANT_ACC of ABI 1.9) are held to them bit for bit.

Output (safetensors, all CPU tensors):

  x_<K>        bf16 [rows, K]   the activations fed to the quantizer (K = 5376, 7168, 14336: the widths FastH3's linears take)
  q_<K>        int8 [rows, K]   what the quantizer returned
  xs_<K>       f32  [rows]      the row scales it returned
  gemm_q, gemm_w   int8 [m, k], [n, k]   the product's operands;  gemm_xs f32 [m], gemm_ws f32 [n];  gemm_out bf16 [m, n]  its result
  big_x_<K>, big_q_<K>, big_xs_<K>      (with --big ROWS) a larger set of the same, for matching rates on real-sized data

Run under the GPU lease with the ROCm interpreter (native/tools/gateway_session/h3_quant_probe.ps1 does both).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
os.environ.setdefault("TEMP", str(ROOT / "Temp"))
os.environ.setdefault("TMP", os.environ["TEMP"])
os.environ.setdefault("TMPDIR", os.environ["TEMP"])

WIDTHS = (5376, 7168, 14336)


def rows_for(torch, width: int, rows: int, seed: int):
    """Activations the way a transformer's hidden states look: mostly Gaussian, with rows that are scaled, heavy tailed, outlier-ridden,
    zero, constant, tiny, or mixed in sign. The first eight rows are always these eight cases, so a small file covers every one."""
    gen = torch.Generator().manual_seed(seed + width)
    x = torch.randn(rows, width, generator=gen) * torch.rand(rows, 1, generator=gen).mul(3.0).exp()
    cases = torch.empty(8, width)
    cases[0] = torch.randn(width, generator=gen)
    cases[1] = torch.randn(width, generator=gen) * 50.0
    cases[2] = torch.tan((torch.rand(width, generator=gen) - 0.5) * 3.0)  # heavy tails
    cases[3] = torch.randn(width, generator=gen)
    for index in torch.randint(0, width, (3,), generator=gen).tolist():
        cases[3, index] = 200.0 * (1 if index % 2 == 0 else -1)  # sparse massive activations
    cases[4] = 0.0
    cases[5] = 1.0
    cases[6] = torch.randn(width, generator=gen) * 1e-3
    cases[7] = torch.randn(width, generator=gen) * 4.0 + 7.0 * torch.sign(torch.randn(width, generator=gen))
    x[: min(8, rows)] = cases[: min(8, rows)]
    return x.to(torch.bfloat16)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(ROOT / "native" / "tests" / "data" / "h3_w8a8_golden.safetensors"))
    parser.add_argument("--rows", type=int, default=8, help="rows of the committed-size file (the first eight are the fixed cases)")
    parser.add_argument("--big", type=int, default=0, help="also record this many rows per width, for matching rates")
    parser.add_argument("--big-out", default=str(ROOT / "Temp" / "golden" / "h3_w8a8_big.safetensors"))
    parser.add_argument("--seed", type=int, default=20261030)
    args = parser.parse_args()

    import torch
    from safetensors.torch import save_file
    from comfy_kitchen.backends import hip as kitchen

    device = torch.device("cuda:0")
    print(f"[probe] {torch.cuda.get_device_name(0)}  torch {torch.__version__}  hip {torch.version.hip}", flush=True)

    def quantize(x_cpu):
        x = x_cpu.to(device).contiguous()
        q, xs = kitchen._rotate_quant_int8(x, 256)
        torch.cuda.synchronize()
        return q.cpu().contiguous(), xs.reshape(-1).cpu().contiguous()

    small: dict = {}
    for width in WIDTHS:
        x = rows_for(torch, width, args.rows, args.seed)
        q, xs = quantize(x)
        small[f"x_{width}"], small[f"q_{width}"], small[f"xs_{width}"] = x, q, xs
        print(f"[probe] K={width}: q {tuple(q.shape)} {q.dtype}, scales {tuple(xs.shape)} {xs.dtype}, |q|max {int(q.abs().max())}", flush=True)

    # the product: the Argon v2 kernel as the engine's _argon_linear calls it (gemm_argon_v2(q, w, out, xs, ws, m, n, k, 44))
    from app.kernels import native_module

    wmma = native_module("wmma")
    if wmma is None or not hasattr(wmma, "gemm_argon_v2"):
        print("[probe] the wmma extension (backend/app/kernels/zethus_wmma.pyd) is not loadable: no product golden", flush=True)
    else:
        gen = torch.Generator().manual_seed(args.seed + 1)
        m, n, k = 128, 128, 1024
        xq = torch.randint(-127, 128, (m, k), generator=gen, dtype=torch.int8)
        xq[0] = 127
        xq[1] = -127
        wq = torch.randint(-127, 128, (n, k), generator=gen, dtype=torch.int8)
        xs = torch.rand(m, generator=gen) * 0.02 + 1e-4
        ws = torch.rand(n, generator=gen) * 0.02 + 1e-4
        out = torch.empty((m, n), dtype=torch.bfloat16, device=device)
        xq_d, wq_d, xs_d, ws_d = (t.to(device) for t in (xq, wq, xs, ws))
        wmma.gemm_argon_v2(xq_d.data_ptr(), wq_d.data_ptr(), out.data_ptr(), xs_d.data_ptr(), ws_d.data_ptr(), m, n, k, 44)
        torch.cuda.synchronize()
        small.update({"gemm_q": xq, "gemm_w": wq, "gemm_xs": xs, "gemm_ws": ws, "gemm_out": out.cpu().contiguous()})
        print(f"[probe] product golden: m={m} n={n} k={k}", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta = {"schema": "zethus-h3-w8a8-golden/1", "widths": json.dumps(list(WIDTHS)), "rows": str(args.rows), "seed": str(args.seed),
            "quantizer": "comfy_kitchen.backends.hip._rotate_quant_int8(x, 256)", "product": "gemm_argon_v2(q, w, out, xs, ws, m, n, k, 44)",
            "torch": torch.__version__}
    save_file(small, str(out_path), metadata=meta)
    print(f"[probe] wrote {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)", flush=True)

    if args.big > 0:
        big: dict = {}
        for width in WIDTHS:
            x = rows_for(torch, width, args.big, args.seed + 7)
            q, xs = quantize(x)
            big[f"big_x_{width}"], big[f"big_q_{width}"], big[f"big_xs_{width}"] = x, q, xs
        big_path = Path(args.big_out)
        big_path.parent.mkdir(parents=True, exist_ok=True)
        save_file(big, str(big_path), metadata=meta)
        print(f"[probe] wrote {big_path} ({big_path.stat().st_size / 1e6:.1f} MB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

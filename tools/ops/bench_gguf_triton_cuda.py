#!/usr/bin/env python3
"""ON THE CARD: the Q4_K / Q6_K Triton kernels on a CUDA build -- correctness on real Prompt+ tensors, then a launch-shape sweep and the speed against the
dense path the CUDA cell uses today.

This is the script the CPU probe (probe_gguf_triton.py) could not be: it needs the card. Run it under the lane's lease, never by hand:

    python3 $S/bin/gpu_run.py --task gguf_triton_cuda --timeout-min 20 --min-free-mib 3072 -- \\
        $S/venv-cuda/bin/python tools/ops/bench_gguf_triton_cuda.py --out outputs/receipts/<name>.json

What it does (about 1.5 GB of the card at most; the 9B model's tensors are read from the GGUF file, never the whole model):

  1. identifies the card (name, capability, free memory) and refuses anything but an sm_120-class device unless ``--any-card``;
  2. dispatch on the real build: with WGP_Q4K_TRITON unset (the default, CUDA_DEFAULT_ON) a flagged weight is served and an unflagged one is not, with =0 nothing is
     served, with =1 as with it unset (the CPU probe simulated this);
  3. correctness against the engine's own dense dequantiser and the exact (float64) product, on real tensors: dequantised weights (the card rounds to nearest
     even and may fuse a multiply-add; the exact-equal fraction and the worst difference in ulps are recorded), GEMV for 1..8 rows, the prefill linear for
     9 and 64 rows, embedding rows;
  4. a sweep of launch shapes for the decode GEMV on the model's real shapes, timed in eager mode (what the model does: one Python launch per projection) and
     replayed from a CUDA graph (the device time), as effective GB/s of packed weights, against two dense baselines: cuBLAS on a resident dense weight, and the
     dequantise-then-GEMM the CUDA cell does per call today;
  5. recommends the launch shape per kernel (lowest geometric-mean device time across the shapes) next to the one in the source.

It writes a JSON receipt and prints the same tables. It claims nothing by itself: numbers only. A pass here is operator_verified for these kernels on this card; the
Prompt+ stage measurement (shakedown.py pplus_text / pplus_image, the Studio's own endpoint) is what says the stage got faster.

Exit: 0 every correctness check passed, 1 one failed, 2 not a usable card.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ["WGP_Q4K_TRITON"] = os.environ.get("WGP_Q4K_TRITON", "1")       # this script exists to run the kernels; the dispatch leg flips it itself
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "backend" / "engine"))

CHECKS = {"pass": 0, "fail": 0}
FAILED: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    CHECKS["pass" if ok else "fail"] += 1
    if not ok:
        FAILED.append(name)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))


def ulps(torch, got, ref64, bits: int):
    """Worst error of `got` against the exact `ref64` in units of the output type's ulp at the value (+ the fp32 accumulation's own slack)."""
    err = (got.double() - ref64).abs()
    return float((err / (ref64.abs() * 2.0 ** -bits + 1e-30)).max())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    ap.add_argument("--gguf", default="")
    ap.add_argument("--any-card", action="store_true", help="run on a card that is not sm_120 (the numbers then say nothing about the 5000 series)")
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--quick", action="store_true", help="fewer iterations and shapes (a smoke run of the script itself)")
    ap.add_argument("--dry-run", action="store_true", help="CPU only, Triton's interpreter, tiny row counts: runs the script's own logic with no card (numbers mean nothing; "
                                                            "the interpreter rounds toward zero, so the equality checks are expected to differ)")
    args = ap.parse_args()
    dry = args.dry_run
    if dry:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ["TRITON_INTERPRET"] = "1"                   # before triton is imported

    import numpy as np
    import torch
    import triton
    if dry:
        from triton.runtime import interpreter as itp
        load0, store0 = itp.InterpreterBuilder.create_masked_load, itp.InterpreterBuilder.create_masked_store
        as_bool = lambda m: m if m.data.dtype == np.bool_ else itp.TensorHandle(m.data != 0, itp.tl.int1)
        itp.InterpreterBuilder.create_masked_load = lambda self, p, m, o, c, v: load0(self, p, as_bool(m), o, c, v)
        itp.InterpreterBuilder.create_masked_store = lambda self, p, val, m, c: store0(self, p, val, as_bool(m), c)
        dev, cap = torch.device("cpu"), (12, 0)
        info = {"device": "CPU (dry run, Triton interpreter)", "capability": [12, 0], "torch": torch.__version__, "cuda": torch.version.cuda, "triton": triton.__version__,
                "hip": torch.version.hip, "dry_run": True}
    else:
        if not torch.cuda.is_available():
            print("[STOP] no CUDA device is visible: this script runs under gpu_run.py's lease")
            return 2
        dev = torch.device("cuda", 0)
        cap = torch.cuda.get_device_capability(0)
        props = torch.cuda.get_device_properties(0)
        free, total = torch.cuda.mem_get_info(0)
        info = {"device": props.name, "capability": list(cap), "total_mib": total >> 20, "free_mib_at_start": free >> 20, "sm_count": props.multi_processor_count,
                "torch": torch.__version__, "cuda": torch.version.cuda, "triton": triton.__version__, "hip": torch.version.hip}
    print(json.dumps(info))
    if cap != (12, 0) and not args.any_card:
        print(f"[STOP] this card is capability {cap}; the work is for sm_120 (pass --any-card to measure anyway)")
        return 2
    if torch.version.hip is not None:
        print("[STOP] a HIP build: this is the CUDA script")
        return 2

    from shared.kernels import q4k_triton, q6k_triton
    from shared.qtypes import gguf as qg
    import gguf as gguf_pkg
    Q4, Q6 = qg._quantization_type(12), qg._quantization_type(14)

    path = Path(args.gguf) if args.gguf else next(iter(sorted((Path(os.environ.get("ZETHUS_CKPTS_DIR", "/home/chris/zethus-ckpts")) / "encoders").glob("Qwen3_5_9B_Abliterated/*Q4_K_M.gguf"))), None)
    if path is None or not path.is_file():
        print("[STOP] the Prompt+ GGUF is not installed (pass --gguf)")
        return 2
    reader = gguf_pkg.GGUFReader(str(path))
    by_shape: dict[tuple[str, int, int], object] = {}
    for t in reader.tensors:
        if t.tensor_type.name in ("Q4_K", "Q6_K") and len(t.shape) == 2:
            by_shape.setdefault((t.tensor_type.name, int(t.shape[1]), int(t.shape[0])), t)           # (type, N rows, K columns)

    def raw_of(t, rows: int | None = None):
        if dry:
            rows = 16 if rows is None else min(rows, 16)
        data = np.ascontiguousarray(t.data if rows is None else t.data[:rows]).reshape(t.data.shape[0] if rows is None else rows, -1)
        return torch.from_numpy(data).contiguous().to(dev)

    def find(qname: str, n: int, k: int):
        t = by_shape.get((qname, n, k))
        return t

    shapes_q4 = [(4096, 4096), (12288, 4096), (4096, 12288), (4096, 8192)]          # (N, K): attention, FFN gate/up, FFN down, a wide input
    shapes_q6 = [(8192, 4096), (4096, 12288), (1024, 4096), (65536, 4096)]            # the last is a slice of the 248,320-row output head
    if args.quick:
        shapes_q4, shapes_q6 = shapes_q4[:2], shapes_q6[:2]
    iters = 40 if args.quick else args.iters
    if dry:
        iters = 1
    bf16 = torch.bfloat16
    torch.manual_seed(1234)
    report = {"card": info, "gguf": path.name, "checks": [], "sweep": {}}

    # ---- 2. dispatch on the real build -----------------------------------------------------------------------------------------------
    t4 = find("Q4_K", 4096, 4096)
    if t4 is not None and not dry:
        raw = raw_of(t4, 64)
        w = types.SimpleNamespace(_tensor_type=Q4, _tensor_shape=(64, 4096), _data=raw, _gguf_default_dtype=bf16)
        x = torch.randn(2, 4096, device=dev, dtype=bf16)
        env0 = os.environ.get("WGP_Q4K_TRITON")
        try:
            os.environ.pop("WGP_Q4K_TRITON", None)
            out = qg._q4k_triton_linear(w, x, None, flagged=True)
            check("dispatch: WGP_Q4K_TRITON unset -> a flagged weight is served on CUDA (the default), bf16, shape (2, 64)", out is not None and out.dtype == bf16 and tuple(out.shape) == (2, 64))
            check("dispatch: WGP_Q4K_TRITON unset -> an unflagged weight is not served", qg._q4k_triton_linear(w, x, None) is None)
            os.environ["WGP_Q4K_TRITON"] = "0"
            check("dispatch: WGP_Q4K_TRITON=0 -> a flagged weight is not served (the kill switch)", qg._q4k_triton_linear(w, x, None, flagged=True) is None)
            os.environ["WGP_Q4K_TRITON"] = "1"
            check("dispatch: WGP_Q4K_TRITON=1 -> an unflagged weight is not served", qg._q4k_triton_linear(w, x, None) is None)
            out = qg._q4k_triton_linear(w, x, None, flagged=True)
            check("dispatch: WGP_Q4K_TRITON=1 -> a flagged weight is served, bf16, shape (2, 64)", out is not None and out.dtype == bf16 and tuple(out.shape) == (2, 64))
        finally:
            if env0 is None:
                os.environ.pop("WGP_Q4K_TRITON", None)
            else:
                os.environ["WGP_Q4K_TRITON"] = env0
        del raw, w, x

    # ---- 3. correctness on real tensors ----------------------------------------------------------------------------------------------
    def dense_cpu(raw_cpu, qt, n, k, dtype):
        return qg._gguf_dequantize_tensor(raw_cpu, qt, (n, k), dtype=dtype)

    for qname, module, qt, cases in (("Q4_K", q4k_triton, Q4, [(4096, 4096), (4096, 12288)]), ("Q6_K", q6k_triton, Q6, [(8192, 4096), (4096, 12288)])):
        for (n, k) in cases:
            t = find(qname, n, k)
            if t is None:
                print(f"[SKIP] no {qname} tensor of {n}x{k} in this GGUF")
                continue
            rows = min(n, 16 if dry else 1024)                       # a slice of rows: the kernels act per row, the reference is computed on the CPU
            raw = raw_of(t, rows)
            raw_cpu = raw.cpu()
            tag = f"{qname} {rows}x{k}"
            # dequantise: the card's bf16 value against the engine's dense dequantiser (nearest even)
            got = module.dequantize(raw, rows, k, bf16).cpu()
            ref = dense_cpu(raw_cpu, qt, rows, k, bf16)
            equal = float((got == ref).double().mean())
            worst = float(((got.double() - ref.double()).abs() / (ref.double().abs() * 2.0 ** -7 + 1e-30)).max())
            check(f"{tag}: dequantised weights equal the engine's dense dequantiser (exact-equal fraction {equal:.6f}, worst {worst:.2f} bf16 ulp; fused multiply-add may flip a few)",
                  equal > 0.999 and worst <= 1.01)
            report["checks"].append({"name": f"dequant {tag}", "exact_equal_fraction": equal, "worst_ulp": worst})
            w32 = dense_cpu(raw_cpu, qt, rows, k, torch.float32).double()
            w_gemv = (dense_cpu(raw_cpu, qt, rows, k, bf16).double() if qname == "Q4_K" else w32)      # Q4_K rounds each weight to the layer dtype, Q6_K multiplies the fp32 weight
            for m in (1, 2, 4, 8):
                x = (torch.randn(m, k) * 0.5).to(bf16)
                out = module.gemv(x.to(dev), raw, rows, weight_dtype=bf16).cpu()
                exact = x.double() @ w_gemv.T
                l1 = x.double().abs() @ w_gemv.abs().T
                err = (out.double() - exact).abs()
                bound = exact.abs() * 2.0 ** -7 * 1.05 + l1 * 2e-5 + 1e-30
                check(f"{tag}: GEMV {m} row(s) within one bf16 ulp of the exact product (worst {float((err / bound).max()):.2f} of the bound)", bool((err <= bound).all()))
            for m in (9, 64):                                        # the dequantise + GEMM side of the switch
                x = (torch.randn(m, k) * 0.5).to(bf16)
                out = module.linear(x.to(dev), raw, rows, weight_dtype=bf16).cpu()
                w_rounded = dense_cpu(raw_cpu, qt, rows, k, bf16).double()
                exact = x.double() @ w_rounded.T
                rel = float(((out.double() - exact).norm() / exact.norm()))
                check(f"{tag}: linear() on {m} rows (dequantise + cuBLAS GEMM) relative L2 error {rel:.2e} against the exact product", rel < 1e-2)
            ids = torch.tensor([0, rows - 1, rows // 2, 7, 7], dtype=torch.int64)
            if qname == "Q4_K":
                emb = module.embedding(ids.to(dev), raw, rows, k, bf16).cpu()
                table = dense_cpu(raw_cpu, qt, rows, k, bf16)
                check(f"{tag}: embedding rows equal the dense rows", bool((emb == table[ids]).double().mean() > 0.999))
            del raw, raw_cpu, got, ref
            torch.cuda.empty_cache() if not dry else None

    # ---- 4. launch-shape sweep and the dense baselines -------------------------------------------------------------------------------
    def eager_us(fn):
        if dry:
            fn()
            return 1.0
        for _ in range(10):
            fn()
        torch.cuda.synchronize()
        runs = []
        for _ in range(3):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(iters):
                fn()
            end.record()
            torch.cuda.synchronize()
            runs.append(start.elapsed_time(end) * 1000.0 / iters)
        return statistics.median(runs)

    def graph_us(fn):
        if dry:
            return None
        try:
            for _ in range(3):
                fn()
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for _ in range(10):
                    fn()
            for _ in range(3):
                graph.replay()
            torch.cuda.synchronize()
            runs = []
            for _ in range(5):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(max(iters // 10, 4)):
                    graph.replay()
                end.record()
                torch.cuda.synchronize()
                runs.append(start.elapsed_time(end) * 1000.0 / (10 * max(iters // 10, 4)))
            return statistics.median(runs)
        except Exception as exc:                                     # a graph that cannot be captured is a finding, not a failure of the numbers
            print(f"  (graph capture failed: {type(exc).__name__}: {str(exc)[:100]})")
            return None

    q4_configs = [(4, 2, 1), (4, 2, 2), (4, 4, 1), (4, 4, 2), (4, 1, 1), (8, 2, 1), (8, 4, 1), (8, 2, 2)]              # (rows per program, warps, super-blocks per iteration)
    q6_configs = [(4, 2), (4, 4), (8, 2), (8, 4), (16, 4)]                                                              # (rows per program, warps)
    if args.quick:
        q4_configs, q6_configs = q4_configs[:3], q6_configs[:2]
    default_q4 = q4k_triton._gemv_defaults(4096)
    sweeps = {"Q4_K": {"configs": q4_configs, "shapes": shapes_q4, "module": q4k_triton, "qt": Q4, "default": tuple(default_q4)},
              "Q6_K": {"configs": q6_configs, "shapes": shapes_q6, "module": q6k_triton, "qt": Q6, "default": (q6k_triton._gemv_rows(65536), q6k_triton._gemv_warps())}}
    for qname, spec in sweeps.items():
        module, qt = spec["module"], spec["qt"]
        table: dict[str, dict] = {}
        per_config: dict[tuple, list[float]] = {c: [] for c in spec["configs"]}
        print(f"\n== {qname} decode GEMV (1 row): launch-shape sweep ==")
        for (n, k) in spec["shapes"]:
            t = find(qname, n, k) or find(qname, min(n, 8192), k)
            if t is None:
                # a slice of a bigger tensor of the same K and type
                cands = [s for s in by_shape if s[0] == qname and s[2] == k]
                if not cands:
                    print(f"[SKIP] no {qname} tensor with {k} columns")
                    continue
                t = by_shape[max(cands, key=lambda s: s[1])]
            raw = raw_of(t, min(n, int(t.data.shape[0])))
            rows = raw.shape[0]
            packed_bytes = raw.numel()
            x = torch.randn(1, k, device=dev, dtype=bf16)
            label = f"{rows}x{k}"
            entry = {"packed_mb": packed_bytes / 1e6, "configs": {}}
            for cfg in spec["configs"]:
                if qname == "Q4_K":
                    fn = lambda cfg=cfg, x=x, raw=raw, rows=rows: module.gemv(x, raw, rows, bn=cfg[0], num_warps=cfg[1], unroll=cfg[2], weight_dtype=bf16)
                else:
                    fn = lambda cfg=cfg, x=x, raw=raw, rows=rows: module.gemv(x, raw, rows, bn=cfg[0], num_warps=cfg[1], weight_dtype=bf16)
                try:
                    e_us, g_us = eager_us(fn), graph_us(fn)
                except Exception as exc:
                    entry["configs"][str(cfg)] = {"error": f"{type(exc).__name__}: {str(exc)[:120]}"}
                    print(f"  {label} {cfg}: FAILED {type(exc).__name__}: {str(exc)[:100]}")
                    continue
                device_us = g_us if g_us is not None else e_us
                per_config[cfg].append(device_us)
                entry["configs"][str(cfg)] = {"eager_us": round(e_us, 1), "graph_us": None if g_us is None else round(g_us, 1),
                                              "gbps": round(packed_bytes / (device_us * 1e-6) / 1e9, 1)}
                print(f"  {label:>11} cfg={str(cfg):>10}: eager {e_us:7.1f} us, graph {('%7.1f' % g_us) if g_us else '    n/a'} us, {packed_bytes / (device_us * 1e-6) / 1e9:6.1f} GB/s")
            # dense baselines for the same weight
            w_dense = module.dequantize(raw, rows, k, bf16)
            base_dense = lambda x=x, w_dense=w_dense: torch.nn.functional.linear(x, w_dense)
            base_today = lambda x=x, raw=raw, rows=rows, k=k: torch.nn.functional.linear(x, qg._gguf_dequantize_tensor(raw, qt, (rows, k), dtype=bf16))
            entry["dense_resident_cublas_us"] = round(graph_us(base_dense) or eager_us(base_dense), 1)
            entry["dequantise_then_gemm_today_us"] = round(eager_us(base_today), 1)
            print(f"  {label:>11} dense resident (cuBLAS): {entry['dense_resident_cublas_us']} us   dequantise + GEMM per call (today's CUDA path): {entry['dequantise_then_gemm_today_us']} us")
            table[label] = entry
            del raw, w_dense, x
            torch.cuda.empty_cache() if not dry else None
        geomean = {c: math.exp(statistics.fmean(math.log(v) for v in vals)) for c, vals in per_config.items() if len(vals) == len(spec["shapes"])}
        best = min(geomean, key=geomean.get) if geomean else None
        report["sweep"][qname] = {"shapes": table, "geomean_device_us": {str(c): round(v, 1) for c, v in geomean.items()}, "best": best, "source_default": spec["default"]}
        print("  geometric-mean device time per config: " + ", ".join(f"{c}={v:.1f}" for c, v in sorted(geomean.items(), key=lambda kv: kv[1])))
        print(f"  RECOMMENDED {qname} launch shape: {best}   (source default: {spec['default']})")

    report["peak_alloc_mib"] = 0 if dry else torch.cuda.max_memory_allocated() >> 20
    report["passed"], report["failed"] = CHECKS["pass"], CHECKS["fail"]
    report["failed_checks"] = FAILED
    print(f"\n{CHECKS['pass']} passed, {CHECKS['fail']} failed; peak allocation {report['peak_alloc_mib']} MiB; {time.strftime('%H:%M:%S')}")
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, default=str))
        print(f"receipt: {out}")
    if dry:
        print("dry run: the script ran to the end on the CPU; its numbers are the interpreter's and mean nothing")
        return 0
    return 1 if CHECKS["fail"] else 0


if __name__ == "__main__":
    sys.exit(main())

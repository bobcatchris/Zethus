#!/usr/bin/env python3
"""The Q4_K / Q6_K Triton kernels on a CUDA build (Prompt+ speed), checked on the CPU with no card.

The kernels are plain Triton. Until now only a HIP build ran them (``torch.version.hip`` gated four places); the NVIDIA cell serves GGUF weights by
dequantising a dense copy per call (3.4 tokens per second for the 9B Prompt+ model). This probe holds the change that lets a CUDA build run them, as far
as a CPU can:

  A. the vendor decision, ``q4k_triton.vendor_enabled``: HIP on unless WGP_Q4K_TRITON=0 (as before), CUDA on unless WGP_Q4K_TRITON=0 as well
     (``CUDA_DEFAULT_ON`` is True since the card measured the kernels; WGP_Q4K_TRITON=1 still forces it on when the default is turned off), neither
     build never;
  B. the dispatch (``gguf._q4k_triton_weight/linear/embedding``) under simulated builds: a CUDA build serves only the modules the enhancer flagged
     (``_q4k_fast``), a HIP build serves every Q4_K/Q6_K weight as it always did, the kill switches work, a kernel failure falls back and disables;
  C. the kernels' values under the Triton interpreter (TRITON_INTERPRET=1, numpy on the CPU) against the engine's own dense dequantiser: dequantised
     weights equal it bit for bit; GEMV and the prefill linear land within one bf16/fp16 ulp of the exact (float64) product; embedding rows equal it
     (the interpreter converts float32 to bfloat16 by truncation, the card rounds to nearest even; the references truncate too, see interp_round);
  D. the same on real tensors read from the Prompt+ GGUF (rows of an attention projection, the Q6_K output head, the Q4_K embedding table);
  E. every kernel compiles for sm_120 without a device (triton.compile for a named target, ptxas from Triton's own bundle): no stack frame, no spill, at
     most 255 registers, and the CUDA default launch shapes are the ones the card's own sweep chose (Q4_K GEMV 8 rows x 2 warps x unroll 2, Q6_K GEMV 4 rows x
     2 warps; receipt 20261105-160654). The sweep did not pick the shapes with the most resident warps: the Q4_K default compiles to 251 registers and keeps 8 warps
     of the SM's 48 resident, and it beat every 12-warp shape, because the loads in flight per warp matter more than the warps. So the shape is pinned, and the
     residency is printed, not judged. This found that the Q6_K embedding kernel did not compile at all (a scalar pointer under a block mask, and an integer
     index into a tensor).

What this does not show: a number from a card. Speed, the card's own numerics (fused multiply-add), VRAM and the shared-memory guard need the card:
tools/ops/bench_gguf_triton_cuda.py is the script for it. The interpreter is not a compiler; section E is the compile and section C is the arithmetic.

Needs torch + triton + gguf (the venv-cuda interpreter works with no card visible). Real tensors need the Prompt+ GGUF under ZETHUS_CKPTS_DIR.
Not part of ci_check (it needs torch and Triton). About a minute of one core.

Run:  CUDA_VISIBLE_DEVICES= python tools/ops/probe_gguf_triton.py
Exit: 0 every check passed (or skipped for a missing dependency, said so), 1 one failed.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SELF = Path(__file__).resolve()
COMPILE_MODE = "--compile" in sys.argv

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
if not COMPILE_MODE:
    os.environ["TRITON_INTERPRET"] = "1"          # before triton is imported: its decorators then interpret on the CPU
else:
    os.environ.pop("TRITON_INTERPRET", None)      # the compile child is the compiler, not the interpreter
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("TRITON_CACHE_DIR", str(Path(os.environ.get("TMPDIR", "/tmp")) / "zethus-gguf-triton-cache"))
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "backend" / "engine"))

CHECKS = {"pass": 0, "fail": 0}


def check(name: str, ok: bool, detail: str = "") -> None:
    CHECKS["pass" if ok else "fail"] += 1
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail and not ok else ""))


def skip(why: str) -> None:
    print(f"[SKIP] {why}")


# ---------------------------------------------------------------------------------------------------------------------------------------
# E. compile for sm_120 (runs in a child without the interpreter)
# ---------------------------------------------------------------------------------------------------------------------------------------
SM120_REGS, SM120_MAX_WARPS_PER_SM, SM120_MAX_CTAS_PER_SM = 65536, 48, 24


def occupancy_warps(regs: int, warps: int) -> int:
    """Resident warps per SM on sm_120 for a block of `warps` warps at `regs` registers per thread (registers are granted per warp in units of 256)."""
    per_warp = ((regs * 32 + 255) // 256) * 256
    blocks = min(SM120_REGS // (per_warp * warps), SM120_MAX_WARPS_PER_SM // warps, SM120_MAX_CTAS_PER_SM)
    return blocks * warps


def compile_child() -> int:
    import re
    import tempfile
    import triton
    import triton.language as tl
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from shared.kernels import q4k_triton, q6k_triton

    target = GPUTarget("cuda", 120, 32)
    bin_dir = Path(triton.__file__).parent / "backends" / "nvidia" / "bin"

    def usage(cubin: bytes):
        with tempfile.NamedTemporaryFile(suffix=".cubin", delete=False) as handle:
            handle.write(cubin)
            name = handle.name
        try:
            out = subprocess.run([str(bin_dir / "cuobjdump"), "--dump-resource-usage", name], capture_output=True, text=True).stdout
        finally:
            os.unlink(name)
        found = re.search(r"REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)", out)
        return [int(v) for v in found.groups()] if found else None

    gemv_sig = {"x": "*bf16", "raw": "*u8", "bias": "*bf16", "y": "*bf16", "N": "i32", "KB": "i32", "sxm": "i32", "sym": "i32"}
    deq_sig = {"raw": "*u8", "out": "*bf16", "N": "i32", "KB": "i32", "BN": "constexpr"}
    emb4_sig = {"ids": "*i64", "raw": "*u8", "out": "*bf16", "num_rows": "i32", "KB": "i32", "BN": "constexpr"}
    bn, warps, unroll = q4k_triton._gemv_defaults(4096)
    q6_bn = q6k_triton._gemv_rows(248320)            # the LM head's width: the widest output a GEMV serves
    q6_warps = q6k_triton._gemv_warps()
    cases = {
        "q4k_gemv_bf16_round": (q4k_triton._gemv_kernel, {**gemv_sig, "BN": "constexpr", "HAS_BIAS": "constexpr", "ROUND": "constexpr", "WDT": "constexpr", "UNROLL": "constexpr"},
                                {"BN": bn, "HAS_BIAS": False, "ROUND": True, "WDT": tl.bfloat16, "UNROLL": unroll}, warps),
        "q4k_gemv_fp16_bias": (q4k_triton._gemv_kernel, {**gemv_sig, "x": "*fp16", "bias": "*fp16", "y": "*fp16", "BN": "constexpr", "HAS_BIAS": "constexpr", "ROUND": "constexpr", "WDT": "constexpr", "UNROLL": "constexpr"},
                               {"BN": bn, "HAS_BIAS": True, "ROUND": True, "WDT": tl.float16, "UNROLL": unroll}, warps),
        "q4k_dequant": (q4k_triton._dequant_kernel, deq_sig, {"BN": 8}, 4),
        "q4k_embed": (q4k_triton._embed_kernel, emb4_sig, {"BN": 2}, 1),
        "q6k_gemv_bf16": (q6k_triton._gemv_q6k_kernel, {**gemv_sig, "BN": "constexpr", "HAS_BIAS": "constexpr"}, {"BN": q6_bn, "HAS_BIAS": False}, q6_warps),
        "q6k_gemv_fp16_bias": (q6k_triton._gemv_q6k_kernel, {**gemv_sig, "x": "*fp16", "bias": "*fp16", "y": "*fp16", "BN": "constexpr", "HAS_BIAS": "constexpr"}, {"BN": q6_bn, "HAS_BIAS": True}, q6_warps),
        "q6k_dequant": (q6k_triton._dequant_q6k_kernel, deq_sig, {"BN": 8}, 4),
        "q6k_embed": (q6k_triton._embed_q6k_kernel, emb4_sig, {"BN": 2}, 2),
    }
    import torch
    result = {"hip": bool(torch.version.hip), "defaults": {"q4k_gemv": [bn, warps, unroll], "q6k_gemv": [q6_bn, q6_warps]}, "kernels": {}}
    for name, (fn, signature, constants, nw) in cases.items():
        try:
            compiled = triton.compile(ASTSource(fn=fn, signature=signature, constexprs=constants), target=target, options={"num_warps": nw, "num_stages": 1})
            ptx = compiled.asm["ptx"]
            use = usage(compiled.asm["cubin"])
            result["kernels"][name] = {"ok": True, "target": [line for line in ptx.splitlines() if line.startswith(".target")][:1], "usage": use, "warps": nw,
                                       "resident_warps": occupancy_warps(use[0], nw) if use else None}
        except Exception as exc:                                   # the compiler's own message is the finding
            result["kernels"][name] = {"ok": False, "error": f"{type(exc).__name__}: {str(exc).strip().splitlines()[-1][:200] if str(exc).strip() else ''}"}
    # the AMD lane shares the Q6_K embedding kernel this change rewrote: compile it for the lane's cards (code generation only, no device, no ROCm runtime)
    result["amd"] = {}
    for arch in ("gfx1100", "gfx1201"):
        try:
            built = triton.compile(ASTSource(fn=q6k_triton._embed_q6k_kernel, signature=emb4_sig, constexprs={"BN": 2}), target=GPUTarget("hip", arch, 32),
                                   options={"num_warps": 2, "num_stages": 1})
            result["amd"][arch] = {"ok": "hsaco" in built.asm, "available": True}
        except Exception as exc:
            text = str(exc).strip()
            result["amd"][arch] = {"ok": False, "available": "not a supported backend" not in text and "No backend" not in text,
                                   "error": f"{type(exc).__name__}: {text.splitlines()[-1][:200] if text else ''}"}
    print("COMPILE_JSON " + json.dumps(result))
    return 0


def section_compile() -> None:
    env = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"}
    run = subprocess.run([sys.executable, str(SELF), "--compile"], capture_output=True, text=True, env=env, timeout=900)
    line = next((l for l in run.stdout.splitlines() if l.startswith("COMPILE_JSON ")), None)
    if line is None:
        check("E. the compile child ran", False, (run.stderr or run.stdout)[-400:])
        return
    result = json.loads(line[len("COMPILE_JSON "):])
    for name, info in result["kernels"].items():
        if not info.get("ok"):
            check(f"E. {name} compiles for sm_120", False, info.get("error", ""))
            continue
        regs, stack, shared, local = info["usage"]
        check(f"E. {name} compiles for sm_120a (ptxas)", info["target"] == [".target sm_120a"], str(info["target"]))
        check(f"E. {name}: no stack frame, no local memory, at most 255 registers", stack == 0 and local == 0 and regs <= 255, f"regs={regs} stack={stack} local={local}")
    for arch, info in result.get("amd", {}).items():
        if info.get("available"):
            check(f"E. the Q6_K embedding kernel (shared with the AMD lane, rewritten here) compiles for {arch}, no device used", bool(info.get("ok")), info.get("error", ""))
        else:
            skip(f"this Triton has no AMD backend: the Q6_K embedding kernel was not compiled for {arch}")
    gemv4 = result["kernels"].get("q4k_gemv_bf16_round", {})
    gemv6 = result["kernels"].get("q6k_gemv_bf16", {})
    defaults = result.get("defaults", {})
    if result.get("hip"):
        skip("this torch is a HIP build: its launch shapes are the AMD lane's, not the CUDA defaults the card's sweep chose")
    else:
        check("E. the CUDA default Q4_K GEMV shape is the one the card's sweep chose: 8 rows, 2 warps, unroll 2 (receipt 20261105-160654)",
              defaults.get("q4k_gemv") == [8, 2, 2], f"got {defaults.get('q4k_gemv')}")
        check("E. the CUDA default Q6_K GEMV shape is the one the card's sweep chose: 4 rows, 2 warps (receipt 20261105-160654)",
              defaults.get("q6k_gemv") == [4, 2], f"got {defaults.get('q6k_gemv')}")
    print(f"       resident warps of the SM's 48 (informational; the sweep, not residency, chose the shapes): Q4_K GEMV {gemv4.get('resident_warps')} at {gemv4.get('usage')}, "
          f"Q6_K GEMV {gemv6.get('resident_warps')} at {gemv6.get('usage')}")


# ---------------------------------------------------------------------------------------------------------------------------------------
# data builders and references (interpreter side)
# ---------------------------------------------------------------------------------------------------------------------------------------
def make_q4k(torch, n_rows: int, kb: int, seed: int):
    gen = torch.Generator().manual_seed(seed)
    raw = torch.randint(0, 256, (n_rows, kb, 144), dtype=torch.uint8, generator=gen)
    d = (torch.rand(n_rows, kb, generator=gen) * 0.02 + 0.001).to(torch.float16)
    dmin = (torch.rand(n_rows, kb, generator=gen) * 0.02 + 0.001).to(torch.float16)
    raw[:, :, 0:2] = d.view(torch.uint8).reshape(n_rows, kb, 2)
    raw[:, :, 2:4] = dmin.view(torch.uint8).reshape(n_rows, kb, 2)
    return raw.reshape(n_rows, kb * 144).contiguous()


def make_q6k(torch, n_rows: int, kb: int, seed: int):
    gen = torch.Generator().manual_seed(seed)
    raw = torch.randint(0, 256, (n_rows, kb, 210), dtype=torch.uint8, generator=gen)
    d = (torch.rand(n_rows, kb, generator=gen) * 0.01 + 0.0005).to(torch.float16)
    raw[:, :, 208:210] = d.view(torch.uint8).reshape(n_rows, kb, 2)
    return raw.reshape(n_rows, kb * 210).contiguous()


def exact_close(torch, y, ref64, l1, bits: int) -> tuple[bool, float]:
    """y (bf16/fp16 output of an fp32 accumulation) against the exact product: within one unit in the last place of the output type, plus the
    fp32 accumulation's own slack (1e-5 of the sum of absolute terms). Returns (ok, worst error in ulps)."""
    err = (y.double() - ref64).abs()
    ulp = ref64.abs() * 2.0 ** -bits
    slack = l1 * 1e-5 + 1e-30
    ok = bool((err <= ulp + slack).all())
    worst = float((err / (ulp + slack)).max())
    return ok, worst


def main_interpreter() -> int:
    try:
        import numpy as np
        import torch
        import triton
    except ImportError as exc:
        skip(f"torch, numpy and triton are needed ({exc}); run it with the CUDA venv's interpreter and no card visible")
        return False
    try:
        from shared.kernels import q4k_triton, q6k_triton
        from shared.qtypes import gguf as qg
    except Exception as exc:                                       # pragma: no cover - the engine's own imports
        skip(f"the engine's GGUF qtype did not import ({type(exc).__name__}: {exc})")
        return False
    if not hasattr(triton.runtime, "interpreter"):                 # pragma: no cover
        skip("this Triton has no interpreter")
        return False
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    from triton.runtime import interpreter as itp

    # The interpreter refuses an int32 0/1 mask (a tensor and a Python bool made one in `row_ok & in_range`); the compiled kernel's mask is an i1.
    # Same truth values, the type the interpreter wants.
    load0, store0 = itp.InterpreterBuilder.create_masked_load, itp.InterpreterBuilder.create_masked_store

    def as_bool(mask):
        return mask if mask.data.dtype == np.bool_ else itp.TensorHandle(mask.data != 0, itp.tl.int1)

    itp.InterpreterBuilder.create_masked_load = lambda self, p, m, o, c, v: load0(self, p, as_bool(m), o, c, v)
    itp.InterpreterBuilder.create_masked_store = lambda self, p, val, m, c: store0(self, p, val, as_bool(m), c)

    Q4, Q6 = qg._quantization_type(12), qg._quantization_type(14)

    def dense(raw, qt, n_rows, n_cols, dtype):
        return qg._gguf_dequantize_tensor(raw, qt, (n_rows, n_cols), dtype=dtype)

    def interp_round(t32, dtype):
        """What the interpreter stores when it converts a float32 value to `dtype`. Its float32 -> bfloat16 conversion TRUNCATES (round toward zero, unless the
        kernel names a rounding mode; the card's cvt.rn.bf16.f32 rounds to nearest even), float16 rounds to nearest even as numpy does. So in bfloat16 the
        arithmetic is compared against a reference that truncates too; the rounding mode itself is the card's check (bench_gguf_triton_cuda.py)."""
        if dtype == torch.bfloat16:
            return (t32.contiguous().view(torch.int32) & -65536).view(torch.float32).to(torch.bfloat16)
        return t32.to(dtype)

    def dense_like(raw, qt, n_rows, n_cols, dtype):
        """The engine's dense dequantiser (float32 values), converted the way the interpreter converts."""
        return interp_round(dense(raw, qt, n_rows, n_cols, torch.float32), dtype)

    def gemv_weights(raw, qt, n_rows, n_cols, dtype):
        """The weights the GEMV multiplies, in float64: Q4_K rounds each one to the layer dtype (as the dense copy it replaces was stored), the Q6_K
        kernel multiplies the fp32 weight (more exact than the dense copy, which is why the Q6_K reference is not rounded)."""
        return (dense_like(raw, qt, n_rows, n_cols, dtype) if qt == Q4 else dense(raw, qt, n_rows, n_cols, torch.float32)).double()

    class FakeCuda(torch.Tensor):
        """A CPU tensor that says it is on a CUDA device: it carries the dispatch's own checks to the kernels (which the interpreter then runs on the CPU)."""
        is_cuda = property(lambda self: True)

    def fake(t):
        return t.as_subclass(FakeCuda)

    # ---- A. the vendor decision ----------------------------------------------------------------------------------------------------
    ve = q4k_triton.vendor_enabled
    table = [
        # (env, hip, cuda) -> enabled
        ({}, "6.4", "", True), ({"WGP_Q4K_TRITON": "0"}, "6.4", "", False), ({"WGP_Q4K_TRITON": "1"}, "6.4", "", True),
        ({}, "", "13.2", True), ({"WGP_Q4K_TRITON": "1"}, "", "13.2", True), ({"WGP_Q4K_TRITON": "0"}, "", "13.2", False),
        ({"WGP_Q4K_TRITON": "true"}, "", "13.2", True), ({"WGP_Q4K_TRITON": ""}, "", "13.2", True),      # only the exact string "0" turns it off
        ({}, "", "", False), ({"WGP_Q4K_TRITON": "1"}, "", "", False), ({"WGP_Q4K_TRITON": "0"}, "", "", False),
    ]
    for env, hip, cuda, want in table:
        check(f"A. vendor_enabled(env={env or '{}'}, hip={hip or None}, cuda={cuda or None}) is {want}", ve(env, hip, cuda) is want, f"got {ve(env, hip, cuda)}")
    check("A. CUDA is on by default in the source (a card measured the kernels: receipt 20261105-160654; WGP_Q4K_TRITON=0 turns it off)", q4k_triton.CUDA_DEFAULT_ON is True)
    was = q4k_triton.CUDA_DEFAULT_ON
    try:
        q4k_triton.CUDA_DEFAULT_ON = False
        check("A. with the default turned off a CUDA build is off until WGP_Q4K_TRITON=1 asks for it, and WGP_Q4K_TRITON=0 is still off",
              ve({}, "", "13.2") is False and ve({"WGP_Q4K_TRITON": "1"}, "", "13.2") is True and ve({"WGP_Q4K_TRITON": "0"}, "", "13.2") is False)
        check("A. a HIP build does not depend on the CUDA default", ve({}, "6.4", "") is True and ve({"WGP_Q4K_TRITON": "0"}, "6.4", "") is False)
    finally:
        q4k_triton.CUDA_DEFAULT_ON = was
    check("A. a build with neither HIP nor CUDA stays off whatever the default", ve({}, "", "") is False and ve({"WGP_Q4K_TRITON": "1"}, "", "") is False)
    # the launch shapes are shared with the AMD lane: the card's sweep moved the CUDA rows and nothing a HIP build runs
    hip_was = torch.version.hip
    try:
        torch.version.hip = "6.4"
        hip_shapes = (tuple(q4k_triton._gemv_defaults(4096)), q6k_triton._gemv_rows(248320), q6k_triton._gemv_rows(4096), q6k_triton._gemv_warps())
        check("A. a HIP build keeps the RDNA3 launch shapes: Q4_K GEMV 8 rows x 2 warps x unroll 2, Q6_K GEMV 16 rows for the LM head's width and 8 otherwise, 4 warps",
              hip_shapes == ((8, 2, 2), 16, 8, 4), f"got {hip_shapes}")
        torch.version.hip = None
        cuda_shapes = (tuple(q4k_triton._gemv_defaults(4096)), q6k_triton._gemv_rows(248320), q6k_triton._gemv_rows(4096), q6k_triton._gemv_warps())
        check("A. a CUDA build runs the rows the card's sweep chose, whatever the output width: Q4_K GEMV (8, 2, 2), Q6_K GEMV 4 rows x 2 warps",
              cuda_shapes == ((8, 2, 2), 4, 4, 2), f"got {cuda_shapes}")
    finally:
        torch.version.hip = hip_was

    # ---- C. kernel values on synthetic blocks --------------------------------------------------------------------------------------
    bf16, fp16, fp32 = torch.bfloat16, torch.float16, torch.float32
    for label, module, qt, make, block in (("Q4_K", q4k_triton, Q4, make_q4k, 144), ("Q6_K", q6k_triton, Q6, make_q6k, 210)):
        for n_rows, kb in ((19, 3), (8, 1), (33, 2)):
            raw = make(torch, n_rows, kb, seed=n_rows * 7 + kb)
            k = kb * 256
            for dtype in (bf16, fp16, fp32):
                got = module.dequantize(raw, n_rows, k, dtype)
                ref = dense_like(raw, qt, n_rows, k, dtype)
                check(f"C. {label} dequantize [{n_rows}x{k}] {str(dtype)[6:]} equals the engine's dense dequantiser bit for bit", torch.equal(got, ref),
                      f"max diff {(got.double() - ref.double()).abs().max().item()}")
        # GEMV: rows not a multiple of the rows-per-program, super-blocks not a multiple of the unroll, bias on and off, both activation dtypes
        for (n_rows, kb, m, dtype, bias_on) in ((19, 3, 2, bf16, False), (33, 5, 8, bf16, True), (8, 1, 1, fp16, False), (19, 2, 5, fp16, True)):
            raw = make(torch, n_rows, kb, seed=n_rows + 11 * kb)
            k = kb * 256
            gen = torch.Generator().manual_seed(100 + m)
            x = torch.randn(m, k, generator=gen).to(dtype)
            bias = torch.randn(n_rows, generator=gen).to(dtype) if bias_on else None
            out = module.gemv(x, raw, n_rows, bias, weight_dtype=dtype)
            w64 = gemv_weights(raw, qt, n_rows, k, dtype)
            ref = x.double() @ w64.T + (bias.double() if bias is not None else 0.0)
            l1 = x.double().abs() @ w64.abs().T + (bias.double().abs() if bias is not None else 0.0)
            ok, worst = exact_close(torch, out, ref, l1, 7 if dtype == bf16 else 10)
            check(f"C. {label} GEMV [{m}x{k}] @ [{n_rows}x{k}]^T {str(dtype)[6:]}{' + bias' if bias_on else ''} is within one ulp of the exact product",
                  ok and out.dtype == dtype and tuple(out.shape) == (m, n_rows), f"worst {worst:.2f} ulp, dtype {out.dtype}, shape {tuple(out.shape)}")
        # linear(): 1..8 rows run the GEMV, 9 and more dequantise + GEMM; leading dims are kept
        raw = make(torch, 19, 2, seed=5)
        gen = torch.Generator().manual_seed(9)
        x = torch.randn(3, 4, 512, generator=gen).to(bf16)
        out = module.linear(x, raw, 19, weight_dtype=bf16)
        w64 = dense_like(raw, qt, 19, 512, bf16).double()             # the GEMM side multiplies the dequantised dense weight in the layer dtype
        ref = x.double().reshape(-1, 512) @ w64.T
        ok_small, worst_small = exact_close(torch, out.reshape(-1, 19), ref, x.double().reshape(-1, 512).abs() @ w64.abs().T, 7)
        check(f"C. {label} linear() on 12 rows (the dequantise + GEMM side of the switch) keeps the leading dims and the values",
              ok_small and tuple(out.shape) == (3, 4, 19), f"worst {worst_small:.2f} ulp, shape {tuple(out.shape)}")
        x1 = torch.randn(2, 512, generator=gen).to(bf16)
        out1 = module.linear(x1, raw, 19, weight_dtype=bf16)
        w64g = gemv_weights(raw, qt, 19, 512, bf16)
        ref1 = x1.double() @ w64g.T
        ok1, _ = exact_close(torch, out1, ref1, x1.double().abs() @ w64g.abs().T, 7)
        check(f"C. {label} linear() on 2 rows (the GEMV side of the switch) agrees", ok1 and tuple(out1.shape) == (2, 19))
        # the switch itself: MAX_GEMV_ROWS rows are the last the GEMV serves, one more dequantises a transient weight and multiplies it
        seen = {"gemv": 0, "dequantize": 0}
        real_gemv, real_deq = module.gemv, module.dequantize

        def gemv_counted(*a, **k):
            seen["gemv"] += 1
            return real_gemv(*a, **k)

        def deq_counted(*a, **k):
            seen["dequantize"] += 1
            return real_deq(*a, **k)

        module.gemv, module.dequantize = gemv_counted, deq_counted
        try:
            module.linear(torch.randn(module.MAX_GEMV_ROWS, 512, generator=gen).to(bf16), raw, 19, weight_dtype=bf16)
            at_limit = dict(seen)
            seen["gemv"] = seen["dequantize"] = 0
            module.linear(torch.randn(module.MAX_GEMV_ROWS + 1, 512, generator=gen).to(bf16), raw, 19, weight_dtype=bf16)
            past_limit = dict(seen)
        finally:
            module.gemv, module.dequantize = real_gemv, real_deq
        check(f"C. {label} linear(): {module.MAX_GEMV_ROWS} rows run the GEMV and {module.MAX_GEMV_ROWS + 1} rows dequantise + GEMM",
              at_limit == {"gemv": 1, "dequantize": 0} and past_limit == {"gemv": 0, "dequantize": 1}, f"at the limit {at_limit}, past it {past_limit}")
        # embedding rows: valid ids, repeated ids, a negative id and an id past the table give rows / zeros
        raw = make(torch, 21, 3, seed=3)
        ids = torch.tensor([[0, 20, 7], [7, -1, 21]], dtype=torch.int64)
        emb = module.embedding(ids, raw, 21, 768, bf16)
        table_dense = dense_like(raw, qt, 21, 768, bf16)
        want = torch.zeros(2, 3, 768, dtype=bf16)
        for i in range(2):
            for j in range(3):
                if 0 <= int(ids[i, j]) < 21:
                    want[i, j] = table_dense[int(ids[i, j])]
        check(f"C. {label} embedding rows equal the dense table's rows; an id out of range gives a zero row", torch.equal(emb, want) and tuple(emb.shape) == (2, 3, 768),
              f"shape {tuple(emb.shape)}")

    # ---- B. the dispatch under simulated builds --------------------------------------------------------------------------------------
    hip0, cuda0 = torch.version.hip, torch.version.cuda
    env0 = {k: os.environ.get(k) for k in ("WGP_Q4K_TRITON", "WGP_Q6K_TRITON")}

    def build(hip, cuda, q4k=None, q6k=None):
        torch.version.hip, torch.version.cuda = hip, cuda
        for key, value in (("WGP_Q4K_TRITON", q4k), ("WGP_Q6K_TRITON", q6k)):
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def weight(qt, raw, n_rows, n_cols, dtype=bf16):
        return types.SimpleNamespace(_tensor_type=qt, _tensor_shape=(n_rows, n_cols), _data=fake(raw), _gguf_default_dtype=dtype)

    raw4, raw6 = make_q4k(torch, 19, 3, 31), make_q6k(torch, 19, 3, 32)
    w4, w6 = weight(Q4, raw4, 19, 768), weight(Q6, raw6, 19, 768)
    x = fake(torch.randn(2, 768, generator=torch.Generator().manual_seed(4)).to(bf16))
    ids = fake(torch.tensor([3, 5, 18], dtype=torch.int64))

    def served(fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:                                   # a raise is a finding, not a fallback
            return f"RAISED {type(exc).__name__}: {exc}"

    try:
        def lin(w, flagged):
            return served(qg._q4k_triton_linear, w, x, None, flagged=flagged)

        def emb(w, flagged):
            return served(qg._q4k_triton_embedding, w, ids, bf16, flagged=flagged)

        def good_linear(out, w, qt, raw):
            if not torch.is_tensor(out):
                return False
            w64 = gemv_weights(raw, qt, 19, 768, bf16)
            ok, _ = exact_close(torch, out, x.double() @ w64.T, x.double().abs() @ w64.abs().T, 7)
            return ok and out.dtype == bf16 and tuple(out.shape) == (2, 19)

        def good_embedding(out, qt, raw):
            if not torch.is_tensor(out):
                return False
            table_dense = dense_like(raw, qt, 19, 768, bf16)
            return torch.equal(out, table_dense[ids.as_subclass(torch.Tensor)])

        build(None, "13.2")
        check("B. CUDA build, WGP_Q4K_TRITON unset: a flagged Q4_K and Q6_K linear is served and right (the default since the card measured it)",
              good_linear(lin(w4, True), w4, Q4, raw4) and good_linear(lin(w6, True), w6, Q6, raw6))
        check("B. CUDA build, WGP_Q4K_TRITON unset: a flagged embedding is served and right", good_embedding(emb(w4, True), Q4, raw4) and good_embedding(emb(w6, True), Q6, raw6))
        check("B. CUDA build, WGP_Q4K_TRITON unset: a weight nobody flagged is not served (no other GGUF consumer changes)",
              lin(w4, False) is None and lin(w6, False) is None and emb(w4, False) is None and emb(w6, False) is None)
        build(None, "13.2", q4k="1")
        check("B. CUDA build, WGP_Q4K_TRITON=1: a weight nobody flagged is not served (no other GGUF consumer changes)", lin(w4, False) is None and lin(w6, False) is None
              and emb(w4, False) is None and emb(w6, False) is None)
        check("B. CUDA build, WGP_Q4K_TRITON=1: a flagged Q4_K linear is served and right", good_linear(lin(w4, True), w4, Q4, raw4))
        check("B. CUDA build, WGP_Q4K_TRITON=1: a flagged Q6_K linear is served and right", good_linear(lin(w6, True), w6, Q6, raw6))
        check("B. CUDA build, WGP_Q4K_TRITON=1: a flagged Q4_K embedding is served and right", good_embedding(emb(w4, True), Q4, raw4))
        check("B. CUDA build, WGP_Q4K_TRITON=1: a flagged Q6_K embedding is served and right (the kernel that did not compile)", good_embedding(emb(w6, True), Q6, raw6))
        build(None, "13.2", q4k="1", q6k="0")
        check("B. WGP_Q6K_TRITON=0 turns off Q6_K alone: Q4_K is still served, Q6_K is not", good_linear(lin(w4, True), w4, Q4, raw4) and lin(w6, True) is None and emb(w6, True) is None)
        build(None, "13.2", q4k="0")
        check("B. WGP_Q4K_TRITON=0 serves nothing on CUDA", lin(w4, True) is None and lin(w6, True) is None and emb(w4, True) is None)
        build(None, None, q4k="1")
        check("B. a build with neither HIP nor CUDA serves nothing even with WGP_Q4K_TRITON=1", lin(w4, True) is None and emb(w4, True) is None)
        # a weight the kernels cannot take (columns not a multiple of 256; input of another width) falls back
        build(None, "13.2", q4k="1")
        # 700 columns hold two whole super-blocks and a part: the byte count matches (19 rows x 2 blocks), so only the multiple-of-256 rule can refuse it
        odd = types.SimpleNamespace(_tensor_type=Q4, _tensor_shape=(19, 700), _data=fake(make_q4k(torch, 19, 2, 41)), _gguf_default_dtype=bf16)
        x_odd = fake(torch.randn(2, 700, generator=torch.Generator().manual_seed(6)).to(bf16))
        check("B. a weight whose columns are not a multiple of 256 falls back (the byte count alone would have passed it)",
              served(qg._q4k_triton_linear, odd, x_odd, None, flagged=True) is None)
        wide = fake(torch.randn(2, 512).to(bf16))
        check("B. an input of another width than the weight falls back", served(qg._q4k_triton_linear, w4, wide, None, flagged=True) is None)
        other = types.SimpleNamespace(_tensor_type=qg._quantization_type(8), _tensor_shape=(19, 768), _data=fake(raw4), _gguf_default_dtype=bf16)
        check("B. a quantisation these kernels do not know (Q8_0) falls back", lin(other, True) is None)
        # HIP: unchanged -- every weight is served, flagged or not, unless WGP_Q4K_TRITON=0
        build("6.4", None)
        check("B. HIP build, nothing set: unflagged Q4_K and Q6_K weights are served as they always were", good_linear(lin(w4, False), w4, Q4, raw4) and good_linear(lin(w6, False), w6, Q6, raw6))
        check("B. HIP build: unflagged embedding rows are served too", good_embedding(emb(w4, False), Q4, raw4))
        build("6.4", None, q4k="0")
        check("B. HIP build, WGP_Q4K_TRITON=0: Q4_K is not served; Q6_K still is (its own switch is WGP_Q6K_TRITON, as before this change)",
              lin(w4, False) is None and emb(w4, True) is None and good_linear(lin(w6, False), w6, Q6, raw6))
        build("6.4", None, q6k="0")
        check("B. HIP build, WGP_Q6K_TRITON=0: Q6_K is not served, Q4_K is", lin(w6, False) is None and emb(w6, True) is None and good_linear(lin(w4, False), w4, Q4, raw4))
        # the modules' own forward methods, with a real GGUFWeightTensor: which weights reach the kernels is decided there, not only in the helpers
        calls = {"linear": 0, "embedding": 0}
        originals = {(m, n): getattr(m, n) for m in (q4k_triton, q6k_triton) for n in ("linear", "embedding")}

        def counting(module, name):
            real_fn = originals[(module, name)]

            def wrapper(*args, **kwargs):
                calls[name] += 1
                return real_fn(*args, **kwargs)
            setattr(module, name, wrapper)

        for m in (q4k_triton, q6k_triton):
            for n in ("linear", "embedding"):
                counting(m, n)

        def real_weight(qt, raw, n_rows, n_cols):
            return qg.GGUFWeightTensor.create(raw_tensor=fake(raw), size=(n_rows, n_cols), stride=(n_cols, 1), dtype=bf16, device=torch.device("cpu"),
                                              tensor_type=qt, tensor_shape=(n_rows, n_cols))

        def forward_linear(weight, flagged):
            stub = types.SimpleNamespace(qweight=weight, _use_optimized_kernels=False, _q4k_fast=flagged, bias=None)
            calls["linear"] = 0
            out = qg.QLinearGGUF.forward(stub, x)
            return out, calls["linear"]

        def forward_embedding(weight, flagged):
            stub = types.SimpleNamespace(qweight=weight, max_norm=None, scale_grad_by_freq=False, sparse=False, _gguf_default_dtype=bf16, _q4k_fast=flagged,
                                         _apply_embed_scale=lambda out: out)
            calls["embedding"] = 0
            out = qg.QEmbedding.forward(stub, ids)
            return out, calls["embedding"]

        try:
            rw4, rw6 = real_weight(Q4, raw4, 19, 768), real_weight(Q6, raw6, 19, 768)
            xp = x.as_subclass(torch.Tensor)
            dense_out4 = torch.nn.functional.linear(xp, dense(raw4, Q4, 19, 768, bf16))
            dense_out6 = torch.nn.functional.linear(xp, dense(raw6, Q6, 19, 768, bf16))
            dense_emb4 = dense(raw4, Q4, 19, 768, bf16)[ids.as_subclass(torch.Tensor)]
            build(None, "13.2", q4k="1")
            out, n = forward_linear(rw4, True)
            check("B. QLinearGGUF.forward, CUDA + WGP_Q4K_TRITON=1, a flagged module: the Q4_K kernel serves it", n == 1 and good_linear(out, w4, Q4, raw4), f"kernel calls {n}")
            out, n = forward_linear(rw6, True)
            check("B. QLinearGGUF.forward, the same for Q6_K", n == 1 and good_linear(out, w6, Q6, raw6), f"kernel calls {n}")
            out, n = forward_linear(rw4, False)
            check("B. QLinearGGUF.forward, CUDA + WGP_Q4K_TRITON=1, a module nobody flagged: the dense path serves it (no kernel call, the dense result)",
                  n == 0 and torch.equal(out, dense_out4), f"kernel calls {n}")
            out, n = forward_linear(rw6, False)
            check("B. QLinearGGUF.forward, the same for Q6_K", n == 0 and torch.equal(out, dense_out6), f"kernel calls {n}")
            out, n = forward_embedding(rw4, True)
            check("B. QEmbedding.forward, CUDA + WGP_Q4K_TRITON=1, a flagged embedding: the kernel serves it", n == 1 and good_embedding(out, Q4, raw4), f"kernel calls {n}")
            out, n = forward_embedding(rw4, False)
            check("B. QEmbedding.forward, an unflagged embedding: the dense rows, no kernel call", n == 0 and torch.equal(out, dense_emb4), f"kernel calls {n}")
            build(None, "13.2")
            out, n = forward_linear(rw4, True)
            check("B. QLinearGGUF.forward, CUDA with nothing set: a flagged module is served by the kernel (the default since the card measured it)",
                  n == 1 and good_linear(out, w4, Q4, raw4), f"kernel calls {n}")
            build(None, "13.2", q4k="0")
            out, n = forward_linear(rw4, True)
            check("B. QLinearGGUF.forward, CUDA + WGP_Q4K_TRITON=0: a flagged module takes the dense path (no kernel call, the dense result)",
                  n == 0 and torch.equal(out, dense_out4), f"kernel calls {n}")
            build(None, "13.2")
            build("6.4", None)
            out, n = forward_linear(rw4, False)
            check("B. QLinearGGUF.forward, HIP: a module nobody flagged is still served by the kernel (the weight's own linear() asks, as it always did)",
                  n == 1 and good_linear(out, w4, Q4, raw4), f"kernel calls {n}")
        finally:
            for (m, n), fn in originals.items():
                setattr(m, n, fn)

        # a kernel that fails once is disabled for the process and the caller falls back (never a raise out of the linear)
        build(None, "13.2", q4k="1")
        real = q4k_triton.linear

        def broken(*args, **kwargs):
            raise RuntimeError("synthetic kernel failure")

        q4k_triton.linear = broken
        try:
            first = lin(w4, True)
        finally:
            q4k_triton.linear = real
        check("B. a kernel failure returns None to the caller (the dense path runs) and does not raise", first is None)
        check("B. ... and the module is disabled for the rest of the process", q4k_triton._disabled is True and lin(w4, True) is None)
        q4k_triton._disabled = False
        check("B. (the test's own reset) the module serves again once re-enabled", good_linear(lin(w4, True), w4, Q4, raw4))
    finally:
        torch.version.hip, torch.version.cuda = hip0, cuda0
        for key, value in env0.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        q4k_triton._disabled = False
        q6k_triton._disabled = False

    # ---- source pins: the enabling points all ask the one decision ----------------------------------------------------------------------
    gguf_src = (ROOT / "backend/engine/shared/qtypes/gguf.py").read_text(encoding="utf-8")
    text_src = (ROOT / "backend/engine/shared/prompt_enhancer/qwen35_text.py").read_text(encoding="utf-8")
    q4_src = (ROOT / "backend/engine/shared/kernels/q4k_triton.py").read_text(encoding="utf-8")
    q6_src = (ROOT / "backend/engine/shared/kernels/q6k_triton.py").read_text(encoding="utf-8")
    check("B. the enhancer flags its modules from vendor_enabled (HIP behaviour unchanged, CUDA on by default, WGP_Q4K_TRITON=0 off)",
          "q4k_fast = not prism and q4k_triton.vendor_enabled()" in text_src and 'torch.version.hip is not None and not prism and os.environ.get("WGP_Q4K_TRITON"' not in text_src)
    check("B. the module forward (linear and embedding) asks for the flagged path", "_q4k_triton_linear(qweight, input, self.bias, flagged=True)" in gguf_src
          and "_q4k_triton_embedding(qweight, input, target_dtype, flagged=True)" in gguf_src)
    check("B. the weight's own linear() does NOT flag (so an unflagged CUDA consumer stays on its path)", "fast = _q4k_triton_linear(self, input, bias)\n" in gguf_src)
    check("B. both kernels' supported() ask vendor_enabled and neither tests torch.version.hip itself",
          "q4k_triton.vendor_enabled()" in q6_src and "not vendor_enabled()" in q4_src and "torch.version.hip is not None and raw.is_cuda" not in q4_src + q6_src)

    # ---- D. real tensors from the Prompt+ GGUF ------------------------------------------------------------------------------------------
    ckpts = Path(os.environ.get("ZETHUS_CKPTS_DIR", "/home/chris/zethus-ckpts"))
    candidates = sorted((ckpts / "encoders").glob("Qwen3_5_9B_Abliterated/*Q4_K_M.gguf")) if ckpts.is_dir() else []
    if not candidates:
        skip(f"D. the Prompt+ GGUF is not under {ckpts}/encoders: the real-tensor legs did not run")
    else:
        try:
            import gguf as gguf_pkg
        except ImportError:
            skip("D. the gguf package is not installed: the real-tensor legs did not run")
            gguf_pkg = None
        if gguf_pkg is not None:
            reader = gguf_pkg.GGUFReader(str(candidates[0]))
            by_name = {t.name: t for t in reader.tensors}

            def rows_of(name, lo, hi):
                t = by_name[name]
                data = torch.from_numpy(np.ascontiguousarray(t.data[lo:hi]).reshape(hi - lo, -1))
                return t, data.contiguous()

            torch.manual_seed(2)
            for name, module, qt, label in (("blk.0.attn_gate.weight", q4k_triton, Q4, "Q4_K attention gate"), ("blk.0.attn_qkv.weight", q6k_triton, Q6, "Q6_K attention qkv"),
                                            ("output.weight", q6k_triton, Q6, "Q6_K output head")):
                if name not in by_name:
                    skip(f"D. {name} is not in this GGUF")
                    continue
                t, raw = rows_of(name, 0, 19)
                n_cols = int(t.shape[0])
                check(f"D. {name} is the {label} the kernels were written for ({t.tensor_type.name}, {n_cols} columns)", t.tensor_type.name == qt.name and n_cols % 256 == 0)
                got = module.dequantize(raw, 19, n_cols, bf16)
                ref = dense_like(raw, qt, 19, n_cols, bf16)
                check(f"D. {name}: 19 real rows dequantise to the engine's dense values bit for bit", torch.equal(got, ref), f"max diff {(got.double() - ref.double()).abs().max().item()}")
                x = (torch.randn(2, n_cols) * 0.5).to(bf16)
                out = module.gemv(x, raw, 19, weight_dtype=bf16)
                w64 = gemv_weights(raw, qt, 19, n_cols, bf16)
                ok, worst = exact_close(torch, out, x.double() @ w64.T, x.double().abs() @ w64.abs().T, 7)
                check(f"D. {name}: GEMV over 19 real rows is within one bf16 ulp of the exact product", ok, f"worst {worst:.2f} ulp")
            if "token_embd.weight" in by_name:
                t, raw = rows_of("token_embd.weight", 0, 64)
                n_cols = int(t.shape[0])
                ids_real = torch.tensor([0, 1, 63, 7, 7, 64, -3], dtype=torch.int64)
                emb = q4k_triton.embedding(ids_real, raw, 64, n_cols, bf16) if t.tensor_type.name == "Q4_K" else q6k_triton.embedding(ids_real, raw, 64, n_cols, bf16)
                table_dense = dense_like(raw, Q4 if t.tensor_type.name == "Q4_K" else Q6, 64, n_cols, bf16)
                want = torch.zeros(len(ids_real), n_cols, dtype=bf16)
                for i, v in enumerate(ids_real.tolist()):
                    if 0 <= v < 64:
                        want[i] = table_dense[v]
                check(f"D. token_embd.weight ({t.tensor_type.name}): real embedding rows equal the dense rows; ids past the slice give zeros", torch.equal(emb, want))
    return True


def main() -> int:
    if COMPILE_MODE:
        return compile_child()
    if main_interpreter() is False:                    # a dependency is missing: said so, nothing else runs
        return 0
    section_compile()
    print(f"\n{CHECKS['pass']} passed, {CHECKS['fail']} failed")
    return 1 if CHECKS["fail"] else 0


if __name__ == "__main__":
    sys.exit(main())

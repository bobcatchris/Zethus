#!/usr/bin/env python3
"""The engine's Veda bf16 kernel as Triton compiles it for NVIDIA sm_120, written out as a cubin: the oracle of the CUDA plugin's VEDA_SPARSE_ATTN.

Why this exists
    ABI 1.4 defines VEDA_SPARSE_ATTN bit for bit by backend/engine/models/minimax_h3/veda/sparse_bf16.py: a DEVICE backend "answers with that
    reference's own bits on the same matrix hardware, or answers Unsupported". The committed capture (h3_veda_golden.py --capture) was taken on an
    AMD RX 7900 XTX; on NVIDIA the reference's bits are the bits of the code Triton emits for the NVIDIA card. This tool compiles that very kernel
    for sm_120 (the whole consumer Blackwell family is compute capability 12.0) and writes the module. cuda_veda_oracle_test launches it on the
    card next to the plugin's own kernel, on the same inputs, and compares every output byte; no torch tensor, no Triton launch and no Python
    is on the device path of that test.

    The compile needs no GPU and touches none (CUDA_VISIBLE_DEVICES is emptied, and nothing is launched): Triton lowers to PTX with its LLVM and
    assembles with the ptxas it bundles. The PTX is written next to the cubin so that the arithmetic can be read (the plugin's kernel comment lists
    every rounding point it reproduces: the scale multiply, ex2.approx.ftz, the row sum's order, the one fused multiply-add, div.full.f32).

What the reference's bits depend on, and what this tool pins
    * Triton's version (the lowering of tl.sum, tl.exp2 and `/`), recorded in the metadata;
    * Triton's floating-point fusion default: 3.9 fuses by default (the running row sum l * alpha + sum becomes one fma.rn.f32) and 3.10 will not
      (TRITON_DEFAULT_FP_FUSION). The option is passed explicitly here (--fp-fusion on|off, default on: what the installed Triton does today),
      so the cubin never depends on an environment variable;
    * the kernel's configuration: the repo's default (128, 32, 8, 1) = BLOCK_M, BLOCK_N, num_warps, num_stages, which is also what the ABI quotes
      ("32 keys at a time").

Output (default Temp/golden/, not committed)
    veda_sparse_bf16_sm120.cubin   the module (one kernel, `_sparse_attention_kernel`)
    veda_sparse_bf16_sm120.ptx     what Triton emitted, for reading
    veda_sparse_bf16_sm120.meta    key=value lines: the entry name, the threads, the dynamic shared bytes, the parameter count, the fusion
                                   option, the Triton and ptxas versions, and the sha256 of the source and of the cubin

Usage
    python native/tools/h3_veda_oracle_sm120.py [--out-dir Temp/golden] [--fp-fusion on|off] [--capability 120]
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # nothing here may touch a device
os.environ["HIP_VISIBLE_DEVICES"] = ""

REPO = Path(__file__).resolve().parents[2]
SOURCE = REPO / "backend" / "engine" / "models" / "minimax_h3" / "veda" / "sparse_bf16.py"
STEM = "veda_sparse_bf16_sm120"
# The kernel's signature, in the order of its parameters (sparse_bf16._sparse_attention_kernel); Triton adds two hidden pointers after them.
SIGNATURE = {"Q": "*bf16", "K": "*bf16", "V": "*bf16", "Index": "*i32", "Count": "*i32", "Valid": "*i32", "Out": "*bf16",
             "stride_n": "i32", "stride_h": "i32", "stride_ih": "i32", "stride_iq": "i32", "n_tiles": "i32", "qk_scale": "fp32",
             "D": "constexpr", "TILE": "constexpr", "BLOCK_M": "constexpr", "BLOCK_N": "constexpr"}
# The integer parameters whose divisibility by 16 Triton is told, as production does for a torch tensor's strides: q.stride(0) = heads * 128 (or
# wider), q.stride(1) = 128 and the pointers. n_tiles and the selection table's strides are left unspecialised (their values are any).
DIVISIBLE_BY_16 = ("Q", "K", "V", "Index", "Count", "Valid", "Out", "stride_n", "stride_h")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out-dir", default=str(REPO / "Temp" / "golden"))
    parser.add_argument("--fp-fusion", choices=("on", "off"), default="on",
                        help="Triton's floating-point fusion: on is the 3.9 default (l * alpha + sum is one fma), off the 3.10 default")
    parser.add_argument("--capability", type=int, default=120, help="compute capability, 120 for sm_120 (the consumer Blackwell family)")
    args = parser.parse_args()

    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, compile as triton_compile

    spec = importlib.util.spec_from_file_location("veda_sparse_bf16", SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    block_m, block_n, warps, stages, _waves = module._DEFAULT
    kernel = module._sparse_attention_kernel
    names = list(SIGNATURE)
    divisibility = {(names.index(n),): [["tt.divisibility", 16]] for n in DIVISIBLE_BY_16}
    source = ASTSource(fn=kernel, signature=SIGNATURE,
                       constexprs={"D": 128, "TILE": module.TILE, "BLOCK_M": block_m, "BLOCK_N": block_n}, attrs=divisibility)
    fusion = args.fp_fusion == "on"
    compiled = triton_compile(source, target=GPUTarget("cuda", args.capability, 32),
                              options={"num_warps": warps, "num_stages": stages, "enable_fp_fusion": fusion})

    cubin = compiled.asm["cubin"]
    ptx = compiled.asm["ptx"]
    params = len(re.findall(r"\.param ", ptx.split(")")[0]))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{STEM}.cubin").write_bytes(cubin)
    (out / f"{STEM}.ptx").write_text(ptx)

    ptxas_bin = Path(triton.__file__).parent / "backends" / "nvidia" / "bin" / "ptxas"
    ptxas_version = ""
    if ptxas_bin.exists():
        found = subprocess.run([str(ptxas_bin), "--version"], capture_output=True, text=True, check=False).stdout
        match = re.search(r"release ([0-9.]+)", found)
        ptxas_version = match.group(1) if match else found.strip().splitlines()[-1]
    meta = {
        "entry": compiled.metadata.name,
        "threads": compiled.metadata.num_warps * 32,
        "shared_bytes": compiled.metadata.shared,
        "parameters": params,
        "block_m": block_m,
        "block_n": block_n,
        "num_warps": warps,
        "num_stages": stages,
        "capability": args.capability,
        "fp_fusion": "on" if fusion else "off",
        "triton": triton.__version__,
        "ptxas": ptxas_version,
        "source": str(SOURCE.relative_to(REPO)).replace("\\", "/"),
        "source_sha256": sha256(SOURCE.read_bytes()),
        "cubin_sha256": sha256(cubin),
        "ptx_sha256": sha256(ptx.encode()),
    }
    (out / f"{STEM}.meta").write_text("".join(f"{key}={value}\n" for key, value in meta.items()))
    print(f"[oracle] {compiled.metadata.name}: {len(cubin)} bytes of cubin for sm_{args.capability}, {meta['threads']} threads, "
          f"{meta['shared_bytes']} bytes of dynamic shared memory, {params} parameters, fp fusion {meta['fp_fusion']}, Triton {meta['triton']}")
    print(f"[oracle] wrote {out / (STEM + '.cubin')} (sha256 {meta['cubin_sha256'][:16]}...)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

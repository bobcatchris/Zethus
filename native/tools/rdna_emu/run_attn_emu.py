#!/usr/bin/env python3
"""Run the attention kernels' own source on the host, through rdna_emu, and compare them with the project's host reference.

What this is for
    The HIP plugin's attention code object (backend/app/kernels/src/zethus_attn_entry.hip: dense flash and Veda block-sparse) exists for one
    matrix-core layout, RDNA3's (gfx1100). The RDNA4 sources (flash_rdna4.hip, veda_sparse_rdna4.hip) are for gfx1201. A kernel written for a layout
    it is not run on still compiles and still produces numbers, so before a gfx1201 card is available this tool runs both families through a
    wave32 emulator (native/tools/rdna_emu/include/rdna_emu/emu.hpp) that reproduces the instructions the kernels use, and holds the result to
    the host reference hip_veda_test holds the device to (native/backends/common/src/host_attn.cpp), on the Veda goldens' own cases and on
    dense cases of ragged shapes.

    --gfx 11   the RDNA3 sources under the gfx11 matrix-core layout: this is the emulator's own check. Sources whose results are known to be right
               on gfx1100 hardware (measured bit-identical to the Triton kernel) must pass here; if they did not, the emulator would be wrong.
    --gfx 12   the RDNA4 sources under the gfx12 layout.

    The emulator checks layouts, masking, barrier structure, shared-memory use (the dynamic LDS starts as NaN) and the arithmetic to the reference's
    tolerance. It does not check speed, register use, scheduling or LDS bank conflicts (disassemble the code object for the first two), and it
    cannot show that its layout maps are the hardware's: those come from the architecture manuals, CK and rocWMMA, and the card is the last word.

What it never does
    Open a GPU. The kernels run on the host; nothing links a HIP runtime or touches /dev/kfd or /dev/dri.

Usage
    python native/tools/rdna_emu/run_attn_emu.py --self-test                # the emulator's own checks (both layouts)
    python native/tools/rdna_emu/run_attn_emu.py --gfx 11                   # RDNA3 sources, gfx11 layout (a few minutes)
    python native/tools/rdna_emu/run_attn_emu.py --gfx 12 --only flash      # RDNA4 sources, dense cases only
    python native/tools/rdna_emu/run_attn_emu.py --gfx 12 --full --sanitize # every CTA of every case, under ASan and UBSan

Needs: clang++ able to compile for the host (the ROCm SDK's is found by ROCM_PATH or /opt/rocm*), numpy, and a preset build that has produced
libzethus_backend_kit.a and libzethus_runtime.a (the host reference lives there).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
EMU = Path(__file__).resolve().parent
KERNELS = REPO / "backend" / "app" / "kernels" / "src"

SOURCES = {  # the kernel sources each layout is run against
    11: ("zethus_attn_entry.hip", "zethus_attn_args.h", "flash_rdna3.hip", "veda_sparse_rdna3.hip", "flash_rdna4.hip", "veda_sparse_rdna4.hip"),
    12: ("zethus_attn_entry.hip", "zethus_attn_args.h", "flash_rdna3.hip", "veda_sparse_rdna3.hip", "flash_rdna4.hip", "veda_sparse_rdna4.hip"),
}


# ---------------------------------------------------------------------------------------------------- the source adapter
_SMEM = re.compile(r"extern __shared__ __attribute__\(\(aligned\(16\)\)\) uint8_t smem\[\];")
_ASM = re.compile(r'asm volatile\((?:[^;"]|"[^"]*")*\);')


def adapt_text(text: str, name: str) -> tuple[str, list[str]]:
    """The two rewrites the emulator build needs, applied line by line and reported. Nothing else changes.

    * `extern __shared__ ... smem[]` (the dynamic LDS) becomes a pointer to the emulator's block-shared array.
    * `asm volatile("" : ... "v"(x))` (the register-pinning statements, which carry an AMDGPU constraint no x86 compiler accepts) becomes a no-op.
      They constrain the allocator and the scheduler and have no effect on values; the emulator checks values only.
    """
    out_lines: list[str] = []
    changes: list[str] = []
    for number, line in enumerate(text.splitlines(keepends=True), start=1):
        new = _SMEM.sub("uint8_t* const smem = ::rdna_emu::dynamic_smem();", line)
        new = _ASM.sub("((void)0);", new)
        if new != line:
            changes.append(f"{name}:{number}: {line.strip()}  ->  {new.strip()}")
        out_lines.append(new)
    adapted = "".join(out_lines)
    leftover = [ln.strip() for ln in adapted.splitlines() if re.search(r"\b(asm|__asm__)\s+(volatile|__volatile__)?\s*\(", ln.split("//", 1)[0])]
    if leftover:
        raise SystemExit(f"{name}: an asm statement the adapter does not know is left: {leftover[0]}")
    return adapted, changes


def adapt_sources(gfx: int, out_dir: Path, verbose: bool) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    total = 0
    for name in SOURCES[gfx]:
        src = KERNELS / name
        if not src.is_file():
            if "rdna4" in name and gfx == 11:
                continue
            if "rdna4" in name:
                raise SystemExit(f"{src} does not exist: gfx{gfx} needs the RDNA4 sources")
            raise SystemExit(f"{src} does not exist")
        text = src.read_text(encoding="utf-8")
        adapted, changes = adapt_text(text, name)
        (out_dir / name).write_text(adapted, encoding="utf-8")
        total += len(changes)
        if verbose:
            for change in changes:
                print("  adapt", change)
    print(f"adapted sources -> {out_dir} ({total} lines rewritten: the dynamic-LDS declarations and the asm register pins)")


# ---------------------------------------------------------------------------------------------------- building
def find_clang(explicit: str | None) -> str:
    if explicit:
        return explicit
    roots = [os.environ.get("ROCM_PATH"), os.environ.get("HIP_PATH"), "/opt/rocm7-manual/opt/rocm-7.2.4", "/opt/rocm"]
    for root in roots:
        if root and (Path(root) / "lib" / "llvm" / "bin" / "clang++").is_file():
            return str(Path(root) / "lib" / "llvm" / "bin" / "clang++")
    found = shutil.which("clang++")
    if found:
        return found
    raise SystemExit("no clang++ found (set ROCM_PATH or pass --clang)")


def run(cmd: list[str], env: dict[str, str] | None = None, timeout: int | None = None) -> subprocess.CompletedProcess:
    full_env = dict(os.environ)
    full_env.update({"HIP_VISIBLE_DEVICES": "", "CUDA_VISIBLE_DEVICES": ""})
    if env:
        full_env.update(env)
    return subprocess.run(cmd, capture_output=True, text=True, env=full_env, timeout=timeout)


def compile_cpp(clang: str, gfx: int, sources: list[Path], out: Path, includes: list[Path], libs: list[str], sanitize: bool, tmp: Path) -> None:
    flags = ["-std=c++20", "-g", "-ffp-contract=off", f"-DEMU_GFX={gfx}", "-Wno-unknown-attributes", "-Wno-ignored-attributes", "-Wno-psabi", "-Wno-unused-command-line-argument",
             "-Wall", "-Wextra", "-Wno-unused-parameter", "-Wno-unused-variable", "-Wno-unused-function"]
    if sanitize:
        flags += ["-O1", "-fsanitize=address,undefined", "-fno-omit-frame-pointer", "-fno-sanitize-recover=undefined"]
    else:
        flags += ["-O2"]
    cmd = ["nice", "-n", "19", clang, *flags]
    for inc in includes:
        cmd += ["-I", str(inc)]
    cmd += [str(s) for s in sources] + ["-o", str(out)] + libs
    result = run(cmd, env={"TMPDIR": str(tmp)}, timeout=900)
    if result.returncode != 0:
        sys.stderr.write(result.stderr[-6000:])
        raise SystemExit(f"compile failed: {out.name}")
    warnings = result.stderr.count("warning:")
    if warnings:
        print(f"  ({warnings} compiler warnings building {out.name}; first: {result.stderr.split('warning:', 1)[1].splitlines()[0].strip()[:120]})")


def self_test(clang: str, work: Path, sanitize: bool) -> int:
    failed = 0
    for gfx in (11, 12):
        exe = work / f"self_test_{gfx}"
        compile_cpp(clang, gfx, [EMU / "self_test.cpp"], exe, [EMU / "include"], [], sanitize, work)
        result = run([str(exe)], env=_asan_env(sanitize), timeout=300)
        print(result.stdout.strip().splitlines()[-1] if result.stdout.strip() else "(no output)", f"[gfx{gfx}]")
        if result.returncode != 0:
            failed += 1
            print(result.stdout[-2000:], result.stderr[-2000:])
    return failed


def _asan_env(sanitize: bool) -> dict[str, str] | None:
    if not sanitize:
        return None
    return {"ASAN_OPTIONS": "detect_stack_use_after_return=0:detect_leaks=0:allocator_may_return_null=1", "UBSAN_OPTIONS": "print_stacktrace=1"}


# ---------------------------------------------------------------------------------------------------- cases
def test_bounds() -> dict[str, float]:
    """The agreement the device test (hip_veda_test.cpp) requires, read from its own constants so the two cannot drift."""
    text = (REPO / "native" / "tests" / "backends" / "hip_veda_test.cpp").read_text(encoding="utf-8")

    def const(name: str) -> float:
        match = re.search(rf"constexpr double {name}\s*=\s*([0-9.eE+-]+);", text)
        if match is None:
            raise SystemExit(f"hip_veda_test.cpp has no constant {name}")
        return float(match.group(1))

    return {"random": const("kRandomRelL2"), "integer": const("kIntegerRelL2"), "flash": const("kFlashRelL2")}


def bf16_bits(x: np.ndarray) -> np.ndarray:
    """float32 -> bf16 bit patterns, round to nearest even."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    u = u + 0x7FFF + ((u >> 16) & 1)
    return (u >> 16).astype(np.uint16)


def read_safetensors(path: Path) -> dict[str, tuple[str, tuple[int, ...], np.ndarray]]:
    raw = path.read_bytes()
    (header_len,) = struct.unpack("<Q", raw[:8])
    header = json.loads(raw[8 : 8 + header_len])
    base = 8 + header_len
    tensors = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        begin, end = info["data_offsets"]
        dtype = {"BF16": np.uint16, "I32": np.int32, "F32": np.float32}[info["dtype"]]
        tensors[name] = (info["dtype"], tuple(info["shape"]), np.frombuffer(raw[base + begin : base + end], dtype=dtype))
    return tensors


def write_case(directory: Path, meta: dict[str, object], arrays: dict[str, np.ndarray]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "meta.txt").write_text("".join(f"{k}={v}\n" for k, v in meta.items()), encoding="utf-8")
    for name, array in arrays.items():
        (directory / f"{name}.bin").write_bytes(np.ascontiguousarray(array).tobytes())


def ensure_golden(work: Path) -> tuple[dict, Path]:
    golden_dir = work / "golden"
    summary = golden_dir / "summary.json"
    cases = golden_dir / "h3_veda_cases.safetensors"
    if not (summary.is_file() and cases.is_file()):
        golden_dir.mkdir(parents=True, exist_ok=True)
        print("generating the Veda goldens (CPU only, native/tools/h3_veda_golden.py) ...")
        started = time.time()
        result = run([sys.executable, str(REPO / "native" / "tools" / "h3_veda_golden.py"), "--out-dir", str(golden_dir), "--summary", str(summary)],
                     timeout=3600)
        if result.returncode != 0:
            sys.stderr.write(result.stdout[-2000:] + result.stderr[-2000:])
            raise SystemExit("the golden generator failed")
        print(f"  done in {time.time() - started:.0f} s")
    return json.loads(summary.read_text(encoding="utf-8")), cases


def veda_cases(work: Path, only: set[str] | None, full: bool, head_group: int, bounds: dict[str, float]) -> list[dict]:
    summary, cases_path = ensure_golden(work)
    committed = json.loads((REPO / "native" / "tests" / "data" / "h3_veda_golden.json").read_text(encoding="utf-8"))
    hardware = committed.get("capture", {}).get("against_reference", {})   # what a gfx1100 card measured for the same cases (Triton, bit-identical to the HIP kernel)
    tensors = read_safetensors(cases_path)
    out = []
    for case in summary["cases"]:
        name = case["name"]
        if only and name not in only:
            continue
        committed_case = next((c for c in committed["cases"] if c["name"] == name), None)
        if committed_case is not None and committed_case.get("scale_log2e_bits") != case.get("scale_log2e_bits"):
            raise SystemExit(f"{name}: the regenerated golden's scale differs from the committed summary's")
        def t(label: str) -> tuple[tuple[int, ...], np.ndarray]:
            _dtype, shape, data = tensors[f"{name}/{label}"]
            return shape, data
        qshape, q = t("q")
        _, k = t("k")
        _, v = t("v")
        ishape, index = t("index")
        _, count = t("count")
        _, valid = t("valid")
        slots, heads = qshape[0], qshape[1]
        directory = work / "cases" / f"veda_{name}"
        write_case(directory, {
            "heads": heads, "query_rows": slots, "query_tiles": slots // 128, "slot_stride": heads * 128,
            "index_head_stride": ishape[1] * ishape[2], "index_query_stride": ishape[2], "head_group": head_group, "scale_bits": case["scale_log2e_bits"],
        }, {"q": q, "k": k, "v": v, "index": index, "count": count, "valid": valid})
        # the full 4-head integer case is small; the others are sampled (first and last head, every tile) unless --full
        heads_arg = None if (full or heads <= 4) else sorted({0, heads - 1, heads // 2})
        out.append({"op": "veda", "name": name, "dir": directory, "heads": heads_arg, "qtiles": None,
                    "bound": bounds["integer"] if case["integer_scores"] else bounds["random"],
                    "hardware_rel_l2": hardware.get(name, {}).get("rel_l2")})
    return out


def flash_cases(work: Path, full: bool, bounds: dict[str, float], gfx: int = 12) -> list[dict]:
    rng = np.random.default_rng(20261104)
    # (name, batch, heads, query rows, key rows, head group, head dim): ragged query and key counts, a cross-attention shape, one key, a longer key loop.
    # The 64-wide cases are the gfx12 kernel's alone (flash_rdna4.hip; the gfx11 pair has no such entry point): the audio stream of LTX (self attention,
    # and the cross attentions whose key rows are the other stream's or the text's), a head count that is not a multiple of the head group, and a key
    # count that is not a multiple of the 32-key tile.
    shapes = [
        ("aligned_2h_128", 1, 2, 128, 128, 1, 128),
        ("ragged_b2_3h_200q_75k", 2, 3, 200, 75, 1, 128),
        ("ragged_2h_130q_33k", 1, 2, 130, 33, 2, 128),
        ("single_key_1h_17q_1k", 1, 1, 17, 1, 1, 128),
        ("long_k_4h_256q_512k", 1, 4, 256, 512, 2, 128),
        ("long_k_ragged_3h_300q_401k", 1, 3, 300, 401, 4, 128),
    ]
    if gfx == 12:
        shapes += [
            ("d64_aligned_2h_128", 1, 2, 128, 128, 1, 64),
            ("d64_ragged_b2_3h_200q_75k", 2, 3, 200, 75, 1, 64),
            ("d64_ragged_2h_130q_33k", 1, 2, 130, 33, 2, 64),
            ("d64_single_key_1h_17q_1k", 1, 1, 17, 1, 1, 64),
            ("d64_long_k_4h_256q_512k", 1, 4, 256, 512, 2, 64),
            ("d64_long_k_ragged_3h_300q_401k", 1, 3, 300, 401, 4, 64),
            ("d64_cross_5h_97q_1000k", 1, 5, 97, 1000, 2, 64),
        ]
    out = []
    for name, batch, heads, sq, sk, hg, hd in shapes:
        scale = np.float32(math.log2(math.e) / math.sqrt(float(hd)))
        stride = heads * hd
        q = bf16_bits(rng.normal(0.0, 1.0, size=(batch * sq, stride)).astype(np.float32))
        k = bf16_bits(rng.normal(0.0, 1.0, size=(batch * sk, stride)).astype(np.float32))
        v = bf16_bits(rng.normal(0.0, 1.0, size=(batch * sk, stride)).astype(np.float32))
        directory = work / "cases" / f"flash_{name}"
        write_case(directory, {
            "heads": heads, "query_rows": sq, "key_rows": sk, "batch": batch, "slot_stride": stride, "head_group": hg, "head_dim": hd,
            "scale_bits": int(np.float32(scale).view(np.uint32)),
        }, {"q": q, "k": k, "v": v})
        out.append({"op": "flash", "name": name, "dir": directory, "heads": None, "qtiles": None, "bound": bounds["flash"], "hardware_rel_l2": None})
    return out


# ---------------------------------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--gfx", type=int, choices=(11, 12), help="the matrix-core layout to emulate; 11 runs the RDNA3 sources, 12 the RDNA4 ones")
    ap.add_argument("--self-test", action="store_true", help="the emulator's own checks, both layouts")
    ap.add_argument("--only", choices=("all", "veda", "flash"), default="all")
    ap.add_argument("--cases", help="comma-separated case names")
    ap.add_argument("--full", action="store_true", help="every CTA of every Veda case (default: first, middle and last head)")
    ap.add_argument("--head-group", type=int, default=4, help="the head group the Veda launches use (the kernels' CTA order)")
    ap.add_argument("--sanitize", action="store_true", help="build with AddressSanitizer and UndefinedBehaviorSanitizer")
    ap.add_argument("--work", type=Path, default=REPO / "Temp" / "rdna_emu")
    ap.add_argument("--build-dir", type=Path, default=REPO / "Temp" / "build" / "linux-gcc-hip-release")
    ap.add_argument("--clang")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    if not args.self_test and args.gfx is None:
        ap.error("pass --gfx 11|12 or --self-test")

    clang = find_clang(args.clang)
    work = args.work
    work.mkdir(parents=True, exist_ok=True)
    print(f"clang++: {clang}")

    if args.self_test:
        failed = self_test(clang, work, args.sanitize)
        if args.gfx is None:
            return 1 if failed else 0

    gfx = args.gfx
    src_dir = work / f"src_gfx{gfx}"
    adapt_sources(gfx, src_dir, args.verbose)
    lib_dir = args.build_dir / "lib"
    for lib in ("libzethus_backend_kit.a", "libzethus_runtime.a"):
        if not (lib_dir / lib).is_file():
            raise SystemExit(f"{lib_dir / lib} is missing: build the preset first (cmake --build --preset linux-gcc-hip-release --target zethus_backend_kit)")
    exe = work / f"emu_attn_gfx{gfx}{'_san' if args.sanitize else ''}"
    includes = [EMU / "include", src_dir, REPO / "native" / "backends" / "common" / "include", REPO / "native" / "runtime" / "include"]
    print(f"building {exe.name} ...")
    compile_cpp(clang, gfx, [EMU / "emu_attn_main.cpp"], exe, includes, [f"-L{lib_dir}", "-lzethus_backend_kit", "-lzethus_runtime"], args.sanitize, work)

    only_cases = set(args.cases.split(",")) if args.cases else None
    cases: list[dict] = []
    bounds = test_bounds()
    if args.only in ("all", "veda"):
        cases += veda_cases(work, only_cases, args.full, args.head_group, bounds)
    if args.only in ("all", "flash"):
        cases += [c for c in flash_cases(work, args.full, bounds, gfx) if not only_cases or c["name"] in only_cases]
    if not cases:
        raise SystemExit("no case selected")

    failures = 0
    print(f"{'case':44s} {'elements':>9s} {'rel L2':>10s} {'bound':>8s} {'gfx1100 hw':>10s} {'bits differ':>11s} {'wmma':>9s} {'s':>6s}  verdict")
    for case in cases:
        cmd = [str(exe), "--op", case["op"], "--dir", str(case["dir"]), "--bound", str(case["bound"])]
        if case["heads"]:
            cmd += ["--heads", ",".join(str(h) for h in case["heads"])]
        started = time.time()
        result = run(cmd, env=_asan_env(args.sanitize), timeout=7200)
        line = next((ln for ln in result.stdout.splitlines() if ln.startswith("RESULT ")), None)
        if result.returncode != 0 or line is None:
            failures += 1
            print(f"{case['op'] + ' ' + case['name']:44s} {'':>9s} {'':>10s} {'':>8s} {'':>10s} {'':>11s} {'':>9s} {time.time() - started:6.1f}  ERROR rc={result.returncode}")
            sys.stderr.write((result.stderr or "")[-3000:])
            continue
        fields = dict(tok.split("=", 1) for tok in line.split()[2:] if "=" in tok)
        passed = line.rstrip().endswith("PASS")
        failures += 0 if passed else 1
        hw = case.get("hardware_rel_l2")
        print(f"{case['op'] + ' ' + case['name']:44s} {fields['elements']:>9s} {float(fields['rel_l2']):10.3e} {float(fields['bound']):8.0e} "
              f"{('%.2e' % hw) if hw else '-':>10s} {fields['differing_bits']:>11s} {fields['wmma']:>9s} {float(fields['seconds']):6.1f}  {'PASS' if passed else 'FAIL'}")
    print("ALL PASS" if failures == 0 else f"{failures} case(s) failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

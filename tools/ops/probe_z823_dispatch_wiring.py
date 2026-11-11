"""CPU probe: Z-823's dispatch wiring - a runner reaches the W4A8 kernel through ONE table, and the table cannot drift.

Argon's order: "add the dispatch entry and its header so a runner can reach zethus_w4a8_decode_rows, and a CPU probe that
pins the table shape (kind -> entry -> header -> kernel symbol)". This reads the four files the chain passes through and
checks each link, without a GPU, a lease, a HIP SDK or a build:

  A  the dispatch header exists and declares the entry, the table and the runner
     (native/backends/hip/include/zethus/hip/dispatch.hpp: DispatchEntry, w4a8_decode_entry, hip_dispatch_table,
     HipW4A8Runner).
  B  the entry names a kernel symbol, and that symbol is the one zethus_w4a8_args.h exports (kDecodeKernel) AND the one
     zethus_w4a8_kernels.hip defines - three files, one name, so a rename in any one of them reds here.
  C  the entry carries an images function that zethus/hip/runners.hpp declares and the plugin's CMake embeds, and a
     plan function whose factory is zethus_w4a8_args.h's decode_plan.
  D  the runner in backend/app/kernels/src/zethus_w4a8_hip.cpp uses the entry (it does not build a kernel name itself),
     is compiled into the plugin (native/backends/hip/CMakeLists.txt lists it), and the kernel's code object is built and
     embedded there too.
  E  the mutant: change the kernel name in the args header only, leaving the kernel source alone, and B must go red by
     name - the rename-in-one-place case the table exists to catch.
  F  the negative-space check: no new ZETHUS_OP_* kind was added for W4A8 (the ABI is append-only and a new kind is the
     ABI owner's decision, not a side effect of wiring a kernel); the dispatch is its own table.

  python tools/ops/probe_z823_dispatch_wiring.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DISPATCH_HPP = ROOT / "native" / "backends" / "hip" / "include" / "zethus" / "hip" / "dispatch.hpp"
RUNNERS_HPP = ROOT / "native" / "backends" / "hip" / "include" / "zethus" / "hip" / "runners.hpp"
RUNNER_CPP = ROOT / "backend" / "app" / "kernels" / "src" / "zethus_w4a8_hip.cpp"
ARGS_H = ROOT / "backend" / "app" / "kernels" / "src" / "zethus_w4a8_args.h"
KERNEL = ROOT / "backend" / "app" / "kernels" / "src" / "zethus_w4a8_kernels.hip"
HIP_CMAKE = ROOT / "native" / "backends" / "hip" / "CMakeLists.txt"
ABI_H = ROOT / "native" / "abi" / "include" / "zethus" / "abi" / "backend.h"

failures = 0


def check(ok: bool, label: str, detail: str = "") -> None:
    global failures
    failures += 0 if ok else 1
    print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f"  -- {detail}" if detail else ""))


def kernel_name(args_text: str) -> str | None:
    m = re.search(r'kDecodeKernel\s*=\s*"([^"]+)"', args_text)
    return m.group(1) if m else None


def defines(text: str, name: str) -> bool:
    return bool(re.search(r'__global__[^;{]*\b' + re.escape(name) + r'\s*\(', text))


def entry_names_kernel(runner_text: str) -> str | None:
    # the entry's kernel field is w4a8::kDecodeKernel (from the args header), not a literal
    m = re.search(r'w4a8_decode_entry\(\)\s*\{.*?"[A-Z0-9_]+"\s*,\s*([A-Za-z0-9_:]+)\s*,', runner_text, re.S)
    return m.group(1) if m else None


def builds_a_name(runner_text: str) -> bool:
    # a call site that concatenates its own symbol is exactly what the table replaces
    return bool(re.search(r'"zethus_[a-z0-9_]*"\s*\+', runner_text)) or bool(
        re.search(r'kernel\(\s*[a-z_]+\(\s*\)\s*,\s*"zethus_', runner_text)
    )


def main() -> int:
    for p, label in (
        (DISPATCH_HPP, "the dispatch header"),
        (RUNNERS_HPP, "the runners header"),
        (RUNNER_CPP, "the W4A8 runner source"),
        (ARGS_H, "the args header"),
        (KERNEL, "the kernel source"),
        (HIP_CMAKE, "the HIP CMakeLists"),
        (ABI_H, "the ABI header"),
    ):
        check(p.is_file(), f"{label} is present", str(p.relative_to(ROOT)))
    if failures:
        print("\n[1 FAILED]")
        return 1

    dispatch = DISPATCH_HPP.read_text(encoding="utf-8")
    runners = RUNNERS_HPP.read_text(encoding="utf-8")
    runner = RUNNER_CPP.read_text(encoding="utf-8")
    args = ARGS_H.read_text(encoding="utf-8")
    kernel = KERNEL.read_text(encoding="utf-8")
    cmake = HIP_CMAKE.read_text(encoding="utf-8")
    abi = ABI_H.read_text(encoding="utf-8")

    # A the header declares the three things Argon named
    check("struct DispatchEntry" in dispatch, "A the header declares DispatchEntry")
    check("w4a8_decode_entry()" in dispatch, "A the header declares w4a8_decode_entry()")
    check("hip_dispatch_table()" in dispatch, "A the header declares hip_dispatch_table()")
    check("class HipW4A8Runner" in dispatch and "decode(" in dispatch, "A the header declares the runner's decode()")

    # B one kernel name across three files
    kname = kernel_name(args)
    check(kname is not None, "B the args header names the kernel", kname or "kDecodeKernel not found")
    check(entry_names_kernel(runner) == "w4a8::kDecodeKernel",
          "B the entry's kernel field is w4a8::kDecodeKernel, not a literal", str(entry_names_kernel(runner)))
    check(kname is not None and defines(kernel, kname),
          f"B the kernel source defines the name the args header exports ({kname})")

    # C images + plan
    check("w4a8_device_images" in runners, "C runners.hpp declares w4a8_device_images()")
    check("w4a8_device_images" in runner and "&w4a8_device_images" in runner, "C the entry carries the images function")
    check("decode_plan" in args, "C the args header carries decode_plan")
    check("decode_plan" in runner or "w4a8::decode_plan" in runner, "C the entry's plan is the args header's factory")

    # D the runner uses the entry, and both it and the code object are built into the plugin
    check(not builds_a_name(runner), "D the runner does not build a kernel name of its own")
    check("w4a8_decode_entry()" in runner, "D the runner reaches the kernel through the entry")
    check("zethus_w4a8_hip.cpp" in cmake, "D the runner source is compiled into the plugin")
    check("zethus_w4a8_kernels.hip" in cmake, "D the kernel's code object is built by the plugin's CMake")
    check("w4a8_device_images" in cmake, "D the code object is embedded as w4a8_device_images")

    # E the mutant: rename in the args header only
    mutant_args = args.replace(f'kDecodeKernel = "{kname}"', 'kDecodeKernel = "zethus_w4a8_decode_rows_renamed"') if kname else args
    check(mutant_args != args, "E mutant \"the kernel is renamed in the args header only\" applied")
    mname = kernel_name(mutant_args)
    check(mname is not None and not defines(kernel, mname),
          "E mutant \"the kernel is renamed in the args header only\" reds B by name (the source still defines the old one)")

    # F no new ABI kind for W4A8
    check("ZETHUS_OP_DEQUANT_W4A8" not in abi and "ZETHUS_OP_W4A8" not in abi,
          "F the ABI carries no new W4A8 op kind (the dispatch is its own table, not an ABI change)")

    print()
    print("[ALL PASS]" if failures == 0 else f"[{failures} FAILED]")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
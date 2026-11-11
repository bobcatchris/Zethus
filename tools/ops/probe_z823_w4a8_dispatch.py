"""CPU probe: Z-823, the W4A8 device decode's contract is pinned in the tree, and its kernel is where the plugin looks.

Argon's order: "the probe that pins the dispatch". This reads the three files the device decode is made of and checks
they still agree with each other and with the host rule, without a GPU, a lease, a build or a HIP SDK:

  A  the kernel source exists and defines exactly the kernel the runner looks up by name
     (backend/app/kernels/src/zethus_w4a8_kernels.hip defines zethus_w4a8_decode_rows, the name
     backend/app/kernels/src/zethus_w4a8_args.h exports as kDecodeKernel).
  B  the kernel's decode rule is the host rule, checked by its three traps in the SOURCE text: the even column reads
     the LOW nibble, the rounding is ties-to-even (no truncating or half-away conversion), and 0x7F/0xFF zero the group.
  C  the CPU reference (native/formats/include/zethus/formats/w4a8_reference.hpp) is independent of the host decoder -
     it does not call formats::w4a8::decode_rows - and its E4M3 table is the host table's rule (only 0x7F and 0xFF are
     NaN; 0x78..0x7E are finite), which is the bug this probe was written after the test caught.
  D  the test is registered where a machine without HIP can build it (native/tests/CMakeLists.txt), so the contract
     is checked on every machine and not only on a card.
  E  the mutant: flip the nibble order in a scratch copy of the kernel text and check A/B go red by name.

No GPU, no torch, no HIP SDK, no build: every file is read as text.

  python tools/ops/probe_z823_w4a8_dispatch.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KERNEL = ROOT / "backend" / "app" / "kernels" / "src" / "zethus_w4a8_kernels.hip"
ARGS = ROOT / "backend" / "app" / "kernels" / "src" / "zethus_w4a8_args.h"
REFERENCE = ROOT / "native" / "formats" / "include" / "zethus" / "formats" / "w4a8_reference.hpp"
HOST = ROOT / "native" / "formats" / "src" / "w4a8.cpp"
TESTS_CMAKE = ROOT / "native" / "tests" / "CMakeLists.txt"

failures = 0


def check(ok: bool, label: str, detail: str = "") -> None:
    global failures
    failures += 0 if ok else 1
    print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f"  -- {detail}" if detail else ""))


def kernel_name_from_args(text: str) -> str | None:
    m = re.search(r'kDecodeKernel\s*=\s*"([^"]+)"', text)
    return m.group(1) if m else None


def defines_kernel(text: str, name: str) -> bool:
    return bool(re.search(r'__global__[^;{]*\b' + re.escape(name) + r'\s*\(', text))


def low_nibble_first(text: str) -> bool:
    # the even column is the low nibble: (col & 1) ? high : low
    return bool(re.search(r'\(col\s*&\s*1\)\s*\?\s*\(?byte\s*>>\s*4\)?\s*:\s*\(?byte\s*&\s*0x?F\)?', text.replace(" ", "")))


def ties_to_even(text: str) -> bool:
    # a truncating decode would end with a bare cast; a half-away decode would use __float2int_rn on the product.
    # The kernel must do its own rounding and say ties-to-even.
    has_own_rounding = "rint_even" in text
    no_conversion_on_product = "static_cast<int8_t>(rounded)" in text.replace(" ", "")
    return has_own_rounding and no_conversion_on_product


def nan_scale_zeroes_group(text: str) -> bool:
    return bool(re.search(r'scale_byte\s*==\s*0x7F\s*\|\|\s*scale_byte\s*==\s*0xFF', text))


def e4m3_nan_only_7f_ff(text: str) -> bool:
    # the host table: exponent 15 && mantissa 7 is NaN; nothing says every exponent-15 byte is 448
    has_nan_branch = re.search(r'exponent\s*==\s*15\s*&&\s*mantissa\s*==\s*7', text) is not None
    no_blind_448 = re.search(r'exponent\s*==\s*15\)\s*\{[^}]*448', text) is None
    return has_nan_branch and no_blind_448


def main() -> int:
    for p, label in ((KERNEL, "the W4A8 kernel source"), (ARGS, "the launch args header"),
                     (REFERENCE, "the CPU reference"), (HOST, "the host decoder"), (TESTS_CMAKE, "native/tests/CMakeLists.txt")):
        check(p.is_file(), f"{label} is present", str(p.relative_to(ROOT)))
    if failures:
        print("\n[1 FAILED]")
        return 1

    kernel = KERNEL.read_text(encoding="utf-8")
    args = ARGS.read_text(encoding="utf-8")
    reference = REFERENCE.read_text(encoding="utf-8")
    cmake = TESTS_CMAKE.read_text(encoding="utf-8")

    name = kernel_name_from_args(args)
    check(name is not None, "A the args header exports a kernel name", name or "kDecodeKernel not found")
    check(name is not None and defines_kernel(kernel, name),
          f"A the kernel source defines the name the runner looks up ({name})")
    check(low_nibble_first(kernel), "B the even column reads the LOW nibble in the kernel source")
    check(ties_to_even(kernel), "B the kernel rounds ties to even itself (no truncating or half-away conversion of the product)")
    check(nan_scale_zeroes_group(kernel), "B a 0x7F/0xFF scale byte zeroes its group in the kernel source")
    check("decode_rows(" not in reference.split("namespace zethus::w4a8::device_reference")[0].rsplit("class", 1)[-1]
          or "formats::w4a8::decode_rows" not in reference,
          "C the CPU reference does not call the host decoder (it is an independent implementation)")
    check(e4m3_nan_only_7f_ff(reference), "C the reference's E4M3 table makes only 0x7F/0xFF NaN (0x78..0x7E finite)")
    check(not re.search(r'exponent\s*==\s*15\)\s*\{[^}]*448', kernel),
          "C the kernel does not treat every exponent-15 scale byte as 448 (the bug the test caught)")
    check("hip_w4a8_test" in cmake and "backends/hip_w4a8_test.cpp" in cmake,
          "D the CPU test is registered in native/tests/CMakeLists.txt (buildable without HIP)")

    # E the mutant: swap the nibbles in a scratch copy and A/B must go red by name.
    mutant = kernel.replace("(col & 1) ? (byte >> 4) : (byte & 0xF)", "(col & 1) ? (byte & 0xF) : (byte >> 4)")
    check(mutant != kernel, "E mutant \"the nibble order is swapped\" applied to the scratch copy")
    check(not low_nibble_first(mutant), "E mutant \"the nibble order is swapped\" turns B red by name")

    print()
    print("[ALL PASS]" if failures == 0 else f"[{failures} FAILED]")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
"""Z-405: the weight-only FP8 matmul asks for the right dot precision and decode on a HIP device. CPU only, no card.

`sulphur_dev_fp8mixed` failed on the card because `_launch` read `torch.cuda.get_device_capability` (a HIP device reports its
architecture there, (11, 0) on gfx1100), found it above (8, 0), and asked `tl.dot` for the tf32 input precision, which this Triton
build rejects on HIP. The choice now reads `shared.kernels.dispatch.capability` (None on HIP). This probe pins the device
(HIP on or off, a capability tuple) and reads the three decisions the module makes from it: pre-sm80, the dot precision and the
decode mode, plus the keyword arguments `_launch` hands the kernel. Hygiene only: the behaviour proof is a judged card receipt
of the sulphur leg.

    python tools/ops/probe_hip_precision.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend" / "engine"))

import torch  # noqa: E402

from shared.kernels import dispatch  # noqa: E402
from shared.kernels import fp8_w8a16_triton as fp8  # noqa: E402

failures = 0


def check(what, ok, detail=""):
    global failures
    print(f"  [{'PASS' if ok else 'FAIL'}] {what}" + ("" if ok else f" -- {detail}"))
    failures += 0 if ok else 1


class Pinned:
    """Pin the device the module believes it runs on: HIP on or off and the capability tuple torch reports."""

    def __init__(self, hip, capability):
        self.hip, self.capability = hip, capability

    def __enter__(self):
        self.saved = (torch.version.hip, torch.cuda.get_device_capability, torch.cuda.current_device)
        torch.version.hip = "7.2.0" if self.hip else None
        torch.cuda.get_device_capability = lambda device=None: self.capability
        torch.cuda.current_device = lambda: 0
        dispatch.capability.cache_clear()
        return self

    def __exit__(self, *exc):
        torch.version.hip, torch.cuda.get_device_capability, torch.cuda.current_device = self.saved
        dispatch.capability.cache_clear()


class Recorder:
    """Stands in for the Triton kernel: records the launch's keyword arguments."""

    def __init__(self):
        self.kwargs = None

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.kwargs = kwargs
        return launch


def decisions(hip, capability, env_bits=False):
    """(pre_sm80, ieee_dot, decode_mode, launch kwargs) for a device pinned to (hip, capability)."""
    x = torch.zeros(4, 8, dtype=torch.bfloat16)
    weight = torch.zeros(16, 8, dtype=torch.float8_e4m3fn)
    scale = torch.ones(1, dtype=torch.bfloat16)
    out = torch.zeros(4, 16, dtype=torch.bfloat16)
    recorder = Recorder()
    saved_kernel, saved_env = fp8._w8a16_kernel, fp8.os.environ.get("ZETHUS_FP8_TRITON_DECODE")
    try:
        if env_bits:
            fp8.os.environ["ZETHUS_FP8_TRITON_DECODE"] = "bits"
        else:
            fp8.os.environ.pop("ZETHUS_FP8_TRITON_DECODE", None)
        fp8._w8a16_kernel = recorder
        with Pinned(hip, capability):
            decode = fp8._decode_mode(weight)
            fp8._launch(x, weight, scale, None, out, decode, (16, 16, 16, 4, 2))
            return fp8._pre_sm80(x.device), fp8._ieee_dot(x.device), decode, recorder.kwargs
    finally:
        fp8._w8a16_kernel = saved_kernel
        if saved_env is None:
            fp8.os.environ.pop("ZETHUS_FP8_TRITON_DECODE", None)
        else:
            fp8.os.environ["ZETHUS_FP8_TRITON_DECODE"] = saved_env


BYTES_E4M3 = fp8._DECODE[torch.float8_e4m3fn]
NATIVE = fp8._DECODE["native"]

print("gfx1100: HIP on, torch reports (11, 0)")
pre, ieee, decode, kw = decisions(True, (11, 0))
check("not pre-sm80 (the capability tuple is not an NVIDIA generation)", pre is False, str(pre))
check("the dot asks for IEEE precision, never tf32", ieee is True and kw["IEEE"] is True, f"{ieee} {kw}")
check("the weights are read as bytes (no native float8 conversion in Triton on HIP)", decode == BYTES_E4M3, str(decode))
check("no BF16 emulation: BF16 operands use the device's own conversions", kw["BF16_SIMT"] is False, str(kw))

print("an older NVIDIA card: HIP off, (7, 5)")
pre, ieee, decode, kw = decisions(False, (7, 5))
check("pre-sm80", pre is True, str(pre))
check("IEEE precision", ieee is True and kw["IEEE"] is True, f"{ieee} {kw}")
check("BF16 emulated through 16-bit integers, as before", kw["BF16_SIMT"] is True, str(kw))
check("bytes decode", decode == BYTES_E4M3, str(decode))

print("an Ampere card: HIP off, (8, 6)")
pre, ieee, decode, kw = decisions(False, (8, 6))
check("not pre-sm80, tf32 allowed (unchanged)", pre is False and ieee is False and kw["IEEE"] is False, f"{pre} {ieee} {kw}")
check("bytes decode below sm89 (unchanged)", decode == BYTES_E4M3, str(decode))

print("an Ada card: HIP off, (8, 9), and a Blackwell card (12, 0)")
for cap in ((8, 9), (12, 0)):
    pre, ieee, decode, kw = decisions(False, cap)
    check(f"{cap}: tf32 allowed and native float8 conversion (unchanged)", not ieee and decode == NATIVE, f"{ieee} {decode}")
pre, ieee, decode, kw = decisions(False, (12, 0), env_bits=True)
check("(12, 0) with ZETHUS_FP8_TRITON_DECODE=bits still reads bytes (unchanged)", decode == BYTES_E4M3, str(decode))
pre, ieee, decode, kw = decisions(True, (11, 0), env_bits=True)
check("gfx1100 with the override set reads bytes too", decode == BYTES_E4M3, str(decode))

print("the module no longer reads the raw capability")
source = (ROOT / "backend" / "engine" / "shared" / "kernels" / "fp8_w8a16_triton.py").read_text(encoding="utf-8")
check("no torch.cuda.get_device_capability left in fp8_w8a16_triton.py", "get_device_capability" not in source)

print("MUTANT: the old expression on the same device would have asked for tf32")
with Pinned(True, (11, 0)):
    old_pre_sm80 = torch.cuda.get_device_capability() < (8, 0)
check("old: pre_sm80 False at (11, 0) on HIP, so IEEE was False and tf32 was requested", old_pre_sm80 is False, str(old_pre_sm80))

print(f"\n[probe_hip_precision] {'ALL PASS' if not failures else str(failures) + ' FAILED'} (hygiene only: the behaviour proof is a card receipt)")
sys.exit(1 if failures else 0)

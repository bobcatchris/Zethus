"""Z-832: capture this wheel's exact torch CUDA randn stream as a host-test oracle.

The native Wan pipeline must reproduce the legacy engine's initial noise byte for byte to ever
meet the 1e-4 golden gate: the legacy path draws one torch.randn(..., float32, device=cuda,
generator=torch.Generator(device).manual_seed(seed)) (backend/engine/models/wan/any2video.py
1711) and consumes it as x_T. That stream is Philox4_32-10 through ATen's
distribution_elementwise_grid_stride_kernel, whose thread-element mapping this capture pins
empiratically - the wheel ships no kernel headers, so the captured bytes ARE the spec.

Writes native/tests/data/wan22_noise_golden.json: one entry per (seed, numel) holding every
float as its exact hex bits. GPU work happens only under the lease this script insists on.

Run:  python tools/ops/capture_wan22_noise.py            (refuses without the lease)
      python tools/ops/capture_wan22_noise.py --check    (host-only: validate the JSON's shape)
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "native" / "tests" / "data" / "wan22_noise_golden.json"

# Cases that pin the mapping. Full bits: a multiple of one full wave (1024 elements), a
# sub-wave size, an odd size, and a size whose grid (196 blocks at 256x4) exceeds the RX 7900
# XTX's 96 CUs, which discriminates an uncapped grid from one clamped to the SM count. The
# 1000003-element cases are pinned by sparse anchors only (first, last and strided elements):
# a wrong thread-element mapping scrambles nearly every element, so anchors prove as much as
# the full stream at a hundredth of the bytes.
FULL = ((12345, 64), (12345, 1024), (12345, 1000), (12345, 200000),
        (42, 1000), (0, 1024), (-7, 64), (0, 200000))
SPARSE = ((12345, 1000003), (42, 1000003), (-7, 1000003))
ANCHOR_STRIDE = 7919  # prime stride over the case, plus the first and last 64 elements


def anchors_for(numel: int) -> list[int]:
    seen: list[int] = []
    for i in list(range(64)) + list(range(numel - 64, numel)) + list(range(0, numel, ANCHOR_STRIDE)):
        if i not in seen:
            seen.append(i)
    return sorted(seen)


def bits_of(values) -> list[str]:
    return [f"{struct.unpack('<I', struct.pack('<f', float(v)))[0]:08x}" for v in values.tolist()]


def lease_held() -> bool:
    lock = ROOT / "Temp" / "gpu.lock"
    if not lock.is_file():
        return False
    try:
        record = json.loads(lock.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return record.get("agent") == "Argon" and bool(record.get("task"))


def capture() -> int:
    if not lease_held():
        print("[REFUSED] no Argon GPU lease is held; acquire one with tools/ops/gpu_lease.py", file=sys.stderr)
        return 2
    import torch  # the wheel under lease, nothing else

    entries = []
    for seed, numel in FULL + SPARSE:
        generator = torch.Generator(device="cuda")
        generator.manual_seed(seed)
        values = torch.randn(numel, dtype=torch.float32, device="cuda", generator=generator)
        host = values.cpu()
        if (seed, numel) in SPARSE:
            wanted = anchors_for(numel)
            entry = {"seed": seed, "numel": numel, "anchors": wanted, "bits": bits_of(host[wanted])}
        else:
            entry = {"seed": seed, "numel": numel, "bits": bits_of(host)}
        entries.append(entry)
        print(f"[CAPTURE] seed {seed} numel {numel} ({len(entry['bits'])} pinned)")
    record = {"schema": "zethus.wan22-noise-golden/1", "note": "torch CUDA randn F32 exact bits (hex per float), one Philox stream per (seed, numel); the spec for the native port",
              "torch": torch.__version__, "device": torch.cuda.get_device_name(0), "cases": entries}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(record), encoding="utf-8")
    print(f"[OK] {len(entries)} cases -> {OUT}")
    return 0


def check() -> int:
    record = json.loads(OUT.read_text(encoding="utf-8"))
    assert record["schema"] == "zethus.wan22-noise-golden/1"
    cases = record["cases"]
    assert {(c["seed"], c["numel"]) for c in cases} == set(FULL + SPARSE)
    for case in cases:
        wanted = case.get("anchors")
        if wanted is not None:
            assert len(wanted) == len(case["bits"])
            assert wanted == sorted(set(wanted)) and 0 <= wanted[-1] < case["numel"]
        else:
            assert len(case["bits"]) == case["numel"]
        assert all(len(b) == 8 and int(b, 16) < (1 << 32) for b in case["bits"])
    print(f"[OK] {len(cases)} cases, shapes valid, torch {record['torch']}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    return check() if args.check else capture()


if __name__ == "__main__":
    raise SystemExit(main())

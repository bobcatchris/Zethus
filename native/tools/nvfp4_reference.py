#!/usr/bin/env python3
"""The repository's portable NVFP4 reference decoder: torch only, no card needed.

It is the oracle the native decode is held to - native/tests/core/nvfp4_test.cpp holds native/core/src/nvfp4.cpp to the bytes in
native/tests/data/nvfp4_golden.json, which native/tools/nvfp4_golden.py makes with this decoder - so it lives with the tools and
not on a production import path. Until the Python quant handlers of the retired pipelines were deleted (handoff 2026-12-20) it was
``_dequantize_nvfp4_weight_torch`` in backend/app/quant/nvfp4_qtypes.py; the chain below is that function's portable path, verbatim,
without the CUDA-extension shortcut it took on a CUDA device.

  python native/tools/nvfp4_reference.py      # replays the checked-in golden through the decoder; every case must match bit for bit
"""
from __future__ import annotations

import base64
import json
import os
import sys

import numpy as np
import torch

LAYOUT_LEGACY = "legacy"            # the first value of a byte is its low nibble
LAYOUT_TENSORCORE = "tensorcore"    # the first value of a byte is its high nibble
BLOCK_SIZE = 16
_DEQUANT_SLICE_BYTES = 32 << 20     # temporaries of the portable dequantization for one slice of rows

_FP4_LUT_BASE = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)
_FP4_LUT_CACHE = {}
_FP4_BYTE_LUT_CACHE = {}


def fp4_lut(device, dtype):
    key = (device, dtype)
    lut = _FP4_LUT_CACHE.get(key)
    if lut is None:
        lut = _FP4_LUT_BASE.to(device=device, dtype=dtype)
        _FP4_LUT_CACHE[key] = lut
    return lut


def fp4_byte_lut(device, dtype):
    """Every byte to its two FP4 values: column 0 is the low nibble's, column 1 the high nibble's."""
    key = (device, dtype)
    byte_lut = _FP4_BYTE_LUT_CACHE.get(key)
    if byte_lut is None:
        lut16 = fp4_lut(device, dtype)
        b = torch.arange(256, device=device, dtype=torch.int32)
        byte_lut = torch.empty((256, 2), device=device, dtype=dtype)
        byte_lut[:, 0] = lut16[b & 0x0F]
        byte_lut[:, 1] = lut16[b >> 4]
        _FP4_BYTE_LUT_CACHE[key] = byte_lut
    return byte_lut


def deswizzle_nvfp4_scale(scale, in_features, block_size=BLOCK_SIZE, dtype=None):
    """The E4M3 block scales out of their 128 x 4 storage tiles, as (rows, in_features // block_size)."""
    k_groups = in_features // block_size
    if scale.shape[1] < k_groups:
        raise RuntimeError(
            f"NVFP4 scale shape mismatch: expected at least {k_groups} groups, got {scale.shape[1]}"
        )
    if scale.shape[1] > k_groups:
        scale = scale[:, :k_groups]

    m, _ = scale.shape
    m_tiles = (m + 128 - 1) // 128
    f = block_size * 4
    k_tiles = (in_features + f - 1) // f
    tmp = scale if dtype is None else scale.to(dtype)
    tmp = tmp.reshape(1, m_tiles, k_tiles, 32, 4, 4)
    tmp = tmp.permute(0, 1, 4, 3, 2, 5)
    out = tmp.reshape(m_tiles * 128, k_tiles * 4)
    return out[:m, :k_groups]


def dequantize_nvfp4_weight(weight_u8, weight_scale, input_global_scale, alpha, dtype, device,
                            block_size=BLOCK_SIZE, layout=LAYOUT_LEGACY):
    """Packed FP4 weight [rows, values // 2] uint8 to `dtype` [rows, values].

    `weight_scale` is the E4M3 block scale in its swizzled tiles, `alpha` the tensor scale and `input_global_scale` the
    activation scale the legacy layout multiplies in. FP4 value * block scale is exact in FP32 (FP64 for an FP64 output); the
    per-tensor factor rounds it once more, then the output dtype: value = lut[code] * e4m3(block scale) * tensor scale."""
    if weight_u8.device != device:
        weight_u8 = weight_u8.to(device)
    scale = weight_scale if weight_scale.device == device else weight_scale.to(device)
    if alpha.device != device:
        alpha = alpha.to(device)
    if input_global_scale.device != device:
        input_global_scale = input_global_scale.to(device)

    m, k_bytes = weight_u8.shape
    if scale.shape[0] < m:
        raise RuntimeError(f"NVFP4 scale row mismatch: expected at least {m} rows, got {scale.shape[0]}")
    compute = torch.promote_types(dtype, torch.float32)
    byte_lut = fp4_byte_lut(device, compute)
    if layout == LAYOUT_TENSORCORE:
        byte_lut = byte_lut.flip(1)  # tensorcore packing stores the first value of a byte in its high nibble
        factor = alpha.to(compute)
    else:
        factor = alpha.to(compute) * input_global_scale.to(compute)
    block_scale = deswizzle_nvfp4_scale(scale, k_bytes * 2, block_size=block_size)[:m]
    out = torch.empty((m, k_bytes * 2), dtype=dtype, device=device)
    step = max(1, _DEQUANT_SLICE_BYTES // (k_bytes * (4 + 2 * compute.itemsize)))  # int32 indices and two compute values per packed byte
    for start in range(0, m, step):
        rows = min(step, m - start)
        values = torch.nn.functional.embedding(weight_u8[start:start + rows].to(torch.int32), byte_lut).view(rows, -1, block_size)
        values.mul_(block_scale[start:start + rows].to(compute).unsqueeze(-1))
        torch.mul(values.view(rows, -1), factor, out=out[start:start + rows])
        del values
    return out


def replay_golden(path: str) -> int:
    """Decode every case of the checked-in golden and compare the bf16 bits. 0 when all match."""
    with open(path, "r", encoding="utf-8") as handle:
        doc = json.load(handle)
    failed = 0
    for case in doc["cases"]:
        rows, cols = case["rows"], case["cols"]
        weight = torch.from_numpy(np.frombuffer(base64.b64decode(case["packed_b64"]), dtype=np.uint8).reshape(rows, cols // 2).copy())
        # the generator hands the scales over as (rows, cols // 16) E4M3 values, cut from the layer's swizzled tiles
        scale = torch.from_numpy(np.frombuffer(base64.b64decode(case["scales_b64"]), dtype=np.uint8).reshape(rows, cols // 16).copy())
        scale = scale.view(torch.float8_e4m3fn)
        alpha = torch.tensor(np.uint32(case["tensor_scale_bits"]).view(np.float32).item(), dtype=torch.float32)
        out = dequantize_nvfp4_weight(weight, scale, torch.tensor(1.0), alpha, torch.bfloat16, torch.device("cpu"), BLOCK_SIZE,
                                      LAYOUT_TENSORCORE)
        got = out.contiguous().view(torch.int16).numpy().tobytes()
        ok = got == base64.b64decode(case["bf16_b64"])
        failed += 0 if ok else 1
        print(f"[{'PASS' if ok else 'FAIL'}] {case['name']}: {rows} x {cols}, bf16 bits {'match' if ok else 'DIFFER'}")
    print("ALL PASS" if not failed else f"{failed} FAILED")
    return 1 if failed else 0


if __name__ == "__main__":
    golden = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests", "data", "nvfp4_golden.json")
    sys.exit(replay_golden(golden))

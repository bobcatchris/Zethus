#!/usr/bin/env python3
"""Make native/tests/data/nvfp4_golden.json: NVFP4 layers cut from a real ComfyUI-format file, and what the repository's own Python
reference (backend/app/quant/nvfp4_qtypes.py, _dequantize_nvfp4_weight_torch, the portable CPU path, layout "tensorcore") decodes them to.

The C++ decode (native/core/src/nvfp4.cpp) is held to these bytes by native/tests/core/nvfp4_test.cpp. Nothing here needs a card.

    CUDA_VISIBLE_DEVICES= venv-cuda/bin/python native/tools/nvfp4_golden.py <checkpoint.safetensors> [--out PATH]

The cases (all bf16 output, one rounding after the float32 product, exactly what the reference's torch.mul(..., out=bf16) does):
  tile        rows 0..127, 64 values per row of a real layer: one 128 x 64 tile of the scales' swizzle
  two_by_two  rows 0..255, 128 values per row: four tiles (m 0..1, k 0..1) taken from the real layer's own swizzled storage in tile order
  deep        a different layer (a feed-forward output, 14,336 inputs) cut to 128 rows by 192 values: three k tiles
  random      seeded random nibbles and random scale bytes (subnormal, negative and large exponents included, NaN left out), tensor scale 0.37
"""
import argparse
import base64
import json
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "backend"))

import torch  # noqa: E402

from app.quant import nvfp4_qtypes as reference  # noqa: E402

TILE = 512  # bytes of one swizzle tile: 128 rows x 4 groups of 16 values


def read_header(path):
    with open(path, "rb") as handle:
        (n,) = struct.unpack("<Q", handle.read(8))
        header = json.loads(handle.read(n))
    return header, 8 + n


def tensor_bytes(path, header, base, name):
    entry = header[name]
    begin, end = entry["data_offsets"]
    return np.fromfile(path, dtype=np.uint8, count=end - begin, offset=base + begin), entry["shape"]


def b64(array):
    return base64.b64encode(np.ascontiguousarray(array).tobytes()).decode("ascii")


def decode_reference(weight, scale_flat, rows, cols, alpha):
    """weight [rows, cols/2] uint8, scale_flat the swizzled bytes, alpha float32 -> bf16 bits [rows, cols] (uint16)."""
    w = torch.from_numpy(np.ascontiguousarray(weight))
    sc = torch.from_numpy(np.ascontiguousarray(scale_flat)).view(torch.float8_e4m3fn).reshape(rows, cols // 16)
    out = reference._dequantize_nvfp4_weight_torch(
        w, sc, torch.tensor(1.0), torch.tensor(alpha, dtype=torch.float32), torch.bfloat16, torch.device("cpu"), 16, "tensorcore")
    return out.view(torch.int16).numpy().astype(np.uint16)


def case(name, layer, rows, cols, weight, scale_flat, alpha):
    expected = decode_reference(weight, scale_flat, rows, cols, alpha)
    return {
        "name": name,
        "layer": layer,
        "rows": rows,
        "cols": cols,
        "tensor_scale_bits": int(np.float32(alpha).view(np.uint32)),
        "packed_b64": b64(weight),
        "scales_b64": b64(scale_flat),
        "bf16_b64": b64(expected),
    }


def cut(path, header, base, layer, rows, cols):
    weight, wshape = tensor_bytes(path, header, base, layer + ".weight")
    scale, sshape = tensor_bytes(path, header, base, layer + ".weight_scale")
    alpha_raw, _ = tensor_bytes(path, header, base, layer + ".weight_scale_2")
    alpha = float(np.frombuffer(alpha_raw.tobytes(), dtype="<f4")[0])
    full_rows, full_kbytes = wshape
    full_k = full_kbytes * 2
    full_k_tiles = (full_k + 63) // 64
    k_tiles = cols // 64
    m_tiles = rows // 128
    weight = weight.reshape(full_rows, full_kbytes)[:rows, : cols // 2]
    tiles = []
    for m in range(m_tiles):
        for k in range(k_tiles):
            begin = (m * full_k_tiles + k) * TILE
            tiles.append(scale[begin : begin + TILE])
    return weight, np.concatenate(tiles), alpha


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--out", default=os.path.join(ROOT, "native", "tests", "data", "nvfp4_golden.json"))
    args = parser.parse_args()
    header, base = read_header(args.checkpoint)
    header.pop("__metadata__", None)

    cases = []
    layer = "blocks.0.attn.qkv_proj"
    w, s, a = cut(args.checkpoint, header, base, layer, 128, 64)
    cases.append(case("tile", layer, 128, 64, w, s, a))
    layer = "blocks.7.mlp.fc1"
    w, s, a = cut(args.checkpoint, header, base, layer, 256, 128)
    cases.append(case("two_by_two", layer, 256, 128, w, s, a))
    layer = "blocks.30.mlp.fc2"
    w, s, a = cut(args.checkpoint, header, base, layer, 128, 192)
    cases.append(case("deep", layer, 128, 192, w, s, a))

    rng = np.random.default_rng(20261107)
    rows, cols = 128, 128
    weight = rng.integers(0, 256, size=(rows, cols // 2), dtype=np.uint8)
    scale = rng.integers(0, 256, size=(rows // 128) * (cols // 64) * TILE, dtype=np.uint8)
    scale[(scale & 0x7F) == 0x7F] = 0x38  # E4M3 has a NaN at 0x7F and 0xFF; real files have none, and a NaN's payload is not a thing to pin
    cases.append(case("random", "synthetic", rows, cols, weight, scale, 0.37))

    out = {
        "format": "nvfp4_comfy_quant_v1",
        "source": os.path.basename(args.checkpoint),
        "reference": "backend/app/quant/nvfp4_qtypes.py:_dequantize_nvfp4_weight_torch (layout tensorcore, bf16 out), torch " + torch.__version__,
        "rules": "first value of a byte in the high nibble; sign is bit 3 of the code; block scale in 128 x 4 swizzled tiles; value = lut[code] * e4m3(block scale) * tensor_scale",
        "cases": cases,
    }
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(out, handle, indent=1)
        handle.write("\n")
    print("wrote", args.out, os.path.getsize(args.out), "bytes,", len(cases), "cases")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Make native/tests/data/w4a8_golden.json: W4A8 layers cut from a real file (comfy_quant format "asym_w4a8_int8"), and the int8 rows the
repository's own Python decode (backend/engine/shared/qtypes/asym_w4a8_int8.py, _decode_w4a8_torch, the portable CPU path) forms from them.

The C++ decode (native/formats/src/w4a8.cpp) is held to these bytes by native/tests/formats/w4a8_test.cpp. Nothing here needs a card. The module
that holds the reference imports a quantization library the test environment does not carry, so the one function is taken out of its source
with `ast` and run as it is (it uses torch only).

    CUDA_VISIBLE_DEVICES= venv-cuda/bin/python native/tools/w4a8_golden.py <checkpoint.safetensors> [--out PATH]

The cases:
  qkv_cut     rows 0..63, 512 values per row of a real attention projection (the codebook and the scales are the file's)
  fc2_cut     a different layer (a feed-forward output, 14,336 inputs) cut to 32 rows by 768 values
  ties        a codebook of half-integers over the scale 1.0 (every product is a tie or exact: rint goes to even), then scales 2.0 and 0.25
  saturation  a wide codebook over large scales: values past +-127 clamp to +-127 (never -128)
  random      seeded random indices and scale bytes (subnormals and large exponents included, NaN left out), a random codebook
"""
import argparse
import ast
import base64
import json
import os
import struct

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
REFERENCE = os.path.join(ROOT, "backend", "engine", "shared", "qtypes", "asym_w4a8_int8.py")


def load_reference():
    with open(REFERENCE, "r", encoding="utf-8") as handle:
        tree = ast.parse(handle.read())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_decode_w4a8_torch")
    namespace = {"torch": torch}
    exec(compile(ast.Module(body=[node], type_ignores=[]), REFERENCE, "exec"), namespace)
    return namespace["_decode_w4a8_torch"]


def read_header(path):
    with open(path, "rb") as handle:
        (n,) = struct.unpack("<Q", handle.read(8))
        header = json.loads(handle.read(n))
    return header, 8 + n


def tensor(path, header, base, name, dtype):
    entry = header[name]
    begin, end = entry["data_offsets"]
    raw = np.fromfile(path, dtype=np.uint8, count=end - begin, offset=base + begin)
    return raw, entry["shape"]


def b64(array):
    return base64.b64encode(np.ascontiguousarray(array).tobytes()).decode("ascii")


def decode(reference, packed, scales, codebook, rows, cols):
    q = torch.from_numpy(np.ascontiguousarray(packed.reshape(rows, cols // 2)).view(np.int8))
    s = torch.from_numpy(np.ascontiguousarray(scales.reshape(rows, cols // 16))).view(torch.float8_e4m3fn)
    cb = torch.from_numpy(np.ascontiguousarray(codebook, dtype=np.float32))
    return reference(q, s, cb, 16).numpy().astype(np.int8)


def case(reference, name, layer, rows, cols, packed, scales, codebook):
    out = decode(reference, packed, scales, codebook, rows, cols)
    return {
        "name": name,
        "layer": layer,
        "rows": rows,
        "cols": cols,
        "codebook_b64": b64(np.asarray(codebook, dtype="<f4")),
        "packed_b64": b64(packed),
        "scales_b64": b64(scales),
        "int8_b64": b64(out),
    }


def cut(path, header, base, layer, rows, cols):
    packed, pshape = tensor(path, header, base, layer + ".weight", np.uint8)
    scales, sshape = tensor(path, header, base, layer + ".weight_s_rel", np.uint8)
    cb_raw, _ = tensor(path, header, base, layer + ".weight_codebook", np.uint8)
    codebook = np.frombuffer(cb_raw.tobytes(), dtype="<f4").copy()
    full_rows, full_kbytes = pshape
    groups = sshape[1]
    packed = packed.reshape(full_rows, full_kbytes)[:rows, : cols // 2].copy()
    scales = scales.reshape(full_rows, groups)[:rows, : cols // 16].copy()
    return packed, scales, codebook


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--out", default=os.path.join(ROOT, "native", "tests", "data", "w4a8_golden.json"))
    args = parser.parse_args()
    reference = load_reference()
    header, base = read_header(args.checkpoint)
    header.pop("__metadata__", None)

    cases = []
    layer = "blocks.0.attn.qkv_proj"
    p, s, c = cut(args.checkpoint, header, base, layer, 64, 512)
    cases.append(case(reference, "qkv_cut", layer, 64, 512, p, s, c))
    layer = "blocks.30.mlp.fc2"
    p, s, c = cut(args.checkpoint, header, base, layer, 32, 768)
    cases.append(case(reference, "fc2_cut", layer, 32, 768, p, s, c))

    rng = np.random.default_rng(20261107)

    # ties: the codebook is the 16 half-integers -4.0 .. 3.5; scale bytes 0x38 (1.0), 0x40 (2.0), 0x28 (0.25) alternate by row
    rows, cols = 24, 128
    packed = rng.integers(0, 256, size=(rows, cols // 2), dtype=np.uint8)
    scales = np.empty((rows, cols // 16), dtype=np.uint8)
    for r in range(rows):
        scales[r, :] = (0x38, 0x40, 0x28)[r % 3]
    codebook = (np.arange(16, dtype=np.float32) - 8.0) * 0.5
    cases.append(case(reference, "ties", "synthetic", rows, cols, packed, scales, codebook))

    # saturation: |codebook| up to 12 over scale bytes that make products far past 127
    rows, cols = 16, 64
    packed = rng.integers(0, 256, size=(rows, cols // 2), dtype=np.uint8)
    scales = rng.integers(0x50, 0x7E, size=(rows, cols // 16), dtype=np.uint8)  # 2^4 .. 448 positive
    codebook = np.linspace(-12.0, 12.0, 16).astype(np.float32)
    cases.append(case(reference, "saturation", "synthetic", rows, cols, packed, scales, codebook))

    rows, cols = 64, 256
    packed = rng.integers(0, 256, size=(rows, cols // 2), dtype=np.uint8)
    scales = rng.integers(0, 256, size=(rows, cols // 16), dtype=np.uint8)
    scales[(scales & 0x7F) == 0x7F] = 0x38  # E4M3 has a NaN at 0x7F and 0xFF; real files have none, and a NaN's payload is not a thing to pin
    codebook = rng.normal(0.0, 0.7, size=16).astype(np.float32)
    cases.append(case(reference, "random", "synthetic", rows, cols, packed, scales, codebook))

    out = {
        "format": "asym_w4a8_int8_v1",
        "source": os.path.basename(args.checkpoint),
        "reference": "backend/engine/shared/qtypes/asym_w4a8_int8.py:_decode_w4a8_torch (group 16), torch " + torch.__version__,
        "rules": "first value of a byte (even column) in the low nibble; q = clamp(rint(codebook[index] * e4m3(s_rel[row, col / 16])), -127, 127)",
        "cases": cases,
    }
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(out, handle, indent=1)
        handle.write("\n")
    print("wrote", args.out, os.path.getsize(args.out), "bytes,", len(cases), "cases")


if __name__ == "__main__":
    main()

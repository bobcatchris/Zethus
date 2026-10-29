"""Compare two staged-text safetensors files tensor by tensor (needs numpy; no GPU).

usage: text_compare.py A.safetensors B.safetensors
Reports shapes, whether the hidden states are bit-identical, the largest absolute difference if not, and
whether the attention masks agree as 0/1 values (their dtypes may differ: F32 from the gateway stager,
I64 from the scratch stager)."""
import hashlib
import json
import struct
import sys

import numpy as np


def load(path):
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
        base = 8 + n
        out = {}
        for name, info in header.items():
            if name == "__metadata__":
                continue
            begin, end = info["data_offsets"]
            f.seek(base + begin)
            dtype = {"F32": "<f4", "I64": "<i8", "F64": "<f8", "I32": "<i4", "U8": "u1"}[info["dtype"]]
            out[name] = (info["dtype"], info["shape"], np.frombuffer(f.read(end - begin), dtype=dtype))
    return out


a, b = load(sys.argv[1]), load(sys.argv[2])
ha, hb = a["hidden_states"], b["hidden_states"]
print("hidden_states A:", ha[0], ha[1], "B:", hb[0], hb[1])
same_size = ha[2].size == hb[2].size
print("same element count:", same_size)
if same_size:
    equal = bool(np.array_equal(ha[2], hb[2]))
    print("hidden states bit-identical:", equal)
    print("sha256 A:", hashlib.sha256(ha[2].tobytes()).hexdigest())
    print("sha256 B:", hashlib.sha256(hb[2].tobytes()).hexdigest())
    if not equal:
        diff = np.abs(ha[2].astype(np.float64) - hb[2].astype(np.float64))
        print("max abs diff:", float(diff.max()), "| differing elements:", int((diff > 0).sum()), "of", diff.size)
        print("abs max A:", float(np.abs(ha[2]).max()), "B:", float(np.abs(hb[2]).max()))
ma, mb = a.get("attention_mask"), b.get("attention_mask")
if ma is not None and mb is not None:
    va, vb = ma[2].astype(np.int64), mb[2].astype(np.int64)
    print("masks agree:", bool(np.array_equal(va, vb)), "| prompt tokens A:", int(va.sum()), "B:", int(vb.sum()))
else:
    print("mask present A:", ma is not None, "B:", mb is not None)

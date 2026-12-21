"""CRC-32 of whole NVFP4 layers decoded to bf16 by the repository's Python reference (layout "tensorcore"), for comparison with the
native decode: native/build .../nvfp4_reader_test whole_layers prints the same numbers for the same stems (ZETHUS_NVFP4_REAL_FILE names the file).

usage (from the repository root):  python native/tools/nvfp4_layer_crc.py <checkpoint.safetensors> <stem> [<stem> ...]
"""
import os, sys, json, struct, zlib, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nvfp4_reference as ref
path = sys.argv[1]
f = open(path, "rb"); n = struct.unpack("<Q", f.read(8))[0]; hdr = json.loads(f.read(n)); base = 8 + n
def tensor(name, np_dtype):
    m = hdr[name]; a, b = m["data_offsets"]
    return np.fromfile(path, dtype=np_dtype, count=(b - a) // np.dtype(np_dtype).itemsize, offset=base + a), m["shape"]
for stem in sys.argv[2:]:
    w, ws = tensor(stem + ".weight", np.uint8); sc, ss = tensor(stem + ".weight_scale", np.uint8); a2, _ = tensor(stem + ".weight_scale_2", np.float32)
    wt = torch.from_numpy(w.reshape(ws)); st = torch.from_numpy(sc.reshape(ss)).view(torch.float8_e4m3fn)
    out = ref.dequantize_nvfp4_weight(wt, st, torch.tensor(1.0), torch.tensor(float(a2[0])), torch.bfloat16, torch.device("cpu"), 16, "tensorcore")
    b = out.contiguous().view(torch.int16).numpy().tobytes()
    print(stem, list(out.shape), "crc32 %08x" % (zlib.crc32(b) & 0xffffffff), flush=True)

"""Stage A acceptance (docs/NATIVE_DIT2D_PLAN.md): assert the real int8 ConvRot checkpoint
shapes the native DiT loader will target. Safetensors HEADERS only - no weights, no torch,
no GPU, no worker. A missing checkpoint is a SKIP, not a pass.

    python tools/ops/probe_native_dit2d_shapes.py
"""
from __future__ import annotations

import json
import re
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

EXPECT = {
    "qwen21_turbo": {
        "path": "ckpts/qwen_2_1/qwen-image-2.1-turbo-int8-convrot.safetensors",
        "blocks": 32,
        "prefix": "transformer_blocks",
        "modules": {
            "attn.to_q.weight": [4096, 4096],
            "attn.to_k.weight": [4096, 4096],
            "attn.to_v.weight": [4096, 4096],
            "attn.to_out.0.weight": [4096, 4096],
            "img_mlp.gate_layer.weight": [12288, 4096],
            "img_mlp.proj.weight": [12288, 4096],
            "img_mlp.out.weight": [4096, 12288],
        },
        "dtypes": {"I8", "F32", "BF16"},
    },
    "qwen21_base": {
        "path": "ckpts/qwen_2_1/qwen_image_21_7B_int8_convrot.safetensors",
        "blocks": 32,
        "prefix": "transformer_blocks",
        "modules": {
            "attn.to_q.weight": [4096, 4096],
            "img_mlp.out.weight": [4096, 12288],
        },
        "dtypes": {"I8", "F32", "BF16", "U8"},
    },
    "qwen21_noctq": {
        "path": "ckpts/qwen_2_1/NoctQ_V4_int8_convrot.safetensors",
        "blocks": 32,
        "prefix": "transformer_blocks",
        "modules": {
            "attn.to_q.weight": [4096, 4096],
            "img_mlp.out.weight": [4096, 12288],
        },
        "dtypes": {"I8", "F32", "BF16", "U8"},
    },
    "krea2_turbo": {
        "path": "ckpts/krea/Krea2Turbo_quanto_bf16_int8.safetensors",
        "blocks": 28,
        "prefix": "blocks",
        "modules": {
            "attn.wq.weight": [6144, 6144],
            "mlp.down.weight": [6144, 16384],
        },
        "dtypes": {"I8", "BF16"},
        "quanto": True,
    },
    "krea2_raw": {
        "path": "ckpts/krea/Krea2Raw_quanto_bf16_int8.safetensors",
        "blocks": 28,
        "prefix": "blocks",
        "modules": {
            "attn.wq.weight": [6144, 6144],
            "mlp.down.weight": [6144, 16384],
        },
        "dtypes": {"I8", "BF16"},
        "quanto": True,
    },
    "krea_noct": {
        "path": "ckpts/krea/KreaNoct_V4_int8_convrot.safetensors",
        "blocks": 28,
        "prefix": "blocks",
        "modules": {
            "attn.wq.weight": [6144, 6144],
            "attn.wk.weight": [1536, 6144],
            "attn.wv.weight": [1536, 6144],
            "attn.wo.weight": [6144, 6144],
            "attn.gate.weight": [6144, 6144],
            "mlp.gate.weight": [16384, 6144],
            "mlp.up.weight": [16384, 6144],
            "mlp.down.weight": [6144, 16384],
        },
        "dtypes": {"I8", "F32", "BF16", "U8"},
    },
}


def header(path: Path) -> dict:
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        raw = json.loads(f.read(n))
    return {k: v for k, v in raw.items() if k != "__metadata__"}


def main() -> int:
    checked = skipped = failed = 0
    for family, want in EXPECT.items():
        path = ROOT / want["path"]
        if not path.is_file():
            print(f"SKIP  {family}: {want['path']} is not installed")
            skipped += 1
            continue
        h = header(path)
        problems = []
        ids = set()
        for name, meta in h.items():
            m = re.match(rf"^{want['prefix']}\.(\d+)\.", name)
            if m:
                ids.add(int(m.group(1)))
        if ids != set(range(want["blocks"])):
            problems.append(f"block ids {min(ids) if ids else None}..{max(ids) if ids else None} != 0..{want['blocks'] - 1}")
        for module, shape in want["modules"].items():
            name = f"{want['prefix']}.0.{module}"
            if want.get("quanto"):
                wname, sname = name + "._data", name + "._scale"
            else:
                wname, sname = name, name + "_scale"
            if wname not in h:
                problems.append(f"missing {wname}")
            elif h[wname]["shape"] != shape:
                problems.append(f"{wname} shape {h[wname]['shape']} != {shape}")
            if sname not in h:
                problems.append(f"missing {sname}")
            elif h[sname]["shape"] != [shape[0], 1]:
                problems.append(f"{sname} shape {h[sname]['shape']} != [{shape[0]}, 1]")
        dtypes = {v.get("dtype") for v in h.values()}
        if not want["dtypes"] <= dtypes:
            problems.append(f"dtypes {sorted(dtypes)} missing {sorted(want['dtypes'] - dtypes)}")
        if problems:
            failed += 1
            print(f"FAIL  {family}: " + "; ".join(problems))
        else:
            checked += 1
            print(f"PASS  {family}: {want['blocks']} blocks, {len(h)} tensors, module shapes and dtypes match")
    print(f"\n{checked} checked, {skipped} skipped, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Generate the committed Qwen3.5 vision-tower golden (the Prompt+ enhancer's eyes).

The native vision tower (native/core/src/qwen35_vision.cpp) must reproduce the vendored reference
Qwen3_5VisionModel (backend/engine/shared/prompt_enhancer/qwen3_5/modeling_qwen3_5.py) on the same picture.
This script is the reference side: it builds the fixed 64x64 image the test uses (a horizontal gradient, 8-bit
column values u8 = round(x * 255 / 63), read as floats v = u8 / 127.5 - 1, which is the processor's rescale +
normalize with mean/std 0.5), patchifies it in the Qwen2VLImageProcessorFast layout, runs the reference tower in
float32 on the CPU and writes the merged features to native/tests/data/qwen35_vision_64x64_golden.f32
(float32 little-endian, [4, 4096], merged-block order). qwen9b_text_test's
qwen35_vision.the_tower_matches_the_reference_features_on_a_gradient reads that golden.

The golden is committed; this generator is run by hand to refresh it. The ctest needs no Python at run time.
Checkpoints resolve through ZETHUS_CKPTS_DIR or <repo>/ckpts, like the other gen_* scripts.

Run:  backend/.venv/Scripts/python.exe tools/ops/gen_qwen35_vision_golden.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
ENGINE = REPO / "backend" / "engine"
CKPT_DIR = Path(os.environ.get("ZETHUS_CKPTS_DIR", str(REPO / "ckpts"))) / "encoders" / "Qwen3_5_9B_Abliterated"
OUT = REPO / "native" / "tests" / "data" / "qwen35_vision_64x64_golden.f32"
SIDE = 64
PATCH = 16
MERGE = 2

sys.path.insert(0, str(ENGINE))


def build_input() -> np.ndarray:
    """[SIDE, SIDE, 3] float32 in [-1, 1]: u8 = round(x * 255 / 63), v = u8 / 127.5 - 1, same in every channel."""
    rgb = np.zeros((SIDE, SIDE, 3), dtype=np.float32)
    for x in range(SIDE):
        u8 = int(round(x * 255.0 / (SIDE - 1)))
        v = np.float32(np.float32(u8) / np.float32(127.5) - np.float32(1.0))
        rgb[:, x, :] = v
    return rgb


def patchify(rgb: np.ndarray) -> torch.Tensor:
    """The processor's layout: (grid_t, merge_h_block, merge_w_block, merge_h, merge_w, channel, temporal, patch_h, patch_w)."""
    gh = gw = SIDE // PATCH
    mh, mw = gh // MERGE, gw // MERGE
    chw = torch.from_numpy(rgb).permute(2, 0, 1).contiguous().float()        # [3, 64, 64]
    t2 = chw.unsqueeze(1).repeat(1, 2, 1, 1)                                # [3, 2, 64, 64]: temporal_patch_size 2
    v = t2.view(3, 2, mh, MERGE, PATCH, mw, MERGE, PATCH)
    v = v.permute(2, 5, 3, 6, 0, 1, 4, 7)                                  # (mh, mw, ih, iw, c, t, ph, pw)
    return v.reshape(mh * mw * MERGE * MERGE, 3 * 2 * PATCH * PATCH).contiguous()


def main() -> None:
    from safetensors.torch import load_file
    from shared.prompt_enhancer.qwen3_5 import modeling_qwen3_5 as M
    from shared.prompt_enhancer.qwen3_5.configuration_qwen3_5 import Qwen3_5VisionConfig

    cfg_d = json.loads((CKPT_DIR / "config.json").read_text(encoding="utf-8"))["vision_config"]
    cfg_d = {k: v for k, v in cfg_d.items() if k != "model_type"}
    cfg = Qwen3_5VisionConfig(**cfg_d)
    model = M.Qwen3_5VisionModel(cfg)
    sd = load_file(str(CKPT_DIR / "Qwen3.5-9B-vision_bf16.safetensors"))
    sub = {k[len("model.visual."):]: v for k, v in sd.items() if k.startswith("model.visual.")}
    missing, unexpected = model.load_state_dict(sub, strict=False)
    print("missing:", [m for m in missing if "rotary" not in m and "inv_freq" not in m][:10], "| unexpected:", list(unexpected)[:10])
    model = model.to(torch.float32).eval()

    rgb = build_input()
    pv = patchify(rgb)
    grid = torch.tensor([[1, SIDE // PATCH, SIDE // PATCH]], dtype=torch.long)
    # The reference block routes non-flash attention through shared.attention.pay_attention, which wants a CUDA
    # device and (in the vendored engine) mmgp.cuda_graphs; on this CPU golden run stand in plain float32
    # scaled_dot_product_attention (same math, no dispatcher) by registering a stub module under that name.
    import types

    import torch.nn.functional as F

    def _cpu_pay_attention(qkv, softmax_scale=None, causal=False, **kw):
        q, k, v = qkv
        o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=causal, scale=softmax_scale)
        return o.transpose(1, 2)

    _attn_stub = types.ModuleType("shared.attention")
    _attn_stub.pay_attention = _cpu_pay_attention
    _attn_stub.get_supported_attention_modes = lambda: ["sdpa"]
    sys.modules["shared.attention"] = _attn_stub
    with torch.inference_mode():
        out = model(hidden_states=pv, grid_thw=grid)
    merged = out.pooler_output.float().cpu().numpy()
    print("merged shape:", merged.shape, "mean", float(merged.mean()), "std", float(merged.std()))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    merged.astype("<f4").tofile(OUT)
    print("wrote", OUT, OUT.stat().st_size, "bytes")


if __name__ == "__main__":
    main()

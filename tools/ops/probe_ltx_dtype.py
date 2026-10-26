"""CPU-only probe for the LTX text-path dtype collision (Z-003).

Builds the real reference ``GemmaFeaturesExtractorProjLinear`` and ``Embeddings1DConnector`` classes at
tiny dimensions in bf16 (the dtype their checkpoints load as), feeds them fp32 hidden states (what a
promoted int8 ConvRot Gemma emits), and records what happens:

1. without a guard   -> the collision, reproduced (matmul dtype mismatch or a connector left in fp32);
2. with the guard    -> ``engine_bridge._guard_input_dtype`` casts at the module boundary and both
                        modules return bf16.

Needs no GPU and no checkpoints, so it is safe to run while a generation is in flight.

    python tools/ops/probe_ltx_dtype.py
Exit code 0 only when the guarded run is correct.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "backend"))

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")        # CPU only, on purpose
os.environ.setdefault("HIP_VISIBLE_DEVICES", "")

import torch  # noqa: E402

from app.engine import engine_bridge  # noqa: E402

engine_bridge.set_environment_defaults()                 # puts the reference engine on sys.path

from mmgp import offload  # noqa: E402

offload.shared_state["_attention"] = "sdpa"              # the connector's attention reads this; sdpa runs on CPU
offload.shared_state["_attention_fallback"] = "sdpa"

from models.ltx2.ltx_core.text_encoders.gemma.embeddings_connector import Embeddings1DConnector  # noqa: E402
from models.ltx2.ltx_core.text_encoders.gemma.feature_extractor import GemmaFeaturesExtractorProjLinear  # noqa: E402

LAYERS, EMBED, VIDEO_DIM, AUDIO_DIM, SEQ, REGISTERS = 3, 16, 32, 16, 8, 4
BF16, FP32 = torch.bfloat16, torch.float32


def build_projection():
    flat = EMBED * LAYERS
    module = GemmaFeaturesExtractorProjLinear(
        video_aggregate_embed=torch.nn.Linear(flat, VIDEO_DIM, bias=True),
        audio_aggregate_embed=torch.nn.Linear(flat, AUDIO_DIM, bias=True),
        embedding_dim=EMBED)
    return module.to(BF16).eval()


def build_connector():
    # same switches as the shipped LTX-2.5 connectors: learnable registers + gated attention
    module = Embeddings1DConnector(attention_head_dim=8, num_attention_heads=4, num_layers=2,
                                   num_learnable_registers=REGISTERS, apply_gated_attention=True)
    return module.to(BF16).eval()


def hidden_states(dtype):
    gen = torch.Generator().manual_seed(7)
    return tuple(torch.randn(1, SEQ, EMBED, generator=gen).to(dtype) for _ in range(LAYERS))


def additive_mask(dtype):
    keep = torch.ones(1, SEQ, dtype=torch.int64)
    keep[:, :2] = 0                                      # left padding, as the tokenizer produces it
    mask = (keep - 1).to(dtype).reshape(1, 1, 1, SEQ) * torch.finfo(dtype).max
    return keep, mask


def attempt(label, fn):
    try:
        out = fn()
        dtypes = [str(t.dtype).replace("torch.", "") for t in (out if isinstance(out, (tuple, list)) else (out,))
                  if torch.is_tensor(t)]
        print(f"    {label}: ok, output dtypes {dtypes}")
        return out, None
    except Exception as exc:                              # the point of the probe is to see these
        print(f"    {label}: RAISED {type(exc).__name__}: {str(exc).splitlines()[0][:110]}")
        return None, exc


def main() -> int:
    ok = True
    keep, _ = additive_mask(BF16)

    print("[1] projection, fp32 hidden states, no guard")
    projection = build_projection()
    _, unguarded_proj_error = attempt("GemmaFeaturesExtractorProjLinear",
                                      lambda: projection(hidden_states(FP32), keep, padding_side="left"))

    print("[2] connector, fp32 input, no guard")
    connector = build_connector()
    _, mask_bf16 = additive_mask(BF16)
    unguarded_conn_out, unguarded_conn_error = attempt(
        "Embeddings1DConnector", lambda: connector(torch.randn(1, SEQ, VIDEO_DIM), mask_bf16))

    print("[3] same inputs with engine_bridge._guard_input_dtype installed")
    guards = [engine_bridge._guard_input_dtype("text projection", projection, BF16),
              engine_bridge._guard_input_dtype("video connector", connector, BF16)]
    video, guarded_proj_err = attempt("GemmaFeaturesExtractorProjLinear",
                                      lambda: projection(hidden_states(FP32), keep, padding_side="left"))
    ctx, guarded_conn_err = attempt(
        "Embeddings1DConnector", lambda: connector(torch.randn(1, SEQ, VIDEO_DIM), mask_bf16))

    proj_ok = guarded_proj_err is None and video[0].dtype == BF16 and video[1].dtype == BF16
    conn_ok = guarded_conn_err is None and ctx[0].dtype == BF16 and bool(torch.isfinite(ctx[0].float()).all())
    ok = proj_ok and conn_ok and all(g["casts"] >= 1 for g in guards)

    print("[4] bf16 input is passed through untouched (no cast, no copy)")
    before = [g["casts"] for g in guards]
    attempt("projection bf16", lambda: projection(hidden_states(BF16), keep, padding_side="left"))
    untouched = [g["casts"] for g in guards][0] == before[0]
    ok = ok and untouched

    print("\n=== summary ===")
    print(f"  collision reproduced without guard : projection={unguarded_proj_error is not None}, "
          f"connector={'raised' if unguarded_conn_error is not None else 'ran (check dtype above)'}")
    print(f"  guarded projection bf16 + finite   : {proj_ok}")
    print(f"  guarded connector  bf16 + finite   : {conn_ok}")
    print(f"  bf16 input not recast              : {untouched}")
    print(f"  guard tallies                      : "
          f"{[(g['name'], g['calls'], g['casts'], sorted(g['from'])) for g in guards]}")
    print("PROBE PASS" if ok else "PROBE FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    with torch.inference_mode():                         # the pipelines never run with autograd; the attention edits views in place
        sys.exit(main())

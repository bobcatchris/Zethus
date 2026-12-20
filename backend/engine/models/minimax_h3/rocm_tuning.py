# Copyright (c) 2026 the mmgp author - part of Zethus, Zethus Community License 2.0 (see LICENSE.txt)
"""AMD RDNA3 (ROCm, gfx11) fast paths for exactly two MiniMax H3 profiles: `minimax_h3_fl2va_eros_nvfp4` and `minimax_h3_fl2va_veda`.

Nothing here changes what is computed; each path computes the same tensors with fewer launches, fewer redundant passes over the weights
or a faster kernel. Every other H3 architecture/profile and every other model family never sees it: the paths are switched on per
transformer by `apply()` (called from `model_factory` for those two `model_type`s on a HIP build) and each one falls back to the code it
replaces whenever its preconditions do not hold (other weight formats, other attention modes, other devices).

`WGP_H3_ROCM_TUNING=0` turns all of it off (the unmodified paths then run).

Paths
-----
* flash_attention: the profile's `flash` attention mode (aiter's Triton kernel on ROCm) runs the repo's from-scratch HIP/WMMA flash kernel
  (shared/kernels/hip_flash.py, same bf16-P / fp32-accumulate numerics, 87 vs 107 ms at the 15,055-token H3 shape) through the model's
  `attention_fn` hook, falling back to the dispatcher's own flash path for anything the kernel declines.
* K-major weights: `F.linear(x, W)` with W (out, in) is the "TN" GEMM, which rocBLAS runs at 64-78 TFLOP/s on the H3 shapes on this GPU,
  while the same product as `x @ W^T` with W^T materialised (in, out) runs at 83-93 TFLOP/s (dev_gemm_probe.py). Every Linear of a DiT
  block is therefore computed as a plain `x @ Wt`: an NVFP4 weight is dequantised exactly as `_nvfp4_linear` does on ROCm but written
  transposed by the same pass (nvfp4_kmajor.py, bit-identical to dequantise + transpose); a bf16 weight is transposed by a tiled copy
  (torch's own transpose copy runs at a few % of memory speed on this GPU). LoRAs, biases, AWQ pre-scales and other weight formats keep
  the module's own forward.
* q/k/v rows (Eros profile only): attention_kit computes q, k and v through mmgp's row projections and never calls the Linears' forward, so the
  hook above did not reach them: they ran on the fused W4A16 Triton kernel at ~59 TFLOP/s instead of ~100. `_KMajorRowProjection` runs them
  as `x @ Wt` too, with the weight built exactly as the W4A16 kernel builds it in registers (nvfp4_kmajor.py, exact=True: unrounded fp32
  per-tensor factor), so the GEMM operands are the same bits and only the fp32 accumulation order differs. `WGP_H3_QKV_KMAJOR=0` turns it off.
* Held blocks: under `WGP_SYNC_TRANSFERS=1` MMGP streams all 50 blocks (13.6 GB) through the GPU at every step and plans no VRAM preload. After
  the first pass of a load, the blocks that fit beside that pass's measured peak under a dedicated-VRAM target (21,280 MB = 20.8 GB on a 24 GB
  card, the WDDM paging cliff being ~22.8 GB; 13,280 MB on a 16 GB card; `WGP_H3_TARGET_VRAM_MB`) are kept in VRAM until the model is unloaded
  (mmgp `hold_blocks`, opt-in, undone by `unload_all`). At 832x480x124 all 50 blocks (12.4 GB) beside a 2.9 GB forward peak fit, so nothing
  streams over PCIe after the first step (the planner's log line says how many blocks it kept). `WGP_H3_HOLD_MARGIN_MB` (2048) is the VRAM
  the held blocks leave free of what the driver reports free after that first pass.
* Phase-2 experiments, all off by default because the end-to-end A/B (dev_profile_h3.py, unperturbed forwards, 7.56 s steady forward at the
  baseline) showed them slower on this card, each one a switch that reproduces the measurement: `WGP_H3_STATIC_SCRATCH=1` (the K-major weight,
  the SwiGLU activation and the fc1 chunk in three persistent buffers written with `out=`: +0.3% slower, the caching allocator already reuses
  the same blocks), `WGP_H3_QKV_FUSED=1` (q/k/v as one x @ [Wq|Wk|Wv] product: +2.0% slower, rocBLAS runs the wide N=21504 product at 101.5
  TFLOP/s against 105.1 for the three separate ones), `WGP_H3_FC2_KSPLIT=1` (fc2 as two K=7168 products accumulating through addmm: +0.6%
  slower and not bit-identical, the K halves round differently). The unchunked fc2 is +0.7% slower than the chunked one.
* MLP rows: H3's MLP chunks its rows (~2.8k per chunk at the default size, 6 chunks) so the (rows, 2*ffn) fc1 output stays about the size
  of the activation. With the weights now rebuilt for every call that costs a dequantisation per chunk and smaller GEMMs; `mlp_forward`
  therefore dequantises fc1 and fc2 once per block, runs fc1 in equal row chunks (sized by the byte budget on the fc1 output, by the 96 MB
  Infinity Cache for the chunk's activations and by the launch pacing below), applies SwiGLU with one fused kernel
  (rocm_elementwise.py: bit for bit `silu_` + `mul_`) straight into one (rows, ffn) buffer, and runs fc2 over all rows with its output
  written over x. `WGP_H3_MLP_FUSED=0` restores the module path, `WGP_H3_MLP_A_MB` / `WGP_H3_MLP_EXPANDED_MB` size the chunks.
* Gated residuals: `x + branch * gate` per segment as one kernel (rocm_elementwise.py, bit for bit the torch ops: 3 passes instead of 7).
  `WGP_H3_FUSED_RESIDUAL=0` restores the torch ops.
* Launch pacing (`flush`, `pace_chunks`, `paced_matmul`, `attention_heads_per_launch`): the host runs a whole forward ahead of the GPU, and
  on this stack (Windows/WDDM, a desktop on the same GPU) the kernels of a long batched submission run 7-12% slower than the same kernels
  handed to the GPU every ~7-17 ms of work: the big launches of a block (q/k/v and out projections, fc1 / fc2, attention) are sized to those
  durations and each is followed by a `hipStreamQuery`, which is what makes the runtime submit what it has batched. Same kernels, same
  values (attention in head chunks and GEMMs in row chunks are bit-identical to one launch); a 10% shorter forward (11.2 -> 10.05 s
  at 15,055 tokens). `WGP_H3_PACE=0` turns it off, `WGP_H3_PACE_{QKV,OUT,FC1,FC2,ATTN}_MS` set the target launch durations.
* Fused partial-rotary RMSNorm + RoPE (rocm_rms_rope.py): the q/k RMSNorm and the 48-pair rotary embedding in one pass instead of
  five elementwise kernels per tensor.
* Veda attention (profile `minimax_h3_fl2va_veda`, attention mode `veda`; the selection logic is veda/attention.py unchanged):
    - veda/sparse_bf16.py: the selected-tile attention on a from-scratch bf16 WMMA Triton kernel (fp32 accumulate, same tile/top-k selection
      lists) in launches of 28 heads (14 for the HIP kernel below), instead of the INT8 kernel that is built for NVIDIA tensor cores (about 2.5x slower here and 10x less
      accurate against dense attention over the same selection: rel.L2 2e-3 vs 2e-2). `WGP_H3_VEDA_BF16=0` restores the INT8 kernel.
    - grouped predictor GEMM: the per-head predictor projections (384 -> 128 per head, INT8-ConvRot weights) are one batched product on the
      rotated bf16 activations instead of 56 small modules; it is checked once against an exact fp32 product (the module path itself adds
      activation INT8 rounding of ~1.3e-2) and the module path is used if the check fails. `WGP_H3_VEDA_GROUPED=0` restores the module path.
    - rocm_veda_pool.py: the tile-order gather + TripPool of Q and K (`preprocess.gather_pool`) with the channel block as the fastest grid axis
      instead of the slowest: the same program, so the tiled copy and the pooled statistics are bit-identical (checked once per device), at 0.55
      ms per call instead of 1.0 (the shipped order fetches every 256-byte head row twice). `WGP_H3_VEDA_POOL=0` restores the shipped kernel.
    - veda/sparse_hip.py (+ shared/kernels/zethus_veda.pyd, built by _diag/wmma_ext/build_veda.ps1): the same selected-tile attention on a
      from-scratch HIP/WMMA kernel that repeats the rounding steps of the Triton kernel one for one, so its output is bit-identical to it (0
      differing elements over every launch of a 20-step run, `WGP_H3_VEDA_HIP_AUDIT=1`), at 0.70-0.73 of its time (3.75 against 5.3-5.4 ms for 14
      heads): 7.45 -> 7.22 s per step, launches of 14 heads. Only a bit-identical kernel can replace it: Veda picks the next layer's tiles by a
      discrete top-k, and a kernel that was 5e-5 off in relative L2 drifted the final latents to cosine 0.95-0.98. End to end the final video and
      audio latents of a run on this kernel are bit-identical to those of the same tree on the Triton kernel.
      Needs -ffp-contract=off (the build script has it). `WGP_H3_VEDA_HIP=0` restores the Triton kernel; a missing extension falls back by itself.
"""
import math
import os
import weakref

import torch

from mmgp import offload

from . import nvfp4_kmajor

FASTH3_PROFILES = frozenset((
    "minimax_h3_fasth3_omni",
    "minimax_h3_fasth3_omni_nvfp4",
    "minimax_h3_ref2va_pruned",
    "minimax_h3_fl2va_pruned",
))
TARGET_PROFILES = frozenset((
    "minimax_h3_fl2va_eros_nvfp4",
    "minimax_h3_fl2va_eros_nvfp4_fast8",
    "minimax_h3_fl2va_veda",
    *FASTH3_PROFILES,
))
EROS_PROFILE = "minimax_h3_fl2va_eros_nvfp4"   # paths below that name it are gated to this profile alone (the Veda profile keeps its behaviour)
EROS_PROFILES = frozenset((EROS_PROFILE, "minimax_h3_fl2va_eros_nvfp4_fast8"))   # the base Eros profile and its 8-step fast preset share every Eros-only path
EXPANDED_BYTES_CAP = int(os.environ.get("WGP_H3_MLP_EXPANDED_MB", "512" if os.name == "nt" else "1024")) << 20   # largest fc1 output (2*ffn wide) held at once
A_CACHE_BYTES = int(os.environ.get("WGP_H3_MLP_A_MB", "88")) << 20   # largest (rows, hidden) activation chunk of an fc1 product: the 96 MB Infinity Cache, minus a margin
MIN_ROWS = 1024    # fewer rows than this (the transposed copy would not pay for itself) run the module's own forward
# VRAM the held blocks leave unused of what the driver reports free after the first pass (`_hold_blocks`): 2 GB keeps all 50 blocks resident at
# 832x480x124 (12.4 GB of blocks beside a 2.9 GB forward peak) and still leaves the card's last ~2 GB to the desktop and the VAE.
HOLD_MARGIN_BYTES = int(os.environ.get("WGP_H3_HOLD_MARGIN_MB", "2048")) << 20
# Launch pacing (see `flush`): GPU milliseconds a launch of each kind should not exceed, WGP_H3_PACE=0 turns pacing off altogether.
# fc1's 20 ms is the measured optimum at the 15,055-row H3 shape: 53.1 TFLOP per block split into 3 row chunks of ~5,019 rows runs
# 7.05 s/it end to end, against 7.24 s/it at 5 chunks (12 ms) and 7.13 s/it at 2 chunks (30 ms); the 3-chunk launch is ~17.7 ms.
PACE = os.environ.get("WGP_H3_PACE", "1") != "0"
PACE_GEMM_RATE = 92e12      # FLOP/s that turns a product's size into the milliseconds its chunks are sized by (what rocBLAS reaches on these shapes)
PACE_ATTN_RATE = 76e12      # FLOP/s of the HIP flash kernel (shared/kernels/hip_flash.py) at the H3 shape
PACE_MS = {name: float(os.environ.get(f"WGP_H3_PACE_{name.upper()}_MS", default))
           for name, default in (("qkv", "7"), ("out", "14"), ("fc1", "20"), ("fc2", "14"), ("attn", "17"))}
_announced = set()


def enabled(model_type):
    return (torch.version.hip is not None and model_type in TARGET_PROFILES
            and os.environ.get("WGP_H3_ROCM_TUNING", "1") != "0")


def apply(transformer, model_type=None):
    """Switch the fast paths on for every block of a transformer that belongs to one of the two target profiles."""
    for block in transformer.blocks:
        block.attn._rocm_tuned = True
        block.mlp._rocm_tuned = True
        for name in ("q_proj", "k_proj", "v_proj", "qkv_proj", "out_proj"):
            if hasattr(block.attn, name):
                _install_linear(getattr(block.attn, name))
        _install_linear(block.mlp.fc1)
        _install_linear(block.mlp.fc2)
    if model_type in EROS_PROFILES:
        _install_qkv_rows(transformer)
    _install_residency(transformer)
    if (policy := getattr(transformer, "veda_attention", None)) is not None:
        _install_veda(policy)
    if STATIC_SCRATCH or QKV_FUSED:
        weakref.finalize(transformer, _SCRATCH.clear)   # the persistent buffers go back to the allocator with the model
    transformer._rocm_tuned = True


def _note(name, text):
    if name not in _announced:
        _announced.add(name)
        print(f"[H3][ROCm] {text}")


def _declined(reason):
    """A fast path stepped aside (set WGP_H3_ROCM_DEBUG=1 to see why, once per reason); returns None for the caller."""
    if os.environ.get("WGP_H3_ROCM_DEBUG") == "1":
        _note("declined:" + reason, f"fast path declined: {reason}")
    return None


# ----------------------------------------------------------------------------------------------------------------------- launch pacing
def flush():
    """Hand the kernels the HIP runtime has batched so far to the GPU (`hipStreamQuery` submits them; nothing waits and the result is not used).

    Why: the host runs a whole forward ahead of the GPU, and on this stack (Windows/WDDM, a desktop on the same GPU: the compositor and the
    editor draw every 16.7 ms) the kernels of a long batched submission run 7-12% slower than the same kernels submitted every ~10-15 ms of
    GPU work: GEMMs and attention alike (dev_boundary_probe.py / dev_flush_probe.py / dev_pace_probe.py: 4096^3 GEMM -11%, the 15,055 x 5,376
    x 7,168 GEMM -9%, fc1 -9%, attention -9% with unchanged results). The runtime has no setting that does it (`GPU_FLUSH_ON_EXECUTION=1`
    submits after every kernel, which is worth only -8% and costs the small kernels ~65 us each). So the big launches of a block are sized to
    ~7-17 ms (`pace_chunks`, `flash_attention`) and followed by this call; the kernels in between ride along. Costs ~15 us of host time."""
    if PACE and not torch.cuda.is_current_stream_capturing():
        torch.cuda.current_stream().query()


def pace_chunks(rows, k, n, kind):
    """Number of row chunks of a (rows, k) @ (k, n) product whose launches stay near PACE_MS[kind] milliseconds each (1 without pacing)."""
    if not PACE:
        return 1
    return max(1, math.ceil(2.0 * rows * k * n / PACE_GEMM_RATE * 1e3 / PACE_MS[kind]))


def paced_matmul(x, w, kind, out=None):
    """`torch.matmul(x, w)` for a 2-D x as launches of ~PACE_MS[kind] ms, flushed one by one (x @ w when pacing is off or x is not 2-D)."""
    chunks = pace_chunks(x.shape[0], x.shape[1], w.shape[1], kind) if x.dim() == 2 else 1
    if chunks == 1:
        out = torch.matmul(x, w) if out is None else torch.matmul(x, w, out=out)
        flush()
        return out
    rows = x.shape[0]
    if out is None:
        out = torch.empty((rows, w.shape[1]), dtype=x.dtype, device=x.device)
    step = -(-rows // chunks)
    for start in range(0, rows, step):
        stop = min(rows, start + step)
        torch.matmul(x[start:stop], w, out=out[start:stop])
        flush()
    return out


# ----------------------------------------------------------------------------------------------------------------------- attention
def flash_route_active():
    """True while the generation's attention mode is `flash` and the HIP kernel is loadable."""
    from shared.kernels import hip_flash
    return (os.environ.get("WGP_H3_ROCM_FLASH", "1") != "0" and offload.shared_state.get("_attention") == "flash" and hip_flash.available())


def flash_attention(qkv_list, group=None):
    """attention_kit `attention_fn`: softmax(q k^T / sqrt(d)) v over (1, tokens, heads, 128) bf16, written over q."""
    from shared.attention import pay_attention
    from shared.kernels import hip_flash
    q, k, v = qkv_list
    qkv_list.clear()
    heads = q.shape[2]
    step = attention_heads_per_launch(q.shape[1], k.shape[1], heads)
    if step >= heads:
        if hip_flash.attention(q, k, v, q):
            _note("flash", "attention runs on the from-scratch HIP/WMMA flash kernel (profile attention mode: flash).")
            flush()
            return q
        return pay_attention([q, k, v], recycle_q=True)
    # launches of `step` heads, each written over its own heads of q (the kernel reads a CTA's query rows before storing them; heads are disjoint)
    for first in range(0, heads, step):
        last = min(heads, first + step)
        if not hip_flash.attention(q[:, :, first:last], k[:, :, first:last], v[:, :, first:last], q[:, :, first:last]):
            if first == 0:
                return pay_attention([q, k, v], recycle_q=True)   # declined before anything was written
            q[:, :, first:].copy_(pay_attention([q[:, :, first:], k[:, :, first:], v[:, :, first:]]))   # a later launch declined: dense for the rest
            return q
        flush()
    _note("flash", f"attention runs on the from-scratch HIP/WMMA flash kernel, {step} heads per launch (profile attention mode: flash).")
    return q


def attention_heads_per_launch(seq_q, seq_k, heads):
    """Heads of one flash-attention launch: a multiple of the kernel's 4-head group that takes ~PACE_MS['attn'] ms (all heads when that is not fewer)."""
    if not PACE or heads % 4:
        return heads
    ms_per_head = 4.0 * seq_q * seq_k * 128 / PACE_ATTN_RATE * 1e3   # QK^T and PV: 2 x 2*seq_q*seq_k*128 FLOP per head
    step = max(4, 4 * round(PACE_MS["attn"] / ms_per_head / 4))
    return heads if step >= heads else step


# ----------------------------------------------------------------------------------------------------------------------- veda
def _install_veda(policy):
    """Veda's selected-tile attention on the bf16 WMMA kernel (veda/sparse_bf16.py) in launches of many heads, instead of the INT8 kernel."""
    if os.environ.get("WGP_H3_VEDA_BF16", "1") == "0":
        return
    from .veda import sparse_bf16
    policy.bf16_kernel = sparse_bf16
    hip = False
    if os.environ.get("WGP_H3_VEDA_HIP", "1") != "0":
        from .veda import sparse_hip
        if sparse_hip.usable():
            policy.bf16_kernel = sparse_hip      # the same selection on the from-scratch HIP/WMMA kernel; falls back to sparse_bf16 by itself
            hip = True
    # Heads per launch: the HIP kernel's V^T scratch of 14 heads (54 MB at 15k tokens) stays inside the 96 MB Infinity Cache, that of 28 heads (108 MB)
    # does not: 3.76 against 3.97 ms per 14 heads in the probe, -0.5% per denoise step end to end and 0.24 GB less peak VRAM, bit-identical. The Triton
    # kernel keeps the 28 it was tuned with.
    policy.head_chunk = int(os.environ.get("WGP_H3_VEDA_CHUNK", "14" if hip else "28"))
    policy.chunk_bytes = 256 << 20
    if os.environ.get("WGP_H3_VEDA_GROUPED", "1") != "0":
        policy.grouped_linear = grouped_linear
    if os.environ.get("WGP_H3_VEDA_POOL", "1") != "0":
        from . import rocm_veda_pool
        policy.gather_pool = rocm_veda_pool.gather_pool
    if os.environ.get("WGP_H3_VEDA_FLUSH", "1") != "0":
        # Submit the batched launches after every sparse-attention kernel (4 per block, 200 per step): the HIP kernel runs ~12% faster
        # when its launches are handed to the GPU this way, 6.97 against 7.05 s/it end to end at the 15,055-row shape (bit-identical output).
        policy.flush = flush


_grouped_checked = {}


def _grouped_operands(modules, x):
    """(activations, weights (heads, out, in)) of per-head predictor projections that one batched GEMM can compute, None otherwise."""
    from shared.qtypes.int8_convrot import Int8ConvRotWeightTensor, _rotate_activation
    if x.dtype is not torch.bfloat16 or x.dim() != 3 or not x.is_cuda or not x.is_contiguous() or len(modules) != x.shape[0] or x.shape[1] <= 2:
        return _declined(f"predictor input {x.dtype} {tuple(x.shape)} for {len(modules)} heads")
    if any(m.bias is not None or getattr(m, "_zethus_linear_fusion", None) or getattr(m, "_zethus_prequantized_input", None)
           or (getattr(m, "_mm_lora_old_forward", None) and getattr(m, "_mm_lora_data", None) != {}) for m in modules):
        return _declined("predictor module with a bias / LoRA / fusion hook")
    weights = [m.weight for m in modules]
    if all(isinstance(w, Int8ConvRotWeightTensor) for w in weights):
        group = getattr(modules[0], "_convrot_group_size", 0)
        if (group <= 0 or x.shape[2] % group or any(getattr(m, "_convrot_group_size", 0) != group for m in modules)
                or any(w._data.shape != weights[0]._data.shape or w._data.dtype is not torch.int8 for w in weights)):
            return _declined(f"predictor ConvRot group {group} / weight layout")
        stacked = getattr(modules[0], "_h3_veda_stacked_weights", None)
        if stacked is None or stacked.device != x.device:
            stacked = torch.stack([w._data for w in weights]) * torch.stack([w._scale for w in weights]).to(torch.bfloat16)
            modules[0]._h3_veda_stacked_weights = stacked
        return _rotate_activation(x, group), stacked
    if all(type(m) is torch.nn.Linear and w.dtype is torch.bfloat16 and w.dim() == 2 for m, w in zip(modules, weights)):
        stacked = getattr(modules[0], "_h3_veda_stacked_weights", None)
        if stacked is None or stacked.device != x.device:
            stacked = torch.stack(weights)
            modules[0]._h3_veda_stacked_weights = stacked
        return x, stacked
    return _declined(f"predictor weights {type(modules[0]).__name__} / {type(weights[0]).__name__}")


def grouped_linear(modules, x):
    """`int8_backend.linear_grouped` where it has no kernel (AMD): Veda's per-head predictor projections, (heads, rows, in) -> (heads, rows, out).

    The generic path runs every head's module on its own (rotate, dequantise the INT8 weight, GEMM: ~5 launches each, 3 ms for a group of
    heads, a sixth of a Veda layer) and quantises the activations to INT8 on the way (~1e-2 off the exact product). The product for all heads is one
    batched GEMM of the rotated bf16 activations with the stacked dequantised weights: exact up to bf16 rounding, checked once against an fp32
    GEMM of the same operands."""
    from shared.kernels import int8_backend
    if os.environ.get("WGP_H3_VEDA_GROUPED", "1") == "0":
        return int8_backend.linear_grouped(modules, x)
    key = (type(modules[0]), type(modules[0].weight))
    status = _grouped_checked.get(key)
    if status is False:
        return int8_backend.linear_grouped(modules, x)
    operands = _grouped_operands(modules, x)
    if operands is None:
        return int8_backend.linear_grouped(modules, x)
    activations, weights = operands
    out = torch.bmm(activations, weights.transpose(1, 2))
    if status is None:
        # The reference is the exact product (fp32 GEMM of the same rotated input and weights), not the modules' own forwards: those run INT8
        # activations through the INT8 GEMM and carry that quantisation noise (1.3e-2 relative here), which this path does not have.
        exact = torch.bmm(activations.float(), weights.float().transpose(1, 2))
        error = float((out.float() - exact).norm() / exact.norm().clamp_min(1e-30))
        status = _grouped_checked[key] = bool(torch.isfinite(out).all()) and error < 8e-3     # bf16 output rounding alone is ~3.5e-3
        if status:
            _note("grouped", f"Veda's per-head predictor projections run as one batched GEMM on bf16 activations (exact-product rel. error {error:.1e}; "
                             "the INT8-activation module forwards it replaces are ~1e-2 off the exact product).")
        else:
            _declined(f"batched predictor projections differ from the exact product (rel. error {error:.2e})")
            return int8_backend.linear_grouped(modules, x)
    return out


# ----------------------------------------------------------------------------------------------------------------------- q/k norm + rope
_rms_rope_checked = {}


def _rms_rope_matches_reference(device):
    """One-time check that the fused kernel reproduces `_rms_norm_` + `_rope_` (the unfused AMD path) on this GPU; synchronizes."""
    from . import transformer, rocm_rms_rope
    try:
        generator = torch.Generator(device=device).manual_seed(0)
        shape = (1, 96, 8, 128)
        q, k = ((torch.randn(shape, device=device, generator=generator) * 3).to(torch.bfloat16) for _ in range(2))
        norms = [torch.nn.RMSNorm(128, eps=1e-6, dtype=torch.bfloat16, device=device) for _ in range(2)]
        with torch.no_grad():
            for norm in norms:
                norm.weight.copy_((1 + 0.3 * torch.randn(128, device=device, generator=generator)).to(torch.bfloat16))
        rope = transformer._rope_table(torch.randn(96, 48, device=device, generator=generator) * 2, torch.bfloat16)
        q_ref, k_ref = q.clone(), k.clone()
        transformer._rms_norm_(norms[0], q_ref)
        transformer._rms_norm_(norms[1], k_ref)
        transformer._rope_([q_ref, k_ref], rope)
        rocm_rms_rope.rms_rope_(q, k, norms[0].weight, norms[1].weight, rope, 1e-6)
        torch.cuda.synchronize(device)
        return all(bool(torch.isfinite(new).all()) and float((new.float() - ref.float()).norm() / ref.float().norm()) < 1e-3
                   for new, ref in ((q, q_ref), (k, k_ref)))
    except Exception as exc:
        _declined(f"fused q/k norm + rope probe failed ({exc!r})")
        return False


def rms_rope_ready(x, q_norm, k_norm, rope):
    """True when the fused AMD Q/K RMSNorm + RoPE kernel can stand in for `_rms_norm_` + `_rope_` of this attention call."""
    if x.dtype is not torch.bfloat16 or not x.is_cuda or os.environ.get("WGP_H3_ROCM_RMS_ROPE", "1") == "0":
        return False
    from . import rocm_rms_rope
    head_dim = q_norm.weight.numel()
    tokens = x.shape[1] if x.dim() == 4 else x.shape[0]
    if not (q_norm.eps == k_norm.eps and rope.device == x.device and rocm_rms_rope.supported_rope(rope, tokens, head_dim)
            and all(w.dtype is torch.bfloat16 and w.device == x.device and w.dim() == 1 and w.numel() == head_dim and w.is_contiguous()
                    for w in (q_norm.weight, k_norm.weight))):
        return _declined("q/k norm + rope layout is not the one the fused kernel handles")
    status = _rms_rope_checked.get(x.device)
    if status is None:
        if torch.cuda.is_current_stream_capturing():
            return False
        status = _rms_rope_checked[x.device] = _rms_rope_matches_reference(x.device)
        if status:
            _note("rms_rope", "q/k RMSNorm + RoPE run as one fused Triton pass (checked against the unfused path).")
    return status


def rms_rope(query, key, rope, packed_rope, q_norm, k_norm):
    """`denoiser_kernels.rms_rope` for the AMD kernel: normalise and rotate query and key in place."""
    from . import rocm_rms_rope
    if rocm_rms_rope.supported(query, q_norm.weight, rope) and rocm_rms_rope.supported(key, k_norm.weight, rope):
        rocm_rms_rope.rms_rope_(query, key, q_norm.weight, k_norm.weight, rope, q_norm.eps)
    else:  # a view or layout the kernel does not take: the unfused functions
        from .transformer import _rms_norm_, _rope_
        _rms_norm_(q_norm, query)
        _rms_norm_(k_norm, key)
        _rope_([query, key], rope)
    return query, key


# ----------------------------------------------------------------------------------------------------------------------- persistent scratch
# Phase-2 directives D3 / D4, kept switchable (all off unless measured to pay, see the docstring of each):
#   WGP_H3_STATIC_SCRATCH=1  the K-major weight, the SwiGLU activation and the fc1 chunk live in three buffers allocated once and reused by every
#                            block (written with `out=`) instead of three fresh tensors per block from the caching allocator.
#   WGP_H3_QKV_FUSED=1      q/k/v as ONE product against a (in, 3 * out) K-major weight (Eros q/k/v row projections).
#   WGP_H3_FC2_KSPLIT=1     fc2 as two products over K halves, the second accumulating into the first (two K=7168 launches instead of one K=14336).
STATIC_SCRATCH = os.environ.get("WGP_H3_STATIC_SCRATCH", "0") == "1"
QKV_FUSED = os.environ.get("WGP_H3_QKV_FUSED", "0") == "1"
FC2_KSPLIT = os.environ.get("WGP_H3_FC2_KSPLIT", "0") == "1"
_SCRATCH = {}


def _scratch(name, shape, dtype, device):
    """`shape` view of the persistent buffer `name` of this device, allocated on first use and grown when a bigger one is asked for. Every use is
    stream-ordered after the products that read the previous contents, so one buffer can serve all 50 blocks and all Linears of a block."""
    key = (name, device, dtype)
    count = math.prod(shape)
    buffer = _SCRATCH.get(key)
    if buffer is None or buffer.numel() < count:
        _SCRATCH.pop(key, None)
        buffer = None
        buffer = _SCRATCH[key] = torch.empty(count, dtype=dtype, device=device)
    return buffer[:count].view(shape)


# ----------------------------------------------------------------------------------------------------------------------- linears
def _k_major_weight(linear, x, exact=False, scratch=None, out=None):
    """The (in, out) bf16 weight of a bias-free Linear for x @ Wt, or None when the module's own forward has to run. exact: the NVFP4 weight
    as the W4A16 kernel and the PyTorch reference build it (unrounded fp32 per-tensor factor); the default is `weight.dequantize()`'s.
    scratch (with WGP_H3_STATIC_SCRATCH=1) names the persistent buffer an NVFP4 weight is written into; out: an explicit (in, out) target."""
    if x.dtype is not torch.bfloat16 or not x.is_cuda or linear.bias is not None:
        return _declined(f"input {x.dtype} / bias {linear.bias is not None}")
    weight = linear.weight
    from shared.qtypes.nvfp4 import NVFP4WeightTensor, QLinearNVFP4
    if isinstance(weight, NVFP4WeightTensor):
        # the model's Linear is a quant router whose forward is QLinearNVFP4.forward: pre-scale (AWQ), then F.linear on the weight tensor
        if getattr(linear, "_router_forward_impl", QLinearNVFP4.forward) is not QLinearNVFP4.forward:
            return _declined("NVFP4 weight behind a different forward")
        if getattr(weight, "_pre_quant_scale", None) is not None:
            return _declined("NVFP4 weight carries an AWQ pre-quant scale")
        if not weight.is_cuda:
            return _declined("NVFP4 weight is not on the GPU")
        # the dequantisation `_nvfp4_linear` runs on ROCm (dequantize(dtype=input.dtype, device=input.device)), written transposed in one pass
        if out is None and scratch is not None and STATIC_SCRATCH:
            out_features, in_bytes = weight._data.shape
            out = _scratch(scratch, (2 * in_bytes, out_features), x.dtype, x.device)
        wt = nvfp4_kmajor.dequantize_kmajor(weight, x.dtype, x.device, exact=exact, out=out)
        return wt if wt is not None else _declined("fused K-major dequantisation unavailable for this weight")
    if type(linear) is torch.nn.Linear and weight.is_cuda and weight.dtype is torch.bfloat16 and weight.dim() == 2 and weight.is_contiguous():
        return nvfp4_kmajor.transpose_2d(weight)
    return _declined(f"unsupported weight {type(linear).__name__} / {type(weight).__name__} {getattr(weight, 'dtype', None)}")


def _install_linear(linear):
    original = linear.forward

    def forward(x):
        if x.numel() < MIN_ROWS * x.shape[-1]:
            return original(x)
        wt = _k_major_weight(linear, x, scratch="weight")
        if wt is None:
            return original(x)
        _note("linear", "block Linears run as x @ W^T with a K-major weight (NVFP4 dequantised on the fly).")
        return paced_matmul(x, wt, "out")

    forward._h3_kmajor_hook = True   # `mlp_forward` computes fc1 / fc2 without calling the module and may only do so while this is its forward
    linear.forward = forward


class _KMajorRowProjection:
    """`offload.linear_rows` provider of the Eros blocks' q/k/v projections (flagged `_h3_kmajor_rows` by `_install_qkv_rows`).

    attention_kit computes q, k and v through the row-projection providers and never calls the modules' own `forward`, so the K-major hook
    `_install_linear` puts on them was dead code for these three Linears: mmgp's NVFP4 provider ran them on the fused W4A16 Triton kernel,
    ~59 TFLOP/s at the 15,055 x 5376 x 7168 shape, where the dequantise-transposed + rocBLAS `x @ Wt` of every other Linear of the block runs
    at ~100 (dev_profile_h3.py's per-shape GEMM table).

    The weight is built with exact=True: the W4A16 kernel multiplies (value * block scale) by the unrounded fp32 per-tensor factor, whereas
    the default K-major dequantisation (that of `weight.dequantize()`, which fc1 / fc2 keep) rounds the factor to bf16 first. That shifts all
    weights of a tensor by one common relative amount (up to 0.33% for these q/k/v tensors, +-0.15% on average, different signs per block), which
    is a bias, not noise: a first version without it ran 11% faster but ended 20 steps at final-latent cosine 0.937 (video) / 0.981 (audio)
    against the W4A16 result. With exact=True the GEMM operands are bit-identical to the ones the W4A16 kernel multiplies in registers, so only
    the order of the fp32 accumulation differs. Anything this path declines (rows below MIN_ROWS, AWQ pre-scale, bias, a LoRA'd or non-NVFP4
    module) goes to the provider it stands in front of."""

    @staticmethod
    def supports(module, x):
        return getattr(module, "_h3_kmajor_rows", False) and x.dtype is torch.bfloat16 and x.is_cuda and x.shape[0] >= MIN_ROWS

    @staticmethod
    def key(module):
        return None

    @staticmethod
    def prepare(module, x):
        return None

    @staticmethod
    def rows(module, x, start, stop):
        group = getattr(module, "_h3_qkv_group", None)
        if QKV_FUSED and group is not None:
            fused = group.rows(module, x, start, stop)
            if fused is not None:
                return fused
        wt = _k_major_weight(module, x, exact=True, scratch="weight")
        if wt is None:
            from shared.qtypes.nvfp4 import _NVFP4_ROW_PROJECTION
            return _NVFP4_ROW_PROJECTION.rows(module, _NVFP4_ROW_PROJECTION.prepare(module, x), start, stop)
        _note("qkv_rows", "q/k/v projections run as x @ W^T with a K-major weight too (they bypass the modules' forward).")
        if (start, stop) != (0, wt.shape[1]):
            wt = wt[:, start:stop]
        return paced_matmul(x, wt, "qkv")


class _QKVGroup:
    """The q/k/v Linears of one attention block under WGP_H3_QKV_FUSED=1 (directive D3a: one product instead of three).

    The q projection over all of its rows computes the three products at once, `x @ [Wq | Wk | Wv]`, with the three K-major weights written
    side by side into one (in, 3 * out) buffer (nvfp4_kmajor `out=`, exact=True like the unfused path), and keeps k and v for the two calls
    attention_kit makes next with the same activation. Each of the three results is handed on as a contiguous tensor (the Veda / flash kernels
    take (tokens, heads, head_dim) blocks, not the interleaved rows of the wide product). Any other call pattern (head groups, another
    activation, a weight that is not NVFP4) takes the unfused path."""

    def __init__(self, q, k, v):
        self.refs = tuple(weakref.ref(module) for module in (q, k, v))   # the modules hold the group: weak, so that no reference cycle pins them
        self.waiting = {}   # id(module) -> (activation pointer, activation shape, result) of a projection computed ahead

    def rows(self, module, x, start, stop):
        waiting = self.waiting.pop(id(module), None)
        if waiting is not None:
            pointer, shape, result = waiting
            return result if (pointer, shape) == (x.data_ptr(), tuple(x.shape)) and (start, stop) == (0, result.shape[1]) else None
        modules = tuple(ref() for ref in self.refs)
        if module is not modules[0] or any(m is None for m in modules):
            return None
        self.waiting.clear()
        weights = [getattr(m.weight, "_data", None) for m in modules]
        if any(w is None or w.shape != weights[0].shape for w in weights) or (start, stop) != (0, weights[0].shape[0]):
            return None
        width, in_features = weights[0].shape[0], 2 * weights[0].shape[1]
        fused = _scratch("qkv_weight", (in_features, 3 * width), x.dtype, x.device)
        for index, linear in enumerate(modules):
            if _k_major_weight(linear, x, exact=True, out=fused[:, index * width:(index + 1) * width]) is None:
                return None
        out_buffer = _scratch("qkv_out", (x.shape[0], 3 * width), x.dtype, x.device) if STATIC_SCRATCH else None
        product = paced_matmul(x, fused, "qkv", out=out_buffer)
        q, k, v = (product[:, index * width:(index + 1) * width].contiguous() for index in range(3))
        del product
        for linear, result in zip(modules[1:], (k, v)):
            self.waiting[id(linear)] = (x.data_ptr(), tuple(x.shape), result)
        _note("qkv_fused", "q/k/v projections run as one x @ [Wq | Wk | Wv] product (WGP_H3_QKV_FUSED=1).")
        return q


_KMAJOR_ROW_PROJECTION = _KMajorRowProjection()


def _install_qkv_rows(transformer):
    """Flag the q/k/v modules of every block and put the K-major row projection in front of mmgp's NVFP4 one (WGP_H3_QKV_KMAJOR=0: off)."""
    if os.environ.get("WGP_H3_QKV_KMAJOR", "1") == "0":
        return
    for block in transformer.blocks:
        modules = [getattr(block.attn, name, None) for name in ("q_proj", "k_proj", "v_proj")]
        for module in modules:
            if module is not None:
                module._h3_kmajor_rows = True
        if QKV_FUSED and all(module is not None for module in modules) and len({id(module) for module in modules}) == 3:
            group = _QKVGroup(*modules)
            for module in modules:
                module._h3_qkv_group = group
    offload.register_row_projection(_KMAJOR_ROW_PROJECTION)


# ----------------------------------------------------------------------------------------------------------------------- residency
def _offload_manager(transformer):
    """(MMGP offload object, model id) that streams the blocks of the transformer, (None, None) when it is not offloaded by one."""
    for module in transformer.blocks[0].modules():
        manager = module.__dict__.get("_mm_manager")
        if manager is not None:
            return next(((manager, model_id) for model_id, model in manager.models.items() if model is transformer), (None, None))
    return None, None


def release_held_blocks(transformer):
    """Release all held transformer blocks from VRAM so subsequent stages (e.g. VAE decode) have full VRAM headroom."""
    if transformer is None:
        return
    manager, model_id = _offload_manager(transformer)
    if manager is not None and hasattr(manager, "release_held_blocks"):
        if model_id in getattr(manager, "held_blocks_per_model", {}):
            manager.release_held_blocks(model_id)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            _note("release_held", "held transformer blocks released from VRAM before VAE decode.")


def _hold_blocks(manager, model_id, work=0):
    """Size the blocks to keep in VRAM to safely utilize ~20 GB VRAM without spilling into PCIe shared memory."""
    if os.environ.get("WGP_H3_HOLD_BLOCKS", "1") == "0":
        return
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    peak = torch.cuda.max_memory_reserved()

    # Target VRAM on Windows:
    # 24 GB GPUs target ~20.8 GB (21280 MB), leaving ~2.0 GB headroom to prevent WDDM PCIe spill.
    # 16 GB GPUs target ~13.28 GB (13280 MB, subtracting the 8 GB difference: 21280 - 8000), leaving ~2.7 GB headroom.
    is_16gb = total < 20 * 1024**3
    default_target_mb = (13280 if is_16gb else 21280) if os.name == "nt" else (14336 if is_16gb else 22528)
    target_cap = int(os.environ.get("WGP_H3_TARGET_VRAM_MB", str(default_target_mb))) << 20
    target_cap = min(target_cap, total)

    # Budget available for held blocks while keeping (peak activations + held weights) <= target_cap
    budget = max(0, target_cap - peak)

    # Respect physical free VRAM with an additional safety cushion (WGP_H3_HOLD_MARGIN_MB, 2 GB by default)
    budget = min(budget, max(0, free - HOLD_MARGIN_BYTES))

    # Count total tower blocks for this model
    total_blocks_count = 0
    for tower_name in manager.towers_per_model.get(model_id) or ():
        prefix = model_id + "/" + tower_name
        for name in manager.blocks_of_modules_sizes:
            if name.startswith(prefix) and name[len(prefix):].isdigit():
                total_blocks_count += 1

    held = manager.hold_blocks(model_id, budget)
    if held:
        held_count = len(manager.held_blocks_per_model.get(model_id, {}))
        # On Windows WDDM, holding only a fraction of blocks while streaming the rest into near-full VRAM
        # triggers disastrous PCIe shared memory page-faulting (steps jumping from 26s to 134s).
        # Only hold when ALL blocks fit safely in VRAM.
        if os.name == "nt" and total_blocks_count > 0 and held_count < total_blocks_count:
            manager.release_held_blocks(model_id)
            _note("hold_skipped", f"Partial block residency ({held_count}/{total_blocks_count} blocks, {held / 2**30:.1f} GB) declined to prevent WDDM PCIe paging thrash; streaming all blocks cleanly.")
            return
        _note("hold", f"{held_count} blocks ({held / 2**30:.1f} GB) of the transformer stay in VRAM between steps "
                      f"(forward peaks at {peak / 2**30:.1f} GB, total targeted: ~{target_cap / 2**30:.1f} GB).")


def _install_residency(transformer):
    """With synchronous transfers (the profile's `WGP_SYNC_TRANSFERS=1` mode) MMGP copies every block of the transformer again at each step
    (25 ms for each of the 50 blocks, 1.25 s per step) and plans no VRAM preload. After the first pass of a load of the model, which also
    gives the VRAM its activations peak at, the blocks that fit beside that peak (and a margin) are kept in VRAM until the model is unloaded
    (offload.hold_blocks); a later pass larger than the sized one gives them back and sizes again."""
    if os.environ.get("WGP_H3_HOLD_BLOCKS", "1") == "0":
        return
    original = transformer.forward
    sized_for = [0]

    def forward(video_x, audio_x, *args, **kwargs):
        manager, model_id = _offload_manager(transformer)
        if manager is None or manager.async_transfers or not hasattr(manager, "hold_blocks") or torch.cuda.is_current_stream_capturing():
            return original(video_x, audio_x, *args, **kwargs)
        work = video_x.numel() + audio_x.numel()
        if model_id in manager.held_blocks_per_model and work > sized_for[0]:
            manager.release_held_blocks(model_id)
        measuring = model_id not in manager.held_blocks_per_model
        if measuring:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        result = original(video_x, audio_x, *args, **kwargs)
        if measuring:
            sized_for[0] = work
            _hold_blocks(manager, model_id, work=work)
        return result

    transformer.forward = forward


# ----------------------------------------------------------------------------------------------------------------------- MLP
def nvfp4_mlp(mlp):
    """True when the MLP's fc1 holds an NVFP4 weight."""
    from shared.qtypes.nvfp4 import NVFP4WeightTensor
    return isinstance(getattr(mlp.fc1, "weight", None), NVFP4WeightTensor)


def convrot_mlp(mlp):
    """True when the MLP's fc1 holds an INT8 ConvRot weight."""
    from shared.qtypes.int8_convrot import Int8ConvRotWeightTensor
    return (isinstance(getattr(mlp.fc1, "weight", None), Int8ConvRotWeightTensor)
            or getattr(mlp.fc1, "_convrot_group_size", 0) > 0)


def mlp_eligible(mlp):
    """True when the MLP can run the ROCm-tuned fused SwiGLU / sequential chunking pipeline (NVFP4 or INT8 ConvRot)."""
    return nvfp4_mlp(mlp) or convrot_mlp(mlp)


def mlp_chunk_rows(rows, ffn, itemsize, hidden=0):
    """Rows per chunk of the MLP: as few equal chunks as keep (a) the fc1 output (rows, 2*ffn) within EXPANDED_BYTES_CAP and (b) the fc1
    activations (rows, hidden) within A_CACHE_BYTES.

    Equal chunks, because the size of the chunk is what rocBLAS' speed depends on here: at the 15,055 rows of the 480p clip the byte cap alone
    gives 9,362 + 5,693 rows and the 9,362-row fc1 product (activations 101 MB) runs at ~92 TFLOP/s, against ~105 for 7,528 rows (81 MB): the
    activations of the product have to fit the 96 MB Infinity Cache, since every column block of the weight re-reads them (dev_gemm_rows.py).
    Two equal chunks of 7,528 rows cover the clip 4 ms per block faster than 9,362 + 5,693."""
    cap = max(1, EXPANDED_BYTES_CAP // (2 * ffn * itemsize))
    if hidden:
        cap = min(cap, max(1, A_CACHE_BYTES // (hidden * itemsize)))
    pieces = -(-rows // cap)
    return max(1, -(-rows // pieces))


def mlp_forward(mlp, x):
    """The MLP of an NVFP4 block (fc1 -> SwiGLU -> fc2) with each weight dequantised once, one fc2 product and a fused SwiGLU; x is overwritten
    with the result and returned. None when a precondition does not hold (the caller then runs the module path: LoRA'd or non-NVFP4 Linears,
    other dtypes, few rows, `WGP_H3_MLP_FUSED=0`).

    The module path chunks the rows, and every chunk dequantises fc1 and fc2 again, runs `silu_` + `mul_` on the strided halves of the fc1 output
    (5 passes over it) and fc2 on a strided view, then copies the chunk back. Here: fc1's K-major weight is built once and shared by the
    chunks, the SwiGLU kernel (rocm_elementwise.py, bit for bit what `silu_` + `mul_` compute) writes each chunk's activation straight into one
    (rows, ffn) buffer, and fc2 runs once over all rows with its output written over x: 4 ms of fc1 products, 1.4 ms of fc2, 2 ms of
    dequantisation and 2 ms of elementwise passes per block less (measured with dev_gemm_rows.py / dev_elementwise_probe.py). The extra memory is the
    (rows, ffn) buffer: 432 MB at 15,055 rows, against a 537 MB fc1 output of the module path's biggest chunk."""
    if (os.environ.get("WGP_H3_MLP_FUSED", "1") == "0" or x.dtype is not torch.bfloat16 or not x.is_cuda or x.dim() != 2
            or not x.is_contiguous() or x.shape[0] < MIN_ROWS):
        return None
    fc1, fc2 = mlp.fc1, mlp.fc2
    from . import rocm_elementwise
    if not rocm_elementwise.ready(x.device, "swiglu"):
        return _declined("fused SwiGLU does not reproduce silu_ + mul_ on this device")

    if convrot_mlp(mlp):
        rows, ffn = x.shape[0], mlp.ffn
        # Balanced row chunking (target ~640 MB activation cap): reaches 100+ TOPS on Argon v2 INT8 WMMA
        # while cutting redundant weight DRAM traffic by 85% (8 chunks vs 54 chunks at 85k tokens).
        row_bytes = 2 * ffn * x.element_size()
        cap_bytes = 640 * 1024 * 1024
        target_chunk = max(MIN_ROWS, (cap_bytes // row_bytes) // 64 * 64)
        pieces = -(-rows // target_chunk)
        chunk = min(rows, -(-rows // pieces))
        activation = torch.empty((rows, ffn), dtype=x.dtype, device=x.device)
        for start in range(0, rows, chunk):
            stop = min(rows, start + chunk)
            expanded = fc1(x[start:stop])
            flush()
            rocm_elementwise.swiglu(expanded, activation[start:stop])
            del expanded
        _note("mlp_convrot", "MLP: INT8 ConvRot fc1 / fc2 balanced row chunks, fused SwiGLU, paced fc2 products.")
        for start in range(0, rows, chunk):
            stop = min(rows, start + chunk)
            out = fc2(activation[start:stop])
            flush()
            x[start:stop].copy_(out)
            del out
        return x

    if not (getattr(fc1.forward, "_h3_kmajor_hook", False) and getattr(fc2.forward, "_h3_kmajor_hook", False)):
        return _declined("an MLP Linear's forward is not the K-major hook (LoRA?)")
    w1 = _k_major_weight(fc1, x, scratch="weight")
    if w1 is None:
        return None
    rows, ffn = x.shape[0], mlp.ffn
    chunk = mlp_chunk_rows(rows, ffn, x.element_size(), mlp.hidden)
    pieces = pace_chunks(rows, mlp.hidden, 2 * ffn, "fc1")   # launches of ~PACE_MS["fc1"] ms (see `flush`); never bigger than the byte budgets allow
    chunk = min(chunk, -(-rows // pieces))
    activation = _scratch("swiglu", (rows, ffn), x.dtype, x.device) if STATIC_SCRATCH else torch.empty((rows, ffn), dtype=x.dtype, device=x.device)
    for start in range(0, rows, chunk):
        stop = min(rows, start + chunk)
        if STATIC_SCRATCH:
            expanded = torch.matmul(x[start:stop], w1, out=_scratch("expanded", (stop - start, 2 * ffn), x.dtype, x.device))
        else:
            expanded = torch.matmul(x[start:stop], w1)
        flush()
        rocm_elementwise.swiglu(expanded, activation[start:stop])
        del expanded
    del w1
    w2 = _k_major_weight(fc2, activation, scratch="weight")   # built after fc1's products so that only one of the two weights is alive at a time
    if w2 is None:
        x.copy_(fc2(activation))
        return x
    _note("mlp", "MLP: fc1 / fc2 dequantised once per block, balanced row chunks, fused SwiGLU, paced fc2 products.")
    if FC2_KSPLIT:
        _fc2_ksplit(activation, w2, x)
    else:
        paced_matmul(activation, w2, "fc2", out=x)
    return x


def _fc2_ksplit(activation, w2, out):
    """`out = activation @ w2` as two products over the K halves (directive D3b, WGP_H3_FC2_KSPLIT=1): the first half writes `out`, the second
    accumulates into it (`addmm`, beta = 1: the partial sum is read back as bf16, which rounds the result a second time, so unlike every other
    chunking here this is not bit-identical to the single K=14336 product). Row chunks and flushes as the unsplit fc2 launches them."""
    rows, k = activation.shape
    half = k // 2
    chunks = pace_chunks(rows, k, w2.shape[1], "fc2")
    step = -(-rows // chunks)
    for start in range(0, rows, step):
        stop = min(rows, start + step)
        torch.matmul(activation[start:stop, :half], w2[:half], out=out[start:stop])
        flush()
        torch.addmm(out[start:stop], activation[start:stop, half:], w2[half:], out=out[start:stop])
        flush()
    return out


def gated_residual(hidden_list, gate_list, branch_list, segments):
    """`transformer._gated_residual` as one kernel per segment (rocm_elementwise.gated_residual_: the same roundings, 3 passes over the activations
    instead of 7). Returns hidden, or None with the lists untouched when the call is not one the kernel takes."""
    hidden, branch = hidden_list[0], branch_list[0]
    if (os.environ.get("WGP_H3_FUSED_RESIDUAL", "1") == "0" or hidden.dtype is not torch.bfloat16 or branch.dtype is not torch.bfloat16
            or not hidden.is_cuda or hidden.dim() != 2 or hidden.shape != branch.shape or not hidden.is_contiguous() or not branch.is_contiguous()):
        return None
    from . import rocm_elementwise
    if not rocm_elementwise.ready(hidden.device, "gated_residual"):
        return _declined("fused gated residual does not reproduce the torch ops on this device")
    gate = gate_list[0].to(hidden.dtype)
    if gate.dim() != 2 or gate.shape[-1] != hidden.shape[-1] or gate.stride(-1) != 1 or gate.device != hidden.device:
        return None
    hidden_list.clear()
    branch_list.clear()
    gate_list.clear()
    _note("residual", "gated residuals run as one kernel per segment.")
    return rocm_elementwise.gated_residual_(hidden, branch, gate, segments)

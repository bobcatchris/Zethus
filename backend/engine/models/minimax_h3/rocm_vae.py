# Copyright (c) 2026 the mmgp author - part of Zethus, Zethus Community License 2.0 (see LICENSE.txt)
"""AMD RDNA3 (ROCm, gfx11) fast path for the video VAE decoder of exactly one MiniMax H3 profile: `minimax_h3_fl2va_eros_nvfp4`.

The decoder is 36 ViT blocks (dim 2048, 32 heads of 64, ffn 8192) run over the spatial tiles of a clip at once (12 tiles of 1,797 tokens at
832x480), 7 clips per video: 252 block calls of 21,564 rows. On this stack none of the VAE's fused paths exists (they are written for SM 12.0),
so a block ran

    norm -> INT8 ConvRot linears (rotate + row-quantise the activations, INT8 GEMM) -> five eager passes per RMSNorm (fp32 up- and down-casts),
    a dozen eager elementwise kernels for the q/k RMSNorm + partial RoPE, SiLU / mul / residual as separate launches

at 67.7 ms, of which 39 ms were the four linears (74 TOP/s), 11 ms the attention call and 17 ms eager elementwise passes; this path runs it in
44.7 ms and the decode window from 20.9 s to 14.9 s (dev_profile_h3.py --decode with synchronized regions, same session). In the pipeline's own
log the "VAE Decoding of Video and Audio" stage, the weight load included, went from 20.4 s (cold run) / 19.5 s (warm run) to 13.2 s / 12.2 s
(bench_h3_run.py e2e, same session, 124 frames at 832x480): `prefetch` and `prepare` below keep the weight load and the kernel check out of the way.

What it does instead (all in fp16, the VAE's own dtype):

* RMSNorm, q/k RMSNorm + partial RoPE + the split of the interleaved q|k|v projection into three contiguous tensors, SwiGLU and the layer-scale
  residual are one Triton kernel each (the bias of the preceding linear is applied inside them when the linear was run without it). Each does the
  arithmetic of the torch ops it replaces in fp32 and rounds once instead of after every op.
* The four INT8 ConvRot linears of a block become plain fp16 products `x @ W_eff^T` on rocBLAS (NN layout, ~95 TFLOP/s at these shapes). ConvRot
  stores W' = W R with R a block-diagonal 256x256 Hadamard (orthogonal, symmetric) and multiplies the rotated activations: x R W'^T. That is
  x (W' R)^T, so the rotation moves onto the weight: W_eff^T = R W'^T is built per call from the INT8 data (dequantise by the row scales, one
  batched 256x256 product per group, written K-major: ~1 ms per block of 6 GFLOP) and the activations are neither rotated nor rounded to INT8.
  The result is the product of the same INT8 weights with exact activations, i.e. the INT8 path minus its activation rounding.

Numerics: not bit-identical to the INT8 path (it has no activation rounding any more and rounds once per fused op): the decoded uint8 video of the
same latents differs by 59.0 dB PSNR (mean |d| 0.08 of 255 levels, 8% of the samples off by one level or more; dev_compare_decode.py), and the
mp4 of the whole pipeline scores 44.2 dB (worst frame 43.1 dB) / SSIM 0.983 against the mp4 of the tree without this path (bench_h3_run.py compare;
the denoise before it is untouched, so both decodes start from bit-identical latents, and the stereo audio is bit-identical). Everything declines to the module's
own code (`MiniMaxH3VideoTransformerBlock._forward_reference`) for other
dtypes, small row counts, split q/k/v layouts or any unexpected weight type; `configure` switches it on per block, so a VAE shared with another H3
profile runs the unmodified code for that profile.

Switches: `WGP_H3_VAE_ROCM=0` turns the whole path off, `WGP_H3_VAE_FP16_GEMM=0` keeps the module's INT8 linears and fuses the elementwise
passes only.
"""
import os
import threading

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from shared.attention import pay_attention
from . import rocm_tuning

ENABLED = os.environ.get("WGP_H3_VAE_ROCM", "1") != "0"
FP16_GEMM = os.environ.get("WGP_H3_VAE_FP16_GEMM", "1") != "0"
MIN_ROWS = 1024                    # fewer rows (stills, tiny tiles) keep the module's own code: the per-call weight rebuild would not pay off
EXPANDED_BYTES = int(os.environ.get("WGP_H3_VAE_EXPANDED_MB", "256")) << 20   # largest fc1 output (rows, 2*ffn) held at once
HEAD_DIM = 64
HEADS_PER_PROGRAM = 8
SELFCHECK = os.environ.get("WGP_H3_VAE_SELFCHECK") == "1"   # dev: compare every stage of the first block call with the module's own ops (see _selfcheck)
_checked = {}
_lock = threading.Lock()           # one probe per device: a caller that arrives while another thread probes waits for its verdict
_armed = False                     # configure() switched the path on and nothing probed yet (see prepare)
_weights = None                    # the VAE checkpoint the path is configured for: read into the page cache while the transformer denoises (see prefetch)
_prefetching = None
_announced = set()
_selfchecked = []


# ----------------------------------------------------------------------------------------------------------------------- kernels
@triton.jit
def _rms_norm_kernel(X, W, O, D, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    mask = col < D
    x = tl.load(X + row * D + col, mask=mask, other=0.0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
    w = tl.load(W + col, mask=mask, other=0.0).to(tl.float32)
    tl.store(O + row * D + col, (x * inv * w).to(tl.float16), mask=mask)


def rms_norm(x, weight, eps, out=None):
    """fp16 (rows, D) -> fp16 RMSNorm with a learned weight, fp32 arithmetic, one rounding."""
    rows, width = x.shape
    out = torch.empty_like(x) if out is None else out
    _rms_norm_kernel[(rows,)](x, weight, out, width, eps, BLOCK=triton.next_power_of_2(width), num_warps=4)
    return out


@triton.jit
def _qkv_rope_kernel(QKV, BIAS, COS, SIN, Q, K, V, eps, HEADS: tl.constexpr, HB: tl.constexpr, ROT: tl.constexpr,
                     HAS_BIAS: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1) * HB + tl.arange(0, HB)
    dim = tl.arange(0, 64)
    col = dim[None, :]
    half: tl.constexpr = ROT // 2
    partner = tl.where(dim < half, dim + half, tl.where(dim < ROT, dim - half, dim))[None, :]
    src = row * (HEADS * 192) + head[:, None] * 192
    q = tl.load(QKV + src + col).to(tl.float32)
    k = tl.load(QKV + src + 64 + col).to(tl.float32)
    qp = tl.load(QKV + src + partner).to(tl.float32)
    kp = tl.load(QKV + src + 64 + partner).to(tl.float32)
    v = tl.load(QKV + src + 128 + col).to(tl.float32)
    if HAS_BIAS:
        boff = head[:, None] * 192
        q += tl.load(BIAS + boff + col).to(tl.float32)
        k += tl.load(BIAS + boff + 64 + col).to(tl.float32)
        qp += tl.load(BIAS + boff + partner).to(tl.float32)
        kp += tl.load(BIAS + boff + 64 + partner).to(tl.float32)
        v += tl.load(BIAS + boff + 128 + col).to(tl.float32)
    inv_q = tl.rsqrt(tl.sum(q * q, axis=1) / 64 + eps)[:, None]
    inv_k = tl.rsqrt(tl.sum(k * k, axis=1) / 64 + eps)[:, None]
    rot = col < ROT
    cos = tl.load(COS + row * ROT + col, mask=rot, other=1.0)
    sin = tl.load(SIN + row * ROT + col, mask=rot, other=0.0)
    sign = tl.where(col < half, -1.0, 1.0)
    dst = row * (HEADS * 64) + head[:, None] * 64 + col
    tl.store(Q + dst, (q * inv_q * cos + sign * (qp * inv_q) * sin).to(tl.float16))
    tl.store(K + dst, (k * inv_k * cos + sign * (kp * inv_k) * sin).to(tl.float16))
    tl.store(V + dst, v.to(tl.float16))


def qkv_rope(qkv, bias, cos, sin, heads, eps):
    """qkv (rows, heads*3*64) fp16, head-interleaved [q|k|v] per head (+ optional bias): q and k RMS-normalised per head over its 64 channels and
    rotated on the first `rot` channels (rotate-half pairs (i, i + rot/2), cos / sin (rows, rot) fp32), v untouched; three (rows, heads, 64) tensors."""
    rows = qkv.shape[0]
    rot = cos.shape[-1]
    q, k, v = (torch.empty((rows, heads, HEAD_DIM), dtype=torch.float16, device=qkv.device) for _ in range(3))
    _qkv_rope_kernel[(rows, heads // HEADS_PER_PROGRAM)](qkv, bias if bias is not None else qkv, cos, sin, q, k, v, eps, heads, HEADS_PER_PROGRAM, rot,
                                                         bias is not None, num_warps=4)
    return q, k, v


@triton.jit
def _swiglu_kernel(E, BIAS, O, F, SE, SO, BLOCK: tl.constexpr, HAS_BIAS: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = col < F
    gate = tl.load(E + row * SE + col, mask=mask, other=0.0).to(tl.float32)
    value = tl.load(E + row * SE + F + col, mask=mask, other=0.0).to(tl.float32)
    if HAS_BIAS:
        gate += tl.load(BIAS + col, mask=mask, other=0.0).to(tl.float32)
        value += tl.load(BIAS + F + col, mask=mask, other=0.0).to(tl.float32)
    tl.store(O + row * SO + col, (gate / (1.0 + libdevice.exp(-gate)) * value).to(tl.float16), mask=mask)


def swiglu(expanded, bias, out):
    """out[:, c] <- silu(e[:, c] + b[c]) * (e[:, F + c] + b[F + c]) for expanded (rows, 2F) fp16 (+ optional bias (2F)); out (rows, F) may be a view
    of `expanded` itself (the first half: every element is read before it is written by the same program)."""
    rows, width = out.shape
    block = 4096
    _swiglu_kernel[(rows, triton.cdiv(width, block))](expanded, bias if bias is not None else expanded, out, width, expanded.stride(0), out.stride(0),
                                                      block, bias is not None, num_warps=8)
    return out


@triton.jit
def _residual_kernel(Y, BIAS, S, H, D, BLOCK: tl.constexpr, HAS_BIAS: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    mask = col < D
    y = tl.load(Y + row * D + col, mask=mask, other=0.0).to(tl.float32)
    if HAS_BIAS:
        y += tl.load(BIAS + col, mask=mask, other=0.0).to(tl.float32)
    scale = tl.load(S + col, mask=mask, other=0.0).to(tl.float32)
    hidden = tl.load(H + row * D + col, mask=mask, other=0.0).to(tl.float32)
    tl.store(H + row * D + col, (y * scale + hidden).to(tl.float16), mask=mask)


def residual_(hidden, branch, bias, scale):
    """hidden <- hidden + (branch + bias) * scale, in place; hidden and branch (rows, D) fp16 contiguous, scale (D)."""
    rows, width = hidden.shape
    _residual_kernel[(rows,)](branch, bias if bias is not None else branch, scale, hidden, width, BLOCK=triton.next_power_of_2(width),
                              HAS_BIAS=bias is not None, num_warps=4)
    return hidden


# ----------------------------------------------------------------------------------------------------------------------- INT8 ConvRot weights
_hadamards = {}


def _hadamard(device):
    """The 256x256 matrix the INT8 ConvRot linears rotate their activations with (fp16: its entries are +-1/16)."""
    h = _hadamards.get(device)
    if h is None:
        from shared.qtypes.int8_convrot import _regular_hadamard
        h = _hadamards[device] = _regular_hadamard(256, device, torch.float16)
    return h


def int8_convrot_weight(layer):
    """(data int8 (out, in), scale fp32 (out, 1)) of a QLinearInt8ConvRot with group size 256, else None."""
    weight = getattr(layer, "qweight", None)
    data, scale = getattr(weight, "_data", None), getattr(weight, "_scale", None)
    if (data is None or scale is None or data.dtype != torch.int8 or data.ndim != 2 or getattr(layer, "_convrot_group_size", 0) != 256
            or data.shape[1] % 256 or not data.is_cuda or scale.numel() != data.shape[0]):
        return None
    return data, scale


def k_major_weight(data, scale):
    """W_eff^T as (in, out) fp16 from INT8 ConvRot data: rotation of the dequantised weight rows by the group Hadamard, written K-major."""
    out_features, in_features = data.shape
    groups = in_features // 256
    wd = data.to(torch.float16)
    wd.mul_(scale.reshape(out_features, 1))                       # fp32 row scale, one rounding to fp16
    wt = torch.empty((groups, 256, out_features), dtype=torch.float16, device=data.device)
    torch.bmm(_hadamard(data.device).expand(groups, 256, 256), wd.view(out_features, groups, 256).permute(1, 2, 0), out=wt)
    return wt.view(in_features, out_features)


# ----------------------------------------------------------------------------------------------------------------------- checks
def _probe(device):
    """Each kernel and the weight rebuild against the torch ops they replace, on random data of the activations' scale. Synchronizes.

    Only the variant of each kernel that the active mode runs is checked (fp16 GEMMs: the linears' biases are applied inside the kernels and the
    SwiGLU is written over the first half of the projection; INT8 linears: no biases, a separate SwiGLU output), at the decoder's own widths, so
    that the specialisations Triton compiles here are the ones the decode launches (it compiles nothing then)."""
    import torch.nn.functional as F
    try:
        generator = torch.Generator(device=device).manual_seed(0)
        use_bias = FP16_GEMM

        def rand(*shape, scale=1.0):
            return (torch.randn(*shape, device=device, generator=generator) * scale)

        def close(got, ref, tol):
            return bool(torch.isfinite(got).all()) and float((got.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-6)) <= tol

        rows, width, heads, rot = 70, 2048, 32, 48
        x = rand(rows, width, scale=3).half()
        weight = (rand(width) * 0.3 + 1).half()
        norm_ok = close(rms_norm(x, weight, 1e-5), F.rms_norm(x.float(), (width,), weight.float(), 1e-5), 2e-3)

        qkv = rand(rows, heads * 192, scale=2).half()
        bias = rand(heads * 192, scale=0.5).half()
        angles = rand(rows, rot)
        cos, sin = angles.cos(), angles.sin()
        raw = qkv.float() + (bias.float() if use_bias else 0)
        q_ref, k_ref, v_ref = raw.view(rows, heads, 3, HEAD_DIM).unbind(2)
        rope_ok = True
        for got, ref, rotate in zip(qkv_rope(qkv, bias if use_bias else None, cos, sin, heads, 1e-5), (q_ref, k_ref, v_ref), (True, True, False)):
            if rotate:
                ref = ref * torch.rsqrt(ref.pow(2).mean(-1, keepdim=True) + 1e-5)
                first, second = ref[..., :rot // 2], ref[..., rot // 2:rot]
                c, s = cos[:, None, :], sin[:, None, :]
                ref = torch.cat([first * c[..., :rot // 2] - second * s[..., :rot // 2],
                                 second * c[..., rot // 2:] + first * s[..., rot // 2:], ref[..., rot:]], dim=-1)
            rope_ok = rope_ok and close(got, ref, 2e-3)

        ffn = 8192
        expanded = rand(rows, 2 * ffn, scale=3).half()
        bias2 = rand(2 * ffn, scale=0.5).half()
        raw = expanded.float() + (bias2.float() if use_bias else 0)
        ref = F.silu(raw[:, :ffn]) * raw[:, ffn:]
        if use_bias:
            swiglu(expanded, bias2, expanded[:, :ffn])      # in place on the first half
            gate = expanded[:, :ffn]
        else:
            gate = torch.empty(rows, ffn, dtype=torch.float16, device=device)
            swiglu(expanded, None, gate)
        swiglu_ok = close(gate, ref, 2e-3)

        hidden = rand(rows, width, scale=5).half()
        branch = rand(rows, width, scale=2).half()
        layer_scale = rand(width, scale=0.2).half()
        ref = hidden.float() + (branch.float() + (bias[:width].float() if use_bias else 0)) * layer_scale.float()
        residual_(hidden, branch, bias[:width] if use_bias else None, layer_scale)
        res_ok = close(hidden, ref, 2e-3)

        # ConvRot weight: rotate(x) @ dequant(W')^T of the INT8 path against x @ W_eff^T, fp32 reference
        n, k = 384, 512
        data = torch.randint(-127, 128, (n, k), device=device, generator=generator, dtype=torch.int8)
        row_scale = (rand(n, 1).abs() * 0.002 + 0.001).float()
        xs = rand(rows, k, scale=2).half()
        h = _hadamard(device).float()
        rotated = (xs.float().view(rows, k // 256, 256) @ h).view(rows, k)
        ref = rotated @ (data.float() * row_scale).t()
        weight_ok = close(xs @ k_major_weight(data, row_scale), ref, 2e-3)
        torch.cuda.synchronize(device)
        return {"norm": norm_ok, "rope": rope_ok, "swiglu": swiglu_ok, "residual": res_ok, "weight": weight_ok}
    except Exception as exc:
        if os.environ.get("WGP_H3_ROCM_DEBUG") == "1":
            print(f"[H3][ROCm] VAE fast path declined: probe failed ({exc!r})")
        return {}


def ready(device):
    """True when every fused piece reproduces the torch ops on this device (checked once, by whichever thread asks first: another one that asks
    meanwhile waits for the verdict; never while a graph is captured)."""
    status = _checked.get(device)
    if status is None:
        if torch.cuda.is_current_stream_capturing():
            return False
        with _lock:
            status = _checked.get(device)
            if status is None:
                with torch.cuda.device(device):     # a new thread starts on device 0
                    status = _checked[device] = _probe(device)
                if status and not all(status.values()) and os.environ.get("WGP_H3_ROCM_DEBUG") == "1":
                    print(f"[H3][ROCm] VAE fast path declined: {status}")
    return bool(status) and all(status.values())


def prepare():
    """Probe the kernels now, on a background thread, if `configure` switched the path on and nobody has probed yet; the first block call that
    needs the verdict waits for it. The pipeline calls this when denoising is over: the probe then runs while MMGP loads the VAE's weights (3 s)
    instead of lengthening the model load by ~3.8 s. Probing during the load also left the process 3 GB of freed memory that its dedicated-VRAM
    counter kept counting through the whole denoise (peak 18.2 GB against 15.5 GB; the driver's own figure was the same 16.2 GB both ways):
    the probe's allocations changed how the caching allocator laid out the text encoder's segments, which `empty_cache` then gave back."""
    global _armed
    if not _armed:
        return
    _armed = False
    device = torch.device("cuda", torch.cuda.current_device())
    if device not in _checked:
        threading.Thread(target=ready, args=(device,), name="h3-vae-probe", daemon=True).start()


# ----------------------------------------------------------------------------------------------------------------------- block
def _note(name, text):
    if name not in _announced:
        _announced.add(name)
        print(f"[H3][ROCm] {text}")


def _gemm_layers(block):
    """The four INT8 ConvRot weights of a block as {name: (data, scale)}, or None when one of them is anything else."""
    layers = {}
    for name, layer in (("qkv", block.attn.to_qkv), ("out", block.attn.to_out), ("fc1", block.ff.w1), ("fc2", block.ff.w2)):
        weights = int8_convrot_weight(layer)
        if weights is None or layer.bias is None:
            return None
        layers[name] = weights
    return layers


def _attention_branch(block, normed, cos, sin, batch, tokens, gemm):
    """attention(norm1(x)) through the output projection: (rows, width) fp16 plus the output bias still to be added (None when `to_out` added it)."""
    attn = block.attn
    rows, width = normed.shape
    heads = attn.heads
    if gemm is not None:
        qkv, qkv_bias = rocm_tuning.paced_matmul(normed, k_major_weight(*gemm["qkv"]), "qkv"), attn.to_qkv.bias
    else:
        qkv, qkv_bias = attn.to_qkv(normed), None
    q, k, v = qkv_rope(qkv, qkv_bias, cos, sin, heads, attn.norm_q.eps)
    del qkv
    qkv_list = [t.view(batch, tokens, heads, HEAD_DIM) for t in (q, k, v)]
    q = k = v = None
    attended = pay_attention(qkv_list, causal=False, recycle_q=True)
    rocm_tuning.flush()
    attended = attended.reshape(rows, width)
    if gemm is not None:
        return rocm_tuning.paced_matmul(attended, k_major_weight(*gemm["out"]), "out"), attn.to_out.bias
    return attn.to_out(attended), None


def _feed_forward(block, normed, gemm):
    """ff(norm2(x)) over the rows of `normed`, which it overwrites: (rows, width) fp16 plus the bias of w2 still to be added (None when w2 added it).
    Row chunks keep the (rows, 2*ffn) projection under the byte budget; the SwiGLU result replaces the gate half of that projection in place."""
    ff = block.ff
    rows = normed.shape[0]
    ffn = ff.w2.in_features
    step = -(-rows // max(1, -(-rows * 2 * ffn * 2 // EXPANDED_BYTES)))
    if gemm is not None:
        fc1, fc2 = k_major_weight(*gemm["fc1"]), k_major_weight(*gemm["fc2"])
    for start in range(0, rows, step):
        part = normed[start:start + step]
        if gemm is not None:
            expanded = rocm_tuning.paced_matmul(part, fc1, "fc1")
            gate = swiglu(expanded, ff.w1.bias, expanded[:, :ffn])
            rocm_tuning.paced_matmul(gate, fc2, "fc2", out=part)
        else:
            expanded = ff.w1(part)
            gate = swiglu(expanded, None, torch.empty((part.shape[0], ffn), dtype=torch.float16, device=normed.device))
            part.copy_(ff.w2(gate))
        del expanded, gate
    rocm_tuning.flush()
    return normed, (ff.w2.bias if gemm is not None else None)


def _run(block, rows_x, cos, sin, batch, tokens, gemm):
    """One block on the (rows, width) fp16 rows `rows_x`, updated in place."""
    normed = rms_norm(rows_x, block.norm1.weight, block.norm1.eps)
    branch, bias = _attention_branch(block, normed, cos, sin, batch, tokens, gemm)
    residual_(rows_x, branch, bias, block.scale1)
    del branch
    rms_norm(rows_x, block.norm2.weight, block.norm2.eps, out=normed)
    branch, bias = _feed_forward(block, normed, gemm)
    residual_(rows_x, branch, bias, block.scale2)
    return rows_x


def _rel(a, b):
    a, b = a.float().reshape(-1), b.float().reshape(-1)
    return float((a - b).norm() / b.norm().clamp_min(1e-9))


def _selfcheck(block, x, rotary_emb, cos, sin, gemm):
    """Dev (WGP_H3_VAE_SELFCHECK=1), first block call only: every stage of the fast path against the module's own ops on the same input."""
    import torch.nn.functional as F
    from .components import video_autoencoder as va
    attn, ff = block.attn, block.ff
    batch, tokens, width = x.shape
    rows, heads = batch * tokens, attn.heads
    report = {}
    with torch.no_grad():
        n1_ref = block.norm1(x.to(block.norm1.weight.dtype)).to(x.dtype)
        n1 = rms_norm(x.view(rows, width), block.norm1.weight, block.norm1.eps)
        report["norm1"] = _rel(n1, n1_ref)
        captured = {}
        original = va.pay_attention

        def capture(qkv_list, *args, **kwargs):   # the q / k / v the module's own RMSNorm + RoPE hand to its attention call
            captured["qkv"] = [t.clone() for t in qkv_list]
            return torch.zeros_like(qkv_list[0])
        va.pay_attention = capture
        try:
            attn([n1_ref.clone()], rotary_emb)
        finally:
            va.pay_attention = original
        q_ref, k_ref, v_ref = captured["qkv"]
        q, k, v = qkv_rope(attn.to_qkv(n1_ref).reshape(rows, -1), None, cos, sin, heads, attn.norm_q.eps)
        report["q"], report["k"], report["v"] = _rel(q, q_ref), _rel(k, k_ref), _rel(v, v_ref)
        attended = pay_attention([t.clone() for t in (q_ref, k_ref, v_ref)], causal=False, recycle_q=True)
        sdpa = F.scaled_dot_product_attention(*(t[0, :, :4].transpose(0, 1).float() for t in (q_ref, k_ref, v_ref)))
        report["attention(tile 0, 4 heads vs sdpa)"] = _rel(attended[0, :, :4].transpose(0, 1), sdpa)
        branch_ref = attn([n1_ref.clone()], rotary_emb)
        branch, bias = _attention_branch(block, n1, cos, sin, batch, tokens, gemm)
        report["attention branch"] = _rel(branch.float() + (bias.float() if bias is not None else 0), branch_ref)
        n2_ref = block.norm2(x.to(block.norm2.weight.dtype)).to(x.dtype)
        ff_ref = ff([n2_ref.clone()])
        n2 = rms_norm(x.view(rows, width), block.norm2.weight, block.norm2.eps)
        branch, bias = _feed_forward(block, n2.clone(), gemm)
        report["feed forward branch"] = _rel(branch.float() + (bias.float() if bias is not None else 0), ff_ref)
        reference = block._forward_reference([x.clone()], rotary_emb)
        mine = x.clone()
        _run(block, mine.view(rows, width), cos, sin, batch, tokens, gemm)
        report["block output"] = _rel(mine, reference)
        torch.cuda.synchronize()
    print(f"[H3][ROCm][selfcheck] VAE block ({'fp16 GEMMs' if gemm is not None else 'INT8 linears'}), relative L2 vs the module's ops: "
          + ", ".join(f"{name} {err:.2e}" for name, err in report.items()), flush=True)


def block_forward(block, hidden_states, rotary_emb):
    """`MiniMaxH3VideoTransformerBlock.forward` for a block of 10k+ fp16 rows; None (before touching `hidden_states`) when the call is not one this
    path covers, and the module then runs its own code."""
    x = hidden_states[0]
    attn, ff = block.attn, block.ff
    if (not ENABLED or x.dtype != torch.float16 or x.ndim != 3 or not x.is_cuda or not x.is_contiguous() or rotary_emb is None
            or not hasattr(attn, "to_qkv") or torch.is_grad_enabled() and x.requires_grad):
        return None
    batch, tokens, width = x.shape
    rows, heads = batch * tokens, attn.heads
    cos, sin = rotary_emb
    if (rows < MIN_ROWS or attn.dim_head != HEAD_DIM or heads * HEAD_DIM != width or heads % HEADS_PER_PROGRAM or cos.ndim != 4
            or cos.shape[:2] != (batch, tokens) or cos.shape[2] != 1 or cos.shape[3] % 2 or cos.shape[3] > HEAD_DIM or cos.shape != sin.shape
            or cos.dtype != torch.float32 or not cos.is_contiguous() or not sin.is_contiguous()
            or ff.w1.out_features != 2 * ff.w2.in_features or ff.w2.in_features % 8 or ff.w2.out_features != width or not ready(x.device)):
        return None
    gemm = _gemm_layers(block) if FP16_GEMM else None
    if (torch.is_autocast_enabled("cuda") or any(p.dtype != torch.float16 or p.device != x.device for p in (block.norm1.weight, block.norm2.weight,
                                                                                                          block.scale1, block.scale2))):
        return None
    if gemm is None and any(not isinstance(layer, torch.nn.Linear) for layer in (attn.to_qkv, attn.to_out, ff.w1, ff.w2)):
        return None
    cos, sin = cos.view(rows, -1), sin.view(rows, -1)
    _note("vae", "the video VAE decoder runs on fused fp16 kernels" + (" and fp16 rocBLAS products of the INT8 ConvRot weights" if gemm else "")
          + " (profile minimax_h3_fl2va_eros_nvfp4).")
    if SELFCHECK and not _selfchecked:
        _selfchecked.append(True)
        for mode in ((None, gemm) if gemm is not None else (None,)):
            _selfcheck(block, x, rotary_emb, cos, sin, mode)
    hidden_states.clear()
    _run(block, x.view(rows, width), cos, sin, batch, tokens, gemm)
    return x


def prefetch():
    """Read the VAE's checkpoint into the OS page cache on a background thread (once at a time). The decoder's weights are lazy mappings of that
    file that MMGP copies to the GPU when the decode starts, one 4 KB page fault at a time (~0.9 GB/s: 3.0 s for the 2.6 GB INT8 file, 5.3 s when
    the system is short of RAM); after a sequential read of the file they are soft faults. The pipeline calls this when the transformer takes
    over, so the read runs during the 200 s denoise instead of in front of the decode."""
    global _prefetching
    if _weights is None or _prefetching is not None and _prefetching.is_alive():
        return
    from shared.utils import file_prefetch
    _prefetching = file_prefetch.start([_weights], label="h3-vae")


def configure(video_vae, enabled, weights_path=None):
    """Route the transformer blocks of this VAE instance through `block_forward` (or back to their own code). Call for every H3 profile that
    builds or reuses the VAE: only the profile that asks for it runs the fast path. `weights_path`: the checkpoint the VAE was loaded from, if
    this call knows it (`prefetch` reads it ahead of the decode)."""
    global _armed, _weights
    blocks = getattr(getattr(video_vae, "decoder", None), "transformer_blocks", None)
    if blocks is None:
        return 0
    on = bool(enabled) and ENABLED and torch.version.hip is not None
    _armed = on          # `prepare` checks the kernels once denoising is over; nothing here may touch the GPU (this runs while the models load)
    _weights = weights_path if on else None
    for block in blocks:
        block._rocm = block_forward if on else None
    return len(blocks) if on else 0

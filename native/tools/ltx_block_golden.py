#!/usr/bin/env python3
# Regenerating this golden needs the reference models under backend/engine, and those import the Python memory manager - so does this
# generator itself, for the manager's shared attention state. The package left the tree on 2026-12-20 (handoff Section 2), so this
# generator runs only from a checkout that still carries it. The golden it wrote is committed, and the native tests hold to it.
"""Golden tensors for LTX 2.5 Distilled transformer blocks, taken from the engine's own block code.

The native core runs real blocks of the LTX 2.5 Distilled transformer and has to be judged against the engine, not
against a re-derivation of it. This tool is the engine's side of that comparison. For each requested block it builds the
engine's BasicAVTransformerBlock (video stream; the audio stream and the audio/video cross attention are switched off),
fills it with the real checkpoint's weights of that block, runs it on the CPU on fixed seeded inputs and writes every
tensor a native implementation needs in order to be checked stage by stage.

What is the engine's and what is this script's
  * The block, its attention, RoPE application, norms, gates and feed-forward are the engine's own modules, imported
    as they are. The recorded stage tensors are what those modules produced.
  * The ConvRot activation rotation is the engine's own function (shared.qtypes.int8_convrot._rotate_activation).
  * The int8 weights are dequantised the way the engine's weight tensor does it: (int8 * float32 row scale), rounded once
    to the compute dtype. The engine's quantised linear rotates the input and runs a plain linear on that weight;
    ConvRotLinear below is that generic path, nothing more.
  * The inputs are seeded random tensors and a position grid. The modulation vectors come from the engine's own
    AdaLayerNormSingle with the checkpoint's own weights. They are realistic in structure, not traced from a clip.
  * The engine's GPU-only fast paths are not used (no device is visible to this process). The CUDA questions the
    engine asks at import time are answered with a CPU stand-in; they only choose chunk sizes and which kernel family
    is eligible, never the arithmetic.
  * A few intermediate tensors the engine does not expose (q and k after their norm and after RoPE, the softmax
    probabilities) are re-derived here from the engine's own projections with plain float64 arithmetic. They are marked
    "derived" in the summary, and the re-derivation is checked against the engine's own attention output; a mismatch
    there stops the tool.

Outputs
  --out-dir  where the golden files go (safetensors, float32 tensors), by default Temp/golden/
  --summary  a JSON record that is committed: hash of every golden file, tensor statistics, run parameters, the digests
             of the engine sources, how far the engine's own bfloat16 run is from its float32 run, and the finding
             about the engine's cached RoPE path (see RopeCacheFinding). Default native/tests/data/ltx25_block_golden.json

The golden files are not committed. Run this tool with the reference engine's interpreter (it needs torch and the
engine's own imports), for example:

    <reference python> native/tools/ltx_block_golden.py [--blocks 0 24 47] [--grid 2 4 8] [--context 32]

No GPU is touched: the HIP and CUDA runtimes are told they have no devices before torch is imported.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ENGINE = REPO / "backend" / "engine"
SCHEMA = "zethus.native.ltx_block_golden/2"
KEY_PREFIX = "model.diffusion_model."

# The engine files whose content defines "the reference" here; their digests are recorded so a stale golden is detectable.
REFERENCE_SOURCES = (
    "models/ltx2/ltx_core/model/transformer/transformer.py",
    "models/ltx2/ltx_core/model/transformer/attention.py",
    "models/ltx2/ltx_core/model/transformer/rope.py",
    "models/ltx2/ltx_core/model/transformer/feed_forward.py",
    "models/ltx2/ltx_core/model/transformer/gelu_approx.py",
    "models/ltx2/ltx_core/model/transformer/adaln.py",
    "models/ltx2/ltx_core/model/transformer/timestep_embedding.py",
    "models/ltx2/ltx_core/utils.py",
    "shared/qtypes/int8_convrot.py",
)

INPUTS = ("x", "context", "mod", "prompt_mod", "cos", "sin")
# Tensors the golden carries after the inputs, in the order a native run meets them. Every one is stored as float32.
# "engine" ones are recorded from the engine's own modules; "derived" ones are re-derived from them (see above).
STAGES = (
    ("n1", "engine"), ("q_proj1", "engine"), ("k_proj1", "engine"), ("v_proj1", "engine"), ("gate_logits1", "engine"),
    ("qn1", "derived"), ("kn1", "derived"), ("qr1", "derived"), ("kr1", "derived"), ("probs1", "derived"),
    ("core1", "engine"), ("a1", "engine"), ("x1", "engine"),
    ("ctx_mod", "engine"), ("n2", "engine"), ("q_proj2", "engine"), ("k_proj2", "engine"), ("v_proj2", "engine"),
    ("gate_logits2", "engine"), ("qn2", "derived"), ("kn2", "derived"), ("probs2", "derived"),
    ("core2", "engine"), ("a2", "engine"), ("x2", "engine"),
    ("nf", "engine"), ("h1", "engine"), ("f", "engine"), ("out", "engine"),
)
NOISE_FLOOR_STAGES = tuple(name for name, kind in STAGES if kind == "engine")


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def manifest_component() -> dict:
    manifest = json.loads((REPO / "native" / "manifests" / "ltx2_5_distilled.json").read_text(encoding="utf-8"))
    return next(c for c in manifest["components"] if c["id"] == "transformer")


def find_checkpoint(explicit: str | None) -> Path:
    component = manifest_component()
    root = Path(explicit or os.environ.get("ZETHUS_CKPTS_DIR") or (REPO / "ckpts"))
    for candidate in (root / component["path"], root / Path(component["path"]).name):
        if candidate.is_file():
            return candidate
    raise SystemExit(f"the transformer checkpoint '{component['path']}' is not under {root} (set ZETHUS_CKPTS_DIR or --ckpts)")


def manifest_record() -> dict:
    component = manifest_component()
    return {key: component[key] for key in ("path", "file_size", "tensor_count", "tensor_table_sha256",
                                            "binding_table_sha256", "config_sha256")}


# --------------------------------------------------------------------------------------------- environment
def prepare_cpu_environment() -> None:
    """No device may be visible to this process: it is a CPU reference and must not take part in the GPU lease."""
    os.environ["HIP_VISIBLE_DEVICES"] = "-1"
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def answer_cuda_probes_for_cpu(torch) -> None:
    """The engine asks the CUDA runtime a few things at import time and while sizing chunks (compute capability, device
    properties, free memory). With every device hidden those calls raise; answer them as a roomy CPU stand-in. With
    capability (0, 0) no GPU kernel is eligible, so the engine takes its plain PyTorch paths."""
    torch.cuda.get_device_capability = lambda *a, **k: (0, 0)
    torch.cuda.get_device_properties = lambda *a, **k: type(
        "CpuStandIn", (), {"name": "cpu", "major": 0, "minor": 0, "total_memory": 1 << 34, "multi_processor_count": 1})()
    torch.cuda.current_device = lambda: 0
    torch.cuda.mem_get_info = lambda *a, **k: (1 << 33, 1 << 34)
    torch.cuda.is_current_stream_capturing = lambda: False


class Engine:
    """The engine's modules, imported once."""

    def __init__(self) -> None:
        sys.path.insert(0, str(ENGINE))
        import torch

        answer_cuda_probes_for_cpu(torch)
        from mmgp import offload

        offload.shared_state["_attention"] = "sdpa"  # PyTorch's scaled-dot-product attention: the plain reference path
        from models.ltx2.ltx_core.model.transformer import adaln as adaln_mod
        from models.ltx2.ltx_core.model.transformer import rope as rope_mod
        from models.ltx2.ltx_core.model.transformer import transformer as transformer_mod
        from models.ltx2.ltx_core.model.transformer import transformer_args as args_mod
        from shared.qtypes import int8_convrot

        self.torch = torch
        self.adaln = adaln_mod
        self.rope = rope_mod
        self.transformer = transformer_mod
        self.args = args_mod
        self.convrot = int8_convrot


# ---------------------------------------------------------------------------------------------- checkpoint
class Checkpoint:
    """A safetensors file read by its own header (8-byte length, JSON table, raw data). The engine's memory manager swaps
    the safetensors loader for its own, so this tool reads the format directly: it is small and it is the same contract
    the native loader follows."""

    DTYPES = {"F32": "float32", "F16": "float16", "BF16": "bfloat16", "I8": "int8", "U8": "uint8", "I32": "int32",
              "I64": "int64", "F64": "float64"}

    def __init__(self, path: Path, torch) -> None:
        self.path = path
        self._torch = torch
        with open(path, "rb") as handle:
            length = struct.unpack("<Q", handle.read(8))[0]
            header = json.loads(handle.read(length).decode("utf-8"))
        self._base = 8 + length
        self.metadata = header.pop("__metadata__", {})
        self._table = header

    def has(self, key: str) -> bool:
        return key in self._table

    def get(self, key: str):
        entry = self._table[key]
        start, end = entry["data_offsets"]
        with open(self.path, "rb") as handle:
            handle.seek(self._base + start)
            raw = bytearray(handle.read(end - start))
        dtype = getattr(self._torch, self.DTYPES[entry["dtype"]])
        return self._torch.frombuffer(raw, dtype=dtype).reshape(entry["shape"])

    def transformer_config(self) -> dict:
        return json.loads(self.metadata["config"])["transformer"]


def decode_quant_config(blob) -> dict:
    return json.loads(bytes(blob.reshape(-1).tolist()).decode("utf-8"))


def make_convrot_linear_class(engine: Engine):
    torch = engine.torch
    rotate = engine.convrot._rotate_activation

    class ConvRotLinear(torch.nn.Linear):
        """The engine's generic INT8 ConvRot linear: rotate the input by the group Hadamard, then a plain linear on the
        dequantised weight."""

        def __init__(self, data, scale, bias, group: int, dtype) -> None:
            super().__init__(data.shape[1], data.shape[0], bias=bias is not None, device="meta")
            self.convrot_group = group
            self.weight = torch.nn.Parameter((data.to(torch.float32) * scale.to(torch.float32)).to(dtype), requires_grad=False)
            if bias is not None:
                self.bias = torch.nn.Parameter(bias.to(dtype), requires_grad=False)

        def forward(self, x):
            return torch.nn.functional.linear(rotate(x, self.convrot_group), self.weight, self.bias)

    return ConvRotLinear


def build_block(engine: Engine, checkpoint: Checkpoint, index: int, dtype, stream: str = "video"):
    """The engine's block with the real weights of block `index`: the video stream (the default) or, with stream="audio", the
    audio stream with the video stream switched off, which is how the engine's audio-only model builds its blocks (the audio
    stream's width, heads, context width and feed-forward bias come from the audio_* entries of the checkpoint's config; the
    LTXModel default of audio_ff_bias is True, which the checkpoint's audio feed-forward biases confirm). With stream="both" it is
    the joint model's block: both streams and the audio/video cross attention (audio_to_video_attn, video_to_audio_attn and the two
    scale_shift_table_a2v_ca_* tables), the way the engine builds it when both modalities are present."""
    torch = engine.torch
    cfg = checkpoint.transformer_config()
    if stream not in ("video", "audio", "both"):
        raise SystemExit(f"unknown stream '{stream}' (video, audio or both)")
    rope_type = engine.rope.LTXRopeType(cfg["rope_type"])

    def stream_config(which: str):
        if which == "audio":
            heads, head_dim = cfg["audio_num_attention_heads"], cfg["audio_attention_head_dim"]
            context_dim, ff_bias = cfg["audio_cross_attention_dim"], cfg.get("audio_ff_bias", True)
        else:
            heads, head_dim = cfg["num_attention_heads"], cfg["attention_head_dim"]
            context_dim, ff_bias = cfg["cross_attention_dim"], cfg["ff_bias"]
        return engine.transformer.TransformerConfig(
            dim=heads * head_dim, heads=heads, d_head=head_dim, context_dim=context_dim,
            apply_gated_attention=cfg["apply_gated_attention"], cross_attention_adaln=cfg["cross_attention_adaln"],
            ff_bias=ff_bias)

    # "both" is the joint model's block: the two streams and the audio/video cross attention between them
    video_config = stream_config("video") if stream in ("video", "both") else None
    audio_config = stream_config("audio") if stream in ("audio", "both") else None
    with torch.device("meta"):
        block = engine.transformer.BasicAVTransformerBlock(
            index, video=video_config, audio=audio_config, rope_type=rope_type, norm_eps=cfg["norm_eps"])
    prefix = f"{KEY_PREFIX}transformer_blocks.{index}."
    convrot_linear = make_convrot_linear_class(engine)
    quantised = []
    for path, module in list(block.named_modules()):
        if not isinstance(module, torch.nn.Linear):
            continue
        base = prefix + path
        weight = checkpoint.get(base + ".weight")
        bias = checkpoint.get(base + ".bias") if checkpoint.has(base + ".bias") else None
        if checkpoint.has(base + ".comfy_quant"):
            quant = decode_quant_config(checkpoint.get(base + ".comfy_quant"))
            expected = engine.convrot.convrot_group_size(weight.shape[1])
            if (quant.get("format") != "int8_tensorwise" or not quant.get("convrot")
                    or int(quant.get("convrot_groupsize", 0)) != expected or weight.dtype != torch.int8):
                raise SystemExit(f"{base}: a quantisation record this tool does not know: {quant}, weight {weight.dtype}")
            scale = checkpoint.get(base + ".weight_scale")
            if scale.shape != (weight.shape[0], 1) or scale.dtype != torch.float32:
                raise SystemExit(f"{base}.weight_scale is {tuple(scale.shape)} {scale.dtype}, expected ({weight.shape[0]}, 1) float32")
            parent_path, _, name = path.rpartition(".")
            parent = block.get_submodule(parent_path) if parent_path else block
            setattr(parent, name, convrot_linear(weight, scale, bias, expected, dtype))
            quantised.append(path)
        else:
            module.weight = torch.nn.Parameter(weight.to(dtype), requires_grad=False)
            if bias is not None:
                module.bias = torch.nn.Parameter(bias.to(dtype), requires_grad=False)
    for name, parameter in list(block.named_parameters()):
        if parameter.is_meta:
            tensor = checkpoint.get(prefix + name)
            keep_float32 = "scale_shift_table" in name  # the engine casts the tables itself, per call (the cross tables too)
            parent_path, _, leaf = name.rpartition(".")
            parent = block.get_submodule(parent_path) if parent_path else block
            setattr(parent, leaf, torch.nn.Parameter(tensor.to(torch.float32 if keep_float32 else dtype), requires_grad=False))
    left = [name for name, p in block.named_parameters() if p.is_meta]
    if left:
        raise SystemExit(f"parameters left without weights: {left}")
    return block.eval(), quantised


def build_adaln(engine: Engine, checkpoint: Checkpoint, name: str, coefficient: int, dim: int):
    """The engine's AdaLayerNormSingle with the checkpoint's own weights, in float32."""
    torch = engine.torch
    with torch.device("meta"):
        module = engine.adaln.AdaLayerNormSingle(dim, embedding_coefficient=coefficient)
    state = {}
    for key in ("emb.timestep_embedder.linear_1.weight", "emb.timestep_embedder.linear_1.bias",
                "emb.timestep_embedder.linear_2.weight", "emb.timestep_embedder.linear_2.bias",
                "linear.weight", "linear.bias"):
        state[key] = checkpoint.get(f"{KEY_PREFIX}{name}.{key}").to(torch.float32)
    module.load_state_dict(state, assign=True)
    return module.eval()


# --------------------------------------------------------------------------------------------------- inputs
def make_positions(torch, grid, fps: float = 24.0, scale=(8, 32, 32)):
    """Patch bounds of a frames x height x width latent grid, (1, 3, tokens, 2): time in seconds, space in pixels."""
    frames, height, width = grid
    f = torch.arange(frames).view(frames, 1, 1).expand(frames, height, width).reshape(-1)
    h = torch.arange(height).view(1, height, 1).expand(frames, height, width).reshape(-1)
    w = torch.arange(width).view(1, 1, width).expand(frames, height, width).reshape(-1)
    low = torch.stack([f * scale[0] / fps, h * scale[1], w * scale[2]]).float()
    high = torch.stack([(f + 1) * scale[0] / fps, (h + 1) * scale[1], (w + 1) * scale[2]]).float()
    return torch.stack([low, high], dim=-1).unsqueeze(0)


def seeded_normal(torch, shape, seed: int, std: float = 1.0):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=generator, dtype=torch.float32) * std


# ----------------------------------------------------------------------------------------- recording a run
class SpyKit:
    """Forward hooks and a spy on the gated residual add, to record the block's intermediate tensors."""

    def __init__(self, engine: Engine, block) -> None:
        self.engine = engine
        self.block = block
        self.records: dict[str, object] = {}
        self._handles = []
        self._adds: list = []
        self._original_add = None

    def _keep(self, name, tensor) -> None:
        self.records[name] = tensor.detach().to(self.engine.torch.float32).clone()

    def attach(self) -> None:
        block = self.block
        for tag, attn in (("1", block.attn1), ("2", block.attn2)):
            self._handles.append(attn.register_forward_pre_hook(self._attention_input(tag), with_kwargs=True))
            self._handles.append(attn.to_q.register_forward_hook(lambda m, a, o, t=tag: self._keep("q_proj" + t, o)))
            self._handles.append(attn.to_k.register_forward_hook(lambda m, a, o, t=tag: self._keep("k_proj" + t, o)))
            self._handles.append(attn.to_v.register_forward_hook(lambda m, a, o, t=tag: self._keep("v_proj" + t, o)))
            self._handles.append(attn.to_gate_logits.register_forward_hook(lambda m, a, o, t=tag: self._keep("gate_logits" + t, o)))
            self._handles.append(attn.to_out.register_forward_pre_hook(lambda m, a, t=tag: self._keep("core" + t, a[0])))
            self._handles.append(attn.register_forward_hook(lambda m, a, o, t=tag: self._keep("a" + t, o)))
        fc1, fc2 = block.ff.net[0].proj, block.ff.net[2]
        self._handles.append(fc1.register_forward_pre_hook(lambda m, a: self._keep("nf", a[0])))
        self._handles.append(fc1.register_forward_hook(lambda m, a, o: self._keep("h1", o)))  # before the in-place GELU
        self._handles.append(fc2.register_forward_hook(lambda m, a, o: self._keep("f", o)))
        module = self.engine.transformer
        self._original_add = module._gated_add_

        def spy(residual, x_list, gate):
            self._original_add(residual, x_list, gate)
            self._adds.append(residual.detach().to(self.engine.torch.float32).clone())

        module._gated_add_ = spy

    def _attention_input(self, tag):
        def hook(module, args, kwargs):
            self._keep("n" + tag, args[0][0])
            if tag == "2":
                self._keep("ctx_mod", kwargs["context_list"][0])
        return hook

    def detach(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        if self._original_add is not None:
            self.engine.transformer._gated_add_ = self._original_add
            self._original_add = None
        if len(self._adds) == 2:
            self.records["x1"], self.records["x2"] = self._adds
        else:
            raise SystemExit(f"expected two gated residual adds in a video-only block, saw {len(self._adds)}")


def run_block(engine: Engine, block, inputs: dict, dtype, rope):
    torch = engine.torch
    kit = SpyKit(engine, block)
    kit.attach()
    args = engine.args.TransformerArgs(
        x=inputs["x"].to(dtype).clone(), context=inputs["context"].to(dtype), context_mask=None,
        timesteps=inputs["mod"].to(dtype), embedded_timestep=inputs["mod"].to(dtype),
        positional_embeddings=rope, cross_positional_embeddings=None,
        cross_scale_shift_timestep=None, cross_gate_timestep=None, prompt_timestep=inputs["prompt_mod"].to(dtype))
    try:
        with torch.no_grad():
            video, _ = block(args, None)
    finally:
        kit.detach()
    kit.records["out"] = video.x.detach().to(torch.float32).clone()
    return kit.records


# --------------------------------------------------------------------------- derived attention intermediates
def rederive_attention(torch, rec: dict, tag: str, q_weight, k_weight, eps: float, heads: int, cos=None, sin=None) -> dict:
    """q and k after their norm (RMS over all heads with a learned weight) and after split RoPE, the softmax probabilities,
    and the gated attention output, from the engine's own projections, in float64. The engine's attention output
    ("core") is the check on this."""
    d = torch.float64
    q, k, v = rec["q_proj" + tag].to(d), rec["k_proj" + tag].to(d), rec["v_proj" + tag].to(d)
    batch, tokens, inner = q.shape
    context_tokens = k.shape[1]
    head_dim = inner // heads

    def rms(x, weight):
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * weight.to(d)

    def rotate(x):
        view = x.view(batch, -1, heads, head_dim).transpose(1, 2)  # (B, H, T, dh)
        half = head_dim // 2
        a, b = view[..., :half], view[..., half:]
        c, s = cos.to(d), sin.to(d)
        turned = torch.cat([a * c - b * s, b * c + a * s], dim=-1)
        return turned.transpose(1, 2).reshape(batch, -1, inner)

    qn, kn = rms(q, q_weight), rms(k, k_weight)
    qr, kr = (rotate(qn), rotate(kn)) if cos is not None else (qn, kn)
    qh = qr.view(batch, tokens, heads, head_dim).transpose(1, 2)
    kh = kr.view(batch, context_tokens, heads, head_dim).transpose(1, 2)
    vh = v.view(batch, context_tokens, heads, head_dim).transpose(1, 2)
    probs = torch.softmax(qh @ kh.transpose(-1, -2) / math.sqrt(head_dim), dim=-1)
    gate = 2.0 * torch.sigmoid(rec["gate_logits" + tag].to(d))  # (B, T, H)
    core = ((probs @ vh) * gate.transpose(1, 2).unsqueeze(-1)).transpose(1, 2).reshape(batch, tokens, inner)
    out = {"qn" + tag: qn, "kn" + tag: kn, "probs" + tag: probs, "core": core}
    if cos is not None:
        out["qr" + tag], out["kr" + tag] = qr, kr
    return out


# ----------------------------------------------------------------------------------------------- statistics
def stats(tensor) -> dict:
    torch = sys.modules["torch"]
    flat = tensor.reshape(-1).to(torch.float64)
    return {
        "shape": list(tensor.shape),
        "l2": float(flat.norm()),
        "absmax": float(flat.abs().max()),
        "mean": float(flat.mean()),
        "std": float(flat.std()),
        "sha256_f32": hashlib.sha256(tensor.to(torch.float32).contiguous().numpy().tobytes()).hexdigest(),
    }


def distance(a, b) -> dict:
    """How far a is from b: relative L2 error and the largest absolute difference."""
    torch = sys.modules["torch"]
    a64, b64 = a.reshape(-1).to(torch.float64), b.reshape(-1).to(torch.float64)
    diff = a64 - b64
    reference = float(b64.norm())
    return {"rel_l2": float(diff.norm()) / reference if reference > 0 else float(diff.norm()),
            "max_abs": float(diff.abs().max())}


def engine_digests() -> dict:
    return {rel: sha256_of(ENGINE / rel) for rel in REFERENCE_SOURCES}


# ------------------------------------------------------------------------- RoPE: tables and the cached path
def rope_tables_from_definition(torch, positions, dim: int, heads: int, theta: float, max_pos):
    """cos/sin of the split RoPE from its definition, in float64, independent of the engine's helpers: padded index p of the
    dim/2 entries maps to u = p - pad (identity for u < 0), axis = u % axes, frequency j = u // axes, angle = freq[j] *
    (2 * pos[axis] / max_pos[axis] - 1); entries are then grouped per head. Returns (1, heads, tokens, dim/2/heads)."""
    import numpy as np
    axes = positions.shape[1]
    n_freq = dim // (2 * axes)
    freq = np.power(theta, np.linspace(0.0, 1.0, n_freq, dtype=np.float64)) * np.pi / 2
    pos = positions.double().numpy()[0].mean(axis=-1)  # patch centres, (axes, tokens)
    tokens = pos.shape[1]
    total = dim // 2
    pad = total - n_freq * axes
    cos = np.ones((tokens, total))
    sin = np.zeros((tokens, total))
    for p in range(pad, total):
        u = p - pad
        axis, j = u % axes, u // axes
        angle = freq[j] * (2.0 * pos[axis] / max_pos[axis] - 1.0)
        cos[:, p], sin[:, p] = np.cos(angle), np.sin(angle)
    shape = (1, tokens, heads, -1)
    return (torch.tensor(cos).view(shape).transpose(1, 2), torch.tensor(sin).view(shape).transpose(1, 2))


class RopeCacheFinding:
    """The engine builds a second RoPE representation for production use (build_rope_cache: per-axis tables applied in
    groups of heads). For split RoPE with three axes, 32 heads of 128 and the 2 padding entries that 4096 // 6 leaves,
    that representation does not reproduce the reference tables: heads 3, 6, ..., 30 miss the rotation of their first two
    frequency entries. This tool measures it every time it runs (plain tensor and whole block) and records it, because it
    decides which RoPE the native implementation is checked against: the reference tables (precompute_freqs_cis), which
    are what the model was trained with."""

    @staticmethod
    def measure(engine: Engine, positions, cfg: dict, grid_generator, tables, inputs, block, heads: int, dim: int) -> dict:
        torch = engine.torch
        rope_type = engine.rope.LTXRopeType(cfg["rope_type"])
        try:
            cache = engine.rope.build_rope_cache(
                positions, dim=dim, out_dtype=torch.float32, theta=cfg["positional_embedding_theta"],
                max_pos=list(cfg["positional_embedding_max_pos"]), use_middle_indices_grid=cfg["use_middle_indices_grid"],
                num_attention_heads=heads, rope_type=rope_type, freq_grid_generator=grid_generator)
            plain = seeded_normal(torch, (1, positions.shape[2], dim), 7)
            reference = plain.clone()
            engine.rope.apply_rotary_emb_inplace(reference, tables, rope_type)
            cached = plain.clone()
            engine.rope.apply_rope_cache_inplace(cached, cache)
            head_dim = dim // heads
            differ = (reference - cached).abs().view(1, -1, heads, head_dim)
            bad_heads = [int(h) for h in torch.nonzero(differ.amax(dim=(0, 1, 3)) > 1e-5).flatten()]
            bad_entries = [int(e) for e in torch.nonzero(differ.amax(dim=(0, 1, 2)) > 1e-5).flatten()]
            whole_block = None
            if block is not None:
                a = run_block(engine, block, inputs, torch.float32, tables)["out"]
                b = run_block(engine, block, inputs, torch.float32, cache)["out"]
                whole_block = distance(b, a)
            return {"plain_tensor": distance(cached, reference), "heads_that_differ": bad_heads,
                    "entries_within_head_that_differ": bad_entries, "block_output": whole_block}
        except Exception as error:  # the cache path leans on engine helpers; record why it could not be measured
            return {"unavailable": f"{type(error).__name__}: {str(error)[:200]}"}


# -------------------------------------------------------------------------------------------- one golden
def golden_for_block(engine: Engine, checkpoint: Checkpoint, cfg: dict, shared: dict, index: int, options) -> tuple[str, dict]:
    torch = engine.torch
    heads, head_dim = cfg["num_attention_heads"], cfg["attention_head_dim"]
    dim = heads * head_dim
    inputs, tokens = shared["inputs"], shared["tokens"]
    name = f"ltx25_block{index:02d}_t{tokens}_s{options.context}"
    out_path = Path(options.out_dir) / (name + ".safetensors")

    t0 = time.time()
    block, quantised = build_block(engine, checkpoint, index, torch.float32)
    print(f"[golden {index}] block built in {time.time() - t0:.1f}s ({len(quantised)} int8 ConvRot linears)")
    t0 = time.time()
    tables = (inputs["cos"], inputs["sin"])
    records = run_block(engine, block, inputs, torch.float32, tables)
    print(f"[golden {index}] float32 run {time.time() - t0:.1f}s; |out| mean {float(records['out'].abs().mean()):.4f}, "
          f"max {float(records['out'].abs().max()):.1f}")

    # the engine's cached RoPE path, measured against the reference tables (once is enough: it does not depend on the block)
    rope_finding = None
    if not shared.get("rope_finding_done"):
        rope_finding = RopeCacheFinding.measure(engine, shared["positions"], cfg, shared["grid_generator"], tables, inputs,
                                                block, heads, dim)
        shared["rope_finding_done"] = True
        shared["rope_finding"] = rope_finding
        print(f"[golden {index}] engine cached RoPE vs reference tables: {json.dumps(rope_finding)[:300]}")

    # derived intermediates and the check that they reproduce the engine's own attention output
    eps = cfg["norm_eps"]
    derived = {}
    check = {}
    for tag, attn, rope in (("1", block.attn1, tables), ("2", block.attn2, None)):
        got = rederive_attention(torch, records, tag, attn.q_norm.weight.detach(), attn.k_norm.weight.detach(), eps, heads,
                                 *(rope if rope else ()))
        core = got.pop("core")
        check["core" + tag] = distance(core, records["core" + tag])
        derived.update({key: value.to(torch.float32) for key, value in got.items()})
    worst = max(value["rel_l2"] for value in check.values())
    print(f"[golden {index}] derived attention vs engine core: " + ", ".join(f"{k} {v['rel_l2']:.2e}" for k, v in check.items()))
    if worst > 1e-4:
        raise SystemExit(f"the re-derived attention does not reproduce the engine's output (rel L2 {worst:.2e}); not writing")

    # the engine's own bfloat16 run against its float32 run: the noise floor a bfloat16 implementation sits on
    noise_floor = {}
    out_bf16 = None
    if not options.skip_bf16:
        t0 = time.time()
        del block
        block16, _ = build_block(engine, checkpoint, index, torch.bfloat16)
        records16 = run_block(engine, block16, inputs, torch.bfloat16, tables)
        del block16
        for stage in NOISE_FLOOR_STAGES:
            noise_floor[stage] = distance(records16[stage], records[stage])
        out_bf16 = records16["out"]
        print(f"[golden {index}] bfloat16 run {time.time() - t0:.1f}s; engine bf16 vs f32 at the output: "
              f"rel_l2 {noise_floor['out']['rel_l2']:.3e}, max |diff| {noise_floor['out']['max_abs']:.3e}")

    tensors = {key: inputs[key] for key in INPUTS}
    tensors.update(records)
    tensors.update(derived)
    if out_bf16 is not None:
        tensors["out_bf16"] = out_bf16
    missing = [stage for stage, _ in STAGES if stage not in tensors]
    if missing:
        raise SystemExit(f"the run did not produce: {missing}")
    from safetensors.torch import save_file

    out_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {"schema": SCHEMA, "block": str(index), "tokens": str(tokens), "context": str(options.context),
                "seed": str(options.seed), "sigma": str(options.sigma), "grid": "x".join(map(str, options.grid))}
    save_file({key: value.contiguous() for key, value in tensors.items()}, str(out_path), metadata=metadata)
    entry = {
        "block": index,
        "golden_file": {"name": out_path.name, "bytes": out_path.stat().st_size, "sha256": sha256_of(out_path)},
        "kinds": {stage: kind for stage, kind in STAGES},
        "tensors": {key: stats(tensors[key]) for key in (*INPUTS, *(stage for stage, _ in STAGES), *(["out_bf16"] if out_bf16 is not None else []))},
        "derived_vs_engine_attention_output": check,
        "engine_bf16_vs_f32": noise_floor,
    }
    print(f"[golden {index}] wrote {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")
    return name, entry


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--blocks", type=int, nargs="+", default=[0], help="transformer block indices (default 0)")
    parser.add_argument("--grid", type=int, nargs=3, default=(2, 4, 8), metavar=("F", "H", "W"),
                        help="latent grid of video tokens, frames x height x width (default 2 4 8 = 64 tokens)")
    parser.add_argument("--context", type=int, default=32, help="text context tokens (default 32)")
    parser.add_argument("--seed", type=int, default=20261028)
    parser.add_argument("--sigma", type=float, default=0.9, help="noise level the modulation is computed for (default 0.9)")
    parser.add_argument("--ckpts", default=None, help="checkpoint root (default ZETHUS_CKPTS_DIR or <repo>/ckpts)")
    parser.add_argument("--out-dir", default=str(REPO / "Temp" / "golden"), help="where the golden files are written")
    parser.add_argument("--summary", default=str(REPO / "native" / "tests" / "data" / "ltx25_block_golden.json"))
    parser.add_argument("--threads", type=int, default=0, help="CPU threads (0: the interpreter's default)")
    parser.add_argument("--skip-bf16", action="store_true", help="skip the bfloat16 run (and the noise floor it measures)")
    options = parser.parse_args()

    started = time.time()
    prepare_cpu_environment()
    engine = Engine()
    torch = engine.torch
    if options.threads > 0:
        torch.set_num_threads(options.threads)
    checkpoint_path = find_checkpoint(options.ckpts)
    checkpoint = Checkpoint(checkpoint_path, torch)
    cfg = checkpoint.transformer_config()
    heads, head_dim = cfg["num_attention_heads"], cfg["attention_head_dim"]
    dim = heads * head_dim
    tokens = options.grid[0] * options.grid[1] * options.grid[2]
    print(f"[golden] checkpoint {checkpoint_path.name}; blocks {options.blocks}; {tokens} tokens ({'x'.join(map(str, options.grid))}), "
          f"{options.context} context tokens; dim {dim}, {heads} heads; rope {cfg['rope_type']}; threads {torch.get_num_threads()}")

    # ------------------------------------------------------------------------------- inputs (all float32)
    rope_type = engine.rope.LTXRopeType(cfg["rope_type"])
    positions = make_positions(torch, options.grid)
    grid_generator = (engine.rope.generate_freq_grid_np if cfg.get("frequencies_precision") == "float64"
                      else engine.rope.generate_freq_grid_pytorch)
    max_pos = list(cfg["positional_embedding_max_pos"])
    cos, sin = engine.rope.precompute_freqs_cis(
        positions, dim=dim, out_dtype=torch.float32, theta=cfg["positional_embedding_theta"], max_pos=max_pos,
        use_middle_indices_grid=cfg["use_middle_indices_grid"], num_attention_heads=heads, rope_type=rope_type,
        freq_grid_generator=grid_generator)
    exact_cos, exact_sin = rope_tables_from_definition(torch, positions, dim, heads, cfg["positional_embedding_theta"], max_pos)
    rope_tables = {"cos_vs_float64_definition": distance(cos, exact_cos), "sin_vs_float64_definition": distance(sin, exact_sin),
                   "note": ("the engine forms each angle in float32 (frequency * (2 * pos / max_pos - 1)); the angles reach "
                            "about 1.6e4 rad, so float32 rounding of the angle alone moves cos/sin by up to ~1e-3. The "
                            "reference tables are the engine's float32 ones, and a native implementation matches them by "
                            "forming the angle in float32 the same way.")}
    print(f"[golden] RoPE tables vs their float64 definition: cos {rope_tables['cos_vs_float64_definition']}, "
          f"sin {rope_tables['sin_vs_float64_definition']}")
    scale_multiplier = float(cfg["timestep_scale_multiplier"])
    timestep = torch.tensor([options.sigma * scale_multiplier], dtype=torch.float32)
    main_adaln = build_adaln(engine, checkpoint, "adaln_single", 9 if cfg["cross_attention_adaln"] else 6, dim)
    prompt_adaln = build_adaln(engine, checkpoint, "prompt_adaln_single", 2, dim)
    with torch.no_grad():
        mod = main_adaln.linear(main_adaln.silu(main_adaln.emb(timestep, hidden_dtype=torch.float32))).view(1, 1, -1)
        prompt_mod = prompt_adaln.linear(prompt_adaln.silu(prompt_adaln.emb(timestep, hidden_dtype=torch.float32))).view(1, 1, -1)
    del main_adaln, prompt_adaln
    inputs = {
        "x": seeded_normal(torch, (1, tokens, dim), options.seed),
        "context": seeded_normal(torch, (1, options.context, cfg["cross_attention_dim"]), options.seed + 1),
        "mod": mod.contiguous(), "prompt_mod": prompt_mod.contiguous(),
        "cos": cos.contiguous(), "sin": sin.contiguous(),
    }
    shared = {"inputs": inputs, "tokens": tokens, "positions": positions, "grid_generator": grid_generator}

    goldens = {}
    for index in options.blocks:
        name, entry = golden_for_block(engine, checkpoint, cfg, shared, index, options)
        goldens[name] = entry

    # ------------------------------------------------------------------------------------- the summary file
    reference = {
        "what": ("The engine's own LTX 2.5 Distilled transformer block (video stream) run on the CPU with the real "
                 "checkpoint weights of one block and seeded inputs; stage tensors recorded for native comparison. "
                 "The golden files are regenerated by native/tools/ltx_block_golden.py and are not committed."),
        "parameters": {"grid_frames_height_width": list(options.grid), "tokens": tokens, "context_tokens": options.context,
                       "seed": options.seed, "sigma": options.sigma, "timestep_scale_multiplier": scale_multiplier,
                       "dim": dim, "heads": heads, "head_dim": head_dim, "ffn_dim": 4 * dim, "rope_type": cfg["rope_type"],
                       "norm_eps": cfg["norm_eps"], "frequencies_precision": cfg.get("frequencies_precision"),
                       "positional_embedding_theta": cfg["positional_embedding_theta"], "max_pos": max_pos,
                       "use_middle_indices_grid": cfg["use_middle_indices_grid"],
                       "attention": "softmax(q k^T / sqrt(head_dim)) v, scaled-dot-product, float32 softmax",
                       "timestep": "one modulation vector for every token (uniform noise level)"},
        "checkpoint": manifest_record(),
        "engine_sources_sha256": engine_digests(),
        "torch": torch.__version__,
        "rope_tables": rope_tables,
        "rope_cache_finding": shared.get("rope_finding"),
        "rope_cache_finding_doc": " ".join(RopeCacheFinding.__doc__.split()),
    }
    summary_path = Path(options.summary)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    merged = {}
    if summary_path.is_file():
        try:
            previous = json.loads(summary_path.read_text(encoding="utf-8"))
            if (previous.get("schema") == SCHEMA and previous.get("reference", {}).get("engine_sources_sha256")
                    == reference["engine_sources_sha256"] and previous["reference"]["parameters"] == reference["parameters"]):
                merged = previous.get("goldens", {})  # same reference, same inputs: keep the goldens of other blocks
        except (ValueError, KeyError):
            merged = {}
    merged.update(goldens)
    summary = {"schema": SCHEMA, "reference": reference, "goldens": dict(sorted(merged.items())),
               "seconds_last_run": round(time.time() - started, 1)}
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[golden] wrote {summary_path} ({len(summary['goldens'])} golden(s): {', '.join(summary['goldens'])})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
# Regenerating this golden needs the reference models under backend/engine, and those import the Python memory manager - so does this
# generator itself, for the manager's shared attention state. The package left the tree on 2026-12-20 (handoff Section 2), so this
# generator runs only from a checkout that still carries it. The golden it wrote is committed, and the native tests hold to it.
"""Golden tensors for MiniMax H3 transformer blocks, taken from the engine's own block code.

The native core runs real blocks of the MiniMax H3 DiT and has to be judged against the engine, not against a
re-derivation of it. This tool is the engine's side of that comparison. For each requested block it builds the engine's
DiTBlock (the model's blocks, with the model's own defaults for width, heads, feed-forward and eps), fills it with the
real checkpoint's weights of that block, runs it on the CPU on a fixed seeded input over a real packed layout and writes
every tensor a native implementation needs in order to be checked stage by stage.

What is the engine's and what is this script's
  * The block, its attention, the norms, the SwiGLU feed-forward and the gated residuals are the engine's own modules,
    imported as they are (models/minimax_h3/transformer.py and the shared kernels' own CPU paths). The recorded stage
    tensors are what those modules produced.
  * The packed layout (text | first/last keyframes | audio | target video), its position ids and token tags come from the
    engine's own build_packed_sequence; the per-row timesteps from its build_row_timesteps. The unique-timestep table,
    the adaLN row (timestep index * 3 + modality tag) and the segments of equal modulation are the few lines of
    MiniMaxH3Model.forward (transformer.py, "adaln_indices ... segments") that build them, copied here; they need no
    model, only a layout. The time embedding is the engine's own TimeEmbedder with the checkpoint's own float32 weights.
  * The RoPE table is the engine's own recipe (positions * rope.inv_freq per axis, axes concatenated, cos and sin
    stacked) over the checkpoint's own rope.inv_freq buffer.
  * The ConvRot activation rotation is the engine's own function (shared.qtypes.int8_convrot._rotate_activation).
  * The int8 weights are dequantised the way the engine's weight tensor does it: (int8 * float32 row scale), rounded once
    to the compute dtype. The engine's quantised linear rotates the input by the group Hadamard and runs a plain linear on
    that weight; ConvRotLinear below is that generic path, nothing more. Five linears per block are quantised: the adaLN
    projection (group 64) and qkv, out, fc1 and fc2 (group 256).
  * The input is a seeded random tensor. The text tags are a synthetic pattern that uses all three modality tags (the
    real ones come from the prompt encoder). They are realistic in structure, not traced from a clip.
  * The engine's GPU-only fast paths are not used (no device is visible to this process). The CUDA questions the engine
    asks at import time are answered with a CPU stand-in; they only choose chunk sizes and which kernel family is
    eligible, never the arithmetic. Sol attention and Veda are GPU paths (Sol is also an opt-in): the block is built
    without them, so attention is PyTorch's scaled-dot-product attention over the whole packed sequence, the dense
    definition both sparse variants approximate.
  * A few intermediate tensors the engine does not expose (q and k after their per-head norm and after RoPE, the softmax
    probabilities) are re-derived here from the engine's own projections with plain float64 arithmetic. They are marked
    "derived" in the summary, and the re-derivation is checked against the engine's own attention output; a mismatch
    there stops the tool.

Outputs
  --out-dir  where the golden files go (safetensors; float32 tensors, plus the float64 position ids and int64 index
             tensors of the layout), by default Temp/golden/
  --summary  a JSON record that is committed: hash of every golden file, tensor statistics, run parameters, the layout,
             the digests of the engine sources, and how far the engine's own bfloat16 run is from its float32 run.
             Default native/tests/data/h3_block_golden.json

The golden files are not committed. Run this tool with the reference engine's interpreter (it needs torch and the
engine's own imports), for example:

    <reference python> native/tools/h3_block_golden.py [--blocks 0 24 49] [--grid 4 6 8] [--text 20] [--audio 6]

No GPU is touched: the HIP and CUDA runtimes are told they have no devices before torch is imported.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import os
import struct
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ENGINE = REPO / "backend" / "engine"
SCHEMA = "zethus.native.h3_block_golden/1"

# The engine files whose content defines "the reference" here; their digests are recorded so a stale golden is detectable.
REFERENCE_SOURCES = (
    "models/minimax_h3/transformer.py",
    "models/minimax_h3/components/packing.py",
    "models/minimax_h3/convrot_layout.py",
    "shared/attention.py",
    "shared/kernels/ops.py",
    "shared/qtypes/int8_convrot.py",
)

# Tensors every golden file carries first: the block input and the layout/modulation it runs on.
LAYOUT_TENSORS = ("position_ids", "token_tags", "text_indices", "audio_indices", "video_indices",
                  "timestep", "timestep_indices", "segments", "time_sinusoid", "temb", "inv_freq", "rope")
INPUTS = ("x",)
# Tensors the golden carries after the inputs, in the order a native run meets them. Stored as float32.
# "engine" ones are recorded from the engine's own modules; "derived" ones are re-derived from them (see above).
STAGES = (
    ("adaln", "engine"),  # the six modulation chunks of this block: shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp
    ("n1", "engine"), ("qkv", "engine"),
    ("qn", "derived"), ("kn", "derived"), ("qr", "derived"), ("kr", "derived"), ("probs", "derived"),
    ("core", "engine"), ("attn_out", "engine"), ("x1", "engine"),
    ("n2", "engine"), ("fc1", "engine"), ("act", "engine"), ("mlp_out", "engine"), ("out", "engine"),
)
NOISE_FLOOR_STAGES = tuple(name for name, kind in STAGES if kind == "engine")

# The modality tags of the engine's packed sequence (components/packing.py), read back from the module at run time.
TAG_PATTERN = ("text", 12), ("video", 4), ("audio", 4)  # for the default 20 text tokens; scaled by --text


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def manifest_component() -> dict:
    manifest = json.loads((REPO / "native" / "manifests" / "h3_fl2va.json").read_text(encoding="utf-8"))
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
    keys = ("path", "file_size", "tensor_count", "tensor_table_sha256", "binding_table_sha256", "config_sha256")
    return {key: component[key] for key in keys if key in component}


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
        from models.minimax_h3 import transformer as transformer_mod
        from models.minimax_h3.components import packing as packing_mod
        from shared.qtypes import int8_convrot

        self.torch = torch
        self.transformer = transformer_mod
        self.packing = packing_mod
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

    def shape(self, key: str) -> list:
        return list(self._table[key]["shape"])

    def get(self, key: str):
        entry = self._table[key]
        start, end = entry["data_offsets"]
        with open(self.path, "rb") as handle:
            handle.seek(self._base + start)
            raw = bytearray(handle.read(end - start))
        dtype = getattr(self._torch, self.DTYPES[entry["dtype"]])
        return self._torch.frombuffer(raw, dtype=dtype).reshape(entry["shape"])


def decode_quant_config(blob) -> dict:
    return json.loads(bytes(blob.reshape(-1).tolist()).decode("utf-8"))


def model_config(engine: Engine, checkpoint: Checkpoint) -> dict:
    """The model's configuration. H3's checkpoint carries none: the model's own constructor defaults are the architecture
    (transformer.py, MiniMaxH3Model.__init__). Every dimension is checked against the tensor shapes of the real file, so a
    drift between the two stops the tool."""
    signature = inspect.signature(engine.transformer.MiniMaxH3Model.__init__)
    defaults = {name: p.default for name, p in signature.parameters.items() if p.default is not inspect.Parameter.empty}
    cfg = {
        "hidden": defaults["hidden_size"], "layers": defaults["num_layers"],
        "refiner_layers": defaults["token_refiner_num_layers"],
        "heads": defaults["num_attention_heads"], "head_dim": defaults["attention_head_dim"],
        "ffn": defaults["ffn_hidden_size"], "time_freq": defaults["timestep_input_dim"],
        "time_hidden": defaults["time_embed_hidden_size"], "time_dim": defaults["time_embed_dim"],
        "rope_len": defaults["rope_inv_freq_len"], "rope_theta": float(defaults["rope_theta"]),
        "norm_eps": float(defaults["norm_eps"]), "qk_norm_eps": float(defaults["qk_norm_eps"]),
        "patch_size": tuple(defaults["patch_size"]), "latents": defaults["latents_dim"],
        "audio_latents": defaults["audio_latents_dim"],
    }
    inner = cfg["heads"] * cfg["head_dim"]
    expected = {
        "blocks.0.norm1.weight": [cfg["hidden"]],
        "blocks.0.attn.q_norm.weight": [cfg["head_dim"]],
        "blocks.0.attn.qkv_proj.weight": [3 * inner, cfg["hidden"]],
        "blocks.0.attn.out_proj.weight": [cfg["hidden"], inner],
        "blocks.0.mlp.fc1.weight": [2 * cfg["ffn"], cfg["hidden"]],
        "blocks.0.mlp.fc2.weight": [cfg["hidden"], cfg["ffn"]],
        "blocks.0.adaln_proj.linear.weight": [6 * 3 * cfg["hidden"], cfg["time_dim"]],
        "time_embedder.proj_in.weight": [cfg["time_hidden"], cfg["time_freq"]],
        "time_embedder.proj_out.weight": [cfg["time_dim"], cfg["time_hidden"]],
        "rope.inv_freq": [cfg["rope_len"]],
    }
    for key, shape in expected.items():
        if not checkpoint.has(key) or checkpoint.shape(key) != shape:
            found = checkpoint.shape(key) if checkpoint.has(key) else "missing"
            raise SystemExit(f"{key}: the file has {found}, the engine's model defaults imply {shape}")
    layers = 0
    while checkpoint.has(f"blocks.{layers}.norm1.weight"):
        layers += 1
    if layers != cfg["layers"]:
        raise SystemExit(f"the file has {layers} blocks, the engine's model defaults say {cfg['layers']}")
    return cfg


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


def build_block(engine: Engine, checkpoint: Checkpoint, cfg: dict, index: int, dtype):
    """The engine's DiTBlock with the real weights of block `index`, built the way MiniMaxH3Model builds its blocks (adaLN
    in the compute dtype, SiLU on the time embedding, no Sol attention)."""
    torch = engine.torch
    with torch.device("meta"):
        block = engine.transformer.DiTBlock(
            cfg["hidden"], cfg["heads"], cfg["head_dim"], cfg["ffn"], cfg["time_dim"], cfg["norm_eps"], cfg["qk_norm_eps"],
            apply_silu=True, adaln_dtype=dtype, sol_attention=None, dtype=dtype)
    prefix = f"blocks.{index}."
    convrot_linear = make_convrot_linear_class(engine)
    quantised = {}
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
            quantised[path] = {"group": expected, "in_features": int(weight.shape[1]), "out_features": int(weight.shape[0])}
        else:
            module.weight = torch.nn.Parameter(weight.to(dtype), requires_grad=False)
            if bias is not None:
                module.bias = torch.nn.Parameter(bias.to(dtype), requires_grad=False)
    for name, parameter in list(block.named_parameters()):
        if parameter.is_meta:
            tensor = checkpoint.get(prefix + name)
            parent_path, _, leaf = name.rpartition(".")
            parent = block.get_submodule(parent_path) if parent_path else block
            setattr(parent, leaf, torch.nn.Parameter(tensor.to(dtype), requires_grad=False))
    left = [name for name, p in block.named_parameters() if p.is_meta]
    if left:
        raise SystemExit(f"parameters left without weights: {left}")
    return block.eval(), quantised


def build_time_embedder(engine: Engine, checkpoint: Checkpoint, cfg: dict):
    """The engine's TimeEmbedder with the checkpoint's own weights, in float32 (the model locks these to float32)."""
    torch = engine.torch
    with torch.device("meta"):
        module = engine.transformer.TimeEmbedder(cfg["time_freq"], cfg["time_hidden"], cfg["time_dim"], dtype=torch.float32)
    state = {key: checkpoint.get("time_embedder." + key).to(torch.float32)
             for key in ("proj_in.weight", "proj_in.bias", "proj_out.weight", "proj_out.bias")}
    module.load_state_dict(state, assign=True)
    return module.eval()


# --------------------------------------------------------------------------------------------------- layout
def seeded_normal(torch, shape, seed: int, std: float = 1.0):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=generator, dtype=torch.float32) * std


def make_text_tags(engine: Engine, count: int):
    """A synthetic tag per text token that uses all three modalities, so every adaLN chunk of the block is exercised:
    mostly text, then a few tokens tagged video, then a few tagged audio. The real tags come from the prompt encoder."""
    torch, packing = engine.torch, engine.packing
    tags = {"text": packing.MINIMAX_H3_TEXT_TAG, "video": packing.MINIMAX_H3_VIDEO_TAG, "audio": packing.MINIMAX_H3_AUDIO_TAG}
    base = sum(n for _, n in TAG_PATTERN)
    counts = [max(1, round(n * count / base)) for _, n in TAG_PATTERN]
    counts[0] += count - sum(counts)  # whatever rounding leaves goes to the text run
    if counts[0] < 1:
        raise SystemExit(f"--text {count} is too small for a text/video/audio tag pattern")
    return torch.cat([torch.full((n,), tags[name], dtype=torch.long) for (name, _), n in zip(TAG_PATTERN, counts)])


def build_layout(engine: Engine, options) -> dict:
    """The packed layout of a first/last-frame job and the per-row modulation, the way MiniMaxH3Model.forward builds them."""
    torch, packing, transformer = engine.torch, engine.packing, engine.transformer
    patch = engine.patch_size
    frames, height, width = options.grid
    if height % patch[1] or width % patch[2]:
        raise SystemExit(f"--grid height and width must be multiples of the patch size {patch[1:]}")
    keyframes = [{"anchor": "first", "latent_frame_count": 1}, {"anchor": "last", "latent_frame_count": 1}]
    anchors = tuple((k["anchor"], k["latent_frame_count"], k.get("frame_index")) for k in keyframes)
    text_tags = make_text_tags(engine, options.text)
    with torch.device("cpu"):  # MiniMaxH3Model._layout, no references and no audio conditioning (a first/last-frame job)
        layout = packing.build_packed_sequence(
            text_tags, frames, height, width, options.audio, patch, anchors, 24.0 / options.fps,
            audio_condition_anchors=(), target_condition_audio_latents=0, target_condition_video_frames=0,
            target_spatial_context=None, audio_time_offset=0.0)

    # MiniMaxH3Model.forward: the noise levels arrive as float32 tensors and are turned into row timesteps
    sigma_video = torch.tensor([options.sigma_video], dtype=torch.float32)
    sigma_audio = torch.tensor([options.sigma_audio], dtype=torch.float32)
    rows_per_frame = (height // patch[1]) * (width // patch[2])
    timestep, timestep_indices = packing.build_row_timesteps(
        layout,
        float(1.0 - sigma_video[0]),
        float(1.0 - sigma_audio.flatten()[0]),
        max(float(1.0 - sigma_video[0]), transformer.VISUAL_COND_TIMESTEP),
        transformer.AUDIO_COND_TIMESTEP,
        keyframe_timesteps=transformer._keyframe_timesteps(keyframes, rows_per_frame))
    # the lines of forward() that make the segments: one adaLN row per (timestep, modality tag), runs of equal rows
    adaln_indices = timestep_indices * 3 + layout.token_tags.clamp_min(0)
    changes = torch.cat((torch.ones(1, dtype=torch.bool), adaln_indices[1:] != adaln_indices[:-1],
                         torch.ones(1, dtype=torch.bool))).nonzero().flatten()
    segments = [(int(changes[index]), int(changes[index + 1]), int(adaln_indices[changes[index]]))
                for index in range(changes.numel() - 1)]
    return {"layout": layout, "text_tags": text_tags, "timestep": timestep, "timestep_indices": timestep_indices,
            "segments": segments, "keyframes": keyframes, "rows_per_frame": rows_per_frame,
            "sigma_video": sigma_video, "sigma_audio": sigma_audio}


def layout_tensors(engine: Engine, checkpoint: Checkpoint, cfg: dict, shared: dict) -> dict:
    """Everything the layout hands to a block: position ids, tags, index sets, timesteps, segments, the time embedding
    and the RoPE tables (float32 and bfloat16, the latter being what the engine's bfloat16 run builds)."""
    torch, transformer = engine.torch, engine.transformer
    layout = shared["layout"]
    time_embedder = build_time_embedder(engine, checkpoint, cfg)
    with torch.no_grad():
        temb = time_embedder(shared["timestep"])
        # the sinusoid in front of the embedder's two linears (TimeEmbedder.forward, its first lines), checked below
        half = cfg["time_freq"] // 2
        frequencies = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / half)
        angles = shared["timestep"].to(torch.float32).unsqueeze(1) * frequencies.unsqueeze(0)
        sinusoid = torch.cat((angles.cos(), angles.sin()), dim=-1)
        again = time_embedder.proj_out(torch.nn.functional.silu(time_embedder.proj_in(sinusoid)))
    check = distance(again, temb)
    if check["rel_l2"] > 1e-6:
        raise SystemExit(f"the sinusoid copied here does not reproduce the engine's time embedding ({check})")

    inv_freq = checkpoint.get("rope.inv_freq").to(torch.float32)
    formula = transformer.RotaryEmbedding(cfg["rope_len"], cfg["rope_theta"]).inv_freq
    shared["inv_freq_vs_formula"] = distance(inv_freq, formula)
    positions = layout.position_ids.to(torch.float32)  # MiniMaxH3Model.forward: float32 positions * inv_freq, axes side by side
    rope_angles = torch.cat((positions.unsqueeze(-1) * inv_freq.view(1, 1, -1)).unbind(dim=1), dim=-1)
    rope = {torch.float32: transformer._rope_table(rope_angles, torch.float32),
            torch.bfloat16: transformer._rope_table(rope_angles, torch.bfloat16)}
    tensors = {
        "position_ids": layout.position_ids.to(torch.float64).contiguous(),
        "token_tags": layout.token_tags.to(torch.long),
        "text_indices": layout.text_indices.to(torch.long),
        "audio_indices": layout.audio_indices.to(torch.long),
        "video_indices": layout.video_indices.to(torch.long),
        "timestep": shared["timestep"].to(torch.float32),
        "timestep_indices": shared["timestep_indices"].to(torch.long),
        "segments": torch.tensor(shared["segments"], dtype=torch.long),
        "time_sinusoid": sinusoid.contiguous(),
        "temb": temb.detach().contiguous(),
        "inv_freq": inv_freq.contiguous(),
        "rope": rope[torch.float32].contiguous(),
    }
    return {"tensors": tensors, "temb": temb.detach(), "rope": rope, "sinusoid_check": check}


# ----------------------------------------------------------------------------------------- recording a run
class SpyKit:
    """Forward hooks and a spy on the gated residual, to record the block's intermediate tensors. The block works in place
    (the norms and the SwiGLU write over their inputs, the residual over the block's input), so every tensor is cloned at
    the moment it is seen."""

    def __init__(self, engine: Engine, block) -> None:
        self.engine = engine
        self.block = block
        self.records: dict[str, object] = {}
        self._chunks: dict[str, list] = {}
        self._handles = []
        self._adds: list = []
        self._original_gated = None

    def _keep(self, name, tensor) -> None:
        self.records[name] = tensor.detach().to(self.engine.torch.float32).clone()

    def _chunk(self, name, tensor) -> None:  # the feed-forward runs by chunks of rows
        self._chunks.setdefault(name, []).append(tensor.detach().to(self.engine.torch.float32).clone())

    def attach(self) -> None:
        torch, block = self.engine.torch, self.block
        add = self._handles.append
        add(block.adaln_proj.register_forward_hook(lambda m, a, o: self._keep("adaln", torch.stack(list(o)))))
        add(block.attn.register_forward_pre_hook(lambda m, a: self._keep("n1", a[0][0])))
        add(block.attn.qkv_proj.register_forward_hook(lambda m, a, o: self._keep("qkv", o)))
        add(block.attn.out_proj.register_forward_pre_hook(lambda m, a: self._keep("core", a[0])))
        add(block.attn.out_proj.register_forward_hook(lambda m, a, o: self._keep("attn_out", o)))
        add(block.mlp.register_forward_pre_hook(lambda m, a: self._keep("n2", a[0][0])))
        add(block.mlp.fc1.register_forward_hook(lambda m, a, o: self._chunk("fc1", o)))  # before the in-place SwiGLU
        add(block.mlp.fc2.register_forward_pre_hook(lambda m, a: self._chunk("act", a[0])))
        add(block.mlp.fc2.register_forward_hook(lambda m, a, o: self._chunk("mlp_out", o)))
        module = self.engine.transformer
        self._original_gated = module._gated_residual

        def spy(hidden_list, gate_list, branch_list, segments):
            result = self._original_gated(hidden_list, gate_list, branch_list, segments)
            self._adds.append(result.detach().to(torch.float32).clone())
            return result

        module._gated_residual = spy

    def detach(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        if self._original_gated is not None:
            self.engine.transformer._gated_residual = self._original_gated
            self._original_gated = None
        for name, parts in self._chunks.items():
            self.records[name] = parts[0] if len(parts) == 1 else self.engine.torch.cat(parts, dim=0)
        if len(self._adds) == 2:
            self.records["x1"], self.records["out_residual"] = self._adds
        else:
            raise SystemExit(f"expected two gated residuals in a block, saw {len(self._adds)} "
                             "(a fused path took the block; this tool needs the plain one)")


def run_block(engine: Engine, block, x, layout: dict, dtype):
    torch = engine.torch
    kit = SpyKit(engine, block)
    kit.attach()
    try:
        with torch.no_grad():
            hidden = block([x.to(dtype).clone()], layout["temb"], layout["segments"], layout["rope"][dtype])
    finally:
        kit.detach()
    kit.records["out"] = hidden.detach().to(torch.float32).clone()
    return kit.records


# --------------------------------------------------------------------------- derived attention intermediates
def rederive_attention(torch, rec: dict, q_weight, k_weight, eps: float, heads: int, head_dim: int, rope) -> dict:
    """q and k after their per-head RMS norm and after split-half RoPE, the softmax probabilities and the attention output,
    from the engine's own qkv projection, in float64. The qkv rows are [q | k | v], each heads x head_dim, heads major.
    RoPE rotates channels [0, pairs) against [pairs, 2 * pairs) of every head by the table's (cos, sin) of the token; the
    remaining head channels are left alone. The engine's attention output ("core") is the check on this."""
    d = torch.float64
    qkv = rec["qkv"].to(d)
    tokens = qkv.shape[0]
    inner = heads * head_dim
    q, k, v = qkv[:, :inner], qkv[:, inner:2 * inner], qkv[:, 2 * inner:]
    cos, sin = rope[0, :, 0, :, 0].to(d), rope[0, :, 0, :, 1].to(d)  # (tokens, pairs)
    pairs = cos.shape[-1]

    def rms(x, weight):  # per (token, head) over head_dim, with the learned weight
        x = x.reshape(tokens, heads, head_dim)
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * weight.to(d)

    def rotate(x):
        first, second = x[..., :pairs], x[..., pairs:2 * pairs]
        turned = x.clone()
        turned[..., :pairs] = first * cos.unsqueeze(1) - second * sin.unsqueeze(1)
        turned[..., pairs:2 * pairs] = second * cos.unsqueeze(1) + first * sin.unsqueeze(1)
        return turned

    qn, kn = rms(q, q_weight), rms(k, k_weight)
    qr, kr = rotate(qn), rotate(kn)
    scores = torch.einsum("shd,thd->hst", qr, kr) / math.sqrt(head_dim)
    probs = torch.softmax(scores, dim=-1)
    core = torch.einsum("hst,thd->shd", probs, v.reshape(tokens, heads, head_dim)).reshape(tokens, inner)
    flat = lambda t: t.reshape(tokens, inner)
    return {"qn": flat(qn), "kn": flat(kn), "qr": flat(qr), "kr": flat(kr), "probs": probs, "core": core}


# ----------------------------------------------------------------------------------------------- statistics
def stats(tensor) -> dict:
    torch = sys.modules["torch"]
    flat = tensor.reshape(-1).to(torch.float64)
    stored = tensor.contiguous() if tensor.dtype in (torch.float32, torch.float64, torch.int64) else tensor.to(torch.float32).contiguous()
    return {
        "shape": list(tensor.shape),
        "dtype": str(stored.dtype).replace("torch.", ""),
        "l2": float(flat.norm()),
        "absmax": float(flat.abs().max()),
        "mean": float(flat.mean()),
        "std": float(flat.std()) if flat.numel() > 1 else 0.0,
        "sha256": hashlib.sha256(stored.numpy().tobytes()).hexdigest(),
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


# -------------------------------------------------------------------------------------------- one golden
def golden_for_block(engine: Engine, checkpoint: Checkpoint, cfg: dict, shared: dict, index: int, options) -> tuple[str, dict]:
    torch = engine.torch
    tokens = shared["layout"].sequence_length
    name = f"h3_block{index:02d}_s{tokens}"
    out_path = Path(options.out_dir) / (name + ".safetensors")
    x = shared["x"]
    layout = shared["tensors"]

    t0 = time.time()
    block, quantised = build_block(engine, checkpoint, cfg, index, torch.float32)
    print(f"[golden {index}] block built in {time.time() - t0:.1f}s ({len(quantised)} int8 ConvRot linears: "
          + ", ".join(f"{path} g{info['group']}" for path, info in quantised.items()) + ")")
    t0 = time.time()
    records = run_block(engine, block, x, {"temb": layout["temb"], "segments": shared["segments"], "rope": layout["rope"]}, torch.float32)
    records.pop("out_residual")  # the second gated residual is the block output, recorded as "out"
    print(f"[golden {index}] float32 run {time.time() - t0:.1f}s; |out| mean {float(records['out'].abs().mean()):.4f}, "
          f"max {float(records['out'].abs().max()):.1f}")

    # derived intermediates and the check that they reproduce the engine's own attention output
    got = rederive_attention(torch, records, block.attn.q_norm.weight.detach(), block.attn.k_norm.weight.detach(),
                             cfg["qk_norm_eps"], cfg["heads"], cfg["head_dim"], layout["rope_f32"])
    core = got.pop("core")
    check = {"core": distance(core, records["core"])}
    derived = {key: value.to(torch.float32) for key, value in got.items()}
    print(f"[golden {index}] derived attention vs engine core: rel_l2 {check['core']['rel_l2']:.2e}, "
          f"max |diff| {check['core']['max_abs']:.2e}")
    if check["core"]["rel_l2"] > 1e-4:
        raise SystemExit(f"the re-derived attention does not reproduce the engine's output "
                         f"(rel L2 {check['core']['rel_l2']:.2e}); not writing")

    # the engine's own bfloat16 run against its float32 run: the noise floor a bfloat16 implementation sits on
    noise_floor = {}
    out_bf16 = None
    if not options.skip_bf16:
        t0 = time.time()
        del block
        block16, _ = build_block(engine, checkpoint, cfg, index, torch.bfloat16)
        records16 = run_block(engine, block16, x, {"temb": layout["temb"], "segments": shared["segments"], "rope": layout["rope"]}, torch.bfloat16)
        del block16
        for stage in NOISE_FLOOR_STAGES:
            noise_floor[stage] = distance(records16[stage], records[stage])
        out_bf16 = records16["out"]
        print(f"[golden {index}] bfloat16 run {time.time() - t0:.1f}s; engine bf16 vs f32 at the output: "
              f"rel_l2 {noise_floor['out']['rel_l2']:.3e}, max |diff| {noise_floor['out']['max_abs']:.3e}")

    tensors = dict(layout["file_tensors"])
    tensors["x"] = x
    tensors.update(records)
    tensors.update(derived)
    if out_bf16 is not None:
        tensors["out_bf16"] = out_bf16
    missing = [stage for stage, _ in STAGES if stage not in tensors]
    if missing:
        raise SystemExit(f"the run did not produce: {missing}")
    from safetensors.torch import save_file

    out_path.parent.mkdir(parents=True, exist_ok=True)
    # One metadata entry holding canonical JSON: safetensors writes a multi-entry metadata map in a different order in every
    # process, which would make the file's hash differ between runs of identical tensors.
    metadata = {"zethus": json.dumps({
        "schema": SCHEMA, "block": index, "tokens": tokens, "text": options.text, "audio_latents": options.audio,
        "seed": options.seed, "grid": list(options.grid), "sigma_video": options.sigma_video,
        "sigma_audio": options.sigma_audio, "fps": options.fps}, sort_keys=True)}
    save_file({key: value.contiguous() for key, value in tensors.items()}, str(out_path), metadata=metadata)
    listed = (*LAYOUT_TENSORS, *INPUTS, *(stage for stage, _ in STAGES), *(["out_bf16"] if out_bf16 is not None else []))
    entry = {
        "block": index,
        "golden_file": {"name": out_path.name, "bytes": out_path.stat().st_size, "sha256": sha256_of(out_path)},
        "kinds": {stage: kind for stage, kind in STAGES},
        "quantised_linears": quantised,
        "tensors": {key: stats(tensors[key]) for key in listed},
        "derived_vs_engine_attention_output": check,
        "engine_bf16_vs_f32": noise_floor,
    }
    print(f"[golden {index}] wrote {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")
    return name, entry


def describe_layout(shared: dict, engine: Engine) -> dict:
    layout = shared["layout"]
    video = layout.video_indices
    cond = layout.num_condition_video_rows
    return {
        "sequence_length": layout.sequence_length,
        "text_rows": int(layout.text_indices.numel()),
        "condition_video_rows": int(cond),
        "audio_rows": int(layout.audio_indices.numel()),
        "target_video_rows": int(video.numel() - cond),
        "rows_per_frame": shared["rows_per_frame"],
        "order": "text | condition video (keyframes: first, last) | audio | target video",
        "keyframes": shared["keyframes"],
        "text_token_tags": [int(t) for t in shared["text_tags"]],
        "tag_values": {"video": engine.packing.MINIMAX_H3_VIDEO_TAG, "text": engine.packing.MINIMAX_H3_TEXT_TAG,
                       "audio": engine.packing.MINIMAX_H3_AUDIO_TAG},
        "unique_timesteps": [float(t) for t in shared["timestep"]],
        "segments": [list(s) for s in shared["segments"]],
        "segments_doc": "(start, stop, adaln_row): rows [start, stop) take modulation row adaln_row = timestep_index * 3 + tag",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--blocks", type=int, nargs="+", default=[0, 24, 49], help="transformer block indices (default 0 24 49)")
    parser.add_argument("--grid", type=int, nargs=3, default=(4, 6, 8), metavar=("F", "H", "W"),
                        help="target latent grid before patching, frames x height x width (default 4 6 8)")
    parser.add_argument("--text", type=int, default=20, help="text tokens (default 20)")
    parser.add_argument("--audio", type=int, default=6, help="target audio latents, two rows each (default 6)")
    parser.add_argument("--fps", type=float, default=24.0)
    parser.add_argument("--seed", type=int, default=20261029)
    parser.add_argument("--sigma-video", type=float, default=0.8, help="video noise level (default 0.8)")
    parser.add_argument("--sigma-audio", type=float, default=0.7, help="audio noise level (default 0.7)")
    parser.add_argument("--ckpts", default=None, help="checkpoint root (default ZETHUS_CKPTS_DIR or <repo>/ckpts)")
    parser.add_argument("--out-dir", default=str(REPO / "Temp" / "golden"), help="where the golden files are written")
    parser.add_argument("--summary", default=str(REPO / "native" / "tests" / "data" / "h3_block_golden.json"))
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
    cfg = model_config(engine, checkpoint)
    engine.patch_size = cfg["patch_size"]
    print(f"[golden] checkpoint {checkpoint_path.name}; blocks {options.blocks}; hidden {cfg['hidden']}, "
          f"{cfg['heads']} heads x {cfg['head_dim']}, ffn {cfg['ffn']}, {cfg['layers']} blocks; threads {torch.get_num_threads()}")

    # ------------------------------------------------------------------------------- layout and inputs
    shared = build_layout(engine, options)
    built = layout_tensors(engine, checkpoint, cfg, shared)
    tokens = shared["layout"].sequence_length
    shared["tensors"] = {"temb": built["temb"], "rope": built["rope"], "rope_f32": built["rope"][torch.float32],
                         "file_tensors": built["tensors"]}
    shared["x"] = seeded_normal(torch, (tokens, cfg["hidden"]), options.seed)
    description = describe_layout(shared, engine)
    print(f"[golden] layout: {tokens} rows = {description['text_rows']} text + {description['condition_video_rows']} keyframe video + "
          f"{description['audio_rows']} audio + {description['target_video_rows']} target video; "
          f"{len(shared['timestep'])} timesteps {description['unique_timesteps']}; {len(shared['segments'])} segments")
    print(f"[golden] rope.inv_freq in the file vs the engine's formula: {shared['inv_freq_vs_formula']}; "
          f"time sinusoid check {built['sinusoid_check']}")

    goldens = {}
    for index in options.blocks:
        name, entry = golden_for_block(engine, checkpoint, cfg, shared, index, options)
        goldens[name] = entry

    # ------------------------------------------------------------------------------------- the summary file
    reference = {
        "what": ("The engine's own MiniMax H3 DiT block run on the CPU with the real checkpoint weights of one block over a "
                 "real packed first/last-frame layout and a seeded input; stage tensors recorded for native comparison. "
                 "The golden files are regenerated by native/tools/h3_block_golden.py and are not committed."),
        "parameters": {
            "grid_frames_height_width": list(options.grid), "patch_size": list(cfg["patch_size"]),
            "text_tokens": options.text, "audio_latents": options.audio, "fps": options.fps, "seed": options.seed,
            "sigma_video": options.sigma_video, "sigma_audio": options.sigma_audio,
            "tokens": tokens, "hidden": cfg["hidden"], "heads": cfg["heads"], "head_dim": cfg["head_dim"],
            "ffn_dim": cfg["ffn"], "time_dim": cfg["time_dim"], "time_hidden": cfg["time_hidden"],
            "time_freq": cfg["time_freq"], "rope_pairs": cfg["rope_len"] * 3, "rope_theta": cfg["rope_theta"],
            "norm_eps": cfg["norm_eps"], "qk_norm_eps": cfg["qk_norm_eps"],
            "qkv_layout": "grouped: rows [q | k | v], each heads x head_dim, heads major (qkv_interleaved is False)",
            "rope": ("split half: per head, channels [0, pairs) against [pairs, 2 * pairs) are rotated by the table's "
                     "(cos, sin) of the token; pairs = 48 = 3 axes x len(inv_freq); the other 32 channels are untouched; "
                     "applied after the per-head RMS norm of q and k"),
            "adaln": ("silu(temb) -> linear (hidden * 6 * 3 outputs) -> view(-1, 6 * hidden) -> six chunks "
                      "(shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp); chunk row = timestep index * 3 + tag"),
            "block": ("n1 = rms(x) * w1 * (1 + scale_msa[row]) + shift_msa[row]; x1 = x + gate_msa[row] * attn(n1); "
                      "n2 likewise from x1; out = x1 + gate_mlp[row] * fc2(swiglu(fc1(n2))), swiglu rows gate | value"),
            "attention": "softmax(q k^T / sqrt(head_dim)) v over the whole packed sequence, no mask, float32 softmax",
        },
        "layout": description,
        "checkpoint": manifest_record(),
        "engine_sources_sha256": engine_digests(),
        "torch": torch.__version__,
        "rope_inv_freq_vs_engine_formula": shared["inv_freq_vs_formula"],
        "time_sinusoid_check": built["sinusoid_check"],
    }
    summary_path = Path(options.summary)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    merged = {}
    if summary_path.is_file():
        try:
            previous = json.loads(summary_path.read_text(encoding="utf-8"))
            if (previous.get("schema") == SCHEMA and previous.get("reference", {}).get("engine_sources_sha256")
                    == reference["engine_sources_sha256"] and previous["reference"]["parameters"] == reference["parameters"]
                    and previous["reference"]["layout"] == reference["layout"]):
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

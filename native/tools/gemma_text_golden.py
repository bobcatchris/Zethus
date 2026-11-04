#!/usr/bin/env python3
"""Golden tensors for the Gemma 4 text encoder of LTX 2.5, from the engine's own model: the hidden states the text head starts from.

What the encoder is (read from backend/engine/models/ltx2/ltx_core/text_encoders/gemma: gemma4_unified.py, encoders/base_encoder.py, tokenizer.py)
  * A 48-layer decoder-only language model (hidden 3840, 16 query heads) run over the prompt's tokens with output_hidden_states: the embedding
    output (scaled by sqrt(3840) rounded to the activation type), the output of layers 1..47, and the final-norm output of layer 48 are the 49
    states per token that the text head (ltx25_text.hpp) projects. Every layer is pre- and post-normalised (four RMS norms, weight applied
    directly), has grouped-query attention with per-head q/k norms (a weightless norm on the values), RoPE, softmax scale 1.0, a GeGLU
    feed-forward (gelu_tanh) and a per-layer scalar. Every sixth layer is a full-attention layer: head width 512, one key/value head, no value
    projection (the keys' projection is the values' too), a "proportional" RoPE that rotates a quarter of the width; the others are sliding-window
    layers: head width 256, 8 key/value heads, theta 10000.
  * The prompt is tokenised by LTXVGemmaTokenizer: padded on the left to a fixed window (1024) with an attention mask. The core stages only the
    real rows (engine_bridge.stack_text_states), so this tool runs the REAL tokens alone, at the positions they have in the padded window
    (window - n ... window - 1): the oracle's own forward over a padded sequence gives the same rows (the padded keys are masked, RoPE only
    sees position differences), and a padded query row, which attends to nothing, is not a row anyone reads. --check-padded runs the padded form
    too and records how far apart the two are.

What is the engine's and what is this tool's
  * The model is the engine's Gemma4UnifiedTextModel (its layers, norms, rotary embedding, attention masks and the attention itself, through
    shared.attention_kit.qkv_attention with PyTorch's scaled-dot-product attention). The int8 ConvRot layers are the engine's ConvRot linear with
    the dequantised weight (ltx_block_golden.make_convrot_linear_class): rotate the input by the group Hadamard in the activation type, then a
    linear on the weight formed as float32(int8) * float32(scale) and rounded to the activation type.
  * --tiny builds a SMALL model (hidden 64, 4 heads, head widths 16 and 32, sliding window 8, six layers: five sliding ones and one full one) with
    seeded int8 weights written under the checkpoint's own tensor names and metadata, so that the native test needs no checkpoint; the golden is
    the engine's run of that model in bfloat16 and in float32 (the float32 run is the logic reference: the native module run in float32 must
    reproduce it; the bfloat16 run is what the engine's production run looks like, and the distance between the two is the noise floor).
  * --real runs the checkpoint's own weights (the manifest's text_encoder component) layer by layer on the CPU (one layer's weights at a time) for
    prompts the tool tokenises with the engine's tokenizer; the golden goes to Temp/golden (not committed) and a summary to
    native/tests/data/gemma_text_golden.json.
  * The recorded tensors are forward hooks on the engine's own modules; nothing is recomputed here.
  * No GPU is touched: the HIP and CUDA runtimes are told they have no devices before torch is imported.

Run it with the reference engine's interpreter (it needs torch and the engine's own imports), for example:

    <reference python> native/tools/gemma_text_golden.py --tiny
    <reference python> native/tools/gemma_text_golden.py --real
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
import time
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ltx_block_golden as blk  # noqa: E402  (the CPU-only environment, the engine bring-up, the ConvRot linear, statistics)

SCHEMA = "zethus.native.gemma_text_golden/1"
REPO = blk.REPO
ENGINE = blk.ENGINE
DATA = REPO / "native" / "tests" / "data"
GEMMA = "models.ltx2.ltx_core.text_encoders.gemma"
WINDOW = 1024  # the engine's padded prompt length (LTXVGemmaTokenizer(tokenizer_path, 1024) in build_gemma_text_encoder)

REFERENCE_SOURCES = (
    "models/ltx2/ltx_core/text_encoders/gemma/gemma4_unified.py",
    "models/ltx2/ltx_core/text_encoders/gemma/encoders/base_encoder.py",
    "models/ltx2/ltx_core/text_encoders/gemma/tokenizer.py",
    "shared/attention_kit.py",
    "shared/qtypes/int8_convrot.py",
)

# --------------------------------------------------------------------------------------------------------------- the small model
TINY = dict(vocab_size=96, hidden_size=64, intermediate_size=128, num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=2,
            head_dim=16, global_head_dim=32, num_global_key_value_heads=1, attention_k_eq_v=True, sliding_window=8, rms_norm_eps=1e-6,
            hidden_activation="gelu_pytorch_tanh")
TINY_WINDOW = 32      # the small model's padded length (positions of the real rows run window - n .. window - 1)
TINY_TOKENS = 11      # real tokens of the golden prompt: more than the sliding window (8), so that the window cuts keys
TINY_SEED = 20261104
TINY_FILES = ("gemma4_tiny_weights.safetensors", "gemma4_tiny_golden.safetensors", "gemma4_tiny_golden.json")

DTYPE_NAMES = {"float32": "F32", "bfloat16": "BF16", "int8": "I8", "uint8": "U8", "int32": "I32"}


def seeded(torch, shape, seed, std=1.0):
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float32) * std


def convrot_blob(group: int) -> bytes:
    """The record a ConvRot layer carries beside its weight (comfy_quant), as the converters write it."""
    return json.dumps({"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": group}).encode("utf-8")


def layer_shapes(cfg, index: int) -> dict:
    """(out, in) of every linear of layer `index`, and which of them it has."""
    sliding = cfg.layer_types[index] == "sliding_attention"
    head_dim = cfg.head_dim if sliding else cfg.global_head_dim
    kv_heads = cfg.num_key_value_heads if sliding else cfg.num_global_key_value_heads
    hidden, inter, heads = cfg.hidden_size, cfg.intermediate_size, cfg.num_attention_heads
    shapes = {"self_attn.q_proj": (heads * head_dim, hidden), "self_attn.k_proj": (kv_heads * head_dim, hidden)}
    if sliding or not cfg.attention_k_eq_v:
        shapes["self_attn.v_proj"] = (kv_heads * head_dim, hidden)
    shapes["self_attn.o_proj"] = (hidden, heads * head_dim)
    shapes.update({"mlp.gate_proj": (inter, hidden), "mlp.up_proj": (inter, hidden), "mlp.down_proj": (hidden, inter)})
    return shapes


def tiny_tensors(torch, g, cfg) -> dict:
    """The small model's checkpoint tensors, under the real checkpoint's names: int8 rows with a float32 scale per row and a ConvRot record per
    linear, bfloat16 norms, embedding and layer scalars."""
    counter = [TINY_SEED]

    def draw(shape, std):
        counter[0] += 1
        return seeded(torch, shape, counter[0], std)

    tensors = {"model.embed_tokens.weight": draw((cfg.vocab_size, cfg.hidden_size), 0.12).to(torch.bfloat16),
               "model.norm.weight": (1.0 + draw((cfg.hidden_size,), 0.1)).to(torch.bfloat16)}
    for index in range(cfg.num_hidden_layers):
        prefix = f"model.layers.{index}."
        sliding = cfg.layer_types[index] == "sliding_attention"
        head_dim = cfg.head_dim if sliding else cfg.global_head_dim
        for stem, (out, inp) in layer_shapes(cfg, index).items():
            group = g_group(inp)
            rows = torch.clamp(torch.round(draw((out, inp), 36.0)), -127, 127).to(torch.int8)
            scale = (draw((out, 1), 0.1).abs() + 0.9) * (1.0 / (36.0 * math.sqrt(inp)))  # a unit-gain layer (row norm ~ 1 / sqrt(in)), no two rows alike
            tensors[prefix + stem + ".weight"] = rows
            tensors[prefix + stem + ".weight_scale"] = scale.to(torch.float32)
            tensors[prefix + stem + ".comfy_quant"] = torch.tensor(list(convrot_blob(group)), dtype=torch.uint8)
        for norm in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"):
            tensors[prefix + norm + ".weight"] = (1.0 + draw((cfg.hidden_size,), 0.1)).to(torch.bfloat16)
        tensors[prefix + "self_attn.q_norm.weight"] = (1.0 + draw((head_dim,), 0.1)).to(torch.bfloat16)
        tensors[prefix + "self_attn.k_norm.weight"] = (1.0 + draw((head_dim,), 0.1)).to(torch.bfloat16)
        tensors[prefix + "layer_scalar"] = (0.6 + 0.8 * draw((1,), 1.0).abs().clamp(max=1.0)).to(torch.bfloat16)
    return tensors


def g_group(in_features: int) -> int:
    """The engine's ConvRot group of a weight (shared.qtypes.int8_convrot.convrot_group_size)."""
    return next((size for size in (256, 64, 16) if in_features % size == 0), 0)


# --------------------------------------------------------------------------------------------------------------- the oracle
def gemma_module():
    import importlib
    return importlib.import_module(GEMMA + ".gemma4_unified")


def config_from_dict(g, text_config: dict):
    keys = ("vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim",
            "global_head_dim", "num_global_key_value_heads", "attention_k_eq_v", "sliding_window", "rms_norm_eps", "hidden_activation",
            "layer_types", "rope_parameters", "attention_bias", "use_bidirectional_attention", "pad_token_id")
    return g.Gemma4UnifiedTextConfig(**{key: text_config[key] for key in keys if key in text_config})


def metadata_for(cfg) -> dict:
    """The metadata a Gemma checkpoint of this family carries: the HF config of the text model, the quantisation format."""
    text = {key: getattr(cfg, key) for key in (
        "attention_bias", "attention_k_eq_v", "global_head_dim", "head_dim", "hidden_activation", "hidden_size", "intermediate_size", "layer_types",
        "num_attention_heads", "num_global_key_value_heads", "num_hidden_layers", "num_key_value_heads", "pad_token_id", "rms_norm_eps",
        "rope_parameters", "sliding_window", "use_bidirectional_attention", "vocab_size")}
    text["model_type"] = "gemma4_unified_text"
    return {"gemma_config": json.dumps({"model_type": "gemma4_unified", "text_config": text}), "format": "pt",
            "quantization_format": "int8_convrot", "convrot_format": "comfy_quant_v1"}


class Stages:
    """Forward hooks on the engine's own modules: the stages of every layer, as float32 [tokens, width]."""

    def __init__(self, torch, model) -> None:
        self.torch = torch
        self.records: dict = {}
        for index, layer in enumerate(model.layers):
            for name, module in (("attn", layer.self_attn), ("attn_n", layer.post_attention_layernorm), ("mlp", layer.mlp),
                                 ("mlp_n", layer.post_feedforward_layernorm), ("q_proj", layer.self_attn.q_proj),
                                 ("k_proj", layer.self_attn.k_proj)):
                module.register_forward_hook(self._record(f"L{index}.{name}"))
            layer.register_forward_hook(self._record(f"L{index}.out"))

    def _record(self, key):
        def hook(_module, _inputs, output):
            tensor = output[0] if isinstance(output, tuple) else output
            self.records[key] = tensor.detach().reshape(-1, tensor.shape[-1]).to(self.torch.float32).clone()
        return hook


def build_model(engine, g, cfg, tensors: dict, dtype):
    """The engine's text model with the checkpoint tensors: the int8 ConvRot layers as the engine's ConvRot linear (dequantised weight in `dtype`)."""
    torch = engine.torch
    convrot_linear = blk.make_convrot_linear_class(engine)
    with torch.device("meta"):
        model = g.Gemma4UnifiedTextModel(cfg)
    for path, module in list(model.named_modules()):
        if not isinstance(module, torch.nn.Linear):
            continue
        base = "model." + path
        weight, scale = tensors[base + ".weight"], tensors[base + ".weight_scale"]
        group = blk.decode_quant_config(tensors[base + ".comfy_quant"])["convrot_groupsize"]
        parent_path, _, name = path.rpartition(".")
        setattr(model.get_submodule(parent_path) if parent_path else model, name, convrot_linear(weight, scale, None, group, dtype))
    for name, parameter in list(model.named_parameters()):
        if parameter.is_meta:
            parent_path, _, leaf = name.rpartition(".")
            parent = model.get_submodule(parent_path) if parent_path else model
            setattr(parent, leaf, torch.nn.Parameter(tensors["model." + name].to(dtype), requires_grad=False))
    for name, buffer in list(model.named_buffers()):
        if name.endswith("layer_scalar"):
            parent_path, _, leaf = name.rpartition(".")
            parent = model.get_submodule(parent_path) if parent_path else model
            parent.register_buffer(leaf, tensors["model." + name].to(dtype))
    # the buffers made on the meta device that are not checkpoint tensors (the rotary embedding's frequencies, the embedding's scale) are made again
    fresh = g.Gemma4UnifiedTextRotaryEmbedding(cfg)
    model.rotary_emb = fresh
    model.embed_tokens.register_buffer("embed_scale", torch.tensor(math.sqrt(cfg.hidden_size)), persistent=False)
    left = [name for name, p in model.named_parameters() if p.is_meta] + [name for name, b in model.named_buffers() if b.is_meta]
    if left:
        raise SystemExit(f"left without values: {left}")
    return model.eval()


def run_model(engine, model, ids, positions, attention_mask=None):
    torch = engine.torch
    stages = Stages(torch, model)
    with torch.no_grad():
        out = model(input_ids=ids, attention_mask=attention_mask, position_ids=positions, output_hidden_states=True, use_cache=False)
    states = torch.stack([state[0].to(torch.float32) for state in out.hidden_states], dim=-1)  # [tokens, hidden, layers + 1]
    return states, stages.records


def cast_tensors(torch, tensors: dict) -> dict:
    return {key: value.detach().clone().contiguous() for key, value in tensors.items()}


def write_safetensors(path: Path, tensors: dict, metadata: dict | None = None) -> None:
    """A safetensors file written by its format (8-byte length, JSON table, raw data), tensors in their own types, in the given order."""
    header, chunks, offset = {}, [], 0
    if metadata:
        header["__metadata__"] = {key: str(value) for key, value in metadata.items()}
    for key, tensor in tensors.items():
        raw = tensor.contiguous().view(sys.modules["torch"].uint8).numpy().tobytes() if tensor.numel() else b""
        header[key] = {"dtype": DTYPE_NAMES[str(tensor.dtype).replace("torch.", "")], "shape": list(tensor.shape),
                       "data_offsets": [offset, offset + len(raw)]}
        chunks.append(raw)
        offset += len(raw)
    blob = json.dumps(header, separators=(",", ":")).encode("utf-8")
    blob += b" " * ((8 - len(blob) % 8) % 8)
    with open(path, "wb") as handle:
        handle.write(struct.pack("<Q", len(blob)))
        handle.write(blob)
        for raw in chunks:
            handle.write(raw)


def digests() -> dict:
    return {rel: blk.sha256_of(ENGINE / rel) for rel in REFERENCE_SOURCES}


# --------------------------------------------------------------------------------------------------------------- --tiny
def tiny(options) -> int:
    blk.prepare_cpu_environment()
    engine = blk.Engine()
    torch = engine.torch
    if options.threads > 0:
        torch.set_num_threads(options.threads)
    g = gemma_module()
    cfg = g.Gemma4UnifiedTextConfig(**TINY)
    tensors = tiny_tensors(torch, g, cfg)
    n = TINY_TOKENS
    ids = (3 + torch.randperm(cfg.vocab_size - 3, generator=torch.Generator().manual_seed(TINY_SEED + 99))[:n]).to(torch.long).unsqueeze(0)
    positions = torch.arange(TINY_WINDOW - n, TINY_WINDOW).unsqueeze(0)
    print(f"[golden] tiny Gemma: {cfg.num_hidden_layers} layers {cfg.layer_types}, {n} real tokens at positions {TINY_WINDOW - n}..{TINY_WINDOW - 1}")

    golden: dict = {"input_ids": ids[0].to(torch.int32), "positions": positions[0].to(torch.int32)}
    floors = {}
    runs = {}
    for label, dtype in (("f32", torch.float32), ("bf16", torch.bfloat16)):
        model = build_model(engine, g, cfg, tensors, dtype)
        states, records = run_model(engine, model, ids, positions)
        runs[label] = (states, records)
        golden[f"{label}.states"] = states.contiguous()
        for key, value in records.items():
            golden[f"{label}.{key}"] = value.contiguous()
        print(f"[golden] {label}: states {tuple(states.shape)}, |x| max {float(states.abs().max()):.3f}, finite {bool(torch.isfinite(states).all())}")
    for layer in range(cfg.num_hidden_layers + 1):
        floors[f"state{layer}"] = blk.distance(runs["bf16"][0][..., layer], runs["f32"][0][..., layer])
    floors["states"] = blk.distance(runs["bf16"][0], runs["f32"][0])
    for key in runs["f32"][1]:
        floors[key] = blk.distance(runs["bf16"][1][key], runs["f32"][1][key])

    padded = None
    if options.check_padded:
        padded = {label: check_padded(engine, g, cfg, tensors, ids, runs[label][0], dtype)
                  for label, dtype in (("f32", torch.float32), ("bf16", torch.bfloat16))}

    metadata = metadata_for(cfg)
    write_safetensors(DATA / TINY_FILES[0], tensors, metadata)
    write_safetensors(DATA / TINY_FILES[1], golden)
    summary = {
        "schema": SCHEMA, "kind": "tiny", "config": json.loads(metadata["gemma_config"])["text_config"], "window": TINY_WINDOW, "tokens": n,
        "seed": TINY_SEED, "ids": [int(v) for v in ids[0]], "weights_file": TINY_FILES[0], "golden_file": TINY_FILES[1],
        "weights_sha256": blk.sha256_of(DATA / TINY_FILES[0]), "golden_sha256": blk.sha256_of(DATA / TINY_FILES[1]),
        "state_stats": {f"state{layer}": blk.stats(runs["f32"][0][..., layer]) for layer in range(cfg.num_hidden_layers + 1)},
        "noise_floor_bf16_vs_f32": floors, "padded_check": padded, "reference_sources": digests(),
        "torch": engine.torch.__version__,
    }
    (DATA / TINY_FILES[2]).write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[golden] wrote {', '.join(TINY_FILES)} in {DATA}")
    print(f"[golden] noise floor (bf16 run vs f32 run), whole stack: rel L2 {floors['states']['rel_l2']:.3e}")
    return 0


def check_padded(engine, g, cfg, tensors: dict, ids, compact_states, dtype):
    """The oracle's own forward over the padded sequence (left padded to the window, with the attention mask) against the run of the real tokens alone."""
    torch = engine.torch
    n = ids.shape[1]
    padded_ids = torch.full((1, TINY_WINDOW), cfg.pad_token_id, dtype=torch.long)
    padded_ids[0, TINY_WINDOW - n:] = ids[0]
    mask = torch.zeros(1, TINY_WINDOW, dtype=torch.long)
    mask[0, TINY_WINDOW - n:] = 1
    model = build_model(engine, g, cfg, tensors, dtype)
    with torch.no_grad():
        out = model(input_ids=padded_ids, attention_mask=mask, output_hidden_states=True, use_cache=False)
    states = torch.stack([state[0, TINY_WINDOW - n:].to(torch.float32) for state in out.hidden_states], dim=-1)
    finite = bool(torch.isfinite(states).all())
    record = {"finite": finite}
    if finite:
        record["vs_compact"] = blk.distance(states, compact_states)
    print(f"[golden] padded run ({str(dtype).replace('torch.', '')}): finite {finite}" + (f", rel L2 against the compact run {record['vs_compact']['rel_l2']:.3e}" if finite else ""))
    return record


# --------------------------------------------------------------------------------------------------------------- --real
def real(options) -> int:
    blk.prepare_cpu_environment()
    engine = blk.Engine()
    torch = engine.torch
    if options.threads > 0:
        torch.set_num_threads(options.threads)
    g = gemma_module()
    manifest = json.loads((REPO / "native" / "manifests" / "ltx2_5_distilled.json").read_text(encoding="utf-8"))
    component = next(c for c in manifest["components"] if c["id"] == "text_encoder")
    root = Path(options.ckpts or os.environ.get("ZETHUS_CKPTS_DIR") or (REPO / "ckpts"))
    path = next((c for c in (root / component["path"], root / Path(component["path"]).name) if c.is_file()), None)
    if path is None:
        raise SystemExit(f"the text encoder ({component['path']}) is not under {root} (set ZETHUS_CKPTS_DIR or --ckpts)")
    checkpoint = blk.Checkpoint(path, torch)
    text_config = json.loads(checkpoint.metadata["gemma_config"])["text_config"]
    cfg = config_from_dict(g, text_config)
    import importlib
    tokenizer_module = importlib.import_module(GEMMA + ".tokenizer")
    tokenizer = tokenizer_module.LTXVGemmaTokenizer(str(path.parent), WINDOW, fix_mistral_regex=True)
    prompts = options.prompt or ["A red apple on a wooden table, soft morning light."]
    golden: dict = {}
    summary_prompts = []
    for number, prompt in enumerate(prompts):
        pairs = tokenizer.tokenize_with_weights(prompt)["gemma"]
        all_ids = [int(token) for token, _ in pairs]
        mask = [int(weight) for _, weight in pairs]
        n = sum(mask)
        ids = torch.tensor([all_ids[WINDOW - n:]], dtype=torch.long)
        assert all(mask[WINDOW - n:]) and not any(mask[:WINDOW - n]), "a prompt whose mask is not one contiguous suffix"
        positions = torch.arange(WINDOW - n, WINDOW).unsqueeze(0)
        started = time.time()
        states, records = run_real(engine, g, cfg, checkpoint, ids, positions, options)
        print(f"[golden] prompt {number}: {n} real tokens, {time.time() - started:.1f} s, finite {bool(torch.isfinite(states).all())}")
        golden[f"p{number}.input_ids"] = ids[0].to(torch.int32)
        golden[f"p{number}.padded_ids"] = torch.tensor(all_ids, dtype=torch.int32)
        golden[f"p{number}.states"] = states.contiguous()
        for key, value in records.items():
            golden[f"p{number}.{key}"] = value.contiguous()
        summary_prompts.append({"prompt": prompt, "tokens": n, "ids": all_ids[WINDOW - n:], "states": blk.stats(states)})
    out_dir = Path(options.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    golden_path = out_dir / f"gemma4_text_w{WINDOW}_p{len(prompts)}.safetensors"
    write_safetensors(golden_path, golden)
    summary = {"schema": SCHEMA, "kind": "real", "checkpoint": path.name, "checkpoint_size": path.stat().st_size, "window": WINDOW,
               "prompts": summary_prompts, "golden_file": golden_path.name, "golden_sha256": blk.sha256_of(golden_path),
               "reference_sources": digests(), "torch": torch.__version__, "layers_recorded": list(options.record_layers)}
    Path(options.summary).write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[golden] wrote {golden_path} and {options.summary}")
    return 0


def read_rows(checkpoint, key: str, rows):
    """Rows of a [vocab, width] table of the file, by seeks (the embedding table is 2 GB and a prompt reads a few dozen rows of it)."""
    torch = sys.modules["torch"]
    entry = checkpoint._table[key]
    vocab, width = entry["shape"]
    size = torch.tensor([], dtype=getattr(torch, checkpoint.DTYPES[entry["dtype"]])).element_size()
    out = []
    with open(checkpoint.path, "rb") as handle:
        for row in rows:
            handle.seek(checkpoint._base + entry["data_offsets"][0] + int(row) * width * size)
            out.append(torch.frombuffer(bytearray(handle.read(width * size)), dtype=getattr(torch, checkpoint.DTYPES[entry["dtype"]])).clone())
    return torch.stack(out)


def run_real(engine, g, cfg, checkpoint, ids, positions, options):
    """The model's own forward, one layer at a time: the embedding and rotary embedding as the model makes them, each layer built with its real weights
    (the engine's decoder layer with ConvRot linears), run, recorded and dropped."""
    torch = engine.torch
    dtype = torch.bfloat16
    convrot_linear = blk.make_convrot_linear_class(engine)
    n = ids.shape[1]
    embed = read_rows(checkpoint, "model.embed_tokens.weight", ids[0].tolist()).to(dtype).unsqueeze(0)
    hidden = embed * torch.tensor(math.sqrt(cfg.hidden_size)).to(dtype)  # Gemma4UnifiedTextScaledWordEmbedding: the scale rounded to the weight type
    rotary = g.Gemma4UnifiedTextRotaryEmbedding(cfg)
    owner = SimpleNamespace(config=cfg)
    masks = g.Gemma4UnifiedTextModel._attention_masks(owner, torch.ones((1, n), dtype=torch.long), n)
    embeddings = {layer_type: rotary(hidden, positions, layer_type) for layer_type in set(cfg.layer_types)}
    states = [hidden[0].to(torch.float32)]
    records: dict = {}
    for index in range(cfg.num_hidden_layers):
        started = time.time()
        with torch.device("meta"):
            layer = g.Gemma4UnifiedTextDecoderLayer(cfg, index)
        prefix = f"model.layers.{index}."
        for path, module in list(layer.named_modules()):
            if not isinstance(module, torch.nn.Linear):
                continue
            weight, scale = checkpoint.get(prefix + path + ".weight"), checkpoint.get(prefix + path + ".weight_scale")
            group = blk.decode_quant_config(checkpoint.get(prefix + path + ".comfy_quant"))["convrot_groupsize"]
            parent_path, _, name = path.rpartition(".")
            setattr(layer.get_submodule(parent_path), name, convrot_linear(weight, scale, None, group, dtype))
        for name, parameter in list(layer.named_parameters()):
            if parameter.is_meta:
                parent_path, _, leaf = name.rpartition(".")
                parent = layer.get_submodule(parent_path) if parent_path else layer
                setattr(parent, leaf, torch.nn.Parameter(checkpoint.get(prefix + name).to(dtype), requires_grad=False))
        layer.register_buffer("layer_scalar", checkpoint.get(prefix + "layer_scalar").to(dtype))
        layer.eval()
        keep = index in options.record_layers
        hooks = []
        if keep:
            for name, module in (("attn", layer.self_attn), ("attn_n", layer.post_attention_layernorm), ("mlp", layer.mlp),
                                 ("mlp_n", layer.post_feedforward_layernorm), ("q_proj", layer.self_attn.q_proj), ("k_proj", layer.self_attn.k_proj)):
                def hook(_m, _i, output, key=f"L{index}.{name}"):
                    records[key] = output.detach().reshape(-1, output.shape[-1]).to(torch.float32).clone()
                hooks.append(module.register_forward_hook(hook))
        with torch.no_grad():
            hidden = layer(hidden, embeddings[cfg.layer_types[index]], masks[cfg.layer_types[index]])
        for handle in hooks:
            handle.remove()
        if keep:
            records[f"L{index}.out"] = hidden[0].detach().to(torch.float32).clone()
        if index + 1 < cfg.num_hidden_layers:
            states.append(hidden[0].to(torch.float32))
        del layer
        print(f"[golden]   layer {index} ({cfg.layer_types[index]}) {time.time() - started:.1f} s")
    norm = g.Gemma4UnifiedRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
    norm.weight = torch.nn.Parameter(checkpoint.get("model.norm.weight").to(dtype), requires_grad=False)
    with torch.no_grad():
        states.append(norm(hidden)[0].to(torch.float32))
    return torch.stack(states, dim=-1), records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--tiny", action="store_true", help="the small model: weights and golden into native/tests/data (committed)")
    mode.add_argument("--real", action="store_true", help="the checkpoint's own weights, layer by layer on the CPU: golden into Temp/golden")
    parser.add_argument("--ckpts", default=None, help="checkpoint root (default ZETHUS_CKPTS_DIR or <repo>/ckpts)")
    parser.add_argument("--out-dir", default=str(REPO / "Temp" / "golden"))
    parser.add_argument("--summary", default=str(DATA / "gemma_text_golden.json"))
    parser.add_argument("--prompt", action="append", help="a prompt for --real (repeatable)")
    parser.add_argument("--record-layers", type=int, nargs="*", default=[0, 5, 47], help="layers whose stages --real records (default 0 5 47)")
    parser.add_argument("--threads", type=int, default=0, help="CPU threads (0: the interpreter's default)")
    parser.add_argument("--check-padded", action="store_true", help="--tiny: also run the oracle over the padded sequence and record the distance")
    options = parser.parse_args()
    return tiny(options) if options.tiny else real(options)


if __name__ == "__main__":
    sys.exit(main())

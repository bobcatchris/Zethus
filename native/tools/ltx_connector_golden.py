#!/usr/bin/env python3
"""Golden tensors for the LTX 2.5 text conditioning head: the feature projection and the two embeddings connectors, as the engine runs them.

What the head is (read from backend/engine/models/ltx2/ltx_core/text_encoders/gemma: feature_extractor.py, embeddings_connector.py,
encoders/base_encoder.py)
  * The text encoder (a 12B Gemma, outside this tool) hands over its 49 hidden states per token (the embedding output and 48 layers),
    each 3840 wide, for a left-padded prompt of a fixed length.
  * Feature projection (the 22B "dual" form): the states are stacked to [tokens, 3840, 49], every (token, layer) row is scaled by
    rsqrt(mean(x^2) + 1e-6) over its 3840 values, the result is flattened to 188160 values per token with the layer index running
    fastest, padded tokens are zeroed, the vector is multiplied by sqrt(out / 3840), and two Linear layers with a bias map it to the video
    stream's 4096 and the audio stream's 2048 values.
  * Each stream has an embeddings connector: the padded rows are dropped and the real ones moved to the front, the rest of the sequence is
    filled with learned registers (128 rows, tiled over the length), eight pre-norm transformer blocks follow (weightless RMS norm,
    self-attention with a split-RoPE over the position index and per-head gates, weightless RMS norm, a GELU feed-forward, both with
    residual adds), then one more weightless RMS norm. No row is masked afterwards: all positions, registers included, are context.

What is the engine's and what is this tool's
  * The projection, the connectors, their blocks, the RoPE tables and every operation are the engine's own modules and functions, built
    with the checkpoint files' own weights (the int8 ConvRot connector files the gateway loads, and the bfloat16 projection file; the
    int8 layers are the engine's ConvRot linear with the dequantised weight, as in ltx_block_golden.py). The recorded tensors are what they
    produced, taken with forward hooks; the RoPE tables are the ones the connector formed (a wrapper records its call).
  * The hidden states are SYNTHETIC: the text encoder is not part of this port yet, so the input is a seeded tensor with the structure the
    projection is sensitive to (every layer at its own magnitude, growing with depth; three channels carrying 40 times the typical value, as
    the deep layers of a language model have), rounded to bfloat16 as the encoder's output is. It is a labelled test input, not what the
    encoder produces for a prompt.
  * Every pass runs with the production RoPE setting, set_use_fp32_rope_freqs(True): the engine rotates in float32 and rounds once. The
    block and chain tools of this directory leave the module default (False, the tables and the rotation in the activation type); the
    recorded bfloat16 floors of those tools are therefore the floors of a slightly different engine (measured: within 6 percent at the
    block outputs, see the MAILBOX note of Z-091).

Outputs
  --out-dir  where the golden file goes (safetensors), by default Temp/golden/ (not committed)
  --summary  a JSON record that is committed, default native/tests/data/ltx25_connector_golden.json: hashes of the golden file and of the
             weight files' tables, tensor statistics, run parameters, digests of the engine sources, the engine's bfloat16-against-float32
             deviation per stage, and the engine's float32 projection against a float64 evaluation of the same layer (the noise of a
             188160-term sum, which the projection stage's bound is built on). A run with fewer blocks than the checkpoint has is a smoke
             run and writes no summary unless --summary names another file.

Run this tool with the reference engine's interpreter (it needs torch and the engine's own imports), for example:

    <reference python> native/tools/ltx_connector_golden.py [--tokens 256] [--valid 77]
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ltx_block_golden as blk  # noqa: E402  (the engine bring-up, checkpoint reader and ConvRot linear this tool shares)

SCHEMA = "zethus.native.ltx_connector_golden/1"
REPO = blk.REPO
ENGINE = blk.ENGINE
SUMMARY_FILE = REPO / "native" / "tests" / "data" / "ltx25_connector_golden.json"
GEMMA = "models.ltx2.ltx_core.text_encoders.gemma"
KEY_PREFIX = "model.diffusion_model."

REFERENCE_SOURCES = (
    "models/ltx2/ltx_core/text_encoders/gemma/embeddings_connector.py",
    "models/ltx2/ltx_core/text_encoders/gemma/feature_extractor.py",
    "models/ltx2/ltx_core/model/transformer/attention.py",
    "models/ltx2/ltx_core/model/transformer/rope.py",
    "models/ltx2/ltx_core/model/transformer/feed_forward.py",
    "models/ltx2/ltx_core/model/transformer/gelu_approx.py",
    "models/ltx2/ltx_core/utils.py",
    "shared/qtypes/int8_convrot.py",
)

SOURCE_DIM = 3840
LAYERS = 49  # the embedding output and 48 transformer layers
KINDS = ("video", "audio")
COMPONENTS = {"projection": "text_embedding_projection", "video": "video_connector", "audio": "audio_connector"}
HEAVY_CHANNELS = (17, 1033, 2901)
HEAVY_FACTOR = 40.0
PROJECTION_PREFIX = "text_embedding_projection."


def manifest_component(component_id: str) -> dict:
    manifest = json.loads((REPO / "native" / "manifests" / "ltx2_5_distilled.json").read_text(encoding="utf-8"))
    return next(c for c in manifest["components"] if c["id"] == component_id)


def find_component(component_id: str, explicit: str | None) -> Path:
    component = manifest_component(component_id)
    root = Path(explicit or os.environ.get("ZETHUS_CKPTS_DIR") or (REPO / "ckpts"))
    for candidate in (root / component["path"], root / Path(component["path"]).name):
        if candidate.is_file():
            return candidate
    raise SystemExit(f"the component '{component_id}' ({component['path']}) is not under {root} (set ZETHUS_CKPTS_DIR or --ckpts)")


def manifest_record(component_id: str) -> dict:
    component = manifest_component(component_id)
    keys = ("path", "file_size", "tensor_count", "tensor_table_sha256", "binding_table_sha256", "config_sha256")
    return {key: component[key] for key in keys if key in component}


def sha256_of(path: Path) -> str:
    return blk.sha256_of(path)


def engine_digests() -> dict:
    return {rel: sha256_of(ENGINE / rel) for rel in REFERENCE_SOURCES}


# ------------------------------------------------------------------------------------------------------------------ the modules
def gemma_modules():
    """The engine's connector and feature-extractor modules (importing the gemma package pulls in the text encoder's imports)."""
    return (importlib.import_module(GEMMA + ".embeddings_connector"), importlib.import_module(GEMMA + ".feature_extractor"))


def load_quantised_linear(engine, checkpoint, base: str, weight, bias, dtype, convrot_linear):
    """The engine's ConvRot linear for an int8 layer of the file (with the same checks as ltx_block_golden.build_block)."""
    torch = engine.torch
    quant = blk.decode_quant_config(checkpoint.get(base + ".comfy_quant"))
    expected = engine.convrot.convrot_group_size(weight.shape[1])
    if (quant.get("format") != "int8_tensorwise" or not quant.get("convrot")
            or int(quant.get("convrot_groupsize", 0)) != expected or weight.dtype != torch.int8):
        raise SystemExit(f"{base}: a quantisation record this tool does not know: {quant}, weight {weight.dtype}")
    scale = checkpoint.get(base + ".weight_scale")
    if scale.shape != (weight.shape[0], 1) or scale.dtype != torch.float32:
        raise SystemExit(f"{base}.weight_scale is {tuple(scale.shape)} {scale.dtype}, expected ({weight.shape[0]}, 1) float32")
    return convrot_linear(weight, scale, bias, expected, dtype)


def build_connector(engine, connector_module, checkpoint, kind: str, dtype, layers: int, convrot_linear):
    """The engine's embeddings connector of `kind` with the file's weights in `dtype` (the int8 layers as ConvRot linears)."""
    torch = engine.torch
    transformer = dict(checkpoint.transformer_config())
    if layers > 0:
        transformer["connector_num_layers"] = layers
        transformer["audio_connector_num_layers"] = layers
    configurator = (connector_module.AudioEmbeddings1DConnectorConfigurator if kind == "audio"
                    else connector_module.Embeddings1DConnectorConfigurator)
    with torch.device("meta"):
        module = configurator.from_config({"transformer": transformer})
    prefix = f"{KEY_PREFIX}{kind}_embeddings_connector."
    quantised = 0
    for path, sub in list(module.named_modules()):
        if not isinstance(sub, torch.nn.Linear):
            continue
        base = prefix + path
        weight = checkpoint.get(base + ".weight")
        bias = checkpoint.get(base + ".bias") if checkpoint.has(base + ".bias") else None
        if checkpoint.has(base + ".comfy_quant"):
            parent_path, _, name = path.rpartition(".")
            parent = module.get_submodule(parent_path) if parent_path else module
            setattr(parent, name, load_quantised_linear(engine, checkpoint, base, weight, bias, dtype, convrot_linear))
            quantised += 1
        else:
            sub.weight = torch.nn.Parameter(weight.to(dtype), requires_grad=False)
            if bias is not None:
                sub.bias = torch.nn.Parameter(bias.to(dtype), requires_grad=False)
    for name, parameter in list(module.named_parameters()):
        if parameter.is_meta:
            parent_path, _, leaf = name.rpartition(".")
            parent = module.get_submodule(parent_path) if parent_path else module
            setattr(parent, leaf, torch.nn.Parameter(checkpoint.get(prefix + name).to(dtype), requires_grad=False))
    left = [name for name, p in module.named_parameters() if p.is_meta]
    if left:
        raise SystemExit(f"{kind} connector: parameters left without weights: {left}")
    return module.eval(), quantised, transformer


def build_extractor(engine, extractor_module, checkpoint, transformer: dict, dtype):
    """The engine's dual-projection feature extractor with the projection file's weights in `dtype`."""
    torch = engine.torch
    with torch.device("meta"):
        extractor = extractor_module.GemmaFeaturesExtractorProjLinear.from_config({"transformer": transformer})
    if not extractor.is_v2 or extractor.audio_aggregate_embed is None:
        raise SystemExit("the configuration did not build the dual projection (caption_proj_before_connector)")
    for name in ("video_aggregate_embed", "audio_aggregate_embed"):
        layer = getattr(extractor, name)
        layer.weight = torch.nn.Parameter(checkpoint.get(f"{PROJECTION_PREFIX}{name}.weight").to(dtype), requires_grad=False)
        layer.bias = torch.nn.Parameter(checkpoint.get(f"{PROJECTION_PREFIX}{name}.bias").to(dtype), requires_grad=False)
    return extractor.eval()


# ----------------------------------------------------------------------------------------------------------------------- inputs
def synthetic_hidden_states(torch, tokens: int, seed: int):
    """[1, tokens, 3840, 49] bfloat16: seeded normals, every layer at its own magnitude (0.5 at the embedding output growing to 30.5
    at the last layer), three channels at 40 times that; rounded to bfloat16 as the text encoder's states are."""
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn((1, tokens, SOURCE_DIM, LAYERS), generator=generator, dtype=torch.float32)
    depth = torch.linspace(0.0, 1.0, LAYERS)
    x = x * (0.5 + 30.0 * depth ** 2)
    for channel in HEAVY_CHANNELS:
        x[:, :, channel, :] *= HEAVY_FACTOR
    return x.to(torch.bfloat16).contiguous()


def left_padded_mask(torch, tokens: int, valid: int):
    mask = torch.zeros((1, tokens), dtype=torch.int64)
    mask[:, tokens - valid:] = 1
    return mask


# ---------------------------------------------------------------------------------------------------------------------- recording
class Recorder:
    """Forward hooks on one connector: its input (the registers' result), every block's attention output, feed-forward output and output,
    and the connector's output; and a wrapper on the module's RoPE-table function that keeps the tables it formed."""

    def __init__(self, connector_module, module, kind: str, store: dict) -> None:
        self.kind, self.store, self.module, self.connector_module = kind, store, module, connector_module
        self.handles = []
        self.blocks = len(module.transformer_1d_blocks)
        for i, block in enumerate(module.transformer_1d_blocks):
            if i == 0:
                self.handles.append(block.register_forward_pre_hook(lambda m, args: self.keep("registered", args[0])))
            self.handles.append(block.attn1.register_forward_hook(lambda m, args, out, i=i: self.keep(f"b{i}.attn", out)))
            self.handles.append(block.ff.register_forward_hook(lambda m, args, out, i=i: self.keep(f"b{i}.ff", out)))
            self.handles.append(block.register_forward_hook(lambda m, args, out, i=i: self.keep(f"b{i}.out", out)))
        self.original_precompute = connector_module.precompute_freqs_cis
        connector_module.precompute_freqs_cis = self.wrapped_precompute

    def keep(self, name: str, tensor) -> None:
        self.store[f"{self.kind}.{name}"] = tensor.detach().clone()

    def wrapped_precompute(self, *args, **kwargs):
        cos, sin = self.original_precompute(*args, **kwargs)
        self.keep("cos", cos)
        self.keep("sin", sin)
        return cos, sin

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.connector_module.precompute_freqs_cis = self.original_precompute


def run_connector(engine, module, features, mask, dtype, recorder_store: dict, connector_module, kind: str):
    """One connector the way the pipeline calls it (base_encoder._apply_connectors): the additive mask, then the module."""
    torch = engine.torch
    additive = (mask - 1).to(dtype).reshape((mask.shape[0], 1, -1, mask.shape[-1])) * torch.finfo(dtype).max
    recorder = Recorder(connector_module, module, kind, recorder_store)
    try:
        with torch.no_grad():
            encoded, out_mask = module(features, additive)
    finally:
        recorder.close()
    if float(out_mask.abs().max()) != 0.0:
        raise SystemExit(f"{kind} connector: the returned mask is not all zeros ({float(out_mask.abs().max())})")
    recorder_store[f"{kind}.final"] = encoded.detach().clone()
    for i in range(recorder.blocks):
        before = recorder_store[f"{kind}.registered"] if i == 0 else recorder_store[f"{kind}.b{i - 1}.out"]
        recorder_store[f"{kind}.b{i}.mid"] = before + recorder_store[f"{kind}.b{i}.attn"]  # the block's own residual add, same type
    return recorder.blocks


def stage_names(kind: str, blocks: int) -> list[str]:
    names = [f"{kind}.registered"]
    for i in range(blocks):
        names += [f"{kind}.b{i}.attn", f"{kind}.b{i}.mid", f"{kind}.b{i}.ff", f"{kind}.b{i}.out"]
    names.append(f"{kind}.final")
    return names


# ------------------------------------------------------------------------------------------------------------------------- main
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tokens", type=int, default=256, help="padded prompt length, a multiple of 128 (default 256: two register tiles)")
    parser.add_argument("--valid", type=int, default=77, help="real tokens of the left-padded prompt (default 77)")
    parser.add_argument("--seed", type=int, default=20261028)
    parser.add_argument("--layers", type=int, default=0, help="connector blocks to run (default: the checkpoint's 8; fewer is a smoke run)")
    parser.add_argument("--kinds", nargs="+", default=list(KINDS), choices=KINDS, help="connectors to run (default both)")
    parser.add_argument("--skip-bf16", action="store_true", help="skip the engine's bfloat16 pass (and the noise floors it measures)")
    parser.add_argument("--skip-f64", action="store_true", help="skip the float64 evaluation of the projection")
    parser.add_argument("--ckpts", default=None, help="checkpoint root (default ZETHUS_CKPTS_DIR or <repo>/ckpts)")
    parser.add_argument("--out-dir", default=str(REPO / "Temp" / "golden"), help="where the golden file is written")
    parser.add_argument("--summary", default=str(SUMMARY_FILE))
    parser.add_argument("--threads", type=int, default=0, help="CPU threads (0: the interpreter's default)")
    options = parser.parse_args()
    if options.tokens % 128 != 0 or options.tokens <= 0:
        raise SystemExit("--tokens must be a positive multiple of 128 (the connectors tile their 128 registers over the length)")
    if not 0 < options.valid <= options.tokens:
        raise SystemExit("--valid must be between 1 and --tokens")

    started = time.time()
    blk.prepare_cpu_environment()
    engine = blk.Engine()
    torch = engine.torch
    engine.rope.set_use_fp32_rope_freqs(True)  # the production setting (LTX2_USE_FP32_ROPE_FREQS), see the module docstring
    connector_module, extractor_module = gemma_modules()
    if options.threads > 0:
        torch.set_num_threads(options.threads)
    paths = {name: find_component(component, options.ckpts) for name, component in COMPONENTS.items()}
    checkpoints = {name: blk.Checkpoint(path, torch) for name, path in paths.items()}
    full_run = options.layers == 0 and set(options.kinds) == set(KINDS) and not options.skip_bf16 and not options.skip_f64
    print(f"[connector golden] tokens {options.tokens} ({options.valid} valid, left padded); kinds {options.kinds}; "
          f"weights {', '.join(p.name for p in paths.values())}; rope fp32 {engine.rope.USE_FP32_ROPE_FREQS}; threads {torch.get_num_threads()}",
          flush=True)
    convrot_linear = blk.make_convrot_linear_class(engine)

    hidden = synthetic_hidden_states(torch, options.tokens, options.seed)
    mask = left_padded_mask(torch, options.tokens, options.valid)
    print(f"[connector golden] hidden states {tuple(hidden.shape)} {hidden.dtype}, |x| mean {float(hidden.float().abs().mean()):.3f} "
          f"max {float(hidden.float().abs().max()):.1f}", flush=True)

    store: dict = {}          # float32 pass
    store16: dict = {}        # bfloat16 pass
    summary_blocks: dict = {}
    transformer = checkpoints["video"].transformer_config()
    if transformer != checkpoints["audio"].transformer_config():
        raise SystemExit("the video and audio connector files carry different transformer configurations")

    # ---------------------------------------------------------------------------------- the feature projection, float32
    t0 = time.time()
    extractor = build_extractor(engine, extractor_module, checkpoints["projection"], transformer, torch.float32)
    hidden32 = hidden.to(torch.float32)
    with torch.no_grad():
        video_features, audio_features = extractor(hidden32, mask, padding_side="left")
        encoded = hidden32
        normed = extractor_module._norm_and_concat_per_token_rms(encoded, mask)
        inv_rms = torch.rsqrt(torch.mean(encoded ** 2, dim=2) + 1e-6)
    pad_row = options.tokens - options.valid - 1 if options.valid < options.tokens else 0
    sample_rows = [pad_row, options.tokens - options.valid, options.tokens - 1]
    store["normed_rows"] = normed[0, sample_rows].contiguous()
    store["inv_rms"] = inv_rms.contiguous()
    store["video_features"] = video_features
    store["audio_features"] = audio_features
    print(f"[connector golden] float32 projection {time.time() - t0:.1f}s; video features |x| mean {float(video_features.abs().mean()):.4f}, "
          f"audio {float(audio_features.abs().mean()):.4f}", flush=True)

    f64_distance = {}
    if not options.skip_f64:
        t0 = time.time()
        for kind, features in (("video", video_features), ("audio", audio_features)):
            layer = getattr(extractor, f"{kind}_aggregate_embed")
            scaled = normed.to(torch.float64) * math.sqrt(layer.out_features / SOURCE_DIM)
            with torch.no_grad():
                exact = torch.nn.functional.linear(scaled, layer.weight.to(torch.float64), layer.bias.to(torch.float64))
            f64_distance[f"{kind}_features"] = blk.distance(features, exact)
            del scaled, exact
        print(f"[connector golden] float64 projection {time.time() - t0:.1f}s: "
              f"{json.dumps({k: v['rel_l2'] for k, v in f64_distance.items()})}", flush=True)
    del extractor, normed, encoded
    # the stages the native test compares are float32 tensors of the engine's float32 pass, so the connectors are fed with the projection's float32 output

    # --------------------------------------------------------------------------------------- the connectors, float32
    blocks = 0
    quantised_counts = {}
    for kind, features in (("video", video_features), ("audio", audio_features)):
        if kind not in options.kinds:
            continue
        t0 = time.time()
        module, quantised, transformer_used = build_connector(engine, connector_module, checkpoints[kind], kind, torch.float32,
                                                              options.layers, convrot_linear)
        quantised_counts[kind] = quantised
        built = time.time() - t0
        t0 = time.time()
        blocks = run_connector(engine, module, features, mask, torch.float32, store, connector_module, kind)
        print(f"[connector golden] float32 {kind} connector: built {built:.1f}s ({quantised} int8 ConvRot linears), ran {time.time() - t0:.1f}s; "
              f"final |x| mean {float(store[f'{kind}.final'].abs().mean()):.4f} max {float(store[f'{kind}.final'].abs().max()):.2f}", flush=True)
        del module

    # ---------------------------------------------------------------------------------------- the engine's bfloat16 pass
    floors: dict = {}
    if not options.skip_bf16:
        t0 = time.time()
        extractor16 = build_extractor(engine, extractor_module, checkpoints["projection"], transformer, torch.bfloat16)
        with torch.no_grad():
            video16, audio16 = extractor16(hidden, mask, padding_side="left")
        store16["video_features"], store16["audio_features"] = video16, audio16
        floors["projection"] = {name: blk.distance(store16[name], store[name]) for name in ("video_features", "audio_features")}
        print(f"[connector golden] bfloat16 projection {time.time() - t0:.1f}s; engine bf16 vs f32: "
              f"{json.dumps({k: round(v['rel_l2'], 5) for k, v in floors['projection'].items()})}", flush=True)
        del extractor16
        for kind, features in (("video", video16), ("audio", audio16)):
            if kind not in options.kinds:
                continue
            t0 = time.time()
            module, _, _ = build_connector(engine, connector_module, checkpoints[kind], kind, torch.bfloat16, options.layers, convrot_linear)
            run_connector(engine, module, features, mask, torch.bfloat16, store16, connector_module, kind)
            floors[kind] = {name.split(".", 1)[1]: blk.distance(store16[name], store[name]) for name in stage_names(kind, blocks)
                            if name in store16 and name in store}
            print(f"[connector golden] bfloat16 {kind} connector {time.time() - t0:.1f}s; engine bf16 vs f32 at the output: "
                  f"rel_l2 {floors[kind]['final']['rel_l2']:.4e}", flush=True)
            del module

    # ---------------------------------------------------------------------------------------------------- the golden file
    tensors = {"hidden_states": hidden, "attention_mask": mask.to(torch.uint8).contiguous()}
    for name, tensor in store.items():
        tensors[name] = tensor.to(torch.float32).contiguous()
    for name, tensor in store16.items():
        if name.endswith((".registered", ".final")) or name.endswith(".out") or name in ("video_features", "audio_features"):
            tensors[name + "_bf16"] = tensor.to(torch.bfloat16).contiguous()
    name = f"ltx25_connectors_t{options.tokens}_v{options.valid}"
    out_path = Path(options.out_dir) / (name + ".safetensors")
    from safetensors.torch import save_file

    out_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {"schema": SCHEMA, "tokens": str(options.tokens), "valid": str(options.valid), "seed": str(options.seed),
                "blocks": str(blocks), "weights": "int8_convrot connectors, bfloat16 projection", "rope_freqs_fp32": "true"}
    save_file(tensors, str(out_path), metadata=metadata)
    print(f"[connector golden] wrote {out_path} ({out_path.stat().st_size / 1e6:.1f} MB, {len(tensors)} tensors)", flush=True)

    summary = {
        "golden_file": {"name": out_path.name, "bytes": out_path.stat().st_size, "sha256": sha256_of(out_path)},
        "params": {"tokens": options.tokens, "valid_tokens": options.valid, "padding": "left", "seed": options.seed, "blocks": blocks,
                   "registers": 128, "source_dim": SOURCE_DIM, "layers_of_states": LAYERS, "kinds": list(options.kinds),
                   "threads": torch.get_num_threads(), "hidden_states": "synthetic, bfloat16 (see the tool's docstring)",
                   "heavy_channels": list(HEAVY_CHANNELS), "heavy_factor": HEAVY_FACTOR,
                   "int8_convrot_linears": quantised_counts},
        "tensors": {key: blk.stats(value) for key, value in tensors.items() if not key.endswith("_bf16")},
        "engine_bf16_vs_f32": floors,
        "engine_f32_vs_f64": f64_distance,
        "seconds_last_run": round(time.time() - started, 1),
    }
    if full_run or options.summary != str(SUMMARY_FILE):
        reference = {"engine_sources": engine_digests(), "rope_freqs_fp32": True, "attention": "sdpa",
                     "manifest": {key: manifest_record(component) for key, component in COMPONENTS.items()}}
        path = Path(options.summary)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"schema": SCHEMA, "reference": reference, "text_head": summary}, indent=2) + "\n", encoding="utf-8")
        print(f"[connector golden] wrote {path}", flush=True)
    else:
        print("[connector golden] smoke run: no summary written", flush=True)
    print(f"[connector golden] done in {time.time() - started:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

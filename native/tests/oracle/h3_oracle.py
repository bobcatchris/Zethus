#!/usr/bin/env python3
"""Reference oracle for the native MiniMax H3 FL2VA key rules and checkpoint manifest.

The native loader (native/models, h3.cpp) re-implements, in C++, how the reference loader renames checkpoint
tensors for the H3 family. This script is the independent side of that comparison, built like ltx_oracle.py. It
never imports the engine or torch:

  * the reference functions are taken straight from their source files by AST extraction and executed against
    a stand-in tensor type that only remembers which key it came from:
      - `_strip_wrappers` and `_strip_text_encoder_wrapper` of minimax_h3/minimax_h3_main.py,
      - the `preprocess` closures of `_load_video_vae` and `_load_audio_vae` in the same file (the closure
        variables the loader gives them are supplied here: qkv splitting off, no upsampling; see QKV below),
      - `map_state_dict` of the memory manager (backend/app/memory/mmgp/offload.py), which the text-encoder
        rule calls;
  * safetensors headers are read with struct + json, not with the C++ reader;
  * the sampling schedule is checked against the engine's own family table (FAMILY_SPECS, read by AST) and the
    reference expression is asserted present in minimax_h3/pipeline.py, so a change to either is reported.

Subcommands
  golden    Write native/tests/data/h3_key_rules_golden.json: cases (a list of tensor names, a rule) with the
            bindings the REFERENCE functions produce. The C++ test (h3_test) replays every case.
  manifest  Measure the checkpoint files and print the components of a manifest in the native schema.
  check     Recompute every component field of a native manifest from the files, and check its section 7.3
            declarations against the engine's family table and the reference schedule; report each difference.
            Exit status 0 only when the manifest is exactly right. This is the cross-implementation gate.

QKV: the video VAE's preprocess calls group_qkv_rows(state_dict) when the loader splits q/k/v. That function
(backend/engine/models/minimax_h3/components/video_autoencoder.py) reassigns the VALUES of keys that already
exist ("state_dict[key] = tensor.reshape(...)") and creates and removes none, so it cannot change a name. The
oracle therefore runs the names-only branch; the layout change is the loader's, not a key rule's.

No GPU is touched; reading headers needs no more than the first few megabytes of each file.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import random
import re
import struct
import sys
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
H3 = REPO / "backend" / "engine" / "models" / "minimax_h3"
MAIN = H3 / "minimax_h3_main.py"
PIPELINE = H3 / "pipeline.py"
MMGP = REPO / "backend" / "app" / "memory" / "mmgp" / "offload.py"
BRIDGE = REPO / "backend" / "app" / "engine" / "engine_bridge.py"
SCHEMA = "zethus.native.manifest/1"
GOLDEN_SCHEMA = "zethus.native.h3_key_rules_golden/1"
FAMILY = "h3_fl2va"


# --------------------------------------------------------------------------------- reference loading
class Val:
    """Stands in for a tensor: remembers the key it was read under."""

    __slots__ = ("name",)

    def __init__(self, name: str) -> None:
        self.name = name


def _parse(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _top_level(tree: ast.Module, path: Path, name: str) -> ast.FunctionDef:
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise SystemExit(f"{path}: function '{name}' not found")


def _nested(tree: ast.Module, path: Path, outer: str, inner: str) -> ast.FunctionDef:
    for node in ast.walk(_top_level(tree, path, outer)):
        if isinstance(node, ast.FunctionDef) and node.name == inner:
            return node
    raise SystemExit(f"{path}: function '{inner}' not found inside '{outer}'")


def _define(path: Path, node: ast.FunctionDef, namespace: dict) -> None:
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)


def _unreachable(*_args, **_kwargs):
    raise AssertionError("the names-only branch must not reach the layout changes")


def _load_reference() -> dict:
    main_tree = _parse(MAIN)
    mmgp_tree = _parse(MMGP)

    # the memory manager's map_state_dict, which the text-encoder rule reaches as offload.map_state_dict
    offload_ns: dict = {}
    _define(MMGP, _top_level(mmgp_tree, MMGP, "map_state_dict"), offload_ns)
    offload = types.SimpleNamespace(map_state_dict=offload_ns["map_state_dict"])

    ns: dict = {"offload": offload}
    _define(MAIN, _top_level(main_tree, MAIN, "_strip_wrappers"), ns)
    _define(MAIN, _top_level(main_tree, MAIN, "_strip_text_encoder_wrapper"), ns)

    # the two preprocess closures, with the variables the loader closes over
    video_ns = {"split_map": None, "upsampling": False, "group_qkv_rows": _unreachable}
    _define(MAIN, _nested(main_tree, MAIN, "_load_video_vae", "preprocess"), video_ns)
    audio_ns: dict = {}
    _define(MAIN, _nested(main_tree, MAIN, "_load_audio_vae", "preprocess"), audio_ns)

    return {
        "strip_wrappers": ns["_strip_wrappers"],
        "text_encoder": ns["_strip_text_encoder_wrapper"],
        "video_vae": video_ns["preprocess"],
        "audio_vae": audio_ns["preprocess"],
    }


NS = _load_reference()

# component id -> which reference function binds it
RULES = {
    "transformer": "strip_wrappers",
    "veda_predictor": "strip_wrappers",  # the reference loads the predictor through the same function
    "text_encoder": "text_encoder",
    "video_vae": "video_vae",
    "audio_vae": "audio_vae",
    "latent_upscaler": "identity",
}

# The native rule names. The reference has no names for these (they are inline functions), so the manifest
# records the ones native/models/src/h3.cpp gives its ports.
RULE_NAMES = {
    "transformer": "H3_STRIP_WRAPPERS",
    "veda_predictor": "H3_STRIP_WRAPPERS",
    "text_encoder": "H3_STRIP_TEXT_ENCODER_WRAPPER",
    "video_vae": "H3_VIDEO_VAE_PREPROCESS",
    "audio_vae": "H3_AUDIO_VAE_PREPROCESS",
    "latent_upscaler": "IDENTITY",
}

# Names the reference removes on purpose (the VAEs pop their latent statistics); every other input name must
# survive, under its own or a new name, or two names collided and one was overwritten.
DROPPED_BY_DESIGN = {
    "video_vae": {"latents_mean", "latents_std"},
    "audio_vae": {"latents_mean", "latents_std"},
}

FILES = {
    "transformer": "MiniMax-H3-FL2VA_int8_convrot.safetensors",
    "veda_predictor": "minimax_h3/minimax_h3_t2va_veda_predictor_int8_convrot.safetensors",
    "text_encoder": "Qwen3-VL-32B-Instruct/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
    "video_vae": "minimax_h3/minimax_h3_video_vae_int8_convrot.safetensors",
    "audio_vae": "MiniMax-H3-audio_vae_fp32.safetensors",
    "latent_upscaler": "minimax_h3/minimax_h3_latent_upscaler_3d_bf16.safetensors",
}

# Where a checkpoint keeps the configuration it was saved with: the LTX files under "config", the LTX text
# encoder's under "gemma_config", the H3 video VAE's under "minimax_h3_video_vae". A file with none has no
# configuration to digest.
CONFIG_METADATA_KEYS = ("config", "gemma_config", "minimax_h3_video_vae")


def embedded_config(meta: dict) -> str | None:
    for key in CONFIG_METADATA_KEYS:
        value = meta.get(key)
        if isinstance(value, str):
            return value
    return None


def run_reference(component: str, names: list[str]) -> list[tuple[str, str]]:
    """The bindings the reference functions produce: [(target, source)], sorted by UTF-8 bytes."""
    values = {n: Val(n) for n in names}
    kind = RULES[component]
    if kind == "identity":
        out = values
    elif kind == "strip_wrappers":
        out = NS["strip_wrappers"](values)[0]
    elif kind == "text_encoder":
        out = NS["text_encoder"](values)[0]
    else:
        out = NS[kind](values)
    return sorted(((t, v.name) for t, v in out.items()), key=lambda p: (p[0].encode(), p[1].encode()))


def has_collision(component: str, names: list[str]) -> bool:
    """The reference keeps the last of two tensors bound to one name; the native binding rejects that."""
    sources = {src for _, src in run_reference(component, names)}
    dropped = DROPPED_BY_DESIGN.get(component, set())
    return any(n not in sources and n not in dropped for n in names)


# ------------------------------------------------------------------------------------------- golden
# Each rule gets a corpus built to reach each of its branches, including the near misses (a name that has the
# right words in the wrong place) the rules must leave alone.
TRANSFORMER_PREFIXES = [
    "", "model.", "model.diffusion_model.", "diffusion_model.", "model.model.diffusion_model.",
    "diffusion_model.diffusion_model.", "model.diffusion_model.diffusion_model.", "velocity_model.",
    "transformer_blocks.0.", "transformer_blocks.7.", "transformer_blocks.49.",
    "model.diffusion_model.transformer_blocks.0.", "model.diffusion_model.transformer_blocks.12.",
    "diffusion_model.transformer_blocks.3.", "blocks.3.", "model.diffusion_model.blocks.3.",
    "final_layer.", "model.diffusion_model.final_layer.", "pdd_heads.", "x.", "modelx.", "models.",
]
TRANSFORMER_TAILS = [
    "attn.linear_attention.qkv.weight", "attn.softmax_gate.proj.weight", "attn.to_out_linear.weight",
    "attn.to_out_linear.bias", "attn.vdn.linear_attention.qkv.weight", "attn.other.weight", "ff.net.0.proj.weight",
    "ff.net.2.weight", "norm1.weight", "video_out.weight", "audio_out.bias", "weight_scale", "heads",
    "attn.linear_attention.a.attn.softmax_gate.b", "attn.to_out_linear.x.attn.to_out_linear.y",
    "attn.linear_attention.attn.linear_attention.z", "attn.softmax_gate.q.attn.to_out_linear.r",
    "", "\u00fcn\u00ef.\u00e7\u00f6d\u00e9",
]
TRANSFORMER_EXTRA = [
    "transformer_blocks.0.attn.linear_attention.a.attn.softmax_gate.b",
    "model.diffusion_model.transformer_blocks.0.attn.softmax_gate.a.attn.linear_attention.b",
    "transformer_blocks.1.x.attn.to_out_linear.y.attn.to_out_linear.z",
    "model.diffusion_model.model.diffusion_model.k", "diffusion_model.model.diffusion_model.k",
    "transformer_blocks.2attn.linear_attention.q", "transformer_blocks..attn.linear_attention.q",
]

ENCODER_PREFIXES = [
    "", "model.", "model.model.", "model.language_model.", "model.visual.", "visual.", "lm_head.",
    "language_model.", "modelx.", "models.", "x.model.", "Model.",
]
ENCODER_TAILS = [
    "embed_tokens.weight", "layers.0.self_attn.q_proj.weight", "layers.0.self_attn.q_proj.weight_scale",
    "layers.63.mlp.down_proj.weight", "norm.weight", "blocks.0.attn.qkv.weight", "weight", "bias",
    "\u00fcn\u00ef",
]
ENCODER_EXTRA = ["model", "modelx", "model.embed_tokens.weight_scale", "language_model.embed_tokens.weight"]
ENCODER_SENTINEL = "model.embed_tokens.weight"  # its presence decides the root the rule renames "model." to

VIDEO_VAE_PREFIXES = ["", "encoder.", "decoder.", "decoder.up.0.block.1.", "encoder.down.1.block.0.", "quant_conv.", "x.", "_"]
VIDEO_VAE_TAILS = ["conv_in.weight", "conv_out.bias", "attn.to_qkv.weight", "attn.to_qkv.weight_scale", "norm.weight", "weight", "bias"]
VIDEO_VAE_EXTRA = [
    "latents_mean", "latents_std", "latents_mean.x", "x.latents_mean", "_latents_mean", "latents_std_",
    "decoder.latents_std", "latents", "latents_means",
]

AUDIO_VAE_PREFIXES = ["", "encoder.", "decoder.", "decoder.up.0.block.1.", "mid.", "x."]
AUDIO_VAE_TAILS = [
    "conv.weight_g", "conv.weight_v", "conv.weight", "conv.bias", "weight_g", "weight_v", "a.weight_g.b",
    "a.weight_v.b", "x.weight_g.weight_g", "x.weight_v.weight_v", "conv.parametrizations.weight.original0",
    "conv.parametrizations.weight.original1", "conv1.weight_g", "w_g", "weight_gx", "norm.weight",
]
AUDIO_VAE_EXTRA = ["latents_mean", "latents_std", ".weight_g", ".weight_v", "a.latents_mean", "latents_mean.weight_g"]

UPSCALER_PREFIXES = ["", "model.", "conv_in.", "blocks.0.", "x.", "diffusion_model."]
UPSCALER_TAILS = ["weight", "bias", "norm.weight", "latents_mean", "weight_g"]
UPSCALER_EXTRA = ["model.diffusion_model.w"]


# Cases that always go in, ahead of the random ones: the whole-model shapes a real checkpoint has, and the two
# latent statistics together (random sampling rarely draws both).
FIXED_CASES = {
    "transformer": [
        [
            "model.diffusion_model.transformer_blocks.3.attn.linear_attention.qkv.weight",
            "model.diffusion_model.transformer_blocks.3.attn.softmax_gate.proj.weight",
            "model.diffusion_model.transformer_blocks.3.attn.to_out_linear.weight",
            "model.diffusion_model.transformer_blocks.3.ff.net.0.proj.weight",
            "model.diffusion_model.final_layer.video_out.weight",
        ],
        ["diffusion_model.transformer_blocks.0.attn.linear_attention.a", "transformer_blocks.0.attn.softmax_gate.b"],
    ],
    "text_encoder": [
        [
            "model.embed_tokens.weight", "model.layers.0.self_attn.q_proj.weight", "model.norm.weight",
            "visual.blocks.0.attn.qkv.weight", "lm_head.weight",
        ],
        [
            "model.layers.0.self_attn.q_proj.weight", "model.norm.weight", "visual.blocks.0.attn.qkv.weight",
            "lm_head.weight",
        ],
    ],
    "video_vae": [
        ["latents_mean", "latents_std", "encoder.conv_in.weight"],
        ["decoder.up.0.block.1.norm.weight", "latents_std", "_latents_mean", "latents_mean"],
    ],
    "audio_vae": [
        ["latents_mean", "latents_std", "conv.weight_g", "conv.weight_v", "conv.bias"],
        ["decoder.conv.weight_g", "decoder.conv.weight_v", "decoder.conv.bias", "mid.norm.weight"],
    ],
}
FIXED_CASES["veda_predictor"] = FIXED_CASES["transformer"]


def corpus(prefixes: list[str], tails: list[str], extra: list[str]) -> list[str]:
    return sorted({p + t for p in prefixes for t in tails} | set(extra))


CORPORA = {
    "transformer": corpus(TRANSFORMER_PREFIXES, TRANSFORMER_TAILS, TRANSFORMER_EXTRA),
    "text_encoder": [k for k in corpus(ENCODER_PREFIXES, ENCODER_TAILS, ENCODER_EXTRA) if k != "model."],
    "video_vae": corpus(VIDEO_VAE_PREFIXES, VIDEO_VAE_TAILS, VIDEO_VAE_EXTRA),
    "audio_vae": corpus(AUDIO_VAE_PREFIXES, AUDIO_VAE_TAILS, AUDIO_VAE_EXTRA),
    "latent_upscaler": corpus(UPSCALER_PREFIXES, UPSCALER_TAILS, UPSCALER_EXTRA),
}
CORPORA["veda_predictor"] = CORPORA["transformer"]


def real_header_names(component: str, root: Path | None) -> list[str] | None:
    if root is None:
        return None
    path = locate(root, FILES[component])
    if path is None:
        return None
    _, _, header, _ = read_header(path)
    names = list(header)
    return names[:6] + names[-6:] if len(names) > 12 else names


def make_golden(root: Path | None, cases_per_rule: int) -> dict:
    cases = []
    for component in RULES:
        keys = CORPORA[component]
        rng = random.Random(f"zethus-h3-key-rules/{component}")
        candidates = [list(names) for names in FIXED_CASES.get(component, [])]
        for _ in range(cases_per_rule * 3):
            names = rng.sample(keys, rng.randint(1, min(7, len(keys))))
            if component == "text_encoder" and rng.random() < 0.5 and ENCODER_SENTINEL not in names:
                names.append(ENCODER_SENTINEL)  # the root the rule renames to follows this tensor
            rng.shuffle(names)
            candidates.append(names)
        real = real_header_names(component, root)
        if real:
            candidates.append(real)

        emitted = 0
        for names in candidates:
            if len(set(names)) != len(names) or has_collision(component, names):
                continue
            pairs = run_reference(component, names)
            index = {n: i for i, n in enumerate(names)}
            claimed = {src for _, src in pairs}
            cases.append(
                {
                    "rule": component,
                    "names": names,
                    "pairs": sorted([index[src], tgt] for tgt, src in pairs),
                    "skipped": len(names) - len(claimed),
                    "passthrough": False,  # the reference has no pass-through; every name is taken as it is or renamed
                }
            )
            emitted += 1
            if emitted >= cases_per_rule + (1 if real else 0):
                break
    return {"schema": GOLDEN_SCHEMA, "cases": cases}


def write_golden(doc: dict, out: Path) -> None:
    lines = ['{"schema":' + json.dumps(doc["schema"]) + ',"cases":[']
    for i, case in enumerate(doc["cases"]):
        lines.append(json.dumps(case, ensure_ascii=False, separators=(",", ":")) + ("," if i + 1 < len(doc["cases"]) else ""))
    lines.append("]}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


# ---------------------------------------------------------------------------------------- manifest
def locate(root: Path, relative: str) -> Path | None:
    """The engine finds a checkpoint by path, then by name anywhere under the root (files_locator)."""
    exact = root / relative
    if exact.is_file():
        return exact
    name = Path(relative).name
    for found in sorted(root.rglob(name)):
        if found.is_file():
            return found
    return None


def read_header(path: Path):
    size = path.stat().st_size
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        raw = f.read(n)
    header = json.loads(raw)
    meta = header.pop("__metadata__", {}) or {}
    return size, n, header, meta


def tensor_table_digest(header: dict) -> str:
    h = hashlib.sha256()
    for name in sorted(header, key=lambda s: s.encode("utf-8")):
        t = header[name]
        nbytes = t["data_offsets"][1] - t["data_offsets"][0]
        nameb, dtype = name.encode("utf-8"), t["dtype"].encode("ascii")
        h.update(struct.pack("<I", len(nameb)) + nameb)
        h.update(bytes([len(dtype)]) + dtype)
        h.update(bytes([len(t["shape"])]))
        for d in t["shape"]:
            h.update(struct.pack("<Q", d))
        h.update(struct.pack("<Q", nbytes))
    return h.hexdigest()


def binding_table_digest(pairs: list[tuple[str, str]]) -> str:
    h = hashlib.sha256()
    for target, source in pairs:
        tb, sb = target.encode("utf-8"), source.encode("utf-8")
        h.update(struct.pack("<I", len(tb)) + tb + struct.pack("<I", len(sb)) + sb)
    return h.hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(8 << 20):
            h.update(block)
    return h.hexdigest()


def measure(component: str, root: Path, with_file_digest: bool) -> dict:
    path = locate(root, FILES[component])
    if path is None:
        raise SystemExit(f"{component}: '{FILES[component]}' not found under '{root}'")
    size, _, header, meta = read_header(path)
    names = list(header)
    pairs = run_reference(component, names)
    if len({t for t, _ in pairs}) != len(pairs) or has_collision(component, names):
        raise SystemExit(f"{component}: two tensors bind to one name; the native binding rejects that")
    claimed = {src for _, src in pairs}
    config = embedded_config(meta)
    entry = {
        "id": component,
        "path": FILES[component],
        "rule": RULE_NAMES[component],
        "file_size": size,
        "tensor_count": len(header),
        "tensor_table_sha256": tensor_table_digest(header),
        "binding_count": len(pairs),
        "binding_table_sha256": binding_table_digest(pairs),
        "skipped": len(names) - len(claimed),
        "passthrough": False,
        "config_sha256": hashlib.sha256(config.encode("utf-8")).hexdigest() if isinstance(config, str) else "",
    }
    if with_file_digest:
        entry["file_sha256"] = file_sha256(path)
    return entry


def cmd_manifest(args) -> int:
    root = Path(args.ckpt_root)
    doc = {
        "schema": SCHEMA,
        "family": FAMILY,
        "components": [measure(c, root, args.file_digest) for c in FILES],
    }
    text = json.dumps(doc, indent=2) + "\n"
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8", newline="\n")
    else:
        sys.stdout.write(text)
    return 0


# ------------------------------------------------------------------------------- family declarations
def engine_family_spec(family: str) -> dict:
    """The engine's own family table entry, by AST (the entry is literals only), not by importing the gateway."""
    tree = _parse(BRIDGE)
    for node in tree.body:
        value, target = None, None
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target, value = node.targets[0], node.value
        elif isinstance(node, ast.AnnAssign):
            target, value = node.target, node.value
        if not (isinstance(target, ast.Name) and target.id == "FAMILY_SPECS" and isinstance(value, ast.Dict)):
            continue
        for key, entry in zip(value.keys, value.values):
            if isinstance(key, ast.Constant) and key.value == family:
                return ast.literal_eval(entry)
    raise SystemExit(f"{BRIDGE}: no FAMILY_SPECS entry for '{family}'")


# The reference's schedule expression, as it stands in pipeline.py; the oracle asserts it is still there before
# it trusts its own evaluation of it.
SCHEDULE_LINES = (
    "base_sigmas = torch.linspace(1.0, 0.0, int(sampling_steps) + 1, dtype=torch.float32, device=self.device)",
    "sigmas_video = torch.unique_consecutive(float(shift) * base_sigmas / (1.0 + (float(shift) - 1.0) * base_sigmas))",
)
# The audio stream's schedule is the same transform with a shift the reference hard-codes: `3.0 * s / (1.0 + 2.0 * s)`.
# The shift is read from that line (and the line's own "shift - 1" is checked against it), not copied from the plan.
AUDIO_SCHEDULE_PATTERN = re.compile(
    r"sigmas_audio = torch\.unique_consecutive\((?P<shift>\d+(?:\.\d+)?) \* base_sigmas / "
    r"\(1\.0 \+ (?P<shift_less_one>\d+(?:\.\d+)?) \* base_sigmas\)\)")
SIGMA_TOLERANCE = 1e-6  # the engine computes in float32; a manifest states the value in double


def reference_audio_shift(pipeline_text: str) -> float | None:
    """The audio schedule's shift as pipeline.py writes it, or None when the line is not the expected transform."""
    found = AUDIO_SCHEDULE_PATTERN.search(pipeline_text)
    if found is None:
        return None
    shift, less_one = float(found["shift"]), float(found["shift_less_one"])
    return shift if abs(shift - 1.0 - less_one) < 1e-12 else None


def reference_sigmas(steps: int, shift: float) -> list[float]:
    values = []
    for i in range(steps + 1):
        base = (steps - i) / steps  # torch.linspace(1.0, 0.0, steps + 1)
        values.append(shift * base / (1.0 + (shift - 1.0) * base))
    return values


def check_family_fields(manifest: dict) -> int:
    problems = 0

    def differ(what: str, have, want) -> None:
        nonlocal problems
        print(f"family: {what}: manifest has {have!r}, the reference says {want!r}")
        problems += 1

    spec = engine_family_spec(FAMILY)
    pipeline_text = PIPELINE.read_text(encoding="utf-8")
    for line in SCHEDULE_LINES:
        if line not in pipeline_text:
            print(f"family: pipeline.py no longer contains the schedule line {line!r}; re-derive the schedule")
            problems += 1

    for key in ("fps", "size_snap", "audio_sample_rate"):
        if manifest.get(key) != spec[key]:
            differ(key, manifest.get(key), spec[key])
    if manifest.get("frame_formula") != list(spec["frame_formula"]):
        differ("frame_formula", manifest.get("frame_formula"), list(spec["frame_formula"]))
    step, offset = spec["frame_formula"]
    want_min = max(offset + step, int(spec.get("frame_min") or 0))  # engine_bridge.clip_spec
    if manifest.get("frame_min") != want_min:
        differ("frame_min", manifest.get("frame_min"), want_min)

    sigmas = manifest.get("sigmas", {})
    if "stage_2" in sigmas or "stage_2_compact" in sigmas:
        differ("sigmas", sorted(sigmas), ["stage_1"])  # the engine runs this family with guide_phases 1
    if spec.get("gen_defaults", {}).get("guide_phases") != 1:
        print(f"family: the engine no longer runs {FAMILY} with guide_phases 1; a second stage may be due")
        problems += 1
    steps, shift = int(spec["steps"]), float(spec["gen_defaults"]["shift"])
    if manifest.get("shift") != shift:
        differ("shift", manifest.get("shift"), shift)
    audio_shift = reference_audio_shift(pipeline_text)
    if audio_shift is None:
        print("family: pipeline.py no longer builds the audio schedule as S * s / (1 + (S - 1) * s); re-derive the audio shift")
        problems += 1
    elif manifest.get("audio_shift") != audio_shift:
        differ("audio_shift", manifest.get("audio_shift"), audio_shift)
    want = reference_sigmas(steps, shift)
    got = sigmas.get("stage_1", [])
    if len(got) != len(want):
        differ("sigmas.stage_1 length", len(got), len(want))
    else:
        worst = max(abs(g - w) for g, w in zip(got, want))
        if worst > SIGMA_TOLERANCE or got[0] != 1.0 or got[-1] != 0.0:
            differ("sigmas.stage_1", f"max error {worst:.3g}, ends {got[0]}..{got[-1]}", f"within {SIGMA_TOLERANCE}, ends 1.0..0.0")
    return problems


def cmd_check(args) -> int:
    root = Path(args.ckpt_root)
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    problems = 0
    if manifest.get("schema") != SCHEMA:
        print(f"schema is {manifest.get('schema')!r}, expected {SCHEMA!r}")
        problems += 1
    if manifest.get("family") != FAMILY:
        print(f"family is {manifest.get('family')!r}, expected {FAMILY!r}")
        problems += 1
    listed = {c["id"]: c for c in manifest["components"]}
    for component in FILES:
        if component not in listed:
            print(f"{component}: missing from the manifest")
            problems += 1
            continue
        want = listed[component]
        got = measure(component, root, with_file_digest=bool(want.get("file_sha256")) and args.file_digest)
        for key, value in got.items():
            if want.get(key) != value:
                print(f"{component}: {key}: manifest has {want.get(key)!r}, oracle computed {value!r}")
                problems += 1
        print(f"{component}: checked ({got['tensor_count']} tensors, {got['binding_count']} bindings)")
    for extra in set(listed) - set(FILES):
        print(f"{extra}: listed in the manifest but unknown to the oracle")
        problems += 1
    problems += check_family_fields(manifest)
    print("OK: every field agrees" if problems == 0 else f"{problems} difference(s)")
    return 0 if problems == 0 else 1


def cmd_golden(args) -> int:
    root = Path(args.ckpt_root) if args.ckpt_root else None
    doc = make_golden(root, args.cases_per_rule)
    out = Path(args.out)
    write_golden(doc, out)
    per_rule: dict[str, int] = {}
    for case in doc["cases"]:
        per_rule[case["rule"]] = per_rule.get(case["rule"], 0) + 1
    print(f"wrote {out} ({len(doc['cases'])} cases: {per_rule})")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("golden")
    g.add_argument("--out", default=str(REPO / "native" / "tests" / "data" / "h3_key_rules_golden.json"))
    g.add_argument("--ckpt-root", default=None, help="also add one case of each real file's first and last names")
    g.add_argument("--cases-per-rule", type=int, default=40)
    g.set_defaults(fn=cmd_golden)

    m = sub.add_parser("manifest")
    m.add_argument("--ckpt-root", required=True)
    m.add_argument("--out", default=None)
    m.add_argument("--file-digest", action="store_true")
    m.set_defaults(fn=cmd_manifest)

    c = sub.add_parser("check")
    c.add_argument("--ckpt-root", required=True)
    c.add_argument("--manifest", default=str(REPO / "native" / "manifests" / "h3_fl2va.json"))
    c.add_argument("--file-digest", action="store_true")
    c.set_defaults(fn=cmd_check)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())

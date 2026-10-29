#!/usr/bin/env python3
"""Reference oracle for the native LTX key rules and checkpoint manifest.

The native loader (native/models) re-implements, in C++, how the reference loader renames checkpoint
tensors. This script is the independent side of that comparison. It never imports the engine or torch:

  * the reference definitions are taken straight from their source files by AST extraction (the SDOps
    class, every rule constant, and the three helper functions of backend/engine/models/ltx2/ltx2.py),
    then executed against a stand-in tensor type that only remembers which key it came from;
  * safetensors headers are read with struct + json, not with the C++ reader.

Subcommands
  golden    Write native/tests/data/key_rules_golden.json: cases (a list of tensor names, a rule) with the
            bindings the REFERENCE functions produce. The C++ test replays every case.
  manifest  Measure the checkpoint files and print a manifest in the native schema.
  check     Recompute every field of a native manifest from the files and report each difference. Exit
            status 0 only when the manifest is exactly right. This is the cross-implementation gate.
  samples   Write native/tests/data/real_tensor_samples.json: hashes of the first and last megabyte of
            some real tensors, read with plain seek/read. The C++ real-file test replays them.

No GPU is touched; reading headers needs no more than the first few megabytes of each file.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import random
import struct
import sys
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
LTX = REPO / "backend" / "engine" / "models" / "ltx2"
SCHEMA = "zethus.native.manifest/1"
GOLDEN_SCHEMA = "zethus.native.key_rules_golden/1"


# --------------------------------------------------------------------------------- reference loading
class Val:
    """Stands in for a tensor: remembers the key it was read under, and can be cloned."""

    __slots__ = ("name",)

    def __init__(self, name: str) -> None:
        self.name = name

    def clone(self) -> "Val":
        return Val(self.name)


def _load_reference():
    torch = types.ModuleType("torch")
    torch.Tensor = Val
    sys.modules["torch"] = torch  # never the real one: the oracle must not load a GPU runtime

    spec = importlib.util.spec_from_file_location("zethus_ref_sd_ops", LTX / "ltx_core" / "loader" / "sd_ops.py")
    sd_ops_mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = sd_ops_mod
    spec.loader.exec_module(sd_ops_mod)

    namespace = {
        "SDOps": sd_ops_mod.SDOps,
        "KeyValueOperationResult": sd_ops_mod.KeyValueOperationResult,
        "torch": torch,
    }

    def extract(path: Path, names: set[str]) -> None:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        body = []
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in names:
                body.append(node)
            elif isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in node.targets):
                body.append(node)
        found = {n.name if isinstance(n, ast.FunctionDef) else n.targets[0].id for n in body}
        missing = names - found
        if missing:
            raise SystemExit(f"{path}: definitions not found: {sorted(missing)}")
        exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), namespace)

    extract(LTX / "ltx2.py", {"_strip_model_prefix", "_apply_sd_ops", "_split_vae_state_dict"})
    extract(LTX / "ltx_core" / "model" / "transformer" / "model_configurator.py", {"LTXV_MODEL_COMFY_RENAMING_MAP"})
    extract(
        LTX / "ltx_core" / "model" / "audio_vae" / "model_configurator.py",
        {"_strip_vocoder_prefix", "VOCODER_COMFY_KEYS_FILTER"},
    )
    extract(
        LTX / "ltx_core" / "text_encoders" / "gemma" / "encoders" / "av_encoder.py",
        {
            "TEXT_EMBEDDING_PROJECTION_KEY_OPS",
            "TEXT_EMBEDDINGS_CONNECTOR_KEY_OPS",
            "VIDEO_EMBEDDINGS_CONNECTOR_KEY_OPS",
            "AUDIO_EMBEDDINGS_CONNECTOR_KEY_OPS",
        },
    )
    return namespace


NS = _load_reference()

# component id -> (how the reference applies it, the SDOps constant or the VAE prefix)
RULES = {
    "transformer": ("sd_ops", "LTXV_MODEL_COMFY_RENAMING_MAP"),
    "video_vae": ("vae", "vae."),
    "audio_vae": ("vae", "audio_vae."),
    "vocoder": ("sd_ops", "VOCODER_COMFY_KEYS_FILTER"),
    "text_embedding_projection": ("sd_ops", "TEXT_EMBEDDING_PROJECTION_KEY_OPS"),
    "video_connector": ("sd_ops", "VIDEO_EMBEDDINGS_CONNECTOR_KEY_OPS"),
    "audio_connector": ("sd_ops", "AUDIO_EMBEDDINGS_CONNECTOR_KEY_OPS"),
    "text_connector": ("sd_ops", "TEXT_EMBEDDINGS_CONNECTOR_KEY_OPS"),
    "spatial_upscaler": ("identity", None),
    "temporal_upscaler": ("identity", None),
    "text_encoder": ("identity", None),
}

VAE_RULE_NAMES = {"video_vae": "VIDEO_VAE_SPLIT", "audio_vae": "AUDIO_VAE_SPLIT"}

FILES = {
    "transformer": "ltx_video/ltx_2_5/ltx-2.5-22b-distilled_diffusion_model_int8_convrot.safetensors",
    "video_vae": "ltx_video/ltx_2_5/ltx-2.5-22b_video_vae_bf16.safetensors",
    "audio_vae": "ltx_video/ltx_2_5/ltx-2.5-22b_audio_vae_bf16.safetensors",
    "vocoder": "ltx_video/ltx_2_5/ltx-2.5-22b_vocoder_bf16.safetensors",
    "text_embedding_projection": "ltx_video/ltx_2_5/ltx-2.5-22b_text_embedding_projection_bf16.safetensors",
    "video_connector": "ltx_video/ltx_2_5/ltx-2.5-22b_video_embeddings_connector_int8_convrot.safetensors",
    "audio_connector": "ltx_video/ltx_2_5/ltx-2.5-22b_audio_embeddings_connector_int8_convrot.safetensors",
    "spatial_upscaler": "ltx_video/upscalers/ltx-2.5-spatial-upscaler-x2-1.0_bf16.safetensors",
    "temporal_upscaler": "ltx_video/upscalers/ltx-2.5-temporal-upscaler-x2-1.0_bf16.safetensors",
    "text_encoder": "encoders/gemma4-12b-ltx-v1/gemma4-12b-ltx-v1_int8_convrot.safetensors",
}

# Where a checkpoint keeps the configuration it was saved with: the LTX files under "config", the text encoder's under
# "gemma_config". A file with neither has no configuration to digest.
CONFIG_METADATA_KEYS = ("config", "gemma_config")


def embedded_config(meta: dict) -> str | None:
    for key in CONFIG_METADATA_KEYS:
        value = meta.get(key)
        if isinstance(value, str):
            return value
    return None


def rule_name(component: str) -> str:
    kind, arg = RULES[component]
    if kind == "identity":
        return "IDENTITY"
    if kind == "vae":
        return VAE_RULE_NAMES[component]
    return NS[arg].name


def run_reference(component: str, names: list[str]):
    """The bindings the reference functions produce: ([(target, source)] sorted, passthrough)."""
    kind, arg = RULES[component]
    if kind == "identity":
        return sorted((n, n) for n in names), False
    vals = {n: Val(n) for n in names}
    if kind == "vae":
        new_sd, _ = NS["_split_vae_state_dict"](vals, arg)
        passthrough = False
    else:
        sd_ops = NS[arg]
        new_sd, _ = NS["_apply_sd_ops"](vals, None, sd_ops)
        passthrough = not any(sd_ops.apply_to_key(NS["_strip_model_prefix"](n)) is not None for n in names)
    pairs = sorted(((t, v.name) for t, v in new_sd.items()), key=lambda p: (p[0].encode(), p[1].encode()))
    return pairs, passthrough


def has_collision(component: str, names: list[str]) -> bool:
    """The reference keeps the last of two tensors bound to one name; the native binding rejects that."""
    forward, _ = run_reference(component, names)
    backward, _ = run_reference(component, list(reversed(names)))
    return forward != backward


# ------------------------------------------------------------------------------------------- golden
PREFIXES = [
    "", "model.", "model.model.", "velocity_model.", "model.velocity_model.", "velocity_model.model.",
    "diffusion_model.", "model.diffusion_model.", "vocoder.", "vae.", "audio_vae.", "encoder.", "decoder.",
    "per_channel_statistics.", "text_embedding_projection.", "feature_extractor.",
    "video_embeddings_connector.", "audio_embeddings_connector.", "video_connector.", "audio_connector.",
    "diffusion_model.video_embeddings_connector.", "model.diffusion_model.video_embeddings_connector.",
    "diffusion_model.audio_embeddings_connector.", "model.diffusion_model.audio_embeddings_connector.",
    "vae.encoder.", "vae.decoder.", "vae.per_channel_statistics.", "audio_vae.encoder.", "audio_vae.decoder.",
    "audio_vae.per_channel_statistics.", "vocoder.vocoder.", "vocoder.bwe_generator.", "transformer_blocks.0.",
    "other.", "modelx.", "models.",
]
TAILS = [
    "weight", "bias", "mean-of-means", "attn1.to_q.weight", "x.diffusion_model.y", "a.video_connector.b",
    "video_embeddings_connector.z", "encoder.conv.weight", "vocoder.w", "model.q", "", ".dot", "weight_scale",
    "\u00fcn\u00ef.\u00e7\u00f6d\u00e9",
]
EXTRA = [
    "diffusion_model.diffusion_model.w", "audio_connector.video_connector.q",
    "model.diffusion_model.model.diffusion_model.k", "vae.vae.encoder.w", "audio_vae.audio_vae.decoder.w",
    "vocoder.vocoder.vocoder.w", "model.model.model.model.deep", "decoder.per_channel_statistics.x",
    "encoder.per_channel_statistics.y", "per_channel_statistics.per_channel_statistics.z",
]


def corpus() -> list[str]:
    keys = {p + t for p in PREFIXES for t in TAILS} | set(EXTRA)
    return sorted(keys)


def real_header_names(component: str, root: Path | None) -> list[str] | None:
    if root is None or component not in FILES:
        return None
    path = root / FILES[component]
    if not path.is_file():
        return None
    _, _, header, _ = read_header(path)
    names = list(header)
    return names[:6] + names[-6:] if len(names) > 12 else names


def make_golden(root: Path | None, cases_per_rule: int) -> dict:
    keys = corpus()
    cases = []
    for component in RULES:
        rng = random.Random(f"zethus-key-rules/{component}")
        relevant, irrelevant = [], []
        for k in keys:
            pairs, passthrough = run_reference(component, [k] + ["zz.unrelated.tensor"])
            # a key is relevant when the rule claims it even beside a tensor it would not claim
            claimed = any(src == k for _, src in pairs) and not passthrough
            (relevant if claimed else irrelevant).append(k)
        if RULES[component][0] == "identity":
            relevant, irrelevant = keys, []

        candidates = []
        for i in range(cases_per_rule * 3):
            if i % 3 == 0 and irrelevant:  # nothing claimed: exercises the pass-through fallback
                names = rng.sample(irrelevant, rng.randint(1, min(4, len(irrelevant))))
            else:
                names = rng.sample(relevant, rng.randint(1, min(7, len(relevant))))
                if irrelevant and rng.random() < 0.5:
                    names += rng.sample(irrelevant, rng.randint(1, 2))
                rng.shuffle(names)
            candidates.append(names)

        real = real_header_names(component, root)
        if real:
            candidates.append(real)

        emitted = 0
        for names in candidates:
            if len(set(names)) != len(names) or has_collision(component, names):
                continue
            pairs, passthrough = run_reference(component, names)
            index = {n: i for i, n in enumerate(names)}
            claimed = {src for _, src in pairs}
            cases.append(
                {
                    "rule": component,
                    "names": names,
                    "pairs": sorted([index[src], tgt] for tgt, src in pairs),
                    "skipped": 0 if passthrough else len(names) - len(claimed),
                    "passthrough": passthrough,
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
    path = root / FILES[component]
    size, _, header, meta = read_header(path)
    names = list(header)
    pairs, passthrough = run_reference(component, names)
    if len({t for t, _ in pairs}) != len(pairs):
        raise SystemExit(f"{component}: two tensors bind to one name; the native binding rejects that")
    claimed = {src for _, src in pairs}
    config = embedded_config(meta)
    entry = {
        "id": component,
        "path": FILES[component],
        "rule": rule_name(component),
        "file_size": size,
        "tensor_count": len(header),
        "tensor_table_sha256": tensor_table_digest(header),
        "binding_count": len(pairs),
        "binding_table_sha256": binding_table_digest(pairs),
        "skipped": 0 if passthrough else len(names) - len(claimed),
        "passthrough": passthrough,
        "config_sha256": hashlib.sha256(config.encode("utf-8")).hexdigest() if isinstance(config, str) else "",
    }
    if with_file_digest:
        entry["file_sha256"] = file_sha256(path)
    return entry


def cmd_manifest(args) -> int:
    root = Path(args.ckpt_root)
    doc = {
        "schema": SCHEMA,
        "family": "ltx25_distilled",
        "components": [measure(c, root, args.file_digest) for c in FILES],
    }
    text = json.dumps(doc, indent=2) + "\n"
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8", newline="\n")
    else:
        sys.stdout.write(text)
    return 0


def cmd_check(args) -> int:
    root = Path(args.ckpt_root)
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    problems = 0
    if manifest.get("schema") != SCHEMA:
        print(f"schema is {manifest.get('schema')!r}, expected {SCHEMA!r}")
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
    print("OK: every field agrees" if problems == 0 else f"{problems} difference(s)")
    return 0 if problems == 0 else 1


SAMPLES_SCHEMA = "zethus.native.real_tensor_samples/1"
WINDOW = 1 << 20


def cmd_samples(args) -> int:
    """Hashes the first and last megabyte of some real tensors, read with plain seek/read.

    The first and last tensor of each file (in file order), its largest tensor and a seeded random pick
    are included, so the offsets at both ends of a file and the biggest span are all covered.
    """
    root = Path(args.ckpt_root)
    samples = []
    for component, rel in FILES.items():
        path = root / rel
        _, n, header, _ = read_header(path)
        data_start = 8 + n
        ordered = sorted(header.items(), key=lambda kv: (kv[1]["data_offsets"][0], kv[0]))
        chosen = {ordered[0][0], ordered[-1][0]}
        chosen.add(max(ordered, key=lambda kv: kv[1]["data_offsets"][1] - kv[1]["data_offsets"][0])[0])
        rng = random.Random(f"zethus-real-samples/{component}")
        chosen.update(rng.sample([name for name, _ in ordered], min(args.per_file, len(ordered))))
        with open(path, "rb") as f:
            for name in sorted(chosen, key=lambda s: s.encode("utf-8")):
                t = header[name]
                begin, end = t["data_offsets"]
                nbytes = end - begin
                window = min(nbytes, WINDOW)
                f.seek(data_start + begin)
                head = hashlib.sha256(f.read(window)).hexdigest()
                f.seek(data_start + end - window)
                tail = hashlib.sha256(f.read(window)).hexdigest()
                samples.append(
                    {
                        "component": component,
                        "name": name,
                        "dtype": t["dtype"],
                        "shape": t["shape"],
                        "nbytes": nbytes,
                        "window": window,
                        "head_sha256": head,
                        "tail_sha256": tail,
                    }
                )
    lines = ['{"schema":' + json.dumps(SAMPLES_SCHEMA) + ',"samples":[']
    for i, s in enumerate(samples):
        lines.append(json.dumps(s, ensure_ascii=False, separators=(",", ":")) + ("," if i + 1 < len(samples) else ""))
    lines.append("]}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {len(samples)} samples to {out} ({out.stat().st_size} bytes)")
    return 0


def cmd_golden(args) -> int:
    root = Path(args.ckpt_root) if args.ckpt_root else None
    doc = make_golden(root, args.cases)
    out = Path(args.out)
    write_golden(doc, out)
    per_rule = {}
    for c in doc["cases"]:
        per_rule[c["rule"]] = per_rule.get(c["rule"], 0) + 1
    print(f"wrote {len(doc['cases'])} cases to {out} ({out.stat().st_size} bytes): {per_rule}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("golden")
    g.add_argument("--out", default=str(REPO / "native" / "tests" / "data" / "key_rules_golden.json"))
    g.add_argument("--cases", type=int, default=30, help="cases per rule")
    g.add_argument("--ckpt-root", default=str(REPO / "ckpts"), help="adds one real-header case per component when present")
    g.set_defaults(fn=cmd_golden)

    m = sub.add_parser("manifest")
    m.add_argument("--ckpt-root", default=str(REPO / "ckpts"))
    m.add_argument("--out")
    m.add_argument("--file-digest", action="store_true", help="also hash every whole file (reads all of it)")
    m.set_defaults(fn=cmd_manifest)

    s = sub.add_parser("samples")
    s.add_argument("--out", default=str(REPO / "native" / "tests" / "data" / "real_tensor_samples.json"))
    s.add_argument("--ckpt-root", default=str(REPO / "ckpts"))
    s.add_argument("--per-file", type=int, default=10, help="random tensors per file, on top of first/last/largest")
    s.set_defaults(fn=cmd_samples)

    c = sub.add_parser("check")
    c.add_argument("manifest")
    c.add_argument("--ckpt-root", default=str(REPO / "ckpts"))
    c.add_argument("--file-digest", action="store_true", help="also recompute file_sha256 where the manifest has one")
    c.set_defaults(fn=cmd_check)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())

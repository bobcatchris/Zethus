#!/usr/bin/env python3
"""The native core's first FastH3 model call held against the engine's own, tensor by tensor.

Inputs
  --legacy   the file the Python engine's probe wrote (native/tools/h3_legacy_probe.py, retired with that engine on 2026-12-20:
             its forward on the anchor job, one call);
  --native   the directory the core wrote with ZETHUS_H3_TAPS (gateway_session/h3_session.ps1 -Taps ... -CancelAfterSteps 1),
             both on the same staged inputs (-ReuseText Temp\\ipc_staging\\h3-e2e is how the native side reads the legacy's text).

For every tensor both sides have, the relative L2 distance, the cosine and the standard-deviation ratio, per row group (the text rows, the
audio rows, the video rows) for the hidden state. Reading it:
  * a single bf16 rounding of the engine's own value is about 2e-3 relative; two correct bf16 implementations of one block differ by a few
    times that, and the difference grows slowly with depth;
  * a jump of an order of magnitude between two neighbouring blocks (or already at the embeddings) is a real difference of semantics at
    that place, and the tensors that jump names where to look;
  * the video rows of a sparse (VSA) block differ more than the text and audio rows, which attend densely: that is the sparse attention's
    selection and gate, the part the native core has no engine golden for.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[2]


def load(path: Path, key: str | None = None) -> torch.Tensor:
    with safe_open(str(path), framework="pt", device="cpu") as reader:
        return reader.get_tensor(key if key is not None else next(iter(reader.keys())))


def stats(a: torch.Tensor, b: torch.Tensor) -> dict:
    a = a.double()
    b = b.double()
    difference = a - b
    reference = float(b.norm())
    return {"rel_l2": float(difference.norm()) / reference if reference else float("nan"),
            "cos": float((a * b).sum() / (a.norm() * b.norm())) if reference and float(a.norm()) else float("nan"),
            "std_ratio": float(a.std()) / float(b.std()) if float(b.std()) else float("nan"),
            "max_abs": float(difference.abs().max()), "ref_max": float(b.abs().max())}


def fmt(entry: dict) -> str:
    return f"rel {entry['rel_l2']:.3e}  cos {entry['cos']:.5f}  std {entry['std_ratio']:.4f}  maxabs {entry['max_abs']:.3g}/{entry['ref_max']:.3g}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--legacy", default=str(ROOT / "Temp" / "golden" / "h3_fasth3_step0_legacy.safetensors"))
    parser.add_argument("--native", default=str(ROOT / "Temp" / "golden" / "taps_native"))
    parser.add_argument("--json", default="", help="also write the numbers here")
    args = parser.parse_args()
    legacy_path, taps = Path(args.legacy), Path(args.native)

    with safe_open(str(legacy_path), framework="pt", device="cpu") as reader:
        legacy_keys = set(reader.keys())
        notes = json.loads((reader.metadata() or {}).get("probe", "{}"))
    print(f"legacy: {legacy_path}  ({len(legacy_keys)} tensors; recorded in {notes.get('seconds')} s)")
    print(f"native: {taps}  ({len(list(taps.glob('*.safetensors')))} files)")

    text_rows = int(notes["text_embeds_shape"][0])
    hidden_width = int(notes["text_embeds_shape"][1])
    audio_rows = int(notes["audio_x_shape"][-1]) * 2
    report: dict = {"rows": {}, "blocks": {}}

    def native_tensor(name: str) -> torch.Tensor | None:
        path = taps / f"{name}.safetensors"
        return load(path, name).float() if path.exists() else None

    # ---- what goes in
    print("\n== the inputs of the call ==")
    pairs = [("text_embeds", "in.text_embeds", (text_rows, hidden_width)), ("time_embedding", "time_embedding", None),
             ("video_embeds", "video_embeds", (-1, hidden_width)), ("audio_embeds", "audio_embeds", (-1, hidden_width))]
    for native_name, legacy_name, shape in pairs:
        native = native_tensor(native_name)
        if native is None or legacy_name not in legacy_keys:
            print(f"  {native_name:16s} (missing on one side)")
            continue
        legacy = load(legacy_path, legacy_name).float()
        if shape is not None:
            native, legacy = native.reshape(shape), legacy.reshape(shape)
        else:
            native, legacy = native.reshape(-1), legacy.reshape(-1)
        if native.numel() != legacy.numel():
            print(f"  {native_name:16s} sizes differ: native {native.numel()}, legacy {legacy.numel()}")
            continue
        entry = stats(native.reshape(-1), legacy.reshape(-1))
        report["rows"][native_name] = entry
        print(f"  {native_name:16s} {fmt(entry)}")

    # ---- the hidden state, block by block, by row group
    print("\n== the hidden state: native taps vs the engine, relative L2 (cosine) by row group ==")
    print(f"  {'tensor':12s} {'text':>18s} {'audio':>18s} {'video':>18s} {'all':>18s}")
    names = ["hidden"] + sorted((key for key in legacy_keys if key.startswith("block.")), key=lambda key: int(key.split(".")[1]))
    for name in names:
        native = native_tensor(name)
        if native is None:
            continue
        legacy = load(legacy_path, name).float()
        if native.numel() != legacy.numel():
            print(f"  {name:12s} sizes differ: native {native.numel()}, legacy {legacy.numel()}")
            continue
        native, legacy = native.reshape(-1, hidden_width), legacy.reshape(-1, hidden_width)
        tokens = legacy.shape[0]
        groups = {"text": slice(0, text_rows), "audio": slice(text_rows, text_rows + audio_rows),
                  "video": slice(text_rows + audio_rows, tokens), "all": slice(0, tokens)}
        cells, entry = [], {}
        for group, rows in groups.items():
            entry[group] = stats(native[rows], legacy[rows])
            cells.append(f"{entry[group]['rel_l2']:.2e} ({entry[group]['cos']:.4f})")
        report["blocks"][name] = entry
        print(f"  {name:12s} " + " ".join(f"{cell:>18s}" for cell in cells))

    # ---- what comes out
    print("\n== the heads' rows ==")
    for name in ("video_rows", "audio_rows"):
        native = native_tensor(name)
        if native is None or name not in legacy_keys:
            print(f"  {name:12s} (missing on one side)")
            continue
        legacy = load(legacy_path, name).float()
        if native.numel() != legacy.numel():
            print(f"  {name:12s} sizes differ: native {native.numel()}, legacy {legacy.numel()}")
            continue
        entry = stats(native.reshape(-1), legacy.reshape(-1))
        report["rows"][name] = entry
        print(f"  {name:12s} {fmt(entry)}")

    selection = sorted(key for key in legacy_keys if key.startswith("vsa_top."))
    if selection:
        sample = load(legacy_path, selection[0])
        print(f"\nthe engine's VSA selection is recorded for {len(selection)} head chunks, e.g. {selection[0]}: {tuple(sample.shape)} {sample.dtype}")

    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

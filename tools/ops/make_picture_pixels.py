#!/usr/bin/env python3
"""Prepare a picture as the core's picture stage takes it (IPC 1.7): both stages' pixels in one safetensors file. Torch-free (Pillow and numpy).

The file is what the gateway stages for a job's start or end picture (``first_frame_pixels`` / ``end_frame_pixels``) and what the direct-drive harness reads
(``ZETHUS_TEST_LTX_FIRST_FRAME_PIXELS`` / ``ZETHUS_TEST_LTX_END_FRAME_PIXELS``): float32 ``stage_1`` [1, h/2, w/2, 3] and ``stage_2`` [1, h, w, 3], channels last, values
v / 127.5 - 1. It is made by the gateway's own module (``backend/app/engine/picture_pixels.py``), so a run driven by hand is conditioned on exactly what a gateway job would be.

usage: make_picture_pixels.py PICTURE --size WIDTHxHEIGHT --out FILE [--last]

  PICTURE  a file Pillow opens (a phone's orientation tag is honoured; any mode is converted to RGB)
  --size   the size the clip is rendered at, a multiple of 64 on both sides
  --out    the file to write
  --last   prepare it as an END picture (the engine's guide resize for the half-size stage) and not as a start picture (its Lanczos one)

Prints one JSON line: the file's path, digest and size, the tensors' shapes, the picture's own size and the milliseconds each part took.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare a picture as pixels for the core's picture stage (IPC 1.7).")
    parser.add_argument("picture", help="the picture file")
    parser.add_argument("--size", required=True, help="the served size, WIDTHxHEIGHT, a multiple of 64 on both sides")
    parser.add_argument("--out", required=True, help="the safetensors file to write")
    parser.add_argument("--last", action="store_true", help="prepare it as an end picture (the guide's resize), not as a start picture")
    args = parser.parse_args(argv)
    match = re.fullmatch(r"(\d+)x(\d+)", args.size.strip().lower())
    if not match:
        print(f"--size must be WIDTHxHEIGHT, got {args.size!r}", file=sys.stderr)
        return 2
    width, height = int(match.group(1)), int(match.group(2))
    from app.engine import picture_pixels                                # noqa: PLC0415  (torch-free)
    try:
        data = Path(args.picture).read_bytes()
    except OSError as exc:
        print(f"cannot read {args.picture}: {exc}", file=sys.stderr)
        return 2
    try:
        prepared = picture_pixels.prepare_picture_pixels(data, width, height, last=args.last)
    except (ValueError, OSError) as exc:
        print(f"cannot prepare {args.picture} at {width}x{height}: {exc}", file=sys.stderr)
        return 2
    written = picture_pixels.write_picture_pixels(args.out, prepared)
    print(json.dumps({"path": written["path"], "sha256": written["sha256"], "bytes": written["bytes"], "role": "end" if args.last else "start",
                      "shapes": {name: written["header"][name]["shape"] for name in picture_pixels.STAGES}, "picture_size": prepared["picture_size"],
                      "served_size": [width, height], "prepare_ms": prepared["prepare_ms"], "recipe": picture_pixels.RECIPE_VERSION}))
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""The fixture that ties the gateway's pixel file to the core's reader: a tiny pixels file written by the gateway's own writer.

A job's start or end picture reaches the core's own video VAE encoder as a safetensors file (IPC 1.7): float32 ``stage_1`` [1, h/2, w/2, 3] and ``stage_2``
[1, h, w, 3], channels last, values level / 127.5 - 1. ``backend/app/engine/picture_pixels.write_picture_pixels`` writes it; ``read_staged_pixels``
(native/core/include/zethus/core/ltx25_picture_stage.hpp) reads it. Each side has its own tests, and the core's tests write their files with the core's
own helper, so nothing but this file says that the two agree on the bytes: the header's key order and offsets, the dtype name, the axis order, the row-major
layout. This tool makes one 4 x 6 picture whose pixel at (y, x, channel) is a level the formulas below give, through the gateway's writer and nothing else; the
core's test (ltx25_picture_stage_test, "a pixels file the gateway's own writer made...") reads it and checks every value against the same formulas; the gateway's
probe (tools/ops/probe_core_pictures.py) checks that the writer still makes this file byte for byte. A change of either side that moves the bytes fails one of
the two.

    stage_1 [1, 2, 3, 3]   level = (53 * y + 29 * x + 101 * channel + 7) % 256
    stage_2 [1, 4, 6, 3]   level = (37 * y + 11 * x +  83 * channel)     % 256        value = float32(level) / float32(127.5) - float32(1)

usage: python native/tools/picture_pixels_golden.py [--check]
  (no flag)  write native/tests/data/picture_pixels_gateway.safetensors
  --check    make the file in a scratch folder and compare it with the committed one; exit 1 if they differ, or the committed one is missing

Torch-free (numpy and the gateway's module).
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

FIXTURE = ROOT / "native" / "tests" / "data" / "picture_pixels_gateway.safetensors"
HEIGHT = 4
WIDTH = 6


def level_1(y: int, x: int, c: int) -> int:
    return (53 * y + 29 * x + 101 * c + 7) % 256


def level_2(y: int, x: int, c: int) -> int:
    return (37 * y + 11 * x + 83 * c) % 256


def pixels():
    import numpy as np                                                   # noqa: PLC0415

    def stage(rows: int, cols: int, level) -> "np.ndarray":
        levels = np.array([[[level(y, x, c) for c in range(3)] for x in range(cols)] for y in range(rows)], dtype=np.float32)
        return (levels / np.float32(127.5) - np.float32(1.0)).astype(np.float32)[None]

    return {"stage_1": stage(HEIGHT // 2, WIDTH // 2, level_1), "stage_2": stage(HEIGHT, WIDTH, level_2)}


def write(path: Path) -> dict:
    from app.engine import picture_pixels                                # noqa: PLC0415
    return picture_pixels.write_picture_pixels(str(path), pixels())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true", help="compare what the writer makes now with the committed file")
    args = parser.parse_args(argv)
    if not args.check:
        written = write(FIXTURE)
        print(f"wrote {FIXTURE} ({written['bytes']} bytes, sha256 {written['sha256']})")
        return 0
    with tempfile.TemporaryDirectory() as scratch:
        made = Path(scratch) / FIXTURE.name
        write(made)
        if not FIXTURE.is_file():
            print(f"{FIXTURE} is missing; run this tool without --check", file=sys.stderr)
            return 1
        if made.read_bytes() != FIXTURE.read_bytes():
            print(f"the gateway's writer no longer makes {FIXTURE.name} byte for byte: if the pixel file's layout changed on purpose, the core's reader and its test "
                  f"change with it, then run this tool without --check", file=sys.stderr)
            return 1
    print(f"{FIXTURE.name} is what the gateway's writer makes")
    return 0


if __name__ == "__main__":
    sys.exit(main())

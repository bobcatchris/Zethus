"""Decode the mask of the newest request the UI stub gateway received, and report what it holds.

The mask editor (Z-012) exports a PNG: white = repaint, black = keep. After a run against the stub
(tools/ops/ui_stub_gateway.py, port 31110 by default) this shows what the gateway was actually sent:
size, mode, how much is painted, and optional probes of single pixels or profiles across a soft edge.

    python tools/ops/inspect_mask_request.py [--port 31110] [--out outputs/receipts/ui/mask.png]
        [--at X,Y ...]            pixel values at picture coordinates
        [--column X Y0 Y1 STEP]   a vertical profile (shows a soft edge)

Never imports torch; touches no GPU.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image


def newest_mask(port: int) -> tuple[dict, bytes]:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/__stub/requests", timeout=10) as reply:
        requests = json.loads(reply.read())
    for request in reversed(requests):
        data = request.get("mask_png")
        if data:
            head, _, body = data.partition(",")
            if not head.startswith("data:image/png;base64"):
                raise SystemExit(f"mask_png is not a PNG data URL: {head[:40]!r}")
            return request, base64.b64decode(body)
    raise SystemExit("the stub has received no request with a mask_png")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=31110)
    parser.add_argument("--out", type=Path, help="save the decoded mask here")
    parser.add_argument("--at", action="append", default=[], help="X,Y picture coordinate to read")
    parser.add_argument("--column", nargs=4, type=float, metavar=("X", "Y0", "Y1", "STEP"), help="vertical profile")
    args = parser.parse_args()

    request, raw = newest_mask(args.port)
    mask = Image.open(io.BytesIO(raw))
    mask.load()
    pixels = np.asarray(mask.convert("RGBA"))
    red, alpha = pixels[..., 0].astype(int), pixels[..., 3]

    print(f"job            {request.get('job_id')}  model {request.get('model_id')}")
    print(f"base image     {str(request.get('base_image_url'))[:100]}")
    print(f"mask_png       {len(raw):,} bytes   {mask.format} {mask.size[0]}x{mask.size[1]} mode {mask.mode}")
    print(f"opaque         {bool((alpha == 255).all())}   (alpha min {int(alpha.min())})")
    print(f"grey (R=G=B)   {bool((pixels[..., 0] == pixels[..., 1]).all() and (pixels[..., 1] == pixels[..., 2]).all())}")
    print(f"value range    {int(red.min())} .. {int(red.max())}")
    painted = float((red > 127).mean())
    soft = float(((red > 8) & (red < 247)).mean())
    print(f"painted        {painted * 100:.2f} % of the picture (value > 127)")
    print(f"soft edge      {soft * 100:.2f} % of the pixels are neither black nor white")

    height, width = red.shape
    for spec in args.at:
        x, y = (float(v) for v in spec.split(","))
        xi, yi = min(width - 1, max(0, round(x))), min(height - 1, max(0, round(y)))
        print(f"at ({x:g},{y:g})   {int(red[yi, xi])}")
    if args.column:
        x, y0, y1, step = args.column
        xi = min(width - 1, max(0, round(x)))
        ys = np.arange(y0, y1 + 0.001, step)
        values = [int(red[min(height - 1, max(0, round(y))), xi]) for y in ys]
        print(f"column x={x:g}:  " + "  ".join(f"{int(y)}:{v}" for y, v in zip(ys, values)))

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_bytes(raw)
        print(f"saved          {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

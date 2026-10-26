"""Fetch the fast 4x upscaler's weights and store them in the weight store as safetensors.

The published file is a pickled ``.pth`` (neosr checkpoint). Pickles can run code on load, so this tool:

  1. downloads the file once into ``Temp/downloads/mosr`` and refuses it unless its SHA-256 equals the
     digest pinned below (the digest was checked against a second host);
  2. reads it with ``torch.load(..., weights_only=True)``, which cannot execute anything;
  3. checks the tensors against the network in ``app.engine.mosr`` (names and shapes, strict);
  4. writes ``ckpts/upscalers/4xNomos2_hq_mosr.safetensors`` with the licence and source in the metadata.

The weights are 4xNomos2_hq_mosr by Philip Hofmann, CC BY 4.0: credit the author and state the changes
(here: the container format only, the tensors are copied unchanged). See ``ckpts/README.md``.

    python tools/ops/fetch_mosr.py [--force]
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

SOURCE_URL = "https://github.com/Phhofm/models/releases/download/4xNomos2_hq_mosr/4xNomos2_hq_mosr.pth"
SOURCE_SHA256 = "c60dbfc7e6f7d27e03517d1bec3f3cbd16e8cd4288eefd1358952f73f8497ddc"

TEMP = ROOT / "Temp"
DOWNLOAD = TEMP / "downloads" / "mosr" / "4xNomos2_hq_mosr.pth"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download() -> Path:
    if DOWNLOAD.is_file() and sha256(DOWNLOAD) == SOURCE_SHA256:
        print(f"cached      {DOWNLOAD}")
        return DOWNLOAD
    DOWNLOAD.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {SOURCE_URL}")
    part = DOWNLOAD.with_suffix(".part")
    request = urllib.request.Request(SOURCE_URL, headers={"User-Agent": "zethus-fetch"})
    with urllib.request.urlopen(request, timeout=120) as response, open(part, "wb") as out:
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
    got = sha256(part)
    if got != SOURCE_SHA256:
        part.unlink(missing_ok=True)
        raise SystemExit(f"refusing the download: SHA-256 {got} is not the pinned {SOURCE_SHA256}")
    os.replace(part, DOWNLOAD)
    return DOWNLOAD


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="write the safetensors file even if it exists")
    args = parser.parse_args()

    # the weight store; everything this tool writes besides it stays under Temp/
    from app import config
    from app.engine import mosr
    out_dir = config.CKPTS_DIR / "upscalers"
    out_path = out_dir / mosr.WEIGHTS_FILE
    if out_path.is_file() and not args.force:
        print(f"already in the weight store: {out_path} ({out_path.stat().st_size:,} bytes)")
        return 0

    import torch
    from safetensors.torch import save_file

    pth = download()
    blob = torch.load(pth, map_location="cpu", weights_only=True)
    tensors = blob["params"] if "params" in blob else blob
    reference = mosr.build_network().state_dict()
    missing, surplus = sorted(set(reference) - set(tensors)), sorted(set(tensors) - set(reference))
    wrong = [k for k in reference if k in tensors and tuple(reference[k].shape) != tuple(tensors[k].shape)]
    if missing or surplus or wrong:
        raise SystemExit(f"the weights do not fit the network: missing={missing[:4]} surplus={surplus[:4]} shape={wrong[:4]}")

    tensors = {k: v.detach().to(torch.float32).contiguous() for k, v in tensors.items()}
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out_path), metadata={
        "name": mosr.MODEL_NAME,
        "author": mosr.MODEL_AUTHOR,
        "license": "CC-BY-4.0",
        "source": SOURCE_URL,
        "source_sha256": SOURCE_SHA256,
        "architecture": "MoSR (neosr, Apache-2.0)",
        "scale": str(mosr.SCALE),
        "changes": "container converted from pickled .pth to safetensors; tensors unchanged",
    })
    count = sum(v.numel() for v in tensors.values())
    print(f"wrote       {out_path} ({out_path.stat().st_size:,} bytes, {len(tensors)} tensors, {count:,} parameters)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

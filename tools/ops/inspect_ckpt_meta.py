"""Header-only inspection of safetensors checkpoints: embedded config presence and tensor dtypes.

Reads only the JSON header (never the tensor data), so it is safe to run next to a live
generation and does not touch the GPU.

    python tools/ops/inspect_ckpt_meta.py <file-or-stem> [<file-or-stem> ...]
"""
import json
import struct
import sys
from collections import Counter
from pathlib import Path

ROOTS = (Path(r"S:\Zethus\ckpts"), Path(r"G:\1ai\Wan2GP\ckpts"))


def find(spec: str) -> Path | None:
    candidate = Path(spec)
    if candidate.is_file():
        return candidate
    for root in ROOTS:
        for hit in root.rglob(spec if spec.endswith(".safetensors") else spec + ".safetensors"):
            if hit.is_file():
                return hit
    return None


def read_header(path: Path) -> dict:
    with open(path, "rb") as fh:
        (size,) = struct.unpack("<Q", fh.read(8))
        return json.loads(fh.read(size))


def main(argv: list[str]) -> int:
    for spec in argv:
        path = find(spec)
        if path is None:
            print(f"{spec}: NOT FOUND")
            continue
        header = read_header(path)
        meta = header.pop("__metadata__", None) or {}
        dtypes = Counter(info.get("dtype") for info in header.values())
        has_config = "config" in meta
        cfg_keys = ""
        if has_config:
            try:
                cfg = json.loads(meta["config"]) if isinstance(meta["config"], str) else meta["config"]
                cfg_keys = ",".join(sorted(cfg.keys())) if isinstance(cfg, dict) else type(cfg).__name__
            except Exception:
                cfg_keys = "unparseable"
        print(f"{path.name}\n    tensors={len(header)} dtypes={dict(dtypes)}\n    "
              f"metadata_keys={sorted(meta.keys())} embedded_config={has_config} {('config_keys=' + cfg_keys) if cfg_keys else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

"""Staged payloads for the hybrid text pre-stage (Z-110).

The gateway's hybrid route keeps the text encoder in the Python worker (it is
the one component the native core does not run yet) and hands the rest to
``zethus-core``. The encoder's hidden states therefore have to cross the
process boundary; they are staged as **safetensors**, which the core already
reads (Z-054), so no new container format exists.

A staged job directory holds:

    text_hidden_states.safetensors
    negative_text_hidden_states.safetensors   (when the job has a negative prompt)
    manifest.json                             (shapes, dtypes, source prompt, digests)

Torch-free: numpy only, and only inside the functions that need it.
"""
from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

# safetensors dtype tag -> (numpy dtype name, item size)
_DTYPES = {"F32": ("<f4", 4), "BF16": ("<u2", 2), "F16": ("<f2", 2), "I64": ("<i8", 8),
           "I32": ("<i4", 4), "I16": ("<i2", 2), "I8": ("i1", 1), "U8": ("u1", 1)}


def write_safetensors(path: str | Path, tensors: dict, *, dtype: str = "F32") -> dict:
    """Write ``{name: array-like}`` as one safetensors file; returns the header it wrote.

    Minimal by design: contiguous little-endian data, alphabetical tensor order, no
    alignment padding beyond the header's own 8-byte length prefix. The reader below
    and the core's reader both accept it; nothing else is claimed."""
    import numpy as np

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np_dtype, item = _DTYPES[dtype]
    header: dict = {}
    payloads: list[bytes] = []
    offset = 0
    for name in sorted(tensors):
        array = np.ascontiguousarray(np.asarray(tensors[name], dtype=np_dtype))
        raw = array.tobytes()
        header[name] = {"dtype": dtype, "shape": list(array.shape),
                        "data_offsets": [offset, offset + len(raw)]}
        payloads.append(raw)
        offset += len(raw)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    blob = struct.pack("<Q", len(header_bytes)) + header_bytes + b"".join(payloads)
    path.write_bytes(blob)
    return {"path": str(path), "header": header, "bytes": len(blob),
            "sha256": hashlib.sha256(blob).hexdigest()}


def read_safetensors_header(path: str | Path) -> tuple[dict, int]:
    """(header, data_start). Raises ValueError on a malformed or truncated file."""
    with open(path, "rb") as fh:
        prefix = fh.read(8)
        if len(prefix) != 8:
            raise ValueError("staged file is shorter than its 8-byte header length")
        (header_len,) = struct.unpack("<Q", prefix)
        if header_len == 0 or header_len > 100 * 1024 * 1024:
            raise ValueError(f"implausible header length {header_len}")
        header_bytes = fh.read(header_len)
        if len(header_bytes) != header_len:
            raise ValueError("staged file is truncated inside its header")
        header = json.loads(header_bytes)
        # the data region must actually be there: a short file would otherwise parse and
        # hand the core a partial tensor (this file feeds a C++ reader, so validate here)
        declared_end = max((entry["data_offsets"][1] for entry in header.values()), default=0)
        data_start = 8 + header_len
        fh.seek(0, 2)
        actual = fh.tell()
        if actual < data_start + declared_end:
            raise ValueError(f"staged file is truncated: {actual - data_start} data bytes "
                             f"present, {declared_end} declared")
        return header, data_start


def read_safetensors(path: str | Path, names: list[str] | None = None) -> dict:
    """Decode a staged file into numpy arrays (test/verification use)."""
    import numpy as np

    header, data_start = read_safetensors_header(path)
    blob = Path(path).read_bytes()
    out = {}
    for name, entry in header.items():
        if names is not None and name not in names:
            continue
        np_dtype, _item = _DTYPES[entry["dtype"]]
        start, end = entry["data_offsets"]
        out[name] = np.frombuffer(blob[data_start + start:data_start + end],
                                  dtype=np_dtype).reshape(entry["shape"])
    return out


def stage_dir(root: Path, job_id: str) -> Path:
    """The per-job staging directory under the workspace Temp tree (rule 2: never C:)."""
    return Path(root) / "Temp" / "ipc_staging" / job_id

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


def stage_root(root: Path) -> Path:
    """The one directory every job's staging lives under (rule 2: never C:)."""
    return Path(root) / "Temp" / "ipc_staging"


def stage_dir(root: Path, job_id: str) -> Path:
    """The per-job staging directory under the workspace Temp tree (rule 2: never C:)."""
    return stage_root(root) / job_id


def keep_requested() -> bool:
    """ZETHUS_KEEP_H3_STAGING is a diagnostic override, not a setting: it keeps a finished
    job's staging directory (the core's output latents are among its files) so an offline
    comparison can read it. The H3 post-stage and the dispatch's own release both ask here."""
    import os
    return os.environ.get("ZETHUS_KEEP_H3_STAGING", "").strip().lower() in ("1", "true", "yes")


def _plain_name(name: str) -> bool:
    """One directory name and nothing that can walk out of the staging root."""
    return (bool(name) and name not in (".", "..") and "\x00" not in name
            and not any(char in name for char in "/\\:"))


def _tree_facts(directory: Path) -> dict:
    """What a directory holds: files, bytes, the newest mtime, and the bytes that removing
    it would really free. The text cache keeps a hard link to the staged text, so a file
    with another link frees nothing (``freed_bytes`` counts link count 1 only)."""
    import os
    files = total = freed = 0
    newest = 0.0
    try:
        newest = os.lstat(directory).st_mtime
    except OSError:
        pass
    for where, _dirs, names in os.walk(directory):
        for name in names:
            try:
                seen = os.lstat(os.path.join(where, name))
            except OSError:
                continue
            files += 1
            total += seen.st_size
            newest = max(newest, seen.st_mtime)
            if seen.st_nlink <= 1:
                freed += seen.st_size
    return {"files": files, "bytes": total, "freed_bytes": freed, "newest_mtime": newest}


def _remove_tree(directory: Path) -> bool:
    """rmtree with a short backoff: Windows real-time scanning holds a just-written file
    open for a moment, and the first attempt can leave it behind. True when nothing is left."""
    import shutil
    import time
    for attempt in range(4):
        shutil.rmtree(directory, ignore_errors=True)
        if not directory.exists():
            return True
        time.sleep(0.05 * (attempt + 1))
    return not directory.exists()


def remove_stage_dir(root: Path, job_id: str) -> dict:
    """Remove one job's staging directory and say what that freed (Z-241).

    ``{}`` when the job staged nothing (a legacy or native job never makes one). A job id
    that is not one plain directory name is refused, so no id can reach outside
    ``Temp/ipc_staging``. Only the directory entries go: the text cache's other hard link
    to a staged file keeps its bytes, which is why ``freed_bytes`` is not ``bytes``."""
    name = str(job_id)
    if not _plain_name(name):
        return {"refused": f"job id {name!r} is not one plain directory name"}
    directory = stage_root(root) / name
    if directory.is_symlink() or not directory.is_dir():
        return {}
    seen = _tree_facts(directory)
    removed = _remove_tree(directory)
    return {"dir": str(directory), "files": seen["files"], "bytes": seen["bytes"],
            "freed_bytes": seen["freed_bytes"] if removed else 0, "removed": removed}


def sweep_stale(root: Path, *, prefix: str, max_age_s: float = 86400.0, keep=(),
                now: float | None = None, dry_run: bool = False) -> dict:
    """The janitor (Z-241): remove the gateway's own job directories nothing has touched
    for ``max_age_s``, the ones a failed worker never got to release.

    Only names that start with ``prefix`` (``config.JOB_ID_PREFIX``) are candidates. The
    native sessions' hand-named reference states (``h3-e2e``, ``z148-*``) and any loose
    file stay however old they are, and so does a job id in ``keep`` (a job running now).
    Age is the newest mtime of the directory or anything in it, so a cache hit's linked
    file, which carries the cache entry's old mtime, never ages its fresh directory.
    ``dry_run`` reports what would go and removes nothing."""
    import os
    import time
    now = time.time() if now is None else now
    keep = {str(name) for name in keep}
    out = {"scanned": 0, "removed": [], "freed_bytes": 0, "kept_young": 0, "kept_other": 0,
           "failed": [], "dry_run": bool(dry_run)}
    try:
        entries = sorted(os.scandir(stage_root(root)), key=lambda entry: entry.name)
    except OSError:
        return out                                   # nothing was ever staged here
    for entry in entries:
        try:
            if entry.is_symlink() or not entry.is_dir():
                continue
        except OSError:
            continue
        out["scanned"] += 1
        if not entry.name.startswith(prefix) or entry.name in keep:
            out["kept_other"] += 1
            continue
        seen = _tree_facts(Path(entry.path))
        age = now - seen["newest_mtime"]
        if age < max_age_s:
            out["kept_young"] += 1
            continue
        gone = dry_run or _remove_tree(Path(entry.path))
        if not gone:
            out["failed"].append(entry.name)
            continue
        out["removed"].append({"name": entry.name, "files": seen["files"], "bytes": seen["bytes"],
                               "freed_bytes": seen["freed_bytes"], "age_h": round(age / 3600.0, 1)})
        out["freed_bytes"] += seen["freed_bytes"]
    return out

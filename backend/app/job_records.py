"""A small durable record of finished jobs, so a restart does not lose them (Z-305).

`state.hub.job_status` is an in-memory dict: a gateway restart drops every record, and
`GET /api/v1/jobs/{job_id}` then answers 404 for a job that finished an hour ago - the same answer
it gives for an id that never existed. The UI's sentence was made honest tonight (Z-300, "the
gateway has no record of this job"); this is the record that lets it say more.

Deliberately small and torch-free: one JSON file per terminal job under `Temp/job_records` (S:,
never C: - AGENTS.md rule 2), written atomically, pruned to the newest `KEEP` by mtime. It holds
what a re-attach needs - the terminal status, the outputs and the error - and nothing that a job's
own receipt already owns.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from . import config

STORE_DIR: Path = config.WORKSPACE_ROOT / "Temp" / "job_records"
KEEP = 64                     # newest terminal records kept; a restart question is about recent work
TERMINAL = ("completed", "cancelled", "failed", "rejected")


def _path(job_id: str) -> Path:
    safe = "".join(c for c in str(job_id) if c.isalnum() or c in "-_")
    return STORE_DIR / f"{safe}.json"


def record_terminal(record: dict) -> None:
    """Persist one terminal job record. Never raises: bookkeeping must not fail a job."""
    try:
        job_id = record.get("job_id")
        if not job_id or record.get("status") not in TERMINAL:
            return
        STORE_DIR.mkdir(parents=True, exist_ok=True)
        path = _path(job_id)
        tmp = path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump({"job_id": job_id, **{k: v for k, v in record.items() if k != "job_id"},
                       "recorded_at": round(time.time(), 3)}, fh)
        os.replace(tmp, path)
        _prune()
    except Exception:
        pass


def recall(job_id: str) -> dict | None:
    """The recorded terminal job, or None. A read that fails is None, never an exception."""
    if not job_id:
        return None
    try:
        with open(_path(job_id), "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) and data.get("status") in TERMINAL else None
    except (OSError, ValueError):
        return None


def _prune() -> None:
    try:
        files = sorted(STORE_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        for old in files[KEEP:]:
            old.unlink(missing_ok=True)
    except OSError:
        pass

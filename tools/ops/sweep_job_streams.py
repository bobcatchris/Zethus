"""Z-334 sweep: delete a finished job's raw streams once its clip exists.

Argon msg-151 section 6 (2026-11-02): everything older than 6 hours whose
directory holds a finished clip, nothing younger, the clips themselves
untouched. QA writes the manifest (job id, file, bytes) to Temp/ BEFORE
deleting, posts S: before and after, and runs it only after Cursor's close
letter so a window's disk stays quiet. A lane that needs a named job's frames
says so by job id; pass --keep <job-id> (repeatable) to spare them.

Default is a dry run: the manifest is written and the totals printed, nothing
is removed. Exit 0 always on a dry run; with --delete, exit 1 if the manifest
could not be written (never delete without the manifest on disk first).
"""
from __future__ import annotations

import argparse
import csv
import shutil
import sys
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STREAM_NAMES = ("frames.rgb24", "audio.s16le")
AGE_HOURS = 6.0


def completed_job_ids(receipts_root: Path) -> set[str]:
    """Job ids some receipt on disk records as completed.

    "Finished" is evidenced by a receipt, not by a clip beside the streams:
    job directories hold only the streams and the latents (the muxed clip
    lands in outputs/videos under a content hash), so the receipt's
    "outcome": "job_completed" is the completion record. A job with no
    completed receipt - failed, cancelled, or a test fixture - keeps its
    streams.
    """
    done: set[str] = set()
    marker = '"outcome": "job_completed"'
    import re
    job_re = re.compile(r'"job_id":\s*"([^"]+)"')
    for f in receipts_root.glob("*.json"):
        try:
            text = f.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if marker in text:
            done.update(job_re.findall(text))
    return done


def candidates(jobs_root: Path, keep: set[str], now: datetime, finished: set[str]) -> list[dict]:
    cutoff = now - timedelta(hours=AGE_HOURS)
    rows: list[dict] = []
    for job_dir in sorted(p for p in jobs_root.iterdir() if p.is_dir()):
        if job_dir.name in keep or job_dir.name not in finished:
            continue
        for name in STREAM_NAMES:
            f = job_dir / name
            if not f.is_file():
                continue
            mtime = datetime.fromtimestamp(f.stat().st_mtime)
            if mtime < cutoff:
                rows.append({"job_id": job_dir.name, "file": str(f), "bytes": f.stat().st_size,
                             "mtime": mtime.isoformat(timespec="seconds")})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--jobs-root", type=Path, default=ROOT / "outputs" / "jobs")
    ap.add_argument("--keep", action="append", default=[], help="job id to spare (repeatable)")
    ap.add_argument("--delete", action="store_true", help="actually delete (default: dry run)")
    args = ap.parse_args()

    now = datetime.now()
    free_before = shutil.disk_usage("S:\\").free
    rows = candidates(args.jobs_root, set(args.keep), now,
                      completed_job_ids(ROOT / "outputs" / "receipts"))
    total = sum(r["bytes"] for r in rows)

    manifest = ROOT / "Temp" / f"z334_sweep_{now:%Y%m%d-%H%M%S}_manifest.csv"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with manifest.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=("job_id", "file", "bytes", "mtime"))
            w.writeheader()
            w.writerows(rows)
    except OSError as exc:
        print(f"REFUSED: manifest not written ({exc}); nothing deleted")
        return 1

    deleted = 0
    if args.delete:
        for r in rows:
            Path(r["file"]).unlink(missing_ok=True)
            deleted += 1
    free_after = shutil.disk_usage("S:\\").free
    mode = "DELETED" if args.delete else "DRY RUN (nothing removed)"
    print(f"{mode}: {len(rows)} stream files, {total / 1e6:.1f} MB, older than {AGE_HOURS:g} h "
          f"with a finished clip; kept jobs spared: {sorted(args.keep) or 'none'}")
    print(f"manifest: {manifest}")
    print(f"S: free before {free_before / 1e9:.2f} GB, after {free_after / 1e9:.2f} GB")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Z-283: one CPU-only reader, and the byte-equality proof for every consumer folded onto it.

The row's done-when, check by check:
  * the folded reader set is named in the sweep receipt - `run_probes.py` writes `reader` = `bytes_reader.describe()`;
  * every folded probe reads identical bytes through the shared reader as it did lane-local - this probe reads the
    real files each fold judges, both ways, compares the bytes and their sha256, and writes
    `outputs/receipts/<stamp>_z283_bytes_reader_equality.json` with one entry per fold;
  * the sweep stays lease-free and CPU-only - this probe starts no process, opens no gateway and takes no lease.

Run:  python tools/ops/probe_bytes_reader.py [--receipts-dir DIR] [--limit N]
Exit: 0 every fold reads the same bytes both ways; 1 a fold differs (a surviving difference is a failure, not a note).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import bytes_reader  # noqa: E402

CHECK_TOTAL = {"pass": 0, "fail": 0}
J_FOLDS: list[dict] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    CHECK_TOTAL["pass" if ok else "fail"] += 1
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))


def text_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def fold(consumer: str, function: str, shape: str, files: list[Path], lane, shared) -> None:
    """One fold's byte-equality record: every file read both ways, the digests compared."""
    rows = []
    for path in files:
        try:
            lane_value, shared_value = lane(path), shared(path)
        except (OSError, ValueError) as exc:
            rows.append({"file": str(path), "error": f"{type(exc).__name__}: {exc}", "equal": False})
            continue
        lane_text = lane_value if isinstance(lane_value, str) else json.dumps(lane_value, sort_keys=True)
        shared_text = shared_value if isinstance(shared_value, str) else json.dumps(shared_value, sort_keys=True)
        rows.append({"file": str(path), "lane_sha256": text_digest(lane_text), "shared_sha256": text_digest(shared_text),
                     "equal": lane_text == shared_text})
    equal = bool(rows) and all(row["equal"] for row in rows)
    if rows:
        J_FOLDS.append({"consumer": consumer, "function": function, "shape": shape, "files": len(rows),
                        "equal": equal, "rows": rows[:40]})
    check(f"fold {consumer} {function}: {shape}", equal,
          f"{len(rows)} file(s) read both ways" if rows else "no file of this shape in the tree to compare")
    if not rows:
        J_FOLDS.append({"consumer": consumer, "function": function, "shape": shape, "files": 0, "equal": None,
                        "note": "no file of this shape in the given tree - the fold is unproven here, not disproven"})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipts-dir", default=str(ROOT / "outputs" / "receipts"),
                        help="where the real receipts dumps live (default: this tree's outputs/receipts)")
    parser.add_argument("--limit", type=int, default=12, help="the most files per shape to compare (default 12)")
    args = parser.parse_args(argv)
    receipts = Path(args.receipts_dir)

    # the reader's own rules, on fixtures: a fold is only as good as the reader it folds onto
    check("the shared reader's own self-test is green", bytes_reader.main(["--self-test"]) == 0)

    # fold 1: the sweep's classify() reads every probe's source text (utf-8, errors=ignore)
    sources = sorted(HERE.glob("probe_*.py"))[: args.limit]
    fold("tools/ops/run_probes.py", "classify()", "probe source text (utf-8, errors=ignore)", sources,
         lambda p: p.read_text(encoding="utf-8", errors="ignore"), bytes_reader.read_source)

    # fold 2: receipts and plans read as JSON, strict utf-8 - json.loads(path.read_text(encoding="utf-8"))
    jsons = sorted(receipts.glob("*_land_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)[: args.limit]
    plan = ROOT / "tools" / "baselines" / "stat_suite_plan.json"
    if plan.is_file():
        jsons.append(plan)
    fold("receipts and plans (strict JSON)", "read_json()", "receipts and the suite plan", jsons,
         lambda p: json.loads(p.read_text(encoding="utf-8")), bytes_reader.read_json)

    # fold 3: captured stdout/stderr dumps (errors=replace) - the core's own log is the real one
    dumps = sorted(receipts.glob("*.log"), key=lambda p: p.stat().st_mtime, reverse=True)[: args.limit]
    fold("captured dumps", "read_dump()", "stdout/stderr logs (utf-8, errors=replace)", dumps,
         lambda p: p.read_text(encoding="utf-8", errors="replace"), lambda p: bytes_reader.read_dump(p)["text"])

    # fold 4: manifests and any other JSON the lanes inspect byte-wise - the digest must be the raw bytes'
    manifests = sorted((ROOT / "native" / "manifests").glob("*.json"))[: args.limit]
    fold("manifest and receipt bytes", "digest()", "raw bytes -> sha256", manifests,
         lambda p: bytes_reader.sha256_bytes(p.read_bytes()), bytes_reader.sha256_file)
    check("digest() sha256 equals hashlib over the same bytes",
          all(bytes_reader.digest(p)["sha256"] == hashlib.sha256(p.read_bytes()).hexdigest() for p in manifests),
          f"{len(manifests)} manifest(s)")

    described = bytes_reader.describe()
    check("the reader names every fold the sweep will publish",
          [f["consumer"] for f in described["folds"]] == [f["consumer"] for f in bytes_reader.FOLDS]
          and all(f.get("function") and f.get("reads") for f in described["folds"]),
          f"{len(described['folds'])} fold(s)")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = ROOT / "outputs" / "receipts" / f"{stamp}_z283_bytes_reader_equality.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "receipt": "zethus.bytes-reader-equality/1",
        "when": datetime.now().astimezone().isoformat(timespec="seconds"),
        "ticket": "Z-283",
        "reader": described,
        "receipts_dir": str(receipts),
        "folds": J_FOLDS,
        "verdict": "PASS" if CHECK_TOTAL["fail"] == 0 else "FAIL",
        "counts": dict(CHECK_TOTAL),
    }
    out.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print(f"\n{CHECK_TOTAL['pass']} PASS / {CHECK_TOTAL['fail']} FAIL")
    print(f"[receipt] {out}")
    return 0 if CHECK_TOTAL["fail"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

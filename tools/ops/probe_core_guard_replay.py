"""Z-333's fix probe: the guard's counter query answers real figures, and a real timeline breaches the guard.

CPU only, no card, no lease. Two halves, because the row's defect had two faces:

1. **The query.** `rocm_pacing._SHARED_QUERY` must not assign `$pid` (PowerShell's read-only automatic variable: the
   assignment fails, the name stays an Int32, the instance filter throws and the sums coerce to 0 - which is why the
   guard read 0.0 MB for every process from Z-089 to 2 November). It must, run for a process that is actually holding
   memory, return that memory: cross-checked against `gpu_lease.py`'s per-process rows, the same counter read another way.
2. **The replay.** A receipt's `core_vram` timeline, or a synthetic one, fed through the real `shared_accounting.CoreGuard`
   must reach BREACH within two successive readings after the crossing; the same timeline zeroed - the defect's output -
   must not, which is what makes the replay bite.

Usage: python tools/ops/probe_core_guard_replay.py [--receipt PATH]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"

PASS: list[str] = []
FAIL: list[str] = []


def check(label: str, ok: bool, detail: str = "") -> None:
    (PASS if ok else FAIL).append(label)
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + (f"  -- {detail}" if detail else ""))


def load(path: Path, name: str):
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def read_query(gl, pid: int, query: str) -> list[float] | None:
    """Run one counter query exactly as the worker runs it, for one pid."""
    text = query.replace("__PID__", f"pid_{pid}")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", text], capture_output=True, text=True, timeout=30)
        return [float(token) for token in out.stdout.split()[:3]]
    except Exception:                                            # noqa: BLE001
        return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--receipt", default="", help="a receipt to replay through the guard (its core_vram timeline)")
    args = ap.parse_args()

    if str(BACKEND) not in sys.path:
        sys.path.insert(0, str(BACKEND))
    from app import config
    from app.engine import rocm_pacing, shared_accounting

    gl = load(ROOT / "tools" / "ops" / "gpu_lease.py", "gpu_lease_probe_copy")
    query = rocm_pacing._SHARED_QUERY

    # ---- 1. the query: no read-only $pid, and a real figure for a real holder
    check("Z-333: the query does not assign or use $pid (PowerShell's read-only automatic variable)",
          "$pid" not in query and "$proc = " in query and "($proc + '_*')" in query, query[:80])

    holders = [row for row in (gl.gpu_holders() or []) if float(row.get("dedicated_mb") or 0.0) >= 1000.0]
    holders.sort(key=lambda row: float(row["dedicated_mb"]), reverse=True)
    if holders:
        top = holders[0]
        figures = read_query(gl, int(top["pid"]), query)
        ok = bool(figures) and abs(figures[0] / 1048576.0 - float(top["dedicated_mb"])) <= 0.2 * float(top["dedicated_mb"])
        check(f"Z-333: for {top['process']} (pid {top['pid']}, the largest holder) the query returns the figure the per-process rows show, within 20%",
              ok, f"query {None if not figures else round(figures[0] / 1048576.0, 1)} MB against the row's {top['dedicated_mb']} MB")

        # the mutant: the pre-fix query text, same pid, must read 0 - the defect, reproduced on demand
        broken = query.replace("$proc", "$pid")
        zeroed = read_query(gl, int(top["pid"]), broken)
        check("mutant: the same query with $pid put back reads 0 for that pid, so the case above bites",
              zeroed is not None and zeroed[0] == 0.0 and (not figures or figures[0] > 0.0),
              f"broken query {None if zeroed is None else zeroed[0]} bytes")
    else:
        print("  [skip] no process above 1 GB is on the card to cross-check the query against")

    # ---- 2. the replay: a timeline through the real guard
    def replay(shared_values: list[float]) -> dict:
        guard = shared_accounting.CoreGuard(started_at=0.0, samples=2, max_age_s=10.0)
        last: dict = {}
        for i, shared in enumerate(shared_values):
            reading = {"pid": 4242, "shared_mb": shared, "taken_at": 1.0 + i, "seq": i + 1}
            last = guard.judge(reading, now=1.0 + i)
        return last

    crossing = [300.0] * 8 + [1959.7, 1898.0]
    verdict = replay(crossing)
    # the breach is judged on the SECOND over reading (1,898.0 MB): its excess is 1,898.0 - 80 - 256 = 1,562.0 MB, and the reason
    # names that figure - so the assertion is on the reading that breached, not on the first one over the bar
    check("Z-333: the 601-frame timeline (clean, then two readings over the bar) breaches the guard within two readings",
          verdict.get("breach") is True and "spill" in str(verdict.get("reason"))
          and verdict.get("streak", 0) >= 2 and verdict.get("excess_mb") == 1562.0 and "1898.0" in str(verdict.get("reason")),
          json.dumps({k: verdict.get(k) for k in ("state", "streak", "excess_mb", "breach")}))
    clean = replay([300.0] * 10)
    check("Z-333: a timeline that never crosses the bar stays clean", clean.get("breach") is False and clean.get("state") == "clean",
          str(clean.get("state")))
    zeroed = replay([0.0] * 10)
    check("mutant: the same timeline zeroed (the defect's own output) never breaches, so the breach case is evidence of the reading",
          zeroed.get("breach") is False, str(zeroed.get("state")))

    if args.receipt:
        receipt = json.loads(Path(args.receipt).read_text(encoding="utf-8"))
        core = receipt.get("core_vram") or {}
        timeline = core.get("shared_timeline") or core.get("timeline") or []
        values = [float(row.get("shared_mb") or 0.0) for row in timeline if isinstance(row, dict)]
        if len(values) >= 2:
            verdict = replay(values)
            over = sum(1 for value in values if value > config.VRAM_CORE_PINNED_BOUND_MB + config.VRAM_SHARED_FLOOR_MB)
            check(f"Z-333: the receipt's own core timeline ({len(values)} readings, {over} over the bar) replays to a breach",
                  verdict.get("breach") is True, json.dumps({k: verdict.get(k) for k in ("state", "streak", "breach")}))
        else:
            print(f"  [note] {args.receipt} carries no per-sample core timeline to replay")

    print(f"\n{len(PASS)} PASS / {len(FAIL)} FAIL")
    if FAIL:
        for name in FAIL:
            print(f"  FAILED: {name}")
        return 1
    print("[VERDICT: GREEN]")
    return 0


if __name__ == "__main__":
    sys.exit(main())

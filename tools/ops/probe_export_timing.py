"""Z-347: the exporter reports how long its own ffmpeg work took, and the job's event carries it.

The limits read (18:25 letter) found **no whole-job timer** anywhere between the Studio and the core,
and exactly one margin it could not call: the exporter's `proc.wait(timeout=30)` and `timeout=120)`
around its ffmpeg calls (`exporter.py:115, 119, 222`). Those waits were exercised at 601 frames and
never at 721. A margin can only be judged from a number, so the export now reports one.

This probe pins the contract, not the syntax:
  A. a real mux through `exporter.finalize` returns `encode_s` and it is a positive number
  B. the job result's `export` block is what `require_export_timing` accepts
  C. the mutant - a result without the block, or with a None - is refused, which is what makes A/B
     mean anything
  D. the constants are untouched (30 s and 120 s still stand: this slice reports, it does not retune)

    python tools/ops/probe_export_timing.py
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

EXPORTER = ROOT / "backend" / "app" / "engine" / "exporter.py"

results: list[dict] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return ok


def require_export_timing(result: dict) -> str | None:
    """None when the job result carries the exporter's durations, else the sentence saying why not."""
    block = (result or {}).get("export")
    if not isinstance(block, dict):
        return "the job result carries no `export` block, so no mux duration reaches the event"
    encode = block.get("encode_s")
    if not isinstance(encode, (int, float)) or encode <= 0:
        return f"`export.encode_s` is {encode!r}; a duration must be a positive number"
    return None


def main() -> int:
    import numpy as np
    from app.engine import exporter

    # A. a real mux, measured
    frames = (np.full((64, 96, 3), fill_value=v, dtype=np.uint8) for v in (30, 90, 150))
    info = exporter.finalize("z347_probe", frames, 8.0, "h264")
    check("A. a real mux through finalize reports encode_s as a positive number",
          isinstance(info.get("encode_s"), (int, float)) and info["encode_s"] > 0,
          f"encode_s={info.get('encode_s')!r}, bytes={info.get('bytes')}")
    Path(info["file"]).unlink(missing_ok=True)

    # B. the job result's shape is accepted
    check("B. a job result carrying the export block passes require_export_timing",
          require_export_timing({"export": {"encode_s": info["encode_s"], "audio_mux_s": None}}) is None)

    # C. the mutants
    check("MUTANT: a result with no export block is refused (the field is what a reader needs)",
          require_export_timing({}) is not None, str(require_export_timing({}))[:110])
    check("MUTANT: a None or zero duration is refused, not read as 'fast'",
          require_export_timing({"export": {"encode_s": None}}) is not None
          and require_export_timing({"export": {"encode_s": 0}}) is not None)

    # D. the waits are untouched
    text = EXPORTER.read_text(encoding="utf-8")
    waits = sorted(set(re.findall(r"proc\.wait\(timeout=(\d+)\)", text)))
    check("D. the exporter's waits are unchanged (this slice reports; it does not retune)",
          waits == ["120", "30"], f"waits {waits}")

    failed = [r for r in results if not r["pass"]]
    receipts = ROOT / "outputs" / "receipts"
    receipts.mkdir(parents=True, exist_ok=True)
    receipt = receipts / f"{time.strftime('%Y%m%d-%H%M%S')}_z347_export_timing.json"
    receipt.write_text(json.dumps({"task": "Z-347 the exporter reports its own mux duration",
                                   "agent": "ZCode-1: Agent-Bridge",
                                   "verdict": "PASS" if not failed else "FAIL",
                                   "checks": len(results), "failed": len(failed),
                                   "results": results}, indent=2), encoding="utf-8")
    print(f"\n{len(results) - len(failed)}/{len(results)} checks PASS -> receipt {receipt.name}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

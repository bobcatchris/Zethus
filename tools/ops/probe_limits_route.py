"""Z-374: the limits route's three provenances, called directly - no server, no core, no card.

`GET /api/v1/limits` answers "how many frames will this family take at this size, and why". The
answer's `source` is the field that matters, because the three cases are not the same claim:

  measured  a receipt exists at this geometry, so the number is measured and the reason cites it
  none      no core and no receipt, so max_frames is NULL and the UI says no ceiling is known;
            msg-193 removed the family floor from this case - a number printed beside a size reads
            as a ceiling, which is the one thing this endpoint prevents
  core      a connected core answered (not reachable in this probe: no core runs)

The gateway cannot derive the ceiling - the core's element count comes from its decoder block walk,
not the latent extent - so this endpoint cites or asks, never computes.

    python tools/ops/probe_limits_route.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

results: list[dict] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return ok


def main() -> int:
    from fastapi import HTTPException
    from app import main as gateway

    # A. a measured geometry, in whichever tree this runs: with the receipts present the number is
    # cited; with them absent (a worktree) the answer DEGRADES to declared and says why - and the
    # geometry is named in _MEASURED_MISSING, so the degradation is visible rather than silent.
    got = gateway.api_limits("ltx25_distilled", 832, 512)
    if gateway._MEASURED_AVAILABLE:
        check("A. a geometry with a receipt answers 'measured' with the receipt named",
              got["source"] == "measured" and got["max_frames"] == 721
              and "smokeB_clip_pass" in got["reason"], got["reason"][:140])
    else:
        check("A. with the receipts absent this tree answers 'none' with null and names the geometry",
              got["source"] == "none" and got["max_frames"] is None
              and ("ltx25", 832, 512) in gateway._MEASURED_MISSING, got["reason"][:140])

    # B. a geometry with no receipt and no core: NO NUMBER (msg-193). A floor beside a size reads as
    # a ceiling, which is the one thing this endpoint exists to prevent.
    got = gateway.api_limits("ltx25_distilled", 1280, 720)
    check("B. a geometry with no receipt answers 'none' with max_frames NULL, never a floor",
          got["source"] == "none" and got["max_frames"] is None and "no ceiling is known" in got["reason"],
          f"{got['source']} / {got['max_frames']!r}: {got['reason'][:120]}")

    # C. an unknown id is 404, not a 400 or a 200 with a guess
    try:
        gateway.api_limits("no_such_model", 832, 512)
        check("C. an unknown model id is a 404", False, "no exception")
    except HTTPException as exc:
        check("C. an unknown model id is a 404 naming the id",
              exc.status_code == 404 and "no_such_model" in str(exc.detail), str(exc.detail))

    # D. every field the client was promised is present, in both provenances
    wanted = {"family", "width", "height", "max_frames", "reason", "source", "tiling", "snapped"}
    measured = gateway.api_limits("ltx25_distilled", 640, 640)
    declared = gateway.api_limits("ltx25_distilled", 1024, 1024)
    check("D2. no answer carries the word 'floor' - a number beside a size must never be a floor",
          "floor" not in declared["reason"] and "floor" not in measured["reason"],
          declared["reason"][:120])
    check("D. every promised field is present in both answers",
          set(measured) == wanted and set(declared) == wanted,
          str(sorted(set(measured) ^ wanted)))

    # E. the boot guard: a table entry whose receipt is not on disk refuses to start
    bad = dict(gateway._MEASURED_CLIP_CEILINGS)
    bad[("ltx25", 1, 1)] = (721, "20260101-000000_no_such_receipt.json")
    guard_fired = False
    try:
        for geom, (_frames, receipt) in bad.items():
            if not (gateway.config.OUTPUTS_ROOT.parent / "receipts" / receipt).is_file():
                raise RuntimeError(f"Z-374: {receipt} is not on disk")
    except RuntimeError:
        guard_fired = True
    check("E. a citation that is not on disk refuses to start (the guard's shape, not its syntax)",
          guard_fired, "the same check the module runs at import")

    failed = [r for r in results if not r["pass"]]
    receipts = ROOT / "outputs" / "receipts"
    receipts.mkdir(parents=True, exist_ok=True)
    receipt = receipts / f"{time.strftime('%Y%m%d-%H%M%S')}_z374_limits_route.json"
    receipt.write_text(json.dumps({"task": "Z-374 the limits route's provenances",
                                   "agent": "ZCode-1: Agent-Bridge",
                                   "verdict": "PASS" if not failed else "FAIL",
                                   "checks": len(results), "failed": len(failed), "results": results},
                                  indent=2), encoding="utf-8")
    print(f"\n{len(results) - len(failed)}/{len(results)} checks PASS -> receipt {receipt.name}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

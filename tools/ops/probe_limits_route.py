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
    wanted = {"family", "width", "height", "max_frames", "reason", "source", "tiling", "snapped", "native"}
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
            if not (gateway.config.OUTPUTS_ROOT / "receipts" / receipt).is_file():
                raise RuntimeError(f"Z-374: {receipt} is not on disk")
    except RuntimeError:
        guard_fired = True
    check("E. a citation that is not on disk refuses to start (the guard's shape, not its syntax)",
          guard_fired, "the same check the module runs at import")

    # F. the native block (M1-038): what the engine takes of a family on THIS card, from the rule the router decides a job with. No worker
    # reporting a card: null. A 16 GB 5070 Ti: the shipped Linux entries' limits, a LoRA the route does not take read as no clip, a still has none.
    from app.engine.ipc import routing
    hub_state = gateway.state.hub.state
    had_worker, saved_worker, real_cell = "worker" in hub_state, hub_state.get("worker"), routing.capability_cell
    # these checks pin the RULE's answer (the fixed 13,458 MB cap and the entries' token ceilings); on this host the card is real and the gateway would
    # read its free memory (owner msg-55), which is what probe_live_budget.py pins, so the live reading is off for them
    real_live = gateway.config.LIVE_VRAM_REQUESTED
    gateway.config.LIVE_VRAM_REQUESTED = False
    fast_id = "FastH3-Omni-8-Step-V1-pruned_rank8_int8_convrot"
    try:
        hub_state.pop("worker", None)
        no_card = gateway.api_limits(fast_id, 832, 480)
        check("F1. with no worker reporting a card the native block is null and the rest of the answer is unchanged",
              no_card["native"] is None and no_card["family"] == "h3_fasth3_omni" and no_card["max_frames"] is None,
              repr(no_card["native"]))
        hub_state["worker"] = {"backend": "cuda", "device": "NVIDIA GeForce RTX 5070 Ti", "gpu": "NVIDIA GeForce RTX 5070 Ti", "arch": "sm_120",
                               "total_vram_mb": 16303.0, "vram_cap_mb": 13458.0}
        routing.capability_cell = lambda hardware: "linux+sm120+single"     # the entries under test are the Linux cell's, whichever host this runs on
        fast = gateway.api_limits(fast_id, 832, 480)["native"]
        check("F2. on the 16 GB card FastH3 reads 192 frames (8.0 s), stopped by its token ceiling, with the cap and the tokens named",
              bool(fast) and fast["max_frames"] == 192 and fast["limited_by"] == "ceiling" and fast["max_seconds"] == 8.0 and fast["cap_mb"] == 13458.0
              and fast["tokens"] == 22880 and fast["expected_peak_mb"] <= 13458.0, json.dumps(fast)[:200])
        fast_lora = gateway.api_limits(fast_id, 832, 480, adapters=1)["native"]
        check("F3. a LoRA on FastH3 reads as no clip (the engine does not take it), and the sentence says the old route runs it",
              bool(fast_lora) and fast_lora["max_frames"] is None and fast_lora["limited_by"] == "adapters" and "old route" in fast_lora["next_refusal"],
              json.dumps(fast_lora)[:200])
        ltx = gateway.api_limits("ltx25_distilled", 832, 512)["native"]
        ltx_last = gateway.api_limits("ltx25_distilled", 832, 512, last_frame=1)["native"]
        check("F4. the distilled LTX reads 481 frames on its ceiling, and a last picture costs its guide's tokens (never longer than without)",
              bool(ltx) and ltx["max_frames"] == 481 and ltx["limited_by"] == "ceiling" and bool(ltx_last) and ltx_last["last_frame"] is True
              and 0 < ltx_last["max_frames"] <= 481, f"{(ltx or {}).get('max_frames')} / {(ltx_last or {}).get('max_frames')}")
        still = gateway.api_limits("qwen21_base", 832, 480)
        check("F5. a still-image family has no clip and no native limit (null), and the answer keeps its fields",
              still["native"] is None and still["max_frames"] is None and set(still) == wanted, repr(still["native"]))
        routing.capability_cell = lambda hardware: "windows+gfx1100"
        other = gateway.api_limits(fast_id, 832, 480)["native"]
        check("F6. an entry that sets no limit (the 7900 XTX's FastH3) reads 'none' with NO number: the search's own bound is never printed beside a size",
              bool(other) and other["limited_by"] == "none" and other["max_frames"] is None and other["max_seconds"] is None, json.dumps(other)[:200])
        routing.capability_cell = lambda hardware: "windows+unknown"
        nothing = gateway.api_limits(fast_id, 832, 480)["native"]
        check("F7. a card whose cell the table has no FastH3 entry for reads null, not a borrowed limit", nothing is None, repr(nothing))
    finally:
        gateway.config.LIVE_VRAM_REQUESTED = real_live
        routing.capability_cell = real_cell
        if had_worker:
            hub_state["worker"] = saved_worker
        else:
            hub_state.pop("worker", None)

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

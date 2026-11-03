"""Z-372 (first half): the card-train manifest and its request bodies.

The runner consumes these, so the format is the deliverable: an **ordered** list of jobs, each with a
request body the gateway accepts, a per-job wall budget, and the stop rules a window ends on - plus
the manifest's own deadline. Nothing here starts a process or touches the card.

The three jobs are the first train's, as Argon wrote them (msg-188): Z-250 ltx25-short, Z-252
h3-short, Z-253 the FastH3 floor workload. Each body is validated **offline** against
`GenerateRequest` in both directions - every key must be a real field, then the body must validate -
because pydantic ignores an invented field and a typo would otherwise pass silently.

    python tools/ops/make_train_manifest.py                 # writes Temp/gpu_manifests/train1.json
    python tools/ops/make_train_manifest.py --self-test
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

OUT = ROOT / "Temp" / "gpu_manifests"
DEFAULT_STOPS = {
    # the guard's own rule: any judged spill above zero ends the window (AGENTS.md rule 4)
    "judged_spill_mb_above": 0.0,
    # the card's derived cap; a peak above it is a job the next one must not start behind
    "peak_dedicated_mb_above": 20876,
    # a wall budget per job, and the window's own deadline (null = none)
    "wall_budget_s_default": 3600,
}
JOBS = (
    {
        "id": "z250_ltx25_short",
        "ticket": "Z-250",
        "family": "ltx25_distilled",
        "why": "the ltx25 cell's short clip on the hybrid route: 640x384 at 17 frames is 8k+1",
        "request": {
            "model_id": "ltx25_distilled", "prompt": "a lighthouse on a grey sea, slow pan, overcast light",
            "resolution": "640x384", "frames": 17, "steps": 8, "seed": 424242, "format": "h264",
        },
        "budget_s": 900,
    },
    {
        "id": "z252_h3_short",
        "ticket": "Z-252",
        "family": "h3_fl2va",
        "why": "the h3_fl2va cell's short clip: 832x480 at 22 frames is 17n+5",
        "request": {
            "model_id": "h3_fl2va", "prompt": "a paper boat drifting down a rain-filled gutter",
            "resolution": "832x480", "frames": 22, "steps": 8, "seed": 1234, "format": "h264",
        },
        "budget_s": 1800,
    },
    {
        "id": "z253_fasth3_floor",
        "ticket": "Z-253",
        "family": "h3_fasth3_omni",
        "why": "the FastH3 floor workload: the shortest clip the family accepts, so the cell's cheapest run",
        "request": {
            "model_id": "h3_fasth3_omni", "prompt": "a red kite over a field of dry grass",
            "resolution": "832x480", "frames": 22, "steps": 8, "seed": 424242, "format": "h264",
        },
        "budget_s": 1800,
    },
)


def manifest(deadline_utc: str | None = None) -> dict:
    return {
        "manifest": "train1",
        "why": "the first card train: three cells, one window each, in the order the runner must run them",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "deadline_utc": deadline_utc,
        "lease": {"agent": "queue-runner", "yields_to": "owner-studio",
                  "yield_on": ["owner-studio holds the lease", "Temp/owner_back.flag appears",
                               "a non-Zethus process holds more than 15 percent of the GPU for 10 s"]},
        "stop_rules": dict(DEFAULT_STOPS),
        "jobs": [dict(job) for job in JOBS],
    }


def validate(doc: dict) -> list[str]:
    """A body the model refuses, an invented key, a frame count off the family's grid."""
    from app.main import GenerateRequest
    from app.engine import engine_bridge

    fields = set(GenerateRequest.model_fields)
    problems: list[str] = []
    seen = set()
    for job in doc["jobs"]:
        body = job["request"]
        unknown = sorted(set(body) - fields)
        if unknown:
            problems.append(f"{job['id']}: keys that are not GenerateRequest fields: {unknown}")
        try:
            req = GenerateRequest.model_validate(body)
        except Exception as exc:
            problems.append(f"{job['id']}: the model refused the body: {exc}")
            continue
        snapped = engine_bridge.snap_frames(job["family"], req.frames)
        if snapped != req.frames:
            problems.append(f"{job['id']}: {req.frames} frames is not on {job['family']}'s grid "
                            f"(snap_frames gives {snapped})")
        if job["ticket"] in seen:
            problems.append(f"two jobs carry {job['ticket']}")
        seen.add(job["ticket"])
        if not isinstance(job.get("budget_s"), int) or job["budget_s"] <= 0:
            problems.append(f"{job['id']}: budget_s must be a positive integer")
    if not doc.get("stop_rules"):
        problems.append("the manifest carries no stop rules, so a window has no rule to end on")
    return problems


def _self_test() -> int:
    failures = 0

    def check(what: str, ok: bool, detail: str = "") -> None:
        nonlocal failures
        print(f"  [{'PASS' if ok else 'FAIL'}] {what}" + ("" if ok else f" -- {detail}"))
        failures += 0 if ok else 1

    good = manifest()
    check("the three real bodies validate and sit on their grids", validate(good) == [], str(validate(good))[:170])

    mutant = manifest()
    mutant["jobs"][0]["request"] = {**mutant["jobs"][0]["request"], "memory_profile": 4}
    check("MUTANT: an invented key (memory_profile) is caught, not ignored",
          any("not GenerateRequest fields" in p for p in validate(mutant)), str(validate(mutant))[:130])

    mutant2 = manifest()
    mutant2["jobs"][0]["request"] = {**mutant2["jobs"][0]["request"], "frames": 18}
    check("MUTANT: a frame count off the family's grid is caught",
          any("grid" in p for p in validate(mutant2)), str(validate(mutant2))[:130])

    mutant3 = manifest()
    mutant3["stop_rules"] = {}
    check("MUTANT: a manifest with no stop rules is caught",
          any("stop rules" in p for p in validate(mutant3)), str(validate(mutant3))[:120])

    print(f"\n[self-test] {'all caught' if not failures else str(failures) + ' did not behave'}")
    return 1 if failures else 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Z-372: the card-train manifest and its bodies")
    ap.add_argument("--deadline", default=None, help="UTC deadline, e.g. 2026-11-03T01:00:00Z")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return _self_test()

    doc = manifest(args.deadline)
    problems = validate(doc)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "train1.json"
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"Z-372: {len(doc['jobs'])} jobs -> {path}")
    for job in doc["jobs"]:
        print(f"  {job['ticket']:6} {job['id']:22} {job['request']['resolution']:9} "
              f"{job['request']['frames']:3} frames, budget {job['budget_s']} s")
    print(f"  stop rules: {doc['stop_rules']}")
    print(f"  lease: {doc['lease']['agent']} yields to {doc['lease']['yields_to']}")
    for problem in problems:
        print(f"[FAIL] {problem}")
    if not problems:
        print("[PASS] every body validates as GenerateRequest, on its family's grid, with stop rules")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())

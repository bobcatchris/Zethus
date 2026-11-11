"""Z-153 probe: the perf record is valid and carries the ruling-887 changes.

Run: python tools/ops/probe_z153_perf_record.py [path]
Exit 0 when the record parses, keeps its counts, carries the dated stale-span caveat
and marks the stage-3 rung a ceiling estimate; exit 1 naming the first check that fails.
"""

import json
import sys
from pathlib import Path

DEFAULT = Path(__file__).resolve().parents[2] / "tools" / "baselines" / "h3_perf_record_20261030.json"


def main(argv):
    path = Path(argv[1]) if len(argv) > 1 else DEFAULT
    with open(path, encoding="utf-8") as reader:
        record = json.load(reader)

    checks = []

    def check(name, ok, detail=""):
        checks.append((name, ok, detail))

    check("it parses as JSON", True)
    check("it keeps 38 arms", len(record.get("arms", [])) == 38, f"{len(record.get('arms', []))}")
    check("it keeps 16 pairs", len(record.get("pairs", [])) == 16, f"{len(record.get('pairs', []))}")
    check("it keeps 3 workloads", len(record.get("workloads", [])) == 3, f"{len(record.get('workloads', []))}")

    caveats = record.get("caveats", [])
    check(
        "a dated stale-span caveat names the audit",
        any("STALE-SPAN AUDIT 2026-11-11" in c and "Temp/zc2/z153_ladder_audit.md" in c for c in caveats),
    )

    stage3 = [t for t in record.get("targets", []) if t.get("rung", "").startswith("stage 3")]
    check("the stage-3 rung is still there", len(stage3) == 1, f"{len(stage3)}")
    if stage3:
        verdict = stage3[0].get("verdict", "")
        check(
            "the stage-3 verdict is marked a ceiling estimate, not a measurement",
            verdict.startswith("CEILING ESTIMATE, NOT A MEASUREMENT"),
        )
        check("the stage-3 ceiling figure is unchanged", stage3[0].get("measured_s_per_step") == 11.655)

    stage2 = [t for t in record.get("targets", []) if t.get("rung", "").startswith("stage 2")]
    if stage2:
        check("the stage-2 measured figure is unchanged", stage2[0].get("measured_s_per_step") == 1.914)

    failures = 0
    for name, ok, detail in checks:
        mark = "PASS" if ok else "FAIL"
        line = f"  [{mark}] {name}"
        if not ok and detail:
            line += f" ({detail})"
        print(line)
        failures += 0 if ok else 1

    print(f"probe_z153_perf_record: {len(checks) - failures} PASS / {failures} FAIL")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
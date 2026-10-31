"""A copy of the gateway's route table with one family promoted, for an official run that has to be made before the
promotion is committed.

The route table in the repository (backend/app/engine/ipc/native_routes.json) stays as it is: the promotion is the
gate owner's edit, made after the receipts pass. The gateway reads the table named by ZETHUS_NATIVE_ROUTES when the
variable is set (routing.load_manifest), so a run that must go through the hybrid route first points it at the copy
this script writes. The copy differs from the repository's table in ONE entry, and only in two fields:

    qualification   the state the entry is promoted to (default e2e_verified)
    reason          the entry's own reason, then a note that the entry is a provisional copy

Nothing else is touched (family, capability cell, mode and hybrid components are the entry's own), so the route the
gateway chooses is the route the promotion will grant. The script prints the entry before and after.

    python provisional_routes.py --family h3_fl2va --out Temp\\gateway_session\\<tag>\\native_routes.provisional.json
    python provisional_routes.py --family ltx25_uncensored --table S:\\Zethus\\backend\\app\\engine\\ipc\\native_routes.json --out ...

--table names the table to copy. It defaults to the one in the tree this script is in; a session that runs its gateway from another
tree (cell_session.ps1 runs from the shared checkout while the script is in a lane) names that tree's table, so the copy differs from
what the gateway would have read in ONE entry and in nothing else.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TABLE = ROOT / "backend" / "app" / "engine" / "ipc" / "native_routes.json"
LADDER = ("build_verified", "operator_verified", "graph_verified", "e2e_verified", "memory_verified",
          "performance_qualified", "production_enabled")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--family", required=True)
    parser.add_argument("--state", default="e2e_verified", choices=LADDER)
    parser.add_argument("--out", required=True)
    parser.add_argument("--table", type=Path, default=TABLE, help="the route table to copy (default: this tree's)")
    args = parser.parse_args()
    source = args.table

    table = json.loads(source.read_text(encoding="utf-8"))
    entries = [r for r in table.get("routes", []) if r.get("family") == args.family]
    if len(entries) != 1:
        print(f"expected exactly one route entry for {args.family}, found {len(entries)}", file=sys.stderr)
        return 1
    entry = entries[0]
    before = json.dumps(entry, indent=2)
    entry["qualification"] = args.state
    entry["reason"] = (f"{entry.get('reason', '')} [provisional copy for an official run: {args.family} read as "
                       f"{args.state}; the repository's route table is untouched]").strip()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(table, indent=2) + "\n", encoding="utf-8")
    print(f"route table: {source}")
    print(f"copy:        {out}")
    print(f"entry before:\n{before}")
    print(f"entry after:\n{json.dumps(entry, indent=2)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

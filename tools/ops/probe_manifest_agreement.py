"""Z-108: the manifest / catalogue agreement probe.

`FAMILY_SPECS` (hand-maintained in the gateway) and `native/manifests/*.json`
(the native side's component declarations) are two sources for one catalogue
and they can drift - they already did (Z-106: the LTX 2.5 manifest lacks the
text encoder the gateway declares). Plan section 7.3 names the manifest as the
single source, so drift is a defect either way and should fail a gate, not a
run.

The probe compares, per family, the manifest's component filenames with the
family table's file names, in both directions:

* a difference listed in KNOWN_GAPS is reported as **pending** (that gap already
  has a BOARD row) and does not fail the sweep;
* any other difference **fails**, naming the family and the filenames;
* a KNOWN_GAPS entry that no longer describes a real difference **fails too**,
  so the allowlist cannot outlive its gap.

CPU only, torch-free, no GPU.

Run:  python tools/ops/probe_manifest_agreement.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

try:
    sys.stdout.reconfigure(errors="backslashreplace")
except Exception:
    pass

from app.engine import engine_bridge                                # noqa: E402

MANIFESTS = ROOT / "native" / "manifests"
RECEIPTS = ROOT / "outputs" / "receipts"

# Differences that already have a BOARD row: reported, not failed.
# (family, filename, board row). An entry that stops describing a real
# difference is itself a failure, so the list cannot outlive its gap.
# (empty: the last entry, Z-106's text encoder, was fixed by Cursor landing the
# encoder as a manifest component - the self-cleaning check below reported it
# stale the moment the two sides agreed)
KNOWN_GAPS: list[tuple[str, str, str]] = []

# Families whose plan-section-7.3 family fields are known-absent from the manifest,
# with the row that tracks it. Same self-cleaning rule as KNOWN_GAPS: once the fields
# land, this entry is stale and the probe fails until it is removed.
# (empty: Z-107 landed all Section 7.3 fields into native/manifests/ltx2_5_distilled.json)
PENDING_FIELD_GAPS: dict[str, str] = {}
field_gaps_confirmed: set[str] = set()

results: list[dict] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return ok


def manifest_names(manifest: dict) -> set[str]:
    """Component filenames the manifest declares (basenames of each component path/id)."""
    names: set[str] = set()
    for component in manifest.get("components", []):
        path = component.get("path") or component.get("file") or component.get("id") or ""
        names.add(Path(str(path)).name)
    return names


def main() -> int:
    started = time.time()
    print("== Z-108 manifest / catalogue agreement ==")
    confirmed_gaps: set[tuple[str, str]] = set()

    for manifest_path in sorted(MANIFESTS.glob("*.json")):
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            check(f"{manifest_path.name} parses", False, str(exc))
            continue
        manifest_family = manifest.get("family")
        if manifest_family in engine_bridge.FAMILY_SPECS:
            family = manifest_family
        else:
            family = engine_bridge.resolve_family(manifest_family) or manifest_family
        if family not in engine_bridge.FAMILY_SPECS:
            check(f"{manifest_family}: a family the gateway knows", False,
                  f"not in FAMILY_SPECS (keys: {len(engine_bridge.FAMILY_SPECS)})")
            continue

        declared = manifest_names(manifest)
        table = {Path(name).name for name in engine_bridge.FAMILY_SPECS[family]["files"].values()}
        only_manifest = sorted(declared - table)
        only_table = sorted(table - declared)

        check(f"{family}: the manifest is not the empty set", bool(declared),
              f"{len(declared)} component(s)")
        unknown = [name for name in only_manifest if name not in table]
        for name in unknown:
            gap = next((row for fam, fname, row in KNOWN_GAPS
                        if fam == family and fname == name), None)
            if gap:
                confirmed_gaps.add((family, name))
                print(f"[PENDING] {family}: {name} is in the manifest only - filed as {gap}, not failing",
                      flush=True)
            else:
                check(f"{family}: no manifest-only component {name}", False,
                      "declared by the manifest, absent from the family table; file a row or fix the manifest")
        for name in only_table:
            gap = next((row for fam, fname, row in KNOWN_GAPS
                        if fam == family and fname == name), None)
            if gap:
                confirmed_gaps.add((family, name))
                print(f"[PENDING] {family}: {name} is in the family table only - filed as {gap}, not failing",
                      flush=True)
            else:
                check(f"{family}: no table-only file {name}", False,
                      "declared by the gateway, absent from the manifest; file a row or fix the manifest")
        if not only_manifest and not only_table:
            check(f"{family}: manifest and family table agree exactly", True,
                  f"{len(declared)} components")

    # ---- §7.3 family-level fields (Z-113) -------------------------------------------------
    # The plan asks a ModelManifest to declare these at the family level; today the manifest
    # carries none of them (filed as Z-107) while some live in the engine's family table.
    # Missing-because-filed does not fail; a field that IS declared must agree with the table.
    SECTION_73 = ("scheduler", "sigmas", "fps", "size_snap", "frame_formula",
                  "audio_sample_rate", "quant", "min_abi", "golden_workloads",
                  "attention_modes", "cache_modes")
    COMPARABLE = {"fps": "fps", "size_snap": "size_snap", "frame_formula": "frame_formula",
                  "audio_sample_rate": "audio_sample_rate"}
    for manifest_path in sorted(MANIFESTS.glob("*.json")):
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        manifest_family = manifest.get("family")
        if manifest_family in engine_bridge.FAMILY_SPECS:
            family = manifest_family
        else:
            family = engine_bridge.resolve_family(manifest_family) or manifest_family
        if family not in engine_bridge.FAMILY_SPECS:
            continue
        declared = [field for field in SECTION_73 if field in manifest]
        missing = [field for field in SECTION_73 if field not in manifest]
        if missing:
            row = PENDING_FIELD_GAPS.get(family)
            print(f"[PENDING] {family}: {len(missing)} of the plan's section 7.3 family fields are "
                  f"still absent from the manifest" + (f" (filed as {row})" if row else ""),
                  flush=True)
            if row:
                field_gaps_confirmed.add(family)
            else:
                check(f"{family}: the manifest declares the plan's section 7.3 family fields",
                      False, f"missing: {missing}")
        mismatched = []
        spec = engine_bridge.FAMILY_SPECS[family]
        for field in declared:
            table_key = COMPARABLE.get(field)
            if table_key and field in manifest and table_key in spec:
                manifest_value = manifest[field]
                table_value = spec[table_key]
                if field == "frame_formula" and isinstance(manifest_value, (list, tuple)):
                    manifest_value = tuple(manifest_value)
                    table_value = tuple(table_value)
                if manifest_value != table_value:
                    mismatched.append(f"{field}: manifest {manifest_value} != table {table_value}")
        check(f"{family}: every declared section 7.3 field agrees with the family table",
              not mismatched, "; ".join(mismatched)[:140] or "all declared fields agree")

    for family, row in PENDING_FIELD_GAPS.items():
        still_open = family in field_gaps_confirmed
        check(f"the filed field gap {row} ({family}) is still open", still_open,
              "fields still absent (as filed)" if still_open else
              "the manifest now declares the section 7.3 fields - remove the allowlist entry "
              "and close the row")

    # the allowlist must not outlive its gaps
    for fam, fname, row in KNOWN_GAPS:
        check(f"the filed gap {row} ({fam}: {fname}) is still a real difference",
              (fam, fname) in confirmed_gaps,
              "no longer differs - remove it from KNOWN_GAPS and close the row")

    failed = [r for r in results if not r["pass"]]
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    receipt = RECEIPTS / f"{stamp}_manifest_agreement.json"
    receipt.write_text(json.dumps({
        "task": "Z-108", "agent": "ZCode-1: Agent-Bridge",
        "verdict": "PASS" if not failed else "FAIL",
        "known_gaps": [{"family": f, "file": n, "row": r} for f, n, r in KNOWN_GAPS],
        "checks": len(results), "failed": len(failed),
        "duration_s": round(time.time() - started, 2), "results": results}, indent=2),
        encoding="utf-8")
    print(f"\n{len(results) - len(failed)}/{len(results)} checks PASS -> receipt {receipt.name}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

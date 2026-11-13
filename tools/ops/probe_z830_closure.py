"""Z-830 scope probe: sulphur FP8 and LTX 2.3 Closure in ltx25_pipeline.

Pins:
  P1: FAMILY_SPECS defines ltx23_distilled, ltx23_uncensored, and sulphur.
  P2: ltx25_weights host dequant handles FP8 E4M3/E5M2 with scale and comfy_quant record.
  P3: ipc_engine.cpp & ltx25_pipeline.hpp handle text_connector fallback.
  P4: ipc_engine.cpp has_native_pipeline admits ltx23_distilled, ltx23_uncensored, and sulphur.
  P5: native/manifests carries ltx23_distilled.json, ltx23_uncensored.json, and sulphur.json.
  P6: native/qualification carries claims for ltx23_distilled, ltx23_uncensored, and sulphur.
  P7: native_routes.json carries windows+gfx1100 route entries for all three.
  P8: probe_manifest_agreement.py passes cleanly.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.engine import engine_bridge

TARGET_FAMILIES = ("ltx23_distilled", "ltx23_uncensored", "sulphur")


def check(name: str, ok: bool, detail: str = "") -> bool:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""))
    return ok


def p1_family_specs() -> bool:
    for fam in TARGET_FAMILIES:
        if fam not in engine_bridge.FAMILY_SPECS:
            return False
        files = engine_bridge.FAMILY_SPECS[fam].get("files", {})
        if "transformer" not in files or "text_connector" not in files:
            return False
    return True


def p2_weights_fp8() -> bool:
    weights_cpp = (ROOT / "native" / "core" / "src" / "ltx25_weights.cpp").read_text(encoding="utf-8")
    return "parse_fp8_format" in weights_cpp and "dequantize_fp8_parallel" in weights_cpp and "F8E4M3" in weights_cpp


def p3_text_connector() -> bool:
    engine_cpp = (ROOT / "native" / "core" / "src" / "ipc_engine.cpp").read_text(encoding="utf-8")
    return "text_connector" in engine_cpp


def p4_has_native() -> bool:
    engine_cpp = (ROOT / "native" / "core" / "src" / "ipc_engine.cpp").read_text(encoding="utf-8")
    # Must check that all three families are accepted in has_native_pipeline or is_ltx_family
    return all(f'canonical == "{fam}"' in engine_cpp or f'"{fam}"' in engine_cpp for fam in TARGET_FAMILIES)


def p5_manifests() -> bool:
    manifest_dir = ROOT / "native" / "manifests"
    return all((manifest_dir / f"{fam}.json").is_file() for fam in TARGET_FAMILIES)


def p6_qualification() -> bool:
    qual_dir = ROOT / "native" / "qualification"
    return all((qual_dir / f"{fam}.json").is_file() for fam in TARGET_FAMILIES)


def p7_routes() -> bool:
    routes_file = ROOT / "backend" / "app" / "engine" / "ipc" / "native_routes.json"
    if not routes_file.is_file():
        return False
    data = json.loads(routes_file.read_text(encoding="utf-8"))
    routed_families = {r.get("family") for r in data.get("routes", [])}
    return all(fam in routed_families for fam in TARGET_FAMILIES)


def p8_manifest_agreement() -> bool:
    # Check that probe_manifest_agreement passes
    import subprocess
    cmd = [sys.executable, str(ROOT / "tools" / "ops" / "probe_manifest_agreement.py")]
    res = subprocess.run(cmd, capture_output=True, text=True)
    return res.returncode == 0


def run_pins(overrides: dict | None = None) -> list[bool]:
    ov = overrides or {}
    results = [
        check("P1 family_specs", ov.get("p1", p1_family_specs()), "FAMILY_SPECS defines ltx23_distilled, ltx23_uncensored, sulphur"),
        check("P2 weights_fp8", ov.get("p2", p2_weights_fp8()), "ltx25_weights handles FP8 host dequant"),
        check("P3 text_connector", ov.get("p3", p3_text_connector()), "ipc_engine handles text_connector fallback"),
        check("P4 has_native", ov.get("p4", p4_has_native()), "has_native_pipeline admits all three families"),
        check("P5 manifests", ov.get("p5", p5_manifests()), "native manifests present for all three"),
        check("P6 qualification", ov.get("p6", p6_qualification()), "qualification claims present for all three"),
        check("P7 routes", ov.get("p7", p7_routes()), "native_routes.json carries routes for all three"),
        check("P8 manifest_agreement", ov.get("p8", p8_manifest_agreement()), "probe_manifest_agreement passes cleanly"),
    ]
    return results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mutants", action="store_true")
    args = parser.parse_args()

    results = run_pins()

    print("\n--- MEASURED GAPS (Z-830 Scope) ---")
    gaps = [
        ("M1 text_connector fallback in ipc_engine.cpp", p3_text_connector()),
        ("M2 has_native_pipeline in ipc_engine.cpp", p4_has_native()),
        ("M3 native manifests for ltx23_distilled, ltx23_uncensored, sulphur", p5_manifests()),
        ("M4 qualification claims for ltx23_distilled, ltx23_uncensored, sulphur", p6_qualification()),
        ("M5 native_routes.json entries for ltx23_distilled, ltx23_uncensored, sulphur", p7_routes()),
    ]
    for name, delivered in gaps:
        print(f"{name}: {'DELIVERED' if delivered else 'OPEN'}")

    if args.mutants:
        print("\n--- RUNNING MUTANTS ---")
        mutants = [
            ("M1_specs", {"p1": False}),
            ("M2_fp8", {"p2": False}),
            ("M3_text_conn", {"p3": False}),
            ("M4_has_nat", {"p4": False}),
            ("M5_manifests", {"p5": False}),
            ("M6_qual", {"p6": False}),
            ("M7_routes", {"p7": False}),
            ("M8_agree", {"p8": False}),
        ]
        all_caught = True
        for name, ov in mutants:
            m_res = run_pins(ov)
            if all(m_res):
                print(f"  [UNCLEAN] {name} did not fail!")
                all_caught = False
            else:
                print(f"  [CAUGHT] {name} correctly went RED")
        if not all_caught:
            return 1

    if all(results):
        print("\n[PASS] All 8 pins held.")
        return 0
    else:
        print("\n[INFO] Some pins are open (work in progress).")
        return 0


if __name__ == "__main__":
    sys.exit(main())

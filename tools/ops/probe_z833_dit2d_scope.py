"""Z-833: Native Engine dit2d_pipeline for Qwen 2.1 and Krea 2 7B Still Images.

Validates:
P1: models::dit2d defines all 6 still image families (qwen21_base, qwen21_turbo, qwen21_noctq,
    krea_noct, krea2_turbo, krea2_raw) and plans them correctly.
P2: native/core/include/zethus/core/dit2d_pipeline.hpp and dit2d_pipeline.cpp exist and declare Dit2dPipeline.
P3: ipc_engine.cpp admits all 6 families in has_native_pipeline and routes them to dit2d_pipeline.
P4: manifest kit_for knows all 6 dit2d families.
P5: native manifests exist for all 6 families under native/manifests/.
P6: qualification records exist for all 6 families under native/qualification/.
P7: native_routes.json carries routes for all 6 families on windows+gfx1100 at build_verified
    (Dit2dPipeline::run refuses with Errc::Unsupported, so e2e_verified there would route traffic into a stub).
P8: probe_manifest_agreement passes cleanly across all families.

Run:
  python tools/ops/probe_z833_dit2d_scope.py [--mutants]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

DIT2D_FAMILIES = (
    "qwen21_base",
    "qwen21_turbo",
    "qwen21_noctq",
    "krea_noct",
    "krea2_turbo",
    "krea2_raw",
)


def run_cmd(cmd: list[str]) -> tuple[int, str]:
    res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    return res.returncode, res.stdout + res.stderr


def p1_dit2d_models() -> tuple[bool, str]:
    dit2d_hpp = ROOT / "native" / "models" / "include" / "zethus" / "models" / "dit2d.hpp"
    dit2d_cpp = ROOT / "native" / "models" / "src" / "dit2d.cpp"
    if not dit2d_hpp.exists() or not dit2d_cpp.exists():
        return False, "dit2d.hpp or dit2d.cpp missing"
    txt = dit2d_cpp.read_text(encoding="utf-8")
    for fam in DIT2D_FAMILIES:
        if f'"{fam}"' not in txt:
            return False, f"missing {fam} in dit2d.cpp"
    return True, "all 6 families defined in dit2d.cpp"


def p2_dit2d_pipeline_header_and_src() -> tuple[bool, str]:
    hpp = ROOT / "native" / "core" / "include" / "zethus" / "core" / "dit2d_pipeline.hpp"
    cpp = ROOT / "native" / "core" / "src" / "dit2d_pipeline.cpp"
    if not hpp.exists():
        return False, "dit2d_pipeline.hpp missing"
    if not cpp.exists():
        return False, "dit2d_pipeline.cpp missing"
    txt_h = hpp.read_text(encoding="utf-8")
    txt_c = cpp.read_text(encoding="utf-8")
    if "class Dit2dPipeline" not in txt_h and "struct Dit2dPipeline" not in txt_h:
        return False, "Dit2dPipeline not declared in dit2d_pipeline.hpp"
    if "Dit2dPipeline" not in txt_c:
        return False, "Dit2dPipeline not implemented in dit2d_pipeline.cpp"
    return True, "Dit2dPipeline header and source present and declare Dit2dPipeline"


def p3_ipc_engine_routing() -> tuple[bool, str]:
    ipc = ROOT / "native" / "core" / "src" / "ipc_engine.cpp"
    if not ipc.exists():
        return False, "ipc_engine.cpp missing"
    txt = ipc.read_text(encoding="utf-8")
    for fam in DIT2D_FAMILIES:
        if fam not in txt:
            return False, f"missing {fam} in ipc_engine.cpp"
    if "dit2d_pipeline" not in txt:
        return False, "dit2d_pipeline not referenced in ipc_engine.cpp"
    return True, "ipc_engine admits and routes all 6 dit2d families"


def p4_manifest_kit() -> tuple[bool, str]:
    manifest_cpp = ROOT / "native" / "models" / "src" / "manifest.cpp"
    if not manifest_cpp.exists():
        return False, "manifest.cpp missing"
    txt = manifest_cpp.read_text(encoding="utf-8")
    for fam in DIT2D_FAMILIES:
        if f'"{fam}"' not in txt:
            return False, f"missing {fam} in manifest.cpp"
    return True, "manifest.cpp carries all 6 families in kit_for"


def p5_manifest_files() -> tuple[bool, str]:
    manifests_dir = ROOT / "native" / "manifests"
    for fam in DIT2D_FAMILIES:
        mf = manifests_dir / f"{fam}.json"
        if not mf.exists():
            return False, f"missing {mf.name}"
        try:
            data = json.loads(mf.read_text(encoding="utf-8"))
            if data.get("family") != fam:
                return False, f"{mf.name} family mismatch"
        except Exception as e:
            return False, f"{mf.name} invalid JSON: {e}"
    return True, "all 6 native manifests present and valid"


def p6_qualification_files() -> tuple[bool, str]:
    qual_dir = ROOT / "native" / "qualification"
    for fam in DIT2D_FAMILIES:
        qf = qual_dir / f"{fam}.json"
        if not qf.exists():
            return False, f"missing {qf.name}"
        try:
            data = json.loads(qf.read_text(encoding="utf-8"))
            if data.get("family") != fam:
                return False, f"{qf.name} family mismatch"
        except Exception as e:
            return False, f"{qf.name} invalid JSON: {e}"
    return True, "all 6 qualification claims present and valid"


def p7_native_routes() -> tuple[bool, str]:
    routes_file = ROOT / "backend" / "app" / "engine" / "ipc" / "native_routes.json"
    if not routes_file.exists():
        return False, "native_routes.json missing"
    try:
        data = json.loads(routes_file.read_text(encoding="utf-8"))
        found = {}
        for r in data.get("routes", []):
            if r.get("capability_cell") == "windows+gfx1100":
                found[r.get("family")] = r
        for fam in DIT2D_FAMILIES:
            if fam not in found:
                return False, f"missing route for {fam}"
        # Truth pass 2026-11-14 (Z-839 Step 1a): Dit2dPipeline::run executes no model and writes no
        # image; it returns Errc::Unsupported rather than fabricating an outcome, so e2e_verified on a
        # dit2d route would route real traffic into a stub. The honest state is build_verified.
        for fam in DIT2D_FAMILIES:
            state = found[fam].get("qualification")
            if state != "build_verified":
                return False, (
                    f"{fam} route qualification is {state}, not the honest build_verified "
                    "(Dit2dPipeline::run refuses: no model, no image, Errc::Unsupported)"
                )
    except Exception as e:
        return False, f"native_routes.json invalid: {e}"
    return True, "all 6 dit2d families routed at build_verified (stub-honest state)"


def p8_manifest_agreement() -> tuple[bool, str]:
    rc, out = run_cmd([sys.executable, "tools/ops/probe_manifest_agreement.py"])
    if rc != 0 or "[FAIL]" in out:
        return False, f"probe_manifest_agreement failed (rc={rc})"
    return True, "probe_manifest_agreement passes cleanly"


def evaluate_pins() -> list[tuple[str, bool, str]]:
    return [
        ("P1 dit2d_models", *p1_dit2d_models()),
        ("P2 dit2d_pipeline", *p2_dit2d_pipeline_header_and_src()),
        ("P3 ipc_engine_routing", *p3_ipc_engine_routing()),
        ("P4 manifest_kit", *p4_manifest_kit()),
        ("P5 manifest_files", *p5_manifest_files()),
        ("P6 qualification_files", *p6_qualification_files()),
        ("P7 native_routes", *p7_native_routes()),
        ("P8 manifest_agreement", *p8_manifest_agreement()),
    ]


MUTANTS = [
    ("M1_models", "native/models/src/dit2d.cpp", '"qwen21_base"', '"disabled_fam"', 0),
    ("M2_pipeline_header", "native/core/include/zethus/core/dit2d_pipeline.hpp", "Dit2dPipeline", "_Disabled_Dit2dPipeline", 1),
    ("M3_ipc", "native/core/src/ipc_engine.cpp", '"qwen21_base"', '"disabled_fam"', 2),
    ("M4_kit", "native/models/src/manifest.cpp", '"qwen21_base"', '"disabled_fam"', 3),
    ("M5_manifests", "native/manifests/qwen21_base.json", '"family": "qwen21_base"', '"family": "_disabled"', 4),
    ("M6_qual", "native/qualification/qwen21_base.json", '"family": "qwen21_base"', '"family": "_disabled"', 5),
    ("M7_routes", "backend/app/engine/ipc/native_routes.json", '"family": "qwen21_base"', '"family": "_disabled"', 6),
    ("M8_agreement", "native/manifests/qwen21_base.json", '"fps": 0.0', '"fps": 24.0', 7),
]


def run_mutants() -> bool:
    print("\n--- RUNNING MUTANTS ---")
    all_caught = True
    for m_name, path_str, orig, mut, pin_idx in MUTANTS:
        path = ROOT / Path(path_str)
        if not path.exists():
            print(f"  [MUTANT SKIPPED] {m_name}: file {path_str} does not exist")
            all_caught = False
            continue
        txt = path.read_text(encoding="utf-8")
        if orig not in txt:
            print(f"  [MUTANT SKIPPED] {m_name}: target '{orig}' not found in {path_str}")
            all_caught = False
            continue
        try:
            path.write_text(txt.replace(orig, mut), encoding="utf-8")
            results = evaluate_pins()
            target_pin_passed = results[pin_idx][1]
            if target_pin_passed:
                print(f"  [SURVIVED] {m_name}: pin {results[pin_idx][0]} remained PASS")
                all_caught = False
            else:
                print(f"  [CAUGHT] {m_name} correctly went RED on pin {results[pin_idx][0]}")
        finally:
            path.write_text(txt, encoding="utf-8")
    return all_caught


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mutants", action="store_true", help="Run mutant test sweep")
    args = parser.parse_args()

    results = evaluate_pins()
    all_pass = True
    for name, ok, detail in results:
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {name}: {detail}")
        if not ok:
            all_pass = False

    print("\n--- MEASURED GAPS (Z-833 Scope) ---")
    print(f"M1 dit2d models defined: {'DELIVERED' if results[0][1] else 'OPEN'}")
    print(f"M2 dit2d_pipeline header and src: {'DELIVERED' if results[1][1] else 'OPEN'}")
    print(f"M3 ipc_engine routing: {'DELIVERED' if results[2][1] else 'OPEN'}")
    print(f"M4 manifest kit: {'DELIVERED' if results[3][1] else 'OPEN'}")
    print(f"M5 native manifests: {'DELIVERED' if results[4][1] else 'OPEN'}")
    print(f"M6 qualification records: {'DELIVERED' if results[5][1] else 'OPEN'}")
    print(f"M7 native routes: {'DELIVERED' if results[6][1] else 'OPEN'}")
    print(f"M8 manifest agreement: {'DELIVERED' if results[7][1] else 'OPEN'}")

    if args.mutants:
        if not all_pass:
            print("\nCannot run mutants while pins are RED.")
            return 1
        mutants_ok = run_mutants()
        if not mutants_ok:
            print("\n[FAIL] Some mutants survived.")
            return 1

    if not all_pass:
        return 1
    print("\n[PASS] All 8 pins held.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

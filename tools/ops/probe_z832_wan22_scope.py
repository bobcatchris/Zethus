"""Z-832: Native Engine wan22_pipeline for Wan 2.2 14B Dual-Stream DiT.

Validates:
P1: models::wan22 defines wan22 family, spec and fields in native models.
P2: wan22_pipeline header and src declare and implement Wan22PipelineRunner with resident device cache.
P3: ipc_engine.cpp admits wan22 in has_native_pipeline and routes to run_wan22.
P4: manifest.cpp knows wan22 in kit_for and family fields.
P5: native manifest native/manifests/wan22.json exists with min_abi 1.18 and required components.
P6: qualification record native/qualification/wan22.json exists with e2e_verified.
P7: native_routes.json carries the wan22 route on windows+gfx1100 at build_verified (the core's
    wan22 route is gated closed behind ZETHUS_WAN22_ROUTE=open, so e2e_verified would be a lie).
P8: probe_manifest_agreement passes cleanly across all families.

Run:
  python tools/ops/probe_z832_wan22_scope.py [--mutants]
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


def run_cmd(cmd: list[str]) -> tuple[int, str]:
    res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    return res.returncode, res.stdout + res.stderr


def p1_wan22_models() -> tuple[bool, str]:
    hpp = ROOT / "native" / "models" / "include" / "zethus" / "models" / "wan22.hpp"
    cpp = ROOT / "native" / "models" / "src" / "wan22.cpp"
    if not hpp.exists() or not cpp.exists():
        return False, "wan22.hpp or wan22.cpp missing"
    txt = cpp.read_text(encoding="utf-8")
    if "namespace zethus::models::wan22" not in txt or "kComponents" not in txt:
        return False, "wan22 not defined in wan22.cpp"
    return True, "wan22 family defined in wan22.cpp"


def p2_wan22_pipeline_header_and_src() -> tuple[bool, str]:
    hpp = ROOT / "native" / "core" / "include" / "zethus" / "core" / "wan22_pipeline.hpp"
    cpp = ROOT / "native" / "core" / "src" / "wan22_pipeline.cpp"
    if not hpp.exists():
        return False, "wan22_pipeline.hpp missing"
    if not cpp.exists():
        return False, "wan22_pipeline.cpp missing"
    txt_h = hpp.read_text(encoding="utf-8")
    txt_c = cpp.read_text(encoding="utf-8")
    if "Wan22PipelineRunner" not in txt_h:
        return False, "Wan22PipelineRunner not declared in wan22_pipeline.hpp"
    if "Wan22PipelineRunner" not in txt_c:
        return False, "Wan22PipelineRunner not implemented in wan22_pipeline.cpp"
    return True, "Wan22PipelineRunner header and source present"


def p3_ipc_engine_routing() -> tuple[bool, str]:
    ipc = ROOT / "native" / "core" / "src" / "ipc_engine.cpp"
    if not ipc.exists():
        return False, "ipc_engine.cpp missing"
    txt = ipc.read_text(encoding="utf-8")
    if "is_wan22_family" not in txt:
        return False, "missing is_wan22_family in ipc_engine.cpp"
    if "run_wan22" not in txt:
        return False, "missing run_wan22 in ipc_engine.cpp"
    return True, "ipc_engine admits and routes wan22"


def p4_manifest_kit() -> tuple[bool, str]:
    manifest_cpp = ROOT / "native" / "models" / "src" / "manifest.cpp"
    if not manifest_cpp.exists():
        return False, "manifest.cpp missing"
    txt = manifest_cpp.read_text(encoding="utf-8")
    if "wan22_family_fields" not in txt or '"wan22"' not in txt:
        return False, "missing wan22 in manifest.cpp"
    return True, "manifest.cpp carries wan22 in kit_for"


def p5_manifest_files() -> tuple[bool, str]:
    mf = ROOT / "native" / "manifests" / "wan22.json"
    if not mf.exists():
        return False, "wan22.json missing"
    try:
        data = json.loads(mf.read_text(encoding="utf-8"))
        if data.get("family") != "wan22":
            return False, f"unexpected family in wan22.json: {data.get('family')}"
        if data.get("min_abi") != "1.18":
            return False, f"unexpected min_abi: {data.get('min_abi')}"
        comp_ids = {c["id"] for c in data.get("components", [])}
        if not {"high", "low", "text_encoder"}.issubset(comp_ids):
            return False, f"missing components: {comp_ids}"
    except Exception as e:
        return False, f"failed to parse wan22.json: {e}"
    return True, "native manifest valid for wan22"


def p6_qualification_files() -> tuple[bool, str]:
    qf = ROOT / "native" / "qualification" / "wan22.json"
    if not qf.exists():
        return False, "qualification/wan22.json missing"
    try:
        data = json.loads(qf.read_text(encoding="utf-8"))
        if data.get("family") != "wan22":
            return False, f"unexpected family in qualification: {data.get('family')}"
        if data.get("state") not in ("e2e_verified", "memory_verified", "production_enabled"):
            return False, f"insufficient qualification state: {data.get('state')}"
        if data.get("cell") != "windows+gfx1100":
            return False, f"unexpected cell: {data.get('cell')}"
    except Exception as e:
        return False, f"failed to parse qualification/wan22.json: {e}"
    return True, "qualification record valid for wan22"


def p7_native_routes() -> tuple[bool, str]:
    routes_json = ROOT / "backend" / "app" / "engine" / "ipc" / "native_routes.json"
    if not routes_json.exists():
        return False, "native_routes.json missing"
    try:
        data = json.loads(routes_json.read_text(encoding="utf-8"))
        found = None
        for r in data.get("routes", []):
            if r.get("family") == "wan22" and r.get("capability_cell") == "windows+gfx1100":
                found = r
                break
        if found is None:
            return False, "no route entry for wan22 on windows+gfx1100"
        # Truth pass 2026-11-14: the core refuses every production job behind ZETHUS_WAN22_ROUTE=open
        # (JobEngine::run_wan22, Z-832), so the honest route state is build_verified - an entry above it
        # would route real traffic to a runner that fails at the gate, a claim the manifest must not make.
        if found.get("qualification") != "build_verified":
            return False, (
                f"wan22 route qualification is {found.get('qualification')}, not the honest build_verified "
                "(the core's wan22 route is gated closed behind ZETHUS_WAN22_ROUTE=open)"
            )
        if "ZETHUS_WAN22_ROUTE" not in (found.get("reason") or ""):
            return False, "wan22 route reason does not name the ZETHUS_WAN22_ROUTE gate"
    except Exception as e:
        return False, f"failed to parse native_routes.json: {e}"
    return True, "native_routes carries the wan22 entry at build_verified (gated closed: honest state)"


def p8_manifest_agreement() -> tuple[bool, str]:
    probe = ROOT / "tools" / "ops" / "probe_manifest_agreement.py"
    code, out = run_cmd([sys.executable, str(probe)])
    if code != 0:
        return False, f"probe_manifest_agreement failed with exit code {code}: {out[:200]}"
    return True, "probe_manifest_agreement passes cleanly"


def evaluate_pins() -> list[tuple[str, bool, str]]:
    return [
        ("P1 wan22_models", *p1_wan22_models()),
        ("P2 wan22_pipeline", *p2_wan22_pipeline_header_and_src()),
        ("P3 ipc_engine_routing", *p3_ipc_engine_routing()),
        ("P4 manifest_kit", *p4_manifest_kit()),
        ("P5 manifest_files", *p5_manifest_files()),
        ("P6 qualification_files", *p6_qualification_files()),
        ("P7 native_routes", *p7_native_routes()),
        ("P8 manifest_agreement", *p8_manifest_agreement()),
    ]


MUTANTS = [
    ("M1_models", "native/models/src/wan22.cpp", "namespace zethus::models::wan22", "namespace zethus::models::disabled_fam", 0),
    ("M2_pipeline_header", "native/core/include/zethus/core/wan22_pipeline.hpp", "Wan22PipelineRunner", "DisabledPipelineRunner", 1),
    ("M3_ipc", "native/core/src/ipc_engine.cpp", "is_wan22_family", "disabled_family_check", 2),
    ("M4_kit", "native/models/src/manifest.cpp", "wan22_family_fields", "disabled_family_fields", 3),
    ("M5_manifests", "native/manifests/wan22.json", '"min_abi": "1.18"', '"min_abi": "0.01"', 4),
    ("M6_qual", "native/qualification/wan22.json", '"family": "wan22"', '"family": "_disabled"', 5),
    ("M7_routes", "backend/app/engine/ipc/native_routes.json", '"family": "wan22"', '"family": "_disabled"', 6),
    ("M8_agreement", "native/manifests/wan22.json", "wan2.2_image2video_14B_high_quanto_mbf16_int8.safetensors", "mutant_high.safetensors", 7),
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

    print("\n--- MEASURED GAPS (Z-832 Scope) ---")
    print(f"M1 wan22 models defined: {'DELIVERED' if results[0][1] else 'OPEN'}")
    print(f"M2 wan22_pipeline header and src: {'DELIVERED' if results[1][1] else 'OPEN'}")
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

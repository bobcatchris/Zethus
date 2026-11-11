"""Z-423 (Plan B18): Fixture Runner and Test Harness for Proof Gate Judges.

Usage:
  python tools/ops/probe_proof_gates.py [--gate GATE_ID] [--self-test]

Examples:
  python tools/ops/probe_proof_gates.py --gate G00
  python tools/ops/probe_proof_gates.py --gate all
  python tools/ops/probe_proof_gates.py --self-test
"""

from __future__ import annotations

import argparse
import atexit
import copy
import importlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.ops.proof_gates.context import GateContext, make_context
from tools.ops.proof_gates import GATE_LOAD_ERRORS, discover_gate_judges
from tools.ops.proof_gates import bridge_fixtures as _bf

# Z-563: a fixture world owns its root. Fixtures are judged against this fresh
# directory (live reads: Temp/proof/*, Temp/gpu_manifests/*, and the fixture
# media under FIX_DIR), never against the tree the probe happens to run in -
# on the owner's root tree those live files exist and turned one G7 fixture
# NO RECEIPT (207/1 there, 208/0 on a pristine worktree). The directory is
# removed when the probe exits. The real pack (proof_pack.py) passes no
# fixture_root and keeps reading the live tree, as it must.
(ROOT / "Temp").mkdir(parents=True, exist_ok=True)
OWNED_ROOT = Path(tempfile.mkdtemp(prefix="proof_gate_world_", dir=str(ROOT / "Temp")))
_bf.FIX_DIR = OWNED_ROOT / "proof_gate_fixtures"
atexit.register(shutil.rmtree, OWNED_ROOT, ignore_errors=True)
_SAVED_MANIFEST_ENV = os.environ.pop("ZETHUS_PROOF_MANIFEST", None)
if _SAVED_MANIFEST_ENV is not None:
    atexit.register(os.environ.__setitem__, "ZETHUS_PROOF_MANIFEST", _SAVED_MANIFEST_ENV)


def run_fixtures_for_module(mod: Any, verbose: bool = True) -> tuple[int, int]:
    """Run all fixtures for a given gate judge module.

    Returns (passed_count, failed_count).
    """
    gate = getattr(mod, "GATE", "UNKNOWN")
    name = getattr(mod, "NAME", "Unnamed Gate")
    priority = getattr(mod, "PRIORITY", "P0")
    judge_fn = getattr(mod, "judge", None)
    fixtures = getattr(mod, "FIXTURES", [])

    if verbose:
        print(f"\n--- Testing Gate [{gate}] {name} ({priority}) ---")

    if not callable(judge_fn):
        if verbose:
            print(f"  [FAIL] Module {mod.__name__} has no callable judge(ctx)")
        return 0, 1

    if not fixtures:
        if verbose:
            print(f"  [FAIL] Module {mod.__name__} defines zero FIXTURES" + (f" (FIXTURE_ERROR: {getattr(mod, 'FIXTURE_ERROR')})" if getattr(mod, "FIXTURE_ERROR", None) else ""))
        return 0, 1

    passed = 0
    failed = 0

    for idx, fix in enumerate(fixtures, 1):
        fname = fix.get("name", f"fixture_{idx}")
        expected = fix.get("expected_verdict")
        since = fix.get("since", 0.0)
        receipts = fix.get("receipts", [])
        c_lines = fix.get("console_path_lines")
        c_log = fix.get("console_log")

        ctx = make_context(
            receipt_items=receipts,
            since=since,
            shared_root=ROOT,
            console_log=c_log,
            console_path_lines=c_lines,
            fixture_root=OWNED_ROOT,
        )

        try:
            res = judge_fn(ctx)
        except Exception as exc:
            if verbose:
                print(f"  [FAIL] {fname}: Raised unhandled exception: {exc}")
            failed += 1
            continue

        actual = res.get("verdict")

        # Validate result structure
        problems = []
        if res.get("gate") != gate:
            problems.append(f"res.gate '{res.get('gate')}' != mod.GATE '{gate}'")
        if not isinstance(res.get("criteria"), list):
            problems.append("res.criteria must be a list")
        elif not res["criteria"]:
            problems.append("res.criteria must not be empty")
        else:
            for c_idx, c in enumerate(res["criteria"]):
                for req_key in ("name", "bar", "value", "verdict"):
                    if req_key not in c:
                        problems.append(f"criterion {c_idx} missing key '{req_key}'")

        if actual != expected:
            problems.append(f"verdict mismatch: got '{actual}', expected '{expected}'")

        # optional: text the rendered result must contain (a row a judge must print, not only the verdict it reaches)
        shown = json.dumps(res, ensure_ascii=False, default=str)
        for needle in fix.get("expected_text", []):
            if needle not in shown:
                problems.append(f"the result does not print {needle!r}")
        for needle in fix.get("forbidden_text", []):
            if needle in shown:
                problems.append(f"the result prints {needle!r}, which it must not")

        if problems:
            if verbose:
                print(f"  [FAIL] {fname}: {'; '.join(problems)}")
            failed += 1
        else:
            if verbose:
                print(f"  [PASS] {fname} -> {actual}")
            passed += 1

    return passed, failed


# ---------------------------------------------------------------------------
# Z-489: the 18:07 `export:0` cancel in the shape the native core actually wrote.
# Transcribed from outputs/receipts/20261103-180730_d1_z480_export_cancel_721_bank3332_pass.json
# (cancel.requested "export:0", its trigger block, 0.212 s to the terminal event,
# cancel_latency_ms 212.0, request.frames 721, end_to_end_s 617.28, the checks row).
# The file's own name is `<stamp>_d1_`: a diagnostic leg is NEVER a counted W4
# receipt (context.Receipt.is_diagnostic, Z-486 A), so the fixture carries those
# exact fields under a counted name. The shape, not the file name, is the subject.
# ---------------------------------------------------------------------------
REAL_EXPORT_STAMP = "2026-11-03T18:07:30Z"
REAL_EXPORT_BASE = "http://127.0.0.1:31100"


def real_export_cancel_world() -> dict:
    """A producing function for the Z-489 fixture world (R4): G8's green W4 legs
    with the mux leg replaced by the core's own 721-frame export cancel, a
    cancel-idle receipt named for that leg, and a follow-up job inside the
    recovery window. The probes judge what this function builds, not a dict
    typed into a check."""
    from tools.ops.proof_gates import g08_cancel as g08

    cancel = {
        "filename": "20261103-180730_w4_z480_export_cancel_721_bank3332_pass.json",
        "created": REAL_EXPORT_STAMP,
        "receipt": "zethus.generation-proof/v1",
        "outcome": "job_cancelled",
        "verdict": "PASS",
        "error": None,
        "job_id": "zethus_job_2739618cc58",
        "base": REAL_EXPORT_BASE,
        "request": {
            "model_id": g08.LTX,
            "steps": 8, "resolution": "832x512", "seed": 424242,
            "format": "h264", "frames": 721,
        },
        "timing": {
            "end_to_end_s": 617.28,
            "step_progress_phases": ["audio_vocoder", "cold_load", "denoise",
                                     "export", "text_encode", "vae_decode"],
            "denoise_steps": 12,
        },
        "event_counts": {"cancel_ack": 2, "job_cancelled": 1,
                         "job_released": 1},
        "cancel": {
            "requested": "export:0",
            "trigger": {"status": "export", "step": 11,
                        "total_steps": 11, "phase": "export"},
            "http": 200,
            "seconds_to_terminal_event": 0.212,
            "lag_source": "ws_event",
            "terminal_events_seen": 1,
            "quiet_window_s": 5.0,
            "poll_ticks_held_back": 0,
        },
        "cancel_latency_ms": 212.0,
        "checks": [{
            "name": "cancel fired on the requested progress event",
            "ok": True,
            "detail": "wanted export:0 | fired on {'status': 'export', "
                      "'step': 11, 'total_steps': 11, 'phase': 'export'}",
        }],
        "vram_shared_mb": 0.0,
    }
    idle = {
        "filename": "20261103-180745_w4_z480_export_cancel_721_idle.json",
        "created": "2026-11-03T18:07:45Z",
        "receipt": "zethus.cancel-idle/1",
        "leg": "z480_export_cancel_721",
        "idle_before_mb": 195.8,
        "idle_15s_after_cancel_mb": 195.8,
        "delta_mb": 0.0,
    }
    follow = {
        "filename": "20261103-180900_w4_z480_export_cancel_721_follow.json",
        "created": "2026-11-03T18:09:00Z",
        "receipt": "zethus.generation-proof/v1",
        "outcome": "job_completed",
        "execution_mode": "hybrid",
        "job_id": "job_z480_follow",
    }
    base = next(f for f in g08.FIXTURES if f["name"] == "green_valid_w4")
    receipts = [copy.deepcopy(r) for r in base["receipts"]
                if "mux" not in r["filename"]]
    receipts += [cancel, idle, follow]
    return {
        "name": "green_the_real_1807_export_receipt_is_the_mux_row",
        "since": g08.FREEZE_STAMP,
        "receipts": receipts,
        "expected_verdict": "GREEN",
        "description": "Z-489: the 18:07 receipt's own export:0 shape under a counted name reads the mux row GREEN with the 0.212 s figure; with STAGE_ALIASES emptied it reads NO RECEIPT",
    }


def run_export_shape_pin(verbose: bool = True) -> int:
    """Z-489: prove the two readings of the real receipt shape - GREEN with the
    `export` -> `mux` map in place, NO RECEIPT with the map reverted - on the
    runner's own hermetic fixture root."""
    import importlib.util
    from tools.ops.proof_gates import g08_cancel as g08
    from tools.ops.proof_gates.context import make_context

    fix = real_export_cancel_world()

    def judged(mod) -> dict:
        ctx = make_context(receipt_items=fix["receipts"], since=fix["since"],
                           shared_root=ROOT, fixture_root=OWNED_ROOT)
        return mod.judge(ctx)

    path = ROOT / "tools" / "ops" / "proof_gates" / "g08_cancel.py"
    src = path.read_text(encoding="utf-8")
    old = 'STAGE_ALIASES = {"export": "mux"}'
    if src.count(old) != 1:
        if verbose:
            print("  [FAIL] Z-489 export-shape pin: the STAGE_ALIASES anchor moved")
        return 1
    spec = importlib.util.spec_from_file_location(
        "tools.ops.proof_gates.g08_cancel_z489_mutant", path)
    mutant = importlib.util.module_from_spec(spec)
    mutant.__package__ = "tools.ops.proof_gates"
    exec(compile(src.replace(old, "STAGE_ALIASES = {}"), str(path), "exec"),
         mutant.__dict__)

    clean, reverted = judged(g08), judged(mutant)
    mux_clean = next((c for c in clean["criteria"]
                      if c["name"].startswith("Cancel during mux")), {})
    idle_clean = next((c for c in clean["criteria"]
                       if c["name"].startswith("After the mux cancel: memory")), {})
    mux_reverted = next((c for c in reverted["criteria"]
                         if c["name"].startswith("Cancel during mux")), {})
    problems = []
    if clean["verdict"] != "GREEN":
        problems.append(f"clean verdict {clean['verdict']!r} != 'GREEN'")
    if mux_clean.get("verdict") != "GREEN" or "212 ms" not in str(mux_clean.get("value")):
        problems.append(f"clean mux row does not read 212 ms GREEN: {mux_clean}")
    if idle_clean.get("verdict") != "GREEN" or "delta_mb=0.0" not in str(idle_clean.get("value")):
        problems.append(f"clean idle row did not find the export leg: {idle_clean}")
    if reverted["verdict"] != "NO RECEIPT" or mux_reverted.get("verdict") != "NO RECEIPT":
        problems.append(f"map reverted reads {reverted['verdict']!r}, mux row {mux_reverted.get('verdict')!r}")

    if problems:
        if verbose:
            for p in problems:
                print(f"  [FAIL] Z-489 export-shape pin: {p}")
        return 1
    if verbose:
        print(f"  [PASS] Z-489 export-shape pin: clean {clean['verdict']} "
              f"(mux {mux_clean.get('value')}, idle {idle_clean.get('value')}), "
              f"map reverted {reverted['verdict']}")
    return 0


def run_self_test(verbose: bool = True) -> int:
    """Run self-test asserting teeth: a naive by-name mutant MUST be caught as RED."""
    if verbose:
        print("=== Running probe_proof_gates self-test (Mutant Detection) ===")

    pin_failures = hermetic_pin_failures()
    if pin_failures:
        if verbose:
            for f in pin_failures:
                print(f"  [FAIL] hermetic pin: {f}")
        return 1
    elif verbose:
        print("  [PASS] Z-563 hermetic pin: every shared_root use sits on the allow-list")

    # Z-489: the real 18:07 `export:0` shape must read GREEN with the mux map and
    # NO RECEIPT with the map reverted, on every gate run (not only --self-test).
    if run_export_shape_pin(verbose=verbose) != 0:
        return 1

    # Seeded mutant: naive judge that matches filenames only and ignores timestamps / failure fields
    class ByNameMutantJudge:
        GATE = "GMUTANT"
        NAME = "Mutant Naive Filename Matcher"
        PRIORITY = "P0"

        @staticmethod
        def judge(ctx: GateContext) -> dict:
            # Naive bug: checks if ANY receipt filename contains 'pass'
            has_pass_name = any("pass" in r.filename for r in ctx.receipts)
            verdict = "GREEN" if has_pass_name else "NO RECEIPT"
            return {
                "gate": "GMUTANT",
                "name": ByNameMutantJudge.NAME,
                "priority": "P0",
                "verdict": verdict,
                "criteria": [{
                    "name": "Filename check",
                    "bar": "'pass' in filename",
                    "value": str(has_pass_name),
                    "verdict": verdict,
                    "receipt": ctx.receipts[0].filename if ctx.receipts else None,
                }],
                "detail": "Naive mutant",
            }

        FIXTURES = [
            # Older than freeze should be NO RECEIPT, but naive mutant marks GREEN because name has 'pass'
            {
                "name": "mutant_older_than_freeze",
                "since": "2026-11-03T07:15:00Z",
                "receipts": [{
                    "filename": "20261103-050000_w2_pass.json",
                    "created": "2026-11-03T05:00:00Z",
                }],
                "expected_verdict": "NO RECEIPT",
            },
            # Failed receipt with 'pass' in name should be RED, but naive mutant marks GREEN
            {
                "name": "mutant_failed_with_passing_name",
                "since": "2026-11-03T07:15:00Z",
                "receipts": [{
                    "filename": "20261103-080000_w4_pass.json",
                    "created": "2026-11-03T08:00:00Z",
                    "outcome": "job_failed",
                }],
                "expected_verdict": "RED",
            },
        ]

    passed, failed = run_fixtures_for_module(ByNameMutantJudge, verbose=False)
    # The mutant MUST fail these fixtures (failed == 2)
    if failed != 2:
        if verbose:
            print(f"  [FAIL] Harness failed to catch mutant: passed={passed}, failed={failed} (expected 2 failures)")
        return 1
    elif verbose:
        print("  [PASS] Naive by-name mutant successfully caught as RED (2/2 fixture failures detected)")

    # Plan B19a fixture: Deliberately broken judge module must turn run red
    class BrokenJudgeFixture:
        GATE = "GBROKEN"
        NAME = "Broken Judge Module"
        PRIORITY = "P0"
        judge = None  # Missing callable judge
        FIXTURES = [{"name": "broken_mod_fixture", "since": 0.0, "receipts": [], "expected_verdict": "NO RECEIPT"}]

    _, f_broken = run_fixtures_for_module(BrokenJudgeFixture, verbose=False)
    if f_broken == 0:
        if verbose:
            print("  [FAIL] Harness failed to catch broken judge module as RED/FAIL")
        return 1
    elif verbose:
        print("  [PASS] Deliberately broken module successfully turns run red (caught as FAIL)")

    # Plan B19a: Verify evaluate_gates converts import error into JUDGE FAILED TO LOAD / ERROR
    from tools.ops.proof_pack import evaluate_gates
    GATE_LOAD_ERRORS["g01_broken_sample"] = "SyntaxError: invalid syntax"
    try:
        test_gates, _ = evaluate_gates(receipt_files=[], machine_facts={}, since=0.0)
        g1_res = test_gates.get("G1", {})
        if g1_res.get("verdict") not in ("JUDGE FAILED TO LOAD", "ERROR") or "JUDGE FAILED TO LOAD" not in g1_res.get("detail", ""):
            if verbose:
                print(f"  [FAIL] evaluate_gates did not mark broken module as JUDGE FAILED TO LOAD: {g1_res}")
            return 1
        elif verbose:
            print("  [PASS] evaluate_gates correctly marks broken module gate as JUDGE FAILED TO LOAD / ERROR")
    finally:
        GATE_LOAD_ERRORS.pop("g01_broken_sample", None)

    # Plan B19b / Argon 07:50: Verify console path parsing and missing-file NO RECEIPT handling
    from tools.ops.proof_gates.context import parse_console_path_line
    tab_line = "2026-11-03T07:45:42.7596010-06:00\tS:\\Zethus\\Temp\\gateway_session\\w4stack1_console.log"
    t_tab, p_tab = parse_console_path_line(tab_line)
    if t_tab != "2026-11-03T07:45:42.7596010-06:00" or p_tab != r"S:\Zethus\Temp\gateway_session\w4stack1_console.log":
        if verbose:
            print(f"  [FAIL] parse_console_path_line TAB failed: got t='{t_tab}', p='{p_tab}'")
        return 1
    elif verbose:
        print("  [PASS] parse_console_path_line correctly parses Cursor's exact TAB-separated line")

    comma_line = "2026-11-03T07:45:42.7596010-06:00, S:\\Zethus\\Temp\\gateway_session\\w4stack1_console.log"
    t_com, p_com = parse_console_path_line(comma_line)
    if t_com != "2026-11-03T07:45:42.7596010-06:00" or p_com != r"S:\Zethus\Temp\gateway_session\w4stack1_console.log":
        if verbose:
            print(f"  [FAIL] parse_console_path_line comma variant failed: got t='{t_com}', p='{p_com}'")
        return 1
    elif verbose:
        print("  [PASS] parse_console_path_line correctly parses comma-separated line variant")

    # Missing console log file -> NO RECEIPT naming the path
    ctx_missing = make_context(
        receipt_items=[],
        since=0.0,
        shared_root=ROOT,
        console_path_lines=["2026-11-03T07:45:42.7596010-06:00\tS:\\Zethus\\Temp\\gateway_session\\w4_nonexistent_log_missing.log"],
    )
    all_ok, crit = ctx_missing.check_console_logs()
    if all_ok or not any(c.verdict == "NO RECEIPT" and "w4_nonexistent_log_missing.log" in c.detail for c in crit):
        if verbose:
            print("  [FAIL] Missing console log file did not produce NO RECEIPT naming the path")
        return 1
    elif verbose:
        print("  [PASS] Missing console log file correctly yields NO RECEIPT with the path named")

    # Rule (Argon 08:10): A judge that needs a module it cannot import is an ERROR, not NO RECEIPT
    # JUDGE DEPENDENCY MISSING: <module> with the module named, non-zero exit, and verdict ERROR
    GATE_LOAD_ERRORS["g01_missing_dep"] = "ModuleNotFoundError: No module named 'nonexistent_package'"
    try:
        test_gates, _ = evaluate_gates(receipt_files=[], machine_facts={}, since=0.0)
        g1_res = test_gates.get("G1", {})
        if g1_res.get("verdict") != "ERROR" or "JUDGE DEPENDENCY MISSING: nonexistent_package" not in g1_res.get("detail", ""):
            if verbose:
                print(f"  [FAIL] Missing dependency did not produce ERROR verdict with module named: {g1_res}")
            return 1
        elif verbose:
            print("  [PASS] Missing dependency correctly marked as ERROR and JUDGE DEPENDENCY MISSING: <module>")
    finally:
        GATE_LOAD_ERRORS.pop("g01_missing_dep", None)

    # Rule (Argon 08:10): Interpreter check and refusal
    from tools.ops.proof_pack import get_interpreter_info
    info = get_interpreter_info(allow_any=False)
    if "executable" not in info or "numpy_version" not in info or "decoder_version" not in info:
        if verbose:
            print(f"  [FAIL] get_interpreter_info missing required keys: {info}")
        return 1
    elif verbose:
        print(f"  [PASS] Interpreter info probed: exe={info['executable']}, np={info['numpy_version']}, dec={info['decoder_version']}")

    if verbose:
        print("\n[self-test] ALL PASSED")
    return 0


# Z-563 static pin (msg-360 item 3): every shared_root use under tools/ops/proof_gates/ outside the
# GateContext definition must sit on this allow-list of tracked-source reads, so a live read through
# shared_root fails the run in every tree, clean ones included. The three runner lines that give the
# fixture world its own root are pinned as text beside the scan.
_HERMETIC_ALLOW = [
    re.compile(r"shared_root\s*:\s*Path"),                                   # the definition plumbing
    re.compile(r"return self\.fixture_root or self\.shared_root"),
    re.compile(r"live_root = fixture_root or shared_root"),
    re.compile(r"shared_root=shared_root"),
    re.compile(r'path = shared_root / "outputs" / "receipts" / filename'),   # receipt-path bookkeeping
    re.compile(r'shared_root\) / "tools" / "baselines"'),                    # tracked source
    re.compile(r'shared_root\) / "backend" / "app" / "engine" / "ipc" / "native_routes\.json"'),
]
_HERMETIC_RUNNER_LINES = ("fixture_root=" + "OWNED_ROOT", "_bf.FIX_DIR = " + "OWNED_ROOT",
                          "os.environ.pop(" + '"ZETHUS_PROOF_MANIFEST"')


def hermetic_pin_failures() -> list[str]:
    failures: list[str] = []
    gates_dir = ROOT / "tools" / "ops" / "proof_gates"
    for py in sorted(gates_dir.glob("*.py")):
        for n, line in enumerate(py.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if "shared_root" not in line or line.lstrip().startswith("#"):
                continue
            if not any(p.search(line) for p in _HERMETIC_ALLOW):
                failures.append(f"{py.name}:{n}: shared_root use off the allow-list: {line.strip()[:100]}")
    own = Path(__file__).read_text(encoding="utf-8", errors="replace")
    own = own.split("def hermetic_pin_failures", 1)[0]      # the pin's own text is not evidence
    for needle in _HERMETIC_RUNNER_LINES:
        if needle not in own:
            failures.append(f"probe_proof_gates.py: runner line missing: {needle}")
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description="Z-423: Proof Gates Fixture Runner")
    parser.add_argument("--gate", default="all", help="Gate ID to test (e.g. G00, G01, G02, or 'all')")
    parser.add_argument("--self-test", action="store_true", help="Run harness teeth self-test against seeded mutants")
    args = parser.parse_args()

    pin_failures = hermetic_pin_failures()
    if pin_failures:
        print("=== Z-563 hermetic pin: a live read through shared_root fails the run ===")
        for f in pin_failures:
            print(f"  [FAIL] hermetic pin: {f}")
        return 1

    if args.self_test:
        return run_self_test(verbose=True)

    judges = discover_gate_judges()

    total_passed = 0
    total_failed = 0

    # Plan B19a: Check for judge module load failures
    if GATE_LOAD_ERRORS:
        print("\n=== Judge Module Load Failures (Plan B19a) ===")
        for mod_name, err in sorted(GATE_LOAD_ERRORS.items()):
            print(f"  [FAIL] Module '{mod_name}' JUDGE FAILED TO LOAD: {err}")
        total_failed += len(GATE_LOAD_ERRORS)

    if not judges and not GATE_LOAD_ERRORS:
        print("ERROR: No proof gate judges discovered in tools/ops/proof_gates/")
        return 1

    target = args.gate.upper()

    modules_to_test = {}
    if target == "ALL":
        # Deduplicate modules that were indexed with both G1 and G01
        seen = set()
        for g_id, mod in sorted(judges.items()):
            if mod.__name__ not in seen:
                seen.add(mod.__name__)
                modules_to_test[getattr(mod, "GATE", g_id)] = mod
    else:
        if target in judges:
            modules_to_test[target] = judges[target]
        else:
            print(f"ERROR: Unknown gate '{args.gate}'. Discovered gates: {', '.join(sorted(judges.keys()))}")
            return 1

    print(f"=== Running Proof Gate Fixtures for {len(modules_to_test)} gate(s) ===\n")
    for g_id, mod in modules_to_test.items():
        p, f = run_fixtures_for_module(mod, verbose=True)
        total_passed += p
        total_failed += f

    print(f"\nSummary: {total_passed} passed, {total_failed} failed across {len(modules_to_test)} gate(s)")

    # Also run self-test verification
    st_res = run_self_test(verbose=False)
    if st_res != 0:
        print("[FAIL] Harness self-test failed!")
        return 1

    return 0 if total_failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

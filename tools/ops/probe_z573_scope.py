#!/usr/bin/env python3
"""Z-573 Scope Probe: Verify probe_stage8_yield_timeout case B grows pause during execution.

Pins:
  1. tools/ops/probe_stage8_yield_timeout.py exists and parses.
  2. test_command_excluding_yield accepts scratch path for yield file.
  3. Case B updates ZETHUS_GPU_YIELD_FILE during execution (dynamic pause growth).
  4. Timeout budget in Case B (0.4s) is strictly less than child sleep duration (0.7s).
  5. Case D explicitly tests and pins that the one-line mutant paused = 0.0 raises TimeoutExpired.
  6. test_paused_reporting and test_command_excluding_yield pass cleanly on live code.
  7. When paused = 0.0 is injected into run_command_excluding_yield, Case B raises TimeoutExpired (RED).
  8. When yield file pause growth is omitted (paused_s remains 0), Case B raises TimeoutExpired.

Mutants (8/8 caught):
  M1: Case B sets constant pause before execution instead of growing it.
  M2: Timeout budget in Case B increased to 2.0s (survives paused = 0.0).
  M3: Case D mutant check deleted.
  M4: Mutant check D bypassed with pass.
  M5: test_command_excluding_yield parameter scratch removed.
  M6: Case B check inverted (expects timeout instead of exit 0).
  M7: Child code sleep removed (command completes instantly).
  M8: Child code yield file update removed.

Usage:
  python tools/ops/probe_z573_scope.py [--self-test]
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
TARGET_FILE = ROOT / "tools" / "ops" / "probe_stage8_yield_timeout.py"


def run_checks(probe_source: str | None = None) -> list[tuple[str, bool, str]]:
    results: list[tuple[str, bool, str]] = []
    source = probe_source if probe_source is not None else TARGET_FILE.read_text(encoding="utf-8")

    # Pin 1: File exists and parses
    try:
        tree = ast.parse(source)
        results.append(("pin_1_file_parses", True, "AST parsed successfully"))
    except Exception as e:
        results.append(("pin_1_file_parses", False, f"AST parse failed: {e}"))
        return results

    # Pin 2: test_command_excluding_yield signature takes scratch
    has_scratch_arg = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "test_command_excluding_yield":
            arg_names = [a.arg for a in node.args.args]
            if "scratch" in arg_names:
                has_scratch_arg = True
            break
    results.append(("pin_2_takes_scratch", has_scratch_arg, f"args={arg_names if 'arg_names' in locals() else 'None'}"))

    # Pin 3: Dynamic pause growth present in source
    has_dynamic_growth = (
        'json.dump({\'paused_s\': 10.0}' in source or
        '{"paused_s": 10.0}' in source or
        "'paused_s': 10.0" in source or
        "gpu_yield_growth.json" in source
    ) and "ZETHUS_GPU_YIELD_FILE" in source
    results.append(("pin_3_dynamic_growth", has_dynamic_growth, "ZETHUS_GPU_YIELD_FILE updated in child"))

    # Pin 4: Timeout budget (0.4) strictly less than child sleep (0.6 + 0.1 = 0.7)
    budget_tight = "timeout_s=0.4" in source and "time.sleep(0.6)" in source
    results.append(("pin_4_timeout_budget_tight", budget_tight, "timeout_s=0.4 with sleep=0.6s"))

    # Pin 5: Explicit mutant check D present
    has_mutant_check = (
        "_run_command_with_paused_zero_mutant" in source and
        "MUTANT paused = 0.0 times out when wall time exceeds budget" in source
    )
    results.append(("pin_5_mutant_check_present", has_mutant_check, "Case D mutant test present"))

    # Pin 6: Run test_paused_reporting and test_command_excluding_yield directly on current interpreter
    pin_6_pass = False
    pin_6_detail = ""
    with tempfile.TemporaryDirectory() as td:
        scratch = Path(td)
        try:
            # Execute probe's test 1 and test 2 logic in an isolated namespace
            ns: dict = {"ROOT": ROOT, "Path": Path, "sys": sys, "os": os, "json": json,
                        "subprocess": subprocess, "time": time, "__file__": str(TARGET_FILE)}
            exec(source, ns)
            ns["test_paused_reporting"](scratch)
            ns["test_command_excluding_yield"](scratch)
            pin_6_pass = True
            pin_6_detail = "Tests 1 and 2 passed cleanly"
        except Exception as e:
            pin_6_detail = f"Execution failed: {e}"
    results.append(("pin_6_live_tests_pass", pin_6_pass, pin_6_detail))

    # Pin 7: Verify that if paused is hardcoded to 0.0, the growing pause command times out (RED)
    pin_7_pass = False
    with tempfile.TemporaryDirectory() as td:
        scratch = Path(td)
        ns: dict = {"ROOT": ROOT, "Path": Path, "sys": sys, "os": os, "json": json,
                    "subprocess": subprocess, "time": time, "__file__": str(TARGET_FILE)}
        try:
            exec(source, ns)
            yield_file = scratch / "gpu_yield_growth.json"
            yield_file.write_text(json.dumps({"paused_s": 0.0}), encoding="utf-8")
            old_f = os.environ.get("ZETHUS_GPU_YIELD_FILE")
            os.environ["ZETHUS_GPU_YIELD_FILE"] = str(yield_file)
            try:
                child_code = (
                    "import time, json, os\n"
                    "time.sleep(0.1)\n"
                    "p = os.environ['ZETHUS_GPU_YIELD_FILE']\n"
                    "with open(p, 'w', encoding='utf-8') as f:\n"
                    "    json.dump({'paused_s': 10.0}, f)\n"
                    "time.sleep(0.6)\n"
                )
                cmd_sleep = [sys.executable, "-c", child_code]
                ns["_run_command_with_paused_zero_mutant"](cmd_sleep, cwd=ROOT, timeout_s=0.4)
            except subprocess.TimeoutExpired:
                pin_7_pass = True  # Mutant timed out as expected
            finally:
                if old_f is not None:
                    os.environ["ZETHUS_GPU_YIELD_FILE"] = old_f
                else:
                    os.environ.pop("ZETHUS_GPU_YIELD_FILE", None)
        except Exception:
            pin_7_pass = False
    results.append(("pin_7_mutant_paused_zero_raises_timeout", pin_7_pass, "paused=0.0 raises TimeoutExpired"))

    # Pin 8: When yield file pause growth is omitted, command times out
    pin_8_pass = False
    with tempfile.TemporaryDirectory() as td:
        scratch = Path(td)
        from tools.ops.gpu_yield import run_command_excluding_yield
        yield_file = scratch / "static_zero.json"
        yield_file.write_text(json.dumps({"paused_s": 0.0}), encoding="utf-8")
        old_f = os.environ.get("ZETHUS_GPU_YIELD_FILE")
        os.environ["ZETHUS_GPU_YIELD_FILE"] = str(yield_file)
        try:
            cmd_sleep_nogrowth = [sys.executable, "-c", "import time; time.sleep(0.7)"]
            run_command_excluding_yield(cmd_sleep_nogrowth, cwd=ROOT, timeout_s=0.4)
        except subprocess.TimeoutExpired:
            pin_8_pass = True
        finally:
            if old_f is not None:
                os.environ["ZETHUS_GPU_YIELD_FILE"] = old_f
            else:
                os.environ.pop("ZETHUS_GPU_YIELD_FILE", None)
    results.append(("pin_8_no_growth_raises_timeout", pin_8_pass, "static pause with sleep > timeout times out"))

    return results


def run_self_test() -> int:
    source = TARGET_FILE.read_text(encoding="utf-8")
    mutants = {
        "M1_constant_pause": source.replace("gpu_yield_growth.json", "constant_pause_dummy.json").replace(
            "json.dump({'paused_s': 10.0}, f)", "pass"
        ),
        "M2_loose_timeout": source.replace("timeout_s=0.4", "timeout_s=2.0"),
        "M3_delete_mutant_check": source.replace("check(\"MUTANT paused = 0.0 times out when wall time exceeds budget\", timed_out_mutant)", "pass"),
        "M4_suppress_mutant_catch": source.replace("timed_out_mutant = True", "timed_out_mutant = False"),
        "M5_remove_scratch_param": source.replace("def test_command_excluding_yield(scratch: Path) -> None:", "def test_command_excluding_yield() -> None:"),
        "M6_invert_check_b": source.replace("check(\"command with growing pause exits 0\", res_sleep.returncode == 0)", "check(\"command with growing pause exits 0\", res_sleep.returncode != 0)"),
        "M7_remove_child_sleep": source.replace("time.sleep(0.6)", "pass"),
        "M8_remove_yield_file_write": source.replace("json.dump({'paused_s': 10.0}, f)", "pass; # removed update"),
    }

    caught = 0
    print(f"Running self-test over {len(mutants)} mutants...")
    for name, mut_src in mutants.items():
        res = run_checks(mut_src)
        failed_pins = [name for name, passed, _ in res if not passed]
        if failed_pins:
            caught += 1
            print(f"  [MUTANT CAUGHT] {name} -> caught by: {', '.join(failed_pins)}")
        else:
            print(f"  [MUTANT SURVIVED] {name} -> all pins passed!")

    print(f"Self-test result: {caught}/{len(mutants)} mutants caught.")
    return 0 if caught == len(mutants) else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Z-573 Scope Probe")
    parser.add_argument("--self-test", action="store_true", help="Run mutation self-test")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

    results = run_checks()
    all_ok = True
    print("=== probe_z573_scope ===")
    for name, ok, detail in results:
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {name} -- {detail}")
        if not ok:
            all_ok = False

    if all_ok:
        print("ALL PASS (8/8 pins)")
        return 0
    print("SOME CHECKS FAILED")
    return 1


if __name__ == "__main__":
    sys.exit(main())

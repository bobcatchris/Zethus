"""Z-810 Scope Probe: Native C++ SIGABRT Terminate Handler and Report.

Pins:
  pin_1_cli_header: cli.hpp declares kExitTerminate = 70 and install_terminate_report()
  pin_2_cli_cpp_report: cli.cpp implements report_the_abort and install_terminate_report()
  pin_3_main_cpp_installed: main.cpp invokes install_terminate_report() in wmain and main
  pin_4_cmake_registered: native/tests/CMakeLists.txt registers terminate_report_test
  pin_5_test_file_present: native/tests/core/terminate_report_test.cpp has all 3 test cases
  pin_6_exit_words_probe: probe_core_exit_words.py passes cleanly
  pin_7_terminate_test_executes: native_suite.py --targets terminate_report_test passes
  pin_8_native_suite_healthy: native_suite.py full run builds ok and passes

Run:
  python tools/ops/probe_z810_scope.py
  python tools/ops/probe_z810_scope.py --self-test
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CLI_HPP = ROOT / "native" / "core" / "include" / "zethus" / "core" / "cli.hpp"
CLI_CPP = ROOT / "native" / "core" / "src" / "cli.cpp"
MAIN_CPP = ROOT / "native" / "core" / "src" / "main.cpp"
CMAKELISTS = ROOT / "native" / "tests" / "CMakeLists.txt"
TEST_CPP = ROOT / "native" / "tests" / "core" / "terminate_report_test.cpp"


def check(name: str, cond: bool, note: str = "") -> None:
    if not cond:
        print(f"  [FAIL] {name} -- {note}")
        raise AssertionError(f"{name} failed: {note}")
    print(f"  [PASS] {name} -- {note}")


def pin_1_cli_header(text: str | None = None) -> None:
    txt = text if text is not None else CLI_HPP.read_text(encoding="utf-8")
    check("pin_1_const", "inline constexpr int kExitTerminate = 70;" in txt, "kExitTerminate = 70 declared")
    check("pin_1_decl", "void install_terminate_report() noexcept;" in txt, "install_terminate_report declared")


def pin_2_cli_cpp_report(text: str | None = None) -> None:
    txt = text if text is not None else CLI_CPP.read_text(encoding="utf-8")
    check("pin_2_sigabrt", "std::signal(SIGABRT, report_the_abort);" in txt, "SIGABRT signal handler installed")
    check("pin_2_exit", "std::_Exit(kExitTerminate);" in txt, "_Exit(kExitTerminate) called in report_the_abort")
    check("pin_2_log", "[core] terminate:" in txt, "[core] terminate log line formatted")


def pin_3_main_cpp_installed(text: str | None = None) -> None:
    txt = text if text is not None else MAIN_CPP.read_text(encoding="utf-8")
    calls = txt.count("zethus::cli::install_terminate_report();")
    check("pin_3_calls", calls >= 2, f"install_terminate_report called in wmain and main (count={calls})")


def pin_4_cmake_registered(text: str | None = None) -> None:
    txt = text if text is not None else CMAKELISTS.read_text(encoding="utf-8")
    check("pin_4_registered", "zethus_add_test(terminate_report_test" in txt, "terminate_report_test in CMakeLists.txt")


def pin_5_test_file_present(text: str | None = None) -> None:
    if text is None and not TEST_CPP.exists():
        check("pin_5_exists", False, "terminate_report_test.cpp missing")
    txt = text if text is not None else TEST_CPP.read_text(encoding="utf-8")
    check("pin_5_case_throw", "a_throw_on_a_thread_that_nothing_catches" in txt, "throw case present")
    check("pin_5_case_abort", "an_abort_on_a_thread_is_reported" in txt, "abort case present")
    check("pin_5_case_status", "the_terminate_status_is_none_of_the_statuses" in txt, "status uniqueness case present")


def pin_6_exit_words_probe() -> None:
    proc = subprocess.run([sys.executable, str(ROOT / "tools" / "ops" / "probe_core_exit_words.py")], capture_output=True, text=True)
    check("pin_6_exit_words", proc.returncode == 0, f"probe_core_exit_words exit={proc.returncode}")


def pin_7_terminate_test_executes() -> None:
    proc = subprocess.run([sys.executable, str(ROOT / "tools" / "ops" / "native_suite.py"), "--targets", "terminate_report_test"], capture_output=True, text=True)
    check("pin_7_target_runs", proc.returncode == 0 and "1 passed" in proc.stdout, f"native_suite terminate_report_test exit={proc.returncode}")


def pin_8_native_suite_healthy() -> None:
    proc = subprocess.run([sys.executable, str(ROOT / "tools" / "ops" / "native_suite.py")], capture_output=True, text=True)
    check("pin_8_native_suite", proc.returncode == 0 and "build ok" in proc.stdout, f"native_suite full exit={proc.returncode}")


def evaluate_all() -> None:
    print("=== probe_z810_scope ===")
    pin_1_cli_header()
    pin_2_cli_cpp_report()
    pin_3_main_cpp_installed()
    pin_4_cmake_registered()
    pin_5_test_file_present()
    pin_6_exit_words_probe()
    pin_7_terminate_test_executes()
    pin_8_native_suite_healthy()
    print("ALL PASS (8/8 pins)")


def run_self_test() -> int:
    print("Running self-test over 8 mutants...")
    mutants = [
        ("M1_header_decl", lambda: pin_1_cli_header(CLI_HPP.read_text(encoding="utf-8").replace("install_terminate_report", "disabled_report"))),
        ("M2_header_const", lambda: pin_1_cli_header(CLI_HPP.read_text(encoding="utf-8").replace("kExitTerminate = 70", "kExitTerminate = 71"))),
        ("M3_cli_exit_code", lambda: pin_2_cli_cpp_report(CLI_CPP.read_text(encoding="utf-8").replace("std::_Exit(kExitTerminate);", "std::_Exit(1);"))),
        ("M4_cli_signal", lambda: pin_2_cli_cpp_report(CLI_CPP.read_text(encoding="utf-8").replace("SIGABRT", "SIGINT"))),
        ("M5_main_no_call", lambda: pin_3_main_cpp_installed(MAIN_CPP.read_text(encoding="utf-8").replace("install_terminate_report();", "// disabled"))),
        ("M6_cmake_unregistered", lambda: pin_4_cmake_registered(CMAKELISTS.read_text(encoding="utf-8").replace("terminate_report_test", "disabled_test"))),
        ("M7_test_case_deleted", lambda: pin_5_test_file_present(TEST_CPP.read_text(encoding="utf-8").replace("a_throw_on_a_thread_that_nothing_catches", "disabled_case"))),
        ("M8_cli_log_corrupt", lambda: pin_2_cli_cpp_report(CLI_CPP.read_text(encoding="utf-8").replace("[core] terminate:", "[corrupt]:"))),
    ]

    caught = 0
    for name, fn in mutants:
        try:
            fn()
            print(f"  [SURVIVED] {name} did not fail!")
        except AssertionError:
            print(f"  [MUTANT CAUGHT] {name}")
            caught += 1

    print(f"Self-test result: {caught}/{len(mutants)} mutants caught.")
    return 0 if caught == len(mutants) else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true", help="Run self-test against mutant suite")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

    evaluate_all()
    return 0


if __name__ == "__main__":
    sys.exit(main())

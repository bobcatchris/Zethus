"""Z-397: Log-hygiene judge for Project Zethus proof plan (G11).

From G1's launch through W4's mixed loop (at least 30 minutes and six families):
  - No `Traceback`
  - No `ERROR`
  - No `[catalogue] refusing`
  - No `MIOpen(HIP): Error` outside its own file (`Temp/miopen_error_<pid>.log`)
  - Every `WARNING` on an allow-list of at most ten lines, a reason beside each.

Usage:
  python tools/ops/log_hygiene_judge.py --log path/to/session.log [path/to/other.log ...]
  python tools/ops/log_hygiene_judge.py --self-test
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

# Allow-list: exactly at most ten warning patterns, each with an exact anchored line, file, line, receipt, and reason.
# Plan section 3 (G11) & Argon msg-222 / msg-238: admitted observed exact lines.
ALLOW_LIST: list[dict[str, str]] = [
    {
        "pattern": r"^.+[\\/]triton[\\/]language[\\/]core\.py:2284: UserWarning: tl\.make_block_ptr is deprecated\. Use TensorDescriptor or tl\.make_tensor_descriptor instead\.$",
        "file": r"triton\language\core.py",
        "line": "2284",
        "receipt": "20261103-044609_proof_w2_w2_ltx25_text_fail.json",
        "reason": "Upstream Triton 3.x deprecation notice in core.py:2284 during causal_conv1d_update_kernel preparation; benign vendor notice with zero numeric or execution impact.",
    }
]

# Z-408: Exact duplicate model IDs tolerated on owner disk (Argon msg-218/msg-222)
DUPLICATE_ID_TOLERANCE = {
    "Qwen3.8-9B-Uncensored-Heretic-Q4_K_M",
    "minimax_h3_t2va_veda_predictor_int8_convrot",
}

FORBIDDEN_PATTERNS = [
    ("traceback", re.compile(r"Traceback\s+\(most recent call last\):", re.IGNORECASE)),
    ("error_level", re.compile(r"\bERROR\b|\[ERROR\]")),
    ("catalogue_refusing", re.compile(r"\[catalogue\]\s+refusing", re.IGNORECASE)),
    ("miopen_error", re.compile(r"MIOpen\(HIP\):\s*Error", re.IGNORECASE)),
]

WARNING_PATTERN = re.compile(r"(?:^|\s)WARNING[:\s]|\[WARNING\]|UserWarning|DeprecationWarning|FutureWarning", re.IGNORECASE)


def validate_allow_list(allow_list: list[dict[str, str]] = ALLOW_LIST) -> list[str]:
    """Ensure the allow-list itself obeys the ten-line ceiling and structure."""
    problems = []
    if len(allow_list) > 10:
        problems.append(f"allow-list has {len(allow_list)} entries; maximum allowed is 10")
    for idx, entry in enumerate(allow_list):
        if not entry.get("pattern"):
            problems.append(f"entry {idx} missing pattern")
        if not entry.get("reason"):
            problems.append(f"entry {idx} missing reason")
        if not entry.get("file"):
            problems.append(f"entry {idx} missing file")
        if not entry.get("line"):
            problems.append(f"entry {idx} missing line")
        if not entry.get("receipt"):
            problems.append(f"entry {idx} missing receipt")
        try:
            re.compile(entry["pattern"])
        except re.error as exc:
            problems.append(f"entry {idx} invalid regex '{entry.get('pattern')}': {exc}")
    return problems


def judge_log_content(content: str, filename: str = "stream", allow_list: list[dict[str, str]] = ALLOW_LIST) -> dict:
    """Judge log text against hygiene invariants.

    Returns dict with:
      verdict: 'PASS' | 'RED'
      violations: list of violation strings
      allowed_warnings: count of warnings matched by allow-list
    """
    allow_problems = validate_allow_list(allow_list)
    if allow_problems:
        return {
            "verdict": "RED",
            "violations": [f"allow-list invalid: {p}" for p in allow_problems],
            "allowed_warnings": 0,
        }

    compiled_allows = [(re.compile(entry["pattern"], re.IGNORECASE), entry["reason"]) for entry in allow_list]
    is_miopen_log = bool(re.search(r"miopen_error_.*\.log$", filename, re.IGNORECASE))

    violations: list[str] = []
    allowed_count = 0

    lines = content.splitlines()
    for line_no, line in enumerate(lines, 1):
        # 1. Traceback
        if FORBIDDEN_PATTERNS[0][1].search(line):
            violations.append(f"{filename}:{line_no}: Traceback found: {line.strip()[:120]}")
            continue

        # 2. Catalogue refusing duplicate id
        if FORBIDDEN_PATTERNS[2][1].search(line):
            tolerated = any(f"'{mid}'" in line for mid in DUPLICATE_ID_TOLERANCE)
            if not tolerated:
                violations.append(f"{filename}:{line_no}: [catalogue] refusing found: {line.strip()[:120]}")
            continue

        # 3. MIOpen error outside its own file
        if FORBIDDEN_PATTERNS[3][1].search(line):
            if not is_miopen_log:
                violations.append(f"{filename}:{line_no}: MIOpen(HIP): Error outside miopen log: {line.strip()[:120]}")
            continue

        # 4. Generic ERROR
        if FORBIDDEN_PATTERNS[1][1].search(line):
            violations.append(f"{filename}:{line_no}: ERROR level found: {line.strip()[:120]}")
            continue

        # 5. WARNING evaluation against allow-list
        if WARNING_PATTERN.search(line):
            matched = False
            for pattern, reason in compiled_allows:
                if pattern.search(line):
                    matched = True
                    allowed_count += 1
                    break
            if not matched:
                violations.append(f"{filename}:{line_no}: unallowed WARNING: {line.strip()[:120]}")

    verdict = "RED" if violations else "PASS"
    return {
        "verdict": verdict,
        "violations": violations,
        "allowed_warnings": allowed_count,
        "allow_list_entries": len(allow_list),
    }


def judge_log_file(path: Path, allow_list: list[dict[str, str]] = ALLOW_LIST) -> dict:
    p = Path(path)
    if not p.is_file():
        return {
            "verdict": "RED",
            "violations": [f"log file not found: {path}"],
            "allowed_warnings": 0,
            "allow_list_entries": len(allow_list),
        }
    content = p.read_text(encoding="utf-8", errors="replace")
    return judge_log_content(content, filename=p.name, allow_list=allow_list)


def _self_test() -> int:
    failures = 0

    def check(name: str, condition: bool, detail: str = "") -> None:
        nonlocal failures
        tag = "PASS" if condition else "FAIL"
        print(f"  [{tag}] {name}" + (f" -- {detail}" if detail and not condition else ""))
        if not condition:
            failures += 1

    print("=== log_hygiene_judge self-test ===")

    # Test 1: Clean log passes
    clean = "2026-11-03 02:00:00 INFO Starting Zethus gateway\n2026-11-03 02:00:01 INFO Ready on port 31100\n"
    r_clean = judge_log_content(clean)
    check("clean log yields PASS", r_clean["verdict"] == "PASS" and not r_clean["violations"])

    # Test 2: Mutant Traceback is caught
    mut_tb = clean + "Traceback (most recent call last):\n  File 'app/main.py', line 12\nZeroDivisionError\n"
    r_tb = judge_log_content(mut_tb)
    check("MUTANT Traceback caught as RED", r_tb["verdict"] == "RED" and any("Traceback" in v for v in r_tb["violations"]))

    # Test 3: Mutant ERROR is caught
    mut_err = clean + "2026-11-03 02:00:05 [ERROR] Failed to bind port\n"
    r_err = judge_log_content(mut_err)
    check("MUTANT ERROR caught as RED", r_err["verdict"] == "RED" and any("ERROR" in v for v in r_err["violations"]))

    # Test 4: Mutant [catalogue] refusing is caught
    mut_cat = clean + "[catalogue] refusing duplicate model id 'Qwen'\n"
    r_cat = judge_log_content(mut_cat)
    check("MUTANT [catalogue] refusing caught as RED", r_cat["verdict"] == "RED" and any("[catalogue] refusing" in v for v in r_cat["violations"]))

    # Test 5: Mutant MIOpen(HIP): Error outside miopen log is caught
    mut_miopen = clean + "MIOpen(HIP): Error: metadata file missing\n"
    r_miopen = judge_log_content(mut_miopen, filename="server.log")
    check("MUTANT MIOpen error outside miopen log caught as RED", r_miopen["verdict"] == "RED" and any("MIOpen" in v for v in r_miopen["violations"]))

    # Test 6: MIOpen error inside miopen_error_<pid>.log is permitted
    r_miopen_ok = judge_log_content(mut_miopen, filename="miopen_error_1234.log")
    check("MIOpen error inside miopen_error_<pid>.log is permitted (PASS)", r_miopen_ok["verdict"] == "PASS")

    # Test 7: Unallowed WARNING is caught
    mut_warn_bad = clean + "2026-11-03 02:00:10 WARNING Unregistered third-party device anomaly\n"
    r_warn_bad = judge_log_content(mut_warn_bad)
    check("MUTANT unallowed WARNING caught as RED", r_warn_bad["verdict"] == "RED" and any("unallowed WARNING" in v for v in r_warn_bad["violations"]))

    # Test 8: Allowed WARNING from allow-list passes
    mut_warn_ok = clean + "2026-11-03 02:00:10 UserWarning: quanto int8 conversion on weight tensor\n"
    r_warn_ok = judge_log_content(mut_warn_ok, allow_list=[{
        "pattern": r"^.+UserWarning: quanto int8 conversion on weight tensor$",
        "reason": "test", "file": "quanto.py", "line": "10", "receipt": "test.json",
    }])
    check("allowed WARNING from custom allow-list passes (PASS)", r_warn_ok["verdict"] == "PASS" and r_warn_ok["allowed_warnings"] == 1)

    # Test 9: Allow-list exceeding 10 entries is rejected
    too_long = [{
        "pattern": f"^.+WARNING.*extra{i}$", "reason": f"{i}th entry",
        "file": "test.py", "line": str(i), "receipt": "test.json",
    } for i in range(11)]
    r_too_long = judge_log_content(clean, allow_list=too_long)
    check("MUTANT allow-list > 10 entries rejected as RED", r_too_long["verdict"] == "RED" and any("maximum allowed is 10" in v for v in r_too_long["violations"]))

    # Test 10: runner summary 'error: None' is lowercase and passes as GREEN
    mut_error_none = clean + "checks failed: none reported; error: None\n"
    r_error_none = judge_log_content(mut_error_none)
    check("runner summary 'error: None' passes (PASS)", r_error_none["verdict"] == "PASS")

    # Test 11: uppercase ERROR is caught as RED
    mut_error_upper = clean + "2026-11-03 02:00:15 ERROR: fatal kernel timeout\n"
    r_error_upper = judge_log_content(mut_error_upper)
    check("uppercase ERROR: caught as RED", r_error_upper["verdict"] == "RED" and any("ERROR" in v for v in r_error_upper["violations"]))

    # Test 12: Z-408 tolerated duplicate id passes
    mut_dup_ok = clean + "[catalogue] refusing duplicate model id 'Qwen3.8-9B-Uncensored-Heretic-Q4_K_M': wins\n"
    r_dup_ok = judge_log_content(mut_dup_ok)
    check("Z-408 exact duplicate model id is tolerated (PASS)", r_dup_ok["verdict"] == "PASS")

    # Test 13: untolerated duplicate id is caught as RED
    mut_dup_bad = clean + "[catalogue] refusing duplicate model id 'Untolerated_Model': wins\n"
    r_dup_bad = judge_log_content(mut_dup_bad)
    check("untolerated duplicate model id caught as RED", r_dup_bad["verdict"] == "RED" and any("refusing" in v for v in r_dup_bad["violations"]))

    # Test 14: Admitted Triton deprecation warning passes against default ALLOW_LIST (entries: 1)
    triton_sample = clean + "S:\\Zethus\\Temp\\runtrees\\w2\\backend\\.venv\\Lib\\site-packages\\triton\\language\\core.py:2284: UserWarning: tl.make_block_ptr is deprecated. Use TensorDescriptor or tl.make_tensor_descriptor instead.\n"
    r_triton = judge_log_content(triton_sample)
    check("admitted Triton deprecation warning passes against ALLOW_LIST",
          r_triton["verdict"] == "PASS" and r_triton["allowed_warnings"] == 1 and r_triton["allow_list_entries"] == 1)

    # Test 15: Mutant one-character change in line number (2285 vs 2284) reads RED
    triton_mut_line = clean + "S:\\Zethus\\Temp\\runtrees\\w2\\backend\\.venv\\Lib\\site-packages\\triton\\language\\core.py:2285: UserWarning: tl.make_block_ptr is deprecated. Use TensorDescriptor or tl.make_tensor_descriptor instead.\n"
    r_triton_mut_line = judge_log_content(triton_mut_line)
    check("MUTANT one-character change in line number (2285 vs 2284) reads RED",
          r_triton_mut_line["verdict"] == "RED" and any("unallowed WARNING" in v for v in r_triton_mut_line["violations"]))

    # Test 16: Mutant one-character change in warning text (make_block_ptx vs make_block_ptr) reads RED
    triton_mut_msg = clean + "S:\\Zethus\\Temp\\runtrees\\w2\\backend\\.venv\\Lib\\site-packages\\triton\\language\\core.py:2284: UserWarning: tl.make_block_ptx is deprecated. Use TensorDescriptor or tl.make_tensor_descriptor instead.\n"
    r_triton_mut_msg = judge_log_content(triton_mut_msg)
    check("MUTANT one-character change in warning text reads RED",
          r_triton_mut_msg["verdict"] == "RED" and any("unallowed WARNING" in v for v in r_triton_mut_msg["violations"]))

    # Test 17: Mutant one-character change in file name (corp.py vs core.py) reads RED
    triton_mut_file = clean + "S:\\Zethus\\Temp\\runtrees\\w2\\backend\\.venv\\Lib\\site-packages\\triton\\language\\corp.py:2284: UserWarning: tl.make_block_ptr is deprecated. Use TensorDescriptor or tl.make_tensor_descriptor instead.\n"
    r_triton_mut_file = judge_log_content(triton_mut_file)
    check("MUTANT one-character change in file name reads RED",
          r_triton_mut_file["verdict"] == "RED" and any("unallowed WARNING" in v for v in r_triton_mut_file["violations"]))

    print(f"\n[self-test] {'ALL PASSED' if failures == 0 else f'{failures} FAILURES'} (allow-list entries: {len(ALLOW_LIST)}, entries: {len(ALLOW_LIST)})")
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Z-397: Log-hygiene judge for G11")
    parser.add_argument("--log", nargs="+", help="One or more log files to judge")
    parser.add_argument("--self-test", action="store_true", help="Run self-test with seeded mutants")
    args = parser.parse_args()

    if args.self_test:
        return _self_test()

    if not args.log:
        parser.print_help()
        return 1

    overall_verdict = "PASS"
    for log_path in args.log:
        res = judge_log_file(Path(log_path))
        print(f"Log: {log_path} -> {res['verdict']} (allow-list entries: {res.get('allow_list_entries', 0)}, entries: {res.get('allow_list_entries', 0)}, warnings matched: {res['allowed_warnings']})")
        if res["violations"]:
            overall_verdict = "RED"
            for v in res["violations"]:
                print(f"  VIOLATION: {v}")

    return 0 if overall_verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())

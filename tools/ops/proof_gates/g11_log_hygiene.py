"""Z-423 (Plan B18, G11): Log hygiene over a mixed session judge (ZCode-2, Agent-Supervisor).

From G1's launch through W4's mixed loop (at least 30 minutes and six families):
  - Reads every console log listed in Temp/proof/w4_console_path.txt in order (Plan B19b / Argon 07:42, 07:50).
  - A listed file that does not exist reads NO RECEIPT with the path named.
  - Zero Traceback
  - Zero ERROR (\\bERROR\\b, [ERROR])
  - Zero unadmitted [catalogue] refusing lines (Z-408 duplicate model IDs tolerated)
  - Zero MIOpen(HIP): Error lines outside miopen log
  - Every WARNING on an allow-list of at most ten lines, each exact and anchored (B10, B15).
"""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

from .context import Criterion, GateContext, GateResult, compute_gate_verdict

GATE = "G11"
NAME = "Log hygiene over a mixed session"
PRIORITY = "P0"

# Allow-list: exactly at most ten warning patterns, each with an exact anchored line, file, line, receipt, and reason.
# Plan section 3 (G11) & Argon msg-222 / msg-238 / B10 / B15: admitted observed exact lines.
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

WARNING_PATTERN = re.compile(
    r"(?:^|\s)WARNING[:\s]|\[WARNING\]|UserWarning|DeprecationWarning|FutureWarning",
    re.IGNORECASE,
)


def decode_log(raw: bytes) -> str:
    """Mixed encoding decode (UTF-16 with BOM or NUL bytes, UTF-8 otherwise)."""
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16", errors="replace")
    if raw[:3] == b"\xef\xbb\xbf":
        return raw[3:].decode("utf-8", errors="replace")
    if raw and raw[:4000].count(0) > len(raw[:4000]) // 4:
        return raw.decode("utf-16-le", errors="replace")
    return raw.decode("utf-8", errors="replace")


def judge_log_text(
    content: str,
    filename: str = "stream",
    allow_list: list[dict[str, str]] = ALLOW_LIST,
) -> dict[str, Any]:
    compiled_allows = [(re.compile(entry["pattern"], re.IGNORECASE), entry["reason"]) for entry in allow_list]
    is_miopen_log = bool(re.search(r"miopen_error_.*\.log$", filename, re.IGNORECASE))

    traceback_count = 0
    error_count = 0
    cat_refusal_count = 0
    tolerated_duplicates = 0
    miopen_count = 0
    unallowed_warnings = 0
    allowed_warnings = 0
    violations: list[str] = []

    lines = content.splitlines()
    for line_no, line in enumerate(lines, 1):
        # 1. Traceback
        if FORBIDDEN_PATTERNS[0][1].search(line):
            traceback_count += 1
            violations.append(f"{filename}:{line_no}: Traceback found: {line.strip()[:120]}")
            continue

        # 2. Catalogue refusing duplicate id
        if FORBIDDEN_PATTERNS[2][1].search(line):
            tolerated = any(f"'{mid}'" in line for mid in DUPLICATE_ID_TOLERANCE)
            if tolerated:
                tolerated_duplicates += 1
            else:
                cat_refusal_count += 1
                violations.append(f"{filename}:{line_no}: [catalogue] refusing found: {line.strip()[:120]}")
            continue

        # 3. MIOpen error outside its own file
        if FORBIDDEN_PATTERNS[3][1].search(line):
            if not is_miopen_log:
                miopen_count += 1
                violations.append(f"{filename}:{line_no}: MIOpen(HIP): Error outside miopen log: {line.strip()[:120]}")
            continue

        # 4. Generic ERROR level
        if FORBIDDEN_PATTERNS[1][1].search(line):
            error_count += 1
            violations.append(f"{filename}:{line_no}: ERROR level found: {line.strip()[:120]}")
            continue

        # 5. WARNING evaluation against allow-list
        if WARNING_PATTERN.search(line):
            matched = False
            for pattern, reason in compiled_allows:
                if pattern.search(line):
                    matched = True
                    allowed_warnings += 1
                    break
            if not matched:
                unallowed_warnings += 1
                violations.append(f"{filename}:{line_no}: unallowed WARNING: {line.strip()[:120]}")

    return {
        "traceback_count": traceback_count,
        "error_count": error_count,
        "cat_refusal_count": cat_refusal_count,
        "tolerated_duplicates": tolerated_duplicates,
        "miopen_count": miopen_count,
        "unallowed_warnings": unallowed_warnings,
        "allowed_warnings": allowed_warnings,
        "violations": violations,
    }


def judge(ctx: GateContext) -> dict:
    entries = ctx.console_log_entries

    if not entries:
        criteria = [
            Criterion(
                name="Console logs listed in w4_console_path.txt exist",
                bar="at least one console log listed and exists",
                value=None,
                verdict="NO RECEIPT",
                receipt=None,
                detail="No console logs listed in w4_console_path.txt",
            ),
            Criterion("Zero Tracebacks across all logs", "0 Traceback lines", None, "NO RECEIPT", None, "No console logs available"),
            Criterion("Zero ERROR lines across all logs", "0 ERROR lines (\\bERROR\\b, [ERROR])", None, "NO RECEIPT", None, "No console logs available"),
            Criterion("Zero untolerated catalogue duplicate lines", "0 untolerated [catalogue] refusing lines", None, "NO RECEIPT", None, "No console logs available"),
            Criterion("Zero MIOpen(HIP): Error lines", "0 MIOpen(HIP): Error lines in console", None, "NO RECEIPT", None, "No console logs available"),
            Criterion("All WARNING lines on allow-list", f"all WARNINGs admitted in allow-list (<= 10 entries, currently {len(ALLOW_LIST)})", None, "NO RECEIPT", None, "No console logs available"),
        ]
        return GateResult(
            gate=GATE,
            name=NAME,
            priority=PRIORITY,
            verdict="NO RECEIPT",
            criteria=[c.to_dict() for c in criteria],
            detail="G11 NO RECEIPT: No console logs listed in w4_console_path.txt",
            receipt=None,
        ).to_dict()

    missing_files: list[str] = []
    for t_str, lp in entries:
        if not lp.is_file():
            missing_files.append(str(lp))

    if missing_files:
        criteria = [
            Criterion(
                name="Console logs listed in w4_console_path.txt exist",
                bar="all listed console log files exist",
                value=f"missing {len(missing_files)} file(s): {Path(missing_files[0]).name}",
                verdict="NO RECEIPT",
                receipt=Path(missing_files[0]).name,
                detail=f"Listed console log file does not exist: {missing_files[0]}",
            ),
            Criterion("Zero Tracebacks across all logs", "0 Traceback lines", None, "NO RECEIPT", None, "Log files missing"),
            Criterion("Zero ERROR lines across all logs", "0 ERROR lines (\\bERROR\\b, [ERROR])", None, "NO RECEIPT", None, "Log files missing"),
            Criterion("Zero untolerated catalogue duplicate lines", "0 untolerated [catalogue] refusing lines", None, "NO RECEIPT", None, "Log files missing"),
            Criterion("Zero MIOpen(HIP): Error lines", "0 MIOpen(HIP): Error lines in console", None, "NO RECEIPT", None, "Log files missing"),
            Criterion("All WARNING lines on allow-list", f"all WARNINGs admitted in allow-list (<= 10 entries, currently {len(ALLOW_LIST)})", None, "NO RECEIPT", None, "Log files missing"),
        ]
        return GateResult(
            gate=GATE,
            name=NAME,
            priority=PRIORITY,
            verdict="NO RECEIPT",
            criteria=[c.to_dict() for c in criteria],
            detail=f"G11 NO RECEIPT: Listed console log file does not exist: {missing_files[0]}",
            receipt=Path(missing_files[0]).name,
        ).to_dict()

    total_tracebacks = 0
    total_errors = 0
    total_cat_refusals = 0
    total_tolerated_duplicates = 0
    total_miopen = 0
    total_unallowed_warnings = 0
    total_allowed_warnings = 0
    all_violations: list[str] = []

    last_receipt_name = entries[-1][1].name if entries else None

    for t_str, lp in entries:
        try:
            content = decode_log(lp.read_bytes())
        except Exception as exc:
            all_violations.append(f"{lp.name}: read error: {exc}")
            total_errors += 1
            continue

        res = judge_log_text(content, filename=lp.name, allow_list=ALLOW_LIST)
        total_tracebacks += res["traceback_count"]
        total_errors += res["error_count"]
        total_cat_refusals += res["cat_refusal_count"]
        total_tolerated_duplicates += res["tolerated_duplicates"]
        total_miopen += res["miopen_count"]
        total_unallowed_warnings += res["unallowed_warnings"]
        total_allowed_warnings += res["allowed_warnings"]
        all_violations.extend(res["violations"])

    criteria = [
        Criterion(
            name="Console logs listed in w4_console_path.txt exist",
            bar="all listed console log files exist",
            value=f"{len(entries)} logs exist",
            verdict="GREEN",
            receipt=last_receipt_name,
            detail=f"{len(entries)} stack logs listed and verified on disk",
        ),
        Criterion(
            name="Zero Tracebacks across all logs",
            bar="0 Traceback lines",
            value=f"{total_tracebacks} found",
            verdict="GREEN" if total_tracebacks == 0 else "RED",
            receipt=last_receipt_name,
            detail=f"{total_tracebacks} Traceback lines across {len(entries)} logs",
        ),
        Criterion(
            name="Zero ERROR lines across all logs",
            bar="0 ERROR lines (\\bERROR\\b, [ERROR])",
            value=f"{total_errors} found",
            verdict="GREEN" if total_errors == 0 else "RED",
            receipt=last_receipt_name,
            detail=f"{total_errors} ERROR lines across {len(entries)} logs",
        ),
        Criterion(
            name="Zero untolerated catalogue duplicate lines",
            bar="0 untolerated [catalogue] refusing lines",
            value=f"{total_cat_refusals} found ({total_tolerated_duplicates} tolerated)",
            verdict="GREEN" if total_cat_refusals == 0 else "RED",
            receipt=last_receipt_name,
            detail=f"{total_cat_refusals} unadmitted catalogue refusals, {total_tolerated_duplicates} tolerated (Z-408)",
        ),
        Criterion(
            name="Zero MIOpen(HIP): Error lines",
            bar="0 MIOpen(HIP): Error lines in console",
            value=f"{total_miopen} found",
            verdict="GREEN" if total_miopen == 0 else "RED",
            receipt=last_receipt_name,
            detail=f"{total_miopen} MIOpen(HIP): Error lines across {len(entries)} logs",
        ),
        Criterion(
            name="All WARNING lines on allow-list",
            bar=f"all WARNINGs admitted in allow-list (<= 10 entries, currently {len(ALLOW_LIST)})",
            value=f"{total_unallowed_warnings} unallowed ({total_allowed_warnings} allowed)",
            verdict="GREEN" if total_unallowed_warnings == 0 else "RED",
            receipt=last_receipt_name,
            detail=f"{total_unallowed_warnings} unallowed WARNINGs, {total_allowed_warnings} allowed across {len(ALLOW_LIST)} allow-list entries",
        ),
    ]

    verdict = compute_gate_verdict(criteria)
    if verdict == "GREEN":
        detail = (
            f"G11 GREEN: {len(entries)} stack logs scanned: 0 Traceback, 0 ERROR, 0 MIOpen errors, "
            f"0 unadmitted catalogue refusals ({total_tolerated_duplicates} tolerated), "
            f"0 unallowed WARNINGs ({total_allowed_warnings} allowed)"
        )
    elif verdict == "RED":
        v_sample = "; ".join(all_violations[:3])
        detail = (
            f"G11 RED: {len(entries)} stack logs scanned: {total_tracebacks} Traceback, {total_errors} ERROR, "
            f"{total_miopen} MIOpen errors, {total_cat_refusals} catalogue refusals, "
            f"{total_unallowed_warnings} unallowed WARNINGs. First violations: {v_sample}"
        )
    else:
        detail = f"G11 NO RECEIPT: {len(entries)} logs"

    return GateResult(
        gate=GATE,
        name=NAME,
        priority=PRIORITY,
        verdict=verdict,
        criteria=[c.to_dict() for c in criteria],
        detail=detail,
        receipt=last_receipt_name,
    ).to_dict()


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _mk_fixtures() -> list[dict[str, Any]]:
    import tools.ops.proof_gates.bridge_fixtures as bf

    clean_p = bf.console_log("g11_clean.log", [
        "2026-11-03 08:00:00 INFO Starting Zethus gateway",
        "2026-11-03 08:00:01 INFO Ready on port 31100",
    ], encoding="utf-8")

    clean_p2 = bf.console_log("g11_clean_2.log", [
        "2026-11-03 08:05:00 INFO Stack 2 active",
        "2026-11-03 08:05:01 INFO Denoise complete: 17 steps",
    ], encoding="utf-8")

    tb_p = bf.console_log("g11_tb.log", [
        "2026-11-03 08:00:00 INFO Starting Zethus gateway",
        "Traceback (most recent call last):",
        "  File 'main.py', line 10, in <module>",
        "ZeroDivisionError: division by zero",
    ], encoding="utf-8")

    err_p = bf.console_log("g11_err.log", [
        "2026-11-03 08:00:00 [ERROR] The launcher returned 6. The line above names the reason.",
    ], encoding="utf-8")

    cat_ok_p = bf.console_log("g11_cat_ok.log", [
        "[catalogue] refusing duplicate model id 'Qwen3.8-9B-Uncensored-Heretic-Q4_K_M': wins",
    ], encoding="utf-8")

    cat_bad_p = bf.console_log("g11_cat_bad.log", [
        "[catalogue] refusing duplicate model id 'Untolerated-Custom-Model': wins",
    ], encoding="utf-8")

    miopen_p = bf.console_log("g11_miopen.log", [
        "MIOpen(HIP): Error [C:/path/to/heuristics/ai_candidate] failure",
    ], encoding="utf-8")

    warn_bad_p = bf.console_log("g11_warn_bad.log", [
        "WARNING: Unexpected GPU temperature spike",
    ], encoding="utf-8")

    warn_ok_p = bf.console_log("g11_warn_ok.log", [
        r"S:\Zethus\Temp\runtrees\w2\backend\.venv\Lib\site-packages\triton\language\core.py:2284: UserWarning: tl.make_block_ptr is deprecated. Use TensorDescriptor or tl.make_tensor_descriptor instead.",
    ], encoding="utf-8")

    missing_p = Path(clean_p.parent) / "g11_nonexistent_log_file.log"
    if missing_p.is_file():
        missing_p.unlink()

    return [
        {
            "name": "green_clean_console_logs",
            "expected_verdict": "GREEN",
            "console_path_lines": [
                f"2026-11-03T07:45:00-06:00\t{clean_p}",
                f"2026-11-03T07:55:00-06:00\t{clean_p2}",
            ],
            "description": "Two clean logs with zero errors/tracebacks yield GREEN",
        },
        {
            "name": "no_receipt_missing_log",
            "expected_verdict": "NO RECEIPT",
            "console_path_lines": [
                f"2026-11-03T07:45:00-06:00\t{missing_p}",
            ],
            "description": "Listed log file that does not exist yields NO RECEIPT",
        },
        {
            "name": "no_receipt_empty_log_list",
            "expected_verdict": "NO RECEIPT",
            "console_path_lines": [],
            "description": "Empty console log list yields NO RECEIPT",
        },
        {
            "name": "red_traceback_found",
            "expected_verdict": "RED",
            "console_path_lines": [
                f"2026-11-03T07:45:00-06:00\t{tb_p}",
            ],
            "description": "Traceback in log yields RED",
        },
        {
            "name": "red_error_found",
            "expected_verdict": "RED",
            "console_path_lines": [
                f"2026-11-03T07:45:00-06:00\t{err_p}",
            ],
            "description": "ERROR level in log yields RED",
        },
        {
            "name": "green_tolerated_catalogue_duplicate",
            "expected_verdict": "GREEN",
            "console_path_lines": [
                f"2026-11-03T07:45:00-06:00\t{cat_ok_p}",
            ],
            "description": "Z-408 tolerated duplicate model ID yields GREEN",
        },
        {
            "name": "red_untolerated_catalogue_duplicate",
            "expected_verdict": "RED",
            "console_path_lines": [
                f"2026-11-03T07:45:00-06:00\t{cat_bad_p}",
            ],
            "description": "Untolerated catalogue duplicate model ID yields RED",
        },
        {
            "name": "red_miopen_error",
            "expected_verdict": "RED",
            "console_path_lines": [
                f"2026-11-03T07:45:00-06:00\t{miopen_p}",
            ],
            "description": "MIOpen(HIP): Error outside miopen log yields RED",
        },
        {
            "name": "red_unallowed_warning",
            "expected_verdict": "RED",
            "console_path_lines": [
                f"2026-11-03T07:45:00-06:00\t{warn_bad_p}",
            ],
            "description": "Unallowed WARNING yields RED",
        },
        {
            "name": "green_admitted_triton_warning",
            "expected_verdict": "GREEN",
            "console_path_lines": [
                f"2026-11-03T07:45:00-06:00\t{warn_ok_p}",
            ],
            "description": "Admitted Triton deprecation warning yields GREEN",
        },
    ]


FIXTURES = _mk_fixtures()

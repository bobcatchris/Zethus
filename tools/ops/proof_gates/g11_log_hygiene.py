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

from . import log_scope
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

# Z-587: the ONE MIOpen line pair G11 counts as a named noise class instead of an error. It is MIOpen's own library (not repo code)
# looking up its tuning model for one solver on one arch, failing to open the file, and saying so twice per lookup:
#   ...ai_candidate_selection.cpp:63]  Could not open metadata file: gfx1100_ConvHipImplicitGemm3DGroupFwdXdlops_metadata.tn.model
#   ...ai_candidate_selection.cpp:400] Failed to construct CandidateSelectionModel for arch: gfx1100, solver: ConvHipImplicitGemm3DGroupFwdXdlops.
#                                       Exception: <host>:...ai_candidate_selection.cpp:63: Could not open metadata file: <the same file>
# 2,122 such lines (1,061 pairs, 3 of them behind a tqdm prefix on the same physical line) stood in 30 of the 60 W4 logs and in no log after the
# worker's start-up environment switched the lookup off (engine_bridge.py, Z-443). The pattern is pinned to that solver, that arch and that file:
# any other MIOpen(HIP): Error line (another solver, another arch, another exception) is still an error and still reads RED. It is searched, not
# anchored at the line start, because tqdm's progress bar shares the physical line. The count and the exact patterns ride on the gate's result.
_MIOPEN_HEUR_HEAD = r"MIOpen\(HIP\): Error \[[^\]\r\n]*[\\/]miopen[\\/]src[\\/]conv[\\/]heuristics[\\/]ai_candidate_selection\.cpp:"
_MIOPEN_HEUR_FILE = r"gfx1100_ConvHipImplicitGemm3DGroupFwdXdlops_metadata\.tn\.model"
MIOPEN_HEURISTIC_NOISE: dict[str, re.Pattern[str]] = {
    "could_not_open_metadata_file": re.compile(
        _MIOPEN_HEUR_HEAD + r"63\] Could not open metadata file: " + _MIOPEN_HEUR_FILE + r"$"),
    "failed_to_construct_candidate_selection_model": re.compile(
        _MIOPEN_HEUR_HEAD + r"400\] Failed to construct CandidateSelectionModel for arch: gfx1100, solver: ConvHipImplicitGemm3DGroupFwdXdlops\. "
        r"Exception: [^\s:]+:[^\r\n]*[\\/]miopen[\\/]src[\\/]conv[\\/]heuristics[\\/]ai_candidate_selection\.cpp:63: "
        r"Could not open metadata file: " + _MIOPEN_HEUR_FILE + r"$"),
}

# Z-587: a window's own list of logs. G11 over the whole append-only Temp/proof/w4_console_path.txt can never read GREEN once an early log holds
# a line the product no longer writes. A window names the logs it owns (file names or full paths, comma separated) in the environment variable
# below or through judge(ctx, window_logs=[...]); unset or empty keeps today's reading of every listed log. A named log that is not in the
# listing, or not on disk, reads NO RECEIPT with the name given (never silently skipped).
WINDOW_LOGS_ENV = "ZETHUS_G11_WINDOW_LOGS"


def select_window_entries(entries: list[tuple[str, Path]], names: list[str] | None) -> tuple[list[tuple[str, Path]], list[str]]:
    """The listing's entries a window names, in the listing's order, and the names the listing does not have."""
    wanted = [n.strip() for n in (names or []) if n and n.strip()]
    if not wanted:
        return list(entries), []
    low = [w.lower() for w in wanted]
    picked = [(t, p) for t, p in entries if p.name.lower() in low or str(p).lower() in low]
    have = {p.name.lower() for _, p in picked} | {str(p).lower() for _, p in picked}
    return picked, [w for w, lw in zip(wanted, low) if lw not in have]


def window_names_from_env(environ: dict[str, str] | None = None) -> list[str]:
    import os
    raw = (environ if environ is not None else os.environ).get(WINDOW_LOGS_ENV, "")
    return [n.strip() for n in raw.split(",") if n.strip()]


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
    miopen_noise = {name: 0 for name in MIOPEN_HEURISTIC_NOISE}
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

        # 3a. Z-587: the pinned MIOpen heuristic-model lookup pair is a named, counted noise class (printed on the result, never dropped silently)
        noise_name = next((name for name, pat in MIOPEN_HEURISTIC_NOISE.items() if pat.search(line)), None)
        if noise_name is not None:
            miopen_noise[noise_name] += 1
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
        "miopen_noise": miopen_noise,
        "unallowed_warnings": unallowed_warnings,
        "allowed_warnings": allowed_warnings,
        "violations": violations,
    }


def judge(ctx: GateContext, window_logs: list[str] | None = None) -> dict:
    """Z-640: the logs the active log scope names (log_scope.py); an explicit list (the argument, then ZETHUS_G11_WINDOW_LOGS) still wins.
    The archive scope names every listed log, so nothing moves until a window is named."""
    sc = log_scope.resolve(ctx)
    if sc.error:
        crit_names = ("Console logs listed in w4_console_path.txt exist", "Zero Tracebacks across all logs", "Zero ERROR lines across all logs",
                      "Zero untolerated catalogue duplicate lines", "Zero MIOpen(HIP): Error lines", "All WARNING lines on allow-list")
        why = f"log scope {sc.id}: {sc.error}"
        return GateResult(GATE, NAME, PRIORITY, "NO RECEIPT",
                          [Criterion(n, "a readable log scope", None, "NO RECEIPT", None, why).to_dict() for n in crit_names],
                          f"G11 NO RECEIPT: {why} {sc.label}", None).to_dict()
    names = window_logs if window_logs is not None else (window_names_from_env() or sc.console_logs)
    res = _judge(ctx, names)
    res["detail"] = f"{res['detail']} {sc.label}"
    return res


def _judge(ctx: GateContext, names: list[str] | None) -> dict:
    # Z-587: a window may name the logs it owns (see WINDOW_LOGS_ENV); none named reads every listed log, as before.
    entries, unlisted = select_window_entries(ctx.console_log_entries, names)

    if not entries and not unlisted:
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

    missing_files: list[str] = [f"{n} (named by the window, not in w4_console_path.txt)" for n in unlisted]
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
    total_noise = {name: 0 for name in MIOPEN_HEURISTIC_NOISE}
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
        for noise_name, n in res["miopen_noise"].items():
            total_noise[noise_name] += n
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
            name="MIOpen heuristic-model lookup noise (named class, counted)",
            bar="the pinned pair (ai_candidate_selection.cpp:63 and :400, gfx1100, ConvHipImplicitGemm3DGroupFwdXdlops) is counted and printed, never dropped; every other MIOpen(HIP): Error line is the row above",
            value=f"{sum(total_noise.values())} lines ({total_noise['could_not_open_metadata_file']} could-not-open-metadata, "
                  f"{total_noise['failed_to_construct_candidate_selection_model']} failed-to-construct)",
            verdict="GREEN",
            receipt=last_receipt_name,
            detail="noise class, not an error; patterns: " + " | ".join(f"{k}: {p.pattern}" for k, p in MIOPEN_HEURISTIC_NOISE.items()),
            tag="noise-class",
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
            f"0 unallowed WARNINGs ({total_allowed_warnings} allowed); "
            f"MIOpen heuristic-lookup noise (named class): {sum(total_noise.values())} lines"
        )
    elif verdict == "RED":
        v_sample = "; ".join(all_violations[:3])
        detail = (
            f"G11 RED: {len(entries)} stack logs scanned: {total_tracebacks} Traceback, {total_errors} ERROR, "
            f"{total_miopen} MIOpen errors, {total_cat_refusals} catalogue refusals, "
            f"{total_unallowed_warnings} unallowed WARNINGs; "
            f"MIOpen heuristic-lookup noise (named class): {sum(total_noise.values())} lines. First violations: {v_sample}"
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

# Z-587: the two observed lines, verbatim from w4stack43_console.log:303 and :305.
NOISE_LINE_A = (
    "MIOpen(HIP): Error [C:/home/runner/_work/TheRock/TheRock/rocm-libraries/projects/miopen/src/conv/heuristics/ai_candidate_selection.cpp:63] "
    "Could not open metadata file: gfx1100_ConvHipImplicitGemm3DGroupFwdXdlops_metadata.tn.model"
)
NOISE_LINE_B = (
    "MIOpen(HIP): Error [C:/home/runner/_work/TheRock/TheRock/rocm-libraries/projects/miopen/src/conv/heuristics/ai_candidate_selection.cpp:400] "
    "Failed to construct CandidateSelectionModel for arch: gfx1100, solver: ConvHipImplicitGemm3DGroupFwdXdlops. "
    "Exception: DESKTOP-RDMG8L5:C:/home/runner/_work/TheRock/TheRock/rocm-libraries/projects/miopen/src/conv/heuristics/ai_candidate_selection.cpp:63: "
    "Could not open metadata file: gfx1100_ConvHipImplicitGemm3DGroupFwdXdlops_metadata.tn.model"
)


def self_test(make_ctx) -> list[str]:
    """Z-587: the window list. Returns the failures (an empty list is a pass).
    make_ctx(console_path_lines) -> GateContext is supplied by the caller: the probe builds the fixture context
    (tools/ops/probe_g11_amend_mutants.py), so this gate names no root of its own (Z-563 hermetic pin).
    Run: python -B tools/ops/probe_g11_amend_mutants.py   (CPU only; writes four small files under the fixtures directory)."""
    import os
    import tools.ops.proof_gates.bridge_fixtures as bf

    fails: list[str] = []

    def expect(label: str, ok: bool, got: Any = None) -> None:
        if not ok:
            fails.append(f"{label}: got {got!r}")

    a = bf.console_log("g11_win_a.log", ["2026-11-03 08:00:00 INFO a is clean"], encoding="utf-8")
    b = bf.console_log("g11_win_b.log", ["2026-11-03 08:00:00 INFO b is clean", NOISE_LINE_A, NOISE_LINE_B], encoding="utf-8")
    c = bf.console_log("g11_win_c.log", ["[ERROR] The launcher returned -1. The line above names the reason."], encoding="utf-8")
    d = bf.console_log("g11_win_d.log", ["Traceback (most recent call last):", "ValueError: x"], encoding="utf-8")
    lines = [f"2026-11-03T07:4{i}:00-06:00\t{p}" for i, p in enumerate((a, b, c, d))]
    ctx = make_ctx(lines)
    saved = os.environ.pop(WINDOW_LOGS_ENV, None)
    try:
        # no window named: every listed log is read, as today (c and d are red)
        res = judge(ctx)
        expect("no window named reads every listed log", res["verdict"] == "RED" and "1 Traceback" in res["detail"] and "1 ERROR" in res["detail"], res["detail"])
        # a window naming the clean and the noisy log reads GREEN and prints the noise count
        res = judge(ctx, window_logs=["g11_win_a.log", "g11_win_b.log"])
        expect("a window of the clean and the noisy log reads GREEN", res["verdict"] == "GREEN" and "2 lines" in res["detail"], (res["verdict"], res["detail"]))
        # a full path names a log too, and the order is the listing's, not the window's
        picked, unlisted = select_window_entries(ctx.console_log_entries, [str(b), "G11_WIN_A.LOG"])
        expect("full path and name match, listing order kept", [p.name for _, p in picked] == ["g11_win_a.log", "g11_win_b.log"] and unlisted == [], (picked, unlisted))
        # a window that includes the Traceback log is still RED
        res = judge(ctx, window_logs=["g11_win_a.log", "g11_win_d.log"])
        expect("a window that names the Traceback log reads RED", res["verdict"] == "RED" and "1 Traceback" in res["detail"], res["detail"])
        # a named log the listing does not have reads NO RECEIPT and the name is given
        res = judge(ctx, window_logs=["g11_win_a.log", "g11_win_zzz.log"])
        expect("an unlisted name reads NO RECEIPT and is named", res["verdict"] == "NO RECEIPT" and "g11_win_zzz.log" in res["detail"], (res["verdict"], res["detail"]))
        res = judge(ctx, window_logs=["g11_win_zzz.log"])
        expect("a window of only unlisted names reads NO RECEIPT", res["verdict"] == "NO RECEIPT" and "g11_win_zzz.log" in res["detail"], (res["verdict"], res["detail"]))
        # the environment variable names the window when no argument does
        expect("the environment list parses", window_names_from_env({WINDOW_LOGS_ENV: " g11_win_a.log, g11_win_b.log ,"}) == ["g11_win_a.log", "g11_win_b.log"])
        os.environ[WINDOW_LOGS_ENV] = "g11_win_a.log,g11_win_b.log"
        res = judge(ctx)
        expect("the environment window reads GREEN", res["verdict"] == "GREEN", (res["verdict"], res["detail"]))
        os.environ[WINDOW_LOGS_ENV] = ""
        expect("an empty environment window reads every listed log", judge(ctx)["verdict"] == "RED")
    finally:
        os.environ.pop(WINDOW_LOGS_ENV, None)
        if saved is not None:
            os.environ[WINDOW_LOGS_ENV] = saved
    return fails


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

    # Z-587: the observed MIOpen heuristic-model lookup pair (w4stack43_console.log:303 and :305), a tqdm-prefixed copy (w4stack89:319), and near-misses.
    heur_a = NOISE_LINE_A
    heur_b = NOISE_LINE_B
    noise_p = bf.console_log("g11_miopen_noise.log", [
        "2026-11-03 08:00:00 INFO Starting Zethus gateway",
        heur_a, heur_b,
        "Buffered 46 messages to file: DESKTOP-RDMG8L5:S:\\Zethus\\Temp\\miopen_error_19988.log",
        heur_a, heur_b,
        "VAE Encoding:   0%|          | 0/3 [00:00<?, ?tiles/s]" + heur_a,
    ], encoding="utf-8")
    noise_tb_p = bf.console_log("g11_miopen_noise_traceback.log", [
        heur_a, heur_b,
        "Traceback (most recent call last):",
        "  File 'worker.py', line 1254, in run_job",
        "ValueError: Unsupported video tensor shape: (3, 9, 1, 384, 640)",
        heur_a, heur_b,
    ], encoding="utf-8")
    noise_launcher_p = bf.console_log("g11_miopen_noise_launcher.log", [
        heur_a, heur_b,
        "[ERROR] The launcher returned -1. The line above names the reason.",
    ], encoding="utf-8")
    other_solver_p = bf.console_log("g11_miopen_other_solver.log", [
        heur_a.replace("ConvHipImplicitGemm3DGroupFwdXdlops", "ConvHipImplicitGemmGroupFwdXdlops"),
    ], encoding="utf-8")
    other_arch_p = bf.console_log("g11_miopen_other_arch.log", [
        heur_a.replace("gfx1100", "gfx1030"),
    ], encoding="utf-8")
    other_exc_p = bf.console_log("g11_miopen_other_exception.log", [
        heur_b.split("Exception:")[0] + "Exception: DESKTOP-RDMG8L5:C:/x/ai_candidate_selection.cpp:99: model file is corrupt",
    ], encoding="utf-8")
    other_line_p = bf.console_log("g11_miopen_other_line.log", [
        heur_a.replace("cpp:63]", "cpp:64]"),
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
        # Z-587: the MIOpen heuristic-lookup pair is a named, counted noise class.
        {
            "name": "green_miopen_heuristic_noise_is_a_named_counted_class",
            "expected_verdict": "GREEN",
            "console_path_lines": [f"2026-11-03T07:45:00-06:00\t{noise_p}"],
            "expected_text": ["MIOpen heuristic-model lookup noise", "5 lines (3 could-not-open-metadata, 2 failed-to-construct)", "ai_candidate_selection", "noise-class"],
            "forbidden_text": ["outside miopen log"],
            "description": "Five pinned lines (one behind a tqdm prefix) read GREEN and are counted and printed, the 'Buffered N messages' line is not an error",
        },
        {
            "name": "red_a_real_traceback_beside_miopen_noise",
            "expected_verdict": "RED",
            "console_path_lines": [f"2026-11-03T07:45:00-06:00\t{noise_tb_p}"],
            "expected_text": ["1 Traceback", "Traceback found"],
            "description": "Noise on both sides of a real Traceback: the Traceback still reads RED",
        },
        {
            "name": "red_the_launcher_error_beside_miopen_noise",
            "expected_verdict": "RED",
            "console_path_lines": [f"2026-11-03T07:45:00-06:00\t{noise_launcher_p}"],
            "expected_text": ["1 ERROR", "ERROR level found"],
            "description": "Noise before the launcher's ERROR line: the ERROR line still reads RED",
        },
        {
            "name": "red_noise_class_is_pinned_to_its_solver",
            "expected_verdict": "RED",
            "console_path_lines": [f"2026-11-03T07:45:00-06:00\t{other_solver_p}"],
            "expected_text": ["1 MIOpen errors"],
            "description": "The same lookup line for another solver is not the named class",
        },
        {
            "name": "red_noise_class_is_pinned_to_its_arch",
            "expected_verdict": "RED",
            "console_path_lines": [f"2026-11-03T07:45:00-06:00\t{other_arch_p}"],
            "expected_text": ["1 MIOpen errors"],
            "description": "The same lookup line for another arch is not the named class",
        },
        {
            "name": "red_noise_class_is_pinned_to_its_exception",
            "expected_verdict": "RED",
            "console_path_lines": [f"2026-11-03T07:45:00-06:00\t{other_exc_p}"],
            "expected_text": ["1 MIOpen errors"],
            "description": "A 'Failed to construct' line whose exception is not the missing metadata file is not the named class",
        },
        {
            "name": "red_noise_class_is_pinned_to_its_source_line",
            "expected_verdict": "RED",
            "console_path_lines": [f"2026-11-03T07:45:00-06:00\t{other_line_p}"],
            "expected_text": ["1 MIOpen errors"],
            "description": "A line from another place in ai_candidate_selection.cpp is not the named class",
        },
    ]


FIXTURES = _mk_fixtures()


def _scope_fixtures() -> list[dict]:
    """Z-640: the log scope (log_scope.py) the judge reads. The archive scope is every listed log; a window names its logs by file name."""
    import tools.ops.proof_gates.bridge_fixtures as bf
    clean = bf.console_log("g11_scope_clean.log", ["2026-11-03 08:00:00 INFO Stack active", "2026-11-03 08:00:01 INFO Denoise complete: 17 steps"], encoding="utf-8")
    old = bf.console_log("g11_scope_old.log", ["2026-11-03 07:00:00 INFO Starting", "Traceback (most recent call last):", "  File 'main.py', line 1, in <module>",
                                               "ZeroDivisionError: division by zero"], encoding="utf-8")
    lines = [f"2026-11-03T07:45:00-06:00\t{old}", f"2026-11-03T08:45:00-06:00\t{clean}"]

    def reg(active, scopes, schema="zethus.log-scopes/1"):
        return {"filename": "log_scopes.json", "created": "2026-11-03T07:00:00Z", "schema": schema, "active": active, "scopes": scopes}

    archive = {"archive": {"description": "every listed log", "launch_receipts": "all", "console_logs": "all"}}
    return [
        {"name": "red_z640_archive_scope_reads_every_listed_log", "expected_verdict": "RED", "console_path_lines": lines,
         "receipts": [reg("archive", archive)], "expected_text": ["2 stack logs scanned", "1 Traceback", "[scope: archive]"],
         "description": "Z-640 (b): the archive scope is named and reads today's every listed log, the old Traceback log included"},
        {"name": "green_z640_window_scope_reads_only_the_logs_it_names", "expected_verdict": "GREEN", "console_path_lines": lines,
         "receipts": [reg("win", {**archive, "win": {"launch_receipts": "all", "console_logs": [clean.name]}})],
         "expected_text": ["1 stack logs scanned", "[scope: win]"], "forbidden_text": ["1 Traceback", "2 stack logs"],
         "description": "Z-640 (a): a window naming the clean log by file name reads GREEN over that log alone; the old log is not read"},
        {"name": "red_z640_window_scope_naming_the_traceback_log_still_reads_red", "expected_verdict": "RED", "console_path_lines": lines,
         "receipts": [reg("win", {"win": {"launch_receipts": "all", "console_logs": [old.name, clean.name]}})],
         "expected_text": ["1 Traceback", "[scope: win]"], "description": "Z-640: a window is no hiding place; naming the Traceback log reads it"},
        {"name": "no_receipt_z640_window_names_a_log_the_listing_lacks", "expected_verdict": "NO RECEIPT", "console_path_lines": lines,
         "receipts": [reg("win", {"win": {"launch_receipts": "all", "console_logs": [clean.name, "g11_scope_missing.log"]}})],
         "expected_text": ["g11_scope_missing.log", "[scope: win]"], "description": "Z-640: a named log the listing does not have reads NO RECEIPT with the name given, never skipped"},
        {"name": "no_receipt_z640_active_scope_not_in_the_registry", "expected_verdict": "NO RECEIPT", "console_path_lines": lines,
         "receipts": [reg("w10", archive)], "expected_text": ["scope 'w10' is not in log_scopes.json"], "forbidden_text": ["stack logs scanned"],
         "description": "Z-640: an active scope the registry does not hold fails closed; it never falls back to the archive"},
        {"name": "no_receipt_z640_window_scope_with_an_empty_list", "expected_verdict": "NO RECEIPT", "console_path_lines": lines,
         "receipts": [reg("win", {"win": {"launch_receipts": "all", "console_logs": []}})], "expected_text": ["non-empty list"],
         "description": "Z-640 (a): an empty list names nothing, which is no window identity; there is no 'newest' form"},
        {"name": "no_receipt_z640_registry_of_another_schema", "expected_verdict": "NO RECEIPT", "console_path_lines": lines,
         "receipts": [reg("archive", archive, schema="zethus.log-scopes/0")], "expected_text": ["is not a zethus.log-scopes/1 registry"],
         "description": "Z-640: a registry of another schema is not read"},
    ]


FIXTURES += _scope_fixtures()


if __name__ == "__main__":
    import sys

    # The window-list self-test needs a fixture context, which the probe builds (see self_test's docstring).
    print("g11 window-list self-test runs through tools/ops/probe_g11_amend_mutants.py")
    sys.exit(2)
"""Z-338: no script may assign to a PowerShell automatic variable, and CI says so.

The live shared-memory guard read **zero for every process for six days** because an embedded
PowerShell script assigned to `$pid`:

    $pid = $_.ProcessId      # PowerShell keeps $pid read-only

The assignment failed, the instance filter threw, and the sums coerced to 0. Nothing in CI refused
it, so it shipped and stayed until Cursor read the guard's output. The automatic variables are
PowerShell's own, not a script's to name: `$pid $pwd $home $host $error $input $args $matches $this`.

This scans the two places such a script can hide - a `.ps1` file, or PowerShell text embedded in a
Python string under `backend/` and `tools/` - and names file and line.

**The one exemption, and why it retires itself.** Z-333's fix is off main while leg G holds it
(msg-152), so `backend/app/engine/rocm_pacing.py` still carries the `$pid` assignment. It is listed
in `PENDING` with that reason, and the check **fails when a pending file no longer has a match** -
so the moment Z-333 lands, this probe goes red until the exemption is deleted. An exemption that
cannot outlive its reason.

    python tools/ops/probe_powershell_automatic_vars.py
    python tools/ops/probe_powershell_automatic_vars.py --self-test
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AUTOMATIC = ("pid", "pwd", "home", "host", "error", "input", "args", "matches", "this")

# $pid = ... , $PID = ..., but not $env:PID = ..., ${pid}, $pid -eq, $pid !=, $pid +=, or $pid2
ASSIGN = re.compile(r"\$(%s)\s*=(?![=\-+])" % "|".join(AUTOMATIC), re.IGNORECASE)

# file -> why it is still allowed to carry one
PENDING = {
    # Z-333's fix is in this slice (backend/app/engine/rocm_pacing.py renames $pid to $proc), so the exemption it needed
    # while the fix was held (msg-152) is retired here: the check fails on a pending file with no match, and this slice
    # must not leave one. If the fix is ever reverted again, the exemption has to come back with it.
}

# where the scan looks: .ps1 anywhere tracked, and .py under these (PowerShell is embedded as text)
PS1_ROOTS = (ROOT,)
PY_ROOTS = (ROOT / "backend", ROOT / "tools")
SKIP_DIRS = {".git", "Temp", "node_modules", "outputs", "graphify-out", "graph-vault", ".venv", "__pycache__"}


def _files(roots, suffix: str):
    for root in roots:
        if not root.is_dir():
            continue
        for path in root.rglob(f"*{suffix}"):
            try:
                rel_parts = path.relative_to(ROOT).parts[:-1]
            except ValueError:
                rel_parts = path.parts[:-1]
            # the skip test is on the path INSIDE the tree: a worktree lives under Temp, so the
            # absolute path would carry "Temp" for every file and skip the whole scan
            if any(part in SKIP_DIRS for part in rel_parts):
                continue
            yield path


def scan(paths) -> list[tuple[str, int, str]]:
    """(relative file, line number, the variable) for every assignment to an automatic variable."""
    found: list[tuple[str, int, str]] = []
    for path in paths:
        if path.name == "probe_powershell_automatic_vars.py":
            continue          # this file must quote the pattern it refuses; it is not a script
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for lineno, line in enumerate(text.split("\n"), 1):
            code = line.split("#", 1)[0] if not path.suffix == ".py" else line
            for match in ASSIGN.finditer(code):
                found.append((str(path.relative_to(ROOT)).replace("\\", "/"), lineno, match.group(1).lower()))
    return found


def judge(found) -> list[str]:
    """Problems: an unexcused assignment, and an excuse that no longer applies."""
    problems = []
    seen_pending = set()
    for rel, lineno, var in found:
        if rel in PENDING:
            seen_pending.add(rel)
            continue
        problems.append(f"{rel}:{lineno}: assigns ${var}, which PowerShell keeps read-only")
    for rel, why in PENDING.items():
        if rel not in seen_pending:
            problems.append(f"{rel}: listed as pending ({why}) but no assignment was found - "
                            f"delete the exemption")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description="Z-338: no assignment to a PowerShell automatic variable")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--no-exemptions", action="store_true",
                    help="ignore PENDING, so a tree that still carries the pre-fix text goes red "
                         "(this is how the gate is shown to bite)")
    args = ap.parse_args()

    if args.self_test:
        failures = 0

        def check(what: str, ok: bool, detail: str = "") -> None:
            nonlocal failures
            print(f"  [{'PASS' if ok else 'FAIL'}] {what}" + ("" if ok else f" -- {detail}"))
            failures += 0 if ok else 1

        tmp = ROOT / "Temp" / "z338_selftest"
        tmp.mkdir(parents=True, exist_ok=True)

        # the pre-fix _SHARED_QUERY, as it stood before Z-333
        before = tmp / "before.ps1"
        before.write_text('$p = Get-Process | Where-Object { $pid = $_.ProcessId }\n', encoding="utf-8")
        found = scan([before])
        check("RED on the shape _SHARED_QUERY had (an assignment to $pid is found)", len(found) == 1, str(found))

        # the fixed query: the variable is renamed, so nothing is found
        after = tmp / "after.ps1"
        after.write_text('$p = Get-Process | Where-Object { $procId = $_.ProcessId }\n', encoding="utf-8")
        check("GREEN on the fixed shape ($procId, not $pid)", scan([after]) == [], str(scan([after])))

        # the things that must NOT be reported
        benign = tmp / "benign.ps1"
        benign.write_text("\n".join([
            '$env:PID = "1"',            # environment, not the automatic variable
            'if ($pid -eq 5) { }',       # comparison, not an assignment
            'if ($pid -ne 5) { }',
            'Write-Output "$pid"',       # a read is fine
            '${pid} = 5',                # braced form is a different name
        ]) + "\n", encoding="utf-8")
        check("benign lines are not reported (env, comparison, read, braced)",
              scan([benign]) == [], str(scan([benign])))

        # the excuse retires itself (tested against a synthetic pending entry)
        try:
            PENDING["synthetic/retired_exemption.py"] = "retired reason"
            check("an exemption with no assignment left is a problem (it cannot outlive its reason)",
                  any("delete the exemption" in p for p in judge([])), str(judge([])))
        finally:
            PENDING.pop("synthetic/retired_exemption.py", None)

        # a mutant: put the assignment back in a tracked-looking path
        mutant = tmp / "mutant.py"
        mutant.write_text('QUERY = r"""$pid = $_.ProcessId"""\n', encoding="utf-8")
        check("MUTANT: an assignment inside a Python-embedded script is found",
              len(scan([mutant])) == 1, str(scan([mutant])))

        print(f"\n[self-test] {'all caught' if not failures else str(failures) + ' did not behave'}")
        return 1 if failures else 0

    assert "pid" in AUTOMATIC, "AUTOMATIC variables set must include 'pid'"
    assert len(PY_ROOTS) > 0 and len(PS1_ROOTS) > 0, "Scan roots cannot be empty"
    if args.no_exemptions:
        PENDING.clear()
    paths = list(_files(PS1_ROOTS, ".ps1")) + list(_files(PY_ROOTS, ".py"))
    assert len(paths) >= 100, f"scanned file floor breached: {len(paths)} < 100"
    found = scan(paths)
    problems = judge(found)
    print(f"Z-338: scanned {len(paths)} file(s) (.ps1 and .py); {len(found)} assignment(s) to an "
          f"automatic variable, {len(PENDING)} exempted")
    for problem in problems:
        print(f"[FAIL] {problem}")
    if not problems:
        print("[PASS] no assignment to a PowerShell automatic variable")
    receipts = ROOT / "outputs" / "receipts"
    receipts.mkdir(parents=True, exist_ok=True)
    (receipts / f"{time.strftime('%Y%m%d-%H%M%S')}_z338_ps_automatic_vars.json").write_text(json.dumps({
        "task": "Z-338 no assignment to a PowerShell automatic variable", "agent": "ZCode-1: Agent-Bridge",
        "verdict": "PASS" if not problems else "FAIL", "files_scanned": len(paths),
        "assignments": [{"file": f, "line": n, "var": v} for f, n, v in found],
        "problems": problems}, indent=2), encoding="utf-8")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())

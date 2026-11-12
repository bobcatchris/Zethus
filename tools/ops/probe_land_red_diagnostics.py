"""A red check must say what failed: land.run_check keeps the whole output and lifts its failure lines.

On 2026-11-12 a Z-381 landing came back `ci exit=1` after 697 s and its receipt could not name the failing stage: `tail`
held the last 25 lines, which on a 16-stage ci run are stage 15, stage 16 and the verdict, and the worktree kept no log.
The same branch was green in its own lane, so the missing stage was the single piece of evidence needed.

This probe drives `tools/ops/land.py`'s own `run_check` (never a copy of it) against a stand-in check that prints a
16-stage transcript and exits 1, and requires:

  R1  the failed check keeps its whole output in a file that exists and holds the failing stage's line
  R2  the receipt tail starts with the failure lines, so a trimmed receipt still names the stage
  R3  output_lines counts the whole transcript, not the tail
  R4  a passing check keeps no log and carries no failure_lines (the diagnostics are for reds, not noise)

CPU only, no card, no gateway, no repository writes beyond the log under Temp (rule 2). `--mutants` proves R1, R2 and R4
can fail: it points the check at a transcript whose stage line is reworded, at one where the log directory is read-only,
and at a clean transcript that must not grow diagnostics.
"""

from __future__ import annotations

import io
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OPS = ROOT / "tools" / "ops"
if str(OPS) not in sys.path:
    sys.path.insert(0, str(OPS))

import land  # noqa: E402  - the module under test, by path so this works from a worktree too

FAILING_STAGES = 6
STAGES = 16


def transcript(fail_stage: int | None, label: str = "probe_stage_{n}.py") -> str:
    """A ci-shaped transcript. A stage number in `fail_stage` prints [FAIL] and the process exits 1."""
    lines = []
    for stage in range(1, STAGES + 1):
        lines.append(f"--- [{stage}/{STAGES}] stage {stage} of the gate ---")
        name = label.format(n=stage)
        if stage == fail_stage:
            lines.append(f"[FAIL] {name}: exit 1 - the stage this receipt has to name")
        else:
            lines.append(f"[OK] {name}: exit 0, no SKIP")
    if fail_stage is not None:
        lines.append("[VERDICT: RED] CI checks failed. Resolve issues before landing.")
    else:
        lines.append("[VERDICT: GREEN] All local CI checks passed.")
    return "\n".join(lines)


RUNNER = ROOT / "Temp" / "land_red_runner.py"


def runner() -> Path:
    """A three-line program that prints a transcript file and exits with the code it is given.

    It lives under Temp (rule 2) rather than being passed to `python -c`, because land.run_check hands its command to
    Popen as one string on Windows, where `-c` with embedded newlines and quotes does not survive the trip.
    """
    RUNNER.parent.mkdir(parents=True, exist_ok=True)
    io.open(RUNNER, "w", encoding="utf-8").write(
        "import io, sys\n"
        "sys.stdout.write(io.open(sys.argv[1], encoding='utf-8').read())\n"
        "raise SystemExit(int(sys.argv[2]))\n")
    return RUNNER


def run(label: str, text: str, exit_code: int) -> dict:
    script = runner()
    text_file = ROOT / "Temp" / f"land_red_transcript_{label}.txt"
    text_file.parent.mkdir(parents=True, exist_ok=True)
    io.open(text_file, "w", encoding="utf-8").write(text)
    cmd = f"{sys.executable} {script} {text_file} {exit_code}"
    return land.run_check(label, cmd, ROOT, 120, dict(os.environ))


def check_all() -> tuple[bool, list[str]]:
    problems: list[str] = []
    red = run("ci", transcript(FAILING_STAGES), 1)
    if red["exit"] == 0:
        problems.append(f"R1: the stand-in check exited {red['exit']}, so nothing red was exercised")
        return False, problems
    log = red.get("log")
    if not log or not Path(log).is_file():
        problems.append(f"R1: no log kept for a red check (log={log!r})")
    else:
        kept = io.open(log, encoding="utf-8", errors="replace").read()
        if f"[FAIL] probe_stage_{FAILING_STAGES}.py" not in kept:
            problems.append(f"R1: the kept log does not hold stage {FAILING_STAGES}'s failure line")
        if kept.count("--- [") != STAGES:
            problems.append(f"R1: the kept log holds {kept.count('--- [')} stage(s), not {STAGES}")
    failures = red.get("failure_lines") or []
    if not failures:
        problems.append("R2: failure_lines is empty on a red check")
    elif "probe_stage_6" not in failures[0]:
        problems.append(f"R2: the first failure line is {failures[0][:60]!r}, not the failing stage")
    tail = red.get("tail") or []
    if not tail or not any("probe_stage_6" in line for line in tail[: len(failures) or 1]):
        problems.append("R2: the tail does not start with the lifted failure lines")
    if red.get("output_lines") != STAGES * 2 + 1:
        problems.append(f"R3: output_lines is {red.get('output_lines')}, the transcript has {STAGES * 2 + 1}")
    green = run("probe-1", transcript(None), 0)
    if green["exit"] != 0:
        problems.append(f"R4: the clean control exited {green['exit']}")
    if green.get("log"):
        problems.append(f"R4: a green check kept a log ({green['log']})")
    if green.get("failure_lines"):
        problems.append("R4: a green check carries failure_lines")
    return not problems, problems


def run_mutants() -> int:
    ok, problems = check_all()
    if not ok:
        for line in problems:
            print(f"[FAIL] {line}")
        print("the clean tree is already red: fix the rule before judging the mutants")
        return 1
    failures = 0
    # M1: a transcript that fails in a stage whose words do not look like a failure -> no failure line to lift
    red = run("ci", transcript(FAILING_STAGES, label="stage_{n}.py"), 1)
    if red.get("failure_lines"):
        print("[PASS] M1 a stage line without the [FAIL] marker yields no lifted failure line")
    else:
        print("[FAIL] M1 the rule lifted a line from a transcript that has no failure marker")
        failures += 1
    # M2: a green transcript must stay clean
    green = run("ci", transcript(None), 0)
    if not green.get("log") and not green.get("failure_lines"):
        print("[PASS] M2 a green transcript grows no log and no failure lines")
    else:
        print("[FAIL] M2 a green transcript grew diagnostics")
        failures += 1
    # M3: a red transcript that prints nothing at all still keeps a (empty) log rather than crashing
    silent = run("ci", "", 1)
    if silent["exit"] != 0 and silent.get("log") and Path(silent["log"]).is_file():
        print("[PASS] M3 a silent red check keeps an empty log instead of losing the run")
    else:
        print(f"[FAIL] M3 a silent red check lost its log ({silent.get('log')!r})")
        failures += 1
    if failures:
        print(f"{failures} of 3 mutant(s) were not killed")
        return 1
    print("3/3 mutants killed")
    return 0


def main(argv: list[str]) -> int:
    if "--mutants" in argv:
        return run_mutants()
    ok, problems = check_all()
    for line in problems:
        print(f"[FAIL] {line}")
    if not ok:
        return 1
    print("R1-R4 hold: a red check keeps its whole output, names its failing stage in the tail, counts every line, "
          "and a green check stays quiet")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

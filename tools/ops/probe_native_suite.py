"""Probe for tools/ops/native_suite.py: the verdict it prints and the exit code it returns, on ctest outputs it is handed, and the mutants that must make this probe fail.

CPU-only, no build, no process but python itself, no lease. The outputs are the real ctest line shapes (copied from `native\\tools\\build.ps1 -Test`'s log of the Z-350/Z-351 slice, 11-03 12:14), seeded
with the failures a tree can show: Failed (the shape `ipc_engine_test` had on main from Z-319 to Z-454), Timeout, Not Run, an Exception, a Skipped, a named test the tree does not have, a build
that never reached ctest, and a filter that matched nothing.

Run:   python tools/ops/probe_native_suite.py
Exit:  0 every check holds and every mutant is caught; 1 otherwise.
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "native_suite.py"
TARGETS = ("ipc_engine_test", "ltx25_pipeline_test", "process_wait_test", "ltx25_joint_test",
           "ltx25_q6k_reserve_test", "ltx25_q6k_wiring_test", "ltx25_score_budget_test")
Z403 = TARGETS[4:]

PASS = {
    "ipc_engine_test": "19/92 Test #19: ipc_engine_test .......................   Passed    3.35 sec",
    "ltx25_pipeline_test": "24/92 Test #24: ltx25_pipeline_test ...................   Passed   23.61 sec",
    "process_wait_test": "16/92 Test #16: process_wait_test .....................   Passed    0.16 sec",
    "ltx25_joint_test": "57/92 Test #57: ltx25_joint_test ......................   Passed   19.28 sec",
}
Z403_PASS = {
    "ltx25_q6k_reserve_test": "70/95 Test #70: ltx25_q6k_reserve_test ................   Passed    0.30 sec",
    "ltx25_q6k_wiring_test": "71/95 Test #71: ltx25_q6k_wiring_test .................   Passed    0.31 sec",
    "ltx25_score_budget_test": "72/95 Test #72: ltx25_score_budget_test ...............   Passed    0.29 sec",
}

TOTALS = {"pass": 0, "fail": 0}


def check(name: str, ok: bool, detail: str = "") -> bool:
    TOTALS["pass" if ok else "fail"] += 1
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))
    return ok


def log(overrides: dict[str, str] | None = None, drop: tuple[str, ...] = (), z403: bool = False, build_ok: bool = True, extra: str = "") -> str:
    rows = dict(PASS)
    if z403:
        rows.update(Z403_PASS)
    rows.update(overrides or {})
    for name in drop:
        rows.pop(name, None)
    head = "[build] configure preset windows-msvc-release\n[build] build\n" + ("[build] ctest\n" if build_ok else "ninja: build stopped: subcommand failed.\n")
    return head + ("".join(f"      Start {i}: {n}\n{row}\n" for i, (n, row) in enumerate(rows.items(), 1)) if build_ok else "") + extra + "\n"


def run(script: Path, text: str, *flags: str) -> tuple[int, str]:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "ctest.txt"
        path.write_text(text, encoding="utf-8")
        done = subprocess.run([sys.executable, str(script), "--from-log", str(path), *flags], capture_output=True, text=True)
    return done.returncode, done.stdout


def cases(script: Path) -> list[tuple[str, bool, str]]:
    """Every case as (name, held, detail), against `script`; the mutants run the same list against a damaged copy."""
    out: list[tuple[str, bool, str]] = []

    rc, text = run(script, log())
    out.append(("four green and Z-403's three absent: exit 0, the three listed and not counted",
                rc == 0 and "4 passed, 0 failed, 3 not in this tree, build ok" in text and text.count("NOT IN THIS TREE") == 3, f"exit {rc}"))

    rc, text = run(script, log(z403=True))
    out.append(("all seven green: exit 0 and nothing listed", rc == 0 and "7 passed, 0 failed, 0 not in this tree" in text and "NOT IN THIS TREE" not in text, f"exit {rc}"))

    rc, text = run(script, log({"ipc_engine_test": "19/92 Test #19: ipc_engine_test .......................***Failed    3.35 sec"}))
    out.append(("one Failed (main's old ipc_engine_test): exit 1 and its name on its own line",
                rc == 1 and "FAILED ipc_engine_test: Failed" in text and "3 passed, 1 failed" in text, f"exit {rc}"))

    rc, text = run(script, log({"ipc_engine_test": "19/92 Test #19: ipc_engine_test .......................***Failed    3.35 sec",
                                "ltx25_pipeline_test": "24/92 Test #24: ltx25_pipeline_test ...................***Failed   21.91 sec"}))
    out.append(("two Failed: exit 2, two FAILED lines", rc == 2 and text.count("FAILED ") == 2, f"exit {rc}"))

    for word, line in (("Timeout", "***Timeout 1200.00 sec"), ("Not Run", "***Not Run (Disabled)   0.00 sec"), ("Exception", "***Exception: SegFault  0.50 sec")):
        rc, text = run(script, log({"process_wait_test": f"16/92 Test #16: process_wait_test .....................{line}"}))
        out.append((f"a {word} is a failure: exit 1, named", rc == 1 and "FAILED process_wait_test:" in text and word in text, f"exit {rc}"))

    skipped = {"ltx25_joint_test": "57/92 Test #57: ltx25_joint_test ......................***Skipped   0.01 sec"}
    rc, text = run(script, log(skipped))
    out.append(("a Skipped is not a failure by default", rc == 0 and "FAILED" not in text.replace("0 failed", ""), f"exit {rc}"))
    rc, text = run(script, log(skipped), "--strict")
    out.append(("a Skipped is a failure under --strict", rc >= 1 and "FAILED ltx25_joint_test: Skipped" in text, f"exit {rc}"))

    rc, text = run(script, log(), "--strict")
    out.append(("--strict counts Z-403's three missing tests: exit 3, three lines", rc == 3 and text.count("not in this tree (strict)") == 3, f"exit {rc}"))

    rc, text = run(script, log(drop=("ltx25_joint_test",)), "--strict")
    out.append(("--strict: a core test that vanished is a failure beside the three: exit 4", rc == 4 and "FAILED ltx25_joint_test: not in this tree (strict)" in text, f"exit {rc}"))

    rc, text = run(script, log(build_ok=False, extra="[native_suite] build failed"))
    out.append(("a build that never reached ctest fails every named target: exit 7, never 0", rc == 7 and "build FAILED" in text and "not run: the build failed" in text, f"exit {rc}"))

    rc, text = run(script, log(drop=tuple(PASS)))
    out.append(("no named test exists at all: one failure, not a clean run of nothing", rc == 1 and "(all named targets)" in text, f"exit {rc}"))

    rc, text = run(script, log(), "--targets", "ipc_engine_test,process_wait_test")
    out.append(("--targets narrows the run: two named, two passed, exit 0", rc == 0 and "2 passed, 0 failed, 0 not in this tree" in text, f"exit {rc}"))
    return out


MUTANTS = (
    ("exit code is always 0", "return min(len(self.failed), MAX_EXIT)", "return 0"),
    ("every ctest status counts as a pass", 'if status == "Passed":\n                continue', 'if True:\n                continue'),
    ("a failed build is read as ok", "if not self.build_ok:\n                out.append((t, \"not run: the build failed\"))", "if False:\n                out.append((t, \"not run: the build failed\"))"),
    ("--strict does not count missing tests", "if self.build_ok and self.strict:\n            out.extend", "if False:\n            out.extend"),
    ("a clean run of nothing is accepted", "elif self.build_ok and not self.results:", "elif False:"),
)


def main() -> int:
    held = cases(SCRIPT)
    for name, ok, detail in held:
        check(name, ok, detail)
    source = SCRIPT.read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory() as tmp:
        for what, find, repl in MUTANTS:
            if find not in source:
                check(f"mutant applies: {what}", False, "the text to damage is not in native_suite.py (the probe is stale)")
                continue
            copy = Path(tmp) / "native_suite_mutant.py"
            copy.write_text(source.replace(find, repl, 1), encoding="utf-8")
            broken = [name for name, ok, _ in cases(copy) if not ok]
            check(f"mutant caught: {what}", bool(broken), f"{len(broken)} case(s) fail" if broken else "every case still holds: the probe does not see it")
    print(f"probe_native_suite: {TOTALS['pass']} pass, {TOTALS['fail']} fail")
    return 0 if TOTALS["fail"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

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
# AGENTS.md rule 2: no scratch on the system drive. Every temporary directory this probe makes lives under <repo>\Temp\tmp (gitignored).
_SCRATCH = HERE.parents[1] / "Temp" / "tmp"
_SCRATCH.mkdir(parents=True, exist_ok=True)
tempfile.tempdir = str(_SCRATCH)
TARGETS = ("ipc_engine_test", "ltx25_pipeline_test", "process_wait_test", "ltx25_joint_test",
           "ltx25_q6k_reserve_test", "ltx25_q6k_wiring_test", "ltx25_score_budget_test")
Z403 = TARGETS[4:]

PASS = {
    "ipc_engine_test": "19/92 Test #19: ipc_engine_test .......................   Passed    3.35 sec",
    "ltx25_pipeline_test": "24/92 Test #24: ltx25_pipeline_test ...................   Passed   23.61 sec",
    "process_wait_test": "16/92 Test #16: process_wait_test .....................   Passed    0.16 sec",
    "ltx25_joint_test": "57/92 Test #57: ltx25_joint_test ......................   Passed   19.28 sec",
    "wan22_pipeline_test": "120/122 Test #120: wan22_pipeline_test ...............   Passed    0.44 sec",
}
Z403_PASS = {
    "ltx25_q6k_reserve_test": "70/95 Test #70: ltx25_q6k_reserve_test ................   Passed    0.30 sec",
    "ltx25_q6k_wiring_test": "71/95 Test #71: ltx25_q6k_wiring_test .................   Passed    0.31 sec",
    "ltx25_score_budget_test": "72/95 Test #72: ltx25_score_budget_test ...............   Passed    0.29 sec",
}
# Z-351b's two cases (Cursor's slice): the Q6_K decode and the int8 read ask the cancel between
# slices, and these are the tests that say so. They are in DEFAULT_TARGETS so a run cannot be green
# with the ask deleted - the Z-454 pattern one layer down.
Z351B_PASS = {
    "gguf_weights_test": "73/95 Test #73: gguf_weights_test ..........................   Passed    0.44 sec",
    "ltx25_block_test": "74/95 Test #74: ltx25_block_test ............................   Passed    1.02 sec",
}

TOTALS = {"pass": 0, "fail": 0}


def check(name: str, ok: bool, detail: str = "") -> bool:
    TOTALS["pass" if ok else "fail"] += 1
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))
    return ok


def log(overrides: dict[str, str] | None = None, drop: tuple[str, ...] = (), z403: bool = False, z351b: bool = False,
        build_ok: bool = True, extra: str = "") -> str:
    rows = dict(PASS)
    if z403:
        rows.update(Z403_PASS)
    if z351b:
        rows.update(Z351B_PASS)
        rows["dit2d_test"] = "108/122 Test #108: dit2d_test ...........................   Passed    0.01 sec"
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


def targets_named(script: Path) -> int:
    """How many targets the script's DEFAULT_TARGETS names, read from the script itself."""
    return len(defaults_list(script))


def defaults_list(script: Path) -> tuple[str, ...]:
    """The script's own DEFAULT_TARGETS, so a case can NAME a target rather than only count targets."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("native_suite_counted", script)
    module = importlib.util.module_from_spec(spec)
    sys.modules["native_suite_counted"] = module
    spec.loader.exec_module(module)
    names = tuple(module.DEFAULT_TARGETS)
    sys.modules.pop("native_suite_counted", None)
    return names


def cases(script: Path) -> list[tuple[str, bool, str]]:
    """Every case as (name, held, detail), against `script`; the mutants run the same list against a damaged copy.

    The counts come from the script's OWN DEFAULT_TARGETS, not from a literal: the probe used to hard-code
    seven targets, and adding two (Z-351b's, 18:24) turned nine cases red for arithmetic rather than for a
    defect. A count that follows the defaults cannot break that way again.
    """
    out: list[tuple[str, bool, str]] = []
    total = targets_named(script)          # how many targets the script's defaults name
    with_absent = total - len(PASS)        # four of them in PASS, so the rest are absent from a bare log

    rc, text = run(script, log())
    out.append((f"{len(PASS)} green and {with_absent} absent: exit 0, the {with_absent} listed and not counted",
                rc == 0 and f"{len(PASS)} passed, 0 failed, {with_absent} not in this tree, build ok" in text
                and text.count("NOT IN THIS TREE") == with_absent, f"exit {rc}, absent {with_absent}"))

    # The z403 log carries SEVEN of the nine defaults green; the two Z-351b tests exist in the tree but are not
    # in this log, so they must be listed absent and not counted. The old form said "the six the log carries" and
    # asserted no absent lines, which was only true when the defaults were exactly those seven - with nine it
    # reduced to `rc == 0` and checked nothing (Cursor's note 1). The absent targets are computed as "the
    # defaults this log does not carry" and then required BY NAME, so a missing line is visible either way, and
    # the case refuses to degenerate: if the log ever carries every default it says so rather than pass quietly.
    absent_here = [t for t in defaults_list(script) if t not in PASS and t not in Z403_PASS]
    rc, text = run(script, log(z403=True))
    out.append((f"the seven the log carries green, the {len(absent_here)} it lacks listed by name: exit 0",
                rc == 0 and bool(absent_here) and text.count("NOT IN THIS TREE") == len(absent_here)
                and all(f"NOT IN THIS TREE {t}" in text for t in absent_here),
                f"exit {rc}, absent lines {text.count('NOT IN THIS TREE')}, expected {len(absent_here)}"
                f" {absent_here}"))

    # Z-351b: the two targets must be in the DEFAULTS, so a log that omits them is a run that does
    # not run them - and a deleted ask would then pass the gate. The assertion NAMES them, because a
    # count alone cannot see one dropped target: with the counts derived from DEFAULT_TARGETS, dropping
    # one moves the expectation with it and every case still holds (my first version of this case did
    # exactly that, and its own mutants survived - reported in the letter).
    defaults_named = defaults_list(script)
    rc, text = run(script, log(z403=True, z351b=True))
    out.append((f"Z-351b's two targets are in the defaults and counted: {total} passed, 0 not in this tree",
                rc == 0 and f"{total} passed, 0 failed, 0 not in this tree" in text and "NOT IN THIS TREE" not in text
                and "gguf_weights_test" in defaults_named and "ltx25_block_test" in defaults_named,
                f"exit {rc}; defaults name gguf_weights_test={'gguf_weights_test' in defaults_named}, "
                f"ltx25_block_test={'ltx25_block_test' in defaults_named}"))

    rc, text = run(script, log({"ipc_engine_test": "19/92 Test #19: ipc_engine_test .......................***Failed    3.35 sec"}))
    out.append(("one Failed (main's old ipc_engine_test): exit 1 and its name on its own line",
                rc == 1 and "FAILED ipc_engine_test: Failed" in text and f"{len(PASS) - 1} passed, 1 failed" in text, f"exit {rc}"))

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
    out.append((f"--strict counts the {with_absent} absent tests: exit {with_absent}, {with_absent} lines",
                rc == with_absent and text.count("not in this tree (strict)") == with_absent, f"exit {rc}, absent {with_absent}"))

    rc, text = run(script, log(drop=("ltx25_joint_test",)), "--strict")
    dropped_absent = total - len(PASS) + 1     # one more than the bare log: a core test vanished too
    out.append((f"--strict: a core test that vanished is a failure beside the {with_absent}: exit {dropped_absent}",
                rc == dropped_absent and "FAILED ltx25_joint_test: not in this tree (strict)" in text, f"exit {rc}, expected {dropped_absent}"))

    rc, text = run(script, log(build_ok=False, extra="[native_suite] build failed"))
    out.append((f"a build that never reached ctest fails every named target: exit {total}, never 0",
                rc == total and "build FAILED" in text and "not run: the build failed" in text, f"exit {rc}, targets {total}"))

    rc, text = run(script, log(drop=tuple(PASS)))
    out.append(("no named test exists at all: one failure, not a clean run of nothing", rc == 1 and "(all named targets)" in text, f"exit {rc}"))

    rc, text = run(script, log(), "--targets", "ipc_engine_test,process_wait_test")
    out.append(("--targets narrows the run: two named, two passed, exit 0", rc == 0 and "2 passed, 0 failed, 0 not in this tree" in text, f"exit {rc}"))

    rc, text = run(script, log(drop=("wan22_pipeline_test",)), "--require")
    out.append(("the Wan pipeline is a default and its disappearance fails --require",
                "wan22_pipeline_test" in defaults_list(script) and rc == 1
                and "FAILED wan22_pipeline_test: required test not in this tree" in text,
                f"exit {rc}"))

    rc, text = run(script, log(), "--require")
    out.append((f"--require with the core tests present: exit 0, the {with_absent} others still only listed",
                rc == 0 and f"{len(PASS)} passed, 0 failed, {with_absent} not in this tree" in text
                and text.count("NOT IN THIS TREE") == with_absent, f"exit {rc}, absent {with_absent}"))
    rc, text = run(script, log(drop=("ltx25_joint_test",)))
    out.append(("without --require a vanished core test is only listed: exit 0", rc == 0 and "NOT IN THIS TREE ltx25_joint_test" in text, f"exit {rc}"))
    rc, text = run(script, log(drop=("ltx25_joint_test",)), "--require")
    out.append(("--require: a vanished core test fails the run without --strict: exit 1, named once, not also listed as 'not in this tree'",
                rc == 1 and text.count("FAILED ltx25_joint_test: required test not in this tree") == 1 and "NOT IN THIS TREE ltx25_joint_test" not in text, f"exit {rc}"))
    rc, text = run(script, log(drop=("ltx25_joint_test", "ipc_engine_test")), "--require")
    out.append(("--require: two vanished core tests: exit 2", rc == 2 and text.count("required test not in this tree") == 2, f"exit {rc}"))
    rc, text = run(script, log(drop=("ltx25_joint_test",)), "--require", "--strict")
    out.append((f"--require with --strict counts a vanished core test once: exit {dropped_absent} (it and the other absent)",
                rc == dropped_absent and text.count("FAILED ltx25_joint_test") == 1, f"exit {rc}, expected {dropped_absent}"))
    rc, text = run(script, log(drop=("process_wait_test",)), "--require", "process_wait_test,ipc_engine_test")
    out.append(("--require with its own list: a vanished process_wait_test fails: exit 1", rc == 1 and "FAILED process_wait_test: required test not in this tree" in text, f"exit {rc}"))
    rc, text = run(script, log(drop=("ltx25_pipeline_test",)), "--targets", "process_wait_test", "--require")
    out.append(("--require tests are read even when --targets did not name them: exit 1", rc == 1 and "FAILED ltx25_pipeline_test: required test not in this tree" in text, f"exit {rc}"))
    # A run the limit killed: ctest got as far as two results. The targets with none are failures, said as such
    # (not 'missing'), and the totals line says TIMED OUT.
    partial = log(drop=("process_wait_test", "ltx25_joint_test"), extra="[native_suite] timed out")
    rc, text = run(script, partial)
    no_result = total - (len(PASS) - 2)
    out.append((f"a run killed at its limit: the {no_result} targets with no result fail, named as timed out",
                rc == no_result and "TIMED OUT" in text and text.count("timed out: no result") == no_result
                and "NOT IN THIS TREE" not in text, f"exit {rc}, expected {no_result}"))
    rc, text = run(script, log(build_ok=False, extra="[native_suite] timed out"))
    out.append((f"a build killed at its limit fails every named target as a timed-out build: exit {total}",
                rc == total and "the build timed out and was killed" in text, f"exit {rc}, targets {total}"))

    # The help text's count must equal the number of defaults. It said "the seven" for a day after the defaults
    # grew to nine (Argon's nit, 18:53), and no case read it: the sentence is a claim about DEFAULT_TARGETS and
    # has to be checked against DEFAULT_TARGETS, not retyped in the probe either. argparse wraps the sentence
    # across lines at the terminal width, so the text is whitespace-normalised before the phrase is looked for -
    # matching the raw output would fail on a line break and pass on nothing.
    rc, text = run(script, log(), "--help")
    named = len(defaults_list(script))
    flat = " ".join(text.split())
    out.append((f"--help names the {named} defaults it actually has, not a stale count",
                rc == 0 and f"the {named} named in the module doc" in flat,
                f"exit {rc}; 'the {named} named in the module doc' "
                f"{'in' if f'the {named} named in the module doc' in flat else 'NOT in'} --help"))

    out.append(kill_case(script))
    return out


def kill_case(script: Path) -> tuple[str, bool, str]:
    """run_capture against a real process tree: a parent that starts a grandchild (the shape of build.ps1 -> ctest -> a wedged test) and sleeps. At a 2 s limit the call must return
    flagged as timed out, in far less than the sleep, and the grandchild must be gone."""
    import importlib.util
    import os
    import time as _time
    name = "the limit kills the whole tree, grandchild included, and says it timed out"
    spec = importlib.util.spec_from_file_location("native_suite_under_probe", script)
    module = importlib.util.module_from_spec(spec)
    sys.modules["native_suite_under_probe"] = module  # dataclasses read their module through sys.modules
    spec.loader.exec_module(module)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        pidfile = Path(tmp) / "grandchild.pid"
        grandchild = "import os,time,pathlib; pathlib.Path(r'%s').write_text(str(os.getpid())); time.sleep(120)" % pidfile
        parent = "import subprocess,sys,time; subprocess.Popen([sys.executable,'-c',%r]); time.sleep(120)" % grandchild
        begun = _time.monotonic()
        text, timed_out = module.run_capture([sys.executable, "-c", parent], Path(tmp), 3)
        took = _time.monotonic() - begun
        gone = True
        if pidfile.exists():
            pid = int(pidfile.read_text())
            _time.sleep(1.0)
            if sys.platform == "win32":
                listing = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
                gone = str(pid) not in listing
            else:
                try:
                    import os
                    os.kill(pid, 0)
                    gone = False
                except OSError:
                    gone = True
            if not gone:  # the mutant's survivor: end it here so the probe leaves nothing behind
                if sys.platform == "win32":
                    subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True)
                else:
                    os.kill(pid, 9)
        else:
            gone = False  # the grandchild never started: the case proved nothing
    sys.modules.pop("native_suite_under_probe", None)
    return name, bool(timed_out and took < 30 and gone and "timed out" in text), f"timed_out={timed_out}, {took:.1f} s, grandchild gone={gone}"


MUTANTS = (
    ("exit code is always 0", "return min(len(self.failed), MAX_EXIT)", "return 0"),
    ("every ctest status counts as a pass", 'if status == "Passed":\n                continue', 'if True:\n                continue'),
    ("a failed build is read as ok", "if not self.build_ok:\n                out.append((t, \"not run: the build timed out", "if False:\n                out.append((t, \"not run: the build timed out"),
    ("--strict does not count missing tests", "if self.build_ok and self.strict:\n            out.extend", "if False:\n            out.extend"),
    ("--require is ignored", 'if self.build_ok and not self.strict and not self.timed_out:\n            # --require', 'if False:\n            # --require'),
    ("a bare --require names nothing", 'const=",".join(DEFAULT_REQUIRED)', 'const=""'),
    ("a required test the --targets did not name is not read", 'targets += tuple(t for t in required if t not in targets)', 'pass'),    ("a clean run of nothing is accepted", "elif self.build_ok and not self.timed_out and not self.results:", "elif False:"),
    # One mutant per target, because the name case asserts BOTH names: a mutant that dropped the pair could be
    # caught by the blockquant half alone and would leave "gguf_weights_test is missing" unexercised (Cursor's
    # note 2 - the old single mutant was labelled "blockquant" but dropped `ltx25_block_test`, so the int8 half
    # was never dropped alone). Two mutants, each named for the target it removes.
    ("Z-351b's int8 target ltx25_block_test is dropped from the defaults", '    "ltx25_block_test",\n', ''),
    ("Z-351b's Q6_K target gguf_weights_test is dropped from the defaults", '    "gguf_weights_test",\n', ''),
    ("both Z-351b targets are dropped from the defaults", '    "gguf_weights_test",\n    "ltx25_block_test",\n', ''),
    ("the Wan pipeline is dropped from the defaults", '    "wan22_pipeline_test",\n', ''),
    ("the Wan pipeline is no longer required", ', "wan22_pipeline_test")', ')'),
    ("the limit kills the driver and leaves its children", '["taskkill", "/F", "/T", "/PID", str(proc.pid)]', '["taskkill", "/F", "/PID", str(proc.pid)]'),
    # The help sentence is what drifted for a day; a mutant puts the stale literal back so the new case is
    # load-bearing rather than decoration.
    ("the --targets help types a count instead of reading the defaults",
     'help=f"comma-separated ctest names (default: the {len(DEFAULT_TARGETS)} named in the module doc)"',
     'help="comma-separated ctest names (default: the seven named in the module doc)"'),
    ("a killed run is not flagged as timed out", 'return (text or "") + "\\n[native_suite] timed out\\n", True', 'return (text or "") + "\\n[native_suite] timed out\\n", False'),
    ("targets with no result after a kill count as missing", 'if self.timed_out:\n                    out.append((t, "timed out: no result', 'if False:\n                    out.append((t, "timed out: no result'),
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

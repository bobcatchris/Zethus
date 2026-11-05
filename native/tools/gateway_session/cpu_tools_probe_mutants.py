r"""Mutants of tools/ops/probe_native_cpu_tools.py: does the probe notice when its own logic is weakened? (Z-253)

A probe that cannot go red is a rubber stamp. Each mutant below changes one thing in the probe (a judge that accepts what it should refuse, a
runner that leaves a process behind, a table that no longer matches the directory, a verdict that is computed and not used) and runs the probe in
the scenario that shows it. A mutant is killed when its exit code differs from the unmutated probe's in the same scenario, or when the line the
unmutated probe prints there (the scenario's marker) is gone, or when it dies in the middle of its checks (after printing some, with an exit code
the scenario does not expect: a probe that crashes on its own fixture has noticed). A mutant that never gets to its first check, or that dies
where the scenario expects the same exit code, is invalid (it proves nothing) and fails this harness, as does a mutant whose text is no longer in
the probe (a drifted probe must not turn this into a harness that quietly tests less).

Scenarios (each runs the probe's own sections A and B first):
  ab       nothing else                                                  exits 0
  broken   the H3 doors against a copy of h3_gateway_check.py with the   exits 1, `DOOR: NOT ADMITTED`: the break of 2026-10-31 (a stand-in
           original defect put back                                        with a fixed signature, so Z-185's `policy` keyword raised)
  budget   the self-tests with a one-second budget                       exits 1, "budget is spent": a command that cannot start is red
  nopeer   the self-tests against an empty tools directory               exits 1, "can't open file": nine tools that are not there
  noltx    the LTX door against an empty tools directory                 exits 1, "can't open file": a door check that is not there
  ltx      the LTX door, the real tools and a host core                  exits 0 (about 15 s)
  h3       the H3 doors, the real tools and a host core                  exits 0 (about 40 s)

    python native/tools/gateway_session/cpu_tools_probe_mutants.py [--only ID,ID] [--list]
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PROBE = ROOT / "tools" / "ops" / "probe_native_cpu_tools.py"
H3_TOOL = ROOT / "native" / "tools" / "gateway_session" / "h3_gateway_check.py"
SCRATCH = ROOT / "Temp" / "cpu_tools_probe_mutants"
MUTANT = ROOT / "tools" / "ops" / "_mutant_probe_native_cpu_tools.py"      # next to the probe, so that its ROOT is this tree's; not a probe_*.py name
SUMMARY = re.compile(r"\d+ PASS / \d+ FAIL")

# scenario -> (the probe's arguments, the exit code it gives, a line it prints there or None)
SCENARIOS = {
    "ab": (["--only", "none"], 0, None),
    "broken": (["--only", "h3", "--tools-dir", str(SCRATCH / "broken")], 1, "DOOR: NOT ADMITTED"),
    "budget": (["--only", "selftest", "--budget", "1"], 1, "budget is spent"),
    "nopeer": (["--only", "selftest", "--tools-dir", str(SCRATCH / "empty")], 1, "can't open file"),
    "noltx": (["--only", "ltx", "--tools-dir", str(SCRATCH / "empty")], 1, "can't open file"),
    "ltx": (["--only", "ltx"], 0, "refused, naming zoom_in"),
    "h3": (["--only", "h3"], 0, "h3_fl2va: the gateway's staging is admitted"),
}

# (id, what it weakens, the text in the probe, its replacement, the scenario that shows it)
MUTANTS = [
    ("J1", "a self-test that exits non-zero is accepted",
     '    if code != 0:\n        return False, f"exit {code}: {failed_lines(out)}"', '    if code == 99:\n        return False, f"exit {code}: {failed_lines(out)}"', "ab"),
    ("J2", "a self-test that prints nothing is accepted",
     '    if not out.strip():\n        return False, "exit 0 and not one line', '    if False:\n        return False, "exit 0 and not one line', "ab"),
    ("J3", "a self-test past its time is accepted",
     '    if code is None:\n        return False, tail(out)\n    if code != 0:', '    if code is None:\n        return True, ""\n    if code != 0:', "ab"),
    ("J4", "a door past its time is accepted",
     '    if code is None:\n        return False, tail(out)\n    lines = ', '    if code is None:\n        return True, ""\n    lines = ', "ab"),
    ("J5", "a door meant to admit is accepted under any exit code",
     '        if code != 0:\n            return False, f"exit {code}, an admitted door exits 0: {tail(out)}"',
     '        if code == 99:\n            return False, f"exit {code}, an admitted door exits 0: {tail(out)}"', "ab"),
    ("J6", "a door meant to admit is accepted without its DOOR: ADMITTED line",
     '        if not any(line.startswith("DOOR: ADMITTED") for line in lines):', '        if False:', "ab"),
    ("J7", "a NOT ADMITTED line passes for an admission (substring match)",
     '        if not any(line.startswith("DOOR: ADMITTED") for line in lines):', '        if not any("ADMITTED" in line for line in lines):', "ab"),
    ("J8", "a door meant to refuse is accepted under any exit code",
     '    if code != 1:\n        return False, f"exit {code}, a refusal exits 1: {tail(out)}"',
     '    if code == 99:\n        return False, f"exit {code}, a refusal exits 1: {tail(out)}"', "ab"),
    ("J9", "a refusal is accepted without a DOOR: REFUSED line (a crash passes)", '    if not refusals:\n', '    if False:\n', "ab"),
    ("J10", "a refusal is accepted without naming its field",
     '    if field and not any(field in line for line in refusals):', '    if False:', "ab"),
    ("J11", "a red self-test's reason is the last lines of its output, not its [FAIL] lines (Z-637: two reds hid behind a passing line and a note)",
     'return False, f"exit {code}: {failed_lines(out)}"', 'return False, f"exit {code}: {tail(out)}"', "ab"),
    ("J12", "the [FAIL] filter takes every line, so the reason carries the passing ones",
     'if line.strip().startswith("[FAIL]")]', 'if line.strip()]', "ab"),
    ("J13", "a self-test that crashed (no [FAIL] line) is red with no reason from its output",
     '    if not fails:\n        return tail(text)', '    if not fails:\n        return ""', "ab"),
    ("R1", "run() leaves a command past its cap running",
     '    except subprocess.TimeoutExpired:\n        kill_tree(proc)\n        try:', '    except subprocess.TimeoutExpired:\n        try:', "ab"),
    ("R2", "kill_tree takes the process and leaves what it started",
     '            victims = parent.children(recursive=True) + [parent]', '            victims = [parent]', "ab"),
    ("R3", "a host core is left running when its block ends",
     '    finally:\n        kill_tree(proc)\n\n\ndef remaining', '    finally:\n        pass\n\n\ndef remaining', "ab"),
    ("T1", "the self-tests' list names a tool that is not there", '"prestage_check.py", "provisional_floor.py", "release_check.py")',
     '"prestage_check.py", "provisional_floor.py", "release_check.py", "zz_not_a_tool.py")', "ab"),
    ("T2", "the self-tests' list leaves a tool out", 'SELF_TESTS = ("adapter_check.py", "bank_check.py",', 'SELF_TESTS = ("bank_check.py",', "ab"),
    ("T3", "the doors' list leaves a door out", 'DOORS = ("door_check.py", "h3_gateway_check.py")', 'DOORS = ("h3_gateway_check.py",)', "ab"),
    ("T4", "the self-test finder no longer finds anything",
     """add_argument\\(\\s*["']--self-test["']""", """add_argument\\(\\s*["']--no-such-flag["']""", "ab"),
    ("T5", "an H3 family the tool knows is not run", 'H3_FAMILIES = ("h3_fasth3_omni", "h3_fl2va")', 'H3_FAMILIES = ("h3_fl2va",)', "ab"),
    ("T6", "a default LTX case is not run",
     '    ("a denoising strength the route does not define", ["--strength", "0.5"], "refuse", "denoising_strength"),\n', '', "ab"),
    ("M1", "the probe exits 0 whatever it found", '    return 1 if FAILED else 0', '    return 0', "broken"),
    ("M2", "the time budget never stops a command", '    if left < 5.0:', '    if False:', "budget"),
    ("V1", "the H3 doors' verdicts are computed and not used",
     '        ok, why = judge_door(code, out, "admit")\n        check(ok, f"{name} ({seconds:.1f} s)", why)\n\n\ndef main',
     '        ok, why = judge_door(code, out, "admit")\n        check(True, f"{name} ({seconds:.1f} s)", why)\n\n\ndef main', "broken"),
    ("V2", "the self-tests' verdicts are computed and not used",
     '        ok, why = judge_selftest(code, out)\n        check(ok, f"{label} ({seconds:.1f} s)", why)',
     '        ok, why = judge_selftest(code, out)\n        check(True, f"{label} ({seconds:.1f} s)", why)', "nopeer"),
    ("V3", "the LTX door's verdicts are computed and not used",
     '        ok, why = judge_door(code, out, expect, field)\n        check(ok, f"{name} ({seconds:.1f} s)", why)',
     '        ok, why = judge_door(code, out, expect, field)\n        check(True, f"{name} ({seconds:.1f} s)", why)', "noltx"),
    ("L1", "the LTX door check is not told the pipe base its core serves",
     'cap, env={"ZETHUS_CORE_PIPE_BASE": base})', 'cap, env={})', "ltx"),
    ("L2", "the LTX core serves a pipe base the check does not use",
     '    return [str(core), "serve", "--pipe-base", base]', '    return [str(core), "serve", "--pipe-base", base + "x"]', "ltx"),
    ("L3", "the camera-move case is expected to be admitted",
     '("a camera move the route does not define", ["--camera", "zoom_in"], "refuse", "zoom_in"),',
     '("a camera move the route does not define", ["--camera", "zoom_in"], "admit", None),', "ltx"),
    ("H1", "the H3 check is given a core that is not there",
     '"--core", str(core),', '"--core", str(core) + ".missing",', "h3"),
]
# mutants that survive and why they are the same program for every verdict the probe can give: none yet
EQUIVALENT: dict[str, str] = {}


def run_probe(args: list[str], path: Path = PROBE) -> tuple[int | None, str, float]:
    started = time.time()
    try:
        res = subprocess.run([sys.executable, str(path), *args], cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace",
                             timeout=420)
        return res.returncode, (res.stdout or "") + (res.stderr or ""), time.time() - started
    except subprocess.TimeoutExpired:
        return None, "the run went past 420 s", time.time() - started


def prepare() -> None:
    shutil.rmtree(SCRATCH, ignore_errors=True)
    (SCRATCH / "empty").mkdir(parents=True)
    (SCRATCH / "broken").mkdir()
    source = H3_TOOL.read_text(encoding="utf-8")
    needle = "inspect.signature(real_flush).bind(*args, **kwargs)"
    if source.count(needle) != 1:
        raise SystemExit(f"h3_gateway_check.py no longer has the stand-in this harness puts the defect back into ({needle!r} x {source.count(needle)})")
    (SCRATCH / "broken" / "h3_gateway_check.py").write_text(
        source.replace(needle, "inspect.signature(lambda note=None: None).bind(*args, **kwargs)"), encoding="utf-8", newline="\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="comma-separated mutant ids")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    if args.list:
        for ident, why, _old, _new, scenario in MUTANTS:
            print(f"{ident:4} [{scenario}] {why}")
        return 0
    wanted = {part.strip() for part in args.only.split(",") if part.strip()}
    if wanted - {m[0] for m in MUTANTS}:
        raise SystemExit(f"unknown mutant id(s): {sorted(wanted - {m[0] for m in MUTANTS})}")
    source = PROBE.read_text(encoding="utf-8")
    chosen = [m for m in MUTANTS if not wanted or m[0] in wanted]
    problems: list[str] = []
    killed: list[str] = []
    survived: list[str] = []
    prepare()
    try:
        for name in sorted({m[4] for m in chosen}):
            scenario_args, expected, marker = SCENARIOS[name]
            code, out, seconds = run_probe(scenario_args)
            good = code == expected and bool(SUMMARY.search(out)) and (marker is None or marker in out)
            print(f"baseline {name:7} exit {code} (expected {expected})  {seconds:5.1f} s  {'ok' if good else 'NOT AS EXPECTED'}")
            if not good:
                problems.append(f"the unmutated probe in scenario {name!r} exits {code}, not {expected}, or lacks {marker!r}: {out.strip().splitlines()[-3:]}")
        if problems:
            print("\n".join(problems))
            return 1
        for ident, why, old, new, scenario in chosen:
            if source.count(old) != 1:
                problems.append(f"{ident}: its text is in the probe {source.count(old)} times, not once")
                print(f"{ident:4} INVALID  the probe no longer holds this text exactly once")
                continue
            MUTANT.write_text(source.replace(old, new), encoding="utf-8", newline="\n")
            _args, expected, marker = SCENARIOS[scenario]
            code, out, seconds = run_probe(_args, MUTANT)
            started_checking = re.search(r"^(PASS|FAIL)  ", out, re.M) is not None
            if code is not None and not SUMMARY.search(out) and started_checking and code != expected:
                killed.append(ident)
                print(f"{ident:4} killed   [{scenario:6}] crashed mid-run (exit {code}, expected {expected}): {out.strip().splitlines()[-1][:110]}  ({seconds:4.1f} s)  {why}")
            elif code is None or not SUMMARY.search(out):
                problems.append(f"{ident}: the mutant did not run to its summary line (exit {code}): {out.strip().splitlines()[-2:]}")
                print(f"{ident:4} INVALID  no summary line (exit {code})")
            elif code != expected or (marker is not None and marker not in out):
                killed.append(ident)
                how = f"exit {code} instead of {expected}" if code != expected else f"the line {marker!r} is gone"
                print(f"{ident:4} killed   [{scenario:6}] {how}  ({seconds:4.1f} s)  {why}")
            elif ident in EQUIVALENT:
                print(f"{ident:4} equivalent  {EQUIVALENT[ident]}")
            else:
                survived.append(ident)
                print(f"{ident:4} SURVIVED [{scenario:6}] exit {code}  {why}")
    finally:
        MUTANT.unlink(missing_ok=True)
        shutil.rmtree(SCRATCH, ignore_errors=True)
    total = len(killed) + len(survived) + len([ident for ident in EQUIVALENT if not wanted or ident in wanted])
    print(f"\n{len(killed)} of {total} mutants killed, {len(survived)} survived, {len(problems)} invalid")
    return 1 if survived or problems else 0


if __name__ == "__main__":
    sys.exit(main())

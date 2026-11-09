r"""CPU-only: the native lane's session tooling still runs - every self-test and every door check it carries, as a standing probe (Z-253)

Why. `h3_gateway_check.py` stood broken from Z-185 commit 1 (2026-10-31 01:14) to 2026-11-01 08:47, about a day, and nothing could say
so: it ran when its lane remembered to, and neither CI nor the CPU sweep ran it. QA named the class in its 09:07 landing letter (a CPU door
check that only runs when a lane remembers to) and offered to fold the check into the standing sweep. The sweep runs tools/ops/probe_*.py,
so this probe is that fold, for everything under native/tools/gateway_session that can say red or green with no card and no lease.

    A. the probe's own judges and runner, against canned tool output and fake commands: a self-test that exits non-zero, that exits 0
       and prints nothing, or that runs past its time is red; a door meant to admit that refuses, or exits 0 without its
       `DOOR: ADMITTED` line, is red; a door meant to refuse that admits, that refuses without naming the field, or that refuses for
       another field is red; a command past its time takes its whole process tree with it; a host core this probe starts is dead
       when its section ends, by the normal path and by an exception
    B. the lane has no tool this probe does not know: every file under native/tools/gateway_session that declares `--self-test` is on
       SELF_TESTS, every door-style check (door_check.py, *_gateway_check.py) is on DOORS, every listed name is a file, the H3 families
       are the ones h3_gateway_check.py declares and the LTX cases are the ones door.ps1 runs by default
    C. the self-tests, run as the tools run them (exit 0)
    D. the LTX door (door_check.py), against a host core on this probe's own pipe base: the job the gateway builds is admitted, a camera
       move and a denoising strength the route does not define are refused, each by naming its field
    E. the H3 doors (h3_gateway_check.py, both families): the gateway's staging for the frozen workload is admitted by a host core

C, D and E need what the tools need: an interpreter that can import the gateway (fastapi), and for D and E the host core
(Temp\build\windows-msvc-release\bin\zethus-core.exe in this tree or in the main checkout; native\tools\build.ps1 makes it). Without them
the section prints SKIP with the reason, never a silent pass; A and B always run. The probe holds a time budget of its own (the sweep
stops a probe at 300 s): a command that cannot start inside it is a FAIL that says so.

    python tools/ops/probe_native_cpu_tools.py [--only selftest,ltx,h3,none] [--no-core] [--tools-dir DIR] [--budget SECONDS]

--tools-dir runs sections C, D and E against a copy of the tools in DIR (a mutant, or a tree under test); B reads the real directory.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import re
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GS = ROOT / "native" / "tools" / "gateway_session"
TOOLS = GS

# Every tool in the lane's session directory that declares --self-test, run as `python <tool> --self-test`. Section B fails when a tool
# declares the flag and is not here, so a new self-test cannot be added without this probe running it.
SELF_TESTS = ("adapter_check.py", "bank_check.py", "cell_check.py", "gateway_guard_check.py", "h3_cell_check.py", "preset_check.py",
              "prestage_check.py", "provisional_floor.py", "release_check.py", "bank_cap_check.py", "bank_rule_check.py",
              "q6k_arena_table.py")
# The door checks: a host-backend core and the job the gateway builds, no card, no lease. Section B fails when one exists that is not here.
DOORS = ("door_check.py", "h3_gateway_check.py")
H3_FAMILIES = ("h3_fasth3_omni", "h3_fl2va")
# door_check.py's default cases (door.ps1's own): (what the case is, extra arguments, "admit" or "refuse", the field a refusal must name)
LTX_CASES = (
    ("the job the gateway builds", [], "admit", None),
    ("a camera move the route does not define", ["--camera", "zoom_in"], "refuse", "zoom_in"),
    ("a denoising strength the route does not define", ["--strength", "0.5"], "refuse", "denoising_strength"),
)
SECTIONS = ("selftest", "ltx", "h3")
CORE_REL = Path("Temp") / "build" / "windows-msvc-release" / "bin" / "zethus-core.exe"

PASSED = FAILED = SKIPPED = 0
T0 = time.time()
BUDGET = 270.0


def check(ok: bool, name: str, detail: str = "") -> None:
    global PASSED, FAILED
    if ok:
        PASSED += 1
        print(f"PASS  {name}")
    else:
        FAILED += 1
        print(f"FAIL  {name}   {detail}")


def skip(name: str, why: str) -> None:
    global SKIPPED
    SKIPPED += 1
    print(f"SKIP  {name}   {why}")


def tail(text: str, n: int = 4) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return " | ".join(line[:200] for line in lines[-n:])


def failed_lines(text: str, n: int = 6) -> str:
    """Z-637: why a self-test is red. Its own [FAIL] lines (the first n, each cut to 200 characters), because the last lines of a long output are whatever it printed last
    and are mostly passing lines (the real reds of two self-tests sat above a passing line and an informational note); output with no [FAIL] line (a crash) falls back to the tail."""
    fails = [line.strip() for line in text.splitlines() if line.strip().startswith("[FAIL]")]
    if not fails:
        return tail(text)
    more = f" | ... and {len(fails) - n} more [FAIL] line(s)" if len(fails) > n else ""
    return " | ".join(line[:200] for line in fails[:n]) + more


# -- the runner: a command with a time cap that takes its process tree with it, a host core that is dead when its block ends -------------

def kill_tree(proc: subprocess.Popen) -> None:
    """The process and everything it started: a door check starts a core of its own, and a timeout must not leave one running."""
    try:
        import psutil
    except ImportError:
        psutil = None
    if psutil is not None:
        try:
            parent = psutil.Process(proc.pid)
            victims = parent.children(recursive=True) + [parent]
        except psutil.NoSuchProcess:
            victims = []
        for victim in victims:
            try:
                victim.kill()
            except psutil.Error:
                pass
        psutil.wait_procs(victims, timeout=5)
    elif os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True, timeout=20)
    else:
        proc.kill()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass


def run(argv: list[str], cap: float, env: dict | None = None) -> tuple[int | None, str, float]:
    """(exit code, stdout and stderr together, seconds). The exit code is None when the command ran past `cap` seconds and was killed."""
    started = time.time()
    child_env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1", **(env or {}))
    proc = subprocess.Popen(argv, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                            errors="replace", env=child_env)
    try:
        out, _ = proc.communicate(timeout=cap)
        return proc.returncode, out or "", time.time() - started
    except subprocess.TimeoutExpired:
        kill_tree(proc)
        try:
            out, _ = proc.communicate(timeout=5)
        except (subprocess.TimeoutExpired, ValueError, OSError):
            out = ""
        return None, f"TIMEOUT after {cap:.0f}s\n{out or ''}", time.time() - started


@contextmanager
def host_core(argv: list[str], settle: float = 1.5):
    """A core process for the length of the block, dead when the block ends (by its end or by an exception)."""
    proc = subprocess.Popen(argv, cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        time.sleep(settle)
        yield proc
    finally:
        kill_tree(proc)


def remaining() -> float:
    return BUDGET - (time.time() - T0)


def cap_for(name: str, want: float) -> float | None:
    """The seconds a command may run: its own cap, or what is left of this probe's budget; None, and a red line, when nothing is left."""
    left = remaining()
    if left < 5.0:
        check(False, name, f"not run: this probe's own {BUDGET:.0f} s budget is spent (the sweep stops a probe at 300 s)")
        return None
    return min(want, left)


# -- the judges ------------------------------------------------------------------------------------------------------------------------

def judge_selftest(code: int | None, out: str) -> tuple[bool, str]:
    if code is None:
        return False, tail(out)
    if code != 0:
        return False, f"exit {code}: {failed_lines(out)}"
    if not out.strip():
        return False, "exit 0 and not one line of output (a self-test that says nothing has not run)"
    return True, ""


def judge_door(code: int | None, out: str, expect: str, field: str | None = None) -> tuple[bool, str]:
    """`expect` is "admit" (exit 0 and a `DOOR: ADMITTED` line) or "refuse" (exit 1 and a `DOOR: REFUSED` line that names `field`)."""
    if code is None:
        return False, tail(out)
    lines = [line.strip() for line in out.splitlines() if line.strip().startswith("DOOR:")]
    if expect == "admit":
        if code != 0:
            return False, f"exit {code}, an admitted door exits 0: {tail(out)}"
        if not any(line.startswith("DOOR: ADMITTED") for line in lines):
            return False, f"exit 0 and no `DOOR: ADMITTED` line: {tail(out)}"
        return True, ""
    if code != 1:
        return False, f"exit {code}, a refusal exits 1: {tail(out)}"
    refusals = [line for line in lines if line.startswith("DOOR: REFUSED")]
    if not refusals:
        return False, f"exit 1 and no `DOOR: REFUSED` line (a crash is not a refusal): {tail(out)}"
    if field and not any(field in line for line in refusals):
        return False, f"refused, but not by naming {field}: {refusals[0][:200]}"
    return True, ""


# -- where the host core is -------------------------------------------------------------------------------------------------------------

def find_host_core() -> tuple[Path | None, str]:
    candidates = [ROOT / CORE_REL]
    try:
        common = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--git-common-dir"], capture_output=True, text=True, timeout=20).stdout.strip()
        if common:
            candidates.append((Path(common) if Path(common).is_absolute() else ROOT / common).resolve().parent / CORE_REL)
    except (OSError, subprocess.SubprocessError):
        pass
    for candidate in candidates:
        if candidate.is_file():
            return candidate, ""
    return None, "no host core at " + " or ".join(str(c) for c in candidates) + " (native\\tools\\build.ps1 builds it)"


def core_argv(core: Path, base: str) -> list[str]:
    return [str(core), "serve", "--pipe-base", base]


# -- A. the judges and the runner ---------------------------------------------------------------------------------------------------------

def section_a() -> None:
    print("[A] the judges and the runner, against canned output and fake commands")
    ADMIT = "DOOR: ADMITTED (job_started)"
    REFUSE = "DOOR: REFUSED: native job door-check rejected: the camera move 'zoom_in' is not defined by this route"
    ok, _ = judge_selftest(0, "[PASS] one\nself-test: all caught\n")
    check(ok, "a self-test that exits 0 with output is green")
    for code, out, why in ((1, "[FAIL] one", "a self-test that exits 1"), (0, "", "a self-test that exits 0 and prints nothing"),
                           (None, "TIMEOUT after 5s", "a self-test past its time")):
        ok, reason = judge_selftest(code, out)
        check(not ok and bool(reason), f"{why} is red, with a reason")
    long_red = "\n".join(["[FAIL] the one that went red: its own reason"] + [f"[PASS] a passing line {i}" for i in range(12)] + ["[note] an informational line"])
    ok, reason = judge_selftest(1, long_red)
    check(not ok and "the one that went red" in reason and "[PASS]" not in reason, "a self-test that exits 1 is red with its own [FAIL] line, not the lines it printed last", reason)
    ok, reason = judge_selftest(1, "Traceback (most recent call last):\n  File \"x.py\", line 1\nValueError: y")
    check(not ok and "ValueError: y" in reason, "a self-test that crashed (no [FAIL] line) is red with the tail of its output", reason)
    for code, out, why in ((0, ADMIT, "the LTX door's admission"), (0, "DOOR: ADMITTED", "the H3 door's admission"),
                           (0, "DOOR: ADMITTED (then cancelled by this check)", "an admission the check cancelled")):
        ok, _ = judge_door(code, out, "admit")
        check(ok, f"{why} is green")
    for code, out, why in ((1, "DOOR: NOT ADMITTED", "a door that was meant to admit and did not"),
                           (0, "DOOR: NOT ADMITTED", "a NOT ADMITTED line, even under exit 0"),
                           (0, "OUTCOME: JobFailed", "exit 0 without a DOOR line"), (1, ADMIT, "an admission line under exit 1"),
                           (None, "TIMEOUT after 5s", "a door past its time")):
        ok, reason = judge_door(code, out, "admit")
        check(not ok and bool(reason), f"{why} is red, with a reason")
    ok, _ = judge_door(1, f"events seen: ['job_rejected']\n{REFUSE}\n", "refuse", "zoom_in")
    check(ok, "a refusal that exits 1 and names the field is green")
    ok, _ = judge_door(1, REFUSE, "refuse")
    check(ok, "a refusal that exits 1 is green when no field is asked for")
    ok, reason = judge_door(1, "Traceback (most recent call last):", "refuse")
    check(not ok and bool(reason), "a crash is red where a refusal was meant, even when no field is asked for")
    for code, out, why in ((0, ADMIT, "a door meant to refuse that admitted"), (1, "DOOR: ERROR TypeError: x", "an error where a refusal was meant"),
                           (1, "Traceback (most recent call last):", "a crash where a refusal was meant"),
                           (1, "DOOR: REFUSED: denoising_strength is not defined", "a refusal that names another field"),
                           (0, REFUSE, "a refusal sentence under exit 0"), (None, "TIMEOUT after 5s", "a refusal check past its time")):
        ok, reason = judge_door(code, out, "refuse", "zoom_in")
        check(not ok and bool(reason), f"{why} is red, with a reason")

    code, out, _ = run([sys.executable, "-c", "print('seen')"], 30)
    check(code == 0 and out.strip() == "seen", "run() returns the exit code and the output of a command that finishes", f"{code} {out!r}")
    code, out, _ = run([sys.executable, "-c", "import sys; print('x'); sys.exit(3)"], 30)
    check(code == 3, "run() returns a non-zero exit code as it is", f"{code}")
    started = time.time()
    code, out, _ = run([sys.executable, "-c", "import time; time.sleep(120)"], 2)
    check(code is None and out.startswith("TIMEOUT after 2s") and time.time() - started < 20,
          "run() stops a command past its cap and says so (exit code None)", f"{code} {out[:60]!r} after {time.time() - started:.0f} s")
    try:
        import psutil
    except ImportError:
        psutil = None
    parent_and_child = ("import subprocess, sys, time\n"
                        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
                        "print(child.pid, flush=True)\n"
                        "time.sleep(120)\n")
    code, out, _ = run([sys.executable, "-c", parent_and_child], 5)
    pids = [int(line) for line in out.splitlines() if line.strip().isdigit()]
    if psutil is None:
        skip("a command past its cap takes the process it started with it", "psutil is not installed in this interpreter, so no pid can be looked up")
    else:
        check(code is None and len(pids) == 1 and not psutil.pid_exists(pids[0]),
              "a command past its cap takes the process it started with it (a door check's own core)", f"{code} pids {pids}")
    sleeper = [sys.executable, "-c", "import time; time.sleep(120)"]
    with host_core(sleeper, settle=0.0) as proc:
        inside = proc.poll() is None
    check(inside and proc.poll() is not None, "a host core is running inside its block and dead when the block ends")
    stray = None
    try:
        with host_core(sleeper, settle=0.0) as stray:
            raise RuntimeError("the block failed")
    except RuntimeError:
        pass
    check(stray is not None and stray.poll() is not None, "a host core is dead when its block raises")


# -- B. the lane has no tool this probe does not know -----------------------------------------------------------------------------------------

def section_b() -> None:
    print("[B] every tool the lane carries is one this probe runs")
    declares = re.compile(r"""add_argument\(\s*["']--self-test["']""")
    declared = sorted(path.name for path in GS.glob("*.py") if declares.search(path.read_text(encoding="utf-8", errors="ignore")))
    check(declared == sorted(SELF_TESTS), "SELF_TESTS names exactly the tools that declare --self-test",
          f"declared and not listed: {sorted(set(declared) - set(SELF_TESTS))}; listed and not declared: {sorted(set(SELF_TESTS) - set(declared))}")
    doors = sorted(path.name for path in GS.glob("*.py") if path.name == "door_check.py" or path.name.endswith("_gateway_check.py"))
    check(doors == sorted(DOORS), "DOORS names exactly the door checks (door_check.py, *_gateway_check.py)",
          f"found and not listed: {sorted(set(doors) - set(DOORS))}; listed and not found: {sorted(set(DOORS) - set(doors))}")
    check(all((GS / name).is_file() for name in (*SELF_TESTS, *DOORS)), "every name this probe lists is a file in native/tools/gateway_session",
          str([name for name in (*SELF_TESTS, *DOORS) if not (GS / name).is_file()]))
    h3_tool = (GS / "h3_gateway_check.py").read_text(encoding="utf-8", errors="ignore") if (GS / "h3_gateway_check.py").is_file() else ""
    block = re.search(r"^FAMILIES = \{\n(.*?)^\}", h3_tool, re.S | re.M)
    known = sorted(re.findall(r'^    "([a-z0-9_]+)": \(', block.group(1), re.M)) if block else []
    check(bool(known) and known == sorted(H3_FAMILIES), "H3_FAMILIES names every family h3_gateway_check.py knows",
          f"the tool knows {known}, this probe runs {sorted(H3_FAMILIES)}")
    script = (GS / "door.ps1").read_text(encoding="utf-8", errors="ignore") if (GS / "door.ps1").is_file() else ""
    declared_cases = re.search(r"\[string\[\]\]\$Cases = @\((.*?)\)", script)
    listed = re.findall(r"'([^']*)'", declared_cases.group(1)) if declared_cases else None
    ours = [" ".join(extra) for _, extra, _, _ in LTX_CASES]
    check(listed == ours, "LTX_CASES are the cases door.ps1 runs by default", f"door.ps1 lists {listed}, this probe runs {ours}")


# -- C, D, E: the tools -----------------------------------------------------------------------------------------------------------------------

def section_selftests() -> None:
    print("[C] the self-tests")
    for name in SELF_TESTS:
        label = f"{name} --self-test exits 0"
        cap = cap_for(label, 120.0)
        if cap is None:
            continue
        code, out, seconds = run([sys.executable, str(TOOLS / name), "--self-test"], cap)
        ok, why = judge_selftest(code, out)
        check(ok, f"{label} ({seconds:.1f} s)", why)


def section_ltx(core: Path) -> None:
    print("[D] the LTX door")
    for index, (label, extra, expect, field) in enumerate(LTX_CASES):
        name = f"door_check.py, {label}: " + ("admitted" if expect == "admit" else f"refused, naming {field}")
        cap = cap_for(name, 60.0)
        if cap is None:
            continue
        base = f"zethus-probe-{os.getpid()}-ltx{index}"
        with host_core(core_argv(core, base)):
            code, out, seconds = run([sys.executable, str(TOOLS / "door_check.py"), *extra], cap, env={"ZETHUS_CORE_PIPE_BASE": base})
        ok, why = judge_door(code, out, expect, field)
        check(ok, f"{name} ({seconds:.1f} s)", why)


def section_h3(core: Path) -> None:
    print("[E] the H3 doors")
    for family in H3_FAMILIES:
        name = f"h3_gateway_check.py --family {family}: the gateway's staging is admitted"
        cap = cap_for(name, 90.0)
        if cap is None:
            continue
        code, out, seconds = run([sys.executable, str(TOOLS / "h3_gateway_check.py"), "--family", family, "--watch", "6", "--core", str(core),
                                  "--pipe-base", f"zethus-probe-{os.getpid()}-{family}", "--job-id", f"probe-{os.getpid()}-{family}"], cap)
        ok, why = judge_door(code, out, "admit")
        check(ok, f"{name} ({seconds:.1f} s)", why)


def main() -> int:
    global TOOLS, BUDGET, T0
    ap = argparse.ArgumentParser(description="the native lane's CPU-only self-tests and door checks, as one standing probe")
    ap.add_argument("--only", default="", help="comma-separated sections to run besides A and B: selftest, ltx, h3, or none (default: all three)")
    ap.add_argument("--no-core", action="store_true", help="skip the sections that start a host core (ltx, h3)")
    ap.add_argument("--core", default="", metavar="PATH", help="probe-only: use this host core for sections D and E instead of the one this tree or the main checkout holds")
    ap.add_argument("--tools-dir", default="", metavar="DIR", help="run sections C, D and E against the tools in DIR instead of native/tools/gateway_session")
    ap.add_argument("--budget", type=float, default=BUDGET, metavar="SECONDS", help="this probe's own time budget (default %(default)s; the sweep stops a probe at 300)")
    args = ap.parse_args()
    wanted = {part.strip().lower() for part in args.only.split(",") if part.strip()}
    unknown = wanted - set(SECTIONS) - {"none"}
    if unknown:
        ap.error(f"unknown section(s) {sorted(unknown)}; choose from {list(SECTIONS)} or none")
    chosen = set(SECTIONS) if not wanted else wanted & set(SECTIONS)
    if args.tools_dir:
        TOOLS = Path(args.tools_dir).resolve()
    BUDGET, T0 = args.budget, time.time()

    section_a()
    section_b()
    gateway = importlib.util.find_spec("fastapi") is not None
    if "selftest" in chosen:
        section_selftests()
    for key, runner in (("ltx", section_ltx), ("h3", section_h3)):
        if key not in chosen:
            continue
        why = ""
        if args.no_core:
            why = "--no-core"
        elif os.name != "nt":
            why = "the host core is a Windows binary (zethus-core.exe)"
        elif not gateway:
            why = "this interpreter cannot import the gateway (no fastapi), which the door checks load"
        elif args.core:
            core = Path(args.core)
            why = "" if core.is_file() else f"--core {args.core} is not a file"
            print(f"host core for {key}: {core} (given by --core)")
        else:
            core, why = find_host_core()
        if why:
            skip(f"[{'D' if key == 'ltx' else 'E'}] the {'LTX' if key == 'ltx' else 'H3'} door", why)
            continue
        runner(core)
    print(f"{PASSED} PASS / {FAILED} FAIL / {SKIPPED} SKIP   ({time.time() - T0:.0f} s)")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())

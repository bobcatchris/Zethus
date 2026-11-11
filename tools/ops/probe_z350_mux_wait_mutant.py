"""Z-350 mutants: the sliced mux wait's two defences, each switched off in turn, and the case that guards it MUST go red by name.

Why this exists. Z-350's fix (process_wait.cpp wait_in_slices, wired into run_mux_program) is the reason a cancel
reaches the mux within one slice and a wedged ffmpeg cannot hold a job. A fix with no mutant is a fix nobody has
proved can fail - the class Z-822 exists to prevent. process_wait_test.cpp's own comments claim a mutant would be
caught, but until this file nothing compiled the mutated source and checked.

What it does, for each mutant: copy the tree's process_wait.cpp into a scratch tree, apply ONE textual mutation,
build and run process_wait_test through the same native/tools/build.ps1 the suite uses, and require the named case
to FAIL. Then it proves the file is byte-exact: the tree's own source is hashed before and after the whole run and
must be unchanged (nothing is written into the repository - the mutations live in the scratch copy only).

Usage:  python tools/ops/probe_z350_mux_wait_mutant.py [--keep] [--timeout S]
Exit:   0 every mutant was caught and the source is unchanged; 1 a mutant survived (the suite would NOT catch a
        regression) or the source changed; 2 the environment is wrong (no build tool, no source).

CPU only. Builds and runs one test target at BelowNormal priority; no GPU, no lease, no card.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "native" / "core" / "src" / "process_wait.cpp"
SCRATCH_ROOT = ROOT / "Temp" / "qa_scratch" / "z350_mux_wait_mutant"
# One scratch per run. Two lanes ran this probe at the same time (06:24 and 06:39) and built in the same case directories, so
# cmake's own CMakeConfigureLog.yaml was held by the other process and a mutant "did not build" for a reason that had nothing to
# do with the mutation. The run's directory carries this process's id, so a concurrent probe keeps its own cases.
SCRATCH = SCRATCH_ROOT / f"run_{os.getpid()}"
MARKER = ".z350_mutant_scratch"

# The case each mutant must turn red, by the name the test binary prints on a [FAIL] line. Derived from
# process_wait_test.cpp: the case that exists for this row.
GUARD_CASE = "a_wedged_child_stops_on_the_cancel_between_slices"


@dataclass
class Mutant:
    name: str
    what: str
    old: str
    new: str
    expect_fail: str = GUARD_CASE


# The two ways a regression can reintroduce Z-350. Both must red the same case: it is the case that says a wedge
# stops when a cancel asks, which is the whole of the row.
MUTANTS = [
    Mutant(
        "M01-cancel-never-asked",
        "the cancel is never asked between slices (the unbounded wait, named): the wedge can only end at the limit or not at all",
        "    if (cancel != nullptr && (*cancel)()) {\n"
        "      result.end = ProcessWaitEnd::Cancelled;\n"
        "      result.waited_ms = elapsed_ms();\n"
        "      return result;\n"
        "    }\n",
        "    // mutant M01: the cancel is never asked.\n",
    ),
    Mutant(
        "M02-slice-is-the-whole-wait",
        "one sleep of the whole limit instead of slices: the cancel is asked once, so a wedge waits the bound out (the 721-frame defect)",
        "    std::this_thread::sleep_for(std::min(slice, std::chrono::milliseconds{policy.limit.count() > 0\n"
        "                                                                             ? std::max<std::int64_t>(1, policy.limit.count())\n"
        "                                                                             : slice.count()}));\n"
        "    ++result.slices;\n",
        "    // mutant M02: one sleep for the whole wait, whatever the policy says.\n"
        "    std::this_thread::sleep_for(std::chrono::milliseconds{policy.limit.count() > 0 ? policy.limit.count() : 50});\n"
        "    ++result.slices;\n",
    ),
    # Z-350 is the row where the cancel is asked BETWEEN slices, so a cancel asked only after the limit test is
    # the pre-Z-350 shape with a door: the bounded guard case reds it at the bound, which this entry proves.
    Mutant(
        "M03-cancel-checked-after-the-limit",
        "the cancel is asked only after the limit test, so a wait that reaches the bound never hears it (the pre-Z-350 shape with a door)",
        "    if (cancel != nullptr && (*cancel)()) {\n"
        "      result.end = ProcessWaitEnd::Cancelled;\n"
        "      result.waited_ms = elapsed_ms();\n"
        "      return result;\n"
        "    }\n"
        "    if (policy.limit.count() > 0 &&\n",
        "    if (policy.limit.count() > 0 &&\n",
    ),
]


# The MSVC environment native/tools/build.ps1 builds, and nothing else: vcvars64, cmake, ninja. The mutant tree is
# one object and one test, so this is a few seconds of CPU rather than a whole checkout.
BUILD_PS1 = r'''
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$tmp = Join-Path (Split-Path -Parent $root) ".tmp"
New-Item -ItemType Directory -Force -Path $tmp | Out-Null
$vcvars = $null
$vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
if (Test-Path $vswhere) {
  $install = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
  if ($install) { $vcvars = Join-Path $install "VC\Auxiliary\Build\vcvars64.bat" }
}
if (-not $vcvars -or -not (Test-Path $vcvars)) { $vcvars = "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" }
if (-not (Test-Path $vcvars)) { throw "MSVC x64 tools not found" }
$env:TEMP = $tmp; $env:TMP = $tmp; $env:TMPDIR = $tmp
cmd /c "`"$vcvars`" >nul 2>&1 && set" | ForEach-Object {
  if ($_ -match "^([^=]+)=(.*)$") { Set-Item -Path ("env:" + $Matches[1]) -Value $Matches[2] -ErrorAction SilentlyContinue }
}
$env:TEMP = $tmp; $env:TMP = $tmp; $env:TMPDIR = $tmp
$cmake = (Get-Command cmake -ErrorAction SilentlyContinue).Source
if (-not $cmake) { $cmake = "C:\Program Files\CMake\bin\cmake.exe" }
$build = Join-Path $root "build"
& $cmake -S $root -B $build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=cl
if ($LASTEXITCODE -ne 0) { throw "cmake configure failed ($LASTEXITCODE)" }
& $cmake --build $build --target process_wait_test_mutant
if ($LASTEXITCODE -ne 0) { throw "cmake build failed ($LASTEXITCODE)" }
'''

def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def prepare_scratch() -> None:
    """A fresh scratch. A directory this probe did not make is never cleaned (a wrong --scratch must not delete anyone's tree)."""
    if SCRATCH_ROOT.exists() and not (SCRATCH_ROOT / MARKER).exists():
        raise SystemExit(f"probe_z350_mux_wait_mutant: {SCRATCH_ROOT} exists and is not a scratch of this probe; not cleaning it")
    if SCRATCH.exists():
        for child in sorted(SCRATCH.iterdir()):
            if child.name == MARKER:
                continue
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
    SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)
    (SCRATCH_ROOT / MARKER).write_text("scratch of tools/ops/probe_z350_mux_wait_mutant.py; safe to delete\n", encoding="utf-8")
    SCRATCH.mkdir(parents=True, exist_ok=True)


def failing_cases(output: str) -> set[str]:
    """Every case the test binary reported as [ FAILED ], by name (the format zt_test prints)."""
    out: set[str] = set()
    for line in output.splitlines():
        text = line.strip()
        if not text.startswith("[ FAILED ]"):
            continue
        body = text[len("[ FAILED ]"):].strip()
        head, _, _ = body.partition(" (")
        head = head.strip()
        # the binary prints "<suite>.<case>"
        if head:
            out.add(head.rsplit(".", 1)[-1])
    return out


def run_mutant(mutant: Mutant, source_text: str, timeout_s: int, run_timeout_s: int) -> tuple[bool, str]:
    """Apply the mutation to a scratch COPY of process_wait.cpp, build it with the same MSVC environment
    native/tools/build.ps1 uses, run process_wait_test, and say whether the guard case went red by name."""
    if source_text.count(mutant.old) != 1:
        return False, f"the text to mutate appears {source_text.count(mutant.old)} times (must be exactly 1); the source moved"
    case_dir = SCRATCH / mutant.name
    if case_dir.exists():
        shutil.rmtree(case_dir)
    case_dir.mkdir(parents=True)
    (case_dir / "process_wait.cpp").write_text(source_text.replace(mutant.old, mutant.new, 1), encoding="utf-8")
    include_dirs = [
        (ROOT / "native" / "runtime" / "include").as_posix(),
        (ROOT / "native" / "formats" / "include").as_posix(),
        (ROOT / "native" / "abi" / "include").as_posix(),
        (ROOT / "native" / "backends" / "common" / "include").as_posix(),
        (ROOT / "native" / "core" / "include").as_posix(),
    ]
    support_dir = (ROOT / "native" / "tests" / "support").as_posix()
    test_source = (ROOT / "native" / "tests" / "core" / "process_wait_test.cpp").as_posix()
    include_list = " ".join(f'"{d}"' for d in [support_dir, *include_dirs])
    (case_dir / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.28)\n"
        "project(z350_mutant LANGUAGES CXX)\n"
        "set(CMAKE_CXX_STANDARD 20)\nset(CMAKE_CXX_STANDARD_REQUIRED ON)\n"
        "add_executable(process_wait_test_mutant\n"
        f"  process_wait.cpp\n"
        f"  \"{test_source}\"\n"
        f"  \"{(ROOT / 'native' / 'tests' / 'support' / 'zt_main.cpp').as_posix()}\")\n"
        f'target_include_directories(process_wait_test_mutant PRIVATE {include_list})\n'
        "target_compile_definitions(process_wait_test_mutant PRIVATE"
        " ZETHUS_TEST_NAME=\"process_wait_test_mutant\""
        f" ZETHUS_REPO_ROOT_DIR=\"{ROOT.as_posix()}\")\n",
        encoding="utf-8",
    )
    script = case_dir / "build.ps1"
    script.write_text(BUILD_PS1, encoding="utf-8")
    env = dict(os.environ)
    env["TEMP"] = str(ROOT / "Temp")
    env["TMP"] = str(ROOT / "Temp")
    env["TMPDIR"] = str(ROOT / "Temp")
    try:
        built = subprocess.run(
            ["pwsh", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)],
            capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return False, f"the build hit the {timeout_s} s timeout"
    if built.returncode != 0:
        return False, "the mutant did not build: " + (built.stdout or "")[-400:] + (built.stderr or "")[-400:]
    exe = case_dir / "build" / "process_wait_test_mutant.exe"
    if not exe.is_file():
        return False, f"the build reported success but {exe.name} is absent"
    try:
        ran = subprocess.run([str(exe), mutant.expect_fail], capture_output=True, text=True, encoding="utf-8", errors="replace",
                             env=dict(env, ZETHUS_GPU_LEASE_HELD=""), timeout=run_timeout_s)
    except subprocess.TimeoutExpired:
        # A wait that never returns is a hang, and a suite reports a hang as a hang, never as a pass: the kill is the timeout itself
        # (a mutant that removes the cancel altogether has exactly this shape when the case carries no bound of its own).
        return True, (f"the wait never returned within {run_timeout_s} s - a hang, so {mutant.expect_fail} cannot pass; "
                      "pass --run-timeout to raise the bound")
    output = (ran.stdout or "") + (ran.stderr or "")
    red = failing_cases(output)
    tail = " ".join(line.strip() for line in output.splitlines() if line.strip().startswith(("tests run", "veto")))
    if ran.returncode != 0 and mutant.expect_fail in red:
        return True, f"{mutant.expect_fail} red by name; {tail}"
    if mutant.expect_fail in red:
        return True, f"{mutant.expect_fail} red by name; {tail}"
    return False, f"the guard case did not go red (exit {ran.returncode}); red cases: {sorted(red) or 'none'}; {tail}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Z-350: prove the sliced mux wait's guard case reddens when the fix is undone.")
    ap.add_argument("--keep", action="store_true", help="leave the scratch copies in place")
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--run-timeout", type=int, default=120, help="seconds one mutant's test binary may run before it counts as a hang (a kill)")
    args = ap.parse_args(argv)
    if not SOURCE.is_file():
        print(f"probe_z350_mux_wait_mutant: {SOURCE} is absent", file=sys.stderr)
        return 2
    before = sha256(SOURCE)
    prepare_scratch()
    source_text = SOURCE.read_text(encoding="utf-8")
    print(f"source: {SOURCE.relative_to(ROOT)}  sha256 {before}")
    print(f"guard case: {GUARD_CASE}")
    results = []
    for mutant in MUTANTS:
        began = time.time()
        ok, detail = run_mutant(mutant, source_text, args.timeout, args.run_timeout)
        results.append((mutant, ok, detail, time.time() - began))
    after = sha256(SOURCE)
    print()
    caught = 0
    for mutant, ok, detail, seconds in results:
        tag = "KILLED" if ok else "SURVIVED"
        caught += 1 if ok else 0
        print(f"[{tag}] {mutant.name} ({seconds:.1f} s): {mutant.what}")
        if not ok:
            print(f"    {detail[:400]}")
    print(f"\nmutants: {len(results)}, killed: {caught}, survived: {len(results) - caught}")
    same = before == after
    print(f"source byte-exact after the run: {'yes' if same else 'NO'}  (sha256 {after})")
    if not args.keep:
        shutil.rmtree(SCRATCH, ignore_errors=True)   # this run's directory only: a concurrent probe's cases are not ours
    return 0 if caught == len(results) and same else 1


if __name__ == "__main__":
    sys.exit(main())
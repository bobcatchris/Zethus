#!/usr/bin/env python
"""Z-821: ci_check stage 15 asks ``probe_venv_hard_deps.py`` under the PROJECT's venv, and fails BY NAME when that venv is absent.

``probe_venv_hard_deps.py`` (Z-540) asks *the interpreter that runs it* whether the engine's and the gateway's hard
dependencies are present. Its table describes THIS project's stack, so under a foreign interpreter it is meaningless:
run CI from the miniconda on PATH and the probe reads RED naming numpy, uvicorn, gguf, triton-windows, flash_attn,
amd-aiter and einops - none of which that interpreter is supposed to have - and the red is charged to the tree. That
happened on every land. The stage now runs the probe with ``backend/.venv/Scripts/python.exe`` (the interpreter the
stack itself runs), and when that file is missing the stage fails by name, because the venv - not the tree - is the
subject of the check.

What this runs (CPU only, no process beyond the probe itself, nothing under ``backend/.venv`` touched):
  The real ``ci_check.main()`` is not driven here; instead the stage-15 body is exercised the way ci_check runs it, by
  reading the source of ``ci_check.py`` and asserting the three properties the change must have, then by running the
  REAL probe under both kinds of interpreter to prove the change does what it claims:
  P1  stage 15 names ``PROJECT_VENV_PYTHON`` and runs the probe with it, not with ``sys.executable`` (source terms).
  P2  the stage refuses, in a message that names the venv path and the restore source, when the venv python is absent.
  P3  the probe under the project venv reads GREEN (all hard deps present) - the reading the stage will take.
  P4  the probe under a foreign interpreter (a fake venv root: an interpreter with none of the deps) reads RED naming
      more than one missing dependency - the false red the change removes, reproduced on purpose.
  P5  with the real venv root moved aside (a fake path), the stage's absence branch fires: a copy of ci_check.py whose
      ``PROJECT_VENV_PYTHON`` points at a nonexistent file, driven through its stage-15 function, logs the by-name
      refusal and the stage returns False.
Then three mutants of ci_check.py, each one counted text edit, each of which must turn a check above red:
  M1  the probe is run with ``sys.executable`` again (the pre-Z-821 line restored)
  M2  the absence branch is removed (a missing venv falls through and the probe is asked of a foreign interpreter)
  M3  the absence branch names no path (it fails, but not BY NAME: the reader cannot tell which file is missing)

  python tools/ops/probe_ci_venv_interpreter.py                 the source checks, the two readings, the fake-root stage
  python tools/ops/probe_ci_venv_interpreter.py --file PATH     the same on another copy of ci_check.py
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CI = ROOT / "tools" / "ops" / "ci_check.py"
PROBE = ROOT / "tools" / "ops" / "probe_venv_hard_deps.py"

RESULTS: list[tuple[str, bool, str]] = []


def holds(name: str, ok: bool, detail: str = "") -> bool:
    RESULTS.append((name, bool(ok), detail))
    return bool(ok)


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def load_module(path: Path, tag: str):
    spec = importlib.util.spec_from_file_location(f"ci_check_z821_{tag}", str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def stage15_source(src: str) -> str:
    """The text of check_gateway_pins, where the venv probe is asked."""
    start = src.index("def check_gateway_pins(")
    nxt = src.find("\ndef ", start + 1)
    return src[start:nxt if nxt != -1 else len(src)]


def run_probe(python_exe: str) -> tuple[int, str]:
    res = subprocess.run([python_exe, str(PROBE), "--ci"], cwd=str(ROOT), capture_output=True, text=True, timeout=120)
    return res.returncode, (res.stdout or "") + (res.stderr or "")


def runs_python(exe: str) -> bool:
    """Whether a candidate is an interpreter at all. A Microsoft Store app-execution alias (WindowsApps/python3.exe)

    is a stub that exits 9009 asking you to install Python: it is a FILE that looks like an interpreter, and asking it
    to run the probe yields a nonzero exit with no MISSING lines, which the chooser below would otherwise read as "a
    foreign interpreter with missing deps" and red the stage on every land on that host.
    """
    try:
        res = subprocess.run([exe, "-c", "import sys; print(sys.version_info[0])"], capture_output=True, text=True,
                             timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return res.returncode == 0 and (res.stdout or "").strip().isdigit()


def foreign_interpreter() -> str | None:
    """A real interpreter with none of the project's deps: the pythons on PATH first, then the per-user installs,

    then the machine-wide ones, then sys.base_prefix. Only candidates that actually run Python are considered, so a
    Store alias stub cannot stand in for an interpreter.
    """
    import shutil
    cands: list[str | None] = [shutil.which("python"), shutil.which("python3")]
    local = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Python"
    cands += [str(q) for q in sorted(local.glob("Python3*/python.exe"), reverse=True)]
    cands += [r"C:\ProgramData\miniconda3\python.exe", str(Path(sys.base_prefix) / "python.exe")]
    me = Path(sys.executable).resolve()
    for cand in cands:
        if not cand or not Path(cand).is_file() or Path(cand).resolve() == me:
            continue
        if not runs_python(cand):
            continue
        rc, _ = run_probe(cand)
        if rc != 0:
            return cand
    return None

def run_absence_branch(mod, fake_venv: Path) -> tuple[bool, str]:
    """Drive the stage's absence branch: point PROJECT_VENV_PYTHON at a missing file and call the stage.

    Only the venv interpreter is faked; the probe FILE is the real one, so the branch that fires is the
    is_file() refusal, which is what a missing venv produces in production too. The module is loaded from a
    temp copy, so its ROOT would be that temp dir: point ROOT and the probe paths at the real repo first.
    """
    mod.ROOT = ROOT
    mod.PROJECT_VENV_PYTHON = fake_venv
    out = io.StringIO()
    ok = None
    with contextlib.redirect_stdout(out):
        ok = mod.check_gateway_pins()
    return bool(ok), out.getvalue()


def mutant_anchor(src: str, needle: str) -> bool:
    return src.count(needle) == 1


def mutate(src: str, old: str, new: str, count: int = 1) -> str:
    n = src.count(old)
    if n != count:
        raise SystemExit(f"[probe error] mutant anchor found {n} times, not {count}: {old[:70]!r}")
    return src.replace(old, new)


def mutants(src: str) -> list[tuple[str, str]]:
    run_line_old = "        res4 = subprocess.run([str(PROJECT_VENV_PYTHON), str(p4), \"--ci\"], cwd=str(ROOT),"
    run_line_new = "        res4 = subprocess.run([sys.executable, str(p4), \"--ci\"], cwd=str(ROOT),"
    absent_guard = ("    if not PROJECT_VENV_PYTHON.is_file():\n"
                    "        log(f\"probe_venv_hard_deps.py: the project venv's interpreter is missing at \"\n")
    named_old = "            f\"{PROJECT_VENV_PYTHON.relative_to(ROOT)}; the dependency table describes that venv, so the check cannot run \"\n"
    named_new = "            f\"a project venv; the dependency table describes it, so the check cannot run \"\n"
    return [
        ("M1 the probe is asked of the running interpreter again",
         mutate(src, run_line_old, run_line_new)),
        ("M2 the missing-venv refusal is removed",
         mutate(src, "    if not PROJECT_VENV_PYTHON.is_file():\n", "    if False and not PROJECT_VENV_PYTHON.is_file():\n")),
        ("M3 the refusal fails without naming the venv path",
         mutate(src, named_old, named_new)),
    ]


def run_source_checks(src: str, label: str) -> None:
    body = stage15_source(src)
    holds(f"{label}P1 stage 15 runs the probe with PROJECT_VENV_PYTHON, not sys.executable",
          "PROJECT_VENV_PYTHON" in body and "subprocess.run([str(PROJECT_VENV_PYTHON), str(p4), \"--ci\"]" in body
          and "subprocess.run([sys.executable, str(p4)" not in body,
          f"venv_run={'str(PROJECT_VENV_PYTHON), str(p4)' in body} sys_run={'sys.executable, str(p4)' in body}")
    named_refusal = 'is missing at "\n            f"{PROJECT_VENV_PYTHON.relative_to(ROOT)}'
    holds(f"{label}P2 stage 15 refuses by name when the venv python is absent",
          "if not PROJECT_VENV_PYTHON.is_file():" in body
          and named_refusal in body
          and "docs/VENV_SOURCES.md" in body and "return False" in body,
          "names the venv's own path and the restore source")


def run_reading_checks(label: str) -> None:
    # The venv this checks is the one ci_check itself resolved (it finds the shared checkout's venv from a linked
    # worktree), so the probe and the stage can never disagree about which interpreter they mean.
    mod = load_module(CI, "reading")
    real = str(mod.PROJECT_VENV_PYTHON)
    if Path(real).is_file():
        rc, out = run_probe(real)
        holds(f"{label}P3 the probe under the project venv reads GREEN (exit 0, all present)",
              rc == 0 and "all" in out and "present" in out, f"exit={rc} tail={out.strip().splitlines()[-1] if out.strip() else ''}")
    else:
        holds(f"{label}P3 the probe under the project venv reads GREEN", False, f"{real} absent")
    foreign = foreign_interpreter()
    if foreign:
        rc, out = run_probe(foreign)
        missing = [ln for ln in out.splitlines() if ln.lstrip().startswith("MISSING ")]
        holds(f"{label}P4 the probe under a foreign interpreter reads RED naming several missing deps (the false red Z-821 removes)",
              rc != 0 and len(missing) >= 2, f"interp={foreign} exit={rc} missing={len(missing)}")
    else:
        holds(f"{label}P4 the probe under a foreign interpreter reads RED", False,
              "no second interpreter with missing deps found on this host")


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default=str(CI), help="another copy of ci_check.py")
    args = ap.parse_args(argv)
    ci_path = Path(args.file)
    src = read(ci_path)

    run_source_checks(src, "")
    run_reading_checks("")

    # P5: the absence branch, on a copy whose venv path points nowhere (the real probe file is untouched).
    # The fake venv sits UNDER the real repo root, because the stage names it by its path relative to ROOT;
    # pointing it outside ROOT raises before the log line, which is not the case under test.
    with tempfile.TemporaryDirectory(dir=str(ROOT)) as td:
        fake_ci = Path(td) / "ci_check.py"
        fake_venv = Path(td) / "no_such_venv" / "Scripts" / "python.exe"
        fake_ci.write_text(src, encoding="utf-8")
        try:
            mod = load_module(fake_ci, "abs")
            ok, out = run_absence_branch(mod, fake_venv)
            holds("P5 the stage refuses (returns False) and logs a by-name sentence when the venv python is absent",
                  ok is False and "is missing at" in out and "python.exe" in out,
                  f"stage_ok={ok} named={'python.exe' in out}")
        except Exception as exc:  # pragma: no cover - a load failure is the probe's own error
            holds("P5 the stage refuses by name when the venv python is absent", False, f"load/run error: {exc!r}")

    # Mutants: each edit must break P1 or P2 (the source-level properties the change owns). The checks a mutant
    # breaks are printed as its evidence and then dropped from the run's own tally: a mutant going red is the
    # intended outcome, so counting its reds as probe failures would read RED on a healthy file.
    for name, mutated in mutants(src):
        with tempfile.TemporaryDirectory() as td:
            mp = Path(td) / "ci_check.py"
            mp.write_text(mutated, encoding="utf-8")
            before = len(RESULTS)
            run_source_checks(mutated, f"[{name}] ")
            broke = any(not ok for _n, ok, _d in RESULTS[before:])
            evidence = "; ".join(d for _n, ok, d in RESULTS[before:] if not ok) or "no check went red"
            del RESULTS[before:]
            holds(f"MUTANT: {name} turns a source check red", broke, evidence)

    fails = [n for n, ok, _d in RESULTS if not ok]
    for n, ok, d in RESULTS:
        print(f"  [{'PASS' if ok else 'FAIL'}] {n}" + (f" - {d}" if d and not ok else ""))
    print(f"probe_ci_venv_interpreter self-test: {'GREEN' if not fails else 'RED'} ({len(fails)} failing, {len(RESULTS)} checks)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
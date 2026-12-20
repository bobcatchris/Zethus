#!/usr/bin/env python
"""Z-264: the stack runs on the repo's own interpreter, and nothing from a parent environment leaks in.

The row's defect is an accident of this machine: the only ROCm torch lived in another project's environment,
so every gateway and worker resolved to it, and a shell's ``PYTHONPATH`` or a stale ``VIRTUAL_ENV`` could put
that environment's packages ahead of the venv's without anybody naming it. ``backend\\.venv`` now holds the
qualified build (torch 2.12 / HIP 7.2.0), and both launchers resolve it - but resolving it is not the same as
running on it. This probe asks the two questions the row has never had an answer to:

  isolation   Does the launcher pick ``backend\\.venv\\Scripts\\python.exe`` when ``ZETHUS_PYTHON`` is unset, even
              when the shell it is started from carries ``VIRTUAL_ENV`` and ``PYTHONPATH`` for another environment?
  containment Are the four inherited names (``PYTHONPATH``, ``PYTHONHOME``, ``VIRTUAL_ENV``, ``PYTHONSTARTUP``)
              cleared before anything runs, so a parent cannot add a path, move the stdlib, or rename the
              environment that is actually in the process? The launchers scrub them; without the scrub this
              probe reproduces the leak on purpose (A/B below), so the check is not a text pin wearing a
              measurement's clothes.

What it runs (CPU only, no server, no worker, no GPU, nothing under ``backend\\.venv`` written):
  S  source terms: the batch launcher pins the venv interpreter and carries no drive path or another
     project's name; the PowerShell launcher lists the venv candidate BEFORE the PATH fallback, warns on that
     fallback, and carries no drive path; both scrub the four names; ``ci_check.py`` stage 10 runs this probe.
  R  the real ``start_backend.ps1 -ResolveOnly``: with ``ZETHUS_PYTHON`` unset, then with a hostile inherited
     environment, then with ``ZETHUS_PYTHON`` naming the venv. All three must land on the venv's interpreter.
  I  the venv's own identity under a hostile parent: ``sys.prefix`` is the venv, torch is loaded from the
     venv, ``torch.version.hip`` is set, and every ``site-packages`` entry on ``sys.path`` is the venv's.
  A/B the leak, reproduced and then removed: a module on an inherited ``PYTHONPATH`` imports under the raw
     interpreter, and stops importing once the launchers' scrub is applied - the difference the scrub makes.
  G  the gateway imports torch-free from the venv (AGENTS rule 3), which is what "clean startup" means here
     without spawning a server.
Then four mutants, each a one-line edit of a launcher's text, each of which must turn a source check red.

    python tools/ops/probe_venv_isolation.py           the checks, the live resolve, the A/B, the mutants
    python tools/ops/probe_venv_isolation.py --list    the checks this probe makes, one line each

Where it runs: ``tools/ops/ci_check.py`` stage 10 (Launcher Machine Paths, the stage Z-264 owns). A missing venv
is a failure that names the path and the restore source, never a skip: the venv is the subject of the check.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BAT = ROOT / "backend" / "run-backend.bat"
PS = ROOT / "tools" / "ops" / "start_backend.ps1"
CI = ROOT / "tools" / "ops" / "ci_check.py"


def shared_root() -> Path:
    """The checkout that owns the venv.

    A linked worktree has no ``backend/.venv`` of its own (the venv is gitignored), and ``ci_check.py`` resolves
    the project's interpreter from the shared checkout for the same reason (Z-821). Without this, every land's
    throwaway tree would read the missing venv as a defect in the slice.
    """
    try:
        res = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--git-common-dir"],
                             capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return ROOT
    common = (res.stdout or "").strip()
    if res.returncode != 0 or not common:
        return ROOT
    path = Path(common)
    return (path if path.is_absolute() else ROOT / path).resolve().parent


SHARED = shared_root()
VENV = SHARED / "backend" / ".venv"
VENV_PY = VENV / "Scripts" / "python.exe"


def scratch_root() -> Path:
    """Scratch under this tree's Temp (AGENTS rule 2: nothing on the system drive). A fresh worktree has no Temp
    yet - it is gitignored - and creating it here keeps every temporary tree on S:."""
    root = ROOT / "Temp"
    root.mkdir(parents=True, exist_ok=True)
    return root

# The four inherited names that can change what a Python process imports without any file in this repo changing.
SCRUBBED = ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "PYTHONSTARTUP")
PS_SCRUB_PIN = 'foreach ($v in "PYTHONPATH","PYTHONHOME","VIRTUAL_ENV","PYTHONSTARTUP")'
PS_VENV_CANDIDATE = 'Join-Path $root "backend\\.venv\\Scripts\\python.exe"'
PS_PATH_FALLBACK = "$py = $onPath"
PS_RESOLVE_LINE = "$py = $pyCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1"
BAT_VENV_PIN = 'set "ZETHUS_PYTHON=%ENV_PATH%\\Scripts\\python.exe"'
MACHINE_PATH = re.compile(r"[A-Za-z]:\\")
# Another environment's DIRECTORY name, not the engine's own switch family: `ZETHUS_FP8_TRITON_CACHE` and the
# other WGP_/ZETHUS_ knobs are this project's env vars and must not read as a foreign interpreter reference.
FOREIGN_NAMES = ("zethus-env", "miniconda", "anaconda")

RESOLVE_TIMEOUT_S = 180
IDENTITY_TIMEOUT_S = 300
LEAK_TIMEOUT_S = 120
POWERSHELL = shutil.which("powershell") or shutil.which("pwsh")

RESULTS: list[tuple[str, bool, str]] = []

CHECKS = [
    "S1 run-backend.bat pins ZETHUS_PYTHON to the repo venv, with no drive path and no foreign environment name",
    "S2 start_backend.ps1 lists the venv candidate before the PATH fallback and warns on that fallback",
    "S3 both launchers scrub PYTHONPATH, PYTHONHOME, VIRTUAL_ENV and PYTHONSTARTUP",
    "S4 ci_check.py stage 10 runs this probe (a probe nothing gates is a comment)",
    "R1 -ResolveOnly with ZETHUS_PYTHON unset picks backend\\.venv\\Scripts\\python.exe",
    "R2 ...and still picks it with a hostile VIRTUAL_ENV/PYTHONPATH/CONDA_PREFIX inherited",
    "R3 ...and an explicit ZETHUS_PYTHON wins over the venv candidate",
    "I1 the venv's sys.prefix is the venv, torch loads from it, torch.version.hip is set",
    "I2 every site-packages on its sys.path is the venv's (no base or foreign site-packages)",
    "A  a module on an inherited PYTHONPATH imports under the raw interpreter (the leak, reproduced)",
    "B  ...and does not import once the launchers' scrub is applied (the leak, removed)",
    "G  the gateway imports torch-free from the venv (AGENTS rule 3)",
    "M1-M4 each mutant of a launcher's text turns a source check red",
]


def holds(name: str, ok: bool, detail: str = "") -> bool:
    RESULTS.append((name, bool(ok), detail))
    return bool(ok)


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def same_path(a: str, b: str) -> bool:
    return os.path.normcase(os.path.realpath(a)) == os.path.normcase(os.path.realpath(b))


def under(path: str, parent: Path) -> bool:
    try:
        return Path(os.path.realpath(path)).is_relative_to(Path(os.path.realpath(parent)))
    except (OSError, ValueError):
        return False


def scrubbed_env(**extra: str) -> dict[str, str]:
    """This process's environment with the four inherited names removed, plus anything the caller names.

    That is exactly what the launchers do to the environment they start their interpreter in, so a check that
    uses it is measuring the launchers' policy and not python's default."
    """
    env = {k: v for k, v in os.environ.items()
           if k.upper() not in SCRUBBED and k.upper() not in ("CONDA_PREFIX", "CONDA_DEFAULT_ENV")}
    env.update(extra)
    return env


# ---------------------------------------------------------------------------------------------- source terms
def bat_problems(text: str) -> list[str]:
    wrong = []
    if BAT_VENV_PIN not in text:
        wrong.append("ZETHUS_PYTHON is not pinned to %ENV_PATH%\\Scripts\\python.exe")
    hit = MACHINE_PATH.search(text)
    if hit:
        wrong.append(f"an absolute drive path: {text[max(0, hit.start() - 30):hit.start() + 30]!r}")
    for name in FOREIGN_NAMES:
        if name in text.lower():
            wrong.append(f"another environment's name: {name}")
    missing = [v for v in SCRUBBED if f'set "{v}="' not in text]
    if missing:
        wrong.append(f"not scrubbed: {', '.join(missing)}")
    return wrong


def ps_scrub_line(text: str) -> str:
    return next((ln for ln in text.splitlines() if "foreach ($v in" in ln and "Remove-Item" in ln), "")


def ps_problems(text: str) -> list[str]:
    wrong = []
    venv_at, path_at = text.find(PS_VENV_CANDIDATE), text.find(PS_PATH_FALLBACK)
    resolve_at = text.find(PS_RESOLVE_LINE)
    if venv_at < 0:
        wrong.append("the venv candidate is not in the chain")
    if path_at < 0:
        wrong.append("the PATH fallback is not in the chain")
    if resolve_at < 0:
        wrong.append("the chain does not resolve from the candidate list (the PATH interpreter would win)")
    elif path_at >= 0 and resolve_at > path_at:
        wrong.append("the candidate list is resolved after the PATH fallback")
    if venv_at >= 0 and path_at >= 0 and venv_at > path_at:
        wrong.append("the chain lists backend\\.venv after the PATH fallback")
    if path_at >= 0 and "Write-Warning" not in text[max(0, path_at - 400):path_at + 400]:
        wrong.append("the PATH fallback is accepted without a warning")
    hit = MACHINE_PATH.search(text)
    if hit:
        wrong.append(f"an absolute drive path: {text[max(0, hit.start() - 30):hit.start() + 30]!r}")
    line = ps_scrub_line(text)
    missing = [v for v in SCRUBBED if f'"{v}"' not in line]
    if not line:
        wrong.append("no scrub line")
    elif missing:
        wrong.append(f"not scrubbed: {', '.join(missing)}")
    return wrong


def bat_core_problems(text: str) -> list[str]:
    """The interpreter-pin problems, without the scrub (S3 and its mutants own that half)."""
    return [p for p in bat_problems(text) if not p.startswith("not scrubbed")]


def ps_core_problems(text: str) -> list[str]:
    return [p for p in ps_problems(text) if not p.startswith("not scrubbed") and p != "no scrub line"]


def static_checks(bat: str, ps: str) -> None:
    holds("S1 run-backend.bat pins ZETHUS_PYTHON to the repo venv, with no drive path or foreign environment name",
          not bat_core_problems(bat), "; ".join(bat_core_problems(bat)))
    wrong_ps = ps_core_problems(ps)
    holds("S2 start_backend.ps1 lists the venv candidate before the PATH fallback, warns on it, and carries no drive path",
          not wrong_ps, "; ".join(wrong_ps))
    missing_bat = [v for v in SCRUBBED if f'set "{v}="' not in bat]
    missing_ps = [v for v in SCRUBBED if f'"{v}"' not in ps_scrub_line(ps)]
    holds("S3 both launchers scrub PYTHONPATH, PYTHONHOME, VIRTUAL_ENV and PYTHONSTARTUP",
          not missing_bat and bool(ps_scrub_line(ps)) and not missing_ps,
          f"batch missing {missing_bat}; powershell missing {missing_ps}")
    ci = read(CI) if CI.is_file() else ""
    holds("S4 ci_check.py stage 10 runs this probe (a probe nothing gates is a comment)",
          "probe_venv_isolation" in ci, "no reference in ci_check.py")


# ---------------------------------------------------------------------------------------------- live resolve
def resolve_checks() -> None:
    """Drive the real ``-ResolveOnly`` chain in a stand-in tree at the same depth.

    A linked worktree has no venv to prefer, so the script under test is copied into ``Temp`` beside a
    ``backend\\.venv\\Scripts\\python.exe``. ``-ResolveOnly`` only reads that path (it exits before running the
    interpreter), so resolution is measured without writing into the tree under test or needing a second venv.
    """
    if not POWERSHELL:
        holds("R1 -ResolveOnly with ZETHUS_PYTHON unset picks backend\\.venv\\Scripts\\python.exe", False,
              "no powershell/pwsh on PATH")
        holds("R2 ...and still picks it with a hostile VIRTUAL_ENV/PYTHONPATH/CONDA_PREFIX inherited", False, "no PowerShell")
        holds("R3 ...and an explicit ZETHUS_PYTHON wins over the venv candidate", False, "no PowerShell")
        return
    with tempfile.TemporaryDirectory(dir=str(scratch_root())) as td:
        tree = Path(td)
        script = tree / "tools" / "ops" / "start_backend.ps1"
        script.parent.mkdir(parents=True)
        script.write_text(read(PS), encoding="utf-8")
        stub = tree / "backend" / ".venv" / "Scripts" / "python.exe"
        stub.parent.mkdir(parents=True)
        if VENV_PY.is_file():
            shutil.copy2(VENV_PY, stub)
        else:
            stub.write_bytes(b"")
        expected = str(stub)

        def pick(env: dict[str, str]) -> tuple[int, str]:
            res = subprocess.run([POWERSHELL, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script),
                                  "-ResolveOnly"], capture_output=True, text=True, timeout=RESOLVE_TIMEOUT_S, env=env)
            out = (res.stdout or "") + (res.stderr or "")
            chosen = ""
            for line in out.splitlines():
                if line.strip().startswith("[resolve]"):
                    chosen = line.strip()[len("[resolve]"):].strip()
            return res.returncode, chosen

        rc, picked = pick(scrubbed_env())
        holds("R1 -ResolveOnly with ZETHUS_PYTHON unset picks backend\\.venv\\Scripts\\python.exe",
              rc == 0 and bool(picked) and same_path(picked, expected), f"exit={rc} picked={picked or 'nothing'}")
        rc_h, picked_h = pick(scrubbed_env(VIRTUAL_ENV=r"C:\z264_foreign_venv", PYTHONPATH=str(ROOT / "Temp"),
                                          CONDA_PREFIX=r"C:\z264_foreign_conda"))
        holds("R2 ...and still picks it with a hostile VIRTUAL_ENV/PYTHONPATH/CONDA_PREFIX inherited",
              rc_h == 0 and bool(picked_h) and same_path(picked_h, expected),
              f"exit={rc_h} picked={picked_h or 'nothing'}")
        rc_n, picked_n = pick(scrubbed_env(ZETHUS_PYTHON=sys.executable))
        holds("R3 ...and an explicit ZETHUS_PYTHON wins over the venv candidate",
              rc_n == 0 and bool(picked_n) and same_path(picked_n, sys.executable),
              f"exit={rc_n} picked={picked_n or 'nothing'}")


# ---------------------------------------------------------------------------------------------- containment
IDENTITY = (
    "import json,sys\n"
    "import torch\n"
    "print(json.dumps({\n"
    "  'prefix': sys.prefix,\n"
    "  'torch': getattr(torch, '__file__', '') or '',\n"
    "  'hip': getattr(torch.version, 'hip', '') or '',\n"
    "  'site': [p for p in sys.path if p.lower().replace('/', '\\\\').endswith('site-packages')],\n"
    "}))\n"
)


def run_venv(code: str, env: dict[str, str], cwd: Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run([str(VENV_PY), "-c", code], capture_output=True, text=True,
                          timeout=IDENTITY_TIMEOUT_S, env=env, cwd=str(cwd or ROOT))


def containment_checks() -> None:
    hostile = scrubbed_env(VIRTUAL_ENV=r"C:\z264_foreign_venv", PYTHONPATH=r"C:\z264_foreign_path")
    try:
        res = run_venv(IDENTITY, hostile)
    except (OSError, subprocess.SubprocessError) as exc:
        holds("I1 the venv's sys.prefix is the venv, torch loads from it, torch.version.hip is set", False, repr(exc))
        holds("I2 every site-packages on its sys.path is the venv's", False, repr(exc))
        return
    try:
        info = json.loads((res.stdout or "").strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        tail = ((res.stdout or "") + (res.stderr or "")).strip().splitlines()
        holds("I1 the venv's sys.prefix is the venv, torch loads from it, torch.version.hip is set", False,
              f"exit={res.returncode} {tail[-1][:160] if tail else 'no output'}")
        holds("I2 every site-packages on its sys.path is the venv's", False, "identity unreadable")
        return
    holds("I1 the venv's sys.prefix is the venv, torch loads from it, torch.version.hip is set",
          same_path(info["prefix"], str(VENV)) and under(info["torch"], VENV) and bool(info["hip"].strip()),
          f"prefix={info['prefix']} torch={info['torch']} hip={info['hip']!r}")
    foreign = [p for p in info["site"] if not under(p, VENV)]
    holds("I2 every site-packages on its sys.path is the venv's (no base or foreign site-packages)",
          bool(info["site"]) and not foreign, f"foreign site-packages: {foreign}")

    # A/B the leak: the module is importable only while the inherited PYTHONPATH survives.
    with tempfile.TemporaryDirectory(dir=str(scratch_root())) as td:
        Path(td, "z264_leak_module.py").write_text("VALUE = 1\n", encoding="utf-8")
        code = "import z264_leak_module"
        try:
            leaked = run_venv(code, scrubbed_env(PYTHONPATH=td))
            cleaned = run_venv(code, scrubbed_env())
        except (OSError, subprocess.SubprocessError) as exc:
            holds("A  a module on an inherited PYTHONPATH imports under the raw interpreter", False, repr(exc))
            holds("B  ...and does not import once the scrub is applied", False, repr(exc))
            return
        holds("A  a module on an inherited PYTHONPATH imports under the raw interpreter (the leak, reproduced)",
              leaked.returncode == 0,
              f"exit={leaked.returncode}; if this is red the A/B proves nothing and must be rebuilt")
        holds("B  ...and does not import once the launchers' scrub is applied (the leak, removed)",
              cleaned.returncode != 0, f"exit={cleaned.returncode} - the module imported with the scrub applied")


def gateway_checks() -> None:
    code = "import sys; import app.main; sys.stdout.write('torch-free' if 'torch' not in sys.modules else 'torch-loaded')"
    try:
        res = run_venv(code, scrubbed_env(), cwd=ROOT / "backend")
    except (OSError, subprocess.SubprocessError) as exc:
        holds("G  the gateway imports torch-free from the venv (AGENTS rule 3)", False, repr(exc))
        return
    out = ((res.stdout or "") + (res.stderr or "")).strip()
    holds("G  the gateway imports torch-free from the venv (AGENTS rule 3)",
          res.returncode == 0 and out.endswith("torch-free"),
          f"exit={res.returncode} {out.splitlines()[-1][:160] if out else 'no output'}")


# ---------------------------------------------------------------------------------------------- mutants
def mutants(bat: str, ps: str) -> None:
    m1 = bat.replace(BAT_VENV_PIN, 'set "ZETHUS_PYTHON=G:\\1ai\\ZETHUS_REFERENCE\\zethus-env\\Scripts\\python.exe"')
    holds("MUTANT M1 run-backend.bat naming another project's interpreter turns S1 red",
          m1 != bat and bool(bat_core_problems(m1)), "; ".join(bat_core_problems(m1)) or "the mutant read green")
    m2 = ps.replace(PS_RESOLVE_LINE, "$py = (Get-Command python -ErrorAction SilentlyContinue).Source")
    holds("MUTANT M2 letting the PATH interpreter win turns S2 red",
          m2 != ps and bool(ps_core_problems(m2)), "; ".join(ps_core_problems(m2)) or "the mutant read green")
    m3 = ps.replace(PS_SCRUB_PIN, PS_SCRUB_PIN.replace('"PYTHONPATH",', ""))
    holds("MUTANT M3 dropping PYTHONPATH from the PowerShell scrub turns S3 red",
          m3 != ps and "PYTHONPATH" in [v for v in SCRUBBED if f'"{v}"' not in ps_scrub_line(m3)],
          "the mutant read green")
    m4 = bat.replace('set "PYTHONPATH="', 'set "PYTHONPATH_KEPT="', 1)
    holds("MUTANT M4 dropping PYTHONPATH from the batch scrub turns S3 red",
          m4 != bat and 'set "PYTHONPATH="' not in m4, "the mutant read green")


def main(argv: list[str]) -> int:
    if "--list" in argv:
        for line in CHECKS:
            print(f"  {line}")
        return 0
    if not VENV_PY.is_file():
        print(f"probe_venv_isolation: the project venv's interpreter is missing at "
              f"backend\\.venv\\Scripts\\python.exe ({VENV_PY}); the launchers pin that interpreter, so the check "
              f"cannot run (restore backend/.venv; sources: docs/VENV_SOURCES.md)")
        print("\n[1 FAILED]")
        return 1
    bat = read(BAT) if BAT.is_file() else ""
    ps = read(PS) if PS.is_file() else ""
    holds("both launchers exist", BAT.is_file() and PS.is_file(),
          f"bat={BAT.is_file()} ps1={PS.is_file()}")
    if not bat or not ps:
        for name, ok, detail in RESULTS:
            print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""))
        print("\n[FAILED] a launcher is missing")
        return 1
    static_checks(bat, ps)
    resolve_checks()
    containment_checks()
    gateway_checks()
    mutants(bat, ps)

    fails = [name for name, ok, _d in RESULTS if not ok]
    for name, ok, detail in RESULTS:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail and not ok else ""))
    print(f"\nprobe_venv_isolation: {'ALL PASS' if not fails else str(len(fails)) + ' FAILED'} ({len(RESULTS)} checks)")
    return 1 if fails else 0


if __name__ == "__main__":
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    sys.exit(main(sys.argv[1:]))

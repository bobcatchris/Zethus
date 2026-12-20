"""Probe (Z-420): the FP8 kernel's autotune cache lives under this tree's Temp, never under the user's profile on C:.

backend/engine/shared/kernels/fp8_w8a16_triton.py keeps its autotune result in its own JSON file, ``ZETHUS_FP8_TRITON_CACHE``, which defaults to
``C:/Users/<user>/.triton/autotune/zethus_fp8_w8a16_cache.json``. Whether that file exists decides whether the Z-405 fallback runs (a fresh file
exercised it, the warm one did not), and it was outside the pins of AGENTS.md rule 2. The launchers now pin it beside the other seven caches,
and the worker's own start-up defaults carry a floor under this tree's Temp for any other way of starting it.

What this proves (CPU, no card, no job; it starts nothing but short child processes and reads nothing under the user's profile):
  A  backend/run-backend.bat (the launcher the owner runs) sets the variable under %ZETHUS_TEMP%
  B  tools/ops/start_backend.ps1 sets it under the Temp of its tree
  C  the worker environment BUILT BY the launcher: the set-lines of run-backend.bat are run in cmd with %~dp0 expanded and the variable
     read back; it prints a path under <tree>/Temp and not under the user's profile or any .triton folder
  D  the worker's own start-up defaults (engine_bridge.set_environment_defaults) give the same kind of path in a clean environment,
     leave a value the operator already set alone, and do not import torch
  E  the kernel module reads the variable (the path is read from the environment at import), checked in its source
  F  the user's file C:/Users/<user>/.triton/autotune/zethus_fp8_w8a16_cache.json is only named for the record (stat), never opened here
  G  five mutants turn it red: the variable dropped from the .bat (A and C red), dropped from the .ps1 (B red), the launcher's path pointed at the
     user's profile (C red), the worker's floor pointed at the user's profile (D red) and the floor skipped (D red)

Run with backend/.venv/Scripts/python.exe.
"""
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.engine import engine_bridge as eb              # noqa: E402

assert "torch" not in sys.modules, "the gateway side must stay torch-free"

VAR = "ZETHUS_FP8_TRITON_CACHE"
BAT = ROOT / "backend" / "run-backend.bat"
PS1 = ROOT / "tools" / "ops" / "start_backend.ps1"
KERNEL = ROOT / "backend" / "engine" / "shared" / "kernels" / "fp8_w8a16_triton.py"
USER_FILE = Path.home() / ".triton" / "autotune" / "zethus_fp8_w8a16_cache.json"
failures = 0


def check(ok: bool, label: str, detail: str = "", quiet: bool = False) -> bool:
    global failures
    if not quiet:
        failures += 0 if ok else 1
        print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f"  -- {detail}" if detail else ""), flush=True)
    return bool(ok)


def under(path: str, base: Path) -> bool:
    try:
        Path(path).resolve().relative_to(base.resolve())
        return True
    except (ValueError, OSError):
        return False


def on_s(path: str | None) -> bool:
    """Under this tree's Temp, not under the user's home and not in any .triton folder."""
    if not path:
        return False
    return (under(path, ROOT / "Temp") and not under(path, Path.home())
            and ".triton" not in Path(path).parts and path.lower().endswith(".json"))


def bat_sets_it(text: str) -> bool:
    return bool(re.search(rf'^\s*set\s+"{VAR}=%ZETHUS_TEMP%\\[^"]+\.json"\s*$', text, re.MULTILINE | re.IGNORECASE))


def ps1_sets_it(text: str) -> bool:
    return bool(re.search(rf'^\s*\$env:{VAR}\s*=\s*Join-Path[^\n]*\$T\b[^\n]*\.json', text, re.MULTILINE))


def launcher_env(bat_text: str) -> str | None:
    """Run the set-lines of the .bat (from ZETHUS_TEMP to the last cache pin) in cmd, with %~dp0 expanded, and read the variable back."""
    lines = bat_text.splitlines()
    start = next((i for i, ln in enumerate(lines) if ln.lstrip().lower().startswith('set "zethus_temp=')), None)
    end = max((i for i, ln in enumerate(lines) if ln.lstrip().lower().startswith('set "miopen_custom_cache_dir=')
               or ln.lstrip().lower().startswith(f'set "{VAR.lower()}=')), default=None)
    if start is None or end is None:
        return None
    body = [ln.replace("%~dp0", str(BAT.parent) + "\\") for ln in lines[start:end + 1]
            if ln.lstrip().lower().startswith(("set ", "if not exist")) and "mkdir" not in ln.lower()]
    script = "@echo off\r\nsetlocal enabledelayedexpansion\r\n" + "\r\n".join(body) + f"\r\necho {VAR}=%{VAR}%\r\n"
    with tempfile.NamedTemporaryFile("w", suffix=".cmd", delete=False, dir=ROOT / "Temp" if (ROOT / "Temp").is_dir() else None,
                                     newline="") as fh:
        fh.write(script)
        path = fh.name
    try:
        env = {k: v for k, v in os.environ.items() if k.upper() != VAR}
        out = subprocess.run(["cmd", "/c", path], env=env, capture_output=True, text=True, timeout=60)
    finally:
        os.unlink(path)
    for ln in out.stdout.splitlines():
        if ln.startswith(VAR + "="):
            value = ln.split("=", 1)[1].strip()
            return None if value in ("", f"%{VAR}%") else value
    return None


CHILD = (
    "import json, os, sys\n"
    f"sys.path.insert(0, {str(ROOT / 'backend')!r})\n"
    "from app.engine import engine_bridge as eb\n"
    "{pre}\n"
    "eb.set_environment_defaults()\n"
    f"print(json.dumps({{'value': os.environ.get({VAR!r}), 'torch': 'torch' in sys.modules}}))\n"
)


def worker_default(operator_value: str | None = None, pre: str = "") -> dict:
    env = {k: v for k, v in os.environ.items() if k.upper() != VAR}
    if operator_value is not None:
        env[VAR] = operator_value
    out = subprocess.run([sys.executable, "-c", CHILD.replace("{pre}", pre)], env=env, capture_output=True, text=True, timeout=120)
    return json.loads(out.stdout.strip().splitlines()[-1]) if out.returncode == 0 and out.stdout.strip() else {"error": out.stderr[-300:]}


bat_text = BAT.read_text(encoding="utf-8")
ps1_text = PS1.read_text(encoding="utf-8")
print("== Z-420: the FP8 autotune cache is pinned under Temp, not under the user's profile ==")

# -- A, B -------------------------------------------------------------------------------------------------
check(bat_sets_it(bat_text), f"A: backend/run-backend.bat sets {VAR} under %ZETHUS_TEMP%")
check(ps1_sets_it(ps1_text), f"B: tools/ops/start_backend.ps1 sets {VAR} under the tree's Temp")

# -- C ----------------------------------------------------------------------------------------------------
built = launcher_env(bat_text)
print(f"   the cache path of the worker environment the launcher builds: {built}")
check(on_s(built), "C: the launcher's environment puts the cache under <tree>/Temp (not C:, not .triton)", str(built))

# -- D ----------------------------------------------------------------------------------------------------
clean = worker_default()
print(f"   the worker's own floor in a clean environment: {clean.get('value')}")
check(on_s(clean.get("value")), "D: a worker started with nothing set gets a path under <tree>/Temp", str(clean))
kept = worker_default(operator_value=str(ROOT / "Temp" / "elsewhere" / "mine.json"))
check(kept.get("value") == str(ROOT / "Temp" / "elsewhere" / "mine.json"), "D: a value the operator or launcher already set is left alone", str(kept))
check(not clean.get("torch", True), "D: applying the defaults does not import torch", str(clean))

# -- E ----------------------------------------------------------------------------------------------------
check(re.search(rf'os\.environ\.get\(\s*"{VAR}"', KERNEL.read_text(encoding="utf-8")) is not None,
      "E: the kernel module reads its cache path from the environment variable")

# -- F ----------------------------------------------------------------------------------------------------
print(f"   (for the record, not a check: the user's file {USER_FILE} is {'absent' if not USER_FILE.is_file() else str(USER_FILE.stat().st_size) + ' B'}; "
      "nothing here opens it, and moving or deleting it is the operator's step)")

# -- H: one product file name (QA's 14:00 merge CI, Argon msg-266: the name the scan sees must not be the reference engine's) ----------------
PRODUCT_NAME = "fp8_w8a16_cache.json"


def names_agree(bat: str, ps1: str, floor: str | None, launcher_built: str | None) -> bool:
    """The .bat's pin, the .ps1's pin and the worker's floor all end in the product file name, and none carries a banned brand term."""
    ps1_name = re.search(rf'\$env:{VAR}\s*=\s*Join-Path[^\n]*"([^"\n]+\.json)"', ps1)
    bat_name = re.search(rf'^\s*set\s+"{VAR}=[^"]*\\([^\\"]+\.json)"', bat, re.MULTILINE | re.IGNORECASE)
    names = [ps1_name.group(1) if ps1_name else None, bat_name.group(1) if bat_name else None,
             Path(floor).name if floor else None, Path(launcher_built).name if launcher_built else None]
    return all(n == PRODUCT_NAME for n in names) and not any(term in str(n).lower() for n in names for term in ("zethus", "zethus"))


check(names_agree(bat_text, ps1_text, clean.get("value"), built),
      f"H: the .bat, the .ps1, the worker's floor and the launcher's built environment all say {PRODUCT_NAME} (no reference-engine name in it)")
src_bridge = (ROOT / "backend" / "app" / "engine" / "engine_bridge.py").read_text(encoding="utf-8")
line = next((ln for ln in src_bridge.splitlines() if f'setdefault("{VAR}"' in ln), "")
check("REFERENCE_ENGINE" in line and "zethus" not in src_bridge.replace(line, "").lower().split("def fp8_triton_cache_default")[1].split("def set_environment_defaults")[0],
      "H: the one line that names the kernel's variable carries the REFERENCE_ENGINE marker, and the default's own lines carry no banned term")

# -- G: mutants -------------------------------------------------------------------------------------------
print("-- mutants: each must turn its section red --")
mut_bat = re.sub(rf'^\s*set\s+"{VAR}=[^\n]*\n', "", bat_text, flags=re.MULTILINE)
red = not check(bat_sets_it(mut_bat), "", quiet=True) and not check(on_s(launcher_env(mut_bat)), "", quiet=True)
check(red, "G: MUTANT [variable dropped from run-backend.bat] turns A and C red")
mut_ps1 = re.sub(rf'^\s*\$env:{VAR}[^\n]*\n', "", ps1_text, flags=re.MULTILINE)
check(not check(ps1_sets_it(mut_ps1), "", quiet=True), "G: MUTANT [variable dropped from start_backend.ps1] turns B red")
mut_home = re.sub(rf'(set\s+"{VAR}=)[^"]*"', r'\1%USERPROFILE%\\.triton\\autotune\\fp8_w8a16_cache.json"', bat_text)
check(not check(on_s(launcher_env(mut_home)), "", quiet=True), "G: MUTANT [the launcher points at the user's profile] turns C red")
home_pre = f"eb.fp8_triton_cache_default = lambda: {str(USER_FILE)!r}"
check(not check(on_s(worker_default(pre=home_pre).get("value")), "", quiet=True), "G: MUTANT [the worker's floor points at the user's profile] turns D red")
check(not check(on_s(worker_default(pre="eb._env_done = True").get("value")), "", quiet=True), "G: MUTANT [the worker's floor is skipped] turns D red")

check(not check(names_agree(bat_text.replace(PRODUCT_NAME, "zethus_" + PRODUCT_NAME), ps1_text, clean.get("value"), built), "", quiet=True),
      "G: MUTANT [the .bat names the reference engine's file] turns H red")
check(not check(names_agree(bat_text, ps1_text.replace(PRODUCT_NAME, "other_cache.json"), clean.get("value"), built), "", quiet=True),
      "G: MUTANT [the .ps1 names another file] turns H red")
check(not check(names_agree(bat_text, ps1_text, (clean.get("value") or "").replace(PRODUCT_NAME, "zethus_" + PRODUCT_NAME), built), "", quiet=True),
      "G: MUTANT [the worker's floor names the reference engine's file] turns H red")
no_marker = line.replace("  # REFERENCE_ENGINE: the kernel's own variable name", "")
check(not check("REFERENCE_ENGINE" in no_marker, "", quiet=True), "G: MUTANT [the marker removed from the variable's line] turns H red")

print("ALL PASS" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)

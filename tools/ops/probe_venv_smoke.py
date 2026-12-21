"""A fresh virtual environment carries the gateway without the memory manager (handoff 2026-12-20, Section 2.4).

A venv is made under Temp with this interpreter's site-packages visible (nothing is downloaded), an import blocker is installed IN it
(a sitecustomize that refuses ``mmgp`` and ``engine.mmgp`` and records every attempt), and with that interpreter, from this tree:

  1  ``import mmgp`` and ``import engine.mmgp`` fail, and both attempts are recorded
  2  the gateway (``app.main``) imports and loads no torch; the worker, the bridge, the H3 pre-stage and the ipc package import, with
     no further attempt
  3  health and the catalogue answer through the real FastAPI application (its test client; no worker is started):
     /api/v1/system/health answers with a status, /api/v1/models lists the families with a route each, and still no torch is loaded.
     The catalogue is what the store holds (config.CKPTS_DIR). A bare checkout has no weights under its tree, so this step
     fails there and names the store it read; ZETHUS_CKPTS_DIR points a bare checkout at a populated store (no link is made).
  4  interpreter isolation holds for a venv that sees the system's packages: tools/ops/start_backend.ps1 -ResolveOnly names the
     venv's interpreter when ZETHUS_PYTHON points at it, with a hostile VIRTUAL_ENV / PYTHONPATH / CONDA_PREFIX inherited
  5  (--full) the runtime the handoff names, in the venv: a native job through the real gateway request and the real dispatch over
     the mock core (probe_native_only_generate), and the worker's standalone Prompt+ and Fast4x jobs with its teardown
     (probe_standalone_terminal_events). CI runs those two under the same kind of blocker in probe_mmgp_free (B2, B3); --full
     runs them here too, for the fresh-checkout smoke.

CPU only: no card, no checkpoint, no core. Exit 0 only when every step holds; the venv is removed at the end.

    python tools/ops/probe_venv_smoke.py [--full] [--keep]
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
POWERSHELL = shutil.which("powershell") or shutil.which("pwsh")
BLOCKED = ("mmgp", "engine.mmgp")
SITE = '''"""Installed by tools/ops/probe_venv_smoke.py: refuse the memory manager under both of its names, and record every attempt."""
import os
import sys

_LOG = os.environ.get("ZETHUS_IMPORT_BLOCK_LOG", "")
_ROOTS = %r


class _Refuse:
    def find_spec(self, fullname, path=None, target=None):
        if any(fullname == root or fullname.startswith(root + ".") for root in _ROOTS):
            if _LOG:
                with open(_LOG, "a", encoding="utf-8") as handle:
                    handle.write(fullname + "\\n")
            raise ImportError("blocked by the venv smoke: " + fullname)
        return None


sys.meta_path.insert(0, _Refuse())
''' % (BLOCKED,)
PASSED = FAILED = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global PASSED, FAILED
    PASSED, FAILED = PASSED + (1 if ok else 0), FAILED + (0 if ok else 1)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail and not ok else ""), flush=True)


def same_path(a: str, b: str) -> bool:
    return os.path.normcase(os.path.realpath(a)) == os.path.normcase(os.path.realpath(b))


def clean_env(**extra: str) -> dict[str, str]:
    """This process's environment without the names a launcher scrubs or a foreign shell leaves, plus anything the caller names."""
    env = {k: v for k, v in os.environ.items() if k.upper() not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "PYTHONSTARTUP")}
    env.update(PYTHONIOENCODING="utf-8", TEMP=str(ROOT / "Temp"), TMP=str(ROOT / "Temp"))
    env.update(extra)
    return env


def main() -> int:
    ap = argparse.ArgumentParser(description="a fresh venv carries the gateway without the memory manager")
    ap.add_argument("--full", action="store_true", help="also run the native-generation and standalone-job probes in the venv")
    ap.add_argument("--keep", action="store_true", help="leave the venv under Temp (its path is printed)")
    args = ap.parse_args()
    (ROOT / "Temp").mkdir(exist_ok=True)
    venv = Path(tempfile.mkdtemp(prefix="venv_smoke_", dir=str(ROOT / "Temp"))) / "venv"
    log = venv.parent / "attempts.log"
    try:
        started = time.time()
        made = subprocess.run([sys.executable, "-m", "venv", "--system-site-packages", str(venv)], capture_output=True, text=True, timeout=600)
        check("a fresh venv is created under Temp with the system's site-packages visible (nothing is downloaded)",
              made.returncode == 0, (made.stdout + made.stderr)[-300:])
        python = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        purelib = subprocess.run([str(python), "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
                                 capture_output=True, text=True, timeout=120).stdout.strip()
        site = Path(purelib) / "sitecustomize.py"
        site.write_text(SITE, encoding="utf-8")
        told = subprocess.run([str(python), "-c", "import sitecustomize; print(sitecustomize.__file__)"], capture_output=True, text=True,
                              timeout=120, env=clean_env())
        check("the blocker is the sitecustomize this venv loads (no other sitecustomize shadows it)",
              told.returncode == 0 and same_path(told.stdout.strip(), str(site)) if told.stdout.strip() else False,
              f"{(told.stdout + told.stderr).strip()[-200:]} against {site}")
        print(f"  venv {venv} ({time.time() - started:.1f} s)")

        def run(label: str, argv: list[str], cwd: Path) -> tuple[int, list[str], str]:
            """(exit code, the attempts the blocker recorded, the whole output) of one run in the venv."""
            if log.exists():
                log.unlink()
            env = clean_env(ZETHUS_IMPORT_BLOCK_LOG=str(log), ZETHUS_CORE_PIPE_BASE=f"zethus-venv-smoke-{os.getpid()}-{label}")
            env.pop("ZETHUS_PROBE_ALLOW_LIVE_SESSION", None)
            try:
                done = subprocess.run([str(python), *argv], cwd=str(cwd), env=env, capture_output=True, text=True, timeout=900,
                                      encoding="utf-8", errors="replace")
                code, out = done.returncode, done.stdout + done.stderr
            except subprocess.TimeoutExpired:
                code, out = 99, "timed out"
            attempts = sorted(set(log.read_text(encoding="utf-8").split())) if log.exists() else []
            return code, attempts, out

        # 1. both names refused, both attempts recorded (from backend/, where `engine` resolves as a namespace package: the
        #    refusal is the blocker's, not the directory's absence)
        code, attempts, out = run("names", ["-c", "import mmgp\n"], BACKEND)
        code2, attempts2, out2 = run("alias", ["-c", "import engine.mmgp\n"], BACKEND)
        check("1 `import mmgp` is refused by the blocker and the attempt is recorded",
              code != 0 and attempts == ["mmgp"] and "blocked by the venv smoke: mmgp" in out, f"exit {code}; attempts {attempts}; {out[-200:]}")
        check("1 `import engine.mmgp` is refused by the blocker and the attempt is recorded",
              code2 != 0 and attempts2 == ["engine.mmgp"] and "blocked by the venv smoke: engine.mmgp" in out2,
              f"exit {code2}; attempts {attempts2}; {out2[-200:]}")

        # 2. the gateway, then the rest of the job path
        code, attempts, out = run("gateway", ["-c", "import sys, app.main; print('TORCH', 'torch' in sys.modules)"], BACKEND)
        check("2 the gateway (app.main) imports in the venv, loads no torch and makes no attempt",
              code == 0 and not attempts and "TORCH False" in out, f"exit {code}; attempts {attempts}; {out[-300:]}")
        code, attempts, out = run("jobpath", ["-c", "import app.engine.worker, app.engine.engine_bridge, app.engine.h3_hybrid; "
                                              "import app.engine.ipc.routing, app.engine.ipc.native_client; print('imported')"], BACKEND)
        check("2 the worker, the bridge, the H3 pre-stage and the ipc package import with no attempt",
              code == 0 and not attempts and "imported" in out, f"exit {code}; attempts {attempts}; {out[-300:]}")

        # 3. health and the catalogue through the real application
        code, attempts, out = run("http", ["-c", (
            "import sys\n"
            "import app.main as gateway\n"
            "from app import config\n"
            "from fastapi.testclient import TestClient\n"
            "client = TestClient(gateway.app)\n"
            "health = client.get('/api/v1/system/health')\n"
            "models = client.get('/api/v1/models')\n"
            "body = models.json()\n"
            "listed = body.get('models') if isinstance(body, dict) else body\n"
            "print('HEALTH', health.status_code, (health.json() or {}).get('status'))\n"
            "print('STORE', config.CKPTS_DIR)\n"
            "print('MODELS', models.status_code, len(listed or []), sum(1 for m in listed or [] if m.get('route')))\n"
            "print('TORCH', 'torch' in sys.modules)\n")], BACKEND)
        health = re.search(r"HEALTH (\d+) (\S+)", out)
        models = re.search(r"MODELS (\d+) (\d+) (\d+)", out)
        store = re.search(r"STORE (.+)", out)
        where = f"from {store.group(1) if store else 'an unnamed store'}"
        listed = f"{models.group(2)} models, {models.group(3)} routed" if models else "no catalogue line"
        print(f"  catalogue: {listed} {where}")
        check("3 health answers through the real application (a status word, no worker started)",
              code == 0 and not attempts and health is not None and health.group(1) == "200" and health.group(2) != "None",
              f"exit {code}; attempts {attempts}; {out[-300:]}")
        check("3 the catalogue answers through the real application: the families, each with a route",
              code == 0 and models is not None and models.group(1) == "200" and int(models.group(2)) >= 10 and int(models.group(3)) >= 1,
              f"exit {code}; the catalogue lists {listed} {where} (config.CKPTS_DIR; ZETHUS_CKPTS_DIR names a populated store)")
        check("3 neither request loaded torch", code == 0 and "TORCH False" in out, out[-200:])

        # 4. interpreter isolation, with the real launcher
        if POWERSHELL is None:
            check("4 start_backend.ps1 -ResolveOnly names the venv's interpreter under a hostile inherited environment",
                  False, "no PowerShell on this host: the launcher's resolution was not exercised")
        else:
            hostile = {"ZETHUS_PYTHON": str(python), "VIRTUAL_ENV": r"C:\no_such_venv", "PYTHONPATH": str(ROOT / "Temp"),
                       "CONDA_PREFIX": r"C:\no_such_conda"}
            try:
                done = subprocess.run([POWERSHELL, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                                       str(ROOT / "tools" / "ops" / "start_backend.ps1"), "-ResolveOnly"],
                                      capture_output=True, text=True, timeout=180, env=clean_env(**hostile))
                text = (done.stdout or "") + (done.stderr or "")
                picked = next((line.strip()[len("[resolve]"):].strip() for line in text.splitlines()
                               if line.strip().startswith("[resolve]")), "")
            except subprocess.TimeoutExpired:
                done, picked = None, ""
            check("4 start_backend.ps1 -ResolveOnly names the venv's interpreter under a hostile inherited environment",
                  done is not None and done.returncode == 0 and bool(picked) and same_path(picked, str(python)),
                  f"exit {None if done is None else done.returncode}; picked {picked or 'nothing'} against {python}")

        # 5. --full: the runtime in the venv
        if args.full:
            for label, probe, want in (("a native job through the real gateway request and the real dispatch over the mock core",
                                        "tools/ops/probe_native_only_generate.py", None),
                                       ("the worker's standalone Prompt+ and Fast4x jobs and its teardown",
                                        "tools/ops/probe_standalone_terminal_events.py", None)):
                code, attempts, out = run("full_" + Path(probe).stem, [probe, "--no-receipt"], ROOT)
                skip = re.search(r"^\s*\[?\s*(SKIP\b|NOT RUN\b)", out, re.I | re.M) is not None
                check(f"5 in the venv: {label}", code == 0 and not attempts and not skip,
                      f"exit {code}; attempts {attempts}; {'a SKIP in the output; ' if skip else ''}{out[-300:]}")
        print(f"\n{'ALL PASS' if FAILED == 0 else str(FAILED) + ' FAILED'}: {PASSED} passed ({time.time() - started:.1f} s)")
        return 1 if FAILED else 0
    finally:
        if args.keep:
            print(f"  venv kept at {venv}")
        else:
            shutil.rmtree(venv.parent, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python
"""probe_stop_core - the stop paths stop only the PID their caller recorded (Argon msg-122 R1, Z-294).

Why: the 13:11 judged session's core died with exit code -1 (a Stop-Process/Process.Kill signature)
and no `[core] stopped` line, while name-based core stops existed in the fleet's scripts:
`stop_native_core.ps1` swept `Get-Process zethus-core` into `Stop-Process -Force`, and
`h3_session.ps1`'s finally force-stopped every core under the root. R1 forbids the shape: stop the
PID you started, under the lease you hold; a stale core is the next holder's, by PID, after posting
the PID. These cases prove the repaired scripts obey it, on stand-in processes, CPU-only:

  1. refuse: no -Pid and no registry -> the stop script stops NOTHING and says R1;
  2. registry: a PID recorded by the start names exactly one stop - that one dies, the SECOND
     CORE SURVIVES, and the registry is consumed;
  3. -CorePid: an explicitly named PID dies, by that name alone;
  4. end to end (when the host core binary exists): start_native_core.ps1 -Backend mock writes the
     registry, stop_native_core.ps1 stops that core through its own SHUTDOWN door, and a foreign
     stand-in core beside it survives untouched.

The stand-ins are copies of the system PING.EXE renamed zethus-core.exe under Temp, so the scripts'
name-based discovery (a reading) can see them exactly as it would a core; the probe owns every
process it spawns and kills its survivors by their recorded PIDs. Guards: it refuses to run while a
GPU lease is held or any real zethus-core process is running, and it never sends a signal to a
process it did not start.

    python tools/ops/probe_stop_core.py
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SHARED = Path(r"S:\Zethus")
TEMP = ROOT / "Temp"
REGISTRY_DIR = TEMP / "native_core"
SCRATCH = TEMP / "qa_probe_stop_core"
STOP = ROOT / "tools" / "ops" / "stop_native_core.ps1"
START = ROOT / "tools" / "ops" / "start_native_core.ps1"
CORE_CANDIDATES = [
    TEMP / "build" / "windows-msvc-release" / "bin" / "zethus-core.exe",
    SHARED / "Temp" / "build" / "windows-msvc-release" / "bin" / "zethus-core.exe",
]

RESULTS: list[tuple[str, bool, str]] = []


def check(label: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((label, ok, detail))
    print(f"{'PASS' if ok else 'FAIL'}  {label}" + (f"  [{detail}]" if detail else ""))


def ps_json(script: str) -> list[dict]:
    done = subprocess.run(["powershell", "-NoProfile", "-Command", script],
                          capture_output=True, text=True, timeout=60)
    try:
        out = json.loads(done.stdout or "null")
    except ValueError:
        return []
    if isinstance(out, dict):
        return [out]
    return out or []


def real_cores() -> list[dict]:
    return ps_json("Get-Process zethus-core -ErrorAction SilentlyContinue | "
                   "Select-Object Id, Path | ConvertTo-Json -Compress")


def tail(done: subprocess.CompletedProcess) -> str:
    text = (done.stdout + done.stderr).strip().splitlines()
    return text[-1][:140] if text else ""


def run_stop(pipe_base: str, *extra: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["powershell", "-NoProfile", "-File", str(STOP), "-PipeBase", pipe_base, *extra],
        capture_output=True, text=True, timeout=180)


def wait_dead(proc: subprocess.Popen, seconds: float = 20.0) -> bool:
    deadline = time.time() + seconds
    while time.time() < deadline:
        if proc.poll() is not None:
            return True
        time.sleep(0.2)
    return proc.poll() is not None


def main() -> int:
    pb = f"zethus-probe-{os.getpid()}"
    pb2 = f"zethus-probe-{os.getpid()}-e2e"
    children: list[subprocess.Popen] = []
    e2e: dict = {}  # the script-started core, reaped in finally if its case never runs
    registry_files = [REGISTRY_DIR / f"{pb}.pid.json", REGISTRY_DIR / f"{pb2}.pid.json"]

    # ---- guards: a live machine is not a fixture -------------------------------------------------
    for lock_root in {ROOT, SHARED}:
        if (lock_root / "Temp" / "gpu.lock").exists():
            print(f"REFUSED: a GPU lease is held ({lock_root / 'Temp' / 'gpu.lock'}); the probe runs on a quiet machine only")
            return 2
    running = real_cores()
    if running:
        print(f"REFUSED: a real zethus-core is running ({running}); the probe's stand-ins must be the only cores")
        return 2

    try:
        SCRATCH.mkdir(parents=True, exist_ok=True)
        REGISTRY_DIR.mkdir(parents=True, exist_ok=True)
        for reg in registry_files:
            reg.unlink(missing_ok=True)

        # ---- the two stand-ins: same name a sweep would find, owned by this probe ------------------
        fake = SCRATCH / "zethus-core.exe"
        shutil.copy2(Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "PING.EXE", fake)
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        a = subprocess.Popen([str(fake), "-t", "127.0.0.1"], stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, creationflags=flags)
        b = subprocess.Popen([str(fake), "-t", "127.0.0.1"], stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, creationflags=flags)
        children += [a, b]
        check("setup: two stand-in cores run under the core's own name",
              a.poll() is None and b.poll() is None, f"pids {a.pid}, {b.pid}")

        # ---- 1. refuse: no -Pid, no registry -> nothing dies -------------------------------------
        refused = run_stop(pb)
        check("refuse: with no -CorePid and no registry the stop names R1 and stops nothing",
              refused.returncode != 0 and "R1" in (refused.stdout + refused.stderr)
              and a.poll() is None and b.poll() is None,
              f"exit {refused.returncode}; {tail(refused)}")

        # ---- 2. registry: the recorded PID dies; the second core survives -------------------------
        registry_files[0].write_text(json.dumps(
            {"pid": a.pid, "exe": str(fake), "pipe_base": pb, "backend": "mock",
             "started_utc": "probe"}), encoding="utf-8")
        stopped = run_stop(pb, "-Force", "-TimeoutSeconds", "5")
        check("registry: the recorded pid is stopped",
              wait_dead(a), f"exit {stopped.returncode}; {tail(stopped)}")
        check("registry: the SECOND CORE SURVIVES a registry stop",
              b.poll() is None)
        check("registry: the stop consumed the registry it read",
              not registry_files[0].exists())

        # ---- 3. -Pid: the named PID dies -----------------------------------------------------------
        named = run_stop(pb, "-CorePid", str(b.pid), "-Force", "-TimeoutSeconds", "5")
        check("-CorePid: the explicitly named pid is stopped", wait_dead(b),
              f"exit {named.returncode}; {tail(named)}")

        # ---- 4. end to end: the real start records, the real stop stops only its own --------------
        core_exe = next((c for c in CORE_CANDIDATES if c.exists()), None)
        if core_exe is None:
            print("SKIP  end-to-end: no host core binary in this tree or the main checkout")
        else:
            started = subprocess.run(
                ["powershell", "-NoProfile", "-File", str(START), "-Backend", "mock",
                 "-PipeBase", pb2, "-CoreExe", str(core_exe), "-PluginDir", str(core_exe.parent),
                 "-AllowStaleCore", "-WaitSeconds", "30"],
                capture_output=True, text=True, timeout=300)
            reg = registry_files[1]
            record = json.loads(reg.read_text(encoding="utf-8-sig")) if reg.exists() else {}
            real_pid = int(record.get("pid", 0))
            e2e["pid"], e2e["pipe_base"] = real_pid, pb2
            alive = real_pid > 0 and any(c.get("Id") == real_pid for c in real_cores())
            check("end to end: start_native_core.ps1 records the pid it started",
                  started.returncode == 0 and alive,
                  f"exit {started.returncode}, recorded {real_pid}; {tail(started)}")
            foreign = subprocess.Popen([str(fake), "-t", "127.0.0.1"], stdout=subprocess.DEVNULL,
                                       stderr=subprocess.DEVNULL, creationflags=flags)
            children.append(foreign)
            stopped = run_stop(pb2, "-TimeoutSeconds", "15")
            gone = not any(c.get("Id") == real_pid for c in real_cores()) if real_pid else False
            check("end to end: stop_native_core.ps1 stops the recorded core (SHUTDOWN door or pid)",
                  stopped.returncode == 0 and gone, f"exit {stopped.returncode}; {tail(stopped)}")
            check("end to end: the foreign core beside it SURVIVES",
                  foreign.poll() is None)
            if foreign.poll() is None:
                foreign.terminate()
    finally:
        if e2e.get("pid"):
            run_stop(e2e["pipe_base"], "-CorePid", str(e2e["pid"]), "-Force", "-TimeoutSeconds", "5")
        for child in children:
            if child.poll() is None:
                child.terminate()
        for child in children:
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
        for reg in registry_files:
            reg.unlink(missing_ok=True)
        shutil.rmtree(SCRATCH, ignore_errors=True)

    failed = [r for r in RESULTS if not r[1]]
    print(f"\n[{len(RESULTS) - len(failed)} PASS / {len(failed)} FAIL]")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python
"""CPU-only probe for Z-658: a gate waits for a live native core, by process identity.

Before Z-658 `land.py` yielded only to a lease or a queued job in the shared `Temp/`. A card leg's stack keeps its lease in its own run
tree, so a gate could start beside a live `zethus-core.exe` and read red on probes that are green on an idle host (the 08:40 Z-648 gate,
the 08:28 `probe_hybrid_prestage` refusal, the 08:40 `AttributeError ... 'hub'`). `gpu_yield.busy_reason(..., hold_for_core=True)` now
names a live core as a reason, and `land.py` turns it on.

The probe starts a REAL process whose image is named `zethus-core-probe.exe` (a copy of the interpreter, in the probe's scratch), so
"a live core" is a measurement of the process table, not a stub. It asks:

  A  identity   live_cores() lists that pid; the command's own tree is exempt; a killed core is gone; a process of another name
                (the interpreter itself) is never listed
  B  the reason hold_for_core=False (the default) never names a core; True names it with its pid; a lease still comes first; an
                all-own predicate yields nothing
  C  the hold   run_held(hold_for_core=True) executes nothing while the core lives (no heartbeat in the window), resumes the moment it
                dies, and records the reason on the result; without the flag the same command is not held
  D  the wiring land.py passes the flag (source reads `"hold_for_core": True` and forwards it); ci_check.py does not opt in
  M  mutants    each of five broken copies of gpu_yield.py fails at least one case above

    python tools/ops/probe_land_core_yield.py [--keep]
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
YIELD_PY = ROOT / "tools" / "ops" / "gpu_yield.py"
LAND_PY = ROOT / "tools" / "ops" / "land.py"
CI_PY = ROOT / "tools" / "ops" / "ci_check.py"
SCRATCH = ROOT / "Temp" / "qa_scratch" / "core_yield_probe"

RESULTS: list[tuple[str, bool, str]] = []
QUIET = False                                          # mutant runs fail on purpose: their lines are not printed


def check(name: str, ok: bool, detail: str = "") -> bool:
    RESULTS.append((name, bool(ok), detail))
    if not QUIET:
        print(("  PASS  " if ok else "  FAIL  ") + name + (f"   [{detail}]" if detail and not ok else ""))
    return bool(ok)


def load(path: Path, tag: str):
    spec = importlib.util.spec_from_file_location(f"gpu_yield_{tag}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def make_core_exe(dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    exe = dest_dir / "zethus-core-probe.exe"
    shutil.copy2(Path(sys.base_prefix) / "python.exe", exe)
    return exe


def start_core(exe: Path) -> subprocess.Popen:
    proc = subprocess.Popen([str(exe), "-c", "import time; time.sleep(120)"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.time() + 15
    import psutil
    while time.time() < deadline:                       # the process table must show it under its image name
        try:
            if psutil.Process(proc.pid).name().lower().startswith("zethus-core"):
                return proc
        except psutil.Error:
            pass
        time.sleep(0.05)
    return proc


def stop(proc: subprocess.Popen | None) -> None:
    if proc is not None and proc.poll() is None:
        proc.kill()
        proc.wait(timeout=15)


HEARTBEAT = "import sys, time\nfor _ in range(int(sys.argv[2])):\n    open(sys.argv[1], 'a').write(f'{time.time():.3f}\\n')\n    time.sleep(0.05)\n"


def beats(path: Path) -> list[float]:
    try:
        return [float(x) for x in path.read_text().split()]
    except OSError:
        return []


def cases(gy, core_exe: Path, work: Path, label: str, foreign_ok: bool = True) -> None:
    """Every behaviour the slice claims, against module `gy`. Run on the real module and on each mutant."""
    pre = f"{label} " if label else ""
    temp = work / f"temp_{label or 'real'}"
    temp.mkdir(parents=True, exist_ok=True)
    core = start_core(core_exe)
    try:
        pid = core.pid
        # --- A: identity
        check(f"{pre}A1 live_cores lists the running core by pid", pid in gy.live_cores())
        check(f"{pre}A2 the command's own tree is exempt", pid not in gy.live_cores(lambda p: p == pid))
        check(f"{pre}A3 a process of another name (this interpreter) is never listed", os.getpid() not in gy.live_cores())
        # --- B: the reason
        off = gy.busy_reason(temp, lambda p: p != pid)
        check(f"{pre}B1 the default (hold_for_core off) never names a core", off is None, str(off))
        on = gy.busy_reason(temp, lambda p: p != pid, hold_for_core=True)
        check(f"{pre}B2 hold_for_core names the core with its pid", bool(on) and "zethus-core" in on and str(pid) in on, str(on))
        none = gy.busy_reason(temp, lambda p: True, hold_for_core=True)
        check(f"{pre}B3 an all-own predicate yields no reason", none is None, str(none))
        (temp / "gpu.lock").write_text('{"agent": "probe", "task": "a lease", "pid": %d, "start": "2999-01-01T00:00:00+00:00", "ttl_minutes": 15}' % os.getpid())
        lease = gy.busy_reason(temp, lambda p: p != os.getpid() and p != pid, hold_for_core=True)
        check(f"{pre}B4 a live lease is still named first", bool(lease) and "lease held" in lease, str(lease))
        (temp / "gpu.lock").unlink()
        # --- C: the hold, a real command
        if foreign_ok:
            hb = work / f"hb_{label or 'real'}.txt"
            hb.write_text("")
            marker = time.time()
            done: dict = {}
            import threading
            def run():
                done["r"] = gy.run_held([sys.executable, "-c", HEARTBEAT, str(hb), "30"], temp=temp, poll=0.1, hold_for_core=True,
                                        timeout_s=60)
            th = threading.Thread(target=run)
            th.start()
            time.sleep(1.6)                                       # the core is alive the whole window: nothing may beat
            during = [b for b in beats(hb) if b > marker + 0.8]
            check(f"{pre}C1 no heartbeat from the held command while the core lives", len(during) == 0, f"{len(during)} beats")
            stop(core)                                            # the core dies: the command is released
            th.join(timeout=60)
            r = done.get("r") or {}
            check(f"{pre}C2 the command finishes once the core is gone (exit 0, 30 beats)", r.get("exit") == 0 and len(beats(hb)) == 30,
                  f"exit {r.get('exit')}, {len(beats(hb))} beats")
            check(f"{pre}C3 the result names the core as the reason", any("zethus-core" in x for x in (r.get("reasons") or [])), str(r.get("reasons")))
            core = start_core(core_exe)
            hb2 = work / f"hb2_{label or 'real'}.txt"
            hb2.write_text("")
            r2 = gy.run_held([sys.executable, "-c", HEARTBEAT, str(hb2), "5"], temp=temp, poll=0.1, timeout_s=60)
            check(f"{pre}C4 without the flag the same command is not held beside the core", r2.get("exit") == 0 and r2.get("pauses") == 0,
                  f"exit {r2.get('exit')} pauses {r2.get('pauses')}")
        stop(core)
        check(f"{pre}A4 a killed core is gone from live_cores", pid not in gy.live_cores())
    finally:
        stop(core)


def static_wiring() -> None:
    land = LAND_PY.read_text(encoding="utf-8")
    ci = CI_PY.read_text(encoding="utf-8")
    check("D1 land.py turns the core hold on in its gate", bool(re.search(r'"hold_for_core":\s*True', land)))
    check("D2 land.py forwards it to run_held", "hold_for_core=gate.get(" in land)
    check("D3 ci_check.py does not opt in (its own cores are its children)", "hold_for_core" not in ci)


MUTANTS = {
    "M1 the core clause is never taken": ("if reason is None and hold_for_core:", "if False:"),
    "M2 the own-tree exemption is dropped": ("and not is_own(proc.pid)", ""),
    "M3 the image-name prefix matches nothing": ('CORE_PROCESS_PREFIX = "zethus-core"', 'CORE_PROCESS_PREFIX = "zethus-nothing"'),
    "M4 the flag is on even when asked off": ("if reason is None and hold_for_core:", "if reason is None:"),
    "M5 run_held drops the flag": ("log=log, hold_for_core=hold_for_core)", "log=log)"),
}


def main() -> int:
    global QUIET
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args()
    if sys.platform != "win32":
        print("[SKIP] the probe names a Windows image (zethus-core.exe); nothing to read here")
        return 0
    SCRATCH.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="run_", dir=SCRATCH))
    core_exe = make_core_exe(work / "bin")
    gy = load(YIELD_PY, "real")
    foreign = gy.live_cores()
    print(f"== Z-658 probe: a gate waits for a live native core (foreign cores on the host before the probe: {len(foreign)}) ==")
    if foreign:
        print("[NOT RUN] a native core is alive on this host; the hold cases would wait on it. Stop it (or wait for the leg) and rerun.")
        return 2
    cases(gy, core_exe, work, "")
    static_wiring()
    print("== mutants (each broken copy of gpu_yield.py must fail at least one case) ==")
    text = YIELD_PY.read_text(encoding="utf-8")
    killed = 0
    for name, (old, new) in MUTANTS.items():
        t = text.replace("\r\n", "\n")
        if t.count(old) != 1:
            check(f"{name}: the mutation applies exactly once", False, f"count {t.count(old)}")
            continue
        mpath = work / f"mutant_{name[:2]}.py"
        mpath.write_text(t.replace(old, new), encoding="utf-8")
        before = len(RESULTS)
        QUIET = True
        mod = load(mpath, name[:2])
        try:
            cases(mod, core_exe, work, name[:2])
        except Exception as exc:                                  # a mutant that breaks the call outright is a kill as well
            check(f"{name} raised {type(exc).__name__}", False, str(exc)[:80])
        QUIET = False
        failed = [n for n, ok, _ in RESULTS[before:] if not ok]
        # the failing lines of a mutant are the point: strip them from the verdict and count the kill
        del RESULTS[before:]
        check(f"{name}: killed by {", ".join(n.split()[1] if len(n.split())>1 else n for n in failed)}", bool(failed))
        killed += 1 if failed else 0
    bad = [n for n, ok, d in RESULTS if not ok]
    if not args.keep:
        shutil.rmtree(work, ignore_errors=True)
    print(f"\n{'ALL PASS' if not bad else 'FAILED'}  {len(RESULTS) - len(bad)}/{len(RESULTS)} checks, {killed}/{len(MUTANTS)} mutants killed")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())

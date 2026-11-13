"""Z-406: Verify ci_check.py stage 8 deadline excludes gpu_yield suspension time.

Tests:
1. yield_paused_seconds() reports 0.0 when unconfigured, reads from ZETHUS_GPU_YIELD_FILE,
   and reflects simulated pause when ZETHUS_GPU_YIELD_SIMULATED_PAUSE_S is set.
2. run_command_excluding_yield() excludes paused time from running seconds:
   - command completes under simulated 600s suspension with small timeout budget
   - mutant (unextended timeout) raises TimeoutExpired when active running time exceeds budget
3. probe_runner_live_drive.py passes with 0s suspension (unsuspended run reads as before).
4. probe_runner_live_drive.py passes with simulated 600s suspension (Z-406 fix).

Usage:
  python tools/ops/probe_stage8_yield_timeout.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def check(name: str, condition: bool, detail: str = "") -> None:
    tag = "PASS" if condition else "FAIL"
    print(f"  [{tag}] {name}" + (f" -- {detail}" if detail and not condition else ""))
    if not condition:
        raise AssertionError(f"Check failed: {name} ({detail})")


def test_paused_reporting(scratch: Path) -> None:
    print("Test 1: yield_paused_seconds reporting & stand-in")
    from tools.ops.gpu_yield import yield_paused_seconds

    # 1. Clean environment
    old_sim = os.environ.pop("ZETHUS_GPU_YIELD_SIMULATED_PAUSE_S", None)
    old_file = os.environ.pop("ZETHUS_GPU_YIELD_FILE", None)
    try:
        p_clean = yield_paused_seconds()
        check("clean env reports 0.0s", p_clean == 0.0, f"got {p_clean}")

        # 2. Simulated pause env var
        os.environ["ZETHUS_GPU_YIELD_SIMULATED_PAUSE_S"] = "600.0"
        p_sim = yield_paused_seconds()
        check("simulated pause reports 600.0s", p_sim == 600.0, f"got {p_sim}")

        # 3. Yield file stand-in
        stand_in = scratch / "gpu_yield_standin.json"
        stand_in.write_text(json.dumps({"paused_s": 150.5, "pauses": 2}), encoding="utf-8")
        os.environ["ZETHUS_GPU_YIELD_FILE"] = str(stand_in)
        os.environ["ZETHUS_GPU_YIELD_SIMULATED_PAUSE_S"] = "50.0"
        p_both = yield_paused_seconds()
        check("file + sim pause adds up", p_both == 200.5, f"got {p_both}")
    finally:
        if old_sim is not None:
            os.environ["ZETHUS_GPU_YIELD_SIMULATED_PAUSE_S"] = old_sim
        else:
            os.environ.pop("ZETHUS_GPU_YIELD_SIMULATED_PAUSE_S", None)
        if old_file is not None:
            os.environ["ZETHUS_GPU_YIELD_FILE"] = old_file
        else:
            os.environ.pop("ZETHUS_GPU_YIELD_FILE", None)


def _run_command_with_paused_zero_mutant(cmd: list[str], cwd: Path | str, timeout_s: float, **popen_kw) -> subprocess.CompletedProcess:
    """The one-line mutant of gpu_yield.run_command_excluding_yield where paused = 0.0."""
    from tools.ops.gpu_yield import yield_paused_seconds
    t0 = time.monotonic()
    p0 = yield_paused_seconds()
    if popen_kw.get("capture_output"):
        popen_kw.pop("capture_output")
        popen_kw["stdout"] = subprocess.PIPE
        popen_kw["stderr"] = subprocess.PIPE
    if "text" not in popen_kw and "universal_newlines" not in popen_kw:
        popen_kw["text"] = True

    proc = subprocess.Popen(cmd, cwd=str(cwd), **popen_kw)
    while True:
        try:
            stdout, stderr = proc.communicate(timeout=0.25)
            return subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)
        except subprocess.TimeoutExpired:
            paused = 0.0  # MUTANT: deleted pause growth subtraction
            running_s = (time.monotonic() - t0) - paused
            if running_s > timeout_s:
                try:
                    proc.kill()
                except Exception:
                    pass
                stdout, stderr = proc.communicate()
                raise subprocess.TimeoutExpired(cmd, timeout_s, output=stdout, stderr=stderr)


def test_command_excluding_yield(scratch: Path) -> None:
    print("Test 2: run_command_excluding_yield timeout logic")
    from tools.ops.gpu_yield import run_command_excluding_yield

    # Clean env
    old_sim = os.environ.pop("ZETHUS_GPU_YIELD_SIMULATED_PAUSE_S", None)
    old_file = os.environ.pop("ZETHUS_GPU_YIELD_FILE", None)
    try:
        # A: Quick command succeeds within timeout
        cmd_quick = [sys.executable, "-c", "import sys; sys.exit(0)"]
        res = run_command_excluding_yield(cmd_quick, cwd=ROOT, timeout_s=5.0)
        check("quick command exits 0", res.returncode == 0)

        # B: Command with pause growing during execution does NOT time out (Z-573)
        # We start with 0s paused; the command takes ~0.7s under a 0.4s budget, but during
        # execution the yield file is updated with paused_s=10.0, so running_s <= 0.4s.
        yield_file = scratch / "gpu_yield_growth.json"
        yield_file.write_text(json.dumps({"paused_s": 0.0}), encoding="utf-8")
        os.environ["ZETHUS_GPU_YIELD_FILE"] = str(yield_file)
        os.environ.pop("ZETHUS_GPU_YIELD_SIMULATED_PAUSE_S", None)

        child_code = (
            "import time, json, os\n"
            "time.sleep(0.1)\n"
            "p = os.environ['ZETHUS_GPU_YIELD_FILE']\n"
            "with open(p, 'w', encoding='utf-8') as f:\n"
            "    json.dump({'paused_s': 10.0}, f)\n"
            "time.sleep(0.6)\n"
        )
        cmd_sleep = [sys.executable, "-c", child_code]
        res_sleep = run_command_excluding_yield(cmd_sleep, cwd=ROOT, timeout_s=0.4)
        check("command with growing pause exits 0", res_sleep.returncode == 0)

        # C: Mutant verification: true timeout is still enforced when running seconds exceed budget
        os.environ["ZETHUS_GPU_YIELD_SIMULATED_PAUSE_S"] = "0.0"
        os.environ.pop("ZETHUS_GPU_YIELD_FILE", None)
        cmd_timeout = [sys.executable, "-c", "import time; time.sleep(2.0)"]
        timed_out = False
        try:
            run_command_excluding_yield(cmd_timeout, cwd=ROOT, timeout_s=0.3)
        except subprocess.TimeoutExpired:
            timed_out = True
        check("MUTANT true running timeout is caught", timed_out)

        # D: Mutant verification: the one-line mutant `paused = 0.0` times out when pause growth is ignored (Z-573)
        yield_file.write_text(json.dumps({"paused_s": 0.0}), encoding="utf-8")
        os.environ["ZETHUS_GPU_YIELD_FILE"] = str(yield_file)
        timed_out_mutant = False
        try:
            _run_command_with_paused_zero_mutant(cmd_sleep, cwd=ROOT, timeout_s=0.4)
        except subprocess.TimeoutExpired:
            timed_out_mutant = True
        check("MUTANT paused = 0.0 times out when wall time exceeds budget", timed_out_mutant)
    finally:
        if old_sim is not None:
            os.environ["ZETHUS_GPU_YIELD_SIMULATED_PAUSE_S"] = old_sim
        else:
            os.environ.pop("ZETHUS_GPU_YIELD_SIMULATED_PAUSE_S", None)
        if old_file is not None:
            os.environ["ZETHUS_GPU_YIELD_FILE"] = old_file
        else:
            os.environ.pop("ZETHUS_GPU_YIELD_FILE", None)


def test_probe_runner_live_drive_runs() -> None:
    print("Test 3: probe_runner_live_drive under 0s and 600s simulation")
    probe = ROOT / "tools" / "ops" / "probe_runner_live_drive.py"
    check("probe file exists", probe.is_file())

    # 1. Unsuspended run: reads as before
    env_clean = dict(os.environ)
    env_clean.pop("ZETHUS_GPU_YIELD_SIMULATED_PAUSE_S", None)
    env_clean.pop("ZETHUS_GPU_YIELD_FILE", None)
    t0 = time.monotonic()
    res1 = subprocess.run([sys.executable, str(probe)], cwd=str(ROOT),
                          capture_output=True, text=True, timeout=120, env=env_clean)
    check("unsuspended probe passes (exit 0)", res1.returncode == 0,
          f"exit {res1.returncode}\n{res1.stdout}\n{res1.stderr}")
    print(f"    unsuspended run took {time.monotonic() - t0:.2f} s")

    # 2. Simulated 600s suspension run
    env_sim = dict(os.environ)
    env_sim["ZETHUS_GPU_YIELD_SIMULATED_PAUSE_S"] = "600.0"
    t1 = time.monotonic()
    res2 = subprocess.run([sys.executable, str(probe)], cwd=str(ROOT),
                          capture_output=True, text=True, timeout=120, env=env_sim)
    check("probe with simulated 600s pause passes (exit 0)", res2.returncode == 0,
          f"exit {res2.returncode}\n{res2.stdout}\n{res2.stderr}")
    print(f"    simulated 600s run took {time.monotonic() - t1:.2f} s")


def main() -> int:
    print("=== probe_stage8_yield_timeout (Z-406) ===")
    scratch = ROOT / "Temp" / "probe_z406_scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    try:
        test_paused_reporting(scratch)
        test_command_excluding_yield(scratch)
        test_probe_runner_live_drive_runs()
        print("ALL PASS")
        return 0
    finally:
        import shutil
        shutil.rmtree(scratch, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())

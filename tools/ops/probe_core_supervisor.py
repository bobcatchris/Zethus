"""CPU-only probe (Z-117): the native core's supervisor scripts.

Checks the start guard (scratch pinning, plugin freshness, the host's own load verdict), the ABI the
guard refuses below (>= 1.2, read through the plugin's own C ABI), the HIP preflight's required
refusals, and a live start -> ping -> graceful stop cycle on a PRIVATE pipe base so the fleet's
default base and any running core are never touched. No GPU, no lease.

The build is optional: with no zethus-core.exe under Temp/build the live checks SKIP green, exactly
as probe_native_plugin does, so a machine without a toolchain keeps the sweep honest.

The machine's own build state decides nothing here (Z-237). The default core goes stale with every native
commit that touches a compiled input, and the launcher refuses a stale core (Z-218), so every case that
must reach a different refusal or a real start passes -AllowStaleCore, and the freshness refusal and its
bypass are tested on their own, against fake cores (a script that prints the version line, as
probe_core_freshness.py does): one claiming the repository's oldest commit, one claiming HEAD.

    python tools/ops/probe_core_supervisor.py
"""
from __future__ import annotations

import ctypes
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from ctypes import POINTER, byref, c_int32, c_uint32, c_void_p
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BACKEND = ROOT / "backend"
sys.path.insert(0, str(BACKEND))

BUILD_BIN = ROOT / "Temp" / "build" / "windows-msvc-release" / "bin"
CORE = BUILD_BIN / "zethus-core.exe"
START_PS1 = HERE / "start_native_core.ps1"
STOP_PS1 = HERE / "stop_native_core.ps1"
BASE = f"zethus-sup-{os.getpid()}"

OK, VERSION = 0, 5
PASS, FAIL = [], []


def check(name: str, ok: bool, detail: str = "") -> None:
    (PASS if ok else FAIL).append(name)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))


class ApiPrefix(ctypes.Structure):
    """Only the head of the API table: enough to read the ABI it declares."""
    _fields_ = [("struct_size", c_uint32), ("abi_major", c_uint32), ("abi_minor", c_uint32),
                ("reserved", c_uint32)]


def plugin_abi(dll: Path) -> tuple[int, int] | None:
    lib = ctypes.WinDLL(str(dll))
    get_api = lib.zethus_backend_get_api
    get_api.argtypes = [c_uint32, c_uint32, POINTER(c_void_p), c_void_p]
    get_api.restype = c_int32
    table = c_void_p()
    rc = get_api(1, 0, byref(table), None)
    if rc != OK or not table.value:
        return None
    head = ctypes.cast(table, POINTER(ApiPrefix)).contents
    return head.abi_major, head.abi_minor


def run_ps1(script: Path, *args: str, timeout: float = 60.0):
    return subprocess.run(["powershell", "-NoProfile", "-File", str(script), *args],
                          capture_output=True, text=True, timeout=timeout, cwd=str(ROOT))


def git_out(*args: str) -> str:
    done = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)
    return done.stdout.strip() if done.returncode == 0 else ""


def fake_core(directory: Path, name: str, built_from: str) -> Path:
    """A fake zethus-core: `<exe> version` prints the real version line, which is all the freshness check reads
    (the technique probe_core_freshness.py uses). Windows runs a .cmd where the launcher expects an .exe."""
    exe = directory / f"{name}.cmd"
    exe.write_bytes(f"@echo off\r\necho zethus-core 0.1.0 (git {built_from[:12]}, native sources clean)\r\n".encode("ascii"))
    return exe


def freshness_exit(core: Path) -> int:
    return subprocess.run([sys.executable, str(HERE / "core_freshness.py"), str(core)], capture_output=True, text=True,
                          cwd=str(ROOT)).returncode


def freshness_cases() -> None:
    """Z-218's refusal and the switch that bypasses it, on cores the machine's build cannot change. `-Status` stops after the
    freshness stage, so nothing starts. The premise of each pair is asked of core_freshness.py itself first."""
    (ROOT / "Temp").mkdir(exist_ok=True)                           # scratch never goes to the system drive (AGENTS.md rule 2)
    oldest = (git_out("rev-list", "--max-parents=0", "HEAD").splitlines() or [""])[-1]
    head = git_out("rev-parse", "HEAD")
    with tempfile.TemporaryDirectory(dir=str(ROOT / "Temp")) as lab:
        stale_core = fake_core(Path(lab), "stale_core", oldest) if oldest else None
        fresh_core = fake_core(Path(lab), "fresh_core", head) if head else None
        if stale_core is not None and freshness_exit(stale_core) == 1:
            r = run_ps1(START_PS1, "-PipeBase", BASE, "-CoreExe", str(stale_core), "-Status")
            text = (r.stderr or "") + (r.stdout or "")
            check("a core built before the last native change is refused, with the rebuild command and the bypass named (Z-218)",
                  r.returncode != 0 and "STALE" in text and "build.ps1" in text and "-AllowStaleCore" in text,
                  text.strip().splitlines()[-1][:100] if text.strip() else "no output")
            r = run_ps1(START_PS1, "-PipeBase", BASE, "-CoreExe", str(stale_core), "-Status", "-AllowStaleCore")
            text = (r.stderr or "") + (r.stdout or "")
            check("-AllowStaleCore takes the same core past the freshness stage (the pipe is free, so -Status reads ABSENT)",
                  r.returncode == 1 and "ABSENT" in text and "STALE" not in text,
                  text.strip().splitlines()[-1][:100] if text.strip() else "no output")
        else:
            print("[SKIP] this repository's history holds no commit older than the last native change; the refusal cases need one")
        if fresh_core is not None and freshness_exit(fresh_core) == 0:
            r = run_ps1(START_PS1, "-PipeBase", BASE, "-CoreExe", str(fresh_core), "-Status")
            text = (r.stderr or "") + (r.stdout or "")
            check("a core built from HEAD passes the freshness stage and the launcher prints the lineage",
                  r.returncode == 1 and "[fresh] core lineage OK" in text and "ABSENT" in text and "STALE" not in text,
                  text.strip().splitlines()[-1][:100] if text.strip() else "no output")
        else:
            print("[SKIP] core_freshness.py does not read a core built from HEAD as fresh here; the passing case needs that")


def main() -> int:
    check("the supervisor scripts are present", START_PS1.is_file() and STOP_PS1.is_file(),
          f"{START_PS1.name}, {STOP_PS1.name}")

    start_src = START_PS1.read_text(encoding="utf-8")
    check("start pins scratch to S:\\Zethus\\Temp (AGENTS.md rule 2)",
          'Join-Path $repo "Temp"' in start_src and "$env:TEMP = $scratch" in start_src)
    check("start refuses a stale plugin and names the build command",
          "stale plugin" in start_src and "native\\tools\\build.ps1" in start_src)
    check("start declares -AllowStaleCore (undeclared, the switch lands in $args and the stale-core refusal has no way out)",
          re.search(r"\[switch\]\s*\$AllowStaleCore\b", start_src) is not None and "core_freshness.py" in start_src)
    check("start requires the host's own load verdict for every plugin",
          "backends --json" in start_src and "$b.loaded" in start_src)
    check("the HIP preflight refuses a held lease and a live Zethus workload",
          "lease] held" in start_src.replace(chr(92), "") and "live Zethus GPU process" in start_src
          and "Operating Law 1" in start_src)
    check("the HIP preflight prints the Z-098 bar for a device run",
          "min-dedicated-mb 3700" in start_src and "min-shared-mb 3000" in start_src)
    stop_src = STOP_PS1.read_text(encoding="utf-8")
    check("stop sends the protocol SHUTDOWN before any kill",
          "request_shutdown" in stop_src and stop_src.index("request_shutdown") < stop_src.index("Stop-Process"))

    freshness_cases()

    plugins = sorted(BUILD_BIN.glob("zethus_backend_*.dll")) if BUILD_BIN.is_dir() else []
    if not CORE.is_file() or not plugins:
        print("[SKIP] no built core/plugins under Temp/build; live checks skipped (build with native\\tools\\build.ps1)")
        print(f"\n{len(PASS)} PASS / {len(FAIL)} FAIL")
        return 0 if not FAIL else 1

    abi = plugin_abi(plugins[0])
    check("the plugin declares the ABI this build requires (major 1, minor >= 2)",
          abi is not None and abi[0] == 1 and abi[1] >= 2, f"abi={abi} on {plugins[0].name}")
    exe_time = CORE.stat().st_mtime
    # The guard tolerates a small link-order skew (the .exe is written seconds after the .dll in one
    # build) and refuses a plugin more than 10 minutes older - a leftover from an earlier build.
    skew_min = max((exe_time - p.stat().st_mtime) for p in plugins) / 60.0
    check("the plugins are this build's (age skew within the guard's 10-minute tolerance)",
          skew_min <= 10.0, f"worst skew {skew_min:.2f} min")

    with tempfile.TemporaryDirectory(dir=str(ROOT / "Temp")) as tmp:
        empty = Path(tmp) / "empty"; empty.mkdir()
        r = run_ps1(START_PS1, "-PipeBase", BASE, "-PluginDir", str(empty), "-AllowStaleCore")
        check("an empty plugin directory is refused with the build command",
              r.returncode != 0 and "no zethus_backend_*.dll" in (r.stderr + r.stdout),
              (r.stderr or r.stdout).strip().splitlines()[-1][:110] if (r.stderr or r.stdout).strip() else "")
        stale = Path(tmp) / "stale"; stale.mkdir()
        old = stale / plugins[0].name
        shutil.copy2(plugins[0], old)
        os.utime(old, (exe_time - 3600, exe_time - 3600))          # an hour older than the core
        r = run_ps1(START_PS1, "-PipeBase", BASE, "-PluginDir", str(stale), "-AllowStaleCore")
        check("a plugin older than the core is refused as stale",
              r.returncode != 0 and "stale plugin" in (r.stderr + r.stdout),
              (r.stderr or r.stdout).strip().splitlines()[-1][:110] if (r.stderr or r.stdout).strip() else "")

    r = run_ps1(START_PS1, "-PipeBase", BASE, "-Backend", "hip", "-AllowStaleCore")
    hip_text = (r.stderr or "") + (r.stdout or "")
    check("-Backend hip without a built hip plugin is refused with the build command",
          r.returncode != 0 and "no zethus_backend_hip.dll" in hip_text and "build.ps1" in hip_text,
          hip_text.strip().splitlines()[-1][:100] if hip_text.strip() else "")
    r = run_ps1(START_PS1, "-Status", "-PipeBase", BASE, "-AllowStaleCore")
    check("the status probe reports correctly for a free base", r.returncode == 1 and "ABSENT" in (r.stdout or ""),
          (r.stdout or r.stderr).strip()[:80])

    r = run_ps1(START_PS1, "-PipeBase", BASE, "-WaitSeconds", "20", "-AllowStaleCore", timeout=90)
    started = r.returncode == 0 and "[ready] core answers the handshake" in (r.stdout or "")
    check("start launches the core and sees core_ready", started,
          (r.stdout or r.stderr).strip().splitlines()[-1][:110] if (r.stdout or r.stderr).strip() else "")
    if started:
        from app.engine.ipc import protocol as P
        P.PIPE_BASE = BASE
        from app.engine.ipc.native_client import ZethusCoreClient
        pong = None
        try:
            client = ZethusCoreClient.connect(timeout_s=5.0)
            try:
                pong = client.send_ping(1717, timeout_s=10)
            finally:
                client.close()
        except Exception as exc:                                   # noqa: BLE001
            pong = {"error": f"{type(exc).__name__}: {exc}"}
        check("the started core answers a ping on its private base",
              isinstance(pong, dict) and pong.get("nonce") == 1717, str(pong)[:90])

        r = run_ps1(STOP_PS1, "-PipeBase", BASE, "-TimeoutSeconds", "10", timeout=60)
        check("stop ends the core gracefully", r.returncode == 0,
              (r.stdout or r.stderr).strip().splitlines()[-1][:110] if (r.stdout or r.stderr).strip() else "")
        time.sleep(0.5)
        left = subprocess.run(["powershell", "-NoProfile", "-Command",
                               "@(Get-Process zethus-core -ErrorAction SilentlyContinue).Count"],
                              capture_output=True, text=True, timeout=30).stdout.strip()
        check("no zethus-core process survives the stop", left == "0", f"count={left}")
        r = run_ps1(START_PS1, "-Status", "-PipeBase", BASE, "-AllowStaleCore")
        check("the private base is free again after the stop", r.returncode == 1 and "ABSENT" in (r.stdout or ""))

    print(f"\n{len(PASS)} PASS / {len(FAIL)} FAIL")
    if FAIL:
        for name in FAIL:
            print(f"  FAILED: {name}")
        return 1
    print("[VERDICT: GREEN]")
    return 0


if __name__ == "__main__":
    sys.exit(main())

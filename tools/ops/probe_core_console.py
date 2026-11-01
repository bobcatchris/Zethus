"""Does a served core outlive the console it was launched from? (Z-292)

The failure this guards: on 2026-11-01 a session's core printed `core_ready`, answered clean handshakes, and then
exited before the first leg with nothing on any log. `cli.cpp` installed a console control handler that treated the
launching console's teardown (close / logoff / shutdown) as a stop, and the one line that would have named the stop
was suppressed under `--quiet`. DeepSeek's reproduction matched it exactly: a core started from a short-lived console
died with it; the same binary in a long-lived job served all day.

The serve now detaches from the launching console whenever both streams are redirected (every harness runs it that
way), so its lifetime is the pipes and the SHUTDOWN command - the shape the soak's CREATE_NO_WINDOW child already
has - and the stop line names its reason on stderr even under `--quiet`.

This probe needs no GPU (mock backend) and no cooperation from the desktop's console host (on this Windows the
console windows accept a posted WM_CLOSE without ever delivering CTRL_CLOSE, so closing windows proves nothing here).
It checks the observable contract instead, in three legs:

1. Session shape (own console, both streams redirected): the core serves, a client handshakes, and the core exposes
   NO console window to an outside attacher - it is not bound to any console's lifetime. Its stderr names the detach.
2. The same shape inside a helper that owns the console: a CTRL_BREAK generated at the core's process group (a
   console event from the launching environment) must not end the serve; the core keeps answering afterwards.
3. Interactive shape (stdout still the console): the console is kept by design, CTRL_BREAK still stops the serve,
   and the exit line names the reason on stderr even under `--quiet`.

Run with the gateway venv python (the client import needs it):
    backend\\.venv\\Scripts\\python.exe tools/ops/probe_core_console.py --core <zethus-core.exe>
Exit: 0 every check passed; 1 a check failed. The pre-fix binary fails legs 1-3; that red is the point of the probe.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import subprocess
import sys
import time
from pathlib import Path

RESULTS: list[dict] = []


def check(ok: bool, name: str, detail: str = "") -> bool:
    RESULTS.append({"pass": bool(ok), "name": name, "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return ok


def wait_for(predicate, timeout_s: float, what: str) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.1)
    print(f"    (timed out waiting for {what})", flush=True)
    return False


_ATTACH_HELPER = (
    "import ctypes, sys\n"
    "k = ctypes.windll.kernel32\n"
    "k.FreeConsole()\n"
    "ok = k.AttachConsole(int(sys.argv[1]))\n"
    "print(k.GetConsoleWindow() if ok else 0, flush=True)\n"
)


def console_window_of(pid: int) -> int:
    """The HWND of the console `pid` is attached to, or 0 when it has none. Asked from a short-lived helper because
    this process may hold a console of its own."""
    r = subprocess.run([sys.executable, "-c", _ATTACH_HELPER, str(pid)], capture_output=True, text=True, timeout=30)
    return int((r.stdout or "0").strip() or 0)


def break_helper() -> int:
    """--break-helper mode: own a console, start the core attached to it with redirected streams and its own process
    group, fire CTRL_BREAK at that group, and record whether the core survives. The event is the deterministic cousin
    of the console teardown that ended the 13:11 session: both arrive through the console the launcher owns."""
    _, _mode, exe, base, result_path, stderr_path = sys.argv[:6]
    kernel32 = ctypes.windll.kernel32
    with open(stderr_path, "wb") as err:
        proc = subprocess.Popen([exe, "serve", "--backend", "mock", "--pipe-base", base, "--quiet"],
                                stdout=subprocess.DEVNULL, stderr=err, stdin=subprocess.DEVNULL,
                                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
    time.sleep(3.0)
    alive_before = proc.poll() is None
    fired = bool(kernel32.GenerateConsoleCtrlEvent(1, proc.pid)) if alive_before else False  # 1 = CTRL_BREAK_EVENT
    time.sleep(3.0)
    Path(result_path).write_text(json.dumps({"alive_before": alive_before, "fired": fired,
                                             "alive_after": proc.poll() is None}), encoding="utf-8")
    if proc.poll() is None:
        proc.kill()
    return 0


def interrupt_helper() -> int:
    """--interrupt-helper mode: own a console, start the core attached with stdout still the console (the interactive
    shape: no detach by design) and stderr redirected, fire CTRL_BREAK at its group, and record the graceful exit."""
    _, _mode, exe, base, result_path, stderr_path = sys.argv[:6]
    kernel32 = ctypes.windll.kernel32
    with open(stderr_path, "wb") as err:
        proc = subprocess.Popen([exe, "serve", "--backend", "mock", "--pipe-base", base, "--quiet"],
                                stdout=None, stderr=err, stdin=subprocess.DEVNULL,
                                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
    time.sleep(3.0)
    fired = bool(kernel32.GenerateConsoleCtrlEvent(1, proc.pid)) if proc.poll() is None else False
    try:
        rc = proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        rc = None
    Path(result_path).write_text(json.dumps({"fired": fired, "rc": rc}), encoding="utf-8")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--core", required=True, help="path to zethus-core.exe")
    ap.add_argument("--work", default=None, help="scratch dir (default <repo>/Temp/probe_core_console_<pid>)")
    ap.add_argument("--no-receipt", action="store_true", help="print only, write no receipt")
    args = ap.parse_args()

    core = Path(args.core).resolve()
    if not core.is_file():
        print(f"[FAIL] no core at {core}")
        return 1
    repo = Path(__file__).resolve().parents[2]
    work = Path(args.work) if args.work else repo / "Temp" / f"probe_core_console_{subprocess.os.getpid()}"
    work.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(repo / "backend"))
    from app.engine.ipc.native_client import ZethusCoreClient  # noqa: E402  (venv python, as in the 13:01 repro)

    pid = subprocess.os.getpid()

    def connects(endpoints: dict) -> bool:
        try:
            client = ZethusCoreClient.connect(control_endpoint=endpoints["control"],
                                              event_endpoint=endpoints["events"], timeout_s=2.0)
            ok = len(client.capabilities) > 0
            client.close()
            return ok
        except Exception as exc:  # noqa: BLE001 - the probe reports the shape, not the traceback
            print(f"    (connect attempt: {type(exc).__name__}: {exc})", flush=True)
            return False

    # ---- Leg 1: session shape - own console, both streams redirected.
    stdout_path, stderr_path = work / "core_stdout.log", work / "core_stderr.log"
    startup = subprocess.STARTUPINFO()
    startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startup.wShowWindow = 0
    proc = None
    try:
        with open(stdout_path, "wb") as out, open(stderr_path, "wb") as err:
            proc = subprocess.Popen([str(core), "serve", "--backend", "mock", "--pipe-base", f"zethus-z292a-{pid}", "--quiet"],
                                    stdout=out, stderr=err, stdin=subprocess.DEVNULL,
                                    creationflags=subprocess.CREATE_NEW_CONSOLE, startupinfo=startup)
            ready: dict = {}

            def read_ready() -> bool:
                try:
                    for line in stdout_path.read_text(encoding="utf-8", errors="replace").splitlines():
                        if '"core_ready"' in line:
                            ready.update(json.loads(line))
                            return True
                except (OSError, json.JSONDecodeError):
                    pass
                return proc.poll() is not None

            check(wait_for(read_ready, 30.0, "core_ready") and proc.poll() is None,
                  "leg 1: the core serves on the mock backend from its own console", f"pid={proc.pid}")
            check(bool(ready) and connects(ready), "leg 1: a client connects and reads capabilities")
            hwnd = console_window_of(proc.pid) if proc.poll() is None else -1
            check(hwnd == 0, "leg 1: the served core is bound to no console (an attacher finds no console window)",
                  f"hwnd={hwnd}" if hwnd else "detached")
            stderr = stderr_path.read_text(encoding="utf-8", errors="replace") if stderr_path.exists() else ""
            check("detached from the launching console" in stderr,
                  "leg 1: the detachment is named on the core's stderr log")
            check(proc.poll() is None and bool(ready) and connects(ready),
                  "leg 1: the core still answers a fresh client")
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()

    # ---- Leg 2: a console event from the launching environment must not end a redirected serve.
    r2, e2 = work / "leg2.json", work / "leg2.stderr"
    subprocess.run([sys.executable, str(Path(__file__).resolve()), "--break-helper", str(core), f"zethus-z292b-{pid}",
                    str(r2), str(e2)], creationflags=subprocess.CREATE_NEW_CONSOLE, timeout=120,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    leg2 = json.loads(r2.read_text(encoding="utf-8")) if r2.exists() else {}
    check(leg2.get("alive_before") is True and leg2.get("fired") is True and leg2.get("alive_after") is True,
          "leg 2: CTRL_BREAK from the launching console does not end the serve", json.dumps(leg2))
    leg2_err = e2.read_text(encoding="utf-8", errors="replace") if e2.exists() else ""
    check("detached from the launching console" in leg2_err, "leg 2: that serve detached as well")

    # ---- Leg 3: interactive shape keeps its console stop, and the stop names itself.
    r3, e3 = work / "leg3.json", work / "leg3.stderr"
    # No stream redirection on the helper itself: with CREATE_NEW_CONSOLE it starts holding its new console's handles,
    # so the core it launches with stdout inherited really does face a console (the interactive shape).
    subprocess.run([sys.executable, str(Path(__file__).resolve()), "--interrupt-helper", str(core), f"zethus-z292c-{pid}",
                    str(r3), str(e3)], creationflags=subprocess.CREATE_NEW_CONSOLE, timeout=120)
    leg3 = json.loads(r3.read_text(encoding="utf-8")) if r3.exists() else {}
    leg3_err = e3.read_text(encoding="utf-8", errors="replace") if e3.exists() else ""
    check(leg3.get("fired") is True and leg3.get("rc") == 0,
          "leg 3: an interactive serve still stops gracefully on CTRL_BREAK", json.dumps(leg3))
    check("stopped (ctrl-c or ctrl-break)" in leg3_err,
          "leg 3: the exit line names the stop reason even under --quiet", leg3_err.strip()[:110])

    passed = sum(1 for r in RESULTS if r["pass"])
    failed = sum(1 for r in RESULTS if not r["pass"])
    print(f"\n{passed} passed, {failed} failed, 0 skipped")
    if not args.no_receipt:
        receipt = repo / "outputs" / "receipts" / f"probe_core_console_{time.strftime('%Y%m%d-%H%M%S')}.json"
        receipt.parent.mkdir(parents=True, exist_ok=True)
        receipt.write_text(json.dumps({"probe": "probe_core_console", "core": str(core), "work": str(work),
                                       "passed": passed, "failed": failed, "results": RESULTS}, indent=2), encoding="utf-8")
        print(f"receipt: {receipt}")
    return 1 if failed else 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--break-helper":
        raise SystemExit(break_helper())
    if len(sys.argv) > 1 and sys.argv[1] == "--interrupt-helper":
        raise SystemExit(interrupt_helper())
    raise SystemExit(main())

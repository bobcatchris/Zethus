#!/usr/bin/env python3
"""Probe for tools/ops/start_zethus.ps1 (Z-366): the owner's one-window launcher, on a mock core and a stand-in gateway.

No card, no lease, no model: the core is a mock core (zethus-core.exe serve --backend mock) and the gateway is this file's own
stand-in (it answers the one health route the launcher reads). What is checked is the launcher's promises, each as a real process
doing the real thing:

  core_missing          no core at the directory -> exit 3, a sentence, and nothing started (no core, no state)
  port_held             something foreign holds the port -> exit 2 naming the holder, and no core was started (a Zethus
                        holder is swept instead; see core_on_pipe)
  core_on_pipe          a core already answers on the pipe -> the sweep stops it and the start comes up on its own core
  stale_core            a core built before the last native change -> exit 3 under -NoRebuild (bare runs rebuild+redeploy
                        instead; skipped when no stale binary exists here)
  happy_path_and_stop   ready, a second start refused (exit 8), -Stop from another window leaves no core, no gateway, a clear port
  window_close          the launcher is killed (what a closed window comes to): the core, the gateway and its listener die with it,
                        and the next start comes up on the same port and pipe
  gateway_exits_early   the gateway dies before it is healthy -> exit 7 and the core this start launched is gone
  gateway_without_core  the gateway is healthy but does not see the core -> exit 7, not READY, and the core is gone
  lease_lifecycle       (-TakeLease, a mock core) the lease is taken by owner-studio and tied to the launcher's PID, the gateway does not
                        inherit the lease flag, and -Stop releases it
  lease_ends_with_gateway   the gateway ends on its own: the launcher stops the core and releases the lease on its way out
  lease_stale_after_window_close   a killed launcher leaves a lease whose PID is gone, and the next start takes it over
  lease_held_refuses    another agent holds the lease -> exit 3 naming it, nothing started, their lease untouched
  lease_held_by_studio_names_stop   the Studio's own agent holds the lease (another window, or one still stopping) -> exit 3 naming -Stop and the
                        other window, not "ask them to release it"; nothing started, the lease untouched (Z-377)
  lease_refused_after_core_start   the lease is taken by someone else between the pre-check and the acquire -> exit 3, the core stopped, the
                        gateway never started, and the other agent's lease untouched
The lease cases use this tree's own Temp/gpu.lock (tools/ops/gpu_lease.py derives it from its own location), never another tree's, and
skip when a lease file is already there. That a hip core receives ZETHUS_GPU_LEASE_HELD=1 is not provable on a mock core; the real-core
rehearsal on the owner's machine is what covers it.

Each property also has a mutant: a copy of the launcher with the one line that provides the property removed. A mutant the probe does
not turn red means the case beside it does not prove its property.

Run:  python tools/ops/probe_start_zethus.py [--shell pwsh|powershell] [--core-dir DIR] [--only NAME] [--no-mutants]
The core directory defaults to the newest Temp/cores/* that holds zethus-core.exe and zethus_backend_mock.dll. Paths must not hold
spaces (the stand-in command is passed through cmd /c). Exit 0 only if every case passes and every mutant is killed.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TEMP = REPO / "Temp"
SCRATCH = TEMP / "probe_start_zethus"
LAUNCHER = REPO / "tools" / "ops" / "start_zethus.ps1"
CREATE_NO_WINDOW = 0x08000000
STALE_CORE_DIR = TEMP / "build" / "windows-msvc-release" / "bin"   # the old mock build; --stale-core-dir overrides
LEASE_TOOL = REPO / "tools" / "ops" / "gpu_lease.py"
LOCK = TEMP / "gpu.lock"                                          # the tool derives this from its own location: this tree's, never another's
PROBE_LEASE_AGENTS = ("owner-studio", "probe-holder", "probe-racer")  # the holders this probe may write or remove


# --------------------------------------------------------------------------------------------------------- the stand-in gateway
def shared_temp() -> Path | None:
    """The shared checkout's Temp when this tree is a linked worktree: a replay under the merge hand's runner has no cores of its own."""
    git = shutil.which("git")
    if not git:
        return None
    r = subprocess.run([git, "-C", str(REPO), "rev-parse", "--git-common-dir"], capture_output=True, text=True)
    if r.returncode != 0 or not r.stdout.strip():
        return None
    common = Path(r.stdout.strip())
    if not common.is_absolute():
        common = (REPO / common).resolve()
    return common.parent / "Temp"


def standin(port: int, connected: bool, lifetime: float = 0.0) -> None:
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 - the http.server API
            if self.path.startswith("/api/v1/system/health"):
                body = json.dumps({"status": "ok", "gpu": "standin", "worker_pid": os.getpid(),
                                   "native_core": {"connected": connected},
                                   "lease_flag": os.environ.get("ZETHUS_GPU_LEASE_HELD")}).encode()
                kind = "application/json"
            else:
                body, kind = b"<html>standin</html>", "text/html"
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    server = HTTPServer(("127.0.0.1", port), Handler)
    if lifetime > 0:
        import threading
        threading.Timer(lifetime, lambda: os._exit(0)).start()  # the gateway that ends on its own
    server.serve_forever()


# ------------------------------------------------------------------------------------------------------------------ helpers
SHELL = shutil.which("pwsh") or shutil.which("powershell")


def pid_alive(pid: int) -> bool:
    if not pid or pid <= 0:
        return False
    kernel = ctypes.windll.kernel32
    handle = kernel.OpenProcess(0x00100000 | 0x1000, False, int(pid))  # SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return False
    try:
        return kernel.WaitForSingleObject(handle, 0) == 258  # WAIT_TIMEOUT: still running
    finally:
        kernel.CloseHandle(handle)


def kill_pid(pid: int) -> None:
    """The probe's own processes, by PID (R1): a tree kill of a PID this probe started or read from its own state file."""
    if pid_alive(pid):
        subprocess.run(["taskkill.exe", "/PID", str(pid), "/T", "/F"], capture_output=True, creationflags=CREATE_NO_WINDOW)


def listening(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), 0.4):
            return True
    except OSError:
        return False


def ps_lines(script: str) -> list[str]:
    r = subprocess.run([SHELL, "-NoProfile", "-Command", script], capture_output=True, text=True, creationflags=CREATE_NO_WINDOW)
    return [x.strip() for x in r.stdout.splitlines() if x.strip()]


def core_pids_for(base: str) -> list[int]:
    lines = ps_lines("Get-CimInstance Win32_Process -Filter \"Name='zethus-core.exe'\" | "
                     f"Where-Object {{ $_.CommandLine -like '*--pipe-base {base} --backend*' }} | ForEach-Object {{ $_.ProcessId }}")
    return [int(x) for x in lines if x.isdigit()]


def listener_pids(port: int) -> list[int]:
    lines = ps_lines(f"Get-NetTCPConnection -LocalPort {port} -State Listen -ErrorAction SilentlyContinue | "
                     "ForEach-Object { $_.OwningProcess }")
    return sorted({int(x) for x in lines if x.isdigit()})


def core_connected(base: str) -> bool:
    code = (f"import sys; sys.path.insert(0, r'{REPO}\\backend'); from app.engine.ipc import protocol as P; P.PIPE_BASE='{base}'; "
            "from app.engine.ipc import routing; print('CONNECTED' if routing.connected_core_capabilities(refresh=True) else 'ABSENT')")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, creationflags=CREATE_NO_WINDOW)
    return r.stdout.strip().endswith("CONNECTED")


def read_lock():
    try:
        return json.loads(LOCK.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None


def lease_tool(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(LEASE_TOOL), *args], capture_output=True, text=True, creationflags=CREATE_NO_WINDOW)


def drop_probe_lease() -> None:
    """Remove the lease file when one of this probe's own holders wrote it (never anyone else's)."""
    lock = read_lock()
    if lock and lock.get("agent") in PROBE_LEASE_AGENTS:
        try:
            LOCK.unlink()
        except OSError:
            pass


def wait_for(predicate, timeout: float, step: float = 0.3) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        if predicate():
            return True
        time.sleep(step)
    return bool(predicate())


class Case:
    """One isolated start: its own port, pipe base and output file."""

    def __init__(self, name: str, serial: int, core_dir: Path, script: Path, shell: str):
        self.name, self.core_dir, self.script, self.shell = name, core_dir, script, shell
        self.port = self._free_port()
        self.base = f"zt-probe-{os.getpid()}-{serial}"
        self.out = SCRATCH / f"{self.base}.{name}.txt"
        self.procs: list[subprocess.Popen] = []
        self.extra_pids: list[int] = []

    @staticmethod
    def _free_port() -> int:
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        return port

    @property
    def state_path(self) -> Path:
        return TEMP / f"start_zethus.{self.port}.state.json"

    @property
    def registry_path(self) -> Path:
        return TEMP / "native_core" / f"{self.base}.pid.json"

    def state(self):
        try:
            return json.loads(self.state_path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            return None

    def standin_command(self, connected: bool = True, lifetime: float = 0.0) -> str:
        extra = [str(lifetime)] if lifetime > 0 else []
        return subprocess.list2cmdline([sys.executable, str(Path(__file__).resolve()), "--standin", str(self.port),
                                        "true" if connected else "false", *extra])

    def args(self, *, stale_ok: bool = True, gateway: str | None = None, wait: int = 40, core_dir: Path | None = None,
             no_rebuild: bool = False) -> list[str]:
        out = ["-Backend", "mock", "-CoreDir", str(core_dir or self.core_dir), "-Port", str(self.port), "-PipeBase", self.base,
               "-WaitSeconds", str(wait), "-GatewayCommand", gateway if gateway is not None else self.standin_command()]
        if stale_ok:
            out.append("-AllowStaleCore")
        if no_rebuild:
            out.append("-NoRebuild")
        return out

    def command(self, args: list[str]) -> list[str]:
        return [self.shell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(self.script)] + args

    def run(self, args: list[str], timeout: float = 90) -> tuple[int, str]:
        proc = subprocess.Popen(self.command(args), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, creationflags=CREATE_NO_WINDOW)
        try:
            out, _ = proc.communicate(timeout=timeout)
            return proc.returncode, out or ""
        except subprocess.TimeoutExpired:
            kill_pid(proc.pid)  # the launcher and everything it started, by the PID this probe started
            try:
                out, _ = proc.communicate(timeout=15)
            except subprocess.TimeoutExpired:
                out = ""
            return 124, (out or "") + f"\n[probe] the launcher was still running after {timeout} s and was killed"

    def launch(self, args: list[str]) -> subprocess.Popen:
        handle = open(self.out, "w", encoding="utf-8")
        proc = subprocess.Popen(self.command(args), stdout=handle, stderr=subprocess.STDOUT, creationflags=CREATE_NO_WINDOW)
        self.procs.append(proc)
        return proc

    def text(self) -> str:
        try:
            return self.out.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""

    def ready(self, timeout: float = 70) -> bool:
        return wait_for(lambda: "READY:" in self.text(), timeout, 0.5)

    def cleanup(self) -> None:
        st = self.state() or {}
        for proc in self.procs:
            if proc.poll() is None:
                kill_pid(proc.pid)
        for pid in [st.get("gateway_pid"), st.get("core_pid"), st.get("launcher_pid"), *self.extra_pids, *core_pids_for(self.base),
                    *listener_pids(self.port)]:
            if pid and pid != os.getpid():
                kill_pid(int(pid))
        for path in (self.state_path, self.registry_path):
            try:
                path.unlink()
            except OSError:
                pass
        if self.name.startswith("lease_"):  # only a lease case may touch the lease file: two probe runs at once must not delete each other's
            drop_probe_lease()


def all_gone(pids: list[int], timeout: float) -> bool:
    return wait_for(lambda: not any(pid_alive(p) for p in pids), timeout, 0.25)


# ----------------------------------------------------------------------------------------------------------------------- cases
def case_core_missing(c: Case) -> list[str]:
    empty = SCRATCH / "empty_core_dir"
    empty.mkdir(parents=True, exist_ok=True)
    code, out = c.run(c.args(core_dir=empty))
    fails = []
    if code != 3:
        fails.append(f"exit {code}, wanted 3")
    if "no core at" not in out:
        fails.append("the refusal does not say 'no core at'")
    if c.registry_path.exists() or c.state_path.exists() or core_pids_for(c.base) or listening(c.port):
        fails.append("something was started although the core is missing")
    return fails


def case_port_held(c: Case) -> list[str]:
    holder = socket.socket()
    holder.bind(("127.0.0.1", c.port))
    holder.listen(1)
    try:
        code, out = c.run(c.args())
    finally:
        holder.close()
    fails = []
    if code != 2:
        fails.append(f"exit {code}, wanted 2")
    if f"port {c.port} is already held by" not in out or f"pid {os.getpid()}" not in out:
        fails.append("the refusal does not name the port and its holder")
    if c.registry_path.exists() or core_pids_for(c.base):
        fails.append("a core was started although the port is held")
    if c.state_path.exists():
        fails.append("a state file was left although nothing was started")
    return fails


def case_core_on_pipe(c: Case) -> list[str]:
    exe = c.core_dir / "zethus-core.exe"
    core = subprocess.Popen([str(exe), "serve", "--pipe-base", c.base, "--backend", "mock", "--plugin-dir", str(c.core_dir)],
                            creationflags=CREATE_NO_WINDOW, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    c.extra_pids.append(core.pid)
    fails = []
    if not wait_for(lambda: core_connected(c.base), 30, 0.5):
        return ["the probe's own core never answered on its pipe"]
    # Owner direction (2026-12-12): the sweep stops a pre-existing core and starts its own -
    # the refusal this case used to pin is gone; what must hold now is that the start comes up
    # on its own core and the stranger core is gone (by pid, never left serving beside it).
    proc = c.launch(c.args())
    if not wait_for(lambda: listening(c.port) and core_connected(c.base), 60, 0.5):
        return [f"the start did not come up over the pre-existing core: {c.text()[-300:]}"]
    if pid_alive(core.pid):
        fails.append("the pre-existing core was left serving beside the launcher's own")
    stop = c.run(["-Stop", "-Port", str(c.port)])
    if stop[0] != 0:
        fails.append(f"-Stop exited {stop[0]}: {stop[1].strip()[:160]}")
    return fails


def case_stale_core(c: Case) -> list[str]:
    stale_dir = STALE_CORE_DIR
    exe = stale_dir / "zethus-core.exe"
    if not exe.exists():
        return [f"SKIP: no {exe} to use as a stale core (pass --stale-core-dir)"]
    fresh = subprocess.run([sys.executable, str(REPO / "tools" / "ops" / "core_freshness.py"), str(exe)], capture_output=True, text=True)
    if fresh.returncode != 1:
        return [f"SKIP: that core reads fresh/unknown here (core_freshness exit {fresh.returncode}), so it cannot stand in for a stale one"]
    # -NoRebuild pins the refusal path: without it the launcher rebuilds from this tree (minutes,
    # and it would overwrite the stale fixture), which is the owner's bare-run behaviour.
    code, out = c.run(c.args(stale_ok=False, core_dir=stale_dir, no_rebuild=True))
    fails = []
    if code != 3:
        fails.append(f"exit {code}, wanted 3")
    if "is stale" not in out:
        fails.append("the refusal does not say the core is stale")
    if c.registry_path.exists() or core_pids_for(c.base) or c.state_path.exists():
        fails.append("something was started although the core is stale")
    return fails


def case_happy_path_and_stop(c: Case) -> list[str]:
    fails = []
    proc = c.launch(c.args())
    if not c.ready():
        return ["no READY line within 70 s: " + c.text()[-400:]]
    st = c.state() or {}
    pids = [int(st.get("core_pid") or 0), int(st.get("gateway_pid") or 0), *listener_pids(c.port)]
    if not all(pid_alive(p) for p in pids) or len(pids) < 3:
        fails.append(f"the recorded core/gateway/listener are not all running: {pids}")
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{c.port}/", timeout=5) as r:
            if r.status != 200:
                fails.append(f"GET / answered {r.status}")
    except OSError as exc:
        fails.append(f"GET / failed: {exc}")
    code, out = c.run(c.args())
    if code != 8 or "already running" not in out:
        fails.append(f"a second start gave exit {code} / {out.strip()[:120]!r}, wanted exit 8 'already running'")
    code, out = c.run(["-Stop", "-Port", str(c.port)])
    if code != 0:
        fails.append(f"-Stop exited {code}: {out.strip()[:160]}")
    if not all_gone(pids, 15) or proc.poll() is None and not wait_for(lambda: proc.poll() is not None, 10):
        fails.append("something is still running after -Stop")
    if listening(c.port):
        fails.append("the port is not clear after -Stop")
    if c.state_path.exists() or c.registry_path.exists():
        fails.append("the state or the core registry was left after -Stop")
    # A requested stop ends the launcher with 0. The Desktop shim prints '[ERROR] The launcher returned N' for any other code, and a forced
    # Stop-Process on the launcher reads -1 (G11 counted 44 of them in the W4 stack logs).
    if proc.poll() is not None and proc.returncode != 0:
        fails.append(f"the launcher ended with exit code {proc.returncode} after a requested -Stop, wanted 0")
    return fails


def case_window_close(c: Case) -> list[str]:
    fails = []
    proc = c.launch(c.args())
    if not c.ready():
        return ["no READY line within 70 s: " + c.text()[-400:]]
    st = c.state() or {}
    pids = [int(st.get("core_pid") or 0), int(st.get("gateway_pid") or 0), *listener_pids(c.port)]
    if len(pids) < 3 or not all(pid_alive(p) for p in pids):
        return [f"the stack was not all running before the kill: {pids}"]
    proc.kill()  # TerminateProcess on the launcher: what a closed window comes to
    if not all_gone(pids, 10):
        fails.append(f"the launcher was killed and these survive 10 s later: {[p for p in pids if pid_alive(p)]}")
        return fails
    if listening(c.port):
        fails.append("the port is still answering after the launcher died")
    again = c.launch(c.args())  # the output file is rewritten, so a READY line in it is the new start's
    if not c.ready():
        fails.append("the next start after a closed window did not come up: " + c.text()[-300:])
    else:
        c.run(["-Stop", "-Port", str(c.port)])
        wait_for(lambda: again.poll() is not None, 10)
    return fails


def case_gateway_exits_early(c: Case) -> list[str]:
    code, out = c.run(c.args(gateway="exit 3"), timeout=60)
    fails = []
    if code != 7:
        fails.append(f"exit {code}, wanted 7")
    if "gateway exited with code 3" not in out:
        fails.append("the failure does not name the gateway's exit code")
    if not wait_for(lambda: not core_pids_for(c.base), 8):
        fails.append("the core this start launched is still running after the start failed")
    if c.state_path.exists():
        fails.append("the state file was left")
    return fails


def case_gateway_without_core(c: Case) -> list[str]:
    code, out = c.run(c.args(gateway=c.standin_command(connected=False), wait=8), timeout=45)
    fails = []
    if "READY:" in out:
        fails.append("READY was printed for a gateway that does not see the core")
    if code != 7:
        fails.append(f"exit {code}, wanted 7")
    if "core connected" not in out:
        fails.append("the failure does not say the gateway does not see the core")
    if not wait_for(lambda: not core_pids_for(c.base), 8):
        fails.append("the core is still running after the start failed")
    if not wait_for(lambda: not listening(c.port), 8):
        fails.append("the stand-in gateway is still listening after the start failed")
    return fails


def make_variant(base: Path, name: str, edits) -> Path:
    """A copy of `base` (the launcher, or a mutant of it) with exact one-for-one text edits: the way to make the OS refuse the job or the
    listener list fail on a machine where neither does. Each anchor must occur exactly once, so a refactor breaks the probe loudly."""
    text = base.read_text(encoding="utf-8")
    for old, new in edits:
        if text.count(old) != 1:
            raise SystemExit(f"variant {name}: the launcher no longer holds exactly one copy of {old!r}; update the probe")
        text = text.replace(old, new)
    path = base.with_name(f"{base.stem}.variant_{name}.p{os.getpid()}.ps1")  # the pid keeps two probe runs from sharing a file
    path.write_text(text, encoding="utf-8", newline="")
    return path


def case_job_bind_fails_continues(c: Case) -> list[str]:
    """The OS refuses the job object (Argon msg-187 5a): the Studio still starts, with a warning that names the -Stop line."""
    variant = make_variant(c.script, "jobfail", [("$bound = [ZethusJob]::BindCurrentProcess()", "$bound = 'refused by the probe'")])
    c.script = variant
    fails = []
    try:
        proc = c.launch(c.args())
        if not c.ready():
            return ["no READY line although only the job binding was refused: " + c.text()[-300:]]
        text = c.text()
        if "WARNING: could not bind the core's life to this window" not in text or "may keep running" not in text or "-Stop" not in text:
            fails.append("READY came without the warning that names the core may outlive the window and the -Stop line")
        st = c.state() or {}
        if st.get("job_bound") is not False:
            fails.append(f"the state file does not record the unbound start (job_bound = {st.get('job_bound')!r})")
        pids = [int(st.get("core_pid") or 0), int(st.get("gateway_pid") or 0), *listener_pids(c.port)]
        code, out = c.run(["-Stop", "-Port", str(c.port)])
        if code != 0:
            fails.append(f"-Stop exited {code}: {out.strip()[:160]}")
        if not all_gone(pids, 15) or not wait_for(lambda: proc.poll() is not None, 10):
            fails.append("something is still running after -Stop")
    finally:
        variant.unlink(missing_ok=True)
    return fails


def case_listener_list_fails_warns(c: Case) -> list[str]:
    """Get-NetTCPConnection failing is 'could not tell' (Argon msg-187 5b): a warning on a free port, and the bind test still refuses a held one."""
    variant = make_variant(c.script, "nolistlist", [("Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction Stop",
                                                    "Get-NoSuchCommandForTheProbe -LocalPort $p -State Listen -ErrorAction Stop")])
    c.script = variant
    fails = []
    try:
        proc = c.launch(c.args())
        if not c.ready():
            return ["no READY line on a free port when only the listener list failed: " + c.text()[-300:]]
        if "could not read which processes listen" not in c.text():
            fails.append("READY came without the 'could not read which processes listen' warning")
        c.run(["-Stop", "-Port", str(c.port)])
        wait_for(lambda: proc.poll() is not None, 10)
        holder = socket.socket()
        holder.bind(("127.0.0.1", c.port))
        holder.listen(1)
        try:
            code, out = c.run(c.args())
        finally:
            holder.close()
        if code != 2 or "cannot be bound" not in out:
            fails.append(f"with the listener list failing and the port held: exit {code}, wanted 2 'cannot be bound'")
        if c.registry_path.exists() and core_pids_for(c.base):
            fails.append("a core was started on a port the bind test says is held")
    finally:
        variant.unlink(missing_ok=True)
    return fails


def lease_args(c: Case, **kw) -> list[str]:
    return c.args(**kw) + ["-TakeLease"]


def lease_skip() -> list[str] | None:
    if LOCK.exists():
        return [f"SKIP: a lease file is already at {LOCK}; the lease cases need this tree's lease free"]
    return None


def case_lease_lifecycle(c: Case) -> list[str]:
    skip = lease_skip()
    if skip:
        return skip
    fails = []
    proc = c.launch(lease_args(c))
    if not c.ready():
        return ["no READY line with the lease path on: " + c.text()[-400:]]
    st = c.state() or {}
    lock = read_lock() or {}
    if lock.get("agent") != "owner-studio":
        fails.append(f"the lease holder is {lock.get('agent')!r}, wanted 'owner-studio'")
    if not lock.get("pid") or lock.get("pid") != st.get("launcher_pid"):
        fails.append(f"the lease is tied to pid {lock.get('pid')}, not the launcher's {st.get('launcher_pid')}")
    if st.get("lease_agent") != "owner-studio":
        fails.append(f"the state file does not record the lease holder (lease_agent = {st.get('lease_agent')!r})")
    if "the GPU lease is taken as owner-studio" not in c.text():
        fails.append("the window does not say the lease was taken")
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{c.port}/api/v1/system/health", timeout=5) as r:
            health = json.loads(r.read().decode())
        if health.get("lease_flag") is not None:
            fails.append(f"the gateway inherited ZETHUS_GPU_LEASE_HELD={health.get('lease_flag')!r}: the flag is for the core's start only")
    except (OSError, ValueError) as exc:
        fails.append(f"health did not answer: {exc}")
    pids = [int(st.get("core_pid") or 0), int(st.get("gateway_pid") or 0), *listener_pids(c.port)]
    code, out = c.run(["-Stop", "-Port", str(c.port)])
    if code != 0:
        fails.append(f"-Stop exited {code}: {out.strip()[:160]}")
    if LOCK.exists():
        fails.append("the lease file is still there after -Stop")
    if not all_gone(pids, 15) or proc.poll() is None and not wait_for(lambda: proc.poll() is not None, 10):
        fails.append("something is still running after -Stop")
    return fails


def suspend_pid(pid: int) -> bool:
    """Freeze a process (NtSuspendProcess) so it neither exits nor releases anything: a launcher that does not leave."""
    import ctypes
    handle = ctypes.windll.kernel32.OpenProcess(0x0800, False, pid)  # PROCESS_SUSPEND_RESUME
    if not handle:
        return False
    try:
        return ctypes.windll.ntdll.NtSuspendProcess(handle) == 0
    finally:
        ctypes.windll.kernel32.CloseHandle(handle)


def case_lease_released_when_launcher_hangs(c: Case) -> list[str]:
    # Z-445: -Stop waits up to 20 s for the launcher to leave by itself (which releases the lease) and forces it after that. A forced
    # launcher cannot release anything, so the lease is -Stop's to release. A launcher that leaves by itself hides a missing release here.
    skip = lease_skip()
    if skip:
        return skip
    fails = []
    proc = c.launch(lease_args(c))
    if not c.ready():
        return ["no READY line with the lease path on: " + c.text()[-400:]]
    st = c.state() or {}
    if not read_lock():
        return ["no lease file while the stack was ready"]
    launcher = int(st.get("launcher_pid") or 0)
    pids = [int(st.get("core_pid") or 0), int(st.get("gateway_pid") or 0), launcher, *listener_pids(c.port)]
    if not launcher or not suspend_pid(launcher):
        kill_pid(launcher) if launcher else None
        return ["could not freeze the launcher (pid %s) to stand in for one that does not leave" % launcher]
    t0 = time.time()
    code, out = c.run(["-Stop", "-Port", str(c.port)], timeout=120)
    took = time.time() - t0
    if code != 0:
        fails.append(f"-Stop exited {code}: {out.strip()[:160]}")
    if took < 18:
        fails.append(f"-Stop returned after {took:.1f} s: it did not give a frozen launcher its 20 s")
    if LOCK.exists():
        fails.append("the lease file is still there after -Stop forced a launcher that did not leave")
    if not all_gone([p for p in pids if p], 15):
        fails.append("something is still running after -Stop forced the launcher")
    if proc.poll() is None:
        wait_for(lambda: proc.poll() is not None, 5)
    return fails


def case_lease_ends_with_gateway(c: Case) -> list[str]:
    skip = lease_skip()
    if skip:
        return skip
    fails = []
    proc = c.launch(lease_args(c, gateway=c.standin_command(lifetime=7.0)))
    if not c.ready():
        return ["no READY line with the lease path on: " + c.text()[-400:]]
    if not read_lock():
        return ["no lease file while the stack was ready"]
    if not wait_for(lambda: proc.poll() is not None, 40):
        return ["the launcher did not end after its gateway did"]
    if LOCK.exists():
        fails.append("the lease file is still there after the launcher ended on its own")
    if not wait_for(lambda: not core_pids_for(c.base), 8):
        fails.append("the core is still running after the launcher ended")
    if c.state_path.exists():
        fails.append("the state file was left")
    return fails


def case_lease_stale_after_window_close(c: Case) -> list[str]:
    skip = lease_skip()
    if skip:
        return skip
    fails = []
    proc = c.launch(lease_args(c))
    if not c.ready():
        return ["no READY line with the lease path on: " + c.text()[-400:]]
    st = c.state() or {}
    pids = [int(st.get("core_pid") or 0), int(st.get("gateway_pid") or 0), *listener_pids(c.port)]
    proc.kill()  # a closed window
    if not all_gone(pids, 10):
        return [f"the launcher was killed and these survive 10 s later: {[p for p in pids if pid_alive(p)]}"]
    lock = read_lock() or {}
    if lock.get("pid") != st.get("launcher_pid") or pid_alive(int(lock.get("pid") or 0)):
        fails.append(f"after the kill the lease should name the dead launcher (pid {st.get('launcher_pid')}); it reads {lock.get('pid')!r}")
    status = lease_tool("status").stdout
    if "[lease] stale" not in status:
        fails.append("the lease tool does not read the dead launcher's lease as stale")
    again = c.launch(lease_args(c))
    if not c.ready():
        fails.append("the next start did not come up over the stale lease: " + c.text()[-300:])
    else:
        st2 = c.state() or {}
        lock2 = read_lock() or {}
        if lock2.get("agent") != "owner-studio" or lock2.get("pid") != st2.get("launcher_pid"):
            fails.append(f"the new start did not take the lease over: {lock2.get('agent')!r} pid {lock2.get('pid')!r}")
        c.run(["-Stop", "-Port", str(c.port)])
        wait_for(lambda: again.poll() is not None, 10)
        if LOCK.exists():
            fails.append("the lease file is still there after -Stop")
    return fails


def case_lease_held_refuses(c: Case) -> list[str]:
    skip = lease_skip()
    if skip:
        return skip
    r = lease_tool("acquire", "--agent", "probe-holder", "--app", "probe", "--task", "held by the probe", "--pid", str(os.getpid()),
                   "--min-dedicated-mb", "100000", "--min-shared-mb", "100000")
    if r.returncode != 0:
        return [f"SKIP: the probe could not take a lease of its own: {r.stdout.strip()[-200:]}"]
    fails = []
    code, out = c.run(lease_args(c), timeout=60)
    if code != 3:
        fails.append(f"exit {code}, wanted 3")
    if "holds the GPU lease" not in out or "probe-holder" not in out:
        fails.append("the refusal does not say who holds the lease")
    if c.registry_path.exists() or core_pids_for(c.base) or c.state_path.exists() or listening(c.port):
        fails.append("something was started although another agent holds the lease")
    lock = read_lock() or {}
    if lock.get("agent") != "probe-holder":
        fails.append(f"the other agent's lease was changed (now {lock.get('agent')!r})")
    return fails


def case_lease_held_by_studio_names_stop(c: Case) -> list[str]:
    """Z-377: the lease held by the launcher's own agent is refused with the way out, not with advice to ask the holder to release it."""
    skip = lease_skip()
    if skip:
        return skip
    r = lease_tool("acquire", "--agent", "owner-studio", "--app", "probe", "--task", "another Studio window", "--pid", str(os.getpid()),
                   "--min-dedicated-mb", "100000", "--min-shared-mb", "100000")
    if r.returncode != 0:
        return [f"SKIP: the probe could not take a lease of its own: {r.stdout.strip()[-200:]}"]
    fails = []
    code, out = c.run(lease_args(c), timeout=60)
    if code != 3:
        fails.append(f"exit {code}, wanted 3")
    flat = " ".join(out.split())
    if "-Stop" not in flat or "another Studio window" not in flat:
        fails.append("the refusal for the Studio's own lease does not name -Stop and the other window")
    if "Ask them to release it" in flat:
        fails.append("the refusal tells the owner to ask the Studio to release its own lease")
    if c.registry_path.exists() or core_pids_for(c.base) or c.state_path.exists() or listening(c.port):
        fails.append("something was started although the Studio's lease is held")
    lock = read_lock() or {}
    if lock.get("agent") != "owner-studio":
        fails.append(f"the holder's lease was changed (now {lock.get('agent')!r})")
    return fails


def case_lease_refused_after_core_start(c: Case) -> list[str]:
    skip = lease_skip()
    if skip:
        return skip
    racer = ("& python $leaseTool acquire --agent probe-racer --app probe --task race --pid %d --adopt-core $state.core_pid "
             "--min-dedicated-mb 100000 --min-shared-mb 100000 *> $null; $lease = Take-Lease $state.core_pid" % os.getpid())
    variant = make_variant(c.script, "racer", [("$lease = Take-Lease $state.core_pid", racer)])
    c.script = variant
    fails = []
    try:
        code, out = c.run(lease_args(c), timeout=60)
        if code != 3:
            fails.append(f"exit {code}, wanted 3")
        if "READY:" in out:
            fails.append("READY was printed although the lease could not be taken")
        if "GPU lease could not be taken" not in out:
            fails.append("the refusal does not say the lease could not be taken")
        if not wait_for(lambda: not core_pids_for(c.base), 8):
            fails.append("the core is still running after the lease was refused")
        if listening(c.port):
            fails.append("the gateway was started although the lease was refused")
        if c.state_path.exists():
            fails.append("the state file was left")
        lock = read_lock() or {}
        if lock.get("agent") != "probe-racer":
            fails.append(f"the other agent's lease was changed or released by the launcher (now {lock.get('agent')!r})")
    finally:
        variant.unlink(missing_ok=True)
    return fails


CASES = [
    ("core_missing", case_core_missing),
    ("port_held", case_port_held),
    ("core_on_pipe", case_core_on_pipe),
    ("stale_core", case_stale_core),
    ("happy_path_and_stop", case_happy_path_and_stop),
    ("window_close", case_window_close),
    ("gateway_exits_early", case_gateway_exits_early),
    ("gateway_without_core", case_gateway_without_core),
    ("job_bind_fails_continues", case_job_bind_fails_continues),
    ("listener_list_fails_warns", case_listener_list_fails_warns),
    ("lease_lifecycle", case_lease_lifecycle),
    ("lease_ends_with_gateway", case_lease_ends_with_gateway),
    ("lease_released_when_launcher_hangs", case_lease_released_when_launcher_hangs),
    ("lease_stale_after_window_close", case_lease_stale_after_window_close),
    ("lease_held_refuses", case_lease_held_refuses),
    ("lease_held_by_studio_names_stop", case_lease_held_by_studio_names_stop),
    ("lease_refused_after_core_start", case_lease_refused_after_core_start),
]

# mutant name -> (the case that must turn red, [(text in the launcher, replacement)])
MUTANTS = {
    "no_job_object": ("window_close", [("$bound = [ZethusJob]::BindCurrentProcess()", "$bound = ''")]),
    "no_port_check": ("port_held", [("if ($held) {", "if ($false) {"), ("if (-not (Test-PortBindable $Port)) {", "if ($false) {")]),
    "no_pipe_check": ("core_on_pipe", [("foreach ($cp in @(Get-CimInstance Win32_Process -Filter \"Name='zethus-core.exe'\" -ErrorAction SilentlyContinue)) {", "foreach ($cp in @()) {")]),
    "no_core_directory_check": ("core_missing", [("if (-not (Test-Path -LiteralPath $coreExe)) {", "if ($false) {")]),
    "no_cleanup_no_job": ("gateway_exits_early", [("$bound = [ZethusJob]::BindCurrentProcess()", "$bound = ''"),
                                                  ("Stop-Recorded ([pscustomobject]$state)", "$null = 0")]),
    "health_ignores_core": ("gateway_without_core", [("-and (Alive $wpid) -and $connected)", "-and (Alive $wpid))")]),
    "no_freshness_check": ("stale_core", [("if ($freshCode -eq 1 -and -not $AllowStaleCore) {", "if ($false) {")]),
    "no_already_running_check": ("happy_path_and_stop", [('Refuse 8 "a start is already running (launcher pid', 'Say "mutant (launcher pid')]),
    "job_failure_refuses": ("job_bind_fails_continues", [("$jobBound = $false", "Refuse 5 'the old hard stop'")]),
    "unreadable_listing_not_named": ("listener_list_fails_warns", [("$script:listenerUnreadable = $_.Exception.Message", "$null = 0")]),
    "no_bind_test": ("listener_list_fails_warns", [("if (-not (Test-PortBindable $Port)) {", "if ($false) {")]),
    "lease_never_taken": ("lease_lifecycle", [("$lease = Take-Lease $state.core_pid", "$lease = [pscustomobject]@{ ok = $true; text = '' }")]),
    "lease_flag_leaks_to_gateway": ("lease_lifecycle", [("Remove-Item Env:ZETHUS_GPU_LEASE_HELD -ErrorAction SilentlyContinue", "$null = 0")]),
    "lease_not_released_on_stop": ("lease_released_when_launcher_hangs", [("Release-Lease ([string]$st.lease_agent)", "$null = 0")]),
    "lease_not_released_on_exit": ("lease_ends_with_gateway", [("Release-Lease ([string]$state.lease_agent)", "$null = 0")]),
    "lease_failure_ignored": ("lease_refused_after_core_start", [("if (-not $lease.ok) {", "if ($false) {")]),
    "studio_lease_sentence_missing": ("lease_held_by_studio_names_stop",
                                     [("if ($heldLine -match ('held: ' + [regex]::Escape($leaseAgent) + ' /')) {", "if ($false) {")]),
    "lease_precheck_missing": ("lease_held_refuses", [("    $leaseOut = (& python (Join-Path $PSScriptRoot 'gpu_lease.py') status 2>&1 | Out-String)", "    $leaseOut = ''")]),
    "gateway_exit_not_checked": ("gateway_exits_early", [("if ($gateway.HasExited) {", "if ($false) {")]),
    "stop_does_not_stop_recorded": ("happy_path_and_stop", [("    Stop-Recorded $st", "    $null = 0")]),
}


def run_case(name: str, fn, serial: int, core_dir: Path, script: Path, shell: str) -> list[str]:
    case = Case(name, serial, core_dir, script, shell)
    try:
        return fn(case)
    finally:
        case.cleanup()


def make_mutant(name: str, edits) -> Path:
    text = LAUNCHER.read_text(encoding="utf-8")
    for old, new in edits:
        if text.count(old) != 1:
            raise SystemExit(f"mutant {name}: the launcher no longer holds exactly one copy of {old!r}; update the probe")
        text = text.replace(old, new)
    path = LAUNCHER.with_name(f"start_zethus.mutant_{name}.p{os.getpid()}.ps1")
    path.write_text(text, encoding="utf-8", newline="")
    return path


def find_core_dir(given: str | None) -> Path:
    if given:
        return Path(given).resolve()
    env = os.environ.get("ZETHUS_PROBE_CORE_DIR")
    if env:
        return Path(env).resolve()
    temps = [TEMP] + ([shared_temp()] if shared_temp() else [])
    candidates = [d for t in temps for d in (t / "cores").glob("*")
                  if (d / "zethus-core.exe").exists() and (d / "zethus_backend_mock.dll").exists()]
    if candidates:
        return max(candidates, key=lambda d: (d / "zethus-core.exe").stat().st_mtime)
    for t in temps:
        fallback = t / "build" / "windows-msvc-release" / "bin"
        if (fallback / "zethus-core.exe").exists() and (fallback / "zethus_backend_mock.dll").exists():
            return fallback
    raise SystemExit("no mock core found: pass --core-dir <a directory holding zethus-core.exe and zethus_backend_mock.dll>")


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "--standin":
        standin(int(sys.argv[2]), sys.argv[3] == "true", float(sys.argv[4]) if len(sys.argv) > 4 else 0.0)
        return 0
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--shell", default=None, help="pwsh or powershell (default: pwsh when present)")
    ap.add_argument("--core-dir", default=None)
    ap.add_argument("--stale-core-dir", default=None, help="a directory with a core older than the last native change (default: Temp/build/windows-msvc-release/bin)")
    ap.add_argument("--only", default=None, help="run one case by name (and its mutants)")
    ap.add_argument("--no-mutants", action="store_true")
    ap.add_argument("--mutants-only", action="store_true", help="skip the plain cases (a quicker second look at the mutants)")
    ap.add_argument("--keep-going", action="store_true")
    args = ap.parse_args()
    shell = shutil.which(args.shell) if args.shell else SHELL
    if not shell:
        raise SystemExit("no PowerShell found")
    core_dir = find_core_dir(args.core_dir)
    global STALE_CORE_DIR
    if args.stale_core_dir:
        STALE_CORE_DIR = Path(args.stale_core_dir).resolve()
    if " " in str(core_dir) or " " in sys.executable or " " in str(Path(__file__).resolve()):
        raise SystemExit("this probe passes the stand-in command through cmd /c: the paths must not hold spaces")
    SCRATCH.mkdir(parents=True, exist_ok=True)
    for old in LAUNCHER.parent.glob("start_zethus.*.ps1"):  # copies a killed run left behind (the real file has one dot); a live run's are kept
        owner = re.search(r"\.p(\d+)\.ps1$", old.name)
        if not owner or not pid_alive(int(owner.group(1))):
            old.unlink(missing_ok=True)
    if not args.stale_core_dir and not (STALE_CORE_DIR / "zethus-core.exe").exists() and shared_temp():
        STALE_CORE_DIR = shared_temp() / "build" / "windows-msvc-release" / "bin"
    print(f"[probe] shell {shell}; core {core_dir}; launcher {LAUNCHER}")
    failures: list[str] = []
    serial = 0
    started = time.time()
    for name, fn in CASES:
        if (args.only and name != args.only) or args.mutants_only:
            continue
        serial += 1
        t0 = time.time()
        fails = run_case(name, fn, serial, core_dir, LAUNCHER, shell)
        skipped = bool(fails) and all(f.startswith("SKIP") for f in fails)
        label = "SKIP" if skipped else ("PASS" if not fails else "FAIL")
        print(f"[case] {label} {name} ({time.time() - t0:.1f} s)" + "".join(f"\n         - {f}" for f in fails))
        if fails and not skipped:
            failures.append(name)
            if not args.keep_going:
                break
    if not args.no_mutants and not failures:
        for mutant, (case_name, edits) in MUTANTS.items():
            if args.only and case_name != args.only:
                continue
            fn = dict(CASES)[case_name]
            path = make_mutant(mutant, edits)
            serial += 1
            try:
                t0 = time.time()
                fails = run_case(case_name, fn, serial, core_dir, path, shell)
            finally:
                path.unlink(missing_ok=True)
            killed = bool(fails) and not all(f.startswith("SKIP") for f in fails)
            print(f"[mutant] {'KILLED' if killed else 'SURVIVED'} {mutant} by {case_name} ({time.time() - t0:.1f} s)"
                  + ("" if not killed else f": {fails[0][:110]}"))
            if not killed:
                failures.append(f"mutant {mutant}")
    print(f"[probe] {'GREEN' if not failures else 'RED: ' + ', '.join(failures)} ({time.time() - started:.0f} s)")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())

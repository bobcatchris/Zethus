"""The native core's process lifecycle from the gateway: release the engine on one click (Z-649 (b)).

Torch-free (AGENTS.md rule 3): this module imports the ipc client and routing, psutil and config, never rocm_pacing (which imports
torch at module level). The core's own figure is therefore read here by pid, uncached.

Paths. The core is started by tools/ops/start_native_core.ps1, which records the pid, exe and backend in
<running tree>/Temp/native_core/<pipe-base>.pid.json. Every path here is taken from config.WORKSPACE_ROOT, the tree the gateway
runs from (not the cwd, not a fixed drive), and the respawned core starts with that tree as its working directory (Z-391).

The release, in order (release_engine):
  1. precheck_release: every condition for the stop, read and nothing sent. A failing condition leaves the core running and says
     why ("left running: <reason>"). Conditions: the registry is readable and names this pipe base; the registry pid is a live
     zethus-core.exe whose image path is the registry's exe; it is the ONLY zethus-core.exe on the machine (so the core that
     answers the pipe is that pid); the stack's lease is held by owner-studio with a live pid; the binary, its plugin folder and
     the checkpoint root exist.
  2. shutdown_core: the core's own protocol verb (COMMAND_SHUTDOWN, what stop_native_core.ps1 sends) over the pipe, then a wait
     for the registry pid to exit. Nothing is killed. The routing capabilities cache is reset once the old core is gone.
  3. respawn_core: only for a core stopped by step 2, under the lease, with the argv start_native_core.ps1 uses and
     ZETHUS_GPU_LEASE_HELD=1 on the child only. The new pid is written to the registry before the handshake, and to the
     launcher's state file (record_launcher_core_pid) so the stack's stop can find it. The handshake is waited for 30 s; a
     timeout is reported as "handshake_timeout" with that pid, and nothing is killed or retried. The cache is reset again.
  4. settle, then the worker unload (its figures are sampled inside the worker, after its release), then the respawned core's
     dedicated memory, read by its own pid.

Every blocking step runs in a thread (asyncio.to_thread): the handler is on the gateway's event loop (Z-202).
"""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from ... import config
from . import protocol as P
from . import routing as _routing
from .native_client import ZethusCoreClient

SCRATCH = config.WORKSPACE_ROOT / "Temp" / "native_core"       # the pin AGENTS.md rule 2 names (start_native_core.ps1)
LOCK = config.WORKSPACE_ROOT / "Temp" / "gpu.lock"            # tools/ops/gpu_lease.py LOCK
STACK_AGENT = "owner-studio"                                  # tools/ops/start_zethus.ps1 leaseAgent
CORE_EXE_NAME = "zethus-core.exe"
SHUTDOWN_WAIT_S = 10.0
RESPAWN_WAIT_S = 30.0
SETTLE_S = 2.0


# -- the registry and the launcher's record -------------------------------------------------------------------
def registry_path(pipe_base: str | None = None) -> Path:
    return SCRATCH / f"{pipe_base or P.PIPE_BASE}.pid.json"


def read_registry(pipe_base: str | None = None) -> dict | None:
    try:
        rec = json.loads(registry_path(pipe_base).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    return rec if isinstance(rec, dict) and rec.get("pid") else None


def write_registry(rec: dict, pipe_base: str | None = None) -> None:
    path = registry_path(pipe_base)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")


def record_launcher_core_pid(old_pid: int, new_pid: int, pipe_base: str, temp_root: Path | None = None) -> list[str]:
    """F8 (b): after a respawn, the launcher's state file (Temp/start_zethus.<port>.state.json) names the new core pid, so
    start_zethus.ps1's Stop-Recorded stops the live core. Only the file that recorded the OLD pid on this pipe base is rewritten;
    another stack's file is not touched. The launcher script itself is not edited."""
    root = Path(temp_root) if temp_root else config.WORKSPACE_ROOT / "Temp"
    done: list[str] = []
    for path in sorted(root.glob("start_zethus.*.state.json")):
        try:
            st = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        if not isinstance(st, dict):
            continue
        try:
            same = int(st.get("core_pid") or 0) == int(old_pid) and st.get("pipe_base") == pipe_base
        except (TypeError, ValueError):
            continue
        if not same:
            continue
        st["core_pid"] = int(new_pid)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(st), encoding="ascii")
        os.replace(tmp, path)
        done.append(path.name)
    return done


def _launcher_root() -> Path:
    """Where start_zethus.ps1 writes its state files: Temp/ under the tree root."""
    return config.WORKSPACE_ROOT / "Temp"


def launcher_core_pids(pipe_base: str | None = None, temp_root: Path | None = None) -> list[int]:
    """msg-466 (the belt): the core pid each of the launcher's state files on this pipe base names, one entry per file (0 when a
    file has no usable core_pid). Files for another pipe base are not read, and a file that does not parse is not counted."""
    pipe = pipe_base or P.PIPE_BASE
    root = Path(temp_root) if temp_root else _launcher_root()
    pids: list[int] = []
    for path in sorted(root.glob("start_zethus.*.state.json")):
        try:
            st = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        if not isinstance(st, dict) or st.get("pipe_base") != pipe:
            continue
        try:
            pids.append(int(st.get("core_pid") or 0))
        except (TypeError, ValueError):
            pids.append(0)
    return pids


def _launcher_names_pid(pid: int | None, pipe_base: str | None = None) -> bool:
    """msg-466: True only when a launcher state file for this pipe base names this pid and every such file agrees. No file, a
    file naming another pid, or no pid at all: False, and the revival is refused (today's answer)."""
    if pid is None:
        return False
    pids = launcher_core_pids(pipe_base)
    return bool(pids) and all(p == int(pid) for p in pids)


# -- process facts (reads only) --------------------------------------------------------------------------------
class ProcessFactsUnavailable(RuntimeError):
    """psutil cannot be imported here, so no process fact can be read: the core is neither proven absent nor proven present."""


def _psutil():
    """The process-facts module. Raises ProcessFactsUnavailable when it cannot be imported: an empty answer would read as proof."""
    try:
        import psutil
    except ImportError as exc:
        raise ProcessFactsUnavailable("psutil cannot be imported in the gateway's interpreter") from exc
    return psutil


def _pid_alive(pid: int) -> bool:
    return _psutil().pid_exists(int(pid))


def _is_core_pid(pid: int) -> bool:
    """True only for a live pid whose image is zethus-core.exe (pid reuse is real on Windows). Raises ProcessFactsUnavailable
    when psutil cannot be imported: that is no answer, and it is not False."""
    psutil = _psutil()
    try:
        return (psutil.Process(int(pid)).name() or "").lower() == CORE_EXE_NAME
    except Exception:                       # noqa: BLE001 - gone or denied: not provably the core
        return False


def core_process_pids() -> list[int]:
    """Every zethus-core.exe on the machine. A read, never a stop. Raises ProcessFactsUnavailable when psutil cannot be imported:
    an empty list there would read as "no core runs anywhere"."""
    psutil = _psutil()
    out: list[int] = []
    for proc in psutil.process_iter(["name", "pid"]):
        try:
            if (proc.info.get("name") or "").lower() == CORE_EXE_NAME:
                out.append(int(proc.info["pid"]))
        except Exception:                   # noqa: BLE001 - a process that vanished mid-scan
            continue
    return out


def _proc_exe(pid: int) -> str | None:
    try:
        import psutil
        return psutil.Process(int(pid)).exe()
    except Exception:                       # noqa: BLE001 - gone or denied: no image path to compare
        return None


def _norm(path) -> str:
    return os.path.normcase(os.path.abspath(str(path)))


def _wait_exit(pid: int, timeout_s: float) -> bool:
    """True once the pid has exited within the wait. A pid that cannot be waited on is not proven gone."""
    try:
        import psutil
    except ImportError:
        return False
    try:
        psutil.Process(int(pid)).wait(timeout=timeout_s)
        return True
    except psutil.NoSuchProcess:
        return True
    except psutil.TimeoutExpired:
        return False
    except psutil.Error:
        return not _pid_alive(pid)


def stack_lease_held() -> bool:
    """True while the lease file names the stack's owner-studio agent with a live pid (the lease start_zethus.ps1 takes)."""
    try:
        lock = json.loads(LOCK.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(lock, dict) or lock.get("agent") != STACK_AGENT:
        return False
    try:
        pid = int(lock.get("pid"))
    except (TypeError, ValueError):
        return False
    return pid > 0 and _pid_alive(pid)


def _ckpts_root() -> Path:
    """The checkpoint root start_native_core.ps1 passes: ZETHUS_CKPTS_DIR when set, else <repo>\\ckpts. This is the script's rule,
    not config.CKPTS_DIR, whose fallback to the engine folder could start a respawned core on a different root."""
    env = os.environ.get("ZETHUS_CKPTS_DIR")
    return Path(env) if env else config.WORKSPACE_ROOT / "ckpts"


# -- F1, F2, F7: every condition before a stop is sent ----------------------------------------------------------
def _refused(reason: str) -> dict:
    return {"state": "refused", "reason": reason}


def precheck_release(pipe_base: str | None = None) -> dict:
    """Read every condition the stop and the respawn need, and send nothing; the answer is _precheck_release's.
    N4 (Argon msg-467): with psutil unimportable no process fact can be read. That is refused, never not_running or revive:
    an empty answer there would read as "no core runs anywhere" with a core possibly alive."""
    try:
        return _precheck_release(pipe_base)
    except ProcessFactsUnavailable as exc:
        return _refused(f"{exc}: no core process can be seen, so the core is not stopped, revived or respawned")


def _precheck_release(pipe_base: str | None = None) -> dict:
    """Read every condition the stop and the respawn need. Sends nothing.
    Returns {"state": "running", "pid", "exe", "backend"}, {"state": "not_running", "reason"}, or {"state": "refused", "reason"}."""
    pipe = pipe_base or P.PIPE_BASE
    rec = read_registry(pipe)
    running = core_process_pids()
    pid = None
    if rec is not None:
        try:
            pid = int(rec["pid"])
        except (TypeError, ValueError):
            return _refused("the core registry's pid is not a number")
    if pid is None or not _is_core_pid(pid):
        if running:
            return _refused(f"zethus-core.exe pid(s) {running} with no live registry record; not stopped (a hand-started core, "
                            "or another stack's)")
        if rec is not None and pid is not None and str(rec.get("pipe_base") or pipe) == P.PIPE_BASE \
                and not _pid_alive(pid) and stack_lease_held():
            # N2 (Argon msg-465): a click on a dead registry revives the core under the held lease, through respawn_core. No
            # registry, a live pid that is not a core, another pipe base, or no lease is today's answer: not_running, nothing started.
            # msg-466 (the belt): the launcher's state file for this pipe must name the same dead pid. A leftover registry beside a
            # live lease cannot revive a core this stack never started; without the launcher's record it is today's answer too.
            if not _launcher_names_pid(pid, P.PIPE_BASE):
                return {"state": "not_running", "reason": "no core process"}
            return {"state": "revive", "dead_pid": pid,
                    "reason": f"the registry names pid {pid}, which is not running; the stack's lease is held, no core runs, and "
                              "the launcher's state file names the same pid"}
        return {"state": "not_running", "reason": "no core process"}
    rec_pipe = str(rec.get("pipe_base") or pipe)
    if rec_pipe != P.PIPE_BASE:
        return _refused(f"the registry names pipe base '{rec_pipe}'; this gateway's is '{P.PIPE_BASE}', so the core is up but "
                        "invisible to it")
    if len(running) != 1 or running[0] != pid:
        return _refused(f"{len(running)} zethus-core.exe processes ({running}); the registry names {pid}, so the core that "
                        "answers the pipe cannot be proven to be it")
    exe_now = _proc_exe(pid)
    if exe_now is None or _norm(exe_now) != _norm(rec.get("exe") or ""):
        return _refused("the core's image path is not the registry's exe")
    if not stack_lease_held():
        return _refused(f"no stack lease: {LOCK.name} does not hold {STACK_AGENT} with a live pid (Operating Law 1)")
    exe = Path(str(rec.get("exe") or ""))
    if not exe.is_file():
        return _refused(f"the recorded core binary is missing: {exe}")
    if not exe.parent.is_dir():
        return _refused(f"the core's plugin folder is missing: {exe.parent}")
    backend = str(rec.get("backend") or "hip")
    ckpts = _ckpts_root()
    if backend != "mock" and not ckpts.is_dir():
        return _refused(f"the checkpoint root '{ckpts}' is not a directory")
    return {"state": "running", "pid": pid, "exe": str(exe), "backend": backend}


# -- the stop (R1: by the registry pid, over the pipe, never by name) -----------------------------------------
def _ask_core_to_shut_down() -> None:
    """The protocol's own stop verb, the one stop_native_core.ps1 sends. Raises on an unreachable core."""
    client = ZethusCoreClient.connect(timeout_s=3.0)
    try:
        client.request_shutdown()
    finally:
        client.close()


def shutdown_core(pipe_base: str | None = None) -> dict:
    """Stop the core the registry records, by pid. Returns {"status": not_running | stopped | unreachable | shutdown_timeout, ...}.
    Call only after precheck_release said "running": the wait is on the registry pid, and precheck proved that pid is the one
    core on the machine."""
    rec = read_registry(pipe_base)
    if rec is None:
        return {"status": "not_running", "reason": "no core registry (Temp/native_core)"}
    try:
        pid = int(rec["pid"])
    except (TypeError, ValueError):
        return {"status": "not_running", "reason": "the core registry's pid is not a number"}
    try:
        live_core = _is_core_pid(pid)
    except ProcessFactsUnavailable as exc:
        return {"status": "refused", "pid": pid, "reason": f"{exc}: the core is not stopped"}
    if not live_core:
        return {"status": "not_running", "pid": pid, "reason": "the recorded pid is not a live zethus-core.exe"}
    try:
        _ask_core_to_shut_down()
    except (P.NativeCoreUnavailable, P.ProtocolError, OSError) as exc:
        return {"status": "unreachable", "pid": pid, "reason": f"the core does not answer the stop ({type(exc).__name__}); "
                                                               "it is running and was not killed"}
    t0 = time.monotonic()
    if not _wait_exit(pid, SHUTDOWN_WAIT_S):
        return {"status": "shutdown_timeout", "pid": pid, "waited_s": round(time.monotonic() - t0, 2),
                "reason": f"no exit within {SHUTDOWN_WAIT_S:g} s; it was not killed"}
    return {"status": "stopped", "pid": pid, "exit_s": round(time.monotonic() - t0, 2)}


# -- the respawn (F7, F8, F9) ----------------------------------------------------------------------------------
def _popen(argv, **kwargs):
    return subprocess.Popen(argv, **kwargs)


def respawn_core(pipe_base: str | None = None, timeout_s: float = RESPAWN_WAIT_S) -> dict:
    """Start the core again, under the stack's lease, with the argv start_native_core.ps1 uses.
    Status: refused (nothing started) | respawned | handshake_timeout (the pid is recorded, nothing killed, no retry) | exited."""
    try:
        leased = stack_lease_held()
    except ProcessFactsUnavailable as exc:
        return {"status": "refused", "reason": f"{exc}: the stack lease cannot be read, so no core is started"}
    if not leased:
        return {"status": "refused", "reason": f"no stack lease: {LOCK.name} does not hold {STACK_AGENT} with a live pid; "
                                               "a HIP core starts only under the stack's lease (Operating Law 1)"}
    rec = read_registry(pipe_base)
    if rec is None:
        return {"status": "refused", "reason": "no core registry to respawn from"}
    exe = Path(str(rec.get("exe") or ""))
    if not exe.is_file():
        return {"status": "refused", "reason": f"the recorded core binary is missing: {exe}"}
    pipe = pipe_base or P.PIPE_BASE
    backend = str(rec.get("backend") or "hip")
    ckpts = _ckpts_root()
    if backend != "mock" and not ckpts.is_dir():
        return {"status": "refused", "reason": f"the checkpoint root '{ckpts}' is not a directory; the core would refuse to start"}
    argv = [str(exe), "serve", "--pipe-base", pipe, "--backend", backend, "--plugin-dir", str(exe.parent),
            "--ckpts", str(ckpts), "--outputs", str(config.OUTPUTS_ROOT)]
    env = dict(os.environ)
    env.update({"TEMP": str(SCRATCH), "TMP": str(SCRATCH), "TMPDIR": str(SCRATCH), "ZETHUS_GPU_LEASE_HELD": "1"})
    SCRATCH.mkdir(parents=True, exist_ok=True)
    flags = getattr(subprocess, "DETACHED_PROCESS", 0x00000008) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
    proc = _popen(argv, cwd=str(config.WORKSPACE_ROOT), env=env, stdin=subprocess.DEVNULL,
                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=flags)
    write_registry({"pid": proc.pid, "exe": str(exe), "pipe_base": pipe, "backend": backend,
                    "started_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "respawned": True}, pipe)
    try:
        record_launcher_core_pid(int(rec["pid"]), proc.pid, pipe)
    except (TypeError, ValueError, OSError):
        pass                                     # the launcher's file is best-effort; the registry is the record
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        if proc.poll() is not None:
            return {"status": "exited", "pid": proc.pid, "reason": f"the core exited at start (code {proc.returncode})"}
        try:
            client = ZethusCoreClient.connect(timeout_s=2.0)
            client.close()
            return {"status": "respawned", "pid": proc.pid, "ready_s": round(time.monotonic() - t0, 2)}
        except (P.NativeCoreUnavailable, P.ProtocolError, OSError):
            time.sleep(0.3)
    return {"status": "handshake_timeout", "pid": proc.pid,
            "reason": f"no handshake within {timeout_s:g} s; the pid is recorded, nothing was killed, not retried"}


def _reset_caps() -> None:
    """F3: the route's capabilities cache must see the stop and the new core, not a 5 s-old 'no core'."""
    _routing.reset_core_caps_cache()


# -- F6: the core's own figure, by pid, uncached ----------------------------------------------------------------
def _run_query(script: str) -> str:
    out = subprocess.run(["powershell", "-NoProfile", "-Command", script], capture_output=True, text=True, timeout=15)
    return out.stdout


def core_dedicated_mb(pid: int | None) -> float | None:
    """The OS's dedicated GPU commit for one process (MiB), from the GPU Process Memory counter set, read now, for this pid only.
    None when the pid has no counter instance or the query fails: no reading is not a zero. No cache: the figure can only be the
    one this pid has (rocm_pacing's cached pair is not used; it imports torch and is not importable here)."""
    if pid is None or os.name != "nt":
        return None
    script = (r"$s = (Get-Counter -Counter '\GPU Process Memory(*)\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples; "
              f"$d = @($s | Where-Object {{ $_.Path -like '*gpu process memory(*)\\dedicated usage' -and $_.InstanceName -like 'pid_{int(pid)}_*' }}); "
              "if ($d.Count -eq 0) { '' } else { '{0:F0}' -f ($d | Measure-Object -Property CookedValue -Sum).Sum }")
    try:
        out = _run_query(script).strip()
        if not out:
            return None
        return float(out.split()[0]) / (1024 * 1024)
    except (ValueError, IndexError, OSError, subprocess.SubprocessError):
        return None


# -- the release ------------------------------------------------------------------------------------------------
def _worker_fields(ack: dict | None) -> dict:
    ack = ack or {}
    return {"family": ack.get("family"), "unload_s": ack.get("unload_s"),
            "vram_before_mb": ack.get("vram_before_mb"), "vram_after_mb": ack.get("vram_after_mb"),
            "vram_after_os_mb": ack.get("vram_after_os_mb"), "hybrid_slot": ack.get("hybrid_slot")}


def _respawn_line(recycle: dict | None) -> str:
    if recycle is None:
        return "not attempted"
    if recycle["status"] == "refused":
        return f"refused: {recycle.get('reason', '')}"
    return recycle["status"]


async def release_engine(worker_unload, *, worker_alive: bool, settle_s: float = SETTLE_S, precheck=None, shutdown=None,
                         respawn=None, core_mb=None, reset_caps=None) -> dict:
    """Release the whole engine on one click (Z-649 (b)). ``worker_unload`` is an async callable that asks the worker to unload
    and returns its manual_unload event, or None when the ack does not come in time.

    The steps default to this module's functions, looked up at call time, so a probe that patches them is the one that runs.
    ``unloaded`` is True only when the worker acknowledged AND the core is either not running or stopped and respawned.
    N2 (msg-465): a ``revive`` precheck (a dead registry, the lease held, no core running) skips the stop and starts the core
    again through respawn; ``core`` reads "revived" when that succeeds, and the message says the engine was restored."""
    precheck = precheck or precheck_release
    shutdown = shutdown or shutdown_core
    respawn = respawn or respawn_core
    core_mb = core_mb or core_dedicated_mb
    reset_caps = reset_caps or _reset_caps

    pre = await asyncio.to_thread(precheck)                 # F1: every condition is read before any stop is sent
    core_pid = pre.get("pid") if pre["state"] == "running" else None
    stop = None
    recycle = None
    if pre["state"] == "refused":
        core_line = f"left running: {pre['reason']}"
    elif pre["state"] == "not_running":
        core_line = "not running"
    elif pre["state"] == "revive":                          # N2 (msg-465): a dead registry's core is started again, under the lease
        recycle = await asyncio.to_thread(respawn)
        await asyncio.to_thread(reset_caps)                 # F3: the new core, once it has answered (or not)
        core_line = ("revived" if recycle["status"] == "respawned"
                     else f"not revived: {recycle.get('reason') or recycle['status']}")
    else:
        stop = await asyncio.to_thread(shutdown)
        await asyncio.to_thread(reset_caps)                 # F3: the old core is gone
        if stop["status"] == "stopped":
            core_line = "stopped"
            recycle = await asyncio.to_thread(respawn)
            await asyncio.to_thread(reset_caps)             # F3: the new core, once it has answered (or not)
        else:
            core_line = f"left running: {stop.get('reason') or stop['status']}"
    respawn_line = _respawn_line(recycle)
    respawned = recycle is not None and recycle["status"] == "respawned"
    if respawned and settle_s > 0:
        await asyncio.sleep(settle_s)                       # the respawned core is idle; nothing is in flight
    ack = None
    if worker_alive:
        ack = await worker_unload()                         # F5: awaited on the loop; the wait is the worker's, not a block
    after_core = None
    if respawned:
        after_core = await asyncio.to_thread(core_mb, recycle.get("pid"))
    core_down = core_line == "not running" or (core_line in ("stopped", "revived") and respawned)
    if not worker_alive and core_line == "not running":
        status, unloaded = "no_worker", False
        message = "engine worker is not running and no native core is running"
    elif worker_alive and ack is None:
        status, unloaded = "unload_pending", None
        message = "the worker has not acknowledged the unload within 5 s; nothing is reported as released"
    elif core_down and core_line == "revived":
        status, unloaded = "unloaded", True
        message = ("engine restored: the native core was not running and was started again under the stack's lease; "
                   + ("the worker unloaded" if worker_alive else "no worker was running"))
    elif core_down:
        status, unloaded = "unloaded", True
        message = ("engine released: worker unloaded and the native core stopped and respawned idle" if respawned
                   else "engine released: worker unloaded; no native core was running")
    else:
        status, unloaded = "partial", None
        message = f"engine not fully released: core {core_line}; respawn {respawn_line}; the worker unload is reported on its own"
    return {"status": status, "unloaded": unloaded, "message": message, **_worker_fields(ack),
            "core": core_line, "core_respawn": respawn_line, "core_pid": core_pid,
            "core_pid_after": recycle.get("pid") if respawned else None,
            "dedicated_mb_after": after_core, "worker_acknowledged": ack is not None}

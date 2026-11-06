#!/usr/bin/env python
"""Run a command, but never beside a GPU job (Z-228, Swarm Protocol v2).

    python tools/ops/gpu_yield.py [--poll 1.0] [--max-wait 7200] [--temp DIR] [--receipt out.json] [--quiet] -- <command> [args ...]

The GPU job daemon (`gpu_job_daemon.py`) is the only process that takes `Temp/gpu.lock`, and it keeps a job's file in
`Temp/gpu_jobs/pending/` until the drain has ended. The card therefore belongs to the queue from the moment a job is filed
until its receipt exists, and a measured run is only clean if nothing else works on the host inside that window: the CV gate
cannot see a level shift, and a run with an unnamed neighbour is void for level claims (Argon msg-046). This wrapper is the
enforcement, so that a build or a test run of another lane yields instead of relying on the author to look:

* while a live lease or a job in the queue exists, the command's whole process tree is suspended (psutil: NtSuspendProcess on
  Windows, SIGSTOP elsewhere) and resumed when both are gone. On Windows the command is created suspended, so it does not execute
  one instruction while the queue is busy; on other systems the wrapper waits for the queue to clear before it starts the command
  (the window between that look and the first instruction is milliseconds, then the watcher takes over);
* a stale lease (the recorded pid is gone, or a lease without a pid is past its TTL, the rule `gpu_lease.py` uses) is not a job and
  pauses nothing; a lease held by the command itself or by a child of it is its own and pauses nothing either;
* `--max-wait` bounds the seconds spent paused: past it the command is stopped (exit 124, like timeout(1)) instead of running
  beside a job, so a lease nobody releases ends in a red line and not in a hung build;
* the exit code of the command passes through; the pauses (how often, why, how many seconds) are printed on stderr and, with
  `--receipt`, written as `zethus.gpu-yield/1`; without psutil the wrapper exits 2 and the command does not run (never
  silently unguarded).

`land.py` runs every check, and `run_probes.py` every probe, through `run_held()` below (default on, `--no-yield` opts out): one
`Yielder` per command, a timeout that counts the seconds the command was allowed to run (the clock stops while the tree is held),
and a summary (`pauses`, `paused_s`, `reasons`) that goes on the receipt entry, so a result that was produced while the command
was held back can be told from one that was not.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

try:
    import psutil
except ImportError:  # the wrapper cannot guard without it; the CLI says so and does not run the command
    psutil = None

SCHEMA = "zethus.gpu-yield/1"
DEFAULT_POLL_S = 1.0
DEFAULT_MAX_WAIT_S = 7200.0
STALE_WITHOUT_PID_S = 30 * 60      # gpu_lease.py: a lease without a pid is stale once it is older than its TTL (30 min when it names none)
CREATE_SUSPENDED = 0x00000004      # Windows creation flag: the process exists, its first thread has not run
EXIT_ERROR = 2
EXIT_EXPIRED = 124


# ------------------------------------------------------------------------------------------------- where the queue lives
def shared_temp(anchor: Path | None = None) -> Path:
    """`Temp/` of the shared checkout: the one of the repository `anchor` belongs to (default: the one this file runs in).

    Lane worktrees keep their own (empty) `Temp/`; the lease and the queue are the shared tree's, and
    `git rev-parse --git-common-dir` names that tree from any linked worktree. `land.py --repo X` passes X and the sweep passes its
    own root, so a run against a throwaway repository looks at that repository's queue and not at the real one.
    `ZETHUS_GPU_TEMP` overrides all of it (tests)."""
    env = os.environ.get("ZETHUS_GPU_TEMP")
    if env:
        return Path(env)
    here = Path(anchor).resolve() if anchor else Path(__file__).resolve().parents[2]
    try:
        out = subprocess.run(["git", "-C", str(here), "rev-parse", "--path-format=absolute", "--git-common-dir"],
                             capture_output=True, text=True, timeout=15).stdout.strip()
        if out:
            return Path(out).parent / "Temp"
    except (OSError, subprocess.SubprocessError):
        pass
    return here / "Temp"


# ------------------------------------------------------------------------------------------------- is the queue busy
def read_lease(lock: Path) -> dict | None:
    if not lock.exists():
        return None
    try:
        data = json.loads(lock.read_text(encoding="utf-8", errors="ignore"))
    except (OSError, ValueError):
        return {"agent": "unreadable"}
    return data if isinstance(data, dict) else {"agent": "unreadable"}


def lease_age_s(lease: dict, lock: Path) -> float | None:
    try:
        text = str(lease.get("start"))
        if text[-1:] in ("Z", "z"):                  # Python 3.10's fromisoformat rejects the UTC suffix
            text = text[:-1] + "+00:00"
        started = datetime.fromisoformat(text)
        if started.tzinfo is None:
            started = started.replace(tzinfo=timezone.utc)
        return max(0.0, (datetime.now(timezone.utc) - started.astimezone(timezone.utc)).total_seconds())
    except (ValueError, TypeError, IndexError):
        try:
            return max(0.0, time.time() - lock.stat().st_mtime)
        except OSError:
            return None


def lease_is_live(lease: dict, lock: Path, is_own) -> bool:
    """True when the lease belongs to somebody else and is still held (gpu_lease.lease_state's rule, minus the global path)."""
    pid = lease.get("pid")
    try:
        pid = int(pid) if pid else 0
    except (TypeError, ValueError):
        pid = 0
    if pid:
        if not psutil.pid_exists(pid):
            return False                              # the holder is gone: a stale lease is not a job
        return not is_own(pid)                        # a lease the command (or a child of it) took is its own
    age = lease_age_s(lease, lock)
    try:
        ttl_s = float(lease.get("ttl_minutes")) * 60.0 if lease.get("ttl_minutes") else STALE_WITHOUT_PID_S
    except (TypeError, ValueError):
        ttl_s = STALE_WITHOUT_PID_S
    return True if age is None else age <= ttl_s


CORE_PROCESS_PREFIX = "zethus-core"   # the native core's image name (zethus-core.exe on Windows)


def live_cores(is_own=lambda pid: False) -> list[int]:
    """Pids of running native cores that are not the guarded command's own (Z-658).

    A card leg's stack holds its lease in its own run tree and starts its core outside the shared `Temp/`, so neither the lease
    nor the queue shows it. The process image name does: `zethus-core*`. A core the guarded command started itself (a probe that
    spawns one) is the command's own and is not a reason to hold it."""
    found: list[int] = []
    if psutil is None:
        return found
    for proc in psutil.process_iter(["name"]):
        try:
            name = (proc.info.get("name") or "").lower()
            if name.startswith(CORE_PROCESS_PREFIX) and not is_own(proc.pid):
                found.append(proc.pid)
        except psutil.Error:
            continue
    return sorted(found)


def busy_reason(temp: Path, is_own=lambda pid: False, hold_for_core: bool = False) -> str | None:
    """Why the machine belongs to the GPU queue right now, or None.

    `hold_for_core` (Z-658, off by default: the card runners and `ci_check.py` start cores of their own) adds a third reason: a
    native core that is not the command's own is running, so a check that reads the card's state would be judged beside it."""
    reason = _queue_reason(temp, is_own)
    if reason is None and hold_for_core:
        cores = live_cores(is_own)
        if cores:
            extra = f" and {len(cores) - 1} more" if len(cores) > 1 else ""
            return f"zethus-core running (pid {cores[0]}{extra})"
    return reason


def _queue_reason(temp: Path, is_own) -> str | None:
    lock = temp / "gpu.lock"
    lease = read_lease(lock)
    if lease is not None and lease_is_live(lease, lock, is_own):
        return (f"lease held by {lease.get('agent', '?')} for {str(lease.get('task', '?'))[:70]}"
                f" (pid {lease.get('pid', '-')})")
    try:
        queued = sorted((temp / "gpu_jobs" / "pending").glob("*.json"))
    except OSError:
        queued = []
    if queued:
        extra = f" and {len(queued) - 1} more" if len(queued) > 1 else ""
        return f"job queued: {queued[0].stem}{extra}"
    return None


# ------------------------------------------------------------------------------------------------- the process tree
def _alive_tree(root_pid: int) -> list:
    try:
        root = psutil.Process(root_pid)
        return [root] + root.children(recursive=True)
    except psutil.NoSuchProcess:
        return []


def _key(proc) -> tuple | None:
    try:
        return (proc.pid, proc.create_time())
    except psutil.Error:
        return None


class Yielder:
    """Holds one command's process tree still while the GPU queue is busy.

        y = Yielder(temp, poll=1.0, max_wait=7200)
        proc = y.launch(argv, cwd=..., env=..., stdout=..., ...)    # subprocess.Popen, started held
        ...                                                         # proc.wait() / communicate(); y.paused_total() is the clock to subtract
        summary = y.finish()                                        # always leaves the tree running
    """

    def __init__(self, temp: Path, *, poll: float = DEFAULT_POLL_S, max_wait: float | None = DEFAULT_MAX_WAIT_S, log=None,
                 hold_for_core: bool = False):
        self.temp = Path(temp)
        self.poll = max(0.05, float(poll))
        self.max_wait = max_wait
        self.log = log or (lambda msg: None)
        self.hold_for_core = bool(hold_for_core)           # Z-658: a live native core is a reason to hold, like a lease
        self.proc: subprocess.Popen | None = None
        self._mutex = threading.RLock()
        self._held: dict[tuple, object] = {}     # processes this object has suspended (or created suspended), by (pid, create time)
        self._paused_at: float | None = None     # monotonic time the pause in progress began
        self._counted = False                    # False while the hold at launch has not met a busy queue (it is not a pause then)
        self._paused_s = 0.0
        self._pauses = 0
        self._reasons: list[str] = []
        self._expired = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._yield_file: Path | None = None

    # -- starting ----------------------------------------------------------------------------------------
    def _publish_state(self) -> None:
        if self._yield_file is not None:
            try:
                data = {
                    "paused_s": round(self.paused_total(), 3),
                    "pauses": self._pauses,
                    "reasons": list(dict.fromkeys(self._reasons))[:5],
                    "expired": self._expired,
                }
                self._yield_file.write_text(json.dumps(data) + "\n", encoding="utf-8")
            except OSError:
                pass

    def launch(self, argv, **popen_kw) -> subprocess.Popen:
        if psutil is None:
            raise RuntimeError("psutil is missing: the command cannot be guarded")
        env = dict(popen_kw.get("env") or os.environ)
        self._yield_file = self.temp / f"gpu_yield_{os.getpid()}_{time.time_ns()}.json"
        env["ZETHUS_GPU_YIELD_FILE"] = str(self._yield_file)
        popen_kw["env"] = env
        self._publish_state()
        if os.name == "nt":
            popen_kw["creationflags"] = popen_kw.get("creationflags", 0) | CREATE_SUSPENDED
            self.proc = subprocess.Popen(argv, **popen_kw)
            with self._mutex:
                try:
                    root = psutil.Process(self.proc.pid)
                    key = _key(root)
                    if key is not None:
                        self._held[key] = root                 # created suspended: one resume lets it run
                except psutil.Error:
                    pass
                self._paused_at, self._counted = time.monotonic(), False
        else:
            while busy_reason(self.temp, hold_for_core=self.hold_for_core) is not None:      # no portable start-held on POSIX: wait for a free queue, then start
                with self._mutex:
                    if self._paused_at is None:
                        self._paused_at, self._counted = time.monotonic(), True
                        self._pauses += 1
                        self._reasons.append(busy_reason(self.temp, hold_for_core=self.hold_for_core) or "busy")
                time.sleep(self.poll)
            with self._mutex:
                if self._paused_at is not None:
                    self._paused_s += time.monotonic() - self._paused_at
                    self._paused_at, self._counted = None, False
            self.proc = subprocess.Popen(argv, **popen_kw)
        self._tick()                                       # the first decision, before the command has done anything
        self._thread = threading.Thread(target=self._loop, name="gpu_yield", daemon=True)
        self._thread.start()
        return self.proc

    # -- the watcher -------------------------------------------------------------------------------------
    def _is_own(self, pid: int) -> bool:
        """Is `pid` the command or something it started (a walk up the parents of `pid`, a handful of lookups)."""
        if self.proc is None:
            return False
        if pid == self.proc.pid:
            return True
        try:
            return any(p.pid == self.proc.pid for p in psutil.Process(pid).parents())
        except psutil.Error:
            return False

    def _loop(self) -> None:
        while not self._stop.wait(self.poll):
            try:
                self._tick()
            except Exception as exc:                       # a watcher that dies leaves the tree frozen: say so and let go
                self.log(f"watcher error ({type(exc).__name__}: {exc}); releasing the command")
                with self._mutex:
                    self._end()
                return

    def _tick(self) -> None:
        with self._mutex:
            reason = busy_reason(self.temp, self._is_own, self.hold_for_core)
            if reason and self._paused_at is None:
                self._begin(reason)
            elif reason and not self._counted:             # the hold at launch met a busy queue: it is a pause from the launch on
                self._counted = True
                self._pauses += 1
                self._reasons.append(reason)
                self.log(f"holding the command: {reason}")
            elif not reason and self._paused_at is not None:
                self._end()
            if (self.max_wait is not None and not self._expired and self._paused_at is not None
                    and self.paused_total() > self.max_wait):
                self._expired = True
                self.log(f"the queue did not clear in {self.max_wait:.0f} s; stopping the command")
                self._kill()

    def _begin(self, reason: str) -> None:
        self._suspend_tree()
        self._paused_at, self._counted = time.monotonic(), True
        self._pauses += 1
        self._reasons.append(reason)
        self.log(f"paused: {reason}")
        self._publish_state()

    def _end(self) -> None:
        held, self._held = self._held, {}
        for proc in held.values():
            try:
                proc.resume()
            except psutil.Error:
                pass                                       # gone while it was held
        if self._paused_at is not None:
            took = time.monotonic() - self._paused_at
            if self._counted:
                self._paused_s += took
                self.log(f"resumed after {took:.1f} s")
            self._paused_at, self._counted = None, False
        self._publish_state()

    def _suspend_tree(self) -> None:
        """Suspend the root, then everything under it; look again until a pass finds nothing new (a child spawned meanwhile)."""
        if self.proc is None:
            return
        for _ in range(5):
            fresh = []
            for proc in _alive_tree(self.proc.pid):
                key = _key(proc)
                if key is not None and key not in self._held:
                    fresh.append((key, proc))
            if not fresh:
                return
            for key, proc in fresh:
                try:
                    proc.suspend()
                    self._held[key] = proc
                except psutil.Error:
                    pass

    def _kill(self) -> None:
        for proc in _alive_tree(self.proc.pid) if self.proc is not None else []:
            try:
                proc.kill()
            except psutil.Error:
                pass

    def kill(self) -> None:
        """End the command's whole process tree (a suspended process dies too)."""
        self._kill()

    # -- reading and ending ------------------------------------------------------------------------------
    def paused_total(self) -> float:
        """Seconds the command has spent held back by the queue so far (the pause in progress included)."""
        with self._mutex:
            live = (time.monotonic() - self._paused_at) if (self._paused_at is not None and self._counted) else 0.0
            return self._paused_s + live

    @property
    def expired(self) -> bool:
        return self._expired

    def finish(self) -> dict:
        """Stop watching and leave the tree running; the summary says what the guard did."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10)
        with self._mutex:
            self._end()
            res = {"pauses": self._pauses, "paused_s": round(self._paused_s, 2), "reasons": list(dict.fromkeys(self._reasons))[:5],
                    "expired": self._expired, "max_wait_s": self.max_wait, "poll_s": self.poll, "temp": str(self.temp)}
            if self._yield_file is not None:
                try:
                    self._yield_file.unlink(missing_ok=True)
                except OSError:
                    pass
            return res


# ------------------------------------------------------------------------------------------------- the library call
def run_held(argv, *, temp: Path, poll: float = DEFAULT_POLL_S, max_wait: float | None = DEFAULT_MAX_WAIT_S,
             timeout_s: float | None = None, log=None, hold_for_core: bool = False, **popen_kw) -> dict:
    """One command, held back while the GPU queue is busy, with its timeout counted in the seconds it was allowed to run.

    `land.py` runs every check through this and `run_probes.py` every probe. `argv` and `popen_kw` are `subprocess.Popen`'s (the
    caller says what the pipes are, and takes `text=True` and the rest with them); the command's whole process tree is suspended
    while a lease or a queued job exists. `timeout_s` is a budget of running seconds: the clock stops while the tree is held, so a
    check that waited ten minutes for a job is not timed out for it, and one that runs past its budget is killed all the same.
    A command that fails, times out or is stopped is an answer, not an exception:

        started                False when the command could not be started (`error` says why); the rest is then empty
        exit                   its exit code; EXIT_EXPIRED (124) when `max_wait` ran out; None when it timed out
        timed_out              it ran `timeout_s` seconds and its tree was killed
        expired                the queue stayed busy for `max_wait` seconds in all and its tree was killed
        stdout, stderr         what it wrote to the pipes the caller asked for (None for a stream that was not piped)
        seconds                seconds it ran: wall time minus the time it was held
        wall_s, paused_s, pauses, reasons    the whole time, the time held, how often, and why (the first few reasons)

    Whatever ends the call (an answer, an exception, a Ctrl-C) leaves no suspended process behind."""
    result: dict = {"started": False, "error": None, "exit": None, "timed_out": False, "expired": False, "stdout": None,
                    "stderr": None, "seconds": 0.0, "wall_s": 0.0, "paused_s": 0.0, "pauses": 0, "reasons": []}
    guard = Yielder(temp, poll=poll, max_wait=max_wait, log=log, hold_for_core=hold_for_core)
    t0 = time.monotonic()
    try:
        proc = guard.launch(argv, **popen_kw)
    except (OSError, RuntimeError, ValueError) as exc:
        guard.finish()
        what = argv if isinstance(argv, str) else (argv[0] if argv else "")     # Windows words a missing file without its name
        result["error"] = f"{str(what)[:120]}: {type(exc).__name__}: {exc}"
        result["wall_s"] = round(time.monotonic() - t0, 2)
        return result
    result["started"] = True
    try:
        finished = False
        while not finished:
            left = None if timeout_s is None else timeout_s - ((time.monotonic() - t0) - guard.paused_total())
            if left is not None and left <= 0:
                break
            try:
                result["stdout"], result["stderr"] = proc.communicate(timeout=guard.poll if left is None else min(left, guard.poll))
                finished = True
            except subprocess.TimeoutExpired:
                continue
        if not finished:                                   # out of running seconds: end the tree, then take what it wrote
            result["timed_out"] = True
            guard.kill()
            result["stdout"], result["stderr"] = proc.communicate()
    except BaseException:
        guard.kill()
        raise
    finally:
        summary = guard.finish()
    wall = time.monotonic() - t0
    result.update(pauses=summary["pauses"], paused_s=summary["paused_s"], reasons=summary["reasons"], expired=summary["expired"],
                  wall_s=round(wall, 2), seconds=round(max(0.0, wall - summary["paused_s"]), 2))
    if summary["expired"]:
        result["exit"] = EXIT_EXPIRED
    elif not result["timed_out"]:
        result["exit"] = proc.returncode
    return result


def yield_paused_seconds() -> float:
    """Return total seconds gpu_yield held this process tree (Z-406)."""
    sim = os.environ.get("ZETHUS_GPU_YIELD_SIMULATED_PAUSE_S")
    sim_val = float(sim) if sim else 0.0

    env_file = os.environ.get("ZETHUS_GPU_YIELD_FILE")
    if env_file:
        p = Path(env_file)
        if p.is_file():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                return float(data.get("paused_s", 0.0)) + sim_val
            except Exception:
                pass
    return sim_val


def run_command_excluding_yield(cmd: list[str], cwd: Path | str, timeout_s: float, **popen_kw) -> subprocess.CompletedProcess:
    """Run command with a timeout that excludes seconds held under gpu_yield (Z-406)."""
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
            paused = max(0.0, yield_paused_seconds() - p0)
            running_s = (time.monotonic() - t0) - paused
            if running_s > timeout_s:
                try:
                    proc.kill()
                except Exception:
                    pass
                stdout, stderr = proc.communicate()
                raise subprocess.TimeoutExpired(cmd, timeout_s, output=stdout, stderr=stderr)


# ------------------------------------------------------------------------------------------------- the command line
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="run a command, but never beside a GPU job (Z-228)", usage="%(prog)s [options] -- command [args ...]")
    ap.add_argument("--poll", type=float, default=DEFAULT_POLL_S, help="seconds between looks at the lease and the queue")
    ap.add_argument("--max-wait", type=float, default=DEFAULT_MAX_WAIT_S, help="stop the command (exit 124) once it has been held this many seconds in all")
    ap.add_argument("--temp", help="directory holding gpu.lock and gpu_jobs/ (default: Temp/ of the shared checkout, or $ZETHUS_GPU_TEMP)")
    ap.add_argument("--receipt", help="write the summary here as JSON (zethus.gpu-yield/1)")
    ap.add_argument("--quiet", action="store_true", help="print only the final line")
    ap.add_argument("command", nargs=argparse.REMAINDER)
    args = ap.parse_args(argv)
    cmd = list(args.command)
    if cmd[:1] == ["--"]:
        cmd = cmd[1:]
    if not cmd:
        ap.error("no command: python tools/ops/gpu_yield.py [options] -- <command> [args ...]")
    if psutil is None:
        print("[gpu_yield] psutil is not installed in this interpreter: the command cannot be guarded, so it was not run "
              "(pip install psutil, or run it without the wrapper and say so)", file=sys.stderr)
        return EXIT_ERROR

    def log(msg: str) -> None:
        if not args.quiet:
            print(f"[gpu_yield] {datetime.now().strftime('%H:%M:%S')} {msg}", file=sys.stderr, flush=True)

    temp = Path(args.temp) if args.temp else shared_temp()
    guard = Yielder(temp, poll=args.poll, max_wait=args.max_wait, log=log)
    started = time.monotonic()
    try:
        proc = guard.launch(cmd)
    except OSError as exc:
        print(f"[gpu_yield] could not start {cmd[0]}: {exc}", file=sys.stderr)
        return EXIT_ERROR
    try:
        code = proc.wait()
    except KeyboardInterrupt:
        guard._kill()
        code = 130
    summary = guard.finish()
    wall = time.monotonic() - started
    if args.receipt:
        payload = {"schema": SCHEMA, "command": cmd, "exit": code, "wall_s": round(wall, 2), **summary}
        Path(args.receipt).parent.mkdir(parents=True, exist_ok=True)
        Path(args.receipt).write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print(f"[gpu_yield] exit {code}; held {summary['pauses']} time(s), {summary['paused_s']:.1f} s of {wall:.1f} s"
          + (f" ({'; '.join(summary['reasons'])})" if summary["reasons"] else ""), file=sys.stderr)
    return EXIT_EXPIRED if summary["expired"] else code


if __name__ == "__main__":
    sys.exit(main())

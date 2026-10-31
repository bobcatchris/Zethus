#!/usr/bin/env python
"""CPU-only probe for tools/ops/gpu_yield.py (Z-228): the command that never runs beside a GPU job.

Every case drives the real command line (`gpu_yield.py --temp <fixture> -- <command>`) or the `Yielder` it is built on against a
fixture `Temp/` of its own (a `gpu.lock` and a `gpu_jobs/pending/` the probe writes). The real lease, the real queue and the card are
never touched. The wrapped command is a heartbeat writer, so "paused" is a measurement, not a log line: no heartbeat from any process
of the tree between the moment the marker appeared (plus the poll) and the moment it went away, and beats on both sides of that window.

Groups
  A  the decision: which lease and which queue count as a GPU job (live lease, stale lease, TTL, unreadable lease, a lease the command
     took itself, *.json only)
  B  the hold: a busy queue at launch means the command executes nothing; a job filed mid-run freezes the whole tree (children too)
     and a release resumes it; a free queue costs no poll interval; the exit code passes through
  C  the limits: --max-wait stops a command beside a lease nobody releases (exit 124, no orphan); a command that dies while held
     does not hang the wrapper; no psutil means exit 2 and the command did not run
  D  the plumbing: the receipt, the shared Temp/ found from a linked worktree, the library clock (`paused_total`) land.py subtracts
  E  the library call `run_held` that land.py and the sweep run every command through: the streams and the exit code come back, a hold
     does not use up the timeout (and a command past its running budget is still killed, children too), a hold that runs out, a command
     that cannot start, an exception in a held call leaves nothing frozen and no watcher, every call is its own guard, and
     `shared_temp(anchor)` names the queue of the repository being worked on

    python tools/ops/probe_gpu_yield.py [--keep] [--yield-py PATH] [--no-receipt] [--only ABCDE]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import stat
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
SCRATCH_BASE = ROOT / "Temp" / "qa_scratch" / "yield_probe"
YIELD_PY: Path = ROOT / "tools" / "ops" / "gpu_yield.py"

BEAT = '''\
import json, os, pathlib, subprocess, sys, time
path, tag, beats = sys.argv[1], sys.argv[2], int(sys.argv[3])
extra = sys.argv[4] if len(sys.argv) > 4 else ""
child = None
if extra == "spawn":
    child = subprocess.Popen([sys.executable, __file__, path, tag + "-child", str(beats)])
elif extra.startswith("childlease="):
    child = subprocess.Popen([sys.executable, __file__, path, tag + "-child", str(beats), "selflease=" + extra.split("=", 1)[1]])
lock = None
if extra.startswith("selflease="):
    lock = pathlib.Path(extra.split("=", 1)[1])
    lock.write_text(json.dumps({"agent": "probe-self", "task": "a lease the command took", "pid": os.getpid(),
                                "start": "2999-01-01T00:00:00+00:00", "ttl_minutes": 15}))
with open(path + "." + tag, "a", buffering=1) as fh:         # one file per tag: two processes appending to one file tear each other's lines on Windows
    for _ in range(beats):
        fh.write(f"{tag} {time.time():.3f}\\n")
        fh.flush()
        time.sleep(0.05)
if lock is not None and lock.exists():
    lock.unlink()
if child is not None:
    child.wait()
'''

results: list[dict] = []
NOTES: list[dict] = []


def check(cid: str, text: str, ok: bool, detail: str = "") -> bool:
    results.append({"id": cid, "text": text, "ok": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {cid} {text}" + (f"  ({detail})" if detail and not ok else ""))
    return bool(ok)


def holds(cid: str, text: str, fn) -> bool:
    """A guard so a mutant (or a bug) that makes a probe step raise is a FAIL, not an aborted probe."""
    try:
        return check(cid, text, bool(fn()))
    except Exception as exc:                                    # noqa: BLE001
        return check(cid, text, False, f"{type(exc).__name__}: {exc}")


def _rm(path: Path) -> None:
    def onerror(func, p, _exc):
        try:
            os.chmod(p, stat.S_IWRITE)
            func(p)
        except OSError:
            pass
    shutil.rmtree(path, onerror=onerror)


def wait_for(pred, timeout: float = 20.0, step: float = 0.05) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(step)
    return bool(pred())


# ------------------------------------------------------------------------------------------------- the fixture
class Fixture:
    """A Temp/ of its own (gpu.lock, gpu_jobs/pending/), a heartbeat file and the command that writes it."""

    def __init__(self, base: Path, name: str):
        self.dir = base / name
        self.temp = self.dir / "Temp"
        self.lock = self.temp / "gpu.lock"
        self.pending = self.temp / "gpu_jobs" / "pending"
        self.pending.mkdir(parents=True)
        self.hb = self.dir / "beats.txt"
        self.receipt = self.dir / "yield.json"
        self.beat_py = self.dir / "beat.py"
        self.beat_py.write_text(BEAT, encoding="utf-8")

    # -- the markers
    def put_lease(self, pid: int | None = None, *, ttl_minutes: float | None = 15, start: str | None = None, task: str = "probe job") -> None:
        data: dict = {"agent": "gpu-daemon", "task": task}
        if pid is not None:
            data["pid"] = pid
        if ttl_minutes is not None:
            data["ttl_minutes"] = ttl_minutes
        data["start"] = start or datetime.now(timezone.utc).isoformat(timespec="seconds")
        self.lock.write_text(json.dumps(data), encoding="utf-8")

    def drop_lease(self) -> None:
        self.lock.unlink(missing_ok=True)

    def queue_job(self, name: str = "job1") -> None:
        (self.pending / f"{name}.json").write_text("{}", encoding="utf-8")

    def clear_queue(self) -> None:
        for f in self.pending.glob("*"):
            f.unlink()

    # -- the command
    def argv(self, command: list[str], *, poll: float = 0.2, max_wait: float | None = None, extra: list[str] | None = None) -> list[str]:
        out = [sys.executable, str(YIELD_PY), "--temp", str(self.temp), "--poll", str(poll), "--receipt", str(self.receipt)]
        if max_wait is not None:
            out += ["--max-wait", str(max_wait)]
        return out + (extra or []) + ["--"] + command

    def beat_command(self, tag: str, beats: int, extra: str = "") -> list[str]:
        return [sys.executable, str(self.beat_py), str(self.hb), tag, str(beats)] + ([extra] if extra else [])

    def start(self, command: list[str], **kw) -> subprocess.Popen:
        return subprocess.Popen(self.argv(command, **kw), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                encoding="utf-8", errors="replace")

    def beats(self) -> list[tuple[str, float]]:
        out = []
        for part in sorted(self.dir.glob(self.hb.name + ".*")):             # beats.txt.<tag>, one file per writer (see BEAT)
            for line in part.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.split()
                if len(parts) == 2:
                    try:
                        out.append((parts[0], float(parts[1])))
                    except ValueError:
                        pass
        return out

    def summary(self) -> dict:
        return json.loads(self.receipt.read_text(encoding="utf-8")) if self.receipt.exists() else {}


def kill_tree(pid: int) -> None:
    subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)


def finish(proc: subprocess.Popen, timeout: float = 30.0) -> tuple[int, str]:
    """The exit code and stderr of a wrapper, or -999 when it hung. A hung wrapper is ended with everything it holds: a command it
    froze keeps the wrapper's pipes open, so killing only the wrapper and reading on would wait for the frozen command for ever."""
    try:
        _out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        kill_tree(proc.pid)
        try:
            _out, err = proc.communicate(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            err = ""
        return -999, err
    return proc.returncode, err


def run_wrapped(argv: list[str], timeout: float = 30.0, env: dict | None = None) -> subprocess.CompletedProcess:
    """subprocess.run with a bound. A guard that never resumes the command it froze would leave an unbounded run waiting for ever
    (the probe hung at B2 under the never-resumes mutant, Y10); a wrapper that hangs is ended with its tree and reported as -999."""
    proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    code, out, err = None, "", ""
    try:
        out, err = proc.communicate(timeout=timeout)
        code = proc.returncode
    except subprocess.TimeoutExpired:
        kill_tree(proc.pid)
        code = -999
        try:
            out, err = proc.communicate(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
    return subprocess.CompletedProcess(argv, code, out or "", err or "")


def wrapper_done(proc: subprocess.Popen, timeout: float = 30.0) -> int:
    """The exit code the moment the wrapper itself has ended (-999 if it did not), without waiting for the pipes: a child the wrapper
    failed to stop keeps them open, and reading to the end would hand it the time to finish on its own before anything looks."""
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        kill_tree(proc.pid)
        return -999
    return proc.returncode


def tags(bs: list[tuple[str, float]]) -> set[str]:
    return {t for t, _ in bs}


def none_between(bs: list[tuple[str, float]], lo: float, hi: float) -> bool:
    return not [1 for _, ts in bs if lo < ts < hi]


def some_before(bs, tag: str, t: float) -> bool:
    return any(x == tag and ts < t for x, ts in bs)


def some_after(bs, tag: str, t: float) -> bool:
    return any(x == tag and ts > t for x, ts in bs)


def load_yield(path: Path):
    spec = importlib.util.spec_from_file_location("gpu_yield_under_probe", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["gpu_yield_under_probe"] = mod
    spec.loader.exec_module(mod)
    return mod


def dead_pid() -> int:
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


def beat_processes_alive(fx: Fixture) -> list[int]:
    import psutil
    alive = []
    for p in psutil.process_iter(["pid", "cmdline"]):
        try:
            if str(fx.beat_py) in " ".join(p.info["cmdline"] or []):
                alive.append(p.info["pid"])
        except psutil.Error:
            pass
    return alive


# ------------------------------------------------------------------------------------------------- A: the decision
def group_a(base: Path, mod) -> None:
    fx = Fixture(base, "decide")
    me = os.getpid()
    busy = lambda **kw: mod.busy_reason(fx.temp, **kw)       # noqa: E731

    holds("A1", "nothing in Temp/: the queue is free", lambda: busy() is None)
    fx.put_lease(me, task="Z-153 supervisor_run_9")
    holds("A2", "a lease whose holder is alive counts, and the reason names who and what",
          lambda: (r := busy()) is not None and "lease held by gpu-daemon" in r and "supervisor_run_9" in r)
    fx.put_lease(dead_pid())
    holds("A3", "a lease whose holder is gone is stale, not a job (the rule gpu_lease.py uses)", lambda: busy() is None)
    fx.put_lease(None, ttl_minutes=15, start=(datetime.now(timezone.utc) - timedelta(hours=2)).isoformat(timespec="seconds"))
    holds("A4", "a lease without a pid past its TTL is stale", lambda: busy() is None)
    fx.put_lease(None, ttl_minutes=15)
    holds("A5", "a lease without a pid inside its TTL counts", lambda: busy() is not None)
    fx.lock.write_text("{not json", encoding="utf-8")
    holds("A6", "a lease that cannot be read counts (the conservative reading while the daemon is writing it)", lambda: busy() is not None)
    fx.put_lease(me)
    holds("A7", "a lease the command (or a child of it) took is its own and pauses nothing", lambda: busy(is_own=lambda pid: pid == me) is None)
    fx.drop_lease()
    (fx.pending / "scratch.tmp").write_text("x", encoding="utf-8")
    holds("A8", "only *.json in pending/ is a job (the daemon globs the same)", lambda: busy() is None)
    fx.queue_job("job_a")
    holds("A9", "a queued job counts and is named", lambda: (r := busy()) is not None and "job queued: job_a" in r)
    fx.queue_job("job_b")
    holds("A10", "several jobs are counted in one reason", lambda: "and 1 more" in (busy() or ""))
    fx.clear_queue()
    holds("A11", "the queue empty again: free", lambda: busy() is None)


# ------------------------------------------------------------------------------------------------- B: the hold
def group_b(base: Path) -> None:
    # B1: a free queue costs nothing, the exit code passes through, no first-poll delay
    fx = Fixture(base, "free")
    t0 = time.monotonic()
    proc = fx.start(fx.beat_command("solo", 20), poll=5.0)          # a 5 s poll must not delay the first instruction
    code, err = finish(proc)
    took = time.monotonic() - t0
    s = fx.summary()
    holds("B1", "a free queue: the command runs at once (the first decision is not a poll away), 20 beats, exit 0, never held",
          lambda: code == 0 and len([1 for t, _ in fx.beats() if t == "solo"]) == 20 and took < 4.5
          and s["pauses"] == 0 and s["paused_s"] == 0 and s["exit"] == 0)
    proc = run_wrapped(fx.argv([sys.executable, "-c", "import sys; sys.exit(7)"]))
    holds("B2", "the exit code of the command is the exit code of the wrapper", lambda: proc.returncode == 7)

    # B3: a busy queue at launch: the command executes nothing until it clears
    fx = Fixture(base, "hold_at_launch")
    fx.put_lease(os.getpid())
    proc = fx.start(fx.beat_command("held", 20), poll=0.2)
    time.sleep(2.5)
    nothing_ran = not fx.beats()
    t_off = time.time()
    fx.drop_lease()
    code, err = finish(proc)
    s = fx.summary()
    bs = fx.beats()
    holds("B3", "a lease at launch: not one heartbeat for 2.5 s, then the command runs to the end once the lease is gone",
          lambda: nothing_ran and code == 0 and len(bs) == 20 and min(ts for _, ts in bs) > t_off - 0.1)
    holds("B4", "the pause is counted from the launch: 1 pause, at least 2 s, the reason names the lease, and the wrapper said so",
          lambda: s["pauses"] == 1 and s["paused_s"] >= 2.0 and any("lease held" in r for r in s["reasons"])
          and "holding the command" in err and "resumed after" in err)

    # B5: a job filed in the middle of a run freezes the whole tree, a release resumes it
    fx = Fixture(base, "midrun_tree")
    proc = fx.start(fx.beat_command("parent", 200, "spawn"), poll=0.2)       # 10 s of beats from the parent and a child
    ready = wait_for(lambda: {"parent", "parent-child"} <= tags(fx.beats()) and len(fx.beats()) >= 12)
    t_on = time.time()
    fx.queue_job("job1")
    time.sleep(1.2)                                                 # the poll plus the tree walk, with slack
    t_lo = time.time()
    time.sleep(3.0)
    t_hi = time.time()
    fx.clear_queue()
    t_off = time.time()
    code, err = finish(proc)
    bs = fx.beats()
    s = fx.summary()
    holds("B5", "a job filed mid-run: neither the command nor its child beats for 3 s; both beat before and after",
          lambda: ready and none_between(bs, t_lo, t_hi)
          and all(some_before(bs, t, t_on) and some_after(bs, t, t_off + 0.2) for t in ("parent", "parent-child")))
    holds("B6", "the command finishes after the release (all 200 beats of both), exit 0, one pause of about 4 s that names the job",
          lambda: code == 0 and len([1 for t, _ in bs if t == "parent"]) == 200 and len([1 for t, _ in bs if t == "parent-child"]) == 200
          and s["pauses"] == 1 and 3.0 <= s["paused_s"] <= 8.0 and any("job queued: job1" in r for r in s["reasons"]))

    # B7: a second pause in the same run (the guard re-arms)
    fx = Fixture(base, "two_pauses")
    proc = fx.start(fx.beat_command("again", 240), poll=0.2)
    wait_for(lambda: len(fx.beats()) >= 8)
    fx.queue_job("first")
    time.sleep(1.5)
    fx.clear_queue()
    wait_for(lambda: len(fx.beats()) >= 40)
    fx.put_lease(os.getpid())
    time.sleep(1.5)
    t_lo = time.time()
    time.sleep(1.5)
    t_hi = time.time()
    fx.drop_lease()
    code, err = finish(proc)
    s = fx.summary()
    holds("B7", "a job, a release, then a lease: two separate pauses, the second also freezes the command, the run still ends clean",
          lambda: code == 0 and s["pauses"] == 2 and none_between(fx.beats(), t_lo, t_hi) and len(fx.beats()) == 240)

    # B8: a stale lease mid-run pauses nothing
    fx = Fixture(base, "stale_midrun")
    proc = fx.start(fx.beat_command("steady", 100), poll=0.2)
    wait_for(lambda: len(fx.beats()) >= 6)
    fx.put_lease(dead_pid())
    code, err = finish(proc)
    bs = [ts for _, ts in fx.beats()]
    gaps = [b - a for a, b in zip(bs, bs[1:])]
    holds("B8", "a stale lease appearing mid-run pauses nothing: 100 beats, no gap over 1 s, no pause counted",
          lambda: code == 0 and len(bs) == 100 and max(gaps) < 1.0 and fx.summary()["pauses"] == 0)

    # B9: the lease the command took itself is its own (its child's too)
    for cid, extra, who in (("B9", "selflease=", "the command"), ("B10", "childlease=", "a child of the command")):
        fx = Fixture(base, f"own_lease_{cid}")
        proc = fx.start(fx.beat_command("owner", 100, extra + str(fx.lock)), poll=0.2)
        code, err = finish(proc)
        bs = [ts for t, ts in fx.beats() if t == "owner"]
        gaps = [b - a for a, b in zip(bs, bs[1:])]
        holds(cid, f"a lease taken by {who} does not pause it (no deadlock on its own lease): 100 beats, no gap over 1 s, no pause",
              lambda: code == 0 and len(bs) == 100 and max(gaps) < 1.0 and fx.summary()["pauses"] == 0)


# ------------------------------------------------------------------------------------------------- C: the limits
def group_c(base: Path) -> None:
    # C1: --max-wait at launch
    fx = Fixture(base, "expire_at_launch")
    fx.put_lease(os.getpid())
    t0 = time.monotonic()
    proc = fx.start(fx.beat_command("never", 20), poll=0.2, max_wait=2.0)
    code, err = finish(proc, timeout=30)
    took = time.monotonic() - t0
    s = fx.summary()
    holds("C1", "a lease nobody releases: --max-wait 2 ends the run (exit 124), the receipt says expired, the command never ran",
          lambda: code == 124 and s["expired"] is True and not fx.beats() and took < 15)
    holds("C2", "no process of the command is left behind", lambda: wait_for(lambda: not beat_processes_alive(fx), timeout=5))

    # C3: --max-wait mid-run, with a child
    fx = Fixture(base, "expire_midrun")
    proc = fx.start(fx.beat_command("doomed", 400, "spawn"), poll=0.2, max_wait=2.0)
    wait_for(lambda: {"doomed", "doomed-child"} <= tags(fx.beats()) and len(fx.beats()) >= 10)
    fx.put_lease(os.getpid())
    code = wrapper_done(proc, timeout=30)                           # looked at the moment the wrapper is gone: a child left running must still be there
    time.sleep(0.5)
    alive = beat_processes_alive(fx)
    n1 = len(fx.beats())
    time.sleep(1.0)
    holds("C3", "a lease filed mid-run and never released: exit 124, parent AND child are stopped (no orphan, no more beats)",
          lambda: code == 124 and fx.summary()["expired"] is True and not alive and not beat_processes_alive(fx) and len(fx.beats()) == n1 and n1 < 800)
    for pid in beat_processes_alive(fx):                            # a failing run leaves nothing behind
        kill_tree(pid)
    finish(proc, timeout=15)
    fx.drop_lease()

    # C4: the command dies while held (killed from outside): the wrapper does not hang
    fx = Fixture(base, "dies_held")
    fx.put_lease(os.getpid())
    proc = fx.start(fx.beat_command("victim", 20), poll=0.2)
    time.sleep(1.5)
    for pid in beat_processes_alive(fx):
        try:
            import psutil
            psutil.Process(pid).kill()
        except Exception:                                           # noqa: BLE001
            pass
    t0 = time.monotonic()
    code, err = finish(proc, timeout=20)
    holds("C4", "the command killed while held: the wrapper returns within seconds (not -999 = hung), with the command's failure and no traceback",
          lambda: code not in (0, -999) and "Traceback" not in err and time.monotonic() - t0 < 15)
    fx.drop_lease()

    # C5: no psutil: refuse, do not run unguarded
    fx = Fixture(base, "no_psutil")
    stub = base / "stub_no_psutil"
    stub.mkdir(exist_ok=True)
    (stub / "psutil.py").write_text("raise ImportError('blocked by the probe')\n", encoding="utf-8")
    marker = fx.dir / "ran.txt"
    env = dict(os.environ, PYTHONPATH=str(stub))
    proc = run_wrapped(fx.argv([sys.executable, "-c", f"open(r'{marker}', 'w').write('ran')"]), env=env)
    holds("C5", "without psutil: exit 2, the stderr says why, and the command did not run (never silently unguarded)",
          lambda: proc.returncode == 2 and "psutil" in proc.stderr and not marker.exists())

    # C6: a command that does not exist
    fx = Fixture(base, "no_such_command")
    proc = run_wrapped(fx.argv(["definitely-not-a-command-z228"]))
    holds("C6", "a command that cannot start: exit 2 with its name in the message (not a traceback)",
          lambda: proc.returncode == 2 and "definitely-not-a-command-z228" in proc.stderr and "Traceback" not in proc.stderr)


# ------------------------------------------------------------------------------------------------- D: the plumbing
def group_d(base: Path, mod) -> None:
    # D1: the receipt
    fx = Fixture(base, "receipt")
    fx.put_lease(os.getpid())
    proc = fx.start(fx.beat_command("r", 10), poll=0.2)
    time.sleep(1.2)
    fx.drop_lease()
    code, err = finish(proc)
    s = fx.summary()
    want = {"schema", "command", "exit", "wall_s", "pauses", "paused_s", "reasons", "expired", "max_wait_s", "poll_s", "temp"}
    holds("D1", "the receipt is zethus.gpu-yield/1 with the command, the exit, the wall seconds, the pauses and the reasons",
          lambda: want <= set(s) and s["schema"] == "zethus.gpu-yield/1" and s["exit"] == 0 and s["command"][3] == "r"
          and s["temp"] == str(fx.temp))
    holds("D2", "the last stderr line sums it up: exit code, how often, how many seconds",
          lambda: err.strip().splitlines()[-1].startswith("[gpu_yield] exit 0; held 1 time(s)"))

    # D3: the shared Temp/ is found from a linked worktree (lane worktrees keep an empty Temp/ of their own)
    repo = base / "shared_repo"
    repo.mkdir()
    env = dict(os.environ, GIT_AUTHOR_NAME="probe", GIT_AUTHOR_EMAIL="p@example.invalid", GIT_COMMITTER_NAME="probe",
               GIT_COMMITTER_EMAIL="p@example.invalid")
    env.pop("ZETHUS_GPU_TEMP", None)
    for args in (["init", "-q", "-b", "main"], ["commit", "-q", "--allow-empty", "-m", "root"],
                 ["worktree", "add", "-q", "-b", "lane", str(base / "lane_wt")]):
        subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, env=env)
    (base / "lane_wt" / "tools" / "ops").mkdir(parents=True)
    shutil.copy(YIELD_PY, base / "lane_wt" / "tools" / "ops" / "gpu_yield.py")
    out = subprocess.run([sys.executable, "-c", "import sys; sys.path.insert(0, 'tools/ops'); import gpu_yield; print(gpu_yield.shared_temp())"],
                         cwd=str(base / "lane_wt"), capture_output=True, text=True, env=env).stdout.strip()
    holds("D3", "from a linked worktree the queue is the SHARED checkout's Temp/, not the worktree's own",
          lambda: Path(out).resolve() == (repo / "Temp").resolve())
    env["ZETHUS_GPU_TEMP"] = str(base / "elsewhere")
    out = subprocess.run([sys.executable, "-c", "import sys; sys.path.insert(0, 'tools/ops'); import gpu_yield; print(gpu_yield.shared_temp())"],
                         cwd=str(base / "lane_wt"), capture_output=True, text=True, env=env).stdout.strip()
    holds("D4", "$ZETHUS_GPU_TEMP overrides it (tests, a second machine layout)", lambda: Path(out) == base / "elsewhere")

    # D5: the library clock land.py subtracts from its timeouts: grows while held, stops growing after
    fx = Fixture(base, "clock")
    fx.put_lease(os.getpid())
    y = mod.Yielder(fx.temp, poll=0.1, max_wait=60.0)
    proc = y.launch(fx.beat_command("c", 30), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1.5)
    during = y.paused_total()
    fx.drop_lease()
    proc.wait(timeout=60)
    summary = y.finish()
    after = y.paused_total()
    time.sleep(0.3)
    holds("D5", "paused_total() grows while the command is held (about 1.5 s after 1.5 s), is the summary's figure at the end and then stands still",
          lambda: 1.0 <= during <= 3.0 and summary["pauses"] == 1 and abs(after - summary["paused_s"]) < 0.05
          and y.paused_total() == after)

    # D6: finish() while the queue is still busy lets the command go (a caller that is done with the guard must not leave its tree frozen)
    fx = Fixture(base, "finish_held")
    fx.put_lease(os.getpid())
    y = mod.Yielder(fx.temp, poll=0.1, max_wait=60.0)
    proc = y.launch(fx.beat_command("f", 30), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1.0)
    held_nothing_ran = not fx.beats()
    summary = y.finish()                                            # the lease is still there
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        proc.kill()
    fx.drop_lease()
    holds("D6", "finish() while the queue is still busy leaves nothing suspended: the command held until then runs to its 30 beats, exit 0, one pause counted",
          lambda: held_nothing_ran and proc.returncode == 0 and len([1 for t, _ in fx.beats() if t == "f"]) == 30 and summary["pauses"] == 1)


# ------------------------------------------------------------------------------------------------- E: the library call land.py and the sweep run through
def group_e(base: Path, mod) -> None:
    pipes = dict(stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    # E1, E2: a free queue costs nothing; the streams and the exit code come back as asked
    fx = Fixture(base, "held_free")
    out = mod.run_held([sys.executable, "-c", "import sys; print('out-line'); print('err-line', file=sys.stderr); sys.exit(5)"],
                       temp=fx.temp, poll=0.2, **pipes)
    holds("E1", "a free queue: the command runs, its exit code and both streams come back, and nothing was held",
          lambda: out["started"] and out["exit"] == 5 and "out-line" in out["stdout"] and "err-line" in out["stderr"]
          and out["pauses"] == 0 and out["paused_s"] == 0 and not out["timed_out"] and not out["expired"] and out["reasons"] == [])
    out = mod.run_held([sys.executable, "-c", "import sys; print('merged'); print('also', file=sys.stderr)"], temp=fx.temp, poll=0.2,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    holds("E2", "stderr=STDOUT merges the streams (what land.py asks for) and `stderr` comes back None",
          lambda: "merged" in out["stdout"] and "also" in out["stdout"] and out["stderr"] is None and out["exit"] == 0)

    # E3: a hold does not use up the timeout
    fx = Fixture(base, "held_clock")
    fx.put_lease(os.getpid())
    box: dict = {}
    worker = threading.Thread(target=lambda: box.update(r=mod.run_held(fx.beat_command("clock", 40), temp=fx.temp, poll=0.1, timeout_s=3.0,
                                                                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)), daemon=True)
    worker.start()
    time.sleep(5.0)                                                 # longer than the whole budget, all of it spent held
    fx.drop_lease()
    worker.join(30)
    r = box.get("r") or {}
    holds("E3", "5 s held against a 3 s timeout: the command still ran its 2 s (40 beats) and finished, exit 0, not timed out",
          lambda: r.get("exit") == 0 and not r.get("timed_out") and len([1 for t, _ in fx.beats() if t == "clock"]) == 40)
    holds("E4", "`seconds` is the running time and leaves the hold out: wall over 5 s, held over 4 s, ran under 3 s",
          lambda: r["wall_s"] > 5.0 and r["paused_s"] >= 4.0 and r["seconds"] < 3.0 and r["pauses"] == 1)

    # E5: a command that runs past its budget is still killed, children included
    fx = Fixture(base, "held_timeout")
    t0 = time.monotonic()
    r = mod.run_held(fx.beat_command("slow", 600, "spawn"), temp=fx.temp, poll=0.1, timeout_s=2.0,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    took = time.monotonic() - t0
    time.sleep(0.5)
    n1 = len(fx.beats())
    time.sleep(0.6)
    holds("E5", "past its running budget (no hold at all): timed_out, exit None, the whole tree killed (no more beats), back in about 2 s",
          lambda: r["timed_out"] and r["exit"] is None and not r["expired"] and r["pauses"] == 0 and took < 8.0
          and len(fx.beats()) == n1 and not beat_processes_alive(fx))

    # E6: a hold that runs out
    fx = Fixture(base, "held_expired")
    fx.put_lease(os.getpid())
    box = {}
    worker = threading.Thread(target=lambda: box.update(r=mod.run_held(fx.beat_command("never", 20), temp=fx.temp, poll=0.1, max_wait=1.5,
                                                                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)), daemon=True)
    worker.start()
    worker.join(20)                                                 # a hold that never ends is a failed check, not a hung probe
    r = box.get("r") or {}
    holds("E6", "a lease nobody releases: expired, exit 124, the command never ran, and the answer is a dict (nothing was raised)",
          lambda: r.get("started") and r.get("expired") and r.get("exit") == 124 and not fx.beats() and r.get("paused_s", 0) >= 1.4
          and any("lease held" in x for x in r.get("reasons", [])))
    fx.drop_lease()

    worker.join(10)                                                 # the lease is gone: a hold that outlived its check ends now

    # E7: a command that cannot start
    fx = Fixture(base, "held_unstartable")
    holds("E7", "a command that cannot start: started False, the name in `error`, exit None, nothing raised",
          lambda: (r := mod.run_held(["definitely-not-a-command-z228"], temp=fx.temp, poll=0.1, **pipes))["started"] is False
          and "definitely-not-a-command-z228" in (r["error"] or "") and r["exit"] is None
          and not any(t.name == "gpu_yield" for t in threading.enumerate()))

    # E8: whatever ends the call leaves nothing suspended and no watcher behind
    fx = Fixture(base, "held_raises")
    fx.put_lease(os.getpid())                                       # the command is created held and has not run an instruction
    raised = None
    try:
        mod.run_held(fx.beat_command("raised", 20), temp=fx.temp, poll=0.1, timeout_s="soon", stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except BaseException as exc:                                    # noqa: BLE001
        raised = exc
    time.sleep(0.5)
    holds("E8", "an exception in the middle of a held call (here a bad timeout): it propagates, the held command is killed (not left frozen) and the watcher is gone",
          lambda: isinstance(raised, TypeError) and not beat_processes_alive(fx)
          and not any(t.name == "gpu_yield" for t in threading.enumerate()))
    fx.drop_lease()

    # E9: every call is its own guard
    fx = Fixture(base, "held_twice")
    fx.put_lease(os.getpid())
    box = {}
    worker = threading.Thread(target=lambda: box.update(first=mod.run_held([sys.executable, "-c", "pass"], temp=fx.temp, poll=0.1, **pipes)), daemon=True)
    worker.start()
    time.sleep(1.2)
    fx.drop_lease()
    worker.join(30)
    second = mod.run_held([sys.executable, "-c", "pass"], temp=fx.temp, poll=0.1, **pipes)
    holds("E9", "two calls: the first was held once (over 1 s, the lease named), the second, with the queue free, was held not at all and names no reason (no state carries over)",
          lambda: box["first"]["pauses"] == 1 and box["first"]["paused_s"] >= 1.0 and any("lease held" in x for x in box["first"]["reasons"])
          and second["pauses"] == 0 and second["paused_s"] == 0 and second["reasons"] == [])

    # E10: the queue of the repository being worked on, not the one this file sits in
    repo = base / "anchor_repo"
    (repo / "sub").mkdir(parents=True)
    env = dict(os.environ, GIT_AUTHOR_NAME="probe", GIT_AUTHOR_EMAIL="p@example.invalid", GIT_COMMITTER_NAME="probe", GIT_COMMITTER_EMAIL="p@example.invalid")
    for args in (["init", "-q", "-b", "main"], ["commit", "-q", "--allow-empty", "-m", "root"], ["worktree", "add", "-q", "-b", "lane", str(base / "anchor_lane")]):
        subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, env=env)
    saved = os.environ.pop("ZETHUS_GPU_TEMP", None)
    try:
        got_repo, got_sub, got_lane = mod.shared_temp(repo), mod.shared_temp(repo / "sub"), mod.shared_temp(base / "anchor_lane")
        own = mod.shared_temp()
    finally:
        if saved is not None:
            os.environ["ZETHUS_GPU_TEMP"] = saved
    want = (repo / "Temp").resolve()
    holds("E10", "shared_temp(anchor) is the Temp/ of the repository the anchor belongs to: its root, a folder inside it, a linked worktree of it; and not the one this file sits in",
          lambda: got_repo.resolve() == want and got_sub.resolve() == want and got_lane.resolve() == want and own.resolve() != want)


def main() -> int:
    global YIELD_PY
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", action="store_true", help="keep the scratch directory")
    ap.add_argument("--yield-py", default=None, help="run against this copy of gpu_yield.py (the mutation harness)")
    ap.add_argument("--no-receipt", action="store_true")
    ap.add_argument("--only", default="", help="run only these groups, e.g. AB")
    args = ap.parse_args()
    if args.yield_py:
        YIELD_PY = Path(args.yield_py).resolve()
    try:
        import psutil  # noqa: F401
    except ImportError:
        print("psutil is needed to run this probe")
        return 2
    started = time.monotonic()
    base = SCRATCH_BASE / time.strftime("%Y%m%d-%H%M%S") / f"p{os.getpid()}"
    base.mkdir(parents=True)
    mod = load_yield(YIELD_PY)
    only = set(args.only.upper())
    for tag, fn in (("A", lambda: group_a(base, mod)), ("B", lambda: group_b(base)), ("C", lambda: group_c(base)),
                    ("D", lambda: group_d(base, mod)), ("E", lambda: group_e(base, mod))):
        if only and tag not in only:
            continue
        try:
            fn()
        except Exception as exc:                                  # noqa: BLE001
            check(f"{tag}-setup", f"group {tag} ran to the end", False, f"{type(exc).__name__}: {exc}")
    passed = sum(1 for r in results if r["ok"])
    failed = [r["id"] for r in results if not r["ok"]]
    print(f"\n{passed} PASS / {len(failed)} FAIL  ({time.monotonic() - started:.0f} s)  gpu_yield.py={YIELD_PY}")
    if failed:
        print("failed:", ", ".join(failed))
    if not args.no_receipt:
        out = ROOT / "outputs" / "receipts"
        out.mkdir(parents=True, exist_ok=True)
        try:
            rev = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True).strip()
        except Exception:                                         # noqa: BLE001
            rev = "unknown"
        path = out / f"{time.strftime('%Y%m%d-%H%M%S')}_gpu_yield_probe.json"
        path.write_text(json.dumps({"probe": "tools/ops/probe_gpu_yield.py", "task": "Z-228", "tree": rev,
                                    "yield_py": str(YIELD_PY), "seconds": round(time.monotonic() - started, 1),
                                    "passed": passed, "failed": len(failed), "results": results, "notes": NOTES}, indent=2) + "\n",
                        encoding="utf-8")
        print("receipt:", path)
    if not failed and not args.keep:
        _rm(base)
    else:
        print("scratch kept:", base)
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())

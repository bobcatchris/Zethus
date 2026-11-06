"""CPU probe (hygiene only): Z-649 endpoint half (b), the whole-engine release, with Argon msg-462's F1 to F9.

No GPU, no native core, no worker process, no named pipe, no PowerShell, no real lease, and no write to the live launcher's
state file: the process facts, the stop, the respawn and the launcher record are patched or pointed at a scratch folder. The
one real-module check that reaches the gateway (the TestClient at the end) patches every core step to "not running" first.

  A  the order: precheck, stop, reset the route cache, respawn, reset again, settle, unload the worker, sample the new core
  B  the status matrix: unloaded is True only when the worker acked and the core is not running or was respawned; an unacked
     worker is "unload_pending" with null; a core left running is "partial" with null; no worker and no core is "no_worker"
  C  the settle is real: the worker is not unloaded until the settle has elapsed after the respawn
  D  the lease: no stack lease, no start; read from the owner-studio entry with a live pid only
  E  the respawn: the child gets ZETHUS_GPU_LEASE_HELD=1 alone; cwd is the running tree's root; the registry is rewritten to
     the new pid before the handshake; a handshake timeout is "handshake_timeout" with that pid, not killed, not retried
  F  the stop: by the registry pid; an unreachable core is not killed
  F1 a refusing precheck sends no stop (the core is left running, with its reason)
  F2 two zethus-core.exe processes, or one that is not the registry pid, refuse
  F3 the route's capabilities cache is reset after the stop and after the respawn
  F4 admissions (generate, enhance, upscale) refuse with 409 while an unload holds the gate; a second unload refuses
  F5 the blocking steps run off the event loop (a ticker keeps running during a blocking stop)
  F6 the figure is read by the core's own pid, uncached: a stale pid is not reported; no counter instance is None, not zero
  F7 the registry, the state files and the binary are read from the running tree's root; the pipe base must be this gateway's
  F8 the launcher's state file that recorded the old core now names the new pid; another stack's file is untouched
  F9 the handshake timeout writes the registry for the pid it started; nothing is killed by name
  G  the gateway imports leave torch and rocm_pacing out of sys.modules (a subprocess)
  H  static: core_process has no kill or stop-by-name path, no torch import; the stop precedes the respawn; manual_unload sets
     no literal unloaded True, refuses a running job and a second unload before the release call, waits 5 s for the ack, and
     clears its claim in finally; the three admissions test the claim
  I  the endpoint, through a TestClient on the real app with every core step patched: the admission 409s, the unload 409s, the
     no-worker answer, and the claim cleared afterwards
  N4 (msg-467) psutil unimportable: the three process facts raise ProcessFactsUnavailable; the precheck, the stop and the
     respawn refuse; no stop, no revival, no respawn is sent; unloaded is never True
  J  mutants: each seeded defect is applied to a copy of the code and must be caught by the check that judges it

    python tools/ops/probe_unload_engine.py
"""
from __future__ import annotations

import ast
import asyncio
import json
import os
import re
import subprocess
import sys
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
sys.path.insert(0, str(BACKEND))

from app import config                                       # noqa: E402
from app.engine.ipc import core_process as CP                # noqa: E402
from app.engine.ipc import routing as RT                     # noqa: E402

CP_PATH = BACKEND / "app" / "engine" / "ipc" / "core_process.py"
MAIN_PATH = BACKEND / "app" / "main.py"
P = CP.P
BASE = config.WORKSPACE_ROOT / "Temp" / "z649_unload_probe"
BASE.mkdir(parents=True, exist_ok=True)
_ids = iter(range(100_000))


def scratch_dir(tag: str) -> Path:
    """A fresh directory for one check: keyed by this process and a counter, so a rerun never reuses a previous tree."""
    d = BASE / f"{tag}_{os.getpid()}_{next(_ids)}"
    d.mkdir(parents=True, exist_ok=False)
    return d


class Patch:
    """Set attributes on a module or an object for the body of a with-block, and put them back."""

    def __init__(self, obj, **attrs):
        self.obj, self.attrs, self.saved = obj, attrs, {}

    def __enter__(self):
        for k, v in self.attrs.items():
            self.saved[k] = getattr(self.obj, k)
            setattr(self.obj, k, v)
        return self

    def __exit__(self, *exc):
        for k, v in self.saved.items():
            setattr(self.obj, k, v)
        return False


class EnvGuard:
    KEYS = ("ZETHUS_GPU_LEASE_HELD",)

    def __enter__(self):
        self.before = {k: os.environ.get(k) for k in self.KEYS}
        return self

    def unchanged(self) -> bool:
        return all(os.environ.get(k) == v for k, v in self.before.items())

    def __exit__(self, *exc):
        for k, v in self.before.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        return False


def dead_pid() -> int:
    import psutil
    for cand in range(999_990, 999_999):
        if not psutil.pid_exists(cand):
            return cand
    raise RuntimeError("no free pid to stand in for a dead process")


# -- the release harness ----------------------------------------------------------------------------------------
PRE = {
    "running": lambda: {"state": "running", "pid": 4242, "exe": "x.exe", "backend": "hip"},
    "refused": lambda: {"state": "refused", "reason": "no stack lease: fake"},
    "not_running": lambda: {"state": "not_running", "reason": "fake"},
    "revive": lambda: {"state": "revive", "dead_pid": 999991, "reason": "fake"},
}
SHUT = {
    "stopped": {"status": "stopped", "pid": 4242, "exit_s": 0.1},
    "not_running": {"status": "not_running", "reason": "fake"},
    "shutdown_timeout": {"status": "shutdown_timeout", "pid": 4242, "waited_s": 10.0, "reason": "no exit within 10 s; not killed"},
    "unreachable": {"status": "unreachable", "pid": 4242, "reason": "the core does not answer the stop; not killed"},
}
RESP = {
    "respawned": {"status": "respawned", "pid": 4343, "ready_s": 0.1},
    "refused": {"status": "refused", "reason": "fake lease"},
    "handshake_timeout": {"status": "handshake_timeout", "pid": 4343, "reason": "fake"},
    "exited": {"status": "exited", "pid": 4343, "reason": "fake"},
}


def run_release(mod, *, pre="running", core="stopped", respawn="respawned", ack=True, alive=True, settle=0.0, mb=512.0):
    rec, t = [], {}

    def precheck():
        rec.append("precheck")
        return dict(PRE[pre]())

    def shutdown():
        rec.append("shutdown")
        t["shutdown"] = time.monotonic()
        return dict(SHUT[core])

    def reset():
        rec.append("reset")

    def respawn_fn():
        rec.append("respawn")
        t["respawn"] = time.monotonic()
        return dict(RESP[respawn])

    def core_mb(pid):
        rec.append(f"core_mb:{pid}")
        t["core_mb"] = time.monotonic()
        return mb if pid is not None else None

    async def worker_unload():
        rec.append("worker_unload")
        t["worker_unload"] = time.monotonic()
        if not ack:
            return None
        return {"event": "manual_unload", "family": "fake_family", "unload_s": 0.5, "vram_before_mb": 9000.0,
                "vram_after_mb": 800.0, "vram_after_os_mb": 700.0, "hybrid_slot": "absent"}

    res = asyncio.run(mod.release_engine(worker_unload, worker_alive=alive, settle_s=settle, precheck=precheck,
                                         shutdown=shutdown, respawn=respawn_fn, core_mb=core_mb, reset_caps=reset))
    return res, rec, t


CASES = [
    # label, kwargs, status, unloaded, worker called, respawn called
    ("stopped, respawned, acked", dict(pre="running", core="stopped", respawn="respawned", ack=True, alive=True),
     "unloaded", True, True, True),
    ("stopped, respawn refused in a race, acked", dict(pre="running", core="stopped", respawn="refused", ack=True, alive=True),
     "partial", None, True, True),
    ("stopped, handshake timed out, acked", dict(pre="running", core="stopped", respawn="handshake_timeout", ack=True, alive=True),
     "partial", None, True, True),
    ("core not running, acked", dict(pre="not_running", ack=True, alive=True), "unloaded", True, True, False),
    ("no worker, no core", dict(pre="not_running", ack=False, alive=False), "no_worker", False, False, False),
    ("left running by the precheck, acked", dict(pre="refused", ack=True, alive=True), "partial", None, True, False),
    ("left running by the precheck, no worker", dict(pre="refused", ack=False, alive=False), "partial", None, False, False),
    ("shutdown timed out, acked", dict(pre="running", core="shutdown_timeout", ack=True, alive=True), "partial", None, True, False),
    ("stopped, respawned, worker never acked", dict(pre="running", core="stopped", respawn="respawned", ack=False, alive=True),
     "unload_pending", None, True, True),
    ("core not running, worker never acked", dict(pre="not_running", ack=False, alive=True), "unload_pending", None, True, False),
    ("stopped, respawned, no worker", dict(pre="running", core="stopped", respawn="respawned", ack=True, alive=False),
     "unloaded", True, False, True),
    ("core unreachable, no worker", dict(pre="running", core="unreachable", ack=False, alive=False), "partial", None, False, False),
    # N2 (msg-465): a dead registry revives the core under the lease; the stop is never sent for a revival
    ("N2 revived, acked", dict(pre="revive", respawn="respawned", ack=True, alive=True), "unloaded", True, True, True),
    ("N2 revived, no worker", dict(pre="revive", respawn="respawned", ack=True, alive=False), "unloaded", True, False, True),
    ("N2 revived, worker never acked", dict(pre="revive", respawn="respawned", ack=False, alive=True), "unload_pending", None, True, True),
    ("N2 revival refused, acked", dict(pre="revive", respawn="refused", ack=True, alive=True), "partial", None, True, True),
]


# -- the checks -------------------------------------------------------------------------------------------------
def t_order(mod):
    res, rec, _t = run_release(mod, pre="running", core="stopped", respawn="respawned", ack=True, alive=True)
    want = ["precheck", "shutdown", "reset", "respawn", "reset", "worker_unload", "core_mb:4343"]
    return [
        ("A order: precheck, stop, reset, respawn, reset, worker unload, core sample", rec == want, str(rec)),
        ("A the acked release reports the worker's figures and the respawned core's", res["status"] == "unloaded"
         and res["family"] == "fake_family" and res["vram_after_mb"] == 800.0 and res["dedicated_mb_after"] == 512.0
         and res["core"] == "stopped" and res["core_respawn"] == "respawned" and res["core_pid_after"] == 4343, str(res.get("status"))),
    ]


def t_matrix(mod):
    out = []
    for label, kw, want_status, want_unloaded, want_worker, want_respawn in CASES:
        res, rec, _t = run_release(mod, **kw)
        want_stop = kw.get("pre") == "running"
        ok = (res["status"] == want_status and res["unloaded"] is want_unloaded
              and ("worker_unload" in rec) == want_worker and ("respawn" in rec) == want_respawn
              and ("shutdown" in rec) == want_stop)
        out.append((f"B {label}: {want_status}, unloaded {want_unloaded}", ok,
                    f"got {res['status']} unloaded={res['unloaded']!r} rec={rec}"))
    return out


def t_f1(mod):
    res, rec, _t = run_release(mod, pre="refused", ack=True, alive=True)
    return [("F1 a refusing precheck sends no stop and names the reason",
             "shutdown" not in rec and "respawn" not in rec and res["core"].startswith("left running: no stack lease"), str(res.get("core")))]


def t_f5(mod):
    async def ticker(counter, stop_evt):
        while not stop_evt.is_set():
            counter.append(1)
            await asyncio.sleep(0.05)

    def slow_shutdown():
        time.sleep(0.4)                                    # a blocking stop, as the real one is while it waits for the exit
        return dict(SHUT["stopped"])

    async def worker_unload():
        return None

    async def main_():
        counter, ev = [], asyncio.Event()
        tick = asyncio.create_task(ticker(counter, ev))
        await mod.release_engine(worker_unload, worker_alive=False, settle_s=0,
                                 precheck=lambda: dict(PRE["running"]()), shutdown=slow_shutdown,
                                 respawn=lambda: dict(RESP["respawned"]), core_mb=lambda pid: 1.0,
                                 reset_caps=lambda: None)
        ev.set()
        await tick
        return len(counter)

    ticks = asyncio.run(main_())
    return [("F5 the loop keeps running during a blocking stop (ticks while the stop runs)", ticks >= 3, f"ticks {ticks}")]


def t_settle(mod):
    _res, _rec, t = run_release(mod, pre="running", core="stopped", respawn="respawned", ack=True, alive=True, settle=0.2)
    gap = t["worker_unload"] - t["respawn"]
    return [("C the worker unload waits for the settle after the respawn", gap >= 0.18, f"gap {gap:.3f}s")]


def t_defaults(mod):
    """With no injected step, the module's own functions run; patched at the module, they are the ones that run."""
    calls = []

    def fake_pre(*a, **k):
        calls.append("precheck")
        return {"state": "running", "pid": 4242, "exe": "x.exe", "backend": "hip"}

    def fake_stop(*a, **k):
        calls.append("shutdown")
        return {"status": "stopped", "pid": 4242}

    def fake_respawn(*a, **k):
        calls.append("respawn")
        return {"status": "refused", "reason": "fake"}

    async def worker_unload():
        calls.append("worker_unload")
        return None

    with Patch(mod, precheck_release=fake_pre, shutdown_core=fake_stop, respawn_core=fake_respawn):
        res = asyncio.run(mod.release_engine(worker_unload, worker_alive=False, settle_s=0))
    return [("B defaults: the patched precheck, stop and respawn are the ones released through (no real core reached)",
             calls == ["precheck", "shutdown", "respawn"] and res["status"] == "partial" and res["core"] == "stopped",
             f"calls={calls} status={res.get('status')} core={res.get('core')}")]


def t_lease(mod):
    out = []
    d = scratch_dir("lease")
    lock = d / "gpu.lock"
    dead = dead_pid()
    cases = [
        ("no lock file", None, False),
        ("another agent holds the lock", {"agent": "other", "pid": os.getpid()}, False),
        ("owner-studio, dead pid", {"agent": "owner-studio", "pid": dead}, False),
        ("owner-studio, live pid", {"agent": "owner-studio", "pid": os.getpid()}, True),
        ("owner-studio, a pid that is not a number", {"agent": "owner-studio", "pid": "abc"}, False),
    ]
    with Patch(mod, LOCK=lock):
        for label, body, want in cases:
            if lock.exists():
                lock.unlink()
            if body is not None:
                lock.write_text(json.dumps(body), encoding="utf-8")
            out.append((f"D lease: {label}", mod.stack_lease_held() is want, f"want {want}"))
        lock.write_text("not json", encoding="utf-8")
        out.append(("D lease: an unreadable lock file is not a lease", mod.stack_lease_held() is False, ""))
    return out


def t_precheck(mod):
    out = []
    d = scratch_dir("precheck")
    reg_dir = d / "native_core"
    reg_dir.mkdir()
    exe = d / "plugin" / "zethus-core.exe"
    exe.parent.mkdir()
    exe.write_bytes(b"MZ-fake")
    ckpts = d / "ckpts"
    ckpts.mkdir()
    pipe = mod.P.PIPE_BASE
    reg = reg_dir / f"{pipe}.pid.json"
    st = {"procs": [], "core": set(), "alive": set(), "exe_now": str(exe), "lease": True, "ckpts": ckpts}

    def write_reg(**over):
        body = {"pid": 4242, "exe": str(exe), "pipe_base": pipe, "backend": "hip"}
        body.update(over)
        reg.write_text(json.dumps(body), encoding="utf-8")

    def pre():
        return mod.precheck_release(pipe)

    with Patch(mod, SCRATCH=reg_dir, LOCK=d / "gpu.lock", core_process_pids=lambda: list(st["procs"]),
               _is_core_pid=lambda pid: pid in st["core"], _pid_alive=lambda pid: pid in st["alive"],
               _proc_exe=lambda pid: st["exe_now"], stack_lease_held=lambda: st["lease"], _ckpts_root=lambda: st["ckpts"]):
        if reg.exists():
            reg.unlink()
        out.append(("F2 no registry and no core process: not_running", pre()["state"] == "not_running", str(pre())))
        st["procs"] = [777]
        out.append(("F2 no registry but a zethus-core.exe is running: refused, not stopped", pre()["state"] == "refused", str(pre())))
        st["procs"] = []
        write_reg()
        st["alive"] = {4242}                      # N2 owns the dead-pid case; this one is a live pid that is not a core
        out.append(("F2 a registry pid alive but not a core: not_running", pre()["state"] == "not_running", str(pre())))
        st["alive"] = set()
        write_reg(pipe_base="other-base")
        st["procs"], st["core"] = [4242], {4242}
        out.append(("F7 a registry on another pipe base: refused", pre()["state"] == "refused", str(pre())))
        write_reg()
        st["procs"], st["core"] = [4242, 999], {4242}
        out.append(("F2 two zethus-core.exe processes: refused (the answering core cannot be proven)",
                    pre()["state"] == "refused", str(pre())))
        st["procs"], st["core"] = [999], {999}
        out.append(("F2 the registry pid is gone and another core runs: refused", pre()["state"] == "refused", str(pre())))
        st["procs"], st["core"] = [4242], {4242}
        st["exe_now"] = str(d / "other" / "zethus-core.exe")
        out.append(("F1 the core's image path is not the registry's: refused", pre()["state"] == "refused", str(pre())))
        st["exe_now"] = str(exe)
        st["lease"] = False
        out.append(("F1 no stack lease: refused", pre()["state"] == "refused", str(pre())))
        st["lease"] = True
        st["ckpts"] = d / "no_such_ckpts"
        out.append(("F1 the checkpoint root is missing: refused", pre()["state"] == "refused", str(pre())))
        st["ckpts"] = ckpts
        ok = pre()
        out.append(("F1 every condition holds: running on the registry pid",
                    ok["state"] == "running" and ok["pid"] == 4242 and ok["backend"] == "hip", str(ok)))
        exe.unlink()
        out.append(("F1 the recorded binary is missing: refused", pre()["state"] == "refused", str(pre())))
    return out


def t_paths(mod):
    """F7: the registry, the launcher state and the binary are read from the RUNNING tree's root, not a fixed drive or the cwd."""
    out = [
        ("F7 the registry folder is the running tree's Temp\\native_core", mod.SCRATCH == config.WORKSPACE_ROOT / "Temp" / "native_core",
         str(mod.SCRATCH)),
        ("F7 the lease file is the running tree's Temp\\gpu.lock", mod.LOCK == config.WORKSPACE_ROOT / "Temp" / "gpu.lock", str(mod.LOCK)),
        ("F7 the running tree is the one this module lives in", config.WORKSPACE_ROOT == BACKEND.parent, str(config.WORKSPACE_ROOT)),
    ]
    # the checkpoint root is the script's rule, read directly (config.CKPTS_DIR differs from it in this tree)
    saved = os.environ.pop("ZETHUS_CKPTS_DIR", None)
    try:
        unset = mod._ckpts_root()
        os.environ["ZETHUS_CKPTS_DIR"] = str(BASE / "env_ckpts")
        from_env = mod._ckpts_root()
    finally:
        os.environ.pop("ZETHUS_CKPTS_DIR", None)
        if saved is not None:
            os.environ["ZETHUS_CKPTS_DIR"] = saved
    out.append(("F the checkpoint root unset is <repo>\\ckpts, the script's rule, not config.CKPTS_DIR",
                unset == config.WORKSPACE_ROOT / "ckpts", f"{unset} (config.CKPTS_DIR is {config.CKPTS_DIR})"))
    out.append(("F the checkpoint root set is ZETHUS_CKPTS_DIR, as the script reads it",
                from_env == BASE / "env_ckpts", str(from_env)))
    return out


class FakeProc:
    def __init__(self, pid, exit_code=None):
        self.pid = pid
        self.returncode = exit_code
        self.killed = []

    def poll(self):
        return self.returncode

    def kill(self):
        self.killed.append("kill")

    def terminate(self):
        self.killed.append("terminate")


def t_respawn(mod):
    out = []
    d = scratch_dir("respawn")
    reg_dir = d / "native_core"
    reg_dir.mkdir()
    exe = d / "zethus-core.exe"
    exe.write_bytes(b"MZ-fake")
    ckpts = d / "ckpts"
    ckpts.mkdir()
    pipe = mod.P.PIPE_BASE
    reg_file = reg_dir / f"{pipe}.pid.json"
    reg_file.write_text(json.dumps({"pid": 4242, "exe": str(exe), "pipe_base": pipe, "backend": "hip"}), encoding="utf-8")
    calls, launcher = [], []
    st = {"lease": False, "proc": FakeProc(5555), "connect": "ok", "ckpts": ckpts}

    def fake_popen(argv, **kw):
        calls.append((list(argv), kw))
        return st["proc"]

    class Client:
        @classmethod
        def connect(cls, timeout_s=None):
            if st["connect"] == "refuse":
                raise mod.P.NativeCoreUnavailable("fake: no pipe")
            return cls()

        def close(self):
            pass

    def fake_launcher(old, new, base, temp_root=None):
        launcher.append((old, new, base))
        return ["start_zethus.fake.state.json"]

    with EnvGuard() as eg, Patch(mod, SCRATCH=reg_dir, LOCK=d / "gpu.lock", _popen=fake_popen, ZethusCoreClient=Client,
                                 stack_lease_held=lambda: st["lease"], _ckpts_root=lambda: st["ckpts"],
                                 record_launcher_core_pid=fake_launcher):
        res = mod.respawn_core(pipe, timeout_s=0.5)
        out.append(("E no stack lease: refused, nothing started, the registry untouched",
                    res["status"] == "refused" and not calls and json.loads(reg_file.read_text())["pid"] == 4242, str(res)))
        st["lease"] = True
        st["proc"] = FakeProc(5555)
        res = mod.respawn_core(pipe, timeout_s=5.0)
        out.append(("E lease held, handshake ok: respawned on the new pid", res["status"] == "respawned" and res["pid"] == 5555, str(res)))
        argv, kw = calls[-1] if calls else ([], {})
        out.append(("E the argv is the start script's: serve, pipe base, backend, plugin dir, ckpts, outputs",
                    len(argv) > 1 and argv[0] == str(exe) and argv[1] == "serve"
                    and argv[argv.index("--pipe-base") + 1] == pipe and "--backend" in argv
                    and "--plugin-dir" in argv and "--ckpts" in argv and "--outputs" in argv, str(argv)))
        out.append(("E the child's checkpoint root is the script's root",
                    argv[argv.index("--ckpts") + 1] == str(ckpts), str(argv[argv.index("--ckpts") + 1:][:1])))
        out.append(("E the child alone gets ZETHUS_GPU_LEASE_HELD=1, and the parent environment is unchanged",
                    kw.get("env", {}).get("ZETHUS_GPU_LEASE_HELD") == "1" and eg.unchanged(),
                    f"child={kw.get('env', {}).get('ZETHUS_GPU_LEASE_HELD')!r} parent_unchanged={eg.unchanged()}"))
        out.append(("E the child's scratch pins are the core scratch directory",
                    all(kw.get("env", {}).get(k) == str(reg_dir) for k in ("TEMP", "TMP", "TMPDIR")),
                    str({k: kw.get("env", {}).get(k) for k in ("TEMP", "TMP", "TMPDIR")})))
        out.append(("F7 the child's working directory is the running tree's root (not backend\\)",
                    kw.get("cwd") == str(config.WORKSPACE_ROOT), str(kw.get("cwd"))))
        out.append(("E the child is detached (creation flags set)", isinstance(kw.get("creationflags"), int) and kw["creationflags"] > 0,
                    str(kw.get("creationflags"))))
        rec = json.loads(reg_file.read_text(encoding="utf-8"))
        out.append(("E the registry is rewritten to the respawned pid", rec.get("pid") == 5555 and rec.get("respawned") is True, str(rec)))
        out.append(("F8 the launcher record is asked for the old and new pids on this pipe base",
                    launcher == [(4242, 5555, pipe)], str(launcher)))
        # F9: a handshake that never answers
        st["connect"] = "refuse"
        st["proc"] = FakeProc(5556)
        n = len(calls)
        res = mod.respawn_core(pipe, timeout_s=0.7)
        out.append(("F9 no handshake: handshake_timeout with the pid it started", res["status"] == "handshake_timeout" and res["pid"] == 5556,
                    str(res)))
        out.append(("F9 the timed-out pid is in the registry, so a stop can find it",
                    json.loads(reg_file.read_text())["pid"] == 5556, str(reg_file.read_text())[:120]))
        out.append(("F9 nothing is killed or terminated, and there is no retry",
                    st["proc"].killed == [] and len(calls) == n + 1, f"killed={st['proc'].killed} spawns={len(calls) - n}"))
        # the child exits at start
        st["proc"] = FakeProc(5557, exit_code=1)
        res = mod.respawn_core(pipe, timeout_s=0.7)
        out.append(("E the child exits at start: exited", res["status"] == "exited" and "exited" in res.get("reason", ""), str(res)))
        # the checkpoint root is missing: refused, as the start script refuses it
        st["ckpts"] = d / "no_such_ckpts"
        n = len(calls)
        res = mod.respawn_core(pipe, timeout_s=0.5)
        out.append(("E a missing checkpoint root: refused, nothing started",
                    res["status"] == "refused" and "checkpoint" in res.get("reason", "") and len(calls) == n, str(res)))
        st["ckpts"] = ckpts
        # the binary is gone
        exe.unlink()
        res = mod.respawn_core(pipe, timeout_s=0.5)
        out.append(("E the recorded binary is missing: refused, nothing started", res["status"] == "refused" and len(calls) == n, str(res)))
        # no registry
        reg_file.unlink()
        res = mod.respawn_core(pipe, timeout_s=0.5)
        out.append(("E no registry: refused", res["status"] == "refused" and len(calls) == n, str(res)))
    return out


def t_launcher(mod):
    """F8: the launcher's state file for the stopped core is rewritten to the new pid; others and corrupt files are left alone."""
    out = []
    d = scratch_dir("launcher")
    temp = d / "Temp"
    temp.mkdir()
    pipe = mod.P.PIPE_BASE
    mine = temp / "start_zethus.31100.state.json"
    other = temp / "start_zethus.31200.state.json"
    corrupt = temp / "start_zethus.31300.state.json"
    mine.write_text(json.dumps({"core_pid": 4242, "pipe_base": pipe, "port": 31100, "gateway_pid": 9}), encoding="ascii")
    other.write_text(json.dumps({"core_pid": 7777, "pipe_base": "other", "port": 31200}), encoding="ascii")
    corrupt.write_text("not json", encoding="ascii")
    done = mod.record_launcher_core_pid(4242, 5555, pipe, temp_root=temp)
    a = json.loads(mine.read_text(encoding="ascii"))
    b = json.loads(other.read_text(encoding="ascii"))
    out.append(("F8 the file that recorded the old core now names the new pid", a["core_pid"] == 5555 and done == [mine.name], str(done)))
    out.append(("F8 the other keys survive the rewrite", a["port"] == 31100 and a["pipe_base"] == pipe and a["gateway_pid"] == 9, str(a)))
    out.append(("F8 another stack's launcher file is not touched", b["core_pid"] == 7777, str(b)))
    out.append(("F8 a corrupt launcher file is skipped, not raised", corrupt.read_text(encoding="ascii") == "not json", ""))
    return out


def t_shutdown(mod):
    out = []
    d = scratch_dir("shutdown")
    reg_dir = d / "native_core"
    reg_dir.mkdir()
    pipe = mod.P.PIPE_BASE
    reg_file = reg_dir / f"{pipe}.pid.json"
    asked, waited = [], []
    st = {"ask": None, "wait": True, "core": False}

    def ask():
        asked.append(1)
        if st["ask"] is not None:
            raise st["ask"]

    def wait(pid, timeout_s):
        waited.append(pid)
        return st["wait"]

    with Patch(mod, SCRATCH=reg_dir, _ask_core_to_shut_down=ask, _wait_exit=wait, _is_core_pid=lambda pid: st["core"]):
        r = mod.shutdown_core(pipe)
        out.append(("F no registry: not_running, nothing is asked", r["status"] == "not_running" and not asked, str(r)))
        reg_file.write_text(json.dumps({"pid": os.getpid(), "exe": "x", "pipe_base": pipe}), encoding="utf-8")
        r = mod.shutdown_core(pipe)
        out.append(("F a recorded pid that is not zethus-core.exe is not stopped", r["status"] == "not_running" and not asked and not waited, str(r)))
        reg_file.write_text(json.dumps({"pid": "abc", "exe": "x", "pipe_base": pipe}), encoding="utf-8")
        r = mod.shutdown_core(pipe)
        out.append(("F a registry pid that is not a number: not_running, nothing is asked", r["status"] == "not_running" and not asked, str(r)))
        reg_file.write_text(json.dumps({"pid": os.getpid(), "exe": "x", "pipe_base": pipe}), encoding="utf-8")
        st["core"] = True
        st["ask"] = P.NativeCoreUnavailable("fake")
        r = mod.shutdown_core(pipe)
        out.append(("F an unreachable core is reported, and nothing is killed", r["status"] == "unreachable" and not waited, str(r)))
        st["ask"] = None
        st["wait"] = False
        r = mod.shutdown_core(pipe)
        out.append(("F the stop waits on the recorded pid and reports a timeout, not killed",
                    r["status"] == "shutdown_timeout" and waited == [os.getpid()] and "not killed" in r.get("reason", ""), str(r)))
        st["wait"] = True
        r = mod.shutdown_core(pipe)
        out.append(("F a core that exits is reported stopped", r["status"] == "stopped", str(r)))
    out.append(("F the real name check says this python process is not zethus-core.exe", mod._is_core_pid(os.getpid()) is False, ""))
    return out


def t_core_mb(mod):
    out = []
    seen = []
    st = {"out": "1073741824\n"}

    def q(script):
        seen.append(script)
        return st["out"]

    with Patch(mod, _run_query=q):
        v = mod.core_dedicated_mb(4242)
        out.append(("F6 one GiB reads back as 1024 MB for the pid asked", v == 1024.0 and "pid_4242_*" in seen[-1], str(v)))
        out.append(("F6 the query returns nothing when the pid has no counter instance (the script's own guard)",
                    "$d.Count -eq 0" in seen[-1], ""))
        st["out"] = ""
        out.append(("F6 an empty reading is None, not zero", mod.core_dedicated_mb(4343) is None, ""))
        st["out"] = "1073741824\n"
        v2 = mod.core_dedicated_mb(4343)
        out.append(("F6 a figure for the new pid is asked for the new pid, not reused from the old", "pid_4343_*" in seen[-1], str(v2)))
        st["out"] = ""
        out.append(("F6 the new pid with no instance is None, not the old pid's figure", mod.core_dedicated_mb(4343) is None, ""))
        st["out"] = "garbage"
        out.append(("F6 an unparsable reading is None", mod.core_dedicated_mb(4343) is None, ""))
        n = len(seen)
        out.append(("F6 no pid is None, and no query is made", mod.core_dedicated_mb(None) is None and len(seen) == n, ""))

    def boom(script):
        raise OSError("fake")

    with Patch(mod, _run_query=boom):
        out.append(("F6 a failed query is None", mod.core_dedicated_mb(4343) is None, ""))
    return out


def t_revive(mod):
    """N2 (Argon msg-465): the release of a dead registry's engine. The stop is never sent; the core is started again."""
    out = []
    res, rec, _t = run_release(mod, pre="revive", respawn="respawned", ack=True, alive=True)
    want = ["precheck", "respawn", "reset", "worker_unload", "core_mb:4343"]
    out.append(("N2 a revival: precheck, respawn, reset, worker unload, core sample; no stop sent", rec == want, str(rec)))
    out.append(("N2 a revival reports core 'revived', the respawned pid, and the engine restored",
                res["status"] == "unloaded" and res["unloaded"] is True and res["core"] == "revived"
                and res["core_pid"] is None and res["core_pid_after"] == 4343 and res["dedicated_mb_after"] == 512.0
                and "restored" in res["message"], str(res.get("status"))))
    res, rec, _t = run_release(mod, pre="revive", respawn="refused", ack=True, alive=True)
    out.append(("N2 a refused revival reads partial, names the refusal, and samples no core",
                res["status"] == "partial" and res["unloaded"] is None and res["core"] == "not revived: fake lease"
                and not any(x.startswith("core_mb") for x in rec), str(res.get("core"))))
    return out


def t_revive_precheck(mod):
    """N2 (msg-465) and the belt (msg-466): the precheck revives only a dead registry pid, under the lease, with no core running,
    on this pipe base, and only when the launcher's state file for this pipe names the same pid (every such file agreeing)."""
    out = []
    d = scratch_dir("revive")
    reg_dir = d / "native_core"
    reg_dir.mkdir()
    lroot = d / "Temp"                     # the launcher's state files live here; the real Temp is never read
    lroot.mkdir()
    exe = d / "plugin" / "zethus-core.exe"
    exe.parent.mkdir()
    exe.write_bytes(b"MZ-fake")
    ckpts = d / "ckpts"
    ckpts.mkdir()
    pipe = mod.P.PIPE_BASE
    reg = reg_dir / f"{pipe}.pid.json"
    dead = dead_pid()
    other = dead - 1                       # a different pid, not a core: the launcher may name it, the registry does not
    st = {"procs": [], "core": set(), "alive": set(), "exe_now": str(exe), "lease": True, "ckpts": ckpts}

    def write_reg(pid, **over):
        body = {"pid": pid, "exe": str(exe), "pipe_base": pipe, "backend": "hip"}
        body.update(over)
        reg.write_text(json.dumps(body), encoding="utf-8")

    def write_launcher(name, core_pid, pipe_base=pipe):
        (lroot / name).write_text(json.dumps({"core_pid": core_pid, "pipe_base": pipe_base}), encoding="utf-8")

    def clear_launcher():
        for f in lroot.glob("start_zethus.*.state.json"):
            f.unlink()

    def pre():
        return mod.precheck_release(pipe)

    with Patch(mod, SCRATCH=reg_dir, LOCK=d / "gpu.lock", core_process_pids=lambda: list(st["procs"]),
               _is_core_pid=lambda p: p in st["core"], _pid_alive=lambda p: p in st["alive"],
               _proc_exe=lambda p: st["exe_now"], stack_lease_held=lambda: st["lease"], _ckpts_root=lambda: st["ckpts"],
               _launcher_root=lambda: lroot):
        reg.unlink(missing_ok=True)
        clear_launcher()
        r = pre()
        out.append(("N2 no registry, no launcher file, lease held, no core: not_running (today's answer, nothing revived)",
                    r["state"] == "not_running", str(r)))
        write_reg(dead)
        r = pre()
        out.append(("belt a dead registry pid with no launcher state file: not_running (no record, no revival)",
                    r["state"] == "not_running", str(r)))
        write_launcher("start_zethus.7001.state.json", dead)
        r = pre()
        out.append(("N2 + belt a dead registry pid that the launcher's state file names, lease held, no core: revive, naming it",
                    r["state"] == "revive" and r.get("dead_pid") == dead, str(r)))
        st["lease"] = False
        r = pre()
        out.append(("N2 a dead registry pid without the stack lease: not_running, nothing started",
                    r["state"] == "not_running", str(r)))
        st["lease"] = True
        clear_launcher()
        write_launcher("start_zethus.7001.state.json", other)
        r = pre()
        out.append(("belt the launcher's state file names a different pid: not_running, no revival",
                    r["state"] == "not_running", str(r)))
        write_launcher("start_zethus.7002.state.json", dead)
        r = pre()
        out.append(("belt one file names the dead pid and another a different one: not_running (every file must agree)",
                    r["state"] == "not_running", str(r)))
        clear_launcher()
        write_launcher("start_zethus.7003.state.json", dead, pipe_base="other-base")
        r = pre()
        out.append(("belt the dead pid is named only on another pipe base: not_running (another stack's file is not read)",
                    r["state"] == "not_running", str(r)))
        clear_launcher()
        write_reg(4242)
        st["alive"] = {4242}
        write_launcher("start_zethus.7004.state.json", 4242)     # the belt is satisfied: only the liveness guard can refuse it
        r = pre()
        out.append(("N2 a live registry pid that is not a core, even when the launcher names it: not_running, no revival",
                    r["state"] == "not_running", str(r)))
        st["alive"] = set()
        clear_launcher()
        write_reg(dead)
        write_launcher("start_zethus.7001.state.json", dead)
        st["procs"] = [777]
        r = pre()
        out.append(("N2 a dead registry pid while another zethus-core.exe runs: refused, not revived",
                    r["state"] == "refused", str(r)))
        st["procs"] = []
        write_reg(dead, pipe_base="other-base")
        r = pre()
        out.append(("N2 a dead registry pid on another pipe base: not_running, no revival (F7 stays out of reach)",
                    r["state"] == "not_running", str(r)))
        write_reg(dead)
        r = pre()
        out.append(("N2 the dead-pid revival is back once the registry names this pipe and the launcher names the same pid",
                    r["state"] == "revive", str(r)))
    return out


def t_n4_psutil(mod):
    """N4 (Argon msg-467): psutil cannot be imported. The three process facts raise ProcessFactsUnavailable rather than answer
    False or []; the precheck, the stop and the respawn refuse; no stop, no revival, no respawn is sent; unloaded is never True."""
    out = []
    d = scratch_dir("n4_psutil")
    reg_dir = d / "native_core"
    reg_dir.mkdir()
    exe = d / "plugin" / "zethus-core.exe"
    exe.parent.mkdir()
    exe.write_bytes(b"MZ-fake")
    pipe = mod.P.PIPE_BASE
    (reg_dir / f"{pipe}.pid.json").write_text(
        json.dumps({"pid": 4242, "exe": str(exe), "pipe_base": pipe, "backend": "hip"}), encoding="utf-8")
    lock = d / "gpu.lock"
    lock.write_text(json.dumps({"agent": mod.STACK_AGENT, "pid": os.getpid()}), encoding="utf-8")
    sent: list[str] = []

    def recorded(label, exc):
        def fn(*_a, **_k):
            sent.append(label)
            raise exc
        return fn

    async def worker_unload():
        return {"family": "probe"}

    absent = object()
    saved = sys.modules.get("psutil", absent)
    sys.modules["psutil"] = None           # `import psutil` now raises ImportError, as on a gateway interpreter without it
    try:
        with Patch(mod, SCRATCH=reg_dir, LOCK=lock,
                   _ask_core_to_shut_down=recorded("ask", OSError("recorded: not sent")),
                   _popen=recorded("popen", OSError("recorded: not started"))):
            for name, call in (("_pid_alive", lambda: mod._pid_alive(4242)),
                               ("_is_core_pid", lambda: mod._is_core_pid(4242)),
                               ("core_process_pids", mod.core_process_pids)):
                try:
                    answer = call()
                    out.append((f"N4 {name} with psutil blocked raises, it does not answer", False, f"answered {answer!r}"))
                except mod.ProcessFactsUnavailable:
                    out.append((f"N4 {name} with psutil blocked raises ProcessFactsUnavailable", True, ""))
            pre = mod.precheck_release(pipe)
            out.append(("N4 precheck with psutil blocked and a dead registry pid: refused with the reason, not not_running or revive",
                        pre.get("state") == "refused" and "psutil" in str(pre.get("reason")), str(pre)))
            sd = mod.shutdown_core(pipe)
            out.append(("N4 shutdown_core with psutil blocked: refused, no stop sent",
                        sd.get("status") == "refused" and "ask" not in sent, str(sd)))
            try:
                rs = mod.respawn_core(pipe)
            except Exception as exc:                          # noqa: BLE001 - a start that was attempted is the failure
                rs = {"status": "raised", "reason": f"{type(exc).__name__}: {exc}"}
            out.append(("N4 respawn_core with psutil blocked and the lease on file: refused, nothing started",
                        rs.get("status") == "refused" and "popen" not in sent, str(rs)))
            res = asyncio.run(mod.release_engine(worker_unload, worker_alive=True, settle_s=0.0,
                                                  core_mb=lambda pid: None, reset_caps=lambda: None))
            out.append(("N4 the whole release with psutil blocked: unloaded is not True, partial, nothing stopped or started",
                        res.get("unloaded") is not True and res.get("status") == "partial" and not sent
                        and str(res.get("core", "")).startswith("left running"),
                        f"{res.get('status')} {res.get('unloaded')} {res.get('core')}"))
    finally:
        if saved is absent:
            sys.modules.pop("psutil", None)
        else:
            sys.modules["psutil"] = saved
    return out


SUITE = (t_order, t_matrix, t_f1, t_f5, t_defaults, t_settle, t_lease, t_precheck, t_n4_psutil, t_paths, t_respawn, t_launcher,
         t_shutdown, t_core_mb, t_revive, t_revive_precheck)


def suite(mod):
    out = []
    for fn in SUITE:
        try:
            out.extend(fn(mod))
        except Exception as exc:                                  # noqa: BLE001 - a raised check is a failed check
            out.append((f"{fn.__name__} raised", False, f"{type(exc).__name__}: {str(exc)[:160]}"))
    return out


# -- static checks ----------------------------------------------------------------------------------------------
def cp_static_problems(src: str) -> list[str]:
    probs = []
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in ("kill", "terminate"):
            probs.append(f"line {node.lineno}: .{node.attr}() (a stop goes through the core's own verb, by pid)")
        elif isinstance(node, ast.Import):
            for a in node.names:
                if "torch" in a.name or "rocm_pacing" in a.name:
                    probs.append(f"line {node.lineno}: import {a.name}")
        elif isinstance(node, ast.ImportFrom):
            names = [a.name for a in node.names]
            if "torch" in (node.module or "") or "rocm_pacing" in (node.module or "") or "rocm_pacing" in names:
                probs.append(f"line {node.lineno}: from {node.module} import {', '.join(names)}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            for bad in ("taskkill", "stop-process"):
                if bad in node.value.lower():
                    probs.append(f"line {node.lineno}: a stop by name ({bad})")
    rel = next((n for n in ast.walk(tree) if isinstance(n, (ast.AsyncFunctionDef, ast.FunctionDef)) and n.name == "release_engine"), None)
    if rel is None:
        probs.append("no release_engine")
    else:
        pre_line = next((n.lineno for n in ast.walk(rel) if isinstance(n, ast.Await) and "precheck" in ast.dump(n)), None)
        stop_line = next((n.lineno for n in ast.walk(rel) if isinstance(n, ast.Await) and "shutdown" in ast.dump(n)), None)
        if pre_line is None or stop_line is None or pre_line >= stop_line:
            probs.append("the precheck does not come before the stop")
    return probs


def endpoint_problems(src: str) -> list[str]:
    probs = []
    try:
        tree = ast.parse(src)
    except SyntaxError as exc:
        return [f"does not parse: {exc.msg}"]
    fn = next((n for n in tree.body if isinstance(n, ast.AsyncFunctionDef) and n.name == "manual_unload"), None)
    if fn is None:
        return ["no manual_unload"]

    def guard_on(attr: str):
        return [n for n in ast.walk(fn) if isinstance(n, ast.If) and any(isinstance(x, ast.Attribute) and x.attr == attr
                                                                         for x in ast.walk(n.test))
                and any(isinstance(s, ast.Raise) and "409" in ast.dump(s) for s in n.body)]

    rel = [n for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
           and n.func.attr == "release_engine"]
    if not rel:
        probs.append("no release_engine call in manual_unload")
    rel_line = min((r.lineno for r in rel), default=10**9)
    for attr, label in (("active_job_id", "a running job"), ("unloading", "a second unload")):
        gs = guard_on(attr)
        if not gs:
            probs.append(f"no 409 guard for {label}")
        elif min(g.lineno for g in gs) >= rel_line:
            probs.append(f"the 409 guard for {label} does not come before release_engine")
    for g in guard_on("active_job_id") + guard_on("unloading"):
        if isinstance(g.test, ast.Constant):
            probs.append("a 409 guard tests a constant")
    for g in guard_on("active_job_id"):
        # G1: generate claims active_job_id before its pre-job recycle, which leaves no live worker for up to ~30 s on a native or
        # hybrid route; a running-job guard that also asks "is the worker alive" lets the stop reach the core under that job
        if any((isinstance(x, ast.Name) and x.id == "alive") or (isinstance(x, ast.Attribute) and x.attr == "worker_alive")
               for x in ast.walk(g.test)):
            probs.append("the running-job 409 depends on the worker being alive (a job in its pre-job recycle has no live worker)")
    timeouts = [kw for n in ast.walk(fn) if isinstance(n, ast.Call) for kw in n.keywords if kw.arg == "timeout"]
    if not any(isinstance(kw.value, ast.Name) and kw.value.id == "UNLOAD_ACK_TIMEOUT_S" for kw in timeouts):
        probs.append("the ack wait does not use UNLOAD_ACK_TIMEOUT_S")
    for n in ast.walk(fn):
        if isinstance(n, ast.Dict):
            for k, v in zip(n.keys, n.values):
                if isinstance(k, ast.Constant) and k.value == "unloaded" and isinstance(v, ast.Constant) and v.value is True:
                    probs.append("manual_unload answers unloaded: true as a literal")
        if isinstance(n, ast.keyword) and n.arg == "unloaded" and isinstance(n.value, ast.Constant) and n.value.value is True:
            probs.append("manual_unload passes unloaded=True as a literal")
    if any(isinstance(n, ast.Constant) and n.value == "unload_dispatched" for n in ast.walk(fn)):
        probs.append("the old unload_dispatched status is back")
    claim = any(isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Attribute) and n.targets[0].attr == "unloading"
                and isinstance(n.value, ast.Constant) and n.value.value is True for n in ast.walk(fn))
    cleared = any(isinstance(t, ast.Try) and any(isinstance(s, ast.Assign) and isinstance(s.targets[0], ast.Attribute)
                                                 and s.targets[0].attr == "unloading" and isinstance(s.value, ast.Constant)
                                                 and s.value.value is False for s in t.finalbody) for t in ast.walk(fn))
    if not claim:
        probs.append("manual_unload does not claim the gate (state.unloading = True)")
    if not cleared:
        probs.append("manual_unload does not clear the claim in finally")
    const = [n for n in tree.body if isinstance(n, ast.Assign)
             and any(isinstance(t, ast.Name) and t.id == "UNLOAD_ACK_TIMEOUT_S" for t in n.targets)]
    if not const or not (isinstance(const[0].value, ast.Constant) and float(const[0].value.value) == 5.0):
        probs.append("UNLOAD_ACK_TIMEOUT_S is not 5 s (the 02:26 letter's ack wait; F4's window is built on it)")
    admitters = []
    for n in ast.walk(tree):
        if isinstance(n, (ast.AsyncFunctionDef, ast.FunctionDef)) and n.name != "manual_unload":
            if any(isinstance(i, ast.If) and any(isinstance(x, ast.Attribute) and x.attr == "unloading" for x in ast.walk(i.test))
                   and any(isinstance(s, ast.Raise) and "409" in ast.dump(s) for s in i.body) for i in ast.walk(n)):
                admitters.append(n.name)
    for need in ("generate", "enhance_prompt_endpoint", "upscale"):
        if need not in admitters:
            probs.append(f"{need} does not refuse while an unload holds the gate")
    return probs


# -- mutants ----------------------------------------------------------------------------------------------------
GUARD = ('    if state.active_job_id is not None:\n'
         '        raise HTTPException(status_code=409, detail=f"Cannot unload GPU while job {state.active_job_id} is running")\n')
RET = '        return await core_process.release_engine(worker_unload, worker_alive=alive)'


class _RecordingOs:
    """The mutant's view of os: every attribute is the real one, but kill is recorded, never sent.

    A mutant that kills by pid can name this process (the suite registers os.getpid()) or another stack's
    process; the probe must never deliver that signal. A recorded kill makes the mutant count as caught."""

    def __init__(self):
        self.kills: list[tuple] = []

    def __getattr__(self, name):
        return getattr(os, name)

    def kill(self, pid, sig):
        self.kills.append((pid, sig))


def load_mutant(src: str):
    mod = types.ModuleType("app.engine.ipc._z649_mutant")
    mod.__package__ = "app.engine.ipc"
    mod.__file__ = str(CP_PATH)
    exec(compile(src, str(CP_PATH), "exec"), mod.__dict__)
    mod.os = _RecordingOs()  # after the exec: the mutant's own import os would rebind it
    return mod


CP_SRC = CP_PATH.read_text(encoding="utf-8")
MAIN_SRC = MAIN_PATH.read_text(encoding="utf-8")

# (label, anchor, replacement): each anchor must occur exactly once in core_process.py, or the mutant is not applied
CORE_MUTANTS = [
    ("M1 the worker is unloaded before the core is stopped",
     "        stop = await asyncio.to_thread(shutdown)\n",
     "        await worker_unload() if worker_alive else None\n        stop = await asyncio.to_thread(shutdown)\n"),
    ("M2 no settle before the worker unload", "    if respawned and settle_s > 0:", "    if False:"),
    ("M3 respawn without the stack lease",
     '    if not leased:\n        return {"status": "refused"', '    if False:\n        return {"status": "refused"'),
    ("M4 an unacknowledged worker unload reported as unloaded",
     'status, unloaded = "unload_pending", None', 'status, unloaded = "unload_pending", True'),
    ("M5 the core killed by pid instead of asked to stop", "    try:\n        _ask_core_to_shut_down()",
     "    try:\n        os.kill(pid, 9)\n        _ask_core_to_shut_down()"),
    ("M6 the lease flag set in the parent environment", "    env = dict(os.environ)\n",
     "    env = dict(os.environ)\n    os.environ['ZETHUS_GPU_LEASE_HELD'] = '1'\n"),
    ("M7 a partial release reported as unloaded", 'status, unloaded = "partial", None', 'status, unloaded = "partial", True'),
    ("M8 respawn attempted for a core that was not stopped", 'if stop["status"] == "stopped":', "if True:"),
    ("M9 checkpoint root taken from config, not the script's rule",
     '    return Path(env) if env else config.WORKSPACE_ROOT / "ckpts"', '    return Path(env) if env else config.CKPTS_DIR'),
    ("M10 the route cache not reset after the respawn",
     "            recycle = await asyncio.to_thread(respawn)\n            await asyncio.to_thread(reset_caps)",
     "            recycle = await asyncio.to_thread(respawn)\n            pass"),
    ("M11 the stop run on the event loop (blocking)", "        stop = await asyncio.to_thread(shutdown)\n", "        stop = shutdown()\n"),
    ("M12 a refusing precheck ignored: the stop is sent anyway", '    if pre["state"] == "refused":', "    if False:"),
    ("M13 the one-core check removed (two cores, the registry's one assumed)", "    if len(running) != 1 or running[0] != pid:", "    if False:"),
    ("M14 the child started in the backend folder, not the tree root", "cwd=str(config.WORKSPACE_ROOT), env=env",
     "cwd=str(config.BACKEND_ROOT), env=env"),
    ("M15 the launcher record not written after a respawn", "        record_launcher_core_pid(int(rec[\"pid\"]), proc.pid, pipe)",
     "        (lambda *a, **k: [])(int(rec[\"pid\"]), proc.pid, pipe)"),
    ("M16 the new pid not written to the registry", '    write_registry({"pid": proc.pid', '    (lambda *a, **k: None)({"pid": proc.pid'),
    ("M17 the registry folder pinned to the backend tree", 'SCRATCH = config.WORKSPACE_ROOT / "Temp" / "native_core"',
     'SCRATCH = config.BACKEND_ROOT / "Temp" / "native_core"'),
    # N2 (msg-465): the revival and the properties it must keep
    ("N2-M1 the revival removed: a dead registry stays not_running",
     "and not _pid_alive(pid) and stack_lease_held():", "and False:"),
    ("N2-M2 a revival without the stack lease", "and not _pid_alive(pid) and stack_lease_held():", "and not _pid_alive(pid):"),
    ("N2-M3 a live registry pid revived as if dead", "and not _pid_alive(pid) and stack_lease_held():", "and stack_lease_held():"),
    # N2-M4 (a missing registry revived) is retired with the msg-466 belt: with no registry there is no pid for the launcher's
    # state file to name, so the belt refuses it and the mutant is equivalent by construction. The belt has its own mutants below.
    ("N2-B1 the launcher belt removed: a dead registry revives without the state file naming it",
     "            if not _launcher_names_pid(pid, P.PIPE_BASE):", "            if False:"),
    ("N2-B2 the launcher belt reads another stack's state file (the pipe base not checked)",
     '        if not isinstance(st, dict) or st.get("pipe_base") != pipe:', "        if not isinstance(st, dict):"),
    ("N2-B3 the launcher belt accepts one agreeing file beside a disagreeing one (any, not every)",
     "    return bool(pids) and all(p == int(pid) for p in pids)", "    return bool(pids) and any(p == int(pid) for p in pids)"),
    ("N2-M5 a revival onto another pipe base (the registry's pipe base not checked)",
     'str(rec.get("pipe_base") or pipe) == P.PIPE_BASE', "True"),
    ("N2-M6 a revival while another zethus-core.exe runs (the refusal skipped with a registry)",
     '        if running:\n            return _refused(f"zethus-core.exe pid(s) {running} with no live registry record',
     '        if running and rec is None:\n            return _refused(f"zethus-core.exe pid(s) {running} with no live registry record'),
    ("N2-M7 a revival that stops the core first", '    elif pre["state"] == "revive":', '    elif pre["state"] == "revive":\n        await asyncio.to_thread(shutdown)'),
    ("N2-M8 a revival that never resets the route cache",
     "        recycle = await asyncio.to_thread(respawn)\n        await asyncio.to_thread(reset_caps)",
     "        recycle = await asyncio.to_thread(respawn)\n        pass"),
    ("N2-M9 a refused revival reported as revived", 'core_line = ("revived" if recycle["status"] == "respawned"',
     'core_line = ("revived" if True'),
    ("N4-M1 core_process_pids answers an empty list without psutil (the old answer)",
     "    psutil = _psutil()\n    out: list[int] = []",
     "    try:\n        psutil = _psutil()\n    except ProcessFactsUnavailable:\n        return []\n    out: list[int] = []"),
    ("N4-M2 _pid_alive answers False without psutil (the old answer)",
     "    return _psutil().pid_exists(int(pid))",
     "    try:\n        return _psutil().pid_exists(int(pid))\n    except ProcessFactsUnavailable:\n        return False"),
    ("N4-M3 _is_core_pid answers False without psutil (the old answer)",
     "    psutil = _psutil()\n    try:\n        return (psutil.Process",
     "    try:\n        psutil = _psutil()\n    except ProcessFactsUnavailable:\n        return False\n    try:\n        return (psutil.Process"),
    ("N4-M4 the precheck answers not_running when psutil is missing (the blind spot)",
     '        return _refused(f"{exc}: no core process can be seen, so the core is not stopped, revived or respawned")',
     '        return {"state": "not_running", "reason": "no core process"}'),
    ("N4-M5 the stop answers not_running when psutil is missing",
     '        return {"status": "refused", "pid": pid, "reason": f"{exc}: the core is not stopped"}',
     '        return {"status": "not_running", "pid": pid, "reason": "no core process"}'),
    ("N4-M6 the respawn starts when the lease cannot be read",
     '    except ProcessFactsUnavailable as exc:\n        return {"status": "refused", "reason": f"{exc}: the stack lease cannot be read, so no core is started"}',
     '    except ProcessFactsUnavailable:\n        leased = True'),
]
STATIC_CORE_MUTANTS = [
    ("S1 a handshake timeout killed", '    return {"status": "handshake_timeout", "pid": proc.pid,',
     '    proc.kill()\n    return {"status": "handshake_timeout", "pid": proc.pid,'),
]
ENDPOINT_MUTANTS = [
    ("E1 the running-job 409 removed", lambda s: s.replace(GUARD, "")),
    ("E8 the running-job 409 only while the worker is alive (the pre-job recycle slips through)",
     lambda s: s.replace(GUARD, GUARD.replace("    if state.active_job_id", "    if alive and state.active_job_id"))),
    ("E2 the endpoint answers unloaded true", lambda s: s.replace(
        RET, "        r = await core_process.release_engine(worker_unload, worker_alive=alive)\n"
             "        return {**r, \"unloaded\": True}")),
    ("E3 the ack wait at 30 s", lambda s: s.replace("timeout=UNLOAD_ACK_TIMEOUT_S)", "timeout=30.0)")),
    ("E4 the ack constant at 30 s", lambda s: s.replace("UNLOAD_ACK_TIMEOUT_S = 5.0", "UNLOAD_ACK_TIMEOUT_S = 30.0")),
    ("E5 the gate not claimed", lambda s: s.replace("    state.unloading = True", "    pass")),
    ("E6 the claim not cleared in finally", lambda s: s.replace("    finally:\n        state.unloading = False", "    finally:\n        pass")),
    ("E7 the admissions do not test the claim", lambda s: s.replace("or state.unloading:", ":")),
]


def show(label, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f"  -- {detail}" if detail else ""))


def endpoint_runtime() -> list[tuple[str, bool, str]]:
    """I: the real app through a TestClient, every core step patched. Starts no worker and reaches no core."""
    from fastapi.testclient import TestClient
    from app import main as gw
    from app.engine import ipc as _ipc  # noqa: F401 - the ipc package the endpoint imports

    out = []
    st = gw.state
    client = TestClient(gw.app)

    async def fake_ensure():
        return True

    with Patch(st, ensure_worker=fake_ensure, unloading=True, active_job_id=None):
        r = client.post("/api/v1/prompt/enhance", json={"prompt": "x"})
        out.append(("I enhance during an unload: 409, the engine being released",
                    r.status_code == 409 and "being released" in str(r.json().get("detail")), f"{r.status_code} {r.text[:120]}"))
        r = client.post("/api/v1/system/unload")
        out.append(("I a second unload during an unload: 409, already running",
                    r.status_code == 409 and "already running" in str(r.json().get("detail")), f"{r.status_code} {r.text[:120]}"))
        out.append(("I the claim belongs to the first click: still set after the refusals", st.unloading is True, ""))
    with Patch(st, ensure_worker=fake_ensure, unloading=False, active_job_id="job_probe_1"), Patch(st, worker_alive=lambda: True):
        r = client.post("/api/v1/system/unload")
        out.append(("I a running job refuses the unload first: 409 naming the job",
                    r.status_code == 409 and "job_probe_1" in str(r.json().get("detail")) and st.unloading is False, f"{r.status_code}"))
    sent: list[str] = []

    def rec_precheck(*_a, **_k):
        sent.append("precheck")
        return {"state": "running", "pid": 4242, "exe": "x", "backend": "hip"}

    def rec_shutdown(*_a, **_k):
        sent.append("shutdown")
        return {"status": "unreachable", "pid": 4242, "reason": "recorder: nothing was sent to any core"}

    # G1: generate claims active_job_id BEFORE its pre-job recycle (native and hybrid routes), which leaves no live worker for up to ~30 s
    with Patch(st, unloading=False, active_job_id="job_probe_2", recycling=True), Patch(st, worker_alive=lambda: False), \
            Patch(CP, precheck_release=rec_precheck, shutdown_core=rec_shutdown,
                  respawn_core=lambda *a, **k: (_ for _ in ()).throw(AssertionError("no respawn expected"))):
        r = client.post("/api/v1/system/unload")
        out.append(("I a job claimed inside its pre-job recycle (no live worker) refuses the unload: 409 naming the job, no stop sent",
                    r.status_code == 409 and "job_probe_2" in str(r.json().get("detail")) and "shutdown" not in sent
                    and st.unloading is False, f"{r.status_code} steps {sent}"))
    with Patch(st, unloading=False, active_job_id=None), Patch(st, worker_alive=lambda: False), \
            Patch(CP, precheck_release=lambda *a, **k: {"state": "not_running", "reason": "fake"},
                  shutdown_core=lambda *a, **k: {"status": "not_running", "reason": "fake"},
                  respawn_core=lambda *a, **k: (_ for _ in ()).throw(AssertionError("no respawn expected"))):
        r = client.post("/api/v1/system/unload")
        body = r.json() if r.status_code == 200 else {}
        out.append(("I no worker, no core: 200, no_worker, unloaded false, the claim cleared afterwards",
                    r.status_code == 200 and body.get("status") == "no_worker" and body.get("unloaded") is False
                    and body.get("core") == "not running" and st.unloading is False, f"{r.status_code} {str(body)[:160]}"))
    return out


def main() -> int:
    failures = 0
    passed = 0
    caught = total = 0

    def tally(results, prefix=""):
        nonlocal passed, failures
        for label, ok, detail in results:
            show(prefix + label, ok, detail)
            passed += bool(ok)
            failures += not ok

    tally(suite(CP))

    # G: the gateway import is torch-free
    code = (f"import sys; sys.path.insert(0, r'{BACKEND}'); import app.engine.ipc.core_process; "
            "print('torch' in sys.modules, 'rocm_pacing' in sys.modules)")
    r = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, timeout=180)
    g_ok = r.returncode == 0 and r.stdout.strip().splitlines()[-1:] == ["False False"]
    show("G importing core_process leaves torch and rocm_pacing out of sys.modules", g_ok, (r.stdout + r.stderr).strip()[-200:])
    passed += g_ok
    failures += not g_ok

    # H: static
    cp_probs = cp_static_problems(CP_SRC)
    show("H core_process: no kill or stop-by-name, no torch import, the precheck before the stop", not cp_probs, "; ".join(cp_probs))
    passed += not cp_probs
    failures += bool(cp_probs)
    ep_probs = endpoint_problems(MAIN_SRC)
    show("H manual_unload: 409s before the release, 5 s ack, no literal unloaded true, the claim cleared in finally, the three admissions refuse",
         not ep_probs, "; ".join(ep_probs))
    passed += not ep_probs
    failures += bool(ep_probs)

    # I: the real endpoint through the TestClient
    try:
        tally(endpoint_runtime(), prefix="")
    except Exception as exc:                                       # noqa: BLE001
        show("I the endpoint runtime checks ran", False, f"{type(exc).__name__}: {str(exc)[:200]}")
        failures += 1

    # J: mutants
    for label, old, new in CORE_MUTANTS:
        total += 1
        if CP_SRC.count(old) != 1:
            show(f"J {label}: mutant not applied (anchor count {CP_SRC.count(old)})", False)
            failures += 1
            continue
        mut = load_mutant(CP_SRC.replace(old, new))
        res = suite(mut)
        bad = [lbl for lbl, ok, _ in res if not ok]
        if mut.os.kills:
            bad.append(f"the mutant sent a kill {mut.os.kills} (recorded, not delivered)")
        show(f"J {label}: caught", bool(bad), (bad[0] if bad else "NOT CAUGHT"))
        caught += bool(bad)
        failures += not bad
    for label, old, new in STATIC_CORE_MUTANTS:
        total += 1
        if CP_SRC.count(old) != 1:
            show(f"J {label}: mutant not applied", False)
            failures += 1
            continue
        probs = cp_static_problems(CP_SRC.replace(old, new))
        show(f"J {label}: caught", bool(probs), (probs[0] if probs else "NOT CAUGHT"))
        caught += bool(probs)
        failures += not probs
    for label, build in ENDPOINT_MUTANTS:
        total += 1
        msrc = build(MAIN_SRC)
        if msrc == MAIN_SRC:
            show(f"J {label}: mutant not applied", False)
            failures += 1
            continue
        probs = endpoint_problems(msrc)
        show(f"J {label}: caught", bool(probs), (probs[0] if probs else "NOT CAUGHT"))
        caught += bool(probs)
        failures += not probs

    print()
    print(f"{passed} of {passed + failures} hold, {failures} failing; mutants caught {caught} of {total}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

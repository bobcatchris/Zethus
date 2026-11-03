"""Z-375 (bridge half) probe: what the gateway says when the core, the worker or the socket fails, and when the lease is held.

Z-375 asks for five scripted failures against a mock backend, with the Studio showing a named banner for each. This is the gateway's half:
what the real gateway (`backend/app/main.py` and `backend/app/ws/telemetry.py`, run as a server on an ephemeral port, a real WebSocket client
on `/ws/live`, real HTTP) puts on the wire and in its records when a stand-in worker fails in each of the five ways. Nothing in the Studio is
touched. The stand-in worker is a thread that reads the gateway's command queue the way `EngineWorker` does and emits what the real worker
emits in that failure (the event shapes are copied from `worker.py` and from the Z-100 core-death receipt). No engine, no card, no lease.

What a case asserts is of two kinds, and the output says which:

  [PIN]      what the gateway does today, asserted, so a change to it is a decision and not an accident; the mutants below turn these red
  [FINDING]  what a banner that names its cause needs and the gateway does not give it yet; the line is printed, not failed. `--strict` fails on
             every finding, which is the "fails before the change, passes after" the row asks for: it exits 1 today and 0 once the gateway says it

  1  the core exits during denoise      (worker emits the Z-100 `job_failed` text)
  2  the worker process dies mid-job    (the process stops answering `is_alive`; `watch_worker` runs)
  3  the gateway restarts with a job running (the hub's in-memory state is dropped, named here as the stand-in for a process restart, the way
     `probe_job_record_restart.py` does it; the durable records stay)
  4  the hardware lock is held at start (worker answers `job_rejected` "hardware lock held by PID n", worker.py line 1439)
  5  the socket drops mid-job and comes back (the job is not cancelled, the new socket's snapshot says where it stands)
  6  mutants: the gateway's source edited, one child run each, turn the named cases red

Run with `backend\\.venv\\Scripts\\python.exe tools/ops/probe_failure_modes.py [--strict] [--mutant NAME]`. CPU only.
"""
from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import queue
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

try:
    sys.stdout.reconfigure(errors="backslashreplace")
except Exception:
    pass

NATIVE_ID = "ltx-2.5-22b-distilled_diffusion_model_int8_convrot"
FAMILY = "ltx25_distilled"
CAPS = {"model.ltx25_distilled": "e2e_verified"}
FLAT_BLOCK = {"event": "worker_ready", "gpu": "AMD Radeon RX 7900 XTX", "backend": "rocm", "vendor": "AMD", "total_vram_mb": 24560.0}
CORE_DEATH = "ProtocolError: native core protocol: peer closed the channel mid-frame"   # the Z-100 receipt's text
LOCK_PID = 4242
PIN_RESULTS: list[tuple[str, bool]] = []
FINDINGS: list[tuple[str, bool]] = []                         # (text, the gateway gives it today)
CASE_OF: dict[str, str] = {}


def pin(case: str, name: str, ok: bool, detail: str = "") -> bool:
    label = f"{case}. {name}"
    PIN_RESULTS.append((label, bool(ok)))
    print(f"[{'PIN ' if ok else 'FAIL'}] {label}" + (f" - {detail}" if detail else ""), flush=True)
    return ok


def finding(case: str, name: str, given: bool, detail: str = "") -> bool:
    label = f"{case}. {name}"
    FINDINGS.append((label, bool(given)))
    print(f"[{'OK  ' if given else 'FIND'}] {label}" + (f" - {detail}" if detail else ""), flush=True)
    return given


# ---------------------------------------------------------------------------------------- the gateway under test
MUTANTS: dict[str, tuple[str, list[tuple[str, str]], list[str], str]] = {
    "no durable record": (
        "backend/app/ws/telemetry.py",
        [("                    job_records.record_terminal(record)", "                    pass")],
        ["1", "4b"], "a terminal job is not written to the durable record"),
    "worker exit unnamed": (
        "backend/app/main.py",
        [('    base = "engine worker process exited"\n', '    base = "worker error"\n')],
        ["2", "2c"], "the worker-exit event with other words"),
    "watch only broadcasts": (
        "backend/app/main.py",
        [("                    await self.hub.ingest(failed)\n", "                    await self.hub.broadcast_json(failed)\n")],
        ["2", "2b", "2c"], "watch_worker puts job_failed on the socket and records nothing (the Z-462 defect: a Prompt+ waiter sits out its idle bound)"),
    "exit code dropped": (
        "backend/app/main.py",
        [('    words = f"{base} ({detail})"\n', '    words = base\n')],
        ["2", "2b", "2c"], "the words without the exit code"),
    "no recall": (
        "backend/app/main.py",
        [('    recorded = job_records.recall(job_id)\n    if recorded is None:', '    recorded = None\n    if recorded is None:')],
        ["3"], "a finished job unknown after a restart (the durable record is not read)"),
    "stage events not forwarded": (
        "backend/app/ws/telemetry.py",
        [('    "stage_changed", "enhance_started",\n', "")],
        ["6"], "stage_changed and enhance_started kept off the socket (the state before Z-463)"),
    "stages not on the answer": (
        "backend/app/main.py",
        [('            "stages": state.hub.job_stages(job_id),', '            "stages_not": state.hub.job_stages(job_id),')],
        ["6"], "the 200 without its stages"),
    "snapshot without jobs": (
        "backend/app/ws/telemetry.py",
        [('"vram": self.state["last_vram"], "jobs": jobs}', '"vram": self.state["last_vram"], "jobs": []}')],
        ["5"], "a reconnecting socket gets no job records"),
    "no code on failures": (
        "backend/app/ws/telemetry.py",
        [("                evt[\"code\"] = code\n", "                pass\n")],
        ["1", "4b"], "the gateway adds no code beside the worker's words"),
    "door removed": (
        "backend/app/main.py",
        [("    await _refuse_if_hardware_locked()\n    job_id =", "    job_id =")],
        ["4"], "POST /generate queues the job and leaves the refusal to the worker"),
    "door refuses the worker's own lock": (
        "backend/app/main.py",
        [("    if holder == getattr(state.proc, \"pid\", None) or holder in await asyncio.to_thread(registered_worker_pids):\n        return\n", "")],
        ["4b"], "the door refuses when this engine's own worker (or a registered one) holds the lock"),
    "no interrupted marker": (
        "backend/app/ws/telemetry.py",
        [("                    job_records.record_started(record)\n", "                    pass\n")],
        ["3"], "a job started before a restart leaves nothing behind"),
    "restart answers 404 again": (
        "backend/app/main.py",
        [("        interrupted = job_records.recall_interrupted(job_id)\n", "        interrupted = None\n")],
        ["3"], "the interrupted answer is never given (the Z-375 finding as it stood)"),
    "step not on the record": (
        "backend/app/ws/telemetry.py",
        [("                        if evt.get(field) is not None:\n", "                        if False:\n")],
        ["5"], "step_progress's step and total are not kept on the job record"),
    "no elapsed in the snapshot": (
        "backend/app/ws/telemetry.py",
        [("                rec[\"elapsed_s\"] = round(", "                rec[\"elapsed_not\"] = round(")],
        ["5"], "a snapshot record never says how long the job has run"),
    "504 names the terminal event": (
        "backend/app/main.py",
        [('(state.hub.job_stages(job_id) or [None])[-1] or (state.hub.job_progress(job_id)', '(state.hub.job_progress(job_id)')],
        ["2c"], "the 504 reads '(last stage: job_failed)' again (the hub's last event, not the last named stage)"),
    "reject keeps the claim": (
        "backend/app/main.py",
        [('kind in ("job_completed", "job_failed", "job_cancelled", "job_rejected", "job_released"):',
          'kind in ("job_completed", "job_failed", "job_cancelled", "job_released"):')],
        ["4b"], "a rejected job leaves the claim in place"),
}


def load_gateway(mutant: str | None):
    """Import `app.main` (and `app.ws.telemetry`) from source, with a mutant's edit applied when one is named."""
    import app  # noqa: F401
    edits: dict[str, list[tuple[str, str]]] = {}
    if mutant:
        rel, pairs, _, _ = MUTANTS[mutant]
        edits[rel] = pairs

    def source(rel: str) -> str:
        text = (ROOT / rel).read_text(encoding="utf-8")
        for old, new in edits.get(rel, []):
            assert text.count(old) == 1, f"mutant {mutant!r}: the text it edits is not in {rel} exactly once: {old[:60]!r}"
            text = text.replace(old, new)
        return text

    if "backend/app/ws/telemetry.py" in edits:
        import app.ws  # noqa: F401
        path = BACKEND / "app" / "ws" / "telemetry.py"
        spec = importlib.util.spec_from_loader("app.ws.telemetry", loader=None, origin=str(path))
        telemetry = importlib.util.module_from_spec(spec)
        telemetry.__file__ = str(path)
        telemetry.__package__ = "app.ws"
        sys.modules["app.ws.telemetry"] = telemetry
        exec(compile(source("backend/app/ws/telemetry.py"), str(path), "exec"), telemetry.__dict__)
    path = BACKEND / "app" / "main.py"
    spec = importlib.util.spec_from_loader("app.main", loader=None, origin=str(path))
    module = importlib.util.module_from_spec(spec)
    module.__file__ = str(path)
    module.__package__ = "app"
    sys.modules["app.main"] = module
    exec(compile(source("backend/app/main.py"), str(path), "exec"), module.__dict__)
    return module


# ---------------------------------------------------------------------------------------- the stand-in worker and the server
class FakeProc:
    def __init__(self, pid: int):
        self.pid = pid
        self.alive = True
        self.exitcode = None

    def is_alive(self) -> bool:
        return self.alive

    def terminate(self) -> None:
        self.alive = False

    def join(self, timeout=None) -> None:
        pass


class StubLock:
    """Stands in for ZethusHardwareLock: the real one lives under %LOCALAPPDATA% on C:, which a probe must not touch."""

    def __init__(self):
        self.holder: int | None = None

    def status(self) -> dict:
        # the shape the real `ZethusHardwareLock.status()` publishes (worker.py line 136): `held_by`, never `pid`
        return {"lock": "ZethusHardwareLock", "held_by": self.holder, "held_by_me": False}

    def release(self) -> None:
        pass


class Harness:
    def __init__(self, gateway, store: Path):
        from app import job_records
        self.gateway = gateway
        self.state = gateway.state
        self.store = store
        job_records.STORE_DIR = store                           # durable records go under Temp/, never the repo's own folder
        self.script = lambda h, cmd: None
        self.cmds: list[dict] = []
        self.loop: asyncio.AbstractEventLoop | None = None
        self.stop = threading.Event()
        self.thread: threading.Thread | None = None
        self.proc_pid = 7001
        self.state.lock = StubLock()
        g = gateway
        g._discover_models = lambda: [{"model_id": NATIVE_ID, "runnable": True, "kind": "video", "engine_family": FAMILY, "role": "checkpoint"}]
        g._core_probe_now = lambda: CAPS
        from app.engine.ipc import routing
        routing.connected_core_capabilities = lambda *a, **k: CAPS
        h = self

        async def ensure(timeout: float = 25.0) -> bool:
            return h.state.proc is not None and h.state.proc.is_alive()
        self.state.ensure_worker = ensure
        self.start_server()
        self.worker = threading.Thread(target=self._serve, daemon=True)
        self.worker.start()

    # ---- server
    def start_server(self) -> None:
        import uvicorn
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        self.port = sock.getsockname()[1]
        sock.close()
        config = uvicorn.Config(self.gateway.app, host="127.0.0.1", port=self.port, lifespan="off", log_level="error")
        self.server = uvicorn.Server(config)
        ready = threading.Event()

        def run() -> None:
            async def main() -> None:
                self.loop = asyncio.get_running_loop()
                ready.set()
                await self.server.serve()
            asyncio.run(main())
        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()
        ready.wait(10)
        deadline = time.time() + 10
        while time.time() < deadline and not self.server.started:
            time.sleep(0.05)
        assert self.server.started, "the gateway did not start"

    def close(self) -> None:
        self.stop.set()
        self.server.should_exit = True
        if self.thread:
            self.thread.join(timeout=5)

    # ---- the stand-in worker
    def _serve(self) -> None:
        while not self.stop.is_set():
            try:
                cmd = self.state.cmd_q.get(timeout=0.02)
            except queue.Empty:
                continue
            self.cmds.append(cmd)
            if cmd.get("cmd") == "probe_vram":
                self.emit({"event": "vram_probe_reply", "probe_id": cmd.get("probe_id"), "vram_dedicated_mb": 100.0,
                           "vram_dedicated_os_mb": 300.0, "vram_dedicated_os_sampled": True})
            elif cmd.get("cmd") in ("generate", "enhance_prompt"):
                self.script(self, cmd)

    def emit(self, evt: dict) -> None:
        """One worker event into the gateway, the way the pump delivers it (the hub's ingest runs on the server's loop)."""
        evt.setdefault("ts", time.time())
        asyncio.run_coroutine_threadsafe(self.state.hub.ingest(evt), self.loop).result(10)

    def on_loop(self, factory):
        """Run a coroutine function on the server's loop and return its result (or the task it made)."""
        async def wrapper():
            return factory()
        return asyncio.run_coroutine_threadsafe(wrapper(), self.loop).result(10)

    # ---- the gateway's state, reset between cases
    def reset(self) -> None:
        st = self.state
        self.cmds.clear()
        self.script = lambda h, cmd: None
        st.cmd_q, st.evt_q = queue.Queue(), queue.Queue()
        st.active_job_id = None
        st.hub.job_status.clear()
        st.hub.state["worker"] = dict(FLAT_BLOCK)
        st.hub.state["last_vram"] = None
        st.hub.state["last_job"] = None
        st.lock.holder = None
        time.sleep(0.3)                                     # let the gateway see the last case's sockets close
        self.proc_pid += 1
        st.proc = FakeProc(self.proc_pid)
        for f in self.store.glob("*.json"):
            f.unlink(missing_ok=True)

    # ---- the client side
    def url(self, path: str) -> str:
        return f"http://127.0.0.1:{self.port}{path}"

    def http(self, method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.url(path), data=data, method=method, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                self.last_headers = {k.lower(): v for k, v in r.headers.items()}
                return r.status, json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as exc:
            self.last_headers = {k.lower(): v for k, v in exc.headers.items()}
            raw = exc.read()
            try:
                return exc.code, json.loads(raw or b"{}")
            except ValueError:
                return exc.code, {"raw": raw[:200].decode("utf-8", "replace")}

    def http_bounded(self, method: str, path: str, body: dict | None, seconds: float) -> tuple[int, dict, float]:
        """One call with its own deadline: (status, body, seconds taken). A call that outlives it reads (0, {}, seconds)."""
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.url(path), data=data, method=method, headers={"Content-Type": "application/json"})
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=seconds) as r:
                return r.status, json.loads(r.read() or b"{}"), time.time() - t0
        except urllib.error.HTTPError as exc:
            try:
                return exc.code, json.loads(exc.read() or b"{}"), time.time() - t0
            except ValueError:
                return exc.code, {}, time.time() - t0
        except Exception:
            return 0, {}, time.time() - t0

    def generate(self) -> tuple[int, dict]:
        return self.http("POST", "/api/v1/generate", {"model_id": NATIVE_ID, "prompt": "p", "resolution": "640x384", "frames": 17})

    def ws(self):
        from websockets.sync.client import connect
        return connect(f"ws://127.0.0.1:{self.port}/ws/live", open_timeout=10)

    @staticmethod
    def drain(sock, seconds: float) -> list[dict]:
        out, end = [], time.time() + seconds
        while time.time() < end:
            try:
                msg = sock.recv(timeout=max(0.05, end - time.time()))
            except (TimeoutError, Exception):
                break
            if isinstance(msg, str):
                try:
                    out.append(json.loads(msg))
                except ValueError:
                    pass
        return out

    def durable(self, job_id: str) -> dict | None:
        from app import job_records
        return job_records.recall(job_id)

    def marker(self, job_id: str) -> dict | None:
        """The non-terminal file a started job leaves (Z-375), read raw."""
        path = self.store / f"{''.join(c for c in job_id if c.isalnum() or c in '-_')}.json"
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None


def started(h: Harness, cmd: dict, steps: int = 3) -> str:
    job_id = cmd.get("job_id") or "?"
    h.emit({"event": "job_started", "job_id": job_id, "family": FAMILY})
    for i in range(1, steps + 1):
        h.emit({"event": "step_progress", "job_id": job_id, "step": i, "total_steps": 8, "stage": "denoise"})
    return job_id


def events_of(frames: list[dict], kind: str) -> list[dict]:
    return [f for f in frames if f.get("event") == kind]


def has_code(evt: dict | None) -> bool:
    evt = evt or {}
    return any(str(evt.get(k) or "").upper() == "NATIVE_CORE_DISCONNECTED" for k in ("code", "error_code", "kind"))


# ---------------------------------------------------------------------------------------- the five failures
def case_1(h: Harness) -> None:
    """The core exits during denoise: the worker lands a terminal job_failed naming the disconnect (Z-100)."""
    h.reset()
    h.script = lambda hh, cmd: (started(hh, cmd), hh.emit({"event": "job_failed", "job_id": cmd["job_id"], "error": CORE_DEATH}))
    sock = h.ws()
    h.drain(sock, 0.3)
    status, body = h.generate()
    job_id = body.get("job_id")
    frames = h.drain(sock, 1.5)
    sock.close()
    failed = (events_of(frames, "job_failed") or [None])[0]
    code, record = h.http("GET", f"/api/v1/jobs/{job_id}")
    pin("1", "POST /generate queued the job (200) and the socket carried its steps and then a job_failed with the worker's own words",
        status == 200 and len(events_of(frames, "step_progress")) == 3 and failed is not None and failed.get("error") == CORE_DEATH,
        f"{status} steps={len(events_of(frames, 'step_progress'))} failed={failed and failed.get('error')}")
    pin("1", "the job record says failed with the same words and the durable record holds it (a reload and a restart can read it)",
        code == 200 and record.get("status") == "failed" and record.get("error") == CORE_DEATH
        and (h.durable(job_id) or {}).get("status") == "failed", f"{code} {record.get('status')}")
    pin("1", "the claim is released and the gateway still reports ok (the worker lives; only the core went)",
        h.state.active_job_id is None and h.http("GET", "/api/v1/system/health")[1].get("status") == "ok")
    pin("1", "Z-375: the failure carries NATIVE_CORE_DISCONNECTED beside the worker's words, on the event and on the job record (the Studio's "
        "`coreDisconnect.ts` prefers an explicit code), and the durable record holds it",
        has_code(failed) and has_code(record) and has_code(h.durable(job_id)), f"event keys {sorted(failed or {})}")
    ceiling = "native core refused the decode: a latent of 91 x 32 x 52 needs a tensor of 2457075712 elements; decode it in tiles"
    h.reset()
    h.script = lambda hh, cmd: (started(hh, cmd, steps=1), hh.emit({"event": "job_failed", "job_id": cmd["job_id"], "error": ceiling}))
    sock = h.ws()
    h.drain(sock, 0.3)
    status, body = h.generate()
    frames = h.drain(sock, 1.0)
    sock.close()
    other = (events_of(frames, "job_failed") or [{}])[0]
    pin("1", "Z-375: a refusal that only names the native core (an over-ceiling decode) gets NO disconnect code: the words stay, the code is absent",
        other.get("error") == ceiling and not other.get("code") and not h.http("GET", f"/api/v1/jobs/{body.get('job_id')}")[1].get("code"),
        f"code={other.get('code')!r}")


def worker_dies(h: Harness, exitcode, seconds: float = 3.2) -> dict:
    """One worker death mid-job under the real `watch_worker`: what the socket, the job record, the durable record and health say."""
    h.reset()
    pid = h.state.proc.pid

    def script(hh: Harness, cmd: dict) -> None:
        started(hh, cmd)
        hh.state.proc.exitcode = exitcode
        hh.state.proc.alive = False                         # the process is gone: no terminal event will ever come from it

    h.script = script
    watch = h.on_loop(lambda: asyncio.get_running_loop().create_task(h.state.watch_worker()))
    sock = h.ws()
    h.drain(sock, 0.3)
    status, body = h.generate()
    job_id = body.get("job_id")
    frames = h.drain(sock, seconds)
    sock.close()
    h.loop.call_soon_threadsafe(watch.cancel)
    failed = (events_of(frames, "job_failed") or [None])[0]
    code, record = h.http("GET", f"/api/v1/jobs/{job_id}")
    health = h.http("GET", "/api/v1/system/health")[1]
    return {"pid": pid, "frames": frames, "failed": failed, "code": code, "record": record, "health": health, "job_id": job_id, "n_failed": len(events_of(frames, "job_failed"))}


def case_2(h: Harness) -> None:
    """The worker process dies mid-job: nobody emits a terminal event; `watch_worker` is the only witness."""
    r = worker_dies(h, 3221225477)                          # 0xC0000005, a Windows access violation
    pid, frames, failed, code, record, health, job_id = (r[k] for k in ("pid", "frames", "failed", "code", "record", "health", "job_id"))
    pin("2", "watch_worker lands one job_failed 'engine worker process exited ...' on the socket and releases the claim within about 1 s",
        r["n_failed"] == 1 and failed is not None and str(failed.get("error")).startswith("engine worker process exited") and h.state.active_job_id is None,
        f"failed={failed and failed.get('error')} claim={h.state.active_job_id}")
    pin("2", "health then reads degraded with the dead worker's pid (a banner can say the engine is down)",
        health.get("status") == "degraded" and health.get("worker_pid") == pid, f"{health.get('status')} pid={health.get('worker_pid')}")
    pin("2", "nothing respawns the worker without a request (the next POST /generate or PUT /settings does)",
        not h.state.proc.is_alive() and not events_of(frames, "worker_ready"))
    pin("2", "Z-462: the job record says failed with the same words, so `GET /api/v1/jobs/{id}` agrees with the socket (it read 'running' before)",
        record.get("status") == "failed" and record.get("error") == (failed or {}).get("error"), f"GET job -> {code} status={record.get('status')!r}")
    pin("2", "Z-462: the failure is durable: a gateway restart can still read 'failed' (it was a 404 before)",
        (h.durable(job_id) or {}).get("status") == "failed", f"durable={h.durable(job_id) and h.durable(job_id).get('status')}")
    pin("2", "Z-462: the words carry the exit code in decimal and hex (a Windows status), and the event carries it as a number and the worker's pid",
        "exit code 3221225477 (0xC0000005)" in str((failed or {}).get("error")) and (failed or {}).get("exit_code") == 3221225477
        and (failed or {}).get("worker_pid") == pid, f"error={failed and failed.get('error')!r}")


def case_2b(h: Harness) -> None:
    """The worker is killed by a signal (the code is negative on POSIX), and a worker whose code cannot be read."""
    r = worker_dies(h, -9, seconds=2.6)
    failed = r["failed"] or {}
    pin("2b", "a signal death says which signal: 'killed by signal 9, exit code -9', in the event and in the job record",
        "killed by signal 9, exit code -9" in str(failed.get("error")) and r["record"].get("error") == failed.get("error"), str(failed.get("error")))
    r = worker_dies(h, None, seconds=2.6)
    failed = r["failed"] or {}
    pin("2b", "an exit code that cannot be read says so ('exit code not available') and `exit_code` is null: it does not guess",
        "exit code not available" in str(failed.get("error")) and failed.get("exit_code") is None and r["record"].get("status") == "failed", str(failed.get("error")))
    r = worker_dies(h, 1, seconds=2.6)
    pin("2b", "a plain exit code 1 reads 'exit code 1' with no hex", "(exit code 1)" in str((r["failed"] or {}).get("error")), str((r["failed"] or {}).get("error")))


def case_2c(h: Harness) -> None:
    """The worker process dies while a Prompt+ call is waiting on it: the waiter must be released by the death, not by the 90 s idle bound."""
    h.reset()
    pid = h.state.proc.pid
    LOAD = "Prompt+: loading prompt enhancer"

    def script(hh: Harness, cmd: dict) -> None:
        hh.emit({"event": "stage_changed", "job_id": cmd["job_id"], "stage": LOAD})
        time.sleep(0.3)                                      # the load is under way; then the process is gone
        hh.state.proc.exitcode = 3221225477
        hh.state.proc.alive = False

    h.script = script
    watch = h.on_loop(lambda: asyncio.get_running_loop().create_task(h.state.watch_worker()))
    status, body, took = h.http_bounded("POST", "/api/v1/prompt/enhance", {"prompt": "a lighthouse", "mode": "text"}, 12.0)
    h.loop.call_soon_threadsafe(watch.cancel)
    detail = str(body.get("detail"))
    job_id = next((k for k in h.state.hub.job_status if "enh_" in k), None)
    code, record = h.http("GET", f"/api/v1/jobs/{job_id}") if job_id else (0, {})
    health = h.http("GET", "/api/v1/system/health")[1]
    pin("2c", "the waiter is released by the death: the call answers within 8 s (the idle bound is 90 s; a call still waiting at 12 s reads status 0)",
        status != 0 and took < 8.0, f"status={status} after {took:.1f} s")
    pin("2c", "it answers 504 'Prompt enhancement did not finish' with the worker's own words, exit code in decimal and hex",
        status == 504 and detail.startswith("Prompt enhancement did not finish: engine worker process exited")
        and "exit code 3221225477 (0xC0000005)" in detail, detail)
    pin("2c", "Z-463: the 504 names the last stage the job named (the load), not the terminal event: '(last stage: Prompt+: loading prompt enhancer)'",
        detail.endswith(f"(last stage: {LOAD})") and "job_failed" not in detail, detail)
    pin("2c", "the claim and the waiting future are released, so the next Prompt+ or generate is not refused as 'a job is already running'",
        h.state.active_job_id is None and not h.state.pending_enhancements, f"claim={h.state.active_job_id} pending={list(h.state.pending_enhancements)}")
    pin("2c", "the Prompt+ job's own record says failed with the same words, durable, and health reads degraded with the dead pid",
        record.get("status") == "failed" and "0xC0000005" in str(record.get("error")) and (h.durable(job_id) or {}).get("status") == "failed"
        and health.get("status") == "degraded" and health.get("worker_pid") == pid, f"{code} {record.get('status')} health={health.get('status')}")


def case_3(h: Harness) -> None:
    """The gateway restarts with a job running: the hub's in-memory state is gone, the durable records stay."""
    h.reset()
    h.script = lambda hh, cmd: started(hh, cmd)             # running, never finishes
    status, body = h.generate()
    running = body.get("job_id")
    early = h.ws()
    h.drain(early, 0.2)
    early.close()
    h.emit({"event": "job_started", "job_id": "zethus_job_done_before", "family": FAMILY})
    h.emit({"event": "job_completed", "job_id": "zethus_job_done_before", "result": {"video_url": "/outputs/videos/x.mp4", "frames": 17}})
    time.sleep(0.3)
    before = h.http("GET", f"/api/v1/jobs/{running}")[1].get("status")
    marker_before = h.marker(running)
    h.state.hub.job_status.clear()                          # the restart, named: a fresh process starts with no in-memory job records
    h.state.active_job_id = None
    code_run, body_run = h.http("GET", f"/api/v1/jobs/{running}")
    code_done, body_done = h.http("GET", "/api/v1/jobs/zethus_job_done_before")
    code_none, body_none = h.http("GET", "/api/v1/jobs/zethus_job_never_existed")
    sock = h.ws()
    snap = h.drain(sock, 0.5)
    sock.close()
    snapshot = (events_of(snap, "snapshot") or [{}])[0]
    pin("3", "before the restart the running job reads running (control)", before == "running", str(before))
    pin("3", "a job that FINISHED before the restart answers from the durable record (Z-305)",
        code_done == 200 and body_done.get("status") == "completed" and body_done.get("source") == "durable record", f"{code_done} {body_done.get('source')}")
    pin("3", "Z-375: a started job leaves a non-terminal marker in the durable store (status running, when it started)",
        (marker_before or {}).get("status") == "running" and bool((marker_before or {}).get("started_ts")), f"marker={marker_before}")
    pin("3", "Z-375: a job that was RUNNING at the restart answers 200 `interrupted` from the durable record, in words that say the gateway restarted",
        code_run == 200 and body_run.get("status") == "interrupted" and body_run.get("source") == "durable record"
        and body_run.get("interrupted") is True and "restarted" in str(body_run.get("error")), f"{code_run} {body_run}")
    pin("3", "Z-375: the interrupted answer cannot be read as running by the Studio (`reattach.ts` maps status then event: neither `interrupted` nor "
        "`job_interrupted` is a running word), and an id that never existed still answers 404 'unknown job_id'",
        body_run.get("event") == "job_interrupted" and body_run.get("status") not in ("running", "queued", "started")
        and code_none == 404 and str(body_none.get("detail")).startswith("unknown job_id"), f"event={body_run.get('event')!r} never-existed {code_none}")
    pin("3", "the new socket's snapshot lists no job for it (nothing says a job was in flight)", snapshot.get("jobs") == [], f"jobs={snapshot.get('jobs')}")
    h.emit({"event": "job_cancelled", "job_id": running})
    time.sleep(0.2)
    pin("3", "Z-375: the terminal record replaces the marker (a job that ends after being marked answers its real end, not 'interrupted')",
        (h.durable(running) or {}).get("status") == "cancelled" and h.http("GET", f"/api/v1/jobs/{running}")[1].get("status") == "cancelled", "")


def case_4(h: Harness) -> None:
    """The hardware lock is held at start: the worker's own refusal (worker.py line 1437 to 1439), seen through the gateway."""
    h.reset()
    h.state.lock.holder = LOCK_PID
    h.script = lambda hh, cmd: hh.emit({"event": "job_rejected", "job_id": cmd["job_id"], "reason": f"hardware lock held by PID {LOCK_PID}"})
    health_before = h.http("GET", "/api/v1/system/health")[1]
    sock = h.ws()
    h.drain(sock, 0.3)
    status, body = h.generate()
    door_headers = dict(h.last_headers)
    job_id = body.get("job_id")
    frames = h.drain(sock, 1.2)
    sock.close()
    rejected = (events_of(frames, "job_rejected") or [None])[0]
    code, record = h.http("GET", f"/api/v1/jobs/{job_id}")
    pin("4", "health shows the lock and its holder before anything is sent (a banner can name the holder): `held_by`, the real status shape "
        "(an earlier version of this pin read `pid`, a key the real lock never publishes)",
        (health_before.get("hardware_lock") or {}).get("held_by") == LOCK_PID, f"hardware_lock={health_before.get('hardware_lock')}")
    headers = door_headers
    pin("4", "Z-375: POST /generate is refused at the door with 423, the holder's PID in the words, the code in `X-Zethus-Code`, and NOTHING queued "
        "(no command reached the worker, no claim, no job record)",
        status == 423 and f"PID {LOCK_PID}" in str(body.get("detail")) and not h.cmds and h.state.active_job_id is None
        and not h.state.hub.job_status and rejected is None and headers.get("x-zethus-code") == "HARDWARE_LOCK_HELD",
        f"{status} {body.get('detail')} cmds={len(h.cmds)} headers={headers.get('x-zethus-code')}")
    # the race the door cannot close: the lock is free when the POST arrives and taken before the worker starts the job
    h.reset()
    h.script = lambda hh, cmd: hh.emit({"event": "job_rejected", "job_id": cmd["job_id"], "reason": f"hardware lock held by PID {LOCK_PID}"})
    sock = h.ws()
    h.drain(sock, 0.3)
    status, body = h.generate()
    job_id = body.get("job_id")
    frames = h.drain(sock, 1.2)
    sock.close()
    rejected = (events_of(frames, "job_rejected") or [None])[0]
    code, record = h.http("GET", f"/api/v1/jobs/{job_id}")
    pin("4b", "the worker's own refusal (the race) still works: 200 queued, then job_rejected naming the holder with HARDWARE_LOCK_HELD beside the words",
        status == 200 and rejected is not None and f"PID {LOCK_PID}" in str(rejected.get("reason")) and rejected.get("code") == "HARDWARE_LOCK_HELD",
        f"{status} rejected={rejected and rejected.get('reason')} code={rejected and rejected.get('code')}")
    pin("4b", "the job record says rejected with the holder's words and the code, durable, and the claim is released",
        record.get("status") == "rejected" and f"PID {LOCK_PID}" in str(record.get("error")) and record.get("code") == "HARDWARE_LOCK_HELD"
        and (h.durable(job_id) or {}).get("status") == "rejected" and (h.durable(job_id) or {}).get("code") == "HARDWARE_LOCK_HELD"
        and h.state.active_job_id is None, f"{code} {record.get('status')} claim={h.state.active_job_id}")
    # holders the door must NOT refuse for: this engine's own worker, and any registered worker (its own orphan cleanup deals with it)
    h.reset()
    h.script = lambda hh, cmd: started(hh, cmd, steps=1)
    h.state.lock.holder = h.state.proc.pid
    own_status, _ = h.generate()
    h.reset()
    h.script = lambda hh, cmd: started(hh, cmd, steps=1)
    h.state.lock.holder = LOCK_PID
    real = h.gateway.registered_worker_pids
    h.gateway.registered_worker_pids = lambda: {LOCK_PID}
    try:
        registered_status, _ = h.generate()
    finally:
        h.gateway.registered_worker_pids = real
    pin("4b", "the door does not refuse for this engine's own worker or for any registered worker: both POSTs answer 200 (the worker's orphan "
        "cleanup and its own lock check still decide)", own_status == 200 and registered_status == 200, f"own={own_status} registered={registered_status}")


def case_5(h: Harness) -> None:
    """The socket drops mid-job and comes back: the job must not be cancelled, and the new socket must learn where the job stands."""
    h.reset()
    gate = threading.Event()
    box: dict = {}

    def script(hh: Harness, cmd: dict) -> None:
        box["job"] = started(hh, cmd, steps=2)
        gate.wait(10)                                        # the job runs on while the socket is away
        hh.emit({"event": "step_progress", "job_id": cmd["job_id"], "step": 8, "total_steps": 8, "stage": "denoise"})
        hh.emit({"event": "job_completed", "job_id": cmd["job_id"], "result": {"video_url": "/outputs/videos/y.mp4", "frames": 17, "family": FAMILY}})

    h.script = script
    a = h.ws()
    h.drain(a, 0.3)
    status, body = h.generate()
    job_id = body.get("job_id")
    h.drain(a, 0.8)
    clients_before = len(h.state.hub._clients)
    a.close()                                               # the drop
    time.sleep(0.4)
    clients_dropped = len(h.state.hub._clients)
    b = h.ws()
    snap_mid = (events_of(h.drain(b, 0.5), "snapshot") or [{}])[0]
    gate.set()
    got = h.drain(b, 1.0)
    b.close()
    c = h.ws()
    snap_end = (events_of(h.drain(c, 0.5), "snapshot") or [{}])[0]
    c.close()
    mid = next((j for j in snap_mid.get("jobs", []) if j.get("job_id") == job_id), None)
    end = next((j for j in snap_end.get("jobs", []) if j.get("job_id") == job_id), None)
    pin("5", "the gateway noticed the drop (one client before, none after) and the job was not cancelled by it",
        clients_before == 1 and clients_dropped == 0 and not any(c.get("cmd") == "cancel" for c in h.cmds),
        f"clients {clients_before}->{clients_dropped} cmds={[c.get('cmd') for c in h.cmds]}")
    pin("5", "a socket that comes back mid-job gets a snapshot that lists the job as running",
        mid is not None and mid.get("status") == "running", f"{mid and mid.get('status')}")
    pin("5", "the same socket then receives the job's completion live",
        bool(events_of(got, "job_completed")), f"events={[g.get('event') for g in got]}")
    pin("5", "a socket that comes back AFTER the job ended gets the terminal record with its output in the snapshot",
        end is not None and end.get("status") == "completed" and end.get("video_url") == "/outputs/videos/y.mp4", f"{end and end.get('status')}")
    pin("5", "Z-375: the snapshot's record of a running job says which step it is at and of how many, and how long it has run (a banner can say "
        "'reconnected, step 2 of 8, running for n s' without waiting for the next event)",
        mid is not None and mid.get("step") == 2 and mid.get("total_steps") == 8 and isinstance(mid.get("elapsed_s"), (int, float))
        and mid["elapsed_s"] >= 0 and bool(mid.get("started_ts")), f"snapshot record keys {sorted(mid or {})} step={mid and mid.get('step')} elapsed={mid and mid.get('elapsed_s')}")
    pin("5", "...and the terminal snapshot record carries no `elapsed_s` (a finished job is not 'running for')",
        end is not None and "elapsed_s" not in end, f"{sorted(end or {})}")


def case_6(h: Harness) -> None:
    """Z-463: a cold Prompt+ call (not one of the five failures: the words its wait is made of), through the real endpoint and a real socket."""
    h.reset()
    LOAD = "Prompt+: loading prompt enhancer"

    def script(hh: Harness, cmd: dict) -> None:
        jid = cmd["job_id"]
        hh.emit({"event": "stage_changed", "job_id": jid, "stage": LOAD})
        hh.emit({"event": "stage_changed", "job_id": jid, "heartbeat": True, "stage": f"{LOAD} (still working, 10 s)"})
        hh.emit({"event": "step_progress", "job_id": jid, "step": 1, "total_steps": 40, "unit": "tokens", "stage": "Prompt+: writing"})
        hh.emit({"event": "job_completed", "job_id": jid, "result": {"text": "a rewritten prompt", "seconds": 3.0}})

    h.script = script
    live = h.ws()
    h.drain(live, 0.3)
    status, body = h.http("POST", "/api/v1/prompt/enhance", {"prompt": "a lighthouse", "mode": "text"})
    frames = h.drain(live, 1.0)
    live.close()
    kinds = [f.get("event") for f in frames if f.get("job_id") == body.get("job_id")]
    pin("6", "the socket carries the call's own words in order: the id announcement, the load, its beat, then the token step",
        kinds == ["enhance_started", "stage_changed", "stage_changed", "step_progress", "job_completed"], str(kinds))
    pin("6", "the 200 carries the enhanced prompt and `stages` names the load after tokens ran; `last_stage` is still the last one",
        status == 200 and body.get("enhanced_prompt") == "a rewritten prompt"
        and body.get("stages") == ["queued", LOAD, "Prompt+: writing"], f"{status} {body.get('stages')}")
    pin("6", "`last_stage` on a 200 reads 'job_completed': the hub's last event for the job is the terminal one, which names no stage and falls back to "
        "its own name (so `last_stage` never could name the load on a success; `stages` can). Pinned so the day it changes is a decision",
        body.get("last_stage") == "job_completed", f"last_stage={body.get('last_stage')!r}")
    late = h.ws()
    got = h.drain(late, 0.6)
    late.close()
    snapshot = (events_of(got, "snapshot") or [{}])[0]
    pin("6", "a socket that connects after the call gets a snapshot and no replayed stage (no stale stage reaches a late client)",
        bool(snapshot) and not events_of(got, "stage_changed") and not events_of(got, "enhance_started"), f"late events {[g.get('event') for g in got]}")


CASES = {"1": case_1, "2": case_2, "2b": case_2b, "2c": case_2c, "3": case_3, "4": case_4, "5": case_5, "6": case_6}


def run_cases(mutant: str | None) -> int:
    gateway = load_gateway(mutant)
    store = ROOT / "Temp" / "proof" / f"z375_records_{int(time.time())}_{mutant is not None}"
    store.mkdir(parents=True, exist_ok=True)
    h = Harness(gateway, store)
    try:
        for key, fn in CASES.items():
            print(f"\n== case {key}: {fn.__doc__.splitlines()[0]}", flush=True)
            try:
                fn(h)
            except Exception as exc:                        # noqa: BLE001 - a crashed case is a red case, named
                pin(key, "the case ran to its end", False, f"{type(exc).__name__}: {exc}"[:200])
    finally:
        h.close()
        shutil.rmtree(store, ignore_errors=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict", action="store_true", help="fail on every finding (red today, green once the gateway says it)")
    ap.add_argument("--mutant", default=None)
    ap.add_argument("--no-mutants", action="store_true")
    args = ap.parse_args()
    run_cases(args.mutant)
    red = [n for n, ok in PIN_RESULTS if not ok]
    open_findings = [n for n, given in FINDINGS if not given]
    print(f"\npins: {len(PIN_RESULTS) - len(red)} of {len(PIN_RESULTS)} hold; findings: {len(open_findings)} of {len(FINDINGS)} not yet given by the gateway")
    if args.mutant:
        print("RED CASES: " + ",".join(sorted({n.split('.')[0] for n in red})))
        return 1 if red else 0
    if not args.no_mutants:
        print("\n-- mutants (the gateway's source edited, one child each; each must turn its named cases red)")
        for name, (_, _, cases, why) in MUTANTS.items():
            proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--mutant", name], capture_output=True, text=True, timeout=180)
            line = next((ln for ln in proc.stdout.splitlines() if ln.startswith("RED CASES:")), "RED CASES: ")
            reds = set(filter(None, line.split(":", 1)[1].strip().split(",")))
            ok = proc.returncode == 1 and set(cases) <= reds
            pin("M", f"MUTANT [{name}: {why}] turns case {','.join(cases)} red", ok, f"red cases {sorted(reds)}")
        red = [n for n, ok in PIN_RESULTS if not ok]
    print(("ALL PINS HOLD" if not red else f"{len(red)} PIN(S) RED") + (f"; strict: {len(open_findings)} finding(s) open" if args.strict else ""))
    if red:
        return 1
    return 1 if (args.strict and open_findings) else 0


if __name__ == "__main__":
    sys.exit(main())

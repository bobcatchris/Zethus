"""Z-412 (a) follow-up probe: a pre-job recycle neither fails the job it serves nor leaves a second worker.

The gate stops the worker while the job's claim on `active_job_id` is held. `watch_worker` runs once a second in
the gateway's own loop and reads "the process is dead and a job is active" as a crash: it clears the claim and
broadcasts `job_failed`. A recycle passes through exactly that state (the old process is gone, the replacement is not
started yet; `recycle_worker` notices the exit at its next 50 ms poll), so a watcher poll that lands there fails the
job the gateway is about to queue and reopens the 409 gate while that job runs.

The probe runs the REAL `generate()`, `recycle_worker`, `ensure_worker` and `watch_worker` in ONE event loop (as the
gateway does: httpx's ASGI transport, no second loop), over a stand-in `Process` class and a stand-in worker that boots
in 1.6 s and answers the command queue. The watcher's one-second poll is shortened to 10 ms by an edit of the
gateway's source text, as the heartbeat probe injects a short idle bound: a one-second poll lands in the 50 ms window
about one recycle in twenty, which a probe cannot wait for.

  A  three native jobs in a row over workers holding 2,500 MB: each is recycled once (one replacement started,
     one process alive), the watcher broadcasts no `job_failed`, each claim is still its job's when the job is queued
  B  a second request while the first is being recycled and the new worker boots: 409, no third process, the first
     job queued once, on the new worker
  C  a mutant (the watcher blind to the recycle flag removed, run in a child) turns A red
  D  the gateway stays torch-free

Hygiene only: the gateway's own decisions against stand-in processes; no engine, no card. Run with
backend\\.venv\\Scripts\\python.exe.
"""
from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import queue
import subprocess
import sys
import threading
import time
import types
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
FLAT_BLOCK = {"event": "worker_ready", "gpu": "AMD Radeon RX 7900 XTX", "backend": "rocm", "vendor": "AMD",
              "total_vram_mb": 24560.0}
BOOT_S = 1.2
WATCH_POLL_OLD = "            await asyncio.sleep(1.0)\n            if self.proc is not None and not self.proc.is_alive()"
WATCH_POLL_FAST = "            await asyncio.sleep(0.01)\n            if self.proc is not None and not self.proc.is_alive()"

results: list[tuple[str, bool]] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append((name, bool(ok)))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return ok


MUTANTS = {
    "watcher blind to recycle": (
        [("and self.active_job_id and not self.recycling:", "and self.active_job_id:")],
        "A", "the watcher treating the recycle's stopped worker as a crash"),
}


def load_gateway(mutant: str | None):
    import app  # noqa: F401
    path = BACKEND / "app" / "main.py"
    src = path.read_text(encoding="utf-8")
    assert src.count(WATCH_POLL_OLD) == 1, "the watcher's poll line is not where the probe expects it"
    src = src.replace(WATCH_POLL_OLD, WATCH_POLL_FAST)
    if mutant:
        for old, new in MUTANTS[mutant][0]:
            assert src.count(old) == 1, f"mutant {mutant!r}: text not in main.py once: {old[:70]!r}"
            src = src.replace(old, new)
    spec = importlib.util.spec_from_loader("app.main", loader=None, origin=str(path))
    module = importlib.util.module_from_spec(spec)
    module.__file__ = str(path)
    sys.modules["app.main"] = module
    exec(compile(src, str(path), "exec"), module.__dict__)
    return module


class FakeProc:
    """What `ctx.Process(...)` returns: starts, boots, serves the command queue, dies on shutdown or terminate."""

    def __init__(self, harness: "Harness", os_mb: float, boot_s: float):
        self.h, self.os_mb, self.boot_s = harness, os_mb, boot_s
        self.alive = False
        self.number = 0

    def start(self) -> None:
        self.alive = True
        self.h.spawned.append(self)
        self.number = len(self.h.spawned)
        threading.Thread(target=self._life, daemon=True).start()

    def is_alive(self) -> bool:
        return self.alive

    def terminate(self) -> None:
        self.alive = False

    def join(self, timeout=None) -> None:
        time.sleep(0.02)

    def _life(self) -> None:
        h = self.h
        deadline = time.monotonic() + self.boot_s
        while self.alive and time.monotonic() < deadline:
            time.sleep(0.01)
        if not self.alive:
            return
        h.state.hub.state["worker"] = dict(FLAT_BLOCK)         # the pump's worker_ready, as the hub records it
        while self.alive:
            try:
                cmd = h.state.cmd_q.get(timeout=0.02)
            except queue.Empty:
                continue
            h.log.append((self.number, cmd))
            if cmd.get("cmd") == "probe_vram":
                h.state.on_event({"event": "vram_probe_reply", "probe_id": cmd.get("probe_id"),
                                  "vram_dedicated_os_mb": self.os_mb, "vram_dedicated_os_sampled": True})
            elif cmd.get("cmd") == "shutdown":
                time.sleep(0.1)
                self.alive = False


class Harness:
    def __init__(self, gateway):
        self.gateway = gateway
        self.state = gateway.state
        self.spawned: list[FakeProc] = []
        self.log: list = []
        self.broadcasts: list[dict] = []

    async def reset(self, first_os_mb: float) -> None:
        from app.engine.ipc import routing
        g, st = self.gateway, self.state
        for p in self.spawned:
            p.alive = False
        await asyncio.sleep(0.15)
        self.spawned.clear()
        self.log.clear()
        self.broadcasts.clear()
        st.cmd_q, st.evt_q = queue.Queue(), queue.Queue()
        st.active_job_id = None
        getattr(st, "pending_probes", {}).clear()
        st.hub.state["worker"] = None
        st.hub.state["last_vram"] = None
        st.pump_task = types.SimpleNamespace(done=lambda: False)     # the pump is not under test
        g._discover_models = lambda: [{"model_id": NATIVE_ID, "runnable": True, "kind": "video",
                                       "engine_family": FAMILY, "role": "checkpoint"}]
        g._core_probe_now = lambda: CAPS
        routing.connected_core_capabilities = lambda *a, **k: CAPS
        g.kill_orphan_workers = lambda *a, **k: []       # the real sweep spares a live gateway's workers
        harness = self

        class Ctx:
            def Process(self, target=None, args=(), daemon=False):
                return FakeProc(harness, 300.0, BOOT_S)

            def Queue(self):                            # Z-425: every spawn after the first gets fresh queues
                return queue.Queue()
        st.ctx = Ctx()

        async def broadcast(evt):
            self.broadcasts.append(evt)
        st.hub.broadcast_json = broadcast
        first = FakeProc(self, first_os_mb, 0.0)
        first.start()
        st.proc = first
        for _ in range(300):
            if st.hub.state.get("worker") is not None:
                break
            await asyncio.sleep(0.01)

    def alive_count(self) -> int:
        return sum(1 for p in self.spawned if p.alive)

    def jobs(self) -> list:
        return [(n, c) for n, c in self.log if c.get("cmd") == "generate"]

    def shutdowns(self) -> int:
        return sum(1 for _, c in self.log if c.get("cmd") == "shutdown")


def body() -> dict:
    return {"model_id": NATIVE_ID, "prompt": "p", "resolution": "640x384", "frames": 17}


async def case_a(h: Harness, client) -> None:
    bad: list[str] = []
    for round_no in range(1, 4):
        await h.reset(first_os_mb=2500.0)
        r = await client.post("/api/v1/generate", json=body())
        await asyncio.sleep(0.4)
        job_id = r.json().get("job_id") if r.status_code == 200 else None
        failed = [b for b in h.broadcasts if b.get("event") == "job_failed"]
        if not (r.status_code == 200 and len(h.spawned) == 2 and h.alive_count() == 1):
            bad.append(f"round {round_no}: {r.status_code} starts={len(h.spawned)} alive={h.alive_count()}")
        if failed or h.state.active_job_id != job_id or len(h.jobs()) != 1 or h.jobs()[0][0] != 2:
            bad.append(f"round {round_no}: job_failed={len(failed)} claim={h.state.active_job_id!r} job={job_id!r} "
                       f"jobs={[n for n, _ in h.jobs()]}")
    check("A. three native jobs over 2,500 MB workers: each recycled once, one process alive, the watcher failed no job, "
          "each claim still its job's and the job on the new worker", not bad, "; ".join(bad) or "3 rounds clean")


async def case_b(h: Harness, client) -> None:
    await h.reset(first_os_mb=2500.0)
    first = asyncio.create_task(client.post("/api/v1/generate", json=body()))
    for _ in range(500):
        if h.shutdowns():
            break
        await asyncio.sleep(0.01)
    await asyncio.sleep(0.5)                             # the new worker is booting now
    second = await client.post("/api/v1/generate", json=body())
    first_r = await first
    await asyncio.sleep(0.3)
    check("B. a second request while the new worker boots is refused 409, no third process is started",
          second.status_code == 409 and len(h.spawned) == 2 and h.alive_count() == 1,
          f"second={second.status_code} starts={len(h.spawned)} alive={h.alive_count()}")
    check("B. ...the first job is queued once, on the new worker",
          first_r.status_code == 200 and len(h.jobs()) == 1 and h.jobs()[0][0] == 2,
          f"first={first_r.status_code} jobs={[n for n, _ in h.jobs()]}")


async def run_cases(mutant: str | None) -> None:
    import httpx
    gateway = load_gateway(mutant)
    h = Harness(gateway)
    watcher = asyncio.create_task(gateway.state.watch_worker())     # the real watcher, in this loop
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=gateway.app), base_url="http://probe") as client:
        for key, fn in (("A", case_a),) if mutant else (("A", case_a), ("B", case_b)):
            before = len(results)
            try:
                await fn(h, client)
            except Exception as exc:
                check(f"{key}. the case ran to its end", False, f"{type(exc).__name__}: {exc}")
            if len(results) == before:
                check(f"{key}. the case reported nothing", False, "")
    watcher.cancel()
    for p in h.spawned:
        p.alive = False


def main() -> int:
    if "--mutant" in sys.argv:
        name = sys.argv[sys.argv.index("--mutant") + 1]
        asyncio.run(run_cases(name))
        print("MUTANT_RESULT " + json.dumps({"mutant": name, "red": [n for n, ok in results if not ok]}))
        return 0
    print("== Z-412 (a) follow-up: a recycle leaves exactly one worker and fails no job ==")
    asyncio.run(run_cases(None))
    if "--no-mutants" in sys.argv:
        passed = sum(1 for _, ok in results if ok)
        print(f"\n{passed}/{len(results)} cases pass; red: {[n[:70] for n, ok in results if not ok]}")
        return 0 if passed == len(results) else 1
    print("\n-- mutant: a child runs the gateway with one edit and must go red on case A --")
    for name, (_edits, case, what) in MUTANTS.items():
        proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--mutant", name],
                              capture_output=True, text=True, timeout=300, env=dict(os.environ))
        line = next((ln for ln in proc.stdout.splitlines() if ln.startswith("MUTANT_RESULT ")), None)
        red = json.loads(line.split(" ", 1)[1])["red"] if line else []
        check(f"C. MUTANT [{name}] ({what}) turns case {case} red", bool(red) and any(r.startswith(f"{case}. ") for r in red),
              f"red: {[r[:60] for r in red][:2]}" if line else f"child did not report: {proc.stdout[-200:]} {proc.stderr[-300:]}")
    check("D. the gateway and the probe ran without importing torch", "torch" not in sys.modules, "")
    passed = sum(1 for _, ok in results if ok)
    print(f"\n{'ALL PASS' if passed == len(results) else 'FAILED'}  {passed}/{len(results)}  "
          "(hygiene only: the gateway's decisions against stand-in processes, not an engine run)")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())

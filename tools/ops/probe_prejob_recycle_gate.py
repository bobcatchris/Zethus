"""Z-412 (a) probe: the pre-job recycle gate, driven through the real POST /api/v1/generate.

Cursor's live leg (receipt 20261103-054934_w3_ppplus_then_ltx25_text_fail.json) ran a Prompt+ job and then a
native text job: the worker still held 8,195 MB, the core counted it as spill and the guard cancelled the job.
The first gate read nothing that could fire: it asked `route_for` for a hardware block under a key the worker's
flat `worker_ready` does not carry (every job decided "legacy"), and it read `last_vram`, the figure of the job
BEFORE the Prompt+. This probe drives the real `generate()` through a `TestClient` with a stand-in worker thread
that answers the command queue the way `EngineWorker` does, and reads what the gateway did.

  1  a native job, the live reading over the threshold: the worker is recycled once, the job is queued once, on
     the new worker, and the hub forgot the old process's figure
  2  the live reading decides, not the hub: a stale high `last_vram` over a clean worker is not recycled, and a
     stale low one over a dirty worker is
  3  a legacy route (a first frame the native route does not define) at 2,500 MB is not recycled
  4  a native job under the threshold is not recycled and sends one reading request, not a shutdown
  5  a worker that does not answer the reading, answers with an error, or says its counter never sampled is
     recycled: a reading it could not take is not a clean one
  6  the recycle fails (no worker comes back): 503, nothing queued, no claim left on the gateway
  7  a second request while the first is being recycled is refused 409 (the claim is taken before the recycle)
  8  an uncatalogued id the family table matches does not crash the gate (it was a 500 on the first version)
  9  the decision is the dispatch's: `route_for` gets the worker block itself, the snapped shape and the job's
     own inputs, and the job queued is the very dict the decision read
 10  a core probe that has not answered (`_UNKNOWN`) is no decision: no reading request, no recycle, job queued;
     the request path never opens the core pipe itself
 11  a worker that ignores the shutdown is terminated, and the join does not run on the event loop
 12  mutants (the gateway's source edited, run in a child each) turn the named cases red
 13  the gateway stays torch-free
 14  the claim is released on every exit: an exception inside the recycle, and the caller going away
     mid-recycle, leave no active job behind and queue nothing

Hygiene only: the gateway's decisions against a stand-in worker; no engine, no card. Run with
backend\\.venv\\Scripts\\python.exe.
"""
from __future__ import annotations

import importlib.util
import json
import os
import queue
import subprocess
import sys
import threading
import time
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
              "total_vram_mb": 24560.0}               # the shape describe_gpu() publishes: flat, no "hardware" key
THRESHOLD_MB = 1024
CLEAN_MB = 300.0
FIRST_FRAME = {"image_b64": "AAAA"}

results: list[tuple[str, bool]] = []
case_filter: set[str] | None = None


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append((name, bool(ok)))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return ok


# ---------------------------------------------------------------------------------------- the gateway
MUTANTS: dict[str, tuple[list[tuple[str, str]], list[str], str]] = {
    "hardware key": (
        [('worker_block = state.hub.state.get("worker")', 'worker_block = (state.hub.state.get("worker") or {}).get("hardware")')],
        ["1", "9"], "the hardware block read from a key the worker does not publish"),
    "stale reading": (
        [("reading_mb = await state.read_worker_vram_live()",
          'reading_mb = (state.hub.state.get("last_vram") or {}).get("vram_dedicated_os_mb") or 0.0')],
        ["2"], "the hub's last figure instead of the live one"),
    "no reading is clean": (
        [("if reading_mb is not None and reading_mb <= threshold_mb:", "if reading_mb is None or reading_mb <= threshold_mb:")],
        ["5"], "a reading that could not be taken counted as clean"),
    "claim after recycle": (
        [("    state.active_job_id = job_id            # Z-412: claimed before the pre-job recycle, whose waits run to 30 s\n    try:\n",
          "    try:\n"),
         ('    job["sent_at"] = time.perf_counter()    # the dispatch clock starts after the gate, not before it\n',
          '    state.active_job_id = job_id\n    job["sent_at"] = time.perf_counter()\n')],
        ["7"], "the job claimed after the recycle instead of before it"),
    "recycle result ignored": (
        [("if not await state.recycle_worker(reason=reason):", "if (await state.recycle_worker(reason=reason)) is None:")],
        ["6"], "the recycle's result dropped"),
    "blocking core pipe": (
        [("capabilities = _core_probe_now()                   # cached: the request path never waits on the core",
          "capabilities = routing.connected_core_capabilities()")],
        ["10"], "the request path opening the core pipe itself"),
    "own shape": (
        [("shape=engine_bridge._job_shape(job, family),", "shape=None,")],
        ["9"], "a shape the dispatch does not use"),
    "last_vram kept": (
        [('        self.hub.state["worker"] = None\n        self.hub.state["last_vram"] = None\n        return await self.ensure_worker()',
          '        self.hub.state["worker"] = None\n        return await self.ensure_worker()')],
        ["1"], "the old process's figure kept after a recycle"),
    "claim kept on error": (
        [("        if state.active_job_id == job_id:\n            state.active_job_id = None\n        raise\n",
          "        raise\n")],
        ["6", "14"], "the claim left behind when the gate raises or the recycle fails"),
    "join on the loop": (
        [("await asyncio.to_thread(self.proc.join, 2)", "self.proc.join(timeout=2)")],
        ["11"], "the join run on the event loop"),
}


def load_gateway(mutant: str | None):
    import app  # noqa: F401  (the package)
    path = BACKEND / "app" / "main.py"
    src = path.read_text(encoding="utf-8")
    if mutant:
        for old, new in MUTANTS[mutant][0]:
            assert src.count(old) == 1, f"mutant {mutant!r}: the text it edits is not in main.py once: {old[:60]!r}"
            src = src.replace(old, new)
    spec = importlib.util.spec_from_loader("app.main", loader=None, origin=str(path))
    module = importlib.util.module_from_spec(spec)
    module.__file__ = str(path)
    sys.modules["app.main"] = module
    exec(compile(src, str(path), "exec"), module.__dict__)
    return module


# ---------------------------------------------------------------------------------------- stand-in worker
class FakeProc:
    def __init__(self, gen: "Generation"):
        self.gen = gen

    def is_alive(self) -> bool:
        return self.gen.alive

    def terminate(self) -> None:
        self.gen.terminated = True
        self.gen.alive = False

    def join(self, timeout=None) -> None:
        self.gen.join_threads.append(threading.get_ident())
        time.sleep(0.05)


class Generation:
    def __init__(self, harness: "Harness", number: int, os_mb: float):
        self.h, self.number, self.os_mb = harness, number, os_mb
        self.alive = True
        self.terminated = False
        self.join_threads: list[int] = []
        self.proc = FakeProc(self)
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    def _serve(self) -> None:
        h = self.h
        while self.alive:
            try:
                cmd = h.state.cmd_q.get(timeout=0.02)
            except queue.Empty:
                continue
            h.log.append((self.number, cmd))
            kind = cmd.get("cmd")
            if kind == "probe_vram":
                mode = h.probe_mode
                if mode == "silent":
                    continue
                reply = {"event": "vram_probe_reply", "probe_id": cmd.get("probe_id"),
                         "vram_dedicated_mb": 100.0, "vram_dedicated_os_mb": self.os_mb,
                         "vram_dedicated_os_sampled": mode != "unsampled"}
                if mode == "error":
                    reply = {"event": "vram_probe_reply", "probe_id": cmd.get("probe_id"), "error": "RuntimeError: counter"}
                h.state.on_event(reply)             # from this thread, as the pump delivers a worker event
            elif kind == "shutdown":
                if h.ignore_shutdown:
                    continue
                time.sleep(h.shutdown_s)
                self.alive = False


class Harness:
    def __init__(self, gateway):
        self.gateway = gateway
        self.state = gateway.state
        self.log: list = []
        self.generations: list[Generation] = []
        self.loop_threads: list[int] = []
        self.broadcasts: list[dict] = []
        self.probe_mode = "answer"
        self.ignore_shutdown = False
        self.shutdown_s = 0.0
        self.ensure_fails = False
        self.core_asked = 0
        self.route_calls: list[dict] = []

    def reset(self, os_mb: float, caps=CAPS, probe_mode="answer", last_vram=None, shutdown_s=0.0,
              ignore_shutdown=False, ensure_fails=False, catalogue_id=NATIVE_ID, core_unknown=False):
        from app.engine.ipc import routing
        g, st = self.gateway, self.state
        self.close()
        self.log.clear()
        self.generations.clear()
        self.broadcasts.clear()
        self.loop_threads.clear()
        self.route_calls.clear()
        self.core_asked = 0
        self.probe_mode, self.ignore_shutdown, self.shutdown_s = probe_mode, ignore_shutdown, shutdown_s
        self.ensure_fails = ensure_fails
        st.cmd_q, st.evt_q = queue.Queue(), queue.Queue()
        st.active_job_id = None
        getattr(st, "pending_probes", {}).clear()
        st.hub.state["worker"] = dict(FLAT_BLOCK)
        st.hub.state["last_vram"] = last_vram
        g._discover_models = lambda: [{"model_id": catalogue_id, "runnable": True, "kind": "video",
                                       "engine_family": FAMILY, "role": "checkpoint"}]
        g._core_probe_now = (lambda: g._UNKNOWN) if core_unknown else (lambda: caps)

        def connected(*a, **k):                         # the blocking read the request path must not make
            self.core_asked += 1
            return caps
        routing.connected_core_capabilities = connected
        original = self._original_route_for

        def spy(model_id, family, **kwargs):
            self.route_calls.append({"model_id": model_id, "family": family, **kwargs})
            return original(model_id, family, **kwargs)
        routing.route_for = spy
        self.spawn(os_mb)

        async def broadcast(evt):
            self.broadcasts.append(evt)
        st.hub.broadcast_json = broadcast
        harness = self

        async def ensure(timeout: float = 25.0) -> bool:
            harness.loop_threads.append(threading.get_ident())
            if st.proc.is_alive():
                return True
            if harness.ensure_fails:                    # the respawn after a recycle fails
                st.hub.state["worker"] = None
                return False
            harness.spawn(CLEAN_MB)
            return True
        st.ensure_worker = ensure

    def spawn(self, os_mb: float) -> Generation:
        gen = Generation(self, len(self.generations) + 1, os_mb)
        self.generations.append(gen)
        self.state.proc = gen.proc
        self.state.hub.state["worker"] = dict(FLAT_BLOCK)
        return gen

    def close(self) -> None:
        for gen in self.generations:
            gen.alive = False
            gen.thread.join(timeout=2)

    # what the gateway did
    def shutdowns(self) -> int:
        return sum(1 for _, c in self.log if c.get("cmd") == "shutdown")

    def probes(self) -> int:
        return sum(1 for _, c in self.log if c.get("cmd") == "probe_vram")

    def jobs(self) -> list:
        return [(n, c) for n, c in self.log if c.get("cmd") == "generate"]

    def settle(self) -> None:
        time.sleep(0.25)                                # the stand-in's queue reader, not the gateway, is async


def body(**extra) -> dict:
    out = {"model_id": NATIVE_ID, "prompt": "p", "resolution": "640x384", "frames": 17}
    out.update(extra)
    return out


# ---------------------------------------------------------------------------------------- the cases
def case_1(h: Harness, client) -> None:
    h.reset(os_mb=2500.0, last_vram={"vram_dedicated_os_mb": 2500.0})
    r = client.post("/api/v1/generate", json=body())
    h.settle()
    jobs = h.jobs()
    check("1. a native job over a worker holding 2,500 MB recycles it once and queues the job once, on the new worker",
          r.status_code == 200 and h.shutdowns() == 1 and len(jobs) == 1 and jobs[0][0] == 2 and len(h.generations) == 2,
          f"{r.status_code} shutdowns={h.shutdowns()} jobs={[n for n, _ in jobs]} workers={len(h.generations)}")
    check("1. ...the event names the live figure and the threshold; the hub forgot the old figure; no active-job leak",
          any(b.get("event") == "worker_recycled_prejob" and b.get("vram_dedicated_os_mb") == 2500.0
              and b.get("threshold_mb") == THRESHOLD_MB for b in h.broadcasts)
          and h.state.hub.state.get("last_vram") is None and h.state.active_job_id == r.json().get("job_id"),
          f"events={[b.get('event') for b in h.broadcasts]} last_vram={h.state.hub.state.get('last_vram')!r}")
    h.state.active_job_id = None
    r2 = client.post("/api/v1/generate", json=body())
    h.settle()
    check("1. ...and the next job on the clean worker is not recycled again (one shutdown in all)",
          r2.status_code == 200 and h.shutdowns() == 1 and len(h.jobs()) == 2,
          f"{r2.status_code} shutdowns={h.shutdowns()} jobs={len(h.jobs())}")


def case_2(h: Harness, client) -> None:
    h.reset(os_mb=CLEAN_MB, last_vram={"vram_dedicated_os_mb": 8195.0})
    r = client.post("/api/v1/generate", json=body())
    h.settle()
    check("2. a stale 8,195 MB in the hub over a worker that reads 300 MB now: no recycle, job queued",
          r.status_code == 200 and h.shutdowns() == 0 and len(h.jobs()) == 1, f"{r.status_code} shutdowns={h.shutdowns()}")
    h.reset(os_mb=2500.0, last_vram={"vram_dedicated_os_mb": 120.0})
    r = client.post("/api/v1/generate", json=body())
    h.settle()
    check("2. a stale 120 MB in the hub over a worker that reads 2,500 MB now (a Prompt+ ran since): recycled",
          r.status_code == 200 and h.shutdowns() == 1 and len(h.jobs()) == 1, f"{r.status_code} shutdowns={h.shutdowns()}")


def case_3(h: Harness, client) -> None:
    h.reset(os_mb=2500.0)
    r = client.post("/api/v1/generate", json=body(**FIRST_FRAME))
    h.settle()
    ok_route = bool(h.route_calls) and h.route_calls[-1].get("inputs", {}).get("image_start") is True
    check("3. a legacy route (a first frame the native route does not define) over 2,500 MB: not recycled, queued",
          r.status_code == 200 and ok_route and h.shutdowns() == 0 and h.probes() == 0 and len(h.jobs()) == 1,
          f"{r.status_code} route_saw_first_frame={ok_route} shutdowns={h.shutdowns()} probes={h.probes()}")


def case_4(h: Harness, client) -> None:
    h.reset(os_mb=700.0)
    r = client.post("/api/v1/generate", json=body())
    h.settle()
    check("4. a native job over a worker reading 700 MB (under 1,024): one reading asked, no shutdown, job queued",
          r.status_code == 200 and h.probes() == 1 and h.shutdowns() == 0 and len(h.jobs()) == 1,
          f"{r.status_code} probes={h.probes()} shutdowns={h.shutdowns()}")


def case_5(h: Harness, client) -> None:
    import app.config as config
    saved = getattr(config, "PREJOB_PROBE_TIMEOUT_S", 8.0)       # absent on code without the fix: the case runs red
    config.PREJOB_PROBE_TIMEOUT_S = 0.4
    try:
        for mode, label in (("silent", "does not answer"), ("error", "answers with an error"),
                            ("unsampled", "says its counter never sampled")):
            h.reset(os_mb=CLEAN_MB, probe_mode=mode)
            r = client.post("/api/v1/generate", json=body())
            h.settle()
            check(f"5. a worker that {label} is recycled (a reading it could not take is not a clean one), job queued",
                  r.status_code == 200 and h.shutdowns() == 1 and len(h.jobs()) == 1 and h.jobs()[0][0] == 2,
                  f"{r.status_code} shutdowns={h.shutdowns()}")
        check("5. ...and the event says the reading was unreadable",
              any("unreadable" in str(b.get("reason")) for b in h.broadcasts), str(h.broadcasts[-1:]))
    finally:
        config.PREJOB_PROBE_TIMEOUT_S = saved


def case_6(h: Harness, client) -> None:
    h.reset(os_mb=2500.0, ensure_fails=True)
    r = client.post("/api/v1/generate", json=body())
    h.settle()
    check("6. the recycle brings no worker back: 503, nothing queued, no claim left",
          r.status_code == 503 and not h.jobs() and h.state.active_job_id is None,
          f"{r.status_code} jobs={len(h.jobs())} active={h.state.active_job_id!r}")


def case_7(h: Harness, client) -> None:
    from fastapi.testclient import TestClient
    h.reset(os_mb=2500.0, shutdown_s=0.8)
    first: dict = {}

    def run_first():
        first["r"] = TestClient(h.gateway.app).post("/api/v1/generate", json=body())
    t = threading.Thread(target=run_first, daemon=True)
    t.start()
    deadline = time.monotonic() + 5.0
    while h.shutdowns() == 0 and time.monotonic() < deadline:
        time.sleep(0.01)
    second = client.post("/api/v1/generate", json=body())
    t.join(timeout=15)
    h.settle()
    check("7. a second request during the first one's recycle is refused 409; the first is queued once",
          second.status_code == 409 and first.get("r") is not None and first["r"].status_code == 200
          and len(h.jobs()) == 1 and h.shutdowns() == 1,
          f"second={second.status_code} first={getattr(first.get('r'), 'status_code', None)} jobs={len(h.jobs())} "
          f"shutdowns={h.shutdowns()}")


def case_8(h: Harness, client) -> None:
    from app.engine import engine_bridge
    family_token = next(iter(engine_bridge.FAMILY_SPECS.values()))["matches"][0]
    # Z-419 (06:57): an uncatalogued id passes only when it IS one of the family's own ids; `<id>_suffix` is refused 422 by design
    # (probe_unknown_model_id.py C2). This case used the suffixed form (written 06:14, before Z-419) and read the refusal as a failure.
    uncatalogued = family_token
    assert engine_bridge.resolve_family(uncatalogued) is not None
    h.reset(os_mb=2500.0)
    r = client.post("/api/v1/generate", json=body(model_id=uncatalogued))
    h.settle()
    check("8. an id the catalogue does not list but that IS one of the family's own ids (Z-419): no 500, queued",
          r.status_code == 200 and len(h.jobs()) == 1, f"{r.status_code} {r.text[:100]}")


def case_9(h: Harness, client) -> None:
    from app.engine import engine_bridge
    h.reset(os_mb=700.0)
    r = client.post("/api/v1/generate", json=body(frames=18))
    h.settle()
    jobs = h.jobs()
    call = h.route_calls[-1] if h.route_calls else {}
    queued = jobs[0][1] if jobs else {}
    # owner msg-55: on a Linux host the gate lays the card's reading on a COPY of the worker block (``engine_bridge.with_live_card``); on any other host,
    # and wherever the card cannot be read, it is the block itself. Either way it is the worker's block and not a sub-key of it
    worker_block = h.state.hub.state.get("worker")
    given = call.get("hardware") or {}
    check("9. route_for was handed the worker block itself, not a sub-key of it",
          (given is worker_block or {k: v for k, v in given.items() if k not in ("vram_budget_mb", "vram_live")} == worker_block) and given.get("gpu"),
          f"hardware keys={sorted((call.get('hardware') or {}).keys())}")
    check("9. ...the snapped shape the dispatch uses (18 frames snap to 25) and the job's own inputs",
          call.get("shape") == engine_bridge._job_shape(queued, FAMILY) == {"width": 640, "height": 384, "frames": 25}
          and call.get("inputs") == engine_bridge._job_inputs(queued) and r.status_code == 200,
          f"shape={call.get('shape')}")
    check("9. ...and the decision read the dict that was queued (same fields, one job)",
          len(jobs) == 1 and queued.get("frames") == 18 and queued.get("job_id") == r.json().get("job_id"),
          f"queued frames={queued.get('frames')}")


def case_10(h: Harness, client) -> None:
    h.reset(os_mb=2500.0, core_unknown=True)
    r = client.post("/api/v1/generate", json=body())
    h.settle()
    check("10. a core probe that has not answered is no decision: no reading asked, no recycle, queued",
          r.status_code == 200 and h.probes() == 0 and h.shutdowns() == 0 and len(h.jobs()) == 1,
          f"{r.status_code} probes={h.probes()} shutdowns={h.shutdowns()}")
    check("10. ...and the request path never opened the core pipe itself", h.core_asked == 0, f"asked={h.core_asked}")
    h.reset(os_mb=700.0)
    client.post("/api/v1/generate", json=body())
    check("10. ...also on a known probe: the cached reading is the only read of the core", h.core_asked == 0,
          f"asked={h.core_asked}")


def case_11(h: Harness, client) -> None:
    h.reset(os_mb=2500.0, ignore_shutdown=True)
    r = client.post("/api/v1/generate", json=body())
    h.settle()
    first = h.generations[0]
    loop_ids = set(h.loop_threads)
    check("11. a worker that ignores the shutdown is terminated, replaced, and the job queued on the new one",
          r.status_code == 200 and first.terminated and len(h.generations) == 2 and h.jobs()[0][0] == 2,
          f"{r.status_code} terminated={first.terminated} workers={len(h.generations)}")
    check("11. ...the join ran off the event loop",
          bool(first.join_threads) and not (set(first.join_threads) & loop_ids),
          f"join threads={first.join_threads} loop threads={sorted(loop_ids)}")


def case_14(h: Harness, client) -> None:
    from fastapi.testclient import TestClient
    h.reset(os_mb=2500.0)

    async def exploding(reason: str = "") -> bool:
        raise RuntimeError("recycle exploded")
    h.state.recycle_worker = exploding
    raised = None
    try:
        TestClient(h.gateway.app, raise_server_exceptions=True).post("/api/v1/generate", json=body())
    except RuntimeError as exc:
        raised = str(exc)
    h.settle()
    check("14. an exception inside recycle_worker() reaches the caller as an error, queues nothing and leaves no claim",
          raised == "recycle exploded" and not h.jobs() and h.state.active_job_id is None,
          f"raised={raised!r} jobs={len(h.jobs())} active={h.state.active_job_id!r}")
    del h.state.recycle_worker                          # back to the class's method
    r = client.post("/api/v1/generate", json=body())
    h.settle()
    check("14. ...and the next request is not refused 409", r.status_code == 200 and len(h.jobs()) == 1, f"{r.status_code}")


CASES = {"1": case_1, "2": case_2, "3": case_3, "4": case_4, "5": case_5, "6": case_6, "7": case_7,
         "8": case_8, "9": case_9, "10": case_10, "11": case_11, "14": case_14}


def run_cases(mutant: str | None) -> Harness:
    from fastapi.testclient import TestClient
    from app.engine.ipc import routing
    gateway = load_gateway(mutant)
    h = Harness(gateway)
    h._original_route_for = routing.route_for
    client = TestClient(gateway.app)                    # not entered: no lifespan, no real worker
    for key, fn in CASES.items():
        if case_filter is not None and key not in case_filter:
            continue
        before = len(results)
        try:
            fn(h, client)
        except Exception as exc:                        # a case that cannot run is a red case, with the reason
            check(f"{key}. the case ran to its end", False, f"{type(exc).__name__}: {exc}")
        if len(results) == before:
            check(f"{key}. the case reported nothing", False, "")
    h.close()
    return h


def main() -> int:
    global case_filter
    if "--mutant" in sys.argv:                          # the child run: one mutant, the cases it must turn red
        name = sys.argv[sys.argv.index("--mutant") + 1]
        case_filter = set(MUTANTS[name][1])
        run_cases(name)
        failed = [n for n, ok in results if not ok]
        print("MUTANT_RESULT " + json.dumps({"mutant": name, "red": failed}))
        return 0
    print("== Z-412 (a): the pre-job recycle gate, through the real generate() ==")
    run_cases(None)
    if "--no-mutants" in sys.argv:                      # the cases alone (to read them against code that lacks the fix)
        passed = sum(1 for _, ok in results if ok)
        print(f"\n{passed}/{len(results)} cases pass; red: {[n[:70] for n, ok in results if not ok]}")
        return 0 if passed == len(results) else 1
    print("\n-- mutants: each child runs the gateway with one edit and must go red on the named cases --")
    env = dict(os.environ)
    for name, (_edits, cases, what) in MUTANTS.items():
        proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--mutant", name], env=env,
                              capture_output=True, text=True, timeout=300)
        line = next((ln for ln in proc.stdout.splitlines() if ln.startswith("MUTANT_RESULT ")), None)
        red = json.loads(line.split(" ", 1)[1])["red"] if line else []
        prefixes = tuple(f"{c}. " for c in cases)
        check(f"12. MUTANT [{name}] ({what}) turns case {'/'.join(cases)} red",
              bool(red) and any(r.startswith(prefixes) for r in red),
              f"red: {[r[:60] for r in red][:3]}" if line else f"child did not report: {proc.stdout[-200:]} {proc.stderr[-300:]}")
    check("13. the gateway and the probe ran without importing torch", "torch" not in sys.modules, "")
    passed = sum(1 for _, ok in results if ok)
    print(f"\n{'ALL PASS' if passed == len(results) else 'FAILED'}  {passed}/{len(results)}  "
          "(hygiene only: the gateway's decisions against a stand-in worker, not an engine run)")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())

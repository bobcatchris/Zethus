"""The standalone Prompt+ and Fast4x jobs: one terminal event each, after the core's client is closed, and no Python behind them.

Handoff 2026-12-20, commit 1C. A standalone rewrite (kind enhance_prompt) and a standalone upscale (kind upscale) run through
EngineWorker.run_job and the native client's run_enhance_prompt / run_upscale. The client relays every event of the job to the emit it was
given, the core's lifecycle events included. For a generate job the worker hands the client a relay that drops those (the worker owns the
lifecycle: one job_started, one terminal, one job_released); the standalone jobs handed it the plain emit, so the core's own job_completed
reached the gateway first, cleared admission while the client was still open, and the worker's job_completed came after it as a second one.

This probe drives the real EngineWorker.run_job on CPU with a stand-in at the client's door and reads the queue with the gateway's own
GatewayState.on_event:

  1. a core that has the command: exactly one job_started, one job_completed and one job_released reach the queue, the core's progress event
     still does, the completed result is the worker's own, the client is closed before any terminal or release is emitted, and admission
     clears once, at that job_completed
  2. no core, or a core without the command: the job fails by name, once, and no Python enhancer or Python upscale ran
  3. an upscale mode that is not fast4x (spatial, temporal and image2x were Python): the job fails by name and nothing Python runs; a job
     that names no mode is fast4x
  4. the gateway's door: plan_upscale answers a Python route with 422 naming fast4x, and a request that names no mode is fast4x

CPU only: no card, no checkpoint, no pipe (the stand-in answers at ZethusCoreClient.connect, which is patched and never called for real).

Run:  python tools/ops/probe_standalone_terminal_events.py [--no-receipt]
Exit: 0 every check passed, 1 one failed.
"""
from __future__ import annotations

import base64
import importlib.util
import json
import os
import queue
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
NO_RECEIPT = "--no-receipt" in sys.argv[1:]
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))
# a private pipe base, set before the ipc package is imported: a probe never names the live core's pipes
os.environ["ZETHUS_CORE_PIPE_BASE"] = f"zethus-standalone-terminal-{os.getpid()}"

from app.engine import engine_bridge, prompt_plus, worker          # noqa: E402
from app.engine.ipc import native_client as nc                     # noqa: E402

LIFECYCLE = ("job_started", "job_completed", "job_failed", "job_cancelled", "job_rejected", "job_released")
PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==")
WORK = Path()                     # the stand-in core's output directory; made in main()
CHECKS = {"pass": 0, "fail": 0}


def check(name: str, ok: bool, detail: str = "") -> bool:
    CHECKS["pass" if ok else "fail"] += 1
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail and not ok else ""), flush=True)
    return ok


def load_gateway():
    import app  # noqa: F401
    path = BACKEND / "app" / "main.py"
    spec = importlib.util.spec_from_loader("app.main", loader=None, origin=str(path))
    module = importlib.util.module_from_spec(spec)
    module.__file__ = str(path)
    sys.modules["app.main"] = module
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), module.__dict__)
    return module


# ------------------------------------------------------------------------------------------------ the stand-in at the client's door
class Core:
    """What the real ZethusCoreClient does with a core that has the command: connect, relay every event of the job through the emit it was
    given (lifecycle events included, as native_client.run_enhance_prompt and run_upscale relay do), answer, and close on the caller's finally."""

    reachable = True
    commands = ("generate", "enhance_prompt", "upscale", "cancel")
    clients: list["Core"] = []

    def __init__(self):
        self.capabilities = {"commands": ",".join(Core.commands)}
        self.closed = False
        Core.clients.append(self)

    @classmethod
    def connect(cls, timeout_s=None, **_more):
        if not cls.reachable:
            raise ConnectionError("no core on this pipe base")
        return cls()

    @staticmethod
    def _relay(emit, job_id: str, result: dict, progress: str) -> None:
        for event in ({"event": progress, "job_id": job_id}, {"event": "job_started", "job_id": job_id},
                      {"event": "job_completed", "job_id": job_id, "result": dict(result)},
                      {"event": "job_released", "job_id": job_id}):
            emit(dict(event))

    def run_enhance_prompt(self, job, *, emit=None, cancel_flag=None, timeout_s=None):
        result = {"text": "a lighthouse in fog, a slow dolly in over wet shingle", "seconds": 0.4, "tokens_generated": 9, "load_seconds": 1.5,
                  "execution_mode": "native", "engine": "zethus-core"}
        self._relay(emit, job["job_id"], result, "enhance_started")
        return dict(result)

    def run_upscale(self, job, *, emit=None, cancel_flag=None, timeout_s=None):
        out = WORK / f"{job['job_id']}.png"
        out.write_bytes(PNG)
        result = {"output_file": str(out), "width": 64, "height": 64, "frames": 1, "fps": 0.0, "codec": "png", "scale": 4,
                  "file_size_bytes": len(PNG), "execution_mode": "native", "engine": "zethus-core"}
        self._relay(emit, job["job_id"], result, "upscale_started")
        return dict(result)

    def close(self):
        self.closed = True


# ------------------------------------------------------------------------------------------------ the tripwires: nothing Python may run
class Tripwires:
    """Every Python model door this commit closes, wrapped to record a call and refuse it (the standalone upscale door itself is the code under
    test and is not wrapped)."""

    NAMES = {"engine_bridge": ("generate",)}       # the Python doors the tree still has: wrapped, so a call is the failure
    # closed by 27769eaa7 and 05c4ee138 and now deleted: none of these names may come back
    GONE = {"prompt_plus": ("rewrite",), "engine_bridge": ("upscale", "_prompt_plus_stage", "_upscale_fast"),
            "worker.EngineWorker": ("_real_generate_job", "_synthetic_pipeline")}

    def __init__(self):
        self.hits: list[str] = []
        self.saved: dict = {}

    @staticmethod
    def _module(name: str):
        return {"prompt_plus": prompt_plus, "engine_bridge": engine_bridge}.get(name, worker.EngineWorker)

    def __enter__(self):
        for module_name, names in self.NAMES.items():
            for name in names:
                real = getattr(self._module(module_name), name, None)
                if callable(real):
                    self.saved[(module_name, name)] = real
                    setattr(self._module(module_name), name, self._trip(f"{module_name}.{name}"))
        return self

    def _trip(self, name):
        def tripped(*_a, **_k):
            self.hits.append(name)
            raise AssertionError(f"the Python path {name} ran")
        return tripped

    def still_here(self) -> list[str]:
        return sorted(set(self.hits))

    def back(self) -> list[str]:
        """The names in GONE the tree has again."""
        return sorted(f"{module_name}.{name}" for module_name, names in self.GONE.items() for name in names
                      if hasattr(self._module(module_name), name))

    def __exit__(self, *exc):
        for (module_name, name), real in self.saved.items():
            setattr(self._module(module_name), name, real)


# ------------------------------------------------------------------------------------------------ one job through the real worker
def run_job(job: dict) -> list[dict]:
    """The job through EngineWorker.run_job: the queue's events in order, each lifecycle one stamped with whether the core's clients were
    closed when it was emitted."""
    Core.clients.clear()
    it = worker.EngineWorker(queue.Queue(), queue.Queue())
    it.describe_gpu = lambda: {"gpu": "probe", "settings": {"memory_profile": 4, "attention": "auto"}}
    it._vram_sample = lambda with_shared=False: (0.0, 0.0)
    real_emit = it.emit

    def emit(event):
        if event.get("event") in LIFECYCLE:
            event["_clients_closed"] = bool(Core.clients) and all(client.closed for client in Core.clients)
        real_emit(event)

    it.emit = emit
    it.run_job(dict(job))
    events = []
    while True:
        try:
            events.append(it.evt_q.get_nowait())
        except queue.Empty:
            break
    return events


def admission(events: list[dict], job_id: str, gateway) -> list[tuple[str, bool]]:
    """The gateway's own reading of the queue: at which events admission (active_job_id) cleared, and whether the client was closed then."""
    state = object.__new__(gateway.GatewayState)
    state.pending_enhancements, state.pending_probes, state.pending_settings = {}, {}, None
    state.active_job_id = job_id
    cleared = []
    for event in events:
        was = state.active_job_id
        state.on_event(dict(event))
        if was is not None and state.active_job_id is None:
            cleared.append((event.get("event"), bool(event.get("_clients_closed"))))
    return cleared


def shape_checks(tag: str, label: str, events: list[dict], job_id: str, cleared: list[tuple[str, bool]], progress: str, worker_result) -> None:
    names = [event.get("event") for event in events if event.get("job_id") == job_id]
    counts = {name: names.count(name) for name in LIFECYCLE}
    completed = [event for event in events if event.get("event") == "job_completed" and event.get("job_id") == job_id]
    result = (completed[0].get("result") or {}) if completed else {}
    lifecycle = [(event.get("event"), bool(event.get("_clients_closed"))) for event in events
                 if event.get("event") in LIFECYCLE and event.get("event") != "job_started"]
    check(f"{tag} {label}: exactly one job_started, one job_completed and one job_released reach the queue, and no other terminal",
          counts["job_started"] == 1 and counts["job_completed"] == 1 and counts["job_released"] == 1
          and counts["job_failed"] == counts["job_cancelled"] == counts["job_rejected"] == 0, json.dumps(counts))
    check(f"{tag} ...the core's own progress event still reaches the queue (the relay drops its lifecycle events, not its work)",
          names.count(progress) == 1, json.dumps(names))
    check(f"{tag} ...the completed result is the worker's own (shaped by the worker, not the core's raw answer)",
          worker_result(result), json.dumps(result)[:240])
    check(f"{tag} ...the core's client was closed before the terminal event and the release were emitted",
          lifecycle and all(closed for _name, closed in lifecycle), json.dumps(lifecycle))
    check(f"{tag} ...and the gateway's admission clears exactly once, at that job_completed, with the client closed",
          cleared == [("job_completed", True)], json.dumps(cleared))


def failed_by_name(tag: str, label: str, events: list[dict], job_id: str, *needles: str) -> None:
    names = [event.get("event") for event in events if event.get("job_id") == job_id]
    failed = [event for event in events if event.get("event") == "job_failed" and event.get("job_id") == job_id]
    error = str((failed[0] if failed else {}).get("error") or "")
    check(f"{tag} {label}: the job fails once, by name, and completes nothing",
          names.count("job_failed") == 1 and names.count("job_completed") == 0 and names.count("job_released") == 1
          and all(needle in error for needle in needles), f"{json.dumps(names)} {error[:300]}")


def shaped_rewrite(result: dict) -> bool:
    """The worker's rewrite result: the core's tokens_generated is its tokens, and it carries the proof fields."""
    return "tokens" in result and "tokens_generated" not in result and result.get("execution_mode") == "native" and result.get("text")


def shaped_upscale(result: dict) -> bool:
    return result.get("mode") == "fast4x" and result.get("execution_mode") == "native" and result.get("width") == 64 and result.get("image_url")


def main() -> int:
    started = time.time()
    work = Path(tempfile.mkdtemp(prefix="standalone_terminal_", dir=str(ROOT / "Temp")))
    globals()["WORK"] = work
    gateway = load_gateway()
    import app.engine.ipc as ipc_package
    saved = (ipc_package.ZethusCoreClient, nc.ZethusCoreClient, Core.reachable, Core.commands)
    picture = str(work / "in.png")
    Path(picture).write_bytes(PNG)
    rewrite = {"kind": "enhance_prompt", "prompt": "a lighthouse in fog", "family": "qwen21_turbo", "mode": "text"}
    upscale = {"kind": "upscale", "image_path": picture}
    wires = Tripwires()
    try:
        with wires:
            ipc_package.ZethusCoreClient = nc.ZethusCoreClient = Core
            # ---- 1. a core that has the command
            Core.reachable, Core.commands = True, ("generate", "enhance_prompt", "upscale", "cancel")
            events = run_job({"job_id": "job_rewrite", **rewrite})
            shape_checks("1a", "a standalone rewrite on a core that has enhance_prompt", events, "job_rewrite", admission(events, "job_rewrite", gateway),
                         "enhance_started", shaped_rewrite)
            events = run_job({"job_id": "job_up", **upscale, "mode": "fast4x"})
            shape_checks("1b", "a standalone Fast4x on a core that has upscale", events, "job_up", admission(events, "job_up", gateway),
                         "upscale_started", shaped_upscale)

            # ---- 2. no core, or a core without the command
            Core.reachable = False
            failed_by_name("2a", "a standalone rewrite with no core connected", run_job({"job_id": "job_norewrite", **rewrite}), "job_norewrite",
                           "no core is connected", "nothing on this side rewrites a prompt")
            failed_by_name("2b", "a standalone Fast4x with no core connected", run_job({"job_id": "job_noup", **upscale, "mode": "fast4x"}), "job_noup",
                           "no core is connected", "nothing on this side upscales")
            Core.reachable, Core.commands = True, ("generate", "cancel")
            failed_by_name("2c", "a standalone rewrite on a core without enhance_prompt", run_job({"job_id": "job_nocmd", **rewrite}), "job_nocmd",
                           "enhance_prompt", "nothing on this side rewrites a prompt")
            failed_by_name("2d", "a standalone Fast4x on a core without upscale", run_job({"job_id": "job_nocmd_up", **upscale, "mode": "fast4x"}),
                           "job_nocmd_up", "upscale", "nothing on this side upscales")

            # ---- 3. an upscale mode that is not the core's
            Core.commands = ("generate", "enhance_prompt", "upscale", "cancel")
            for tag, mode in (("3a", "spatial"), ("3b", "temporal"), ("3c", "image2x")):
                failed_by_name(tag, f"an upscale asked for {mode!r} (a Python route that is gone)",
                               run_job({"job_id": f"job_{mode}", **upscale, "mode": mode}), f"job_{mode}", "fast4x", repr(mode), "nothing on this side upscales")
            failed_by_name("3d", "an upscale asked for a mode nobody has", run_job({"job_id": "job_mode", **upscale, "mode": "lanczos"}), "job_mode",
                           "fast4x")
            # a job that names no mode is the core's fast4x (the worker's old default was the Python spatial one)
            events = run_job({"job_id": "job_nomode", **upscale})
            shape_checks("3e", "an upscale that names no mode is the core's fast4x", events, "job_nomode", admission(events, "job_nomode", gateway),
                         "upscale_started", shaped_upscale)

            # ---- 4. the gateway's door: the request model and its plan (main.py)
            refused = ""
            try:
                gateway.plan_upscale(gateway.UpscaleRequest(mode="spatial", job_id="nope"))
            except gateway.HTTPException as exc:
                refused = f"{exc.status_code} {exc.detail}"
            check("4a the gateway answers an upscale asked for a Python route with 422, naming fast4x as the one mode",
                  refused.startswith("422") and "fast4x" in refused, refused[:200])
            for mode in ("temporal", "image2x"):
                refused = ""
                try:
                    gateway.plan_upscale(gateway.UpscaleRequest(mode=mode, image_b64="eA=="))
                except Exception as exc:                           # noqa: BLE001
                    refused = f"{getattr(exc, 'status_code', '')} {getattr(exc, 'detail', exc)}"
                check(f"4b ...and {mode!r} the same way", refused.startswith("422") and "fast4x" in refused, refused[:200])
            default = gateway.UpscaleRequest(image_b64=base64.b64encode(PNG).decode())
            check("4c a request that names no mode is the core's fast4x (the old default was the Python spatial one)", default.mode == "fast4x",
                  default.mode)
            planned = "planned"
            try:
                planned = gateway.plan_upscale(default)
            except Exception as exc:                               # noqa: BLE001
                planned = f"{getattr(exc, 'status_code', '')} {getattr(exc, 'detail', exc)}"
            check("4d ...and its plan is a still carried in the request", planned == (None, None), str(planned)[:200])
    finally:
        ipc_package.ZethusCoreClient, nc.ZethusCoreClient, Core.reachable, Core.commands = saved
        shutil.rmtree(work, ignore_errors=True)
    check("no Python enhancer, Python upscale or Python generator was entered by any job above", not wires.still_here(), json.dumps(wires.still_here()))
    check("the Python enhancer, the Python upscale and the Python generator are deleted: none of their names is back",
          not wires.back(), json.dumps(wires.back()))

    failed = CHECKS["fail"]
    print(f"{CHECKS['pass']}/{CHECKS['pass'] + failed} checks PASS" + (" (no receipt)" if NO_RECEIPT else "") + f" ({time.time() - started:.1f} s)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

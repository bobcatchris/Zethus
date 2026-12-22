"""The generation fallback edge is gone (handoff 2026-12-20, commit 1A): the core is the only executor.

A REAL gateway request (POST /api/v1/generate on a loopback server) is answered by a stand-in worker thread that runs the REAL
dispatch seam (``engine_bridge.dispatch_generate``) against an in-process mock core, with a tripwire on every Python model, loader
and child. Whatever the request - a valid native job, no core, a core that goes away, a wrong cell, an input or shape the route
does not take, a forced route, a manifest without the family, a cancel - no Python model runs, and the job ends on the gateway's
own channels: 422 where validation owns the input, 409 for an occupied slot, 503 when the worker cannot start, and otherwise a
queued job that completes or fails by name.

  1  a valid native job: queued, runs on the mock core, completes native; the claim is held until the terminal event
  2  no core connected: queued, fails by the route's reason, the claim released at the terminal event
  3  the core goes away between admission and dispatch: the same failure, and nothing was handed to any core
  4  a wrong capability cell, a manifest without the family, ZETHUS_FORCE_ROUTE=legacy: each ends at the dispatch, by its reason
  5  an input the native route does not define and a shape no receipt reaches: the job ends by the route's reason; a request
     validation already owns is a 422 before a job exists
  6  an occupied slot: 409, and the running job keeps its claim
  7  the worker cannot start: 503, no claim left
  8  a cancel: the job ends cancelled, the slot is free, and the next job runs (recovery)
  P  Prompt+ on a core route: the core's own enhancer rewrites the prompt before a pre-stage tokenizes it - the rewrite is the prompt
     the job runs, the core's enhance lifecycle never reaches the gateway as the job's own, a job that does not ask sends nothing,
     an accepted rewrite is not rewritten again, a failed rewrite keeps the original prompt and says so, a cancel propagates
  9  the six dit2d families and the three native-only image families ride the same seam: a core that does not advertise one ends
     the job by name, one that does runs it (tokenising doubled: this probe needs no checkpoint)
 10  no Python model, loader or child ran anywhere in this probe, and the worker no longer calls them
  11  the gateway's own import and request path load no torch
 12  Krea Pose Control: PV (a DWPose skeleton extracted from a photo) is a Python detector with no native port, so the native route
     does not offer it - 422 before a job exists, the same refusal in the pre-stage, and never run as V; V (a rendered OpenPose map)
     is staged natively by the real pre-stage (a tokenizer fixture stands in for the model store); the Python detector itself is deleted
     and the legacy generator refuses PV by the same name
 13 what a job kept on this side: an empty hybrid_components is none (every stage ran in the core), which is not a missing key; an LTX job on a
    row labelled hybrid, on a core that encodes its text, is reported native with no worker text encoder
 14 an LTX 2.5 row labelled hybrid (the Linux cells'): the core's own text stage or the job ends by name, said plainly - the worker's Gemma encoder
    is gone (no core text stage, ZETHUS_GEMMA_CORE=0, a claim below the table's minimum), and ZETHUS_GEMMA_CORE=1 takes the stage by name
 15 an H3 job's pre-stage stages inputs only: token ids, picture pixels, the noise tape (the reference's own CPU draw for the job's seed); the core
    encodes, makes the pictures and decodes, a stage it does not take ends the job by name with the reason, and nothing of the worker's encoders,
    conditioning latents or VAEs is left in the tree; a camera move's words are in the prompt the ids are made from (as the worker's encoder had
    them) and the core, which refuses every move but static, is not told of it


CPU only: no GPU, no lease, no checkpoint. A host that cannot open the mock core's pipes reports the core cases as SKIP, not PASS.
Writes its receipt under outputs/receipts unless given --no-receipt (the CI stage's mode).

    S:\Zethus\backend\.venv\Scripts\python.exe tools\ops\probe_native_only_generate.py [--no-receipt]
"""
from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import inspect
import json
import os
import queue
import shutil
import socket
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
NO_RECEIPT = "--no-receipt" in sys.argv[1:]              # a CI stage writes nothing into outputs/
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

os.environ["ZETHUS_CORE_PIPE_BASE"] = f"zethus-native-only-{os.getpid()}"
ROUTE_VARS = ("ZETHUS_FORCE_ROUTE", "ZETHUS_NATIVE_ROUTES", "ZETHUS_PICTURE_CORE", "ZETHUS_FIRST_FRAME_CORE", "ZETHUS_LAST_FRAME_CORE",
              "ZETHUS_QWEN_CORE", "ZETHUS_H3_CORE_DECODE", "ZETHUS_H3_CORE_PICTURES", "ZETHUS_H3_CORE_TAPE", "ZETHUS_GEMMA_CORE")
for _var in ROUTE_VARS:
    os.environ.pop(_var, None)

from app.engine.ipc import mock_core, protocol as P, routing      # noqa: E402

LTX = "ltx-2.5-22b-distilled_diffusion_model_int8_convrot"
LTX_UNCENSORED = "ltx25_uncensored_v1.1-Q6_K"
AMD = {"vendor": "AMD", "backend": "rocm", "device": "AMD Radeon RX 7900 XTX"}                  # windows+gfx1100
NVIDIA = {"vendor": "NVIDIA", "backend": "cuda", "device": "NVIDIA GeForce RTX 5070 Ti", "arch": "sm_120"}   # no row for this cell
AMD_BLOCK = {"event": "worker_ready", "gpu": "AMD Radeon RX 7900 XTX", "backend": "rocm", "vendor": "AMD", "total_vram_mb": 24560.0}
DIT2D = ("qwen21_turbo", "qwen21_base", "qwen21_noctq", "krea_noct", "krea2_turbo", "krea2_raw")
STILL_IMAGE = ("ph3_image", "minimax_h3_image", "minimax_h3_image_hybrid")
TERMINAL = ("job_completed", "job_failed", "job_cancelled", "job_rejected", "job_released")

results: list[dict] = []
skips: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return bool(ok)


def skip(name: str, why: str) -> None:
    skips.append(f"{name}: {why}")
    print(f"[SKIP] {name} - {why}", flush=True)


def detail_of(body: dict) -> str:
    d = body.get("detail")
    return d if isinstance(d, str) else json.dumps(d, default=str)


def model_id_of(family: str) -> str:
    """The stem of the family's own transformer file: what the Studio's picker shows and ``resolve_family`` matches."""
    from app.engine import engine_bridge as eb
    return eb._main_checkpoint(family)


# ------------------------------------------------------------------------------------------ tripwires
class Tripwires:
    """Every Python model, loader and child of the retired routes that the tree still has, wrapped to raise: one that runs is the failure
    this probe exists to catch. The legacy generator, its cache and its loaders are deleted (handoff 2026-12-20) and named in GONE."""

    NAMES = {}
    # The worker's text encoders, the H3 Python stages and the encode child's text kinds: wrapped where the tree still has one (a trip is the
    # failure this probe exists to catch), and named as gone once the pre-stage stages inputs only (14e, 15z)
    GONE = {
        "engine_bridge": ("generate", "_generate_family", "_solver_for", "PipelineCache", "_LOADERS", "_load_h3", "_load_ltx",
                          "_load_wan22", "_profile_pipe", "prepare_environment",
                          "_encode_text_hidden_states_worker", "_encode_text_via_child", "_encode_text_warm", "release_warm_encoders",
                          "warm_encoder_wanted", "warm_encoder_state", "_arm_warm_timer", "_encode_text_only", "_build_text_only_encoder",
                          "_encode_raw_states", "stack_text_states", "_hybrid_flush_policy", "_hybrid_last_family", "_free_host_ram_gb",
                          "_prompt_plus_stage", "upscale", "_upscale_fast", "_load_mosr", "_load_ltx_vae_upscalers",
                          "_load_wan_upscale_vae", "_release_upscale_cache", "_UPSCALE_CACHE",
                          # the latent picture stage and its child (handoff 2026-12-20): the core encodes a job's pictures from pixels
                          "first_frame_prestage", "last_frame_prestage", "_picture_prestage", "_encode_picture_only", "_encode_picture_via_child"),
        "h3_hybrid": ("_encode_conditioning_via_child", "_encode_prompt_via_child", "_encode_prompt_worker", "encode_prompt_standalone",
                      "encode_conditioning_latents", "h3_poststage", "load_standalone_vaes", "native_video_decode", "native_vae_requested",
                      "_run_h3_child", "_checked_states", "_frames_view"),
        # the Python Prompt+ writer (handoff 2026-12-20): the rewrite is the core's own on every route
        "prompt_plus": ("rewrite", "_load", "_release", "_write"),
    }

    def __enter__(self) -> "Tripwires":
        from app.engine import engine_bridge, h3_hybrid, prompt_plus
        self.modules = {"engine_bridge": engine_bridge, "h3_hybrid": h3_hybrid, "prompt_plus": prompt_plus}
        self.saved: dict = {}
        self.hits: list[str] = []
        for module, names in self.NAMES.items():
            for name in names:
                self.saved[(module, name)] = getattr(self.modules[module], name)
                setattr(self.modules[module], name, self._trip(f"{module}.{name}"))
        for module, names in self.GONE.items():
            for name in names:
                if callable(getattr(self.modules[module], name, None)):       # a name that is a call is wrapped; a stash is only named
                    self.saved[(module, name)] = getattr(self.modules[module], name)
                    setattr(self.modules[module], name, self._trip(f"{module}.{name}"))
        return self

    # whole modules deleted (handoff 2026-12-20): the encode child, whose two sides staged a picture's latents and sampled its own spill
    DELETED_MODULES = ("app.engine.encode_child",)

    def still_here(self) -> list[str]:
        """The names in GONE the tree still has, and the deleted modules it can still import."""
        return ([f"{module}.{name}" for module, names in self.GONE.items() for name in names if hasattr(self.modules[module], name)]
                + [name for name in self.DELETED_MODULES if importlib.util.find_spec(name) is not None])

    def _trip(self, name: str):
        def tripped(*_a, **_k):
            self.hits.append(name)
            raise AssertionError(f"the Python model path {name} ran")
        return tripped

    def __exit__(self, *exc) -> None:
        from app.engine import engine_bridge
        for (module, name), original in self.saved.items():
            setattr(self.modules[module], name, original)


def token_double(job, **_k):
    """The text stage's stand-in: the real one tokenises from the model store, which this probe does not require."""
    ids = [1, 2, 3]
    return {"text_token_ids": ids, "hybrid_components": [], "flush": {"policy": "full"},
            "staging": {"family": "probe", "text_stage": "probe_tokens", "prompt": job.get("prompt"), "tokens": len(ids)},
            "prestage_breakdown": {"phases_ms": {"tokenize": 0.0}, "total_ms": 0.0}}


# ------------------------------------------------------------------------------------------ the gateway
class FakeProc:
    def __init__(self, pid: int):
        self.pid, self.alive, self.exitcode = pid, True, None

    def is_alive(self) -> bool:
        return self.alive

    def terminate(self) -> None:
        self.alive = False

    def join(self, timeout=None) -> None:
        pass


class StubLock:
    """Stands in for ZethusHardwareLock: the real one lives under %LOCALAPPDATA% on C:, which a probe must not touch."""

    def status(self) -> dict:
        return {"lock": "ZethusHardwareLock", "held_by": None, "held_by_me": False}

    def release(self) -> None:
        pass


class Harness:
    def __init__(self, gateway, store: Path):
        from app import job_records
        from app.engine import engine_bridge, worker
        self.g, self.eb, self.state = gateway, engine_bridge, gateway.state
        self.lifecycle = frozenset(worker.EngineWorker.LIFECYCLE_EVENTS)
        job_records.STORE_DIR = store                           # durable records go under Temp/, never the repo's own folder
        self.store = store
        self.cmds: list[dict] = []
        self.events: list[dict] = []
        self.terminal: dict[str, dict] = {}
        self.claim_at_terminal: dict[str, str | None] = {}
        self.flags: dict[str, threading.Event] = {}
        self.hold = threading.Event()                          # set: the stand-in picks jobs up; clear: it waits
        self.hold.set()
        self.stop = threading.Event()
        self.worker_thread: threading.Thread | None = None
        self.loop: asyncio.AbstractEventLoop | None = None
        self.pid = 7100
        self.hardware = dict(AMD)
        self.mock: mock_core.MockZethusCore | None = None
        self.pipes = True
        self.state.lock = StubLock()
        catalogue = [{"model_id": LTX, "runnable": True, "kind": "video", "engine_family": "ltx25_distilled", "role": "checkpoint"},
                     {"model_id": LTX_UNCENSORED, "runnable": True, "kind": "video", "engine_family": "ltx25_uncensored",
                      "role": "checkpoint"}]
        catalogue += [{"model_id": model_id_of(f), "runnable": True, "kind": "image", "engine_family": f, "role": "checkpoint"}
                      for f in DIT2D + STILL_IMAGE]
        gateway._discover_models = lambda: [dict(row) for row in catalogue]
        self.caps_for_gate: dict | object = gateway._UNKNOWN
        gateway._core_probe_now = lambda: self.caps_for_gate                       # cached on the request path, as the gateway keeps it
        # the text stages are doubled: no checkpoint, no tokenizer file, nothing from the model store
        self.saved_prestages = (engine_bridge.core_text_prestage, engine_bridge.native_dit2d_prestage, engine_bridge._native_wan22_prestage)
        engine_bridge.core_text_prestage = token_double
        engine_bridge.native_dit2d_prestage = token_double
        engine_bridge._native_wan22_prestage = token_double
        self.start_server()
        self.worker_thread = threading.Thread(target=self._serve, daemon=True)
        self.worker_thread.start()

    # ---- server
    def start_server(self) -> None:
        import uvicorn
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        self.port = sock.getsockname()[1]
        sock.close()
        config = uvicorn.Config(self.g.app, host="127.0.0.1", port=self.port, lifespan="off", log_level="error")
        self.server = uvicorn.Server(config)
        ready = threading.Event()

        def run() -> None:
            async def main() -> None:
                self.loop = asyncio.get_running_loop()
                ready.set()
                await self.server.serve()
            asyncio.run(main())
        threading.Thread(target=run, daemon=True).start()
        ready.wait(10)
        deadline = time.time() + 10
        while time.time() < deadline and not self.server.started:
            time.sleep(0.05)
        assert self.server.started, "the gateway did not start"

    def close(self) -> None:
        self.stop.set()
        self.hold.set()
        self.stop_core()
        if self.worker_thread:
            self.worker_thread.join(timeout=5)
        self.server.should_exit = True
        self.eb.core_text_prestage, self.eb.native_dit2d_prestage, self.eb._native_wan22_prestage = self.saved_prestages

    # ---- the stand-in worker: the real dispatch seam, the real worker's terminal events
    def _serve(self) -> None:
        while not self.stop.is_set():
            try:
                cmd = self.state.cmd_q.get(timeout=0.02)
            except queue.Empty:
                continue
            self.cmds.append(cmd)
            kind = cmd.get("cmd")
            if kind == "probe_vram":
                self.emit({"event": "vram_probe_reply", "probe_id": cmd.get("probe_id"), "vram_dedicated_mb": 100.0,
                           "vram_dedicated_os_mb": 300.0, "vram_dedicated_os_sampled": True})
            elif kind == "cancel":
                flag = self.flags.get(cmd.get("job_id"))
                if flag is not None:
                    flag.set()
                self.emit({"event": "cancel_ack", "job_id": cmd.get("job_id"), "flag_set_ms": 0.1})
            elif kind == "generate":
                threading.Thread(target=self.job, args=(cmd,), daemon=True).start()

    def job(self, job: dict) -> None:
        job_id = job["job_id"]
        self.hold.wait(30)                                     # a case that stops the core first clears this
        flag = threading.Event()
        self.flags[job_id] = flag
        self.emit({"event": "job_started", "job_id": job_id, "kind": "generate"})
        try:
            result = self.eb.dispatch_generate(job, emit=self.relay, cancel_flag=flag, hardware=dict(self.hardware))
        except BaseException as exc:                           # the real run_job's terminal outcomes
            name = type(exc).__name__
            self.claim_at_terminal[job_id] = self.state.active_job_id
            if isinstance(exc, self.eb.GenerationCancelled) or name == "JobCancelled":
                self.emit({"event": "job_cancelled", "job_id": job_id, "cancel_latency_ms": None})
            else:
                self.emit({"event": "job_failed", "job_id": job_id, "error": f"{name}: {exc}"})
        else:
            self.claim_at_terminal[job_id] = self.state.active_job_id
            self.emit({"event": "job_completed", "job_id": job_id, "result": result})
        finally:
            self.flags.pop(job_id, None)

    def relay(self, evt) -> None:
        """The real worker's relay: the core's progress events pass, its lifecycle events do not (the worker owns those)."""
        if isinstance(evt, dict) and evt.get("event") not in self.lifecycle:
            self.emit(evt)

    def emit(self, evt: dict) -> None:
        """One worker event into the gateway, the way the pump delivers it (the hub's ingest runs on the server's loop)."""
        evt.setdefault("ts", time.time())
        asyncio.run_coroutine_threadsafe(self.state.hub.ingest(evt), self.loop).result(20)
        self.events.append(evt)
        if evt.get("event") in TERMINAL:
            self.terminal[evt.get("job_id")] = evt

    # ---- the mock core
    def start_core(self, caps: dict, *, steps: int = 2, step_seconds: float = 0.02, **mock) -> bool:
        try:
            self.mock = mock_core.MockZethusCore(P.control_endpoint(), P.event_endpoint(), capabilities=caps,
                                                 steps=steps, step_seconds=step_seconds, **mock)
            self.mock.start()
        except (OSError, PermissionError) as exc:
            self.mock, self.pipes = None, False
            print(f"[NOTE] the mock core's pipes cannot be opened here ({type(exc).__name__}: {exc}); the core cases are SKIP", flush=True)
            return False
        deadline = time.time() + 10
        while time.time() < deadline:
            if routing.connected_core_capabilities(refresh=True):
                return True
            time.sleep(0.1)
        return False

    def stop_core(self) -> None:
        if self.mock is not None:
            try:
                self.mock.stop()
            except Exception:                                   # noqa: BLE001 - already stopped is fine
                pass
            self.mock = None
        routing.reset_core_caps_cache()

    # ---- the client side
    def http(self, method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=data, method=method,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as exc:
            try:
                return exc.code, json.loads(exc.read() or b"{}")
            except ValueError:
                return exc.code, {}

    def wait_terminal(self, job_id: str, seconds: float = 60.0) -> dict | None:
        deadline = time.time() + seconds
        while time.time() < deadline:
            if job_id in self.terminal:
                time.sleep(0.05)                                # the claim is cleared in the same ingest as the terminal event
                return self.terminal[job_id]
            time.sleep(0.02)
        return None

    def wait_started(self, job_id: str, seconds: float = 30.0) -> bool:
        deadline = time.time() + seconds
        while time.time() < deadline:
            if any(e.get("event") == "job_started" and e.get("job_id") == job_id for e in self.events):
                return True
            time.sleep(0.02)
        return False

    def queued(self) -> int:
        return sum(1 for c in self.cmds if c.get("cmd") == "generate")

    # ---- between cases
    def reset(self, *, gate_caps: dict | None = None, hardware: dict | None = None) -> None:
        self.stop_core()
        for var in ROUTE_VARS:
            os.environ.pop(var, None)
        st = self.state
        self.hold.set()
        self.cmds.clear()
        self.events.clear()
        self.terminal.clear()
        self.claim_at_terminal.clear()
        self.flags.clear()
        st.cmd_q, st.evt_q = queue.Queue(), queue.Queue()
        st.active_job_id = None
        getattr(st, "pending_probes", {}).clear()
        st.hub.job_status.clear()
        st.hub.state["worker"] = dict(AMD_BLOCK)
        st.hub.state["last_vram"] = None
        st.hub.state["last_job"] = None
        self.pid += 1
        st.proc = FakeProc(self.pid)
        self.caps_for_gate = gate_caps if gate_caps is not None else self.g._UNKNOWN
        self.hardware = dict(hardware or AMD)

        async def ensure(timeout: float = 25.0) -> bool:
            return st.proc is not None and st.proc.is_alive()
        st.ensure_worker = ensure
        for f in self.store.glob("*.json"):
            f.unlink(missing_ok=True)
        time.sleep(0.15)                                        # let the gateway see the last case's connection close

    def body(self, **extra) -> dict:
        out = {"model_id": LTX, "prompt": "a lighthouse", "resolution": "640x384", "frames": 17}
        out.update(extra)
        return out


def load_gateway():
    import app  # noqa: F401  (the package)
    path = BACKEND / "app" / "main.py"
    spec = importlib.util.spec_from_loader("app.main", loader=None, origin=str(path))
    module = importlib.util.module_from_spec(spec)
    module.__file__ = str(path)
    sys.modules["app.main"] = module
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), module.__dict__)
    return module


# ------------------------------------------------------------------------------------------ the cases
def failed_by(h: Harness, job_id: str, *needles: str) -> tuple[bool, str]:
    """The job ended on job_failed, its error naming every needle, and the claim was held to the terminal event and then released."""
    evt = h.wait_terminal(job_id)
    if evt is None:
        return False, "no terminal event"
    error = str(evt.get("error") or "")
    missing = [n for n in needles if n not in error]
    ok = (evt["event"] == "job_failed" and "NativeCoreUnavailable" in error and not missing
          and h.claim_at_terminal.get(job_id) == job_id and h.state.active_job_id is None)
    return ok, f"{evt['event']} claim_at_terminal={h.claim_at_terminal.get(job_id)} now={h.state.active_job_id} error={error[:240]}" + (
        f" | missing {missing}" if missing else "")


def generate(h: Harness, **extra) -> tuple[int, dict, str | None]:
    status, body = h.http("POST", "/api/v1/generate", h.body(**extra))
    return status, body, body.get("job_id") if isinstance(body, dict) else None


def case_valid(h: Harness) -> None:
    if not h.start_core({"model.ltx25_distilled": "e2e_verified"}):
        return skip("1 valid native job", "no mock core")
    status, body, job_id = generate(h)
    evt = h.wait_terminal(job_id) if job_id else None
    result = (evt or {}).get("result") or {}
    specs = list(h.mock.received_specs) if h.mock else []
    check("1 a valid native job is queued, runs on the core and completes native",
          status == 200 and (evt or {}).get("event") == "job_completed" and result.get("execution_mode") == "native"
          and len(specs) == 1 and specs[0].get("text_token_ids") is not None and h.claim_at_terminal.get(job_id) == job_id
          and h.state.active_job_id is None,
          f"{status} {(evt or {}).get('event')} mode={result.get('execution_mode')} specs={len(specs)} "
          f"claim_at_terminal={h.claim_at_terminal.get(job_id)} now={h.state.active_job_id} error={str((evt or {}).get('error'))[:160]}")


def case_absent(h: Harness) -> None:
    h.reset()
    status, body, job_id = generate(h)
    ok, detail = failed_by(h, job_id, "no connected core advertises it")
    check("2 no core connected: queued (the gateway's own channel), fails by the route's reason, claim held to the terminal event",
          status == 200 and ok, f"{status} {detail}")


def case_disappearing(h: Harness) -> None:
    h.reset(gate_caps={"model.ltx25_distilled": "e2e_verified"})
    if not h.start_core({"model.ltx25_distilled": "e2e_verified"}):
        return skip("3 core that goes away", "no mock core")
    h.hold.clear()                                           # the stand-in will not pick the job up yet
    status, body, job_id = generate(h)
    accepted = list(h.mock.received_specs)
    h.stop_core()                                            # ...and now the core is gone before the dispatch reads it
    h.hold.set()
    ok, detail = failed_by(h, job_id, "no connected core advertises it")
    check("3 the core goes away between admission and dispatch: the dispatch's live read says so; nothing was handed to a core",
          status == 200 and ok and not accepted, f"{status} accepted_before={len(accepted)} {detail}")


def case_route_decisions(h: Harness) -> None:
    caps = {"model.ltx25_distilled": "e2e_verified"}
    h.reset(gate_caps=caps, hardware=NVIDIA)
    if not h.start_core(caps):
        return skip("4 wrong cell / manifest / forced route", "no mock core")
    status, _, job_id = generate(h)
    ok, detail = failed_by(h, job_id, "no native qualification for capability cell windows+sm120+single")
    check("4a a wrong capability cell: the job ends at the dispatch, by the route's reason", status == 200 and ok, f"{status} {detail}")

    h.reset(gate_caps=caps)
    if not h.start_core(caps):
        return
    manifest = ROOT / "Temp" / "native_only_routes_empty.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps({"version": 1, "minimum_qualification": "e2e_verified", "routes": [], "diagnostic_routes": []}),
                        encoding="utf-8")
    os.environ["ZETHUS_NATIVE_ROUTES"] = str(manifest)
    try:
        status, _, job_id = generate(h)
        ok, detail = failed_by(h, job_id, "no native qualification for capability cell windows+gfx1100")
        check("4b a manifest without the family: the same, naming the cell", status == 200 and ok, f"{status} {detail}")
    finally:
        os.environ.pop("ZETHUS_NATIVE_ROUTES", None)
        manifest.unlink(missing_ok=True)

    h.reset(gate_caps=caps)
    if not h.start_core(caps):
        return
    os.environ["ZETHUS_FORCE_ROUTE"] = "legacy"
    try:
        status, _, job_id = generate(h)
        ok, detail = failed_by(h, job_id, "forced by ZETHUS_FORCE_ROUTE")
        check("4c ZETHUS_FORCE_ROUTE=legacy: the job ends at the dispatch; nothing runs it elsewhere", status == 200 and ok,
              f"{status} {detail}")
    finally:
        os.environ.pop("ZETHUS_FORCE_ROUTE", None)


def case_unsupported(h: Harness) -> None:
    caps = {"model.ltx25_distilled": "e2e_verified", "model.ltx25_uncensored": "e2e_verified"}
    h.reset(gate_caps=caps)
    if not h.start_core(caps):
        return skip("5 unsupported input and shape", "no mock core")
    status, _, job_id = generate(h, image_b64="AAAA")
    ok, detail = failed_by(h, job_id, "the request carries a first frame", "which the native route does not define")
    check("5a an input the native route does not define (a first frame on this LTX row): the job fails by the route's reason",
          status == 200 and ok, f"{status} {detail}")

    before = h.queued()
    status, body, _ = generate(h, model_id=LTX_UNCENSORED, denoising_strength=0.5)
    check("5b a request validation already owns (denoise below 1.0 with no picture): 422 before a job exists",
          status == 422 and "needs an input image" in detail_of(body) and h.state.active_job_id is None and h.queued() == before,
          f"{status} {detail_of(body)[:150]} queued={h.queued() - before}")

    # a clip far past what any receipt reached: the gateway's measured-ceiling door owns it where its table is present (a 422
    # before a job exists); elsewhere the route's own ceiling ends the queued job by name. Neither reaches a core.
    before = h.queued()
    status, body, job_id = generate(h, model_id=LTX_UNCENSORED, frames=4000)
    at_admission = status == 422 and h.queued() == before and h.state.active_job_id is None
    evt = h.wait_terminal(job_id) if job_id else None
    error = str((evt or {}).get("error") or "")
    by_route = status == 200 and (evt or {}).get("event") == "job_failed" and "NativeCoreUnavailable" in error
    check("5c a shape no receipt reaches: a 422 where validation owns it, else the job ends at the dispatch by the route's reason",
          at_admission or by_route,
          f"{status} {detail_of(body)[:150] if status == 422 else ''} {(evt or {}).get('event')} {error[:200]}")


def case_occupied_and_cancel(h: Harness) -> None:
    caps = {"model.ltx25_distilled": "e2e_verified"}
    h.reset(gate_caps=caps)
    if not h.start_core(caps, steps=400, step_seconds=0.5):
        return skip("6 occupied slot / 8 cancel and recovery", "no mock core")
    status, body, job_id = generate(h)
    started = h.wait_started(job_id)
    status2, body2, _ = generate(h)
    held = h.state.active_job_id
    check("6 an occupied slot: 409, and the running job keeps its claim",
          status == 200 and started and status2 == 409 and held == job_id,
          f"first={status} started={started} second={status2} claim={held} job={job_id}")
    status3, body3 = h.http("POST", "/api/v1/cancel", {"job_id": job_id})
    evt = h.wait_terminal(job_id)
    check("8a a cancel of the running job: acknowledged, the job ends cancelled, the slot is free",
          status3 == 200 and (evt or {}).get("event") == "job_cancelled" and h.claim_at_terminal.get(job_id) == job_id
          and h.state.active_job_id is None,
          f"cancel={status3} {(evt or {}).get('event')} claim_at_terminal={h.claim_at_terminal.get(job_id)} now={h.state.active_job_id}")
    h.reset(gate_caps=caps)
    if not h.start_core(caps):
        return
    status, _, job_id = generate(h)
    evt = h.wait_terminal(job_id) if job_id else None
    check("8b recovery: after the failed and cancelled jobs the next job runs on the core and completes",
          status == 200 and (evt or {}).get("event") == "job_completed" and h.state.active_job_id is None,
          f"{status} {(evt or {}).get('event')} {str((evt or {}).get('error'))[:160]}")


def case_no_worker(h: Harness) -> None:
    h.reset()

    async def no_worker(timeout: float = 25.0) -> bool:
        return False
    saved = h.state.ensure_worker
    h.state.ensure_worker = no_worker
    try:
        status, body, _ = generate(h)
        check("7 the worker cannot start: 503, nothing queued, no claim left",
              status == 503 and h.state.active_job_id is None and h.queued() == 0,
              f"{status} {detail_of(body)[:140]}")
    finally:
        h.state.ensure_worker = saved


def case_prompt_plus(h: Harness) -> None:
    """The inline Prompt+ branch (engine_bridge._dispatch_generate): on a core route the core's own enhancer rewrites the prompt before
    a pre-stage tokenizes it. Never fatal - a failed rewrite keeps the original prompt and the outcome says so; cancelling is the one
    exception. The cases probe_engine_helpers section 7 held for the Python stage this branch replaced."""
    # the core also says it takes a thinking allowance (handoff Section 5), which is what lets the gateway send one
    caps = {"model.ltx25_distilled": "e2e_verified", "prompt.enhancer.thinking": "512"}
    rewrite = "a lighthouse in a gale, seen from the cliff path at dusk"
    plain = "a lighthouse"
    h.reset(gate_caps=caps)
    if not h.start_core(caps, enhance=rewrite):
        return skip("P Prompt+ on a core route", "no mock core")

    def run(**extra) -> tuple:
        before = len(h.mock.received_enhance_specs)
        status, _body, job_id = generate(h, **extra)
        evt = h.wait_terminal(job_id) if job_id else None
        feats = ((evt or {}).get("result") or {}).get("features") or {}
        return status, evt, feats, h.mock.received_enhance_specs[before:], (h.mock.received_specs or [{}])[-1], job_id

    status, evt, feats, enh, spec, job_id = run(prompt_enhancer="T")
    own = [e.get("event") for e in h.events if e.get("job_id") == job_id
           and e.get("event") in ("job_started", "job_completed", "job_failed", "job_cancelled")]
    check("P1 a job that asks for Prompt+ has the core rewrite the prompt first: one enhance job told the prompt, the family and the kind, "
          "then the generate whose prompt is the rewrite, and the outcome says so",
          status == 200 and (evt or {}).get("event") == "job_completed" and len(enh) == 1
          and enh[0].get("prompt") == plain and enh[0].get("family") == "ltx25_distilled" and enh[0].get("generation_kind") == "video"
          and enh[0].get("mode") == "text" and not enh[0].get("image") and spec.get("prompt") == rewrite
          and feats.get("prompt_enhancer_applied") is True and feats.get("prompt_used") == rewrite
          and feats.get("prompt_enhancer_seconds") == 0.3,
          f"{status} {(evt or {}).get('event')} enhance={json.dumps(enh)[:220]} spec_prompt={spec.get('prompt')!r} feats={json.dumps(feats)[:200]}")
    check("P1b the core's enhance lifecycle never reaches the gateway as the job's own: one job_started and one terminal event, the worker's",
          own == ["job_started", "job_completed"] and not [e for e in h.events if e.get("kind") == "enhance_prompt"], json.dumps(own))
    check("P1c a request that names no thinking allowance sends the core no thinking field (the request is the bytes it always was)",
          len(enh) == 1 and "thinking_tokens" not in enh[0], json.dumps(enh)[:200])
    status, evt, feats, enh, spec, _ = run(prompt_enhancer="T", prompt_enhancer_thinking=0)
    check("P1d the Studio's thinking choice rides the whole way: prompt_enhancer_thinking 0 reaches the core's enhance job as "
          "thinking_tokens 0, over the real wire",
          status == 200 and (evt or {}).get("event") == "job_completed" and len(enh) == 1 and enh[0].get("thinking_tokens") == 0
          and spec.get("prompt") == rewrite and feats.get("prompt_enhancer_applied") is True,
          f"{status} {(evt or {}).get('event')} enhance={json.dumps(enh)[:220]}")
    status, evt, feats, enh, spec, _ = run(prompt_enhancer="T", prompt_enhancer_thinking=64)
    check("P1e ...and 64 reaches the core as 64",
          status == 200 and len(enh) == 1 and enh[0].get("thinking_tokens") == 64, json.dumps(enh)[:220])
    status, evt, feats, enh, spec, _ = run(prompt_enhancer_thinking=64)
    check("P1f an allowance named on a job that does not ask for Prompt+ sends no enhance job at all",
          status == 200 and enh == [] and spec.get("prompt") == plain, f"enhance={len(enh)} spec_prompt={spec.get('prompt')!r}")
    status, evt, feats, enh, spec, _ = run()
    check("P2 a job that does not ask for Prompt+ sends no enhance job and runs its prompt as written",
          status == 200 and (evt or {}).get("event") == "job_completed" and enh == [] and spec.get("prompt") == plain
          and feats.get("prompt_enhancer_applied") is False and "prompt_used" not in feats,
          f"enhance={len(enh)} spec_prompt={spec.get('prompt')!r} feats={json.dumps(feats)[:160]}")
    accepted = "integrated_multimodal_description: [Shot 1] A gale over a lighthouse.\noverall_soundscape: Wind."
    status, evt, feats, enh, spec, _ = run(prompt_enhancer="T", prompt=accepted)
    check("P3 an accepted Prompt+ rewrite (a structured prompt) is not rewritten again: no enhance job, the prompt as given, applied at 0.0 s",
          status == 200 and (evt or {}).get("event") == "job_completed" and enh == [] and spec.get("prompt") == accepted
          and feats.get("prompt_enhancer_applied") is True and feats.get("prompt_enhancer_seconds") == 0.0
          and feats.get("notes") == ["Using accepted Prompt+ rewrite"],
          f"enhance={len(enh)} spec_prompt={spec.get('prompt')!r} feats={json.dumps(feats)[:200]}")

    h.reset(gate_caps=caps)
    if not h.start_core(caps, enhance="unchanged"):
        return skip("P6 an unchanged prompt", "no mock core")
    status, evt, feats, enh, spec, _ = run(prompt_enhancer="T")
    notes = feats.get("notes") or []
    check("P6 a rewrite that left the prompt as it came is not reported as applied: the job runs its original prompt, the outcome says "
          "Prompt+ is off for it and why",
          status == 200 and (evt or {}).get("event") == "job_completed" and len(enh) == 1 and spec.get("prompt") == plain
          and feats.get("prompt_enhancer_applied") is False and "prompt_used" not in feats
          and notes == ["Prompt+ left the prompt unchanged; the original prompt was used"],
          f"{status} {(evt or {}).get('event')} spec_prompt={spec.get('prompt')!r} notes={notes}")

    h.reset(gate_caps=caps)
    if not h.start_core(caps, enhance="fail"):
        return skip("P4-P5 Prompt+ failure and cancel", "no mock core")
    status, evt, feats, enh, spec, _ = run(prompt_enhancer="T")
    notes = feats.get("notes") or []
    check("P4 a failed rewrite is never fatal: the job completes on its original prompt, and the outcome says Prompt+ could not run",
          status == 200 and (evt or {}).get("event") == "job_completed" and len(enh) == 1 and spec.get("prompt") == plain
          and feats.get("prompt_enhancer_applied") is False and len(notes) == 1
          and notes[0].startswith("Prompt+ could not run (") and notes[0].endswith("; the original prompt was used")
          and "prompt_used" not in feats,
          f"{status} {(evt or {}).get('event')} spec_prompt={spec.get('prompt')!r} notes={notes}")
    h.reset(gate_caps=caps)
    if not h.start_core(caps, enhance="hang"):
        return skip("P5 a cancel during the rewrite", "no mock core")
    status, _body, job_id = generate(h, prompt_enhancer="T")
    deadline = time.time() + 10
    while time.time() < deadline and not h.mock.received_enhance_specs:
        time.sleep(0.02)
    status2, _body2 = h.http("POST", "/api/v1/cancel", {"job_id": job_id})
    evt = h.wait_terminal(job_id)
    check("P5 a cancel while the core is rewriting propagates: the job ends cancelled and no generate is sent",
          status == 200 and bool(h.mock.received_enhance_specs) and status2 == 200 and (evt or {}).get("event") == "job_cancelled"
          and h.mock.received_specs == [] and h.claim_at_terminal.get(job_id) == job_id and h.state.active_job_id is None,
          f"{status} {(evt or {}).get('event')} cancel={status2} specs={len(h.mock.received_specs)} "
          f"claim_at_terminal={h.claim_at_terminal.get(job_id)} now={h.state.active_job_id}")


def case_families(h: Harness) -> None:
    """The other families through the same seam (direct calls: the gateway leg above is the same for every family)."""
    from app.engine import engine_bridge as eb
    if not h.pipes:
        return skip("9 the other families through the seam", "no mock core")
    for family in DIT2D + STILL_IMAGE:
        job = {"job_id": f"fam_{family}", "model_id": model_id_of(family), "prompt": "a courier", "resolution": "512x512",
               "steps": 8, "seed": 42}
        h.reset()
        events: list[dict] = []
        try:
            eb.dispatch_generate(dict(job), emit=events.append, hardware=dict(AMD))
            got, ok = "returned without raising", False
        except Exception as exc:                                # noqa: BLE001
            got = f"{type(exc).__name__}: {exc}"
            ok = isinstance(exc, P.NativeCoreUnavailable)
        check(f"9a {family} with no core that advertises it: ends at the dispatch, by the route's reason",
              ok and "no connected core advertises it" in got, got[:200])
        if not h.start_core({f"model.{family}": "e2e_verified"}):
            return
        events.clear()
        try:
            out = eb.dispatch_generate(dict(job), emit=events.append, hardware=dict(AMD))
            ok = isinstance(out, dict) and out.get("execution_mode") == "native"
            got = f"execution_mode={out.get('execution_mode') if isinstance(out, dict) else out}"
        except Exception as exc:                                # noqa: BLE001
            ok, got = False, f"{type(exc).__name__}: {str(exc)[:160]}"
        check(f"9b {family} on a core that advertises it: runs there and comes back native", ok, got)


def pose_picture_url() -> str:
    """A 64x64 black picture as a data URL: on the wire, what a rendered OpenPose map looks like."""
    import base64
    import io

    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (0, 0, 0)).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def krea_fixture() -> Path:
    """What the Krea text pre-stage resolves by name: a tokenizer beside the encoder's own file (``NATIVE_DIT2D_TOKENIZERS``), in
    place of the model store this probe does not require. The encoder file is a placeholder: the core encodes the prompt."""
    from tokenizers import Tokenizer, models, pre_tokenizers

    from app.engine import qwen_tokens
    fixture = Path(tempfile.mkdtemp(prefix="krea_pose_", dir=str(ROOT / "Temp")))
    encoder = fixture / "Qwen3-VL-4B-Instruct"
    encoder.mkdir()
    (encoder / "Qwen3-VL-4B-Instruct_text_bf16.safetensors").write_bytes(b"fixture: the core encodes the prompt; nothing reads this file")
    tokenizer = Tokenizer(models.WordLevel({"<unk>": 0, "<|endoftext|>": qwen_tokens.TEXT_PAD, "a": 4, "courier": 5}, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.save(str(encoder / "tokenizer.json"))
    return fixture


@contextlib.contextmanager
def real_krea_prestage(h: Harness, store: Path):
    """The real Krea text pre-stage on the dispatch path for the length of a block, with ``store`` in place of the model store."""
    from app import config
    real_store = config.CKPTS_DIR
    config.CKPTS_DIR = store
    h.eb.native_dit2d_prestage = h.saved_prestages[1]
    try:
        yield
    finally:
        config.CKPTS_DIR = real_store
        h.eb.native_dit2d_prestage = token_double


@contextlib.contextmanager
def linux_cell(cell: str = "linux+sm120+single"):
    """The route table read at a Linux cell, whatever this host is: the LTX rows there are labelled hybrid."""
    from app.engine.ipc import routing
    real = routing.capability_cell
    routing.capability_cell = lambda hardware=None: cell
    try:
        yield
    finally:
        routing.capability_cell = real


def case_krea_pose(h: Harness) -> None:
    """The gateway's own request path for the refusals, then the seam with the real pre-stage for what a job that gets past it finds."""
    from app.engine import engine_bridge as eb
    krea = model_id_of("krea2_turbo")
    caps = {"model.krea2_turbo": "e2e_verified"}
    pose = pose_picture_url()
    gap = "not available on the native route"
    body = {"model_id": krea, "prompt": "a courier", "resolution": "1024x1024", "frames": None, "steps": 8}
    detector_before = [hit for hit in h.wires.hits if "krea_pose" in hit]

    h.reset(gate_caps=caps)
    if not h.start_core(caps):
        return skip("12 Krea Pose Control: PV is not offered, V is native", "no mock core")

    def refused(**extra) -> tuple[int, str, str | None, int]:
        """One request and its answer; a job it queued despite the expectation is waited for, so the next request is judged on its own."""
        before = h.queued()
        status, reply, job_id = generate(h, **body, **extra)
        if job_id:
            h.wait_terminal(job_id)
        return status, detail_of(reply), job_id, h.queued() - before

    status, detail, job_id, queued = refused(krea_pose_image=pose, krea_pose_mode="PV")
    check("12a PV named on the request: 422 before a job exists, naming the gap and V as the mode to use; not queued, so never run as V",
          status == 422 and gap in detail and " V" in detail and job_id is None and queued == 0 and h.state.active_job_id is None,
          f"{status} {detail[:240]} job={job_id} queued={queued}")
    status, detail, job_id, queued = refused(krea_pose_image=pose)
    check("12b a pose picture with no mode named (the pre-stage reads it as PV): the same 422 - a photo is not passed off as a pose map",
          status == 422 and gap in detail and job_id is None and queued == 0, f"{status} {detail[:240]} job={job_id} queued={queued}")
    status, detail, job_id, queued = refused(krea_pose_mode="PV")
    check("12c PV named with no pose picture keeps request validation's own, more precise 422",
          status == 422 and "krea_pose_mode requires krea_pose_image" in detail and job_id is None and queued == 0,
          f"{status} {detail[:200]} job={job_id} queued={queued}")

    # V through the gateway, the real pre-stage on the path
    h.reset(gate_caps=caps)
    if not h.start_core(caps):
        return
    fixture = krea_fixture()
    real = h.saved_prestages[1]
    try:
        with real_krea_prestage(h, fixture):
            status, reply, job_id = generate(h, **body, krea_pose_image=pose, krea_pose_mode="V")
            evt = h.wait_terminal(job_id) if job_id else None
        specs = list(h.mock.received_specs) if h.mock else []
        result = (evt or {}).get("result") or {}
        check("12d V named on the request: admitted, the real pre-stage stages the pose map for the core, the job runs there and completes native",
              status == 200 and (evt or {}).get("event") == "job_completed" and result.get("execution_mode") == "native"
              and len(specs) == 1 and len(specs[0].get("image_refs") or []) == 1 and gap not in str((evt or {}).get("error")),
              f"{status} {(evt or {}).get('event')} mode={result.get('execution_mode')} specs={len(specs)} "
              f"refs={len(specs[0].get('image_refs') or []) if specs else '-'} error={str((evt or {}).get('error'))[:200]}")

        # the pre-stage on its own: V passes the map on as it is
        with real_krea_prestage(h, fixture):
            staged = real({"model_id": krea, "prompt": "a courier", "krea_pose_image": pose, "krea_pose_mode": "V"})
        import base64
        import io

        from PIL import Image
        sent = Image.open(io.BytesIO(base64.b64decode(staged["cond_picture_b64"][0].split(",", 1)[1]))).convert("RGB")
        check("12e the pre-stage with V: the pose map is staged as it is (one conditioning picture, the pose first) and the prompt's ids carry its span",
              len(staged["cond_picture_b64"]) == 1 and sent.size == (64, 64) and set(sent.getdata()) == {(0, 0, 0)}
              and staged["staging"]["conditioning_pose"] is True and staged["staging"]["conditioning_refs"] == 0
              and 151652 in staged["text_token_ids"] and len(staged["text_token_ids"]) > 34 + 5,
              f"pictures={len(staged['cond_picture_b64'])} size={sent.size} staging={json.dumps(staged['staging'])[:200]}")

        # the second door: a PV job that reaches the seam anyway ends in the pre-stage, by name, before the tokenizer is read
        for label, store in (("a tokenizer in reach", fixture), ("no tokenizer in reach", fixture / "nothing")):
            h.reset(gate_caps=caps)
            if not h.start_core(caps):
                break
            with real_krea_prestage(h, store):
                events: list[dict] = []
                try:
                    eb.dispatch_generate({"job_id": "krea_pv", **body, "seed": 42, "krea_pose_image": pose, "krea_pose_mode": "PV"},
                                         emit=events.append, hardware=dict(AMD))
                    got = "returned a result"
                except Exception as exc:                            # noqa: BLE001
                    got = f"{type(exc).__name__}: {exc}"
            handed = len(h.mock.received_specs) if h.mock else 0
            check(f"12f a PV job at the seam ({label}): the pre-stage refuses by name, {eb.HybridStagingRefused.__name__}, and nothing reaches a core",
                  got.startswith(f"{eb.HybridStagingRefused.__name__}:") and gap in got and handed == 0, f"{got[:260]} handed={handed}")

        # the pre-stage alone with PV, both stores empty: the refusal comes before anything is read from the model store
        from app import config
        real_store, real_engine = config.CKPTS_DIR, config.REFERENCE_ENGINE_ROOT
        empty = Path(tempfile.mkdtemp(prefix="krea_pose_empty_", dir=str(ROOT / "Temp")))
        config.CKPTS_DIR = config.REFERENCE_ENGINE_ROOT = empty
        try:
            real({"model_id": krea, "prompt": "a courier", "krea_pose_image": pose, "krea_pose_mode": "PV"})
            got = "returned a result"
        except Exception as exc:                                    # noqa: BLE001
            got = f"{type(exc).__name__}: {exc}"
        finally:
            config.CKPTS_DIR, config.REFERENCE_ENGINE_ROOT = real_store, real_engine
            shutil.rmtree(empty, ignore_errors=True)
        check("12g the pre-stage with PV and no tokenizer anywhere: the gap is named (not a missing checkpoint, and no detector)",
              got.startswith(f"{eb.HybridStagingRefused.__name__}:") and gap in got and "checkpoint missing" not in got, got[:240])
    finally:
        shutil.rmtree(fixture, ignore_errors=True)

    offered = {f: eb.describe_model(model_id_of(f), f)["features"] for f in eb.KREA_FAMILIES}
    elsewhere = {f: eb.describe_model(model_id_of(f), f)["features"] for f in ("qwen21_turbo", "ltx25_distilled")}
    check("12h the catalogue publishes PV as pending on the three Krea families (the Studio shows the control disabled) and on no other family",
          all(v.get("krea_pose_pv") == "pending" for v in offered.values())
          and all("krea_pose_pv" not in v for v in elsewhere.values()), json.dumps({**offered, **elsewhere}))
    check("12i the pre-stage has no detector left to call, admission names the same gap, and the detector was not entered anywhere in this case",
          "from .krea_pose" not in inspect.getsource(real) and "extract_openpose" not in inspect.getsource(real)
          and getattr(eb, "KREA_POSE_PV_UNAVAILABLE", None) and "KREA_POSE_PV_UNAVAILABLE" in inspect.getsource(h.g.check_krea_conditioning)
          and [hit for hit in h.wires.hits if "krea_pose" in hit] == detector_before, json.dumps(h.wires.hits))
    bridge_source = inspect.getsource(eb)
    check("12j the Python DWPose detector is deleted (app.engine.krea_pose is not importable), and the one path left, the pre-stage, "
          "refuses PV by the route's own name instead of drawing a photo as V (the legacy generator that also refused it is deleted)",
          importlib.util.find_spec("app.engine.krea_pose") is None and "extract_openpose" not in bridge_source
          and bridge_source.count("raise HybridStagingRefused(KREA_POSE_PV_UNAVAILABLE)") == 1
          and "def _generate_family(" not in bridge_source,
          json.dumps({"importable": importlib.util.find_spec("app.engine.krea_pose") is not None,
                      "prestage_refusals": bridge_source.count("raise HybridStagingRefused(KREA_POSE_PV_UNAVAILABLE)")}))


def case_kept_components(h: Harness) -> None:
    """13 What a job kept on this side is what its pre-stage says: an empty list is none (every stage ran in the core), and that is not a missing key."""
    from app.engine import engine_bridge as eb
    if hasattr(eb, "kept_components"):
        check("13a a present empty list is none, on a row labelled hybrid or native alike; a named component is itself",
              eb.kept_components({"hybrid_components": []}, "hybrid") == [] and eb.kept_components({"hybrid_components": []}, "native") == []
              and eb.kept_components({"hybrid_components": ["video_vae"]}, "hybrid") == ["video_vae"])
        check("13b a missing key is not an empty list: a hybrid row's job is read as having kept the text encoder, a native row's as none",
              eb.kept_components({}, "hybrid") == [eb.HYBRID_TEXT_ENCODER] and eb.kept_components({}, "native") == [])
    else:
        check("13a the seam reads the components a pre-stage kept through one function (kept_components)", False, "no such function at HEAD")

    caps = {"model.ltx25_distilled": "e2e_verified", "text.gemma4": "e2e_verified"}
    h.reset(gate_caps=caps)
    if not h.start_core(caps):
        return skip("13 what a job kept on this side", "no mock core")
    with linux_cell():
        status, reply, job_id = generate(h)
        evt = h.wait_terminal(job_id) if job_id else None
    result = (evt or {}).get("result") or {}
    routes = result.get("component_routes") or {}
    check("13c an LTX job on a row labelled hybrid, on a core that encodes its text: every stage ran in the core, and the receipt says so",
          status == 200 and (evt or {}).get("event") == "job_completed" and result.get("execution_mode") == "native"
          and result.get("hybrid_components") == [] and "text_encoder" not in routes,
          f"{status} {(evt or {}).get('event')} mode={result.get('execution_mode')} components={result.get('hybrid_components')} "
          f"routes={json.dumps(routes)[:200]} error={str((evt or {}).get('error'))[:160]}")


# ------------------------------------------------------------------------------------------ cases 14 and 15
H3 = "h3_fl2va"
H3_OMNI = "h3_fasth3_omni"
H3_STAGES = {"text.qwen3vl": "e2e_verified", "pictures.h3": "e2e_verified", "decode.h3": "e2e_verified"}
H3_BODY = {"prompt": "a courier crosses a bridge", "resolution": "512x288", "frames": 22, "steps": 4, "seed": 7}


@contextlib.contextmanager
def in_env(**words):
    """Owner words (ZETHUS_*) for the length of a block; a None unsets one."""
    saved = {name: os.environ.get(name) for name in words}
    for name, value in words.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def h3_fixture() -> Path:
    """What the H3 pre-stage resolves by name: a tokenizer beside the family's own encoder file (FAMILY_SPECS), in place of the model store this probe
    does not require. The encoder file is a placeholder: the core encodes the prompt."""
    from tokenizers import Tokenizer, models, pre_tokenizers

    from app.engine import engine_bridge as eb, qwen_tokens

    fixture = Path(tempfile.mkdtemp(prefix="h3_stage_", dir=str(ROOT / "Temp")))
    (fixture / Path(eb.FAMILY_SPECS[H3]["files"]["text_encoder"]).name).write_bytes(b"fixture: the core encodes the prompt; nothing reads this file")
    vocab = {"<unk>": 0, "<|endoftext|>": qwen_tokens.TEXT_PAD, "courier": 4, "crosses": 5, "a": 6, "bridge": 7}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.save(str(fixture / qwen_tokens.TOKENIZER_FILE))
    return fixture


@contextlib.contextmanager
def real_h3_store(fixture: Path):
    """The fixture in place of the model store for the length of a block."""
    from app import config

    real = config.CKPTS_DIR, config.REFERENCE_ENGINE_ROOT
    config.CKPTS_DIR = config.REFERENCE_ENGINE_ROOT = fixture
    try:
        yield
    finally:
        config.CKPTS_DIR, config.REFERENCE_ENGINE_ROOT = real


@contextlib.contextmanager
def mux_double(calls: list):
    """``exporter.finalize`` as a stand-in: no ffmpeg here. It records what the post-stage handed it and answers what the real one does."""
    from app.engine import exporter

    real = exporter.finalize

    def finalize(job_id, frames, fps, codec, audio=None, sample_rate=None, **_more):
        calls.append({"job_id": job_id, "frames": len(frames), "fps": float(fps), "codec": codec,
                      "size": tuple(int(side) for side in frames[0].shape[:2]),
                      "samples": None if audio is None else int(audio.shape[0]), "rate": sample_rate})
        return {"url": f"/outputs/videos/{job_id}.mp4", "file": str(ROOT / "outputs" / "videos" / f"{job_id}.mp4"), "bytes": 4096,
                "frames": len(frames), "duration_s": len(frames) / float(fps), "codec": codec}

    exporter.finalize = finalize
    try:
        yield calls
    finally:
        exporter.finalize = real


def picture_file(path: Path, width: int, height: int) -> str:
    """A width x height picture written to ``path``."""
    from PIL import Image

    Image.new("RGB", (width, height), (30, 90, 160)).save(path)
    return str(path)


def run_h3(h: Harness, name: str, **extra):
    """One H3 job through the real seam and the real pre-stage (the route read at this host's cell unless a caller wraps it in linux_cell)."""
    from app.engine import engine_bridge as eb

    events: list[dict] = []
    try:
        out = eb.dispatch_generate({"job_id": f"case15_{name}", "model_id": model_id_of(extra.pop("family", H3)), **H3_BODY, **extra},
                                   emit=events.append, hardware=dict(h.hardware))
        return out, "returned a result"
    except Exception as exc:                                    # noqa: BLE001
        return None, f"{type(exc).__name__}: {exc}"


def wire_ids(spec: dict, ids: list[int]) -> tuple:
    """The token ids as the core receives them (inline int32 little endian), read at the buffer's own length so a spec that carries other ids still reports."""
    import struct

    data = (spec.get("text_token_ids") or {}).get("inline_bytes") or b""
    return struct.unpack(f"<{len(data) // 4}i", data[:4 * (len(data) // 4)])


def case_ltx_hybrid_row(h: Harness) -> None:
    """14 An LTX 2.5 row labelled hybrid (the Linux cells'): the core's own text stage or the job ends by name - the worker's Gemma encoder is gone."""
    head = f"{h.eb.HybridStagingRefused.__name__}: ltx25_distilled: the core does not take this job's text stage (text.gemma4)"
    whole = {"model.ltx25_distilled": "e2e_verified", "text.gemma4": "e2e_verified"}
    for tag, label, offered, words, needle in (
        ("14a", "a core that does not advertise text.gemma4", {key: value for key, value in whole.items() if key != "text.gemma4"}, {},
         "the connected core does not advertise it"),
        ("14b", "ZETHUS_GEMMA_CORE=0 on a core that advertises it", whole, {"ZETHUS_GEMMA_CORE": "0"},
         "ZETHUS_GEMMA_CORE=0 turns the core's stage off"),
        ("14c", "a core whose claim is build_verified, below the route table's minimum", {**whole, "text.gemma4": "build_verified"}, {},
         "the core claims it as build_verified"),
    ):
        h.reset(gate_caps=offered)
        if not h.start_core(offered):
            return skip("14 an LTX 2.5 row labelled hybrid", "no mock core")
        with linux_cell(), in_env(**words):
            status, reply, job_id = generate(h)
            evt = h.wait_terminal(job_id) if job_id else None
        error = str((evt or {}).get("error") or "")
        check(f"{tag} {label}: the job ends in the pre-stage by name, the claim is released, and nothing reaches the core",
              status == 200 and (evt or {}).get("event") == "job_failed" and error.startswith(head) and needle in error
              and "nothing on this side encodes text" in error and h.claim_at_terminal.get(job_id) == job_id
              and h.state.active_job_id is None and not h.mock.received_specs,
              f"{status} {(evt or {}).get('event')} handed={len(h.mock.received_specs)} error={error[:340]}")
    low = {**whole, "text.gemma4": "build_verified"}
    h.reset(gate_caps=low)
    if not h.start_core(low):
        return
    with linux_cell(), in_env(ZETHUS_GEMMA_CORE="1"):
        status, reply, job_id = generate(h)
        evt = h.wait_terminal(job_id) if job_id else None
    result = (evt or {}).get("result") or {}
    check("14d the same core with ZETHUS_GEMMA_CORE=1 (the owner asks for the stage by name): the job runs whole in the core and completes native",
          status == 200 and (evt or {}).get("event") == "job_completed" and result.get("execution_mode") == "native"
          and result.get("hybrid_components") == [] and len(h.mock.received_specs) == 1 and h.state.active_job_id is None,
          f"{status} {(evt or {}).get('event')} mode={result.get('execution_mode')} handed={len(h.mock.received_specs)} "
          f"error={str((evt or {}).get('error'))[:200]}")
    check("14e the worker's Gemma encoder was never entered (no Python model ran), and the pre-stage has nothing left to encode with",
          not [hit for hit in h.wires.hits if "text" in hit or "encode" in hit] and not h.wires.still_here(),
          json.dumps({"hits": h.wires.hits, "still_here": h.wires.still_here()}))


def case_h3_inputs_only(h: Harness) -> None:
    """15 An H3 job's pre-stage stages inputs only - token ids, picture pixels, the noise tape - and the core runs every model stage; one it does not
    take ends the job by name. The real seam and the real pre-stage, a mock core that decodes, a tokenizer fixture and a mux stand-in."""
    from app.engine import engine_bridge as eb, h3_hybrid, qwen_tokens
    from app.engine.ipc import staging

    if not h.pipes:
        return skip("15 an H3 job's pre-stage stages inputs only", "no mock core")
    fixture = h3_fixture()
    encoder = next(fixture.glob("*.safetensors"))
    decoded = Path(tempfile.mkdtemp(prefix="h3_decoded_", dir=str(ROOT / "Temp")))
    calls: list[dict] = []
    geometry = h3_hybrid.latent_geometry(22, 288, 512, 24.0)
    prompt = H3_BODY["prompt"]
    caps = {"model.h3_fl2va": "e2e_verified", "model.h3_fasth3_omni": "e2e_verified", **H3_STAGES}
    refuse = f"{eb.HybridStagingRefused.__name__}: h3_fl2va: the core does not take this job's "
    try:
        with mux_double(calls), real_h3_store(fixture):
            # ---- every stage taken: a text-only job runs whole in the core
            h.reset()
            if not h.start_core(caps, decode_outputs=True, decoded_dir=str(decoded)):
                return skip("15 an H3 job's pre-stage stages inputs only", "no mock core")
            out, got = run_h3(h, "all")
            spec = (h.mock.received_specs or [{}])[-1]
            ids = qwen_tokens.prompt_token_ids(encoder, prompt)
            routes = (out or {}).get("component_routes") or {}
            staged = (out or {}).get("staging") or {}
            check("15a a text-only job, every stage taken: the prompt's token ids and the job's noise tape are what reaches the core, the job asks it to decode, and it completes native",
                  isinstance(out, dict) and out.get("execution_mode") == "native" and out.get("hybrid_components") == []
                  and wire_ids(spec, ids) == tuple(ids) and "text_hidden_states" not in spec and "text_token_tags" not in spec
                  and (spec.get("initial_video_noise") or {}).get("path") and (spec.get("initial_audio_noise") or {}).get("path")
                  and spec.get("decode_outputs") is True and routes.get("video_vae") == "native" and routes.get("audio_vae") == "native"
                  and "python_compatibility" not in routes.values() and "text_encoder" not in routes
                  and (out.get("poststage") or {}).get("source") == "core" and str(out.get("video_url", "")).endswith(".mp4") and out.get("frames") == 22,
                  f"{got[:220]} mode={(out or {}).get('execution_mode')} routes={json.dumps(routes)[:170]}")
            check("15b the receipt names the stage that made the text and the one that decoded, and stages no hidden state, token tags or text cache",
                  staged.get("text_stage") == "core_qwen3vl" and staged.get("decode_stage") == "core" and staged.get("tokens") == len(ids)
                  and staged.get("token_ids_sha256") == eb.text_token_ids_digest(ids) and "text_cache" not in staged
                  and "text_hidden_states" not in staged and "text_token_tags" not in staged,
                  json.dumps({key: value for key, value in staged.items() if key != "geometry"})[:280])

            import numpy as np

            def tape_digest(seed: int, name: str) -> str:
                """The sha256 the staging writer records for the reference's own CPU draw of this seed."""
                noises = h3_hybrid.draw_initial_noise(seed, geometry, [])
                work = Path(tempfile.mkdtemp(prefix="h3_tape_", dir=str(ROOT / "Temp")))
                try:
                    return staging.write_safetensors(work / f"{name}.safetensors",
                                                     {name: np.ascontiguousarray(noises[name], dtype="<f4")})["sha256"]
                finally:
                    shutil.rmtree(work, ignore_errors=True)

            again, _ = run_h3(h, "again")
            other, _ = run_h3(h, "other", seed=8)
            drawn = ((out or {}).get("staging") or {}).get("video_noise") or {}
            check("15c the noise tape is the reference's own CPU draw for the job's seed - the same for the same seed, another for another - and nothing staged it but that draw",
                  bool(drawn.get("sha256")) and drawn.get("sha256") == tape_digest(7, "video_noise")
                  and ((out or {}).get("staging") or {}).get("audio_noise", {}).get("sha256") == tape_digest(7, "audio_noise")
                  and ((again or {}).get("staging") or {}).get("video_noise", {}).get("sha256") == drawn.get("sha256")
                  and ((other or {}).get("staging") or {}).get("video_noise", {}).get("sha256") not in ("", None, drawn.get("sha256")),
                  f"{got[:120]} tape={json.dumps(drawn)[:120]}")
            check("15d the post-stage muxes what the core decoded - 22 frames of 288x512 and the waveform it wrote at 32 kHz - and decodes nothing here",
                  calls[:1] == [{"job_id": "case15_all", "frames": 22, "fps": 24.0, "codec": "h264", "size": (288, 512), "samples": 33333, "rate": 32000}],
                  json.dumps(calls[:1]))

            # ---- the core draws the tape
            h.reset()
            if not h.start_core({**caps, "tape.h3": "e2e_verified"}, decode_outputs=True, decoded_dir=str(decoded)):
                return
            out, got = run_h3(h, "core_tape")
            spec = (h.mock.received_specs or [{}])[-1]
            check("15e a core that draws the tape (tape.h3): no noise file is staged, the ids still go, and the receipt names the core's draw",
                  isinstance(out, dict) and "initial_video_noise" not in spec and "initial_audio_noise" not in spec
                  and (out or {}).get("staging", {}).get("noise_tape") == "core" and (out or {}).get("execution_mode") == "native",
                  f"{got[:200]} noise={spec.get('initial_video_noise')}")

            # ---- pictures
            h.reset()
            if not h.start_core(caps, decode_outputs=True, decoded_dir=str(decoded)):
                return
            first = picture_file(decoded / "first.png", 640, 360)
            out, got = run_h3(h, "first", image_path=first)
            spec = (h.mock.received_specs or [{}])[-1]
            pictures = ((out or {}).get("staging") or {}).get("pictures") or []
            with_pictures = qwen_tokens.prompt_token_ids_with_pictures(encoder, prompt, 1)
            check("15f a job with a first picture: the picture goes as raw pixels and the prompt as ids with one placeholder; no tape is staged here (the core's picture stage draws it)",
                  isinstance(out, dict) and str((spec.get("first_picture_rgb") or {}).get("path", "")).endswith("first_picture.rgb")
                  and wire_ids(spec, with_pictures) == tuple(with_pictures) and qwen_tokens.IMAGE_PAD in with_pictures
                  and "initial_video_noise" not in spec and "initial_audio_noise" not in spec and out.get("execution_mode") == "native",
                  f"{got[:200]} picture={spec.get('first_picture_rgb')} ids={len(with_pictures)}")
            try:
                direct = eb.hybrid_prestage({"job_id": "case15_pixels", "model_id": model_id_of(H3), **H3_BODY, "image_path": first}, emit=None,
                                            core_capabilities=caps, staging_root=str(decoded), flush=lambda note=None: {"policy": "probe"})
            except Exception as exc:                                # noqa: BLE001
                direct, got = {}, f"{type(exc).__name__}: {exc}"
            pixels = Path(direct["first_picture_rgb_path"]).read_bytes() if direct.get("first_picture_rgb_path") else b""
            check("15g the pixels are what picture_pixels makes of the picture (upright, RGB, resized to the job's size), and the pre-stage keeps nothing on this side",
                  pixels == h3_hybrid.picture_pixels(None, first, width=512, height=288) and len(pixels) == 512 * 288 * 3
                  and direct.get("hybrid_components") == [] and direct.get("decode_outputs") is True
                  and direct.get("staging", {}).get("picture_stage") == "core"
                  and [p["anchor"] for p in direct.get("staging", {}).get("pictures") or []] == ["first"] and "text_cache" not in direct.get("staging", {}),
                  f"{got[:160]} pixels={len(pixels)} staging={json.dumps({k: v for k, v in direct.get('staging', {}).items() if k != 'geometry'})[:220]}")
            out, got = run_h3(h, "refs", family=H3_OMNI, image_refs=[picture_file(decoded / "ref.png", 200, 80)])
            spec = (h.mock.received_specs or [{}])[-1]
            pictures = ((out or {}).get("staging") or {}).get("pictures") or []
            check("15h a FastH3 Omni job with one reference: it goes as raw RGB on a canvas of its own, named as the core reads it, and the prompt carries its placeholder",
                  isinstance(out, dict) and [str(r.get("path", "")).replace("\\", "/").split("/")[-1] for r in spec.get("image_refs") or []]
                  == ["reference_0_608x256.rgb"]
                  and pictures and pictures[0]["anchor"] == "ref0" and pictures[0]["width"] == 608 and pictures[0]["height"] == 256
                  and pictures[0]["bytes"] == 608 * 256 * 3 and "initial_video_noise" not in spec,
                  f"{got[:200]} refs={json.dumps(spec.get('image_refs'))[:160]} pictures={json.dumps(pictures)[:200]}")

            # ---- a camera move (M1-060): conditioning the encoder reads out of the prompt, and every core validator refuses a move but static. The worker's
            # encoder folded its words into the prompt; the pre-stage that tokenises does the same, and the core is not told of a move it has no input for
            for tag, move, applied in (("15h2", "pan_left", True), ("15h3", "dolly", False)):
                out, got = run_h3(h, "camera_" + move, camera_motion=move)
                spec = (h.mock.received_specs or [{}])[-1]
                words = eb.camera_motion_prompt(prompt, move)
                want = qwen_tokens.prompt_token_ids(encoder, words) if applied else ids
                record = (out or {}).get("camera_move") or {}
                check(f"{tag} a camera move {move!r} ({'its words are in the prompt the ids are made from, as the worker\'s encoder had them' if applied else 'an id this build does not know: dropped, as the worker dropped it'}), "
                      "the spec carries no move for the core to refuse, and the receipt keeps the record",
                      isinstance(out, dict) and out.get("execution_mode") == "native" and wire_ids(spec, want) == tuple(want)
                      and (len(want) == len(ids) + 3 if applied else want == ids) and "camera_motion" not in spec
                      and record.get("move") == move and record.get("applied") is applied and record.get("prompt_typed") == prompt
                      and record.get("prompt_encoded") == words,
                      f"{got[:200]} ids={len(wire_ids(spec, want))}/{len(want)} camera_motion={spec.get('camera_motion')!r} record={json.dumps(record)[:220]}")

            # ---- a stage the core does not take: the pre-stage ends the job by name, before anything reaches a core
            def prestage(name: str, capabilities: dict, words: dict | None = None, **extra) -> str:
                job = {"job_id": f"case15_{name}", "model_id": model_id_of(extra.pop("family", H3)), **H3_BODY, **extra}
                try:
                    with in_env(**(words or {})):
                        eb.hybrid_prestage(job, emit=None, core_capabilities=capabilities, staging_root=str(decoded),
                                           flush=lambda note=None: {"policy": "probe"})
                    return "returned a result"
                except Exception as exc:                                # noqa: BLE001
                    return f"{type(exc).__name__}: {exc}"

            def without(*drop: str) -> dict:
                return {key: value for key, value in caps.items() if key not in drop}

            low = {key: "operator_verified" if value == "e2e_verified" and key != f"model.{H3}" else value for key, value in caps.items()}
            text_only = (refuse + "text stage (text.qwen3vl)", "nothing on this side encodes text")
            pictured = (refuse + "pictures stage (pictures.h3)", "nothing on this side makes a job's pictures")
            decode = (refuse + "decode stage (decode.h3)", "nothing on this side decodes a clip")
            advertised = "the connected core does not advertise it"
            for tag, label, capabilities, words, extra, needles in (
                ("15i", "no text.qwen3vl, a text-only job", without("text.qwen3vl"), {}, {}, text_only + (advertised,)),
                ("15j", "no pictures.h3, a job with a first picture", without("pictures.h3"), {}, {"image_path": first}, pictured + (advertised,)),
                ("15k", "no decode.h3", without("decode.h3"), {}, {}, decode + (advertised,)),
                ("15l", "ZETHUS_QWEN_CORE=0", caps, {"ZETHUS_QWEN_CORE": "0"}, {}, text_only + ("ZETHUS_QWEN_CORE=0 turns the core's stage off",)),
                ("15m", "ZETHUS_H3_CORE_PICTURES=0, a job with a first picture", caps, {"ZETHUS_H3_CORE_PICTURES": "0"}, {"image_path": first},
                 pictured + ("ZETHUS_H3_CORE_PICTURES=0 turns the core's stage off",)),
                ("15n", "ZETHUS_H3_CORE_DECODE=0", caps, {"ZETHUS_H3_CORE_DECODE": "0"}, {}, decode + ("ZETHUS_H3_CORE_DECODE=0 turns the core's stage off",)),
                ("15o", "claims of operator_verified, below the route table's minimum, and no word by name", low, {}, {},
                 text_only + ("claims it as operator_verified", "ZETHUS_QWEN_CORE=1 does not ask for it by name")),
            ):
                said = prestage("refuse_" + tag, capabilities, words, **extra)
                check(f"{tag} {label}: the pre-stage refuses by name and says why, and that nothing on this side runs the stage",
                      all(needle in said for needle in needles), said[:340])
            said = prestage("refuse_odd", caps, resolution="500x288", image_path=first)
            check("15p a picture job whose size is not a multiple of 16: refused by name - the core's picture stage does not take it and nothing here makes the pictures",
                  said.startswith(f"{eb.HybridStagingRefused.__name__}: h3_fl2va: the core's picture stage takes a size that is a multiple of 16 (500x288 is not)")
                  and "nothing on this side makes a job's pictures" in said, said[:300])
            said = prestage("refuse_window", caps, prompt="courier " * 2100)
            check("15q a prompt over the core's window: refused by name with the count, not trimmed and not encoded here",
                  said.startswith(f"{eb.HybridStagingRefused.__name__}: h3_fl2va: the prompt is 2100 tokens, more than the core's window (2048)")
                  and "nothing on this side encodes text" in said, said[:300])
            said = prestage("refuse_window_pictured", caps, image_path=first, prompt="courier " * 1950)
            check("15r a picture job whose prompt, once its picture's 144 rows are counted, is over the window: refused by name",
                  said.startswith(f"{eb.HybridStagingRefused.__name__}: h3_fl2va: the prompt with its pictures is 2098 tokens, more than the core's window (2048)")
                  and "nothing on this side makes this job's pictures" in said, said[:300])
            said = prestage("refuse_reference", caps, family=H3_OMNI, image_refs=["not a picture"])
            check("15s a reference that cannot be read: refused by name, not dropped from the job (the core takes a job's references in order, or none)",
                  said == f"{eb.HybridStagingRefused.__name__}: h3_fasth3_omni: reference picture 1 could not be read; the core's picture stage takes "
                          "the references of a job in the order they were given, or none", said[:300])

            # ---- the same through the seam
            for tag, label, dropped, needles, cell in (
                ("15t", "no text.qwen3vl", "text.qwen3vl", text_only, {}),
                ("15u", "no decode.h3", "decode.h3", decode, {}),
                ("15v", "no decode.h3, on the row labelled hybrid", "decode.h3", decode, {"cell": "linux+sm120+single"}),
            ):
                h.reset()
                if not h.start_core(without(dropped)):
                    return
                with linux_cell(**cell):
                    out, got = run_h3(h, "seam_" + tag)
                check(f"{tag} {label}: the job ends at the seam in the pre-stage, by name, and nothing reaches the core",
                      all(needle in got for needle in needles) and not h.mock.received_specs and isinstance(out, type(None)), got[:300])
            h.reset()
            if not h.start_core(low, decode_outputs=True, decoded_dir=str(decoded)):
                return
            with in_env(ZETHUS_QWEN_CORE="1", ZETHUS_H3_CORE_DECODE="1", ZETHUS_H3_CORE_PICTURES="1"):
                out, got = run_h3(h, "named", image_path=first)
            check("15w the owner's word by name (=1) takes the stages at a claim below the minimum, and the job completes native",
                  isinstance(out, dict) and out.get("execution_mode") == "native" and out.get("hybrid_components") == [], got[:300])
            h.reset()
            if not h.start_core(caps, decode_outputs=True, decoded_dir=str(decoded)):
                return
            with linux_cell():
                out, got = run_h3(h, "labelled")
            check("15x the Linux cells' row labelled hybrid: every stage still runs in the core, and the receipt says native with nothing kept on this side",
                  isinstance(out, dict) and out.get("execution_mode") == "native" and out.get("hybrid_components") == [], got[:300])
            h.reset()
            if not h.start_core(caps):
                return
            out, got = run_h3(h, "latents")
            check("15y a core that answers with latents alone (not the one that advertised decode.h3): the job fails by name instead of returning a latent as a video",
                  out is None and got.startswith("RuntimeError: h3_fl2va: the job asked the core to decode the clip but the core returned output_video_frames={}"), got[:300])
    finally:
        for name in ("all", "again", "other", "core_tape", "first", "refs", "camera_pan_left", "camera_dolly", "seam_15t", "seam_15u", "seam_15v", "named",
                     "labelled", "latents"):
            shutil.rmtree(staging.stage_dir(eb.config.WORKSPACE_ROOT, f"case15_{name}"), ignore_errors=True)
        shutil.rmtree(fixture, ignore_errors=True)
        shutil.rmtree(decoded, ignore_errors=True)
    bridge_src = (BACKEND / "app" / "engine" / "engine_bridge.py").read_text(encoding="utf-8")
    hybrid_src = (BACKEND / "app" / "engine" / "h3_hybrid.py").read_text(encoding="utf-8")
    check("15z the worker's encoders, the H3 conditioning latents and the two VAEs are gone from the tree, and the pre-stage stages inputs only",
          not h.wires.still_here() and "h3_hybrid.h3_poststage(" not in bridge_src and "hybrid_component_routes(result, components, kept=" not in bridge_src
          and "_text_cache_" not in hybrid_src and "encode_prompt_standalone" not in hybrid_src and "encode_conditioning_latents" not in hybrid_src
          and "def h3_prestage(" in hybrid_src and "def h3_poststage_core(" in hybrid_src,
          json.dumps({"still_here": h.wires.still_here()}))


def main() -> int:
    started = time.time()
    store = ROOT / "Temp" / "job_records_native_only"
    store.mkdir(parents=True, exist_ok=True)
    gateway = load_gateway()
    torch_free_at_load = "torch" not in sys.modules
    print("== the generation fallback edge: a real gateway request, a mock core, Python model tripwires ==")
    with Tripwires() as wires:
        h = Harness(gateway, store)
        h.wires = wires
        try:
            h.reset()
            case_no_worker(h)               # admission only: the gateway's own request path, before any dispatch runs
            check("11 the gateway's own import and request path load no torch (the stand-in's dispatch below is worker-side code)",
                  torch_free_at_load and "torch" not in sys.modules)
            case_valid(h)
            case_absent(h)
            case_disappearing(h)
            case_route_decisions(h)
            case_unsupported(h)
            case_occupied_and_cancel(h)
            case_prompt_plus(h)
            case_families(h)
            case_krea_pose(h)
            case_kept_components(h)
            case_ltx_hybrid_row(h)
            case_h3_inputs_only(h)
        finally:
            h.close()
    print(f"[NOTE] torch in this process after the dispatch cases: {'torch' in sys.modules} (the stand-in runs the worker-side seam in-process)")
    check("10 no Python model, loader or child ran anywhere in this probe", not wires.hits, json.dumps(wires.hits))
    worker_src = (BACKEND / "app" / "engine" / "worker.py").read_text(encoding="utf-8")
    bridge_src = (BACKEND / "app" / "engine" / "engine_bridge.py").read_text(encoding="utf-8")
    from app.engine import worker
    check("10b the worker's job loop no longer calls the Python generator or the synthetic stand-in, and neither is on the worker any more",
          "result = self._real_generate_job(job, flag, family)" not in worker_src
          and "result = self._synthetic_pipeline(job, flag)" not in worker_src
          and "the dispatch returned no result" in worker_src
          and not any(hasattr(worker.EngineWorker, name) for name in ("_real_generate_job", "_synthetic_pipeline", "_alloc_scratch")))
    check("10c the dispatch seam has no legacy hand-off left (no loader-table test, the ordinary error with the route's reason)",
          "and family not in _LOADERS:" not in bridge_src and "raise NativeCoreUnavailable(" in bridge_src
          and "runnable = key in _LOADERS" not in bridge_src)
    failed = [r for r in results if not r["pass"]]
    if NO_RECEIPT:
        print(f"\n{len(results) - len(failed)}/{len(results)} checks PASS, {len(skips)} skipped -> no receipt (--no-receipt)")
        return 1 if failed else 0
    receipts = ROOT / "outputs" / "receipts"
    receipts.mkdir(parents=True, exist_ok=True)
    receipt = receipts / f"{time.strftime('%Y%m%d-%H%M%S')}_native_only_generate.json"
    receipt.write_text(json.dumps({"task": "native-only generate: the fallback edge is gone (handoff 2026-12-20, commit 1A)",
                                   "verdict": "PASS" if not failed else "FAIL", "checks": len(results), "failed": len(failed),
                                   "skipped": skips, "tripwires": wires.hits, "duration_s": round(time.time() - started, 2),
                                   "results": results}, indent=2), encoding="utf-8")
    print(f"\n{len(results) - len(failed)}/{len(results)} checks PASS, {len(skips)} skipped -> receipt {receipt.name}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

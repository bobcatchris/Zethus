"""Studio wire audit (Argon msg-276 item 5d): the five most visible things the Studio reads off the gateway, pinned against the REAL gateway.

The Studio (`frontend/src`) reads the gateway in a handful of places: the socket (`store/useZethusStore.ts` `ingestEvent`), the job record
(`lib/reattach.ts`), the health (`store/useEngineStore.ts`, `lib/engineKind.ts`), the refusals (`lib/gateway.ts` `postJob`, `refusalSentence`) and the
unload answer (`lib/unloadOutcome.ts`). Most of those fields had a probe on the worker side of the wire (the worker emits it) and a probe on the
Studio side (a fixture the Studio parses), and nothing that ties the two halves: a fixture is whatever its author typed, and a gateway edit that
drops or renames a field breaks the Studio while both halves stay green. This probe is the join. It runs `backend/app/main.py` as a server (the
harness of `probe_failure_modes.py`: real uvicorn, real WebSocket, real HTTP, a stand-in worker thread that emits what `worker.py` emits), and asserts
the field names and types the Studio's readers name. Nothing in the Studio is touched. CPU only, no card, no lease.

  W1  the HUD's feed: `step_progress` (step, total_steps, step_time_s, eta_seconds) and `vram` (vram_dedicated_mb, vram_shared_mb) reach a socket
      unchanged, and the health pill's `vram_dedicated_used_mb` / `vram_dedicated_os_source` / `vram_shared_mb` follow the OS reading
  W2  the finished picture: `job_completed.result` (image_url, video_url, codec, width, height) on the socket, the same on `GET /jobs/<id>` (the
      re-attach path) live, and again from the durable record after the hub's memory is dropped
  W3  the health the Studio reads: status, active_job_id (the job while it runs, null after), worker_pid, gpu, hardware, limits, native_core,
      native_routes, engine_kind
  W4  the refusals: 409 `detail` a string naming the running job; a schema refusal's `detail` a list of `{msg}`; an unknown model a string
  W5  the Free-memory answer: `status`, `family`, `unload_s`, `vram_before_mb`, `vram_after_mb`; and `no_worker` with `unloaded: false`
  F   [FINDING] fields the Studio reads that nothing writes: `cu_occupancy_pct` and `gpu_temp_c` (HardwareHUD's two readouts) and `denoise_elapsed_s`
  S   the core steps (`core_process`: precheck, stop, respawn, reset, memory read) are stubbed for every case, so the unload endpoint never
      reaches a live native core from this probe (Z-649 W5 rider, Argon msg-463); the stub reads the core as not running
  M   mutants: the gateway's source edited, one child each; each must turn its named case red

Run with `backend\\.venv\\Scripts\\python.exe tools/ops/probe_studio_wire.py [--strict] [--mutant NAME] [--no-mutants]`.
"""
from __future__ import annotations

import argparse
import asyncio
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import probe_failure_modes as pf  # noqa: E402  (the harness; its module-level state is not used)
from app.engine.ipc import core_process as CP  # noqa: E402  (the core steps the unload endpoint calls; StubCore replaces them)

ROOT = pf.ROOT
PINS: list[tuple[str, bool]] = []
FINDINGS: list[tuple[str, bool]] = []


def pin(case: str, name: str, ok: bool, detail: str = "") -> bool:
    label = f"{case}. {name}"
    PINS.append((label, bool(ok)))
    print(f"[{'PIN ' if ok else 'FAIL'}] {label}" + (f" - {detail}" if detail else ""), flush=True)
    return ok


def finding(case: str, name: str, given: bool, detail: str = "") -> bool:
    label = f"{case}. {name}"
    FINDINGS.append((label, bool(given)))
    print(f"[{'OK  ' if given else 'FIND'}] {label}" + (f" - {detail}" if detail else ""), flush=True)
    return given


def num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


# ---------------------------------------------------------------------------------------- mutants
# Z-649 (b): the three admissions raise through _admission_detail() (a string: the running job, or the release in progress)
_BUSY_409 = '        raise HTTPException(status_code=409, detail=_admission_detail())\n'
_BUSY_409_OBJ = '        raise HTTPException(status_code=409, detail={"busy": state.active_job_id})\n'
MUTANTS: dict[str, tuple[str, list[tuple[str, str]], list[str], str]] = {
    "step_progress not forwarded": (
        "backend/app/ws/telemetry.py",
        [('    "step_progress", "vram", "vram_violation", "bench_progress",', '    "vram", "vram_violation", "bench_progress",')],
        ["W1"], "the HUD's step counter never reaches the socket"),
    "job record drops image_url": (
        "backend/app/ws/telemetry.py",
        [('for field in ("video_url", "image_url", "output_file",', 'for field in ("video_url", "output_file",')],
        ["W2"], "a re-attached still has no picture address on its record"),
    "health forgets the running job": (
        "backend/app/main.py",
        [('        "active_job_id": state.active_job_id,\n', '        "active_job_id": None,\n')],
        ["W3"], "the health never names the running job, so a reloaded page cannot re-attach"),
    "health renames the cap": (
        "backend/app/main.py",
        [('"limits": {"vram_dedicated_cap_mb":', '"limits": {"vram_cap_mb":')],
        ["W3"], "the VRAM bar loses its total"),
    "409 detail is an object": (
        "backend/app/main.py",
        # Z-375 deleted `_refuse_if_hardware_locked`, which this edit used as its anchor; the three 409 raises (generate,
        # prompt/enhance, upscale) are identical, so each is anchored on the job-id line that follows it (its own prefix).
        [(_BUSY_409 + '    job_id = config.JOB_ID_PREFIX + f"{int(time.time() * 1000) % 100000:05d}"',
          _BUSY_409_OBJ + '    job_id = config.JOB_ID_PREFIX + f"{int(time.time() * 1000) % 100000:05d}"'),
         (_BUSY_409 + '    job_id = config.JOB_ID_PREFIX + f"enh_',
          _BUSY_409_OBJ + '    job_id = config.JOB_ID_PREFIX + f"enh_'),
         (_BUSY_409 + '    job_id = config.JOB_ID_PREFIX + f"up_',
          _BUSY_409_OBJ + '    job_id = config.JOB_ID_PREFIX + f"up_')],
        ["W4"], "the 'Not started' shot gets no sentence (the Studio shows only a string or a list of msg)"),
    "unload answer drops its timing": (
        "backend/app/main.py",
        # Z-649 (b): the answer is release_engine's dict, built in core_process; the gateway returns it as is
        [("        return await core_process.release_engine(worker_unload, worker_alive=alive)\n",
          '        r = await core_process.release_engine(worker_unload, worker_alive=alive)\n'
          '        r["unload_s"] = None\n'
          '        return r\n')],
        ["W5"], "Free memory says it freed memory and never says how long it took"),
}
pf.MUTANTS.update({k: v for k, v in MUTANTS.items()})        # `load_gateway` reads its edits from there


# ---------------------------------------------------------------------------------------- the cases
class StubCore:
    """The unload endpoint reaches the native core through core_process's steps, looked up at call time, so this probe
    replaces them for every case (Z-649 W5 rider, Argon msg-463). The core reads as not running: the precheck is the only
    step the probe lets through. A stop, a respawn, a reset or a memory read would touch a live core from the probe, so each
    one records itself and raises; the case goes red and the core is left alone."""

    STEPS = ("precheck_release", "shutdown_core", "respawn_core", "_reset_caps", "core_dedicated_mb")

    def __init__(self) -> None:
        self.calls: list[str] = []
        self._saved: dict = {}

    def _fake(self, name: str):
        def fake(*_args, **_kwargs):
            self.calls.append(name)
            if name == "precheck_release":
                return {"state": "not_running", "reason": "the probe's stub: no native core is reached"}
            raise AssertionError(f"{name} reached from the probe: a live core would be touched")
        return fake

    def __enter__(self) -> "StubCore":
        for name in self.STEPS:
            self._saved[name] = getattr(CP, name)
            setattr(CP, name, self._fake(name))
        return self

    def __exit__(self, *exc) -> bool:
        for name, fn in self._saved.items():
            setattr(CP, name, fn)
        return False


def hold_job(h: pf.Harness, release: threading.Event, started_evt: threading.Event, extra=None):
    """A stand-in worker script that starts a job and holds it until released, then completes it."""
    def script(hh: pf.Harness, cmd: dict) -> None:
        jid = cmd["job_id"]
        hh.emit({"event": "job_started", "job_id": jid, "family": pf.FAMILY})
        hh.emit({"event": "step_progress", "job_id": jid, "step": 1, "total_steps": 8, "stage": "denoise"})
        started_evt.set()
        release.wait(10)
        hh.emit({"event": "job_completed", "job_id": jid, "result": extra or {"family": pf.FAMILY, "frames": 17, "fps": 24, "codec": "h264"}})
    h.script = script


def case_w1(h: pf.Harness) -> None:
    """W1 the HUD's feed: step_progress and vram reach the socket as sent, and the health pill follows them."""
    h.reset()
    jid_box: dict = {}

    def script(hh: pf.Harness, cmd: dict) -> None:
        jid = cmd["job_id"]
        jid_box["id"] = jid
        hh.emit({"event": "job_started", "job_id": jid, "family": pf.FAMILY})
        hh.emit({"event": "step_progress", "job_id": jid, "step": 3, "total_steps": 8, "step_time_s": 1.25, "eta_seconds": 6.0, "phase": "denoise"})
        hh.emit({"event": "vram", "job_id": jid, "vram_dedicated_mb": 9000.5, "vram_shared_mb": 0.0,
                 "vram_dedicated_os_mb": 9800.0, "vram_dedicated_os_sampled": True})
        time.sleep(0.4)
        hh.emit({"event": "job_completed", "job_id": jid, "result": {"family": pf.FAMILY}})

    h.script = script
    sock = h.ws()
    h.drain(sock, 0.3)
    status, _ = h.generate()
    frames = h.drain(sock, 1.2)
    sock.close()
    step = next((f for f in pf.events_of(frames, "step_progress")), {})
    vram = next((f for f in pf.events_of(frames, "vram")), {})
    pin("W1", "the socket carries the step counter as sent: step 3 of 8, step_time_s 1.25, eta_seconds 6.0, the job id (the HUD's bar, rate and ETA)",
        status == 200 and step.get("step") == 3 and step.get("total_steps") == 8 and step.get("step_time_s") == 1.25
        and step.get("eta_seconds") == 6.0 and step.get("job_id") == jid_box.get("id"), str({k: step.get(k) for k in ("step", "total_steps", "step_time_s", "eta_seconds")}))
    pin("W1", "the socket carries the vram sample as sent (dedicated 9000.5, shared 0.0, OS 9800.0), numbers not strings",
        vram.get("vram_dedicated_mb") == 9000.5 and vram.get("vram_shared_mb") == 0.0 and num(vram.get("vram_dedicated_os_mb")), str(vram)[:160])
    health = h.http("GET", "/api/v1/system/health")[1]
    pin("W1", "the health pill follows the OS reading: vram_dedicated_used_mb 9800.0 (the larger), source 'live', runtime 9000.5, shared 0.0",
        health.get("vram_dedicated_used_mb") == 9800.0 and health.get("vram_dedicated_os_source") == "live"
        and health.get("vram_dedicated_runtime_mb") == 9000.5 and health.get("vram_shared_mb") == 0.0,
        str({k: health.get(k) for k in ("vram_dedicated_used_mb", "vram_dedicated_os_source", "vram_dedicated_runtime_mb", "vram_shared_mb")}))


def case_w2(h: pf.Harness) -> None:
    """W2 the finished picture: its address and size on the socket, on the job record, and on the durable record after a restart."""
    h.reset()
    result = {"family": pf.FAMILY, "frames": 1, "fps": 1, "width": 1024, "height": 768, "codec": "png", "output_file": "pic.png",
              "video_url": "/outputs/pic.png", "image_url": "/outputs/pic.png", "file_size_bytes": 123456, "duration_s": 0.0}
    release, up = threading.Event(), threading.Event()
    hold_job(h, release, up, result)
    sock = h.ws()
    h.drain(sock, 0.3)
    status, body = h.generate()
    jid = body.get("job_id")
    up.wait(5)
    release.set()
    frames = h.drain(sock, 1.0)
    sock.close()
    done = next((f for f in pf.events_of(frames, "job_completed") if f.get("job_id") == jid), {})
    res = done.get("result") or {}
    pin("W2", "the socket's job_completed carries result.image_url, video_url, codec 'png', width 1024 and height 768 (the stage's picture and its size)",
        res.get("image_url") == "/outputs/pic.png" and res.get("video_url") == "/outputs/pic.png" and res.get("codec") == "png"
        and res.get("width") == 1024 and res.get("height") == 768, str(res)[:160])
    code, rec = h.http("GET", f"/api/v1/jobs/{jid}")

    def reads(r: dict) -> bool:
        inner = r.get("result") or {}
        return (r.get("status") == "completed" and r.get("event") == "job_completed" and r.get("image_url") == "/outputs/pic.png"
                and r.get("video_url") == "/outputs/pic.png" and r.get("codec") == "png" and inner.get("width") == 1024 and inner.get("height") == 768)
    pin("W2", "GET /jobs/<id> (the re-attach read): status 'completed', event, image_url, video_url, codec at the top; width and height in result",
        code == 200 and reads(rec), f"{code} {str({k: rec.get(k) for k in ('status', 'event', 'image_url', 'codec')})}")
    h.state.hub.job_status.clear()                       # the stand-in for a gateway restart (the durable record stays)
    code2, rec2 = h.http("GET", f"/api/v1/jobs/{jid}")
    pin("W2", "after the hub's memory is dropped the durable record answers the same picture (source 'durable record')",
        code2 == 200 and reads(rec2) and rec2.get("source") == "durable record", f"{code2} {rec2.get('source')}")


def case_w3(h: pf.Harness) -> None:
    """W3 the health: what the Studio's engine pill, VRAM bar and re-attach read, idle and with a job running."""
    h.reset()
    idle = h.http("GET", "/api/v1/system/health")[1]
    release, up = threading.Event(), threading.Event()
    hold_job(h, release, up)
    status, body = h.generate()
    jid = body.get("job_id")
    up.wait(5)
    running = h.http("GET", "/api/v1/system/health")[1]
    release.set()
    time.sleep(0.5)
    after = h.http("GET", "/api/v1/system/health")[1]
    pin("W3", "active_job_id is null idle, the job's id while it runs, and null again after it ends (the page-load re-attach and the stage's lock)",
        status == 200 and idle.get("active_job_id") is None and running.get("active_job_id") == jid and after.get("active_job_id") is None,
        f"idle={idle.get('active_job_id')} running={running.get('active_job_id')} after={after.get('active_job_id')}")
    hw, lim = running.get("hardware") or {}, running.get("limits") or {}
    pin("W3", "status 'ok', worker_pid the live pid, gpu the worker's card name, engine_kind a string",
        running.get("status") == "ok" and running.get("worker_pid") == h.state.proc.pid and running.get("gpu") == pf.FLAT_BLOCK["gpu"]
        and isinstance(running.get("engine_kind"), str), str({k: running.get(k) for k in ("status", "worker_pid", "gpu", "engine_kind")}))
    pin("W3", "hardware has device (str), total_vram_mb and vram_cap_mb (numbers), attention_modes (list); limits has vram_dedicated_cap_mb and memory_profile (numbers)",
        isinstance(hw.get("device"), str) and num(hw.get("total_vram_mb")) and num(hw.get("vram_cap_mb")) and isinstance(hw.get("attention_modes"), list)
        and num(lim.get("vram_dedicated_cap_mb")) and num(lim.get("memory_profile")), f"hardware={hw} limits_cap={lim.get('vram_dedicated_cap_mb')} profile={lim.get('memory_profile')}")
    core, routes = running.get("native_core"), running.get("native_routes")
    pin("W3", "native_core is null or an object with `connected`; native_routes is an object with `core_connected` (the engine badge reads both and says when they disagree)",
        (core is None or (isinstance(core, dict) and "connected" in core)) and isinstance(routes, dict) and "core_connected" in routes,
        f"native_core={str(core)[:70]} native_routes={str(routes)[:90]}")


def case_w4(h: pf.Harness) -> None:
    """W4 the refusals: the words a refused Generate leaves on the shot are read from `detail`, a string or a list of {msg}."""
    h.reset()
    release, up = threading.Event(), threading.Event()
    hold_job(h, release, up)
    status, body = h.generate()
    jid = body.get("job_id")
    up.wait(5)
    s409, b409 = h.generate()
    release.set()
    time.sleep(0.5)
    d409 = b409.get("detail")
    pin("W4", "a second Generate while one runs answers 409 with a string detail naming the running job (the shot reads 'Not started' and shows the sentence)",
        status == 200 and s409 == 409 and isinstance(d409, str) and str(jid) in d409, f"{s409} {str(d409)[:90]}")
    s422, b422 = h.http("POST", "/api/v1/generate", {"prompt": "p"})
    d422 = b422.get("detail")
    pin("W4", "a request its schema refuses (no model_id) answers 422 with a LIST of {loc, msg, type} (refusalSentence joins the msg words; Z-324)",
        s422 == 422 and isinstance(d422, list) and d422 and all(isinstance(e, dict) and isinstance(e.get("msg"), str) for e in d422), f"{s422} {str(d422)[:100]}")
    sU, bU = h.http("POST", "/api/v1/generate", {"model_id": "no-such-model", "prompt": "p", "resolution": "640x384"})
    dU = bU.get("detail")
    pin("W4", "an unknown model is refused before any job exists, with a string detail and a 4xx status (Z-415)",
        400 <= sU < 500 and isinstance(dU, str) and dU != "" and h.state.active_job_id is None, f"{sU} {str(dU)[:90]}")


def case_w5(h: pf.Harness) -> None:
    """W5 the Free-memory answer: what lib/unloadOutcome.ts turns into its sentence."""
    h.reset()

    def answer() -> None:
        end = time.time() + 6
        while time.time() < end:
            if any(c.get("cmd") == "unload" for c in h.cmds):
                h.emit({"event": "manual_unload", "family": pf.FAMILY, "unload_s": 1.5, "vram_before_mb": 9000.0, "vram_after_mb": 120.0, "vram_after_os_mb": 400.0})
                return
            time.sleep(0.02)
    t = threading.Thread(target=answer, daemon=True)
    t.start()
    status, body = h.http("POST", "/api/v1/system/unload")
    t.join(8)
    pin("W5", "a worker's ack becomes status 'unloaded' with family, unload_s 1.5, vram_before_mb 9000.0 and vram_after_mb 120.0 (numbers)",
        status == 200 and body.get("status") == "unloaded" and body.get("family") == pf.FAMILY and body.get("unload_s") == 1.5
        and body.get("vram_before_mb") == 9000.0 and body.get("vram_after_mb") == 120.0, str(body)[:170])
    h.state.proc.alive = False
    status2, body2 = h.http("POST", "/api/v1/system/unload")
    pin("W5", "with no worker the answer is status 'no_worker', unloaded false and a message (the Studio says 'not running', never 'freed')",
        status2 == 200 and body2.get("status") == "no_worker" and body2.get("unloaded") is False and isinstance(body2.get("message"), str), str(body2)[:120])


def finding_f() -> None:
    """F: the HUD readouts that nothing writes."""
    roots = [ROOT / "backend" / "app", ROOT / "native" / "core" / "src", ROOT / "backend" / "engine" / "worker"]
    files = [p for r in roots if r.exists() for p in r.rglob("*") if p.is_file() and p.suffix in (".py", ".cpp", ".hpp", ".h", ".proto")]
    texts = {p: p.read_text(encoding="utf-8", errors="replace") for p in files}
    for key, where in (("cu_occupancy_pct", "HardwareHUD 'CU Occupancy'"), ("gpu_temp_c", "HardwareHUD 'GPU Temp'"), ("denoise_elapsed_s", "the telemetry packet type")):
        writers = [p.relative_to(ROOT).as_posix() for p, t in texts.items() if re.search(r"[\"']" + key + r"[\"']", t)]
        finding("F", f"`{key}` ({where}) is written by the gateway, the worker or the core", bool(writers),
                "no writer in backend/app, backend/engine or native/core: a real job reads 0 (the HUD prints it as a measurement)" if not writers else str(writers[:2]))


CASES = {"W1": case_w1, "W2": case_w2, "W3": case_w3, "W4": case_w4, "W5": case_w5}


def run_cases(mutant: str | None) -> None:
    gateway = pf.load_gateway(mutant)
    store = ROOT / "Temp" / "proof" / f"studio_wire_{int(time.time())}_{mutant is not None}"
    store.mkdir(parents=True, exist_ok=True)
    h = pf.Harness(gateway, store)
    stub = StubCore()
    try:
        with stub:
            for key, fn in CASES.items():
                print(f"\n== {fn.__doc__.splitlines()[0]}", flush=True)
                try:
                    fn(h)
                except Exception as exc:                # noqa: BLE001 - a crashed case is a red case, named
                    pin(key, "the case ran to its end", False, f"{type(exc).__name__}: {exc}"[:200])
        pin("W5", "the unload path reached only the stubbed precheck: no core stop, respawn, reset or memory read from the probe",
            bool(stub.calls) and set(stub.calls) == {"precheck_release"}, str(stub.calls)[:160])
    finally:
        h.close()
        shutil.rmtree(store, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict", action="store_true", help="fail on every finding")
    ap.add_argument("--mutant", default=None)
    ap.add_argument("--no-mutants", action="store_true")
    args = ap.parse_args()
    run_cases(args.mutant)
    if not args.mutant:
        print("\n== F fields the Studio reads that nothing writes", flush=True)
        finding_f()
    red = [n for n, ok in PINS if not ok]
    open_findings = [n for n, given in FINDINGS if not given]
    print(f"\npins: {len(PINS) - len(red)} of {len(PINS)} hold; findings: {len(open_findings)} of {len(FINDINGS)} not given")
    if args.mutant:
        print("RED CASES: " + ",".join(sorted({n.split('.')[0] for n in red})))
        return 1 if red else 0
    if not args.no_mutants:
        print("\n-- mutants (the gateway's source edited, one child each; each must turn its named case red)")
        for name, (_, _, cases, why) in MUTANTS.items():
            proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--mutant", name], capture_output=True, text=True, timeout=240)
            line = next((ln for ln in proc.stdout.splitlines() if ln.startswith("RED CASES:")), "RED CASES: ")
            reds = set(filter(None, line.split(":", 1)[1].strip().split(",")))
            pin("M", f"MUTANT [{name}: {why}] turns {','.join(cases)} red", proc.returncode == 1 and set(cases) <= reds, f"red {sorted(reds)}")
        red = [n for n, ok in PINS if not ok]
    print(("ALL PINS HOLD" if not red else f"{len(red)} PIN(S) RED") + (f"; strict: {len(open_findings)} finding(s) open" if args.strict else ""))
    if red:
        return 1
    return 1 if (args.strict and open_findings) else 0


if __name__ == "__main__":
    sys.exit(main())

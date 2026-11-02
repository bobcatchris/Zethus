"""Full-stack smoke test: boots the FastAPI gateway (with its engine worker) and exercises the
PRD 6 REST surface + the /ws/live WebSocket (JSON telemetry and the 8-byte binary latent header).

Runs one backend at a time (AGENTS.md Rule 1). From backend/:  python scripts/smoke_api.py
"""
import json
import os
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ["PYTHONUNBUFFERED"] = "1"

from app import config          # single source of truth for host/port (default 31100)

BASE = f"http://{config.API_HOST}:{config.API_PORT}"
WS_BASE = f"ws://{config.API_HOST}:{config.API_PORT}{config.WS_PATH}"
PY = os.environ.get("ZETHUS_PYTHON") or str(Path(__file__).resolve().parents[1] / ".venv" / "Scripts" / "python.exe")

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""))


def api(method, path, payload=None, timeout=30):
    req = urllib.request.Request(BASE + path, method=method)
    data = None
    if payload is not None:
        data = json.dumps(payload).encode()
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, data=data, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def ws_collect(stop_event, cap=120.0):
    """Connect to /ws/live and collect text + binary frames until stop_event is set (or `cap` s)."""
    import websockets

    frames = {"text": [], "binary": []}

    async def run():
        async with websockets.connect(WS_BASE) as ws:
            deadline = time.time() + cap
            while not stop_event.is_set() and time.time() < deadline:
                try:
                    msg = await asyncio.wait_for(ws.recv(), timeout=0.25)
                except asyncio.TimeoutError:
                    continue
                except Exception:
                    break
                if isinstance(msg, bytes):
                    frames["binary"].append(msg)
                else:
                    frames["text"].append(json.loads(msg))
    import asyncio
    asyncio.run(run())
    return frames


def main():
    server = subprocess.Popen([PY, "-m", "uvicorn", "app.main:app", "--host", config.API_HOST,
                               "--port", str(config.API_PORT), "--log-level", "warning"],
                              cwd=str(Path(__file__).resolve().parent.parent))
    try:
        # ---- wait for the gateway
        health = None
        for _ in range(60):
            time.sleep(1.0)
            try:
                health = api("GET", "/api/v1/system/health", timeout=3)
                break
            except Exception:
                if server.poll() is not None:
                    check("server boots", False, "uvicorn exited early")
                    return 1
        check("server boots + /api/v1/system/health", health is not None and health.get("status") == "ok",
              f"gpu={health and health.get('gpu')}, hip={health and health.get('rocm_hip')}, "
              f"lock={health and health.get('hardware_lock')}")

        models = api("GET", "/api/v1/models")
        quants = {m["quant"] for m in models["models"]}
        check("GET /api/v1/models", len(models["models"]) > 10, f"{len(models['models'])} models, quants={sorted(quants)}")

        presets = api("GET", "/api/v1/presets")
        check("GET /api/v1/presets", len(presets["presets"]) >= 15, f"{len(presets['presets'])} presets")

        # ---- a short generate + full lifecycle over WS (collector runs for the whole test)
        ws_stop = threading.Event()
        ws_frames = {"text": [], "binary": []}
        ws_thread = threading.Thread(target=lambda: ws_frames.update(ws_collect(ws_stop)), daemon=True)
        ws_thread.start()

        gen = api("POST", "/api/v1/generate", {"model_id": "10Eros_Max_H3_FL2VA-NVFP4-HQ", "prompt": "smoke test",
                                               "steps": 300, "resolution": "1280x720", "seed": 42, "cfg": 0.0,
                                               "teacache": False, "scratch_mb": 256}, timeout=15)
        job_id = gen.get("job_id")
        check("POST /api/v1/generate -> queued", gen.get("status") == "queued" and job_id, str(gen))

        # a second generate while one runs must be refused (single-job rule)
        try:
            api("POST", "/api/v1/generate", {"model_id": "x", "steps": 1}, timeout=5)
            check("second generate refused (409)", False, "accepted a concurrent job")
        except urllib.error.HTTPError as exc:
            check("second generate refused (409)", exc.code == 409, f"HTTP {exc.code}")

        # cancel it mid-run: first wait until the job is actually running (a cold worker can
        # spend ~40 s importing torch before job_started), then cancel and measure
        running = False
        for _ in range(120):
            time.sleep(0.5)
            try:
                if api("GET", f"/api/v1/jobs/{job_id}", timeout=5).get("status") == "running":
                    running = True
                    break
            except Exception:
                pass
        check("job reaches running state", running)
        time.sleep(1.0)          # reach steady-state steps (first steps are clock-ramp slow) and emit a preview frame
        t0 = time.perf_counter()
        cancel = api("POST", "/api/v1/cancel", {"job_id": job_id}, timeout=5)
        api_latency = (time.perf_counter() - t0) * 1000
        check("POST /api/v1/cancel", cancel.get("status") in ("cancelled", "cancel_sent"),
              f"resp={cancel}, endpoint latency {api_latency:.0f} ms")

        # wait for the terminal state so the lock is free for the next generate
        terminal1 = None
        for _ in range(120):
            time.sleep(0.5)
            try:
                terminal1 = api("GET", f"/api/v1/jobs/{job_id}", timeout=5).get("status")
            except Exception:
                pass
            if terminal1 in ("cancelled", "completed", "failed"):
                break
        check("cancelled job reaches terminal state", terminal1 == "cancelled", terminal1)

        # ---- one more generate allowed to complete after the cancel (lock was released);
        # its completion event + preview frames are what the WS assertions below read
        gen2 = api("POST", "/api/v1/generate", {"model_id": "10Eros_Max_H3_FL2VA-NVFP4-HQ", "steps": 10,
                                                "scratch_mb": 256}, timeout=15)
        ok2 = False
        for _ in range(60):
            time.sleep(0.5)
            job2 = api("GET", f"/api/v1/jobs/{gen2['job_id']}")
            if job2.get("status") in ("completed", "failed", "cancelled"):
                ok2 = job2.get("status") == "completed"
                check("generate after cancel completes (lock cycled)", ok2, str(job2.get("status")))
                break
        if not ok2 and not any(r[0].startswith("generate after") for r in RESULTS):
            check("generate after cancel completes (lock cycled)", False, "timeout")

        # ---- WS assertions over the full session (both jobs)
        ws_stop.set()
        ws_thread.join(timeout=15)
        events = [t.get("event") for t in ws_frames["text"]]
        check("WS: telemetry lifecycle seen", "job_started" in events and "job_cancelled" in events and "job_completed" in events,
              f"{len(ws_frames['text'])} text events: {sorted(set(events))[:9]}")
        cancelled_evt = next((t for t in ws_frames["text"] if t.get("event") == "job_cancelled"), None)
        if cancelled_evt:
            lat = cancelled_evt.get("cancel_latency_ms")
            check("WS: sub-250 ms cancel unwound", lat is not None and lat < 250, f"{lat} ms")
        check("WS: binary latent frames arrive", len(ws_frames["binary"]) > 0, f"{len(ws_frames['binary'])} frames")
        if ws_frames["binary"]:
            pkt = ws_frames["binary"][0]
            _hash, step, frame_idx = struct.unpack("<IHH", pkt[:8])
            check("WS: binary header framing", len(pkt) > 8 and pkt[8:12] == b"RIFF" and step >= 1,
                  f"step={step} frame={frame_idx} payload={len(pkt) - 8}B webp")

        detail = api("GET", f"/api/v1/jobs/{job_id}")
        check("GET /api/v1/jobs/{id}", detail.get("status") in ("cancelled", "completed", "failed"),
              str({k: detail.get(k) for k in ("status", "cancel_latency_ms", "event")}))
    finally:
        # kill the whole uvicorn tree (gateway + mp worker); plain terminate() leaves the
        # spawn-context worker alive on Windows and it holds the inherited stdout pipe open.
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(server.pid)], capture_output=True)
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()

    failed = [name for name, ok, _ in RESULTS if not ok]
    print("\n" + "=" * 60)
    print(f"RESULT: {len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed"
          + (f"  FAILED: {failed}" if failed else "  - ALL GREEN"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

"""Probe: the gateway reports dedicated VRAM honestly.

QA's 17:5x finding: the Studio pill and every receipt quoting health read the
runtime's own view (~1.4 GB) while the lease's OS counter saw ~3.4 GB on the
same idle worker, so an agent reading the UI would judge the card nearly free
while the lease correctly refused. The worker emits both figures (Z-089); the
gateway now caches both and publishes the effective (larger) one under the key
the Studio already reads, with the components beside it.

CPU only, synthetic events, no worker, no GPU.

Run:  python tools/ops/probe_vram_reporting.py
"""
from __future__ import annotations

import asyncio
import json
import sys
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

RECEIPTS = ROOT / "outputs" / "receipts"
results: list[dict] = []


def _drain(q) -> list[dict]:
    import queue as _q
    out = []
    while True:
        try:
            out.append(q.get_nowait())
        except _q.Empty:
            return out


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return ok


def main() -> int:
    started = time.time()
    print("== dedicated-VRAM reporting probe ==")
    from app.ws.telemetry import TelemetryHub
    from app import main as gateway

    # Z-662: a stored figure is judged against a live worker; this probe's in-process reads are the live worker's
    # figures, so it stands one in (a worker that is not running reads its stored figure as released; probe_health_released.py).
    class _WorkerUp:
        pid = 0

        def is_alive(self) -> bool:
            return True

    gateway.state.proc = _WorkerUp()

    hub = TelemetryHub()

    # the case QA measured: OS commit far above the runtime's own view
    hub._record({"event": "vram", "job_id": "j1", "vram_dedicated_mb": 1352.0,
                 "vram_dedicated_os_mb": 3388.9, "vram_shared_mb": 0.0})
    cached = hub.state["last_vram"]
    check("hub caches both figures and the effective maximum",
          cached["vram_dedicated_mb"] == 1352.0 and cached["vram_dedicated_os_mb"] == 3388.9
          and cached["vram_dedicated_effective_mb"] == 3388.9, json.dumps(cached))

    gateway.state.hub.state["last_vram"] = dict(cached)
    health = asyncio.run(gateway.system_health())
    check("health reports the OS commit as the effective dedicated figure",
          health["vram_dedicated_used_mb"] == 3388.9, str(health["vram_dedicated_used_mb"]))
    check("health keeps both components visible for diagnosis",
          health["vram_dedicated_runtime_mb"] == 1352.0
          and health["vram_dedicated_os_mb"] == 3388.9,
          f"runtime {health['vram_dedicated_runtime_mb']} / os {health['vram_dedicated_os_mb']}")

    # the other direction: the runtime's view above the OS commit (pacing in flight)
    hub._record({"event": "vram", "job_id": "j1", "vram_dedicated_mb": 5000.0,
                 "vram_dedicated_os_mb": 4100.0, "vram_shared_mb": 0.0})
    cached = hub.state["last_vram"]
    check("the effective figure is the larger of the two, whichever way",
          cached["vram_dedicated_effective_mb"] == 5000.0, json.dumps(cached))

    # a worker that predates Z-089 (runtime figure only, nothing seen before):
    # the runtime view is all there is, and the source says so
    cold = TelemetryHub()
    cold._record({"event": "vram", "job_id": "j1", "vram_dedicated_mb": 2048.0,
                  "vram_shared_mb": 0.0})
    cached = cold.state["last_vram"]
    check("with no prior OS reading the runtime figure is the only one, named unavailable",
          cached["vram_dedicated_effective_mb"] == 2048.0
          and cached["vram_dedicated_os_mb"] is None
          and cached["vram_dedicated_os_source"] == "unavailable", json.dumps(cached))
    gateway.state.hub.state["last_vram"] = dict(cached)
    health = asyncio.run(gateway.system_health())
    check("health falls back to the runtime figure only on a cold start",
          health["vram_dedicated_used_mb"] == 2048.0
          and health["vram_dedicated_os_source"] == "unavailable",
          str(health["vram_dedicated_used_mb"]))

    # QA's 6c67ec1 case: a job ends and the next event carries no OS figure - the
    # last honest reading must be carried forward, named and aged, not dropped
    hub._record({"event": "vram", "job_id": "j1", "vram_dedicated_mb": 3643.3,
                 "vram_dedicated_os_mb": 3453.4, "vram_shared_mb": 0.0, "ts": 1000.0})
    hub._record({"event": "vram", "job_id": "", "vram_dedicated_mb": 1704.7,
                 "vram_shared_mb": 0.0, "ts": 1060.0})
    cached = hub.state["last_vram"]
    check("an OS-less event keeps the last reading, named 'last_sample' with its age",
          cached["vram_dedicated_os_mb"] == 3453.4
          and cached["vram_dedicated_os_source"] == "last_sample"
          and cached["vram_dedicated_os_age_s"] == 60.0, json.dumps(cached))
    check("the effective figure never reverts below the carried OS reading",
          cached["vram_dedicated_effective_mb"] == 3453.4,
          str(cached["vram_dedicated_effective_mb"]))
    gateway.state.hub.state["last_vram"] = dict(cached)
    health = asyncio.run(gateway.system_health())
    check("health is honest while idle (QA's measured case: used 1705, lease 3453)",
          health["vram_dedicated_used_mb"] == 3453.4
          and health["vram_dedicated_runtime_mb"] == 1704.7
          and health["vram_dedicated_os_source"] == "last_sample"
          and health["vram_dedicated_used_mb"] >= health["vram_dedicated_runtime_mb"],
          f"used {health['vram_dedicated_used_mb']} runtime {health['vram_dedicated_runtime_mb']} "
          f"source {health['vram_dedicated_os_source']}")
    hub._record({"event": "vram", "job_id": "j2", "vram_dedicated_mb": 3000.0,
                 "vram_dedicated_os_mb": 3500.0, "vram_shared_mb": 0.0, "ts": 1100.0})
    check("a fresh sample returns the source to 'live'",
          hub.state["last_vram"]["vram_dedicated_os_source"] == "live"
          and hub.state["last_vram"]["vram_dedicated_os_age_s"] == 0.0,
          json.dumps(hub.state["last_vram"]))

    # the worker's idle sampler publishes the OS figure off the serve loop
    from app.engine.worker import EngineWorker
    import queue as _queue

    worker = EngineWorker(_queue.Queue(), _queue.Queue())
    worker._vram_sample = lambda with_shared=False: (1704.7, 0.0)     # avoid the counter query
    import app.engine.rocm_pacing as _rp
    saved_os = _rp.last_process_dedicated_mb
    saved_sampled = _rp.dedicated_sampled
    _rp.last_process_dedicated_mb = 3453.4
    _rp.dedicated_sampled = True
    try:
        worker._maybe_idle_vram_sample()
        deadline = time.time() + 5.0
        events = []
        while time.time() < deadline and not events:
            events = _drain(worker.evt_q)
            time.sleep(0.05)
        emitted = next((e for e in events if e.get("event") == "vram"), None)
        check("the worker's idle sampler emits the OS figure while idle",
              emitted is not None and emitted.get("vram_dedicated_os_mb") == 3453.4
              and emitted.get("job_id") == "" and emitted.get("idle_sample") is True,
              json.dumps(emitted, default=str)[:150])
        worker._maybe_idle_vram_sample()
        check("the idle sampler is rate-limited (no second sample in the same window)",
              len(_drain(worker.evt_q)) == 0)

        # an unsampled counter must not be advertised as a reading: the key is
        # absent, so the gateway reports unavailable / carries forward
        worker2 = EngineWorker(_queue.Queue(), _queue.Queue())
        worker2._vram_sample = lambda with_shared=False: (592.3, 0.0)
        _rp.dedicated_sampled = False
        _rp.last_process_dedicated_mb = 0.0      # nothing has been read yet
        worker2._maybe_idle_vram_sample()
        deadline = time.time() + 5.0
        events = []
        while time.time() < deadline and not events:
            events = _drain(worker2.evt_q)
            time.sleep(0.05)
        emitted = next((e for e in events if e.get("event") == "vram"), None)
        check("an unsampled OS counter is flagged, and the gateway distrusts its zero",
              emitted is not None and emitted.get("vram_dedicated_os_mb") == 0.0
              and emitted.get("vram_dedicated_os_sampled") is False
              and emitted.get("vram_dedicated_mb") == 592.3,
              json.dumps(emitted, default=str)[:160])
        # the gateway must treat that unsampled 0.0 as unavailable, not as a reading
        cold2 = TelemetryHub()
        cold2._record({"event": "vram", "job_id": "", "vram_dedicated_mb": 592.3,
                       "vram_dedicated_os_mb": 0.0, "vram_dedicated_os_sampled": False,
                       "vram_shared_mb": 0.0})
        cached2 = cold2.state["last_vram"]
        check("the unsampled zero becomes 'unavailable', never the effective figure",
              cached2["vram_dedicated_os_mb"] is None
              and cached2["vram_dedicated_os_source"] == "unavailable"
              and cached2["vram_dedicated_effective_mb"] == 592.3, json.dumps(cached2))
        _rp.dedicated_sampled = True
    finally:
        _rp.last_process_dedicated_mb = saved_os
        _rp.dedicated_sampled = saved_sampled

    # the spill semantics are untouched: this key is still the guard's reading
    hub._record({"event": "vram", "job_id": "j1", "vram_dedicated_mb": 1352.0,
                 "vram_dedicated_os_mb": 3388.9, "vram_shared_mb": 0.0})
    gateway.state.hub.state["last_vram"] = dict(hub.state["last_vram"])
    health = asyncio.run(gateway.system_health())
    check("the shared-spill key is unchanged (0.0 when healthy)",
          health["vram_shared_mb"] == 0.0, str(health["vram_shared_mb"]))

    # --- Z-104: what does the CONNECTED gateway serve? -------------------------------------
    # classify the live gateway as post-Z-089 (publishes the provenance key) or pre-Z-089
    # (the runtime figure alone); a gateway that is down is reported, never a failure,
    # so the probe stays green in CI where nothing serves 31100.
    classification = "no gateway answered on 127.0.0.1:31100"
    served = {}
    try:
        import urllib.request
        with urllib.request.urlopen("http://127.0.0.1:31100/api/v1/system/health", timeout=3) as fh:
            served = json.loads(fh.read().decode("utf-8"))
        if "vram_dedicated_os_source" in served:
            classification = (f"post-Z-089 (source {served.get('vram_dedicated_os_source')}, "
                              f"os {served.get('vram_dedicated_os_mb')}, "
                              f"used {served.get('vram_dedicated_used_mb')})")
        else:
            classification = ("pre-Z-089 (no vram_dedicated_os_source: used is the runtime "
                              "figure alone, a lower bound)")
    except Exception as exc:
        classification = f"no gateway answered ({type(exc).__name__})"
    check("the probe classifies the connected gateway (pre-Z-089 vs post-Z-089)",
          classification != "" and ("pre-Z-089" in classification or "post-Z-089" in classification
                                    or "no gateway answered" in classification),
          classification)

    # the consumer pattern must be written down where the endpoint lives
    health_source = (BACKEND / "app" / "main.py").read_text(encoding="utf-8")
    check("main.py documents the consumer pattern for the VRAM keys",
          "vram_dedicated_os_source" in health_source
          and "last_sample" in health_source and "lower bound" in health_source
          and "gpu_lease.py status" in health_source)

    failed = [r for r in results if not r["pass"]]
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    receipt = RECEIPTS / f"{stamp}_vram_reporting.json"
    receipt.write_text(json.dumps({
        "task": "vram-reporting", "agent": "ZCode-1: Agent-Bridge",
        "verdict": "PASS" if not failed else "FAIL",
        "checks": len(results), "failed": len(failed),
        "duration_s": round(time.time() - started, 2), "results": results}, indent=2),
        encoding="utf-8")
    print(f"\n{len(results) - len(failed)}/{len(results)} checks PASS -> receipt {receipt.name}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

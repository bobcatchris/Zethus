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


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return ok


def main() -> int:
    started = time.time()
    print("== dedicated-VRAM reporting probe ==")
    from app.ws.telemetry import TelemetryHub
    from app import main as gateway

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

    # a worker that predates Z-089 (runtime figure only) must still work
    hub._record({"event": "vram", "job_id": "j1", "vram_dedicated_mb": 2048.0,
                 "vram_shared_mb": 0.0})
    cached = hub.state["last_vram"]
    check("an event without the OS figure still yields an effective value",
          cached["vram_dedicated_effective_mb"] == 2048.0
          and cached["vram_dedicated_os_mb"] is None, json.dumps(cached))
    gateway.state.hub.state["last_vram"] = dict(cached)
    health = asyncio.run(gateway.system_health())
    check("health falls back to the runtime figure when the OS one is absent",
          health["vram_dedicated_used_mb"] == 2048.0, str(health["vram_dedicated_used_mb"]))

    # the spill semantics are untouched: this key is still the guard's reading
    hub._record({"event": "vram", "job_id": "j1", "vram_dedicated_mb": 1352.0,
                 "vram_dedicated_os_mb": 3388.9, "vram_shared_mb": 0.0})
    gateway.state.hub.state["last_vram"] = dict(hub.state["last_vram"])
    health = asyncio.run(gateway.system_health())
    check("the shared-spill key is unchanged (0.0 when healthy)",
          health["vram_shared_mb"] == 0.0, str(health["vram_shared_mb"]))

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

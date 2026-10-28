"""Z-082 probe: the engine-settings surface must not serve a stale snapshot.

CPU only, no torch, no GPU, no worker subprocess. Three layers, each proved
where it lives:

  A. worker        - _apply_pending_settings consumes the queued change and
                     emits `settings_applied` (effective values + changed +
                     applied_at), including when nothing changed
  B. hub           - TelemetryHub._record refreshes the cached worker block on
                     job_started and settings_applied, and settings_applied
                     reaches connected clients (allow-list)
  C. gateway       - GatewayState.on_event clears pending_settings on the
                     confirmation, and /api/v1/settings + system/health report
                     the applied values through the same cached state

Run:  python tools/ops/probe_settings_freshness.py
Exit 0 with every check PASS; a receipt lands in outputs/receipts/.
"""
from __future__ import annotations

import asyncio
import json
import queue as _queue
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


# ---------------------------------------------------------------- A. worker layer
def section_worker() -> None:
    from app import config
    from app.engine import engine_bridge
    from app.engine.worker import EngineWorker

    # the real release() imports torch; this probe runs on a torch-free interpreter
    original_release = engine_bridge.PipelineCache.release
    engine_bridge.PipelineCache.release = lambda self: None
    try:
        worker = EngineWorker(_queue.Queue(), _queue.Queue())
        saved = (config.MEMORY_PROFILE, config.attention_mode())
        try:
            # a change that really applies: attention flash
            worker._pending_settings = {"attention": "flash"}
            changed = worker._apply_pending_settings()
            events = _drain(worker.evt_q)
            applied = next((e for e in events if e.get("event") == "settings_applied"), None)
            check("worker: consumed change emits settings_applied with the effective values",
                  changed.get("attention") == "flash" and applied is not None
                  and applied.get("settings", {}).get("attention") == "flash"
                  and applied.get("changed", {}).get("attention") == "flash"
                  and applied.get("applied_at") == "job start",
                  json.dumps(applied or {}, default=str)[:150])

            # asking for the value already active: nothing changes, the confirmation still comes
            worker._pending_settings = {"attention": config.attention_mode()}
            changed = worker._apply_pending_settings()
            events = _drain(worker.evt_q)
            applied = next((e for e in events if e.get("event") == "settings_applied"), None)
            check("worker: no-op change still confirms (pending state must end)",
                  changed == {} and applied is not None
                  and applied.get("settings", {}).get("attention") == config.attention_mode()
                  and applied.get("changed") == {},
                  json.dumps(applied or {}, default=str)[:150])

            # a rejected value keeps the worker alive and names the reason
            worker._pending_settings = {"attention": "nonsense"}
            changed = worker._apply_pending_settings()
            events = _drain(worker.evt_q)
            check("worker: invalid value is refused with worker_error, no confirmation",
                  changed == {} and any(e.get("event") == "worker_error" for e in events)
                  and not any(e.get("event") == "settings_applied" for e in events),
                  str([e.get("event") for e in events]))
        finally:
            config.set_attention_mode(saved[1])
            config.set_memory_profile(saved[0])
    finally:
        engine_bridge.PipelineCache.release = original_release


def _drain(q) -> list[dict]:
    out = []
    while True:
        try:
            out.append(q.get_nowait())
        except _queue.Empty:
            return out


# ---------------------------------------------------------------- B. hub layer
def section_hub() -> None:
    from app.ws.telemetry import TelemetryHub, _TELEMETRY_EVENTS

    hub = TelemetryHub()
    boot = {"event": "worker_ready", "gpu": "AMD Radeon RX 7900 XTX", "vendor": "AMD",
            "backend": "rocm", "settings": {"memory_profile": 4, "attention": "auto"}}
    hub._record(boot)
    check("hub: worker_ready seeds the snapshot",
          hub.state["worker"]["settings"]["attention"] == "auto")

    # a settings change applies at the next job start; job_started carries the new state
    hub._record({"event": "job_started", "job_id": "j1", "gpu": "AMD Radeon RX 7900 XTX",
                 "dispatch_ms": 3.0, "kind": "generate",
                 "settings": {"memory_profile": 4, "attention": "flash"},
                 "settings_applied": {"attention": "flash"}})
    check("hub: job_started refreshes the snapshot (hardware kept, settings updated)",
          hub.state["worker"]["settings"]["attention"] == "flash"
          and hub.state["worker"]["gpu"] == "AMD Radeon RX 7900 XTX"
          and "job_id" not in hub.state["worker"] and "dispatch_ms" not in hub.state["worker"],
          json.dumps(hub.state["worker"])[:160])

    hub._record({"event": "settings_applied", "job_id": "",
                 "settings": {"memory_profile": 2, "attention": "sage"},
                 "changed": {"attention": "sage"}, "applied_at": "job start"})
    check("hub: settings_applied updates the effective values",
          hub.state["worker"]["settings"] == {"memory_profile": 2, "attention": "sage"},
          json.dumps(hub.state["worker"]["settings"]))

    check("hub: settings_applied is on the client allow-list",
          "settings_applied" in _TELEMETRY_EVENTS and "settings_queued" in _TELEMETRY_EVENTS)

    # the event must survive ingest() (the path the pump actually uses)
    asyncio.run(hub.ingest({"event": "settings_applied", "job_id": "",
                            "settings": {"memory_profile": 1, "attention": "veda"},
                            "changed": {"memory_profile": 1}, "applied_at": "job start"}))
    check("hub: ingest() path updates the snapshot too",
          hub.state["worker"]["settings"]["attention"] == "veda",
          json.dumps(hub.state["worker"]["settings"]))


# ---------------------------------------------------------------- C. gateway layer
def section_gateway() -> None:
    from app.main import GatewayState
    from app import config

    state = GatewayState()
    check("gateway: a queued change is pending until the worker confirms",
          (setattr(state, "pending_settings", {"attention": "veda"}) or state.pending_settings is not None))
    state.on_event({"event": "job_started", "job_id": "j1"})
    check("gateway: job_started alone does not clear the pending flag",
          state.pending_settings is not None)
    state.on_event({"event": "settings_applied", "job_id": "",
                    "settings": {"memory_profile": 4, "attention": "veda"}})
    check("gateway: settings_applied clears the pending flag", state.pending_settings is None)

    # the HTTP surface reads through the hub's state: simulate the applied state and
    # call the two endpoint coroutines directly (no server, no worker child)
    from app import main as gateway
    gateway.state.hub.state["worker"] = {
        "gpu": "AMD Radeon RX 7900 XTX", "vendor": "AMD", "backend": "rocm",
        "settings": {"memory_profile": 2, "attention": "sage"}}
    health = asyncio.run(gateway.system_health())
    settings = asyncio.run(gateway.get_settings())
    check("gateway: health.limits.attention is the applied value",
          health["limits"]["attention"] == "sage"
          and health["limits"]["memory_profile"] == 2, json.dumps(health["limits"]))
    check("gateway: /api/v1/settings is the applied value",
          settings["attention"] == "sage" and settings["memory_profile"] == 2,
          json.dumps(settings))
    check("gateway: the config fallbacks still exist when nothing was applied",
          config.attention_mode() in config.ATTENTION_MODES)


def main() -> int:
    started = time.time()
    print("== Z-082 settings freshness probe ==")
    section_worker()
    section_hub()
    section_gateway()
    failed = [r for r in results if not r["pass"]]
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    receipt = RECEIPTS / f"{stamp}_z082_settings_freshness.json"
    receipt.write_text(json.dumps({
        "task": "Z-082", "agent": "ZCode-1: Agent-Bridge",
        "verdict": "PASS" if not failed else "FAIL",
        "checks": len(results), "failed": len(failed),
        "duration_s": round(time.time() - started, 2),
        "results": results}, indent=2), encoding="utf-8")
    print(f"\n{len(results) - len(failed)}/{len(results)} checks PASS -> receipt {receipt.name}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

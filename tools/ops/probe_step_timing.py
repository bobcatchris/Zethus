"""Z-183 probe (OpenCode, Lead QA): true per-step raw timing in receipts + memory-manager telemetry.

CPU only, no torch, no GPU, no model. Pins the Track 0 contract (Plan v3 §6.1 / §7 P0-5) while
ZCode-1's implementation lands:

  A. ``run_generation_test.steady_step_ms`` executed: first step excluded (load/warm-up), median of
     the last 80% of the remaining raw deltas, None when nothing remains
  B. no memory-manager stamp: nothing Python loads a model (handoff 2026-12-20), so ``engine_bridge``
     has no ``memory_manager_stamp`` and no worker event carries a ``memory_manager`` block
  C. per-step timing on the wire is the core's own ``step_time_s`` (a per-step delta in its denoise loops, handed on by the
     relay); the Python stepper that added a raw delta beside a smoothed mean is deleted (handoff 2026-12-20), so nothing
     emits ``step_time_raw_s`` any more
  D. the worker resets the runtime device peaks at job start, carries
     ``vram_device_allocated_mb`` / ``vram_device_reserved_mb`` on the terminal event, and stamps no
     memory manager anywhere
  E. the receipt builder derives ``raw_step_times_ms`` / ``steady_step_ms`` / ``first_step_ms`` from the
     ``step_time_raw_s`` events only (a stream without them still builds: raw fields degrade, never crash), and
     records no memory-manager block. RECORDED, unqualified: a native run's raw series is therefore empty

Run:  python tools/ops/probe_step_timing.py
Exit: 0 every check passed; 1 a check failed. Receipt: outputs/receipts/<stamp>_step_timing.json.
"""
from __future__ import annotations

import importlib.util
import json
import re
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

from app.engine import engine_bridge                        # noqa: E402

assert "torch" not in sys.modules, "this probe must stay torch-free"

RECEIPTS = ROOT / "outputs" / "receipts"
RESULTS: list[dict] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    RESULTS.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return bool(ok)


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def load_run_generation_test():
    spec = importlib.util.spec_from_file_location("zethus_rgt_probe", ROOT / "tools" / "ops" / "run_generation_test.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    started = time.time()
    print("== Z-183 step-timing / memory-manager telemetry probe ==")

    print("-- A. steady_step_ms (executed)")
    rgt = load_run_generation_test()
    steady = rgt.steady_step_ms
    check("no steps and one step both give no steady state (the first step is excluded)",
          steady([]) is None and steady([100.0]) is None)
    check("a flat run's steady state is its plateau", steady([999.0, 10.0, 10.0, 10.0, 10.0, 10.0]) == 10.0,
          str(steady([999.0, 10.0, 10.0, 10.0, 10.0, 10.0])))
    check("the steady state is the median of the last 80%, not a mean (one slow step cannot drag it)",
          steady([999.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]) == 6.5
          and steady([999.0, 10.0, 10.0, 10.0, 10.0, 500.0]) == 10.0,
          str(steady([999.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])))
    check("two steps still yield a steady state from the one that remains", steady([50.0, 20.0]) == 20.0)

    print("-- B. no memory-manager stamp (the stamp read the Python memory manager, which is off the job path)")
    check("engine_bridge has no memory_manager_stamp", not hasattr(engine_bridge, "memory_manager_stamp"))
    check("no worker event carries a memory_manager block: neither the bridge nor the worker names the stamp",
          "memory_manager_stamp" not in read(BACKEND / "app" / "engine" / "engine_bridge.py")
          and "memory_manager_stamp" not in read(BACKEND / "app" / "engine" / "worker.py"))

    print("-- C. per-step timing on the wire (the core's own figure; the Python stepper that smoothed it is deleted)")
    # Z-183's raw delta (``step_time_raw_s``) rode beside the smoothed ``step_time_s`` of the Python stepper, which is deleted
    # (handoff 2026-12-20). The core reports one figure per step, ``step_time_s``, and in its denoise loops it is that step's own
    # seconds; the relay hands it on unchanged and nothing smooths it.
    bridge = read(BACKEND / "app" / "engine" / "engine_bridge.py")
    core = read(ROOT / "native" / "core" / "src" / "ipc_engine.cpp")
    sites = [line.strip() for line in core.splitlines() if "step_time_s = " in line]
    per_step = [line for line in sites if line.startswith("progress.step_time_s = ") and "step_s" in line]
    means = [line for line in sites if "per_step" in line]
    check("every denoise loop reports the step's own seconds (step_time_s takes step_s); the one running mean is the upscale path",
          len(per_step) >= 4 and means == ["sp.step_time_s = rounded(per_step, 1000.0);"],
          f"{len(per_step)} per-step sites, {len(means)} running mean: {means}")
    messages = read(BACKEND / "app" / "engine" / "ipc" / "messages.py")
    check("the relay hands the core's step_time_s to every client", '("step_time_s", "step_time_s")' in messages)
    print("-- D. worker telemetry (source pins, worker.py)")
    worker = read(BACKEND / "app" / "engine" / "worker.py")
    check("no Python stepper is left to add a smoothed mean or a raw delta of its own",
          "step_time_raw_s" not in bridge and "_with_raw_steps" not in bridge and "step_time_raw_s" not in worker)
    check("no worker event carries a memory-manager stamp (the worker names neither the stamp nor the block)",
          "memory_manager_stamp" not in worker and '"memory_manager"' not in worker)
    check("the runtime device peaks reset at every job start",
          "self._job_alloc_peak_mb = 0.0" in worker and "self._job_reserved_peak_mb = 0.0" in worker)
    check("the monitor keeps maxima of allocated/reserved, not last values",
          "self._job_alloc_peak_mb = max(" in worker and "self._job_reserved_peak_mb = max(" in worker)
    terminals = worker.count('"vram_device_allocated_mb": round(getattr(self, "_job_alloc_peak_mb", 0.0), 1)')
    check("every terminal emit (completed/cancelled/failed) carries both device peaks", terminals >= 3, f"{terminals} emits")

    print("-- D2. the gateway hub forwards model_loaded with its stamp (executed, torch-free)")
    # The worker stamps the budgets on model_loaded, but a client (the receipt runner, the HUD's model badge) only sees what the
    # hub forwards. The event was missing from the allow-list from the first commit, so a COLD worker's receipt could only ever
    # carry job_started's stamp, read before any manager exists (budgets_by_model {}): Z-186 section 2.7, 2026-11-01 10:30.
    import asyncio
    from app.ws.telemetry import TelemetryHub, _TELEMETRY_EVENTS
    check("model_loaded is on the client allow-list", "model_loaded" in _TELEMETRY_EVENTS)
    hub = TelemetryHub()
    inbox: asyncio.Queue = asyncio.Queue()
    hub._clients[object()] = inbox
    loaded = {"event": "model_loaded", "job_id": "j1", "family": "ltx25_distilled", "load_s": 13.1,
              "memory_manager": {"loaded": True, "budgets_by_model": {"transformer": 10500.0, "*": 3000.0}}}
    asyncio.run(hub.ingest(dict(loaded)))
    forwarded = []
    while not inbox.empty():
        forwarded.append(inbox.get_nowait())
    texts = [payload for kind, payload in forwarded if kind == "text"]
    check("a connected client receives model_loaded whole, the budgets map intact (a cold job's receipt carries it)",
          len(texts) == 1 and texts[0].get("event") == "model_loaded"
          and texts[0].get("memory_manager", {}).get("budgets_by_model", {}).get("transformer") == 10500.0,
          json.dumps(texts)[:150])
    asyncio.run(hub.ingest({"event": "model_unloaded_by_nobody", "job_id": "j1"}))
    check("an event nobody listed still stays off the wire (the allow-list is still an allow-list)",
          inbox.empty())

    print("-- E. the receipt builder (run_generation_test.py)")
    rgt_src = read(ROOT / "tools" / "ops" / "run_generation_test.py")
    check("raw_step_times_ms derives from step_time_raw_s events only (smoothed-only streams degrade)",
          'e.get("step_time_raw_s") is not None' in rgt_src and '"raw_step_times_ms": raw_ms' in rgt_src)
    check("the receipt records steady and first step beside the raw series",
          '"steady_step_ms": steady_step_ms(raw_ms)' in rgt_src and '"first_step_ms": raw_ms[0] if raw_ms else None' in rgt_src)
    check("the receipt records no memory-manager block (no event carries one)",
          "mm_events" not in rgt_src and '"memory_manager"' not in rgt_src)
    # RECORDED, not qualified: the builder reads the deleted stepper's field only, so a native run's raw series is empty and its
    # steady state None although every step event carries the core's own seconds (the newest receipt with a raw series is from
    # 2026-11-14, the stepper's era). Whether the builder reads step_time_s for the core's events is a ruling on the receipt
    # contract (the upscale phase reports a running mean under the same name), so it is reported here, not changed.
    check("RECORDED, unqualified: a native run's raw series stays empty until the receipt builder reads the core's step_time_s "
          "(the builder names step_time_raw_s only; turn this into the check that it reads the core's figure when that is ruled)",
          'raw_ms = [round(e["step_time_raw_s"] * 1000.0, 1) for e in steps' in rgt_src)
    on_disk = sorted(RECEIPTS.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:40] if RECEIPTS.is_dir() else []
    with_raw = 0
    for path in on_disk:
        try:
            doc = json.loads(read(path))
        except (OSError, ValueError):
            continue
        timing = doc.get("timing") or {}
        if isinstance(timing, dict) and "raw_step_times_ms" in timing:
            with_raw += 1
    check("receipt census taken (raw timing appears once Z-183 jobs run; absence in old receipts is expected)",
          True, f"{with_raw}/{len(on_disk)} recent receipts carry raw_step_times_ms")

    failed = [r for r in RESULTS if not r["pass"]]
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    stamp_name = time.strftime("%Y%m%d-%H%M%S")
    receipt = RECEIPTS / f"{stamp_name}_step_timing.json"
    receipt.write_text(json.dumps({
        "task": "Z-183", "probe": "probe_step_timing", "agent": "OpenCode: Agent-Lead-QA",
        "verdict": "PASS" if not failed else "FAIL",
        "checks": len(RESULTS), "failed": len(failed),
        "duration_s": round(time.time() - started, 2), "results": RESULTS}, indent=2), encoding="utf-8")
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} checks PASS -> receipt {receipt.name}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

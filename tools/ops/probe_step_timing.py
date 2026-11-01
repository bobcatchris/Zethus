"""Z-183 probe (OpenCode, Lead QA): true per-step raw timing in receipts + memory-manager telemetry.

CPU only, no torch, no GPU, no model. Pins the Track 0 contract (Plan v3 §6.1 / §7 P0-5) while
ZCode-1's implementation lands:

  A. ``run_generation_test.steady_step_ms`` executed: first step excluded (load/warm-up), median of
     the last 80% of the remaining raw deltas, None when nothing remains
  B. ``engine_bridge.memory_manager_stamp`` shape, torch-free: a dict that either names the manager
     (module file, version, transfer mode, budgets) or says why it is not loaded — never raises
  C. the progress event carries the raw delta beside the smoothed mean (``step_time_raw_s`` next to
     ``step_time_s``), and the generate result carries the per-phase raw series (``raw_step_times_s``)
  D. the worker stamps ``memory_manager`` on ``model_loaded``, resets the runtime device peaks at job
     start, and carries ``vram_device_allocated_mb`` / ``vram_device_reserved_mb`` on the terminal event
  E. the receipt builder derives ``raw_step_times_ms`` / ``steady_step_ms`` / ``first_step_ms`` from the
     raw events (a smoothed-only event stream still builds: raw fields degrade, never crash), and lifts
     the ``model_loaded`` memory-manager stamp over ``job_started``'s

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

    print("-- B. memory_manager_stamp (executed, torch-free)")
    stamp = engine_bridge.memory_manager_stamp()
    check("the stamp is a dict that always answers", isinstance(stamp, dict) and "loaded" in stamp, json.dumps(stamp)[:140])
    if stamp.get("loaded"):
        check("a loaded stamp names module, version, transfer mode and budgets",
              all(k in stamp for k in ("module_file", "version", "async_transfers", "budgets_by_model"))
              and isinstance(stamp["budgets_by_model"], dict), json.dumps(stamp)[:160])
    else:
        check("an unloaded stamp says why instead of raising (gateway-side import must never explode)",
              isinstance(stamp.get("error"), str) and len(stamp["error"]) > 0, stamp.get("error", "")[:100])

    print("-- C. raw per-step timing on the wire (source pins, engine_bridge)")
    bridge = read(BACKEND / "app" / "engine" / "engine_bridge.py")
    check("step_progress carries the raw delta beside the smoothed mean",
          '"step_time_s": round(mean_dt, 4)' in bridge and '"step_time_raw_s": round(state["times"][-1], 4)' in bridge)
    check("the generate result carries the per-phase raw series, rounded to 4 dp",
          '"raw_step_times_s"' in bridge and "round(v, 4) for v in times" in bridge)
    check("finished phases flush into the accumulator before the next phase restarts the counters",
          bridge.count("_flush_raw_phase()") >= 2 and "raw_step_times.setdefault" in bridge)
    wired = bridge.count("return _with_raw_steps(")
    check("the family return paths hand the result through the raw-steps wrapper", wired >= 2, f"{wired} wrapped returns")

    print("-- D. worker telemetry (source pins, worker.py)")
    worker = read(BACKEND / "app" / "engine" / "worker.py")
    check("model_loaded carries the memory-manager stamp of the pipeline it just loaded",
          '"memory_manager": engine_bridge.memory_manager_stamp()' in worker)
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
    check("the receipt lifts the model_loaded stamp over job_started's",
          'mm_events = [e for e in mine if e.get("memory_manager")]' in rgt_src
          and '"memory_manager": mm_stamp' in rgt_src)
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

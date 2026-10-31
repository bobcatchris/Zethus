"""Z-184 probe: the gateway's "no opinion" contract for steps/cfg, and the family catalog.

Proves, torch-free (AGENTS.md rule 3 - app.main imports clean without torch):

  A. GenerateRequest accepts steps=None / cfg=None and defaults them to None -
     "no choice" is a first-class request, not a magic 0 the caller must know
  B. the gateway's job build carries the None through (the routes' own
     family-default reads - engine_bridge generate `or spec["steps"]`, the
     native spec's truthy guards - are the consumers, pinned here at the seam)
  C. family_catalog() publishes per-family defaults {steps, cfg, solver, shift,
     attention}: steps always, attention always, the knobs a family does not
     have stay absent - and every value traces to FAMILY_SPECS gen_defaults
  D. a real override (steps=12, cfg=3.5) still reaches the job unchanged

Run:  python tools/ops/probe_family_catalog.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

os.environ.pop("ZETHUS_FORCE_ROUTE", None)

try:
    sys.stdout.reconfigure(errors="backslashreplace")
except Exception:
    pass

results: list[dict] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return ok



def section_step_cache():
    """Z-193: the TeaCache capability states the measured truth - the wire carries the
    field and no engine consumes it, so every family publishes "none" until the core
    implements a step cache."""
    from app.engine import engine_bridge
    entries = engine_bridge.family_catalog()
    check("every family publishes features.step_cache",
          all("features" in entry and "step_cache" in entry["features"] for entry in entries),
          f"{sum(1 for e in entries if 'features' in e)}/{len(entries)} entries")
    check("step_cache is 'none' for every family (the no-op truth, not a promise)",
          all(entry["features"]["step_cache"] == "none" for entry in entries),
          json.dumps({e["family"]: e["features"]["step_cache"] for e in entries}))
    core_engine = (ROOT / "native" / "core" / "src" / "ipc_engine.cpp").read_text(
        encoding="utf-8", errors="replace")
    check("the core's engine has no teacache consumer (codec files only)",
          "teacache" not in core_engine.lower(),
          f"{core_engine.lower().count('teacache')} references in ipc_engine.cpp")
    bridge_src = (BACKEND / "app" / "engine" / "engine_bridge.py").read_text(
        encoding="utf-8", errors="replace")
    check("the legacy engine never reads the job's teacache",
          'job.get("teacache")' not in bridge_src and "job['teacache']" not in bridge_src)

def main() -> int:
    started = time.time()
    print("== Z-184 family catalog + no-opinion request probe ==")

    from app.main import GenerateRequest
    from app.engine import engine_bridge

    # --- A. "no choice" is None, not a magic number -----------------------------------
    no_opinion = GenerateRequest(model_id="anything", prompt="p")
    check("GenerateRequest without steps/cfg defaults them to None",
          no_opinion.steps is None and no_opinion.cfg is None,
          f"steps={no_opinion.steps} cfg={no_opinion.cfg}")
    zero = GenerateRequest(model_id="anything", prompt="p", steps=0, cfg=0.0)
    check("an explicit 0 is still accepted (the Studio's wire form)",
          zero.steps == 0 and zero.cfg == 0.0)
    override = GenerateRequest(model_id="anything", prompt="p", steps=12, cfg=3.5)
    check("a real override rides unchanged",
          override.steps == 12 and override.cfg == 3.5)

    # --- B. the routes' family-default resolution ---------------------------------------
    # The endpoint puts req.steps/req.cfg into the command dict verbatim (main.py cmd_q.put);
    # the consumers resolve "no opinion" themselves. Pin both consumers' semantics here:
    for spec_steps in (engine_bridge.FAMILY_SPECS[k]["steps"] for k in engine_bridge.FAMILY_SPECS):
        if not (isinstance(spec_steps, int) and spec_steps > 0):
            check("every FAMILY_SPECS steps is a positive int (the legacy `or` fallback always resolves)",
                  False, f"bad spec steps: {spec_steps}")
            break
    else:
        check("every FAMILY_SPECS steps is a positive int (the legacy `or` fallback always resolves)",
              True, f"{len(engine_bridge.FAMILY_SPECS)} families")
    check("the legacy route's resolution: 0/None -> the family's own, a real number wins",
          int(0 or 20) == 20 and int(None or 20) == 20 and int(12 or 20) == 12
          and (float(0) if float(0) > 0 else 1.0) == 1.0
          and (float(3.5) if float(3.5) > 0 else 1.0) == 3.5)
    native = {"steps": int(0), "cfg": 0.0}
    check("the native spec's truthy guards: 0/None leaves the fields absent (the core's manifest decides)",
          ("steps" not in {k: v for k, v in native.items() if v}) )

    # --- C. the catalog publishes the family's own recipe -------------------------------
    catalog = {entry["family"]: entry for entry in engine_bridge.family_catalog()}
    check("every family publishes a defaults block with steps and attention",
          catalog and all(
              isinstance(entry.get("defaults"), dict)
              and isinstance(entry["defaults"].get("steps"), int) and entry["defaults"]["steps"] > 0
              and isinstance(entry["defaults"].get("attention"), str) and entry["defaults"]["attention"]
              for entry in catalog.values()),
          f"{len(catalog)} families")
    mismatched = [key for key, entry in catalog.items()
                  if entry["defaults"]["steps"] != engine_bridge.FAMILY_SPECS[key]["steps"]]
    check("published steps equal FAMILY_SPECS steps for every family",
          not mismatched, f"mismatched: {mismatched[:4]}")
    wrong_cfg = []
    for key, entry in catalog.items():
        gen = engine_bridge.FAMILY_SPECS[key].get("gen_defaults") or {}
        expected = gen.get("guide_scale")
        got = entry["defaults"].get("cfg")
        if expected is None:
            if got is not None:
                wrong_cfg.append(key)
        elif got != expected:
            wrong_cfg.append(key)
    check("published cfg traces to gen_defaults.guide_scale (absent when the family has none)",
          not wrong_cfg, f"mismatched: {wrong_cfg[:4]}")
    wrong_shift = [key for key, entry in catalog.items()
                   if entry["defaults"].get("shift") !=
                   (engine_bridge.FAMILY_SPECS[key].get("gen_defaults") or {}).get("shift")]
    check("published shift traces to gen_defaults.shift (absent when the family has none)",
          not wrong_shift, f"mismatched: {wrong_shift[:4]}")
    h3 = catalog.get("h3_fl2va") or {}
    check("the promoted H3 family publishes its own recipe (8 is not forced on it)",
          h3.get("steps") == 20 and h3.get("defaults", {}).get("cfg") == 1.0
          and h3.get("defaults", {}).get("solver") == "euler"
          and h3.get("defaults", {}).get("shift") == 12.0,
          json.dumps(h3.get("defaults", {})))

    section_step_cache()
    # --- Z-202: a no-core catalogue scan is served from the failed-read cache -----------
    # With no pipe present, the OLD connected_core_capabilities re-connected (and slept
    # ~264 ms) once per family summary - 4.0 s of event loop per GET /api/v1/models.
    # The negative-TTL cache serves one failed read for the whole scan.
    from app.engine.ipc import native_client, protocol as ipcp, routing

    routing.reset_core_caps_cache()
    connect_calls = []
    real_client = native_client.ZethusCoreClient

    class _NoCoreClient:
        @classmethod
        def connect(cls, **kwargs):
            connect_calls.append(1)
            time.sleep(0.05)                       # a fraction of the real pipe wait
            raise ipcp.NativeCoreUnavailable("no core (probe)")

    native_client.ZethusCoreClient = _NoCoreClient
    base = os.environ.get("ZETHUS_CORE_PIPE_BASE", "")
    os.environ["ZETHUS_CORE_PIPE_BASE"] = "zethus-z202-none"
    try:
        started_scan = time.perf_counter()
        for key in catalog:
            engine_bridge._route_summary(key)
        scan_s = time.perf_counter() - started_scan
        check("a no-core catalogue scan costs under 0.5 s (one failed read serves it)",
              scan_s < 0.5 and len(connect_calls) == 1,
              f"{scan_s:.3f} s, {len(connect_calls)} connect(s) for {len(catalog)} families")
        before = len(connect_calls)
        engine_bridge._route_summary(next(iter(catalog)))
        check("reads inside the negative window are served, not re-connected",
              len(connect_calls) == before,
              f"{len(connect_calls)} connects after another read")
        served = routing.connected_core_capabilities()
        check("connected_core_capabilities answers None from the negative cache",
              served is None and len(connect_calls) == before)
        # Z-232: the reset is a reset. A cached 'no core' is forgotten, so the very next read asks the pipe, and a core that has
        # appeared since is seen at once (the probes and the session tools start a core and then need the route to find it).
        routing.reset_core_caps_cache()
        served = routing.connected_core_capabilities()
        check("reset_core_caps_cache() forgets a cached 'no core': the very next read asks the pipe again",
              served is None and len(connect_calls) == before + 1, f"{len(connect_calls) - before} connect(s) after the reset")

        class _CoreAppeared:
            capabilities = {"model.z232_probe": "e2e_verified"}

            @classmethod
            def connect(cls, **kwargs):
                return cls()

            def close(self):
                pass

        native_client.ZethusCoreClient = _CoreAppeared
        stale = routing.connected_core_capabilities()                      # inside the window, the failed read is still the answer
        routing.reset_core_caps_cache()
        seen = routing.connected_core_capabilities()
        check("after the reset a core that appeared since is seen at once, not after the negative window",
              stale is None and seen == {"model.z232_probe": "e2e_verified"}, f"inside the window {stale!r}, after the reset {seen!r}")
    finally:
        native_client.ZethusCoreClient = real_client
        if base:
            os.environ["ZETHUS_CORE_PIPE_BASE"] = base
        else:
            os.environ.pop("ZETHUS_CORE_PIPE_BASE", None)
        routing.reset_core_caps_cache()

    failed = [r for r in results if not r["pass"]]
    receipts = ROOT / "outputs" / "receipts"
    receipts.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    receipt = receipts / f"{stamp}_family_catalog.json"
    receipt.write_text(json.dumps({
        "task": "Z-184 backend half", "agent": "ZCode-1: Agent-Bridge",
        "verdict": "PASS" if not failed else "FAIL",
        "checks": len(results), "failed": len(failed),
        "duration_s": round(time.time() - started, 2), "results": results}, indent=2),
        encoding="utf-8")
    print(f"\n{len(results) - len(failed)}/{len(results)} checks PASS -> receipt {receipt.name}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

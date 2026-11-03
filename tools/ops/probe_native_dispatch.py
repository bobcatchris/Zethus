"""Z-102 probe: production native dispatch, without ZETHUS_FORCE_ROUTE.

The Coordinator's three cases plus the discipline the plan requires:

  a. native route when a qualified core is connected (no env override)
  b. Python fallback when nothing is connected (route reason names it)
  c. ZETHUS_FORCE_ROUTE override still wins (priority 1)
  d. a connected core BELOW the manifest's qualification floor does not get
     promoted (the flat "family: native" form would have promoted it)
  e. rollback: the manifest line removed returns the same job to the worker

CPU only, in-process mock core, no GPU, no lease.

Run:  python tools/ops/probe_native_dispatch.py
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

os.environ["ZETHUS_CORE_PIPE_BASE"] = f"zethus-dispatch-{os.getpid()}"
os.environ.pop("ZETHUS_FORCE_ROUTE", None)

try:
    sys.stdout.reconfigure(errors="backslashreplace")
except Exception:
    pass

from app.engine.ipc import mock_core, protocol as P, routing      # noqa: E402

RECEIPTS = ROOT / "outputs" / "receipts"
FAMILY = "ltx25_distilled"
MODEL_ID = "ltx-2.5-22b-distilled_diffusion_model_int8_convrot"
HARDWARE = {"vendor": "AMD", "backend": "rocm", "device": "AMD Radeon RX 7900 XTX"}
results: list[dict] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return ok


def fixture_manifest(qualification: str) -> Path:
    path = ROOT / "Temp" / "dispatch_routes.json"
    path.parent.mkdir(parents=True, exist_ok=True)      # a fresh worktree has no Temp/ (it is gitignored)
    path.write_text(json.dumps({
        "version": 1, "minimum_qualification": "e2e_verified",
        "routes": [{"family": FAMILY, "capability_cell": "windows+gfx1100",
                    "qualification": qualification,
                    "reason": "dispatch probe fixture"}],
        "diagnostic_routes": [],
    }), encoding="utf-8")
    return path


def gateway_probe_settled(gateway) -> None:
    """Make the gateway's cached core probe answer for what is up NOW (Z-414).

    ``main._core_probe_now`` is Z-297's cached read: it answers from the last reading (a reading
    stays good for 5 s) and refreshes in a background thread. This probe walks nothing-answering
    and then a-core-answering inside a few seconds, so the second ``_native_core_live`` call read
    the first stage's "no core" reading, a correct answer for the state it had been taken in.
    Ageing the reading and waiting for the refresh makes the overlay checks judge the state they
    name, not the clock."""
    gateway._core_probe["checked_at"] = 0.0
    gateway._core_probe_now()                 # starts the refresh when the reading is stale
    deadline = time.monotonic() + 5.0
    while gateway._core_probe["refreshing"] and time.monotonic() < deadline:
        time.sleep(0.02)


def main() -> int:
    started = time.time()
    print("== Z-102 native dispatch probe (no FORCE_ROUTE) ==")
    from app.engine import engine_bridge

    manifest = fixture_manifest("e2e_verified")
    os.environ["ZETHUS_NATIVE_ROUTES"] = str(manifest)
    job = {"job_id": "dispatch_1", "model_id": MODEL_ID, "prompt": "p",
           "resolution": "640x384", "steps": 3}
    legacy_calls: list = []
    original_generate = engine_bridge.generate
    engine_bridge.generate = lambda *a, **k: legacy_calls.append(1) or {"legacy": True}

    try:
        # ---- b. nothing connected: the worker path, reason names the absence ---------------
        routing.connected_core_capabilities(refresh=True)          # prime: nothing is up
        events: list[dict] = []
        result = engine_bridge.dispatch_generate(job, emit=events.append, hardware=HARDWARE)
        route = next(e for e in events if e.get("event") == "route_selected")["route"]
        check("b. no core connected -> the Python worker runs it, reason names it",
              result is None and route["mode"] == "legacy" and route["forced"] is False
              and "no connected core" in route["reason"], route["reason"][:110])
        _down = engine_bridge.native_execution_report(HARDWARE)["native_core"]
        check("Z-100: with nothing answering, native_core.connected is false and names no family",
              _down.get("connected") is False and not _down.get("families"), json.dumps(_down))
        # Z-100 overlay (msg-123 section 5): health corrects the worker-start snapshot with the
        # live probe, so a stale TRUE snapshot must come back false when nothing answers.
        from app import main as _gateway
        gateway_probe_settled(_gateway)
        _stale_true = _gateway._native_core_live({"connected": True, "families": ["model.ghost"]})
        check("Z-100 overlay: nothing answering corrects a stale TRUE snapshot to false",
              _stale_true.get("connected") is False and _stale_true.get("snapshot_connected") is True
              and not _stale_true.get("families"), json.dumps(_stale_true)[:150])

        # ---- provenance: the decision names the file it was read from (Z-253 precondition) --
        # A session raises a family's entry for one window by pointing the gateway at its own
        # manifest through ZETHUS_NATIVE_ROUTES. The receipt carries `route_selected`, so the
        # grant must name that file - otherwise the qualification is on the record but the
        # manifest that granted it is only in a letter.
        check("the decision names the session manifest that decided it",
              route.get("manifest_path") == str(manifest), route.get("manifest_path", "<absent>"))
        saved_override = os.environ.pop("ZETHUS_NATIVE_ROUTES", None)
        try:
            canonical = routing.route_for(MODEL_ID, FAMILY, hardware=HARDWARE).as_dict()
        finally:
            if saved_override is not None:
                os.environ["ZETHUS_NATIVE_ROUTES"] = saved_override
        check("...and the canonical file when no override is set",
              canonical.get("manifest_path") == str(routing.MANIFEST_PATH),
              canonical.get("manifest_path", "<absent>"))

        # ---- provenance that survives a copy (Z-253: a copied record must re-judge) --------
        # The judge requires the recorded path to sit inside the session dir
        # (h3_cell_check.py:335-342), so a record copied elsewhere fails on location alone even
        # though the bytes that decided are identical. The decision now carries the file's
        # identity as well as its location: name plus a digest of the bytes.
        import hashlib
        import shutil
        sha = hashlib.sha256(Path(str(manifest)).read_bytes()).hexdigest()
        check("the decision carries the deciding file's identity, not only its path",
              route.get("manifest_name") == Path(str(manifest)).name
              and route.get("manifest_sha256") == sha,
              f"{route.get('manifest_name')} / {str(route.get('manifest_sha256'))[:12]}")
        elsewhere = ROOT / "Temp" / "provenance_copy"
        elsewhere.mkdir(parents=True, exist_ok=True)
        copy = elsewhere / Path(str(manifest)).name
        shutil.copy2(str(manifest), str(copy))
        try:
            moved = routing.route_for(MODEL_ID, FAMILY, hardware=HARDWARE,
                                      manifest_path=str(copy)).as_dict()
        finally:
            copy.unlink(missing_ok=True)
        check("...and the same identity from a copy in another directory: the name and digest "
              "travel, only the path differs",
              moved.get("manifest_name") == route.get("manifest_name")
              and moved.get("manifest_sha256") == route.get("manifest_sha256")
              and moved.get("manifest_path") != route.get("manifest_path"),
              f"{moved.get('manifest_name')} / {str(moved.get('manifest_sha256'))[:12]} "
              f"from {moved.get('manifest_path')}")

        # ---- a. a qualified core connected: native, no env override ------------------------
        ctl, evt = P.control_endpoint(), P.event_endpoint()
        mock = mock_core.MockZethusCore(ctl, evt,
                                        capabilities={f"model.{FAMILY}": "e2e_verified"},
                                        steps=2, step_seconds=0.03)
        mock.start()
        time.sleep(0.2)
        try:
            routing.connected_core_capabilities(refresh=True)      # the core is up now
            # Z-100: the health block's own account must agree with the probe, not be a constant
            report = engine_bridge.native_execution_report(HARDWARE)["native_core"]
            check("Z-100: with a core up, native_core.connected is true and names the families it "
                  "advertises (it was a hardcoded False until now)",
                  report.get("connected") is True
                  and f"model.{FAMILY}" in (report.get("families") or []),
                  f"connected {report.get('connected')!r}, families {report.get('families')}")
            # ...and the overlay corrects a stale snapshot the other way: a worker that started
            # before the core came up says False, and health must say true and name the family.
            from app import main as _gateway
            gateway_probe_settled(_gateway)
            _stale_false = _gateway._native_core_live({"connected": False})
            check("Z-100 overlay: a core answering corrects a stale FALSE snapshot to true and "
                  "names the family it advertises",
                  _stale_false.get("connected") is True
                  and _stale_false.get("snapshot_connected") is False
                  and f"model.{FAMILY}" in (_stale_false.get("families") or []),
                  json.dumps(_stale_false)[:150])
            events.clear()
            result = engine_bridge.dispatch_generate(job, emit=events.append, hardware=HARDWARE)
            route = next(e for e in events if e.get("event") == "route_selected")["route"]
            names = [e.get("event") for e in events]
            check("a. a qualified connected core is used with no FORCE_ROUTE",
                  result is not None and result.get("execution_mode") == "native"
                  and route["mode"] == "native" and route["forced"] is False
                  and "job_released" in names,
                  f"{route['mode']} / {route['reason'][:60]} / {names[:4]}")
            check("a. the legacy generator was never invoked on the native leg", not legacy_calls)
            connected = routing.connected_core_capabilities()
            check("the connected-core check reports the core it saw",
                  connected is not None and connected.get(f"model.{FAMILY}") == "e2e_verified",
                  json.dumps(connected or {})[:120])
        finally:
            mock.stop()

        # ---- d. a connected core below the floor is NOT promoted ---------------------------
        low = mock_core.MockZethusCore(ctl, evt,
                                       capabilities={f"model.{FAMILY}": "build_verified"},
                                       steps=1, step_seconds=0.02)
        low.start()
        time.sleep(0.2)
        try:
            routing.connected_core_capabilities(refresh=True)
            events.clear()
            result = engine_bridge.dispatch_generate(job, emit=events.append, hardware=HARDWARE)
            route = next(e for e in events if e.get("event") == "route_selected")["route"]
            check("d. a core below the qualification floor does not get promoted",
                  result is None and route["mode"] == "legacy"
                  and "below the required" in route["reason"], route["reason"][:110])
        finally:
            low.stop()

        # ---- c. FORCE_ROUTE still wins (priority 1) ----------------------------------------
        os.environ["ZETHUS_FORCE_ROUTE"] = "native"
        try:
            routing.connected_core_capabilities(refresh=True)      # nothing is up
            events.clear()
            try:
                engine_bridge.dispatch_generate(job, emit=events.append, hardware=HARDWARE)
                check("c. FORCE_ROUTE override still wins", False, "returned")
            except Exception as exc:
                route = next(e for e in events if e.get("event") == "route_selected")["route"]
                check("c. FORCE_ROUTE override still wins (native despite no core, failing loudly)",
                      route["mode"] == "native" and route["forced"] is True
                      and type(exc).__name__ == "NativeCoreUnavailable",
                      f"{route['mode']} forced={route['forced']} -> {type(exc).__name__}")
        finally:
            os.environ.pop("ZETHUS_FORCE_ROUTE", None)

        # ---- e. rollback: the manifest line removed ----------------------------------------
        rolled_back = ROOT / "Temp" / "dispatch_routes_empty.json"
        rolled_back.write_text(json.dumps({"version": 1, "minimum_qualification": "e2e_verified",
                                           "routes": []}), encoding="utf-8")
        os.environ["ZETHUS_NATIVE_ROUTES"] = str(rolled_back)
        routing.connected_core_capabilities(refresh=True)
        events.clear()
        result = engine_bridge.dispatch_generate(job, emit=events.append, hardware=HARDWARE)
        route = next(e for e in events if e.get("event") == "route_selected")["route"]
        check("e. rollback (line removed) returns the job to the worker",
              result is None and route["mode"] == "legacy"
              and "no native qualification" in route["reason"], route["reason"][:110])
        rolled_back.unlink(missing_ok=True)

        # ---- the wiring is visible in health ------------------------------------------------
        from app import main as gateway
        summary = gateway._native_routes_summary()
        check("health publishes the dispatch wiring (routes, floor, core state)",
              isinstance(summary.get("routes"), int)
              and summary.get("minimum_qualification") == "e2e_verified"
              and "core_connected" in summary, json.dumps(summary)[:150])
        in_force = os.path.basename(os.environ["ZETHUS_NATIVE_ROUTES"])
        check("health names the manifest in force, not the canonical file (session override)",
              summary.get("manifest") == in_force, f"{summary.get('manifest')} vs {in_force}")
    finally:
        engine_bridge.generate = original_generate
        os.environ.pop("ZETHUS_NATIVE_ROUTES", None)
        manifest.unlink(missing_ok=True)

    failed = [r for r in results if not r["pass"]]
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    receipt = RECEIPTS / f"{stamp}_native_dispatch.json"
    receipt.write_text(json.dumps({
        "task": "Z-102", "agent": "ZCode-1: Agent-Bridge",
        "verdict": "PASS" if not failed else "FAIL",
        "checks": len(results), "failed": len(failed),
        "duration_s": round(time.time() - started, 2), "results": results}, indent=2),
        encoding="utf-8")
    print(f"\n{len(results) - len(failed)}/{len(results)} checks PASS -> receipt {receipt.name}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

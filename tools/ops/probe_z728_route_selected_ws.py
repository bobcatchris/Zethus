"""Z-728 probe: route_selected reaches the WebSocket telemetry relay.

The engine's dispatch emits ``{"event": "route_selected", "route": decision.as_dict()}`` before the
core handoff (backend/app/engine/engine_bridge.py), but ``backend/app/ws/telemetry.py`` fan-outs a
worker event to the socket only when its kind is in ``_TELEMETRY_EVENTS`` - and ``route_selected``
was not in the set, so the decision the engine already made never reached a live Studio or agent.
This probe pins the relay: the set carries the kind, and a hub's ``ingest`` of a ``route_selected``
event reaches ``broadcast_json`` with the route dict intact.

A mutant proves the pin bites: the same module executed from a copy whose ``route_selected`` entry
is removed must NOT fan the event out (the pre-Z-728 behaviour, RED).

Run (CPU only; needs the backend venv - telemetry imports app.engine.preview, which imports numpy):

    python tools/ops/probe_z728_route_selected_ws.py [--file PATH]

Exit 0 only when the relay holds and the mutant goes red.
"""
from __future__ import annotations

import argparse
import asyncio
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend"))   # app.* imports (app.config, app.engine.preview)

EVENT = {"event": "route_selected", "job_id": "zz_728", "route": {"mode": "hybrid", "family": "h3_fl2va"}}
ENTRY = '    "route_selected",\n'


def load_module(path: Path, name: str):
    mod = types.ModuleType(name)
    mod.__package__ = "app.ws"
    mod.__file__ = str(path)
    sys.modules[name] = mod
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), mod.__dict__)
    return mod


async def relay_captures(mod) -> bool:
    hub = mod.TelemetryHub()
    seen: list[dict] = []

    async def capture(evt: dict) -> None:
        seen.append(evt)

    hub.broadcast_json = capture                                  # the socket stand-in: what the relay fans out, it lands here
    await hub.ingest(dict(EVENT))
    return bool(seen) and seen[0].get("event") == "route_selected" and seen[0].get("route") == EVENT["route"]


def main() -> int:
    parser = argparse.ArgumentParser(description="Z-728 route_selected telemetry relay probe (CPU only)")
    parser.add_argument("--file", default=str(Path(__file__).resolve().parents[2] / "backend" / "app" / "ws" / "telemetry.py"))
    args = parser.parse_args()
    path = Path(args.file).resolve()
    src = path.read_text(encoding="utf-8")
    rows: list[tuple[str, bool, str]] = []

    def holds(name: str, ok: bool, detail: str = "") -> None:
        rows.append((name, bool(ok), detail))
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"   ({detail})" if detail and not ok else ""))

    if ENTRY not in src and '"route_selected"' not in src:
        holds("the set carries route_selected", False, f"{path.name} has no route_selected entry: this is the red-before reading")
        print(f"\n{sum(1 for _, ok, _ in rows if ok)} PASS / {sum(1 for _, ok, _ in rows if not ok)} FAIL; 0 of 0 mutants killed")
        print("[VERDICT: RED]")
        return 1

    mod = load_module(path, "app.ws._tel_under_test")
    holds("the set carries route_selected", "route_selected" in getattr(mod, "_TELEMETRY_EVENTS", frozenset()))
    holds("ingest fans a route_selected event out to the socket", asyncio.run(relay_captures(mod)),
          "broadcast_json was not called with the route dict")

    # mutant: the entry removed -> the pre-Z-728 silence, which must read RED
    import tempfile
    assert src.count(ENTRY) == 1, f"mutant anchor found {src.count(ENTRY)} times, not once"
    with tempfile.TemporaryDirectory(prefix="probe_z728_", dir=str(Path(__file__).resolve().parents[2] / "Temp")
                                     if (Path(__file__).resolve().parents[2] / "Temp").is_dir() else None) as tmp:
        mutant = Path(tmp) / "telemetry_no_z728.py"
        mutant.write_text(src.replace(ENTRY, "", 1), encoding="utf-8")
        mmod = load_module(mutant, "app.ws._tel_mut_no_z728")
        try:
            fanned = asyncio.run(relay_captures(mmod))
        except Exception as exc:
            holds("mutant [route_selected removed]: the event no longer fans out", False, f"{type(exc).__name__}: {exc}")
        else:
            holds("mutant [route_selected removed]: the event no longer fans out", not fanned,
                  "still fanned out - the probe cannot tell the fix from the defect")

    ok = all(r for _, r, _ in rows)
    passed = sum(1 for _, r, _ in rows if r)
    mutants_red = sum(1 for n, r, _ in rows if n.startswith("mutant") and r)
    print(f"\n{passed} PASS / {len(rows) - passed} FAIL; {mutants_red} of 1 mutants red")
    print(f"{passed} of {len(rows)} checks hold")
    print("[VERDICT: GREEN]" if ok else "[VERDICT: RED]")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

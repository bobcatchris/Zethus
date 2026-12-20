"""Z-272 probe: a geometry the core will refuse is settled before the pre-stage encode runs.

The core's job validators refuse a size AFTER the worker has spent 28-33 s encoding text
(native/core/src/ipc_engine.cpp L451-452: the two-stage LTX job needs nonzero multiples of 64;
L542-549: an H3 job needs an even latent grid on its 16 px size_snap, i.e. multiples of 32).
`dispatch_generate` now applies the family's rule - round up to `CORE_SIZE_SNAP[family]` - to
the job BEFORE `hybrid_prestage`, and the result carries `geometry` saying what was asked and
what is served.

Proves, torch-free and card-free:
  A. the rule itself: LTX 832x480 -> 832x512 (64), H3 848x480 -> 864x480 (32), a size already
     on the grid unchanged, an unreadable size left to the core
  B. a hybrid job: the pre-stage receives the SERVED size (the snap precedes the encode) and
     the result's geometry record names requested/served/multiple/snapped
  C. a native job: the core client receives the served size, and the record is on the result
  D. a worker-route job: no geometry record (the legacy engine's own size_snap applies) and
     the requested size untouched
  E. every family on a promoted native/hybrid route is in CORE_SIZE_SNAP (a new route cannot
     silently skip the rule), and the core source still carries the two laws the table mirrors
  F. the stamping helper: None on a legacy result, the record on a core one, non-dict untouched
  G. the family catalogue publishes the same grid the dispatch applies (`geometry_multiple`,
     Z-273's publish half): present on every row, equal to CORE_SIZE_SNAP, None where there is
     no rule, and round-tripped through a real dispatch on an off-grid size

Run:  python tools/ops/probe_core_geometry.py
      python tools/ops/probe_core_geometry.py --no-receipt   (verdict only; writes nothing)
"""
from __future__ import annotations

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

results: list[dict] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return ok


class _Decision:
    def __init__(self, mode: str, components=()):
        self.mode = mode
        self.reason = "probe: forced route"
        self.hybrid_components = tuple(components)

    def as_dict(self) -> dict:
        return {"mode": self.mode, "reason": self.reason,
                "hybrid_components": list(self.hybrid_components)}


class _FakeClient:
    def __init__(self, seen: list):
        self.seen = seen

    def run_generate(self, job, emit=None, cancel_flag=None, resident_budget_mb=None):
        self.seen.append(dict(job))
        return {"family": "probe", "execution_mode": "native"}

    def close(self):
        pass


class _FakeFactory:
    seen: list = []

    @classmethod
    def connect(cls):
        return _FakeClient(cls.seen)


def section_rule() -> None:
    """A. the geometry rule itself."""
    from app.engine import engine_bridge as eb

    ltx = eb.core_geometry("832x480", 64)
    check("LTX (64): 832x480 is served as 832x512 and says it was snapped",
          ltx == {"requested": "832x480", "served": "832x512", "multiple": 64, "snapped": True},
          json.dumps(ltx))
    on_grid = eb.core_geometry("832x512", 64)
    check("a size already on the 64 grid is served unchanged",
          on_grid["served"] == "832x512" and on_grid["snapped"] is False, json.dumps(on_grid))
    h3 = eb.core_geometry("848x480", 32)
    check("H3 (32): 848x480 is served as 864x480",
          h3["served"] == "864x480" and h3["snapped"] is True and h3["multiple"] == 32,
          json.dumps(h3))
    unreadable = eb.core_geometry("720p", 64)
    check("an unreadable size is left as written for the core to refuse (not a second validator)",
          unreadable["served"] == "720p" and unreadable["snapped"] is False, json.dumps(unreadable))


def _dispatch(eb, family, mode, resolution, components=()):
    """Run _dispatch_generate once with the route and the client faked; return what happened."""
    real_route, real_prestage = eb.route_for, eb.hybrid_prestage
    from app.engine import ipc as engine_ipc
    real_client = engine_ipc.ZethusCoreClient
    staged_seen: list[dict] = []

    def fake_prestage(job, **kwargs):
        staged_seen.append(dict(job))
        return {"hybrid_components": list(components) or ["text_encoder"],
                "staging": {"dir": "probe"}, "flush": {}}

    eb.route_for = lambda *a, **k: _Decision(mode, components)
    eb.hybrid_prestage = fake_prestage
    _FakeFactory.seen = []
    engine_ipc.ZethusCoreClient = _FakeFactory
    job = {"job_id": f"probe_{family}_{mode}", "model_id": _MODEL_IDS[family],
           "prompt": "p", "resolution": resolution, "steps": 2}
    from app.engine.ipc.protocol import NativeCoreUnavailable
    ended = ""
    try:
        result = eb._dispatch_generate(job, emit=lambda e: None,
                                       core_capabilities={f"model.{family}": "e2e_verified"})
    except NativeCoreUnavailable as exc:
        # the core is the only executor: a decision it cannot take ends the job inside the dispatch, by the route's own reason
        result = None
        ended = str(exc)
    finally:
        eb.route_for, eb.hybrid_prestage = real_route, real_prestage
        engine_ipc.ZethusCoreClient = real_client
    return {"job": job, "result": result, "staged": staged_seen, "client": _FakeFactory.seen, "ended": ended}


_MODEL_IDS = {
    "ltx25_distilled": "ltx-2.5-22b-distilled_diffusion_model_int8_convrot",
    "ltx25_uncensored": "ltx25_uncensored_v1.1-Q6_K",
    "h3_fl2va": "minimax-h3-fl2va_int8_convrot",
    "h3_fasth3_omni": "fasth3_omni",
}


def section_dispatch() -> None:
    """B, C, D: the snap precedes the pre-stage on every core-served route; legacy untouched."""
    from app.engine import engine_bridge as eb

    hybrid = _dispatch(eb, "ltx25_distilled", "hybrid", "832x480", ("text_encoder",))
    check("B. hybrid LTX: the pre-stage receives the served 832x512, not the asked 832x480",
          [j.get("resolution") for j in hybrid["staged"]] == ["832x512"],
          json.dumps([j.get("resolution") for j in hybrid["staged"]]))
    check("B2. hybrid LTX: the result names requested, served, multiple and that it snapped",
          (hybrid["result"] or {}).get("geometry") == {"requested": "832x480", "served": "832x512",
                                                       "multiple": 64, "snapped": True},
          json.dumps((hybrid["result"] or {}).get("geometry")))

    native = _dispatch(eb, "h3_fl2va", "native", "848x480")
    check("C. native H3: the core client receives the served 864x480",
          [j.get("resolution") for j in native["client"]] == ["864x480"],
          json.dumps([j.get("resolution") for j in native["client"]]))
    check("C2. native H3: the result carries the 32-multiple geometry record",
          (native["result"] or {}).get("geometry") == {"requested": "848x480", "served": "864x480",
                                                       "multiple": 32, "snapped": True},
          json.dumps((native["result"] or {}).get("geometry")))

    legacy = _dispatch(eb, "ltx25_distilled", "legacy", "832x480")
    check("D. legacy route: the job ends at the dispatch by the route's reason, no geometry record, the size untouched",
          legacy["result"] is None and legacy["ended"] == "probe: forced route" and "_geometry" not in legacy["job"]
          and legacy["job"].get("resolution") == "832x480" and not legacy["staged"],
          json.dumps({"result": legacy["result"], "resolution": legacy["job"].get("resolution")}))

    plain = _dispatch(eb, "ltx25_distilled", "native", "832x512")
    check("no snap needed: the record says snapped False and the size is unchanged",
          (plain["result"] or {}).get("geometry", {}).get("snapped") is False
          and plain["client"][0].get("resolution") == "832x512",
          json.dumps((plain["result"] or {}).get("geometry")))


def section_coverage() -> None:
    """E. the table covers every core-served family, and the core source still says why."""
    from app.engine import engine_bridge as eb
    from app.engine.ipc import routing

    manifest = routing.load_manifest()
    families = sorted({r["family"] for r in manifest.get("routes", [])
                       if r.get("mode") in ("native", "hybrid")})
    missing = [f for f in families if f not in eb.CORE_SIZE_SNAP]
    check("E. every family on a promoted native/hybrid route has a core size rule",
          not missing, f"routes {families}; missing {missing}")
    core = (ROOT / "native" / "core" / "src" / "ipc_engine.cpp").read_text(encoding="utf-8")
    check("E2. the core source still carries the two laws the table mirrors",
          "width % 64 != 0 || spec.height % 64 != 0" in core
          and "grid_w % 2 != 0 || grid_h % 2 != 0" in core and "size_snap" in core,
          "the 64 rule and the even-latent-grid rule are in ipc_engine.cpp")


def section_stamp() -> None:
    """F. the stamping helper."""
    from app.engine import engine_bridge as eb

    record = {"requested": "832x480", "served": "832x512", "multiple": 64, "snapped": True}
    check("F. stamp_geometry_record puts the job's record on the result",
          eb.stamp_geometry_record({}, {"_geometry": record}).get("geometry") is record, "")
    check("...and a worker-route job stamps None (present, not absent)",
          eb.stamp_geometry_record({}, {}).get("geometry", "missing") is None, "")
    check("...a non-dict result is untouched",
          eb.stamp_geometry_record(None, {"_geometry": record}) is None, "")


def section_catalog() -> None:
    """G. the family row publishes the core grid the dispatch applies (Z-273's publish half)."""
    from app.engine import engine_bridge as eb

    rows = {row["family"]: row for row in eb.family_catalog()}
    absent = sorted(k for k, r in rows.items() if "geometry_multiple" not in r)
    check("G. every family row publishes geometry_multiple (present, an int or None)",
          not absent, f"{len(rows)} rows; absent {absent}")
    # the table and the row must not be able to drift apart: this is what makes the published
    # number one source of truth instead of a copy that happened to agree on landing day
    wrong = {k: rows[k]["geometry_multiple"] for k in eb.CORE_SIZE_SNAP
             if k in rows and rows[k]["geometry_multiple"] != eb.CORE_SIZE_SNAP[k]}
    check("G2. the published multiple equals the gateway's own table, family by family",
          not wrong, f"table {eb.CORE_SIZE_SNAP}; disagreeing {wrong}")
    invented = sorted(f for f, r in rows.items()
                      if f not in eb.CORE_SIZE_SNAP and r["geometry_multiple"] is not None)
    check("G3. a family the gateway has no core rule for publishes None, not a guess",
          not invented, f"claimed a grid with no table entry: {invented}")
    # and the number must be the one the dispatch APPLIES: drive a deliberately off-grid size
    # through the real seam and read back the multiple it recorded on the result
    recorded = {}
    for family in sorted(eb.CORE_SIZE_SNAP):
        if family not in rows:
            continue
        out = _dispatch(eb, family, "native", "830x470")
        recorded[family] = ((out["result"] or {}).get("geometry") or {}).get("multiple")
    drifted = {f: {"published": rows[f]["geometry_multiple"], "dispatch": m}
               for f, m in recorded.items() if rows[f]["geometry_multiple"] != m}
    check("G4. the published multiple is the one the dispatch records for an off-grid size",
          not drifted, json.dumps(drifted or recorded))


def main() -> int:
    started = time.time()
    section_rule()
    section_dispatch()
    section_coverage()
    section_stamp()
    section_catalog()
    failed = [r for r in results if not r["pass"]]
    if "--no-receipt" in sys.argv:
        # the sweep and stage 16 run this probe for its verdict only: nothing is written under outputs/receipts
        print(f"\n{len(results) - len(failed)}/{len(results)} checks PASS -> --no-receipt (no receipt written)")
        return 1 if failed else 0
    receipts = ROOT / "outputs" / "receipts"
    receipts.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    receipt = receipts / f"{stamp}_core_geometry.json"
    receipt.write_text(json.dumps({
        "task": "Z-272 core geometry before the pre-stage", "agent": "ZCode-1: Agent-Bridge",
        "verdict": "PASS" if not failed else "FAIL",
        "checks": len(results), "failed": len(failed),
        "duration_s": round(time.time() - started, 2), "results": results}, indent=2),
        encoding="utf-8")
    print(f"\n{len(results) - len(failed)}/{len(results)} checks PASS -> receipt {receipt.name}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

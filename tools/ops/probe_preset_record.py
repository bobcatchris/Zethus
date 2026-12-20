"""Z-248 probe: the gateway's preset expansion is recorded on the result, on both routes.

Proves, torch-free (AGENTS.md rule 3 - no GPU, no core, no store needed):

  A. the record's values, from the recipe and the request alone: fast with the request silent
     (4 steps, cfg 1.0, the Lightning 1022 pair in recipe order), fast with the request's own
     steps/cfg (the recipe must not overrule them: steps/cfg None on the record and named in
     the notes), quality (the family's empty recipe: applied false, nothing added), and the
     refusals - unknown preset and a family with no fast recipe - naming the published presets
  B. the dispatch seams: the legacy route keeps the request's own steps/cfg, records the
     expansion on the job and attaches the recipe's adapters AHEAD of the user's; the native
     route stamps the same record on the result the receipt reads (a scripted client, no core)
  C. `stamp_preset_record` puts `preset` on a dict result (None when the request carried no
     preset word) and leaves a non-dict result untouched
  D. the gateway's own modules (app.main, app.ws, app.engine.engine_bridge) stay torch-free, read in a fresh interpreter

The dispatch checks drive `_dispatch_generate` (the routing seam) rather than the
`dispatch_generate` wrapper: the wrapper's janitor and staging release are Z-241's surface and
already probed, and calling it here would sweep the machine's real `Temp/ipc_staging`.

Run:  python tools/ops/probe_preset_record.py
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


class _Decision:
    """The route decision `_dispatch_generate` reads: mode, components, the emitted dict."""

    def __init__(self, mode: str, reason: str):
        self.mode = mode
        self.reason = reason
        self.hybrid_components = ()

    def as_dict(self) -> dict:
        return {"mode": self.mode, "reason": self.reason,
                "hybrid_components": list(self.hybrid_components)}


class _FakeClient:
    """A core client that answers one native job without a process: it records the job dict
    the gateway handed it and returns the result shape the core returns."""

    def __init__(self):
        self.jobs: list[dict] = []

    def run_generate(self, job, emit=None, cancel_flag=None, resident_budget_mb=None):
        self.jobs.append(dict(job))
        if emit is not None:
            emit({"event": "job_completed", "job_id": job.get("job_id"),
                  "result": {"family": "wan22", "execution_mode": "native"}})
        return {"family": "wan22", "execution_mode": "native", "steps": int(job.get("steps") or 0)}

    def close(self):
        pass


class _FakeClientFactory:
    @staticmethod
    def connect():
        return _FakeClient()


def _fake_resolver(entries):
    """The dispatch's resolve_loras without the store: name/strength kept, a stand-in path.
    The record names the adapter, not the file, and this probe has no 1.3 GB pair to read."""
    resolved = []
    for entry in entries or []:
        entry = entry or {}
        name = str(entry.get("name") or entry.get("id") or "")
        resolved.append({"name": name,
                         "strength": float(entry.get("strength", entry.get("weight", 0.0))),
                         "path": f"<store>/{name}"})
    return resolved


LABEL = "Z-248 preset record"


def section_recipe() -> None:
    """A. the record is built from the recipe and the request's own opinions."""
    from app.engine import studio_presets as sp

    pair = [{"name": entry["name"], "strength": entry["strength"]}
            for entry in sp.FAMILY_PRESETS["wan22"]["fast"]["loras"]]
    expansion = sp.expand_preset("wan22", "fast", {"steps": None, "cfg": None})
    record = sp.expansion_record("fast", expansion, pair)
    check("fast, request silent: the record names the preset, applied, 4 steps, cfg 1.0 and the pair in recipe order",
          record["name"] == "fast" and record["applied"] is True
          and record["steps"] == 4 and record["cfg"] == 1.0 and record["loras"] == pair,
          json.dumps(record))
    check("...and its notes say what the recipe set, not what it did not",
          len(record["notes"]) == 3 and "steps 4" in record["notes"][0]
          and "cfg 1.0" in record["notes"][1] and "2 adapters attached" in record["notes"][2],
          json.dumps(record["notes"]))

    # without the dispatch's resolved set the recipe's plain entries are named, never invented
    bare = sp.expansion_record("fast", expansion)
    check("without a resolved set the record names the recipe's entries, not none",
          bare["loras"] == pair and bare["applied"] is True, json.dumps(bare["loras"]))

    opinion = sp.expand_preset("wan22", "fast", {"steps": 12, "cfg": 3.5})
    kept = sp.expansion_record("fast", opinion)
    check("the request's own steps/cfg are never overruled: both None on the record and named in the notes",
          kept["steps"] is None and kept["cfg"] is None and kept["applied"] is True
          and len(kept["loras"]) == 2
          and any("12 kept" in note for note in kept["notes"])
          and any("3.5 kept" in note for note in kept["notes"]),
          json.dumps({"steps": kept["steps"], "cfg": kept["cfg"], "notes": kept["notes"]}))
    half = sp.expansion_record("fast", sp.expand_preset("wan22", "fast", {"steps": 12, "cfg": None}))
    check("one opinion kept and the other set: steps None, cfg 1.0",
          half["steps"] is None and half["cfg"] == 1.0, json.dumps({"steps": half["steps"], "cfg": half["cfg"]}))

    quality = sp.expansion_record("quality", sp.expand_preset("wan22", "quality", {"steps": None}))
    check("quality is recorded as the empty recipe that applies nothing",
          quality == {"name": "quality", "applied": False, "notes": [],
                      "loras": [], "steps": None, "cfg": None}, json.dumps(quality))

    def refusal(family: str, preset: str) -> str:
        try:
            sp.expand_preset(family, preset, {"steps": None, "cfg": None})
            return ""
        except ValueError as exc:
            return str(exc)

    unknown = refusal("wan22", "turbo")
    no_recipe = refusal("ltx25_distilled", "fast")
    check("an unknown preset is refused with the published names",
          "unknown preset" in unknown and "published: fast, quality" in unknown, unknown)
    check("fast on a family with no recipe is refused with the published names",
          "no fast recipe" in no_recipe and "published: quality" in no_recipe, no_recipe)


def section_dispatch() -> None:
    """B. the two routes: the job carries the record, the legacy keeps the request's values,
    the native result carries it."""
    from app.engine import engine_bridge, ipc as engine_ipc, studio_presets

    real_resolve = engine_bridge.resolve_loras
    real_route = engine_bridge.route_for
    real_client = engine_ipc.ZethusCoreClient
    user_lora = {"id": "user_adapter", "weight": 0.7}
    try:
        engine_bridge.resolve_loras = _fake_resolver
        engine_bridge.route_for = lambda *a, **kw: _Decision("legacy", "probe: forced legacy")
        job = {"job_id": "z248_legacy", "model_id": "wan2.2_image2video_14B_high",
               "prompt": "p", "resolution": "832x480", "steps": None, "cfg": None,
               "preset": "fast", "loras": [user_lora]}
        events: list[dict] = []
        from app.engine.ipc.protocol import NativeCoreUnavailable
        try:
            engine_bridge._dispatch_generate(job, emit=events.append,
                                             core_capabilities={"model.wan22": "e2e_verified"})
            ended = ""
        except NativeCoreUnavailable as exc:
            ended = str(exc)
        record = job.get("_preset_record") or {}
        check("legacy route ends the job at the dispatch by the route's reason (nothing else runs it) and still records the expansion on the job",
              ended == "probe: forced legacy" and record.get("name") == "fast" and record.get("steps") == 4
              and record.get("cfg") == 1.0,
              f"{ended!r} {json.dumps(record)}")
        check("...the recipe's values reach the job (steps 4, cfg 1.0)",
              job.get("steps") == 4 and job.get("cfg") == 1.0,
              json.dumps({"steps": job.get("steps"), "cfg": job.get("cfg")}))
        attached = job.get("_attached_loras") or []
        check("...the recipe's pair attaches AHEAD of the user's adapter, and the record names only the recipe's",
              [entry.get("name") for entry in attached]
              == [entry["name"] for entry in record.get("loras") or []] + ["user_adapter"]
              and [entry.get("strength") for entry in attached] == [1.0, 1.0, 0.7]
              and [entry.get("strength") for entry in record.get("loras") or []] == [1.0, 1.0],
              json.dumps([entry.get("name") for entry in attached]))
        # the Z-187 slists fix reads this same set: the Studio spells an adapter {id, weight},
        # so the merge must have been normalised or the parse raises KeyError('strength') on
        # the user's own adapter (the shape of Z-247's control job)
        from shared.utils.loras_mutipliers import parse_loras_multipliers
        multipliers = studio_presets.loras_multipliers_string(attached)
        _nums, slists, _error = parse_loras_multipliers(multipliers, len(attached), 4,
                                                        nb_phases=2, model_switch_phase=1)
        check("...and the wan22 schedules parse that validated set, the user's {id,weight} adapter included",
              not _error and slists.get("phase1") == [1.0, 1.0, 0.7],
              f"{multipliers!r} error={_error!r} phase1={slists.get('phase1')}")

        engine_bridge.route_for = lambda *a, **kw: _Decision("native", "probe: forced native")
        engine_ipc.ZethusCoreClient = _FakeClientFactory
        native_job = {"job_id": "z248_native", "model_id": "wan2.2_image2video_14B_high",
                      "prompt": "p", "resolution": "832x480", "steps": None, "cfg": None,
                      "preset": "fast"}
        events.clear()
        native = engine_bridge._dispatch_generate(native_job, emit=events.append,
                                                  core_capabilities={"model.wan22": "e2e_verified"})
        native_record = (native or {}).get("preset") or {}
        check("native route: the result carries the same record the receipt reads",
              isinstance(native, dict) and native_record.get("name") == "fast"
              and native_record.get("steps") == 4 and native_record.get("cfg") == 1.0
              and [entry["name"] for entry in native_record.get("loras") or []]
              == [entry["name"] for entry in record.get("loras") or []],
              json.dumps(native_record))
        check("...the core was handed the recipe's steps and cfg",
              (native_job.get("steps"), native_job.get("cfg")) == (4, 1.0),
              json.dumps({"steps": native_job.get("steps"), "cfg": native_job.get("cfg")}))

        # a request with no preset word: no expansion, no record, and no invented choice
        engine_bridge.route_for = lambda *a, **kw: _Decision("native", "probe: forced native")
        plain = {"job_id": "z248_plain", "model_id": "wan2.2_image2video_14B_high",
                 "prompt": "p", "resolution": "832x480", "steps": 7, "cfg": 4.0}
        events.clear()
        plain_result = engine_bridge._dispatch_generate(plain, emit=events.append,
                                                        core_capabilities={"model.wan22": "e2e_verified"})
        check("no preset word: the result says preset is None and the job is left alone",
              "_preset_record" not in plain and isinstance(plain_result, dict)
              and plain_result.get("preset") is None
              and (plain.get("steps"), plain.get("cfg")) == (7, 4.0),
              json.dumps({"preset": (plain_result or {}).get("preset"),
                          "steps": plain.get("steps"), "cfg": plain.get("cfg")}))
    finally:
        engine_bridge.resolve_loras = real_resolve
        engine_bridge.route_for = real_route
        engine_ipc.ZethusCoreClient = real_client
        engine_bridge.set_pending_loras([])


def section_stamp() -> None:
    """C. the one stamping seam both routes cross."""
    from app.engine import engine_bridge

    record = {"name": "fast", "applied": True, "notes": [], "loras": [], "steps": 4, "cfg": 1.0}
    result = engine_bridge.stamp_preset_record({"execution_mode": "legacy"}, {"_preset_record": record})
    check("stamp_preset_record puts the job's record on the result",
          result.get("preset") is record, json.dumps(result)[:120])
    check("...a job with no record stamps None (present, not absent)",
          engine_bridge.stamp_preset_record({}, {}).get("preset", "missing") is None, "")
    check("...a non-dict result is returned untouched",
          engine_bridge.stamp_preset_record(None, {"_preset_record": record}) is None, "")
    check("...and the original result object is the one returned",
          engine_bridge.stamp_preset_record(result, {}) is result, "")


def section_torch_free() -> None:
    """D. the gateway's own modules stay torch-free, read in a fresh interpreter (Argon msg-545).

    The dispatch checks above drive the worker's own _dispatch_generate, which imports torch by design, so this
    process's sys.modules cannot answer the wall question: the gateway modules are imported in a clean interpreter
    and their sys.modules is read there."""
    import subprocess
    code = (
        "import sys, json\n"
        "import app.main, app.ws, app.engine.engine_bridge\n"
        "print(json.dumps(sorted(m for m in sys.modules if m == 'torch' or m.startswith('torch.'))))\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(BACKEND), capture_output=True, text=True, timeout=900)
    loaded: list[str] = []
    if proc.returncode == 0 and proc.stdout.strip():
        loaded = json.loads(proc.stdout.strip().splitlines()[-1])
    detail = f"exit {proc.returncode}, torch modules {','.join(loaded[:4]) or 'none'}"
    if proc.returncode:
        detail += f", stderr {proc.stderr.strip()[-200:]}"
    check("the gateway's modules (app.main, app.ws, app.engine.engine_bridge) import torch-free in a fresh interpreter",
          proc.returncode == 0 and not loaded, detail)


def main() -> int:
    started = time.time()
    section_recipe()
    section_dispatch()
    section_stamp()
    section_torch_free()
    failed = [r for r in results if not r["pass"]]
    receipts = ROOT / "outputs" / "receipts"
    receipts.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    receipt = receipts / f"{stamp}_preset_record.json"
    receipt.write_text(json.dumps({
        "task": LABEL, "agent": "ZCode-1: Agent-Bridge",
        "verdict": "PASS" if not failed else "FAIL",
        "checks": len(results), "failed": len(failed),
        "duration_s": round(time.time() - started, 2), "results": results}, indent=2),
        encoding="utf-8")
    print(f"\n{len(results) - len(failed)}/{len(results)} checks PASS -> receipt {receipt.name}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

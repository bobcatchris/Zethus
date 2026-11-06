"""Z-184 contract probe (OpenCode, Lead QA): what the Studio displays for "no opinion" is what each route runs.

CPU only, no GPU, no lease. The implementers' probes (probe_family_catalog, probe_attention_telemetry_ui)
prove the catalogue agrees with FAMILY_SPECS and that the right lines exist. This one proves the claim Z-184
exists for (plan 6.2 / D5): the number `GET /api/v1/families` publishes is the number a route actually runs when
the request says "no opinion" (steps / cfg omitted, null or 0), and those three spellings are one request.

  A. the gateway - omitted / null / 0 / a real number validate, and the job `generate()` hands the worker
     carries them unchanged (the real route function, stubbed state)
  B. the Python route - the engine's OWN resolution expressions (read out of engine_bridge.py and executed,
     not re-implemented) fed null / 0 / nothing, for every family, equal the catalogue's steps and cfg
  C. the native route - the REAL `_generate_spec` and the real wire codec turn null, 0 and nothing into the same
     bytes (steps 0, no cfg) and a real override into exactly that number; for every native manifest the
     catalogue's steps is the locked schedule's step count the core runs on 0, its cfg is the guide the core
     accepts, its shift / solver are the manifest's
  D. the catalogue as served - JSON-clean, torch-free (rule 3), steps / cfg / attention on every family
  E. observations (never failures): input the two routes treat differently, so the gap is on record

Run:  python tools/ops/probe_nullable_contract.py
Exit: 0 pass; 1 fail. Receipt: outputs/receipts/<stamp>_nullable_contract.json (the tree it judged is in it).
The probe judges the tree it lives in; to judge a commit rather than a shared working tree, run the copy
inside a `git archive` of that commit.
"""
from __future__ import annotations

import asyncio
import json
import queue
import re
import subprocess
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
RESULTS: list[dict] = []
NOTES: list[dict] = []

# the files this probe reads: a dirty one is somebody's in-flight edit, and the receipt says so
READS = [
    "backend/app/main.py",
    "backend/app/engine/engine_bridge.py",
    "backend/app/engine/ipc/native_client.py",
    "backend/app/engine/ipc/messages.py",
    "backend/app/engine/ipc/wire.py",
    "native/core/src/ipc_engine.cpp",
    "native/core/include/zethus/core/ipc/engine.hpp",
    "native/manifests",
]


def check(name: str, ok: bool, detail: str = "") -> bool:
    RESULTS.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return bool(ok)


def note(name: str, detail: str) -> None:
    NOTES.append({"note": name, "detail": detail})
    print(f"[NOTE] {name} - {detail}", flush=True)


def tree_state() -> dict:
    snapshot = ROOT / ".rev"
    if snapshot.exists():
        return {"rev": snapshot.read_text(encoding="utf-8").strip(), "kind": "clean git-archive snapshot", "dirty": []}
    try:
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                             timeout=30).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", *READS], cwd=ROOT, capture_output=True,
                               text=True, timeout=30).stdout.splitlines()
        return {"rev": rev, "kind": "shared working tree", "dirty": [line.strip() for line in dirty]}
    except Exception as exc:                                   # noqa: BLE001 - a receipt field, not a gate
        return {"rev": "unknown", "kind": f"git unavailable ({type(exc).__name__})", "dirty": []}


class _State:
    """Just enough of the gateway's state for `generate()` to enqueue a job."""

    def __init__(self) -> None:
        self.active_job_id = None
        self.unloading = False
        self.cmd_q: queue.Queue = queue.Queue()

    async def ensure_worker(self) -> bool:
        return True


def enqueue(gw, req, *, pin_core: bool = True) -> dict:
    """Run the real `generate()` route and return the job dict it queued for the worker.

    Z-655: `generate()` reads the gateway's cached view of the host's native core (`_core_probe_now`). With a core alive the cache holds
    its capabilities and the route goes on to `state.hub`, which this stand-in state does not have, so the same probe read PASS on an idle
    host and an AttributeError beside a leg. The documented "no answer yet" value (`_UNKNOWN`) is no decision and no recycle, so the
    stand-in pins it: the probe judges the contract it is about, whatever the host is running. `pin_core=False` is the old shape."""
    saved = (gw.state, gw._runnable_entry, gw.check_conditioning, gw._core_probe_now)
    gw.state = _State()
    gw._runnable_entry = lambda _mid: {"engine_family": "wan22", "generation_kind": "video"}
    gw.check_conditioning = lambda _req, _entry: None
    if pin_core:
        gw._core_probe_now = lambda: gw._UNKNOWN
    try:
        asyncio.run(gw.generate(req))
        return gw.state.cmd_q.get_nowait()
    finally:
        gw.state, gw._runnable_entry, gw.check_conditioning, gw._core_probe_now = saved


def main() -> int:
    started = time.time()
    print("== Z-184 no-opinion contract probe (display == execution) ==")
    tree = tree_state()
    print(f"tree: {tree['rev']} ({tree['kind']})" + (f"  DIRTY in scope: {tree['dirty']}" if tree["dirty"] else ""))

    import app.main as gw
    from app.engine import engine_bridge as eb
    torch_after_import = "torch" in sys.modules
    catalogue = eb.family_catalog()
    torch_after_catalogue = "torch" in sys.modules
    cat = {row["family"]: row for row in catalogue}

    # --- A. the gateway ------------------------------------------------------------------------------------
    print("\n# A. the gateway")
    GR = gw.GenerateRequest
    omitted = GR(model_id="m", prompt="p")
    as_null = GR(model_id="m", prompt="p", steps=None, cfg=None)
    zero = GR(model_id="m", prompt="p", steps=0, cfg=0.0)
    real = GR(model_id="m", prompt="p", steps=12, cfg=3.5)
    check("A1 omitted steps/cfg stay None (the old 8 / 0.0 forced one recipe on every family)",
          omitted.steps is None and omitted.cfg is None, f"steps={omitted.steps} cfg={omitted.cfg}")
    check("A2 an explicit null is the same request as leaving the keys out",
          omitted.model_dump() == as_null.model_dump())
    studio_body = GR.model_validate_json('{"model_id":"m","steps":0,"cfg":0}')
    check("A3 the Studio's JSON (steps 0, cfg 0) validates and keeps the 0 - a spelling of no opinion, not an error",
          studio_body.steps == 0 and studio_body.cfg == 0.0, f"steps={studio_body.steps} cfg={studio_body.cfg}")
    check("A4 a real override round-trips exactly", real.steps == 12 and real.cfg == 3.5)

    job_omitted, job_null = enqueue(gw, omitted), enqueue(gw, as_null)
    job_zero, job_real = enqueue(gw, zero), enqueue(gw, real)
    check("A5 generate() hands the worker None for an omitted or null choice (the worker's `or` / `is not None` "
          "guards are the consumers)",
          all(j["steps"] is None and j["cfg"] is None for j in (job_omitted, job_null)),
          f"omitted=({job_omitted['steps']},{job_omitted['cfg']}) null=({job_null['steps']},{job_null['cfg']})")
    check("A6 generate() hands the worker 0 / 0.0 for the Studio's spelling, unchanged",
          job_zero["steps"] == 0 and job_zero["cfg"] == 0.0, f"({job_zero['steps']},{job_zero['cfg']})")
    check("A7 generate() hands the worker a real override unchanged",
          job_real["steps"] == 12 and job_real["cfg"] == 3.5, f"({job_real['steps']},{job_real['cfg']})")
    # Z-655: the same route with the gateway's cache poisoned to look like a live core (capabilities known, fresh for a day)
    poisoned = dict(gw._core_probe)
    gw._core_probe.update(caps={"live": True}, known=True, checked_at=time.monotonic() + 86400.0, refreshing=False)
    try:
        job_live = enqueue(gw, real)
        check("A8 the judged route does not depend on the host's cores: with a live core's capabilities cached it queues the same job",
              job_live["steps"] == 12 and job_live["cfg"] == 3.5, f"({job_live['steps']},{job_live['cfg']})")
        try:
            enqueue(gw, real, pin_core=False)
            unpinned = "queued"
        except AttributeError as exc:
            unpinned = f"AttributeError: {exc}"
        check("A9 the failure the pin removes is real: unpinned beside cached core capabilities the stand-in state has no hub",
              unpinned.startswith("AttributeError") and "hub" in unpinned, unpinned)
    finally:
        gw._core_probe.clear()
        gw._core_probe.update(poisoned)

    # --- B. the Python route: the engine's own expressions, executed ---------------------------------------
    print("\n# B. the Python route (engine_bridge's own resolution, executed)")
    source = Path(eb.__file__).read_text(encoding="utf-8")
    steps_exprs = re.findall(r'^\s*steps = (int\(job\.get\("steps"\).*)$', source, re.M)
    cfg_exprs = re.findall(r'^\s*guide_scale_val = (float\(job\.get\("cfg"\)\).*)$', source, re.M)
    found = check("B1 engine_bridge has exactly one steps resolution and one guidance resolution to execute",
                  len(steps_exprs) == 1 and len(cfg_exprs) == 1,
                  f"steps expressions={len(steps_exprs)} guidance expressions={len(cfg_exprs)} - "
                  "if the engine moved them, re-point this probe, do not delete it")
    if found:
        steps_expr, cfg_expr = steps_exprs[0].strip(), cfg_exprs[0].strip()

        def legacy(job: dict, family: str) -> tuple:
            spec = eb.FAMILY_SPECS[family]
            return (eval(steps_expr, {"job": job, "spec": spec}),                              # noqa: S307 - repo source
                    eval(cfg_expr, {"job": job, "defaults": spec["gen_defaults"]}))            # noqa: S307

        for index, (label, job) in enumerate((("null", {"steps": None, "cfg": None}),
                                              ("0", {"steps": 0, "cfg": 0.0}),
                                              ("omitted", {})), start=2):
            bad = []
            for family in eb.FAMILY_SPECS:
                published = cat[family]["defaults"]
                want = (published["steps"], published.get("cfg", 1.0))
                got = legacy(job, family)
                if got != want:
                    bad.append(f"{family}: runs {got}, catalogue publishes {want}")
            check(f"B{index} spelling {label}: every family runs the steps and guidance the catalogue publishes",
                  not bad, "; ".join(bad) or f"{len(eb.FAMILY_SPECS)} families agree")
        bad = [f"{family}: {legacy({'steps': 12, 'cfg': 3.5}, family)}"
               for family in eb.FAMILY_SPECS if legacy({"steps": 12, "cfg": 3.5}, family) != (12, 3.5)]
        check("B5 a real override beats the family's recipe on every family", not bad,
              "; ".join(bad) or f"{len(eb.FAMILY_SPECS)} families")

    # --- C. the native route: real spec builder, real codec, the core's own recipe -------------------------
    print("\n# C. the native route (the wire, and the core's recipe)")
    from app.engine.ipc import messages, native_client, wire
    Client = native_client.ZethusCoreClient

    def spec_for(job: dict) -> dict:
        base = {"model_id": "m", "prompt": "p", "seed": 7, "resolution": "1280x720", "denoising_strength": 1.0}
        return Client._generate_spec(Client.__new__(Client), {**base, **job})

    def encode(spec: dict):
        payload = wire.encode_message(messages.REGISTRY, "Command", {"generate": spec})
        return payload, wire.decode_message(messages.REGISTRY, "Command", payload)["generate"]

    spellings = {"null": {"steps": None, "cfg": None}, "0": {"steps": 0, "cfg": 0.0}, "omitted": {}}
    specs = {label: spec_for(job) for label, job in spellings.items()}
    check("C1 null, 0 and nothing all build a spec with steps 0 and no cfg key",
          all(s["steps"] == 0 and "cfg" not in s for s in specs.values()),
          "; ".join(f"{k}: steps={s['steps']} cfg={s.get('cfg', '(absent)')}" for k, s in specs.items()))
    encoded = {label: encode(s) for label, s in specs.items()}
    check("C2 the three spellings are the same bytes on the wire",
          encoded["null"][0] == encoded["0"][0] == encoded["omitted"][0],
          f"{len(encoded['null'][0])} bytes each" if encoded["null"][0] == encoded["0"][0] == encoded["omitted"][0]
          else "payloads differ")
    decoded = encoded["null"][1]
    check("C3 decoded by the same codec the core's contract is written against: steps 0 and no guidance set",
          decoded.get("steps", 0) == 0 and decoded.get("cfg", 0.0) == 0.0,
          f"steps={decoded.get('steps', '(absent)')} cfg={decoded.get('cfg', '(absent)')}")
    override_spec = spec_for({"steps": 12, "cfg": 3.5})
    override_bytes, override_decoded = encode(override_spec)
    check("C4 a real override reaches the wire as exactly those numbers",
          override_spec["steps"] == 12 and override_spec["cfg"] == 3.5
          and override_decoded.get("steps") == 12 and override_decoded.get("cfg") == 3.5,
          f"decoded steps={override_decoded.get('steps')} cfg={override_decoded.get('cfg')}")

    manifests = sorted((ROOT / "native" / "manifests").glob("*.json"))
    check("C5 the native manifests are present to judge", len(manifests) >= 4, f"{len(manifests)} manifests")
    for path in manifests:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        family = manifest["family"]
        row = cat.get(family)
        if not check(f"C6 {family}: the catalogue publishes the family the core serves", row is not None):
            continue
        published = row["defaults"]
        locked = len((manifest.get("sigmas") or {}).get("stage_1") or []) - 1
        check(f"C7 {family}: published steps ({published['steps']}) is the locked schedule's step count ({locked}) "
              "the core runs on steps 0", locked >= 1 and published["steps"] == locked)
        check(f"C8 {family}: published cfg ({published.get('cfg')}) is the guide the core accepts (0 or 1.0)",
              published.get("cfg") == 1.0)
        scheduler = str(manifest.get("scheduler", ""))
        solver = published.get("solver")
        knob_ok = (solver is not None and (solver == scheduler or solver in scheduler))
        if "shift" in manifest:
            knob_ok = knob_ok and float(manifest["shift"]) == published.get("shift")
        check(f"C9 {family}: published solver/shift ({solver}, {published.get('shift', '-')}) are the manifest's "
              f"({scheduler}, {manifest.get('shift', '-')})", knob_ok)

    engine_hpp = (ROOT / "native/core/include/zethus/core/ipc/engine.hpp").read_text(encoding="utf-8", errors="replace")
    cpp = (ROOT / "native/core/src/ipc_engine.cpp").read_text(encoding="utf-8", errors="replace")
    check("C10 the core's last-resort step count is 8 and only a family with no locked schedule can reach it",
          re.search(r"std::uint32_t default_steps\{8\};", engine_hpp) is not None)
    check("C11 an H3 job on steps 0 takes the manifest's locked schedule before the global default",
          "pjob.steps = spec.steps != 0 ? spec.steps : (schedule_steps != 0 ? schedule_steps : config_.default_steps);"
          in cpp)
    check("C12 both core routes accept cfg 0 or 1.0 and refuse anything else (the guide is fixed, 0 takes it)",
          cpp.count("spec.cfg != 0.0 && std::fabs(spec.cfg - 1.0) > 1e-9") >= 2,
          f"{cpp.count('spec.cfg != 0.0 && std::fabs(spec.cfg - 1.0) > 1e-9')} guards")
    check("C13 the core bounds cfg to 0..100 for every job", "cfg must be a number from 0 to 100" in cpp)

    # --- D. the catalogue as served ------------------------------------------------------------------------
    print("\n# D. the catalogue as served")
    check("D1 the catalogue is JSON-clean (it is served as JSON)", json.loads(json.dumps(catalogue)) == catalogue)
    check("D2 the gateway imports and serves the catalogue without linking torch (rule 3)",
          not torch_after_import and not torch_after_catalogue,
          f"torch loaded after import={torch_after_import} after catalogue={torch_after_catalogue}")
    problems = []
    for family, row in cat.items():
        d = row["defaults"]
        if not (isinstance(d.get("steps"), int) and d["steps"] > 0):
            problems.append(f"{family}: steps {d.get('steps')!r}")
        if not (isinstance(d.get("cfg"), (int, float)) and d["cfg"] > 0):
            problems.append(f"{family}: cfg {d.get('cfg')!r}")
        if not (isinstance(d.get("attention"), str) and d["attention"] and " " not in d["attention"]):
            problems.append(f"{family}: attention {d.get('attention')!r}")
        if not (row["steps"] == d.get("steps") == eb.FAMILY_SPECS[family]["steps"]):
            problems.append(f"{family}: steps differ (top {row['steps']}, defaults {d.get('steps')}, "
                            f"spec {eb.FAMILY_SPECS[family]['steps']})")
    check("D3 every family answers steps, cfg and attention, and the three step counts agree",
          not problems, "; ".join(problems) or f"{len(cat)} families")

    # --- E0 (Z-224): the door's bounds for frames / scratch_mb / denoising_strength --------
    import math
    bad = []
    for field, values, ok_values in (
            ("frames", (-1, 10**9, 2049), (None, 0, 1, 22, 2048)),
            ("scratch_mb", (-1, 10**9, 8193), (0, 512, 8192)),
            # the float bound is pinned from both sides at one representable step (QA's edge mutants of 2026-10-31: a lower
            # bound of -0.5 or -0.0001 and an upper bound of 1.0001 or 1.5 left the first version of this table green)
            ("denoising_strength", (-1.0, 10**9, math.nan, math.inf, -math.inf, -5e-324, math.nextafter(1.0, 2.0), 1.0001, -0.0001),
             (0.0, 5e-324, 0.5, math.nextafter(1.0, 0.0), 1.0))):
        for value in values:
            try:
                GR(model_id="m", prompt="p", **{field: value})
                bad.append(f"{field}={value!r} accepted")
            except Exception:                                          # noqa: BLE001
                pass
        for value in ok_values:
            try:
                GR(model_id="m", prompt="p", **{field: value})
            except Exception as exc:                                   # noqa: BLE001
                bad.append(f"{field}={value!r} refused ({exc})")
    check("E0 the door bounds frames (0-2048), scratch_mb (0-8192) and denoising_strength (0-1), NaN included",
          not bad, "; ".join(bad[:5]) or "every out-of-range value 422s, every in-range value passes")

    # --- E0b (Z-246, QA's half): the door's grammar for resolution, one step across every bound --------
    # The author's probe (probe_resolution_door) proves the grammar on its own strings; this table pins the
    # bounds themselves the way the E0 float table does - one representable step across each edge, so a bound
    # moved by one step (64->48, 4096->4112, step 16->8 or 32) cannot stay green.
    res_bad = []
    for value in ("720p", "abc", "1280x", "x720", "0x0", "-5x-5", "99999x99999", "83 2x480", "1e3x480",
                  "832,480", "", "  ", "832x480p", "0x480", "832x0", None,
                  "48x480", "832x48", "4112x480", "832x4112",
                  "65x480", "832x65", "80x481", "72x480", "832x72", "832x480x1", "832xx480", "832.0x480", "+832x480"):
        try:
            GR(model_id="m", prompt="p", resolution=value)
            res_bad.append(f"resolution={value!r} accepted")
        except Exception:                                          # noqa: BLE001
            pass
    for value, want in (("64x64", "64x64"), ("4096x4096", "4096x4096"), ("80x80", "80x80"),
                        ("832x480", "832x480"), ("1280X720", "1280x720"), (" 1280 x 720 ", "1280x720"),
                        ("1024x1024", "1024x1024"), ("064x064", "64x64")):
        try:
            got = GR(model_id="m", prompt="p", resolution=value).resolution
            if got != want:
                res_bad.append(f"resolution={value!r} normalised to {got!r}, want {want!r}")
        except Exception as exc:                                   # noqa: BLE001
            res_bad.append(f"resolution={value!r} refused ({exc})")
    # a repaint is sized by its base picture: the step is not imposed, the grammar and the bounds still are
    try:
        got = GR(model_id="m", prompt="p", resolution="1000x667", mask_png="data:,").resolution
        if got != "1000x667":
            res_bad.append(f"repaint 1000x667 normalised to {got!r}")
    except Exception as exc:                                       # noqa: BLE001
        res_bad.append(f"repaint 1000x667 refused ({exc})")
    for value in ("720p", "0x0", "4112x480", "48x480"):
        try:
            GR(model_id="m", prompt="p", resolution=value, mask_png="data:,")
            res_bad.append(f"repaint resolution={value!r} accepted")
        except Exception:                                          # noqa: BLE001
            pass
    try:
        GR(model_id="m", prompt="p", resolution="1000x667")
        res_bad.append("a plain generate at 1000x667 accepted (the step is real where the field sizes the job)")
    except Exception:                                              # noqa: BLE001
        pass
    check("E0b the door reads resolution under one grammar (WxH, 64..4096 a side, step 16; step not imposed on a repaint)",
          not res_bad, "; ".join(res_bad[:5]) or "every bound pinned one step across, on both sides")

    # --- E. observations: input the two routes treat differently -------------------------------------------
    print("\n# E. observations (on record, not failures)")
    try:
        GR(model_id="m", prompt="p", steps=-5, cfg=-1.0)
        gateway_accepts = True
    except Exception:                                                  # noqa: BLE001
        gateway_accepts = False
    if gateway_accepts and found:
        family = "wan22" if "wan22" in eb.FAMILY_SPECS else next(iter(eb.FAMILY_SPECS))
        legacy_steps, legacy_cfg = legacy({"steps": -5, "cfg": -1.0}, family)
        bad_spec = spec_for({"steps": -5, "cfg": -1.0})
        try:
            wire.encode_message(messages.REGISTRY, "Command", {"generate": bad_spec})
            native_steps = "encoded"
        except Exception as exc:                                       # noqa: BLE001
            native_steps = f"{type(exc).__name__}: {exc}"
        note("steps=-5 / cfg=-1 pass the gateway's validation and then diverge by route",
             f"Python route runs steps={legacy_steps} as given and reads cfg=-1 as the family's {legacy_cfg}; "
             f"native route builds spec steps={bad_spec['steps']} cfg={bad_spec.get('cfg')}, the wire codec raises "
             f"[{native_steps}] before any job exists, and a negative cfg alone is refused by the core "
             "(ipc_engine.cpp: 'cfg must be a number from 0 to 100'). A `ge=0` on steps and `ge=0, le=100` on cfg "
             "in GenerateRequest would make both routes refuse the same input at the door with a 422.")
    else:
        check("E1 negative steps/cfg are refused at the gateway", not gateway_accepts,
              "GenerateRequest raised" if not gateway_accepts else "")

    # --- summary + receipt ---------------------------------------------------------------------------------
    failed = [r for r in RESULTS if not r["pass"]]
    print(f"\n{len(RESULTS) - len(failed)} passed, {len(failed)} failed, {len(NOTES)} observation(s)")
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    receipt = {
        "probe": "probe_nullable_contract", "ticket": "Z-184", "verdict": "PASS" if not failed else "FAIL",
        "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(started)),
        "seconds": round(time.time() - started, 2), "tree": tree,
        "passed": len(RESULTS) - len(failed), "failed": len(failed),
        "results": RESULTS, "observations": NOTES,
    }
    (RECEIPTS / f"{stamp}_nullable_contract.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"receipt: {RECEIPTS / (stamp + '_nullable_contract.json')}")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())

"""Probe (Z-654, the steps echo): a legacy job's result reports the steps the family RAN, not the steps the request asked for.

Before: ``EngineWorker._real_generate_job`` wrote ``"steps": int(job.get("steps") or 0)``. A request of 0 (the family's own default)
read back as 0, and a family that resolves its own count (``steps = int(job.get("steps") or spec["steps"])`` in
``engine_bridge._generate_family``) never reached the result. Now ``_with_raw_steps`` puts that resolved count on the render result
(``result["steps"] = steps``), and the worker prefers it, with the request as the fallback for a render result that carries no count.

What this proves (CPU, no torch, no card, nothing started: the bridge's ``generate``, its feature report and the exporter are stand-ins;
the worker's own return literal runs unchanged):
  A  request steps 0, the family resolved 8: the result says 8
  B  request steps 12, the family ran 12: the result says 12
  C  request steps 12, the family ran 8: the result says 8, what ran, not what was asked
  D  a render result that carries no count (an engine that does not echo): the request (6) is the fallback; with neither, 0
  E  source pins: the count is derived in ``_generate_family`` before ``_with_raw_steps`` is defined, ``_with_raw_steps`` carries it
     as ``result["steps"] = steps`` before it returns, and the worker literal reads the bridge's count first
  F  mutants turn it red: the worker reads the request first (C red), the worker drops the bridge count (A red), and the bridge's
     echo line removed (E2 red)

Run with ``backend\\.venv\\Scripts\\python.exe tools\\ops\\probe_z654_steps_echo.py`` from a checkout that has the venv.
"""
import sys
import threading
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT))
try:
    sys.stdout.reconfigure(errors="backslashreplace")
except Exception:
    pass

from app.engine import engine_bridge as eb                        # noqa: E402
from app.engine import exporter as exporter_mod                   # noqa: E402
from app.engine import worker as worker_mod                       # noqa: E402

FAMILY = "wan22"
WORKER_SRC = ROOT / "backend" / "app" / "engine" / "worker.py"
BRIDGE_SRC = ROOT / "backend" / "app" / "engine" / "engine_bridge.py"

BRIDGE_DERIVE = 'steps = int(job.get("steps") or spec["steps"])'
BRIDGE_DEF = "def _with_raw_steps(result: dict) -> dict:"
BRIDGE_ECHO = 'result["steps"] = steps'
WORKER_NEW = '"steps": int(gen.get("steps") or job.get("steps") or 0),'
WORKER_OLD = '"steps": int(job.get("steps") or 0),'


def check(ok: bool, label: str, detail: str = "", quiet: bool = False) -> bool:
    if not quiet:
        print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f"  -- {detail}" if detail else ""), flush=True)
    return bool(ok)


class _Cache:
    def ensure(self, family, note):
        return {"interrupt": threading.Event(), "dtype_guards": []}


def make_worker(module):
    w = object.__new__(module.EngineWorker)
    w._pipeline_cache = _Cache()
    w._active_interrupt = None
    w.emit = lambda evt: None
    w._note = lambda job_id, msg: None
    w._vram_sample = lambda: (1000.0, 0.0)
    return w


def run_job(module, request_steps, ran_steps=None, echo=True):
    """Run the worker's real ``_real_generate_job``; the bridge's render result is a dict stood in here."""
    gen = {"family": FAMILY, "frames": [], "fps": 16, "width": 832, "height": 480, "seed": 1,
           "audio": None, "audio_sample_rate": None}
    if echo and ran_steps is not None:
        gen["steps"] = ran_steps
    saved = (eb.generate, eb.memory_manager_stamp, eb.feature_outcome, exporter_mod.finalize)
    eb.generate = lambda *a, **k: gen
    eb.memory_manager_stamp = lambda: {}
    eb.feature_outcome = lambda *a, **k: {}
    exporter_mod.finalize = lambda *a, **k: {"frames": 0, "width": 832, "height": 480, "codec": "h264",
                                             "duration_s": 0.0, "file": "x.mp4", "url": "u", "bytes": 0}
    try:
        job = {"job_id": "z654", "family": FAMILY}
        if request_steps is not None:
            job["steps"] = request_steps
        return module.EngineWorker._real_generate_job(make_worker(module), job, threading.Event(), FAMILY)
    finally:
        eb.generate, eb.memory_manager_stamp, eb.feature_outcome, exporter_mod.finalize = saved


def behaviour(module, quiet: bool = False) -> bool:
    ok = True
    a = run_job(module, 0, ran_steps=8)
    ok &= check(a["steps"] == 8, "A  request 0, family resolved 8: the result says 8", f"steps={a['steps']}", quiet)
    b = run_job(module, 12, ran_steps=12)
    ok &= check(b["steps"] == 12, "B  request 12, family ran 12: the result says 12", f"steps={b['steps']}", quiet)
    c = run_job(module, 12, ran_steps=8)
    ok &= check(c["steps"] == 8, "C  request 12, family ran 8: the result says 8 (what ran)", f"steps={c['steps']}", quiet)
    d = run_job(module, 6, ran_steps=None, echo=False)
    ok &= check(d["steps"] == 6, "D1 no count on the render result: the request (6) is the fallback", f"steps={d['steps']}", quiet)
    d0 = run_job(module, None, ran_steps=None, echo=False)
    ok &= check(d0["steps"] == 0, "D2 no count and no request: 0", f"steps={d0['steps']}", quiet)
    return bool(ok)


def pins(bridge_src: str, worker_src: str, quiet: bool = False) -> bool:
    derive = bridge_src.find(BRIDGE_DERIVE)
    defn = bridge_src.find(BRIDGE_DEF)
    echo = bridge_src.find(BRIDGE_ECHO, defn) if defn >= 0 else -1
    ret = bridge_src.find("return result", defn) if defn >= 0 else -1
    ok = check(derive >= 0 and defn > derive, "E1 the count is derived in _generate_family before _with_raw_steps is defined",
               f"derive={derive} def={defn}", quiet)
    ok &= check(echo >= 0 and (ret < 0 or echo < ret), "E2 _with_raw_steps carries result[\"steps\"] = steps before it returns",
                f"echo={echo}", quiet)
    ok &= check(worker_src.count(WORKER_NEW) == 1, "E3 the worker literal reads the bridge's count first, the request second",
                f"hits={worker_src.count(WORKER_NEW)}", quiet)
    return bool(ok)


def mutant_module(src_text: str):
    mod = types.ModuleType("app.engine.worker_mut")
    mod.__package__ = "app.engine"
    exec(compile(src_text, "worker_mut.py", "exec"), mod.__dict__)
    return mod


def main() -> int:
    worker_src = WORKER_SRC.read_text(encoding="utf-8")
    bridge_src = BRIDGE_SRC.read_text(encoding="utf-8")
    failures = 0

    print("== behaviour (the worker's real return literal) ==", flush=True)
    if not behaviour(worker_mod):
        failures += 1
    print("== source pins ==", flush=True)
    if not pins(bridge_src, worker_src):
        failures += 1

    print("== mutants (each must read RED) ==", flush=True)
    mutants = [
        ("M1 worker reads the request first", mutant_module(worker_src.replace(
            WORKER_NEW, '"steps": int(job.get("steps") or gen.get("steps") or 0),', 1))),
        ("M2 worker drops the bridge count", mutant_module(worker_src.replace(WORKER_NEW, WORKER_OLD, 1))),
    ]
    for label, module in mutants:
        red = not behaviour(module, quiet=True)
        print(f"[{'PASS' if red else 'FAIL'}] {label}: behaviour reads {'RED' if red else 'GREEN (the mutant survived)'}", flush=True)
        if not red:
            failures += 1
    red3 = not pins(bridge_src.replace(BRIDGE_ECHO, "pass", 1), worker_src, quiet=True)
    print(f"[{'PASS' if red3 else 'FAIL'}] M3 the bridge's echo line removed: source pins read {'RED' if red3 else 'GREEN (the mutant survived)'}", flush=True)
    if not red3:
        failures += 1

    print(f"\n{'ALL PASS' if failures == 0 else f'{failures} FAILURE(S)'}", flush=True)
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

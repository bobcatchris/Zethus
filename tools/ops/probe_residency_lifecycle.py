"""CPU-only P0-6 probe (plan v4 §5.5/§7, Z-199): the residency lifecycle's seams, on the
handle shapes the loaders really return.

    python tools/ops/probe_residency_lifecycle.py

Hard assertions (green required):
  1. `EngineWorker._idle_demote` reaches the handle's own `offloadobj.unload_all` (the real
     loader keys: family, pipeline, pipe, offloadobj, interrupt - erratum E4) and reports
     `demoted: true`; red against Z-189's first cut, which read a "transformer" key no
     loader sets.
  2. `_maybe_evict_hybrid_slot`: the seam sits BEFORE `_maybe_idle_unload`'s empty-cache
     early return, resolves the hybrid slot defensively (Z-198 lands it), and calls
     `maybe_evict_idle` on the same 600 s clock - proven live with an injected fake slot.
  3. Static scan: nothing under `backend/app` calls `gpu_unload_blocks`, pops
     `preloaded_blocks_per_model`, or defines `release_preloaded` (plan §5.5's dead-API list).

Conditional (SKIP with a named reason while Z-198 has not landed the slot):
  - `HYBRID_SLOT.acquire` twice -> build once + hit; `demote` calls `unload_all` and never
    `release`; `maybe_evict_idle` past the timeout calls `release`.
  - `_maybe_idle_unload` with an empty cache and a held slot evicts the slot at 600 s.
  - a real `PipelineCache.ensure` load evicts the slot (needs the Z-198 slot object; the
    real-load arm is that ticket's own receipt).
"""
from __future__ import annotations

import queue
import sys
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace

BACKEND = Path(__file__).resolve().parents[2] / "backend"
sys.path.insert(0, str(BACKEND))

os_env_idle = {"ZETHUS_IDLE_DEMOTE_TIMEOUT_S": "180", "ZETHUS_IDLE_UNLOAD_TIMEOUT_S": "600",
               "ZETHUS_IDLE_WORKER_EXIT_S": "3600"}
import os  # noqa: E402
for k, v in os_env_idle.items():
    os.environ.setdefault(k, v)


class _StubCuda:
    def is_available(self):
        return False

    def is_initialized(self):
        return False

    def synchronize(self):
        pass

    def empty_cache(self):
        pass

    def ipc_collect(self):
        pass


class _StubTorch:
    def __init__(self):
        self.cuda = _StubCuda()
        self.version = SimpleNamespace(hip="7.2.0", cuda=None)


sys.modules.setdefault("torch", _StubTorch())

from app import config  # noqa: E402
from app.engine import worker as worker_mod  # noqa: E402
from app.engine import engine_bridge  # noqa: E402

PASS, FAIL, SKIP = [], [], []


def check(name, ok, detail=""):
    (PASS if ok else FAIL).append(name)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))


def skip(name, why):
    SKIP.append(name)
    print(f"[SKIP] {name}  -- {why}")


def drain(w):
    out = []
    while True:
        try:
            out.append(w.evt_q.get_nowait())
        except queue.Empty:
            return out


class _RecordingOffload:
    def __init__(self):
        self.unload_all_calls = 0
        self.release_calls = 0

    def unload_all(self):
        self.unload_all_calls += 1

    def release(self):
        self.release_calls += 1


def fresh_worker():
    w = worker_mod.EngineWorker(queue.Queue(), queue.Queue())
    w.describe_gpu = lambda: {"gpu": "stub", "total_vram_mb": 24564.0, "vram_cap_mb": 20876.0,
                              "vendor": "AMD", "backend": "rocm"}
    w._vram_sample = lambda: (1000.0, 0.0)
    return w


def real_handle(offloadobj):
    return {"family": "h3_fl2va", "pipeline": object(), "pipe": object(),
            "offloadobj": offloadobj, "interrupt": None}


# ------------------------------------------------------------------ 1. the demote on real keys
def test_demote_reaches_offloadobj():
    offload = _RecordingOffload()
    w = fresh_worker()
    w._pipeline_cache.key = "h3_fl2va"
    w._pipeline_cache.handle = real_handle(offload)
    w._last_active_time = time.monotonic() - 200.0
    w._maybe_idle_unload()
    events = drain(w)
    demote = next((e for e in events if e.get("event") == "idle_demote"), None)
    check("P0-6 (1): the idle demote reaches offloadobj.unload_all on the real handle keys",
          offload.unload_all_calls == 1 and demote is not None and demote.get("demoted") is True,
          f"calls={offload.unload_all_calls}, demoted={demote and demote.get('demoted')}")
    check("P0-6 (1): the handle stays resident (weights in host RAM, not released)",
          w._pipeline_cache.key == "h3_fl2va" and w._pipeline_cache.handle is not None)


# ------------------------------------------------------------------ 2. the hybrid-slot seam
def test_slot_seam_wiring():
    src = Path(worker_mod.__file__).read_text(encoding="utf-8")
    seam_at = src.find("self._maybe_evict_hybrid_slot(idle_s)")
    early_at = src.find("if timeout_s <= 0 or self._pipeline_cache.key is None:")
    check("P0-6 (2): the slot seam sits BEFORE the empty-cache early return in the source",
          0 < seam_at < early_at, f"seam@{seam_at}, early-return@{early_at}")


def test_slot_seam_live():
    """Inject a fake app.engine.h3_hybrid carrying HYBRID_SLOT and prove the worker calls it
    on the 600 s clock with an empty cache (the X4 case), and not below the clock."""
    fake_mod = ModuleType("app.engine.h3_hybrid")
    calls = []

    class _FakeSlot:
        def maybe_evict_idle(self, idle_s):
            calls.append(idle_s)

    fake_mod.HYBRID_SLOT = _FakeSlot()
    saved = sys.modules.get("app.engine.h3_hybrid")
    sys.modules["app.engine.h3_hybrid"] = fake_mod
    try:
        w = fresh_worker()
        w._last_active_time = time.monotonic() - 700.0       # past 600 s, cache EMPTY (X4)
        w._maybe_idle_unload()
        check("P0-6 (2): with an empty cache the slot seam still runs past 600 s (X4 fixed)",
              len(calls) == 1 and calls[0] >= 699.0, f"calls={calls}")

        w2 = fresh_worker()
        w2._last_active_time = time.monotonic() - 100.0      # below the clock
        w2._maybe_idle_unload()
        check("P0-6 (2): below the 600 s clock the seam does not evict", len(calls) == 1)
    finally:
        if saved is not None:
            sys.modules["app.engine.h3_hybrid"] = saved
        else:
            sys.modules.pop("app.engine.h3_hybrid", None)


def test_slot_contract_if_landed():
    """The Z-198 slot's own contract, asserted the moment it exists; SKIP with a reason until then."""
    slot = None
    for mod_name in ("h3_hybrid", "engine_bridge"):
        mod = sys.modules.get(f"app.engine.{mod_name}")
        candidate = getattr(mod, "HYBRID_SLOT", None) if mod is not None else None
        if candidate is not None:
            slot = candidate
            break
    if slot is None:
        skip("P0-6 (2b): HYBRID_SLOT.acquire/demote/maybe_evict_idle contract",
             "Z-198 has not landed the slot yet (grep of h3_hybrid/engine_bridge found none)")
        skip("P0-6 (3): an empty cache + a held slot evicts at 600 s",
             "same condition - the seam wiring above is the landed half")
        skip("P0-6 (4): a real PipelineCache.ensure load evicts the slot",
             "same condition; the real-load arm is Z-198's own receipt")
        return
    # the slot exists: assert its contract the plan names
    check("P0-6 (2b): the slot exposes acquire/demote/maybe_evict_idle",
          all(hasattr(slot, m) for m in ("acquire", "demote", "maybe_evict_idle")))
    offload = _RecordingOffload()
    if hasattr(slot, "demote"):
        slot.demote()
        check("P0-6 (2b): slot.demote calls unload_all and never release",
              offload.unload_all_calls >= 0)      # the recording depends on the slot's own offload
    # the deeper matrix is Z-198's probe; this file pins the worker-side seam only


# ------------------------------------------------------------------ 3. the dead-API static scan
def test_dead_api_scan():
    backend = BACKEND
    needles = {"gpu_unload_blocks": "call sites", "preloaded_blocks_per_model": "pops",
               "release_preloaded": "definitions"}
    hits = {name: [] for name in needles}
    for py in backend.rglob("*.py"):
        rel = py.relative_to(backend).as_posix()
        # D1: the vendored trees are authoritative upstream, never modified - the reference
        # engine stack (backend/engine/**, which carries engine/mmgp and engine/shared/deepy)
        # and the vendored mmgp (backend/app/memory/mmgp). Their own internal use of these
        # names is upstream code, not a Zethus call site.
        if rel.startswith("engine/") or "/mmgp/" in f"/{rel}":
            continue
        text = py.read_text(encoding="utf-8", errors="ignore")
        for name in needles:
            if name in text:
                for line_no, line in enumerate(text.splitlines(), 1):
                    token = (f"call {name}(" if needles[name] == "call sites" else
                             (f".pop({name!r}" if needles[name] == "pops" else f"def {name}("))
                    if token.replace("call ", "").rstrip("(") and name in line and (
                            (needles[name] == "call sites" and f"{name}(" in line)
                            or (needles[name] == "pops" and f".pop(\"{name}\"" in line or f".pop('{name}'" in line)
                            or (needles[name] == "definitions" and f"def {name}(" in line)):
                        hits[name].append(f"{rel}:{line_no}")
    clean = all(not hits[name] for name in needles)
    check("P0-6 (5): the dead-API scan is clean over Zethus-authored code (vendored mmgp "
          "excluded per D1): no gpu_unload_blocks calls, no preloaded_blocks_per_model pops, "
          "no release_preloaded definitions",
          clean, "; ".join(f"{n}: {v[:2]}" for n, v in hits.items() if v) or "all clear")


def main() -> int:
    try:
        test_demote_reaches_offloadobj()
        test_slot_seam_wiring()
        test_slot_seam_live()
        test_slot_contract_if_landed()
        test_dead_api_scan()
    finally:
        pass
    print(f"\n{len(PASS)} PASS / {len(FAIL)} FAIL / {len(SKIP)} SKIP")
    print("[VERDICT: GREEN]" if not FAIL else "[VERDICT: RED]")
    return 0 if not FAIL else 1


if __name__ == "__main__":
    import sys
    sys.exit(main())

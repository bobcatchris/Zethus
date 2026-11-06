"""CPU probe (hygiene only, no GPU, no worker process, no lease): Z-649 worker half (a), the unload that leaves VRAM behind.

The worker is built in-process with fake queues and no spawn. The sampler, the torch handle and the hybrid slot are
replaced by counters, so the probe judges the decisions, not the card.

  A  the manual unload evicts the hybrid pre-stage slot through its evict() hook and names what it did:
     "evicted", "absent" (no slot defined on this tree, Z-198 deferred) or "error: <type>" without stopping the unload
  B  the grace exit is armed on a FRESH post-release reading, not the cached figure: a stale high cache must not arm an
     exit the fresh reading does not warrant, and a stale low cache must not hide one it does
  C  the arming rule is one rule: a resident pipeline never arms the exit, whatever the fresh reading says
  D  a job that cancels a pending exit is marked, and its teardown re-arms it on a fresh reading; a command that does not
     cancel (an unload) marks nothing; a job that cancelled nothing arms nothing at its teardown
  E  the fresh read is the sampler's new value, not the cached one
  F  mutants: the stale read, the slot not evicted, the teardown re-arm removed, the cancel not marked; each must be
     caught by the check that judges it

    python tools/ops/probe_z649_worker_unload.py
"""
from __future__ import annotations

import queue
import sys
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app import config                                  # noqa: E402
from app.engine import rocm_pacing as RP                # noqa: E402
from app.engine import worker as W                      # noqa: E402

THRESH = float(getattr(config, "NATIVE_PREJOB_WORKER_RECYCLE_MB", 1024))
GRACE = float(getattr(config, "POST_UNLOAD_WORKER_EXIT_GRACE_S", 30.0))
SLOT_MOD = "app.engine.h3_hybrid"

failures = 0
passed = 0


def check(ok: bool, label: str, detail: str = "") -> None:
    global failures, passed
    if ok:
        passed += 1
    else:
        failures += 1
    print(f"[{'PASS' if ok else 'FAIL'}] {label}" + (f"  -- {detail}" if detail else ""))


# -- fakes -----------------------------------------------------------------------------------------------------
LIVE = {"mb": 0.0, "reads": 0}
_real_counters = RP._gpu_memory_counters


def fake_counters():
    """The sampler: refreshes the module figures exactly as the real one does, from LIVE."""
    LIVE["reads"] += 1
    RP.last_process_dedicated_mb = LIVE["mb"]
    RP.dedicated_sampled = True
    return LIVE["mb"], 0.0, 0.0


class FakeCuda:
    @staticmethod
    def is_initialized():
        return False


class FakeTorch:
    cuda = FakeCuda


class FakeSlot:
    def __init__(self, fail: BaseException | None = None):
        self.calls = 0
        self.fail = fail

    def evict(self):
        self.calls += 1
        if self.fail is not None:
            raise self.fail


def install_slot(slot):
    mod = types.ModuleType(SLOT_MOD)
    mod.HYBRID_SLOT = slot
    sys.modules[SLOT_MOD] = mod


def remove_slot():
    sys.modules.pop(SLOT_MOD, None)


def make_worker():
    w = W.EngineWorker(queue.Queue(), queue.Queue())
    w.events = []
    w.emit = lambda e: w.events.append(dict(e))
    w._vram_sample = lambda: (100.0, 0.0)
    w.torch = lambda: FakeTorch
    w._pipeline_cache.key = None
    w._pipeline_cache.handle = None
    w._pipeline_cache.release = lambda: setattr(w._pipeline_cache, "key", None)
    return w


def event(w, name):
    found = [e for e in w.events if e.get("event") == name]
    return found[-1] if found else None


def armed(w) -> bool:
    return w._post_unload_exit_deadline is not None


RP._gpu_memory_counters = fake_counters
had_slot_module = SLOT_MOD in sys.modules
try:
    # -- A: the manual unload evicts the slot, and says what it did -------------------------------------------
    slot = FakeSlot()
    install_slot(slot)
    w = make_worker()
    LIVE["mb"] = 300.0
    w._manual_unload()
    check(slot.calls == 1 and event(w, "manual_unload")["hybrid_slot"] == "evicted",
          "A the manual unload evicts the hybrid slot once and reports 'evicted'",
          f"calls {slot.calls}, reported {event(w, 'manual_unload')['hybrid_slot']!r}")

    remove_slot()
    w = make_worker()
    w._manual_unload()
    check(event(w, "manual_unload")["hybrid_slot"] == "absent",
          "A with no slot defined on this tree the manual unload reports 'absent' (a named no-op, Z-198 deferred)")

    broken = FakeSlot(fail=RuntimeError("boom"))
    install_slot(broken)
    w = make_worker()
    w._manual_unload()
    report = event(w, "manual_unload")
    check(report is not None and report["hybrid_slot"] == "error: RuntimeError",
          "A a slot whose evict raises is reported as 'error: RuntimeError' and the unload still completes",
          f"reported {report and report['hybrid_slot']!r}")

    # -- B: the fresh reading decides, in both directions -----------------------------------------------------
    remove_slot()
    LIVE["mb"] = 500.0
    RP.last_process_dedicated_mb = 5000.0               # a stale high cache, the defect's direction one
    w = make_worker()
    w._manual_unload()
    check(not armed(w) and event(w, "manual_unload")["vram_after_os_mb"] == 500.0,
          "B a stale high cache does not arm an exit the fresh reading (500 MB) does not warrant",
          f"armed {armed(w)}, reported {event(w, 'manual_unload')['vram_after_os_mb']}")

    LIVE["mb"] = 3000.0
    RP.last_process_dedicated_mb = 100.0                # a stale low cache, direction two
    w = make_worker()
    w._manual_unload()
    check(armed(w) and event(w, "manual_unload")["vram_after_os_mb"] == 3000.0,
          "B a stale low cache does not hide an exit the fresh reading (3000 MB) warrants",
          f"armed {armed(w)}, reported {event(w, 'manual_unload')['vram_after_os_mb']}")
    check(abs((w._post_unload_exit_deadline or 0) - (time.monotonic() + GRACE)) < 5.0,
          f"B the armed deadline is the grace ({GRACE:g} s) from now")

    # -- C: one arming rule: a resident pipeline never arms --------------------------------------------------
    w = make_worker()
    w._pipeline_cache.key = "ltx25_distilled"
    LIVE["mb"] = 3000.0
    w._arm_post_unload_exit(RP.last_process_dedicated_mb)
    check(not armed(w), "C a resident pipeline never arms the exit, whatever the fresh reading says")
    w._pipeline_cache.key = None
    check(w._arm_post_unload_exit(2000.0) is True and w._arm_post_unload_exit(500.0) is False,
          "C the rule arms above the threshold (2000) and not below it (500)")

    # -- D: the cancel is marked and the teardown re-arms, on a fresh reading -----------------------------------
    LIVE["mb"] = 3000.0
    w = make_worker()
    w._manual_unload()
    w._cancel_pending_exit({"cmd": "generate", "job_id": "j1"})
    check(not armed(w) and w._exit_cancelled_by_job is True,
          "D a job that arrives inside the grace cancels the exit and is marked")
    w._after_job_teardown({"job_id": "j1"})
    rearm = event(w, "post_unload_exit_rearm")
    check(armed(w) and rearm is not None and rearm["armed"] is True and w._exit_cancelled_by_job is False,
          "D the cancelling job's teardown re-arms the exit on a fresh reading (3000 MB)")

    LIVE["mb"] = 3000.0
    w = make_worker()
    w._manual_unload()                                   # armed on 3000 MB
    w._cancel_pending_exit({"cmd": "generate", "job_id": "j2"})
    LIVE["mb"] = 500.0                                   # the card gave the memory back before the teardown
    w._after_job_teardown({"job_id": "j2"})
    rearm = event(w, "post_unload_exit_rearm")
    check(not armed(w) and rearm is not None and rearm["armed"] is False,
          "D the teardown re-arms only if the fresh reading still warrants it (500 MB: no exit)")

    LIVE["mb"] = 3000.0
    w = make_worker()
    w._manual_unload()
    w._cancel_pending_exit({"cmd": "unload"})
    check(armed(w) and w._exit_cancelled_by_job is False,
          "D an unload command does not cancel the exit and marks nothing")

    w = make_worker()
    w._cancel_pending_exit({"cmd": "generate", "job_id": "j3"})
    w._after_job_teardown({"job_id": "j3"})
    check(not armed(w) and event(w, "post_unload_exit_rearm") is None,
          "D a job that cancelled nothing arms nothing at its teardown (native jobs do not become one-job workers)")

    # -- E: the fresh read returns the sampler's new value, not the cache -------------------------------------
    RP.last_process_dedicated_mb = 1.0
    LIVE["mb"] = 777.0
    w = make_worker()
    check(w._fresh_dedicated_mb() == 777.0, "E the fresh read returns the sampler's new value (777), not the cached 1.0")

    # -- E2: a counter query that fails keeps the previous figure in rocm_pacing; that is not a fresh reading ----
    def failing_counters():
        RP._shared_probe_failures += 1                   # exactly what the real sampler's except path does: count it, keep the last values
        return RP.last_process_dedicated_mb, 0.0, 0.0

    RP.last_process_dedicated_mb = 3570.0
    RP.dedicated_sampled = True
    RP._gpu_memory_counters = failing_counters
    w = make_worker()
    check(w._fresh_dedicated_mb() is None,
          "E2 a failed counter query is no reading (None), not the previous 3570 MB passed off as fresh")
    w._manual_unload()
    check(not armed(w) and event(w, "manual_unload")["vram_after_os_mb"] is None,
          "E2 the manual unload on a failed query arms no exit and reports no OS figure (the pre-job gate reads the worker live)")
    RP._gpu_memory_counters = fake_counters

    # -- F: mutants, each must be caught by the check that judges it ------------------------------------------
    # F1 stale read: the arming reads the cache, not a sample
    LIVE["mb"] = 500.0
    RP.last_process_dedicated_mb = 5000.0
    w = make_worker()
    w._fresh_dedicated_mb = lambda: RP.last_process_dedicated_mb
    w._manual_unload()
    check(armed(w), "F1 mutant: the stale-cache read arms on 500 MB live (B's first check goes red)")

    # F2 slot not evicted: the manual path skips the evict
    install_slot(FakeSlot())
    w = make_worker()
    w._evict_hybrid_slot_now = lambda: "absent"
    w._manual_unload()
    check(event(w, "manual_unload")["hybrid_slot"] != "evicted",
          "F2 mutant: the manual path that skips the slot reports not-evicted (A's first check goes red)")
    remove_slot()

    # F3 no teardown re-arm
    LIVE["mb"] = 3000.0
    w = make_worker()
    w._manual_unload()
    w._cancel_pending_exit({"cmd": "generate"})
    w._after_job_teardown = lambda job: None
    w._after_job_teardown({"job_id": "j4"})
    check(not armed(w), "F3 mutant: no teardown re-arm leaves the exit cancelled (D's re-arm check goes red)")

    # F4 cancel not marked: the cancel forgets it was a cancel
    LIVE["mb"] = 3000.0
    w = make_worker()
    w._manual_unload()
    w._cancel_pending_exit = lambda cmd: setattr(w, "_post_unload_exit_deadline", None)
    w._cancel_pending_exit({"cmd": "generate"})
    w._after_job_teardown({"job_id": "j5"})
    check(not armed(w), "F4 mutant: a cancel that is not marked leaves no re-arm (D's teardown check goes red)")

    # F5 a failed query passed off as fresh: the read returns whatever rocm_pacing kept
    RP.last_process_dedicated_mb = 3570.0
    RP._gpu_memory_counters = failing_counters
    w = make_worker()
    w._fresh_dedicated_mb = lambda: (RP._gpu_memory_counters(), RP.last_process_dedicated_mb if RP.dedicated_sampled else None)[1]
    check(w._fresh_dedicated_mb() is not None,
          "F5 mutant: the read that ignores a failed query returns the old 3570 MB (E2's first check goes red)")
    RP._gpu_memory_counters = fake_counters
finally:
    RP._gpu_memory_counters = _real_counters
    if not had_slot_module:
        remove_slot()

print(f"\n{passed} of {passed + failures} hold, {failures} failing")
sys.exit(1 if failures else 0)


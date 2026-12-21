"""CPU-only probe for Z-189 (Agent-Supervisor half): the D3 sparse-attention gate and the
D6 two-stage idle lifecycle + prewarm, without opening a GPU context.

torch is stubbed in sys.modules before the engine modules import, so ``config`` and
``worker`` run here exactly as the worker process sees them, minus the silicon.

    python tools/ops/probe_z189_lifecycle.py

D3 (plan §9.1): under ``auto`` a sparse resolution (veda/vsa) stands only at >= 100 frames for
a family whose gate set has passed; below that, or without a gate pass, the platform's dense
mode runs. frames=None keeps the pre-D3 answer (callers that do not know frames yet). An
explicit studio choice is never overruled.

D6 (plan §5.5): the 180 s demote and the 600 s evict released the resident Python pipeline. No pipeline is
resident any more (the legacy generator and its cache are deleted, handoff 2026-12-20), so nothing is demoted or
unloaded on those lines and the idle worker's one stage left is the exit of Z-095. Prewarm: the ``prewarm``
command reads the family's checkpoint files sequentially on its own thread - page cache only, no GPU - and
reports bytes/missing.
"""
from __future__ import annotations

import os
import queue
import shutil
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

BACKEND = Path(__file__).resolve().parents[2] / "backend"
sys.path.insert(0, str(BACKEND))

# The stub answers exactly what rocm_pacing/worker touch on the CPU; nothing here may open CUDA.
os.environ.setdefault("ZETHUS_IDLE_DEMOTE_TIMEOUT_S", "180")
os.environ.setdefault("ZETHUS_IDLE_UNLOAD_TIMEOUT_S", "600")
os.environ.setdefault("ZETHUS_IDLE_WORKER_EXIT_S", "3600")


class _StubCuda:
    def is_available(self):
        return False

    def is_initialized(self):
        return False

    def current_stream(self):
        return SimpleNamespace(query=lambda: None)

    def is_current_stream_capturing(self):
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
from app.engine import engine_bridge, rocm_pacing  # noqa: E402

PASS, FAIL = [], []


def check(name, ok, detail=""):
    (PASS if ok else FAIL).append(name)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))


def drain(w):
    out = []
    while True:
        try:
            out.append(w.evt_q.get_nowait())
        except queue.Empty:
            return out


# ------------------------------------------------------------- 1. D3: the auto resolution table
def test_d3_table():
    try:
        config.set_attention_mode("auto")
        # the registry starts empty on a fresh tree: no family has a passing gate set yet
        check("D3: the gate registry ships empty (dense everywhere until a gate passes)",
              config.SPARSE_ATTENTION_GATES == {} and not config.sparse_gate_passed("h3_fl2va"))
        check("D3: SPARSE_MIN_FRAMES is the plan's 100", config.SPARSE_MIN_FRAMES == 100)

        cases = [
            ("h3_fl2va", 22, "flash", "22f: below the 100f line, dense stays"),
            ("h3_fl2va", 99, "flash", "99f: still below the line"),
            ("h3_fl2va", 124, "flash", "124f above the line, but no gate pass yet -> dense"),
            ("h3_fasth3_omni", 175, "flash", "FastH3 vsa: same rule"),
            ("h3_eros", None, "veda", "frames=None keeps the pre-D3 answer (callers that cannot know yet)"),
            ("ltx25_distilled", 500, "flash", "a non-sparse family is unchanged at any frame count"),
        ]
        for family, frames, want, why in cases:
            got = config.attention_for(family, frames=frames)
            check(f"D3: auto {family} frames={frames} -> {want} ({why})", got == want, f"got {got}")

        # a recorded gate pass flips >=100f only
        config.SPARSE_ATTENTION_GATES["h3_fl2va"] = {"passed": True, "receipts": ["probe"], "passed_at": "probe"}
        try:
            check("D3: 124f with a passed gate -> veda",
                  config.attention_for("h3_fl2va", frames=124) == "veda")
            check("D3: 99f with a passed gate still -> flash (the frame floor binds)",
                  config.attention_for("h3_fl2va", frames=99) == "flash")
            check("D3: 100f exactly passes the floor",
                  config.attention_for("h3_fl2va", frames=100) == "veda")
        finally:
            config.SPARSE_ATTENTION_GATES.pop("h3_fl2va", None)

        # an explicit studio choice is never overruled
        config.set_attention_mode("veda")
        try:
            check("D3: an explicit veda choice wins at 22f (the gate governs auto only)",
                  config.attention_for("h3_fl2va", frames=22) == "veda")
        finally:
            config.set_attention_mode("auto")
    finally:
        config.SPARSE_ATTENTION_GATES.clear()


# ------------------------------------------------------------- 2. D6: the idle worker
def fresh_worker():
    w = worker_mod.EngineWorker(queue.Queue(), queue.Queue())
    w.describe_gpu = lambda: {"gpu": "stub", "total_vram_mb": 24564.0, "vram_cap_mb": 20876.0,
                              "vendor": "AMD", "backend": "rocm"}
    w._vram_sample = lambda: (1000.0, 0.0)
    return w


def test_idle_worker():
    """No Python pipeline is resident: the idle clock demotes and unloads nothing, and past IDLE_WORKER_EXIT_S the worker exits."""
    w = fresh_worker()
    for idle in (200.0, 700.0):                           # past the old 180 s demote line and the old 600 s evict line
        w._last_active_time = time.monotonic() - idle
        w._maybe_idle_unload()
    events = drain(w)
    check("D6: nothing is demoted or unloaded on the 180 s and 600 s lines (no pipeline is resident)",
          not [e for e in events if e.get("event") in ("idle_demote", "idle_unload")], str([e.get("event") for e in events]))
    check("D6: the worker holds no pipeline cache and no demote flag",
          not hasattr(w, "_pipeline_cache") and not hasattr(w, "_idle_demoted"))
    stop = threading.Event()
    w._last_active_time = time.monotonic() - 3700.0       # past IDLE_WORKER_EXIT_S (3600)
    w._maybe_idle_unload(stop)
    events = drain(w)
    check("D6: past IDLE_WORKER_EXIT_S the worker exits (Z-095) and the serve loop is told to stop",
          any(e.get("event") == "worker_idle_exit" for e in events) and stop.is_set(), str([e.get("event") for e in events]))


# ------------------------------------------------------------- 3. D6: the job start
def test_job_start():
    w = fresh_worker()
    saved = (worker_mod.engine_bridge.resolve_family, worker_mod.engine_bridge.dispatch_generate)
    try:
        worker_mod.engine_bridge.resolve_family = lambda mid: "ltx25_distilled"
        worker_mod.engine_bridge.dispatch_generate = lambda job, emit=None, cancel_flag=None, hardware=None: {"ok": True}
        w.run_job({"job_id": "zethus_job_z189rearm", "kind": "generate", "model_id": "ltx-2.5", "steps": 2})
        events = drain(w)
        started = next((e for e in events if e.get("event") == "job_started"), None)
        check("D6: job_started carries the frames-aware attention_resolved",
              started is not None and started.get("attention_resolved") == "flash",
              f"{started and started.get('attention_resolved')}")
    finally:
        worker_mod.engine_bridge.resolve_family, worker_mod.engine_bridge.dispatch_generate = saved


# ------------------------------------------------------------- 4. D6: the prewarm command
def test_prewarm(tmp: Path):
    probe_family = "z189_probe_family"
    f1 = tmp / "probe_weights_a.safetensors"
    f2 = tmp / "probe_weights_b.safetensors"
    f1.write_bytes(b"x" * (5 << 20))
    f2.write_bytes(b"y" * (3 << 20))
    engine_bridge.FAMILY_SPECS[probe_family] = {
        "label": "probe", "matches": (), "kind": "video", "fps": 24.0, "steps": 1,
        "files": {"transformer": "probe_dir/probe_weights_a.safetensors",
                  "video_vae": "probe_dir/probe_weights_b.safetensors",
                  "audio_vae": "probe_dir/probe_weights_missing.safetensors"},
    }
    saved_ck = engine_bridge._ck
    engine_bridge._ck = lambda name: (str(tmp / Path(name).name)
                                      if (tmp / Path(name).name).is_file() else None)
    try:
        w = fresh_worker()
        w._prewarm_family({"family": probe_family})
        events = drain(w)
        started = next((e for e in events if e.get("event") == "prewarm_started"), None)
        done = next((e for e in events if e.get("event") == "prewarm_done"), None)
        check("D6 prewarm: started + done events for the family",
              started is not None and done is not None and done.get("family") == probe_family)
        check("D6 prewarm: reads every present file byte-exact (page cache only, nothing retained)",
              done is not None and done.get("ok") is True
              and done.get("bytes") == (5 << 20) + (3 << 20) and done.get("files") == 2)
        check("D6 prewarm: a missing file is named, not fatal",
              done is not None and done.get("missing") == ["probe_dir/probe_weights_missing.safetensors"])
        check("D6 prewarm: the busy flag releases", w._prewarm_busy is False)

        w._prewarm_family({"family": "not_a_family"})
        done2 = drain(w)
        bad = next((e for e in done2 if e.get("event") == "prewarm_done"), None)
        check("D6 prewarm: an unknown family answers ok False and names it",
              bad is not None and bad.get("ok") is False and "not_a_family" in (bad.get("detail") or ""))

        # the listener branches prewarm onto its own thread and honors the busy flag
        w2 = fresh_worker()
        w2._prewarm_busy = True
        stop = threading.Event()
        listener = threading.Thread(target=w2._command_listener, args=(stop, queue.Queue()), daemon=True)
        listener.start()
        w2.cmd_q.put({"cmd": "prewarm", "family": probe_family})
        deadline = time.time() + 5
        refusals = []
        while time.time() < deadline and not refusals:
            refusals = [e for e in drain(w2) if e.get("event") == "prewarm_done"
                        and "already running" in (e.get("detail") or "")]
            time.sleep(0.05)
        stop.set()
        check("D6 prewarm: the listener refuses a second prewarm while one is busy",
              bool(refusals), str(refusals[:1]))
    finally:
        engine_bridge._ck = saved_ck
        engine_bridge.FAMILY_SPECS.pop(probe_family, None)


# ------------------------------------------------------------- 5. the knobs as the plan states them
def test_knobs():
    # kept as settings (nothing that names them breaks); the worker reads them no more - there is no pipeline to demote or evict
    check("D6: IDLE_DEMOTE_TIMEOUT_S still defaults to the plan's 180 s", config.IDLE_DEMOTE_TIMEOUT_S == 180)
    check("D6: the 600 s evict knob is unchanged", config.IDLE_UNLOAD_TIMEOUT_S == 600)
    check("D6: HOST_RAM_MIN_FREE_GB defaults to the plan's 8 GiB", config.HOST_RAM_MIN_FREE_GB == 8.0)


def main() -> int:
    tmp = Path(__file__).resolve().parents[2] / "Temp" / "z189_probe"
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        test_d3_table()
        test_idle_worker()
        test_job_start()
        test_prewarm(tmp)
        test_knobs()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{len(PASS)} PASS / {len(FAIL)} FAIL")
    print("[VERDICT: GREEN]" if not FAIL else "[VERDICT: RED]")
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main())

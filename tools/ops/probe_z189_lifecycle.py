"""CPU-only probe for Z-189 (Agent-Supervisor half): the D3 sparse-attention gate and the
D6 two-stage idle lifecycle + prewarm, without opening a GPU context.

torch is stubbed in sys.modules before the engine modules import, so ``config`` and
``worker`` run here exactly as the worker process sees them, minus the silicon.

    python tools/ops/probe_z189_lifecycle.py

D3 (plan §9.1): under ``auto`` a sparse resolution (veda/vsa) stands only at >= 100 frames for
a family whose gate set has passed; below that, or without a gate pass, the platform's dense
mode runs. frames=None keeps the pre-D3 answer (callers that do not know frames yet). An
explicit studio choice is never overruled.

D6 (plan §5.5): 180 s idle -> demote (the memory manager's unload_all frees VRAM, host keeps
the weights, the pipeline stays resident; the 600 s clock keeps running from the last job);
600 s idle -> the existing full evict; a job start re-arms the demote. Prewarm: the
``prewarm`` command reads the family's checkpoint files sequentially on its own thread -
page cache only, no GPU - and reports bytes/missing.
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


# ------------------------------------------------------------- 2. D6: the demote stage
class _RecordingOffload:
    """Stands in for the mmgp offload object the loaders really put in the handle
    (`offloadobj` = the `_profile_pipe` product), recording unload_all calls."""

    def __init__(self):
        self.unload_all_calls = 0

    def unload_all(self):
        self.unload_all_calls += 1


def real_handle(offloadobj):
    """The handle keys the loaders really return (engine_bridge: `family, pipeline, pipe,
    offloadobj, interrupt` - there is no "transformer" key; erratum E4)."""
    return {"family": "h3_fl2va", "pipeline": object(), "pipe": object(),
            "offloadobj": offloadobj, "interrupt": None}


def fresh_worker():
    w = worker_mod.EngineWorker(queue.Queue(), queue.Queue())
    w.describe_gpu = lambda: {"gpu": "stub", "total_vram_mb": 24564.0, "vram_cap_mb": 20876.0,
                              "vendor": "AMD", "backend": "rocm"}
    w._vram_sample = lambda: (1000.0, 0.0)
    return w


def test_demote_stage():
    offload = _RecordingOffload()
    try:
        w = fresh_worker()
        w._pipeline_cache.key = "h3_fl2va"
        w._pipeline_cache.handle = real_handle(offload)
        w._last_active_time = time.monotonic() - 200.0        # past the 180 s demote line
        w._maybe_idle_unload()
        events = drain(w)
        demotes = [e for e in events if e.get("event") == "idle_demote"]
        check("D6: the demote fires at 200 s idle", len(demotes) == 1, f"{len(demotes)} events")
        check("D6: the demote reached the handle's own offloadobj.unload_all (erratum E4)",
              offload.unload_all_calls == 1 and demotes and demotes[0].get("demoted") is True)
        check("D6: the demote does NOT release the pipeline (host keeps the weights)",
              w._pipeline_cache.key == "h3_fl2va" and w._pipeline_cache.handle is not None)
        check("D6: the demote does not reset the idle clock (the 600 s evict still runs from the last job)",
              time.monotonic() - w._last_active_time >= 199.0)
        check("D6: the demote is once per idle period", w._idle_demoted is True)

        w._maybe_idle_unload()
        events2 = drain(w)
        check("D6: a second tick does not re-demote",
              len([e for e in events2 if e.get("event") == "idle_demote"]) == 0
              and offload.unload_all_calls == 1)

        w._last_active_time = time.monotonic() - 700.0        # past the 600 s evict line
        w._maybe_idle_unload()
        events3 = drain(w)
        check("D6: past 600 s the existing full evict still runs",
              any(e.get("event") == "idle_unload" for e in events3)
              and w._pipeline_cache.key is None and w._pipeline_cache.handle is None)
        check("D6: the evict re-arms the demote for the next idle period", w._idle_demoted is False)
    finally:
        pass


def test_demote_without_manager_is_harmless():
    w = fresh_worker()
    # a handle whose offloadobj has no unload_all (or is absent) is the demote's False path
    w._pipeline_cache.key = "h3_fl2va"
    w._pipeline_cache.handle = real_handle(None)
    w._last_active_time = time.monotonic() - 200.0
    w._maybe_idle_unload()
    events = drain(w)
    demotes = [e for e in events if e.get("event") == "idle_demote"]
    check("D6: a demote with no manager records the detail and never crashes",
          len(demotes) == 1 and demotes[0].get("demoted") is False and demotes[0].get("detail"))
    check("D6: the pipeline survives a no-manager demote (the 600 s evict remains the backstop)",
          w._pipeline_cache.key == "h3_fl2va")


# ------------------------------------------------------------- 3. D6: the job start re-arms the demote
def test_job_start_rearms():
    w = fresh_worker()
    w._idle_demoted = True
    orig = worker_mod.engine_bridge
    saved = (worker_mod.engine_bridge.resolve_family, worker_mod.engine_bridge.dispatch_generate)
    try:
        worker_mod.engine_bridge.resolve_family = lambda mid: "ltx25_distilled"
        worker_mod.engine_bridge.dispatch_generate = lambda job, emit=None, cancel_flag=None, hardware=None: {"ok": True}
        w.run_job({"job_id": "zethus_job_z189rearm", "kind": "generate", "model_id": "ltx-2.5", "steps": 2})
        check("D6: a job start re-arms the demote for the next idle period", w._idle_demoted is False)
        events = drain(w)
        started = next((e for e in events if e.get("event") == "job_started"), None)
        check("D6: job_started carries the frames-aware attention_resolved",
              started is not None and started.get("attention_resolved") == "flash",
              f"{started and started.get('attention_resolved')}")
    finally:
        worker_mod.engine_bridge.resolve_family, worker_mod.engine_bridge.dispatch_generate = saved
        _ = orig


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
    check("D6: IDLE_DEMOTE_TIMEOUT_S defaults to the plan's 180 s", config.IDLE_DEMOTE_TIMEOUT_S == 180)
    check("D6: the 600 s evict knob is unchanged", config.IDLE_UNLOAD_TIMEOUT_S == 600)
    check("D6: HOST_RAM_MIN_FREE_GB defaults to the plan's 8 GiB", config.HOST_RAM_MIN_FREE_GB == 8.0)


def main() -> int:
    tmp = Path(__file__).resolve().parents[2] / "Temp" / "z189_probe"
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        test_d3_table()
        test_demote_stage()
        test_demote_without_manager_is_harmless()
        test_job_start_rearms()
        test_prewarm(tmp)
        test_knobs()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{len(PASS)} PASS / {len(FAIL)} FAIL")
    print("[VERDICT: GREEN]" if not FAIL else "[VERDICT: RED]")
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main())

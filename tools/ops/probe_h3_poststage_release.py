"""Z-444 probe: the H3 hybrid post-stage and the worker's job teardown hand the VAE blocks back (CPU only, no card, no model).

The measured defect (Temp/proof/z444_diag_read.md): after a native H3 FL2VA hybrid job the Python worker held 3,512.9 MB of dedicated
memory, flat for 120 s. h3_poststage released the standalone VAEs while its own frame still held them and both decoded tensors, so the
manager's gc.collect() + empty_cache() could not return their blocks, and the worker's _teardown_job called empty_cache() with no
gc.collect() in front of it.

  A. h3_poststage: at the LAST torch.cuda.empty_cache() of the post-stage no decoded tensor (video or audio) is still reachable, and
     that last empty_cache() is preceded by a gc.collect()
  B. EngineWorker._teardown_job: gc.collect() runs before torch.cuda.empty_cache()

Both fail on the code before the change (A: the last empty_cache() sits inside release() with the tensors alive; B: no gc.collect()) and
pass after it.   Run:  backend/.venv/Scripts/python.exe tools/ops/probe_h3_poststage_release.py
"""
from __future__ import annotations

import gc
import os
import sys
import threading
import types
import weakref
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(ROOT / "tools" / "ops"))
os.environ["ZETHUS_CORE_PIPE_BASE"] = f"zethus-z444-{os.getpid()}"
os.environ.pop("ZETHUS_FORCE_ROUTE", None)

fails: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    if not ok:
        fails.append(name)


class Calls:
    """Records the order of gc.collect() and torch.cuda.empty_cache() and what was still alive at each empty_cache()."""

    def __init__(self):
        self.events: list[tuple] = []
        self.refs: list = []

    def install(self):
        self._gc, self._avail, self._empty, self._sync = gc.collect, torch.cuda.is_available, torch.cuda.empty_cache, torch.cuda.synchronize
        calls = self

        def collect(*a, **k):
            calls.events.append(("gc",))
            return calls._gc(*a, **k)

        def empty_cache():
            calls.events.append(("empty", tuple(r() is not None for r in calls.refs)))

        gc.collect, torch.cuda.is_available = collect, lambda: True
        torch.cuda.empty_cache, torch.cuda.synchronize = empty_cache, lambda *a, **k: None

    def restore(self):
        gc.collect, torch.cuda.is_available, torch.cuda.empty_cache, torch.cuda.synchronize = self._gc, self._avail, self._empty, self._sync


def section_poststage() -> None:
    import probe_h3_poststage as pp           # its mock decoders, geometry and staged-latent writer
    from app.engine import h3_hybrid

    calls = Calls()

    class VideoVAE(pp.MockVideoVAE):
        def decode(self, latents, uint8_rounding=None):
            out = super().decode(latents, uint8_rounding)
            calls.refs.append(weakref.ref(out))
            return out

    class AudioVAE(pp.MockAudioVAE):
        def decode(self, latents):
            out = super().decode(latents)
            calls.refs.append(weakref.ref(out))
            return out

    def release():                              # what load_standalone_vaes' release() does: the manager's gc.collect() then empty_cache()
        gc.collect()
        torch.cuda.empty_cache()

    def load(note=None):
        return {"video_vae": VideoVAE(), "audio_vae": AudioVAE(), "encode_device": None, "release": release}

    job_id = "z444_probe"
    video_path, audio_path = pp.stage_core_latents(job_id)
    job = {"job_id": job_id, "model_id": "MiniMax-H3-FL2VA_int8_convrot", "prompt": "p", "resolution": "832x480",
           "frames": pp.FRAMES, "steps": 8, "seed": 1, "geometry": pp.GEOMETRY}
    result = {"event": "job_completed", "job_id": job_id, "family": "h3_fl2va", "seed": 1, "steps": 8, "execution_mode": "native",
              "output_video_latent": {"path": video_path}, "output_audio_latent": {"path": audio_path},
              "component_routes": {"transformer": "native"}}
    calls.install()
    try:
        h3_hybrid.h3_poststage(job, result, emit=lambda e: None, load_vaes=load, staging_root=ROOT)
    finally:
        calls.restore()
    empties = [i for i, e in enumerate(calls.events) if e[0] == "empty"]
    check("the post-stage called empty_cache() at least once", bool(empties), f"{len(empties)} call(s)")
    if not empties:
        return
    last = empties[-1]
    alive = calls.events[last][1]
    check("two decoded tensors were tracked", len(alive) == 2, f"{len(alive)}")
    check("at the post-stage's LAST empty_cache() no decoded tensor is still reachable", not any(alive),
          f"alive (video, audio) = {alive}; events {[e[0] for e in calls.events]}")
    check("that last empty_cache() follows a gc.collect()", last > 0 and calls.events[last - 1][0] == "gc",
          f"previous event {calls.events[last - 1][0] if last else None}")


def section_teardown() -> None:
    from app.engine import worker
    calls = Calls()
    stub = types.SimpleNamespace(_monitor_stop=threading.Event(), active_job="j", _core_job=1, _core_guard=1, _active_interrupt=1,
                                 _cancel_flags={"j": 1}, _last_active_time=0.0, torch=lambda: torch,
                                 lock=types.SimpleNamespace(release=lambda: None), emit=lambda e: None)
    calls.install()
    try:
        worker.EngineWorker._teardown_job(stub, "j")
    finally:
        calls.restore()
    order = [e[0] for e in calls.events]
    check("_teardown_job calls empty_cache()", "empty" in order, str(order))
    check("_teardown_job collects garbage before empty_cache()", "empty" in order and "gc" in order and order.index("gc") < order.index("empty"), str(order))


if __name__ == "__main__":
    section_poststage()
    section_teardown()
    print("ALL PASS" if not fails else f"FAILED: {fails}")
    sys.exit(1 if fails else 0)

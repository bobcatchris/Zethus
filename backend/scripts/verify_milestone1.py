"""Milestone-1 verification for the Zethus backend (single sequential GPU run, AGENTS.md Rule 1).

Checks, in order (the GPU is touched by exactly one worker process at a time):
 1. ZethusHardwareLock: mutual exclusion + stale-lock reclaim (torch-free)
 2. Binary latent frame framing: 8-byte header round-trip (torch-free)
 3. Worker spawn + ping (GPU init only)
 4. Dense BF16 GEMM benchmark: >= 103 TFLOP/s sustained, shared GPU memory 0.0 MB (PRD 5.1)
 5. Synthetic generate + cancel: flag-to-unwind latency < 250 ms, VRAM released, worker survives (PRD 5.2)
 6. Dedicated VRAM stayed <= 20.8 GB + 128 MB slack throughout

Usage (from backend/):  python scripts/verify_milestone1.py
"""
import multiprocessing as mp
import queue
import struct
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import config
from app.engine.worker import ZethusHardwareLock, entry as worker_entry, kill_orphan_workers

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""))


# ---------------------------------------------------------------- 1. hardware lock
def test_lock():
    lock = ZethusHardwareLock()
    lock.release()                                     # clean slate
    check("lock acquire", lock.try_acquire())
    other = ZethusHardwareLock()
    check("lock mutual exclusion", not other.try_acquire(), f"holder={other.holder_pid()}")
    lock.release()
    check("lock release + re-acquire", other.try_acquire())
    other.release()
    # stale lock: a dead holder's file is reclaimed
    import os
    with open(lock.path, "w") as fh:
        fh.write("999999 0.0")                         # PID 999999 is not alive
    check("stale lock reclaim", lock.try_acquire())
    lock.release()


# ---------------------------------------------------------------- 2. frame framing
def test_framing():
    import numpy as np
    from app.engine.preview import encode_latent_webp, frame_packet, job_id_hash
    field = np.random.randn(64, 64).astype("float32")
    webp = encode_latent_webp(field)
    packet = frame_packet("zethus_job_test", 7, 142, webp)
    job_hash, step, frame_idx = struct.unpack("<IHH", packet[:8])
    check("latent webp encode", webp[:4] == b"RIFF" and len(webp) < 32768, f"{len(webp)} bytes")
    check("binary frame header", job_hash == job_id_hash("zethus_job_test") and step == 7 and frame_idx == 142
          and packet[8:] is not None, "crc32/job u32 + step u16 + frame u16, LE")


# ---------------------------------------------------------------- 3-5. worker session
def drain(evt_q, seconds, want_events=None):
    """Collect worker events for up to `seconds`, or until an event in want_events arrives."""
    out, deadline = [], time.time() + seconds
    while time.time() < deadline:
        try:
            evt = evt_q.get(timeout=0.25)
        except queue.Empty:
            continue
        out.append(evt)
        print(f"    evt: {evt.get('event')}"
              + (f" {evt['job_id']}" if evt.get("job_id") else "")
              + (f" {evt['result']}" if evt.get("event") == "job_completed" else ""))
        if want_events and evt.get("event") in want_events:
            return out
    return out


def main():
    test_lock()
    test_framing()

    kill_orphan_workers()                               # Rule 1: nothing else on the GPU
    ctx = mp.get_context("spawn")
    cmd_q, evt_q = ctx.Queue(), ctx.Queue()
    proc = ctx.Process(target=worker_entry, args=(cmd_q, evt_q), daemon=False)
    proc.start()

    try:
        # ---- 3. ping / GPU identity
        cmd_q.put({"cmd": "ping", "nonce": 1})
        events = drain(evt_q, 60, {"pong"})
        pong = next((e for e in events if e.get("event") == "pong"), None)
        ready = next((e for e in events if e.get("event") == "worker_ready"), None)
        check("worker spawn + ping", pong is not None and ready is not None,
              f"gpu={ready.get('gpu')}, hip={ready.get('hip')}, torch={ready.get('torch')}")
        if ready and "7900 XTX" not in ready.get("gpu", ""):
            print(f"    note: GPU is {ready.get('gpu')} (expected RX 7900 XTX)")

        # ---- 4. dense BF16 GEMM benchmark (Milestone-1 acceptance)
        t0 = time.time()
        cmd_q.put({"cmd": "benchmark", "job_id": "zethus_bench_1", "kind": "benchmark", "sent_at": time.perf_counter()})
        events = drain(evt_q, 300, {"job_completed", "job_failed"})
        done = next((e for e in events if e.get("event") in ("job_completed", "job_failed")), None)
        bench = (done or {}).get("result") or {}
        check("benchmark completes", done is not None and done.get("event") == "job_completed",
              f"{time.time() - t0:.0f}s wall")
        if bench:
            check("dense BF16 >= 103 TFLOP/s", bench.get("meets_103_tflops"),
                  f"DiT {bench.get('shape_dit')}: best={bench.get('tflops_best')} mean={bench.get('tflops_mean')}"
                  f" | square: {bench.get('tflops_square_best')}")
            check("shared GPU memory 0.0 MB", bench.get("zero_shared") and bench.get("vram_shared_mb") == 0.0,
                  f"shared={bench.get('vram_shared_mb')} MB")

        # ---- 5. cancel latency on a live synthetic run
        steps = 400                                     # ~12-25 ms/step -> a ~6-10 s run
        cmd_q.put({"cmd": "generate", "job_id": "zethus_job_canceltest", "sent_at": time.perf_counter(),
                   "model_id": "synthetic", "steps": steps, "scratch_mb": 512})
        time.sleep(1.2)                                 # let it reach steady state
        cancel_t0 = time.perf_counter()
        cmd_q.put({"cmd": "cancel", "job_id": "zethus_job_canceltest"})
        events = drain(evt_q, 30, {"job_cancelled", "job_failed", "job_completed"})
        terminal = next((e for e in events if e.get("event") in ("job_cancelled", "job_failed", "job_completed")), None)
        roundtrip_ms = (time.perf_counter() - cancel_t0) * 1000
        check("cancel unwinds the job", terminal is not None and terminal.get("event") == "job_cancelled",
              f"terminal={terminal and terminal.get('event')}")
        if terminal and terminal.get("event") == "job_cancelled":
            lat = terminal.get("cancel_latency_ms")
            check("cancel latency < 250 ms (flag -> unwind)", lat is not None and lat < 250, f"{lat} ms")
            check("cancel round-trip sane", roundtrip_ms < 2500, f"{roundtrip_ms:.0f} ms (queue + teardown)")

        # worker survived the cancel and releases VRAM
        released = next((e for e in events if e.get("event") == "job_released"), None)
        check("worker survives cancel, lock released", released is not None and proc.is_alive())

        # ---- 6. VRAM ceiling across all sampled events
        samples = [e for e in events if "vram_dedicated_mb" in e]
        peaks = [e["vram_dedicated_mb"] for e in samples]
        bench_peak = bench.get("vram_dedicated_mb", 0)
        worst = max(peaks + [bench_peak]) if peaks or bench_peak else 0.0
        check("dedicated VRAM <= 20.8 GB cap", worst <= config.VRAM_DEDICATED_CAP_MB + 128,
              f"peak observed {worst:.0f} MB (cap {config.VRAM_DEDICATED_CAP_MB} MB, {len(samples)} samples)")
        shared = [e.get("vram_shared_mb", 0.0) for e in samples] + [bench.get("vram_shared_mb", 0.0)]
        check("shared GPU memory stayed 0.0 MB", all(s == 0.0 for s in shared),
              f"max shared {max(shared) if shared else 0.0} MB")
    finally:
        cmd_q.put({"cmd": "shutdown"})
        proc.join(timeout=15)
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=5)

    failed = [name for name, ok, _ in RESULTS if not ok]
    print("\n" + "=" * 60)
    print(f"RESULT: {len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed"
          + (f"  FAILED: {failed}" if failed else "  - ALL GREEN"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

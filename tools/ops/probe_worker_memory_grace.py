"""Z-412 Probe: Worker Memory Grace Exit (Part c & Part b).

Probes worker post-unload memory grace exit (Part c) and manual unload reporting (Part b).
Scripted-counter probe executing the real serve() loop under controlled queue and counters:
1. When unload leaves nothing resident and OS dedicated memory > threshold (1024 MB):
   Worker arms grace exit and exits cleanly via stop.set() in serve() after grace expires.
2. A job arriving inside the grace period cancels the exit:
   Worker receives command, cancels deadline, and continues running.
3. Resident model never exits:
   When pipeline cache retains a model, unload does not arm or trigger exit, and
   any expired deadline check clears deadline without exiting.
4. Below threshold never exits:
   When OS dedicated memory is below threshold, worker does not arm or trigger exit.
5. Manual unload reports vram_after_os_mb:
   manual_unload event carries vram_after_os_mb beside runtime figures.
"""

from __future__ import annotations

import os
from pathlib import Path
import queue as _queue
import sys
import threading
import time
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(ROOT / "backend"))

from app import config
from app.engine.worker import EngineWorker


def _setup_mock_worker(cmd_q: _queue.Queue, evt_q: _queue.Queue) -> tuple[EngineWorker, list[dict]]:
    worker = EngineWorker(cmd_q, evt_q)
    worker.describe_gpu = MagicMock(return_value={"gpu": "mock_gpu", "vendor": "amd"})
    worker._vram_sample = MagicMock(return_value=(200.0, 0.0))
    worker.torch = MagicMock()
    worker.lock = MagicMock()
    worker.lock.try_acquire.return_value = True
    worker._pipeline_cache = MagicMock()
    worker._pipeline_cache.key = None

    emitted: list[dict] = []
    worker.emit = lambda evt: emitted.append(evt)
    return worker, emitted


def _wait_for_event(emitted: list[dict], event_name: str, timeout: float = 3.0) -> dict:
    t0 = time.time()
    while time.time() - t0 < timeout:
        for e in emitted:
            if e.get("event") == event_name:
                return e
        time.sleep(0.01)
    raise TimeoutError(f"Event {event_name!r} not emitted within {timeout}s")


def test_grace_exit_scripted_loop():
    print("Testing Part (c) real serve() loop with scripted counters...")

    # Case 1: Nothing resident and over threshold -> exits after grace
    cmd_q1: _queue.Queue = _queue.Queue()
    evt_q1: _queue.Queue = _queue.Queue()
    worker1, emitted1 = _setup_mock_worker(cmd_q1, evt_q1)

    with patch("app.engine.worker.kill_orphan_workers", return_value=[]), \
         patch("app.engine.rocm_pacing.last_process_dedicated_mb", 3200.0), \
         patch("app.engine.rocm_pacing.dedicated_sampled", True), \
         patch.object(config, "NATIVE_PREJOB_WORKER_RECYCLE_MB", 1024, create=True), \
         patch.object(config, "POST_UNLOAD_WORKER_EXIT_GRACE_S", 0.1, create=True):

        serve_thread1 = threading.Thread(target=worker1.serve, daemon=True)
        serve_thread1.start()
        _wait_for_event(emitted1, "worker_ready")

        # Send unload command
        cmd_q1.put({"cmd": "unload"})
        _wait_for_event(emitted1, "manual_unload")
        assert worker1._post_unload_exit_deadline is not None, "Grace exit deadline must be armed"

        # The worker should exit cleanly within ~0.6s (0.1s grace + 0.5s Empty timeout)
        serve_thread1.join(timeout=2.0)
        assert not serve_thread1.is_alive(), "Worker serve loop must exit after grace expiration"

        exit_evts = [e for e in emitted1 if e.get("event") == "worker_post_unload_exit"]
        assert len(exit_evts) == 1, f"Expected 1 worker_post_unload_exit, got {len(exit_evts)}"
        assert exit_evts[0]["vram_dedicated_os_mb"] == 3200.0
        assert exit_evts[0]["threshold_mb"] == 1024
        assert "nothing resident and OS dedicated memory" in exit_evts[0]["reason"]
        print("  [PASS] nothing resident and over threshold exits after grace in real serve loop")

    # Case 2: A job arriving inside the grace cancels the exit
    cmd_q2: _queue.Queue = _queue.Queue()
    evt_q2: _queue.Queue = _queue.Queue()
    worker2, emitted2 = _setup_mock_worker(cmd_q2, evt_q2)
    worker2.run_job = MagicMock()

    with patch("app.engine.worker.kill_orphan_workers", return_value=[]), \
         patch("app.engine.rocm_pacing.last_process_dedicated_mb", 2500.0), \
         patch("app.engine.rocm_pacing.dedicated_sampled", True), \
         patch.object(config, "NATIVE_PREJOB_WORKER_RECYCLE_MB", 1024, create=True), \
         patch.object(config, "POST_UNLOAD_WORKER_EXIT_GRACE_S", 1.0, create=True):

        serve_thread2 = threading.Thread(target=worker2.serve, daemon=True)
        serve_thread2.start()
        _wait_for_event(emitted2, "worker_ready")

        cmd_q2.put({"cmd": "unload"})
        _wait_for_event(emitted2, "manual_unload")
        assert worker2._post_unload_exit_deadline is not None, "Grace deadline must be armed"

        # A job arrives inside the 1.0s grace period
        cmd_q2.put({"cmd": "generate", "job_id": "job_cancel_grace", "sent_at": time.perf_counter()})
        t0 = time.time()
        while worker2._post_unload_exit_deadline is not None and time.time() - t0 < 2.0:
            time.sleep(0.01)

        assert worker2._post_unload_exit_deadline is None, "Job inside grace must clear _post_unload_exit_deadline"

        # Shut down worker cleanly
        cmd_q2.put({"cmd": "shutdown"})
        serve_thread2.join(timeout=2.0)
        assert not serve_thread2.is_alive()

        exit_evts2 = [e for e in emitted2 if e.get("event") == "worker_post_unload_exit"]
        assert len(exit_evts2) == 0, "No exit event should be emitted when job cancels grace"
        print("  [PASS] a job arriving inside the grace cancels the exit")

    # Case 3: Resident model never exits (ZCode-1 note D assert)
    cmd_q3: _queue.Queue = _queue.Queue()
    evt_q3: _queue.Queue = _queue.Queue()
    worker3, emitted3 = _setup_mock_worker(cmd_q3, evt_q3)
    worker3._pipeline_cache.key = "ltx25_distilled"  # Resident model!

    with patch("app.engine.worker.kill_orphan_workers", return_value=[]), \
         patch("app.engine.rocm_pacing.last_process_dedicated_mb", 4000.0), \
         patch("app.engine.rocm_pacing.dedicated_sampled", True), \
         patch.object(config, "NATIVE_PREJOB_WORKER_RECYCLE_MB", 1024, create=True), \
         patch.object(config, "POST_UNLOAD_WORKER_EXIT_GRACE_S", 0.05, create=True):

        serve_thread3 = threading.Thread(target=worker3.serve, daemon=True)
        serve_thread3.start()
        _wait_for_event(emitted3, "worker_ready")

        # Unload with resident key does not arm exit
        cmd_q3.put({"cmd": "unload"})
        _wait_for_event(emitted3, "manual_unload")
        assert worker3._post_unload_exit_deadline is None, "Unload with resident model must not arm exit"

        # Even if a deadline was set and expired, resident model check in except Empty clears it without exit
        worker3._post_unload_exit_deadline = time.monotonic() - 1.0
        time.sleep(0.6)  # Allow Empty timeout in serve loop to evaluate

        assert serve_thread3.is_alive(), "Worker must stay alive when resident model is present"
        assert worker3._post_unload_exit_deadline is None, "Expired deadline must be cleared without exit"

        exit_evts3 = [e for e in emitted3 if e.get("event") == "worker_post_unload_exit"]
        assert len(exit_evts3) == 0, "Resident model must NEVER exit"
        print("  [PASS] resident model never exits (asserted with resident key and expired deadline)")

        cmd_q3.put({"cmd": "shutdown"})
        serve_thread3.join(timeout=2.0)

    # Case 4: Below threshold never exits
    cmd_q4: _queue.Queue = _queue.Queue()
    evt_q4: _queue.Queue = _queue.Queue()
    worker4, emitted4 = _setup_mock_worker(cmd_q4, evt_q4)

    with patch("app.engine.worker.kill_orphan_workers", return_value=[]), \
         patch("app.engine.rocm_pacing.last_process_dedicated_mb", 600.0), \
         patch("app.engine.rocm_pacing.dedicated_sampled", True), \
         patch.object(config, "NATIVE_PREJOB_WORKER_RECYCLE_MB", 1024, create=True), \
         patch.object(config, "POST_UNLOAD_WORKER_EXIT_GRACE_S", 0.05, create=True):

        serve_thread4 = threading.Thread(target=worker4.serve, daemon=True)
        serve_thread4.start()
        _wait_for_event(emitted4, "worker_ready")

        cmd_q4.put({"cmd": "unload"})
        _wait_for_event(emitted4, "manual_unload")
        assert worker4._post_unload_exit_deadline is None, "Below threshold must not arm grace exit"

        worker4._post_unload_exit_deadline = time.monotonic() - 1.0
        time.sleep(0.6)

        assert serve_thread4.is_alive(), "Worker must stay alive when below threshold"
        assert worker4._post_unload_exit_deadline is None

        exit_evts4 = [e for e in emitted4 if e.get("event") == "worker_post_unload_exit"]
        assert len(exit_evts4) == 0, "Below threshold must never exit"
        print("  [PASS] below threshold never exits")

        cmd_q4.put({"cmd": "shutdown"})
        serve_thread4.join(timeout=2.0)


def test_part_b_manual_unload_os_mb():
    print("Testing Part (b) manual unload reporting vram_after_os_mb...")
    cmd_q = _queue.Queue()
    evt_q = _queue.Queue()
    worker, emitted = _setup_mock_worker(cmd_q, evt_q)

    with patch("app.engine.rocm_pacing.last_process_dedicated_mb", 1850.5), \
         patch("app.engine.rocm_pacing.dedicated_sampled", True):
        worker._manual_unload()

    unload_evts = [e for e in emitted if e.get("event") == "manual_unload"]
    assert len(unload_evts) == 1
    assert unload_evts[0].get("vram_after_os_mb") == 1850.5
    print("  [PASS] manual_unload emitted vram_after_os_mb")


def main():
    test_grace_exit_scripted_loop()
    test_part_b_manual_unload_os_mb()
    print("\nALL Z-412 PART (C) AND (B) PROBE CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

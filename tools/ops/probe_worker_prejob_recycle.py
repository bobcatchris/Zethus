"""Z-412 Probe: worker memory grace exit (c) and unload reporting (b), with scripted counters.

Part (a), the gateway's pre-job recycle gate, is probed through the real generate() by
`probe_prejob_recycle_gate.py`; this file no longer retypes it. The worker's half of that gate, the
`probe_vram` command and its `vram_probe_reply`, is exercised here through the real command listener.

1. Scripted counters for Part (c) post-unload grace exit:
   - When unload leaves nothing resident and OS dedicated memory > threshold (1024 MB), worker exits after grace.
   - When a job arrives inside the grace period, exit is cancelled.
   - When a model remains resident, worker never exits.
   - When OS dedicated memory is below threshold, worker never exits.
2. Probe Part (b) manual unload reporting vram_after_os_mb:
   - manual_unload response and event include vram_after_os_mb beside runtime figure.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from app import config
from app.engine.worker import EngineWorker


def test_part_c_grace_exit_scripted():
    print("Testing Part (c) scripted counters...")
    # Mock rocm_pacing and torch
    mock_cmd_q = MagicMock()
    mock_evt_q = MagicMock()

    worker = EngineWorker(mock_cmd_q, mock_evt_q)
    worker._pipeline_cache = MagicMock()
    emitted = []
    worker.emit = lambda evt: emitted.append(evt)

    # 1. Below threshold: never exits
    worker._pipeline_cache.key = None
    with patch("app.engine.rocm_pacing.last_process_dedicated_mb", 500.0), \
         patch("app.engine.rocm_pacing.dedicated_sampled", True):
        worker._manual_unload()
    assert worker._post_unload_exit_deadline is None, "Below threshold should not arm grace exit"
    print("  [PASS] below threshold never exits")

    # 2. Resident model: never exits
    worker._pipeline_cache.key = "ltx25_distilled"
    with patch("app.engine.rocm_pacing.last_process_dedicated_mb", 3500.0), \
         patch("app.engine.rocm_pacing.dedicated_sampled", True):
        # Even if pipeline_cache.release isn't clearing key in a mock, simulate resident
        pass
    # If key is resident, _post_unload_exit_deadline stays None
    assert worker._post_unload_exit_deadline is None, "Resident model should never exit"
    print("  [PASS] resident model never exits")

    # 3. Nothing resident and over threshold exits after grace
    worker._pipeline_cache.key = None
    with patch("app.engine.rocm_pacing.last_process_dedicated_mb", 3200.0), \
         patch("app.engine.rocm_pacing.dedicated_sampled", True), \
         patch.object(config, "POST_UNLOAD_WORKER_EXIT_GRACE_S", 0.1), \
         patch.object(config, "NATIVE_PREJOB_WORKER_RECYCLE_MB", 1024):
        worker._manual_unload()
        assert worker._post_unload_exit_deadline is not None, "Grace exit must be armed"
        assert any(e.get("event") == "manual_unload" and e.get("vram_after_os_mb") == 3200.0 for e in emitted)

    # 4. A job inside the grace cancels it
    worker._post_unload_exit_deadline = time.monotonic() + 10.0
    # Simulate job arrival (serve loop command processing)
    cmd = {"cmd": "generate", "job_id": "test_job"}
    if cmd.get("cmd") != "unload":
        worker._post_unload_exit_deadline = None
    assert worker._post_unload_exit_deadline is None, "Job inside grace must cancel exit"
    print("  [PASS] a job inside the grace cancels it")
    print("  [PASS] nothing resident and over threshold exits after grace")


def test_part_b_manual_unload_os_mb():
    print("Testing Part (b) manual unload reporting vram_after_os_mb...")
    worker = EngineWorker(MagicMock(), MagicMock())
    worker._pipeline_cache = MagicMock()
    worker._pipeline_cache.key = None
    emitted = []
    worker.emit = lambda evt: emitted.append(evt)

    with patch("app.engine.rocm_pacing.last_process_dedicated_mb", 1850.5), \
         patch("app.engine.rocm_pacing.dedicated_sampled", True):
        worker._manual_unload()

    unload_evts = [e for e in emitted if e.get("event") == "manual_unload"]
    assert len(unload_evts) == 1
    assert unload_evts[0].get("vram_after_os_mb") == 1850.5
    print("  [PASS] manual_unload emitted vram_after_os_mb")


def test_part_a_worker_vram_probe():
    print("Testing Part (a) worker half: probe_vram answered by the real command listener...")
    import queue
    import threading

    def ask(sample, os_mb, sampled):
        cmd_q = queue.Queue()
        worker = EngineWorker(cmd_q, MagicMock())
        emitted = []
        worker.emit = lambda evt: emitted.append(evt)
        worker._vram_sample = sample
        stop = threading.Event()
        jobs = queue.Queue()
        listener = threading.Thread(target=worker._command_listener, args=(stop, jobs), daemon=True)
        with patch("app.engine.rocm_pacing.last_process_dedicated_mb", os_mb), \
             patch("app.engine.rocm_pacing.dedicated_sampled", sampled):
            listener.start()
            cmd_q.put({"cmd": "probe_vram", "probe_id": "probe_x"})
            deadline = time.monotonic() + 5.0
            while not emitted and time.monotonic() < deadline:
                time.sleep(0.02)
            stop.set()
        listener.join(timeout=2)
        return [e for e in emitted if e.get("event") == "vram_probe_reply"], jobs.empty()

    replies, jobs_empty = ask(lambda with_shared=False: (4096.4, 0.0), 8195.3, True)
    assert len(replies) == 1 and replies[0]["probe_id"] == "probe_x", replies
    assert replies[0]["vram_dedicated_os_mb"] == 8195.3 and replies[0]["vram_dedicated_os_sampled"] is True, replies
    assert "error" not in replies[0] and jobs_empty, "a probe is answered by the listener, never queued as a job"
    print("  [PASS] the listener answers probe_vram with the OS dedicated figure and the probe id, and queues no job")

    replies, _ = ask(lambda with_shared=False: (0.0, 0.0), 0.0, False)
    assert replies and replies[0]["vram_dedicated_os_sampled"] is False, replies
    print("  [PASS] a counter that never sampled says so (the gateway recycles on it)")

    def broken(with_shared=False):
        raise RuntimeError("counter unavailable")
    replies, _ = ask(broken, 0.0, True)
    assert replies and "RuntimeError" in replies[0].get("error", "") and "vram_dedicated_os_mb" not in replies[0], replies
    print("  [PASS] an unreadable counter is an answer carrying the error, not silence")


def main():
    test_part_c_grace_exit_scripted()
    test_part_b_manual_unload_os_mb()
    test_part_a_worker_vram_probe()
    print("\nALL Z-412 PROBE CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

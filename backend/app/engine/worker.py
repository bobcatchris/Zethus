"""Zethus Core Engine: the isolated PyTorch/ROCm worker process.

Runs in its own OS process, holding the GPU exclusively: the FastAPI gateway in
``app.main`` never imports torch (it stays responsive at 60 fps no matter what
the silicon does) and talks to this worker through two multiprocessing queues:

* command queue (in):  ``{"cmd": "generate"|"cancel"|"benchmark"|"shutdown", ...}``
* event queue (out):   job lifecycle events, PRD 6.2 ``step_progress`` packets,
                       latent preview frames, VRAM telemetry, benchmark results.

Hardware rules enforced here (PRD 5.2 / 5.3, AGENTS.md Rule 1):

* **ZethusHardwareLock** — a file-based mutex under %LOCALAPPDATA%\\Zethus; a
  job or benchmark starts only while it is held, so strictly one GPU run is
  alive at any time. A stale lock (owning PID gone) is reclaimed.
* **Orphan watchdog** — before acquiring, any surviving worker process from a
  previous backend run is terminated by PID.
* **Sub-250 ms cancellation** — ``cancel`` raises a flag that is polled inside
  ``rocm_pacing.flush()`` at launch-chunk granularity (7-20 ms); the loop
  unwinds, scratchpad VRAM is released with ``empty_cache()`` and the worker
  process stays alive for the next job.
* **VRAM guard** — a monitor thread samples dedicated + shared GPU memory; a
  dedicated allocation above the 20.8 GB cap or any shared-memory spill
  (strictly 0.0 MB allowed) auto-cancels the job as a failed test.

The real DiT/VAE model factories arrive in a later milestone (per the roadmap).
Until they land, ``generate`` runs the *synthetic paced pipeline*: real dense
BF16 GEMM traffic shaped like a DiT forward (so pacing, telemetry, cancel and
the VRAM guard are exercised on the actual silicon), and ``benchmark`` is the
Milestone-1 acceptance GEMM: dense BF16 throughput that must reach >= 103
TFLOP/s with 0.0 MB shared memory.
"""
from __future__ import annotations

import gc
import logging
import os
import queue as _queue
import sys
import threading
import time
import uuid

try:
    import psutil
except ImportError:      # only needed for the watchdog / lock liveness; degraded without it
    psutil = None

from .. import config
from . import engine_bridge
from . import event_relay
from . import shared_accounting

logger = logging.getLogger(__name__)   # Z-306: the terminal-event drop path used an undefined name

# ROCm/MIOpen/AOTriton flags must be in the environment before torch initializes CUDA
# in this process; this call is torch-free and idempotent.
engine_bridge.set_environment_defaults()

# ---------------------------------------------------------------------------
# ZethusHardwareLock — file mutex, strictly one GPU run at a time (torch-free)
# ---------------------------------------------------------------------------
_LOCK_DIR = os.path.join(os.environ.get("LOCALAPPDATA", config.BACKEND_ROOT), "Zethus")


class ZethusHardwareLock:
    """Cross-process mutex guarding every generation / benchmark run.

    The lock file is created with O_CREAT|O_EXCL and holds the owner's PID plus
    a heartbeat timestamp. An abandoned lock (process gone) is reclaimed, so a
    crashed worker never wedges the backend; a lock held by a live process makes
    acquisition fail fast with the holder's PID for the API to report.
    """

    def __init__(self, name: str = config.HARDWARE_LOCK_NAME):
        self.name = name
        self.path = os.path.join(_LOCK_DIR, f"{name}.lock")
        self._fd = None
        os.makedirs(_LOCK_DIR, exist_ok=True)

    @staticmethod
    def _pid_alive(pid: int) -> bool:
        if pid <= 0:
            return False
        if psutil is not None:
            try:
                return psutil.Process(pid).is_running()
            except psutil.Error:
                return False
        try:                                    # fall back to the OS signal probe
            os.kill(pid, 0)
            return True
        except OSError:
            return False

    def try_acquire(self) -> bool:
        for _attempt in range(2):
            try:
                self._fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(self._fd, f"{os.getpid()} {time.time():.3f}".encode())
                return True
            except FileExistsError:
                holder = self.holder_pid()
                if holder is None or not self._pid_alive(holder):
                    self._steal()               # abandoned lock: reclaim and retry
                    continue
                return False
        return False

    def holder_pid(self):
        try:
            with open(self.path, "r") as fh:
                return int(fh.read().split()[0])
        except (OSError, ValueError, IndexError):
            return None

    def _steal(self):
        try:
            os.remove(self.path)
        except OSError:
            pass

    def release(self):
        if self._fd is not None:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None
            self._steal()

    @property
    def held(self) -> bool:
        return self._fd is not None

    def status(self) -> dict:
        holder = self.holder_pid()
        return {
            "lock": self.name,
            "held_by": holder if (holder is not None and self._pid_alive(holder)) else None,
            "held_by_me": self.held,
        }


# ---------------------------------------------------------------------------
# Orphan watchdog (torch-free) — AGENTS.md Rule 1 cleanup
# ---------------------------------------------------------------------------
def _worker_registry_path() -> str:
    return os.path.join(_LOCK_DIR, "workers.pids")


def _register_worker_pid(pid: int):
    """Append this worker's PID to the registry; spawn-context children have an anonymous
    command line (`python -c from multiprocessing.spawn import spawn_main ...`), so the only
    reliable way back to them is the registry itself."""
    try:
        os.makedirs(_LOCK_DIR, exist_ok=True)
        with open(_worker_registry_path(), "a") as fh:
            fh.write(f"{pid}\n")
    except OSError:
        pass


def registered_worker_pids() -> set:
    """The PIDs every `EngineWorker.serve` has registered (Z-375: the gateway's door check leaves a registered worker to the
    worker's own orphan cleanup instead of refusing for it)."""
    try:
        with open(_worker_registry_path(), "r") as fh:
            return {int(line.strip()) for line in fh if line.strip().isdigit()}
    except OSError:
        return set()


def _unregister_worker_pid(pid: int):
    try:
        with open(_worker_registry_path(), "r") as fh:
            pids = [line.strip() for line in fh if line.strip()]
        with open(_worker_registry_path(), "w") as fh:
            fh.write("\n".join(p for p in pids if p != str(pid)) + ("\n" if pids else ""))
    except OSError:
        pass


def kill_orphan_workers(exclude_pids=()) -> list:
    """Terminate leftover engine worker processes from previous backend runs.

    Two identification paths:
    * the PID registry (authoritative: every ``EngineWorker.serve`` writes its PID there),
      matched against the process table and pruned of dead entries;
    * a command-line scan for ``app.engine.worker`` (standalone debug runs).

    The current process, ``exclude_pids`` (the live worker and this backend's own PID) and
    workers of *other live backends* (still present in someone's registry and whose parent
    gateway is alive) survive; a registered worker whose parent is gone is an orphan by
    definition. Returns the PIDs killed.
    """
    if psutil is None:
        return []
    me = os.getpid()
    excluded = set(exclude_pids) | {me}
    marker = "app.engine.worker"
    candidates: set[int] = set()

    registry_path = _worker_registry_path()
    try:
        with open(registry_path, "r") as fh:
            registered = {int(p) for p in (line.strip() for line in fh) if p.isdigit()}
    except (OSError, ValueError):
        registered = set()

    for proc in psutil.process_iter(["pid", "cmdline", "ppid"]):
        try:
            if proc.info["pid"] in excluded:
                continue
            cmdline = " ".join(proc.info.get("cmdline") or [])
            if marker in cmdline or proc.info["pid"] in registered:
                candidates.add(proc.info["pid"])
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue

    # prune dead (and our own) entries from the registry; other live backends' workers stay
    # registered so their own cleanups can still find them
    alive_registered = {p for p in registered if psutil.pid_exists(p)}
    try:
        with open(registry_path, "w") as fh:
            for p in sorted(alive_registered - excluded):
                fh.write(f"{p}\n")
    except OSError:
        pass

    killed = []
    for pid in candidates:
        try:
            proc = psutil.Process(pid)
            # a registered worker whose *backend gateway is still alive* belongs to that backend:
            # only parentless spawns (their gateway died) and standalone runs are orphans
            parent = proc.parent()
            if pid in registered and parent is not None and parent.is_running() and "python" in (parent.name() or "").lower():
                continue
            proc.terminate()
            killed.append(pid)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    if killed:
        procs = [psutil.Process(p) for p in killed if psutil.pid_exists(p)]
        _gone, alive = psutil.wait_procs(procs, timeout=3)
        for proc in alive:                      # terminate refused: last resort
            try:
                proc.kill()
            except psutil.Error:
                pass
    return killed


# ---------------------------------------------------------------------------
# The engine worker loop
# ---------------------------------------------------------------------------
# Z-416: how often a Prompt+ job that is busy but silent tells the gateway it is alive. The gateway waits on a
# job's PROGRESS (``TelemetryHub.await_progress``, idle bound 90 s, main.py ``ENHANCE_IDLE_S``); the language
# model's weight load reports one stage and then nothing for as long as the load takes, and a cold load after a
# worker respawn took 106.7 s - longer than the bound, so the gateway answered 504 and cancelled a job that was
# working. Read at call time so a probe can shorten it.
ENHANCE_HEARTBEAT_S = 10.0


class _ProgressHeartbeat:
    """Tells the gateway a job is still alive while its worker thread is busy and silent.

    A context manager: a side thread re-emits the job's last stage every ``interval_s`` until the block
    ends - normally, by an exception, or because the job's cancel flag was seen (a cancelled job must not
    keep announcing itself). It proves the worker process is alive, not that the load is progressing: the
    gateway's idle bound still ends a job whose worker has stopped speaking altogether, and its ceiling
    still ends a load that never finishes."""

    def __init__(self, emit, job_id, cancel_flag=None, interval_s: float | None = None,
                 stage: str = "Prompt+: starting") -> None:
        self._emit = emit
        self._job_id = job_id
        self._cancel_flag = cancel_flag
        self._interval_s = float(ENHANCE_HEARTBEAT_S if interval_s is None else interval_s)
        self.stage = stage
        self.beats = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._started_at = 0.0

    def _cancelled(self) -> bool:
        return self._cancel_flag is not None and self._cancel_flag.is_set()

    def _run(self) -> None:
        while not self._stop.wait(self._interval_s):
            if self._cancelled():
                return
            self.beats += 1
            try:
                self._emit({"event": "stage_changed", "job_id": self._job_id, "heartbeat": True,
                            "stage": f"{self.stage} (still working, {time.monotonic() - self._started_at:.0f} s)"})
            except Exception:                    # a heartbeat must never break the job it watches
                pass

    def __enter__(self) -> "_ProgressHeartbeat":
        self._started_at = time.monotonic()
        self._thread = threading.Thread(target=self._run, name="enhance-heartbeat", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc_info) -> bool:
        # joined BEFORE the job's terminal event is emitted: the relay's retained-terminal slot is not
        # a thread-safe structure, and the heartbeat is the only second writer
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        return False


class JobCancelled(Exception):
    """A generation was cancelled through its cancel flag."""


def _resolve_outputs_path(source: str) -> str:
    """Accept an absolute path or an /outputs/... URL and return the disk path."""
    if source.startswith("/outputs/"):
        return str(config.OUTPUTS_ROOT / source[len("/outputs/"):])
    return source


COMMAND_LISTENER_JOIN_S = 1.0     # Z-425: how long serve() waits for the command listener to leave cmd_q.get() (one get is 0.25 s)


class EngineWorker:
    """Owns the GPU. One instance per worker process; jobs run strictly in sequence."""

    def __init__(self, cmd_q, evt_q):
        self.cmd_q = cmd_q
        self.evt_q = evt_q
        # Z-337: terminal events go through the relay, which retains one the queue cannot take
        # instead of dropping it (event_relay.py holds the rule and is probed on the CPU).
        self._relay = event_relay.TerminalRelay(evt_q)
        self.lock = ZethusHardwareLock()
        self.active_job = None
        self._cancel_flags = {}                 # job_id -> threading.Event
        self._cancel_set_at = {}                # job_id -> perf_counter() when the flag was set
        self._pre_cancelled = set()             # jobs cancelled before run_job registered their flag
        self._shared_vram_mb = 0.0              # last shared-memory sample (refreshed by the monitor thread)
        self._shared_lock = threading.Lock()
        self._torch = None
        self._monitor_stop = threading.Event()
        self._pipeline_cache = engine_bridge.PipelineCache()
        self._idle_demoted = False              # Z-189/D6: the 180 s demote already ran this idle period
        self._prewarm_busy = False              # one prewarm at a time (Z-189/D6 prewarm)
        self._pending_settings: dict = {}        # asked by the studio, applied at the next job start (Z-050)
        self._idle_vram_at = 0.0                 # last idle VRAM sample (the OS figure only a job used to publish)
        self._idle_vram_inflight = False
        self._core_job = None                   # Z-298: the job whose route (native or hybrid) puts the core's shared memory on the guard's hook
        self._core_guard = None                 # that job's shared_accounting.CoreGuard
        self._core_reading_logged = False       # Z-333: the first core reading is logged once per job
        self._active_interrupt = None           # set while a real pipeline runs: sets its _interrupt flag
        self._last_active_time = time.monotonic()   # Z-034: the idle-unload clock restarts with every job
        self._post_unload_exit_deadline: float | None = None  # Z-412 (c): grace exit deadline after unload
        self._exit_cancelled_by_job = False     # Z-649 (a): a job arrived inside the grace and cancelled it; re-arm at its teardown


    # ---- plumbing ---------------------------------------------------------
    def emit(self, event: dict):
        event.setdefault("ts", time.time())
        # Z-132: every event states the engine's active modes and the last WDDM figures, so any single
        # event in a receipt tells what was configured and what the OS charges the card. Module-global
        # reads only - emit() is on the per-step path and must stay free of I/O.
        event.setdefault("attention", config.attention_mode())
        event.setdefault("memory_profile", config.MEMORY_PROFILE)
        event.setdefault("memory_profile_layer", config.MEMORY_PROFILE_LAYER)
        try:
            from . import rocm_pacing
            event.setdefault("vram_dedicated_os_mb", round(rocm_pacing.last_process_dedicated_mb, 1))
            event.setdefault("vram_shared_process_mb", round(rocm_pacing.last_process_shared_mb, 1))
            # a Linux AMD host: the raw GTT and evicted-VRAM readings, and the statement that the spill beside them is not judged
            # (empty everywhere else, so no other host's events change shape)
            for key, value in getattr(rocm_pacing, "amd_vram_stamp", dict)().items():
                event.setdefault(key, value)
        except Exception:                       # a telemetry stamp must never break the event
            pass
        is_terminal = (event.get("event") if isinstance(event, dict) else "") in (
            "job_completed", "job_failed", "job_cancelled", "job_rejected", "job_released"
        )
        self._relay.deliver(event, is_terminal)

    def new_job_id(self) -> str:
        return config.JOB_ID_PREFIX + uuid.uuid4().hex[:12]

    # ---- lazy heavy imports ----------------------------------------------
    def torch(self):
        if self._torch is None:
            import torch
            self._torch = torch
        return self._torch

    # ---- hardware setup ---------------------------------------------------
    def describe_gpu(self) -> dict:
        """What this machine is (Z-052), read once in the worker because the gateway never imports torch.

        The VRAM cap is the card's own: 2 GB left to the desktop and never above 85 % of what is
        installed, which keeps the guard honest on a 12, 16, 24 or 48 GB card. ``ZETHUS_VRAM_CAP_MB``
        still pins it. The attention list is what this build can actually run here, so the studio does
        not offer Veda on a card whose kernels are missing."""
        torch = self.torch()
        props = torch.cuda.get_device_properties(0)
        total_mb = round(props.total_memory / (1024 * 1024), 1)
        hip = torch.version.hip
        cuda = torch.version.cuda
        vendor = "AMD" if hip else ("NVIDIA" if cuda else "other")
        backend = "rocm" if hip else ("cuda" if cuda else "cpu")
        modes = ["auto", "flash", "sdpa"]
        try:
            from shared.attention import ATTENTION_MODE_AVAILABILITY
            modes = ["auto"] + [m for m in ("veda", "flash", "sage", "sdpa")
                                if ATTENTION_MODE_AVAILABILITY.get(m, {}).get("supported", m in ("flash", "sdpa"))]
        except Exception:
            pass
        # "flash" on ROCm resolves to the from-scratch WMMA kernel; elsewhere the portable path is the
        # one that cannot crash (owner msg-010: a non-RDNA3 card falls back to SDPA)
        platform = "flash" if (hip and engine_bridge.rocm_flash_supported(str(getattr(props, "gcnArchName", "")))) else "sdpa"
        config.set_platform_attention(platform)
        cap = config.set_vram_cap_from_total(total_mb)
        return {
            "gpu": props.name,
            "total_vram_mb": total_mb,
            "vram_cap_mb": cap,
            # owner msg-55/57: where the guard cancels (device-wide used memory): on a Linux host the line where the card has less than
            # ``config.VRAM_GUARD_FREE_MB`` left, the cap itself everywhere else
            "vram_guard_limit_mb": config.vram_guard_limit_mb(),
            "vendor": vendor,
            "backend": backend,
            "torch": torch.__version__,
            "hip": hip,
            "cuda": cuda,
            "cuda_available": torch.cuda.is_available(),
            "attention_modes": modes,
            "settings": self._settings_view(),
        }

    # ---- VRAM guard monitor ----------------------------------------------
    def _vram_sample(self, with_shared: bool = False):
        """(dedicated_used_mb, shared_mb). Dedicated comes from torch's mem_get_info (fast, safe in the
        step loop); shared from the Windows performance counter (a ~0.5 s PowerShell round trip), so it
        is only refreshed by the monitor thread and served from cache here."""
        torch = self.torch()
        free, total = torch.cuda.mem_get_info()
        used_mb = (total - free) / (1024 * 1024)
        if with_shared:
            from . import rocm_pacing
            _used, _total, shared = rocm_pacing.vram_probe()
            with self._shared_lock:
                self._shared_vram_mb = shared
        with self._shared_lock:
            shared = self._shared_vram_mb
        return used_mb, shared

    def _shared_probe_loop(self, job_id: str):
        """Refresh the cached shared-memory reading back to back. The Windows counter query is a ~1.5 s PowerShell round trip, so it
        runs beside the monitor instead of inside it: dedicated VRAM keeps its 1 Hz sampling and the guard reads the freshest value."""
        while not self._monitor_stop.is_set() and self.active_job == job_id:
            try:
                self._vram_sample(with_shared=True)
            except Exception:
                pass
            self._monitor_stop.wait(0.25)

    def _arm_core_guard(self, job_id):
        """Put the native core's shared GPU memory on the guard's hook for this job (Z-298). Called when the job's route comes back native or hybrid: the core is then the
        process holding the memory, and rule 4 binds it as it binds this one. A legacy route never arms it. The guard starts here, so a reading taken before this
        point, an earlier job's included, is never counted."""
        if job_id and job_id == self.active_job and self._core_job != job_id:
            from . import rocm_pacing
            # a Linux AMD host judges the core's evicted VRAM (docs/AMD_LINUX_CELL.md section 4); every other host its OS shared GPU memory
            figure = shared_accounting.CoreGuard.EVICTED if rocm_pacing.spill_is_evicted_vram() else shared_accounting.CoreGuard.SHARED
            self._core_guard = shared_accounting.CoreGuard(time.monotonic(), figure=figure, await_core=True)
            self._core_job = job_id
            print(f"[core_guard] armed for {job_id}", flush=True)   # Z-333: the receipt cannot show the arm without this line

    def _core_probe_loop(self, job_id: str):
        """Query the native core's OS counters while this job's route has the core on the hook (Z-298). The query is a ~1.5 s PowerShell round trip (rate-limited to
        one per CORE_MIN_QUERY_INTERVAL_S inside rocm_pacing), so it runs beside the monitor and the 1 Hz tick only reads the cached reading and its age."""
        from . import rocm_pacing
        while not self._monitor_stop.is_set() and self.active_job == job_id:
            if self._core_job == job_id:
                before = rocm_pacing.core_query_seq
                try:
                    rocm_pacing.core_gpu_memory_mb()
                except Exception:                          # a telemetry probe must never end the job; the reading just ages
                    pass
                if rocm_pacing.core_query_seq != before and not self._core_reading_logged:
                    self._core_reading_logged = True         # Z-333: one line at the first reading, so the log shows the guard saw the core
                    judged = "evicted VRAM" if rocm_pacing.spill_is_evicted_vram() else "shared"
                    print(f"[core_guard] first core reading: dedicated {rocm_pacing.last_core_dedicated_mb:.1f} MB, "
                          f"{judged} {rocm_pacing.last_core_shared_mb:.1f} MB", flush=True)
            self._monitor_stop.wait(0.5)

    def _vram_monitor(self, job_id: str):
        """Sample VRAM for the running job; a cap breach or shared spill auto-cancels it (PRD 5.1)."""
        threading.Thread(target=self._shared_probe_loop, args=(job_id,), daemon=True).start()
        threading.Thread(target=self._core_probe_loop, args=(job_id,), daemon=True).start()
        torch = self.torch()
        while not self._monitor_stop.wait(1.0):
            if self.active_job != job_id:
                return
            try:
                used_mb, shared_mb = self._vram_sample()
            except Exception:
                continue
            # Z-183/P0-5: the runtime's own device view peaks (torch allocated/reserved), so the
            # OS-vs-runtime offset in a receipt is a number, not an assumption
            try:
                alloc_mb = torch.cuda.memory_allocated() / (1024 * 1024)
                resv_mb = torch.cuda.memory_reserved() / (1024 * 1024)
            except Exception:
                alloc_mb = resv_mb = 0.0
            self._job_alloc_peak_mb = max(getattr(self, "_job_alloc_peak_mb", 0.0), alloc_mb)
            self._job_reserved_peak_mb = max(getattr(self, "_job_reserved_peak_mb", 0.0), resv_mb)
            from . import rocm_pacing
            # vram_shared_mb is the spill the guard judges (0.0 when healthy); the raw readings ride along for diagnosis
            os_dedicated = rocm_pacing.last_process_dedicated_mb
            effective_used = max(used_mb, os_dedicated)   # Z-089: the runtime view ignores other WDDM holds; judge the larger
            # Z-298: on a native or hybrid route the core holds the memory, so its OS shared figure is judged here too, by the cell judge's own formula
            # (shared_accounting.CoreGuard); the reading is the probe thread's cached one, and this tick queries nothing
            guard = self._core_guard if self._core_job == job_id else None
            core_verdict = guard.judge(rocm_pacing.core_reading(), time.monotonic()) if guard is not None else None
            # Z-343 condition 5: the cold text encode runs in a child, so its own reading is the only
            # one the guard can judge for that work. Fold it into this job's vram event, stamped with
            # its source; `pop` so it is counted once, not on every tick.
            vram_event = {"event": "vram", "job_id": job_id, "vram_dedicated_mb": round(used_mb, 1),
                       "vram_dedicated_os_mb": round(os_dedicated, 1),
                       # the key is always present (the guard's contract); this flag says
                       # whether the counter was ever read, so a 0.0 before the first
                       # sample is not mistaken for a measurement
                       "vram_dedicated_os_sampled": rocm_pacing.dedicated_sampled,
                       "vram_shared_mb": round(shared_mb, 3),
                       "vram_shared_process_mb": round(rocm_pacing.last_process_shared_mb, 1),
                       "vram_shared_system_mb": round(rocm_pacing.last_system_shared_mb, 1),
                       "vram_pinned_registered_mb": rocm_pacing.pinned_registered_mb(),
                       "vram_pinned_allocator_mb": rocm_pacing.pinned_allocator_mb(),
                       "vram_shared_allowance_mb": round(rocm_pacing.last_shared_allowance_mb, 1),
                       # Z-143: the native core's own WDDM footprint beside the engine's, when a core is live
                       **rocm_pacing.core_vram_stamp(query=guard is None),
                       # Z-298: the guard's verdict on the core: its state (awaiting, clean, over, breach, or unmeasured when the reading is too old
                       # to judge), the excess the formula read, how many successive readings were over, and the age of the reading
                       **(shared_accounting.core_event_fields(core_verdict) if core_verdict is not None
                          else {"core_guard": "unarmed"})}   # Z-333: no guard on this job, said on every tick
            # Z-363: the child's judged peak is taken BEFORE the guard's test, so a spill the child
            # reported is judged by the same rule the worker's own line is - the fold used to run
            # after this test and change only the emitted dict, which made a child's spill
            # unguardable by construction (ZCode-2).
            child_spill = engine_bridge.pop_child_spill(job_id)
            child_judged = engine_bridge.encode_child.judged_peak_of(child_spill)
            self.emit(engine_bridge.encode_child.fold_into_vram(vram_event, child_spill))
            shared_over = max(shared_mb, child_judged) > config.VRAM_SHARED_LIMIT_MB
            core_breach = core_verdict is not None and core_verdict["breach"]
            # owner msg-55/57: on a Linux host the line is where the card is out of room, less than config.VRAM_GUARD_FREE_MB free (config.vram_guard_limit_mb),
            # not the rule's cap; everywhere else (Windows, a pinned cap, ZETHUS_LIVE_VRAM=0) the two are the same number and this is the test it always was
            limit_mb = config.vram_guard_limit_mb()
            breach = (effective_used > limit_mb + 128        # one measurement interval of slack for the DWM's own traffic
                      or shared_over or core_breach)
            if breach:
                if shared_over:
                    # `spill_figure()` is "shared GPU memory" everywhere but on a Linux AMD host, where the spill is the evicted VRAM
                    reason = "%s spill: %.1f MB (limit 0.0 MB)" % (rocm_pacing.spill_figure(), shared_mb)
                elif core_breach:
                    reason = core_verdict["reason"]                  # names the process, the 80 MB as a contract bound, and the readings
                elif limit_mb != config.VRAM_DEDICATED_CAP_MB:
                    reason = ("dedicated VRAM %.0f MB above the %.0f MB limit (the card has less than %d MB free; runtime view %.0f MB)"
                              % (effective_used, limit_mb, config.VRAM_GUARD_FREE_MB, used_mb))
                else:
                    reason = ("dedicated VRAM %.0f MB above the %.0f MB cap (runtime view %.0f MB)"
                              % (effective_used, config.VRAM_DEDICATED_CAP_MB, used_mb))
                # `process` is whose counter breached: this worker's shared spill, the core's shared spill, or the card's dedicated cap
                # (the dedicated figure is the device-wide view, the core's footprint included, so no single process holds it)
                self.emit({"event": "vram_violation", "job_id": job_id, "reason": reason,
                           "process": "worker" if shared_over else ("core" if core_breach else "card"),
                           "vram_dedicated_mb": round(used_mb, 1), "vram_shared_mb": round(shared_mb, 3),
                           **({"core_pid": core_verdict["pid"],
                               ("core_evicted_vram_mb" if core_verdict.get("figure") == "evicted" else "core_shared_mb"): round(core_verdict["shared_mb"], 1),
                               "core_judged_excess_mb": round(core_verdict["excess_mb"], 1)} if core_breach else {})})
                flag = self._cancel_flags.get(job_id)
                if flag is not None:
                    flag.set()

    # ---- cancel plumbing (sub-250 ms) -------------------------------------
    def _install_cancel_poll(self, job_id: str):
        """Route the job's cancel flag into rocm_pacing.flush(): every paced launch chunk observes it."""
        from . import rocm_pacing
        flag = self._cancel_flags[job_id]

        def poll():
            return flag.is_set()

        rocm_pacing.cancel_poll = poll

    def _cancel_latency_ms(self, job_id: str) -> float | None:
        """perf-seconds between the flag being set (by the command listener) and the job unwinding."""
        set_at = self._cancel_set_at.pop(job_id, None)
        if set_at is None:
            return None
        return round((time.perf_counter() - set_at) * 1000, 1)

    def _cancel_pre_started(self, job_id: str):
        """Unwind a job whose cancel arrived before pickup, without touching CUDA or loading a model:
        no ``job_started``, no pipeline, the lock released again at once."""
        t_start = time.perf_counter()
        try:
            self.emit({"event": "job_cancelled", "job_id": job_id,
                       "cancel_latency_ms": self._cancel_latency_ms(job_id),
                       "pre_started": True,
                       "wall_s": round(time.perf_counter() - t_start, 3)})
        finally:
            self._teardown_job(job_id)

    # ---- pipelines ---------------------------------------------------------
    def _alloc_scratch(self, bytes_budget: int):
        """The step-0 scratchpad: real VRAM allocation sized by the budget, freed by cancel."""
        torch = self.torch()
        n = bytes_budget // 2                  # bf16 elements
        return torch.empty(n, dtype=torch.bfloat16, device="cuda")

    def _synthetic_pipeline(self, job: dict, flag: threading.Event, preview_rate=1.0 / config.LATENT_PREVIEW_FPS):
        """Placeholder forward traffic shaped like a DiT step (real paced GEMMs on the GPU) until the
        model factories land. Emits PRD 6.2 progress packets and 10 fps latent frames; honours the
        cancel flag at launch-chunk granularity via rocm_pacing."""
        from . import rocm_pacing
        from .preview import encode_latent_webp
        torch = self.torch()
        steps = int(job.get("steps", 8))
        rows, k, n = 15055, 5376, 7168          # the H3 480p token shape
        w1 = torch.randn(k, n, dtype=torch.bfloat16, device="cuda")
        w2 = torch.randn(n, k, dtype=torch.bfloat16, device="cuda")
        x = torch.randn(rows, k, dtype=torch.bfloat16, device="cuda")
        last_preview = 0.0
        step_times = []
        for step in range(steps):
            if flag.is_set():
                raise JobCancelled()
            t0 = time.perf_counter()
            h = rocm_pacing.paced_matmul(x, w1, "fc1")          # dense BF16 GEMM at the DiT shape, launch-paced
            flops = 2.0 * rows * k * n
            torch.cuda.synchronize()
            step_s = time.perf_counter() - t0
            now = time.perf_counter()
            step_times.append(step_s)
            remaining = max(0.0, step_s * (steps - step - 1))
            used_mb, shared_mb = self._vram_sample()
            self.emit({
                "event": "step_progress", "job_id": job["job_id"], "step": step + 1, "total_steps": steps,
                "step_time_s": round(step_s, 4), "eta_seconds": round(remaining, 2),
                "tflops_sustained": round(flops / step_s / 1e12, 1),
                "vram_dedicated_mb": round(used_mb, 1), "vram_shared_mb": round(shared_mb, 3),
            })
            if now - last_preview >= preview_rate:              # 10 fps latent relay (synthetic field, light PCIe copy)
                webp = encode_latent_webp(h[:1024, :1024].float().cpu())
                self.emit({"event": "latent_frame", "job_id": job["job_id"], "step": step + 1,
                           "frame_idx": step, "webp": webp})
                last_preview = now
            del h
        return {"steps": steps, "mean_step_s": round(sum(step_times) / len(step_times), 4)}

    # ---- real model pipelines (native Zethus execution engine) ----------------
    def _note(self, job_id: str, message: str):
        try:
            used_mb, shared_mb = self._vram_sample()
        except Exception:
            used_mb, shared_mb = 0.0, 0.0
        self.emit({"event": "model_load", "job_id": job_id, "phase": message,
                   "vram_dedicated_mb": round(used_mb, 1), "vram_shared_mb": round(shared_mb, 3)})

    def _real_generate_job(self, job: dict, flag: threading.Event, family: str) -> dict:
        """Load (or reuse) a real family pipeline, generate, export the artifact to disk."""
        from . import exporter
        job_id = job["job_id"]
        stage = None
        if job.get("prompt_enhancer") and family in engine_bridge.PROMPT_PLUS_FAMILIES:
            # Clean VRAM: Prompt+ must rewrite in clean VRAM before diffusion pipeline loads
            self._pipeline_cache.release()
            torch = self.torch()
            if torch.cuda.is_available():
                try:
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                    torch.cuda.ipc_collect()
                except Exception:
                    pass
            prompt = job.get("prompt") or ""
            seed = int(job.get("seed") if job.get("seed") is not None else 42)
            rgba = bool(job.get("rgba")) and family.startswith("qwen21") and not (job.get("mask_png") or job.get("base_image_url"))
            stage = engine_bridge._prompt_plus_stage(
                family, job, prompt, seed, flag, self.emit, self._vram_sample, cutout=rgba
            )
            if stage.get("applied") and stage.get("prompt"):
                job = {**job, "prompt": stage["prompt"]}

        t_load = time.perf_counter()
        handle = self._pipeline_cache.ensure(family, lambda msg: self._note(job_id, msg))
        self._active_interrupt = handle["interrupt"]
        load_s = round(time.perf_counter() - t_load, 1)
        used_mb, shared_mb = self._vram_sample()
        self.emit({"event": "model_loaded", "job_id": job_id, "family": family,
                   "label": engine_bridge.FAMILY_SPECS[family]["label"], "load_s": load_s,
                   "vram_dedicated_mb": round(used_mb, 1), "vram_shared_mb": round(shared_mb, 3),
                   # Z-183/P0-5: the manager that just loaded THIS job's pipeline - the
                   # authoritative stamp a receipt lifts over job_started's
                   "memory_manager": engine_bridge.memory_manager_stamp()})
        gen = engine_bridge.generate(handle, job, flag, self.emit, self._vram_sample, stage=stage)
        codec = job.get("format") if job.get("format") in ("h264", "prores") else "h264"
        info = exporter.finalize(job_id, gen["frames"], gen["fps"], codec,
                                 audio=gen.get("audio"), sample_rate=gen.get("audio_sample_rate"))
        return {
            "family": gen["family"], "seed": gen.get("seed"),
            # Z-654: the bridge's resolved count (what the family ran); the request is the fallback.
            "steps": int(gen.get("steps") or job.get("steps") or 0),
            "frames": info["frames"], "fps": gen["fps"], "width": gen.get("width") or info["width"],
            "height": gen.get("height") or info["height"], "codec": info["codec"],
            "duration_s": info["duration_s"], "load_s": load_s,
            "output_file": info["file"], "video_url": info["url"],
            "image_url": info["url"] if info["codec"] == "png" else None,
            "file_size_bytes": info["bytes"],
            # Z-347: the exporter's own durations ride the job's finished event, so a 721-frame mux
            # can be compared with the 30 s and 120 s waits around its ffmpeg calls
            "export": {"encode_s": info.get("encode_s"), "audio_mux_s": info.get("audio_mux_s")},
            "execution_mode": "legacy",
            "attention_sparsity": gen.get("attention_sparsity"),   # Z-627: the tau that ran, carried from the bridge's descriptor
            "outpaint_applied": bool(gen.get("outpaint_applied")),
            "features": engine_bridge.feature_outcome(family, job, gen),   # Prompt+ / RGBA: applied or reported back
            # diagnostics: the quantized-linear kernels that ran this job, and which modules had a
            # mismatched float dtype cast at their boundary
            "kernels": dict(engine_bridge.kernels_in_use),
            "dtype_guards": {g["name"]: {"dtype": g["dtype"], "calls": g["calls"], "casts": g["casts"],
                                         "from": sorted(g["from"])} for g in handle.get("dtype_guards", [])},
        }

    def _real_upscale_job(self, job: dict, flag: threading.Event) -> dict:
        from pathlib import Path
        from . import exporter
        job_id = job["job_id"]
        mode = job.get("mode", "spatial")
        if mode not in ("spatial", "temporal", "image2x", "fast4x"):
            raise ValueError(f"unknown upscale mode {mode!r}")
        input_path = job.get("input_path")
        is_still = bool(job.get("image_b64") or job.get("image_path") or
                        (input_path and Path(str(input_path)).suffix.lower() in config.PICTURE_SUFFIXES))
        if mode == "fast4x":
            from .ipc import ZethusCoreClient
            client = None
            try:
                client = ZethusCoreClient.connect(timeout_s=0.5)
            except Exception:
                client = None
            if client is not None:
                commands = client.capabilities.get("commands", "").split(",")
                if "upscale" in commands:
                    native_job = dict(job)
                    if input_path:
                        # Both branches: the core opens the path verbatim, so a web-relative
                        # /outputs/... URL must become a disk path first (T5 live: stills
                        # skipped the resolve and the core failed to open the URL).
                        resolved_in = _resolve_outputs_path(input_path)
                        native_job["input_path"] = str(resolved_in)
                        if not is_still:
                            if not native_job.get("fps"):
                                native_job["fps"] = exporter.probe_video(resolved_in)["fps"]
                            if native_job.get("format") not in ("h264", "prores"):
                                native_job["format"] = "h264"
                    try:
                        res = client.run_upscale(native_job, emit=self.emit, cancel_flag=flag)
                    finally:
                        client.close()
                    out_path = Path(str(res["output_file"]))
                    is_video_out = out_path.suffix.lower() in (".mp4", ".mov", ".webm")
                    url = f"/outputs/videos/{out_path.name}" if is_video_out else f"/outputs/images/{out_path.name}"
                    frames_out = int(res.get("frames", 1))
                    fps_out = float(res.get("fps", 0.0))
                    duration_s = round(frames_out / fps_out, 2) if (is_video_out and fps_out > 0.0) else 0.0
                    return {
                        "family": res.get("family", "fast_4x_upscale"),
                        "mode": mode,
                        "frames": frames_out,
                        "fps": fps_out,
                        "width": int(res["width"]),
                        "height": int(res["height"]),
                        "codec": res.get("codec", "h264" if is_video_out else "png"),
                        "duration_s": duration_s,
                        "input": input_path or job.get("image_path"),
                        "output_file": str(out_path),
                        "video_url": url,
                        "image_url": None if is_video_out else url,
                        "file_size_bytes": int(res.get("file_size_bytes") or out_path.stat().st_size),
                        "scale": res.get("scale"),
                        "credit": res.get("credit"),
                        "execution_mode": res.get("execution_mode", "native"),
                        "engine": res.get("engine", "zethus-core"),
                    }
                client.close()
        def decode_frames():
            return exporter.decode_video_frames(_resolve_outputs_path(input_path))
        fps = job.get("fps")
        if mode == "fast4x" and not fps and input_path:
            fps = exporter.probe_video(_resolve_outputs_path(input_path))["fps"]      # a clip keeps its own frame rate
        gen = engine_bridge.upscale({"job_id": job_id, "mode": mode, "fps": fps,
                                     "scale": job.get("scale"),
                                     "image_b64": job.get("image_b64"),
                                     "image_path": job.get("image_path")},
                                    flag, self.emit, self._vram_sample, decode_frames)
        codec = job.get("format") if job.get("format") in ("h264", "prores") else "h264"
        # a fast-x4 still is tens of megapixels, so it is written at the quick PNG level (see exporter for the
        # measured size/time trade); the note carries the credit of the weights that did the work
        info = exporter.finalize(job_id, gen["frames"], gen["fps"], codec,
                                 png_level=exporter.QUICK_PNG_LEVEL if mode == "fast4x" else None,
                                 note=gen.get("note"))
        return {"family": gen["family"], "mode": mode, "frames": info["frames"], "fps": gen["fps"],
                "width": info["width"], "height": info["height"], "codec": info["codec"],
                "duration_s": info["duration_s"], "input": input_path or job.get("image_path"),
                "output_file": info["file"], "video_url": info["url"],
                "image_url": info["url"] if info["codec"] == "png" else None,
                "file_size_bytes": info["bytes"], "scale": gen.get("scale"), "credit": gen.get("note")}

    def _enhance_prompt_job(self, job: dict, flag: threading.Event) -> dict:
        # Z-416: the whole job, release and load included, runs under a heartbeat (see _ProgressHeartbeat)
        beat = _ProgressHeartbeat(self.emit, job.get("job_id"), cancel_flag=flag)
        with beat:
            return self._enhance_prompt_body(job, flag, beat)

    def _enhance_prompt_body(self, job: dict, flag: threading.Event, beat: "_ProgressHeartbeat") -> dict:
        prompt = job.get("prompt", "")
        from .ipc import ZethusCoreClient
        client = None
        try:
            client = ZethusCoreClient.connect(timeout_s=0.5)
        except Exception:
            client = None                   # no core reachable: the Python enhancer below answers
        if client is not None:
            commands = client.capabilities.get("commands", "").split(",")
            if "enhance_prompt" in commands:
                # Z-845: with a core that advertises the enhancer its answer is the answer. A failure
                # here is the job's outcome, not a cue to run the legacy torch path and pretend the
                # caller's own prompt was the enhancement.
                try:
                    res = client.run_enhance_prompt(job, emit=self.emit, cancel_flag=flag)
                finally:
                    client.close()
                out = {
                    "text": res["text"],
                    "seconds": res.get("seconds", 0.0),
                    "tokens": res.get("tokens_generated", 0),
                    # the core's own proof fields, so a job record is a receipt by itself
                    "execution_mode": res.get("execution_mode", "native"),
                    "engine": res.get("engine", "zethus-core"),
                }
                # Z-845: reading + uploading the enhancer's weights, which the core reloads for every job
                if res.get("load_seconds") is not None:
                    out["load_seconds"] = res["load_seconds"]
                return out
            client.close()

        import io
        import base64
        from PIL import Image
        from . import prompt_plus

        # Clean VRAM: release any resident diffusion pipeline so Prompt+ has 100% free VRAM
        self._pipeline_cache.release()
        torch = self.torch()
        if torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
            except Exception:
                pass

        prompt = job.get("prompt", "")
        seed = int(job.get("seed", 42))
        family = job.get("family", "qwen21_turbo")
        kind = job.get("generation_kind", "image")
        mode = job.get("mode", "text")
        image_data = job.get("image")
        image_obj = None
        if image_data:
            try:
                if isinstance(image_data, str) and image_data.startswith("data:"):
                    b64 = image_data.split(",", 1)[1]
                    image_obj = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
                elif isinstance(image_data, str) and os.path.isfile(image_data):
                    image_obj = Image.open(image_data).convert("RGB")
                elif isinstance(image_data, str) and (image_data.startswith("/outputs/") or image_data.startswith("outputs/")):
                    clean_path = _resolve_outputs_path(image_data)
                    if os.path.isfile(clean_path):
                        image_obj = Image.open(clean_path).convert("RGB")
            except Exception as e:
                print(f"[worker] could not decode image for prompt enhance: {e}")

        def progress(done, total, title):
            self.emit({"event": "step_progress", "job_id": job.get("job_id"), "step": done, "total_steps": total, "unit": "tokens", "stage": title})

        def note(msg):
            beat.stage = msg                  # Z-416: the heartbeat repeats the stage the job really is in
            self.emit({"event": "stage_changed", "job_id": job.get("job_id"), "stage": msg})

        res = prompt_plus.rewrite(
            prompt=prompt,
            seed=seed,
            cancel_flag=flag,
            on_progress=progress,
            note=note,
            family=family,
            kind=kind,
            image=image_obj,
            duration_seconds=job.get("duration_seconds"),
        )
        return res

    def _benchmark_gemm(self, flag: threading.Event) -> dict:
        """Milestone-1 acceptance (PRD 5.1): dense BF16 GEMM throughput of a steady-state diffusion
        forward. The acceptance shape is the DiT token GEMM (M=15055 x K=5376 x N=7168, the H3 480p
        shape), timed in a tight loop with nothing but the matmul inside; a square GEMM is measured
        alongside as a roofline datapoint. Must sustain >= 103 TFLOP/s with shared memory 0.0 MB."""
        torch = self.torch()
        iters = int(os.environ.get("ZETHUS_BENCH_ITERS", "300"))        # ~3.5 s sustained: long enough for boost clocks to settle

        def timed(rows, k, n, count):
            a = torch.randn(rows, k, dtype=torch.bfloat16, device="cuda")
            b = torch.randn(k, n, dtype=torch.bfloat16, device="cuda")
            out = torch.empty((rows, n), dtype=torch.bfloat16, device="cuda")
            for _ in range(5):                              # warm-up: rocBLAS kernel selection + clock ramp
                torch.matmul(a, b, out=out)
            best = 0.0
            times = []
            for _ in range(count):
                if flag.is_set():
                    raise JobCancelled()
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                torch.matmul(a, b, out=out)
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                times.append(dt)
                best = max(best, 2.0 * rows * k * n / dt / 1e12)
            del a, b, out
            torch.cuda.empty_cache()
            return best, 2.0 * rows * k * n / (sum(times) / len(times)) / 1e12

        dit_best, dit_mean = timed(15055, 5376, 7168, iters)   # the diffusion-forward shape, sustained
        self.emit({"event": "bench_progress", "iter": 1, "iters": 2, "shape": "15055x5376x7168",
                   "tflops": round(dit_best, 1), "time_s": 0.0})
        sq_best, sq_mean = timed(8192, 8192, 8192, max(40, iters // 4))   # roofline datapoint
        self.emit({"event": "bench_progress", "iter": 2, "iters": 2, "shape": "8192x8192x8192",
                   "tflops": round(sq_best, 1), "time_s": 0.0})
        used_mb, shared_mb = self._vram_sample(with_shared=True)
        return {"shape_dit": [15055, 5376, 7168], "tflops_best": round(dit_best, 1), "tflops_mean": round(dit_mean, 1),
                "shape_square": [8192, 8192, 8192], "tflops_square_best": round(sq_best, 1),
                "iters": iters,
                "vram_dedicated_mb": round(used_mb, 1), "vram_shared_mb": round(shared_mb, 3),
                "meets_103_tflops": dit_best >= 103.0, "zero_shared": shared_mb <= config.VRAM_SHARED_LIMIT_MB}

    # ---- job orchestration -------------------------------------------------
    @staticmethod
    def _settings_view() -> dict:
        """The engine settings as the gateway reports them (Z-401): the active profile, the user's own
        choice (None while the split default decides) and what 'automatic' means per family kind."""
        return {"memory_profile": config.MEMORY_PROFILE,
                "memory_profile_override": config.memory_profile_override(),
                "memory_profile_automatic": config.memory_profile_automatic(),
                "attention": config.attention_mode()}

    def _apply_pending_settings(self) -> dict:
        """Apply a settings change the gateway queued (Z-050): an engine-wide choice, so a pipeline that
        is already resident is released and the next job loads under the new one. Never touches a running
        job: this runs on the job thread before the pipeline is ensured."""
        if not self._pending_settings:
            return {}
        changed: dict = {}
        profile = self._pending_settings.pop("memory_profile", None)
        attention = self._pending_settings.pop("attention", None)
        try:
            if profile is not None:
                # Z-401: the question is whether the USER'S choice changes, not whether the figure the last
                # job happened to run under differs: MEMORY_PROFILE follows each job's kind, so comparing
                # against it dropped a choice equal to the last job's profile, and 0 (automatic) clears.
                wanted = None if int(profile) in (0, -1) else int(profile)
                if wanted is not None and wanted not in config.MEMORY_PROFILES:
                    raise ValueError(f"memory profile must be one of {config.MEMORY_PROFILES}, not {wanted}")
                if wanted != config.memory_profile_override():
                    changed["memory_profile"] = config.set_memory_profile(wanted)
            if attention is not None and attention != config.attention_mode():
                changed["attention"] = config.set_attention_mode(attention)
        except ValueError as exc:
            self.emit({"event": "worker_error", "error": f"settings: {exc}"})
            return {}
        if changed:
            self._pipeline_cache.release()
        # confirm the consumption on the wire (Z-082): the gateway's settings view and its
        # pending flag key off this event, so it must arrive even when nothing changed
        # (asking for the value that is already active still ends the pending state)
        self.emit({"event": "settings_applied",
                   "settings": self._settings_view(),
                   "changed": dict(changed),
                   "applied_at": "job start"})
        return changed

    IDLE_VRAM_SAMPLE_S = 30.0

    def _answer_vram_probe(self, cmd: dict) -> None:
        """Z-412 (a): one fresh reading of this process's dedicated VRAM, sent back as ``vram_probe_reply``."""
        reply = {"event": "vram_probe_reply", "probe_id": cmd.get("probe_id")}
        try:
            from . import rocm_pacing
            used_mb, _shared_mb = self._vram_sample(with_shared=True)       # the counter query refreshes the OS figure
            reply.update({"vram_dedicated_mb": round(used_mb, 1),
                          "vram_dedicated_os_mb": round(rocm_pacing.last_process_dedicated_mb, 1),
                          "vram_dedicated_os_sampled": rocm_pacing.dedicated_sampled})
        except Exception as exc:                        # an unreadable counter is an answer: the gateway recycles
            reply["error"] = f"{type(exc).__name__}: {exc}"
        self.emit(reply)

    def _maybe_idle_vram_sample(self) -> None:
        """Publish the honest VRAM figures while idle (QA's 6c67ec1 finding): the OS
        commit used to be read only inside a job, so an idle worker reported the
        runtime's optimistic view exactly when a device run judges quietness. The
        counter query takes ~1.5 s, so it runs in a short daemon thread - the serve
        loop must never block a job pickup (dispatch budget is 50 ms)."""
        now = time.monotonic()
        if self._idle_vram_inflight or (now - self._idle_vram_at) < self.IDLE_VRAM_SAMPLE_S:
            return
        self._idle_vram_at = now
        self._idle_vram_inflight = True

        def sample():
            try:
                from . import rocm_pacing
                used_mb, shared_mb = self._vram_sample(with_shared=True)
                os_mb = rocm_pacing.last_process_dedicated_mb
                self.emit({"event": "vram", "job_id": "", "vram_dedicated_mb": round(used_mb, 1),
                           "vram_dedicated_os_mb": round(os_mb, 1),
                           "vram_dedicated_os_sampled": rocm_pacing.dedicated_sampled,
                           "vram_shared_mb": round(shared_mb, 3),
                           "vram_shared_process_mb": round(rocm_pacing.last_process_shared_mb, 1),
                           "vram_shared_system_mb": round(rocm_pacing.last_system_shared_mb, 1),
                           "vram_pinned_registered_mb": rocm_pacing.pinned_registered_mb(),
                           "vram_pinned_allocator_mb": rocm_pacing.pinned_allocator_mb(),
                           "vram_shared_allowance_mb": round(rocm_pacing.last_shared_allowance_mb, 1),
                           "idle_sample": True})
            except Exception:                       # a probe hiccup must never break the loop
                pass
            finally:
                self._idle_vram_inflight = False

        threading.Thread(target=sample, daemon=True).start()

    def _maybe_idle_unload(self, stop: threading.Event | None = None) -> None:
        """Z-034 (owner msg-007 item 8): after IDLE_UNLOAD_TIMEOUT_S without a job, unload the
        resident pipeline so the 25-40 GB of host RAM its weights hold (and the VRAM their pinned
        staging locks) goes back to the OS; the next job reloads on demand (PipelineCache.ensure).
        Z-095: past IDLE_WORKER_EXIT_S of idleness the worker EXITS entirely - the HIP runtime on
        Windows keeps ~3.2 GB of committed segments after a correct unload (the runtime view returns
        to the context baseline, the OS commit does not move), and only process exit returns them to
        the OS; the gateway respawns a fresh worker on the next job (ensure_worker). 0 on either knob
        disables that knob. A running job is never touched - the serve loop only gets here between
        jobs, and the idle clock restarts at every teardown."""
        timeout_s = int(config.IDLE_UNLOAD_TIMEOUT_S)
        exit_s = int(config.IDLE_WORKER_EXIT_S)
        if self.active_job is not None or (timeout_s <= 0 and exit_s <= 0):
            return
        idle_s = time.monotonic() - self._last_active_time
        if exit_s > 0 and idle_s >= exit_s:
            # the exit subsumes the unload: everything the process holds goes back
            family = self._pipeline_cache.key
            if family is not None:
                t0 = time.perf_counter()
                try:
                    before_mb, _shared = self._vram_sample()
                except Exception:
                    before_mb = None
                self._pipeline_cache.release()
                gc.collect()
                try:
                    torch = self.torch()
                    if torch.cuda.is_initialized():
                        torch.cuda.empty_cache()
                except Exception:
                    pass
                try:
                    after_mb, _shared = self._vram_sample()
                except Exception:
                    after_mb = None
                self.emit({"event": "idle_unload", "family": family,
                           "idle_s": round(idle_s, 1), "unload_s": round(time.perf_counter() - t0, 2),
                           "vram_before_mb": round(before_mb, 1) if before_mb is not None else None,
                           "vram_after_mb": round(after_mb, 1) if after_mb is not None else None})
            self._last_active_time = time.monotonic()
            self.emit({"event": "worker_idle_exit", "idle_s": round(idle_s, 1),
                       "note": "worker exits so the OS reclaims the HIP-retained segments; the gateway respawns on demand"})
            if stop is not None:
                stop.set()                              # serve() unwinds: the listener is joined (the queue's read lock is free), the hardware lock released, the pid unregistered
            return
        # Z-199/E4 + plan v4 §5.5: the hybrid-only worker has no PipelineCache to demote (X4) -
        # its standalone encoder slot (Z-198/C2) evicts on the same 600 s clock, and that check
        # must run BEFORE the empty-cache early return. The slot lands with Z-198; the hook
        # resolves it defensively and is a no-op until then.
        self._maybe_evict_hybrid_slot(idle_s)
        if timeout_s <= 0 or self._pipeline_cache.key is None:
            return
        # Z-189/D6 stage 1: at IDLE_DEMOTE_TIMEOUT_S of the same idle period, the memory manager's
        # unload_all() frees the VRAM weights while the host keeps them - the pipeline object stays
        # resident, so the next same-family job skips the reload. The 600 s clock keeps running from
        # the last job: the demote is a stage of this idle period, not a new one.
        demote_s = int(config.IDLE_DEMOTE_TIMEOUT_S)
        if demote_s > 0 and idle_s >= demote_s and not self._idle_demoted:
            self._idle_demote(idle_s)
        if idle_s <= timeout_s:
            return
        family = self._pipeline_cache.key
        t0 = time.perf_counter()
        try:
            before_mb, _shared = self._vram_sample()
        except Exception:
            before_mb = None
        self._pipeline_cache.release()
        gc.collect()
        try:
            torch = self.torch()
            if torch.cuda.is_initialized():
                torch.cuda.empty_cache()
        except Exception:
            pass
        try:
            after_mb, _shared = self._vram_sample()
        except Exception:
            after_mb = None
        self._last_active_time = time.monotonic()       # one unload per idle period, not one per tick
        self._idle_demoted = False                      # nothing resident: a fresh idle period starts clean
        self.emit({"event": "idle_unload", "family": family,
                   "idle_s": round(idle_s, 1), "unload_s": round(time.perf_counter() - t0, 2),
                   "vram_before_mb": round(before_mb, 1) if before_mb is not None else None,
                   "vram_after_mb": round(after_mb, 1) if after_mb is not None else None})
        after_os_mb = self._fresh_dedicated_mb()        # Z-649 (a): a fresh reading, not the cached figure
        self._arm_post_unload_exit(after_os_mb)


    def _maybe_evict_hybrid_slot(self, idle_s: float) -> None:
        """Z-199/E4 + plan v4 §5.5 (X4): the hybrid pre-stage's standalone encoder slot (Z-198/C2)
        is not in the PipelineCache, so this cache-centric method would return before ever seeing
        it. The slot is looked up defensively on the modules that own the hybrid path and evicted
        on the same 600 s clock; absent slot (Z-198 not landed) = a named no-op."""
        timeout_s = int(config.IDLE_UNLOAD_TIMEOUT_S)
        if timeout_s <= 0 or idle_s < timeout_s:
            return
        for mod_name in ("h3_hybrid", "engine_bridge"):
            mod = sys.modules.get(f"app.engine.{mod_name}")
            slot = getattr(mod, "HYBRID_SLOT", None) if mod is not None else None
            if slot is not None and hasattr(slot, "maybe_evict_idle"):
                try:
                    slot.maybe_evict_idle(idle_s)
                except Exception:               # noqa: BLE001 - an idle evict must never kill the loop
                    pass
                return

    def _fresh_dedicated_mb(self) -> float | None:
        """Z-649 (a): this process's dedicated commit as the OS books it, sampled now. ``rocm_pacing.last_process_dedicated_mb``
        is refreshed only while a job runs and by the idle sample, so an exit armed on it reads a stale figure in either
        direction. None when the counter cannot be read: no reading is not a zero."""
        from . import rocm_pacing
        failures_before = rocm_pacing._shared_probe_failures
        rocm_pacing._gpu_memory_counters()
        if rocm_pacing._shared_probe_failures != failures_before:
            return None                 # the query failed and rocm_pacing kept the previous figure: that is not a fresh reading
        return rocm_pacing.last_process_dedicated_mb if rocm_pacing.dedicated_sampled else None

    def _arm_post_unload_exit(self, fresh_mb: float | None) -> bool:
        """Z-412 (c) arming, one rule for the idle unload, the manual unload and a job's teardown: the grace exit is armed
        only when nothing is resident and the fresh OS figure is over the recycle threshold. Returns whether it armed."""
        threshold = getattr(config, "NATIVE_PREJOB_WORKER_RECYCLE_MB", 1024)
        grace_s = getattr(config, "POST_UNLOAD_WORKER_EXIT_GRACE_S", 30.0)
        armed = self._pipeline_cache.key is None and (fresh_mb or 0.0) > threshold and grace_s > 0
        self._post_unload_exit_deadline = time.monotonic() + grace_s if armed else None
        return armed

    def _cancel_pending_exit(self, cmd: dict) -> None:
        """Z-412 (c): a job or command arriving inside the grace cancels the exit (an unload does not). Z-649 (a): a job
        that cancels a pending exit is marked, and its teardown re-arms it on a fresh reading."""
        if cmd.get("cmd") != "unload":
            if self._post_unload_exit_deadline is not None:
                self._exit_cancelled_by_job = True
            self._post_unload_exit_deadline = None

    def _after_job_teardown(self, job: dict) -> None:
        """Z-649 (a): the teardown of a job that cancelled a pending exit re-arms it, judged on a fresh reading. A job that
        cancelled nothing arms nothing here, so a native or hybrid job does not turn every worker into a one-job worker."""
        if not self._exit_cancelled_by_job:
            return
        self._exit_cancelled_by_job = False
        armed = self._arm_post_unload_exit(self._fresh_dedicated_mb())
        self.emit({"event": "post_unload_exit_rearm", "job_id": job.get("job_id"), "armed": armed})

    def _evict_hybrid_slot_now(self) -> str:
        """Z-649 (a): the manual unload evicts the hybrid pre-stage slot through the same module lookup the idle clock uses
        (_maybe_evict_hybrid_slot), with no idle clock in front of it. The slot's contract is an ``evict()`` hook. Returns
        what happened: "evicted"; "absent" when no slot is defined (on this tree HYBRID_SLOT does not exist, Z-198 is
        deferred, so this is a named no-op); or "error: <type>". Never raises: a slot that cannot evict is reported and
        the pipeline release still runs."""
        for mod_name in ("h3_hybrid", "engine_bridge"):
            mod = sys.modules.get(f"app.engine.{mod_name}")
            slot = getattr(mod, "HYBRID_SLOT", None) if mod is not None else None
            if slot is None:
                continue
            try:
                slot.evict()
            except Exception as exc:                   # noqa: BLE001 - a failed evict is named in the event, the unload goes on
                return f"error: {type(exc).__name__}"
            return "evicted"
        return "absent"

    def _idle_demote(self, idle_s: float) -> None:
        """Z-189/D6 stage 1, repaired per plan v4 erratum E4 (Z-199): demote through the cache's
        own demote() - the loaders' real handles carry ``offloadobj`` (the ``_profile_pipe``
        product), never a "transformer" key, so this stage's first lookup reached nothing for
        every family. ``PipelineCache.demote()`` (Z-185 commit 1, probe_demote 11/11) is the
        audited lookup: the manager's unload_all() frees the VRAM weights, the host keeps them,
        the handle stays resident. Best effort by design: False (nothing resident, no manager)
        leaves the pipeline as it is and the 600 s evict still runs."""
        family = self._pipeline_cache.key
        t0 = time.perf_counter()
        try:
            before_mb, _shared = self._vram_sample()
        except Exception:
            before_mb = None
        demoted = self._pipeline_cache.demote()
        self._idle_demoted = demoted
        try:
            after_mb, _shared = self._vram_sample()
        except Exception:
            after_mb = None
        self.emit({"event": "idle_demote", "family": family, "demoted": demoted,
                   "idle_s": round(idle_s, 1), "demote_s": round(time.perf_counter() - t0, 2),
                   "vram_before_mb": round(before_mb, 1) if before_mb is not None else None,
                   "vram_after_mb": round(after_mb, 1) if after_mb is not None else None,
                   **({} if demoted else {"detail": "cache demote returned False (nothing resident or no manager)"})})

    def _prewarm_family(self, cmd: dict) -> None:
        """Z-189/D6 prewarm (plan §5.5 row 5): the Studio selected a family with no job yet, so the
        family's checkpoint files are read sequentially - disk into the OS page cache, NO GPU memory,
        no model load - hiding the cold-read cost behind the prompt typing. Runs on its own thread:
        tens of GB must never block the command listener (cancel/ping stay live). The gateway side
        of the handshake is main.py/ws - not this file."""
        family = cmd.get("family") or ""
        if not family:
            model_id = cmd.get("model_id") or ""
            family = engine_bridge.resolve_family(model_id) or ""
        spec = engine_bridge.FAMILY_SPECS.get(family) if family else None
        if not spec:
            self.emit({"event": "prewarm_done", "family": family, "ok": False,
                       "detail": f"unknown family {family!r}"})
            self._prewarm_busy = False
            return
        self.emit({"event": "prewarm_started", "family": family})
        t0 = time.perf_counter()
        files, missing = {}, []
        try:
            for name in (spec.get("files") or {}).values():
                if not isinstance(name, str):
                    continue
                try:
                    path = engine_bridge._ck(name)
                except Exception:
                    path = None
                if not path:
                    missing.append(name)
                    continue
                read = 0
                with open(path, "rb", buffering=0) as fh:      # page-cache warm, nothing retained
                    for chunk in iter(lambda: fh.read(8 << 20), b""):
                        read += len(chunk)
                files[name] = read
        except Exception as exc:                              # noqa: BLE001 - a prewarm must never kill the worker
            self.emit({"event": "prewarm_done", "family": family, "ok": False,
                       "detail": f"{type(exc).__name__}: {exc}"})
            self._prewarm_busy = False
            return
        self.emit({"event": "prewarm_done", "family": family, "ok": True,
                   "files": len(files), "bytes": sum(files.values()),
                   "missing": missing, "prewarm_s": round(time.perf_counter() - t0, 2)})
        self._prewarm_busy = False

    def _manual_unload(self):
        """Release resident diffusion pipeline and GPU scratchpad on operator request (Z-164)."""
        family = self._pipeline_cache.key
        t0 = time.perf_counter()
        try:
            before_mb, _shared = self._vram_sample()
        except Exception:
            before_mb = None
        self._pipeline_cache.release()
        hybrid_slot = self._evict_hybrid_slot_now()     # Z-649 (a): the same slot the idle clock evicts, now
        gc.collect()
        try:
            torch = self.torch()
            if torch.cuda.is_initialized():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
        except Exception:
            pass
        try:
            after_mb, _shared = self._vram_sample()
        except Exception:
            after_mb = None
        after_os_mb = self._fresh_dedicated_mb()        # Z-649 (a): sampled after the release, not the cached figure
        self._last_active_time = time.monotonic()
        self._idle_demoted = False                      # Z-189/D6: nothing resident after a manual unload
        unload_s = round(time.perf_counter() - t0, 3)
        self.emit({
            "event": "manual_unload",
            "family": family,
            "unload_s": unload_s,
            "vram_before_mb": round(before_mb, 1) if before_mb is not None else None,
            "vram_after_mb": round(after_mb, 1) if after_mb is not None else None,
            "vram_after_os_mb": round(after_os_mb, 1) if after_os_mb is not None else None,
            "hybrid_slot": hybrid_slot,
        })
        # Z-412 (c): when an unload leaves nothing resident and OS dedicated memory > threshold,
        # exit after a grace period (default 30s) unless a new job cancels it.
        self._arm_post_unload_exit(after_os_mb)



    # Z-139: the lifecycle names this worker emits itself, once per job, from the path that carries
    # the gateway's own view (the merged result included). A native route relays the core's own
    # copies of the same names through the callback, so they are filtered out of the relay: every
    # lifecycle event fires exactly once, and the single job_completed is the merged one.
    LIFECYCLE_EVENTS = frozenset((
        "job_started", "job_completed", "job_failed", "job_cancelled", "job_rejected", "job_released",
    ))
    # The notes the worker's OWN stages write through the same emit while they run (the H3 text pre-stage's model-load lines, the post-stage's, the picture and text
    # stages'): they are the worker's work and never the core's first event, so they do not start the core guard's clock for its first reading. Found on the 9070 XT
    # 2026-11-06: the cold H3 text encode (15 s) wrote its first note 4 s into the job, the 10 s window ran out while the encode was still going and the core was not on
    # the card yet, and the guard said `unmeasured` three times before the first reading (a judged session failed its one check on it).
    WORKER_STAGE_EVENTS = frozenset(("model_load",))

    def _relay_emit(self):
        """The emit handed to the native handoff: the core's progress events pass through, its
        lifecycle events do not - this worker owns those (it emits job_started before the handoff,
        the merged job_completed / job_cancelled / job_failed after it, and job_released on teardown).
        A direct dispatch_generate caller (a probe) passes its own emit and still sees every event."""
        def relay(event: dict):
            if event.get("event") in self.LIFECYCLE_EVENTS:
                return
            if event.get("event") == "route_selected":
                route = event.get("route")
                if isinstance(route, dict) and route.get("mode") in ("native", "hybrid"):
                    self._arm_core_guard(event.get("job_id"))        # Z-298: the core holds the memory on this job, so the guard reads it too
            elif (self._core_guard is not None and event.get("job_id") == self._core_job
                  and event.get("event") not in self.WORKER_STAGE_EVENTS):
                # the core's first event of this job: it has the job now, so the first counter query is awaited from here and not from the route (a picture's
                # encode in the gateway fills the first seconds of a job whose core is not yet on the card). A note of the worker's own stage is not the core's event
                self._core_guard.core_engaged(time.monotonic())
            self.emit(event)
        return relay

    def run_job(self, job: dict):
        from .rocm_pacing import Cancelled as LaunchCancelled   # raised by flush() mid-launch-chunk
        # Z-140: the native client raises ipc.native_client.JobCancelled when the core unwinds a
        # job. engine_bridge lists the name in __all__ but never imports it, so the class is taken
        # from its home module - the same object the future re-export will be.
        from .ipc.native_client import JobCancelled as NativeJobCancelled
        job_id = job["job_id"]
        flag = threading.Event()
        self._cancel_flags[job_id] = flag
        self.active_job = job_id
        if job_id in self._pre_cancelled:
            self._pre_cancelled.discard(job_id)
            self._cancel_set_at[job_id] = time.perf_counter()
            flag.set()
        if flag.is_set():
            self._cancel_pre_started(job_id)        # cancelled between dispatch and pickup
            return
        t_start = time.perf_counter()
        self._install_cancel_poll(job_id)
        # Z-183/P0-5: per-job peaks of the runtime's own device view; the 1 Hz monitor
        # keeps the maxima and the terminal event carries them
        self._job_alloc_peak_mb = 0.0
        self._job_reserved_peak_mb = 0.0
        self._monitor_stop.clear()
        monitor = threading.Thread(target=self._vram_monitor, args=(job_id,), daemon=True)
        monitor.start()
        try:
            applied = self._apply_pending_settings()
            hardware = self.describe_gpu()
            # Z-132: name the attention backend the job's family will really use (for h3 families
            # "auto" resolves to veda), so a receipt's first event already says what ran.
            job_family = engine_bridge.resolve_family(job.get("model_id") or "")
            self._idle_demoted = False            # Z-189/D6: a job wakes the family; the next idle period may demote again
            self.emit({"event": "job_started", "job_id": job_id, "dispatch_ms": round(job.get("dispatch_ms", 0.0), 1),
                       "kind": job.get("kind", "generate"), **({"settings_applied": applied} if applied else {}),
                       # Z-189/D3: the resolution carries the job's own frame count, so auto honors
                       # the >=100f sparse gate at the job-time resolution site
                       **engine_bridge.job_started_attention(job_family, job.get("frames")),
                       # Z-183/P0-5: the memory manager's state as the job starts (warm: the
                       # previous load's manager and budgets; cold: loaded false)
                       "memory_manager": engine_bridge.memory_manager_stamp(),
                       **hardware})
            if job.get("kind") == "benchmark":
                result = self._benchmark_gemm(flag)
            elif job.get("kind") == "upscale":
                result = self._real_upscale_job(job, flag)
            elif job.get("kind") == "enhance_prompt":
                result = self._enhance_prompt_job(job, flag)
            else:
                family = engine_bridge.resolve_family(job.get("model_id") or "")
                if family is not None:
                    # Z-355: the profile THIS job runs under, set at its dispatch. Until now the only
                    # callers of set_profile_for_kind were PipelineCache.ensure (which returns early on
                    # a matching key, so it skips the call entirely) and the cold text encode - so a
                    # native core job and a text-cache hit reported whatever the last load or encode
                    # left behind, and the field stamped below was right for the clips by luck rather
                    # than by construction.
                    config.set_profile_for_kind(
                        engine_bridge.FAMILY_SPECS[family].get("kind", "video"), family)
                    # native bridge (Z-060): the qualification manifest and the core's
                    # handshake capabilities decide the route before any allocation.
                    # The core is the only executor: the result comes back finished, and a route
                    # the connected core cannot take raises NativeCoreUnavailable -> job_failed,
                    # never a silent downgrade (plan section 1.1).
                    # owner msg-55: the route is decided by the memory the card has free NOW (read at this job's start; a Linux host only),
                    # not by the rule's cap. The gateway recycled a worker that held more than the recycle line before it sent a native job, so what this
                    # process holds is what the card really lacks and nothing is added back here. A copy for the decision alone: `hardware`
                    # above is what job_started published, and the hub merges that into the block it keeps, so a reading must never ride in it.
                    native = engine_bridge.dispatch_generate(job, emit=self._relay_emit(),
                                                             cancel_flag=flag, hardware=engine_bridge.with_live_card(hardware, fresh=True))
                    if native is None:
                        # The seam's contract: a dispatch that ever returns None again fails the job here - nothing else runs a job.
                        raise RuntimeError(f"{family}: the dispatch returned no result")
                    self.lock.release()          # the core owns the hardware lease from here
                    result = native
                    # Z-248: the preset expansion this job ran (None when the request carried
                    # no preset word) rides the result at the one seam both routes pass, so
                    # the job_completed receipt says what the gateway did with the preset
                    engine_bridge.stamp_preset_record(result, job)
                    # Z-380: the sampler the request named (None: the family's own) rides the result here, beside the preset: both routes pass this seam
                    engine_bridge.stamp_solver_record(result, job)
                    # Z-272: the core's geometry record on a core-served job; None on the
                    # worker route, where the legacy engine's own size_snap applies
                    engine_bridge.stamp_geometry_record(result, job)
                    # Z-426: a legacy-engine job carried no attention at all; the engine's own state after the job goes on the result (a
                    # native or hybrid result already carries what the core or the pre-stage said, and setdefault leaves it)
                    engine_bridge.stamp_attention_record(result, family, legacy=True)
                    # Z-352: the memory profile this job ran under, at the seam BOTH routes pass -
                    # `set_profile_for_kind` writes the global at the job's start (engine_bridge.py
                    # :1413 for a family job, :2913 for the text-only encode) and the worker runs one
                    # job at a time, so this is the profile the loader was handed. It is set HERE and
                    # not in the legacy result builder, because a native or hybrid job's result comes
                    # back from the core and never sees that builder.
                    result["memory_profile"] = int(config.MEMORY_PROFILE)
                    # Z-630: the layer that decided that profile ("user", "model" or "kind"), beside it
                    result["memory_profile_layer"] = config.MEMORY_PROFILE_LAYER
                else:
                    # a model id that resolves to no family has nothing that runs it (the gateway refuses such an id before a job exists)
                    raise ValueError(f"{job.get('model_id')!r}: no engine family")
            self.emit({"event": "job_completed", "job_id": job_id, "result": result,
                       "cancel_latency_ms": self._cancel_latency_ms(job_id),
                       "wall_s": round(time.perf_counter() - t_start, 3),
                       # Z-183/P0-5: the runtime's own device view over the job's lifetime
                       "vram_device_allocated_mb": round(getattr(self, "_job_alloc_peak_mb", 0.0), 1),
                       "vram_device_reserved_mb": round(getattr(self, "_job_reserved_peak_mb", 0.0), 1)})
        except (JobCancelled, LaunchCancelled, engine_bridge.GenerationCancelled,
                NativeJobCancelled) as exc:
            latency = self._cancel_latency_ms(job_id)
            if latency is None:      # the core unwound on its own: its measurement is the receipt's
                latency = getattr(exc, "cancel_latency_ms", None)
            self.emit({"event": "job_cancelled", "job_id": job_id, "cancel_latency_ms": latency,
                       "wall_s": round(time.perf_counter() - t_start, 3),
                       "vram_device_allocated_mb": round(getattr(self, "_job_alloc_peak_mb", 0.0), 1),
                       "vram_device_reserved_mb": round(getattr(self, "_job_reserved_peak_mb", 0.0), 1)})
        except Exception as exc:
            import traceback
            traceback.print_exc()                 # full frame chain into the backend log
            # Z-409: a cold-encode child that ended on a breach left its figures for the job's next vram event; the job
            # is failing now, so there is no next tick - fold them into one last vram event so the receipt shows them
            left = engine_bridge.pop_child_spill(job_id)
            if left:
                self.emit(engine_bridge.encode_child.fold_into_vram(
                    {"event": "vram", "job_id": job_id, "vram_dedicated_mb": 0.0, "vram_shared_mb": 0.0}, left))
            self.emit({"event": "job_failed", "job_id": job_id, "error": f"{type(exc).__name__}: {exc}",
                       "wall_s": round(time.perf_counter() - t_start, 3),
                       "vram_device_allocated_mb": round(getattr(self, "_job_alloc_peak_mb", 0.0), 1),
                       "vram_device_reserved_mb": round(getattr(self, "_job_reserved_peak_mb", 0.0), 1)})
        finally:
            self._teardown_job(job_id)

    def _teardown_job(self, job_id: str):
        """Release VRAM immediately (scratchpad + caches) without restarting the process; free the lock."""
        from . import rocm_pacing
        rocm_pacing.cancel_poll = None
        self._monitor_stop.set()
        self.active_job = None
        self._core_job = None                    # Z-298: the next job's route decides again whether the core is on the guard's hook
        self._core_guard = None
        self._active_interrupt = None
        self._cancel_flags.pop(job_id, None)
        self._last_active_time = time.monotonic()           # Z-034: the idle-unload clock restarts now
        try:
            torch = self.torch()
            if torch.cuda.is_available():
                gc.collect()                                    # Z-444: collect first, so empty_cache() sees what a finished route left behind
                torch.cuda.synchronize()
                torch.cuda.empty_cache()                        # scratchpad back to the driver, now
        except Exception:
            pass
        try:
            from engine.mmgp import safetensors2
            if hasattr(safetensors2, "close_all"):
                safetensors2.close_all()
        except Exception:
            pass
        try:
            import ctypes
            h_proc = ctypes.windll.kernel32.GetCurrentProcess()
            ctypes.windll.psapi.EmptyWorkingSet(h_proc)
        except Exception:
            pass
        try:
            device = engine_bridge.device_counters(self.torch())       # Z-497: read after the flush and the release, beside the OS column
        except Exception:
            device = {}
        self.lock.release()
        self.emit({"event": "job_released", "job_id": job_id, "lock_released": True,
                   **({"device_after_teardown": device} if device else {})})

    # ---- main loop ----------------------------------------------------------
    def _command_listener(self, stop: threading.Event, jobs: _queue.Queue):
        """Reads the gateway's command queue for the worker's whole life — crucially *while a job is
        running*, which the job thread cannot do: `cancel` sets the live job's flag the moment it
        arrives (observed by rocm_pacing.flush() within one launch chunk), `ping` answers inline, and
        job commands are handed to the serve loop through an internal queue."""
        while not stop.is_set():
            try:
                cmd = self.cmd_q.get(timeout=0.25)
            except (_queue.Empty, OSError, EOFError):
                continue
            kind = cmd.get("cmd")
            if kind == "cancel":
                job_id = cmd.get("job_id")
                t0 = time.perf_counter()
                flag = self._cancel_flags.get(job_id)
                if flag is not None:
                    self._cancel_set_at[job_id] = time.perf_counter()     # the latency reference point
                    flag.set()                              # observed by flush() within one launch chunk
                    if self._active_interrupt is not None:  # real pipelines: their own interrupt flag
                        try:
                            self._active_interrupt()
                        except Exception:
                            pass
                else:
                    # the job hasn't started yet (cold worker import): remember it so run_job
                    # unwinds immediately instead of running an already-cancelled job
                    self._pre_cancelled.add(job_id)
                self.emit({"event": "cancel_ack", "job_id": job_id, "flag_set_ms": round((time.perf_counter() - t0) * 1000, 2)})
            elif kind == "settings":
                wanted = {k: cmd[k] for k in ("memory_profile", "attention") if k in cmd}
                self._pending_settings.update(wanted)
                self.emit({"event": "settings_queued", "settings": dict(self._pending_settings),
                           "applied_at": "next job start"})
            elif kind == "ping":
                self.emit({"event": "pong", "nonce": cmd.get("nonce"), "lock": self.lock.status()})
            elif kind == "prewarm":
                # Z-189/D6: the Studio selected a family. The read runs on its own thread - a
                # 20-170 GB page-cache warm must not sit between a cancel and its flag.
                if self._prewarm_busy:
                    self.emit({"event": "prewarm_done", "family": cmd.get("family") or cmd.get("model_id"),
                               "ok": False, "detail": "a prewarm is already running"})
                else:
                    self._prewarm_busy = True
                    threading.Thread(target=self._prewarm_family, args=(dict(cmd),), daemon=True).start()
            elif kind == "probe_vram":
                # Z-412 (a): the gateway asks, before a native job, what this process holds NOW. Its own
                # thread, because the counter query is a ~1.5 s round trip and a cancel must not wait behind it.
                threading.Thread(target=self._answer_vram_probe, args=(dict(cmd),), daemon=True).start()
            elif kind == "shutdown":
                stop.set()
                return
            elif kind in ("generate", "benchmark", "upscale", "enhance_prompt", "unload"):
                jobs.put(cmd)
            else:
                self.emit({"event": "worker_error", "error": f"unknown cmd {kind!r}"})

    def serve(self):
        _register_worker_pid(os.getpid())
        # Z-203: a fresh worker's first process-table enumeration is expensive (~2 s over the
        # ~440 processes of this machine; ~32 ms warm), and the per-job orphan sweep below used
        # to be where the first job paid it - inside POST-to-job_started. Pay it here instead,
        # before worker_ready: the gateway waits for readiness before it serves, so the cost
        # moves into startup, and the sweep's own semantics do not change (the per-job call
        # below stays as the warm re-check). A failed sweep never fails the worker.
        try:
            kill_orphan_workers(exclude_pids=(os.getpid(),))
        except Exception:                                   # noqa: BLE001 - startup survives a sweep
            pass
        self.emit({"event": "worker_ready", "pid": os.getpid(), **self.describe_gpu(),
                   "execution": engine_bridge.native_execution_report()})
        stop = threading.Event()
        jobs: _queue.Queue = _queue.Queue()
        listener = threading.Thread(target=self._command_listener, args=(stop, jobs), daemon=True)
        listener.start()
        try:
            while not stop.is_set():
                try:
                    cmd = jobs.get(timeout=0.5)
                except _queue.Empty:
                    # Z-412 (c): check if post-unload grace period expired
                    if (self._post_unload_exit_deadline is not None
                            and time.monotonic() >= self._post_unload_exit_deadline):
                        # Ensure nothing resident and still over threshold
                        os_mb = self._fresh_dedicated_mb() or 0.0      # Z-649 (a): the expiry judges a fresh reading
                        threshold = getattr(config, "NATIVE_PREJOB_WORKER_RECYCLE_MB", 1024)
                        if self._pipeline_cache.key is None and os_mb > threshold:
                            self.emit({
                                "event": "worker_post_unload_exit",
                                "vram_dedicated_os_mb": round(os_mb, 1),
                                "threshold_mb": threshold,
                                "reason": f"worker exits: nothing resident and OS dedicated memory {os_mb:.1f} MB > threshold {threshold} MB after unload grace",
                            })
                            stop.set()
                            break
                        self._post_unload_exit_deadline = None
                    self._maybe_idle_vram_sample()      # keep the honest VRAM figures fresh while idle
                    self._maybe_idle_unload(stop)       # Z-034/Z-095: idle unload, then worker exit past the longer timeout
                    continue
                self._cancel_pending_exit(cmd)
                if cmd.get("cmd") == "unload":
                    self._manual_unload()
                    continue

                # AGENTS.md Rule 1 / PRD 5.3: orphan cleanup, then strictly-one-run lock.
                killed = kill_orphan_workers(exclude_pids=(os.getpid(),))
                if killed:
                    self.emit({"event": "orphans_killed", "pids": killed})
                if not self.lock.try_acquire():
                    self.emit({"event": "job_rejected", "job_id": cmd.get("job_id"),
                               "reason": "hardware lock held by PID %s" % self.lock.holder_pid()})
                    continue
                job = dict(cmd)
                job.setdefault("job_id", self.new_job_id())
                job["dispatch_ms"] = (time.perf_counter() - cmd["sent_at"]) * 1000 if "sent_at" in cmd else 0.0
                self.run_job(job)
                self._after_job_teardown(job)
        finally:
            stop.set()
            # Z-425: the listener sits in cmd_q.get(timeout=0.25) holding the queue's cross-process read lock for almost all of its
            # life. A process that ends while it is inside get() takes that lock with it (a Windows semaphore has no owner), and
            # the next worker's listener can then never read a command. Join it, so every exit this loop makes (post-unload, idle,
            # shutdown, an error) leaves the lock free; the gateway also gives each spawn fresh queues, which covers the exits
            # that never reach this line (terminate, kill, a crash).
            listener.join(timeout=COMMAND_LISTENER_JOIN_S)
            self.lock.release()
            _unregister_worker_pid(os.getpid())
            self.emit({"event": "worker_stopped", "pid": os.getpid(), "listener_joined": not listener.is_alive()})


def entry(cmd_q, evt_q):
    """Spawn-context entry point (called by app.main through multiprocessing)."""
    worker = EngineWorker(cmd_q, evt_q)
    try:
        worker.serve()
    except KeyboardInterrupt:
        worker.lock.release()


if __name__ == "__main__":                     # standalone debug: python -m app.engine.worker
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    cmd_q, evt_q = ctx.Queue(), ctx.Queue()
    proc = ctx.Process(target=entry, args=(cmd_q, evt_q), daemon=True)
    proc.start()
    cmd_q.put({"cmd": "ping", "nonce": 1, "sent_at": time.time()})
    deadline = time.time() + 30
    while time.time() < deadline:
        try:
            evt = evt_q.get(timeout=1.0)
        except _queue.Empty:
            break
        print(evt)
        if evt.get("event") in ("pong", "worker_error"):
            break
    cmd_q.put({"cmd": "shutdown"})
    proc.join(timeout=10)
    if proc.is_alive():
        proc.terminate()

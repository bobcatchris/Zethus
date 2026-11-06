"""How the shared-GPU-memory law reads this process (owner decision, MAILBOX msg-007, Z-026).

    spill = raw process shared memory - allowance
    allowance = pinned host memory the process holds + config.VRAM_SHARED_FLOOR_MB

The pinned part is host RAM the engine's own staged transfers asked for; Windows books it as shared
GPU memory, but it is not a GPU allocation pushed out of VRAM. Anything beyond it and the floor is
read as paging and counts in full. Two readings are taken, one on each side of the performance
counter query (a PowerShell round trip of about 1.5 s during which the allocator keeps moving), and
the larger pinned figure is used: a block freed meanwhile is still in the raw figure, a block added
meanwhile only makes the difference smaller.

When no pinned figure can be read, or the operator set ZETHUS_SHARED_ALLOWANCE_MB, the fixed allowance
of config.VRAM_SHARED_RUNTIME_ALLOWANCE_MB is used instead.

The native core is a second process on the card and, on a hybrid job, the one holding the memory (Z-298). Its shared GPU memory is judged by
the cell judge's own formula, core excess = shared - config.VRAM_CORE_PINNED_BOUND_MB - config.VRAM_SHARED_FLOOR_MB, and CoreGuard turns the
worker's cached counter readings of its pid into one job's verdict: a cancel after config.VRAM_CORE_SAMPLES_TO_CANCEL successive queries over the
bar, a reading too old to judge named `unmeasured` (it cancels nothing and does not pass), a reading of an earlier job never counted. The worker's guard
is made with await_core: the first reading is awaited from the core's first event of the job and not from the moment the route was chosen, because a job with
a picture spends its first seconds in the gateway's own encode (a cold encoder load among them) with the core not yet on the card.

A Linux AMD host has no WDDM paging to read (docs/AMD_LINUX_CELL.md section 4). What it has is amdgpu's own per-process count of the buffers that ask for VRAM and
sit somewhere else (`amd-evicted-vram` in the process's fdinfo), and that figure is the spill there: judged against 0.0 with no allowance, no floor and no staging
bound, because pinned host memory asks for system memory and is never counted in it. The core is held to it by a CoreGuard made with figure="evicted"
(same samples, same age bound, same earlier-job rule; bound and floor are 0.0 by construction), and the worker's own process by rocm_pacing.vram_probe.

Pure arithmetic and no torch, so the gateway and tools/ops/probe_shared_accounting.py can import it.
"""
from __future__ import annotations

import math

from .. import config


def allowance_mb(held_before_mb, held_after_mb, floor_mb=None, fixed_mb=None, fixed_only=None) -> float:
    """The shared memory this process may hold before it counts as spill, MiB."""
    floor_mb = config.VRAM_SHARED_FLOOR_MB if floor_mb is None else floor_mb
    fixed_mb = config.VRAM_SHARED_RUNTIME_ALLOWANCE_MB if fixed_mb is None else fixed_mb
    fixed_only = config.VRAM_SHARED_ALLOWANCE_OVERRIDDEN if fixed_only is None else fixed_only
    known = [mb for mb in (held_before_mb, held_after_mb) if mb is not None]
    if fixed_only or not known:
        return fixed_mb
    return max(known) + floor_mb


def spill_mb(raw_mb, held_before_mb, held_after_mb, floor_mb=None, fixed_mb=None, fixed_only=None) -> float:
    """The spill the guard judges against 0.0, MiB, never negative."""
    return max(0.0, raw_mb - allowance_mb(held_before_mb, held_after_mb, floor_mb, fixed_mb, fixed_only))


def mode() -> str:
    """'pinned' (the accounting above) or 'fixed' (the operator's override), for the health report."""
    return "fixed" if config.VRAM_SHARED_ALLOWANCE_OVERRIDDEN else "pinned"


# ---- the native core's own shared memory (Z-298) ------------------------------------------------------------------------------------
def core_excess_mb(core_shared_mb, bound_mb=None, floor_mb=None):
    """What the native core's process holds in shared GPU memory beyond what the law allows it, MiB: its OS shared figure less the staging bound and
    the runtime floor, never negative; None when there is no number to judge (absent, not a number, not finite).

    The cell judge's own formula (native/tools/gateway_session/cell_check.py core_shared_excess). The bound is Z-268's contract bound, the HIP staging
    ring and one piece in flight, and not a measurement; ZETHUS_SHARED_ALLOWANCE_MB does not reach it, because that override is the worker's own accounting."""
    if isinstance(core_shared_mb, bool) or not isinstance(core_shared_mb, (int, float)) or not math.isfinite(core_shared_mb):
        return None
    bound_mb = config.VRAM_CORE_PINNED_BOUND_MB if bound_mb is None else bound_mb
    floor_mb = config.VRAM_SHARED_FLOOR_MB if floor_mb is None else floor_mb
    return max(0.0, float(core_shared_mb) - bound_mb - floor_mb)


class CoreGuard:
    """One job's judgement of the native core's shared GPU memory: the live half of rule 4 for the process that holds the memory on a hybrid job.

    The only live source is the OS per-process counter of the core's pid (the core's own in-band vram event carries dedicated memory only). The worker
    caches each successful query as a reading, {"pid", "shared_mb", "dedicated_mb", "taken_at" (time.monotonic()), "seq" (counts the successful queries)},
    and judge() is handed the newest one on every monitor tick. Four properties the readings do not have by themselves are held here:

    * a sample is a query and not a tick: the monitor ticks at 1 Hz, a query takes seconds, and one reading seen on five ticks is one sample (counted by seq);
    * a reading is judged only while it is young: older than max_age_s it is `unmeasured`, neither clean nor spilling (it cancels nothing and it does not pass,
      the soak's spill_unmeasured rule), and a stale spell neither adds to the count nor clears it;
    * a reading taken before this guard's job began belongs to an earlier job and is never counted;
    * the first reading is awaited from when the core is first seen in the job (await_core, core_engaged): the gateway's own work before the handoff, a picture's
      encode above all, is not the core's time, and a verdict of `unmeasured` on the first query of such a job would say the guard was blind on a core that was not
      on the card yet;
    * the cancel needs `samples` successive readings over the bar from one core process: a clean reading between them, or a different pid, starts the count again.
    """

    AWAITING, UNMEASURED, CLEAN, OVER, BREACH = "awaiting", "unmeasured", "clean", "over", "breach"
    SHARED, EVICTED = "shared", "evicted"      # which figure the readings carry: the OS shared GPU memory (Windows) or amdgpu's evicted VRAM (Linux AMD)

    def __init__(self, started_at, samples=None, max_age_s=None, bound_mb=None, floor_mb=None, figure="shared", await_core=False):
        if figure not in (self.SHARED, self.EVICTED):
            raise ValueError(f"CoreGuard figure must be 'shared' or 'evicted', not {figure!r}")
        self.figure = figure
        if figure == self.EVICTED:
            # nothing of the card's is allowed in host memory: no staging bound (pinned host memory is not "preferred VRAM") and no runtime floor
            bound_mb, floor_mb = 0.0, 0.0
        self.started_at = float(started_at)
        # await_core: the guard is armed when the route is chosen, but a job with a picture is encoded in the gateway before the core is handed anything, so the
        # core is not on the card and the first query cannot succeed. Until the core's first event of the job reaches the gateway (core_engaged) the verdict is
        # `awaiting`, however long that takes, and the age bound for the first reading counts from there. False (the default): it counts from started_at.
        self.await_core = bool(await_core)
        self.engaged_at = None     # when the core's first event of this job was seen (await_core only)
        self.samples = max(1, int(config.VRAM_CORE_SAMPLES_TO_CANCEL if samples is None else samples))
        self.max_age_s = float(config.VRAM_CORE_READING_MAX_AGE_S if max_age_s is None else max_age_s)
        self.bound_mb, self.floor_mb = bound_mb, floor_mb
        self.streak = 0            # successive counted readings over the bar
        self._seq = None           # the last query counted
        self._pid = None           # the core process those readings came from

    def core_engaged(self, now):
        """The core's first event of this job reached the gateway: it has the job, and the first counter query is a round trip from here. Only the first call counts
        (the clock for the first reading does not restart on every event), and a guard made without await_core ignores it: its clock is its start."""
        if (self.await_core and self.engaged_at is None and isinstance(now, (int, float)) and not isinstance(now, bool) and math.isfinite(now)):
            self.engaged_at = max(self.started_at, float(now))

    def judge(self, reading, now):
        """The verdict for this tick: {"state", "excess_mb", "streak", "age_s", "pid", "shared_mb", "breach", "reason"}. `reading` is the worker's newest
        cached core reading (None when there is none); `now` is time.monotonic() on the same clock as the reading's taken_at."""
        taken = reading.get("taken_at") if isinstance(reading, dict) else None
        if isinstance(taken, bool) or not isinstance(taken, (int, float)) or taken < self.started_at:
            # no reading from this job yet: the first query is a counter round trip after the core is first seen
            since = self.started_at
            if self.await_core:
                if self.engaged_at is None:
                    return self._verdict(self.AWAITING)        # the core is not in the job yet (the gateway is still encoding a picture): nothing to measure
                since = self.engaged_at
            return self._verdict(self.AWAITING if now - since <= self.max_age_s else self.UNMEASURED)
        age = max(0.0, now - taken)
        pid, seq, shared = reading.get("pid"), reading.get("seq"), reading.get("shared_mb")
        excess = core_excess_mb(shared, self.bound_mb, self.floor_mb)
        if age > self.max_age_s or excess is None or isinstance(seq, bool) or not isinstance(seq, int):
            return self._verdict(self.UNMEASURED, age=age, pid=pid, shared=shared)
        if pid != self._pid:                   # a different core process (it was restarted): its readings start the count over
            self._pid, self._seq, self.streak = pid, None, 0
        if seq != self._seq:                   # a new query is a new sample; the same query seen on another tick is not
            self._seq = seq
            self.streak = self.streak + 1 if excess > 0.0 else 0
        if excess <= 0.0:
            state = self.CLEAN
        else:
            state = self.BREACH if self.streak >= self.samples else self.OVER
        return self._verdict(state, age=age, pid=pid, shared=shared, excess=excess)

    def _verdict(self, state, age=None, pid=None, shared=None, excess=None):
        out = {"state": state, "excess_mb": excess, "streak": self.streak, "age_s": None if age is None else round(age, 1), "pid": pid,
               "shared_mb": shared, "breach": state == self.BREACH, "reason": None, "figure": self.figure}
        if out["breach"] and self.figure == self.EVICTED:
            # `shared_mb` carries the evicted figure on this host (rocm_pacing stamps it there), and the reason says what it is
            out["reason"] = ("native core (pid %s) evicted VRAM: %.1f MB (limit 0.0 MB) - amdgpu books that much of the buffers that ask for VRAM in system "
                             "memory, on %d successive counter readings" % (pid, excess, self.streak))
        elif out["breach"]:
            bound = config.VRAM_CORE_PINNED_BOUND_MB if self.bound_mb is None else self.bound_mb
            floor = config.VRAM_SHARED_FLOOR_MB if self.floor_mb is None else self.floor_mb
            out["reason"] = ("native core (pid %s) shared GPU memory spill: %.1f MB (limit 0.0 MB) - %.1f MB shared less the %.0f MB staging bound "
                             "(a contract bound, Z-268, not a measurement) and the %.0f MB floor, on %d successive counter readings"
                             % (pid, excess, shared, bound, floor, self.streak))
        return out


def core_event_fields(verdict):
    """The vram-event fields of one judgement: its state, the excess the formula read (None when there was no number to judge), how many successive
    readings were over the bar, and the age of the reading judged (None when there was none)."""
    excess = verdict["excess_mb"]
    return {"core_guard": verdict["state"], "core_judged_excess_mb": None if excess is None else round(excess, 1),
            "core_over_readings": verdict["streak"], "core_reading_age_s": verdict["age_s"]}

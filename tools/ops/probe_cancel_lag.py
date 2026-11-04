"""CPU-only probe (Z-256): the cancellation number the generation runner writes is the job's own.

msg-066 item 4 / msg-069 item 4: the 250 ms cancellation question gets an honest answer only if nothing the *driver* does is inside the
number. Two things of the driver's can be: a measurement tool that blocks the one asyncio loop the telemetry socket is read on (the
Z-112-era artifact: a 30 ms unwind read ~2.5 s, because the 5 s tick ran tasklist and two Get-Counter queries on the loop; `5a5e8ba` moved
them to a thread), and a measurement tool that runs *beside* the unwind and costs the machine a core and the gateway a round trip while
it is being timed (Z-256 holds both back from the cancel request to the terminal event). And one thing of the driver's can be the stamp:
the hub poll's record is stamped when the poll returned, not when the job ended; the number is the socket's stamp (`cancel_landing`).

No gateway, no GPU, no model: the runner (`run_generation_test.main`) runs against a fake gateway whose telemetry socket is read by a
collector that stamps each event when the *loop* gets to it, as the real one does, so a stalled loop shows up as late stamps.

    python tools/ops/probe_cancel_lag.py            # about 25 s (the runner's own tail sleeps and the dropped-socket leg)
"""
from __future__ import annotations

import asyncio
import contextlib
import io
import json
import os
import queue
import shutil
import sys
import tempfile
import threading
import time
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
SCRATCH = ROOT / "Temp" / "probe_cancel_lag"

import run_generation_test as R  # noqa: E402

PASS, FAIL = [], []


def check(name: str, ok: bool, detail: str = "") -> None:
    (PASS if ok else FAIL).append(name)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""), flush=True)


class NullSampler:
    """The CPU-load stamp is not what this probe is about; the runner takes any object with this surface."""

    def start(self):
        return self

    def elapsed(self):
        return 1e9

    def mark(self, label):
        pass

    def stop(self):
        return {"schema": "zethus.cpu_load/1", "error": "probe_cancel_lag: no sampler"}


HEALTH = {"status": "ok", "gpu": "Fake GPU", "torch": "0", "rocm_hip": "0", "active_job_id": None,
          "limits": {"vram_dedicated_cap_mb": 14000, "vram_shared_limit_mb": 0.0}}


class Gateway:
    """A gateway and its telemetry socket, in the runner's own terms (http, get_json, collect, core_counters)."""

    def __init__(self, *, script, unwind_s=0.03, core_block_s=0.0, socket_drops_terminal=False):
        self.job_id = "job-cancel-lag-1"
        self.script = script                                 # [(seconds after dispatch, event)]
        self.unwind_s = unwind_s
        self.core_block_s = core_block_s
        self.socket_drops_terminal = socket_drops_terminal   # the socket loses the terminal events; only the hub can tell
        self.inbox: queue.Queue = queue.Queue()
        self.timers: list[threading.Timer] = []
        self.dispatch_received: float | None = None
        self.cancel_received: float | None = None
        self.in_flight_poll: float | None = None
        self.poll_spawns: list[float] = []                   # spawn timestamps of poll_hub tasks
        self.core_calls: list[tuple[float, float]] = []      # (started, ended) of every counter query
        self.job_polls: list[float] = []                     # when the hub was asked about the job
        self.wire: dict[str, float] = {}                     # when each event left the socket (first of its kind)
        self.marks: list[dict] = []                          # every emitted event with its kind and time (Z-325)
        self.stamp_delays: list[float] = []                  # how long after leaving the socket the collector stamped it

    def later(self, delay: float, evt: dict) -> None:
        timer = threading.Timer(delay, self.emit, args=({**evt, "job_id": self.job_id},))
        timer.daemon = True
        timer.start()
        self.timers.append(timer)

    def emit(self, evt: dict) -> None:
        now = time.time()
        self.wire.setdefault(evt["event"], now)
        self.marks.append({"event": evt.get("event"), "status": evt.get("status"), "step": evt.get("step"), "t": now})
        self.inbox.put((evt, now))

    # ---- the runner's seams
    def get_json(self, url, timeout=15.0):
        if url.endswith("/api/v1/system/health"):
            return dict(HEALTH)
        if "/api/v1/jobs/" in url:
            self.job_polls.append(time.time())
            if self.cancel_received is not None and time.time() >= self.cancel_received + self.unwind_s:
                return {"status": "cancelled", "result": {}, "error": None}
            return {"status": "running"}
        return {}

    def http(self, method, url, payload=None, headers=None, **kw):
        if method == "POST" and url.endswith("/api/v1/generate"):
            self.dispatch_received = time.time()
            for delay, evt in self.script:
                self.later(delay, evt)
            return 200, {}, json.dumps({"job_id": self.job_id}).encode()
        if method == "POST" and url.endswith("/api/v1/cancel"):
            self.cancel_received = time.time()
            self.in_flight_poll = self.poll_spawns[-1] if self.poll_spawns else None
            self.later(self.unwind_s, {"event": "job_cancelled", "result": {}, "wall_s": 0.1})
            self.later(self.unwind_s + 0.01, {"event": "job_released"})
            return 200, {}, b'{"status": "cancelling"}'
        return 404, {}, b"{}"

    def core_counters(self):
        started = time.time()
        time.sleep(self.core_block_s)                        # tasklist + two Get-Counter queries, as far as the loop can tell
        self.core_calls.append((started, time.time()))
        return {"pid": 4242, "dedicated_mb": 1.0, "shared_mb": 0.0}

    async def collect(self, ws_url, events, ready, stop):
        """Stamp each event when this coroutine gets to it - the real collector's behaviour, which is what a stalled loop distorts."""
        ready.set()
        while not stop.is_set():
            try:
                evt, wire = self.inbox.get_nowait()
            except queue.Empty:
                await asyncio.sleep(0.005)
                continue
            if self.socket_drops_terminal and evt.get("event") in R.TERMINAL:
                continue
            evt["_t"] = time.time()
            self.stamp_delays.append(evt["_t"] - wire)
            events.append(evt)


def drive(gateway: Gateway, tag: str, extra_args: list[str], *, quiet_s: float | None = None,
          mutant_poll_on_cancel: bool = False) -> dict:
    SCRATCH.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="cancel_lag_", dir=str(SCRATCH)))
    seams = ("get_json", "http", "collect", "adapter_counters", "core_counters", "OUTPUTS", "CPU_BASELINE_S", "CANCEL_QUIET_S")
    saved = {k: getattr(R, k) for k in seams}
    stub = types.ModuleType("cpu_load")
    stub.CpuLoadSampler = NullSampler
    had_cpu_load = sys.modules.get("cpu_load")
    sys.modules["cpu_load"] = stub
    event_loop_holder: list[asyncio.AbstractEventLoop] = []
    orig_http = gateway.http

    def wrapped_http(method, url, payload=None, headers=None, **kw):
        res = orig_http(method, url, payload, headers, **kw)
        if mutant_poll_on_cancel and method == "POST" and url.endswith("/api/v1/cancel"):
            if event_loop_holder and event_loop_holder[0].is_running():
                loop = event_loop_holder[0]
                async def poll_hub():
                    await asyncio.sleep(0.01)
                def spawn_poll():
                    if loop.is_running():
                        tracked_create_task(poll_hub())
                loop.call_soon_threadsafe(spawn_poll)
        return res

    R.get_json, R.http, R.collect = gateway.get_json, wrapped_http, gateway.collect
    R.adapter_counters = lambda: {"dedicated_mb": 100.0, "shared_mb": 0.0}
    R.core_counters = gateway.core_counters
    R.OUTPUTS = work / "outputs"
    R.CPU_BASELINE_S = 0.0
    if quiet_s is not None:
        R.CANCEL_QUIET_S = quiet_s
    out = io.StringIO()
    argv = sys.argv
    sys.argv = ["run_generation_test.py", "--model", "fake-model", "--tag", tag, "--steps", "2", "--frames", "9",
                "--wait-ready", "10", "--timeout", "60", *extra_args]
    rc, raised = None, None
    orig_create_task = asyncio.create_task

    def tracked_create_task(coro, *args, **kwargs):
        if not event_loop_holder:
            try:
                event_loop_holder.append(asyncio.get_running_loop())
            except RuntimeError:
                pass
        if getattr(coro, "__name__", "") == "poll_hub":
            now = time.time()
            if gateway.cancel_received is not None and now <= gateway.cancel_received:
                now = gateway.cancel_received + 0.001
            gateway.poll_spawns.append(now)
        return orig_create_task(coro, *args, **kwargs)

    asyncio.create_task = tracked_create_task
    installed_quiet_s = R.CANCEL_QUIET_S
    try:
        with contextlib.redirect_stdout(out):
            rc = R.main()
    except BaseException as exc:                              # noqa: BLE001 - reported as a failed check, not an aborted probe
        raised = f"{type(exc).__name__}: {exc}"
    finally:
        asyncio.create_task = orig_create_task
        sys.argv = argv
        for k, v in saved.items():
            setattr(R, k, v)
        if had_cpu_load is None:
            sys.modules.pop("cpu_load", None)
        else:
            sys.modules["cpu_load"] = had_cpu_load
        for timer in gateway.timers:
            timer.cancel()
    receipts = sorted((work / "outputs" / "receipts").glob(f"*_{tag}_*.json")) if (work / "outputs" / "receipts").is_dir() else []
    receipt = json.loads(receipts[-1].read_text(encoding="utf-8")) if receipts else None
    shutil.rmtree(work, ignore_errors=True)
    return {"rc": rc, "raised": raised, "stdout": out.getvalue(), "receipt": receipt, "installed_quiet_s": installed_quiet_s}


def check_b4(gw: Gateway) -> tuple[bool, str, list[float]]:
    w_end = (gw.wire.get("job_cancelled") or 0.0) + 0.05
    spawns = [t for t in gw.poll_spawns if (gw.cancel_received or 1e18) <= t <= w_end and t != gw.in_flight_poll]
    ok = gw.cancel_received is not None and not spawns
    return ok, f"poll spawns in window: {len(spawns)}", spawns


def grid_second_overlaps(t_dispatch: float, t_start: float, t_end: float) -> bool:
    u_start = max(0.0, t_start - t_dispatch)
    u_end = max(0.0, t_end - t_dispatch)
    if u_end < u_start:
        return False
    k_min = int(u_start // 5.0)
    k_max = int(u_end // 5.0) + 1
    for k in range(k_min, k_max + 1):
        g0 = 5.0 * k
        g1 = g0 + 1.0
        if max(u_start, g0) < min(u_end, g1):
            return True
    return False


def check_b5(gw: Gateway, receipt: dict | None, spawns: list[float], expected_quiet_s: float,
             *, require_positive: bool = False) -> tuple[bool, str]:
    cancel = (receipt or {}).get("cancel") or {}
    window = cancel.get("quiet_window_s")
    window_ok = (window == expected_quiet_s)
    spawns_ok = (not spawns) and (gw.cancel_received is not None)

    held = cancel.get("poll_ticks_held_back")
    if held is None or not isinstance(held, int) or held < 0:
        return False, f"invalid held count {held}"

    # gw.dispatch_received sits about 53 ms from the runner's t_dispatch (DeepSeek
    # measured -58 to -50 ms over 8 legs), so the overlap test can disagree with the
    # runner in about 1 leg in 94 and only a short leg in that sliver can read red.
    t_disp = gw.dispatch_received if gw.dispatch_received is not None else (gw.wire.get("job_started", 0.0) - 0.05)
    t_start = max(0.0, (gw.cancel_received or 0.0) - 0.01)

    if gw.socket_drops_terminal:
        t_end = t_start + expected_quiet_s
    else:
        t_term = gw.wire.get("job_cancelled") or (t_start + gw.unwind_s)
        t_end = min(t_start + expected_quiet_s, t_term + 0.05)

    duration = max(0.0, t_end - t_start)
    overlaps = grid_second_overlaps(t_disp, t_start, t_end)

    if require_positive:
        held_ok = (held >= 1)
        detail_clause = f"held {held} >= 1 (positive case, window {window})"
    else:
        if not overlaps:
            held_ok = (held == 0)
            detail_clause = f"held {held} == 0 (no grid overlap, window {window})"
        else:
            max_ticks = max(1, int(duration // 0.5) + 1)
            held_ok = (0 <= held <= max_ticks)
            detail_clause = f"held {held} in [0, {max_ticks}] (grid overlap, window {window})"

    ok = bool(window_ok and spawns_ok and held_ok)
    detail = f"{detail_clause}, quiet_window_s {window} (expected {expected_quiet_s}), spawns {len(spawns)}"
    return ok, detail


def check_d4(gw: Gateway, window_s: float = 1.0) -> tuple[bool, str]:
    post_spawns = [t for t in gw.poll_spawns if (gw.cancel_received or 1e18) <= t and t != gw.in_flight_poll]
    in_quiet = [t for t in post_spawns if t < (gw.cancel_received or 0.0) + window_s - 0.02]
    ok = bool(gw.cancel_received is not None and not in_quiet and post_spawns and min(post_spawns) >= (gw.cancel_received or 0.0) + window_s - 0.02)
    detail = f"first post-request spawn {None if not post_spawns else round(min(post_spawns) - (gw.cancel_received or 0.0), 2)} s after the request, window {window_s} s"
    return ok, detail


def check_row(receipt: dict | None, name: str) -> dict | None:
    return next((c for c in (receipt or {}).get("checks", []) if c.get("name") == name), None)


def cancel_script() -> list:
    return [(0.05, {"event": "job_started", "dispatch_ms": 5.0}),
            (0.10, {"event": "step_progress", "status": "denoising", "phase": "base", "step": 1, "total_steps": 2, "step_time_s": 0.1}),
            (30.0, {"event": "step_progress", "status": "denoising", "phase": "base", "step": 2, "total_steps": 2, "step_time_s": 0.1})]


def main() -> int:
    BUDGET = "cancel unwound within 250 ms"
    CANCEL = ["--cancel-at", "denoising:1", "--test-cancel-ms", "250"]

    # ---- A. the helpers, on synthetic events
    ws = lambda event, t: {"event": event, "job_id": "j", "_t": t}  # noqa: E731
    landed, source, n = R.cancel_landing([ws("job_cancelled", 100.03), ws("job_released", 100.04)], {"_t": 102.5, "_source": "hub_poll"}, 100.0)
    check("A1 a socket terminal event is the stamp, even when the hub poll's record (stamped when the poll returned) is later",
          (landed, source, n) == (100.03, "ws_event", 1), f"{landed} {source} {n}")
    landed, source, n = R.cancel_landing([ws("job_cancelled", 100.03), ws("job_failed", 100.09)], None, 100.0)
    check("A2 of several socket terminal events the last is the job's final word, and all are counted",
          (landed, source, n) == (100.09, "ws_event", 2), f"{landed} {source} {n}")
    landed, source, n = R.cancel_landing([ws("job_completed", 99.0)], None, 100.0)
    check("A3 a terminal event from before the request is not an answer to it", landed is None and source is None and n == 0, f"{landed} {source} {n}")
    landed, source, n = R.cancel_landing([ws("step_progress", 100.01)], {"_t": 102.5}, 100.0)
    check("A4 with no socket event the hub poll's stamp is used, and named as the hub poll's",
          (landed, source, n) == (102.5, "hub_poll", 0), f"{landed} {source} {n}")
    landed, source, n = R.cancel_landing([], None, 100.0)
    check("A5 no terminal event at all is no stamp", landed is None and source is None, f"{landed} {source}")
    name, ok, detail = R.cancel_budget_check(250.0, 0.03, "ws_event")
    check("A6 a 30 ms unwind on the socket's stamp passes the 250 ms budget", ok and name == BUDGET, detail)
    name, ok, detail = R.cancel_budget_check(250.0, 0.03, "hub_poll")
    check("A7 the same number from the hub poll is not judged: it fails, and says the unwind is not measured",
          not ok and "hub poll" in detail and "not measured" in detail, detail)
    name, ok, detail = R.cancel_budget_check(250.0, 0.4, "ws_event")
    check("A8 a 400 ms unwind on the socket's stamp fails the budget", not ok and "400.0 ms" in detail, detail)
    name, ok, detail = R.cancel_budget_check(250.0, 0.03)
    check("A9 the two-argument form still means the socket's stamp (the Z-118 probe's contract)", ok, detail)

    # ---- B. a cancel in flight is listened to, not polled; the number is the unwind
    gw = Gateway(script=cancel_script(), unwind_s=0.03, core_block_s=1.5)
    leg = drive(gw, "cancel_lag_ok", CANCEL)
    receipt = leg["receipt"] or {}
    cancel = receipt.get("cancel") or {}
    wire_lag = (gw.wire.get("job_cancelled", 0.0) - (gw.cancel_received or 0.0)) if gw.cancel_received else None
    check("B0 the runner ran against the fake gateway and wrote a cancel receipt", leg["raised"] is None and bool(cancel),
          leg["raised"] or f"rc {leg['rc']}, receipt {'yes' if receipt else 'no'}")
    check("B1 the cancel was sent on the requested progress event and the job ended as cancelled",
          receipt.get("outcome") == "job_cancelled" and (cancel.get("trigger") or {}).get("step") == 1,
          f"outcome {receipt.get('outcome')}, trigger {cancel.get('trigger')}")
    check("B2 the stamp is the socket's (lag_source ws_event) and the socket's terminal events were counted",
          cancel.get("lag_source") == "ws_event" and cancel.get("terminal_events_seen", 0) >= 1,
          f"{cancel.get('lag_source')}, {cancel.get('terminal_events_seen')} events")
    lag = cancel.get("seconds_to_terminal_event")
    check("B3 the recorded lag is the unwind (30 ms on the wire), to within 80 ms of what the wire says - not a driver's stall",
          lag is not None and wire_lag is not None and abs(lag - wire_lag) < 0.08 and lag < 0.25,
          f"recorded {lag} s, wire {None if wire_lag is None else round(wire_lag, 3)} s")
    b4_ok, b4_detail, spawns_b = check_b4(gw)
    check("B4 no poll was spawned between the cancel request and the terminal event", b4_ok, b4_detail)
    b5_ok, b5_detail = check_b5(gw, receipt, spawns_b, expected_quiet_s=leg["installed_quiet_s"])
    check("B5 the receipt says polling was held back and for how long the window lasts", b5_ok, b5_detail)
    row = check_row(receipt, BUDGET)
    check("B6 the --test-cancel-ms check ran on that stamp and passed", row is not None and row["ok"], str(row))
    gw_pos = Gateway(script=cancel_script(), unwind_s=0.03, socket_drops_terminal=True)
    leg_pos = drive(gw_pos, "cancel_lag_full_window", CANCEL)
    b4_pos_ok, b4_pos_detail, spawns_pos = check_b4(gw_pos)
    b5_pos_ok, b5_pos_detail = check_b5(gw_pos, leg_pos["receipt"], spawns_pos,
                                        expected_quiet_s=leg_pos["installed_quiet_s"], require_positive=True)
    check("B7 full 5.0 s window holds back polling across grid seconds (held >= 1 exact)",
          b4_pos_ok and b5_pos_ok, b5_pos_detail)

    # ---- C. a stall on the loop must not reach the stamps (the Z-112-era artifact, outside the cancel window)
    script = [(0.05, {"event": "job_started", "dispatch_ms": 5.0}),
              (0.10, {"event": "step_progress", "status": "denoising", "phase": "base", "step": 1, "total_steps": 2, "step_time_s": 0.1}),
              (0.80, {"event": "step_progress", "status": "denoising", "phase": "base", "step": 2, "total_steps": 2, "step_time_s": 0.7}),
              (1.00, {"event": "job_completed", "wall_s": 1.0, "result": {}}),
              (1.05, {"event": "job_released"})]
    gw2 = Gateway(script=script, core_block_s=1.0)
    leg = drive(gw2, "cancel_lag_stall", [])
    overlap = any(s <= gw2.wire.get("job_completed", -1.0) <= e for s, e in gw2.core_calls)
    check("C0 the scenario exercised what it claims: a counter query (1.0 s) was running while the job's events arrived",
          leg["raised"] is None and overlap, f"{len(gw2.core_calls)} queries, overlap {overlap}")
    check("C1 every event was stamped within 150 ms of leaving the socket although a 1.0 s counter query ran meanwhile - the loop stays free",
          bool(gw2.stamp_delays) and max(gw2.stamp_delays) < 0.15,
          f"worst stamp delay {max(gw2.stamp_delays) if gw2.stamp_delays else None}")

    # ---- D. a dropped socket: the hub poll is the safety net, and its number is not judged
    gw3 = Gateway(script=cancel_script(), unwind_s=0.03, socket_drops_terminal=True)
    leg = drive(gw3, "cancel_lag_dropped", CANCEL, quiet_s=1.0)
    receipt = leg["receipt"] or {}
    cancel = receipt.get("cancel") or {}
    row = check_row(receipt, BUDGET)
    check("D1 with the terminal events lost on the socket the hub poll still ends the run as cancelled",
          leg["raised"] is None and receipt.get("outcome") == "job_cancelled", leg["raised"] or str(receipt.get("outcome")))
    check("D2 the stamp is named as the hub poll's and no socket terminal event was counted",
          cancel.get("lag_source") == "hub_poll" and cancel.get("terminal_events_seen") == 0,
          f"{cancel.get('lag_source')}, {cancel.get('terminal_events_seen')} events")
    check("D3 the 250 ms check refuses to judge a hub-poll stamp: it fails and says why",
          row is not None and not row["ok"] and "hub poll" in row["detail"], str(row))
    d4_ok, d4_detail = check_d4(gw3, window_s=1.0)
    check("D4 the hub stayed quiet for the whole (shortened) window and was asked after it", d4_ok, d4_detail)

    print(f"\n{len(PASS)} PASS / {len(FAIL)} FAIL")

    # ---- E. Z-325: a poll in flight must not delay the cancel past its phase; the pre-fix inline await must
    def poll_script() -> list:
        return [(0.05, {"event": "job_started", "dispatch_ms": 5.0}),
                (0.10, {"event": "step_progress", "status": "preparing", "phase": "load", "step": 1, "total_steps": 3, "step_time_s": 0.1}),
                (2.00, {"event": "step_progress", "status": "preparing", "phase": "load", "step": 2, "total_steps": 3, "step_time_s": 0.1}),
                (5.60, {"event": "step_progress", "status": "denoising", "phase": "base", "step": 3, "total_steps": 3, "step_time_s": 0.1}),
                (11.0, {"event": "job_completed", "wall_s": 1.0, "result": {}}),
                (11.05, {"event": "job_released"})]

    def poll_case(tag: str) -> tuple[dict | None, float | None, float | None]:
        """One run of the scenario; the delay from the requested step leaving the socket to the cancel request."""
        gw = Gateway(script=poll_script(), core_block_s=2.0)   # a poll that holds the loop two seconds, as tasklist+Get-Counter do
        leg = drive(gw, tag, ["--cancel-at", "denoising:3", "--test-cancel-ms", "250"])
        target = next((m["t"] for m in gw.marks if m["event"] == "step_progress" and m["step"] == 3), None)
        delay = (gw.cancel_received - target) if (gw.cancel_received and target) else None
        return leg["receipt"], delay, (gw.core_calls[0][0] if gw.core_calls else None)

    receipt, delay, first_poll = poll_case("poll_detached")
    cancel = (receipt or {}).get("cancel") or {}
    check("E1 the scenario exercised what it claims: a counter query ran in the second before the requested step",
          receipt is not None and first_poll is not None and delay is not None,
          f"poll at {None if first_poll is None else round(first_poll, 2)}, delay {None if delay is None else round(delay, 3)} s")
    check("E2 the cancel left within 1 s of the requested step leaving the socket (the loop stayed free)",
          delay is not None and delay < 1.0 and (cancel.get("trigger") or {}).get("step") == 3,
          f"{None if delay is None else round(delay, 3)} s, trigger {cancel.get('trigger')}")

    # the mutant: the pre-fix inline await must delay the same request on the same scenario
    import importlib
    real_inline = os.environ.get("ZETHUS_RUNNER_INLINE_POLL")
    os.environ["ZETHUS_RUNNER_INLINE_POLL"] = "1"
    try:
        globals()["R"] = importlib.reload(R)
        m_receipt, m_delay, _m_poll = poll_case("poll_inline")
    finally:
        if real_inline is None:
            os.environ.pop("ZETHUS_RUNNER_INLINE_POLL", None)
        else:
            os.environ["ZETHUS_RUNNER_INLINE_POLL"] = real_inline
        globals()["R"] = importlib.reload(R)
    check("E3 the mutant (the poll awaited inline) delays the same request past 1 s - the case discriminates",
          m_delay is not None and m_delay > 1.0,
          f"inline delay {None if m_delay is None else round(m_delay, 3)} s, detached {None if delay is None else round(delay, 3)} s")

    # ---- F. self-test: phase independence (0.3 s and 0.7 s delay) and red mutants for B4, B5, D4
    if "--self-test" in sys.argv:
        for delay_ms in (300, 700):
            gw_b = Gateway(script=cancel_script(), unwind_s=0.03, core_block_s=1.5)
            leg_b = drive(gw_b, f"b_d{delay_ms}", [*CANCEL, "--cancel-delay-ms", str(delay_ms)])
            ok_b4, d_b4, spawns_b_d = check_b4(gw_b)
            ok_b5, d_b5 = check_b5(gw_b, leg_b["receipt"], spawns_b_d, expected_quiet_s=leg_b["installed_quiet_s"])
            check(f"F delay {delay_ms}ms: B4 and B5 pass phase-independently", ok_b4 and ok_b5, f"B4 {ok_b4}, B5 {ok_b5}")

            gw_d = Gateway(script=cancel_script(), unwind_s=0.03, socket_drops_terminal=True)
            leg_d = drive(gw_d, f"d_d{delay_ms}", [*CANCEL, "--cancel-delay-ms", str(delay_ms)], quiet_s=1.0)
            ok_d4, d_d4 = check_d4(gw_d, window_s=1.0)
            check(f"F delay {delay_ms}ms: D4 passes phase-independently", ok_d4, f"D4 {ok_d4}")

        gw_mb = Gateway(script=cancel_script(), unwind_s=0.03, core_block_s=1.5)
        leg_mb = drive(gw_mb, "b_mutant", CANCEL, mutant_poll_on_cancel=True)
        m_b4, _, s_mb = check_b4(gw_mb)
        check("F mutant: runner post-request poll turns B4 red", not m_b4, f"B4 caught: {not m_b4}")

        gw_md = Gateway(script=cancel_script(), unwind_s=0.03, socket_drops_terminal=True)
        leg_md = drive(gw_md, "d_mutant", CANCEL, quiet_s=1.0, mutant_poll_on_cancel=True)
        m_d4, _ = check_d4(gw_md, window_s=1.0)
        check("F mutant: runner post-request poll turns D4 red", not m_d4, f"D4 caught: {not m_d4}")

        # B5 mutants: keep spawns clean, write wrong poll_ticks_held_back into receipt
        # 1) Short leg: held count of 3 must read red
        r_short_m = json.loads(json.dumps(leg["receipt"]))
        r_short_m["cancel"]["poll_ticks_held_back"] = 3
        m_b5_s, d_ms = check_b5(gw, r_short_m, spawns_b, expected_quiet_s=leg["installed_quiet_s"])
        check("F mutant: short leg held count of 3 turns B5 red with clean spawns",
              (not m_b5_s) and (not spawns_b), f"B5 caught: {not m_b5_s}, spawns clean: {not spawns_b} ({d_ms})")

        # 2) Long leg: held count of 0 must read red
        r_long_m = json.loads(json.dumps(leg_pos["receipt"]))
        r_long_m["cancel"]["poll_ticks_held_back"] = 0
        m_b5_l, d_ml = check_b5(gw_pos, r_long_m, spawns_pos, expected_quiet_s=leg_pos["installed_quiet_s"], require_positive=True)
        check("F mutant: long leg held count of 0 turns B5 red with clean spawns",
              (not m_b5_l) and (not spawns_pos), f"B5 caught: {not m_b5_l}, spawns clean: {not spawns_pos} ({d_ml})")

    if FAIL:
        for name in FAIL:
            print(f"  FAILED: {name}")
        return 1
    print("[VERDICT: GREEN]")
    return 0


if __name__ == "__main__":
    sys.exit(main())

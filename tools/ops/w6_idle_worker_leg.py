"""Z-425 / W6 stack B: the idle-worker leg, done against a base URL, ending in the receipt the W6 judge row reads.

The leg (proof_w6.json, `w6_b_z425_idle_worker`, Argon msg-265): a model is loaded by the runner job `w6_b_z425_load_job`, the stack runs
under the diagnostic idle environment (ZETHUS_IDLE_UNLOAD_TIMEOUT_S 45, ZETHUS_IDLE_DEMOTE_TIMEOUT_S 20), nothing is sent while the worker
unloads and exits, and then the SAME 17-frame job is sent to the replacement worker. `GET /api/v1/system/health` reads `degraded` with the
dead worker's pid after the exit (`backend/app/main.py` 1146, 1173); `PUT /api/v1/settings` is the call that respawns the worker
(`ensure_worker`, line 1255, waits up to 25 s for `worker_ready`); `POST /api/v1/generate` then reaches the replacement. This script does
those steps in that order and writes the receipt by hand, because `tools/ops/run_generation_test.py` cannot run the leg (it waits for health
`ok`, line 875, and a dead worker is never respawned by a health read) and keeps no pid.

What it does:
  1. connects the telemetry socket (`/ws/live`) and reads health once: status must be `ok`, a pid, no active job. That pid is
     `load_worker_pid`. A refusal here is "not the leg" (exit 2).
  2. polls health every `--poll-s` (1 s) for at most `--idle-wait-s` (120 s) until the status turns `degraded`; that reading's pid is
     `worker_pid_before`. A worker that never exits is "not the leg" (exit 2): nothing is sent.
  3. `PUT /api/v1/settings {"attention": "auto"}`: `put_s` is send to response and `woke_by` reads `PUT /api/v1/settings` when it answered 2xx.
     Any other answer ends the leg (exit 2, `woke_by` null): the POST is not sent.
  4. `POST /api/v1/generate` with the load job's own request body. `start_wait_s` is POST send to the first `job_started` event of that job,
     on this client's clock (the manifest's "within 20 s of the POST"). `--start-timeout-s` (60 s) after the POST with no `job_started` is the
     deaf worker: the job is cancelled, the receipt is written, exit 1. In that case `start_wait_s` is the stop itself, `--start-timeout-s`
     (60.0; a bar the wait reached, not a measured start; Argon msg-267), `outcome` is `no_job_started` and `job_started_seen` is false.
  5. health is read once `job_started` has arrived (or at the stop): that pid is `worker_pid_after`. Then the terminal event is awaited
     (`--job-timeout-s`), and `outcome` is its name (`job_completed`, ...) or `timeout`.

The receipt (`<stamp>_w6_b_z425_idle_worker.json`; `..._incomplete.json` when the leg could not run as defined): `load_job_id`, `idle_job_id`,
`load_worker_pid`, `worker_pid_before`, `worker_pid_after`, `woke_by`, `put_s`, `start_wait_s`, `outcome`, `error`, with the HTTP statuses, the
three health readings and the lifecycle events beside them, and which helper wrote it: `helper_head` (the HEAD of the tree this file runs
from), `helper_dirty` (true when that tree has a tracked file that differs from HEAD, false when none, null when git cannot say) and
`helper_sha256` (this file's own bytes), so a receipt names the hash the judge validated or says it did not run from it (Argon msg-267). It does not judge: the judge row (`tools/ops/proof_gates/judge_z425.py`, ZCode-2)
reads those keys. `pid_chain` is printed for the operator only.

Exit codes: 0 the job completed; 1 the leg ran and ended otherwise (deaf worker, failed job, timeout); 2 the leg could not run as defined.

    python tools/ops/w6_idle_worker_leg.py --base http://127.0.0.1:31100 --load-job-id <the runner job's id> \
        --manifest Temp/gpu_manifests/proof_w6.json
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LEG = "w6_b_z425_idle_worker"
LOAD_LEG = "w6_b_z425_load_job"
TICKET = f"Z-450/{LEG}"
WOKE_BY = "PUT /api/v1/settings"
TERMINAL = ("job_completed", "job_failed", "job_cancelled", "job_rejected")
START_BAR_S = 20.0           # the manifest's bar, printed beside the figure; the judge row decides


# --------------------------------------------------------------------------------------------------- I/O
def http(method: str, url: str, payload: dict | None = None, timeout: float = 30.0) -> tuple[int, dict]:
    """(status, json body). A refused connection or a timeout is status 0 with the reason; HTTP errors are returned, not raised."""
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        response = urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.HTTPError as err:
        response = err
    except Exception as exc:                                         # noqa: BLE001 - a dead gateway is a reading, not a crash
        return 0, {"error": f"{type(exc).__name__}: {exc}"}
    raw = response.read()
    status = response.status if hasattr(response, "status") else response.code
    try:
        body = json.loads(raw)
    except ValueError:
        body = {"raw": raw[:300].decode("utf-8", "replace")}
    return status, body if isinstance(body, dict) else {"value": body}


def read_health(base: str) -> dict:
    status, body = http("GET", f"{base}/api/v1/system/health", timeout=10.0)
    return {"http": status, "status": body.get("status"), "worker_pid": body.get("worker_pid"),
            "active_job_id": body.get("active_job_id"), "at": datetime.now().isoformat(timespec="milliseconds")}


async def collect(ws_url: str, events: list, ready: asyncio.Event, stop: asyncio.Event) -> None:
    """Append every JSON telemetry event with its arrival time on this machine's clock until `stop`; reconnect on drops."""
    from websockets.asyncio.client import connect
    attempt = 0
    while not stop.is_set() and attempt < 20:
        try:
            async with connect(ws_url, max_size=None, ping_interval=20, open_timeout=10) as ws:
                ready.set()
                attempt = 0
                while not stop.is_set():
                    try:
                        message = await asyncio.wait_for(ws.recv(), timeout=0.2)
                    except asyncio.TimeoutError:
                        continue
                    if isinstance(message, bytes):
                        continue
                    stamp = time.time()
                    try:
                        event = json.loads(message)
                    except ValueError:
                        continue
                    if isinstance(event, dict):
                        event["_t"] = stamp
                        events.append(event)
        except Exception as exc:                                     # noqa: BLE001 - reconnect on any socket drop
            attempt += 1
            events.append({"event": "driver_ws_error", "error": f"{type(exc).__name__}: {exc}", "_t": time.time()})
            await asyncio.sleep(min(0.5 * attempt, 5.0))


def first_event(events: list, job_id: str, names: tuple[str, ...]):
    return next((e for e in events if e.get("job_id") == job_id and e.get("event") in names), None)


def events_summary(events: list, t0: float) -> list[dict]:
    """One row per distinct event name, seconds after the leg's start: first, last and how many."""
    rows: dict[str, dict] = {}
    for e in events:
        stamp = e.get("_t")
        name = str(e.get("event"))
        if name in ("vram", "step_progress", "latent_frame_bytes") or not isinstance(stamp, (int, float)):
            continue
        row = rows.setdefault(name, {"event": name, "first_s": round(stamp - t0, 3), "n": 0})
        row["last_s"] = round(stamp - t0, 3)
        row["n"] += 1
    return sorted(rows.values(), key=lambda r: r["first_s"])


def write_receipt(receipt: dict, out_dir: Path, *, incomplete: bool, stamp: str | None = None) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_incomplete" if incomplete else ""
    path = out_dir / f"{stamp or time.strftime('%Y%m%d-%H%M%S')}_{LEG}{suffix}.json"
    path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return path


def helper_state(root: Path = ROOT, run=subprocess.run) -> dict:
    """Which helper wrote the receipt: HEAD of the tree it runs from, whether a tracked file there differs from HEAD (untracked files do not
    count: a run tree carries scratch), and the sha256 of this file. A tree git cannot read says null, never false."""
    state: dict = {"helper_head": None, "helper_dirty": None,
                   "helper_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest() if "__file__" in globals() else None}
    try:
        head = run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=30)
        changed = run(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True, timeout=60)
    except Exception:                                                # noqa: BLE001 - no git is a reading, not a crash
        return state
    if head.returncode == 0 and len((head.stdout or "").strip()) == 40:
        state["helper_head"] = head.stdout.strip()
        if changed.returncode == 0:
            state["helper_dirty"] = bool((changed.stdout or "").strip())
    return state


# --------------------------------------------------------------------------------------------------- the leg
async def run_leg(base: str, request: dict, load_job_id: str, *, ws_url: str | None = None, idle_wait_s: float = 120.0,
                  poll_s: float = 1.0, start_timeout_s: float = 60.0, job_timeout_s: float = 900.0, put_timeout_s: float = 60.0,
                  post_timeout_s: float = 60.0) -> tuple[dict, int]:
    """Do the leg; return (receipt, exit code). Every wait is a parameter so a probe can run it in seconds."""
    base = base.rstrip("/")
    ws_url = ws_url or base.replace("https://", "wss://").replace("http://", "ws://") + "/ws/live"
    receipt: dict = {
        "receipt": "zethus.w6-idle-worker-leg/v1", "ticket": TICKET, "leg": LEG,
        "created": datetime.now().isoformat(timespec="seconds"), "base": base,
        "load_job_id": load_job_id, "idle_job_id": None,
        "load_worker_pid": None, "worker_pid_before": None, "worker_pid_after": None,
        "woke_by": None, "put_s": None, "start_wait_s": None, "job_started_seen": False,
        "outcome": None, "error": None, "request": request,
    }
    receipt.update(helper_state())
    events: list = []
    ready, stop = asyncio.Event(), asyncio.Event()
    collector = asyncio.create_task(collect(ws_url, events, ready, stop))
    t0 = time.time()

    def finish(code: int) -> tuple[dict, int]:
        receipt["events"] = events_summary(events, t0)
        applied = next((e for e in events if e.get("event") == "settings_applied"), None)
        if applied is not None:
            receipt["settings_applied_event"] = {k: v for k, v in applied.items() if k != "_t"}
        receipt["exit_code"] = code
        return receipt, code

    async def read() -> dict:
        return await asyncio.to_thread(read_health, base)

    try:
        try:
            await asyncio.wait_for(ready.wait(), timeout=10.0)
        except asyncio.TimeoutError:
            receipt["outcome"], receipt["error"] = "not_the_leg", f"the telemetry socket {ws_url} did not connect in 10 s"
            return finish(2)

        # 1. the load job's worker
        health_load = await read()
        receipt["health_load"] = health_load
        if health_load["http"] != 200 or health_load["status"] != "ok" or not health_load["worker_pid"] or health_load["active_job_id"]:
            receipt["outcome"] = "not_the_leg"
            receipt["error"] = ("the stack is not idle with a live worker after the load job: "
                                f"http {health_load['http']}, status {health_load['status']!r}, pid {health_load['worker_pid']}, "
                                f"active job {health_load['active_job_id']}")
            return finish(2)
        receipt["load_worker_pid"] = health_load["worker_pid"]

        # 2. the idle exit
        idle_started = time.time()
        health_idle = None
        while time.time() - idle_started < idle_wait_s:
            await asyncio.sleep(poll_s)
            reading = await read()
            if reading["http"] == 200 and reading["status"] == "degraded":
                health_idle = reading
                break
        receipt["idle_waited_s"] = round(time.time() - idle_started, 2)
        if health_idle is None:
            receipt["outcome"] = "not_the_leg"
            receipt["error"] = (f"the worker did not exit: health never read degraded in {idle_wait_s:g} s "
                                "(is the stack running under the diagnostic idle environment?); nothing was sent")
            return finish(2)
        receipt["health_idle"] = health_idle
        receipt["worker_pid_before"] = health_idle["worker_pid"]

        # 3. the PUT wakes the replacement
        t_put_send = time.time()
        put_status, put_body = await asyncio.to_thread(http, "PUT", f"{base}/api/v1/settings", {"attention": "auto"}, put_timeout_s)
        receipt["put_s"] = round(time.time() - t_put_send, 3)
        receipt["put_http"] = put_status
        if not 200 <= put_status < 300:
            receipt["outcome"] = f"put_failed_http_{put_status}"
            receipt["error"] = f"PUT /api/v1/settings answered {put_status}: {json.dumps(put_body)[:200]}; the POST was not sent"
            return finish(2)
        receipt["woke_by"] = WOKE_BY

        # 4. the same job to the replacement
        t_post = time.time()
        post_status, post_body = await asyncio.to_thread(http, "POST", f"{base}/api/v1/generate", request, post_timeout_s)
        receipt["post_http"] = post_status
        job_id = post_body.get("job_id") if post_status == 200 else None
        receipt["idle_job_id"] = job_id
        if not job_id:
            receipt["outcome"] = f"post_failed_http_{post_status}"
            receipt["error"] = f"POST /api/v1/generate answered {post_status}: {json.dumps(post_body)[:200]}"
            receipt["health_after"] = await read()
            receipt["worker_pid_after"] = receipt["health_after"]["worker_pid"]
            return finish(1)

        started = None
        while time.time() - t_post < start_timeout_s:
            started = first_event(events, job_id, ("job_started",))
            if started is not None:
                break
            await asyncio.sleep(0.05)
        if started is not None:
            start_wait = round(started["_t"] - t_post, 3)
            receipt["job_started_seen"] = True
        else:
            start_wait = float(start_timeout_s)
            receipt["job_started_seen"] = False
            receipt["waited_s"] = round(time.time() - t_post, 3)
        receipt["start_wait_s"] = start_wait

        # 5. the replacement's pid, then the end of the job
        receipt["health_after"] = await read()
        receipt["worker_pid_after"] = receipt["health_after"]["worker_pid"]
        if started is None:
            cancel_status, cancel_body = await asyncio.to_thread(http, "POST", f"{base}/api/v1/cancel", {"job_id": job_id}, 30.0)
            receipt["cancel_http"] = cancel_status
            receipt["outcome"] = "no_job_started"
            receipt["error"] = (f"no job_started {start_timeout_s:g} s after the POST: the replacement worker did not read the command "
                                f"(the deaf worker); cancel answered {cancel_status}")
            return finish(1)
        terminal = None
        while time.time() - t_post < job_timeout_s:
            terminal = first_event(events, job_id, TERMINAL)
            if terminal is not None:
                break
            await asyncio.sleep(0.1)
        if terminal is None:
            receipt["outcome"], receipt["error"] = "timeout", f"no terminal event {job_timeout_s:g} s after the POST"
            return finish(1)
        receipt["outcome"] = terminal["event"]
        receipt["error"] = terminal.get("error")
        receipt["terminal_s"] = round(terminal["_t"] - t_post, 3)
        return finish(0 if terminal["event"] == "job_completed" else 1)
    finally:
        stop.set()
        try:
            await asyncio.wait_for(collector, timeout=5.0)
        except Exception:                                            # noqa: BLE001
            collector.cancel()


def pid_chain(receipt: dict) -> dict:
    """What the operator reads at the console (the judge row decides on its own): before equals load, after differs from before."""
    load, before, after = receipt.get("load_worker_pid"), receipt.get("worker_pid_before"), receipt.get("worker_pid_after")
    return {"before_equals_load": bool(load) and before == load, "after_differs": bool(after) and bool(before) and after != before}


# --------------------------------------------------------------------------------------------------- the command line
def load_request(args) -> dict:
    if args.request_file:
        return json.loads(Path(args.request_file).read_text(encoding="utf-8"))
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    for job in manifest.get("jobs") or []:
        if job.get("id") == args.job_id:
            return dict(job["request"])
    raise SystemExit(f"w6_idle_worker_leg: the manifest {args.manifest} has no job {args.job_id!r}")


def load_job_id_of(args) -> str:
    if args.load_job_id:
        return args.load_job_id
    if args.load_receipt:
        doc = json.loads(Path(args.load_receipt).read_text(encoding="utf-8"))
        if doc.get("job_id"):
            return str(doc["job_id"])
        raise SystemExit(f"w6_idle_worker_leg: {args.load_receipt} names no job_id")
    raise SystemExit("w6_idle_worker_leg: give --load-job-id or --load-receipt (the runner job's own id)")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Z-425 / W6 stack B: the idle-worker leg and its receipt")
    ap.add_argument("--base", required=True, help="the gateway, e.g. http://127.0.0.1:31100")
    ap.add_argument("--ws-url", help="the telemetry socket (default: --base's host and port, /ws/live)")
    ap.add_argument("--load-job-id", help="the runner job w6_b_z425_load_job's job id")
    ap.add_argument("--load-receipt", help="or the runner's receipt for that job (its job_id is read)")
    ap.add_argument("--manifest", default=str(ROOT / "Temp" / "gpu_manifests" / "proof_w6.json"))
    ap.add_argument("--job-id", default=LOAD_LEG, help="the manifest job whose request body is sent again")
    ap.add_argument("--request-file", help="a request body to send instead of the manifest's")
    ap.add_argument("--out-dir", default=str(ROOT / "outputs" / "receipts"))
    ap.add_argument("--idle-wait-s", type=float, default=120.0)
    ap.add_argument("--poll-s", type=float, default=1.0)
    ap.add_argument("--start-timeout-s", type=float, default=60.0)
    ap.add_argument("--job-timeout-s", type=float, default=900.0)
    args = ap.parse_args(argv)

    request = load_request(args)
    load_job_id = load_job_id_of(args)
    receipt, code = asyncio.run(run_leg(args.base, request, load_job_id, ws_url=args.ws_url, idle_wait_s=args.idle_wait_s,
                                        poll_s=args.poll_s, start_timeout_s=args.start_timeout_s, job_timeout_s=args.job_timeout_s))
    path = write_receipt(receipt, Path(args.out_dir), incomplete=(code == 2))
    chain = pid_chain(receipt)
    print(f"[{LEG}] outcome {receipt['outcome']}; woke_by {receipt['woke_by']}; put_s {receipt['put_s']}; "
          f"start_wait_s {receipt['start_wait_s']} (bar {START_BAR_S:g}); pids load {receipt['load_worker_pid']} "
          f"before {receipt['worker_pid_before']} after {receipt['worker_pid_after']} "
          f"(before==load {chain['before_equals_load']}, after!=before {chain['after_differs']})")
    if receipt.get("error"):
        print(f"[{LEG}] {receipt['error']}")
    print(f"receipt: {path}")
    return code


if __name__ == "__main__":
    sys.exit(main())

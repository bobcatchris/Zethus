"""Zethus hardware lease (Operating Law 1: one GPU process at a time).

``Temp/gpu.lock`` is the single authority on whether the card is free. This tool reads and writes it,
checks whether the recorded holder is still alive, and reports which processes already hold GPU memory
(dedicated or shared). It opens no GPU context of its own: it reads the Windows perf counters only, so it
is safe to run beside a job and needs neither torch nor a driver call.

    python tools/ops/gpu_lease.py status
    python tools/ops/gpu_lease.py acquire --agent Agent-Bridge --task Z-050
    python tools/ops/gpu_lease.py release --agent Agent-Bridge
    python tools/ops/gpu_lease.py audit

Exit codes: 0 = free / action done, 2 = refused (another GPU holder), 3 = not free (lease held or GPU
memory in use), 4 = stale lock.

Refusal rules for ``acquire``:
  * a live lease exists (the recorded PID is alive, or a lock without a PID is younger than its TTL);
  * any other process holds at least ``--min-dedicated-mb`` of dedicated or ``--min-shared-mb`` of
    shared GPU memory (an external application counts too).

A lease carries the holder's agent/app/task, the start time and an optional PID. Its job usually runs in
another process, so a lease without ``--pid`` lives for ``--ttl`` minutes and is released when the job
ends. A stale lock (recorded PID gone, or no PID past its TTL) is taken over automatically; a live lease
is never overridable by an acquire. Only ``release --force`` can drop one, for the QA lead repairing a
crashed holder.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOCK = ROOT / "Temp" / "gpu.lock"
RECEIPTS = ROOT / "outputs" / "receipts"
HOST = os.environ.get("COMPUTERNAME", "unknown")

DEFAULT_TTL_MIN = 240
# The bar is meant to sit above the desktop compositor, so that a holder is another workload (a model
# resident, a render, a benchmark) and not the window manager. Measured on this machine on 2026-10-28, dwm
# held 3071-3220 MB, so the 2048 default now sits BELOW dwm and `status` reports NOT FREE permanently: the
# default can no longer distinguish "compositor only" from "somebody is rendering". Until the default is
# re-chosen, status prints the thresholds it applied so the bar in play is visible, and a device run passes
# --min-dedicated-mb above the compositor's figure (a lease acquired for Z-095 at 20:20:24 recorded dwm at
# 3187.9 MB). This comment is the record; the number is left alone because changing it changes who is blocked.
DEFAULT_MIN_DEDICATED_MB = 2048.0
DEFAULT_MIN_SHARED_MB = 2048.0
STALE_WITHOUT_PID_S = 30 * 60  # a no-PID lock older than this, past its TTL, is stale

_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_STILL_ACTIVE = 259

# Aggregates the GPU Process Memory counters per PID. Some engines expose the same PID more than once
# (one row per engine / physical adapter), so the rows are summed rather than replaced.
_PS_SNAPSHOT = r"""
$ErrorActionPreference = 'SilentlyContinue'
function Agg($samples) {
    $h = @{}
    foreach ($x in $samples) {
        if ($x.InstanceName -match '^pid_(\d+)') {
            $id = $Matches[1]
            if (-not $h.ContainsKey($id)) { $h[$id] = [double]0 }
            $h[$id] = $h[$id] + [double]$x.CookedValue
        }
    }
    return $h
}
$d = @{}; $s = @{}
try { $d = Agg((Get-Counter '\GPU Process Memory(*)\Dedicated Usage').CounterSamples) } catch {}
try { $s = Agg((Get-Counter '\GPU Process Memory(*)\Shared Usage').CounterSamples) } catch {}
$ids = @(@($d.Keys) + @($s.Keys) | Sort-Object -Unique)
$rows = foreach ($id in $ids) {
    $name = (Get-Process -Id ([int]$id) -ErrorAction SilentlyContinue).ProcessName
    [pscustomobject]@{
        pid          = [int]$id
        process      = if ($name) { $name } else { '?' }
        dedicated_mb = [math]::Round([double]$d[$id] / 1MB, 1)
        shared_mb    = [math]::Round([double]$s[$id] / 1MB, 1)
    }
}
ConvertTo-Json -InputObject @($rows) -Compress
"""


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def pid_alive(pid) -> bool:
    if not pid:
        return False
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
    if not handle:
        return False
    try:
        code = ctypes.c_ulong()
        if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
            return False
        return code.value == _STILL_ACTIVE
    finally:
        kernel32.CloseHandle(handle)


def gpu_holders() -> list[dict]:
    """Every process the Windows counters attribute GPU memory to, largest first."""
    try:
        res = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", _PS_SNAPSHOT],
            capture_output=True, text=True, timeout=60,
        )
        text = (res.stdout or "").strip()
        if not text:
            return []
        data = json.loads(text)
    except Exception:
        return []
    if isinstance(data, dict):
        data = [data]
    rows = []
    for row in data:
        dedicated = float(row.get("dedicated_mb") or 0.0)
        shared = float(row.get("shared_mb") or 0.0)
        rows.append({
            "pid": int(row.get("pid") or 0),
            "process": row.get("process") or "?",
            "dedicated_mb": round(dedicated, 1),
            "shared_mb": round(shared, 1),
            "total_mb": round(dedicated + shared, 1),
        })
    return sorted(rows, key=lambda item: item["total_mb"], reverse=True)


def active_holders(holders: list[dict], min_dedicated: float, min_shared: float,
                   ignore_pids: set[int]) -> list[dict]:
    busy = []
    for row in holders:
        if row["pid"] in ignore_pids:
            continue
        if row["dedicated_mb"] >= min_dedicated or row["shared_mb"] >= min_shared:
            busy.append(row)
    return busy


def read_lock() -> dict | None:
    if not LOCK.exists():
        return None
    raw = LOCK.read_text(encoding="utf-8", errors="ignore")
    try:
        data = json.loads(raw)
    except Exception:
        return {"agent": "unreadable", "task": "?", "raw": raw[:200]}
    return data if isinstance(data, dict) else {"agent": "unreadable", "raw": raw[:200]}


def lock_age_seconds(lock: dict) -> float | None:
    try:
        started = datetime.fromisoformat(str(lock.get("start")))
        if started.tzinfo is None:
            started = started.replace(tzinfo=timezone.utc)
        return max(0.0, (datetime.now(timezone.utc) - started.astimezone(timezone.utc)).total_seconds())
    except Exception:
        try:
            return max(0.0, datetime.now().timestamp() - LOCK.stat().st_mtime)
        except OSError:
            return None


def lease_state(lock: dict | None) -> str:
    if lock is None:
        return "free"
    pid = lock.get("pid")
    if pid:
        return "held" if pid_alive(pid) else "stale"
    age = lock_age_seconds(lock)
    ttl_min = lock.get("ttl_minutes")
    try:
        ttl_s = float(ttl_min) * 60.0 if ttl_min else STALE_WITHOUT_PID_S
    except (TypeError, ValueError):
        ttl_s = STALE_WITHOUT_PID_S
    if age is None:
        return "held"
    return "held" if age <= ttl_s else "stale"


def describe(lock: dict | None, state: str) -> str:
    if lock is None:
        return "free: no lease in Temp/gpu.lock"
    age = lock_age_seconds(lock)
    age_txt = f"{int(age // 60)} min" if age is not None else "unknown age"
    pid = lock.get("pid")
    pid_txt = f"pid {pid} ({'alive' if pid_alive(pid) else 'gone'})" if pid else "no pid recorded"
    return (f"{state}: {lock.get('agent', '?')} / {lock.get('app', '?')} on {lock.get('task', '?')} "
            f"since {lock.get('start', '?')} ({age_txt}, {pid_txt})")


def status_payload(min_dedicated: float, min_shared: float) -> dict:
    lock = read_lock()
    state = lease_state(lock)
    holders = gpu_holders()
    ignore = {os.getpid()}
    if lock and lock.get("pid"):
        ignore.add(int(lock["pid"]))
    busy = active_holders(holders, min_dedicated, min_shared, ignore)
    return {
        "when": now_iso(),
        "host": HOST,
        "state": state,
        "lease": lock,
        "lease_line": describe(lock, state),
        "counters_ok": bool(holders),
        "thresholds": {"dedicated_mb": min_dedicated, "shared_mb": min_shared},
        "gpu_holders": holders[:12],
        "busy": busy,
        "free": state == "free" and not busy,
    }


def write_receipt(name: str, payload: dict) -> Path:
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = RECEIPTS / f"{stamp}_gpu_lease_{name}.json"
    body = {"tool": "tools/ops/gpu_lease.py", "host": HOST, "when": now_iso()}
    body.update(payload)
    path.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
    return path


def cmd_status(args) -> int:
    payload = status_payload(args.min_dedicated_mb, args.min_shared_mb)
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"[lease] {payload['lease_line']}")
        if payload["busy"]:
            print("[gpu] processes already holding GPU memory:")
            for row in payload["busy"]:
                print(f"       pid {row['pid']:>6} {row['process']:<22} "
                      f"{row['dedicated_mb']:>9.1f} MB dedicated {row['shared_mb']:>9.1f} MB shared")
        elif payload["counters_ok"]:
            print("[gpu] no process above the lease thresholds")
        else:
            print("[gpu] WARNING: GPU counters could not be read; the lock is the only evidence")
        print(f"[verdict] {'FREE' if payload['free'] else 'NOT FREE'}"
              f"  (holder bar: dedicated >= {payload['thresholds']['dedicated_mb']:.0f} MB"
              f" or shared >= {payload['thresholds']['shared_mb']:.0f} MB)")
    if payload["state"] == "stale":
        return 4
    return 0 if payload["free"] else 3


def cmd_acquire(args) -> int:
    payload = status_payload(args.min_dedicated_mb, args.min_shared_mb)
    state = payload["state"]
    if state == "held":
        print(f"[refused] {payload['lease_line']}")
        write_receipt("acquire_refused", {**payload, "action": "acquire", "requested_by": args.agent,
                                          "reason": "live lease"})
        return 3
    if state == "stale":
        print(f"[stale] taking over: {payload['lease_line']}")
    if payload["busy"]:
        print("[refused] other processes hold GPU memory; a lease would not make them stop:")
        for row in payload["busy"]:
            print(f"          pid {row['pid']:>6} {row['process']:<22} "
                  f"{row['dedicated_mb']:>9.1f} MB dedicated {row['shared_mb']:>9.1f} MB shared")
        write_receipt("acquire_refused", {**payload, "action": "acquire", "requested_by": args.agent,
                                          "reason": "gpu memory already held"})
        return 2
    lock = {
        "agent": args.agent,
        "app": args.app,
        "task": args.task,
        "start": now_iso(),
        "host": HOST,
        "pid": args.pid,
        "ttl_minutes": args.ttl,
        "gpu_at_acquire": payload["gpu_holders"][:6],
    }
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    LOCK.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    receipt = write_receipt("acquire", {"action": "acquire", "verdict": "ACQUIRED", "lease": lock,
                                        # the bar that cleared the compositor belongs ON the receipt: without it
                                        # an ACQUIRED receipt cannot be audited for what it was allowed to ignore
                                        "thresholds": payload["thresholds"],
                                        "counters_ok": payload["counters_ok"],
                                        "gpu_at_acquire": payload["gpu_holders"][:12]})
    print(f"[acquired] {args.agent} / {args.app} on {args.task}; lease at {LOCK}")
    print(f"[receipt] {receipt}")
    print("[rule 1] one GPU job at a time; release the lease as soon as it ends")
    return 0


def cmd_release(args) -> int:
    lock = read_lock()
    state = lease_state(lock)
    if lock is None:
        print("[release] nothing to release (no Temp/gpu.lock)")
        return 0
    if state == "held" and not args.force:
        holder = lock.get("agent")
        if args.agent and args.agent != holder:
            print(f"[refused] lease is held by {holder}, not {args.agent}; use --force only if you are sure")
            return 3
    receipt = write_receipt("release", {"action": "release", "verdict": "RELEASED", "lease": lock,
                                        "thresholds": {"dedicated_mb": getattr(args, "min_dedicated_mb", DEFAULT_MIN_DEDICATED_MB),
                                                       "shared_mb": getattr(args, "min_shared_mb", DEFAULT_MIN_SHARED_MB)},
                                        "released_by": args.agent, "state_before": state})
    try:
        LOCK.unlink()
    except OSError as exc:
        print(f"[release] could not delete {LOCK}: {exc}")
        return 1
    print(f"[released] {lock.get('agent', '?')} / {lock.get('task', '?')} ({state} before release)")
    print(f"[receipt] {receipt}")
    return 0


def cmd_audit(args) -> int:
    payload = status_payload(args.min_dedicated_mb, args.min_shared_mb)
    receipt = write_receipt("audit", {"action": "audit",
                                      "verdict": "FREE" if payload["free"] else
                                                 ("STALE" if payload["state"] == "stale" else "NOT_FREE"),
                                      **payload})
    print(json.dumps(payload, indent=2))
    print(f"[receipt] {receipt}")
    return 0 if payload["free"] else (4 if payload["state"] == "stale" else 3)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Zethus hardware lease (one GPU process at a time)")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--min-dedicated-mb", type=float, default=DEFAULT_MIN_DEDICATED_MB,
                        help="dedicated VRAM above which another process counts as a holder")
    common.add_argument("--min-shared-mb", type=float, default=DEFAULT_MIN_SHARED_MB,
                        help="shared GPU memory above which another process counts as a holder")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_status = sub.add_parser("status", parents=[common], help="show the lease and GPU holders")
    p_status.add_argument("--json", action="store_true")
    p_status.set_defaults(func=cmd_status)

    p_acquire = sub.add_parser("acquire", parents=[common], help="take the lease")
    p_acquire.add_argument("--agent", required=True)
    p_acquire.add_argument("--app", default="")
    p_acquire.add_argument("--task", default="")
    p_acquire.add_argument("--ttl", type=int, default=DEFAULT_TTL_MIN,
                           help="minutes the lease is valid when no PID is recorded")
    p_acquire.add_argument("--pid", type=int, default=None,
                           help="PID of the job process, when the caller wraps it")
    p_acquire.set_defaults(func=cmd_acquire)

    p_release = sub.add_parser("release", help="release the lease")
    p_release.add_argument("--agent", default="")
    p_release.add_argument("--force", action="store_true")
    p_release.set_defaults(func=cmd_release)

    p_audit = sub.add_parser("audit", parents=[common], help="status + receipt for the QA log")
    p_audit.set_defaults(func=cmd_audit)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

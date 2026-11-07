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
is never overridable by an acquire. A live lease is released by the agent that holds it: ``release`` must
name the holder with ``--agent`` (a bare ``release``, or another agent's name, is refused with exit 3 and the
holder named). Only ``release --force`` can drop one it does not own, for the QA lead repairing a crashed
holder. A stale lease can be released by anyone.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import re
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


def adapter_dedicated_mb():
    """The desktop's share of the card: the adapter-level total, every process together (Z-336).

    The per-process counters count other windows' surfaces twice - dwm reads 3.7 GB on them while the adapter total
    at the same minute reads 2.68 to 3.08 GB - so this is the figure a window's headroom actually rides on: the OS
    budget the engine's allocator and the core read is the card less this share. None when the counters cannot be read.
    """
    script = ("$d=(Get-Counter '\\GPU Adapter Memory(*)\\Dedicated Usage').CounterSamples | Measure-Object CookedValue -Sum;"
              "[math]::Round([double]$d.Sum / 1MB, 1)")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", script], capture_output=True, text=True, timeout=30)
        return float(out.stdout.strip())
    except Exception:                                           # noqa: BLE001 - a counter that cannot be read is None, never a guess
        return None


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


# The desktop shell is always on the card and is never a GPU job. This set is for REPORTING only - it does
# not change what blocks (see the note on the bar above). It exists because a status read that says only
# "NOT FREE" cannot distinguish "the compositor is resident" from "somebody is rendering", and on this
# machine the compositor alone is above the default bar, so that distinction is the whole question.
DESKTOP_SHELL = {"dwm", "explorer", "winlogon", "csrss"}

_PS_WORKLOADS = r"""
$ErrorActionPreference = 'SilentlyContinue'
$rows = Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='pythonw.exe' OR Name='zethus-core.exe'" |
    Where-Object { $_.CommandLine -match 'uvicorn app\.main|multiprocessing\.spawn|app\.engine|zethus-core' } |
    ForEach-Object {
        [pscustomobject]@{
            pid         = [int]$_.ProcessId
            parent      = [int]$_.ParentProcessId
            process     = $_.Name
            commandline = if ($_.CommandLine) { $_.CommandLine.Substring(0, [Math]::Min(120, $_.CommandLine.Length)) } else { '' }
            backend     = if ($_.CommandLine -match '--backend[= ]+"?([A-Za-z0-9_.-]+)') { $Matches[1] } else { '' }
        }
    }
ConvertTo-Json -InputObject @($rows) -Compress
"""


def zethus_workloads() -> list[dict]:
    """Zethus GPU processes, found by identity rather than by memory.

    Rule 1 is about Zethus work, and no memory threshold can find that work on this machine: a cold but
    live gateway worker holds ~196 MB of OS dedicated memory while the desktop shell holds ~3.2 GB, so a
    bar low enough to see the worker also catches dwm, and a bar high enough to clear dwm is blind to the
    worker. Measured 2026-10-28: dwm 3244.9 MB against a cold worker at 195.8 MB, while the same worker
    holding a resident model read 3822.0 MB. Only identity is stable across those three cases.
    """
    try:
        res = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", _PS_WORKLOADS],
            capture_output=True, text=True, timeout=60,
        )
        data = json.loads((res.stdout or "").strip() or "[]")
    except Exception:
        return []
    if isinstance(data, dict):
        data = [data]
    out = []
    for row in data or []:
        try:
            out.append({"pid": int(row.get("pid") or 0),
                        "parent": int(row.get("parent") or 0),
                        "process": row.get("process") or "?",
                        "commandline": row.get("commandline") or "",
                        "backend": str(row.get("backend") or "")})
        except (TypeError, ValueError):
            continue
    return out


def core_backend(job: dict) -> str:
    """The backend a zethus-core was started with, read from its own command line; "" when it cannot be read.

    The listing carries the token read from the full command line; a row without it (a caller of an older shape) is read from the
    command line it does carry, which is cut at 120 characters, so a long path can hide the token and the answer is then "".
    """
    name = str(job.get("backend") or "").strip().lower()
    if name:
        return name
    match = re.search(r"--backend[= ]+\"?([A-Za-z0-9_.-]+)", str(job.get("commandline") or ""))
    return match.group(1).lower() if match else ""


def holds_no_card(job: dict) -> bool:
    """Z-377: a zethus-core started with --backend mock holds no device memory, so it is not a GPU workload.

    One stray mock core made the owner's launcher refuse with exit 6 at 23:29 on 2026-11-02, and made this tool refuse a lease. The
    mock plugin is host arithmetic; it has no card context to share. Only a core whose backend is read as "mock" is let through: a hip core,
    any other backend, and a core whose command line does not say (or says it past what the listing can read) still count, and every
    other Zethus process (a gateway, a worker) counts whatever its arguments say.
    """
    return str(job.get("process", "")).lower().startswith("zethus-core") and core_backend(job) == "mock"


_UNSET = object()


def active_holders(holders: list[dict], min_dedicated: float, min_shared: float,
                   ignore_pids: set[int], adapter_mb: float | None = _UNSET) -> list[dict]:
    """Processes already holding GPU memory above the threshold.

    Z-491: a process in DESKTOP_SHELL is judged by the adapter-wide figure (adapter_dedicated_mb())
    less the dedicated memory the ignored pids hold (the adopted core and the acquirer, which the
    adapter total includes) against the bar, and by its own per-process row when the adapter figure
    cannot be read. The shared bar remains unchanged.
    """
    if adapter_mb is _UNSET:
        adapter_mb = adapter_dedicated_mb()

    ignored_dedicated = sum(
        float(row.get("dedicated_mb", 0.0) or 0.0)
        for row in holders
        if int(row.get("pid", 0) or 0) in ignore_pids
    )

    busy = []
    for row in holders:
        pid = int(row.get("pid", 0) or 0)
        if pid in ignore_pids:
            continue
        proc_raw = str(row.get("process", "")).lower()
        proc_base = proc_raw[:-4] if proc_raw.endswith(".exe") else proc_raw
        is_shell = proc_raw in DESKTOP_SHELL or proc_base in DESKTOP_SHELL

        if is_shell and adapter_mb is not None:
            effective_dedicated = adapter_mb - ignored_dedicated
        else:
            effective_dedicated = float(row.get("dedicated_mb", 0.0) or 0.0)

        if effective_dedicated >= min_dedicated or float(row.get("shared_mb", 0.0) or 0.0) >= min_shared:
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


def exclusive_create(lock: dict) -> tuple[bool, dict | None]:
    """Create LOCK only if it does not exist, so the test and the write are one kernel operation (Z-295).

    The old acquire read the state in a slow GPU-counter pass and then wrote the lock unconditionally: two
    acquirers inside that pass both read free, the second write replaced the first lease, and both receipts said
    ACQUIRED. `os.open(O_CREAT | O_EXCL)` lets exactly one caller create the file; the loser gets FileExistsError,
    reads what the winner left and is refused with that holder named. The read-back after writing is the second
    half: a create that is ours is confirmed by the file saying so, not assumed.
    """
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(str(LOCK), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError:
        return False, read_lock()
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(lock, indent=2) + "\n")
    current = read_lock() or {}
    return (current.get("start") == lock.get("start") and current.get("agent") == lock.get("agent")), current



def lock_age_seconds(lock: dict) -> float | None:
    try:
        text = str(lock.get("start"))
        if text[-1:] in ("Z", "z"):                  # Python 3.10's fromisoformat rejects the UTC suffix (3.11+ takes it)
            text = text[:-1] + "+00:00"
        started = datetime.fromisoformat(text)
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


def pid_commandline(pid: int | None) -> str:
    """The command line of a process by PID; "" if unreadable or dead (Z-484)."""
    if not pid:
        return ""
    try:
        script = f"$ErrorActionPreference = 'SilentlyContinue'; (Get-CimInstance Win32_Process -Filter 'ProcessId={int(pid)}').CommandLine"
        res = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
            capture_output=True, text=True, timeout=10,
        )
        return (res.stdout or "").strip()
    except Exception:
        return ""


def parse_coredir(cmdline: str | None) -> str | None:
    """Extract -CoreDir argument from a command line, or None if absent (Z-484)."""
    if not cmdline:
        return None
    m = re.search(r"-CoreDir(?:\s*[:=]\s*|\s+)(?:\"([^\"]+)\"|'([^']+)'|(\S+))", cmdline, re.IGNORECASE)
    if not m:
        return None
    return m.group(1) or m.group(2) or m.group(3)


def is_default_coredir(core_dir: str | None) -> bool:
    """True if core_dir is empty or ends with the default 'cores\\hip-main' (Z-484)."""
    if not core_dir:
        return True
    norm = core_dir.replace("/", "\\").rstrip("\\").lower()
    return norm.endswith(r"cores\hip-main") or norm == r"cores\hip-main"


def describe(lock: dict | None, state: str) -> str:
    if lock is None:
        return "free: no lease in Temp/gpu.lock"
    age = lock_age_seconds(lock)
    age_txt = f"{int(age // 60)} min" if age is not None else "unknown age"
    pid = lock.get("pid")
    pid_txt = f"pid {pid} ({'alive' if pid_alive(pid) else 'gone'})" if pid else "no pid recorded"
    agent = lock.get("agent", "?")
    cmdline = lock.get("commandline")
    if cmdline is None and pid:
        cmdline = pid_commandline(pid)
    core_dir = parse_coredir(cmdline)
    if core_dir and not is_default_coredir(core_dir):
        agent_label = f"test stack (core {core_dir})"
    else:
        agent_label = agent
    return (f"{state}: {agent_label} / {lock.get('app', '?')} on {lock.get('task', '?')} "
            f"since {lock.get('start', '?')} ({age_txt}, {pid_txt})")


def status_payload(min_dedicated: float, min_shared: float,
                   adopt_core: int | None = None,
                   acquirer_pid: int | None = None,
                   adapter_mb: float | None = _UNSET) -> dict:
    if adapter_mb is _UNSET:
        adapter_mb = adapter_dedicated_mb()
    lock = read_lock()
    state = lease_state(lock)
    holders = gpu_holders()
    ignore = {os.getpid()}
    if acquirer_pid is not None:
        try:
            ignore.add(int(acquirer_pid))
        except (ValueError, TypeError):
            pass
    if lock and lock.get("pid"):
        try:
            ignore.add(int(lock["pid"]))
        except (ValueError, TypeError):
            pass
    if adopt_core is not None:
        try:
            ignore.add(int(adopt_core))
        except (ValueError, TypeError):
            pass
    busy = active_holders(holders, min_dedicated, min_shared, ignore, adapter_mb=adapter_mb)
    listed = zethus_workloads()
    # the identity signal, joined to the counters so a caller can see whether a Zethus workload is also
    # holding memory - and, when it is a cold worker, that it is holding almost none
    by_pid = {row["pid"]: row for row in holders}
    for job in listed:
        row = by_pid.get(job["pid"]) or {}
        job["dedicated_mb"] = row.get("dedicated_mb", 0.0)
        job["shared_mb"] = row.get("shared_mb", 0.0)
    # Z-377: a mock-backend core is listed apart; it blocks neither a lease nor a HIP core
    workloads = [job for job in listed if not holds_no_card(job)]
    mock_cores = [job for job in listed if holds_no_card(job)]
    # "everything on the card is the desktop shell" - the state in which a memory bar can never read FREE
    baseline_only = bool(busy) and all(row["process"].lower() in DESKTOP_SHELL for row in busy)
    suggestion = None
    if baseline_only:
        # the largest desktop holder plus 10%, rounded up to the next 100 MB. Rounding keeps the printed
        # number from looking measured-to-the-megabyte when it is a floor, and 10% clears the compositor's
        # own spread (3071-3245 MB across this shift) while staying under a model-resident worker (3822 MB).
        largest = max(row["dedicated_mb"] for row in busy)
        suggestion = math.ceil(largest * 1.1 / 100.0) * 100.0
    return {
        "when": now_iso(),
        "host": HOST,
        "state": state,
        "lease": lock,
        "lease_line": describe(lock, state),
        "counters_ok": bool(holders),
        "adapter_dedicated_mb": adapter_mb,          # Z-336: the desktop's share, every process together
        "thresholds": {"dedicated_mb": min_dedicated, "shared_mb": min_shared},
        "gpu_holders": holders[:12],
        "workloads": workloads,
        "mock_cores": mock_cores,
        "baseline_only": baseline_only,
        "suggested_min_dedicated_mb": suggestion,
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
        # Z-336: the desktop's share as a number, the adapter total rather than a sum of per-process rows
        adapter = payload.get("adapter_dedicated_mb")
        print(f"[gpu] desktop share: {adapter if adapter is not None else 'unreadable'} MB dedicated across the card "
              f"(adapter total, every process together; the per-process rows count other windows' surfaces twice)")
        print(f"[verdict] {'FREE' if payload['free'] else 'NOT FREE'}"
              f"  (holder bar: dedicated >= {payload['thresholds']['dedicated_mb']:.0f} MB"
              f" or shared >= {payload['thresholds']['shared_mb']:.0f} MB)")
        # The identity signal. Rule 1 is about Zethus work, and on this machine the compositor outweighs a
        # cold worker, so a memory bar can be silent about a live gateway or loud about an empty one. Say
        # which Zethus processes are alive whether or not they hold memory, and say when the card's only
        # occupant is the desktop.
        jobs = payload.get("workloads") or []
        if jobs:
            print("[zethus] live Zethus GPU processes (identity, not memory):")
            for job in jobs:
                print(f"         pid {job['pid']:>6} {job['process']:<14} "
                      f"{job['dedicated_mb']:>9.1f} MB dedicated {job['shared_mb']:>7.1f} MB shared  "
                      f"{job['commandline'][:70]}")
        else:
            print("[zethus] no live Zethus GPU process")
        mock_cores = payload.get("mock_cores") or []
        if mock_cores:
            print("[zethus] mock-backend core, no card memory (not a GPU workload: it blocks neither a lease nor a HIP core; stop it by PID when it is yours):")
            for job in mock_cores:
                print(f"         pid {job['pid']:>6} {job['process']:<14} {job['commandline'][:70]}")
        if payload.get("baseline_only"):
            largest = max(row["dedicated_mb"] for row in payload["busy"])
            print(f"[note] the only memory above the bar belongs to the desktop shell "
                  f"({', '.join(sorted({row['process'] for row in payload['busy']}))}, {largest:.1f} MB per-process). "
                  f"This bar cannot read FREE here.")
            if payload.get("suggested_min_dedicated_mb"):
                print(f"       for a device run pass --min-dedicated-mb "
                      f"{payload['suggested_min_dedicated_mb']:.0f} or higher.")
    if payload["state"] == "stale":
        return 4
    return 0 if payload["free"] else 3


def cmd_acquire(args) -> int:
    adopt = getattr(args, "adopt_core", None)
    acquirer_pid = getattr(args, "pid", None)
    payload = status_payload(args.min_dedicated_mb, args.min_shared_mb,
                             adopt_core=adopt, acquirer_pid=acquirer_pid)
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
    # A lease answers "may I take the GPU", not "is the GPU idle". Live Zethus processes are invisible to the
    # memory bar once its threshold sits above the compositor - a cold worker shows 195.8 MB against dwm's
    # 3241.1 MB - so a raised bar can read FREE with a gateway, a worker and a native core all running. Say
    # so at acquire time and record it, rather than letting the acquirer believe the card is empty.
    jobs = payload.get("workloads") or []
    if jobs:
        print("[rule 1] live Zethus GPU processes are already running; a lease does not stop them:")
        for job in jobs:
            print(f"          pid {job['pid']:>6} {job['process']:<14} "
                  f"{job['dedicated_mb']:>9.1f} MB dedicated  {job['commandline'][:70]}")
        lock["zethus_workloads_at_acquire"] = [
            {"pid": job["pid"], "process": job["process"], "dedicated_mb": job["dedicated_mb"]}
            for job in jobs
        ]
    mocks = payload.get("mock_cores") or []
    if mocks:
        print("[note] a mock-backend core is alive; it holds no card memory and is left alone:")
        for job in mocks:
            print(f"          pid {job['pid']:>6} {job['process']:<14} {job['commandline'][:70]}")
        lock["mock_cores_at_acquire"] = [{"pid": job["pid"], "process": job["process"]} for job in mocks]
    # Z-295: a live core the acquirer did not start is a refusal, not a note. R1 stops cores by PID, and a lease
    # does not stop a process - the 13:11 window's core was ended by the second holder's by-name cleanup.
    cores = [job for job in jobs if str(job.get("process", "")).lower().startswith("zethus-core")]
    adopt = getattr(args, "adopt_core", None)
    if cores and not any(job["pid"] == adopt for job in cores):
        print("[refused] a native core this acquirer did not start is alive; stop that PID (R1) or claim it with --adopt-core PID:")
        for job in cores:
            print(f"          pid {job['pid']:>6} {job['process']} {job['dedicated_mb']:>9.1f} MB dedicated")
        write_receipt("acquire_refused", {**payload, "action": "acquire", "requested_by": args.agent,
                                          "reason": "a foreign native core is alive"})
        return 2
    if state == "stale":
        # Move the stale file aside rather than overwrite it: the move is atomic, so a second take-over cannot
        # both read "stale" and both write; whoever loses the exclusive create below is refused with the winner named.
        aside = LOCK.with_name(f"gpu.lock.stale.{os.getpid()}")
        try:
            os.replace(str(LOCK), str(aside))
            print(f"[stale] the stale lease is kept for audit at {aside.name}")
        except FileNotFoundError:
            pass                       # another acquirer took it between our read and here; the create decides
    won, current = exclusive_create(lock)
    if not won:
        holder = current or {}
        print(f"[refused] the lease was taken by another acquirer first: "
              f"{holder.get('agent')} / {holder.get('task')} since {holder.get('start')}")
        write_receipt("acquire_refused", {**payload, "action": "acquire", "requested_by": args.agent,
                                          "reason": "lost the exclusive create to another acquirer",
                                          "holder": holder})
        return 3
    receipt = write_receipt("acquire", {"action": "acquire", "verdict": "ACQUIRED", "lease": lock,
                                        # the bar that cleared the compositor belongs ON the receipt: without it
                                        # an ACQUIRED receipt cannot be audited for what it was allowed to ignore
                                        "thresholds": payload["thresholds"],
                                        "counters_ok": payload["counters_ok"],
                                        "zethus_workloads_at_acquire": payload.get("workloads") or [],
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
        # A live lease is released by the agent that holds it, and the caller says who that is. Naming nobody is not
        # "release my own": the tool cannot know who is calling, and the old `if args.agent and ...` let a bare `release`
        # delete anyone's live lease (Z-208, P0: a daemon whose acquire was refused did exactly that).
        holder = lock.get("agent")
        if args.agent != holder:
            if holder == "unreadable":
                way = "the lock file cannot be read: look at Temp/gpu.lock, then --force with the reason posted in MAILBOX.md"
            else:
                way = f"release it with --agent {holder}, or use --force only if you are sure"
            caller = f"not {args.agent}" if args.agent else "and no --agent was given"
            print(f"[refused] lease is held by {holder}, {caller}; {way}")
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
    p_acquire.add_argument("--adopt-core", type=int, default=None, dest="adopt_core",
                           help="PID of a native core this acquirer already started; acquire refuses while a core "
                                "it cannot claim is alive (Z-295, R1)")
    p_acquire.set_defaults(func=cmd_acquire)

    p_release = sub.add_parser("release", help="release the lease")
    p_release.add_argument("--agent", default="",
                           help="the agent that holds the lease; a live lease is refused (exit 3) unless this names its holder")
    p_release.add_argument("--force", action="store_true",
                           help="drop a live lease whoever holds it (the QA lead's repair tool; post the reason in MAILBOX.md first)")
    p_release.set_defaults(func=cmd_release)

    p_audit = sub.add_parser("audit", parents=[common], help="status + receipt for the QA log")
    p_audit.set_defaults(func=cmd_audit)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

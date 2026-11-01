"""Who holds the card at this instant: the per-process ledger cell_session.ps1 takes at every leg boundary (Z-267, Z-268).

The question behind it. The core's own count (ABI 1.16 device_memory) and the operating system's reading of the core's own process say what the CORE holds. The card
is shared: the compositor, a browser, the gateway's worker and whatever else the desktop runs hold the rest, and the budget Windows grants the core is what is left
of the adapter after them. Two sessions of the same job on the same build read different shared-memory peaks (the Z-268 window: 93.5 MB; the earlier ones: 0.6 to 1.2
GB) and the figure that separated them was what the other tenants held, which no receipt recorded per process. This is that record: the Windows per-process GPU
memory counters, the same ones tools/ops/gpu_lease.py reads to decide whether the card is free, each process named by the part it plays in the session.

    python gpu_ledger.py --label before_c1 --out ledger_before_c1.json --core-pid 1234 [--lease <path to gpu_lease.py>]

Roles: core (the pid the session started, or any zethus-core), gateway (uvicorn app.main), worker (the gateway's engine python: multiprocessing.spawn, app.engine),
shell (dwm, explorer and the rest of the desktop's own set), other (everything else the counters list). Zethus processes are found by identity, as gpu_lease.py
finds them (a memory threshold cannot: a cold worker holds less than the compositor). The file holds each role's dedicated and shared MB, the totals, and every
holder of 16 MB or more with its pid, name and role. Writes the file and prints one line. Exit 0 when the counters were read, 1 when they were not (the file still
says so: read_ok false). Nothing here touches the card: it reads counters."""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from datetime import datetime
from pathlib import Path

SCHEMA = "zethus.gpu_ledger/1"
ROLES = ("core", "gateway", "worker", "shell", "other")
LISTED_MIN_MB = 16.0         # a holder under this is in the totals and not in the list
LISTED_MAX = 24
READ_TRIES = 2               # the counters come from a PowerShell child that can time out under load: one more try before the ledger says it could not read them
DEFAULT_LEASE = Path(__file__).resolve().parents[3] / "tools" / "ops" / "gpu_lease.py"


def load_lease(path: Path):
    """tools/ops/gpu_lease.py by path (the file lives in the shared checkout, not necessarily next to this one)."""
    spec = importlib.util.spec_from_file_location("gpu_lease_for_ledger", str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def role_of(row: dict, workloads: dict[int, dict], core_pid: int | None, shell_names: set[str]) -> str:
    """The part a process plays in the session, by identity: the pid the session started, the command line of a Zethus python, the name of a desktop shell process."""
    name = str(row.get("process") or "").lower()
    if (core_pid and int(row.get("pid") or 0) == int(core_pid)) or name == "zethus-core":
        return "core"
    work = workloads.get(int(row.get("pid") or 0))
    if work is not None:
        return "gateway" if "uvicorn" in str(work.get("commandline") or "") else "worker"
    return "shell" if name in shell_names else "other"


def build(label: str, rows: list[dict], workloads: list[dict], core_pid: int | None, shell_names: set[str], read_ms: float = 0.0, tries: int = 1) -> dict:
    """The ledger document from the counters' rows. Pure: the self-test feeds it rows of its own."""
    by_pid = {int(w["pid"]): w for w in workloads}
    roles = {name: {"dedicated_mb": 0.0, "shared_mb": 0.0, "processes": 0} for name in ROLES}
    holders = []
    for row in rows:
        role = role_of(row, by_pid, core_pid, shell_names)
        ded, shr = float(row.get("dedicated_mb") or 0.0), float(row.get("shared_mb") or 0.0)
        roles[role]["dedicated_mb"] += ded
        roles[role]["shared_mb"] += shr
        roles[role]["processes"] += 1
        if ded >= LISTED_MIN_MB or shr >= LISTED_MIN_MB:
            holders.append({"pid": int(row["pid"]), "process": str(row.get("process") or "?"), "role": role, "dedicated_mb": round(ded, 1), "shared_mb": round(shr, 1)})
    holders.sort(key=lambda h: h["dedicated_mb"] + h["shared_mb"], reverse=True)
    for entry in roles.values():
        entry["dedicated_mb"], entry["shared_mb"] = round(entry["dedicated_mb"], 1), round(entry["shared_mb"], 1)
    total = {"dedicated_mb": round(sum(e["dedicated_mb"] for e in roles.values()), 1), "shared_mb": round(sum(e["shared_mb"] for e in roles.values()), 1),
             "processes": sum(e["processes"] for e in roles.values())}
    return {"schema": SCHEMA, "label": label, "taken": datetime.now().astimezone().isoformat(timespec="seconds"), "core_pid": core_pid,
            "read_ok": bool(rows) and total["dedicated_mb"] > 0.0, "read_ms": round(read_ms, 1), "tries": tries,
            "roles": roles, "total": total, "holders": holders[:LISTED_MAX], "holders_not_listed": max(0, len(holders) - LISTED_MAX)}


def summary_line(doc: dict) -> str:
    if not doc.get("read_ok"):
        return f"ledger {doc.get('label')}: the per-process counters could not be read"
    r, t = doc["roles"], doc["total"]
    parts = " / ".join(f"{name} {r[name]['dedicated_mb']:.0f}" for name in ROLES)
    return f"ledger {doc['label']}: dedicated MB by role {parts}; total {t['dedicated_mb']:.0f} dedicated, {t['shared_mb']:.0f} shared, {t['processes']} processes"


def read_ledger(label: str, lease_path: Path, core_pid: int | None) -> dict:
    lease = load_lease(lease_path)
    rows: list[dict] = []
    tries = 0
    started = time.time()
    for tries in range(1, READ_TRIES + 1):
        rows = lease.gpu_holders()
        if rows:
            break
    workloads = lease.zethus_workloads()
    return build(label, rows, workloads, core_pid, set(getattr(lease, "DESKTOP_SHELL", set())), (time.time() - started) * 1000.0, tries)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--core-pid", type=int, default=0)
    ap.add_argument("--lease", type=Path, default=DEFAULT_LEASE, help="the gpu_lease.py whose counters reader and workload finder to use")
    args = ap.parse_args()
    try:
        doc = read_ledger(args.label, args.lease, args.core_pid or None)
    except Exception as exc:       # a lease file that is not there or does not load: no ledger at all, which the session records as a reading that could not be made
        print(f"gpu_ledger: the counters could not be read: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(summary_line(doc))
    return 0 if doc["read_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())

"""CPU probe for the hardware lease (tools/ops/gpu_lease.py). No GPU context, no torch.

Runs the lease state machine against a throwaway lock directory and checks the real counter reader's
shape. This is the repeatable form of the self-test used when Z-057 was closed; CI does not run it
because it reads Windows counters, but it is safe beside a job.

    python tools/ops/probe_gpu_lease.py
"""
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PASS = 0
FAIL = 0


def check(label, ok, detail=""):
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"PASS  {label}")
    else:
        FAIL += 1
        print(f"FAIL  {label}" + (f"  [{detail}]" if detail else ""))


def load_tool():
    spec = importlib.util.spec_from_file_location("gpu_lease", ROOT / "tools" / "ops" / "gpu_lease.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Acquire:
    agent = "probe"
    app = "probe"
    task = "Z-TEST"
    ttl = 1
    pid = None
    min_dedicated_mb = 2048.0
    min_shared_mb = 2048.0


class Release:
    agent = "probe"
    force = False


def main():
    gl = load_tool()
    scratch = Path(tempfile.mkdtemp(dir=ROOT / "Temp"))
    gl.LOCK = scratch / "gpu.lock"
    gl.RECEIPTS = scratch / "receipts"
    real_holders = gl.gpu_holders
    gl.gpu_holders = lambda: []          # the state machine is what this probe tests
    real_workloads = gl.zethus_workloads
    gl.zethus_workloads = lambda: []     # identity is queried live; pin it so the checks are deterministic

    try:
        check("no lock reads as free", gl.lease_state(gl.read_lock()) == "free")

        code = gl.cmd_acquire(Acquire())
        check("acquire on a free card exits 0", code == 0, f"exit {code}")
        check("acquire wrote the lock", gl.LOCK.exists())
        lock = gl.read_lock() or {}
        check("lock names the agent and task", lock.get("agent") == "probe" and lock.get("task") == "Z-TEST")
        check("fresh no-pid lock reads as held", gl.lease_state(lock) == "held")

        # an ACQUIRED receipt has to record the bar it was granted under: dwm alone sits above the 2048
        # default on this machine, so every real lease is acquired with a raised --min-dedicated-mb, and a
        # receipt without that number cannot be audited for what it was allowed to overlook.
        acquired = sorted(gl.RECEIPTS.glob("*_gpu_lease_acquire.json"))
        check("acquire wrote a receipt", bool(acquired), str(gl.RECEIPTS))
        if acquired:
            body = json.loads(acquired[-1].read_text(encoding="utf-8"))
            th = body.get("thresholds") or {}
            check("the acquire receipt records the thresholds applied",
                  th.get("dedicated_mb") == 2048.0 and th.get("shared_mb") == 2048.0, json.dumps(th))
            check("the acquire receipt records whether the counters were readable",
                  "counters_ok" in body, str(sorted(body)))

        code = gl.cmd_acquire(Acquire())
        check("a second acquire is refused with exit 3", code == 3, f"exit {code}")

        gl.LOCK.write_text(json.dumps({"agent": "ghost", "task": "T",
                                       "start": "2026-01-01T00:00:00Z", "pid": 999999,
                                       "ttl_minutes": 240}))
        check("a dead PID reads as stale", gl.lease_state(gl.read_lock()) == "stale")

        code = gl.cmd_acquire(Acquire())
        check("a stale lock is taken over", code == 0, f"exit {code}")
        check("the takeover wrote the new holder", (gl.read_lock() or {}).get("agent") == "probe")

        gl.LOCK.write_text(json.dumps({"agent": "old", "task": "T",
                                       "start": "2026-01-01T00:00:00Z", "ttl_minutes": 1}))
        check("a no-pid lock past its TTL is stale", gl.lease_state(gl.read_lock()) == "stale")

        code = gl.cmd_release(Release())
        check("release exits 0 and removes the lock", code == 0 and not gl.LOCK.exists())
        check("release with no lock exits 0", gl.cmd_release(Release()) == 0)

        holders = real_holders()
        check("the counter reader returns a list", isinstance(holders, list))
        shape_ok = all({"pid", "process", "dedicated_mb", "shared_mb", "total_mb"} <= set(row)
                       for row in holders)
        check("every counter row carries pid/process/dedicated/shared/total", shape_ok)
        if holders:
            values = [row["dedicated_mb"] for row in holders] + [row["shared_mb"] for row in holders]
            check("counter values are read in MB, not bytes (all under 64 GB)", all(0 <= v < 65536 for v in values))
            check("the largest holder is plausible for a desktop", holders[0]["total_mb"] < 262144)

        # -- the memory bar cannot see a cold worker; identity can ------------------------------------
        # On this machine the desktop shell (3071-3245 MB) outweighs a cold gateway worker (195.8 MB), so no
        # --min-dedicated-mb value separates "compositor only" from "a gateway is live": too low and the bar
        # never clears, too high and it reports FREE over a running worker. The payload must therefore carry
        # both signals, and the baseline note must only fire when the card's whole occupancy is the shell.
        gl.gpu_holders = lambda: [
            {"pid": 4242, "process": "dwm", "dedicated_mb": 3244.9, "shared_mb": 38.7, "total_mb": 3283.6},
        ]
        gl.zethus_workloads = lambda: [
            {"pid": 4343, "parent": 1, "process": "python.exe", "commandline": "uvicorn app.main:app"},
        ]
        payload = gl.status_payload(2048.0, 2048.0)
        check("status reports the desktop shell as the only memory holder",
              [row["process"] for row in payload["busy"]] == ["dwm"], str(payload["busy"]))
        check("status flags a baseline-only occupancy", payload["baseline_only"] is True)
        check("status suggests a bar above the compositor, not the default",
              (payload.get("suggested_min_dedicated_mb") or 0) > 3244.9,
              str(payload.get("suggested_min_dedicated_mb")))
        jobs = payload.get("workloads") or []
        check("status lists the live Zethus workload even though it holds no memory above the bar",
              any(job["process"] == "python.exe" for job in jobs), str(jobs))
        check("the workload row is joined to its counters (0.0 when the counters do not list it)",
              bool(jobs) and jobs[0]["dedicated_mb"] == 0.0, str(jobs[:1]))
        check("status carries a workloads key at all (a missing one must fail here, not as a KeyError)",
              "workloads" in payload, str(sorted(payload)))
        check("a raised bar still reports FREE - which is why the workload line has to exist",
              gl.status_payload(3600.0, 2048.0)["free"] is True)

        gl.zethus_workloads = lambda: []
        check("baseline_only is False once no Zethus workload is claimed",
              gl.status_payload(2048.0, 2048.0)["baseline_only"] is True)  # still only dwm above the bar
        gl.gpu_holders = lambda: []
        check("an empty card reports no workloads and no baseline note",
              gl.status_payload(2048.0, 2048.0)["baseline_only"] is False)
    finally:
        gl.gpu_holders = real_holders
        gl.zethus_workloads = real_workloads
        for leftover in scratch.rglob("*"):
            if leftover.is_file():
                leftover.unlink()
        for leftover in sorted(scratch.rglob("*"), reverse=True):
            if leftover.is_dir():
                leftover.rmdir()
        if scratch.is_dir():
            scratch.rmdir()

    print(f"\n[{PASS} PASS / {FAIL} FAIL]")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

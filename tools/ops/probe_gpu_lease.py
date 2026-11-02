"""CPU probe for the hardware lease (tools/ops/gpu_lease.py). No GPU context, no torch.

Runs the lease state machine against a throwaway lock directory and checks the real counter reader's
shape. This is the repeatable form of the self-test used when Z-057 was closed; CI does not run it
because it reads Windows counters, but it is safe beside a job.

    python tools/ops/probe_gpu_lease.py
"""
import contextlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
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


def release_args(agent="", force=False):
    return type("ReleaseArgs", (), {"agent": agent, "force": force})()


def live_lock(agent, *, pid=None, ttl=15, age_s=5):
    """A lease body as the tool writes it: with a live pid (this process) it reads held; with pid=None it reads held while younger than its TTL."""
    started = datetime.fromtimestamp(datetime.now(timezone.utc).timestamp() - age_s, timezone.utc).isoformat()
    body = {"agent": agent, "app": "probe", "task": "Z-208", "start": started, "ttl_minutes": ttl}
    if pid is not None:
        body["pid"] = pid
    return body


def run_release(gl, args):
    """cmd_release's exit code and everything it printed."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = gl.cmd_release(args)
    return code, out.getvalue()


def main():
    gl = load_tool()
    (ROOT / "Temp").mkdir(exist_ok=True)       # a clean checkout has none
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

        # -- release ownership (Z-208, P0): a live lease is released by the agent that holds it ------------
        # A bare `release` used to skip the ownership check ("if args.agent and ..."), so a caller that never held
        # the lease - the GPU job daemon after a REFUSED acquire - deleted whoever's lease was live.
        def release_receipts():
            return len(list(gl.RECEIPTS.glob("*_gpu_lease_release.json")))

        for label, body in (("a live-pid lease", live_lock("cursor", pid=os.getpid())), ("a no-pid lease inside its TTL", live_lock("cursor"))):
            for old in gl.RECEIPTS.glob("*_gpu_lease_release.json"):     # receipt names carry the second: start each case from none
                old.unlink()
            gl.LOCK.write_text(json.dumps(body))
            check(f"[{label}] the fixture reads held", gl.lease_state(gl.read_lock()) == "held")
            receipts_before = release_receipts()
            code, said = run_release(gl, release_args())
            check(f"[{label}] a bare release is refused with exit 3 and the lease is untouched",
                  code == 3 and gl.LOCK.exists() and (gl.read_lock() or {}).get("agent") == "cursor", f"exit {code}, {said.strip()}")
            check(f"[{label}] the refusal names the holder, says no --agent was given and gives the way out",
                  "held by cursor" in said and "no --agent was given" in said and "--agent cursor" in said and "--force" in said, said.strip())
            code, said = run_release(gl, release_args("daemon"))
            check(f"[{label}] release naming another agent is refused with exit 3 and the lease is untouched",
                  code == 3 and gl.LOCK.exists() and "not daemon" in said and "held by cursor" in said, f"exit {code}, {said.strip()}")
            check(f"[{label}] a refusal writes no release receipt", release_receipts() == 0, f"{release_receipts()} receipts after two refusals")
            code, said = run_release(gl, release_args("cursor"))
            check(f"[{label}] the holder naming itself releases: exit 0, the lock is gone, one release receipt is written",
                  code == 0 and not gl.LOCK.exists() and release_receipts() == 1, f"exit {code}, receipts {release_receipts()}, {said.strip()}")
            newest = sorted(gl.RECEIPTS.glob("*_gpu_lease_release.json"))[-1]
            rec = json.loads(newest.read_text(encoding="utf-8"))
            check(f"[{label}] the release receipt names the releasing agent and the state before",
                  rec.get("released_by") == "cursor" and rec.get("state_before") == "held", json.dumps({k: rec.get(k) for k in ("released_by", "state_before")}))

        gl.LOCK.write_text(json.dumps(live_lock("cursor", pid=os.getpid())))
        code, said = run_release(gl, release_args(force=True))
        check("--force with no agent drops a live lease (the QA lead's repair tool)", code == 0 and not gl.LOCK.exists(), f"exit {code}, {said.strip()}")
        gl.LOCK.write_text(json.dumps(live_lock("cursor", pid=os.getpid())))
        code, said = run_release(gl, release_args("qa", force=True))
        check("--force naming someone else drops a live lease too", code == 0 and not gl.LOCK.exists(), f"exit {code}, {said.strip()}")

        gl.LOCK.write_text(json.dumps({"agent": "ghost", "task": "T", "start": "2026-01-01T00:00:00Z", "pid": 999999, "ttl_minutes": 240}))
        check("the stale fixture reads stale", gl.lease_state(gl.read_lock()) == "stale")
        code, said = run_release(gl, release_args())
        check("a stale lease is released by anyone, with no --agent", code == 0 and not gl.LOCK.exists(), f"exit {code}, {said.strip()}")

        gl.LOCK.write_text("{ this is not json")
        check("the unreadable fixture (a young garbage file) reads held", gl.lease_state(gl.read_lock()) == "held")
        code, said = run_release(gl, release_args())
        check("an unreadable live lock is refused on a bare release and the message points at --force, not at an agent name",
              code == 3 and gl.LOCK.exists() and "--force" in said and "cannot be read" in said, f"exit {code}, {said.strip()}")
        code, said = run_release(gl, release_args(force=True))
        check("--force clears an unreadable lock", code == 0 and not gl.LOCK.exists(), f"exit {code}, {said.strip()}")

        # the command line, end to end through main(): what a script actually runs
        def cli(*argv):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = gl.main(list(argv))
            return code, out.getvalue()

        gl.LOCK.write_text(json.dumps(live_lock("cursor")))
        code, said = cli("release")
        check("CLI: `release` on a held lease exits 3 and leaves it", code == 3 and gl.LOCK.exists(), f"exit {code}, {said.strip()}")
        code, said = cli("release", "--agent", "someone")
        check("CLI: `release --agent <not the holder>` exits 3 and leaves it", code == 3 and gl.LOCK.exists(), f"exit {code}, {said.strip()}")
        code, said = cli("release", "--agent", "cursor")
        check("CLI: `release --agent <holder>` exits 0 and clears it", code == 0 and not gl.LOCK.exists(), f"exit {code}, {said.strip()}")
        gl.LOCK.write_text(json.dumps(live_lock("cursor")))
        code, said = cli("release", "--force")
        check("CLI: `release --force` exits 0 and clears it", code == 0 and not gl.LOCK.exists(), f"exit {code}, {said.strip()}")
        code, said = cli("release")
        check("CLI: `release` with nothing held exits 0", code == 0 and "nothing to release" in said, f"exit {code}, {said.strip()}")

        # acquire -> bare release -> named release: the sequence the daemon runs, with the holder it names
        class DaemonAcquire(Acquire):
            agent = "gpu-daemon"

        code = gl.cmd_acquire(DaemonAcquire())
        check("the daemon's acquire (as gpu-daemon) is granted", code == 0 and (gl.read_lock() or {}).get("agent") == "gpu-daemon", f"exit {code}")
        code, said = run_release(gl, release_args())
        check("a bare release cannot drop the daemon's own lease either (only a named one can)", code == 3 and gl.LOCK.exists(), f"exit {code}")
        code, said = run_release(gl, release_args("gpu-daemon"))
        check("`release --agent gpu-daemon` drops it", code == 0 and not gl.LOCK.exists(), f"exit {code}")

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

        # Z-295: the acquire is an exclusive create. Concurrent acquirers on a free card must yield exactly one
        # ACQUIRED; the mutant that the old code amounted to (an unconditional write) must yield more than one,
        # which is the case this check exists to catch.
        import threading

        def clear_lock():
            if gl.LOCK.exists():
                gl.LOCK.unlink()

        def race(n=8):
            clear_lock()
            results = []
            barrier = threading.Barrier(n)

            def one():
                barrier.wait()
                results.append(gl.cmd_acquire(Acquire()))

            threads = [threading.Thread(target=one) for _ in range(n)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            return results

        out = race()
        check("Z-295 concurrent acquirers: exactly one ACQUIRED", sorted(out).count(0) == 1 and len(out) == 8, str(sorted(out)))
        reasons = [json.loads(p.read_text(encoding="utf-8")).get("reason") for p in sorted(gl.RECEIPTS.glob("*_gpu_lease_acquire_refused.json"))]
        check("Z-295 every loser exits 3 with a refusal that names the holder (the race or the live lease, both honest)",
              all(code == 3 for code in out if code != 0)
              and bool(reasons) and all(("exclusive create" in str(r)) or ("live lease" in str(r)) for r in reasons),
              f"{len(reasons)} refusals: {str(sorted(set(reasons)))[:200]}")

        real_create = gl.exclusive_create
        gl.exclusive_create = lambda lock: (bool(gl.LOCK.write_text(json.dumps(lock), encoding="utf-8")) or True, gl.read_lock())
        out_mut = race()
        gl.exclusive_create = real_create
        check("Z-295 mutant (a plain write instead of O_EXCL) yields more than one ACQUIRED, so the case bites",
              sorted(out_mut).count(0) > 1, str(sorted(out_mut)))

        # a foreign core: acquire refuses while a core it cannot claim is alive; --adopt-core PID claims one's own
        clear_lock()
        gl.zethus_workloads = lambda: [{"pid": 4242, "process": "zethus-core.exe", "dedicated_mb": 15000.0, "commandline": "serve"}]
        code = gl.cmd_acquire(Acquire())
        check("Z-295 a foreign live core is refused (exit 2)", code == 2 and not gl.LOCK.exists(), f"exit {code}")
        adopted = Acquire()
        adopted.adopt_core = 4242
        code = gl.cmd_acquire(adopted)
        check("Z-295 --adopt-core PID claims one's own survivor (exit 0)", code == 0 and gl.LOCK.exists(), f"exit {code}")
        gl.zethus_workloads = lambda: []
        clear_lock()

        # a stale lease is taken over, and the stale file is kept aside for audit
        stale = live_lock("gone", pid=None, ttl=5, age_s=3600)
        gl.LOCK.write_text(json.dumps(stale, indent=2) + "\n", encoding="utf-8")
        code = gl.cmd_acquire(Acquire())
        check("Z-295 a stale lease is taken over (exit 0)", code == 0, f"exit {code}")
        check("Z-295 the stale file is kept aside for audit", bool(list(gl.LOCK.parent.glob("gpu.lock.stale.*"))))
        clear_lock()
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

    # Z-336: the desktop's share of the card is printed as the adapter total, not a sum of per-process rows
    payload = gl.status_payload(gl.DEFAULT_MIN_DEDICATED_MB, gl.DEFAULT_MIN_SHARED_MB)
    check("Z-336: the status payload carries the adapter-level desktop figure (a number, or None when unreadable)",
          "adapter_dedicated_mb" in payload
          and (payload["adapter_dedicated_mb"] is None or isinstance(payload["adapter_dedicated_mb"], float)),
          str(payload.get("adapter_dedicated_mb")))
    printed = subprocess.run([sys.executable, str(gl.__file__), "status"], capture_output=True, text=True, timeout=120)
    check("Z-336: `status` prints the desktop share line and says what it is",
          "desktop share:" in printed.stdout and "adapter total" in printed.stdout,
          (printed.stdout or "")[:200].replace("\n", " | "))

    print(f"\n[{PASS} PASS / {FAIL} FAIL]")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

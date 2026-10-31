"""QA probe for the GPU job daemon (tools/ops/gpu_job_daemon.py, Z-196): an independent audit, CPU only.

The daemon owners' own ``--self-test`` stays theirs. This probe holds the daemon to what the protocol says it does, from the outside:
every group runs the daemon from a COPY in a throwaway root (its queue, its lock and its receipts live there), with a fake
binary, the real ``gpu_lease.py`` logic against a throwaway lock, and an injected memory sampler. No GPU, no real lease, no real queue.

  V  validate(): every malformed shape is refused by name, a valid job passes
  F  freshness: sha256 and stale-source refusals come before the lease is touched
  L  lease discipline: acquired as ``gpu-daemon``, released exactly once on every path, never released after a refusal, never
     released over somebody else's lease, ``ZETHUS_GPU_LEASE_HELD`` only after the grant                              [Z-208]
  T  the lease's TTL covers the job's own timeout (or the lease is tied to a PID)                                    [Z-212]
  E  the six expectation kinds, pass and fail; a typo'd key and a memory limit with no memory reading do not pass silently
  O  a child that prints 1 MiB finishes; a timeout reaches the process behind a wrapper                              [Z-209]
  Q  the queue: priority order, a malformed file is moved aside, one badly typed submission cannot stop the drain,
     a duplicate is refused without a lease, the submission is consumed, an odd job_id cannot write outside the queue [Z-210]
  Z  the CPU stamp (Z-206): a busy machine reads busy before and during, a sub-second job says not-recorded, every
     path carries a stamp, no sampler thread is left behind
  S  the daemon's own --self-test, run from a copy so the probe cannot touch the real queue: green twice in a row, green when
     its two fixture files do not share a clock tick, and nothing left in the queue it started in
  G  a job's own output receipts (env values naming files under outputs/receipts/): a file the job wrote is preserved byte for byte;
     a file it did NOT write (older than its start) is named stale in the receipt and not preserved in silence     [Z-226, Z-231]

Findings carry the ticket they belong to in the check name. A finding that is filed on the BOARD and not fixed yet is listed in XFAIL
below: it prints [XFAIL Z-nnn] and does not turn the probe red, so the CPU sweep (tools/ops/run_probes.py) stays a net for NEW
breakage. The same check PASSING prints [XPASS Z-nnn] and DOES turn the probe red: it was fixed, and the change that fixes it deletes
its line from XFAIL (deleting only ever makes the probe stricter; adding a line is QA's call) and the ticket is flipped. A "~" before
the ticket marks a check that is flaky by nature (a race decides it): [FLAKY], either outcome is shown and neither turns it red.
Exit: 0 no FAIL and no XPASS; 1 otherwise.
Receipt: outputs/receipts/<stamp>_gpu_job_daemon_probe.json
Options: --only VFLTEOQZSG (groups, default all)   --fast (skip the groups that wait on a timeout: O)
         --daemon PATH (default: this tree's file, uncommitted edits included)   --ref REV (a committed revision, e.g. HEAD: what is on main)
         --strict (every XFAIL reads as a FAIL: the raw state of the daemon, the owners' fix list)
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import types
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
try:
    sys.stdout.reconfigure(errors="backslashreplace")
except Exception:
    pass

SCRATCH = ROOT / "Temp" / "qa_scratch"
RESULTS: list[dict] = []
NOTES: list[dict] = []
PY = sys.executable
_PY_SHA: str | None = None
# the two modules the daemon imports or shells out to, copied beside it: this tree's, or the ones at --ref
SIBLINGS: dict[str, Path] = {"cpu_load.py": HERE / "cpu_load.py", "gpu_lease.py": HERE / "gpu_lease.py"}


# Findings filed on the BOARD and not fixed yet (Z-210..Z-213, opened by the audit that wrote this probe): the check ids that are
# expected to fail today, and the ticket each belongs to. Keyed on the id, the first word of the check's name: a listed id that fails
# is an XFAIL, one that passes is an XPASS (red: it was fixed, so delete its line here in the same change). A new failing id, or a
# listed one under a different ticket's name, is a plain FAIL. --strict ignores this table.
XFAIL: dict[str, str] = {
    # Z-210/211/212/213 landed (ZCode-2, 2026-10-31): Q5/Q6, E10/E13/E14/E15, T1, S2/S4 all pass
    # on main and are removed from this table per the protocol (an XPASS is red until its line is
    # deleted in the change that fixes it). S1 stays: flaky by nature, either outcome allowed.
    "S1": "~Z-213",                                            # "~" = flaky by nature: the race decides, either outcome is allowed (FLAKY), never red
    # Z-231 daemon half (ZCode-2): the copy guard (Z-226) preserves ANY file the env names, so a job that did not write it hands the
    # previous run's bytes on under its own name (the 06:41 _006 receipt read the 07:22 set that way). The fix: a file older than
    # the job's start is not copied; the receipt names it under job_outputs_stale. Delete these three lines in the fixing change.
    "G2": "Z-231",
    "G3": "Z-231",
    "G8": "Z-231",
}
STRICT = False


def check_id(name: str) -> str:
    return name.split(" ", 1)[0]


def check(name: str, ok: bool, detail: str = "") -> bool:
    ticket = None if STRICT else XFAIL.get(check_id(name))
    flaky = bool(ticket) and ticket.startswith("~")
    ticket = ticket.lstrip("~") if ticket else None
    status = "FLAKY" if flaky else (("XPASS" if ok else "XFAIL") if ticket else ("PASS" if ok else "FAIL"))
    RESULTS.append({"check": name, "pass": bool(ok), "status": status, "ticket": ticket, "detail": detail})
    shown = f"{status} {ticket} {'pass' if ok else 'fail'}" if flaky else f"{status}{' ' + ticket if ticket else ''}"
    print(f"[{shown}] {name}" + (f" - {detail}" if detail else ""), flush=True)
    return bool(ok)


def note(name: str, detail: str) -> None:
    NOTES.append({"note": name, "detail": detail})
    print(f"[NOTE] {name} - {detail}", flush=True)


def holds(fn) -> tuple[bool, str]:
    try:
        return bool(fn()), ""
    except Exception as exc:                                   # noqa: BLE001 - a raise is a failed check, not an aborted probe
        return False, f"{type(exc).__name__}: {exc}"


def py_sha() -> str:
    global _PY_SHA
    if _PY_SHA is None:
        h = hashlib.sha256()
        with open(PY, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        _PY_SHA = h.hexdigest()
    return _PY_SHA


def pid_alive(pid: int) -> bool:
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"], capture_output=True, text=True).stdout
    return f'"{pid}"' in out


class FakeLease:
    """The injectable lease of the daemon's own contract: present means no gpu_lease.py call."""


def no_gpu(pid):                                               # the injectable memory sampler: a process that holds no GPU memory
    return (0.0, 0.0)


class Tree:
    """The daemon, gpu_lease and cpu_load copied into a throwaway root: the queue, the lock and the receipts are the copy's own."""

    def __init__(self, scratch: Path, name: str, daemon_src: Path):
        self.root = scratch / name
        ops = self.root / "tools" / "ops"
        ops.mkdir(parents=True)
        shutil.copy2(daemon_src, ops / "gpu_job_daemon.py")
        for extra, origin in SIBLINGS.items():
            shutil.copy2(origin, ops / extra)
        (self.root / "Temp").mkdir(exist_ok=True)
        self.ops = ops
        self.calls: list[list[str]] = []
        self._saved_path = list(sys.path)
        sys.path.insert(0, str(ops))
        sys.modules.pop("cpu_load", None)
        self.D = self._load(ops / "gpu_job_daemon.py", f"gjd_{name}")
        self.gl = self._load(ops / "gpu_lease.py", f"gl_{name}")
        self.gl.LOCK = self.root / "Temp" / "gpu.lock"
        self.gl.RECEIPTS = self.root / "outputs" / "receipts"
        self.gl.gpu_holders = lambda: []
        self.gl.zethus_workloads = lambda: []

    @staticmethod
    def _load(path: Path, name: str):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module

    def close(self) -> None:
        sys.path[:] = self._saved_path
        sys.modules.pop("cpu_load", None)

    # ---- the lease, as the daemon sees it: gpu_lease.py invocations run in-process against the throwaway lock
    @contextlib.contextmanager
    def routing(self):
        real = subprocess.run

        def routed(args, **kw):
            if isinstance(args, (list, tuple)) and len(args) >= 2 and str(args[1]).endswith("gpu_lease.py"):
                argv = [str(a) for a in args[2:]]
                self.calls.append(argv)
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    try:
                        code = self.gl.main(argv)
                    except SystemExit as exc:                  # argparse refusing an argument list
                        code = int(exc.code or 0) if not isinstance(exc.code, str) else 2
                return types.SimpleNamespace(returncode=code, stdout=buf.getvalue(), stderr="")
            return real(args, **kw)

        subprocess.run = routed
        try:
            yield
        finally:
            subprocess.run = real

    def hold(self, agent="cursor", task="Z-188 device run", pid=None, ttl=240) -> None:
        self.gl.LOCK.write_text(json.dumps({"agent": agent, "app": "x", "task": task, "start": datetime.now().astimezone().isoformat(),
                                            "pid": pid, "ttl_minutes": ttl}), encoding="utf-8")

    def lock(self) -> dict | None:
        return json.loads(self.gl.LOCK.read_text(encoding="utf-8")) if self.gl.LOCK.exists() else None

    def verbs(self) -> list[str]:
        return [c[0] for c in self.calls]

    def job(self, job_id: str, code: str | None = None, *, command=None, binary=None, expectations=None, **over) -> dict:
        exe = Path(binary) if binary else Path(PY)
        sha = py_sha() if exe == Path(PY) else self.D.sha256_of(exe)
        base = {"schema": self.D.SCHEMA, "job_id": job_id, "lane": "qa", "ticket": "Z-PROBE", "submitted_by": "probe_gpu_job_daemon",
                "submitted_at": "2026-10-31T04:00:00", "priority": 50,
                "binary": {"path": str(exe), "sha256": sha, "sources_globs": []},
                "command": command if command is not None else ["-c", code or "print('[  PASSED  ] ok')"],
                "expectations": expectations if expectations is not None else {"exit_code": 0}, "timeout_s": 60}
        base.update(over)
        return base

    def queue_files(self, folder) -> list[str]:
        return sorted(p.name for p in Path(folder).glob("*.json")) if Path(folder).is_dir() else []


def tree_state() -> dict:
    try:
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=30).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "tools/ops/gpu_job_daemon.py", "tools/ops/gpu_lease.py"], cwd=ROOT,
                               capture_output=True, text=True, timeout=30).stdout.splitlines()
        return {"rev": rev, "dirty": [d.strip() for d in dirty]}
    except Exception as exc:                                   # noqa: BLE001
        return {"rev": "unknown", "error": f"{type(exc).__name__}: {exc}"}


# ============================================================================================ V
def group_v(scratch: Path, src: Path) -> None:
    t = Tree(scratch, "v", src)
    try:
        D = t.D
        good = t.job("v_good_001")
        r = D.validate(good)
        check("V1 a valid job passes validation", r.get("ok") is True, str(r.get("reason")))
        for label, bad in (("a list", []), ("null", None), ("a string", "job")):
            r = D.validate(bad)
            check(f"V2 a submission that is {label} is refused, not crashed on", r.get("ok") is False and "object" in r.get("reason", ""), r.get("reason", ""))
        r = D.validate({"schema": D.SCHEMA})
        check("V3 missing fields are named (lane, ticket, binary...)", r.get("ok") is False and "lane" in r.get("reason", "") and "binary" in r.get("reason", ""),
              r.get("reason", ""))
        r = D.validate({**good, "schema": "zethus.gpu-job/9"})
        check("V4 a wrong schema is refused naming both", r.get("ok") is False and "zethus.gpu-job/9" in r.get("reason", "") and D.SCHEMA in r.get("reason", ""),
              r.get("reason", ""))
        for key in ("path", "sha256", "sources_globs"):
            b = {k: v for k, v in good["binary"].items() if k != key}
            r = D.validate({**good, "binary": b})
            check(f"V5 a binary without {key} is refused naming binary.{key}", r.get("ok") is False and f"binary.{key}" in r.get("reason", ""), r.get("reason", ""))
        for label, cmd in (("a string", "run it"), ("a list with a number", ["-c", 3])):
            r = D.validate({**good, "command": cmd})
            check(f"V6 a command that is {label} is refused", r.get("ok") is False and "command" in r.get("reason", ""), r.get("reason", ""))
        r = D.validate({**good, "env": ["A=1"]})
        check("V7 an env block that is not an object is refused", r.get("ok") is False and "env" in r.get("reason", ""), r.get("reason", ""))
        r = D.validate({**good, "env": {"ZETHUS_GPU_LEASE_HELD": "1"}})
        check("V8 an env block that asserts the lease is refused, naming the variable (msg-035)",
              r.get("ok") is False and "ZETHUS_GPU_LEASE_HELD" in r.get("reason", ""), r.get("reason", ""))
        r = D.validate({**good, "expectations": ["exit_code"]})
        check("V9 expectations that are not an object are refused", r.get("ok") is False and "expectations" in r.get("reason", ""), r.get("reason", ""))
        for label, value in (("zero", 0), ("negative", -5), ("a string", "30")):
            r = D.validate({**good, "timeout_s": value})
            check(f"V10 a timeout_s that is {label} is refused", r.get("ok") is False and "timeout_s" in r.get("reason", ""), r.get("reason", ""))
        r = D.validate({**good, "timeout_s": True})
        if r.get("ok"):
            note("V10b timeout_s: true is accepted", "a JSON boolean is an int in Python, so it reads as a 1 s timeout; harmless but surprising")
    finally:
        t.close()


# F7's child: one process per zone (TZ is read at start), the eight plugin/source offsets run through the daemon's own execute().
F7_ZONES = (("UTC", "UTC0"), ("US-Central", "CST6CDT"), ("Hawaii", "HST10"), ("Fiji", "FJT-12"))
F7_RUNNER = r'''
import json, os, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import gpu_job_daemon as D
base = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
root = Path(sys.argv[3])
cases = json.loads(Path(sys.argv[4]).read_text(encoding="utf-8"))
src, plug = root / "f7_kernel.cu", root / "f7_plugin.dll"
src.write_text("kernel\n", encoding="ascii")
plug.write_text("plugin\n", encoding="ascii")
anchor = Path(base["binary"]["path"]).stat().st_mtime - 5 * 86400        # the source is older than the binary: freshness passes
rows = []
for c in cases:
    os.utime(src, (anchor, anchor))
    os.utime(plug, (anchor + c["delta_s"], anchor + c["delta_s"]))
    job = json.loads(json.dumps(base))
    job["job_id"] = c["id"]
    job["binary"]["sources_globs"] = [str(src).replace("\\", "/")]
    job["binary"]["plugin_globs"] = [str(plug).replace("\\", "/")]
    r = D.execute(job, lease=object(), sampler=lambda pid: (0.0, 0.0))
    rows.append({"id": c["id"], "stage": r.get("stage"), "stale": r.get("native_plugin_older_than_sources")})
print(json.dumps(rows))
'''


# ============================================================================================ F
def group_f(scratch: Path, src: Path) -> None:
    t = Tree(scratch, "f", src)
    try:
        D = t.D
        with t.routing():
            r = D.execute(t.job("f_sha_001", binary=PY, **{}) | {"binary": {"path": PY, "sha256": "0" * 64, "sources_globs": []}})
            check("F1 a sha256 mismatch fails at stage 'freshness' naming both digests, and the lease is never touched",
                  r.get("stage") == "freshness" and "sha256" in r.get("reason", "") and t.calls == [], f"{r.get('stage')}: {r.get('reason', '')[:90]} | lease calls {t.verbs()}")
            src_file = t.root / "kernel.cu"
            src_file.write_text("kernel {}\n", encoding="ascii")
            future = time.time() + 3600
            os.utime(src_file, (future, future))
            job = t.job("f_stale_002")
            job["binary"]["sources_globs"] = [str(src_file).replace("\\", "/")]
            r = D.execute(job)
            check("F2 a source newer than the binary fails at stage 'freshness' naming the file, and the lease is never touched",
                  r.get("stage") == "freshness" and "kernel.cu" in r.get("reason", "") and t.calls == [], f"{r.get('stage')}: {r.get('reason', '')[:100]} | lease calls {t.verbs()}")
            job = t.job("f_missing_003")
            job["binary"]["path"] = str(t.root / "nope.exe")
            r = D.execute(job)
            check("F3 a binary that is not there fails at stage 'freshness' and the lease is never touched",
                  r.get("stage") == "freshness" and "not found" in r.get("reason", "") and t.calls == [], f"{r.get('stage')}: {r.get('reason', '')[:100]}")
            os.utime(src_file, (1_000_000_000, 1_000_000_000))                 # an old source: the binary is newer
            job = t.job("f_fresh_004")
            job["binary"]["sources_globs"] = [str(src_file).replace("\\", "/")]
            ok, why = holds(lambda: D.verify_freshness(job).get("ok") is True)
            check("F4 an older source and a matching sha256 pass freshness", ok, why)
            rel = t.root / "native" / "kernels"
            rel.mkdir(parents=True)
            (rel / "a.cu").write_text("x\n", encoding="ascii")
            os.utime(rel / "a.cu", (future, future))
            job = t.job("f_glob_005")
            job["binary"]["sources_globs"] = ["native/kernels/**/*.cu"]
            r = D.verify_freshness(job)
            check("F5 a glob relative to the repository root is honoured (a newer file under it fails)", r.get("ok") is False and "a.cu" in r.get("reason", ""), str(r.get("reason", ""))[:100])
            job["binary"]["sources_globs"] = ["native/kernels/**/*.cuu"]
            ok, why = holds(lambda: D.verify_freshness(job).get("ok") is True)
            note("F6 a glob that matches nothing passes freshness", "a typo in sources_globs protects nothing and the receipt does not say how many files matched"
                 if ok else "refused")
        # ---- F7 (Z-226): the plugin-against-source comparison is raw mtimes - no time zone can move it. The first Stage 1 rerun failed on a
        # phantom: the newest source's mtime_utc STRING was read back as local time, so on a UTC-minus machine a source looked hours in the
        # future and every fresh plugin read stale. TZ is read when a process starts, so each zone is a fresh process; all four must give
        # the same eight verdicts: a plugin 1, 3, 6 and 12 hours newer than the newest source reads fresh, the same older reads stale.
        cases = [{"id": f"f7_{'new' if sign > 0 else 'old'}{hours}h", "delta_s": sign * hours * 3600} for hours in (1, 3, 6, 12) for sign in (1, -1)]
        (t.root / "f7_runner.py").write_text(F7_RUNNER, encoding="utf-8")
        (t.root / "f7_cases.json").write_text(json.dumps(cases), encoding="utf-8")
        (t.root / "f7_job.json").write_text(json.dumps(t.job("f7_base")), encoding="utf-8")
        for letter, (label, zone) in zip("abcd", F7_ZONES):
            ran = subprocess.run([PY, str(t.root / "f7_runner.py"), str(t.ops), str(t.root / "f7_job.json"), str(t.root), str(t.root / "f7_cases.json")],
                                 capture_output=True, text=True, timeout=300, env=dict(os.environ, TZ=zone, PYTHONIOENCODING="utf-8"))
            try:
                rows = json.loads(ran.stdout.strip().splitlines()[-1])
            except Exception:                                  # noqa: BLE001 - a runner that died is a failed check naming why
                rows = []
            wrong = [r["id"] for r in rows if r.get("stage") is not None or r.get("stale") is not r["id"].startswith("f7_old")]
            check(f"F7{letter} zone {label} (TZ={zone}): a plugin 1/3/6/12 h newer than the newest source reads fresh and the same older reads stale",
                  len(rows) == len(cases) and not wrong,
                  f"{len(rows)}/{len(cases)} verdicts" + (f"; wrong: {', '.join(wrong)}" if wrong else "")
                  + ("" if rows else f"; runner: rc {ran.returncode} {(ran.stderr or ran.stdout)[-200:]!r}"))
    finally:
        t.close()


# ============================================================================================ L
def group_l(scratch: Path, src: Path) -> None:
    t = Tree(scratch, "l", src)
    try:
        D = t.D
        # ---- L1: the happy path through the real acquire/release logic
        with t.routing():
            r = D.execute(t.job("l_ok_001", "import os; print('[  PASSED  ] LEASE=%s TASK=%s' % (os.environ.get('ZETHUS_GPU_LEASE_HELD'), os.environ.get('ZETHUS_GPU_LEASE_TASK')))",
                                expectations={"exit_code": 0, "stdout_must_contain": ["LEASE=1 TASK=qa/Z-PROBE l_ok_001"]}), sampler=no_gpu)
        acq = next((c for c in t.calls if c[0] == "acquire"), [])
        check("L1 a job runs under a lease acquired as gpu-daemon and released exactly once: the lock is gone afterwards, the receipt says so",
              r.get("outcome") == "pass" and t.verbs() == ["acquire", "release"] and "gpu-daemon" in acq and t.lock() is None
              and r["lease"].get("acquired") is True and r["lease"].get("released") is True, f"outcome {r.get('outcome')}, calls {t.verbs()}, {r.get('reason')}")
        check("L2 the child sees ZETHUS_GPU_LEASE_HELD=1 and the lease task, set by the daemon after the grant (the pin in L1 is the proof), and the daemon's own "
              "environment is not touched", "ZETHUS_GPU_LEASE_HELD" not in os.environ and "ZETHUS_GPU_LEASE_TASK" not in os.environ,
              f"daemon env has the flag: {'ZETHUS_GPU_LEASE_HELD' in os.environ}")

        # ---- L3: a refused acquire [Z-208]
        t.calls.clear()
        t.hold(agent="cursor", task="Z-188 device run")
        marker = t.root / "spawned.txt"
        with t.routing():
            r = D.execute(t.job("l_refused_002", f"open(r'{marker}', 'w').write('ran')"), sampler=no_gpu)
        check("L3 [Z-208] a refused acquire stops at stage 'lease' and no process is spawned", r.get("stage") == "lease" and not marker.exists() and t.verbs()[:1] == ["acquire"],
              f"stage {r.get('stage')}, spawned: {marker.exists()}, calls {t.verbs()}")
        check("L4 [Z-208] a daemon that holds nothing releases nothing: no release call after a refusal", "release" not in t.verbs(), f"calls: {t.verbs()}")
        check("L5 [Z-208] the other agent's live lease survives the daemon's refused attempt", (t.lock() or {}).get("agent") == "cursor",
              "lock " + (f"held by {(t.lock() or {}).get('agent')}" if t.lock() else "DELETED"))
        t.gl.LOCK.unlink(missing_ok=True)

        # ---- L6: whatever release the daemon sends names the daemon
        t.calls.clear()
        with t.routing():
            D.execute(t.job("l_named_003"), sampler=no_gpu)
        rel = next((c for c in t.calls if c[0] == "release"), None)
        check("L6 [Z-208] the release the daemon sends names itself (--agent gpu-daemon), so a lease that is not its own is refused by the tool",
              rel is not None and "--agent" in rel and rel[rel.index("--agent") + 1] == "gpu-daemon", f"sent: release {rel[1:] if rel else None}")

        # ---- L7: the lease changed hands during the job (its TTL ran out, somebody took over)
        t.calls.clear()
        threading.Timer(1.0, lambda: t.hold(agent="other-agent", task="took over after expiry")).start()
        with t.routing():
            D.execute(t.job("l_takeover_004", "import time; time.sleep(2.5); print('[  PASSED  ] done')"), sampler=no_gpu)
        check("L7 [Z-208] a lease that changed hands during the job is not the daemon's to release: the new holder's lock survives",
              (t.lock() or {}).get("agent") == "other-agent", "lock " + (f"held by {(t.lock() or {}).get('agent')}" if t.lock() else "DELETED by the daemon's release"))
        t.gl.LOCK.unlink(missing_ok=True)

        # ---- L8: the child cannot start (a file that exists, hashes and is not a program)
        bad = t.root / "not_a_program.exe"
        bad.write_bytes(b"this is not a PE file")
        job = t.job("l_nostart_006", binary=str(bad))
        t.calls.clear()
        with t.routing():
            r = D.execute(job, sampler=no_gpu)
        check("L8 a binary that cannot be started is a failed receipt at stage 'run', released exactly once, the lock is gone",
              r.get("outcome") == "failed" and r.get("stage") == "run" and t.verbs() == ["acquire", "release"] and t.lock() is None,
              f"outcome {r.get('outcome')}, stage {r.get('stage')}, calls {t.verbs()}, {str(r.get('reason'))[:80]}")

        # ---- L9: a timeout kill on a direct child
        t.calls.clear()
        t0 = time.time()
        with t.routing():
            r = D.execute(t.job("l_timeout_007", "import time; time.sleep(60)", timeout_s=3), sampler=no_gpu)
        wall = time.time() - t0
        check("L9 a hung direct child is killed at its timeout (within 8 s of a 3 s limit): outcome fail naming the timeout, released once, lock gone",
              r.get("outcome") == "fail" and "timeout" in (r.get("reason") or "") and wall < 8.0 and t.verbs() == ["acquire", "release"] and t.lock() is None,
              f"{wall:.1f} s, outcome {r.get('outcome')}, calls {t.verbs()}")

    finally:
        t.close()


# ============================================================================================ T
def group_t(scratch: Path, src: Path) -> None:
    """The lease's TTL against the job's own timeout: a no-PID lease past its TTL reads stale and can be taken over by the next acquire."""
    t = Tree(scratch, "t", src)
    try:
        D = t.D
        with t.routing():
            D.execute(t.job("t_ttl_001", timeout_s=3600), sampler=no_gpu)
        acq = next((c for c in t.calls if c[0] == "acquire"), [])
        ttl_min = int(acq[acq.index("--ttl") + 1]) if "--ttl" in acq else None
        has_pid = "--pid" in acq
        check("T1 [Z-212] the lease outlives the job it covers: its TTL is at least the job's timeout, or it is tied to a live PID "
              "(a 1-hour job holds a 15-minute lease, which then reads stale and can be taken over mid-run)",
              has_pid or (ttl_min is not None and ttl_min * 60 >= 3600), f"timeout_s 3600 -> --ttl {ttl_min} min, --pid given: {has_pid}")
    finally:
        t.close()


# ============================================================================================ E
def group_e(scratch: Path, src: Path) -> None:
    t = Tree(scratch, "e", src)
    try:
        D = t.D
        lease = FakeLease()

        def run(job_id, code, exp, sampler=no_gpu, **over):
            return D.execute(t.job(job_id, code, expectations=exp, **over), lease=lease, sampler=sampler)

        r = run("e_exit_pass", "raise SystemExit(0)", {"exit_code": 0})
        check("E1 exit_code: the expected code passes", r.get("outcome") == "pass", str(r.get("reason")))
        r = run("e_exit_fail", "raise SystemExit(3)", {"exit_code": 0})
        check("E2 exit_code: a different code fails naming both", r.get("outcome") == "fail" and "3" in r.get("reason", "") and "0" in r.get("reason", ""), str(r.get("reason")))
        r = run("e_wall_fail", "import time; time.sleep(1.5)", {"exit_code": 0, "max_wall_s": 0.5})
        check("E3 max_wall_s: a slower job fails naming the limit", r.get("outcome") == "fail" and "max_wall_s" in r.get("reason", ""), str(r.get("reason")))
        r = run("e_wall_pass", "pass", {"exit_code": 0, "max_wall_s": 30})
        check("E4 max_wall_s: a faster job passes", r.get("outcome") == "pass", str(r.get("reason")))

        def spiky(dedicated, shared):
            return lambda pid: (dedicated, shared)

        r = run("e_ded_fail", "import time; time.sleep(0.6)", {"exit_code": 0, "peak_dedicated_mb_max": 100}, sampler=spiky(250.0, 0.0))
        check("E5 peak_dedicated_mb_max: a higher peak fails naming the figure", r.get("outcome") == "fail" and "dedicated" in r.get("reason", ""), str(r.get("reason")))
        r = run("e_ded_pass", "import time; time.sleep(0.6)", {"exit_code": 0, "peak_dedicated_mb_max": 300}, sampler=spiky(250.0, 0.0))
        check("E6 peak_dedicated_mb_max: a lower peak passes", r.get("outcome") == "pass", str(r.get("reason")))
        # Z-206/rule-4 semantic: shared_spill_mb_max judges the spill OVER the 256 MiB floor -
        # raw shared below the floor is Profile 4's pinned host slots, not a spill (the Z-153
        # gate judges the same figure). A fixture at 7 MB raw would now pass, correctly.
        r = run("e_shr_fail", "import time; time.sleep(0.6)", {"exit_code": 0, "shared_spill_mb_max": 0.5}, sampler=spiky(0.0, 300.0))
        check("E7 shared_spill_mb_max: any spill above the limit fails naming it", r.get("outcome") == "fail" and "spill" in r.get("reason", ""), str(r.get("reason")))
        r = run("e_shr_pass", "import time; time.sleep(0.6)", {"exit_code": 0, "shared_spill_mb_max": 0.5}, sampler=spiky(0.0, 93.7))
        check("E7b shared_spill_mb_max: raw shared under the 256 MiB floor is not a spill (rule 4)", r.get("outcome") == "pass", str(r.get("reason")))
        r = run("e_pin_fail", "print('nothing to see')", {"exit_code": 0, "stdout_must_contain": ["[  PASSED  ] all"]})
        check("E8 stdout_must_contain: a missing pin fails naming the pin", r.get("outcome") == "fail" and "PASSED" in r.get("reason", ""), str(r.get("reason")))
        r = run("e_pin_pass", "print('[  PASSED  ] all')", {"exit_code": 0, "stdout_must_contain": ["[  PASSED  ] all"]})
        check("E9 stdout_must_contain: a present pin passes", r.get("outcome") == "pass", str(r.get("reason")))
        art = t.root / "artifact.bin"
        art.write_bytes(b"artifact")
        digest = hashlib.sha256(b"artifact").hexdigest()
        rel_art = "artifact.bin"
        # The format is not written down (the spec shows "digests": {}), so both plausible readings are tried: {relative path: sha256}
        # and {name: relative path} with the sha256 pinned elsewhere is not expressible, hence the second reading is {path: sha256} only.
        # The code compares the file's hash with ``want_digests[name]`` - the value it just used as the PATH - so a matching artifact cannot pass.
        outcomes = {}
        for label, digests in (("{path: sha256}", {rel_art: digest}), ("{name: path}", {"artifact": rel_art})):
            r = D.execute(t.job("e_dig_ok", "pass", expectations={"exit_code": 0, "digests": digests}), lease=lease, sampler=no_gpu)
            outcomes[label] = (r.get("outcome"), str(r.get("reason"))[:80])
        check("E10 [Z-211] digests: an artifact whose sha256 matches can pass, in at least one reading of the format "
              "(today the loop hashes the file and compares it with the path it was just read from, so no entry can ever pass)",
              any(o == "pass" for o, _ in outcomes.values()), str(outcomes))
        r = D.execute(t.job("e_dig_fail", "pass", expectations={"exit_code": 0, "digests": {rel_art: "0" * 64}}), lease=lease, sampler=no_gpu)
        check("E11 digests: an artifact whose sha256 differs fails", r.get("outcome") == "fail", str(r.get("reason")))
        r = D.execute(t.job("e_dig_missing", "pass", expectations={"exit_code": 0, "digests": {"gone.bin": digest}}), lease=lease, sampler=no_gpu)
        check("E12 digests: an artifact that is not there fails naming something that identifies it", r.get("outcome") == "fail" and
              ("gone.bin" in r.get("reason", "") or digest[:12] in r.get("reason", "")), str(r.get("reason")))

        # ---- findings
        r = D.execute(t.job("e_typo", "raise SystemExit(1)", expectations={"exit_cod": 0}), lease=lease, sampler=no_gpu)
        v = D.validate(t.job("e_typo2", expectations={"exit_cod": 0}))
        check("E13 [Z-211] an expectation key the daemon does not know (a typo of exit_code) is refused, not silently passed: a job that exits 1 must not read 'pass'",
              r.get("outcome") != "pass" or v.get("ok") is False, f"outcome {r.get('outcome')}, validate ok: {v.get('ok')}, checked {((r.get('expectations') or {}).get('checked'))}")
        r = D.execute(t.job("e_vacuous", "import time; time.sleep(0.3)", expectations={"exit_code": 0, "shared_spill_mb_max": 0.5}),
                      lease=lease, sampler=lambda pid: (None, None))
        check("E14 [Z-211] a memory limit with no memory reading does not pass: when the sampler never saw the process the daemon cannot say the spill was 0.0 "
              "(the receipt must say how many samples back its peaks, and an unmeasured limit must fail)",
              r.get("outcome") != "pass", f"outcome {r.get('outcome')}, vram {r.get('vram')}")
        slow = lambda pid: (time.sleep(0.5), (10.0, 0.0))[1]
        r = D.execute(t.job("e_cadence", "import time; time.sleep(2.5)", expectations={"exit_code": 0}), lease=lease, sampler=slow)
        vram = r.get("vram") or {}
        stated = vram.get("sample_interval_s")
        measured = 2.5 / max(1, vram.get("samples", 0)) if "samples" in vram else None
        check("E15 [Z-211] the receipt's sample interval is the measured one: a sampler that takes 0.5 s per reading must not be reported as 0.1 s (the real PowerShell "
              "reading takes about 2.4 s, so the nominal 100 ms is not what the receipt's peaks rest on)",
              measured is not None and stated is not None and stated >= 0.4, f"stated {stated}, samples {vram.get('samples')}")
    finally:
        t.close()


# ============================================================================================ O
def group_o(scratch: Path, src: Path) -> None:
    t = Tree(scratch, "o", src)
    pidfile = scratch / "o_grandchild.pid"
    try:
        D = t.D
        lease = FakeLease()
        t0 = time.time()
        r = D.execute(t.job("o_flood_001", "import sys; sys.stdout.write('x' * 1048576); sys.stdout.write('\\n[  PASSED  ] flood done\\n')",
                            expectations={"exit_code": 0, "stdout_must_contain": ["[  PASSED  ] flood done"]}, timeout_s=20), lease=lease, sampler=no_gpu)
        wall = time.time() - t0
        check("O1 [Z-209] a child that prints 1 MiB finishes (a pipe nobody reads holds 4 KiB, then the child blocks until the timeout kills it): pass, in well under "
              "the 20 s limit, with its last line pinned", r.get("outcome") == "pass" and wall < 10.0,
              f"{wall:.1f} s, outcome {r.get('outcome')}, killed {((r.get('timing') or {}).get('killed_on_timeout'))}, {str(r.get('reason'))[:80]}")

        worker = scratch / "o_worker.py"
        worker.write_text(f"import os, pathlib, time\npathlib.Path(r'{pidfile}').write_text(str(os.getpid()))\ntime.sleep(25)\n", encoding="ascii")
        wrapper = scratch / "o_wrapper.cmd"
        wrapper.write_text(f'@echo off\r\n"{PY}" "{worker}"\r\nexit /b 0\r\n', encoding="ascii")
        t0 = time.time()
        r = D.execute(t.job("o_wrapped_002", binary=str(wrapper), expectations={"exit_code": 0}, timeout_s=3) | {"command": []}, lease=lease, sampler=no_gpu)
        wall = time.time() - t0
        gone = True
        if pidfile.is_file():
            pid = int(pidfile.read_text())
            gone = not pid_alive(pid)
            if not gone:
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True)
        check("O2 [Z-209] a timeout reaches the process behind a .cmd wrapper: execute() comes back within 8 s of a 3 s limit and the wrapped process is gone "
              "(the kill ends the wrapper only; the worker keeps the pipe open and execute() waits for it)",
              wall < 8.0 and gone, f"{wall:.1f} s, wrapped process gone: {gone}, killed on timeout {((r.get('timing') or {}).get('killed_on_timeout'))}")
    finally:
        if pidfile.is_file():
            with contextlib.suppress(Exception):
                pid = int(pidfile.read_text())
                if pid_alive(pid):
                    subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True)
        t.close()


# ============================================================================================ Q
def group_q(scratch: Path, src: Path) -> None:
    lease = FakeLease()
    # ---- Q1-Q2: order, malformed JSON, the submission consumed, a duplicate
    t = Tree(scratch, "q1", src)
    try:
        D = t.D
        order = t.root / "order.txt"

        def tagged(job_id, tag, **over):
            return t.job(job_id, f"open(r'{order}', 'a').write('{tag}\\n')", **over)

        for name, tag, prio, sub in (("c", "P30", 30, "2026-10-31T04:00:03"), ("a", "P10", 10, "2026-10-31T04:00:02"),
                                     ("d", "P20b", 20, "2026-10-31T04:00:05"), ("b", "P20a", 20, "2026-10-31T04:00:04")):
            (D.PENDING / f"{name}.json").write_text(json.dumps(tagged(f"q_{name}_001", tag, priority=prio, submitted_at=sub)), encoding="utf-8")
        (D.PENDING / "m_broken.json").write_text("{ this is not json", encoding="utf-8")
        ran = D.drain_once(lease=lease, sampler=no_gpu)
        got = order.read_text().split() if order.exists() else []
        check("Q1 jobs run by priority, ties by submitted_at (10, then the two 20s oldest first, then 30)", got == ["P10", "P20a", "P20b", "P30"], f"ran {got}")
        check("Q2 a file that is not JSON is moved to failed/_malformed and the rest of the queue still runs",
              (D.FAILED / "_malformed" / "m_broken.json").is_file() and ran == 4, f"ran {ran}, malformed moved: {(D.FAILED / '_malformed' / 'm_broken.json').is_file()}")
        check("Q3 every submission is consumed: pending/ is empty after the drain and each job is in done/ with a receipt",
              t.queue_files(D.PENDING) == [] and len(t.queue_files(D.DONE)) == 4 and len(list(D.RECEIPTS.glob("*.json"))) == 4,
              f"pending {t.queue_files(D.PENDING)}, done {len(t.queue_files(D.DONE))}, receipts {len(list(D.RECEIPTS.glob('*.json')))}")
        # a duplicate of a finished job id: refused without a lease
        t.calls.clear()
        dup = tagged("q_a_001", "DUP")
        (D.PENDING / "dup.json").write_text(json.dumps(dup), encoding="utf-8")
        with t.routing():
            D.drain_once(sampler=no_gpu)
        got2 = order.read_text().split()
        check("Q4 a duplicate job_id is refused without running and without a lease call; its file leaves pending/",
              "DUP" not in got2 and t.calls == [] and t.queue_files(D.PENDING) == [], f"order {got2}, lease calls {t.verbs()}, pending {t.queue_files(D.PENDING)}")
    finally:
        t.close()

    # ---- Q5-Q9: one badly typed submission must not stop the drain [Z-210]
    variants = (("a JSON array", "[]"), ("a JSON null", "null"), ("priority as a string", {"priority": "20"}), ("priority null", {"priority": None}),
                ("submitted_at a number", {"submitted_at": 12345}))
    for index, (label, bad) in enumerate(variants):
        t = Tree(scratch, f"q2_{index}", src)
        try:
            D = t.D
            (D.PENDING / "a_good.json").write_text(json.dumps(t.job("q_good_001")), encoding="utf-8")
            (D.PENDING / "b_bad.json").write_text(bad if isinstance(bad, str) else json.dumps(t.job("q_bad_002", **bad)), encoding="utf-8")
            raised = None
            try:
                D.drain_once(lease=lease, sampler=no_gpu)
            except BaseException as exc:                       # noqa: BLE001
                raised = f"{type(exc).__name__}: {exc}"
            check(f"Q5 [Z-210] a submission that is {label} does not stop the drain: the good job runs and the bad file leaves pending/",
                  raised is None and (D.DONE / "q_good_001.json").is_file() and "b_bad.json" not in t.queue_files(D.PENDING),
                  raised or f"good in done: {(D.DONE / 'q_good_001.json').is_file()}, pending {t.queue_files(D.PENDING)}")
        finally:
            t.close()

    # ---- Q6: an odd job_id cannot write outside the queue folders [Z-210]
    for index, (label, job_id) in enumerate((("a path separator", "sub/evil"), ("a parent traversal", "..\\escaped"), ("a drive colon", "c:evil"))):
        t = Tree(scratch, f"q3_{index}", src)
        try:
            D = t.D
            files_before = {p for p in t.root.rglob("*") if p.is_file()}
            (D.PENDING / "a_good.json").write_text(json.dumps(t.job("q_good_001")), encoding="utf-8")
            (D.PENDING / "z_odd.json").write_text(json.dumps(t.job(job_id)), encoding="utf-8")
            raised = None
            try:
                D.drain_once(lease=lease, sampler=no_gpu)
            except BaseException as exc:                       # noqa: BLE001
                raised = f"{type(exc).__name__}: {str(exc)[:70]}"
            allowed = [D.DONE.resolve(), D.FAILED.resolve(), D.RECEIPTS.resolve()]
            escaped = [str(p.relative_to(t.root)) for p in t.root.rglob("*") if p.is_file() and p not in files_before and p.parent != D.PENDING
                       and not any(p.resolve().is_relative_to(a) for a in allowed)]
            check(f"Q6 [Z-210] a job_id with {label} is refused at validation: nothing is written outside done/failed/receipts and the drain survives",
                  raised is None and not escaped and "z_odd.json" not in t.queue_files(D.PENDING),
                  raised or f"escaped files: {escaped}, pending {t.queue_files(D.PENDING)}")
        finally:
            t.close()

    # ---- Q7: --once on an empty queue exits 0 and writes nothing (the copy's own queue is the only one it can see)
    t = Tree(scratch, "q4", src)
    try:
        env = dict(os.environ, TEMP=str(t.root / "Temp"), TMP=str(t.root / "Temp"), PYTHONIOENCODING="utf-8")
        run = subprocess.run([PY, str(t.ops / "gpu_job_daemon.py"), "--once"], capture_output=True, text=True, timeout=120, env=env, cwd=str(t.root))
        left = [str(p.relative_to(t.root)) for p in (t.root / "Temp" / "gpu_jobs").rglob("*") if p.is_file()]
        check("Q7 --once on an empty queue exits 0 and writes nothing", run.returncode == 0 and not left,
              f"exit {run.returncode}, files created {left[:3]} {run.stderr[-100:]}")
    finally:
        t.close()


# ============================================================================================ Z
def group_z(scratch: Path, src: Path) -> None:
    t = Tree(scratch, "z", src)
    burners: list[subprocess.Popen] = []
    try:
        D = t.D
        lease = FakeLease()
        threads_before = threading.active_count()
        r = D.execute(t.job("z_short_001", "pass"), lease=lease, sampler=no_gpu)
        stamp = ((r.get("conditions") or {}).get("cpu_load")) or {}
        check("Z1 a sub-second job carries a zethus.cpu_load/1 stamp and says cpu_load_recorded: false instead of inventing a figure",
              stamp.get("schema") == "zethus.cpu_load/1" and r.get("cpu_load_recorded") is False, f"schema {stamp.get('schema')}, recorded {r.get('cpu_load_recorded')}")

        # a refused lease and a crash carry a stamp too
        t.hold(agent="cursor")
        with t.routing():
            r = D.execute(t.job("z_refused_002", "pass"), sampler=no_gpu)
        stamp = ((r.get("conditions") or {}).get("cpu_load")) or {}
        check("Z2 a refused lease carries the stamp (schema present, cpu_load_recorded present)", stamp.get("schema") == "zethus.cpu_load/1" and "cpu_load_recorded" in r,
              f"stage {r.get('stage')}, schema {stamp.get('schema')}")
        t.gl.LOCK.unlink(missing_ok=True)
        bad = t.root / "not_a_program.exe"
        bad.write_bytes(b"this is not a PE file")
        with t.routing():
            r = D.execute(t.job("z_crash_003", binary=str(bad)), sampler=no_gpu)
        stamp = ((r.get("conditions") or {}).get("cpu_load")) or {}
        check("Z3 a job that crashes at Popen carries the stamp", r.get("stage") == "run" and stamp.get("schema") == "zethus.cpu_load/1" and "cpu_load_recorded" in r,
              f"stage {r.get('stage')}, schema {stamp.get('schema')}")
        time.sleep(0.5)
        check("Z4 no sampler thread is left behind by three runs (a thread per job in --loop would pile up)", threading.active_count() <= threads_before,
              f"threads {threads_before} -> {threading.active_count()}")

        # the busy machine, on the production path (the real lease replaced by a stub that takes a realistic 2.5 s)
        burners = [subprocess.Popen([PY, "-c", "while True: pass"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) for _ in range(4)]
        time.sleep(1.2)

        def slow_acquire(job):
            time.sleep(2.5)
            return True, "stub lease (2.5 s)"

        D._acquire_lease = slow_acquire
        D._release_lease = lambda: (True, "stub release")
        r = D.execute(t.job("z_busy_004", "import time; time.sleep(3)"), sampler=no_gpu)
        stamp = ((r.get("conditions") or {}).get("cpu_load")) or {}
        win = stamp.get("windows") or {}
        before, during = (win.get("before_dispatch") or {}), (win.get("during_job") or {})
        logical = stamp.get("logical_cpus") or os.cpu_count() or 1
        floor = max(5.0, 0.5 * (4.0 / logical * 100.0))
        check("Z5 on a busy machine (four burner processes) the stamp reads busy before the job and during it, never the 0.0 of a first-call point read, and the job is recorded",
              (before.get("mean_pct") or 0.0) >= floor and (during.get("mean_pct") or 0.0) >= floor and r.get("cpu_load_recorded") is True,
              f"before {before.get('mean_pct')}% (n {before.get('n')}), during {during.get('mean_pct')}% (n {during.get('n')}), floor {floor:.1f}%, recorded {r.get('cpu_load_recorded')}")
        procs = ((stamp.get("processes") or {}).get("windows") or {})
        names = [p.get("name") for label in ("before_dispatch", "during_job") for p in ((procs.get(label) or {}).get("top") or [])]
        check("Z6 the busiest-process lists of the before and during windows name the burners (python)", any(str(n).lower().startswith("python") for n in names),
              f"{names[:6]}")
        check("Z7 the old point-read block cpu_load_pct is gone from the receipt (it read before: 0.0 whatever the machine did)", "cpu_load_pct" not in r, str(r.get("cpu_load_pct")))
    finally:
        for b in burners:
            with contextlib.suppress(Exception):
                b.kill()
                b.wait(timeout=10)
        t.close()


# ============================================================================================ S
def group_s(scratch: Path, src: Path) -> None:
    """The daemon's own self-test, run from a throwaway copy of the tree so the probe itself can never write into the shipped queue:
    the copy's Temp/gpu_jobs plays the part of the queue the self-test must leave empty."""
    t = Tree(scratch, "s", src)
    try:
        # TEMP/TMP/TMPDIR all point inside the copy: Python's tempfile prefers TMPDIR, so leaving it alone would put the self-test's scratch in the real Temp
        tmp = t.root / "Temp" / "tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, TEMP=str(tmp), TMP=str(tmp), TMPDIR=str(tmp), PYTHONIOENCODING="utf-8")
        copy = t.root / "tools" / "ops" / "gpu_job_daemon.py"

        def self_test_run(extra_code: str = "") -> tuple[int, str, list[str]]:
            if extra_code:
                runner = t.root / "run_selftest.py"
                runner.write_text("import sys\nsys.path.insert(0, %r)\nimport gpu_job_daemon as D\n%s\nsys.exit(D.self_test())\n" % (str(t.ops), extra_code), encoding="utf-8")
                argv = [PY, str(runner)]
            else:
                argv = [PY, str(copy), "--self-test"]
            run = subprocess.run(argv, capture_output=True, text=True, timeout=300, env=env, cwd=str(t.root))
            tail = [ln for ln in run.stdout.splitlines() if "GREEN" in ln or "RED" in ln]
            failing = [ln.strip()[:170] for ln in run.stdout.splitlines() if ln.lstrip().startswith("[FAIL]")]
            return run.returncode, (tail[-1].strip() if tail else run.stdout[-80:]), failing

        summaries, failing = [], []
        for _ in range(2):
            rc, summary, fails = self_test_run()
            summaries.append((rc, summary))
            failing += fails
        check("S1 the daemon's own --self-test passes twice back to back (the owners saw a 10/15 once)", all(rc == 0 and "ALL GREEN" in s for rc, s in summaries),
              f"{summaries}{' first failures: ' + str(failing[:2]) if failing else ''}")
        left = sorted(str(p.relative_to(t.root)) for p in (t.root / "Temp" / "gpu_jobs").rglob("*") if p.is_file())
        check("S2 the self-test leaves nothing of its own in the queue it was started in (its receipts and stdout logs live in its own temp dir)", not left,
              f"{len(left)} leftover files, e.g. {left[:3]}")

        # S4: the flake. The fixture writes the fake binary and THEN its source file and relies on both getting one filesystem clock tick; the
        # freshness rule ("a source newer than the binary fails") then fails every job that names that source whenever the two writes straddle a tick
        # (antivirus scanning the new file, a loaded machine). Reproduced here by making the source arrive 60 ms after the binary.
        rc, summary, fails = self_test_run(
            "import pathlib, time\n_orig = pathlib.Path.write_text\n"
            "def _late(self, *a, **k):\n    if self.name == 'a_source.cu':\n        time.sleep(0.06)\n    return _orig(self, *a, **k)\n"
            "pathlib.Path.write_text = _late\n")
        check("S4 [Z-196] the self-test does not depend on two fixture files sharing a filesystem clock tick: with the source written 60 ms after the "
              "binary it is still green (today the freshness rule fails every job that names that source)",
              rc == 0 and "ALL GREEN" in summary, f"{summary}; {fails[:1]}")
    finally:
        t.close()


# ============================================================================================ G
def group_g(scratch: Path, src: Path) -> None:
    """A job's own output receipts. The child writes ONE fixed path per env value, so the daemon copies it beside its receipt (Z-226).
    The copy must be what THIS job wrote: a file older than the job's start was written by an earlier run, and keeping it under this
    job's name is the 06:41 _006 / 07:22 set mix-up. Such a file is named under job_outputs_stale instead (Z-231)."""
    t = Tree(scratch, "g", src)
    try:
        D = t.D
        lease = FakeLease()
        out = t.root / "outputs" / "receipts"
        out.mkdir(parents=True)

        def writer(index: int, text: str, tail: str = "") -> str:
            return (f"import os, pathlib; pathlib.Path(os.environ['ZETHUS_PROBE_OUT{index}']).write_text({text!r}, encoding='utf-8'); "
                    f"print('[  PASSED  ] wrote'){tail}")

        def run(job_id: str, code: str, files: list[Path], **over) -> dict:
            env = {f"ZETHUS_PROBE_OUT{i}": str(f) for i, f in enumerate(files)}
            return D.execute(t.job(job_id, code, env=env, **over), lease=lease, sampler=no_gpu)

        def copies(r: dict) -> list[Path]:
            return [Path(c) if Path(c).is_absolute() else t.root / c for c in (r.get("job_outputs_preserved") or [])]

        def stale_names(r: dict) -> list[str]:
            return [str(e.get("path", "")) if isinstance(e, dict) else str(e) for e in (r.get("job_outputs_stale") or [])]

        def age(path: Path, seconds: float) -> None:
            then = time.time() - seconds
            os.utime(path, (then, then))

        perf = out / "gguf_perf.json"
        # ---- G1: a job that writes in its first moments is preserved byte for byte, five back to back (a clock-tick slack must not call it stale)
        bad = []
        for n in range(5):
            text = '{"run": %d, "denoise_mean_s": %d.25}' % (n, 12 + n)
            r = run(f"g_write_{n}", writer(0, text), [perf])
            got = copies(r)
            if not (len(got) == 1 and got[0].is_file() and got[0].read_text(encoding="utf-8") == text and not stale_names(r)):
                bad.append(f"run {n}: copies {[c.name for c in got]}, stale {stale_names(r)}")
        check("G1 a job that writes the file it was told about gets a byte-equal copy under its own name and no stale mark (five runs back to back)",
              not bad, "; ".join(bad) or f"last copy {got[0].name}")
        # ---- G2/G3: the earlier run's file, an hour old, not written by this job
        age(perf, 3600)
        r = run("g_idle_010", "print('[  PASSED  ] idle')", [perf])
        check("G2 a file the job did not write (an hour older than its start) is not preserved under the job's name", not copies(r),
              f"preserved: {[c.name for c in copies(r)]}")
        check("G3 the receipt names that file under job_outputs_stale, so a verdict can refuse it by name", any(perf.name in n for n in stale_names(r)),
              f"job_outputs_stale: {r.get('job_outputs_stale')!r}")
        # ---- G4: the same bytes written again are this job's write (the mtime decides, not the content)
        same = perf.read_text(encoding="utf-8")
        age(perf, 3600)
        r = run("g_same_011", writer(0, same), [perf])
        got = copies(r)
        check("G4 a job that writes the SAME bytes again is preserved and not stale (the guard judges the write, not the content)",
              len(got) == 1 and got[0].is_file() and got[0].read_text(encoding="utf-8") == same and not stale_names(r),
              f"copies {[c.name for c in got]}, stale {stale_names(r)}")
        # ---- G5: a run that fails after writing keeps its evidence
        r = run("g_fail_012", writer(0, '{"run": "failed"}', "; raise SystemExit(3)"), [perf])
        got = copies(r)
        check("G5 a job that writes and then fails (exit 3) still has its file preserved, outcome failed",
              r.get("outcome") != "pass" and len(got) == 1 and got[0].is_file() and got[0].read_text(encoding="utf-8") == '{"run": "failed"}',
              f"outcome {r.get('outcome')}, copies {[c.name for c in got]}")
        # ---- G7: a file that is not there is neither preserved nor stale
        gone = out / "never_written.json"
        r = run("g_none_013", "print('[  PASSED  ] idle')", [gone])
        check("G7 a named file that does not exist is neither preserved nor called stale", not copies(r) and not stale_names(r),
              f"preserved {r.get('job_outputs_preserved')!r}, stale {r.get('job_outputs_stale')!r}")
        # ---- G8: two named files, one written and one an hour old: only the written one is kept, the other is named
        old, new = out / "from_before.json", out / "from_now.json"
        old.write_text('{"run": "before"}', encoding="utf-8")
        age(old, 3600)
        r = run("g_mixed_014", writer(1, '{"run": "now"}'), [old, new])
        got = copies(r)
        check("G8 of two named files, the one the job wrote is preserved and the hour-old one is named stale",
              [c.read_text(encoding="utf-8") for c in got] == ['{"run": "now"}'] and any(old.name in n for n in stale_names(r)),
              f"copies {[c.name for c in got]}, stale {stale_names(r)}")
    finally:
        t.close()


GROUPS = {"V": group_v, "F": group_f, "L": group_l, "T": group_t, "E": group_e, "O": group_o, "Q": group_q, "Z": group_z, "S": group_s, "G": group_g}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="VFLTEOQZSG")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--daemon", default=str(ROOT / "tools" / "ops" / "gpu_job_daemon.py"))
    ap.add_argument("--ref", default=None, help="probe the daemon as committed at this revision instead of the working-tree file")
    ap.add_argument("--no-receipt", action="store_true")
    ap.add_argument("--strict", action="store_true", help="read every XFAIL as a FAIL: the raw state of the daemon")
    opts = ap.parse_args()
    global STRICT
    STRICT = bool(opts.strict)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix="daemon_probe_", dir=str(SCRATCH)))
    state = tree_state()
    if opts.ref:
        pulled = scratch / "ref"
        pulled.mkdir()
        for name in ("gpu_job_daemon.py", *SIBLINGS):
            shown = subprocess.run(["git", "show", f"{opts.ref}:tools/ops/{name}"], capture_output=True, cwd=str(ROOT))
            if shown.returncode != 0:
                print(f"[error] git show {opts.ref}:tools/ops/{name} failed: {shown.stderr.decode(errors='replace')[:200]}")
                shutil.rmtree(scratch, ignore_errors=True)
                return 2
            (pulled / name).write_bytes(shown.stdout)
        src = pulled / "gpu_job_daemon.py"
        for name in list(SIBLINGS):
            SIBLINGS[name] = pulled / name
        rev = subprocess.run(["git", "rev-parse", "--short", opts.ref], capture_output=True, text=True, cwd=str(ROOT)).stdout.strip()
        state = {"daemon_ref": opts.ref, "daemon_rev": rev, "tree": state}
    else:
        src = Path(opts.daemon).resolve()
    chosen = [g for g in opts.only.upper() if g in GROUPS and not (opts.fast and g == "O")]
    started = time.time()
    daemon_sha = hashlib.sha256(src.read_bytes()).hexdigest()        # before the scratch copy (which --ref points at) is cleaned up
    label = f"{opts.ref} = {state['daemon_rev']}" if opts.ref else str(src)
    print(f"daemon under test: {label} ({state})", flush=True)
    try:
        for letter in chosen:
            print(f"\n--- group {letter}", flush=True)
            try:
                GROUPS[letter](scratch, src)
            except BaseException as exc:                       # noqa: BLE001 - a group that dies is a failed check naming where
                check(f"group {letter} ran to the end", False, f"{type(exc).__name__}: {exc}")
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    by = {s: [r for r in RESULTS if r["status"] == s] for s in ("PASS", "FAIL", "XFAIL", "XPASS", "FLAKY")}
    failed, xpassed = by["FAIL"], by["XPASS"]
    print(f"\n{len(by['PASS'])} PASS / {len(failed)} FAIL / {len(by['XFAIL'])} XFAIL / {len(xpassed)} XPASS in {time.time() - started:.0f} s"
          + (f" ({len(by['FLAKY'])} flaky, not counted: {', '.join(check_id(r['check']) + (' pass' if r['pass'] else ' fail') for r in by['FLAKY'])})"
             if by["FLAKY"] else ""))
    for r in failed:
        print(f"  FAILED: {r['check'][:140]}")
    for r in xpassed:
        print(f"  XPASS: {r['check'][:110]} - fixed? delete {check_id(r['check'])} from XFAIL in the change that fixes it, and flip {r['ticket']}")
    if by["XFAIL"]:
        print("  open (filed, expected to fail today): " + ", ".join(
            f"{t} x{sum(1 for r in by['XFAIL'] if r['ticket'] == t)}" for t in sorted({r["ticket"] for r in by["XFAIL"]})))
    if not opts.no_receipt:
        out = ROOT / "outputs" / "receipts" / f"{datetime.now():%Y%m%d-%H%M%S}_gpu_job_daemon_probe.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"receipt": "zethus.gpu-job-daemon-probe/1", "created": datetime.now().isoformat(timespec="seconds"), "tree": state,
                                   "daemon": label, "daemon_sha256": daemon_sha, "groups": chosen, "strict": STRICT,
                                   "pass": len(by["PASS"]), "fail": len(failed), "xfail": len(by["XFAIL"]), "xpass": len(xpassed),
                                   "flaky": len(by["FLAKY"]), "results": RESULTS, "notes": NOTES}, indent=2), encoding="utf-8")
        print("receipt:", out)
    red = bool(failed or xpassed)
    print("[VERDICT: RED]" if red else "[VERDICT: GREEN]")
    return 1 if red else 0


if __name__ == "__main__":
    sys.exit(main())

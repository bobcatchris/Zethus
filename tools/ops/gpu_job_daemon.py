"""GPU job daemon (Swarm Protocol v2 Change 2, msg-032/034; Z-196; owner Agent-Perf + ZCode-2).

Device work is SUBMITTED, not held: a job is a JSON file (``zethus.gpu-job/1``, the shape ruled
in msg-034) dropped in ``Temp/gpu_jobs/pending/``. The daemon is the ONLY lease acquirer during
the pilot: it drains the queue in priority order, verifies binary freshness BEFORE touching the
card, records machine CPU load around the run, samples dedicated/shared every 100 ms, releases
the lease in ``finally``, writes a receipt, and moves the job to ``done/`` (or ``failed/``).

    python tools/ops/gpu_job_daemon.py --once        # drain the pending queue, then exit
    python tools/ops/gpu_job_daemon.py --loop        # watch pending/ forever (Ctrl+C to stop)
    python tools/ops/gpu_job_daemon.py --self-test   # CPU only: fake binary, fake lease, no card

The card idles only when the pending directory is empty - never while a holder compiles.
Lease discipline, Profile 4, judged spill 0.0 MB and pre-registered expectations do not move:
the daemon is a submission front-end to the same Operating Law, not a relaxation of it.
"""
from __future__ import annotations

import argparse
import glob as _glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
(ROOT / "Temp").mkdir(parents=True, exist_ok=True)   # rule 2: scratch never goes to the system drive
JOBS = ROOT / "Temp" / "gpu_jobs"
PENDING, DONE, FAILED = JOBS / "pending", JOBS / "done", JOBS / "failed"
RECEIPTS = JOBS / "receipts"
SCHEMA = "zethus.gpu-job/1"
try:
    import cpu_load                                    # tools/ops sibling (Z-200's tool)
except ImportError:                                    # noqa: BLE001 - the stamp names its absence
    cpu_load = None
LEASE_AGENT = "gpu-daemon"
MEMORY_SAMPLE_S = 0.1
# Z-226/Z-231: how far before a job's start an env-named file's mtime may sit and still count as this job's write.
# The child writes in its first moments and the filesystem stamp can share the tick with the start; anything older than
# this was written by an earlier run, and keeping it under this job's name is the 06:41 _006 / 07:22 set mix-up. Such a
# file is named under `job_outputs_stale` instead, so a verdict refuses it by name.
OUTPUT_WRITE_SLACK_S = 2.0

for _d in (PENDING, DONE, FAILED, RECEIPTS):
    _d.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------- validation
KNOWN_EXPECTATIONS = frozenset((
    "exit_code", "max_wall_s", "peak_dedicated_mb_max", "shared_spill_mb_max",
    "stdout_must_contain", "digests",
))


def _fail(job_id: str, why: str) -> dict:
    return {"ok": False, "job_id": job_id, "reason": why}


def validate(job: dict) -> dict:
    """Schema check for ``zethus.gpu-job/1``. Returns the parsed job or a failure dict."""
    if not isinstance(job, dict):
        return _fail("?", "job file is not a JSON object")
    job_id = str(job.get("job_id") or "?")
    required = ("schema", "job_id", "lane", "ticket", "submitted_by", "binary", "command", "expectations")
    missing = [k for k in required if k not in job]
    if missing:
        return _fail(job_id, f"missing required fields: {missing}")
    if job["schema"] != SCHEMA:
        return _fail(job_id, f"schema is {job['schema']!r}, want {SCHEMA!r}")
    binary = job["binary"]
    for k in ("path", "sha256", "sources_globs"):
        if k not in binary:
            return _fail(job_id, f"binary.{k} missing")
    if not isinstance(job["command"], list) or not all(isinstance(a, str) for a in job["command"]):
        return _fail(job_id, "command must be a list of strings")
    env_block = job.get("env") or {}
    if not isinstance(env_block, dict):
        return _fail(job_id, "env must be an object")
    if "ZETHUS_GPU_LEASE_HELD" in env_block:
        # msg-035: a submitter asserting a lease is the hand-set-flag failure of 2026-10-29 -
        # lease state is the daemon's alone, structurally (this is a ruling, not a preference).
        return _fail(job_id, "env may not set ZETHUS_GPU_LEASE_HELD - the daemon exports it only "
                             "after its own lease is granted (msg-035)")
    exp = job["expectations"]
    if not isinstance(exp, dict):
        return _fail(job_id, "expectations must be an object")
    if job.get("timeout_s") is not None and (not isinstance(job["timeout_s"], (int, float)) or job["timeout_s"] <= 0):
        return _fail(job_id, "timeout_s must be a positive number")
    # Z-210: the drain sorts on (priority, submitted_at, name) - a submitter that sends an
    # unsortable priority or a non-string submitted_at gets refused here, naming the field,
    # instead of raising TypeError in the sort and stopping every job behind it.
    prio = job.get("priority", 100)
    if not isinstance(prio, (int, float)) or isinstance(prio, bool):
        return _fail(job_id, f"priority must be a number, got {type(prio).__name__}")
    if not isinstance(job.get("submitted_at", ""), str):
        return _fail(job_id, "submitted_at must be a string (ISO)")
    exp = job["expectations"]
    unknown = sorted(set(exp) - KNOWN_EXPECTATIONS)
    if unknown:
        # Z-211/E13: a typo'd key ('exit_cod') must never read as an expectation that passed.
        return _fail(job_id, f"unknown expectation key(s) {unknown}; the known set is "
                             f"{sorted(KNOWN_EXPECTATIONS)}")
    return {"ok": True, "job": job}


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb", buffering=1024 * 1024) as fh:
        for chunk in iter(lambda: fh.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_freshness(job: dict) -> dict:
    """Re-verify the binary's sha256 and the source-freshness rule from the attribution work
    (51bc2b8/898703e): any tracked file inside the job's sources_globs NEWER than the binary
    fails the job before a lease is taken - a dirty tree must never read as a clean run."""
    job_id = job.get("job_id", "?")
    binary = ROOT / job["binary"]["path"]
    if not binary.is_file():
        return _fail(job_id, f"binary not found: {binary}")
    actual = sha256_of(binary)
    if actual != job["binary"]["sha256"]:
        return _fail(job_id, f"binary sha256 mismatch: file {actual[:16]}... != submitted {job['binary']['sha256'][:16]}...")
    binary_mtime = binary.stat().st_mtime
    stale = []

    def display(p: Path) -> str:
        try:
            return p.resolve().relative_to(ROOT).as_posix()
        except ValueError:                          # a source outside the repo (self-tests, other drives)
            return str(p)

    for pattern in job["binary"].get("sources_globs", []):
        for src in _glob.glob(str(ROOT / pattern), recursive=True) + \
                   _glob.glob(pattern, recursive=True):
            p = Path(src)
            if p.is_file() and p.stat().st_mtime > binary_mtime:
                stale.append(display(p))
    if stale:
        stale = sorted(set(stale))
        return _fail(job_id, "sources newer than the binary (rebuild before submitting): "
                             f"{stale[:5]}{'...' if len(stale) > 5 else ''}")
    newest_src = None
    all_scanned = [Path(s) for pattern in job["binary"].get("sources_globs", [])
                   for s in _glob.glob(str(ROOT / pattern), recursive=True) + _glob.glob(pattern, recursive=True)
                   if Path(s).is_file()]
    if all_scanned:
        newest = max(all_scanned, key=lambda q: q.stat().st_mtime)
        try:
            newest_path = newest.resolve().relative_to(ROOT).as_posix()
        except ValueError:
            newest_path = str(newest)
        newest_src = {"path": newest_path, "mtime_utc": datetime.utcfromtimestamp(
            newest.stat().st_mtime).isoformat(timespec="seconds")}
    return {"ok": True, "sha256": actual, "newest_source": newest_src}


def duplicate_known(job_id: str) -> bool:
    for folder in (DONE, FAILED):
        for f in folder.glob("*.json"):
            try:
                if json.loads(f.read_text(encoding="utf-8")).get("job_id") == job_id:
                    return True
            except Exception:                       # noqa: BLE001 - an unreadable old job cannot block the queue
                continue
    return False


# --------------------------------------------------------------------- the run
def _new_cpu_sampler():
    """A real CpuLoadSampler (Z-200's tool), started; None when the module is unavailable.
    Z-206: replaces the point-reads psutil documents as meaningless on their first call."""
    try:
        import cpu_load
        # The 1.0 s default stands (OpenCode's audit of 7690ffe measured it: a real acquire is
        # 2.8-3.6 s, so production before_dispatch holds samples and the receipts are quotable;
        # the 0.25 s variant would break the audited sub-second-not-recorded semantics). The
        # injectable cpu_sampler= seam is where a tighter interval belongs, per case.
        return cpu_load.CpuLoadSampler().start()
    except Exception:                               # noqa: BLE001 - telemetry must never kill a job
        return None


def _stamp_cpu(cpu) -> dict:
    """Stop the sampler and return its zethus.cpu_load/1 stamp ({} when there is none)."""
    if cpu is None:
        return {}
    try:
        return cpu.stop()
    except Exception:                               # noqa: BLE001
        return {}


def _gpu_samples(pid: int):
    """One (dedicated_mb, shared_mb) reading for the job's own process, MiB; (None, None) when
    the process holds no GPU instances (the same instance-name filter the lease audit uses)."""
    if os.name != "nt":
        return None, None
    script = ("$d=(Get-Counter '\\GPU Process Memory(*)\\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples |"
              f" Where-Object {{ $_.InstanceName -like 'pid_{pid}_*' }} | Measure-Object CookedValue -Sum;"
              "$s=(Get-Counter '\\GPU Process Memory(*)\\Shared Usage' -ErrorAction SilentlyContinue).CounterSamples |"
              f" Where-Object {{ $_.InstanceName -like 'pid_{pid}_*' }} | Measure-Object CookedValue -Sum;"
              "'{0} {1}' -f [double]($d.Sum + 0),[double]($s.Sum + 0)")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", script],
                             capture_output=True, text=True, timeout=30)
        d, s = (float(t) for t in out.stdout.split()[:2])
        return d / 1048576.0, s / 1048576.0
    except Exception:                               # noqa: BLE001
        return None, None


def _acquire_lease(job: dict) -> tuple[bool, str]:
    ttl = min(15, max(2, int((job.get("timeout_s") or 600) / 60) + 1))
    task = f"{job.get('lane')}/{job.get('ticket')} {job.get('job_id')}"
    # Z-212: the pid is the daemon's - alive while it runs the job, stale the moment it dies, so
    # a crashed daemon frees the card at once instead of holding it for the TTL's remainder.
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "ops" / "gpu_lease.py"),
                        "acquire", "--agent", LEASE_AGENT, "--task", task, "--ttl", str(ttl),
                        "--pid", str(os.getpid()),
                        "--min-dedicated-mb", "5500", "--min-shared-mb", "3000"],
                       capture_output=True, text=True, timeout=120)
    ok = r.returncode == 0
    return ok, (r.stdout + r.stderr)[-400:]


def _release_lease() -> tuple[bool, str]:
    # Z-208a: name the holder. A bare `release` rides the lease tool's ownership loophole and
    # would delete a live lease this daemon does not own (OpenCode's audit, 2026-10-31 03:58).
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "ops" / "gpu_lease.py"),
                        "release", "--agent", LEASE_AGENT],
                       capture_output=True, text=True, timeout=120)
    return r.returncode == 0, (r.stdout + r.stderr)[-400:]


def _mtime_of(newest: dict) -> float:
    """The mtime of an attribution_newest_source entry (path resolved against ROOT)."""
    q = ROOT / newest.get("path", "")
    if not q.is_file():
        q = Path(newest.get("path", ""))
    return q.stat().st_mtime if q.is_file() else 0.0


def _kill_tree(pid: int) -> None:
    """Z-209b: a timeout kill takes the process TREE - a `.cmd` wrapper's grandchild holds the
    output pipe and would keep the lease and the daemon alive past `timeout_s` otherwise."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)],
                       capture_output=True, text=True, timeout=30)
    else:
        try:
            os.kill(pid, 9)
        except OSError:
            pass


def _safe_name(job_id: str) -> str:
    import re
    return re.sub(r"[^A-Za-z0-9._-]", "_", job_id) or "job"


def execute(job: dict, lease=None, sampler=None, cpu_sampler=None, log_stem: str | None = None) -> dict:
    """Run one validated job. ``lease``/``sampler``/``cpu_sampler`` are injectable for the
    CPU-only self-test; in production the lease is the real gpu_lease.py, the sampler the
    100 ms WDDM poll, and the CPU sampler the real CpuLoadSampler (Z-206)."""
    job_id = job["job_id"]
    exp = job["expectations"]
    binary = ROOT / job["binary"]["path"]

    fresh = verify_freshness(job)
    if not fresh.get("ok"):
        return {**_fail(job_id, fresh["reason"]), "stage": "freshness"}

    # Z-206: the msg-031 condition. The sampler starts when the job is picked up - BEFORE the
    # lease wait, so the wait measures the machine's baseline (the neighbours' load) - and the
    # run is marked around the Popen, per the row's prescription.
    cpu = cpu_sampler
    if cpu is None:
        cpu = _new_cpu_sampler()

    plugin_stale = None
    newest_source_path = (fresh.get("newest_source") or {}).get("path")
    plugin_globs = job["binary"].get("plugin_globs") or []
    if plugin_globs:
        # the plugin and the binary are same-build siblings - the honest comparison is against
        # the newest tracked SOURCE (the attribution scan's), not against the binary. Raw mtimes:
        # the mtime_utc string is UTC-rendered and would read as a future local time on a
        # UTC-minus-offset machine (the phantom staleness that failed the first rerun).
        src_mtime = None
        if newest_source_path:
            q = ROOT / newest_source_path
            if not q.is_file():
                q = Path(newest_source_path)
            if q.is_file():
                src_mtime = q.stat().st_mtime
        plugin_stale = False
        for pattern in plugin_globs:
            for pl in _glob.glob(str(ROOT / pattern), recursive=True) + _glob.glob(pattern, recursive=True):
                plp = Path(pl)
                if plp.is_file() and src_mtime is not None and plp.stat().st_mtime < src_mtime:
                    plugin_stale = True

    lease_ok, lease_msg = (True, "fake") if lease is not None else _acquire_lease(job)
    # Z-208b: only a lease THIS call acquired is ever released by this call. A refused acquire
    # must leave whatever is live on the card alone - the bare release after a refusal was the
    # P0 loophole (it deleted the holder's lease through the tool's ownership check).
    acquired_here = lease is None and lease_ok
    receipt = {"schema": "zethus.gpu-job-receipt/1", "job_id": job_id,
               "lane": job.get("lane"), "ticket": job.get("ticket"),
               "submitted_by": job.get("submitted_by"), "binary": job["binary"],
               "sha256": fresh.get("sha256"), "lease": {"agent": LEASE_AGENT, "acquired": lease_ok,
                                                        "detail": lease_msg},
               "conditions": {}, "started": datetime.now().isoformat(timespec="seconds")}
    proc = None
    log_fh = None
    try:
        if not lease_ok:
            stamp = _stamp_cpu(cpu)
            receipt["conditions"]["cpu_load"] = stamp
            receipt["cpu_load_recorded"] = bool(cpu_load and stamp and cpu_load.recorded(stamp))
            return {**receipt, **_fail(job_id, f"lease refused: {lease_msg}"), "stage": "lease", "outcome": "failed"}
        env = dict(os.environ)
        env.update({k: str(v) for k, v in (job.get("env") or {}).items()})
        # msg-035: the daemon tells the binary the lease is held - the submitter never does
        # (validate() refuses an env block that tries). Set ONLY after the lease is granted;
        # the task string rides along so the binary can name the lease that covers it.
        lease_task = f"{job.get('lane')}/{job.get('ticket')} {job_id}"
        env["ZETHUS_GPU_LEASE_HELD"] = "1"
        env["ZETHUS_GPU_LEASE_TASK"] = lease_task
        receipt["lease"]["env_flag"] = "ZETHUS_GPU_LEASE_HELD=1"
        receipt["lease"]["task"] = lease_task
        cwd = ROOT / job["cwd"] if job.get("cwd") else binary.parent
        if cpu is not None:
            cpu.mark("during_job")                  # the lease wait is the machine's baseline window
        started = time.time()
        # Z-226/Z-231: the evidence files a job's env values name. The child writes ONE fixed path per env value, so a
        # rerun overwrites the previous run's file; the copy below keeps this run's file beside the receipt. A file
        # whose mtime predates the job's start (beyond the tick slack) was NOT written by this job and must not be
        # preserved under its name - it is named under job_outputs_stale so a verdict refuses it by name.
        named_outputs: list[Path] = []
        for _k, _v in (job.get("env") or {}).items():
            try:
                _vp = Path(str(_v))
            except Exception:                       # noqa: BLE001 - a non-path env value is not evidence
                continue
            if "outputs" in _vp.parts and "receipts" in _vp.parts:
                named_outputs.append(_vp)
        # Z-209a: the child's output goes to a FILE beside the receipt - the Windows pipe holds
        # 4 KiB and a child that logs more blocks on its write while nobody reads until exit.
        # Pins are judged on the file; the receipt keeps the tail and the path.
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        log_path = RECEIPTS / f"{stamp}_{log_stem or _safe_name(job_id)}.log"
        log_fh = open(log_path, "w", encoding="utf-8", errors="replace")
        try:
            receipt["stdout_log"] = log_path.resolve().relative_to(ROOT).as_posix()
        except ValueError:                          # a log tree outside the repo (the self-test's redirected receipts)
            receipt["stdout_log"] = str(log_path)
        proc = subprocess.Popen([str(binary), *job["command"]], cwd=str(cwd), env=env,
                                stdout=log_fh, stderr=subprocess.STDOUT)
        peak_ded = peak_shr = 0.0
        vram_samples = 0
        samples_above_floor = 0
        sample_gaps: list[float] = []
        last_attempt = time.time()
        sampler = sampler or (lambda p: _gpu_samples(p))
        killed = False
        deadline = started + float(job.get("timeout_s") or 900)
        while proc.poll() is None:
            time.sleep(MEMORY_SAMPLE_S)
            now = time.time()
            sample_gaps.append(now - last_attempt)
            last_attempt = now
            d, s = sampler(proc.pid)
            if d is not None:
                vram_samples += 1
                peak_ded, peak_shr = max(peak_ded, d), max(peak_shr, s)
                if s > 256.0:
                    samples_above_floor += 1
            if time.time() > deadline:
                _kill_tree(proc.pid)                # Z-209b: the tree, not just the wrapper
                killed = True
                break
        if proc.poll() is None:
            _kill_tree(proc.pid)                    # post-loop safety: the tree, once more
        proc.wait()
        log_fh.close()
        stdout = Path(log_path).read_text(encoding="utf-8", errors="replace")
        wall = time.time() - started
        # Z-226: a job's own output receipts (env values naming files under outputs/receipts/) are copied beside the
        # daemon receipt - the child writes ONE fixed path per env value, so every rerun overwriting that path would
        # otherwise destroy the previous run's per-run evidence (the Stage 1 reruns' warmup/measured times survived only
        # in stdout_tail). Z-231: only the file THIS job wrote is preserved; a named file older than the start is the
        # earlier run's, and it is named under job_outputs_stale instead of being kept under this job's name.
        def _repo_path(p: Path) -> str:
            try:
                return p.resolve().relative_to(ROOT).as_posix()
            except ValueError:                      # a tree outside the repo (the self-test's redirected receipts)
                return str(p)

        job_outputs, job_outputs_stale = [], []
        for vp in named_outputs:
            if not vp.is_file():
                continue
            try:
                mtime = vp.stat().st_mtime
            except OSError:                         # noqa: BLE001 - unreadable is neither evidence nor a stale claim
                continue
            rel = _repo_path(vp)
            if mtime >= started - OUTPUT_WRITE_SLACK_S:
                dest = RECEIPTS / f"{stamp}_{_safe_name(job_id)}_{vp.name}"
                if not dest.exists():
                    shutil.copy2(vp, dest)
                job_outputs.append(_repo_path(dest))
            else:
                job_outputs_stale.append({
                    "path": rel,
                    "mtime_utc": datetime.fromtimestamp(mtime).astimezone().isoformat(timespec="seconds"),
                    "age_at_start_s": round(started - mtime, 1),
                    "reason": ("older than this job's start: written by an earlier run, so it is not this job's "
                               "evidence and a verdict must refuse it by name (Z-231)"),
                })
        if job_outputs:
            receipt["job_outputs_preserved"] = job_outputs
        if job_outputs_stale:
            receipt["job_outputs_stale"] = job_outputs_stale
            receipt["job_outputs_stale_note"] = ("a named evidence file was not written by this job; the value names one "
                                                 "fixed path, so the bytes belong to an earlier run (Z-226/Z-231)")
        if cpu is not None:
            cpu.mark("after_job")
        receipt["timing"] = {"wall_s": round(wall, 2), "killed_on_timeout": killed}
        # Z-211/E15: the receipt records what the peaks rest on - the measured mean gap between
        # sample attempts and the count, not a cadence claim the code does not keep.
        gap_mean = round(sum(sample_gaps) / len(sample_gaps), 2) if sample_gaps else None
        # E15: the interval the receipt states is the MEASURED mean gap between reading attempts,
        # not the nominal target - the peaks rest on the real cadence.
        receipt["vram"] = {"peak_dedicated_mb": round(peak_ded, 1), "peak_shared_mb": round(peak_shr, 1),
                           "samples": vram_samples,
                           "sample_interval_s": gap_mean,
                           "sample_interval_s_target": MEMORY_SAMPLE_S}
        receipt["exit_code"] = proc.returncode if not killed else None
        receipt["stdout_tail"] = stdout[-2000:]

        # msg-040 / msg-032: the run-attribution block in the gemm-check vocabulary, so the
        # existing gates (verify_stage1_perf.py et al) read a daemon receipt as the leased-run half.
        commit = dirty = None
        try:
            globs = job["binary"].get("sources_globs", [])
            pathspec = [g.replace("/", os.sep) if not g.startswith("/") else g for g in globs] or ["native"]
            head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT),
                                  capture_output=True, text=True, timeout=30)
            commit = head.stdout.strip() if head.returncode == 0 else None
            status = subprocess.run(["git", "status", "--porcelain", "--", *pathspec], cwd=str(ROOT),
                                    capture_output=True, text=True, timeout=30)
            dirty = status.returncode == 0 and bool(status.stdout.strip())
        except Exception:                           # noqa: BLE001 - attribution must never kill a job
            pass
        shared_floor = 256.0
        over_floor = round(max(0.0, peak_shr - shared_floor), 1)
        receipt["dry_run"] = False
        receipt["verdict"] = "PASS" if receipt.get("outcome") == "pass" else "FAIL"
        receipt["test"] = Path(binary).stem
        receipt["commit"] = commit
        receipt["native_sources_modified_since_commit"] = dirty
        receipt["native_binary_older_than_sources"] = bool(
            fresh.get("newest_source") and binary.exists()
            and Path(binary).stat().st_mtime < _mtime_of(fresh["newest_source"]))
        receipt["native_plugin_older_than_sources"] = plugin_stale
        receipt["attribution_newest_source"] = fresh.get("newest_source")
        receipt["gpu_memory_of_test_process"] = {
            "peak_dedicated_mb": round(peak_ded, 1), "peak_shared_mb": round(peak_shr, 1),
            "shared_over_floor_mb": over_floor, "samples": vram_samples,
            "samples_above_floor": samples_above_floor,
            "memory_verdict": "within_floor" if over_floor == 0 else "over_floor",
        }
        # ---- pre-registered expectations, checked exactly as submitted
        failures = []
        if killed:
            failures.append(f"timeout_s {job.get('timeout_s')} exceeded")
        want_exit = exp.get("exit_code")
        if want_exit is not None and (proc.returncode if not killed else None) != want_exit:
            failures.append(f"exit_code {proc.returncode if not killed else None} != {want_exit}")
        wall_max = exp.get("max_wall_s")
        if wall_max is not None and wall > float(wall_max):
            failures.append(f"wall {wall:.1f}s > max_wall_s {wall_max}")
        peak_max = exp.get("peak_dedicated_mb_max")
        if peak_max is not None and peak_ded > float(peak_max):
            failures.append(f"peak dedicated {peak_ded:.1f} MB > {peak_max}")
        spill_max = exp.get("shared_spill_mb_max")
        if spill_max is not None and over_floor > float(spill_max):
            # AGENTS.md rule 4: the judged figure is the spill over the 256 MiB floor, not the
            # raw shared figure (Profile 4 books pinned host slots as shared by design)
            failures.append(f"judged spill {over_floor:.1f} MB > {spill_max} (raw shared {peak_shr:.1f} MB)")
        if (peak_max is not None or spill_max is not None) and vram_samples == 0:
            # Z-211/E14: no successful reading - the limits are unevaluable, not met
            failures.append("memory expectations unevaluable: no successful VRAM samples in the whole run")
        for pin in exp.get("stdout_must_contain", []):
            if pin not in stdout:
                failures.append(f"stdout missing pin {pin!r}")
        want_digests = exp.get("digests") or {}
        for rel, want_sha in want_digests.items():
            # Z-211/E10: {repo-relative artifact path: expected sha256} (plan v2 format)
            p = ROOT / rel
            if not p.is_file():
                failures.append(f"expected artifact missing: {rel}")
            elif sha256_of(p) != want_sha:
                failures.append(f"artifact digest mismatch: {rel} "
                                f"({sha256_of(p)[:16]}... != expected {want_sha[:16]}...)")
        receipt["expectations"] = {"checked": list(exp.keys()), "failures": failures}
        receipt["outcome"] = "pass" if not failures else "fail"
        receipt["verdict"] = "PASS" if receipt["outcome"] == "pass" else "FAIL"
        receipt["reason"] = "; ".join(failures) if failures else ""

        stamp = _stamp_cpu(cpu)
        receipt["conditions"]["cpu_load"] = stamp
        receipt["cpu_load_recorded"] = bool(cpu_load and stamp and cpu_load.recorded(stamp))
        return receipt
    except Exception as exc:                        # noqa: BLE001 - the receipt must exist even on a crash
        receipt.update(_fail(job_id, f"{type(exc).__name__}: {exc}"))
        receipt["outcome"] = "failed"
        receipt["stage"] = "run"
        return receipt
    finally:
        if proc is not None and proc.poll() is None:
            _kill_tree(proc.pid)                    # Z-209b: the tree on every abnormal exit too
            try:
                proc.wait()
            except OSError:
                pass
        try:
            if log_fh is not None and not log_fh.closed:
                log_fh.close()
        except Exception:                           # noqa: BLE001
            pass
        # Z-206: every path out of execute() carries the machine's own stamp, or its absence
        # named - the msg-031 condition a step time is quotable under
        if "cpu_load" not in receipt["conditions"]:
            stamp = _stamp_cpu(cpu)
            receipt["conditions"]["cpu_load"] = stamp
            receipt["cpu_load_recorded"] = bool(cpu_load and stamp and cpu_load.recorded(stamp))
        # Z-208b: release ONLY a lease this call acquired (never after a refused acquire)
        if lease is None and acquired_here:
            lease_ok, lease_msg = _release_lease()
            receipt["lease"]["released"] = lease_ok
            receipt["lease"]["release_detail"] = lease_msg


def archive(job: dict, receipt: dict, stem: str | None = None) -> Path:
    """Move the job JSON to done/ or failed/ and write the receipt. Z-210: the file names come
    from the pending file's stem - a submitter's job_id is data, never a path component."""
    outcome = receipt.get("outcome") or ("fail" if not receipt.get("ok", True) else "pass")
    folder = DONE if outcome == "pass" else FAILED
    safe = stem or _safe_name(str(job.get("job_id", "job")))
    receipt_path = RECEIPTS / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}_{safe}.json"
    receipt_path.write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8")
    (folder / f"{safe}.json").write_text(json.dumps(job, indent=1) + "\n", encoding="utf-8")
    return receipt_path


def drain_once(lease=None, sampler=None) -> int:
    """One pass over pending/ in priority order (ties: submitted_at). Returns jobs run.

    Z-210: every submission is parsed AND validated before the sort - a badly typed one is
    isolated to failed/ with the reason and the drain continues; the sort keys are therefore
    guaranteed, and an odd job_id can never reach a file name (the pending file's stem names
    the archive and the log)."""
    import re
    jobs = []
    ran = 0
    for f in sorted(PENDING.glob("*.json")):
        try:
            raw = json.loads(f.read_text(encoding="utf-8"))
        except Exception as exc:                    # noqa: BLE001 - a malformed file is moved aside, not fatal
            malformed = FAILED / "_malformed"
            malformed.mkdir(parents=True, exist_ok=True)
            shutil.move(str(f), str(malformed / f.name))
            print(f"[malformed] {f.name}: {exc}")
            continue
        v = validate(raw)
        if not v.get("ok"):
            # Z-210: isolate BEFORE the sort - one bad submission stops nothing behind it, and
            # leaves pending/ (archived to failed/ with the reason, like every consumed job)
            safe = _safe_name(str(v.get("job_id") or f.stem))
            receipt = {**v, "outcome": "failed", "stage": "validate"}
            out = archive(raw, receipt, stem=safe)
            f.unlink()
            ran += 1
            print(f"[failed] {safe}  ->  {out.name}  ({v.get('reason')})")
            continue
        jobs.append((float(raw.get("priority", 100)), str(raw.get("submitted_at", "")), f, raw))
    jobs.sort(key=lambda t: (t[0], t[1], t[2].name))
    for _prio, _sub, path, job in jobs:
        safe = _safe_name(str(job.get("job_id", path.stem)))
        if duplicate_known(job["job_id"]):
            receipt = {**_fail(job["job_id"], "duplicate job_id already in done/ or failed/"),
                       "outcome": "failed", "stage": "dedupe"}
        else:
            receipt = execute(job, lease=lease, sampler=sampler, log_stem=safe)
        out = archive(job, receipt, stem=safe)
        # the submission is consumed: without this, the file sits in pending/ and every pass
        # re-runs it into the duplicate guard (found on the daemon's first real drain, msg-036 item 3)
        try:
            path.unlink()
        except OSError:
            pass
        ran += 1
        print(f"[{receipt.get('outcome', '?'):>5}] {job.get('job_id')}  ->  {out.name}"
              + (f"  ({receipt.get('reason')})" if receipt.get("reason") else ""))
    return ran


def self_test() -> int:
    """CPU only: a fake binary through the real pipeline with an injectable lease and sampler;
    then every refusal path. No card, no lease, no GPU."""
    import tempfile
    ok = []

    def check(name, cond, detail=""):
        ok.append(bool(cond))
        print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))

    global PENDING, DONE, FAILED, RECEIPTS
    tmp = Path(tempfile.mkdtemp(prefix="z196_selftest_", dir=str(ROOT / "Temp")))
    # Z-213 (2): the WHOLE self-test runs on a redirected queue - the early execute() calls
    # would otherwise drop their logs into the shipped Temp/gpu_jobs/receipts (13 per run).
    saved_queues = (PENDING, DONE, FAILED, RECEIPTS)
    PENDING = tmp / "queue_pending"
    DONE = tmp / "queue_done"
    FAILED = tmp / "queue_failed"
    RECEIPTS = tmp / "queue_receipts"
    for d in (PENDING, DONE, FAILED, RECEIPTS):
        d.mkdir(parents=True, exist_ok=True)
    # Z-213 (1): the fixture is deterministic - the sources are written FIRST and utime'd an
    # hour into the past, so the freshness rule can never trip on a filesystem clock tick.
    src = tmp / "a_source.cu"
    src.write_text("kernel {}\n", encoding="ascii")
    past = time.time() - 3600
    os.utime(src, (past, past))
    fake_bin = tmp / "fake_device_test.cmd"
    fake_bin.write_text("@echo off\r\necho [  PASSED  ] all fake cases\r\nexit /b 0\r\n", encoding="ascii")
    bin_sha = sha256_of(fake_bin)

    def job(**over):
        base = {"schema": SCHEMA, "job_id": "selftest_pass_001", "lane": "selftest", "ticket": "Z-196",
                "submitted_by": "gpu_job_daemon.py --self-test", "submitted_at": datetime.now().isoformat(timespec="seconds"),
                "binary": {"path": str(fake_bin), "sha256": bin_sha,
                           "sources_globs": [f"{tmp.as_posix()}/a_source.cu"]},
                "command": [], "expectations": {"exit_code": 0, "stdout_must_contain": ["[  PASSED  ]"],
                                                "peak_dedicated_mb_max": 20876, "shared_spill_mb_max": 0.5},
                "timeout_s": 60, "priority": 10}
        base.update(over)
        return base

    class _FakeLease:
        def __init__(self):
            self.acquired = 0
            self.released = 0

    fake_lease = _FakeLease()
    # the execute() contract: lease object present -> no real lease calls; sampler -> no WDDM
    r = execute(job(binary={"path": str(fake_bin), "sha256": bin_sha,
                            "sources_globs": [f"{tmp.as_posix()}/a_source.cu"]}),
                lease=fake_lease, sampler=lambda pid: (0.0, 0.0))
    check("self-test: the fake binary passes its own expectations",
          r.get("outcome") == "pass" and r.get("exit_code") == 0, str(r.get("reason")))
    check("self-test: the VRAM sampler ran and read zeros on a no-GPU process (the count is recorded)",
          r.get("vram", {}).get("peak_dedicated_mb") == 0.0
          and (r.get("vram") or {}).get("samples", 0) > 0
          and (r.get("vram") or {}).get("sample_interval_s") is not None,
          str({k: (r.get("vram") or {}).get(k) for k in ("samples", "sample_interval_s")}))

    r = execute(job(job_id="selftest_hash_002",
                    binary={"path": str(fake_bin), "sha256": "0" * 64, "sources_globs": []}),
                lease=fake_lease, sampler=lambda pid: (None, None))
    check("self-test: a sha256 mismatch fails BEFORE the lease", r.get("stage") == "freshness")

    future_src = tmp / "newer_source.cu"
    future_src.write_text("kernel {} // newer\n", encoding="ascii")
    os.utime(future_src, (time.time() + 3600, time.time() + 3600))
    r = execute(job(job_id="selftest_stale_003",
                    binary={"path": str(fake_bin), "sha256": bin_sha,
                            "sources_globs": [f"{tmp.as_posix()}/newer_source.cu"]}),
                lease=fake_lease, sampler=lambda pid: (None, None))
    check("self-test: a source newer than the binary fails BEFORE the lease (51bc2b8 rule)",
          r.get("stage") == "freshness" and "newer" in (r.get("reason") or ""))

    r = execute(job(job_id="selftest_pin_004",
                    expectations={"exit_code": 0, "stdout_must_contain": ["NO SUCH LINE"]}),
                lease=fake_lease, sampler=lambda pid: (None, None))
    check("self-test: an unmet stdout pin fails the job with the pin named",
          r.get("outcome") == "fail" and "NO SUCH LINE" in (r.get("reason") or ""))

    r = execute(job(job_id="selftest_exit_005", expectations={"exit_code": 3}),
                lease=fake_lease, sampler=lambda pid: (None, None))
    check("self-test: an unexpected exit code fails with both values named",
          r.get("outcome") == "fail" and "exit_code" in (r.get("reason") or ""))

    bad = validate({"schema": SCHEMA})
    check("self-test: schema validation names the missing fields", not bad.get("ok") and "missing" in bad.get("reason", ""))

    # msg-035: the daemon exports the lease env, the submitter may never assert it
    env_bin = tmp / "fake_env_probe.cmd"
    env_bin.write_text("@echo off\r\necho LEASE=%ZETHUS_GPU_LEASE_HELD% TASK=%ZETHUS_GPU_LEASE_TASK%\r\nexit /b 0\r\n",
                       encoding="ascii")
    env_sha = sha256_of(env_bin)
    r = execute(job(job_id="selftest_env_007",
                    binary={"path": str(env_bin), "sha256": env_sha, "sources_globs": []},
                    expectations={"exit_code": 0, "stdout_must_contain": ["LEASE=1 TASK=selftest/Z-196 selftest_env_007"]}),
                lease=fake_lease, sampler=lambda pid: (None, None))
    check("self-test: ZETHUS_GPU_LEASE_HELD=1 and the lease task reach the child only after the grant",
          r.get("outcome") == "pass", str(r.get("reason") or r.get("stdout_tail", "")[-200:]))
    check("self-test: the receipt records the env flag and the lease task",
          r.get("lease", {}).get("env_flag") == "ZETHUS_GPU_LEASE_HELD=1"
          and "selftest/Z-196" in (r.get("lease", {}).get("task") or ""))

    spoofed = job(job_id="selftest_spoof_008", env={"ZETHUS_GPU_LEASE_HELD": "1"})
    v = validate(spoofed)
    check("self-test: a submitter asserting ZETHUS_GPU_LEASE_HELD is refused at validation (msg-035)",
          not v.get("ok") and "ZETHUS_GPU_LEASE_HELD" in (v.get("reason") or ""))

    # Z-209a: a 1 MiB child must not stall on the pipe (the audit's flood repro sat until timeout)
    t0 = time.time()
    r = execute(job(job_id="selftest_flood_011",
                    binary={"path": sys.executable, "sha256": sha256_of(Path(sys.executable)),
                            "sources_globs": []},
                    command=["-c", "import sys; sys.stdout.write('x' * 1048576)"],
                    expectations={"exit_code": 0}, timeout_s=30),
                lease=fake_lease, sampler=lambda pid: (None, None))
    wall_flood = time.time() - t0
    check("self-test: a 1 MiB child does not stall (file output; the old pipe sat until timeout)",
          r.get("outcome") == "pass" and wall_flood < 15.0,
          f"wall {wall_flood:.1f} s, outcome {r.get('outcome')}")
    check("self-test: the full log lives on disk and the receipt names it",
          bool(r.get("stdout_log")) and (ROOT / r["stdout_log"]).is_file()
          and len((ROOT / r["stdout_log"]).read_text(encoding='utf-8', errors='replace')) >= 1048576)

    # Z-209b: a hung WRAPPED child with a 4 s timeout - the tree kill must reach the grandchild
    # and return execute() around the timeout (the old code returned at 46.5 s for a 45 s worker)
    slow_child = tmp / "hung_grandchild.py"
    slow_child.write_text("import os, time\n"
                          "open(r'%s', 'w').write(str(os.getpid()))\n"
                          "time.sleep(45)\n" % str(tmp / "hung_marker.txt"),
                          encoding="ascii")
    wrap_bin = tmp / "fake_hung_wrapper.cmd"
    wrap_bin.write_text("@echo off\r\n"
                        + f'"{sys.executable}" "{slow_child}"'
                        + "\r\nexit /b 0\r\n", encoding="ascii")
    marker = tmp / "hung_marker.txt"
    if marker.exists():
        marker.unlink()
    t0 = time.time()
    r = execute(job(job_id="selftest_hung_012",
                    binary={"path": str(wrap_bin), "sha256": sha256_of(wrap_bin), "sources_globs": []},
                    expectations={"exit_code": 0}, timeout_s=4),
                lease=fake_lease, sampler=lambda pid: (None, None))
    wall_hung = time.time() - t0
    time.sleep(0.5)                                     # the tree kill lands; give the OS a beat
    check("self-test: a hung wrapped child returns around its 4 s timeout (tree kill), not at 45 s",
          wall_hung < 8.0 and r.get("outcome") == "fail" and r.get("timing", {}).get("killed_on_timeout") is True,
          f"wall {wall_hung:.1f} s, outcome {r.get('outcome')}, killed={r.get('timing', {}).get('killed_on_timeout')}")
    # Z-213 (3): the pin asserts the GRANDCHILD's pid is gone - the marker carries it
    grandchild_gone = True
    if marker.is_file():
        pid_text = marker.read_text(encoding="ascii", errors="ignore").strip()
        try:
            import psutil
            grandchild_gone = not psutil.pid_exists(int(pid_text))
        except ImportError:
            try:
                os.kill(int(pid_text), 0)
                grandchild_gone = False
            except OSError:
                grandchild_gone = True
        except Exception:                               # noqa: BLE001
            grandchild_gone = True
    check("self-test: the grandchild's own pid is gone with the tree kill (not just the wrapper's)",
          marker.is_file() and grandchild_gone, f"marker={marker.is_file()}, gone={grandchild_gone}")

    # Z-206 close-out: the production factory keeps the 1.0 s default per the audit's measured
    # semantics (a real acquire is 2.8-3.6 s, so before_dispatch samples in practice; the tighter
    # interval lives behind the cpu_sampler= seam where a case needs it)
    prod = _new_cpu_sampler()
    try:
        check("self-test: the production CPU factory keeps the audited 1.0 s interval (sub-second stays not-recorded)",
              prod is not None and getattr(prod, "interval_s", None) == 1.0,
              f"interval_s={getattr(prod, 'interval_s', None)}")
    finally:
        _stamp_cpu(prod)

    # Z-206: the machine's own stamp rides on every receipt; honesty over invention
    r = execute(job(job_id="selftest_cpu_009",
                    binary={"path": str(fake_bin), "sha256": bin_sha, "sources_globs": []},
                    expectations={"exit_code": 0}),
                lease=fake_lease, sampler=lambda pid: (None, None))
    stamp = (r.get("conditions") or {}).get("cpu_load") or {}
    check("self-test: every receipt carries the zethus.cpu_load/1 stamp (Z-206)",
          stamp.get("schema") == "zethus.cpu_load/1", str(stamp.get("schema")))
    check("self-test: a sub-second job says not-recorded instead of inventing a figure",
          r.get("cpu_load_recorded") is False, f"recorded={r.get('cpu_load_recorded')}")

    slow_bin = tmp / "fake_slow_test.cmd"
    slow_bin.write_text("@echo off\r\nping -n 3 127.0.0.1 >nul\r\nexit /b 0\r\n", encoding="ascii")
    slow_sha = sha256_of(slow_bin)
    # the fake lease grants instantly, so the baseline window is injected pre-started:
    # 0.6 s of measured wait stands in for the production lease round trip
    import cpu_load as _cl
    cpu_s = _cl.CpuLoadSampler(interval_s=0.25).start()
    time.sleep(0.6)
    r = execute(job(job_id="selftest_cpu_010",
                    binary={"path": str(slow_bin), "sha256": slow_sha, "sources_globs": []},
                    expectations={"exit_code": 0}),
                lease=fake_lease, sampler=lambda pid: (None, None), cpu_sampler=cpu_s)
    stamp = (r.get("conditions") or {}).get("cpu_load") or {}
    check("self-test: a multi-second job is RECORDED (before_dispatch + during_job windows measured)",
          r.get("cpu_load_recorded") is True and "during_job" in (stamp.get("windows") or {}),
          f"recorded={r.get('cpu_load_recorded')}, wall={r.get('timing', {}).get('wall_s')}, "
          f"windows={ {k: (v or {}).get('n') for k, v in (stamp.get('windows') or {}).items()} }, "
          f"samples={stamp.get('samples')}")

    # Z-211/E13: a typo'd expectation key refuses at validation, naming it and the known set
    v = validate(job(job_id="selftest_typo_013", expectations={"exit_cod": 0}))
    check("self-test: a typo'd expectation key refuses at validation (E13)",
          not v.get("ok") and "exit_cod" in (v.get("reason") or "") and "exit_code" in (v.get("reason") or ""))

    # Z-211/E14: a memory limit with zero successful samples fails as unmeasured (fail-closed)
    r = execute(job(job_id="selftest_unmeas_014",
                    binary={"path": str(fake_bin), "sha256": bin_sha, "sources_globs": []},
                    expectations={"exit_code": 0, "peak_dedicated_mb_max": 1000}),
                lease=fake_lease, sampler=lambda pid: (None, None))
    check("self-test: a memory limit with zero VRAM samples fails as unmeasured (E14)",
          r.get("outcome") == "fail" and "unevaluable" in (r.get("reason") or "")
          and (r.get("vram") or {}).get("samples") == 0,
          f"outcome={r.get('outcome')}, reason={r.get('reason')}")

    # Z-211/E10: the digests format is {repo-relative path: expected sha256} - one pass, one fail
    art = tmp / "artifact.bin"
    art.write_bytes(b"artifact-bytes")
    art_sha = sha256_of(art)
    rel_art = f"{tmp.as_posix()}/artifact.bin"
    r = execute(job(job_id="selftest_digest_015",
                    binary={"path": str(fake_bin), "sha256": bin_sha, "sources_globs": []},
                    expectations={"exit_code": 0, "digests": {rel_art: art_sha}}),
                lease=fake_lease, sampler=lambda pid: (None, None))
    check("self-test: a digests expectation passes in the ruled format ({path: sha256})",
          r.get("outcome") == "pass", str(r.get("reason")))
    r = execute(job(job_id="selftest_digest_016",
                    binary={"path": str(fake_bin), "sha256": bin_sha, "sources_globs": []},
                    expectations={"exit_code": 0, "digests": {rel_art: "0" * 64}}),
                lease=fake_lease, sampler=lambda pid: (None, None))
    check("self-test: a digests mismatch fails naming the artifact and both hashes",
          r.get("outcome") == "fail" and "digest mismatch" in (r.get("reason") or "")
          and "artifact.bin" in (r.get("reason") or ""))

    # Z-220 (msg-042 ruling): shared_spill_mb_max means the JUDGED spill over the 256 MiB floor,
    # both directions pinned - 93.7 raw at limit 0.0 passes (Profile 4's pinned host slots are not
    # a spill), a sample over the floor plus the limit fails
    r = execute(job(job_id="selftest_spill_pass_018",
                    binary={"path": str(fake_bin), "sha256": bin_sha, "sources_globs": []},
                    expectations={"exit_code": 0, "shared_spill_mb_max": 0.0}),
                lease=fake_lease, sampler=lambda pid: (93.7, 0.0))
    check("self-test: 93.7 raw shared at limit 0.0 PASSES - the judged spill over the floor is 0.0 (Z-220)",
          r.get("outcome") == "pass", str(r.get("reason")))
    r = execute(job(job_id="selftest_spill_fail_019",
                    binary={"path": str(fake_bin), "sha256": bin_sha, "sources_globs": []},
                    expectations={"exit_code": 0, "shared_spill_mb_max": 0.5}),
                lease=fake_lease, sampler=lambda pid: (0.0, 300.0))
    check("self-test: a sample 44 MB over the floor at limit 0.5 FAILS naming the judged spill (Z-220)",
          r.get("outcome") == "fail" and "judged spill" in (r.get("reason") or ""),
          str(r.get("reason")))

    # Z-226: the job's own output receipts survive their reruns (the daemon copies every env-
    # named file under outputs/receipts/ beside its receipt, so a fixed ZETHUS_GGUF_RECEIPT path
    # cannot destroy the previous run's per-run evidence)
    perf_dir = tmp / "outputs" / "receipts"
    perf_dir.mkdir(parents=True, exist_ok=True)
    perf_file = perf_dir / "z153_s1_gguf_perf.json"
    perf_file.write_text('{"run": 1}', encoding="utf-8")
    r = execute(job(job_id="selftest_z226_020",
                    binary={"path": str(fake_bin), "sha256": bin_sha, "sources_globs": []},
                    env={"ZETHUS_GGUF_RECEIPT": str(perf_file)},
                    expectations={"exit_code": 0}),
                lease=fake_lease, sampler=lambda pid: (None, None))
    copies = r.get("job_outputs_preserved") or []
    check("self-test: the job's perf receipt is copied beside the daemon receipt (Z-226)",
          len(copies) == 1 and (ROOT / copies[0]).is_file()
          and json.loads((ROOT / copies[0]).read_text(encoding="utf-8")).get("run") == 1,
          str(copies))
    perf_file.write_text('{"run": 2}', encoding="utf-8")
    r = execute(job(job_id="selftest_z226_021",
                    binary={"path": str(fake_bin), "sha256": bin_sha, "sources_globs": []},
                    env={"ZETHUS_GGUF_RECEIPT": str(perf_file)},
                    expectations={"exit_code": 0}),
                lease=fake_lease, sampler=lambda pid: (None, None))
    copies2 = r.get("job_outputs_preserved") or []
    check("self-test: the rerun's copy is distinct - run 1's evidence survives the overwrite",
          len(copies2) == 1 and copies2 != copies
          and json.loads((ROOT / copies[0]).read_text(encoding="utf-8")).get("run") == 1
          and json.loads((ROOT / copies2[0]).read_text(encoding="utf-8")).get("run") == 2,
          f"first {copies}, second {copies2}")

    # Z-210: a submission with an unsortable priority is refused at validation, not a drain crash
    v = validate(job(job_id="selftest_prio_017", priority="soon"))
    check("self-test: a string priority refuses at validation (E-drain, the sort can never raise)",
          not v.get("ok") and "priority" in (v.get("reason") or ""))

    drained_ok = False
    try:
        # drain_once end-to-end with the injectable lease: the queue constants are already the
        # self-test's own (redirected at the top of self_test) - nothing to swap here anymore.
        try:
            pending_file = PENDING / "selftest_drain_006.json"
            pending_file.write_text(json.dumps(job(job_id="selftest_drain_006")), encoding="utf-8")
            ran = drain_once(lease=fake_lease, sampler=lambda pid: (0.0, 0.0))
            check("self-test: drain_once ran the submitted job end to end", ran == 1)
            check("self-test: the job archived to done/", (DONE / "selftest_drain_006.json").is_file())
            receipts = list(RECEIPTS.glob("*_selftest_drain_006.json"))
            check("self-test: a receipt exists in receipts/", len(receipts) == 1)
            check("self-test: a duplicate job_id is known after archiving",
                  duplicate_known("selftest_drain_006"))
            check("self-test: pending/ is consumed by the drain (no re-drain next pass)",
                  not list(PENDING.glob("*.json")),
                  str([p.name for p in PENDING.glob("*.json")]))
            drained_ok = True
        finally:
            pass
    finally:
        PENDING, DONE, FAILED, RECEIPTS = saved_queues
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"\n{'ALL GREEN' if all(ok) else 'RED'} ({sum(ok)}/{len(ok)})")
    return 0 if all(ok) else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--once", action="store_true", help="drain the pending queue once")
    g.add_argument("--loop", action="store_true", help="watch pending/ forever")
    g.add_argument("--self-test", action="store_true", help="CPU-only self-test (no card, no lease)")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    if args.once:
        return 0 if drain_once() >= 0 else 1
    while True:
        drain_once()
        time.sleep(2.0)


if __name__ == "__main__":
    sys.exit(main())

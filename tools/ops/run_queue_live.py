"""Z-372/Z-398: the card runner's live seams, so a window can run a manifest unattended.

`run_queue.run` takes every effect as a callable. This module is the real set, built so that each effect
is one small method and each command line is a pure function the CPU probe can read
(`tools/ops/probe_run_queue_live.py`). Nothing here has run on the card: the first real window is the
behaviour proof, and the probe is hygiene only.

What a window does:
  1. `start_stack`   checks the tree (its git HEAD against `--sha`), starts the native core from the tree's
                     own scripts with the lease flag for the core's start only, waits for it to answer,
                     starts the gateway from the tree's own bat, and waits for health with the core connected.
                     It never touches a process it did not start, and stops only by PID.
  2. `take_lease`    `gpu_lease.py acquire --agent queue-runner --adopt-core <pid>`, the task note carries
                     `tree=<path>@<sha>` (plan section 6, rule 3). A refusal ends the window by name.
  3. `submit`        one job = one `run_generation_test.py` process, so every leg ends in the same judged
                     receipt a by-hand leg ends in (`outputs/receipts/`). A body the tool cannot express
                     (a last frame, a control clip) is skipped and named, never faked.
  4. `poll`          the process exited; its verdict line and receipt path are read from its own output.
  5. `state_of`      the lease holder (read from the lock file), `Temp/owner_back.flag`, host RAM and the last
                     judged receipt's spill and peaks feed the pure rules in `run_queue`.
  6. `finish`        releases the lease and stops what `start_stack` started, by PID.

Host RAM (plan section 6, rule 5, Z-400): before a job, available RAM under the job's own bar (8 GB) recycles
the gateway and worker first and the result says so; at any sample under 3,000 MB the window stops.
Not wired, and said so in every window receipt: the "a non-Zethus process holds more than 15 percent of the
GPU for 10 s" rule has no counter behind it here (`foreign_gpu_percent` stays 0), so only the lease holder
and the flag can yield a window.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
AGENT = "queue-runner"
OWNER_FLAG = ROOT / "Temp" / "owner_back.flag"
LOCK_FILE = ROOT / "Temp" / "gpu.lock"
MB = 1024 * 1024
UNWIRED = ["foreign_gpu_percent: no counter is read; the lease holder and the owner flag still yield"]

# GenerateRequest fields `run_generation_test.py` can send, and the value each one means when it is absent.
COVERED = {"model_id", "prompt", "negative_prompt", "resolution", "frames", "steps", "seed", "cfg", "format",
           "image_path", "preset", "prompt_enhancer", "rgba", "loras"}
DEFAULTS = {"negative_prompt": "", "denoising_strength": 1.0, "teacache": False, "scratch_mb": 512,
            "camera_motion": "static", "guide_mode": "", "mask_png": None, "base_image_url": None,
            "image_b64": None, "image_end_b64": None, "image_end_path": None, "guide_frames": None,
            "rgba": False, "prompt_enhancer": "", "preset": None, "cfg": None, "loras": None}
RECEIPT_LINE = re.compile(r"^\s*receipt:\s*(.+?)\s*$", re.M)
VERDICT_LINE = re.compile(r"\[VERDICT:\s*(PASS|FAIL)\]")


# ------------------------------------------------------------------------------------------ pure builders
def generation_argv(job: dict, *, base: str, manifest: str, python: str = sys.executable,
                    tree: Path | None = None) -> tuple[list[str] | None, str]:
    """The `run_generation_test.py` command for one manifest job, or (None, why) when it cannot say the body."""
    req = job["request"]
    extra = sorted(k for k, v in req.items() if k not in COVERED and v != DEFAULTS.get(k, object()))
    if extra:
        return None, f"the single-job runner cannot send {extra}; run this leg by hand"
    run_args = job.get("run_args") or {}
    argv = [python, str(HERE / "run_generation_test.py"), "--base", base, "--model", str(req["model_id"]),
            "--prompt", req.get("prompt", "")]
    for key, flag in (("negative_prompt", "--negative"), ("resolution", "--resolution"), ("frames", "--frames"),
                      ("steps", "--steps"), ("seed", "--seed"), ("cfg", "--cfg"), ("format", "--format"),
                      ("preset", "--preset"), ("prompt_enhancer", "--prompt-enhancer")):
        value = req.get(key)
        if value not in (None, ""):
            argv += [flag, str(value)]
    if req.get("rgba"):
        argv.append("--rgba")
    if req.get("image_path"):
        image = Path(req["image_path"])
        if not image.is_absolute() and tree is not None:
            image = Path(tree) / image
        argv += ["--image", str(image)]
    for lora in req.get("loras") or []:
        argv += ["--lora", f"{lora['id']}:{lora.get('weight', 1.0)}"]
    if run_args.get("expect_audio"):
        argv.append("--expect-audio")
    for key, flag in (("expect_engine", "--expect-engine"), ("cancel_at", "--cancel-at"),
                      ("test_cancel_ms", "--test-cancel-ms")):
        if run_args.get(key) not in (None, ""):
            argv += [flag, str(run_args[key])]
    argv += ["--timeout", str(float(job.get("budget_s") or 3600)), "--tag", f"{manifest}_{job['id']}"]
    return argv, ""


def core_command(tree: Path, *, pipe_base: str, backend: str, core_exe: Path, plugin_dir: Path,
                 wait_s: int = 40) -> list[str]:
    """The tree's own core starter, the way `start_zethus.ps1` calls it."""
    return ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
            str(Path(tree) / "tools" / "ops" / "start_native_core.ps1"), "-PipeBase", pipe_base,
            "-Backend", backend, "-CoreExe", str(core_exe), "-PluginDir", str(plugin_dir),
            "-WaitSeconds", str(wait_s)]


def stop_core_command(tree: Path, *, pipe_base: str) -> list[str]:
    return ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
            str(Path(tree) / "tools" / "ops" / "stop_native_core.ps1"), "-PipeBase", pipe_base, "-Force"]


def lease_command(*, note: str, core_pid: int | None, pid: int, python: str = sys.executable) -> list[str]:
    cmd = [python, str(HERE / "gpu_lease.py"), "acquire", "--agent", AGENT, "--app", "run_queue.py",
           "--task", note, "--pid", str(pid), "--min-dedicated-mb", "3700", "--min-shared-mb", "3000"]
    if core_pid:
        cmd += ["--adopt-core", str(core_pid)]
    return cmd


def lease_note(manifest: str, tree: Path, sha: str) -> str:
    return f"{manifest} tree={tree}@{sha}"


def health_ready(health: dict | None, alive=lambda _pid: True) -> bool:
    """Ready is what `start_zethus.ps1` waits for: status ok, a known gpu, a live worker, the core connected."""
    if not isinstance(health, dict):
        return False
    core = health.get("native_core") or {}
    return (health.get("status") == "ok" and health.get("gpu") not in (None, "unknown")
            and bool(alive(int(health.get("worker_pid") or 0))) and core.get("connected") is True)


def read_receipt_numbers(receipt: dict) -> dict:
    """The judged figures the stop rules read: spill (worker and core views) and the peaks."""
    vram = receipt.get("vram") or {}
    core = receipt.get("core_vram") or {}
    guard = receipt.get("core_guard") or {}          # the core's judged excess over its own allowance
    spills = [vram.get("peak_shared_spill_mb"), vram.get("worker_peak_shared_spill_mb"),
              guard.get("max_judged_excess_mb")]
    worker_peaks = [vram.get("peak_dedicated_mb")]
    core_peaks = [core.get("peak_dedicated_mb")]
    # The peak rule reads the figure the judge reads: the WORKER's dedicated peak against the cap (run_generation_test.py
    # line 1144, Z-329). The core's own peak is recorded on the row but is judged by its excess over its allowance (the
    # spill above): a judged PASS read 20,900.1 MB on the core, 24 MB over the worker cap, and stopping on it would
    # contradict the receipt.
    return {"spill_mb": max([float(x) for x in spills if isinstance(x, (int, float))] or [0.0]),
            "peak_mb": max([float(x) for x in worker_peaks if isinstance(x, (int, float))] or [0.0]),
            "core_peak_mb": max([float(x) for x in core_peaks if isinstance(x, (int, float))] or [0.0])}


# -------------------------------------------------------------------------------------------------- effects
class Live:
    """The effects. Every external touch (process, file, clock, memory, HTTP) is a constructor argument."""

    def __init__(self, *, tree: Path, sha: str, port: int = 31100, pipe_base: str = "zethus-core",
                 backend: str = "hip", core_dir: Path | None = None, python: str = sys.executable,
                 popen=subprocess.Popen, run=subprocess.run, clock=time.time, sleep=time.sleep,
                 ram_available_mb=None, http_get=None, lock_reader=None, flag_exists=None, pid_alive=None,
                 log_dir: Path | None = None, wait_s: int = 180):
        self.tree, self.sha, self.port, self.pipe_base, self.backend = Path(tree), sha, port, pipe_base, backend
        # The tree's own core folder when it has one, else the main checkout's (run trees do not carry builds).
        own = self.tree / "Temp" / "cores" / "hip-main"
        self.core_dir = Path(core_dir) if core_dir else (own if own.is_dir() else ROOT / "Temp" / "cores" / "hip-main")
        self.leased = False
        self.python, self.popen, self.run_cmd, self.clock, self.sleep = python, popen, run, clock, sleep
        self.base = f"http://127.0.0.1:{port}"
        self.ram = ram_available_mb or _ram_available_mb
        self.http_get = http_get or _http_get
        self.pid_alive = pid_alive or _pid_alive
        self.lock_reader = lock_reader or _read_lock
        self.flag_exists = flag_exists or OWNER_FLAG.exists
        self.log_dir = Path(log_dir) if log_dir else ROOT / "Temp" / "runner_logs"
        self.wait_s = wait_s
        self.manifest_name = ""
        self.core_pid = 0
        self.gateway = None
        self.child = None
        self.child_job: dict | None = None
        self.child_started = 0.0
        self.results: list[dict] = []
        self.skipped: list[dict] = []
        self.pending_failure: str | None = None
        self.last_numbers = {"spill_mb": 0.0, "peak_mb": 0.0, "core_peak_mb": 0.0}
        self.recycles: list[str] = []
        self.last_ram_mb: float | None = None

    # ---- the stack
    def check_tree(self) -> str:
        if not self.tree.is_dir():
            raise SystemExit(f"run_queue: the tree {self.tree} does not exist")
        out = self.run_cmd(["git", "-C", str(self.tree), "rev-parse", "HEAD"], capture_output=True, text=True)
        head = (getattr(out, "stdout", "") or "").strip()
        if self.sha and not head.startswith(self.sha):
            raise SystemExit(f"run_queue: the tree {self.tree} is at {head[:12] or 'unknown'}, not the pinned {self.sha[:12]}; "
                             "the window runs one SHA (plan section 6, rule 3)")
        self.sha = head or self.sha
        return self.sha

    def start_stack(self, manifest: dict) -> None:
        self.manifest_name = str(manifest.get("manifest") or "window")
        self.check_tree()
        exe = self.core_dir / "zethus-core.exe"
        for needed in (exe, self.core_dir / f"zethus_backend_{self.backend}.dll",
                       self.tree / "backend" / "run-backend.bat"):
            if not needed.is_file():
                raise SystemExit(f"run_queue: {needed} is missing; the tree or the core folder is not a complete build")
        fresh = self.run_cmd([self.python, str(HERE / "core_freshness.py"), str(exe)], capture_output=True, text=True)
        if getattr(fresh, "returncode", 0) == 1:
            raise SystemExit(f"run_queue: the core at {exe} is stale: {(getattr(fresh, 'stdout', '') or '').strip()[:200]}")
        env = dict(os.environ, ZETHUS_GPU_LEASE_HELD="1")        # the core's start only; never the gateway's
        started = self.run_cmd(core_command(self.tree, pipe_base=self.pipe_base, backend=self.backend,
                                            core_exe=exe, plugin_dir=self.core_dir),
                               capture_output=True, text=True, env=env)
        if getattr(started, "returncode", 0) != 0:
            raise SystemExit(f"run_queue: the core did not start: {(getattr(started, 'stdout', '') or '')[-300:]}")
        self.core_pid = self._core_pid()
        # The lease is taken the moment the core answers and before the gateway starts: the same order
        # `start_zethus.ps1` keeps, with this runner's agent name instead of the owner's.
        self.take_lease(AGENT)
        env = dict(os.environ, ZETHUS_PORT=str(self.port), ZETHUS_CORE_PIPE_BASE=self.pipe_base)
        env.pop("ZETHUS_GPU_LEASE_HELD", None)
        self.gateway = self.popen([str(self.tree / "backend" / "run-backend.bat")], cwd=str(self.tree / "backend"), env=env)
        self._wait_ready()

    def _core_pid(self) -> int:
        registry = self.tree / "Temp" / "native_core" / f"{self.pipe_base}.pid.json"
        try:
            return int(json.loads(registry.read_text(encoding="utf-8")).get("pid") or 0)
        except (OSError, ValueError):
            return 0

    def _wait_ready(self) -> None:
        deadline = self.clock() + self.wait_s
        last = "no answer yet"
        while self.clock() < deadline:
            if self.gateway is not None and self.gateway.poll() is not None:
                raise SystemExit(f"run_queue: the gateway exited with code {self.gateway.poll()} before it was healthy")
            try:
                health = self.http_get(f"{self.base}/api/v1/system/health")
                if health_ready(health, self.pid_alive):
                    return
                last = f"status {health.get('status')}, core connected {(health.get('native_core') or {}).get('connected')}"
            except Exception as exc:                          # noqa: BLE001 - the loop's own retry
                last = str(exc)[:120]
            self.sleep(2.0)
        raise SystemExit(f"run_queue: the gateway is not healthy with the core connected after {self.wait_s} s ({last})")

    def stop_stack(self) -> None:
        if self.gateway is not None and self.gateway.poll() is None:
            self.run_cmd(["taskkill.exe", "/PID", str(self.gateway.pid), "/T", "/F"], capture_output=True, text=True)
        self.gateway = None
        if self.core_pid:
            self.run_cmd(stop_core_command(self.tree, pipe_base=self.pipe_base), capture_output=True, text=True)
        self.core_pid = 0

    def recycle(self, why: str) -> None:
        self.recycles.append(why)
        self.stop_stack()
        self.release_lease()          # a core cannot start under a held lease; start_stack takes it again
        self.start_stack({"manifest": self.manifest_name})

    # ---- the lease
    def take_lease(self, _agent: str) -> None:
        if self.leased:                                  # `start_stack` took it between the core and the gateway
            return
        note = lease_note(self.manifest_name, self.tree, self.sha[:12])
        out = self.run_cmd(lease_command(note=note, core_pid=self.core_pid, pid=os.getpid(), python=self.python),
                           capture_output=True, text=True)
        if getattr(out, "returncode", 0) != 0:
            self.stop_stack()
            raise SystemExit("run_queue: the lease was refused: " + " ".join((getattr(out, "stdout", "") or "").split())[:300])
        self.leased = True

    def release_lease(self) -> None:
        if not self.leased:
            return
        self.leased = False
        self.run_cmd([self.python, str(HERE / "gpu_lease.py"), "release", "--agent", AGENT], capture_output=True, text=True)

    # ---- one job
    def submit(self, request: dict, job: dict | None = None) -> str:
        job = job or {"id": "job", "request": request}
        argv, why = generation_argv(job, base=self.base, manifest=self.manifest_name, python=self.python, tree=self.tree)
        if argv is None:
            self.skipped.append({"id": job["id"], "reason": why})
            self.child, self.child_job = None, job
            return f"skipped:{job['id']}"
        bar = float(job.get("host_ram_available_before_mb_at_least") or 0)
        have = self.ram()
        if bar and have < bar:
            self.recycle(f"{job['id']}: {have:.0f} MB available is under the {bar:.0f} MB bar")
        self.log_dir.mkdir(parents=True, exist_ok=True)
        log = open(self.log_dir / f"{self.manifest_name}_{job['id']}.log", "w", encoding="utf-8")
        self.child_job, self.child_started = job, self.clock()
        self.child = self.popen(argv, stdout=log, stderr=subprocess.STDOUT, cwd=str(self.tree), text=True)
        self.child_log = log
        return f"proc:{self.child.pid}"

    def poll(self, handle: str) -> bool:
        if handle.startswith("skipped:"):
            self.results.append({"id": self.child_job["id"], "status": "skipped_by_hand",
                                 "reason": self.skipped[-1]["reason"]})
            return True
        code = self.child.poll()
        if code is None:
            return False
        self.child_log.close()
        text = (self.log_dir / f"{self.manifest_name}_{self.child_job['id']}.log").read_text(encoding="utf-8", errors="replace")
        receipt_path = (RECEIPT_LINE.findall(text) or [""])[-1]
        verdict = (VERDICT_LINE.findall(text) or ["NONE"])[-1]
        row = {"id": self.child_job["id"], "exit": code, "verdict": verdict, "receipt": receipt_path,
               "wall_s": round(self.clock() - self.child_started, 1), "recycles": list(self.recycles)}
        self.recycles = []
        if receipt_path and Path(receipt_path).is_file():
            try:
                self.last_numbers = read_receipt_numbers(json.loads(Path(receipt_path).read_text(encoding="utf-8")))
                row.update(self.last_numbers)
            except (OSError, ValueError):
                pass
        self.results.append(row)
        if code != 0 or verdict != "PASS":
            self.pending_failure = f"{row['id']} read {verdict} (exit {code}); receipt {receipt_path or 'none'}"
        return True

    def abort_child(self) -> None:
        """A stop rule or a yield ended the window mid-job: end our own child by PID, then cancel on the gateway."""
        if self.child is not None and self.child.poll() is None:
            self.run_cmd(["taskkill.exe", "/PID", str(self.child.pid), "/T", "/F"], capture_output=True, text=True)
        log = getattr(self, "child_log", None)
        if log is not None and not log.closed:
            log.close()

    # ---- what the pure rules read
    def state_of(self, state):
        lock = self.lock_reader() or {}
        holder = str(lock.get("agent") or "")
        state.lease_holder = "" if holder == AGENT else holder
        state.owner_flag = bool(self.flag_exists())
        state.judged_spill_mb = max(state.judged_spill_mb, self.last_numbers["spill_mb"])
        state.peak_dedicated_mb = max(state.peak_dedicated_mb, self.last_numbers["peak_mb"])
        self.last_ram_mb = self.ram()
        state.host_ram_available_mb = self.last_ram_mb
        if self.pending_failure:
            state.failures.append(self.pending_failure)
            self.pending_failure = None
        state.results = list(self.results)
        return state

    # ---- the end
    def finish(self, receipt: dict) -> dict:
        self.abort_child()
        try:
            self.release_lease()
        finally:
            self.stop_stack()
        receipt["tree"] = f"{self.tree}@{self.sha}"
        receipt["skipped_by_hand"] = list(self.skipped)
        receipt["unwired_rules"] = list(UNWIRED)
        return receipt


# ------------------------------------------------------------------------------------------ real touches
def _ram_available_mb() -> float:
    import psutil
    return psutil.virtual_memory().available / MB


def _pid_alive(pid: int) -> bool:
    import psutil
    return pid > 0 and psutil.pid_exists(pid)


def _http_get(url: str) -> dict:
    import urllib.request
    with urllib.request.urlopen(url, timeout=5) as response:
        return json.loads(response.read().decode("utf-8"))


def _read_lock() -> dict | None:
    try:
        return json.loads(LOCK_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None

#!/usr/bin/env python3
"""Runs one device test binary of the native build on an NVIDIA card, under a lane lock, and writes a receipt.

This is the Linux/NVIDIA counterpart of native/tools/run_gpu_gemm_check.ps1. That script is Windows and HIP:
it leans on the Windows GPU perf counters and on tools/ops/gpu_lease.py, which reads them. Nothing here uses
either. What it keeps from the original is the discipline:

  1. One process on the card at a time. A flock on Temp/gpu_nvidia.lock is the lane's lease; the kernel drops
     it when the holder dies, so a crash leaves no stale lock and a live one is never taken over.
  2. It refuses, runs nothing and writes no run receipt (exit 3) when the lock is held, when any compute
     process other than the ones named with --allow-proc is on the card, or when less than --min-free-mib of
     device memory is free. The desktop's own graphics processes are not compute processes and are never a
     reason to refuse; the free-memory figure already accounts for what they hold.
  3. The test binary gets ZETHUS_GPU_LEASE_HELD=1 only as a child of this process, so it cannot be set by
     accident for a manual run. The child runs in a memory-capped systemd scope with swap off and at
     oom_score_adj 1000, so that if anything ever outgrows its cap the kernel takes this process, not the
     desktop or the editor. No cap mechanism available = refuse, unless --no-memory-cap says otherwise.
  4. The card is selected by index and pinned with CUDA_VISIBLE_DEVICES; the AMD card is made invisible to
     anything the child might load (HIP_VISIBLE_DEVICES / ROCR_VISIBLE_DEVICES = -1). The script signals only
     the child it started and the two nvidia-smi samplers it started, never another process.
  5. The card's memory is sampled for the whole run (board used/free every --sample-ms, the child's own
     figure beside it) and the receipt records the baseline, the peak and when it happened. A run that
     is quick enough to fall between two samples says so through the sample count, not through a clean peak.
  6. The receipt in outputs/receipts/ names the run that really took place: the commit and whether the tree was
     dirty, the sha256 of the test binary and of the plugin, the device and driver, the verdict and the counts.
     Receipts are never deleted.

Qualification states (docs/NATIVE_BACKEND_ARCHITECTURE_PLAN.md section 2.3) are not decided here. The receipt
says what ran and what passed; the state it earns is written by whoever reads it, and only for the exact device,
driver, toolkit and binary the receipt names.

Shared GPU memory (AGENTS.md rule 4) is a Windows WDDM notion: there is no shared segment to read on Linux with
NVIDIA. What the rule protects, allocations paged into host RAM over PCIe, can only happen here through managed
(unified) memory, mapped or pinned host memory used as a device buffer. The receipt carries a scan of the plugin
sources for those calls (cudaMallocManaged, cudaHostAlloc, cudaMallocHost, cudaHostRegister, cuMemAllocManaged)
so that "none" is a finding and not an assumption.

Exit codes: 0 all selected device tests passed; 1 a test failed or timed out; 2 setup problem;
3 the card was not free and nothing ran; 77 every selected test skipped.

    python native/tools/run_gpu_check.py --status-only
    python native/tools/run_gpu_check.py --dry-run-with mock_backend_test
    python native/tools/run_gpu_check.py --test cuda_gpu_test --allow-proc moonlight
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LOCK_PATH = REPO / "Temp" / "gpu_nvidia.lock"
RECEIPTS = REPO / "outputs" / "receipts"
RUNS = REPO / "Temp" / "gpu_check"

EXIT_OK, EXIT_FAIL, EXIT_SETUP, EXIT_NOT_FREE, EXIT_SKIPPED = 0, 1, 2, 3, 77

# Calls that put a device buffer, or what stands in for one, somewhere other than dedicated device memory.
HOST_PAGED_CALLS = ("cudaMallocManaged", "cudaHostAlloc", "cudaMallocHost", "cudaHostRegister", "cuMemAllocManaged",
                    "cuMemHostAlloc", "cuMemAllocHost")
PLUGIN_SOURCE_GLOBS = ("native/backends/cuda", "backend/app/kernels/src")


def say(message: str) -> None:
    print(message, flush=True)


def run_text(cmd: list[str], timeout: float = 30.0) -> tuple[int, str]:
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return done.returncode, (done.stdout or "") + (done.stderr or "")
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 127, f"{type(exc).__name__}: {exc}"


def sha256_of(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git(*args: str) -> str:
    code, out = run_text(["git", "-C", str(REPO), *args])
    return out.strip() if code == 0 else ""


# ---------------------------------------------------------------------------------------------- the card

GPU_FIELDS = "index,name,uuid,compute_cap,memory.total,memory.used,memory.free,driver_version,pcie.link.gen.current,pcie.link.width.current"


def query_gpus() -> list[dict]:
    code, out = run_text(["nvidia-smi", f"--query-gpu={GPU_FIELDS}", "--format=csv,noheader,nounits"])
    if code != 0:
        raise RuntimeError(f"nvidia-smi failed ({code}): {out.strip()[:300]}")
    rows = []
    for line in out.strip().splitlines():
        cells = [c.strip() for c in line.split(",")]
        if len(cells) != len(GPU_FIELDS.split(",")):
            continue
        rows.append(dict(zip(GPU_FIELDS.split(","), cells)))
    return rows


def query_compute_apps(index: str) -> list[dict]:
    """Compute contexts on one card (nvidia-smi lists type C and C+G; pure graphics clients are not listed)."""
    code, out = run_text(["nvidia-smi", "-i", index, "--query-compute-apps=pid,process_name,used_memory",
                          "--format=csv,noheader,nounits"])
    if code != 0:
        raise RuntimeError(f"nvidia-smi --query-compute-apps failed ({code}): {out.strip()[:300]}")
    apps = []
    for line in out.strip().splitlines():
        cells = [c.strip() for c in line.split(",")]
        if len(cells) < 3 or not cells[0].isdigit():
            continue
        used = int(cells[-1]) if cells[-1].isdigit() else None
        apps.append({"pid": int(cells[0]), "name": ",".join(cells[1:-1]), "used_mib": used})
    return apps


def basename_of(name: str) -> str:
    """The program's file name. nvidia-smi gives a desktop app's whole command line as its name ('obsidian --gpu-preferences=...'), and the
    allow list is by program, so the options are cut off first (an Electron app never matched its own entry before)."""
    return Path(name.strip().split(" --", 1)[0].strip()).name


class Sampler:
    """Two streaming nvidia-smi processes (board memory, per-process memory); stopped by terminating those two."""

    def __init__(self, index: str, interval_ms: int, timeline: Path):
        self.index, self.interval_ms, self.timeline = index, interval_ms, timeline
        self.board: list[tuple[float, int, int]] = []  # (monotonic, used_mib, free_mib)
        self.procs: list[tuple[float, int, int]] = []  # (monotonic, pid, used_mib)
        self._children: list[subprocess.Popen] = []
        self._threads: list[threading.Thread] = []
        self._file = None

    def start(self) -> None:
        self._file = self.timeline.open("w", encoding="utf-8")
        self._file.write("kind,monotonic_s,a,b,c\n")
        board = subprocess.Popen(
            ["nvidia-smi", "-i", self.index, "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits",
             "-lms", str(self.interval_ms)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        procs = subprocess.Popen(
            ["nvidia-smi", "-i", self.index, "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits",
             "-lms", str(max(self.interval_ms, 200))], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        self._children = [board, procs]
        for child, handler in ((board, self._on_board), (procs, self._on_proc)):
            thread = threading.Thread(target=self._pump, args=(child, handler), daemon=True)
            thread.start()
            self._threads.append(thread)

    def _pump(self, child: subprocess.Popen, handler) -> None:
        assert child.stdout is not None
        for line in child.stdout:
            handler(time.monotonic(), line.strip())

    def _on_board(self, now: float, line: str) -> None:
        cells = [c.strip() for c in line.split(",")]
        if len(cells) == 2 and all(c.isdigit() for c in cells):
            self.board.append((now, int(cells[0]), int(cells[1])))
            self._file.write(f"board,{now:.3f},{cells[0]},{cells[1]},\n")

    def _on_proc(self, now: float, line: str) -> None:
        cells = [c.strip() for c in line.split(",")]
        if len(cells) == 2 and cells[0].isdigit() and cells[1].isdigit():
            self.procs.append((now, int(cells[0]), int(cells[1])))
            self._file.write(f"proc,{now:.3f},{cells[0]},{cells[1]},\n")

    def stop(self) -> None:
        for child in self._children:
            if child.poll() is None:
                child.terminate()
        for child in self._children:
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
        for thread in self._threads:
            thread.join(timeout=2)
        if self._file:
            self._file.flush()
            self._file.close()


# --------------------------------------------------------------------------------------------- the lease

def take_lock(agent: str, task: str):
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    handle = LOCK_PATH.open("a+")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.seek(0)
        holder = handle.read().strip()
        handle.close()
        return None, holder or "(holder did not record itself)"
    handle.seek(0)
    handle.truncate()
    handle.write(json.dumps({"agent": agent, "task": task, "pid": os.getpid(),
                             "started": datetime.now().astimezone().isoformat(timespec="seconds")}))
    handle.flush()
    return handle, ""


def memory_cap_prefix(mem: str, allow_uncapped: bool) -> list[str]:
    have = shutil.which("systemd-run") and shutil.which("choom")
    if have:
        code, _ = run_text(["systemd-run", "--user", "--scope", "-q", "-p", f"MemoryMax={mem}", "-p", "MemorySwapMax=0",
                            "--", "true"], timeout=20)
        if code == 0:
            return ["systemd-run", "--user", "--scope", "-q", "-p", f"MemoryMax={mem}", "-p", "MemorySwapMax=0",
                    "--", "choom", "-n", "1000", "--", "nice", "-n", "5"]
    if allow_uncapped:
        return ["nice", "-n", "5"]
    raise RuntimeError("no way to cap the child's memory here (needs systemd --user scopes and choom); "
                       "pass --no-memory-cap to run without one")


def scan_host_paged_calls() -> dict:
    hits = []
    for rel in PLUGIN_SOURCE_GLOBS:
        base = REPO / rel
        files = [base] if base.is_file() else sorted(base.rglob("*")) if base.exists() else []
        for path in files:
            if not path.is_file() or path.suffix not in {".cpp", ".cu", ".cuh", ".hpp", ".h", ".c"}:
                continue
            if "stub" in path.parts or "hip" in path.name.lower() or "rocblas" in path.name.lower():
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            for call in HOST_PAGED_CALLS:
                if re.search(rf"\b{call}\b", text):
                    hits.append(f"{path.relative_to(REPO).as_posix()}: {call}")
    return {"calls_searched": list(HOST_PAGED_CALLS), "scope": list(PLUGIN_SOURCE_GLOBS), "found": hits}


# ------------------------------------------------------------------------------------------------ main

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--preset", default="linux-gcc-cuda-release")
    ap.add_argument("--test", default="cuda_gpu_test", help="device test binary (a CTest target of the preset)")
    ap.add_argument("--filter", default="", help="substring of suite.name forwarded to the test binary")
    ap.add_argument("--agent", default="Agent-Nvidia-TP1")
    ap.add_argument("--task", default="nv-tp1")
    ap.add_argument("--device", default="0", help="nvidia-smi index of the card (default 0)")
    ap.add_argument("--timeout-min", type=float, default=15.0)
    ap.add_argument("--mem-cap", default="8G", help="host memory cap of the child (systemd MemoryMax)")
    ap.add_argument("--no-memory-cap", action="store_true")
    ap.add_argument("--min-free-mib", type=int, default=2048, help="refuse unless this much device memory is free")
    ap.add_argument("--allow-proc", action="append", default=[],
                    help="process basename allowed to hold a compute context on the card (repeatable)")
    ap.add_argument("--sample-ms", type=int, default=100)
    ap.add_argument("--status-only", action="store_true", help="print the card's state and exit (0 free, 3 not free)")
    ap.add_argument("--dry-run-with", default="", help="test the script: run this HOST-only binary, no card, no lock")
    args = ap.parse_args()

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    build_dir = REPO / "Temp" / "build" / args.preset
    bin_dir = build_dir / "bin"
    dry = bool(args.dry_run_with)
    test_name = args.dry_run_with or args.test
    binary = bin_dir / test_name

    # ---- the card
    try:
        gpus = query_gpus()
    except RuntimeError as exc:
        say(f"SETUP: {exc}")
        return EXIT_SETUP
    card = next((g for g in gpus if g["index"] == args.device), None)
    if card is None:
        say(f"SETUP: no card with index {args.device}; nvidia-smi lists {[g['index'] + ':' + g['name'] for g in gpus]}")
        return EXIT_SETUP
    apps = query_compute_apps(args.device)
    foreign = [a for a in apps if basename_of(a["name"]) not in set(args.allow_proc)]
    free_mib = int(card["memory.free"])
    used_mib = int(card["memory.used"])
    say(f"card {card['index']}: {card['name']} cc {card['compute_cap']} driver {card['driver_version']}, "
        f"{used_mib} MiB used by the desktop and others, {free_mib} of {card['memory.total']} MiB free")
    held = ", ".join("%d %s %s MiB" % (a["pid"], basename_of(a["name"]), a["used_mib"]) for a in apps) or "none"
    say("compute contexts on it: %s; allowed: %s" % (held, ", ".join(args.allow_proc) or "none"))

    problems = []
    if foreign:
        problems.append("a foreign compute process holds a context on the card: " +
                        ", ".join(f"{a['pid']} {basename_of(a['name'])}" for a in foreign))
    if free_mib < args.min_free_mib:
        problems.append(f"{free_mib} MiB free is below the {args.min_free_mib} MiB this run requires")
    if args.status_only:
        say("STATUS: " + ("NOT FREE: " + "; ".join(problems) if problems else "FREE"))
        return EXIT_NOT_FREE if problems else EXIT_OK
    if problems and not dry:
        say("REFUSED, nothing ran: " + "; ".join(problems))
        return EXIT_NOT_FREE

    if not binary.is_file():
        say(f"SETUP: {binary} does not exist; build it first (cmake --build --preset {args.preset} --target {test_name})")
        return EXIT_SETUP
    try:
        prefix = memory_cap_prefix(args.mem_cap, args.no_memory_cap)
    except RuntimeError as exc:
        say(f"SETUP: {exc}")
        return EXIT_SETUP

    # ---- the lease
    lock = None
    if not dry:
        lock, holder = take_lock(args.agent, args.task)
        if lock is None:
            say(f"REFUSED, nothing ran: the lane lock {LOCK_PATH} is held: {holder}")
            return EXIT_NOT_FREE

    run_dir = (RUNS if not dry else REPO / "Temp" / "gpu_check_dryrun") / stamp
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / f"{test_name}.log"
    cmd = prefix + [str(binary)] + ([args.filter] if args.filter else [])
    env = dict(os.environ)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = args.device
    env["HIP_VISIBLE_DEVICES"] = "-1"
    env["ROCR_VISIBLE_DEVICES"] = "-1"
    env.pop("ZETHUS_BACKEND_NO_CONVENTIONAL_DIRS", None)
    if dry:
        env.pop("ZETHUS_GPU_LEASE_HELD", None)
    else:
        env["ZETHUS_GPU_LEASE_HELD"] = "1"

    sampler = Sampler(args.device, args.sample_ms, run_dir / "gpu_memory_timeline.csv")
    sampler.start()
    time.sleep(max(0.5, 3 * args.sample_ms / 1000.0))  # a few samples of the card before the child exists
    baseline = sampler.board[-1][1] if sampler.board else used_mib

    say(f"running {' '.join(cmd[len(prefix):])}  (lease {'NOT taken: dry run' if dry else 'held'}, cap {args.mem_cap}, "
        f"timeout {args.timeout_min:g} min)")
    started_mono, started_wall = time.monotonic(), datetime.now().astimezone()
    timed_out = False
    with log_path.open("w", encoding="utf-8") as log:
        child = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=str(bin_dir),
                                 start_new_session=True)
        try:
            exit_code = child.wait(timeout=args.timeout_min * 60)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(child.pid, signal.SIGKILL)  # only the group of the child this script started
            except ProcessLookupError:
                pass
            exit_code = child.wait()
    duration = time.monotonic() - started_mono
    time.sleep(max(0.3, 2 * args.sample_ms / 1000.0))  # let the card settle into the sampler
    ended_mono = time.monotonic()
    after_apps = query_compute_apps(args.device)
    sampler.stop()
    after_card = next((g for g in query_gpus() if g["index"] == args.device), card)
    if lock is not None:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()

    # ---- read the run
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    summary = re.search(r"(\d+) tests? run, (\d+) failed, (\d+) skipped", log_text)
    run_n, failed_n, skipped_n = (int(x) for x in summary.groups()) if summary else (0, 0, 0)
    window = [s for s in sampler.board if started_mono - 0.05 <= s[0] <= ended_mono]
    peak = max(window, key=lambda s: s[1]) if window else None
    child_samples = [p for p in sampler.procs if p[1] == child.pid and started_mono <= p[0] <= ended_mono]
    child_peak = max((p[2] for p in child_samples), default=None)

    if timed_out:
        verdict = "TIMEOUT"
    elif exit_code == 77 or (run_n and skipped_n == run_n):
        verdict = "SKIPPED"
    elif exit_code == 0 and failed_n == 0 and run_n > 0:
        verdict = "PASS"
    else:
        verdict = "FAIL"
    if dry:
        verdict = "DRYRUN-" + verdict

    receipt = {
        "schema": "zethus.gpu-check/1",
        "stamp": stamp,
        "agent": args.agent,
        "task": args.task,
        "verdict": verdict,
        "dry_run": dry,
        "what_ran": {"test": test_name, "filter": args.filter or None, "command": cmd[len(prefix):],
                     "exit_code": exit_code, "timed_out": timed_out, "tests_run": run_n, "failed": failed_n,
                     "skipped": skipped_n, "duration_s": round(duration, 3),
                     "started": started_wall.isoformat(timespec="seconds")},
        "code": {"commit": git("rev-parse", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
                 "tree_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
                 "test_binary_sha256": sha256_of(binary),
                 "cuda_plugin_sha256": sha256_of(bin_dir / "libzethus_backend_cuda.so")},
        "device": {"index": card["index"], "name": card["name"], "uuid": card["uuid"],
                   "compute_capability": card["compute_cap"], "memory_total_mib": int(card["memory.total"]),
                   "driver": card["driver_version"],
                   "pcie": f"gen{card['pcie.link.gen.current']} x{card['pcie.link.width.current']}"},
        "toolchain": {"cuda_toolkit": " | ".join(run_text(["/usr/local/cuda/bin/nvcc", "--version"])[1].strip().splitlines()[-2:]),
                      "host": platform.platform(), "python": platform.python_version()},
        "preconditions": {"free_mib_before": free_mib, "used_mib_before": used_mib,
                          "compute_contexts_before": apps, "allowed_processes": args.allow_proc,
                          "min_free_mib": args.min_free_mib, "memory_cap": None if args.no_memory_cap else args.mem_cap,
                          "visible": {"CUDA_VISIBLE_DEVICES": args.device, "HIP_VISIBLE_DEVICES": "-1",
                                      "ROCR_VISIBLE_DEVICES": "-1"}},
        "memory": {"board_used_baseline_mib": baseline,
                   "board_used_peak_mib": peak[1] if peak else None,
                   "board_peak_over_baseline_mib": (peak[1] - baseline) if peak else None,
                   "board_free_min_mib": min((s[2] for s in window), default=None),
                   "peak_at_s_after_start": round(peak[0] - started_mono, 3) if peak else None,
                   "board_samples_during_run": len(window), "sample_interval_ms": args.sample_ms,
                   "child_process_peak_mib": child_peak, "child_samples": len(child_samples),
                   "board_used_after_mib": int(after_card["memory.used"]),
                   "compute_contexts_after": after_apps,
                   "host_paged_allocation_scan": scan_host_paged_calls()},
        "log": {"path": str(log_path.relative_to(REPO)),
                "timeline": str((run_dir / "gpu_memory_timeline.csv").relative_to(REPO)),
                "tail": log_text.strip().splitlines()[-12:]},
    }
    out_dir = RECEIPTS if not dry else run_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = out_dir / f"{stamp}_nvtp1_{test_name}_{verdict.lower()}.json"
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    say(f"verdict {verdict}: {run_n} run, {failed_n} failed, {skipped_n} skipped in {duration:.2f} s; "
        f"board peak {receipt['memory']['board_used_peak_mib']} MiB over a baseline of {baseline} "
        f"(+{receipt['memory']['board_peak_over_baseline_mib']}), child peak {child_peak} MiB, "
        f"{len(window)} board samples")
    say(f"receipt {receipt_path.relative_to(REPO)}")
    say(f"log     {log_path.relative_to(REPO)}")
    if verdict.endswith("PASS"):
        return EXIT_OK
    if verdict.endswith("SKIPPED"):
        return EXIT_SKIPPED
    return EXIT_FAIL


if __name__ == "__main__":
    sys.exit(main())

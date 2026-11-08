#!/usr/bin/env python3
"""The first gateway session of a Linux cell: the product's own gateway, its worker's text pre-stage and the native core, on the one card (NVIDIA CUDA, or AMD HIP).

This is the POSIX counterpart of cell_session.ps1 for the cell the native plan calls linux+sm120+single (an NVIDIA Blackwell consumer card,
compute capability 12.0: the RTX 5070 Ti is the one this was written on) and, with the baseline's backend "hip", for linux+gfx1201 (the Radeon RX 9070 XT, RDNA 4: the
vendor table VENDORS picks the plugin, the lane's runner and admission, the build preset and what the board poll reads). It does what the qualification ladder asks of a hybrid route before
the route may be switched on: the same jobs the core's own harness runs, through the gateway, with the product's text pre-stage, held against
the direct-drive reference and against each other. linux_cell_check.py judges what this records; this file judges nothing and promotes nothing.

What it runs (the plan is the baseline's, tools/baselines/ltx25_distilled_sm120.json; every job is the frozen request of its workload):

    c1  to completion          the first job of a cold gateway: the worker's own text pre-stage encodes (a text-cache miss)
    c2  to completion          the text-cache hit: it stages the bytes an encode made
    c3  to completion          the long workload: the largest clip the route will claim
    c4  cancelled at denoise:3 the sub-250 ms cancel, on the core
    c5  to completion          the core still serves after a cancel

The H3 baseline (tools/baselines/h3_fasth3_omni_sm120.json) has three jobs: c1 to completion, c2 cancelled at denoise:3, c3 to completion. A baseline
names the judge that reads its record ("judge": linux_cell_check.py when it says nothing, linux_h3_check.py for H3), and an H3 plan session asks the
gateway to keep each job's staging directory (ZETHUS_KEEP_H3_STAGING, recorded as keep_staging) because the output latents the judge measures sit in it.

A baseline also declares the LTX text route ("text_route"): version 3 (tools/baselines/ltx25_distilled_sm120_v3_coretext.json) is "core", the Gemma 4 text encoder
inside zethus-core (IPC 1.4, capability text.gemma4): c1 and c2 both encode (the core keeps no text between jobs), the job carries no worker component, and the
judge expects execution_mode native. A "core" baseline starts the stack WITHOUT ZETHUS_GEMMA_CORE, so that the product's own default decides (the core's stage once
its claim for text.gemma4 reaches the route's minimum: the committed claim native/qualification/stages/text_gemma4_cuda.json, which the session's claims directory
carries beside the families' claims); every other
plan baseline is the worker's route and its stack starts with ZETHUS_GEMMA_CORE=0, whatever the environment the session was started in. The record names the route
it ran (legs.text_route).

What it starts: zethus-core serve --backend <the baseline's>, and the gateway (uvicorn app.main:app, whose worker is its own child), each in its own process
group, under the lane's GPU lease (CUDA: the same flock as native/tools/run_gpu_check.py; HIP: native/tools/run_gpu_check_amd.py's own admission, which needs the
owner's release Temp/GO_9070 and reads the card from sysfs and amdgpu's fdinfo only: one process on the card at a time, refused when another process has it open
or too little device memory is free), inside a memory-capped systemd scope, with the other vendor's card invisible. Only those two groups are ever signalled, and
only at the end of the session. On HIP a board poll also reads, every half second, the VRAM, GTT and evicted VRAM of each process of the session (the spill
figure of the AMD cell, held at 0.0 by the judge), and the gateway's own interpreter is the one with the ROCm torch (--python).

The route and the claim are SESSION-LOCAL unless --use-repo-tables is given: the gateway reads a copy of backend/app/engine/ipc/native_routes.json that
differs from the repository's in the (family, cell) entry and in nothing else, and the core reads a copy of native/qualification/ that adds the
family's claim for this backend. Nothing under the repository changes; the copies live in the session directory. After the promotion the
same session is run with --use-repo-tables, which proves the committed entry and the committed claim.

    python native/tools/gateway_session/linux_cell_session.py [--plan ...] [--reference short=RECEIPT long=RECEIPT] [--cite RECEIPT ...]

Needs the gateway's own Python (the one with torch, transformers 4.56.2 and websockets): run it with that interpreter, or pass --python.
The record is Temp/linux_cell/<stamp>/legs.json; the verdict is the baseline's judge's (linux_cell_check.py or linux_h3_check.py), which this runs last
unless --no-judge is given.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import importlib.util
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
LEGS_SCHEMA = "zethus.linux_cell_legs/1"
DEFAULT_BASELINE = REPO / "tools" / "baselines" / "ltx25_distilled_sm120_v2.json"   # v1 stays: its receipts judge against it
ROUTES_FILE = REPO / "backend" / "app" / "engine" / "ipc" / "native_routes.json"
CLAIMS_DIR = REPO / "native" / "qualification"
SESSIONS = REPO / "Temp" / "linux_cell"
FINAL_EVENTS = ("job_completed", "job_failed", "job_cancelled", "job_rejected")


# What differs between the two backends this driver runs, keyed by the baseline's "backend": the plugin file, the key the record hashes it under, the build
# preset, the lane's runner (whose lease, card checks, memory cap and sampler this driver borrows) and the defaults of the lane. Everything else is shared.
VENDORS = {
    "cuda": {"name": "cuda", "label": "CUDA", "plugin": "libzethus_backend_cuda.so", "plugin_key": "cuda_plugin_sha256", "preset": "linux-gcc-cuda-release",
             "runner": "run_gpu_check.py", "agent": "Agent-Nvidia-TP1", "allow_proc": ["moonlight"]},
    "hip": {"name": "hip", "label": "HIP", "plugin": "libzethus_backend_hip.so", "plugin_key": "hip_plugin_sha256", "preset": "linux-gcc-hip-release",
            "runner": "run_gpu_check_amd.py", "agent": "Agent-Amd-TP1", "allow_proc": ["gnome-shell", "cursor"]},
}


def load_runner(runner_file: str = "run_gpu_check.py"):
    """The lane's runner (native/tools/run_gpu_check.py, or run_gpu_check_amd.py for the 9070 XT) as a module: the lease, the card checks, the memory cap and
    the sampler are that script's, not copies."""
    spec = importlib.util.spec_from_file_location(Path(runner_file).stem, REPO / "native" / "tools" / runner_file)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module      # the AMD runner's dataclasses look their own module up
    spec.loader.exec_module(module)
    return module


def sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def run_text(cmd: list[str], timeout: float = 60.0, cwd: Path | None = None) -> tuple[int, str]:
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=str(cwd) if cwd else None)
        return done.returncode, (done.stdout or "") + (done.stderr or "")
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 127, f"{type(exc).__name__}: {exc}"


def git(*args: str) -> str:
    code, out = run_text(["git", "-C", str(REPO), *args])
    return out.strip() if code == 0 else ""


def probe_clip(path: Path) -> dict:
    """ffprobe's reading of the file's streams and a full decode of it: the clip is judged as a file, not only by what the result says about it."""
    out: dict = {}
    code, text = run_text(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,codec_name,width,height,nb_frames,sample_rate,channels,duration",
                           "-of", "json", str(path)], timeout=60)
    try:
        out["streams"] = json.loads(text)["streams"] if code == 0 else []
    except (ValueError, KeyError):
        out["streams"] = []
    if code != 0:
        out["probe_error"] = text.strip()[:300]
    code, text = run_text(["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-f", "null", "-"], timeout=120)
    out["decode_exit"], out["decode_stderr"] = code, text.strip()[:300]
    return out


def purge_text_cache(family: str) -> dict:
    """The worker's text pre-stage keeps its encodes on disk, under Temp/ipc_text_cache/<family>/<key>/, and they outlive the worker: a first
    job only encodes when that family's directory is empty. The session starts from an empty one so that c1 is the miss it is planned as, and
    records what it removed. Only this tree's own cache and only the plan's family; the entries are derived data, the next miss writes them again."""
    base = REPO / "Temp" / "ipc_text_cache" / family
    removed = []
    if base.is_dir():
        for entry in sorted(base.iterdir()):
            size = sum(f.stat().st_size for f in entry.rglob("*") if f.is_file()) if entry.is_dir() else entry.stat().st_size
            removed.append({"key": entry.name, "bytes": size})
        shutil.rmtree(base)
    return {"family_dir": base.relative_to(REPO).as_posix(), "purged": removed}


PICTURE_LATENT_FILES = ("first_frame_latent.safetensors", "last_frame_latent.safetensors")   # what the gateway's picture stage keeps in a cache entry (engine_bridge.py)


def is_picture_entry(entry: Path) -> bool:
    """A cache entry of the picture stage (the staged latents of a first or last frame) as against the text stage's: the picture stage keeps its entries in the text
    cache's own family directory, each under the key of the picture's role, bytes and size, and names its file after the role."""
    return entry.is_dir() and any((entry / name).is_file() for name in PICTURE_LATENT_FILES)


def text_cache_keys(family: str) -> list[str]:
    """The keys of the family's TEXT entries (the picture stage's entries share the directory and are picture_cache_entries')."""
    base = REPO / "Temp" / "ipc_text_cache" / family
    return sorted(entry.name for entry in base.iterdir() if not is_picture_entry(entry)) if base.is_dir() else []


def picture_cache_entries(family: str) -> list[dict]:
    """The picture stage's entries as they lie on disk: the key, and each staged file's size and digest, so that a judge can hold the latents a job says it staged
    against the file the cache kept."""
    base = REPO / "Temp" / "ipc_text_cache" / family
    entries = []
    if base.is_dir():
        for entry in sorted(base.iterdir()):
            if is_picture_entry(entry):
                files = {name: {"bytes": (entry / name).stat().st_size, "sha256": sha256_file(entry / name)} for name in PICTURE_LATENT_FILES if (entry / name).is_file()}
                entries.append({"key": entry.name, "files": files})
    return entries


def load_pictures(work: dict) -> dict:
    """The pictures a workload declares ("pictures": {"first": {...}, "last": {...}}, each a file of this repository and its digest): the request fields that carry
    them (image_b64 for the first frame, image_end_b64 for the last, as data URLs) and the record of what was sent. A file that is not the declared one is an error
    here, before anything starts."""
    fields: dict = {}
    record: dict = {}
    for role, field in (("first", "image_b64"), ("last", "image_end_b64")):
        declared = (work.get("pictures") or {}).get(role)
        if not declared:
            continue
        path = REPO / declared["file"]
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest != declared.get("sha256") or len(data) != declared.get("bytes"):
            raise RuntimeError(f"the {role} picture {declared['file']} is not the one the baseline declares (sha256 {digest[:12]}, {len(data)} bytes)")
        mime = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}.get(path.suffix.lower())
        if mime is None:
            raise RuntimeError(f"the {role} picture {declared['file']} is neither a png nor a jpeg")
        fields[field] = f"data:{mime};base64," + base64.b64encode(data).decode("ascii")
        record[role] = {"file": declared["file"], "sha256": digest, "bytes": len(data), "request_field": field, "data_url_chars": len(fields[field])}
    return {"fields": fields, "record": record}


PRODUCT_DEFAULT_ENV = ("ZETHUS_LTX_LINEAR", "ZETHUS_LTX_ATTENTION", "ZETHUS_FIRST_FRAME_CORE", "ZETHUS_LAST_FRAME_CORE", "ZETHUS_PICTURE_CORE")   # the opt-ins and switches a plan session never inherits


# What the CUDA plugin may do with host memory. On Linux a cudaMalloc that does not fit fails; nothing pages device memory into host RAM unless
# the plugin asks for managed memory. So the static claim worth judging is: no managed memory, no host memory the device can address in place
# (registered, mapped), and the one host allocation there is is a pinned staging ring that only cudaMemcpyAsync reads and writes.
HOST_MEMORY_FORBIDDEN = ("cudaMallocManaged", "cuMemAllocManaged", "cudaMemAdvise", "cuMemAdvise", "cudaMemPrefetchAsync", "cuMemPrefetchAsync",
                         "cudaHostRegister", "cuMemHostRegister", "cudaHostGetDevicePointer", "cuMemHostGetDevicePointer", "cudaHostAllocMapped",
                         "CU_MEMHOSTALLOC_DEVICEMAP", "cudaMallocHost", "cuMemHostAlloc", "cuMemAllocHost", "cudaHostAllocWriteCombined")
HOST_MEMORY_SCOPE = ("native/backends/cuda", "backend/app/kernels/src")
# the HIP plugin's own: the same promise (no device buffer can sit in host memory) in HIP's names; its one host allocation is the pinned staging ring of the copy path
# (hip_context.cpp, hipHostMalloc with hipHostMallocDefault)
HIP_MEMORY_FORBIDDEN = ("hipMallocManaged", "hipMemAdvise", "hipMemPrefetchAsync", "hipHostRegister", "hipHostGetDevicePointer", "hipHostMallocMapped",
                        "hipHostMallocWriteCombined", "hipHostMallocCoherent", "hipHostMallocNonCoherent", "hipMallocHost", "hipMemAllocHost",
                        "hipExtMallocWithFlags")
HIP_MEMORY_SCOPE = ("native/backends/hip", "backend/app/kernels/src")


def call_arguments(text: str, start: int) -> list[str]:
    """The top-level arguments of the call whose opening parenthesis ends just before `start`."""
    depth, args, current = 1, [], []
    for ch in text[start:]:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
            if depth == 0:
                args.append("".join(current).strip())
                return args
        if ch == "," and depth == 1:
            args.append("".join(current).strip())
            current = []
        else:
            current.append(ch)
    return args


def scan_host_memory_use(backend: str = "cuda") -> dict:
    """Every call site of the plugin's host allocation (the vendor table's host_alloc, which resolves to cudaHostAlloc; the HIP plugin's host_malloc, which
    resolves to hipHostMalloc) with its flags argument, and every use of an API in HOST_MEMORY_FORBIDDEN (HIP_MEMORY_FORBIDDEN for the HIP plugin). Same files
    and filters as run_gpu_check.scan_host_paged_calls, whose cruder list stays in the record as a reading."""
    hip = backend == "hip"
    scope_list, forbidden_list = (HIP_MEMORY_SCOPE, HIP_MEMORY_FORBIDDEN) if hip else (HOST_MEMORY_SCOPE, HOST_MEMORY_FORBIDDEN)
    call_pattern = r"\bhost_malloc\s*\(" if hip else r"\bhost_alloc\s*\("
    forbidden, sites = [], []
    for rel in scope_list:
        base = REPO / rel
        files = [base] if base.is_file() else sorted(base.rglob("*")) if base.exists() else []
        for path in files:
            if not path.is_file() or path.suffix not in ({".cpp", ".cu", ".cuh", ".hpp", ".h", ".c"} | ({".hip"} if hip else set())):
                continue
            if "stub" in path.parts or (not hip and ("hip" in path.name.lower() or "rocblas" in path.name.lower())):
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            where = path.relative_to(REPO).as_posix()
            for token in forbidden_list:
                for hit in re.finditer(rf"\b{token}\b", text):
                    forbidden.append(f"{where}:{text.count(chr(10), 0, hit.start()) + 1}: {token}")
            for hit in re.finditer(call_pattern, text):
                args = call_arguments(text, hit.end())
                sites.append({"file": where, "line": text.count("\n", 0, hit.start()) + 1, "flags": args[2] if len(args) > 2 else None})
    return {"scope": list(scope_list), "forbidden_tokens": list(forbidden_list), "forbidden_found": forbidden,
            "host_allocation_sites": sites}


def http(method: str, url: str, body: dict | None = None, timeout: float = 30.0):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as reply:
            return reply.status, json.loads(reply.read().decode() or "null")
    except urllib.error.HTTPError as error:
        try:
            return error.code, json.loads(error.read().decode() or "null")
        except Exception:  # noqa: BLE001 - an error body that is not JSON is still an answer
            return error.code, None


def stop_group(proc: subprocess.Popen | None, name: str, grace_s: float = 25.0) -> dict:
    """Stops the process group this session started, never another one. Returns what happened, for the record."""
    note = {"name": name, "was_alive": False, "signalled": None, "exit_code": None}
    if proc is None:
        return note
    note["was_alive"] = proc.poll() is None
    if proc.poll() is not None:
        note["exit_code"] = proc.returncode
        return note
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        note["signalled"] = "SIGTERM"
    except ProcessLookupError:
        return note
    began = time.time()
    while proc.poll() is None and time.time() - began < grace_s:
        time.sleep(0.2)
    if proc.poll() is None:
        note["signalled"] = "SIGKILL after %.0f s" % grace_s
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    proc.wait(timeout=15)
    note["exit_code"] = proc.returncode
    return note


# ------------------------------------------------------------------------------------------------ the host, read around a job

def meminfo_kb() -> dict:
    out: dict[str, int] = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, rest = line.split(":", 1)
            out[key] = int(rest.split()[0])
    except OSError:
        pass
    return out


def host_reading() -> dict:
    mem = meminfo_kb()
    try:
        load = [float(x) for x in Path("/proc/loadavg").read_text().split()[:3]]
    except OSError:
        load = []
    return {"t": time.time(), "mem_available_mb": round(mem.get("MemAvailable", 0) / 1024, 1),
            "mem_total_mb": round(mem.get("MemTotal", 0) / 1024, 1), "loadavg": load, "threads": os.cpu_count()}


class BoardPoll:
    """The card's used memory every half second (nvidia-smi, one query at a time), so each job can be given its own board peak."""

    def __init__(self, index: str = "0", interval_s: float = 0.5):
        self.index, self.interval_s = index, interval_s
        self.samples: list[tuple[float, int]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            code, out = run_text(["nvidia-smi", "-i", self.index, "--query-gpu=memory.used", "--format=csv,noheader,nounits"], timeout=10)
            if code == 0 and out.strip().isdigit():
                self.samples.append((time.time(), int(out.strip())))
            self._stop.wait(self.interval_s)

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)

    def window(self, t0: float, t1: float) -> dict:
        inside = [used for t, used in self.samples if t0 <= t <= t1]
        before = [used for t, used in self.samples if t < t0]
        return {"samples": len(inside), "peak_mib": max(inside) if inside else None, "min_mib": min(inside) if inside else None,
                "before_mib": before[-1] if before else None,
                "series": [[round(t - t0, 2), used] for t, used in self.samples if t0 <= t <= t1]}   # seconds after the job's POST


def descendants_of(root: int, proc_root: str = "/proc") -> list[int]:
    """The pids below `root` in the process tree (children, grandchildren, ...), from the parent field of /proc/<pid>/stat."""
    children: dict[int, list[int]] = {}
    for entry in os.listdir(proc_root):
        if not entry.isdigit():
            continue
        try:
            text = Path(proc_root, entry, "stat").read_text()
            fields = text[text.rindex(")") + 2:].split()      # "pid (comm) state ppid ...": comm may hold spaces and parentheses
            children.setdefault(int(fields[1]), []).append(int(entry))
        except (OSError, ValueError, IndexError):
            continue
    found, stack = [], [root]
    while stack:
        for child in children.get(stack.pop(), []):
            found.append(child)
            stack.append(child)
    return found


class AmdBoardPoll(BoardPoll):
    """BoardPoll for the 9070 XT: the board's used VRAM every half second from amdgpu's own counters (sysfs files, no subprocess), and, for every process of this
    session that has the card open (the core, and the worker the gateway starts), what it holds by amdgpu's fdinfo: VRAM, GTT, and the VRAM the kernel has evicted
    to host memory. That last figure is the spill the AMD cell's memory bar judges (rule amd-evicted-vram): it must read 0.0."""

    def __init__(self, R, pdev: str, root_pid: int, interval_s: float = 0.5):
        super().__init__("0", interval_s)
        self.R, self.pdev, self.root_pid = R, pdev, root_pid
        self.gtt_samples: list[tuple[float, int]] = []
        self.procs: dict[int, dict] = {}        # pid -> {"name": comm, "samples": [(t, vram MiB, gtt MiB, evicted MiB or None)]}

    def _run(self) -> None:
        # amd_fdinfo is standard library only: no torch, no ROCm runtime
        if str(REPO / "backend") not in sys.path:
            sys.path.insert(0, str(REPO / "backend"))
        from app.engine import amd_fdinfo
        tick, watched = 0, {self.root_pid}
        while not self._stop.is_set():
            now = time.time()
            reading = self.R.board_memory(Path("/sys"), self.pdev)
            if reading is not None:
                self.samples.append((now, int(reading[0])))
                self.gtt_samples.append((now, int(reading[2])))
            if tick % 10 == 0:                   # the tree is read again every five seconds: the worker comes and goes
                watched = {self.root_pid, *descendants_of(self.root_pid)}
            for pid in sorted(watched):
                try:
                    mem = amd_fdinfo.process_memory(pid, "/proc", self.pdev)
                except OSError:
                    continue
                if not mem.present:
                    continue
                entry = self.procs.setdefault(pid, {"name": amd_fdinfo.process_name(pid), "samples": []})
                entry["samples"].append((now, round(mem.vram_mb, 1), round(mem.gtt_mb, 1), None if mem.evicted_vram_mb is None else round(mem.evicted_vram_mb, 1)))
            tick += 1
            self._stop.wait(self.interval_s)

    @staticmethod
    def _figures(rows: list) -> dict:
        evicted = [row[3] for row in rows if row[3] is not None]
        return {"samples": len(rows), "vram_peak_mib": max(r[1] for r in rows), "gtt_peak_mib": max(r[2] for r in rows),
                "evicted_peak_mib": max(evicted) if evicted else None, "evicted_reported": bool(evicted)}

    def window(self, t0: float, t1: float) -> dict:
        out = super().window(t0, t1)
        procs = {}
        for pid, entry in self.procs.items():
            inside = [row for row in entry["samples"] if t0 <= row[0] <= t1]
            if inside:
                procs[str(pid)] = {"name": entry["name"], **self._figures(inside)}
        out["processes"] = procs
        gtt = [g for t, g in self.gtt_samples if t0 <= t <= t1]
        out["gtt_peak_mib"] = max(gtt) if gtt else None
        return out

    def whole(self) -> dict:
        """Every process the session had on the card, over the whole session (the judge's evicted-VRAM check reads the per-job windows; this is the record's own total)."""
        return {str(pid): {"name": entry["name"], **self._figures(entry["samples"])} for pid, entry in self.procs.items() if entry["samples"]}


# ------------------------------------------------------------------------------------------------ the route and the claim of this session

H3_FAMILIES = ("h3_fl2va", "h3_fasth3_omni", "h3_eros", "h3_fl2va_w4a8", "h3_fasth3_omni_w4a8", "h3_ref2va_w4a8")   # the staged families: the table's entry keeps the text encoder and both VAEs on the worker,
                                                                                                                    # the core runs the DiT (and, for the last four, the core's own text stage and decode by default: a native receipt)


def claim_tag(backend: str, cell: str) -> str:
    """The tag in the name of a claim file: ltx25_distilled_cuda.json for CUDA (the one cell its files ever named), and the cell as well off CUDA
    (ltx25_distilled_hip_linux_gfx1201.json), so that a claim of the same family on the same backend earned on another platform (the Windows hip claim,
    ltx25_distilled.json) is never mistaken for it. linux_cell_check.profile_of names the same files."""
    return "cuda" if backend == "cuda" else f"{backend}_{cell.replace('+', '_')}"


def session_route(family: str, cell: str, baseline: dict, minimum: str) -> dict:
    """The entry a session grants itself for a family the committed table does not carry on this cell."""
    reason = "SESSION-LOCAL grant for one linux_cell_session.py run; the committed table does not carry this entry"
    if family in H3_FAMILIES:   # the shape of the committed windows+gfx1100 entries of the same families
        entry = {"family": family, "capability_cell": cell, "mode": "hybrid", "hybrid_components": ["text_encoder", "video_vae", "audio_vae"],
                 "accepts": {"kind": "h3_staged"}, "qualification": minimum, "reason": reason}
        ceiling = baseline.get("bounds", {}).get("h3_tokens_ceiling")
        if ceiling is not None and family == baseline["family"]:   # the baseline's own family runs under its ceiling, as the committed entry will
            entry["max_h3_tokens"] = int(ceiling)
            entry["ceiling_reason"] = "SESSION-LOCAL: the baseline's frozen workload is the one clip it qualifies (bounds.h3_tokens_ceiling)"
        return entry
    return {"family": family, "capability_cell": cell, "mode": "hybrid", "hybrid_components": ["text_encoder"],
            "accepts": {"kind": "two_stage", "adapters": False}, "qualification": minimum,
            "max_stage2_tokens": int(baseline["bounds"]["stage2_tokens_ceiling"]), "reason": reason}


def provisional_tables(baseline: dict, session_dir: Path, cites: list[str]) -> dict:
    """The session-local route table and claim directory: the repository's, plus the entry and the claim this session tests (the baseline's
    family; a serving session may carry ``also_families`` in its baseline to grant more than one, e.g. both H3 families for the Studio)."""
    family, cell, backend = baseline["family"], baseline["cell"], baseline["backend"]
    families = [family] + [f for f in baseline.get("also_families", []) if f != family]
    table = json.loads(ROUTES_FILE.read_text(encoding="utf-8"))
    minimum = table.get("minimum_qualification", "e2e_verified")
    added_routes = []
    for fam in families:
        if not any(r.get("family") == fam and r.get("capability_cell") == cell for r in table.get("routes", [])):
            entry = session_route(fam, cell, baseline, minimum)
            table["routes"] = list(table.get("routes", [])) + [entry]
            added_routes.append(entry)
    added_route = next((r for r in added_routes if r["family"] == family), None)
    routes_path = session_dir / "native_routes.provisional.json"
    routes_path.write_text(json.dumps(table, indent=2) + "\n", encoding="utf-8")

    quals = session_dir / "qualifications"
    shutil.rmtree(quals, ignore_errors=True)
    quals.mkdir(parents=True)
    for claim in sorted(CLAIMS_DIR.glob("*.json")):
        shutil.copy2(claim, quals / claim.name)
    stages_src = CLAIMS_DIR / "stages"
    if stages_src.is_dir():   # IPC 1.4: the claims of the core's own stages (the text stage) ride along: the core of this session reads what the repository claims for them
        (quals / "stages").mkdir()
        for claim in sorted(stages_src.glob("*.json")):
            shutil.copy2(claim, quals / "stages" / claim.name)
    committed = [json.loads(p.read_text(encoding="utf-8")) for p in CLAIMS_DIR.glob("*.json")]
    added_claims = []
    for fam in families:
        # a claim for this backend earned in another cell (the Windows hip claim, beside the Linux AMD cell) is not this cell's claim
        if not any(c.get("family") == fam and c.get("backend") == backend and c.get("cell") == cell for c in committed):
            claim = {"schema": "zethus.qualification/1", "family": fam, "state": minimum,
                     "backend": backend, "cell": cell, "receipts": cites or ["outputs/receipts/session_local_unclaimed.json"],
                     "note": "SESSION-LOCAL claim for one linux_cell_session.py run; the repository carries no claim for this backend and cell"}
            (quals / f"{fam}_{claim_tag(backend, cell)}.json").write_text(json.dumps(claim, indent=2) + "\n", encoding="utf-8")
            added_claims.append(claim)
    added_claim = next((c for c in added_claims if c["family"] == family), None)
    extra = {"added_routes": added_routes, "added_claims": added_claims} if len(families) > 1 else {}
    # The claims of the core's own stages that the baseline's session earns (its "stage_claims": the stage names, e.g. ltx.first_frame and ltx.last_frame): one the
    # repository does not carry for this backend and cell is written beside the committed ones, in the session's copy only, and the record names it.
    committed_stages = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(stages_src.glob("*.json"))] if stages_src.is_dir() else []
    added_stage_claims = []
    for stage in baseline.get("stage_claims", []):
        if not any(c.get("family") == stage and c.get("backend") == backend and c.get("cell") == cell for c in committed_stages):
            claim = {"schema": "zethus.qualification/1", "family": stage, "state": minimum, "backend": backend, "cell": cell,
                     "receipts": cites or ["outputs/receipts/session_local_unclaimed.json"],
                     "note": "SESSION-LOCAL stage claim for one linux_cell_session.py run; the repository carries no claim for this stage on this backend and cell"}
            (quals / "stages").mkdir(exist_ok=True)
            (quals / "stages" / f"{stage.replace('.', '_')}_{claim_tag(backend, cell)}.json").write_text(json.dumps(claim, indent=2) + "\n", encoding="utf-8")
            added_stage_claims.append(claim)
    return {"routes_path": str(routes_path), "quals_dir": str(quals), "added_route": added_route, "added_claim": added_claim, **extra,
            "added_stage_claims": added_stage_claims,
            "routes_sha256": sha256_file(routes_path), "repo_routes_sha256": sha256_file(ROUTES_FILE)}


# ------------------------------------------------------------------------------------------------ one job

async def follow_job(ws_url: str, job_id: str, deadline: float, events: list[dict], on_event) -> dict | None:
    from websockets.asyncio.client import connect
    final = None
    async with connect(ws_url, max_size=None, open_timeout=20) as ws:
        while time.time() < deadline:
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=5)
            except asyncio.TimeoutError:
                continue
            evt = json.loads(raw) if isinstance(raw, str) else {}
            kind = evt.get("event")
            if evt.get("job_id") not in (None, job_id) and kind not in ("vram", "system", "worker"):
                continue
            evt["_rx"] = time.time()
            events.append(evt)
            on_event(evt)
            if kind in FINAL_EVENTS and evt.get("job_id") == job_id:
                final = evt
                break
    return final


def run_job(base: str, port: int, item: dict, request: dict, deadline: float, board: BoardPoll, session_dir: Path, pictures: dict | None = None) -> dict:
    """One job of the plan. `request` is the workload's frozen request and is what the record keeps; the pictures a workload declares ride in the POST body beside it
    (a data URL is megabytes of text) and the record names them by file and digest instead."""
    record: dict = {"id": item["id"], "kind": item["kind"], "workload": item["workload"], "request": request}
    if pictures and pictures["record"]:
        record["pictures"] = pictures["record"]
    host_before = host_reading()
    record["host_before"] = host_before
    t_post = time.time()
    status, reply = http("POST", base + "/api/v1/generate", {**request, **(pictures["fields"] if pictures else {})}, timeout=120)
    record.update({"post_status": status, "post_reply": reply, "t_post": t_post})
    print(f"[session] {item['id']} ({item['kind']}, {item['workload']}): POST /generate -> {status} {json.dumps(reply)[:200]}", flush=True)
    if status != 200 or not isinstance(reply, dict) or "job_id" not in reply:
        return record
    job_id = reply["job_id"]
    record["job_id"] = job_id
    events: list[dict] = []
    cancel: dict = {}
    want_cancel = item["kind"] == "cancel"
    at_step = int(item.get("cancel_at_step") or 0)

    def on_event(evt: dict) -> None:
        if (want_cancel and not cancel and evt.get("event") == "step_progress" and evt.get("phase") == "denoise"
                and int(evt.get("step") or 0) >= at_step):
            cancel["requested_at_step"] = at_step
            cancel["saw_step"] = evt.get("step")
            cancel["sent_at"] = time.time()
            c_status, c_body = http("POST", base + "/api/v1/cancel", {"job_id": job_id}, timeout=30)
            cancel["http_status"] = c_status
            cancel["http_body"] = c_body
            cancel["http_s"] = round(time.time() - cancel["sent_at"], 4)
            print(f"[session] {item['id']}: CANCEL sent at denoise step {cancel['saw_step']}: {c_status} {json.dumps(c_body)[:200]}", flush=True)

    final = asyncio.run(follow_job(f"ws://127.0.0.1:{port}/ws/live", job_id, deadline, events, on_event))
    t_end = time.time()
    record.update({"t_end": t_end, "wall_s": round(t_end - t_post, 2), "final_event": final})
    if cancel and final is not None:
        cancel["final_event"] = final.get("event")
        cancel["event_after_cancel_s"] = round(float(final.get("_rx", t_end)) - cancel["sent_at"], 4)
    record["cancel"] = cancel or None
    j_status, job = http("GET", base + f"/api/v1/jobs/{job_id}", timeout=30)
    record["job_record"] = {"status": j_status, "body": job}
    (session_dir / f"events_{item['id']}.jsonl").write_text("\n".join(json.dumps(e, default=str) for e in events), encoding="utf-8")
    steps = [{"phase": e.get("phase"), "step": e.get("step"), "steps": e.get("steps"), "t": round(e["_rx"] - t_post, 3)}
             for e in events if e.get("event") == "step_progress"]
    record["step_events"] = steps
    vram = [e for e in events if e.get("event") == "vram"]
    record["vram_events"] = {"count": len(vram), "last": vram[-1] if vram else None,
                             "dedicated_peak_mb": max((float(e.get("vram_dedicated_mb") or 0.0) for e in vram), default=None),
                             "shared_process_max_mb": max((float(e.get("vram_shared_process_mb") or 0.0) for e in vram), default=None),
                             "violations": [e for e in events if "violation" in str(e.get("event"))]}
    # What the gateway's own guard said while the job ran, from the worker's one-second vram events: the verdict of the guard it armed on the core (awaiting, clean, over,
    # breach, unmeasured, unarmed), the figure it judged, whether a spill reading existed, and the biggest spill either process showed it. A judge that reads only the
    # kernel's counters (the board poll) cannot tell a guard that watched and found nothing from a guard that was never wired, so the record carries both.
    guarded = [e for e in vram if "core_guard" in e]
    record["vram_events"]["guard"] = {
        "events": len(guarded),
        "states": dict(Counter(str(e.get("core_guard")) for e in guarded)),
        "last_state": str(guarded[-1].get("core_guard")) if guarded else None,
        "core_judged_excess_max_mb": max((float(e.get("core_judged_excess_mb") or 0.0) for e in guarded), default=None),
        "core_evicted_max_mb": max((float(e["core_evicted_vram_mb"]) for e in guarded if e.get("core_evicted_vram_mb") is not None), default=None),
        "core_over_readings_max": max((int(e.get("core_over_readings") or 0) for e in guarded), default=None),
        "worker_spill_max_mb": max((float(e["vram_shared_mb"]) for e in vram if e.get("vram_shared_mb") is not None), default=None),
        "spill_judged": sorted({bool(e["vram_spill_judged"]) for e in vram if "vram_spill_judged" in e}),
        "spill_figures": sorted({str(e["vram_spill_figure"]) for e in vram if e.get("vram_spill_figure")}),
        "evicted_unreported": sum(1 for e in vram if "vram_evicted_process_mb" in e and e["vram_evicted_process_mb"] is None),
    }
    record["event_kinds"] = sorted({str(e.get("event")) for e in events})
    record["board"] = board.window(t_post, t_end)
    record["host_after"] = host_reading()

    result = (final or {}).get("result") or {}
    if final and final.get("event") == "job_completed":
        url = final.get("video_url") or result.get("video_url")
        clip = None
        output_file = result.get("output_file")
        if output_file and Path(output_file).is_file():
            clip = Path(output_file)
        elif url:
            guess = REPO / url.lstrip("/")
            clip = guess if guess.is_file() else REPO / "outputs" / url.removeprefix("/outputs/").lstrip("/")
        if clip is not None and clip.is_file():
            record["clip"] = {"path": str(clip), "bytes": clip.stat().st_size, "sha256": sha256_file(clip), "probe": probe_clip(clip)}
    return record


# ------------------------------------------------------------------------------------------------ the session

def inner(args: argparse.Namespace) -> int:
    session_dir = Path(args.session_dir)
    baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    plan = [] if args.serve else baseline["plan"]
    if args.plan and not args.serve:
        wanted = [p.strip() for p in args.plan.split(",") if p.strip()]
        plan = [item for item in baseline["plan"] if item["id"] in wanted]
    deadline = time.time() + args.deadline_min * 60
    # an AF_UNIX path holds at most 107 bytes: the socket directory is the session's own when that fits, a short directory otherwise
    sock_dir = session_dir / "sock"
    if len(str(sock_dir / f"{args.pipe_base}-control.sock")) > 100:
        sock_dir = Path(tempfile.mkdtemp(prefix="zcs-", dir=os.environ.get("XDG_RUNTIME_DIR") or str(REPO / "Temp")))
    shutil.rmtree(sock_dir, ignore_errors=True)
    sock_dir.mkdir(parents=True)
    if args.keep_text_cache:   # linux_generate.py: a clip for a person keeps the encodes of earlier prompts; a qualification session never does
        text_cache = {"family_dir": f"Temp/ipc_text_cache/{baseline['family']}", "purged": None, "kept": text_cache_keys(baseline["family"])}
    else:
        text_cache = purge_text_cache(baseline["family"])

    legs: dict = {"schema": LEGS_SCHEMA, "platform": sys.platform, "sock_dir": str(sock_dir), "started": datetime.now().astimezone().isoformat(timespec="seconds"),
                  "baseline": {"path": str(Path(args.baseline).relative_to(REPO)), "sha256": sha256_file(Path(args.baseline)),
                               "family": baseline["family"], "cell": baseline["cell"], "backend": baseline["backend"],
                               "bounds": baseline["bounds"]},
                  "plan": plan, "jobs": [], "errors": [], "text_cache": text_cache}
    bin_dir = Path(args.bin_dir)
    core_exe = bin_dir / "zethus-core"
    code, version_text = run_text([str(core_exe), "--version"], timeout=20)
    legs["code"] = {
        "commit": git("rev-parse", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "tracked_dirty_before": git("status", "--porcelain", "--untracked-files=no", "--", "backend", "native", "tools").splitlines(),
        "untracked_before": git("ls-files", "--others", "--exclude-standard", "--", "backend", "native", "tools").splitlines(),
        "core_version": version_text.strip().splitlines()[0] if version_text.strip() else None,
        "core_sha256": sha256_file(core_exe), VENDORS[args.backend]["plugin_key"]: sha256_file(bin_dir / VENDORS[args.backend]["plugin"])}
    code, versions = run_text([args.python, "-c",
                               "import importlib.metadata as m, json, sys\n"
                               "names = ('torch', 'transformers', 'triton', 'websockets', 'fastapi', 'uvicorn')\n"
                               "out = {'python': sys.version.split()[0]}\n"
                               "for n in names:\n"
                               "    try: out[n] = m.version(n)\n"
                               "    except Exception: out[n] = None\n"
                               "print(json.dumps(out))"], timeout=60)
    try:
        legs["gateway_python"] = {"executable": args.python, **json.loads(versions.strip().splitlines()[-1])}
    except (ValueError, IndexError):
        legs["gateway_python"] = {"executable": args.python, "error": versions.strip()[:300]}

    if args.routes:
        routes_path, quals_dir = str(Path(args.routes).resolve()), str(CLAIMS_DIR)
        legs["tables"] = {"source": "custom", "routes_path": routes_path, "routes_sha256": sha256_file(Path(routes_path)),
                          "repo_routes_sha256": sha256_file(ROUTES_FILE), "added_route": None, "added_claim": None, "quals_dir": quals_dir}
    elif args.use_repo_tables:
        routes_path, quals_dir = None, str(CLAIMS_DIR)
        legs["tables"] = {"source": "repo", "routes_sha256": sha256_file(ROUTES_FILE), "repo_routes_sha256": sha256_file(ROUTES_FILE),
                          "added_route": None, "added_claim": None, "quals_dir": quals_dir}
    else:
        tables = provisional_tables(baseline, session_dir, list(args.cite or []))
        routes_path, quals_dir = tables["routes_path"], tables["quals_dir"]
        legs["tables"] = {"source": "provisional", **tables}

    env = dict(os.environ)
    env.update({"ZETHUS_CKPTS_DIR": args.ckpts, "ZETHUS_CORE_SOCK_DIR": str(sock_dir), "ZETHUS_CORE_PIPE_BASE": args.pipe_base,
                "ZETHUS_GPU_LEASE_HELD": "1", "ZETHUS_PORT": str(args.port), "ZETHUS_HOST": "127.0.0.1",
                "TMPDIR": str(REPO / "Temp"), "HF_HUB_OFFLINE": "1", "PYTHONUNBUFFERED": "1"})
    if routes_path:
        env["ZETHUS_NATIVE_ROUTES"] = routes_path
    else:
        env.pop("ZETHUS_NATIVE_ROUTES", None)
    env.pop("ZETHUS_QUALIFICATIONS_DIR", None)   # the core is handed its claims by --qualifications, nothing else
    # The text route. A baseline declares it ("text_route": "core" = the core's own Gemma 4 stage, IPC 1.4; "worker" = the worker's pre-stage) and the stack is started
    # to match, whatever the environment this session was started in: "worker" sets ZETHUS_GEMMA_CORE=0; "core" REMOVES the variable, so that what runs is the product's
    # default (the core's stage when the core's own claim for text.gemma4 reaches the route's minimum), which is what the owner's Studio does. A plan session without a
    # declaration is the worker's (it never inherits an opt-in, so a record of the hybrid route cannot be made by accident on the core's); a serving session without one
    # leaves the environment alone: the owner's launcher decides.
    declared = baseline.get("text_route") or (None if args.serve else "worker")
    if declared not in (None, "core", "worker"):
        raise SystemExit(f"the baseline's text_route is {declared!r}: it is 'core' or 'worker'")
    if declared == "worker":
        env["ZETHUS_GEMMA_CORE"] = "0"
    elif declared == "core":
        env.pop("ZETHUS_GEMMA_CORE", None)
    legs["text_route"] = {"declared": declared, "env_gemma_core": env.get("ZETHUS_GEMMA_CORE")}
    # What decides the numerics and the routes of a plan session is the product's own defaults, never an opt-in the shell it was started from happens to hold: a plan
    # session removes these from its stack's environment (a serving session leaves them to the owner's launcher) and the record says what the stack had.
    if not args.serve:
        for name in PRODUCT_DEFAULT_ENV:
            env.pop(name, None)
    legs["stack_env"] = {name: env.get(name) for name in PRODUCT_DEFAULT_ENV}
    if args.studio:
        env["ZETHUS_SERVE_STUDIO"] = "1"         # the gateway then serves frontend/dist on its own port, registered after every API route
    legs["keep_staging"] = bool(baseline["family"] in H3_FAMILIES and not args.serve)
    if legs["keep_staging"]:
        # an H3 job's output latents sit in its staging directory, which the gateway removes when the job is released; the judge measures them against
        # the anchor, so a plan session asks the gateway to keep them (the result then says so: staging_retained). A Studio session does not: it would
        # leave 16 MB behind per job.
        env["ZETHUS_KEEP_H3_STAGING"] = "1"

    # The ROCm the HIP plugin was built against rides in ZETHUS_ROCM_ROOT from the outer half; it is handed to the core alone (the runner's own env for a device
    # test: ROCM_PATH and HIP_PATH), never to the gateway and the worker under it, whose torch carries its own runtime.
    rocm_root = env.pop("ZETHUS_ROCM_ROOT", "") if args.backend == "hip" else ""
    core_env = dict(env)
    if rocm_root:
        core_env["ROCM_PATH"] = core_env["HIP_PATH"] = rocm_root
    if args.backend == "hip":
        legs["core_environment"] = {"ROCM_PATH": core_env.get("ROCM_PATH"), "HIP_PATH": core_env.get("HIP_PATH")}

    core = gateway = None
    if args.backend == "hip":
        board = AmdBoardPoll(load_runner(VENDORS["hip"]["runner"]), args.pdev, os.getpid())
        board.start()                            # sysfs and procfs reads only: cheap enough to keep while serving too
    else:
        board = BoardPoll()
        if not args.serve:                       # a server that runs for hours does not ask nvidia-smi twice a second
            board.start()

    def on_term(signum, frame):  # noqa: ARG001 - the outer asks politely first; the finally below stops the two groups this session started
        raise KeyboardInterrupt(f"signal {signum}")

    signal.signal(signal.SIGTERM, on_term)
    try:
        core_log = open(session_dir / "core_stderr.log", "wb")
        core = subprocess.Popen(
            [str(core_exe), "serve", "--backend", baseline["backend"], "--plugin-dir", str(bin_dir), "--manifests", str(REPO / "native" / "manifests"),
             "--qualifications", quals_dir, "--ckpts", args.ckpts, "--outputs", str(REPO / "outputs")],
            env=core_env, cwd=str(REPO), stdout=core_log, stderr=subprocess.STDOUT, start_new_session=True)
        control = sock_dir / f"{args.pipe_base}-control.sock"
        began = time.time()
        while not control.exists():
            if core.poll() is not None:
                raise RuntimeError(f"the core exited with {core.returncode} before it listened (core_stderr.log)")
            if time.time() - began > 90:
                raise RuntimeError("the core did not listen within 90 s")
            time.sleep(0.2)
        legs["core"] = {"pid": core.pid, "argv": core.args, "log": "core_stderr.log"}
        print(f"[session] core pid {core.pid} listening on {control}", flush=True)

        gateway_log = open(session_dir / "gateway.log", "wb")
        gateway = subprocess.Popen(
            [args.python, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(args.port), "--log-level", "info"],
            env=env, cwd=str(REPO / "backend"), stdout=gateway_log, stderr=subprocess.STDOUT, start_new_session=True)
        base = f"http://127.0.0.1:{args.port}"
        began = time.time()
        while True:
            if gateway.poll() is not None:
                raise RuntimeError(f"the gateway exited with {gateway.returncode} (gateway.log)")
            try:
                status, health = http("GET", base + "/api/v1/system/health", timeout=5)
                if status == 200:
                    break
            except Exception:  # noqa: BLE001 - not listening yet
                pass
            if time.time() - began > 120:
                raise RuntimeError("the gateway did not answer health within 120 s")
            time.sleep(0.5)
        legs["gateway"] = {"pid": gateway.pid, "port": args.port, "log": "gateway.log"}
        print(f"[session] gateway pid {gateway.pid} answers on {base}", flush=True)

        # the worker reports its hardware a little after the gateway answers (worker_ready); the cell is derived from that report
        health_wait = time.time()
        while time.time() - health_wait < 90:
            status, health = http("GET", base + "/api/v1/system/health", timeout=10)
            if (status == 200 and isinstance(health, dict) and health.get("hardware") and health.get("worker_pid")
                    and health.get("gpu") not in (None, "", "unknown")):      # the hardware block holds placeholders until the worker has said what it found
                break
            time.sleep(2.0)
        legs["health_before"] = health

        status, models = http("GET", base + "/api/v1/models", timeout=60)
        entries = models if isinstance(models, list) else (models or {}).get("models", [])
        wanted_model = baseline["workloads"][plan[0]["workload"]]["model_id"] if plan else None
        legs["catalogue"] = {"entries": len(entries), "model": next((m for m in entries if m.get("model_id") == wanted_model), None)}

        for item in plan:
            work = baseline["workloads"][item["workload"]]
            request = {"model_id": work["model_id"], "prompt": work["prompt"], "negative_prompt": work.get("negative_prompt", ""),
                       "resolution": work["resolution"], "frames": work["frames"], "seed": work["seed"], "steps": work.get("steps")}
            if work.get("loras"):     # an adapter workload: the gateway's own field, [{"id": a file name in the checkpoints' loras folder, "weight": w}]
                request["loras"] = json.loads(json.dumps(work["loras"]))
            record = run_job(base, args.port, item, request, deadline, board, session_dir, load_pictures(work))
            status, health = http("GET", base + "/api/v1/system/health", timeout=10)
            record["health_after"] = health
            legs["jobs"].append(record)
            final = record.get("final_event") or {}
            ok = (final.get("event") == "job_completed" and bool(record.get("clip"))) if item["kind"] == "complete" else final.get("event") == "job_cancelled"
            print(f"[session] {item['id']}: {'as planned' if ok else 'NOT AS PLANNED'} in {record.get('wall_s')} s; final {final.get('event')}", flush=True)
            if not ok:
                legs["errors"].append(f"{item['id']} did not end as planned: {final.get('event') or record.get('post_status')}")
                break
        if args.serve:
            where = f"{base}/" if args.studio else f"{base}/docs"
            legs["serve"] = {"url": where, "studio": bool(args.studio), "started": datetime.now().astimezone().isoformat(timespec="seconds")}
            print(f"[session] SERVING {where}  (core pid {core.pid}, gateway pid {gateway.pid}; stop with Ctrl-C in this terminal, or kill -TERM the "
                  f"linux_cell_session.py that holds the lease)", flush=True)
            try:
                while core.poll() is None and gateway.poll() is None:
                    time.sleep(1.0)
                legs["errors"].append(f"the {'core' if core.poll() is not None else 'gateway'} exited while serving")
            except KeyboardInterrupt as stop_request:      # on_term: the outer was told to stop
                legs["serve"]["stopped_by"] = str(stop_request)
                print(f"[session] stopping ({stop_request})", flush=True)
            legs["serve"]["ended"] = datetime.now().astimezone().isoformat(timespec="seconds")
        alive_core, alive_gateway = core.poll() is None, gateway.poll() is None
        legs["alive_at_end"] = {"core": alive_core, "gateway": alive_gateway}
    except Exception as exc:  # noqa: BLE001 - the session records the failure and tears down
        print(f"[session] ERROR: {type(exc).__name__}: {exc}", flush=True)
        legs["errors"].append(f"{type(exc).__name__}: {exc}")
    finally:
        legs["teardown"] = [stop_group(gateway, "gateway"), stop_group(core, "core")]
        board.stop()
        if isinstance(board, AmdBoardPoll):
            legs["amd_process_memory"] = board.whole()    # per process of the session, over the whole session (VRAM, GTT, evicted VRAM)
        time.sleep(1.0)
        _, listing = run_text(["ps", "-eo", "pid,args"], timeout=20)
        needles = (str(session_dir), f"--port {args.port}", f"{args.pipe_base}-control.sock")
        legs["leftovers"] = [line.strip()[:200] for line in listing.splitlines()[1:]
                             if any(n in line for n in needles) and "linux_cell_session.py" not in line and " ps -eo " not in line]
        legs["text_cache"]["keys_after"] = text_cache_keys(baseline["family"])
        legs["picture_cache"] = {"family_dir": legs["text_cache"]["family_dir"], "entries_after": picture_cache_entries(baseline["family"])}
        legs["ended"] = datetime.now().astimezone().isoformat(timespec="seconds")
        legs["code"]["tracked_dirty_after"] = git("status", "--porcelain", "--untracked-files=no", "--", "backend", "native", "tools").splitlines()
        legs["code"]["commit_after"] = git("rev-parse", "HEAD")
        legs["code"]["routes_sha256_after"] = sha256_file(ROUTES_FILE)
        (session_dir / "legs.json").write_text(json.dumps(legs, indent=2, default=str) + "\n", encoding="utf-8")
        print(f"[session] record {session_dir / 'legs.json'}", flush=True)
    return 0 if not legs["errors"] else 2


def admit_cuda(args: argparse.Namespace, R) -> dict:
    """The NVIDIA lane's admission: the card's own checks (nvidia-smi), the lane lock, the memory cap. A refusal is {"exit": code}; an admission is the lock the
    session holds, the cap's command prefix, the environment of the card, and `record()`, which reads the card again and returns what the record states about it."""
    card = next((g for g in R.query_gpus() if g["index"] == "0"), None)
    if card is None:
        R.say("SETUP: no card with index 0")
        return {"exit": R.EXIT_SETUP}
    apps = R.query_compute_apps("0")
    foreign = [a for a in apps if R.basename_of(a["name"]) not in set(args.allow_proc)]
    free_mib = int(card["memory.free"])
    R.say(f"card 0: {card['name']} cc {card['compute_cap']} driver {card['driver_version']}, {card['memory.used']} MiB used, {free_mib} of {card['memory.total']} MiB free; "
          f"contexts: {', '.join(R.basename_of(a['name']) for a in apps) or 'none'}")
    if foreign or free_mib < args.min_free_mib:
        R.say("REFUSED, nothing ran: " + ("a foreign compute process holds a context; " if foreign else "")
              + (f"{free_mib} MiB free is below the {args.min_free_mib} MiB required" if free_mib < args.min_free_mib else ""))
        return {"exit": R.EXIT_NOT_FREE}
    lock, holder = R.take_lock(args.agent, args.task)
    if lock is None:
        R.say(f"REFUSED, nothing ran: the lane lock is held: {holder}")
        return {"exit": R.EXIT_NOT_FREE}
    try:
        prefix = R.memory_cap_prefix(args.mem_cap, False)
    except RuntimeError as exc:
        R.say(f"SETUP: {exc}")
        return {"exit": R.EXIT_SETUP}

    env = dict(os.environ)
    env.update({"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "0", "HIP_VISIBLE_DEVICES": "-1", "ROCR_VISIBLE_DEVICES": "-1",
                "ZETHUS_GPU_LEASE_HELD": "1"})

    def record() -> dict:
        after_apps = R.query_compute_apps("0")
        after_card = next((g for g in R.query_gpus() if g["index"] == "0"), card)
        return {"name": card["name"], "uuid": card["uuid"], "compute_capability": card["compute_cap"], "driver": card["driver_version"],
                "memory_total_mib": int(card["memory.total"]), "used_before_mib": int(card["memory.used"]),
                "used_after_mib": int(after_card["memory.used"]), "contexts_before": apps, "contexts_after": after_apps,
                "pcie": f"gen{card['pcie.link.gen.current']} x{card['pcie.link.width.current']}"}

    return {"lock": lock, "prefix": prefix, "env": env, "record": record}


def admit_hip(args: argparse.Namespace, R) -> dict:
    """The AMD lane's admission, the runner's own (native/tools/run_gpu_check_amd.py): the owner's release token (Temp/GO_9070), the card's checks from sysfs and
    amdgpu's fdinfo (nobody else has it open, enough VRAM free, nothing unattributed, no wedged earlier child), the lane lock Temp/gpu_amd.lock and the memory cap.
    Same shape of answer as admit_cuda. The ROCm the plugin was built against is named in ZETHUS_ROCM_ROOT for the inner half, which hands it to the core alone
    (the worker's torch carries its own runtime and must not be pointed at the SDK's)."""
    go_file = REPO / "Temp" / "GO_9070"
    if R.read_go(go_file) is None:
        R.say(f"SETUP: no release. {go_file} must exist and its first line start 'go 9070' (the owner's word, copied in by the agent that read it); nothing has read the card")
        return {"exit": R.EXIT_SETUP}
    sysfs = Path("/sys")
    card = R.read_card(sysfs, args.pdev)
    if card is None:
        R.say(f"SETUP: no PCI device {args.pdev}")
        return {"exit": R.EXIT_SETUP}
    scan = R.holders_of("/proc", args.pdev, (os.getpid(),))
    held = ", ".join(f"{h.pid} {h.name} {h.memory.vram_mb:.0f} MiB" for h in scan.holders) or "none"
    R.say(f"card {card.pdev} ({card.gfx or 'no KFD node'}, vendor {card.vendor} device {card.device}, runtime pm {card.runtime_status}, link {card.link}): "
          f"{card.vram_used_mib} of {card.vram_total_mib} MiB VRAM used, {card.vram_free_mib} free; ROCR index {card.hip_index}; processes with it open: {held} "
          f"({scan.unreadable} unreadable); allowed: {', '.join(args.allow_proc) or 'none'}")
    problems = R.not_free_reasons(card, scan, list(args.allow_proc), [], False, args.min_free_mib, 1024)
    wedged = R.wedged_reason(REPO / "Temp" / "gpu_amd.wedged", "/proc")
    if wedged:
        problems.insert(0, wedged)
    if card.hip_index is None:
        problems.append("the KFD topology has no GPU node at this address, so no ROCm device index can be chosen")
    if problems:
        R.say("REFUSED, nothing ran: " + "; ".join(problems))
        return {"exit": R.EXIT_NOT_FREE}
    lock, holder = R.take_lock(REPO / "Temp" / "gpu_amd.lock", args.agent, args.task)
    if lock is None:
        R.say(f"REFUSED, nothing ran: the lane lock is held: {holder}")
        return {"exit": R.EXIT_NOT_FREE}
    try:
        prefix = R.memory_cap_prefix(args.mem_cap, False)
    except RuntimeError as exc:
        R.say(f"SETUP: {exc}")
        return {"exit": R.EXIT_SETUP}
    rocm = R.rocm_root_of(REPO / "Temp" / "build" / args.preset, args.rocm_root)
    env = dict(os.environ)
    env.update({"CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": "0", "ROCR_VISIBLE_DEVICES": str(card.hip_index), "ZETHUS_GPU_LEASE_HELD": "1"})
    removed = sorted(name for name in ("ZETHUS_BACKEND_DLL_DIRS", "ZETHUS_BACKEND_NO_CONVENTIONAL_DIRS", "HSA_OVERRIDE_GFX_VERSION") if env.pop(name, None) is not None)
    env["ZETHUS_ROCM_ROOT"] = rocm or ""

    def holders(found) -> list[dict]:
        return [{"pid": h.pid, "name": h.name, "vram_mib": round(h.memory.vram_mb, 1)} for h in found.holders]

    def record() -> dict:
        after = R.read_card(sysfs, args.pdev)
        after_scan = R.holders_of("/proc", args.pdev, (os.getpid(),))
        return {"vendor": "AMD", "pdev": card.pdev, "pci_vendor": card.vendor, "pci_device": card.device, "gfx": card.gfx, "rocr_index": card.hip_index,
                "unique_id": card.unique_id, "memory_total_mib": card.vram_total_mib, "used_before_mib": card.vram_used_mib,
                "used_after_mib": None if after is None else after.vram_used_mib, "gtt_before_mib": card.gtt_used_mib,
                "gtt_after_mib": None if after is None else after.gtt_used_mib, "contexts_before": holders(scan), "contexts_after": holders(after_scan),
                "unreadable_processes": scan.unreadable, "link": card.link, "runtime_pm_before": card.runtime_status,
                "rocm_root": rocm or None, "rocm_version": R.read_file(Path(rocm) / ".info" / "version") if rocm else None,
                "removed_from_environment": removed}

    return {"lock": lock, "prefix": prefix, "env": env, "record": record}


def supervise(cmd: list[str], env: dict, session_dir: Path, args: argparse.Namespace, R) -> tuple[int, bool, dict, float]:
    """Runs the session's inner half (`cmd`) in a process group of its own and waits for it. Returns (exit code, timed out, {"signal": the signal that asked it to
    stop, or None}, seconds)."""
    started = time.monotonic()
    timed_out = False
    child = subprocess.Popen(cmd, env=env, cwd=str(REPO), start_new_session=True)
    # The driver runs in a session of its own, so a Ctrl-C or a kill aimed at this process never reaches it. Left at that, this process would die, the lease
    # with it, and the core and the gateway would run on without one. So a SIGINT or SIGTERM here is passed on to the driver's group (its handler stops the
    # core and the gateway groups it started), and the lease is held until the driver has ended; a driver that has not ended 120 s after it was asked is killed.
    # SIGHUP is the same request: it is what closing the terminal window sends (the way the Studio launcher is most likely to be ended), and the default
    # action would kill this process at once with the stack still up. The terminal is gone by then, so the lines this process prints afterwards go to a file
    # in the session's folder: a write to a dead terminal fails (EIO) and would end this process before it had stopped the driver.
    stop: dict = {"signal": None}

    def on_stop(signum, frame):  # noqa: ARG001 - only note it; the loop below does the work, outside the handler
        stop["signal"] = signum
        if signum == signal.SIGHUP:
            detach_from_terminal(session_dir)

    old_handlers = {s: signal.signal(s, on_stop) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    limit = started + args.timeout_min * 60 if args.timeout_min > 0 else None
    asked_at = None
    try:
        while True:
            try:
                exit_code = child.wait(timeout=1.0)
                break
            except subprocess.TimeoutExpired:
                pass
            now = time.monotonic()
            if asked_at is None and (stop["signal"] is not None or (limit is not None and now > limit)):
                timed_out = stop["signal"] is None
                asked_at = now
                R.say(f"{'timeout' if timed_out else 'signal ' + str(stop['signal'])}: asking the session to stop (its core and gateway are stopped by the driver)")
                try:
                    os.killpg(child.pid, signal.SIGTERM)    # the driver's handler stops its own core and gateway groups
                except ProcessLookupError:
                    pass
            elif asked_at is not None and now - asked_at > 120:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                asked_at = now
    finally:
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)
    return exit_code, timed_out, stop, time.monotonic() - started


def outer(args: argparse.Namespace) -> int:
    vendor = VENDORS[args.backend]
    R = load_runner(vendor["runner"])
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    session_dir = SESSIONS / stamp
    session_dir.mkdir(parents=True, exist_ok=True)
    bin_dir = REPO / "Temp" / "build" / args.preset / "bin"
    if not (bin_dir / "zethus-core").is_file() or not (bin_dir / vendor["plugin"]).is_file():
        R.say(f"SETUP: {bin_dir} lacks zethus-core or {vendor['plugin']} (cmake --build --preset {args.preset} --target zethus-core zethus_backend_{vendor['name']})")
        return R.EXIT_SETUP
    admitted = admit_hip(args, R) if vendor["name"] == "hip" else admit_cuda(args, R)
    if "exit" in admitted:
        return admitted["exit"]
    lock, prefix, env, card_record = admitted["lock"], admitted["prefix"], admitted["env"], admitted["record"]

    cmd = prefix + [sys.executable, str(Path(__file__).resolve()), "--inner", "--session-dir", str(session_dir), "--baseline", str(args.baseline),
                    "--bin-dir", str(bin_dir), "--python", args.python or sys.executable, "--port", str(args.port), "--pipe-base", args.pipe_base,
                    "--ckpts", args.ckpts, "--deadline-min", str(args.deadline_min), "--pdev", args.pdev]
    if args.plan:
        cmd += ["--plan", args.plan]
    if args.use_repo_tables:
        cmd.append("--use-repo-tables")
    if args.keep_text_cache:
        cmd.append("--keep-text-cache")
    if args.serve:
        cmd.append("--serve")
    if args.provisional:
        cmd.append("--provisional")
    if args.studio:
        cmd.append("--studio")
    if args.routes:
        cmd += ["--routes", str(args.routes)]
    for cite in args.cite or []:
        cmd += ["--cite", cite]
    what = "serving (until stopped)" if args.serve else "running the plan"
    limit_text = f"timeout {args.timeout_min:g} min" if args.timeout_min > 0 else "no timeout"
    R.say(f"session {stamp}: {what} under the lease (cap {args.mem_cap}, {limit_text}); record in {session_dir.relative_to(REPO)}")
    exit_code, timed_out, stop, duration = supervise(cmd, env, session_dir, args, R)
    card_after = card_record()
    fcntl_unlock(lock)
    R.say(f"session ended (exit {exit_code}{', TIMEOUT' if timed_out else ''}) after {duration:.1f} s")

    legs_path = session_dir / "legs.json"
    if not legs_path.is_file():
        R.say("no legs.json: the session died before it wrote its record")
        return 1
    legs = json.loads(legs_path.read_text(encoding="utf-8"))
    legs["lease"] = {"agent": args.agent, "task": args.task, "memory_cap": args.mem_cap, "timeout_min": args.timeout_min, "timed_out": timed_out,
                     "stopped_by_signal": stop["signal"], "session_exit_code": exit_code, "duration_s": round(duration, 1),
                     "allowed_processes": list(args.allow_proc)}
    legs["card"] = card_after
    legs["host_paged_allocation_scan"] = R.scan_host_paged_calls()
    legs["host_memory_use"] = scan_host_memory_use(vendor["name"])
    legs["references"] = dict(item.split("=", 1) for item in (args.reference or []))
    legs_path.write_text(json.dumps(legs, indent=2, default=str) + "\n", encoding="utf-8")
    if args.no_judge:
        return 0 if exit_code == 0 else 1
    # the baseline names the judge that reads this family's record (the LTX one by default; the H3 baseline names linux_h3_check.py)
    judge_file = json.loads(Path(args.baseline).read_text(encoding="utf-8")).get("judge", "linux_cell_check.py")
    judge = [sys.executable, str(HERE / judge_file), "--legs", str(legs_path)]
    for item in args.reference or []:
        judge += ["--reference", item]
    return subprocess.run(judge, cwd=str(REPO)).returncode


def detach_from_terminal(session_dir: Path) -> None:
    """Point this process's stdout and stderr at a file in the session's folder (after a hangup the terminal they were is gone, and a write fails)."""
    try:
        fd = os.open(str(session_dir / "outer_after_hangup.log"), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            for target in (1, 2):
                os.dup2(fd, target)
        finally:
            os.close(fd)
    except OSError:
        pass


def fcntl_unlock(handle) -> None:
    import fcntl
    fcntl.flock(handle, fcntl.LOCK_UN)
    handle.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--baseline", default=str(DEFAULT_BASELINE))
    ap.add_argument("--preset", default=None, help="the build preset (default: the baseline's backend's: linux-gcc-cuda-release, or linux-gcc-hip-release for hip)")
    ap.add_argument("--plan", default="", help="comma-separated plan ids to run (default: the baseline's whole plan)")
    ap.add_argument("--python", default="", help="the gateway's interpreter (default: this one)")
    ap.add_argument("--port", type=int, default=31199)
    ap.add_argument("--pipe-base", default="zethus-core-linux-cell")
    ap.add_argument("--ckpts", default=os.environ.get("ZETHUS_CKPTS_DIR", str(Path.home() / "zethus-ckpts")))
    ap.add_argument("--agent", default=None, help="the lane's agent name in the lease and the record (default: the backend's lane)")
    ap.add_argument("--task", default="linux-cell-session")
    ap.add_argument("--mem-cap", default="36G", help="host memory cap of the whole session (gateway, worker and core), systemd MemoryMax")
    ap.add_argument("--min-free-mib", type=int, default=12000)
    ap.add_argument("--timeout-min", type=float, default=None, help="stop the session after this long (default 45 min; 0 = none, which is the default with --serve)")
    ap.add_argument("--deadline-min", type=float, default=40.0)
    ap.add_argument("--allow-proc", action="append", default=None,
                    help="a program allowed to have the card open, repeatable; the backend's own list always applies (cuda: moonlight; hip: gnome-shell, cursor)")
    ap.add_argument("--pdev", default="0000:03:00.0", help="hip: the PCI address of the card (the RX 9070 XT's)")
    ap.add_argument("--rocm-root", default="", help="hip: the ROCm the core's plugin is pointed at (default: the SDK the build was configured with)")
    ap.add_argument("--use-repo-tables", action="store_true", help="read the committed route table and claims (the post-promotion proof)")
    ap.add_argument("--cite", action="append", help="a receipt the session-local claim cites (outputs/receipts/<name>.json), repeatable")
    ap.add_argument("--reference", action="append", help="WORKLOAD=RECEIPT: the direct-drive run receipt whose digests the jobs of that workload are held to")
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--keep-text-cache", action="store_true",
                    help="leave the worker's text-cache entries alone (the default empties the family's directory so that c1 is a true miss; the judge expects that)")
    ap.add_argument("--serve", action="store_true",
                    help="no plan, no judge: start the core and the gateway under the lease and keep them until stopped (Ctrl-C, or SIGTERM to this process); "
                         "the committed route table and claim, the text cache kept, no time limit unless --timeout-min is given")
    ap.add_argument("--studio", action="store_true", help="with --serve: the gateway also serves the built studio (frontend/dist) on its own port")
    ap.add_argument("--provisional", action="store_true",
                    help="with --serve: serve under the session-local route and claim of the baseline's family (and its also_families) instead of the committed "
                         "tables: an experiment, for a family that has no entry on this cell yet; its clips are unqualified and the record says so")
    ap.add_argument("--routes", default="", help="a route table to run under instead of the repository's (the claims stay the repository's): an experiment, recorded "
                                                   "in the record as source 'custom', which the judge does not accept")
    ap.add_argument("--inner", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--session-dir", default="", help=argparse.SUPPRESS)
    ap.add_argument("--bin-dir", default="", help=argparse.SUPPRESS)
    args = ap.parse_args()
    args.baseline = str(Path(args.baseline).resolve())    # the record names it relative to the repository, so it must be a path under it
    try:
        args.backend = json.loads(Path(args.baseline).read_text(encoding="utf-8")).get("backend", "cuda")
    except (OSError, ValueError):
        ap.error(f"cannot read the baseline {args.baseline}")
    if args.backend not in VENDORS:
        ap.error(f"the baseline's backend is {args.backend!r}: this driver runs {sorted(VENDORS)}")
    vendor = VENDORS[args.backend]
    args.preset = args.preset or vendor["preset"]
    args.agent = args.agent or vendor["agent"]
    args.allow_proc = list(vendor["allow_proc"]) + list(args.allow_proc or [])
    if args.provisional and not args.serve:
        ap.error("--provisional only means something with --serve")
    if args.serve:
        args.keep_text_cache = args.no_judge = True
        args.use_repo_tables = not args.provisional
        # a Studio is started by a person at a desktop whose card also draws the desktop: an editor window that holds a small compute context
        # (obsidian does, a few hundred MiB) is no reason to refuse it. A plan session (the judged one) keeps the stricter list.
        for desktop_app in ("obsidian",):
            if desktop_app not in args.allow_proc:
                args.allow_proc.append(desktop_app)
        if args.timeout_min is None:
            args.timeout_min = 0.0                     # a server has no time limit of its own
        if args.studio and not (REPO / "frontend" / "dist" / "index.html").is_file() and not args.inner:
            print("SETUP: --studio needs the built studio: (cd frontend && npm ci && npm run build)")
            return 1
    elif args.studio:
        ap.error("--studio only means something with --serve")
    if args.timeout_min is None:
        args.timeout_min = 45.0
    if args.inner:
        return inner(args)
    if not args.python:
        args.python = sys.executable
    return outer(args)


if __name__ == "__main__":
    sys.exit(main())

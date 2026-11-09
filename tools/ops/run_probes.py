"""Run the CPU probe suite and write one verdict receipt.

The probes under tools/ops are the project's regression net. Running them one by one in a shell works but
leaves no durable evidence, so this runner selects them, runs each in its own process, and writes
``outputs/receipts/<stamp>_probe_sweep.json`` with the exit code and the tail of every run.

    python tools/ops/run_probes.py                 # every CPU probe git tracks
    python tools/ops/run_probes.py --wip           # also probes an agent has not committed yet
    python tools/ops/run_probes.py --only profile,model_list
    python tools/ops/run_probes.py --include-torch # also probes that import torch (CPU-side)
    python tools/ops/run_probes.py --node          # also the .mjs studio probes

No GPU context is opened: a probe that imports torch is skipped by default, and ``probe_int8_kernels`` is
always skipped because it launches HIP kernels (so are the two that start the engine's real worker). A
``probe_*.mjs`` that is only the helper of a python probe is skipped as a helper. The receipt's ``skipped`` list
names each one with its reason. The runner never edits anything; a red probe is reported, not repaired.

Every probe runs held back while the GPU queue is busy (Z-228, `gpu_yield.py`): a live lease in `Temp/gpu.lock` or a job in
`Temp/gpu_jobs/pending/` freezes the probe's whole process tree until both are gone, so the sweep never works beside a measured GPU
run. `--timeout` counts the seconds a probe ran, not the seconds it was held. Each result records `pauses` and `paused_s`, the
receipt's `yield` block the totals. A probe that FAILS while it was held is run once more and the second run is the verdict (a timing
probe cannot be suspended in the middle of its window and then judged: `probe_cpu_load` read red for that, 2026-10-31 09:14); the
entry keeps the first outcome under `rerun`. If the queue does not clear within `--yield-max-wait` (default 7200 s) the probe is stopped
and the sweep ends ABORTED with the probes after it not run. `--no-yield` runs unguarded (the receipt says `enabled: false`); without
psutil the sweep refuses and names it, it never goes unguarded silently.

Exit codes: 0 every probe passed, 1 a probe failed, 2 nothing was selected or the guard cannot run, 3 the sweep was aborted.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROBE_DIR = ROOT / "tools" / "ops"
RECEIPTS = ROOT / "outputs" / "receipts"

try:                                             # Z-283: the one reader for the bytes a probe judges
    import bytes_reader
except ImportError:                             # a checkout whose sibling is not importable: say so in the receipt
    sys.path.insert(0, str(PROBE_DIR))
    try:
        import bytes_reader
    except ImportError:
        bytes_reader = None                      # the sweep still runs; the receipt's reader block names the absence

# Probes that touch the card even without a top-level torch import (they load a model, launch kernels, or start the engine's
# real worker, which opens a device context: probe_manual_unload and probe_prompt_plus_coldstart assert the worker is ready and
# die on a host with no card, Z-240), or require a live interactive GUI window (probe_desktop_window.mjs requires a running
# WebView2 on port 9333).
ALWAYS_SKIP = {"probe_int8_kernels.py", "probe_prompt_plus.py", "probe_core_live.py", "probe_desktop_window.mjs", "probe_clip_length.mjs",
               "probe_manual_unload.py", "probe_prompt_plus_coldstart.py"}

# Files named probe_*.mjs that are not probes: a helper a python probe runs with an argument (a catalogue handoff, a request) and that
# answers `usage:` when run bare. The python probe that drives each is the probe; the sweep never runs the helper (Z-240).
HELPERS = {"probe_model_list.mjs", "probe_lora_route_truth_ui.mjs"}
TORCH_IMPORT = re.compile(r"^(?:import|from)\s+torch\b", re.M)
# A probe that awaits state.ensure_worker() starts the engine's real worker subprocess, and a host with no card cannot make it
# ready. The two that do are named in ALWAYS_SKIP (Z-240); this finds the next one by its call, so a new probe is not a red sweep.
REAL_WORKER = re.compile(r"\bawait\s+state\.ensure_worker\(")

# Probes that import torch for CPU-only tensor math: they stub out the fused-kernel import and never
# open a CUDA context, so they belong in the default sweep (a torch import alone does not mean GPU).
# probe_ltx_rope pins the LTX RoPE cache against a float64 ground truth and carries the SPLIT defect
# canary; leaving it out of the sweep is how it sailed past a failing assertion.
# Evidence run of 2026-11-09 (OpenCode, scratch tree, CPU only): the names below ran green with CUDA_VISIBLE_DEVICES and HIP_VISIBLE_DEVICES
# both set to -1 (and also to the empty string; a PowerShell assignment of an empty string DELETES the variable, so set them through the process
# environment). probe_upscale_plumbing.py reads the upscaler weights from ckpts read-only and needs ZETHUS_CKPTS_DIR when run from a scratch tree.
# probe_guide_conditioning.py and probe_ltx_dtype.py are NOT CPU only: both import backend/engine/shared/attention.py, whose line 25 calls
# torch.cuda.get_device_capability(None) at import, so they need the card visible and stay out of this set.
# probe_z642_first_block.py joins only in a tree that has 2e8245a3 (its H pin and G8 anchor were stale before).
CPU_ONLY_TORCH = {"probe_ltx_rope.py", "probe_h3_poststage_release.py", "probe_hip_precision.py", "probe_upscale_plumbing.py"}


def classify(path: Path) -> str:
    if path.name in ALWAYS_SKIP:
        return "gpu"
    if path.name in CPU_ONLY_TORCH:
        return "cpu"
    try:
        # Z-283: the source scan is a fold on the one reader (utf-8, errors=ignore), not a private idiom
        text = bytes_reader.read_source(path) if bytes_reader is not None else path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return "cpu"
    if REAL_WORKER.search(text):
        return "gpu"
    return "torch" if TORCH_IMPORT.search(text) else "cpu"


def last_meaningful_line(output: str) -> str:
    for line in reversed([line.strip() for line in output.splitlines() if line.strip()]):
        if re.search(r"pass|fail|verdict|green|red|error|traceback", line, re.IGNORECASE):
            return line[:160]
    return ""


def counts(output: str) -> str:
    pairs = re.search(r"(\d+)\s*PASS\s*/\s*(\d+)\s*FAIL", output, re.IGNORECASE)
    if pairs:
        text = f"{pairs.group(1)} pass / {pairs.group(2)} fail"
        known = re.search(r"/\s*(\d+)\s*XFAIL", output)          # Z-214: filed findings a probe expects to fail today
        if known and int(known.group(1)):
            text += f" / {known.group(1)} xfail"
        return text
    passes = len(re.findall(r"^\[PASS\]|^PASS\s", output, re.M))
    fails = len(re.findall(r"^\[FAIL\]|^FAIL\s", output, re.M))
    if passes or fails:
        return f"{passes} pass / {fails} fail"
    if re.search(r"\bALL PASS\b", output):
        return "all pass"
    return ""


def child_env() -> dict:
    """UTF-8 for the child's stdout/stderr.

    Probes print what they encoded/decoded (the IPC one round-trips 'héllo — üncode ✓'), and this console's
    default code page is cp1252, so a probe that echoes such text would die with UnicodeEncodeError instead of
    reporting its check. The runner's own output stays as it is.
    """
    env = dict(os.environ)
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("PYTHONUTF8", "1")
    return env


def load_gpu_yield():
    """The Z-228 module from this file's own directory: (module, None), or (None, why) when it cannot guard (an interpreter without
    psutil cannot suspend a process tree; a copy of this file away from tools/ops has no gpu_yield.py)."""
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    try:
        import gpu_yield
    except ImportError as exc:
        return None, f"gpu_yield.py cannot be imported ({exc})"
    if gpu_yield.psutil is None:
        return None, "psutil is not installed in this interpreter"
    return gpu_yield, None


def run_one(path: Path, timeout_s: int, gate: dict | None = None) -> dict:
    """One probe process: a python probe, or a studio `.mjs` through node. With a `gate` (Z-228: {"module", "temp", "poll", "max_wait",
    "log"}) it is held back while the GPU queue is busy and `timeout_s` counts the seconds it ran; the entry then says how often and
    how long it was held (`pauses`, `paused_s`, `pause_reasons`) and, if the queue never cleared, `expired`."""
    started = time.time()
    argv = ["node", str(path)] if path.suffix == ".mjs" else [sys.executable, str(path)]
    held: dict | None = None
    if gate is None:
        try:
            res = subprocess.run(argv, cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace",
                                 timeout=timeout_s, env=child_env())
            output = (res.stdout or "") + (res.stderr or "")
            code = res.returncode
        except FileNotFoundError:
            if argv[0] != "node":
                raise
            output, code = "node not found on PATH", -1
        except subprocess.TimeoutExpired:
            output = f"TIMEOUT after {timeout_s}s"
            code = -1
        elapsed = round(time.time() - started, 1)
    else:
        held = gate["module"].run_held(argv, temp=gate["temp"], poll=gate["poll"], max_wait=gate["max_wait"], timeout_s=timeout_s,
                                       log=gate.get("log"), cwd=str(ROOT), env=child_env(), stdout=subprocess.PIPE,
                                       stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
        output = (held["stdout"] or "") + (held["stderr"] or "")
        code = held["exit"] if held["exit"] is not None else -1
        if not held["started"]:
            output = "node not found on PATH" if argv[0] == "node" and "FileNotFoundError" in (held["error"] or "") else f"could not start: {held['error']}"
        elif held["timed_out"]:
            output = f"TIMEOUT after {timeout_s}s"
        elapsed = round(held["seconds"], 1)
    entry = {
        "probe": path.name,
        "exit": code,
        "verdict": "PASS" if code == 0 else "FAIL",
        "seconds": elapsed,
        "counts": counts(output),
        "last": last_meaningful_line(output),
        "tail": output.strip().splitlines()[-6:],
    }
    if held is not None:
        entry["pauses"], entry["paused_s"] = held["pauses"], held["paused_s"]
        if held["reasons"]:
            entry["pause_reasons"] = held["reasons"]
        if held["expired"]:
            entry["expired"] = True
            entry["verdict"] = "FAIL"
            entry["last"] = (f"the GPU queue held this probe for {held['paused_s']:.0f} s and --yield-max-wait ran out; "
                             "it was stopped and nothing was judged")
    return entry


def judge(path: Path, timeout_s: int, gate: dict | None) -> dict:
    """A probe's verdict. A probe that FAILED while the GPU queue was holding it was not measured fairly (a timing probe cannot be
    suspended in the middle of its window and then judged: `probe_cpu_load` read red for exactly that, 2026-10-31 09:14), so it is run
    once more and the second run is the verdict; the entry keeps the first outcome under `rerun`. A failure that was never held, a
    probe that passed, and a probe whose hold ran out are not run again."""
    entry = run_one(path, timeout_s, gate)
    if gate is None or entry["verdict"] != "FAIL" or not entry.get("pauses") or entry.get("expired"):
        return entry
    first = {key: entry[key] for key in ("exit", "verdict", "seconds", "counts", "last", "tail", "pauses", "paused_s")}
    again = run_one(path, timeout_s, gate)
    again["rerun"] = {"reason": "the first run failed while the GPU queue was holding it, so it was not judged on that run", "first": first}
    return again


def tracked_probe_names() -> set[str]:
    """The probes git knows about. A receipt should describe the committed tree, not an agent's scratch."""
    try:
        res = subprocess.run(["git", "ls-files", "--", "tools/ops"], cwd=str(ROOT),
                             capture_output=True, text=True, timeout=20)
        return {Path(line.strip()).name for line in (res.stdout or "").splitlines() if line.strip()}
    except Exception:
        return set()


def git_commit() -> str:
    try:
        res = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT),
                             capture_output=True, text=True, timeout=20)
        return (res.stdout or "").strip()
    except Exception:
        return ""


def write_receipt(payload: dict) -> Path:
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = RECEIPTS / f"{stamp}_probe_sweep.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the CPU probe suite and receipt the result")
    parser.add_argument("--only", default="", help="comma-separated substrings of probe names to run")
    parser.add_argument("--include-torch", action="store_true", help="also run probes that import torch")
    parser.add_argument("--node", action="store_true", help="also run the .mjs studio probes (needs node)")
    parser.add_argument("--wip", action="store_true",
                        help="also run probes git does not track yet (an agent's scratch; reported separately)")
    parser.add_argument("--timeout", type=int, default=300, help="per-probe timeout in seconds; the seconds a probe was held back by the GPU "
                                                                 "queue do not count (Z-228)")
    parser.add_argument("--no-receipt", action="store_true")
    parser.add_argument("--no-yield", action="store_true",
                        help="run the probes without the GPU queue guard (Z-228: by default a live lease or a queued job freezes the probe's "
                             "process tree until both are gone)")
    parser.add_argument("--yield-max-wait", type=float, default=7200.0, metavar="SECONDS",
                        help="the most seconds one probe may be held in all; past it the probe is stopped and the sweep ends ABORTED (default 7200)")
    parser.add_argument("--yield-poll", type=float, default=1.0, metavar="SECONDS", help="seconds between looks at the lease and the queue (default 1)")
    parser.add_argument("--yield-temp", default=None,
                        help="the directory holding gpu.lock and gpu_jobs/ (default: Temp/ of the checkout this runner belongs to, or $ZETHUS_GPU_TEMP)")
    args = parser.parse_args()

    wanted = [part.strip().lower() for part in args.only.split(",") if part.strip()]
    tracked = tracked_probe_names()
    probes = []
    skipped = []
    for path in sorted(PROBE_DIR.glob("probe_*.py")):
        kind = classify(path)
        if wanted and not any(part in path.name.lower() for part in wanted):
            continue
        if kind == "gpu" or (kind == "torch" and not args.include_torch):
            skipped.append({"probe": path.name, "reason": kind})
            continue
        if path.name not in tracked and not args.wip:
            skipped.append({"probe": path.name, "reason": "untracked (pass --wip to run)"})
            continue
        probes.append(path)

    node_probes = []
    if args.node:
        for path in sorted(PROBE_DIR.glob("probe_*.mjs")):
            if wanted and not any(part in path.name.lower() for part in wanted):        # --only filters the studio probes too (Z-240)
                continue
            if path.name in HELPERS:
                skipped.append({"probe": path.name, "reason": "helper"})
            elif path.name in ALWAYS_SKIP:
                skipped.append({"probe": path.name, "reason": "gpu"})
            else:
                node_probes.append(path)

    # the GPU queue guard (Z-228): every probe is held back while a lease or a job exists, unless the run opted out
    gate: dict | None = None
    yield_info: dict = {"enabled": False}
    if (probes or node_probes) and not args.no_yield:
        gy, why = load_gpu_yield()
        if gy is None:
            print(f"[sweep] the GPU queue guard cannot run: {why}. A sweep is CPU-heavy work and the quiet window is enforced for it "
                  "(Z-228); install psutil for this interpreter, or pass --no-yield to run the probes unguarded (the receipt says so)")
            return 2
        queue_temp = Path(args.yield_temp) if args.yield_temp else gy.shared_temp(ROOT)
        gate = {"module": gy, "temp": queue_temp, "poll": args.yield_poll, "max_wait": args.yield_max_wait,
                "log": lambda msg: print(f"[yield] {datetime.now().strftime('%H:%M:%S')} {msg}", flush=True)}
        yield_info = {"enabled": True, "temp": str(queue_temp), "poll_s": args.yield_poll, "max_wait_s": args.yield_max_wait}

    results = []
    aborted = None
    print(f"=== Zethus CPU probe sweep: {len(probes)} python + {len(node_probes)} node ===")
    if gate is not None:
        print(f"[yield] probes are held while {gate['temp']} holds a lease or a queued job (--no-yield opts out)")
    for path in [*probes, *node_probes]:
        result = judge(path, args.timeout, gate)
        results.append(result)
        notes = ""
        if result.get("pauses"):
            notes += f"  (held {result['paused_s']} s, {result['pauses']}x)"
        if result.get("rerun"):
            notes += "  (re-run: the first run failed while it was held)"
        print(f"[{result['verdict']:4}] {result['probe']:<34} {result['seconds']:>6.1f}s  "
              f"{result['counts'] or result['last']}{notes}")
        if result.get("expired"):                        # the queue is stuck: every later probe would be held as long again
            aborted = {"probe": result["probe"], "paused_s": result["paused_s"], "reasons": result.get("pause_reasons", []),
                       "reason": result["last"]}
            break

    failures = [result for result in results if result["verdict"] == "FAIL"]
    if gate is not None:
        yield_info.update(pauses=sum(r.get("pauses", 0) for r in results),
                          paused_s=round(sum(r.get("paused_s", 0.0) for r in results), 2),
                          probes_held=[r["probe"] for r in results if r.get("pauses")],
                          reruns=[r["probe"] for r in results if r.get("rerun")])
    payload = {
        "task": "CPU probe sweep",
        "commit": git_commit(),
        "when": datetime.now().astimezone().isoformat(timespec="seconds"),
        "verdict": "ABORTED" if aborted else ("PASS" if not failures else "FAIL"),
        "ran": len(results),
        "failed": len(failures),
        "results": results,
        "skipped": skipped,
        "node": bool(args.node),
        "include_wip": bool(args.wip),
        "yield": yield_info,
        # Z-283: the reader set this sweep's verdicts were produced with, named on the receipt itself
        "reader": bytes_reader.describe() if bytes_reader is not None else {
            "schema": None, "module": "tools/ops/bytes_reader.py",
            "note": "the shared reader is not importable in this tree, so the sweep fell back to its own idioms"},
    }
    if aborted:
        payload["aborted"] = aborted
    if not results:
        print("\n[no probes selected]")
        return 2
    print(f"\n[{len(results) - len(failures)}/{len(results)} PASS]")
    if failures:
        for result in failures:
            print(f"[FAIL] {result['probe']}: {result['last']}")
    if aborted:
        print(f"[ABORTED] the sweep stopped at {aborted['probe']}: {aborted['reason']}; the probes after it were not run")
    if not args.no_receipt:
        path = write_receipt(payload)
        print(f"[receipt] {path}")
    if aborted:
        return 3
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())

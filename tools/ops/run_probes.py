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
CPU_ONLY_TORCH = {"probe_ltx_rope.py"}


def classify(path: Path) -> str:
    if path.name in ALWAYS_SKIP:
        return "gpu"
    if path.name in CPU_ONLY_TORCH:
        return "cpu"
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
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


def run_one(path: Path, timeout_s: int) -> dict:
    started = time.time()
    try:
        res = subprocess.run([sys.executable, str(path)], cwd=str(ROOT), capture_output=True,
                             text=True, timeout=timeout_s, env=child_env())
        output = (res.stdout or "") + (res.stderr or "")
        code = res.returncode
    except subprocess.TimeoutExpired:
        output = f"TIMEOUT after {timeout_s}s"
        code = -1
    elapsed = round(time.time() - started, 1)
    return {
        "probe": path.name,
        "exit": code,
        "verdict": "PASS" if code == 0 else "FAIL",
        "seconds": elapsed,
        "counts": counts(output),
        "last": last_meaningful_line(output),
        "tail": output.strip().splitlines()[-6:],
    }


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
    parser.add_argument("--timeout", type=int, default=300, help="per-probe timeout in seconds")
    parser.add_argument("--no-receipt", action="store_true")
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

    results = []
    print(f"=== Zethus CPU probe sweep: {len(probes)} python + {len(node_probes)} node ===")
    for path in probes:
        result = run_one(path, args.timeout)
        results.append(result)
        print(f"[{result['verdict']:4}] {result['probe']:<34} {result['seconds']:>6.1f}s  "
              f"{result['counts'] or result['last']}")

    for path in node_probes:
        started = time.time()
        try:
            res = subprocess.run(["node", str(path)], cwd=str(ROOT), capture_output=True,
                                 text=True, timeout=args.timeout, env=child_env())
            output = (res.stdout or "") + (res.stderr or "")
            code = res.returncode
        except FileNotFoundError:
            output, code = "node not found on PATH", -1
        except subprocess.TimeoutExpired:
            output, code = f"TIMEOUT after {args.timeout}s", -1
        results.append({
            "probe": path.name,
            "exit": code,
            "verdict": "PASS" if code == 0 else "FAIL",
            "seconds": round(time.time() - started, 1),
            "counts": counts(output),
            "last": last_meaningful_line(output),
            "tail": output.strip().splitlines()[-6:],
        })
        last = results[-1]
        print(f"[{last['verdict']:4}] {last['probe']:<34} {last['seconds']:>6.1f}s  "
              f"{last['counts'] or last['last']}")

    failures = [result for result in results if result["verdict"] == "FAIL"]
    payload = {
        "task": "CPU probe sweep",
        "commit": git_commit(),
        "when": datetime.now().astimezone().isoformat(timespec="seconds"),
        "verdict": "PASS" if not failures else "FAIL",
        "ran": len(results),
        "failed": len(failures),
        "results": results,
        "skipped": skipped,
        "node": bool(args.node),
        "include_wip": bool(args.wip),
    }
    if not results:
        print("\n[no probes selected]")
        return 2
    print(f"\n[{len(results) - len(failures)}/{len(results)} PASS]")
    if failures:
        for result in failures:
            print(f"[FAIL] {result['probe']}: {result['last']}")
    if not args.no_receipt:
        path = write_receipt(payload)
        print(f"[receipt] {path}")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())

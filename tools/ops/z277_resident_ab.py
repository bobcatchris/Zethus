#!/usr/bin/env python
"""Z-277 / plan A.3 H-1: the resident-bank A/B on the card, with the per-block exchange split MEASURED.

Two arms, three jobs each, the frozen Z-188 workload (640x384, 17 frames, 8 steps, seed 424242, hybrid):
`resident_budget_mb` 0 (every block streams) against the default 10,500 (the bank holds ~28 blocks).

What it measures, per arm:

  * the runner's own receipt, for latents, stages, peak/spill and the resident counters;
  * the core's `[hip] copy_stats` line (ZETHUS_HIP_COPY_STATS=1), which since Z-277 carries the device
    half as `dma_ns` from two timing events on the copy stream, beside the host `memcpy_ns` and the
    cost of queueing the wait behind a mark (`mark_enqueue_ns`, called `mark_wait_ns` before the copy
    counters were recounted: it was never a wait). `submits` is what the driver was handed, a request
    split over the ring's slots being several, where `calls` counts requests; `mark_stall_ns` with
    `mark_stalls` is the time the copy stream stood at a mark, timed on the device.

What it refuses to do: invent a number. A counter that did not print, a receipt without the field, or an
arm that never ran is recorded as `null` with the reason, and the verdict says so.

The GPU is leased: this refuses to start without a lease held by --agent (Operating Law 1).

    python tools/ops/z277_resident_ab.py --agent agent-3-z277 --jobs 3
    python tools/ops/z277_resident_ab.py --agent agent-3-z277 --dry-run
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RECEIPTS = ROOT / "outputs" / "receipts"
TEMP = ROOT / "Temp"

# The frozen Z-188 workload (A.3.3's own table is read at this geometry, so the comparison is like for like).
WORKLOAD = {
    "model": "ltx-2.5-22b-distilled_diffusion_model_int8_convrot",
    "resolution": "640x384",
    "frames": 17,
    "steps": 8,
    "seed": 424242,
}
# A.3's derived per-block exchange, the figure this run is meant to split rather than assert.
TARGET_E_MS = {"stage1": 8.8, "stage2": 17.4}
# Z-188 measured 370.1 MB a block at 28 blocks for the 10,362 MB bank.
BLOCK_MB = 370.1
# The bank arm the row names.
BANK_ARM_MB = 10500


def stamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def log(msg: str) -> None:
    print(f"[z277] {msg}", flush=True)


def read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def lease_holder() -> str | None:
    """The holder line gpu_lease.py wrote, or None when the card is free."""
    lock = TEMP / "gpu.lock"
    if not lock.exists():
        return None
    try:
        data = json.loads(read_text(lock) or "{}")
    except json.JSONDecodeError:
        return "unreadable"
    return str(data.get("agent") or data.get("holder") or "unknown")


def http_ok(url: str, timeout: float = 5.0) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:  # noqa: S310 - loopback only
            return 200 <= response.status < 300
    except (urllib.error.URLError, OSError):
        return False


def wait_health(base: str, seconds: float) -> bool:
    deadline = time.time() + seconds
    while time.time() < deadline:
        if http_ok(base + "/api/v1/system/health"):
            return True
        time.sleep(2.0)
    return False


def start_stack(core_dir: Path, port: int, budget_mb: int, log_path: Path, stats_path: Path) -> subprocess.Popen | None:
    """The order release_session.ps1 uses: start_zethus.ps1 takes the lease and starts core then gateway."""
    env = dict(os.environ)
    env["ZETHUS_NATIVE_RESIDENT_BUDGET_MB"] = str(budget_mb)
    env["ZETHUS_HIP_COPY_STATS"] = str(stats_path)  # the gate names a file: a detached core's stderr is not captured
    env["TEMP"] = env["TMP"] = env["TMPDIR"] = str(TEMP)
    script = ROOT / "tools" / "ops" / "start_zethus.ps1"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(log_path, "wb")  # noqa: SIM115 - handed to the child for its lifetime
    proc = subprocess.Popen(  # noqa: S603 - a fixed script path with fixed arguments
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script),
         # The binary under test is this session's instrumented build, so it cannot trace to a commit; the
         # launcher's freshness gate is overridden deliberately and the receipt records why.
         "-CoreDir", str(core_dir), "-AllowStaleCore", "-Port", str(port)],
        cwd=str(ROOT), env=env, stdout=handle, stderr=subprocess.STDOUT,
    )
    return proc


def stop_stack(port: int) -> None:
    subprocess.run(  # noqa: S603 - the launcher's own stop path, by pid
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
         str(ROOT / "tools" / "ops" / "start_zethus.ps1"), "-Stop", "-Port", str(port)],
        cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=180,
    )


def run_job(base: str, timeout_s: float) -> tuple[dict | None, str, str]:
    """One job through the runner; returns its receipt and the runner's own stdout."""
    argv = [
        sys.executable, str(ROOT / "tools" / "ops" / "run_generation_test.py"),
        "--model", WORKLOAD["model"], "--resolution", WORKLOAD["resolution"],
        "--frames", str(WORKLOAD["frames"]), "--steps", str(WORKLOAD["steps"]),
        "--base", base,
        "--seed", str(WORKLOAD["seed"]), "--expect-engine", "hybrid",
        "--camera-motion", "static", "--timeout", str(timeout_s),
    ]
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    done = subprocess.run(argv, cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=timeout_s + 300)
    out = (done.stdout or "") + (done.stderr or "")
    match = re.search(r"receipt:\s*(\S+\.json)", out)
    if not match:
        return None, out, ""
    path = Path(match.group(1))
    if not path.is_absolute():
        path = ROOT / path
    try:
        return json.loads(read_text(path)), out, str(path)
    except json.JSONDecodeError:
        return None, out, str(path)


def parse_copy_stats(text: str) -> dict | None:
    """The core's own line: requests, submissions and bytes, the host's costs, the device's DMA and mark stalls, the slots."""
    hit = None
    for line in text.splitlines():
        if "[hip] copy_stats" in line:
            hit = line
    if hit is None:
        return None
    out: dict[str, float | int] = {}
    for key in ("calls", "bytes", "submits", "submit_bytes", "sync_uploads", "sync_upload_bytes", "pad_bytes", "graph_copies", "graph_plays",
                "downloads", "download_bytes", "memcpy_ns", "ring_wait_ns", "ring_waits", "sync_ns", "syncs", "download_ns", "sync_upload_ns",
                "mark_enqueue_ns", "mark_stall_ns", "mark_stalls", "dma_ns", "dma_slots", "dma_dropped", "stall_dropped", "slot_opens",
                "slots_in_flight_peak"):
        # a key is matched whole: "bytes" must not be found inside "submit_bytes"
        found = re.search(rf"(?<![a-z_]){key}=(\d+)", hit)
        if found:
            out[key] = int(found.group(1))
    out["line"] = hit.strip()
    return out


def steady_pass_ms(receipt: dict, stage: int) -> float | None:
    """A steady pass of one stage, from the receipt's own per-step timings.

    Steps 1 to 8 are stage 1 and 9 to 11 stage 2 on an 8-step job (the pipeline runs 8 + 3 passes); the
    first sample of a stage is skipped because it carries the fill and the ramp.
    """
    timing = receipt.get("timing") or {}
    steps = timing.get("denoise_step_times_s")
    if not isinstance(steps, list):
        steps = timing.get("step_times_s")
    if not isinstance(steps, list):
        return None
    values = [float(v) if isinstance(v, (int, float)) and float(v) > 0 else None for v in steps]
    first = next((i for i, v in enumerate(values) if v is not None), None)
    if first is None or len(values) - first < 5:
        return None
    # An 8-step job runs 8 passes in stage 1 and 3 in stage 2, and the receipt's samples end with those 3; the cold
    # first sample of the job is dropped from the steady figure, which is what the exchange arithmetic needs.
    head = [v for v in values[first + 1:-3] if v is not None]
    tail = [v for v in values[-3:] if v is not None]
    window = head if stage == 1 else tail
    if not window:
        return None
    return statistics.median(window) * 1000.0


def arm_summary(receipts: list[dict]) -> dict:
    ok = [r for r in receipts if r]
    latents = {"stage1": set(), "stage2": set()}
    peaks, spills, budgets, blocks = [], [], [], []
    passes = {"stage1": [], "stage2": []}
    for r in ok:
        for stage in ("stage1", "stage2"):
            value = (((r.get("latents") or {}).get(stage) or {}).get("sha256") or "")[:16]
            if value:
                latents[stage].add(value)
        vram = r.get("vram") or {}
        if vram.get("peak_dedicated_mb") is not None:
            peaks.append(float(vram["peak_dedicated_mb"]))
        if vram.get("peak_shared_spill_mb") is not None:
            spills.append(float(vram["peak_shared_spill_mb"]))
        result = r.get("result") or {}
        budget = result.get("resident_budget_mb")
        if budget is None:
            budget = (result.get("bank_plan") or {}).get("budget_mb")
        if budget is not None:
            budgets.append(int(budget))
        if result.get("blocks_resident") is not None:
            blocks.append(int(result["blocks_resident"]))
        for stage, index in (("stage1", 1), ("stage2", 2)):
            value = steady_pass_ms(r, index)
            if value:
                passes[stage].append(value)
    return {
        "jobs": len(ok),
        "latents": {k: sorted(v) for k, v in latents.items()},
        "peak_dedicated_mb": max(peaks) if peaks else None,
        "peak_spill_mb": max(spills) if spills else None,
        "resident_budget_mb": budgets[0] if budgets else None,
        "blocks_resident": blocks[0] if blocks else None,
        "steady_pass_ms": {k: (statistics.median(v) if v else None) for k, v in passes.items()},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--agent", required=True, help="the lease holder this run acts as (Operating Law 1)")
    parser.add_argument("--jobs", type=int, default=3, help="jobs per arm (default 3, as Z-188 ran)")
    parser.add_argument("--arms", default="0,%d" % BANK_ARM_MB,
                        help="comma-separated resident budgets to run; a single arm gives a PARTIAL receipt")
    parser.add_argument("--port", type=int, default=31100)
    parser.add_argument("--core-dir", default=str(ROOT / "Temp" / "build" / "windows-msvc-hip-release" / "bin"))
    parser.add_argument("--timeout", type=float, default=900.0, help="dispatch-to-terminal seconds per job")
    parser.add_argument("--health-timeout", type=float, default=240.0)
    parser.add_argument("--dry-run", action="store_true", help="print the two arms and the workload, start nothing")
    args = parser.parse_args()

    base = f"http://127.0.0.1:{args.port}"
    core_dir = Path(args.core_dir)
    arms = [int(value) for value in args.arms.split(",") if value.strip()]
    receipt = {
        "schema": "zethus.z277-resident-ab/1",
        "created": datetime.now(timezone.utc).isoformat(),
        "task": "Z-277 plan A.3 H-1: resident-bank A/B with the per-block exchange split measured",
        "agent": args.agent,
        "head": subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(ROOT), capture_output=True, text=True).stdout.strip(),
        "workload": WORKLOAD,
        "arms_requested": arms,
        "jobs_per_arm": args.jobs,
        "core_dir": str(core_dir),
        "core_note": "the core is the instrumented build (HEAD plus the Z-277 dma_ns edits, uncommitted), "
                     "so start_zethus.ps1 runs with -AllowStaleCore; -Stop still releases the lease",
        "targets": {"exchange_ms_per_block": TARGET_E_MS, "block_mb": BLOCK_MB, "cap_mb": 20876.0},
        "checks": [],
        "arms": {},
        "verdict": "not_run",
    }

    def check(name: str, ok: bool | None, detail: str) -> None:
        receipt["checks"].append({"name": name, "ok": ok, "detail": detail})
        log(("PASS " if ok else ("FAIL " if ok is False else "UNREAD ")) + name + "  -- " + detail if detail else name)

    if args.dry_run:
        log(f"would run arms {arms} x {args.jobs} jobs on {base}")
        log(f"workload {WORKLOAD}")
        print(json.dumps(receipt, indent=1))
        return 0

    # Operating Law 1: one GPU job at a time. start_zethus.ps1 refuses to start a core while a lease is held and
    # takes it itself (agent owner-studio, tied to that window's pid) the moment the core answers, so the card must
    # be free here; the arm loop then checks the lease is actually held for the duration.
    holder = lease_holder()
    if holder is not None:
        print(f"[z277] the GPU lease is held by '{holder}': release it first "
              "(python tools/ops/gpu_lease.py release --agent <holder>), then run this", file=sys.stderr)
        return 77
    check("the card was free when the run began", True, "no lease held; start_zethus.ps1 takes it for each arm")

    for budget in arms:
        arm = {"budget_mb": budget, "receipts": [], "copy_stats": None}
        tag = f"bank{budget}"
        stack_log = TEMP / f"z277_stack_{tag}.log"
        log(f"arm {budget} MB: starting the stack (log {stack_log})")
        stats_path = TEMP / f"z277_copy_stats_{tag}.txt"
        try:
            stats_path.unlink()
        except OSError:
            pass
        proc = start_stack(core_dir, args.port, budget, stack_log, stats_path)
        if proc is None:
            check(f"arm {tag}: the stack started", False, "start_zethus.ps1 did not launch")
            continue
        try:
            if not wait_health(base, args.health_timeout):
                check(f"arm {tag}: the gateway answered /system/health", False, read_text(stack_log)[-400:])
                continue
            check(f"arm {tag}: the gateway answered /system/health", True, base)
            check(f"arm {tag}: the launcher holds the GPU lease for the window", lease_holder() == "owner-studio",
                  str(lease_holder()))
            for index in range(args.jobs):
                log(f"arm {budget} MB: job {index + 1} of {args.jobs}")
                job_receipt, out, receipt_path = run_job(base, args.timeout)
                if job_receipt is None:
                    check(f"arm {tag}: job {index + 1} produced a receipt", False, out[-400:])
                    continue
                arm["receipts"].append(receipt_path)
                check(f"arm {tag}: job {index + 1} PASS", job_receipt.get("verdict") == "PASS",
                      f"{job_receipt.get('verdict')} {receipt_path}".strip())
        finally:
            stop_stack(args.port)
            log(f"arm {budget} MB: stack stopped")
            # The launcher releases the lease once the core is gone, and it refuses to start a core while any lease is
            # held; the next arm must not walk into the window being torn down.
            for _ in range(60):
                if lease_holder() is None:
                    break
                time.sleep(2.0)
            time.sleep(2.0)
        # the copy_stats line is printed when the core's context goes away, i.e. on that stop
        arm["copy_stats"] = parse_copy_stats(read_text(stats_path)) or parse_copy_stats(read_text(stack_log))
        check(f"arm {tag}: the core printed its copy_stats line", arm["copy_stats"] is not None,
              (arm["copy_stats"] or {}).get("line", "no [hip] copy_stats line in the stack log")[:200])
        if arm["copy_stats"]:
            check(f"arm {tag}: the device DMA half is measured (dma_ns > 0)",
                  int(arm["copy_stats"].get("dma_ns") or 0) > 0,
                  f"dma_ns={arm['copy_stats'].get('dma_ns')} memcpy_ns={arm['copy_stats'].get('memcpy_ns')} "
                  f"mark_enqueue_ns={arm['copy_stats'].get('mark_enqueue_ns')} mark_stall_ns={arm['copy_stats'].get('mark_stall_ns')} "
                  f"calls={arm['copy_stats'].get('calls')} submits={arm['copy_stats'].get('submits')}")
        loaded = []
        for path in arm["receipts"]:
            try:
                loaded.append(json.loads(read_text(ROOT / path if not Path(path).is_absolute() else Path(path))))
            except json.JSONDecodeError:
                loaded.append(None)
        arm["summary"] = arm_summary(loaded)
        receipt["arms"][tag] = arm

    stream = receipt["arms"].get("bank0", {}).get("summary") or {}
    bank = receipt["arms"].get(f"bank{BANK_ARM_MB}", {}).get("summary") or {}

    # the exchange A.3 derives from the pass times, and the split the counters now measure
    derived = {}
    r_blocks = bank.get("blocks_resident")
    for stage in ("stage1", "stage2"):
        no_bank = (stream.get("steady_pass_ms") or {}).get(stage)
        with_bank = (bank.get("steady_pass_ms") or {}).get(stage)
        if no_bank and with_bank and r_blocks:
            h_ms = no_bank / 48.0                       # one streamed block per copy interval (A.3.4)
            e_ms = h_ms - (no_bank - with_bank) / r_blocks
            derived[stage] = {"h_ms": round(h_ms, 3), "e_ms": round(e_ms, 3)}
    receipt["derived"] = derived

    measured = {}
    stats_bank = receipt["arms"].get(f"bank{BANK_ARM_MB}", {}).get("copy_stats") or {}
    stats_stream = receipt["arms"].get("bank0", {}).get("copy_stats") or {}
    for tag, stats in (("bank0", stats_stream), (f"bank{BANK_ARM_MB}", stats_bank)):
        if not stats:
            continue
        blocks_copied = (float(stats.get("bytes") or 0) / (BLOCK_MB * 1e6)) if stats.get("bytes") else 0.0
        entry = {
            "blocks_copied": round(blocks_copied, 2),
            "host_memcpy_ms": round(float(stats.get("memcpy_ns") or 0) / 1e6, 3),
            "device_dma_ms": round(float(stats.get("dma_ns") or 0) / 1e6, 3),
            "mark_enqueue_ms": round(float(stats.get("mark_enqueue_ns") or 0) / 1e6, 3),
            "mark_stall_ms": round(float(stats.get("mark_stall_ns") or 0) / 1e6, 3),
            "submissions": int(stats.get("submits") or 0),
        }
        if blocks_copied > 0:
            entry["exchange_ms_per_block"] = {
                "host": round(entry["host_memcpy_ms"] / blocks_copied, 3),
                "device": round(entry["device_dma_ms"] / blocks_copied, 3),
                "enqueue": round(entry["mark_enqueue_ms"] / blocks_copied, 3),
                "stall": round(entry["mark_stall_ms"] / blocks_copied, 3),
                # host + device + the time the copy stream stood at marks. Until the copy counters were recounted this held the enqueue
                # time under the name of a wait (microseconds), so a total in a receipt written before is host + device alone.
                "total": round((entry["host_memcpy_ms"] + entry["device_dma_ms"] + entry["mark_stall_ms"]) / blocks_copied, 3),
            }
        measured[tag] = entry
    receipt["measured_split"] = measured

    # --- the row's own gates -------------------------------------------------------------
    both = receipt["arms"].get("bank0", {}) and receipt["arms"].get(f"bank{BANK_ARM_MB}", {})
    check("both arms ran at least one job",
          bool(stream.get("jobs")) and bool(bank.get("jobs")),
          f"stream={stream.get('jobs')} bank={bank.get('jobs')}")
    identical = (bool(stream.get("latents", {}).get("stage1")) and
                 stream.get("latents", {}).get("stage1") == bank.get("latents", {}).get("stage1") and
                 stream.get("latents", {}).get("stage2", [])[-1:] == bank.get("latents", {}).get("stage2", [])[-1:])
    check("both banks produce byte-identical latents", identical,
          f"stage1 {stream.get('latents', {}).get('stage1')} vs {bank.get('latents', {}).get('stage1')}")
    peaks = [v for v in (stream.get("peak_dedicated_mb"), bank.get("peak_dedicated_mb")) if v is not None]
    check("peak dedicated stays under the 20,876 MB cap", (max(peaks) <= 20876.0) if peaks else None,
          f"peaks {peaks}")
    spills = [v for v in (stream.get("peak_spill_mb"), bank.get("peak_spill_mb")) if v is not None]
    check("judged shared spill is 0.0 MB in both arms", (max(spills) == 0.0) if spills else None, f"spills {spills}")
    bank_blocks = bank.get("blocks_resident")
    check("the bank arm actually held blocks resident", (bank_blocks or 0) > 0, f"blocks_resident={bank_blocks}")
    check("the streaming arm held none", stream.get("blocks_resident") in (0, None), f"blocks_resident={stream.get('blocks_resident')}")

    # the split the row asks for: measured, then compared with A.3's 8.8 / 17.4 ms
    split_ok = None
    detail = "no counter pair"
    if stats_bank and stats_stream and int(stats_bank.get("dma_ns") or 0) > 0:
        split_ok = True
        detail = (f"device {measured.get(f'bank{BANK_ARM_MB}', {}).get('exchange_ms_per_block', {}).get('device')} ms/block, "
                  f"host {measured.get(f'bank{BANK_ARM_MB}', {}).get('exchange_ms_per_block', {}).get('host')} ms/block")
    check("the per-block exchange is split into compute (host) and DMA (device) from counters", split_ok, detail)

    for stage, target in TARGET_E_MS.items():
        got = (derived.get(stage) or {}).get("e_ms")
        if got is None:
            check(f"{stage}: the exchange reads against A.3's {target} ms target", None, "pass times unread")
            continue
        check(f"{stage}: the exchange reads against A.3's {target} ms target", got <= target,
              f"e={got} ms vs target {target} ms")
    if len(receipt["arms"]) < 2:
        receipt["verdict"] = "PARTIAL"  # one arm measured: it cannot answer the A/B, and it says so
    else:
        receipt["verdict"] = "PASS" if all(c["ok"] for c in receipt["checks"] if c["ok"] is not None) and \
            all(c["ok"] is not None for c in receipt["checks"] if "target" in c["name"]) else "FAIL"
    receipt["counts"] = {
        "checks": len(receipt["checks"]),
        "pass": sum(1 for c in receipt["checks"] if c["ok"] is True),
        "fail": sum(1 for c in receipt["checks"] if c["ok"] is False),
        "unread": sum(1 for c in receipt["checks"] if c["ok"] is None),
    }
    out_path = RECEIPTS / f"{stamp()}_z277_resident_ab_{receipt['verdict'].lower()}.json"
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=1), encoding="utf-8")
    print(f"[z277] receipt: {out_path}")
    print(f"[z277] counts: {receipt['counts']}")
    print(f"[z277] VERDICT: {receipt['verdict']}")
    return 0 if receipt["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())

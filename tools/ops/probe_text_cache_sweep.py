"""Z-197 C1's card leg: the text pre-stage trim and the cache's cap, read off real hybrid jobs.

C1 lands three things (parts 1-2, `27eb8d2`, probe `1c5696d`): the trimmed staged text (only the real
`mask.sum()` rows plus the mask), the in-place stack, and a bounded `Temp/ipc_text_cache/` with LRU
eviction (`ZETHUS_TEXT_CACHE_MB`, default 2,048). The probe proves the code on the CPU; this proves the
run: for each seed it starts one gateway job on a hybrid family, waits for the terminal event, and reads
what the pre-stage reported -

  result.staging.text_hidden_states.bytes   what was actually staged (the trim's own number)
  result.staging.negative_text_hidden_states.bytes
  result.staging.text_cache.evicted         what the commit pushed out of the cache
  result.prestage_breakdown.phases_ms       where the pre-stage's time went

- and after every job it measures `Temp/ipc_text_cache/` on disk. The assertions are the row's exit
  condition: the staged bytes are the *trimmed* shape (below the untrimmed baseline the row records) and
  the directory stays inside its cap across the sweep.

Usage (needs the card, so it checks the lease first and refuses while another agent holds it):

  python tools/ops/probe_text_cache_sweep.py --family ltx25_distilled --seeds 3 --frames 17
  python tools/ops/probe_text_cache_sweep.py --family h3_fasth3_omni --seeds 3

Exit codes: 0 all checks pass, 1 a check failed, 3 the lease is held by someone else (nothing started).
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[2]
GATEWAY = os.environ.get("ZETHUS_GATEWAY", "http://127.0.0.1:31100")
CACHE = ROOT / "Temp" / "ipc_text_cache"
RECEIPTS = ROOT / "outputs" / "receipts"

# The row's own baselines (Z-197 C1): an untrimmed LTX entry writes one f32 [1024, 3840, 49] tensor of
# 770,707,624 bytes and takes ~2.2 s; H3's staged text is 307,288 bytes.
UNTRIMMED_LTX_BYTES = 770_707_624
H3_STAGED_BYTES = 307_288


def lease_holder() -> str | None:
    """The lease file's holder, or None when the card is free (the same file gpu_lease.py writes)."""
    lock = ROOT / "Temp" / "gpu.lock"
    if not lock.exists():
        return None
    try:
        data = json.loads(lock.read_text(encoding="utf-8"))
    except Exception:
        return "unreadable lease"
    return f"{data.get('agent', '?')} on {data.get('task', '?')}"


def cache_bytes() -> int:
    total = 0
    if CACHE.is_dir():
        for path in CACHE.rglob("*"):
            if path.is_file():
                try:
                    total += path.stat().st_size
                except OSError:
                    pass
    return total


def post(path: str, body: dict) -> dict:
    request = urllib.request.Request(GATEWAY + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.loads(response.read())


def job(job_id: str) -> dict:
    with urllib.request.urlopen(f"{GATEWAY}/api/v1/jobs/{job_id}", timeout=30) as response:
        return json.loads(response.read())


def run_one(body: dict, timeout_s: float) -> dict:
    started = post("/api/v1/generate", body)
    job_id = started["job_id"]
    deadline = time.time() + timeout_s
    terminal = None
    while time.time() < deadline:
        time.sleep(4)
        try:
            record = job(job_id)
        except Exception:
            continue
        if record.get("status") in ("completed", "failed", "cancelled"):
            terminal = record
            break
    if terminal is None:
        raise RuntimeError(f"job {job_id} did not end within {timeout_s:.0f} s")
    result = terminal.get("result") or {}
    staging = result.get("staging") or {}
    hidden = staging.get("text_hidden_states") or {}
    negative = staging.get("negative_text_hidden_states") or {}
    text_cache = staging.get("text_cache") or {}
    return {
        "job_id": job_id,
        "status": terminal.get("status"),
        "seconds": result.get("duration_s"),
        "staged_bytes": hidden.get("bytes"),
        "staged_shape": hidden.get("shape"),
        "negative_bytes": negative.get("bytes"),
        "cache_evicted": text_cache.get("evicted") or [],
        "prestage_phases_ms": (result.get("prestage_breakdown") or {}).get("phases_ms"),
        "cache_on_disk_bytes": cache_bytes(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Z-197 C1's card leg: the trim and the cache's cap")
    parser.add_argument("--family", default="ltx25_distilled", help="the hybrid family to drive")
    parser.add_argument("--model", default=None, help="the checkpoint id (default: the family's first runnable)")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--frames", type=int, default=17)
    parser.add_argument("--resolution", default="256x160")
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--timeout-s", type=float, default=600.0)
    parser.add_argument("--gateway", default=None,
                        help="the gateway base URL (default: $ZETHUS_GATEWAY, else 127.0.0.1:31100)")
    args = parser.parse_args()
    global GATEWAY
    if args.gateway:
        GATEWAY = args.gateway.rstrip('/')

    holder = lease_holder()
    if holder:
        print(f"[refused] the card is held by {holder}: nothing started, run again when it is free", flush=True)
        return 3

    model = args.model
    if model is None:
        with urllib.request.urlopen(f"{GATEWAY}/api/v1/models", timeout=30) as response:
            catalogue = json.loads(response.read())
        for entry in catalogue.get("models", []):
            if entry.get("engine_family") == args.family and entry.get("runnable"):
                model = entry["model_id"]
                break
    if model is None:
        print(f"[refused] no runnable checkpoint for {args.family}", flush=True)
        return 3

    cap = int((CACHE.parent / "ipc_text_cache").exists() and _cap_from_env() or 0)
    results = []
    for seed in range(args.seeds):
        body = {"prompt": f"a subject study, take {seed + 1}", "model_id": model,
                "resolution": args.resolution, "frames": args.frames, "steps": args.steps, "seed": 1000 + seed}
        try:
            record = run_one(body, args.timeout_s)
        except Exception as error:  # noqa: BLE001 - the receipt records the failure
            record = {"status": "error", "error": str(error), "cache_on_disk_bytes": cache_bytes()}
        results.append({"seed": 1000 + seed, **record})
        print(f"[seed {1000 + seed}] {json.dumps(record)}", flush=True)

    checks = []
    baselines = {770_707_624: "an untrimmed LTX entry (the row's own baseline)"}
    for entry in results:
        if entry.get("status") != "completed":
            checks.append({"name": f"job {entry.get('job_id')} completed", "pass": False, "detail": entry.get("error")})
            continue
        staged = entry.get("staged_bytes")
        checks.append({"name": f"seed {entry['seed']}: the staged text is the trimmed shape",
                       "pass": staged is not None and (staged < UNTRIMMED_LTX_BYTES if args.family.startswith("ltx")
                                                       else staged == H3_STAGED_BYTES),
                       "detail": f"{staged} bytes (untrimmed LTX is {UNTRIMMED_LTX_BYTES})"})
    if cap:
        over = [entry for entry in results if (entry.get("cache_on_disk_bytes") or 0) > cap]
        checks.append({"name": "the cache stayed inside its cap across the sweep",
                       "pass": not over, "detail": f"cap {cap} B; peak "
                       f"{max((entry.get('cache_on_disk_bytes') or 0) for entry in results)} B"})
    evicted = sum(len(entry.get("cache_evicted") or []) for entry in results)
    failed = [check for check in checks if not check["pass"]]

    RECEIPTS.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    receipt = RECEIPTS / f"{stamp}_z197_text_cache_sweep.json"
    receipt.write_text(json.dumps({
        "schema": "zethus.receipt.z197_text_cache_sweep/1",
        "task": "Z-197 C1 card leg", "agent": "DeepSeek-Harness (Agent-Native-Kernels)",
        "family": args.family, "model": model, "seeds": args.seeds,
        "cap_bytes": cap, "evicted_entries": evicted,
        "verdict": "PASS" if not failed else "FAIL",
        "checks": checks, "results": results,
    }, indent=1), encoding="utf-8")
    print(f"\n{len(checks) - len(failed)}/{len(checks)} checks PASS -> {receipt.name}", flush=True)
    return 0 if not failed else 1


def _cap_from_env() -> int:
    import os
    try:
        return int(float(os.environ.get("ZETHUS_TEXT_CACHE_MB", "2048")) * 1024 * 1024)
    except ValueError:
        return 2048 * 1024 * 1024


if __name__ == "__main__":
    sys.exit(main())

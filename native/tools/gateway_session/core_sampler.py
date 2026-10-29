"""Poll the OS GPU counters beside a native core and record that process's own dedicated and shared figures.

usage: core_sampler.py PID OUT.jsonl [SECONDS]
The gateway's guard and the runner's VRAM summary sample the engine WORKER process; in a native or hybrid job the
card is used by the CORE process, so this reads the core's own counters (through gpu_lease.py status --json, the
repo's one reader of the WDDM per-process counters) about every 5 s for up to SECONDS (default 1800). Peak figures ride on
every row. No GPU is touched by this script."""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CORE_PID = int(sys.argv[1])
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "Temp" / "gateway_session" / "core_samples.jsonl"
OUT.parent.mkdir(parents=True, exist_ok=True)

deadline = time.time() + (float(sys.argv[3]) if len(sys.argv) > 3 else 1800.0)
peak_dedicated = 0.0
peak_shared = 0.0
with OUT.open("w", encoding="utf-8") as fh:
    while time.time() < deadline:
        res = subprocess.run([sys.executable, str(ROOT / "tools" / "ops" / "gpu_lease.py"), "status", "--json"],
                             capture_output=True, text=True, cwd=str(ROOT))
        try:
            payload = json.loads(res.stdout)
        except ValueError:
            payload = {}
        core = next((r for r in payload.get("gpu_holders", []) if r["pid"] == CORE_PID), None)
        row = {"t": round(time.time(), 1),
               "core_dedicated_mb": None if core is None else round(core["dedicated_mb"], 1),
               "core_shared_mb": None if core is None else round(core["shared_mb"], 1)}
        if row["core_dedicated_mb"]:
            peak_dedicated = max(peak_dedicated, row["core_dedicated_mb"])
        if row["core_shared_mb"]:
            peak_shared = max(peak_shared, row["core_shared_mb"])
        row["peak_core_dedicated_mb"] = peak_dedicated
        row["peak_core_shared_mb"] = peak_shared
        fh.write(json.dumps(row) + "\n")
        fh.flush()
        time.sleep(5)
print("peak core dedicated MB:", peak_dedicated, "| peak core shared MB:", peak_shared)

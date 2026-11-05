#!/usr/bin/env python3
"""Run seeded mutants for Probes 2 to 8 in the Z-376 mutation sweep."""
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BELOW_NORMAL = 0x00004000

def run_cmd(cmd):
    return subprocess.run(
        cmd,
        cwd=ROOT,
        capture_output=True,
        text=True,
        creationflags=BELOW_NORMAL
    )

def test_mutant(target_rel_path, edits, probe_cmd):
    target = ROOT / target_rel_path
    if not target.is_file():
        return "FILE_NOT_FOUND", f"Target file missing: {target_rel_path}"
    original_text = target.read_text(encoding="utf-8")
    for old, new in edits:
        cnt = original_text.count(old)
        if cnt != 1:
            return "NOT_APPLIED", f"Anchor occurs {cnt} times (wanted 1): {old[:50]!r}"
    
    mutated = original_text
    for old, new in edits:
        mutated = mutated.replace(old, new, 1)
    
    try:
        target.write_text(mutated, encoding="utf-8")
        res = run_cmd(probe_cmd)
        if res.returncode != 0:
            lines = [l for l in (res.stdout + res.stderr).splitlines() if "FAIL" in l or "Error" in l or "exit" in l]
            reason = lines[0] if lines else f"exit {res.returncode}"
            return "KILLED", reason
        else:
            return "SURVIVED", "Probe passed (exit 0) with seeded mutant"
    finally:
        target.write_text(original_text, encoding="utf-8")

def main():
    results = []

    # --- Probe 5: probe_attention_telemetry_ui.mjs ---
    p5_cmd = ["node", "tools/ops/probe_attention_telemetry_ui.mjs"]
    p5_mutants = [
        ("M01-h3-auto-to-flash", "backend/app/config.py",
         [('ATTENTION_FAMILY_AUTO = {"h3_eros": "veda", "h3_fl2va": "veda", "h3_fasth3_omni": "vsa"}',
           'ATTENTION_FAMILY_AUTO = {"h3_eros": "flash", "h3_fl2va": "veda", "h3_fasth3_omni": "vsa"}')]),
        ("M02-chip-label-diverge", "frontend/src/lib/engineSettings.ts",
         [('case "veda":\n      return "Veda (Sparse)";',
           'case "veda":\n      return "Veda";')]),
        ("M03-mean-step-time", "frontend/src/lib/shotTiming.ts",
         [("  const steady = clean.length > 1 ? clean.slice(1) : clean;",
           "  const steady = clean;  // mutant: do not drop cold first step")]),
    ]
    for name, file, edits in p5_mutants:
        t0 = time.time()
        status, detail = test_mutant(file, edits, p5_cmd)
        dt = time.time() - t0
        results.append(("probe_attention_telemetry_ui.mjs", name, status, detail, dt))
        print(f"[{status}] {name} on probe_attention_telemetry_ui.mjs ({dt:.1f}s): {detail[:90]}")

    print("\n--- SUMMARY OF RUNS ---")
    for p, n, s, d, dt in results:
        print(f"{p:32} | {n:32} | {s:10} | {dt:4.1f}s | {d[:60]}")

if __name__ == "__main__":
    main()

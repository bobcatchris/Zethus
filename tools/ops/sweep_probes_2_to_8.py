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

    # --- Probe 3: probe_block_bytes_option.mjs ---
    p3_cmd = ["node", "tools/ops/probe_block_bytes_option.mjs"]
    p3_mutants = [
        ("M01-default-true", "frontend/src/store/useSettingsStore.ts",
         [("      teacacheEnabled: false,\n      blockByteReduction: false,\n      studioPreset: null,",
           "      teacacheEnabled: false,\n      blockByteReduction: true,\n      studioPreset: null,")]),
        ("M02-always-serialize-flag", "frontend/src/lib/gateway.ts",
         [("    ...(settings.blockByteReduction ? { byte_reduction: \"w4\" } : {}),",
           "    ...({ byte_reduction: \"w4\" }),")]),
        ("M03-flip-boolean-flag", "frontend/src/lib/gateway.ts",
         [("    ...(settings.blockByteReduction ? { byte_reduction: \"w4\" } : {}),",
           "    ...(settings.blockByteReduction !== false ? { byte_reduction: \"w4\" } : {}),")]),
    ]
    for name, file, edits in p3_mutants:
        t0 = time.time()
        status, detail = test_mutant(file, edits, p3_cmd)
        dt = time.time() - t0
        results.append(("probe_block_bytes_option.mjs", name, status, detail, dt))
        print(f"[{status}] {name} on probe_block_bytes_option.mjs ({dt:.1f}s): {detail[:90]}")

    # --- Probe 4: probe_h3_rack.mjs ---
    p4_cmd = ["node", "tools/ops/probe_h3_rack.mjs"]
    p4_mutants = [
        ("M01-allow-45-frames", "frontend/src/lib/clipLength.ts",
         [("export function snapH3Frames(requested: number): number {\n  if (!Number.isFinite(requested)) return H3_FRAME_OFFSET;\n  const steps = Math.max(0, Math.ceil((requested - H3_FRAME_OFFSET) / H3_FRAME_STEP));\n  return H3_FRAME_OFFSET + H3_FRAME_STEP * steps;\n}",
           "export function snapH3Frames(requested: number): number {\n  return requested;\n}")]),
        ("M02-fixed-slot-width", "frontend/src/index.css",
         [("    grid-template-columns: repeat(2, minmax(0, 1fr));",
           "    grid-template-columns: repeat(2, 180px);")]),
        ("M03-non-lattice-shape", "frontend/src/lib/clipLength.ts",
         [('    width: 832,\n    height: 480,\n    label: "832x480",',
           '    width: 832,\n    height: 512,\n    label: "832x512",')]),
    ]
    for name, file, edits in p4_mutants:
        t0 = time.time()
        status, detail = test_mutant(file, edits, p4_cmd)
        dt = time.time() - t0
        results.append(("probe_h3_rack.mjs", name, status, detail, dt))
        print(f"[{status}] {name} on probe_h3_rack.mjs ({dt:.1f}s): {detail[:90]}")

    # --- Probe 5: probe_attention_telemetry_ui.mjs ---
    p5_cmd = ["node", "tools/ops/probe_attention_telemetry_ui.mjs"]
    p5_mutants = [
        ("M01-h3-auto-to-flash", "backend/app/config.py",
         [('"minimax_h3": "veda",', '"minimax_h3": "flash",')]),
        ("M02-chip-label-diverge", "frontend/src/lib/engineSettings.ts",
         [('"auto": "Auto (Veda on H3)"', '"auto": "Auto (Flash on H3)"')]),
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

    # --- Probe 7: probe_refusal_text.mjs ---
    p7_cmd = ["node", "tools/ops/probe_refusal_text.mjs"]
    p7_mutants = [
        ("M01-bound-off-by-one", "frontend/src/lib/gateway.ts",
         [(".slice(0, 3)\n      .map((msg) => msg.trim());",
           ".slice(0, 4)\n      .map((msg) => msg.trim());")]),
        ("M02-bound-off-by-one-lower", "frontend/src/lib/gateway.ts",
         [(".slice(0, 3)\n      .map((msg) => msg.trim());",
           ".slice(0, 2)\n      .map((msg) => msg.trim());")]),
        ("M03-ignore-array-detail", "frontend/src/lib/gateway.ts",
         [("  if (Array.isArray(detail)) {", "  if (false && Array.isArray(detail)) {")]),
        ("M04-no-string-trim", "frontend/src/lib/gateway.ts",
         [("    const text = detail.trim();", "    const text = detail;")]),
    ]
    for name, file, edits in p7_mutants:
        t0 = time.time()
        status, detail = test_mutant(file, edits, p7_cmd)
        dt = time.time() - t0
        results.append(("probe_refusal_text.mjs", name, status, detail, dt))
        print(f"[{status}] {name} on probe_refusal_text.mjs ({dt:.1f}s): {detail[:90]}")

    print("\n--- SUMMARY OF RUNS ---")
    for p, n, s, d, dt in results:
        print(f"{p:32} | {n:32} | {s:10} | {dt:4.1f}s | {d[:60]}")

if __name__ == "__main__":
    main()
